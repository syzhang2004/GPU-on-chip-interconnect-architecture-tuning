"""Compile the actual Triton kernels without activating the CUDA driver."""
import importlib.util
import re
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def load_kernels(out, bench, variant):
    if variant == 'tma':
        path, end = bench / 'retune/triton_tma.py', 'def candidates'
    elif variant in ('original', 'specialized'):
        folder = bench if variant == 'original' else bench / 'retune'
        path, end = folder / 'triton_bench.py', 'cuda = ct.CDLL'
    else:
        raise ValueError(variant)
    source = path.read_text()
    # Isolate @jit functions from benchmark setup, torch and the CUDA runtime.
    module = out / 'kernels.py'
    module.write_text('import triton\nimport triton.language as tl\n' +
                      source[source.index('@triton.jit'):source.index(end)])
    spec = importlib.util.spec_from_file_location('kernels', module)
    kernels = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kernels
    spec.loader.exec_module(kernels)
    return kernels


def build(out, fn, values, warps, stages):
    signature, constants, attrs = {}, {}, {}
    for i, (key, val) in enumerate(zip(fn.arg_names, values, strict=True)):
        if i in fn.constexprs or val == 1:
            signature[key] = 'constexpr'
            constants[key] = val
        elif isinstance(val, str):
            signature[key] = val
            if val.startswith('*'):
                attrs[(i,)] = [['tt.divisibility', 16]]
        else:
            signature[key] = 'i32'
            if val % 16 == 0:
                attrs[(i,)] = [['tt.divisibility', 16]]
    src = ASTSource(fn, signature, constexprs=constants, attrs=attrs)
    obj = triton.compile(src, target=GPUTarget('cuda', 90, 32),
                         options={'num_stages': stages, 'num_warps': warps, 'ptx_version': 87})
    (out / (obj.name + '.ptx')).write_text(obj.asm['ptx'])
    (out / (obj.name + '.cubin')).write_bytes(obj.asm['cubin'])
    return obj.metadata


def descriptor_args(meta):
    # Like Triton 3.9's fillTMADescriptorTiled, use the *lowered* box sizes,
    # which are not necessarily the logical block sizes (e.g. BK=128).
    if meta['elem_size'] != 2 or meta['elem_type'] != 6 or meta['fp4_padded']:
        raise ValueError(meta)
    rows, cols = meta['block_size']
    return f"{rows}, {cols}, {meta['swizzle']}"


def prepare_triton(out, row, m, n, k, bench, compile_host):
    variant, cfg = row['triton_kernel'], row['triton_config']
    kernels = load_kernels(out, bench, variant)
    bm, bn, bk, gm, sk, stages, warps = map(int, re.findall(r'-?\d+', cfg))
    grid = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    code = f'constexpr int m={m}, n={n}, k={k}, sk={sk};\n'
    if variant == 'tma':
        if gm < 0:  # Persistent grid, fixed at H100 SXM SM count for both hosts.
            grid = min(grid, 132)
        values = [f'tensordesc<fp16[{r}, {c}]>' for r, c in ((bm, bk), (bn, bk), (bm, bn))]
        main = build(out, kernels.kernel, values + [m, n, k, bm, bn, bk, abs(gm)], warps, stages)
        for name, meta in zip('ABC', main.tensordesc_meta, strict=True):
            code += f'#define TMA_{name} {descriptor_args(meta)}\n'
    else:
        values = ['*fp16', '*fp16', '*fp32' if sk > 1 else '*fp16', m, n, k,
                  k, 1, 1, k, n, 1, bm, bn, bk, gm, sk, m*n]
        main = build(out, kernels.matmul_kernel, values, warps, stages)
        if variant == 'original':
            code += '#define RUNTIME_STRIDES\n'
    scratch = main.global_scratch_size * grid * sk
    red_shared = 0
    if sk > 1:
        red = build(out, kernels.reduce_splitk_kernel, ['*fp32', '*fp16', m*n, sk, 1024], 4, 3)
        red_shared = red.shared
        scratch = max(scratch, red.global_scratch_size * triton.cdiv(m*n, 1024))
    code += f'''constexpr int grid={grid}, threads={main.num_warps * 32};
constexpr int shared={main.shared}, red_shared={red_shared}, scratch_bytes={scratch};
constexpr const char *entry="{main.name}";
#include "triton.cuh"
'''
    (out / 'host.cu').write_text(code)
    compile_host(out, '90')
    return {}, f'{variant}:{cfg}', 1 + (sk > 1)
