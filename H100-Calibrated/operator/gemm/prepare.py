"""Build the selected retune winner and a relocatable job manifest, without a GPU."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / 'h100/h100_gemm_bench'
RETUNE = BENCH / 'retune'
CUDA = Path(os.environ.get('CUDA_INSTALL_PATH', '/usr/local/cuda'))
CUTLASS = Path(os.environ.get('CUTLASS_PATH', Path.home() / 'cutlass'))


def compile_host(out, arch, *extra):
    cmd = [CUDA / 'bin/nvcc', '-O3', '-DNDEBUG', '-std=c++17', '--expt-relaxed-constexpr',
           '--cudart', 'shared', '-I' + str(HERE), *extra,
           '-gencode', f'arch=compute_{arch},code=[sm_{arch},compute_{arch}]',
           'host.cu', '-L' + str(CUDA / 'lib64/stubs'), '-lcuda', '-ldl', '-o', 'host']
    with (out / 'build.log').open('w') as log:
        subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)


def cutlass_call(cfg):
    if match := re.fullmatch(r'TMA_(\d+)x(\d+)x(\d+)_swap([01])', cfg):
        m, n, k, swap = match.groups()
        return f'run_focused<{m},{n},{k},1,1,{swap}>'
    if match := re.fullmatch(r'SM90_(?:Tile_)?(\d+)x(\d+)x(\d+)(?:_c1x1)?', cfg):
        return 'run_hopper<' + ','.join(match.groups()) + '>'
    if match := re.fullmatch(r'ParallelSplit_(\d+)x(\d+)x(\d+)', cfg):
        return 'run_parallel_split<' + ','.join(match.groups()) + '>'
    if match := re.fullmatch(r'(\d+)x(\d+)x(\d+)_w(\d+)x(\d+)_s(\d+)', cfg):
        m, n, k, wm, wn, stages = match.groups()
        return f'run_cutlass_config<{m},{n},{k},{wm},{wn},{k},{stages}>'
    raise ValueError(cfg)


def prepare_cutlass(out, row, m, n, k, *, single_sm=False):
    cfg, sk = row['cutlass_config'], int(row['cutlass_split_k'])
    hopper = cfg.startswith(('SM90_', 'TMA_'))
    split = cfg.startswith('ParallelSplit_')
    if split != (sk > 1):
        raise ValueError((cfg, sk))
    # focused.cu contains the original and retuned builders plus the final
    # cooperative, operand-swapping TMA variants. Keep their argument layouts.
    source = (RETUNE / 'focused/focused.cu').read_text()
    code = source[:source.index('struct Shape')]
    if hopper:
        code += '#define HOPPER_ADAPTER\n'
    code += '#include "cutlass.cuh"\n'
    if split:
        code += source[source.index('__global__ void reduce_partials'):source.index('    Gemm op;')]
        code += '''    return direct<Gemm>(args, stream, warmup, repeats, [&]() {
        reduce_partials<<<(M*N+255)/256,256,0,stream>>>(partials,c,M*N,slices);
        OK(cudaGetLastError());
    });
}
'''
    else:
        code += source[source.index('template <\n    int TB_M'):source.index('__global__ void reduce_partials')]
    if single_sm:
        # Diagnostic only: force the persistent scheduler through its backedge
        # with a handful of tiles. Never used for hardware or published jobs.
        code = code.replace('return time_gemm<Gemm>(args,',
                            'args.hw_info.sm_count = 1; return time_gemm<Gemm>(args,')
    code += f'''
int main() {{
    constexpr int m={m}, n={n}, k={k}, sk={sk};
    Run run;
    using H = cutlass::half_t;
    H *a = (H*)input(m,k), *b = (H*)input(n,k), *c = (H*)alloc_mem(m*n*sizeof(H));
    constexpr size_t bytes = sk > 1 ? sizeof(float)*m*n*sk : 0;
    void *workspace = bytes ? alloc_mem(bytes) : nullptr;
    double ms = {cutlass_call(cfg)}(m,n,k,sk,a,b,c,workspace,bytes,
                                   run.stream,run.warmup,run.repeats);
    report(ms,c,m,n,k);
}}
'''
    (out / 'host.cu').write_text(code)
    compile_host(out, '90a' if hopper else '90', '-I' + str(CUTLASS / 'include'),
                 '-I' + str(CUTLASS / 'tools/util/include'))
    subprocess.run([CUDA / 'bin/cuobjdump', '--extract-ptx', 'all', 'host'], cwd=out, check=True)
    ptx, = out.glob('host.*.ptx')
    ptx.replace(out / 'cutlass.ptx')
    return {'CUOBJDUMP_SIM_FILE': 'cutlass.ptx'}, f'{cfg}_SK{sk}', 1 + split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--framework', choices=['cutlass', 'triton'], required=True)
    for key in 'mnk':
        parser.add_argument('--' + key, type=int, required=True)
    args = parser.parse_args()
    dims = args.m, args.n, args.k
    # This is the merged table including retune/focused, not the first sweep.
    with (RETUNE / 'comparison.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if tuple(int(r[d]) for d in 'MNK') == dims]
    if len(rows) != 1:
        parser.error(f'expected one retuned shape for {dims}, found {len(rows)}')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'job.json'
    manifest.unlink(missing_ok=True)
    if args.framework == 'cutlass':
        env, config, kernels = prepare_cutlass(out, rows[0], *dims)
    else:
        from triton_host import prepare_triton
        env, config, kernels = prepare_triton(out, rows[0], *dims, BENCH, compile_host)
    job = dict(cmd=['./host'], env=env, config=config, kernels=kernels)
    manifest.write_text(json.dumps(job, indent=2) + '\n')


if __name__ == '__main__':
    main()
