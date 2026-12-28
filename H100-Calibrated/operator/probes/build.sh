#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then echo "usage: $0 DIR" >&2; exit 2; fi
src=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
cd -- "$1"
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda}
# Shared cudart for simulator interposition, both PTX and native Hopper code.
"$cuda/bin/nvcc" -std=c++17 -O3 -lineinfo --cudart shared \
    -gencode 'arch=compute_90,code=[sm_90,compute_90]' \
    -Xlinker -rpath -Xlinker "$cuda/lib64" "$src/probes.cu" -o host
"$cuda/bin/cuobjdump" -ptx -elf -sass ./host > host.cuobjdump

python3 - <<'PY'
import json

jobs = []

def job(name, mode, blocks, tiles, passes, warmup=1, gpu=False):
    # 128 threads x 4 vectors x 16 bytes per tile. Count requested reads,
    # not setup, output checksums, or the optional untimed warmup launch.
    case = dict(name=name, cmd=['./host', mode, str(blocks), str(tiles), str(passes)],
                env={'CUOBJDUMP_SIM_FILE': './host.cuobjdump', 'WARMUP': str(warmup)},
                bytes=tiles * 8192 * passes, kernels=1, warmup=warmup)
    if gpu:
        case['hardware_only'] = True
    jobs.append(case)

job('launch', 'launch', 1, 0, 1, warmup=0)
# Unlike the rotating HBM windows this tile is reused on every graph node.
job('smoke', 'cg', 1, 1, 1)
job('hbm', 'hbm', 256, 256, 1, warmup=0)
# Same 1 MiB hot set, two full sweeps: vary the number of concurrent
# request sources, not the payload, cache policy or coalescing. L2 is 128 CTAs.
job('noc_8', 'cg', 8, 128, 2)
job('noc_32', 'cg', 32, 128, 2)
job('l2', 'cg', 128, 128, 2)
job('l1', 'ca', 128, 128, 8)
job('shared', 'shared', 128, 128, 8)
# Clock has no bandwidth payload. The last argument counts dependent MADs.
job('clock', 'clock', 1, 0, 4096, warmup=0)
job('clock_loaded', 'clock', 528, 0, 262144, gpu=True)
job('hbm_large', 'hbm', 4096, 32768, 1, gpu=True)
job('l2_large', 'cg', 1056, 1056, 32, gpu=True)
job('l1_large', 'ca', 1056, 1056, 64, gpu=True)
job('shared_large', 'shared', 1056, 1056, 64, gpu=True)

with open('job.json', 'w') as f:
    json.dump(jobs, f, indent=2)
    f.write('\n')
PY
