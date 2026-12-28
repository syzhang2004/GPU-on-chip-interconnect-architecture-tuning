#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-hw}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_INSTALL_PATH:-/usr/local/cuda}"
NVCC="${CUDA_HOME}/bin/nvcc"

if [[ ! -x "${NVCC}" ]]; then
  NVCC="$(command -v nvcc || true)"
fi
if [[ -z "${NVCC}" ]]; then
  echo "ERROR: nvcc not found. Set CUDA_INSTALL_PATH or install CUDA Toolkit." >&2
  exit 1
fi

cd "${SCRIPT_DIR}"
echo "[build.sh] target=${TARGET} nvcc=${NVCC}"

if [[ "${TARGET}" == "hw" ]]; then
  # Real H100 (vast.ai): native sm_90a SASS + libcuda for cuTensorMapEncodeTiled
  "${NVCC}" -std=c++17 -O3 -lineinfo \
    -gencode 'arch=compute_90a,code=[sm_90a,compute_90a]' \
    l2_noc_bench.cu -lcuda -o l2_noc_bench_hw
  echo "[build.sh] Built: ${SCRIPT_DIR}/l2_noc_bench_hw"
elif [[ "${TARGET}" == "sim" ]]; then
  # FlashGPU-Sim (le2mon): shared cudart listed BEFORE libcuda so at runtime
  # LD_LIBRARY_PATH's FlashGPU-Sim libcudart.so resolves both CUDA runtime APIs
  # and cuTensorMapEncodeTiled ahead of system libcuda.so.
  "${NVCC}" -std=c++17 -O3 -lineinfo --cudart shared \
    -gencode 'arch=compute_90a,code=[sm_90a,compute_90a]' \
    -Xlinker -rpath -Xlinker "${CUDA_HOME}/lib64" \
    l2_noc_bench.cu -lcudart -lcuda -o l2_noc_bench_sim
  "${CUDA_HOME}/bin/cuobjdump" -ptx -elf -sass ./l2_noc_bench_sim > l2_noc_bench_sim.cuobjdump
  echo "[build.sh] Built: ${SCRIPT_DIR}/l2_noc_bench_sim (+ .cuobjdump)"
else
  echo "Usage: $0 [hw|sim]" >&2
  exit 2
fi
