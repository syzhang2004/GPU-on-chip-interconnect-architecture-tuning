#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda}
export PTXAS_CUDA_INSTALL_PATH=$CUDA_INSTALL_PATH PATH=$CUDA_INSTALL_PATH/bin:$PATH
# Parallel SM pushes race on shared router stats. Parallelize processes instead.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PTX_SIM_MODE_FUNC=0 CUDA_LAUNCH_BLOCKING=0
unset HARDWARE PTX_SIM_USE_PTX_FILE PTX_SIM_KERNELFILE GPGPUSIM_SELECTED_PTX_OVERRIDE CUOBJDUMP_SIM_FILE
export TRITON_PYTHON=${TRITON_PYTHON:-$HOME/FlashGPU_Sim_Baseline/tests/triton_trace/.venv/bin/python}
if [[ ! -x $TRITON_PYTHON ]]; then export TRITON_PYTHON=python3; fi
if [[ ${1:-} != bundle ]]; then
    pushd simulator >/dev/null
    source ./setup_environment
    export SIMLIB=$PWD/lib/$GPGPUSIM_CONFIG
    if [[ ${1:-} == build ]]; then
        exec make -j"${BUILD_JOBS:-16}"
    fi
    popd >/dev/null
    if [[ -n $CALIBRATION_LIB ]]; then
        SIMLIB=$(realpath -e -- "$CALIBRATION_LIB")
        export LD_LIBRARY_PATH="$SIMLIB:$LD_LIBRARY_PATH"
    fi
    test -f "$SIMLIB/libcudart.so" || { echo "Missing $SIMLIB/libcudart.so; run bash run.sh build or check CALIBRATION_LIB" >&2; exit 1; }
fi
exec python3 -u calibrate.py "$@"
