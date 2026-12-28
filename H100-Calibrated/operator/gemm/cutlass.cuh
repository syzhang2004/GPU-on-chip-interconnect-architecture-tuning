#pragma once
#include "common.cuh"

// The CUTLASS 2.x adapter queries occupancy even for identity swizzles.
// Launch its actual kernel directly on both backends: for these swizzles
// Params determines the grid from problem size/batch count alone.
template<class Gemm, class Finish>
static double direct(const typename Gemm::Arguments &args, cudaStream_t stream,
                     int warmup, int repeats, Finish finish) {
    using Kernel = typename Gemm::GemmKernel;
    if (Kernel::can_implement(args) != cutlass::Status::kSuccess) return -1;
    typename Kernel::Params params(args, 132, 0);
    constexpr size_t shared = sizeof(typename Kernel::SharedStorage);
    if (shared >= 49152)
        OK(cudaFuncSetAttribute(cutlass::Kernel2<Kernel>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    return measure([&]() {
        cutlass::Kernel2<Kernel><<<params.get_grid_dims(), Kernel::kThreadCount, shared, stream>>>(params);
        OK(cudaGetLastError());
        finish();
    }, stream, warmup, repeats);
}

template<class Gemm>
static double time_gemm(const typename Gemm::Arguments &args, void *workspace,
                        size_t bytes, cudaStream_t stream, int warmup, int repeats) {
#ifdef HOPPER_ADAPTER
    Gemm op;
    OK(op.can_implement(args));
    if (Gemm::get_workspace_size(args) > bytes) return -1;
    OK(op.initialize(args, workspace, stream));
    return measure([&]() { OK(op(stream)); }, stream, warmup, repeats);
#else
    return direct<Gemm>(args, stream, warmup, repeats, []() {});
#endif
}
