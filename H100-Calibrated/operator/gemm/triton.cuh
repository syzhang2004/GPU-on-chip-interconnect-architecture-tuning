#pragma once
#include "common.cuh"
#include <string>

static CUfunction load(const char *name, int smem) {
    CUmodule module;
    CUfunction fn;
    // The simulator uses the sibling .ptx from the very same compilation.
    OK(cuModuleLoad(&module, (std::string(name) + ".cubin").c_str()));
    OK(cuModuleGetFunction(&fn, module, name));
    if (smem > 49152)
        OK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
    return fn;
}

#ifdef TMA_A
struct Descriptor {
    alignas(64) CUtensorMap map;
    int rows, cols;
    int64_t outer, inner;

    Descriptor(void *base, unsigned r, unsigned c, unsigned br, unsigned bc, int swizzle)
        : rows(r), cols(c), outer(c), inner(1) {
        cuuint64_t dims[] = {c, r}, strides[] = {2ull*c};
        cuuint32_t box[] = {bc, br}, steps[] = {1, 1};
        OK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, base,
            dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
            static_cast<CUtensorMapSwizzle>(swizzle), CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    }
};
#endif

int main() {
    OK(cuInit(0));
    Run run;
    int total = m*n;
    void *a = input(m,k), *b = input(n,k), *c = alloc_mem(total*2);
    void *part = sk > 1 ? alloc_mem(4ull*total*sk) : c;
    void *scratch = scratch_bytes ? alloc_mem(scratch_bytes) : nullptr, *profile = nullptr;
    auto gemm = load(entry, shared);
    auto red = sk > 1 ? load("reduce_splitk_kernel", red_shared) : nullptr;
#ifdef TMA_A
    Descriptor A(a,m,k,TMA_A), B(b,n,k,TMA_B), C(c,m,n,TMA_C);
    void *args[] = {&A.map,&A.rows,&A.cols,&A.outer,&A.inner,
                    &B.map,&B.rows,&B.cols,&B.outer,&B.inner,
                    &C.map,&C.rows,&C.cols,&C.outer,&C.inner,&scratch,&profile};
#elif defined(RUNTIME_STRIDES)
    int M=m, N=n, K=k;
    void *args[] = {&a,&b,&part,&M,&N,&K,&K,&K,&N,&total,&scratch,&profile};
#else
    void *args[] = {&a,&b,&part,&total,&scratch,&profile};
#endif
    void *reduce_args[] = {&part,&c,&total,&scratch,&profile};
    double ms = measure([&]() {
        OK(cuLaunchKernel(gemm,grid,sk,1,threads,1,1,shared,run.stream,args,nullptr));
        if (sk > 1)
            OK(cuLaunchKernel(red,(total+1023)/1024,1,1,128,1,1,red_shared,
                              run.stream,reduce_args,nullptr));
    }, run.stream, run.warmup, run.repeats);
    report(ms,c,m,n,k);
}
