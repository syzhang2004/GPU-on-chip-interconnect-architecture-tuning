#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#define OK(call) do { \
    int err_ = static_cast<int>(call); \
    if (err_) { std::fprintf(stderr, "%s failed (%d)\n", #call, err_); std::exit(2); } \
} while (0)

static bool enabled(const char *key) {
    const char *value = std::getenv(key);
    return value && !std::strcmp(value, "1");
}

struct Run {
    bool hardware = enabled("HARDWARE");
    int warmup = hardware ? 10 : int(enabled("WARMUP"));
    int repeats = hardware ? 30 : 1;
    cudaStream_t stream = nullptr;

    Run() {
        if (hardware) OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Run() {
        if (stream) OK(cudaStreamDestroy(stream));
    }
};

// One invocation includes both the GEMM and any split-K reduction.
template<class Launch>
static double measure(Launch launch, cudaStream_t stream, int warmup, int repeats) {
    OK(cudaDeviceSynchronize());  // Finish input copies before nonblocking stream work.
    for (int i = 0; i < warmup; ++i) launch();
    if (warmup) OK(cudaStreamSynchronize(stream));

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    if (repeats > 1) {
        OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < repeats; ++i) launch();
        OK(cudaStreamEndCapture(stream, &graph));
        OK(cudaGraphInstantiate(&exec, graph, 0));
        // The simulator has no cudaGraphUpload symbol. Resolve only on GPU,
        // even on hosts linked with eager binding (-z now).
        auto upload = reinterpret_cast<decltype(&cudaGraphUpload)>(
            dlsym(RTLD_DEFAULT, "cudaGraphUpload"));
        if (!upload) {
            std::fprintf(stderr, "cudaGraphUpload unavailable: %s\n", dlerror());
            std::exit(2);
        }
        OK(upload(exec, stream));
        OK(cudaStreamSynchronize(stream));
    }
    cudaEvent_t start, stop;
    OK(cudaEventCreate(&start));
    OK(cudaEventCreate(&stop));
    OK(cudaEventRecord(start, stream));
    if (repeats > 1) OK(cudaGraphLaunch(exec, stream));
    else launch();
    OK(cudaEventRecord(stop, stream));
    OK(cudaEventSynchronize(stop));
    float ms;
    OK(cudaEventElapsedTime(&ms, start, stop));
    OK(cudaEventDestroy(start));
    OK(cudaEventDestroy(stop));
    if (repeats > 1) {
        OK(cudaGraphExecDestroy(exec));
        OK(cudaGraphDestroy(graph));
    }
    return double(ms) / repeats;
}

static void *alloc_mem(size_t bytes) {
    void *p;
    OK(cudaMalloc(&p, bytes));
    return p;
}

// Nonuniform rows and K parity, with exact FP32 sums and cheap full validation.
static float value(int row, int parity) {
    unsigned x = 2654435761u * (2 * row + parity + 1);
    return (1 + (x >> 28)) / 128.f;
}

static void *input(int rows, int k) {
    size_t count = size_t(rows) * k;
    void *p = alloc_mem(count * sizeof(__half));
    std::vector<__half> data(count);
    for (int r = 0; r < rows; ++r) {
        __half even = __float2half(value(r, 0)), odd = __float2half(value(r, 1));
        for (int t = 0; t < k; t += 2) {
            data[r*k + t] = even;
            data[r*k + t + 1] = odd;
        }
    }
    OK(cudaMemcpy(p, data.data(), count * sizeof(__half), cudaMemcpyHostToDevice));
    return p;
}

static void report(double ms, void *c, int m, int n, int k) {
    if (!(ms > 0)) {
        std::fprintf(stderr, "GEMM failed or invalid event time: %g ms\n", ms);
        std::exit(3);
    }
    std::vector<__half> out(size_t(m) * n);
    OK(cudaMemcpy(out.data(), c, out.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float pair = value(i, 0)*value(j, 0) + value(i, 1)*value(j, 1);
            float expected = __half2float(__float2half(pair * (k/2)));
            float got = __half2float(out[i*n+j]);
            if (got != expected) {
                std::fprintf(stderr, "Mismatch at (%d,%d): got %g expected %g\n", i, j, got, expected);
                std::exit(4);
            }
        }
    }
    std::printf("EVENT_US=%.9f\nOUTPUT_VALID\n", ms * 1000.);
}
