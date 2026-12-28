#pragma once
#include "../gemm/common.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>

// Each binary describes its own workload without allocating a CUDA context.
// A full sweep shares a context; a single name replays just that case.
static std::string selection;
static int selected = 0;
static bool skip_to_case = false;
void suite();

template<class Launch>
static double bench_us(Launch launch, int warmups = 2, int repeats = 20) {
    cudaEvent_t begin, end;
    OK(cudaEventCreate(&begin));
    OK(cudaEventCreate(&end));
    for (int i = 0; i < warmups; ++i) launch();
    OK(cudaGetLastError());
    OK(cudaEventRecord(begin));
    for (int i = 0; i < repeats; ++i) launch();
    OK(cudaGetLastError());
    OK(cudaEventRecord(end));
    OK(cudaEventSynchronize(end));
    float ms;
    OK(cudaEventElapsedTime(&ms, begin, end));
    OK(cudaEventDestroy(begin));
    OK(cudaEventDestroy(end));
    return 1000.0 * ms / repeats;
}

static long long wall_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

template<class Measure>
static void probe(const std::string &name, uint64_t bytes, uint64_t flops, Measure measure_case) {
    if (selection == "--list") {
        std::printf("%s %llu %llu\n", name.c_str(), (unsigned long long)bytes, (unsigned long long)flops);
        ++selected;
        return;
    }
    if (selection != "--all" && selection != name) return;
    if (skip_to_case) selection = "--all";
    ++selected;
    std::printf("CASE=%s\nSTART_NS=%lld\n", name.c_str(), wall_ns());
    std::fflush(stdout);
    double us = measure_case();
    OK(cudaGetLastError());
    OK(cudaDeviceSynchronize());
    if (!std::isfinite(us) || us <= 0) {
        std::fprintf(stderr, "Invalid timing for %s\n", name.c_str());
        std::exit(3);
    }
    std::printf("EVENT_US=%.12g\nSTOP_NS=%lld\nOUTPUT_VALID\n", us, wall_ns());
    std::fflush(stdout);
}

int main(int argc, char **argv) {
    skip_to_case = argc == 3 && !std::strcmp(argv[1], "--from");
    if (argc != 2 && !skip_to_case) {
        std::fprintf(stderr, "Usage: %s --list|--all|[--from] CASE\n", argv[0]);
        return 2;
    }
    selection = argv[argc-1];
    suite();
    if (!selected) std::fprintf(stderr, "No matching case: %s\n", argv[1]);
    return selected ? 0 : 2;
}
