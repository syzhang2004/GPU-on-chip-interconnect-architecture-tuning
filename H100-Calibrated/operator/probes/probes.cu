// Share the operator timing protocol (graph of repeated launches on hardware,
// ordinary launch on sim). No CUDA graphs or nondefault streams needed on sim.
#include "../gemm/common.cuh"
#include <cmath>

namespace {
constexpr int threads = 128;
constexpr int vectors = 4;
constexpr int tile_size = threads * vectors;  // uint4s
static_assert(tile_size * sizeof(uint4) == 8192);

__host__ __device__ unsigned sum4(uint4 x) {
    return x.x + x.y + x.z + x.w;
}

// Keep all 16 bytes live. Independent coalesced loads with the same address
// pattern: .cg bypasses L1 for both the L2/NoC sweep and cold HBM reads.
template<bool cache_l1>
__device__ __forceinline__ uint4 load(const uint4 *address) {
    uint4 v;
    if constexpr (cache_l1) {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(address) : "memory");
    } else {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(address) : "memory");
    }
    return v;
}

template<bool cache_l1>
__global__ void read_global(const uint4 *data, unsigned *out, int tiles, int steps) {
    unsigned sum = 0;
    int tile = blockIdx.x;
    #pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const uint4 *p = data + tile * tile_size + threadIdx.x;
        uint4 v[vectors];
        #pragma unroll
        for (int i = 0; i < vectors; ++i) v[i] = load<cache_l1>(p + i * threads);
        #pragma unroll
        for (int i = 0; i < vectors; ++i) sum += sum4(v[i]);
        tile += gridDim.x;
        if (tile >= tiles) tile -= tiles;
    }
    out[blockIdx.x * threads + threadIdx.x] = sum;
}

// One scalar per lane per bank. Transpose the four components into separate
// planes so 32 consecutive lanes access 32 distinct banks on every load.
__global__ void read_shared(const uint4 *data, unsigned *out, int passes) {
    __shared__ volatile unsigned plane[4 * vectors][threads];
    int t = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < vectors; ++i) {
        uint4 v = data[blockIdx.x * tile_size + i * threads + t];
        plane[4*i    ][t] = v.x;
        plane[4*i + 1][t] = v.y;
        plane[4*i + 2][t] = v.z;
        plane[4*i + 3][t] = v.w;
    }
    __syncthreads();
    unsigned sum = 0;
    #pragma unroll 1
    for (int s = 0; s < passes; ++s) {
        #pragma unroll
        for (int i = 0; i < 4 * vectors; ++i) sum += plane[i][t];
    }
    out[blockIdx.x * threads + t] = sum;
}

// Initialize with nonuniform data, independent of timing. On sim the runner
// must disable -gpgpu_perf_sim_memcpy so this copy cannot warm the L2.
uint4 pattern(unsigned i) {
    unsigned x = (i + 1) * 0x9e3779b9u;
    x ^= x >> 16;
    return make_uint4(x, x * x, x ^ 0x541ac127u, x * 7919u);
}

double bandwidth(Run &run, const char *mode, int blocks, int tiles, int passes) {
    bool shared = !std::strcmp(mode, "shared");
    bool l1 = !std::strcmp(mode, "ca");
    bool hbm = !std::strcmp(mode, "hbm");
    if ((!shared && !l1 && !hbm && std::strcmp(mode, "cg")) || tiles < blocks ||
        tiles % blocks || ((shared || l1) && blocks != tiles) || (hbm && passes != 1)) {
        std::fprintf(stderr, "Invalid mode or tile geometry\n");
        std::exit(2);
    }
    size_t count = size_t(tiles) * tile_size;
    // Small HBM launches use disjoint windows across the hardware warmups and
    // the graph. The large streaming case already exceeds the entire H100 L2.
    bool rotate = run.hardware && hbm && count * sizeof(uint4) < (64u << 20);
    int windows = rotate ? run.warmup + run.repeats : 1;
    std::vector<uint4> host(count * windows);
    for (size_t i = 0; i < host.size(); ++i) host[i] = pattern(i);
    size_t bytes = host.size() * sizeof(uint4);
    auto data = static_cast<uint4 *>(alloc_mem(bytes));
    OK(cudaMemcpy(data, host.data(), bytes, cudaMemcpyHostToDevice));
    std::vector<unsigned> check(blocks * threads);
    size_t result_bytes = check.size() * sizeof(unsigned);
    auto out = static_cast<unsigned *>(alloc_mem(result_bytes));
    int step_count = (tiles / blocks) * passes;
    int window = 0;
    double ms = measure([&] {
        const uint4 *p = data + (rotate ? count * window++ : 0);
        if (shared) read_shared<<<blocks, threads, 0, run.stream>>>(p, out, passes);
        else if (l1) read_global<true><<<blocks, threads, 0, run.stream>>>(p, out, tiles, step_count);
        else read_global<false><<<blocks, threads, 0, run.stream>>>(p, out, tiles, step_count);
        OK(cudaGetLastError());
    }, run.stream, run.warmup, run.repeats);
    OK(cudaMemcpy(check.data(), out, result_bytes, cudaMemcpyDeviceToHost));
    OK(cudaFree(out));
    OK(cudaFree(data));
    const uint4 *last = host.data() + (windows - 1) * count;
    for (int b = 0; b < blocks; ++b) {
        for (int t = 0; t < threads; ++t) {
            unsigned sum = 0;
            for (int j = b; j < tiles; j += blocks)
                for (int i = 0; i < vectors; ++i)
                    sum += sum4(last[j * tile_size + i * threads + t]);
            unsigned expected = sum * passes;
            unsigned got = check[b * threads + t];
            if (got != expected) {
                std::fprintf(stderr, "CTA %d lane %d: got %u expected %u\n", b, t, got, expected);
                std::exit(3);
            }
        }
    }
    return ms;
}

// A single warp, no global traffic. Isolate the per-node issue floor from
// the memory probes, particularly for the two-node split-K operators.
__global__ void launch_floor() { __syncthreads(); }

struct Sample { unsigned long long cycles, ns; };

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

// SM-local cycles vs the fixed nanosecond timer. Keep the work between two
// barriers, and sample within a CTA (no assumption of synchronized SM clocks).
__global__ void sm_clock(Sample *samples, unsigned *sink, int steps) {
    int id = blockIdx.x * threads + threadIdx.x;
    unsigned x = id;
    auto t0 = global_ns();
    unsigned long long c0 = clock64();
    __syncthreads();
    #pragma unroll 1
    for (int i = 0; i < steps; i += 32) {
        #pragma unroll
        for (int j = 0; j < 32; ++j)
            asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(x));
    }
    __syncthreads();
    unsigned long long c1 = clock64();
    auto t1 = global_ns();
    sink[id] = x;
    if (!threadIdx.x) samples[blockIdx.x] = {c1 - c0, t1 - t0};
}

double frequency(Run &run, int blocks, int steps) {
    if (steps % 32) std::exit(2);
    std::vector<Sample> results(blocks * run.repeats);
    size_t bytes = results.size() * sizeof(Sample);
    auto samples = static_cast<Sample *>(alloc_mem(bytes));
    std::vector<unsigned> check(blocks * threads);
    auto sink = static_cast<unsigned *>(alloc_mem(check.size() * sizeof(unsigned)));
    int launch = -run.warmup;
    double ms = measure([&] {
        int slot = launch < 0 ? 0 : launch;
        ++launch;
        sm_clock<<<blocks, threads, 0, run.stream>>>(samples + blocks * slot, sink, steps);
        OK(cudaGetLastError());
    }, run.stream, run.warmup, run.repeats);
    OK(cudaMemcpy(results.data(), samples, bytes, cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(check.data(), sink, check.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
    OK(cudaFree(sink));
    OK(cudaFree(samples));
    // Verify every lane via the composed affine map modulo 2^32.
    unsigned a = 1, b = 0;
    for (int i = 0; i < steps; ++i) {
        a *= 1664525u;
        b = b * 1664525u + 1013904223u;
    }
    for (unsigned i = 0; i < check.size(); ++i) {
        if (check[i] != a * i + b) {
            std::fprintf(stderr, "Clock workload mismatch at thread %u\n", i);
            std::exit(3);
        }
    }
    double cycles = 0, ns = 0;
    for (auto s : results) {
        if (!s.cycles || !s.ns) {
            std::fprintf(stderr, "Empty SM clock interval\n");
            std::exit(3);
        }
        cycles += s.cycles;
        ns += s.ns;
    }
    std::printf("CLOCK_MHZ=%.6f\n", cycles * 1000.0 / ns);
    return ms;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: ./host cg|ca|shared|hbm|clock|launch BLOCKS TILES PASSES_OR_MADS\n");
        return 2;
    }
    int blocks = std::atoi(argv[2]);
    int tiles = std::atoi(argv[3]);
    int passes = std::atoi(argv[4]);
    if (blocks <= 0 || passes <= 0) return 2;
    Run run;
    double ms;
    if (!std::strcmp(argv[1], "launch")) {
        ms = measure([&] {
            launch_floor<<<1, 32, 0, run.stream>>>();
            OK(cudaGetLastError());
        }, run.stream, run.warmup, run.repeats);
    } else if (!std::strcmp(argv[1], "clock")) {
        ms = frequency(run, blocks, passes);
    } else {
        ms = bandwidth(run, argv[1], blocks, tiles, passes);
    }
    if (!std::isfinite(ms) || ms <= 0) return 3;
    std::printf("EVENT_US=%.9f\nOUTPUT_VALID\n", 1000.0 * ms);
}
