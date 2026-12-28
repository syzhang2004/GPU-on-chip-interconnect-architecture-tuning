#include "suite.cuh"
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <numeric>
#include <random>

namespace {
constexpr unsigned MiB = 1u << 20;
using Address = unsigned long long;

void mismatch(const char *what, unsigned i, Address got, Address expected) {
    std::fprintf(stderr, "%s at %u: got %llu expected %llu\n", what, i, got, expected);
    std::exit(3);
}

__host__ __device__ unsigned hash_word(unsigned i) {
    unsigned x = (i + 1) * 0x9e3779b9u;
    return x ^ (x >> 16);
}

// 4.125 MiB, divisible by every grid x block x request-group size below.
constexpr unsigned words = 528 * 128 * 16, passes = 8;
enum Traffic { bounded, read_only, write_only, mixed };

__global__ void init_words(unsigned *data) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    data[i] = hash_word(i) >> 5;
}

// Each warp owns a stripe of 128-byte rows. Stride permutes the 64 rows
// of a baseline stripe, preserving coalescing, bytes and unique addresses.
// Hotspots deliberately alias whole read-only stripes across warps.
template<int M, int Stride, Traffic Mode>
__global__ void traffic(unsigned *data, unsigned *out, unsigned rows, unsigned stripes) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned base = ((tid / 32) % stripes) * rows * 32 + tid % 32;
    unsigned sum = 0;
    #pragma unroll 1
    for (unsigned pass = 0; pass < passes; ++pass) {
        #pragma unroll 1
        for (unsigned r = 0; r < rows; r += M) {
            unsigned row = r;
            if constexpr (Stride != 1) row = r * Stride % 64 + r / (64 / Stride);
            unsigned group = 0;
            #pragma unroll
            for (unsigned j = 0; j < M; ++j) {
                unsigned i = base + (row + j * Stride) * 32;
                if (Mode == write_only || (Mode == mixed && (j & 1))) {
                    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(data + i), "r"(~i) : "memory");
                } else {
                    unsigned x;
                    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(data + i) : "memory");
                    group += x;
                }
            }
            sum += group;
            // M <= 16, each value < 2^27: this bit is always zero. The
            // dependency prevents issuing loads from the next group early.
            if constexpr (Mode == bounded) base += group >> 31;
        }
    }
    if constexpr (Mode != write_only) out[tid] = sum;
}

template<int M = 4, int Stride = 1, Traffic Mode = bounded>
void noc(int blocks = 132, int warps = 4, int hot = 0) {
    constexpr const char *kind[] = {"mlp", "read", "write", "mixed"};
    unsigned lanes = blocks * warps * 32, rows = words / lanes;
    unsigned stripes = hot ? hot : lanes / 32;
    using std::to_string;
    auto name = std::string("noc_") + kind[Mode] + to_string(M) + "_cta" + to_string(blocks)
              + "_warps" + to_string(warps) + "_stride" + to_string(Stride * 128)
              + (hot ? "_hotspot" + to_string(hot) : "_uniform");
    probe(name, words * sizeof(unsigned) * passes, 0, [=]() -> double {
        auto data = static_cast<unsigned *>(alloc_mem(words * sizeof(unsigned)));
        auto out = static_cast<unsigned *>(alloc_mem(lanes * sizeof(unsigned)));
        init_words<<<words / 256, 256>>>(data);
        double us = bench_us([&] {
            traffic<M, Stride, Mode><<<blocks, warps * 32>>>(data, out, rows, stripes);
        });
        if constexpr (Mode != write_only) {
            std::vector<unsigned> sums(lanes);
            OK(cudaMemcpy(sums.data(), out, lanes * sizeof(unsigned), cudaMemcpyDeviceToHost));
            for (unsigned t = 0; t < lanes; ++t) {
                unsigned expected = 0, base = (t / 32 % stripes) * rows * 32 + t % 32;
                for (unsigned r = 0; r < rows; r += Mode == mixed ? 2 : 1)
                    expected += hash_word(base + r * 32) >> 5;
                expected *= passes;
                if (sums[t] != expected) mismatch("NoC read", t, sums[t], expected);
            }
        }
        if constexpr (Mode == write_only || Mode == mixed) {
            std::vector<unsigned> result(words);
            OK(cudaMemcpy(result.data(), data, words * sizeof(unsigned), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < words; ++i) {
                unsigned expected = Mode == mixed && !(i & 32) ? hash_word(i) >> 5 : ~i;
                if (result[i] != expected) mismatch("NoC write", i, result[i], expected);
            }
        }
        OK(cudaFree(out));
        OK(cudaFree(data));
        return us;
    });
}

__device__ uint4 pattern(unsigned i) {
    unsigned x = hash_word(i);
    return make_uint4(x, x * x, x ^ 0x541ac127u, x * 7919u);
}

__device__ unsigned sum4(uint4 v) { return v.x + v.y + v.z + v.w; }

__device__ __forceinline__ uint4 load_cg(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

constexpr int scan_blocks = 1024, scan_threads = 128, scrub_mib = 256;
constexpr int scan_warps = scan_blocks * scan_threads / 32;

__global__ void fill_vectors(uint4 *data, unsigned count, unsigned period) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
        data[i] = pattern(i % period);
}

uint4 *vectors(unsigned count, unsigned period) {
    auto data = static_cast<uint4 *>(alloc_mem(count * sizeof(uint4)));
    fill_vectors<<<scan_blocks, scan_threads>>>(data, count, period);
    return data;
}

#ifndef SIM_CHASE
// Grid-stride tiles keep each pass in the same order even above L2 capacity.
// One checksum per warp limits the extra stores on the 1 MiB case.
template<bool Verify>
__global__ void sweep(const uint4 *data, unsigned count, unsigned *sums, unsigned *errors) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (unsigned i = blockIdx.x * 4 * scan_threads + threadIdx.x; i < count;
         i += gridDim.x * 4 * scan_threads) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned k = i + j * scan_threads;
            sum += sum4(Verify ? pattern(k) : load_cg(data + k));
        }
    }
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (tid % 32 == 0) {
        if constexpr (Verify) {
            if (sums[tid / 32] != sum) atomicAdd(errors, 1u);
        } else sums[tid / 32] = sum;
    }
}

struct Scrub {
    static constexpr unsigned count = scrub_mib * MiB / sizeof(uint4);
    uint4 *data = vectors(count, count);
    unsigned *sink = static_cast<unsigned *>(alloc_mem(scan_warps * sizeof(unsigned)));
    void run(int mib = scrub_mib) const {
        sweep<false><<<scan_blocks, scan_threads>>>(data, mib * MiB / sizeof(uint4), sink, nullptr);
    }
    ~Scrub() { OK(cudaFree(sink)); OK(cudaFree(data)); }
};

#endif

// Queue the conditioning work before each event pair. No other target
// access (including a timing helper's warmup) can slip into a cold sample.
template<class Prepare, class Launch>
double conditioned_us(int repeats, Prepare prepare, Launch launch) {
    cudaEvent_t begin, end;
    OK(cudaEventCreate(&begin));
    OK(cudaEventCreate(&end));
    double us = 0;
    for (int i = 0; i < repeats; ++i) {
        prepare();
        OK(cudaEventRecord(begin));
        launch(i);
        OK(cudaEventRecord(end));
        OK(cudaGetLastError());
        OK(cudaEventSynchronize(end));
        float ms;
        OK(cudaEventElapsedTime(&ms, begin, end));
        us += 1000. * ms;
    }
    OK(cudaEventDestroy(end));
    OK(cudaEventDestroy(begin));
    return us / repeats;
}

#ifndef SIM_CHASE
void cache(int mib, const char *state, int primes, int intervening = 0) {
    unsigned bytes = mib * MiB;
    probe("cache_" + std::to_string(mib) + "mib_" + state, bytes, 0, [=]() -> double {
        constexpr int repeats = 10;
        unsigned count = bytes / sizeof(uint4);
        auto data = vectors(count, count);
        Scrub scrub;
        int blocks = std::min(scan_blocks, mib * 128);
        int warps = blocks * scan_threads / 32;
        auto sums = static_cast<unsigned *>(alloc_mem(repeats * warps * sizeof(unsigned)));
        auto errors = static_cast<unsigned *>(alloc_mem(sizeof(unsigned)));
        OK(cudaMemset(errors, 0, sizeof(unsigned)));
        auto launch = [&](int i) {
            sweep<false><<<blocks, scan_threads>>>(data, count, sums + i * warps, nullptr);
        };
        double us = conditioned_us(repeats, [&] {
            scrub.run();
            for (int i = 0; i < primes; ++i)
                sweep<false><<<blocks, scan_threads>>>(data, count, scrub.sink, nullptr);
            if (intervening) scrub.run(intervening);
        }, launch);
        for (int i = 0; i < repeats; ++i)
            sweep<true><<<blocks, scan_threads>>>(nullptr, count, sums + i * warps, errors);
        unsigned bad;
        OK(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
        if (bad) mismatch("Invalid cache warp checksums", mib, bad, 0);
        OK(cudaFree(errors));
        OK(cudaFree(sums));
        OK(cudaFree(data));
        return us;
    });
}

#endif

enum Level { smem, l1, l2, hbm };
constexpr unsigned line = 128, steps = 8192 + 16, chase_threads = 256;
struct Sample { Address cycles, last; };

// One shuffled Hamiltonian cycle; only one link per cache line. Store
// addresses directly, avoiding index scaling in the measured dependency.
__global__ void link_chain(Address *data, const unsigned *order, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[order[i] * (line / 8)] = reinterpret_cast<Address>(
        data + order[(i + 1) % n] * (line / 8));
}

template<Level L>
__device__ __forceinline__ Address chase(Address p, unsigned n) {
    #pragma unroll 1
    for (unsigned i = 0; i < n; i += 16) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if constexpr (L == smem) {
                unsigned q = unsigned(p);
                asm volatile("ld.shared.u32 %0, [%0];" : "+r"(q) :: "memory");
                p = q;
            } else if constexpr (L == l1) {
                asm volatile("ld.global.ca.u64 %0, [%0];" : "+l"(p) :: "memory");
            } else {
                asm volatile("ld.global.cg.u64 %0, [%0];" : "+l"(p) :: "memory");
            }
        }
    }
    return p;
}

// Predicate the clock read on the returned pointer so it cannot issue
// before the last load completes. The first measured address in turn
// depends on the start clock's high bit (zero for any realistic uptime).
__device__ __forceinline__ Address stamp(Address p) {
    Address t = 0;
    asm volatile("{ .reg .pred ok; setp.ne.u64 ok, %1, 0; @ok mov.u64 %0, %%clock64; }"
                 : "+l"(t) : "l"(p) : "memory");
    return t;
}

constexpr unsigned shared_nodes = 1024;
struct Load { const uint4 *data; unsigned batches, *done, *errors; };

template<Level L, bool Loaded>
__global__ void latency_kernel(const unsigned *order, Address first, unsigned warm,
                               Sample *out, Load load) {
    __shared__ unsigned links[shared_nodes + 1];
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (L == smem) {
        for (unsigned i = threadIdx.x; i < shared_nodes; i += blockDim.x) {
            unsigned next = order[(i + 1) % shared_nodes];
            links[1 + order[i]] = __cvta_generic_to_shared(links + 1 + next);
        }
        __syncthreads();
        first = __cvta_generic_to_shared(links + 1 + order[0]);
    }
    if constexpr (Loaded) {
        // One cooperatively resident CTA per SM on average. All background
        // warps start together and keep streaming until the last timed load.
        cooperative_groups::this_grid().sync();
        if (tid >= 32) {
            unsigned width = gridDim.x * blockDim.x;
            unsigned sum = 0, batch = 0, requests = 0;
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> done(*load.done);
            do {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    sum += sum4(load_cg(load.data + (batch + j) * width + tid));
                batch += 16;
                if (batch == load.batches) batch = 0;
                requests += 16;
            } while (!done.load(cuda::memory_order_relaxed));
            if (sum != requests * sum4(pattern(tid))) atomicAdd(load.errors, 1u);
            return;
        }
    }
    if (tid != 0) return;
    Address p = chase<L>(first, warm);
    Address begin = stamp(p);
    p = chase<L>(p + (begin >> 63), steps);
    Address end = stamp(p);
    if constexpr (Loaded) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> done(*load.done);
        done.store(1, cuda::memory_order_relaxed);
    }
    if constexpr (L == smem) p = (p - __cvta_generic_to_shared(links + 1)) / sizeof(unsigned);
    *out = {end - begin, p};
}

template<Level L, bool Loaded = false>
void latency(const char *name, unsigned bytes) {
    probe(std::string("latency_") + name, 0, 0, [=]() -> double {
#ifdef SIM_CHASE
        constexpr int repeats = 1;
#else
        constexpr int repeats = 5;
#endif
        unsigned n = L == smem ? shared_nodes : bytes / line;
        std::vector<unsigned> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::shuffle(order.begin(), order.end(), std::mt19937(314159));
        auto indices = static_cast<unsigned *>(alloc_mem(n * sizeof(unsigned)));
        OK(cudaMemcpy(indices, order.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice));
        Address *chain = nullptr;
        if constexpr (L != smem) {
            chain = static_cast<Address *>(alloc_mem(bytes));
#ifdef SIM_CHASE
            // Mirror link_chain without a setup kernel or cache prefill.
            std::vector<Address> links(bytes / sizeof(Address));
            for (unsigned i = 0; i < n; ++i)
                links[order[i] * (line / sizeof(Address))] = reinterpret_cast<Address>(
                    chain + order[(i + 1) % n] * (line / sizeof(Address)));
            OK(cudaMemcpy(chain, links.data(), bytes, cudaMemcpyHostToDevice));
#else
            link_chain<<<(n + 255) / 256, 256>>>(chain, indices, n);
#endif
        }
        auto samples = static_cast<Sample *>(alloc_mem(repeats * sizeof(Sample)));
        Load load{};
        int blocks = 1;
        if constexpr (Loaded) {
            int device;
            OK(cudaGetDevice(&device));
            OK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, device));
            unsigned width = blocks * chase_threads;
            unsigned target = (L == hbm ? 256 : 8) * MiB;
            load.batches = ((target / sizeof(uint4) / width + 15) / 16) * 16;
            load.data = vectors(width * load.batches, width);
            load.done = static_cast<unsigned *>(alloc_mem(sizeof(unsigned)));
            load.errors = static_cast<unsigned *>(alloc_mem(sizeof(unsigned)));
            OK(cudaMemset(load.errors, 0, sizeof(unsigned)));
        }
        // Warm the entire small ring in the same thread (and on the same
        // SM). HBM starts cold, walks distinct lines and never wraps.
        unsigned warm = L == hbm ? 512 : n;
        auto address = [&](unsigned i) -> Address {
            return L == smem ? order[i] : reinterpret_cast<Address>(chain + order[i] * (line / 8));
        };
        auto launch = [&](int i) {
            Address first = address(0);
            auto slot = samples + i;
            if constexpr (Loaded) {
                void *args[] = {&indices, &first, &warm, &slot, &load};
                OK(cudaLaunchCooperativeKernel((void *)latency_kernel<L, true>, blocks, chase_threads, args));
            } else {
                latency_kernel<L, false><<<1, 32>>>(indices, first, warm, slot, load);
            }
        };
        double us;
#ifdef SIM_CHASE
        static_assert(!Loaded);
        us = conditioned_us(repeats, [] {}, launch);
#else
        if constexpr (L == hbm) {
            Scrub scrub;
            us = conditioned_us(repeats, [&] {
                if constexpr (Loaded) OK(cudaMemset(load.done, 0, sizeof(unsigned)));
                scrub.run();
            }, launch);
        } else {
            us = conditioned_us(repeats, [&] {
                if constexpr (Loaded) OK(cudaMemset(load.done, 0, sizeof(unsigned)));
            }, launch);
        }
#endif
        Sample result[repeats];
        OK(cudaMemcpy(result, samples, sizeof(result), cudaMemcpyDeviceToHost));
        Address expected = address((warm + steps) % n);
        double cycles = 0;
        for (int i = 0; i < repeats; ++i) {
            if (result[i].last != expected) mismatch("Pointer chase", i, result[i].last, expected);
            if (!result[i].cycles) mismatch("Empty latency interval", i, 0, 1);
            cycles += result[i].cycles;
        }
        if constexpr (Loaded) {
            unsigned bad;
            OK(cudaMemcpy(&bad, load.errors, sizeof(bad), cudaMemcpyDeviceToHost));
            if (bad) mismatch("Background checksums", 0, bad, 0);
            OK(cudaFree(load.errors));
            OK(cudaFree(load.done));
            OK(cudaFree(const_cast<uint4 *>(load.data)));
        }
        OK(cudaFree(samples));
        if (chain) OK(cudaFree(chain));
        OK(cudaFree(indices));
        std::printf("CYCLES=%.6f\n", cycles / (repeats * steps));
        return us;
    });
}
}  // namespace

void suite() {
#ifndef SIM_CHASE
    for (int blocks : {1, 2, 4, 8, 16, 32, 64, 132, 264, 528}) noc(blocks);
    for (int warps : {1, 2, 8}) noc(132, warps);
    noc<1>(); noc<2>(); noc<8>(); noc<16>();
    noc<4, 2>(); noc<4, 4>(); noc<4, 8>(); noc<4, 16>();
    for (int stripes : {33, 1}) noc(132, 4, stripes);
    noc<4, 1, read_only>(); noc<4, 1, write_only>(); noc<4, 1, mixed>();

#endif
    latency<smem>("shared_4kib", 4096);
    latency<l1>("l1_16kib", 16384);
    latency<l2>("l2_1mib", MiB);
    latency<hbm>("hbm_256mib", 256 * MiB);
#ifndef SIM_CHASE
    latency<l2, true>("loaded_l2_1mib", MiB);
    latency<hbm, true>("loaded_hbm_256mib", 256 * MiB);

    for (int mib : {1, 4, 8, 16, 24, 32, 40, 44, 48, 50, 52, 56, 64, 80, 128}) {
        cache(mib, "cold", 0);
        cache(mib, "second", 1);
        cache(mib, "steady", 8);
        cache(mib, "evict16mib", 1, 16);
    }
#endif
}
