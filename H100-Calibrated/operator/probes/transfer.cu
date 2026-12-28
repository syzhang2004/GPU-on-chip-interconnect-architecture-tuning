#include "suite.cuh"

namespace {
constexpr int KiB = 1024;
constexpr int warmups = 2, repeats = 5, launches = warmups + repeats;
constexpr int row_bytes = 256;

__host__ __device__ unsigned pattern(unsigned i) {
    unsigned x = (i + 1) * 0x9e3779b9u;
    return (x ^ (x >> 16)) * 0x85ebca6bu;
}

__global__ void fill_words(unsigned *data, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) data[i] = pattern(i);
}

// The two maps cover the same packed bytes. A 3D tile spans two planes;
// its tile index advances z instead of y. No swizzle or L2 promotion.
CUtensorMap tensor_map(unsigned *data, int rank, int bytes, int tiles) {
    cuuint32_t rows = bytes / row_bytes;
    cuuint32_t box[] = {row_bytes / 4, rank == 2 ? rows : rows / 2, 2};
    cuuint64_t dims[] = {box[0], rank == 2 ? rows * tiles : box[1], 2u * tiles};
    cuuint64_t strides[] = {row_bytes, row_bytes * box[1]};
    cuuint32_t steps[] = {1, 1, 1};
    alignas(64) CUtensorMap map;
    OK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, rank, data,
        dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

__device__ __forceinline__ void init_barrier(unsigned bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void wait_phase(unsigned bar, int phase) {
    int ready;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                     " selp.u32 %0, 1, 0, p; }"
                     : "=r"(ready) : "r"(bar), "r"(phase) : "memory");
    } while (!ready);
}

using Cycles = unsigned long long;
constexpr int barrier_iters = 2048;

__global__ void barrier_cost(Cycles *elapsed) {
    __shared__ uint64_t barrier;
    unsigned bar = __cvta_generic_to_shared(&barrier);
    init_barrier(bar);
    Cycles start = clock64();
    #pragma unroll 1
    for (int i = 0; i < barrier_iters; ++i) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
        wait_phase(bar, i & 1);
    }
    *elapsed = clock64() - start;
}

template<int Count>
void report_cycles(const Cycles *measured, int ops) {
    Cycles samples[Count];
    OK(cudaMemcpy(samples, measured, sizeof(samples), cudaMemcpyDeviceToHost));
    double total = 0;
    for (Cycles c : samples) {
        if (!c) {
            std::fprintf(stderr, "Empty latency interval\n");
            std::exit(3);
        }
        total += c;
    }
    std::printf("CYCLES=%.6f\n", total / (Count * ops));
}

template<int Rank>
__device__ __forceinline__ void issue_load(const CUtensorMap *map, int tile, int bytes,
                                           unsigned dst, unsigned bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
    if constexpr (Rank == 2) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%4, %2}], [%3];"
                     :: "r"(dst), "l"(map), "r"(tile * (bytes / row_bytes)), "r"(bar), "r"(0) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%4, %4, %2}], [%3];"
                     :: "r"(dst), "l"(map), "r"(2 * tile), "r"(bar), "r"(0) : "memory");
    }
}

// At each step a CTA visits its own tile in a stripe across the grid.
// Per-CTA window lengths are powers of two, including the one-pass cold case.
struct Window {
    int base, mask, steps;
    __device__ __forceinline__ int tile(int i) const {
        return base + (i & mask) * gridDim.x + blockIdx.x;
    }
};

template<int Rank, int Depth>
__global__ void tma_load(const __grid_constant__ CUtensorMap map, Window w, int bytes,
                         uint2 *samples, Cycles *elapsed) {
    extern __shared__ __align__(128) unsigned smem[];
    __shared__ uint64_t barriers[Depth];
    unsigned dst = __cvta_generic_to_shared(smem);
    unsigned bar = __cvta_generic_to_shared(barriers);
    #pragma unroll
    for (int s = 0; s < Depth; ++s) init_barrier(bar + 8 * s);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    // One issuer, no consumers. Refill each slot as soon as its previous
    // transaction completes; each barrier changes parity independently.
    Cycles start = clock64();
    #pragma unroll
    for (int s = 0; s < Depth; ++s)
        issue_load<Rank>(&map, w.tile(s), bytes, dst + s * bytes, bar + 8 * s);
    #pragma unroll 1
    for (int i = Depth; i < w.steps; ++i) {
        int slot = i % Depth;
        unsigned b = bar + 8 * slot;
        wait_phase(b, (i / Depth - 1) & 1);
        issue_load<Rank>(&map, w.tile(i), bytes, dst + slot * bytes, b);
    }
    #pragma unroll
    for (int s = 0; s < Depth; ++s) wait_phase(bar + 8 * s, (w.steps / Depth - 1) & 1);
    if (elapsed) *elapsed = clock64() - start;

    // Read both ends of every drained slot, outside the cycle interval.
    #pragma unroll
    for (int s = 0; s < Depth; ++s) {
        int words = bytes / 4;
        samples[blockIdx.x * Depth + s] = make_uint2(smem[s * words], smem[(s + 1) * words - 1]);
    }
}

// Same 8 KiB stripes and traffic count as noc_tma. Four independent .cg
// loads per thread, bypassing L1. Consume every word in the checksum.
constexpr int lanes = 128, noc_bytes = 8 * KiB;
__global__ void noc_ldg(const uint4 *data, Window w, unsigned *out) {
    unsigned sum = 0;
    #pragma unroll 1
    for (int i = 0; i < w.steps; ++i) {
        const uint4 *p = data + w.tile(i) * (noc_bytes / sizeof(uint4)) + threadIdx.x;
        uint4 v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w)
                         : "l"(p + j * lanes) : "memory");
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum += v[j].x + v[j].y + v[j].z + v[j].w;
    }
    out[blockIdx.x * lanes + threadIdx.x] = sum;
}

__global__ void check_ldg(Window w, const unsigned *out, unsigned *error) {
    unsigned sum = 0;
    for (int i = 0; i <= w.mask; ++i) {
        int first = w.tile(i) * (noc_bytes / 4);
        for (int j = 0; j < noc_bytes / 4; j += 4 * lanes)
            for (int k = 0; k < 4; ++k) sum += pattern(first + j + 4 * threadIdx.x + k);
    }
    if (out[blockIdx.x * lanes + threadIdx.x] != sum * (w.steps / (w.mask + 1)))
        atomicExch(error, 1u);
}

void check_error(unsigned *error) {
    unsigned failed;
    OK(cudaMemcpy(&failed, error, sizeof(failed), cudaMemcpyDeviceToHost));
    if (failed) {
        std::fprintf(stderr, "Transfer data mismatch\n");
        std::exit(3);
    }
    OK(cudaFree(error));
}

// Rank 0 selects ordinary loads. Each cold launch (warmups included) has
// disjoint addresses. Stream through a separate 96 MiB after initialization
// so even tiny one-CTA inputs start outside the H100's 50 MiB L2.
template<int Rank, int Depth>
void load_case(const char *prefix, bool cold, int kib, int blocks, bool latency = false) {
    const int bytes = kib * KiB;
    const int steps = latency ? 128 : 512 / kib;
    const int window = cold ? steps : 128 / kib;
    const int tiles = blocks * window;
    std::string name = std::string(prefix) + (cold ? "_hbm" : "_l2");
    // Both NoC paths have a fixed tile geometry; preserve identical suffixes.
    if (name.compare(0, 4, "tma_") == 0)
        name += "_" + std::to_string(Rank) + "d_inflight" + std::to_string(Depth);
    name += "_" + std::to_string(kib) + "kib_cta" + std::to_string(blocks);
    probe(name, uint64_t(bytes) * steps * blocks, 0, [=]() -> double {
#ifdef SIM_TMA_LOAD
        const int warmups = cold ? 0 : 1, repeats = 1, launches = warmups + repeats;
#endif
        int total_tiles = tiles * (cold ? launches : 1);
        int words = total_tiles * (bytes / 4);
#ifdef SIM_TMA_LOAD
        // The simulation profile disables memcpy cache prefill. Keep setup
        // outside the simulated kernel stream so cold reads start in HBM.
        auto data = static_cast<unsigned *>(alloc_mem(size_t(words) * 4));
        {
            std::vector<unsigned> input(words);
            for (int i = 0; i < words; ++i) input[i] = pattern(i);
            OK(cudaMemcpy(data, input.data(), size_t(words) * 4, cudaMemcpyHostToDevice));
        }
#else
        int flush_words = cold ? 96 * KiB * KiB / 4 : 0;
        auto data = static_cast<unsigned *>(alloc_mem(size_t(words + flush_words) * 4));
        fill_words<<<words / 256, 256>>>(data, words);
        if (cold) fill_words<<<flush_words / 256, 256>>>(data + words, flush_words);
#endif
        int launch = 0;
        auto region = [=](int i) { return Window{cold ? i * tiles : 0, window - 1, steps}; };
        double us;
        if constexpr (Rank) {
            auto map = tensor_map(data, Rank, bytes, total_tiles);
            int smem = bytes * Depth;
            if (smem > 48 * KiB)
                OK(cudaFuncSetAttribute(tma_load<Rank, Depth>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            std::vector<uint2> samples(launches * blocks * Depth);
            auto out = static_cast<uint2 *>(alloc_mem(samples.size() * sizeof(uint2)));
            auto cycles = latency ? static_cast<Cycles *>(alloc_mem(launches * sizeof(Cycles))) : nullptr;
            us = bench_us([&] {
                int i = launch++;
                tma_load<Rank, Depth><<<blocks, 1, smem>>>(map, region(i), bytes,
                    out + i * blocks * Depth, latency ? cycles + i : nullptr);
            }, warmups, repeats);
            OK(cudaMemcpy(samples.data(), out, samples.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
            for (int i = 0; i < launches; ++i) {
                for (int j = 0; j < blocks * Depth; ++j) {
                    int tile = region(i).base + (window - Depth + j % Depth) * blocks + j / Depth;
                    uint2 got = samples[i * blocks * Depth + j];
                    if (got.x != pattern(tile * (bytes / 4)) || got.y != pattern((tile + 1) * (bytes / 4) - 1)) {
                        std::fprintf(stderr, "TMA load mismatch at tile %d\n", tile);
                        std::exit(3);
                    }
                }
            }
            if (latency) {
                report_cycles<repeats>(cycles + warmups, steps);
                OK(cudaFree(cycles));
            }
            OK(cudaFree(out));
        } else {
            auto out = static_cast<unsigned *>(alloc_mem(blocks * lanes * 4));
            us = bench_us([&] {
                noc_ldg<<<blocks, lanes>>>(reinterpret_cast<const uint4 *>(data), region(launch++), out);
            }, warmups, repeats);
            auto error = static_cast<unsigned *>(alloc_mem(sizeof(unsigned)));
            OK(cudaMemset(error, 0, sizeof(unsigned)));
            check_ldg<<<blocks, lanes>>>(region(launches - 1), out, error);
            check_error(error);
            OK(cudaFree(out));
        }
        OK(cudaFree(data));
        return us;
    });
}

// A single immutable source per CTA. The proxy fence publishes all lanes'
// shared writes before the issuer commits groups of two nonoverlapping stores.
__global__ void tma_store(const __grid_constant__ CUtensorMap map, int bytes, int steps) {
    extern __shared__ __align__(128) unsigned smem[];
    for (int j = threadIdx.x; j < bytes / 4; j += blockDim.x)
        smem[j] = pattern(blockIdx.x * (bytes / 4) + j);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x) return;
    unsigned src = __cvta_generic_to_shared(smem);
    for (int i = 0; i < steps; i += 2) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row = ((i + s) * gridDim.x + blockIdx.x) * (bytes / row_bytes);
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%3, %1}], [%2];"
                         :: "l"(&map), "r"(row), "r"(src), "r"(0) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;" ::: "memory");
    }
}

__global__ void check_store(const unsigned *data, int tile_words, int blocks, unsigned *error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int src = (i / tile_words % blocks) * tile_words + i % tile_words;
    if (data[i] != pattern(src)) atomicExch(error, 1u);
}

void store_case(int kib) {
    constexpr int blocks = 132, total = blocks * KiB * KiB;
    int bytes = kib * KiB;
    probe("tma_store_2d_inflight2_" + std::to_string(kib) + "kib_cta132", total, 0, [=]() -> double {
        auto data = static_cast<unsigned *>(alloc_mem(total));
        OK(cudaMemset(data, 0, total));
        auto map = tensor_map(data, 2, bytes, total / bytes);
        if (bytes > 48 * KiB)
            OK(cudaFuncSetAttribute(tma_store, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        double us = bench_us([&] {
            tma_store<<<blocks, lanes, bytes>>>(map, bytes, KiB / kib);
        }, warmups, repeats);
        auto error = static_cast<unsigned *>(alloc_mem(sizeof(unsigned)));
        OK(cudaMemset(error, 0, sizeof(unsigned)));
        check_store<<<total / 4 / 256, 256>>>(data, bytes / 4, blocks, error);
        check_error(error);
        OK(cudaFree(data));
        return us;
    });
}
} // namespace

void suite() {
#ifdef SIM_TMA_LOAD
    for (bool cold : {false, true}) {
        for (int kib : {2, 4, 8, 16, 32, 64}) {
            load_case<2, 1>("tma_latency", cold, kib, 1, true);
            load_case<2, 2>("tma_load", cold, kib, 132);
        }
        load_case<2, 1>("tma_load", cold, 8, 132);
        load_case<2, 4>("tma_load", cold, 8, 132);
        load_case<2, 8>("tma_load", cold, 8, 132);
        for (int blocks : {1, 8, 32, 264})
            load_case<2, 2>("tma_load", cold, 8, blocks);
    }
#else
    probe("tma_mbarrier_arrive_wait", 0, 0, []() -> double {
        auto cycles = static_cast<Cycles *>(alloc_mem(launches * sizeof(Cycles)));
        int i = 0;
        double us = bench_us([&] { barrier_cost<<<1, 1>>>(cycles + i++); }, warmups, repeats);
        report_cycles<repeats>(cycles + warmups, barrier_iters);
        OK(cudaFree(cycles));
        return us;
    });
    for (int kib : {2, 4, 8, 16, 32, 64}) store_case(kib);
    for (bool cold : {false, true}) {
        for (int kib : {2, 4, 8, 16, 32, 64}) {
            load_case<2, 1>("tma_latency", cold, kib, 1, true);
            load_case<2, 2>("tma_load", cold, kib, 132);
        }
        load_case<3, 2>("tma_load", cold, 8, 132);
        load_case<2, 1>("tma_load", cold, 8, 132);
        load_case<2, 4>("tma_load", cold, 8, 132);
        load_case<2, 8>("tma_load", cold, 8, 132);
        for (int blocks : {1, 8, 32, 132, 264}) {
            if (blocks != 132) load_case<2, 2>("tma_load", cold, 8, blocks);
            load_case<2, 4>("noc_tma", cold, 8, blocks);
            load_case<0, 0>("noc_ldg", cold, 8, blocks);
        }
    }
#endif
}
