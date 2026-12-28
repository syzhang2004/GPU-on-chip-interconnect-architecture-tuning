#include "suite.cuh"
#include <cute/arch/mma_sm90_gmma.hpp>
#include <type_traits>
#include <utility>

namespace {
constexpr int blocks = 132;  // One CTA per SM on H100 SXM, also for the contention sweep.
constexpr int warmups = 2, repeats = 20;
constexpr int wg_ops = 1024, warp_ops = 8192;

// Nonuniform half inputs. Even the longest chain sums to <= 8192*16*8*8,
// so every partial sum is an exact FP32 integer.
__host__ __device__ int element(int row, int k) {
    return 1 + ((0x9e3779b9u * (row * 16 + k + 1)) >> 29);
}

__device__ __forceinline__ uint32_t pair_bits(int row, int k) {
    uint32_t lo = __half_as_ushort(__float2half_rn(element(row, k)));
    uint32_t hi = __half_as_ushort(__float2half_rn(element(row, k + 1)));
    return lo | (hi << 16);
}

// Register A is the same m16k16 fragment per warp for RS and mma.sync.
__device__ __forceinline__ void make_a(uint32_t (&a)[4], int lane) {
    int row = 16 * (lane / 32) + (lane % 32) / 4;
    int k = 2 * (lane % 4);
    a[0] = pair_bits(row, k);
    a[1] = pair_bits(row + 8, k);
    a[2] = pair_bits(row, k + 8);
    a[3] = pair_bits(row + 8, k + 8);
}

// Non-swizzled K-major A and B: [row/8][k/8][row%8][k%8].
__device__ __forceinline__ uint64_t make_tile(__half *tile, int rows) {
    for (int i = threadIdx.x; i < 16 * rows; i += blockDim.x) {
        int row = 8 * (i / 128) + (i / 8) % 8;
        int k = 8 * ((i / 64) % 2) + i % 8;
        tile[i] = __float2half_rn(element(row, k));
    }
    // Descriptor units are 16 bytes: +8 K advances 128 B, +8 rows 256 B.
    return (__cvta_generic_to_shared(tile) >> 4) | (8ull << 16) | (16ull << 32);
}

namespace gmma = cute::SM90::GMMA;
constexpr auto K = gmma::Major::K;

template<int N, bool RS, size_t... I>
__device__ __forceinline__ void issue(uint64_t da, uint64_t db, const uint32_t (&a)[4],
                                      float *c, std::index_sequence<I...>) {
    using Op64 = std::conditional_t<RS, gmma::MMA_64x64x16_F32F16F16_RS<K,K>,
                                         gmma::MMA_64x64x16_F32F16F16_SS<K,K>>;
    using Op128 = std::conditional_t<RS, gmma::MMA_64x128x16_F32F16F16_RS<K,K>,
                                          gmma::MMA_64x128x16_F32F16F16_SS<K,K>>;
    using Op256 = std::conditional_t<RS, gmma::MMA_64x256x16_F32F16F16_RS<K,K>,
                                          gmma::MMA_64x256x16_F32F16F16_SS<K,K>>;
    using Op = std::conditional_t<N == 64, Op64, std::conditional_t<N == 128, Op128, Op256>>;
    if constexpr (RS) Op::fma(a[0], a[1], a[2], a[3], db, c[I]...);
    else Op::fma(da, db, c[I]...);
}

__device__ __forceinline__ uint64_t cycle_counter() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory");
    return t;
}

template<int Acc, int Regs>
__device__ __forceinline__ void store(float *out, uint64_t *cycles, uint64_t begin,
                                      const float (&c)[Acc][Regs]) {
    uint64_t end = cycle_counter();
    if (cycles && threadIdx.x == 0) *cycles = end - begin;
    out += blockIdx.x * blockDim.x * Acc * Regs + threadIdx.x;
    #pragma unroll
    for (int j = 0; j < Acc; ++j) {
        #pragma unroll
        for (int i = 0; i < Regs; ++i) out[(j * Regs + i) * blockDim.x] = c[j][i];
    }
}

template<int N, bool RS, int Acc, int Wait>
__global__ void wgmma(float *out, uint64_t *cycles) {
    constexpr int regs = N / 2;
    __shared__ __align__(128) __half tile[(N + (RS ? 0 : 64)) * 16];
    uint64_t db = make_tile(tile, N), da = 0;
    uint32_t a[4];
    if constexpr (RS) make_a(a, threadIdx.x % 128);
    else da = make_tile(tile + 16 * N, 64);
    float c[Acc][regs] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if constexpr (RS) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) cute::warpgroup_fence_operand(a[i]);
    }
    #pragma unroll
    for (int j = 0; j < Acc; ++j) {
        #pragma unroll
        for (int i = 0; i < regs; ++i) cute::warpgroup_fence_operand(c[j][i]);
    }
    cute::warpgroup_arrive();
    uint64_t begin = cycle_counter();
    // One instruction per committed group. Wait=0 drains every operation;
    // larger depths allow outstanding WGMMA writes, with no scalar access to C.
    #pragma unroll 1
    for (int step = 0; step < wg_ops; step += 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            issue<N, RS>(da, db, a, c[j % Acc], std::make_index_sequence<regs>{});
            cute::warpgroup_commit_batch();
            cute::warpgroup_wait<Wait>();
        }
    }
    cute::warpgroup_wait<0>();
    store(out, cycles, begin, c);
}

template<int Acc>
__global__ void mma(float *out, uint64_t *cycles) {
    int lane = threadIdx.x % 32;
    uint32_t a[4];
    make_a(a, lane);
    uint32_t b0 = pair_bits(lane / 4, 2 * (lane % 4));
    uint32_t b1 = pair_bits(lane / 4, 2 * (lane % 4) + 8);
    float c[Acc][4] = {};
    __syncthreads();
    uint64_t begin = cycle_counter();
    #pragma unroll 1
    for (int step = 0; step < warp_ops; step += 16) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            auto &d = c[j % Acc];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
    }
    store(out, cycles, begin, c);
}

// Both instructions return a pair of columns per lane, at rows r and r+8,
// repeated for successive 8-column panels. Check every register of every CTA.
template<int M, int N, int Acc, int Ops, class Launch>
void tensor_case(std::string name, bool latency, int groups, Launch launch) {
    constexpr int lanes = 2 * M, regs = N / 2;
    int grid = latency ? 1 : blocks, threads = lanes * groups;
    name += "_cta" + std::to_string(grid);
    probe(name, 0, 2ull * M * N * 16 * Ops * groups * grid, [=]() -> double {
        size_t count = size_t(grid) * threads * Acc * regs;
        auto out = static_cast<float *>(alloc_mem(count * sizeof(float)));
        uint64_t *cycles = latency ? static_cast<uint64_t *>(alloc_mem(repeats * sizeof(uint64_t))) : nullptr;
        int sample = -warmups;
        double us = bench_us([&] {
            launch(grid, threads, out, latency && sample >= 0 ? cycles + sample : nullptr);
            ++sample;
        }, warmups, repeats);
        if (latency) {
            uint64_t samples[repeats];
            OK(cudaMemcpy(samples, cycles, sizeof(samples), cudaMemcpyDeviceToHost));
            OK(cudaFree(cycles));
            double total = 0;
            for (auto t : samples) {
                if (!t) {
                    std::fprintf(stderr, "Empty cycle interval for %s\n", name.c_str());
                    std::exit(3);
                }
                total += t;
            }
            std::printf("CYCLES=%.6f\n", total / (Ops * repeats));
        }
        std::vector<float> result(count);
        OK(cudaMemcpy(result.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost));
        OK(cudaFree(out));
        for (int i = 0; i < regs; ++i) {
            for (int lane = 0; lane < lanes; ++lane) {
                int row = 16 * (lane / 32) + (lane % 32) / 4 + 8 * ((i / 2) % 2);
                int col = 8 * (i / 4) + 2 * (lane % 4) + i % 2;
                int dot = 0;
                for (int k = 0; k < 16; ++k) dot += element(row, k) * element(col, k);
                float expected = dot * (Ops / Acc);
                for (int b = 0; b < grid * Acc; ++b) {
                    for (int t = lane; t < threads; t += lanes) {
                        float got = result[(b * regs + i) * threads + t];
                        if (got != expected) {
                            std::fprintf(stderr, "%s CTA %d acc %d thread %d reg %d: got %g expected %g\n",
                                         name.c_str(), b / Acc, b % Acc, t, i, got, expected);
                            std::exit(3);
                        }
                    }
                }
            }
        }
        return us;
    });
}

template<int N, bool RS, int Acc, int Wait>
void wg_case(int groups = 1, bool latency = false) {
    using std::to_string;
    std::string name = RS ? "wgmma_rs_m64n" : "wgmma_ss_m64n";
    name += to_string(N) + "k16_f16_f32_" + (latency ? "lat" : "tp") + "_acc" + to_string(Acc)
            + "_wait" + to_string(Wait) + "_wg" + to_string(groups);
    tensor_case<64, N, Acc, wg_ops>(name, latency, groups, [](int grid, int threads, float *out, uint64_t *cycles) {
        wgmma<N, RS, Acc, Wait><<<grid, threads>>>(out, cycles);
    });
}

template<int N, bool RS>
void wg_sweep() {
    wg_case<N, RS, 1, 0>(1, true);
    wg_case<N, RS, 1, 0>();
    wg_case<N, RS, 1, 1>();
    wg_case<N, RS, 1, 2>();
    wg_case<N, RS, 1, 3>();
    // N/2 FP32 registers per chain: 256 registers/thread is infeasible.
    if constexpr (N <= 128) wg_case<N, RS, 2, 3>();
    if constexpr (N == 64) wg_case<N, RS, 4, 3>();
    wg_case<N, RS, 1, 3>(2);
    // At N=256 four groups would use all 65536 CTA registers for C alone.
    if constexpr (N <= 128) wg_case<N, RS, 1, 3>(4);
}

template<int Acc>
void warp_case(bool latency = false) {
    int warps = latency ? 1 : 16;
    std::string name = "mma_m16n8k16_f16_f32_";
    name += std::string(latency ? "lat" : "tp") + "_acc" + std::to_string(Acc) + "_warps" + std::to_string(warps);
    tensor_case<16, 8, Acc, warp_ops>(name, latency, warps, [](int grid, int threads, float *out, uint64_t *cycles) {
        mma<Acc><<<grid, threads>>>(out, cycles);
    });
}
}  // namespace

void suite() {
    wg_sweep<64, false>();
    wg_sweep<64, true>();
    wg_sweep<128, false>();
    wg_sweep<128, true>();
    wg_sweep<256, false>();
    wg_sweep<256, true>();
    warp_case<1>(true);
    warp_case<1>();
    warp_case<2>();
    warp_case<4>();
    warp_case<8>();
}
