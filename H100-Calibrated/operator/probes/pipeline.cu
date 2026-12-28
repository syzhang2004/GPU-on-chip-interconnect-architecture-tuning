#include "suite.cuh"

namespace {
enum class Mode { Copy, Compute, Coupled, Check };

__device__ __forceinline__ unsigned shared_addr(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// Each 64-column FP16 panel is 128B-swizzled and starts on a 1 KiB
// boundary. For K-major A and B the next eight rows are 1024 bytes away.
__device__ __forceinline__ uint64_t descriptor(const __half *p) {
    return (1ull << 62) | (64ull << 32) | (1ull << 16) | (shared_addr(p) >> 4);
}

__device__ __forceinline__ void mma(float *d, uint64_t a, uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32,%33,p,1,1,0,0; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(a), "l"(b) : "memory");
}

__device__ __forceinline__ void load_panel(__half *dst, const CUtensorMap *map,
                                           int k, int row, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];"
                 :: "r"(shared_addr(dst)), "l"(map), "r"(k), "r"(row), "r"(bar) : "memory");
}

template<int M, int N, int BK>
__device__ __forceinline__ void issue(__half *dst, unsigned bar, const CUtensorMap *a,
                                      const CUtensorMap *b, int tile, int launch, int batch) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"((M+N)*BK*2) : "memory");
    // Keep the true K in the tensor maps. At K=2880, BK=128, the second
    // panel of the last tile is entirely OOB and must still complete its tx.
    #pragma unroll
    for (int p = 0; p < BK; p += 64) {
        load_panel(dst + M*p, a, tile*BK+p, launch*M, bar);
        load_panel(dst + M*BK + N*p, b, tile*BK+p, batch*N, bar);
    }
}

__device__ __forceinline__ void wait_ready(unsigned bar, int phase) {
    asm volatile("{ .reg .pred done;\n"
                 "again: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra again; }" :: "r"(bar), "r"(phase) : "memory");
}

__device__ __forceinline__ void store_tile(const CUtensorMap *map, float *src, int row) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (!threadIdx.x) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
                     "[%0, {0,%1}], [%2];\n"
                     "cp.async.bulk.commit_group;\n"
                     "cp.async.bulk.wait_group 0;"
                     :: "l"(map), "r"(row), "r"(shared_addr(src)) : "memory");
    }
    __syncthreads();
}

// Performance inputs repeat across K, so compute_only can seed a single
// resident tile before its loop with exactly the same operand values.
__host__ __device__ int perf_value(int row) { return 1 + row % 31; }

template<int M, int N, int BK, Mode mode>
__global__ void pipeline(const __grid_constant__ CUtensorMap a,
                         const __grid_constant__ CUtensorMap b,
                         const __grid_constant__ CUtensorMap c,
                         float *out, unsigned *status, int k, int stages,
                         int launch, bool tma_store) {
    constexpr int elements = (M + N) * BK;
    constexpr bool copy = mode != Mode::Compute;
    constexpr bool compute = mode != Mode::Copy;
    extern __shared__ __align__(1024) __half ring[];
    __shared__ uint64_t ready[5];
    const int t = threadIdx.x;
    const int batch = launch * gridDim.x + blockIdx.x;
    const int tiles = (k + BK - 1) / BK;
    if constexpr (copy) {
        if (!t) {
            for (int s = 0; s < stages; ++s)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                             :: "r"(shared_addr(ready+s)) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (!t) {
            for (int s = 0; s < stages && s < tiles; ++s)
                issue<M,N,BK>(ring + s*elements, shared_addr(ready+s), &a, &b, s, launch, batch);
        }
    } else {
        for (int i = t; i < elements/8; i += blockDim.x) {
            int row = i < M*BK/8 ? i/8 % M : (i-M*BK/8)/8 % N;
            unsigned x = __half_as_ushort(__float2half(float(perf_value(row))));
            x |= x << 16;
            reinterpret_cast<uint4 *>(ring)[i] = make_uint4(x,x,x,x);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }

    // One warpgroup per 64 rows. A slot is released only after all groups
    // have finished reading it; the refill overlaps work on subsequent slots.
    float accum[N/64][32] = {};
    unsigned checksum = 0;
    int slot = 0, phase = 0;
    #pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const __half *sa = ring + slot*elements;
        const __half *sb = sa + M*BK;
        if constexpr (copy) wait_ready(shared_addr(ready+slot), phase);
        if constexpr (mode == Mode::Check && BK == 128) {
            // Check both operands directly: a zero from one side could hide
            // the other side's stale panel in the matrix product.
            if (tile*BK + 64 == k) {
                for (int i = t; i < M*64; i += blockDim.x) {
                    if (__half_as_ushort(sa[M*64+i])) atomicOr(status+batch, 1u);
                    if (__half_as_ushort(sb[N*64+i])) atomicOr(status+batch, 2u);
                }
            }
        }
        if constexpr (compute) {
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for (int p = 0; p < BK; p += 16) {
                auto ad = descriptor(sa + (p/64)*M*64 + (t/128)*64*64 + p%64);
                #pragma unroll
                for (int n = 0; n < N/64; ++n)
                    mma(accum[n], ad, descriptor(sb + (p/64)*N*64 + n*64*64 + p%64));
            }
            asm volatile("wgmma.commit_group.sync.aligned;\n"
                         "wgmma.wait_group.sync.aligned 0;" ::: "memory");
        } else if (!t) {
            #pragma unroll
            for (int p = 0; p < BK; p += 64)
                checksum += __half_as_ushort(sa[M*p]) + __half_as_ushort(sb[N*p]);
        }
        __syncthreads();
        if constexpr (copy) {
            if (!t && tile + stages < tiles)
                issue<M,N,BK>(ring + slot*elements, shared_addr(ready+slot), &a, &b,
                              tile + stages, launch, batch);
            if (++slot == stages) { slot = 0; phase ^= 1; }
        }
    }
    if constexpr (!compute) {
        if (!t) status[batch] = checksum;
    } else {
        // A check tile is 64x64 FP32: it fits even the smallest drained slot.
        float *dst = out + batch*M*N;
        if constexpr (mode == Mode::Check)
            if (tma_store) dst = reinterpret_cast<float *>(ring);
        const int row = (t/32)*16 + (t%32)/4;
        const int col = (t%4)*2;
        #pragma unroll
        for (int n = 0; n < N/64; ++n) {
            #pragma unroll
            for (int j = 0; j < 32; ++j)
                dst[(row + j%4/2*8)*N + n*64 + col + j/4*8 + j%2] = accum[n][j];
        }
        if constexpr (mode == Mode::Check)
            if (tma_store) store_tile(&c, dst, batch*M);
    }
}

CUtensorMap tensor_map(void *ptr, int rows, int cols, int height, bool output = false) {
    cuuint64_t dims[] = {cuuint64_t(cols), cuuint64_t(rows)};
    cuuint64_t stride = cols * (output ? sizeof(float) : sizeof(__half));
    cuuint32_t box[] = {64, cuuint32_t(height)}, steps[] = {1,1};
    CUtensorMap map{};
    OK(cuTensorMapEncodeTiled(&map, output ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                               2, ptr, dims, &stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               output ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

// Each 64-wide K panel gets a distinct signature. Row i doubles panel i's
// weight on the first launch, with a different baseline on later launches.
// Column 0 tags K, column 1 tags the launch/CTA, others mix both indices.
int tag(int batch, int col, int panel) {
    if (col == 0) return panel + 1;
    if (col == 1) return batch + 1;
    unsigned x = (batch*64 + col)*64 + panel + 1;
    return 1 + ((x * 0x9e3779b9u) >> 25);
}

__half *operand(int rows, int count, int k, bool check, bool left) {
    std::vector<__half> data(size_t(rows)*count*k);
    for (int b = 0; b < count; ++b) {
        for (int row = 0; row < rows; ++row) {
            __half *dst = data.data() + (b*rows+row)*k;
            if (!check) {
                std::fill_n(dst, k, __float2half(float(perf_value(row))));
                continue;
            }
            for (int p = 0; p < k/64; ++p) {
                for (int j = 0; j < 8; ++j) {
                    int v = left ? (b + 1 + (row == p)) * (j + 1) : tag(b,row,p) + j;
                    std::fill_n(dst + p*64 + j*8, 8, __float2half(float(v)));
                }
            }
        }
    }
    size_t bytes = data.size()*sizeof(__half);
    auto *dev = static_cast<__half *>(alloc_mem(bytes));
    OK(cudaMemcpy(dev, data.data(), bytes, cudaMemcpyHostToDevice));
    return dev;
}

void validate(float *out, unsigned *status, int m, int n, int k, int blocks, int launches, Mode mode) {
    int count = blocks * launches;
    std::vector<unsigned> flags(count);
    OK(cudaMemcpy(flags.data(), status, count*sizeof(unsigned), cudaMemcpyDeviceToHost));
    std::vector<float> host;
    if (mode != Mode::Copy) {
        host.resize(count*m*n);
        OK(cudaMemcpy(host.data(), out, host.size()*sizeof(float), cudaMemcpyDeviceToHost));
    }
    for (int b = 0; b < count; ++b) {
        int launch = b/blocks, cta = b%blocks;
        unsigned expected_flag = mode == Mode::Copy ? 2*(k/64)*__half_as_ushort(__float2half(1.f)) : 0;
        if (flags[b] != expected_flag) {
            std::fprintf(stderr, "Launch %d CTA %d: %s %u expected %u\n", launch+1, cta,
                         mode == Mode::Copy ? "copy checksum" : "OOB failure mask (A=1 B=2)",
                         flags[b], expected_flag);
            std::exit(3);
        }
        if (mode == Mode::Copy) continue;
        for (int col = 0; col < n; ++col) {
            // 8 identical entries per j: sum_j (j+1)(tag+j) = 36*tag+168.
            // These sums and all intermediate products are exact FP32 integers.
            auto panel = [&](int p) { return 8 * (36 * tag(b,col,p) + 168); };
            int base = 0;
            if (mode == Mode::Check)
                for (int p = 0; p < k/64; ++p) base += panel(p);
            for (int row = 0; row < m; ++row) {
                int expected = mode == Mode::Check
                    ? (launch+1)*base + (row < k/64 ? panel(row) : 0)
                    : k * perf_value(row) * perf_value(col);
                float got = host[(b*m+row)*n+col];
                if (got != expected) {
                    std::fprintf(stderr, "Launch %d CTA %d row %d col %d: got %g expected %d\n",
                                 launch+1, cta, row, col, got, expected);
                    std::exit(3);
                }
            }
        }
    }
}

template<int M, int N, int BK, Mode mode>
void add(std::string name, int k, int stages, int blocks = 1, int launches = 1, bool tma_store = false) {
    constexpr bool check = mode == Mode::Check;
    constexpr bool copy = mode != Mode::Compute;
    constexpr bool compute = mode != Mode::Copy;
    using std::to_string;
    name += "_m" + to_string(M) + "_n" + to_string(N) + "_bk" + to_string(BK)
          + "_k" + to_string(k) + "_s" + to_string(stages) + "_cta" + to_string(blocks);
    if (check) name += "_launch" + to_string(launches) + (tma_store ? "_tma_store" : "_store");
    uint64_t bytes = copy ? 2ull*(M+N)*k*blocks : 0;
    uint64_t flops = compute ? 2ull*M*N*k*blocks : 0;
    probe(name, bytes, flops, [=]() -> double {
        int count = blocks * launches;
        __half *a = nullptr, *b = nullptr;
        CUtensorMap ma{}, mb{}, mc{};
        if constexpr (copy) {
            a = operand(M, launches, k, check, true);
            b = operand(N, count, k, check, false);
            ma = tensor_map(a, M*launches, k, M);
            mb = tensor_map(b, N*count, k, N);
        }
        auto *status = static_cast<unsigned *>(alloc_mem(count*sizeof(unsigned)));
        OK(cudaMemset(status, 0, count*sizeof(unsigned)));
        float *out = nullptr;
        if constexpr (compute) {
            size_t size = count*M*N*sizeof(float);
            out = static_cast<float *>(alloc_mem(size));
            OK(cudaMemset(out, 0xff, size));
            if (tma_store) mc = tensor_map(out, count*M, N, M, true);
        }
        int smem = (M+N)*BK*stages*sizeof(__half);
        OK(cudaFuncSetAttribute((pipeline<M,N,BK,mode>), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        // No implicit warmups or intervening synchronizations on check cases.
        // Separate output slots retain the first, second and third launch.
        int index = 0;
        double us = bench_us([&] {
            pipeline<M,N,BK,mode><<<blocks, 128*(M/64), smem>>>(
                ma, mb, mc, out, status, k, stages, check ? index++ : 0, tma_store);
        }, check ? 0 : 2, check ? launches : 20);
        validate(out, status, M, N, k, blocks, launches, mode);
        OK(cudaFree(status));
        if (out) OK(cudaFree(out));
        if (a) OK(cudaFree(a));
        if (b) OK(cudaFree(b));
        return us;
    });
}

template<int M, int N, int BK>
void overlap() {
    // Subtract the paired K lengths to remove launch, fill/drain and store
    // costs. Keep one CTA and a hot working set across every mode.
    for (int k : {4096, 8192}) {
        add<M,N,BK,Mode::Copy>("pipe_copy_only", k, 1);
        add<M,N,BK,Mode::Compute>("pipe_compute_only", k, 1);
        add<M,N,BK,Mode::Coupled>("pipe_serial", k, 1);
        for (int s = 2; s <= 5 && s*(M+N)*BK*2 <= 227*1024; ++s)
            add<M,N,BK,Mode::Coupled>("pipe_pipeline", k, s);
    }
}

template<int BK>
void check_case(int k, int stages = 4, int blocks = 1, int launches = 3, bool tma = false) {
    add<64,64,BK,Mode::Check>("check", k, stages, blocks, launches, tma);
}
}  // namespace

void suite() {
    // Probe both boundaries of a 4-stage ring, then isolate individual
    // variables at the two problematic K lengths rather than a Cartesian grid.
    for (int k : {128,256,384,512,640,2816,2880,2944,4096}) {
        check_case<64>(k);
        check_case<128>(k);
    }
    for (int k : {2880,4096}) {
        for (int s : {1,2,3,5}) {
            check_case<64>(k, s);
            check_case<128>(k, s);
        }
        for (int launches : {1,2}) check_case<128>(k, 4, 1, launches);
        for (int blocks : {1,2,90,96}) {
            if (blocks != 1) check_case<128>(k, 4, blocks);
            check_case<128>(k, 4, blocks, 3, true);
        }
    }
    overlap<64,64,128>();
    overlap<64,128,128>();
    overlap<128,128,64>();
    overlap<128,256,64>();
}
