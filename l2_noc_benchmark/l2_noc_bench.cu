// Standalone L2 & NoC Bandwidth Microbenchmark Suite for Real H100 & FlashGPU-Sim.
//
// Measures and separates:
//   1. l2_ldg_read       : Coalesced .cg (L1-bypass) L2-resident read (16B uint4, 8x MLP)
//   2. l2_ldg_write      : Coalesced .wb L2-resident streaming write (Request-NoC + L2 write)
//   3. l2_ldg_rw         : Simultaneous 50% .cg read + 50% .wb write (bidirectional L2/NoC)
//   4. l2_cpasync_read   : cp.async.cg 16B L2 -> SMEM async copy (unlocks 2x return path)
//   5. l2_tma_read       : Hopper 2D TMA bulk copy L2 -> SMEM (peak H100 L2/NoC read path)
//   6. noc_uniform_read  : Striped 8 KiB per-CTA uniform all-slice read (crossbar bisection)
//   7. noc_broadcast_read: All CTAs read same hot 256 KiB buffer (L2 fanout + NoC reply arb)
//   8. noc_strided_read  : 4096 B strided read across L2 partitions (cross-XBAR traffic)
//   9. hbm_cold_read     : 256 MiB cold HBM streaming read (verifies SXM5 vs PCIe card)
//  10. clock_probe       : Measures actual sustained SM frequency via clock64()
//
// Build (Real H100):  ./build.sh hw
// Build (Simulator):  ./build.sh sim

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                       \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,    \
                   __LINE__, cudaGetErrorString(_e));                          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                         \
  do {                                                                         \
    CUresult _r = (expr);                                                      \
    if (_r != CUDA_SUCCESS) {                                                  \
      std::fprintf(stderr, "CU driver error %s at %s:%d: code=%d\n", #expr,    \
                   __FILE__, __LINE__, int(_r));                               \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

constexpr int KiB = 1024;
constexpr int MiB = 1024 * 1024;

// ---------------------------------------------------------------------------
// Low-level PTX helpers (compatible with sm_90a HW and FlashGPU-Sim)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 ld_cg_u4(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_wb_u4(uint4 *ptr, uint4 v) {
  asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
               ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ unsigned mix4(uint4 v) {
  return v.x ^ (v.y + 0x9e3779b9u) ^ (v.z << 1) ^ (v.w >> 1);
}

// ---------------------------------------------------------------------------
// 1. l2_ldg_read: Coalesced .cg read, 8 independent uint4 loads per iteration
// ---------------------------------------------------------------------------
__global__ void k_l2_ldg_read(const uint4 *__restrict__ buf,
                              unsigned *__restrict__ out,
                              size_t num_vec,
                              int iters) {
  constexpr int UNROLL = 8;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t mask = num_vec - 1;  // num_vec is power of two
  unsigned acc = 0;

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    uint4 v[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      v[u] = ld_cg_u4(buf + ((idx + size_t(u) * stride) & mask));
    }
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      acc += mix4(v[u]);
    }
    idx = (idx + size_t(UNROLL) * stride) & mask;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// ---------------------------------------------------------------------------
// 2. l2_ldg_write: Coalesced .wb write (L2-resident, stresses Request NoC + L2)
// ---------------------------------------------------------------------------
__global__ void k_l2_ldg_write(uint4 *__restrict__ buf,
                               size_t num_vec,
                               int iters) {
  constexpr int UNROLL = 8;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t mask = num_vec - 1;
  uint4 val = make_uint4(unsigned(idx) + 1u, unsigned(idx) + 2u,
                         unsigned(idx) + 3u, unsigned(idx) + 4u);

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      st_wb_u4(buf + ((idx + size_t(u) * stride) & mask), val);
    }
    val.x += 1u;
    idx = (idx + size_t(UNROLL) * stride) & mask;
  }
}

// ---------------------------------------------------------------------------
// 3. l2_ldg_rw: Simultaneous 50% .cg read + 50% .wb write (bidirectional)
// ---------------------------------------------------------------------------
__global__ void k_l2_ldg_rw(const uint4 *__restrict__ rbuf,
                            uint4 *__restrict__ wbuf,
                            unsigned *__restrict__ out,
                            size_t num_vec_each,
                            int iters) {
  constexpr int UNROLL = 4;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t mask = num_vec_each - 1;
  unsigned acc = 0;

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    uint4 v[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      size_t off = (idx + size_t(u) * stride) & mask;
      v[u] = ld_cg_u4(rbuf + off);
      st_wb_u4(wbuf + off, v[u]);
    }
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      acc += mix4(v[u]);
    }
    idx = (idx + size_t(UNROLL) * stride) & mask;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// ---------------------------------------------------------------------------
// 4. l2_cpasync_read: cp.async.cg 16B L2 -> SMEM, 4-stage pipeline
// ---------------------------------------------------------------------------
__global__ void k_l2_cpasync_read(const uint4 *__restrict__ buf,
                                  unsigned *__restrict__ out,
                                  size_t num_vec,
                                  int iters) {
  constexpr int STAGES = 4;
  constexpr int VEC_PER_STAGE = 2;  // 2 * 16B * 128 threads = 4 KiB per commit
  __shared__ __align__(128) uint4 smem[STAGES][VEC_PER_STAGE][128];

  const int tid = threadIdx.x;  // 128 threads
  const size_t mask = num_vec - 1;
  const size_t stride = size_t(gridDim.x) * 128;
  size_t idx = size_t(blockIdx.x) * 128 + tid;
  unsigned smem_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    int stage = it & (STAGES - 1);
    #pragma unroll
    for (int v = 0; v < VEC_PER_STAGE; ++v) {
      unsigned dst =
          smem_base + ((stage * VEC_PER_STAGE + v) * 128 + tid) * 16u;
      const uint4 *src = buf + ((idx + size_t(v) * stride) & mask);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   ::"r"(dst), "l"(src)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 1) : "memory");
    idx = (idx + size_t(VEC_PER_STAGE) * stride) & mask;
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  out[blockIdx.x * 128 + tid] = smem[0][0][tid].x ^ smem[STAGES - 1][1][tid].w;
}

// ---------------------------------------------------------------------------
// 5. l2_tma_read: Hopper 2D TMA bulk load L2 -> SMEM (8 KiB tiles, 4 stages)
// ---------------------------------------------------------------------------
constexpr int TMA_ROW_BYTES = 256;
constexpr int TMA_TILE_BYTES = 8 * KiB;  // 32 rows * 256 B = 8192 B
constexpr int TMA_STAGES = 4;

__device__ __forceinline__ void mbarrier_init(unsigned bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbarrier_expect_tx(unsigned bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               ::"r"(bar), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_wait(unsigned bar, int phase) {
  int ready = 0;
  do {
    asm volatile(
        "{ .reg .pred p; "
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(ready)
        : "r"(bar), "r"(phase)
        : "memory");
  } while (!ready);
}

__global__ void k_l2_tma_read(const __grid_constant__ CUtensorMap tmap,
                              unsigned *__restrict__ out,
                              int total_tiles,
                              int iters) {
  extern __shared__ __align__(128) unsigned smem_buf[];
  __shared__ __align__(8) uint64_t bars[TMA_STAGES];

  if (threadIdx.x != 0) return;

  unsigned bar_addr[TMA_STAGES];
  unsigned stage_addr[TMA_STAGES];
  unsigned base_smem =
      static_cast<unsigned>(__cvta_generic_to_shared(smem_buf));
  #pragma unroll
  for (int s = 0; s < TMA_STAGES; ++s) {
    bar_addr[s] = static_cast<unsigned>(__cvta_generic_to_shared(&bars[s]));
    stage_addr[s] = base_smem + unsigned(s * TMA_TILE_BYTES);
    mbarrier_init(bar_addr[s]);
  }

  const int tile_mask = total_tiles - 1;  // power of two
  const int rows_per_tile = TMA_TILE_BYTES / TMA_ROW_BYTES;
  int tile = blockIdx.x & tile_mask;

  // Prime pipeline
  int issued = 0;
  int completed = 0;
  int phase[TMA_STAGES] = {0, 0, 0, 0};

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    int s = issued & (TMA_STAGES - 1);
    if (issued >= TMA_STAGES) {
      mbarrier_wait(bar_addr[s], phase[s]);
      phase[s] ^= 1;
      ++completed;
    }
    int y_coord = tile * rows_per_tile;
    mbarrier_expect_tx(bar_addr[s], TMA_TILE_BYTES);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::"
        "bytes [%0], [%1, {%4, %2}], [%3];"
        ::"r"(stage_addr[s]), "l"(&tmap), "r"(y_coord), "r"(bar_addr[s]), "r"(0)
        : "memory");
    tile = (tile + gridDim.x) & tile_mask;
    ++issued;
  }

  while (completed < issued) {
    int s = completed & (TMA_STAGES - 1);
    mbarrier_wait(bar_addr[s], phase[s]);
    phase[s] ^= 1;
    ++completed;
  }

  out[blockIdx.x] = smem_buf[0] ^ smem_buf[(TMA_STAGES - 1) * (TMA_TILE_BYTES / 4)];
}

// ---------------------------------------------------------------------------
// 6. noc_broadcast_read: All CTAs read same hot 256 KiB buffer (.cg)
//    Stresses L2 slice fan-out + NoC reply arbitration / multicast
// ---------------------------------------------------------------------------
__global__ void k_noc_broadcast_read(const uint4 *__restrict__ hot_buf,
                                     unsigned *__restrict__ out,
                                     size_t hot_vecs,
                                     int iters) {
  constexpr int UNROLL = 8;
  const size_t mask = hot_vecs - 1;
  // Every CTA traverses the exact same small hot working set in lockstep
  // (slight per-CTA offset avoids trivial same-cycle coalescing on 1 single line)
  size_t idx = (size_t(blockIdx.x & 31) * 256 + threadIdx.x) & mask;
  const size_t step = blockDim.x;
  unsigned acc = 0;

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    uint4 v[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      v[u] = ld_cg_u4(hot_buf + ((idx + size_t(u) * step) & mask));
    }
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      acc += mix4(v[u]);
    }
    idx = (idx + size_t(UNROLL) * step) & mask;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// ---------------------------------------------------------------------------
// 7. noc_strided_read: 4096 B page-strided .cg reads across L2 partitions
//    Maximizes cross-XBAR traversal across H100's 2 L2 halves
// ---------------------------------------------------------------------------
__global__ void k_noc_strided_read(const uint4 *__restrict__ buf,
                                   unsigned *__restrict__ out,
                                   size_t num_vec,
                                   int iters) {
  constexpr int UNROLL = 8;
  constexpr size_t PAGE_VECS = 4096 / sizeof(uint4);  // 256 uint4s = 4 KiB
  const size_t mask = num_vec - 1;
  // Adjacent threads coalesce within a 128B cache line, while unrolled loads
  // jump by 4 KiB pages to hit different L2 partitions & cross-partition fabric.
  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;
  size_t base_page = (size_t(blockIdx.x) * 8 + size_t(warp_id)) * PAGE_VECS;
  size_t lane_off = size_t(lane_id);  // 32 lanes * 16B = 512B (4 coalesced lines)
  unsigned acc = 0;

  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    uint4 v[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      size_t off = (base_page + size_t(u) * 17 * PAGE_VECS + lane_off) & mask;
      v[u] = ld_cg_u4(buf + off);
    }
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      acc += mix4(v[u]);
    }
    base_page = (base_page + size_t(UNROLL) * 17 * PAGE_VECS) & mask;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// ---------------------------------------------------------------------------
// 8. clock_probe: Measure sustained SM clock via dependent IMAD + clock64()
// ---------------------------------------------------------------------------
__global__ void k_clock_probe(unsigned long long *out_cycles,
                              unsigned *out_val,
                              int iters) {
  unsigned long long t0 = clock64();
  unsigned x = threadIdx.x + 1u;
  #pragma unroll 1
  for (int i = 0; i < iters; ++i) {
    x = x * 1664525u + 1013904223u;
  }
  unsigned long long t1 = clock64();
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out_cycles[0] = t1 - t0;
    out_val[0] = x;
  }
}

// ---------------------------------------------------------------------------
// Utility: fill buffer on GPU (fast, avoids huge H2D in simulator)
// ---------------------------------------------------------------------------
__global__ void k_init_buf(uint4 *buf, size_t num_vec) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  for (; i < num_vec; i += stride) {
    unsigned x = unsigned(i + 1u) * 0x9e3779b9u;
    buf[i] = make_uint4(x, x ^ 0x541ac127u, x * 7919u, x + 13u);
  }
}

CUtensorMap make_tma_map(void *ptr, int total_tiles) {
  cuuint32_t rows_per_tile = TMA_TILE_BYTES / TMA_ROW_BYTES;
  cuuint32_t box[2] = {TMA_ROW_BYTES / 4, rows_per_tile};
  cuuint64_t dims[2] = {box[0], cuuint64_t(rows_per_tile) * total_tiles};
  cuuint64_t strides[1] = {TMA_ROW_BYTES};
  cuuint32_t elem_strides[2] = {1, 1};
  alignas(64) CUtensorMap map;
  CHECK_CU(cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, ptr, dims, strides, box,
      elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

template <typename Fn>
double measure_median_ms(Fn &&fn, int warmup, int repeats) {
  for (int w = 0; w < warmup; ++w) {
    fn();
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<double> times;
  times.reserve(repeats);
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  for (int r = 0; r < repeats; ++r) {
    CHECK_CUDA(cudaEventRecord(start));
    fn();
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(double(ms));
  }
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void print_json(const char *name,
                const char *mode,
                int blocks,
                int threads,
                size_t ws_bytes,
                double total_bytes,
                double median_ms,
                unsigned checksum) {
  double gbps = (total_bytes / (median_ms * 1e-3)) / 1e9;
  double tbps = gbps / 1000.0;
  std::printf(
      "BENCH_JSON:{\"case\":\"%s\",\"mode\":\"%s\",\"blocks\":%d,"
      "\"threads\":%d,\"working_set_bytes\":%zu,\"total_bytes\":%.0f,"
      "\"median_ms\":%.6f,\"bw_gbps\":%.2f,\"bw_tbps\":%.4f,\"checksum\":%u}\n",
      name, mode, blocks, threads, ws_bytes, total_bytes, median_ms, gbps, tbps,
      checksum);
  std::fflush(stdout);
}

struct Options {
  std::string case_name = "all";
  std::string mode = "hw";  // "hw" or "sim"
  int blocks = 0;           // 0 = auto (4*SM on hw, 1*SM on sim)
  int buf_mib = 0;          // 0 = auto (16 MiB on hw, 2 MiB on sim)
  int iters = 0;            // 0 = auto
  int warmup = -1;          // -1 = auto (2 on hw, 1 on sim)
  int repeats = -1;         // -1 = auto (11 on hw, 1 on sim)
};

Options parse_args(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--case") && i + 1 < argc)
      o.case_name = argv[++i];
    else if (!std::strcmp(argv[i], "--mode") && i + 1 < argc)
      o.mode = argv[++i];
    else if (!std::strcmp(argv[i], "--blocks") && i + 1 < argc)
      o.blocks = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--buf-mib") && i + 1 < argc)
      o.buf_mib = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc)
      o.iters = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc)
      o.warmup = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc)
      o.repeats = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      std::exit(2);
    }
  }
  return o;
}

bool want(const Options &o, const char *name) {
  return o.case_name == "all" || o.case_name == name;
}

}  // namespace

int main(int argc, char **argv) {
  Options opt = parse_args(argc, argv);
  const bool is_sim = (opt.mode == "sim");

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  int sm_count = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 132;
  int clock_khz = 0, mem_clock_khz = 0;
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
  std::printf(
      "DEVICE_JSON:{\"name\":\"%s\",\"sm_count\":%d,\"l2_bytes\":%d,"
      "\"clock_khz\":%d,\"mem_clock_khz\":%d,\"bus_width_bits\":%d,"
      "\"cc_major\":%d,\"cc_minor\":%d}\n",
      prop.name, sm_count, prop.l2CacheSize, clock_khz,
      mem_clock_khz, prop.memoryBusWidth, prop.major, prop.minor);
  std::fflush(stdout);

  const int warmup = (opt.warmup >= 0) ? opt.warmup : (is_sim ? 1 : 2);
  const int repeats = (opt.repeats >= 0) ? opt.repeats : (is_sim ? 1 : 11);
  const int buf_mib = (opt.buf_mib > 0) ? opt.buf_mib : (is_sim ? 2 : 16);
  const size_t l2_bytes = size_t(buf_mib) * MiB;  // power-of-two MiB
  const size_t l2_vecs = l2_bytes / sizeof(uint4);

  const int blk_ldg = (opt.blocks > 0) ? opt.blocks : (is_sim ? sm_count * 2 : sm_count * 4);
  const int blk_async = (opt.blocks > 0) ? opt.blocks : (is_sim ? sm_count * 2 : sm_count * 4);
  const int blk_tma = (opt.blocks > 0) ? opt.blocks : (is_sim ? sm_count * 2 : sm_count * 4);

  const int iters_ldg = (opt.iters > 0) ? opt.iters : (is_sim ? 8 : 128);
  const int iters_rw = (opt.iters > 0) ? opt.iters : (is_sim ? 8 : 128);
  const int iters_cpasync = (opt.iters > 0) ? opt.iters : (is_sim ? 16 : 256);
  const int iters_tma = (opt.iters > 0) ? opt.iters : (is_sim ? 16 : 128);

  // Allocate primary L2 working-set buffer (aligned to 4 KiB by cudaMalloc)
  uint4 *d_buf = nullptr;
  uint4 *d_buf2 = nullptr;
  unsigned *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_buf, l2_bytes));
  CHECK_CUDA(cudaMalloc(&d_buf2, l2_bytes / 2));
  const int max_blks = std::max({blk_ldg, blk_async, blk_tma, sm_count * 16});
  CHECK_CUDA(cudaMalloc(&d_out, size_t(max_blks) * 256 * sizeof(unsigned)));

  // Initialize buffer once (on sim, -gpgpu_perf_sim_memcpy 0 avoids H2D overhead;
  // on hw, GPU fill is instant and avoids touching host memory).
  if (!is_sim) {
    k_init_buf<<<sm_count * 2, 256>>>(d_buf, l2_vecs);
    k_init_buf<<<sm_count * 2, 256>>>(d_buf2, l2_vecs / 2);
    CHECK_CUDA(cudaDeviceSynchronize());
  } else {
    CHECK_CUDA(cudaMemset(d_buf, 0x3c, l2_bytes));
    CHECK_CUDA(cudaMemset(d_buf2, 0x5a, l2_bytes / 2));
  }

  unsigned h_chk = 0;

  // 1. l2_ldg_read
  if (want(opt, "l2_ldg_read")) {
    const int threads = 256;
    double ms = measure_median_ms(
        [&] { k_l2_ldg_read<<<blk_ldg, threads>>>(d_buf, d_out, l2_vecs, iters_ldg); },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(blk_ldg) * threads * 8.0 * 16.0 * iters_ldg;
    print_json("l2_ldg_read", opt.mode.c_str(), blk_ldg, threads, l2_bytes,
               total_b, ms, h_chk);
  }

  // 2. l2_ldg_write
  if (want(opt, "l2_ldg_write")) {
    const int threads = 256;
    double ms = measure_median_ms(
        [&] { k_l2_ldg_write<<<blk_ldg, threads>>>(d_buf, l2_vecs, iters_ldg); },
        warmup, repeats);
    double total_b = double(blk_ldg) * threads * 8.0 * 16.0 * iters_ldg;
    print_json("l2_ldg_write", opt.mode.c_str(), blk_ldg, threads, l2_bytes,
               total_b, ms, 0);
  }

  // 3. l2_ldg_rw (50% RD + 50% WR, total working set = l2_bytes)
  if (want(opt, "l2_ldg_rw")) {
    const int threads = 256;
    const size_t half_vecs = l2_vecs / 2;
    double ms = measure_median_ms(
        [&] {
          k_l2_ldg_rw<<<blk_ldg, threads>>>(d_buf, d_buf2, d_out, half_vecs,
                                            iters_rw);
        },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    // Each iter per thread: 4*16B read + 4*16B write = 128 B
    double total_b = double(blk_ldg) * threads * 8.0 * 16.0 * iters_rw;
    print_json("l2_ldg_rw", opt.mode.c_str(), blk_ldg, threads, l2_bytes,
               total_b, ms, h_chk);
  }

  // 4. l2_cpasync_read (16B cp.async.cg L2 -> SMEM, 2 vecs/iter/thread)
  if (want(opt, "l2_cpasync_read")) {
    const int threads = 128;
    double ms = measure_median_ms(
        [&] {
          k_l2_cpasync_read<<<blk_async, threads>>>(d_buf, d_out, l2_vecs,
                                                    iters_cpasync);
        },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(blk_async) * threads * 2.0 * 16.0 * iters_cpasync;
    print_json("l2_cpasync_read", opt.mode.c_str(), blk_async, threads,
               l2_bytes, total_b, ms, h_chk);
  }

  // 5. l2_tma_read (Hopper 2D TMA 8 KiB tiles, 4-stage pipeline, full working set)
  if (want(opt, "l2_tma_read")) {
    const int total_tiles = int(l2_bytes / TMA_TILE_BYTES);
    CUtensorMap tmap = make_tma_map(d_buf, total_tiles);
    const size_t smem_bytes = TMA_STAGES * TMA_TILE_BYTES;  // 32 KiB
    double ms = measure_median_ms(
        [&] {
          k_l2_tma_read<<<blk_tma, 32, smem_bytes>>>(tmap, d_out, total_tiles,
                                                     iters_tma);
        },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(blk_tma) * double(TMA_TILE_BYTES) * iters_tma;
    print_json("l2_tma_read", opt.mode.c_str(), blk_tma, 32, l2_bytes, total_b,
               ms, h_chk);
  }

  // 5b. l2_tma_reuse (GEMM-like multi-SM TMA reuse over 1 MiB hot tensor)
  if (want(opt, "l2_tma_reuse")) {
    const size_t hot_tma_bytes = 1 * MiB;  // 128 tiles of 8 KiB shared across all SMs
    const int hot_tiles = int(hot_tma_bytes / TMA_TILE_BYTES);
    CUtensorMap tmap_hot = make_tma_map(d_buf, hot_tiles);
    const size_t smem_bytes = TMA_STAGES * TMA_TILE_BYTES;  // 32 KiB
    double ms = measure_median_ms(
        [&] {
          k_l2_tma_read<<<blk_tma, 32, smem_bytes>>>(tmap_hot, d_out, hot_tiles,
                                                     iters_tma);
        },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(blk_tma) * double(TMA_TILE_BYTES) * iters_tma;
    print_json("l2_tma_reuse", opt.mode.c_str(), blk_tma, 32, hot_tma_bytes,
               total_b, ms, h_chk);
  }

  // 6. noc_broadcast_read (all CTAs hit same 256 KiB hot buffer -> NoC reply/fanout)
  if (want(opt, "noc_broadcast_read")) {
    const int threads = 256;
    const size_t hot_bytes = 256 * KiB;
    const size_t hot_vecs = hot_bytes / sizeof(uint4);
    double ms = measure_median_ms(
        [&] {
          k_noc_broadcast_read<<<blk_ldg, threads>>>(d_buf, d_out, hot_vecs,
                                                     iters_ldg);
        },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(blk_ldg) * threads * 8.0 * 16.0 * iters_ldg;
    print_json("noc_broadcast_read", opt.mode.c_str(), blk_ldg, threads,
               hot_bytes, total_b, ms, h_chk);
  }

  // 7. noc_strided_read (4 KiB page-strided reads -> cross-partition XBAR)
  if (want(opt, "noc_strided_read")) {
    const int threads = 256;
    double ms = measure_median_ms(
        [&] {
          k_noc_strided_read<<<blk_ldg, threads>>>(d_buf, d_out, l2_vecs,
                                                   iters_ldg);
        },
        warmup, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(blk_ldg) * threads * 8.0 * 16.0 * iters_ldg;
    print_json("noc_strided_read", opt.mode.c_str(), blk_ldg, threads, l2_bytes,
               total_b, ms, h_chk);
  }

  // 8. hbm_cold_read (HW sanity check: 256 MiB cold HBM streaming read)
  if ((!is_sim && want(opt, "hbm_cold_read")) || opt.case_name == "hbm_cold_read") {
    const size_t hbm_bytes = size_t(is_sim ? 4 : 256) * MiB;
    const size_t hbm_vecs = hbm_bytes / sizeof(uint4);
    uint4 *d_hbm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_hbm, hbm_bytes));
    if (!is_sim) {
      k_init_buf<<<sm_count * 2, 256>>>(d_hbm, hbm_vecs);
      CHECK_CUDA(cudaDeviceSynchronize());
    } else {
      CHECK_CUDA(cudaMemset(d_hbm, 0x11, hbm_bytes));
    }
    const int threads = 256;
    const int hbm_blks = is_sim ? sm_count * 2 : sm_count * 16;
    const int hbm_iters = int(hbm_vecs / (size_t(hbm_blks) * threads * 8));
    double ms = measure_median_ms(
        [&] {
          k_l2_ldg_read<<<hbm_blks, threads>>>(d_hbm, d_out, hbm_vecs,
                                               std::max(1, hbm_iters));
        },
        is_sim ? 0 : 1, repeats);
    CHECK_CUDA(cudaMemcpy(&h_chk, d_out, sizeof(unsigned), cudaMemcpyDeviceToHost));
    double total_b = double(hbm_blks) * threads * 8.0 * 16.0 * std::max(1, hbm_iters);
    print_json("hbm_cold_read", opt.mode.c_str(), hbm_blks, threads, hbm_bytes,
               total_b, ms, h_chk);
    CHECK_CUDA(cudaFree(d_hbm));
  }

  // 9. clock_probe (verify actual sustained SM clock on HW)
  if (!is_sim && want(opt, "clock_probe")) {
    unsigned long long *d_cyc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cyc, sizeof(unsigned long long)));
    const int clk_iters = 200000;
    double ms = measure_median_ms(
        [&] { k_clock_probe<<<1, 32>>>(d_cyc, d_out, clk_iters); }, 1, 5);
    unsigned long long h_cyc = 0;
    CHECK_CUDA(cudaMemcpy(&h_cyc, d_cyc, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    double est_mhz = (double(h_cyc) / (ms * 1e-3)) / 1e6;
    std::printf("CLOCK_JSON:{\"cycles\":%llu,\"median_ms\":%.6f,\"est_sm_mhz\":%.2f}\n",
                h_cyc, ms, est_mhz);
    std::fflush(stdout);
    CHECK_CUDA(cudaFree(d_cyc));
  }

  CHECK_CUDA(cudaFree(d_out));
  CHECK_CUDA(cudaFree(d_buf2));
  CHECK_CUDA(cudaFree(d_buf));
  return 0;
}
