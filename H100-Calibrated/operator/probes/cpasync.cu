// Same grid, addressing and cp.async instructions on hardware and in PTX replay.
#include "suite.cuh"
#include <map>

namespace {
constexpr int KiB = 1024;
#ifdef LOCAL_AMPERE
// Leave room for the 1 KiB driver reservation per resident CTA on GA102.
constexpr int sms = 84, reserved = 88 * KiB, hot = 32 * KiB;
#else
constexpr int sms = 132, reserved = 208 * KiB, hot = 128 * KiB;
#endif
constexpr int traffic = 2048 * KiB;  // per SM, independent of CTA and warp count
struct Trace { long long start, stop; unsigned sm; };

__host__ __device__ unsigned pattern(unsigned word) {
    unsigned x = (word + 17u) * 2654435761u;
    return x ^ (x >> 15);
}

template<int Bytes, bool CG>
__device__ __forceinline__ void copy_one(unsigned dst, const unsigned *src) {
    if constexpr (CG) {
        static_assert(Bytes == 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(dst), "l"(src), "n"(Bytes) : "memory");
    }
}

// Two independent copies per commit. Slot reuse follows wait_group, and every
// lane owns disjoint addresses even for the highest shared-memory stride.
template<int Bytes, int Depth, bool CG>
__global__ void copy_kernel(const unsigned *input, unsigned *output, Trace *trace,
                            int groups, unsigned group_mask, unsigned stride) {
    extern __shared__ __align__(16) unsigned storage[];
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned threads = gridDim.x * blockDim.x;
    constexpr unsigned words = Bytes / 4;
    unsigned dst = __cvta_generic_to_shared(storage);
    unsigned offset = threadIdx.x * stride * words;
    unsigned pitch = blockDim.x * stride * words;
#ifndef SIM_CPASYNC
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    __syncthreads();
    auto begin = clock64();
#endif
    #pragma unroll 1
    for (int i = 0; i < groups; ++i) {
        const unsigned *src = input + (2 * (i & group_mask) * threads + tid) * words;
        unsigned at = dst + 4 * (offset + 2 * (i & (Depth - 1)) * pitch);
        copy_one<Bytes, CG>(at, src);
        copy_one<Bytes, CG>(at + 4 * pitch, src + threads * words);
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group %0;" :: "n"(Depth-1) : "memory");
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#ifndef SIM_CPASYNC
    __syncthreads();
    auto end = clock64();
    if (threadIdx.x == 0) trace[blockIdx.x] = {begin, end, sm};
#endif
    // Check both copies and all words of the final group, for every lane.
    unsigned last = offset + 2 * ((groups-1) & (Depth-1)) * pitch;
    unsigned hash = 0;
    #pragma unroll
    for (int c = 0; c < 2; ++c)
        #pragma unroll
        for (unsigned j = 0; j < words; ++j)
            hash = hash * 31u + storage[last + c * pitch + j];
    output[tid] = hash;
}

#ifndef SIM_CPASYNC
// Compare clock64 intervals only within a single SM. SM IDs need not be dense.
void residency(const std::vector<Trace> &traces, int blocks, int ctas, int launches) {
    int valid = 0;
    double worst = 1;
    for (int i = 0; i < launches; ++i) {
        std::map<unsigned, std::vector<Trace>> by_sm;
        for (int b = 0; b < blocks; ++b) {
            auto t = traces[i*blocks+b];
            by_sm[t.sm].push_back(t);
        }
        bool matched = int(by_sm.size()) == sms;
        for (const auto &entry : by_sm) {
            const auto &v = entry.second;
            auto first = v[0].start, last = v[0].stop, left = first, right = last;
            for (auto t : v) {
                first = std::min(first, t.start); last = std::max(last, t.stop);
                left = std::max(left, t.start); right = std::min(right, t.stop);
            }
            matched &= int(v.size()) == ctas && right > left;
            worst = std::min(worst, right > left ? double(right-left)/(last-first) : 0.0);
        }
        valid += matched;
    }
    std::printf("RESIDENT_LAUNCHES=%d/%d\nMIN_OVERLAP=%.6f\n", valid, launches, worst);
    if (valid != launches) {
        std::fprintf(stderr, "Expected %d overlapping CTAs on each of %d SMs\n", ctas, sms);
        std::exit(4);
    }
}
#endif

template<int Bytes=16, int Depth=4, bool CG=true>
void point(std::string label, int ctas=1, int warps=8, int stride=1, bool cold=false, bool smoke=false) {
    int blocks = smoke ? 1 : sms * ctas;
    int threads = smoke ? 32 : 32 * warps / ctas;
    int lanes = threads * blocks;
    int shared = smoke ? 4096 : reserved / ctas;
    int payload = smoke ? 8192 : sms * traffic;
    int working = smoke ? payload : (cold ? payload : sms * hot);
    int groups = payload / (2 * Bytes * lanes);
    int window = working / (2 * Bytes * lanes);
    if (warps % ctas || groups < Depth || window < 1 || (window & (window-1)) ||
        groups * 2 * Bytes * lanes != payload || window * 2 * Bytes * lanes != working ||
        2 * Depth * Bytes * threads * stride > shared) std::exit(5);
    probe("cpasync_" + label, payload, 0, [=]() -> double {
        auto *in = static_cast<unsigned *>(alloc_mem(working));
        auto *out = static_cast<unsigned *>(alloc_mem(lanes*sizeof(unsigned)));
        std::vector<unsigned> host(working/4);
        for (unsigned i = 0; i < host.size(); ++i) host[i] = pattern(i);
        OK(cudaMemcpy(in, host.data(), working, cudaMemcpyHostToDevice));
        auto kernel = copy_kernel<Bytes, Depth, CG>;
        if (shared > 48*KiB) OK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
        std::printf("SMS=%d CTA_PER_SM=%d WARPS_PER_SM=%d COPY_BYTES=%d DEPTH=%d STRIDE=%d CACHE=%s WORKING_BYTES=%d SHARED_PER_CTA=%d\n",
                    smoke ? 1 : sms, ctas, smoke ? 1 : warps, Bytes, Depth, stride, CG ? "cg" : "ca", working, shared);
#ifdef SIM_CPASYNC
        double us = bench_us([&] {
            copy_kernel<Bytes, Depth, CG><<<blocks,threads,shared>>>(in,out,nullptr,groups,window-1,stride);
        }, int(enabled("WARMUP")), 1);
#else
        int count, capacity;
        OK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, 0));
        OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capacity, kernel, threads, shared));
        std::printf("MAX_CTA_PER_SM=%d\n", capacity);
        if (!smoke && (count != sms || capacity != ctas)) {
            std::fprintf(stderr, "Expected %d SMs with capacity %d, got %d and %d\n", sms, ctas, count, capacity);
            std::exit(4);
        }
        Run run;
        constexpr int repeats = 30;
        auto *traces = static_cast<Trace *>(alloc_mem(blocks * repeats * sizeof(Trace)));
        std::vector<Trace> samples(blocks*repeats);
        std::vector<double> times;
        for (int round = 0; round < 3; ++round) {
            int index = -run.warmup;
            auto launch = [&] {
                auto *slot = traces + std::max(index++,0) * blocks;
                copy_kernel<Bytes,Depth,CG><<<blocks,threads,shared,run.stream>>>(in,out,slot,groups,window-1,stride);
            };
            double time = 1000. * measure(launch, run.stream, run.warmup, repeats);
            times.push_back(time);
            std::printf("SAMPLE_US=%.9f\n", time);
            OK(cudaMemcpy(samples.data(),traces,samples.size()*sizeof(Trace),cudaMemcpyDeviceToHost));
            if (!smoke) residency(samples,blocks,ctas,repeats);
        }
        OK(cudaFree(traces));
        std::sort(times.begin(),times.end());
        double us = times[1];
#endif
        OK(cudaMemcpy(host.data(),out,lanes*sizeof(unsigned),cudaMemcpyDeviceToHost));
        for (int tid=0; tid<lanes; ++tid) {
            unsigned expected = 0;
            for (int c=0; c<2; ++c) {
                unsigned pos = ((2*(window-1)+c)*lanes + tid)*(Bytes/4);
                for (int j=0; j<Bytes/4; ++j) expected = expected*31u + pattern(pos+j);
            }
            if (host[tid] != expected) {
                std::fprintf(stderr,"cp.async mismatch lane %d: %u != %u\n",tid,host[tid],expected);
                std::exit(4);
            }
        }
        OK(cudaFree(in)); OK(cudaFree(out));
        return us;
    });
}
} // namespace

void suite() {
#ifdef SIM_CPASYNC
    if (selection == "--list" || selection == "cpasync_smoke") {
        point<>("smoke", 1, 1, 1, false, true);
        if (selection != "--list") return;
    }
#endif
    for (int n : {1,2,4,8}) point<>("cta_" + std::to_string(n), n);
    for (int n : {1,2,4,8,16,32}) point<16,2>("warp_" + std::to_string(n), 1, n);
    point<16,1>("depth_1"); point<16,2>("depth_2");
    point<16,4>("depth_4"); point<16,8>("depth_8");
    // .cg is legal only for 16-byte cp.async. Keep the size sweep all .ca.
    point<4,4,false>("bytes_4"); point<8,4,false>("bytes_8"); point<16,4,false>("bytes_16");
    for (int n : {1,2,4,8}) point<4,4,false>("bank_" + std::to_string(n),1,8,n);
    point<>("source_l2"); point<>("source_hbm",1,8,1,true);
}
