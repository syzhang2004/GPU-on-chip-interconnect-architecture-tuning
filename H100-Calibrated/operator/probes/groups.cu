// cp.async group/occupancy controls. No driver profiling permissions required.
#include "suite.cuh"
#include <set>

namespace {
constexpr int KiB = 1024, threads = 256;
#ifdef GROUPS_SMOKE
constexpr int traffic = 128 * KiB;
#else
constexpr int traffic = 2048 * KiB;
#endif
constexpr int tile = 16 * threads;
#ifdef LOCAL_AMPERE
constexpr int sms = 84, reserved = 88 * KiB;
#else
constexpr int sms = 132, reserved = 208 * KiB;
#endif
struct Trace {
    unsigned long long cycles;
    unsigned sm;
};

__host__ __device__ unsigned word(unsigned i) {
    unsigned x = (i + 17u) * 2654435761u;
    return x ^ (x >> 15);
}

// Each group writes a separate slot until wait_group retires its predecessor.
// A CTA owns one copy of the working set; interleave changes layout, not bytes.
__host__ __device__ int source(int block, int lane, int step, int blocks,
                               int tiles, int pitch, bool interleave) {
    int t = step & (tiles - 1);
    int region = interleave ? t * blocks + block : block * tiles + t;
    return region * threads + ((lane * pitch) & (threads - 1));
}

template<int Copies, int Depth, int Mma>
__global__ void pipeline(const uint4 *in, uint4 *check, float4 *sums, Trace *trace,
                         int tiles, int pitch, bool interleave, unsigned one) {
    extern __shared__ __align__(16) uint4 ring[];
    constexpr int groups = traffic / (tile * Copies);
    const int lane = threadIdx.x;
    float a = 0, b = 0, c = 0, d = 0;
#ifndef SIM_GROUPS
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
#endif
    __syncthreads();
#ifndef SIM_GROUPS
    unsigned long long begin = clock64();
#endif
    #pragma unroll 1
    for (int i = 0; i < groups; ++i) {
        int slot = (i & (Depth - 1)) * Copies;
        #pragma unroll
        for (int j = 0; j < Copies; ++j) {
            auto src = in + source(blockIdx.x, lane, i*Copies+j, gridDim.x, tiles, pitch, interleave);
            unsigned dst = __cvta_generic_to_shared(ring + (slot+j)*threads + lane);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        // Register-fed FP16 all-ones operands isolate overlap from extra memory traffic.
        #pragma unroll
        for (int j = 0; j < Mma; ++j) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
                         : "+f"(a), "+f"(b), "+f"(c), "+f"(d) : "r"(one) : "memory");
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(Depth-1) : "memory");
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#ifdef SIM_GROUPS
    // The deterministic replay checks one final vector per lane without a
    // third kernel. Keep profiling instructions out of the simulated PTX.
    check[blockIdx.x*threads+lane] = ring[(Copies*Depth-1)*threads+lane];
    if constexpr (Mma > 0) sums[blockIdx.x*threads+lane] = make_float4(a,b,c,d);
#else
    unsigned long long end = clock64();
    if (lane == 0) trace[blockIdx.x] = {end-begin,sm};
    // Only the untimed validation launch exports every live slot and accumulator.
    if (check) {
        for (int j = 0; j < Copies*Depth; ++j)
            check[(blockIdx.x*Copies*Depth+j)*threads+lane] = ring[j*threads+lane];
        if constexpr (Mma > 0) sums[blockIdx.x*threads+lane] = make_float4(a,b,c,d);
    }
#endif
}

template<int Copies, int Depth, int Mma=0>
void point(std::string label, int blocks=sms, int window_kib=128, int pitch=1, bool interleave=true) {
    static_assert(Copies * Depth * tile <= reserved && Depth <= 8);
    constexpr int groups = traffic / (tile * Copies);
    static_assert(groups % Depth == 0 && (Depth & (Depth-1)) == 0);
    const int tiles = window_kib * KiB / tile;
    const size_t bytes = size_t(blocks)*window_kib*KiB;
    const uint64_t flops = uint64_t(blocks)*(threads/32)*groups*Mma*2*16*8*16;
    probe("groups_"+label, uint64_t(blocks)*traffic, flops, [=]() -> double {
        auto kernel = pipeline<Copies,Depth,Mma>;
        OK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,reserved));
#ifndef SIM_GROUPS
        int count, capacity;
        OK(cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,0));
        OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capacity,kernel,threads,reserved));
        if (count != sms || capacity != 1 || blocks > count) {
            std::fprintf(stderr,"Expected %d SMs and capacity 1, got %d and %d\n",sms,count,capacity);
            std::exit(4);
        }
        std::printf("SMS=%d BLOCKS=%d WARPS_PER_CTA=%d COPIES=%d DEPTH=%d MAX_WINDOW_BYTES=%d "
                    "MMA_PER_GROUP=%d WORKING_BYTES=%zu PITCH=%d INTERLEAVED=%d\n",
                    count,blocks,threads/32,Copies,Depth,Copies*Depth*tile,Mma,bytes,pitch,interleave);
#endif
        auto *in = static_cast<uint4*>(alloc_mem(bytes));
        std::vector<unsigned> host(bytes/4);
        for (unsigned i=0;i<host.size();++i) host[i]=word(i);
        OK(cudaMemcpy(in,host.data(),bytes,cudaMemcpyHostToDevice));
        auto *sums = Mma ? static_cast<float4*>(alloc_mem(blocks*threads*sizeof(float4))) : nullptr;
#ifdef SIM_GROUPS
        constexpr int checked = 1;
        size_t check_bytes = size_t(blocks)*tile;
        auto *out = static_cast<uint4*>(alloc_mem(check_bytes));
        double us = bench_us([&] {
            pipeline<Copies,Depth,Mma><<<blocks,threads,reserved>>>(
                in,out,sums,nullptr,tiles,pitch,interleave,0x3c003c00u);
        }, int(enabled("WARMUP")), 1);
#else
        Run run;
        constexpr int repeats = 30;
        std::vector<Trace> samples(blocks*repeats);
        auto *traces = static_cast<Trace*>(alloc_mem(samples.size()*sizeof(Trace)));
        std::vector<double> times;
        std::vector<unsigned long long> cycles;
        for (int round=0;round<3;++round) {
            int index = -run.warmup;
            auto launch = [&] {
                auto *t = traces + std::max(0,index++)*blocks;
                pipeline<Copies,Depth,Mma><<<blocks,threads,reserved,run.stream>>>(
                    in,nullptr,nullptr,t,tiles,pitch,interleave,0x3c003c00u);
            };
            double us = 1000.*measure(launch,run.stream,run.warmup,repeats);
            times.push_back(us);
            OK(cudaMemcpy(samples.data(),traces,samples.size()*sizeof(Trace),cudaMemcpyDeviceToHost));
            for (int j=0;j<repeats;++j) {
                std::set<unsigned> ids;
                for (int b=0;b<blocks;++b) {
                    auto v = samples[j*blocks+b];
                    if (!v.cycles || !ids.insert(v.sm).second) {
                        std::fprintf(stderr,"Invalid cycle count or repeated SM in launch %d\n",j);
                        std::exit(4);
                    }
                    cycles.push_back(v.cycles);
                }
            }
            std::printf("SAMPLE_US=%.12g\nRESIDENT_LAUNCHES=%d/%d\n",us,repeats,repeats);
        }
        std::sort(cycles.begin(),cycles.end());
        std::sort(times.begin(),times.end());
        std::printf("CYCLES=%llu\n",cycles[cycles.size()/2]);
        constexpr int checked = Copies*Depth;
        size_t check_bytes = size_t(blocks)*checked*tile;
        auto *out = static_cast<uint4*>(alloc_mem(check_bytes));
        pipeline<Copies,Depth,Mma><<<blocks,threads,reserved>>>(
            in,out,sums,traces,tiles,pitch,interleave,0x3c003c00u);
        OK(cudaGetLastError());
        OK(cudaFree(traces));
        double us = times[1];
#endif
        host.resize(check_bytes/4);
        OK(cudaMemcpy(host.data(),out,check_bytes,cudaMemcpyDeviceToHost));
        for (int b=0;b<blocks;++b) for (int j=0;j<checked;++j) {
            int step = groups*Copies-checked+j;
            for (int t=0;t<threads;++t) {
                int src = source(b,t,step,blocks,tiles,pitch,interleave);
                int dst = (b*checked+j)*threads+t;
                for (int i=0;i<4;++i) if (host[4*dst+i] != word(4*src+i)) {
                    std::fprintf(stderr,"Copy mismatch block=%d slot=%d lane=%d\n",b,j,t);
                    std::exit(4);
                }
            }
        }
        if constexpr (Mma>0) {
            std::vector<float> result(blocks*threads*4);
            OK(cudaMemcpy(result.data(),sums,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
            for (float f : result) if (f != groups*Mma*16) {
                std::fprintf(stderr,"Tensor Core result mismatch: %f\n",f);
                std::exit(4);
            }
            OK(cudaFree(sums));
        }
        OK(cudaFree(out)); OK(cudaFree(in));
        return us;
    });
}
} // namespace

void suite() {
#ifdef GROUPS_SMOKE
    point<2,4>("smoke",1);
    point<2,4,4>("smoke_mma",1);
    point<16,1>("smoke_group",1);
    point<2,8>("smoke_pitch",1,128,17);
    return;
#endif
    // Independent group length and depth scans; each CTA copies 2 MiB in total.
    point<1,1>("copies_1"); point<2,1>("copies_2"); point<4,1>("copies_4");
    point<8,1>("copies_8"); point<16,1>("copies_16");
    point<16,1>("window64_1"); point<8,2>("window64_2");
    point<4,4>("window64_4"); point<2,8>("window64_8");
    point<2,1>("depth_1"); point<2,2>("depth_2"); point<2,4>("depth_4"); point<2,8>("depth_8");
    point<2,4>("mma_0"); point<2,4,4>("mma_4"); point<2,4,16>("mma_16"); point<2,4,64>("mma_64");
    for (int kib : {8,32,128,256,512}) point<2,4>("reuse_"+std::to_string(kib),sms,kib);
    point<2,4>("layout_cta",sms,128,1,false);
    for (int pitch : {1,5,17}) point<2,4>("layout_pitch_"+std::to_string(pitch),sms,128,pitch);
    for (int n : {1,8,16,32,64,sms==132 ? 90 : 72,sms-4,sms-1,sms})
        point<2,4>("wave_"+std::to_string(n),n);
}
