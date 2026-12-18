// RTX 3080 / sm_86 microbenchmarks. See docs/benchmarks.md.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

#define CUDA(expr) do {                                                \
    cudaError_t e = (expr);                                            \
    if (e != cudaSuccess) {                                            \
        fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr,  \
                cudaGetErrorString(e));                                \
        exit(1);                                                       \
    }                                                                  \
} while (0)

constexpr int threads = 256, chains = 4, steps = 960, blocksPerSM = 30;
static_assert(steps + chains < 1024);
constexpr int trials = 9;
constexpr size_t MiB = 1 << 20, bytes = 128 * MiB;
enum Mode { F16_F32, F16_F16, BF16_F32 };

__device__ __forceinline__ unsigned long long ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t halves(float x) {
    return __half_as_ushort(__float2half_rn(x)) * 0x10001u;
}

// Each k=8 half of a step adds 1/2. Stay below 1024 so FP16 can resolve it.
template<Mode mode>
__global__ void tensor(uint4 a, uint2 b, unsigned *errors, uint2 *ticks) {
    float4 f[chains];
    uint2 h[chains];
    #pragma unroll
    for (int j = 0; j < chains; ++j) {
        float seed = j + 1;
        f[j] = make_float4(seed, seed, seed, seed);
        h[j] = make_uint2(halves(seed), halves(seed));
    }
    auto t0 = ns();
    auto c0 = clock64();
    #pragma unroll 16
    for (int k = 0; k < steps; ++k) {
        #pragma unroll
        for (int j = 0; j < chains; ++j) {
            if constexpr (mode == F16_F16) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                    : "+r"(h[j].x), "+r"(h[j].y)
                    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
            } else if constexpr (mode == F16_F32) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(f[j].x), "+f"(f[j].y), "+f"(f[j].z), "+f"(f[j].w)
                    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(f[j].x), "+f"(f[j].y), "+f"(f[j].z), "+f"(f[j].w)
                    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
            }
        }
    }
    auto dc = clock64() - c0;
    auto dt = ns() - t0;
    if (!threadIdx.x) ticks[blockIdx.x] = make_uint2(dc, dt);
    bool bad = false;
    #pragma unroll
    for (int j = 0; j < chains; ++j) {
        float expected = steps + j + 1;
        if constexpr (mode == F16_F16)
            bad |= h[j].x != halves(expected) || h[j].y != halves(expected);
        else
            bad |= f[j].x != expected || f[j].y != expected ||
                   f[j].z != expected || f[j].w != expected;
    }
    if (bad) atomicAdd(errors, 1u);
}

// 128-bit coalesced loads, each input read once. Write one checksum per 64 vectors.
constexpr int vectors = bytes / sizeof(uint4), readers = vectors / 64;
__global__ void readVRAM(const uint4 *src, uint4 *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 r = {};
    #pragma unroll 8
    for (int k = 0; k < 64; ++k) {
        uint4 v = src[i + k * readers];
        r.x ^= v.x; r.y ^= v.y; r.z ^= v.z; r.w ^= v.w;
    }
    dst[i] = r;
}

__global__ void copyVRAM(const uint4 *src, uint4 *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

struct Timer {
    cudaEvent_t start, stop;
    Timer() { CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    template<class F> double us(int batch, F run) {
        CUDA(cudaEventRecord(start));
        for (int i = 0; i < batch; ++i) run();
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms * 1000.0 / batch;
    }
};

using Samples = std::vector<double>;
double median(Samples v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void printSamples(const Samples &v) {
    printf("[");
    for (size_t i = 0; i < v.size(); ++i) printf("%s%.4f", i ? ", " : "", v[i]);
    printf("]");
}

void benchTensor(Timer &timer, int sms) {
    int blocks = sms * blocksPerSM;
    unsigned *errors;
    uint2 *ticks;
    CUDA(cudaMalloc(&errors, sizeof(*errors)));
    CUDA(cudaMemset(errors, 0, sizeof(*errors)));
    CUDA(cudaMalloc(&ticks, blocks * sizeof(uint2)));
    std::vector<uint2> hostTicks(blocks);
    auto run = [&](int m) {
        unsigned q = m == BF16_F32 ? 0x3e803e80 : 0x34003400;
        uint4 a = make_uint4(q, q, q, q);
        uint2 b = make_uint2(q, q);
        switch (m) {
            case F16_F32: tensor<F16_F32><<<blocks, threads>>>(a, b, errors, ticks); break;
            case F16_F16: tensor<F16_F16><<<blocks, threads>>>(a, b, errors, ticks); break;
            case BF16_F32: tensor<BF16_F32><<<blocks, threads>>>(a, b, errors, ticks); break;
        }
    };
    for (int i = 0; i < 36; ++i) run(i % 3);
    CUDA(cudaDeviceSynchronize());
    Samples us[3], mhz[3];
    for (int i = 0; i < trials; ++i) {
        for (int j = 0; j < 3; ++j) {
            int m = (i + j) % 3;
            us[m].push_back(timer.us(1, [&] { run(m); }));
            CUDA(cudaMemcpy(hostTicks.data(), ticks, blocks * sizeof(uint2), cudaMemcpyDeviceToHost));
            Samples rates;
            for (auto t : hostTicks) rates.push_back(1000.0 * t.x / t.y);
            mhz[m].push_back(median(rates));
        }
    }
    unsigned bad;
    CUDA(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(errors));
    CUDA(cudaFree(ticks));
    if (bad) { fprintf(stderr, "%u tensor lane checks failed\n", bad); exit(1); }

    double flops = double(blocks) * (threads / 32) * chains * steps * (2 * 16 * 8 * 16);
    printf("  \"mma\": {\"blocks\": %d, \"threads\": %d, \"chains\": %d, \"steps\": %d, "
           "\"flops_per_launch\": %.0f, \"failed_lanes\": %u, \"modes\": [\n",
           blocks, threads, chains, steps, flops, bad);
    const char *names[] = {"fp16_fp32", "fp16_fp16", "bf16_fp32"};
    for (int m = 0; m < 3; ++m) {
        double rate = flops / median(us[m]) / 1e6;
        double peak = sms * median(mhz[m]) * 1024 / 1e6;
        double best = flops / *std::min_element(us[m].begin(), us[m].end()) / 1e6;
        printf("    {\"input_acc\": \"%s\", \"median_us\": %.4f, \"tflops\": %.3f, \"best_tflops\": %.3f, "
               "\"sm_mhz\": %.2f, \"half_rate_tflops\": %.3f, \"full_rate_tflops\": %.3f, "
               "\"full_rate_pct\": %.2f, \"event_us\": ", names[m], median(us[m]), rate,
               best, median(mhz[m]), peak / 2, peak, 100 * rate / peak);
        printSamples(us[m]);
        printf(", \"trial_mhz\": ");
        printSamples(mhz[m]);
        printf("}%s\n", m == 2 ? "" : ",");
    }
    printf("  ]},\n");
}

template<class F>
void bandwidth(Timer &timer, const char *name, size_t traffic, int batch, F run) {
    timer.us(2, run);
    Samples us;
    for (int i = 0; i < trials; ++i) us.push_back(timer.us(batch, run));
    printf("    {\"operation\": \"%s\", \"bytes\": %zu, \"batch\": %d, "
           "\"median_us\": %.4f, \"GB_s\": %.3f, \"event_us\": ",
           name, traffic, batch, median(us), traffic / median(us) / 1000);
    printSamples(us);
}

void pinned(Timer &timer, void *host, void *dev, size_t size, bool h2d) {
    auto transfer = [&] {
        if (h2d) CUDA(cudaMemcpyAsync(dev, host, size, cudaMemcpyHostToDevice));
        else CUDA(cudaMemcpyAsync(host, dev, size, cudaMemcpyDeviceToHost));
    };
    int batch = std::clamp<int>(16 * MiB / size, 1, 256);
    bandwidth(timer, h2d ? "H2D" : "D2H", size, batch, transfer);
    Samples latency;
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i < trials; ++i) {
        auto start = Clock::now();
        transfer();
        CUDA(cudaStreamSynchronize(0));
        latency.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
    }
    printf(", \"median_host_sync_us\": %.4f, \"host_sync_us\": ", median(latency));
    printSamples(latency);
    printf("}");
}

uint32_t nextWord(uint32_t state) {
    state ^= state << 13;
    state ^= state >> 17;
    return state ^ (state << 5);
}

void checkWords(const uint32_t *host, size_t size) {
    uint32_t state = 1;
    for (size_t i = 0; i < size / 4; ++i) {
        state = nextWord(state);
        if (host[i] != state) { fprintf(stderr, "Copy mismatch at word %zu\n", i); exit(1); }
    }
}

void benchMemory(Timer &timer) {
    uint4 *src, *dst;
    uint32_t *host;
    CUDA(cudaMalloc(&src, bytes));
    CUDA(cudaMalloc(&dst, bytes));
    CUDA(cudaMallocHost(&host, bytes));
    uint32_t state = 1;
    for (size_t i = 0; i < bytes / 4; ++i) host[i] = state = nextWord(state);
    CUDA(cudaMemcpy(src, host, bytes, cudaMemcpyHostToDevice));
    printf("  \"vram\": [\n");
    bandwidth(timer, "read", bytes, 8, [&] { readVRAM<<<readers / threads, threads>>>(src, dst); });
    std::vector<uint32_t> sums(readers * 4);
    CUDA(cudaMemcpy(sums.data(), dst, sums.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < bytes / 4; ++i) sums[i % (readers * 4)] ^= host[i];
    if (std::any_of(sums.begin(), sums.end(), [](auto x) { return x != 0; })) {
        fprintf(stderr, "VRAM read checksum mismatch\n");
        exit(1);
    }
    printf("},\n");
    bandwidth(timer, "copy_read_plus_write", bytes * 2, 8,
              [&] { copyVRAM<<<vectors / threads, threads>>>(src, dst); });
    CUDA(cudaMemcpy(host, dst, bytes, cudaMemcpyDeviceToHost));
    checkWords(host, bytes);
    CUDA(cudaMemset(src, 0, bytes));
    printf("}\n  ],\n  \"pinned\": [\n");
    // Three projections of width 4096, e.g. intermediate=2048 at 4/8/16 bits.
    for (size_t size : {size_t(4), size_t(4096), 3 * MiB / 4, 3 * MiB / 2, 3 * MiB,
                        6 * MiB, 12 * MiB, 24 * MiB, 48 * MiB, 96 * MiB}) {
        pinned(timer, host, src, size, true);
        printf(",\n");
    }
    std::string pci = "/sys/bus/pci/devices/";
    char bus[32];
    CUDA(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    pci += bus;
    double speed = 0;
    int width = 0;
    std::ifstream(pci + "/current_link_speed") >> speed;
    std::ifstream(pci + "/current_link_width") >> width;
    memset(host, 0, 96 * MiB);
    CUDA(cudaMemcpy(host, src, 96 * MiB, cudaMemcpyDeviceToHost));
    checkWords(host, 96 * MiB);
    memset(host, 0, 24 * MiB);
    for (size_t size : {size_t(4), size_t(4096), 24 * MiB}) {
        pinned(timer, host, dst, size, false);
        if (size != 24 * MiB) printf(",\n");
    }
    checkWords(host, 24 * MiB);
    printf("\n  ],\n  \"pcie_after_h2d\": {\"GT_s\": %.1f, \"lanes\": %d},\n"
           "  \"memory_checks_passed\": true\n", speed, width);
    CUDA(cudaFreeHost(host));
    CUDA(cudaFree(src));
    CUDA(cudaFree(dst));
}

int main() {
    cudaDeviceProp gpu;
    CUDA(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major != 8 || gpu.minor != 6) {
        fprintf(stderr, "Expected sm_86, found sm_%d%d\n", gpu.major, gpu.minor);
        return 1;
    }
    int memKHz, driver;
    CUDA(cudaDeviceGetAttribute(&memKHz, cudaDevAttrMemoryClockRate, 0));
    CUDA(cudaDriverGetVersion(&driver));
    std::string unlock = "unavailable", targets = "unavailable";
    std::ifstream("/sys/module/gpu_unlock/version") >> unlock;
    std::ifstream("/sys/module/gpu_unlock/parameters/targets") >> targets;
    auto now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%FT%TZ", std::gmtime(&now));
    printf("{\n  \"utc\": \"%s\", \"gpu\": \"%s\", \"arch\": \"sm_86\", \"sms\": %d, "
           "\"vram_bytes\": %zu, \"l2_bytes\": %d,\n"
           "  \"cuda_driver_api\": %d, \"nvcc\": \"%d.%d.%d\", \"host_gcc\": \"%s\",\n"
           "  \"gpu_unlock_version\": \"%s\", \"gpu_unlock_targets\": \"%s\",\n"
           "  \"memory_bus_bits\": %d, \"memory_peak_khz\": %d, \"memory_peak_GB_s\": %.3f,\n",
           stamp, gpu.name, gpu.multiProcessorCount, gpu.totalGlobalMem, gpu.l2CacheSize,
           driver, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__, __VERSION__,
           unlock.c_str(), targets.c_str(), gpu.memoryBusWidth, memKHz,
           memKHz * 2.0 * gpu.memoryBusWidth / 8e6);
    Timer timer;
    benchTensor(timer, gpu.multiProcessorCount);
    benchMemory(timer);
    printf("}\n");
}
