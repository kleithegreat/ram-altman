// Compile with nvcc -x cu -std=c++17 -arch=sm_86 -O3 -use_fast_math -extended-lambda and ggml/{include,src}.
#include "ggml-cuda/mmq-load-tiles.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

template<ggml_type type, bool fast, bool timing>
__global__ void unpack(const char * input, int * output) {
    static_assert(type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS);
    constexpr int J = 64;
    constexpr auto cfg = ggml_cuda_mmq_get_config(type, J, false, GGML_PREC_Q8);
    constexpr int stride = ggml_cuda_mmq_get_sram_stride(type, J, false, GGML_PREC_Q8);
#ifdef __CUDA_ARCH__
    static_assert(__CUDA_ARCH__ == 860 && ggml_cuda_get_physical_warp_size() == 32);
    static_assert(cfg.I == 128 && cfg.nthreads == 256 && cfg.K_vram == QK_K);
    static_assert(stride == 76 && !ggml_cuda_mmq_get_sram_staggered(type, J, false, GGML_PREC_Q8));
#endif
    __shared__ int tile[cfg.I * stride];
    const int first = blockIdx.x * cfg.I;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        if constexpr (fast) {
            ggml_cuda_mmq_load_tiles_iq3_s<type, J, false>(input, nullptr, tile, first, cfg.I - 1, 1);
        } else {
            ggml_cuda_mmq_load_tiles_iq3_s<type, J, false, false>(input, nullptr, tile, first, cfg.I - 1, 1);
        }
    } else {
        if constexpr (fast) {
            ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, false>(input, nullptr, tile, first, cfg.I - 1, 1);
        } else {
            ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, false, false>(input, nullptr, tile, first, cfg.I - 1, 1);
        }
    }
    __syncthreads();

    const int tid = 32 * threadIdx.y + threadIdx.x;
    int checksum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Two rows apart puts each group of eight lanes on distinct shared banks.
        const int row = 64 * (i / 2) + 2 * (tid / 8) + i % 2;
#pragma unroll
        for (int j = 0; j < 72; j += 8) {
            const int col = j + tid % 8;
            const int word = tile[row * stride + col];
            if constexpr (timing) {
                checksum ^= word;
            } else {
                output[(first + row) * 72 + col] = word;
            }
        }
    }
    if constexpr (timing) {
        output[blockIdx.x * cfg.nthreads + tid] = checksum;
    }
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<ggml_type type>
static void run(const char * name) {
    constexpr bool xxs = type == GGML_TYPE_IQ3_XXS;
    using block = std::conditional_t<xxs, block_iq3_xxs, block_iq3_s>;
    constexpr int grids = xxs ? 256 : 512;
    constexpr int signs = xxs ? 128 : 256;
    constexpr int rows = grids * signs;
    constexpr int batches = grids / 32;
    constexpr size_t bytes = rows * 72 * sizeof(int);
    std::vector<block> input(rows);
    std::vector<unsigned char> ref(bytes), fast(bytes);
    char * x;
    int * y;
    check(cudaMalloc(&x, rows * sizeof(block)));
    check(cudaMalloc(&y, bytes));
    const dim3 threads(32, 8);
    for (int batch = 0; batch < batches; ++batch) {
        for (int r = 0; r < rows; ++r) {
            block & b = input[r];
            b.d = __float2half((1 + r % 127) / 128.0f);
            for (int s = 0; s < 8; ++s) {
                const uint32_t scale = (r + 5*s) & 15;
                uint32_t aux = scale << 28;
                if constexpr (!xxs) {
                    b.qh[s] = 0;
                    if (s % 2 == 0) {
                        b.scales[s/2] = 0;
                    }
                    b.scales[s/2] |= scale << (4*(s%2));
                }
                for (int l = 0; l < 4; ++l) {
                    const int slot = 4*s + l;
                    // Odd multipliers permute all (lo, sign) pairs at each slot modulo rows.
                    const int v = (r * (2*slot + 1) + 997*slot) & (rows - 1);
                    const int lo = v % grids;
                    const uint32_t sign = v / grids;
                    // For fixed lo and sign, batch and slot span every hi exactly once.
                    const int hi = (32*batch + slot) ^ lo ^ sign;
                    b.qs[2*slot] = lo & 255;
                    b.qs[2*slot + 1] = hi & 255;
                    if constexpr (xxs) {
                        aux |= sign << (7*l);
                    } else {
                        b.qh[s] |= ((lo >> 8) | ((hi >> 8) << 1)) << (2*l);
                        b.signs[slot] = sign;
                    }
                }
                if constexpr (xxs) {
                    std::memcpy(b.qs + 64 + 4*s, &aux, sizeof(aux));
                }
            }
        }
        check(cudaMemcpy(x, input.data(), rows * sizeof(block), cudaMemcpyHostToDevice));
        check(cudaMemset(y, 0x55, bytes));
        unpack<type, false, false><<<rows/128, threads>>>(x, y);
        check(cudaGetLastError());
        check(cudaMemcpy(ref.data(), y, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemset(y, 0xaa, bytes));
        unpack<type, true, false><<<rows/128, threads>>>(x, y);
        check(cudaGetLastError());
        check(cudaMemcpy(fast.data(), y, bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < bytes; ++i) {
            if (ref[i] != fast[i]) {
                std::fprintf(stderr, "%s batch=%d row=%zu byte=%zu ref=%02x fast=%02x\n",
                             name, batch, i/288, i%288, ref[i], fast[i]);
                std::exit(1);
            }
        }
    }
    std::printf("%s grid_pairs_x_signs=%d checked_bytes=%zu diff_bytes=0\n", name, grids*grids*signs, batches*bytes);

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    auto measure = [&](bool candidate) {
        constexpr int reps = 32;
        check(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) {
            if (candidate) {
                unpack<type, true, true><<<rows/128, threads>>>(x, y);
            } else {
                unpack<type, false, true><<<rows/128, threads>>>(x, y);
            }
        }
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        return ms * 1000.0 / reps;
    };
    measure(false);
    measure(true);
    for (int pair = 0; pair < 10; ++pair) {
        double us[2];
        const int first = pair % 2;
        us[first] = measure(first);
        us[1-first] = measure(1-first);
        std::printf("%s rows=%d pair=%d first=%s ref_us=%.3f fast_us=%.3f speedup=%.3f\n",
                    name, rows, pair, first ? "fast" : "ref", us[0], us[1], us[0]/us[1]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(y));
    check(cudaFree(x));
}

int main() {
    cudaDeviceProp device;
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major != 8 || device.minor != 6) {
        std::fprintf(stderr, "Expected SM86, found %s (SM%d%d)\n", device.name, device.major, device.minor);
        return 1;
    }
    std::printf("%s SM86 MMQ J=64 loader + checksum\n", device.name);
    run<GGML_TYPE_IQ3_S>("IQ3_S");
    run<GGML_TYPE_IQ3_XXS>("IQ3_XXS");
}
