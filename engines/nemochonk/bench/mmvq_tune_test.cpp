// Link against the dev tree's ggml-base and ggml-cuda, plus cudart and CUPTI.
#include <ggml-alloc.h>
#include <ggml-cuda.h>
#include <cuda_runtime_api.h>
#include <cupti.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <vector>

enum path { plain, group, up, down, residual };
struct shape {
    ggml_type type;
    path op;
    int k;
    std::vector<int> rows;
    int calls;
};

// GSQ-RCO-IQ2_S e9144389: one decode, with attention projections grouped by weight type.
static const shape cases[] = {
    {GGML_TYPE_Q8_0, plain, 3072, {12288}, 4},
    {GGML_TYPE_Q8_0, plain, 12288, {3072}, 4},
    {GGML_TYPE_Q8_0, plain, 3072, {4096}, 8},
    {GGML_TYPE_Q8_0, plain, 4096, {3072}, 8},
    {GGML_TYPE_Q8_0, plain, 3072, {768}, 28},
    {GGML_TYPE_Q8_0, residual, 768, {3072}, 28},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 9216, 4608, 1536}, 5},
    {GGML_TYPE_IQ3_S, group, 3072, {9216, 4608, 1536}, 7},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 4608, 1536}, 5},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 9216, 1536}, 4},
    {GGML_TYPE_IQ3_S, group, 3072, {4608}, 2},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 4608}, 1},
    {GGML_TYPE_IQ3_S, group, 3072, {4608, 1536}, 1},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 9216}, 1},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 1536}, 1},
    {GGML_TYPE_IQ3_S, group, 3072, {9216, 4608}, 1},
    {GGML_TYPE_IQ3_S, group, 3072, {3072, 9216, 4608}, 1},
    {GGML_TYPE_IQ3_S, plain, 1536, {3072}, 12},
    {GGML_TYPE_IQ3_S, plain, 3072, {4096}, 15},
    {GGML_TYPE_IQ3_S, plain, 4096, {3072}, 15},
    {GGML_TYPE_IQ3_S, down, 4096, {768}, 1},
    {GGML_TYPE_IQ3_S, up, 768, {4096}, 4},
    {GGML_TYPE_IQ3_XXS, up, 768, {4096}, 11},
    {GGML_TYPE_IQ3_XXS, down, 4096, {768}, 4},
    {GGML_TYPE_IQ3_XXS, plain, 1536, {3072}, 3},
    {GGML_TYPE_IQ3_XXS, plain, 3072, {4096}, 1},
    {GGML_TYPE_IQ3_XXS, group, 3072, {9216}, 4},
    {GGML_TYPE_IQ3_XXS, group, 3072, {1536}, 2},
    {GGML_TYPE_IQ3_XXS, group, 3072, {3072}, 2},
    {GGML_TYPE_IQ3_XXS, group, 3072, {4608, 1536}, 1},
    {GGML_TYPE_IQ3_XXS, group, 3072, {3072, 4608}, 1},
    {GGML_TYPE_IQ3_XXS, group, 3072, {3072, 1536}, 1},
    {GGML_TYPE_IQ3_XXS, group, 3072, {9216, 1536}, 1},
    {GGML_TYPE_IQ2_S, up, 768, {4096}, 9},
    {GGML_TYPE_IQ2_S, down, 4096, {768}, 9},
    {GGML_TYPE_IQ2_S, plain, 1536, {3072}, 2},
    {GGML_TYPE_IQ2_S, plain, 3072, {4096}, 2},
    {GGML_TYPE_IQ2_S, plain, 3072, {9216}, 4},
    {GGML_TYPE_IQ2_S, plain, 3072, {3072}, 2},
    {GGML_TYPE_IQ4_XS, plain, 1536, {3072}, 14},
    {GGML_TYPE_IQ4_XS, plain, 3072, {4096}, 8},
    {GGML_TYPE_IQ4_XS, plain, 4096, {3072}, 10},
    {GGML_TYPE_IQ4_XS, group, 3072, {4608}, 6},
    {GGML_TYPE_IQ4_XS, group, 3072, {3072}, 4},
    {GGML_TYPE_IQ4_XS, group, 3072, {9216}, 2},
    {GGML_TYPE_IQ4_XS, group, 3072, {3072, 1536}, 1},
    {GGML_TYPE_IQ4_XS, group, 3072, {1536}, 1},
    {GGML_TYPE_IQ4_XS, plain, 3072, {262144}, 1},
    // IQ4_NL is absent from the GGUF. These are controls on the same dimensions.
    {GGML_TYPE_IQ4_NL, plain, 3072, {4096}, 1},
    {GGML_TYPE_IQ4_NL, up, 768, {4096}, 1},
};

struct sample {
    uint64_t start;
    double us;
    int blocks, threads, regs;
    std::string name;
};
static std::mutex lock;
static std::vector<sample> kernels;

static void CUPTIAPI request(uint8_t ** buf, size_t * size, size_t * max) {
    *size = 1 << 20;
    *max = 0;
    *buf = (uint8_t *) std::aligned_alloc(8, *size);
    GGML_ASSERT(*buf);
}

static void CUPTIAPI complete(CUcontext, uint32_t, uint8_t * buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity * record = nullptr;
    while (cuptiActivityGetNextRecord(buf, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            continue;
        }
        const auto * k = (const CUpti_ActivityKernel9 *) record;
        if (!std::strstr(k->name, "mul_mat_vec_q")) {
            continue;
        }
        kernels.push_back({k->start, (k->end - k->start)/1000.0, k->gridX*k->gridY, k->blockX*k->blockY,
                           k->registersPerThread, k->name});
    }
    std::free(buf);
}

static sample measure(ggml_backend_t gpu, ggml_cgraph * graph, bool fast, bool sibling, void * scratch) {
    const char * flag = "LLAMA_NEMOCHONK_FAST_MMVQ";
    GGML_ASSERT((fast ? unsetenv(flag) : setenv(flag, "0", 1)) == 0);
    // Displace previous weights from the 5 MiB L2 before either launch.
    GGML_ASSERT(cudaMemcpy((char *) scratch + (16 << 20), scratch, 16 << 20, cudaMemcpyDeviceToDevice) == cudaSuccess);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(cuptiActivityFlushAll(0) == CUPTI_SUCCESS);
    std::lock_guard<std::mutex> guard(lock);
    std::vector<sample> work;
    work.swap(kernels);
    std::sort(work.begin(), work.end(), [](const sample & a, const sample & b) { return a.start < b.start; });
    if (work.size() != (sibling ? 2u : 1u)) {
        for (const auto & k : work) {
            std::fprintf(stderr, "Unexpected kernel: %s\n", k.name.c_str());
        }
        GGML_ABORT("Unexpected kernel count: %zu", work.size());
    }
    GGML_ASSERT(work.front().us > 0);
    return work.front();
}

static std::mt19937 rng(11400);
static void fill_f32(ggml_tensor * t) {
    std::vector<float> data(ggml_nelements(t));
    for (float & x : data) {
        x = int32_t(rng())*0x1p-31f;
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

// All tested formats start each block with an FP16 scale; the other bits are unrestricted.
static void fill_weights(ggml_tensor * t, int expert) {
    const size_t bs = ggml_type_size(t->type);
    std::vector<uint32_t> data(t->nb[2]/4);
    GGML_ASSERT(data.size()*4 == t->nb[2]);
    for (auto & x : data) {
        x = rng();
    }
    for (size_t i = 0; i < t->nb[2]; i += bs) {
        ((uint8_t *) data.data())[i + 1] = 0x10 + (rng() & 15);
    }
    ggml_backend_tensor_set(t, data.data(), expert*t->nb[2], t->nb[2]);
}

static bool run(ggml_backend_t gpu, const shape & s, void * scratch) {
    constexpr int32_t active[] = {511, 1, 108, 323, 0, 12, 83, 256, 95, 10};
    const bool routed = s.op == up || s.op == down;
    const int used = routed ? 10 : 1;
    auto * ctx = ggml_init({ggml_graph_overhead() + 128*1024, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.k, s.op == down ? used : 1);
    auto * ids = routed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, 1) : nullptr;
    auto * bias = s.op == residual ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.rows.front()) : nullptr;
    std::vector<ggml_tensor *> weights, outputs;
    size_t bytes = 0, count = 0;
    std::string rows;
    for (int n : s.rows) {
        auto * w = ggml_new_tensor_3d(ctx, s.type, s.k, n, routed ? 512 : 1);
        auto * y = routed ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
        if (bias) {
            y = ggml_add(ctx, bias, y);
        }
        ggml_build_forward_expand(graph, y);
        weights.push_back(w);
        outputs.push_back(y);
        bytes += w->nb[2]*used;
        count += ggml_nelements(y);
        rows += (rows.empty() ? "" : "+") + std::to_string(n);
    }
    // A singleton shares x with a different weight type; time just its first launch.
    const bool sibling = s.op == group && s.rows.size() == 1;
    if (sibling) {
        auto * w = ggml_new_tensor_2d(ctx, s.type == GGML_TYPE_IQ3_S ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ3_S,
                                    s.k, s.rows.front() == 1536 ? 4608 : 1536);
        weights.push_back(w);
        ggml_build_forward_expand(graph, ggml_mul_mat(ctx, w, x));
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    for (auto * w : weights) {
        for (int i = 0; i < used; ++i) {
            fill_weights(w, routed ? active[i] : 0);
        }
    }
    if (ids) {
        ggml_backend_tensor_set(ids, active, 0, sizeof(active));
    }
    if (bias) {
        fill_f32(bias);
    }

    std::vector<float> out[2] = {std::vector<float>(count), std::vector<float>(count)};
    std::vector<double> times[2];
    sample info[2];
    double max_abs = 0, err = 0, norm = 0;
    size_t diff = 0, nonfinite = 0;
    int wins = 0;
    for (int i = 0; i < s.calls; ++i) {
        fill_f32(x);
        for (int mode : {i & 1, 1 - (i & 1)}) {
            for (auto * y : outputs) {
                ggml_backend_tensor_memset(y, mode ? 0xff : 0x55, 0, ggml_nbytes(y));
            }
            info[mode] = measure(gpu, graph, mode, sibling, scratch);
            GGML_ASSERT((info[mode].name.find("mmvq_group_args") != std::string::npos) == (s.op == group));
            GGML_ASSERT((info[mode].name.find("id_rows") != std::string::npos) == (s.op == up && s.type != GGML_TYPE_IQ4_NL));
            times[mode].push_back(info[mode].us);
            size_t offset = 0;
            for (auto * y : outputs) {
                ggml_backend_tensor_get(y, out[mode].data() + offset, 0, ggml_nbytes(y));
                offset += ggml_nelements(y);
            }
        }
        wins += info[1].us < info[0].us;
        for (size_t j = 0; j < count*sizeof(float); ++j) {
            diff += ((uint8_t *) out[0].data())[j] != ((uint8_t *) out[1].data())[j];
        }
        for (size_t j = 0; j < count; ++j) {
            const double a = out[0][j], b = out[1][j];
            nonfinite += !std::isfinite(a) || !std::isfinite(b);
            max_abs = std::max(max_abs, std::abs(a - b));
            err += (a - b)*(a - b);
            norm += a*a;
        }
    }
    auto median = [](std::vector<double> & v) {
        std::sort(v.begin(), v.end());
        return (v[(v.size() - 1)/2] + v[v.size()/2])/2;
    };
    const double ref = median(times[0]), fast = median(times[1]);
    const char * paths[] = {"plain", "group", "up", "down", "residual"};
    std::printf("%s %s K=%d rows=%s experts=%d bytes=%zu calls=%d ref_us=%.3f fast_us=%.3f speedup=%.3fx "
                "ref_GB/s=%.1f fast_GB/s=%.1f diff_bytes=%zu max_abs_err=%.9g rel_l2=%.9g nonfinite=%zu "
                "blocks=%d/%d threads=%d/%d regs=%d/%d changed=%d wins=%d\n",
                ggml_type_name(s.type), paths[s.op], s.k, rows.c_str(), used, bytes, s.calls, ref, fast, ref/fast,
                bytes/(1000*ref), bytes/(1000*fast), diff, max_abs, std::sqrt(err/norm), nonfinite,
                info[0].blocks, info[1].blocks, info[0].threads, info[1].threads, info[0].regs, info[1].regs,
                info[0].name != info[1].name, wins);
    std::fflush(stdout);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return diff == 0 && nonfinite == 0 && norm > 0;
}

int main() {
    GGML_ASSERT(setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1) == 0);
    GGML_ASSERT(cuptiActivityRegisterCallbacks(request, complete) == CUPTI_SUCCESS);
    GGML_ASSERT(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) == CUPTI_SUCCESS);
    auto * gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    void * scratch = nullptr;
    GGML_ASSERT(cudaMalloc(&scratch, 32 << 20) == cudaSuccess);
    GGML_ASSERT(cudaMemset(scratch, 0xa5, 32 << 20) == cudaSuccess);
    bool ok = true;
    for (const auto & s : cases) {
        ok &= run(gpu, s, scratch);
    }
    GGML_ASSERT(cudaFree(scratch) == cudaSuccess);
    ggml_backend_free(gpu);
    GGML_ASSERT(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) == CUPTI_SUCCESS);
    return ok ? 0 : 1;
}
