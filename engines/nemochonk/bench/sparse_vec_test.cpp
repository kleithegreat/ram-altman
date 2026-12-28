// Compare raw FP32 stdout from separate LLAMA_NEMOCHONK_SPARSE_VEC=0 and =1 processes.
#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int bound = 2048;

static void fill_cache(ggml_tensor * t, std::mt19937 & rng) {
    std::vector<uint8_t> data(ggml_nbytes(t));
    const size_t stride = ggml_type_size(t->type);
    for (size_t off = 0; off < data.size(); off += stride) {
        const float d = (1 + rng() % 16) / (t->type == GGML_TYPE_Q8_0 ? 2048.0f : 128.0f);
        const auto scale = ggml_fp32_to_fp16(d);
        std::memcpy(data.data() + off, &scale, sizeof(scale));
        for (size_t j = sizeof(scale); j < stride; j += sizeof(uint32_t)) {
            const uint32_t bits = rng();
            std::memcpy(data.data() + off + j, &bits, sizeof(bits));
        }
    }
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
}

static void set_mask(ggml_tensor * mask, int length, int trial) {
    const auto hidden = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> m(mask->ne[0], hidden);
    const int visible = trial == 0 || trial == 4 ? 1 : bound;
    for (int i = 0; i < visible; ++i) {
        int row = length - 1 - i; // last row or contiguous tail
        float bias = 0.0f;
        if (trial == 2) {
            row = int64_t(i) * (length - 1) / (bound - 1);
            bias = -(i % 13) * 0.25f;
        } else if (trial == 3) {
            const int group = (i / 4) * (length / 4 - 1) / (bound / 4 - 1);
            row = 4 * group + i % 4;
        } else if (trial == 4) {
            row = 1; // masked lane zero, then whole empty split-K blocks
        }
        GGML_ASSERT(row >= 0 && row < length && m[row] == hidden);
        m[row] = ggml_fp32_to_fp16(bias);
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
}

static void check_attention(ggml_backend_t backend, ggml_type type, int length) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    const int padded = GGML_PAD(length, 256);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, 1);
    auto * k = ggml_new_tensor_3d(ctx, type, 256, 1, padded);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, padded, 1);
    auto * out = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                                     ggml_permute(ctx, k, 0, 2, 1, 3),
                                     ggml_permute(ctx, v, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    ggml_flash_attn_ext_set_n_kv_max(out, bound);
    GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf && ggml_backend_supports_op(backend, out));

    std::mt19937 rng(11400);
    fill_cache(k, rng);
    fill_cache(v, rng);
    std::vector<float> query(ggml_nelements(q)), result(ggml_nelements(out));
    for (auto & x : query) {
        x = (int(rng() % 65536) - 32768) / 8192.0f;
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));

    for (int trial = 0; trial < 5; ++trial) {
        set_mask(mask, length, trial);
        for (int i = 0; i < 3; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        }
        constexpr int reps = 64;
        const int64_t start = ggml_time_us();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const double us = double(ggml_time_us() - start) / reps;
        std::fprintf(stderr, "%s length=%d padded=%d trial=%d us=%.2f\n", ggml_type_name(type), length, padded, trial, us);
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }));
        GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), stdout) == result.size());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        // 3840 is the dense control; 4096 meets the inclusive 2 * bound threshold.
        for (int length : {3840, 4096, 8193, 204800, 524288}) {
            check_attention(backend, type, length);
        }
    }
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
