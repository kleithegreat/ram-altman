// Compare exact attention rows across plugins; see docs/decode.md.
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void fill_cache(ggml_tensor * t, std::mt19937 & rng) {
    std::vector<uint8_t> data(ggml_nbytes(t));
    const size_t stride = ggml_type_size(t->type);
    for (size_t off = 0; off < data.size(); off += stride) {
        const float d = (1 + rng() % 16) / (t->type == GGML_TYPE_Q8_0 ? 2048.0f : 128.0f);
        const auto scale = ggml_fp32_to_fp16(d);
        std::memcpy(data.data() + off, &scale, 2);
        for (size_t j = 2; j < stride; j += 4) {
            const uint32_t bits = rng();
            std::memcpy(data.data() + off + j, &bits, 4);
        }
    }
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
}

static void check(ggml_backend_t backend, ggml_type type, int length) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    const int padded = GGML_PAD(length, 256);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 16);
    auto * k = ggml_new_tensor_3d(ctx, type, 256, 2, padded);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, padded, 1);
    auto * out = ggml_flash_attn_ext(ctx, q, ggml_permute(ctx, k, 0, 2, 1, 3),
                                    ggml_permute(ctx, v, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    ggml_flash_attn_ext_set_n_kv_max(out, 2051);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf && ggml_backend_supports_op(backend, out));
    std::mt19937 rng(11400);
    fill_cache(k, rng);
    fill_cache(v, rng);
    std::vector<float> query(ggml_nelements(q)), result(ggml_nelements(out));
    for (auto & x : query) x = (int(rng() % 65536) - 32768) / 8192.0f;
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    for (int trial = 0; trial < 4; ++trial) {
        std::vector<ggml_fp16_t> m(padded, ggml_fp32_to_fp16(-INFINITY));
        const int visible = trial == 0 ? 1 : 2051;
        for (int i = 0; i < visible; ++i) {
            int row = length - 1 - i;
            if (trial == 2) row = i * length / visible;
            if (trial == 3 && i < 2048) {
                const int group = (i / 4) * ((length - 3) / 4) / 512;
                row = 4 * group + i % 4;
            }
            m[row] = ggml_fp32_to_fp16(trial == 2 ? -(i % 13) * 0.25f : 0.0f);
        }
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
        for (int i = 0; i < 3; ++i) GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        constexpr int reps = 64;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::fprintf(stderr, "%s length=%d trial=%d us=%.2f\n", ggml_type_name(type), length, trial,
                     std::chrono::duration<double, std::micro>(elapsed).count() / reps);
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }));
        GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), stdout) == result.size());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) == 1);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    GGML_ASSERT(backend);
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int length : {4096, 8193, 200000}) check(backend, type, length);
    }
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
