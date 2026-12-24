// Compare both HC paths and fallback boundaries across CUDA plugins (docs/archive/decode.md).
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void exercise(ggml_backend_t backend, int offset, bool expose) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 16384, nullptr, true});
    auto * raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 260);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 8192);
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    auto * residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
    auto * scaled = ggml_scale(ctx, raw, 0.25f);
    auto * lo = ggml_silu(ctx, ggml_view_1d(ctx, scaled, 256, offset*sizeof(float)));
    auto * up = ggml_mul_mat(ctx, w, lo);
    auto * gate = ggml_sigmoid(ctx, ggml_view_1d(ctx, scaled, 4, 256*sizeof(float)));
    auto * post = ggml_dsv4_hc_post(ctx, x, residual, ggml_scale(ctx, gate, 2.0f), nullptr);
    std::vector<ggml_tensor *> outputs{scaled, up, post};
    if (expose) outputs.insert(outputs.end(), {lo, gate});
    for (auto * out : outputs) ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, up);
    ggml_build_forward_expand(graph, post);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer && ggml_backend_supports_op(backend, up) && ggml_backend_supports_op(backend, post));
    std::mt19937 rng(42);
    std::vector<block_q8_0> weights(ggml_nbytes(w)/sizeof(block_q8_0));
    for (auto & b : weights) {
        b.d = ggml_fp32_to_fp16((rng()%1024) / 65536.0f);
        for (auto & q : b.qs) q = int(rng()%255) - 127;
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    std::vector<float> data(8192);
    for (int i = 0; i < 64; ++i) {
        for (auto * t : {raw, x, residual}) {
            for (auto & v : data) v = (int(rng()%65536)-32768) / 4096.0f;
            if (t == raw) {
                if (i == 0) std::fill_n(data.begin(), 260, 0.0f);
                if (i == 1) std::fill_n(data.begin(), 32, -0.0f);
                if (i == 2) for (auto & v : data) v *= 64;
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (auto * out : outputs) {
            const size_t n = ggml_nelements(out);
            ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
            GGML_ASSERT(std::all_of(data.begin(), data.begin()+n, [](float v) { return std::isfinite(v); }));
            GGML_ASSERT(std::fwrite(data.data(), sizeof(float), n, stdout) == n);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) == 1);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    GGML_ASSERT(backend);
    exercise(backend, 0, false);
    exercise(backend, 4, false);
    exercise(backend, 0, true);
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
