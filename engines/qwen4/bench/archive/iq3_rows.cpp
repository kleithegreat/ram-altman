// Compare raw routed projection outputs from two CUDA plugins (docs/archive/decode.md).
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <ggml-backend.h>
#include <ggml-alloc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

static void projection(ggml_backend_t backend, int k, int channels, bool skip) {
    constexpr int experts = 19;
    const int rows = k == 512 ? 2048 : 512;
    auto * ctx = ggml_init({ggml_graph_overhead() + 4096, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, k, rows, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, channels, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    auto * out = ggml_mul_mat_id(ctx, w, x, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer && ggml_backend_supports_op(backend, out));

    std::mt19937 gen(42);
    std::vector<block_iq3_s> weights(ggml_nbytes(w)/sizeof(block_iq3_s));
    for (auto & block : weights) {
        for (auto & b : block.qs) b = gen();
        for (auto & b : block.qh) b = gen();
        for (auto & b : block.signs) b = gen();
        for (auto & b : block.scales) b = gen();
        block.d = ggml_fp32_to_fp16((gen()%1024) / 65536.0f);
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    std::vector<float> values(k*channels), result(rows*8);
    std::array<int32_t, 8> selected;
    for (int i = 0; i < 32; ++i) {
        for (auto & v : values) v = i == 0 ? 0 : (int(gen()%65536)-32768)/4096.0f;
        for (int j = 0; j < 8; ++j) selected[j] = (i + 7*j) % experts;
        if (skip) selected[i%8] = -1;
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        for (int j = 0; j < 8; ++j) {
            const auto first = result.begin() + j*rows;
            GGML_ASSERT(std::all_of(first, first+rows, [](float v) { return std::isfinite(v); }));
            GGML_ASSERT(std::all_of(first, first+rows, [](float v) { return v == 0; }) == (i == 0 || selected[j] < 0));
        }
        GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), stdout) == result.size());
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2 && !(argc == 3 && std::string_view(argv[2]) == "--skip")) {
        std::fprintf(stderr, "usage: iq3-rows ggml-cuda.so [--skip] > rows.bin\n");
        return 1;
    }
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) == 1);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    GGML_ASSERT(backend);
    for (int k : {512, 2048})
        for (int channels : {1, 8}) projection(backend, k, channels, argc == 3);
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
