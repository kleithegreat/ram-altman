// Compare routed SwiGLU and down results across CUDA plugins (docs/archive/decode.md).
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void weights(ggml_tensor * w, std::mt19937 & rng) {
    const auto stride = ggml_type_size(w->type);
    std::vector<uint8_t> data(ggml_nbytes(w));
    for (auto & b : data) b = rng();
    for (size_t i = 0; i < data.size(); i += stride) {
        const uint16_t scale = ggml_fp32_to_fp16((rng()%1024)/1048576.0f);
        if (w->type == GGML_TYPE_IQ1_M) {
            for (int j = 0; j < 4; ++j) {
                auto & b = data[i + stride - 7 + 2*j];
                b = (b & 15) | (((scale >> (4*j)) & 15) << 4);
            }
        } else {
            std::memcpy(data.data()+i, &scale, sizeof(scale));
        }
    }
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
}

static void dump(const ggml_tensor * t, bool zero) {
    std::vector<float> out(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    GGML_ASSERT(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }));
    GGML_ASSERT(std::all_of(out.begin(), out.end(), [](float v) { return v == 0; }) == zero);
    GGML_ASSERT(std::fwrite(out.data(), sizeof(float), out.size(), stdout) == out.size());
}

enum class Mode { view, adjacent, visible, different_ids, padded };

static void check(ggml_backend_t backend, ggml_type type, Mode mode) {
    constexpr int experts = 11;
    auto * ctx = ggml_init({ggml_graph_overhead() + 16384, nullptr, true});
    const auto weight = [&] {
        auto * w = ggml_new_tensor_3d(ctx, type, 2048, mode == Mode::padded ? 513 : 512, experts+1);
        if (mode == Mode::adjacent) return w;
        return ggml_view_3d(ctx, w, 2048, 512, experts, w->nb[1], w->nb[2], w->nb[2]);
    };
    auto * g = weight();
    auto * u = weight();
    auto * d = ggml_new_tensor_3d(ctx, type, 512, 2048, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    auto * other = mode == Mode::different_ids ? ggml_dup_tensor(ctx, ids) : ids;
    auto * gate = ggml_mul_mat_id(ctx, g, x, ids);
    auto * up = ggml_mul_mat_id(ctx, u, x, other);
    if (mode == Mode::visible) ggml_set_output(gate);
    auto * act = ggml_swiglu_split(ctx, gate, up);
    auto * down = ggml_mul_mat_id(ctx, d, act, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, down);
    if (mode != Mode::adjacent) {
        GGML_ASSERT(ggml_graph_node(graph, 1) == gate && ggml_graph_node(graph, 2) == u &&
                    ggml_graph_node(graph, 3) == up && ggml_graph_node(graph, 4) == act);
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::mt19937 rng(42);
    for (auto * w : {g, u, d}) weights(w->view_src ? w->view_src : w, rng);
    std::array<float, 2048> values;
    std::array<int32_t, 8> slots;
    for (int trial = 0; trial < 16; ++trial) {
        for (auto & v : values) v = trial ? (int(rng()%65536)-32768)/8192.0f : 0;
        for (int j = 0; j < 8; ++j) slots[j] = (trial + 7*j) % experts;
        if (trial % 2) slots[trial%8] = slots[0];
        ggml_backend_tensor_set(x, values.data(), 0, sizeof(values));
        ggml_backend_tensor_set(ids, slots.data(), 0, sizeof(slots));
        if (other != ids) {
            std::reverse(slots.begin(), slots.end());
            ggml_backend_tensor_set(other, slots.data(), 0, sizeof(slots));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        if (mode == Mode::visible) dump(gate, !trial);
        dump(act, !trial);
        dump(down, !trial);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) == 1);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    GGML_ASSERT(backend);
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S,
                      GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M}) {
        for (auto mode : {Mode::view, Mode::adjacent, Mode::visible, Mode::different_ids, Mode::padded})
            check(backend, type, mode);
    }
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
