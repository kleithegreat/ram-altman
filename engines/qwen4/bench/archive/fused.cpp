// Write exact FP32 graph outputs for comparison across plugins (docs/archive/decode.md).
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
    if (w->view_src) w = w->view_src;
    std::vector<uint8_t> data(ggml_nbytes(w));
    for (size_t i = 0; i < data.size(); i += 4) {
        const uint32_t bits = rng();
        std::memcpy(data.data()+i, &bits, 4);
    }
    const size_t stride = ggml_type_size(w->type);
    for (size_t i = 0; i < data.size(); i += stride) {
        const uint16_t scale = ggml_fp32_to_fp16((rng()%1024)/1048576.0f);
        if (w->type == GGML_TYPE_IQ1_M) {
            for (int j = 0; j < 4; ++j) {
                auto & b = data[i + stride - 7 + 2*j];
                b = (b & 15) | (((scale >> (4*j)) & 15) << 4);
            }
        } else {
            std::memcpy(data.data()+i, &scale, 2);
        }
    }
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
}

static void input(ggml_tensor * t, std::mt19937 & rng, int trial, float scale = 1.0f) {
    std::vector<float> data(ggml_nelements(t));
    for (auto & v : data) {
        v = (int(rng()%65536)-32768)/8192.0f * scale;
        if (trial == 0) v = 0.0f;
        if (trial == 1) v = -0.0f;
        if (trial == 2) v *= 16;
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static void run(ggml_backend_t backend, ggml_cgraph * graph, const std::vector<ggml_tensor *> & outputs) {
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    for (auto * t : outputs) {
        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        GGML_ASSERT(std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }));
        GGML_ASSERT(std::fwrite(data.data(), sizeof(float), data.size(), stdout) == data.size());
    }
}

enum class HC { mixed, flat, offset, visible };

static void hc(ggml_backend_t backend, HC mode) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
    auto * gamma = ggml_dup_tensor(ctx, x);
    auto * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 8192, 260);
    auto * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 8192);
    auto * norm = ggml_rms_norm(ctx, x, 1e-6f);
    auto * flat = ggml_reshape_2d(ctx, ggml_mul(ctx, norm, gamma), 8192, 1);
    auto * down = ggml_mul_mat(ctx, wd, flat);
    auto * scaled = ggml_scale(ctx, down, 0.25f);
    auto * lo = ggml_silu(ctx, ggml_view_2d(ctx, scaled, 256, 1, scaled->nb[1], mode == HC::offset ? 16 : 0));
    auto * up = ggml_mul_mat(ctx, wu, lo);
    std::vector<ggml_tensor *> outputs{flat, scaled, up};
    auto * graph = ggml_new_graph(ctx);
    if (mode == HC::flat) {
        ggml_build_forward_expand(graph, up);
    } else {
        auto * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, flat, 2048, 4, 1),
                                              ggml_reshape_3d(ctx, up, 2048, 4, 1), 0.25f);
        ggml_build_forward_expand(graph, mixed);
        outputs.push_back(mixed);
    }
    if (mode == HC::visible) outputs.insert(outputs.end(), {norm, down, lo});
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(42);
    weights(wd, rng);
    weights(wu, rng);
    for (int trial = 0; trial < 8; ++trial) {
        input(x, rng, trial);
        input(gamma, rng, 3);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

enum class FFN { cached, fixed, down, visible, padded, different, separate };

static void ffn(ggml_backend_t backend, ggml_type type, ggml_type down_type, FFN mode) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 65536, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    const auto weight = [&](ggml_type fmt, int k, int rows) {
        if (mode == FFN::fixed) return ggml_new_tensor_3d(ctx, fmt, k, rows, 3);
        auto * bank = ggml_new_tensor_3d(ctx, fmt, k, rows+(mode == FFN::padded), 4);
        return ggml_view_3d(ctx, bank, k, rows, 3, bank->nb[1], bank->nb[2], bank->nb[2]);
    };
    auto * g = weight(type, 2048, 512);
    auto * u = weight(type, 2048, 512);
    auto * d = weight(down_type, 512, 2048);
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    auto * rx = ggml_reshape_3d(ctx, x, 2048, 1, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    auto * other = mode == FFN::different ? ggml_dup_tensor(ctx, ids) : ids;
    auto * route = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 8);
    auto * gate = ggml_mul_mat_id(ctx, g, rx, ids);
    auto * act = ggml_swiglu_split(ctx, gate, ggml_mul_mat_id(ctx, u, rx, ids));
    auto * down = ggml_mul_mat_id(ctx, d, act, other);
    std::vector<ggml_tensor *> outputs;
    if (mode == FFN::down) ggml_build_forward_expand(graph, act);
    ggml_build_forward_expand(graph, down);
    std::vector<ggml_tensor *> quant{g, u, d};
    ggml_tensor * sx = mode == FFN::separate ? ggml_dup_tensor(ctx, x) : x;
    ggml_tensor * scalar = nullptr;
    if (mode == FFN::down) {
        outputs.push_back(down);
    } else {
        auto * weighted = ggml_mul(ctx, down, route);
        std::array<ggml_tensor *, 8> rows;
        for (int j = 0; j < 8; ++j) {
            rows[j] = ggml_view_2d(ctx, weighted, 2048, 1, weighted->nb[2], j*weighted->nb[1]);
            ggml_build_forward_expand(graph, rows[j]);
        }
        auto * sum = rows[0];
        for (int j = 1; j < 8; ++j) sum = ggml_add(ctx, sum, rows[j]);
        ggml_build_forward_expand(graph, sum);
        auto * sg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2048, 512);
        auto * su = ggml_dup_tensor(ctx, sg);
        auto * sd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 512, 2048);
        quant.insert(quant.end(), {sg, su, sd});
        scalar = ggml_dup_tensor(ctx, x);
        auto * shared = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, sg, sx), ggml_mul_mat(ctx, su, sx));
        auto * factor = ggml_sigmoid(ctx, ggml_mul_mat(ctx, scalar, sx));
        auto * add = ggml_add(ctx, sum, ggml_mul(ctx, ggml_mul_mat(ctx, sd, shared), factor));
        ggml_build_forward_expand(graph, add);
        outputs.insert(outputs.end(), {sum, add});
        if (mode == FFN::visible) outputs.insert(outputs.end(), {act, down, shared, factor});
    }
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(43);
    for (auto * w : quant) weights(w, rng);
    if (scalar) input(scalar, rng, 3, 0.001f);
    for (int trial = 0; trial < 8; ++trial) {
        input(x, rng, trial);
        if (sx != x) input(sx, rng, 3);
        input(route, rng, 3);
        std::array<int32_t, 8> slots{2, 1, 0, 2, 0, 1, 2, 0};
        // Generic padded MMVQ does not support negative slot IDs.
        if (mode != FFN::padded && trial == 4) slots.fill(-1);
        if (mode != FFN::padded && trial == 5) slots[1] = slots[6] = -1;
        ggml_backend_tensor_set(ids, slots.data(), 0, sizeof(slots));
        if (other != ids) {
            std::reverse(slots.begin(), slots.end());
            ggml_backend_tensor_set(other, slots.data(), 0, sizeof(slots));
        }
        run(backend, graph, outputs);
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
    for (auto mode : {HC::mixed, HC::flat, HC::offset, HC::visible}) hc(backend, mode);
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS,
                      GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M}) ffn(backend, type, type, FFN::cached);
    for (auto mode : {FFN::fixed, FFN::down, FFN::visible, FFN::padded, FFN::different, FFN::separate})
        ffn(backend, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, mode);
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
