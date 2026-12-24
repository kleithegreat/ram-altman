// Write exact FP32/I32 graph outputs for Wave 2 fusion parity across plugins.
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void weights(ggml_tensor * w, std::mt19937 & rng) {
    if (w->view_src) w = w->view_src;
    if (w->type == GGML_TYPE_F32) {
        std::vector<float> data(ggml_nelements(w));
        for (auto & v : data) v = (int(rng() % 65536) - 32768) / 32768.0f;
        ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
        return;
    }
    if (w->type == GGML_TYPE_BF16) {
        std::vector<uint16_t> data(ggml_nelements(w));
        for (auto & v : data) {
            float f = (int(rng() % 65536) - 32768) / 32768.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            v = uint16_t(bits >> 16);
        }
        ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
        return;
    }
    std::vector<uint8_t> data(ggml_nbytes(w));
    for (size_t i = 0; i < data.size(); i += 4) {
        const uint32_t bits = rng();
        std::memcpy(data.data() + i, &bits, std::min<size_t>(4, data.size() - i));
    }
    const size_t stride = ggml_type_size(w->type);
    for (size_t i = 0; i < data.size(); i += stride) {
        const uint16_t s0 = ggml_fp32_to_fp16((rng() % 1024) / 1048576.0f);
        const uint16_t s1 = ggml_fp32_to_fp16((rng() % 1024) / 1048576.0f);
        if (w->type == GGML_TYPE_IQ1_M) {
            for (int j = 0; j < 4; ++j) {
                auto & b = data[i + stride - 7 + 2 * j];
                b = (b & 15) | (((s0 >> (4 * j)) & 15) << 4);
            }
        } else if (w->type == GGML_TYPE_Q6_K) {
            std::memcpy(data.data() + i + stride - 2, &s0, 2);
        } else if (w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q4_K) {
            std::memcpy(data.data() + i, &s0, 2);
            std::memcpy(data.data() + i + 2, &s1, 2);
        } else {
            std::memcpy(data.data() + i, &s0, 2);
        }
    }
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
}

static void input(ggml_tensor * t, std::mt19937 & rng, int trial, float scale = 1.0f) {
    std::vector<float> data(ggml_nelements(t));
    for (auto & v : data) {
        v = (int(rng() % 65536) - 32768) / 8192.0f * scale;
        if (trial == 0) v = 0.0f;
        if (trial == 1) v = -0.0f;
        if (trial == 2) v *= 16.0f;
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static void run(ggml_backend_t backend, ggml_cgraph * graph, const std::vector<ggml_tensor *> & outputs) {
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    for (auto * t : outputs) {
        if (t->type == GGML_TYPE_I32) {
            std::vector<int32_t> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            GGML_ASSERT(std::fwrite(data.data(), sizeof(int32_t), data.size(), stdout) == data.size());
        } else {
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            GGML_ASSERT(std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }));
            GGML_ASSERT(std::fwrite(data.data(), sizeof(float), data.size(), stdout) == data.size());
        }
    }
}

enum class HC2 { pre_q8_cache, pre_no_cache, visible_gate, offset };

static void test_hc2(ggml_backend_t backend, HC2 mode) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 65536, nullptr, true});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
    auto * gamma = ggml_dup_tensor(ctx, x);
    auto * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 8192, 260);
    auto * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 8192);
    auto * w_bf16 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 64);
    auto * w_q5 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, 2048, 512);
    auto * w_q6 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 256);

    auto * norm = ggml_rms_norm(ctx, x, 1e-6f);
    auto * flat = ggml_reshape_2d(ctx, ggml_mul(ctx, norm, gamma), 8192, 1);
    auto * down = ggml_mul_mat(ctx, wd, flat);
    auto * scaled = ggml_scale(ctx, down, 0.25f);
    auto * lo = ggml_silu(ctx, ggml_view_2d(ctx, scaled, 256, 1, scaled->nb[1], mode == HC2::offset ? 16 : 0));
    auto * up = ggml_mul_mat(ctx, wu, lo);
    auto * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, flat, 2048, 4, 1),
                                          ggml_reshape_3d(ctx, up, 2048, 4, 1), 0.25f);
    auto * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> outputs{flat, scaled, mixed};
    ggml_build_forward_expand(graph, mixed);
    if (mode == HC2::pre_q8_cache) {
        auto * bf = ggml_mul_mat(ctx, w_bf16, mixed);
        auto * q5 = ggml_mul_mat(ctx, w_q5, mixed);
        auto * q5_v = ggml_view_2d(ctx, q5, 256, 1, q5->nb[1], 0);
        auto * q6 = ggml_mul_mat(ctx, w_q6, mixed);
        auto * q6_r = ggml_reshape_2d(ctx, q6, 128, 2);
        // QSA normalizes an independent indexer tensor between HC and the query projection.
        ggml_build_forward_expand(graph, ggml_rms_norm(ctx, bf, 1e-6f));
        ggml_build_forward_expand(graph, q5_v);
        ggml_build_forward_expand(graph, q6_r);
        outputs.insert(outputs.end(), {bf, q5, q6});
    } else if (mode == HC2::visible_gate) {
        outputs.push_back(up);
    }
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(101);
    for (auto * w : {wd, wu, w_bf16, w_q5, w_q6}) weights(w, rng);
    for (int trial = 0; trial < 5; ++trial) {
        input(x, rng, trial);
        input(gamma, rng, 3);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_shared_alias(ggml_backend_t backend, bool standalone) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 65536, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2048, 512, 3);
    auto * u = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2048, 512, 3);
    auto * d = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 512, 2048, 3);
    auto * sg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2048, 512);
    auto * su = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2048, 512);
    auto * sd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 512, 2048);
    auto * scalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    auto * x0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    auto * route = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 8);
    auto * resid_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    std::vector<ggml_tensor *> wts{g, u, d, sg, su, sd, scalar};
    for (auto * t : {g, u, d, sg, su, sd, scalar, x0, ids, route, resid_in}) ggml_set_input(t);

    // Build through gallocr so dead x / moe_out buffers can be aliased onto ffn_out.
    auto * x = ggml_scale(ctx, x0, 1.0f);
    ggml_tensor * moe_out = nullptr;
    if (!standalone) {
        auto * rx = ggml_reshape_3d(ctx, x, 2048, 1, 1);
        auto * act = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, g, rx, ids), ggml_mul_mat_id(ctx, u, rx, ids));
        auto * down = ggml_mul_mat_id(ctx, d, act, ids);
        auto * weighted = ggml_mul(ctx, down, route);
        std::array<ggml_tensor *, 8> rows;
        for (int j = 0; j < 8; ++j) {
            rows[j] = ggml_view_2d(ctx, weighted, 2048, 1, weighted->nb[2], j * weighted->nb[1]);
            ggml_build_forward_expand(graph, rows[j]);
        }
        moe_out = rows[0];
        for (int j = 1; j < 8; ++j) moe_out = ggml_add(ctx, moe_out, rows[j]);
        ggml_build_forward_expand(graph, moe_out);
    } else {
        moe_out = ggml_scale(ctx, resid_in, 1.0f);
        ggml_build_forward_expand(graph, moe_out);
    }
    // Exercise swapped up/gate node emission in standalone mode.
    auto * s_up = ggml_mul_mat(ctx, su, x);
    auto * s_gate = ggml_mul_mat(ctx, sg, x);
    if (standalone) {
        ggml_build_forward_expand(graph, s_up);
        ggml_build_forward_expand(graph, s_gate);
    }
    auto * shared = ggml_swiglu_split(ctx, s_gate, s_up);
    auto * sh_down = ggml_mul_mat(ctx, sd, shared);
    auto * factor = ggml_sigmoid(ctx, ggml_mul_mat(ctx, scalar, x));
    auto * ffn_out = ggml_add(ctx, moe_out, ggml_mul(ctx, sh_down, factor));
    ggml_build_forward_expand(graph, ffn_out);
    ggml_set_output(ffn_out);

    auto * wbuf = ggml_backend_alloc_buffer(backend, 16 * 1024 * 1024);
    auto talloc = ggml_tallocr_new(wbuf);
    for (auto * t : {g, u, d, sg, su, sd, scalar, x0, ids, route, resid_in}) ggml_tallocr_alloc(&talloc, t);
    auto gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(gallocr, graph));

    std::mt19937 rng(102);
    for (auto * w : wts) weights(w, rng);
    for (int trial = 0; trial < 6; ++trial) {
        input(x0, rng, trial);
        input(route, rng, 3);
        input(resid_in, rng, 3);
        std::array<int32_t, 8> slots{2, 1, 0, 2, 0, 1, 2, 0};
        if (trial == 4) slots.fill(-1);
        if (trial == 5) slots[1] = slots[6] = -1;
        ggml_backend_tensor_set(ids, slots.data(), 0, sizeof(slots));
        run(backend, graph, {ffn_out});
    }
    ggml_gallocr_free(gallocr);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
}

enum class RouterMode { norm_clamp_scale, norm_bias, no_norm, visible_logits };

static void test_router_topk(ggml_backend_t backend, RouterMode mode) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 65536, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 256);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    auto * logits = ggml_mul_mat(ctx, w, x);
    auto * probs = ggml_soft_max(ctx, logits);
    auto * probs_3d = ggml_reshape_3d(ctx, probs, 1, 256, 1);
    auto * sorted = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
    auto * ids = ggml_view_2d(ctx, sorted, 8, 1, sorted->nb[1], 0);
    auto * top_w = ggml_get_rows(ctx, probs_3d, ids);
    ggml_tensor * weights_out = top_w;
    if (mode == RouterMode::norm_clamp_scale || mode == RouterMode::norm_bias) {
        auto * w2d = ggml_reshape_2d(ctx, top_w, 8, 1);
        auto * sum = ggml_sum_rows(ctx, w2d);
        auto * denom = mode == RouterMode::norm_bias ? ggml_scale_bias(ctx, sum, 1.0f, 1e-6f)
                                                     : ggml_clamp(ctx, sum, 1e-20f, INFINITY);
        auto * normed = ggml_div(ctx, w2d, denom);
        weights_out = ggml_reshape_3d(ctx, normed, 1, 8, 1);
    }
    if (mode == RouterMode::norm_clamp_scale) {
        weights_out = ggml_scale(ctx, weights_out, 2.5f);
    }
    auto * graph = ggml_new_graph(ctx);
    // Give top-k a following node for scale lookahead without exposing the entire argsort buffer.
    auto * saved_weights = ggml_dup(ctx, weights_out);
    auto * saved_ids = ggml_dup(ctx, ids);
    ggml_build_forward_expand(graph, saved_weights);
    ggml_build_forward_expand(graph, saved_ids);
    std::vector<ggml_tensor *> outputs{saved_ids, saved_weights};
    if (mode == RouterMode::visible_logits) outputs.push_back(logits);
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(103);
    // Duplicate several rows to force exact tie-breaking.
    std::vector<float> wdata(2048 * 256);
    for (auto & v : wdata) v = (int(rng() % 65536) - 32768) / 32768.0f;
    for (int r : {5, 17, 63, 128, 255}) std::memcpy(&wdata[r * 2048], &wdata[3 * 2048], 2048 * sizeof(float));
    ggml_backend_tensor_set(w, wdata.data(), 0, ggml_nbytes(w));
    for (int trial = 0; trial < 6; ++trial) {
        input(x, rng, trial);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_conv_concat(ggml_backend_t backend, int k1, bool inplace) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    const int ch = 8192;
    auto * bank = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k1 * ch, 2);
    auto * state_src = ggml_view_2d(ctx, bank, k1 * ch, 1, bank->nb[1], 0);
    auto * conv_states = ggml_reshape_3d(ctx, state_src, k1, ch, 1);
    auto * qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 1);
    auto * qkv = ggml_view_3d(ctx, qkvz, ch, 1, 1, qkvz->nb[1], qkvz->nb[1], 0);
    auto * qkv_t = ggml_transpose(ctx, qkv);
    auto * conv_in = ggml_concat(ctx, conv_states, qkv_t, 0);
    auto * last = ggml_view_3d(ctx, conv_in, k1, ch, 1, conv_in->nb[1], conv_in->nb[2], sizeof(float));
    auto * cell = ggml_view_2d(ctx, bank, k1 * ch, 1, bank->nb[1], inplace ? 0 : bank->nb[1]);
    auto * cpy = ggml_cpy(ctx, last, cell);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, cpy);
    std::vector<ggml_tensor *> outputs{conv_in, bank};
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(104);
    for (int trial = 0; trial < 4; ++trial) {
        input(bank, rng, trial);
        input(qkvz, rng, trial);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_ssm_conv_silu_qk(ggml_backend_t backend, bool visible_raw, bool reuse_x = false) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 8192, 1);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8192);
    auto * raw = ggml_ssm_conv(ctx, x, w);
    auto * silu = ggml_silu(ctx, raw);
    const size_t nb1 = ggml_row_size(GGML_TYPE_F32, 8192);
    auto * qv = ggml_view_4d(ctx, silu, 128, 16, 1, 1, 128 * 4, nb1, nb1, 0);
    auto * kv = ggml_view_4d(ctx, silu, 128, 16, 1, 1, 128 * 4, nb1, nb1, 2048 * 4);
    const float sc = 1.0f / std::sqrt(128.0f);
    auto * q = ggml_scale(ctx, ggml_rms_norm(ctx, qv, 1e-6f), sc);
    auto * k = ggml_scale(ctx, ggml_rms_norm(ctx, kv, 1e-6f), sc);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, q);
    ggml_build_forward_expand(graph, k);
    std::vector<ggml_tensor *> outputs{silu, q, k};
    if (visible_raw) outputs.push_back(raw);
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    if (reuse_x) k->data = x->data;
    std::mt19937 rng(105);
    weights(w, rng);
    for (int trial = 0; trial < 5; ++trial) {
        input(x, rng, trial);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_ba_gate_prep(ggml_backend_t backend, int mode) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, mode == 2 ? GGML_TYPE_F32 : GGML_TYPE_BF16, 2048, 64);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    auto * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    auto * ssm_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    auto * ba = ggml_mul_mat(ctx, w, x);
    auto * beta_v = ggml_view_4d(ctx, ba, 1, 32, 1, 1, 4, ba->nb[1], ba->nb[1], 0);
    auto * alpha_v = ggml_view_3d(ctx, ba, 32, 1, 1, ba->nb[1], ba->nb[1], 32 * 4);
    auto * beta = ggml_sigmoid(ctx, beta_v);
    auto * gate = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha_v, dt)), ssm_a), 1, 32, 1, 1);
    auto * graph = ggml_new_graph(ctx);
    if (mode == 1) {
        ggml_build_forward_expand(graph, beta);
        ggml_build_forward_expand(graph, gate);
    } else {
        ggml_build_forward_expand(graph, gate);
        ggml_build_forward_expand(graph, beta);
    }
    // Marking the gate view itself as output would also pin the intermediate multiply.
    auto * saved_gate = ggml_dup(ctx, gate);
    ggml_build_forward_expand(graph, saved_gate);
    std::vector<ggml_tensor *> outputs{saved_gate, beta};
    for (auto * t : outputs) ggml_set_output(t);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(106);
    weights(w, rng);
    for (int trial = 0; trial < 5; ++trial) {
        input(x, rng, trial, trial == 4 ? 10.0f : 1.0f);
        input(dt, rng, trial, trial == 4 ? 15.0f : 1.0f);
        input(ssm_a, rng, 3);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_norm_gated_q8(ggml_backend_t backend, ggml_type wtype, bool visible_norm = false) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 32, 1, 1);
    auto * nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    auto * qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 1);
    auto * z = ggml_view_2d(ctx, qkvz, 4096, 1, qkvz->nb[1], 8192 * 4);
    auto * z_2d = ggml_view_4d(ctx, z, 128, 32, 1, 1, 128 * 4, z->nb[1], z->nb[1], 0);
    auto * ssm_out = ggml_new_tensor_2d(ctx, wtype, 4096, 2048);
    auto * normed = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), nw);
    auto * gated = ggml_mul(ctx, normed, ggml_sigmoid(ctx, z_2d));
    auto * flat = ggml_reshape_2d(ctx, gated, 4096, 1);
    auto * out = ggml_mul_mat(ctx, ssm_out, flat);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_set_output(out);
    std::vector<ggml_tensor *> outputs{out};
    if (visible_norm) {
        ggml_set_output(normed);
        outputs.push_back(normed);
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(107);
    weights(ssm_out, rng);
    for (int trial = 0; trial < 5; ++trial) {
        input(x, rng, trial);
        input(nw, rng, 3);
        input(qkvz, rng, trial);
        run(backend, graph, outputs);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_attn_gated_q8(ggml_backend_t backend, ggml_type wtype, bool strided) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
    auto * qfull = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 1);
    auto * wo = ggml_new_tensor_2d(ctx, wtype, 4096, 2048);
    ggml_tensor * gate = nullptr;
    if (strided) {
        auto * gv = ggml_view_3d(ctx, qfull, 256, 16, 1, 256 * 2 * 4, 256 * 2 * 16 * 4, 256 * 4);
        gate = ggml_cont_2d(ctx, gv, 4096, 1);
    } else {
        gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
    }
    auto * gated = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
    auto * out = ggml_mul_mat(ctx, wo, gated);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_set_output(out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(108);
    weights(wo, rng);
    for (int trial = 0; trial < 5; ++trial) {
        input(cur, rng, trial);
        input(strided ? qfull : gate, rng, trial);
        run(backend, graph, {out});
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_kpool_mean_norm(ggml_backend_t backend, int n_new) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * gathered = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4 * n_new);
    auto * rows = ggml_reshape_3d(ctx, gathered, 128, 4, n_new);
    auto * gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    ggml_tensor * acc = nullptr;
    for (int k = 0; k < 4; ++k) {
        auto * s = ggml_view_2d(ctx, rows, 128, n_new, rows->nb[2], k * rows->nb[1]);
        acc = acc ? ggml_add(ctx, acc, s) : ggml_cont(ctx, s);
    }
    auto * out = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_scale(ctx, acc, 0.25f), 1e-6f), gamma);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_set_output(out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(109);
    for (int trial = 0; trial < 5; ++trial) {
        input(gathered, rng, trial);
        input(gamma, rng, 3);
        run(backend, graph, {out});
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

    for (auto m : {HC2::pre_q8_cache, HC2::pre_no_cache, HC2::visible_gate, HC2::offset}) test_hc2(backend, m);
    test_shared_alias(backend, false);
    test_shared_alias(backend, true);
    for (auto m : {RouterMode::norm_clamp_scale, RouterMode::norm_bias, RouterMode::no_norm, RouterMode::visible_logits})
        test_router_topk(backend, m);
    test_conv_concat(backend, 3, true);
    test_conv_concat(backend, 3, false);
    test_conv_concat(backend, 9, true);
    test_ssm_conv_silu_qk(backend, false);
    test_ssm_conv_silu_qk(backend, false, true);
    test_ssm_conv_silu_qk(backend, true);
    for (int m : {0, 1, 2}) test_ba_gate_prep(backend, m);
    for (auto t : {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) test_norm_gated_q8(backend, t);
    test_norm_gated_q8(backend, GGML_TYPE_Q5_K, true);
    test_attn_gated_q8(backend, GGML_TYPE_Q5_K, true);
    test_attn_gated_q8(backend, GGML_TYPE_IQ4_XS, false);
    test_kpool_mean_norm(backend, 1);
    test_kpool_mean_norm(backend, 3);

    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
