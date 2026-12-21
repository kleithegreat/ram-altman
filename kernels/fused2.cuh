// SM86 decode v2 graph matchers and dispatch; see kernels/fused2-kernels.cuh.
#include "fused2-kernels.cuh"

#include <memory>
#include <mutex>
#include <vector>

static bool ram_fused2_trace() {
    static const bool on = std::getenv("RAM_FUSED2_TRACE") != nullptr;
    return on;
}

struct ram_fused2_slot {
    int device = -1;
    cudaStream_t stream = nullptr;
    ram_fused2_dev * dev = nullptr;
    const ggml_cgraph * q8_graph = nullptr;
    const ggml_tensor * q8_src = nullptr;
    const void * q8_data = nullptr;
    int q8_start = 0;
    int q8_end = -1;
};

static ram_fused2_slot * ram_fused2_get(ggml_backend_cuda_context & ctx, bool alloc = true) {
    static std::mutex mu;
    static std::vector<std::unique_ptr<ram_fused2_slot>> slots;
    const int dev_id = ctx.device;
    const cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(mu);
    for (auto & s : slots) {
        if (s->device == dev_id && s->stream == stream) return s.get();
    }
    if (!alloc) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return nullptr;
    ram_fused2_dev * dev = nullptr;
    if (cudaMalloc(&dev, sizeof(ram_fused2_dev)) != cudaSuccess) return nullptr;
    CUDA_CHECK(cudaMemsetAsync(dev, 0, sizeof(ram_fused2_dev), stream));
    auto s = std::make_unique<ram_fused2_slot>();
    s->device = dev_id;
    s->stream = stream;
    s->dev = dev;
    auto * ptr = s.get();
    slots.push_back(std::move(s));
    return ptr;
}

static bool ram_mm_any_q(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, int k) {
    if (mm->op != GGML_OP_MUL_MAT) return false;
    const auto * w = mm->src[0];
    const auto * x = mm->src[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return w && x && ggml_is_quantized(w->type) && w->ne[0] == k && (k % 512 == 0) &&
           w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && ggml_cuda_is_aligned(w, 4) &&
           ram_f32(x, k) && ram_f32(mm, (int) w->ne[1]) &&
           ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE &&
           !ggml_get_src_scale(mm, 0) && !ggml_get_src_scale(mm, 1) &&
           w->buffer && ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
           !ggml_cuda_should_use_mmq_few(w, x, nullptr, mm, cc) &&
           ggml_cuda_should_fuse_mul_mat_vec_q(mm);
}

static bool ram_same_f32_vec(const ggml_tensor * t, const ggml_tensor * base, int n) {
    return t == base || (t && base && ggml_cuda_is_view_or_noop(t) && t->data == base->data && ram_f32(t, n));
}

static int ram_try_norm2(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, const char *& tag) {
    auto ** n = graph->nodes + i;
    if (i + 7 >= graph->n_nodes || !ram_f32(n[0], 2048, 4) || n[1]->op != GGML_OP_MUL ||
            n[1]->src[0] != n[0] || n[2]->op != GGML_OP_RESHAPE || n[2]->src[0] != n[1]) return 0;
    const int d = n[3]->op == GGML_OP_RESHAPE ? 4 : 3;
    if (i + d + 4 >= graph->n_nodes || n[d]->op != GGML_OP_MUL_MAT || n[d]->src[1] != n[2] ||
            !ram_device_span(ctx, n, d + 5)) return 0;
    const auto * x = n[0]->src[0];
    const auto * gamma = n[1]->src[1];
    if (!ram_f32(x, 2048, 4) || !ram_f32(gamma, 2048, 4) || !ram_f32(n[1], 2048, 4) ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(gamma, 16) || !ggml_cuda_is_aligned(n[1], 16) ||
            !ram_f32(n[2], 8192) || n[2]->data != n[1]->data ||
            (d == 4 && (n[3]->src[0] != n[2] || !ram_f32(n[3], 2048, 4) || n[3]->data != n[1]->data)) ||
            !ram_mm(n[d], GGML_TYPE_Q8_0, 8192, 260) ||
            !ram_scale(n[d + 1], 260, 0.25f) || n[d + 2]->data != n[d + 1]->data || !ram_f32(n[d + 2], 256) ||
            ggml_get_unary_op(n[d + 3]) != GGML_UNARY_OP_SILU || !ram_f32(n[d + 3], 256) ||
            !ram_mm(n[d + 4], GGML_TYPE_Q8_0, 256, 8192)) return 0;

    const int out[] = {i + 1, i + 2, i + 3};
    const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RESHAPE};
    if (!ggml_can_fuse_subgraph(graph, i, d, ops, out, d - 1) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, d, out, 1)) return 0;

    // Fuse hc_up + dsv4_hc_pre_gated (+ Q8_1 cache when a quantized consumer reads mixed).
    if (d == 4 && i + d + 6 < graph->n_nodes && n[d + 5]->op == GGML_OP_RESHAPE &&
            n[d + 6]->op == GGML_OP_DSV4_HC_PRE && n[d + 5]->src[0] == n[d + 4] &&
            n[d + 5]->data == n[d + 4]->data && ram_f32(n[d + 5], 2048, 4) &&
            n[d + 6]->src[0] == n[3] && n[d + 6]->src[1] == n[d + 5] && ram_f32(n[d + 6], 2048) &&
            ggml_get_op_params_i32(n[d + 6], 1) != 0 && ram_device_span(ctx, n + d + 5, 2)) {
        const int tail_pre[] = {i + d + 1, i + d + 6};
        if (ggml_can_fuse_subgraph(graph, i + d, {GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY,
                                                  GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE},
                                   {tail_pre[0], tail_pre[1]}) &&
                ggml_check_edges(graph, i + d, {{1,0,0}, {2,0,1}, {3,0,2}, {4,1,3}, {5,0,4}, {6,1,5}}) &&
                ggml_cuda_check_fusion_memory_ranges(graph, i + d, 7, tail_pre, 2) &&
                !ggml_cuda_tensors_overlap(n[d + 6], n[1]) && !ggml_cuda_tensors_overlap(n[d + 6], n[d + 1])) {
            auto * mixed = n[d + 6];
            int last_hit = -1;
            const int scan_end = std::min(graph->n_nodes, i + d + 135);
            for (int j = i + d + 7; j < scan_end; ++j) {
                const auto * mj = graph->nodes[j];
                if (mj->op == GGML_OP_DSV4_HC_PRE) break;
                if (!ggml_cuda_is_view_or_noop(mj) && ggml_cuda_tensors_overlap(mj, mixed)) break;
                if (mj->op == GGML_OP_MUL_MAT && ram_same_f32_vec(mj->src[1], mixed, 2048) &&
                        ram_mm_any_q(ctx, mj, 2048) && j + 1 < graph->n_nodes &&
                        (graph->nodes[j + 1]->op == GGML_OP_VIEW || graph->nodes[j + 1]->op == GGML_OP_RESHAPE) &&
                        ram_device_span(ctx, graph->nodes + j, 1)) {
                    last_hit = j;
                }
            }
            ram_fused2_slot * slot = last_hit >= 0 ? ram_fused2_get(ctx, true) : nullptr;
            const bool cache_q8 = slot != nullptr;
            ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 256 + 8);
            ggml_cuda_pool_alloc<int> counts(ctx.pool(), cache_q8 ? 72 : 8);
            ggml_cuda_kernel_launch(ram_norm_pack2, {dim3(4), dim3(512), 0, ctx.stream()},
                (const float4 *) x->data, (const float4 *) gamma->data, ggml_get_op_params_f32(n[0], 0),
                (float4 *) n[1]->data, q.get(), counts.get(), cache_q8 ? 72 : 8);
            ggml_cuda_kernel_launch(ram_hc_down2, {dim3(260), dim3(128), 0, ctx.stream()},
                n[d]->src[0]->data, q.get(), (float *) n[d + 1]->data, counts.get(), q.get() + 256);
            ggml_cuda_kernel_launch(ram_hc_up_pre, {dim3(512), dim3(128), 0, ctx.stream()},
                n[d + 4]->src[0]->data, q.get() + 256, (const float *) n[1]->data,
                ggml_get_op_params_f32(mixed, 0), (float *) mixed->data,
                cache_q8 ? counts.get() + 8 : nullptr, cache_q8 ? slot->dev->q8 : nullptr);
            if (cache_q8) {
                slot->q8_graph = graph;
                slot->q8_src = mixed;
                slot->q8_data = mixed->data;
                slot->q8_start = i + d + 7;
                slot->q8_end = last_hit;
                tag = "hc_up_pre_q8";
            } else {
                tag = "hc_up_pre";
            }
            return d + 6;
        }
    }

    // Fallback when hc_gate is externally visible: still use pipelined ram_hc_down2.
    const int tail[] = {i + d + 1, i + d + 4};
    if (!ggml_can_fuse_subgraph(graph, i + d, {GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW,
                                               GGML_OP_UNARY, GGML_OP_MUL_MAT}, {tail[0], tail[1]}) ||
            !ggml_check_edges(graph, i + d, {{1,0,0}, {2,0,1}, {3,0,2}, {4,1,3}}) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i + d, 5, tail, 2)) return 0;

    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 256 + 8);
    ggml_cuda_pool_alloc<int> counts(ctx.pool(), 8);
    ggml_cuda_kernel_launch(ram_norm_pack2, {dim3(4), dim3(512), 0, ctx.stream()},
        (const float4 *) x->data, (const float4 *) gamma->data, ggml_get_op_params_f32(n[0], 0),
        (float4 *) n[1]->data, q.get(), counts.get(), 8);
    ggml_cuda_kernel_launch(ram_hc_down2, {dim3(260), dim3(128), 0, ctx.stream()},
        n[d]->src[0]->data, q.get(), (float *) n[d + 1]->data, counts.get(), q.get() + 256);
    ggml_cuda_kernel_launch(ram_hc_up, {dim3(2048), dim3(128), 0, ctx.stream()},
        n[d + 4]->src[0]->data, q.get() + 256, (float *) n[d + 4]->data);
    tag = "hc_down2";
    return d + 4;
}

static int ram_try_q8_cache_mm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * slot = ram_fused2_get(ctx, false);
    if (!slot || slot->q8_graph != graph || i < slot->q8_start || i > slot->q8_end) return 0;
    auto ** n = graph->nodes + i;
    if (n[0]->op != GGML_OP_MUL_MAT || i + 1 >= graph->n_nodes ||
            (n[1]->op != GGML_OP_VIEW && n[1]->op != GGML_OP_RESHAPE)) return 0;
    if (!ram_same_f32_vec(n[0]->src[1], slot->q8_src, 2048) || n[0]->src[1]->data != slot->q8_data ||
            !ram_mm_any_q(ctx, n[0], 2048) || !ram_device_span(ctx, n, 1) ||
            ggml_cuda_tensors_overlap(n[0], n[0]->src[0])) return 0;
    ggml_cuda_op_mul_mat_vec_q(ctx, n[0]->src[0], n[0]->src[1], n[0],
        (const char *) n[0]->src[0]->data, nullptr, (const char *) slot->dev->q8, (float *) n[0]->data,
        0, n[0]->src[0]->ne[1], 1, 2048, ctx.stream());
    if (i == slot->q8_end || ggml_cuda_tensors_overlap(n[0], slot->q8_src)) slot->q8_graph = nullptr;
    return 1;
}

// Exact shared-expert matcher allowing safe out-aliases onto dead x/ids/weights or in-place residual.
static bool ram_shared_match2(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i,
                              const ggml_tensor *& gate_mm, const ggml_tensor *& up_mm,
                              const ggml_tensor *& resid, const char *& reason) {
    reason = nullptr;
    const int out = i + 7;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT,
                GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD}, {out})) {
        reason = "subgraph";
        return false;
    }
    auto ** n = graph->nodes + i;
    if (!ram_device_span(ctx, n, 8)) { reason = "device"; return false; }
    gate_mm = n[2]->src[0];
    up_mm = n[2]->src[1];
    if (!((gate_mm == n[0] && up_mm == n[1]) || (gate_mm == n[1] && up_mm == n[0]))) {
        reason = "glu_pair";
        return false;
    }
    const auto * x = gate_mm->src[1];
    const auto * w = n[4]->src[0];
    if (!ram_f32(x, 2048) || !ggml_cuda_is_aligned(x, 8)) { reason = "x_align"; return false; }
    if (!ggml_cuda_should_fuse_mul_mat(up_mm, gate_mm, n[2]) || ggml_get_glu_op(n[2]) != GGML_GLU_OP_SWIGLU ||
            !ram_mm(gate_mm, GGML_TYPE_Q8_0, 2048, 512) || !ram_mm(up_mm, GGML_TYPE_Q8_0, 2048, 512) ||
            !ram_f32(n[2], 512) || n[3]->src[1] != n[2] || !ram_mm(n[3], GGML_TYPE_Q8_0, 512, 2048)) {
        reason = "mm_shape";
        return false;
    }
    if (n[4]->src[1] != x || w->op != GGML_OP_NONE || !ram_f32(w, 2048) || !ggml_cuda_is_aligned(w, 8) ||
            !ram_f32(n[4], 1) || ggml_get_src_scale(n[4], 0) || ggml_get_src_scale(n[4], 1) ||
            !ggml_cuda_should_fuse_mul_mat_vec_f(n[4]) ||
            n[5]->src[0] != n[4] || ggml_get_unary_op(n[5]) != GGML_UNARY_OP_SIGMOID || !ram_f32(n[5], 1)) {
        reason = "scalar_gate";
        return false;
    }
    const bool mul_ok = (n[6]->src[0] == n[3] && n[6]->src[1] == n[5]) ||
                        (n[6]->src[1] == n[3] && n[6]->src[0] == n[5]);
    if (!mul_ok || !ram_f32(n[6], 2048) || !ram_f32(n[7], 2048)) { reason = "mul_edge"; return false; }
    if (n[7]->src[1] == n[6]) resid = n[7]->src[0];
    else if (n[7]->src[0] == n[6]) resid = n[7]->src[1];
    else { reason = "add_edge"; return false; }
    if (!ram_f32(resid, 2048)) { reason = "resid"; return false; }
    if ((n[7]->data != resid->data && ggml_cuda_tensors_overlap(n[7], resid)) ||
            ggml_cuda_tensors_overlap(n[7], n[3]->src[0])) {
        reason = "out_overlap";
        return false;
    }
    return true;
}

static void ram_shared2(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_mm, const ggml_tensor * up_mm,
                        ggml_tensor ** n, block_q8_1 * x, ram_shared_tmp * tmp, const ggml_tensor * resid) {
    ggml_cuda_kernel_launch(ram_shared_gate, {dim3(512), dim3(128), 0, ctx.stream()},
        gate_mm->src[0]->data, up_mm->src[0]->data, x, tmp);
    ggml_cuda_kernel_launch(ram_shared_down, {dim3(512), dim3(128), 0, ctx.stream()},
        n[3]->src[0]->data, tmp, (const float *) resid->data, (float *) n[7]->data);
}

static int ram_try_route2(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, const char *& tag) {
    auto ** n = graph->nodes + i;
    if (i + 3 >= graph->n_nodes || !ram_f32(n[0], 512, 8)) return 0;
    const int u = n[1]->op == GGML_OP_VIEW ? 2 : 1;
    if (i + u + 2 >= graph->n_nodes || n[u]->op != GGML_OP_MUL_MAT_ID || n[u + 1]->op != GGML_OP_GLU ||
            (u == 2 && n[u]->src[0] != n[1])) return 0;
    const int d = u + 2 + (n[u + 2]->op == GGML_OP_VIEW);
    if (i + d >= graph->n_nodes || n[d]->op != GGML_OP_MUL_MAT_ID || (d > u + 2 && n[d]->src[0] != n[d - 1]) ||
            !ram_device_span(ctx, n, d + 1)) return 0;
    const auto * x = n[0]->src[1];
    const auto * ids = n[0]->src[2];
    const auto type = n[0]->src[0]->type;
    const auto down_type = n[d]->src[0]->type;
    const auto slots = n[0]->src[0]->ne[2];
    if (!ram_routed_type(type) || !ram_routed_type(down_type) || slots < 1 || slots > INT32_MAX / 4096 ||
            !ram_f32(x, 2048) || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
            ids->ne[0] != 8 || ggml_nelements(ids) != 8 || n[d]->src[2] != ids || n[d]->src[1] != n[u + 1] ||
            !ggml_cuda_should_fuse_mul_mat(n[u], n[0], n[u + 1]) || ggml_get_glu_op(n[u + 1]) != GGML_GLU_OP_SWIGLU ||
            !ram_f32(n[u + 1], 512, 8) || !ram_mm(n[0], type, 2048, 512, slots) ||
            !ram_mm(n[u], type, 2048, 512, slots) || !ram_mm(n[d], down_type, 512, 2048, slots)) return 0;

    const int nodes[] = {i, i + u, i + u + 1, i + d};
    const ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID};
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 4, ops, nodes + 3, 1)) return 0;

    int last = i + d;
    ggml_cuda_moe_weighted_reduction_match match;
    const float * weights = nullptr;
    const int reduced = last + 16;
    if (reduced < graph->n_nodes && ggml_cuda_match_moe_weighted_reduction(graph, last + 1, match) &&
            match.node_count == 16 && match.experts == n[d] && !match.expert_scale &&
            ram_device_span(ctx, n + d + 1, 16) && ram_f32(match.weights, 1, 8) && ram_f32(match.dst, 2048) &&
            ggml_can_fuse_subgraph(graph, last, {GGML_OP_MUL_MAT_ID, GGML_OP_MUL}, {last + 1})) {
        last = reduced;
        weights = (const float *) match.weights->data;
    }
    const auto * moe_dst = graph->nodes[last];
    if (ggml_cuda_tensors_overlap(moe_dst, ids) ||
            (weights && ggml_cuda_tensors_overlap(moe_dst, match.weights)) ||
            ggml_cuda_tensors_overlap(moe_dst, n[0]->src[0]) ||
            ggml_cuda_tensors_overlap(moe_dst, n[u]->src[0]) ||
            ggml_cuda_tensors_overlap(moe_dst, n[d]->src[0])) return 0;

    ggml_tensor ** shared = nullptr;
    const ggml_tensor * sh_gate = nullptr;
    const ggml_tensor * sh_up = nullptr;
    const ggml_tensor * sh_resid = nullptr;
    if (weights && last + 8 < graph->n_nodes && graph->nodes[last + 1]->op == GGML_OP_MUL_MAT) {
        const char * reason = nullptr;
        if (ram_shared_match2(ctx, graph, last + 1, sh_gate, sh_up, sh_resid, reason)) {
            auto ** s = graph->nodes + last + 1;
            const auto * sx = sh_gate->src[1];
            const bool same_x = x == sx || (x->op == GGML_OP_RESHAPE && x->src[0] == sx && x->data == sx->data);
            if (sh_resid == match.dst && same_x &&
                    !ggml_cuda_tensors_overlap(moe_dst, sh_gate->src[0]) &&
                    !ggml_cuda_tensors_overlap(moe_dst, sh_up->src[0]) &&
                    !ggml_cuda_tensors_overlap(moe_dst, s[3]->src[0]) &&
                    !ggml_cuda_tensors_overlap(moe_dst, s[4]->src[0])) {
                shared = s;
            } else if (ram_fused2_trace()) {
                GGML_LOG_INFO("ram_fused2 shared_attach_miss i=%d same_x=%d resid=%d\n",
                    last + 1, (int) same_x, (int) (sh_resid == match.dst));
            }
        } else if (ram_fused2_trace() && graph->nodes[last + 3]->op == GGML_OP_GLU) {
            GGML_LOG_INFO("ram_fused2 shared_miss i=%d reason=%s\n", last + 1, reason ? reason : "unknown");
        }
    }

    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 64 + 128);
    ggml_cuda_pool_alloc<ram_shared_tmp> tmp(ctx.pool());
    const auto * slots_d = (const int32_t *) ids->data;
    ggml_cuda_kernel_launch(ram_ffn_input, {dim3(shared ? 9 : 8), dim3(256), 0, ctx.stream()},
        (const float *) x->data, q.get(), shared ? (const float *) shared[4]->src[0]->data : nullptr,
        shared ? tmp.alloc(1) : nullptr);
    ggml_cuda_kernel_launch(ram_route_kernel<true>(type), {dim3(16, 8), dim3(512), 0, ctx.stream()},
        n[0]->src[0]->data, n[u]->src[0]->data, q.get(), slots_d, q.get() + 64);
    ggml_cuda_kernel_launch(ram_route_kernel<false>(down_type), {dim3(2048), dim3(128), 0, ctx.stream()},
        n[d]->src[0]->data, q.get() + 64, slots_d, weights, (float *) moe_dst->data);
    if (shared) ram_shared2(ctx, sh_gate, sh_up, shared, q.get(), tmp.get(), sh_resid);
    tag = shared ? "route_shared" : "route";
    return last - i + (shared ? 8 : 0);
}

static int ram_try_router_topk(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 6 >= graph->n_nodes || n[0]->op != GGML_OP_MUL_MAT || n[1]->op != GGML_OP_SOFT_MAX) return 0;
    const auto * w = n[0]->src[0];
    const auto * x = n[0]->src[1];
    if (!w || !x || w->op != GGML_OP_NONE || !ram_f32(w, 2048, 256) || !ggml_cuda_is_aligned(w, 8) ||
            !ram_f32(x, 2048) || !ggml_cuda_is_aligned(x, 8) || !ram_f32(n[0], 256) ||
            ggml_get_src_scale(n[0], 0) || ggml_get_src_scale(n[0], 1) ||
            !ggml_cuda_should_fuse_mul_mat_vec_f(n[0]) || n[1]->src[0] != n[0]) return 0;

    ggml_cuda_topk_moe_args args;
    if (!ggml_cuda_topk_moe_fusion(graph, i + 1, args)) return 0;
    if (!args.softmax || args.delayed_softmax || args.sigmoid || args.sqrt_softplus ||
            args.prob_bias || args.n_groups > 0) return 0;

    std::vector<ggml_op> ops;
    ops.reserve(14);
    ops.insert(ops.end(), {GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,
                           GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS});
    const int ids_idx = i + 4;
    const ggml_tensor * denom = nullptr;
    if (args.norm) {
        ops.insert(ops.end(), {GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                               args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE});
        denom = graph->nodes[i + (int) ops.size() - 3];
    }
    const ggml_tensor * scale = nullptr;
    if (args.scale) {
        ops.push_back(GGML_OP_SCALE);
        scale = graph->nodes[i + (int) ops.size() - 1];
    }
    const int n_ops = (int) ops.size();
    if (i + n_ops > graph->n_nodes) return 0;
    const int weights_idx = i + n_ops - 1;
    const int out_nodes[2] = {ids_idx, weights_idx};
    ggml_tensor * ids = graph->nodes[ids_idx];
    ggml_tensor * weights = graph->nodes[weights_idx];
    if (!ggml_can_fuse_subgraph(graph, i, n_ops, ops.data(), out_nodes, 2) ||
            !ggml_cuda_should_use_topk_moe(n[1], weights, n[0], ids)) return 0;
    if (ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] != 256 * sizeof(int32_t) ||
            weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) || ggml_nelements(weights) != 8) return 0;
    if (scale && ggml_get_op_params_f32(scale, 1) != 0.0f) return 0;
    if (!ram_device_span(ctx, n, n_ops) ||
            ggml_cuda_tensors_overlap(weights, ids) ||
            ggml_cuda_tensors_overlap(weights, w) ||
            ggml_cuda_tensors_overlap(ids, w)) return 0;

    auto * slot = ram_fused2_get(ctx, true);
    if (!slot) return 0;
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (args.norm) {
        if (args.norm_bias) norm_bias = ggml_get_op_params_f32(denom, 1);
        else clamp_val = ggml_get_op_params_f32(denom, 0);
    }
    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    ggml_cuda_kernel_launch(ram_router_topk, {dim3(256), dim3(256), 0, ctx.stream()},
        (const float2 *) w->data, (const float2 *) x->data, slot->dev,
        (float *) weights->data, (int32_t *) ids->data,
        args.norm ? 1 : 0, clamp_val, norm_bias, scale_val);
    return n_ops - 1;
}

static int ram_try_conv_concat_store(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 3 >= graph->n_nodes) return 0;
    // The destination view of the external state bank survives the fusion.
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY},
                                {i, i + 2, i + 3})) return 0;
    if (ggml_get_op_params_i32(n[0], 0) != 0 || n[3]->src[0] != n[1] || n[3]->src[1] != n[2]) return 0;
    const auto * state = n[0]->src[0];
    const auto * x = n[0]->src[1];
    if (!state || !x || state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) ||
            state->ne[2] != 1 || state->ne[3] != 1) return 0;
    const int k1 = (int) state->ne[0];
    const int ch = (int) state->ne[1];
    if (k1 < 1 || k1 > 16 || ch <= 0 || (ch % 256) != 0) return 0;
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 1 || x->ne[1] != ch || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->nb[1] != sizeof(float) || !ram_f32(n[0], k1 + 1, ch)) return 0;
    if (k1 == 3 && !ggml_cuda_is_aligned(n[0], 16)) return 0;
    if (n[1]->view_src != n[0] || n[1]->view_offs != sizeof(float) ||
            n[1]->type != GGML_TYPE_F32 || n[1]->ne[0] != k1 || n[1]->ne[1] != ch ||
            n[1]->ne[2] != 1 || n[1]->ne[3] != 1 || n[1]->nb[0] != sizeof(float) || n[1]->nb[1] != n[0]->nb[1]) return 0;
    if (n[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(n[2]) || ggml_nelements(n[2]) != (int64_t) k1 * ch ||
            n[3]->data != n[2]->data) return 0;
    if (!ram_device_span(ctx, n, 4)) return 0;
    if (ggml_cuda_tensors_overlap(n[0], n[2]) || ggml_cuda_tensors_overlap(n[0], state) ||
            ggml_cuda_tensors_overlap(n[0], x) || ggml_cuda_tensors_overlap(n[2], x) ||
            (n[2]->data != state->data && ggml_cuda_tensors_overlap(n[2], state))) return 0;

    ggml_cuda_kernel_launch(ram_conv_concat_store, {dim3(ch / 256), dim3(256), 0, ctx.stream()},
        (const float *) state->data, (const float *) x->data,
        (float *) n[0]->data, (float *) n[2]->data, k1, ch);
    return 3;
}

static int ram_try_ssm_conv_silu_qk_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 7 >= graph->n_nodes) return 0;
    const int outs[3] = {i + 1, i + 4, i + 7};
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM,
                                           GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE},
                                {outs[0], outs[1], outs[2]})) return 0;
    if (!ggml_check_edges(graph, i, {{1,0,0}, {2,0,1}, {3,0,2}, {4,0,3}, {5,0,1}, {6,0,5}, {7,0,6}})) return 0;
    const auto * x = n[0]->src[0];
    const auto * w = n[0]->src[1];
    if (!x || !w || n[0]->src[2] != nullptr ||
            !ram_f32(x, 4, 8192) || !ram_f32(w, 4, 8192) ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(w, 16) ||
            !ram_f32(n[0], 8192) || !ram_f32(n[1], 8192) || !ggml_cuda_is_aligned(n[1], 16) ||
            ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SILU) return 0;
    if (n[2]->view_src != n[1] || n[2]->view_offs != 0 || !ram_f32(n[2], 128, 16) ||
            !ram_f32(n[3], 128, 16) || !ram_f32(n[4], 128, 16) || !ggml_cuda_is_aligned(n[4], 16) ||
            ggml_get_op_params_f32(n[4], 1) != 0.0f) return 0;
    if (n[5]->view_src != n[1] || n[5]->view_offs != 2048 * sizeof(float) || !ram_f32(n[5], 128, 16) ||
            !ram_f32(n[6], 128, 16) || !ram_f32(n[7], 128, 16) || !ggml_cuda_is_aligned(n[7], 16) ||
            ggml_get_op_params_f32(n[7], 1) != 0.0f) return 0;
    const bool reuse_x = n[7]->data == x->data;
    if (!ram_device_span(ctx, n, 8) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 8, outs, reuse_x ? 2 : 3) ||
            ggml_cuda_tensors_overlap(n[7], w) ||
            ggml_cuda_tensors_overlap(n[1], n[4]) || ggml_cuda_tensors_overlap(n[1], n[7]) ||
            ggml_cuda_tensors_overlap(n[4], n[7])) return 0;

    const auto launch = [&](int first, int heads) {
        ggml_cuda_kernel_launch(ram_ssm_conv_silu_qk_norm, {dim3(heads), dim3(32), 0, ctx.stream()},
            (const float4 *) x->data, (const float4 *) w->data,
            (float4 *) n[1]->data, (float4 *) n[4]->data, (float4 *) n[7]->data,
            ggml_get_op_params_f32(n[3], 0), ggml_get_op_params_f32(n[4], 0),
            ggml_get_op_params_f32(n[6], 0), ggml_get_op_params_f32(n[7], 0), first);
    };
    // K may overwrite the first 8 KiB of X only after the Q heads have read them.
    if (reuse_x) launch(0, 16);
    launch(reuse_x ? 16 : 0, reuse_x ? 48 : 64);
    return 7;
}

static bool ram_f32_32(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == 32;
}

static int ram_try_ba_gate_prep(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 7 >= graph->n_nodes || n[0]->op != GGML_OP_MUL_MAT) return 0;
    const auto * w = n[0]->src[0];
    const auto * x = n[0]->src[1];
    if (!w || !x || w->op != GGML_OP_NONE || w->type != GGML_TYPE_BF16 ||
            w->ne[0] != 2048 || w->ne[1] != 64 || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_cuda_is_aligned(w, 4) ||
            !ram_f32(x, 2048) || !ggml_cuda_is_aligned(x, 8) || !ram_f32(n[0], 64) ||
            ggml_get_src_scale(n[0], 0) || ggml_get_src_scale(n[0], 1) ||
            !ggml_cuda_should_fuse_mul_mat_vec_f(n[0])) return 0;

    // Order A: alpha chain (n[1..5]) then beta chain (n[6..7]); Order B: beta (n[1..2]) then alpha (n[3..7]).
    const bool order_a = n[2]->op == GGML_OP_ADD;
    const bool order_b = n[2]->op == GGML_OP_UNARY;
    if (!order_a && !order_b) return 0;

    int outs[2];
    const ggml_tensor * v_alpha = nullptr;
    const ggml_tensor * add_n = nullptr;
    const ggml_tensor * sp_n = nullptr;
    const ggml_tensor * mul_n = nullptr;
    ggml_tensor * gate_out = nullptr;
    const ggml_tensor * v_beta = nullptr;
    ggml_tensor * beta_out = nullptr;

    if (order_a) {
        outs[0] = i + 5;
        outs[1] = i + 7;
        if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY,
                                               GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY},
                                    {outs[0], outs[1]})) return 0;
        v_alpha = n[1]; add_n = n[2]; sp_n = n[3]; mul_n = n[4]; gate_out = n[5];
        v_beta = n[6]; beta_out = n[7];
    } else {
        outs[0] = i + 2;
        outs[1] = i + 7;
        if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_VIEW,
                                               GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE},
                                    {outs[0], outs[1]})) return 0;
        v_beta = n[1]; beta_out = n[2];
        v_alpha = n[3]; add_n = n[4]; sp_n = n[5]; mul_n = n[6]; gate_out = n[7];
    }

    if (v_alpha->view_src != n[0] || v_alpha->view_offs != 32 * sizeof(float) || !ram_f32_32(v_alpha) ||
            v_beta->view_src != n[0] || v_beta->view_offs != 0 || !ram_f32_32(v_beta)) return 0;
    const ggml_tensor * dt = add_n->src[0] == v_alpha ? add_n->src[1] : (add_n->src[1] == v_alpha ? add_n->src[0] : nullptr);
    if (!ram_f32_32(dt) || !ram_f32_32(add_n) || sp_n->src[0] != add_n ||
            ggml_get_unary_op(sp_n) != GGML_UNARY_OP_SOFTPLUS || !ram_f32_32(sp_n)) return 0;
    const ggml_tensor * ssm_a = mul_n->src[0] == sp_n ? mul_n->src[1] : (mul_n->src[1] == sp_n ? mul_n->src[0] : nullptr);
    if (!ram_f32_32(ssm_a) || !ram_f32_32(mul_n) || gate_out->src[0] != mul_n ||
            gate_out->data != mul_n->data || !ram_f32_32(gate_out)) return 0;
    if (beta_out->src[0] != v_beta || ggml_get_unary_op(beta_out) != GGML_UNARY_OP_SIGMOID ||
            !ram_f32_32(beta_out)) return 0;
    if (!ram_device_span(ctx, n, 8) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 8, outs, 2) ||
            ggml_cuda_tensors_overlap(gate_out, beta_out)) return 0;

    ggml_cuda_kernel_launch(ram_ba_gate_prep, {dim3(64), dim3(256), 0, ctx.stream()},
        (const nv_bfloat162 *) w->data, (const float2 *) x->data,
        (const float *) dt->data, (const float *) ssm_a->data,
        (float *) beta_out->data, (float *) gate_out->data);
    return 7;
}

static int ram_try_gdn_gate_prep(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 3 >= graph->n_nodes) return 0;
    if (n[0]->op != GGML_OP_ADD || n[1]->op != GGML_OP_UNARY ||
            n[2]->op != GGML_OP_MUL || n[3]->op != GGML_OP_RESHAPE) return 0;
    if (n[1]->src[0] != n[0] || ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SOFTPLUS) return 0;
    const auto * alpha = n[0]->src[0];
    const auto * dt = n[0]->src[1];
    const auto * ssm_a = n[2]->src[0] == n[1] ? n[2]->src[1] : (n[2]->src[1] == n[1] ? n[2]->src[0] : nullptr);
    if (!ram_f32_32(alpha) || !ram_f32_32(dt) || !ram_f32_32(n[0]) || !ram_f32_32(n[1]) ||
            !ram_f32_32(ssm_a) || !ram_f32_32(n[2]) || n[3]->src[0] != n[2] ||
            n[3]->data != n[2]->data || !ram_f32_32(n[3])) return 0;

    // Optionally include trailing VIEW/RESHAPE + SIGMOID for beta.
    if (i + 5 < graph->n_nodes && (n[4]->op == GGML_OP_VIEW || n[4]->op == GGML_OP_RESHAPE) &&
            n[5]->op == GGML_OP_UNARY && n[5]->src[0] == n[4] &&
            ggml_get_unary_op(n[5]) == GGML_UNARY_OP_SIGMOID && ram_f32_32(n[4]) && ram_f32_32(n[5])) {
        const int outs[2] = {i + 3, i + 5};
        const ggml_op ops[6] = {GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, n[4]->op, GGML_OP_UNARY};
        if (ggml_can_fuse_subgraph(graph, i, 6, ops, outs, 2) &&
                ram_device_span(ctx, n, 6) &&
                ggml_cuda_check_fusion_memory_ranges(graph, i, 6, outs, 2) &&
                !ggml_cuda_tensors_overlap(n[3], n[5])) {
            ggml_cuda_kernel_launch(ram_gdn_gate_prep, {dim3(1), dim3(32), 0, ctx.stream()},
                (const float *) alpha->data, (const float *) dt->data, (const float *) ssm_a->data,
                (float *) n[3]->data, (const float *) n[4]->data, (float *) n[5]->data, 32);
            return 5;
        }
    }

    const int out = i + 3;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE}, {out}) ||
            !ram_device_span(ctx, n, 4) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 4, &out, 1)) return 0;
    ggml_cuda_kernel_launch(ram_gdn_gate_prep, {dim3(1), dim3(32), 0, ctx.stream()},
        (const float *) alpha->data, (const float *) dt->data, (const float *) ssm_a->data,
        (float *) n[3]->data, nullptr, nullptr, 32);
    return 3;
}

static int ram_try_norm_gated_q8_mm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 5 >= graph->n_nodes || !ram_f32(n[0], 128, 32) || n[1]->op != GGML_OP_MUL) return 0;
    const auto * x = n[0]->src[0];
    const auto * w = n[1]->src[0] == n[0] ? n[1]->src[1] : (n[1]->src[1] == n[0] ? n[1]->src[0] : nullptr);
    if (!w || !ram_f32(x, 128, 32) || !ggml_cuda_is_aligned(x, 16) ||
            !ram_f32(w, 128) || !ggml_cuda_is_aligned(w, 16) || !ram_f32(n[1], 128, 32)) return 0;

    // Allow 0..2 VIEW/RESHAPE nodes between norm*w and sigmoid(z_2d).
    int v = 0;
    while (v < 2 && i + 2 + v < graph->n_nodes &&
           (n[2 + v]->op == GGML_OP_VIEW || n[2 + v]->op == GGML_OP_RESHAPE)) {
        ++v;
    }
    const int n_ops = 6 + v;
    if (i + n_ops > graph->n_nodes) return 0;
    const auto * sig = n[2 + v];
    const auto * mul = n[3 + v];
    const auto * rsh = n[4 + v];
    auto * mm = n[5 + v];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            mul->op != GGML_OP_MUL || rsh->op != GGML_OP_RESHAPE || mm->op != GGML_OP_MUL_MAT) return 0;
    const auto * z = sig->src[0];
    if (!ram_f32(z, 128, 32) || !ggml_cuda_is_aligned(z, 16) || !ram_f32(sig, 128, 32)) return 0;
    if (!((mul->src[0] == n[1] && mul->src[1] == sig) || (mul->src[1] == n[1] && mul->src[0] == sig))) return 0;
    if (!ram_f32(mul, 128, 32) || rsh->src[0] != mul || rsh->data != mul->data || !ram_f32(rsh, 4096)) return 0;
    if (mm->src[1] != rsh || !ram_mm_any_q(ctx, mm, 4096) || !ram_device_span(ctx, n, n_ops) ||
            ggml_cuda_tensors_overlap(mm, mm->src[0])) return 0;

    ggml_op ops[8];
    for (int k = 0; k < n_ops; ++k) ops[k] = n[k]->op;
    // Keep only external Z views; a view of an elided norm or multiply would read stale data.
    if (v && (z != n[1 + v] || n[2]->src[0] == n[0] || n[2]->src[0] == n[1] ||
              (v == 2 && n[3]->src[0] != n[2]))) return 0;
    if (z == n[0] || z == n[1]) return 0;
    const int outs[] = {i + n_ops - 1, i + 2, i + 3};
    if (!ggml_can_fuse_subgraph(graph, i, n_ops, ops, outs, 1 + v)) return 0;

    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 128);
    ggml_cuda_kernel_launch(ram_norm_gated_q8, {dim3(32), dim3(32), 0, ctx.stream()},
        (const float4 *) x->data, (const float4 *) w->data, (const float4 *) z->data,
        ggml_get_op_params_f32(n[0], 0), q.get());
    ggml_cuda_op_mul_mat_vec_q(ctx, mm->src[0], mm->src[1], mm,
        (const char *) mm->src[0]->data, nullptr, (const char *) q.get(), (float *) mm->data,
        0, mm->src[0]->ne[1], 1, 4096, ctx.stream());
    return n_ops - 1;
}

static int ram_try_cont_sigmoid_mul_q8_mm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 3 >= graph->n_nodes) return 0;
    const int out = i + 3;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT}, {out})) return 0;
    const auto * g_src = n[0]->src[0];
    if (!g_src || g_src->type != GGML_TYPE_F32 || g_src->ne[2] != 1 || g_src->ne[3] != 1 ||
            g_src->nb[0] != sizeof(float) || (g_src->nb[1] % sizeof(float)) != 0) return 0;
    const int head_dim = (int) g_src->ne[0];
    const int n_head = (int) g_src->ne[1];
    const int total = head_dim * n_head;
    if (head_dim <= 0 || n_head <= 0 || (total % 512) != 0 || total != 4096) return 0;
    if (!ram_f32(n[0], total) || n[1]->src[0] != n[0] ||
            ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SIGMOID || !ram_f32(n[1], total)) return 0;
    const auto * cur = n[2]->src[0] == n[1] ? n[2]->src[1] : (n[2]->src[1] == n[1] ? n[2]->src[0] : nullptr);
    auto * mm = n[3];
    if (!ram_f32(cur, total) || !ram_f32(n[2], total) || mm->src[1] != n[2] ||
            !ram_mm_any_q(ctx, mm, total) || !ram_device_span(ctx, n, 4) ||
            ggml_cuda_tensors_overlap(mm, mm->src[0])) return 0;

    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), total / 32);
    ggml_cuda_kernel_launch(ram_strided_sigmoid_mul_q8, {dim3(total / 256), dim3(256), 0, ctx.stream()},
        (const float *) cur->data, (const float *) g_src->data, head_dim, (int) (g_src->nb[1] / sizeof(float)), q.get());
    ggml_cuda_op_mul_mat_vec_q(ctx, mm->src[0], mm->src[1], mm,
        (const char *) mm->src[0]->data, nullptr, (const char *) q.get(), (float *) mm->data,
        0, mm->src[0]->ne[1], 1, total, ctx.stream());
    return 3;
}

static int ram_try_sigmoid_mul_q8_mm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 2 >= graph->n_nodes) return 0;
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT}, {out})) return 0;
    if (ggml_get_unary_op(n[0]) != GGML_UNARY_OP_SIGMOID) return 0;
    const auto * g_src = n[0]->src[0];
    if (!g_src || g_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(g_src)) return 0;
    const int total = (int) ggml_nelements(n[0]);
    if (total != 4096 || !ram_f32(n[0], total)) return 0;
    const auto * cur = n[1]->src[0] == n[0] ? n[1]->src[1] : (n[1]->src[1] == n[0] ? n[1]->src[0] : nullptr);
    auto * mm = n[2];
    if (!ram_f32(cur, total) || !ram_f32(n[1], total) || mm->src[1] != n[1] ||
            !ram_mm_any_q(ctx, mm, total) || !ram_device_span(ctx, n, 3) ||
            ggml_cuda_tensors_overlap(mm, mm->src[0])) return 0;

    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), total / 32);
    ggml_cuda_kernel_launch(ram_strided_sigmoid_mul_q8, {dim3(total / 256), dim3(256), 0, ctx.stream()},
        (const float *) cur->data, (const float *) g_src->data, total, total, q.get());
    ggml_cuda_op_mul_mat_vec_q(ctx, mm->src[0], mm->src[1], mm,
        (const char *) mm->src[0]->data, nullptr, (const char *) q.get(), (float *) mm->data,
        0, mm->src[0]->ne[1], 1, total, ctx.stream());
    return 2;
}

static int ram_try_kpool_mean_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i + 9 >= graph->n_nodes) return 0;
    const int out = i + 9;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD,
                                           GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL},
                                {i + 1, i + 3, i + 5, out})) return 0;
    const auto * s0 = n[0]->src[0];
    if (!s0 || s0->op != GGML_OP_VIEW || !s0->view_src) return 0;
    const auto * rows = s0->src[0];
    const int n_new = (int) s0->ne[1];
    if (n_new < 1 || rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(rows) ||
            rows->ne[0] != 128 || rows->ne[1] != 4 || rows->ne[2] != n_new || rows->ne[3] != 1 ||
            !ggml_cuda_is_aligned(rows, 16)) return 0;
    const auto slice_ok = [&](const ggml_tensor * s, int idx) {
        return s && s->op == GGML_OP_VIEW && s->src[0] == rows && s->type == GGML_TYPE_F32 &&
               s->ne[0] == 128 && s->ne[1] == n_new && s->ne[2] == 1 && s->ne[3] == 1 &&
               s->nb[0] == sizeof(float) && s->nb[1] == rows->nb[2] &&
               s->data == (const char *) rows->data + idx * rows->nb[1];
    };
    if (!slice_ok(s0, 0) || !slice_ok(n[1], 1) || !slice_ok(n[3], 2) || !slice_ok(n[5], 3)) return 0;
    if (n[2]->src[0] != n[0] || n[2]->src[1] != n[1] ||
            n[4]->src[0] != n[2] || n[4]->src[1] != n[3] ||
            n[6]->src[0] != n[4] || n[6]->src[1] != n[5] ||
            n[7]->src[0] != n[6] || n[8]->src[0] != n[7]) return 0;
    const auto * gamma = n[9]->src[0] == n[8] ? n[9]->src[1] : (n[9]->src[1] == n[8] ? n[9]->src[0] : nullptr);
    if (!gamma || !ram_f32(gamma, 128) || !ggml_cuda_is_aligned(gamma, 16) ||
            !ram_f32(n[9], 128, n_new) || !ggml_cuda_is_aligned(n[9], 16) ||
            !ram_device_span(ctx, n, 10) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 10, &out, 1) ||
            ggml_cuda_tensors_overlap(n[9], rows)) return 0;

    ggml_cuda_kernel_launch(ram_kpool_mean_norm, {dim3(n_new), dim3(32), 0, ctx.stream()},
        (const float4 *) rows->data, (const float4 *) gamma->data,
        ggml_get_op_params_f32(n[7], 0), ggml_get_op_params_f32(n[7], 1),
        ggml_get_op_params_f32(n[8], 0), (float4 *) n[9]->data);
    return 9;
}

static int ram_try_fused2(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X) return 0;
    if (auto * slot = ram_fused2_get(ctx, false)) {
        if (slot->q8_graph != graph || i < slot->q8_start || i > slot->q8_end) slot->q8_graph = nullptr;
    }
    auto ** n = graph->nodes + i;
    int skip = 0;
    const char * tag = nullptr;

    switch (n[0]->op) {
        case GGML_OP_RMS_NORM:
            skip = ram_try_norm2(ctx, graph, i, tag);
            if (!skip) { skip = ram_try_norm_gated_q8_mm(ctx, graph, i); if (skip) tag = "norm_gated_q8"; }
            break;
        case GGML_OP_MUL_MAT:
            skip = ram_try_q8_cache_mm(ctx, graph, i);
            if (skip) { tag = "q8_cache_mm"; break; }
            skip = ram_try_router_topk(ctx, graph, i);
            if (skip) { tag = "router_topk"; break; }
            skip = ram_try_ba_gate_prep(ctx, graph, i);
            if (skip) { tag = "ba_gate_prep"; break; }
            if (ram_f32(n[0], 512) && i + 7 < graph->n_nodes) {
                const ggml_tensor * sh_gate = nullptr;
                const ggml_tensor * sh_up = nullptr;
                const ggml_tensor * sh_resid = nullptr;
                const char * reason = nullptr;
                if (ram_shared_match2(ctx, graph, i, sh_gate, sh_up, sh_resid, reason)) {
                    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 64);
                    ggml_cuda_pool_alloc<ram_shared_tmp> tmp(ctx.pool(), 1);
                    ggml_cuda_kernel_launch(ram_ffn_input, {dim3(9), dim3(256), 0, ctx.stream()},
                        (const float *) sh_gate->src[1]->data, q.get(), (const float *) n[4]->src[0]->data, tmp.get());
                    ram_shared2(ctx, sh_gate, sh_up, n, q.get(), tmp.get(), sh_resid);
                    skip = 7;
                    tag = "shared_standalone";
                } else if (ram_fused2_trace() && n[2]->op == GGML_OP_GLU && n[7]->op == GGML_OP_ADD) {
                    GGML_LOG_INFO("ram_fused2 shared_standalone_miss i=%d reason=%s\n", i, reason ? reason : "unknown");
                }
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            skip = ram_try_route2(ctx, graph, i, tag);
            break;
        case GGML_OP_CONCAT:
            skip = ram_try_conv_concat_store(ctx, graph, i);
            if (skip) tag = "conv_concat_store";
            break;
        case GGML_OP_SSM_CONV:
            skip = ram_try_ssm_conv_silu_qk_norm(ctx, graph, i);
            if (skip) tag = "ssm_conv_silu_qk";
            break;
        case GGML_OP_ADD:
            skip = ram_try_gdn_gate_prep(ctx, graph, i);
            if (skip) tag = "gdn_gate_prep";
            break;
        case GGML_OP_CONT:
            skip = ram_try_cont_sigmoid_mul_q8_mm(ctx, graph, i);
            if (skip) { tag = "cont_sig_mul_q8"; break; }
            skip = ram_try_kpool_mean_norm(ctx, graph, i);
            if (skip) tag = "kpool_mean_norm";
            break;
        case GGML_OP_UNARY:
            skip = ram_try_sigmoid_mul_q8_mm(ctx, graph, i);
            if (skip) tag = "sig_mul_q8";
            break;
        default:
            break;
    }

    if (ram_fused2_trace() && skip) {
        GGML_LOG_INFO("ram_fused2 %s op=%s i=%d skip=%d\n", tag ? tag : "?", ggml_op_name(n[0]->op), i, skip);
    }
    return skip;
}
