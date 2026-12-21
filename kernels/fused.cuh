#include "fused-kernels.cuh"

static bool ram_device_span(ggml_backend_cuda_context & ctx, ggml_tensor ** n, int count) {
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const auto local = [=](const ggml_tensor * t) {
        return t->data && t->buffer && t->buffer->buft == buft;
    };
    for (int j = 0; j < count; ++j) {
        if (!local(n[j])) return false;
        for (auto * src : n[j]->src) if (src && !local(src)) return false;
    }
    return true;
}

static bool ram_mm(const ggml_tensor * mm, ggml_type type, int k, int rows, int slots = 1) {
    const auto * w = mm->src[0];
    return w->type == type && w->ne[0] == k && w->ne[1] == rows && w->ne[2] == slots && w->ne[3] == 1 &&
           ggml_is_contiguous(w) && ggml_cuda_is_aligned(w, 4) &&
           ram_f32(mm, rows, mm->op == GGML_OP_MUL_MAT_ID ? 8 : 1) &&
           !ggml_get_src_scale(mm, 0) && !ggml_get_src_scale(mm, 1) && ggml_cuda_should_fuse_mul_mat_vec_q(mm);
}

static int ram_try_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i+7 >= graph->n_nodes || !ram_f32(n[0], 2048, 4) || n[1]->op != GGML_OP_MUL ||
            n[1]->src[0] != n[0] || n[2]->op != GGML_OP_RESHAPE || n[2]->src[0] != n[1]) return 0;
    const int d = n[3]->op == GGML_OP_RESHAPE ? 4 : 3;
    if (i+d+4 >= graph->n_nodes || n[d]->op != GGML_OP_MUL_MAT || n[d]->src[1] != n[2] ||
            !ram_device_span(ctx, n, d+5)) return 0;
    const auto * x = n[0]->src[0];
    const auto * gamma = n[1]->src[1];
    if (!ram_f32(x, 2048, 4) || !ram_f32(gamma, 2048, 4) || !ram_f32(n[1], 2048, 4) ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(gamma, 16) || !ggml_cuda_is_aligned(n[1], 16) ||
            !ram_f32(n[2], 8192) || n[2]->data != n[1]->data ||
            (d == 4 && (n[3]->src[0] != n[2] || !ram_f32(n[3], 2048, 4) || n[3]->data != n[1]->data)) ||
            !ram_mm(n[d], GGML_TYPE_Q8_0, 8192, 260)) return 0;

    // Keep the FP32 stream and its reshapes for DSV4_HC_PRE, and all four injection values.
    const int out[] = {i+1, i+2, i+3};
    const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RESHAPE};
    const int tail[] = {i+d+1, i+d+4};
    if (!ggml_can_fuse_subgraph(graph, i, d, ops, out, d-1) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, d, out, 1) ||
            !ggml_can_fuse_subgraph(graph, i+d, {GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW,
                                                GGML_OP_UNARY, GGML_OP_MUL_MAT}, {tail[0], tail[1]}) ||
            !ggml_check_edges(graph, i+d, {{1,0,0}, {2,0,1}, {3,0,2}, {4,1,3}}) ||
            !ram_scale(n[d+1], 260, 0.25f) || n[d+2]->data != n[d+1]->data || !ram_f32(n[d+2], 256) ||
            ggml_get_unary_op(n[d+3]) != GGML_UNARY_OP_SILU || !ram_f32(n[d+3], 256) ||
            !ram_mm(n[d+4], GGML_TYPE_Q8_0, 256, 8192) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i+d, 5, tail, 2)) return 0;

    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 256+8);
    ggml_cuda_pool_alloc<int> counts(ctx.pool(), 8);
    ggml_cuda_kernel_launch(ram_norm_pack, {dim3(4),dim3(512),0,ctx.stream()},
        (const float4 *) x->data, (const float4 *) gamma->data, ggml_get_op_params_f32(n[0], 0),
        (float4 *) n[1]->data, q.get(), counts.get());
    ggml_cuda_kernel_launch(ram_hc_down, {dim3(260),dim3(128),0,ctx.stream()},
        n[d]->src[0]->data, q.get(), (float *) n[d+1]->data, counts.get(), q.get()+256);
    ggml_cuda_kernel_launch(ram_hc_up, {dim3(2048),dim3(128),0,ctx.stream()},
        n[d+4]->src[0]->data, q.get()+256, (float *) n[d+4]->data);
    return d+4;
}

static bool ram_shared_match(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, int start) {
    const int out = i+7;
    const int glu = i+2;
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT,
                GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD}, {out})) return false;
    auto ** n = graph->nodes + i;
    const auto * x = n[0]->src[1];
    const auto * w = n[4]->src[0];
    return ram_device_span(ctx, n, 8) && ram_f32(x, 2048) && ggml_cuda_is_aligned(x, 8) &&
           ggml_cuda_should_fuse_mul_mat(n[1], n[0], n[2]) && ggml_get_glu_op(n[2]) == GGML_GLU_OP_SWIGLU &&
           ram_mm(n[0], GGML_TYPE_Q8_0, 2048, 512) && ram_mm(n[1], GGML_TYPE_Q8_0, 2048, 512) &&
           ram_f32(n[2], 512) && n[3]->src[1] == n[2] && ram_mm(n[3], GGML_TYPE_Q8_0, 512, 2048) &&
           n[4]->src[1] == x && w->op == GGML_OP_NONE && ram_f32(w, 2048) && ggml_cuda_is_aligned(w, 8) && ram_f32(n[4], 1) &&
           !ggml_get_src_scale(n[4], 0) && !ggml_get_src_scale(n[4], 1) && ggml_cuda_should_fuse_mul_mat_vec_f(n[4]) &&
           ggml_get_unary_op(n[5]) == GGML_UNARY_OP_SIGMOID && ram_f32(n[5], 1) &&
           ram_f32(n[6], 2048) && ram_f32(n[7], 2048) && ram_f32(n[7]->src[0], 2048) &&
           ggml_check_edges(graph, i, {{5,0,4}, {6,0,3}, {6,1,5}, {7,1,6}}) &&
           ggml_cuda_check_fusion_memory_ranges(graph, i, 3, &glu, 1) &&
           ggml_cuda_check_fusion_memory_ranges(graph, start, out-start+1, &out, 1);
}

static void ram_shared(ggml_backend_cuda_context & ctx, ggml_tensor ** n, block_q8_1 * x, ram_shared_tmp * tmp) {
    ggml_cuda_kernel_launch(ram_shared_gate, {dim3(512),dim3(128),0,ctx.stream()},
        n[0]->src[0]->data, n[1]->src[0]->data, x, tmp);
    ggml_cuda_kernel_launch(ram_shared_down, {dim3(512),dim3(128),0,ctx.stream()},
        n[3]->src[0]->data, tmp, (const float *) n[7]->src[0]->data, (float *) n[7]->data);
}

template<bool gate>
static auto ram_route_kernel(ggml_type type) {
    switch (type) {
#define RAM_IQ(T, dot, vdr) case GGML_TYPE_##T: \
        if constexpr (gate) return ram_route_pack<dot, vdr>; else return ram_route_down<dot, vdr>
        RAM_IQ(IQ3_S,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ);
        RAM_IQ(IQ3_XXS, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ);
        RAM_IQ(IQ2_S,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ);
        RAM_IQ(IQ2_XS,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ);
        RAM_IQ(IQ2_XXS, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ);
        RAM_IQ(IQ1_M,   vec_dot_iq1_m_q8_1,   VDR_IQ1_M_Q8_1_MMVQ);
#undef RAM_IQ
        default: GGML_ABORT("unsupported routed format");
    }
}

static int ram_try_route(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (i+3 >= graph->n_nodes || !ram_f32(n[0], 512, 8)) return 0;
    const int u = n[1]->op == GGML_OP_VIEW ? 2 : 1;
    if (i+u+2 >= graph->n_nodes || n[u]->op != GGML_OP_MUL_MAT_ID || n[u+1]->op != GGML_OP_GLU ||
            (u == 2 && n[u]->src[0] != n[1])) return 0;
    const int d = u+2 + (n[u+2]->op == GGML_OP_VIEW);
    if (i+d >= graph->n_nodes || n[d]->op != GGML_OP_MUL_MAT_ID || (d > u+2 && n[d]->src[0] != n[d-1]) ||
            !ram_device_span(ctx, n, d+1)) return 0;
    const auto * x = n[0]->src[1];
    const auto * ids = n[0]->src[2];
    const auto type = n[0]->src[0]->type;
    const auto down_type = n[d]->src[0]->type;
    const auto slots = n[0]->src[0]->ne[2];
    if (!ram_routed_type(type) || !ram_routed_type(down_type) || slots < 1 || slots > INT32_MAX/4096 ||
            !ram_f32(x, 2048) || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
            ids->ne[0] != 8 || ggml_nelements(ids) != 8 || n[d]->src[2] != ids || n[d]->src[1] != n[u+1] ||
            !ggml_cuda_should_fuse_mul_mat(n[u], n[0], n[u+1]) || ggml_get_glu_op(n[u+1]) != GGML_GLU_OP_SWIGLU ||
            !ram_f32(n[u+1], 512, 8) || !ram_mm(n[0], type, 2048, 512, slots) ||
            !ram_mm(n[u], type, 2048, 512, slots) || !ram_mm(n[d], down_type, 512, 2048, slots)) return 0;

    // Weight views remain inputs, so their other consumers are immaterial.
    const int nodes[] = {i, i+u, i+u+1, i+d};
    const ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID};
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 4, ops, nodes+3, 1) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, u+2, nodes+2, 1)) return 0;
    int last = i+d;
    ggml_cuda_moe_weighted_reduction_match match;
    const float * weights = nullptr;
    const int reduced = last+16;
    if (reduced < graph->n_nodes && ggml_cuda_match_moe_weighted_reduction(graph, last+1, match) &&
            match.node_count == 16 && match.experts == n[d] && !match.expert_scale &&
            ram_device_span(ctx, n+d+1, 16) && ram_f32(match.weights, 1, 8) && ram_f32(match.dst, 2048) &&
            ggml_can_fuse_subgraph(graph, last, {GGML_OP_MUL_MAT_ID, GGML_OP_MUL}, {last+1}) &&
            ggml_cuda_check_fusion_memory_ranges(graph, last+1, 16, &reduced, 1)) {
        last = reduced;
        weights = (const float *) match.weights->data;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(graph, i, last-i+1, &last, 1)) return 0;
    ggml_tensor ** shared = nullptr;
    if (weights && ram_shared_match(ctx, graph, last+1, i)) {
        auto ** s = graph->nodes + last+1;
        if (s[7]->src[0] == match.dst && (x == s[0]->src[1] ||
                (x->op == GGML_OP_RESHAPE && x->src[0] == s[0]->src[1] && x->data == s[0]->src[1]->data))) shared = s;
    }
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 64+128);
    ggml_cuda_pool_alloc<ram_shared_tmp> tmp(ctx.pool());
    const auto * slots_d = (const int32_t *) ids->data;
    ggml_cuda_kernel_launch(ram_ffn_input, {dim3(shared ? 9 : 8),dim3(256),0,ctx.stream()},
        (const float *) x->data, q.get(), shared ? (const float *) shared[4]->src[0]->data : nullptr,
        shared ? tmp.alloc(1) : nullptr);
    ggml_cuda_kernel_launch(ram_route_kernel<true>(type), {dim3(16,8),dim3(512),0,ctx.stream()},
        n[0]->src[0]->data, n[u]->src[0]->data, q.get(), slots_d, q.get()+64);
    ggml_cuda_kernel_launch(ram_route_kernel<false>(down_type), {dim3(2048),dim3(128),0,ctx.stream()},
        n[d]->src[0]->data, q.get()+64, slots_d, weights, (float *) graph->nodes[last]->data);
    if (shared) ram_shared(ctx, shared, q.get(), tmp.get());
    return last-i + (shared ? 8 : 0);
}

static int ram_try_fused(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X) return 0;
    int skip = 0;
    if (n[0]->op == GGML_OP_RMS_NORM) skip = ram_try_norm(ctx, graph, i);
    if (n[0]->op == GGML_OP_MUL_MAT_ID) skip = ram_try_route(ctx, graph, i);
    if (n[0]->op == GGML_OP_MUL_MAT && ram_f32(n[0], 512) && ram_shared_match(ctx, graph, i, i)) {
        ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), 64);
        ggml_cuda_pool_alloc<ram_shared_tmp> tmp(ctx.pool(), 1);
        ggml_cuda_kernel_launch(ram_ffn_input, {dim3(9),dim3(256),0,ctx.stream()},
            (const float *) n[0]->src[1]->data, q.get(), (const float *) n[4]->src[0]->data, tmp.get());
        ram_shared(ctx, n, q.get(), tmp.get());
        skip = 7;
    }
    static const bool trace = std::getenv("RAM_FUSED_TRACE") != nullptr;
    if (trace && skip) GGML_LOG_INFO("ram_fused %s skip=%d\n", ggml_op_name(n[0]->op), skip);
    return skip;
}
