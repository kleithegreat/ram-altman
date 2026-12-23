// Single-token routed gate, weight view, up, SwiGLU. See docs/decode.md.
#include "routed-types.cuh"

static bool ram_try_gate(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto ** n = graph->nodes + i;
    if (n[0]->op != GGML_OP_MUL_MAT_ID || i+3 >= graph->n_nodes || n[1]->op != GGML_OP_VIEW ||
            n[2]->op != GGML_OP_MUL_MAT_ID || n[2]->src[0] != n[1] || n[3]->op != GGML_OP_GLU ||
            ggml_get_glu_op(n[3]) != GGML_GLU_OP_SWIGLU || !ram_f32(n[3], 512, 8)) return false;

    const auto * gate = n[0]->src[0];
    const auto * up = n[2]->src[0];
    const auto * x = n[2]->src[1];
    const auto * ids = n[2]->src[2];
    if (!ram_routed_type(up->type) || up->ne[0] != 2048 || up->ne[1] != 512 || up->ne[3] != 1 ||
            !ram_f32(x, 2048) || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->ne[0] != 8 ||
            ggml_nelements(ids) != 8 ||
            !ggml_is_contiguous(up) || up->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
            gate->buffer->buft != up->buffer->buft || ggml_get_src_scale(n[0], 0) || ggml_get_src_scale(n[2], 0) ||
            !ggml_cuda_should_fuse_mul_mat(n[2], n[0], n[3]) ||
            !ggml_cuda_should_fuse_mul_mat_vec_q(n[0]) || !ggml_cuda_should_fuse_mul_mat_vec_q(n[2])) return false;

    // The intervening weight view is still an input; only the two projection results disappear.
    const int nodes[] = {i, i+2, i+3};
    const ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU};
    const int out = i+3;
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 3, ops, &out, 1) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i, 4, &out, 1)) return false;

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate = gate;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;
    ggml_cuda_mul_mat_vec_q(ctx, up, x, ids, n[3], &fusion);
    return true;
}
