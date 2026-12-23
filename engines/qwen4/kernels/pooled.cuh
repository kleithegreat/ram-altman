// Decode-only QSA indexer with direct pool-cell addressing; see docs/decode.md.
#include "fattn-common.cuh"
#include "fill.cuh"

template<ggml_type type>
static __global__ void ram_pooled_scores(const char * bank, size_t stride, const int32_t * cells,
                                        const float4 * query, const float * weights, const half * mask,
                                        float * scores) {
    const int pool = blockIdx.x * 8 + threadIdx.y;
    const int lane = threadIdx.x;
    float4 key;
    get_dequantize_V<type, float, 4>()(bank + size_t(cells[pool]) * stride, &key, lane * 4);
    float score = 0;
#pragma unroll
    for (int head = 0; head < 4; ++head) {
        const float4 q = query[head * 32 + lane];
        float dot = 0;
        ggml_cuda_mad(dot, q.x, key.x);
        ggml_cuda_mad(dot, q.y, key.y);
        ggml_cuda_mad(dot, q.z, key.z);
        ggml_cuda_mad(dot, q.w, key.w);
        dot = warp_reduce_sum<32, true>(dot);
        if (lane == 0) score += (dot > 0 ? dot : 0.0f) * weights[head];
    }
    if (lane == 0) scores[pool] = score + __half2float(mask[pool]);
}

static bool ram_try_pooled(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
        !ggml_can_fuse_subgraph(graph, i, {GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER},
                                {i + 2, i + 3})) return false;
    auto ** n = graph->nodes + i;
    auto * bank = n[0]->src[0];
    auto * cells = n[0]->src[1];
    auto * q = n[3]->src[0];
    auto * mask = n[3]->src[3];
    const int64_t pools = n[3]->ne[0];
    if (pools <= 0 || pools > INT32_MAX || pools % 8 || !ram_device_span(ctx, n, 4) ||
            !ggml_check_edges(graph, i, {{1,0,0}, {3,1,1}, {3,2,2}}) ||
            (bank->type != GGML_TYPE_Q8_0 && bank->type != GGML_TYPE_Q4_0) ||
            bank->ne[0] != 128 || bank->ne[2] != 1 || bank->ne[3] != 1 ||
            bank->nb[0] != ggml_type_size(bank->type) || bank->nb[1] != ggml_row_size(bank->type, 256) ||
            !ggml_cuda_is_aligned(bank, 2) || cells->type != GGML_TYPE_I32 || !ggml_is_contiguous(cells) ||
            cells->ne[0] != pools || ggml_nelements(cells) != pools || !ggml_cuda_is_aligned(cells, 4) ||
            !ram_f32(n[0], 128, pools) || n[1]->ne[0] != 128 || n[1]->ne[1] != 1 || n[1]->ne[2] != pools ||
            !ram_f32(n[2], 4) || !ram_f32(n[3], pools) || !ram_f32(q, 128, 4) || !ggml_cuda_is_aligned(q, 16) ||
            !mask || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || ggml_nelements(mask) != pools) return false;
    // A pooled view ends at the bank boundary; CUDA's matrix allocation padding isn't part of the read.
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const auto x = reinterpret_cast<uintptr_t>(a->data);
        const auto y = reinterpret_cast<uintptr_t>(b->data);
        return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
    };
    for (auto * src : {bank, cells, q, mask}) {
        if (overlaps(src, n[2]) || overlaps(src, n[3])) return false;
    }
    if (overlaps(n[2], n[3])) return false;
    ggml_cuda_op_fill(ctx, n[2]);
    auto kernel = bank->type == GGML_TYPE_Q8_0 ? ram_pooled_scores<GGML_TYPE_Q8_0> : ram_pooled_scores<GGML_TYPE_Q4_0>;
    ggml_cuda_kernel_launch(kernel, {dim3(pools / 8), dim3(32, 8), 0, ctx.stream()},
        (const char *) bank->data, bank->nb[1], (const int32_t *) cells->data,
        (const float4 *) q->data, (const float *) n[2]->data, (const half *) mask->data, (float *) n[3]->data);
    if (ram_fused2_trace()) GGML_LOG_INFO("ram_fused2 pooled_scores pools=%lld\n", (long long) pools);
    return true;
}
