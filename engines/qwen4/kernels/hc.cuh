// SM86 single-token hyper-connections; see docs/decode.md.
#include "vecdotq.cuh"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool ram_hc_env(const char * name) {
    const char * v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

// Optional runtime counters emitted once at exit when RAM_HC_STATS=1.
struct ram_hc_stats {
    static constexpr int max_width = 16;
    std::atomic<std::uint64_t> post{0};
    std::atomic<std::uint64_t> up{0};
    std::atomic<std::uint64_t> widths[max_width];
    std::atomic<std::uint64_t> overflow{0};
    bool disabled = false;

    ram_hc_stats() {
        for (auto & c : widths) c.store(0, std::memory_order_relaxed);
    }

    static ram_hc_stats & get() {
        static ram_hc_stats state;
        return state;
    }

    static void dump() {
        const auto & s = get();
        std::fprintf(stderr, "RAM_HC_STATS disabled=%d post=%llu up=%llu widths=",
            s.disabled ? 1 : 0,
            (unsigned long long) s.post.load(std::memory_order_relaxed),
            (unsigned long long) s.up.load(std::memory_order_relaxed));
        bool first = true;
        for (int w = 0; w < max_width; ++w) {
            const auto c = s.widths[w].load(std::memory_order_relaxed);
            if (!c) continue;
            std::fprintf(stderr, "%s%d:%llu", first ? "" : ",", w, (unsigned long long) c);
            first = false;
        }
        if (const auto ov = s.overflow.load(std::memory_order_relaxed)) {
            std::fprintf(stderr, "%sother:%llu", first ? "" : ",", (unsigned long long) ov);
            first = false;
        }
        if (first) std::fputs("none", stderr);
        std::fputc('\n', stderr);
        std::fflush(stderr);
    }

    static bool init(bool is_disabled) {
        if (!ram_hc_env("RAM_HC_STATS")) return false;
        get().disabled = is_disabled;
        std::atexit(dump);
        return true;
    }

    static bool enabled(bool is_disabled) {
        static const bool on = init(is_disabled);
        return on;
    }

    void record_width(std::int64_t width) {
        if (width >= 0 && width < max_width) {
            widths[width].fetch_add(1, std::memory_order_relaxed);
        } else {
            overflow.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void record_post(std::int64_t width) {
        post.fetch_add(1, std::memory_order_relaxed);
        record_width(width);
    }

    void record_up(std::int64_t width) {
        up.fetch_add(1, std::memory_order_relaxed);
        record_width(width);
    }
};

static __global__ void ram_hc_post(const float * x, const float * residual, const float * inject, float * dst) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const float gate = 2.0f * (1.0f / (1.0f + expf(-inject[i / 2048])));
    dst[i] = x[i % 2048] * gate + residual[i];
}

static __global__ void ram_hc_prepare(const float * x, float * scaled, block_q8_1 * y) {
    const int i = threadIdx.x;
    const float v = __fmaf_rn(x[i], 0.25f, 0.0f);
    scaled[i] = v;
    if (i >= 256) return;
    const float a = ggml_cuda_op_silu_single(v);
    const float amax = warp_reduce_max<32>(fabsf(a));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(a / d);
    y[i/32].qs[i%32] = q;
    if (i%32 == 0) y[i/32].ds = make_half2(d, 0.0f); // Q8_0 reads only the low half.
}

static __global__ void ram_hc_up(const void * w, const block_q8_1 * y, float * dst) {
    static_assert(QK8_1 == 32 && QK8_0 == 32 && QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2);
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    float sum = vec_dot_q8_0_q8_1(w, y + lane/4, row*8 + lane/4, 2*(lane%4));
    sum = warp_reduce_sum<32, true>(__fadd_rn(sum, 0.0f));
    if (lane == 0) dst[row] = sum;
}

static bool ram_f32(const ggml_tensor * t, int cols, int rows = 1) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == cols &&
           t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1;
}

static bool ram_scale(const ggml_tensor * t, int cols, float scale) {
    return ram_f32(t, cols) && ram_f32(t->src[0], cols) &&
           ggml_get_op_params_f32(t, 0) == scale && ggml_get_op_params_f32(t, 1) == 0.0f;
}

static int ram_try_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    static const bool disabled = ram_hc_env("RAM_DISABLE_HC");
    static const bool stats = ram_hc_stats::enabled(disabled);
    if (disabled) return 0;
    auto ** n = graph->nodes + i;
    if (n[0]->op == GGML_OP_UNARY && ggml_get_unary_op(n[0]) == GGML_UNARY_OP_SIGMOID &&
            ggml_can_fuse_subgraph(graph, i, {GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST}, {i+2}) &&
            ggml_check_edges(graph, i, {{1,0,0}, {2,2,1}})) {
        const auto * post = n[2];
        const int out = i+2;
        if (!post->src[3] && ram_f32(post, 2048, 4) && ram_f32(post->src[0], 2048) &&
                ram_f32(post->src[1], 2048, 4) && ram_f32(n[0]->src[0], 4) && ram_scale(n[1], 4, 2.0f) &&
                ggml_cuda_check_fusion_memory_ranges(graph, i, 3, &out, 1)) {
            ggml_cuda_kernel_launch(ram_hc_post, {dim3(32),dim3(256),0,ctx.stream()},
                (const float *) post->src[0]->data, (const float *) post->src[1]->data,
                (const float *) n[0]->src[0]->data, (float *) post->data);
            if (stats) ram_hc_stats::get().record_post(post->ne[2]);
            return 2;
        }
    }
    if (n[0]->op == GGML_OP_SCALE && ram_scale(n[0], 260, 0.25f) &&
            ggml_can_fuse_subgraph(graph, i, {GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT}, {i,i+3}) &&
            ggml_check_edges(graph, i, {{1,0,0}, {2,0,1}, {3,1,2}})) {
        const auto * w = n[3]->src[0];
        if (n[1]->data == n[0]->data && ram_f32(n[1], 256) &&
                ggml_get_unary_op(n[2]) == GGML_UNARY_OP_SILU && ram_f32(n[2], 256) && ram_f32(n[3], 8192) &&
                w->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(w) && ggml_is_matrix(w) &&
                w->ne[0] == 256 && w->ne[1] == 8192 && w->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device) &&
                !ggml_get_src_scale(n[3], 0) && ggml_cuda_should_fuse_mul_mat_vec_q(n[3])) {
            ggml_cuda_pool_alloc<block_q8_1> y(ctx.pool(), 8);
            ggml_cuda_kernel_launch(ram_hc_prepare, {dim3(1),dim3(260),0,ctx.stream()},
                (const float *) n[0]->src[0]->data, (float *) n[0]->data, y.get());
            ggml_cuda_kernel_launch(ram_hc_up, {dim3(2048),dim3(128),0,ctx.stream()},
                w->data, y.get(), (float *) n[3]->data);
            if (stats) ram_hc_stats::get().record_up(n[3]->ne[1]);
            return 3;
        }
    }
    return 0;
}
