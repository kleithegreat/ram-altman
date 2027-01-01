// Link with ggml-cuda and ggml-base. Use bench/cupti_timeline.cpp for individual kernel times.
#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int channels = 24*(128 + 3*(128 + 64));
constexpr int slice = 1024;
constexpr size_t stride = channels*sizeof(float);

struct test_graph {
    ggml_context * ctx = ggml_init({ggml_graph_overhead() + 256*1024, nullptr, true});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, channels);
    ggml_tensor * prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, channels);
    ggml_tensor * x;
    ggml_tensor * mixed;
    ggml_backend_buffer_t buffer;

    test_graph(ggml_backend_t gpu, int t, bool fast) {
        mixed = x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, t);
        auto rows = [&](int i, int n) { return ggml_view_2d(ctx, mixed, channels, n, stride, i*stride); };
        auto direct = [&](int i, int n) {
            auto * hist = i ? ggml_transpose(ctx, rows(i - 3, 3)) : prev;
            ggml_tensor * args[] = { rows(i, n), w, hist };
            auto * op = ggml_custom_4d(ctx, GGML_TYPE_F32, channels, n, 1, 1, args, 3, nullptr,
                    GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_nemochonk_ssm_conv"));
            GGML_ASSERT(ggml_backend_supports_op(gpu, op) == (n >= 32));
            return op;
        };
        if (t <= slice && (!fast || t < 32)) {
            if (fast) {
                direct(0, t);
            }
            auto * in = ggml_concat(ctx, prev, ggml_transpose(ctx, x), 0);
            auto * tail = ggml_view_2d(ctx, in, 3, channels, in->nb[1], t*sizeof(float));
            ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, prev));
            mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, in, w));
            ggml_build_forward_expand(graph, mixed);
        } else {
            auto * tail = ggml_cont(ctx, ggml_transpose(ctx, rows(t - 3, 3)));
            ggml_build_forward_expand(graph, tail);
            for (int i = (t - 1)/slice*slice; i >= 0; i -= slice) {
                const int n = std::min(slice, t - i);
                ggml_tensor * out;
                if (fast && n >= 32) {
                    out = direct(i, n);
                } else {
                    auto * in = i ? ggml_cont(ctx, ggml_transpose(ctx, rows(i - 3, n + 3))) :
                        ggml_concat(ctx, prev, ggml_transpose(ctx, rows(0, n)), 0);
                    out = ggml_silu(ctx, ggml_ssm_conv(ctx, in, w));
                }
                mixed = t <= slice ? out : ggml_set_2d_inplace(ctx, mixed, out, stride, i*stride);
                ggml_build_forward_expand(graph, mixed);
            }
            ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, prev));
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buffer);
    }

    ~test_graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    double run(ggml_backend_t gpu) {
        const auto start = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
};

static void fill(ggml_tensor * a, ggml_tensor * b, unsigned seed) {
    std::vector<float> data(ggml_nelements(a));
    for (float & v : data) {
        seed = 1664525u*seed + 1013904223u;
        v = int32_t(seed)*0x1p-30f;
    }
    for (auto * t : {a, b}) {
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
}

static size_t diff(ggml_tensor * a, ggml_tensor * b) {
    GGML_ASSERT(ggml_are_same_shape(a, b));
    std::vector<float> x(ggml_nelements(a)), y(x.size());
    ggml_backend_tensor_get(a, x.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_get(b, y.data(), 0, ggml_nbytes(b));
    GGML_ASSERT(std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }));
    GGML_ASSERT(std::any_of(x.begin(), x.end(), [](float v) { return v != 0; }));
    if (!std::memcmp(x.data(), y.data(), ggml_nbytes(a))) {
        return 0;
    }
    size_t count = 0;
    for (size_t i = 0; i < ggml_nbytes(a); ++i) {
        count += ((unsigned char *) x.data())[i] != ((unsigned char *) y.data())[i];
    }
    return count;
}

int main() {
    auto * gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    int passed = 0;
    for (int t : {1, 2, 3, 4, 7, 8, 15, 16, 17, 30, 31, 32, 33, 47, 63, 64, 65, 127, 128, 129,
                  255, 256, 511, 512, 513, 1023, 1024, 1025, 1026, 1027, 1055, 1056, 1057, 1536,
                  2047, 2048, 2049, 2079, 2080, 2081, 2560, 3072, 4096, 5120, 6143, 6144}) {
        test_graph ref(gpu, t, false), fast(gpu, t, true);
        fill(ref.x, fast.x, t + 1);
        fill(ref.w, fast.w, t + 2);
        fill(ref.prev, fast.prev, t + 3);
        ref.run(gpu);
        fast.run(gpu);
        const size_t out = diff(ref.mixed, fast.mixed), state = diff(ref.prev, fast.prev);
        std::printf("tokens=%d diff_bytes(out/state)=%zu/%zu\n", t, out, state);
        if (out || state) {
            return 1;
        }
        ++passed;
        if (t == 1024 || t == 6144) {
            std::vector<double> a, b;
            for (int i = 0; i < 60; ++i) {
                const double first = (i%2 ? fast : ref).run(gpu);
                const double second = (i%2 ? ref : fast).run(gpu);
                if (i >= 10) {
                    a.push_back(i%2 ? second : first);
                    b.push_back(i%2 ? first : second);
                }
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            std::printf("tokens=%d paired graph median us %.2f -> %.2f (%.3fx)\n", t, a[25], b[25], a[25]/b[25]);
        }
    }
    std::printf("passed=%d\n", passed);
    ggml_backend_free(gpu);
}
