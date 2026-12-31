// Link against the dev tree's ggml-base, ggml-cpu and ggml-cuda libraries.
#include <ggml-alloc.h>
#include <ggml-cpu.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

static constexpr const char * activation_flag = "LLAMA_NEMOCHONK_FUSE_SOFTCAP_RELU";
static constexpr const char * concat_flag = "LLAMA_NEMOCHONK_CONCAT3";

struct test_graph {
    ggml_context * ctx = ggml_init({ggml_graph_overhead() + 256*1024, nullptr, true});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> mids, outputs;

    ~test_graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    ggml_tensor * input(int width, int rows, int tokens, ggml_type type, int offset) {
        ggml_tensor * t;
        if (offset) {
            auto * data = ggml_new_tensor_1d(ctx, type, int64_t(width)*rows*tokens + offset);
            const size_t stride = ggml_row_size(type, width);
            t = ggml_view_3d(ctx, data, width, rows, tokens, stride, stride*rows, offset*ggml_element_size(data));
            ggml_build_forward_expand(graph, t);
        } else {
            t = ggml_new_tensor_3d(ctx, type, width, rows, tokens);
        }
        inputs.push_back(t);
        return t;
    }

    void add(ggml_tensor * mid, ggml_tensor * out) {
        ggml_build_forward_expand(graph, out);
        mids.push_back(mid);
        outputs.push_back(out);
    }

    void fill(ggml_backend_t gpu) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buffer);
        uint32_t state = 11400;
        for (auto * t : inputs) {
            std::vector<float> data(ggml_nelements(t));
            for (float & x : data) {
                state = state*1664525u + 1013904223u;
                x = float(int32_t(state)) * 0x1p-25f;
            }
            const float edge[] = {1, -0.0f, 0, -1, INFINITY, -INFINITY, NAN, 1e-20f, 1e-40f, -1e30f};
            std::copy_n(edge, std::min(data.size(), std::size(edge)), data.begin());
            if (t->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> bf(data.size());
                ggml_fp32_to_bf16_row(data.data(), bf.data(), data.size());
                ggml_backend_tensor_set(t, bf.data(), 0, ggml_nbytes(t));
            } else {
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

static void toggle(const char * flag, bool enabled) {
    GGML_ASSERT((enabled ? unsetenv(flag) : setenv(flag, "0", 1)) == 0);
}

static bool compare(ggml_backend_t gpu[2], ggml_backend_t cpu, test_graph & g, const char * name,
                    const char * flag, bool expect_fusion, bool time) {
    g.fill(gpu[0]);
    // Separate backend contexts keep the disabled and default CUDA graph captures independent.
    ggml_backend_sched_t sched[2];
    bool ok = true;
    std::vector<uint8_t> ref, result;
    const size_t bytes = ggml_nbytes(g.outputs.front());
    for (int mode : {0, 1}) {
        toggle(flag, mode);
        ggml_backend_t backends[] = {gpu[mode], cpu};
        sched[mode] = ggml_backend_sched_new(backends, nullptr, 2, 512, false, false);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched[mode], g.graph));
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched[mode], g.outputs.front()) == gpu[mode]);
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched[mode], g.graph) == GGML_STATUS_SUCCESS);
        for (auto * mid : g.mids) {
            ggml_backend_tensor_memset(mid, 0xa5, 0, sizeof(uint32_t));
        }
        for (auto * out : g.outputs) {
            ggml_backend_tensor_memset(out, mode ? 0x55 : 0xaa, 0, bytes);
        }
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched[mode], g.graph) == GGML_STATUS_SUCCESS);
        // A skipped intermediate must still contain the marker, even when the output is identical.
        for (auto * mid : g.mids) {
            uint32_t marker;
            ggml_backend_tensor_get(mid, &marker, 0, sizeof(marker));
            if ((marker == 0xa5a5a5a5u) != (mode && expect_fusion)) {
                std::fprintf(stderr, "%s: unexpected intermediate write state (mode=%d)\n", name, mode);
                ok = false;
            }
        }
        auto & values = mode ? result : ref;
        values.resize(bytes*g.outputs.size());
        for (size_t i = 0; i < g.outputs.size(); ++i) {
            ggml_backend_tensor_get(g.outputs[i], values.data() + i*bytes, 0, bytes);
        }
    }
    size_t diff = 0;
    if (std::memcmp(ref.data(), result.data(), ref.size())) {
        for (size_t i = 0; i < ref.size(); ++i) {
            diff += ref[i] != result[i];
        }
    }
    std::printf("%-29s %s bytes=%zu diff_bytes=%zu", name, expect_fusion ? "fuse " : "guard", ref.size(), diff);
    if (time && ok && !diff) {
        const int reps = g.outputs.size() > 1 ? 8 : 1;
        double us[2][3];
        for (int mode : {0, 1}) {
            toggle(flag, mode);
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched[mode], g.graph) == GGML_STATUS_SUCCESS);
        }
        // Alternate order; include graph submission and one synchronization per sample.
        for (int pass = 0; pass < 3; ++pass) {
            for (int mode : {pass % 2, 1 - pass % 2}) {
                toggle(flag, mode);
                auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched[mode], g.graph) == GGML_STATUS_SUCCESS);
                }
                ggml_backend_sched_synchronize(sched[mode]);
                auto elapsed = std::chrono::steady_clock::now() - start;
                us[mode][pass] = std::chrono::duration<double, std::micro>(elapsed).count() / (reps*g.outputs.size());
            }
        }
        for (auto & samples : us) {
            std::sort(std::begin(samples), std::end(samples));
        }
        std::printf(" ref_us=%.3f fused_us=%.3f speedup=%.2fx", us[0][1], us[1][1], us[0][1]/us[1][1]);
    }
    std::puts(ok && !diff ? " PASS" : " FAIL");
    for (auto s : sched) {
        ggml_backend_sched_free(s);
    }
    return ok && !diff;
}

static bool check_projections(ggml_backend_t gpu, ggml_backend_t cpu) {
    test_graph g;
    toggle(concat_flag, true);
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 32, 3);
    ggml_tensor * weights[3];
    const int widths[] = {32, 96, 48};
    for (int i = 0; i < 3; ++i) {
        weights[i] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 32, widths[i]);
    }
    g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, gpu);
    GGML_ASSERT(g.buffer);
    auto fill = [](ggml_tensor * t, float v) {
        std::vector<float> data(ggml_nelements(t), v);
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    };
    fill(x, 1);
    ggml_tensor * proj[3];
    for (int i = 0; i < 3; ++i) {
        fill(weights[i], i + 1);
        proj[i] = ggml_mul_mat(g.ctx, weights[i], x);
        ggml_build_forward_expand(g.graph, proj[i]);
    }
    auto * ab = ggml_concat(g.ctx, proj[0], proj[1], 0);
    auto * out = ggml_concat(g.ctx, ab, proj[2], 0);
    ggml_build_forward_expand(g.graph, out);
    ggml_backend_t backends[] = {gpu, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, 512, false, false);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, g.graph));
    GGML_ASSERT(ggml_graph_node(g.graph, -2) == ab && ggml_graph_node(g.graph, -1) == out);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, out) == gpu);
    const auto dst = uintptr_t(out->data);
    for (auto * p : proj) {
        const auto src = uintptr_t(p->data);
        GGML_ASSERT(src + ggml_nbytes(p) <= dst || dst + ggml_nbytes(out) <= src);
    }
    ggml_backend_tensor_memset(ab, 0xa5, 0, sizeof(uint32_t));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, g.graph) == GGML_STATUS_SUCCESS);
    uint32_t marker;
    ggml_backend_tensor_get(ab, &marker, 0, sizeof(marker));
    std::vector<float> values(ggml_nelements(out));
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
    bool ok = marker == 0xa5a5a5a5u;
    for (size_t i = 0; i < values.size(); ++i) {
        const int col = i % out->ne[0];
        ok &= values[i] == (col < 32 ? 32 : col < 128 ? 64 : 96);
    }
    ggml_backend_sched_free(sched);
    std::printf("scheduler Q/K/V lifetimes     %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    unsetenv("GGML_CUDA_DISABLE_FUSION");
    unsetenv("GGML_CUDA_DISABLE_GRAPHS");
    ggml_backend_t gpu[] = {ggml_backend_cuda_init(0), ggml_backend_cuda_init(0)};
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(gpu[0] && gpu[1] && cpu);
    bool ok = true;
    auto activation = [&](const char * name, int width, int experts, int tokens, bool time = false,
                          int offset = 0, float pre = 1.f/16, float post = 16, float bias = 0,
                          ggml_type type = GGML_TYPE_F32, bool retain = false) {
        test_graph g;
        auto * x = g.input(width, experts, tokens, type, offset);
        for (int i = 0; i < (time && tokens == 1 ? 16 : 1); ++i) {
            auto * y = ggml_tanh(g.ctx, ggml_scale(g.ctx, x, pre));
            auto * mid = ggml_scale_bias(g.ctx, y, post, bias);
            if (retain) {
                ggml_set_output(mid);
            }
            g.add(mid, ggml_sqr(g.ctx, ggml_relu(g.ctx, mid)));
        }
        ok &= compare(gpu, cpu, g, name, activation_flag, !retain && bias == 0 && type == GGML_TYPE_F32, time);
    };
    enum class guard { none, dim1, output, consumer, bf16 };
    auto concat = [&](const char * name, int a, int b, int c, int tokens, bool time = false,
                      int offset = 0, guard skip = guard::none) {
        test_graph g;
        const int dim = skip == guard::dim1;
        const auto type = skip == guard::bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        auto * q = g.input(a, tokens, 1, type, offset);
        auto * k = g.input(b, tokens, 1, type, 0);
        auto * v = g.input(c, tokens, 1, type, 0);
        for (int i = 0; i < (time && tokens == 1 ? 16 : 1); ++i) {
            auto * mid = ggml_concat(g.ctx, q, k, dim);
            g.add(mid, ggml_concat(g.ctx, mid, v, dim));
            if (skip == guard::output) {
                ggml_set_output(mid);
            } else if (skip == guard::consumer) {
                ggml_build_forward_expand(g.graph, ggml_sqr(g.ctx, mid));
            }
        }
        ok &= compare(gpu, cpu, g, name, concat_flag, skip == guard::none, time);
    };
    activation("softcap odd negative scales", 259, 1, 3, false, 0, -0.31f, -7.25f);
    activation("softcap unaligned +4B", 256, 1, 1, false, 1);
    activation("softcap zero scale", 17, 1, 1, false, 0, 0);
    activation("softcap biased", 17, 1, 1, false, 0, 0.5f, 2, 1);
    activation("softcap bf16", 32, 1, 1, false, 0, 0.5f, 2, 0, GGML_TYPE_BF16);
    activation("softcap retained output", 32, 1, 1, false, 0, 0.5f, 2, 0, GGML_TYPE_F32, true);
    concat("concat odd", 31, 7, 13, 5);
    concat("concat unaligned +4B", 32, 96, 48, 1, false, 1);
    concat("concat grid y overflow", 3, 1, 5, 65537);
    concat("concat dim1", 8, 8, 8, 3, false, 0, guard::dim1);
    concat("concat retained output", 8, 8, 8, 1, false, 0, guard::output);
    concat("concat extra consumer", 8, 8, 8, 1, false, 0, guard::consumer);
    concat("concat bf16", 8, 8, 8, 1, false, 0, guard::bf16);
    ok &= check_projections(gpu[1], cpu);
    for (int n : {1, 2048}) {
        std::printf("n_tokens=%d\n", n);
        activation("softcap shared 4096", 4096, 1, n, true);
        activation("softcap dense 12288", 12288, 1, n, true);
        activation("softcap routed 4096x10", 4096, 10, n, true);
        concat("concat 3072+9216+4608", 3072, 9216, 4608, n, true);
    }
    ggml_backend_free(cpu);
    for (auto backend : gpu) {
        ggml_backend_free(backend);
    }
    return ok ? 0 : 1;
}
