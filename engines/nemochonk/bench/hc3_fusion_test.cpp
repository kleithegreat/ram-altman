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
#include <vector>

static constexpr const char * flag = "LLAMA_NEMOCHONK_FAST_HC3";

static void toggle(int mode) {
    GGML_ASSERT((mode ? unsetenv(flag) : setenv(flag, "0", 1)) == 0);
}

struct graph {
    ggml_context * ctx = ggml_init({ggml_graph_overhead() + 256*1024, nullptr, true});
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor *> inputs, markers, outputs;

    ~graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    ggml_tensor * input(int cols, int rows, ggml_type type = GGML_TYPE_F32) {
        auto * t = ggml_new_tensor_2d(ctx, type, cols, rows);
        inputs.push_back(t);
        return t;
    }

    void allocate(ggml_backend_t gpu) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buffer);
        uint32_t seed = 11400;
        for (auto * t : inputs) {
            std::vector<float> data(ggml_nelements(t));
            for (float & x : data) {
                seed = seed*1664525u + 1013904223u;
                x = float(int32_t(seed))*0x1p-30f;
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                std::vector<uint8_t> packed(ggml_nbytes(t));
                GGML_ASSERT(ggml_quantize_chunk(t->type, data.data(), packed.data(), 0, t->ne[1], t->ne[0], nullptr) == packed.size());
                ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
            }
        }
    }
};

static bool compare(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t bytes = a.size()*sizeof(float);
    size_t diff = 0;
    double max_abs = 0, err = 0, norm = 0;
    if (std::memcmp(a.data(), b.data(), bytes)) {
        for (size_t i = 0; i < bytes; ++i) {
            diff += ((const uint8_t *) a.data())[i] != ((const uint8_t *) b.data())[i];
        }
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = double(a[i]) - b[i];
            max_abs = std::max(max_abs, std::abs(d));
            err += d*d;
            norm += double(a[i])*a[i];
        }
    }
    std::printf(" bytes=%zu diff_bytes=%zu max_abs_err=%.17g rel_l2=%.17g", bytes, diff, max_abs, diff ? std::sqrt(err/norm) : 0);
    return diff == 0;
}

enum class test { timed, consumer, retained, inplace, alias, offset, strided, f16, width, no_mul, norm_offset, q8 };

static bool run(bool read, int tokens, test kind, const char * name) {
    const int width = kind == test::width ? 3071 : 3072;
    const int n = width*tokens;
    const bool timed = kind == test::timed;
    const bool fuse = timed || kind == test::offset || kind == test::q8 || (!read && kind == test::width);
    const int copies = timed && tokens <= 7 ? 16 : 1;
    // Independent backends prevent captured graphs from crossing the toggle.
    ggml_backend_t gpu[] = {ggml_backend_cuda_init(0), ggml_backend_cuda_init(0)};
    GGML_ASSERT(gpu[0] && gpu[1]);
    graph g;
    auto * x = g.input(kind == test::strided ? 4 : 3, n + (kind == test::offset));
    if (kind == test::offset || kind == test::strided) {
        x = ggml_view_2d(g.ctx, x, 3, n, x->nb[1], kind == test::offset ? sizeof(float) : 0);
    }
    auto * a = g.input(3, read ? 1 : 3, kind == test::f16 ? GGML_TYPE_F16 : GGML_TYPE_F32);
    auto * w = g.input(read ? width + (kind == test::norm_offset) : 3, 1);
    ggml_tensor * u = nullptr;
    if (kind == test::norm_offset) {
        w = ggml_view_1d(g.ctx, w, width, sizeof(float));
        ggml_build_forward_expand(g.gf, w);
    }
    if (!read) {
        w = ggml_reshape_2d(g.ctx, w, 1, 3);
        u = ggml_reshape_2d(g.ctx, g.input(width, tokens), 1, n);
        ggml_build_forward_expand(g.gf, w);
        ggml_build_forward_expand(g.gf, u);
    }
    for (int i = 0; i < copies; ++i) {
        auto * mm = ggml_mul_mat(g.ctx, a, x);
        g.markers.push_back(mm);
        ggml_tensor * mid;
        ggml_tensor * out;
        if (read) {
            mid = ggml_reshape_2d(g.ctx, mm, width, tokens);
            auto * rms = ggml_rms_norm(g.ctx, mid, 1e-5f);
            out = kind == test::no_mul ? rms : kind == test::inplace ? ggml_mul_inplace(g.ctx, rms, w) : ggml_mul(g.ctx, rms, w);
        } else {
            mid = ggml_mul_mat(g.ctx, w, u);
            g.markers.push_back(mid);
            out = kind == test::inplace ? ggml_add_inplace(g.ctx, mm, mid) : ggml_add(g.ctx, mm, mid);
        }
        ggml_build_forward_expand(g.gf, out);
        g.outputs.push_back(out);
        if (kind == test::retained) {
            ggml_set_output(mid);
        } else if (kind == test::consumer) {
            ggml_build_forward_expand(g.gf, ggml_sqr(g.ctx, mid));
        } else if (kind == test::q8) {
            auto * proj = ggml_mul_mat(g.ctx, g.input(width, 32, GGML_TYPE_Q8_0), out);
            ggml_build_forward_expand(g.gf, proj);
            g.outputs.push_back(proj);
        }
    }
    g.allocate(gpu[0]);
    std::vector<float> original;
    if (kind == test::alias) {
        original.resize(ggml_nelements(x));
        ggml_backend_tensor_get(x, original.data(), 0, ggml_nbytes(x));
        g.outputs[0]->data = x->data;
    }
    bool ok = true;
    std::vector<float> values[2];
    std::vector<uint8_t> q8[2];
    for (int mode : {0, 1}) {
        toggle(mode);
        auto * cpu = kind == test::q8 ? ggml_backend_cpu_init() : nullptr;
        ggml_backend_sched_t sched = nullptr;
        if (cpu) {
            ggml_backend_t backends[] = {gpu[mode], cpu};
            sched = ggml_backend_sched_new(backends, nullptr, 2, 512, false, false);
            GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, g.gf));
        }
        if (timed) {
            GGML_ASSERT(ggml_backend_graph_compute(gpu[mode], g.gf) == GGML_STATUS_SUCCESS);
        }
        for (auto * t : g.markers) {
            ggml_backend_tensor_memset(t, 0xa5, 0, sizeof(uint32_t));
        }
        if (kind == test::alias) {
            ggml_backend_tensor_set(x, original.data(), 0, ggml_nbytes(x));
        } else if (kind != test::inplace) {
            for (auto * t : g.outputs) {
                ggml_backend_tensor_memset(t, mode ? 0xaa : 0x55, 0, ggml_nbytes(t));
            }
        }
        if (sched) {
            auto * scratch = (ggml_tensor *) g.outputs[0]->extra;
            GGML_ASSERT(scratch && scratch->type == GGML_TYPE_I8);
            q8[mode].resize(ggml_row_size(GGML_TYPE_Q8_1, n));
            ggml_backend_tensor_memset(scratch, mode ? 0xaa : 0x55, 0, q8[mode].size());
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(scratch, q8[mode].data(), 0, q8[mode].size());
            g.outputs[0]->extra = nullptr;
            ggml_backend_sched_free(sched);
            ggml_backend_free(cpu);
        } else {
            GGML_ASSERT(ggml_backend_graph_compute(gpu[mode], g.gf) == GGML_STATUS_SUCCESS);
        }
        for (auto * t : g.markers) {
            uint32_t marker;
            ggml_backend_tensor_get(t, &marker, 0, sizeof(marker));
            ok &= (marker == 0xa5a5a5a5u) == (mode && fuse);
        }
        for (auto * t : g.outputs) {
            const auto pos = values[mode].size();
            values[mode].resize(pos + ggml_nelements(t));
            ggml_backend_tensor_get(t, values[mode].data() + pos, 0, ggml_nbytes(t));
        }
    }
    std::printf("%-5s %4d %-16s %s markers=%s", read ? "read" : "write", tokens, name, fuse ? "fuse " : "guard", ok ? "ok" : "FAIL");
    ok &= compare(values[0], values[1]);
    if (kind == test::q8) {
        std::printf(" q8_1=%s", q8[0] == q8[1] ? "equal" : "FAIL");
        ok &= q8[0] == q8[1];
    }
    if (timed && ok) {
        // One short pair of graph replays per sample, alternating order. Include submission and sync.
        double us[2][3];
        for (int pass = 0; pass < 3; ++pass) {
            for (int mode : {pass % 2, 1 - pass % 2}) {
                toggle(mode);
                const auto start = std::chrono::steady_clock::now();
                GGML_ASSERT(ggml_backend_graph_compute(gpu[mode], g.gf) == GGML_STATUS_SUCCESS);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                us[mode][pass] = std::chrono::duration<double, std::micro>(elapsed).count()/copies;
            }
        }
        for (auto & samples : us) {
            std::sort(samples, samples + 3);
        }
        std::printf(" ref_us=%.3f fused_us=%.3f speedup=%.3fx", us[0][1], us[1][1], us[0][1]/us[1][1]);
    }
    std::puts(ok ? " PASS" : " FAIL");
    for (auto * backend : gpu) {
        ggml_backend_free(backend);
    }
    return ok;
}

// Let the scheduler reuse storage for intermediates, including the reshaped update.
static bool check_allocation() {
    toggle(1);
    auto * gpu = ggml_backend_cuda_init(0);
    auto * cpu = ggml_backend_cpu_init();
    graph g;
    auto * x = g.input(3, 3072);
    auto * weights = g.input(3, 1);
    auto * norm = g.input(3072, 1);
    auto * mix = g.input(3, 3);
    g.allocate(gpu);
    for (auto * t : g.inputs) {
        std::vector<float> ones(ggml_nelements(t), 1.0f);
        ggml_backend_tensor_set(t, ones.data(), 0, ggml_nbytes(t));
    }
    auto * streams = ggml_scale(g.ctx, x, 2);
    auto * sum = ggml_mul_mat(g.ctx, weights, streams);
    auto * rms = ggml_rms_norm(g.ctx, ggml_reshape_2d(g.ctx, sum, 3072, 1), 1e-5f);
    auto * read = ggml_mul(g.ctx, rms, norm);
    auto * w = ggml_reshape_2d(g.ctx, weights, 1, 3);
    auto * u = ggml_reshape_2d(g.ctx, read, 1, 3072);
    ggml_build_forward_expand(g.gf, w);
    ggml_build_forward_expand(g.gf, u);
    auto * out = ggml_add(g.ctx, ggml_mul_mat(g.ctx, mix, streams), ggml_mul_mat(g.ctx, w, u));
    ggml_build_forward_expand(g.gf, out);
    ggml_backend_t backends[] = {gpu, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, 512, false, false);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, g.gf));
    auto disjoint = [](ggml_tensor * t, ggml_tensor * d) {
        return uintptr_t(t->data) + ggml_nbytes(t) <= uintptr_t(d->data) ||
               uintptr_t(d->data) + ggml_nbytes(d) <= uintptr_t(t->data);
    };
    bool ok = disjoint(streams, read) && disjoint(streams, out) && disjoint(u, out);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
    std::vector<float> values(ggml_nelements(out));
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
    ok &= std::all_of(values.begin(), values.end(), [](float v) { return std::abs(v - 7.0f) < 1e-6f; });
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    std::printf("scheduler read + write lifetimes %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    unsetenv("GGML_CUDA_DISABLE_GRAPHS");
    unsetenv("GGML_CUDA_DISABLE_FUSION");
    unsetenv("GGML_CUDA_GRAPH_OPT");
    setenv("GGML_CUDA_CONVERT_SCRATCH", "1", 1);
    bool ok = true;
    for (bool read : {true, false}) {
        ok &= run(read, 1, test::consumer, "extra consumer");
        ok &= run(read, 1, test::retained, "retained");
        ok &= run(read, 1, test::inplace, "in-place");
        ok &= run(read, 1, test::alias, "output aliases x");
        ok &= run(read, 1, test::offset, "x +4B");
        ok &= run(read, 1, test::strided, "strided x");
        ok &= run(read, 1, test::f16, "F16 weight");
        ok &= run(read, 1, test::width, "width 3071");
    }
    ok &= run(true, 1, test::no_mul, "null norm");
    ok &= run(true, 1, test::norm_offset, "norm +4B");
    ok &= run(true, 1, test::q8, "MMVQ");
    ok &= check_allocation();
    for (int tokens : {1, 7, 512, 2048, 4096, 6144}) {
        ok &= run(true, tokens, test::timed, "width 3072");
        ok &= run(false, tokens, test::timed, "width 3072");
    }
    return ok ? 0 : 1;
}
