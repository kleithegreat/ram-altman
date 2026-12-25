// Dump routed projections and argsorts, to compare two CUDA builds byte for byte (docs/nemochonk-tuning.md).
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

static std::mt19937 gen(42);

static std::vector<uint8_t> run(ggml_backend_t be, ggml_context * ctx, ggml_tensor * out, const std::function<void()> & set, int reps) {
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf && ggml_backend_supports_op(be, out));
    set();
    GGML_ASSERT(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS);
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < reps; ++i) {
        ggml_backend_graph_compute_async(be, graph);
    }
    ggml_backend_synchronize(be);
    fprintf(stderr, "%8.2f us  %s %s %lldx%lld -> %lldx%lld\n", double(ggml_time_us() - t0)/reps, ggml_op_name(out->op), ggml_type_name(out->src[0]->type),
        (long long) out->src[0]->ne[0], (long long) out->src[0]->ne[1], (long long) out->ne[0], (long long) out->ne[1]);
    std::vector<uint8_t> res(ggml_nbytes(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// Wide batches round differently in each kernel, so print the error against the CPU instead of dumping them.
static void wide(ggml_backend_t gpu, ggml_type type, int64_t k, int64_t rows, int n_expert, int n_tokens) {
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> f(k*rows), im(k, 1.0f), v(k*n_tokens);
    std::vector<uint8_t> q(ggml_row_size(type, k)*rows);
    std::vector<int32_t> sel(10*n_tokens);
    for (auto & a : f) a = normal(gen);
    for (auto & a : v) a = normal(gen);
    for (int i = 0; i < 10*n_tokens; ++i) sel[i] = (i % 10*7 + i/10*3) % std::max(1, n_expert);
    ggml_quantize_chunk(type, f.data(), q.data(), 0, rows, k, im.data());
    std::vector<uint8_t> res[2];
    for (int i = 0; i < 2; ++i) {
        const ggml_init_params ip = { 1 << 20, nullptr, true };
        auto * ctx = ggml_init(ip);
        auto * w   = ggml_new_tensor_3d(ctx, type, k, rows, std::max(1, n_expert));
        auto * x   = n_expert ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n_tokens) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, n_tokens);
        res[i] = run(i ? cpu : gpu, ctx, n_expert ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x), [&] {
            for (int e = 0; e < std::max(1, n_expert); ++e) {
                std::vector<uint8_t> r(q); std::rotate(r.begin(), r.begin() + (e*37 % rows)*ggml_row_size(type, k), r.end());
                ggml_backend_tensor_set(w, r.data(), e*q.size(), q.size());
            }
            ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
            if (n_expert) ggml_backend_tensor_set(ids, sel.data(), 0, ggml_nbytes(ids));
        }, i ? 1 : 20);
    }
    const auto * a = (const float *) res[0].data(), * b = (const float *) res[1].data();
    double err = 0, sum = 0;
    for (size_t i = 0; i < res[0].size()/sizeof(float); ++i) { err += (a[i] - b[i])*(a[i] - b[i]); sum += b[i]*b[i]; }
    fprintf(stderr, "NMSE %.2e  %s %lldx%lld, %d experts, %d tokens\n", err/sum, ggml_type_name(type), (long long) k, (long long) rows, n_expert, n_tokens);
    GGML_ASSERT(err/sum < 5e-4); // as test-backend-ops
    ggml_backend_free(cpu);
}

int main() {
    auto be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr); // LD_LIBRARY_PATH chooses the build
    GGML_ASSERT(be);
    const ggml_init_params ip = { 1 << 20, nullptr, true };
    std::normal_distribution<float> normal(0, 1);

    for (ggml_type type : { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M, GGML_TYPE_Q2_K }) {
        for (auto [k, rows] : { std::pair(768, 4096), std::pair(768, 4095), std::pair(4096, 768) }) {
            for (int channels : { 1, 10 }) {
                constexpr int n_expert = 64;
                auto * ctx = ggml_init(ip);
                auto * w   = ggml_new_tensor_3d(ctx, type, k, rows, n_expert);
                auto * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, channels, 1);
                auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, 1);
                const auto res = run(be, ctx, ggml_mul_mat_id(ctx, w, x, ids), [&] {
                    std::vector<float> f(k*rows), im(k, 1.0f), v(k*channels);
                    std::vector<uint8_t> q(ggml_nbytes(w)/n_expert);
                    for (auto & a : f) a = normal(gen);
                    ggml_quantize_chunk(type, f.data(), q.data(), 0, rows, k, im.data());
                    for (int e = 0; e < n_expert; ++e) { // rotate the rows, so the experts differ
                        const size_t cut = (e*37 % rows)*ggml_row_size(type, k);
                        std::vector<uint8_t> r(q); std::rotate(r.begin(), r.begin() + cut, r.end());
                        ggml_backend_tensor_set(w, r.data(), e*q.size(), q.size());
                    }
                    for (auto & a : v) a = normal(gen);
                    int32_t sel[10]; for (int i = 0; i < 10; ++i) sel[i] = (i*23 + 5) % n_expert;
                    if (rows == 4095) sel[4] = -1;
                    ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
                    ggml_backend_tensor_set(ids, sel, 0, sizeof(sel));
                }, 200);
                fwrite(res.data(), 1, res.size(), stdout);
            }
        }
    }
    for (ggml_type type : { GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_S }) {
        for (int tokens : { 33, 512 }) {
            wide(be, type, 768, 4096, 16, tokens);
            wide(be, type, 4096, 768, 16, tokens);
            wide(be, type, 3072, 3072, 0, tokens);
            wide(be, type, 768, 100, 0, tokens); // rows that do not fill a tile
        }
    }
    for (auto order : { GGML_SORT_ORDER_DESC, GGML_SORT_ORDER_ASC }) {
        for (auto [n, rows] : { std::pair(512, 1), std::pair(512, 256), std::pair(300, 3), std::pair(1000, 5), std::pair(1, 1) }) {
            for (bool ties : { false, true }) {
                auto * ctx = ggml_init(ip);
                auto * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
                std::vector<float> v(n*rows);
                for (auto & a : v) a = ties ? float(int(gen() % 9) - 4) * 0.5f : normal(gen);
                const auto res = run(be, ctx, ggml_argsort(ctx, x, order), [&] { ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x)); }, 200);
                const auto * p = (const int32_t *) res.data();
                for (int r = 0; r < rows; ++r) {
                    std::vector<char> seen(n);
                    for (int i = 0; i < n; ++i) {
                        const int c = p[r*n + i];
                        GGML_ASSERT(c >= 0 && c < n && !seen[c]);
                        seen[c] = 1;
                        const float d = i ? v[r*n + c] - v[r*n + p[r*n + i - 1]] : 0;
                        GGML_ASSERT(order == GGML_SORT_ORDER_DESC ? d <= 0 : d >= 0);
                    }
                }
                if (!ties) fwrite(res.data(), 1, res.size(), stdout); // the order of equal values may differ
            }
        }
    }
    ggml_backend_free(be);
}
