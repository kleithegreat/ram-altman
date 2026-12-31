#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <ggml.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static double run_timed(ggml_backend_t backend, ggml_cgraph * graph, int reps) {
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    const auto start = ggml_time_us();
    for (int i = 0; i < reps; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);
    return double(ggml_time_us() - start) / reps;
}

static void fill_rows(std::vector<float> & data, int nrows, int ncols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (int r = 0; r < nrows; ++r) {
        float * row = data.data() + size_t(r) * ncols;
        if (r == 0) {
            for (int c = 0; c < ncols; ++c) {
                row[c] = (c % 7 == 0) ? 0.5f : (c % 11 == 0) ? -0.5f : dist(rng);
            }
            row[0] = -0.0f;
            row[1] = +0.0f;
            row[2] = std::numeric_limits<float>::infinity();
            row[3] = -std::numeric_limits<float>::infinity();
            row[4] = std::numeric_limits<float>::quiet_NaN();
            row[5] = std::numeric_limits<float>::quiet_NaN();
            row[6] = -0.0f;
            row[7] = +0.0f;
            row[510] = 0.5f;
            row[511] = 0.5f;
        } else if (r == 1 && nrows > 1) {
            for (int c = 0; c < ncols; ++c) {
                row[c] = 1.25f;
            }
        } else {
            for (int c = 0; c < ncols; ++c) {
                row[c] = (c % 13 == 0 && r % 3 == 0) ? 0.25f : dist(rng);
            }
        }
    }
}

static bool test_shape(ggml_backend_t backend, int nrows, int ncols) {
    ggml_context * ctx = ggml_init({ 2 * ggml_graph_overhead() + 65536, nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * y = ggml_argsort(ctx, x, GGML_SORT_ORDER_DESC);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::vector<float> host_x(size_t(nrows) * ncols);
    fill_rows(host_x, nrows, ncols, 11400u + uint32_t(nrows));
    ggml_backend_tensor_set(x, host_x.data(), 0, ggml_nbytes(x));

    std::vector<int32_t> out_ref(size_t(nrows) * ncols);
    std::vector<int32_t> out_fast(size_t(nrows) * ncols);

    GGML_ASSERT(setenv("LLAMA_NEMOCHONK_FAST_ROUTER_TOPK", "0", 1) == 0);
    const int reps = nrows <= 16 ? 256 : 16;
    const double ref_us = run_timed(backend, graph, reps);
    ggml_backend_tensor_get(y, out_ref.data(), 0, ggml_nbytes(y));

    GGML_ASSERT(setenv("LLAMA_NEMOCHONK_FAST_ROUTER_TOPK", "1", 1) == 0);
    const double fast_us = run_timed(backend, graph, reps);
    ggml_backend_tensor_get(y, out_fast.data(), 0, ggml_nbytes(y));

    size_t diff_bytes = 0;
    const uint8_t * a = reinterpret_cast<const uint8_t *>(out_ref.data());
    const uint8_t * b = reinterpret_cast<const uint8_t *>(out_fast.data());
    const size_t nbytes = out_ref.size() * sizeof(int32_t);
    for (size_t i = 0; i < nbytes; ++i) {
        diff_bytes += (a[i] != b[i]);
    }
    const bool ok = diff_bytes == 0;
    std::printf("%s nrows=%4d ncols=%d diff_bytes=%zu ref_us=%.3f fast_us=%.3f speedup=%.3fx\n",
                ok ? "PASS" : "FAIL", nrows, ncols, diff_bytes, ref_us, fast_us, ref_us / fast_us);
    if (!ok) {
        int shown = 0;
        for (size_t i = 0; i < out_ref.size() && shown < 10; ++i) {
            if (out_ref[i] != out_fast[i]) {
                std::printf("  mismatch idx=%zu (row=%zu col=%zu): ref=%d fast=%d\n",
                            i, i / ncols, i % ncols, out_ref[i], out_fast[i]);
                ++shown;
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    GGML_ASSERT(setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1) == 0);
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    bool ok = true;
    for (int nrows : { 1, 7, 512, 2048, 4096 }) {
        ok &= test_shape(backend, nrows, 512);
    }
    // Non-512 control should remain identical.
    ok &= test_shape(backend, 7, 256);
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
