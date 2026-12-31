// Link ggml-base, ggml-cuda and cudart; include src/, ggml/{include,src} and the CUDA headers.
#include "llama-compact-mask.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

constexpr int k = 2048;
constexpr const char * flag = "LLAMA_NEMOCHONK_FAST_TOPK";
using indices = std::vector<int32_t>;

enum class distribution { indexer, random, narrow, masked, ties, zeros, empty, sparse_ties };

static void fill(std::vector<float> & data, int n, int rows, distribution d) {
    uint32_t seed = 11400;
    for (int r = 0; r < rows; ++r) {
        const int limit = n*7/8 - rows + r + 1;
        for (int c = 0; c < n; ++c) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            const float u = float(seed >> 8)*0x1p-24f;
            float & x = data[size_t(r)*n + c];
            switch (d) {
                case distribution::indexer: x = c < limit && c%97 ? 1.0f + u : -INFINITY; break;
                case distribution::random:  x = 2*u - 1; break;
                case distribution::narrow:  x = 1.0f + u/256; break;
                case distribution::masked:  x = c < (n > 65539 ? n/8 : 1700) + 32*r && c%13 ? u : -INFINITY; break;
                case distribution::ties:    x = c%103 == 0 ? 3 : (c%3 ? 2 : -1); break;
                case distribution::zeros:   x = c%((r & 1) ? 2 : 64) ? -0.0f : +0.0f; break;
                case distribution::empty:   x = -INFINITY; break;
                case distribution::sparse_ties:
                    x = c%((n + 1999)/2000) == 0 ? 1.0f : (c%373 == 1 ? -1.0f : -INFINITY);
                    break;
            }
        }
    }
}

static uint32_t key(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

static size_t diff(const indices & a, const indices & b) {
    GGML_ASSERT(a.size() == b.size());
    const auto * x = reinterpret_cast<const unsigned char *>(a.data());
    const auto * y = reinterpret_cast<const unsigned char *>(b.data());
    size_t count = 0;
    for (size_t i = 0; i < a.size()*sizeof(int32_t); ++i) {
        count += x[i] != y[i];
    }
    return count;
}

// Check all larger keys and the exact tie suffix against the input. Only normalize the atomic prefix.
static size_t check(const std::vector<float> & data, int n, int rows, indices (&out)[4]) {
    size_t errors = 0;
    for (int r = 0; r < rows; ++r) {
        const float * scores = data.data() + size_t(n)*r;
        const int last = out[0][k*r + k-1];
        GGML_ASSERT(last >= 0 && last < n);
        const uint32_t cutoff = key(scores[last]);
        indices greater, equal;
        for (int c = 0; c < n; ++c) {
            const uint32_t v = key(scores[c]);
            if (v > cutoff) {
                greater.push_back(c);
            } else if (v == cutoff && equal.size() < k) {
                equal.push_back(c);
            }
        }
        GGML_ASSERT(greater.size() < k && greater.size() + equal.size() >= k);
        for (auto & v : out) {
            auto begin = v.begin() + k*r;
            auto split = begin + greater.size();
            std::sort(begin, split);
            GGML_ASSERT(std::equal(begin, split, greater.begin()));
            GGML_ASSERT(std::equal(split, begin + k, equal.begin()));
        }
    }
    for (int i = 1; i < 4; ++i) {
        errors += diff(out[0], out[i]);
    }
    return errors;
}

// Record timing-enabled events on the backend's nonblocking stream.
static double measure(ggml_backend_t gpu, ggml_cgraph * graph) {
    cudaEvent_t start, end;
    GGML_ASSERT(cudaEventCreate(&start) == cudaSuccess);
    GGML_ASSERT(cudaEventCreate(&end) == cudaSuccess);
    ggml_backend_event a{gpu->device, start}, b{gpu->device, end};
    ggml_backend_event_record(&a, gpu);
    GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_event_record(&b, gpu);
    ggml_backend_event_synchronize(&b);
    float ms;
    GGML_ASSERT(cudaEventElapsedTime(&ms, start, end) == cudaSuccess);
    GGML_ASSERT(cudaEventDestroy(start) == cudaSuccess);
    GGML_ASSERT(cudaEventDestroy(end) == cudaSuccess);
    return ms*1000.0;
}

static int64_t free_bytes() {
    size_t free, total;
    ggml_backend_cuda_get_device_memory(0, &free, &total);
    return free;
}

static bool run(ggml_backend_t * gpu, int n, int rows, distribution d, const char * name, bool reverse) {
    auto * ctx = ggml_init({2*ggml_graph_overhead() + 65536, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    ggml_tensor * x;
    if (d == distribution::sparse_ties) {
        auto * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size_t(n)*rows + 1);
        x = ggml_view_2d(ctx, base, n, rows, n*sizeof(float), sizeof(float));
    } else {
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    }
    auto * y = ggml_top_k(ctx, x, k);
    ggml_build_forward_expand(graph, y);
    GGML_ASSERT(ggml_backend_supports_op(gpu[0], y));

    // Keep the consumer out of the timed graph. Pad odd rows only for the bit mask.
    const int padded = (n + 31)/32*32;
    auto * consume = ggml_new_graph(ctx);
    auto * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
    auto * queries = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, rows);
    auto * bits = llama_compact_mask::pack(ctx, cells, queries, ids);
    ggml_build_forward_expand(consume, bits);
    GGML_ASSERT(ggml_backend_supports_op(gpu[0], bits));
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu[0]);
    GGML_ASSERT(buf);
    std::vector<float> data(size_t(n)*rows);
    fill(data, n, rows, d);
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));

    indices out[4];
    auto read = [&](indices & v) {
        v.resize(size_t(k)*rows);
        ggml_backend_tensor_get(y, v.data(), 0, ggml_nbytes(y));
    };
    auto toggle = [](int mode) {
        GGML_ASSERT((mode ? unsetenv(flag) : setenv(flag, "0", 1)) == 0);
    };
    int64_t growth[2];
    double us[2];
    // Separate backends keep CUDA graph capture independent of the other mode.
    for (int m : {0, 1}) {
        toggle(m);
        const auto before = free_bytes();
        GGML_ASSERT(ggml_backend_graph_compute(gpu[m], graph) == GGML_STATUS_SUCCESS);
        growth[m] = before - free_bytes();
        GGML_ASSERT(ggml_backend_graph_compute(gpu[m], graph) == GGML_STATUS_SUCCESS);
        read(out[m]);
    }
    for (int m : {int(reverse), int(!reverse)}) {
        toggle(m);
        ggml_backend_tensor_memset(y, 0xff, 0, ggml_nbytes(y));
        us[m] = measure(gpu[m], graph);
        read(out[2 + m]);
    }
    const size_t ref_self = diff(out[0], out[2]);
    const size_t fast_self = diff(out[1], out[3]);
    const size_t raw = diff(out[2], out[3]);

    indices pos(padded), q(rows, n - 1), masks[2];
    std::iota(pos.begin(), pos.end(), 0);
    ggml_backend_tensor_set(cells, pos.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_set(queries, q.data(), 0, ggml_nbytes(queries));
    for (int m : {0, 1}) {
        ggml_backend_tensor_set(ids, out[2 + m].data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_backend_graph_compute(gpu[m], consume) == GGML_STATUS_SUCCESS);
        masks[m].resize(ggml_nelements(bits));
        ggml_backend_tensor_get(bits, masks[m].data(), 0, ggml_nbytes(bits));
    }
    const size_t mask = diff(masks[0], masks[1]);
    const size_t normalized = check(data, n, rows, out);
    const double kb = ggml_nbytes(x)/1000.0;
    const int scratch = rows*(128 + std::min(64, (n + 1023)/1024)*1024);
    std::printf("%s %d %d %.3f %.3f %.3f %.2f %.2f %zu %zu %zu %zu %zu %d %lld %lld\n",
                name, n, rows, us[0], us[1], us[0]/us[1], kb/us[0], kb/us[1],
                ref_self, fast_self, raw, normalized, mask, scratch, (long long) growth[0], (long long) growth[1]);
    std::fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    GGML_ASSERT(mask == 0 && normalized == 0);
    return raw == 0;
}

int main() {
    ggml_backend_t gpu[] = {ggml_backend_cuda_init(0), ggml_backend_cuda_init(0)};
    GGML_ASSERT(gpu[0] && gpu[1]);
    std::puts("case n_kv n_q ref_us fast_us speedup ref_GB/s fast_GB/s ref_self_bytes fast_self_bytes "
              "diff_bytes normalized_diff_bytes mask_diff_bytes scratch_B ref_free_drop_B fast_free_drop_B");
    int raw_fail = 0, count = 0;
    for (int rows : {1, 32, 64, 128}) {
        for (int n : {4096, 65536, 204800, 524288, 786432, 851968}) {
            raw_fail += !run(gpu, n, rows, distribution::indexer, "indexer", count++ % 2);
        }
        for (auto p : {std::pair{distribution::random, "random"}, {distribution::narrow, "narrow"},
                       {distribution::masked, "masked"}, {distribution::ties, "ties"},
                       {distribution::zeros, "zeros"}, {distribution::empty, "empty"}}) {
            raw_fail += !run(gpu, 65539, rows, p.first, p.second, count++ % 2);
        }
    }
    for (int rows : {1, 32}) {
        raw_fail += !run(gpu, 917504, rows, distribution::random, "random", count++ % 2);
        raw_fail += !run(gpu, 786432, rows, distribution::masked, "masked", count++ % 2);
        raw_fail += !run(gpu, 786432, rows, distribution::sparse_ties, "offset", count++ % 2);
        raw_fail += !run(gpu, 4097, rows, distribution::random, "tail", count++ % 2);
    }
    for (auto g : gpu) {
        ggml_backend_free(g);
    }
    std::printf("cases=%d raw_mismatches=%d membership_ties_masks=PASS\n", count, raw_fail);
    return raw_fail ? 1 : 0;
}
