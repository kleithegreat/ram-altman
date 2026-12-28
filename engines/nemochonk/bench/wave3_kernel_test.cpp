// Compare stdout from separate processes with the corresponding Wave 3 toggle set to 0 and 1.
#include "llama-compact-mask.h"

#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static constexpr int bound = 2048;
static constexpr int lengths[] = {4096, 8448, 204800, 524288, 655360, 786432};

template<typename T>
static void emit(const std::vector<T> & data) {
    GGML_ASSERT(std::fwrite(data.data(), sizeof(T), data.size(), stdout) == data.size());
}

struct fixture {
    ggml_backend_t backend;
    ggml_context * ctx = ggml_init({2*ggml_graph_overhead() + 65536, nullptr, true});
    ggml_backend_buffer_t buf = nullptr;
    std::mt19937 rng{11400};

    explicit fixture(ggml_backend_t backend) : backend(backend) {}
    ~fixture() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_cgraph * graph(ggml_tensor * out) {
        auto * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, out);
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            GGML_ASSERT(ggml_backend_supports_op(backend, ggml_graph_node(g, i)));
        }
        return g;
    }

    void allocate() {
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
    }

    void fill(ggml_tensor * t) {
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> values(ggml_nelements(t));
            for (auto & x : values) {
                x = (int(rng() % 65536) - 32768)/8191.0f;
            }
            ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
            return;
        }
        GGML_ASSERT(t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0);
        const size_t stride = ggml_type_size(t->type);
        std::vector<uint8_t> data(ggml_nbytes(t));
        for (size_t off = 0; off < data.size(); off += stride) {
            const auto d = ggml_fp32_to_fp16((1 + rng()%1024)/(t->type == GGML_TYPE_Q8_0 ? 131072.0f : 8192.0f));
            std::memcpy(data.data() + off, &d, sizeof(d));
            for (size_t j = sizeof(d); j < stride; j += sizeof(uint32_t)) {
                const uint32_t bits = rng();
                std::memcpy(data.data() + off + j, &bits, sizeof(bits));
            }
        }
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }

    template<typename T>
    std::vector<T> run(ggml_cgraph * g, ggml_tensor * out, const char * mode, int n, const char * layout) {
        constexpr int reps = 64;
        for (int i = 0; i < 3; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        }
        const auto start = ggml_time_us();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const double us = double(ggml_time_us() - start)/reps;
        std::fprintf(stderr, "%s n=%d layout=%s us=%.2f\n", mode, n, layout, us);
        std::vector<T> result(ggml_nelements(out));
        GGML_ASSERT(ggml_nbytes(out) == result.size()*sizeof(T));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        return result;
    }
};

static void indexer(ggml_backend_t backend, int n) {
    fixture f(backend);
    auto * q = ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, 128, 4, 1);
    auto * k = ggml_new_tensor_3d(f.ctx, GGML_TYPE_Q8_0, 128, 1, n);
    auto * w = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 4, 1);
    auto * cells = ggml_new_tensor_1d(f.ctx, GGML_TYPE_I32, n);
    auto * query = ggml_new_tensor_1d(f.ctx, GGML_TYPE_I32, 1);
    auto * mask = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F16, n, 1);
    auto * compact = llama_compact_mask::indexer(f.ctx, q, k, w, cells, query);
    auto * dense = ggml_lightning_indexer(f.ctx, q, k, w, mask);
    auto * gc = f.graph(compact);
    auto * gd = f.graph(dense);
    f.allocate();
    f.fill(q);
    f.fill(w);
    f.fill(k);

    const int32_t limit = 3*n/4 + 1;
    std::vector<int32_t> pos(n);
    std::vector<ggml_fp16_t> bias(n);
    for (int i = 0; i < n; ++i) {
        pos[i] = i%17 == 0 || i%53 == 0 ? -1 : i;
        const bool visible = pos[i] >= 0 && pos[i] <= limit;
        bias[i] = ggml_fp32_to_fp16(visible ? -(i%13)*0.25f : -INFINITY);
    }
    ggml_backend_tensor_set(cells, pos.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_set(query, &limit, 0, sizeof(limit));
    ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    auto a = f.run<float>(gc, compact, "indexer", n, "compact");
    auto b = f.run<float>(gd, dense, "indexer", n, "f16");
    for (int i = 0; i < n; ++i) {
        if (pos[i] >= 0 && pos[i] <= limit) {
            GGML_ASSERT(std::isfinite(a[i]) && b[i] == a[i] - (i%13)*0.25f);
        } else {
            GGML_ASSERT(a[i] == -INFINITY && b[i] == -INFINITY);
        }
    }
    emit(a);
    emit(b);
}

static void topk(ggml_backend_t backend, int n) {
    fixture f(backend);
    auto * src = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, n, 1);
    auto * out = ggml_top_k(f.ctx, src, bound);
    auto * g = f.graph(out);
    f.allocate();
    const char * layouts[] = {"unique", "cutoff-ties", "infinite-fill"};
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> scores(n);
        if (trial == 0) {
            for (int i = 0; i < n; ++i) {
                scores[i] = float(i - n/2)/float(n + 1);
            }
            using limits = std::numeric_limits<float>;
            scores[0] = limits::lowest();
            scores[1] = limits::max();
            scores[2] = -limits::denorm_min();
            scores[3] = limits::denorm_min();
            scores[4] = -limits::min();
            scores[5] = limits::min();
        } else if (trial == 1) {
            // The cutoff and its neighbors share both high radix digits.
            constexpr float cutoff = 1.2345f;
            std::fill(scores.begin(), scores.end(), std::nextafter(cutoff, -INFINITY));
            std::fill_n(scores.begin(), bound - 250, std::nextafter(cutoff, INFINITY));
            std::fill_n(scores.begin() + bound - 250, 500, cutoff);
        } else {
            std::fill(scores.begin(), scores.end(), -INFINITY);
            std::iota(scores.begin(), scores.begin() + 997, -500.0f);
        }
        std::shuffle(scores.begin(), scores.end(), f.rng);
        ggml_backend_tensor_set(src, scores.data(), 0, ggml_nbytes(src));
        auto ids = f.run<int32_t>(g, out, "topk", n, layouts[trial]);
        std::sort(ids.begin(), ids.end());
        std::vector<int32_t> expected(n);
        std::iota(expected.begin(), expected.end(), 0);
        std::partial_sort(expected.begin(), expected.begin() + bound, expected.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        expected.resize(bound);
        std::sort(expected.begin(), expected.end());
        GGML_ASSERT(ids == expected);
        emit(ids);
    }
}

static void vec(ggml_backend_t backend, ggml_type type, int n) {
    fixture f(backend);
    auto * q = ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, 256, 16, 1);
    auto * k = ggml_new_tensor_3d(f.ctx, type, 256, 1, n);
    auto * v = ggml_dup_tensor(f.ctx, k);
    auto * mask = ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, n/32, 1);
    auto * out = ggml_flash_attn_ext(f.ctx, ggml_permute(f.ctx, q, 0, 2, 1, 3),
            ggml_permute(f.ctx, k, 0, 2, 1, 3), ggml_permute(f.ctx, v, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    ggml_flash_attn_ext_set_n_kv_max(out, bound);
    GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
    auto * g = f.graph(out);
    f.allocate();
    f.fill(q);
    f.fill(k);
    f.fill(v);

    const char * layouts[] = {"last", "tail", "scattered", "groups-of-four", "lane-one"};
    for (int trial = 0; trial < 5; ++trial) {
        std::vector<uint32_t> bits(n/32);
        const int count = trial == 0 || trial == 4 ? 1 : bound;
        for (int i = 0; i < count; ++i) {
            int row = n - 1 - i;
            if (trial == 2) {
                row = int64_t(i)*(n - 1)/(bound - 1);
            } else if (trial == 3) {
                row = 4*((i/4)*(n/4 - 1)/(bound/4 - 1)) + i%4;
            } else if (trial == 4) {
                row = 1;
            }
            bits[row/32] |= 1u << (row%32);
        }
        ggml_backend_tensor_set(mask, bits.data(), 0, ggml_nbytes(mask));
        auto values = f.run<float>(g, out, ggml_type_name(type), n, layouts[trial]);
        GGML_ASSERT(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }));
        emit(values);
    }
}

int main(int argc, char ** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--mode") ||
            (std::strcmp(argv[2], "indexer") && std::strcmp(argv[2], "topk") && std::strcmp(argv[2], "vec"))) {
        std::fprintf(stderr, "usage: %s --mode indexer|topk|vec\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!std::strcmp(argv[2], "vec")) {
        GGML_ASSERT(setenv("LLAMA_NEMOCHONK_SPARSE_VEC", "1", 1) == 0);
    }
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    if (!std::strcmp(argv[2], "vec")) {
        for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            for (int n : {4096, 204800, 524288, 786432}) {
                vec(backend, type, n);
            }
        }
    } else {
        for (int n : lengths) {
            if (!std::strcmp(argv[2], "indexer")) {
                indexer(backend, n);
            } else {
                topk(backend, n);
            }
        }
    }
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
