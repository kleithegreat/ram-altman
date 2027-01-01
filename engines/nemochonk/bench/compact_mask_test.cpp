// SM86: compare the original F16 graphs with the compact-mask graphs in one process.
#include "llama-compact-mask.h"

#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int bound = 2048;
static constexpr int offset = 13;

struct comparison {
    ggml_backend_t backend;
    ggml_context * ctx = ggml_init({2*ggml_graph_overhead() + 65536, nullptr, true});
    ggml_cgraph * dense = ggml_new_graph(ctx);
    ggml_cgraph * compact = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    std::mt19937 rng{11400};

    explicit comparison(ggml_backend_t backend) : backend(backend) {}
    ~comparison() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    void allocate(ggml_tensor * ref, ggml_tensor * test) {
        a = ref;
        b = test;
        GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && ggml_are_same_shape(a, b));
        ggml_build_forward_expand(dense, a);
        ggml_build_forward_expand(compact, b);
        for (auto * graph : {dense, compact}) {
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto * node = ggml_graph_node(graph, i);
                if (!ggml_backend_supports_op(backend, node)) {
                    std::fprintf(stderr, "FAIL: unsupported %s (%s)\n", ggml_op_name(node->op), ggml_type_name(node->type));
                    std::exit(EXIT_FAILURE);
                }
            }
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
    }

    void fill(ggml_tensor * t) {
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> values(ggml_nelements(t));
            for (float & v : values) {
                v = (int(rng() % 65536) - 32768)/8192.0f;
            }
            ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
            return;
        }
        GGML_ASSERT(t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0);
        const size_t stride = ggml_type_size(t->type);
        std::vector<uint8_t> data(ggml_nbytes(t));
        for (size_t off = 0; off < data.size(); off += stride) {
            const auto d = ggml_fp32_to_fp16((1 + rng()%16)/(t->type == GGML_TYPE_Q8_0 ? 2048.0f : 128.0f));
            std::memcpy(data.data() + off, &d, sizeof(d));
            for (size_t j = sizeof(d); j < stride; j += sizeof(uint32_t)) {
                const uint32_t bits = rng();
                std::memcpy(data.data() + off + j, &bits, sizeof(bits));
            }
        }
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }

    double time(ggml_cgraph * graph, int reps) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        const auto start = ggml_time_us();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        return double(ggml_time_us() - start)/reps;
    }

    bool run(const char * name, ggml_type type, int nk, int nq, int trial = -1) {
        const int reps = trial >= 0 ? 64 : 1;
        const double ref_us = time(dense, reps);
        const double test_us = time(compact, reps);
        const size_t size = ggml_nbytes(a);
        constexpr size_t chunk = 4*1024*1024;
        std::vector<float> ref(std::min(chunk, size)/4), test(ref.size());
        size_t first = size;
        for (size_t pos = 0; pos < size; pos += chunk) {
            const size_t bytes = std::min(chunk, size - pos);
            ggml_backend_tensor_get(a, ref.data(), pos, bytes);
            ggml_backend_tensor_get(b, test.data(), pos, bytes);
            if (std::memcmp(ref.data(), test.data(), bytes)) {
                const auto * x = reinterpret_cast<const uint8_t *>(ref.data());
                const auto * y = reinterpret_cast<const uint8_t *>(test.data());
                first = pos + (std::mismatch(x, x + bytes, y).first - x);
                std::fprintf(stderr, "first differing byte=%zu (%02x vs %02x)\n", first, x[first-pos], y[first-pos]);
                break;
            }
            for (size_t i = 0; i < bytes/4; ++i) {
                if (!std::isfinite(ref[i]) && !(a->op == GGML_OP_LIGHTNING_INDEXER && ref[i] == -INFINITY)) {
                    std::fprintf(stderr, "unexpected nonfinite result at byte=%zu\n", pos + i*4);
                    first = pos + i*4;
                    break;
                }
            }
            if (first != size) {
                break;
            }
        }
        std::fprintf(stderr, "%s %s %s n_kv=%d n_q=%d trial=%d bytes=%zu dense_us=%.2f compact_us=%.2f\n",
                first == size ? "PASS" : "FAIL", name, ggml_type_name(type), nk, nq, trial, size, ref_us, test_us);
        return first == size;
    }
};

struct causal_inputs {
    ggml_tensor * raw;
    ggml_tensor * cells;
    ggml_tensor * positions;
    ggml_tensor * queries;
    std::vector<int32_t> p, q;

    causal_inputs(ggml_context * ctx, int nk, int nq) :
        raw(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq)),
        cells(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nk)),
        positions(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, offset + nq)),
        queries(ggml_view_1d(ctx, positions, nq, offset*sizeof(int32_t))), p(nk), q(offset + nq, -1) {}

    void fill() {
        const int nk = raw->ne[0], nq = raw->ne[1];
        const auto drop = ggml_fp32_to_fp16(-INFINITY);
        for (int j = 0; j < nk; ++j) {
            p[j] = j%17 == 0 || j%53 == 0 ? -1 : j;
        }
        // Include tiles with long invisible suffixes, scattered holes and < 2048 visible cells.
        constexpr int rows = 16;
        std::vector<ggml_fp16_t> m(size_t(nk)*rows);
        for (int i = 0; i < nq; i += rows) {
            const int n = std::min(rows, nq - i);
            for (int r = 0; r < n; ++r) {
                const int t = i + r;
                const int limit = t < nq/4 + 1 ? 79 + t : int(int64_t(t)*(nk - 1)/std::max(1, nq - 1));
                q[offset + t] = limit;
                for (int j = 0; j < nk; ++j) {
                    m[r*nk + j] = p[j] >= 0 && p[j] <= limit ? 0 : drop;
                }
            }
            ggml_backend_tensor_set(raw, m.data(), i*raw->nb[1], n*raw->nb[1]);
        }
        ggml_backend_tensor_set(cells, p.data(), 0, ggml_nbytes(cells));
        ggml_backend_tensor_set(positions, q.data(), 0, ggml_nbytes(positions));
    }

    bool check_bits(ggml_tensor * packed, const std::vector<int32_t> & ids) const {
        const int nk = raw->ne[0], nq = raw->ne[1];
        const int words = nk/32;
        std::vector<uint32_t> expected(words), bits(ggml_nelements(packed));
        ggml_backend_tensor_get(packed, bits.data(), 0, ggml_nbytes(packed));
        for (int i = 0; i < nq; ++i) {
            std::fill(expected.begin(), expected.end(), 0);
            for (int j = 0; j < (ids.empty() ? nk : bound); ++j) {
                const int cell = ids.empty() ? j : ids[i*bound + j];
                if (cell >= 0 && cell < nk && p[cell] >= 0 && p[cell] <= q[offset + i]) {
                    expected[cell/32] |= 1u << (cell%32);
                }
            }
            for (int j = 0; j < words; ++j) {
                if (expected[j] != bits[i*words + j]) {
                    std::fprintf(stderr, "FAIL packed n_kv=%d n_q=%d row=%d word=%d expected=%08x actual=%08x\n",
                            nk, nq, i, j, expected[j], bits[i*words + j]);
                    return false;
                }
            }
        }
        return true;
    }
};

static bool indexer(ggml_backend_t backend, int nk, int nq) {
    comparison c(backend);
    auto * ctx = c.ctx;
    causal_inputs m(ctx, nk, nq);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, nq);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 128, 1, nk);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nq);
    auto * ref = ggml_lightning_indexer(ctx, q, k, w, m.raw);
    ggml_tensor * test = nullptr;
    for (int i = 0; i < nq;) {
        const int n = llama_compact_mask::slice_width(nq - i, llama_compact_mask::index_slice(nk));
        auto * part = llama_compact_mask::indexer(ctx,
                ggml_view_3d(ctx, q, 128, 4, n, q->nb[1], q->nb[2], i*q->nb[2]), k,
                ggml_view_2d(ctx, w, 4, n, w->nb[1], i*w->nb[1]), m.cells,
                ggml_view_1d(ctx, m.queries, n, i*sizeof(int32_t)));
        test = test ? ggml_concat(ctx, test, part, 1) : part;
        i += n;
    }
    c.allocate(ref, test);
    m.fill();
    c.fill(q);
    c.fill(k);
    c.fill(w);
    return c.run("indexer", k->type, nk, nq);
}

static ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * mask, int max_kv = 0) {
    auto * out = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, k, 0, 2, 1, 3),
            ggml_permute(ctx, v, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    ggml_flash_attn_ext_set_n_kv_max(out, max_kv);
    GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
    return out;
}

static ggml_tensor * sliced_attention(comparison & c, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        const causal_inputs & m, ggml_tensor * picks, bool legacy, bool sparse) {
    auto * ctx = c.ctx;
    auto * dev = ggml_backend_get_device(c.backend);
    const int nq = q->ne[2];
    ggml_tensor * result = nullptr;
    for (int i = 0; i < nq;) {
        const int old = nq > 2048 ? std::min(512, nq - i) : nq;
        const int n = legacy ? old : llama_compact_mask::attention_width(nq, sparse, i);
        if (!sparse || nq > 2048 || nq <= 512) {
            GGML_ASSERT(n == old);
        } else if (!legacy) {
            GGML_ASSERT(n >= 2 && n <= 512);
        }
        auto * query = ggml_view_3d(ctx, q, 256, 16, n, q->nb[1], q->nb[2], i*q->nb[2]);
        auto * pos = ggml_view_1d(ctx, m.queries, n, i*m.queries->nb[0]);
        auto * ids = picks ? ggml_view_2d(ctx, picks, bound, n, picks->nb[1], i*picks->nb[1]) : nullptr;
        auto * packed = llama_compact_mask::pack(ctx, m.cells, pos, ids);
        auto * fa = attention(ctx, query, k, v, packed);
        GGML_ASSERT(ggml_backend_supports_op(c.backend, fa));
        GGML_ASSERT(llama_compact_mask::sparse_prefill(dev, fa) == (sparse && n > 1));
        auto * out = ggml_reshape_2d(ctx, fa, 256*16, n);
        result = result ? ggml_concat(ctx, result, out, 1) : out;
        i += n;
    }
    return result;
}

static bool selection(ggml_backend_t backend, int nk, int nq, ggml_type type = GGML_TYPE_Q8_0, bool slices = false) {
    comparison c(backend);
    auto * ctx = c.ctx;
    causal_inputs m(ctx, nk, nq);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, nq);
    auto * k = ggml_new_tensor_3d(ctx, type, 256, 1, nk);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * picks = nk > bound ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, bound, nq) : nullptr;
    ggml_tensor * packed = nullptr;
    if (slices) {
        const char * value = std::getenv("LLAMA_NEMOCHONK_SPARSE_PREFILL");
        const bool sparse = type == GGML_TYPE_Q8_0 && (!value || std::strcmp(value, "0") != 0);
        c.allocate(sliced_attention(c, q, k, v, m, picks, true, sparse),
                   sliced_attention(c, q, k, v, m, picks, false, sparse));
    } else {
        auto * dense = picks ? ggml_top_k_mask(ctx, m.raw, picks, nullptr, nullptr, nullptr) : m.raw;
        packed = llama_compact_mask::pack(ctx, m.cells, m.queries, picks);
        c.allocate(attention(ctx, q, k, v, dense), attention(ctx, q, k, v, packed, nq == 1 && picks ? bound : 0));
    }
    c.fill(q);
    c.fill(k);
    c.fill(v);
    m.fill();
    std::vector<int32_t> ids;
    if (picks) {
        ids.resize(ggml_nelements(picks));
        for (int i = 0; i < nq; ++i) {
            auto * row = ids.data() + i*bound;
            for (int j = 0; j < bound; ++j) {
                row[j] = (j*7919 + i*137)%nk;
            }
            row[0] = -1;
            row[1] = nk;
            row[2] = 17;
            row[3] = nk - 1;
            row[4] = 1;
            row[5] = 31;
            row[6] = 32;
            row[7] = 32;
        }
        ggml_backend_tensor_set(picks, ids.data(), 0, ggml_nbytes(picks));
    }
    if (slices) {
        return c.run("0039-vs-sliced", type, nk, nq);
    }
    const bool ok = c.run(picks ? "top-k+FA" : "causal+FA", type, nk, nq);
    return m.check_bits(packed, ids) && ok;
}

static bool vec(ggml_backend_t backend, ggml_type type, int nk) {
    comparison c(backend);
    auto * ctx = c.ctx;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, 1);
    auto * k = ggml_new_tensor_3d(ctx, type, 256, 1, nk);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * dense = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, 1);
    auto * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nk/32, 1);
    // A zero bound keeps the SM86 quantized single-query control on dense VEC.
    c.allocate(attention(ctx, q, k, v, dense), attention(ctx, q, k, v, packed, bound));
    c.fill(q);
    c.fill(k);
    c.fill(v);
    bool ok = true;
    for (int trial = 0; trial < 5; ++trial) {
        std::vector<ggml_fp16_t> mask(nk, ggml_fp32_to_fp16(-INFINITY));
        std::vector<uint32_t> bits(nk/32);
        const int count = trial == 0 || trial == 4 ? 1 : bound;
        for (int i = 0; i < count; ++i) {
            int j = nk - 1 - i;
            if (trial == 2) {
                j = int64_t(i)*(nk - 1)/(bound - 1);
            } else if (trial == 3) {
                j = 4*((i/4)*(nk/4 - 1)/(bound/4 - 1)) + i%4;
            } else if (trial == 4) {
                j = 1;
            }
            mask[j] = 0;
            bits[j >> 5] |= 1u << (j & 31);
        }
        ggml_backend_tensor_set(dense, mask.data(), 0, ggml_nbytes(dense));
        ggml_backend_tensor_set(packed, bits.data(), 0, ggml_nbytes(packed));
        ok &= c.run("VEC", type, nk, 1, trial);
    }
    return ok;
}

int main(int argc, char ** argv) {
    for (int g = 1; g <= 512; ++g) {
        const int n = llama_compact_mask::slice_width(g, 256);
        if (llama_compact_mask::slice_width(g, 512) != g ||
                (g <= 256 ? n != g : n%8 || n < 8 || n > 256 || g - n < 8 || g - n > 256)) {
            std::fprintf(stderr, "FAIL indexer split %d -> %d + %d\n", g, n, g - n);
            return EXIT_FAILURE;
        }
    }
    GGML_ASSERT(setenv("LLAMA_NEMOCHONK_SPARSE_VEC", "1", 1) == 0);
    auto * backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    bool ok = true;
    if (argc == 2 && std::strcmp(argv[1], "--slices") == 0) {
        for (int nq : {511, 512, 513, 1023, 1024, 1025, 1535, 1536, 1537, 2047, 2048, 2049}) {
            ok &= selection(backend, 2048, nq, GGML_TYPE_Q8_0, true);
            ok &= selection(backend, 16640, nq, GGML_TYPE_Q8_0, true);
            ok &= selection(backend, 16640, nq, GGML_TYPE_Q4_0, true);
        }
        ggml_backend_free(backend);
        std::fprintf(stderr, "%s: packed attention slice FP32 byte parity\n", ok ? "PASS" : "FAIL");
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    for (int nk : {4096, 8448, 204800, 205056}) {
        for (int nq : {1, 7, 8, 256, 257, 512}) {
            ok &= indexer(backend, nk, nq);
        }
    }
    for (int nk : {4096, 8448, 204800, 524288}) {
        for (int nq : {1, 2, 8, 256, 257, 512, 513, 580, 1023, 1024, 2048}) {
            ok &= selection(backend, nk, nq);
        }
        for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            ok &= vec(backend, type, nk);
        }
    }
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int nq : {1, 8}) {
            ok &= selection(backend, 2048, nq, type);
            ok &= selection(backend, 2304, nq, type);
        }
    }
    ggml_backend_free(backend);
    std::fprintf(stderr, "%s: compact mask FP32 byte parity\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
