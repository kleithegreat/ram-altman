// SM86: compare packed Q8_0 prefill with dense MMA and an independent FP32 CPU reference.
#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

constexpr int dim = 256;
constexpr int heads = 16;
constexpr int width = dim*heads;

enum layout { causal, tail, grouped, scattered, extra, empty, mixed };
static const char * names[] = {"causal", "tail", "grouped4", "scattered", "extra", "empty", "mixed"};

static std::vector<int> select_keys(layout kind, int nk, int t) {
    static constexpr int counts[] = {0, 1, 2, 31, 32, 33, 63, 64, 65, 2047, 2049, 2561, 4096};
    int n = 2048;
    switch (kind) {
        case causal: n = 1 + t%nk; break;
        case empty:  n = 0; break;
        case extra:  n = 2560; break;
        case mixed:  n = counts[t%std::size(counts)]; break;
        default: break;
    }
    std::vector<int> keys(n);
    for (int i = 0; i < n; ++i) {
        if (kind == causal) {
            keys[i] = i;
        } else if (kind == tail || (kind == mixed && n == 1)) {
            keys[i] = nk - n + i;
        } else {
            const int g = kind == grouped ? 4 : 1;
            keys[i] = g*((7919*(i/g) + 137*t)%(nk/g)) + i%g;
        }
    }
    return keys;
}

static std::vector<float> fill_cache(ggml_tensor * tensor, std::mt19937 & rng, bool dequantize) {
    std::vector<uint8_t> data(ggml_nbytes(tensor));
    const size_t stride = ggml_type_size(tensor->type);
    for (size_t off = 0; off < data.size(); off += stride) {
        const auto scale = ggml_fp32_to_fp16((1 + rng()%128)/16384.0f);
        std::memcpy(data.data() + off, &scale, sizeof(scale));
        for (size_t j = sizeof(scale); j < stride; j += sizeof(uint32_t)) {
            const uint32_t bits = rng();
            std::memcpy(data.data() + off + j, &bits, sizeof(bits));
        }
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
    std::vector<float> values;
    if (dequantize) {
        values.resize(ggml_nelements(tensor));
        ggml_get_type_traits(tensor->type)->to_float(data.data(), values.data(), values.size());
        if (tensor->ne[0] != dim) {
            for (int i = 1; i < tensor->ne[2]; ++i) {
                std::memmove(values.data() + i*dim, values.data() + i*tensor->ne[0], dim*sizeof(float));
            }
        }
    }
    return values;
}

static void reference(const float * query, const float * k, const float * v, float scale,
                      const std::vector<int> & keys, float * out) {
    if (keys.empty()) {
        std::fill_n(out, width, 0.0f);
        return;
    }
    std::vector<float> scores(keys.size());
    for (int h = 0; h < heads; ++h) {
        const float * q = query + h*dim;
        float peak = -INFINITY;
        for (size_t i = 0; i < keys.size(); ++i) {
            const float * key = k + keys[i]*dim;
            float dot = 0.0f;
            #pragma omp simd reduction(+:dot)
            for (int d = 0; d < dim; ++d) {
                dot += q[d]*key[d];
            }
            scores[i] = scale*dot;
            peak = std::max(peak, scores[i]);
        }
        float * row = out + h*dim;
        std::fill_n(row, dim, 0.0f);
        float sum = 0.0f;
        for (size_t i = 0; i < keys.size(); ++i) {
            const float p = std::exp(scores[i] - peak);
            sum += p;
            const float * value = v + keys[i]*dim;
            #pragma omp simd
            for (int d = 0; d < dim; ++d) {
                row[d] += p*value[d];
            }
        }
        for (int d = 0; d < dim; ++d) {
            row[d] /= sum;
        }
    }
}

static double time_graph(ggml_backend_t backend, ggml_cgraph * graph, int reps) {
    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    const auto start = ggml_time_us();
    for (int i = 0; i < reps; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);
    return (ggml_time_us() - start)/(1000.0*reps);
}

static bool compare(FILE * control, int nk, int nq, layout kind, size_t alloc, double ms,
                    const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v,
                    float scale, const std::vector<float> & sparse) {
    double dense_ms;
    std::vector<float> dense(sparse.size());
    GGML_ASSERT(std::fread(&dense_ms, sizeof(double), 1, control) == 1);
    GGML_ASSERT(std::fread(dense.data(), sizeof(float), dense.size(), control) == dense.size());
    float sr = 0, dr = 0, sd = 0;
    int bad_s = 0, bad_d = 0, bad_r = 0, bad_empty = 0;
    #pragma omp parallel for reduction(max:sr,dr,sd) reduction(+:bad_s,bad_d,bad_r,bad_empty)
    for (int t = 0; t < nq; ++t) {
        const auto keys = select_keys(kind, nk, t);
        float ref[width];
        reference(q.data() + t*width, k.data(), v.data(), scale, keys, ref);
        for (int i = 0; i < width; ++i) {
            const float s = sparse[t*width + i], d = dense[t*width + i], r = ref[i];
            bad_s += !std::isfinite(s);
            bad_d += !std::isfinite(d);
            bad_r += !std::isfinite(r);
            bad_empty += keys.empty() && s != 0.0f;
            sr = std::max(sr, std::abs(s - r));
            dr = std::max(dr, std::abs(d - r));
            sd = std::max(sd, std::abs(s - d));
        }
    }
    const bool ok = !bad_s && !bad_d && !bad_r && !bad_empty && sr < 0.002f && dr < 0.003f && sd < 0.003f;
    std::printf("%s nk=%d nq=%d mask=%s alloc=%zu max_abs_err sparse_fp32=%.9g dense_fp32=%.9g sparse_dense=%.9g "
                "nonfinite_s/d/r=%d/%d/%d empty_nonzero=%d dense_ms=%.6f sparse_ms=%.6f\n",
                ok ? "PASS" : "FAIL", nk, nq, names[kind], alloc, sr, dr, sd,
                bad_s, bad_d, bad_r, bad_empty, dense_ms, ms);
    std::fflush(stdout);
    return ok;
}

static bool run(FILE * control, bool sparse) {
    GGML_ASSERT(setenv("LLAMA_NEMOCHONK_SPARSE_PREFILL", sparse ? "1" : "0", 1) == 0);
    auto * backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    bool ok = true;
    for (int nk : {256, 2048, 4096, 65536, 204800, 524288, 786432}) {
        auto * cache = ggml_init({32768, nullptr, true});
        // Exercise distinct, non-contiguous Q8_0 row strides at 4096.
        const int pad = nk == 4096 ? 32 : 0;
        auto * k = ggml_new_tensor_3d(cache, GGML_TYPE_Q8_0, dim + pad, 1, nk);
        auto * v = ggml_new_tensor_3d(cache, GGML_TYPE_Q8_0, dim + 2*pad, 1, nk);
        auto * kv_buf = ggml_backend_alloc_ctx_tensors(cache, backend);
        GGML_ASSERT(kv_buf);
        std::mt19937 rng(11400);
        const auto keys = fill_cache(k, rng, sparse);
        const auto values = fill_cache(v, rng, sparse);
        for (int nq : {2, 14, 23, 64, 353, 512, 2048}) {
            const bool irregular = nq == 23 || nq == 353;
            if (irregular && nk != 4096 && nk != 786432) {
                continue;
            }
            auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
            auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, irregular ? nq : heads, irregular ? heads : nq);
            auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nk/32, nq);
            const float scale = irregular ? 0.051f : 1.0f/16;
            auto kv_view = [&](ggml_tensor * t) {
                return pad ? ggml_view_3d(ctx, t, dim, nk, 1, t->nb[2], t->nb[3], 0) : ggml_permute(ctx, t, 0, 2, 1, 3);
            };
            auto * out = ggml_flash_attn_ext(ctx, irregular ? q : ggml_permute(ctx, q, 0, 2, 1, 3),
                    kv_view(k), kv_view(v), mask, scale, 0, 0);
            GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
            GGML_ASSERT(ggml_backend_supports_op(backend, out));
            const size_t alloc = ggml_backend_buft_get_alloc_size(buft, out);
            GGML_ASSERT(alloc == ggml_nbytes(out) + (sparse ? 0 : 2*nk*dim*sizeof(ggml_fp16_t)));
            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            GGML_ASSERT(buf && ggml_backend_buft_get_alloc_size(buft, out) == alloc);
            std::vector<float> query(ggml_nelements(q)), result(ggml_nelements(out));
            for (auto & x : query) {
                x = (int(rng()%65536) - 32768)/8192.0f;
            }
            ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
            if (irregular) {
                const auto transposed = query;
                for (int t = 0; t < nq; ++t) {
                    for (int h = 0; h < heads; ++h) {
                        std::copy_n(transposed.data() + (h*nq + t)*dim, dim, query.data() + t*width + h*dim);
                    }
                }
            }
            for (layout kind : {causal, tail, grouped, scattered, extra, empty, mixed}) {
                if (irregular != (kind == mixed) || (kind == causal && nk > 2048) ||
                        (nk <= 2048 && kind != causal && kind != empty)) {
                    continue;
                }
                std::vector<uint32_t> bits(ggml_nelements(mask));
                for (int t = 0; t < nq; ++t) {
                    for (int j : select_keys(kind, nk, t)) {
                        auto & word = bits[t*(nk/32) + j/32];
                        GGML_ASSERT(!(word & (1u << (j%32))));
                        word |= 1u << (j%32);
                    }
                }
                ggml_backend_tensor_set(mask, bits.data(), 0, ggml_nbytes(mask));
                const int reps = sparse || nk < 65536 ? 10 : nq <= 512 ? 3 : 1;
                const double ms = time_graph(backend, graph, reps);
                ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
                if (sparse) {
                    ok &= compare(control, nk, nq, kind, alloc, ms, query, keys, values, scale, result);
                } else {
                    GGML_ASSERT(std::fwrite(&ms, sizeof(ms), 1, control) == 1);
                    GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), control) == result.size());
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(kv_buf);
        ggml_free(cache);
    }
    ggml_backend_free(backend);
    return ok;
}

int main() {
    // Fork before CUDA initialization so allocation and graph capture see a fixed policy per process.
    FILE * control = std::tmpfile();
    GGML_ASSERT(control);
    const pid_t child = fork();
    GGML_ASSERT(child >= 0);
    if (child == 0) {
        return run(control, false) && std::fclose(control) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    int status;
    GGML_ASSERT(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    std::rewind(control);
    const bool ok = run(control, true);
    GGML_ASSERT(std::fgetc(control) == EOF && std::feof(control));
    std::fclose(control);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
