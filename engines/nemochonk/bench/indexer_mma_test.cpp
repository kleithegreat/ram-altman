// Save the old library's decode results with --save-decode FILE, then run --check-decode FILE with the new library.
#include "llama-compact-mask.h"

#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

constexpr int top = 2048;

struct inputs {
    int nk, nq;
    bool compact;
    ggml_context * ctx = ggml_init({2*ggml_graph_overhead() + 65536, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * q, * k, * w, * mask, * query_pos;
    std::vector<int32_t> cells, positions;

    inputs(int nk, int nq, bool compact) : nk(nk), nq(nq), compact(compact), cells(nk), positions(nq) {
        q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, nq);
        w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nq);
        const int width = !compact && nk == 259 ? 160 : 128;
        k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, width, 1, nk);
        mask = compact ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nk) : ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq);
        query_pos = compact ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nq) : nullptr;
    }

    ~inputs() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    bool visible(int r, int j) const {
        return cells[j] >= 0 && cells[j] <= positions[r];
    }

    void fill(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buffer);
        std::mt19937 rng(11400 + nk);
        std::vector<uint8_t> data(ggml_nbytes(k));
        for (size_t off = 0; off < data.size(); off += ggml_type_size(k->type)) {
            const auto scale = ggml_fp32_to_fp16((1 + rng()%8192)*1e-6f);
            std::memcpy(data.data() + off, &scale, sizeof(scale));
            for (size_t j = 0; j < 32; j += 4) {
                const uint32_t bits = rng();
                std::memcpy(data.data() + off + 2 + j, &bits, 4);
            }
        }
        ggml_backend_tensor_set(k, data.data(), 0, data.size());
        std::vector<float> queries(ggml_nelements(q)), weights(ggml_nelements(w));
        for (float & v : queries) {
            v = std::uniform_real_distribution<float>(-1, 1)(rng);
        }
        for (int i = 0; i < 4*nq; ++i) {
            weights[i] = std::uniform_real_distribution<float>(0.05f, 0.25f)(rng) * (i%11 == 0 ? -1 : 1);
        }
        ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
        for (int j = 0; j < nk; ++j) {
            cells[j] = j%37 == 0 ? -1 : j%103 == 0 ? -73 : int((int64_t(j)*7919)%nk);
        }
        for (int r = 0; r < nq; ++r) {
            positions[r] = nk - 1 - (nq - 1 - r)*(nk/4)/nq;
        }
        if (compact) {
            ggml_backend_tensor_set(mask, cells.data(), 0, ggml_nbytes(mask));
            ggml_backend_tensor_set(query_pos, positions.data(), 0, ggml_nbytes(query_pos));
        } else {
            const auto drop = ggml_fp32_to_fp16(-INFINITY), bias = ggml_fp32_to_fp16(-0.125f);
            std::vector<ggml_fp16_t> dense(size_t(nk)*nq);
            for (int r = 0; r < nq; ++r) {
                for (int j = 0; j < nk; ++j) {
                    dense[r*nk + j] = !visible(r, j) ? drop : (r + j)%13 == 0 ? bias : 0;
                }
            }
            ggml_backend_tensor_set(mask, dense.data(), 0, ggml_nbytes(mask));
        }
    }
};

struct run {
    ggml_backend_t backend;
    ggml_tensor * scores, * ids;
    ggml_cgraph * graph;

    run(ggml_backend_t backend, inputs & x) : backend(backend) {
        auto * k = x.k;
        if (k->ne[0] != 128) {
            k = ggml_view_3d(x.ctx, k, 128, 1, x.nk, k->nb[1], k->nb[2], 0);
        }
        scores = x.compact ? llama_compact_mask::indexer(x.ctx, x.q, k, x.w, x.mask, x.query_pos)
                           : ggml_lightning_indexer(x.ctx, x.q, k, x.w, x.mask);
        ids = x.nk > top && x.nq > 1 ? ggml_top_k(x.ctx, scores, top) : nullptr;
        graph = ggml_new_graph(x.ctx);
        ggml_build_forward_expand(graph, scores);
        GGML_ASSERT(ggml_backend_supports_op(backend, scores));
        GGML_ASSERT(!ids || ggml_backend_supports_op(backend, ids));
    }

    double time_us(int reps) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        const auto start = ggml_time_us();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        return double(ggml_time_us() - start)/reps;
    }

    std::vector<int32_t> compute() {
        if (ids) {
            ggml_build_forward_expand(graph, ids);
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<int32_t> out;
        if (ids) {
            out.resize(ggml_nelements(ids));
            ggml_backend_tensor_get(ids, out.data(), 0, ggml_nbytes(ids));
            for (auto it = out.begin(); it != out.end(); it += top) {
                std::sort(it, it + top);
                GGML_ASSERT(*it >= 0 && it[top-1] < scores->ne[0]);
                GGML_ASSERT(std::adjacent_find(it, it + top) == it + top);
            }
        }
        return out;
    }
};

static double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

static void mma(bool on) {
    GGML_ASSERT(setenv("LLAMA_NEMOCHONK_MMA_INDEXER", on ? "1" : "0", 1) == 0);
}

// Compare two CUDA libraries using the same synthetic inputs and the production score budget.
static bool prefill_control(ggml_backend_t backend, FILE * file, bool save, int nk, int nq, bool compact) {
    inputs x(nk, nq, compact);
    run test(backend, x);
    x.fill(backend);
    ggml_backend_tensor_memset(test.scores, 0xff, 0, ggml_nbytes(test.scores));
    test.time_us(8);
    double us = 0, old = 0;
    if (nk >= 65536) {
        std::vector<double> samples;
        for (int i = 0; i < 13; ++i) {
            samples.push_back(test.time_us(12));
        }
        us = median(samples);
    }
    if (save) {
        GGML_ASSERT(std::fwrite(&us, sizeof(us), 1, file) == 1);
    } else {
        GGML_ASSERT(std::fread(&old, sizeof(old), 1, file) == 1);
    }
    std::vector<float> a(8*nk), b(8*nk);
    size_t bytes = 0, bad = 0, mask_errors = 0;
    for (int r = 0; r < nq; r += 8) {
        const int count = nk*std::min(8, nq - r);
        const size_t len = count*sizeof(float);
        ggml_backend_tensor_get(test.scores, b.data(), r*test.scores->nb[1], len);
        if (save) {
            GGML_ASSERT(std::fwrite(b.data(), 1, len, file) == len);
        } else {
            GGML_ASSERT(std::fread(a.data(), 1, len, file) == len);
            if (std::memcmp(a.data(), b.data(), len)) {
                for (size_t j = 0; j < len; ++j) {
                    bytes += ((const uint8_t *) a.data())[j] != ((const uint8_t *) b.data())[j];
                }
            }
        }
        for (int row = r; row < std::min(r + 8, nq); ++row) {
            for (int j = 0; j < nk; ++j) {
                const int k = (row - r)*nk + j;
                if (x.visible(row, j)) {
                    bad += !std::isfinite(b[k]);
                } else {
                    mask_errors += b[k] != -INFINITY;
                }
            }
        }
    }
    const bool ok = !bytes && !bad && !mask_errors;
    std::printf("%s prefill %s nk=%d nq=%d diff_bytes=%zu nonfinite=%zu mask_errors=%zu",
                ok ? "PASS" : "FAIL", compact ? "compact" : "f16", nk, nq, bytes, bad, mask_errors);
    if (us > 0) {
        std::printf(" test_ms=%.6f", us/1000);
        if (!save) {
            std::printf(" ref_ms=%.6f speedup=%.3f", old/1000, old/us);
        }
    }
    std::puts("");
    return ok;
}

static bool prefill(ggml_backend_t backend, int nk, int nq, bool compact) {
    inputs x(nk, nq, compact);
    run ref(backend, x), test(backend, x);
    x.fill(backend);
    const char * name = compact ? "compact" : "f16";
    if (nk >= 204800 && (nq == 32 || nq == 64 || nq == 128)) {
        std::vector<double> times[2];
        for (int i = 0; i < 16; ++i) {
            const bool on = (i ^ (i/2)) & 1;
            mma(on);
            const double us = (on ? test : ref).time_us(8);
            if (i >= 2) {
                times[on].push_back(us);
            }
        }
        const double a = median(times[0]), b = median(times[1]);
        std::printf("TIME %s nk=%d nq=%d scalar_ms=%.6f mma_ms=%.6f speedup=%.3f\n", name, nk, nq, a/1000, b/1000, a/b);
    }
    mma(false);
    const auto a = ref.compute();
    mma(true);
    const auto b = test.compute();
    int common = 0, worst = top;
    std::vector<int32_t> intersection(top);
    for (size_t i = 0; i < a.size(); i += top) {
        const int count = std::set_intersection(a.data() + i, a.data() + i + top, b.data() + i, b.data() + i + top,
                                                intersection.data()) - intersection.data();
        common += count;
        worst = std::min(worst, count);
    }
    float peak = 0;
    double err2 = 0, norm2 = 0;
    int bad = 0, mask_errors = 0;
    std::vector<float> s(8*nk), t(8*nk);
    for (int r = 0; r < nq; r += 8) {
        const int count = nk*std::min(8, nq - r);
        ggml_backend_tensor_get(ref.scores, s.data(), r*ref.scores->nb[1], count*sizeof(float));
        ggml_backend_tensor_get(test.scores, t.data(), r*test.scores->nb[1], count*sizeof(float));
        for (int row = r; row < std::min(r + 8, nq); ++row) {
            for (int j = 0; j < nk; ++j) {
                const int i = (row - r)*nk + j;
                if (!x.visible(row, j)) {
                    mask_errors += s[i] != -INFINITY || t[i] != -INFINITY;
                    continue;
                }
                bad += !std::isfinite(s[i]) || !std::isfinite(t[i]);
                const float diff = std::abs(s[i] - t[i]);
                peak = std::max(peak, diff);
                err2 += double(diff)*diff;
                norm2 += double(s[i])*s[i];
            }
        }
    }
    const double rel = std::sqrt(err2/norm2);
    // Identical results on these non-half queries indicate that the MMA dispatch was skipped.
    const bool ok = !bad && !mask_errors && peak < 0.01f && rel < 0.001 && rel > 0 && worst >= 0.99*top;
    std::printf("%s %s nk=%d nq=%d nonfinite=%d mask_errors=%d max_abs_err=%.9g rel_l2=%.9g ",
                ok ? "PASS" : "FAIL", name, nk, nq, bad, mask_errors, peak, rel);
    if (a.empty()) {
        std::puts("top2048=n/a");
    } else {
        std::printf("top2048=%.6f%% common=%d/%zu worst=%.6f%%\n", 100.0*common/a.size(), common, a.size(), 100.0*worst/top);
    }
    return ok;
}

static bool decode(ggml_backend_t backend, FILE * file, bool save) {
    bool ok = true;
    for (int nk : {259, 204800, 524288, 786432}) {
        for (bool compact : {true, false}) {
            inputs x(nk, 1, compact);
            run d(backend, x);
            x.fill(backend);
            std::vector<double> times;
            d.time_us(128);
            for (int i = 0; i < 9; ++i) {
                times.push_back(d.time_us(128));
            }
            const double us = median(times);
            std::vector<float> s(nk), t(nk);
            ggml_backend_tensor_get(d.scores, t.data(), 0, ggml_nbytes(d.scores));
            if (save) {
                GGML_ASSERT(std::fwrite(&us, sizeof(us), 1, file) == 1);
                GGML_ASSERT(std::fwrite(t.data(), sizeof(float), nk, file) == size_t(nk));
                continue;
            }
            double old;
            GGML_ASSERT(std::fread(&old, sizeof(old), 1, file) == 1);
            GGML_ASSERT(std::fread(s.data(), sizeof(float), nk, file) == size_t(nk));
            int bad = 0, bytes = 0;
            float peak = 0;
            for (int j = 0; j < nk; ++j) {
                if (x.visible(0, j)) {
                    bad += !std::isfinite(s[j]) || !std::isfinite(t[j]);
                    peak = std::max(peak, std::abs(s[j] - t[j]));
                } else {
                    bad += s[j] != -INFINITY || t[j] != -INFINITY;
                }
            }
            for (size_t j = 0; j < ggml_nbytes(d.scores); ++j) {
                bytes += ((const uint8_t *) s.data())[j] != ((const uint8_t *) t.data())[j];
            }
            const bool pass = !bad && peak <= 1e-6f;
            ok &= pass;
            std::printf("%s decode %s nk=%d bad=%d diff_bytes=%d max_abs_err=%.9g ref_us=%.3f test_us=%.3f "
                        "ref_GB/s=%.2f test_GB/s=%.2f speedup=%.3f\n", pass ? "PASS" : "FAIL", compact ? "compact" : "f16",
                        nk, bad, bytes, peak, old, us, nk*0.136/old, nk*0.136/us, old/us);
        }
    }
    return ok;
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    GGML_ASSERT(setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1) == 0);
    const bool save = argc == 3 && !std::strcmp(argv[1], "--save-decode");
    const bool check = argc == 3 && !std::strcmp(argv[1], "--check-decode");
    const bool prefill_only = argc == 2 && !std::strcmp(argv[1], "--prefill");
    const bool save_prefill = argc == 3 && !std::strcmp(argv[1], "--save-prefill");
    const bool check_prefill = argc == 3 && !std::strcmp(argv[1], "--check-prefill");
    if (argc != 1 && !save && !check && !prefill_only && !save_prefill && !check_prefill) {
        std::fprintf(stderr, "usage: %s [--prefill | --save-prefill FILE | --check-prefill FILE | --save-decode FILE | --check-decode FILE]\n", argv[0]);
        return 2;
    }
    FILE * file = nullptr;
    if (save || check || save_prefill || check_prefill) {
        file = std::fopen(argv[2], save || save_prefill ? "wb" : "rb");
        GGML_ASSERT(file);
    } else if (!prefill_only) {
        // FAST_INDEXER is latched on the first dispatch, so run the vector control before initializing CUDA here.
        file = std::tmpfile();
        GGML_ASSERT(file);
        const pid_t pid = fork();
        GGML_ASSERT(pid >= 0);
        if (!pid) {
            GGML_ASSERT(setenv("LLAMA_NEMOCHONK_FAST_INDEXER", "0", 1) == 0);
            auto * backend = ggml_backend_cuda_init(0);
            GGML_ASSERT(backend && decode(backend, file, true));
            ggml_backend_free(backend);
            GGML_ASSERT(std::fclose(file) == 0);
            _exit(0);
        }
        int status;
        GGML_ASSERT(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        std::rewind(file);
    }
    GGML_ASSERT(setenv("LLAMA_NEMOCHONK_FAST_INDEXER", "1", 1) == 0);
    auto * backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    bool ok = true;
    if (save_prefill || check_prefill) {
        for (int nq : {4, 7, 8, 14, 16, 17, 31, 33}) {
            for (bool compact : {true, false}) {
                ok &= prefill_control(backend, file, save_prefill, 259, nq, compact);
            }
        }
        for (int nk : {65536, 131072, 204800, 393216, 524288, 786432, 851968, 917504}) {
            ok &= prefill_control(backend, file, save_prefill, nk, llama_compact_mask::index_slice(nk), true);
        }
    } else if (file) {
        std::printf("decode control=%s\n", save ? "saving FAST=1" : check ? argv[2] : "FAST=0");
        ok &= decode(backend, file, save);
    }
    if (file) {
        GGML_ASSERT(std::fclose(file) == 0);
    }
    if (!save && !check && !save_prefill && !check_prefill) {
        for (int nk : {256, 259, 4096, 65536, 204800, 524288, 786432, 851968, 917504}) {
            for (int nq : {4, 7, 8, 14, 32, 64, 128, 256}) {
                if (nk == 259 && nq != 7 && nq != 14) {
                    continue;
                }
                for (bool compact : {true, false}) {
                    ok &= prefill(backend, nk, nq, compact);
                }
            }
        }
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
