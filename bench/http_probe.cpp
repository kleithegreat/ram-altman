// Single-slot diagnostics for the pinned server, loaded only by the benchmark (docs/decode.md).
#include "llama-batch.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#ifdef RAM_CUPTI
#include "http_trace.hpp"
#endif

namespace {
using clock_type = std::chrono::steady_clock;
long elapsed(clock_type::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
}

template<class F> F next(const char * name) {
    auto fn = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
    if (!fn) {
        std::fprintf(stderr, "probe: %s\n", dlerror());
        std::abort();
    }
    return fn;
}

const bool capture = std::getenv("RAM_PROBE_LOGITS");
const bool sample_clock = std::getenv("RAM_PROBE_SAMPLE_CLOCK");
const bool bulk = std::getenv("RAM_PROBE_BULK");
const char * pool_path = std::getenv("RAM_PROBE_POOLS");
const char * tie_pick = std::getenv("RAM_POOL_PICK");
const int tie_layer = [] {
    const char * s = std::getenv("RAM_POOL_LAYER");
    if (!s) return 39;
    int layer;
    char extra;
    if (!tie_pick || std::sscanf(s, "%d%c", &layer, &extra) != 1 ||
        layer < 3 || layer > 39 || layer % 4 != 3) std::abort();
    return layer;
}();
const int pool_row = [] {
    if (tie_pick && !pool_path) std::abort();
    if (!pool_path) return 0;
    const char * s = std::getenv("RAM_POOL_ROW");
    const int row = s ? std::stoi(s) : 3848;
    if (!capture || sample_clock || row < 2 || std::getenv("RAM_ASYNC_MOE")) std::abort();
    return row;
}();
int draws = 0;
thread_local int pool_pos = -1;

// Diagnostic counterfactual only: choose one of two exact ties for the final place.
void pick_tie(ggml_tensor * top, const std::vector<float> & scores, int32_t (&ids)[512]) {
    int pick;
    char extra;
    if (std::sscanf(tie_pick, "%d%c", &pick, &extra) != 1 || pick < 0 || size_t(pick) >= scores.size()) std::abort();
    const float cut = scores[pick];
    if (!std::isfinite(cut) || std::count(scores.begin(), scores.end(), cut) != 2 ||
        std::count_if(scores.begin(), scores.end(), [=](float x) { return x > cut; }) != 511) std::abort();
    int slot = -1;
    for (int i = 0; i < 512; ++i) {
        if (ids[i] < 0 || size_t(ids[i]) >= scores.size() || !(scores[ids[i]] >= cut)) std::abort();
        if (scores[ids[i]] == cut) {
            if (slot >= 0) std::abort();
            slot = i;
        }
    }
    if (slot < 0) std::abort();
    std::fprintf(stderr, "probe: pool_pick %d %d %d %d\n", draws, tie_layer, ids[slot], pick);
    ggml_backend_tensor_set(top, &pick, slot*sizeof(int32_t), sizeof(int32_t));
    ggml_backend_tensor_get(top, ids, 0, sizeof(ids));
    if (ids[slot] != pick) std::abort();
}

// Stop before the mask can recycle either allocation; never reuse the full graph's UID.
ggml_status inspect_pools(ggml_backend_t backend, ggml_cgraph * graph, decltype(&ggml_backend_graph_compute_async) submit) {
    int start = 0;
    auto slice = [&](int end) {
        auto view = *graph;
        view.nodes += start;
        view.n_nodes = end - start;
        view.uid = 0;
        start = end;
        return submit(backend, &view);
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        auto * top = graph->nodes[i];
        int layer;
        if (top->op != GGML_OP_TOP_K || std::sscanf(top->name, "indexer_top_k-%d", &layer) != 1) continue;
        auto * score = top->src[0];
        if (!ggml_is_contiguous(top) || !ggml_is_contiguous(score) || ggml_nelements(top) != 512 ||
            top->type != GGML_TYPE_I32 || score->type != GGML_TYPE_F32 || score->ne[0] != ggml_nelements(score) ||
            score->ne[0] <= 512 || score->ne[0] > 1048576) std::abort();
        auto status = slice(i+1);
        if (status != GGML_STATUS_SUCCESS) return status;
        std::vector<float> scores(score->ne[0]);
        int32_t ids[512];
        ggml_backend_tensor_get_async(backend, score, scores.data(), 0, ggml_nbytes(score));
        ggml_backend_tensor_get_async(backend, top, ids, 0, sizeof(ids));
        ggml_backend_synchronize(backend);
        if (tie_pick && draws == pool_row && layer == tie_layer) pick_tie(top, scores, ids);
        static FILE * file = std::fopen(pool_path, "wbx");
        const int32_t header[] = {draws, pool_pos, layer, int32_t(scores.size())};
        if (!file || std::fwrite(header, sizeof(header), 1, file) != 1 ||
            std::fwrite(scores.data(), ggml_nbytes(score), 1, file) != 1 ||
            std::fwrite(ids, sizeof(ids), 1, file) != 1 || std::fflush(file)) std::abort();
    }
    if (!start) return submit(backend, graph);
    return start == graph->n_nodes ? GGML_STATUS_SUCCESS : slice(graph->n_nodes);
}
struct counters {
    long read_ns, sync_ns, upload_ns, map_ns, other_sync_ns;
    size_t reads, bytes;
    size_t bulk_calls, bulk_bytes, slices, padding, pad_only, d2d_calls, d2d_bytes, d2d_slices;
    long bulk_ns;
    bool syncing;
};
thread_local counters stats{};
thread_local bool active = false;
thread_local std::string routes;
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    static auto fn = next<decltype(&llama_process)>("llama_process");
    if (sample_clock) return fn(ctx, type, batch);
    stats = {};
#ifdef RAM_CUPTI
    trace::pending = {};
    const bool prefill = trace::window < trace::targets.size() && !batch->tokens.empty();
    const int pos = prefill ? batch->tokens.front().pos[0] : 0;
    const int n = batch->tokens.size();
    if (prefill) trace::prefill_batch(ctx, pos, n, true);
#endif
    routes.clear();
    active = true;
    if (pool_path && draws >= pool_row-1 && draws <= pool_row+1 && batch->tokens.size() == 1)
        pool_pos = batch->tokens.front().pos[0];
    int32_t rc = fn(ctx, type, batch);
    pool_pos = -1;
    active = false;
#ifdef RAM_CUPTI
    if (prefill && rc) throw std::runtime_error("failed prefill batch");
    if (prefill) trace::prefill_batch(ctx, pos, n, false);
#endif
    if (capture && !batch->tokens.empty()) {
        std::string line = "probe: batch " + std::to_string(batch->tokens.front().pos[0]) + " " + routes;
        for (const auto & token : batch->tokens) line += " " + std::to_string(token.id);
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    if (bulk && batch->tokens.size() > 32)
        std::fprintf(stderr, "probe: bulk %d %zu %zu %zu\n", batch->tokens.front().pos[0], batch->tokens.size(),
                     stats.bulk_calls, stats.bulk_bytes);
    if (bulk && capture && !batch->tokens.empty())
        std::fprintf(stderr, "probe: spans %d %zu %zu %zu %zu %zu %zu %ld %zu %zu %zu %zu\n",
                     batch->tokens.front().pos[0], batch->tokens.size(), stats.bulk_calls, stats.bulk_bytes,
                     stats.slices, stats.padding, stats.pad_only, stats.bulk_ns, stats.d2d_calls, stats.d2d_bytes,
                     stats.d2d_slices, stats.bytes);
    return rc;
}

ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, ggml_cgraph * graph) {
    static auto fn = next<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
    if (active && capture) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            int layer;
            if (node->op != GGML_OP_MUL_MAT_ID || std::sscanf(node->name, "ffn_moe_down-%d", &layer) != 1) continue;
            bool cached = std::strstr(node->src[0]->name, "moe_cache.");
            bool cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
            routes += cpu ? 'C' : cached ? 'L' : 'G';
            routes += std::to_string(layer);
        }
    }
    if (active && pool_pos >= 0) return inspect_pools(backend, graph, fn);
    return fn(backend, graph);
}

void ggml_backend_tensor_get_async(ggml_backend_t b, const ggml_tensor * t, void * data, size_t off, size_t n) {
    static auto fn = next<decltype(&ggml_backend_tensor_get_async)>("ggml_backend_tensor_get_async");
    if (!active || t->type != GGML_TYPE_I32 || n != 8*sizeof(int32_t)) return fn(b, t, data, off, n);
#ifdef RAM_CUPTI
    if (trace::recording) trace::router(b);
#endif
    auto start = clock_type::now();
    fn(b, t, data, off, n);
    stats.read_ns += elapsed(start);
    ++stats.reads;
    stats.syncing = true;
}

void ggml_backend_synchronize(ggml_backend_t b) {
    static auto fn = next<decltype(&ggml_backend_synchronize)>("ggml_backend_synchronize");
    if (!active) return fn(b);
#ifdef RAM_CUPTI
    const auto begin = trace::recording ? profile::timestamp() : 0;
#endif
    auto & ns = stats.syncing ? stats.sync_ns : stats.other_sync_ns;
    stats.syncing = false;
    auto start = clock_type::now();
    fn(b);
    ns += elapsed(start);
#ifdef RAM_CUPTI
    if (trace::recording) trace::pending = {b, begin, profile::timestamp()};
#endif
}

static bool expert_weight(const ggml_tensor * t) {
    return t && std::strstr(t->name, ".ffn_") && std::strstr(t->name, "_exps.weight") &&
           !std::strstr(t->name, "moe_cache.");
}

void ggml_backend_tensor_copy_async(ggml_backend_t src, ggml_backend_t dst, const ggml_tensor * from, ggml_tensor * to) {
    static auto fn = next<decltype(&ggml_backend_tensor_copy_async)>("ggml_backend_tensor_copy_async");
    if (active && bulk && capture && src == dst && expert_weight(to->view_src) &&
        from->view_src && std::strstr(from->view_src->name, "moe_cache.")) {
        ++stats.d2d_calls;
        stats.d2d_bytes += ggml_nbytes(to);
        stats.d2d_slices += to->ne[2];
    }
    fn(src, dst, from, to);
}

void ggml_backend_tensor_set_async(ggml_backend_t b, ggml_tensor * t, const void * data, size_t off, size_t n) {
    static auto fn = next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
    if (active && bulk && expert_weight(t) &&
        ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        ++stats.bulk_calls;
        stats.bulk_bytes += n;
        if (capture) {
            const size_t stride = t->nb[2];
            if (stride <= 512 || off % stride || (n % stride && n % stride != 512)) std::abort();
            stats.slices += n / stride;
            stats.padding += n % stride;
            stats.pad_only += n == 512;
            auto start = clock_type::now();
            fn(b, t, data, off, n);
            stats.bulk_ns += elapsed(start);
            return;
        }
    }
    if (!active || !std::strstr(t->name, "moe_cache.")) return fn(b, t, data, off, n);
    auto start = clock_type::now();
    fn(b, t, data, off, n);
    long ns = elapsed(start);
    if (std::strstr(t->name, "slot_map")) stats.map_ns += ns;
    else {
        stats.upload_ns += ns;
        stats.bytes += n;
    }
}

llama_token common_sampler_sample(struct common_sampler * sampler, llama_context * ctx, int idx, bool grammar_first) {
    static auto fn = next<decltype(&common_sampler_sample)>("_Z21common_sampler_sampleP14common_samplerP13llama_contextib");
    if (sample_clock) {
        if (capture) std::abort();
        const auto token = fn(sampler, ctx, idx, grammar_first);
        std::fprintf(stderr, "probe: draw %d %ld\n", token, elapsed(clock_type::time_point{}));
        return token;
    }
    llama_synchronize(ctx);
    if (capture) {
        static FILE * file = std::fopen(std::getenv("RAM_PROBE_LOGITS"), "wbx");
        const auto n = size_t(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
        auto * logits = llama_get_logits_ith(ctx, idx);
        if (!file || !logits || std::fwrite(logits, sizeof(float), n, file) != n || std::fflush(file)) std::abort();
        std::fprintf(stderr, "probe: logits %zu\n", n);
    }
    auto start = clock_type::now();
    const auto token = fn(sampler, ctx, idx, grammar_first);
    if (pool_path) ++draws;
    std::fprintf(stderr, "probe: sample %d %ld %zu %ld %ld %zu %ld %ld %ld\n", token, elapsed(start),
                 stats.reads, stats.read_ns, stats.sync_ns, stats.bytes, stats.upload_ns, stats.map_ns, stats.other_sync_ns);
#ifdef RAM_CUPTI
    trace::sample();
#endif
    return token;
}
