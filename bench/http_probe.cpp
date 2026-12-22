// Single-slot diagnostics for the pinned server, loaded only by the benchmark (docs/decode.md).
#include "llama-batch.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>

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
struct counters {
    long read_ns, sync_ns, upload_ns, map_ns, other_sync_ns;
    size_t reads, bytes;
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
#endif
    routes.clear();
    active = true;
    int32_t rc = fn(ctx, type, batch);
    active = false;
    if (capture && !batch->tokens.empty()) {
        std::string line = "probe: batch " + std::to_string(batch->tokens.front().pos[0]) + " " + routes;
        for (const auto & token : batch->tokens) line += " " + std::to_string(token.id);
        std::fprintf(stderr, "%s\n", line.c_str());
    }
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

void ggml_backend_tensor_set_async(ggml_backend_t b, ggml_tensor * t, const void * data, size_t off, size_t n) {
    static auto fn = next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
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
    std::fprintf(stderr, "probe: sample %d %ld %zu %ld %ld %zu %ld %ld %ld\n", token, elapsed(start),
                 stats.reads, stats.read_ns, stats.sync_ns, stats.bytes, stats.upload_ns, stats.map_ns, stats.other_sync_ns);
#ifdef RAM_CUPTI
    trace::sample();
#endif
    return token;
}
