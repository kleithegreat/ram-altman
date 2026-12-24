// Preload after probe.so so its counters see the original, unsplit ranges.
#include "llama-batch.h"
#include "bulk_stage.hpp"
#include <dlfcn.h>
#include <optional>

namespace {
thread_local std::optional<bulk_ring> ring;
thread_local bool wide;
thread_local int first, end_pos;

template<class F> F next(const char * name) {
    auto fn = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
    if (!fn) std::abort();
    return fn;
}

void release() {
    if (!ring) return;
    const auto calls = ring->calls, pieces = ring->pieces, bytes = ring->bytes;
    ring.reset();
    std::fprintf(stderr, "probe: pinned %d %d %zu %zu %zu\n", first, end_pos, calls, pieces, bytes);
}
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    static auto fn = next<decltype(&llama_process)>("llama_process");
    const int n = batch->tokens.size();
    wide = n > 32;
    if (!wide) release();
    else {
        const int pos = batch->tokens.front().pos[0];
        if (n > int(llama_n_ubatch(ctx))) bulk_ring::fail();
        if (pos != end_pos) release();
        if (!ring) first = pos;
        end_pos = pos+n;
    }
    const int32_t rc = fn(ctx, type, batch);
    wide = false;
    if (rc) release();
    return rc;
}

void ggml_backend_tensor_set_async(ggml_backend_t b, ggml_tensor * t, const void * data, size_t off, size_t n) {
    static auto fn = next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
    if (!wide || !expert_weight(t) || ggml_backend_dev_type(ggml_backend_get_device(b)) != GGML_BACKEND_DEVICE_TYPE_GPU)
        return fn(b, t, data, off, n);
    if (!ring) ring.emplace(b);
    if (b != ring->owner) bulk_ring::fail();
    ring->send(fn, t, data, off, n);
}
