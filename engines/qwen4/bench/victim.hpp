// One-shot FIFO for evicted IQ3_XXS weight slices, backed by released scratch. See docs/archive/wave5.md.
#pragma once
#include <deque>
#include <unordered_map>

namespace {
struct victim_cache {
    struct saved {
        const void * host;
        size_t offset, bytes;
    };
    size_t credit = 0, capacity = 0, cursor = 0, written = 0, served = 0, hits = 0, received = 0;
    size_t renewable = 0;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_buffer_t banks = nullptr;
    std::deque<saved> fifo;
    std::unordered_map<const void *, saved> resident;
    std::unordered_map<void *, const void *> owners;

    void open(ggml_backend_buffer_t source) {
        auto type = ggml_backend_buffer_get_type(source);
        GGML_ASSERT(!buffer && credit && std::string_view(ggml_backend_buft_name(type)) == "CUDA0");
        GGML_ASSERT(!std::getenv("RAM_STAGING_MIB") && !std::getenv("RAM_ASYNC_MOE"));
        char * last;
        const auto mib = std::strtoul(std::getenv("RAM_VICTIM_MIB"), &last, 10);
        GGML_ASSERT(*last == 0 && mib && mib <= (credit >> 20));
        capacity = mib << 20;
        size_t avail, total;
        ggml_backend_dev_memory(ggml_backend_buft_get_device(type), &avail, &total);
        if (avail >= capacity+(768u<<20)) buffer = ggml_backend_buft_alloc_buffer(type, capacity);
        if (buffer) {
            banks = source;
            if (const char * renew = std::getenv("RAM_VICTIM_RENEW")) {
                GGML_ASSERT(std::string_view(renew) == "1");
                renewable = credit;
            }
            GGML_ASSERT(ggml_backend_buffer_get_size(buffer) == capacity);
            std::fprintf(stderr, "probe: window open %zu\n", processed-1);
            std::fprintf(stderr, "probe: victim open %zu %zu %zu\n", credit, capacity, avail);
        } else {
            std::fprintf(stderr, "probe: victim skipped %zu %zu\n", capacity, avail);
        }
        credit = 0;
    }

    void revoke(const char * reason) {
        credit = 0;
        if (!buffer) return;
        GGML_ASSERT(cudaSetDevice(0) == cudaSuccess);
        check(cuCtxSynchronize());
        auto * old = buffer;
        banks = buffer = nullptr;
        fifo.clear();
        owners.clear();
        resident.clear();
        ggml_backend_buffer_free(old);
        if (std::string_view(reason) == "teardown") std::fprintf(stderr, "probe: window free %zu\n", processed);
        if (std::string_view(reason) == "kv") std::fprintf(stderr, "probe: window free %zu\n", committed);
        renewable = 0;
        std::fprintf(stderr, "probe: victim free %s %zu %zu %zu %zu %zu\n",
                     reason, capacity, written, served, hits, received);
    }

    ggml_tensor slice(ggml_tensor t, size_t offset) const {
        t.buffer = buffer;
        t.data = static_cast<char *>(ggml_backend_buffer_get_base(buffer))+offset;
        return t;
    }

    void save(ggml_backend_t backend, const ggml_tensor & t, const void * host, size_t bytes) {
        if (resident.contains(host)) return;
        GGML_ASSERT(bytes <= capacity);
        const size_t gap = cursor%capacity + bytes > capacity ? capacity-cursor%capacity : 0;
        cursor += gap;
        while (!fifo.empty() && fifo.front().offset + capacity < cursor + bytes) {
            resident.erase(fifo.front().host);
            fifo.pop_front();
        }
        auto dst = slice(t, cursor%capacity);
        ggml_backend_tensor_copy_async(backend, backend, &t, &dst);
        fifo.push_back({host, cursor, bytes});
        resident.emplace(host, fifo.back());
        written += bytes;
        cursor += bytes;
    }

    bool exchange(ggml_backend_t backend, ggml_tensor t, const void * host, size_t offset) {
        const size_t bytes = t.nb[2];
        GGML_ASSERT(!t.view_src && t.ne[3] == 1 && ggml_is_contiguous(&t));
        t.ne[2] = 1;
        t.nb[3] = bytes;
        t.data = static_cast<char *>(t.data)+offset;
        GGML_ASSERT(ggml_nbytes(&t) == bytes);
        auto & old = owners[t.data];
        if (old) save(backend, t, old, bytes);
        old = host;
        auto it = resident.find(host);
        if (it == resident.end()) {
            received += bytes;
            return false;
        }
        GGML_ASSERT(it->second.bytes == bytes);
        auto src = slice(t, it->second.offset%capacity);
        ggml_backend_tensor_copy_async(backend, backend, &src, &t);
        ++hits;
        served += bytes;
        return true;
    }
};

victim_cache victims;
}

extern "C" void ram_scratch_resize(size_t before, size_t after) {
    if (after > before) victims.revoke("scratch");
    else if (trimming) {
        std::fprintf(stderr, "probe: window trim %zu\n", processed-1);
        if (!victims.capacity && std::getenv("RAM_VICTIM_MIB")) victims.credit = before-after;
    }
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, ggml_tensor * t, const void * data, size_t off, size_t n) {
    static auto fn = next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
    if (!victims.credit && !victims.buffer) return fn(backend, t, data, off, n);
    GGML_ASSERT(t);
    std::string_view name = t->name;
    if (!name.starts_with("moe_cache.") || !name.ends_with("_exps.weight"))
        return fn(backend, t, data, off, n);
    GGML_ASSERT(!t->view_src && t->buffer && data && ggml_backend_get_device(backend) ==
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)));
    if (victims.credit) victims.open(t->buffer);
    if (!victims.buffer) return fn(backend, t, data, off, n);
    const size_t stride = t->nb[2];
    GGML_ASSERT(victims.banks == t->buffer && stride && off%stride == 0 && n%stride == 0);
    GGML_ASSERT(off <= ggml_nbytes(t) && n <= ggml_nbytes(t)-off);
    const auto * host = static_cast<const char *>(data);
    size_t pending = 0;
    for (size_t i = 0; i < n; i += stride) {
        if (victims.exchange(backend, *t, host+i, off+i)) {
            if (pending < i) fn(backend, t, host+pending, off+pending, i-pending);
            pending = i+stride;
        }
    }
    if (pending < n) fn(backend, t, host+pending, off+pending, n-pending);
}
