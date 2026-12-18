#include "staging.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

const uint64_t capacity = [] {
    const char * value = std::getenv("RAM_STAGING_MIB");
    return value ? uint64_t(std::strtoull(value, nullptr, 10)) << 20 : 0;
}();
ggml_backend_t owner = nullptr;
uint8_t * base = nullptr;
uint64_t used = 0;
ram_staging_stats totals{capacity, 0, 0, 0, 0, 0, 0};

[[noreturn]] void fail(const char * msg) {
    std::fprintf(stderr, "ram_staging: %s\n", msg);
    std::abort();
}

uint8_t * ring(ggml_backend_t backend) {
    if (owner == backend) return base;
    if (owner) fail("one cache device is supported");
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    ggml_backend_buffer_t buf = buft ? ggml_backend_buft_alloc_buffer(buft, capacity) : nullptr;
    if (!buf || !ggml_backend_buffer_is_host(buf)) fail("no pinned host buffer for the cache device");
    owner = backend;
    base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
    std::fprintf(stderr, "ram_staging: %llu MiB pinned via %s\n",
                 (unsigned long long) (capacity >> 20), ggml_backend_buft_name(buft));
    return base;
}

}  // namespace

ram_staging_stats ram_staging_snapshot() { return totals; }

void ram_stage_reset(ggml_backend_t backend) {
    if (owner == backend) used = 0;
    totals.layers++;
}

void ram_stage(ggml_backend_t backend, ggml_tensor * dst, const void * src, size_t offset, size_t size) {
    if (capacity == 0) {
        totals.direct_bytes += size;
        totals.copies++;
        ggml_backend_tensor_set_async(backend, dst, src, offset, size);
        return;
    }
    uint8_t * pinned = ring(backend);
    const auto * from = static_cast<const uint8_t *>(src);
    while (size > 0) {
        if (used == capacity) {
            ggml_backend_synchronize(backend);
            used = 0;
            totals.wraps++;
        }
        const size_t piece = std::min<uint64_t>(size, capacity - used);
        const auto t0 = std::chrono::steady_clock::now();
        std::memcpy(pinned + used, from, piece);
        totals.memcpy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        ggml_backend_tensor_set_async(backend, dst, pinned + used, offset, piece);
        used += piece;
        from += piece;
        offset += piece;
        size -= piece;
        totals.staged_bytes += piece;
        totals.copies++;
    }
}
