#include "staging.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

int64_t ram_cache_max_batch = 32;

namespace {

[[noreturn]] void fail(const char * msg) {
    std::fprintf(stderr, "ram_staging: %s\n", msg);
    std::exit(EXIT_FAILURE);
}

const uint64_t capacity = []() -> uint64_t {
    const char * value = std::getenv("RAM_STAGING_MIB");
    if (!value) return 0;
    const auto end = value + std::strlen(value);
    uint64_t mib = 0;
    const auto parsed = std::from_chars(value, end, mib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mib > (SIZE_MAX >> 20))
        fail("invalid RAM_STAGING_MIB");
    return mib << 20;
}();
ggml_backend_t owner = nullptr;
uint8_t * base = nullptr;
uint64_t used = 0;
ram_staging_stats totals{};

uint8_t * ring(ggml_backend_t backend) {
    if (owner == backend) return base;
    if (owner) fail("one cache device is supported");
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (!buft || capacity > ggml_backend_buft_get_max_size(buft)) fail("unsupported staging buffer size or device");
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, capacity);
    // GGML can silently return an ordinary CPU buffer when cudaMallocHost fails.
    if (!buf || !ggml_backend_buffer_is_host(buf) || ggml_backend_buffer_get_type(buf) != buft)
        fail("no pinned host buffer for the cache device");
    owner = backend;
    base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
    totals.capacity = capacity;
    std::fprintf(stderr, "ram_staging: %llu MiB pinned via %s\n",
                 (unsigned long long) (capacity >> 20), ggml_backend_buffer_name(buf));
    return base;
}

}  // namespace

ram_read_stats ram_read_ahead{};

long long disk_reads() {
    std::ifstream io("/proc/self/io");
    std::string key;
    long long value;
    while (io >> key >> value)
        if (key == "read_bytes:") return value;
    throw std::runtime_error("cannot read /proc/self/io");
}

bool ram_read_pressure(long long delta, bool active) {
    return delta >= (4 << 20) || (active && delta > (512 << 10));
}

void ram_advise(const uint8_t * src, size_t bytes) {
    static const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) fail("unknown page size");
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const size_t prefix = addr % page;
    const auto t = std::chrono::steady_clock::now();
    if (madvise(reinterpret_cast<void *>(addr-prefix), bytes+prefix, MADV_WILLNEED) != 0) {
        std::perror("ram_advise MADV_WILLNEED");
        std::exit(EXIT_FAILURE);
    }
    ram_read_ahead.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-t).count();
    ram_read_ahead.calls++;
    ram_read_ahead.bytes += bytes;
}

ram_staging_stats ram_staging_snapshot() { return totals; }

void ram_stage_reset(ggml_backend_t backend, int layer, int64_t tokens) {
    if (owner == backend) used = 0;
    totals.layers++;
    if (ram_read_ahead.adaptive && layer == 0 && tokens == 1) {
        static long long last = disk_reads();
        static unsigned steps = 0;
        if (++steps % 16 == 0) {
            const auto now = disk_reads();
            ram_read_ahead.enabled = ram_read_pressure(now-last, ram_read_ahead.enabled);
            last = now;
        }
    }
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
