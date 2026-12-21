#include "staging.hpp"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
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
const bool requested = [] {
    const char * value = std::getenv("RAM_ASYNC_MOE");
    if (!value || !std::strcmp(value, "0")) return false;
    if (std::strcmp(value, "1")) fail("RAM_ASYNC_MOE must be 0 or 1");
    return true;
}();
const size_t async_bytes = std::getenv("RAM_STAGING_MIB") ? capacity : (8 << 20);
ggml_backend_t owner = nullptr;
uint8_t * base = nullptr;
uint64_t used = 0;
ram_staging_stats totals{};

struct async_upload {
    ggml_backend_ptr copy;
    ggml_backend_buffer_ptr pinned;
    ggml_backend_event_ptr compute_done, done[2];
    bool busy[2]{};
    int chunk = 0;
    size_t pos = 0;
    bool tried = false;
    ggml_cgraph * split = nullptr;
    int cut = 0;
    decltype(ggml_backend_i::graph_compute) submit = nullptr;
    ggml_backend_event_t copy_done = nullptr;

    ~async_upload() {
        if (copy) ggml_backend_synchronize(copy.get());
    }

    bool init(ggml_backend_dev_t dev) {
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA")) return false;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events || !props.caps.host_buffer) return false;
        auto type = ggml_backend_dev_host_buffer_type(dev);
        if (!type || async_bytes > ggml_backend_buft_get_max_size(type)) return false;
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(type, async_bytes));
        if (!buf || !ggml_backend_buffer_is_host(buf.get()) || ggml_backend_buffer_get_type(buf.get()) != type)
            return false;
        compute_done.reset(ggml_backend_event_new(dev));
        for (auto & event : done) event.reset(ggml_backend_event_new(dev));
        if (!compute_done || !done[0] || !done[1]) return false;
        // Each CUDA backend instance owns a lazy cudaStreamNonBlocking stream on this device.
        copy.reset(ggml_backend_dev_init(dev, nullptr));
        if (!copy) return false;
        pinned = std::move(buf);
        totals.capacity = async_bytes;
        std::fprintf(stderr, "ram_staging: async MoE, %zu MiB pinned via %s\n",
                     async_bytes >> 20, ggml_backend_buffer_name(pinned.get()));
        return true;
    }

    void seal() {
        copy_done = done[chunk].get();
        ggml_backend_event_record(copy_done, copy.get());
        busy[chunk] = true;
        chunk ^= 1;
        pos = 0;
    }

    uint8_t * acquire() {
        if (busy[chunk]) {
            ggml_backend_event_synchronize(done[chunk].get());
            busy[chunk] = false;
        }
        return static_cast<uint8_t *>(ggml_backend_buffer_get_base(pinned.get())) + chunk*(async_bytes/2);
    }
};

thread_local async_upload upload;

// The pinned scheduler submits this split on the copy callback's thread, after all inputs.
ggml_status submit_split(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & u = upload;
    auto submit = u.submit;
    backend->iface.graph_compute = submit;
    const bool expected = graph == u.split;
    u.split = nullptr;
    ggml_status status = GGML_STATUS_SUCCESS;
    if (expected) {
        auto prefix = *graph;
        prefix.n_nodes = u.cut;
        prefix.uid = 0; // Never replay an unsliced CUDA graph under the same first-node key.
        status = submit(backend, &prefix);
    }
    if (u.copy_done) ggml_backend_event_wait(backend, u.copy_done);
    if (status != GGML_STATUS_SUCCESS) return status;
    if (!expected) return submit(backend, graph); // Scheduler eval callbacks may submit smaller views.
    auto routed = *graph;
    routed.nodes += u.cut;
    routed.n_nodes -= u.cut;
    return submit(backend, &routed);
}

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

const bool ram_async_moe = requested && async_bytes != 0;

void ram_order_shared(ggml_cgraph * graph, int start, ggml_tensor * shared) {
    auto ** nodes = ggml_graph_nodes(graph);
    const int end = ggml_graph_n_nodes(graph);
    for (int i = start; i < end; ++i) {
        auto * node = nodes[i];
        if (node->op != GGML_OP_GET_ROWS || !std::string_view(node->src[0]->name).starts_with("moe_cache.slot_map-"))
            continue;
        // build_moe_ffn already expanded the common input before lookup; don't cross any other dependencies.
        ggml_build_forward_expand(graph, shared);
        const int expanded = ggml_graph_n_nodes(graph);
        for (int j = end; j < expanded; ++j) {
            for (auto * src : nodes[j]->src) {
                if (src && std::find(nodes + i + 1, nodes + end, src) != nodes + end) return;
            }
        }
        std::rotate(nodes + i + 1, nodes + end, nodes + expanded);
        return;
    }
}

bool ram_async_begin(ggml_backend_t backend, ggml_cgraph * graph, const ggml_tensor * lookup, bool misses) {
    auto & u = upload;
    if (u.split) fail("previous MoE split not submitted");
    if (graph->n_nodes < 3 || graph->nodes[0] != lookup) return false;
    int cut = 0, i = 1;
    for (; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID) break;
        if (node->op == GGML_OP_MUL && std::string_view(node->name).starts_with("ffn_shexp_gated-")) cut = i+1;
    }
    if (!cut || i == graph->n_nodes) return false;
    const auto dev = ggml_backend_get_device(backend);
    if (!u.tried) {
        u.tried = true;
        if (!u.init(dev)) std::fprintf(stderr, "ram_staging: async MoE unavailable, using direct uploads\n");
    }
    if (!u.copy || ggml_backend_get_device(u.copy.get()) != dev) return false;
    u.split = graph;
    u.cut = cut;
    u.copy_done = nullptr;
    if (misses) {
        ggml_backend_event_record(u.compute_done.get(), backend);
        ggml_backend_event_wait(u.copy.get(), u.compute_done.get());
    }
    return true;
}

void ram_async_end(ggml_backend_t backend) {
    auto & u = upload;
    if (u.pos) u.seal();
    // Slice hits too so a reused CUDA graph has the same two launches regardless of the LRU state.
    u.submit = backend->iface.graph_compute;
    backend->iface.graph_compute = submit_split;
}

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
    const bool async = ram_async_moe && upload.split;
    if (!async && (capacity == 0 || ram_async_moe)) {
        totals.direct_bytes += size;
        totals.copies++;
        ggml_backend_tensor_set_async(backend, dst, src, offset, size);
        return;
    }
    uint8_t * pinned = async ? nullptr : ring(backend);
    const size_t limit = async ? async_bytes/2 : capacity;
    auto & cursor = async ? upload.pos : used;
    auto stream = async ? upload.copy.get() : backend;
    const auto * from = static_cast<const uint8_t *>(src);
    while (size > 0) {
        if (cursor == limit) {
            if (async) upload.seal();
            else {
                ggml_backend_synchronize(backend);
                cursor = 0;
            }
            totals.wraps++;
        }
        if (async) pinned = upload.acquire();
        const size_t piece = std::min(size, limit - cursor);
        const auto t0 = std::chrono::steady_clock::now();
        std::memcpy(pinned + cursor, from, piece);
        totals.memcpy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        ggml_backend_tensor_set_async(stream, dst, pinned + cursor, offset, piece);
        cursor += piece;
        from += piece;
        offset += piece;
        size -= piece;
        totals.staged_bytes += piece;
        totals.copies++;
    }
}
