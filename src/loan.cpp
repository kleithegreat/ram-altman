#include "loan.hpp"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <iterator>

ram_loan ram_scratch_loan;

void ram_loan::bind(ggml_backend_buffer_t buffer, size_t extent) {
    // Revoke before the new graph's inputs are written; they can use a different stream.
    if (arena && (buffer != arena || extent > start)) revoke();
    next = buffer;
    next_extent = extent;
}

void ram_loan::revoke() {
    if (!arena) return;
    if (stream) ggml_backend_synchronize(stream);
    resident.clear();
    pools.clear();
    arena = nullptr;
    start = end = used = limit = 0;
    stats.revoked++;
}

void ram_loan::open() {
    const size_t size = ggml_backend_buffer_get_size(next);
    const size_t first = GGML_PAD(next_extent + margin, align);
    if (first >= size || size-first < least) return;
    arena = next;
    start = first;
    end = size / align * align;
    used = start;
    limit = end;
    stats.capacity = capacity();
    stats.opened++;
}

bool ram_loan::extend() {
    // The last prompt batch can open the loan above a larger graph than decode needs.
    const size_t first = GGML_PAD(next_extent + margin, align);
    if (start < first + margin) return false;
    used = first;
    limit = start;
    start = first;
    stats.capacity = capacity();
    return true;
}

ggml_tensor ram_loan::view(ggml_tensor slot, size_t offset) const {
    slot.buffer = arena;
    slot.data = static_cast<char *>(ggml_backend_buffer_get_base(arena)) + offset;
    return slot;
}

void ram_loan::save(const ggml_tensor & slot, const void * host) {
    if (resident.contains(host)) return;
    const size_t bytes = GGML_PAD(slot.nb[2], align);
    auto & pool = pools[bytes];
    size_t offset;
    if (!pool.spare.empty()) {
        offset = pool.spare.back();
        pool.spare.pop_back();
    } else if (bytes <= limit-used || extend()) {
        // Pools split the loan by demand; once it is full, each size recycles its own slots.
        offset = used;
        used += bytes;
    } else if (!pool.lru.empty()) {
        offset = pool.lru.front().offset;
        resident.erase(pool.lru.front().host);
        pool.lru.pop_front();
    } else {
        return;
    }
    auto dst = view(slot, offset);
    ggml_backend_tensor_copy_async(stream, stream, const_cast<ggml_tensor *>(&slot), &dst);
    pool.lru.push_back({host, offset});
    resident.emplace(host, std::prev(pool.lru.end()));
    stats.saved_bytes += slot.nb[2];
}

bool ram_loan::upload(ggml_backend_t backend, ggml_tensor * bank, const void * src, size_t offset, size_t size) {
    if (!enabled || !size) return false;
    const size_t stride = bank->nb[2];
    if (bank->view_src || bank->ne[3] != 1 || !stride || offset%stride || size%stride || !ggml_is_contiguous(bank) ||
        (stream && stream != backend)) {
        // Unknown writes would leave stale owners, so stop lending for good.
        revoke();
        owners.clear();
        enabled = false;
        return false;
    }
    stream = backend;
    if (!arena && next) open();
    auto slot = *bank;
    slot.ne[2] = 1;
    slot.nb[3] = stride;
    const auto * host = static_cast<const char *>(src);
    size_t pending = 0;
    const auto flush = [&](size_t until) {
        if (pending == until) return;
        ggml_backend_tensor_set_async(backend, bank, host+pending, offset+pending, until-pending);
        stats.sent_bytes += until-pending;
    };
    for (size_t i = 0; i < size; i += stride) {
        slot.data = static_cast<char *>(bank->data) + offset + i;
        auto & owner = owners[slot.data];
        const void * old = owner;
        owner = host+i;
        if (!arena || old == host+i) continue;
        // Swap: take the wanted slice out first, so saving the victim cannot overwrite it.
        const auto it = resident.find(host+i);
        const bool hit = it != resident.end();
        auto & pool = pools[GGML_PAD(stride, align)];
        size_t offset_in = 0;
        if (hit) {
            offset_in = it->second->offset;
            pool.lru.erase(it->second);
            resident.erase(it);
        }
        if (old) save(slot, old);
        if (!hit) continue;
        flush(i);
        pending = i+stride;
        auto from = view(slot, offset_in);
        ggml_backend_tensor_copy_async(backend, backend, &from, &slot);
        pool.spare.push_back(offset_in);
        stats.restored++;
        stats.restored_bytes += stride;
    }
    flush(size);
    return true;
}

// Every scheduler binding passes here, including reservations that may replace the arena.
static void bound(const ggml_cgraph * graph) {
    ggml_backend_buffer_t arena = nullptr;
    size_t extent = 0;
    bool single = true;
    const auto visit = [&](const ggml_tensor * t) {
        if (!t || t->view_src || !t->buffer || !t->data ||
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) return;
        const auto type = ggml_backend_buffer_get_type(t->buffer);
        const auto dev = ggml_backend_buft_get_device(type);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_buft_is_host(type)) return;
        if (arena && arena != t->buffer) single = false;
        arena = t->buffer;
        const auto * base = static_cast<const char *>(ggml_backend_buffer_get_base(arena));
        extent = std::max(extent, static_cast<const char *>(t->data) - base + ggml_backend_buft_get_alloc_size(type, t));
    };
    for (int i = 0; i < graph->n_leafs; ++i) visit(graph->leafs[i]);
    for (int i = 0; i < graph->n_nodes; ++i) {
        visit(graph->nodes[i]);
        for (const auto * src : graph->nodes[i]->src) visit(src);
    }
    if (arena) ram_scratch_loan.bind(single ? arena : nullptr, extent);
}

template<class F> static F following(const char * name) {
    auto fn = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
    GGML_ASSERT(fn);
    return fn;
}

extern "C" bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, ggml_cgraph * graph) {
    static const auto fn = following<decltype(&ggml_gallocr_alloc_graph)>("ggml_gallocr_alloc_graph");
    const bool ok = fn(galloc, graph);
    if (ok && ram_scratch_loan.enabled) bound(graph);
    return ok;
}

extern "C" bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, ggml_cgraph * graph, const int * nodes, const int * leafs) {
    static const auto fn = following<decltype(&ggml_gallocr_reserve_n)>("ggml_gallocr_reserve_n");
    if (!ram_scratch_loan.enabled) return fn(galloc, graph, nodes, leafs);
    // The scheduler has synchronized. It keeps the arena unless some chunk must grow.
    const size_t before = ggml_gallocr_get_buffer_size(galloc, 0);
    const bool ok = fn(galloc, graph, nodes, leafs);
    if (!ok || ggml_gallocr_get_buffer_size(galloc, 0) != before) ram_scratch_loan.bind(nullptr, 0);
    return ok;
}
