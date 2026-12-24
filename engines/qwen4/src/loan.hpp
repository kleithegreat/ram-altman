// Keep evicted expert slices in compute scratch that the bound graph leaves idle. See docs/archive/orchestrator.md.
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

struct ram_loan {
    struct entry {
        const void * host;
        size_t offset;
    };
    struct pool {
        std::list<entry> lru;
        std::vector<size_t> spare;
    };
    struct counters {
        uint64_t opened, revoked, saved_bytes, restored_bytes, restored, sent_bytes, capacity;
    };

    static constexpr size_t margin = 16 << 20, least = 64 << 20, align = 128;

    bool enabled = false;
    counters stats{};

    // The graph about to run owns the first `extent` bytes of `arena`; the rest is idle until the next bind.
    void bind(ggml_backend_buffer_t arena, size_t extent);
    // Drop every entry once queued copies finish. Bank ownership stays known.
    void revoke();
    // Upload contiguous slices, restoring those still in scratch. False if the caller must upload normally.
    bool upload(ggml_backend_t backend, ggml_tensor * bank, const void * src, size_t offset, size_t size);
    size_t capacity() const { return end - start; }

private:
    ggml_backend_buffer_t arena = nullptr, next = nullptr;
    size_t next_extent = 0, start = 0, end = 0, used = 0, limit = 0;
    ggml_backend_t stream = nullptr;
    std::unordered_map<size_t, pool> pools; // by slice size
    std::unordered_map<const void *, std::list<entry>::iterator> resident;
    std::unordered_map<const void *, const void *> owners;

    void open();
    bool extend();
    void save(const ggml_tensor & slot, const void * host);
    ggml_tensor view(ggml_tensor slot, size_t offset) const;
};

extern ram_loan ram_scratch_loan;
