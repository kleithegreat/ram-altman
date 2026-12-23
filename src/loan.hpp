// Keep evicted expert slices in compute scratch that the bound graph leaves idle. See docs/orchestrator.md.
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>

struct ram_loan {
    struct entry {
        const void * host;
        size_t offset, bytes;
    };
    struct counters {
        uint64_t opened, revoked, saved_bytes, restored_bytes, restored, sent_bytes;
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
    size_t next_extent = 0, start = 0, end = 0, cursor = 0;
    ggml_backend_t stream = nullptr;
    std::deque<entry> fifo;
    std::unordered_map<const void *, entry> resident;
    std::unordered_map<const void *, const void *> owners;

    void open();
    void save(const ggml_tensor & slot, const void * host);
    ggml_tensor view(ggml_tensor slot, size_t offset) const;
};

extern ram_loan ram_scratch_loan;
