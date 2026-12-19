// Bounded pinned staging for MoE cache expert uploads (docs/tuning.md#pinned-staging).
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct ram_staging_stats {
    uint64_t capacity, staged_bytes, direct_bytes, copies, wraps, layers, memcpy_ns;
};

struct ram_read_stats {
    bool enabled;
    uint64_t calls, bytes, ns;
};

extern ram_read_stats ram_read_ahead;
void ram_advise(const uint8_t * src, size_t bytes);
ram_staging_stats ram_staging_snapshot();
// The synchronized ids readback frees the whole ring.
void ram_stage_reset(ggml_backend_t backend);
// Same contract as ggml_backend_tensor_set_async; stages through pinned memory if RAM_STAGING_MIB > 0.
void ram_stage(ggml_backend_t backend, ggml_tensor * dst, const void * src, size_t offset, size_t size);
