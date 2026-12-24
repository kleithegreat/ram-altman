// Benchmark-only same-stream staging for a single CUDA backend. See docs/archive/wave6.md.
#pragma once
#include "bulk_weight.hpp"
#include "ggml-cpp.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

struct bulk_ring {
    static constexpr size_t chunk = 4 << 20, slots = 4;
    ggml_backend_t owner;
    ggml_backend_buffer_ptr pinned;
    ggml_backend_event_ptr events[slots];
    size_t used = 0, sealed = 0, calls = 0, pieces = 0, bytes = 0;

    [[noreturn]] static void fail() {
        std::fprintf(stderr, "bulk staging requires one CUDA backend, events and pinned memory\n");
        std::abort();
    }

    explicit bulk_ring(ggml_backend_t backend) : owner(backend) {
        auto dev = ggml_backend_get_device(owner);
        auto reg = ggml_backend_dev_backend_reg(dev);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA") ||
            !props.caps.host_buffer || !props.caps.events || !props.caps.async) fail();
        auto type = ggml_backend_dev_host_buffer_type(dev);
        if (!type || slots*chunk > ggml_backend_buft_get_max_size(type)) fail();
        pinned.reset(ggml_backend_buft_alloc_buffer(type, slots*chunk));
        if (!pinned || ggml_backend_buffer_get_type(pinned.get()) != type ||
            !ggml_backend_buffer_is_host(pinned.get())) fail();
        for (auto & e : events) {
            e.reset(ggml_backend_event_new(dev));
            if (!e) fail();
        }
    }

    ~bulk_ring() {
        ggml_backend_synchronize(owner);
    }

    void send(decltype(&ggml_backend_tensor_set_async) set, ggml_tensor * t, const void * data, size_t off, size_t n) {
        auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pinned.get()));
        auto * src = static_cast<const uint8_t *>(data);
        ++calls;
        bytes += n;
        while (n) {
            const auto slot = sealed % slots;
            if (!used && sealed >= slots) ggml_backend_event_synchronize(events[slot].get());
            const auto len = std::min(n, chunk-used);
            auto * dst = base + slot*chunk + used;
            std::memcpy(dst, src, len);
            set(owner, t, dst, off, len);
            ++pieces;
            off += len;
            src += len;
            n -= len;
            used += len;
            if (used == chunk) {
                ggml_backend_event_record(events[slot].get(), owner);
                ++sealed;
                used = 0;
            }
        }
    }
};
