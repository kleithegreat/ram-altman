// Delay all source reads until a reuse fence or final drain.
#include "bulk_stage.hpp"
#include "ggml-backend-impl.h"
#include <cassert>
#include <vector>

struct pending {
    const void * src;
    size_t off, n;
};
static std::vector<pending> queue;
static std::vector<uint8_t> output;
static size_t done, waits, live;

static void drain(size_t stop) {
    while (done < stop) {
        auto p = queue[done++];
        assert(p.off + p.n <= output.size());
        std::memcpy(output.data()+p.off, p.src, p.n);
    }
}

int main() {
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend stream{};
    stream.device = &dev;
    dev.reg = &reg;
    reg.iface.get_name = [](auto) { return "CUDA"; };
    dev.iface.get_props = [](auto, ggml_backend_dev_props * p) {
        p->caps.host_buffer = p->caps.async = p->caps.events = true;
    };
    dev.iface.get_host_buffer_type = [](auto) { return ggml_backend_cpu_buffer_type(); };
    dev.iface.event_new = [](auto d) {
        ++live;
        return new ggml_backend_event{d, new size_t(0)};
    };
    dev.iface.event_free = [](auto, auto e) {
        assert(done == queue.size());
        --live;
        delete static_cast<size_t *>(e->context);
        delete e;
    };
    dev.iface.event_synchronize = [](auto, auto e) {
        ++waits;
        drain(*static_cast<size_t *>(e->context));
    };
    stream.iface.event_record = [](auto, auto e) { *static_cast<size_t *>(e->context) = queue.size(); };
    stream.iface.synchronize = [](auto) { drain(queue.size()); };
    auto submit = [](ggml_backend_t, ggml_tensor *, const void * src, size_t off, size_t n) {
        queue.push_back({src, off, n});
    };

    ggml_tensor t{};
    ggml_set_name(&t, "moe_cache.1.blk.2.ffn_up_exps.weight");
    assert(!expert_weight(&t));
    ggml_set_name(&t, "CUDA0#blk.2.ffn_up_exps.weight#0");
    assert(expert_weight(&t));
    const size_t n = bulk_ring::slots*bulk_ring::chunk + 37;
    std::vector<uint8_t> input(n);
    for (size_t i = 0; i < n; ++i) input[i] = uint8_t(i + (i >> 19));
    output.resize(n+12, 0xaa);
    {
        bulk_ring ring(&stream);
        ring.send(submit, &t, input.data(), 5, 512);
        ring.send(submit, &t, input.data()+512, 517, n-512);
        assert(waits == 1 && done == 2 && ring.bytes == n && ring.calls == 2 && ring.pieces == 6);
        assert(output.back() == 0xaa && output[n+4] == 0xaa);
    }
    assert(!live && output[4] == 0xaa && output[n+5] == 0xaa);
    assert(!std::memcmp(output.data()+5, input.data(), n));
}
