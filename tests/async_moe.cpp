// Exercise the pinned GGML submission path with delayed DMA and no CUDA dependency.
#include "staging.hpp"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"

#include <cassert>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
ggml_backend_reg reg{};
ggml_backend_device device{};
ggml_backend_buffer_type host{};
ggml_backend compute{}, copy{};
std::string logbook;
int live_events = 0;

struct transfer {
    void * dst;
    const void * src;
    size_t size;
};
std::vector<transfer> queue;
size_t completed = 0;

void drain(size_t target) {
    while (completed < target) {
        const auto & t = queue[completed++];
        std::memcpy(t.dst, t.src, t.size);
    }
}

void setup() {
    reg.iface.get_name = [](auto) { return "CUDA"; };
    device.reg = &reg;
    device.iface.get_props = [](auto, ggml_backend_dev_props * p) {
        p->caps.host_buffer = p->caps.async = p->caps.events = true;
    };
    device.iface.init_backend = [](auto, const char *) { return &copy; };
    device.iface.get_host_buffer_type = [](auto) { return &host; };
    host.iface.get_name = [](auto) { return "mock"; };
    host.iface.is_host = [](auto) { return true; };
    host.iface.alloc_buffer = [](auto type, size_t size) {
        ggml_backend_buffer_i iface{};
        iface.get_base = [](auto b) { return b->context; };
        iface.free_buffer = [](auto b) {
            assert(logbook.ends_with("drain "));
            delete[] static_cast<uint8_t *>(b->context);
            logbook += "unpin ";
        };
        return ggml_backend_buffer_init(type, iface, new uint8_t[size], size);
    };
    device.iface.event_new = [](auto dev) {
        ++live_events;
        return new ggml_backend_event{dev, new size_t(0)};
    };
    device.iface.event_free = [](auto, auto event) {
        --live_events;
        delete static_cast<size_t *>(event->context);
        delete event;
    };
    device.iface.event_synchronize = [](auto, auto event) {
        logbook += "reuse ";
        drain(*static_cast<size_t *>(event->context));
    };
    compute.device = copy.device = &device;
    compute.iface.set_tensor_async = [](auto, auto t, const void * src, size_t off, size_t size) {
        std::memcpy(static_cast<uint8_t *>(t->data) + off, src, size);
        logbook += "direct ";
    };
    compute.iface.event_record = [](auto, auto e) {
        logbook += "compute_done ";
        *static_cast<size_t *>(e->context) = SIZE_MAX;
    };
    copy.iface.event_wait = [](auto, auto e) {
        assert(*static_cast<size_t *>(e->context) == SIZE_MAX);
        logbook += "wait_compute ";
    };
    copy.iface.set_tensor_async = [](auto, auto t, const void * src, size_t off, size_t size) {
        logbook += "dma ";
        queue.push_back({static_cast<uint8_t *>(t->data) + off, src, size});
    };
    copy.iface.event_record = [](auto, auto e) {
        logbook += "seal ";
        *static_cast<size_t *>(e->context) = queue.size();
    };
    compute.iface.event_wait = [](auto, auto event) {
        logbook += "wait_copy ";
        assert(*static_cast<size_t *>(event->context) == queue.size());
        drain(queue.size());
    };
    compute.iface.graph_compute = [](auto, ggml_cgraph * graph) {
        for (int i = 0; i < graph->n_nodes; ++i) {
            switch (graph->nodes[i]->op) {
                case GGML_OP_GET_ROWS: logbook += "lookup "; break;
                case GGML_OP_MUL: logbook += "shared "; break;
                case GGML_OP_MUL_MAT_ID:
                    assert(completed == queue.size());
                    logbook += "routed ";
                    break;
                default: break;
            }
        }
        return GGML_STATUS_SUCCESS;
    };
    copy.iface.synchronize = [](auto) { drain(queue.size()); logbook += "drain "; };
    copy.iface.free = [](auto) { logbook += "free "; };
}

void exercise(size_t capacity) {
    ggml_context_ptr ctx(ggml_init({capacity + (4 << 20), nullptr, false}));
    auto * c = ctx.get();
    auto * graph = ggml_new_graph(c);
    auto * map = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, 4);
    ggml_set_name(map, "moe_cache.slot_map-0");
    auto * lookup = ggml_get_rows(c, map, ggml_new_tensor_1d(c, GGML_TYPE_I32, 1));
    auto * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
    auto * routed = ggml_mul_mat_id(c, ggml_new_tensor_3d(c, GGML_TYPE_F32, 4, 4, 4), x, lookup);
    auto * shared = ggml_mul(c, x, x);
    ggml_set_name(shared, "ffn_shexp_gated-0");
    ggml_build_forward_expand(graph, routed);
    auto * dependent = ggml_new_graph(c);
    ggml_build_forward_expand(dependent, routed);
    ram_order_shared(dependent, 0, ggml_mul(c, routed, x));
    assert(dependent->nodes[1] == routed);
    assert(!ram_async_begin(&compute, dependent, lookup, true));
    ram_order_shared(graph, 0, shared);
    ggml_build_forward_expand(graph, ggml_add(c, routed, shared));
    assert(graph->n_nodes == 4 && graph->nodes[1] == shared && graph->nodes[2] == routed);
    const auto original = compute.iface.graph_compute;
    auto * scale = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
    const float value = 3.5f;
    if (!capacity) {
        assert(!ram_async_begin(&compute, graph, lookup, true));
        ram_stage(&compute, scale, &value, 0, sizeof(value));
        assert(logbook == "direct " && !std::memcmp(scale->data, &value, sizeof(value)));
        return;
    }
    assert(ram_async_begin(&compute, graph, lookup, true));
    assert(ram_staging_snapshot().capacity == capacity);
    const size_t size = capacity + 7;
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) bytes[i] = uint8_t(i + (i >> 19));
    auto * weights = ggml_new_tensor_1d(c, GGML_TYPE_I8, size+5);
    ram_stage(&compute, weights, bytes.data(), 5, size);
    ram_stage(&compute, scale, &value, 0, sizeof(value));
    ram_async_end(&compute);
    assert(completed == 1 && logbook == "compute_done wait_compute dma seal dma seal reuse dma dma seal ");
    assert(ggml_backend_graph_compute_async(&compute, graph) == GGML_STATUS_SUCCESS);
    assert(logbook.ends_with("lookup shared wait_copy routed "));
    assert(!std::memcmp(static_cast<uint8_t *>(weights->data)+5, bytes.data(), size));
    assert(!std::memcmp(scale->data, &value, sizeof(value)));
    assert(compute.iface.graph_compute == original);

    logbook.clear();
    assert(ram_async_begin(&compute, graph, lookup, false));
    ram_async_end(&compute);
    assert(ggml_backend_graph_compute_async(&compute, graph) == GGML_STATUS_SUCCESS);
    assert(logbook == "lookup shared routed ");

    // An eval callback can present a different graph view; join before submitting any of it.
    logbook.clear();
    assert(ram_async_begin(&compute, graph, lookup, true));
    ram_stage(&compute, scale, &value, 0, sizeof(value));
    ram_async_end(&compute);
    auto view = *graph;
    assert(ggml_backend_graph_compute_async(&compute, &view) == GGML_STATUS_SUCCESS);
    assert(logbook.ends_with("wait_copy lookup shared routed "));
}
} // namespace

int main(int argc, char ** argv) {
    assert(argc == 2);
    const size_t mib = std::stoul(argv[1]);
    assert(ram_async_moe == (mib != 0));
    if (!ram_async_moe) return 0;
    setup();
    std::thread(exercise, mib << 20).join();
    assert(live_events == 0 && logbook.ends_with("drain unpin free "));
    logbook.clear();
    device.iface.get_host_buffer_type = nullptr;
    std::thread(exercise, 0).join();
    logbook.clear();
    reg.iface.get_name = [](auto) { return "CPU"; };
    std::thread(exercise, 0).join();
}
