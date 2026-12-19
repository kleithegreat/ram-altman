#include "arg.h"
#include "common.h"
#include "fit.h"
#include "staging.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

// Embedded entry points from pinned tools/server/server.cpp and server-stream.cpp.
int llama_server(common_params &, int, char **);
void llama_server_terminate();
void server_stream_session_manager_start();

static bool demand_used = false;

size_t ram_prefetch(size_t bytes) {
    if (bytes) demand_used = true;
    return 0;
}

static constexpr int64_t MiB = 1 << 20;

static common_memory_breakdown_row measure(common_params & p) {
    auto mp = common_model_params_to_llama(p);
    auto cp = common_context_params_to_llama(p);
    uint32_t trained, actual;
    auto rows = common_fit_measure(p.model.get_paths(), &mp, &cp, &trained, &actual, GGML_LOG_LEVEL_ERROR);
    if (actual != uint32_t(p.n_ctx) || actual > trained)
        throw std::runtime_error("use a context aligned to 256 tokens within the model's trained window");
    if (rows.empty() || rows.front().kind != common_memory_breakdown_row::DEVICE ||
        (rows.size() > 1 && rows[1].kind == common_memory_breakdown_row::DEVICE))
        throw std::runtime_error("expected one CUDA device");
    return rows.front();
}

static void plan(common_params & p, int reserve) {
    const bool auto_layers = p.tensor_buft_overrides.empty() || !p.tensor_buft_overrides.front().pattern;
    const auto requested = p.moe_cache_size;
    for (int layers : {10, 6, 3, 0}) {
        if (auto_layers) {
            auto & ov = p.tensor_buft_overrides;
            ov.clear();
            llm_add_n_cpu_ffn_overrides(40-layers, LLM_FFN_EXPS_REGEX, ov);
            ov.push_back({nullptr, nullptr});
        }
        p.moe_cache_size = 0;
        const auto row = measure(p);
        const int64_t fixed = row.model + row.context + row.compute;
        const int64_t available = (row.free - fixed) / MiB - reserve;
        const int64_t cache = requested ? requested / MiB : available;
        if (auto_layers && layers && (cache > available || (!requested && cache < 1024))) continue;
        std::fprintf(stderr, "ram: ctx=%d K=%s V=%s static=%s free=%ld model=%zu state=%zu compute=%zu reserve=%d available_for_experts=%ld MiB\n",
            p.n_ctx, ggml_type_name(p.cache_type_k), ggml_type_name(p.cache_type_v),
            auto_layers ? std::to_string(layers).c_str() : "manual", row.free/MiB,
            row.model/MiB, row.context/MiB, row.compute/MiB, reserve, available);
        if (cache < 512 || cache > available)
            throw std::runtime_error("not enough VRAM for expert cache; reduce -c, try --long or close other GPU workloads");
        p.moe_cache_size = cache * MiB;
        const auto fitted = measure(p);
        const int64_t total = fitted.model + fitted.context + fitted.compute;
        std::fprintf(stderr, "ram: expert cache=%ld MiB, projected total=%ld MiB, projected spare=%ld MiB\n",
                     cache, total/MiB, (fitted.free-total)/MiB);
        if (fitted.free-total < (reserve-32)*MiB)
            throw std::runtime_error("projection exceeds budget; reduce --moe-cache-mib");
        return;
    }
}

int main(int argc, char ** argv) try {
    std::signal(SIGPIPE, SIG_IGN);
    common_init();
    ggml_backend_load_all_from_path(LLAMA_PLUGINS);
    common_params p;
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_SERVER)) return 1;
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
        throw std::runtime_error("CUDA backend unavailable");
    if (p.n_parallel != 1 || p.n_ctx <= 0 || p.n_ctx > 393216 || p.n_ctx % 256 ||
        p.model.get_paths().size() != 2 || p.load_mode != LLAMA_LOAD_MODE_MMAP)
        throw std::runtime_error("expected one slot, mmap, Qwen4 + PLE and a 256-aligned context up to 393216");
    if (p.speculative.has_dft() || p.speculative.types != std::vector{COMMON_SPECULATIVE_TYPE_NONE})
        throw std::runtime_error("server memory planning requires plain decoding");
    p.fit_params = false;
    const char * mode = std::getenv("RAM_READAHEAD");
    const std::string_view policy = mode ? mode : "auto";
    if (policy != "off" && policy != "auto" && policy != "on")
        throw std::runtime_error("RAM_READAHEAD must be auto, on or off");
    ram_read_ahead.adaptive = policy == "auto";
    ram_read_ahead.enabled = policy == "on";
    llama_backend_init();
    llama_numa_init(p.numa);
    plan(p, 896);
    if (std::getenv("RAM_PLAN_ONLY")) return 0;
    server_stream_session_manager_start();
    std::signal(SIGINT, [](int) { llama_server_terminate(); });
    std::signal(SIGTERM, [](int) { llama_server_terminate(); });
    const int rc = llama_server(p, argc, argv);
    const auto stats = ram_staging_snapshot();
    std::fprintf(stderr, "ram: demand=%d layers=%lu uploads=%lu bytes hints=%lu\n", int(demand_used),
                 stats.layers, stats.direct_bytes+stats.staged_bytes, ram_read_ahead.calls);
    return rc;
} catch (const std::exception & e) {
    std::fprintf(stderr, "ram-server: %s\n", e.what());
    return 1;
}
