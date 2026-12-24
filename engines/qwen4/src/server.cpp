#include "arg.h"
#include "common.h"
#include "fit.h"
#include "loan.hpp"
#include "staging.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <thread>
#include <utility>
#include <unistd.h>
#include <tuple>
#include <vector>

// Embedded entry points from pinned tools/server/server.cpp and server-stream.cpp.
int llama_server(common_params &, int, char **);
void llama_server_terminate();
void server_stream_session_manager_start();
void server_stream_session_manager_stop();

static bool demand_used = false;

size_t ram_prefetch(size_t bytes) {
    if (bytes) demand_used = true;
    return 0;
}

static constexpr int64_t MiB = 1 << 20;

// One-slot decode can trade static layers for cache when the host can keep mapped experts hot.
static bool decode_headroom() {
    constexpr int64_t min_mib = 12800;
    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    int64_t value;
    while (mem >> key >> value >> unit) {
        if (key == "MemAvailable:") break;
    }
    if (!mem || key != "MemAvailable:" || unit != "kB" || value < min_mib*1024) return false;

    std::ifstream groups("/proc/self/cgroup");
    for (std::string line; std::getline(groups, line);) {
        if (!line.starts_with("0::/")) continue;
        std::filesystem::path group("/sys/fs/cgroup");
        for (const auto & part : std::filesystem::path(line.substr(4))) {
            if (part == "..") return false;
            group /= part;
            std::ifstream limit(group / "memory.max");
            std::string cap;
            if (!(limit >> cap) || cap != "max") return false;
        }
        return true;
    }
    return false;
}

static common_memory_breakdown_row measure(common_params & p, uint32_t * limit = nullptr) {
    auto mp = common_model_params_to_llama(p);
    auto cp = common_context_params_to_llama(p);
    // Match server_output_limits for one plain slot; see docs/archive/wave5.md.
    if (std::getenv("RAM_SERVER_FIT")) cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    uint32_t trained, actual;
    auto rows = common_fit_measure(p.model.get_paths(), &mp, &cp, &trained, &actual, GGML_LOG_LEVEL_ERROR);
    if (limit) *limit = trained;
    if (actual != uint32_t(p.n_ctx) || actual > trained)
        throw std::runtime_error("use a context aligned to 256 tokens within the model's trained window");
    if (rows.empty() || rows.front().kind != common_memory_breakdown_row::DEVICE ||
        (rows.size() > 1 && rows[1].kind == common_memory_breakdown_row::DEVICE))
        throw std::runtime_error("expected one CUDA device");
    return rows.front();
}

static void plan(common_params & p) {
    const int64_t reserve = p.fit_params_target.front() / MiB;
    const bool auto_layers = p.tensor_buft_overrides.empty() || !p.tensor_buft_overrides.front().pattern;
    const int64_t requested = p.moe_cache_size / MiB;
    const int64_t target = requested ? requested : 1024 + 32;
    p.moe_cache_size = 0;

    auto place = [&](int layers) {
        if (!auto_layers) return;
        auto & ov = p.tensor_buft_overrides;
        ov.clear();
        llm_add_n_cpu_ffn_overrides(40-layers, LLM_FFN_EXPS_REGEX, ov);
        ov.push_back({nullptr, nullptr});
    };
    int64_t pools = 0;
    auto budget = [reserve, &pools](const common_memory_breakdown_row & row) {
        const int64_t fixed = row.model + row.context + row.compute;
        return (row.free - fixed) / MiB - reserve - pools;
    };

    // Largest context that leaves room for 512-wide prefill; see docs/archive/serving.md.
    if (std::getenv("RAM_MAX_CONTEXT")) {
        constexpr int step = 8192;
        const auto batch = std::pair(p.n_batch, p.n_ubatch);
        const int64_t need = (requested ? requested : 512 + 32) + 32; // Free VRAM moves between measurements.
        uint32_t trained;
        p.n_batch = p.n_ubatch = 512;
        pools = 48;
        place(0);
        p.n_ctx = step;
        if (budget(measure(p, &trained)) < need) throw std::runtime_error("not enough free VRAM for any context");
        int lower = 1, upper = trained/step + 1;
        while (upper - lower > 1) {
            const int mid = (upper + lower) / 2;
            p.n_ctx = mid*step;
            (budget(measure(p)) >= need ? lower : upper) = mid;
        }
        p.n_ctx = lower*step;
        std::tie(p.n_batch, p.n_ubatch) = batch;
        pools = 0;
        std::fprintf(stderr, "ram: decision context=%d trained=%u\n", p.n_ctx, trained);
    }

    int layers = 0;
    common_memory_breakdown_row row;
    // Prefer wide prefill while the expert cache keeps its floor; see docs/archive/orchestrator.md.
    bool widened = false;
    if (std::getenv("RAM_AUTO_WIDTH")) {
        const int batch = p.n_batch, ubatch = p.n_ubatch;
        // A scratch loan returns the wider arena to decode, so the banks may shrink to their hard minimum.
        const int64_t floor = std::getenv("RAM_DECODE_PROFILE") ? 3800 + 32 :
            requested ? requested : ram_scratch_loan.enabled ? 512 + 32 : target;
        const bool host = !auto_layers || decode_headroom();
        if (!host) std::fprintf(stderr, "ram: decision width=%d reason=host-headroom\n", ubatch);
        for (int width : {4096, 3072, 2048, 1536, 1024, 768, 512, 256}) {
            if (!host || width <= ubatch) break;
            p.n_batch = p.n_ubatch = width;
            pools = width*96/1024; // CUDA's private pools grow with width and escape the fit measurement.
            place(0);
            row = measure(p);
            widened = budget(row) >= floor;
            std::fprintf(stderr, "ram: decision width=%d compute=%zu pools=%ld available_for_experts=%ld floor=%ld %s\n",
                         width, row.compute/MiB, pools, budget(row), floor, widened ? "selected" : "rejected");
            if (widened) break;
        }
        if (!widened) {
            p.n_batch = batch;
            p.n_ubatch = ubatch;
            pools = 0;
        }
    }
    if (widened) {
        // The accepted measurement already describes this dynamic-only placement.
    } else if (auto_layers && std::getenv("RAM_LEAN_HOST")) {
        // Find the largest static suffix that leaves room for the target cache.
        int upper = 11;
        while (upper - layers > 1) {
            const int mid = (upper + layers) / 2;
            place(mid);
            auto probe = measure(p);
            if (budget(probe) >= target) {
                layers = mid;
                row = probe;
            } else {
                upper = mid;
            }
        }
        place(layers);
        if (!layers) row = measure(p);
    } else {
        const bool decode = std::getenv("RAM_DECODE_PROFILE");
        const bool headroom = decode && decode_headroom();
        if (headroom) {
            place(0);
            row = measure(p);
        }
        if (headroom && budget(row) >= 3800 + 32) {
            std::fprintf(stderr, "ram: decode placement, dynamic expert cache\n");
        } else {
            if (decode) std::fprintf(stderr, "ram: decode fallback, insufficient %s headroom\n", headroom ? "GPU" : "host");
            for (int candidate : {10, 6, 3, 0}) {
                place(candidate);
                row = measure(p);
                layers = candidate;
                if (!auto_layers || budget(row) >= target) break;
            }
        }
    }
    const int64_t available = budget(row);
    const int64_t cache = requested ? requested : available - 32;
    std::fprintf(stderr, "ram: ctx=%d K=%s V=%s static=%s free=%ld model=%zu state=%zu compute=%zu reserve=%ld available_for_experts=%ld MiB\n",
        p.n_ctx, ggml_type_name(p.cache_type_k), ggml_type_name(p.cache_type_v),
        auto_layers ? std::to_string(layers).c_str() : "manual", row.free/MiB,
        row.model/MiB, row.context/MiB, row.compute/MiB, reserve, available);
    if (cache < 512 || cache > available)
        throw std::runtime_error("expert cache must fit the reported budget and be at least 512 MiB; reduce -c or close other GPU workloads");
    p.moe_cache_size = cache * MiB;
    const auto fitted = measure(p);
    const int64_t total = fitted.model + fitted.context + fitted.compute;
    std::fprintf(stderr, "ram: expert cache=%ld MiB, projected total=%ld MiB, projected spare=%ld MiB\n",
                 cache, total/MiB, (fitted.free-total)/MiB);
    if (fitted.free-total < reserve*MiB)
        throw std::runtime_error("projection exceeds budget; reduce --moe-cache-mib");
}

// llama_server_terminate takes locks, so wake a normal thread from the handler.
static std::atomic<int> stop_fd{-1};
static_assert(std::atomic<int>::is_always_lock_free);

static void request_stop(int sig) {
    const int saved = errno;
    std::signal(sig, SIG_DFL);
    const uint64_t one = 1;
    if (write(stop_fd, &one, sizeof(one)) != sizeof(one)) _exit(128 + sig);
    errno = saved;
}

static int serve(common_params & p, int argc, char ** argv) {
    const int fd = eventfd(0, EFD_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot create shutdown event");
    stop_fd = fd;
    server_stream_session_manager_start();
    std::atexit(server_stream_session_manager_stop);
    std::jthread shutdown([fd](std::stop_token token) {
        std::stop_callback wake(token, [fd] { eventfd_write(fd, 1); });
        uint64_t value;
        while (eventfd_read(fd, &value) < 0 && errno == EINTR) {}
        if (!token.stop_requested()) {
            alarm(15); // The embedded shutdown callback isn't set until model load finishes.
            llama_server_terminate();
        }
    });
    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    const int rc = llama_server(p, argc, argv);
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    shutdown.request_stop();
    shutdown.join();
    alarm(0);
    close(fd);
    return rc;
}

int main(int argc, char ** argv) try {
    std::signal(SIGPIPE, SIG_IGN);
    common_init();
    ggml_backend_load_all_from_path(LLAMA_PLUGINS);
    common_params p;
    p.port = 18080;
    p.n_ctx_checkpoints = 4;
    p.n_ctx = 65536;
    p.n_batch = p.n_ubatch = 256;
    p.fit_params_target.front() = 896*MiB;
    if (std::getenv("RAM_AGENT_PROFILE")) {
        p.n_batch = p.n_ubatch = 1024;
        p.n_ctx_checkpoints = 8;
        p.checkpoint_min_step = 0;
    } else if (std::getenv("RAM_LONG_CONTEXT")) {
        p.n_ctx = 262144;
        p.n_batch = p.n_ubatch = 128;
        p.cache_type_k = p.cache_type_v = GGML_TYPE_Q8_0;
        p.fit_params_target.front() = 1280*MiB;
    }
    const auto profile_batch = std::pair(p.n_batch, p.n_ubatch);
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_SERVER)) return 1;
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
        throw std::runtime_error("CUDA backend unavailable");
    if (p.model.get_paths().size() != 2 || p.load_mode != LLAMA_LOAD_MODE_MMAP)
        throw std::runtime_error("expected mmap and Qwen4 + PLE");
    if (p.n_parallel != 1 && p.n_parallel != 2 && p.n_parallel != 4)
        throw std::runtime_error("use --parallel 1, 2 or 4 for fixed-size slots");
    if (std::getenv("RAM_DECODE_PROFILE")) {
        if (p.n_parallel != 1 || p.model.path.find("IQ3_XXS") == std::string::npos ||
            p.cache_type_k != GGML_TYPE_F16 || p.cache_type_v != GGML_TYPE_F16)
            throw std::runtime_error("--decode requires one IQ3_XXS slot with F16 KV");
        if (std::getenv("RAM_LEAN_HOST") || p.moe_cache_size ||
            (!p.tensor_buft_overrides.empty() && p.tensor_buft_overrides.front().pattern))
            throw std::runtime_error("use --decode without --lean-host, explicit expert budgets or tensor placement");
    }
    if (const char * mode = std::getenv("RAM_AUTO_WIDTH")) {
        if (std::string_view(mode) != "1" || p.n_parallel != 1 || std::getenv("RAM_LEAN_HOST") ||
            std::pair(p.n_batch, p.n_ubatch) != profile_batch)
            throw std::runtime_error("--auto-width requires one slot, without --lean-host or explicit -b/-ub");
    }
    if (const char * mode = std::getenv("RAM_MAX_CONTEXT")) {
        if (std::string_view(mode) != "1" || !std::getenv("RAM_AUTO_WIDTH") || !std::getenv("RAM_LONG_CONTEXT") || p.n_ctx != 262144)
            throw std::runtime_error("--max-context requires --auto-width and --long, without -c");
    }
    if (const char * prime = std::getenv("RAM_PRIME_SLOTS")) {
        if (std::string_view(prime) != "1" || p.n_parallel != 2)
            throw std::runtime_error("prefix priming requires RAM_PRIME_SLOTS=1 and --parallel 2");
        std::fprintf(stderr, "ram: retaining child prefix for native one-token warm-ups\n");
    }
    if (const char * defer = std::getenv("RAM_DEFER_BULK")) {
        if (std::string_view(defer) != "1" || p.n_parallel != 2 || !p.cont_batching)
            throw std::runtime_error("bulk deferral requires RAM_DEFER_BULK=1, --parallel 2 and continuous batching");
        std::fprintf(stderr, "ram: defer_bulk=1024\n");
    }
    if (p.kv_unified_per_slot || (p.n_parallel > 1 && p.kv_unified))
        throw std::runtime_error("use separate KV streams and set the total context with -c");
    if (p.n_ctx <= 0 || p.n_ctx > 1048576 || p.n_ctx % (256*p.n_parallel))
        throw std::runtime_error("total context must be within the trained limit and a multiple of 256 per slot");
    if (p.speculative.has_dft() || p.speculative.types != std::vector{COMMON_SPECULATIVE_TYPE_NONE})
        throw std::runtime_error("server memory planning requires plain decoding");
    if (const char * mode = std::getenv("RAM_SERVER_FIT")) {
        if (std::string_view(mode) != "1" || p.n_parallel != 1 || p.embedding || !p.mmproj.path.empty() ||
            (p.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && p.pooling_type != LLAMA_POOLING_TYPE_NONE))
            throw std::runtime_error("RAM_SERVER_FIT=1 requires one plain text generation slot");
        std::fprintf(stderr, "ram: server-fit outputs=1 per_seq=1\n");
    }
    p.fit_params = false;
    const char * mode = std::getenv("RAM_READAHEAD");
    const std::string_view policy = mode ? mode : "auto";
    if (policy != "off" && policy != "auto" && policy != "on")
        throw std::runtime_error("RAM_READAHEAD must be auto, on or off");
    ram_read_ahead.adaptive = policy == "auto";
    ram_read_ahead.enabled = policy == "on";
    if (const char * value = std::getenv("RAM_CACHE_MAX_BATCH")) {
        size_t parsed;
        ram_cache_max_batch = std::stoll(value, &parsed);
        if (parsed != std::string_view(value).size() || ram_cache_max_batch < 1 || ram_cache_max_batch > 32)
            throw std::runtime_error("RAM_CACHE_MAX_BATCH must be in [1,32]");
    }
    if (const char * loan = std::getenv("RAM_SCRATCH_LOAN")) {
        if (std::string_view(loan) != "1" || ram_async_moe || std::getenv("RAM_STAGING_MIB"))
            throw std::runtime_error("RAM_SCRATCH_LOAN=1 requires direct synchronous expert uploads");
        ram_scratch_loan.enabled = true;
        std::fprintf(stderr, "ram: scratch loan enabled\n");
    }
    llama_backend_init();
    llama_numa_init(p.numa);
    plan(p);
    std::fprintf(stderr, "ram: slots=%d ctx_per_slot=%d\n", p.n_parallel, p.n_ctx / p.n_parallel);
    std::fprintf(stderr, "ram: batch=%d ubatch=%d checkpoints=%d min_step=%d readahead=%s\n",
                 p.n_batch, p.n_ubatch, p.n_ctx_checkpoints, p.checkpoint_min_step, policy.data());
    const char * offload = std::getenv("GGML_OP_OFFLOAD_MIN_BATCH");
    std::fprintf(stderr, "ram: cache_max_batch=%ld offload_min_batch=%d\n",
                 ram_cache_max_batch, offload ? std::atoi(offload) : 32);
    if (std::getenv("RAM_PLAN_ONLY")) return 0;
    const int rc = serve(p, argc, argv);
    const auto stats = ram_staging_snapshot();
    std::fprintf(stderr, "ram: demand=%d layers=%lu uploads=%lu bytes hints=%lu\n", int(demand_used),
                 stats.layers, stats.direct_bytes+stats.staged_bytes, ram_read_ahead.calls);
    if (std::getenv("RAM_SCRATCH_LOAN")) {
        const auto & l = ram_scratch_loan.stats;
        std::fprintf(stderr, "ram: loan active=%d opened=%lu revoked=%lu saved=%lu restored=%lu sent=%lu capacity=%lu bytes\n",
                     int(ram_scratch_loan.enabled), l.opened, l.revoked, l.saved_bytes, l.restored_bytes, l.sent_bytes, l.capacity);
    }
    return rc;
} catch (const std::exception & e) {
    std::fprintf(stderr, "ram-server: %s\n", e.what());
    return 1;
}
