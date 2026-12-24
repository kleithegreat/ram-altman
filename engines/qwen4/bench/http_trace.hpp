// CUPTI window for the warm code turn or a single long-context request (docs/archive/decode.md).
#pragma once
#include "profile.hpp"
#include <charconv>
#include <ctime>
#include <string_view>

namespace trace {
struct Wait {
    ggml_backend_t backend;
    uint64_t start, end;
};
static thread_local Wait pending{};
static std::vector<Wait> waits;
static bool recording = false;
static const auto targets = [] {
    std::vector<int> positions;
    if (auto * p = std::getenv("RAM_CUPTI_PREFILL")) {
        const auto * end = p + std::string_view(p).size();
        for (const char * cursor = p;;) {
            int pos;
            const auto [next, ec] = std::from_chars(cursor, end, pos);
            if (ec != std::errc{} || pos < 0 || (!positions.empty() && pos <= positions.back()))
                throw std::runtime_error("invalid RAM_CUPTI_PREFILL positions");
            positions.push_back(pos);
            if (next == end) break;
            if (*next != ',') throw std::runtime_error("expected comma-separated positions");
            cursor = next + 1;
        }
    }
    return positions;
}();
static size_t window = 0;
static uint64_t cpu_start, window_start;

static uint64_t process_ns() {
    timespec now;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now)) throw std::runtime_error("missing process clock");
    return uint64_t(now.tv_sec)*1000000000 + now.tv_nsec;
}

static void begin_window() {
    cpu_start = process_ns();
    window_start = profile::timestamp();
}

static nlohmann::json end_window() {
    const auto cpu_ns = process_ns() - cpu_start;
    auto result = profile::summary(window_start, SIZE_MAX);
    result["process_cpu_ns"] = cpu_ns;
    return result;
}

// Two contiguous full microbatches per target, including the final drain but not the leading one.
static void prefill_batch(llama_context * ctx, int pos, int n, bool before) {
    static int first = -1, count = 0;
    const int width = llama_n_ubatch(ctx);
    if (window == targets.size() || (first < 0 && (pos < targets[window] || n != width))) return;
    if (before) {
        if (first < 0) {
            first = pos;
            llama_synchronize(ctx);
            profile::init();
            begin_window();
        }
        if (n != width || pos != first + count*n) throw std::runtime_error("non-contiguous prefill");
    } else if (++count == 2) {
        const auto submitted = profile::timestamp();
        llama_synchronize(ctx);
        auto result = end_window();
        result["first_pos"] = first;
        result["tokens"] = count*n;
        result["submitted_ns"] = submitted - window_start;
        std::fprintf(stderr, "probe: prefill %s\n", result.dump().c_str());
        first = -1;
        count = 0;
        ++window;
    }
}

static void router(ggml_backend_t backend) {
    if (pending.backend != backend || (!waits.empty() && pending.start < waits.back().end))
        throw std::runtime_error("missing pre-router sync");
    waits.push_back(pending);
    pending = {};
}

static nlohmann::json breakdown(uint64_t start, uint64_t end) {
    using namespace profile;
    std::lock_guard guard(lock);
    std::set<std::pair<uint32_t, uint32_t>> streams;
    size_t reads = 0;
    for (const auto & s : spans) {
        if (s.kind == d2h && s.bytes == 32 && s.start >= start && s.end <= end) {
            streams.emplace(s.context, s.stream);
            ++reads;
        }
    }
    if (streams.size() != 1 || reads != waits.size() || reads % 64 || reads > 64*40)
        throw std::runtime_error("inconsistent router reads on the decode stream");
    const auto [ctx, stream] = *streams.begin();
    uint64_t duration = 0, busy[copy_api]{}, covered = 0;
    for (const auto & w : waits) {
        if (w.start < start || w.end > end || w.start > w.end) throw std::runtime_error("router wait outside trace");
        duration += w.end-w.start;
    }
    std::vector<Span> work;
    for (const auto & s : spans) {
        if (s.kind < copy_api && s.context == ctx && s.stream == stream && s.end > start && s.start < end)
            work.push_back(s);
    }
    std::sort(work.begin(), work.end(), [](auto & a, auto & b) { return a.start < b.start; });
    size_t i = 0;
    uint64_t last[copy_api]{}, last_any = 0;
    for (const auto & s : work) {
        while (i < waits.size() && waits[i].end <= s.start) ++i;
        for (size_t j = i; j < waits.size() && waits[j].start < s.end; ++j) {
            const auto lo = std::max(waits[j].start, s.start);
            const auto hi = std::min(waits[j].end, s.end);
            auto add = [lo, hi](uint64_t & total, uint64_t & until) {
                if (hi > until) total += hi - std::max(until, lo);
                until = std::max(until, hi);
            };
            add(busy[s.kind], last[s.kind]);
            add(covered, last_any);
        }
    }
    if (!busy[kernel] || covered > duration) throw std::runtime_error("invalid router stream coverage");
    return {{"count", reads}, {"context", ctx}, {"stream", stream}, {"ns", duration},
            {"kernel_ns", busy[kernel]}, {"h2d_ns", busy[h2d]}, {"d2h_ns", busy[d2h]},
            {"other_copy_ns", busy[other]}, {"memset_ns", busy[fill]}, {"uncovered_ns", duration-covered}};
}

static void sample() {
    if (window != targets.size()) throw std::runtime_error("missing prefill window");
    static int count = 0;
    static const int end = std::getenv("RAM_CUPTI_EARLY") ? 128 : 1024;
    ++count;
    if (count == end - 80) {
        waits.reserve(64*40);
        profile::init();
    } else if (count == end - 64) {
        recording = true;
        begin_window();
    } else if (count == end) {
        recording = false;
        auto result = end_window();
        result["end_sample"] = count;
        result["pre_router"] = breakdown(window_start, window_start + result["window_ns"].get<uint64_t>());
        std::fprintf(stderr, "probe: cupti %s\n", result.dump().c_str());
    }
}
}
