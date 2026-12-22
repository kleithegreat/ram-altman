#pragma once

#include <cupti.h>
#include <cupti_runtime_cbid.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cxxabi.h>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace profile {

enum Kind { kernel, h2d, d2h, other, fill, copy_api, sync_api, graph_api, other_api, kinds };
static const bool trace_api = std::getenv("RAM_CUPTI_API") != nullptr;
using Launch = std::array<int32_t,6>;
struct Span {
    uint64_t start, end, bytes;
    Kind kind;
    const std::string * name = nullptr;
    uint32_t context = 0, stream = 0;
    Launch launch{};
};
static std::vector<Span> spans;
static std::set<std::string, std::less<>> names;
static std::mutex lock;
static bool invalid = false;

static void check(CUptiResult result) {
    if (result == CUPTI_SUCCESS) return;
    const char * msg = nullptr;
    cuptiGetResultString(result,&msg);
    throw std::runtime_error(msg ? msg : "CUPTI failed");
}

static void CUPTIAPI request(uint8_t ** buffer, size_t * size, size_t * max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer) std::abort();
    *max_records = 0;
}

static void CUPTIAPI complete(CUcontext, uint32_t, uint8_t * buffer, size_t, size_t used) {
    std::lock_guard guard(lock);
    CUpti_Activity * record = nullptr;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(buffer,used,&record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto * k = reinterpret_cast<CUpti_ActivityKernel13 *>(record);
            const char * name = k->name ? k->name : "(unnamed)";
            auto it = names.find(name);
            if (it == names.end()) it = names.emplace(name).first;
            spans.push_back({k->start,k->end,0,kernel,&*it,k->contextId,k->streamId,
                             {k->gridX,k->gridY,k->gridZ,k->blockX,k->blockY,k->blockZ}});
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto * m = reinterpret_cast<CUpti_ActivityMemcpy7 *>(record);
            Kind type = m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD ? h2d :
                        m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? d2h : other;
            spans.push_back({m->start,m->end,m->bytes,type,nullptr,m->contextId,m->streamId});
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            auto * m = reinterpret_cast<CUpti_ActivityMemset5 *>(record);
            spans.push_back({m->start,m->end,m->bytes,fill,nullptr,m->contextId,m->streamId});
        } else if (record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            auto * a = reinterpret_cast<CUpti_ActivityAPI *>(record);
            Kind type = other_api;
            switch (a->cbid) {
                case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020:
                case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000: type = copy_api; break;
                case CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020:
                case CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000: type = sync_api; break;
                case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000:
                case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000: type = graph_api; break;
            }
            spans.push_back({a->start,a->end,0,type});
        }
    }
    if (result != CUPTI_ERROR_MAX_LIMIT_REACHED && used) invalid = true;
    std::free(buffer);
}

static void init() {
    static std::once_flag once;
    std::call_once(once, [] { check(cuptiActivityRegisterCallbacks(request,complete)); });
    {
        std::lock_guard guard(lock);
        spans.clear();
        names.clear();
    }
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET));
    if (trace_api) check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME));
}

static uint64_t timestamp() {
    uint64_t t;
    check(cuptiGetTimestamp(&t));
    return t;
}

static nlohmann::json summary(uint64_t start, size_t limit = 12) {
    const auto end = timestamp();
    if (end <= start) throw std::runtime_error("invalid CUPTI window");
    if (trace_api) check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMSET));
    check(cuptiActivityFlushAll(0));
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(nullptr,0,&dropped));
    std::lock_guard guard(lock);
    if (invalid || dropped) throw std::runtime_error("incomplete CUPTI trace");

    // Sweep interval boundaries so concurrent kernels or copies count only once.
    struct Event { uint64_t t; Kind kind; int delta; };
    std::vector<Event> events;
    struct KernelTime { uint64_t ns = 0, calls = 0; };
    std::map<const std::string *, KernelTime> totals;
    std::map<const std::string *, std::map<Launch, KernelTime>> launches;
    uint64_t bytes[kinds]{}, count[kinds]{}, duration[kinds]{}, clipped_device = 0;
    for (auto s : spans) {
        if (!s.start || s.end < s.start) throw std::runtime_error("bad CUPTI timestamp");
        if (s.start >= end || s.end <= start) continue;
        if (s.kind < copy_api && (s.start < start || s.end > end)) ++clipped_device;
        events.push_back({std::max(start,s.start),s.kind,1});
        events.push_back({std::min(end,s.end),s.kind,-1});
        bytes[s.kind] += s.bytes;
        ++count[s.kind];
        if (s.name) {
            auto & total = totals[s.name];
            const auto dt = std::min(end,s.end)-std::max(start,s.start);
            total.ns += dt;
            ++total.calls;
            auto & shape = launches[s.name][s.launch];
            shape.ns += dt;
            ++shape.calls;
        }
    }
    if (!count[kernel]) throw std::runtime_error("missing CUPTI kernels");
    std::sort(events.begin(),events.end(),[](auto a, auto b){ return a.t < b.t; });
    int active[kinds]{};
    uint64_t prev = start, overlap = 0, busy = 0, api_gap = 0, in_gap[kinds]{};
    for (auto e : events) {
        const auto dt = e.t-prev;
        bool device = false;
        for (int i=0; i<kinds; ++i) {
            if (active[i]) {
                duration[i] += dt;
                if (i < copy_api) device = true;
                else if (!device) in_gap[i] += dt;
            }
        }
        if (device) busy += dt;
        else if (active[copy_api] || active[sync_api] || active[graph_api] || active[other_api]) api_gap += dt;
        if (active[kernel] && active[h2d]) overlap += dt;
        prev = e.t;
        active[e.kind] += e.delta;
    }
    nlohmann::json result = {{"window_ns",end-start},{"busy_ns",busy},{"kernel_h2d_ns",overlap}};
    result["clipped_device"] = clipped_device;
    std::vector<std::pair<const std::string *, KernelTime>> ranked(totals.begin(),totals.end());
    std::sort(ranked.begin(),ranked.end(),[](const auto & a, const auto & b) {
        return a.second.ns != b.second.ns ? a.second.ns > b.second.ns : *a.first < *b.first;
    });
    uint64_t sum_ns = 0;
    for (const auto & [name,t] : ranked) {
        sum_ns += t.ns;
        if (result["top_kernels"].size() >= limit) continue;
        int status;
        char * pretty = abi::__cxa_demangle(name->c_str(),nullptr,nullptr,&status);
        result["top_kernels"].push_back({{"name",pretty ? pretty : name->c_str()},{"calls",t.calls},{"ns",t.ns}});
        std::free(pretty);
        auto & groups = result["top_kernels"].back()["launches"];
        for (const auto & [shape,time] : launches.at(name))
            groups.push_back({{"grid",{shape[0],shape[1],shape[2]}},{"block",{shape[3],shape[4],shape[5]}},
                              {"calls",time.calls},{"ns",time.ns}});
    }
    result["kernel_sum_ns"] = sum_ns;
    const char * names[] = {"kernel","h2d","d2h","other_copy","memset","memcpy_async","stream_sync","graph_launch","other"};
    for (int i=0; i<copy_api; ++i)
        result[names[i]] = {{"ns",duration[i]},{"count",count[i]},{"bytes",bytes[i]}};
    if (trace_api) {
        if (!count[copy_api]) throw std::runtime_error("missing CUPTI runtime calls");
        result["runtime_gap_ns"] = api_gap;
        for (int i=copy_api; i<kinds; ++i)
            result["runtime"][names[i]] = {{"ns",duration[i]},{"count",count[i]},{"gap_ns",in_gap[i]}};
    }
    return result;
}

}
