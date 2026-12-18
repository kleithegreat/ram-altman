#pragma once

#include <cupti.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace profile {

enum Kind { kernel, h2d, d2h, other, kinds };
struct Span {
    uint64_t start, end, bytes;
    Kind kind;
};
static std::vector<Span> spans;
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
    *max_records = 0;
}

static void CUPTIAPI complete(CUcontext, uint32_t, uint8_t * buffer, size_t, size_t used) {
    std::lock_guard guard(lock);
    CUpti_Activity * record = nullptr;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(buffer,used,&record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto * k = reinterpret_cast<CUpti_ActivityKernel13 *>(record);
            spans.push_back({k->start,k->end,0,kernel});
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto * m = reinterpret_cast<CUpti_ActivityMemcpy7 *>(record);
            Kind type = m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD ? h2d :
                        m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? d2h : other;
            spans.push_back({m->start,m->end,m->bytes,type});
        }
    }
    if (result != CUPTI_ERROR_MAX_LIMIT_REACHED && used) invalid = true;
    std::free(buffer);
}

static void init() {
    check(cuptiActivityRegisterCallbacks(request,complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
}

static uint64_t timestamp() {
    uint64_t t;
    check(cuptiGetTimestamp(&t));
    return t;
}

static nlohmann::json summary(uint64_t start) {
    const auto end = timestamp();
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    check(cuptiActivityFlushAll(0));
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(nullptr,0,&dropped));
    std::lock_guard guard(lock);
    if (invalid || dropped) throw std::runtime_error("incomplete CUPTI trace");

    // Sweep interval boundaries so concurrent kernels or copies count only once.
    struct Event { uint64_t t; Kind kind; int delta; };
    std::vector<Event> events;
    uint64_t bytes[kinds]{}, count[kinds]{}, duration[kinds]{};
    for (auto s : spans) {
        if (!s.start || s.end < s.start) throw std::runtime_error("bad CUPTI timestamp");
        if (s.start >= end || s.end <= start) continue;
        events.push_back({std::max(start,s.start),s.kind,1});
        events.push_back({std::min(end,s.end),s.kind,-1});
        bytes[s.kind] += s.bytes;
        ++count[s.kind];
    }
    if (!count[kernel]) throw std::runtime_error("missing CUPTI kernels");
    std::sort(events.begin(),events.end(),[](auto a, auto b){ return a.t < b.t; });
    int active[kinds]{};
    uint64_t prev = start, overlap = 0, busy = 0;
    for (auto e : events) {
        const auto dt = e.t-prev;
        bool any = false;
        for (int i=0; i<kinds; ++i) {
            if (active[i]) {
                duration[i] += dt;
                any = true;
            }
        }
        if (any) busy += dt;
        if (active[kernel] && active[h2d]) overlap += dt;
        prev = e.t;
        active[e.kind] += e.delta;
    }
    nlohmann::json result = {{"window_ns",end-start},{"busy_ns",busy},{"kernel_h2d_ns",overlap}};
    const char * names[] = {"kernel","h2d","d2h","other_copy"};
    for (int i=0; i<kinds; ++i)
        result[names[i]] = {{"ns",duration[i]},{"count",count[i]},{"bytes",bytes[i]}};
    return result;
}

}
