#pragma once

// Reads the experts of large batches that the host pool lacks, ahead of their use (Linux, LLAMA_MOE_CACHE_READ_AHEAD_MIB).
// The caller says which reads it expects next, and these run while the device computes. A wrong guess costs a read, the data
// is found by its offset in the file.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

struct moe_read_ahead {
    static constexpr size_t  slot_size = 2ull*1024*1024;
    static constexpr int32_t n_threads = 12;

    struct request {
        int    fd;
        size_t offs; // aligned
        size_t size; // aligned
        size_t need; // less than size at the end of the file
        size_t align;

        uint64_t key() const { return ((uint64_t) fd << 48) ^ offs; }
    };

    struct piece {
        request         req;
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;  // in the mapping, if the read fails
        size_t          skew; // of src in the read
        size_t          n;
        uint8_t       * keep = nullptr; // copy the data here once the uploads so far are done
        int32_t         tag  = -1;      // of the copy, see settle
    };

    enum slot_state { SLOT_FREE, SLOT_READING, SLOT_READ, SLOT_FAILED, SLOT_UPLOADING };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event;
        slot_state           state;
        request              req;
        int64_t              used; // last call that needs or expects the data
        piece                kept; // while uploading, if it has a copy to make
        bool                 predicted = false;
        int64_t              demand_us = 0; // enqueue time, then latency when the worker finishes
    };

    ggml_backend_buffer_ptr buf;
    std::vector<slot> slots;
    std::deque<int32_t> uploading;                // oldest first
    std::unordered_map<uint64_t, int32_t> at;     // slots that are read or being read
    int64_t  n_call = 0;
    bool     ok = true;
    bool     fast_ra = true;

    size_t  n_ahead = 0, n_late = 0, n_miss = 0, bytes = 0; // read before use, still being read, not guessed
    int64_t t_wait = 0;

    static bool stats_requested() {
        const char * env = getenv("LLAMA_MOE_CACHE_RA_STATS");
        return env && strcmp(env, "1") == 0;
    }

    const bool stats_enabled = stats_requested();
    struct counters {
        size_t retire_calls = 0, free_starve_count = 0;
        size_t demand_reads = 0, predicted_reads = 0, stale_reads = 0;
        int64_t retire_wait_us = 0, free_starve_us = 0, demand_cv_wait_us = 0;
        int64_t demand_latency_us = 0, adopt_wait_us = 0;
    } stats;

    std::vector<std::thread> workers;
    std::mutex mutex; // the states and the queues
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<int32_t> urgent;
    std::deque<int32_t> ahead;
    bool stop = false;

    ~moe_read_ahead() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        for (slot & s : slots) {
            if (s.state == SLOT_UPLOADING) {
                ggml_backend_event_synchronize(s.event);
            }
            ggml_backend_event_free(s.event);
        }
    }

    bool init(ggml_backend_dev_t dev, size_t size) {
#if defined(__linux__)
        const size_t n = size/slot_size;
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        if (n < 2 || buft == nullptr) {
            return false;
        }
        buf.reset(ggml_backend_buft_alloc_buffer(buft, n*slot_size));
        if (!buf) {
            return false;
        }
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        if ((uintptr_t) base % 4096 != 0) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_event_t event = ggml_backend_event_new(dev);
            if (event == nullptr) {
                return false;
            }
            slots.push_back({ base + i*slot_size, event, SLOT_FREE, {}, 0, {} });
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        const char * env_fast_ra = getenv("LLAMA_MOE_CACHE_FAST_RA");
        fast_ra = env_fast_ra == nullptr || strcmp(env_fast_ra, "0") != 0;
        LLAMA_LOG_INFO("%s: %zu slots of %zu MiB, %d threads (fast_ra=%s)\n", __func__, n, slot_size/1024/1024, n_threads, fast_ra ? "on" : "off");
        return true;
#else
        GGML_UNUSED(dev);
        GGML_UNUSED(size);
        return false;
#endif
    }

    static bool read(const request & r, uint8_t * data) {
#if defined(__linux__)
        size_t done = 0;
        while (done < r.need) {
            const ssize_t n = pread(r.fd, data + done, r.size - done, (off_t) (r.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0 || (done + n < r.need && n % r.align != 0)) {
                return false;
            }
            done += n;
        }
        return true;
#else
        GGML_UNUSED(r);
        GGML_UNUSED(data);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || !urgent.empty() || !ahead.empty(); });
            if (stop) {
                return;
            }
            auto & q = urgent.empty() ? ahead : urgent;
            slot & s = slots[q.front()];
            q.pop_front();
            const request r = s.req;
            lock.unlock();
            const bool res = read(r, s.data);
            if (stats_enabled && !s.predicted) {
                s.demand_us = ggml_time_us() - s.demand_us;
            }
            lock.lock();
            s.state = res ? SLOT_READ : SLOT_FAILED;
            cv_done.notify_all();
        }
    }

    void start(int32_t i, const request & r, bool now) {
        slots[i].req  = r;
        slots[i].used = n_call;
        at[r.key()]   = i;
        if (stats_enabled) {
            slots[i].predicted = !now;
            if (now) {
                slots[i].demand_us = ggml_time_us();
                ++stats.demand_reads;
            } else {
                ++stats.predicted_reads;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            slots[i].state = SLOT_READING;
            (now ? urgent : ahead).push_back(i);
        }
        cv_work.notify_one();
    }

    // wait for the oldest upload and free its slot
    int32_t retire(bool adopting = false) {
        const int32_t i = uploading.front();
        uploading.pop_front();
        const int64_t start = stats_enabled ? ggml_time_us() : 0;
        ggml_backend_event_synchronize(slots[i].event);
        if (stats_enabled) {
            const int64_t wait = ggml_time_us() - start;
            ++stats.retire_calls;
            stats.retire_wait_us += wait;
            if (adopting) {
                stats.adopt_wait_us += wait;
            }
        }
        if (piece & p = slots[i].kept; p.keep != nullptr) {
            memcpy(p.keep, slots[i].data + p.skew, p.n);
            p.keep = nullptr;
        }
        slots[i].state = SLOT_FREE;
        return i;
    }

    // make the copies with this tag, or all of them
    void settle(int32_t tag = -1) {
        while (std::any_of(uploading.begin(), uploading.end(), [&](int32_t i) { return slots[i].kept.keep != nullptr && (tag < 0 || slots[i].kept.tag == tag); })) {
            retire(true);
        }
    }

    // a slot without data that is still needed, -1 if there is none and the caller can go on without it
    int32_t acquire(bool force) {
        for (;;) {
            if (!fast_ra && !uploading.empty()) {
                return retire();
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                int32_t old = -1;
                for (int32_t i = 0; i < (int32_t) slots.size(); ++i) {
                    if (slots[i].state == SLOT_FREE) {
                        return i;
                    }
                    if ((slots[i].state == SLOT_READ || slots[i].state == SLOT_FAILED) && (old < 0 || slots[i].used < slots[old].used)) {
                        old = i;
                    }
                }
                if (fast_ra && !uploading.empty()) {
                    lock.unlock();
                    return retire();
                }
                if (!force) {
                    return -1;
                }
                if (old >= 0) {
                    forget(old);
                    slots[old].state = SLOT_FREE;
                    return old;
                }
                const int64_t start = stats_enabled ? ggml_time_us() : 0;
                cv_done.wait(lock);
                if (stats_enabled) {
                    stats.free_starve_us += ggml_time_us() - start;
                    ++stats.free_starve_count;
                }
            }
        }
    }

    // the uploads run on the stream of backend, after those that it already has
    // next: the reads to expect after these, as many as there are slots
    void upload(ggml_backend_t backend, const std::vector<piece> & pieces, const std::vector<request> & next, const std::function<void()> & on_dispatched = {}) {
        n_call++;
        for (const piece & p : pieces) {
            const auto it = at.find(p.req.key());
            if (it != at.end()) {
                slots[it->second].used = n_call;
            }
        }

        std::vector<int32_t> slot_of(pieces.size(), -1);
        size_t n_disp = 0;
        auto dispatch_available = [&](bool need_one) {
            for (; n_disp < pieces.size(); ++n_disp) {
                const request & r = pieces[n_disp].req;
                const auto it = at.find(r.key());
                if (it != at.end() && slots[it->second].req.size >= r.size) {
                    slot_of[n_disp] = it->second;
                    std::lock_guard<std::mutex> lock(mutex);
                    (slots[it->second].state == SLOT_READING ? n_late : n_ahead)++;
                    continue;
                }
                if (it != at.end()) {
                    break_stale(it->second);
                }
                const int32_t s = acquire(need_one && n_disp == 0);
                if (s < 0) {
                    break;
                }
                start(s, r, true);
                slot_of[n_disp] = s;
                n_miss++;
                need_one = false;
            }
        };
        auto emit_piece = [&](size_t i, bool res) {
            const piece & p = pieces[i];
            slot & s = slots[slot_of[i]];
            at.erase(p.req.key());
            if (stats_enabled) {
                if (!s.predicted) {
                    stats.demand_latency_us += s.demand_us;
                }
                s.predicted = false;
            }
            if (res) {
                ggml_backend_tensor_set_async(backend, p.dst, s.data + p.skew, p.dst_offs, p.n);
                ggml_backend_event_record(s.event, backend);
                s.state = SLOT_UPLOADING;
                s.kept  = p;
                uploading.push_back(slot_of[i]);
                bytes += p.n;
            } else {
                if (ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading these experts through mmap\n", __func__);
                    ok = false;
                }
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
                s.state = SLOT_FREE;
                if (p.keep != nullptr) {
                    const int64_t start = stats_enabled ? ggml_time_us() : 0;
                    ggml_backend_synchronize(backend);
                    if (stats_enabled) {
                        stats.adopt_wait_us += ggml_time_us() - start;
                    }
                    memcpy(p.keep, p.src, p.n);
                }
            }
        };

        if (fast_ra) {
            dispatch_available(true);
            if (on_dispatched) {
                on_dispatched();
            }
            std::vector<size_t> pending;
            pending.reserve(pieces.size());
            for (size_t i = 0; i < n_disp; ++i) {
                pending.push_back(i);
            }
            while (!pending.empty() || n_disp < pieces.size()) {
                if (n_disp < pieces.size()) {
                    const size_t before = n_disp;
                    for (; n_disp < pieces.size(); ++n_disp) {
                        const request & r = pieces[n_disp].req;
                        const auto it = at.find(r.key());
                        if (it != at.end() && slots[it->second].req.size >= r.size) {
                            slot_of[n_disp] = it->second;
                            std::lock_guard<std::mutex> lock(mutex);
                            (slots[it->second].state == SLOT_READING ? n_late : n_ahead)++;
                            continue;
                        }
                        if (it != at.end()) {
                            break_stale(it->second);
                        }
                        const int32_t s = acquire(pending.empty() && n_disp == before);
                        if (s < 0) {
                            break;
                        }
                        start(s, r, true);
                        slot_of[n_disp] = s;
                        n_miss++;
                    }
                    for (size_t i = before; i < n_disp; ++i) {
                        pending.push_back(i);
                    }
                }
                if (pending.empty()) {
                    continue;
                }
                size_t ready_idx = pending.size();
                bool ready_ok = false;
                {
                    const int64_t t0 = ggml_time_us();
                    std::unique_lock<std::mutex> lock(mutex);
                    for (size_t k = 0; k < pending.size(); ++k) {
                        if (slots[slot_of[pending[k]]].state != SLOT_READING) {
                            ready_idx = k;
                            ready_ok  = slots[slot_of[pending[k]]].state == SLOT_READ;
                            break;
                        }
                    }
                    if (ready_idx == pending.size()) {
                        const int64_t start = stats_enabled ? ggml_time_us() : 0;
                        cv_done.wait(lock, [&] {
                            for (size_t k = 0; k < pending.size(); ++k) {
                                if (slots[slot_of[pending[k]]].state != SLOT_READING) {
                                    ready_idx = k;
                                    ready_ok  = slots[slot_of[pending[k]]].state == SLOT_READ;
                                    return true;
                                }
                            }
                            return false;
                        });
                        if (stats_enabled) {
                            stats.demand_cv_wait_us += ggml_time_us() - start;
                        }
                    }
                    t_wait += ggml_time_us() - t0;
                }
                const size_t piece_i = pending[ready_idx];
                pending[ready_idx] = pending.back();
                pending.pop_back();
                emit_piece(piece_i, ready_ok);
            }
        } else {
            if (on_dispatched) {
                on_dispatched();
            }
            for (size_t i = 0; i < pieces.size(); ++i) {
                for (; n_disp < pieces.size(); ++n_disp) {
                    const request & r = pieces[n_disp].req;
                    const auto it = at.find(r.key());
                    if (it != at.end() && slots[it->second].req.size >= r.size) {
                        slot_of[n_disp] = it->second;
                        std::lock_guard<std::mutex> lock(mutex);
                        (slots[it->second].state == SLOT_READING ? n_late : n_ahead)++;
                        continue;
                    }
                    if (it != at.end()) {
                        break_stale(it->second);
                    }
                    const int32_t s = acquire(n_disp == i);
                    if (s < 0) {
                        break;
                    }
                    start(s, r, true);
                    slot_of[n_disp] = s;
                    n_miss++;
                }

                slot & s = slots[slot_of[i]];
                bool res;
                {
                    const int64_t t0 = ggml_time_us();
                    std::unique_lock<std::mutex> lock(mutex);
                    const int64_t start = stats_enabled && s.state == SLOT_READING ? ggml_time_us() : 0;
                    cv_done.wait(lock, [&] { return s.state != SLOT_READING; });
                    if (start) {
                        stats.demand_cv_wait_us += ggml_time_us() - start;
                    }
                    res = s.state == SLOT_READ;
                    t_wait += ggml_time_us() - t0;
                }
                emit_piece(i, res);
            }
        }

        const size_t n_next = std::min(next.size(), slots.size());
        for (size_t i = 0; i < n_next; ++i) {
            const auto have = at.find(next[i].key());
            if (have != at.end()) {
                slots[have->second].used = n_call + 1;
            }
        }
        for (int32_t i = 0; i < (int32_t) slots.size(); ++i) {
            if (slots[i].used <= n_call) {
                break_stale(i);
            }
        }
        for (size_t i = 0; i < n_next; ++i) {
            const request & r = next[i];
            if (at.count(r.key())) {
                continue;
            }
            const int32_t s = acquire(false);
            if (s < 0) {
                break;
            }
            start(s, r, false);
        }
    }

    void forget(int32_t i) {
        if (stats_enabled && slots[i].predicted) {
            ++stats.stale_reads;
            slots[i].predicted = false;
        }
        const auto it = at.find(slots[i].req.key());
        if (it != at.end() && it->second == i) {
            at.erase(it);
        }
    }

    // finish pending uploads and reads so buf can be lent to the host pool
    void quiesce() {
        while (!uploading.empty()) {
            retire();
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            for (int32_t i : urgent) {
                slots[i].state = SLOT_FREE;
            }
            for (int32_t i : ahead) {
                slots[i].state = SLOT_FREE;
            }
            urgent.clear();
            ahead.clear();
            cv_done.wait(lock, [this] {
                return std::none_of(slots.begin(), slots.end(), [](const slot & s) { return s.state == SLOT_READING; });
            });
            for (slot & s : slots) {
                if (stats_enabled && s.predicted) {
                    ++stats.stale_reads;
                    s.predicted = false;
                }
                s.state = SLOT_FREE;
                s.used  = 0;
            }
        }
        at.clear();
    }

    uint8_t * raw_base() const { return buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr; }
    size_t    raw_size() const { return buf ? ggml_backend_buffer_get_size(buf.get()) : 0; }

    // free a slot whose data is not expected anymore, unless it is still being read
    void break_stale(int32_t i) {
        std::lock_guard<std::mutex> lock(mutex);
        if (slots[i].state == SLOT_READ || slots[i].state == SLOT_FAILED) {
            forget(i);
            slots[i].state = SLOT_FREE;
        }
    }
};
