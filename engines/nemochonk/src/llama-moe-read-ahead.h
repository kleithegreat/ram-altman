#pragma once

// Reads the experts of large batches that the host pool lacks, ahead of their use (Linux, LLAMA_MOE_CACHE_READ_AHEAD_MIB).
// Consecutive batches need nearly the same experts in the same order: each upload teaches which read follows which, and
// the reads after the current one run while the device computes. A wrong guess costs a read, the data is found by its
// offset in the file.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <deque>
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
    };

    enum slot_state { SLOT_FREE, SLOT_READING, SLOT_READ, SLOT_FAILED, SLOT_UPLOADING };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event;
        slot_state           state;
        request              req;
        int64_t              used; // last call that needs or expects the data
    };

    ggml_backend_buffer_ptr buf;
    std::vector<slot> slots;
    std::deque<int32_t> uploading;                // oldest first
    std::unordered_map<uint64_t, int32_t> at;     // slots that are read or being read
    std::unordered_map<uint64_t, request> follow; // the read after each read
    uint64_t last = UINT64_MAX;
    int64_t  n_call = 0;
    bool     ok = true;

    size_t  n_ahead = 0, n_late = 0, n_miss = 0, bytes = 0; // read before use, still being read, not guessed
    int64_t t_wait = 0;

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
            slots.push_back({ base + i*slot_size, event, SLOT_FREE, {}, 0 });
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: %zu slots of %zu MiB, %d threads\n", __func__, n, slot_size/1024/1024, n_threads);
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
            lock.lock();
            s.state = res ? SLOT_READ : SLOT_FAILED;
            cv_done.notify_all();
        }
    }

    void start(int32_t i, const request & r, bool now) {
        slots[i].req  = r;
        slots[i].used = n_call;
        at[r.key()]   = i;
        {
            std::lock_guard<std::mutex> lock(mutex);
            slots[i].state = SLOT_READING;
            (now ? urgent : ahead).push_back(i);
        }
        cv_work.notify_one();
    }

    // a slot without data that is still needed, -1 if there is none and the caller can go on without it
    int32_t acquire(bool force) {
        for (;;) {
            if (!uploading.empty()) {
                const int32_t i = uploading.front();
                uploading.pop_front();
                ggml_backend_event_synchronize(slots[i].event);
                slots[i].state = SLOT_FREE;
                return i;
            }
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
            if (!force) {
                return -1;
            }
            if (old >= 0) {
                forget(old);
                slots[old].state = SLOT_FREE;
                return old;
            }
            cv_done.wait(lock);
        }
    }

    // a first guess of the order, in a circle
    void prime(const std::vector<piece> & pieces) {
        for (size_t i = 0; i < pieces.size(); ++i) {
            follow[pieces[i].req.key()] = pieces[(i + 1) % pieces.size()].req;
        }
    }

    // the uploads run on the stream of backend, after those that it already has
    void upload(ggml_backend_t backend, const std::vector<piece> & pieces) {
        n_call++;
        for (const piece & p : pieces) {
            const auto it = at.find(p.req.key());
            if (it != at.end()) {
                slots[it->second].used = n_call;
            }
        }

        std::vector<int32_t> slot_of(pieces.size(), -1);
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const piece & p = pieces[i];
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
                cv_done.wait(lock, [&] { return s.state != SLOT_READING; });
                res = s.state == SLOT_READ;
                t_wait += ggml_time_us() - t0;
            }
            at.erase(p.req.key());
            if (res) {
                ggml_backend_tensor_set_async(backend, p.dst, s.data + p.skew, p.dst_offs, p.n);
                ggml_backend_event_record(s.event, backend);
                s.state = SLOT_UPLOADING;
                uploading.push_back(slot_of[i]);
                bytes += p.n;
            } else {
                if (ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading these experts through mmap\n", __func__);
                    ok = false;
                }
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
                s.state = SLOT_FREE;
            }

            follow[last] = p.req;
            last = p.req.key();
        }

        // expect as many of the following reads as there are slots
        std::vector<request> next;
        uint64_t k = last;
        while (next.size() < slots.size()) {
            const auto it = follow.find(k);
            if (it == follow.end() || it->second.key() == last) {
                break;
            }
            next.push_back(it->second);
            k = it->second.key();
            const auto have = at.find(k);
            if (have != at.end()) {
                slots[have->second].used = n_call + 1;
            }
        }
        for (int32_t i = 0; i < (int32_t) slots.size(); ++i) {
            if (slots[i].used <= n_call) {
                break_stale(i);
            }
        }
        for (const request & r : next) {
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
        const auto it = at.find(slots[i].req.key());
        if (it != at.end() && it->second == i) {
            at.erase(it);
        }
    }

    // free a slot whose data is not expected anymore, unless it is still being read
    void break_stale(int32_t i) {
        std::lock_guard<std::mutex> lock(mutex);
        if (slots[i].state == SLOT_READ || slots[i].state == SLOT_FAILED) {
            forget(i);
            slots[i].state = SLOT_FREE;
        }
    }
};
