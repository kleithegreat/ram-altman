#pragma once

// A pinned host tier behind the MoE cache for models close to the size of the RAM (Linux, LLAMA_MOE_CACHE_HOST_MIB).
// A slot holds all the tensors of one expert. Misses are read with O_DIRECT by several threads.
// Eviction is LRU over all the selected experts, also those that the device holds: dropping the copies of these saves
// memory only if they are copied back when the device evicts them.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

struct moe_host_pool {
    static constexpr size_t  page      = 4096;
    static constexpr int32_t n_threads = 8;

    struct tensor {
        const uint8_t * data; // in the mapping
        size_t          size; // of one expert
        int             fd;
        size_t          offs; // of the tensor in the file
        size_t          skew; // of the data in the part of the slot, the same for all experts
        size_t          part; // offset of its part in the slot
    };

    struct slot {
        uint8_t * base;
        int32_t   key  = -1;
        int64_t   last = 0; // tick of the last use
        std::atomic<int32_t> * left = nullptr; // parts still being read
    };

    // the layers with the same expert sizes share their slots
    struct pool_class {
        size_t bytes = 0; // of a slot
        std::vector<int32_t> layers;
        std::vector<slot>    slots;
    };

    struct job {
        const tensor * t;
        int32_t        e;
        uint8_t      * dst; // the part of the slot
        std::atomic<int32_t> * left; // parts of the slot still to read
    };

    int32_t n_expert = 0;
    std::vector<std::vector<tensor>> tensors; // [n_layer]
    std::vector<int32_t> class_of;            // [n_layer] -1 if not in the pool
    std::vector<pool_class> classes;
    std::vector<int32_t> slot_of;             // [n_layer*n_expert] -1 if not in the pool
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<int> fds;
    std::unique_ptr<std::atomic<int32_t>[]> left; // of all slots
    int64_t tick = 0;

    size_t n_hit = 0, n_read = 0, bytes_read = 0;
    int64_t t_read = 0;

    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<job> jobs;
    size_t n_taken = 0;
    bool   stop    = false;

    ~moe_host_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
#if defined(__linux__)
        for (int fd : fds) {
            close(fd);
        }
#endif
    }

    static void read(const job & j) {
#if defined(__linux__)
        const tensor & t = *j.t;
        const size_t offs = t.offs + j.e*t.size - t.skew;
        const size_t need = t.skew + t.size;
        const size_t size = GGML_PAD(need, page);
        size_t n = 0;
        while (n < need) {
            const ssize_t r = pread(t.fd, j.dst + n, size - n, (off_t) (offs + n));
            if (r <= 0 || (n + r < need && r % page != 0)) {
                memcpy(j.dst + t.skew, t.data + j.e*t.size, t.size); // through the mapping
                break;
            }
            n += r;
        }
#endif
        j.left->fetch_sub(1, std::memory_order_release);
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < jobs.size(); });
            if (stop) {
                return;
            }
            const job j = jobs[n_taken++];
            lock.unlock();
            read(j);
            lock.lock();
            cv_done.notify_all();
        }
    }

    void submit(std::vector<job> && js) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (n_taken == jobs.size()) {
                jobs.clear();
                n_taken = 0;
            }
            jobs.insert(jobs.end(), js.begin(), js.end());
        }
        cv_work.notify_all();
    }

    void wait(const std::atomic<int32_t> & left) {
        if (left.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::unique_lock<std::mutex> lock(mutex);
        cv_done.wait(lock, [&] { return left.load(std::memory_order_acquire) == 0; });
    }

    int32_t key(int32_t il, int32_t e) const { return il*n_expert + e; }

    const uint8_t * data(int32_t il, int32_t e, size_t ip) const {
        const int32_t s = slot_of[key(il, e)];
        if (s < 0) {
            return nullptr;
        }
        if (classes[class_of[il]].slots[s].left->load(std::memory_order_acquire) != 0) {
            return nullptr; // still being read
        }
        const tensor & t = tensors[il][ip];
        return classes[class_of[il]].slots[s].base + t.part + t.skew;
    }

    const slot * find(int32_t il, int32_t e) const {
        const int32_t s = slot_of[key(il, e)];
        return s >= 0 ? &classes[class_of[il]].slots[s] : nullptr;
    }

    // start to read expert e of layer il into a slot
    bool start(int32_t il, int32_t e, std::vector<job> & js) {
        slot * sl = take(il, e);
        if (sl == nullptr) {
            return false;
        }
        sl->left->store((int32_t) tensors[il].size(), std::memory_order_relaxed);
        for (const tensor & t : tensors[il]) {
            js.push_back({ &t, e, sl->base + t.part, sl->left });
            bytes_read += t.size;
        }
        n_read++;
        return true;
    }

    void touch(int32_t il, int32_t e) {
        const int32_t s = class_of[il] >= 0 ? slot_of[key(il, e)] : -1;
        if (s >= 0) {
            classes[class_of[il]].slots[s].last = tick;
        }
    }

    // a slot for expert e of layer il, not one used at this tick
    slot * take(int32_t il, int32_t e) {
        pool_class & c = classes[class_of[il]];
        int32_t res = -1;
        for (int32_t s = 0; s < (int32_t) c.slots.size(); ++s) {
            const slot & sl = c.slots[s];
            if (sl.key < 0) {
                res = s;
                break;
            }
            if (sl.last != tick && sl.left->load(std::memory_order_acquire) == 0 && (res < 0 || sl.last < c.slots[res].last)) {
                res = s;
            }
        }
        if (res < 0) {
            return nullptr;
        }
        slot & sl = c.slots[res];
        if (sl.key >= 0) {
            slot_of[sl.key] = -1;
        }
        sl.key  = key(il, e);
        sl.last = tick;
        slot_of[sl.key] = res;
        return &sl;
    }

    // the slot of expert e of layer il now holds expert by of the same layer, -1 for none
    void replace(int32_t il, int32_t e, int32_t by) {
        const int32_t s = slot_of[key(il, e)];
        slot & sl = classes[class_of[il]].slots[s];
        slot_of[key(il, e)] = -1;
        sl.key = by < 0 ? -1 : key(il, by);
        if (by >= 0) {
            slot_of[sl.key] = s;
        }
    }

    // evict the experts with the lowest score [n_layer*n_expert] first
    void order(const std::vector<float> & score) {
        for (auto & c : classes) {
            std::vector<slot *> by_score;
            for (slot & sl : c.slots) {
                if (sl.key >= 0) {
                    by_score.push_back(&sl);
                }
            }
            std::stable_sort(by_score.begin(), by_score.end(), [&](const slot * a, const slot * b) { return score[a->key] < score[b->key]; });
            for (slot * sl : by_score) {
                sl->last = ++tick;
            }
        }
    }

    // allocate up to size bytes and read the first experts of all layers
    bool init(ggml_backend_buffer_type_t buft, size_t size) {
        size_t total = 0;
        for (size_t il = 0; il < tensors.size(); ++il) {
            if (class_of[il] >= 0) {
                total += classes[class_of[il]].bytes*n_expert;
            }
        }
        const int64_t t0 = ggml_time_us();
        for (auto & c : classes) {
            const size_t n_max = c.layers.size()*n_expert;
            const size_t n     = std::min<size_t>(n_max, (size_t) ((double) size/total*n_max));
            const size_t chunk = 1024ull*1024*1024/c.bytes;
            for (size_t i = 0; i < n; i += chunk) {
                const size_t m = std::min(chunk, n - i);
                ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, m*c.bytes + page));
                if (!buf) {
                    LLAMA_LOG_WARN("%s: failed to allocate pinned memory, the host pool is smaller\n", __func__);
                    break;
                }
                uint8_t * base = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(buf.get()), page);
                for (size_t k = 0; k < m; ++k) {
                    slot sl;
                    sl.base = base + k*c.bytes;
                    c.slots.push_back(sl);
                }
                bufs.push_back(std::move(buf));
            }
            if (c.slots.size() < 64) {
                return false;
            }
        }
        const int64_t t1 = ggml_time_us();
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        std::vector<job> js;
        size_t n_total = 0;
        for (auto & c : classes) {
            n_total += c.slots.size();
        }
        left.reset(new std::atomic<int32_t>[n_total]());
        size_t n_done = 0, bytes = 0;
        for (auto & c : classes) {
            for (auto & sl : c.slots) {
                sl.left = &left[n_done++];
            }
            size_t n = 0;
            for (int32_t e = 0; e < n_expert && n < c.slots.size(); ++e) {
                for (size_t k = 0; k < c.layers.size() && n < c.slots.size(); ++k, ++n) {
                    const int32_t il = c.layers[k];
                    c.slots[n].key = key(il, e);
                    slot_of[c.slots[n].key] = (int32_t) n;
                    c.slots[n].left->store((int32_t) tensors[il].size());
                    for (const tensor & t : tensors[il]) {
                        js.push_back({ &t, e, c.slots[n].base + t.part, c.slots[n].left });
                        bytes += t.size;
                    }
                }
            }
        }
        submit(std::move(js));
        for (size_t i = 0; i < n_total; ++i) {
            wait(left[i]);
        }
        LLAMA_LOG_INFO("%s: pinned host pool of %.2f GiB for %.2f GiB of experts, allocated in %.1f s, read in %.1f s\n", __func__,
            bytes/1024.0/1024.0/1024.0, total/1024.0/1024.0/1024.0, (t1 - t0)/1e6, (ggml_time_us() - t1)/1e6);
        return true;
    }
};
