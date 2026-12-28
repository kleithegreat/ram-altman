#pragma once

// A pinned host tier behind the MoE cache for models close to the size of the RAM (Linux, LLAMA_MOE_CACHE_HOST_MIB).
// A slot holds all the tensors of one expert. Misses are read with O_DIRECT by several threads.
// Evicts the expert with the fewest uses, decayed with a half-life of 128 tokens, also counting those that the device
// holds: dropping the copies of these saves memory only if they are copied back when the device evicts them.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

struct moe_host_pool {
    static constexpr size_t  page      = 4096;
    static constexpr size_t  max_parts = 4;
    static constexpr int32_t n_threads = 8;
    static constexpr double  half_life_tokens = 128.0;
    static constexpr double  guess_use        = 0.4; // of a guess, in uses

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
        int32_t   key     = -1;
        int64_t   last    = 0; // tick of the last use or guess
        int32_t   n_parts = 0; // parts in this slot, for per-part readiness
        std::atomic<int32_t> * left      = nullptr; // parts still being read
        std::atomic<int32_t> * part_left = nullptr; // [max_parts] per-part remaining count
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
        std::atomic<int32_t> * left;                // parts of the slot still to read
        std::atomic<int32_t> * part_left = nullptr; // this part still to read, or nullptr
    };

    int32_t n_expert = 0;
    std::vector<std::vector<tensor>> tensors; // [n_layer]
    std::vector<int32_t> class_of;            // [n_layer] -1 if not in the pool
    std::vector<pool_class> classes;
    std::vector<int32_t> slot_of;             // [n_layer*n_expert] -1 if not in the pool
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<int> fds;
    std::unique_ptr<std::atomic<int32_t>[]> left;      // of all slots
    std::unique_ptr<std::atomic<int32_t>[]> part_left; // [n_total * max_parts]
    int64_t tick = 0; // lookups of all layers
    double  half_life = 0; // ticks until a use counts half
    std::vector<double> rank; // [n_layer*n_expert] log2 of the decayed uses, relative to the time: evict the lowest first

    size_t n_hit = 0, n_read = 0, bytes_read = 0;
    size_t n_ring_slots = 0;
    bool   ring_borrowed = false;
    std::vector<size_t> base_slots;
    std::unique_ptr<std::atomic<int32_t>[]> ring_left;
    std::unique_ptr<std::atomic<int32_t>[]> ring_part_left;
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
        if (j.part_left != nullptr) {
            j.part_left->fetch_sub(1, std::memory_order_release);
        }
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

    const std::atomic<int32_t> * part_counter(const slot * sl, size_t ip) const {
        if (sl->part_left != nullptr && sl->n_parts > 0 && sl->n_parts <= (int32_t) max_parts && ip < (size_t) sl->n_parts) {
            return &sl->part_left[ip];
        }
        return sl->left;
    }

    bool part_ready(const slot * sl, size_t ip) const {
        return part_counter(sl, ip)->load(std::memory_order_acquire) == 0;
    }

    void wait_part(const slot * sl, size_t ip) {
        wait(*part_counter(sl, ip));
    }

    // start to read expert e of layer il into a slot, routing part down_ip to js_down when >= 0
    bool start_split(int32_t il, int32_t e, int32_t down_ip, std::vector<job> & js_first, std::vector<job> & js_down) {
        slot * sl = take(il, e);
        if (sl == nullptr) {
            return false;
        }
        const size_t n_parts = tensors[il].size();
        const bool track_parts = sl->part_left != nullptr && n_parts <= max_parts;
        sl->n_parts = (int32_t) n_parts;
        if (sl->part_left != nullptr) {
            for (size_t ip = 0; ip < max_parts; ++ip) {
                sl->part_left[ip].store(track_parts && ip < n_parts ? 1 : 0, std::memory_order_relaxed);
            }
        }
        sl->left->store((int32_t) n_parts, std::memory_order_relaxed);
        for (size_t ip = 0; ip < n_parts; ++ip) {
            const tensor & t = tensors[il][ip];
            std::atomic<int32_t> * pl = track_parts ? &sl->part_left[ip] : nullptr;
            std::vector<job> & dst_js = ((int32_t) ip == down_ip) ? js_down : js_first;
            dst_js.push_back({ &t, e, sl->base + t.part, sl->left, pl });
            bytes_read += t.size;
        }
        n_read++;
        return true;
    }

    // start to read expert e of layer il into a slot
    bool start(int32_t il, int32_t e, std::vector<job> & js) {
        return start_split(il, e, -1, js, js);
    }

    // count n uses of expert e of layer il, a guess is less than one
    void use(int32_t il, int32_t e, double n) {
        const int32_t k   = key(il, e);
        const double  now = tick/half_life;
        rank[k] = now + std::log2(std::exp2(rank[k] - now) + n);
        if (slot_of[k] >= 0) {
            classes[class_of[il]].slots[slot_of[k]].last = tick;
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
            if (sl.last != tick && sl.left->load(std::memory_order_acquire) == 0 && (res < 0 || rank[sl.key] < rank[c.slots[res].key])) {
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

    // borrow idle read-ahead memory as extra host pool slots for non-whole classes
    void borrow_ring(uint8_t * base, size_t size) {
        if (ring_borrowed || base == nullptr || size == 0) {
            return;
        }
        size_t missing_total = 0;
        for (size_t ic = 0; ic < classes.size(); ++ic) {
            const pool_class & c = classes[ic];
            const size_t n_max = c.layers.size()*n_expert;
            if (base_slots[ic] < n_max) {
                missing_total += (n_max - base_slots[ic])*c.bytes;
            }
        }
        if (missing_total == 0) {
            return;
        }
        std::vector<std::pair<uint8_t *, size_t>> slices(classes.size(), { nullptr, 0 });
        size_t offs = 0, added_total = 0;
        for (size_t ic = 0; ic < classes.size(); ++ic) {
            const pool_class & c = classes[ic];
            const size_t n_max = c.layers.size()*n_expert;
            if (base_slots[ic] >= n_max) {
                continue;
            }
            const size_t miss = n_max - base_slots[ic];
            const size_t share = (size_t) ((double) size*(miss*c.bytes)/missing_total);
            const size_t start = GGML_PAD(offs, page);
            const size_t avail = start < size ? std::min(share, size - start) : 0;
            const size_t m = std::min(miss, avail/c.bytes);
            if (m > 0) {
                slices[ic] = { base + start, m };
                offs = start + m*c.bytes;
                added_total += m;
            }
        }
        if (added_total == 0) {
            return;
        }
        ring_left.reset(new std::atomic<int32_t>[added_total]());
        ring_part_left.reset(new std::atomic<int32_t>[added_total * max_parts]());
        size_t idx = 0;
        for (size_t ic = 0; ic < classes.size(); ++ic) {
            auto [ptr, m] = slices[ic];
            for (size_t k = 0; k < m; ++k) {
                slot sl;
                sl.base      = ptr + k*classes[ic].bytes;
                sl.left      = &ring_left[idx];
                sl.part_left = &ring_part_left[idx * max_parts];
                idx++;
                classes[ic].slots.push_back(sl);
            }
        }
        ring_borrowed = true;
        n_ring_slots  = added_total;
    }

    void release_ring() {
        if (!ring_borrowed) {
            return;
        }
        for (size_t ic = 0; ic < classes.size(); ++ic) {
            pool_class & c = classes[ic];
            for (size_t s = base_slots[ic]; s < c.slots.size(); ++s) {
                wait(*c.slots[s].left);
                if (c.slots[s].key >= 0) {
                    slot_of[c.slots[s].key] = -1;
                }
            }
            c.slots.resize(base_slots[ic]);
        }
        ring_borrowed = false;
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

    // start from the uses that were counted during an import [n_layer*n_expert], with a quarter of the weight of a long reply
    void restart(const std::vector<float> & uses, int32_t n_expert_used) {
        const double n_use = 0.25*n_expert_used*half_life_tokens/std::log(2.0);
        for (size_t il = 0; il < tensors.size(); ++il) {
            const float * u = &uses[il*n_expert];
            const double sum = std::accumulate(u, u + n_expert, 0.0);
            for (int32_t e = 0; e < n_expert; ++e) {
                rank[key(il, e)] = sum > 0.0 ? tick/half_life + std::log2(u[e]/sum*n_use) : -INFINITY;
            }
        }
    }

    // allocate up to size bytes, for all experts of the first n_whole layers and an equal part of the others, and read the first experts
    bool init(ggml_backend_buffer_type_t buft, size_t size, int32_t n_whole) {
        size_t total = 0;
        std::vector<int32_t> pooled;
        for (size_t il = 0; il < tensors.size(); ++il) {
            if (class_of[il] >= 0) {
                total += classes[class_of[il]].bytes*n_expert;
                pooled.push_back((int32_t) il);
            }
        }
        rank.assign(slot_of.size(), -INFINITY);
        half_life = half_life_tokens*pooled.size();
        // the experts of the first layers follow the token and vary the most
        const char * env_wl = getenv("LLAMA_MOE_CACHE_HOST_WHOLE_LAYER");
        const bool whole_layer = env_wl == nullptr || atoi(env_wl) != 0;
        size_t whole = 0;
        std::vector<uint8_t> is_whole_class;
        if (whole_layer && n_whole > 0) {
            std::sort(pooled.begin(), pooled.end());
            std::vector<int32_t> pin_layers;
            for (int32_t i = 0; i < n_whole && i < (int32_t) pooled.size(); ++i) {
                const int32_t il = pooled[i];
                const size_t layer_sz = classes[class_of[il]].bytes * n_expert;
                if (whole + layer_sz > size / 3) {
                    break;
                }
                pin_layers.push_back(il);
                whole += layer_sz;
            }
            if (!pin_layers.empty()) {
                std::vector<pool_class> new_classes;
                for (int32_t il : pin_layers) {
                    const int32_t old_ic = class_of[il];
                    pool_class nc;
                    nc.bytes = classes[old_ic].bytes;
                    nc.layers.push_back(il);
                    class_of[il] = (int32_t) new_classes.size();
                    new_classes.push_back(std::move(nc));
                    is_whole_class.push_back(1);
                }
                for (auto & c : classes) {
                    pool_class rem;
                    rem.bytes = c.bytes;
                    for (int32_t il : c.layers) {
                        if (std::find(pin_layers.begin(), pin_layers.end(), il) == pin_layers.end()) {
                            rem.layers.push_back(il);
                        }
                    }
                    if (!rem.layers.empty()) {
                        const int32_t nc_id = (int32_t) new_classes.size();
                        for (int32_t il : rem.layers) {
                            class_of[il] = nc_id;
                        }
                        new_classes.push_back(std::move(rem));
                        is_whole_class.push_back(0);
                    }
                }
                classes = std::move(new_classes);
                LLAMA_LOG_INFO("%s: pinned %zu front MoE layers whole (%.2f GiB)\n", __func__, pin_layers.size(), whole/1024.0/1024.0/1024.0);
            }
        }
        auto is_whole = [&](size_t ic) {
            if (!is_whole_class.empty()) {
                return is_whole_class[ic] != 0;
            }
            const auto & c = classes[ic];
            return !whole_layer && n_whole > 0 && n_whole < (int32_t) pooled.size() && c.layers.back() < pooled[n_whole];
        };
        if (is_whole_class.empty()) {
            for (size_t ic = 0; ic < classes.size(); ++ic) {
                const auto & c = classes[ic];
                whole += is_whole(ic) ? c.bytes*c.layers.size()*n_expert : 0;
            }
            if (whole > size/4) {
                n_whole = whole = 0;
            }
        }
        const int64_t t0 = ggml_time_us();
        for (size_t ic = 0; ic < classes.size(); ++ic) {
            auto & c = classes[ic];
            const size_t n_max = c.layers.size()*n_expert;
            const size_t n     = is_whole(ic) ? n_max : std::min<size_t>(n_max, (size_t) ((double) (size - whole)/(total - whole)*n_max));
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
        part_left.reset(new std::atomic<int32_t>[n_total * max_parts]());
        size_t n_done = 0, bytes = 0;
        for (auto & c : classes) {
            for (auto & sl : c.slots) {
                sl.left      = &left[n_done];
                sl.part_left = &part_left[n_done * max_parts];
                n_done++;
            }
            size_t n = 0;
            for (int32_t e = 0; e < n_expert && n < c.slots.size(); ++e) {
                for (size_t k = 0; k < c.layers.size() && n < c.slots.size(); ++k, ++n) {
                    const int32_t il = c.layers[k];
                    c.slots[n].key = key(il, e);
                    slot_of[c.slots[n].key] = (int32_t) n;
                    const size_t n_parts = tensors[il].size();
                    const bool track_parts = n_parts <= max_parts;
                    c.slots[n].n_parts = (int32_t) n_parts;
                    for (size_t ip = 0; ip < max_parts; ++ip) {
                        c.slots[n].part_left[ip].store(track_parts && ip < n_parts ? 1 : 0, std::memory_order_relaxed);
                    }
                    c.slots[n].left->store((int32_t) n_parts, std::memory_order_relaxed);
                    for (size_t ip = 0; ip < n_parts; ++ip) {
                        const tensor & t = tensors[il][ip];
                        std::atomic<int32_t> * pl = track_parts ? &c.slots[n].part_left[ip] : nullptr;
                        js.push_back({ &t, e, c.slots[n].base + t.part, c.slots[n].left, pl });
                        bytes += t.size;
                    }
                }
            }
        }
        submit(std::move(js));
        for (size_t i = 0; i < n_total; ++i) {
            wait(left[i]);
        }
        base_slots.clear();
        for (const auto & c : classes) {
            base_slots.push_back(c.slots.size());
        }
        LLAMA_LOG_INFO("%s: pinned host pool of %.2f GiB for %.2f GiB of experts, allocated in %.1f s, read in %.1f s\n", __func__,
            bytes/1024.0/1024.0/1024.0, total/1024.0/1024.0/1024.0, (t1 - t0)/1e6, (ggml_time_us() - t1)/1e6);
        return true;
    }
};
