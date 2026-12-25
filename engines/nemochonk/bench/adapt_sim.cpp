// Counterfactual replay of an MCT1 trace with faithful VRAM ClassLRU (fixed + borrowed),
// pinned host pool (size-class or per-layer whole pinning + ring borrow + decayed-use eviction + adoption),
// and speculative guess/prefetch (n_guess_active, n_prefetch) including per-turn telemetry & online adaptation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

struct Rec {
    int32_t il;
    int32_t n_used;
    std::vector<int32_t> ids;
};

struct Group {
    int32_t dev;
    int32_t n_expert;
    std::vector<int32_t> layers;
    double split;
    double split_sum;
    uint64_t host_bytes;
    uint64_t dev_host_bytes;
    uint64_t align;
    std::vector<uint64_t> tensor_bytes;
    uint64_t expert_bytes() const {
        uint64_t s = 0;
        for (uint64_t b : tensor_bytes) s += b;
        return s;
    }
};

struct Trace {
    int32_t n_layer = 0;
    int32_t n_expert_used = 0;
    int32_t n_expert = 512;
    std::vector<Group> groups;
    std::vector<Rec> recs;
};

static bool load_trace(const char * path, Trace & tr) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MCT1", 4) != 0) {
        fclose(f);
        return false;
    }
    auto u32 = [&] { uint32_t v = 0; (void) fread(&v, 4, 1, f); return v; };
    auto u64 = [&] { uint64_t v = 0; (void) fread(&v, 8, 1, f); return v; };
    auto f64 = [&] { double v = 0; (void) fread(&v, 8, 1, f); return v; };
    tr.n_layer = (int32_t) u32();
    tr.n_expert_used = (int32_t) u32();
    uint32_t ng = u32();
    tr.groups.resize(ng);
    for (uint32_t i = 0; i < ng; ++i) {
        Group & g = tr.groups[i];
        g.dev = (int32_t) u32();
        g.n_expert = (int32_t) u32();
        tr.n_expert = g.n_expert;
        uint32_t nl = u32();
        g.layers.resize(nl);
        for (uint32_t j = 0; j < nl; ++j) g.layers[j] = (int32_t) u32();
        g.split = f64();
        g.split_sum = f64();
        g.host_bytes = u64();
        g.dev_host_bytes = u64();
        g.align = u64();
        uint32_t nt = u32();
        g.tensor_bytes.resize(nt);
        for (uint32_t j = 0; j < nt; ++j) g.tensor_bytes[j] = u64();
    }
    int32_t h[3];
    while (fread(h, 4, 3, f) == 3) {
        Rec r;
        r.il = h[0];
        r.n_used = h[1];
        r.ids.resize((size_t) h[2]);
        if (fread(r.ids.data(), 4, (size_t) h[2], f) != (size_t) h[2]) break;
        tr.recs.push_back(std::move(r));
    }
    fclose(f);
    return true;
}

// Mirrors moe_cache_lru closely (ClassLRU with CRF half-life 128, prefetch hold & used/wasted counters).
struct VramGroup {
    static constexpr int n_class = 8;
    static constexpr float crf_hl = 128.0f;

    int32_t n_expert = 512;
    int32_t n_slots = 0;
    bool borrowed = false;
    bool bank_valid = true;

    std::vector<int32_t> slot_of; // [n_layer * n_expert], -1 if not resident
    std::vector<int32_t> key_of;  // [n_slots]
    std::vector<int32_t> prev, next;
    int32_t head[n_class], tail[n_class];
    std::vector<int8_t> list_of;
    std::vector<int64_t> hold;
    std::vector<uint8_t> prefetched;
    int32_t n_filled = 0;

    std::vector<float> crf;
    std::vector<int64_t> last_use;
    std::vector<int64_t> clock;
    std::vector<uint32_t> seen;
    uint32_t seen_gen = 0;

    size_t pf_used = 0, pf_wasted = 0;

    void init(int32_t n_layer, int32_t ne, int32_t cap, bool is_borrowed) {
        n_expert = ne;
        borrowed = is_borrowed;
        slot_of.assign((size_t) n_layer * ne, -1);
        crf.assign((size_t) n_layer * ne, 0.0f);
        last_use.assign((size_t) n_layer * ne, -1);
        clock.assign(n_layer, 0);
        seen.assign(ne, 0);
        reset_slots(cap);
    }

    void reset_slots(int32_t cap) {
        for (uint8_t p : prefetched) pf_wasted += p;
        for (int32_t k : key_of) {
            if (k >= 0) slot_of[k] = -1;
        }
        n_slots = cap;
        key_of.assign(cap, -1);
        prev.resize(cap);
        next.resize(cap);
        for (int32_t s = 0; s < cap; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < cap ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) head[c] = tail[c] = -1;
        if (cap > 0) {
            head[0] = 0;
            tail[0] = cap - 1;
        }
        list_of.assign(cap, 0);
        hold.assign(cap, -1);
        prefetched.assign(cap, 0);
        n_filled = 0;
        bank_valid = true;
    }

    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(std::max(1.0f, x)));
    }

    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else head[from] = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else tail[from] = prev[s];
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) next[tail[c]] = s; else head[c] = s;
        tail[c] = s;
        list_of[s] = (int8_t) c;
    }

    void use(int32_t il, int32_t k) {
        if (last_use[k] < 0) crf[k] = 1.0f;
        else crf[k] = std::fma(crf[k], std::exp2(-(float) (clock[il] - last_use[k]) / crf_hl), 1.0f);
        last_use[k] = clock[il];
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double best = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t s = -1;
            for (int32_t i = head[c]; i >= 0; i = next[i]) {
                int32_t k = key_of[i];
                if (k >= 0 && k / n_expert == il && seen[k % n_expert] == seen_gen) continue;
                s = i;
                break;
            }
            if (s < 0) continue;
            if (key_of[s] < 0) return s;
            int32_t k = key_of[s];
            double sc = std::ldexp((double) (clock[k / n_expert] - last_use[k]), -c);
            if (sc > best) { best = sc; res = s; }
        }
        return res;
    }

    int32_t prefetch(int32_t il, int32_t e, int64_t gen) {
        int32_t s = -1;
        double best = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t i = head[c];
            while (i >= 0 && hold[i] == gen) i = next[i];
            if (i < 0) continue;
            if (key_of[i] < 0) { s = i; break; }
            int32_t k = key_of[i];
            double sc = std::ldexp((double) (clock[k / n_expert] - last_use[k]), -c);
            if (sc > best) { best = sc; s = i; }
        }
        if (s < 0) return -1;
        if (key_of[s] >= 0) slot_of[key_of[s]] = -1; else n_filled++;
        if (prefetched[s]) pf_wasted++;
        prefetched[s] = 1;
        int32_t k = il * n_expert + e;
        key_of[s] = k;
        slot_of[k] = s;
        hold[s] = gen;
        move(s, class_of_crf(std::max(1.0f, crf[k])));
        return s;
    }
};

// Mirrors moe_host_pool closely (size-class or per-layer whole pinning, ring borrow, decayed rank).
struct HostPool {
    static constexpr size_t page = 4096;
    static constexpr double half_life_tokens = 128.0;
    static constexpr double guess_use = 0.4;

    struct PClass {
        size_t bytes = 0;
        std::vector<int32_t> layers;
        size_t cap = 0;
        size_t base_cap = 0;
        std::vector<int32_t> key_of;
        std::vector<int64_t> last;
    };

    int32_t n_layer = 0, n_expert = 512;
    std::vector<int32_t> class_of;
    std::vector<PClass> classes;
    std::vector<int32_t> slot_of;
    std::vector<double> rank;
    int64_t tick = 0;
    double half_life = 1.0;
    bool ring_borrowed = false;
    size_t ring_bytes = 0;
    size_t n_ring_slots = 0;
    size_t n_hit = 0, n_read = 0, bytes_read = 0;

    void init(const Trace & tr, double pool_mib, double ra_mib, int32_t n_whole, bool per_layer_whole) {
        n_layer = tr.n_layer;
        n_expert = tr.n_expert;
        ring_bytes = (size_t) (ra_mib * 1048576.0);
        size_t size = (size_t) (pool_mib * 1048576.0);

        class_of.assign(n_layer, -1);
        slot_of.assign((size_t) n_layer * n_expert, -1);
        rank.assign((size_t) n_layer * n_expert, -1e300);

        std::vector<std::pair<int32_t, std::vector<uint64_t>>> layer_info;
        for (const Group & g : tr.groups) {
            for (int32_t il : g.layers) layer_info.push_back({ il, g.tensor_bytes });
        }
        std::sort(layer_info.begin(), layer_info.end());
        std::vector<int32_t> pooled;
        for (auto & [il, _] : layer_info) pooled.push_back(il);
        half_life = half_life_tokens * pooled.size();

        auto slot_bytes = [](const std::vector<uint64_t> & tb) {
            size_t s = 0;
            for (uint64_t b : tb) s += b + page;
            return s;
        };

        if (per_layer_whole) {
            std::map<std::vector<uint64_t>, int32_t> cmap;
            size_t whole_used = 0;
            int32_t pinned = 0;
            for (size_t idx = 0; idx < layer_info.size(); ++idx) {
                int32_t il = layer_info[idx].first;
                size_t sb = slot_bytes(layer_info[idx].second);
                size_t layer_sz = sb * n_expert;
                if ((int32_t) idx < n_whole && whole_used + layer_sz <= size / 2) {
                    int32_t cid = (int32_t) classes.size();
                    classes.push_back({ sb, { il }, (size_t) n_expert, (size_t) n_expert, {}, {} });
                    class_of[il] = cid;
                    whole_used += layer_sz;
                    pinned++;
                } else {
                    auto [it, added] = cmap.emplace(layer_info[idx].second, (int32_t) classes.size());
                    if (added) classes.push_back({ sb, {}, 0, 0, {}, {} });
                    classes[it->second].layers.push_back(il);
                    class_of[il] = it->second;
                }
            }
            size_t total = 0;
            for (const auto & c : classes) total += c.bytes * c.layers.size() * n_expert;
            for (int32_t ic = 0; ic < (int32_t) classes.size(); ++ic) {
                auto & c = classes[ic];
                if (c.base_cap == (size_t) n_expert && c.layers.size() == 1 &&
                    std::find(pooled.begin(), pooled.begin() + pinned, c.layers[0]) != pooled.begin() + pinned) {
                    c.cap = c.base_cap;
                } else {
                    size_t n_max = c.layers.size() * n_expert;
                    c.cap = std::min(n_max, (size_t) ((double) (size - whole_used) / (total - whole_used) * n_max));
                    c.base_cap = c.cap;
                }
            }
        } else {
            std::map<std::vector<uint64_t>, int32_t> cmap;
            size_t total = 0;
            for (auto & [il, tb] : layer_info) {
                size_t sb = slot_bytes(tb);
                auto [it, added] = cmap.emplace(tb, (int32_t) classes.size());
                if (added) classes.push_back({ sb, {}, 0, 0, {}, {} });
                classes[it->second].layers.push_back(il);
                class_of[il] = it->second;
                total += sb * n_expert;
            }
            auto is_whole = [&](const PClass & c) {
                return n_whole > 0 && n_whole < (int32_t) pooled.size() && c.layers.back() < pooled[n_whole];
            };
            size_t whole = 0;
            for (const auto & c : classes) whole += is_whole(c) ? c.bytes * c.layers.size() * n_expert : 0;
            if (whole > size / 4) { n_whole = 0; whole = 0; }
            for (auto & c : classes) {
                size_t n_max = c.layers.size() * n_expert;
                c.cap = is_whole(c) ? n_max : std::min(n_max, (size_t) ((double) (size - whole) / (total - whole) * n_max));
                c.base_cap = c.cap;
            }
        }

        // Pre-fill initial slots with first layers' experts (matches moe_host_pool::init).
        for (auto & c : classes) {
            c.key_of.assign(c.cap, -1);
            c.last.assign(c.cap, 0);
            size_t s = 0;
            for (int32_t il : c.layers) {
                for (int32_t e = 0; e < n_expert && s < c.cap; ++e, ++s) {
                    int32_t k = il * n_expert + e;
                    c.key_of[s] = k;
                    slot_of[k] = (int32_t) s;
                }
            }
        }
    }

    void borrow_ring() {
        if (ring_borrowed || ring_bytes == 0) return;
        size_t missing_total = 0;
        for (const auto & c : classes) {
            size_t n_max = c.layers.size() * n_expert;
            if (c.base_cap < n_max) missing_total += (n_max - c.base_cap) * c.bytes;
        }
        if (missing_total == 0) return;
        size_t added_total = 0;
        for (auto & c : classes) {
            size_t n_max = c.layers.size() * n_expert;
            if (c.base_cap >= n_max) continue;
            size_t miss = n_max - c.base_cap;
            size_t share = (size_t) ((double) ring_bytes * (double) (miss * c.bytes) / (double) missing_total);
            size_t add = std::min(miss, share / c.bytes);
            if (add == 0) continue;
            c.cap += add;
            c.key_of.resize(c.cap, -1);
            c.last.resize(c.cap, 0);
            added_total += add;
        }
        n_ring_slots = added_total;
        ring_borrowed = added_total > 0;
    }

    void release_ring() {
        if (!ring_borrowed) return;
        for (auto & c : classes) {
            for (size_t s = c.base_cap; s < c.cap; ++s) {
                if (c.key_of[s] >= 0) slot_of[c.key_of[s]] = -1;
            }
            c.cap = c.base_cap;
            c.key_of.resize(c.cap);
            c.last.resize(c.cap);
        }
        ring_borrowed = false;
    }

    bool has(int32_t il, int32_t e) const {
        return slot_of[il * n_expert + e] >= 0;
    }

    void use(int32_t il, int32_t e, double n) {
        int32_t k = il * n_expert + e;
        double now = tick / half_life;
        rank[k] = now + std::log2(std::exp2(rank[k] - now) + n);
        int32_t s = slot_of[k];
        if (s >= 0) classes[class_of[il]].last[s] = tick;
    }

    void read(int32_t il, int32_t e) {
        auto & c = classes[class_of[il]];
        int32_t res = -1;
        for (int32_t s = 0; s < (int32_t) c.cap; ++s) {
            if (c.key_of[s] < 0) { res = s; break; }
            if (c.last[s] != tick && (res < 0 || rank[c.key_of[s]] < rank[c.key_of[res]])) res = s;
        }
        if (res < 0) return;
        if (c.key_of[res] >= 0) slot_of[c.key_of[res]] = -1;
        int32_t k = il * n_expert + e;
        c.key_of[res] = k;
        c.last[res] = tick;
        slot_of[k] = res;
        n_read++;
        bytes_read += c.bytes;
    }

    void restart(const std::vector<float> & uses, int32_t n_used) {
        double n_use = 0.25 * n_used * half_life_tokens / std::log(2.0);
        for (int32_t il = 0; il < n_layer; ++il) {
            double sum = 0;
            for (int32_t e = 0; e < n_expert; ++e) sum += uses[il * n_expert + e];
            for (int32_t e = 0; e < n_expert; ++e) {
                rank[il * n_expert + e] = sum > 0.0 ? tick / half_life + std::log2(uses[il * n_expert + e] / sum * n_use) : -1e300;
            }
        }
    }
};

struct Config {
    double cache_mib = 1536;
    double borrow_mib = 4010;
    double pool_mib = 23808;
    double ra_mib = 512;
    int32_t n_whole = 8;
    bool per_layer_whole = false;
    int32_t n_guess = 16;
    int32_t n_prefetch = 3;
    bool adapt = false;
    double wait_us_per_read = 295.0;
    double wait_us_per_demand_read = 450.0;
    double upload_us_per_exp = 72.0; // unoverlapped penalty estimate
};

struct TurnStats {
    int64_t tokens = 0;
    size_t small_hits = 0, small_misses = 0;
    size_t pool_hit = 0, pool_read = 0;
    size_t pool_read_demand = 0, pool_read_pf = 0;
    size_t pf = 0, pf_used = 0, pf_wasted = 0;
    int64_t borrow_fills = 0;
    double est_stall_ms = 0;
};

static std::vector<TurnStats> run_sim(const Trace & tr, const Config & cfg, bool print_turns = false) {
    // Replicate llama-moe-cache.cpp group budget allocation with borrow_mib.
    size_t ng = tr.groups.size();
    double tot_b = 0;
    for (const auto & g : tr.groups) tot_b += (double) g.host_bytes;
    double target_b = (cfg.cache_mib + cfg.borrow_mib) * 1048576.0;
    std::vector<int32_t> order(ng);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return tr.groups[a].host_bytes > tr.groups[b].host_bytes; });
    std::vector<int32_t> slots(ng, 0);
    std::vector<bool> is_borrowed(ng, false);
    double rem_borrow = cfg.borrow_mib * 1048576.0;
    for (int32_t ig : order) {
        const auto & g = tr.groups[ig];
        uint64_t eb = g.expert_bytes();
        int32_t full = (int32_t) (g.layers.size() * g.n_expert);
        double share = target_b * (double) g.host_bytes / tot_b;
        int32_t cap = std::min(full, std::max(10, (int32_t) (share / eb)));
        if (rem_borrow >= (double) g.host_bytes * 0.15 && (double) cap * eb <= rem_borrow + 128e6) {
            is_borrowed[ig] = true;
            rem_borrow -= (double) cap * eb;
        }
        slots[ig] = cap;
    }
    // Better match actual borrowed slots if rem_borrow is close.
    std::vector<int32_t> gof(tr.n_layer, -1);
    std::vector<VramGroup> vg(ng);
    for (size_t ig = 0; ig < ng; ++ig) {
        vg[ig].init(tr.n_layer, tr.n_expert, slots[ig], is_borrowed[ig]);
        for (int32_t il : tr.groups[ig].layers) gof[il] = (int32_t) ig;
    }

    HostPool hp;
    hp.init(tr, cfg.pool_mib, cfg.ra_mib, cfg.n_whole, cfg.per_layer_whole);

    // Track large-batch adoption counts.
    std::vector<float> batch_uses((size_t) tr.n_layer * tr.n_expert, 0.0f);
    bool in_large = false;
    bool prev_small = false;
    int32_t prev_il = 999;
    int64_t hold_gen = 0;

    std::vector<TurnStats> turns;
    TurnStats cur;
    size_t prev_hit = 0, prev_read = 0, prev_pf_used = 0, prev_pf_wasted = 0;

    int32_t act_guess = cfg.n_guess;
    int32_t act_pf = cfg.n_prefetch;
    int64_t win_tok = 0, win_rd = 0, win_pf = 0, win_pf_u = 0;
    int64_t cooldown = 0;

    auto finish_turn = [&]() {
        if (cur.tokens == 0 && cur.small_hits + cur.small_misses == 0) return;
        size_t pu = 0, pw = 0;
        for (const auto & g : vg) { pu += g.pf_used; pw += g.pf_wasted; }
        cur.pool_hit = hp.n_hit - prev_hit;
        cur.pool_read = hp.n_read - prev_read;
        cur.pf_used = pu - prev_pf_used;
        cur.pf_wasted = pw - prev_pf_wasted;
        prev_hit = hp.n_hit;
        prev_read = hp.n_read;
        prev_pf_used = pu;
        prev_pf_wasted = pw;
        turns.push_back(cur);
        if (print_turns) {
            size_t sn = cur.small_hits + cur.small_misses;
            printf("  turn %zu: tok=%ld hit=%.2f%% pool_h=%zu pool_r=%zu (dem=%zu pf=%zu) pf=%zu used=%zu (%.1f%%) waste=%zu bf=%ld\n",
                turns.size() - 1, (long) cur.tokens, sn ? 100.0 * cur.small_hits / sn : 0.0,
                cur.pool_hit, cur.pool_read, cur.pool_read_demand, cur.pool_read_pf,
                cur.pf, cur.pf_used, cur.pf ? 100.0 * cur.pf_used / cur.pf : 0.0,
                cur.pf_wasted, (long) cur.borrow_fills);
        }
        cur = TurnStats{};
    };

    for (size_t i = 0; i < tr.recs.size(); ++i) {
        const Rec & r = tr.recs[i];
        if (r.il & 0x10000) continue; // handled with preceding lookup
        int32_t il = r.il;
        int32_t nt = (int32_t) (r.ids.size() / r.n_used);
        if (nt > 8) {
            if (prev_small) {
                finish_turn();
                hp.release_ring();
                for (auto & g : vg) if (g.borrowed) g.bank_valid = false;
                prev_small = false;
            }
            if (!in_large) {
                std::fill(batch_uses.begin(), batch_uses.end(), 0.0f);
                in_large = true;
            }
            for (int32_t e : r.ids) batch_uses[il * tr.n_expert + e] += 1.0f;
            continue;
        }
        // Small ubatch (decode)
        if (in_large) {
            hp.restart(batch_uses, r.n_used);
            in_large = false;
        }
        prev_small = true;
        if (il <= prev_il) {
            cur.tokens += nt;
            if (cfg.adapt && ++win_tok >= 32) {
                if (cooldown > 0) cooldown--;
                else {
                    double rd_per_tok = (double) win_rd / win_tok;
                    double pf_rate = win_pf > 0 ? (double) win_pf_u / win_pf : 0.0;
                    if (rd_per_tok > 3.5) { act_guess = std::min(cfg.n_guess, 16); act_pf = std::min(cfg.n_prefetch, 3); }
                    else if (pf_rate < 0.55) { act_pf = std::max(1, act_pf - 1); }
                    else if (pf_rate > 0.72) { act_pf = std::min(cfg.n_prefetch, 3); }
                    cooldown = 2;
                }
                win_tok = win_rd = win_pf = win_pf_u = 0;
            }
        }
        prev_il = il;

        int32_t ig = gof[il];
        if (ig < 0) continue;
        VramGroup & g = vg[ig];
        if (g.borrowed && !g.bank_valid) {
            g.reset_slots(g.n_slots);
            cur.borrow_fills++;
        }
        hp.borrow_ring();
        hp.tick++;
        for (int32_t e : r.ids) hp.use(il, e, 1.0);

        if (++g.seen_gen == 0) { std::fill(g.seen.begin(), g.seen.end(), 0); g.seen_gen = 1; }
        std::vector<int32_t> uniq;
        for (int32_t e : r.ids) {
            if (g.seen[e] != g.seen_gen) { g.seen[e] = g.seen_gen; uniq.push_back(e); }
        }
        std::vector<int32_t> misses;
        for (int32_t e : uniq) {
            int32_t k = il * tr.n_expert + e;
            g.use(il, k);
            int32_t s = g.slot_of[k];
            if (s >= 0) {
                if (g.prefetched[s]) { g.prefetched[s] = 0; g.pf_used++; win_pf_u++; }
                g.move(s, VramGroup::class_of_crf(g.crf[k]));
                cur.small_hits++;
            } else {
                misses.push_back(e);
            }
        }
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            int32_t s = g.victim(il);
            if (g.key_of[s] >= 0) g.slot_of[g.key_of[s]] = -1; else g.n_filled++;
            if (g.prefetched[s]) { g.prefetched[s] = 0; g.pf_wasted++; }
            int32_t k = il * tr.n_expert + e;
            g.key_of[s] = k;
            g.slot_of[k] = s;
            g.move(s, VramGroup::class_of_crf(g.crf[k]));
            cur.small_misses++;
            if (hp.has(il, e)) hp.n_hit++;
            else { hp.read(il, e); cur.pool_read_demand++; win_rd++; }
        }
        g.clock[il] += nt;

        // Speculative guess record right after this lookup.
        if (i + 1 < tr.recs.size() && (tr.recs[i + 1].il & 0x10000) && act_guess > 0) {
            const Rec & gr = tr.recs[i + 1];
            int32_t nx = gr.il & 0xffff;
            int32_t ng_rec = gr.n_used;
            int32_t ng_lim = std::min(act_guess, ng_rec);
            int32_t nig = gof[nx];
            if (nig >= 0) {
                VramGroup & ng_v = vg[nig];
                hold_gen++;
                for (int32_t e : r.ids) {
                    int32_t s = g.slot_of[il * tr.n_expert + e];
                    if (s >= 0) g.hold[s] = hold_gen;
                }
                for (int32_t t = 0; t < nt; ++t) {
                    for (int32_t j = 0; j < ng_lim && (size_t) (t * ng_rec + j) < gr.ids.size(); ++j) {
                        int32_t e = gr.ids[t * ng_rec + j];
                        int32_t s = ng_v.slot_of[nx * tr.n_expert + e];
                        if (s >= 0) ng_v.hold[s] = hold_gen;
                    }
                }
                int32_t np = 0;
                for (int32_t t = 0; t < nt; ++t) {
                    for (int32_t j = 0; j < ng_lim && (size_t) (t * ng_rec + j) < gr.ids.size(); ++j) {
                        int32_t e = gr.ids[t * ng_rec + j];
                        if (ng_v.slot_of[nx * tr.n_expert + e] >= 0) continue;
                        bool in_pool = hp.has(nx, e);
                        if (!in_pool) { hp.read(nx, e); cur.pool_read_pf++; win_rd++; }
                        hp.use(nx, e, HostPool::guess_use);
                        if (!in_pool) continue;
                        if (np >= act_pf || j >= tr.n_expert_used) continue;
                        int32_t s = ng_v.prefetch(nx, e, hold_gen);
                        if (s < 0) break;
                        np++;
                        cur.pf++;
                        win_pf++;
                    }
                }
            }
        }
    }
    finish_turn();
    return turns;
}

static void summarize(const char * label, const std::vector<TurnStats> & ts) {
    size_t sh = 0, sm = 0, ph = 0, pr = 0, prd = 0, prp = 0, pf = 0, pfu = 0, pfw = 0;
    int64_t tok = 0;
    for (const auto & t : ts) {
        tok += t.tokens; sh += t.small_hits; sm += t.small_misses;
        ph += t.pool_hit; pr += t.pool_read; prd += t.pool_read_demand; prp += t.pool_read_pf;
        pf += t.pf; pfu += t.pf_used; pfw += t.pf_wasted;
    }
    printf("%-24s tok=%ld hit=%.2f%% pool_h=%zu pool_r=%zu (dem=%zu pf=%zu, %.2f/tok) pf=%zu used=%.1f%%\n",
        label, (long) tok, 100.0 * sh / std::max<size_t>(1, sh + sm),
        ph, pr, prd, prp, (double) pr / std::max<int64_t>(1, tok),
        pf, 100.0 * pfu / std::max<size_t>(1, pf));
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: adapt_sim TRACE.mct [pool_mib] [cache_mib] [borrow_mib] [ra_mib]\n");
        return 1;
    }
    Trace tr;
    if (!load_trace(argv[1], tr)) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    Config base;
    if (argc > 2) base.pool_mib = atof(argv[2]);
    if (argc > 3) base.cache_mib = atof(argv[3]);
    if (argc > 4) base.borrow_mib = atof(argv[4]);
    if (argc > 5) base.ra_mib = atof(argv[5]);
    printf("trace=%s recs=%zu layers=%d used=%d groups=%zu pool=%.0fMiB cache=%.0fMiB borrow=%.0fMiB ra=%.0fMiB\n",
        argv[1], tr.recs.size(), tr.n_layer, tr.n_expert_used, tr.groups.size(),
        base.pool_mib, base.cache_mib, base.borrow_mib, base.ra_mib);

    printf("\n=== VALIDATION (class-whole=8, G=16, P=3) ===\n");
    auto vt = run_sim(tr, base, true);
    summarize("class-w8 G=16 P=3", vt);

    printf("\n=== Q1: CLASS-WHOLE vs PER-LAYER-WHOLE (G=16, P=3) ===\n");
    for (int w : { 0, 2, 8 }) {
        Config c = base; c.per_layer_whole = false; c.n_whole = w;
        char lab[32]; snprintf(lab, sizeof(lab), "class-w%d G=16 P=3", w);
        summarize(lab, run_sim(tr, c));
    }
    for (int k : { 2, 4, 6, 8, 10, 12 }) {
        Config c = base; c.per_layer_whole = true; c.n_whole = k;
        char lab[32]; snprintf(lab, sizeof(lab), "layer-w%d G=16 P=3", k);
        summarize(lab, run_sim(tr, c));
    }

    printf("\n=== Q2: GUESS/PREFETCH GRID (class-w8) across pool sizes ===\n");
    for (double pm : { base.pool_mib, 18432.0, 16384.0, 12288.0 }) {
        if (pm > base.pool_mib) continue;
        printf("--- pool=%.0f MiB ---\n", pm);
        for (int g : { 0, 4, 8, 12, 16, 24 }) {
            for (int p : { 0, 1, 2, 3 }) {
                if (g == 0 && p > 0) continue;
                Config c = base; c.pool_mib = pm; c.n_guess = g; c.n_prefetch = p;
                char lab[32]; snprintf(lab, sizeof(lab), "G=%2d P=%d", g, p);
                summarize(lab, run_sim(tr, c));
            }
        }
        Config ca = base; ca.pool_mib = pm; ca.n_guess = 16; ca.n_prefetch = 3; ca.adapt = true;
        summarize("ADAPT(<=16,<=3)", run_sim(tr, ca));
    }
    return 0;
}
