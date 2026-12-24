// Offline single-device IQ3_XXS cache replay. See docs/archive/wave5.md.
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "policy.inc"

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid or unsupported cache trace/budget");
}

template<class T> T read(std::istream & in) {
    T value;
    require(bool(in.read(reinterpret_cast<char *>(&value), sizeof(value))));
    return value;
}

struct group {
    moe_cache_lru policy;
    size_t bytes;
    std::array<size_t, 3> strides;
    std::vector<int> owners;
    int base, expanded;

    void lend() {
        auto & p = policy;
        require(p.n_slots == base && expanded >= base);
        if (expanded == base) return;
        for (auto * map : p.slot_map) {
            if (map) std::replace(map, map+256, base, expanded);
        }
        p.n_slots = p.empty = expanded;
        p.key_of.resize(expanded, -1);
        p.list_of.resize(expanded, 0);
        p.prev.resize(expanded);
        p.next.resize(expanded);
        for (int s = expanded-1; s >= base; --s) {
            p.prev[s] = -1;
            p.next[s] = p.head[0];
            if (p.head[0] >= 0) p.prev[p.head[0]] = s;
            else p.tail[0] = s;
            p.head[0] = s;
        }
    }

    size_t reclaim() {
        auto & p = policy;
        require(p.n_slots == expanded);
        size_t dropped = 0;
        for (int s = base; s < expanded; ++s) {
            const int key = p.key_of[s];
            if (key >= 0) {
                require(p.slot_map[p.key_layer(key)][p.key_expert(key)] == s);
                ++dropped;
                --p.n_filled;
            }
            const int c = p.list_of[s];
            if (p.prev[s] < 0) p.head[c] = p.next[s];
            else p.next[p.prev[s]] = p.next[s];
            if (p.next[s] < 0) p.tail[c] = p.prev[s];
            else p.prev[p.next[s]] = p.prev[s];
        }
        for (auto * map : p.slot_map) {
            if (map) for (int e = 0; e < 256; ++e) if (map[e] >= base) map[e] = base;
        }
        p.n_slots = p.empty = base;
        p.key_of.resize(base);
        p.list_of.resize(base);
        p.prev.resize(base);
        p.next.resize(base);
        int linked = 0, filled = 0;
        for (int c = 0; c < p.n_class; ++c) {
            int prev = -1;
            for (int s = p.head[c]; s >= 0; s = p.next[s]) {
                require(s < base && p.prev[s] == prev && p.list_of[s] == c && ++linked <= base);
                prev = s;
                const int key = p.key_of[s];
                if (key >= 0) {
                    require(p.slot_map[p.key_layer(key)][p.key_expert(key)] == s);
                    ++filled;
                }
            }
            require(prev == p.tail[c]);
        }
        require(linked == base && filled == p.n_filled);
        return dropped*bytes;
    }
};

// Replay the live FIFO independently, identifying slices by (layer, expert, tensor).
struct fifo {
    size_t capacity = 0, end = 0, saved = 0, restored = 0, hits = 0, forwarded = 0;
    std::deque<std::pair<size_t, int>> entries;
    std::array<bool, 40*256*3> present{};

    void upload(group & g, int layer, const std::vector<moe_cache_lru::fill> & fills) {
        for (int ip = 0; ip < 3; ++ip) {
            size_t size = g.strides[ip];
            require(size <= capacity);
            for (auto f : fills) {
                int old = g.owners.at(f.slot)*3 + ip;
                if (old >= 0 && !present[old]) {
                    size_t left = capacity - end%capacity;
                    if (left < size) end += left;
                    entries.emplace_back(end, old);
                    present[old] = true;
                    end += size;
                    saved += size;
                    while (end-entries.front().first > capacity) {
                        present[entries.front().second] = false;
                        entries.pop_front();
                    }
                }
                if (present[(layer*256+f.expert)*3+ip]) {
                    restored += size;
                    ++hits;
                } else {
                    forwarded += size;
                }
            }
        }
        for (auto f : fills) g.owners[f.slot] = layer*256+f.expert;
    }
};

int number(const char * s) {
    size_t n;
    int result = std::stoi(s, &n);
    require(!s[n] && result >= 0 && result <= 65536);
    return result;
}
}

int main(int argc, char ** argv) try {
    if (argc != 4 && argc < 6) throw std::runtime_error(
        "usage: cache-replay routes.bin budget-MiB half-life-tokens (0 = LRU) [decode-steps loan-MiB [fifo-steps ...]]");
    std::ifstream in(argv[1], std::ios::binary);
    const int mib = number(argv[2]);
    const int half_life = number(argv[3]);
    const int steps = argc >= 6 ? number(argv[4]) : 0;
    const int loan = argc == 6 ? number(argv[5]) : 0;
    int active = 0;
    std::deque<size_t> starts;
    fifo victims;
    if (argc >= 7) {
        victims.capacity = number(argv[5])*1048576ULL;
        for (int i = 6; i < argc; ++i) {
            const int window = number(argv[i]);
            require(victims.capacity && window > 0 && window <= steps-active);
            starts.push_back(size_t(active)*40);
            active += window;
        }
    }
    require(half_life <= 128 && (!loan || steps));
    require(mib >= 512 && read<uint32_t>(in) == 0x3154434d && read<int>(in) == 41 && read<int>(in) == 8);
    const int count = read<int>(in);
    require(count > 0 && count <= 40);
    std::vector<group> groups(count);
    std::array<group *, 40> layers{};
    std::array<std::array<int, 256>, 40> slots;
    size_t host = 0, total = 0, allocated = 0, extra = 0;
    for (auto & g : groups) {
        require(read<int>(in) == 0 && read<int>(in) == 256);
        const int n = read<int>(in);
        require(n > 0 && n <= 40);
        for (int i = 0; i < n; ++i) {
            int l = read<int>(in);
            require(l >= 0 && l < 40 && !layers[l]);
            layers[l] = &g;
        }
        const double split = read<double>(in);
        require(split >= 1 && split <= 1e15 && split == read<double>(in));
        size_t bytes = read<uint64_t>(in);
        size_t device = read<uint64_t>(in);
        require(!total || total == device);
        total = device;
        require(read<uint64_t>(in) == 128 && read<int>(in) == 3);
        g.bytes = 0;
        for (int i = 0; i < 3; ++i) {
            size_t size = read<uint64_t>(in);
            require(size && size <= 1048576 && size % 128 == 0);
            g.strides[i] = size;
            g.bytes += size;
        }
        require(bytes == g.bytes*256*n && total >= bytes);
        host += bytes;
        const size_t budget = size_t(double(mib*1048576ULL)*split/split*bytes/total);
        const int capacity = g.base = std::min(n*256, int(budget/g.bytes)-1);
        const int added = int(double(loan*1048576ULL)*bytes/total/g.bytes);
        g.expanded = std::min(n*256, capacity+added);
        require(capacity >= 8);
        if (active) g.owners.assign(capacity, -1);
        allocated += (capacity+1)*g.bytes;
        extra += (g.expanded-capacity)*g.bytes;
        g.policy.init(41, 256, capacity);
        g.policy.half_life = half_life;
        for (int l = 0; l < 40; ++l) {
            if (layers[l] != &g) continue;
            slots[l].fill(capacity);
            g.policy.slot_map[l] = slots[l].data();
        }
    }
    require(total == host && allocated <= mib*1048576ULL && extra <= loan*1048576ULL);
    const auto start = in.tellg();
    in.seekg(0, std::ios::end);
    const auto decode = in.tellg() - std::streamoff(steps)*40*44;
    require(decode >= start);
    in.seekg(start);
    std::vector<moe_cache_lru::fill> fills, cpu;
    size_t lookups = 0, hits = 0, misses = 0, bytes = 0, calls = 0;
    size_t prefix = 0, decode_lookups = 0;
    while (in.peek() != EOF) {
        if (in.tellg() == decode) {
            prefix = bytes;
            for (auto & g : groups) g.lend();
        }
        const bool single = in.tellg() >= decode;
        int l = read<int>(in);
        require(l >= 0 && l < 40 && layers[l] && read<int>(in) == 8);
        int n = read<int>(in);
        require(n > 0 && n <= 256 && n % 8 == 0);
        if (single) {
            require(n == 8 && l == int(decode_lookups%40));
            if (!starts.empty() && decode_lookups == starts.front()) {
                starts.pop_front();
                victims.entries.clear();
                victims.end = 0;
                victims.present.fill(false);
                for (auto & g : groups) std::fill(g.owners.begin(), g.owners.end(), -1);
            }
            ++decode_lookups;
        }
        group & g = *layers[l];
        require(n <= g.policy.n_slots);
        int ids[256];
        for (int i = 0; i < n; ++i) {
            ids[i] = read<int>(in);
            require(ids[i] >= 0 && ids[i] < 256);
        }
        size_t hit;
        require(g.policy.plan(l, ids, n, n/8, 8, 0, [](size_t) { return size_t(0); }, fills, cpu, hit));
        if (single && decode_lookups <= size_t(active)*40) victims.upload(g, l, fills);
        ++lookups;
        hits += hit;
        misses += fills.size();
        bytes += fills.size()*g.bytes;
        for (size_t i = 0; i < fills.size(); ++i) {
            if (!i || fills[i].slot != fills[i-1].slot+1 || fills[i].expert != fills[i-1].expert+1) calls += 3;
        }
    }
    require(lookups && in.eof() && !in.bad() && decode_lookups == size_t(steps)*40);
    size_t dropped = 0;
    for (auto & g : groups) dropped += g.reclaim();
    require(dropped <= extra);
    std::printf("{");
    if (active) {
        std::printf("\"fifo\":{\"capacity\":%zu,\"steps\":%d,\"saved\":%zu,\"restored\":%zu,\"hits\":%zu,\"active_h2d\":%zu},",
                    victims.capacity, active, victims.saved, victims.restored, victims.hits, victims.forwarded);
    }
    std::printf("\"cache_mib\":%d,\"half_life\":%d,\"allocated\":%zu,\"lookups\":%zu,"
                "\"hits\":%zu,\"misses\":%zu,\"uploads_bytes\":%zu,\"calls\":%zu,"
                "\"steps\":%d,\"loan_mib\":%d,\"extra_bytes\":%zu,\"decode_bytes\":%zu,\"discarded_bytes\":%zu}\n",
                mib, half_life, allocated, lookups, hits, misses, bytes, calls, steps, loan, extra, steps ? bytes-prefix : 0,
                dropped);
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
