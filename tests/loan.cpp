// Randomized content check for the scratch loan: every bank slot must always hold its latest upload.
#undef NDEBUG
#include "loan.hpp"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <cassert>
#include <cstring>
#include <random>
#include <vector>

int main() {
    constexpr size_t mib = 1 << 20, slots = 64, experts = 512;
    constexpr size_t strides[] = {256*1024 + 32, 160*1024 + 32}, stride = strides[0];
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    ggml_tensor * two[2];
    auto type = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_ptr banks(ggml_backend_buft_alloc_buffer(type, 2*slots*stride));
    ggml_backend_buffer_ptr arena(ggml_backend_buft_alloc_buffer(type, 128*mib));
    ggml_backend_buffer_ptr other(ggml_backend_buft_alloc_buffer(type, 128*mib));
    for (int b = 0; b < 2; ++b) {
        two[b] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I8, strides[b], 1, slots);
        auto * base = static_cast<char *>(ggml_backend_buffer_get_base(banks.get())) + b*slots*stride;
        assert(ggml_backend_tensor_alloc(banks.get(), two[b], base) == GGML_STATUS_SUCCESS);
    }
    auto * bank = two[0];

    ggml_backend stream{};
    size_t syncs = 0;
    stream.context = &syncs;
    stream.iface.synchronize = [](auto b) { ++*static_cast<size_t *>(b->context); };

    std::mt19937 rng(7);
    std::vector<uint8_t> hosts[2];
    for (int b = 0; b < 2; ++b) {
        hosts[b].resize(experts*strides[b]);
        for (auto & x : hosts[b]) x = rng();
    }
    auto & host = hosts[0];
    std::vector<int> held[2] = {std::vector<int>(slots, -1), std::vector<int>(slots, -1)};
    const auto check = [&] {
        for (int b = 0; b < 2; ++b)
            for (size_t s = 0; s < slots; ++s)
                if (held[b][s] >= 0) assert(!std::memcmp(static_cast<uint8_t *>(two[b]->data)+s*strides[b],
                                                         &hosts[b][held[b][s]*strides[b]], strides[b]));
    };
    // A graph may scribble over everything below its extent at any time after binding.
    const auto graph = [&](ram_loan & loan, ggml_backend_buffer_t buf, size_t extent) {
        loan.bind(buf, extent);
        std::memset(ggml_backend_buffer_get_base(buf), rng(), extent);
    };

    ram_loan loan;
    uint64_t opened_saves = 0, full = 0;
    assert(!loan.upload(&stream, bank, host.data(), 0, stride) && !loan.stats.sent_bytes);
    loan.enabled = true;
    uint64_t logical = 0;
    const auto step = [&] {
        const int b = rng()%2;
        const size_t n = 1 + rng()%3, s = rng()%(slots-n+1), stride = strides[b];
        // Skew reuse so that the bank misses but recent evictions are still in scratch.
        const size_t e = rng()%8 ? rng()%160 : rng()%(experts-n+1);
        assert(loan.upload(&stream, two[b], &hosts[b][e*stride], s*stride, n*stride));
        for (size_t i = 0; i < n; ++i) held[b][s+i] = e+i;
        logical += n*stride;
        assert(logical == loan.stats.sent_bytes + loan.stats.restored_bytes);
    };
    for (int i = 0; i < 200; ++i) step(); // No bound graph: ownership only.
    check();
    assert(!loan.stats.opened && !loan.stats.saved_bytes);

    for (int round = 0; round < 60; ++round) {
        graph(loan, round%7 == 6 ? other.get() : arena.get(), 1*mib + rng()%(3*mib));
        for (int i = 0; i < 200; ++i) step();
        check();
        if (round%5 == 4) {
            // A wide graph takes the whole arena, including slices saved above.
            const auto before = syncs;
            // More was saved than fits, so slots were recycled.
            full += loan.stats.saved_bytes-opened_saves > loan.capacity();
            graph(loan, arena.get(), 128*mib);
            assert(!loan.capacity() && syncs > before);
            const auto saved = loan.stats.saved_bytes;
            for (int i = 0; i < 20; ++i) step();
            check();
            assert(loan.stats.saved_bytes == saved);
            opened_saves = saved;
        }
    }
    assert(full >= 10 && loan.stats.restored > 1000 && loan.stats.revoked >= 12 && loan.stats.opened > loan.stats.revoked - 1);

    // A small growth inside the margin keeps the loan; replacing the arena drops it.
    graph(loan, arena.get(), 2*mib);
    step();
    const auto revoked = loan.stats.revoked;
    graph(loan, arena.get(), 3*mib);
    assert(loan.stats.revoked == revoked && loan.capacity());
    loan.bind(nullptr, 0);
    assert(loan.stats.revoked == revoked+1 && !loan.capacity());
    step();
    check();

    // A smaller graph later extends the loan downward without dropping entries.
    graph(loan, arena.get(), 24*mib);
    step();
    const auto small = loan.capacity(), dropped = loan.stats.revoked;
    graph(loan, arena.get(), 1*mib);
    for (int i = 0; i < 2000; ++i) {
        step();
        if (i%100 == 0) graph(loan, arena.get(), 1*mib);
    }
    check();
    assert(loan.capacity() == small + 23*mib && loan.stats.revoked == dropped);

    // Unsupported writes disable lending instead of risking stale contents.
    graph(loan, arena.get(), 2*mib);
    step();
    assert(!loan.upload(&stream, bank, host.data(), 1, stride) && !loan.enabled && !loan.capacity());
}
