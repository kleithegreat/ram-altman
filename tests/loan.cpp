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
    constexpr size_t mib = 1 << 20, stride = 96*1024 + 32, slots = 64, experts = 512;
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    auto * bank = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I8, stride, 1, slots);
    auto type = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_ptr banks(ggml_backend_buft_alloc_buffer(type, slots*stride + 4096));
    ggml_backend_buffer_ptr arena(ggml_backend_buft_alloc_buffer(type, 96*mib));
    ggml_backend_buffer_ptr other(ggml_backend_buft_alloc_buffer(type, 96*mib));
    assert(ggml_backend_tensor_alloc(banks.get(), bank, ggml_backend_buffer_get_base(banks.get())) == GGML_STATUS_SUCCESS);

    ggml_backend stream{};
    size_t syncs = 0;
    stream.context = &syncs;
    stream.iface.synchronize = [](auto b) { ++*static_cast<size_t *>(b->context); };

    std::mt19937 rng(7);
    std::vector<uint8_t> host(experts*stride);
    for (auto & x : host) x = rng();
    std::vector<int> held(slots, -1);
    const auto check = [&] {
        for (size_t s = 0; s < slots; ++s)
            if (held[s] >= 0) assert(!std::memcmp(static_cast<uint8_t *>(bank->data)+s*stride, &host[held[s]*stride], stride));
    };
    // A graph may scribble over everything below its extent at any time after binding.
    const auto graph = [&](ram_loan & loan, ggml_backend_buffer_t buf, size_t extent) {
        loan.bind(buf, extent);
        std::memset(ggml_backend_buffer_get_base(buf), rng(), extent);
    };

    ram_loan loan;
    assert(!loan.upload(&stream, bank, host.data(), 0, stride) && !loan.stats.sent_bytes);
    loan.enabled = true;
    uint64_t logical = 0;
    const auto step = [&] {
        const size_t n = 1 + rng()%3, s = rng()%(slots-n+1);
        // Skew reuse so that the bank misses but recent evictions are still in scratch.
        const size_t e = rng()%8 ? rng()%160 : rng()%(experts-n+1);
        assert(loan.upload(&stream, bank, &host[e*stride], s*stride, n*stride));
        for (size_t i = 0; i < n; ++i) held[s+i] = e+i;
        logical += n*stride;
        assert(logical == loan.stats.sent_bytes + loan.stats.restored_bytes);
    };
    for (int i = 0; i < 200; ++i) step(); // No bound graph: ownership only.
    check();
    assert(!loan.stats.opened && !loan.stats.saved_bytes);

    for (int round = 0; round < 60; ++round) {
        graph(loan, round%7 == 6 ? other.get() : arena.get(), 1*mib + rng()%(3*mib));
        for (int i = 0; i < 60; ++i) step();
        check();
        if (round%5 == 4) {
            // A wide graph takes the whole arena, including slices saved above.
            const auto before = syncs;
            graph(loan, arena.get(), 96*mib);
            assert(!loan.capacity() && syncs > before);
            const auto saved = loan.stats.saved_bytes;
            for (int i = 0; i < 20; ++i) step();
            check();
            assert(loan.stats.saved_bytes == saved);
        }
    }
    assert(loan.stats.restored > 1000 && loan.stats.revoked >= 12 && loan.stats.opened > loan.stats.revoked - 1);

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

    // Unsupported writes disable lending instead of risking stale contents.
    graph(loan, arena.get(), 2*mib);
    step();
    assert(!loan.upload(&stream, bank, host.data(), 1, stride) && !loan.enabled && !loan.capacity());
}
