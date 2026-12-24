// Diagnostic for one fresh, sequential Qwen4 Q8_0 request; see docs/archive/wave5.md.
#include "llama-batch.h"
#include "ggml-backend-impl.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string_view>
#include <vector>

namespace {
template<class F> F next(const char * name) {
    auto fn = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
    GGML_ASSERT(fn);
    return fn;
}

void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char * msg = "unknown error";
    cuGetErrorString(result, &msg);
    GGML_ABORT("kv-growth: %s", msg);
}

struct span {
    CUdeviceptr addr;
    size_t bytes;
};

struct region {
    CUdeviceptr start;
    size_t stride, padding, capacity, mapped;
};

struct arena {
    ggml_backend_buffer_t buffer = nullptr;
    CUdeviceptr base = 0;
    CUmemAllocationProp prop{};
    size_t granule = 0, rows = 0, total = 0;
    std::vector<region> tensors;
    std::vector<span> pages;

    size_t round(size_t n) const { return (n + granule - 1) / granule * granule; }

    void grow(size_t end) {
        for (auto & t : tensors) {
            const size_t need = round(end*t.stride + t.padding);
            GGML_ASSERT(need <= t.capacity);
            if (need <= t.mapped) continue;
            const span s{t.start+t.mapped, need-t.mapped};
            CUmemGenericAllocationHandle h;
            check(cuMemCreate(&h, s.bytes, &prop, 0));
            check(cuMemMap(s.addr, s.bytes, 0, h, 0));
            check(cuMemRelease(h));
            CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
            check(cuMemSetAccess(s.addr, s.bytes, &access, 1));
            check(cuMemsetD8(s.addr, 0, s.bytes));
            pages.push_back(s);
            total += s.bytes;
            t.mapped = need;
        }
    }
};

arena caches[2];
size_t committed = 0, processed = 0;
bool trimming = false;

arena & lookup(ggml_backend_buffer_t buf) {
    for (auto & a : caches) if (a.buffer == buf) return a;
    GGML_ABORT("unknown KV buffer");
}

void * base(ggml_backend_buffer_t buf) {
    return reinterpret_cast<void *>(lookup(buf).base);
}

void clear(ggml_backend_buffer_t buf, uint8_t value) {
    GGML_ASSERT(value == 0 && cudaSetDevice(0) == cudaSuccess);
    check(cuCtxSynchronize());
    for (auto s : lookup(buf).pages) check(cuMemsetD8(s.addr, 0, s.bytes));
    check(cuCtxSynchronize());
}
}

extern "C" bool ram_trim_active() {
    return trimming;
}

#include "victim.hpp"

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    static auto fn = next<decltype(&ggml_backend_alloc_ctx_tensors_from_buft)>("ggml_backend_alloc_ctx_tensors_from_buft");
    auto * first = ggml_get_first_tensor(ctx);
    std::string_view name = first ? first->name : "";
    const bool idx = name.starts_with("cache_idx_k_l");
    if (!idx && !name.starts_with("cache_k_l")) return fn(ctx, buft);

    auto & a = caches[idx];
    GGML_ASSERT(ggml_get_no_alloc(ctx) && !a.buffer && std::string_view(ggml_backend_buft_name(buft)) == "CUDA0");
    GGML_ASSERT(cudaSetDevice(0) == cudaSuccess);
    a.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    a.prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
    check(cuMemGetAllocationGranularity(&a.granule, &a.prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    GGML_ASSERT(a.granule % ggml_backend_buft_get_alignment(buft) == 0);
    a.rows = first->ne[1];
    GGML_ASSERT(a.rows && a.rows <= 1048576 && a.rows % 256 == 0);
    size_t size = 0;
    for (auto * t = first; t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src) continue;
        std::string_view key = t->name;
        GGML_ASSERT(idx ? key.starts_with("cache_idx_k_l") : (key.starts_with("cache_k_l") || key.starts_with("cache_v_l")));
        GGML_ASSERT(t->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1);
        GGML_ASSERT(size_t(t->ne[1]) == a.rows && ggml_nbytes(t) == a.rows*t->nb[1]);
        const size_t bytes = ggml_backend_buft_get_alloc_size(buft, t);
        GGML_ASSERT(bytes >= ggml_nbytes(t));
        const size_t capacity = a.round(bytes);
        a.tensors.push_back({size, t->nb[1], bytes-ggml_nbytes(t), capacity, 0});
        size += capacity;
    }
    GGML_ASSERT(a.tensors.size() == (idx ? 10 : 20));
    check(cuMemAddressReserve(&a.base, size, 0, 0, 0));
    // Retain the native CUDA buffer identity and tensor callbacks; override only base and clear.
    auto * b = a.buffer = ggml_backend_buft_alloc_buffer(buft, 128);
    GGML_ASSERT(b);
    b->size = size;
    b->iface.get_base = base;
    b->iface.clear = clear;
    // CUDA init_tensor would memset quant padding in the unmapped tail; grow zeroes each page.
    b->usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    size_t i = 0;
    for (auto * t = first; t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src) {
            GGML_ASSERT(t->view_src->buffer == b);
            GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
        } else {
            auto & region = a.tensors.at(i++);
            region.start += a.base;
            GGML_ASSERT(ggml_backend_tensor_alloc(b, t, reinterpret_cast<void *>(region.start)) == GGML_STATUS_SUCCESS);
        }
    }
    b->usage = GGML_BACKEND_BUFFER_USAGE_ANY;
    std::fprintf(stderr, "probe: kv reserve %d %zu %zu %zu %zu\n", idx, a.rows, a.granule, size, a.tensors.size());
    return b;
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    static auto fn = next<decltype(&llama_process)>("llama_process");
    static const auto * owner = ctx;
    GGML_ASSERT(owner == ctx && type == LLAMA_PROCESS_TYPE_DECODE);
    const size_t rows = llama_n_ctx(ctx);
    GGML_ASSERT(llama_n_seq_max(ctx) == 1 && caches[0].rows == rows && caches[1].rows == rows);
    if (!batch->tokens.empty()) {
        const int pos = batch->tokens.front().pos[0];
        // common_init and common_context_can_seq_rm run two-token probes before the request.
        static unsigned resets = 0;
        if (pos == 0 && processed == 2 && resets < 2) {
            GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1);
            processed = 0;
            ++resets;
        }
        GGML_ASSERT(size_t(pos) == processed && processed + batch->tokens.size() <= rows);
        for (size_t i = 0; i < batch->tokens.size(); ++i) {
            auto & token = batch->tokens[i];
            GGML_ASSERT(token.seq_ids.size() == 1 && token.seq_ids.count(0) && size_t(token.pos[0]) == processed+i);
        }
        if (const char * start = std::getenv("RAM_TRIM_AT")) {
            char * last;
            const auto at = std::strtoul(start, &last, 10);
            GGML_ASSERT(*last == 0 && at > 2 && at < rows);
            if (processed >= at) {
                GGML_ASSERT((trimming || processed == at) && batch->tokens.size() == 1);
                trimming = true;
            }
        }
        processed += batch->tokens.size();
        const size_t end = std::min(rows, (processed+8191)/8192*8192);
        if (end > committed) {
            GGML_ASSERT(cudaSetDevice(0) == cudaSuccess);
            const size_t renew = victims.renewable;
            GGML_ASSERT(!renew || (trimming && victims.buffer && size_t(pos) == committed));
            victims.revoke("kv");
            check(cuCtxSynchronize());
            for (auto & a : caches) a.grow(end);
            check(cuCtxSynchronize());
            committed = end;
            std::fprintf(stderr, "probe: kv grow %d %zu %zu %zu\n", pos, end, caches[0].total, caches[1].total);
            if (renew) {
                victims = {};
                victims.credit = renew;
            }
        }
    }
    return fn(ctx, type, batch);
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buf) {
    static auto fn = next<decltype(&ggml_backend_buffer_free)>("ggml_backend_buffer_free");
    if (buf && buf == victims.banks) victims.revoke("teardown");
    if (buf && buf->iface.get_base == base) {
        victims.revoke("teardown");
        auto & a = lookup(buf);
        GGML_ASSERT(cudaSetDevice(0) == cudaSuccess);
        check(cuCtxSynchronize());
        for (auto s : a.pages) check(cuMemUnmap(s.addr, s.bytes));
        check(cuMemAddressFree(a.base, buf->size));
        std::fprintf(stderr, "probe: kv free %zu %zu\n", a.tensors.size(), a.total);
        a = {};
    }
    fn(buf);
}
