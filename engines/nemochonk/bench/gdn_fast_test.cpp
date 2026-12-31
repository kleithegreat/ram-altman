// Link with ggml-base, ggml-cpu, ggml-cuda and CUPTI. One pair of kernel launches per row.
#include <ggml-alloc.h>
#include <ggml-cpu.h>
#include <ggml-cuda.h>
#include <cupti.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

constexpr int d = 128, v = 64, h = 24, r = 3, channels = h*(d + r*(d + v));
constexpr int state_size = d*d*h;
constexpr size_t f = sizeof(float);

// CUPTI gives individual device durations even for a single decode, without timing graph submission.
struct timings {
    double pad = 0, ref = 0, fast = 0;
    int pads = 0, refs = 0, fasts = 0;
};
static timings times;
static std::mutex lock;

static void CUPTIAPI request(uint8_t ** buf, size_t * size, size_t * max) {
    *size = 1 << 20;
    *max = 0;
    *buf = (uint8_t *) std::aligned_alloc(8, *size);
    GGML_ASSERT(*buf);
}

static void CUPTIAPI complete(CUcontext, uint32_t, uint8_t * buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity * record = nullptr;
    while (cuptiActivityGetNextRecord(buf, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            continue;
        }
        auto * k = (CUpti_ActivityKernel9 *) record;
        const double us = (k->end - k->start)/1000.0;
        if (std::strstr(k->name, "pad_f32")) {
            times.pad += us;
            ++times.pads;
        } else if (std::strstr(k->name, "nemochonk")) {
            times.fast += us;
            ++times.fasts;
        } else if (std::strstr(k->name, "gated_delta_net_cuda")) {
            times.ref += us;
            ++times.refs;
        }
    }
    std::free(buf);
}

static void fill(ggml_tensor * tensor, uint32_t & seed, float scale, float bias = 0) {
    std::vector<float> data(ggml_nelements(tensor));
    for (auto & x : data) {
        seed = seed*1664525u + 1013904223u;
        x = bias + scale*(int32_t(seed)*0x1p-31f);
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static size_t diff(const float * a, const float * b, size_t n) {
    const auto * x = (const unsigned char *) a;
    const auto * y = (const unsigned char *) b;
    size_t count = 0;
    for (size_t i = 0; i < n*f; ++i) {
        count += x[i] != y[i];
    }
    return count;
}

struct states {
    std::vector<float> ref = std::vector<float>(state_size);
    std::vector<float> fast = std::vector<float>(state_size);
};

static bool run(ggml_backend_t gpu, ggml_backend_t cpu, int t, int continuation, states & carry) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 128*1024, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, 1, t);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, r, t);
    auto * mixed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, t);
    auto * value = ggml_view_4d(ctx, mixed, v, h, r, t, v*f, v*h*f, channels*f, h*d*(1 + r)*f);
    auto * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h, t);
    auto * beta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h*r, t);
    auto * sr = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, h, 1);
    auto * sf = ggml_dup_tensor(ctx, sr);

    auto * pq = ggml_pad_ext(ctx, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    auto * pg = ggml_pad(ctx, ggml_reshape_3d(ctx, g, h, 1, t), 0, r - 1, 0, 0);
    auto * pv = ggml_pad(ctx, value, d - v, 0, 0, 0);
    auto * ref = ggml_gated_delta_net_ext(ctx,
            ggml_reshape_4d(ctx, pq, d, h, r*t, 1),
            ggml_reshape_4d(ctx, k, d, h, r*t, 1),
            ggml_reshape_4d(ctx, pv, d, h, r*t, 1),
            ggml_reshape_4d(ctx, pg, 1, h, r*t, 1),
            ggml_reshape_4d(ctx, beta, 1, h, r*t, 1), sr, nullptr, nullptr, nullptr, nullptr, false);
    auto * live = ggml_view_3d(ctx, ref, v, h, t, d*f, r*d*h*f, (r - 1)*d*h*f);
    auto * compact = ggml_cont_2d(ctx, live, v*h, t);
    ggml_tensor * args[] = {q, k, value, g, beta, sf};
    auto * fast = ggml_custom_4d(ctx, GGML_TYPE_F32, v*h*t + state_size, 1, 1, 1, args, 6, nullptr,
            GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_nemochonk_gdn"));
    GGML_ASSERT(ggml_backend_supports_op(gpu, ref) && ggml_backend_supports_op(gpu, fast));
    GGML_ASSERT(!ggml_backend_supports_op(cpu, fast));
    auto invalid = *fast;
    invalid.src[3] = k;
    GGML_ASSERT(!ggml_backend_supports_op(gpu, &invalid));
    invalid = *fast;
    invalid.src[6] = k;
    GGML_ASSERT(!ggml_backend_supports_op(gpu, &invalid));
    invalid = *fast;
    auto bad_q = *q;
    bad_q.type = GGML_TYPE_BF16;
    invalid.src[0] = &bad_q;
    GGML_ASSERT(!ggml_backend_supports_op(gpu, &invalid));

    // Exercise both the standalone tail and the in-place cache copy used by build_recurrent_attn.
    auto store = [&](ggml_tensor * result, ggml_tensor * initial, size_t offset) {
        auto * tail = ggml_view_4d(ctx, result, d, d, h, 1, d*f, d*d*f, state_size*f, offset);
        if (t == 7) {
            ggml_build_forward_expand(graph, tail);
            return tail;
        }
        auto * dst = ggml_view_2d(ctx, initial, state_size, 1, state_size*f, 0);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, dst));
        return initial;
    };
    auto * ref_state = store(ref, sr, d*h*r*t*f);
    ggml_build_forward_expand(graph, compact);
    auto * fast_state = store(fast, sf, v*h*t*f);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    uint32_t seed = 11400 + t + 10000*continuation;
    fill(q, seed, 0.15f);
    fill(k, seed, 0.15f);
    fill(mixed, seed, 1.0f);
    fill(g, seed, 0.5f, -0.5f);
    fill(beta, seed, 0.5f, 0.5f);
    if (!continuation) {
        carry = {};
    }
    ggml_backend_tensor_set(sr, carry.ref.data(), 0, state_size*f);
    ggml_backend_tensor_set(sf, carry.fast.data(), 0, state_size*f);
    ggml_backend_tensor_memset(fast, 0xff, 0, ggml_nbytes(fast));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(cuptiActivityFlushAll(0) == CUPTI_SUCCESS);
    timings tm;
    {
        std::lock_guard<std::mutex> guard(lock);
        tm = times;
        times = {};
    }

    std::vector<float> a(v*h*t), b(v*h*t), zeros(v*d);
    ggml_backend_tensor_get(compact, a.data(), 0, a.size()*f);
    ggml_backend_tensor_get(fast, b.data(), 0, b.size()*f);
    ggml_backend_tensor_get(ref_state, carry.ref.data(), 0, state_size*f);
    ggml_backend_tensor_get(fast_state, carry.fast.data(), 0, state_size*f);
    size_t output = diff(a.data(), b.data(), a.size()), state = 0, upper = 0;
    for (int i = 0; i < h; ++i) {
        const float * x = carry.ref.data() + i*d*d;
        const float * y = carry.fast.data() + i*d*d;
        state += diff(x, y, v*d);
        upper += diff(x + v*d, zeros.data(), v*d) + diff(y + v*d, zeros.data(), v*d);
    }
    const double total = tm.pad + tm.ref;
    if (tm.pads != 3 || tm.refs != 1 || tm.fasts != 1) {
        std::fprintf(stderr, "Unexpected CUPTI kernel counts: pads=%d ref=%d fast=%d\n", tm.pads, tm.refs, tm.fasts);
    }
    std::printf("t=%4d continuation=%d diff_bytes(out/live/upper)=%zu/%zu/%zu pad_us=%.3f kernel_us=%.3f "
                "ref_us=%.3f fast_us=%.3f speedup=%.3fx kernel_speedup=%.3fx\n",
                t, continuation, output, state, upper, tm.pad, tm.ref, total, tm.fast, total/tm.fast, tm.ref/tm.fast);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    const auto finite = [](float x) { return std::isfinite(x); };
    return output == 0 && state == 0 && upper == 0 && std::all_of(a.begin(), a.end(), finite) &&
        std::any_of(a.begin(), a.end(), [](float x) { return x != 0; }) &&
        std::all_of(carry.ref.begin(), carry.ref.end(), finite) && tm.pads == 3 && tm.refs == 1 && tm.fasts == 1 &&
        tm.ref > 0 && tm.fast > 0 && tm.pad > 0;
}

int main() {
    GGML_ASSERT(cuptiActivityRegisterCallbacks(request, complete) == CUPTI_SUCCESS);
    GGML_ASSERT(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) == CUPTI_SUCCESS);
    auto * gpu = ggml_backend_cuda_init(0);
    auto * cpu = ggml_backend_cpu_init();
    GGML_ASSERT(gpu && cpu);
    states carry;
    bool ok = true;
    for (int t : {1, 7, 14, 512, 2048, 4096}) {
        ok &= run(gpu, cpu, t, 0, carry);
    }
    for (int step = 1; step <= 3; ++step) {
        ok &= run(gpu, cpu, 1, step, carry);
    }
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    GGML_ASSERT(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) == CUPTI_SUCCESS);
    return ok ? 0 : 1;
}
