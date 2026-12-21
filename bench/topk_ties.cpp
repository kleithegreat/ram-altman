// Check membership, not output order, at the QSA top-512 boundary. See docs/decode.md.
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) == 1);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    GGML_ASSERT(backend);
    constexpr int n = 51072, k = 512, reps = 256;
    auto * ctx = ggml_init({ggml_graph_overhead() + 32768, nullptr, true});
    auto * scores = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * top = ggml_top_k(ctx, scores, k);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, top);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf && ggml_backend_supports_op(backend, top));
    std::mt19937 rng(11400);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<float> input(n);
    for (int ties : {1, 2, 32}) {
        for (int i = 0; i < n; ++i) {
            input[order[i]] = i < k - 1 ? 2.0f : i < k - 1 + ties ? 1.0f : 0.0f;
        }
        ggml_backend_tensor_set(scores, input.data(), 0, ggml_nbytes(scores));
        std::set<int> selected;
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            std::array<int32_t, k> ids;
            ggml_backend_tensor_get(top, ids.data(), 0, sizeof(ids));
            std::sort(ids.begin(), ids.end());
            GGML_ASSERT(ids.front() >= 0 && ids.back() < n && std::adjacent_find(ids.begin(), ids.end()) == ids.end());
            GGML_ASSERT(std::count_if(ids.begin(), ids.end(), [&](int id) { return input[id] == 2.0f; }) == k - 1);
            auto last = std::find_if(ids.begin(), ids.end(), [&](int id) { return input[id] == 1.0f; });
            GGML_ASSERT(last != ids.end());
            selected.insert(*last);
        }
        std::printf("{\"n\":%d,\"k\":%d,\"ties\":%d,\"reps\":%d,\"distinct_sets\":%zu}\n",
                    n, k, ties, reps, selected.size());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
