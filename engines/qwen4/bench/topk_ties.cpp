// Check membership, not output order, at the QSA top-512 boundary. See docs/archive/decode.md.
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static std::vector<float> capture(const char * path, int row, int layer) {
    auto * file = std::fopen(path, "rb");
    GGML_ASSERT(file);
    std::vector<float> input;
    for (int r = row-1; r <= row+1; ++r) {
        for (int il = 3; il < 40; il += 4) {
            int32_t header[4];
            GGML_ASSERT(std::fread(header, sizeof(header), 1, file) == 1);
            const int n = header[3];
            GGML_ASSERT(header[0] == r && header[1] == 200375+r && header[2] == il);
            GGML_ASSERT(n == ((200376+r)/256+1)*64);
            if (r == row && il == layer) {
                input.resize(n);
                GGML_ASSERT(std::fread(input.data(), sizeof(float), input.size(), file) == input.size());
            } else {
                GGML_ASSERT(!std::fseek(file, n*sizeof(float), SEEK_CUR));
            }
            int32_t stored[512];
            GGML_ASSERT(std::fread(stored, sizeof(stored), 1, file) == 1);
        }
    }
    GGML_ASSERT(!input.empty() && std::fgetc(file) == EOF && !std::ferror(file));
    std::fclose(file);
    return input;
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2 || argc == 3 || argc == 5);
    const bool replay = argc >= 3;
    const int row = argc == 5 ? std::stoi(argv[3]) : 3848;
    const int layer = argc == 5 ? std::stoi(argv[4]) : 39;
    GGML_ASSERT(row >= 2 && row < 1048576);
    auto input = replay ? capture(argv[2], row, layer) : std::vector<float>(51072);
    const int n = input.size();
    auto reg = ggml_backend_load(argv[1]);
    GGML_ASSERT(reg && ggml_backend_reg_dev_count(reg) == 1);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    GGML_ASSERT(backend);
    constexpr int k = 512, reps = 256;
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
    for (int ties : {1, 2, 32}) {
        if (replay && ties != 2) continue;
        float cutoff = 1.0f;
        if (replay) {
            auto sorted = input;
            std::nth_element(sorted.begin(), sorted.begin()+k-1, sorted.end(), std::greater<float>());
            cutoff = sorted[k-1];
            GGML_ASSERT(std::isfinite(cutoff) && std::count(input.begin(), input.end(), cutoff) == ties);
        } else {
            for (int i = 0; i < n; ++i) {
                input[order[i]] = i < k - 1 ? 2.0f : i < k - 1 + ties ? 1.0f : 0.0f;
            }
        }
        GGML_ASSERT(std::count_if(input.begin(), input.end(), [=](float s) { return s > cutoff; }) == k-1);
        ggml_backend_tensor_set(scores, input.data(), 0, ggml_nbytes(scores));
        std::map<int, int> selected;
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            std::array<int32_t, k> ids;
            ggml_backend_tensor_get(top, ids.data(), 0, sizeof(ids));
            std::sort(ids.begin(), ids.end());
            GGML_ASSERT(ids.front() >= 0 && ids.back() < n && std::adjacent_find(ids.begin(), ids.end()) == ids.end());
            GGML_ASSERT(std::count_if(ids.begin(), ids.end(), [&](int id) { return input[id] > cutoff; }) == k - 1);
            auto last = std::find_if(ids.begin(), ids.end(), [&](int id) { return input[id] == cutoff; });
            GGML_ASSERT(last != ids.end());
            ++selected[*last];
        }
        if (replay) {
            std::printf("{\"row\":%d,\"layer\":%d,\"reps\":%d,\"counts\":{", row, layer, reps);
            for (auto [id, count] : selected) std::printf("%s\"%d\":%d", id == selected.begin()->first ? "" : ",", id, count);
            std::puts("}}");
            break;
        }
        std::printf("{\"n\":%d,\"k\":%d,\"ties\":%d,\"reps\":%d,\"distinct_sets\":%zu}\n",
                    n, k, ties, reps, selected.size());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
