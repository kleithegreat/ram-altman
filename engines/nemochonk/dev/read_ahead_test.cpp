// Compares experts uploaded through moe_read_ahead with the file: tiny rings, random subsets and order, failing reads.
// Run with `dev/tree test GGUF`; any file over 8 GB works, since only its bytes matter.
#include "llama-moe-read-ahead.h"
#include "ggml-cuda.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>

void llama_log_internal(ggml_log_level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
}

static constexpr size_t expert_size = 3*1024*1024 + 4*1000 + 32; // unaligned, spans two slots
static constexpr size_t first_byte  = 5000000000ull + 1234*32;
static constexpr int    n_expert    = 24;
static constexpr int    n_weight    = 10;
static constexpr int    n_batch     = 6;
static constexpr size_t page        = 4096;

static size_t offset_of(int weight, int expert) {
    return first_byte + size_t(weight*n_expert + expert)*expert_size;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: read_ahead_test GGUF\n");
        return 2;
    }
    const int direct   = open(argv[1], O_RDONLY | O_DIRECT);
    const int buffered = open(argv[1], O_RDONLY);
    struct stat st;
    if (direct < 0 || buffered < 0 || fstat(buffered, &st) != 0 || size_t(st.st_size) < offset_of(n_weight, 0)) {
        fprintf(stderr, "cannot read enough of %s\n", argv[1]);
        return 2;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    ggml_init_params params = { ggml_tensor_overhead()*4, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, expert_size*n_expert);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(7);
    std::vector<uint8_t> got(expert_size*n_expert), want(expert_size);
    long checked = 0;
    for (int n_slots : { 2, 3, 7, 64, 256 }) {
        for (bool fail : { false, true }) {
            moe_read_ahead ahead;
            if (!ahead.init(ggml_backend_get_device(backend), n_slots*moe_read_ahead::slot_size)) {
                return 2;
            }
            for (int i = 0; i < n_batch*n_weight; ++i) {
                const int batch  = i/n_weight;
                const int weight = batch == 4 ? int(rng() % n_weight) : i % n_weight; // one batch in random order
                const int share  = batch == 3 ? 3 : 8;                                // and one much sparser
                const int fd     = fail && batch == 5 && weight == 5 ? -1 : direct;   // falls back to piece.src

                std::vector<int> experts;
                for (int e = 0; e < n_expert; ++e) {
                    if (int(rng() % 10) < share) {
                        experts.push_back(e);
                    }
                }
                std::vector<moe_read_ahead::piece> pieces;
                std::vector<std::vector<uint8_t>> mapped;
                for (int e : experts) {
                    for (size_t done = 0; done < expert_size; ) {
                        const size_t offs = offset_of(weight, e) + done;
                        const size_t skew = offs % page;
                        const size_t n    = std::min(expert_size - done, moe_read_ahead::slot_size - skew);
                        const size_t size = GGML_PAD(skew + n, page);
                        mapped.emplace_back(n);
                        if (pread(buffered, mapped.back().data(), n, offs) != ssize_t(n)) {
                            return 2;
                        }
                        pieces.push_back({ { fd, offs - skew, size, std::min(size, size_t(st.st_size) - (offs - skew)), page },
                                           dst, e*expert_size + done, nullptr, skew, n });
                        done += n;
                    }
                }
                for (size_t p = 0; p < pieces.size(); ++p) {
                    pieces[p].src = mapped[p].data();
                }

                // expect most of the next weight, some experts that it does not use and some twice
                std::vector<moe_read_ahead::request> next;
                for (int k = 0; k < n_expert + 4; ++k) {
                    const int    e    = k < n_expert ? k : int(rng() % n_expert);
                    const size_t offs = offset_of((weight + 1) % n_weight, e);
                    const size_t skew = offs % page;
                    const size_t size = GGML_PAD(skew + std::min(expert_size, moe_read_ahead::slot_size - skew), page);
                    if (rng() % 10 < 8) {
                        next.push_back({ direct, offs - skew, size, std::min(size, size_t(st.st_size) - (offs - skew)), page });
                    }
                }
                ahead.upload(backend, pieces, next);
                ggml_backend_tensor_get(dst, got.data(), 0, got.size());
                for (int e : experts) {
                    if (pread(buffered, want.data(), expert_size, offset_of(weight, e)) != ssize_t(expert_size)) {
                        return 2;
                    }
                    if (memcmp(want.data(), got.data() + e*expert_size, expert_size) != 0) {
                        printf("MISMATCH: %d slots, batch %d, weight %d, expert %d\n", n_slots, batch, weight, e);
                        return 1;
                    }
                    ++checked;
                }
            }
            printf("%3d slots%s: %zu ahead, %zu late, %zu missed\n", n_slots, fail ? ", failing reads" : "",
                    ahead.n_ahead, ahead.n_late, ahead.n_miss);
        }
    }
    // regression test: quiesce() must not deadlock when more ahead reads are queued than worker threads
    {
        moe_read_ahead ahead;
        if (!ahead.init(ggml_backend_get_device(backend), 64*moe_read_ahead::slot_size)) {
            return 2;
        }
        std::vector<uint8_t> mapped_first(expert_size);
        if (pread(buffered, mapped_first.data(), expert_size, offset_of(0, 0)) != ssize_t(expert_size)) {
            return 2;
        }
        std::vector<moe_read_ahead::piece> first_pieces;
        for (size_t done = 0; done < expert_size; ) {
            const size_t offs = offset_of(0, 0) + done;
            const size_t skew = offs % page;
            const size_t n    = std::min(expert_size - done, moe_read_ahead::slot_size - skew);
            const size_t size = GGML_PAD(skew + n, page);
            first_pieces.push_back({ { direct, offs - skew, size, std::min(size, size_t(st.st_size) - (offs - skew)), page },
                                     dst, done, mapped_first.data() + done, skew, n });
            done += n;
        }
        std::vector<moe_read_ahead::request> burst;
        for (int e = 0; e < n_expert; ++e) {
            const size_t offs = offset_of(1, e);
            const size_t skew = offs % page;
            const size_t n    = std::min(expert_size, moe_read_ahead::slot_size - skew);
            const size_t size = GGML_PAD(skew + n, page);
            burst.push_back({ direct, offs - skew, size, std::min(size, size_t(st.st_size) - (offs - skew)), page });
        }
        for (int iter = 0; iter < 5; ++iter) {
            ahead.upload(backend, first_pieces, burst);
            ahead.quiesce();
            ahead.upload(backend, first_pieces, {});
            ggml_backend_tensor_get(dst, got.data(), 0, expert_size);
            if (memcmp(mapped_first.data(), got.data(), expert_size) != 0) {
                printf("MISMATCH: quiesce burst iter %d\n", iter);
                return 1;
            }
            ++checked;
        }
        printf("quiesce burst test passed (5 iterations, %d queued ahead requests)\n", n_expert);
    }
    printf("%ld experts equal the file\n", checked);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
