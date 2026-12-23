#include "iq3.hpp"
#include <cstdio>
#include <cstdlib>

// Exported only by ram-vnni. The pinned GGML plugin resolves its IQ3_S dispatch slot here.
extern "C" void ggml_vec_dot_iq3_s_q8_K(int n, float * result, size_t, const void * w,
                                        size_t, const void * x, size_t, int nrc) {
    static const int first = std::fputs("ram-vnni: using Rocket Lake IQ3_S dot\n", stderr);
    (void)first;
    if (nrc != 1 || n % 256 != 0) std::abort();
    *result = iq3_vnni(n, static_cast<const block_iq3_s *>(w), static_cast<const block_q8_K *>(x));
}
