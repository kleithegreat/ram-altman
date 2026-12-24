#pragma once

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include <cstring>

// IQ3_S x GGML Q8_K (activation codes in [-127,127]); see docs/archive/benchmarks.md.
inline float iq3_vnni(int n, const block_iq3_s * w, const block_q8_K * x) {
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < n/256; ++b) {
        __m512i block = _mm512_setzero_si512();
        #pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            uint16_t hi;
            uint64_t signs;
            std::memcpy(&hi, w[b].qh + 2*i, sizeof(hi));
            std::memcpy(&signs, w[b].signs + 8*i, sizeof(signs));
            auto low = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w[b].qs + 16*i));
            auto idx = _mm512_cvtepu8_epi32(low);
            idx = _mm512_mask_add_epi32(idx, hi, idx, _mm512_set1_epi32(256));
            auto grid = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
            auto a = _mm512_loadu_si512(x[b].qs + 64*i);
            a = _mm512_mask_sub_epi8(a, signs, _mm512_setzero_si512(), a);
            auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), grid, a);
            int s = w[b].scales[i];
            auto scale = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(1+2*(s&15)),
                                                        _mm512_set1_epi32(1+2*(s>>4)));
            block = _mm512_add_epi32(block, _mm512_mullo_epi32(dot, scale));
        }
        // Fold integer lanes before the FMA to preserve GGML's rounding order.
        auto sum = _mm256_add_epi32(_mm512_castsi512_si256(block), _mm512_extracti64x4_epi64(block,1));
        float d = _cvtsh_ss(w[b].d) * x[b].d;
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), total);
    }
    auto pairs = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total,1));
    auto halves = _mm_add_ps(pairs, _mm_movehl_ps(pairs,pairs));
    return _mm_cvtss_f32(_mm_add_ss(halves, _mm_movehdup_ps(halves)));
}
