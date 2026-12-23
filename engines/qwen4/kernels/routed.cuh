// SM86: two 32-lane partials per gate/up row, 16 lanes per down row.
#include "routed-types.cuh"

template<ggml_type T, bool gated>
static __global__ void ram_routed(const void * w, const void * gate, const block_q8_1 * y,
                                 const int32_t * ids, float * dst) {
    constexpr int vdr = get_vdr_mmvq(T);
    static_assert(ggml_cuda_type_traits<T>::qk == 256 && ggml_cuda_type_traits<T>::qi == 8*vdr);
    constexpr auto dot = get_vec_dot_q_cuda(T);
    constexpr int width = gated ? 32 : 16;
    constexpr int rows = gated ? 512 : 2048;
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) / width;
    const int lane = threadIdx.x % width;
    const int slot = ids[blockIdx.y];
    const int out = blockIdx.y*rows + row;
    if (slot < 0) {
        if (lane == 0) dst[out] = 0;
        return;
    }
    const int bx = slot*4096 + row*(gated ? 8 : 2) + lane/8;
    const int qs = vdr*(lane%8);
    y += (gated ? 0 : blockIdx.y*16) + (lane/8)*8;
    float up = dot(w, y, bx, qs);
    if constexpr (gated) {
        float g = dot(gate, y, bx, qs);
        // Round each original warp's contribution before combining the two halves.
        up = __fadd_rn(up, dot(w, y+32, bx+4, qs));
        g = __fadd_rn(g, dot(gate, y+32, bx+4, qs));
        up = warp_reduce_sum<32, true>(__fadd_rn(up, 0.0f));
        g = warp_reduce_sum<32, true>(__fadd_rn(g, 0.0f));
        if (lane == 0) dst[out] = ggml_cuda_op_silu_single(g)*up;
    } else {
        up = warp_reduce_sum<16, true>(__fadd_rn(up, 0.0f));
        if (lane == 0) dst[out] = up;
    }
}
