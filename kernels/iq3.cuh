// Single-token SM86 routed IQ3_S. See docs/decode.md.
template<int K>
static __global__ void ram_iq3_rows(
        const void * vx, const block_q8_1 * vy, const int32_t * ids, float * dst,
        uint3 channels_y, uint32_t row_stride, uint32_t channel_x_stride,
        uint32_t channel_y_stride, uint32_t channel_dst_stride) {
    static_assert(K == 512 || K == 2048);
    static_assert(QK_K == 256 && QI3_S == 16 && VDR_IQ3_S_Q8_1_MMVQ == 2);
    constexpr int width = K == 512 ? 16 : 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    const int lane = threadIdx.x % width;
    const int expert = ids[blockIdx.y];
    if (expert < 0) {
        if (lane == 0) dst[blockIdx.y * channel_dst_stride + row] = 0;
        return;
    }
    const auto * y = vy + fastmodulo(blockIdx.y, channels_y) * channel_y_stride;
    const int bx = expert * channel_x_stride + row * row_stride + lane / 8;
    const int by = (lane / 8) * (QK_K / QK8_1);
    const int qs = 2 * (lane % 8);
    float sum = vec_dot_iq3_s_q8_1(vx, y + by, bx, qs);
    if constexpr (K == 2048) {
        // Combine the original warps' rounded partials before the XOR reduction.
        sum = __fadd_rn(sum, vec_dot_iq3_s_q8_1(vx, y + by + 4*(QK_K / QK8_1), bx + 4, qs));
    }
    sum = warp_reduce_sum<width, true>(__fadd_rn(sum, 0.0f));
    if (lane == 0) dst[blockIdx.y * channel_dst_stride + row] = sum;
}
