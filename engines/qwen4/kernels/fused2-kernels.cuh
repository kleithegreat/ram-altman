// SM86 decode v2 fused kernels; byte-exact FP32 parity with stock/fused kernels.
#include <cfloat>

static __device__ __forceinline__ float ram_softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// One producer per row with L2-coherent read; only the last CTA in each group packs it.
template<bool silu>
static __device__ __forceinline__ void ram_publish2(float value, float * GGML_CUDA_RESTRICT rows,
                                                    int * GGML_CUDA_RESTRICT counts, block_q8_1 * GGML_CUDA_RESTRICT y) {
    const int row = blockIdx.x;
    const int group = row / 32;
    int ticket = 0;
    if (threadIdx.x == 0) {
        rows[row] = value;
        if (!silu || row < 256) {
            ticket = __nv_atomic_fetch_add(counts + group, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
        }
    }
    if (__shfl_sync(0xffffffff, ticket, 0) != 31) return;
    __syncwarp();
    const float x = __ldcg(rows + group*32 + threadIdx.x);
    ram_pack(silu ? ggml_cuda_op_silu_single(x) : x, y + group);
}

static __global__ void ram_norm_pack2(const float4 * GGML_CUDA_RESTRICT x, const float4 * GGML_CUDA_RESTRICT gamma,
                                      float eps, float4 * GGML_CUDA_RESTRICT dst, block_q8_1 * GGML_CUDA_RESTRICT y,
                                      int * GGML_CUDA_RESTRICT counts, int n_counts) {
    __shared__ float sums[16];
    __shared__ float4 values[512];
    const int tid = threadIdx.x;
    const int i = blockIdx.x*512 + tid;
    if (i < n_counts) counts[i] = 0;
    const float4 v = x[i];
    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = block_reduce<block_reduce_method::SUM, 512>(tmp, sums);
    const float s = rsqrtf(tmp / 2048 + eps);
    const float4 m = gamma[i];
    const float4 r = make_float4(s*v.x*m.x, s*v.y*m.y, s*v.z*m.z, s*v.w*m.w);
    dst[i] = values[tid] = r;
    __syncthreads();
    for (int j = tid; j < 2048; j += 512) {
        ram_pack(((float *) values)[j], y + blockIdx.x*64 + j/32);
    }
}

// Pipelined 4-block Q8_0 dot preserving exact MMVQ 32x4 partial and reduction order.
static __launch_bounds__(128, 4) __global__ void ram_hc_down2(
        const void * GGML_CUDA_RESTRICT w, const block_q8_1 * GGML_CUDA_RESTRICT x,
        float * GGML_CUDA_RESTRICT scaled, int * GGML_CUDA_RESTRICT counts, block_q8_1 * GGML_CUDA_RESTRICT y) {
    __shared__ float partials[96];
    const block_q8_0 * GGML_CUDA_RESTRICT wb = (const block_q8_0 *) w + blockIdx.x*256;
    const int k0 = threadIdx.x / 4;
    const int qs = 2 * (threadIdx.x % 4);
    float v = 0.0f;
    for (int base = 0; base < 256; base += 128) {
        int qv[4][2];
        float d0[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const block_q8_0 * bq = wb + base + t*32 + k0;
            qv[t][0] = get_int_b2(bq->qs, qs);
            qv[t][1] = get_int_b2(bq->qs, qs + 1);
            d0[t] = __half2float(bq->d);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const block_q8_1 * by = x + base + t*32 + k0;
            int u[2];
            u[0] = get_int_b4(by->qs, qs);
            u[1] = get_int_b4(by->qs, qs + 1);
            v += vec_dot_q8_0_q8_1_impl<float, 2>(qv[t], u, d0[t], __low2float(by->ds));
        }
    }
    if (threadIdx.x >= 32) partials[threadIdx.x - 32] = v;
    __syncthreads();
    if (threadIdx.x >= 32) return;
    v = ram_q8_fold(v, partials);
    ram_publish2<true>(__fmaf_rn(v, 0.25f, 0.0f), scaled, counts, y);
}

// Fuses hc_up (Q8_0 [256,8192]) + dsv4_hc_pre_gated + optional Q8_1 cache pack of mixed[2048].
static __launch_bounds__(128, 8) __global__ void ram_hc_up_pre(
        const void * GGML_CUDA_RESTRICT w, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const float * GGML_CUDA_RESTRICT xn, float scale, float * GGML_CUDA_RESTRICT mixed,
        int * GGML_CUDA_RESTRICT q8_counts, block_q8_1 * GGML_CUDA_RESTRICT q8_dst) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int i0 = blockIdx.x*4 + warp;
    const int k = lane / 4;
    const int qs = 2 * (lane % 4);
    const block_q8_1 * by = y + k;
    int u[2];
    u[0] = get_int_b4(by->qs, qs);
    u[1] = get_int_b4(by->qs, qs + 1);
    const float d1 = __low2float(by->ds);
    const block_q8_0 * GGML_CUDA_RESTRICT wb = (const block_q8_0 *) w;
    int qv[4][2];
    float d0[4];
#pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        const block_q8_0 * bq = wb + (ih*2048 + i0)*8 + k;
        qv[ih][0] = get_int_b2(bq->qs, qs);
        qv[ih][1] = get_int_b2(bq->qs, qs + 1);
        d0[ih] = __half2float(bq->d);
    }
    float sum = 0.0f;
#pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        float g = vec_dot_q8_0_q8_1_impl<float, 2>(qv[ih], u, d0[ih], d1);
        g = warp_reduce_sum<32, true>(__fadd_rn(g, 0.0f));
        if (lane == 0) {
            const float wv = 1.0f / (1.0f + expf(-g));
            sum += xn[ih*2048 + i0] * wv;
        }
    }
    if (lane == 0) mixed[i0] = scale * sum;
    if (!q8_dst) return;
    __syncthreads();
    int ticket = 0;
    const int group = blockIdx.x / 8;
    if (threadIdx.x == 0) {
        ticket = __nv_atomic_fetch_add(q8_counts + group, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
    }
    if (threadIdx.x >= 32) return;
    if (__shfl_sync(0xffffffff, ticket, 0) != 7) return;
    __syncwarp();
    ram_pack(__ldcg(mixed + group*32 + lane), q8_dst + group);
}

// Fuses single-token conv CONCAT(dim=0) + state-cell CPY; safe for in-place state == cell.
static __launch_bounds__(256, 4) __global__ void ram_conv_concat_store(
        const float * state, const float * GGML_CUDA_RESTRICT x,
        float * GGML_CUDA_RESTRICT dst_conv, float * dst_cell, int k1, int channels) {
    const int c = blockIdx.x*256 + threadIdx.x;
    if (c >= channels) return;
    const float xc = x[c];
    if (k1 == 3) {
        const float * s = state + c*3;
        const float s0 = s[0], s1 = s[1], s2 = s[2];
        float * d = dst_cell + c*3;
        d[0] = s1;
        d[1] = s2;
        d[2] = xc;
        ((float4 *) dst_conv)[c] = make_float4(s0, s1, s2, xc);
        return;
    }
    float buf[16];
    const float * s = state + c*k1;
    for (int j = 0; j < k1; ++j) buf[j] = s[j];
    float * dc = dst_conv + c*(k1 + 1);
    float * ds = dst_cell + c*k1;
    for (int j = 0; j < k1; ++j) dc[j] = buf[j];
    dc[k1] = xc;
    for (int j = 0; j < k1 - 1; ++j) ds[j] = buf[j + 1];
    ds[k1 - 1] = xc;
}

// Fuses 4-tap SSM_CONV + SiLU + Q/K L2 RMS_NORM + SCALE for single-token GDN (8192 ch).
static __launch_bounds__(32, 16) __global__ void ram_ssm_conv_silu_qk_norm(
        const float4 * GGML_CUDA_RESTRICT x, const float4 * GGML_CUDA_RESTRICT w,
        float4 * GGML_CUDA_RESTRICT conv_silu, float4 * GGML_CUDA_RESTRICT q_dst, float4 * GGML_CUDA_RESTRICT k_dst,
        float q_eps, float q_scale, float k_eps, float k_scale, int first_head) {
    const int head = first_head + blockIdx.x;
    const int tid = threadIdx.x;
    const int ch0 = head*128 + tid*4;
    float y[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 xv = x[ch0 + c];
        const float4 wv = w[ch0 + c];
        float sumf = 0.0f;
        sumf += xv.x * wv.x;
        sumf += xv.y * wv.y;
        sumf += xv.z * wv.z;
        sumf += xv.w * wv.w;
        sumf = __fadd_rn(sumf, 0.0f);
        y[c] = ggml_cuda_op_silu_single(sumf);
    }
    const float4 ys = make_float4(y[0], y[1], y[2], y[3]);
    conv_silu[head*32 + tid] = ys;
    if (head >= 32) return;
    float tmp = 0.0f;
    tmp += ys.x*ys.x + ys.y*ys.y + ys.z*ys.z + ys.w*ys.w;
    tmp = warp_reduce_sum<32, true>(tmp);
    const bool is_q = head < 16;
    const float s = rsqrtf(tmp / 128 + (is_q ? q_eps : k_eps));
    const float sc = is_q ? q_scale : k_scale;
    const float4 r = make_float4(
        __fmul_rn(__fmul_rn(s, ys.x), sc),
        __fmul_rn(__fmul_rn(s, ys.y), sc),
        __fmul_rn(__fmul_rn(s, ys.z), sc),
        __fmul_rn(__fmul_rn(s, ys.w), sc));
    if (is_q) q_dst[head*32 + tid] = r;
    else k_dst[(head - 16)*32 + tid] = r;
}

// Fuses BF16 ssm_beta_alpha_cat [2048,64] MMVF + beta sigmoid + alpha add/softplus/mul.
static __launch_bounds__(256, 4) __global__ void ram_ba_gate_prep(
        const nv_bfloat162 * GGML_CUDA_RESTRICT w, const float2 * GGML_CUDA_RESTRICT x,
        const float * GGML_CUDA_RESTRICT dt, const float * GGML_CUDA_RESTRICT ssm_a,
        float * GGML_CUDA_RESTRICT beta_dst, float * GGML_CUDA_RESTRICT gate_dst) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const nv_bfloat162 * wr = w + row*1024;
    nv_bfloat162 wx[4];
    float2 xy[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int col2 = tid + t*256;
        wx[t] = wr[col2];
        xy[t] = x[col2];
    }
    float v = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        ggml_cuda_mad(v, __bfloat162float(wx[t].x), xy[t].x);
        ggml_cuda_mad(v, __bfloat162float(wx[t].y), xy[t].y);
    }
    __shared__ float sums[8];
    v = block_reduce<block_reduce_method::SUM, 256>(v, sums);
    if (tid != 0) return;
    if (row < 32) {
        beta_dst[row] = 1.0f / (1.0f + expf(-v));
    } else {
        const int r = row - 32;
        gate_dst[r] = ram_softplus_f32(v + dt[r]) * ssm_a[r];
    }
}

// Standalone GDN gate prep fallback when ba matmul is separate or externally visible.
static __global__ void ram_gdn_gate_prep(
        const float * GGML_CUDA_RESTRICT alpha, const float * GGML_CUDA_RESTRICT dt,
        const float * GGML_CUDA_RESTRICT ssm_a, float * GGML_CUDA_RESTRICT gate_dst,
        const float * GGML_CUDA_RESTRICT beta_in, float * GGML_CUDA_RESTRICT beta_dst, int n) {
    const int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= n) return;
    gate_dst[r] = ram_softplus_f32(alpha[r] + dt[r]) * ssm_a[r];
    if (beta_in) beta_dst[r] = 1.0f / (1.0f + expf(-beta_in[r]));
}

// Fuses build_norm_gated (RMS_NORM + MUL + SIGMOID + MUL) + Q8_1 pack for ssm_out [4096].
static __launch_bounds__(32, 16) __global__ void ram_norm_gated_q8(
        const float4 * GGML_CUDA_RESTRICT x, const float4 * GGML_CUDA_RESTRICT w,
        const float4 * GGML_CUDA_RESTRICT z, float eps, block_q8_1 * GGML_CUDA_RESTRICT q8) {
    __shared__ float vals[128];
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 xs = x[head*32 + tid];
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    tmp = warp_reduce_sum<32, true>(tmp);
    const float s = rsqrtf(tmp / 128 + eps);
    const float4 m = w[tid];
    const float4 g = z[head*32 + tid];
    const float4 r = make_float4(
        __fmul_rn(__fmul_rn(s, xs.x), m.x) * (1.0f / (1.0f + expf(-g.x))),
        __fmul_rn(__fmul_rn(s, xs.y), m.y) * (1.0f / (1.0f + expf(-g.y))),
        __fmul_rn(__fmul_rn(s, xs.z), m.z) * (1.0f / (1.0f + expf(-g.z))),
        __fmul_rn(__fmul_rn(s, xs.w), m.w) * (1.0f / (1.0f + expf(-g.w))));
    ((float4 *) vals)[tid] = r;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ram_pack(vals[j*32 + tid], q8 + head*4 + j);
    }
}

// Fuses optional strided gate CONT + SIGMOID + MUL + Q8_1 pack for full-attn wo [4096].
static __launch_bounds__(256, 4) __global__ void ram_strided_sigmoid_mul_q8(
        const float * GGML_CUDA_RESTRICT cur, const float * GGML_CUDA_RESTRICT gate,
        int head_dim, int gate_stride, block_q8_1 * GGML_CUDA_RESTRICT q8) {
    const int idx = blockIdx.x*256 + threadIdx.x;
    const int g_idx = gate_stride == head_dim ? idx : (idx / head_dim)*gate_stride + (idx % head_dim);
    const float v = cur[idx] * (1.0f / (1.0f + expf(-gate[g_idx])));
    ram_pack(v, q8 + idx/32);
}

// Persistent per-stream scratch shared across hc_up_pre Q8_1 cache and router+topk_moe.
struct ram_fused2_dev {
    block_q8_1 q8[64];
    float router_logits[256];
    int router_done;
};

// Fuses F32 router [2048,256] MMVF + topk_moe (softmax, top-8, optional norm/scale).
static __launch_bounds__(256, 4) __global__ void ram_router_topk(
        const float2 * GGML_CUDA_RESTRICT w, const float2 * GGML_CUDA_RESTRICT x,
        ram_fused2_dev * GGML_CUDA_RESTRICT dev, float * GGML_CUDA_RESTRICT weights, int32_t * GGML_CUDA_RESTRICT ids,
        int with_norm, float clamp_val, float norm_bias, float scale_val) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float2 * wr = w + row*1024;
    float2 wx[4], xy[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int col2 = tid + t*256;
        wx[t] = wr[col2];
        xy[t] = x[col2];
    }
    float v = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        ggml_cuda_mad(v, wx[t].x, xy[t].x);
        ggml_cuda_mad(v, wx[t].y, xy[t].y);
    }
    __shared__ float sums[8];
    v = block_reduce<block_reduce_method::SUM, 256>(v, sums);
    int ticket = 0;
    if (tid == 0) {
        dev->router_logits[row] = v;
        ticket = __nv_atomic_fetch_add(&dev->router_done, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
    }
    if (tid >= 32) return;
    if (__shfl_sync(0xffffffff, ticket, 0) != 255) return;
    if (tid == 0) dev->router_done = 0;
    __syncwarp();

    // Verbatim topk_moe_cuda<256, false> on warp 0.
    float wt[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wt[i] = __ldcg(dev->router_logits + i*32 + tid);

    float max_val = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) max_val = fmaxf(max_val, wt[i]);
    max_val = warp_reduce_max<32>(max_val);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float val = expf(wt[i] - max_val);
        wt[i] = val;
        sum += val;
    }
    sum = warp_reduce_sum<32>(sum);
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wt[i] *= inv_sum;
        if (__isnanf(wt[i])) wt[i] = -FLT_MAX;
    }

    float wt_sum = 0.0f;
    float out_w = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float best_v = wt[0];
        int best_e = tid;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            const int expert = tid + i*32;
            if (wt[i] > best_v) {
                best_v = wt[i];
                best_e = expert;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask /= 2) {
            const float val = ggml_cuda_shfl_xor(best_v, mask, 32);
            const int expert = ggml_cuda_shfl_xor(best_e, mask, 32);
            if (val > best_v || (val == best_v && expert < best_e)) {
                best_v = val;
                best_e = expert;
            }
        }
        if ((best_e & 31) == tid) wt[best_e / 32] = -INFINITY;
        if (k == tid) out_w = best_v;
        if ((best_e & 31) == tid) {
            ids[k] = best_e;
            if (with_norm) wt_sum += best_v;
        }
    }
    if (with_norm) {
        wt_sum = warp_reduce_sum<32>(wt_sum);
        wt_sum = fmaxf(wt_sum, clamp_val) + norm_bias;
        out_w *= (1.0f / wt_sum);
    }
    if (tid < 8) weights[tid] = out_w * scale_val;
}

// Fuses QSA kpool=4 slice mean (CONT + 3xADD + SCALE) + RMS_NORM + MUL on idx_dim=128.
static __launch_bounds__(32, 16) __global__ void ram_kpool_mean_norm(
        const float4 * GGML_CUDA_RESTRICT rows, const float4 * GGML_CUDA_RESTRICT gamma,
        float scale, float bias, float eps, float4 * GGML_CUDA_RESTRICT dst) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 s0 = rows[(row*4 + 0)*32 + tid];
    const float4 s1 = rows[(row*4 + 1)*32 + tid];
    const float4 s2 = rows[(row*4 + 2)*32 + tid];
    const float4 s3 = rows[(row*4 + 3)*32 + tid];
    const float4 v = make_float4(
        __fmaf_rn(((s0.x + s1.x) + s2.x) + s3.x, scale, bias),
        __fmaf_rn(((s0.y + s1.y) + s2.y) + s3.y, scale, bias),
        __fmaf_rn(((s0.z + s1.z) + s2.z) + s3.z, scale, bias),
        __fmaf_rn(((s0.w + s1.w) + s2.w) + s3.w, scale, bias));
    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = warp_reduce_sum<32, true>(tmp);
    const float s = rsqrtf(tmp / 128 + eps);
    const float4 m = gamma[tid];
    dst[row*32 + tid] = make_float4(
        __fmul_rn(__fmul_rn(s, v.x), m.x),
        __fmul_rn(__fmul_rn(s, v.y), m.y),
        __fmul_rn(__fmul_rn(s, v.z), m.z),
        __fmul_rn(__fmul_rn(s, v.w), m.w));
}
