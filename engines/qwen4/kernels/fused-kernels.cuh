// SM86 decode only; see docs/decode.md for the reference launch shapes.
static __device__ __forceinline__ void ram_pack(float x, block_q8_1 * y) {
    const float amax = warp_reduce_max<32>(fabsf(x));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(x / d);
    const int sum = warp_reduce_sum<32, true>((int) q);
    const int lane = threadIdx.x % 32;
    y->qs[lane] = q;
    if (!lane) y->ds = make_half2(d, d*sum);
}

// One producer per row; only the last warp in each group packs it. No inter-CTA waiting.
template<bool silu>
static __device__ __forceinline__ void ram_publish(float value, float * rows, int * counts, block_q8_1 * y) {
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
    const float x = rows[group*32 + threadIdx.x];
    ram_pack(silu ? ggml_cuda_op_silu_single(x) : x, y + group);
}

static __global__ void ram_norm_pack(const float4 * x, const float4 * gamma, float eps,
                                     float4 * dst, block_q8_1 * y, int * counts) {
    __shared__ float sums[16];
    __shared__ float4 values[512];
    const int tid = threadIdx.x;
    const int i = blockIdx.x*512 + tid;
    if (i < 8) counts[i] = 0;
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

// Mirror MMVQ's 32x4 partials, then its lane-wise left fold and XOR tree.
template<int blocks>
static __device__ __forceinline__ float ram_q8_partial(const void * w, const block_q8_1 * y) {
    float result = 0;
#pragma unroll
    for (int k = threadIdx.x/4; k < blocks; k += 32) {
        result += vec_dot_q8_0_q8_1(w, y+k, blockIdx.x*blocks+k, 2*(threadIdx.x%4));
    }
    return result;
}

static __device__ __forceinline__ float ram_q8_fold(float v, float * partials) {
    const int lane = threadIdx.x;
    for (int i = 0; i < 3; ++i) v += partials[i*32 + lane];
    return warp_reduce_sum<32, true>(v);
}

static __global__ void ram_hc_down(const void * w, const block_q8_1 * x, float * scaled, int * counts, block_q8_1 * y) {
    __shared__ float partials[96];
    float v = ram_q8_partial<256>(w, x);
    if (threadIdx.x >= 32) partials[threadIdx.x-32] = v;
    __syncthreads();
    if (threadIdx.x >= 32) return;
    v = ram_q8_fold(v, partials);
    ram_publish<true>(__fmaf_rn(v, 0.25f, 0.0f), scaled, counts, y);
}

struct ram_shared_tmp {
    int counts[16];
    float factor;
    float values[512];
    block_q8_1 act[16];
};

// The ninth CTA reproduces the 256-thread float2 MMVF scalar gate.
static __global__ void ram_ffn_input(const float * x, block_q8_1 * y, const float * w, ram_shared_tmp * tmp) {
    const int tid = threadIdx.x;
    if (blockIdx.x < 8) {
        const int i = blockIdx.x*256 + tid;
        ram_pack(x[i], y + i/32);
        return;
    }
    if (tid < 16) tmp->counts[tid] = 0;
    float v = 0.0f;
    for (int j = tid; j < 1024; j += 256) {
        const float2 a = ((const float2 *) w)[j];
        const float2 b = ((const float2 *) x)[j];
        ggml_cuda_mad(v, a.x, b.x);
        ggml_cuda_mad(v, a.y, b.y);
    }
    __shared__ float sums[8];
    v = block_reduce<block_reduce_method::SUM, 256>(v, sums);
    if (!tid) tmp->factor = 1.0f / (1.0f + expf(-v));
}

static __global__ void ram_shared_gate(const void * gate, const void * up, const block_q8_1 * x, ram_shared_tmp * tmp) {
    __shared__ float gs[96], us[96];
    float g = ram_q8_partial<64>(gate, x);
    float u = ram_q8_partial<64>(up, x);
    if (threadIdx.x >= 32) {
        gs[threadIdx.x-32] = g;
        us[threadIdx.x-32] = u;
    }
    __syncthreads();
    if (threadIdx.x >= 32) return;
    g = __fadd_rn(ram_q8_fold(g, gs), 0.0f);
    u = __fadd_rn(ram_q8_fold(u, us), 0.0f);
    ram_publish<false>(ggml_cuda_op_silu_single(g)*u, tmp->values, tmp->counts, tmp->act);
}

static __global__ void ram_shared_down(const void * w, const ram_shared_tmp * tmp, const float * residual, float * dst) {
    const int row = blockIdx.x*4 + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int k = lane/4;
    const int qs = 2*(lane%4);
    const float a = vec_dot_q8_0_q8_1(w, tmp->act+k, row*16+k, qs);
    const float b = vec_dot_q8_0_q8_1(w, tmp->act+k+8, row*16+k+8, qs);
    float v = __fadd_rn(__fadd_rn(a, 0.0f), __fadd_rn(b, 0.0f));
    v = warp_reduce_sum<32>(__fadd_rn(v, 0.0f));
    if (lane == row%4) dst[row] = residual[row] + __fmul_rn(v, tmp->factor);
}

template<auto dot, int vdr>
static __global__ void ram_route_pack(const void * gate, const void * up, const block_q8_1 * x,
                                      const int32_t * ids, block_q8_1 * y) {
    __shared__ float acts[32];
    const int slot = ids[blockIdx.y];
    const int lane = threadIdx.x%32;
    const int group = blockIdx.y*16 + blockIdx.x;
    if (slot < 0) {
        if (threadIdx.x < 32) ram_pack(0, y+group);
        return;
    }
    x += lane/8*8;
    const int qs = vdr*(lane%8);
#pragma unroll
    for (int r = threadIdx.x/32; r < 32; r += 16) {
        const int bx = slot*4096 + (blockIdx.x*32+r)*8 + lane/8;
        float u = __fadd_rn(dot(up, x, bx, qs), dot(up, x+32, bx+4, qs));
        float g = __fadd_rn(dot(gate, x, bx, qs), dot(gate, x+32, bx+4, qs));
        u = warp_reduce_sum<32, true>(__fadd_rn(u, 0.0f));
        g = warp_reduce_sum<32, true>(__fadd_rn(g, 0.0f));
        if (!lane) acts[r] = ggml_cuda_op_silu_single(g)*u;
    }
    __syncthreads();
    if (threadIdx.x < 32) ram_pack(acts[lane], y+group);
}

template<auto dot, int vdr>
static __global__ void ram_route_down(const void * w, const block_q8_1 * y, const int32_t * ids,
                                      const float * weights, float * dst) {
    __shared__ float values[8];
    const int row = blockIdx.x;
    const int expert = threadIdx.x/16;
    const int lane = threadIdx.x%16;
    const int slot = ids[expert];
    float v = 0.0f;
    if (slot >= 0) {
        const int bx = slot*4096 + row*2 + lane/8;
        v = dot(w, y + expert*16 + lane/8*8, bx, vdr*(lane%8));
    }
    v = warp_reduce_sum<16, true>(__fadd_rn(v, 0.0f));
    if (!weights) {
        if (!lane) dst[expert*2048 + row] = v;
        return;
    }
    if (!lane) values[expert] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = __fmul_rn(values[0], weights[0]);
        for (int i = 1; i < 8; ++i) sum = __fmaf_rn(values[i], weights[i], sum);
        dst[row] = sum;
    }
}
