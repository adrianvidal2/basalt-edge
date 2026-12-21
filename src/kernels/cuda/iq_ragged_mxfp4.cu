// src/kernels/cuda/iq_ragged_mxfp4.cu - ragged per-expert hidden width (v8) gateless ReLU^2 MXFP4 grouped kernels.
//
// Dispatched by native_expert_grouped when grp_ff != nullptr on gateless MXFP4 (type 39) layers. Each group g reads
// its exact hidden width n_ff_g = grp_ff[g] (multiple of 32, <= L.n_ff) and computes only the live up rows [0, n_ff_g),
// ReLU^2+q8_1 blocks [0, n_ff_g), and down columns [0, n_ff_g) with exact down_off = n_ff_g * L.up_row.
//
// The MXFP4 dot product and q8_1 quantization match llama.cpp's ggml-cuda (MIT, see THIRD_PARTY_LICENSES) and
// iq_kernels.cu bit-for-bit when n_ff_g == L.n_ff.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kGrpNc = 4;
constexpr int kUpWarps = 8;

__device__ __forceinline__ int get_int_b1(const void* x, int i32) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(x) + i32 * 4;
    return (int) b[0] | ((int) b[1] << 8) | ((int) b[2] << 16) | ((int) b[3] << 24);
}

__device__ __forceinline__ int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t v = static_cast<uint32_t>(q4);
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (v >> (8 * i)) & 0xffu;
        lo |= (uint32_t) (uint8_t) table[byte & 0xfu] << (8 * i);
        hi |= (uint32_t) (uint8_t) table[byte >> 4] << (8 * i);
    }
    return make_int2((int) lo, (int) hi);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

struct Mxfp4W {
    int2 v[2];
    float dw;
};

__device__ __forceinline__ Mxfp4W load_mxfp4(const void* __restrict__ row, int kbx, int iqs) {
    const block_mxfp4* bq4 = reinterpret_cast<const block_mxfp4*>(row) + kbx;
    Mxfp4W w;
    w.v[0] = get_int_from_table_16(get_int_b1(bq4->qs, iqs + 0), kvalues_mxfp4);
    w.v[1] = get_int_from_table_16(get_int_b1(bq4->qs, iqs + 1), kvalues_mxfp4);
    w.dw = mxfp4_scale(bq4->e);
    return w;
}

__device__ __forceinline__ Mxfp4W load_mxfp4_smem(const uint8_t* __restrict__ row, int kbx, int iqs) {
    const uint8_t* b = row + kbx * 17;
    const uint8_t* qs = b + 1 + iqs * 4;
    const int q0 = (int) qs[0] | ((int) qs[1] << 8) | ((int) qs[2] << 16) | ((int) qs[3] << 24);
    const int q1 = (int) qs[4] | ((int) qs[5] << 8) | ((int) qs[6] << 16) | ((int) qs[7] << 24);
    Mxfp4W w;
    w.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
    w.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    w.dw = mxfp4_scale(b[0]);
    return w;
}

struct Q8Half {
    int q[4];
    float d;
};

__device__ __forceinline__ Q8Half load_q8_half(const block_q8_1* __restrict__ b, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(b->qs) + iqs;
    Q8Half x;
    x.q[0] = q8[0];
    x.q[1] = q8[4];
    x.q[2] = q8[1];
    x.q[3] = q8[5];
    x.d = __low2float(b->ds);
    return x;
}

__device__ __forceinline__ float apply_mxfp4_q8(const Mxfp4W& w, const Q8Half& x) {
    int sumi = 0;
    sumi = DP4A(w.v[0].x, x.q[0], sumi);
    sumi = DP4A(w.v[0].y, x.q[1], sumi);
    sumi = DP4A(w.v[1].x, x.q[2], sumi);
    sumi = DP4A(w.v[1].y, x.q[3], sumi);
    return (w.dw * x.d) * (float) sumi;
}

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem));
}

__device__ __forceinline__ void q8_1_store_local(float xi, block_q8_1* __restrict__ y, long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

// Fast path for n_embd == 768 (24 MXFP4 blocks = 408 B/row, pair = 816 B = 51 x 16 B): 2 up rows per warp.
__global__ void __launch_bounds__(256) ragged_up_mxfp4_768_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const uint16_t* __restrict__ grp_ff, const block_q8_1* __restrict__ xq,
    int max_n_ff, float* __restrict__ up_out) {
    __shared__ alignas(16) uint8_t sw[kUpWarps * 816];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = *n_groups;
    if (ng <= (int) gridDim.y) pdl_launch_dependents();
    if ((int) blockIdx.y >= ng) return;
    const int r0 = 2 * ((int) blockIdx.x * kUpWarps + warp);
    if (r0 >= max_n_ff) return;
    uint8_t* sw_w = sw + warp * 816;
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int nf = (int) grp_ff[g];
        if (r0 >= nf) continue;
        const uint8_t* wpair = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + (size_t) r0 * 408;
        __syncwarp();
        for (int u = lane; u < 51; u += 32) cp_async_16(sw_w + u * 16, wpair + u * 16);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += kGrpNc) {
            const int n = min(kGrpNc, e1 - e);
            int off[kGrpNc];
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) off[c] = ent_tok[e + min(c, n - 1)] * 24;
            float s0[kGrpNc], s1[kGrpNc];
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) s0[c] = s1[c] = 0.0f;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int kbx = p * 16 + kbx_l;
                if (kbx < 24) {
                    const Mxfp4W w0 = load_mxfp4_smem(sw_w, kbx, iqs);
                    const Mxfp4W w1 = load_mxfp4_smem(sw_w + 408, kbx, iqs);
#pragma unroll
                    for (int c = 0; c < kGrpNc; ++c) {
                        if (c < n) {
                            const Q8Half xh = load_q8_half(xq + off[c] + kbx, iqs);
                            s0[c] += apply_mxfp4_q8(w0, xh);
                            s1[c] += apply_mxfp4_q8(w1, xh);
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) {
                if (c < n) {
                    const float v0 = warp_sum(s0[c]);
                    const float v1 = warp_sum(s1[c]);
                    if (lane == 0) up_out[(size_t) (e + c) * max_n_ff + r0 + 0] = v0;
                    if (lane == 1) up_out[(size_t) (e + c) * max_n_ff + r0 + 1] = v1;
                }
            }
        }
    }
}

// Generic n_embd % 32 == 0 path: 1 up row per warp.
__global__ void __launch_bounds__(256) ragged_up_mxfp4_generic_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const uint16_t* __restrict__ grp_ff, const block_q8_1* __restrict__ xq,
    int n_embd, int max_n_ff, size_t up_row, float* __restrict__ up_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = *n_groups;
    if (ng <= (int) gridDim.y) pdl_launch_dependents();
    if ((int) blockIdx.y >= ng) return;
    const int r = (int) blockIdx.x * kUpWarps + warp;
    if (r >= max_n_ff) return;
    const int xb = n_embd / 32;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int nf = (int) grp_ff[g];
        if (r >= nf) continue;
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + (size_t) r * up_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += kGrpNc) {
            const int n = min(kGrpNc, e1 - e);
            int off[kGrpNc];
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
            float s[kGrpNc];
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) s[c] = 0.0f;
            for (int k = lane; k < xb * 2; k += 32) {
                const int kbx = k >> 1, iqs = (k & 1) << 1;
                const Mxfp4W w = load_mxfp4(wr, kbx, iqs);
#pragma unroll
                for (int c = 0; c < kGrpNc; ++c)
                    if (c < n) s[c] += apply_mxfp4_q8(w, load_q8_half(xq + off[c] + kbx, iqs));
            }
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) {
                if (c < n) {
                    const float v = warp_sum(s[c]);
                    if (lane == c) up_out[(size_t) (e + c) * max_n_ff + r] = v;
                }
            }
        }
    }
}

template<bool PDL>
__global__ void __launch_bounds__(256) ragged_relu2_q8_1_kernel(
    const float* __restrict__ up_out, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const uint16_t* __restrict__ grp_ff,
    int max_n_ff, float cap, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_launch_dependents();
    const int ng = *n_groups;
    if constexpr (PDL) pdl_wait();
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int nf = (int) grp_ff[g];
        if (c >= nf) continue;   // nf % 32 == 0 guarantees uniform warp participation
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const long long idx = (long long) e * max_n_ff + c;
            const float u = up_out[idx];
            const float r = fmaxf(cap * tanhf(u / cap), 0.0f);
            q8_1_store_local(__fmul_rn(r, r), hq, idx);
        }
    }
}

template<bool PDL>
__global__ void __launch_bounds__(256) ragged_down_mxfp4_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const uint16_t* __restrict__ grp_ff, const block_q8_1* __restrict__ hq,
    int n_embd, int max_n_ff, size_t up_row, float* __restrict__ out) {
    if constexpr (PDL) pdl_wait();
    const int ng = *n_groups;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_embd) return;
    const int hb_stride = max_n_ff / 32;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int nf = (int) grp_ff[g];
        const int nb = nf / 32;
        const size_t down_off = (size_t) nf * up_row;
        const size_t d_row = (size_t) nb * 17;
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + (size_t) r * d_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += kGrpNc) {
            const int n = min(kGrpNc, e1 - e);
            int off[kGrpNc];
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) off[c] = (e + min(c, n - 1)) * hb_stride;
            float s[kGrpNc];
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) s[c] = 0.0f;
            for (int k = lane; k < nb * 2; k += 32) {
                const int kbx = k >> 1, iqs = (k & 1) << 1;
                const Mxfp4W w = load_mxfp4(wr, kbx, iqs);
#pragma unroll
                for (int c = 0; c < kGrpNc; ++c)
                    if (c < n) s[c] += apply_mxfp4_q8(w, load_q8_half(hq + off[c] + kbx, iqs));
            }
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) {
                if (c < n) {
                    const float v = warp_sum(s[c]);
                    if (lane == c) out[(size_t) ent_dst[e + c] * n_embd + r] = v;
                }
            }
        }
    }
}

void check_ragged(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void native_expert_grouped_ragged_mxfp4(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                        const int32_t* ent_tok, const uint16_t* grp_ff, int64_t cap_groups,
                                        int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                                        void* stream, int64_t grid_groups, bool chain) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (L.gu_type != 39 || L.d_type != 39 || L.relu2_cap <= 0.0f || L.n_ff % 32 != 0 || L.n_embd % 32 != 0) {
        basalt::log::error("basalt", "native_expert_grouped_ragged_mxfp4: unsupported layout");
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255) & ~(size_t) 255;
    float* up_out = static_cast<float*>(scratch);
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3 * fa);
    const auto* X = static_cast<const block_q8_1*>(x_q8_1);
    const int64_t gy = (grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;

    if (L.n_embd == 768 && L.up_row == 408) {
        const dim3 gu((unsigned) ((L.n_ff + 2 * kUpWarps - 1) / (2 * kUpWarps)), (unsigned) gy);
        ragged_up_mxfp4_768_kernel<<<gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, grp_ff, X, (int) L.n_ff, up_out);
    } else {
        const dim3 gu((unsigned) ((L.n_ff + kUpWarps - 1) / kUpWarps), (unsigned) gy);
        ragged_up_mxfp4_generic_kernel<<<gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, grp_ff, X,
                                                          (int) L.n_embd, (int) L.n_ff, L.up_row, up_out);
    }
    check_ragged("native_expert_grouped_ragged/up");

    const dim3 gr((unsigned) ((L.n_ff + 255) / 256), (unsigned) gy);
    if (chain)
        launch_pdl(ragged_relu2_q8_1_kernel<true>, gr, dim3(256), 0, s, up_out, grp_start, n_groups, grp_ff, (int) L.n_ff,
                   L.relu2_cap, hq);
    else
        ragged_relu2_q8_1_kernel<false><<<gr, 256, 0, s>>>(up_out, grp_start, n_groups, grp_ff, (int) L.n_ff,
                                                           L.relu2_cap, hq);
    check_ragged("native_expert_grouped_ragged/relu2");

    const dim3 gd((unsigned) ((L.n_embd + 7) / 8), (unsigned) gy);
    if (chain)
        launch_pdl(ragged_down_mxfp4_kernel<true>, gd, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, grp_ff, hq,
                   (int) L.n_embd, (int) L.n_ff, L.up_row, out);
    else
        ragged_down_mxfp4_kernel<false><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, grp_ff, hq,
                                                           (int) L.n_embd, (int) L.n_ff, L.up_row, out);
    check_ragged("native_expert_grouped_ragged/down");
}

}  // namespace basalt::kernels
