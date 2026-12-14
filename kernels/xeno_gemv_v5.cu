#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

__device__ __forceinline__ uint32_t prmt_exp(uint32_t code, uint32_t lut_lo, uint32_t lut_hi) {
    return __byte_perm(lut_lo, lut_hi, 0x7770u | code);
}

__device__ __forceinline__ float decode_bf16_f32_prmt(uint32_t code, uint32_t sm, uint32_t lut_lo, uint32_t lut_hi) {
    uint32_t exp = prmt_exp(code, lut_lo, lut_hi);
    uint32_t f32 = ((sm & 0x80u) << 24) | (exp << 23) | ((sm & 0x7Fu) << 16);
    return (code == 7u) ? 0.0f : __uint_as_float(f32);
}

__global__ void __launch_bounds__(256) xeno_fused_gemv_v5_prmt_kernel(
    uint32_t lut_lo, uint32_t lut_hi,
    const uint8_t * __restrict__ in_3b, const uint2 * __restrict__ in_sm2,
    const uint32_t * __restrict__ row_exc_ptr, const uint32_t * __restrict__ exc_packed,
    const uint16_t * __restrict__ x_bf16, uint32_t M, uint32_t K, float * __restrict__ y_out)
{
    extern __shared__ uint16_t s_x16[];
    __shared__ uint4 s_3b_tile[49];
    __shared__ float warp_sums[8];
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t k8 = K >> 3;
    const uint4 *x4 = (const uint4 *)x_bf16;
    uint4 *sx4 = (uint4 *)s_x16;
    for (uint32_t g = tid; g < k8; g += 256u) sx4[g] = x4[g];
    __syncthreads();
    const size_t row_g_base = (size_t)row * k8;
    float acc = 0.0f;
    for (uint32_t g_tile = 0; g_tile < k8; g_tile += 256u) {
        const uint32_t tile_groups = (g_tile + 256u <= k8) ? 256u : (k8 - g_tile);
        const size_t tile_g_base = row_g_base + g_tile;
        const size_t tile_3b_off = tile_g_base * 3u;
        const size_t tile_bytes = (size_t)tile_groups * 3u;
        if (tid < 48u) {
            const size_t off_in_tile = (size_t)tid * 16u;
            const size_t global_off = tile_3b_off + off_in_tile;
            if (((tile_3b_off & 15u) == 0u) && (off_in_tile + 16u <= tile_bytes)) {
                s_3b_tile[tid] = *(const uint4 *)(in_3b + global_off);
            } else {
                uint4 tmp = make_uint4(0, 0, 0, 0);
                uint8_t *dst = (uint8_t *)&tmp;
                for (size_t k = 0; k < 16u && (off_in_tile + k) < tile_bytes; ++k) dst[k] = in_3b[global_off + k];
                s_3b_tile[tid] = tmp;
            }
        } else if (tid == 48u) { s_3b_tile[48] = make_uint4(0, 0, 0, 0); }
        __syncthreads();
        if (tid < tile_groups) {
            const uint32_t *s_u32 = (const uint32_t *)s_3b_tile;
            const uint32_t byte_off = tid * 3u;
            const uint32_t w_idx = byte_off >> 2;
            const uint32_t shift = (byte_off & 3u) * 8u;
            const uint32_t pack24 = __funnelshift_r(s_u32[w_idx], s_u32[w_idx + 1u], shift);
            const uint2 sm2 = in_sm2[tile_g_base + tid];
            const uint4 xv = sx4[g_tile + tid];
            acc = fmaf(decode_bf16_f32_prmt((pack24 >>  0) & 7u, (sm2.x >>  0) & 0xFFu, lut_lo, lut_hi), __uint_as_float((xv.x & 0xFFFFu) << 16), acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >>  3) & 7u, (sm2.x >>  8) & 0xFFu, lut_lo, lut_hi), __uint_as_float(xv.x & 0xFFFF0000u),      acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >>  6) & 7u, (sm2.x >> 16) & 0xFFu, lut_lo, lut_hi), __uint_as_float((xv.y & 0xFFFFu) << 16), acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >>  9) & 7u, (sm2.x >> 24) & 0xFFu, lut_lo, lut_hi), __uint_as_float(xv.y & 0xFFFF0000u),      acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >> 12) & 7u, (sm2.y >>  0) & 0xFFu, lut_lo, lut_hi), __uint_as_float((xv.z & 0xFFFFu) << 16), acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >> 15) & 7u, (sm2.y >>  8) & 0xFFu, lut_lo, lut_hi), __uint_as_float(xv.z & 0xFFFF0000u),      acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >> 18) & 7u, (sm2.y >> 16) & 0xFFu, lut_lo, lut_hi), __uint_as_float((xv.w & 0xFFFFu) << 16), acc);
            acc = fmaf(decode_bf16_f32_prmt((pack24 >> 21) & 7u, (sm2.y >> 24) & 0xFFu, lut_lo, lut_hi), __uint_as_float(xv.w & 0xFFFF0000u),      acc);
        }
        __syncthreads();
    }
    const uint32_t exc_beg = row_exc_ptr[row], exc_end = row_exc_ptr[row + 1u];
    for (uint32_t e = exc_beg + tid; e < exc_end; e += 256u) {
        const uint32_t pk = exc_packed[e];
        acc = fmaf(__uint_as_float((pk & 0xFFFFu) << 16), __uint_as_float((uint32_t)s_x16[pk >> 16] << 16), acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    if ((tid & 31u) == 0u) warp_sums[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        y_out[row] = total;
    }
}

extern "C" void xeno_gemv_v5_device(
    uint32_t lut_lo, uint32_t lut_hi,
    const uint8_t *d_3b, const uint8_t *d_sm,
    const uint32_t *d_row_ptr, const uint32_t *d_exc_packed,
    const uint16_t *d_x_bf16, uint32_t M, uint32_t K, float *d_y_out)
{
    xeno_fused_gemv_v5_prmt_kernel<<<M, 256, (size_t)K * sizeof(uint16_t)>>>(
        lut_lo, lut_hi, d_3b, (const uint2 *)d_sm, d_row_ptr, d_exc_packed, d_x_bf16, M, K, d_y_out);
}
