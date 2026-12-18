// M1: XENO v7 / v7e block decoder on CUDA.
//
// Decodes one .xnt BF16 payload block-parallel: one CUDA block per XENO block
// (16384 BF16 values). Each XENO block is independent (the CPU loader
// parallelises them with OpenMP), so the GPU gets thousands of independent
// blocks. Inside a block, mode 3 (v7e) splits the symbol stream over 4 range
// coders: 4 threads decode them serially, then the whole block unpacks in
// parallel. The range coder itself is serial by nature; the parallelism is
// across blocks.
//
// This is a prototype: build it, run tests/verify_decode.py against the CPU
// codec on real shards, and treat every mismatch as a bug here.
//
// Build: nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC kernels/xnt_decode.cu -o libxnt_decode.so

#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#define XNT_BLK 16384

#pragma pack(push, 1)
struct V7Hdr { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; };
struct V7Exc { uint16_t idx; uint8_t exp_val; };
struct V7EHdr { uint8_t lut16[16]; uint16_t n_exc, n; uint16_t freqs[16];
                uint32_t rc_bytes; uint32_t exc_off; };
struct V7E4Hdr { uint8_t lut16[16]; uint16_t n_exc, n; uint16_t freqs[16];
                 uint32_t rc_bytes[4]; uint32_t exc_off; };
#pragma pack(pop)

struct RangeDec { uint32_t low, range, code; const uint8_t *buf; uint32_t pos, len; };

__device__ __forceinline__ void rc_init(RangeDec *rc, const uint8_t *in, uint32_t len) {
    rc->low = 0; rc->range = 0xFFFFFFFFu; rc->code = 0;
    rc->buf = in; rc->pos = 0; rc->len = len;
    for (int i = 0; i < 4; i++) {
        uint8_t b = (rc->pos < rc->len) ? rc->buf[rc->pos++] : 0;
        rc->code = (rc->code << 8) | b;
    }
}

__device__ __forceinline__ uint32_t rc_freq(RangeDec *rc, uint32_t total) {
    rc->range /= total;
    return (rc->code - rc->low) / rc->range;
}

__device__ __forceinline__ void rc_upd(RangeDec *rc, uint32_t cum, uint32_t freq) {
    rc->low += cum * rc->range; rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < (1u << 24) ||
           (rc->range < (1u << 16) &&
            ((rc->range = (uint32_t)(-(int32_t)rc->low) & ((1u << 16) - 1u)), true))) {
        uint8_t b = (rc->pos < rc->len) ? rc->buf[rc->pos++] : 0;
        rc->code = (rc->code << 8) | b; rc->range <<= 8; rc->low <<= 8;
    }
}

extern "C" __global__ void xnt_decode_blocks_kernel(
        const uint8_t *__restrict__ payload,
        const uint64_t *__restrict__ offsets,
        uint16_t *__restrict__ out,
        uint8_t *__restrict__ modes,
        int n_blocks)
{
    const int b = blockIdx.x;
    if (b >= n_blocks) return;
    const int tid = threadIdx.x;
    const uint8_t *blk = payload + offsets[b];
    uint16_t *wo = out + (size_t)b * XNT_BLK;
    const uint8_t mode = blk[0];
    if (modes) modes[b] = mode;

    // Shared memory is the occupancy limiter (T4: 64 KB/SM, 28 KB/block -> 2 blocks).
    // nib (8 KB) is only used by modes 0/1 and nibk (4 streams x 2048 packed nibbles,
    // 8 KB) only by mode 3, so they share one buffer; sym (4 KB) is the inverse CDF.
    // Total ~12 KB -> ~5 blocks/SM, i.e. 2.5x more serial decoders in flight.
    __shared__ union { uint8_t nib[XNT_BLK / 2]; uint8_t nibk[4][4096 / 2]; } ub;
    __shared__ uint8_t sym[4096];
    __shared__ uint8_t lut[16];
    __shared__ uint16_t freqs[16];
    __shared__ uint32_t cum[17];
    // `sym[v] = tid` over [cum[s], cum[s]+freq) is memset-like: nvcc vectorizes it to
    // 16-byte shared stores, and cum[s] is arbitrary -> misaligned shared address fault.
    // volatile keeps it byte-wise.
    volatile uint8_t *vsym = sym;

    if (mode == 2) {                              // raw block
        const uint8_t *raw = blk + 8;
        for (int j = tid; j < XNT_BLK; j += blockDim.x)
            wo[j] = (uint16_t)(raw[2 * j] | (raw[2 * j + 1] << 8));
        return;
    }

    const uint8_t *hdr = blk + 8;
    const uint8_t *sm;
    uint32_t nexc, exc_off;

    // The .xnt payload is a byte stream: hdr has NO alignment guarantee (block
    // offsets are arbitrary). A 2/4-byte load through a packed struct at an odd
    // address faults on CUDA ("misaligned address"). Parse from an aligned copy.
    __shared__ uint32_t hbufw[18];                // 72 bytes, 4-byte aligned
    uint8_t *hbuf = (uint8_t *)hbufw;
    if (tid < 72) hbuf[tid] = hdr[tid];
    __syncthreads();
    const V7Hdr  *h0 = (const V7Hdr *)hbuf;
    const V7EHdr *h1 = (const V7EHdr *)hbuf;
    const V7E4Hdr *h3 = (const V7E4Hdr *)hbuf;

    if (mode == 0) {                             // v7: fixed 4-bit codes
        if (tid < 16) lut[tid] = h0->lut16[tid];
        const uint8_t *src = hdr + sizeof(V7Hdr);
        for (int j = tid; j < XNT_BLK / 2; j += blockDim.x) ub.nib[j] = src[j];
        sm = src + XNT_BLK / 2;
        exc_off = h0->exc_off;
        nexc = h0->n_exc;
    } else if (mode == 1) {                       // v7e, one range coder
        if (tid < 16) { lut[tid] = h1->lut16[tid]; freqs[tid] = h1->freqs[tid]; }
        if (tid == 0) {
            cum[0] = 0;
            for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + h1->freqs[s];
        }
        __syncthreads();
        if (tid < 16) {
            uint32_t c = cum[tid], f = freqs[tid];
            for (uint32_t v = c; v < c + f; v++) vsym[v] = (uint8_t)tid;
        }
        __syncthreads();
        if (tid == 0) {
            RangeDec rc;
            rc_init(&rc, hdr + sizeof(V7EHdr), h1->rc_bytes);
            for (uint32_t p = 0; p < XNT_BLK; p++) {
                uint32_t v = rc_freq(&rc, 4096);
                uint8_t s = sym[v < 4096 ? v : 4095];
                rc_upd(&rc, cum[s], freqs[s]);
                if (p & 1) ub.nib[p >> 1] |= (uint8_t)(s << 4);
                else       ub.nib[p >> 1] = s;
            }
        }
        __syncthreads();
        sm = (const uint8_t *)(hdr + sizeof(V7EHdr) + h1->rc_bytes);
        exc_off = h1->exc_off;
        nexc = h1->n_exc;
    } else {                                     // mode 3: v7e, 4 range coders
        if (tid < 16) { lut[tid] = h3->lut16[tid]; freqs[tid] = h3->freqs[tid]; }
        if (tid == 0) {
            cum[0] = 0;
            for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + h3->freqs[s];
        }
        __syncthreads();
        if (tid < 16) {
            uint32_t c = cum[tid], f = freqs[tid];
            for (uint32_t v = c; v < c + f; v++) vsym[v] = (uint8_t)tid;
        }
        __syncthreads();
        if (tid < 4) {                           // one serial range decoder per stream
            const uint8_t *p = hdr + sizeof(V7E4Hdr);
            uint32_t off = 0;
            for (int k = 0; k < 4; k++) {
                if (k == tid) {
                    RangeDec rc;
                    rc_init(&rc, p + off, h3->rc_bytes[k]);
                    for (uint32_t i = 0; i < 4096; i++) {
                        uint32_t v = rc_freq(&rc, 4096);
                        uint8_t s = sym[v < 4096 ? v : 4095];
                        rc_upd(&rc, cum[s], freqs[s]);
                        // stream k owns positions p % 4 == k; pack them two per byte
                        if (i & 1) ub.nibk[tid][i >> 1] |= (uint8_t)(s << 4);
                        else       ub.nibk[tid][i >> 1] = s;
                    }
                    break;
                }
                off += h3->rc_bytes[k];
            }
        }
        __syncthreads();
        sm = (const uint8_t *)(hdr + (h3->exc_off - XNT_BLK));
        exc_off = h3->exc_off;
        nexc = h3->n_exc;
    }

    __syncthreads();
    for (int e = tid; e < XNT_BLK; e += blockDim.x) {
        uint8_t c;
        if (mode == 3) {                       // stream symbol s = 4*i + k holds nibble s of the v7 layout
            // The v7 nibble layout is interleaved by 16: weight e lives at byte
            // (e>>5)*16 + (e&15), nibble (e>>4)&1 -> sequential index seq below.
            // Stream k's symbol i is sequential index 4*i+k (what the encoder feeds),
            // so the old "stream p%4, index p/4" mapping read the right symbols but
            // assigned them to the wrong weights (verified: 80% wrong values on GPU,
            // 0 after this fix in the CPU mirror of this kernel).
            uint32_t seq = ((e >> 5) << 5) + 2 * (e & 15) + ((e >> 4) & 1);
            uint32_t i = seq >> 2;
            c = (uint8_t)((ub.nibk[seq & 3][i >> 1] >> (4 * (i & 1))) & 0xF);
        } else {
            uint8_t nb = ub.nib[(e >> 5) * 16 + (e & 15)];
            c = ((e & 31) < 16) ? (nb & 15) : (nb >> 4);
        }
        uint8_t s = sm[e];
        uint8_t ev = lut[c];
        wo[e] = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)ev << 7) | (s & 0x7F));
    }
    __syncthreads();
    // Exceptions are 3-byte records at an unaligned address: read them byte-wise.
    const uint8_t *exb = hdr + exc_off;
    for (uint32_t k = tid; k < nexc; k += blockDim.x) {
        const uint8_t *p = exb + 3u * k;
        uint16_t id = (uint16_t)(p[0] | (p[1] << 8));
        uint8_t s = sm[id];
        wo[id] = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)p[2] << 7) | (s & 0x7F));
    }
}

// Host entry point, called from Python via ctypes.
//   payload : .xnt payload bytes (all blocks of one tensor)
//   offsets : uint64 block offsets (n_blocks entries, as stored in .xnt)
//   out     : n_blocks * 16384 BF16 values
//   modes   : optional n_blocks diagnostic array (may be NULL)
// Returns 0 on success.
extern "C" int xnt_decode_blocks(const void *payload, const void *offsets,
                                void *out, void *modes, int n_blocks) {
    if (n_blocks <= 0) return 0;
    xnt_decode_blocks_kernel<<<n_blocks, 128>>>(
        (const uint8_t *)payload, (const uint64_t *)offsets,
        (uint16_t *)out, (uint8_t *)modes, n_blocks);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}


