/*
 * TinyEXR - ARM NEON kernels (half<->float, byte interleave/split, predictor
 * prefix-sum/delta, Adler-32, and fpnge Huffman lookup/bit-pack).
 *
 * Copyright (c) 2014-2026 Syoyo Fujita and TinyEXR authors
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "exr_internal.h"

#if defined(EXR_NEON)

#include <arm_neon.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#define EXR_AARCH64 1
#endif

/* half <-> float via the AArch64 baseline FCVTL/FCVTN convert instructions
 * (vcvt_f32_f16 / vcvt_f16_f32), 8 elements per iteration with a 1-wide tail.
 * This mirrors the x86 F16C kernels (exr_half_to_float_f16c et al.): like F16C,
 * the hardware convert is bit-identical to the integer scalar path for every
 * finite / zero / inf / subnormal value, and quiets signalling NaNs (sets the
 * MSB of the payload) where the integer scalar preserves them. float->half is
 * round-to-nearest-even and bit-exact with the scalar (incl. NaN payloads). */
void exr_half_to_float_neon(const uint16_t *src, float *dst, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        uint16x8_t h = vld1q_u16(src + i);
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
        vst1q_f32(dst + i + 4,
                  vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))));
    }
    for (; i < count; ++i) {
        uint16x4_t t = vdup_n_u16(src[i]);
        dst[i] = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(t)), 0);
    }
}

void exr_float_to_half_neon(const float *src, uint16_t *dst, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i,
                  vcombine_u16(vreinterpret_u16_f16(lo), vreinterpret_u16_f16(hi)));
    }
    for (; i < count; ++i) {
        float16x4_t h = vcvt_f16_f32(vdupq_n_f32(src[i]));
        dst[i] = vget_lane_u16(vreinterpret_u16_f16(h), 0);
    }
}

/* De-split: dst[2i]=t1[i], dst[2i+1]=t2[i]. On AArch64, explicit vzip1q/vzip2q
 * + vst1q_u8 avoids the throughput bottleneck of st2.16b on wide OoO cores. */
void exr_interleave_neon(const uint8_t *src, uint8_t *dst, size_t n) {
    size_t half = (n + 1) / 2, n2 = n / 2, i = 0;
    const uint8_t *t1 = src, *t2 = src + half;
#if defined(EXR_AARCH64)
    for (; i + 32 <= n2; i += 32) {
        uint8x16_t a0 = vld1q_u8(t1 + i);
        uint8x16_t a1 = vld1q_u8(t1 + i + 16);
        uint8x16_t b0 = vld1q_u8(t2 + i);
        uint8x16_t b1 = vld1q_u8(t2 + i + 16);
        vst1q_u8(dst + 2 * i, vzip1q_u8(a0, b0));
        vst1q_u8(dst + 2 * i + 16, vzip2q_u8(a0, b0));
        vst1q_u8(dst + 2 * i + 32, vzip1q_u8(a1, b1));
        vst1q_u8(dst + 2 * i + 48, vzip2q_u8(a1, b1));
    }
    for (; i + 16 <= n2; i += 16) {
        uint8x16_t a = vld1q_u8(t1 + i);
        uint8x16_t b = vld1q_u8(t2 + i);
        vst1q_u8(dst + 2 * i, vzip1q_u8(a, b));
        vst1q_u8(dst + 2 * i + 16, vzip2q_u8(a, b));
    }
#else
    for (; i + 16 <= n2; i += 16) {
        uint8x16x2_t v;
        v.val[0] = vld1q_u8(t1 + i);
        v.val[1] = vld1q_u8(t2 + i);
        vst2q_u8(dst + 2 * i, v);
    }
#endif
    for (; i < n2; ++i) {
        dst[2 * i] = t1[i];
        dst[2 * i + 1] = t2[i];
    }
    if (n & 1) dst[n - 1] = t1[n2];
}

/* Forward byte split: even-position bytes into the first half, odd into the
 * second. Bit-identical to exr_interleave_encode_scalar. */
void exr_interleave_encode_neon(const uint8_t *src, uint8_t *dst, size_t n) {
    size_t half = (n + 1) / 2, n2 = n / 2, i = 0;
    uint8_t *t1 = dst, *t2 = dst + half;
#if defined(EXR_AARCH64)
    for (; i + 32 <= n2; i += 32) {
        uint8x16_t a0 = vld1q_u8(src + 2 * i);
        uint8x16_t b0 = vld1q_u8(src + 2 * i + 16);
        uint8x16_t a1 = vld1q_u8(src + 2 * i + 32);
        uint8x16_t b1 = vld1q_u8(src + 2 * i + 48);
        vst1q_u8(t1 + i, vuzp1q_u8(a0, b0));
        vst1q_u8(t2 + i, vuzp2q_u8(a0, b0));
        vst1q_u8(t1 + i + 16, vuzp1q_u8(a1, b1));
        vst1q_u8(t2 + i + 16, vuzp2q_u8(a1, b1));
    }
    for (; i + 16 <= n2; i += 16) {
        uint8x16_t a = vld1q_u8(src + 2 * i);
        uint8x16_t b = vld1q_u8(src + 2 * i + 16);
        vst1q_u8(t1 + i, vuzp1q_u8(a, b));
        vst1q_u8(t2 + i, vuzp2q_u8(a, b));
    }
#else
    for (; i + 16 <= n2; i += 16) {
        uint8x16x2_t v = vld2q_u8(src + 2 * i);
        vst1q_u8(t1 + i, v.val[0]);
        vst1q_u8(t2 + i, v.val[1]);
    }
#endif
    for (; i < n2; ++i) {
        t1[i] = src[2 * i];
        t2[i] = src[2 * i + 1];
    }
    if (n & 1) t1[n2] = src[n - 1];
}

/* Predictor decode: byte prefix-sum mod 256 with a -128 bias per step,
 * bit-identical to exr_predictor_decode_scalar. Within each 16-byte chunk the
 * prefix sum is built by log2(16) lane shifts (vextq from a zero vector);
 * `run` carries the cumulative total in a vector register (no store-to-load
 * forwarding stall or GPR round-trip). */
void exr_predictor_decode_neon(uint8_t *p, size_t n) {
    const uint8x16_t bias = vdupq_n_u8(128);
    const uint8x16_t z = vdupq_n_u8(0);
    uint8_t running;
    size_t i;
    if (n == 0) return;
    running = p[0];
    i = 1;
#if defined(EXR_AARCH64)
    {
        uint8x16_t run = vdupq_n_u8(running);
        for (; i + 16 <= n; i += 16) {
            uint8x16_t x = vld1q_u8(p + i);
            x = vsubq_u8(x, bias);               /* b = p - 128 */
            x = vaddq_u8(x, vextq_u8(z, x, 15)); /* << 1 byte */
            x = vaddq_u8(x, vextq_u8(z, x, 14)); /* << 2 */
            x = vaddq_u8(x, vextq_u8(z, x, 12)); /* << 4 */
            x = vaddq_u8(x, vextq_u8(z, x, 8));  /* << 8 -> full 16-lane prefix sum */
            x = vaddq_u8(x, run);
            vst1q_u8(p + i, x);
            run = vdupq_laneq_u8(x, 15);
        }
        running = vgetq_lane_u8(run, 0);
    }
#else
    for (; i + 16 <= n; i += 16) {
        uint8x16_t x = vld1q_u8(p + i);
        x = vsubq_u8(x, bias);
        x = vaddq_u8(x, vextq_u8(z, x, 15));
        x = vaddq_u8(x, vextq_u8(z, x, 14));
        x = vaddq_u8(x, vextq_u8(z, x, 12));
        x = vaddq_u8(x, vextq_u8(z, x, 8));
        x = vaddq_u8(x, vdupq_n_u8(running));
        vst1q_u8(p + i, x);
        running = p[i + 15];
    }
#endif
    for (; i < n; ++i) {
        int d = (int)running + (int)p[i] - 128;
        p[i] = (uint8_t)d;
        running = p[i];
    }
}

/* Predictor encode: per-byte delta (cur - prev + 128) mod 256, in place,
 * bit-identical to exr_predictor_encode_scalar. Keeps the previous chunk in a
 * vector register so `vextq_u8(prev_vec, cur, 15)` supplies the shifted
 * predecessors in a single instruction with zero GPR transfers. */
void exr_predictor_encode_neon(uint8_t *p, size_t n) {
    const uint8x16_t bias = vdupq_n_u8(128);
    uint8_t prev;
    uint8x16_t prev_vec;
    size_t i;
    if (n == 0) return;
    prev = p[0];
    prev_vec = vdupq_n_u8(prev);
    i = 1;
    for (; i + 32 <= n; i += 32) {
        uint8x16_t cur0 = vld1q_u8(p + i);
        uint8x16_t cur1 = vld1q_u8(p + i + 16);
        uint8x16_t sh0 = vextq_u8(prev_vec, cur0, 15);
        uint8x16_t sh1 = vextq_u8(cur0, cur1, 15);
        vst1q_u8(p + i, vaddq_u8(vsubq_u8(cur0, sh0), bias));
        vst1q_u8(p + i + 16, vaddq_u8(vsubq_u8(cur1, sh1), bias));
        prev_vec = cur1;
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16_t cur = vld1q_u8(p + i);
        uint8x16_t sh = vextq_u8(prev_vec, cur, 15);
        vst1q_u8(p + i, vaddq_u8(vsubq_u8(cur, sh), bias));
        prev_vec = cur;
    }
    prev = vgetq_lane_u8(prev_vec, 15);
    for (; i < n; ++i) {
        int cur = p[i];
        p[i] = (uint8_t)(cur - prev + (128 + 256));
        prev = (uint8_t)cur;
    }
}

/* Vectorized Adler-32 (baseline ARMv8.0-A NEON, no dotprod required).
 * Processes 32-byte chunks in blocks of <= 4096 bytes (128 chunks) before
 * reducing modulo 65521; bit-identical to exr_adler32_scalar. */
uint32_t exr_adler32_neon(const uint8_t *data, size_t n, uint32_t adler) {
#if defined(EXR_AARCH64)
    static const uint8_t kW0[16] = {32, 31, 30, 29, 28, 27, 26, 25,
                                    24, 23, 22, 21, 20, 19, 18, 17};
    static const uint8_t kW1[16] = {16, 15, 14, 13, 12, 11, 10, 9,
                                    8,  7,  6,  5,  4,  3,  2,  1};
    const uint8x16_t w0v = vld1q_u8(kW0);
    const uint8x16_t w1v = vld1q_u8(kW1);
    const uint8x8_t w0_lo = vget_low_u8(w0v);
    const uint8x8_t w1_lo = vget_low_u8(w1v);
    uint32_t s1 = adler & 0xffffu;
    uint32_t s2 = (adler >> 16) & 0xffffu;

    while (n >= 32) {
        size_t block = n > 4096u ? 4096u : n;
        size_t chunks = block >> 5;
        size_t c;
        uint32x4_t vs1 = vdupq_n_u32(0);
        uint32x4_t vs1_acc = vdupq_n_u32(0);
        uint32x4_t vs2 = vdupq_n_u32(0);
        for (c = 0; c < chunks; ++c) {
            uint8x16_t b0 = vld1q_u8(data);
            uint8x16_t b1 = vld1q_u8(data + 16);
            uint16x8_t p = vaddq_u16(vpaddlq_u8(b0), vpaddlq_u8(b1));
            uint16x8_t w0 = vmlal_high_u8(vmull_u8(vget_low_u8(b0), w0_lo), b0, w0v);
            uint16x8_t w1 = vmlal_high_u8(vmull_u8(vget_low_u8(b1), w1_lo), b1, w1v);
            vs1_acc = vaddq_u32(vs1_acc, vs1);
            vs1 = vpadalq_u16(vs1, p);
            vs2 = vpadalq_u16(vs2, vaddq_u16(w0, w1));
            data += 32;
        }
        {
            uint64_t sum1 = (uint64_t)vaddvq_u32(vs1);
            uint64_t acc1 = (uint64_t)vaddvq_u32(vs1_acc);
            uint64_t sum2 = (uint64_t)vaddvq_u32(vs2);
            s2 = (uint32_t)(((uint64_t)s2 + (uint64_t)chunks * 32u * (uint64_t)s1 +
                             acc1 * 32u + sum2) %
                            65521u);
            s1 = (uint32_t)(((uint64_t)s1 + sum1) % 65521u);
        }
        n -= chunks << 5;
    }
    if (n > 0) {
        while (n--) {
            s1 += *data++;
            s2 += s1;
        }
        s1 %= 65521u;
        s2 %= 65521u;
    }
    return (s2 << 16) | s1;
#else
    return exr_adler32_scalar(data, n, adler);
#endif
}

/* fpnge-style TBL Huffman-table lookup (mirrors exr_fpnge_lookup_sse41/avx2).
 * Symbols [0,15] and [240,255] are looked up by low nibble via vqtbl1q_u8;
 * [16,239] share code length 12 (mid_nbits) with code = mid_lowbits[hi] |
 * (revnib[lo] << 8). */
void exr_fpnge_lookup_neon(const exr_fpnge_table *t, const uint8_t *src,
                           size_t count, uint8_t *nb, uint8_t *blo,
                           uint8_t *bhi) {
#if defined(EXR_AARCH64)
    static const uint8_t kRevNib[16] = {0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE,
                                        0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF};
    size_t i = 0;
    if (t->mid_nbits == 12) {
        const uint8x16_t f16n = vld1q_u8(t->first16_nbits);
        const uint8x16_t f16b = vld1q_u8(t->first16_bits);
        const uint8x16_t l16n = vld1q_u8(t->last16_nbits);
        const uint8x16_t l16b = vld1q_u8(t->last16_bits);
        const uint8x16_t midl = vld1q_u8(t->mid_lowbits);
        const uint8x16_t rev = vld1q_u8(kRevNib);
        const uint8x16_t nib = vdupq_n_u8(0x0F);
        const uint8x16_t midn = vdupq_n_u8(t->mid_nbits);
        const uint8x16_t c16 = vdupq_n_u8(16);
        const uint8x16_t c240 = vdupq_n_u8(240);
        for (; i + 16 <= count; i += 16) {
            uint8x16_t b = vld1q_u8(src + i);
            uint8x16_t lo = vandq_u8(b, nib);
            uint8x16_t hi = vshrq_n_u8(b, 4);
            uint8x16_t fnb = vqtbl1q_u8(f16n, lo);
            uint8x16_t fb = vqtbl1q_u8(f16b, lo);
            uint8x16_t lnb = vqtbl1q_u8(l16n, lo);
            uint8x16_t lb = vqtbl1q_u8(l16b, lo);
            uint8x16_t mlo = vqtbl1q_u8(midl, hi);
            uint8x16_t mhi = vqtbl1q_u8(rev, lo);
            uint8x16_t is_first = vcltq_u8(b, c16);
            uint8x16_t is_last = vcgeq_u8(b, c240);
            uint8x16_t fl = vorrq_u8(is_first, is_last);
            uint8x16_t rnb = vbslq_u8(is_first, fnb, vbslq_u8(is_last, lnb, midn));
            uint8x16_t rlo = vbslq_u8(is_first, fb, vbslq_u8(is_last, lb, mlo));
            vst1q_u8(nb + i, rnb);
            vst1q_u8(blo + i, rlo);
            vst1q_u8(bhi + i, vbicq_u8(mhi, fl));
        }
    }
    if (i < count)
        exr_fpnge_lookup_scalar(t, src + i, count - i, nb + i, blo + i, bhi + i);
#else
    exr_fpnge_lookup_scalar(t, src, count, nb, blo, bhi);
#endif
}

/* NEON bit-pack stage: combine consecutive code pairs into 32-bit groups using
 * native per-lane variable shifts (vshlq_u32) and pairwise widening add
 * (vpaddlq_u16). Bit-identical to exr_fpnge_pack16_scalar. */
size_t exr_fpnge_pack16_neon(const uint8_t *nb, const uint8_t *blo,
                             const uint8_t *bhi, size_t count,
                             uint32_t *combined, uint32_t *cnb) {
    size_t i = 0, np = count / 2, k;
#if defined(EXR_AARCH64)
    const uint32x4_t m16 = vdupq_n_u32(0xFFFFu);
    for (; i + 16 <= count; i += 16) {
        uint8x16_t vblo = vld1q_u8(blo + i);
        uint8x16_t vbhi = vld1q_u8(bhi + i);
        uint8x16_t vnb = vld1q_u8(nb + i);
        uint32x4_t clo = vreinterpretq_u32_u8(vzip1q_u8(vblo, vbhi));
        uint32x4_t chi = vreinterpretq_u32_u8(vzip2q_u8(vblo, vbhi));
        uint16x8_t nlo16 = vmovl_u8(vget_low_u8(vnb));
        uint16x8_t nhi16 = vmovl_high_u8(vnb);
        uint32x4_t e0 = vandq_u32(clo, m16);
        uint32x4_t o0 = vshrq_n_u32(clo, 16);
        int32x4_t sh0 = vreinterpretq_s32_u32(
            vandq_u32(vreinterpretq_u32_u16(nlo16), m16));
        uint32x4_t cm0 = vorrq_u32(e0, vshlq_u32(o0, sh0));
        uint32x4_t e1 = vandq_u32(chi, m16);
        uint32x4_t o1 = vshrq_n_u32(chi, 16);
        int32x4_t sh1 = vreinterpretq_s32_u32(
            vandq_u32(vreinterpretq_u32_u16(nhi16), m16));
        uint32x4_t cm1 = vorrq_u32(e1, vshlq_u32(o1, sh1));
        vst1q_u32(combined + i / 2, cm0);
        vst1q_u32(combined + i / 2 + 4, cm1);
        vst1q_u32(cnb + i / 2, vpaddlq_u16(nlo16));
        vst1q_u32(cnb + i / 2 + 4, vpaddlq_u16(nhi16));
    }
#endif
    for (k = i / 2; k < np; ++k) {
        uint32_t e = (uint32_t)blo[2 * k] | ((uint32_t)bhi[2 * k] << 8);
        uint32_t o = (uint32_t)blo[2 * k + 1] | ((uint32_t)bhi[2 * k + 1] << 8);
        combined[k] = e | (o << nb[2 * k]);
        cnb[k] = (uint32_t)nb[2 * k] + nb[2 * k + 1];
    }
    return np;
}

#endif /* EXR_NEON */
