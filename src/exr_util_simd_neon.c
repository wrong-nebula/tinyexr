/*
 * TinyEXR - ARM NEON kernels for the util module (integer<->float packs,
 * resize accumulation, 3x3 matrix apply). Compile-time selected on ARM; each
 * kernel reproduces its scalar reference (round-to-nearest-even via vcvtnq,
 * NaN scrubbed to 0 via FMAXNM/FMINNM, hoisted 3x3 matrix apply).
 *
 * Copyright (c) 2014-2026 Syoyo Fujita and TinyEXR authors
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "exr_internal.h"

#if defined(EXR_NEON)

#include <arm_neon.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#define EXR_UTIL_AARCH64 1
#endif

void exr_u8_to_f32_neon(float *dst, const uint8_t *src, size_t n, float scale) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t w16 = vmovl_u8(vld1_u8(src + i));
        uint32x4_t lo = vmovl_u16(vget_low_u16(w16));
        uint32x4_t hi = vmovl_u16(vget_high_u16(w16));
        vst1q_f32(dst + i, vmulq_n_f32(vcvtq_f32_u32(lo), scale));
        vst1q_f32(dst + i + 4, vmulq_n_f32(vcvtq_f32_u32(hi), scale));
    }
    for (; i < n; ++i) dst[i] = (float)src[i] * scale;
}

void exr_u16_to_f32_neon(float *dst, const uint16_t *src, size_t n,
                         float scale) {
    size_t i = 0;
#if defined(EXR_UTIL_AARCH64)
    for (; i + 8 <= n; i += 8) {
        uint16x8_t h = vld1q_u16(src + i);
        uint32x4_t lo = vmovl_u16(vget_low_u16(h));
        uint32x4_t hi = vmovl_high_u16(h);
        vst1q_f32(dst + i, vmulq_n_f32(vcvtq_f32_u32(lo), scale));
        vst1q_f32(dst + i + 4, vmulq_n_f32(vcvtq_f32_u32(hi), scale));
    }
#endif
    for (; i + 4 <= n; i += 4) {
        uint32x4_t w = vmovl_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vmulq_n_f32(vcvtq_f32_u32(w), scale));
    }
    for (; i < n; ++i) dst[i] = (float)src[i] * scale;
}

static inline float32x4_t neon_prep(float32x4_t v, float32x4_t zero,
                                    float32x4_t maxv) {
#if defined(EXR_UTIL_AARCH64)
    /* IEEE 754-2008 maxNum(NaN, +0.0f) == +0.0f, so FMAXNM + FMINNM scrubs
     * NaNs and clamps negatives/overflows to [0, maxv] in 2 instructions. */
    return vminnmq_f32(vmaxnmq_f32(v, zero), maxv);
#else
    uint32x4_t isnum = vceqq_f32(v, v); /* 0 where NaN */
    v = vbslq_f32(isnum, v, zero);
    v = vmaxq_f32(v, zero);
    return vminq_f32(v, maxv);
#endif
}

void exr_f32_to_u8_neon(uint8_t *dst, const float *src, size_t n, float scale) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t maxv = vdupq_n_f32(255.0f);
    size_t i = 0;
#if defined(EXR_UTIL_AARCH64)
    for (; i + 16 <= n; i += 16) {
        uint32x4_t u0 = vcvtnq_u32_f32(
            neon_prep(vmulq_n_f32(vld1q_f32(src + i), scale), zero, maxv));
        uint32x4_t u1 = vcvtnq_u32_f32(
            neon_prep(vmulq_n_f32(vld1q_f32(src + i + 4), scale), zero, maxv));
        uint32x4_t u2 = vcvtnq_u32_f32(
            neon_prep(vmulq_n_f32(vld1q_f32(src + i + 8), scale), zero, maxv));
        uint32x4_t u3 = vcvtnq_u32_f32(
            neon_prep(vmulq_n_f32(vld1q_f32(src + i + 12), scale), zero, maxv));
        uint16x8_t h0 = vqmovn_high_u32(vqmovn_u32(u0), u1);
        uint16x8_t h1 = vqmovn_high_u32(vqmovn_u32(u2), u3);
        vst1q_u8(dst + i, vqmovn_high_u16(vqmovn_u16(h0), h1));
    }
#endif
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vmulq_n_f32(vld1q_f32(src + i), scale);
        uint32x4_t u = vcvtnq_u32_f32(neon_prep(v, zero, maxv));
        uint16x4_t u16 = vqmovn_u32(u);
        uint8x8_t u8 = vqmovn_u16(vcombine_u16(u16, u16));
        dst[i + 0] = vget_lane_u8(u8, 0);
        dst[i + 1] = vget_lane_u8(u8, 1);
        dst[i + 2] = vget_lane_u8(u8, 2);
        dst[i + 3] = vget_lane_u8(u8, 3);
    }
    for (; i < n; ++i) {
        float v = src[i] * scale;
        if (!(v > 0.0f)) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        v = (v + 12582912.0f) - 12582912.0f;
        dst[i] = (uint8_t)v;
    }
}

void exr_f32_to_u16_neon(uint16_t *dst, const float *src, size_t n, float scale) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t maxv = vdupq_n_f32(65535.0f);
    size_t i = 0;
#if defined(EXR_UTIL_AARCH64)
    for (; i + 8 <= n; i += 8) {
        uint32x4_t u0 = vcvtnq_u32_f32(
            neon_prep(vmulq_n_f32(vld1q_f32(src + i), scale), zero, maxv));
        uint32x4_t u1 = vcvtnq_u32_f32(
            neon_prep(vmulq_n_f32(vld1q_f32(src + i + 4), scale), zero, maxv));
        vst1q_u16(dst + i, vqmovn_high_u32(vqmovn_u32(u0), u1));
    }
#endif
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vmulq_n_f32(vld1q_f32(src + i), scale);
        uint32x4_t u = vcvtnq_u32_f32(neon_prep(v, zero, maxv));
        vst1_u16(dst + i, vqmovn_u32(u));
    }
    for (; i < n; ++i) {
        float v = src[i] * scale;
        if (!(v > 0.0f)) v = 0.0f;
        if (v > 65535.0f) v = 65535.0f;
        v = (v + 12582912.0f) - 12582912.0f;
        dst[i] = (uint16_t)v;
    }
}

void exr_axpy_neon(float *acc, const float *x, float w, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t a = vld1q_f32(acc + i);
        float32x4_t p = vmulq_n_f32(vld1q_f32(x + i), w);
        vst1q_f32(acc + i, vaddq_f32(a, p));
    }
    for (; i < n; ++i) acc[i] += x[i] * w;
}

/* Interleaved 3x3 apply: out.rgb = M * in.rgb; 4th channel (alpha) passes
 * through. Hoists all 9 matrix coefficients into registers and processes 4
 * pixels per iteration via vld3q/vst3q (ch==3) or vld4q/vst4q (ch==4). */
void exr_mat3_neon(float *dst, const float *src, size_t px, int ch,
                   const float *m) {
    float m0, m1, m2, m3, m4, m5, m6, m7, m8;
    size_t i = 0;
    if (ch < 3) {
        exr_mat3_scalar(dst, src, px, ch, m);
        return;
    }
    m0 = m[0]; m1 = m[1]; m2 = m[2];
    m3 = m[3]; m4 = m[4]; m5 = m[5];
    m6 = m[6]; m7 = m[7]; m8 = m[8];

#if defined(EXR_UTIL_AARCH64)
    if (ch == 4) {
        for (; i + 4 <= px; i += 4) {
            float32x4x4_t p = vld4q_f32(src + i * 4);
            float32x4_t r = p.val[0], g = p.val[1], b = p.val[2];
            float32x4x4_t o;
            o.val[0] = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(g, m1), r, m0), b, m2);
            o.val[1] = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(g, m4), r, m3), b, m5);
            o.val[2] = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(g, m7), r, m6), b, m8);
            o.val[3] = p.val[3];
            vst4q_f32(dst + i * 4, o);
        }
    } else if (ch == 3) {
        for (; i + 4 <= px; i += 4) {
            float32x4x3_t p = vld3q_f32(src + i * 3);
            float32x4_t r = p.val[0], g = p.val[1], b = p.val[2];
            float32x4x3_t o;
            o.val[0] = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(g, m1), r, m0), b, m2);
            o.val[1] = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(g, m4), r, m3), b, m5);
            o.val[2] = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(g, m7), r, m6), b, m8);
            vst3q_f32(dst + i * 3, o);
        }
    }
#endif
    for (; i < px; ++i) {
        const float *s = src + i * (size_t)ch;
        float *d = dst + i * (size_t)ch;
        float r = s[0], g = s[1], b = s[2];
        d[0] = m0 * r + m1 * g + m2 * b;
        d[1] = m3 * r + m4 * g + m5 * b;
        d[2] = m6 * r + m7 * g + m8 * b;
        if (ch == 4) d[3] = s[3];
    }
}

#endif /* EXR_NEON */
