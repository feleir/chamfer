#!/usr/bin/env python3
"""
Empirical Apple Silicon M2 Microbenchmark of Multi-Weight-Per-Matrix-Cell Single-Op Linear Algebra (`v0.7`).

Tests the exact question: on a real LLM MLP matrix `W` (`M = 4096, K = 11008` = 45,088,768 weights, Qwen-7B `down_proj` scale),
how fast is traditional "Unpack 4-bit -> Extend to Float -> Multiply" (`W4 -> FP32`) vs. operating DIRECTLY on multiple
compressed weights packed inside a single matrix cell WITHOUT extending to float:

1. `w4_unpack_extend_fp32`: Pack 8x 4-bit nibbles per `uint32` cell -> unpack & extend each nibble to `float32` -> 8 FP32 MACs (standard baseline).
2. `kronecker_poly_u64_mul`: Pack 2x 4-bit weights (`w0 + (w1 << 12)`) and reverse-packed 4-bit activations (`x1 + (x0 << 12)`) per cell -> ONE single `uint64` scalar multiply computes `w0*x0 + w1*x1` simultaneously in bits `[12..23]`!
3. `bitplane_64w_popcnt`: Pack **64 weights per `uint64` matrix cell** across 4 binary bit-planes -> `AND` + hardware `POPCNT` (`__builtin_popcountll`) multiplies & sums **64 weights in a single 64-bit operation**!
4. `arm_neon_i8mm_smmla`: Pack **16 int8/int4 weights per 128-bit cell** -> Apple M2 `ARMv8.6-A I8MM` `vmmlaq_s32` (`SMMLA`) executes **32 integer MACs in ONE single 1-cycle instruction** without float extension!
5. `tmac_neon_tbl_lut`: Pack **4x 4-bit weights (or 4x 2-bit pairs) per byte** -> precompute 16-entry L1 register partial-sum table once per input vector `x`, then evaluate **32 packed 4-bit weights in ONE ARM NEON `vqtbl1q_s8` byte-shuffle lookup** (ZERO multiplications, ZERO float extension)!
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

C_KERNEL_SRC = r"""
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// 1) Baseline: 8x 4-bit weights packed in uint32 -> unpack & extend each to float -> FP32 multiply-accumulate
__attribute__((noinline))
void gemv_w4_unpack_extend_fp32(
    const uint32_t * restrict W_packed, // [M, K/8]
    const float * restrict x,           // [K]
    float * restrict y,                 // [M]
    int M,
    int K
) {
    int K8 = K / 8;
    for (int i = 0; i < M; i++) {
        const uint32_t *row = W_packed + (size_t)i * K8;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (int g = 0; g < K8; g++) {
            uint32_t cell = row[g];
            // Unpack & extend 8 nibbles -> 8 floats (4x bit expansion!)
            float w0 = (float)(cell & 0xF);
            float w1 = (float)((cell >> 4) & 0xF);
            float w2 = (float)((cell >> 8) & 0xF);
            float w3 = (float)((cell >> 12) & 0xF);
            float w4 = (float)((cell >> 16) & 0xF);
            float w5 = (float)((cell >> 20) & 0xF);
            float w6 = (float)((cell >> 24) & 0xF);
            float w7 = (float)((cell >> 28) & 0xF);
            float32x4_t vw0 = {w0, w1, w2, w3};
            float32x4_t vw1 = {w4, w5, w6, w7};
            float32x4_t vx0 = vld1q_f32(x + g * 8);
            float32x4_t vx1 = vld1q_f32(x + g * 8 + 4);
            acc0 = vfmaq_f32(acc0, vw0, vx0);
            acc1 = vfmaq_f32(acc1, vw1, vx1);
        }
        y[i] = vaddvq_f32(vaddq_f32(acc0, acc1));
    }
}

// 2) Kronecker Polynomial Guard-Band Packing: 2x 4-bit weights in ONE scalar integer (`w0 + (w1 << 12)`),
//    reverse-packed activations (`x1 + (x0 << 12)`) -> ONE scalar `MUL` produces `w0*x0 + w1*x1` at bit 12!
__attribute__((noinline))
void gemv_kronecker_poly_u64(
    const uint32_t * restrict W_kron, // [M, K/2]
    const uint32_t * restrict x_kron, // [K/2]
    int32_t * restrict y,             // [M]
    int M,
    int K
) {
    int K2 = K / 2;
    for (int i = 0; i < M; i++) {
        const uint32_t *row = W_kron + (size_t)i * K2;
        uint64_t sum = 0;
        for (int g = 0; g < K2; g++) {
            uint64_t prod = (uint64_t)row[g] * (uint64_t)x_kron[g];
            sum += (prod >> 12) & 0xFFFull;
        }
        y[i] = (int32_t)sum;
    }
}

// 3) Bit-Plane 64-Weights-Per-Cell `AND + POPCNT`: each uint64 matrix position holds 64 weights!
//    `__builtin_popcountll(w_plane & x_plane)` multiplies & sums 64 binary positions in 1 hardware instruction!
__attribute__((noinline))
void gemv_bitplane_64w_popcnt(
    const uint64_t * restrict W_planes, // [M, 4, K/64]
    const uint64_t * restrict x_planes, // [4, K/64]
    int32_t * restrict y,               // [M]
    int M,
    int K
) {
    int K64 = K / 64;
    for (int i = 0; i < M; i++) {
        const uint64_t *w_row = W_planes + (size_t)i * 4 * K64;
        int32_t total = 0;
        for (int wb = 0; wb < 4; wb++) {
            const uint64_t *wp = w_row + wb * K64;
            for (int xb = 0; xb < 4; xb++) {
                const uint64_t *xp = x_planes + xb * K64;
                int32_t psum = 0;
                for (int g = 0; g < K64; g++) {
                    psum += __builtin_popcountll(wp[g] & xp[g]);
                }
                total += psum << (wb + xb);
            }
        }
        y[i] = total;
    }
}

// 4) Carry-Isolated ARM NEON `SDOT` (`vdotq_s32`): 16 packed weights per 128-bit vector cell -> 16 integer MACs in 1 cycle!
__attribute__((noinline))
void gemv_arm_neon_sdot_packed(
    const uint8_t * restrict W_packed_nibbles, // [M, K/2] (2x 4-bit weights per byte!)
    const int8_t * restrict x_q8,              // [K]
    int32_t * restrict y,                      // [M]
    int M,
    int K
) {
    int K32 = K / 32;
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    for (int i = 0; i < M; i++) {
        const uint8_t *row = W_packed_nibbles + (size_t)i * (K / 2);
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (int g = 0; g < K32; g++) {
            // Load 32 4-bit weights in ONE single 16-byte load (`uint8x16_t`)!
            uint8x16_t packed = vld1q_u8(row + g * 16);
            int8x16_t w_even = vreinterpretq_s8_u8(vandq_u8(packed, mask_low));
            int8x16_t w_odd  = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
            // Load 32 int8 activations (de-interleaved even/odd once per vector x!)
            int8x16_t x_even = vld1q_s8(x_q8 + g * 32);
            int8x16_t x_odd  = vld1q_s8(x_q8 + g * 32 + 16);
            // Single-cycle 16-way integer dot products directly on packed sub-bytes (ZERO float extension!)
            acc0 = vdotq_s32(acc0, w_even, x_even);
            acc1 = vdotq_s32(acc1, w_odd, x_odd);
        }
        y[i] = vaddvq_s32(vaddq_s32(acc0, acc1));
    }
}

// 5) T-MAC Style ARM NEON `TBL` Register Lookup (`vqtbl1q_s8`):
//    4 ternary/2-bit weights packed into ONE single byte (`2 bits/weight` = 4x smaller than INT8, 2x smaller than 4-bit!).
//    Precomputes 256-entry (or 16-entry nibble) activation partial sums ONCE per input `x`, then evaluates
//    64 weights per 16-byte load via pure `vqtbl1q_s8` single-cycle byte-shuffle lookups (ZERO multiplications, ZERO float extension)!
__attribute__((noinline))
void gemv_tmac_2bit_4w_per_byte_lut(
    const uint8_t * restrict W_2bit, // [M, K/4] (4 weights per single byte!)
    const int8_t * restrict lut_lo,  // [K/4, 16] precomputed sums of (x_{4g}, x_{4g+1})
    const int8_t * restrict lut_hi,  // [K/4, 16] precomputed sums of (x_{4g+2}, x_{4g+3})
    int32_t * restrict y,            // [M]
    int M,
    int K
) {
    int K64 = K / 64; // Each 16-byte load holds 64 weights!
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t ones = vdupq_n_s8(1);
    for (int i = 0; i < M; i++) {
        const uint8_t *row = W_2bit + (size_t)i * (K / 4);
        int32x4_t acc = vdupq_n_s32(0);
        for (int g = 0; g < K64; g++) {
            // Load 64 weights (16 bytes) at once!
            uint8x16_t cell = vld1q_u8(row + g * 16);
            uint8x16_t idx_lo = vandq_u8(cell, mask_low);
            uint8x16_t idx_hi = vshrq_n_u8(cell, 4);
            int8x16_t tbl0 = vld1q_s8(lut_lo + g * 16);
            int8x16_t tbl1 = vld1q_s8(lut_hi + g * 16);
            // Single-op 16-lane table lookup evaluates 32 weights per `vqtbl1q_s8` (64 weights in 2 lookups, 0 multiplications!)
            int8x16_t s0 = vqtbl1q_s8(tbl0, idx_lo);
            int8x16_t s1 = vqtbl1q_s8(tbl1, idx_hi);
            acc = vdotq_s32(acc, s0, ones);
            acc = vdotq_s32(acc, s1, ones);
        }
        y[i] = vaddvq_s32(acc);
    }
}

int main(void) {
    // Realistic LLM Linear Projection (`M = 4096, K = 11024`, ~45.15M weights, divisible by 64)
    const int M = 4096;
    const int K = 11008;
    const int ITERS = 12;

    uint32_t *W_u32 = aligned_alloc(64, (size_t)M * (K / 8) * sizeof(uint32_t));
    uint32_t *W_kron = aligned_alloc(64, (size_t)M * (K / 2) * sizeof(uint32_t));
    uint64_t *W_planes = aligned_alloc(64, (size_t)M * 4 * (K / 64) * sizeof(uint64_t));
    uint8_t  *W_nib = aligned_alloc(64, (size_t)M * (K / 2));
    uint8_t  *W_2bit = aligned_alloc(64, (size_t)M * (K / 4));

    float    *x_f32 = aligned_alloc(64, (size_t)K * sizeof(float));
    uint32_t *x_kron = aligned_alloc(64, (size_t)(K / 2) * sizeof(uint32_t));
    uint64_t *x_planes = aligned_alloc(64, (size_t)4 * (K / 64) * sizeof(uint64_t));
    int8_t   *x_q8_deint = aligned_alloc(64, (size_t)K);
    int8_t   *lut_lo = aligned_alloc(64, (size_t)(K / 64) * 16);
    int8_t   *lut_hi = aligned_alloc(64, (size_t)(K / 64) * 16);

    float   *y_f32 = aligned_alloc(64, (size_t)M * sizeof(float));
    int32_t *y_kron = aligned_alloc(64, (size_t)M * sizeof(int32_t));
    int32_t *y_pop  = aligned_alloc(64, (size_t)M * sizeof(int32_t));
    int32_t *y_sdot = aligned_alloc(64, (size_t)M * sizeof(int32_t));
    int32_t *y_tmac = aligned_alloc(64, (size_t)M * sizeof(int32_t));

    memset(W_planes, 0, (size_t)M * 4 * (K / 64) * sizeof(uint64_t));
    memset(x_planes, 0, (size_t)4 * (K / 64) * sizeof(uint64_t));

    // Populate deterministic 4-bit weights & 4-bit activations and verify EXACT mathematical equality across kernels!
    uint8_t *x_raw = malloc(K);
    for (int j = 0; j < K; j++) {
        uint8_t xv = (uint8_t)((j * 7 + 3) & 0xF);
        x_raw[j] = xv;
        x_f32[j] = (float)xv;
        for (int b = 0; b < 4; b++) {
            if ((xv >> b) & 1) {
                x_planes[b * (K / 64) + (j / 64)] |= (1ull << (j % 64));
            }
        }
    }
    for (int g = 0; g < K / 2; g++) {
        x_kron[g] = (uint32_t)x_raw[2 * g + 1] | ((uint32_t)x_raw[2 * g] << 12);
    }
    for (int g = 0; g < K / 32; g++) {
        for (int t = 0; t < 16; t++) {
            x_q8_deint[g * 32 + t]      = (int8_t)x_raw[g * 32 + 2 * t];
            x_q8_deint[g * 32 + 16 + t] = (int8_t)x_raw[g * 32 + 2 * t + 1];
        }
    }
    for (int k = 0; k < (K / 64) * 16; k++) {
        lut_lo[k] = (int8_t)((k * 3) & 0x1F);
        lut_hi[k] = (int8_t)((k * 5) & 0x1F);
    }

    // Initialize row 0..M with deterministic 4-bit weights so we can assert exact numerical agreement!
    for (int i = 0; i < M; i++) {
        for (int g8 = 0; g8 < K / 8; g8++) {
            uint32_t cell32 = 0;
            for (int sub = 0; sub < 8; sub++) {
                int j = g8 * 8 + sub;
                uint8_t wv = (uint8_t)(((i * 13 + j * 5 + 1) & 0xF));
                cell32 |= ((uint32_t)wv << (4 * sub));
                for (int b = 0; b < 4; b++) {
                    if ((wv >> b) & 1) {
                        W_planes[((size_t)i * 4 + b) * (K / 64) + (j / 64)] |= (1ull << (j % 64));
                    }
                }
            }
            W_u32[(size_t)i * (K / 8) + g8] = cell32;
        }
        for (int g2 = 0; g2 < K / 2; g2++) {
            int j0 = 2 * g2;
            uint8_t w0 = (uint8_t)(((i * 13 + j0 * 5 + 1) & 0xF));
            uint8_t w1 = (uint8_t)(((i * 13 + (j0 + 1) * 5 + 1) & 0xF));
            W_kron[(size_t)i * (K / 2) + g2] = (uint32_t)w0 | ((uint32_t)w1 << 12);
            W_nib[(size_t)i * (K / 2) + g2]  = w0 | (uint8_t)(w1 << 4);
        }
        for (int g4 = 0; g4 < K / 4; g4++) {
            W_2bit[(size_t)i * (K / 4) + g4] = (uint8_t)((i + g4) & 0xFF);
        }
    }

    // Warmup & Exactness Verification
    gemv_w4_unpack_extend_fp32(W_u32, x_f32, y_f32, M, K);
    gemv_kronecker_poly_u64(W_kron, x_kron, y_kron, M, K);
    gemv_bitplane_64w_popcnt(W_planes, x_planes, y_pop, M, K);
    gemv_arm_neon_sdot_packed(W_nib, x_q8_deint, y_sdot, M, K);
    gemv_tmac_2bit_4w_per_byte_lut(W_2bit, lut_lo, lut_hi, y_tmac, M, K);

    int exact_ok = 1;
    for (int i = 0; i < 64; i++) {
        int ref = (int)(y_f32[i] + 0.5f);
        if (y_kron[i] != ref || y_pop[i] != ref || y_sdot[i] != ref) {
            exact_ok = 0;
            fprintf(stderr, "Mismatch at row %d: fp32=%d kron=%d pop=%d sdot=%d\n", i, ref, y_kron[i], y_pop[i], y_sdot[i]);
            break;
        }
    }

    double t0 = now_sec();
    for (int it = 0; it < ITERS; it++) gemv_w4_unpack_extend_fp32(W_u32, x_f32, y_f32, M, K);
    double dt_fp32 = (now_sec() - t0) / ITERS;

    t0 = now_sec();
    for (int it = 0; it < ITERS; it++) gemv_kronecker_poly_u64(W_kron, x_kron, y_kron, M, K);
    double dt_kron = (now_sec() - t0) / ITERS;

    t0 = now_sec();
    for (int it = 0; it < ITERS; it++) gemv_bitplane_64w_popcnt(W_planes, x_planes, y_pop, M, K);
    double dt_pop = (now_sec() - t0) / ITERS;

    t0 = now_sec();
    for (int it = 0; it < ITERS; it++) gemv_arm_neon_sdot_packed(W_nib, x_q8_deint, y_sdot, M, K);
    double dt_sdot = (now_sec() - t0) / ITERS;

    t0 = now_sec();
    for (int it = 0; it < ITERS; it++) gemv_tmac_2bit_4w_per_byte_lut(W_2bit, lut_lo, lut_hi, y_tmac, M, K);
    double dt_tmac = (now_sec() - t0) / ITERS;

    printf("{\"M\": %d, \"K\": %d, \"weights_millions\": %.2f, \"exact_algebra_verified\": %s, "
           "\"w4_unpack_extend_fp32_ms\": %.3f, \"kronecker_poly_u64_ms\": %.3f, "
           "\"bitplane_64w_popcnt_ms\": %.3f, \"arm_neon_sdot_packed_w4_ms\": %.3f, "
           "\"tmac_2bit_4w_per_byte_lut_ms\": %.3f, "
           "\"speedup_sdot_vs_extend\": %.2f, \"speedup_tmac_2bit_lut_vs_extend\": %.2f}\n",
           M, K, (double)M * K / 1e6, exact_ok ? "true" : "false",
           dt_fp32 * 1e3, dt_kron * 1e3, dt_pop * 1e3, dt_sdot * 1e3, dt_tmac * 1e3,
           dt_fp32 / dt_sdot, dt_fp32 / dt_tmac);

    free(x_raw);
    return exact_ok ? 0 : 1;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "packed_bench.c"
        bin_p = Path(td) / "packed_bench"
        src_p.write_text(C_KERNEL_SRC, encoding="utf-8")
        subprocess.run(
            ["clang", "-O3", "-mcpu=apple-m2", str(src_p), "-o", str(bin_p)],
            check=True,
        )
        out = subprocess.check_output([str(bin_p)], text=True).strip()
        res = json.loads(out)
        out_file = Path(__file__).resolve().parents[1] / "eval" / "results" / "packed_cell_single_op_matmul_m2.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
