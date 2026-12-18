//! High-performance WASM SIMD128 & scalar fallback math kernels for WIRP.
//!
//! Includes:
//! - 4-row-tiled Q4_K_Repacked x Q8_K integer SIMD matvec (`i32x4_dot_i16x8`)
//! - Raw Q4_K, Q5_K, Q6_K x Q8_K integer SIMD matvec
//! - Q8_0, Q4_0 x Q8_0 integer SIMD matvec
//! - F16, F32 x F32 SIMD matvec
//! - Vector RMSNorm, dot product, saxpy, and SwiGLU activation

use crate::quant::{
    f16_to_f32, get_scale_min_k4, read_f16_le, read_f32_le, GgmlType, Q4KRepackedBlock,
    Q8KBlock, Q8_0ActBlock, QK4_0, QK8_0, QK_K,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

// ---------------------------------------------------------------------------
// SIMD helper primitives (wasm32 + simd128)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn hsum_i32x4(v: v128) -> i32 {
    i32x4_extract_lane::<0>(v)
        .wrapping_add(i32x4_extract_lane::<1>(v))
        .wrapping_add(i32x4_extract_lane::<2>(v))
        .wrapping_add(i32x4_extract_lane::<3>(v))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn hsum_f32x4(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        + f32x4_extract_lane::<1>(v)
        + f32x4_extract_lane::<2>(v)
        + f32x4_extract_lane::<3>(v)
}

/// Dot product of 16 unsigned bytes (`u8x16`, values 0..31) with 16 signed bytes (`i8x16`).
/// Returns 4 partial i32 sums in a `v128` (`i32x4`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn dot_u8x16_i8x16(u: v128, s: v128) -> v128 {
    let u_lo = u16x8_extend_low_u8x16(u);
    let s_lo = i16x8_extend_low_i8x16(s);
    let p_lo = i32x4_dot_i16x8(u_lo, s_lo);

    let u_hi = u16x8_extend_high_u8x16(u);
    let s_hi = i16x8_extend_high_i8x16(s);
    let p_hi = i32x4_dot_i16x8(u_hi, s_hi);

    i32x4_add(p_lo, p_hi)
}

/// Dot product of 16 signed bytes (`i8x16`) with 16 signed bytes (`i8x16`).
/// Returns 4 partial i32 sums in a `v128` (`i32x4`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn dot_i8x16_i8x16(a: v128, b: v128) -> v128 {
    let a_lo = i16x8_extend_low_i8x16(a);
    let b_lo = i16x8_extend_low_i8x16(b);
    let p_lo = i32x4_dot_i16x8(a_lo, b_lo);

    let a_hi = i16x8_extend_high_i8x16(a);
    let b_hi = i16x8_extend_high_i8x16(b);
    let p_hi = i32x4_dot_i16x8(a_hi, b_hi);

    i32x4_add(p_lo, p_hi)
}

// ---------------------------------------------------------------------------
// Q4_K Repacked x Q8_K (WIRP's flagship fast CPU kernel — 4-row tiled!)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn dot_q4_k_repacked_block_simd(
    blk: &Q4KRepackedBlock,
    xq: &Q8KBlock,
    bsum32: &[i32; 8],
    mask_0f: v128,
) -> f32 {
    let mut sum_m: i32 = 0;
    for j in 0..8 {
        sum_m += (blk.m[j] as i32) * bsum32[j];
    }

    let mut acc = i32x4_splat(0);
    let qs_ptr = blk.qs.as_ptr();
    let x_ptr = xq.qs.as_ptr();

    for c in 0..4 {
        let q0 = v128_load(qs_ptr.add(c * 32) as *const v128);
        let q1 = v128_load(qs_ptr.add(c * 32 + 16) as *const v128);

        let x_lo0 = v128_load(x_ptr.add(c * 64) as *const v128);
        let x_lo1 = v128_load(x_ptr.add(c * 64 + 16) as *const v128);
        let x_hi0 = v128_load(x_ptr.add(c * 64 + 32) as *const v128);
        let x_hi1 = v128_load(x_ptr.add(c * 64 + 48) as *const v128);

        let lo0 = v128_and(q0, mask_0f);
        let lo1 = v128_and(q1, mask_0f);
        let d_lo = i32x4_add(dot_u8x16_i8x16(lo0, x_lo0), dot_u8x16_i8x16(lo1, x_lo1));
        acc = i32x4_add(acc, i32x4_mul(d_lo, i32x4_splat(blk.sc[2 * c] as i32)));

        let hi0 = u8x16_shr(q0, 4);
        let hi1 = u8x16_shr(q1, 4);
        let d_hi = i32x4_add(dot_u8x16_i8x16(hi0, x_hi0), dot_u8x16_i8x16(hi1, x_hi1));
        acc = i32x4_add(acc, i32x4_mul(d_hi, i32x4_splat(blk.sc[2 * c + 1] as i32)));
    }

    let sum_q = hsum_i32x4(acc);
    let dx = xq.d;
    (blk.d * dx) * (sum_q as f32) - (blk.dmin * dx) * (sum_m as f32)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot_q4_k_repacked_block_scalar(
    blk: &Q4KRepackedBlock,
    xq: &Q8KBlock,
    bsum32: &[i32; 8],
) -> f32 {
    let mut sum_m: i32 = 0;
    for j in 0..8 {
        sum_m += (blk.m[j] as i32) * bsum32[j];
    }

    let mut sum_q: i32 = 0;
    for c in 0..4 {
        let q_off = c * 32;
        let x_off = c * 64;
        let mut s_lo: i32 = 0;
        let mut s_hi: i32 = 0;
        for l in 0..32 {
            let byte = blk.qs[q_off + l];
            s_lo += ((byte & 0x0F) as i32) * (xq.qs[x_off + l] as i32);
            s_hi += ((byte >> 4) as i32) * (xq.qs[x_off + 32 + l] as i32);
        }
        sum_q += s_lo * (blk.sc[2 * c] as i32) + s_hi * (blk.sc[2 * c + 1] as i32);
    }

    let dx = xq.d;
    (blk.d * dx) * (sum_q as f32) - (blk.dmin * dx) * (sum_m as f32)
}

/// 4-row-tiled matvec `y[row_start..row_end] = W_repacked * x_q8k`.
/// Sharing `x_q8k` across 4 rows simultaneously reduces activation cache traffic by 4x.
pub fn matvec_q4_k_repacked(
    blocks: &[Q4KRepackedBlock],
    x_q8k: &[Q8KBlock],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
    cols: usize,
) {
    let nb = cols / QK_K;
    let mut r = row_start;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mask_0f = u8x16_splat(0x0F);
        while r + 4 <= row_end {
            let b0 = &blocks[r * nb..(r + 1) * nb];
            let b1 = &blocks[(r + 1) * nb..(r + 2) * nb];
            let b2 = &blocks[(r + 2) * nb..(r + 3) * nb];
            let b3 = &blocks[(r + 3) * nb..(r + 4) * nb];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;

            for b in 0..nb {
                let xq = &x_q8k[b];
                let bsum32 = [
                    xq.bsums[0] as i32 + xq.bsums[1] as i32,
                    xq.bsums[2] as i32 + xq.bsums[3] as i32,
                    xq.bsums[4] as i32 + xq.bsums[5] as i32,
                    xq.bsums[6] as i32 + xq.bsums[7] as i32,
                    xq.bsums[8] as i32 + xq.bsums[9] as i32,
                    xq.bsums[10] as i32 + xq.bsums[11] as i32,
                    xq.bsums[12] as i32 + xq.bsums[13] as i32,
                    xq.bsums[14] as i32 + xq.bsums[15] as i32,
                ];
                s0 += dot_q4_k_repacked_block_simd(&b0[b], xq, &bsum32, mask_0f);
                s1 += dot_q4_k_repacked_block_simd(&b1[b], xq, &bsum32, mask_0f);
                s2 += dot_q4_k_repacked_block_simd(&b2[b], xq, &bsum32, mask_0f);
                s3 += dot_q4_k_repacked_block_simd(&b3[b], xq, &bsum32, mask_0f);
            }
            out[r - row_start] = s0;
            out[r + 1 - row_start] = s1;
            out[r + 2 - row_start] = s2;
            out[r + 3 - row_start] = s3;
            r += 4;
        }
        while r < row_end {
            let br = &blocks[r * nb..(r + 1) * nb];
            let mut s = 0.0f32;
            for b in 0..nb {
                let xq = &x_q8k[b];
                let bsum32 = [
                    xq.bsums[0] as i32 + xq.bsums[1] as i32,
                    xq.bsums[2] as i32 + xq.bsums[3] as i32,
                    xq.bsums[4] as i32 + xq.bsums[5] as i32,
                    xq.bsums[6] as i32 + xq.bsums[7] as i32,
                    xq.bsums[8] as i32 + xq.bsums[9] as i32,
                    xq.bsums[10] as i32 + xq.bsums[11] as i32,
                    xq.bsums[12] as i32 + xq.bsums[13] as i32,
                    xq.bsums[14] as i32 + xq.bsums[15] as i32,
                ];
                s += dot_q4_k_repacked_block_simd(&br[b], xq, &bsum32, mask_0f);
            }
            out[r - row_start] = s;
            r += 1;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        while r + 4 <= row_end {
            let b0 = &blocks[r * nb..(r + 1) * nb];
            let b1 = &blocks[(r + 1) * nb..(r + 2) * nb];
            let b2 = &blocks[(r + 2) * nb..(r + 3) * nb];
            let b3 = &blocks[(r + 3) * nb..(r + 4) * nb];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;

            for b in 0..nb {
                let xq = &x_q8k[b];
                let bsum32 = [
                    xq.bsums[0] as i32 + xq.bsums[1] as i32,
                    xq.bsums[2] as i32 + xq.bsums[3] as i32,
                    xq.bsums[4] as i32 + xq.bsums[5] as i32,
                    xq.bsums[6] as i32 + xq.bsums[7] as i32,
                    xq.bsums[8] as i32 + xq.bsums[9] as i32,
                    xq.bsums[10] as i32 + xq.bsums[11] as i32,
                    xq.bsums[12] as i32 + xq.bsums[13] as i32,
                    xq.bsums[14] as i32 + xq.bsums[15] as i32,
                ];
                s0 += dot_q4_k_repacked_block_scalar(&b0[b], xq, &bsum32);
                s1 += dot_q4_k_repacked_block_scalar(&b1[b], xq, &bsum32);
                s2 += dot_q4_k_repacked_block_scalar(&b2[b], xq, &bsum32);
                s3 += dot_q4_k_repacked_block_scalar(&b3[b], xq, &bsum32);
            }
            out[r - row_start] = s0;
            out[r + 1 - row_start] = s1;
            out[r + 2 - row_start] = s2;
            out[r + 3 - row_start] = s3;
            r += 4;
        }
        while r < row_end {
            let br = &blocks[r * nb..(r + 1) * nb];
            let mut s = 0.0f32;
            for b in 0..nb {
                let xq = &x_q8k[b];
                let bsum32 = [
                    xq.bsums[0] as i32 + xq.bsums[1] as i32,
                    xq.bsums[2] as i32 + xq.bsums[3] as i32,
                    xq.bsums[4] as i32 + xq.bsums[5] as i32,
                    xq.bsums[6] as i32 + xq.bsums[7] as i32,
                    xq.bsums[8] as i32 + xq.bsums[9] as i32,
                    xq.bsums[10] as i32 + xq.bsums[11] as i32,
                    xq.bsums[12] as i32 + xq.bsums[13] as i32,
                    xq.bsums[14] as i32 + xq.bsums[15] as i32,
                ];
                s += dot_q4_k_repacked_block_scalar(&br[b], xq, &bsum32);
            }
            out[r - row_start] = s;
            r += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Raw Q4_K x Q8_K (ultra-low-RAM mode, zero repacking overhead)
// ---------------------------------------------------------------------------

pub fn vec_dot_q4_k_q8_k(raw_row: &[u8], x_q8k: &[Q8KBlock], cols: usize) -> f32 {
    let nb = cols / QK_K;
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let blk = &raw_row[b * 144..(b + 1) * 144];
        let d = read_f16_le(blk, 0);
        let dmin = read_f16_le(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xq = &x_q8k[b];

        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        let mut sum_m: i32 = 0;
        for j in 0..8 {
            let (s, mn) = get_scale_min_k4(j, scales);
            sc[j] = s;
            m[j] = mn;
            sum_m += (mn as i32) * (xq.bsums[2 * j] as i32 + xq.bsums[2 * j + 1] as i32);
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sum_q: i32 = unsafe {
            let mask_0f = u8x16_splat(0x0F);
            let mut acc = i32x4_splat(0);
            let qs_ptr = qs.as_ptr();
            let x_ptr = xq.qs.as_ptr();
            for c in 0..4 {
                let q0 = v128_load(qs_ptr.add(c * 32) as *const v128);
                let q1 = v128_load(qs_ptr.add(c * 32 + 16) as *const v128);
                let x_lo0 = v128_load(x_ptr.add(c * 64) as *const v128);
                let x_lo1 = v128_load(x_ptr.add(c * 64 + 16) as *const v128);
                let x_hi0 = v128_load(x_ptr.add(c * 64 + 32) as *const v128);
                let x_hi1 = v128_load(x_ptr.add(c * 64 + 48) as *const v128);

                let d_lo = i32x4_add(
                    dot_u8x16_i8x16(v128_and(q0, mask_0f), x_lo0),
                    dot_u8x16_i8x16(v128_and(q1, mask_0f), x_lo1),
                );
                acc = i32x4_add(acc, i32x4_mul(d_lo, i32x4_splat(sc[2 * c] as i32)));

                let d_hi = i32x4_add(
                    dot_u8x16_i8x16(u8x16_shr(q0, 4), x_hi0),
                    dot_u8x16_i8x16(u8x16_shr(q1, 4), x_hi1),
                );
                acc = i32x4_add(acc, i32x4_mul(d_hi, i32x4_splat(sc[2 * c + 1] as i32)));
            }
            hsum_i32x4(acc)
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sum_q: i32 = {
            let mut acc: i32 = 0;
            for c in 0..4 {
                let q_off = c * 32;
                let x_off = c * 64;
                let mut s_lo: i32 = 0;
                let mut s_hi: i32 = 0;
                for l in 0..32 {
                    let byte = qs[q_off + l];
                    s_lo += ((byte & 0x0F) as i32) * (xq.qs[x_off + l] as i32);
                    s_hi += ((byte >> 4) as i32) * (xq.qs[x_off + 32 + l] as i32);
                }
                acc += s_lo * (sc[2 * c] as i32) + s_hi * (sc[2 * c + 1] as i32);
            }
            acc
        };

        sumf += (d * xq.d) * (sum_q as f32) - (dmin * xq.d) * (sum_m as f32);
    }

    sumf
}

// ---------------------------------------------------------------------------
// Q5_K x Q8_K
// ---------------------------------------------------------------------------

pub fn vec_dot_q5_k_q8_k(raw_row: &[u8], x_q8k: &[Q8KBlock], cols: usize) -> f32 {
    let nb = cols / QK_K;
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let blk = &raw_row[b * 176..(b + 1) * 176];
        let d = read_f16_le(blk, 0);
        let dmin = read_f16_le(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xq = &x_q8k[b];

        let mut sc = [0u8; 8];
        let mut sum_m: i32 = 0;
        for j in 0..8 {
            let (s, mn) = get_scale_min_k4(j, scales);
            sc[j] = s;
            sum_m += (mn as i32) * (xq.bsums[2 * j] as i32 + xq.bsums[2 * j + 1] as i32);
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sum_q: i32 = unsafe {
            let mask_0f = u8x16_splat(0x0F);
            let bit4 = u8x16_splat(16);
            let zero = u8x16_splat(0);
            let mut acc = i32x4_splat(0);
            let qs_ptr = qs.as_ptr();
            let qh_ptr = qh.as_ptr();
            let x_ptr = xq.qs.as_ptr();

            let qh0 = v128_load(qh_ptr as *const v128);
            let qh1 = v128_load(qh_ptr.add(16) as *const v128);

            for c in 0..4 {
                let u1 = u8x16_splat(1u8 << (2 * c));
                let u2 = u8x16_splat(1u8 << (2 * c + 1));

                let q0 = v128_load(qs_ptr.add(c * 32) as *const v128);
                let q1 = v128_load(qs_ptr.add(c * 32 + 16) as *const v128);

                let h_lo0 = v128_and(u8x16_ne(v128_and(qh0, u1), zero), bit4);
                let h_lo1 = v128_and(u8x16_ne(v128_and(qh1, u1), zero), bit4);
                let h_hi0 = v128_and(u8x16_ne(v128_and(qh0, u2), zero), bit4);
                let h_hi1 = v128_and(u8x16_ne(v128_and(qh1, u2), zero), bit4);

                let lo0 = v128_or(v128_and(q0, mask_0f), h_lo0);
                let lo1 = v128_or(v128_and(q1, mask_0f), h_lo1);
                let hi0 = v128_or(u8x16_shr(q0, 4), h_hi0);
                let hi1 = v128_or(u8x16_shr(q1, 4), h_hi1);

                let x_lo0 = v128_load(x_ptr.add(c * 64) as *const v128);
                let x_lo1 = v128_load(x_ptr.add(c * 64 + 16) as *const v128);
                let x_hi0 = v128_load(x_ptr.add(c * 64 + 32) as *const v128);
                let x_hi1 = v128_load(x_ptr.add(c * 64 + 48) as *const v128);

                let d_lo = i32x4_add(dot_u8x16_i8x16(lo0, x_lo0), dot_u8x16_i8x16(lo1, x_lo1));
                acc = i32x4_add(acc, i32x4_mul(d_lo, i32x4_splat(sc[2 * c] as i32)));

                let d_hi = i32x4_add(dot_u8x16_i8x16(hi0, x_hi0), dot_u8x16_i8x16(hi1, x_hi1));
                acc = i32x4_add(acc, i32x4_mul(d_hi, i32x4_splat(sc[2 * c + 1] as i32)));
            }
            hsum_i32x4(acc)
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sum_q: i32 = {
            let mut acc: i32 = 0;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            for c in 0..4 {
                let q_off = c * 32;
                let x_off = c * 64;
                let mut s_lo: i32 = 0;
                let mut s_hi: i32 = 0;
                for l in 0..32 {
                    let byte = qs[q_off + l];
                    let ql = (byte & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let qh_v = (byte >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                    s_lo += (ql as i32) * (xq.qs[x_off + l] as i32);
                    s_hi += (qh_v as i32) * (xq.qs[x_off + 32 + l] as i32);
                }
                acc += s_lo * (sc[2 * c] as i32) + s_hi * (sc[2 * c + 1] as i32);
                u1 <<= 2;
                u2 <<= 2;
            }
            acc
        };

        sumf += (d * xq.d) * (sum_q as f32) - (dmin * xq.d) * (sum_m as f32);
    }

    sumf
}

// ---------------------------------------------------------------------------
// Q6_K x Q8_K (critical for Q4_K_M: output head, v_proj, down_proj!)
// ---------------------------------------------------------------------------

pub fn vec_dot_q6_k_q8_k(raw_row: &[u8], x_q8k: &[Q8KBlock], cols: usize) -> f32 {
    let nb = cols / QK_K;
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let blk = &raw_row[b * 210..(b + 1) * 210];
        let ql_base = &blk[0..128];
        let qh_base = &blk[128..192];
        let sc_base = &blk[192..208];
        let d = read_f16_le(blk, 208);
        let xq = &x_q8k[b];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sum_q: i32 = unsafe {
            let mask_0f = u8x16_splat(0x0F);
            let mask_03 = u8x16_splat(0x03);
            let bias_32 = i8x16_splat(32);
            let mut acc = i32x4_splat(0);

            for half in 0..2 {
                let ql_ptr = ql_base.as_ptr().add(half * 64);
                let qh_ptr = qh_base.as_ptr().add(half * 32);
                let sc = &sc_base[half * 8..(half + 1) * 8];
                let x_ptr = xq.qs.as_ptr().add(half * 128);

                // Two 16-element sub-groups (is = 0 for l=0..16, is = 1 for l=16..32)
                for is in 0..2usize {
                    let off = is * 16;
                    let ql_a = v128_load(ql_ptr.add(off) as *const v128);
                    let ql_b = v128_load(ql_ptr.add(off + 32) as *const v128);
                    let qh_v = v128_load(qh_ptr.add(off) as *const v128);

                    let q1 = i8x16_sub(
                        v128_or(v128_and(ql_a, mask_0f), u8x16_shl(v128_and(qh_v, mask_03), 4)),
                        bias_32,
                    );
                    let q2 = i8x16_sub(
                        v128_or(
                            v128_and(ql_b, mask_0f),
                            u8x16_shl(v128_and(u8x16_shr(qh_v, 2), mask_03), 4),
                        ),
                        bias_32,
                    );
                    let q3 = i8x16_sub(
                        v128_or(
                            u8x16_shr(ql_a, 4),
                            u8x16_shl(v128_and(u8x16_shr(qh_v, 4), mask_03), 4),
                        ),
                        bias_32,
                    );
                    let q4 = i8x16_sub(
                        v128_or(
                            u8x16_shr(ql_b, 4),
                            u8x16_shl(v128_and(u8x16_shr(qh_v, 6), mask_03), 4),
                        ),
                        bias_32,
                    );

                    let x1 = v128_load(x_ptr.add(off) as *const v128);
                    let x2 = v128_load(x_ptr.add(off + 32) as *const v128);
                    let x3 = v128_load(x_ptr.add(off + 64) as *const v128);
                    let x4 = v128_load(x_ptr.add(off + 96) as *const v128);

                    acc = i32x4_add(
                        acc,
                        i32x4_mul(dot_i8x16_i8x16(q1, x1), i32x4_splat((sc[is] as i8) as i32)),
                    );
                    acc = i32x4_add(
                        acc,
                        i32x4_mul(
                            dot_i8x16_i8x16(q2, x2),
                            i32x4_splat((sc[is + 2] as i8) as i32),
                        ),
                    );
                    acc = i32x4_add(
                        acc,
                        i32x4_mul(
                            dot_i8x16_i8x16(q3, x3),
                            i32x4_splat((sc[is + 4] as i8) as i32),
                        ),
                    );
                    acc = i32x4_add(
                        acc,
                        i32x4_mul(
                            dot_i8x16_i8x16(q4, x4),
                            i32x4_splat((sc[is + 6] as i8) as i32),
                        ),
                    );
                }
            }
            hsum_i32x4(acc)
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sum_q: i32 = {
            let mut acc: i32 = 0;
            for half in 0..2 {
                let ql = &ql_base[half * 64..(half + 1) * 64];
                let qh = &qh_base[half * 32..(half + 1) * 32];
                let sc = &sc_base[half * 8..(half + 1) * 8];
                let x = &xq.qs[half * 128..(half + 1) * 128];

                for is in 0..2 {
                    let mut s1 = 0i32;
                    let mut s2 = 0i32;
                    let mut s3 = 0i32;
                    let mut s4 = 0i32;
                    let base = is * 16;
                    for k in 0..16 {
                        let l = base + k;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32) as i32;
                        let q2 =
                            (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32) as i32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32) as i32;
                        let q4 =
                            (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32) as i32;
                        s1 += q1 * (x[l] as i32);
                        s2 += q2 * (x[l + 32] as i32);
                        s3 += q3 * (x[l + 64] as i32);
                        s4 += q4 * (x[l + 96] as i32);
                    }
                    acc += s1 * ((sc[is] as i8) as i32)
                        + s2 * ((sc[is + 2] as i8) as i32)
                        + s3 * ((sc[is + 4] as i8) as i32)
                        + s4 * ((sc[is + 6] as i8) as i32);
                }
            }
            acc
        };

        sumf += (d * xq.d) * (sum_q as f32);
    }

    sumf
}

/// 4-row-tiled Q6_K x Q8_K matvec (accelerates `lm_head`, `v_proj`, and `down_proj`
/// in Q4_K_M models by reusing `x_q8k` across 4 output rows in L1 cache with zero extra RAM).
pub fn matvec_q6_k(
    raw: &[u8],
    x_q8k: &[Q8KBlock],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
    cols: usize,
) {
    let nb = cols / QK_K;
    let row_bytes = nb * 210;
    let mut r = row_start;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mask_0f = u8x16_splat(0x0F);
        let mask_03 = u8x16_splat(0x03);
        let bias_32 = i8x16_splat(32);

        #[inline(always)]
        unsafe fn dot_q6k_block_simd(
            blk: *const u8,
            xq: &Q8KBlock,
            mask_0f: v128,
            mask_03: v128,
            bias_32: v128,
        ) -> f32 {
            let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
            let mut acc = i32x4_splat(0);
            for half in 0..2 {
                let ql_ptr = blk.add(half * 64);
                let qh_ptr = blk.add(128 + half * 32);
                let sc_ptr = blk.add(192 + half * 8);
                let x_ptr = xq.qs.as_ptr().add(half * 128);

                for is in 0..2usize {
                    let off = is * 16;
                    let ql_a = v128_load(ql_ptr.add(off) as *const v128);
                    let ql_b = v128_load(ql_ptr.add(off + 32) as *const v128);
                    let qh_v = v128_load(qh_ptr.add(off) as *const v128);

                    let q1 = i8x16_sub(
                        v128_or(v128_and(ql_a, mask_0f), u8x16_shl(v128_and(qh_v, mask_03), 4)),
                        bias_32,
                    );
                    let q2 = i8x16_sub(
                        v128_or(
                            v128_and(ql_b, mask_0f),
                            u8x16_shl(v128_and(u8x16_shr(qh_v, 2), mask_03), 4),
                        ),
                        bias_32,
                    );
                    let q3 = i8x16_sub(
                        v128_or(
                            u8x16_shr(ql_a, 4),
                            u8x16_shl(v128_and(u8x16_shr(qh_v, 4), mask_03), 4),
                        ),
                        bias_32,
                    );
                    let q4 = i8x16_sub(
                        v128_or(
                            u8x16_shr(ql_b, 4),
                            u8x16_shl(v128_and(u8x16_shr(qh_v, 6), mask_03), 4),
                        ),
                        bias_32,
                    );

                    let x1 = v128_load(x_ptr.add(off) as *const v128);
                    let x2 = v128_load(x_ptr.add(off + 32) as *const v128);
                    let x3 = v128_load(x_ptr.add(off + 64) as *const v128);
                    let x4 = v128_load(x_ptr.add(off + 96) as *const v128);

                    acc = i32x4_add(
                        acc,
                        i32x4_mul(dot_i8x16_i8x16(q1, x1), i32x4_splat((*sc_ptr.add(is) as i8) as i32)),
                    );
                    acc = i32x4_add(
                        acc,
                        i32x4_mul(
                            dot_i8x16_i8x16(q2, x2),
                            i32x4_splat((*sc_ptr.add(is + 2) as i8) as i32),
                        ),
                    );
                    acc = i32x4_add(
                        acc,
                        i32x4_mul(
                            dot_i8x16_i8x16(q3, x3),
                            i32x4_splat((*sc_ptr.add(is + 4) as i8) as i32),
                        ),
                    );
                    acc = i32x4_add(
                        acc,
                        i32x4_mul(
                            dot_i8x16_i8x16(q4, x4),
                            i32x4_splat((*sc_ptr.add(is + 6) as i8) as i32),
                        ),
                    );
                }
            }
            (d * xq.d) * (hsum_i32x4(acc) as f32)
        }

        let base_ptr = raw.as_ptr();
        while r + 4 <= row_end {
            let p0 = base_ptr.add(r * row_bytes);
            let p1 = base_ptr.add((r + 1) * row_bytes);
            let p2 = base_ptr.add((r + 2) * row_bytes);
            let p3 = base_ptr.add((r + 3) * row_bytes);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for b in 0..nb {
                let xq = &x_q8k[b];
                let boff = b * 210;
                s0 += dot_q6k_block_simd(p0.add(boff), xq, mask_0f, mask_03, bias_32);
                s1 += dot_q6k_block_simd(p1.add(boff), xq, mask_0f, mask_03, bias_32);
                s2 += dot_q6k_block_simd(p2.add(boff), xq, mask_0f, mask_03, bias_32);
                s3 += dot_q6k_block_simd(p3.add(boff), xq, mask_0f, mask_03, bias_32);
            }
            out[r - row_start] = s0;
            out[r + 1 - row_start] = s1;
            out[r + 2 - row_start] = s2;
            out[r + 3 - row_start] = s3;
            r += 4;
        }
        while r < row_end {
            let p = base_ptr.add(r * row_bytes);
            let mut s = 0.0f32;
            for b in 0..nb {
                s += dot_q6k_block_simd(p.add(b * 210), &x_q8k[b], mask_0f, mask_03, bias_32);
            }
            out[r - row_start] = s;
            r += 1;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        while r < row_end {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            out[r - row_start] = vec_dot_q6_k_q8_k(row, x_q8k, cols);
            r += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Q8_0 x Q8_0 and Q4_0 x Q8_0
// ---------------------------------------------------------------------------

pub fn vec_dot_q8_0_q8_0(raw_row: &[u8], x_q8: &[Q8_0ActBlock], cols: usize) -> f32 {
    let nb = cols / QK8_0;
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let blk = &raw_row[b * 34..(b + 1) * 34];
        let d = read_f16_le(blk, 0);
        let xq = &x_q8[b];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sumi: i32 = unsafe {
            let w_ptr = blk.as_ptr().add(2);
            let x_ptr = xq.qs.as_ptr();
            let p0 = dot_i8x16_i8x16(
                v128_load(w_ptr as *const v128),
                v128_load(x_ptr as *const v128),
            );
            let p1 = dot_i8x16_i8x16(
                v128_load(w_ptr.add(16) as *const v128),
                v128_load(x_ptr.add(16) as *const v128),
            );
            hsum_i32x4(i32x4_add(p0, p1))
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sumi: i32 = {
            let mut s = 0i32;
            for j in 0..32 {
                s += (blk[2 + j] as i8 as i32) * (xq.qs[j] as i32);
            }
            s
        };

        sumf += (d * xq.d) * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_q4_0_q8_0(raw_row: &[u8], x_q8: &[Q8_0ActBlock], cols: usize) -> f32 {
    let nb = cols / QK4_0;
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let blk = &raw_row[b * 18..(b + 1) * 18];
        let d = read_f16_le(blk, 0);
        let xq = &x_q8[b];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sumi: i32 = unsafe {
            let mask_0f = u8x16_splat(0x0F);
            let q = v128_load(blk.as_ptr().add(2) as *const v128);
            let x_ptr = xq.qs.as_ptr();
            let p0 = dot_u8x16_i8x16(v128_and(q, mask_0f), v128_load(x_ptr as *const v128));
            let p1 = dot_u8x16_i8x16(
                u8x16_shr(q, 4),
                v128_load(x_ptr.add(16) as *const v128),
            );
            hsum_i32x4(i32x4_add(p0, p1)) - 8 * xq.sum
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sumi: i32 = {
            let qs = &blk[2..18];
            let mut s = 0i32;
            for j in 0..16 {
                let byte = qs[j];
                s += ((byte & 0x0F) as i32) * (xq.qs[j] as i32);
                s += ((byte >> 4) as i32) * (xq.qs[j + 16] as i32);
            }
            s - 8 * xq.sum
        };

        sumf += (d * xq.d) * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_q4_1_q8_0(raw_row: &[u8], x_q8: &[Q8_0ActBlock], cols: usize) -> f32 {
    let nb = cols / 32;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &raw_row[b * 20..(b + 1) * 20];
        let d = read_f16_le(blk, 0);
        let m = read_f16_le(blk, 2);
        let xq = &x_q8[b];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sumi: i32 = unsafe {
            let mask_0f = u8x16_splat(0x0F);
            let q = v128_load(blk.as_ptr().add(4) as *const v128);
            let x_ptr = xq.qs.as_ptr();
            let p0 = dot_u8x16_i8x16(v128_and(q, mask_0f), v128_load(x_ptr as *const v128));
            let p1 = dot_u8x16_i8x16(u8x16_shr(q, 4), v128_load(x_ptr.add(16) as *const v128));
            hsum_i32x4(i32x4_add(p0, p1))
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sumi: i32 = {
            let qs = &blk[4..20];
            let mut s = 0i32;
            for j in 0..16 {
                let byte = qs[j];
                s += ((byte & 0x0F) as i32) * (xq.qs[j] as i32);
                s += ((byte >> 4) as i32) * (xq.qs[j + 16] as i32);
            }
            s
        };

        sumf += (d * xq.d) * (sumi as f32) + (m * xq.d) * (xq.sum as f32);
    }
    sumf
}

pub fn vec_dot_q5_0_q8_0(raw_row: &[u8], x_q8: &[Q8_0ActBlock], cols: usize) -> f32 {
    let nb = cols / 32;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &raw_row[b * 22..(b + 1) * 22];
        let d = read_f16_le(blk, 0);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let xq = &x_q8[b];

        let mut s = 0i32;
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = ((byte & 0x0F) as u32 | xh0) as i32;
            let q1 = ((byte >> 4) as u32 | xh1) as i32;
            s += q0 * (xq.qs[j] as i32) + q1 * (xq.qs[j + 16] as i32);
        }
        sumf += (d * xq.d) * ((s - 16 * xq.sum) as f32);
    }
    sumf
}

// ---------------------------------------------------------------------------
// F16 / F32 x F32
// ---------------------------------------------------------------------------

pub fn vec_dot_f16_f32(raw_row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let mut sum = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let w0 = f16_to_f32(u16::from_le_bytes([raw_row[i * 2], raw_row[i * 2 + 1]]));
        let w1 = f16_to_f32(u16::from_le_bytes([
            raw_row[i * 2 + 2],
            raw_row[i * 2 + 3],
        ]));
        let w2 = f16_to_f32(u16::from_le_bytes([
            raw_row[i * 2 + 4],
            raw_row[i * 2 + 5],
        ]));
        let w3 = f16_to_f32(u16::from_le_bytes([
            raw_row[i * 2 + 6],
            raw_row[i * 2 + 7],
        ]));
        sum += w0 * x[i] + w1 * x[i + 1] + w2 * x[i + 2] + w3 * x[i + 3];
        i += 4;
    }
    while i < n {
        sum += read_f16_le(raw_row, i * 2) * x[i];
        i += 1;
    }
    sum
}

pub fn vec_dot_f32_f32(raw_row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mut acc = f32x4_splat(0.0);
        let w_ptr = raw_row.as_ptr();
        let x_ptr = x.as_ptr();
        let mut i = 0;
        while i + 4 <= n {
            let wv = v128_load(w_ptr.add(i * 4) as *const v128);
            let xv = v128_load(x_ptr.add(i) as *const v128);
            acc = f32x4_add(acc, f32x4_mul(wv, xv));
            i += 4;
        }
        let mut sum = hsum_f32x4(acc);
        while i < n {
            sum += read_f32_le(raw_row, i * 4) * x[i];
            i += 1;
        }
        sum
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0.0f32;
        for i in 0..n {
            sum += read_f32_le(raw_row, i * 4) * x[i];
        }
        sum
    }
}

/// Dispatch matvec over a row range `[row_start..row_end)` for any raw GGUF quant type.
pub fn matvec_raw(
    qtype: GgmlType,
    raw: &[u8],
    x_f32: &[f32],
    x_q8k: &[Q8KBlock],
    x_q8_0: &[Q8_0ActBlock],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
    cols: usize,
) {
    let row_bytes = qtype.row_bytes(cols);
    match qtype {
        GgmlType::Q4K => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_q4_k_q8_k(row, x_q8k, cols);
            }
        }
        GgmlType::Q5K => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_q5_k_q8_k(row, x_q8k, cols);
            }
        }
        GgmlType::Q6K => {
            matvec_q6_k(raw, x_q8k, out, row_start, row_end, cols);
        }
        GgmlType::Q8_0 => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_q8_0_q8_0(row, x_q8_0, cols);
            }
        }
        GgmlType::Q4_0 => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_q4_0_q8_0(row, x_q8_0, cols);
            }
        }
        GgmlType::Q4_1 => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_q4_1_q8_0(row, x_q8_0, cols);
            }
        }
        GgmlType::Q5_0 => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_q5_0_q8_0(row, x_q8_0, cols);
            }
        }
        GgmlType::F16 => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_f16_f32(row, x_f32);
            }
        }
        GgmlType::F32 => {
            for r in row_start..row_end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                out[r - row_start] = vec_dot_f32_f32(row, x_f32);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Vector ops: RMSNorm, dot_f32, saxpy_f32, SwiGLU
// ---------------------------------------------------------------------------

pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let ss: f32 = unsafe {
        let mut acc = f32x4_splat(0.0);
        let ptr = x.as_ptr();
        let mut i = 0;
        while i + 4 <= n {
            let v = v128_load(ptr.add(i) as *const v128);
            acc = f32x4_add(acc, f32x4_mul(v, v));
            i += 4;
        }
        let mut s = hsum_f32x4(acc);
        while i < n {
            s += x[i] * x[i];
            i += 1;
        }
        s
    };

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let ss: f32 = {
        let mut s = 0.0f32;
        for &v in x {
            s += v * v;
        }
        s
    };

    let inv_rms = 1.0f32 / (ss / (n as f32) + eps).sqrt();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let scale = f32x4_splat(inv_rms);
        let x_ptr = x.as_ptr();
        let w_ptr = weight.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 4 <= n {
            let xv = v128_load(x_ptr.add(i) as *const v128);
            let wv = v128_load(w_ptr.add(i) as *const v128);
            let res = f32x4_mul(f32x4_mul(xv, scale), wv);
            v128_store(o_ptr.add(i) as *mut v128, res);
            i += 4;
        }
        while i < n {
            out[i] = x[i] * inv_rms * weight[i];
            i += 1;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            out[i] = x[i] * inv_rms * weight[i];
        }
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mut acc = f32x4_splat(0.0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0;
        while i + 4 <= n {
            acc = f32x4_add(
                acc,
                f32x4_mul(
                    v128_load(ap.add(i) as *const v128),
                    v128_load(bp.add(i) as *const v128),
                ),
            );
            i += 4;
        }
        let mut s = hsum_f32x4(acc);
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * b[i];
        }
        s
    }
}

/// `dst[i] += weight * src[i]`
#[inline]
pub fn saxpy_f32(dst: &mut [f32], src: &[f32], weight: f32) {
    let n = dst.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let wv = f32x4_splat(weight);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0;
        while i + 4 <= n {
            let dv = v128_load(dp.add(i) as *const v128);
            let sv = v128_load(sp.add(i) as *const v128);
            v128_store(dp.add(i) as *mut v128, f32x4_add(dv, f32x4_mul(sv, wv)));
            i += 4;
        }
        while i < n {
            dst[i] += weight * src[i];
            i += 1;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            dst[i] += weight * src[i];
        }
    }
}

/// Fused SwiGLU: `gate[i] = silu(gate[i]) * up[i]`
#[inline]
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        let silu = g / (1.0f32 + (-g).exp());
        gate[i] = silu * up[i];
    }
}
