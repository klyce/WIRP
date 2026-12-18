//! Exact GGML / GGUF quantization block formats, dequantization, dynamic
//! activation quantization (Q8_K & Q8_0), and WIRP load-time Q4_K weight repacking.
//!
//! All bit layouts strictly match llama.cpp / GGML v3 so real Hugging Face
//! Q4_K_M GGUF weights decode with bit-exact accuracy.

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;

/// GGML tensor quantization types encountered in real GGUF Q4_K_M models.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
}

impl GgmlType {
    #[inline]
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }

    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    #[inline]
    pub const fn row_bytes(self, cols: usize) -> usize {
        (cols / self.block_size()) * self.type_size()
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion (no LUT L1 cache pollution).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf / NaN
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16)
        } else {
            sign | 0x7C00
        };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // Overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // Underflow to 0
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (m >> 13) + ((m >> 12) & 1);
        return sign | (round as u16);
    }

    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        // Mantissa overflowed into exponent
        let e = (new_exp + 1) as u16;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | (e << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline(always)]
pub fn read_f16_le(bytes: &[u8], offset: usize) -> f32 {
    let h = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
    f16_to_f32(h)
}

#[inline(always)]
pub fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Unpack 6-bit scale & min for sub-block `j` (0..8) from Q4_K / Q5_K `scales[12]`.
#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// WIRP load-time repacked Q4_K super-block (152 bytes, 16-byte aligned).
/// Pre-decodes f16 `d`/`dmin` to f32 and unpacks all 8 6-bit scales & mins
/// once at model load time so the hot matvec inner loop does ZERO bit-unpacking
/// and enjoys 16-byte aligned `v128_load` on `qs`.
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct Q4KRepackedBlock {
    pub qs: [u8; 128], // 16-byte aligned!
    pub sc: [u8; 8],
    pub m: [u8; 8],
    pub d: f32,
    pub dmin: f32,
    pub _pad: [u32; 2], // keeps struct size = 160 bytes (multiple of 16 for SIMD alignment)
}

impl Q4KRepackedBlock {
    #[inline]
    pub fn from_raw_q4_k(raw: &[u8]) -> Self {
        debug_assert!(raw.len() >= 144);
        let d = read_f16_le(raw, 0);
        let dmin = read_f16_le(raw, 2);
        let scales = &raw[4..16];
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            let (s, mn) = get_scale_min_k4(j, scales);
            sc[j] = s;
            m[j] = mn;
        }
        let mut qs = [0u8; 128];
        qs.copy_from_slice(&raw[16..144]);
        Self {
            qs,
            sc,
            m,
            d,
            dmin,
            _pad: [0, 0],
        }
    }
}

/// Repack an entire Q4_K weight matrix (`rows x cols`) into aligned `Q4KRepackedBlock`s.
pub fn repack_q4_k_matrix(raw: &[u8], rows: usize, cols: usize) -> Vec<Q4KRepackedBlock> {
    let blocks_per_row = cols / QK_K;
    let total_blocks = rows * blocks_per_row;
    let mut out = Vec::with_capacity(total_blocks);
    for b in 0..total_blocks {
        let off = b * 144;
        out.push(Q4KRepackedBlock::from_raw_q4_k(&raw[off..off + 144]));
    }
    out
}

/// Dynamic Q8_K quantized activation super-block (256 elements).
/// Used for integer `i32x4_dot_i16x8` matvec against Q4_K, Q5_K, and Q6_K weights.
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct Q8KBlock {
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
    pub d: f32,
    pub _pad: [u32; 3],
}

impl Default for Q8KBlock {
    fn default() -> Self {
        Self {
            qs: [0; 256],
            bsums: [0; 16],
            d: 0.0,
            _pad: [0; 3],
        }
    }
}

/// Dynamic Q8_0 quantized activation block (32 elements, f32 scale).
/// Used for integer `i32x4_dot_i16x8` matvec against Q8_0 and Q4_0 weights.
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct Q8_0ActBlock {
    pub qs: [i8; 32],
    pub d: f32,
    pub sum: i32, // sum of qs[0..32] for fast Q4_0 offset (-8 * sum)
    pub _pad: [u32; 2],
}

impl Default for Q8_0ActBlock {
    fn default() -> Self {
        Self {
            qs: [0; 32],
            d: 0.0,
            sum: 0,
            _pad: [0; 2],
        }
    }
}

/// Quantize a row of f32 activations (length multiple of 256) into `Q8KBlock`s.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [Q8KBlock]) {
    let nb = x.len() / QK_K;
    debug_assert_eq!(out.len(), nb);

    for b in 0..nb {
        let src = &x[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let blk = &mut out[b];
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let iscale = 127.0f32 / amax;
        blk.d = amax / 127.0f32;
        for g in 0..16 {
            let mut bsum: i32 = 0;
            let base = g * 16;
            for j in 0..16 {
                let q = (src[base + j] * iscale).round().clamp(-127.0, 127.0) as i8;
                blk.qs[base + j] = q;
                bsum += q as i32;
            }
            blk.bsums[g] = bsum as i16;
        }
    }
}

/// Quantize a row of f32 activations (length multiple of 32) into `Q8_0ActBlock`s.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [Q8_0ActBlock]) {
    let nb = x.len() / QK8_0;
    debug_assert_eq!(out.len(), nb);

    for b in 0..nb {
        let src = &x[b * QK8_0..(b + 1) * QK8_0];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let blk = &mut out[b];
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.sum = 0;
            continue;
        }
        let iscale = 127.0f32 / amax;
        blk.d = amax / 127.0f32;
        let mut s: i32 = 0;
        for j in 0..32 {
            let q = (src[j] * iscale).round().clamp(-127.0, 127.0) as i8;
            blk.qs[j] = q;
            s += q as i32;
        }
        blk.sum = s;
    }
}

/// Dequantize a single row of any supported GGUF type into `out` (f32).
/// Used for token embeddings and reference verification.
pub fn dequantize_row(qtype: GgmlType, raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    match qtype {
        GgmlType::F32 => {
            for i in 0..n {
                out[i] = read_f32_le(raw, i * 4);
            }
        }
        GgmlType::F16 => {
            for i in 0..n {
                out[i] = read_f16_le(raw, i * 2);
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / QK4_0;
            for b in 0..nb {
                let off = b * 18;
                let d = read_f16_le(raw, off);
                let qs = &raw[off + 2..off + 18];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let x0 = ((byte & 0x0F) as i32) - 8;
                    let x1 = ((byte >> 4) as i32) - 8;
                    dst[j] = (x0 as f32) * d;
                    dst[j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 20;
                let d = read_f16_le(raw, off);
                let m = read_f16_le(raw, off + 2);
                let qs = &raw[off + 4..off + 20];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    dst[j] = ((byte & 0x0F) as f32) * d + m;
                    dst[j + 16] = ((byte >> 4) as f32) * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 22;
                let d = read_f16_le(raw, off);
                let qh = u32::from_le_bytes([raw[off + 2], raw[off + 3], raw[off + 4], raw[off + 5]]);
                let qs = &raw[off + 6..off + 22];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = (((byte & 0x0F) as u32 | xh0) as i32) - 16;
                    let x1 = (((byte >> 4) as u32 | xh1) as i32) - 16;
                    dst[j] = (x0 as f32) * d;
                    dst[j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / QK8_0;
            for b in 0..nb {
                let off = b * 34;
                let d = read_f16_le(raw, off);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = (raw[off + 2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4K => {
            let nb = n / QK_K;
            for b in 0..nb {
                let blk = &raw[b * 144..(b + 1) * 144];
                let d = read_f16_le(blk, 0);
                let dmin = read_f16_le(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                let mut is = 0usize;
                let mut q_off = 0usize;
                let mut y_off = 0usize;
                for _chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);

                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);

                    for l in 0..32 {
                        dst[y_off + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - min1;
                    }
                    for l in 0..32 {
                        dst[y_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
                    }
                    q_off += 32;
                    y_off += 64;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            let nb = n / QK_K;
            for b in 0..nb {
                let blk = &raw[b * 176..(b + 1) * 176];
                let d = read_f16_le(blk, 0);
                let dmin = read_f16_le(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                let mut q_off = 0usize;
                let mut y_off = 0usize;
                for _chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);

                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);

                    for l in 0..32 {
                        let q_lo = (qs[q_off + l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst[y_off + l] = d1 * (q_lo as f32) - min1;
                    }
                    for l in 0..32 {
                        let q_hi = (qs[q_off + l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[y_off + 32 + l] = d2 * (q_hi as f32) - min2;
                    }
                    q_off += 32;
                    y_off += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            let nb = n / QK_K;
            for b in 0..nb {
                let blk = &raw[b * 210..(b + 1) * 210];
                let ql_base = &blk[0..128];
                let qh_base = &blk[128..192];
                let sc_base = &blk[192..208];
                let d = read_f16_le(blk, 208);
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for half in 0..2 {
                    let ql = &ql_base[half * 64..(half + 1) * 64];
                    let qh = &qh_base[half * 32..(half + 1) * 32];
                    let sc = &sc_base[half * 8..(half + 1) * 8];
                    let y = &mut dst[half * 128..(half + 1) * 128];

                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;

                        y[l + 0] = d * ((sc[is + 0] as i8) as f32) * (q1 as f32);
                        y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                        y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                        y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
    }
}
