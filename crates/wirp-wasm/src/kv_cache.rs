//! Quantized KV Cache (FP16) for WIRP.
//!
//! Stores K and V in head-major `[layer][kv_head][pos][head_dim]` FP16 layout.
//! Cutting KV storage from F32 to F16 halves RAM usage and doubles effective
//! memory bandwidth during autoregressive decoding on old phones and CPUs.

use crate::quant::{f16_to_f32, f32_to_f16};

pub struct KvCache {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    /// Layout: `((layer * n_kv_heads + kv_head) * max_seq_len + pos) * head_dim`
    k: Vec<u16>,
    v: Vec<u16>,
}

impl KvCache {
    pub fn new(n_layers: usize, n_kv_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let total = n_layers * n_kv_heads * max_seq_len * head_dim;
        Self {
            n_layers,
            n_kv_heads,
            head_dim,
            max_seq_len,
            k: vec![0u16; total],
            v: vec![0u16; total],
        }
    }

    pub fn clear(&mut self) {
        self.k.fill(0);
        self.v.fill(0);
    }

    #[inline(always)]
    fn offset(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        ((layer * self.n_kv_heads + kv_head) * self.max_seq_len + pos) * self.head_dim
    }

    /// Write K and V vectors (each `n_kv_heads * head_dim` floats) for `(layer, pos)`.
    pub fn store(&mut self, layer: usize, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        debug_assert!(pos < self.max_seq_len);
        let hd = self.head_dim;
        for h in 0..self.n_kv_heads {
            let src_off = h * hd;
            let dst_off = self.offset(layer, h, pos);
            let k_dst = &mut self.k[dst_off..dst_off + hd];
            let v_dst = &mut self.v[dst_off..dst_off + hd];
            for d in 0..hd {
                k_dst[d] = f32_to_f16(k_vec[src_off + d]);
                v_dst[d] = f32_to_f16(v_vec[src_off + d]);
            }
        }
    }

    /// Dot product of query head `q` (f32) with cached key at `(layer, kv_head, pos)` (f16).
    #[inline]
    pub fn dot_k(&self, layer: usize, kv_head: usize, pos: usize, q: &[f32]) -> f32 {
        let off = self.offset(layer, kv_head, pos);
        let k_slice = &self.k[off..off + self.head_dim];
        let mut sum = 0.0f32;
        let hd = self.head_dim;
        let mut i = 0;
        while i + 4 <= hd {
            sum += q[i] * f16_to_f32(k_slice[i])
                + q[i + 1] * f16_to_f32(k_slice[i + 1])
                + q[i + 2] * f16_to_f32(k_slice[i + 2])
                + q[i + 3] * f16_to_f32(k_slice[i + 3]);
            i += 4;
        }
        while i < hd {
            sum += q[i] * f16_to_f32(k_slice[i]);
            i += 1;
        }
        sum
    }

    /// Accumulate `out[d] += weight * V[layer, kv_head, pos, d]` (f16 -> f32).
    #[inline]
    pub fn accum_v(&self, layer: usize, kv_head: usize, pos: usize, weight: f32, out: &mut [f32]) {
        let off = self.offset(layer, kv_head, pos);
        let v_slice = &self.v[off..off + self.head_dim];
        let hd = self.head_dim;
        let mut i = 0;
        while i + 4 <= hd {
            out[i] += weight * f16_to_f32(v_slice[i]);
            out[i + 1] += weight * f16_to_f32(v_slice[i + 1]);
            out[i + 2] += weight * f16_to_f32(v_slice[i + 2]);
            out[i + 3] += weight * f16_to_f32(v_slice[i + 3]);
            i += 4;
        }
        while i < hd {
            out[i] += weight * f16_to_f32(v_slice[i]);
            i += 1;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 2
    }
}
