//! From-scratch Llama / SmolLM2 / Qwen2 / Qwen2.5 / Qwen3 transformer engine.
//!
//! Features:
//! - Load-time Q4_K weight repacking for 4-row-tiled WASM SIMD128 matvec
//! - Dynamic Q8_K / Q8_0 activation quantization
//! - Tied embedding support (zero extra RAM when `output.weight` is absent)
//! - Standard (interleaved) & NeoX (split-half) RoPE with precomputed cos/sin tables
//! - Optional Q/K/V biases (Qwen2/2.5) and Q/K RMSNorm (Qwen3)
//! - FP16 KV cache with Grouped Query Attention (GQA)
//! - Prefill optimization: skips `lm_head` on intermediate prompt tokens

use crate::kv_cache::KvCache;
use crate::quant::{
    dequantize_row, quantize_row_q8_0, quantize_row_q8_k, read_f16_le, read_f32_le,
    repack_q4_k_matrix, GgmlType, Q4KRepackedBlock, Q8KBlock, Q8_0ActBlock, QK8_0, QK_K,
};
use crate::simd_kernels::{matvec_q4_k_repacked, matvec_raw, rmsnorm, swiglu_inplace};

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    /// `false` for Llama/SmolLM2 (interleaved pairs), `true` for Qwen2/Qwen3 (split-half).
    pub rope_neox: bool,
}

/// Stored weight matrix: either WIRP-repacked Q4_K or raw GGUF bytes.
pub enum WeightMatrix {
    RepackedQ4K {
        blocks: Vec<Q4KRepackedBlock>,
        rows: usize,
        cols: usize,
    },
    Raw {
        qtype: GgmlType,
        data: Vec<u8>,
        rows: usize,
        cols: usize,
    },
}

impl WeightMatrix {
    pub fn from_raw(
        qtype: GgmlType,
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        repack_q4k: bool,
    ) -> Self {
        if repack_q4k && qtype == GgmlType::Q4K && cols % QK_K == 0 {
            let blocks = repack_q4_k_matrix(&data, rows, cols);
            Self::RepackedQ4K { blocks, rows, cols }
        } else {
            Self::Raw {
                qtype,
                data,
                rows,
                cols,
            }
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::RepackedQ4K { rows, .. } | Self::Raw { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::RepackedQ4K { cols, .. } | Self::Raw { cols, .. } => *cols,
        }
    }

    #[inline]
    pub fn needs_q8k(&self) -> bool {
        match self {
            Self::RepackedQ4K { .. } => true,
            Self::Raw { qtype, .. } => matches!(qtype, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K),
        }
    }

    #[inline]
    pub fn needs_q8_0(&self) -> bool {
        matches!(
            self,
            Self::Raw {
                qtype: GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0,
                ..
            }
        )
    }

    pub fn matvec(
        &self,
        x_f32: &[f32],
        x_q8k: &[Q8KBlock],
        x_q8_0: &[Q8_0ActBlock],
        out: &mut [f32],
    ) {
        match self {
            Self::RepackedQ4K { blocks, rows, cols } => {
                matvec_q4_k_repacked(blocks, x_q8k, out, 0, *rows, *cols);
            }
            Self::Raw {
                qtype,
                data,
                rows,
                cols,
            } => {
                matvec_raw(*qtype, data, x_f32, x_q8k, x_q8_0, out, 0, *rows, *cols);
            }
        }
    }

    /// Dequantize a single row (for token embedding lookup).
    pub fn dequantize_row_into(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::Raw {
                qtype, data, cols, ..
            } => {
                let row_bytes = qtype.row_bytes(*cols);
                let start = row * row_bytes;
                dequantize_row(*qtype, &data[start..start + row_bytes], out);
            }
            Self::RepackedQ4K { blocks, cols, .. } => {
                let nb = *cols / QK_K;
                let row_blks = &blocks[row * nb..(row + 1) * nb];
                for b in 0..nb {
                    let blk = &row_blks[b];
                    let dst = &mut out[b * QK_K..(b + 1) * QK_K];
                    for c in 0..4 {
                        let d1 = blk.d * (blk.sc[2 * c] as f32);
                        let m1 = blk.dmin * (blk.m[2 * c] as f32);
                        let d2 = blk.d * (blk.sc[2 * c + 1] as f32);
                        let m2 = blk.dmin * (blk.m[2 * c + 1] as f32);
                        let q_off = c * 32;
                        let y_off = c * 64;
                        for l in 0..32 {
                            dst[y_off + l] = d1 * ((blk.qs[q_off + l] & 0x0F) as f32) - m1;
                            dst[y_off + 32 + l] = d2 * ((blk.qs[q_off + l] >> 4) as f32) - m2;
                        }
                    }
                }
            }
        }
    }
}

/// Convert a 1D tensor (norm weight or bias) of F32 or F16 into Vec<f32>.
pub fn decode_1d_f32(qtype: GgmlType, data: &[u8], len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    match qtype {
        GgmlType::F32 => {
            for i in 0..len {
                out[i] = read_f32_le(data, i * 4);
            }
        }
        GgmlType::F16 => {
            for i in 0..len {
                out[i] = read_f16_le(data, i * 2);
            }
        }
        _ => {
            dequantize_row(qtype, data, &mut out);
        }
    }
    out
}

pub struct TransformerLayer {
    pub attn_norm: Vec<f32>,
    pub wq: Option<WeightMatrix>,
    pub wk: Option<WeightMatrix>,
    pub wv: Option<WeightMatrix>,
    pub wo: Option<WeightMatrix>,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,

    pub ffn_norm: Vec<f32>,
    pub w_gate: Option<WeightMatrix>,
    pub w_up: Option<WeightMatrix>,
    pub w_down: Option<WeightMatrix>,
}

impl TransformerLayer {
    pub fn empty() -> Self {
        Self {
            attn_norm: Vec::new(),
            wq: None,
            wk: None,
            wv: None,
            wo: None,
            bq: None,
            bk: None,
            bv: None,
            q_norm: None,
            k_norm: None,
            ffn_norm: Vec::new(),
            w_gate: None,
            w_up: None,
            w_down: None,
        }
    }
}

/// Pre-allocated scratch buffers so forward pass performs ZERO heap allocations.
pub struct ScratchBuffers {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub att: Vec<f32>,
    pub hb: Vec<f32>,
    pub hb2: Vec<f32>,
    pub logits: Vec<f32>,
    pub q8k_hidden: Vec<Q8KBlock>,
    pub q8_0_hidden: Vec<Q8_0ActBlock>,
    pub q8k_inter: Vec<Q8KBlock>,
    pub q8_0_inter: Vec<Q8_0ActBlock>,
    pub q8k_attn: Vec<Q8KBlock>,
    pub q8_0_attn: Vec<Q8_0ActBlock>,
}

impl ScratchBuffers {
    pub fn new(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        Self {
            x: vec![0.0; cfg.hidden_size],
            xb: vec![0.0; cfg.hidden_size],
            xb2: vec![0.0; q_dim.max(cfg.hidden_size)],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; cfg.max_seq_len],
            hb: vec![0.0; cfg.intermediate_size],
            hb2: vec![0.0; cfg.intermediate_size],
            logits: vec![0.0; cfg.vocab_size],
            q8k_hidden: vec![Q8KBlock::default(); (cfg.hidden_size + QK_K - 1) / QK_K],
            q8_0_hidden: vec![Q8_0ActBlock::default(); (cfg.hidden_size + QK8_0 - 1) / QK8_0],
            q8k_inter: vec![Q8KBlock::default(); (cfg.intermediate_size + QK_K - 1) / QK_K],
            q8_0_inter: vec![Q8_0ActBlock::default(); (cfg.intermediate_size + QK8_0 - 1) / QK8_0],
            q8k_attn: vec![Q8KBlock::default(); (q_dim + QK_K - 1) / QK_K],
            q8_0_attn: vec![Q8_0ActBlock::default(); (q_dim + QK8_0 - 1) / QK8_0],
        }
    }
}

pub struct TransformerModel {
    pub cfg: ModelConfig,
    pub tok_emb: Option<WeightMatrix>,
    pub output_norm: Vec<f32>,
    pub lm_head: Option<WeightMatrix>, // None => tied to tok_emb
    pub layers: Vec<TransformerLayer>,
    pub kv_cache: KvCache,
    pub scratch: ScratchBuffers,
    /// Precomputed RoPE tables: `[pos * half_rot + i]`
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    pub rng_state: u64,
}

impl TransformerModel {
    pub fn new(cfg: ModelConfig) -> Self {
        let half_rot = cfg.rotary_dim / 2;
        let mut rope_cos = vec![0.0f32; cfg.max_seq_len * half_rot];
        let mut rope_sin = vec![0.0f32; cfg.max_seq_len * half_rot];

        let mut inv_freq = vec![0.0f32; half_rot];
        for i in 0..half_rot {
            let exp = (2 * i) as f32 / (cfg.rotary_dim as f32);
            inv_freq[i] = 1.0f32 / cfg.rope_freq_base.powf(exp);
        }
        for pos in 0..cfg.max_seq_len {
            let base = pos * half_rot;
            let pf = pos as f32;
            for i in 0..half_rot {
                let angle = pf * inv_freq[i];
                rope_cos[base + i] = angle.cos();
                rope_sin[base + i] = angle.sin();
            }
        }

        let kv_cache = KvCache::new(cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, cfg.max_seq_len);
        let scratch = ScratchBuffers::new(&cfg);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(TransformerLayer::empty());
        }

        Self {
            cfg,
            tok_emb: None,
            output_norm: Vec::new(),
            lm_head: None,
            layers,
            kv_cache,
            scratch,
            rope_cos,
            rope_sin,
            rng_state: 0x1234_5678_9ABC_DEF0,
        }
    }

    pub fn reset_kv(&mut self) {
        self.kv_cache.clear();
    }

    /// Apply RoPE to `vec` containing `n_heads` heads of size `head_dim`.
    #[inline]
    fn apply_rope(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let hd = self.cfg.head_dim;
        let half_rot = self.cfg.rotary_dim / 2;
        let base = pos * half_rot;
        let cos = &self.rope_cos[base..base + half_rot];
        let sin = &self.rope_sin[base..base + half_rot];

        if self.cfg.rope_neox {
            // NeoX / Qwen2 / Qwen3 split-half rotation: (i, i + half_rot)
            for h in 0..n_heads {
                let head = &mut vec[h * hd..(h + 1) * hd];
                for i in 0..half_rot {
                    let v0 = head[i];
                    let v1 = head[i + half_rot];
                    let c = cos[i];
                    let s = sin[i];
                    head[i] = v0 * c - v1 * s;
                    head[i + half_rot] = v0 * s + v1 * c;
                }
            }
        } else {
            // Llama / SmolLM2 interleaved pairs: (2*i, 2*i + 1)
            for h in 0..n_heads {
                let head = &mut vec[h * hd..(h + 1) * hd];
                for i in 0..half_rot {
                    let v0 = head[2 * i];
                    let v1 = head[2 * i + 1];
                    let c = cos[i];
                    let s = sin[i];
                    head[2 * i] = v0 * c - v1 * s;
                    head[2 * i + 1] = v0 * s + v1 * c;
                }
            }
        }
    }

    /// Quantize activation vector only into the format(s) needed by target matrices.
    #[inline]
    fn prep_activations(
        x: &[f32],
        need_q8k: bool,
        need_q8_0: bool,
        q8k: &mut [Q8KBlock],
        q8_0: &mut [Q8_0ActBlock],
    ) {
        if need_q8k && x.len() % QK_K == 0 {
            quantize_row_q8_k(x, &mut q8k[..x.len() / QK_K]);
        }
        if need_q8_0 && x.len() % QK8_0 == 0 {
            quantize_row_q8_0(x, &mut q8_0[..x.len() / QK8_0]);
        }
    }

    /// Execute one token through the full transformer.
    /// Set `compute_logits = false` during prompt prefill tokens (except the last)
    /// to skip the expensive `lm_head` projection.
    pub fn forward(&mut self, token: u32, pos: usize, compute_logits: bool) -> &[f32] {
        let cfg = &self.cfg;
        let tok_idx = (token as usize).min(cfg.vocab_size.saturating_sub(1));
        let hidden = cfg.hidden_size;
        let hd = cfg.head_dim;
        let n_heads = cfg.n_heads;
        let n_kv_heads = cfg.n_kv_heads;
        let kv_mul = n_heads / n_kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv_heads * hd;
        let eps = cfg.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let pos_clamped = pos.min(cfg.max_seq_len - 1);

        // 1. Token embedding lookup
        if let Some(ref emb) = self.tok_emb {
            emb.dequantize_row_into(tok_idx, &mut self.scratch.x);
        }

        // 2. Transformer layers
        for l in 0..cfg.n_layers {
            let layer = &self.layers[l];

            // 2a. Pre-attention RMSNorm
            rmsnorm(&mut self.scratch.xb, &self.scratch.x, &layer.attn_norm, eps);

            // Quantize `xb` ONCE for Q, K, V projections!
            let need_q8k = layer.wq.as_ref().map_or(false, |w| w.needs_q8k())
                || layer.wk.as_ref().map_or(false, |w| w.needs_q8k())
                || layer.wv.as_ref().map_or(false, |w| w.needs_q8k());
            let need_q8_0 = layer.wq.as_ref().map_or(false, |w| w.needs_q8_0())
                || layer.wk.as_ref().map_or(false, |w| w.needs_q8_0())
                || layer.wv.as_ref().map_or(false, |w| w.needs_q8_0());
            Self::prep_activations(
                &self.scratch.xb,
                need_q8k,
                need_q8_0,
                &mut self.scratch.q8k_hidden,
                &mut self.scratch.q8_0_hidden,
            );

            // 2b. Q, K, V projections + optional biases (Qwen2/2.5)
            if let Some(ref wq) = layer.wq {
                wq.matvec(
                    &self.scratch.xb,
                    &self.scratch.q8k_hidden,
                    &self.scratch.q8_0_hidden,
                    &mut self.scratch.q[..q_dim],
                );
            }
            if let Some(ref bq) = layer.bq {
                for i in 0..q_dim {
                    self.scratch.q[i] += bq[i];
                }
            }

            if let Some(ref wk) = layer.wk {
                wk.matvec(
                    &self.scratch.xb,
                    &self.scratch.q8k_hidden,
                    &self.scratch.q8_0_hidden,
                    &mut self.scratch.k[..kv_dim],
                );
            }
            if let Some(ref bk) = layer.bk {
                for i in 0..kv_dim {
                    self.scratch.k[i] += bk[i];
                }
            }

            if let Some(ref wv) = layer.wv {
                wv.matvec(
                    &self.scratch.xb,
                    &self.scratch.q8k_hidden,
                    &self.scratch.q8_0_hidden,
                    &mut self.scratch.v[..kv_dim],
                );
            }
            if let Some(ref bv) = layer.bv {
                for i in 0..kv_dim {
                    self.scratch.v[i] += bv[i];
                }
            }

            // 2c. Optional QK-Norm (Qwen3) applied per-head BEFORE RoPE
            if let Some(ref q_norm) = layer.q_norm {
                for h in 0..n_heads {
                    let s = h * hd;
                    let mut tmp = [0.0f32; 256];
                    rmsnorm(&mut tmp[..hd], &self.scratch.q[s..s + hd], q_norm, eps);
                    self.scratch.q[s..s + hd].copy_from_slice(&tmp[..hd]);
                }
            }
            if let Some(ref k_norm) = layer.k_norm {
                for h in 0..n_kv_heads {
                    let s = h * hd;
                    let mut tmp = [0.0f32; 256];
                    rmsnorm(&mut tmp[..hd], &self.scratch.k[s..s + hd], k_norm, eps);
                    self.scratch.k[s..s + hd].copy_from_slice(&tmp[..hd]);
                }
            }

            // 2d. RoPE on Q and K
            // (borrow-safe inline call via raw pointers or split borrows)
            let half_rot = self.cfg.rotary_dim / 2;
            let rbase = pos_clamped * half_rot;
            let cos = &self.rope_cos[rbase..rbase + half_rot];
            let sin = &self.rope_sin[rbase..rbase + half_rot];
            if self.cfg.rope_neox {
                for h in 0..n_heads {
                    let head = &mut self.scratch.q[h * hd..(h + 1) * hd];
                    for i in 0..half_rot {
                        let v0 = head[i];
                        let v1 = head[i + half_rot];
                        head[i] = v0 * cos[i] - v1 * sin[i];
                        head[i + half_rot] = v0 * sin[i] + v1 * cos[i];
                    }
                }
                for h in 0..n_kv_heads {
                    let head = &mut self.scratch.k[h * hd..(h + 1) * hd];
                    for i in 0..half_rot {
                        let v0 = head[i];
                        let v1 = head[i + half_rot];
                        head[i] = v0 * cos[i] - v1 * sin[i];
                        head[i + half_rot] = v0 * sin[i] + v1 * cos[i];
                    }
                }
            } else {
                for h in 0..n_heads {
                    let head = &mut self.scratch.q[h * hd..(h + 1) * hd];
                    for i in 0..half_rot {
                        let v0 = head[2 * i];
                        let v1 = head[2 * i + 1];
                        head[2 * i] = v0 * cos[i] - v1 * sin[i];
                        head[2 * i + 1] = v0 * sin[i] + v1 * cos[i];
                    }
                }
                for h in 0..n_kv_heads {
                    let head = &mut self.scratch.k[h * hd..(h + 1) * hd];
                    for i in 0..half_rot {
                        let v0 = head[2 * i];
                        let v1 = head[2 * i + 1];
                        head[2 * i] = v0 * cos[i] - v1 * sin[i];
                        head[2 * i + 1] = v0 * sin[i] + v1 * cos[i];
                    }
                }
            }

            // 2e. Store K, V into FP16 KV cache
            self.kv_cache
                .store(l, pos_clamped, &self.scratch.k[..kv_dim], &self.scratch.v[..kv_dim]);

            // 2f. Grouped-Query Attention (GQA) over `0..=pos_clamped`
            let seq_len = pos_clamped + 1;
            self.scratch.xb2[..q_dim].fill(0.0);
            for h in 0..n_heads {
                let kv_h = h / kv_mul;
                let q_head = &self.scratch.q[h * hd..(h + 1) * hd];
                let att = &mut self.scratch.att[..seq_len];

                let mut max_score = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let s = self.kv_cache.dot_k(l, kv_h, t, q_head) * scale;
                    att[t] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                // Softmax
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (att[t] - max_score).exp();
                    att[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;

                let out_head = &mut self.scratch.xb2[h * hd..(h + 1) * hd];
                for t in 0..seq_len {
                    let w = att[t] * inv_sum;
                    self.kv_cache.accum_v(l, kv_h, t, w, out_head);
                }
            }

            // 2g. Output projection + residual connection
            if let Some(ref wo) = layer.wo {
                Self::prep_activations(
                    &self.scratch.xb2[..q_dim],
                    wo.needs_q8k(),
                    wo.needs_q8_0(),
                    &mut self.scratch.q8k_attn,
                    &mut self.scratch.q8_0_attn,
                );
                wo.matvec(
                    &self.scratch.xb2[..q_dim],
                    &self.scratch.q8k_attn,
                    &self.scratch.q8_0_attn,
                    &mut self.scratch.xb,
                );
                for i in 0..hidden {
                    self.scratch.x[i] += self.scratch.xb[i];
                }
            }

            // 2h. Pre-FFN RMSNorm
            rmsnorm(&mut self.scratch.xb, &self.scratch.x, &layer.ffn_norm, eps);

            // 2i. SwiGLU FFN: gate & up projections share quantized `xb`!
            let need_ffn_q8k = layer.w_gate.as_ref().map_or(false, |w| w.needs_q8k())
                || layer.w_up.as_ref().map_or(false, |w| w.needs_q8k());
            let need_ffn_q8_0 = layer.w_gate.as_ref().map_or(false, |w| w.needs_q8_0())
                || layer.w_up.as_ref().map_or(false, |w| w.needs_q8_0());
            Self::prep_activations(
                &self.scratch.xb,
                need_ffn_q8k,
                need_ffn_q8_0,
                &mut self.scratch.q8k_hidden,
                &mut self.scratch.q8_0_hidden,
            );

            if let Some(ref w_gate) = layer.w_gate {
                w_gate.matvec(
                    &self.scratch.xb,
                    &self.scratch.q8k_hidden,
                    &self.scratch.q8_0_hidden,
                    &mut self.scratch.hb,
                );
            }
            if let Some(ref w_up) = layer.w_up {
                w_up.matvec(
                    &self.scratch.xb,
                    &self.scratch.q8k_hidden,
                    &self.scratch.q8_0_hidden,
                    &mut self.scratch.hb2,
                );
            }
            swiglu_inplace(&mut self.scratch.hb, &self.scratch.hb2);

            // 2j. Down projection + residual connection
            if let Some(ref w_down) = layer.w_down {
                Self::prep_activations(
                    &self.scratch.hb,
                    w_down.needs_q8k(),
                    w_down.needs_q8_0(),
                    &mut self.scratch.q8k_inter,
                    &mut self.scratch.q8_0_inter,
                );
                w_down.matvec(
                    &self.scratch.hb,
                    &self.scratch.q8k_inter,
                    &self.scratch.q8_0_inter,
                    &mut self.scratch.xb,
                );
                for i in 0..hidden {
                    self.scratch.x[i] += self.scratch.xb[i];
                }
            }
        }

        // 3. Final RMSNorm + LM Head (skipped on intermediate prefill tokens!)
        if compute_logits {
            rmsnorm(&mut self.scratch.xb, &self.scratch.x, &self.output_norm, eps);
            let head = self.lm_head.as_ref().or(self.tok_emb.as_ref());
            if let Some(w_out) = head {
                Self::prep_activations(
                    &self.scratch.xb,
                    w_out.needs_q8k(),
                    w_out.needs_q8_0(),
                    &mut self.scratch.q8k_hidden,
                    &mut self.scratch.q8_0_hidden,
                );
                w_out.matvec(
                    &self.scratch.xb,
                    &self.scratch.q8k_hidden,
                    &self.scratch.q8_0_hidden,
                    &mut self.scratch.logits,
                );
            }
        }

        &self.scratch.logits
    }

    #[allow(dead_code)]
    pub fn apply_rope_public(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        self.apply_rope(vec, n_heads, pos);
    }
}
