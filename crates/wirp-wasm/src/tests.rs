//! Comprehensive Rust unit tests for WIRP quantization, repacking, KV cache,
//! sampler, and end-to-end transformer forward pass.

use crate::kv_cache::KvCache;
use crate::model::{ModelConfig, TransformerModel, WeightMatrix};
use crate::quant::{
    dequantize_row, f16_to_f32, f32_to_f16, get_scale_min_k4, quantize_row_q8_0,
    quantize_row_q8_k, repack_q4_k_matrix, GgmlType, Q8KBlock, Q8_0ActBlock, QK8_0, QK_K,
};
use crate::sampler::{sample_token, SamplerConfig};
use crate::simd_kernels::{
    dot_f32, matvec_q4_k_repacked, rmsnorm, vec_dot_q4_0_q8_0, vec_dot_q4_k_q8_k,
    vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k, vec_dot_q8_0_q8_0,
};

fn build_test_q4_k_block(seed: u8) -> [u8; 144] {
    let mut raw = [0u8; 144];
    let d = f32_to_f16(0.05).to_le_bytes();
    let dmin = f32_to_f16(0.02).to_le_bytes();
    raw[0..2].copy_from_slice(&d);
    raw[2..4].copy_from_slice(&dmin);
    for i in 0..12 {
        raw[4 + i] = seed.wrapping_mul(17).wrapping_add(i as u8 * 13);
    }
    for i in 0..128 {
        raw[16 + i] = seed.wrapping_mul(31).wrapping_add((i as u8).wrapping_mul(7));
    }
    raw
}

fn build_test_q5_k_block(seed: u8) -> [u8; 176] {
    let mut raw = [0u8; 176];
    raw[0..2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
    raw[2..4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
    for i in 0..12 {
        raw[4 + i] = seed.wrapping_mul(19).wrapping_add(i as u8 * 11);
    }
    for i in 0..32 {
        raw[16 + i] = seed.wrapping_mul(23).wrapping_add(i as u8 * 5);
    }
    for i in 0..128 {
        raw[48 + i] = seed.wrapping_mul(29).wrapping_add(i as u8 * 9);
    }
    raw
}

fn build_test_q6_k_block(seed: u8) -> [u8; 210] {
    let mut raw = [0u8; 210];
    for i in 0..128 {
        raw[i] = seed.wrapping_mul(13).wrapping_add(i as u8 * 3);
    }
    for i in 0..64 {
        raw[128 + i] = seed.wrapping_mul(7).wrapping_add(i as u8 * 17);
    }
    for i in 0..16 {
        raw[192 + i] = ((i as i8) - 8) as u8;
    }
    raw[208..210].copy_from_slice(&f32_to_f16(0.03).to_le_bytes());
    raw
}

#[test]
fn test_f16_roundtrip() {
    let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, 3.140625, 1e-4, -42.5, 65504.0];
    for &v in &vals {
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        let err = (v - back).abs();
        assert!(
            err <= v.abs() * 1e-3 + 1e-5,
            "f16 roundtrip failed for {v}: got {back}"
        );
    }
}

#[test]
fn test_q4_k_repacked_matches_reference_dequant_dot() {
    let cols = 512; // 2 super-blocks
    let rows = 8;
    let mut raw = Vec::new();
    for r in 0..rows {
        for b in 0..(cols / QK_K) {
            raw.extend_from_slice(&build_test_q4_k_block((r * 7 + b * 3 + 1) as u8));
        }
    }

    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.037).sin()).collect();
    let mut x_q8k = vec![Q8KBlock::default(); cols / QK_K];
    quantize_row_q8_k(&x, &mut x_q8k);

    let repacked = repack_q4_k_matrix(&raw, rows, cols);
    let mut out_repacked = vec![0.0f32; rows];
    matvec_q4_k_repacked(&repacked, &x_q8k, &mut out_repacked, 0, rows, cols);

    let mut deq = vec![0.0f32; cols];
    for r in 0..rows {
        let row_bytes = &raw[r * 288..(r + 1) * 288];
        let raw_dot = vec_dot_q4_k_q8_k(row_bytes, &x_q8k, cols);
        dequantize_row(GgmlType::Q4K, row_bytes, &mut deq);
        let ref_dot = dot_f32(&deq, &x);

        // Repacked vs raw Q4_K x Q8_K must be bit-for-bit near-identical
        assert!(
            (out_repacked[r] - raw_dot).abs() < 1e-4,
            "row {r}: repacked={} vs raw={}",
            out_repacked[r],
            raw_dot
        );
        // Quantized activation dot must match f32 reference within ~1% relative error
        let rel_err = (out_repacked[r] - ref_dot).abs() / (ref_dot.abs() + 1e-3);
        assert!(
            rel_err < 0.02,
            "row {r}: repacked={} vs f32_ref={} (rel_err={rel_err})",
            out_repacked[r],
            ref_dot
        );
    }
}

#[test]
fn test_q5_k_and_q6_k_dot_match_reference() {
    let cols = 512;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.053).cos()).collect();
    let mut x_q8k = vec![Q8KBlock::default(); cols / QK_K];
    quantize_row_q8_k(&x, &mut x_q8k);

    // Q5_K
    let mut raw5 = Vec::new();
    raw5.extend_from_slice(&build_test_q5_k_block(3));
    raw5.extend_from_slice(&build_test_q5_k_block(11));
    let mut deq5 = vec![0.0f32; cols];
    dequantize_row(GgmlType::Q5K, &raw5, &mut deq5);
    let ref5 = dot_f32(&deq5, &x);
    let fast5 = vec_dot_q5_k_q8_k(&raw5, &x_q8k, cols);
    assert!(
        (fast5 - ref5).abs() / (ref5.abs() + 1e-3) < 0.02,
        "Q5_K mismatch: fast={fast5} ref={ref5}"
    );

    // Q6_K
    let mut raw6 = Vec::new();
    raw6.extend_from_slice(&build_test_q6_k_block(5));
    raw6.extend_from_slice(&build_test_q6_k_block(9));
    let mut deq6 = vec![0.0f32; cols];
    dequantize_row(GgmlType::Q6K, &raw6, &mut deq6);
    let ref6 = dot_f32(&deq6, &x);
    let fast6 = vec_dot_q6_k_q8_k(&raw6, &x_q8k, cols);
    assert!(
        (fast6 - ref6).abs() / (ref6.abs() + 1e-3) < 0.02,
        "Q6_K mismatch: fast={fast6} ref={ref6}"
    );
}

#[test]
fn test_q8_0_and_q4_0_dot_match_reference() {
    let cols = 128;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).sin()).collect();
    let mut x_q8 = vec![Q8_0ActBlock::default(); cols / QK8_0];
    quantize_row_q8_0(&x, &mut x_q8);

    // Q8_0
    let mut raw8 = Vec::new();
    for b in 0..(cols / 32) {
        raw8.extend_from_slice(&f32_to_f16(0.02).to_le_bytes());
        for j in 0..32 {
            raw8.push((((b * 32 + j) as i32 % 41) - 20) as i8 as u8);
        }
    }
    let mut deq8 = vec![0.0f32; cols];
    dequantize_row(GgmlType::Q8_0, &raw8, &mut deq8);
    let ref8 = dot_f32(&deq8, &x);
    let fast8 = vec_dot_q8_0_q8_0(&raw8, &x_q8, cols);
    assert!((fast8 - ref8).abs() / (ref8.abs() + 1e-3) < 0.02);

    // Q4_0
    let mut raw4 = Vec::new();
    for b in 0..(cols / 32) {
        raw4.extend_from_slice(&f32_to_f16(0.05).to_le_bytes());
        for j in 0..16 {
            raw4.push(((b * 19 + j * 7) & 0xFF) as u8);
        }
    }
    let mut deq4 = vec![0.0f32; cols];
    dequantize_row(GgmlType::Q4_0, &raw4, &mut deq4);
    let ref4 = dot_f32(&deq4, &x);
    let fast4 = vec_dot_q4_0_q8_0(&raw4, &x_q8, cols);
    assert!((fast4 - ref4).abs() / (ref4.abs() + 1e-3) < 0.02);
}

#[test]
fn test_scale_min_k4_bit_packing() {
    let scales: [u8; 12] = [0xFF, 0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
    for j in 0..8 {
        let (sc, m) = get_scale_min_k4(j, &scales);
        assert!(sc < 64 && m < 64);
    }
}

#[test]
fn test_kv_cache_and_tiny_transformer_forward() {
    let mut kv = KvCache::new(1, 2, 16, 8);
    let k: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();
    let v: Vec<f32> = (0..32).map(|i| (i as f32) * -0.05).collect();
    kv.store(0, 0, &k, &v);
    let dot = kv.dot_k(0, 0, 0, &k[..16]);
    let expected: f32 = k[..16].iter().map(|x| x * x).sum();
    assert!((dot - expected).abs() < 1e-2);

    // End-to-end 1-layer tiny Q4_K_M transformer forward pass (hidden=256, inter=256, vocab=16)
    let cfg = ModelConfig {
        vocab_size: 16,
        hidden_size: 256,
        intermediate_size: 256,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        max_seq_len: 16,
        rms_norm_eps: 1e-5,
        rope_freq_base: 10000.0,
        rope_neox: true,
    };

    let mut model = TransformerModel::new(cfg);

    // Build synthetic Q4_K weights for all projections
    let make_q4k = |rows: usize, seed_base: u8| -> WeightMatrix {
        let mut raw = Vec::with_capacity(rows * 144);
        for r in 0..rows {
            raw.extend_from_slice(&build_test_q4_k_block(seed_base.wrapping_add(r as u8)));
        }
        WeightMatrix::from_raw(GgmlType::Q4K, raw, rows, 256, true)
    };

    model.tok_emb = Some(make_q4k(16, 1));
    model.output_norm = vec![1.0; 256];
    model.layers[0].attn_norm = vec![1.0; 256];
    model.layers[0].ffn_norm = vec![1.0; 256];
    model.layers[0].wq = Some(make_q4k(256, 10));
    model.layers[0].wk = Some(make_q4k(128, 20));
    model.layers[0].wv = Some(make_q4k(128, 30));
    model.layers[0].wo = Some(make_q4k(256, 40));
    model.layers[0].w_gate = Some(make_q4k(256, 50));
    model.layers[0].w_up = Some(make_q4k(256, 60));
    model.layers[0].w_down = Some(make_q4k(256, 70));

    // Prefill token 0 (skip logits) then token 1 (compute logits)
    let _ = model.forward(1, 0, false);
    let logits = model.forward(2, 1, true).to_vec();
    assert_eq!(logits.len(), 16);
    assert!(logits.iter().all(|v| v.is_finite()));

    let mut logits_copy = logits.clone();
    let mut rng = 42u64;
    let tok = sample_token(
        &mut logits_copy,
        &SamplerConfig {
            temperature: 0.7,
            top_k: 8,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
        },
        &[1, 2],
        &mut rng,
    );
    assert!(tok < 16);

    // RMSNorm sanity check
    let mut normed = vec![0.0f32; 4];
    rmsnorm(&mut normed, &[3.0, 4.0, 0.0, 0.0], &[1.0; 4], 0.0);
    let expected_rms = (25.0f32 / 4.0).sqrt();
    assert!((normed[0] - 3.0 / expected_rms).abs() < 1e-5);
}
