//! WIRP (WebInferenceRapidProtocol) WASM C-ABI Entrypoint.
//!
//! Zero-dependency Rust -> WASM32 module exporting:
//! 1. Single-instance full transformer forward pass (zero JS boundary crossings/layer)
//! 2. Row-sharded worker matvec kernel (for zero-duplication multi-threaded Web Workers)
//! 3. Fast in-WASM sampling (temperature, top-k, top-p, min-p, repeat penalty)

pub mod kv_cache;
pub mod model;
pub mod quant;
pub mod sampler;
pub mod simd_kernels;

#[cfg(test)]
mod tests;

use core::slice;
use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::model::{decode_1d_f32, ModelConfig, TransformerModel, WeightMatrix};
use crate::quant::{
    quantize_row_q8_0, quantize_row_q8_k, GgmlType, Q8KBlock, Q8_0ActBlock, QK8_0, QK_K,
};
use crate::sampler::{sample_token, SamplerConfig};

/// Tensor slot IDs for `wirp_model_set_tensor`.
pub const TENSOR_TOKEN_EMBD: u32 = 0;
pub const TENSOR_OUTPUT_NORM: u32 = 1;
pub const TENSOR_OUTPUT_HEAD: u32 = 2;
pub const TENSOR_ATTN_NORM: u32 = 10;
pub const TENSOR_ATTN_Q: u32 = 11;
pub const TENSOR_ATTN_K: u32 = 12;
pub const TENSOR_ATTN_V: u32 = 13;
pub const TENSOR_ATTN_O: u32 = 14;
pub const TENSOR_ATTN_Q_BIAS: u32 = 15;
pub const TENSOR_ATTN_K_BIAS: u32 = 16;
pub const TENSOR_ATTN_V_BIAS: u32 = 17;
pub const TENSOR_ATTN_Q_NORM: u32 = 18;
pub const TENSOR_ATTN_K_NORM: u32 = 19;
pub const TENSOR_FFN_NORM: u32 = 20;
pub const TENSOR_FFN_GATE: u32 = 21;
pub const TENSOR_FFN_UP: u32 = 22;
pub const TENSOR_FFN_DOWN: u32 = 23;

struct GlobalState {
    next_id: u32,
    models: HashMap<u32, TransformerModel>,
    shards: HashMap<u32, ShardStore>,
}

struct ShardStore {
    weights: HashMap<u32, WeightMatrix>,
    q8k_buf: Vec<Q8KBlock>,
    q8_0_buf: Vec<Q8_0ActBlock>,
}

impl ShardStore {
    fn new() -> Self {
        Self {
            weights: HashMap::new(),
            q8k_buf: Vec::new(),
            q8_0_buf: Vec::new(),
        }
    }
}

static STATE: Mutex<Option<GlobalState>> = Mutex::new(None);

fn with_state<F, R>(f: F) -> R
where
    F: FnOnce(&mut GlobalState) -> R,
{
    let mut guard = STATE.lock().unwrap();
    let st = guard.get_or_insert_with(|| GlobalState {
        next_id: 1,
        models: HashMap::new(),
        shards: HashMap::new(),
    });
    f(st)
}

// ---------------------------------------------------------------------------
// Memory Management (16-byte aligned for WASM SIMD128)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn wirp_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return core::ptr::null_mut();
    }
    let layout = Layout::from_size_align(size, 16).unwrap();
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn wirp_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    let layout = Layout::from_size_align(size, 16).unwrap();
    unsafe { dealloc(ptr, layout) }
}

/// Returns 1 if compiled with WASM SIMD128, 0 if scalar.
#[no_mangle]
pub extern "C" fn wirp_has_simd() -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        1
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        0
    }
}

// ---------------------------------------------------------------------------
// Full Transformer Model API (Single-Thread / Main WASM Instance)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn wirp_model_create(
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    n_layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq_len: u32,
    rms_norm_eps: f32,
    rope_freq_base: f32,
    rope_neox: u32,
) -> u32 {
    let cfg = ModelConfig {
        vocab_size: vocab_size as usize,
        hidden_size: hidden_size as usize,
        intermediate_size: intermediate_size as usize,
        n_layers: n_layers as usize,
        n_heads: n_heads as usize,
        n_kv_heads: n_kv_heads as usize,
        head_dim: head_dim as usize,
        rotary_dim: rotary_dim as usize,
        max_seq_len: max_seq_len as usize,
        rms_norm_eps,
        rope_freq_base,
        rope_neox: rope_neox != 0,
    };
    let model = TransformerModel::new(cfg);
    with_state(|st| {
        let id = st.next_id;
        st.next_id += 1;
        st.models.insert(id, model);
        id
    })
}

/// Load a tensor into the model from linear memory `ptr..ptr+byte_len`.
/// Note: copies/repacks into owned Rust memory; caller should `wirp_free(ptr, byte_len)` after.
#[no_mangle]
pub extern "C" fn wirp_model_set_tensor(
    handle: u32,
    tensor_kind: u32,
    layer_idx: u32,
    qtype_u32: u32,
    rows: u32,
    cols: u32,
    ptr: *const u8,
    byte_len: usize,
    repack_q4k: u32,
) -> i32 {
    let Some(qtype) = GgmlType::from_u32(qtype_u32) else {
        return -2;
    };
    if ptr.is_null() || byte_len == 0 {
        return -3;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, byte_len) };
    let do_repack = repack_q4k != 0;

    with_state(|st| {
        let Some(model) = st.models.get_mut(&handle) else {
            return -1;
        };

        let r = rows as usize;
        let c = cols as usize;
        let l = layer_idx as usize;

        match tensor_kind {
            TENSOR_TOKEN_EMBD => {
                // Keep token_embd raw unless also used as tied lm_head (repacking Q4_K still supports dequantize_row_into!)
                model.tok_emb = Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack));
            }
            TENSOR_OUTPUT_NORM => {
                model.output_norm = decode_1d_f32(qtype, bytes, r.max(c));
            }
            TENSOR_OUTPUT_HEAD => {
                model.lm_head = Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack));
            }
            _ => {
                if l >= model.layers.len() {
                    return -4;
                }
                let layer = &mut model.layers[l];
                match tensor_kind {
                    TENSOR_ATTN_NORM => layer.attn_norm = decode_1d_f32(qtype, bytes, r.max(c)),
                    TENSOR_ATTN_Q => {
                        layer.wq = Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    TENSOR_ATTN_K => {
                        layer.wk = Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    TENSOR_ATTN_V => {
                        layer.wv = Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    TENSOR_ATTN_O => {
                        layer.wo = Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    TENSOR_ATTN_Q_BIAS => layer.bq = Some(decode_1d_f32(qtype, bytes, r.max(c))),
                    TENSOR_ATTN_K_BIAS => layer.bk = Some(decode_1d_f32(qtype, bytes, r.max(c))),
                    TENSOR_ATTN_V_BIAS => layer.bv = Some(decode_1d_f32(qtype, bytes, r.max(c))),
                    TENSOR_ATTN_Q_NORM => layer.q_norm = Some(decode_1d_f32(qtype, bytes, r.max(c))),
                    TENSOR_ATTN_K_NORM => layer.k_norm = Some(decode_1d_f32(qtype, bytes, r.max(c))),
                    TENSOR_FFN_NORM => layer.ffn_norm = decode_1d_f32(qtype, bytes, r.max(c)),
                    TENSOR_FFN_GATE => {
                        layer.w_gate =
                            Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    TENSOR_FFN_UP => {
                        layer.w_up =
                            Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    TENSOR_FFN_DOWN => {
                        layer.w_down =
                            Some(WeightMatrix::from_raw(qtype, bytes.to_vec(), r, c, do_repack))
                    }
                    _ => return -5,
                }
            }
        }
        0
    })
}

#[no_mangle]
pub extern "C" fn wirp_model_reset_kv(handle: u32) {
    with_state(|st| {
        if let Some(model) = st.models.get_mut(&handle) {
            model.reset_kv();
        }
    });
}

#[no_mangle]
pub extern "C" fn wirp_model_forward(
    handle: u32,
    token_id: u32,
    pos: u32,
    compute_logits: u32,
) -> *const f32 {
    with_state(|st| {
        let Some(model) = st.models.get_mut(&handle) else {
            return core::ptr::null();
        };
        let logits = model.forward(token_id, pos as usize, compute_logits != 0);
        logits.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn wirp_model_sample(
    handle: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    recent_ptr: *const u32,
    recent_len: usize,
) -> u32 {
    let recent = if recent_ptr.is_null() || recent_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(recent_ptr, recent_len) }
    };
    let cfg = SamplerConfig {
        temperature,
        top_k: top_k as usize,
        top_p,
        min_p,
        repeat_penalty,
    };
    with_state(|st| {
        let Some(model) = st.models.get_mut(&handle) else {
            return 0;
        };
        sample_token(&mut model.scratch.logits, &cfg, recent, &mut model.rng_state)
    })
}

#[no_mangle]
pub extern "C" fn wirp_model_set_seed(handle: u32, seed_lo: u32, seed_hi: u32) {
    with_state(|st| {
        if let Some(model) = st.models.get_mut(&handle) {
            model.rng_state = ((seed_hi as u64) << 32) | (seed_lo as u64);
        }
    });
}

#[no_mangle]
pub extern "C" fn wirp_model_destroy(handle: u32) {
    with_state(|st| {
        st.models.remove(&handle);
    });
}

// ---------------------------------------------------------------------------
// Row-Sharded Worker Matvec Store (Zero-Duplication Multi-Core Web Workers!)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn wirp_shard_store_create() -> u32 {
    with_state(|st| {
        let id = st.next_id;
        st.next_id += 1;
        st.shards.insert(id, ShardStore::new());
        id
    })
}

#[no_mangle]
pub extern "C" fn wirp_shard_register(
    store_id: u32,
    slot_id: u32,
    qtype_u32: u32,
    rows: u32,
    cols: u32,
    ptr: *const u8,
    byte_len: usize,
    repack_q4k: u32,
) -> i32 {
    let Some(qtype) = GgmlType::from_u32(qtype_u32) else {
        return -2;
    };
    if ptr.is_null() || byte_len == 0 {
        return -3;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, byte_len) };
    let mat = WeightMatrix::from_raw(qtype, bytes.to_vec(), rows as usize, cols as usize, repack_q4k != 0);
    with_state(|st| {
        let Some(store) = st.shards.get_mut(&store_id) else {
            return -1;
        };
        store.weights.insert(slot_id, mat);
        0
    })
}

#[no_mangle]
pub extern "C" fn wirp_shard_matvec(
    store_id: u32,
    slot_id: u32,
    x_ptr: *const f32,
    cols: u32,
    out_ptr: *mut f32,
    rows: u32,
) -> i32 {
    if x_ptr.is_null() || out_ptr.is_null() {
        return -3;
    }
    let x = unsafe { slice::from_raw_parts(x_ptr, cols as usize) };
    let out = unsafe { slice::from_raw_parts_mut(out_ptr, rows as usize) };

    with_state(|st| {
        let Some(store) = st.shards.get_mut(&store_id) else {
            return -1;
        };
        let Some(mat) = store.weights.get(&slot_id) else {
            return -2;
        };
        let c = cols as usize;
        if mat.needs_q8k() && c % QK_K == 0 {
            let nb = c / QK_K;
            if store.q8k_buf.len() < nb {
                store.q8k_buf.resize(nb, Q8KBlock::default());
            }
            quantize_row_q8_k(x, &mut store.q8k_buf[..nb]);
        }
        if mat.needs_q8_0() && c % QK8_0 == 0 {
            let nb = c / QK8_0;
            if store.q8_0_buf.len() < nb {
                store.q8_0_buf.resize(nb, Q8_0ActBlock::default());
            }
            quantize_row_q8_0(x, &mut store.q8_0_buf[..nb]);
        }
        mat.matvec(x, &store.q8k_buf, &store.q8_0_buf, out);
        0
    })
}

#[no_mangle]
pub extern "C" fn wirp_shard_store_destroy(store_id: u32) {
    with_state(|st| {
        st.shards.remove(&store_id);
    });
}
