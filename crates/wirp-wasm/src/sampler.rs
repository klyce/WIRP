//! Fast token sampler: greedy, temperature, repetition penalty, top-k, top-p, min-p.

pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
}

/// Deterministic xorshift64* PRNG returning uniform f32 in [0, 1).
#[inline]
fn next_f32(state: &mut u64) -> f32 {
    let mut x = if *state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Sample next token ID from `logits` (mutated in-place for repetition penalty).
pub fn sample_token(
    logits: &mut [f32],
    cfg: &SamplerConfig,
    recent_tokens: &[u32],
    rng_state: &mut u64,
) -> u32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }

    // 1. Apply repetition penalty
    if cfg.repeat_penalty != 1.0 && cfg.repeat_penalty > 0.0 && !recent_tokens.is_empty() {
        for &tok in recent_tokens {
            let idx = tok as usize;
            if idx < n {
                let v = logits[idx];
                logits[idx] = if v > 0.0 {
                    v / cfg.repeat_penalty
                } else {
                    v * cfg.repeat_penalty
                };
            }
        }
    }

    // 2. Greedy decoding fast path
    if cfg.temperature <= 1e-6 || cfg.top_k == 1 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    // 3. Find max logit for numerical stability and min_p threshold
    let inv_temp = 1.0f32 / cfg.temperature;
    let mut max_logit = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_logit {
            max_logit = v;
        }
    }

    // 4. Collect candidates (keep top_k if requested; cap candidate pool for speed on 151k vocabs)
    let k = if cfg.top_k > 0 && cfg.top_k < n {
        cfg.top_k
    } else {
        n.min(256)
    };

    // Min-heap-like partial selection via threshold when vocab is huge
    let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(k + 16);
    if k < n {
        // Fast pre-filter: anything > 20 temperature units below max has prob < 2e-9
        let cutoff = max_logit - 20.0 * cfg.temperature;
        for (i, &v) in logits.iter().enumerate() {
            if v >= cutoff {
                candidates.push((i as u32, v));
            }
        }
        if candidates.is_empty() {
            candidates.push((0, logits[0]));
        }
        if candidates.len() > k {
            candidates.select_nth_unstable_by(k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal)
            });
            candidates.truncate(k);
        }
    } else {
        for (i, &v) in logits.iter().enumerate() {
            candidates.push((i as u32, v));
        }
    }

    // Sort descending by logit
    candidates.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal)
    });

    // 5. Softmax over candidates
    let top_logit = candidates[0].1;
    let mut sum_prob = 0.0f32;
    for c in candidates.iter_mut() {
        let p = ((c.1 - top_logit) * inv_temp).exp();
        c.1 = p;
        sum_prob += p;
    }
    if sum_prob <= 0.0 || !sum_prob.is_finite() {
        return candidates[0].0;
    }
    for c in candidates.iter_mut() {
        c.1 /= sum_prob;
    }

    // 6. Min-P filter
    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let thresh = candidates[0].1 * cfg.min_p;
        let keep = candidates
            .iter()
            .position(|c| c.1 < thresh)
            .unwrap_or(candidates.len())
            .max(1);
        candidates.truncate(keep);
    }

    // 7. Top-P (nucleus) filter
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = candidates.len();
        for (i, c) in candidates.iter().enumerate() {
            cum += c.1;
            if cum >= cfg.top_p {
                keep = i + 1;
                break;
            }
        }
        candidates.truncate(keep.max(1));
    }

    // 8. Renormalize and draw random sample
    let total: f32 = candidates.iter().map(|c| c.1).sum();
    let r = next_f32(rng_state) * total;
    let mut cdf = 0.0f32;
    for c in &candidates {
        cdf += c.1;
        if r <= cdf {
            return c.0;
        }
    }
    candidates.last().map(|c| c.0).unwrap_or(0)
}
