# Contributing to WIRP

Thanks for your interest in contributing to **WIRP (WebInferenceRapidProtocol)**!

## Prerequisites
- **Node.js** 20+ and **pnpm** 9+
- **Rust** (stable) with the `wasm32-unknown-unknown` target:
  ```bash
  rustup target add wasm32-unknown-unknown
  ```

## Local Development

```bash
# Install JS dependencies
pnpm install

# Compile both wirp_simd.wasm and wirp_scalar.wasm
pnpm run build:wasm

# Launch the interactive browser Chat & Benchmark Studio (with COOP/COEP headers)
pnpm run dev
```

## Testing & Verification

```bash
# Typecheck + Vitest (tests GGUF v3 parser, tokenizers, and compiled SIMD vs Scalar WASM kernels)
pnpm run typecheck
pnpm run test:js

# Build production npm library + browser demo
pnpm run build
pnpm run build:demo

# Run a real GGUF smoke test & benchmark on Node.js
node scripts/bench-gguf.mjs path/to/model-Q4_K_M.gguf --tokens 64
```

## Architecture Map
- `crates/wirp-wasm/src/quant.rs` — Bit-exact GGML quant layouts (`Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_1`, `Q4_0`, `Q8_0`, `F16`, `F32`) and load-time `Q4_K` repacking.
- `crates/wirp-wasm/src/simd_kernels.rs` — 4-row-tiled WASM `simd128` (`i32x4_dot_i16x8`) and scalar fallback matvec kernels.
- `crates/wirp-wasm/src/model.rs` — Llama / Qwen2 / Qwen3 transformer forward pass and FP16 KV cache.
- `src/backend/webgpu/` — GPU-resident WGSL compute shaders and single-submission forward pass.
- `src/backend/wasm-mt.ts` + `wasm-worker.ts` — Row-sharded multi-core Web Worker pool over `SharedArrayBuffer`.
- `src/gguf/` & `src/tokenizer/` — Streaming GGUF v2/v3 parser, OPFS cache, GPT-2 BPE & SentencePiece tokenizers.

## Pull Request Checklist
1. Keep zero runtime npm dependencies in `package.json`.
2. Ensure `wirp_simd.wasm` and `wirp_scalar.wasm` stay bit-parity verified in `tests/wasm-e2e.test.ts`.
3. Run `pnpm run build:wasm && pnpm run typecheck && pnpm run test:js && pnpm run build` before opening a PR.
