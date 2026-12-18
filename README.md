# ⚡ WIRP — WebInferenceRapidProtocol

> **From-scratch JavaScript / TypeScript + Rust WASM SIMD128 + WebGPU inference engine** for loading and chatting with real **GGUF `Q4_K_M`** models directly in browsers — from WebGPU desktops down to 8-year-old phones without a dedicated GPU.

[![CI](https://github.com/klyce/WIRP/actions/workflows/ci.yml/badge.svg)](https://github.com/klyce/WIRP/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0ea5e9)](https://klyce.github.io/WIRP/)
[![License: MIT](https://img.shields.io/badge/License-MIT-14b8a6.svg)](LICENSE)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-135%20KB-654FF0?logo=webassembly&logoColor=white)](crates/wirp-wasm)
[![Zero Runtime Deps](https://img.shields.io/badge/runtime%20deps-0-10b981.svg)](package.json)

---

## Why WIRP?

Traditional browser GGUF runtimes (`wllama`) compile generic CPU-only `llama.cpp` via Emscripten (~2–4 MB `.wasm`, no WebGPU, high JS/FS memory overhead). WIRP is engineered from scratch for the web platform:

| Optimization | What WIRP Does | Impact |
| --- | --- | --- |
| **WebGPU Compute Backend** | Raw GGUF quantized bytes in GPU storage buffers; fused WGSL dequant-in-registers matvec shaders; 1 command submission/token | **3×–15×** faster than CPU WASM on WebGPU phones & iGPU PCs |
| **4-Row-Tiled WASM SIMD128** | Load-time `Q4_K` weight repacking + `Q8_K`/`Q8_0` integer `i32x4_dot_i16x8` + 4-row-tiled `Q6_K` (`lm_head`, `v_proj`, `down_proj`) | **3.7×** faster than scalar WASM on a single CPU thread |
| **Zero-Duplication Multi-Thread CPU** | Row-sharded Web Workers over `SharedArrayBuffer` + `Atomics` (1.0× total RAM, zero weight copies across cores) | Scales cleanly across CPU cores without OOMing mobile tabs |
| **FP16 KV Cache + Prefix Reuse** | Half-precision KV cache + multi-turn KV prefix reuse + skips `lm_head` on intermediate prompt prefill tokens | Cuts decode memory bandwidth 2× and speeds up multi-turn chat |
| **Zero-Double-Buffer HF + OPFS Loader** | Streams GGUFs to OPFS and slices one tensor at a time into WASM/GPU memory | Peak JS heap = 1 tensor (~10–40 MB); instant `<0.3s` warm loads |
| **118 KB Scalar Fallback** | Automatic fallback when WebGPU / SIMD128 / SAB are absent | Runs on 8-year-old mobile browsers out of the box |

---

## Verified Real-Model Benchmark (`Klyce-300M-Instruct-Q4_K_M.gguf`)

Tested end-to-end on [`klyce-ai/Klyce-300M-Instruct`](https://huggingface.co/klyce-ai/Klyce-300M-Instruct) (`Klyce-300M-Instruct-Q4_K_M.gguf`, 190.8 MB, 24 layers, `144 Q4_K + 25 Q6_K + 49 F32` tensors) in Node.js (CPU-only):

| Backend | Threads | Cold Load + Repack | Prefill Speed | Decode Speed | Output Parity |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`wasm-simd`** (SIMD128 + Q4_K Repack) | 1 | **0.22s – 0.24s** | **22.7 tok/s** | **18.0 tok/s** | Exact greedy match |
| **`wasm-scalar`** (Old-phone fallback) | 1 | **0.21s** | 5.9 tok/s | 4.9 tok/s | Exact greedy match |
| **`wasm-simd-mt`** (Browser Web Workers) | N cores | ~0.3s | Scales with cores | Scales with cores | Exact greedy match |
| **`webgpu`** (Browser WGSL Compute) | GPU | ~0.4s | GPU-accelerated | GPU-accelerated | Exact F32 math |

> Run this exact benchmark yourself with:
> ```bash
> node scripts/bench-gguf.mjs klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf
> ```

---

## Supported GGUF Formats & Model Families

- **Quantization Types:** `Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_1`, `Q4_0`, `Q8_0`, `F16`, `F32` (full coverage of real-world `Q4_K_M` files, including non-256-aligned hidden dimensions like 896/960).
- **Architectures:**
  - **Llama / Klyce / SmolLM2 / TinyLlama / Llama-3.2** (GQA, interleaved RoPE, SwiGLU, tied or untied embeddings)
  - **Qwen2 / Qwen2.5** (QKV attention biases + NeoX split-half RoPE + 151K vocab 2D WebGPU dispatch)
  - **Qwen3** (per-head QK-Norm + NeoX RoPE)
- **Built-in Tokenizers & Chat Templates:** Pure-TS GPT-2 byte-level BPE & SentencePiece (`▁` + `<0xXX>` byte fallback), streaming UTF-8 emoji decoder, and auto-detected ChatML / Llama-3 / Zephyr / Mistral templates.

---

## Quick Start

### 1. Library Usage

```ts
import { createWirpEngine } from 'wirp';

const engine = createWirpEngine();

// Accepts Hugging Face shorthand (`owner/repo:file.gguf`), `hf://...`, URL, File, Blob, or Uint8Array
await engine.loadModel(
  'klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf',
  {
    backend: 'auto', // webgpu -> wasm-simd-mt -> wasm-simd -> wasm-scalar
    useCache: true,  // persistent OPFS cache for instant reloads
    onProgress: (p) => console.log(`${p.phase}: ${Math.round(p.percent)}%`),
  },
);

const res = await engine.chat(
  [
    { role: 'system', content: 'You are a helpful, concise assistant.' },
    { role: 'user', content: 'What is the capital of France?' },
  ],
  {
    maxTokens: 128,
    temperature: 0.7,
    onToken: (piece) => process.stdout.write(piece),
  },
);

console.log(`\n${res.stats.decodeTokPerSec.toFixed(1)} tok/s on ${res.stats.deviceLabel}`);
```

### 2. Use in a Plain Static HTML Site (No Build Step)

WIRP works directly in any static HTML site (GitHub Pages, Netlify, Cloudflare Pages, or `python -m http.server`) with zero bundler or runtime dependencies.

#### Option A — Direct via jsDelivr CDN (zero download)

```html
<!doctype html>
<html>
  <body>
    <pre id="out">Loading model...</pre>
    <script type="module">
      import { createWirpEngine, detectCapabilities } from 'https://cdn.jsdelivr.net/gh/klyce/WIRP@main/dist/wirp.js';

      const out = document.getElementById('out');
      const caps = await detectCapabilities();
      const engine = createWirpEngine();

      await engine.loadModel(
        'klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf',
        {
          backend: 'auto', // WebGPU -> WASM SIMD -> WASM Scalar
          wasmUrl: `https://cdn.jsdelivr.net/gh/klyce/WIRP@main/dist/wasm/${caps.wasmSimd ? 'wirp_simd.wasm' : 'wirp_scalar.wasm'}`,
          onProgress: (p) => (out.textContent = `${p.phase}: ${Math.round(p.percent)}%`),
        },
      );

      out.textContent = '';
      await engine.chat(
        [{ role: 'user', content: 'Hello! Who are you?' }],
        { maxTokens: 128, onToken: (piece) => (out.textContent += piece) },
      );
    </script>
  </body>
</html>
```

#### Option B — Self-hosted (enables multi-thread CPU Web Workers)

Copy the prebuilt files directly from [`dist/`](dist/) in this repo (~358 KB total):

```text
your-site/
├── index.html
├── coi-sw.js                         # optional: from dist/coi-sw.js (enables multi-thread CPU on GitHub Pages)
└── vendor/wirp/
    ├── wirp.js                       # from dist/wirp.js
    ├── assets/wasm-worker-*.js       # from dist/assets/wasm-worker-*.js
    └── wasm/
        ├── wirp_simd.wasm            # from dist/wasm/wirp_simd.wasm
        └── wirp_scalar.wasm          # from dist/wasm/wirp_scalar.wasm
```

Then import `./vendor/wirp/wirp.js` in `index.html`:

```html
<!doctype html>
<html>
  <body>
    <pre id="out">Loading model...</pre>
    <script type="module">
      import { createWirpEngine, detectCapabilities } from './vendor/wirp/wirp.js';

      // Optional: unlock SharedArrayBuffer multi-threading on static hosts (GitHub Pages)
      if (!window.crossOriginIsolated && window.isSecureContext && 'serviceWorker' in navigator) {
        navigator.serviceWorker.register('./coi-sw.js').catch(() => {});
      }

      const out = document.getElementById('out');
      const caps = await detectCapabilities();
      const engine = createWirpEngine();

      await engine.loadModel(
        'klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf',
        {
          backend: 'auto', // WebGPU -> WASM SIMD Multi-Thread -> WASM SIMD -> WASM Scalar
          wasmUrl: `./vendor/wirp/wasm/${caps.wasmSimd ? 'wirp_simd.wasm' : 'wirp_scalar.wasm'}`,
          onProgress: (p) => (out.textContent = `${p.phase}: ${Math.round(p.percent)}%`),
        },
      );

      out.textContent = '';
      await engine.chat(
        [{ role: 'user', content: 'Hello! Who are you?' }],
        { maxTokens: 128, onToken: (piece) => (out.textContent += piece) },
      );
    </script>
  </body>
</html>
```

> **Note:** Static HTML must be served over `http://localhost` or `https://` (not `file://`), because browsers restrict ES modules, WebAssembly streaming, and OPFS on `file://` URLs.

### 3. Run the Interactive Browser Chat & Benchmark Studio

```bash
# Prerequisites: Node 20+, pnpm, and Rust (`rustup target add wasm32-unknown-unknown`)
pnpm install
pnpm run build:wasm
pnpm run dev
```

Open **`http://localhost:5173`** to chat, switch backends (`WebGPU`, `WASM SIMD Multi-Thread`, `WASM SIMD`, `WASM Scalar`), load Hugging Face presets (including **Klyce-300M-Instruct**, **SmolLM2-135M/360M**, **Qwen2.5-0.5B**, **Qwen3-0.6B**, **Llama-3.2-1B**) or drag-and-drop local `.gguf` files.

### 4. Deploy to GitHub Pages

This repository includes [`.github/workflows/pages.yml`](.github/workflows/pages.yml) and a built-in Cross-Origin Isolation Service Worker ([`public/coi-sw.js`](public/coi-sw.js)) so `SharedArrayBuffer` multi-threading works automatically on GitHub Pages:

1. Push this repo to GitHub (`main` branch).
2. In **Settings → Pages**, set **Source** to **GitHub Actions**.
3. Your live WIRP Chat & Benchmark Studio deploys automatically on every push to `main`.

---

## Development Scripts

| Script | Description |
| --- | --- |
| `pnpm run build:wasm` | Compiles `wirp_simd.wasm` (~135 KB) & `wirp_scalar.wasm` (~118 KB) from Rust |
| `pnpm run build` | Builds WASM + ESM library bundle (`dist/wirp.js`) + TypeScript `.d.ts` declarations |
| `pnpm run build:demo` | Builds the static browser demo into `dist-demo/` |
| `pnpm run dev` | Starts Vite dev server with COOP/COEP headers on `http://localhost:5173` |
| `pnpm run typecheck` | Runs strict `tsc --noEmit` |
| `pnpm run test` | Runs Vitest suite (GGUF parser, tokenizers, compiled WASM SIMD vs Scalar E2E) |
| `pnpm run bench <model>` | Runs the Node.js real-GGUF inference & speed benchmark |

## License

[MIT](LICENSE)
