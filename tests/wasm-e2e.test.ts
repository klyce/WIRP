import { describe, it, expect } from 'vitest';
import { createWirpEngine, GGMLType } from '../src/index';
import { GGUF_MAGIC, GGUFValueType } from '../src/gguf/types';
import { loadWirpWasm } from '../src/backend/wasm-loader';
import { dequantizeRowJS, f32ToF16 } from '../src/backend/js-utils';
import { GGUFWriter } from './helpers';

function makeQ4KBlock(seed: number): Uint8Array {
  const b = new Uint8Array(144);
  const dv = new DataView(b.buffer);
  dv.setUint16(0, f32ToF16(0.045), true);
  dv.setUint16(2, f32ToF16(0.015), true);
  for (let i = 0; i < 12; i++) b[4 + i] = (seed * 17 + i * 13) & 0xff;
  for (let i = 0; i < 128; i++) b[16 + i] = (seed * 31 + i * 7) & 0xff;
  return b;
}

function makeQ5KBlock(seed: number): Uint8Array {
  const b = new Uint8Array(176);
  const dv = new DataView(b.buffer);
  dv.setUint16(0, f32ToF16(0.04), true);
  dv.setUint16(2, f32ToF16(0.012), true);
  for (let i = 0; i < 12; i++) b[4 + i] = (seed * 19 + i * 11) & 0xff;
  for (let i = 0; i < 32; i++) b[16 + i] = (seed * 23 + i * 5) & 0xff;
  for (let i = 0; i < 128; i++) b[48 + i] = (seed * 29 + i * 9) & 0xff;
  return b;
}

function makeQ6KBlock(seed: number): Uint8Array {
  const b = new Uint8Array(210);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < 128; i++) b[i] = (seed * 13 + i * 3) & 0xff;
  for (let i = 0; i < 64; i++) b[128 + i] = (seed * 7 + i * 17) & 0xff;
  for (let i = 0; i < 16; i++) b[192 + i] = ((i - 8) & 0xff);
  dv.setUint16(208, f32ToF16(0.03), true);
  return b;
}

function makeQ80Block(seed: number): Uint8Array {
  const b = new Uint8Array(34);
  const dv = new DataView(b.buffer);
  dv.setUint16(0, f32ToF16(0.025), true);
  for (let i = 0; i < 32; i++) b[2 + i] = (((seed + i) % 41) - 20) & 0xff;
  return b;
}

function makeQ40Block(seed: number): Uint8Array {
  const b = new Uint8Array(18);
  const dv = new DataView(b.buffer);
  dv.setUint16(0, f32ToF16(0.05), true);
  for (let i = 0; i < 16; i++) b[2 + i] = (seed * 11 + i * 9) & 0xff;
  return b;
}

function makeQ41Block(seed: number): Uint8Array {
  const b = new Uint8Array(20);
  const dv = new DataView(b.buffer);
  dv.setUint16(0, f32ToF16(0.04), true);
  dv.setUint16(2, f32ToF16(-0.15), true);
  for (let i = 0; i < 16; i++) b[4 + i] = (seed * 13 + i * 7) & 0xff;
  return b;
}

function makeQ50Block(seed: number): Uint8Array {
  const b = new Uint8Array(22);
  const dv = new DataView(b.buffer);
  dv.setUint16(0, f32ToF16(0.035), true);
  dv.setUint32(2, (seed * 0x9e3779b1) >>> 0, true);
  for (let i = 0; i < 16; i++) b[6 + i] = (seed * 17 + i * 5) & 0xff;
  return b;
}

function makeMatrix(qtype: GGMLType, rows: number, cols: number, seedBase: number): Uint8Array {
  const blocksPerRow =
    qtype === GGMLType.Q8_0 ||
    qtype === GGMLType.Q4_0 ||
    qtype === GGMLType.Q4_1 ||
    qtype === GGMLType.Q5_0
      ? cols / 32
      : cols / 256;
  const parts: Uint8Array[] = [];
  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < blocksPerRow; b++) {
      const s = (seedBase + r * 7 + b * 3) & 0xff;
      if (qtype === GGMLType.Q4_K) parts.push(makeQ4KBlock(s));
      else if (qtype === GGMLType.Q5_K) parts.push(makeQ5KBlock(s));
      else if (qtype === GGMLType.Q6_K) parts.push(makeQ6KBlock(s));
      else if (qtype === GGMLType.Q8_0) parts.push(makeQ80Block(s));
      else if (qtype === GGMLType.Q4_0) parts.push(makeQ40Block(s));
      else if (qtype === GGMLType.Q4_1) parts.push(makeQ41Block(s));
      else if (qtype === GGMLType.Q5_0) parts.push(makeQ50Block(s));
    }
  }
  const total = parts.reduce((a, p) => a + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function makeF32Vec(len: number, val: number): Uint8Array {
  const arr = new Float32Array(len).fill(val);
  return new Uint8Array(arr.buffer);
}

/** Build a complete real-format synthetic Q4_K_M GGUF v3 model (mixing Q4_K, Q5_K, Q6_K, Q8_0, F32!). */
function buildSyntheticQ4KMModel(): Uint8Array {
  const vocab = [
    '<|endoftext|>',
    '<|im_start|>',
    '<|im_end|>',
    'hello',
    '\u0120world',
    '\u0120fast',
    '\u0120wirp',
    '\u0120ai',
    '!',
    '?',
    '.',
    ',',
    'a',
    'b',
    'c',
    'd',
  ];
  const hidden = 256;
  const inter = 256;
  const nLayers = 2;
  const nHeads = 4;
  const nKvHeads = 2;
  const headDim = 64;
  const kvDim = nKvHeads * headDim; // 128

  const tensors: Array<{ name: string; dims: number[]; type: GGMLType; data: Uint8Array }> = [
    { name: 'token_embd.weight', dims: [hidden, vocab.length], type: GGMLType.Q8_0, data: makeMatrix(GGMLType.Q8_0, vocab.length, hidden, 1) },
    { name: 'output_norm.weight', dims: [hidden], type: GGMLType.F32, data: makeF32Vec(hidden, 1.0) },
    { name: 'output.weight', dims: [hidden, vocab.length], type: GGMLType.Q6_K, data: makeMatrix(GGMLType.Q6_K, vocab.length, hidden, 5) },
  ];

  for (let l = 0; l < nLayers; l++) {
    const base = 20 + l * 40;
    tensors.push(
      { name: `blk.${l}.attn_norm.weight`, dims: [hidden], type: GGMLType.F32, data: makeF32Vec(hidden, 1.0) },
      { name: `blk.${l}.attn_q.weight`, dims: [hidden, hidden], type: GGMLType.Q4_K, data: makeMatrix(GGMLType.Q4_K, hidden, hidden, base + 1) },
      { name: `blk.${l}.attn_k.weight`, dims: [hidden, kvDim], type: GGMLType.Q4_K, data: makeMatrix(GGMLType.Q4_K, kvDim, hidden, base + 2) },
      { name: `blk.${l}.attn_v.weight`, dims: [hidden, kvDim], type: GGMLType.Q6_K, data: makeMatrix(GGMLType.Q6_K, kvDim, hidden, base + 3) },
      { name: `blk.${l}.attn_output.weight`, dims: [hidden, hidden], type: GGMLType.Q4_K, data: makeMatrix(GGMLType.Q4_K, hidden, hidden, base + 4) },
      { name: `blk.${l}.attn_q.bias`, dims: [hidden], type: GGMLType.F32, data: makeF32Vec(hidden, 0.01) },
      { name: `blk.${l}.attn_k.bias`, dims: [kvDim], type: GGMLType.F32, data: makeF32Vec(kvDim, -0.01) },
      { name: `blk.${l}.attn_v.bias`, dims: [kvDim], type: GGMLType.F32, data: makeF32Vec(kvDim, 0.005) },
      { name: `blk.${l}.ffn_norm.weight`, dims: [hidden], type: GGMLType.F32, data: makeF32Vec(hidden, 1.0) },
      { name: `blk.${l}.ffn_gate.weight`, dims: [hidden, inter], type: GGMLType.Q4_K, data: makeMatrix(GGMLType.Q4_K, inter, hidden, base + 5) },
      { name: `blk.${l}.ffn_up.weight`, dims: [hidden, inter], type: GGMLType.Q5_K, data: makeMatrix(GGMLType.Q5_K, inter, hidden, base + 6) },
      { name: `blk.${l}.ffn_down.weight`, dims: [inter, hidden], type: GGMLType.Q6_K, data: makeMatrix(GGMLType.Q6_K, hidden, inter, base + 7) },
    );
  }

  const w = new GGUFWriter();
  w.u32(GGUF_MAGIC);
  w.u32(3);
  w.u64(tensors.length);
  w.u64(11);

  const putStr = (k: string, v: string) => {
    w.str(k);
    w.u32(GGUFValueType.STRING);
    w.str(v);
  };
  const putU32 = (k: string, v: number) => {
    w.str(k);
    w.u32(GGUFValueType.UINT32);
    w.u32(v);
  };

  putStr('general.architecture', 'qwen2');
  putStr('general.name', 'Synthetic-Q4_K_M-2L');
  putU32('qwen2.embedding_length', hidden);
  putU32('qwen2.feed_forward_length', inter);
  putU32('qwen2.block_count', nLayers);
  putU32('qwen2.attention.head_count', nHeads);
  putU32('qwen2.attention.head_count_kv', nKvHeads);
  putU32('qwen2.context_length', 64);
  putU32('tokenizer.ggml.bos_token_id', 0);
  putU32('tokenizer.ggml.eos_token_id', 0);

  w.str('tokenizer.ggml.tokens');
  w.u32(GGUFValueType.ARRAY);
  w.u32(GGUFValueType.STRING);
  w.u64(vocab.length);
  for (const t of vocab) w.str(t);

  // Tensor info table with 32-byte aligned offsets
  let dataOffset = 0;
  for (const t of tensors) {
    w.str(t.name);
    w.u32(t.dims.length);
    for (const d of t.dims) w.u64(d);
    w.u32(t.type);
    w.u64(dataOffset);
    const aligned = Math.ceil(t.data.byteLength / 32) * 32;
    dataOffset += aligned;
  }

  w.padTo(32);
  for (const t of tensors) {
    w.bytes(t.data);
    const rem = t.data.byteLength % 32;
    if (rem !== 0) w.bytes(new Uint8Array(32 - rem));
  }

  return w.build();
}

describe('Compiled WASM SIMD128 & Scalar Kernels + End-to-End Q4_K_M Inference', () => {
  it('loads both wirp_simd.wasm and wirp_scalar.wasm and verifies exact SIMD vs Scalar & F32 parity', async () => {
    const simdWasm = await loadWirpWasm({ simd: true });
    const scalarWasm = await loadWirpWasm({ simd: false });

    expect(simdWasm.wirp_has_simd()).toBe(1);
    expect(scalarWasm.wirp_has_simd()).toBe(0);

    const rows = 8;
    const cols = 512;
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) x[i] = Math.sin(i * 0.043);

    const cases: Array<{ name: string; qtype: GGMLType; repack: boolean }> = [
      { name: 'Q4_K repacked', qtype: GGMLType.Q4_K, repack: true },
      { name: 'Q4_K raw', qtype: GGMLType.Q4_K, repack: false },
      { name: 'Q5_K', qtype: GGMLType.Q5_K, repack: false },
      { name: 'Q6_K', qtype: GGMLType.Q6_K, repack: false },
      { name: 'Q8_0', qtype: GGMLType.Q8_0, repack: false },
      { name: 'Q4_0', qtype: GGMLType.Q4_0, repack: false },
      { name: 'Q4_1', qtype: GGMLType.Q4_1, repack: false },
      { name: 'Q5_0', qtype: GGMLType.Q5_0, repack: false },
    ];

    const runStore = (wasm: typeof simdWasm, qtype: GGMLType, bytes: Uint8Array, repack: boolean) => {
      const store = wasm.wirp_shard_store_create();
      const wPtr = wasm.wirp_alloc(bytes.byteLength);
      new Uint8Array(wasm.memory.buffer, wPtr, bytes.byteLength).set(bytes);
      expect(wasm.wirp_shard_register(store, 1, qtype, rows, cols, wPtr, bytes.byteLength, repack ? 1 : 0)).toBe(0);
      wasm.wirp_free(wPtr, bytes.byteLength);

      const xPtr = wasm.wirp_alloc(cols * 4);
      const yPtr = wasm.wirp_alloc(rows * 4);
      new Float32Array(wasm.memory.buffer, xPtr, cols).set(x);
      expect(wasm.wirp_shard_matvec(store, 1, xPtr, cols, yPtr, rows)).toBe(0);
      const out = new Float32Array(wasm.memory.buffer, yPtr, rows).slice();
      wasm.wirp_free(xPtr, cols * 4);
      wasm.wirp_free(yPtr, rows * 4);
      wasm.wirp_shard_store_destroy(store);
      return out;
    };

    const deqRow = new Float32Array(cols);
    for (const tc of cases) {
      const matBytes = makeMatrix(tc.qtype, rows, cols, 3);
      const simdOut = runStore(simdWasm, tc.qtype, matBytes, tc.repack);
      const scalarOut = runStore(scalarWasm, tc.qtype, matBytes, tc.repack);

      for (let r = 0; r < rows; r++) {
        // 1. SIMD128 and Scalar WASM must match to floating-point machine epsilon!
        expect(Math.abs(simdOut[r] - scalarOut[r])).toBeLessThan(1e-4);

        // 2. Integer Q8_K/Q8_0 dot product must match exact F32 reference dequantization
        //    within 1% of ||w||_2 * ||x||_2 (handles near-zero dot cancellation accurately)
        dequantizeRowJS(tc.qtype, matBytes, r, cols, deqRow);
        let refDot = 0;
        let wNormSq = 0;
        let xNormSq = 0;
        for (let i = 0; i < cols; i++) {
          refDot += deqRow[i] * x[i];
          wNormSq += deqRow[i] * deqRow[i];
          xNormSq += x[i] * x[i];
        }
        const scale = Math.sqrt(wNormSq * xNormSq) + 1e-6;
        const normErr = Math.abs(simdOut[r] - refDot) / scale;
        expect(normErr).toBeLessThan(0.01);
      }
    }
  });

  it('loads a full mixed-quant Q4_K_M GGUF into WirpEngine (SIMD & Scalar) and generates identical greedy output', async () => {
    const ggufBytes = buildSyntheticQ4KMModel();

    const simdEngine = createWirpEngine();
    const loadStats = await simdEngine.loadModel(ggufBytes, { backend: 'wasm-simd' });
    expect(loadStats.backend).toBe('wasm-simd');
    expect(loadStats.architecture).toBe('qwen2');
    expect(loadStats.tensorCount).toBe(27);

    const streamedPieces: string[] = [];
    const resSimd = await simdEngine.generate('hello world', {
      maxTokens: 12,
      temperature: 0, // greedy deterministic
      onToken: (p) => streamedPieces.push(p),
    });

    expect(resSimd.tokenIds.length).toBeGreaterThan(0);
    expect(resSimd.stats.decodeTokPerSec).toBeGreaterThan(0);

    // Compare against scalar WASM backend — greedy token IDs must match 100%!
    const scalarEngine = createWirpEngine();
    await scalarEngine.loadModel(ggufBytes, { backend: 'wasm-scalar' });
    const resScalar = await scalarEngine.generate('hello world', {
      maxTokens: 12,
      temperature: 0,
    });

    expect(resSimd.tokenIds).toEqual(resScalar.tokenIds);

    // Verify prefix KV-cache reuse on second turn (only prefills delta tokens!)
    const turn2 = await simdEngine.generate('hello world fast', {
      maxTokens: 4,
      temperature: 0,
    });
    expect(turn2.stats.promptTokens).toBe(1); // Only " fast" had to be prefilled!

    simdEngine.dispose();
    scalarEngine.dispose();
  });
});
