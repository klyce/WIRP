/**
 * Exact GGML JS helpers shared by WebGPU host-side embedding lookup,
 * multi-thread coordinator, and standalone testing.
 */

import { GGML_BLOCK_SIZE, GGML_TYPE_SIZE, GGMLType } from '../gguf/types';
import { SamplingParams } from './types';

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

export function f16ToF32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x03ff;

  let bits: number;
  if (exp === 0) {
    if (mant === 0) {
      bits = sign;
    } else {
      let m = mant;
      let e = 127 - 14;
      while ((m & 0x0400) === 0) {
        m <<= 1;
        e -= 1;
      }
      m &= 0x03ff;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp === 31) {
    bits = sign | 0x7f800000 | (mant << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (mant << 13);
  }
  u32View[0] = bits >>> 0;
  return f32View[0];
}

export function f32ToF16(v: number): number {
  f32View[0] = v;
  const bits = u32View[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  const mant = bits & 0x007fffff;

  if (((bits >>> 23) & 0xff) === 0xff) {
    return mant !== 0 ? sign | 0x7e00 | (mant >>> 13) : sign | 0x7c00;
  }
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((m >>> 13) + ((m >>> 12) & 1));
  }
  const rounded = mant + 0x00000fff + ((mant >>> 13) & 1);
  if (rounded & 0x00800000) {
    const e = exp + 1;
    return e >= 31 ? sign | 0x7c00 : sign | (e << 10);
  }
  return sign | (exp << 10) | (rounded >>> 13);
}

function readF16(bytes: Uint8Array, off: number): number {
  return f16ToF32(bytes[off] | (bytes[off + 1] << 8));
}

function getScaleMinK4(j: number, bytes: Uint8Array, scalesOff: number): [number, number] {
  if (j < 4) {
    return [bytes[scalesOff + j] & 63, bytes[scalesOff + j + 4] & 63];
  }
  const hi = bytes[scalesOff + j + 4];
  const sc = (hi & 0x0f) | ((bytes[scalesOff + j - 4] >> 6) << 4);
  const mn = (hi >> 4) | ((bytes[scalesOff + j] >> 6) << 4);
  return [sc, mn];
}

export function decode1dF32JS(qtype: GGMLType, bytes: Uint8Array, len: number): Float32Array {
  const out = new Float32Array(len);
  if (qtype === GGMLType.F32) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < len; i++) out[i] = dv.getFloat32(i * 4, true);
    return out;
  }
  if (qtype === GGMLType.F16) {
    for (let i = 0; i < len; i++) out[i] = readF16(bytes, i * 2);
    return out;
  }
  dequantizeRowJS(qtype, bytes, 0, len, out);
  return out;
}

/**
 * Dequantize row `rowIdx` of length `cols` from raw GGUF bytes into `out`.
 */
export function dequantizeRowJS(
  qtype: GGMLType,
  raw: Uint8Array,
  rowIdx: number,
  cols: number,
  out: Float32Array,
): void {
  const bs = GGML_BLOCK_SIZE[qtype];
  const ts = GGML_TYPE_SIZE[qtype];
  const rowBytes = (cols / bs) * ts;
  const base = rowIdx * rowBytes;

  switch (qtype) {
    case GGMLType.F32: {
      const dv = new DataView(raw.buffer, raw.byteOffset + base, rowBytes);
      for (let i = 0; i < cols; i++) out[i] = dv.getFloat32(i * 4, true);
      return;
    }
    case GGMLType.F16: {
      for (let i = 0; i < cols; i++) out[i] = readF16(raw, base + i * 2);
      return;
    }
    case GGMLType.Q4_0: {
      const nb = cols / 32;
      for (let b = 0; b < nb; b++) {
        const off = base + b * 18;
        const d = readF16(raw, off);
        const dst = b * 32;
        for (let j = 0; j < 16; j++) {
          const v = raw[off + 2 + j];
          out[dst + j] = ((v & 0x0f) - 8) * d;
          out[dst + j + 16] = ((v >> 4) - 8) * d;
        }
      }
      return;
    }
    case GGMLType.Q4_1: {
      const nb = cols / 32;
      for (let b = 0; b < nb; b++) {
        const off = base + b * 20;
        const d = readF16(raw, off);
        const m = readF16(raw, off + 2);
        const dst = b * 32;
        for (let j = 0; j < 16; j++) {
          const v = raw[off + 4 + j];
          out[dst + j] = (v & 0x0f) * d + m;
          out[dst + j + 16] = (v >> 4) * d + m;
        }
      }
      return;
    }
    case GGMLType.Q5_0: {
      const nb = cols / 32;
      for (let b = 0; b < nb; b++) {
        const off = base + b * 22;
        const d = readF16(raw, off);
        const qh =
          (raw[off + 2] |
            (raw[off + 3] << 8) |
            (raw[off + 4] << 16) |
            (raw[off + 5] << 24)) >>>
          0;
        const dst = b * 32;
        for (let j = 0; j < 16; j++) {
          const v = raw[off + 6 + j];
          const xh0 = ((qh >>> j) & 1) << 4;
          const xh1 = ((qh >>> (j + 16)) & 1) << 4;
          out[dst + j] = (((v & 0x0f) | xh0) - 16) * d;
          out[dst + j + 16] = (((v >> 4) | xh1) - 16) * d;
        }
      }
      return;
    }
    case GGMLType.Q8_0: {
      const nb = cols / 32;
      for (let b = 0; b < nb; b++) {
        const off = base + b * 34;
        const d = readF16(raw, off);
        const dst = b * 32;
        for (let j = 0; j < 32; j++) {
          const q = raw[off + 2 + j];
          out[dst + j] = (q >= 128 ? q - 256 : q) * d;
        }
      }
      return;
    }
    case GGMLType.Q4_K: {
      const nb = cols / 256;
      for (let b = 0; b < nb; b++) {
        const blk = base + b * 144;
        const d = readF16(raw, blk);
        const dmin = readF16(raw, blk + 2);
        const scalesOff = blk + 4;
        const qsOff = blk + 16;
        const dst = b * 256;

        for (let c = 0; c < 4; c++) {
          const [sc1, m1] = getScaleMinK4(c * 2, raw, scalesOff);
          const [sc2, m2] = getScaleMinK4(c * 2 + 1, raw, scalesOff);
          const d1 = d * sc1;
          const min1 = dmin * m1;
          const d2 = d * sc2;
          const min2 = dmin * m2;
          const qo = qsOff + c * 32;
          const yo = dst + c * 64;
          for (let l = 0; l < 32; l++) {
            const byte = raw[qo + l];
            out[yo + l] = d1 * (byte & 0x0f) - min1;
            out[yo + 32 + l] = d2 * (byte >> 4) - min2;
          }
        }
      }
      return;
    }
    case GGMLType.Q5_K: {
      const nb = cols / 256;
      for (let b = 0; b < nb; b++) {
        const blk = base + b * 176;
        const d = readF16(raw, blk);
        const dmin = readF16(raw, blk + 2);
        const scalesOff = blk + 4;
        const qhOff = blk + 16;
        const qsOff = blk + 48;
        const dst = b * 256;

        for (let c = 0; c < 4; c++) {
          const [sc1, m1] = getScaleMinK4(c * 2, raw, scalesOff);
          const [sc2, m2] = getScaleMinK4(c * 2 + 1, raw, scalesOff);
          const d1 = d * sc1;
          const min1 = dmin * m1;
          const d2 = d * sc2;
          const min2 = dmin * m2;
          const u1 = 1 << (c * 2);
          const u2 = 1 << (c * 2 + 1);
          const qo = qsOff + c * 32;
          const yo = dst + c * 64;
          for (let l = 0; l < 32; l++) {
            const byte = raw[qo + l];
            const qh = raw[qhOff + l];
            out[yo + l] = d1 * ((byte & 0x0f) + (qh & u1 ? 16 : 0)) - min1;
            out[yo + 32 + l] = d2 * ((byte >> 4) + (qh & u2 ? 16 : 0)) - min2;
          }
        }
      }
      return;
    }
    case GGMLType.Q6_K: {
      const nb = cols / 256;
      for (let b = 0; b < nb; b++) {
        const blk = base + b * 210;
        const d = readF16(raw, blk + 208);
        const dst = b * 256;
        for (let half = 0; half < 2; half++) {
          const qlOff = blk + half * 64;
          const qhOff = blk + 128 + half * 32;
          const scOff = blk + 192 + half * 8;
          const yo = dst + half * 128;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4;
            const ql0 = raw[qlOff + l];
            const ql1 = raw[qlOff + l + 32];
            const qhv = raw[qhOff + l];
            const q1 = ((ql0 & 0x0f) | (((qhv >> 0) & 3) << 4)) - 32;
            const q2 = ((ql1 & 0x0f) | (((qhv >> 2) & 3) << 4)) - 32;
            const q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32;
            const q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32;

            const s0 = raw[scOff + is + 0];
            const s2 = raw[scOff + is + 2];
            const s4 = raw[scOff + is + 4];
            const s6 = raw[scOff + is + 6];
            out[yo + l] = d * (s0 >= 128 ? s0 - 256 : s0) * q1;
            out[yo + l + 32] = d * (s2 >= 128 ? s2 - 256 : s2) * q2;
            out[yo + l + 64] = d * (s4 >= 128 ? s4 - 256 : s4) * q3;
            out[yo + l + 96] = d * (s6 >= 128 ? s6 - 256 : s6) * q4;
          }
        }
      }
      return;
    }
    default:
      throw new Error(`Unsupported GGML type in dequantizeRowJS: ${qtype}`);
  }
}

export function sampleLogitsJS(
  logitsIn: Float32Array,
  params: SamplingParams,
  recentTokens: number[],
  rngSeed: bigint,
): { token: number; nextSeed: bigint } {
  const n = logitsIn.length;
  const logits = new Float32Array(logitsIn);

  if (params.repeatPenalty && params.repeatPenalty !== 1.0 && recentTokens.length > 0) {
    const p = params.repeatPenalty;
    for (const tok of recentTokens) {
      if (tok >= 0 && tok < n) {
        logits[tok] = logits[tok] > 0 ? logits[tok] / p : logits[tok] * p;
      }
    }
  }

  // Greedy path
  if (params.temperature <= 1e-6 || params.topK === 1) {
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < n; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestIdx = i;
      }
    }
    return { token: bestIdx, nextSeed: rngSeed };
  }

  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }

  const cutoff = maxLogit - 20.0 * params.temperature;
  const candidates: Array<{ id: number; val: number }> = [];
  for (let i = 0; i < n; i++) {
    if (logits[i] >= cutoff) {
      candidates.push({ id: i, val: logits[i] });
    }
  }
  candidates.sort((a, b) => b.val - a.val);

  const k = params.topK > 0 ? Math.min(params.topK, candidates.length) : Math.min(256, candidates.length);
  candidates.length = Math.max(1, k);

  const invTemp = 1.0 / params.temperature;
  const topVal = candidates[0].val;
  let sumProb = 0;
  for (const c of candidates) {
    c.val = Math.exp((c.val - topVal) * invTemp);
    sumProb += c.val;
  }
  for (const c of candidates) c.val /= sumProb;

  if (params.minP > 0 && params.minP < 1) {
    const thresh = candidates[0].val * params.minP;
    let keep = 1;
    while (keep < candidates.length && candidates[keep].val >= thresh) keep++;
    candidates.length = keep;
  }

  if (params.topP > 0 && params.topP < 1) {
    let cum = 0;
    let keep = 0;
    for (let i = 0; i < candidates.length; i++) {
      cum += candidates[i].val;
      keep = i + 1;
      if (cum >= params.topP) break;
    }
    candidates.length = Math.max(1, keep);
  }

  // xorshift64*
  let x = rngSeed === 0n ? 0x9e3779b97f4a7c15n : rngSeed;
  x ^= x >> 12n;
  x ^= (x << 25n) & 0xffffffffffffffffn;
  x ^= x >> 27n;
  const mul = (x * 0x2545f4914f6cdd1dn) & 0xffffffffffffffffn;
  const r01 = Number(mul >> 40n) / (1 << 24);

  let total = 0;
  for (const c of candidates) total += c.val;
  const target = r01 * total;
  let cdf = 0;
  for (const c of candidates) {
    cdf += c.val;
    if (target <= cdf) {
      return { token: c.id, nextSeed: x };
    }
  }
  return { token: candidates[candidates.length - 1].id, nextSeed: x };
}
