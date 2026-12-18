var C = /* @__PURE__ */ ((a) => (a[a.UINT8 = 0] = "UINT8", a[a.INT8 = 1] = "INT8", a[a.UINT16 = 2] = "UINT16", a[a.INT16 = 3] = "INT16", a[a.UINT32 = 4] = "UINT32", a[a.INT32 = 5] = "INT32", a[a.FLOAT32 = 6] = "FLOAT32", a[a.BOOL = 7] = "BOOL", a[a.STRING = 8] = "STRING", a[a.ARRAY = 9] = "ARRAY", a[a.UINT64 = 10] = "UINT64", a[a.INT64 = 11] = "INT64", a[a.FLOAT64 = 12] = "FLOAT64", a))(C || {}), U = /* @__PURE__ */ ((a) => (a[a.F32 = 0] = "F32", a[a.F16 = 1] = "F16", a[a.Q4_0 = 2] = "Q4_0", a[a.Q4_1 = 3] = "Q4_1", a[a.Q5_0 = 6] = "Q5_0", a[a.Q5_1 = 7] = "Q5_1", a[a.Q8_0 = 8] = "Q8_0", a[a.Q8_1 = 9] = "Q8_1", a[a.Q2_K = 10] = "Q2_K", a[a.Q3_K = 11] = "Q3_K", a[a.Q4_K = 12] = "Q4_K", a[a.Q5_K = 13] = "Q5_K", a[a.Q6_K = 14] = "Q6_K", a[a.Q8_K = 15] = "Q8_K", a[a.BF16 = 30] = "BF16", a))(U || {});
const Z = {
  0: 1,
  1: 1,
  30: 1,
  2: 32,
  3: 32,
  6: 32,
  7: 32,
  8: 32,
  9: 32,
  10: 256,
  11: 256,
  12: 256,
  13: 256,
  14: 256,
  15: 256
}, ee = {
  0: 4,
  1: 2,
  30: 2,
  2: 18,
  3: 20,
  6: 22,
  7: 24,
  8: 34,
  9: 36,
  10: 84,
  11: 110,
  12: 144,
  13: 176,
  14: 210,
  15: 292
}, xe = /* @__PURE__ */ new Set([
  0,
  1,
  2,
  3,
  6,
  8,
  12,
  13,
  14
  /* Q6_K */
]);
function ue(a) {
  return U[a] ?? `UNKNOWN(${a})`;
}
function Se(a, e) {
  const s = Z[a], r = ee[a];
  if (!s || !r)
    throw new Error(`Unsupported GGML quantization type: ${ue(a)}`);
  let t = 1;
  for (const i of e) t *= i;
  return Math.ceil(t / s) * r;
}
var v = /* @__PURE__ */ ((a) => (a[a.TokenEmbd = 0] = "TokenEmbd", a[a.OutputNorm = 1] = "OutputNorm", a[a.OutputHead = 2] = "OutputHead", a[a.AttnNorm = 10] = "AttnNorm", a[a.AttnQ = 11] = "AttnQ", a[a.AttnK = 12] = "AttnK", a[a.AttnV = 13] = "AttnV", a[a.AttnO = 14] = "AttnO", a[a.AttnQBias = 15] = "AttnQBias", a[a.AttnKBias = 16] = "AttnKBias", a[a.AttnVBias = 17] = "AttnVBias", a[a.AttnQNorm = 18] = "AttnQNorm", a[a.AttnKNorm = 19] = "AttnKNorm", a[a.FfnNorm = 20] = "FfnNorm", a[a.FfnGate = 21] = "FfnGate", a[a.FfnUp = 22] = "FfnUp", a[a.FfnDown = 23] = "FfnDown", a))(v || {});
const Be = new TextDecoder("utf-8");
class de extends Error {
  constructor(e) {
    super(`GGUF header truncated; need at least ${e} bytes`), this.minBytesNeeded = e, this.name = "IncompleteHeaderError";
  }
}
class Ae {
  view;
  bytes;
  offset = 0;
  constructor(e) {
    e instanceof Uint8Array ? (this.bytes = e, this.view = new DataView(e.buffer, e.byteOffset, e.byteLength)) : (this.bytes = new Uint8Array(e), this.view = new DataView(e));
  }
  ensure(e) {
    if (this.offset + e > this.bytes.byteLength)
      throw new de(this.offset + e);
  }
  readU8() {
    this.ensure(1);
    const e = this.view.getUint8(this.offset);
    return this.offset += 1, e;
  }
  readI8() {
    this.ensure(1);
    const e = this.view.getInt8(this.offset);
    return this.offset += 1, e;
  }
  readU16() {
    this.ensure(2);
    const e = this.view.getUint16(this.offset, !0);
    return this.offset += 2, e;
  }
  readI16() {
    this.ensure(2);
    const e = this.view.getInt16(this.offset, !0);
    return this.offset += 2, e;
  }
  readU32() {
    this.ensure(4);
    const e = this.view.getUint32(this.offset, !0);
    return this.offset += 4, e;
  }
  readI32() {
    this.ensure(4);
    const e = this.view.getInt32(this.offset, !0);
    return this.offset += 4, e;
  }
  readF32() {
    this.ensure(4);
    const e = this.view.getFloat32(this.offset, !0);
    return this.offset += 4, e;
  }
  readF64() {
    this.ensure(8);
    const e = this.view.getFloat64(this.offset, !0);
    return this.offset += 8, e;
  }
  readU64() {
    this.ensure(8);
    const e = this.view.getUint32(this.offset, !0), s = this.view.getUint32(this.offset + 4, !0);
    return this.offset += 8, s * 4294967296 + e;
  }
  readI64() {
    this.ensure(8);
    const e = this.view.getBigInt64(this.offset, !0);
    return this.offset += 8, Number(e);
  }
  readString() {
    const e = this.readU64();
    this.ensure(e);
    const s = this.bytes.subarray(this.offset, this.offset + e);
    return this.offset += e, Be.decode(s);
  }
  readValue(e) {
    switch (e) {
      case C.UINT8:
        return this.readU8();
      case C.INT8:
        return this.readI8();
      case C.UINT16:
        return this.readU16();
      case C.INT16:
        return this.readI16();
      case C.UINT32:
        return this.readU32();
      case C.INT32:
        return this.readI32();
      case C.FLOAT32:
        return this.readF32();
      case C.BOOL:
        return this.readU8() !== 0;
      case C.STRING:
        return this.readString();
      case C.UINT64:
        return this.readU64();
      case C.INT64:
        return this.readI64();
      case C.FLOAT64:
        return this.readF64();
      case C.ARRAY: {
        const s = this.readU32(), r = this.readU64();
        if (s === C.FLOAT32) {
          this.ensure(r * 4);
          const i = new Float32Array(r);
          for (let o = 0; o < r; o++) i[o] = this.readF32();
          return i;
        }
        if (s === C.INT32) {
          this.ensure(r * 4);
          const i = new Int32Array(r);
          for (let o = 0; o < r; o++) i[o] = this.readI32();
          return i;
        }
        if (s === C.UINT32) {
          this.ensure(r * 4);
          const i = new Uint32Array(r);
          for (let o = 0; o < r; o++) i[o] = this.readU32();
          return i;
        }
        const t = new Array(r);
        for (let i = 0; i < r; i++)
          t[i] = this.readValue(s);
        return t;
      }
      default:
        throw new Error(`Unknown GGUF metadata value type: ${e}`);
    }
  }
}
function fe(a) {
  const e = new Ae(a), s = e.readU32();
  if (s !== 1179993927)
    throw new Error(
      `Invalid GGUF magic: 0x${s.toString(16)} (expected 0x46554747)`
    );
  const r = e.readU32();
  if (r < 2 || r > 3)
    throw new Error(`Unsupported GGUF version ${r} (supported: v2, v3)`);
  const t = e.readU64(), i = e.readU64(), o = {};
  for (let h = 0; h < i; h++) {
    const m = e.readString(), b = e.readU32();
    o[m] = e.readValue(b);
  }
  const l = [];
  for (let h = 0; h < t; h++) {
    const m = e.readString(), b = e.readU32(), p = [];
    for (let g = 0; g < b; g++)
      p.push(e.readU64());
    const w = e.readU32(), _ = e.readU64(), u = Se(w, p);
    l.push({ name: m, nDims: b, dims: p, type: w, offset: _, byteLength: u });
  }
  const n = typeof o["general.alignment"] == "number" ? o["general.alignment"] : 32, c = e.offset % n, d = c === 0 ? e.offset : e.offset + (n - c);
  return {
    version: r,
    tensorCount: t,
    kvCount: i,
    alignment: n,
    metadata: o,
    tensors: l,
    tensorDataOffset: d
  };
}
function Me(a, e) {
  const s = a.metadata, r = String(s["general.architecture"] ?? "llama").toLowerCase();
  let t;
  if (r === "qwen3")
    t = "qwen3";
  else if (r === "qwen2")
    t = "qwen2";
  else if (r === "llama")
    t = "llama";
  else
    throw new Error(
      `Unsupported model architecture "${r}". WIRP v1 supports: llama (SmolLM2/TinyLlama/Llama-3), qwen2 (Qwen2/2.5), qwen3.`
    );
  const i = (B, A) => {
    const M = s[`${r}.${B}`];
    if (typeof M == "number" && Number.isFinite(M)) return M;
    if (A !== void 0) return A;
    throw new Error(`Missing required GGUF metadata key: ${r}.${B}`);
  }, o = s["tokenizer.ggml.tokens"], l = a.tensors.find((B) => B.name === "token_embd.weight"), n = (typeof s[`${r}.vocab_size`] == "number" ? s[`${r}.vocab_size`] : void 0) ?? o?.length ?? l?.dims[1] ?? 32e3, c = i("embedding_length"), d = i("feed_forward_length"), h = i("block_count"), m = i("attention.head_count"), b = i("attention.head_count_kv", m), p = i("attention.key_length", Math.floor(c / m)), w = i("rope.dimension_count", p), _ = i("context_length", 2048), u = e ? Math.min(_, e) : Math.min(_, 4096), g = i("attention.layer_norm_rms_epsilon", 1e-5), f = i("rope.freq_base", t === "llama" ? 1e4 : 1e6), y = t === "qwen2" || t === "qwen3", k = typeof s["tokenizer.ggml.bos_token_id"] == "number" ? s["tokenizer.ggml.bos_token_id"] : 1, S = typeof s["tokenizer.ggml.eos_token_id"] == "number" ? s["tokenizer.ggml.eos_token_id"] : 2, x = typeof s["tokenizer.ggml.add_bos_token"] == "boolean" ? s["tokenizer.ggml.add_bos_token"] : t === "llama";
  return {
    architecture: t,
    name: String(s["general.name"] ?? `${t}-${h}L`),
    vocabSize: n,
    hiddenSize: c,
    intermediateSize: d,
    nLayers: h,
    nHeads: m,
    nKvHeads: b,
    headDim: p,
    rotaryDim: w,
    contextLength: u,
    rmsNormEps: g,
    ropeFreqBase: f,
    ropeNeox: y,
    bosTokenId: k,
    eosTokenId: S,
    addBosToken: x,
    chatTemplate: typeof s["tokenizer.chat_template"] == "string" ? s["tokenizer.chat_template"] : void 0
  };
}
function Ue(a) {
  if (a === "token_embd.weight") return { kind: v.TokenEmbd, layer: 0 };
  if (a === "output_norm.weight") return { kind: v.OutputNorm, layer: 0 };
  if (a === "output.weight") return { kind: v.OutputHead, layer: 0 };
  const e = /^blk\.(\d+)\.(.+)$/.exec(a);
  if (!e) return null;
  const s = parseInt(e[1], 10);
  switch (e[2]) {
    case "attn_norm.weight":
      return { kind: v.AttnNorm, layer: s };
    case "attn_q.weight":
      return { kind: v.AttnQ, layer: s };
    case "attn_k.weight":
      return { kind: v.AttnK, layer: s };
    case "attn_v.weight":
      return { kind: v.AttnV, layer: s };
    case "attn_output.weight":
      return { kind: v.AttnO, layer: s };
    case "attn_q.bias":
      return { kind: v.AttnQBias, layer: s };
    case "attn_k.bias":
      return { kind: v.AttnKBias, layer: s };
    case "attn_v.bias":
      return { kind: v.AttnVBias, layer: s };
    case "attn_q_norm.weight":
      return { kind: v.AttnQNorm, layer: s };
    case "attn_k_norm.weight":
      return { kind: v.AttnKNorm, layer: s };
    case "ffn_norm.weight":
      return { kind: v.FfnNorm, layer: s };
    case "ffn_gate.weight":
      return { kind: v.FfnGate, layer: s };
    case "ffn_up.weight":
      return { kind: v.FfnUp, layer: s };
    case "ffn_down.weight":
      return { kind: v.FfnDown, layer: s };
    default:
      return null;
  }
}
const he = "wirp-models-v1";
function me() {
  return typeof navigator < "u" && typeof navigator.storage < "u" && typeof navigator.storage.getDirectory == "function";
}
function be(a) {
  let e = 2166136261, s = 2166136261;
  for (let t = 0; t < a.length; t++) {
    const i = a.charCodeAt(t);
    e = Math.imul(e ^ i, 16777619) >>> 0, s = Math.imul(s ^ i + t, 16777619) >>> 0;
  }
  const r = a.split("/").pop()?.replace(/[^a-zA-Z0-9._-]/g, "_").slice(-48) ?? "model.gguf";
  return `${e.toString(16)}_${s.toString(16)}_${r}`;
}
async function te() {
  if (!me()) return null;
  try {
    return await (await navigator.storage.getDirectory()).getDirectoryHandle(he, { create: !0 });
  } catch {
    return null;
  }
}
async function Pe(a) {
  const e = await te();
  if (!e) return null;
  const s = be(a);
  try {
    const t = await (await e.getFileHandle(s, { create: !1 })).getFile();
    try {
      return await e.getFileHandle(`${s}.ok`, { create: !1 }), t.size > 0 ? t : null;
    } catch {
      return null;
    }
  } catch {
    return null;
  }
}
async function qe(a) {
  const e = await te();
  if (!e) return null;
  const s = be(a);
  try {
    const r = await e.getFileHandle(s, { create: !0 });
    if (typeof r.createWritable != "function")
      return null;
    const t = await r.createWritable();
    return {
      async writeChunk(i) {
        const o = i.byteOffset === 0 && i.byteLength === i.buffer.byteLength ? i.buffer : i.slice().buffer;
        await t.write(o);
      },
      async commit() {
        await t.close();
        const o = await (await e.getFileHandle(`${s}.ok`, { create: !0 })).createWritable();
        return await o.write("ok"), await o.close(), await r.getFile();
      },
      async abort() {
        try {
          await t.abort();
        } catch {
        }
        try {
          await e.removeEntry(s);
        } catch {
        }
      }
    };
  } catch {
    return null;
  }
}
async function ft() {
  const a = await te();
  if (!a) return [];
  const e = [];
  try {
    for await (const [s, r] of a.entries())
      if (r.kind === "file" && !s.endsWith(".ok")) {
        const t = await r.getFile();
        e.push({ name: s, size: t.size });
      }
  } catch {
  }
  return e;
}
async function ht() {
  if (me())
    try {
      await (await navigator.storage.getDirectory()).removeEntry(he, { recursive: !0 });
    } catch {
    }
}
function Ce(a) {
  if (/^https?:\/\//i.test(a) || a.startsWith("/") || a.startsWith("./") || a.startsWith("blob:"))
    return a;
  if (a.startsWith("hf://")) {
    const r = a.slice(5).split("/");
    if (r.length >= 3) {
      const t = r[0], i = r[1], o = r.slice(2).join("/");
      return `https://huggingface.co/${t}/${i}/resolve/main/${o}`;
    }
  }
  const e = a.indexOf(":");
  if (e > 0 && !a.includes("://")) {
    const s = a.slice(0, e), r = a.slice(e + 1);
    return `https://huggingface.co/${s}/resolve/main/${r}`;
  }
  return a;
}
async function ne(a) {
  let e = Math.min(a.size, 4194304);
  for (; ; ) {
    const s = await a.slice(0, e).arrayBuffer();
    try {
      return fe(s);
    } catch (r) {
      if (r instanceof de && e < a.size) {
        e = Math.min(a.size, Math.max(e * 2, r.minBytesNeeded + 65536));
        continue;
      }
      throw r;
    }
  }
}
async function Ee(a, e, s, r) {
  if (e) {
    const d = await Pe(a);
    if (d)
      return s?.({
        phase: "downloading",
        loadedBytes: d.size,
        totalBytes: d.size,
        percent: 100,
        fromCache: !0
      }), { blob: d, fromCache: !0 };
  }
  s?.({
    phase: "resolving",
    loadedBytes: 0,
    totalBytes: 0,
    percent: 0,
    fromCache: !1
  });
  const t = await fetch(a, { signal: r });
  if (!t.ok)
    throw new Error(`Failed to fetch GGUF from ${a}: HTTP ${t.status} ${t.statusText}`);
  const i = Number(t.headers.get("content-length") ?? "0");
  if (!t.body) {
    const d = await t.blob();
    return s?.({
      phase: "downloading",
      loadedBytes: d.size,
      totalBytes: d.size,
      percent: 100,
      fromCache: !1
    }), { blob: d, fromCache: !1 };
  }
  const o = e ? await qe(a) : null, l = [], n = t.body.getReader();
  let c = 0;
  try {
    for (; ; ) {
      const { done: d, value: h } = await n.read();
      if (d) break;
      h && (c += h.byteLength, o ? await o.writeChunk(h) : l.push(new Uint8Array(h.buffer.slice(h.byteOffset, h.byteOffset + h.byteLength))), s?.({
        phase: "downloading",
        loadedBytes: c,
        totalBytes: i || c,
        percent: i > 0 ? Math.min(100, c / i * 100) : 0,
        fromCache: !1
      }));
    }
    if (o) {
      const d = await o.commit();
      if (d)
        return { blob: d, fromCache: !1 };
    }
    return { blob: new Blob(l), fromCache: !1 };
  } catch (d) {
    throw o && await o.abort(), d;
  }
}
async function Ie(a, e) {
  const s = e?.useCache ?? !0;
  if (a instanceof ArrayBuffer || a instanceof Uint8Array) {
    const l = a instanceof Uint8Array ? a : new Uint8Array(a);
    e?.onProgress?.({
      phase: "parsing",
      loadedBytes: l.byteLength,
      totalBytes: l.byteLength,
      percent: 100,
      fromCache: !0
    });
    const n = fe(l);
    return {
      header: n,
      totalBytes: l.byteLength,
      fromCache: !0,
      async readTensor(c) {
        const d = n.tensorDataOffset + c.offset;
        return l.subarray(d, d + c.byteLength);
      }
    };
  }
  if (a instanceof Blob) {
    e?.onProgress?.({
      phase: "parsing",
      loadedBytes: a.size,
      totalBytes: a.size,
      percent: 100,
      fromCache: !0
    });
    const l = await ne(a);
    return {
      header: l,
      totalBytes: a.size,
      fromCache: !0,
      async readTensor(n) {
        const c = l.tensorDataOffset + n.offset, d = await a.slice(c, c + n.byteLength).arrayBuffer();
        return new Uint8Array(d);
      }
    };
  }
  const r = Ce(a), { blob: t, fromCache: i } = await Ee(
    r,
    s,
    e?.onProgress,
    e?.signal
  );
  e?.onProgress?.({
    phase: "parsing",
    loadedBytes: t.size,
    totalBytes: t.size,
    percent: 100,
    fromCache: i
  });
  const o = await ne(t);
  return {
    header: o,
    totalBytes: t.size,
    fromCache: i,
    async readTensor(l) {
      const n = o.tensorDataOffset + l.offset, c = await t.slice(n, n + l.byteLength).arrayBuffer();
      return new Uint8Array(c);
    }
  };
}
const G = new TextEncoder(), ze = new TextDecoder("utf-8", { fatal: !1 });
function Ne() {
  const a = [];
  for (let i = 33; i <= 126; i++) a.push(i);
  for (let i = 161; i <= 172; i++) a.push(i);
  for (let i = 174; i <= 255; i++) a.push(i);
  const e = [...a];
  let s = 0;
  for (let i = 0; i < 256; i++)
    a.includes(i) || (a.push(i), e.push(256 + s), s++);
  const r = new Array(256), t = /* @__PURE__ */ new Map();
  for (let i = 0; i < a.length; i++) {
    const o = String.fromCharCode(e[i]);
    r[a[i]] = o, t.set(o, a[i]);
  }
  return { byteToChar: r, charToByte: t };
}
const { byteToChar: Fe, charToByte: De } = Ne(), Le = /(?:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
class Qe {
  mode;
  vocab;
  bosId;
  eosId;
  addBos;
  specialTokens = /* @__PURE__ */ new Map();
  stopTokenIds = /* @__PURE__ */ new Set();
  tokenToId = /* @__PURE__ */ new Map();
  mergeRanks = /* @__PURE__ */ new Map();
  scores;
  specialTokenRegex;
  byteFallbackIds = new Int32Array(256).fill(-1);
  constructor(e) {
    const s = e["tokenizer.ggml.tokens"];
    if (!Array.isArray(s) || s.length === 0)
      throw new Error("GGUF metadata missing tokenizer.ggml.tokens");
    this.vocab = s;
    const r = String(e["tokenizer.ggml.model"] ?? "gpt2").toLowerCase(), t = e["tokenizer.ggml.merges"];
    this.mode = r === "llama" && !Array.isArray(t) ? "spm" : "gpt2", this.bosId = typeof e["tokenizer.ggml.bos_token_id"] == "number" ? e["tokenizer.ggml.bos_token_id"] : 1, this.eosId = typeof e["tokenizer.ggml.eos_token_id"] == "number" ? e["tokenizer.ggml.eos_token_id"] : 2, this.addBos = typeof e["tokenizer.ggml.add_bos_token"] == "boolean" ? e["tokenizer.ggml.add_bos_token"] : this.mode === "spm", this.stopTokenIds.add(this.eosId), typeof e["tokenizer.ggml.eot_token_id"] == "number" && this.stopTokenIds.add(e["tokenizer.ggml.eot_token_id"]);
    const i = e["tokenizer.ggml.token_type"], o = e["tokenizer.ggml.scores"];
    this.scores = o instanceof Float32Array ? o : Array.isArray(o) ? Float32Array.from(o) : null;
    const l = [];
    for (let n = 0; n < this.vocab.length; n++) {
      const c = this.vocab[n];
      if (this.tokenToId.set(c, n), c.length === 6 && c.startsWith("<0x") && c.endsWith(">")) {
        const m = parseInt(c.slice(3, 5), 16);
        !Number.isNaN(m) && m >= 0 && m < 256 && (this.byteFallbackIds[m] = n);
      }
      const d = i ? i[n] : 1;
      (d === 3 || d === 4 || c.startsWith("<|") && c.endsWith("|>") || c === "<s>" || c === "</s>") && c.length >= 3 && (this.specialTokens.set(c, n), l.push(c), (c === "<|im_end|>" || c === "<|eot_id|>" || c === "<|endoftext|>" || c === "<|end|>" || c === "</s>") && this.stopTokenIds.add(n));
    }
    if (Array.isArray(t))
      for (let n = 0; n < t.length; n++)
        this.mergeRanks.set(t[n], n);
    if (l.length > 0) {
      l.sort((c, d) => d.length - c.length);
      const n = l.map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
      this.specialTokenRegex = new RegExp(`(${n.join("|")})`, "g");
    } else
      this.specialTokenRegex = null;
  }
  get vocabSize() {
    return this.vocab.length;
  }
  tokenId(e) {
    return this.tokenToId.get(e);
  }
  /** Encode text into GGUF token IDs. */
  encode(e, s) {
    const r = [];
    if ((s?.addBos ?? this.addBos) && this.bosId >= 0 && this.bosId < this.vocab.length && r.push(this.bosId), !e) return r;
    const i = this.specialTokenRegex ? e.split(this.specialTokenRegex) : [e];
    let o = !0;
    for (const l of i) {
      if (!l) continue;
      const n = this.specialTokens.get(l);
      if (n !== void 0) {
        r.push(n);
        continue;
      }
      this.mode === "gpt2" ? this.encodeGpt2Segment(l, r) : this.encodeSpmSegment(l, o, r), o = !1;
    }
    return r;
  }
  encodeGpt2Segment(e, s) {
    const r = e.match(Le) ?? [e];
    for (const t of r) {
      const i = G.encode(t);
      let o = new Array(i.length);
      for (let c = 0; c < i.length; c++)
        o[c] = Fe[i[c]];
      const l = o.join(""), n = this.tokenToId.get(l);
      if (n !== void 0) {
        s.push(n);
        continue;
      }
      if (this.mergeRanks.size > 0)
        for (; o.length > 1; ) {
          let c = 1 / 0, d = -1;
          for (let m = 0; m < o.length - 1; m++) {
            const b = this.mergeRanks.get(`${o[m]} ${o[m + 1]}`);
            b !== void 0 && b < c && (c = b, d = m);
          }
          if (d === -1) break;
          const h = o[d] + o[d + 1];
          o.splice(d, 2, h);
        }
      for (const c of o) {
        const d = this.tokenToId.get(c);
        d !== void 0 && s.push(d);
      }
    }
  }
  encodeSpmSegment(e, s, r) {
    const t = (s ? "▁" : "") + e.replace(/ /g, "▁"), i = Array.from(t);
    for (; i.length > 1; ) {
      let o = -1 / 0, l = -1;
      for (let n = 0; n < i.length - 1; n++) {
        const c = i[n] + i[n + 1], d = this.tokenToId.get(c);
        if (d !== void 0) {
          const h = this.scores ? this.scores[d] : -d;
          h > o && (o = h, l = n);
        }
      }
      if (l === -1) break;
      i.splice(l, 2, i[l] + i[l + 1]);
    }
    for (const o of i) {
      const l = this.tokenToId.get(o);
      if (l !== void 0)
        r.push(l);
      else {
        const n = G.encode(o);
        for (const c of n) {
          const d = this.byteFallbackIds[c];
          d >= 0 && r.push(d);
        }
      }
    }
  }
  /** Convert token IDs back into raw UTF-8 bytes. */
  decodeToBytes(e, s = !0) {
    const r = [];
    for (const t of e) {
      if (t < 0 || t >= this.vocab.length) continue;
      const i = this.vocab[t];
      if (!(s && this.specialTokens.has(i)))
        if (this.mode === "gpt2")
          for (let o = 0; o < i.length; o++) {
            const l = De.get(i[o]);
            if (l !== void 0)
              r.push(l);
            else {
              const n = G.encode(i[o]);
              for (const c of n) r.push(c);
            }
          }
        else {
          if (i.length === 6 && i.startsWith("<0x") && i.endsWith(">")) {
            const n = parseInt(i.slice(3, 5), 16);
            if (!Number.isNaN(n)) {
              r.push(n);
              continue;
            }
          }
          const o = i.replace(/\u2581/g, " "), l = G.encode(o);
          for (const n of l) r.push(n);
        }
    }
    return Uint8Array.from(r);
  }
  decode(e, s = !0) {
    return ze.decode(this.decodeToBytes(e, s));
  }
  /**
   * Stateful streaming decoder so multi-byte UTF-8 characters (like emojis)
   * split across consecutive tokens never produce replacement chars (``).
   */
  createStreamDecoder(e = !0) {
    const s = new TextDecoder("utf-8", { fatal: !1 });
    let r = !0;
    return {
      push: (t) => {
        const i = this.decodeToBytes([t], e);
        if (i.length === 0) return "";
        let o = s.decode(i, { stream: !0 });
        return r && this.mode === "spm" && o.startsWith(" ") && (o = o.slice(1)), r = !1, o;
      },
      flush: () => s.decode()
    };
  }
}
function Te(a, e) {
  const s = a.chatTemplate ?? "";
  return s.includes("<|im_start|>") || e.tokenId("<|im_start|>") !== void 0 || a.architecture === "qwen2" || a.architecture === "qwen3" ? "chatml" : s.includes("<|start_header_id|>") || e.tokenId("<|start_header_id|>") !== void 0 ? "llama3" : s.includes("<|user|>") || e.tokenId("<|user|>") !== void 0 ? "zephyr" : s.includes("[INST]") ? "mistral" : "plain";
}
function Re(a, e, s = !0) {
  switch (e) {
    case "chatml": {
      let r = "";
      for (const t of a)
        r += `<|im_start|>${t.role}
${t.content}<|im_end|>
`;
      return s && (r += `<|im_start|>assistant
`), r;
    }
    case "llama3": {
      let r = "";
      for (const t of a)
        r += `<|start_header_id|>${t.role}<|end_header_id|>

${t.content}<|eot_id|>`;
      return s && (r += `<|start_header_id|>assistant<|end_header_id|>

`), r;
    }
    case "zephyr": {
      let r = "";
      for (const t of a)
        r += `<|${t.role}|>
${t.content}</s>
`;
      return s && (r += `<|assistant|>
`), r;
    }
    case "mistral": {
      let r = "", t = "";
      for (const i of a)
        i.role === "system" ? t = `${i.content}

` : i.role === "user" ? (r += `[INST] ${t}${i.content} [/INST]`, t = "") : r += ` ${i.content}</s>`;
      return r;
    }
    default: {
      let r = "";
      for (const t of a)
        r += `${t.role}: ${t.content}
`;
      return s && (r += "assistant: "), r;
    }
  }
}
const Oe = new Uint8Array([
  0,
  97,
  115,
  109,
  1,
  0,
  0,
  0,
  1,
  5,
  1,
  96,
  0,
  1,
  123,
  3,
  2,
  1,
  0,
  10,
  10,
  1,
  8,
  0,
  65,
  0,
  253,
  15,
  11
]);
function $e() {
  try {
    return typeof WebAssembly < "u" && WebAssembly.validate(Oe);
  } catch {
    return !1;
  }
}
async function Ke() {
  const a = $e(), e = typeof globalThis < "u" && !!globalThis.crossOriginIsolated, s = typeof SharedArrayBuffer < "u" && (e || typeof window > "u"), r = typeof navigator < "u" && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4, t = typeof navigator < "u" && "deviceMemory" in navigator ? Number(navigator.deviceMemory) : null, i = typeof navigator < "u" && typeof navigator.storage < "u" && typeof navigator.storage.getDirectory == "function";
  let o = !1, l = 0, n = 0, c = null;
  if (typeof navigator < "u" && "gpu" in navigator && navigator.gpu)
    try {
      const h = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance"
      });
      if (h) {
        o = !0, l = h.limits.maxStorageBufferBindingSize, n = h.limits.maxBufferSize;
        const m = h.info;
        m ? c = m.description || [m.vendor, m.architecture].filter(Boolean).join(" ") || "WebGPU GPU" : c = "WebGPU GPU";
      }
    } catch {
      o = !1;
    }
  let d;
  return o ? d = "webgpu" : a && s && r >= 2 && typeof Worker < "u" ? d = "wasm-simd-mt" : a ? d = "wasm-simd" : d = "wasm-scalar", {
    webgpu: o,
    webgpuMaxStorageBuffer: l,
    webgpuMaxBufferSize: n,
    webgpuAdapterName: c,
    wasmSimd: a,
    sharedArrayBuffer: s,
    crossOriginIsolated: e,
    hardwareConcurrency: r,
    deviceMemoryGB: t,
    opfs: i,
    recommendedBackend: d
  };
}
function $() {
  return typeof performance < "u" ? performance.now() : Date.now();
}
const R = (
  /* wgsl */
  `
fn read_u8(byte_off: u32) -> u32 {
  let w = weights[byte_off >> 2u];
  return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8(byte_off: u32) -> i32 {
  let u = read_u8(byte_off);
  return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16(byte_off: u32) -> u32 {
  let lo = read_u8(byte_off);
  let hi = read_u8(byte_off + 1u);
  return lo | (hi << 8u);
}

fn read_f16(byte_off: u32) -> f32 {
  return unpack2x16float(read_u16(byte_off)).x;
}

fn get_scale_min_k4(j: u32, scales_byte_off: u32) -> vec2<f32> {
  if (j < 4u) {
    let sc = read_u8(scales_byte_off + j) & 63u;
    let mn = read_u8(scales_byte_off + j + 4u) & 63u;
    return vec2<f32>(f32(sc), f32(mn));
  } else {
    let b_hi = read_u8(scales_byte_off + j + 4u);
    let sc = (b_hi & 0x0Fu) | ((read_u8(scales_byte_off + j - 4u) >> 6u) << 4u);
    let mn = (b_hi >> 4u) | ((read_u8(scales_byte_off + j) >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(mn));
  }
}
`
), He = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 256u;
  // Q4_K block = 144 bytes = 36 u32s (100% 4-byte aligned!)
  let row_u32_off = row * nb * 36u;

  // 16 threads cooperate per super-block (4 parallel super-block strides across 64 threads)
  let lane = lid & 15u;       // 0..15 -> 2 bytes (4 low + 4 high elements) per chunk
  let sb_stride = lid >> 4u;  // 0..3

  var acc: f32 = 0.0;

  for (var b = sb_stride; b < nb; b = b + 4u) {
    let blk_u32 = row_u32_off + b * 36u;
    let blk_byte = blk_u32 * 4u;
    let d_pair = unpack2x16float(weights[blk_u32]);
    let d = d_pair.x;
    let dmin = d_pair.y;
    let scales_off = blk_byte + 4u;
    let x_base = b * 256u;

    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let sm1 = get_scale_min_k4(c * 2u, scales_off);
      let sm2 = get_scale_min_k4(c * 2u + 1u, scales_off);
      let d1 = d * sm1.x;
      let m1 = dmin * sm1.y;
      let d2 = d * sm2.x;
      let m2 = dmin * sm2.y;

      // Each lane handles 2 consecutive bytes in qs[c*32 .. c*32+32]
      let l0 = lane * 2u;
      let l1 = l0 + 1u;
      let b0 = read_u8(blk_byte + 16u + c * 32u + l0);
      let b1 = read_u8(blk_byte + 16u + c * 32u + l1);

      let xc = x_base + c * 64u;
      acc += (d1 * f32(b0 & 0x0Fu) - m1) * x[xc + l0];
      acc += (d1 * f32(b1 & 0x0Fu) - m1) * x[xc + l1];
      acc += (d2 * f32(b0 >> 4u) - m2) * x[xc + 32u + l0];
      acc += (d2 * f32(b1 >> 4u) - m2) * x[xc + 32u + l1];
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();

  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) {
      wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    y[row] = wg_sum[0];
  }
}
`
), We = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 256u;
  // Q5_K block = 176 bytes = 44 u32s
  let row_u32_off = row * nb * 44u;

  let lane = lid & 15u;
  let sb_stride = lid >> 4u;
  var acc: f32 = 0.0;

  for (var b = sb_stride; b < nb; b = b + 4u) {
    let blk_u32 = row_u32_off + b * 44u;
    let blk_byte = blk_u32 * 4u;
    let d_pair = unpack2x16float(weights[blk_u32]);
    let d = d_pair.x;
    let dmin = d_pair.y;
    let scales_off = blk_byte + 4u;
    let qh_off = blk_byte + 16u;
    let qs_off = blk_byte + 48u;
    let x_base = b * 256u;

    let l0 = lane * 2u;
    let l1 = l0 + 1u;
    let qh0 = read_u8(qh_off + l0);
    let qh1 = read_u8(qh_off + l1);

    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let sm1 = get_scale_min_k4(c * 2u, scales_off);
      let sm2 = get_scale_min_k4(c * 2u + 1u, scales_off);
      let d1 = d * sm1.x;
      let m1 = dmin * sm1.y;
      let d2 = d * sm2.x;
      let m2 = dmin * sm2.y;

      let u1 = 1u << (c * 2u);
      let u2 = 1u << (c * 2u + 1u);

      let b0 = read_u8(qs_off + c * 32u + l0);
      let b1 = read_u8(qs_off + c * 32u + l1);

      let q0_lo = (b0 & 0x0Fu) + select(0u, 16u, (qh0 & u1) != 0u);
      let q1_lo = (b1 & 0x0Fu) + select(0u, 16u, (qh1 & u1) != 0u);
      let q0_hi = (b0 >> 4u) + select(0u, 16u, (qh0 & u2) != 0u);
      let q1_hi = (b1 >> 4u) + select(0u, 16u, (qh1 & u2) != 0u);

      let xc = x_base + c * 64u;
      acc += (d1 * f32(q0_lo) - m1) * x[xc + l0];
      acc += (d1 * f32(q1_lo) - m1) * x[xc + l1];
      acc += (d2 * f32(q0_hi) - m2) * x[xc + 32u + l0];
      acc += (d2 * f32(q1_hi) - m2) * x[xc + 32u + l1];
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), Ge = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 256u;
  // Q6_K block = 210 bytes
  let row_byte_off = row * nb * 210u;

  // 16 threads per super-block -> each handles 2 l-indices in each half
  let lane = lid & 15u;
  let sb_stride = lid >> 4u;
  var acc: f32 = 0.0;

  for (var b = sb_stride; b < nb; b = b + 4u) {
    let blk = row_byte_off + b * 210u;
    let d = read_f16(blk + 208u);
    let x_base = b * 256u;

    for (var half: u32 = 0u; half < 2u; half = half + 1u) {
      let ql_off = blk + half * 64u;
      let qh_off = blk + 128u + half * 32u;
      let sc_off = blk + 192u + half * 8u;
      let xh = x_base + half * 128u;

      for (var k: u32 = 0u; k < 2u; k = k + 1u) {
        let l = lane * 2u + k;
        let is_idx = l / 16u;

        let ql0 = read_u8(ql_off + l);
        let ql1 = read_u8(ql_off + l + 32u);
        let qhv = read_u8(qh_off + l);

        let q1 = f32(i32((ql0 & 0x0Fu) | (((qhv >> 0u) & 3u) << 4u)) - 32);
        let q2 = f32(i32((ql1 & 0x0Fu) | (((qhv >> 2u) & 3u) << 4u)) - 32);
        let q3 = f32(i32((ql0 >> 4u) | (((qhv >> 4u) & 3u) << 4u)) - 32);
        let q4 = f32(i32((ql1 >> 4u) | (((qhv >> 6u) & 3u) << 4u)) - 32);

        let s0 = f32(read_i8(sc_off + is_idx + 0u));
        let s2 = f32(read_i8(sc_off + is_idx + 2u));
        let s4 = f32(read_i8(sc_off + is_idx + 4u));
        let s6 = f32(read_i8(sc_off + is_idx + 6u));

        acc += d * (
          s0 * q1 * x[xh + l] +
          s2 * q2 * x[xh + l + 32u] +
          s4 * q3 * x[xh + l + 64u] +
          s6 * q4 * x[xh + l + 96u]
        );
      }
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), je = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 34u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 34u;
    let d = read_f16(blk);
    let x_base = b * 32u;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
      s += f32(read_i8(blk + 2u + j)) * x[x_base + j];
    }
    acc += d * s;
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), Xe = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 18u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 18u;
    let d = read_f16(blk);
    let x_base = b * 32u;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let byte_v = read_u8(blk + 2u + j);
      let q0 = f32(i32(byte_v & 0x0Fu) - 8);
      let q1 = f32(i32(byte_v >> 4u) - 8);
      s += q0 * x[x_base + j] + q1 * x[x_base + 16u + j];
    }
    acc += d * s;
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), Ye = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 20u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 20u;
    let d = read_f16(blk);
    let m = read_f16(blk + 2u);
    let x_base = b * 32u;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let byte_v = read_u8(blk + 4u + j);
      acc += (f32(byte_v & 0x0Fu) * d + m) * x[x_base + j];
      acc += (f32(byte_v >> 4u) * d + m) * x[x_base + 16u + j];
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), Ve = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${R}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 22u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 22u;
    let d = read_f16(blk);
    let qh = read_u8(blk + 2u)
      | (read_u8(blk + 3u) << 8u)
      | (read_u8(blk + 4u) << 16u)
      | (read_u8(blk + 5u) << 24u);
    let x_base = b * 32u;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let byte_v = read_u8(blk + 6u + j);
      let xh0 = ((qh >> j) & 1u) << 4u;
      let xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
      let q0 = f32(i32((byte_v & 0x0Fu) | xh0) - 16);
      let q1 = f32(i32((byte_v >> 4u) | xh1) - 16);
      s += q0 * x[x_base + j] + q1 * x[x_base + 16u + j];
    }
    acc += d * s;
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), Je = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let pairs = params.cols / 2u;
  let row_off = row * pairs;
  var acc: f32 = 0.0;

  for (var i = lid; i < pairs; i = i + 64u) {
    let w = unpack2x16float(weights[row_off + i]);
    acc += w.x * x[i * 2u] + w.y * x[i * 2u + 1u];
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), Ze = (
  /* wgsl */
  `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let row_off = row * params.cols;
  var acc: f32 = 0.0;

  for (var i = lid; i < params.cols; i = i + 64u) {
    acc += weights[row_off + i] * x[i];
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`
), et = (
  /* wgsl */
  `
struct Params {
  n: u32,
  n_heads: u32,
  eps: f32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_ss: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let head = wg_id.x;
  if (head >= params.n_heads) { return; }
  let lid = local_id.x;
  let n = params.n;
  let base = head * n;

  var ss: f32 = 0.0;
  for (var i = lid; i < n; i = i + 64u) {
    let v = x[base + i];
    ss += v * v;
  }
  wg_ss[lid] = ss;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_ss[lid] = wg_ss[lid] + wg_ss[lid + s]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(wg_ss[0] / f32(n) + params.eps);
  for (var i = lid; i < n; i = i + 64u) {
    out[base + i] = x[base + i] * inv_rms * w[i];
  }
}
`
), tt = (
  /* wgsl */
  `
struct Params {
  n: u32,
  n_heads: u32,
  eps: f32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> wg_ss: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let head = wg_id.x;
  if (head >= params.n_heads) { return; }
  let lid = local_id.x;
  let n = params.n;
  let base = head * n;

  var ss: f32 = 0.0;
  for (var i = lid; i < n; i = i + 64u) {
    let v = x[base + i];
    ss += v * v;
  }
  wg_ss[lid] = ss;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_ss[lid] = wg_ss[lid] + wg_ss[lid + s]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(wg_ss[0] / f32(n) + params.eps);
  for (var i = lid; i < n; i = i + 64u) {
    x[base + i] = x[base + i] * inv_rms * w[i];
  }
}
`
), rt = (
  /* wgsl */
  `
struct Params {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  rotary_dim: u32,
  pos: u32,
  max_seq_len: u32,
  rope_neox: u32,
  rope_freq_base: f32,
};

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read_write> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let half_rot = params.rotary_dim / 2u;
  let total_q_pairs = params.n_heads * half_rot;
  let total_k_pairs = params.n_kv_heads * half_rot;

  // 1. Rotate Q
  if (idx < total_q_pairs) {
    let h = idx / half_rot;
    let i = idx % half_rot;
    let freq = 1.0 / pow(params.rope_freq_base, f32(2u * i) / f32(params.rotary_dim));
    let angle = f32(params.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let base = h * params.head_dim;
    if (params.rope_neox != 0u) {
      let v0 = q[base + i];
      let v1 = q[base + i + half_rot];
      q[base + i] = v0 * c - v1 * s;
      q[base + i + half_rot] = v0 * s + v1 * c;
    } else {
      let v0 = q[base + 2u * i];
      let v1 = q[base + 2u * i + 1u];
      q[base + 2u * i] = v0 * c - v1 * s;
      q[base + 2u * i + 1u] = v0 * s + v1 * c;
    }
  }

  // 2. Rotate K
  if (idx < total_k_pairs) {
    let h = idx / half_rot;
    let i = idx % half_rot;
    let freq = 1.0 / pow(params.rope_freq_base, f32(2u * i) / f32(params.rotary_dim));
    let angle = f32(params.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let base = h * params.head_dim;
    if (params.rope_neox != 0u) {
      let v0 = k[base + i];
      let v1 = k[base + i + half_rot];
      let r0 = v0 * c - v1 * s;
      let r1 = v0 * s + v1 * c;
      k[base + i] = r0;
      k[base + i + half_rot] = r1;
      let kv_base = (h * params.max_seq_len + params.pos) * params.head_dim;
      k_cache[kv_base + i] = r0;
      k_cache[kv_base + i + half_rot] = r1;
    } else {
      let v0 = k[base + 2u * i];
      let v1 = k[base + 2u * i + 1u];
      let r0 = v0 * c - v1 * s;
      let r1 = v0 * s + v1 * c;
      k[base + 2u * i] = r0;
      k[base + 2u * i + 1u] = r1;
      let kv_base = (h * params.max_seq_len + params.pos) * params.head_dim;
      k_cache[kv_base + 2u * i] = r0;
      k_cache[kv_base + 2u * i + 1u] = r1;
    }
  }

  // 3. Store V (and any unrotated K tail if rotary_dim < head_dim)
  let total_kv = params.n_kv_heads * params.head_dim;
  if (idx < total_kv) {
    let h = idx / params.head_dim;
    let d = idx % params.head_dim;
    let kv_base = (h * params.max_seq_len + params.pos) * params.head_dim;
    v_cache[kv_base + d] = v[idx];
    if (d >= params.rotary_dim) {
      k_cache[kv_base + d] = k[idx];
    }
  }
}
`
), st = (
  /* wgsl */
  `
struct Params {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
  max_seq_len: u32,
  scale: f32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

// Only 256 bytes of workgroup memory (well under every GPU's 16 KB limit, any context length!)
var<workgroup> wg_tmp: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let h = wg_id.x;
  if (h >= params.n_heads) { return; }

  let lid = local_id.x;
  let hd = params.head_dim;
  let seq_len = params.seq_len;
  let kv_mul = params.n_heads / params.n_kv_heads;
  let kv_h = h / kv_mul;
  let q_off = h * hd;
  let kv_head_base = kv_h * params.max_seq_len * hd;
  let score_base = h * params.max_seq_len;

  // 1. Compute attention scores across all cached positions [0..seq_len)
  var local_max: f32 = -3.402823e38;
  for (var t = lid; t < seq_len; t = t + 64u) {
    let k_off = kv_head_base + t * hd;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < hd; d = d + 1u) {
      dot += q[q_off + d] * k_cache[k_off + d];
    }
    let s = dot * params.scale;
    scores[score_base + t] = s;
    local_max = max(local_max, s);
  }

  wg_tmp[lid] = local_max;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_tmp[lid] = max(wg_tmp[lid], wg_tmp[lid + s]); }
    workgroupBarrier();
  }
  let max_score = wg_tmp[0];
  storageBarrier();

  // 2. Exponentiate & sum
  var local_sum: f32 = 0.0;
  for (var t = lid; t < seq_len; t = t + 64u) {
    let e = exp(scores[score_base + t] - max_score);
    scores[score_base + t] = e;
    local_sum += e;
  }

  wg_tmp[lid] = local_sum;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_tmp[lid] = wg_tmp[lid] + wg_tmp[lid + s]; }
    workgroupBarrier();
  }
  let inv_sum = 1.0 / wg_tmp[0];
  storageBarrier();

  // 3. Weighted sum of V vectors (each thread computes one or more head_dim elements!)
  for (var d = lid; d < hd; d = d + 64u) {
    var val: f32 = 0.0;
    for (var t: u32 = 0u; t < seq_len; t = t + 1u) {
      val += (scores[score_base + t] * inv_sum) * v_cache[kv_head_base + t * hd + d];
    }
    out[q_off + d] = val;
  }
}
`
), at = (
  /* wgsl */
  `
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };

@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let g = gate[i];
  gate[i] = (g / (1.0 + exp(-g))) * up[i];
}
`
), it = (
  /* wgsl */
  `
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };

@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  dst[i] = dst[i] + src[i];
}
`
), re = new Float32Array(1), ge = new Uint32Array(re.buffer);
function Y(a) {
  const e = (a & 32768) << 16, s = a >> 10 & 31, r = a & 1023;
  let t;
  if (s === 0)
    if (r === 0)
      t = e;
    else {
      let i = r, o = 113;
      for (; (i & 1024) === 0; )
        i <<= 1, o -= 1;
      i &= 1023, t = e | o << 23 | i << 13;
    }
  else s === 31 ? t = e | 2139095040 | r << 13 : t = e | s + 112 << 23 | r << 13;
  return ge[0] = t >>> 0, re[0];
}
function le(a) {
  re[0] = a;
  const e = ge[0], s = e >>> 16 & 32768, r = (e >>> 23 & 255) - 127 + 15, t = e & 8388607;
  if ((e >>> 23 & 255) === 255)
    return t !== 0 ? s | 32256 | t >>> 13 : s | 31744;
  if (r >= 31) return s | 31744;
  if (r <= 0) {
    if (r < -10) return s;
    const o = (t | 8388608) >>> 1 - r;
    return s | (o >>> 13) + (o >>> 12 & 1);
  }
  const i = t + 4095 + (t >>> 13 & 1);
  if (i & 8388608) {
    const o = r + 1;
    return o >= 31 ? s | 31744 : s | o << 10;
  }
  return s | r << 10 | i >>> 13;
}
function N(a, e) {
  return Y(a[e] | a[e + 1] << 8);
}
function j(a, e, s) {
  if (a < 4)
    return [e[s + a] & 63, e[s + a + 4] & 63];
  const r = e[s + a + 4], t = r & 15 | e[s + a - 4] >> 6 << 4, i = r >> 4 | e[s + a] >> 6 << 4;
  return [t, i];
}
function I(a, e, s) {
  const r = new Float32Array(s);
  if (a === U.F32) {
    const t = new DataView(e.buffer, e.byteOffset, e.byteLength);
    for (let i = 0; i < s; i++) r[i] = t.getFloat32(i * 4, !0);
    return r;
  }
  if (a === U.F16) {
    for (let t = 0; t < s; t++) r[t] = N(e, t * 2);
    return r;
  }
  return se(a, e, 0, s, r), r;
}
function se(a, e, s, r, t) {
  const i = Z[a], o = ee[a], l = r / i * o, n = s * l;
  switch (a) {
    case U.F32: {
      const c = new DataView(e.buffer, e.byteOffset + n, l);
      for (let d = 0; d < r; d++) t[d] = c.getFloat32(d * 4, !0);
      return;
    }
    case U.F16: {
      for (let c = 0; c < r; c++) t[c] = N(e, n + c * 2);
      return;
    }
    case U.Q4_0: {
      const c = r / 32;
      for (let d = 0; d < c; d++) {
        const h = n + d * 18, m = N(e, h), b = d * 32;
        for (let p = 0; p < 16; p++) {
          const w = e[h + 2 + p];
          t[b + p] = ((w & 15) - 8) * m, t[b + p + 16] = ((w >> 4) - 8) * m;
        }
      }
      return;
    }
    case U.Q4_1: {
      const c = r / 32;
      for (let d = 0; d < c; d++) {
        const h = n + d * 20, m = N(e, h), b = N(e, h + 2), p = d * 32;
        for (let w = 0; w < 16; w++) {
          const _ = e[h + 4 + w];
          t[p + w] = (_ & 15) * m + b, t[p + w + 16] = (_ >> 4) * m + b;
        }
      }
      return;
    }
    case U.Q5_0: {
      const c = r / 32;
      for (let d = 0; d < c; d++) {
        const h = n + d * 22, m = N(e, h), b = (e[h + 2] | e[h + 3] << 8 | e[h + 4] << 16 | e[h + 5] << 24) >>> 0, p = d * 32;
        for (let w = 0; w < 16; w++) {
          const _ = e[h + 6 + w], u = (b >>> w & 1) << 4, g = (b >>> w + 16 & 1) << 4;
          t[p + w] = ((_ & 15 | u) - 16) * m, t[p + w + 16] = ((_ >> 4 | g) - 16) * m;
        }
      }
      return;
    }
    case U.Q8_0: {
      const c = r / 32;
      for (let d = 0; d < c; d++) {
        const h = n + d * 34, m = N(e, h), b = d * 32;
        for (let p = 0; p < 32; p++) {
          const w = e[h + 2 + p];
          t[b + p] = (w >= 128 ? w - 256 : w) * m;
        }
      }
      return;
    }
    case U.Q4_K: {
      const c = r / 256;
      for (let d = 0; d < c; d++) {
        const h = n + d * 144, m = N(e, h), b = N(e, h + 2), p = h + 4, w = h + 16, _ = d * 256;
        for (let u = 0; u < 4; u++) {
          const [g, f] = j(u * 2, e, p), [y, k] = j(u * 2 + 1, e, p), S = m * g, x = b * f, B = m * y, A = b * k, M = w + u * 32, q = _ + u * 64;
          for (let P = 0; P < 32; P++) {
            const z = e[M + P];
            t[q + P] = S * (z & 15) - x, t[q + 32 + P] = B * (z >> 4) - A;
          }
        }
      }
      return;
    }
    case U.Q5_K: {
      const c = r / 256;
      for (let d = 0; d < c; d++) {
        const h = n + d * 176, m = N(e, h), b = N(e, h + 2), p = h + 4, w = h + 16, _ = h + 48, u = d * 256;
        for (let g = 0; g < 4; g++) {
          const [f, y] = j(g * 2, e, p), [k, S] = j(g * 2 + 1, e, p), x = m * f, B = b * y, A = m * k, M = b * S, q = 1 << g * 2, P = 1 << g * 2 + 1, z = _ + g * 32, O = u + g * 64;
          for (let F = 0; F < 32; F++) {
            const ie = e[z + F], oe = e[w + F];
            t[O + F] = x * ((ie & 15) + (oe & q ? 16 : 0)) - B, t[O + 32 + F] = A * ((ie >> 4) + (oe & P ? 16 : 0)) - M;
          }
        }
      }
      return;
    }
    case U.Q6_K: {
      const c = r / 256;
      for (let d = 0; d < c; d++) {
        const h = n + d * 210, m = N(e, h + 208), b = d * 256;
        for (let p = 0; p < 2; p++) {
          const w = h + p * 64, _ = h + 128 + p * 32, u = h + 192 + p * 8, g = b + p * 128;
          for (let f = 0; f < 32; f++) {
            const y = f >> 4, k = e[w + f], S = e[w + f + 32], x = e[_ + f], B = (k & 15 | (x >> 0 & 3) << 4) - 32, A = (S & 15 | (x >> 2 & 3) << 4) - 32, M = (k >> 4 | (x >> 4 & 3) << 4) - 32, q = (S >> 4 | (x >> 6 & 3) << 4) - 32, P = e[u + y + 0], z = e[u + y + 2], O = e[u + y + 4], F = e[u + y + 6];
            t[g + f] = m * (P >= 128 ? P - 256 : P) * B, t[g + f + 32] = m * (z >= 128 ? z - 256 : z) * A, t[g + f + 64] = m * (O >= 128 ? O - 256 : O) * M, t[g + f + 96] = m * (F >= 128 ? F - 256 : F) * q;
          }
        }
      }
      return;
    }
    default:
      throw new Error(`Unsupported GGML type in dequantizeRowJS: ${a}`);
  }
}
function _e(a, e, s, r) {
  const t = a.length, i = new Float32Array(a);
  if (e.repeatPenalty && e.repeatPenalty !== 1 && s.length > 0) {
    const f = e.repeatPenalty;
    for (const y of s)
      y >= 0 && y < t && (i[y] = i[y] > 0 ? i[y] / f : i[y] * f);
  }
  if (e.temperature <= 1e-6 || e.topK === 1) {
    let f = 0, y = -1 / 0;
    for (let k = 0; k < t; k++)
      i[k] > y && (y = i[k], f = k);
    return { token: f, nextSeed: r };
  }
  let o = -1 / 0;
  for (let f = 0; f < t; f++)
    i[f] > o && (o = i[f]);
  const l = o - 20 * e.temperature, n = [];
  for (let f = 0; f < t; f++)
    i[f] >= l && n.push({ id: f, val: i[f] });
  n.sort((f, y) => y.val - f.val);
  const c = e.topK > 0 ? Math.min(e.topK, n.length) : Math.min(256, n.length);
  n.length = Math.max(1, c);
  const d = 1 / e.temperature, h = n[0].val;
  let m = 0;
  for (const f of n)
    f.val = Math.exp((f.val - h) * d), m += f.val;
  for (const f of n) f.val /= m;
  if (e.minP > 0 && e.minP < 1) {
    const f = n[0].val * e.minP;
    let y = 1;
    for (; y < n.length && n[y].val >= f; ) y++;
    n.length = y;
  }
  if (e.topP > 0 && e.topP < 1) {
    let f = 0, y = 0;
    for (let k = 0; k < n.length && (f += n[k].val, y = k + 1, !(f >= e.topP)); k++)
      ;
    n.length = Math.max(1, y);
  }
  let b = r === 0n ? 0x9e3779b97f4a7c15n : r;
  b ^= b >> 12n, b ^= b << 25n & 0xffffffffffffffffn, b ^= b >> 27n;
  const p = b * 0x2545f4914f6cdd1dn & 0xffffffffffffffffn, w = Number(p >> 40n) / (1 << 24);
  let _ = 0;
  for (const f of n) _ += f.val;
  const u = w * _;
  let g = 0;
  for (const f of n)
    if (g += f.val, u <= g)
      return { token: f.id, nextSeed: b };
  return { token: n[n.length - 1].id, nextSeed: b };
}
const ot = 32768;
class nt {
  kind = "webgpu";
  deviceLabel = "WebGPU";
  device;
  config;
  pipelines = /* @__PURE__ */ new Map();
  allBuffers = [];
  tokEmbRaw = null;
  tokEmbType = U.Q4_K;
  tokEmbGpu = null;
  outputNorm;
  lmHead = null;
  layers = [];
  // Reusable GPU activation scratch buffers
  bufX;
  bufXb;
  bufXb2;
  bufQ;
  bufK;
  bufV;
  bufScores;
  bufHb;
  bufHb2;
  bufLogits;
  bufReadback;
  ropeUniform;
  gqaUniform;
  hostEmbRow;
  lastLogits = null;
  rngState = 0x123456789abcdef0n;
  uniformCache = /* @__PURE__ */ new Map();
  // Pre-compiled dispatch graphs (built once in finalizeModel -> zero GC per token!)
  bodyDispatches = [];
  headDispatches = [];
  async initModel(e) {
    if (typeof navigator > "u" || !navigator.gpu)
      throw new Error("WebGPU is not available in this environment");
    const s = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance"
    });
    if (!s)
      throw new Error("Failed to acquire a WebGPU adapter");
    const r = s.info;
    this.deviceLabel = r?.description || r?.vendor || "WebGPU GPU", this.device = await s.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: s.limits.maxStorageBufferBindingSize,
        maxBufferSize: s.limits.maxBufferSize
      }
    }), this.device.addEventListener("uncapturederror", (n) => {
      console.error("[WIRP WebGPU uncaptured error]", n.error?.message);
    }), this.config = e, this.hostEmbRow = new Float32Array(e.hiddenSize), await this.compilePipelines();
    const t = e.nHeads * e.headDim, i = e.nKvHeads * e.headDim, o = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this.bufX = this.createBuf(e.hiddenSize * 4, o), this.bufXb = this.createBuf(e.hiddenSize * 4, o), this.bufXb2 = this.createBuf(Math.max(t, e.hiddenSize) * 4, o), this.bufQ = this.createBuf(t * 4, o), this.bufK = this.createBuf(i * 4, o), this.bufV = this.createBuf(i * 4, o), this.bufScores = this.createBuf(e.nHeads * e.contextLength * 4, o), this.bufHb = this.createBuf(e.intermediateSize * 4, o), this.bufHb2 = this.createBuf(e.intermediateSize * 4, o), this.bufLogits = this.createBuf(e.vocabSize * 4, o), this.bufReadback = this.createBuf(
      e.vocabSize * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    ), this.ropeUniform = this.createBuf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), this.gqaUniform = this.createBuf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const l = e.nKvHeads * e.contextLength * e.headDim * 4;
    this.layers = [];
    for (let n = 0; n < e.nLayers; n++)
      this.layers.push({
        kCache: this.createBuf(l, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
        vCache: this.createBuf(l, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
      });
  }
  createBuf(e, s) {
    const r = Math.max(4, Math.ceil(e / 4) * 4), t = this.device.createBuffer({ size: r, usage: s });
    return this.allBuffers.push(t), t;
  }
  uploadRawBuffer(e) {
    const s = Math.max(4, Math.ceil(e.byteLength / 4) * 4), r = this.createBuf(s, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    if (e.byteLength === s && e.byteOffset % 4 === 0)
      this.device.queue.writeBuffer(r, 0, e.buffer, e.byteOffset, e.byteLength);
    else {
      const t = new Uint8Array(s);
      t.set(e), this.device.queue.writeBuffer(r, 0, t);
    }
    return r;
  }
  uploadF32Array(e) {
    const s = this.createBuf(e.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    return this.device.queue.writeBuffer(s, 0, e.buffer, e.byteOffset, e.byteLength), s;
  }
  async compilePipelines() {
    const e = {
      [`mv_${U.Q4_K}`]: He,
      [`mv_${U.Q5_K}`]: We,
      [`mv_${U.Q6_K}`]: Ge,
      [`mv_${U.Q8_0}`]: je,
      [`mv_${U.Q4_0}`]: Xe,
      [`mv_${U.Q4_1}`]: Ye,
      [`mv_${U.Q5_0}`]: Ve,
      [`mv_${U.F16}`]: Je,
      [`mv_${U.F32}`]: Ze,
      rmsnorm: et,
      rmsnorm_inplace: tt,
      rope_kv: rt,
      gqa: st,
      swiglu: at,
      add: it
    };
    await Promise.all(
      Object.entries(e).map(async ([s, r]) => {
        const t = this.device.createShaderModule({ label: `wirp_${s}`, code: r }), o = (await t.getCompilationInfo()).messages.filter((n) => n.type === "error");
        if (o.length > 0)
          throw new Error(
            `WGSL compilation failed for ${s}: ${o.map((n) => `L${n.lineNum}: ${n.message}`).join("; ")}`
          );
        const l = await this.device.createComputePipelineAsync({
          label: `wirp_pipe_${s}`,
          layout: "auto",
          compute: { module: t, entryPoint: "main" }
        });
        this.pipelines.set(s, l);
      })
    );
  }
  getStaticUniform(e, s) {
    let r = this.uniformCache.get(e);
    return r || (r = this.createBuf(s.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), this.device.queue.writeBuffer(r, 0, s.buffer, s.byteOffset, s.byteLength), this.uniformCache.set(e, r)), r;
  }
  async uploadTensor(e, s, r, t, i, o) {
    const l = () => ({
      buffer: this.uploadRawBuffer(o),
      qtype: r,
      rows: t,
      cols: i
    });
    if (e === v.TokenEmbd) {
      this.tokEmbRaw = new Uint8Array(o), this.tokEmbType = r, this.tokEmbGpu = l();
      return;
    }
    if (e === v.OutputNorm) {
      this.outputNorm = this.uploadF32Array(I(r, o, Math.max(t, i)));
      return;
    }
    if (e === v.OutputHead) {
      this.lmHead = l();
      return;
    }
    const n = this.layers[s];
    if (n)
      switch (e) {
        case v.AttnNorm:
          n.attnNorm = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.AttnQ:
          n.wq = l();
          break;
        case v.AttnK:
          n.wk = l();
          break;
        case v.AttnV:
          n.wv = l();
          break;
        case v.AttnO:
          n.wo = l();
          break;
        case v.AttnQBias:
          n.bq = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.AttnKBias:
          n.bk = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.AttnVBias:
          n.bv = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.AttnQNorm:
          n.qNorm = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.AttnKNorm:
          n.kNorm = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.FfnNorm:
          n.ffnNorm = this.uploadF32Array(I(r, o, Math.max(t, i)));
          break;
        case v.FfnGate:
          n.wGate = l();
          break;
        case v.FfnUp:
          n.wUp = l();
          break;
        case v.FfnDown:
          n.wDown = l();
          break;
      }
  }
  buildMatvec(e, s, r) {
    const t = this.pipelines.get(`mv_${e.qtype}`);
    if (!t) throw new Error(`No WebGPU shader for GGML type ${e.qtype}`);
    const i = Math.min(e.rows, ot), o = Math.ceil(e.rows / i), l = this.getStaticUniform(
      `mv_${e.rows}_${e.cols}_${i}`,
      new Uint32Array([e.rows, e.cols, i, 0])
    ), n = this.device.createBindGroup({
      layout: t.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: e.buffer } },
        { binding: 1, resource: { buffer: s } },
        { binding: 2, resource: { buffer: r } },
        { binding: 3, resource: { buffer: l } }
      ]
    });
    return { pipeline: t, bindGroup: n, x: i, y: o };
  }
  buildRmsNorm(e, s, r, t, i) {
    const o = new ArrayBuffer(16), l = new Uint32Array(o), n = new Float32Array(o);
    l[0] = t, l[1] = i, n[2] = this.config.rmsNormEps, l[3] = 0;
    const c = this.getStaticUniform(`rms_${t}_${i}`, new Uint8Array(o));
    if (e === r) {
      const m = this.pipelines.get("rmsnorm_inplace"), b = this.device.createBindGroup({
        layout: m.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: e } },
          { binding: 1, resource: { buffer: s } },
          { binding: 2, resource: { buffer: c } }
        ]
      });
      return { pipeline: m, bindGroup: b, x: i, y: 1 };
    }
    const d = this.pipelines.get("rmsnorm"), h = this.device.createBindGroup({
      layout: d.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: e } },
        { binding: 1, resource: { buffer: s } },
        { binding: 2, resource: { buffer: r } },
        { binding: 3, resource: { buffer: c } }
      ]
    });
    return { pipeline: d, bindGroup: h, x: i, y: 1 };
  }
  buildAdd(e, s, r) {
    const t = this.pipelines.get("add"), i = this.getStaticUniform(`add_${r}`, new Uint32Array([r, 0, 0, 0])), o = this.device.createBindGroup({
      layout: t.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: e } },
        { binding: 1, resource: { buffer: s } },
        { binding: 2, resource: { buffer: i } }
      ]
    });
    return { pipeline: t, bindGroup: o, x: Math.ceil(r / 64), y: 1 };
  }
  buildSwiGLU(e, s, r) {
    const t = this.pipelines.get("swiglu"), i = this.getStaticUniform(`swiglu_${r}`, new Uint32Array([r, 0, 0, 0])), o = this.device.createBindGroup({
      layout: t.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: e } },
        { binding: 1, resource: { buffer: s } },
        { binding: 2, resource: { buffer: i } }
      ]
    });
    return { pipeline: t, bindGroup: o, x: Math.ceil(r / 64), y: 1 };
  }
  async finalizeModel() {
    this.lmHead && this.tokEmbGpu && (this.tokEmbGpu.buffer.destroy(), this.tokEmbGpu = null);
    const e = this.config, s = e.nHeads * e.headDim, r = e.nKvHeads * e.headDim, t = this.pipelines.get("rope_kv"), i = this.pipelines.get("gqa"), o = Math.ceil(Math.max(e.nHeads * e.rotaryDim / 2, r) / 64);
    this.bodyDispatches = [];
    for (let n = 0; n < e.nLayers; n++) {
      const c = this.layers[n];
      this.bodyDispatches.push(
        this.buildRmsNorm(this.bufX, c.attnNorm, this.bufXb, e.hiddenSize, 1),
        this.buildMatvec(c.wq, this.bufXb, this.bufQ)
      ), c.bq && this.bodyDispatches.push(this.buildAdd(this.bufQ, c.bq, s)), this.bodyDispatches.push(this.buildMatvec(c.wk, this.bufXb, this.bufK)), c.bk && this.bodyDispatches.push(this.buildAdd(this.bufK, c.bk, r)), this.bodyDispatches.push(this.buildMatvec(c.wv, this.bufXb, this.bufV)), c.bv && this.bodyDispatches.push(this.buildAdd(this.bufV, c.bv, r)), c.qNorm && this.bodyDispatches.push(
        this.buildRmsNorm(this.bufQ, c.qNorm, this.bufQ, e.headDim, e.nHeads)
      ), c.kNorm && this.bodyDispatches.push(
        this.buildRmsNorm(this.bufK, c.kNorm, this.bufK, e.headDim, e.nKvHeads)
      ), this.bodyDispatches.push({
        pipeline: t,
        bindGroup: this.device.createBindGroup({
          layout: t.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.bufQ } },
            { binding: 1, resource: { buffer: this.bufK } },
            { binding: 2, resource: { buffer: this.bufV } },
            { binding: 3, resource: { buffer: c.kCache } },
            { binding: 4, resource: { buffer: c.vCache } },
            { binding: 5, resource: { buffer: this.ropeUniform } }
          ]
        }),
        x: o,
        y: 1
      }), this.bodyDispatches.push({
        pipeline: i,
        bindGroup: this.device.createBindGroup({
          layout: i.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.bufQ } },
            { binding: 1, resource: { buffer: c.kCache } },
            { binding: 2, resource: { buffer: c.vCache } },
            { binding: 3, resource: { buffer: this.bufXb2 } },
            { binding: 4, resource: { buffer: this.bufScores } },
            { binding: 5, resource: { buffer: this.gqaUniform } }
          ]
        }),
        x: e.nHeads,
        y: 1
      }), this.bodyDispatches.push(
        this.buildMatvec(c.wo, this.bufXb2, this.bufXb),
        this.buildAdd(this.bufX, this.bufXb, e.hiddenSize),
        this.buildRmsNorm(this.bufX, c.ffnNorm, this.bufXb, e.hiddenSize, 1),
        this.buildMatvec(c.wGate, this.bufXb, this.bufHb),
        this.buildMatvec(c.wUp, this.bufXb, this.bufHb2),
        this.buildSwiGLU(this.bufHb, this.bufHb2, e.intermediateSize),
        this.buildMatvec(c.wDown, this.bufHb, this.bufXb),
        this.buildAdd(this.bufX, this.bufXb, e.hiddenSize)
      );
    }
    this.headDispatches = [
      this.buildRmsNorm(this.bufX, this.outputNorm, this.bufXb, e.hiddenSize, 1)
    ];
    const l = this.lmHead ?? this.tokEmbGpu;
    l && this.headDispatches.push(this.buildMatvec(l, this.bufXb, this.bufLogits)), await this.device.queue.onSubmittedWorkDone();
  }
  resetKvCache() {
  }
  async forward(e, s, r) {
    const t = this.config, i = Math.min(s, t.contextLength - 1), o = i + 1;
    this.tokEmbRaw && (se(this.tokEmbType, this.tokEmbRaw, e, t.hiddenSize, this.hostEmbRow), this.device.queue.writeBuffer(
      this.bufX,
      0,
      this.hostEmbRow.buffer,
      this.hostEmbRow.byteOffset,
      this.hostEmbRow.byteLength
    ));
    const l = new ArrayBuffer(32), n = new Uint32Array(l), c = new Float32Array(l);
    n[0] = t.nHeads, n[1] = t.nKvHeads, n[2] = t.headDim, n[3] = t.rotaryDim, n[4] = i, n[5] = t.contextLength, n[6] = t.ropeNeox ? 1 : 0, c[7] = t.ropeFreqBase;
    const d = new ArrayBuffer(32), h = new Uint32Array(d), m = new Float32Array(d);
    h[0] = t.nHeads, h[1] = t.nKvHeads, h[2] = t.headDim, h[3] = o, h[4] = t.contextLength, m[5] = 1 / Math.sqrt(t.headDim), this.device.queue.writeBuffer(this.ropeUniform, 0, l), this.device.queue.writeBuffer(this.gqaUniform, 0, d);
    const b = this.device.createCommandEncoder(), p = b.beginComputePass();
    for (let _ = 0; _ < this.bodyDispatches.length; _++) {
      const u = this.bodyDispatches[_];
      p.setPipeline(u.pipeline), p.setBindGroup(0, u.bindGroup), p.dispatchWorkgroups(u.x, u.y, 1);
    }
    if (r)
      for (let _ = 0; _ < this.headDispatches.length; _++) {
        const u = this.headDispatches[_];
        p.setPipeline(u.pipeline), p.setBindGroup(0, u.bindGroup), p.dispatchWorkgroups(u.x, u.y, 1);
      }
    if (p.end(), r && b.copyBufferToBuffer(this.bufLogits, 0, this.bufReadback, 0, t.vocabSize * 4), this.device.queue.submit([b.finish()]), !r)
      return null;
    await this.bufReadback.mapAsync(GPUMapMode.READ);
    const w = new Float32Array(this.bufReadback.getMappedRange().slice(0));
    return this.bufReadback.unmap(), this.lastLogits = w, w;
  }
  sample(e, s) {
    if (!this.lastLogits) return 0;
    const { token: r, nextSeed: t } = _e(this.lastLogits, e, s, this.rngState);
    return this.rngState = t, r;
  }
  dispose() {
    for (const e of this.allBuffers)
      try {
        e.destroy();
      } catch {
      }
    this.allBuffers = [], this.uniformCache.clear(), this.bodyDispatches = [], this.headDispatches = [], this.tokEmbRaw = null, this.device?.destroy();
  }
}
async function ae(a) {
  let e;
  if (a.wasmBytes)
    e = a.wasmBytes instanceof Uint8Array ? a.wasmBytes.buffer.slice(
      a.wasmBytes.byteOffset,
      a.wasmBytes.byteOffset + a.wasmBytes.byteLength
    ) : a.wasmBytes;
  else {
    const r = a.simd ? "wirp_simd.wasm" : "wirp_scalar.wasm", t = typeof globalThis < "u" && typeof globalThis.location?.href == "string" ? globalThis.location.href : null, i = a.wasmUrl ?? (t ? new URL(`./wasm/${r}`, t).href : `/wasm/${r}`);
    if (typeof fetch < "u" && (typeof window < "u" || typeof self < "u")) {
      const o = await fetch(i);
      if (!o.ok)
        throw new Error(`Failed to fetch WIRP WASM binary from ${i}: HTTP ${o.status}`);
      e = await o.arrayBuffer();
    } else {
      const o = "node:fs/promises", l = "node:path", n = await import(
        /* @vite-ignore */
        o
      ), c = await import(
        /* @vite-ignore */
        l
      ), d = globalThis.process.cwd(), h = [
        c.resolve(d, "public/wasm", r),
        c.resolve(d, "dist/wasm", r)
      ];
      let m = null;
      for (const b of h)
        try {
          m = await n.readFile(b);
          break;
        } catch {
        }
      if (!m)
        throw new Error(
          `Could not locate ${r} in public/wasm or dist/wasm. Run "npm run build:wasm" first.`
        );
      e = m.buffer.slice(m.byteOffset, m.byteOffset + m.byteLength);
    }
  }
  const { instance: s } = await WebAssembly.instantiate(e, {});
  return s.exports;
}
class ce {
  kind;
  deviceLabel;
  simd;
  repackQ4K;
  wasmUrl;
  wasmBytes;
  wasm;
  handle = 0;
  config;
  recentPtr = 0;
  recentCap = 0;
  seedInitialized = !1;
  constructor(e) {
    this.simd = e?.simd ?? !0, this.repackQ4K = e?.repackQ4K ?? !0, this.wasmUrl = e?.wasmUrl, this.wasmBytes = e?.wasmBytes, this.kind = this.simd ? "wasm-simd" : "wasm-scalar", this.deviceLabel = this.simd ? "CPU (WASM SIMD128 + Q4_K Repack)" : "CPU (WASM Scalar Fallback)";
  }
  async initModel(e) {
    if (this.config = e, this.wasm = await ae({
      simd: this.simd,
      wasmUrl: this.wasmUrl,
      wasmBytes: this.wasmBytes
    }), this.handle = this.wasm.wirp_model_create(
      e.vocabSize,
      e.hiddenSize,
      e.intermediateSize,
      e.nLayers,
      e.nHeads,
      e.nKvHeads,
      e.headDim,
      e.rotaryDim,
      e.contextLength,
      e.rmsNormEps,
      e.ropeFreqBase,
      e.ropeNeox ? 1 : 0
    ), this.handle === 0)
      throw new Error("Failed to initialize WIRP WASM model");
  }
  async uploadTensor(e, s, r, t, i, o) {
    const l = o.byteLength, n = this.wasm.wirp_alloc(l);
    if (n === 0)
      throw new Error(`WASM OOM allocating ${l} bytes for tensor kind=${e} layer=${s}`);
    try {
      new Uint8Array(this.wasm.memory.buffer, n, l).set(o);
      const c = this.wasm.wirp_model_set_tensor(
        this.handle,
        e,
        s,
        r,
        t,
        i,
        n,
        l,
        this.repackQ4K ? 1 : 0
      );
      if (c !== 0)
        throw new Error(`wirp_model_set_tensor failed (code=${c}) for kind=${e}, layer=${s}`);
    } finally {
      this.wasm.wirp_free(n, l);
    }
  }
  async finalizeModel() {
  }
  resetKvCache() {
    this.handle && this.wasm.wirp_model_reset_kv(this.handle);
  }
  async forward(e, s, r) {
    const t = this.wasm.wirp_model_forward(
      this.handle,
      e,
      s,
      r ? 1 : 0
    );
    return !r || t === 0 ? null : new Float32Array(this.wasm.memory.buffer, t, this.config.vocabSize).slice();
  }
  sample(e, s) {
    e.seed !== void 0 && !this.seedInitialized && (this.wasm.wirp_model_set_seed(this.handle, e.seed >>> 0, 2654435769), this.seedInitialized = !0);
    let r = 0;
    const t = s.length;
    if (t > 0) {
      t > this.recentCap && (this.recentPtr && this.wasm.wirp_free(this.recentPtr, this.recentCap * 4), this.recentCap = Math.max(t, 128), this.recentPtr = this.wasm.wirp_alloc(this.recentCap * 4)), r = this.recentPtr;
      const i = new Uint32Array(this.wasm.memory.buffer, r, t);
      for (let o = 0; o < t; o++) i[o] = s[o];
    }
    return this.wasm.wirp_model_sample(
      this.handle,
      e.temperature,
      e.topK,
      e.topP,
      e.minP,
      e.repeatPenalty,
      r,
      t
    );
  }
  dispose() {
    this.recentPtr && (this.wasm.wirp_free(this.recentPtr, this.recentCap * 4), this.recentPtr = 0, this.recentCap = 0), this.handle && (this.wasm.wirp_model_destroy(this.handle), this.handle = 0);
  }
}
const L = 0, V = 1, pe = 2, we = 3, J = 4;
let E, X = 0, K = 0, D, ye, ve, Q = 0, H = 0, T = 0, W = 0;
const ke = /* @__PURE__ */ new Map();
function lt(a, e) {
  a > H && (Q && E.wirp_free(Q, H * 4), H = Math.max(a, 4096), Q = E.wirp_alloc(H * 4)), e > W && (T && E.wirp_free(T, W * 4), W = Math.max(e, 4096), T = E.wirp_alloc(W * 4));
}
function ct() {
  let a = Atomics.load(D, L);
  for (; ; ) {
    Atomics.wait(D, L, a), a = Atomics.load(D, L);
    const e = Atomics.load(D, V);
    if (e === 2)
      break;
    if (e === 1) {
      const s = Atomics.load(D, pe), r = Atomics.load(D, we), t = ke.get(s);
      if (t && t.rowCount > 0) {
        lt(r, t.rowCount), new Float32Array(E.memory.buffer, Q, r).set(ye.subarray(0, r)), E.wirp_shard_matvec(X, s, Q, r, T, t.rowCount);
        const o = new Float32Array(E.memory.buffer, T, t.rowCount);
        ve.set(o, t.rowStart);
      }
      Atomics.add(D, J, 1);
    }
  }
}
typeof self < "u" && typeof window > "u" && (self.onmessage = async (a) => {
  const e = a.data;
  if (e.type === "init") {
    K = e.workerId, E = await ae({ simd: e.simd, wasmUrl: e.wasmUrl }), X = E.wirp_shard_store_create();
    const s = e.sab;
    D = new Int32Array(s, 0, 16), ye = new Float32Array(s, e.xOffset, e.maxCols), ve = new Float32Array(s, e.yOffset, e.maxRows), self.postMessage({ type: "ready", workerId: K });
  } else if (e.type === "register") {
    const s = new Uint8Array(e.bytes), r = E.wirp_alloc(s.byteLength);
    new Uint8Array(E.memory.buffer, r, s.byteLength).set(s);
    const t = E.wirp_shard_register(
      X,
      e.slotId,
      e.qtype,
      e.rowCount,
      e.cols,
      r,
      s.byteLength,
      e.repackQ4K ? 1 : 0
    );
    if (E.wirp_free(r, s.byteLength), t !== 0) {
      self.postMessage({ type: "error", workerId: K, message: `register failed rc=${t}` });
      return;
    }
    ke.set(e.slotId, {
      rowStart: e.rowStart,
      rowCount: e.rowCount,
      cols: e.cols
    }), self.postMessage({ type: "registered", workerId: K, slotId: e.slotId });
  } else e.type === "enter_loop" && (self.postMessage({ type: "loop_entered", workerId: K }), ct(), Q && E.wirp_free(Q, H * 4), T && E.wirp_free(T, W * 4), E.wirp_shard_store_destroy(X), self.close());
});
class ut {
  kind = "wasm-simd-mt";
  deviceLabel;
  totalThreads;
  numWorkers;
  simd;
  repackQ4K;
  wasmUrl;
  config;
  localWasm;
  localStoreId = 0;
  localXPtr = 0;
  localYPtr = 0;
  localShards = /* @__PURE__ */ new Map();
  workers = [];
  sab;
  ctrl;
  xShared;
  yShared;
  genCounter = 0;
  nextSlotId = 1;
  loopStarted = !1;
  // Host-side lightweight state (norms, biases, FP16 KV cache, RoPE tables, scratch)
  tokEmbRaw = null;
  tokEmbType = U.Q4_K;
  tokEmbSlot = 0;
  outputNorm;
  lmHeadSlot = 0;
  layers = [];
  kCache;
  vCache;
  ropeCos;
  ropeSin;
  x;
  xb;
  xb2;
  q;
  k;
  v;
  att;
  hb;
  hb2;
  logits;
  rngState = 0x123456789abcdef0n;
  constructor(e) {
    const s = typeof navigator < "u" && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    this.totalThreads = Math.max(2, Math.min(e?.threads ?? s, 8)), this.numWorkers = this.totalThreads - 1, this.simd = e?.simd ?? !0, this.repackQ4K = e?.repackQ4K ?? !0, this.wasmUrl = e?.wasmUrl, this.deviceLabel = `CPU (${this.totalThreads} Threads WASM SIMD128 + Q4_K Repack)`;
  }
  async initModel(e) {
    if (typeof SharedArrayBuffer > "u" || typeof Worker > "u")
      throw new Error("WasmMtBackend requires SharedArrayBuffer and Web Workers (COOP/COEP headers)");
    this.config = e;
    const s = e.nHeads * e.headDim, r = e.nKvHeads * e.headDim, t = Math.max(e.hiddenSize, e.intermediateSize, s), i = Math.max(e.vocabSize, e.intermediateSize, s, e.hiddenSize), o = 64, l = Math.ceil(t * 4 / 64) * 64, n = Math.ceil(i * 4 / 64) * 64;
    this.sab = new SharedArrayBuffer(o + l + n), this.ctrl = new Int32Array(this.sab, 0, 16), this.xShared = new Float32Array(this.sab, o, t), this.yShared = new Float32Array(this.sab, o + l, i), this.localWasm = await ae({ simd: this.simd, wasmUrl: this.wasmUrl }), this.localStoreId = this.localWasm.wirp_shard_store_create(), this.localXPtr = this.localWasm.wirp_alloc(t * 4), this.localYPtr = this.localWasm.wirp_alloc(i * 4);
    const c = [];
    for (let b = 0; b < this.numWorkers; b++) {
      const p = new Worker(new URL(
        /* @vite-ignore */
        "/assets/wasm-worker-DzDu-fei.js",
        import.meta.url
      ), { type: "module" });
      this.workers.push(p), c.push(
        new Promise((w, _) => {
          const u = (g) => {
            g.data?.type === "ready" ? (p.removeEventListener("message", u), w()) : g.data?.type === "error" && (p.removeEventListener("message", u), _(new Error(g.data.message)));
          };
          p.addEventListener("message", u), p.postMessage({
            type: "init",
            workerId: b + 1,
            simd: this.simd,
            wasmUrl: this.wasmUrl,
            sab: this.sab,
            xOffset: o,
            yOffset: o + l,
            maxCols: t,
            maxRows: i
          });
        })
      );
    }
    await Promise.all(c), this.x = new Float32Array(e.hiddenSize), this.xb = new Float32Array(e.hiddenSize), this.xb2 = new Float32Array(Math.max(s, e.hiddenSize)), this.q = new Float32Array(s), this.k = new Float32Array(r), this.v = new Float32Array(r), this.att = new Float32Array(e.contextLength), this.hb = new Float32Array(e.intermediateSize), this.hb2 = new Float32Array(e.intermediateSize), this.logits = new Float32Array(e.vocabSize);
    const d = e.nLayers * e.nKvHeads * e.contextLength * e.headDim;
    this.kCache = new Uint16Array(d), this.vCache = new Uint16Array(d);
    const h = e.rotaryDim / 2;
    this.ropeCos = new Float32Array(e.contextLength * h), this.ropeSin = new Float32Array(e.contextLength * h);
    const m = new Float32Array(h);
    for (let b = 0; b < h; b++)
      m[b] = 1 / Math.pow(e.ropeFreqBase, 2 * b / e.rotaryDim);
    for (let b = 0; b < e.contextLength; b++) {
      const p = b * h;
      for (let w = 0; w < h; w++) {
        const _ = b * m[w];
        this.ropeCos[p + w] = Math.cos(_), this.ropeSin[p + w] = Math.sin(_);
      }
    }
    this.layers = Array.from({ length: e.nLayers }, () => ({}));
  }
  async registerShardedMatrix(e, s, r, t) {
    const i = this.nextSlotId++, o = Z[e], l = ee[e], n = r / o * l, c = Math.floor(s / this.totalThreads), d = Math.max(4, Math.floor(c / 4) * 4);
    let h = 0;
    const m = [];
    for (let b = 0; b < this.totalThreads; b++) {
      const p = h, w = b === this.totalThreads - 1 ? s : Math.min(s, p + d), _ = Math.max(0, w - p);
      h = w;
      const u = t.subarray(p * n, w * n);
      if (b === 0) {
        if (_ > 0) {
          const g = this.localWasm.wirp_alloc(u.byteLength);
          new Uint8Array(this.localWasm.memory.buffer, g, u.byteLength).set(u);
          const f = this.localWasm.wirp_shard_register(
            this.localStoreId,
            i,
            e,
            _,
            r,
            g,
            u.byteLength,
            this.repackQ4K ? 1 : 0
          );
          if (this.localWasm.wirp_free(g, u.byteLength), f !== 0) throw new Error(`Local shard register failed rc=${f}`);
        }
        this.localShards.set(i, { rowStart: p, rowCount: _, cols: r });
      } else {
        const g = this.workers[b - 1], f = u.slice();
        m.push(
          new Promise((y, k) => {
            const S = (x) => {
              x.data?.type === "registered" && x.data.slotId === i ? (g.removeEventListener("message", S), y()) : x.data?.type === "error" && (g.removeEventListener("message", S), k(new Error(x.data.message)));
            };
            g.addEventListener("message", S), g.postMessage(
              {
                type: "register",
                slotId: i,
                qtype: e,
                rowStart: p,
                rowCount: _,
                cols: r,
                repackQ4K: this.repackQ4K,
                bytes: f.buffer
              },
              [f.buffer]
            );
          })
        );
      }
    }
    return await Promise.all(m), i;
  }
  async uploadTensor(e, s, r, t, i, o) {
    if (e === v.TokenEmbd) {
      this.tokEmbRaw = new Uint8Array(o), this.tokEmbType = r, this.tokEmbSlot = await this.registerShardedMatrix(r, t, i, o);
      return;
    }
    if (e === v.OutputNorm) {
      this.outputNorm = I(r, o, Math.max(t, i));
      return;
    }
    if (e === v.OutputHead) {
      this.lmHeadSlot = await this.registerShardedMatrix(r, t, i, o);
      return;
    }
    const l = this.layers[s];
    if (l)
      switch (e) {
        case v.AttnNorm:
          l.attnNorm = I(r, o, Math.max(t, i));
          break;
        case v.AttnQ:
          l.wqSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
        case v.AttnK:
          l.wkSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
        case v.AttnV:
          l.wvSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
        case v.AttnO:
          l.woSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
        case v.AttnQBias:
          l.bq = I(r, o, Math.max(t, i));
          break;
        case v.AttnKBias:
          l.bk = I(r, o, Math.max(t, i));
          break;
        case v.AttnVBias:
          l.bv = I(r, o, Math.max(t, i));
          break;
        case v.AttnQNorm:
          l.qNorm = I(r, o, Math.max(t, i));
          break;
        case v.AttnKNorm:
          l.kNorm = I(r, o, Math.max(t, i));
          break;
        case v.FfnNorm:
          l.ffnNorm = I(r, o, Math.max(t, i));
          break;
        case v.FfnGate:
          l.wGateSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
        case v.FfnUp:
          l.wUpSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
        case v.FfnDown:
          l.wDownSlot = await this.registerShardedMatrix(r, t, i, o);
          break;
      }
  }
  async finalizeModel() {
    this.loopStarted || (await Promise.all(
      this.workers.map(
        (e) => new Promise((s) => {
          const r = (t) => {
            t.data?.type === "loop_entered" && (e.removeEventListener("message", r), s());
          };
          e.addEventListener("message", r), e.postMessage({ type: "enter_loop" });
        })
      )
    ), this.loopStarted = !0);
  }
  resetKvCache() {
    this.kCache.fill(0), this.vCache.fill(0);
  }
  /** Dispatch parallel matvec across main thread (shard 0) + N-1 workers (shards 1..N-1). */
  parallelMatvec(e, s, r, t, i) {
    this.xShared.set(s.subarray(0, r)), Atomics.store(this.ctrl, J, 0), Atomics.store(this.ctrl, pe, e), Atomics.store(this.ctrl, we, r), Atomics.store(this.ctrl, V, 1), this.genCounter += 1, Atomics.store(this.ctrl, L, this.genCounter), Atomics.notify(this.ctrl, L, this.numWorkers);
    const o = this.localShards.get(e);
    if (o && o.rowCount > 0) {
      new Float32Array(this.localWasm.memory.buffer, this.localXPtr, r).set(s.subarray(0, r)), this.localWasm.wirp_shard_matvec(
        this.localStoreId,
        e,
        this.localXPtr,
        r,
        this.localYPtr,
        o.rowCount
      );
      const l = new Float32Array(this.localWasm.memory.buffer, this.localYPtr, o.rowCount);
      this.yShared.set(l, o.rowStart);
    }
    for (; Atomics.load(this.ctrl, J) < this.numWorkers; )
      ;
    t.set(this.yShared.subarray(0, i));
  }
  rmsnorm(e, s, r, t, i) {
    let o = 0;
    for (let n = 0; n < t; n++) o += s[n] * s[n];
    const l = 1 / Math.sqrt(o / t + i);
    for (let n = 0; n < t; n++) e[n] = s[n] * l * r[n];
  }
  async forward(e, s, r) {
    const t = this.config, i = Math.min(s, t.contextLength - 1), o = i + 1, l = t.headDim, n = t.nHeads * l, c = t.nKvHeads * l, d = t.nHeads / t.nKvHeads, h = 1 / Math.sqrt(l), m = t.rotaryDim / 2, b = i * m;
    this.tokEmbRaw && se(this.tokEmbType, this.tokEmbRaw, e, t.hiddenSize, this.x);
    for (let w = 0; w < t.nLayers; w++) {
      const _ = this.layers[w];
      if (this.rmsnorm(this.xb, this.x, _.attnNorm, t.hiddenSize, t.rmsNormEps), this.parallelMatvec(_.wqSlot, this.xb, t.hiddenSize, this.q, n), _.bq) for (let u = 0; u < n; u++) this.q[u] += _.bq[u];
      if (this.parallelMatvec(_.wkSlot, this.xb, t.hiddenSize, this.k, c), _.bk) for (let u = 0; u < c; u++) this.k[u] += _.bk[u];
      if (this.parallelMatvec(_.wvSlot, this.xb, t.hiddenSize, this.v, c), _.bv) for (let u = 0; u < c; u++) this.v[u] += _.bv[u];
      if (_.qNorm)
        for (let u = 0; u < t.nHeads; u++) {
          const g = u * l, f = this.q.subarray(g, g + l);
          this.rmsnorm(f, f, _.qNorm, l, t.rmsNormEps);
        }
      if (_.kNorm)
        for (let u = 0; u < t.nKvHeads; u++) {
          const g = u * l, f = this.k.subarray(g, g + l);
          this.rmsnorm(f, f, _.kNorm, l, t.rmsNormEps);
        }
      if (t.ropeNeox) {
        for (let u = 0; u < t.nHeads; u++) {
          const g = u * l;
          for (let f = 0; f < m; f++) {
            const y = this.q[g + f], k = this.q[g + f + m], S = this.ropeCos[b + f], x = this.ropeSin[b + f];
            this.q[g + f] = y * S - k * x, this.q[g + f + m] = y * x + k * S;
          }
        }
        for (let u = 0; u < t.nKvHeads; u++) {
          const g = u * l;
          for (let f = 0; f < m; f++) {
            const y = this.k[g + f], k = this.k[g + f + m], S = this.ropeCos[b + f], x = this.ropeSin[b + f];
            this.k[g + f] = y * S - k * x, this.k[g + f + m] = y * x + k * S;
          }
        }
      } else {
        for (let u = 0; u < t.nHeads; u++) {
          const g = u * l;
          for (let f = 0; f < m; f++) {
            const y = this.q[g + 2 * f], k = this.q[g + 2 * f + 1], S = this.ropeCos[b + f], x = this.ropeSin[b + f];
            this.q[g + 2 * f] = y * S - k * x, this.q[g + 2 * f + 1] = y * x + k * S;
          }
        }
        for (let u = 0; u < t.nKvHeads; u++) {
          const g = u * l;
          for (let f = 0; f < m; f++) {
            const y = this.k[g + 2 * f], k = this.k[g + 2 * f + 1], S = this.ropeCos[b + f], x = this.ropeSin[b + f];
            this.k[g + 2 * f] = y * S - k * x, this.k[g + 2 * f + 1] = y * x + k * S;
          }
        }
      }
      for (let u = 0; u < t.nKvHeads; u++) {
        const g = u * l, f = ((w * t.nKvHeads + u) * t.contextLength + i) * l;
        for (let y = 0; y < l; y++)
          this.kCache[f + y] = le(this.k[g + y]), this.vCache[f + y] = le(this.v[g + y]);
      }
      this.xb2.fill(0, 0, n);
      for (let u = 0; u < t.nHeads; u++) {
        const g = Math.floor(u / d), f = u * l, y = (w * t.nKvHeads + g) * t.contextLength * l;
        let k = -1 / 0;
        for (let B = 0; B < o; B++) {
          const A = y + B * l;
          let M = 0;
          for (let P = 0; P < l; P++)
            M += this.q[f + P] * Y(this.kCache[A + P]);
          const q = M * h;
          this.att[B] = q, q > k && (k = q);
        }
        let S = 0;
        for (let B = 0; B < o; B++) {
          const A = Math.exp(this.att[B] - k);
          this.att[B] = A, S += A;
        }
        const x = 1 / S;
        for (let B = 0; B < o; B++) {
          const A = this.att[B] * x, M = y + B * l;
          for (let q = 0; q < l; q++)
            this.xb2[f + q] += A * Y(this.vCache[M + q]);
        }
      }
      this.parallelMatvec(_.woSlot, this.xb2, n, this.xb, t.hiddenSize);
      for (let u = 0; u < t.hiddenSize; u++) this.x[u] += this.xb[u];
      this.rmsnorm(this.xb, this.x, _.ffnNorm, t.hiddenSize, t.rmsNormEps), this.parallelMatvec(_.wGateSlot, this.xb, t.hiddenSize, this.hb, t.intermediateSize), this.parallelMatvec(_.wUpSlot, this.xb, t.hiddenSize, this.hb2, t.intermediateSize);
      for (let u = 0; u < t.intermediateSize; u++) {
        const g = this.hb[u];
        this.hb[u] = g / (1 + Math.exp(-g)) * this.hb2[u];
      }
      this.parallelMatvec(_.wDownSlot, this.hb, t.intermediateSize, this.xb, t.hiddenSize);
      for (let u = 0; u < t.hiddenSize; u++) this.x[u] += this.xb[u];
    }
    if (!r) return null;
    this.rmsnorm(this.xb, this.x, this.outputNorm, t.hiddenSize, t.rmsNormEps);
    const p = this.lmHeadSlot || this.tokEmbSlot;
    return this.parallelMatvec(p, this.xb, t.hiddenSize, this.logits, t.vocabSize), this.logits.slice();
  }
  sample(e, s) {
    const { token: r, nextSeed: t } = _e(this.logits, e, s, this.rngState);
    return this.rngState = t, r;
  }
  dispose() {
    this.loopStarted && this.ctrl && (Atomics.store(this.ctrl, V, 2), this.genCounter += 1, Atomics.store(this.ctrl, L, this.genCounter), Atomics.notify(this.ctrl, L, this.numWorkers), this.loopStarted = !1);
    for (const e of this.workers)
      e.terminate();
    this.workers = [], this.localWasm && this.localStoreId && (this.localWasm.wirp_shard_store_destroy(this.localStoreId), this.localStoreId = 0);
  }
}
const mt = [
  {
    id: "klyce-300m-q4km",
    label: "Klyce-300M Instruct (Q4_K_M)",
    params: "300M",
    sizeMB: 182,
    source: "klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf",
    description: "Verified fast 300M instruct model (182 MB) — 0.22s load, ideal for phones & no-GPU PCs."
  },
  {
    id: "smollm2-135m-q4km",
    label: "SmolLM2-135M Instruct (Q4_K_M)",
    params: "135M",
    sizeMB: 105,
    source: "bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q4_K_M.gguf",
    description: "Ultra-lightweight — runs effortlessly on 8-year-old phones."
  },
  {
    id: "smollm2-360m-q4km",
    label: "SmolLM2-360M Instruct (Q4_K_M)",
    params: "360M",
    sizeMB: 271,
    source: "bartowski/SmolLM2-360M-Instruct-GGUF:SmolLM2-360M-Instruct-Q4_K_M.gguf",
    description: "Sweet spot for mobile & no-GPU PCs — crisp chat quality in 271 MB."
  },
  {
    id: "qwen2.5-0.5b-q4km",
    label: "Qwen2.5-0.5B Instruct (Q4_K_M)",
    params: "0.5B",
    sizeMB: 398,
    source: "Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-q4_k_m.gguf",
    description: "Strong multilingual & reasoning model with QKV biases & NeoX RoPE."
  },
  {
    id: "qwen3-0.6b-q4km",
    label: "Qwen3-0.6B (Q4_K_M)",
    params: "0.6B",
    sizeMB: 484,
    source: "Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf",
    description: "Qwen3 architecture with per-head QK-Norm."
  },
  {
    id: "llama-3.2-1b-q4km",
    label: "Llama-3.2-1B Instruct (Q4_K_M)",
    params: "1.2B",
    sizeMB: 808,
    source: "bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    description: "Meta Llama 3.2 1B — blazing fast on WebGPU."
  }
];
class dt {
  backend = null;
  config = null;
  tokenizer = null;
  chatFormat = "chatml";
  loadStats = null;
  currentPos = 0;
  cachedTokens = [];
  get isLoaded() {
    return this.backend !== null && this.config !== null && this.tokenizer !== null;
  }
  get modelConfig() {
    return this.config;
  }
  get activeTokenizer() {
    return this.tokenizer;
  }
  get activeChatFormat() {
    return this.chatFormat;
  }
  get lastLoadStats() {
    return this.loadStats;
  }
  async loadModel(e, s = {}) {
    this.dispose();
    const r = $(), t = await Ie(e, {
      useCache: s.useCache ?? !0,
      onProgress: s.onProgress,
      signal: s.signal
    }), i = Me(t.header, s.maxContextLength), o = new Qe(t.header.metadata), l = Te(i, o), n = await Ke(), c = t.header.tensors.reduce((_, u) => Math.max(_, u.byteLength), 0);
    let d;
    s.backend && s.backend !== "auto" ? d = s.backend : n.webgpu && c <= n.webgpuMaxStorageBuffer ? d = "webgpu" : n.recommendedBackend === "wasm-simd-mt" ? d = "wasm-simd-mt" : n.wasmSimd ? d = "wasm-simd" : d = "wasm-scalar";
    const h = (_) => {
      switch (_) {
        case "webgpu":
          return new nt();
        case "wasm-simd-mt":
          return new ut({
            threads: s.threads,
            simd: !0,
            repackQ4K: s.repackQ4K ?? !0,
            wasmUrl: s.wasmUrl
          });
        case "wasm-simd":
          return new ce({
            simd: !0,
            repackQ4K: s.repackQ4K ?? !0,
            wasmUrl: s.wasmUrl,
            wasmBytes: s.wasmBytes
          });
        case "wasm-scalar":
          return new ce({
            simd: !1,
            repackQ4K: s.repackQ4K ?? !0,
            wasmUrl: s.wasmUrl,
            wasmBytes: s.wasmBytes
          });
      }
    };
    let m = h(d);
    try {
      await m.initModel(i);
    } catch (_) {
      if (s.backend && s.backend !== "auto")
        throw _;
      const u = n.wasmSimd ? "wasm-simd" : "wasm-scalar";
      m = h(u), await m.initModel(i);
    }
    const b = t.header.tensors.length;
    let p = 0;
    for (let _ = 0; _ < b; _++) {
      if (s.signal?.aborted)
        throw m.dispose(), new DOMException("Model load aborted", "AbortError");
      const u = t.header.tensors[_], g = Ue(u.name);
      if (!g) continue;
      if (!xe.has(u.type))
        throw m.dispose(), new Error(
          `Tensor "${u.name}" uses unsupported GGML quant type ${ue(u.type)}. Supported: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, F16, F32.`
        );
      const f = u.dims[0], y = u.nDims > 1 ? u.dims[1] : 1, k = await t.readTensor(u);
      await m.uploadTensor(g.kind, g.layer, u.type, y, f, k), p++, s.onProgress?.({
        phase: "uploading",
        loadedBytes: t.totalBytes,
        totalBytes: t.totalBytes,
        percent: Math.round((_ + 1) / b * 100),
        tensorIndex: _ + 1,
        tensorCount: b,
        tensorName: u.name,
        fromCache: t.fromCache
      });
    }
    await m.finalizeModel(), this.backend = m, this.config = i, this.tokenizer = o, this.chatFormat = l, this.currentPos = 0, this.cachedTokens = [];
    const w = {
      modelName: i.name,
      architecture: i.architecture,
      totalBytes: t.totalBytes,
      tensorCount: p,
      loadMs: $() - r,
      fromCache: t.fromCache,
      backend: m.kind,
      deviceLabel: m.deviceLabel
    };
    return this.loadStats = w, s.onProgress?.({
      phase: "ready",
      loadedBytes: t.totalBytes,
      totalBytes: t.totalBytes,
      percent: 100,
      tensorIndex: b,
      tensorCount: b,
      fromCache: t.fromCache
    }), w;
  }
  resetConversation() {
    this.currentPos = 0, this.cachedTokens = [], this.backend?.resetKvCache();
  }
  /**
   * Generate a completion from a raw text prompt with KV-cache prefix reuse!
   */
  async generate(e, s = {}) {
    if (!this.backend || !this.config || !this.tokenizer)
      throw new Error("No model loaded. Call loadModel() first.");
    const r = this.backend, t = this.config, i = this.tokenizer, o = s.maxTokens ?? 256, l = {
      temperature: s.temperature ?? 0.7,
      topK: s.topK ?? 40,
      topP: s.topP ?? 0.9,
      minP: s.minP ?? 0.05,
      repeatPenalty: s.repeatPenalty ?? 1.1,
      seed: s.seed
    }, n = i.encode(e);
    if (n.length === 0)
      throw new Error("Encoded prompt is empty");
    let c = 0;
    const d = Math.min(this.cachedTokens.length, n.length - 1);
    for (; c < d && this.cachedTokens[c] === n[c]; )
      c++;
    c === 0 && r.resetKvCache(), this.currentPos = c, this.cachedTokens = n.slice(0, c);
    const h = n.slice(c), m = $();
    for (let A = 0; A < h.length && !(s.signal?.aborted || this.currentPos >= t.contextLength - 1); A++) {
      const M = A === h.length - 1;
      await r.forward(h[A], this.currentPos, M), this.cachedTokens.push(h[A]), this.currentPos++;
    }
    const b = $(), p = Math.max(1e-3, b - m), w = [], _ = n.slice(-64), u = i.createStreamDecoder(!0);
    let g = "", f = p;
    const y = s.stopStrings ?? ["<|im_end|>", "<|eot_id|>", "</s>"];
    for (let A = 0; A < o && !(s.signal?.aborted || this.currentPos >= t.contextLength - 1); A++) {
      const M = r.sample(l, _);
      if (A === 0 && (f = $() - m), i.stopTokenIds.has(M))
        break;
      w.push(M), _.push(M), _.length > 64 && _.shift();
      const q = u.push(M);
      if (q) {
        g += q;
        let P = !1;
        for (const z of y)
          if (z && g.endsWith(z)) {
            g = g.slice(0, -z.length), P = !0;
            break;
          }
        if (P) break;
        s.onToken?.(q, M);
      }
      await r.forward(M, this.currentPos, !0), this.cachedTokens.push(M), this.currentPos++, A % 2 === 0 && typeof requestAnimationFrame < "u" && await new Promise((P) => setTimeout(P, 0));
    }
    const k = u.flush();
    k && (g += k, s.onToken?.(k, -1));
    const S = $(), x = Math.max(1e-3, S - b), B = Math.max(1e-3, S - m);
    return {
      text: g,
      tokenIds: w,
      stats: {
        backend: r.kind,
        deviceLabel: r.deviceLabel,
        promptTokens: h.length,
        generatedTokens: w.length,
        prefillMs: p,
        prefillTokPerSec: h.length / p * 1e3,
        ttftMs: f,
        decodeMs: x,
        decodeTokPerSec: w.length > 0 ? w.length / x * 1e3 : 0,
        totalMs: B
      }
    };
  }
  /**
   * High-level multi-turn Chat API with automatic GGUF chat template formatting
   * and prefix KV-cache reuse across turns.
   */
  async chat(e, s = {}) {
    if (!this.isLoaded)
      throw new Error("No model loaded. Call loadModel() first.");
    const r = Re(e, this.chatFormat, !0);
    return this.generate(r, s);
  }
  dispose() {
    this.backend?.dispose(), this.backend = null, this.config = null, this.tokenizer = null, this.currentPos = 0, this.cachedTokens = [];
  }
}
function bt() {
  return new dt();
}
export {
  U as GGMLType,
  Qe as GGUFTokenizer,
  mt as PRESET_MODELS,
  dt as WirpEngine,
  ht as clearModelCache,
  bt as createWirpEngine,
  Ke as detectCapabilities,
  Te as detectChatFormat,
  Me as extractModelConfig,
  Re as formatChatPrompt,
  ue as ggmlTypeName,
  ft as listCachedModels,
  fe as parseGGUFHeader,
  Ce as resolveModelUrl
};
//# sourceMappingURL=wirp.js.map
