/**
 * Streaming-friendly GGUF v2 / v3 header parser and architecture config extractor.
 */

import {
  GGMLType,
  GGUF_DEFAULT_ALIGNMENT,
  GGUF_MAGIC,
  GGUFValueType,
  MappedTensorSlot,
  ModelArchConfig,
  ModelArchitecture,
  ParsedGGUFHeader,
  TensorKind,
  GGUFTensorInfo,
  tensorByteSize,
} from './types';

const utf8Decoder = new TextDecoder('utf-8');

export class IncompleteHeaderError extends Error {
  constructor(public readonly minBytesNeeded: number) {
    super(`GGUF header truncated; need at least ${minBytesNeeded} bytes`);
    this.name = 'IncompleteHeaderError';
  }
}

class BinaryReader {
  private view: DataView;
  private bytes: Uint8Array;
  public offset = 0;

  constructor(buffer: ArrayBuffer | Uint8Array) {
    if (buffer instanceof Uint8Array) {
      this.bytes = buffer;
      this.view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    } else {
      this.bytes = new Uint8Array(buffer);
      this.view = new DataView(buffer);
    }
  }

  private ensure(n: number): void {
    if (this.offset + n > this.bytes.byteLength) {
      throw new IncompleteHeaderError(this.offset + n);
    }
  }

  readU8(): number {
    this.ensure(1);
    const v = this.view.getUint8(this.offset);
    this.offset += 1;
    return v;
  }

  readI8(): number {
    this.ensure(1);
    const v = this.view.getInt8(this.offset);
    this.offset += 1;
    return v;
  }

  readU16(): number {
    this.ensure(2);
    const v = this.view.getUint16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readI16(): number {
    this.ensure(2);
    const v = this.view.getInt16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readU32(): number {
    this.ensure(4);
    const v = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readI32(): number {
    this.ensure(4);
    const v = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readF32(): number {
    this.ensure(4);
    const v = this.view.getFloat32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readF64(): number {
    this.ensure(8);
    const v = this.view.getFloat64(this.offset, true);
    this.offset += 8;
    return v;
  }

  readU64(): number {
    this.ensure(8);
    const lo = this.view.getUint32(this.offset, true);
    const hi = this.view.getUint32(this.offset + 4, true);
    this.offset += 8;
    return hi * 0x1_0000_0000 + lo;
  }

  readI64(): number {
    this.ensure(8);
    const big = this.view.getBigInt64(this.offset, true);
    this.offset += 8;
    return Number(big);
  }

  readString(): string {
    const len = this.readU64();
    this.ensure(len);
    const slice = this.bytes.subarray(this.offset, this.offset + len);
    this.offset += len;
    return utf8Decoder.decode(slice);
  }

  readValue(type: GGUFValueType): unknown {
    switch (type) {
      case GGUFValueType.UINT8:
        return this.readU8();
      case GGUFValueType.INT8:
        return this.readI8();
      case GGUFValueType.UINT16:
        return this.readU16();
      case GGUFValueType.INT16:
        return this.readI16();
      case GGUFValueType.UINT32:
        return this.readU32();
      case GGUFValueType.INT32:
        return this.readI32();
      case GGUFValueType.FLOAT32:
        return this.readF32();
      case GGUFValueType.BOOL:
        return this.readU8() !== 0;
      case GGUFValueType.STRING:
        return this.readString();
      case GGUFValueType.UINT64:
        return this.readU64();
      case GGUFValueType.INT64:
        return this.readI64();
      case GGUFValueType.FLOAT64:
        return this.readF64();
      case GGUFValueType.ARRAY: {
        const elemType = this.readU32() as GGUFValueType;
        const count = this.readU64();
        // Fast paths for numeric arrays (e.g., tokenizer.ggml.scores / token_type)
        if (elemType === GGUFValueType.FLOAT32) {
          this.ensure(count * 4);
          const arr = new Float32Array(count);
          for (let i = 0; i < count; i++) arr[i] = this.readF32();
          return arr;
        }
        if (elemType === GGUFValueType.INT32) {
          this.ensure(count * 4);
          const arr = new Int32Array(count);
          for (let i = 0; i < count; i++) arr[i] = this.readI32();
          return arr;
        }
        if (elemType === GGUFValueType.UINT32) {
          this.ensure(count * 4);
          const arr = new Uint32Array(count);
          for (let i = 0; i < count; i++) arr[i] = this.readU32();
          return arr;
        }
        const out = new Array<unknown>(count);
        for (let i = 0; i < count; i++) {
          out[i] = this.readValue(elemType);
        }
        return out;
      }
      default:
        throw new Error(`Unknown GGUF metadata value type: ${type}`);
    }
  }
}

/**
 * Parse GGUF v2 or v3 header & tensor table from a buffer containing at least the header.
 * Throws `IncompleteHeaderError` if the buffer is too small so streaming loaders can expand the Range fetch.
 */
export function parseGGUFHeader(buffer: ArrayBuffer | Uint8Array): ParsedGGUFHeader {
  const reader = new BinaryReader(buffer);

  const magic = reader.readU32();
  if (magic !== GGUF_MAGIC) {
    throw new Error(
      `Invalid GGUF magic: 0x${magic.toString(16)} (expected 0x${GGUF_MAGIC.toString(16)})`,
    );
  }

  const version = reader.readU32();
  if (version < 2 || version > 3) {
    throw new Error(`Unsupported GGUF version ${version} (supported: v2, v3)`);
  }

  const tensorCount = reader.readU64();
  const kvCount = reader.readU64();

  const metadata: Record<string, unknown> = {};
  for (let i = 0; i < kvCount; i++) {
    const key = reader.readString();
    const valType = reader.readU32() as GGUFValueType;
    metadata[key] = reader.readValue(valType);
  }

  const tensors: GGUFTensorInfo[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = reader.readString();
    const nDims = reader.readU32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) {
      dims.push(reader.readU64());
    }
    const type = reader.readU32() as GGMLType;
    const offset = reader.readU64();
    const byteLength = tensorByteSize(type, dims);
    tensors.push({ name, nDims, dims, type, offset, byteLength });
  }

  const alignment =
    typeof metadata['general.alignment'] === 'number'
      ? (metadata['general.alignment'] as number)
      : GGUF_DEFAULT_ALIGNMENT;

  const rem = reader.offset % alignment;
  const tensorDataOffset = rem === 0 ? reader.offset : reader.offset + (alignment - rem);

  return {
    version,
    tensorCount,
    kvCount,
    alignment,
    metadata,
    tensors,
    tensorDataOffset,
  };
}

/**
 * Extract normalized transformer architecture config from parsed GGUF metadata.
 */
export function extractModelConfig(
  header: ParsedGGUFHeader,
  maxContextOverride?: number,
): ModelArchConfig {
  const m = header.metadata;
  const rawArch = String(m['general.architecture'] ?? 'llama').toLowerCase();

  let architecture: ModelArchitecture;
  if (rawArch === 'qwen3') {
    architecture = 'qwen3';
  } else if (rawArch === 'qwen2') {
    architecture = 'qwen2';
  } else if (rawArch === 'llama') {
    architecture = 'llama';
  } else {
    throw new Error(
      `Unsupported model architecture "${rawArch}". WIRP v1 supports: llama (SmolLM2/TinyLlama/Llama-3), qwen2 (Qwen2/2.5), qwen3.`,
    );
  }

  const getNum = (suffix: string, fallback?: number): number => {
    const v = m[`${rawArch}.${suffix}`];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (fallback !== undefined) return fallback;
    throw new Error(`Missing required GGUF metadata key: ${rawArch}.${suffix}`);
  };

  const tokens = m['tokenizer.ggml.tokens'] as string[] | undefined;
  const embTensor = header.tensors.find((t) => t.name === 'token_embd.weight');
  const vocabSize =
    (typeof m[`${rawArch}.vocab_size`] === 'number'
      ? (m[`${rawArch}.vocab_size`] as number)
      : undefined) ??
    tokens?.length ??
    embTensor?.dims[1] ??
    32000;

  const hiddenSize = getNum('embedding_length');
  const intermediateSize = getNum('feed_forward_length');
  const nLayers = getNum('block_count');
  const nHeads = getNum('attention.head_count');
  const nKvHeads = getNum('attention.head_count_kv', nHeads);
  const headDim = getNum('attention.key_length', Math.floor(hiddenSize / nHeads));
  const rotaryDim = getNum('rope.dimension_count', headDim);
  const nativeCtx = getNum('context_length', 2048);
  const contextLength = maxContextOverride
    ? Math.min(nativeCtx, maxContextOverride)
    : Math.min(nativeCtx, 4096); // keep mobile KV cache sane by default
  const rmsNormEps = getNum('attention.layer_norm_rms_epsilon', 1e-5);
  const ropeFreqBase = getNum('rope.freq_base', architecture === 'llama' ? 10000.0 : 1000000.0);

  // Qwen2 / Qwen2.5 / Qwen3 use NeoX (split-half) RoPE; Llama / SmolLM2 use interleaved RoPE
  const ropeNeox = architecture === 'qwen2' || architecture === 'qwen3';

  const bosTokenId =
    typeof m['tokenizer.ggml.bos_token_id'] === 'number'
      ? (m['tokenizer.ggml.bos_token_id'] as number)
      : 1;
  const eosTokenId =
    typeof m['tokenizer.ggml.eos_token_id'] === 'number'
      ? (m['tokenizer.ggml.eos_token_id'] as number)
      : 2;
  const addBosToken =
    typeof m['tokenizer.ggml.add_bos_token'] === 'boolean'
      ? (m['tokenizer.ggml.add_bos_token'] as boolean)
      : architecture === 'llama';

  return {
    architecture,
    name: String(m['general.name'] ?? `${architecture}-${nLayers}L`),
    vocabSize,
    hiddenSize,
    intermediateSize,
    nLayers,
    nHeads,
    nKvHeads,
    headDim,
    rotaryDim,
    contextLength,
    rmsNormEps,
    ropeFreqBase,
    ropeNeox,
    bosTokenId,
    eosTokenId,
    addBosToken,
    chatTemplate:
      typeof m['tokenizer.chat_template'] === 'string'
        ? (m['tokenizer.chat_template'] as string)
        : undefined,
  };
}

/**
 * Maps a GGUF tensor name to WIRP's `(TensorKind, layer)` slot.
 * Returns `null` for non-inference metadata tensors (e.g. `rope_freqs.weight`).
 */
export function mapTensorNameToSlot(name: string): MappedTensorSlot | null {
  if (name === 'token_embd.weight') return { kind: TensorKind.TokenEmbd, layer: 0 };
  if (name === 'output_norm.weight') return { kind: TensorKind.OutputNorm, layer: 0 };
  if (name === 'output.weight') return { kind: TensorKind.OutputHead, layer: 0 };

  const match = /^blk\.(\d+)\.(.+)$/.exec(name);
  if (!match) return null;

  const layer = parseInt(match[1], 10);
  const suffix = match[2];

  switch (suffix) {
    case 'attn_norm.weight':
      return { kind: TensorKind.AttnNorm, layer };
    case 'attn_q.weight':
      return { kind: TensorKind.AttnQ, layer };
    case 'attn_k.weight':
      return { kind: TensorKind.AttnK, layer };
    case 'attn_v.weight':
      return { kind: TensorKind.AttnV, layer };
    case 'attn_output.weight':
      return { kind: TensorKind.AttnO, layer };
    case 'attn_q.bias':
      return { kind: TensorKind.AttnQBias, layer };
    case 'attn_k.bias':
      return { kind: TensorKind.AttnKBias, layer };
    case 'attn_v.bias':
      return { kind: TensorKind.AttnVBias, layer };
    case 'attn_q_norm.weight':
      return { kind: TensorKind.AttnQNorm, layer };
    case 'attn_k_norm.weight':
      return { kind: TensorKind.AttnKNorm, layer };
    case 'ffn_norm.weight':
      return { kind: TensorKind.FfnNorm, layer };
    case 'ffn_gate.weight':
      return { kind: TensorKind.FfnGate, layer };
    case 'ffn_up.weight':
      return { kind: TensorKind.FfnUp, layer };
    case 'ffn_down.weight':
      return { kind: TensorKind.FfnDown, layer };
    default:
      return null;
  }
}
