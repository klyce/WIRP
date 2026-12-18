/**
 * GGUF v2 / v3 binary specification constants and TypeScript interfaces.
 */

export const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian
export const GGUF_DEFAULT_ALIGNMENT = 32;

export enum GGUFValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

export enum GGMLType {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  BF16 = 30,
}

export const GGML_BLOCK_SIZE: Record<number, number> = {
  [GGMLType.F32]: 1,
  [GGMLType.F16]: 1,
  [GGMLType.BF16]: 1,
  [GGMLType.Q4_0]: 32,
  [GGMLType.Q4_1]: 32,
  [GGMLType.Q5_0]: 32,
  [GGMLType.Q5_1]: 32,
  [GGMLType.Q8_0]: 32,
  [GGMLType.Q8_1]: 32,
  [GGMLType.Q2_K]: 256,
  [GGMLType.Q3_K]: 256,
  [GGMLType.Q4_K]: 256,
  [GGMLType.Q5_K]: 256,
  [GGMLType.Q6_K]: 256,
  [GGMLType.Q8_K]: 256,
};

export const GGML_TYPE_SIZE: Record<number, number> = {
  [GGMLType.F32]: 4,
  [GGMLType.F16]: 2,
  [GGMLType.BF16]: 2,
  [GGMLType.Q4_0]: 18,
  [GGMLType.Q4_1]: 20,
  [GGMLType.Q5_0]: 22,
  [GGMLType.Q5_1]: 24,
  [GGMLType.Q8_0]: 34,
  [GGMLType.Q8_1]: 36,
  [GGMLType.Q2_K]: 84,
  [GGMLType.Q3_K]: 110,
  [GGMLType.Q4_K]: 144,
  [GGMLType.Q5_K]: 176,
  [GGMLType.Q6_K]: 210,
  [GGMLType.Q8_K]: 292,
};

export const SUPPORTED_WIRP_TYPES = new Set<number>([
  GGMLType.F32,
  GGMLType.F16,
  GGMLType.Q4_0,
  GGMLType.Q4_1,
  GGMLType.Q5_0,
  GGMLType.Q8_0,
  GGMLType.Q4_K,
  GGMLType.Q5_K,
  GGMLType.Q6_K,
]);

export function ggmlTypeName(t: number): string {
  return GGMLType[t] ?? `UNKNOWN(${t})`;
}

/**
 * Computes the exact byte length of a GGML tensor.
 * In GGUF, `dims[0]` is the innermost (contiguous / columns) dimension.
 */
export function tensorByteSize(type: GGMLType, dims: number[]): number {
  const blockSize = GGML_BLOCK_SIZE[type];
  const typeSize = GGML_TYPE_SIZE[type];
  if (!blockSize || !typeSize) {
    throw new Error(`Unsupported GGML quantization type: ${ggmlTypeName(type)}`);
  }
  let elements = 1;
  for (const d of dims) elements *= d;
  return Math.ceil(elements / blockSize) * typeSize;
}

export interface GGUFTensorInfo {
  name: string;
  nDims: number;
  /** GGUF dims: dims[0] = cols (ne0), dims[1] = rows (ne1) */
  dims: number[];
  type: GGMLType;
  /** Byte offset relative to `tensorDataOffset` */
  offset: number;
  /** Byte length of the tensor payload */
  byteLength: number;
}

export interface ParsedGGUFHeader {
  version: number;
  tensorCount: number;
  kvCount: number;
  alignment: number;
  metadata: Record<string, unknown>;
  tensors: GGUFTensorInfo[];
  /** Absolute byte offset in the GGUF file where tensor data begins */
  tensorDataOffset: number;
}

export type ModelArchitecture = 'llama' | 'qwen2' | 'qwen3';

export interface ModelArchConfig {
  architecture: ModelArchitecture;
  name: string;
  vocabSize: number;
  hiddenSize: number;
  intermediateSize: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  rotaryDim: number;
  contextLength: number;
  rmsNormEps: number;
  ropeFreqBase: number;
  ropeNeox: boolean;
  bosTokenId: number;
  eosTokenId: number;
  addBosToken: boolean;
  chatTemplate?: string;
}

/** Numeric slot IDs matching Rust `wirp-wasm/src/lib.rs` */
export const enum TensorKind {
  TokenEmbd = 0,
  OutputNorm = 1,
  OutputHead = 2,
  AttnNorm = 10,
  AttnQ = 11,
  AttnK = 12,
  AttnV = 13,
  AttnO = 14,
  AttnQBias = 15,
  AttnKBias = 16,
  AttnVBias = 17,
  AttnQNorm = 18,
  AttnKNorm = 19,
  FfnNorm = 20,
  FfnGate = 21,
  FfnUp = 22,
  FfnDown = 23,
}

export interface MappedTensorSlot {
  kind: TensorKind;
  layer: number;
}
