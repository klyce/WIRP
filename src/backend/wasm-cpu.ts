/**
 * Single-instance WASM SIMD128 / Scalar CPU Backend.
 *
 * Runs the entire transformer forward pass inside a single Rust/WASM call
 * (zero JS-to-WASM boundary overhead per layer!) with:
 * - Load-time Q4_K weight repacking for 4-row-tiled SIMD128 matvec
 * - Dynamic Q8_K / Q8_0 integer activation quantization (`i32x4_dot_i16x8`)
 * - FP16 KV cache (half the RAM & 2x bandwidth on old phones)
 */

import { GGMLType, ModelArchConfig, TensorKind } from '../gguf/types';
import { BackendKind } from '../utils/capabilities';
import { InferenceBackend, SamplingParams } from './types';
import { loadWirpWasm, WirpWasmExports } from './wasm-loader';

export interface WasmCpuOptions {
  simd?: boolean;
  repackQ4K?: boolean;
  wasmUrl?: string;
  wasmBytes?: Uint8Array | ArrayBuffer;
}

export class WasmCpuBackend implements InferenceBackend {
  public readonly kind: BackendKind;
  public readonly deviceLabel: string;

  private readonly simd: boolean;
  private readonly repackQ4K: boolean;
  private readonly wasmUrl?: string;
  private readonly wasmBytes?: Uint8Array | ArrayBuffer;

  private wasm!: WirpWasmExports;
  private handle = 0;
  private config!: ModelArchConfig;
  private recentPtr = 0;
  private recentCap = 0;
  private seedInitialized = false;

  constructor(options?: WasmCpuOptions) {
    this.simd = options?.simd ?? true;
    this.repackQ4K = options?.repackQ4K ?? true;
    this.wasmUrl = options?.wasmUrl;
    this.wasmBytes = options?.wasmBytes;
    this.kind = this.simd ? 'wasm-simd' : 'wasm-scalar';
    this.deviceLabel = this.simd
      ? 'CPU (WASM SIMD128 + Q4_K Repack)'
      : 'CPU (WASM Scalar Fallback)';
  }

  public async initModel(config: ModelArchConfig): Promise<void> {
    this.config = config;
    this.wasm = await loadWirpWasm({
      simd: this.simd,
      wasmUrl: this.wasmUrl,
      wasmBytes: this.wasmBytes,
    });

    this.handle = this.wasm.wirp_model_create(
      config.vocabSize,
      config.hiddenSize,
      config.intermediateSize,
      config.nLayers,
      config.nHeads,
      config.nKvHeads,
      config.headDim,
      config.rotaryDim,
      config.contextLength,
      config.rmsNormEps,
      config.ropeFreqBase,
      config.ropeNeox ? 1 : 0,
    );

    if (this.handle === 0) {
      throw new Error('Failed to initialize WIRP WASM model');
    }
  }

  public async uploadTensor(
    kind: TensorKind,
    layer: number,
    qtype: GGMLType,
    rows: number,
    cols: number,
    bytes: Uint8Array,
  ): Promise<void> {
    const byteLen = bytes.byteLength;
    const ptr = this.wasm.wirp_alloc(byteLen);
    if (ptr === 0) {
      throw new Error(`WASM OOM allocating ${byteLen} bytes for tensor kind=${kind} layer=${layer}`);
    }

    try {
      // Copy tensor bytes directly into WASM linear memory
      new Uint8Array(this.wasm.memory.buffer, ptr, byteLen).set(bytes);
      const rc = this.wasm.wirp_model_set_tensor(
        this.handle,
        kind,
        layer,
        qtype,
        rows,
        cols,
        ptr,
        byteLen,
        this.repackQ4K ? 1 : 0,
      );
      if (rc !== 0) {
        throw new Error(`wirp_model_set_tensor failed (code=${rc}) for kind=${kind}, layer=${layer}`);
      }
    } finally {
      this.wasm.wirp_free(ptr, byteLen);
    }
  }

  public async finalizeModel(): Promise<void> {
    // Nothing additional required; weights are already repacked in Rust linear memory.
  }

  public resetKvCache(): void {
    if (this.handle) {
      this.wasm.wirp_model_reset_kv(this.handle);
    }
  }

  public async forward(
    tokenId: number,
    pos: number,
    computeLogits: boolean,
  ): Promise<Float32Array | null> {
    const logitsPtr = this.wasm.wirp_model_forward(
      this.handle,
      tokenId,
      pos,
      computeLogits ? 1 : 0,
    );
    if (!computeLogits || logitsPtr === 0) {
      return null;
    }
    return new Float32Array(this.wasm.memory.buffer, logitsPtr, this.config.vocabSize).slice();
  }

  public sample(params: SamplingParams, recentTokens: number[]): number {
    if (params.seed !== undefined && !this.seedInitialized) {
      this.wasm.wirp_model_set_seed(this.handle, params.seed >>> 0, 0x9e3779b9);
      this.seedInitialized = true;
    }

    let ptr = 0;
    const len = recentTokens.length;
    if (len > 0) {
      if (len > this.recentCap) {
        if (this.recentPtr) this.wasm.wirp_free(this.recentPtr, this.recentCap * 4);
        this.recentCap = Math.max(len, 128);
        this.recentPtr = this.wasm.wirp_alloc(this.recentCap * 4);
      }
      ptr = this.recentPtr;
      const view = new Uint32Array(this.wasm.memory.buffer, ptr, len);
      for (let i = 0; i < len; i++) view[i] = recentTokens[i];
    }

    return this.wasm.wirp_model_sample(
      this.handle,
      params.temperature,
      params.topK,
      params.topP,
      params.minP,
      params.repeatPenalty,
      ptr,
      len,
    );
  }

  public dispose(): void {
    if (this.recentPtr) {
      this.wasm.wirp_free(this.recentPtr, this.recentCap * 4);
      this.recentPtr = 0;
      this.recentCap = 0;
    }
    if (this.handle) {
      this.wasm.wirp_model_destroy(this.handle);
      this.handle = 0;
    }
  }
}
