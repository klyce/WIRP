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
export interface WasmCpuOptions {
    simd?: boolean;
    repackQ4K?: boolean;
    wasmUrl?: string;
    wasmBytes?: Uint8Array | ArrayBuffer;
}
export declare class WasmCpuBackend implements InferenceBackend {
    readonly kind: BackendKind;
    readonly deviceLabel: string;
    private readonly simd;
    private readonly repackQ4K;
    private readonly wasmUrl?;
    private readonly wasmBytes?;
    private wasm;
    private handle;
    private config;
    private recentPtr;
    private recentCap;
    private seedInitialized;
    constructor(options?: WasmCpuOptions);
    initModel(config: ModelArchConfig): Promise<void>;
    uploadTensor(kind: TensorKind, layer: number, qtype: GGMLType, rows: number, cols: number, bytes: Uint8Array): Promise<void>;
    finalizeModel(): Promise<void>;
    resetKvCache(): void;
    forward(tokenId: number, pos: number, computeLogits: boolean): Promise<Float32Array | null>;
    sample(params: SamplingParams, recentTokens: number[]): number;
    dispose(): void;
}
