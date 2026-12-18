/**
 * Unified inference backend interface implemented by WebGPU, WASM SIMD128,
 * WASM Multi-Thread Worker Pool, and WASM Scalar backends.
 */
import { GGMLType, ModelArchConfig, TensorKind } from '../gguf/types';
import { BackendKind } from '../utils/capabilities';
export interface SamplingParams {
    temperature: number;
    topK: number;
    topP: number;
    minP: number;
    repeatPenalty: number;
    seed?: number;
}
export interface InferenceBackend {
    readonly kind: BackendKind;
    readonly deviceLabel: string;
    initModel(config: ModelArchConfig): Promise<void>;
    uploadTensor(kind: TensorKind, layer: number, qtype: GGMLType, rows: number, cols: number, bytes: Uint8Array): Promise<void>;
    finalizeModel(): Promise<void>;
    resetKvCache(): void;
    /**
     * Forward pass for one token at `pos`.
     * When `computeLogits` is `false` (intermediate prefill tokens), skips `lm_head`.
     */
    forward(tokenId: number, pos: number, computeLogits: boolean): Promise<Float32Array | null>;
    /**
     * Sample next token from the last computed logits.
     */
    sample(params: SamplingParams, recentTokens: number[]): number;
    /**
     * Free all GPU/WASM allocations.
     */
    dispose(): void;
}
