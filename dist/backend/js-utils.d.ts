/**
 * Exact GGML JS helpers shared by WebGPU host-side embedding lookup,
 * multi-thread coordinator, and standalone testing.
 */
import { GGMLType } from '../gguf/types';
import { SamplingParams } from './types';
export declare function f16ToF32(h: number): number;
export declare function f32ToF16(v: number): number;
export declare function decode1dF32JS(qtype: GGMLType, bytes: Uint8Array, len: number): Float32Array;
/**
 * Dequantize row `rowIdx` of length `cols` from raw GGUF bytes into `out`.
 */
export declare function dequantizeRowJS(qtype: GGMLType, raw: Uint8Array, rowIdx: number, cols: number, out: Float32Array): void;
export declare function sampleLogitsJS(logitsIn: Float32Array, params: SamplingParams, recentTokens: number[], rngSeed: bigint): {
    token: number;
    nextSeed: bigint;
};
