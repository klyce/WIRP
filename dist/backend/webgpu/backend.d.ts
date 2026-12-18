/**
 * WIRP WebGPU Compute Backend.
 *
 * Uploads raw quantized GGUF tensors straight into GPU storage buffers,
 * pre-caches every GPU bind group once at load time (zero per-token allocations),
 * and executes the entire transformer forward pass in a single GPU command buffer
 * submission per token.
 */
import { GGMLType, ModelArchConfig, TensorKind } from '../../gguf/types';
import { InferenceBackend, SamplingParams } from '../types';
export declare class WebGPUBackend implements InferenceBackend {
    readonly kind: "webgpu";
    deviceLabel: string;
    private device;
    private config;
    private pipelines;
    private allBuffers;
    private tokEmbRaw;
    private tokEmbType;
    private tokEmbGpu;
    private outputNorm;
    private lmHead;
    private layers;
    private bufX;
    private bufXb;
    private bufXb2;
    private bufQ;
    private bufK;
    private bufV;
    private bufScores;
    private bufHb;
    private bufHb2;
    private bufLogits;
    private bufReadback;
    private ropeUniform;
    private gqaUniform;
    private hostEmbRow;
    private lastLogits;
    private rngState;
    private uniformCache;
    private bodyDispatches;
    private headDispatches;
    initModel(config: ModelArchConfig): Promise<void>;
    private createBuf;
    private uploadRawBuffer;
    private uploadF32Array;
    private compilePipelines;
    private getStaticUniform;
    uploadTensor(kind: TensorKind, layerIdx: number, qtype: GGMLType, rows: number, cols: number, bytes: Uint8Array): Promise<void>;
    private buildMatvec;
    private buildRmsNorm;
    private buildAdd;
    private buildSwiGLU;
    finalizeModel(): Promise<void>;
    resetKvCache(): void;
    forward(tokenId: number, pos: number, computeLogits: boolean): Promise<Float32Array | null>;
    sample(params: SamplingParams, recentTokens: number[]): number;
    dispose(): void;
}
