/**
 * Zero-Duplication Multi-Core WASM SIMD128 CPU Backend (`wasm-simd-mt`).
 *
 * Splits every weight matrix along output rows across `N` cores:
 * - Main thread owns shard 0 (`rows [0..R/N)`) and computes it while workers run!
 * - `N-1` Web Workers own shards `1..N-1` (`rows [k*R/N .. (k+1)*R/N)`).
 * - Total RAM = 1.0x (ZERO weight duplication across workers!).
 * - Synchronization uses lock-free `SharedArrayBuffer` + `Atomics.notify` / `Atomics.wait`
 *   with sub-10µs dispatch latency!
 */
import { GGMLType, ModelArchConfig, TensorKind } from '../gguf/types';
import { InferenceBackend, SamplingParams } from './types';
export interface WasmMtOptions {
    threads?: number;
    simd?: boolean;
    repackQ4K?: boolean;
    wasmUrl?: string;
}
export declare class WasmMtBackend implements InferenceBackend {
    readonly kind: "wasm-simd-mt";
    readonly deviceLabel: string;
    private readonly totalThreads;
    private readonly numWorkers;
    private readonly simd;
    private readonly repackQ4K;
    private readonly wasmUrl?;
    private config;
    private localWasm;
    private localStoreId;
    private localXPtr;
    private localYPtr;
    private localShards;
    private workers;
    private sab;
    private ctrl;
    private xShared;
    private yShared;
    private genCounter;
    private nextSlotId;
    private loopStarted;
    private tokEmbRaw;
    private tokEmbType;
    private tokEmbSlot;
    private outputNorm;
    private lmHeadSlot;
    private layers;
    private kCache;
    private vCache;
    private ropeCos;
    private ropeSin;
    private x;
    private xb;
    private xb2;
    private q;
    private k;
    private v;
    private att;
    private hb;
    private hb2;
    private logits;
    private rngState;
    constructor(options?: WasmMtOptions);
    initModel(config: ModelArchConfig): Promise<void>;
    private registerShardedMatrix;
    uploadTensor(kind: TensorKind, layerIdx: number, qtype: GGMLType, rows: number, cols: number, bytes: Uint8Array): Promise<void>;
    finalizeModel(): Promise<void>;
    resetKvCache(): void;
    /** Dispatch parallel matvec across main thread (shard 0) + N-1 workers (shards 1..N-1). */
    private parallelMatvec;
    private rmsnorm;
    forward(tokenId: number, pos: number, computeLogits: boolean): Promise<Float32Array | null>;
    sample(params: SamplingParams, recentTokens: number[]): number;
    dispose(): void;
}
