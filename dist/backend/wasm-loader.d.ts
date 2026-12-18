/**
 * Universal WASM module loader for WIRP (works in Browser, Web Workers, and Node.js).
 */
export interface WirpWasmExports {
    memory: WebAssembly.Memory;
    wirp_alloc(size: number): number;
    wirp_free(ptr: number, size: number): void;
    wirp_has_simd(): number;
    wirp_model_create(vocabSize: number, hiddenSize: number, intermediateSize: number, nLayers: number, nHeads: number, nKvHeads: number, headDim: number, rotaryDim: number, maxSeqLen: number, rmsNormEps: number, ropeFreqBase: number, ropeNeox: number): number;
    wirp_model_set_tensor(handle: number, tensorKind: number, layerIdx: number, qtype: number, rows: number, cols: number, ptr: number, byteLen: number, repackQ4k: number): number;
    wirp_model_reset_kv(handle: number): void;
    wirp_model_forward(handle: number, tokenId: number, pos: number, computeLogits: number): number;
    wirp_model_sample(handle: number, temperature: number, topK: number, topP: number, minP: number, repeatPenalty: number, recentPtr: number, recentLen: number): number;
    wirp_model_set_seed(handle: number, seedLo: number, seedHi: number): void;
    wirp_model_destroy(handle: number): void;
    wirp_shard_store_create(): number;
    wirp_shard_register(storeId: number, slotId: number, qtype: number, rows: number, cols: number, ptr: number, byteLen: number, repackQ4k: number): number;
    wirp_shard_matvec(storeId: number, slotId: number, xPtr: number, cols: number, outPtr: number, rows: number): number;
    wirp_shard_store_destroy(storeId: number): void;
}
export declare function loadWirpWasm(options: {
    simd: boolean;
    wasmUrl?: string;
    wasmBytes?: Uint8Array | ArrayBuffer;
}): Promise<WirpWasmExports>;
