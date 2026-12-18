/**
 * WIRP (WebInferenceRapidProtocol)
 *
 * High-performance from-scratch GGUF Q4_K_M inference engine for WebGPU and WASM SIMD128.
 */
import { LoadProgress, ModelSource, resolveModelUrl } from './gguf/loader';
import { extractModelConfig, parseGGUFHeader } from './gguf/parser';
import { GGMLType, ggmlTypeName, ModelArchConfig, ParsedGGUFHeader } from './gguf/types';
import { GGUFTokenizer } from './tokenizer/bpe';
import { ChatFormat, ChatMessage, detectChatFormat, formatChatPrompt } from './tokenizer/chat-template';
import { BackendKind, detectCapabilities, DeviceCapabilities } from './utils/capabilities';
import { clearModelCache, listCachedModels } from './utils/opfs-cache';
import { GenerationStats, ModelLoadStats } from './utils/perf';
import { SamplingParams } from './backend/types';
export { parseGGUFHeader, extractModelConfig, resolveModelUrl, GGUFTokenizer, detectChatFormat, formatChatPrompt, detectCapabilities, clearModelCache, listCachedModels, GGMLType, ggmlTypeName, };
export type { ModelSource, LoadProgress, ModelArchConfig, ParsedGGUFHeader, ChatMessage, ChatFormat, DeviceCapabilities, BackendKind, GenerationStats, ModelLoadStats, SamplingParams, };
export interface PresetModel {
    id: string;
    label: string;
    params: string;
    sizeMB: number;
    source: string;
    description: string;
}
/** Curated real Hugging Face Q4_K_M GGUF models ideal for phones & iGPU laptops */
export declare const PRESET_MODELS: PresetModel[];
export interface LoadModelOptions {
    /** Force a specific backend or leave 'auto' for hardware-optimal selection */
    backend?: 'auto' | BackendKind;
    /** Override max context window (smaller = less KV cache RAM on old phones) */
    maxContextLength?: number;
    /** Number of CPU threads for `wasm-simd-mt` backend */
    threads?: number;
    /** Enable load-time Q4_K weight repacking for faster CPU SIMD (default: true; +5.5% RAM) */
    repackQ4K?: boolean;
    /** Cache downloaded Hugging Face GGUFs in OPFS (default: true) */
    useCache?: boolean;
    /** Optional custom URL or raw bytes for WIRP's `.wasm` binary */
    wasmUrl?: string;
    wasmBytes?: Uint8Array | ArrayBuffer;
    onProgress?: (progress: LoadProgress) => void;
    signal?: AbortSignal;
}
export interface GenerateOptions {
    maxTokens?: number;
    temperature?: number;
    topK?: number;
    topP?: number;
    minP?: number;
    repeatPenalty?: number;
    seed?: number;
    stopStrings?: string[];
    signal?: AbortSignal;
    onToken?: (piece: string, tokenId: number) => void;
}
export interface GenerateResult {
    text: string;
    tokenIds: number[];
    stats: GenerationStats;
}
export declare class WirpEngine {
    private backend;
    private config;
    private tokenizer;
    private chatFormat;
    private loadStats;
    private currentPos;
    private cachedTokens;
    get isLoaded(): boolean;
    get modelConfig(): ModelArchConfig | null;
    get activeTokenizer(): GGUFTokenizer | null;
    get activeChatFormat(): ChatFormat;
    get lastLoadStats(): ModelLoadStats | null;
    loadModel(source: ModelSource, options?: LoadModelOptions): Promise<ModelLoadStats>;
    resetConversation(): void;
    /**
     * Generate a completion from a raw text prompt with KV-cache prefix reuse!
     */
    generate(prompt: string, options?: GenerateOptions): Promise<GenerateResult>;
    /**
     * High-level multi-turn Chat API with automatic GGUF chat template formatting
     * and prefix KV-cache reuse across turns.
     */
    chat(messages: ChatMessage[], options?: GenerateOptions): Promise<GenerateResult>;
    dispose(): void;
}
export declare function createWirpEngine(): WirpEngine;
