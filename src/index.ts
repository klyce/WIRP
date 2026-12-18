/**
 * WIRP (WebInferenceRapidProtocol)
 *
 * High-performance from-scratch GGUF Q4_K_M inference engine for WebGPU and WASM SIMD128.
 */

import { openGGUFSource, LoadProgress, ModelSource, resolveModelUrl } from './gguf/loader';
import { extractModelConfig, mapTensorNameToSlot, parseGGUFHeader } from './gguf/parser';
import {
  GGMLType,
  ggmlTypeName,
  ModelArchConfig,
  ParsedGGUFHeader,
  SUPPORTED_WIRP_TYPES,
} from './gguf/types';
import { GGUFTokenizer } from './tokenizer/bpe';
import { ChatFormat, ChatMessage, detectChatFormat, formatChatPrompt } from './tokenizer/chat-template';
import { BackendKind, detectCapabilities, DeviceCapabilities } from './utils/capabilities';
import { clearModelCache, listCachedModels } from './utils/opfs-cache';
import { GenerationStats, ModelLoadStats, nowMs } from './utils/perf';
import { InferenceBackend, SamplingParams } from './backend/types';
import { WebGPUBackend } from './backend/webgpu/backend';
import { WasmCpuBackend } from './backend/wasm-cpu';
import { WasmMtBackend } from './backend/wasm-mt';

export {
  parseGGUFHeader,
  extractModelConfig,
  resolveModelUrl,
  GGUFTokenizer,
  detectChatFormat,
  formatChatPrompt,
  detectCapabilities,
  clearModelCache,
  listCachedModels,
  GGMLType,
  ggmlTypeName,
};
export type {
  ModelSource,
  LoadProgress,
  ModelArchConfig,
  ParsedGGUFHeader,
  ChatMessage,
  ChatFormat,
  DeviceCapabilities,
  BackendKind,
  GenerationStats,
  ModelLoadStats,
  SamplingParams,
};

export interface PresetModel {
  id: string;
  label: string;
  params: string;
  sizeMB: number;
  source: string;
  description: string;
}

/** Curated real Hugging Face Q4_K_M GGUF models ideal for phones & iGPU laptops */
export const PRESET_MODELS: PresetModel[] = [
  {
    id: 'klyce-300m-q4km',
    label: 'Klyce-300M Instruct (Q4_K_M)',
    params: '300M',
    sizeMB: 182,
    source: 'klyce-ai/Klyce-300M-Instruct:Klyce-300M-Instruct-Q4_K_M.gguf',
    description: 'Verified fast 300M instruct model (182 MB) — 0.22s load, ideal for phones & no-GPU PCs.',
  },
  {
    id: 'smollm2-135m-q4km',
    label: 'SmolLM2-135M Instruct (Q4_K_M)',
    params: '135M',
    sizeMB: 105,
    source: 'bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q4_K_M.gguf',
    description: 'Ultra-lightweight — runs effortlessly on 8-year-old phones.',
  },
  {
    id: 'smollm2-360m-q4km',
    label: 'SmolLM2-360M Instruct (Q4_K_M)',
    params: '360M',
    sizeMB: 271,
    source: 'bartowski/SmolLM2-360M-Instruct-GGUF:SmolLM2-360M-Instruct-Q4_K_M.gguf',
    description: 'Sweet spot for mobile & no-GPU PCs — crisp chat quality in 271 MB.',
  },
  {
    id: 'qwen2.5-0.5b-q4km',
    label: 'Qwen2.5-0.5B Instruct (Q4_K_M)',
    params: '0.5B',
    sizeMB: 398,
    source: 'Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-q4_k_m.gguf',
    description: 'Strong multilingual & reasoning model with QKV biases & NeoX RoPE.',
  },
  {
    id: 'qwen3-0.6b-q4km',
    label: 'Qwen3-0.6B (Q4_K_M)',
    params: '0.6B',
    sizeMB: 484,
    source: 'Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf',
    description: 'Qwen3 architecture with per-head QK-Norm.',
  },
  {
    id: 'llama-3.2-1b-q4km',
    label: 'Llama-3.2-1B Instruct (Q4_K_M)',
    params: '1.2B',
    sizeMB: 808,
    source: 'bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q4_K_M.gguf',
    description: 'Meta Llama 3.2 1B — blazing fast on WebGPU.',
  },
];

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

export class WirpEngine {
  private backend: InferenceBackend | null = null;
  private config: ModelArchConfig | null = null;
  private tokenizer: GGUFTokenizer | null = null;
  private chatFormat: ChatFormat = 'chatml';
  private loadStats: ModelLoadStats | null = null;
  private currentPos = 0;
  private cachedTokens: number[] = [];

  public get isLoaded(): boolean {
    return this.backend !== null && this.config !== null && this.tokenizer !== null;
  }

  public get modelConfig(): ModelArchConfig | null {
    return this.config;
  }

  public get activeTokenizer(): GGUFTokenizer | null {
    return this.tokenizer;
  }

  public get activeChatFormat(): ChatFormat {
    return this.chatFormat;
  }

  public get lastLoadStats(): ModelLoadStats | null {
    return this.loadStats;
  }

  public async loadModel(
    source: ModelSource,
    options: LoadModelOptions = {},
  ): Promise<ModelLoadStats> {
    this.dispose();
    const t0 = nowMs();

    // 1. Open GGUF source (OPFS cache / streaming HF / File / ArrayBuffer)
    const gguf = await openGGUFSource(source, {
      useCache: options.useCache ?? true,
      onProgress: options.onProgress,
      signal: options.signal,
    });

    const config = extractModelConfig(gguf.header, options.maxContextLength);
    const tokenizer = new GGUFTokenizer(gguf.header.metadata);
    const chatFormat = detectChatFormat(config, tokenizer);

    // 2. Select optimal backend for this hardware + model tensor sizes
    const caps = await detectCapabilities();
    const maxTensorBytes = gguf.header.tensors.reduce((mx, t) => Math.max(mx, t.byteLength), 0);

    let chosen: BackendKind;
    if (options.backend && options.backend !== 'auto') {
      chosen = options.backend;
    } else if (caps.webgpu && maxTensorBytes <= caps.webgpuMaxStorageBuffer) {
      chosen = 'webgpu';
    } else if (caps.recommendedBackend === 'wasm-simd-mt') {
      chosen = 'wasm-simd-mt';
    } else if (caps.wasmSimd) {
      chosen = 'wasm-simd';
    } else {
      chosen = 'wasm-scalar';
    }

    const createBackend = (kind: BackendKind): InferenceBackend => {
      switch (kind) {
        case 'webgpu':
          return new WebGPUBackend();
        case 'wasm-simd-mt':
          return new WasmMtBackend({
            threads: options.threads,
            simd: true,
            repackQ4K: options.repackQ4K ?? true,
            wasmUrl: options.wasmUrl,
          });
        case 'wasm-simd':
          return new WasmCpuBackend({
            simd: true,
            repackQ4K: options.repackQ4K ?? true,
            wasmUrl: options.wasmUrl,
            wasmBytes: options.wasmBytes,
          });
        case 'wasm-scalar':
          return new WasmCpuBackend({
            simd: false,
            repackQ4K: options.repackQ4K ?? true,
            wasmUrl: options.wasmUrl,
            wasmBytes: options.wasmBytes,
          });
      }
    };

    let backend = createBackend(chosen);
    try {
      await backend.initModel(config);
    } catch (err) {
      if (options.backend && options.backend !== 'auto') {
        throw err;
      }
      // Graceful automatic fallback if WebGPU or multi-threading init fails
      const fallback: BackendKind = caps.wasmSimd ? 'wasm-simd' : 'wasm-scalar';
      backend = createBackend(fallback);
      await backend.initModel(config);
    }

    // 3. Stream tensors one-by-one into backend (peak JS heap = 1 tensor!)
    const totalTensors = gguf.header.tensors.length;
    let uploaded = 0;

    for (let i = 0; i < totalTensors; i++) {
      if (options.signal?.aborted) {
        backend.dispose();
        throw new DOMException('Model load aborted', 'AbortError');
      }
      const tensor = gguf.header.tensors[i];
      const slot = mapTensorNameToSlot(tensor.name);
      if (!slot) continue;

      if (!SUPPORTED_WIRP_TYPES.has(tensor.type)) {
        backend.dispose();
        throw new Error(
          `Tensor "${tensor.name}" uses unsupported GGML quant type ${ggmlTypeName(tensor.type)}. Supported: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, F16, F32.`,
        );
      }

      const cols = tensor.dims[0];
      const rows = tensor.nDims > 1 ? tensor.dims[1] : 1;
      const rawBytes = await gguf.readTensor(tensor);
      await backend.uploadTensor(slot.kind, slot.layer, tensor.type, rows, cols, rawBytes);
      uploaded++;

      options.onProgress?.({
        phase: 'uploading',
        loadedBytes: gguf.totalBytes,
        totalBytes: gguf.totalBytes,
        percent: Math.round(((i + 1) / totalTensors) * 100),
        tensorIndex: i + 1,
        tensorCount: totalTensors,
        tensorName: tensor.name,
        fromCache: gguf.fromCache,
      });
    }

    await backend.finalizeModel();

    this.backend = backend;
    this.config = config;
    this.tokenizer = tokenizer;
    this.chatFormat = chatFormat;
    this.currentPos = 0;
    this.cachedTokens = [];

    const stats: ModelLoadStats = {
      modelName: config.name,
      architecture: config.architecture,
      totalBytes: gguf.totalBytes,
      tensorCount: uploaded,
      loadMs: nowMs() - t0,
      fromCache: gguf.fromCache,
      backend: backend.kind,
      deviceLabel: backend.deviceLabel,
    };
    this.loadStats = stats;

    options.onProgress?.({
      phase: 'ready',
      loadedBytes: gguf.totalBytes,
      totalBytes: gguf.totalBytes,
      percent: 100,
      tensorIndex: totalTensors,
      tensorCount: totalTensors,
      fromCache: gguf.fromCache,
    });

    return stats;
  }

  public resetConversation(): void {
    this.currentPos = 0;
    this.cachedTokens = [];
    this.backend?.resetKvCache();
  }

  /**
   * Generate a completion from a raw text prompt with KV-cache prefix reuse!
   */
  public async generate(prompt: string, options: GenerateOptions = {}): Promise<GenerateResult> {
    if (!this.backend || !this.config || !this.tokenizer) {
      throw new Error('No model loaded. Call loadModel() first.');
    }

    const backend = this.backend;
    const config = this.config;
    const tokenizer = this.tokenizer;

    const maxTokens = options.maxTokens ?? 256;
    const sampling: SamplingParams = {
      temperature: options.temperature ?? 0.7,
      topK: options.topK ?? 40,
      topP: options.topP ?? 0.9,
      minP: options.minP ?? 0.05,
      repeatPenalty: options.repeatPenalty ?? 1.1,
      seed: options.seed,
    };

    const promptTokens = tokenizer.encode(prompt);
    if (promptTokens.length === 0) {
      throw new Error('Encoded prompt is empty');
    }

    // Prefix KV cache reuse: find longest common prefix with previous conversation turn!
    let commonPrefix = 0;
    const maxCommon = Math.min(this.cachedTokens.length, promptTokens.length - 1);
    while (commonPrefix < maxCommon && this.cachedTokens[commonPrefix] === promptTokens[commonPrefix]) {
      commonPrefix++;
    }
    if (commonPrefix === 0) {
      backend.resetKvCache();
    }
    this.currentPos = commonPrefix;
    this.cachedTokens = promptTokens.slice(0, commonPrefix);

    const tokensToPrefill = promptTokens.slice(commonPrefix);
    const tStart = nowMs();

    // 1. Prefill phase (skips lm_head on every token except the very last!)
    for (let i = 0; i < tokensToPrefill.length; i++) {
      if (options.signal?.aborted) break;
      if (this.currentPos >= config.contextLength - 1) break;
      const isLast = i === tokensToPrefill.length - 1;
      await backend.forward(tokensToPrefill[i], this.currentPos, isLast);
      this.cachedTokens.push(tokensToPrefill[i]);
      this.currentPos++;
    }

    const tPrefillEnd = nowMs();
    const prefillMs = Math.max(0.001, tPrefillEnd - tStart);

    // 2. Autoregressive decode phase
    const generatedIds: number[] = [];
    const recentWindow: number[] = promptTokens.slice(-64);
    const streamDecoder = tokenizer.createStreamDecoder(true);
    let generatedText = '';
    let firstTokenMs = prefillMs;

    const stopStrings = options.stopStrings ?? ['<|im_end|>', '<|eot_id|>', '</s>'];

    for (let step = 0; step < maxTokens; step++) {
      if (options.signal?.aborted) break;
      if (this.currentPos >= config.contextLength - 1) break;

      const nextToken = backend.sample(sampling, recentWindow);

      if (step === 0) {
        firstTokenMs = nowMs() - tStart;
      }

      if (tokenizer.stopTokenIds.has(nextToken)) {
        break;
      }

      generatedIds.push(nextToken);
      recentWindow.push(nextToken);
      if (recentWindow.length > 64) recentWindow.shift();

      const piece = streamDecoder.push(nextToken);
      if (piece) {
        generatedText += piece;
        let hitStop = false;
        for (const s of stopStrings) {
          if (s && generatedText.endsWith(s)) {
            generatedText = generatedText.slice(0, -s.length);
            hitStop = true;
            break;
          }
        }
        if (hitStop) break;
        options.onToken?.(piece, nextToken);
      }

      // Compute next logits
      await backend.forward(nextToken, this.currentPos, true);
      this.cachedTokens.push(nextToken);
      this.currentPos++;

      // Yield to browser event loop so streaming text renders smoothly at 60fps
      if (step % 2 === 0 && typeof requestAnimationFrame !== 'undefined') {
        await new Promise<void>((r) => setTimeout(r, 0));
      }
    }

    const tail = streamDecoder.flush();
    if (tail) {
      generatedText += tail;
      options.onToken?.(tail, -1);
    }

    const tEnd = nowMs();
    const decodeMs = Math.max(0.001, tEnd - tPrefillEnd);
    const totalMs = Math.max(0.001, tEnd - tStart);

    return {
      text: generatedText,
      tokenIds: generatedIds,
      stats: {
        backend: backend.kind,
        deviceLabel: backend.deviceLabel,
        promptTokens: tokensToPrefill.length,
        generatedTokens: generatedIds.length,
        prefillMs,
        prefillTokPerSec: (tokensToPrefill.length / prefillMs) * 1000,
        ttftMs: firstTokenMs,
        decodeMs,
        decodeTokPerSec: generatedIds.length > 0 ? (generatedIds.length / decodeMs) * 1000 : 0,
        totalMs,
      },
    };
  }

  /**
   * High-level multi-turn Chat API with automatic GGUF chat template formatting
   * and prefix KV-cache reuse across turns.
   */
  public async chat(
    messages: ChatMessage[],
    options: GenerateOptions = {},
  ): Promise<GenerateResult> {
    if (!this.isLoaded) {
      throw new Error('No model loaded. Call loadModel() first.');
    }
    const prompt = formatChatPrompt(messages, this.chatFormat, true);
    return this.generate(prompt, options);
  }

  public dispose(): void {
    this.backend?.dispose();
    this.backend = null;
    this.config = null;
    this.tokenizer = null;
    this.currentPos = 0;
    this.cachedTokens = [];
  }
}

export function createWirpEngine(): WirpEngine {
  return new WirpEngine();
}
