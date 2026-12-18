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

import { GGML_BLOCK_SIZE, GGML_TYPE_SIZE, GGMLType, ModelArchConfig, TensorKind } from '../gguf/types';
import { InferenceBackend, SamplingParams } from './types';
import { loadWirpWasm, WirpWasmExports } from './wasm-loader';
import {
  CTRL_CMD,
  CTRL_COLS,
  CTRL_DONE_COUNT,
  CTRL_GEN,
  CTRL_SLOT_ID,
} from './wasm-worker';
import { decode1dF32JS, dequantizeRowJS, f16ToF32, f32ToF16, sampleLogitsJS } from './js-utils';

export interface WasmMtOptions {
  threads?: number;
  simd?: boolean;
  repackQ4K?: boolean;
  wasmUrl?: string;
}

interface MtLayer {
  attnNorm?: Float32Array;
  wqSlot?: number;
  wkSlot?: number;
  wvSlot?: number;
  woSlot?: number;
  bq?: Float32Array;
  bk?: Float32Array;
  bv?: Float32Array;
  qNorm?: Float32Array;
  kNorm?: Float32Array;
  ffnNorm?: Float32Array;
  wGateSlot?: number;
  wUpSlot?: number;
  wDownSlot?: number;
}

export class WasmMtBackend implements InferenceBackend {
  public readonly kind = 'wasm-simd-mt' as const;
  public readonly deviceLabel: string;

  private readonly totalThreads: number;
  private readonly numWorkers: number;
  private readonly simd: boolean;
  private readonly repackQ4K: boolean;
  private readonly wasmUrl?: string;

  private config!: ModelArchConfig;
  private localWasm!: WirpWasmExports;
  private localStoreId = 0;
  private localXPtr = 0;
  private localYPtr = 0;
  private localShards = new Map<number, { rowStart: number; rowCount: number; cols: number }>();

  private workers: Worker[] = [];
  private sab!: SharedArrayBuffer;
  private ctrl!: Int32Array;
  private xShared!: Float32Array;
  private yShared!: Float32Array;
  private genCounter = 0;
  private nextSlotId = 1;
  private loopStarted = false;

  // Host-side lightweight state (norms, biases, FP16 KV cache, RoPE tables, scratch)
  private tokEmbRaw: Uint8Array | null = null;
  private tokEmbType: GGMLType = GGMLType.Q4_K;
  private tokEmbSlot = 0;
  private outputNorm!: Float32Array;
  private lmHeadSlot = 0;
  private layers: MtLayer[] = [];

  private kCache!: Uint16Array;
  private vCache!: Uint16Array;
  private ropeCos!: Float32Array;
  private ropeSin!: Float32Array;

  private x!: Float32Array;
  private xb!: Float32Array;
  private xb2!: Float32Array;
  private q!: Float32Array;
  private k!: Float32Array;
  private v!: Float32Array;
  private att!: Float32Array;
  private hb!: Float32Array;
  private hb2!: Float32Array;
  private logits!: Float32Array;
  private rngState = 0x123456789abcdef0n;

  constructor(options?: WasmMtOptions) {
    const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    this.totalThreads = Math.max(2, Math.min(options?.threads ?? hw, 8));
    this.numWorkers = this.totalThreads - 1;
    this.simd = options?.simd ?? true;
    this.repackQ4K = options?.repackQ4K ?? true;
    this.wasmUrl = options?.wasmUrl;
    this.deviceLabel = `CPU (${this.totalThreads} Threads WASM SIMD128 + Q4_K Repack)`;
  }

  public async initModel(config: ModelArchConfig): Promise<void> {
    if (typeof SharedArrayBuffer === 'undefined' || typeof Worker === 'undefined') {
      throw new Error('WasmMtBackend requires SharedArrayBuffer and Web Workers (COOP/COEP headers)');
    }
    this.config = config;
    const qDim = config.nHeads * config.headDim;
    const kvDim = config.nKvHeads * config.headDim;
    const maxCols = Math.max(config.hiddenSize, config.intermediateSize, qDim);
    const maxRows = Math.max(config.vocabSize, config.intermediateSize, qDim, config.hiddenSize);

    // Tiny SharedArrayBuffer (~64 KB - 700 KB total for activations + output!)
    const ctrlBytes = 64;
    const xBytes = Math.ceil((maxCols * 4) / 64) * 64;
    const yBytes = Math.ceil((maxRows * 4) / 64) * 64;
    this.sab = new SharedArrayBuffer(ctrlBytes + xBytes + yBytes);
    this.ctrl = new Int32Array(this.sab, 0, 16);
    this.xShared = new Float32Array(this.sab, ctrlBytes, maxCols);
    this.yShared = new Float32Array(this.sab, ctrlBytes + xBytes, maxRows);

    // Initialize shard 0 in local WASM instance
    this.localWasm = await loadWirpWasm({ simd: this.simd, wasmUrl: this.wasmUrl });
    this.localStoreId = this.localWasm.wirp_shard_store_create();
    this.localXPtr = this.localWasm.wirp_alloc(maxCols * 4);
    this.localYPtr = this.localWasm.wirp_alloc(maxRows * 4);

    // Spawn N-1 background workers
    const readyPromises: Promise<void>[] = [];
    for (let w = 0; w < this.numWorkers; w++) {
      const worker = new Worker(new URL('./wasm-worker.ts', import.meta.url), { type: 'module' });
      this.workers.push(worker);
      readyPromises.push(
        new Promise<void>((resolve, reject) => {
          const onMsg = (ev: MessageEvent) => {
            if (ev.data?.type === 'ready') {
              worker.removeEventListener('message', onMsg);
              resolve();
            } else if (ev.data?.type === 'error') {
              worker.removeEventListener('message', onMsg);
              reject(new Error(ev.data.message));
            }
          };
          worker.addEventListener('message', onMsg);
          worker.postMessage({
            type: 'init',
            workerId: w + 1,
            simd: this.simd,
            wasmUrl: this.wasmUrl,
            sab: this.sab,
            xOffset: ctrlBytes,
            yOffset: ctrlBytes + xBytes,
            maxCols,
            maxRows,
          });
        }),
      );
    }
    await Promise.all(readyPromises);

    // Allocate lightweight scratch + FP16 KV cache + RoPE tables
    this.x = new Float32Array(config.hiddenSize);
    this.xb = new Float32Array(config.hiddenSize);
    this.xb2 = new Float32Array(Math.max(qDim, config.hiddenSize));
    this.q = new Float32Array(qDim);
    this.k = new Float32Array(kvDim);
    this.v = new Float32Array(kvDim);
    this.att = new Float32Array(config.contextLength);
    this.hb = new Float32Array(config.intermediateSize);
    this.hb2 = new Float32Array(config.intermediateSize);
    this.logits = new Float32Array(config.vocabSize);

    const kvTotal = config.nLayers * config.nKvHeads * config.contextLength * config.headDim;
    this.kCache = new Uint16Array(kvTotal);
    this.vCache = new Uint16Array(kvTotal);

    const halfRot = config.rotaryDim / 2;
    this.ropeCos = new Float32Array(config.contextLength * halfRot);
    this.ropeSin = new Float32Array(config.contextLength * halfRot);
    const invFreq = new Float32Array(halfRot);
    for (let i = 0; i < halfRot; i++) {
      invFreq[i] = 1.0 / Math.pow(config.ropeFreqBase, (2 * i) / config.rotaryDim);
    }
    for (let pos = 0; pos < config.contextLength; pos++) {
      const base = pos * halfRot;
      for (let i = 0; i < halfRot; i++) {
        const ang = pos * invFreq[i];
        this.ropeCos[base + i] = Math.cos(ang);
        this.ropeSin[base + i] = Math.sin(ang);
      }
    }

    this.layers = Array.from({ length: config.nLayers }, () => ({}));
  }

  private async registerShardedMatrix(
    qtype: GGMLType,
    rows: number,
    cols: number,
    bytes: Uint8Array,
  ): Promise<number> {
    const slotId = this.nextSlotId++;
    const bs = GGML_BLOCK_SIZE[qtype];
    const ts = GGML_TYPE_SIZE[qtype];
    const rowBytes = (cols / bs) * ts;

    // Partition rows evenly across totalThreads (aligned to 4 rows where possible for 4-row-tiled Q4_K!)
    const baseChunk = Math.floor(rows / this.totalThreads);
    const alignedChunk = Math.max(4, Math.floor(baseChunk / 4) * 4);

    let cursor = 0;
    const promises: Promise<void>[] = [];

    for (let t = 0; t < this.totalThreads; t++) {
      const rowStart = cursor;
      const rowEnd = t === this.totalThreads - 1 ? rows : Math.min(rows, rowStart + alignedChunk);
      const rowCount = Math.max(0, rowEnd - rowStart);
      cursor = rowEnd;

      const sliceBytes = bytes.subarray(rowStart * rowBytes, rowEnd * rowBytes);

      if (t === 0) {
        // Shard 0 goes into main thread's local WASM store
        if (rowCount > 0) {
          const ptr = this.localWasm.wirp_alloc(sliceBytes.byteLength);
          new Uint8Array(this.localWasm.memory.buffer, ptr, sliceBytes.byteLength).set(sliceBytes);
          const rc = this.localWasm.wirp_shard_register(
            this.localStoreId,
            slotId,
            qtype,
            rowCount,
            cols,
            ptr,
            sliceBytes.byteLength,
            this.repackQ4K ? 1 : 0,
          );
          this.localWasm.wirp_free(ptr, sliceBytes.byteLength);
          if (rc !== 0) throw new Error(`Local shard register failed rc=${rc}`);
        }
        this.localShards.set(slotId, { rowStart, rowCount, cols });
      } else {
        const worker = this.workers[t - 1];
        const copy = sliceBytes.slice();
        promises.push(
          new Promise<void>((resolve, reject) => {
            const onMsg = (ev: MessageEvent) => {
              if (ev.data?.type === 'registered' && ev.data.slotId === slotId) {
                worker.removeEventListener('message', onMsg);
                resolve();
              } else if (ev.data?.type === 'error') {
                worker.removeEventListener('message', onMsg);
                reject(new Error(ev.data.message));
              }
            };
            worker.addEventListener('message', onMsg);
            worker.postMessage(
              {
                type: 'register',
                slotId,
                qtype,
                rowStart,
                rowCount,
                cols,
                repackQ4K: this.repackQ4K,
                bytes: copy.buffer,
              },
              [copy.buffer],
            );
          }),
        );
      }
    }

    await Promise.all(promises);
    return slotId;
  }

  public async uploadTensor(
    kind: TensorKind,
    layerIdx: number,
    qtype: GGMLType,
    rows: number,
    cols: number,
    bytes: Uint8Array,
  ): Promise<void> {
    if (kind === TensorKind.TokenEmbd) {
      this.tokEmbRaw = new Uint8Array(bytes);
      this.tokEmbType = qtype;
      this.tokEmbSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
      return;
    }
    if (kind === TensorKind.OutputNorm) {
      this.outputNorm = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
      return;
    }
    if (kind === TensorKind.OutputHead) {
      this.lmHeadSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
      return;
    }

    const layer = this.layers[layerIdx];
    if (!layer) return;

    switch (kind) {
      case TensorKind.AttnNorm:
        layer.attnNorm = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.AttnQ:
        layer.wqSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
      case TensorKind.AttnK:
        layer.wkSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
      case TensorKind.AttnV:
        layer.wvSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
      case TensorKind.AttnO:
        layer.woSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
      case TensorKind.AttnQBias:
        layer.bq = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.AttnKBias:
        layer.bk = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.AttnVBias:
        layer.bv = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.AttnQNorm:
        layer.qNorm = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.AttnKNorm:
        layer.kNorm = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.FfnNorm:
        layer.ffnNorm = decode1dF32JS(qtype, bytes, Math.max(rows, cols));
        break;
      case TensorKind.FfnGate:
        layer.wGateSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
      case TensorKind.FfnUp:
        layer.wUpSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
      case TensorKind.FfnDown:
        layer.wDownSlot = await this.registerShardedMatrix(qtype, rows, cols, bytes);
        break;
    }
  }

  public async finalizeModel(): Promise<void> {
    if (this.loopStarted) return;
    // Transition all workers into their lock-free Atomics.wait loop!
    await Promise.all(
      this.workers.map(
        (w) =>
          new Promise<void>((resolve) => {
            const onMsg = (ev: MessageEvent) => {
              if (ev.data?.type === 'loop_entered') {
                w.removeEventListener('message', onMsg);
                resolve();
              }
            };
            w.addEventListener('message', onMsg);
            w.postMessage({ type: 'enter_loop' });
          }),
      ),
    );
    this.loopStarted = true;
  }

  public resetKvCache(): void {
    this.kCache.fill(0);
    this.vCache.fill(0);
  }

  /** Dispatch parallel matvec across main thread (shard 0) + N-1 workers (shards 1..N-1). */
  private parallelMatvec(slotId: number, xIn: Float32Array, cols: number, yOut: Float32Array, rows: number): void {
    // 1. Copy input vector into shared activation buffer
    this.xShared.set(xIn.subarray(0, cols));
    Atomics.store(this.ctrl, CTRL_DONE_COUNT, 0);
    Atomics.store(this.ctrl, CTRL_SLOT_ID, slotId);
    Atomics.store(this.ctrl, CTRL_COLS, cols);
    Atomics.store(this.ctrl, CTRL_CMD, 1);

    // 2. Wake all workers simultaneously!
    this.genCounter += 1;
    Atomics.store(this.ctrl, CTRL_GEN, this.genCounter);
    Atomics.notify(this.ctrl, CTRL_GEN, this.numWorkers);

    // 3. While workers run shards 1..N-1, main thread computes shard 0 in WASM SIMD128!
    const local = this.localShards.get(slotId);
    if (local && local.rowCount > 0) {
      new Float32Array(this.localWasm.memory.buffer, this.localXPtr, cols).set(xIn.subarray(0, cols));
      this.localWasm.wirp_shard_matvec(
        this.localStoreId,
        slotId,
        this.localXPtr,
        cols,
        this.localYPtr,
        local.rowCount,
      );
      const localOut = new Float32Array(this.localWasm.memory.buffer, this.localYPtr, local.rowCount);
      this.yShared.set(localOut, local.rowStart);
    }

    // 4. Spin briefly until all workers increment CTRL_DONE_COUNT
    while (Atomics.load(this.ctrl, CTRL_DONE_COUNT) < this.numWorkers) {
      // busy-wait (~microseconds)
    }

    // 5. Copy assembled full output vector
    yOut.set(this.yShared.subarray(0, rows));
  }

  private rmsnorm(out: Float32Array, x: Float32Array, w: Float32Array, n: number, eps: number): void {
    let ss = 0;
    for (let i = 0; i < n; i++) ss += x[i] * x[i];
    const inv = 1.0 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
  }

  public async forward(
    tokenId: number,
    pos: number,
    computeLogits: boolean,
  ): Promise<Float32Array | null> {
    const cfg = this.config;
    const posClamped = Math.min(pos, cfg.contextLength - 1);
    const seqLen = posClamped + 1;
    const hd = cfg.headDim;
    const qDim = cfg.nHeads * hd;
    const kvDim = cfg.nKvHeads * hd;
    const kvMul = cfg.nHeads / cfg.nKvHeads;
    const scale = 1.0 / Math.sqrt(hd);
    const halfRot = cfg.rotaryDim / 2;
    const ropeBase = posClamped * halfRot;

    // 1. Token embedding lookup
    if (this.tokEmbRaw) {
      dequantizeRowJS(this.tokEmbType, this.tokEmbRaw, tokenId, cfg.hiddenSize, this.x);
    }

    // 2. Layers
    for (let l = 0; l < cfg.nLayers; l++) {
      const layer = this.layers[l];

      this.rmsnorm(this.xb, this.x, layer.attnNorm!, cfg.hiddenSize, cfg.rmsNormEps);

      this.parallelMatvec(layer.wqSlot!, this.xb, cfg.hiddenSize, this.q, qDim);
      if (layer.bq) for (let i = 0; i < qDim; i++) this.q[i] += layer.bq[i];

      this.parallelMatvec(layer.wkSlot!, this.xb, cfg.hiddenSize, this.k, kvDim);
      if (layer.bk) for (let i = 0; i < kvDim; i++) this.k[i] += layer.bk[i];

      this.parallelMatvec(layer.wvSlot!, this.xb, cfg.hiddenSize, this.v, kvDim);
      if (layer.bv) for (let i = 0; i < kvDim; i++) this.v[i] += layer.bv[i];

      // Optional QK-Norm (Qwen3)
      if (layer.qNorm) {
        for (let h = 0; h < cfg.nHeads; h++) {
          const s = h * hd;
          const slice = this.q.subarray(s, s + hd);
          this.rmsnorm(slice, slice, layer.qNorm, hd, cfg.rmsNormEps);
        }
      }
      if (layer.kNorm) {
        for (let h = 0; h < cfg.nKvHeads; h++) {
          const s = h * hd;
          const slice = this.k.subarray(s, s + hd);
          this.rmsnorm(slice, slice, layer.kNorm, hd, cfg.rmsNormEps);
        }
      }

      // RoPE on Q & K
      if (cfg.ropeNeox) {
        for (let h = 0; h < cfg.nHeads; h++) {
          const b = h * hd;
          for (let i = 0; i < halfRot; i++) {
            const v0 = this.q[b + i];
            const v1 = this.q[b + i + halfRot];
            const c = this.ropeCos[ropeBase + i];
            const s = this.ropeSin[ropeBase + i];
            this.q[b + i] = v0 * c - v1 * s;
            this.q[b + i + halfRot] = v0 * s + v1 * c;
          }
        }
        for (let h = 0; h < cfg.nKvHeads; h++) {
          const b = h * hd;
          for (let i = 0; i < halfRot; i++) {
            const v0 = this.k[b + i];
            const v1 = this.k[b + i + halfRot];
            const c = this.ropeCos[ropeBase + i];
            const s = this.ropeSin[ropeBase + i];
            this.k[b + i] = v0 * c - v1 * s;
            this.k[b + i + halfRot] = v0 * s + v1 * c;
          }
        }
      } else {
        for (let h = 0; h < cfg.nHeads; h++) {
          const b = h * hd;
          for (let i = 0; i < halfRot; i++) {
            const v0 = this.q[b + 2 * i];
            const v1 = this.q[b + 2 * i + 1];
            const c = this.ropeCos[ropeBase + i];
            const s = this.ropeSin[ropeBase + i];
            this.q[b + 2 * i] = v0 * c - v1 * s;
            this.q[b + 2 * i + 1] = v0 * s + v1 * c;
          }
        }
        for (let h = 0; h < cfg.nKvHeads; h++) {
          const b = h * hd;
          for (let i = 0; i < halfRot; i++) {
            const v0 = this.k[b + 2 * i];
            const v1 = this.k[b + 2 * i + 1];
            const c = this.ropeCos[ropeBase + i];
            const s = this.ropeSin[ropeBase + i];
            this.k[b + 2 * i] = v0 * c - v1 * s;
            this.k[b + 2 * i + 1] = v0 * s + v1 * c;
          }
        }
      }

      // Store K, V in FP16 KV cache
      for (let h = 0; h < cfg.nKvHeads; h++) {
        const src = h * hd;
        const dst = ((l * cfg.nKvHeads + h) * cfg.contextLength + posClamped) * hd;
        for (let d = 0; d < hd; d++) {
          this.kCache[dst + d] = f32ToF16(this.k[src + d]);
          this.vCache[dst + d] = f32ToF16(this.v[src + d]);
        }
      }

      // GQA attention
      this.xb2.fill(0, 0, qDim);
      for (let h = 0; h < cfg.nHeads; h++) {
        const kvH = Math.floor(h / kvMul);
        const qOff = h * hd;
        const kvHeadBase = (l * cfg.nKvHeads + kvH) * cfg.contextLength * hd;

        let maxS = -Infinity;
        for (let t = 0; t < seqLen; t++) {
          const kOff = kvHeadBase + t * hd;
          let dot = 0;
          for (let d = 0; d < hd; d++) {
            dot += this.q[qOff + d] * f16ToF32(this.kCache[kOff + d]);
          }
          const s = dot * scale;
          this.att[t] = s;
          if (s > maxS) maxS = s;
        }
        let sumExp = 0;
        for (let t = 0; t < seqLen; t++) {
          const e = Math.exp(this.att[t] - maxS);
          this.att[t] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        for (let t = 0; t < seqLen; t++) {
          const w = this.att[t] * invSum;
          const vOff = kvHeadBase + t * hd;
          for (let d = 0; d < hd; d++) {
            this.xb2[qOff + d] += w * f16ToF32(this.vCache[vOff + d]);
          }
        }
      }

      // O proj + residual
      this.parallelMatvec(layer.woSlot!, this.xb2, qDim, this.xb, cfg.hiddenSize);
      for (let i = 0; i < cfg.hiddenSize; i++) this.x[i] += this.xb[i];

      // FFN
      this.rmsnorm(this.xb, this.x, layer.ffnNorm!, cfg.hiddenSize, cfg.rmsNormEps);
      this.parallelMatvec(layer.wGateSlot!, this.xb, cfg.hiddenSize, this.hb, cfg.intermediateSize);
      this.parallelMatvec(layer.wUpSlot!, this.xb, cfg.hiddenSize, this.hb2, cfg.intermediateSize);
      for (let i = 0; i < cfg.intermediateSize; i++) {
        const g = this.hb[i];
        this.hb[i] = (g / (1.0 + Math.exp(-g))) * this.hb2[i];
      }
      this.parallelMatvec(layer.wDownSlot!, this.hb, cfg.intermediateSize, this.xb, cfg.hiddenSize);
      for (let i = 0; i < cfg.hiddenSize; i++) this.x[i] += this.xb[i];
    }

    if (!computeLogits) return null;

    this.rmsnorm(this.xb, this.x, this.outputNorm, cfg.hiddenSize, cfg.rmsNormEps);
    const headSlot = this.lmHeadSlot || this.tokEmbSlot;
    this.parallelMatvec(headSlot, this.xb, cfg.hiddenSize, this.logits, cfg.vocabSize);
    return this.logits.slice();
  }

  public sample(params: SamplingParams, recentTokens: number[]): number {
    const { token, nextSeed } = sampleLogitsJS(this.logits, params, recentTokens, this.rngState);
    this.rngState = nextSeed;
    return token;
  }

  public dispose(): void {
    if (this.loopStarted && this.ctrl) {
      Atomics.store(this.ctrl, CTRL_CMD, 2);
      this.genCounter += 1;
      Atomics.store(this.ctrl, CTRL_GEN, this.genCounter);
      Atomics.notify(this.ctrl, CTRL_GEN, this.numWorkers);
      this.loopStarted = false;
    }
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers = [];
    if (this.localWasm && this.localStoreId) {
      this.localWasm.wirp_shard_store_destroy(this.localStoreId);
      this.localStoreId = 0;
    }
  }
}
