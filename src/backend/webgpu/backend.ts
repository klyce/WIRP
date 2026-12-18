/**
 * WIRP WebGPU Compute Backend.
 *
 * Uploads raw quantized GGUF tensors straight into GPU storage buffers and
 * executes the entire transformer forward pass in a single GPU command buffer
 * submission per token (zero CPU-GPU roundtrips between layers!).
 */

import { GGMLType, ModelArchConfig, TensorKind } from '../../gguf/types';
import { InferenceBackend, SamplingParams } from '../types';
import {
  SHADER_ADD_INPLACE,
  SHADER_GQA_ATTENTION,
  SHADER_MATVEC_F16,
  SHADER_MATVEC_F32,
  SHADER_MATVEC_Q4_0,
  SHADER_MATVEC_Q4_1,
  SHADER_MATVEC_Q5_0,
  SHADER_MATVEC_Q4_K,
  SHADER_MATVEC_Q5_K,
  SHADER_MATVEC_Q6_K,
  SHADER_MATVEC_Q8_0,
  SHADER_RMSNORM,
  SHADER_ROPE_AND_KV,
  SHADER_SWIGLU,
} from './shaders';
import { dequantizeRowJS, decode1dF32JS, sampleLogitsJS } from '../js-utils';

interface GpuWeightMatrix {
  buffer: GPUBuffer;
  qtype: GGMLType;
  rows: number;
  cols: number;
}

interface GpuLayer {
  attnNorm?: GPUBuffer;
  wq?: GpuWeightMatrix;
  wk?: GpuWeightMatrix;
  wv?: GpuWeightMatrix;
  wo?: GpuWeightMatrix;
  bq?: GPUBuffer;
  bk?: GPUBuffer;
  bv?: GPUBuffer;
  qNorm?: GPUBuffer;
  kNorm?: GPUBuffer;
  ffnNorm?: GPUBuffer;
  wGate?: GpuWeightMatrix;
  wUp?: GpuWeightMatrix;
  wDown?: GpuWeightMatrix;
  kCache?: GPUBuffer;
  vCache?: GPUBuffer;
}

const MAX_GRID_X = 32768;

export class WebGPUBackend implements InferenceBackend {
  public readonly kind = 'webgpu' as const;
  public deviceLabel = 'WebGPU';

  private device!: GPUDevice;
  private config!: ModelArchConfig;
  private pipelines = new Map<string, GPUComputePipeline>();
  private allBuffers: GPUBuffer[] = [];

  // Host-side embedding bytes for fast zero-shader token lookup -> single writeBuffer(x)
  private tokEmbRaw: Uint8Array | null = null;
  private tokEmbType: GGMLType = GGMLType.Q4_K;
  private tokEmbGpu: GpuWeightMatrix | null = null;
  private outputNorm!: GPUBuffer;
  private lmHead: GpuWeightMatrix | null = null;
  private layers: GpuLayer[] = [];

  // Reusable GPU activation scratch buffers
  private bufX!: GPUBuffer;
  private bufXb!: GPUBuffer;
  private bufXb2!: GPUBuffer;
  private bufQ!: GPUBuffer;
  private bufK!: GPUBuffer;
  private bufV!: GPUBuffer;
  private bufHb!: GPUBuffer;
  private bufHb2!: GPUBuffer;
  private bufLogits!: GPUBuffer;
  private bufReadback!: GPUBuffer;
  private hostEmbRow!: Float32Array;
  private lastLogits: Float32Array | null = null;
  private rngState = 0x123456789abcdef0n;

  // Dynamic uniform pool (ring of small uniform buffers for a single command encoder)
  private uniformCache = new Map<string, GPUBuffer>();
  private perStepUniforms: GPUBuffer[] = [];

  public async initModel(config: ModelArchConfig): Promise<void> {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU is not available in this environment');
    }
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter');
    }

    const info = (adapter as GPUAdapter & { info?: { description?: string; vendor?: string } }).info;
    this.deviceLabel = info?.description || info?.vendor || 'WebGPU GPU';

    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });

    this.config = config;
    this.hostEmbRow = new Float32Array(config.hiddenSize);
    this.compilePipelines();

    // Allocate reusable activation scratch buffers
    const qDim = config.nHeads * config.headDim;
    const kvDim = config.nKvHeads * config.headDim;
    const rwStorage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

    this.bufX = this.createBuf(config.hiddenSize * 4, rwStorage);
    this.bufXb = this.createBuf(config.hiddenSize * 4, rwStorage);
    this.bufXb2 = this.createBuf(Math.max(qDim, config.hiddenSize) * 4, rwStorage);
    this.bufQ = this.createBuf(qDim * 4, rwStorage);
    this.bufK = this.createBuf(kvDim * 4, rwStorage);
    this.bufV = this.createBuf(kvDim * 4, rwStorage);
    this.bufHb = this.createBuf(config.intermediateSize * 4, rwStorage);
    this.bufHb2 = this.createBuf(config.intermediateSize * 4, rwStorage);
    this.bufLogits = this.createBuf(config.vocabSize * 4, rwStorage);
    this.bufReadback = this.createBuf(
      config.vocabSize * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    );

    const kvBytes = config.nKvHeads * config.contextLength * config.headDim * 4;
    this.layers = [];
    for (let l = 0; l < config.nLayers; l++) {
      this.layers.push({
        kCache: this.createBuf(kvBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
        vCache: this.createBuf(kvBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      });
    }
  }

  private createBuf(byteSize: number, usage: GPUBufferUsageFlags): GPUBuffer {
    // WebGPU requires buffer sizes to be multiples of 4
    const aligned = Math.max(4, Math.ceil(byteSize / 4) * 4);
    const buf = this.device.createBuffer({ size: aligned, usage });
    this.allBuffers.push(buf);
    return buf;
  }

  private uploadRawBuffer(bytes: Uint8Array): GPUBuffer {
    const aligned = Math.max(4, Math.ceil(bytes.byteLength / 4) * 4);
    const buf = this.createBuf(aligned, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    if (bytes.byteLength === aligned && bytes.byteOffset % 4 === 0) {
      this.device.queue.writeBuffer(buf, 0, bytes.buffer as ArrayBuffer, bytes.byteOffset, bytes.byteLength);
    } else {
      const padded = new Uint8Array(aligned);
      padded.set(bytes);
      this.device.queue.writeBuffer(buf, 0, padded);
    }
    return buf;
  }

  private uploadF32Array(arr: Float32Array): GPUBuffer {
    const buf = this.createBuf(arr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(buf, 0, arr.buffer as ArrayBuffer, arr.byteOffset, arr.byteLength);
    return buf;
  }

  private compilePipelines(): void {
    const sources: Record<string, string> = {
      [`mv_${GGMLType.Q4_K}`]: SHADER_MATVEC_Q4_K,
      [`mv_${GGMLType.Q5_K}`]: SHADER_MATVEC_Q5_K,
      [`mv_${GGMLType.Q6_K}`]: SHADER_MATVEC_Q6_K,
      [`mv_${GGMLType.Q8_0}`]: SHADER_MATVEC_Q8_0,
      [`mv_${GGMLType.Q4_0}`]: SHADER_MATVEC_Q4_0,
      [`mv_${GGMLType.Q4_1}`]: SHADER_MATVEC_Q4_1,
      [`mv_${GGMLType.Q5_0}`]: SHADER_MATVEC_Q5_0,
      [`mv_${GGMLType.F16}`]: SHADER_MATVEC_F16,
      [`mv_${GGMLType.F32}`]: SHADER_MATVEC_F32,
      rmsnorm: SHADER_RMSNORM,
      rope_kv: SHADER_ROPE_AND_KV,
      gqa: SHADER_GQA_ATTENTION,
      swiglu: SHADER_SWIGLU,
      add: SHADER_ADD_INPLACE,
    };

    for (const [name, code] of Object.entries(sources)) {
      const module = this.device.createShaderModule({ label: `wirp_${name}`, code });
      const pipeline = this.device.createComputePipeline({
        label: `wirp_pipe_${name}`,
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      this.pipelines.set(name, pipeline);
    }
  }

  private getStaticUniform(key: string, data: ArrayBufferView): GPUBuffer {
    let buf = this.uniformCache.get(key);
    if (!buf) {
      buf = this.createBuf(data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      this.device.queue.writeBuffer(buf, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
      this.uniformCache.set(key, buf);
    }
    return buf;
  }

  public async uploadTensor(
    kind: TensorKind,
    layerIdx: number,
    qtype: GGMLType,
    rows: number,
    cols: number,
    bytes: Uint8Array,
  ): Promise<void> {
    const makeMat = (): GpuWeightMatrix => ({
      buffer: this.uploadRawBuffer(bytes),
      qtype,
      rows,
      cols,
    });

    if (kind === TensorKind.TokenEmbd) {
      // Keep compact host copy for instant O(hiddenSize) token row lookup
      this.tokEmbRaw = new Uint8Array(bytes);
      this.tokEmbType = qtype;
      // Also upload to GPU in case embeddings are tied to lm_head
      this.tokEmbGpu = makeMat();
      return;
    }

    if (kind === TensorKind.OutputNorm) {
      this.outputNorm = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
      return;
    }

    if (kind === TensorKind.OutputHead) {
      this.lmHead = makeMat();
      return;
    }

    const layer = this.layers[layerIdx];
    if (!layer) return;

    switch (kind) {
      case TensorKind.AttnNorm:
        layer.attnNorm = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.AttnQ:
        layer.wq = makeMat();
        break;
      case TensorKind.AttnK:
        layer.wk = makeMat();
        break;
      case TensorKind.AttnV:
        layer.wv = makeMat();
        break;
      case TensorKind.AttnO:
        layer.wo = makeMat();
        break;
      case TensorKind.AttnQBias:
        layer.bq = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.AttnKBias:
        layer.bk = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.AttnVBias:
        layer.bv = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.AttnQNorm:
        layer.qNorm = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.AttnKNorm:
        layer.kNorm = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.FfnNorm:
        layer.ffnNorm = this.uploadF32Array(decode1dF32JS(qtype, bytes, Math.max(rows, cols)));
        break;
      case TensorKind.FfnGate:
        layer.wGate = makeMat();
        break;
      case TensorKind.FfnUp:
        layer.wUp = makeMat();
        break;
      case TensorKind.FfnDown:
        layer.wDown = makeMat();
        break;
    }
  }

  public async finalizeModel(): Promise<void> {
    // If model has an explicit output head, free duplicate tokEmbGpu VRAM!
    if (this.lmHead && this.tokEmbGpu) {
      this.tokEmbGpu.buffer.destroy();
      this.tokEmbGpu = null;
    }
    await this.device.queue.onSubmittedWorkDone();
  }

  public resetKvCache(): void {
    // Positions are overwritten sequentially starting from pos = 0; nothing to zero!
  }

  private dispatchMatvec(
    pass: GPUComputePassEncoder,
    mat: GpuWeightMatrix,
    xBuf: GPUBuffer,
    yBuf: GPUBuffer,
  ): void {
    const pipe = this.pipelines.get(`mv_${mat.qtype}`);
    if (!pipe) throw new Error(`No WebGPU shader for GGML type ${mat.qtype}`);

    const gridX = Math.min(mat.rows, MAX_GRID_X);
    const gridY = Math.ceil(mat.rows / gridX);
    const uKey = `mv_${mat.rows}_${mat.cols}_${gridX}`;
    const uBuf = this.getStaticUniform(uKey, new Uint32Array([mat.rows, mat.cols, gridX, 0]));

    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: mat.buffer } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: uBuf } },
      ],
    });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gridX, gridY, 1);
  }

  private dispatchRmsNorm(
    pass: GPUComputePassEncoder,
    xBuf: GPUBuffer,
    wBuf: GPUBuffer,
    outBuf: GPUBuffer,
    n: number,
    nHeads: number,
  ): void {
    const pipe = this.pipelines.get('rmsnorm')!;
    const uData = new ArrayBuffer(16);
    const u32 = new Uint32Array(uData);
    const f32 = new Float32Array(uData);
    u32[0] = n;
    u32[1] = nHeads;
    f32[2] = this.config.rmsNormEps;
    u32[3] = 0;
    const uBuf = this.getStaticUniform(`rms_${n}_${nHeads}`, new Uint8Array(uData));

    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: outBuf } },
        { binding: 3, resource: { buffer: uBuf } },
      ],
    });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(nHeads, 1, 1);
  }

  private dispatchAdd(
    pass: GPUComputePassEncoder,
    dstBuf: GPUBuffer,
    srcBuf: GPUBuffer,
    n: number,
  ): void {
    const pipe = this.pipelines.get('add')!;
    const uBuf = this.getStaticUniform(`add_${n}`, new Uint32Array([n, 0, 0, 0]));
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dstBuf } },
        { binding: 1, resource: { buffer: srcBuf } },
        { binding: 2, resource: { buffer: uBuf } },
      ],
    });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(n / 64), 1, 1);
  }

  private dispatchSwiGLU(
    pass: GPUComputePassEncoder,
    gateBuf: GPUBuffer,
    upBuf: GPUBuffer,
    n: number,
  ): void {
    const pipe = this.pipelines.get('swiglu')!;
    const uBuf = this.getStaticUniform(`swiglu_${n}`, new Uint32Array([n, 0, 0, 0]));
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: gateBuf } },
        { binding: 1, resource: { buffer: upBuf } },
        { binding: 2, resource: { buffer: uBuf } },
      ],
    });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(n / 64), 1, 1);
  }

  public async forward(
    tokenId: number,
    pos: number,
    computeLogits: boolean,
  ): Promise<Float32Array | null> {
    const cfg = this.config;
    const posClamped = Math.min(pos, cfg.contextLength - 1);
    const seqLen = posClamped + 1;
    const qDim = cfg.nHeads * cfg.headDim;
    const kvDim = cfg.nKvHeads * cfg.headDim;

    // 1. Dequantize single embedding row on host (~5 microseconds) -> upload to GPU bufX
    if (this.tokEmbRaw) {
      dequantizeRowJS(this.tokEmbType, this.tokEmbRaw, tokenId, cfg.hiddenSize, this.hostEmbRow);
      this.device.queue.writeBuffer(
        this.bufX,
        0,
        this.hostEmbRow.buffer as ArrayBuffer,
        this.hostEmbRow.byteOffset,
        this.hostEmbRow.byteLength,
      );
    }

    // Prepare per-step RoPE + GQA uniform buffers
    const ropeData = new ArrayBuffer(32);
    const ropeU32 = new Uint32Array(ropeData);
    const ropeF32 = new Float32Array(ropeData);
    ropeU32[0] = cfg.nHeads;
    ropeU32[1] = cfg.nKvHeads;
    ropeU32[2] = cfg.headDim;
    ropeU32[3] = cfg.rotaryDim;
    ropeU32[4] = posClamped;
    ropeU32[5] = cfg.contextLength;
    ropeU32[6] = cfg.ropeNeox ? 1 : 0;
    ropeF32[7] = cfg.ropeFreqBase;

    const gqaData = new ArrayBuffer(32);
    const gqaU32 = new Uint32Array(gqaData);
    const gqaF32 = new Float32Array(gqaData);
    gqaU32[0] = cfg.nHeads;
    gqaU32[1] = cfg.nKvHeads;
    gqaU32[2] = cfg.headDim;
    gqaU32[3] = seqLen;
    gqaU32[4] = cfg.contextLength;
    gqaF32[5] = 1.0 / Math.sqrt(cfg.headDim);

    if (this.perStepUniforms.length < 2) {
      this.perStepUniforms.push(
        this.createBuf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
        this.createBuf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      );
    }
    const ropeUniform = this.perStepUniforms[0];
    const gqaUniform = this.perStepUniforms[1];
    this.device.queue.writeBuffer(ropeUniform, 0, ropeData);
    this.device.queue.writeBuffer(gqaUniform, 0, gqaData);

    const ropePipe = this.pipelines.get('rope_kv')!;
    const gqaPipe = this.pipelines.get('gqa')!;
    const ropeWorkgroups = Math.ceil(
      Math.max((cfg.nHeads * cfg.rotaryDim) / 2, kvDim) / 64,
    );

    // 2. Encode the ENTIRE transformer in ONE command buffer!
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    for (let l = 0; l < cfg.nLayers; l++) {
      const layer = this.layers[l];

      // Pre-attention RMSNorm
      this.dispatchRmsNorm(pass, this.bufX, layer.attnNorm!, this.bufXb, cfg.hiddenSize, 1);

      // Q, K, V projections
      this.dispatchMatvec(pass, layer.wq!, this.bufXb, this.bufQ);
      if (layer.bq) this.dispatchAdd(pass, this.bufQ, layer.bq, qDim);

      this.dispatchMatvec(pass, layer.wk!, this.bufXb, this.bufK);
      if (layer.bk) this.dispatchAdd(pass, this.bufK, layer.bk, kvDim);

      this.dispatchMatvec(pass, layer.wv!, this.bufXb, this.bufV);
      if (layer.bv) this.dispatchAdd(pass, this.bufV, layer.bv, kvDim);

      // Optional QK-Norm (Qwen3)
      if (layer.qNorm) {
        this.dispatchRmsNorm(pass, this.bufQ, layer.qNorm, this.bufQ, cfg.headDim, cfg.nHeads);
      }
      if (layer.kNorm) {
        this.dispatchRmsNorm(pass, this.bufK, layer.kNorm, this.bufK, cfg.headDim, cfg.nKvHeads);
      }

      // Fused RoPE + KV cache store
      const ropeBg = this.device.createBindGroup({
        layout: ropePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.bufQ } },
          { binding: 1, resource: { buffer: this.bufK } },
          { binding: 2, resource: { buffer: this.bufV } },
          { binding: 3, resource: { buffer: layer.kCache! } },
          { binding: 4, resource: { buffer: layer.vCache! } },
          { binding: 5, resource: { buffer: ropeUniform } },
        ],
      });
      pass.setPipeline(ropePipe);
      pass.setBindGroup(0, ropeBg);
      pass.dispatchWorkgroups(ropeWorkgroups, 1, 1);

      // GQA Attention
      const gqaBg = this.device.createBindGroup({
        layout: gqaPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.bufQ } },
          { binding: 1, resource: { buffer: layer.kCache! } },
          { binding: 2, resource: { buffer: layer.vCache! } },
          { binding: 3, resource: { buffer: this.bufXb2 } },
          { binding: 4, resource: { buffer: gqaUniform } },
        ],
      });
      pass.setPipeline(gqaPipe);
      pass.setBindGroup(0, gqaBg);
      pass.dispatchWorkgroups(cfg.nHeads, 1, 1);

      // Output projection + residual
      this.dispatchMatvec(pass, layer.wo!, this.bufXb2, this.bufXb);
      this.dispatchAdd(pass, this.bufX, this.bufXb, cfg.hiddenSize);

      // Pre-FFN RMSNorm
      this.dispatchRmsNorm(pass, this.bufX, layer.ffnNorm!, this.bufXb, cfg.hiddenSize, 1);

      // SwiGLU FFN
      this.dispatchMatvec(pass, layer.wGate!, this.bufXb, this.bufHb);
      this.dispatchMatvec(pass, layer.wUp!, this.bufXb, this.bufHb2);
      this.dispatchSwiGLU(pass, this.bufHb, this.bufHb2, cfg.intermediateSize);

      // Down projection + residual
      this.dispatchMatvec(pass, layer.wDown!, this.bufHb, this.bufXb);
      this.dispatchAdd(pass, this.bufX, this.bufXb, cfg.hiddenSize);
    }

    // 3. Final RMSNorm + LM Head (only when logits are needed!)
    if (computeLogits) {
      this.dispatchRmsNorm(pass, this.bufX, this.outputNorm, this.bufXb, cfg.hiddenSize, 1);
      const head = this.lmHead ?? this.tokEmbGpu;
      if (head) {
        this.dispatchMatvec(pass, head, this.bufXb, this.bufLogits);
      }
    }

    pass.end();

    if (computeLogits) {
      encoder.copyBufferToBuffer(this.bufLogits, 0, this.bufReadback, 0, cfg.vocabSize * 4);
    }

    this.device.queue.submit([encoder.finish()]);

    if (!computeLogits) {
      return null;
    }

    await this.bufReadback.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(this.bufReadback.getMappedRange().slice(0));
    this.bufReadback.unmap();
    this.lastLogits = copy;
    return copy;
  }

  public sample(params: SamplingParams, recentTokens: number[]): number {
    if (!this.lastLogits) return 0;
    const { token, nextSeed } = sampleLogitsJS(this.lastLogits, params, recentTokens, this.rngState);
    this.rngState = nextSeed;
    return token;
  }

  public dispose(): void {
    for (const buf of this.allBuffers) {
      try {
        buf.destroy();
      } catch {
        // ignore
      }
    }
    this.allBuffers = [];
    this.uniformCache.clear();
    this.perStepUniforms = [];
    this.tokEmbRaw = null;
    this.device?.destroy();
  }
}
