/**
 * Universal WASM module loader for WIRP (works in Browser, Web Workers, and Node.js).
 */

export interface WirpWasmExports {
  memory: WebAssembly.Memory;
  wirp_alloc(size: number): number;
  wirp_free(ptr: number, size: number): void;
  wirp_has_simd(): number;

  wirp_model_create(
    vocabSize: number,
    hiddenSize: number,
    intermediateSize: number,
    nLayers: number,
    nHeads: number,
    nKvHeads: number,
    headDim: number,
    rotaryDim: number,
    maxSeqLen: number,
    rmsNormEps: number,
    ropeFreqBase: number,
    ropeNeox: number,
  ): number;

  wirp_model_set_tensor(
    handle: number,
    tensorKind: number,
    layerIdx: number,
    qtype: number,
    rows: number,
    cols: number,
    ptr: number,
    byteLen: number,
    repackQ4k: number,
  ): number;

  wirp_model_reset_kv(handle: number): void;
  wirp_model_forward(handle: number, tokenId: number, pos: number, computeLogits: number): number;
  wirp_model_sample(
    handle: number,
    temperature: number,
    topK: number,
    topP: number,
    minP: number,
    repeatPenalty: number,
    recentPtr: number,
    recentLen: number,
  ): number;
  wirp_model_set_seed(handle: number, seedLo: number, seedHi: number): void;
  wirp_model_destroy(handle: number): void;

  wirp_shard_store_create(): number;
  wirp_shard_register(
    storeId: number,
    slotId: number,
    qtype: number,
    rows: number,
    cols: number,
    ptr: number,
    byteLen: number,
    repackQ4k: number,
  ): number;
  wirp_shard_matvec(
    storeId: number,
    slotId: number,
    xPtr: number,
    cols: number,
    outPtr: number,
    rows: number,
  ): number;
  wirp_shard_store_destroy(storeId: number): void;
}

export async function loadWirpWasm(options: {
  simd: boolean;
  wasmUrl?: string;
  wasmBytes?: Uint8Array | ArrayBuffer;
}): Promise<WirpWasmExports> {
  let bytes: ArrayBuffer;

  if (options.wasmBytes) {
    bytes =
      options.wasmBytes instanceof Uint8Array
        ? options.wasmBytes.buffer.slice(
            options.wasmBytes.byteOffset,
            options.wasmBytes.byteOffset + options.wasmBytes.byteLength,
          ) as ArrayBuffer
        : options.wasmBytes;
  } else {
    const fileName = options.simd ? 'wirp_simd.wasm' : 'wirp_scalar.wasm';
    const baseHref =
      typeof globalThis !== 'undefined' &&
      typeof (globalThis as { location?: { href?: string } }).location?.href === 'string'
        ? (globalThis as { location: { href: string } }).location.href
        : null;
    const url =
      options.wasmUrl ??
      (baseHref ? new URL(`./wasm/${fileName}`, baseHref).href : `/wasm/${fileName}`);

    if (typeof fetch !== 'undefined' && (typeof window !== 'undefined' || typeof self !== 'undefined')) {
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch WIRP WASM binary from ${url}: HTTP ${resp.status}`);
      }
      bytes = await resp.arrayBuffer();
    } else {
      // Node.js fallback for tests / CLI usage (typed dynamically to avoid @types/node requirement)
      const fsMod = 'node:fs/promises';
      const pathMod = 'node:path';
      const fs = (await import(/* @vite-ignore */ fsMod)) as {
        readFile(p: string): Promise<Uint8Array>;
      };
      const path = (await import(/* @vite-ignore */ pathMod)) as {
        resolve(...parts: string[]): string;
      };
      const cwd = (globalThis as unknown as { process: { cwd(): string } }).process.cwd();
      const candidates = [
        path.resolve(cwd, 'public/wasm', fileName),
        path.resolve(cwd, 'dist/wasm', fileName),
      ];
      let loaded: Uint8Array | null = null;
      for (const p of candidates) {
        try {
          loaded = await fs.readFile(p);
          break;
        } catch {
          // try next
        }
      }
      if (!loaded) {
        throw new Error(
          `Could not locate ${fileName} in public/wasm or dist/wasm. Run "npm run build:wasm" first.`,
        );
      }
      bytes = loaded.buffer.slice(loaded.byteOffset, loaded.byteOffset + loaded.byteLength) as ArrayBuffer;
    }
  }

  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance.exports as unknown as WirpWasmExports;
}
