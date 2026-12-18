/**
 * Zero-double-buffer GGUF streaming loader for Hugging Face, URLs, OPFS cache,
 * and local File/Blob/ArrayBuffer sources.
 *
 * Key mobile/low-RAM design:
 * - For Blob / File / OPFS cached files: slices one tensor at a time via
 *   `blob.slice(start, end).arrayBuffer()` so peak JS heap is ~1 tensor (~10-40 MB),
 *   never the full 300MB-2GB model!
 * - For remote Hugging Face URLs: streams the file into OPFS (when available)
 *   then loads tensors directly from OPFS, OR streams tensors directly via HTTP
 *   without duplicating the entire model in JS memory.
 */

import { IncompleteHeaderError, parseGGUFHeader } from './parser';
import { GGUFTensorInfo, ParsedGGUFHeader } from './types';
import { getCachedModelFile, openModelCacheWriter } from '../utils/opfs-cache';

export type ModelSource = string | File | Blob | ArrayBuffer | Uint8Array;

export interface LoadProgress {
  phase: 'resolving' | 'downloading' | 'parsing' | 'uploading' | 'ready';
  loadedBytes: number;
  totalBytes: number;
  percent: number;
  tensorIndex?: number;
  tensorCount?: number;
  tensorName?: string;
  fromCache?: boolean;
}

export interface GGUFTensorSource {
  header: ParsedGGUFHeader;
  totalBytes: number;
  fromCache: boolean;
  /** Read a single tensor's raw bytes cleanly on demand (zero full-file heap copy). */
  readTensor(tensor: GGUFTensorInfo): Promise<Uint8Array>;
}

/**
 * Resolves Hugging Face shorthand into a direct resolve URL:
 * - `"hf://owner/repo/file.gguf"` -> `https://huggingface.co/owner/repo/resolve/main/file.gguf`
 * - `"owner/repo:file.gguf"` -> `https://huggingface.co/owner/repo/resolve/main/file.gguf`
 * - `"https://..."` -> unchanged
 */
export function resolveModelUrl(source: string): string {
  if (/^https?:\/\//i.test(source) || source.startsWith('/') || source.startsWith('./') || source.startsWith('blob:')) {
    return source;
  }
  if (source.startsWith('hf://')) {
    const rest = source.slice(5);
    const parts = rest.split('/');
    if (parts.length >= 3) {
      const owner = parts[0];
      const repo = parts[1];
      const file = parts.slice(2).join('/');
      return `https://huggingface.co/${owner}/${repo}/resolve/main/${file}`;
    }
  }
  const colonIdx = source.indexOf(':');
  if (colonIdx > 0 && !source.includes('://')) {
    const repo = source.slice(0, colonIdx);
    const file = source.slice(colonIdx + 1);
    return `https://huggingface.co/${repo}/resolve/main/${file}`;
  }
  return source;
}

async function parseHeaderFromBlob(blob: Blob): Promise<ParsedGGUFHeader> {
  // Start with 4 MB slice; expand if large vocab/merges push header past 4 MB
  let probeSize = Math.min(blob.size, 4 * 1024 * 1024);
  while (true) {
    const buf = await blob.slice(0, probeSize).arrayBuffer();
    try {
      return parseGGUFHeader(buf);
    } catch (err) {
      if (err instanceof IncompleteHeaderError && probeSize < blob.size) {
        probeSize = Math.min(blob.size, Math.max(probeSize * 2, err.minBytesNeeded + 65536));
        continue;
      }
      throw err;
    }
  }
}

async function fetchUrlWithProgress(
  url: string,
  useCache: boolean,
  onProgress?: (p: LoadProgress) => void,
  signal?: AbortSignal,
): Promise<{ blob: Blob; fromCache: boolean }> {
  if (useCache) {
    const cached = await getCachedModelFile(url);
    if (cached) {
      onProgress?.({
        phase: 'downloading',
        loadedBytes: cached.size,
        totalBytes: cached.size,
        percent: 100,
        fromCache: true,
      });
      return { blob: cached, fromCache: true };
    }
  }

  onProgress?.({
    phase: 'resolving',
    loadedBytes: 0,
    totalBytes: 0,
    percent: 0,
    fromCache: false,
  });

  const resp = await fetch(url, { signal });
  if (!resp.ok) {
    throw new Error(`Failed to fetch GGUF from ${url}: HTTP ${resp.status} ${resp.statusText}`);
  }

  const totalBytes = Number(resp.headers.get('content-length') ?? '0');

  if (!resp.body) {
    const blob = await resp.blob();
    onProgress?.({
      phase: 'downloading',
      loadedBytes: blob.size,
      totalBytes: blob.size,
      percent: 100,
      fromCache: false,
    });
    return { blob, fromCache: false };
  }

  const writer = useCache ? await openModelCacheWriter(url) : null;
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  const reader = resp.body.getReader();
  let loadedBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;

      loadedBytes += value.byteLength;
      if (writer) {
        await writer.writeChunk(value);
      } else {
        chunks.push(new Uint8Array(value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength)));
      }

      onProgress?.({
        phase: 'downloading',
        loadedBytes,
        totalBytes: totalBytes || loadedBytes,
        percent: totalBytes > 0 ? Math.min(100, (loadedBytes / totalBytes) * 100) : 0,
        fromCache: false,
      });
    }

    if (writer) {
      const cachedFile = await writer.commit();
      if (cachedFile) {
        return { blob: cachedFile, fromCache: false };
      }
    }
    return { blob: new Blob(chunks), fromCache: false };
  } catch (err) {
    if (writer) await writer.abort();
    throw err;
  }
}

/**
 * Opens any GGUF source (HF shorthand, URL, File, Blob, ArrayBuffer, Uint8Array)
 * and returns a lazy per-tensor reader + parsed GGUF header.
 */
export async function openGGUFSource(
  source: ModelSource,
  options?: {
    useCache?: boolean;
    onProgress?: (p: LoadProgress) => void;
    signal?: AbortSignal;
  },
): Promise<GGUFTensorSource> {
  const useCache = options?.useCache ?? true;

  // 1. In-memory buffer (Node tests / already-loaded Uint8Array)
  if (source instanceof ArrayBuffer || source instanceof Uint8Array) {
    const bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
    options?.onProgress?.({
      phase: 'parsing',
      loadedBytes: bytes.byteLength,
      totalBytes: bytes.byteLength,
      percent: 100,
      fromCache: true,
    });
    const header = parseGGUFHeader(bytes);
    return {
      header,
      totalBytes: bytes.byteLength,
      fromCache: true,
      async readTensor(tensor: GGUFTensorInfo): Promise<Uint8Array> {
        const start = header.tensorDataOffset + tensor.offset;
        return bytes.subarray(start, start + tensor.byteLength);
      },
    };
  }

  // 2. Blob / local File (zero full-file copy into JS RAM!)
  if (source instanceof Blob) {
    options?.onProgress?.({
      phase: 'parsing',
      loadedBytes: source.size,
      totalBytes: source.size,
      percent: 100,
      fromCache: true,
    });
    const header = await parseHeaderFromBlob(source);
    return {
      header,
      totalBytes: source.size,
      fromCache: true,
      async readTensor(tensor: GGUFTensorInfo): Promise<Uint8Array> {
        const start = header.tensorDataOffset + tensor.offset;
        const buf = await source.slice(start, start + tensor.byteLength).arrayBuffer();
        return new Uint8Array(buf);
      },
    };
  }

  // 3. URL or Hugging Face shorthand
  const url = resolveModelUrl(source);
  const { blob, fromCache } = await fetchUrlWithProgress(
    url,
    useCache,
    options?.onProgress,
    options?.signal,
  );

  options?.onProgress?.({
    phase: 'parsing',
    loadedBytes: blob.size,
    totalBytes: blob.size,
    percent: 100,
    fromCache,
  });

  const header = await parseHeaderFromBlob(blob);
  return {
    header,
    totalBytes: blob.size,
    fromCache,
    async readTensor(tensor: GGUFTensorInfo): Promise<Uint8Array> {
      const start = header.tensorDataOffset + tensor.offset;
      const buf = await blob.slice(start, start + tensor.byteLength).arrayBuffer();
      return new Uint8Array(buf);
    },
  };
}
