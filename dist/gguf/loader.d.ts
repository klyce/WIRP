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
import { GGUFTensorInfo, ParsedGGUFHeader } from './types';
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
export declare function resolveModelUrl(source: string): string;
/**
 * Opens any GGUF source (HF shorthand, URL, File, Blob, ArrayBuffer, Uint8Array)
 * and returns a lazy per-tensor reader + parsed GGUF header.
 */
export declare function openGGUFSource(source: ModelSource, options?: {
    useCache?: boolean;
    onProgress?: (p: LoadProgress) => void;
    signal?: AbortSignal;
}): Promise<GGUFTensorSource>;
