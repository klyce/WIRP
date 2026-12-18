/**
 * Streaming-friendly GGUF v2 / v3 header parser and architecture config extractor.
 */
import { MappedTensorSlot, ModelArchConfig, ParsedGGUFHeader } from './types';
export declare class IncompleteHeaderError extends Error {
    readonly minBytesNeeded: number;
    constructor(minBytesNeeded: number);
}
/**
 * Parse GGUF v2 or v3 header & tensor table from a buffer containing at least the header.
 * Throws `IncompleteHeaderError` if the buffer is too small so streaming loaders can expand the Range fetch.
 */
export declare function parseGGUFHeader(buffer: ArrayBuffer | Uint8Array): ParsedGGUFHeader;
/**
 * Extract normalized transformer architecture config from parsed GGUF metadata.
 */
export declare function extractModelConfig(header: ParsedGGUFHeader, maxContextOverride?: number): ModelArchConfig;
/**
 * Maps a GGUF tensor name to WIRP's `(TensorKind, layer)` slot.
 * Returns `null` for non-inference metadata tensors (e.g. `rope_freqs.weight`).
 */
export declare function mapTensorNameToSlot(name: string): MappedTensorSlot | null;
