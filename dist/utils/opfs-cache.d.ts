/**
 * Persistent Origin Private File System (OPFS) cache for GGUF models.
 *
 * Allows instant zero-network reloads on mobile & desktop browsers without
 * holding the entire 200MB-2GB model in JS heap RAM.
 */
export declare function isOpfsAvailable(): boolean;
export declare function getCachedModelFile(key: string): Promise<File | null>;
export interface OpfsWriter {
    writeChunk(chunk: Uint8Array): Promise<void>;
    commit(): Promise<File | null>;
    abort(): Promise<void>;
}
/**
 * Open a streaming OPFS file writer so incoming HTTP chunks are written straight
 * to flash storage instead of accumulating in JS RAM.
 */
export declare function openModelCacheWriter(key: string): Promise<OpfsWriter | null>;
export declare function listCachedModels(): Promise<Array<{
    name: string;
    size: number;
}>>;
export declare function clearModelCache(): Promise<void>;
