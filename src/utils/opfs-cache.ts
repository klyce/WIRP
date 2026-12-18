/**
 * Persistent Origin Private File System (OPFS) cache for GGUF models.
 *
 * Allows instant zero-network reloads on mobile & desktop browsers without
 * holding the entire 200MB-2GB model in JS heap RAM.
 */

const CACHE_DIR_NAME = 'wirp-models-v1';

export function isOpfsAvailable(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.storage !== 'undefined' &&
    typeof navigator.storage.getDirectory === 'function'
  );
}

function keyToFileName(key: string): string {
  // Simple FNV-1a 64-bit-ish hash + sanitized tail for readable debugging
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5;
  for (let i = 0; i < key.length; i++) {
    const c = key.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x01000193) >>> 0;
  }
  const tail = key
    .split('/')
    .pop()
    ?.replace(/[^a-zA-Z0-9._-]/g, '_')
    .slice(-48) ?? 'model.gguf';
  return `${h1.toString(16)}_${h2.toString(16)}_${tail}`;
}

async function getCacheDir(): Promise<FileSystemDirectoryHandle | null> {
  if (!isOpfsAvailable()) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(CACHE_DIR_NAME, { create: true });
  } catch {
    return null;
  }
}

export async function getCachedModelFile(key: string): Promise<File | null> {
  const dir = await getCacheDir();
  if (!dir) return null;
  const fileName = keyToFileName(key);
  try {
    const handle = await dir.getFileHandle(fileName, { create: false });
    const file = await handle.getFile();
    // Verify completeness via sidecar `.ok` marker
    try {
      await dir.getFileHandle(`${fileName}.ok`, { create: false });
      return file.size > 0 ? file : null;
    } catch {
      return null;
    }
  } catch {
    return null;
  }
}

export interface OpfsWriter {
  writeChunk(chunk: Uint8Array): Promise<void>;
  commit(): Promise<File | null>;
  abort(): Promise<void>;
}

/**
 * Open a streaming OPFS file writer so incoming HTTP chunks are written straight
 * to flash storage instead of accumulating in JS RAM.
 */
export async function openModelCacheWriter(key: string): Promise<OpfsWriter | null> {
  const dir = await getCacheDir();
  if (!dir) return null;
  const fileName = keyToFileName(key);

  try {
    const handle = await dir.getFileHandle(fileName, { create: true });
    if (typeof handle.createWritable !== 'function') {
      return null;
    }
    const writable = await handle.createWritable();

    return {
      async writeChunk(chunk: Uint8Array) {
        const buf =
          chunk.byteOffset === 0 && chunk.byteLength === chunk.buffer.byteLength
            ? (chunk.buffer as ArrayBuffer)
            : chunk.slice().buffer;
        await writable.write(buf);
      },
      async commit() {
        await writable.close();
        const okHandle = await dir.getFileHandle(`${fileName}.ok`, { create: true });
        const okW = await okHandle.createWritable();
        await okW.write('ok');
        await okW.close();
        return await handle.getFile();
      },
      async abort() {
        try {
          await writable.abort();
        } catch {
          // ignore
        }
        try {
          await dir.removeEntry(fileName);
        } catch {
          // ignore
        }
      },
    };
  } catch {
    return null;
  }
}

export async function listCachedModels(): Promise<Array<{ name: string; size: number }>> {
  const dir = await getCacheDir();
  if (!dir) return [];
  const entries: Array<{ name: string; size: number }> = [];
  try {
    // @ts-expect-error Async iterator on FileSystemDirectoryHandle in modern browsers
    for await (const [name, handle] of dir.entries()) {
      if (handle.kind === 'file' && !name.endsWith('.ok')) {
        const f = await (handle as FileSystemFileHandle).getFile();
        entries.push({ name, size: f.size });
      }
    }
  } catch {
    // ignore
  }
  return entries;
}

export async function clearModelCache(): Promise<void> {
  if (!isOpfsAvailable()) return;
  try {
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(CACHE_DIR_NAME, { recursive: true });
  } catch {
    // ignore
  }
}
