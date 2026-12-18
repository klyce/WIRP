/**
 * Hardware & browser runtime capability detection for WIRP.
 * Automatically selects the fastest safe backend across desktops and 8-year-old phones.
 */

export type BackendKind = 'webgpu' | 'wasm-simd-mt' | 'wasm-simd' | 'wasm-scalar';

export interface DeviceCapabilities {
  webgpu: boolean;
  webgpuMaxStorageBuffer: number;
  webgpuMaxBufferSize: number;
  webgpuAdapterName: string | null;
  wasmSimd: boolean;
  sharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  hardwareConcurrency: number;
  deviceMemoryGB: number | null;
  opfs: boolean;
  recommendedBackend: BackendKind;
}

// Minimal valid WASM module containing a single `v128.const` instruction to test SIMD128 support.
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0x0b,
]);

export function detectWasmSimd(): boolean {
  try {
    return typeof WebAssembly !== 'undefined' && WebAssembly.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

export async function detectCapabilities(): Promise<DeviceCapabilities> {
  const wasmSimd = detectWasmSimd();
  const crossOriginIsolated =
    typeof globalThis !== 'undefined' && Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  const sharedArrayBuffer =
    typeof SharedArrayBuffer !== 'undefined' && (crossOriginIsolated || typeof window === 'undefined');
  const hardwareConcurrency =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;
  const deviceMemoryGB =
    typeof navigator !== 'undefined' && 'deviceMemory' in navigator
      ? Number((navigator as unknown as { deviceMemory: number }).deviceMemory)
      : null;
  const opfs =
    typeof navigator !== 'undefined' &&
    typeof navigator.storage !== 'undefined' &&
    typeof navigator.storage.getDirectory === 'function';

  let webgpu = false;
  let webgpuMaxStorageBuffer = 0;
  let webgpuMaxBufferSize = 0;
  let webgpuAdapterName: string | null = null;

  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (adapter) {
        webgpu = true;
        webgpuMaxStorageBuffer = adapter.limits.maxStorageBufferBindingSize;
        webgpuMaxBufferSize = adapter.limits.maxBufferSize;
        const info = (adapter as GPUAdapter & { info?: { description?: string; vendor?: string; architecture?: string } }).info;
        if (info) {
          webgpuAdapterName =
            info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'WebGPU GPU';
        } else {
          webgpuAdapterName = 'WebGPU GPU';
        }
      }
    } catch {
      webgpu = false;
    }
  }

  let recommendedBackend: BackendKind;
  if (webgpu) {
    recommendedBackend = 'webgpu';
  } else if (wasmSimd && sharedArrayBuffer && hardwareConcurrency >= 2 && typeof Worker !== 'undefined') {
    recommendedBackend = 'wasm-simd-mt';
  } else if (wasmSimd) {
    recommendedBackend = 'wasm-simd';
  } else {
    recommendedBackend = 'wasm-scalar';
  }

  return {
    webgpu,
    webgpuMaxStorageBuffer,
    webgpuMaxBufferSize,
    webgpuAdapterName,
    wasmSimd,
    sharedArrayBuffer,
    crossOriginIsolated,
    hardwareConcurrency,
    deviceMemoryGB,
    opfs,
    recommendedBackend,
  };
}
