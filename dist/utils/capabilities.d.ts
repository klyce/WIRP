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
export declare function detectWasmSimd(): boolean;
export declare function detectCapabilities(): Promise<DeviceCapabilities>;
