/**
 * WIRP Row-Sharded WASM SIMD128 Worker.
 *
 * Each worker owns ONLY its `1/N` slice of every weight matrix (ZERO RAM duplication!)
 * and runs a lock-free `Atomics.wait` dispatch loop over a tiny SharedArrayBuffer
 * holding just the current activation vector `x` (~4-16 KB) and output slice `y`.
 */

import { loadWirpWasm, WirpWasmExports } from './wasm-loader';

// Control slots in `ctrl: Int32Array` (inside SharedArrayBuffer)
export const CTRL_GEN = 0;         // Incremented by coordinator to wake workers
export const CTRL_CMD = 1;         // 0 = idle, 1 = matvec, 2 = shutdown
export const CTRL_SLOT_ID = 2;     // Weight slot ID to compute
export const CTRL_COLS = 3;        // Input vector length
export const CTRL_DONE_COUNT = 4;  // Atomic counter incremented as each worker finishes

interface ShardMeta {
  rowStart: number;
  rowCount: number;
  cols: number;
}

let wasm: WirpWasmExports;
let storeId = 0;
let workerId = 0;
let ctrl: Int32Array;
let xShared: Float32Array;
let yShared: Float32Array;
let wasmXPtr = 0;
let wasmXCap = 0;
let wasmYPtr = 0;
let wasmYCap = 0;
const shards = new Map<number, ShardMeta>();

function ensureBuffers(cols: number, rows: number): void {
  if (cols > wasmXCap) {
    if (wasmXPtr) wasm.wirp_free(wasmXPtr, wasmXCap * 4);
    wasmXCap = Math.max(cols, 4096);
    wasmXPtr = wasm.wirp_alloc(wasmXCap * 4);
  }
  if (rows > wasmYCap) {
    if (wasmYPtr) wasm.wirp_free(wasmYPtr, wasmYCap * 4);
    wasmYCap = Math.max(rows, 4096);
    wasmYPtr = wasm.wirp_alloc(wasmYCap * 4);
  }
}

function runWaitLoop(): void {
  let lastGen = Atomics.load(ctrl, CTRL_GEN);
  while (true) {
    Atomics.wait(ctrl, CTRL_GEN, lastGen);
    lastGen = Atomics.load(ctrl, CTRL_GEN);
    const cmd = Atomics.load(ctrl, CTRL_CMD);
    if (cmd === 2) {
      break;
    }
    if (cmd === 1) {
      const slotId = Atomics.load(ctrl, CTRL_SLOT_ID);
      const cols = Atomics.load(ctrl, CTRL_COLS);
      const meta = shards.get(slotId);
      if (meta && meta.rowCount > 0) {
        ensureBuffers(cols, meta.rowCount);
        const xView = new Float32Array(wasm.memory.buffer, wasmXPtr, cols);
        xView.set(xShared.subarray(0, cols));

        wasm.wirp_shard_matvec(storeId, slotId, wasmXPtr, cols, wasmYPtr, meta.rowCount);

        const yView = new Float32Array(wasm.memory.buffer, wasmYPtr, meta.rowCount);
        yShared.set(yView, meta.rowStart);
      }
      Atomics.add(ctrl, CTRL_DONE_COUNT, 1);
    }
  }
}

if (typeof self !== 'undefined' && typeof window === 'undefined') {
self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    workerId = msg.workerId;
    wasm = await loadWirpWasm({ simd: msg.simd, wasmUrl: msg.wasmUrl });
    storeId = wasm.wirp_shard_store_create();

    const sab: SharedArrayBuffer = msg.sab;
    ctrl = new Int32Array(sab, 0, 16);
    xShared = new Float32Array(sab, msg.xOffset, msg.maxCols);
    yShared = new Float32Array(sab, msg.yOffset, msg.maxRows);

    self.postMessage({ type: 'ready', workerId });
  } else if (msg.type === 'register') {
    const bytes = new Uint8Array(msg.bytes);
    const ptr = wasm.wirp_alloc(bytes.byteLength);
    new Uint8Array(wasm.memory.buffer, ptr, bytes.byteLength).set(bytes);
    const rc = wasm.wirp_shard_register(
      storeId,
      msg.slotId,
      msg.qtype,
      msg.rowCount,
      msg.cols,
      ptr,
      bytes.byteLength,
      msg.repackQ4K ? 1 : 0,
    );
    wasm.wirp_free(ptr, bytes.byteLength);
    if (rc !== 0) {
      self.postMessage({ type: 'error', workerId, message: `register failed rc=${rc}` });
      return;
    }
    shards.set(msg.slotId, {
      rowStart: msg.rowStart,
      rowCount: msg.rowCount,
      cols: msg.cols,
    });
    self.postMessage({ type: 'registered', workerId, slotId: msg.slotId });
  } else if (msg.type === 'enter_loop') {
    self.postMessage({ type: 'loop_entered', workerId });
    runWaitLoop();
    if (wasmXPtr) wasm.wirp_free(wasmXPtr, wasmXCap * 4);
    if (wasmYPtr) wasm.wirp_free(wasmYPtr, wasmYCap * 4);
    wasm.wirp_shard_store_destroy(storeId);
    self.close();
  }
};
}
