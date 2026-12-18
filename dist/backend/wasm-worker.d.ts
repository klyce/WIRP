/**
 * WIRP Row-Sharded WASM SIMD128 Worker.
 *
 * Each worker owns ONLY its `1/N` slice of every weight matrix (ZERO RAM duplication!)
 * and runs a lock-free `Atomics.wait` dispatch loop over a tiny SharedArrayBuffer
 * holding just the current activation vector `x` (~4-16 KB) and output slice `y`.
 */
export declare const CTRL_GEN = 0;
export declare const CTRL_CMD = 1;
export declare const CTRL_SLOT_ID = 2;
export declare const CTRL_COLS = 3;
export declare const CTRL_DONE_COUNT = 4;
