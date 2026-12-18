async function M(t) {
  let e;
  if (t.wasmBytes)
    e = t.wasmBytes instanceof Uint8Array ? t.wasmBytes.buffer.slice(
      t.wasmBytes.byteOffset,
      t.wasmBytes.byteOffset + t.wasmBytes.byteLength
    ) : t.wasmBytes;
  else {
    const a = t.simd ? "wirp_simd.wasm" : "wirp_scalar.wasm", o = typeof globalThis < "u" && typeof globalThis.location?.href == "string" ? globalThis.location.href : null, p = t.wasmUrl ?? (o ? new URL(`./wasm/${a}`, o).href : `/wasm/${a}`);
    if (typeof fetch < "u" && (typeof window < "u" || typeof self < "u")) {
      const i = await fetch(p);
      if (!i.ok)
        throw new Error(`Failed to fetch WIRP WASM binary from ${p}: HTTP ${i.status}`);
      e = await i.arrayBuffer();
    } else {
      const i = "node:fs/promises", A = "node:path", L = await import(
        /* @vite-ignore */
        i
      ), b = await import(
        /* @vite-ignore */
        A
      ), h = globalThis.process.cwd(), T = [
        b.resolve(h, "public/wasm", a),
        b.resolve(h, "dist/wasm", a)
      ];
      let w = null;
      for (const I of T)
        try {
          w = await L.readFile(I);
          break;
        } catch {
        }
      if (!w)
        throw new Error(
          `Could not locate ${a} in public/wasm or dist/wasm. Run "npm run build:wasm" first.`
        );
      e = w.buffer.slice(w.byteOffset, w.byteOffset + w.byteLength);
    }
  }
  const { instance: r } = await WebAssembly.instantiate(e, {});
  return r.exports;
}
const u = 0, O = 1, x = 2, B = 3, R = 4;
let s, y = 0, c = 0, n, _, g, f = 0, d = 0, l = 0, m = 0;
const C = /* @__PURE__ */ new Map();
function S(t, e) {
  t > d && (f && s.wirp_free(f, d * 4), d = Math.max(t, 4096), f = s.wirp_alloc(d * 4)), e > m && (l && s.wirp_free(l, m * 4), m = Math.max(e, 4096), l = s.wirp_alloc(m * 4));
}
function U() {
  let t = Atomics.load(n, u);
  for (; ; ) {
    Atomics.wait(n, u, t), t = Atomics.load(n, u);
    const e = Atomics.load(n, O);
    if (e === 2)
      break;
    if (e === 1) {
      const r = Atomics.load(n, x), a = Atomics.load(n, B), o = C.get(r);
      if (o && o.rowCount > 0) {
        S(a, o.rowCount), new Float32Array(s.memory.buffer, f, a).set(_.subarray(0, a)), s.wirp_shard_matvec(y, r, f, a, l, o.rowCount);
        const i = new Float32Array(s.memory.buffer, l, o.rowCount);
        g.set(i, o.rowStart);
      }
      Atomics.add(n, R, 1);
    }
  }
}
typeof self < "u" && typeof window > "u" && (self.onmessage = async (t) => {
  const e = t.data;
  if (e.type === "init") {
    c = e.workerId, s = await M({ simd: e.simd, wasmUrl: e.wasmUrl }), y = s.wirp_shard_store_create();
    const r = e.sab;
    n = new Int32Array(r, 0, 16), _ = new Float32Array(r, e.xOffset, e.maxCols), g = new Float32Array(r, e.yOffset, e.maxRows), self.postMessage({ type: "ready", workerId: c });
  } else if (e.type === "register") {
    const r = new Uint8Array(e.bytes), a = s.wirp_alloc(r.byteLength);
    new Uint8Array(s.memory.buffer, a, r.byteLength).set(r);
    const o = s.wirp_shard_register(
      y,
      e.slotId,
      e.qtype,
      e.rowCount,
      e.cols,
      a,
      r.byteLength,
      e.repackQ4K ? 1 : 0
    );
    if (s.wirp_free(a, r.byteLength), o !== 0) {
      self.postMessage({ type: "error", workerId: c, message: `register failed rc=${o}` });
      return;
    }
    C.set(e.slotId, {
      rowStart: e.rowStart,
      rowCount: e.rowCount,
      cols: e.cols
    }), self.postMessage({ type: "registered", workerId: c, slotId: e.slotId });
  } else e.type === "enter_loop" && (self.postMessage({ type: "loop_entered", workerId: c }), U(), f && s.wirp_free(f, d * 4), l && s.wirp_free(l, m * 4), s.wirp_shard_store_destroy(y), self.close());
});
//# sourceMappingURL=wasm-worker-DzDu-fei.js.map
