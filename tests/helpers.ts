/** Binary GGUF v3 writer helper for unit & integration tests. */
export class GGUFWriter {
  private chunks: Uint8Array[] = [];
  private enc = new TextEncoder();

  u8(v: number) {
    this.chunks.push(new Uint8Array([v & 0xff]));
  }
  u32(v: number) {
    const b = new ArrayBuffer(4);
    new DataView(b).setUint32(0, v, true);
    this.chunks.push(new Uint8Array(b));
  }
  f32(v: number) {
    const b = new ArrayBuffer(4);
    new DataView(b).setFloat32(0, v, true);
    this.chunks.push(new Uint8Array(b));
  }
  u64(v: number) {
    const b = new ArrayBuffer(8);
    const dv = new DataView(b);
    dv.setUint32(0, v >>> 0, true);
    dv.setUint32(4, Math.floor(v / 0x1_0000_0000) >>> 0, true);
    this.chunks.push(new Uint8Array(b));
  }
  str(s: string) {
    const bytes = this.enc.encode(s);
    this.u64(bytes.byteLength);
    this.chunks.push(bytes);
  }
  bytes(b: Uint8Array) {
    this.chunks.push(b);
  }
  padTo(align: number) {
    const len = this.byteLength();
    const rem = len % align;
    if (rem !== 0) {
      this.chunks.push(new Uint8Array(align - rem));
    }
  }
  byteLength(): number {
    return this.chunks.reduce((acc, c) => acc + c.byteLength, 0);
  }
  build(): Uint8Array {
    const out = new Uint8Array(this.byteLength());
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  }
}
