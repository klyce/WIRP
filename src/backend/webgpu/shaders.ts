/**
 * Fused WGSL Compute Shaders for WIRP WebGPU Backend.
 *
 * All quantized matvec shaders dequantize directly in GPU registers from raw
 * GGUF bytes (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, F16, F32), keeping VRAM footprint
 * identical to the compressed GGUF file and saturating GPU memory bandwidth.
 *
 * Uses 2D workgroup indexing (`row = wg_id.x + wg_id.y * params.grid_x`) so
 * large vocabularies (e.g. Qwen2.5's 151,936-row lm_head) never exceed WebGPU's
 * 65,535 maxComputeWorkgroupsPerDimension limit.
 */

const BYTE_READER_HELPERS = /* wgsl */ `
fn read_u8(byte_off: u32) -> u32 {
  let w = weights[byte_off >> 2u];
  return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8(byte_off: u32) -> i32 {
  let u = read_u8(byte_off);
  return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16(byte_off: u32) -> u32 {
  let lo = read_u8(byte_off);
  let hi = read_u8(byte_off + 1u);
  return lo | (hi << 8u);
}

fn read_f16(byte_off: u32) -> f32 {
  return unpack2x16float(read_u16(byte_off)).x;
}

fn get_scale_min_k4(j: u32, scales_byte_off: u32) -> vec2<f32> {
  if (j < 4u) {
    let sc = read_u8(scales_byte_off + j) & 63u;
    let mn = read_u8(scales_byte_off + j + 4u) & 63u;
    return vec2<f32>(f32(sc), f32(mn));
  } else {
    let b_hi = read_u8(scales_byte_off + j + 4u);
    let sc = (b_hi & 0x0Fu) | ((read_u8(scales_byte_off + j - 4u) >> 6u) << 4u);
    let mn = (b_hi >> 4u) | ((read_u8(scales_byte_off + j) >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(mn));
  }
}
`;

export const SHADER_MATVEC_Q4_K = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 256u;
  // Q4_K block = 144 bytes = 36 u32s (100% 4-byte aligned!)
  let row_u32_off = row * nb * 36u;

  // 16 threads cooperate per super-block (4 parallel super-block strides across 64 threads)
  let lane = lid & 15u;       // 0..15 -> 2 bytes (4 low + 4 high elements) per chunk
  let sb_stride = lid >> 4u;  // 0..3

  var acc: f32 = 0.0;

  for (var b = sb_stride; b < nb; b = b + 4u) {
    let blk_u32 = row_u32_off + b * 36u;
    let blk_byte = blk_u32 * 4u;
    let d_pair = unpack2x16float(weights[blk_u32]);
    let d = d_pair.x;
    let dmin = d_pair.y;
    let scales_off = blk_byte + 4u;
    let x_base = b * 256u;

    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let sm1 = get_scale_min_k4(c * 2u, scales_off);
      let sm2 = get_scale_min_k4(c * 2u + 1u, scales_off);
      let d1 = d * sm1.x;
      let m1 = dmin * sm1.y;
      let d2 = d * sm2.x;
      let m2 = dmin * sm2.y;

      // Each lane handles 2 consecutive bytes in qs[c*32 .. c*32+32]
      let l0 = lane * 2u;
      let l1 = l0 + 1u;
      let b0 = read_u8(blk_byte + 16u + c * 32u + l0);
      let b1 = read_u8(blk_byte + 16u + c * 32u + l1);

      let xc = x_base + c * 64u;
      acc += (d1 * f32(b0 & 0x0Fu) - m1) * x[xc + l0];
      acc += (d1 * f32(b1 & 0x0Fu) - m1) * x[xc + l1];
      acc += (d2 * f32(b0 >> 4u) - m2) * x[xc + 32u + l0];
      acc += (d2 * f32(b1 >> 4u) - m2) * x[xc + 32u + l1];
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();

  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) {
      wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    y[row] = wg_sum[0];
  }
}
`;

export const SHADER_MATVEC_Q5_K = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 256u;
  // Q5_K block = 176 bytes = 44 u32s
  let row_u32_off = row * nb * 44u;

  let lane = lid & 15u;
  let sb_stride = lid >> 4u;
  var acc: f32 = 0.0;

  for (var b = sb_stride; b < nb; b = b + 4u) {
    let blk_u32 = row_u32_off + b * 44u;
    let blk_byte = blk_u32 * 4u;
    let d_pair = unpack2x16float(weights[blk_u32]);
    let d = d_pair.x;
    let dmin = d_pair.y;
    let scales_off = blk_byte + 4u;
    let qh_off = blk_byte + 16u;
    let qs_off = blk_byte + 48u;
    let x_base = b * 256u;

    let l0 = lane * 2u;
    let l1 = l0 + 1u;
    let qh0 = read_u8(qh_off + l0);
    let qh1 = read_u8(qh_off + l1);

    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let sm1 = get_scale_min_k4(c * 2u, scales_off);
      let sm2 = get_scale_min_k4(c * 2u + 1u, scales_off);
      let d1 = d * sm1.x;
      let m1 = dmin * sm1.y;
      let d2 = d * sm2.x;
      let m2 = dmin * sm2.y;

      let u1 = 1u << (c * 2u);
      let u2 = 1u << (c * 2u + 1u);

      let b0 = read_u8(qs_off + c * 32u + l0);
      let b1 = read_u8(qs_off + c * 32u + l1);

      let q0_lo = (b0 & 0x0Fu) + select(0u, 16u, (qh0 & u1) != 0u);
      let q1_lo = (b1 & 0x0Fu) + select(0u, 16u, (qh1 & u1) != 0u);
      let q0_hi = (b0 >> 4u) + select(0u, 16u, (qh0 & u2) != 0u);
      let q1_hi = (b1 >> 4u) + select(0u, 16u, (qh1 & u2) != 0u);

      let xc = x_base + c * 64u;
      acc += (d1 * f32(q0_lo) - m1) * x[xc + l0];
      acc += (d1 * f32(q1_lo) - m1) * x[xc + l1];
      acc += (d2 * f32(q0_hi) - m2) * x[xc + 32u + l0];
      acc += (d2 * f32(q1_hi) - m2) * x[xc + 32u + l1];
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_Q6_K = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 256u;
  // Q6_K block = 210 bytes
  let row_byte_off = row * nb * 210u;

  // 16 threads per super-block -> each handles 2 l-indices in each half
  let lane = lid & 15u;
  let sb_stride = lid >> 4u;
  var acc: f32 = 0.0;

  for (var b = sb_stride; b < nb; b = b + 4u) {
    let blk = row_byte_off + b * 210u;
    let d = read_f16(blk + 208u);
    let x_base = b * 256u;

    for (var half: u32 = 0u; half < 2u; half = half + 1u) {
      let ql_off = blk + half * 64u;
      let qh_off = blk + 128u + half * 32u;
      let sc_off = blk + 192u + half * 8u;
      let xh = x_base + half * 128u;

      for (var k: u32 = 0u; k < 2u; k = k + 1u) {
        let l = lane * 2u + k;
        let is_idx = l / 16u;

        let ql0 = read_u8(ql_off + l);
        let ql1 = read_u8(ql_off + l + 32u);
        let qhv = read_u8(qh_off + l);

        let q1 = f32(i32((ql0 & 0x0Fu) | (((qhv >> 0u) & 3u) << 4u)) - 32);
        let q2 = f32(i32((ql1 & 0x0Fu) | (((qhv >> 2u) & 3u) << 4u)) - 32);
        let q3 = f32(i32((ql0 >> 4u) | (((qhv >> 4u) & 3u) << 4u)) - 32);
        let q4 = f32(i32((ql1 >> 4u) | (((qhv >> 6u) & 3u) << 4u)) - 32);

        let s0 = f32(read_i8(sc_off + is_idx + 0u));
        let s2 = f32(read_i8(sc_off + is_idx + 2u));
        let s4 = f32(read_i8(sc_off + is_idx + 4u));
        let s6 = f32(read_i8(sc_off + is_idx + 6u));

        acc += d * (
          s0 * q1 * x[xh + l] +
          s2 * q2 * x[xh + l + 32u] +
          s4 * q3 * x[xh + l + 64u] +
          s6 * q4 * x[xh + l + 96u]
        );
      }
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_Q8_0 = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 34u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 34u;
    let d = read_f16(blk);
    let x_base = b * 32u;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
      s += f32(read_i8(blk + 2u + j)) * x[x_base + j];
    }
    acc += d * s;
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_Q4_0 = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 18u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 18u;
    let d = read_f16(blk);
    let x_base = b * 32u;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let byte_v = read_u8(blk + 2u + j);
      let q0 = f32(i32(byte_v & 0x0Fu) - 8);
      let q1 = f32(i32(byte_v >> 4u) - 8);
      s += q0 * x[x_base + j] + q1 * x[x_base + 16u + j];
    }
    acc += d * s;
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_Q4_1 = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 20u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 20u;
    let d = read_f16(blk);
    let m = read_f16(blk + 2u);
    let x_base = b * 32u;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let byte_v = read_u8(blk + 4u + j);
      acc += (f32(byte_v & 0x0Fu) * d + m) * x[x_base + j];
      acc += (f32(byte_v >> 4u) * d + m) * x[x_base + 16u + j];
    }
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_Q5_0 = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

${BYTE_READER_HELPERS}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let nb = params.cols / 32u;
  let row_byte_off = row * nb * 22u;
  var acc: f32 = 0.0;

  for (var b = lid; b < nb; b = b + 64u) {
    let blk = row_byte_off + b * 22u;
    let d = read_f16(blk);
    let qh = read_u8(blk + 2u)
      | (read_u8(blk + 3u) << 8u)
      | (read_u8(blk + 4u) << 16u)
      | (read_u8(blk + 5u) << 24u);
    let x_base = b * 32u;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let byte_v = read_u8(blk + 6u + j);
      let xh0 = ((qh >> j) & 1u) << 4u;
      let xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
      let q0 = f32(i32((byte_v & 0x0Fu) | xh0) - 16);
      let q1 = f32(i32((byte_v >> 4u) | xh1) - 16);
      s += q0 * x[x_base + j] + q1 * x[x_base + 16u + j];
    }
    acc += d * s;
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_F16 = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let pairs = params.cols / 2u;
  let row_off = row * pairs;
  var acc: f32 = 0.0;

  for (var i = lid; i < pairs; i = i + 64u) {
    let w = unpack2x16float(weights[row_off + i]);
    acc += w.x * x[i * 2u] + w.y * x[i * 2u + 1u];
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_MATVEC_F32 = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  grid_x: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let row = wg_id.x + wg_id.y * params.grid_x;
  if (row >= params.rows) { return; }

  let lid = local_id.x;
  let row_off = row * params.cols;
  var acc: f32 = 0.0;

  for (var i = lid; i < params.cols; i = i + 64u) {
    acc += weights[row_off + i] * x[i];
  }

  wg_sum[lid] = acc;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_sum[lid] = wg_sum[lid] + wg_sum[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { y[row] = wg_sum[0]; }
}
`;

export const SHADER_RMSNORM = /* wgsl */ `
struct Params {
  n: u32,
  n_heads: u32,
  eps: f32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_ss: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let head = wg_id.x;
  if (head >= params.n_heads) { return; }
  let lid = local_id.x;
  let n = params.n;
  let base = head * n;

  var ss: f32 = 0.0;
  for (var i = lid; i < n; i = i + 64u) {
    let v = x[base + i];
    ss += v * v;
  }
  wg_ss[lid] = ss;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_ss[lid] = wg_ss[lid] + wg_ss[lid + s]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(wg_ss[0] / f32(n) + params.eps);
  for (var i = lid; i < n; i = i + 64u) {
    out[base + i] = x[base + i] * inv_rms * w[i];
  }
}
`;

export const SHADER_RMSNORM_INPLACE = /* wgsl */ `
struct Params {
  n: u32,
  n_heads: u32,
  eps: f32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> wg_ss: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let head = wg_id.x;
  if (head >= params.n_heads) { return; }
  let lid = local_id.x;
  let n = params.n;
  let base = head * n;

  var ss: f32 = 0.0;
  for (var i = lid; i < n; i = i + 64u) {
    let v = x[base + i];
    ss += v * v;
  }
  wg_ss[lid] = ss;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_ss[lid] = wg_ss[lid] + wg_ss[lid + s]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(wg_ss[0] / f32(n) + params.eps);
  for (var i = lid; i < n; i = i + 64u) {
    x[base + i] = x[base + i] * inv_rms * w[i];
  }
}
`;

export const SHADER_ROPE_AND_KV = /* wgsl */ `
struct Params {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  rotary_dim: u32,
  pos: u32,
  max_seq_len: u32,
  rope_neox: u32,
  rope_freq_base: f32,
};

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read_write> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let half_rot = params.rotary_dim / 2u;
  let total_q_pairs = params.n_heads * half_rot;
  let total_k_pairs = params.n_kv_heads * half_rot;

  // 1. Rotate Q
  if (idx < total_q_pairs) {
    let h = idx / half_rot;
    let i = idx % half_rot;
    let freq = 1.0 / pow(params.rope_freq_base, f32(2u * i) / f32(params.rotary_dim));
    let angle = f32(params.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let base = h * params.head_dim;
    if (params.rope_neox != 0u) {
      let v0 = q[base + i];
      let v1 = q[base + i + half_rot];
      q[base + i] = v0 * c - v1 * s;
      q[base + i + half_rot] = v0 * s + v1 * c;
    } else {
      let v0 = q[base + 2u * i];
      let v1 = q[base + 2u * i + 1u];
      q[base + 2u * i] = v0 * c - v1 * s;
      q[base + 2u * i + 1u] = v0 * s + v1 * c;
    }
  }

  // 2. Rotate K
  if (idx < total_k_pairs) {
    let h = idx / half_rot;
    let i = idx % half_rot;
    let freq = 1.0 / pow(params.rope_freq_base, f32(2u * i) / f32(params.rotary_dim));
    let angle = f32(params.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let base = h * params.head_dim;
    if (params.rope_neox != 0u) {
      let v0 = k[base + i];
      let v1 = k[base + i + half_rot];
      let r0 = v0 * c - v1 * s;
      let r1 = v0 * s + v1 * c;
      k[base + i] = r0;
      k[base + i + half_rot] = r1;
      let kv_base = (h * params.max_seq_len + params.pos) * params.head_dim;
      k_cache[kv_base + i] = r0;
      k_cache[kv_base + i + half_rot] = r1;
    } else {
      let v0 = k[base + 2u * i];
      let v1 = k[base + 2u * i + 1u];
      let r0 = v0 * c - v1 * s;
      let r1 = v0 * s + v1 * c;
      k[base + 2u * i] = r0;
      k[base + 2u * i + 1u] = r1;
      let kv_base = (h * params.max_seq_len + params.pos) * params.head_dim;
      k_cache[kv_base + 2u * i] = r0;
      k_cache[kv_base + 2u * i + 1u] = r1;
    }
  }

  // 3. Store V (and any unrotated K tail if rotary_dim < head_dim)
  let total_kv = params.n_kv_heads * params.head_dim;
  if (idx < total_kv) {
    let h = idx / params.head_dim;
    let d = idx % params.head_dim;
    let kv_base = (h * params.max_seq_len + params.pos) * params.head_dim;
    v_cache[kv_base + d] = v[idx];
    if (d >= params.rotary_dim) {
      k_cache[kv_base + d] = k[idx];
    }
  }
}
`;

export const SHADER_GQA_ATTENTION = /* wgsl */ `
struct Params {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
  max_seq_len: u32,
  scale: f32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

// Only 256 bytes of workgroup memory (well under every GPU's 16 KB limit, any context length!)
var<workgroup> wg_tmp: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let h = wg_id.x;
  if (h >= params.n_heads) { return; }

  let lid = local_id.x;
  let hd = params.head_dim;
  let seq_len = params.seq_len;
  let kv_mul = params.n_heads / params.n_kv_heads;
  let kv_h = h / kv_mul;
  let q_off = h * hd;
  let kv_head_base = kv_h * params.max_seq_len * hd;
  let score_base = h * params.max_seq_len;

  // 1. Compute attention scores across all cached positions [0..seq_len)
  var local_max: f32 = -3.402823e38;
  for (var t = lid; t < seq_len; t = t + 64u) {
    let k_off = kv_head_base + t * hd;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < hd; d = d + 1u) {
      dot += q[q_off + d] * k_cache[k_off + d];
    }
    let s = dot * params.scale;
    scores[score_base + t] = s;
    local_max = max(local_max, s);
  }

  wg_tmp[lid] = local_max;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_tmp[lid] = max(wg_tmp[lid], wg_tmp[lid + s]); }
    workgroupBarrier();
  }
  let max_score = wg_tmp[0];
  storageBarrier();

  // 2. Exponentiate & sum
  var local_sum: f32 = 0.0;
  for (var t = lid; t < seq_len; t = t + 64u) {
    let e = exp(scores[score_base + t] - max_score);
    scores[score_base + t] = e;
    local_sum += e;
  }

  wg_tmp[lid] = local_sum;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { wg_tmp[lid] = wg_tmp[lid] + wg_tmp[lid + s]; }
    workgroupBarrier();
  }
  let inv_sum = 1.0 / wg_tmp[0];
  storageBarrier();

  // 3. Weighted sum of V vectors (each thread computes one or more head_dim elements!)
  for (var d = lid; d < hd; d = d + 64u) {
    var val: f32 = 0.0;
    for (var t: u32 = 0u; t < seq_len; t = t + 1u) {
      val += (scores[score_base + t] * inv_sum) * v_cache[kv_head_base + t * hd + d];
    }
    out[q_off + d] = val;
  }
}
`;

export const SHADER_SWIGLU = /* wgsl */ `
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };

@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let g = gate[i];
  gate[i] = (g / (1.0 + exp(-g))) * up[i];
}
`;

export const SHADER_ADD_INPLACE = /* wgsl */ `
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };

@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  dst[i] = dst[i] + src[i];
}
`;
