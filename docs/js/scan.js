/**
 * The 4-bit copy of the LM head that the graphs score the vocabulary with, made here from the fp16 embedding table
 * so that the page does not have to download it. It comes out the same bytes as onnxruntime's MatMulNBits
 * quantizer makes for blocks of 32 without zero points, which `python -m switchboard head` checks its graphs with.
 */

const BLOCK = 32;
const CHUNK_BYTES = 32 * 1024 * 1024; // well under WebGPU's 128 MiB default storage binding limit
const WORKGROUP = 64;

/** The value of an fp16 number from its bits. */
function half(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

/** The bits of the fp16 number nearest to minus an eighth of the fp16 number `bits`, with ties going to even. */
function scaleBits(bits) {
  const sign = (bits ^ 0x8000) & 0x8000;
  const exponent = (bits >> 10) & 31;
  if (exponent >= 4) return sign | ((bits & 0x7fff) - (3 << 10));
  // Too small to stay a normal number, so the fraction loses its low bits.
  const whole = exponent ? 1024 + (bits & 1023) : bits & 1023;
  const drop = exponent ? 4 - exponent : 3;
  const kept = whole >> drop;
  const rest = whole & ((1 << drop) - 1);
  const middle = 1 << (drop - 1);
  return sign | (kept + (rest > middle || (rest === middle && kept & 1) ? 1 : 0));
}

// Each thread quantizes two 32-value blocks so it writes one whole u32 of two fp16 scales without races.
// `inv` holds exact f32 reciprocals of all 65,536 fp16 values (avoiding WGSL's 2.5 ULP division tolerance),
// and `params.y` is a runtime zero that keeps `val * per` rounded to f32 before `+ 8.0` (blocking FMA contraction).
const SHADER = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> inv: array<f32>;
@group(0) @binding(2) var<storage, read_write> weights: array<u32>;
@group(0) @binding(3) var<storage, read_write> scales: array<u32>;
@group(0) @binding(4) var<uniform> params: vec4<u32>;

fn scale_bits(bits: u32) -> u32 {
  let sign = (bits ^ 0x8000u) & 0x8000u;
  let exp = (bits >> 10u) & 31u;
  if (exp >= 4u) {
    return sign | ((bits & 0x7fffu) - (3u << 10u));
  }
  let whole = select(bits & 1023u, 1024u + (bits & 1023u), exp != 0u);
  let drop = select(3u, 4u - exp, exp != 0u);
  let kept = whole >> drop;
  let rest = whole & ((1u << drop) - 1u);
  let mid = 1u << (drop - 1u);
  let inc = select(0u, 1u, rest > mid || (rest == mid && (kept & 1u) != 0u));
  return sign | (kept + inc);
}

fn fp16_to_f32(bits: u32) -> f32 {
  let sign = (bits & 0x8000u) << 16u;
  let exp = (bits >> 10u) & 31u;
  let frac = bits & 1023u;
  if (exp == 0u) {
    if (frac == 0u) {
      return bitcast<f32>(sign);
    }
    let val = f32(frac) * 5.960464477539063e-8;
    return select(val, -val, sign != 0u);
  }
  if (exp == 31u) {
    return bitcast<f32>(sign | 0x7f800000u | (frac << 13u));
  }
  return bitcast<f32>(sign | ((exp + 112u) << 23u) | (frac << 13u));
}

fn quant(val: f32, per: f32, zero: u32) -> u32 {
  let p = bitcast<f32>(bitcast<u32>(val * per) | zero);
  let a = clamp(p + 8.0, 0.0, 15.0);
  let f = floor(a);
  return u32(f) + select(0u, 1u, (a - f) >= 0.5);
}

fn quant_block(b: u32, zero: u32) -> u32 {
  let base = b * 16u;
  var raw: array<u32, 16>;
  let first = src[base];
  raw[0] = first;
  var far = first & 0xffffu;
  var max_mag = far & 0x7fffu;
  let hi0 = first >> 16u;
  let m0 = hi0 & 0x7fffu;
  if (m0 >= max_mag && (m0 > max_mag || (m0 != 0u && hi0 > far))) {
    max_mag = m0;
    far = hi0;
  }
  for (var j = 1u; j < 16u; j++) {
    let w = src[base + j];
    raw[j] = w;
    let lo = w & 0xffffu;
    let ml = lo & 0x7fffu;
    if (ml >= max_mag && (ml > max_mag || (ml != 0u && lo > far))) {
      max_mag = ml;
      far = lo;
    }
    let hi = w >> 16u;
    let mh = hi & 0x7fffu;
    if (mh >= max_mag && (mh > max_mag || (mh != 0u && hi > far))) {
      max_mag = mh;
      far = hi;
    }
  }
  let sc = scale_bits(far);
  let per = inv[sc];
  let wbase = b * 4u;
  for (var k = 0u; k < 4u; k++) {
    let j = k * 4u;
    let w0 = raw[j];
    let w1 = raw[j + 1u];
    let w2 = raw[j + 2u];
    let w3 = raw[j + 3u];
    let q0 = quant(fp16_to_f32(w0 & 0xffffu), per, zero);
    let q1 = quant(fp16_to_f32(w0 >> 16u), per, zero);
    let q2 = quant(fp16_to_f32(w1 & 0xffffu), per, zero);
    let q3 = quant(fp16_to_f32(w1 >> 16u), per, zero);
    let q4 = quant(fp16_to_f32(w2 & 0xffffu), per, zero);
    let q5 = quant(fp16_to_f32(w2 >> 16u), per, zero);
    let q6 = quant(fp16_to_f32(w3 & 0xffffu), per, zero);
    let q7 = quant(fp16_to_f32(w3 >> 16u), per, zero);
    weights[wbase + k] =
      q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u) | (q4 << 16u) | (q5 << 20u) | (q6 << 24u) | (q7 << 28u);
  }
  return sc;
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair = gid.x;
  let b0 = pair * 2u;
  let total = params.x;
  if (b0 >= total) {
    return;
  }
  let s0 = quant_block(b0, params.y);
  var s1 = 0u;
  if (b0 + 1u < total) {
    s1 = quant_block(b0 + 1u, params.y);
  }
  scales[pair] = s0 | (s1 << 16u);
}
`;

function lookupTables() {
  const values = new Float32Array(65536);
  const inv = new Float32Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const v = half(bits);
    values[bits] = v;
    inv[bits] = v ? Math.fround(1 / v) : 0;
  }
  return { values, inv };
}

/** Quantizes `table` on WebGPU in double-buffered chunks, or returns null when WebGPU is unavailable or fails. */
async function scanGpu(table, width, pause) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return null;
  let device = null;
  const inFlight = [];
  try {
    const adapter = await gpu.requestAdapter();
    device = await adapter?.requestDevice();
    if (!device) return null;
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    const vocab = table.length / width;
    const blocks = width / BLOCK;
    const maxBytes = Math.min(CHUNK_BYTES, device.limits.maxStorageBufferBindingSize);
    const maxByBytes = Math.floor(maxBytes / (width * 2));
    const maxByGrid = Math.floor((device.limits.maxComputeWorkgroupsPerDimension * WORKGROUP * 2) / blocks);
    const chunkToks = Math.min(vocab, maxByBytes, maxByGrid);
    if (chunkToks < 1) return null;

    const weightBytesPerTok = width / 2;
    const scaleBytesPerTok = blocks * 2;
    const out = new Uint8Array(vocab * (weightBytesPerTok + scaleBytesPerTok));
    const scaleOffset = vocab * weightBytesPerTok;
    const maxBlocks = chunkToks * blocks;
    const maxPairs = Math.ceil(maxBlocks / 2);

    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: "main" },
    });
    const invBuf = device.createBuffer({
      size: 65536 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(invBuf, 0, lookupTables().inv);

    const makeSlot = () => {
      const srcBuf = device.createBuffer({
        size: chunkToks * width * 2,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const wBuf = device.createBuffer({
        size: maxBlocks * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const sBuf = device.createBuffer({
        size: maxPairs * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const pBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const rBuf = device.createBuffer({
        size: maxBlocks * 16 + maxPairs * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: srcBuf } },
          { binding: 1, resource: { buffer: invBuf } },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: { buffer: sBuf } },
          { binding: 4, resource: { buffer: pBuf } },
        ],
      });
      return { srcBuf, wBuf, sBuf, pBuf, rBuf, bg };
    };

    const ring = Array.from({ length: Math.min(2, Math.ceil(vocab / chunkToks)) }, makeSlot);
    const drainOne = async () => {
      const job = inFlight.shift();
      await job.mapped;
      const mapped = new Uint8Array(job.slot.rBuf.getMappedRange());
      out.set(mapped.subarray(0, job.wLen), job.tok * weightBytesPerTok);
      out.set(mapped.subarray(job.wLen, job.wLen + job.sLen), scaleOffset + job.tok * scaleBytesPerTok);
      job.slot.rBuf.unmap();
      ring.push(job.slot);
    };

    for (let tok = 0; tok < vocab; tok += chunkToks) {
      if (!ring.length) await drainOne();
      if (tok === 0) await pause(0);
      const slot = ring.shift();
      const count = Math.min(chunkToks, vocab - tok);
      const nBlocks = count * blocks;
      const nPairs = Math.ceil(nBlocks / 2);
      const wLen = nBlocks * 16;
      const sLen = nBlocks * 2;
      const slice = new Uint8Array(table.buffer, table.byteOffset + tok * width * 2, count * width * 2);
      device.queue.writeBuffer(slot.srcBuf, 0, slice);
      device.queue.writeBuffer(slot.pBuf, 0, new Uint32Array([nBlocks, 0, 0, 0]));
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, slot.bg);
      pass.dispatchWorkgroups(Math.ceil(nPairs / WORKGROUP));
      pass.end();
      enc.copyBufferToBuffer(slot.wBuf, 0, slot.rBuf, 0, wLen);
      enc.copyBufferToBuffer(slot.sBuf, 0, slot.rBuf, wLen, nPairs * 4);
      device.queue.submit([enc.finish()]);
      inFlight.push({ slot, tok, wLen, sLen, mapped: slot.rBuf.mapAsync(GPUMapMode.READ) });
      if (tok > 0) await pause(tok / vocab);
    }
    while (inFlight.length) await drainOne();
    const [valErr, oomErr] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
    if (valErr || oomErr) return null;
    return out;
  } catch {
    return null;
  } finally {
    for (const job of inFlight) job.mapped.catch(() => {});
    device?.destroy();
  }
}

/** Synchronous inner loop so V8 compiles the CPU fallback without async frame overhead. */
function quantizeChunk(table, out, scales, values, inv, startTok, endTok, width) {
  const blocks = width / BLOCK;
  let to = startTok * (width / 2);
  let si = startTok * blocks;
  const stop = endTok * width;
  for (let from = startTok * width; from < stop; from += BLOCK) {
    // The scale puts the value furthest from zero at -8, breaking magnitude ties toward negative as the reference does.
    let far = table[from];
    let maxMag = far & 0x7fff;
    const end = from + BLOCK;
    for (let i = from + 1; i < end; i++) {
      const b = table[i];
      const m = b & 0x7fff;
      if (m >= maxMag && (m > maxMag || (m && b > far))) {
        maxMag = m;
        far = b;
      }
    }
    const scale = scaleBits(far);
    scales[si++] = scale;
    const per = inv[scale];
    for (let i = from; i < end; i += 2) {
      const a = Math.fround(Math.fround(values[table[i]] * per) + 8);
      const b = Math.fround(Math.fround(values[table[i + 1]] * per) + 8);
      const qa = a < 0.5 ? 0 : a >= 14.5 ? 15 : (a + 0.5) | 0;
      const qb = b < 0.5 ? 0 : b >= 14.5 ? 15 : (b + 0.5) | 0;
      out[to++] = qa | (qb << 4);
    }
  }
}

/**
 * The weights and then the scales of the 4-bit LM head for `table`, the fp16 embedding table as its bits with
 * `width` values a token. `pause` is awaited now and then so the page can draw.
 */
export async function scan(table, width, pause = async () => {}) {
  const vocab = table.length / width;
  if (vocab === 0) return new Uint8Array(0);
  const gpuOut = await scanGpu(table, width, pause);
  if (gpuOut) return gpuOut;
  const { values, inv } = lookupTables();
  const blocks = width / BLOCK;
  const out = new Uint8Array(vocab * (width / 2 + blocks * 2));
  const scales = new Uint16Array(out.buffer, vocab * (width / 2), vocab * blocks);
  for (let token = 0; token < vocab; token += 8192) {
    await pause(token / vocab);
    quantizeChunk(table, out, scales, values, inv, token, Math.min(vocab, token + 8192), width);
  }
  return out;
}
