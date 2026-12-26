import { $, canvas, json, onScheme, tone } from "./dom.js";

const state = { saved: null, live: null, source: "saved", active: 0, hover: -1, geom: null };

// 4096x4096 fp32 weight matrix (67.1 MB), row-major [K, N] so adjacent threads coalesce reads of W
// while reusing each loaded weight across up to 16 token rows held in four vec4 registers.
const [N, K, TILE] = [4096, 4096, 16];
const LIVE_COUNTS = [1, 2, 4, 8, 16, 32, 64];
const WGSL = `
struct Params { m: u32, n: u32, k: u32, m4: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  if (col >= p.n) { return; }
  if (p.m == 1u) {
    var a0: f32 = 0.0;
    for (var k: u32 = 0u; k < p.k; k = k + 1u) {
      a0 = fma(x[k].x, w[k * p.n + col], a0);
    }
    y[col] = a0;
    return;
  }
  if (p.m == 2u) {
    var v0 = vec2<f32>(0.0);
    for (var k: u32 = 0u; k < p.k; k = k + 1u) {
      let wv = w[k * p.n + col];
      v0 = fma(x[k].xy, vec2<f32>(wv), v0);
    }
    y[col] = v0.x;
    y[p.n + col] = v0.y;
    return;
  }
  if (p.m == 4u) {
    var v0 = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < p.k; k = k + 1u) {
      let wv = w[k * p.n + col];
      v0 = fma(x[k], vec4<f32>(wv), v0);
    }
    y[col] = v0.x;
    y[p.n + col] = v0.y;
    y[2u * p.n + col] = v0.z;
    y[3u * p.n + col] = v0.w;
    return;
  }
  if (p.m == 8u) {
    var v0 = vec4<f32>(0.0);
    var v1 = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < p.k; k = k + 1u) {
      let wv = vec4<f32>(w[k * p.n + col]);
      let xb = k * 2u;
      v0 = fma(x[xb], wv, v0);
      v1 = fma(x[xb + 1u], wv, v1);
    }
    y[col] = v0.x; y[p.n + col] = v0.y; y[2u * p.n + col] = v0.z; y[3u * p.n + col] = v0.w;
    y[4u * p.n + col] = v1.x; y[5u * p.n + col] = v1.y; y[6u * p.n + col] = v1.z; y[7u * p.n + col] = v1.w;
    return;
  }
  let tile4 = gid.y * 4u;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  var v2 = vec4<f32>(0.0);
  var v3 = vec4<f32>(0.0);
  for (var k: u32 = 0u; k < p.k; k = k + 1u) {
    let wv = vec4<f32>(w[k * p.n + col]);
    let xb = k * p.m4 + tile4;
    v0 = fma(x[xb], wv, v0);
    v1 = fma(x[xb + 1u], wv, v1);
    v2 = fma(x[xb + 2u], wv, v2);
    v3 = fma(x[xb + 3u], wv, v3);
  }
  let r0 = gid.y * 16u;
  y[(r0 + 0u) * p.n + col] = v0.x; y[(r0 + 1u) * p.n + col] = v0.y;
  y[(r0 + 2u) * p.n + col] = v0.z; y[(r0 + 3u) * p.n + col] = v0.w;
  y[(r0 + 4u) * p.n + col] = v1.x; y[(r0 + 5u) * p.n + col] = v1.y;
  y[(r0 + 6u) * p.n + col] = v1.z; y[(r0 + 7u) * p.n + col] = v1.w;
  y[(r0 + 8u) * p.n + col] = v2.x; y[(r0 + 9u) * p.n + col] = v2.y;
  y[(r0 + 10u) * p.n + col] = v2.z; y[(r0 + 11u) * p.n + col] = v2.w;
  y[(r0 + 12u) * p.n + col] = v3.x; y[(r0 + 13u) * p.n + col] = v3.y;
  y[(r0 + 14u) * p.n + col] = v3.z; y[(r0 + 15u) * p.n + col] = v3.w;
}
`;

export function gpuLabel(adapter) {
  const info = adapter?.info;
  if (!info) return "this GPU";
  const desc = (info.description || "").trim();
  if (desc) return desc;
  const parts = [info.vendor, info.architecture].map((s) => (s || "").trim()).filter(Boolean);
  return parts.length ? parts.join(" ") : "this GPU";
}

function ridgeOf(points) {
  if (!points?.length) return 1;
  const base = points[0].ms;
  return points.find((pt, i) => i > 0 && pt.ms >= 1.5 * base)?.tokens ?? points.at(-1).tokens;
}

function currentData() {
  return state.source === "live" && state.live ? state.live : state.saved;
}

function updateReadout(index) {
  const data = currentData();
  if (!data?.points.length) return;
  const i = Math.max(0, Math.min(data.points.length - 1, index));
  state.active = i;
  const pt = data.points[i];
  const base = data.points[0];
  $("w-ms").textContent = `${pt.ms.toFixed(2)} ms`;
  $("w-toks").textContent = pt.tok_s >= 1000 ? `${(pt.tok_s / 1000).toFixed(2)}k` : pt.tok_s.toFixed(0);
  $("w-bw").textContent = `${pt.gb_s.toFixed(0)} GB/s`;
  $("w-gain").textContent = `${(pt.tok_s / base.tok_s).toFixed(1)}×`;
}

function paint() {
  const data = currentData();
  if (!data?.points.length) return;
  const pts = data.points;
  const { ctx, width, height } = canvas($("w-plot"));
  const pad = { l: 64, r: 68, t: 22, b: 46 };
  const pw = width - pad.l - pad.r;
  const ph = height - pad.t - pad.b;

  const [ink, soft, faint, sans] = [tone("ink"), tone("soft"), tone("faint"), tone("sans")];
  const xs = pts.map((_, i) => pad.l + (i / Math.max(1, pts.length - 1)) * pw);
  const maxMs = Math.max(...pts.map((p) => p.ms)) * 1.12;
  const maxTok = Math.max(...pts.map((p) => p.tok_s)) * 1.12;
  const Yms = (v) => pad.t + (1 - v / maxMs) * ph;
  const Ytok = (v) => pad.t + (1 - v / maxTok) * ph;
  state.geom = { xs, pts, pad, width, height };

  // Horizontal grid rules.
  ctx.strokeStyle = faint;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (g / 4) * ph;
    ctx.moveTo(pad.l, y);
    ctx.lineTo(width - pad.r, y);
  }
  ctx.stroke();

  // Memory-bound plateau marker (vertical dashed line at ridge point).
  const ridgeTok = ridgeOf(pts);
  const ridgeIdx = pts.findIndex((p) => p.tokens === ridgeTok);
  if (ridgeIdx > 0) {
    const rx = xs[ridgeIdx];
    ctx.fillStyle = faint;
    ctx.globalAlpha = 0.25;
    ctx.fillRect(pad.l, pad.t, rx - pad.l, ph);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = soft;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(rx, pad.t);
    ctx.lineTo(rx, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = `12px ${sans}`;
    ctx.fillStyle = soft;
    ctx.textAlign = "left";
    ctx.fillText("memory-bound plateau", pad.l + 8, pad.t + 16);
  }

  // Right-axis series (dashed): throughput (tokens / s).
  ctx.strokeStyle = soft;
  ctx.lineWidth = 1.8;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  pts.forEach((p, i) => {
    if (i === 0) ctx.moveTo(xs[i], Ytok(p.tok_s));
    else ctx.lineTo(xs[i], Ytok(p.tok_s));
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Left-axis series (solid ink): latency (ms / pass).
  ctx.strokeStyle = ink;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  pts.forEach((p, i) => {
    if (i === 0) ctx.moveTo(xs[i], Yms(p.ms));
    else ctx.lineTo(xs[i], Yms(p.ms));
  });
  ctx.stroke();

  // Points + active/hover highlight.
  const focus = state.hover >= 0 ? state.hover : state.active;
  if (focus >= 0 && focus < pts.length) {
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xs[focus], pad.t);
    ctx.lineTo(xs[focus], pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  pts.forEach((p, i) => {
    const r = i === focus ? 4.5 : 3;
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.arc(xs[i], Yms(p.ms), r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = soft;
    ctx.fillRect(xs[i] - 3, Ytok(p.tok_s) - 3, 6, 6);
  });

  // Axis labels.
  ctx.font = `12px ${sans}`;
  ctx.fillStyle = ink;
  ctx.textAlign = "right";
  for (let g = 0; g <= 2; g++) {
    const val = (maxMs * (2 - g)) / 2;
    ctx.fillText(`${val.toFixed(val < 10 ? 1 : 0)} ms`, pad.l - 8, pad.t + (g / 2) * ph + 4);
  }
  ctx.fillStyle = soft;
  ctx.textAlign = "left";
  for (let g = 0; g <= 2; g++) {
    const val = (maxTok * (2 - g)) / 2;
    const lbl = val >= 1000 ? `${(val / 1000).toFixed(1)}k/s` : `${val.toFixed(0)}/s`;
    ctx.fillText(lbl, width - pad.r + 8, pad.t + (g / 2) * ph + 4);
  }
  ctx.textAlign = "center";
  ctx.fillStyle = soft;
  pts.forEach((p, i) => {
    ctx.fillText(String(p.tokens), xs[i], height - 24);
  });
  ctx.fillText("tokens scored together in one forward pass", pad.l + pw / 2, height - 8);
}

async function measureThisGpu() {
  const status = $("w-status");
  const btn = $("w-run");
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) {
    status.textContent = "This browser has no WebGPU, so showing the saved Qwen3-0.6B GPU sweep.";
    return;
  }
  btn.disabled = true;
  const name = gpuLabel(adapter);
  status.textContent = `Running a live ${N}×${K} WGSL matmul sweep on ${name}...`;
  try {
    const device = await adapter.requestDevice();
    const module = device.createShaderModule({ code: WGSL });
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "main" },
    });
    const maxM = LIVE_COUNTS.at(-1);
    const weightBytes = N * K * 4;
    const xBuf = device.createBuffer({
      size: maxM * K * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const wBuf = device.createBuffer({
      size: weightBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const yBuf = device.createBuffer({
      size: maxM * N * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const uBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // Seed a small slice so buffers are non-zero without stalling JS.
    const seed = new Float32Array(4096);
    for (let i = 0; i < seed.length; i++) seed[i] = ((i % 19) - 9) * 0.01;
    device.queue.writeBuffer(xBuf, 0, seed);
    device.queue.writeBuffer(wBuf, 0, seed);

    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: yBuf } },
      ],
    });

    const dispatch = async (m, repeats) => {
      const m4 = Math.max(1, m / 4);
      device.queue.writeBuffer(uBuf, 0, new Uint32Array([m, N, K, m4]));
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      const wgX = Math.ceil(N / 64);
      const wgY = Math.ceil(m / TILE);
      for (let r = 0; r < repeats; r++) pass.dispatchWorkgroups(wgX, wgY, 1);
      pass.end();
      const t0 = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / repeats;
    };

    // Warm up pipeline and clocks before timing.
    await dispatch(1, 6);
    const points = [];
    for (const m of LIVE_COUNTS) {
      const repeats = m <= 16 ? 12 : 6;
      const ms = await dispatch(m, repeats);
      const sec = ms / 1000;
      const flops = 2 * m * N * K;
      points.push({
        tokens: m,
        ms: Number(ms.toFixed(2)),
        tok_s: Number((m / sec).toFixed(1)),
        gb_s: Number((weightBytes / 1e9 / sec).toFixed(1)),
        tflops: Number((flops / 1e12 / sec).toFixed(2)),
      });
    }
    xBuf.destroy();
    wBuf.destroy();
    yBuf.destroy();
    uBuf.destroy();
    device.destroy();

    state.live = {
      model: `${N}×${K} fp32 matmul`,
      device: name,
      weight_mb: Number((weightBytes / 1e6).toFixed(1)),
      points,
    };
    state.source = "live";
    $("w-src-live").hidden = false;
    $("w-src-saved").setAttribute("aria-pressed", "false");
    $("w-src-live").setAttribute("aria-pressed", "true");
    const peakGain = (points.at(-1).tok_s / points[0].tok_s).toFixed(1);
    const sixteen = points.find((p) => p.tokens === 16) ?? points.at(-1);
    status.textContent =
      `Measured ${name} live (${(weightBytes / 1e6).toFixed(0)} MB layer, 0 MB download): ` +
      `1 token took ${points[0].ms.toFixed(2)} ms (${points[0].gb_s.toFixed(0)} GB/s), ` +
      `${sixteen.tokens} tokens took ${sixteen.ms.toFixed(2)} ms (${(sixteen.tok_s / points[0].tok_s).toFixed(1)}× throughput), ` +
      `and ${points.at(-1).tokens} tokens reached ${peakGain}×.`;
    updateReadout(points.findIndex((p) => p.tokens === 16));
    paint();
  } catch (error) {
    status.textContent = `Couldn't measure this GPU (${error.message}).`;
  } finally {
    btn.disabled = false;
  }
}

function setSource(src) {
  state.source = src;
  $("w-src-saved").setAttribute("aria-pressed", src === "saved");
  $("w-src-live").setAttribute("aria-pressed", src === "live");
  const pts = currentData().points;
  const target = src === "saved" ? 32 : 8;
  const pick = pts.findIndex((p) => p.tokens === target);
  updateReadout(pick >= 0 ? pick : 0);
  paint();
}

function nearestIndex(event) {
  if (!state.geom) return -1;
  const rect = $("w-plot").getBoundingClientRect();
  const x = event.clientX - rect.left;
  const { xs } = state.geom;
  let nearest = 0;
  let best = Number.POSITIVE_INFINITY;
  for (let i = 0; i < xs.length; i++) {
    const d = Math.abs(xs[i] - x);
    if (d < best) {
      best = d;
      nearest = i;
    }
  }
  return best > 48 ? -1 : nearest;
}

function onMove(event) {
  const nearest = nearestIndex(event);
  const tip = $("tip");
  if (nearest < 0) {
    if (state.hover !== -1) {
      state.hover = -1;
      paint();
    }
    tip.style.opacity = 0;
    return;
  }
  state.hover = nearest;
  updateReadout(nearest);
  paint();
  const p = state.geom.pts[nearest];
  tip.textContent = `${p.tokens} ${p.tokens === 1 ? "token" : "tokens"}/pass: ${p.ms.toFixed(2)} ms · ${p.tok_s.toFixed(0)} tok/s · ${p.gb_s.toFixed(0)} GB/s`;
  Object.assign(tip.style, { left: `${event.clientX + 14}px`, top: `${event.clientY + 14}px`, opacity: 1 });
}

export async function initWall() {
  state.saved = await json("data/wall.json");
  const pts = state.saved.points;
  const p1 = pts[0];
  const p32 = pts.find((p) => p.tokens === 32) ?? pts.at(-1);
  $("w-saved-note").textContent =
    `On ${state.saved.device} (${state.saved.weight_mb.toFixed(0)} MB of ${state.saved.dtype} weights read per pass), ` +
    `scoring 1 token took ${p1.ms.toFixed(2)} ms and scoring ${p32.tokens} tokens together took ${p32.ms.toFixed(2)} ms ` +
    `(${(p32.tok_s / p1.tok_s).toFixed(1)}× the throughput).`;
  $("w-run").addEventListener("click", measureThisGpu);
  $("w-src-saved").addEventListener("click", () => setSource("saved"));
  $("w-src-live").addEventListener("click", () => setSource("live"));
  const plot = $("w-plot");
  plot.addEventListener("pointermove", onMove);
  plot.addEventListener("pointerdown", onMove);
  plot.addEventListener("pointerleave", () => {
    state.hover = -1;
    $("tip").style.opacity = 0;
    paint();
  });
  plot.addEventListener("keydown", (event) => {
    const ptsNow = currentData()?.points;
    if (!ptsNow?.length) return;
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      state.hover = -1;
      updateReadout(state.active - 1);
      paint();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      state.hover = -1;
      updateReadout(state.active + 1);
      paint();
    }
  });
  new ResizeObserver(() => paint()).observe(plot);
  onScheme(() => paint());
  document.fonts.ready.then(() => paint());
  setSource("saved");
}
