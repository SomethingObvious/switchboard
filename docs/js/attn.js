import { $, canvas, json, onScheme, tone } from "./dom.js";
import { partial } from "./tokens.js";

const state = { trace: null, view: 0, run: 2, hover: null, geom: null };

function shortToken(raw) {
  if (raw === "<|im_start|>") return "BOS";
  if (raw === "<|im_end|>") return "EOS";
  if (raw === "<think>" || raw === "</think>") return raw.slice(1, -1);
  const clean = raw.replaceAll("\n", "↵").replaceAll(" ", "·");
  return clean.length > 7 ? `${clean.slice(0, 6)}…` : clean || "·";
}

function evictedCols(n, { sinks, window }) {
  const dropped = new Set();
  if (!window || n <= sinks + window) return dropped;
  const keepFrom = n - window;
  for (let c = 0; c < n; c++) {
    if (c >= sinks && c < keepFrom) dropped.add(c);
  }
  return dropped;
}

function paint() {
  if (!state.trace) return;
  const view = state.trace.views[state.view];
  const run = state.trace.runs[state.run];
  const tokens = state.trace.tokens;
  const n = tokens.length;
  const dropped = evictedCols(n, run);

  const node = $("a-plot");
  const { ctx, width, height } = canvas(node);
  const pad = { l: 54, r: 10, t: 50, b: 12 };
  const availW = width - pad.l - pad.r;
  const availH = height - pad.t - pad.b;
  const cell = Math.max(4, Math.min(availW / n, availH / n));
  const gridW = cell * n;
  const gridH = cell * n;
  const ox = pad.l + Math.floor((availW - gridW) / 2);
  const oy = pad.t + Math.floor((availH - gridH) / 2);
  state.geom = { ox, oy, cell, n };

  const [ink, soft, faint, lost, sans] = [tone("ink"), tone("soft"), tone("faint"), tone("lost"), tone("sans")];

  // Column labels along the top (keys) — show every label when room allows, else every 2nd plus col 0.
  const step = cell >= 16 ? 1 : 2;
  ctx.font = `11px ${sans}`;
  for (let c = 0; c < n; c++) {
    if (c !== 0 && c !== n - 1 && c % step !== 0) continue;
    const x = ox + (c + 0.5) * cell;
    ctx.save();
    ctx.translate(x, oy - 8);
    ctx.rotate(-Math.PI / 3);
    ctx.fillStyle = dropped.has(c) ? lost : c === 0 ? ink : soft;
    ctx.font = c === 0 ? `700 11px ${sans}` : `11px ${sans}`;
    ctx.textAlign = "left";
    ctx.fillText(shortToken(tokens[c]), 0, 0);
    ctx.restore();
  }

  // Row labels along the left (queries).
  ctx.textAlign = "right";
  for (let r = 0; r < n; r++) {
    if (r !== 0 && r !== n - 1 && r % step !== 0) continue;
    ctx.fillStyle = r === 0 ? ink : soft;
    ctx.font = r === 0 ? `700 11px ${sans}` : `11px ${sans}`;
    ctx.fillText(shortToken(tokens[r]), ox - 8, oy + (r + 0.72) * cell);
  }

  // Lower-triangular causal attention cells.
  const weights = view.weights;
  for (let r = 0; r < n; r++) {
    const row = weights[r];
    for (let c = 0; c <= r; c++) {
      const w = row[c];
      const x = ox + c * cell;
      const y = oy + r * cell;
      const ev = dropped.has(c);
      // Power curve lifts small non-sink attention weights so local/retrieval structure stays legible beside the sink.
      const alpha = Math.min(1, w ** 0.48);
      ctx.fillStyle = ev ? lost : ink;
      ctx.globalAlpha = ev ? 0.1 + 0.8 * alpha : 0.06 + 0.94 * alpha;
      ctx.fillRect(x, y, cell - 1, cell - 1);
    }
  }
  ctx.globalAlpha = 1;

  // 504: outline column 0 (the sink) when kept, or 506: outline evicted columns in red.
  ctx.lineWidth = 1.5;
  if (!dropped.has(0)) {
    ctx.strokeStyle = ink;
    ctx.strokeRect(ox - 0.5, oy - 0.5, cell, gridH + 1);
  }
  if (dropped.size) {
    // Draw a dashed red bracket over the evicted column span(s).
    ctx.strokeStyle = lost;
    ctx.setLineDash([4, 3]);
    const sorted = [...dropped].sort((a, b) => a - b);
    const first = sorted[0];
    const last = sorted.at(-1);
    ctx.strokeRect(ox + first * cell - 0.5, oy - 0.5, (last - first + 1) * cell, gridH + 1);
    ctx.setLineDash([]);
  }

  // Faint lower-triangle border.
  ctx.strokeStyle = faint;
  ctx.lineWidth = 1;
  ctx.strokeRect(ox - 0.5, oy - 0.5, gridW, gridH);

  // Hover ring.
  if (state.hover) {
    const [hr, hc] = state.hover;
    if (hc <= hr && hr < n) {
      ctx.strokeStyle = dropped.has(hc) ? lost : ink;
      ctx.lineWidth = 2;
      ctx.strokeRect(ox + hc * cell - 0.5, oy + hr * cell - 0.5, cell, cell);
    }
  }

  // Readout numbers.
  const keptCount = n - dropped.size;
  const lastRow = weights[n - 1];
  const evictedWeight = lastRow.reduce((sum, w, c) => (dropped.has(c) ? sum + w : sum), 0);
  $("a-sink").textContent = `${(100 * view.sink_share).toFixed(1)}%`;
  $("a-kept").textContent = `${keptCount} of ${n}`;
  $("a-lost").textContent = `${(100 * evictedWeight).toFixed(1)}%`;
  paintLayerProfile();
}

function paintLayerProfile() {
  const shares = state.trace?.layer_sinks;
  const el = $("a-layers");
  if (!shares?.length || !el) return;
  const { ctx, width, height } = canvas(el);
  const pad = { l: 34, r: 8, t: 10, b: 18 };
  const pw = width - pad.l - pad.r;
  const ph = height - pad.t - pad.b;
  const [ink, soft, faint, sans] = [tone("ink"), tone("soft"), tone("faint"), tone("sans")];
  const activeLayer = state.trace.views[state.view].layer;
  const bw = pw / shares.length;

  ctx.strokeStyle = faint;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t + ph);
  ctx.lineTo(width - pad.r, pad.t + ph);
  ctx.stroke();

  shares.forEach((s, l) => {
    const h = Math.max(2, s * ph);
    ctx.fillStyle = activeLayer < 0 || activeLayer === l ? ink : faint;
    ctx.fillRect(pad.l + l * bw, pad.t + ph - h, Math.max(2, bw - 2), h);
  });

  ctx.font = `11px ${sans}`;
  ctx.fillStyle = soft;
  ctx.textAlign = "right";
  ctx.fillText("100%", pad.l - 5, pad.t + 8);
  ctx.fillText("0%", pad.l - 5, pad.t + ph + 3);
  ctx.textAlign = "left";
  ctx.fillText("layer 1", pad.l, height - 3);
  ctx.textAlign = "right";
  ctx.fillText(`layer ${shares.length}`, width - pad.r, height - 3);
}

function written(run) {
  return run.tokens.flatMap((text, i) => {
    // Degenerate no-sink runs can repeat raw newlines, which would inflate #a-room into thousands of blank pixels.
    const shown = partial(text)[0].replaceAll("\n", "↵");
    if (i === run.same) {
      // Keep any leading space outside the red outline so the box frames the differing token instead of the letter before it.
      const trimmed = shown.trimStart();
      const lead = shown.slice(0, shown.length - trimmed.length);
      const miss = Object.assign(document.createElement("span"), {
        textContent: trimmed || shown,
        className: "miss",
      });
      return lead && trimmed ? [document.createTextNode(lead), miss] : [miss];
    }
    const isOnlyNl = /^↵+$/.test(shown);
    return [
      Object.assign(document.createElement("span"), {
        textContent: shown,
        className: i < run.same ? (isOnlyNl ? "nl" : "") : isOnlyNl ? "after nl" : "after",
      }),
    ];
  });
}

function pickRun(index) {
  state.run = index;
  const run = state.trace.runs[index];
  const rows = [...$("a-runs").rows];
  for (const [i, tr] of rows.entries()) {
    tr.classList.toggle("active", i === index);
    tr.querySelector("button")?.setAttribute("aria-pressed", i === index);
  }
  const collapsed = run.window > 0 && run.sinks === 0;
  $("a-specimen").classList.toggle("collapsed", collapsed);
  $("a-spec-title").textContent = `Model output · ${run.policy}`;
  $("a-spec-badge").textContent =
    run.window === 0
      ? `Reference · ${run.tokens.length} tokens`
      : collapsed
        ? `Collapsed · KL ${run.kl.toFixed(2)}`
        : `Coherent · KL ${run.kl.toFixed(2)}`;
  $("a-text").replaceChildren(...written(run));
  const refLen = state.trace.runs[0].tokens.length;
  const tokWord = run.same === 1 ? "token" : "tokens";
  $("a-say").textContent =
    run.window === 0
      ? "Every prompt and generated token stays in the KV cache. Every other policy is compared against this text."
      : collapsed
        ? run.tokens.length < refLen
          ? `Drops token 0 once the cache passes ${run.window} entries. Splits after ${run.same} ${tokWord} and stops early at ${run.tokens.length} tokens.`
          : `Drops token 0 once the cache passes ${run.window} entries. Splits after ${run.same} ${tokWord} and degenerates into repetition.`
        : `Keeps token 0 plus the last ${run.window} entries. Splits after ${run.same} ${tokWord}, yet stays fluent.`;
  paint();
}

function onMove(event) {
  if (!state.geom || !state.trace) return;
  const rect = $("a-plot").getBoundingClientRect();
  const { ox, oy, cell, n } = state.geom;
  const col = Math.floor((event.clientX - rect.left - ox) / cell);
  const row = Math.floor((event.clientY - rect.top - oy) / cell);
  const tip = $("tip");
  if (row < 0 || row >= n || col < 0 || col > row) {
    if (state.hover) {
      state.hover = null;
      paint();
    }
    tip.style.opacity = 0;
    return;
  }
  state.hover = [row, col];
  paint();
  const view = state.trace.views[state.view];
  const run = state.trace.runs[state.run];
  const dropped = evictedCols(n, run);
  const w = view.weights[row][col];
  const qTok = shortToken(state.trace.tokens[row]);
  const kTok = shortToken(state.trace.tokens[col]);
  const note = dropped.has(col) ? " (evicted)" : col === 0 ? " (sink)" : "";
  tip.textContent = `${qTok} → ${kTok}${note}: ${(100 * w).toFixed(1)}%`;
  Object.assign(tip.style, { left: `${event.clientX + 14}px`, top: `${event.clientY + 14}px`, opacity: 1 });
}

export async function initAttn() {
  state.trace = await json("data/attn.json");
  const { views, runs, layers, heads, kv_heads: kvHeads, mean_sink_share: meanSink } = state.trace;
  $("a-gqa").textContent =
    `Qwen3-0.6B has ${heads} query heads sharing ${kvHeads} KV heads across ${layers} layers. ` +
    `Across all ${layers * heads} heads, ${(100 * meanSink).toFixed(1)}% of all attention weight lands on token 0 alone.`;
  for (const [i, v] of views.entries()) {
    $("a-head").add(new Option(v.label, i));
  }
  const body = $("a-runs");
  for (const [i, run] of runs.entries()) {
    const tr = body.insertRow();
    // Group each window size's sink vs no-sink pair with a stronger divider after the pair.
    if (run.window === 0 || (run.sinks === 0 && i < runs.length - 1)) tr.className = "a-pair-end";
    const button = Object.assign(document.createElement("button"), { textContent: run.policy, className: "chip" });
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      pickRun(i);
    });
    tr.addEventListener("click", () => pickRun(i));
    tr.insertCell().append(button);
    tr.insertCell().textContent = run.window ? `${run.sinks + run.window}` : "all";
    tr.insertCell().textContent = `${(100 * run.agree).toFixed(1)}%`;
    tr.insertCell().textContent = run.kl.toFixed(3);
    tr.insertCell().textContent = run.same;
  }
  $("a-room").replaceChildren(
    ...runs.map((run) => {
      const copy = Object.assign(document.createElement("div"), { className: "out a-out" });
      copy.append(...written(run));
      return copy;
    }),
  );
  $("a-head").addEventListener("input", () => {
    state.view = Number($("a-head").value);
    paint();
  });
  const plot = $("a-plot");
  plot.addEventListener("pointermove", onMove);
  plot.addEventListener("pointerleave", () => {
    state.hover = null;
    $("tip").style.opacity = 0;
    paint();
  });
  new ResizeObserver(() => paint()).observe(plot);
  onScheme(() => paint());
  document.fonts.ready.then(() => paint());
  // Open on "1 sink + last 12" so all four callouts (sink, evicted span, attention weights, split token) show on coherent prose.
  pickRun(Math.min(3, runs.length - 1));
}
