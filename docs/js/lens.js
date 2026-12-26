import { $, canvas, json, onScheme, tone } from "./dom.js";

const state = { trace: null, run: 0, at: [0, 0] };

/** The first layer from which the last layer's top guess stays on top all the way down. */
function settles(layers, position) {
  const final = layers.at(-1)[position][0][0];
  let from = layers.length - 1;
  while (from > 0 && layers[from - 1][position][0][0] === final) from--;
  return from;
}

function shown(text) {
  return text.replaceAll(" ", "·").replaceAll("\n", "\\n") || "·";
}

function pick(layer, position) {
  const run = state.trace.runs[state.run];
  const top = run.layers[layer][position];
  state.at = [layer, position];
  for (const cell of $("l-grid").querySelectorAll("[aria-current]")) cell.removeAttribute("aria-current");
  $("l-grid").querySelector(`[data-at="${layer}-${position}"]`).setAttribute("aria-current", "true");
  $("l-where").replaceChildren(
    `After layer ${layer + 1} of ${run.layers.length}, at `,
    Object.assign(document.createElement("b"), { textContent: shown(run.tokens[position]) }),
  );
  // The five rows are made once and rewritten, so each bar slides from its last length to the new one.
  if (!$("l-top").children.length) {
    $("l-top").append(
      ...top.map(() => {
        const li = document.createElement("li");
        li.append(
          Object.assign(document.createElement("span"), { className: "l-tok" }),
          document.createElement("span"),
          Object.assign(document.createElement("i"), { className: "l-bar" }),
        );
        return li;
      }),
    );
  }
  for (const [i, [text, p]] of top.entries()) {
    const [token, share, bar] = $("l-top").children[i].children;
    token.textContent = shown(text);
    share.textContent = `${(100 * p).toFixed(1)}%`;
    bar.style.transform = `scaleX(${p})`;
  }
  drawTracks();
}

function drawTracks() {
  if (!state.trace) return;
  const run = state.trace.runs[state.run];
  const tracks = run.tracks;
  if (!tracks?.length) return;
  const { ctx, width, height } = canvas($("l-chart"));
  const pad = { l: 28, r: 8, t: 10, b: 22 };
  const n = tracks[0].probs.length;
  const X = (l) => pad.l + (l / Math.max(1, n - 1)) * (width - pad.l - pad.r);
  const Y = (p) => pad.t + (1 - p) * (height - pad.t - pad.b);
  const [ink, soft, faint, sans] = [tone("ink"), tone("soft"), tone("faint"), tone("sans")];

  // Baseline and 50% / 100% grid rules.
  ctx.strokeStyle = faint;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const p of [0, 0.5, 1]) {
    ctx.moveTo(pad.l, Y(p));
    ctx.lineTo(width - pad.r, Y(p));
  }
  ctx.stroke();

  // Vertical marker at the currently selected layer.
  const curX = X(state.at[0]);
  ctx.strokeStyle = soft;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(curX, pad.t);
  ctx.lineTo(curX, height - pad.b);
  ctx.stroke();
  ctx.setLineDash([]);

  // Axes labels.
  ctx.font = `11px ${sans}`;
  ctx.fillStyle = soft;
  ctx.textAlign = "right";
  ctx.fillText("1.0", pad.l - 5, Y(1) + 4);
  ctx.fillText("0.5", pad.l - 5, Y(0.5) + 4);
  ctx.fillText("0", pad.l - 5, Y(0) + 4);
  ctx.textAlign = "center";
  ctx.fillText("1", X(0), height - 5);
  ctx.fillText(String(Math.ceil(n / 2)), X(Math.floor(n / 2)), height - 5);
  ctx.fillText(String(n), X(n - 1), height - 5);

  // Curves: solid ink for the final answer, dashed ink for the strongest rival, dotted soft for a second rival.
  const styles = [
    { color: ink, width: 2.2, dash: [] },
    { color: ink, width: 1.5, dash: [5, 3] },
    { color: soft, width: 1.3, dash: [2, 3] },
  ];
  tracks.forEach((track, idx) => {
    const st = styles[idx] ?? styles[2];
    ctx.strokeStyle = st.color;
    ctx.lineWidth = st.width;
    ctx.setLineDash(st.dash);
    ctx.beginPath();
    track.probs.forEach((p, l) => {
      if (l === 0) ctx.moveTo(X(l), Y(p));
      else ctx.lineTo(X(l), Y(p));
    });
    ctx.stroke();
    ctx.setLineDash([]);
    // Dot at the selected layer.
    ctx.fillStyle = st.color;
    ctx.beginPath();
    ctx.arc(curX, Y(track.probs[state.at[0]]), idx === 0 ? 3 : 2.2, 0, Math.PI * 2);
    ctx.fill();
  });
}

function pickRun(index) {
  state.run = index;
  const run = state.trace.runs[index];
  for (const [i, chip] of [...$("l-runs").children].entries()) chip.setAttribute("aria-pressed", i === index);
  const grid = $("l-grid");
  grid.style.setProperty("--cols", run.tokens.length);
  const cells = [document.createElement("span")];
  for (const text of run.tokens) {
    cells.push(Object.assign(document.createElement("span"), { className: "l-head", textContent: shown(text) }));
  }
  run.layers.forEach((layer, l) => {
    const label = l % 4 === 3 || l === 0 || l === run.layers.length - 1 ? String(l + 1) : "";
    cells.push(Object.assign(document.createElement("span"), { className: "l-layer", textContent: label }));
    layer.forEach(([[text, p]], position) => {
      const cell = Object.assign(document.createElement("span"), { className: "l-cell", textContent: shown(text) });
      cell.dataset.at = `${l}-${position}`;
      // The shade jumps at one half so the text on it can switch colour and stay readable.
      const shade = p < 0.5 ? 8 + 50 * p : 75 + 25 * p;
      cell.style.background = `color-mix(in srgb, var(--ink) ${shade.toFixed(0)}%, transparent)`;
      if (p >= 0.5) cell.classList.add("on");
      for (const kind of ["pointerenter", "click"]) cell.addEventListener(kind, () => pick(l, position));
      cells.push(cell);
    });
  });
  grid.replaceChildren(...cells);
  // A new prompt's grid comes in from the first layer down, as the first one did. Before the figure has been
  // seen that first wipe is still waiting, and playing it here would spend it off screen.
  for (const wipe of grid.closest(".unruled") ? [] : grid.getAnimations()) {
    wipe.cancel();
    wipe.play();
  }
  // On a narrow screen the grid scrolls, and the answer is in the last column.
  grid.parentElement.scrollLeft = grid.scrollWidth;
  const last = run.tokens.length - 1;
  const from = settles(run.layers, last);
  const answer = run.layers.at(-1)[last][0][0].trim();
  $("l-settle").textContent =
    from === run.layers.length - 1
      ? `The answer "${answer}" only reaches the top in the last layer.`
      : `The answer "${answer}" reaches the top at layer ${from + 1} and stays there through layer ${run.layers.length}.`;
  if (run.tracks?.length) {
    const kinds = ["solid", "dashed", "dotted"];
    $("l-legend").replaceChildren(
      ...run.tracks.map((track, idx) => {
        const li = document.createElement("li");
        li.append(
          Object.assign(document.createElement("i"), { className: `traj-line ${kinds[idx] ?? "dotted"}` }),
          Object.assign(document.createElement("span"), { textContent: shown(track.token) }),
        );
        return li;
      }),
    );
  }
  pick(run.layers.length - 1, last);
}

export async function initLens() {
  state.trace = await json("data/lens.json");
  $("l-runs").replaceChildren(
    ...state.trace.runs.map((run, i) => {
      const chip = Object.assign(document.createElement("button"), {
        className: "chip",
        textContent: run.text.length > 34 ? `${run.text.slice(0, 32)}...` : run.text,
        title: run.text,
      });
      chip.addEventListener("click", () => pickRun(i));
      return chip;
    }),
  );
  pickRun(0);
  new ResizeObserver(() => drawTracks()).observe($("l-chart"));
  onScheme(() => drawTracks());
  document.fonts.ready.then(() => drawTracks());
  $("l-grid").addEventListener("keydown", (event) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
    if (!step) return;
    event.preventDefault();
    const run = state.trace.runs[state.run];
    const layer = Math.max(0, Math.min(run.layers.length - 1, state.at[0] + step[0]));
    const position = Math.max(0, Math.min(run.tokens.length - 1, state.at[1] + step[1]));
    pick(layer, position);
    $("l-grid").querySelector("[aria-current]").scrollIntoView({ block: "nearest", inline: "nearest" });
  });
}
