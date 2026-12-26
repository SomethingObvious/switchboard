"""Attention sinks and KV-cache eviction in Qwen3-0.6B: real attention maps and what happens when token 0 is dropped."""

from typing import TYPE_CHECKING, NamedTuple, TypedDict

from . import pieces
from .draft import PROMPT
from .svg import FAINT, INK, LOST, MONO, SERIF, SOFT, Timeline, W, callout, document, line, rect, text

if TYPE_CHECKING:
    import torch

MODEL = "Qwen/Qwen3-0.6B"
NEW = 64  # tokens each KV-cache policy writes
SHOW = 24  # prefix tokens kept in the attention matrix shown on the page


class Policy(NamedTuple):
    name: str
    sinks: int  # leading KV entries always kept (0 drops token 0 once the window fills)
    window: int  # most recent KV entries kept, 0 for the full cache


POLICIES = (
    Policy("full KV cache", 0, 0),
    Policy("1 sink + last 20", 1, 20),
    Policy("last 20, no sink", 0, 20),
    Policy("1 sink + last 12", 1, 12),
    Policy("last 12, no sink", 0, 12),
    Policy("1 sink + last 8", 1, 8),
    Policy("last 8, no sink", 0, 8),
)


class HeadView(TypedDict):
    label: str
    layer: int  # -1 for the mean over every head in the model
    head: int
    kv_head: int
    sink_share: float  # mean weight on token 0 across rows 4..SHOW-1
    # Lower-triangular attention weights: row r has r + 1 entries rounded to 3 decimals.
    weights: list[list[float]]


class Run(TypedDict):
    policy: str
    sinks: int
    window: int
    tokens: list[str]
    same: int  # tokens before the first one that differs from the full cache
    agree: float  # share of the full cache's next-token picks this policy also makes on the full cache's text
    kl: float  # mean KL divergence from the full cache's next-token distribution, in nats


class Trace(TypedDict):
    model: str
    prompt: str
    layers: int
    heads: int
    kv_heads: int
    prompt_len: int
    mean_sink_share: float
    layer_sinks: list[float]  # mean weight on token 0 for each of the 28 layers
    tokens: list[str]
    views: list[HeadView]
    runs: list[Run]


def keep_indices(length: int, sinks: int, window: int) -> list[int]:
    """Which cached positions a policy retains once `length` tokens have been processed."""
    if not window or length <= sinks + window:
        return list(range(length))
    return [*range(sinks), *range(length - window, length)]


def _evict(cache: object, sinks: int, window: int) -> None:
    """Crops every layer's KV cache in place to the leading `sinks` and trailing `window` entries."""
    import torch

    if not window or cache.get_seq_length() <= sinks + window:  # type: ignore[attr-defined]
        return
    for layer in cache.layers:  # type: ignore[attr-defined]
        if sinks:
            layer.keys = torch.cat([layer.keys[:, :, :sinks, :], layer.keys[:, :, -window:, :]], dim=2)
            layer.values = torch.cat([layer.values[:, :, :sinks, :], layer.values[:, :, -window:, :]], dim=2)
        else:
            layer.keys = layer.keys[:, :, -window:, :]
            layer.values = layer.values[:, :, -window:, :]


def _lower_tri(matrix: "torch.Tensor") -> list[list[float]]:
    rows = matrix.tolist()
    return [[round(float(v), 3) for v in row[: i + 1]] for i, row in enumerate(rows)]


def trace() -> Trace:
    """Captures representative attention maps and real KV-cache eviction runs from Qwen3-0.6B."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation="eager").to(dev).eval()
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    group = n_heads // n_kv

    chat = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids: list[int] = tok(chat, return_tensors="pt").input_ids[0].tolist()
    prompt_len = len(prompt_ids)
    # Stop on end-of-turn so runs do not feed raw control tokens back into the cache.
    stop = {
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    } - {None}

    def write(policy: Policy) -> list[int]:
        cache = DynamicCache()
        ids = torch.tensor([prompt_ids], device=dev)
        pos = torch.arange(prompt_len, device=dev)[None]
        out = model(ids, past_key_values=cache, position_ids=pos, use_cache=True)
        nxt = int(out.logits[0, -1].argmax())
        if nxt in stop:
            return []
        written = [nxt]
        for step in range(NEW - 1):
            _evict(cache, policy.sinks, policy.window)
            x = torch.tensor([[written[-1]]], device=dev)
            p = torch.tensor([[prompt_len + step]], device=dev)
            out = model(x, past_key_values=cache, position_ids=p, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
            if nxt in stop:
                break
            written.append(nxt)
        return written

    def score_on(ref: list[int], policy: Policy) -> torch.Tensor:
        """Teacher-forced log-probabilities over `ref` using the same eviction rule as generation."""
        cache = DynamicCache()
        ids = torch.tensor([prompt_ids], device=dev)
        pos = torch.arange(prompt_len, device=dev)[None]
        out = model(ids, past_key_values=cache, position_ids=pos, use_cache=True)
        logps = [out.logits[0, -1].float().log_softmax(-1)]
        for step in range(len(ref) - 1):
            _evict(cache, policy.sinks, policy.window)
            x = torch.tensor([[ref[step]]], device=dev)
            p = torch.tensor([[prompt_len + step]], device=dev)
            out = model(x, past_key_values=cache, position_ids=p, use_cache=True)
            logps.append(out.logits[0, -1].float().log_softmax(-1))
        return torch.stack(logps, dim=0)

    with torch.inference_mode():
        ref = write(POLICIES[0])
        base = score_on(ref, POLICIES[0])

        # Run one eager pass over the prompt plus the opening of its answer to capture attention maps.
        # Keep the last `SHOW` tokens of the prompt+answer opening, anchored at token 0 so the sink stays visible.
        full_seq = prompt_ids + ref
        # Take the prompt plus the opening answer so token 0 (<|im_start|>) stays anchored in column 0.
        prefix_ids = full_seq[: max(SHOW, prompt_len + 8)]
        attns = model(torch.tensor([prefix_ids], device=dev), output_attentions=True).attentions
        seq_len = len(prefix_ids)
        layer_means = [a[0].float().mean(dim=0) for a in attns]
        layer_sinks = [round(float(m[4:, 0].mean()), 4) for m in layer_means]
        mean_map = torch.stack(layer_means, dim=0).mean(dim=0)
        mean_sink = float(mean_map[4:, 0].mean())

        best_sink = (-1.0, 0, 0)
        best_prev = (-1.0, 0, 0)
        best_long = (-1.0, 0, 0)
        idx = torch.arange(2, seq_len, device=dev)
        for l_idx, a in enumerate(attns):
            mat = a[0].float()
            s0 = mat[:, 4:, 0].mean(dim=-1)
            sp = mat[:, idx, idx - 1].mean(dim=-1)
            for h_idx in range(n_heads):
                sv = float(s0[h_idx])
                pv = float(sp[h_idx])
                lv = sum(float(mat[h_idx, r, 1 : r - 3].max()) for r in range(6, seq_len)) / (seq_len - 6)
                if sv > best_sink[0]:
                    best_sink = (sv, l_idx, h_idx)
                if pv > best_prev[0]:
                    best_prev = (pv, l_idx, h_idx)
                if lv > best_long[0]:
                    best_long = (lv, l_idx, h_idx)

        def make_view(label: str, layer: int, head: int, mat: torch.Tensor) -> HeadView:
            return {
                "label": label,
                "layer": layer,
                "head": head,
                "kv_head": head // group if head >= 0 else -1,
                "sink_share": round(float(mat[4:, 0].mean()), 4),
                "weights": _lower_tri(mat),
            }

        views: list[HeadView] = [
            make_view(f"Mean of all {n_layers * n_heads} heads", -1, -1, mean_map),
            make_view(
                f"Sink head (L{best_sink[1] + 1} H{best_sink[2] + 1})",
                best_sink[1],
                best_sink[2],
                attns[best_sink[1]][0, best_sink[2]].float(),
            ),
            make_view(
                f"Previous-token head (L{best_prev[1] + 1} H{best_prev[2] + 1})",
                best_prev[1],
                best_prev[2],
                attns[best_prev[1]][0, best_prev[2]].float(),
            ),
            make_view(
                f"Long-range head (L{best_long[1] + 1} H{best_long[2] + 1})",
                best_long[1],
                best_long[2],
                attns[best_long[1]][0, best_long[2]].float(),
            ),
        ]

        runs: list[Run] = []
        for pol in POLICIES:
            new = write(pol)
            logp = score_on(ref, pol)
            same = next((i for i, (a, b) in enumerate(zip(new, ref, strict=False)) if a != b), min(len(new), len(ref)))
            agree = round(float((logp.argmax(-1) == base.argmax(-1)).float().mean()), 4)
            kl = round(float((base.exp() * (base - logp)).sum(-1).mean()), 4)
            runs.append(
                {
                    "policy": pol.name,
                    "sinks": pol.sinks,
                    "window": pol.window,
                    "tokens": pieces(tok, new),
                    "same": same,
                    "agree": agree,
                    "kl": kl,
                }
            )
            print(f"{pol.name:20s} same={same:2d} agree={agree:.3f} kl={kl:.4f} | {''.join(pieces(tok, new[:16]))!r}")

    return {
        "model": MODEL,
        "prompt": PROMPT,
        "layers": n_layers,
        "heads": n_heads,
        "kv_heads": n_kv,
        "prompt_len": prompt_len,
        "mean_sink_share": round(mean_sink, 4),
        "layer_sinks": layer_sinks,
        "tokens": pieces(tok, prefix_ids),
        "views": views,
        "runs": runs,
    }


def _short(raw: str) -> str:
    if raw == "<|im_start|>":
        return "BOS"
    if raw == "<|im_end|>":
        return "EOS"
    clean = raw.replace("\n", " ").replace("<think>", "").replace("</think>", "").strip()
    return clean[:8] if clean else "·"


def render(t: Trace) -> str:
    """Animated README banner alternating between keeping token 0 (sink) and dropping it under a 12-token window."""
    view = t["views"][0]
    tokens = t["tokens"]
    n = len(tokens)
    by_policy = {r["policy"]: r for r in t["runs"]}
    keep_run = by_policy.get("1 sink + last 12", t["runs"][1])
    drop_run = by_policy.get("last 12, no sink", t["runs"][2])

    # Two 4.5 s halves on a 9 s loop: first keeping token 0, then dropping token 0.
    tl = Timeline(9.0)
    keep_cls = tl.show("keep", 0.0, 4.5, fade=0.3)
    drop_cls = tl.show("drop", 4.5, 9.0, fade=0.3)

    h = 560
    body = [
        text(60, 62, "Attention Sinks and the KV Cache", 34, weight=700, font=SERIF),
        text(
            60,
            92,
            f"Qwen3-0.6B ({t['layers']} layers, {t['heads']} Q heads / {t['kv_heads']} KV heads): "
            f"{100 * t['mean_sink_share']:.1f}% of all attention weight lands on token 0.",
            17,
            SOFT,
        ),
        line(60, 112, W - 60, 112, FAINT, 1),
    ]

    # Left: lower-triangular causal attention matrix (n x n cells).
    cell = min(10.5, 326.0 / n)
    ox, oy = 118.0, 134.0
    dropped_win = set(range(n - 12))
    dropped_keep = dropped_win - {0}
    for r, row in enumerate(view["weights"]):
        if r in {0, 4, 10, 16, 22, n - 1}:
            lbl = _short(tokens[r])
            body.append(
                text(ox - 10, oy + r * cell + 9, lbl, 12, INK if r == 0 else SOFT, "end", 700 if r == 0 else 400, MONO)
            )
        for c, w in enumerate(row):
            x, y = ox + c * cell, oy + r * cell
            alpha = min(1.0, w**0.48)
            in_keep_ev = c in dropped_keep
            fill_k = LOST if in_keep_ev else INK
            op_k = (0.1 + 0.8 * alpha) if in_keep_ev else (0.06 + 0.94 * alpha)
            body.append(rect(x, y, cell - 1, cell - 1, fill_k, keep_cls if c == 0 else "", f' opacity="{op_k:.2f}"'))
            if c == 0:
                body.append(rect(x, y, cell - 1, cell - 1, LOST, drop_cls, f' opacity="{0.1 + 0.8 * alpha:.2f}"'))
    # Outline column 0 (kept in phase 1, evicted in phase 2).
    body.append(rect(ox - 0.5, oy - 0.5, cell, n * cell + 1, "none", keep_cls, "", INK, 1.8))
    body.append(rect(ox - 0.5, oy - 0.5, (n - 12) * cell, n * cell + 1, "none", drop_cls, "", LOST, 1.8, "4 3"))
    body.append(rect(ox + cell - 0.5, oy - 0.5, (n - 13) * cell, n * cell + 1, "none", keep_cls, "", LOST, 1.5, "4 3"))

    # Right panel: policy readout + generated text comparison.
    rx = 540.0
    body.append(text(rx, 168, "1 sink + last 12  (keeps token 0)", 24, INK, weight=700, cls=keep_cls))
    body.append(text(rx, 168, "last 12, no sink  (drops token 0)", 24, LOST, weight=700, cls=drop_cls))
    body.append(
        text(
            rx,
            204,
            f"KL {keep_run['kl']:.2f} nats   ·   {100 * keep_run['agree']:.1f}% next-token match   ·   coherent output",
            17,
            SOFT,
            cls=keep_cls,
        )
    )
    drop_sub = (
        f"KL {drop_run['kl']:.2f} nats   ·   {100 * drop_run['agree']:.1f}% next-token match   ·   collapsed output"
    )
    body.append(text(rx, 204, drop_sub, 17, LOST, cls=drop_cls))

    def wrap_lines(toks: list[str], width: int = 80) -> list[str]:
        raw_text = "".join(toks).replace("\n", " ").strip()
        words, out, cur = raw_text.split(" "), [], ""
        for word in words:
            cand = f"{cur} {word}".strip()
            if len(cand) > width and cur:
                out.append(cur)
                cur = word
                if len(out) == 4:
                    break
            else:
                cur = cand
        if cur and len(out) < 4:
            out.append(cur)
        return out

    body.append(rect(rx, 224, W - rx - 60, 152, "none", "", "", FAINT, 1.5))
    for i, ln in enumerate(wrap_lines(keep_run["tokens"])):
        body.append(text(rx + 18, 258 + i * 31, ln, 19, INK, font=MONO, cls=keep_cls))
    for i, ln in enumerate(wrap_lines(drop_run["tokens"])):
        body.append(text(rx + 18, 258 + i * 31, ln, 19, LOST if i > 0 else INK, font=MONO, cls=drop_cls))

    # 28-layer sink profile mini bar chart under the text box.
    body.append(text(rx, 404, "Token-0 attention share across layers 1 to 28", 15, SOFT))
    bx, by, bw, bh = rx, 462.0, (W - rx - 60) / len(t["layer_sinks"]), 44.0
    for i, share in enumerate(t["layer_sinks"]):
        bar_h = max(2.0, share * bh)
        body.append(rect(bx + i * bw, by - bar_h, bw - 3, bar_h, INK))
    body.append(line(rx, by + 1, W - 60, by + 1, FAINT, 1))

    # Callout strip at bottom.
    cx, cy = 60.0, h - 34.0
    callouts = [
        (502, "attention weight", (INK, "", 1.5, "")),
        (504, "token 0 sink", ("none", INK, 1.8, "")),
        (506, "evicted KV column", ("none", LOST, 1.8, "3 2")),
    ]
    for num, label, (fill, stroke, sw, dash) in callouts:
        swatch = rect(cx, cy - 13, 22, 14, fill, "", "", stroke, sw, dash)
        piece_svg, width_used = callout(cx, cy, swatch, num, label)
        body.append(piece_svg)
        cx += width_used + 28

    return document("Attention sinks and KV-cache eviction in Qwen3-0.6B", h, tl.css(still=True), body)
