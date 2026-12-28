"""EAGLE-3 guessing for Qwen3-1.7B, and the big model writing alone, both timed pass by pass with a KV cache.

The head is one decoder layer. It reads three of the big model's hidden states plus the token that followed them and
guesses the token after that, then runs again on its own output for each further guess.
"""

import time
from collections.abc import Callable, Collection

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .draft import accepted

LAYERS = (2, 14, 25)  # hidden_states entries the head reads, the outputs of layers 1, 13 and 24 of 28
HEADS, KV_HEADS, DIM = 16, 8, 128


class Packed(torch.nn.Module):
    """A linear layer whose weight oneDNN lays out once, the way `torch.compile` freezes a model on CPU.

    Plain `F.linear` repacks the whole weight on every call with more than one row, so checking 5 tokens costs
    twice what writing one does. Packed, both stream the weight once.
    """

    def __init__(self, linear: torch.nn.Linear, rows: int) -> None:
        super().__init__()
        self.weight = torch.ops.mkldnn._reorder_linear_weight(linear.weight.detach(), rows)
        self.bias = linear.bias
        # oneDNN routes M=1 through a slower BF16 GEMV kernel whose rounding differs from M>=2 GEMM.
        self.pad_one = rows > 1 and linear.weight.dtype == torch.bfloat16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_one and x.ndim >= 2 and x.shape[-2] == 1 and x.numel() == x.shape[-1]:
            x2 = torch.cat([x.reshape(1, -1), x.reshape(1, -1)], 0)
            y = torch.ops.mkldnn._linear_pointwise(x2, self.weight, self.bias, "none", [], "")[:1]
            return y.view(*x.shape[:-1], -1)
        return torch.ops.mkldnn._linear_pointwise(x, self.weight, self.bias, "none", [], "")


class Int8(torch.nn.Module):
    """An INT8 oneDNN linear layer with per-row weight scales and outlier-safe dynamic uint8 activations."""

    def __init__(self, weight: torch.Tensor, rows: int = 1) -> None:
        super().__init__()
        w = weight.detach().float()
        scale = w.abs().amax(1).clamp(min=1e-8) / 127.0
        q = (w / scale[:, None]).round().clamp(-128, 127).to(torch.int8).contiguous()
        self.qw = torch.ops.onednn.qlinear_prepack(q, [rows, w.shape[1]])
        self.scale = scale.float()
        self.wzp = torch.zeros(w.shape[0], dtype=torch.int32)

    def _run(self, xf: torch.Tensor) -> torch.Tensor:
        lo, hi = float(xf.amin()), float(xf.amax())
        xs = max((hi - lo) / 255.0, 1e-8)
        zp = max(0, min(255, round(-lo / xs)))
        qx = (xf / xs + zp).round().clamp(0, 255).to(torch.uint8)
        return torch.ops.onednn.qlinear_pointwise(
            qx, xs, zp, self.qw, self.scale, self.wzp, None, 1.0, 0, torch.float32, "none", [], ""
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xf = x.detach().reshape(-1, shape[-1]).float()
        if xf.shape[0] == 1:
            return self._run(xf).view(*shape[:-1], -1).to(x.dtype)
        # Token-0 sink activations can sit 50x above later rows, so quantize outlier rows on their own.
        row_max = xf.abs().amax(-1)
        limit = max(float(row_max.median()) * 2.5, 1e-4)
        if float(row_max.max()) <= limit:
            return self._run(xf).view(*shape[:-1], -1).to(x.dtype)
        out = torch.empty((xf.shape[0], self.scale.shape[0]), dtype=torch.float32)
        hot = row_max > limit
        normal = (~hot).nonzero(as_tuple=True)[0]
        if normal.numel() > 0:
            out[normal] = self._run(xf[normal])
        for idx in hot.nonzero(as_tuple=True)[0].tolist():
            out[idx : idx + 1] = self._run(xf[idx : idx + 1])
        return out.view(*shape[:-1], -1).to(x.dtype)


def cpu_modes() -> tuple[torch.dtype, bool]:
    """Picks the fastest exact CPU dtype for the big model and whether INT8 speeds up the head."""
    # 16384x2048 exceeds L3 cache so memory bandwidth dominates, matching the real linear layers.
    w = torch.randn(16384, 2048)
    x = torch.randn(4, 2048)

    def fastest(fn: Callable[[], object]) -> float:
        fn()
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    wp32 = torch.ops.mkldnn._reorder_linear_weight(w, 4)
    t32 = fastest(lambda: torch.ops.mkldnn._linear_pointwise(x, wp32, None, "none", [], ""))
    dtype = torch.float32
    wp_ref = wp32
    try:
        wp16 = torch.ops.mkldnn._reorder_linear_weight(w.bfloat16(), 4)
        xb = x.bfloat16()
        t16 = fastest(lambda: torch.ops.mkldnn._linear_pointwise(xb, wp16, None, "none", [], ""))
        if t16 < t32 * 0.85:
            dtype, wp_ref = torch.bfloat16, wp16
    except (RuntimeError, AttributeError):
        pass

    head_int8 = False
    try:
        x1 = x[:1]
        x1_ref = x1.to(dtype)
        t_ref = fastest(lambda: torch.ops.mkldnn._linear_pointwise(x1_ref, wp_ref, None, "none", [], ""))
        i8 = Int8(w, 1)
        t_i8 = fastest(lambda: i8(x1_ref))
        head_int8 = t_i8 < t_ref * 0.85
    except (RuntimeError, AttributeError):
        pass
    return dtype, head_int8


def pack(model: torch.nn.Module, rows: int) -> None:
    """Swaps every linear layer for a packed one, for passes of about `rows` tokens."""
    for name, child in list(model.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(model, name, Packed(child, rows))
        else:
            pack(child, rows)


def rms(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * gain


class Head:
    """The guessing layer with its own KV cache. Its vocabulary is the big model's 32,000 most used tokens."""

    def __init__(self, weights: dict[str, torch.Tensor], embed: torch.nn.Embedding, *, int8: bool = False) -> None:
        self.dev = embed.weight.device
        # Keep the head's small activations in fp32 on INT8 CPU runs to avoid bf16 casts around every linear.
        self.dtype = torch.float32 if (int8 and self.dev.type == "cpu") else embed.weight.dtype
        self.fc_dtype = embed.weight.dtype
        floats = {k: v.to(self.dev, self.dtype) for k, v in weights.items() if v.is_floating_point()}
        self.w = {k: v for k, v in floats.items() if v.dim() == 1}  # the norms' gains

        def linear(weight: torch.Tensor, *, quant: bool = False) -> torch.nn.Module:
            if quant and self.dev.type == "cpu":
                return Int8(weight, 1)
            lin = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
            lin.weight = torch.nn.Parameter(weight.to(self.dev, self.fc_dtype), requires_grad=False)
            return Packed(lin, 1) if self.dev.type == "cpu" else lin

        qkv = torch.cat(
            [
                weights["midlayer.self_attn.q_proj.weight"],
                weights["midlayer.self_attn.k_proj.weight"],
                weights["midlayer.self_attn.v_proj.weight"],
            ],
            0,
        )
        gate_up = torch.cat([weights["midlayer.mlp.gate_proj.weight"], weights["midlayer.mlp.up_proj.weight"]], 0)
        # fc reads raw un-normalized big-model hidden states across three layers, so keep it packed in the model dtype.
        self.fc = linear(weights["fc.weight"])
        self.qkv = linear(qkv, quant=int8)
        self.o = linear(weights["midlayer.self_attn.o_proj.weight"], quant=int8)
        self.gate_up = linear(gate_up, quant=int8)
        self.down = linear(weights["midlayer.mlp.down_proj.weight"], quant=int8)
        self.lm = linear(weights["lm_head.weight"], quant=int8)
        self.mlp_dim = int(weights["midlayer.mlp.gate_proj.weight"].shape[0])
        self.d2t = weights["d2t"].long().to(self.dev)  # head token id to the gap to the big model's id
        self.embed = embed
        self.inv = 1.0 / (1e6 ** (torch.arange(0, DIM, 2, device=self.dev).float() / DIM))
        self.cap = 0
        self.done = 0
        self.k_buf = torch.empty(KV_HEADS, 0, DIM, device=self.dev, dtype=self.dtype)
        self.v_buf = torch.empty(KV_HEADS, 0, DIM, device=self.dev, dtype=self.dtype)
        self.cos = torch.empty(0, DIM, device=self.dev, dtype=self.dtype)
        self.sin = torch.empty(0, DIM, device=self.dev, dtype=self.dtype)
        self._grow(512)

    def _grow(self, need: int) -> None:
        if need <= self.cap:
            return
        cap = max(512, self.cap * 2)
        while cap < need:
            cap *= 2
        k_new = torch.empty(KV_HEADS, cap, DIM, device=self.dev, dtype=self.dtype)
        v_new = torch.empty(KV_HEADS, cap, DIM, device=self.dev, dtype=self.dtype)
        if self.done:
            k_new[:, : self.done] = self.k_buf[:, : self.done]
            v_new[:, : self.done] = self.v_buf[:, : self.done]
        self.k_buf, self.v_buf, self.cap = k_new, v_new, cap
        f = torch.arange(cap, device=self.dev)[:, None].float() * self.inv[None]
        ang = torch.cat([f, f], -1)
        self.cos, self.sin = ang.cos().to(self.dtype), ang.sin().to(self.dtype)

    def keep(self, n: int) -> None:
        self.done = n

    def rope(self, x: torch.Tensor, start: int, t: int) -> torch.Tensor:
        cos, sin = self.cos[start : start + t], self.sin[start : start + t]
        return x * cos + torch.cat([-x[..., DIM // 2 :], x[..., : DIM // 2]], -1) * sin

    def step(self, hidden: torch.Tensor, tokens: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Adds one entry per token. `hidden` is the big model's fused states, or the head's own output."""
        w = self.w
        if hidden.shape[-1] != HEADS * DIM:
            hidden = self.fc(hidden.to(self.fc_dtype)).to(self.dtype)
        t, start = len(tokens), self.done
        self._grow(start + t)
        x = torch.cat(
            [
                rms(
                    self.embed(torch.tensor(tokens, device=self.dev)).to(self.dtype),
                    w["midlayer.input_layernorm.weight"],
                ),
                rms(hidden, w["midlayer.hidden_norm.weight"]),
            ],
            -1,
        )
        qkv = self.qkv(x)
        q_dim, kv_dim = HEADS * DIM, KV_HEADS * DIM
        q = self.rope(qkv[:, :q_dim].view(t, HEADS, DIM).transpose(0, 1), start, t)
        k = self.rope(qkv[:, q_dim : q_dim + kv_dim].view(t, KV_HEADS, DIM).transpose(0, 1), start, t)
        v = qkv[:, q_dim + kv_dim :].view(t, KV_HEADS, DIM).transpose(0, 1)
        self.k_buf[:, start : start + t] = k
        self.v_buf[:, start : start + t] = v
        self.done = start + t
        kv_k, kv_v = self.k_buf[:, : self.done], self.v_buf[:, : self.done]
        if t == 1:
            a = F.scaled_dot_product_attention(q, kv_k, kv_v, enable_gqa=True)
        else:
            pos = torch.arange(start, self.done, device=self.dev)
            mask = torch.arange(self.done, device=self.dev)[None] <= pos[:, None]
            a = F.scaled_dot_product_attention(q, kv_k, kv_v, attn_mask=mask, enable_gqa=True)
        h = hidden + self.o(a.transpose(0, 1).reshape(t, HEADS * DIM))
        m = rms(h, w["midlayer.post_attention_layernorm.weight"])
        gu = self.gate_up(m)
        gate = F.silu(gu[:, : self.mlp_dim]) * gu[:, self.mlp_dim :]
        h = h + self.down(gate)
        # Callers only read the last token's logits, so skip lm_head on earlier catch-up rows.
        return h, self.lm(rms(h[-1:], w["norm.weight"]))

    def guess(self, logits: torch.Tensor) -> int:
        d = int(logits.argmax())
        return d + int(self.d2t[d])


class Big:
    """The big model with a KV cache that can be cut back after a miss."""

    def __init__(self, model: torch.nn.Module, *, capture: bool = False) -> None:
        self.model, self.cache, self.done = model, DynamicCache(), 0
        self._states: list[torch.Tensor] = []
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        if capture:
            layers = model.model.layers
            for i in LAYERS:
                self._hooks.append(layers[i - 1].register_forward_hook(self._save))

    def _save(
        self, _module: torch.nn.Module, _inputs: tuple[object, ...], out: torch.Tensor | tuple[torch.Tensor, ...]
    ) -> None:
        h = out[0] if isinstance(out, tuple) else out
        self._states.append(h[0])

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def feed(
        self, seq: list[int], states: bool = False, keep_logits: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = torch.tensor([seq[self.done :]], device=self.model.device)
        self._states.clear()
        kwargs: dict[str, object] = {"past_key_values": self.cache, "use_cache": True}
        if keep_logits:
            kwargs["logits_to_keep"] = keep_logits
        if states and not self._hooks:
            kwargs["output_hidden_states"] = True
        out = self.model(x, **kwargs)
        self.done = len(seq)
        if not states:
            return out.logits[0], None
        picked = self._states if self._hooks else [out.hidden_states[i][0] for i in LAYERS]
        return out.logits[0], torch.cat(picked, -1)

    def keep(self, n: int) -> None:
        self.cache.crop(n)
        self.done = n


def clock(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def alone(model: torch.nn.Module, prompt: list[int], n: int) -> tuple[list[int], list[float]]:
    """The big model's next `n` greedy tokens, one pass each, and the seconds each pass took."""
    big, seq, times = Big(model), list(prompt), []
    for _ in range(n):
        start = clock(model.device)
        seq.append(int(big.feed(seq, keep_logits=1)[0][-1].argmax()))
        times.append(clock(model.device) - start)
    return seq[len(prompt) :], times


def lookup(seq: list[int], limit: int, min_ngram: int = 3) -> list[int]:
    """Returns up to `limit` copied tokens when the trailing n-gram appeared earlier with one unique next token."""
    n = len(seq)
    for ngram in range(min(8, n - 2), min_ngram - 1, -1):
        pat = seq[n - ngram :]
        hits = [i for i in range(n - ngram - 1, -1, -1) if seq[i : i + ngram] == pat]
        if hits:
            if len({seq[i + ngram] for i in hits}) == 1:
                i = hits[0]
                return seq[i + ngram : min(i + ngram + limit, n - 1)]
            return []
    return []


def guessed(
    model: torch.nn.Module,
    head: Head,
    prompt: list[int],
    depth: int,
    most: int,
    stop: Collection[int],
    sure: float = 0.0,
) -> list[tuple[list[int], int, int, float]]:
    """Each pass as (guesses, how many were kept, the big model's own token, seconds), until a stop token or `most`.

    The head guesses up to `depth` tokens a pass, and stops early once its own odds that every guess so far is right
    fall below `sure`. Unique trailing n-grams from the prompt skip the head and defer its catch-up to the next pass.
    The first pass reads the prompt and has no guesses, as the head needs the big model's states.
    """
    head.keep(0)
    big, dev = Big(model, capture=True), model.device
    # Cap copied guesses at 5 tokens so verify passes stay below the 2-core CPU compute ridge.
    copy_cap = min(depth, 5)
    try:
        start = clock(dev)
        logits, states = big.feed(prompt, states=True, keep_logits=1)
        assert states is not None
        seq = [*prompt, int(logits[-1].argmax())]
        pending = [states]
        passes: list[tuple[list[int], int, int, float]] = [([], 0, seq[-1], clock(dev) - start)]

        def pick(row: torch.Tensor) -> tuple[int, float]:
            z = row.float()
            best, idx = z.max(0)
            d = int(idx)
            return d + int(head.d2t[d]), float(torch.exp(best - torch.logsumexp(z, 0)))

        while seq[-1] not in stop and len(seq) - len(prompt) < most:
            start, base = clock(dev), len(seq)
            guesses: list[int] = []
            if copy := lookup(seq, copy_cap):
                for tok_id in copy:
                    guesses.append(tok_id)
                    if tok_id in stop:
                        break
            else:
                # Catch the head up on all deferred real states in one pass, then run on its own output.
                cat = pending[0] if len(pending) == 1 else torch.cat(pending, 0)
                pending.clear()
                h, logits = head.step(cat, seq[head.done + 1 : base])
                real = head.done
                g, odds = pick(logits[-1])
                guesses = [g]
                while len(guesses) < depth and odds >= sure and guesses[-1] not in stop:
                    if len(guesses) < copy_cap and (tail := lookup(seq + guesses, copy_cap - len(guesses))):
                        for tok_id in tail:
                            guesses.append(tok_id)
                            if tok_id in stop or len(guesses) >= copy_cap:
                                break
                        break
                    h, logits = head.step(h[-1:], guesses[-1:])
                    g, prob = pick(logits[-1])
                    guesses.append(g)
                    odds *= prob
                head.keep(real)
            logits, states = big.feed(seq + guesses, states=True)
            assert states is not None
            wants = logits[-(len(guesses) + 1) :].argmax(-1).tolist()
            kept = accepted(guesses, wants)
            # A kept guess can end the answer, and nothing guessed after it counts.
            if (end := next((j for j, g in enumerate(guesses[:kept]) if g in stop), None)) is not None:
                guesses = guesses[:end]
                kept = end
            seq += [*guesses[:kept], wants[kept]]
            big.keep(base + kept)
            pending.append(states[: kept + 1])
            passes.append((guesses, kept, wants[kept], clock(dev) - start))
        return passes
    finally:
        big.close()
