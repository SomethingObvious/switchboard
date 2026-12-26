"""The memory-bandwidth wall: real Qwen3-0.6B pass times as tokens per pass grow from 1 to 512."""

import statistics
import time
from typing import TypedDict

MODEL = "Qwen/Qwen3-0.6B"
COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
WARMUP = 5
TRIALS = 20


class Point(TypedDict):
    tokens: int  # tokens scored together in one forward pass
    ms: float  # median pass latency in milliseconds
    tok_s: float  # throughput: tokens / (ms / 1000)
    gb_s: float  # effective memory bandwidth reading model weights once per pass
    tflops: float  # effective matmul throughput across all linear layers


class Trace(TypedDict):
    model: str
    device: str
    dtype: str
    weight_mb: float  # total weight bytes read per pass, in decimal megabytes
    flops_per_token_g: float  # 2 * linear parameter count, in gigaFLOPs per token
    points: list[Point]


def ridge_tokens(points: list[Point]) -> int:
    """First batch size whose pass time exceeds 1.5 times the single-token latency (leaving the memory wall)."""
    if not points:
        return 1
    base = points[0]["ms"]
    for pt in points[1:]:
        if pt["ms"] >= 1.5 * base:
            return pt["tokens"]
    return points[-1]["tokens"]


def trace() -> Trace:
    """Times Qwen3-0.6B over `COUNTS` tokens per pass, using CUDA Graphs on GPU to remove Python launch overhead."""
    import torch
    from transformers import AutoModelForCausalLM

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(dev).eval()
    device_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"

    # Count linear parameters (including lm_head) for exact weight bytes and 2*N FLOPs per token.
    linear_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    bytes_each = torch.tensor([], dtype=dtype).element_size()
    weight_bytes = linear_params * bytes_each
    flops_per_tok = 2.0 * linear_params

    points: list[Point] = []
    with torch.inference_mode():
        # Ramp GPU clocks once before timing so the first batch size is not penalized by idle-clock latency.
        if dev.type == "cuda":
            warm = torch.randint(100, 10000, (1, 16), device=dev)
            for _ in range(12):
                model(warm, use_cache=False)
            torch.cuda.synchronize()
        for n in COUNTS:
            x = torch.randint(100, 10000, (1, n), device=dev)
            times_ms: list[float] = []
            if dev.type == "cuda":
                # Capture one forward pass in a CUDA Graph so Python and WDDM kernel-launch overhead do not mask
                # the 5 ms GPU weight-read plateau.
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(WARMUP):
                        model(x, use_cache=False)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    model(x, use_cache=False)
                # Warm up graph replay once before timing.
                graph.replay()
                torch.cuda.synchronize()
                for _ in range(TRIALS):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    graph.replay()
                    end.record()
                    torch.cuda.synchronize()
                    times_ms.append(float(start.elapsed_time(end)))
                del graph
                torch.cuda.empty_cache()
            else:
                for _ in range(WARMUP):
                    model(x, use_cache=False)
                for _ in range(TRIALS):
                    t0 = time.perf_counter()
                    model(x, use_cache=False)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)

            ms = statistics.median(times_ms)
            sec = ms / 1000.0
            tok_s = n / sec
            gb_s = (weight_bytes / 1e9) / sec
            tflops = (n * flops_per_tok / 1e12) / sec
            points.append(
                {
                    "tokens": n,
                    "ms": round(ms, 2),
                    "tok_s": round(tok_s, 1),
                    "gb_s": round(gb_s, 1),
                    "tflops": round(tflops, 2),
                }
            )
            print(f"tokens={n:3d}  ms={ms:6.2f}  tok/s={tok_s:8.1f}  GB/s={gb_s:6.1f}  TFLOP/s={tflops:5.2f}")

    return {
        "model": MODEL,
        "device": device_name,
        "dtype": str(dtype).removeprefix("torch."),
        "weight_mb": round(weight_bytes / 1e6, 1),
        "flops_per_token_g": round(flops_per_tok / 1e9, 3),
        "points": points,
    }
