# switchboard

[![Check](https://github.com/SomethingObvious/switchboard/actions/workflows/check.yml/badge.svg)](https://github.com/SomethingObvious/switchboard/actions/workflows/check.yml)

Animated pictures of what happens inside LLM inference, drawn from real runs of small public models. Every banner is a single SVG with CSS animation, so it plays in a README with no JavaScript. Each one opens an [interactive version](https://somethingobvious.github.io/switchboard/), where the speculative decoding demo runs two real models on your own GPU through WebGPU.

<a href="https://somethingobvious.github.io/switchboard/#route"><img src="https://raw.githubusercontent.com/SomethingObvious/switchboard/live/route.svg" width="100%" alt="One of today's top Hacker News headlines going through a mixture-of-experts router, each token picking 8 of 32 experts in every layer"></a>

IBM Granite 3.0 1B-A400M's router sends every token to 8 of its 32 experts in each of 24 layers. Every morning a [workflow](.github/workflows/headline.yml) takes the highest story on Hacker News that it can read, routes its headline through one real forward pass, and publishes the banner and its trace to the `live` branch. The page opens Figure 2 on that trace, and you can type your own sentence there. It runs an 8-bit copy of the model on your GPU, which picks the same experts as the full one at 94.8% of token and layer pairs.

<a href="https://somethingobvious.github.io/switchboard/#draft"><img src="https://raw.githubusercontent.com/SomethingObvious/switchboard/live/draft.svg" width="100%" alt="Qwen3-1.7B writing with an EAGLE-3 head guessing up to 8 tokens at a time, and the same answer written by Qwen3-1.7B alone underneath on the same clock"></a>

The same workflow then gives Qwen3-1.7B the first paragraphs of that story and has it write them up as the first three sentences of a news article, with an EAGLE-3 head I trained for it. The head is one decoder layer that reads the big model's hidden states and guesses up to 8 tokens, as many as it is sure of. Qwen3-1.7B checks them all in one pass, so the text is exactly what it writes alone. Both ways are timed pass by pass on the 2 CPU cores of GitHub's free runner, where the first run wrote the same 42 tokens 1.38 times as fast. On 4 cores of my laptop it runs 1.6 to 1.9 times as fast.

A model this small makes a story up when it only sees the headline. If none of the top ten stories can be read, the workflow asks three questions about the top headline, and if the answer names anything the model was not shown, that day's run is the saved prompt.

Getting a speedup on a CPU at all took packing every weight for oneDNN once, the way `torch.compile` does when it freezes a model. Plain `F.linear` repacks the weight on every call with more than one row, so checking 5 tokens cost twice as much as writing 1 and the guesses never paid for themselves. Packed, both cost about 170 ms on 4 threads.

The head started from Tencent's [AngelSlim head](https://huggingface.co/AngelSlim/Qwen3-1.7B_eagle3) and trained for 90 minutes on an RTX 4070 laptop GPU, on Qwen3-1.7B's own answers to 6,837 Hacker News titles and 2,500 [oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) prompts. On held-out prompts its first guess went from 44% to 64% right. The weights are at [hoyporti/qwen3-1.7b-eagle3-switchboard](https://huggingface.co/hoyporti/qwen3-1.7b-eagle3-switchboard) and the scripts are in [training](training).

The page's live button runs the same race in your browser over WebGPU, on a 4-bit build of Qwen3-1.7B with the head also in 4 bits. A fourth row triples the pass on WebGPU, so the live run guesses two tokens a pass. Over one day's top 40 Hacker News headlines it averaged 223 tokens a second on an RTX 4070 laptop GPU, against 160 for the model alone. How much it helps depends on how easy the answer is to guess, and the prompts under the figure run from about 0.9 times as fast on a translation into French to 2.2 on a repeated sentence. If the guessed run is behind after 24 passes, the rest of the answer is written without the head.

Most of the work there went into making a pass cheaper. onnxruntime-web 1.31.1 walks the whole vocabulary in one shader thread to pick a token, which was 8.7 ms of a 20 ms pass, so the graphs take the max in two steps. Its fused 4-bit kernels only run for one row, so the page loads its own build of the wasm, which [docs/ort](docs/ort) describes. A pick takes about 2 ms to get back to the CPU, and the page keeps two passes on the GPU at once so that the GPU does not sit idle for it.

The LM head was the largest thing left, at 622 MB that every pass read in full. The graphs now score the vocabulary with a 4-bit copy of it and score only the 1,024 likeliest tokens again from the fp16 table. That wrote the same 1,627 tokens over the 40 headlines, and it took a pass with guesses from 11.2 ms to 8.5. The page makes the copy itself in a couple of seconds, so it adds nothing to the 1.5 GB download.

The page also hosts a third banner and three more interactive figures.

<a href="https://somethingobvious.github.io/switchboard/#attn"><img src="assets/attn.svg" width="100%" alt="Qwen3-0.6B causal attention weights and sliding-window KV-cache eviction with and without keeping token 0"></a>

Figure 5 captures Qwen3-0.6B's real causal attention weights across all 448 heads (28 layers, 16 query heads sharing 8 KV heads), where 61.2% of all attention mass lands on token 0, and runs sliding-window KV-cache eviction over Figure 1's prompt. Dropping token 0 collapses a 12-token window to 7.98 nats of KL divergence and broken text; keeping that single token alongside the same 12-token window drops KL to 1.34 nats and keeps the answer coherent.

Figures 3, 4, and 6 have no banners. Figure 3 rounds a real row of Qwen3-0.6B's weights to bf16, int8, fp8, int4, int3, or int2 in the browser, next to what the whole model writes in each format. In int4 with groups of 128 it splits from bf16 after two tokens, and in int3 it stops making sense. Figure 4 reads Qwen3-0.6B's next-token guess out of every layer and plots the probability of competing tokens across all 28 layers. Asked for the French word for dog, its late layers guess 犬 before settling on chien. Figure 6 times Qwen3-0.6B with CUDA Graphs as tokens per pass grow from 1 to 512 on an RTX 4070 laptop GPU: scoring 1 token takes 7.76 ms (129 tokens a second) and scoring 32 tokens together takes 7.73 ms (4,137 tokens a second) before the curve bends into the compute-bound regime past 128 tokens. A zero-download button runs a live 4096×4096 WGSL matmul sweep directly on your GPU so you can measure the same plateau in under a second.

## Running It

The traces in `docs/data` are committed, so redrawing a banner needs only Python 3.11 or newer. Tracing again downloads the models and runs them on CUDA, MPS, or CPU.

```sh
uv run python -m switchboard route            # redraw from the saved trace
uv run python -m switchboard attn             # redraw the attention-sink banner from the saved trace
uv run --extra trace python -m switchboard draft --trace
uv run --extra trace python -m switchboard route --headline live/route.svg
uv run --extra trace python -m switchboard quant          # Figure 3, every weight format on CPU
uv run --extra trace python -m switchboard lens           # Figure 4, the logit lens on CPU
uv run --extra trace python -m switchboard attn --trace   # Figure 5, attention sinks and KV-cache eviction
uv run --extra trace python -m switchboard wall           # Figure 6, memory-bandwidth roofline
uv run --extra export python -m switchboard routes       # the 8-bit router model Figure 2 runs in the browser
uv run --extra export python -m switchboard head         # the two graphs Figure 1 runs in the browser
```

The page in `docs/` is plain ES modules with no build step, served by GitHub Pages. CI runs Ruff, mypy, pytest and Biome, and fails if a committed banner does not match its trace.
