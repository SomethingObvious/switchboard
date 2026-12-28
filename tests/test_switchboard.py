import json
import shutil
import subprocess
from pathlib import Path

import pytest

from switchboard import attn, draft, quant, route, spell, wall
from switchboard.svg import Timeline

DATA = Path(__file__).resolve().parent.parent / "docs" / "data"


@pytest.mark.parametrize(
    ("guesses", "wants", "kept"),
    [([1, 2, 3], [1, 2, 3, 4], 3), ([1, 2, 3], [1, 9, 3, 4], 1), ([5, 2], [1, 2, 3], 0), ([], [7], 0)],
)
def test_accepted_stops_at_the_first_miss(guesses: list[int], wants: list[int], kept: int) -> None:
    assert draft.accepted(guesses, wants) == kept


@pytest.mark.parametrize(
    ("title", "answer", "new"),
    [
        (
            "Jensen Huang resigns",
            "Jensen Huang resigns from his position as CEO of Alibaba.  \nAlibaba's board accepted it.",
            ["CEO", "Alibaba", "Alibaba's"],
        ),
        (
            "Jensen Huang resigns",
            "- Why did Jensen Huang resign from his position?  \n- What impact will his resignation have?",
            [],
        ),
        (
            "A false smoke alarm almost drowned Jane Street's only NYC datacenter",
            "1. How did the alarm go off in 2024?\n2. Is Jane Street moving out of NYC?\n3. Google asked why.",
            ["2024", "Google"],
        ),
        (
            "Nvidia’s chief steps down. Jensen Huang led it for 33 years, since 1993.",
            "The story is about Jensen Huang leaving Nvidia's top job. He led it from 1993. It ran for 33 years.",
            [],
        ),
        (
            "Ggml v1.0.0, a tensor library",
            "Tensor library for machine learning has released version 1.0.0. Additionally, Vulkan got faster.",
            ["Vulkan"],
        ),
        (
            "IceWM, a window manager for the X Window System",
            "Designed for speed, IceWM is a window manager. Recently, Openbox got faster.",
            ["Openbox"],
        ),
    ],
)
def test_invented_finds_only_made_up_names(title: str, answer: str, new: list[str]) -> None:
    assert draft.invented(title, answer) == new


def test_opening_is_a_pages_first_real_paragraphs() -> None:
    first = "The chief executive told staff on Thursday that he would leave at the end of the year. " * 2
    page = (
        '<html><head><meta property="og:description" content="A short note that says what the page is about, '
        'in a sentence."><style>p { color: red; }</style></head><body><p>By A. Writer</p><script>var p = 1;</script>'
        f"<p>{first}</p><p>Menu</p><p>A second <b>paragraph</b> with enough words in it to be worth keeping.</p></body>"
    )
    assert route.opening(page) == (
        "A short note that says what the page is about, in a sentence. "
        f"{first.strip()} A second paragraph with enough words in it to be worth keeping."
    )
    assert route.opening("<p>Too little to sum up.</p>") == ""


def test_layout_wraps_and_drops_the_leading_space() -> None:
    placed = draft.layout(["Hello", " world", " again"], 0, 0, 12 * 11)
    assert [(p.y, p.text) for p in placed] == [(0, "Hello"), (0, " world"), (draft.LINE_H, "again")]
    assert placed[2].x == 0


def test_timeline_keyframes_cover_the_whole_loop() -> None:
    tl = Timeline(10.0)
    assert tl.show("a", 2.5, 5.0) == "a"
    css = tl.css()
    assert "25.00%,49.99%{opacity:1}" in css
    assert "animation:a 10.0s linear infinite" in css


def test_reduced_motion_shows_what_the_loop_ends_on() -> None:
    tl = Timeline(10.0)
    tl.show("gone", 1.0, 4.0)
    tl.show("kept", 2.0, 9.0, lit=0.3, out=1.0)
    tl.show("eased", 5.0, 9.0, fade=1.0)
    css = tl.css(still=True)
    assert "@keyframes kept{0%,19.99%{opacity:0}20.00%,80.00%{opacity:0.3}90.00%,100%{opacity:0}}" in css
    assert "@keyframes eased{0%,50.00%{opacity:0}60.00%,80.00%{opacity:1}90.00%,100%{opacity:0}}" in css
    # Only what is still showing when the loop ends stays up, each at its own strength.
    assert css.endswith("@media (prefers-reduced-motion:reduce){.kept{opacity:0.3}.eased{opacity:1}}")


@pytest.mark.parametrize("name", ["route", "draft", "attn"])
def test_saved_traces_render(name: str) -> None:
    path = DATA / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.name} not traced yet")
    mod = {"route": route, "draft": draft, "attn": attn}[name]
    svg = mod.render(json.loads(path.read_text(encoding="utf-8")))
    assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_route_trace_is_consistent() -> None:
    t = json.loads((DATA / "route.json").read_text(encoding="utf-8"))
    for run in t["runs"]:
        for layer in run["layers"]:
            assert len(layer["experts"]) == len(run["tokens"])
            assert all(len(set(row)) == t["k"] for row in layer["experts"])
            assert all(abs(sum(w) - 1) < 1e-3 for w in layer["weights"])


def test_spell_puts_a_split_character_on_the_token_that_finishes_it() -> None:
    rocket = "\N{ROCKET}"
    raw = rocket.encode()
    assert spell([b"Launch", b" " + raw[:2], raw[2:3], raw[3:]]) == ["Launch", r" \xF0\x9F", r"\x9A", rocket]
    assert spell(["café".encode(), b" ok"]) == ["café", " ok"]
    assert spell([b"\xff", b"ok"]) == ["", "ok"]
    # Half an emoji the model never finishes, then plain text.
    assert spell([b" " + raw[:2], b" sky"]) == [r" \xF0\x9F", " sky"]


def test_saved_traces_have_no_replacement_characters() -> None:
    for name in ["route", "draft", "quant", "lens", "attn", "wall"]:
        assert "\N{REPLACEMENT CHARACTER}" not in (DATA / f"{name}.json").read_text(encoding="utf-8")


def test_rounding_keeps_each_groups_ends_and_errs_by_half_a_step_at_most() -> None:
    torch = pytest.importorskip("torch")
    w = torch.linspace(-1, 1, 256).reshape(2, 128)
    out = quant.rounded(w, quant.Format("int4", 4, 128))
    assert [r.unique().numel() for r in out] == [16, 16]
    for got, want in [(out.amin(-1), w.amin(-1)), (out.amax(-1), w.amax(-1))]:
        assert torch.allclose(got, want, atol=1e-6)
    assert (out - w).abs().max() <= (w[0].max() - w[0].min()) / 15 / 2 + 1e-6
    assert torch.equal(quant.rounded(w, quant.FORMATS[0]), w)


def test_lens_trace_has_every_layer_at_every_position_likeliest_first() -> None:
    t = json.loads((DATA / "lens.json").read_text(encoding="utf-8"))
    for run in t["runs"]:
        assert len(run["layers"]) == 28
        for layer in run["layers"]:
            assert len(layer) == len(run["tokens"])
            for top in layer:
                probs = [p for _, p in top]
                assert probs == sorted(probs, reverse=True) and sum(probs) <= 1.0001
        assert run["tracks"]
        for track in run["tracks"]:
            assert len(track["probs"]) == 28
            assert all(0.0 <= p <= 1.0 for p in track["probs"])


@pytest.mark.parametrize(
    ("length", "sinks", "window", "want"),
    [
        (10, 0, 0, list(range(10))),
        (10, 1, 12, list(range(10))),
        (10, 1, 4, [0, 6, 7, 8, 9]),
        (10, 0, 4, [6, 7, 8, 9]),
    ],
)
def test_keep_indices_retains_sink_and_sliding_window(length: int, sinks: int, window: int, want: list[int]) -> None:
    assert attn.keep_indices(length, sinks, window) == want


def test_attn_trace_rows_sum_to_one_and_sink_policy_beats_no_sink() -> None:
    t = json.loads((DATA / "attn.json").read_text(encoding="utf-8"))
    n = len(t["tokens"])
    assert len(t["views"]) >= 4
    for view in t["views"]:
        assert len(view["weights"]) == n
        for r, row in enumerate(view["weights"]):
            assert len(row) == r + 1
            assert abs(sum(row) - 1.0) < 0.03
    by_policy = {r["policy"]: r for r in t["runs"]}
    assert by_policy["full KV cache"]["kl"] == 0.0
    assert by_policy["1 sink + last 20"]["kl"] < by_policy["last 20, no sink"]["kl"]
    assert by_policy["1 sink + last 12"]["kl"] < by_policy["last 12, no sink"]["kl"]
    for run in t["runs"]:
        assert not any(tok in {"<|im_end|>", "<|endoftext|>"} for tok in run["tokens"])


def test_wall_ridge_and_trace_invariants() -> None:
    t = json.loads((DATA / "wall.json").read_text(encoding="utf-8"))
    pts = t["points"]
    assert len(pts) >= 6
    assert [p["tokens"] for p in pts] == sorted(p["tokens"] for p in pts)
    assert all(p["ms"] > 0 and p["tok_s"] > 0 and p["gb_s"] > 0 for p in pts)
    # Throughput climbs monotonically as batch size grows out of the memory wall.
    toks = [p["tok_s"] for p in pts]
    assert toks == sorted(toks)
    # 16 tokens in one pass should beat 1 token by at least 8x on the memory-bound plateau.
    by_n = {p["tokens"]: p for p in pts}
    assert by_n[16]["tok_s"] > 8 * by_n[1]["tok_s"]
    assert wall.ridge_tokens(pts) > 16


def test_the_page_quantizes_the_lm_head_as_onnxruntime_does(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnxruntime")
    if not shutil.which("node"):
        pytest.skip("needs node to run docs/js/scan.js")
    from switchboard import head

    # Rows of very small weights and a row of zeros, where a scale is too small for fp16 to hold.
    rng = np.random.default_rng(0)
    table = (rng.standard_normal((96, 64)) * rng.choice([1e-7, 1e-5, 0.02, 3.0], (96, 1))).astype(np.float16)
    table[5] = 0
    model = head.rough(table)
    held = {i.name: i.raw_data for i in model.graph.initializer}
    want = b"".join(held[name] for name in model.graph.node[0].input[1:])
    (tmp_path / "table").write_bytes(table.tobytes())
    script = f"""
        import {{ scan }} from {(DATA.parent / "js/scan.js").as_uri()!r}
        import {{ readFileSync }} from "node:fs"
        const bytes = readFileSync("table")
        const table = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
        process.stdout.write(Buffer.from(await scan(table, 64)).toString("hex"))
    """
    got = subprocess.run(
        ["node", "--input-type=module", "-e", script], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert bytes.fromhex(got.stdout) == want


def test_head_packs_qkv() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    from switchboard import head

    rng = np.random.default_rng(0)
    w = {
        "fc.weight": rng.standard_normal((2048, 6144)).astype(np.float16) * 0.01,
        "midlayer.input_layernorm.weight": np.ones(2048, np.float16),
        "midlayer.hidden_norm.weight": np.ones(2048, np.float16),
        "midlayer.self_attn.q_proj.weight": rng.standard_normal((2048, 4096)).astype(np.float16) * 0.01,
        "midlayer.self_attn.k_proj.weight": rng.standard_normal((1024, 4096)).astype(np.float16) * 0.01,
        "midlayer.self_attn.v_proj.weight": rng.standard_normal((1024, 4096)).astype(np.float16) * 0.01,
        "midlayer.self_attn.o_proj.weight": rng.standard_normal((2048, 2048)).astype(np.float16) * 0.01,
        "midlayer.post_attention_layernorm.weight": np.ones(2048, np.float16),
        "midlayer.mlp.gate_proj.weight": rng.standard_normal((64, 2048)).astype(np.float16) * 0.01,
        "midlayer.mlp.up_proj.weight": rng.standard_normal((64, 2048)).astype(np.float16) * 0.01,
        "midlayer.mlp.down_proj.weight": rng.standard_normal((2048, 64)).astype(np.float16) * 0.01,
        "norm.weight": np.ones(2048, np.float16),
        "lm_head.weight": rng.standard_normal((64, 2048)).astype(np.float16) * 0.01,
        "d2t": np.zeros(64, np.int64),
    }
    step = head.head(w)
    ort.InferenceSession(step.SerializeToString(), providers=["CPUExecutionProvider"])
    splits = [n for n in step.graph.node if n.op_type == "Split"]
    assert len(splits) == 1 and list(splits[0].output) == ["q_proj", "k_proj", "v_proj"]
    qkv_inits = [i for i in step.graph.initializer if i.name == "midlayer.self_attn.qkv_proj"]
    assert len(qkv_inits) == 1 and list(qkv_inits[0].dims) == [4096, 4096]


def test_eagle_head_steps_and_keeps_cache() -> None:
    torch = pytest.importorskip("torch")
    from switchboard import eagle

    torch.manual_seed(0)
    d = eagle.HEADS * eagle.DIM
    kv = eagle.KV_HEADS * eagle.DIM
    w = {
        "fc.weight": torch.randn(d, 3 * d) * 0.02,
        "midlayer.input_layernorm.weight": torch.ones(d),
        "midlayer.hidden_norm.weight": torch.ones(d),
        "midlayer.self_attn.q_proj.weight": torch.randn(d, 2 * d) * 0.02,
        "midlayer.self_attn.k_proj.weight": torch.randn(kv, 2 * d) * 0.02,
        "midlayer.self_attn.v_proj.weight": torch.randn(kv, 2 * d) * 0.02,
        "midlayer.self_attn.o_proj.weight": torch.randn(d, d) * 0.02,
        "midlayer.post_attention_layernorm.weight": torch.ones(d),
        "midlayer.mlp.gate_proj.weight": torch.randn(64, d) * 0.02,
        "midlayer.mlp.up_proj.weight": torch.randn(64, d) * 0.02,
        "midlayer.mlp.down_proj.weight": torch.randn(d, 64) * 0.02,
        "norm.weight": torch.ones(d),
        "lm_head.weight": torch.randn(32, d) * 0.02,
        "d2t": torch.zeros(32, dtype=torch.long),
    }
    embed = torch.nn.Embedding(64, d)
    head = eagle.Head(w, embed)
    h, logits = head.step(torch.randn(3, 3 * d), [1, 2, 3])
    assert h.shape == (3, d) and logits.shape == (1, 32) and head.done == 3
    h1, l1 = head.step(h[-1:], [4])
    assert h1.shape == (1, d) and l1.shape == (1, 32) and head.done == 4
    head.keep(3)
    h2, l2 = head.step(h[-1:], [4])
    assert torch.allclose(h1, h2, atol=1e-5) and torch.allclose(l1, l2, atol=1e-5)
    try:
        lin = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        packed = eagle.Packed(lin, 4)
    except RuntimeError:
        return
    x = torch.randn(1, 5, 256, dtype=torch.bfloat16)
    assert torch.equal(packed(x[:, :1])[:, 0], packed(x)[:, 0])
    # Unique trailing 3-grams copy up to limit; ambiguous ones return empty.
    assert eagle.lookup([1, 2, 3, 4, 5, 6, 1, 2, 3], 2) == [4, 5]
    assert eagle.lookup([1, 2, 3, 4, 5, 6, 1, 2, 3], 5) == [4, 5, 6, 1, 2]
    assert eagle.lookup([1, 2, 3, 4, 1, 2, 3, 9, 1, 2, 3], 5) == []
    assert eagle.lookup([1, 2, 3], 5) == []
    # Int8 splits outlier rows so a 50x token-0 sink does not distort normal rows.
    i8 = eagle.Int8(lin.weight.detach())
    y = torch.randn(4, 256)
    y[0] *= 50.0
    out_i8 = i8(y)
    ref = y @ lin.weight.detach().float().T
    assert (out_i8[1:] - ref[1:]).abs().max() < 0.15
    head_i8 = eagle.Head(w, embed, int8=True)
    hi, li = head_i8.step(torch.randn(3, 3 * d), [1, 2, 3])
    assert hi.shape == (3, d) and li.shape == (1, 32) and head_i8.done == 3
