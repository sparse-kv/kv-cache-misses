"""Shared fixtures and helpers: the committed mini trace, seeded synthetic traces, hand-written
streams, a tiny random model, and the checks of what the prompt builder, the Quest hook and the
collector hand to each other.

At a decode step the cache holds `kv_len` tokens, in `ceil(kv_len / page_size)` pages; the newest
token is `kv_len - 1` and its page, the newest page, is the last one. A selector keeps at most
`n_pages = budget // page_size` pages.
"""

from pathlib import Path

import numpy as np
import pytest

from kvmiss import traces
from kvmiss.traces import PAGE_SIZE

FIXTURE = Path(__file__).parent / "fixtures" / "pg19-dev-00-mini"
MINI_ID = "ab1f981d05755a03b2c7b71b8395ff8393baff559f6748efdf9b85a8a5e9b88d"  # its trace id


@pytest.fixture(scope="session")
def mini_dir() -> Path:
    """32 steps x 2 layers of a real trace, with scores, in production format."""
    return FIXTURE


@pytest.fixture(scope="session")
def mini(mini_dir) -> traces.Streams:
    return traces.load_streams(mini_dir)


@pytest.fixture
def synthetic_dir(tmp_path) -> Path:
    """A seeded synthetic trace: 24 steps, 3 layers, 40 prompt pages, 8 pages selected."""
    return make_trace(0, 24, 3, 40, tmp_path / "synthetic")


class TinyTokenizer:
    eos_token_id = 3


@pytest.fixture(scope="session")
def tiny_model():
    """Factory `tiny_model(seed=0)` for a random 2-layer Qwen3-shaped model on CPU
    (8 query heads, 2 KV heads, head_dim 16, vocabulary 97). Needs torch and transformers."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    def make(seed: int = 0):
        torch.manual_seed(seed)
        config = transformers.Qwen3Config(
            vocab_size=97,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=4096,
            eos_token_id=3,
        )
        model = transformers.Qwen3ForCausalLM(config)
        # Random weights give near-uniform attention; sharpen q/k so that selection matters.
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.data.mul_(4)
            layer.self_attn.k_norm.weight.data.mul_(4)
        return model.float().eval()

    return make


@pytest.fixture(scope="session")
def tiny_spec():
    from kvmiss.collect import ModelSpec

    return ModelSpec("tiny", "tiny", num_layers=2, num_kv_heads=2, head_dim=16)


@pytest.fixture(scope="session")
def tiny_tokenizer():
    return TinyTokenizer


@pytest.fixture(scope="session")
def tiny_prompt():
    """Factory `tiny_prompt(n, seed=1)`: n random token ids of the tiny model's vocabulary."""
    torch = pytest.importorskip("torch")

    def make(n: int, seed: int = 1) -> list[int]:
        generator = torch.Generator().manual_seed(seed)
        return torch.randint(4, 97, (n,), generator=generator).tolist()

    return make


def make_trace(
    seed: int,
    steps: int,
    layers: int,
    pages: int,
    out_dir: Path,
    *,
    select: int = 8,
    scores: bool = True,
) -> Path:
    """Write a trace in production format and return its directory.

    The prompt fills `pages` pages (the last one partly). Each layer selects its `select - 1`
    best-scoring earlier pages plus the newest page; scores are a fixed per-page preference plus
    a slow random walk, so selections overlap from step to step without being constant.
    """
    rng = np.random.default_rng(seed)
    prompt_len = pages * PAGE_SIZE - 5
    if not 1 < select <= pages:
        raise ValueError("need 1 < select <= pages")
    n_pages = -(-(prompt_len + steps) // PAGE_SIZE)
    walk = np.cumsum(rng.normal(0, 0.35, (steps, layers, n_pages)), axis=0)
    s = (rng.normal(0, 1, (layers, n_pages)) + walk).astype(np.float16)
    newest = (prompt_len + np.arange(steps) - 1) // PAGE_SIZE
    page = np.broadcast_to(np.arange(n_pages), s.shape)
    s[page > newest[:, None, None]] = -np.inf
    ranked = np.where(page < newest[:, None, None], s, -np.inf)
    quest = np.argsort(-ranked, axis=2, kind="stable")[:, :, : select - 1].astype(np.int32)
    quest = np.concatenate([quest, np.broadcast_to(newest[:, None, None], (steps, layers, 1))], 2)
    meta = {
        "request_id": Path(out_dir).name,
        "workload": "synthetic",
        "prompt_len": prompt_len,
        "page_size": PAGE_SIZE,
        "num_layers": layers,
        "num_kv_heads": 2,
        "head_dim": 16,
        "decode_steps": steps,
        "budget": select * PAGE_SIZE,
        "seed": seed,
    }
    arrays = {
        "quest": quest[:, :, None, :].astype(np.int32),
        "tokens": rng.integers(4, 97, steps).astype(np.int32),
    }
    if scores:
        arrays["quest_scores"] = s
    return write_trace(Path(out_dir), meta, arrays)


def write_trace(
    path: Path, meta: dict, arrays: dict[str, np.ndarray], *, force: bool = False
) -> Path:
    """Write `arrays` and `meta` as a finished trace at `path` through `traces.Writer`."""
    w = traces.Writer(path, force=force)
    for name, a in arrays.items():
        w.array(name, a.shape)[...] = a
    return w.close(meta)


def payload_equal(a: Path, b: Path) -> bool:
    """Whether two traces hold the same deterministic payload. `meta.json` is not compared: it
    records timings and the environment."""
    a, b = Path(a), Path(b)
    names = [
        n
        for n in ("quest.npy", "tokens.npy", "quest_scores.npy")
        if (a / n).exists() or (b / n).exists()
    ]
    return all(
        (a / n).exists() and (b / n).exists() and (a / n).read_bytes() == (b / n).read_bytes()
        for n in names
    )


def make_streams(steps: list[list[list[int]]], prompt_len: int) -> traces.Streams:
    """Streams from explicit page ids, `steps[layer][t]` best first, for hand-checked cases.

    The newest page of each step is appended, so lists hold historical pages only.
    """
    n_steps = len(steps[0])
    newest = (prompt_len + np.arange(n_steps) - 1) // PAGE_SIZE
    width = max(len(s) for layer in steps for s in layer) + 1
    quest = np.full((n_steps, len(steps), 1, width), -1, np.int32)
    for layer, per_step in enumerate(steps):
        for t, ids in enumerate(per_step):
            quest[t, layer, 0, : len(ids) + 1] = [*ids, newest[t]]
    meta = {
        "request_id": "hand",
        "prompt_len": prompt_len,
        "page_size": PAGE_SIZE,
        "num_layers": len(steps),
        "num_kv_heads": 2,
        "head_dim": 16,
    }
    return traces.build_streams(meta, quest)


def _numpy(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)


def check_selection(tokens, *, kv_len: int, n_pages: int, page_size: int = 16) -> None:
    """`ValueError` unless `tokens` is a valid return of a selector: `None` (dense
    attention), or the token indices every head attends to, int64 `[n]`: whole pages (every
    token of a page that is below `kv_len`), at most `n_pages` of them, page after page with
    ascending tokens inside each, the newest page last. `None` is required when the cache
    has no more than `n_pages` pages and the selector leaves none out."""
    if tokens is None:
        return
    tokens = _numpy(tokens)
    if tokens.dtype != np.int64 or tokens.ndim != 1 or not len(tokens):
        raise ValueError("a selection is a non-empty int64 vector of token indices")
    if tokens.min() < 0 or tokens.max() >= kv_len:
        raise ValueError("selected tokens must be below kv_len")
    starts = np.flatnonzero(np.r_[True, tokens[1:] // page_size != tokens[:-1] // page_size])
    pages = tokens[starts] // page_size
    if len(np.unique(pages)) != len(pages) or len(pages) > n_pages:
        raise ValueError(f"a selection is at most {n_pages} distinct pages, page after page")
    whole = np.concatenate(
        [np.arange(p * page_size, min((p + 1) * page_size, kv_len)) for p in pages]
    )
    if not np.array_equal(tokens, whole):
        raise ValueError("a selection holds every token of each selected page, ascending")
    if pages[-1] != (kv_len - 1) // page_size:
        raise ValueError("the newest page is selected, last")


def check_record(tensors: dict, *, kv_len: int, n_pages: int, page_size: int = 16) -> None:
    """`ValueError` unless `tensors` is a valid payload of a recorder. It holds at least

    - `quest`: int64 `[1, n_pages]`, the selected pages best first, then the newest page, then
      `-1` padding; this is one `[step, layer]` entry of the trace's `quest.npy`;
    - `quest_scores`: float `[pages in the cache]`, finite, the score of every page; one
      `[step, layer, :pages]` entry of `quest_scores.npy`. Every selected earlier page scores
      at least as high as every earlier page left out.

    Further named tensors are allowed; a recorder ignores the ones it does not store."""
    if not {"quest", "quest_scores"} <= tensors.keys():
        raise ValueError("a record holds quest and quest_scores")
    quest, scores = _numpy(tensors["quest"]), _numpy(tensors["quest_scores"])
    exist = -(-kv_len // page_size)
    if quest.dtype != np.int64 or quest.shape != (1, n_pages):
        raise ValueError(f"quest must be int64 [1, {n_pages}], got {quest.dtype} {quest.shape}")
    if scores.dtype.kind != "f" or scores.shape != (exist,) or not np.isfinite(scores).all():
        raise ValueError(f"quest_scores must be finite floats [{exist}]")
    pages = quest[0][quest[0] >= 0]
    if (quest[0][len(pages) :] != -1).any() or len(pages) != min(n_pages, exist):
        raise ValueError("quest holds min(n_pages, pages in the cache) pages, then -1")
    if len(np.unique(pages)) != len(pages) or pages.max() >= exist or pages[-1] != exist - 1:
        raise ValueError("quest holds distinct existing pages, the newest page last")
    out = np.setdiff1d(np.arange(exist - 1), pages[:-1])
    if len(out) and len(pages) > 1 and scores[pages[:-1]].min() < scores[out].max():
        raise ValueError("a page left out scores higher than a selected page")
    if len(pages) > 2 and (np.diff(scores[pages[:-1]].astype(np.float64)) > 0).any():
        raise ValueError("the selected earlier pages are listed best first")
