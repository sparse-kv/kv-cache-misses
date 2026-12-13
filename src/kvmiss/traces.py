"""The one trace loader and writer.

A trace is one directory per request:

- `meta.json`;
- `quest.npy`, int32 `[step, layer, 1, slot]`: the page ids Quest selected, best first, the page
  that holds the newest token last, unused slots `-1`;
- `tokens.npy`, int32 `[step]`: the generated token ids;
- `quest_scores.npy` (optional), float16 `[step, layer, page]`: Quest's score per page, `-inf`
  for pages that do not exist yet;
- `SHA256SUMS` (`sha256sum` format) and an empty `done` marker, written last.

At decode step `t` the KV length is `prompt_len + t`, the newest token is `prompt_len + t - 1`
and the newest page is `(prompt_len + t - 1) // page_size`.
"""

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np

PAGE_SIZE = 16
DONE = "done"
CHECKSUMS = "SHA256SUMS"
ARRAYS = {"quest": np.int32, "tokens": np.int32, "quest_scores": np.float16}
ID_FILES = ("quest.npy", "tokens.npy")
OPTIONAL_FILES = ("quest_scores.npy",)
REQUIRED_META = ("request_id", "prompt_len", "page_size", "num_layers", "num_kv_heads", "head_dim")

Unit = Literal["pages", "tokens"]


class TraceError(ValueError):
    """The directory is not a complete, valid trace."""


class MissingScores(TraceError):
    """The trace has no `quest_scores.npy`."""


@dataclass(frozen=True, eq=False)
class Streams:
    """Requested ids per layer and decode step.

    `ids[layer][offsets[layer][t]:offsets[layer][t + 1]]` are the ids layer `layer` requests at
    step `t`, in the recorded rank order (best first); the last one is `newest[t]`. Arrays are
    read-only.
    """

    ids: tuple[np.ndarray, ...]  # per layer: int32, flat
    offsets: tuple[np.ndarray, ...]  # per layer: int64 [steps + 1]
    newest: np.ndarray  # int32 [steps], shared by all layers
    n_ids: int  # size for id-indexed arrays: newest[-1] + 1 pages, prompt_len + steps tokens
    unit: Unit  # "pages" from `load_streams`; "tokens" after `.tokens()`
    page_size: int
    prompt_len: int
    meta: MappingProxyType
    trace_id: str  # SHA-256 over quest.npy then tokens.npy (file bytes); independent of scores

    @property
    def steps(self) -> int:
        return len(self.newest)

    @property
    def layers(self) -> int:
        return len(self.ids)

    def step(self, layer: int, t: int) -> np.ndarray:
        o = self.offsets[layer]
        return self.ids[layer][o[t] : o[t + 1]]

    def tokens(self, layers: list[int] | None = None) -> "Streams":
        """Token-granular view: every page becomes its tokens below the KV length, pages in rank
        order and tokens ascending within a page; `newest` is the newest token. `layers` keeps a
        subset (48 layers of a 100K-context trace take about 0.4 GB as tokens)."""
        if self.unit != "pages":
            raise ValueError("already token-granular")
        ps = self.page_size
        kv_len = self.prompt_len + np.arange(self.steps, dtype=np.int64)
        ids, offsets = [], []
        for layer in range(self.layers) if layers is None else layers:
            counts = np.diff(self.offsets[layer])
            tok = self.ids[layer][:, None].astype(np.int64) * ps + np.arange(ps)
            keep = tok < np.repeat(kv_len, counts)[:, None]
            off = np.zeros(self.steps + 1, np.int64)
            off[1:] = np.cumsum(np.add.reduceat(keep.sum(1), self.offsets[layer][:-1]))
            ids.append(_frozen(tok[keep].astype(np.int32)))
            offsets.append(_frozen(off))
        return replace(
            self,
            ids=tuple(ids),
            offsets=tuple(offsets),
            newest=_frozen((kv_len - 1).astype(np.int32)),
            n_ids=self.prompt_len + self.steps,
            unit="tokens",
        )


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def sha256(*paths: Path) -> str:
    """SHA-256 of the files' bytes, in order, read in chunks: of one file, its checksum."""
    h = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
    return h.hexdigest()


def is_done(trace_dir: Path) -> bool:
    return (Path(trace_dir) / DONE).exists()


def trace_id(trace_dir: Path) -> str:
    trace_dir = Path(trace_dir)
    return sha256(*(trace_dir / name for name in ID_FILES))


def check_meta(meta: dict) -> None:
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise TraceError(f"meta.json lacks {missing}")
    if int(meta["page_size"]) != PAGE_SIZE:
        raise TraceError(f"page_size {meta['page_size']} != {PAGE_SIZE}")
    if int(meta["prompt_len"]) <= 0:
        raise TraceError("prompt_len must be positive")


def build_streams(meta: dict, quest: np.ndarray, trace_id: str = "") -> Streams:
    """Validate a `quest` array against `meta` and split it into per-layer streams."""
    check_meta(meta)
    if quest.dtype != np.int32 or quest.ndim != 4 or quest.shape[2] != 1:
        raise TraceError(
            f"quest must be int32 [step, layer, 1, slot], got {quest.dtype} {quest.shape}"
        )
    steps, layers = quest.shape[:2]
    if steps == 0 or layers != int(meta["num_layers"]):
        raise TraceError(
            f"quest has {steps} steps and {layers} layers; meta says {meta['num_layers']} layers"
        )
    prompt_len = int(meta["prompt_len"])
    newest = ((prompt_len + np.arange(steps, dtype=np.int64) - 1) // PAGE_SIZE).astype(np.int32)
    ids, offsets = [], []
    for layer in range(layers):
        sel = np.asarray(quest[:, layer, 0, :])
        valid = sel >= 0
        counts = valid.sum(1)
        if (sel[~valid] != -1).any() or (
            valid != (np.arange(sel.shape[1]) < counts[:, None])
        ).any():
            raise TraceError(f"layer {layer}: unused slots must be trailing -1")
        if (counts == 0).any() or (sel[np.arange(steps), counts - 1] != newest).any():
            raise TraceError(f"layer {layer}: the newest page must be the last id of every step")
        if (sel > newest[:, None]).any():
            raise TraceError(f"layer {layer}: page id beyond the KV length")
        srt = np.sort(sel, axis=1)
        if ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any():
            raise TraceError(f"layer {layer}: duplicate page id within a step")
        off = np.zeros(steps + 1, np.int64)
        off[1:] = np.cumsum(counts)
        ids.append(_frozen(sel[valid].astype(np.int32)))
        offsets.append(_frozen(off))
    return Streams(
        ids=tuple(ids),
        offsets=tuple(offsets),
        newest=_frozen(newest),
        n_ids=int(newest[-1]) + 1,
        unit="pages",
        page_size=PAGE_SIZE,
        prompt_len=prompt_len,
        meta=MappingProxyType(dict(meta)),
        trace_id=trace_id,
    )


def _load(path: Path, name: str) -> np.ndarray:
    try:
        a = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as e:
        raise TraceError(f"{path}: {e}") from e
    if a.dtype != ARRAYS[name]:
        raise TraceError(f"{path}: expected {np.dtype(ARRAYS[name])}, got {a.dtype}")
    return a


def _open(trace_dir: Path, verify: bool) -> tuple[dict, Streams, np.ndarray, np.ndarray | None]:
    """The one validation every loader runs: `(meta, streams, tokens, scores or None)` of a
    complete trace. Always: the `done` marker, `meta.json`, `quest.npy` and `tokens.npy` listed
    in `SHA256SUMS`, every listed file present (the `OPTIONAL_FILES` may have been left out of
    a page-id-only copy), the streams well-formed (`build_streams`), one
    token per step, and scores, when the trace has them, covering every page. With `verify`
    also: every listed file matches its checksum, and the scores are finite exactly on the
    pages that exist."""
    trace_dir = Path(trace_dir)
    if not is_done(trace_dir):
        raise TraceError(f"{trace_dir}: no `{DONE}` marker (missing or incomplete trace)")
    try:
        meta = json.loads((trace_dir / "meta.json").read_text())
        sums = dict(
            reversed(line.split("  ", 1))
            for line in (trace_dir / CHECKSUMS).read_text().splitlines()
        )
    except (OSError, ValueError) as e:
        raise TraceError(f"{trace_dir}: {e}") from e
    has_scores = (trace_dir / "quest_scores.npy").exists()
    for name in ("meta.json", *ID_FILES, *(["quest_scores.npy"] if has_scores else [])):
        if name not in sums:
            raise TraceError(f"{trace_dir}: {name} is not listed in {CHECKSUMS}")
    for name, digest in sums.items():
        if not (trace_dir / name).is_file():
            if name in OPTIONAL_FILES:  # a page-id-only copy of a trace recorded with them
                continue
            raise TraceError(f"{trace_dir}: no {name}")
        if verify and sha256(trace_dir / name) != digest:
            raise TraceError(f"{trace_dir}: {name} does not match {CHECKSUMS}")
    quest = _load(trace_dir / "quest.npy", "quest")
    tokens = _load(trace_dir / "tokens.npy", "tokens")
    streams = build_streams(meta, quest, trace_id(trace_dir))
    if tokens.shape != quest.shape[:1]:
        raise TraceError(
            f"{trace_dir}: tokens {tokens.shape} does not match {quest.shape[0]} steps"
        )
    scores = None
    if has_scores:
        scores = _load(trace_dir / "quest_scores.npy", "quest_scores")
        check_scores(scores, quest.shape, streams.prompt_len, mask=verify)
    return meta, streams, tokens, scores


def load_streams(trace_dir: Path, *, verify: bool = True) -> Streams:
    """Load a trace's page-id streams. Every loader validates the whole trace (`_open`);
    `verify=False` skips only the checksums and the score mask, for a trace already loaded
    once with them."""
    return _open(trace_dir, verify)[1]


def load_tokens(trace_dir: Path, *, verify: bool = True) -> np.ndarray:
    """The generated token ids, int32 `[step]`."""
    return np.array(_open(trace_dir, verify)[2])


def load_scores(trace_dir: Path, *, verify: bool = True) -> np.ndarray:
    """Quest scores, float16 `[step, layer, page]`, memory-mapped. The page axis covers at least
    every page of the trace; `-inf` marks pages that do not exist yet at that step.
    `MissingScores` if the (otherwise valid) trace has none."""
    scores = _open(trace_dir, verify)[3]
    if scores is None:
        raise MissingScores(f"{trace_dir}: no quest_scores.npy")
    return scores


def check_scores(scores: np.ndarray, quest_shape, prompt_len: int, *, mask: bool = True) -> None:
    """Scores must cover `ceil((prompt_len + steps) / 16)` pages and, with `mask`, be finite
    exactly on the pages that exist at each step (consumers read `isfinite` as "exists")."""
    steps = quest_shape[0]
    n_pages = -(-(prompt_len + steps) // PAGE_SIZE)
    if scores.ndim != 3 or scores.shape[:2] != tuple(quest_shape[:2]) or scores.shape[2] < n_pages:
        raise TraceError(f"quest_scores {scores.shape} does not fit quest {tuple(quest_shape)}")
    if mask:
        page = np.arange(scores.shape[2])
        for t in range(steps):
            exists = page <= (prompt_len + t - 1) // PAGE_SIZE
            if (np.isfinite(scores[t]) != exists).any():
                raise TraceError(f"quest_scores: step {t} is not finite exactly on existing pages")


def scores_id(trace_dir: Path) -> str:
    return sha256(Path(trace_dir) / "quest_scores.npy")


class Writer:
    """Write a trace into a private temporary directory next to `path`; `close()` validates it,
    writes `SHA256SUMS`, moves it into place and adds the `done` marker. A crash before that
    leaves no `done`, so no loadable trace. A finished trace at `path` is replaced only with
    `force`."""

    def __init__(self, path: Path, *, force: bool = False):
        self.path = Path(path)
        self.force = force
        self._check_free()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(
            tempfile.mkdtemp(prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent)
        )
        self.arrays: dict[str, np.ndarray] = {}

    def _check_free(self) -> None:
        if is_done(self.path) and not self.force:
            raise FileExistsError(f"{self.path} is a finished trace (use --force to overwrite)")

    def array(self, name: str, shape: tuple[int, ...], fill=0) -> np.ndarray:
        """A new memory-mapped array of the trace, to be filled in place."""
        if name not in ARRAYS:
            raise TraceError(f"unknown trace array {name!r}; known: {sorted(ARRAYS)}")
        a = np.lib.format.open_memmap(self.tmp / f"{name}.npy", "w+", ARRAYS[name], shape)
        a[...] = fill
        self.arrays[name] = a
        return a

    def close(self, meta: dict) -> Path:
        if not {"quest", "tokens"} <= self.arrays.keys():
            raise TraceError("a trace needs quest and tokens")
        quest, tokens = self.arrays["quest"], self.arrays["tokens"]
        build_streams(meta, quest)
        if tokens.shape != quest.shape[:1]:
            raise TraceError(f"tokens {tokens.shape} does not match {quest.shape[0]} steps")
        scores = self.arrays.get("quest_scores")
        if scores is not None:
            check_scores(scores, quest.shape, int(meta["prompt_len"]))
        self._check_free()
        for a in self.arrays.values():
            a.flush()
            a._mmap.close()
        self.arrays.clear()
        (self.tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        files = sorted(p for p in self.tmp.iterdir() if p.suffix in (".npy", ".json"))
        (self.tmp / CHECKSUMS).write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
        if self.path.exists():
            shutil.rmtree(self.path)
        os.replace(self.tmp, self.path)
        (self.path / DONE).touch()
        return self.path
