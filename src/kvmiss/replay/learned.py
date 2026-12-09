"""Block 1b: learned eviction and prefetch.

One cache of `slots` token slots per layer, the accounting of `kvmiss.accounting` for
token-granular replays: the newest token sits in its own slot beside the budget, the tokens a
step requests are pinned, the cache starts empty. A policy gives every page a priority after each
decode step. On a miss the cached tokens with the lowest priority make room. With prefetching,
after a step the best `k` pages' worth of tokens that are not cached are copied in as well: into
free slots first, then each in exchange for a cached token of lower priority that the step did
not use.

The priority is a linear model per layer on five inputs available at the step (`FEATURES`). It
predicts the steps until the page is next selected (log, capped at `CAP`); the longest predicted
wait goes first. It is fitted on the development books only: the held-out books (block `1b`) are
ranked by the fit on all of them, a development book (block `1b-dev`) by the fit on the others.

Rows of a result file, all in tokens:

    method    `lru`, `belady` (the kernels of `kvmiss.replay.policies`) and `linear`, the learned
              priority
    variant   `default` for `lru` and `belady`; `k<K>` for `linear` with K pages prefetched per
              step (`k0` is eviction only). Every layer has `budget` slots. With `split`
              (`split`, `k<K>+split`) the layers have the budgets fitted on the development
              books' LRU miss curves (`kvmiss.replay.budgets`), same total
    misses    demand misses: requested tokens that were not cached (what the model waits for)
    prefetched, transfers = misses + prefetched: every token copied in (the bytes moved)

Ties between tokens of equal priority go to the lowest token id. Tokens of one page always
share a priority and are requested together, so this only matters between pages.
"""

import functools
import re
from pathlib import Path

import numba
import numpy as np

from kvmiss import accounting, cli, results, traces
from kvmiss.replay import budgets as layer_budgets
from kvmiss.replay import parallel_map, policies
from kvmiss.traces import Streams

BUDGETS = (4096, 8192)
PAGES = (0, 1)  # prefetch allowance per step, in pages
METHODS = ("lru", "belady", "linear")
FEATURES = (
    "score_rank",
    "smoothed_score_rank",
    "steps_since_selected",
    "times_selected",
    "pages_from_newest",
)
SELECTED = 127  # pages Quest keeps besides the newest one
SAMPLE = 150_000  # training rows per book and layer
EDGE = 128  # steps left out at the end of a run, where the wait is not known
CAP = 256  # steps; a longer wait counts as this
RIDGE = 1e-3
EMA = 0.8  # weight of the past in the smoothed score
SPLIT_GRID = (2048, 16384, 256)  # per-layer budgets the split chooses from: lowest, highest, step
FIT_SCHEMA = 1
# Development comparison of model types (same five inputs, eviction only).
COMPARE = ("logit", "gbt", "gbt_dist", "mlp")
DRAWN = ("gbt", "gbt_dist", "mlp")  # the models fitted on a random subset, in the order drawn
HORIZON = 32  # steps: the classifiers predict "selected again within this many steps"
TRAIN = 300_000  # rows per fit for the trees and the network
# Step-time model: a policy called every `period` steps that prefetches `pages` pages per call.
STEP_MODELS = ("score", "linear")
PERIODS, PAGES_PER_CALL = (1, 2, 4), (1, 2, 4, 8)
BATCHES = (1, 2, 4, 8, 16, 32, 64)  # requests decoded together
WARM = 32  # steps left out of the mean step time
# Measured constants of the step-time model, all on one A6000: compute
# per decode step, fixed cost and bandwidth of one gathered copy, and one policy call for all
# layers at each of BATCHES.
COMPUTE_MS, OVERHEAD_US, BANDWIDTH_GBS = 12.0, 50.0, 10.5
MODEL_COST_MS = {
    "score": (0.42, 0.49, 0.55, 0.54, 0.85, 1.56, 2.92),
    "linear": (1.07, 1.18, 1.70, 3.15, 5.93, 11.47, 22.50),
}
DEV = re.compile(r"pg19-dev-\d\d")
HELD_OUT = re.compile(r"pg19-test-\d\d")


# ---- features and the fit ------------------------------------------------------------------------


def _log_rank(values: np.ndarray) -> np.ndarray:
    """log2((rank + 1) / SELECTED) per row: 0 at the selection cut, negative above it."""
    steps, pages = values.shape
    order = np.argsort(-np.nan_to_num(values, nan=-np.inf, neginf=-np.inf), axis=1, kind="stable")
    rank = np.empty((steps, pages), np.int32)
    np.put_along_axis(rank, order, np.arange(pages, dtype=np.int32)[None], axis=1)
    return np.log2((rank + 1) / SELECTED).astype(np.float32)


def _smoothed(scores: np.ndarray, weight: float) -> np.ndarray:
    """`scores` `[step, page]` (NaN where the page does not exist) smoothed over steps with
    `weight` on the past; a new page starts at its own score."""
    out = scores.copy()
    for t in range(1, len(out)):
        prev = np.where(np.isnan(out[t - 1]), out[t], out[t - 1])
        out[t] = weight * prev + (1 - weight) * out[t]
    return out


def smooth(scores: np.ndarray, ema: float = EMA) -> np.ndarray:
    """The Quest score as a priority, float32 `[step, page]`: smoothed over steps with weight
    `ema` on the past (0: the current score), `-inf` where the page does not exist."""
    s = np.where(np.isfinite(scores), scores, np.nan).astype(np.float32)
    return np.nan_to_num(_smoothed(s, ema) if ema else s, nan=-np.inf)


def layer_scores(scores: np.ndarray, layer: int, block: int = 64) -> np.ndarray:
    """One layer of `scores` `[step, layer, page]`, float16 `[step, page]`. A memory-mapped
    file is read front to back in blocks of steps: taking the strided slice directly costs one
    page fault per step and layer, which is slow on network storage."""
    parts = [np.array(scores[t : t + block])[:, layer, :] for t in range(0, len(scores), block)]
    return np.concatenate(parts)


def page_features(
    streams: Streams,
    scores: np.ndarray,
    layer: int,
    *,
    period: int = 1,
):
    """Per step and page of one layer, from information up to that step: features float32
    `[T, P, F]` (`FEATURES`), whether the page is selected now `[T, P]`, whether it was selected
    before `[T, P]`, and the steps until it is next selected `[T, P]` (a large number if never).

    `streams` are the page streams and `scores` the Quest scores of the same trace, `[step,
    layer, page]` or this layer's `[step, page]`. With `period` p, the rows of every p-th step
    hold the smoothed score of a policy called at those steps only, with the same memory in
    steps; the other rows are unchanged."""
    if streams.unit != "pages":
        raise ValueError("features are built from the page streams")
    s = (layer_scores(scores, layer) if scores.ndim == 3 else scores).astype(np.float32)
    steps, pages = s.shape
    if steps != streams.steps or pages < streams.n_ids:
        raise ValueError(f"scores {s.shape} do not fit a trace of {streams.steps} steps")
    exists = np.isfinite(s)
    selected = np.zeros((steps, pages), bool)
    rows = np.repeat(np.arange(steps), np.diff(streams.offsets[layer]))
    selected[rows, streams.ids[layer]] = True

    current = np.where(exists, s, np.nan)
    smoothed = _smoothed(current, EMA)
    if period > 1:
        smoothed[::period] = _smoothed(current[::period], EMA**period)

    step = np.arange(steps)[:, None]
    last = np.maximum.accumulate(np.where(selected, step, -1), axis=0)
    last_before = np.vstack([np.full((1, pages), -1), last[:-1]])
    times_before = np.cumsum(selected, axis=0) - selected
    never = 10 * steps
    nxt = np.minimum.accumulate(np.where(selected, step, never)[::-1], axis=0)[::-1]
    gap = np.vstack([nxt[1:], np.full((1, pages), never)]) - step
    feats = _columns(current, smoothed, step - last_before, times_before, exists.sum(1)[:, None])
    return feats, selected, times_before > 0, gap


def _columns(current, smoothed, since, times, pages_now) -> np.ndarray:
    """`FEATURES`, float32 `[steps, pages, F]`, from `[steps, pages]` inputs: the current and the
    smoothed score (NaN where a page does not exist), the steps since a page was last selected,
    the times it was selected before, and the pages that exist at the step, `[steps, 1]`."""
    columns = [
        _log_rank(current),
        _log_rank(smoothed),
        np.log1p(since),
        np.log1p(times),
        np.log1p(np.maximum(pages_now - 1 - np.arange(current.shape[1])[None], 0)),
    ]
    feats = np.stack(columns, axis=-1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


class Features:
    """`page_features` of one layer one step at a time, for a policy that sees a decode as it
    runs: `step(scores)` takes the step's Quest scores of every page, at the precision a trace
    stores them (float16, `traces.ARRAYS`), and returns the rows `page_features` gives for that
    step of the trace, computed in float32 as there; `selected(pages)` then takes the step's
    selection."""

    def __init__(self):
        self.t = 0
        self.smoothed = np.empty(0, np.float32)
        self.last = np.empty(0, np.int64)
        self.times = np.empty(0, np.int64)

    def step(self, scores: np.ndarray) -> np.ndarray:
        """Features `[pages, F]` of this step (before its selection)."""
        scores = np.asarray(scores, np.float32)
        n, old = len(scores), len(self.smoothed)
        prev = np.concatenate([self.smoothed, scores[old:]])  # a new page starts at its score
        self.smoothed = scores.copy() if self.t == 0 else EMA * prev + (1 - EMA) * scores
        self.last = np.append(self.last, np.full(n - old, -1, np.int64))
        self.times = np.append(self.times, np.zeros(n - old, np.int64))
        pages_now = np.full((1, 1), n, np.int64)
        return _columns(
            scores[None], self.smoothed[None], self.t - self.last[None], self.times[None], pages_now
        )[0]

    def selected(self, pages: np.ndarray) -> None:
        """The pages selected at this step; the next call of `step` is the next step."""
        self.last[pages] = self.t
        self.times[pages] += 1
        self.t += 1


def training_rows(feats, selected, seen, gap, rng: np.random.Generator, sample: int = SAMPLE):
    """`(inputs [n, F], steps until the next selection [n])` of at most `sample` random rows:
    pages selected before and not selected now, every fourth step, away from the end of the
    run."""
    mask = np.zeros(selected.shape, bool)
    mask[8 : max(len(feats) - EDGE, 0) : 4] = True
    mask &= seen & ~selected
    t, p = np.nonzero(mask)
    keep = rng.permutation(len(t))[:sample]
    return feats[t[keep], p[keep]], gap[t[keep], p[keep]]


def fit_linear(x: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Ridge least squares on standardised inputs; float32 weights for the raw inputs, bias
    last."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = np.hstack([(x - mean) / std, np.ones((len(x), 1), np.float32)]).astype(np.float64)
    w = np.linalg.solve(z.T @ z / len(y) + ridge * np.eye(z.shape[1]), z.T @ y / len(y))
    raw = w[:-1] / std
    return np.append(raw, w[-1] - raw @ mean).astype(np.float32)


def fit_wait(x: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """Weights of the wait-time model: `log(1 + min(steps until the next selection, CAP))`."""
    if not len(x):
        raise ValueError("no training rows: the development traces are too short")
    return fit_linear(x, np.log1p(np.minimum(gap, CAP)))


def priority(feats: np.ndarray, exists: np.ndarray, weights) -> np.ndarray:
    """The learned priority, float32 `[step, page]`, higher = keep: minus the predicted wait,
    `-inf` where the page does not exist. The inputs are summed in a fixed order, so the same
    weights give the same priorities on every machine."""
    w = np.asarray(weights, np.float32)
    wait = feats[..., 0] * w[0]
    for i in range(1, feats.shape[-1]):
        wait = wait + feats[..., i] * w[i]
    return np.where(exists, -(wait + w[-1]), -np.inf).astype(np.float32)


# ---- simulators ----------------------------------------------------------------------------------


@numba.njit(cache=True)
def _lowest(items, keys, count):
    """The `count` items with the smallest keys, ascending; equal keys by ascending item."""
    n = len(items)
    if count <= 0 or n == 0:
        return items[:0]
    if count < n:
        cut = np.partition(keys, count - 1)[count - 1]
        sel = np.flatnonzero(keys <= cut)
        items, keys = items[sel], keys[sel]
    by_item = np.argsort(items)
    items, keys = items[by_item], keys[by_item]
    return items[np.argsort(keys, kind="mergesort")][:count]


@numba.njit(cache=True)
def _replay(ids, offsets, newest, n_ids, slots, score, page_size, k_ids, evict_lag, period):
    steps = len(offsets) - 1
    requests = np.zeros(steps, np.int64)
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    prefetched = np.zeros(steps, np.int64)
    where = np.full(n_ids, -1, np.int64)  # position in `resident`, -1 when not cached
    ever = np.zeros(n_ids, np.bool_)  # loaded at least once, by a miss or a prefetch
    pinned = np.zeros(n_ids, np.int64)  # step + 1 of the last request
    resident = np.empty(max(slots, 1), np.int64)
    cached = np.zeros(score.shape[1], np.int64)  # cached ids per page
    width = max(np.max(offsets[1:] - offsets[:-1]), 1)
    new = np.empty(width, np.int64)
    idle = np.empty(max(slots, 1), np.int64)
    idle_key = np.empty(max(slots, 1), np.float32)
    held = 0
    for t in range(steps):
        n_new = 0
        for i in range(offsets[t], offsets[t + 1]):
            x = ids[i]
            requests[t] += 1
            if x == newest[t]:
                continue
            pinned[x] = t + 1
            if where[x] < 0:
                new[n_new] = x
                n_new += 1
        misses[t] = n_new
        need = held + n_new - slots
        if need > 0:
            # Evict by the priorities of the last policy call at least `evict_lag` steps back;
            # a page that had no priority yet at that call is kept.
            at = max(t - evict_lag, 0) // period * period
            n_idle = 0
            for s in range(held):
                x = resident[s]
                if pinned[x] != t + 1:
                    key = score[at, x // page_size]
                    if at != t and key == -np.inf and score[t, x // page_size] > -np.inf:
                        key = np.inf
                    idle[n_idle] = x
                    idle_key[n_idle] = key
                    n_idle += 1
            if n_idle < need:
                raise ValueError("fewer slots than one step requests")
            for x in _lowest(idle[:n_idle], idle_key[:n_idle], need):
                last = resident[held - 1]
                resident[where[x]] = last
                where[last] = where[x]
                where[x] = -1
                cached[x // page_size] -= 1
                held -= 1
        for j in range(n_new):
            x = new[j]
            resident[held] = x
            where[x] = held
            held += 1
            cached[x // page_size] += 1
            if not ever[x]:
                ever[x] = True
                cold[t] += 1
        if k_ids > 0 and t % period == 0:
            # The best `k_ids` ids below the newest one that are not cached, best first.
            limit = newest[t]
            n_pages = (limit + page_size - 1) // page_size
            open_pages = np.empty(n_pages, np.int64)
            open_key = np.empty(n_pages, np.float32)
            n_open = 0
            for p in range(n_pages):
                if min((p + 1) * page_size, limit) - p * page_size > cached[p]:
                    open_pages[n_open] = p
                    open_key[n_open] = -score[t, p]
                    n_open += 1
            want = np.empty(k_ids, np.int64)
            n_want = 0
            for p in _lowest(open_pages[:n_open], open_key[:n_open], k_ids):
                for x in range(p * page_size, min((p + 1) * page_size, limit)):
                    if where[x] < 0 and n_want < k_ids:
                        want[n_want] = x
                        n_want += 1
            n_free = min(max(slots - held, 0), n_want)  # free slots are filled first
            rest = want[n_free:n_want]
            n_idle = 0
            for s in range(held):
                x = resident[s]
                if pinned[x] != t + 1:
                    idle[n_idle] = x
                    idle_key[n_idle] = score[t, x // page_size]
                    n_idle += 1
            out = _lowest(idle[:n_idle], idle_key[:n_idle], len(rest))  # lowest priority first
            swaps = 0  # an id comes in only if it outranks the one it replaces
            while (
                swaps < min(len(rest), len(out))
                and score[t, rest[swaps] // page_size] > score[t, out[swaps] // page_size]
            ):
                swaps += 1
            for j in range(swaps):
                x = out[j]
                last = resident[held - 1]
                resident[where[x]] = last
                where[last] = where[x]
                where[x] = -1
                cached[x // page_size] -= 1
                held -= 1
            for j in range(n_free + swaps):
                x = want[j]
                resident[held] = x
                where[x] = held
                held += 1
                cached[x // page_size] += 1
                ever[x] = True
            prefetched[t] = n_free + swaps
    return requests, misses, cold, prefetched


def prefetch_sim(
    streams: Streams,
    slots: int,
    score: np.ndarray,
    k_pages: int = 0,
    *,
    layer: int = 0,
    evict_lag: int = 0,
    period: int = 1,
):
    """Replay one layer with `score` `[step, page]` (higher = more worth holding) as the
    priority for evictions and for `k_pages` pages' worth of ids prefetched after each step.
    Returns per-step int64 `(requests, misses, cold, prefetched)` in `streams.unit`; `misses`
    are demand misses and `cold` those on an id never loaded before.

    With `evict_lag` = 1 a miss evicts by the priorities of the step before, as when they are
    computed once after each step; the prefetch after the step uses the current ones. With
    `period` p the policy runs at every p-th step only: it prefetches then, and a miss evicts by
    the priorities of the last such step at least `evict_lag` back."""
    size = streams.page_size if streams.unit == "tokens" else 1
    score = np.ascontiguousarray(score, np.float32)
    if score.ndim != 2 or len(score) != streams.steps or score.shape[1] * size < streams.n_ids:
        raise ValueError(f"score {score.shape} does not cover the trace's steps and pages")
    if np.isnan(score).any():
        raise ValueError("priorities must not be NaN")
    if k_pages < 0 or evict_lag < 0 or period < 1:
        raise ValueError("need k_pages >= 0, evict_lag >= 0 and period >= 1")
    slots = int(accounting.check_slots(_one(streams, layer), slots)[0])
    return _replay(
        streams.ids[layer],
        streams.offsets[layer],
        streams.newest,
        streams.n_ids,
        slots,
        score,
        size,
        k_pages * size,
        evict_lag,
        period,
    )


def _one(streams: Streams, layer: int) -> Streams:
    """The single-layer view of `streams`."""
    return Streams(
        (streams.ids[layer],),
        (streams.offsets[layer],),
        streams.newest,
        streams.n_ids,
        streams.unit,
        streams.page_size,
        streams.prompt_len,
        streams.meta,
        streams.trace_id,
    )


# ---- the development fit -------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _trace(trace_dir: str):
    """`(page streams, scores)` of a trace that was verified once already."""
    path = Path(trace_dir)
    return traces.load_streams(path, verify=False), traces.load_scores(path, verify=False)


def layer_priority(task) -> np.ndarray:
    """`priority` of one layer of a trace verified once already, `[steps, pages]`: `task` is
    `(trace directory, layer, weights)`."""
    trace_dir, layer, weights = task
    streams, scores = _trace(str(trace_dir))
    own = layer_scores(scores, layer)
    return priority(page_features(streams, own, layer)[0], np.isfinite(own), weights)


def _fit_layer(task) -> np.ndarray:
    """Weights `[1 + books, F + 1]` of one layer: fitted on every book, then without each."""
    dirs, layer, seed = task
    rng = np.random.default_rng(seed + layer)
    samples = []
    for trace_dir in dirs:
        streams, scores = _trace(trace_dir)
        samples.append(training_rows(*page_features(streams, scores, layer), rng))
    subsets = [range(len(dirs))]
    subsets += [[o for o in range(len(dirs)) if o != b] for b in range(len(dirs)) if len(dirs) > 1]
    return np.stack(
        [
            fit_wait(
                np.concatenate([samples[o][0] for o in subset]),
                np.concatenate([samples[o][1] for o in subset]),
            )
            for subset in subsets
        ]
    )


def dev_requests(traces_dir: Path) -> list[str]:
    """The development books under `traces_dir`, sorted."""
    return sorted(p.name for p in Path(traces_dir).iterdir() if DEV.fullmatch(p.name))


def fit(
    traces_dir: Path,
    dev: list[str] | None = None,
    *,
    budgets=BUDGETS,
    split: bool = True,
    grid=SPLIT_GRID,
    seed: int = 0,
    jobs: int = 1,
) -> dict:
    """Fit the linear model of every layer on the development traces `dev` (default: every
    `pg19-dev-NN` under `traces_dir`), in that order: once on all of them (`weights["all"]`,
    for the held-out books) and once without each (`weights[request]`, for that book). With
    `split`, also the per-layer budgets that minimise the summed LRU misses of the same books at
    each of `budgets`, among the per-layer budgets `grid` (lowest, highest, step). Returns the
    fit document (`write_fit`).

    Layer `k` draws its training rows with `numpy.random.default_rng(seed + k)`, book after
    book, so the fit depends on the books, their order and `seed` only."""
    traces_dir = Path(traces_dir)
    dev = dev_requests(traces_dir) if dev is None else list(dev)
    if not dev:
        raise FileNotFoundError(f"no development traces (pg19-dev-NN) under {traces_dir}")
    dirs = [str(traces_dir / name) for name in dev]
    loaded = [traces.load_streams(Path(d)) for d in dirs]  # verified here, once
    for d in dirs:
        traces.load_scores(Path(d), verify=False)  # MissingScores before any work
    layers = loaded[0].layers
    if any(s.layers != layers for s in loaded):
        raise ValueError("development traces differ in their number of layers")
    names = ["all", *(dev if len(dev) > 1 else [])]
    w = np.stack(parallel_map(_fit_layer, [(dirs, k, seed) for k in range(layers)], jobs), axis=1)
    doc = {
        "schema": FIT_SCHEMA,
        "model": "linear",
        "features": list(FEATURES),
        "target": f"log(1 + min(steps until the page is next selected, {CAP}))",
        "ridge": RIDGE,
        "sample": SAMPLE,
        "seed": seed,
        "dev": dev,
        "traces": {name: s.trace_id for name, s in zip(dev, loaded, strict=True)},
        "scores": {name: traces.scores_id(Path(d)) for name, d in zip(dev, dirs, strict=True)},
        "layers": layers,
        "weights": {name: w[i].astype(float).tolist() for i, name in enumerate(names)},
    }
    if split:
        points = layer_budgets.capacity_grid(*grid)
        tasks = [(d, k, points) for d in dirs for k in range(layers)]
        curves = parallel_map(layer_budgets.layer_curve, tasks, jobs)
        curves = np.stack(curves).reshape(len(dirs), layers, -1)
        subsets = [range(len(dev))]
        subsets += [[o for o in range(len(dev)) if o != b] for b in range(len(names) - 1)]
        doc["split"] = {
            "grid": list(grid),
            "budgets": {
                name: {
                    str(b): [
                        int(v) for v in layer_budgets.fit_split(curves[list(sub)].sum(0), points, b)
                    ]
                    for b in budgets
                }
                for name, sub in zip(names, subsets, strict=True)
            },
        }
    check_fit(doc)
    return doc


def check_fit(doc: dict) -> None:
    """`ValueError` unless `doc` is a fit document of this module."""
    try:
        ok = doc["schema"] == FIT_SCHEMA and doc["model"] == "linear"
        ok &= doc["features"] == list(FEATURES) and "all" in doc["weights"]
        ok &= set(doc["weights"]) <= {"all", *doc["dev"]}
        for w in doc["weights"].values():
            ok &= np.asarray(w, np.float64).shape == (doc["layers"], len(FEATURES) + 1)
            ok &= bool(np.isfinite(np.asarray(w, np.float64)).all())
        for name, per_budget in doc.get("split", {"budgets": {}})["budgets"].items():
            ok &= name in doc["weights"]
            for budget, caps in per_budget.items():
                ok &= len(caps) == doc["layers"] and sum(caps) == int(budget) * doc["layers"]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"not a learned-eviction fit: {e!r}") from e
    if not ok:
        raise ValueError("not a learned-eviction fit: wrong schema, shapes or split totals")


def write_fit(path: Path, doc: dict, *, force: bool = False) -> Path:
    check_fit(doc)
    return results.write_json(path, doc, force=force)


def read_fit(path: Path) -> dict:
    doc = results.read_json(path)
    check_fit(doc)
    return doc


def fit_path(out_dir: Path) -> Path:
    """Where a replay keeps the fit it made: one file for both blocks."""
    return Path(out_dir) / "replay" / "1b" / "fit" / "linear.json"


# ---- other model types (development comparison) --------------------------------------------------


def fit_logistic(x: np.ndarray, y: np.ndarray, steps: int = 25, ridge: float = RIDGE) -> np.ndarray:
    """Logistic regression by Newton steps on standardised inputs; weights for the raw inputs,
    bias last."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = np.hstack([(x - mean) / std, np.ones((len(x), 1), np.float32)]).astype(np.float64)
    w = np.zeros(z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        grad = z.T @ (p - y) / len(y) + ridge * w
        hess = (z * (p * (1 - p))[:, None]).T @ z / len(y) + ridge * np.eye(len(w))
        w -= np.linalg.solve(hess, grad)
    raw = w[:-1] / std
    return np.append(raw, w[-1] - raw @ mean)


def fit_model(name: str, x: np.ndarray, gap: np.ndarray, keep: np.ndarray | None = None):
    """Fit one of `COMPARE` on inputs `x` and waits `gap`; returns `predict(inputs) -> priority`
    (higher = keep). The models of `DRAWN` are fitted on the rows `keep`.

    `logit`: logistic regression, "selected again within HORIZON steps"; `gbt`: gradient-boosted
    trees, same target; `gbt_dist`: trees regressing the capped log wait, as the linear model
    does; `mlp`: a small network (inputs-32-32-1) on the `logit` target (needs torch)."""
    x = np.asarray(x, np.float32)
    soon = gap <= HORIZON
    if name == "logit":
        w = fit_logistic(x, soon.astype(np.float64)).astype(np.float32)
        return lambda f: f @ w[:-1] + w[-1]
    if name == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier

        trees = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0)
        return trees.fit(x[keep], soon[keep]).decision_function
    if name == "gbt_dist":
        from sklearn.ensemble import HistGradientBoostingRegressor

        trees = HistGradientBoostingRegressor(max_iter=100, early_stopping=False, random_state=0)
        trees.fit(x[keep], np.log1p(np.minimum(gap[keep], CAP)))
        return lambda f: -trees.predict(f)  # a longer predicted wait is a lower priority
    if name != "mlp":
        raise ValueError(f"unknown model {name!r}; known: {COMPARE}")
    import torch

    torch.set_num_threads(1)  # the layers already run in parallel processes
    torch.manual_seed(0)
    mean, std = x[keep].mean(0), x[keep].std(0) + 1e-6
    xs = torch.from_numpy((x[keep] - mean) / std)
    ys = torch.from_numpy(soon[keep].astype(np.float32))
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(net(xs)[:, 0], ys).backward()
        opt.step()

    def predict(f):
        with torch.no_grad():
            return net(torch.from_numpy((np.asarray(f, np.float32) - mean) / std))[:, 0].numpy()

    return predict


# ---- step-time model -----------------------------------------------------------------------------


def sampled_score(scores: np.ndarray, period: int) -> np.ndarray:
    """The smoothed score as a policy called every `period` steps holds it: updated at those
    steps only, with the same memory in steps. The other rows keep the every-step value; the
    simulator reads from them only whether a page exists yet."""
    s = smooth(scores, EMA)
    if period > 1:
        s[::period] = smooth(scores[::period], EMA**period)
    return s


def step_priority(model: str, period: int, layer: int, own: str, others=(), seed: int = 0):
    """Priority `[step, page]` (higher = keep) of step-time model `model` for the trace `own`,
    as a policy called every `period` steps holds it. `score`: the smoothed Quest score, nothing
    fitted. `linear`: the wait-time model, fitted on the traces `others` (each sampled with its
    own `default_rng(seed + layer)`)."""
    if model not in STEP_MODELS:
        raise ValueError(f"unknown step-time model {model!r}; known: {STEP_MODELS}")
    streams, scores = _trace(own)
    mine = layer_scores(scores, layer)
    if model == "score":
        return sampled_score(mine, period)
    rows = []
    for other in others:
        o_streams, o_scores = _trace(other)
        f, selected, seen, gap = page_features(o_streams, o_scores, layer, period=period)
        rows.append(training_rows(f, selected, seen, gap, np.random.default_rng(seed + layer)))
    weights = fit_wait(np.concatenate([x for x, _ in rows]), np.concatenate([g for _, g in rows]))
    feats = page_features(streams, mine, layer, period=period)[0]
    return priority(feats, np.isfinite(mine), weights)


def step_times(stalls, prefetched, n, compute_s, overhead_s, bandwidth, record_bytes, warm=WARM):
    """Mean decode step in seconds `[column, budget]` for `n` requests decoded together,
    without the policy's own cost. `stalls` and `prefetched` are tokens `[layer, book, column,
    budget, step]`.

    A layer's misses block it: one gathered copy for all requests, `overhead_s` + bytes /
    `bandwidth`. Prefetched tokens move while the GPU computes; only the part beyond the
    step's compute time adds to the step. Request j decodes book j mod books, shifted by 97
    steps per round; the first `warm` steps are left out."""
    layers, books, _, _, steps = stalls.shape
    span = steps - warm
    at = np.arange(span)
    s_tot = np.zeros((layers, *stalls.shape[2:4], span))
    p_tot = np.zeros_like(s_tot)
    for j in range(n):
        idx = warm + (at + 97 * (j // books)) % span
        s_tot += stalls[:, j % books][..., idx]
        p_tot += prefetched[:, j % books][..., idx]
    demand = ((s_tot > 0) * overhead_s + s_tot * record_bytes / bandwidth).sum(0)
    ahead = ((p_tot > 0) * overhead_s + p_tot * record_bytes / bandwidth).sum(0)
    return (compute_s + demand + np.maximum(ahead - compute_s, 0)).mean(-1)


def step_columns(model: str) -> list[tuple[str, str]]:
    """`(method, variant)` of the rows a step-time table reads, in column order: LRU with the
    equal split, LRU with the per-layer split, then `model` with the split at each setting."""
    grid = [(model, f"k{m}+split+every{p}") for p in PERIODS for m in PAGES_PER_CALL]
    return [("lru", accounting.CANONICAL), ("lru", "split"), *grid]


def step_time_table(
    result_paths,
    model: str,
    *,
    compute_ms: float = COMPUTE_MS,
    overhead_us: float = OVERHEAD_US,
    bandwidth_gbs: float = BANDWIDTH_GBS,
    cost_ms=None,
) -> dict[int, np.ndarray]:
    """`{requests: mean decode step in ms [column, budget]}` from the development books'
    result files written with `model` among their `steptime` models (columns:
    `step_columns`, budgets: `BUDGETS`), with the policy's cost per call divided by its
    call period."""
    columns = step_columns(model)
    stalls, prefetched, record = [], [], set()
    for path in result_paths:
        side = results.read_arrays(path, results.read(path))
        at = {key: i for i, key in enumerate(side["rows"])}
        order = [[at[m, b, v] for b in BUDGETS] for m, v in columns]
        # [rows, steps, layers] -> [layer, column, budget, step]
        stalls.append(side["counts"]["misses"][order].transpose(3, 0, 1, 2))
        prefetched.append(side["counts"]["prefetched"][order].transpose(3, 0, 1, 2))
        record.add(side["settings"]["record_bytes"])
    if len(record) != 1:
        raise ValueError("need result files of one model geometry")
    stalls, prefetched = np.stack(stalls, 1), np.stack(prefetched, 1)
    per_step = np.array([0.0, 0.0] + [1 / p for p in PERIODS for _ in PAGES_PER_CALL])[:, None]
    seconds = (compute_ms / 1e3, overhead_us / 1e6, bandwidth_gbs * 1e9, record.pop())
    costs = MODEL_COST_MS[model] if cost_ms is None else cost_ms
    return {
        n: 1e3 * step_times(stalls, prefetched, n, *seconds) + per_step * cost
        for n, cost in zip(BATCHES, costs, strict=True)
    }


def _timed(path: Path, models) -> bool:
    """Whether the result file `path` exists with a sidecar of the step-time grids of `models`."""
    if not path.exists() or not results.arrays_path(path).exists():
        return False
    timed = results.read_arrays(path, results.read(path))["settings"].get("steptime", [])
    return set(models) <= set(timed)


def step_time_report(result_paths, models) -> str:
    """`step_time_table` of each of `models` as text: per number of requests and budget, LRU
    with the per-layer split, the model's fastest setting, and the change."""
    lines = []
    for model in models:
        for n, table in step_time_table(result_paths, model).items():
            for budget, lru, best in zip(BUDGETS, table[1], table[2:].min(0), strict=True):
                lines.append(
                    f"step time {n:>2} requests, {budget} tokens: LRU + split {lru:.2f} ms, "
                    f"{model} {best:.2f} ms ({100 * (best / lru - 1):+.1f}%)"
                )
    return "\n".join(lines)


# ---- replay of one request -----------------------------------------------------------------------


def _replay_layer(task):
    """Per-step counts of one layer: `{(method, budget, variant): int64 [4, T]}` (requests,
    misses, cold, prefetched) and the layer's compulsory ids."""
    trace_dir, layer, weights, capacity, pages, methods, more = task
    streams, scores = _trace(trace_dir)
    tokens = streams.tokens([layer])
    own = layer_scores(scores, layer)
    exists = np.isfinite(own)
    ranked = {}  # name -> priority [step, page]
    if "linear" in methods or more["compare"]:
        computed = page_features(streams, own, layer)
        feats, _, seen, _ = computed
    if "linear" in methods:
        ranked["linear"] = priority(feats, exists, weights)
    if more["compare"]:
        # Each model is fitted on the other development books. One generator per layer, advanced
        # as in one pass over all books: the training rows of every book, then for each
        # book in order one random subset per model of DRAWN. A book replayed on its own so fits
        # the same rows as in that pass.
        rng = np.random.default_rng(more["seed"] + layer)
        rows = [
            training_rows(*(computed if o == trace_dir else page_features(*_trace(o), layer)), rng)
            for o in more["dev"]
        ]
        book = more["dev"].index(trace_dir)
        total = sum(len(g) for _, g in rows)
        for _, g in rows[:book]:
            for _ in DRAWN:
                rng.permutation(total - len(g))
        x = np.concatenate([f for i, (f, _) in enumerate(rows) if i != book])
        gap = np.concatenate([g for i, (_, g) in enumerate(rows) if i != book])
        keep = {name: rng.permutation(len(x))[:TRAIN] for name in DRAWN}
        cached = np.flatnonzero(seen.any(0))  # only pages that are ever selected can be cached
        flat = feats[:, cached].reshape(-1, feats.shape[-1])
        for name in more["compare"]:
            predict = fit_model(name, x, gap, keep.get(name))
            ranked[name] = np.full(exists.shape, -np.inf, np.float32)
            ranked[name][:, cached] = np.asarray(predict(flat), np.float32).reshape(-1, len(cached))
    zeros = np.zeros(streams.steps, np.int64)
    done, out = {}, {}
    for (budget, variant), slots in capacity.items():
        for method in (m for m in ("lru", "belady") if m in methods):
            if (method, slots) not in done:
                c = policies.simulate(tokens, method, slots)
                done[method, slots] = np.stack(
                    [c.requests[:, 0], c.misses[:, 0], c.cold[:, 0], zeros]
                )
            out[method, budget, variant] = done[method, slots]
        tail = "+split" if variant == "split" else ""
        for name, score in ranked.items():
            for k in pages if name == "linear" else () if tail else (0,):
                if (name, k, slots) not in done:
                    done[name, k, slots] = np.stack(prefetch_sim(tokens, slots, score, k))
                out[name, budget, f"k{k}{tail}"] = done[name, k, slots]
    # Step-time models: the policy runs once every `period` steps for all layers. It prefetches
    # then, and a miss evicts by the priorities of the last call before its step.
    others = [o for o in more["dev"] if o != trace_dir]
    for model in more["steptime"]:
        for period in PERIODS:
            score = step_priority(model, period, layer, trace_dir, others, more["seed"])
            for budget in BUDGETS:
                for k in PAGES_PER_CALL:
                    counts = prefetch_sim(
                        tokens, capacity[budget, "split"], score, k, evict_lag=1, period=period
                    )
                    out[model, budget, f"k{k}+split+every{period}"] = np.stack(counts)
    return out, int(accounting.cold_ids(tokens)[0])


def run(
    request: str,
    out_dir: Path = Path("out"),
    *,
    block: str = "1b",
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    fit_file: Path | None = None,
    budgets=BUDGETS,
    pages=PAGES,
    methods=METHODS,
    split: bool = True,
    compare=(),
    steptime=(),
    arrays: bool = False,
    jobs: int = 1,
) -> Path:
    """Replay one request and write `out_dir/replay/<block>/<request>.json`; returns that path.

    `fit_file` holds the development fit. Without one, `fit_path(out_dir)` is used and made from
    the development traces under `traces_dir` if it does not exist (with the per-layer split
    unless `split` is false). A held-out request (block `1b`) is ranked by the fit on all
    development books, a development book (block `1b-dev`) by the fit without it. Split rows are
    written when the fit holds a split for the budget. `arrays` also writes the per-step,
    per-layer counts beside the result (`results`).

    Two additions for development books (block `1b-dev`), both fitted on the other development
    traces under `traces_dir` during the replay: `compare` adds eviction by other model types
    (`COMPARE`; method `<model>`, variant `k0`), and `steptime` (any of `STEP_MODELS`) adds the
    grid of the step-time model at `BUDGETS` with the split: method `<model>`, variant
    `k<K>+split+every<P>` for a policy called every P steps that prefetches K pages per call,
    and the per-step counts `step_time_table` reads."""
    if block not in ("1b", "1b-dev"):
        raise ValueError(f"block must be 1b or 1b-dev, got {block!r}")
    unknown = set(methods) - set(METHODS)
    if unknown or not methods:
        raise ValueError(f"methods must be among {METHODS}, got {sorted(unknown)}")
    if set(compare) - set(COMPARE) or set(steptime) - set(STEP_MODELS):
        raise ValueError(f"compare takes {COMPARE} and steptime {STEP_MODELS}")
    if (compare or steptime) and block != "1b-dev":
        raise ValueError("the model comparison and the step-time grid are for block 1b-dev")
    for budget in budgets:
        accounting.historical_slots(budget, unit="tokens")
    out_dir, traces_dir = Path(out_dir), Path(traces_dir)
    trace_dir = traces_dir / request
    target = results.path(out_dir / "replay", block, request)
    sidecar = [results.arrays_path(target)] if arrays or steptime else []
    results.check_absent(target, *sidecar, force=force)
    streams = traces.load_streams(trace_dir)
    traces.load_scores(trace_dir, verify=False)
    if fit_file is None:
        fit_file = fit_path(out_dir)
        if not fit_file.exists():
            write_fit(fit_file, fit(traces_dir, budgets=budgets, split=split, jobs=jobs))
    elif not Path(fit_file).exists():
        raise FileNotFoundError(f"{fit_file}: no such fit file")
    model = read_fit(fit_file)
    if (request in model["dev"]) != (block == "1b-dev"):
        raise ValueError(
            f"{request}: block 1b-dev is for the books the model was fitted on, 1b for the others"
        )
    name = request if block == "1b-dev" else "all"
    if name not in model["weights"] or model["layers"] != streams.layers:
        raise ValueError(f"{fit_file} has no weights for {request} ({streams.layers} layers)")
    # A development trace must be the one the model was fitted on. The replayed trace was
    # verified above; the others are verified here, once, before the workers read them.
    used = model["dev"] if compare or steptime else [request] if block == "1b-dev" else []
    for book in used:
        path = traces_dir / book
        trace_id = streams.trace_id if book == request else traces.load_streams(path).trace_id
        if (trace_id, traces.scores_id(path)) != (model["traces"][book], model["scores"][book]):
            raise ValueError(f"{book} is not the trace the model was fitted on")
    weights = np.asarray(model["weights"][name], np.float32)
    fitted = model.get("split", {"budgets": {}})["budgets"].get(name, {})
    variants = {(b, accounting.CANONICAL): [b] * streams.layers for b in budgets}
    variants |= {(b, "split"): fitted[str(b)] for b in budgets if str(b) in fitted}
    if steptime and not ("lru" in methods and all((b, "split") in variants for b in BUDGETS)):
        raise ValueError(f"the step-time grid needs LRU and the split at {BUDGETS}")
    more = {
        "dev": [str(traces_dir / book) for book in model["dev"]],
        "seed": model["seed"],
        "compare": tuple(compare),
        "steptime": tuple(steptime),
    }
    tasks = [
        (
            str(trace_dir),
            layer,
            weights[layer],
            {key: caps[layer] for key, caps in variants.items()},
            tuple(pages),
            tuple(methods),
            more,
        )
        for layer in range(streams.layers)
    ]
    parts = parallel_map(_replay_layer, tasks, jobs)
    compulsory = sum(c for _, c in parts)
    keys = list(parts[0][0])
    counts = np.stack([np.stack([part[key] for part, _ in parts], axis=-1) for key in keys])
    names = ("requests", "misses", "cold", "prefetched")  # counts: [rows, 4, steps, layers]
    rows = []
    for key, per_row in zip(keys, counts, strict=True):
        row = results.row(*key, **{n: int(per_row[i].sum()) for i, n in enumerate(names)})
        rows.append(
            row | {"transfers": row["misses"] + row["prefetched"], "compulsory": compulsory}
        )
    doc = results.new(
        block,
        request,
        rows,
        unit="tokens",
        trace_sha256=streams.trace_id,
        scores_sha256=traces.scores_id(trace_dir),
        fit_sha256=results.file_sha256(fit_file),
    )
    if arrays or steptime:
        # Every row, or only the ones the step-time table reads.
        timed = {(m, b, v) for s in steptime for m, v in step_columns(s) for b in BUDGETS}
        at = [i for i, key in enumerate(keys) if arrays or key in timed]
        settings = {"record_bytes": accounting.record_bytes(streams.meta)}
        if steptime:
            settings |= {"steptime": list(steptime), "evict_lag": 1}
            settings["timing"] = {
                "compute_ms": COMPUTE_MS,
                "overhead_us": OVERHEAD_US,
                "bandwidth_gbs": BANDWIDTH_GBS,
                "batches": list(BATCHES),
                "cost_ms": {s: list(MODEL_COST_MS[s]) for s in steptime},
                "warmup": WARM,
            }

        def caps(key):
            split_row = "split" in key[2].split("+")
            return variants[key[1], "split" if split_row else accounting.CANONICAL]

        doc = results.write_arrays(
            target,
            doc,
            {n: counts[at, i] for i, n in enumerate(names)},
            rows=[keys[i] for i in at],
            layers=np.arange(streams.layers),
            capacity=[caps(keys[i]) for i in at],
            settings=settings,
            force=force,
        )
    return results.write(target, doc, force=force)


def main(argv=None) -> int:
    p = cli.experiment_parser("kvmiss replay", ("1b", "1b-dev"))
    p.add_argument("--fit", type=Path, help="an existing development fit (default: under --out)")
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS), metavar="TOKENS")
    p.add_argument("--pages", type=int, nargs="+", default=list(PAGES), metavar="K")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--no-split", action="store_true", help="fit no per-layer split")
    p.add_argument("--arrays", action="store_true", help="also write per-step counts (.npz)")
    p.add_argument("--compare", nargs="+", default=[], choices=COMPARE, help="1b-dev: model types")
    p.add_argument(
        "--steptime", nargs="+", default=[], choices=STEP_MODELS, help="1b-dev: step-time grids"
    )
    a = p.parse_args(argv)

    def all_requests() -> None:
        pattern = DEV if a.block == "1b-dev" else HELD_OUT
        requests = a.request or sorted(
            q.name for q in a.traces.iterdir() if pattern.fullmatch(q.name)
        )
        if not requests:
            raise FileNotFoundError(f"no {a.block} traces under {a.traces}")
        for request in requests:
            path = run(
                request,
                a.out,
                block=a.block,
                traces_dir=a.traces,
                force=a.force,
                fit_file=a.fit,
                budgets=a.budgets,
                pages=a.pages,
                methods=a.methods,
                split=not a.no_split,
                compare=a.compare,
                steptime=a.steptime,
                arrays=a.arrays,
                jobs=a.jobs,
            )
            print(path)
        if a.steptime:  # the table pools every development book, in the fit's order
            dev = read_fit(a.fit or fit_path(a.out))["dev"]
            paths = [results.path(a.out / "replay", "1b-dev", r) for r in dev]
            missing = [r for r, p in zip(dev, paths, strict=True) if not _timed(p, a.steptime)]
            print(
                f"no step-time table: {' '.join(missing)} not replayed with these models"
                if missing
                else step_time_report(paths, a.steptime)
            )

    return cli.exit_code(all_requests)
