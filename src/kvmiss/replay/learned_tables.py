"""Tables 7 and 8: fit once per layer on the development split, then replay held-out books.

All arms use token accounting, an equal split, and zero prefetch. Only the two explicitly
offline tree models see future ranks. The simulator always pins the current selection.
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from kvmiss import cli, prompts, reproduce, results, traces
from kvmiss.replay import learned, parallel_map, policies

BUDGETS = (3072, 4096, 6144, 8192)
HORIZONS = (16, 64)
# Five features from learned.page_features, followed by the two threshold distances.
LINEAR_INPUTS = {
    "linear": slice(5),
    "ranks": slice(2),
    "history": slice(2, 5),
    "distance": [5, 6, 2, 3, 4],
}
MODELS = {
    "linear": "Linear regression, wait",
    "gbt_dist": "Boosted trees, wait",
    "logit": "Logistic regression, reuse within 32 steps",
    "gbt": "Boosted trees, reuse within 32 steps",
    "mlp": "Small MLP, reuse within 32 steps",
    "future16": "Boosted trees, 16-step look-ahead",
    "future64": "Boosted trees, 64-step look-ahead",
    "belady": "Bélády",
}
VARIANTS = {
    "linear": "All five inputs",
    "ranks": "Two score ranks only",
    "history": "Three history inputs only",
    "current": "Current score",
    "smoothed": "Smoothed score",
    "distance": "Threshold distances, same step",
    "lag1": "Threshold distances, previous step",
    "lag2": "Threshold distances, every two steps",
    "lag4": "Threshold distances, every four steps",
}
# Historical standalone A6000 measurements at 32 requests, never inferred from the replay.
CALL_MS = {"linear": learned.MODEL_COST_MS["linear"][learned.BATCHES.index(32)], "distance": 2.07}


def _future(rank, horizon):
    """Rank at t+h and best rank over steps t+1 through t+h, repeating the last step."""
    steps = np.arange(len(rank))
    last = len(rank) - 1
    best = rank[np.minimum(steps + 1, last)]
    # Double the look-ahead window up to h using overlapping minima.
    width = 1
    while width < horizon:
        offset = min(width, horizon - width)
        np.minimum(best, best[np.minimum(steps + offset, last)], out=best)
        width += offset
    return np.stack((rank[np.minimum(steps + horizon, last)], best), axis=-1)


def _distances(current, smoothed, selected):
    """Signed log distances to the lowest selected *earlier* page, in score SDs."""
    older = selected.copy()
    older[np.arange(len(older)), np.isfinite(current).sum(axis=1) - 1] = False
    cut = np.min(current, axis=1, where=older, initial=np.inf, keepdims=True)
    spread = np.nanstd(np.where(np.isfinite(current), current, np.nan), axis=1, keepdims=True)
    pair = np.stack((current, smoothed), axis=-1)
    d = (pair - cut[..., None]) / (spread[..., None] + 1e-6)
    return np.where(np.isfinite(d), np.sign(d) * np.log1p(np.abs(d)), 0)


def _features(path, layer):
    streams, scores = learned._trace(str(path))
    current = np.array(scores[:, layer], dtype=np.float32)
    smoothed = learned.smooth(current)
    f, selected, seen, gap = learned.page_features(streams, current, layer)
    # Only ever-selected pages can enter the cache. Compute ranks and the cut before slicing.
    pages = np.flatnonzero(seen.any(0))
    distances = _distances(current, smoothed, selected)[:, pages]
    f = f[:, pages]
    future = [_future(f[..., 0], k) for k in HORIZONS]
    x = np.concatenate([f, distances, *future], axis=-1)
    return (x, selected[:, pages], seen[:, pages], gap[:, pages]), pages, current, smoothed


def _fit(dev, layer):
    rng = np.random.default_rng(layer)
    samples = []
    for path in dev:
        features, *_ = _features(path, layer)
        samples.append(learned.training_rows(*features, rng))
    x, gap = (np.concatenate(col) for col in zip(*samples, strict=True))
    # Compare the trees and MLP on the same rows, including the two offline controls.
    subset = np.random.default_rng(layer).permutation(len(x))[: learned.TRAIN]
    fits = {}
    for name in learned.COMPARE:
        keep = subset if name in learned.DRAWN else None
        fits[name] = (slice(5), learned.fit_model(name, x[:, :5], gap, keep))
    for i, k in enumerate(HORIZONS):
        cols = [0, 1, 2, 3, 4, 7 + 2 * i, 8 + 2 * i]
        predict = learned.fit_model("gbt_dist", x[:, cols], gap, subset)
        fits[f"future{k}"] = (cols, predict)
    weights = {name: learned.fit_wait(x[:, cols], gap) for name, cols in LINEAR_INPUTS.items()}
    return fits, weights


def _replay(path, layer, fits, weights):
    (x, selected, seen, _), pages, current, smoothed = _features(path, layer)
    streams, _ = learned._trace(str(path))
    tokens = streams.tokens([layer])
    counts = {}
    for budget in BUDGETS:
        for method in ("lru", "belady"):
            c = policies.simulate(tokens, method, budget)
            counts[method, budget] = int(c.misses.sum()), int(c.cold.sum())

    def record(name, priority, budgets=learned.BUDGETS, lag=0, period=1):
        for budget in budgets:
            _, misses, cold, _ = learned.prefetch_sim(
                tokens, budget, priority, evict_lag=lag, period=period
            )
            counts[name, budget] = int(misses.sum()), int(cold.sum())

    record("current", current)
    record("smoothed", smoothed)
    score = np.full_like(current, -np.inf)
    exists = np.isfinite(current[:, pages])
    for name, cols in LINEAR_INPUTS.items():
        score[:, pages] = learned.priority(x[..., cols], exists, weights[name])
        record(name, score, BUDGETS if name == "linear" else learned.BUDGETS)
        if name == "distance":
            for period in learned.PERIODS:
                record(f"lag{period}", score, lag=1, period=period)

    # Without prefetch, only previously seen, currently idle pages can be evicted.
    t, p = np.nonzero(seen & ~selected)
    idle = x[t, p]
    for name, (cols, predict) in fits.items():
        score.fill(-np.inf)
        score[t, pages[p]] = predict(idle[:, cols])
        record(name, score, BUDGETS)
    return counts


def _layer(task):
    dev, test, layer = task
    models = _fit(dev, layer)
    rows = [_replay(path, layer, *models) for path in test]
    print(f"  layer {layer} complete", flush=True)
    return rows


def replay(root, jobs):
    """Verify the full PG-19 split, then return pooled layer counts per book and method."""
    dev = [root / b for b in prompts.requests(workload="pg19", split="validation")]
    test = [root / b for b in prompts.requests(workload="pg19", split="test")]
    if (
        len(dev) != 10
        or len(test) != 20
        or len(set(dev + test)) != 30
        or any(not learned.DEV.fullmatch(path.name) for path in dev)
        or any(not learned.HELD_OUT.fullmatch(path.name) for path in test)
    ):
        raise ValueError("expected 10 distinct development and 20 distinct held-out books")
    _, _, published = reproduce.read_manifest(reproduce.manifest_path(Path("manifests"), "scores"))
    for path in dev + test:
        if traces.sha256(path / "SHA256SUMS") != published.get(path.name, {}).get("SHA256SUMS"):
            raise ValueError(f"{path}: trace differs from the published score release")
        stream = traces.load_streams(path)
        traces.load_scores(path, verify=False)
        if stream.meta["request_id"] != path.name or stream.layers != 48 or stream.steps != 1024:
            raise ValueError(f"{path}: expected the 48-layer, 1,024-step trace of {path.name}")
    print("Traces verified. Fitting and replaying 48 layers.", flush=True)
    parts = parallel_map(_layer, [(dev, test, layer) for layer in range(48)], jobs)
    counts = {}
    for i, path in enumerate(test):
        counts[path.name] = {
            key: np.sum([part[i][key] for part in parts], axis=0) for key in parts[0][i]
        }
    return counts


def _cell(counts, name, budget, table):
    """Pool counts across books, removing first fetches from both totals for Table 7."""
    misses, cold = np.array([c[name, budget] for c in counts.values()]).T
    lru, first = np.array([c["lru", budget] for c in counts.values()]).T
    if not np.array_equal(cold, first):
        raise ValueError(f"{name} at {budget}: eviction alone cannot change first fetches")
    n, d = (misses - cold, lru - first) if table == 7 else (lru - misses, lru)
    if np.any(d <= 0):
        raise ValueError("undefined LRU denominator")

    def percent(pair):
        return 100 * pair[0] / pair[1]

    pairs = np.column_stack((n, d))
    lo, hi = results.bootstrap_ci(pairs, percent, resamples=10_000)
    return percent(pairs.sum(0)), lo, hi, int((misses < lru).sum())


def write_tables(counts, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "counts.csv").open("w", newline="") as f:
        raw = csv.writer(f)
        raw.writerow(["book", "method", "budget", "misses", "cold"])
        for book, row in counts.items():
            for (name, budget), pair in sorted(row.items()):
                raw.writerow([book, name, budget, *pair])
    with (directory / "summary.csv").open("w", newline="") as f:
        summary = csv.writer(f)
        summary.writerow(
            [
                "table",
                "method",
                "budget",
                "percent",
                "lo95",
                "hi95",
                "wins",
                "books",
                "historical_ms_per_call",
            ]
        )
        for table, labels, budgets in [(7, MODELS, BUDGETS), (8, VARIANTS, learned.BUDGETS)]:
            head = ["Eviction rule", *(f"{b:,}" for b in budgets)]
            if table == 8:
                head.append("A6000 ms/call (historical)")
            lines = [
                r"\begin{tabular}{@{}l" + "r" * (len(head) - 1) + "@{}}",
                r"\toprule",
                " & ".join(head) + r" \\",
                r"\midrule",
            ]
            for name, label in labels.items():
                row = [label]
                cost = CALL_MS.get("distance" if name.startswith("lag") else name)
                for b in budgets:
                    value, lo, hi, wins = _cell(counts, name, b, table)
                    summary.writerow(
                        [
                            table,
                            name,
                            b,
                            value,
                            lo,
                            hi,
                            wins,
                            len(counts),
                            cost if table == 8 and cost else "",
                        ]
                    )
                    row.append(f"{value:.1f}")
                if table == 8:
                    row.append(f"{cost:.1f}" if cost else "")
                if name in ("future16", "current", "distance"):
                    lines.append(r"\midrule")
                lines.append(" & ".join(row) + r" \\")
            lines.extend([r"\bottomrule", r"\end{tabular}"])
            (directory / f"table{table}.tex").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kvmiss learned-tables", description=__doc__)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--fetch", action="store_true", help="download the PG-19 score archives")
    inputs.add_argument("--traces", type=Path, help="published traces (default: OUT/traces)")
    p.add_argument("--out", type=Path, default=Path("out"), help="output root")
    p.add_argument("--jobs", type=int, default=1, help="layers fitted in parallel")
    p.add_argument("--force", action="store_true", help="overwrite the tables")
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs must be positive")

    def run():
        directory = args.out / "learned-tables"
        files = ("counts.csv", "summary.csv", "table7.tex", "table8.tex")
        results.check_absent(*(directory / f for f in files), force=args.force)
        try:
            if args.fetch:
                source = os.environ.get("KVMISS_TRACES_FROM", "")
                reproduce.fetch("scores", Path("manifests"), source, args.out)
            counts = replay(args.traces or args.out / "traces", args.jobs)
        except ModuleNotFoundError as e:
            if e.name != "torch":
                raise
            raise ValueError("the MLP needs torch (uv run --group model-cpu)") from e
        except reproduce.Failed as e:
            raise ValueError(str(e)) from e
        write_tables(counts, directory)
        print(f"Tables 7 and 8 written to {directory}. A6000 timings are historical.")

    return cli.exit_code(run)
