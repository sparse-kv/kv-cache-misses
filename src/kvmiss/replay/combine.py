"""Do the levers stack? Replays that combine two blocks on one request.

Each combination is written as a result document of the block whose fields it has, under its own
directory of `<out>/combine`, and compared with the plain LRU of the same document: same unit,
same capacity convention, every layer at the budget.

    learned/replay/1b/<request>.json  learned eviction and prefetch x {equal, fixed split}:
                                      `learned.run` as it is (its `split` variants). Tokens,
                                      the newest token beside the budget.
    skip/replay/3/<request>.json      skipping x {equal, fixed split}: `skipping`'s rule and
                                      cache with one capacity per layer. Tokens, the newest
                                      token beside the budget. Method: the rule's name; variant
                                      `newest-extra` or `newest-extra+split`.
    pool/replay/2/<request>.json      learned eviction x {equal, fixed split, shared pool}, on
                                      pages with the newest page's slot inside the budget (the
                                      pool's unit and convention). Methods `equal`, `fixed`,
                                      `pool`; variant `default` is LRU and `linear` the learned
                                      priority. The pool that takes a priority searches all of
                                      its pages for a victim (`exact`), so it has its own LRU
                                      row: `pool` / `exact`, beside `pool` / `exact+linear`
                                      (`pool_learned`).

    pool-skip/replay/3/<request>.json skipping x {equal, fixed split, shared pool} on pages, as
                                      above: the skip rule in front of the pool's own cache
                                      (`pool_skip`). Method: the rule's name; variant `default`
                                      (equal), `split` or `pool`.

The fixed split is the one of the learned fit (`learned.fit`): fitted on the development books'
token-granular LRU miss curves, the same vector for every row that uses a split.

`table` flattens the documents under `<out>/combine` into one CSV with a line per request and row,
and `summary` pools it over requests.

    kvmiss combine --traces DIR --out out [--fit FILE] [--request ID ...]
"""

import csv
from pathlib import Path

import numpy as np

from kvmiss import accounting, cli, results, traces
from kvmiss.replay import budgets as layer_budgets
from kvmiss.replay import learned, parallel_map, skipping
from kvmiss.traces import Streams

BUDGETS = (4096, 8192)
SKIP_RULES = (skipping.FROZEN["score_rule"], "score_1of4")
SPLIT = "split"  # variant suffix of the rows whose layers have the fitted budgets
# Directory under `<out>/combine` -> the (method, variant) its rows are compared with.
BASELINE = {
    "learned": ("lru", accounting.CANONICAL),
    "skip": ("lru", skipping.VARIANT),
    "pool": ("equal", accounting.CANONICAL),
    "pool-skip": ("lru", accounting.CANONICAL),
}
LEVERS = tuple(BASELINE)
KEYS = ("lever", "books", "method", "budget", "variant")  # one cell of the summary
COLUMNS = ("lever", "books", "unit", "request", "method", "budget", "variant", "requests")
COLUMNS += ("misses", "transfers", "baseline")


def split_of(fit_file: Path, request: str, budget: int) -> list[int]:
    """The fitted per-layer budgets (tokens) for `request`: a development book gets the split
    fitted without it."""
    model = learned.read_fit(fit_file)
    fitted = model.get("split", {"budgets": {}})["budgets"]
    name = _fitted_name(model, request)
    if name not in fitted:
        raise ValueError(f"{fit_file} holds no split for {request}")
    if str(budget) not in fitted[name]:
        raise ValueError(f"{fit_file} holds no split of {budget} tokens per layer")
    return fitted[name][str(budget)]


def _check_layers(fit_file: Path, streams: Streams) -> None:
    layers = learned.read_fit(fit_file)["layers"]
    if layers != streams.layers:
        raise ValueError(f"{fit_file} is a fit of {layers} layers, the trace has {streams.layers}")


def run_skip(
    request: str,
    out_dir: Path,
    *,
    traces_dir: Path,
    fit_file: Path,
    budgets=BUDGETS,
    rules=SKIP_RULES,
    force: bool = False,
    jobs: int = 1,
) -> Path:
    """Skipping on top of the equal and the fixed split; writes a block-3 document."""
    target = results.path(Path(out_dir) / "replay", "3", request)
    results.check_absent(target, force=force)
    streams = traces.load_streams(Path(traces_dir) / request)
    _check_layers(fit_file, streams)
    rules = [skipping.Rule(), *(skipping.parse_rule(name) for name in rules)]
    rows = []
    for budget in budgets:
        slots = accounting.historical_slots(budget, unit="tokens")
        for label, capacities in (
            (skipping.VARIANT, [slots] * streams.layers),
            (f"{skipping.VARIANT}+{SPLIT}", split_of(fit_file, request, budget)),
        ):
            for rule in rules:
                counts = skipping.replay(streams, capacities, rule, jobs=jobs)
                rows.append(skipping.row(rule, budget, counts) | {"variant": label})
    doc = results.new(
        "3",
        request,
        rows,
        unit="tokens",
        trace_sha256=streams.trace_id,
        fit_sha256=results.file_sha256(fit_file),
    )
    return results.write(target, doc, force=force)


def _fitted_name(model: dict, request: str) -> str:
    """The fit a request uses: the one without it for a development book, else `all`."""
    return request if request in model["dev"] else "all"


def learned_priority(
    trace_dir: Path, fit_file: Path, jobs: int = 1, *, verify: bool = True
) -> np.ndarray:
    """The learned priority of every page at every step, float32 `[layers, steps, pages]`,
    higher = keep: minus the predicted log wait (`learned.priority`), by the fit on all
    development books, or without the request if it is one of them. `verify=False` is for a
    trace already loaded with verification."""
    model = learned.read_fit(fit_file)
    _check_layers(fit_file, traces.load_streams(Path(trace_dir), verify=verify))
    name = _fitted_name(model, Path(trace_dir).name)
    if name not in model["weights"]:
        raise ValueError(f"{fit_file} has no weights for {Path(trace_dir).name}")
    weights = np.asarray(model["weights"][name], np.float32)
    return np.stack(
        parallel_map(
            learned.layer_priority, [(str(trace_dir), k, w) for k, w in enumerate(weights)], jobs
        )
    )


def pool_learned(streams: Streams, pool, priority: np.ndarray) -> np.ndarray:
    """Learned eviction inside `pool` (a step-wise pool over the layers of `streams`,
    built without priorities). The pool ranks the pages of every layer whenever one needs room,
    and a layer's `priority` (`learned_priority`) of a step uses its Quest scores of that step:
    a layer's priorities are replaced when it is served, so an eviction ranks the layers already
    served in the step by this step and the others by the step before, never by a score not
    produced yet. The predictions are compared across layers as they are: the page with the
    longest predicted wait goes, whichever layer holds it. Returns int64 `[steps, layers, 4]`
    in pages: requests, misses, cold, and the pages held at the end of the step."""
    ever = np.zeros((streams.layers, streams.n_ids), bool)
    every = np.arange(streams.n_ids)
    out = np.zeros((streams.steps, streams.layers, 4), np.int64)
    for t in range(streams.steps):
        for layer in range(streams.layers):
            pages = streams.step(layer, t)
            pool.set_priority(layer, priority[layer, t, : streams.n_ids])
            fetched = pool.serve(t, layer, pages, streams.newest[t])
            out[t, layer, :3] = len(pages), len(fetched), np.count_nonzero(~ever[layer, fetched])
            ever[layer, fetched] = True
        out[t, :, 3] = [pool.resident(layer, every).sum() for layer in range(streams.layers)]
    return out


def run_pool(
    request: str,
    out_dir: Path,
    *,
    traces_dir: Path,
    fit_file: Path,
    budgets=BUDGETS,
    floor_tokens: int = layer_budgets.FLOOR_TOKENS,
    force: bool = False,
    jobs: int = 1,
) -> Path:
    """Learned eviction on the equal split, on the fixed split and inside the shared pool;
    writes a block-2 document (pages)."""
    import kvpool

    target = results.path(Path(out_dir) / "replay", "2", request)
    results.check_absent(target, force=force)
    trace_dir = Path(traces_dir) / request
    streams = traces.load_streams(trace_dir)
    linear = learned_priority(trace_dir, fit_file, jobs, verify=False)
    rows = []

    def add(method, variant, requests, misses, cold, **where):
        counts = {"requests": requests, "misses": misses, "cold": cold}
        counts = {name: int(np.sum(c)) for name, c in counts.items()}
        rows.append(results.row(method, budget, variant, **counts, **where))

    for budget in budgets:
        splits = {"equal": [budget] * streams.layers, "fixed": split_of(fit_file, request, budget)}
        for method, tokens in splits.items():
            lru = layer_budgets.fixed_split(streams, tokens)
            add(
                method,
                accounting.CANONICAL,
                lru.requests,
                lru.misses,
                lru.cold,
                layer_budgets=tokens,
            )
            ranked = [
                learned.prefetch_sim(
                    streams, accounting.historical_slots(tokens[k]), linear[k], layer=k
                )
                for k in range(streams.layers)
            ]
            add(method, "linear", *np.sum(ranked, axis=(0, 2))[:3], layer_budgets=tokens)
        for variant, options in ((accounting.CANONICAL, {}), ("exact", {"variant": "exact"})):
            pool = layer_budgets.shared_pool(streams, budget, floor_tokens=floor_tokens, **options)
            held = [round(float(v), 2) for v in pool.mean_occupancy(layer_budgets.WARMUP)]
            add("pool", variant, pool.requests, pool.misses, pool.cold, occupancy=held)
        record = accounting.record_bytes(streams.meta)
        pool = kvpool.Pool.from_budget(
            streams.layers, budget, floor_tokens, record, streams.page_size, streams.n_ids
        )
        counts = pool_learned(streams, pool, linear)
        held = (
            counts[layer_budgets.WARMUP :, :, 3]
            if streams.steps > layer_budgets.WARMUP
            else counts[..., 3]
        )
        held = [round(float(v), 2) for v in (held.mean(0) + 1) * streams.page_size]
        add("pool", "exact+linear", *counts[..., :3].sum((0, 1)), occupancy=held)
    doc = results.new(
        "2",
        request,
        rows,
        unit=streams.unit,
        trace_sha256=streams.trace_id,
        scores_sha256=traces.scores_id(trace_dir),
        fit_sha256=results.file_sha256(fit_file),
    )
    return results.write(target, doc, force=force)


def pool_skip(streams: Streams, pool, rule: skipping.Rule) -> np.ndarray:
    """The score skip rule of `skipping` on pages, in front of `pool` (a step-wise pool
    over the layers of `streams`). A page can be skipped when it is requested, not cached, not
    the newest page and not page 0; of those a layer skips the lowest-ranked ones at the rule's
    rate, with `skipping`'s quota. Skipped pages are not loaded. Returns int64 `[steps, layers,
    5]` in pages: requests, misses, omitted, fetched, cold."""
    mode, p, q, _ = rule.args()
    if rule.mode == "random" or rule.bonus or rule.evict:
        raise ValueError("the pool is combined with the score rule only")
    ever = np.zeros((streams.layers, streams.n_ids), bool)
    credit = np.zeros(streams.layers, np.int64)
    out = np.zeros((streams.steps, streams.layers, 5), np.int64)
    for t in range(streams.steps):
        newest = streams.newest[t]
        for layer in range(streams.layers):
            pages = streams.step(layer, t)
            absent = ~pool.resident(layer, pages) & (pages != newest)
            eligible = np.flatnonzero(absent & (pages != 0))
            k, credit[layer] = divmod(credit[layer] + p * len(eligible), q)
            keep = np.ones(len(pages), bool)
            keep[eligible[len(eligible) - k :]] = False
            fetched = pool.serve(t, layer, pages[keep], newest)
            cold = np.count_nonzero(~ever[layer, pages[absent]])
            out[t, layer] = len(pages), absent.sum(), k, len(fetched), cold
            ever[layer, fetched] = True
    return out


def run_pool_skip(
    request: str,
    out_dir: Path,
    *,
    traces_dir: Path,
    fit_file: Path,
    budgets=BUDGETS,
    rules=SKIP_RULES,
    floor_tokens: int = layer_budgets.FLOOR_TOKENS,
    force: bool = False,
    jobs: int = 1,
) -> Path:
    """Skipping on the equal split, on the fixed split and inside the shared pool; writes a
    block-3 document in pages."""
    import kvpool

    target = results.path(Path(out_dir) / "replay", "3", request)
    results.check_absent(target, force=force)
    streams = traces.load_streams(Path(traces_dir) / request)
    _check_layers(fit_file, streams)
    layers, size = streams.layers, streams.page_size
    rules = [skipping.Rule(), *(skipping.parse_rule(name) for name in rules)]
    rows = []
    for budget in budgets:
        private = {  # every slot belongs to one layer: each layer has its own LRU
            accounting.CANONICAL: [accounting.historical_slots(budget)] * layers,
            SPLIT: [accounting.historical_slots(b) for b in split_of(fit_file, request, budget)],
        }
        for variant in (*private, "pool"):
            for rule in rules:
                if variant == "pool":
                    record = accounting.record_bytes(streams.meta)
                    pool = kvpool.Pool.from_budget(
                        layers, budget, floor_tokens, record, size, streams.n_ids
                    )
                else:
                    slots = private[variant]
                    pool = kvpool.Pool(layers, sum(slots), slots, streams.n_ids)
                counts = pool_skip(streams, pool, rule).sum((0, 1)).tolist()
                names = ("requests", "misses", "omitted", "fetched", "cold")
                rows.append(
                    results.row(rule.name, budget, variant, **dict(zip(names, counts, strict=True)))
                )
    doc = results.new(
        "3",
        request,
        rows,
        unit=streams.unit,
        trace_sha256=streams.trace_id,
        fit_sha256=results.file_sha256(fit_file),
    )
    return results.write(target, doc, force=force)


def run(
    request: str,
    out_dir: Path = Path("out"),
    *,
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    fit_file: Path | None = None,
    budgets=BUDGETS,
    levers=LEVERS,
    jobs: int = 1,
) -> Path:
    """Replay the combinations `levers` for one request; returns `<out_dir>/combine`. `fit_file`
    is the learned fit with its split (default: `learned.fit_path(out_dir)`, made from the
    development traces under `traces_dir` if it does not exist)."""
    root = Path(out_dir) / "combine"
    if set(levers) - set(LEVERS):
        raise ValueError(f"levers are {LEVERS}, got {tuple(levers)}")
    if fit_file is None:
        fit_file = learned.fit_path(out_dir)
        if not fit_file.exists():
            learned.write_fit(fit_file, learned.fit(traces_dir, budgets=budgets, jobs=jobs))
    block = "1b-dev" if request in learned.read_fit(fit_file)["dev"] else "1b"
    where = dict(traces_dir=traces_dir, force=force, fit_file=fit_file, budgets=budgets, jobs=jobs)
    for lever in levers:
        if lever == "learned":
            learned.run(request, root / lever, block=block, **where)
        elif lever == "skip":
            run_skip(request, root / lever, **where)
        elif lever == "pool-skip":
            run_pool_skip(request, root / lever, **where)
        else:
            run_pool(request, root / lever, **where)
    return root


def table(root: Path, path: Path | None = None) -> list[dict]:
    """One line per request and row of every document under `root` (`COLUMNS`): `books` tells
    the held-out requests from the others, `misses` are the tokens the model waits for (fetched
    ones, where some are skipped), `transfers` the tokens copied in (with prefetched ones),
    `baseline` the misses of the plain LRU of the same document and budget. Written to `path`
    as CSV when given."""
    lines = []
    for file in sorted(Path(root).glob("*/replay/*/*.json")):
        doc = results.read(file)
        base = BASELINE[file.parents[2].name]
        waited = {
            (r["method"], r["budget"], r["variant"]): r.get("fetched", r["misses"])
            for r in doc["rows"]
        }
        for r in doc["rows"]:
            key = (r["method"], r["budget"], r["variant"])
            lines.append(
                {
                    "lever": file.parents[2].name,
                    "books": "held-out" if learned.HELD_OUT.fullmatch(doc["request"]) else "other",
                    "unit": doc["unit"],
                    "request": doc["request"],
                    **dict(zip(("method", "budget", "variant"), key, strict=True)),
                    "requests": r["requests"],
                    "misses": waited[key],
                    "transfers": r.get("transfers", waited[key]),
                    "baseline": waited[base[0], r["budget"], base[1]],
                }
            )
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(lines)
    return lines


def summary(lines: list[dict]) -> list[dict]:
    """Per cell (`KEYS`) over its requests: pooled miss rate, relative
    reduction against the baseline with its book-bootstrap interval, the requests with fewer
    misses than the baseline, and the relative change of the tokens copied."""
    cells = {}
    for line in lines:
        key = tuple(line[k] for k in KEYS)
        cells.setdefault(key, []).append(line)
    out = []
    for key, group in cells.items():
        m, b, r, x = (
            np.array([int(g[k]) for g in group])
            for k in ("misses", "baseline", "requests", "transfers")
        )
        low, high = results.bootstrap_ci(np.stack([m, b], 1), lambda s: 1 - s[0] / s[1])
        out.append(
            dict(zip(KEYS, key, strict=True))
            | {
                "unit": group[0]["unit"],
                "requests": len(group),
                "miss_rate": results.pool(m, r),
                "reduction": results.reduction(b.sum(), m.sum()),
                "ci_low": low,
                "ci_high": high,
                "wins": int((m < b).sum()),
                "transfers_change": x.sum() / b.sum() - 1,
            }
        )
    return out


def _main(args) -> None:
    requests = args.request or sorted(
        p.name for p in args.traces.iterdir() if learned.HELD_OUT.fullmatch(p.name)
    )
    if not requests:
        raise FileNotFoundError(f"no held-out traces under {args.traces}")
    for request in requests:
        root = run(
            request,
            args.out,
            traces_dir=args.traces,
            force=args.force,
            fit_file=args.fit,
            budgets=args.budgets,
            levers=args.levers,
            jobs=args.jobs,
        )
    for cell in summary(table(root, root / "table.csv")):
        print(*(f"{v:.4f}" if isinstance(v, float) else v for v in cell.values()), sep="\t")


def main(argv=None) -> int:
    p = cli.experiment_parser("kvmiss combine")
    p.add_argument("--fit", type=Path, help="the learned fit with its split (default: under --out)")
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS), metavar="TOKENS")
    p.add_argument("--levers", nargs="+", default=list(LEVERS), choices=LEVERS)
    return cli.exit_code(_main, p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
