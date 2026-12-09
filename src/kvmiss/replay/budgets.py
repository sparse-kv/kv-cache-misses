"""Block 2: per-layer budgets. Three ways to spend `budget x layers` tokens of cache:

- `equal`: every layer gets `budget` and runs LRU on it (the baseline);
- `fixed`: a split tuned in advance. Each layer's LRU miss curve is measured on the dev books
  over a grid of budgets, and an exact dynamic programme picks one grid point per layer so that
  the summed dev misses are smallest and the budgets add up. The split is then frozen;
- `pool`: one pool shared by all layers, computed by the pool dependency (`shared_pool`).

    kvmiss replay 2 --fit --request <dev ids>       curves and split -> out/replay/2/fit/
    kvmiss replay 2 --request <ids> [--split FILE]  counts -> out/replay/2/<id>.json

The default split is `SPLIT`, the one fitted on the 10 dev books, shipped with the package.

The curves are token-granular (`CURVE_UNIT`) and the three methods are then
replayed on pages.
"""

import os
from pathlib import Path

import numba
import numpy as np

from kvmiss import accounting, cli, results, traces
from kvmiss.accounting import Counts
from kvmiss.replay import parallel_map, policies
from kvmiss.traces import Streams

BUDGETS = (3072, 4096, 6144, 8192)
FLOOR_TOKENS = 2048  # every layer keeps room for one step's selection
WARMUP = 128  # steps skipped by the occupancy mean
METHODS = ("equal", "fixed", "pool")
GRID_MAX = 32768  # largest per-layer budget of the miss curves
GRID_STEP = 16
CURVE_UNIT = "tokens"
SPLIT = Path(__file__).with_name("split.json")  # the fixed split, fitted on the 10 dev books
SPLIT_SCHEMA = 1


def equal_split(
    streams: Streams,
    budget_tokens: int,
    *,
    reserve_newest: bool | None = None,
    order: str = "recency",
) -> Counts:
    """Every layer gets the same budget and runs LRU on it (the baseline)."""
    slots = accounting.historical_slots(
        budget_tokens, reserve_newest=reserve_newest, unit=streams.unit
    )
    return policies.simulate(streams, "lru", slots, order=order)


def fixed_split(
    streams: Streams,
    budget_tokens_per_layer,
    *,
    reserve_newest: bool | None = None,
    order: str = "recency",
) -> Counts:
    """Each layer runs LRU on its own budget (tokens, one per layer)."""
    slots = [
        accounting.historical_slots(int(b), reserve_newest=reserve_newest, unit=streams.unit)
        for b in budget_tokens_per_layer
    ]
    return policies.simulate(streams, "lru", slots, order=order)


def shared_pool(
    streams: Streams, budget_tokens: int, *, floor_tokens: int = FLOOR_TOKENS, **options
):
    """One pool for all layers with the bytes of `budget_tokens` per layer. Returns the pool
    simulator's result: per-step, per-layer `requests`, `misses`, `cold`, `occupancy` in pages,
    with `.totals(warmup)` in tokens and `.mean_occupancy(warmup)`. `options` go to the
    simulator."""
    import kvpool

    if streams.unit != "pages":
        raise ValueError("the shared pool replays page streams")
    return kvpool.simulate_pool(
        (list(zip(streams.ids, streams.offsets, strict=True)), streams.newest),
        budget_tokens,
        floor_tokens,
        accounting.record_bytes(streams.meta),
        streams.page_size,
        **options,
    )


def capacity_grid(
    floor: int = FLOOR_TOKENS, top: int = GRID_MAX, step: int = GRID_STEP
) -> np.ndarray:
    """The per-layer budgets a miss curve is measured at: `floor, floor + step, ..., top`."""
    if step <= 0 or top <= floor or (top - floor) % step:
        raise ValueError(f"no grid from {floor} to {top} in steps of {step}")
    return np.arange(floor, top + 1, step, dtype=np.int64)


def miss_curves(
    streams: Streams, budgets, *, reserve_newest: bool | None = None, order: str = "recency"
) -> np.ndarray:
    """LRU misses per layer at each budget, int64 `[layers, len(budgets)]`, in `streams.unit`.
    `budgets` are tokens per layer, converted with `accounting.historical_slots`."""
    out = np.empty((streams.layers, len(budgets)), np.int64)
    for j, budget in enumerate(budgets):
        slots = accounting.historical_slots(
            int(budget), reserve_newest=reserve_newest, unit=streams.unit
        )
        out[:, j] = policies.simulate(streams, "lru", slots, order=order).misses.sum(axis=0)
    return out


@numba.njit(cache=True)
def _dp(cost, slack):
    """One grid index per layer, summing to `slack`, with the least summed `cost[layer, index]`;
    among equal costs the least sum of squared indices."""
    layers, width = cost.shape
    best = np.zeros(slack + 1, np.int64)  # least cost of the layers so far, per index total
    spread = np.zeros(slack + 1, np.int64)  # and the least sum of squares at that cost
    ok = np.zeros(slack + 1, np.bool_)
    ok[0] = True
    choice = np.zeros((layers, slack + 1), np.int64)
    for layer in range(layers):
        new = np.zeros(slack + 1, np.int64)
        new_spread = np.zeros(slack + 1, np.int64)
        new_ok = np.zeros(slack + 1, np.bool_)
        for total in range(slack + 1):
            for x in range(min(width - 1, total) + 1):
                if not ok[total - x]:
                    continue
                c = best[total - x] + cost[layer, x]
                d = spread[total - x] + x * x
                if (
                    not new_ok[total]
                    or c < new[total]
                    or (c == new[total] and d < new_spread[total])
                ):
                    new[total] = c
                    new_spread[total] = d
                    new_ok[total] = True
                    choice[layer, total] = x
        best, spread, ok = new, new_spread, new_ok
    x = np.zeros(layers, np.int64)
    left = slack
    for layer in range(layers - 1, -1, -1):
        x[layer] = choice[layer, left]
        left -= x[layer]
    return x


def fit_split(curves: np.ndarray, budgets, budget_tokens: int) -> np.ndarray:
    """The per-layer budgets (tokens, int64 `[layers]`, mean `budget_tokens`) that minimise the
    summed misses of `curves` (`miss_curves` summed over dev books). Among allocations with the
    same misses, the one closest to an equal split (least squared distance) is returned.

    `budgets` is the curves' grid: ascending, evenly spaced, starting at the floor no layer goes
    below. The search is exact over that grid."""
    curves = np.asarray(curves)
    grid = np.asarray(budgets, np.int64)
    if curves.ndim != 2 or curves.shape[1] != len(grid) or curves.dtype.kind not in "iu":
        raise ValueError("curves must be integers [layers, len(budgets)]")
    steps = np.diff(grid)
    if len(grid) < 2 or steps[0] <= 0 or np.any(steps != steps[0]):
        raise ValueError("budgets must be an ascending, evenly spaced grid")
    layers = len(curves)
    spare = layers * (int(budget_tokens) - int(grid[0]))
    if spare < 0 or spare % steps[0]:
        raise ValueError(
            f"a mean of {budget_tokens} tokens over {layers} layers is not on the grid "
            f"(floor {grid[0]}, step {steps[0]})"
        )
    slack = spare // int(steps[0])
    if slack > layers * (len(grid) - 1):
        raise ValueError(f"the grid ends at {grid[-1]} tokens, below a mean of {budget_tokens}")
    return grid[_dp(np.ascontiguousarray(curves, np.int64), slack)]


def _check_split(doc, source) -> dict[int, list[int]]:
    if not isinstance(doc, dict) or doc.get("schema") != SPLIT_SCHEMA:
        raise ValueError(f"{source}: not a schema-{SPLIT_SCHEMA} split file")
    out = {}
    for budget, vector in doc.get("layer_budgets", {}).items():
        if (
            not isinstance(vector, list)
            or not vector
            or any(type(v) is not int or v <= 0 or v % traces.PAGE_SIZE for v in vector)
            or sum(vector) != int(budget) * len(vector)
        ):
            raise ValueError(
                f"{source}: budget {budget} is not a split of {budget} tokens per layer"
            )
        out[int(budget)] = vector
    if not out:
        raise ValueError(f"{source}: no layer budgets")
    return out


def write_split(
    path: Path, layer_budgets: dict, *, grid, requests: dict, force: bool = False
) -> Path:
    """Write a split file: `layer_budgets[budget]` are tokens per layer, `grid` the curves' grid
    and `requests` the dev requests it was fitted on, each with its trace id."""
    vectors = {str(b): np.asarray(vector) for b, vector in layer_budgets.items()}
    if any(v.dtype.kind not in "iu" for v in vectors.values()):
        raise ValueError("layer budgets are whole tokens")
    doc = {
        "schema": SPLIT_SCHEMA,
        "unit": CURVE_UNIT,
        "floor": int(grid[0]),
        "step": int(grid[1] - grid[0]),
        "max": int(grid[-1]),
        "requests": dict(requests),
        "layer_budgets": {b: v.tolist() for b, v in vectors.items()},
    }
    _check_split(doc, path)
    return results.write_json(path, doc, force=force)


def read_split(path: Path) -> dict[int, list[int]]:
    """The fixed split of a split file: budget -> tokens per layer. Every vector holds positive
    multiples of the page size with the budget as their mean."""
    return _check_split(results.read_json(path), path)


def layer_curve(task) -> np.ndarray:
    """LRU misses of one layer of a trace verified once already at every budget of `grid`,
    int64 `[grid]`: `task` is `(trace directory, layer, grid)`."""
    trace_dir, layer, grid = task
    streams = traces.load_streams(trace_dir, verify=False).tokens([layer])
    return miss_curves(streams, grid)[0]


def request_curves(
    request: str,
    out_dir: Path = Path("out"),
    *,
    block: str = "2",
    traces_dir: Path = Path("out/traces"),
    grid=None,
    jobs: int = 1,
    force: bool = False,
) -> Path:
    """Measure one request's token-granular miss curves on `grid` (default `capacity_grid()`)
    and write `out_dir/replay/<block>/fit/<request>.npz` (`budgets`, `misses [layers, grid]`,
    `unit`, `trace`); returns that path. A file already there for the same trace and grid is
    kept, so an interrupted fit resumes."""
    grid = capacity_grid() if grid is None else np.asarray(grid, np.int64)
    path = results.path(Path(out_dir) / "replay", block, request).parent / "fit" / f"{request}.npz"
    trace_dir = Path(traces_dir) / request
    streams = traces.load_streams(trace_dir)
    if path.exists() and not force:
        with np.load(path) as z:
            if str(z["trace"]) == streams.trace_id and np.array_equal(z["budgets"], grid):
                return path
        raise FileExistsError(f"{path} holds other curves (use --force to overwrite)")
    work = [(trace_dir, layer, grid) for layer in range(streams.layers)]
    misses = np.stack(parallel_map(layer_curve, work, jobs))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as f:
        np.savez_compressed(
            f,
            budgets=grid,
            misses=misses,
            unit=np.str_(CURVE_UNIT),
            trace=np.str_(streams.trace_id),
        )
    os.replace(partial, path)
    return path


def fit(
    requests,
    out_dir: Path = Path("out"),
    *,
    block: str = "2",
    traces_dir: Path = Path("out/traces"),
    budgets=BUDGETS,
    grid=None,
    jobs: int = 1,
    force: bool = False,
) -> Path:
    """Fit the fixed split on the dev `requests`: sum their miss curves, solve each budget and
    write `out_dir/replay/<block>/fit/split.json`; returns that path."""
    grid = capacity_grid() if grid is None else np.asarray(grid, np.int64)
    total, ids = 0, {}
    for request in requests:
        curves = request_curves(
            request, out_dir, block=block, traces_dir=traces_dir, grid=grid, jobs=jobs, force=force
        )
        with np.load(curves) as z:
            total = total + z["misses"]
            ids[request] = str(z["trace"])
    split = {int(b): fit_split(total, grid, int(b)) for b in budgets}
    path = results.path(Path(out_dir) / "replay", block, "split").parent / "fit" / "split.json"
    return write_split(path, split, grid=grid, requests=ids, force=force)


def run(
    request: str,
    out_dir: Path = Path("out"),
    *,
    block: str = "2",
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    split: Path = SPLIT,
    budgets=BUDGETS,
    variants: bool = False,
) -> Path:
    """Replay one request and write `out_dir/replay/<block>/<request>.json`; returns that path.

    Per budget: `equal` and `fixed` (the vector of the `split` file) with their `layer_budgets`,
    and `pool` with its mean `occupancy`. `variants` adds the equal split under the other three
    LRU accountings (`accounting.variant`)."""
    path = results.path(Path(out_dir) / "replay", block, request)
    results.check_absent(path, force=force)
    fitted = read_split(split)
    streams = traces.load_streams(Path(traces_dir) / request)
    rows = []
    for budget in (int(b) for b in budgets):
        if budget not in fitted or len(fitted[budget]) != streams.layers:
            raise ValueError(f"{split}: no split of {budget} tokens over {streams.layers} layers")
        even = [budget] * streams.layers
        for reserve in (True, False) if variants else (True,):
            for order in accounting.ORDERS if variants else ("recency",):
                label = accounting.variant(reserve_newest=reserve, order=order)
                counts = equal_split(streams, budget, reserve_newest=reserve, order=order)
                rows.append(
                    results.row("equal", budget, label, **results.sums(counts), layer_budgets=even)
                )
        counts = fixed_split(streams, fitted[budget])
        fixed = results.sums(counts) | {"layer_budgets": fitted[budget]}
        rows.append(results.row("fixed", budget, accounting.CANONICAL, **fixed))
        pool = shared_pool(streams, budget)
        occupancy = [round(float(v), 2) for v in pool.mean_occupancy(WARMUP)]
        pooled = results.sums(pool) | {"occupancy": occupancy}
        rows.append(results.row("pool", budget, accounting.CANONICAL, **pooled))
    doc = results.new(
        block,
        request,
        rows,
        unit=streams.unit,
        trace_sha256=streams.trace_id,
        fit_sha256=results.file_sha256(split),
    )
    return results.write(path, doc, force=force)


def _replay(work) -> Path:
    request, options = work
    return run(request, **options)


def _main(args) -> None:
    where = dict(out_dir=args.out, block=args.block, traces_dir=args.traces, force=args.force)
    if args.fit:
        grid = capacity_grid(FLOOR_TOKENS, args.grid_max, args.grid_step)
        print(fit(args.request, budgets=args.budgets, grid=grid, jobs=args.jobs, **where))
        return
    options = where | dict(split=args.split, budgets=args.budgets, variants=args.variants)
    for path in parallel_map(_replay, [(request, options) for request in args.request], args.jobs):
        print(path)


def main(argv=None) -> int:
    p = cli.experiment_parser("kvmiss replay", ("2", "2-newdomain"))
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS), metavar="TOKENS")
    p.add_argument("--split", type=Path, default=SPLIT, help="the fixed split to replay")
    p.add_argument(
        "--variants", action="store_true", help="add the equal split under every LRU accounting"
    )
    p.add_argument(
        "--fit",
        action="store_true",
        help="fit the fixed split on the given dev requests instead of replaying them",
    )
    p.add_argument("--grid-max", type=int, default=GRID_MAX, help="with --fit: largest budget")
    p.add_argument("--grid-step", type=int, default=GRID_STEP, help="with --fit: grid step")
    args = p.parse_args(argv)
    if not args.request:
        p.error("--request is required")
    return cli.exit_code(_main, args)
