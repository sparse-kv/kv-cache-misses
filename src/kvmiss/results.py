"""Result files: one JSON per block and request.

    out/replay/<block>/<request>.json   what a replay writes
    out/replay/<block>/<request>.npz    optional sidecar: the per-step, per-layer counts behind
                                        the rows (`write_arrays`, `read_arrays`)
    out/replay/<block>/fit/             fits, as JSON or NPZ (never pickle)

    {"schema": 1, "block": "1a", "request": "pg19-test-00", "unit": "pages",
     "trace_sha256": "<Streams.trace_id>", "code_version": "0.1.0",
     "rows": [{"method": "lru", "budget": 4096, "variant": "default",
               "requests": 0, "misses": 0, "cold": 0}]}

A row is identified by `(method, budget, variant)`. `budget` is tokens per layer. `requests`,
`misses`, `cold` are totals over steps and layers in the file's `unit` (per-layer `occupancy`
and `layer_budgets` are always tokens); `variant` is `accounting.variant(...)` or a block's own
label. Fields per block are listed in `FIELDS`; `validate` holds the rules between them.

Optional file hashes: `scores_sha256` (`traces.scores_id`, for results that read Quest scores),
`fit_sha256` and `arrays_sha256` (the sidecar, set by `write_arrays`).

Pooling over books (`pool`, `reduction`, `bootstrap_ci`): every rate is a ratio of sums over
books, never a mean of per-book ratios.

The sidecar is one `numpy.savez_compressed` file without pickled objects:

    schema      int64 `[]`      `ARRAYS_SCHEMA`
    block       str `[]`        the document's block
    request     str `[]`        the document's request
    unit        str `[]`        the document's unit; every count below is in it
    trace       str `[]`        the document's `trace_sha256`
    method      str `[R]`       the keys of the R document rows the arrays cover, in the
    budget      int64 `[R]`     order of the count arrays' first axis; each key is a row of
    variant     str `[R]`       the document, once
    layers      int64 `[L]`     the trace's layer index of each column, ascending
    <count>     int32 `[R, T, L]`  one array per name in `ARRAY_COUNTS[block]`, at least the
                                required ones: decode step by layer, all T steps of the trace,
                                no warm-up removed
    capacity    int64 `[R, L]`  optional: the historical slots each layer had, in `unit`
    settings    str `[]`        a JSON object: whatever else a reader needs to reuse the
                                counts (policy settings, `timing` for step-time simulations
                                with the keys of `TIMING`); `{}` when there is nothing

A count array summed over steps and layers equals that row's field in the document, and the
document's `arrays_sha256` is the SHA-256 of the sidecar file: `read_arrays` checks both.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

import kvmiss
from kvmiss.traces import sha256 as file_sha256  # the document hashes' name

SCHEMA = 1
BLOCKS = ("1a", "1b", "1b-dev", "2", "2-newdomain", "3", "3-model", "4", "4-heldout")
UNITS = ("pages", "tokens")
KEY = {"method": str, "budget": int, "variant": str}
COUNTS = {"requests": int, "misses": int, "cold": int}
# 1b: `misses` are demand misses (requested and absent); `prefetched` ids
# were loaded without being requested; `transfers = misses + prefetched`. `compulsory` is the
# number of distinct historical ids the trace requests (`accounting.cold_ids`, the same for
# every policy): a prefetch can load an id before its first request, so `cold`, the misses on
# ids never loaded before, can be anything up to `compulsory`, and `misses` can be below it.
# Without prefetching `cold = compulsory`.
PREFETCH = {"prefetched": int, "transfers": int, "compulsory": int}
# 3: of the `misses`, `omitted` were skipped and `fetched` loaded (`misses = omitted + fetched`).
SKIP = {"omitted": int, "fetched": int}
SKIP_DETAIL = {
    "first_fetches": int,
    "eligible_pages": int,
    "omitted_pages": int,
    "miss_newest_page": int,
    "miss_page0": int,
    "miss_partial": int,
    "miss_eligible": int,
    "omitted_never_fetched": int,
}
# Block 2 rows say where their memory was, per layer and in tokens, with at least one of:
# `layer_budgets`, what a static split gives each layer (`[budget] * layers` for the equal
# split; at most `budget * layers` in total), and `occupancy`, the mean tokens a layer held
# after the warm-up, newest page included, rounded to 2 decimals per request (the shared pool;
# at most `budget * layers` in total). Every row of a file has the same number of layers.
LAYERS = {"occupancy": [float], "layer_budgets": [int]}
# block -> (required fields, optional fields) beyond KEY
FIELDS = {
    "1a": (COUNTS, {}),
    "1b": (COUNTS | PREFETCH, {}),
    "1b-dev": (COUNTS | PREFETCH, {}),
    "2": (COUNTS, LAYERS),
    "2-newdomain": (COUNTS, LAYERS),
    "3": (COUNTS | SKIP, SKIP_DETAIL),
    # nll_sum: summed next-token negative log-likelihood (nats) over `steps` decode steps
    "3-model": (
        COUNTS | SKIP | {"nll_sum": float, "steps": int},
        SKIP_DETAIL | {"top1_agree": int, "kl_sum": float},
    ),
    # 4: as 3-model; top1_agree: steps whose greedy token is the reference, swapped_pages:
    # selected pages that the sticky bonus put in place of Quest's own (summed over steps and
    # layers; Quest selects quest_budget / 16 - 1 = 127 earlier pages per layer and step)
    "4": (
        COUNTS | SKIP | {"nll_sum": float, "steps": int, "top1_agree": int, "swapped_pages": int},
        SKIP_DETAIL,
    ),
}
FIELDS["4-heldout"] = FIELDS["4"]  # its frozen arms on the held-out books
HASHES = ("trace_sha256", "scores_sha256", "fit_sha256", "arrays_sha256")

ARRAYS_SCHEMA = 1
# block -> (count arrays a sidecar must hold, further ones it may hold)
ARRAY_COUNTS = {
    "1a": (("requests", "misses"), ("cold",)),
    "1b": (("requests", "misses", "prefetched"), ("cold",)),
    "1b-dev": (("requests", "misses", "prefetched"), ("cold",)),
    "2": (("requests", "misses"), ("cold",)),
    "2-newdomain": (("requests", "misses"), ("cold",)),
    "3": (("requests", "misses", "omitted", "fetched"), ("cold",)),
    "3-model": (("requests", "misses", "omitted", "fetched"), ("cold",)),
    "4": (("requests", "misses", "omitted", "fetched"), ("cold",)),
    "4-heldout": (("requests", "misses", "omitted", "fetched"), ("cold",)),
}
# `settings["timing"]` of a step-time simulation: seconds of compute per decode step, fixed
# overhead per gathered copy, copy bandwidth, the request counts simulated, the policy's cost
# per call at each of them, and the steps skipped as warm-up.
TIMING = ("compute_ms", "overhead_us", "bandwidth_gbs", "batches", "cost_ms", "warmup")


def path(root: Path, block: str, request: str) -> Path:
    if block not in BLOCKS:
        raise ValueError(f"unknown block {block!r}; known: {BLOCKS}")
    return Path(root) / block / f"{request}.json"


def arrays_path(result_path: Path) -> Path:
    """The sidecar beside a result file."""
    return Path(result_path).with_suffix(".npz")


def row(method: str, budget: int, variant: str, **fields) -> dict:
    """A result row: its key `(method, budget, variant)`, then `fields` in the order given."""
    return {"method": method, "budget": budget, "variant": variant} | fields


def sums(counts) -> dict:
    """`requests`, `misses` and `cold` of `counts` (`accounting.Counts` or a pool's result), each
    summed over steps and layers in its own unit."""
    return {name: int(np.sum(getattr(counts, name))) for name in ("requests", "misses", "cold")}


def new(block: str, request: str, rows: list[dict], *, unit: str, **hashes: str) -> dict:
    """A validated result document. `hashes` are any of `HASHES`, `trace_sha256` among them."""
    doc = {"schema": SCHEMA, "block": block, "request": request, "unit": unit}
    doc |= {k: hashes.pop(k) for k in HASHES if hashes.get(k)}
    if hashes:
        raise ValueError(f"unknown hashes {sorted(hashes)}; known: {HASHES}")
    doc |= {"code_version": kvmiss.__version__, "rows": rows}
    validate(doc)
    return doc


def _is(value, kind) -> bool:
    if isinstance(kind, list):
        return isinstance(value, list) and bool(value) and all(_is(v, kind[0]) for v in value)
    if kind is float:
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        )
    if kind is int:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0
    return isinstance(value, kind)


def _sha(value) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def validate(doc: dict) -> None:
    """`ValueError` unless `doc` follows the schema."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"not a schema-{SCHEMA} result file")
    block = doc.get("block")
    if block not in BLOCKS:
        raise ValueError(f"unknown block {block!r}")
    allowed = {"schema", "block", "request", "unit", *HASHES, "code_version", "rows"}
    if set(doc) - allowed:
        raise ValueError(f"unknown top-level fields {sorted(set(doc) - allowed)}")
    if not isinstance(doc.get("request"), str) or not isinstance(doc.get("code_version"), str):
        raise ValueError("request and code_version must be strings")
    if doc.get("unit") not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    if any(not _sha(doc[k]) for k in HASHES if k in doc):
        raise ValueError(f"{HASHES} must be 64 hex digits")
    if "trace_sha256" not in doc:
        raise ValueError("need trace_sha256 (the trace's id)")
    required, optional = FIELDS[block]
    required, known = KEY | required, KEY | required | optional
    rows = doc.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    keys = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) - set(known) or set(required) - set(row):
            raise ValueError(
                f"block {block} rows need {sorted(required)} and allow {sorted(optional)}: {row}"
            )
        for name, value in row.items():
            if not _is(value, known[name]):
                raise ValueError(f"{name}={value!r} is not a valid {known[name]}")
        key = tuple(row[k] for k in KEY)
        if key in keys:
            raise ValueError(f"duplicate row {key}")
        keys.add(key)
        if not row["cold"] <= row["misses"] <= row["requests"]:
            raise ValueError(f"need cold <= misses <= requests: {row}")
        if "transfers" in row:
            _check_prefetch(row)
        if "omitted" in row and row["misses"] != row["omitted"] + row["fetched"]:
            raise ValueError(f"need misses = omitted + fetched: {row}")
        if block in ("2", "2-newdomain"):
            _check_layers(row, rows[0])


def _check_prefetch(row: dict) -> None:
    if row["transfers"] != row["misses"] + row["prefetched"]:
        raise ValueError(f"need transfers = misses + prefetched: {row}")
    if not row["cold"] <= row["compulsory"] <= row["requests"]:
        raise ValueError(f"need cold <= compulsory <= requests: {row}")
    if not row["prefetched"] and row["cold"] != row["compulsory"]:
        raise ValueError(f"without prefetching every compulsory id is a cold miss: {row}")


def _check_layers(row: dict, first: dict) -> None:
    given = [row[name] for name in LAYERS if name in row]
    if not given:
        raise ValueError(f"block 2 rows need layer_budgets or occupancy: {row}")
    layers = len(next(first[name] for name in LAYERS if name in first))
    if any(len(values) != layers for values in given):
        raise ValueError(f"every row needs one value per layer ({layers}): {row}")
    if any(min(values) < 0 for values in given):
        raise ValueError(f"layers hold a non-negative number of tokens: {row}")
    if any(sum(values) > row["budget"] * layers + 0.01 * layers for values in given):
        raise ValueError(f"layers hold more than budget x layers tokens: {row}")


def check_absent(*paths: Path, force: bool = False) -> None:
    """`FileExistsError` if one of `paths` exists, unless `force`: checked before a long run."""
    for path in paths:
        if not force and Path(path).exists():
            raise FileExistsError(f"{path} exists (use --force to overwrite)")


def write_json(path: Path, doc: dict, *, force: bool = False) -> Path:
    """Write a JSON document (a result, a fit, a split); `FileExistsError` unless `force`."""
    path = Path(path)
    check_absent(path, force=force)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return path


def read_json(path: Path) -> dict:
    """A JSON document; `ValueError` if it does not parse."""
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: {e}") from e


def write(path: Path, doc: dict, *, force: bool = False) -> Path:
    """Write a result file; `FileExistsError` unless `force`."""
    validate(doc)
    return write_json(path, doc, force=force)


def read(path: Path) -> dict:
    doc = read_json(path)
    validate(doc)
    return doc


def _check_arrays(doc: dict, a: dict) -> None:
    """`ValueError` unless the sidecar content `a` (as `read_arrays` returns it) fits `doc`."""
    block = doc["block"]
    required, optional = ARRAY_COUNTS[block]
    counts, rows, layers = a["counts"], a["rows"], a["layers"]
    if set(required) - set(counts) or set(counts) - set(required) - set(optional):
        raise ValueError(f"block {block} sidecars need {required} and allow {optional}")
    known = {tuple(row[k] for k in KEY): row for row in doc["rows"]}
    if not rows or len(set(rows)) != len(rows) or set(rows) - set(known):
        raise ValueError("sidecar rows must be distinct rows of the document")
    if layers.ndim != 1 or not len(layers) or (np.diff(layers) <= 0).any() or layers[0] < 0:
        raise ValueError("layers must be ascending layer indices")
    shape = next(iter(counts.values())).shape
    if len(shape) != 3 or shape[0] != len(rows) or shape[2] != len(layers) or not shape[1]:
        raise ValueError(f"counts must be [rows, steps, layers], got {shape}")
    for name, array in counts.items():
        if array.dtype != np.int32 or array.shape != shape or (array < 0).any():
            raise ValueError(f"{name} must be non-negative int32 {shape}")
        for key, total in zip(rows, array.sum((1, 2), dtype=np.int64).tolist(), strict=True):
            if total != known[key][name]:
                raise ValueError(
                    f"{key} {name}: sidecar sums to {total}, row says {known[key][name]}"
                )
    capacity = a["capacity"]
    if capacity is not None and (
        capacity.dtype != np.int64 or capacity.shape != (shape[0], shape[2]) or (capacity < 0).any()
    ):
        raise ValueError(f"capacity must be non-negative int64 {(shape[0], shape[2])}")
    settings = a["settings"]
    if not isinstance(settings, dict):
        raise ValueError("settings must be a JSON object")
    if "timing" in settings and (
        not isinstance(settings["timing"], dict) or set(settings["timing"]) != set(TIMING)
    ):
        raise ValueError(f"settings.timing needs exactly {TIMING}")


def write_arrays(
    path: Path,
    doc: dict,
    counts: dict[str, np.ndarray],
    *,
    rows: list[tuple[str, int, str]],
    layers,
    capacity=None,
    settings: dict | None = None,
    force: bool = False,
) -> dict:
    """Write the sidecar of the result file `path` and return `doc` with its `arrays_sha256`;
    write that document with `write`. `counts[name]` is `[len(rows), steps, len(layers)]` and
    `rows` are `(method, budget, variant)` keys of `doc`. `FileExistsError` unless `force`."""
    validate(doc)
    content = {
        "rows": [tuple(key) for key in rows],
        "layers": np.asarray(layers, np.int64),
        "counts": {name: np.asarray(array) for name, array in counts.items()},
        "capacity": None if capacity is None else np.asarray(capacity, np.int64),
        "settings": settings or {},
    }
    for name, array in content["counts"].items():
        if array.dtype.kind not in "iu" or (array.size and array.max() > np.iinfo(np.int32).max):
            raise ValueError(f"{name} must hold integers that fit int32")
        content["counts"][name] = array.astype(np.int32)
    _check_arrays(doc, content)
    target = arrays_path(path)
    check_absent(target, force=force)
    target.parent.mkdir(parents=True, exist_ok=True)
    stored = {
        "schema": np.int64(ARRAYS_SCHEMA),
        "block": np.str_(doc["block"]),
        "request": np.str_(doc["request"]),
        "unit": np.str_(doc["unit"]),
        "trace": np.str_(doc["trace_sha256"]),
        "method": np.array([key[0] for key in content["rows"]], np.str_),
        "budget": np.array([key[1] for key in content["rows"]], np.int64),
        "variant": np.array([key[2] for key in content["rows"]], np.str_),
        "layers": content["layers"],
        "settings": np.str_(json.dumps(content["settings"], sort_keys=True)),
        **content["counts"],
    }
    if content["capacity"] is not None:
        stored["capacity"] = content["capacity"]
    with open(target, "wb") as f:
        np.savez_compressed(f, **stored)
    return _with_hash(doc, file_sha256(target))


def _with_hash(doc: dict, digest: str) -> dict:
    hashes = {k: doc[k] for k in HASHES if k in doc} | {"arrays_sha256": digest}
    out = new(doc["block"], doc["request"], doc["rows"], unit=doc["unit"], **hashes)
    return out | {"code_version": doc["code_version"]}


def read_arrays(path: Path, doc: dict) -> dict:
    """The sidecar of the result file `path`, checked against its document `doc`:
    `{"rows": [(method, budget, variant)], "layers": int64 [L], "counts": {name: int32
    [R, T, L]}, "capacity": int64 [R, L] or None, "settings": dict}`. `ValueError` if the file
    is not the one `doc["arrays_sha256"]` names, or its content does not fit `doc`."""
    validate(doc)
    target = arrays_path(path)
    if "arrays_sha256" not in doc:
        raise ValueError(f"{path}: the document names no sidecar")
    if not target.is_file() or file_sha256(target) != doc["arrays_sha256"]:
        raise ValueError(f"{target} is not the sidecar the document names (arrays_sha256)")
    try:
        with np.load(target, allow_pickle=False) as z:
            stored = {name: z[name] for name in z.files}
    except (OSError, ValueError) as e:
        raise ValueError(f"{target}: {e}") from e
    fixed = {"schema", "block", "request", "unit", "trace", "method", "budget", "variant"}
    fixed |= {"layers", "settings"}
    if fixed - set(stored) or int(stored["schema"]) != ARRAYS_SCHEMA:
        raise ValueError(f"{target}: not a schema-{ARRAYS_SCHEMA} sidecar")
    head = (
        doc["block"],
        doc["request"],
        doc["unit"],
        doc["trace_sha256"],
    )
    if tuple(str(stored[k]) for k in ("block", "request", "unit", "trace")) != head:
        raise ValueError(f"{target}: written for another document")
    try:
        settings = json.loads(str(stored["settings"]))
    except json.JSONDecodeError as e:
        raise ValueError(f"{target}: settings: {e}") from e
    if stored["budget"].dtype != np.int64 or stored["layers"].dtype != np.int64:
        raise ValueError(f"{target}: budget and layers must be int64")
    content = {
        "rows": list(
            zip(
                stored["method"].tolist(),
                stored["budget"].tolist(),
                stored["variant"].tolist(),
                strict=True,
            )
        ),
        "layers": stored["layers"],
        "counts": {k: v for k, v in stored.items() if k not in fixed | {"capacity"}},
        "capacity": stored.get("capacity"),
        "settings": settings,
    }
    _check_arrays(doc, content)
    return content


# ---- pooling over books --------------------------------------------------------------------------


def pool(misses, requests) -> float:
    """Pooled miss rate: total misses over total requests (one entry per book)."""
    total = int(np.sum(requests))
    if total <= 0:
        raise ValueError("no requests to pool")
    return int(np.sum(misses)) / total


def reduction(baseline: float, value: float) -> float:
    """Relative reduction `1 - value / baseline` (0.1 = 10% fewer)."""
    if baseline <= 0:
        raise ValueError("baseline must be positive")
    return 1.0 - value / baseline


def bootstrap_ci(
    per_book,
    statistic: Callable[[np.ndarray], float],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of `statistic` over books resampled with replacement.

    `per_book` is `[books, k]` (or `[books]`): the k per-book sums the statistic is built from,
    e.g. misses and baseline misses. `statistic` gets their sums over one resample, `[k]`, so a
    ratio stays a ratio of sums and paired quantities stay paired.
    """
    x = np.asarray(per_book, np.float64)
    x = x[:, None] if x.ndim == 1 else x
    n = len(x)
    if n == 0:
        raise ValueError("no books")
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    values = np.array([statistic(s) for s in x[draws].sum(axis=1)])
    lo, hi = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
