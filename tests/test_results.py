"""Result documents and their sidecars: the schema and the fields of each block."""

import json

import numpy as np
import pytest
from conftest import MINI_ID, make_streams

from kvmiss import accounting, results
from kvmiss.replay import budgets, policies


def _doc(**changes):
    row = {
        "method": "lru",
        "budget": 4096,
        "variant": "default",
        "requests": 8192,
        "misses": 577,
        "cold": 523,
    }
    return results.new(
        "1a", "pg19-dev-00-mini", [row | changes], unit="pages", trace_sha256=MINI_ID
    )


def test_result_file_round_trip(tmp_path, mini):
    counts = budgets.equal_split(mini, 4096)
    r, m, c = (int(a.sum()) for a in (counts.requests, counts.misses, counts.cold))
    doc = _doc(requests=r, misses=m, cold=c)
    assert list(doc) == [
        "schema",
        "block",
        "request",
        "unit",
        "trace_sha256",
        "code_version",
        "rows",
    ]
    path = results.write(results.path(tmp_path, "1a", "pg19-dev-00-mini"), doc)
    assert path == tmp_path / "1a" / "pg19-dev-00-mini.json" and results.read(path) == doc
    with pytest.raises(FileExistsError):
        results.write(path, doc)
    results.write(path, doc, force=True)


def test_schema_is_strict():
    blocks = ("1a", "1b", "1b-dev", "2", "2-newdomain", "3", "3-model", "4", "4-heldout")
    assert results.BLOCKS == blocks
    for bad in (
        {"misses": 9000},  # more misses than requests
        {"cold": 600},  # more cold misses than misses
        {"misses": 5.0},  # counts are integers
        {"budget": "4096"},
        {"surprise": 1},  # unknown field
    ):
        with pytest.raises(ValueError):
            _doc(**bad)
    doc = _doc()
    for broken in (
        doc | {"rows": doc["rows"] * 2},  # duplicate (method, budget, variant)
        doc | {"rows": []},
        doc | {"block": "5"},
        doc | {"unit": "bytes"},
        doc | {"trace_sha256": "abc"},
        doc | {"extra": 1},
        {k: v for k, v in doc.items() if k != "trace_sha256"},
    ):
        with pytest.raises(ValueError):
            results.validate(broken)


COUNTS = {
    "method": "m",
    "budget": 4096,
    "variant": "default",
    "requests": 10,
    "misses": 4,
    "cold": 1,
}
BLOCK_ROWS = {
    "1b": COUNTS | {"prefetched": 3, "transfers": 7, "compulsory": 2},
    "2": COUNTS | {"occupancy": [2849.5, 4185.5]},
    "3": COUNTS | {"omitted": 1, "fetched": 3, "first_fetches": 1},
    "3-model": COUNTS | {"omitted": 1, "fetched": 3, "nll_sum": 2101.25, "steps": 1024},
    "4": COUNTS
    | {"omitted": 0, "fetched": 4, "nll_sum": 2101.25, "steps": 1024}
    | {"top1_agree": 1000, "swapped_pages": 52},
}
BLOCK_ROWS["4-heldout"] = BLOCK_ROWS["4"]


def _block(block, row, **hashes):
    trace = {} if hashes else {"trace_sha256": MINI_ID}
    return results.new(block, "r", [row], unit="tokens", **trace, **hashes)


def test_block_fields():
    for block, row in BLOCK_ROWS.items():
        _block(block, row)
        with pytest.raises(ValueError):  # another block's fields
            _block("1a", row | COUNTS)
        for name in results.FIELDS[block][0]:  # every required field is required
            with pytest.raises(ValueError):
                _block(block, {k: v for k, v in row.items() if k != name})
    # misses = omitted + fetched
    with pytest.raises(ValueError):
        _block("3", COUNTS | {"omitted": 2, "fetched": 3})
    with pytest.raises(ValueError):  # every document names its trace
        _block("3", BLOCK_ROWS["3"], fit_sha256=MINI_ID)
    hashes = {"trace_sha256": MINI_ID, "scores_sha256": MINI_ID, "fit_sha256": MINI_ID}
    assert set(hashes) <= set(_block("1b", BLOCK_ROWS["1b"], **hashes))
    with pytest.raises(ValueError):
        _block("1b", BLOCK_ROWS["1b"], model_sha256=MINI_ID, **hashes)


def test_prefetch_rows_count_compulsory_ids_apart_from_cold_misses():
    # Two steps, each requesting 16 earlier tokens and the newest one; the policy prefetches
    # the second step's tokens after the first. The trace has 32 compulsory ids (every policy
    # must load them at some point) but only 16 demand misses, all of them cold.
    s = make_streams([[list(range(16)), list(range(16, 32))]], prompt_len=1000)
    compulsory = int(accounting.cold_ids(s).sum())
    assert (compulsory, int(policies.simulate(s, "lru", 32).cold.sum())) == (32, 32)
    row = {"method": "linear", "budget": 32, "variant": "k1", "requests": 34, "misses": 16}
    row |= {"cold": 16, "prefetched": 16, "transfers": 32, "compulsory": compulsory}
    _block("1b", row)
    # More never-loaded ids than demand misses is valid.
    _block("1b", row | {"requests": 40, "misses": 17, "cold": 9, "transfers": 33, "compulsory": 33})
    for bad in (
        {"transfers": 31},  # transfers = misses + prefetched
        {"cold": 17},  # cold <= misses
        {"compulsory": 15},  # cold <= compulsory
        {"compulsory": 35},  # compulsory <= requests
        {"prefetched": 0, "transfers": 16, "compulsory": 32},  # no prefetch: cold = compulsory
    ):
        with pytest.raises(ValueError):
            _block("1b", row | bad)
    _block("1b", row | {"prefetched": 0, "transfers": 16, "compulsory": 16})  # a demand-only row


def test_block_2_rows_say_where_the_memory_was():
    split = COUNTS | {"method": "fit", "layer_budgets": [2784, 5408]}
    equal = COUNTS | {"method": "equal", "layer_budgets": [4096, 4096]}
    pool = COUNTS | {"method": "pool", "occupancy": [2849.5, 4185.5]}
    for block in ("2", "2-newdomain"):
        doc = results.new(block, "r", [equal, split, pool], unit="pages", trace_sha256=MINI_ID)
        assert [set(r) & set(results.LAYERS) for r in doc["rows"]] == [
            {"layer_budgets"},
            {"layer_budgets"},
            {"occupancy"},
        ]
        for bad in (
            COUNTS,  # neither layer_budgets nor occupancy
            COUNTS | {"layer_budgets": []},
            COUNTS | {"layer_budgets": [4096, 4112]},  # more than budget x layers
            COUNTS | {"occupancy": [4096.0, 4200.0]},
            COUNTS | {"occupancy": [2849.5, -1.0]},
        ):
            with pytest.raises(ValueError):
                _block(block, bad)
        with pytest.raises(ValueError):  # every row has one value per layer
            rows = [equal, pool | {"occupancy": [2849.5, 4185.5, 100.0]}]
            results.new(block, "r", rows, unit="pages", trace_sha256=MINI_ID)


def _sidecar_example(mini):
    s = mini.tokens()
    keys = [("lru", 3072, "default"), ("lru", 4096, "default")]
    counts = [policies.simulate(s, "lru", budget) for _, budget, _ in keys]
    arrays = {n: np.stack([getattr(c, n) for c in counts]) for n in ("requests", "misses", "cold")}
    arrays["prefetched"] = np.zeros_like(arrays["misses"])
    rows = [
        {"method": m, "budget": b, "variant": v}
        | {n: int(arrays[n][i].sum()) for n in ("requests", "misses", "cold", "prefetched")}
        | {"transfers": int(arrays["misses"][i].sum()), "compulsory": int(arrays["cold"][i].sum())}
        for i, (m, b, v) in enumerate(keys)
    ]
    doc = results.new("1b", "pg19-dev-00-mini", rows, unit="tokens", trace_sha256=MINI_ID)
    timing = {"compute_ms": 12.0, "overhead_us": 50.0, "bandwidth_gbs": 10.5, "warmup": 128}
    timing |= {"batches": [1, 16, 64], "cost_ms": [0.4, 0.6, 4.0]}
    extra = {
        "rows": keys,
        "layers": [0, 24],  # the fixture holds layers 0 and 24 of the recording
        "capacity": [[3072, 3072], [4096, 4096]],
        "settings": {"period": 1, "evict_lag": 0, "timing": timing},
    }
    return doc, arrays, extra


def test_sidecar_round_trip_and_binding(tmp_path, mini):
    doc, arrays, extra = _sidecar_example(mini)
    path = results.path(tmp_path, "1b", doc["request"])
    assert results.arrays_path(path) == tmp_path / "1b" / "pg19-dev-00-mini.npz"
    bound = results.write_arrays(path, doc, arrays, **extra)
    results.write(path, bound)
    assert bound["arrays_sha256"] == results.file_sha256(results.arrays_path(path))
    assert {k: v for k, v in bound.items() if k != "arrays_sha256"} == doc

    # The file format, as another implementation must write it.
    with np.load(results.arrays_path(path), allow_pickle=False) as z:
        stored = {name: z[name] for name in z.files}
    assert sorted(stored) == sorted(
        ["schema", "block", "request", "unit", "trace", "method", "budget", "variant", "layers"]
        + ["settings", "capacity", "requests", "misses", "cold", "prefetched"]
    )
    assert (int(stored["schema"]), str(stored["block"]), str(stored["unit"])) == (1, "1b", "tokens")
    assert (str(stored["request"]), str(stored["trace"])) == ("pg19-dev-00-mini", MINI_ID)
    assert stored["method"].tolist() == ["lru", "lru"] and stored["method"].dtype.kind == "U"
    assert stored["budget"].tolist() == [3072, 4096] and stored["budget"].dtype == np.int64
    assert stored["layers"].tolist() == [0, 24] and stored["layers"].dtype == np.int64
    assert stored["misses"].shape == (2, 32, 2) and stored["misses"].dtype == np.int32
    assert stored["capacity"].shape == (2, 2) and stored["capacity"].dtype == np.int64
    assert json.loads(str(stored["settings"]))["timing"]["batches"] == [1, 16, 64]

    back = results.read_arrays(path, results.read(path))
    assert back["rows"] == extra["rows"] and back["layers"].tolist() == [0, 24]
    assert set(back["counts"]) == set(arrays) and back["settings"] == extra["settings"]
    assert all(np.array_equal(back["counts"][n], arrays[n]) for n in arrays)
    assert back["capacity"].tolist() == extra["capacity"]
    # Per-step, per-layer counts sum to the rows.
    assert back["counts"]["misses"].sum((1, 2)).tolist() == [r["misses"] for r in doc["rows"]]

    with pytest.raises(FileExistsError):
        results.write_arrays(path, doc, arrays, **extra)
    with pytest.raises(ValueError, match="names no sidecar"):
        results.read_arrays(path, doc)
    with pytest.raises(ValueError, match="arrays_sha256"):  # another file's hash
        results.read_arrays(path, bound | {"arrays_sha256": MINI_ID})
    # A sidecar is bound to its document: block, request, unit, trace and the row totals.
    other = results.new("1b", "other", doc["rows"], unit="tokens", trace_sha256=MINI_ID)
    with pytest.raises(ValueError, match="another document"):
        results.read_arrays(path, other | {"arrays_sha256": bound["arrays_sha256"]})
    changed = json.loads(json.dumps(bound))
    changed["rows"][0]["requests"] += 1
    with pytest.raises(ValueError, match="sums to"):
        results.read_arrays(path, changed)


def test_sidecar_content_is_strict(tmp_path, mini):
    doc, arrays, extra = _sidecar_example(mini)
    path = results.path(tmp_path, "1b", doc["request"])

    def bad(counts=arrays, **changes):
        with pytest.raises(ValueError):
            results.write_arrays(path, doc, counts, **(extra | changes))
        assert not results.arrays_path(path).exists()

    bad({k: v for k, v in arrays.items() if k != "prefetched"})  # a required count is missing
    bad(arrays | {"omitted": arrays["misses"]})  # not a count of this block
    bad(arrays | {"misses": arrays["misses"][:, :-1]})  # all arrays share [rows, steps, layers]
    bad(arrays | {"misses": arrays["misses"].astype(np.float64)})
    bad(arrays | {"misses": arrays["misses"] + 1})  # must sum to the row
    bad(rows=[("lru", 3072, "default"), ("fifo", 4096, "default")])  # not a row of the document
    bad(rows=[("lru", 3072, "default")] * 2)
    bad(layers=[24, 0])
    bad(layers=[0])
    bad(capacity=[[3072, 3072]])
    bad(settings={"timing": {"compute_ms": 12.0}})  # timing needs every key of TIMING
    assert results.TIMING == (
        "compute_ms",
        "overhead_us",
        "bandwidth_gbs",
        "batches",
        "cost_ms",
        "warmup",
    )
    assert results.ARRAY_COUNTS["3"] == (("requests", "misses", "omitted", "fetched"), ("cold",))
    assert (
        results.ARRAY_COUNTS["1a"]
        == results.ARRAY_COUNTS["2"]
        == (("requests", "misses"), ("cold",))
    )
    assert set(results.ARRAY_COUNTS) == set(results.BLOCKS)
    # A subset of the document's rows, without capacity or settings, is a valid sidecar.
    subset = {n: a[1:] for n, a in arrays.items()}
    bound = results.write_arrays(path, doc, subset, rows=extra["rows"][1:], layers=[0, 24])
    assert results.read_arrays(path, bound)["capacity"] is None
    assert results.read_arrays(path, bound)["settings"] == {}


# ---- pooling over books --------------------------------------------------------------------------


def test_pool_is_a_ratio_of_sums():
    assert results.pool([1, 9], [10, 990]) == 10 / 1000  # not the mean of 0.1 and 0.0091
    assert results.pool(misses=[10, 30], requests=[100, 900]) == 0.04
    with pytest.raises(ValueError):
        results.pool([], [])


def test_reduction():
    assert results.reduction(0.04, 0.03) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        results.reduction(0.0, 0.1)


def test_bootstrap_is_seeded_paired_and_matches_the_reference_draws():
    rng = np.random.default_rng(1)
    base = rng.integers(900, 1100, 20).astype(float)
    new = base * rng.uniform(0.8, 0.95, 20)
    data = np.stack([new, base], axis=1)

    def stat(s):
        return 1 - s[0] / s[1]

    lo, hi = results.bootstrap_ci(data, stat)
    assert (lo, hi) == results.bootstrap_ci(data, stat) and lo < stat(data.sum(0)) < hi
    # The definition: resample whole books, ratio of sums.
    idx = np.random.default_rng(0).integers(0, 20, size=(2000, 20))
    values = 1 - new[idx].sum(1) / base[idx].sum(1)
    assert (lo, hi) == pytest.approx(tuple(np.quantile(values, [0.025, 0.975])))
    assert results.bootstrap_ci(data, stat, seed=1) != (lo, hi)


def test_bootstrap_accepts_one_column():
    lo, hi = results.bootstrap_ci([1.0, 2.0, 3.0], lambda s: s[0] / 3)
    assert 1.0 <= lo <= hi <= 3.0
