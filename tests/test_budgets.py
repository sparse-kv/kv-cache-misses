"""Block 2: miss curves, the fixed split, the equal split and the pool adapter."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from conftest import make_trace

from kvmiss import accounting, results
from kvmiss.replay import budgets, policies

MINI = "pg19-dev-00-mini"


def brute_split(curves, slack):
    """Every allocation of `slack` grid steps: the least cost, then the least sum of squares."""
    width = curves.shape[1]
    best = None
    for x in itertools.product(range(width), repeat=len(curves)):
        if sum(x) == slack:
            key = (int(curves[np.arange(len(x)), x].sum()), sum(i * i for i in x))
            best = key if best is None else min(best, key)
    return best


@pytest.mark.parametrize("seed", range(6))
def test_fit_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    layers, width = int(rng.integers(2, 5)), int(rng.integers(2, 6))
    # Few distinct values, not monotone: ties and local minima are the hard cases.
    curves = rng.integers(0, 4 if seed % 2 else 1000, (layers, width))
    grid = budgets.capacity_grid(2048, 2048 + 64 * (width - 1), 64)
    for slack in range(layers * (width - 1) + 1):
        if (slack * 64) % layers:
            continue  # the mean budget has to be a whole number of tokens
        budget = 2048 + slack * 64 // layers
        split = budgets.fit_split(curves, grid, budget)
        x = (split - 2048) // 64
        assert split.dtype == np.int64 and split.sum() == budget * layers
        assert split.min() >= grid[0] and split.max() <= grid[-1]
        got = (int(curves[np.arange(layers), x].sum()), int((x * x).sum()))
        assert got == brute_split(curves, slack)


def test_fit_prefers_the_equal_split_among_ties():
    grid = budgets.capacity_grid(2048, 4096, 16)
    flat = np.zeros((3, len(grid)), np.int64)
    assert budgets.fit_split(flat, grid, 3072).tolist() == [3072] * 3
    # One layer gains from every page, the others from none: it takes all the spare budget.
    steep = flat.copy()
    steep[1] = np.arange(len(grid))[::-1]
    assert budgets.fit_split(steep, grid, 2560).tolist() == [2048, 3584, 2048]
    assert budgets.fit_split(steep, grid, 2048).tolist() == [2048] * 3


def test_fit_rejects_what_the_grid_cannot_express():
    grid = budgets.capacity_grid(2048, 4096, 256)
    curves = np.zeros((2, len(grid)), np.int64)
    for bad in (2032, 2176 + 16, 4112):  # below the floor, off the grid, above its end
        with pytest.raises(ValueError):
            budgets.fit_split(curves, grid, bad)
    with pytest.raises(ValueError):
        budgets.fit_split(curves, [2048, 2304, 4096], 2304)
    with pytest.raises(ValueError):
        budgets.fit_split(curves[:, :-1], grid, 2304)
    with pytest.raises(ValueError):
        budgets.fit_split(curves.astype(float), grid, 2304)
    with pytest.raises(ValueError):
        budgets.capacity_grid(2048, 4096, 100)
    assert budgets.capacity_grid()[[0, 1, -1]].tolist() == [2048, 2064, 32768]


def test_miss_curves_are_the_lru_of_each_budget(mini):
    grid = [2048, 3072, 4096]
    curves = budgets.miss_curves(mini, grid)
    assert curves.shape == (2, 3) and curves.dtype == np.int64
    for j, budget in enumerate(grid):
        want = policies.simulate(mini, "lru", accounting.historical_slots(budget))
        assert np.array_equal(curves[:, j], want.misses.sum(axis=0))
    assert accounting.to_tokens(curves[:, 2].sum()) == 9232  # the count `test_accounting` pins
    # Token-granular curves, as the fit uses them: the whole budget holds historical tokens.
    tokens = mini.tokens()
    assert budgets.miss_curves(tokens, [2048, 4096]).sum(axis=0).tolist() == [24440, 9240]
    one = budgets.miss_curves(mini.tokens([1]), [2048, 4096])
    assert np.array_equal(one[0], budgets.miss_curves(tokens, [2048, 4096])[1])
    other = budgets.miss_curves(mini, [4096], reserve_newest=False, order="rank")
    assert (
        other.sum()
        == budgets.equal_split(mini, 4096, reserve_newest=False, order="rank").misses.sum()
    )


def test_equal_and_fixed_splits_are_the_reference_lru(mini):
    equal = budgets.equal_split(mini, 4096)
    want = policies.simulate(mini, "lru", 255)
    for name in ("requests", "misses", "cold"):
        assert np.array_equal(getattr(equal, name), getattr(want, name))
    assert equal.totals() == (131072, 9232, 8368)
    same = budgets.fixed_split(mini, [4096, 4096])
    assert np.array_equal(same.misses, equal.misses)
    uneven = budgets.fixed_split(mini, [2048, 6144])
    assert np.array_equal(uneven.misses, policies.simulate(mini, "lru", [127, 383]).misses)


def test_fitting_on_a_request_cannot_lose_to_the_equal_split_on_it(mini):
    grid = budgets.capacity_grid(2048, 6144, 16)[::16]  # 256-token steps
    split = budgets.fit_split(budgets.miss_curves(mini, grid), grid, 3072)
    assert split.sum() == 2 * 3072 and split.min() >= 2048
    fixed, equal = budgets.fixed_split(mini, split), budgets.equal_split(mini, 3072)
    assert fixed.misses.sum() <= equal.misses.sum()
    assert np.array_equal(fixed.requests, equal.requests) and fixed.cold.sum() == equal.cold.sum()


@pytest.mark.pool
def test_pool_adapter_passes_plain_arrays_and_nothing_else(mini, monkeypatch):
    import kvpool

    seen = {}
    monkeypatch.setattr(kvpool, "simulate_pool", lambda *a, **k: seen.update(a=a, k=k))
    budgets.shared_pool(mini, 4096, floor_tokens=2064, variant="exact")
    (layers, newest), budget, floor, record_bytes, page_size = seen["a"]
    assert (budget, floor, record_bytes, page_size) == (4096, 2064, 2048, 16)
    assert seen["k"] == {"variant": "exact"} and newest is mini.newest
    assert len(layers) == 2 and all(
        ids is mini.ids[k] and offsets is mini.offsets[k] for k, (ids, offsets) in enumerate(layers)
    )


def test_split_file_round_trip(tmp_path):
    grid = budgets.capacity_grid(2048, 4096, 256)
    path = budgets.write_split(
        tmp_path / "fit" / "split.json",
        {3072: np.array([2048, 4096])},
        grid=grid,
        requests={"a": "0" * 64},
    )
    assert budgets.read_split(path) == {3072: [2048, 4096]}
    with pytest.raises(FileExistsError):
        budgets.write_split(path, {3072: [3072, 3072]}, grid=grid, requests={})
    for bad in ([2048, 4112], [3072.0, 3072], [0, 6144], [3080, 3064], []):
        with pytest.raises(ValueError):
            budgets.write_split(path, {3072: bad}, grid=grid, requests={}, force=True)
    path.write_text("{}")
    with pytest.raises(ValueError):
        budgets.read_split(path)


@pytest.mark.pool
def test_fit_then_replay_through_the_cli(mini, mini_dir, tmp_path, capsys):
    common = ["--request", MINI, "--traces", str(mini_dir.parent), "--out", str(tmp_path)]
    fit = ["--block", "2", *common, "--fit", "--grid-max", "6144", "--grid-step", "256"]
    assert budgets.main([*fit, "--budgets", "3072", "4096"]) == 0
    split = tmp_path / "replay" / "2" / "fit" / "split.json"
    assert Path(capsys.readouterr().out.strip()) == split
    fitted = budgets.read_split(split)
    grid = budgets.capacity_grid(2048, 6144, 256)
    curves = budgets.miss_curves(mini.tokens(), grid)
    with np.load(split.with_name(f"{MINI}.npz")) as z:
        assert np.array_equal(z["misses"], curves) and str(z["trace"]) == mini.trace_id
        assert np.array_equal(z["budgets"], grid) and str(z["unit"]) == "tokens"
    assert fitted == {b: budgets.fit_split(curves, grid, b).tolist() for b in (3072, 4096)}
    assert budgets.main([*fit, "--budgets", "3072", "4096"]) == 1  # the split is already there
    assert budgets.main([*fit, "--budgets", "8192"]) == 1  # beyond the grid
    assert budgets.main([*fit[:-1], "512", "--budgets", "3072"]) == 1  # curves of another grid
    capsys.readouterr()

    replay = ["--block", "2-newdomain", *common, "--split", str(split), "--budgets", "3072"]
    assert budgets.main([*replay, "--variants"]) == 0
    path = tmp_path / "replay" / "2-newdomain" / f"{MINI}.json"
    assert Path(capsys.readouterr().out.strip()) == path
    doc = results.read(path)
    assert doc["unit"] == "pages" and doc["trace_sha256"] == mini.trace_id
    assert doc["fit_sha256"] == results.file_sha256(split)
    rows = {(r["method"], r["variant"]): r for r in doc["rows"]}
    assert list(rows) == [
        ("equal", "default"),
        ("equal", "rank-order"),
        ("equal", "newest-extra"),
        ("equal", "newest-extra+rank-order"),
        ("fixed", "default"),
        ("pool", "default"),
    ]
    assert all(r["budget"] == 3072 and r["requests"] == 8192 for r in rows.values())
    assert all(r["cold"] == 523 for r in rows.values())
    assert rows["equal", "default"]["misses"] * 16 == 11472  # the equal split at 3072
    assert rows["equal", "default"]["layer_budgets"] == [3072, 3072]
    assert rows["fixed", "default"]["layer_budgets"] == fitted[3072]
    assert (
        rows["fixed", "default"]["misses"] == budgets.fixed_split(mini, fitted[3072]).misses.sum()
    )
    assert rows["pool", "default"]["misses"] * 16 == 10624  # the count pinned below
    assert rows["pool", "default"]["occupancy"] == [2558.0, 3345.0]
    for (method, _), row in rows.items():
        assert ("occupancy" in row, "layer_budgets" in row) == (method == "pool", method != "pool")
    extra = budgets.equal_split(mini, 3072, reserve_newest=False, order="rank")
    assert rows["equal", "newest-extra+rank-order"]["misses"] == extra.misses.sum()

    assert budgets.main(replay) == 1  # exists
    assert budgets.main([*replay, "--force"]) == 0
    assert [r["method"] for r in results.read(path)["rows"]] == list(budgets.METHODS)
    assert budgets.main([*replay, "--force", "--budgets", "6144"]) == 1  # not in the split file
    assert budgets.main([*replay, "--force", "--split", str(tmp_path / "none.json")]) == 1
    with pytest.raises(SystemExit):
        budgets.main(["--block", "2"])


@pytest.mark.pool
def test_run_refuses_a_split_for_another_model(tmp_path):
    trace = make_trace(0, 24, 3, 40, tmp_path / "traces" / "s")
    split = budgets.write_split(
        tmp_path / "split.json", {3072: [3072, 3072]}, grid=[2048, 4096], requests={}
    )
    with pytest.raises(ValueError, match="3 layers"):
        budgets.run("s", tmp_path, traces_dir=trace.parent, split=split, budgets=[3072])


@pytest.mark.pool
def test_fixture_through_the_pool(mini):
    pool = budgets.shared_pool(mini, 3072)
    equal = budgets.equal_split(mini, 3072)
    for a in (pool.requests, pool.misses, pool.cold):
        assert a.shape == (32, 2) and a.dtype == np.int64
    assert pool.occupancy.shape == (32, 2)
    # The pool and the equal split count the same requests and cold misses, step by step.
    assert np.array_equal(pool.requests, equal.requests) and np.array_equal(pool.cold, equal.cold)
    assert tuple(pool.totals()) == (131072, 10624, 8368) and equal.totals() == (131072, 11472, 8368)
    assert tuple(pool.totals(warmup=16)) == tuple(
        int(a[16:].sum()) * 16 for a in (pool.requests, pool.misses, pool.cold)
    )
    # Layers keep at least their floor once warm and share the rest: tokens, newest page included.
    occupancy = pool.mean_occupancy()
    assert occupancy.shape == (2,) and occupancy.tolist() == [2558.0, 3345.0]
    exact = budgets.shared_pool(mini, 3072, variant="exact")
    assert np.array_equal(exact.cold, pool.cold) and exact.misses.sum() <= equal.misses.sum()
    # With room for everything, only cold misses remain, step by step as in the per-layer LRU; a
    # budget equal to the floor is rejected.
    roomy, lru = budgets.shared_pool(mini, 8192), budgets.equal_split(mini, 8192)
    assert tuple(roomy.totals())[1:] == (8368, 8368)
    assert np.array_equal(roomy.misses, lru.misses) and np.array_equal(roomy.cold, lru.cold)
    with pytest.raises(ValueError):
        budgets.shared_pool(mini, 2048)
    with pytest.raises(ValueError):
        budgets.shared_pool(mini.tokens(), 4096)
