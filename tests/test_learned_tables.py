"""Held-out model comparison and ablations in Tables 7 and 8."""

import csv

import numpy as np
import pytest
from conftest import make_trace

from kvmiss import cli, traces
from kvmiss.replay import learned, policies
from kvmiss.replay import learned_tables as tables


@pytest.mark.parametrize("horizon", [1, 3, 16, 64])
def test_lookahead_excludes_present_and_pads_last_step(horizon):
    rank = np.random.default_rng(0).normal(size=(40, 3))
    got = tables._future(rank, horizon)
    for t in range(len(rank)):
        window = rank[np.minimum(t + np.arange(1, horizon + 1), len(rank) - 1)]
        np.testing.assert_array_equal(got[t, :, 0], window[-1])
        np.testing.assert_array_equal(got[t, :, 1], window.min(0))


def test_distance_cut_excludes_always_selected_newest_page():
    scores = np.array([[3.0, 2.0, 1.0, -8.0, -np.inf]])
    selected = np.array([[True, True, False, True, False]])
    d = tables._distances(scores, scores, selected)
    expected = np.log1p(1 / (scores[0, :4].std() + 1e-6))
    np.testing.assert_allclose(d[0, :3, 0], [expected, 0, -expected])
    np.testing.assert_array_equal(d[..., 0], d[..., 1])
    assert d[0, -1, 0] == 0


def test_pooled_counts_and_paired_intervals():
    books = {
        "a": {("lru", 4096): (100, 20), ("linear", 4096): (60, 20)},
        "b": {("lru", 4096): (20, 10), ("linear", 4096): (22, 10)},
    }
    assert tables._cell(books, "linear", 4096, 7) == pytest.approx((5200 / 90, 50, 120, 1))
    assert tables._cell(books, "linear", 4096, 8) == pytest.approx((3800 / 120, -10, 40, 1))
    books["a"]["linear", 4096] = (60, 21)
    with pytest.raises(ValueError, match="first fetches"):
        tables._cell(books, "linear", 4096, 8)


@pytest.mark.model
def test_real_fit_and_replay_on_small_traces(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    dev = [make_trace(i, 220, 1, 40, tmp_path / f"dev{i}") for i in range(2)]
    test = make_trace(42, 220, 1, 40, tmp_path / "heldout")
    monkeypatch.setattr(tables, "BUDGETS", (128, 160, 192, 240))
    monkeypatch.setattr(learned, "BUDGETS", (160, 240))
    fit_model = learned.fit_model
    draws = []

    def checked_fit(name, x, gap, keep):
        if name in learned.DRAWN:
            draws.append(keep)
        return fit_model(name, x, gap, keep)

    monkeypatch.setattr(learned, "fit_model", checked_fit)
    fits, weights = tables._fit(dev, 0)
    assert len(draws) == 5
    for draw in draws[1:]:
        np.testing.assert_array_equal(draw, draws[0])
    for name, (cols, _) in fits.items():
        inputs = np.arange(11)[cols]
        if name.startswith("future"):
            assert len(inputs) == 7 and min(inputs[-2:]) >= 7
        else:
            np.testing.assert_array_equal(inputs, np.arange(5))
    reference = learned._fit_layer(([str(path) for path in dev], 0, 0))[0]
    np.testing.assert_array_equal(weights["linear"], reference)
    row = tables._replay(test, 0, fits, weights)
    tokens = traces.load_streams(test).tokens()
    priority = learned.layer_priority((str(test), 0, reference))
    assert len(row) == 52
    for b in tables.BUDGETS:
        _, misses, cold, _ = learned.prefetch_sim(tokens, b, priority)
        assert row["linear", b] == (misses.sum(), cold.sum())
        for policy in ("lru", "belady"):
            counts = policies.simulate(tokens, policy, b)
            assert row[policy, b] == (counts.misses.sum(), counts.cold.sum())
        assert all(m >= cold.sum() == c for (_, budget), (m, c) in row.items() if budget == b)


def test_command_outputs_and_overwrite_guard(tmp_path, monkeypatch):
    def fake_replay(root, jobs):
        assert root == tmp_path / "traces" and jobs == 2
        row = {
            (m, b): (100 if m == "lru" else 80, 50)
            for m in {*tables.MODELS, *tables.VARIANTS, "lru"}
            for b in tables.BUDGETS
        }
        return {"book": row}

    monkeypatch.setattr(tables, "replay", fake_replay)
    args = ["learned-tables", "--out", str(tmp_path), "--jobs", "2"]
    assert cli.main(args) == 0
    out = tmp_path / "learned-tables"
    with (out / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50
    assert all(float(r["percent"]) == (60 if r["table"] == "7" else 20) for r in rows)
    assert sum(bool(r["historical_ms_per_call"]) for r in rows) == 10
    assert "11.5" in (out / "table8.tex").read_text()
    assert "historical" not in (out / "table7.tex").read_text()
    assert cli.main(args) == 1
    downloads = []
    monkeypatch.setattr(tables.reproduce, "fetch", lambda *a: downloads.append(a))
    assert cli.main([*args, "--force", "--fetch"]) == 0
    assert len(downloads) == 1 and downloads[0][0] == "scores" and downloads[0][-1] == tmp_path


def test_reject_substituted_trace_before_fitting(tmp_path, capsys):
    make_trace(1, 32, 1, 40, tmp_path / "pg19-dev-00")
    assert cli.main(["learned-tables", "--traces", str(tmp_path), "--out", str(tmp_path)]) == 1
    assert "differs from the published" in capsys.readouterr().err


@pytest.mark.model
def test_benchmark_ranks_and_cache_update():
    torch = pytest.importorskip("torch")
    from kvmiss.replay import learned_cost as cost

    x = torch.randperm(300).float().reshape(1, 1, -1)
    np.testing.assert_allclose(cost._rank(x).numpy()[0], learned._log_rank(x.numpy()[0]), atol=1e-6)
    cache = torch.arange(300).reshape(1, 1, -1) < 256
    picks = torch.arange(3, 130).reshape(1, 1, -1)
    picks[..., -1] = 290
    priority = torch.arange(300).reshape(1, 1, -1).float()
    evicted, prefetched = cost._update(cache, picks, priority)
    assert prefetched.item() == 299
    assert evicted[evicted >= 0].tolist() == [0, 1]
    assert cache.sum() == 256 and cache.gather(-1, picks).all()
    assert cache[..., 299].item()
    _, prefetched = cost._update(cache, picks, cache.float())
    assert prefetched.item() == -1
    assert cache.sum() == 256 and cache.gather(-1, picks).all()


def test_reject_dev_test_swap(monkeypatch, tmp_path):
    requests = tables.prompts.requests

    def swapped(**kwargs):
        books = requests(**kwargs)
        books[0] = "pg19-test-00" if kwargs["split"] == "validation" else "pg19-dev-00"
        return books

    monkeypatch.setattr(tables.prompts, "requests", swapped)
    with pytest.raises(ValueError, match="held-out"):
        tables.replay(tmp_path, 1)
