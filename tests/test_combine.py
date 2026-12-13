"""Combinations: each one reduces to its parts when the other lever is switched off, and the
table compares every row with the plain LRU of its own document."""

import dataclasses
import shutil

import kvpool
import numpy as np
import pytest
from conftest import make_trace

from kvmiss import accounting, results, traces
from kvmiss.replay import budgets, combine, learned, policies, skipping

BUDGET = 160  # tokens per layer; one step of the synthetic traces requests at most 127
UNEVEN = [144, 176]  # a split of the same total
GRID = (128, 256, 16)  # per-layer budgets the fitted split chooses from
LEVERS = ("learned", "skip")  # the pool's documents have their own tests


@pytest.fixture(scope="module")
def books(tmp_path_factory):
    """A traces directory with three development books and two held-out books."""
    root = tmp_path_factory.mktemp("traces")
    names = ("pg19-dev-00", "pg19-dev-01", "pg19-dev-02", "pg19-test-00", "pg19-test-01")
    for seed, name in enumerate(names):
        make_trace(seed, 200, 2, 40, root / name)
    return root


@pytest.fixture(scope="module")
def streams(books):
    return traces.load_streams(books / "pg19-test-00")


@pytest.fixture(scope="module")
def out(books, tmp_path_factory):
    """The combinations of both held-out books, replayed from a fit made on the way."""
    out = tmp_path_factory.mktemp("out")
    fit = learned.fit(books, budgets=(BUDGET,), grid=GRID)
    fit_file = learned.write_fit(learned.fit_path(out), fit)
    for request in ("pg19-test-00", "pg19-test-01"):
        root = combine.run(
            request, out, traces_dir=books, fit_file=fit_file, budgets=(BUDGET,), levers=LEVERS
        )
    return root


def recency(s, layer, slots):
    """The LRU's recency of every id before each step, as a priority `[step, id]`, from a plain
    LRU of `slots` that ages a step's misses before its hits, as the LRU kernel does."""
    stamp, resident, rows, clock = np.zeros(s.n_ids, np.int64), np.zeros(s.n_ids, bool), [], 1
    for t in range(s.steps):
        rows.append(stamp.copy())
        req = s.step(layer, t)
        req = req[req != s.newest[t]]
        new, hit = req[~resident[req]], req[resident[req]]
        need = resident.sum() + len(new) - slots
        if need > 0:  # the least recently used ids this step does not request go
            idle = np.setdiff1d(np.flatnonzero(resident), req)
            resident[idle[np.argsort(stamp[idle], kind="stable")[:need]]] = False
        resident[new] = True
        aged = np.concatenate([new, hit[np.argsort(stamp[hit], kind="stable")]])
        stamp[aged] = clock + np.arange(len(aged))
        clock += len(aged)
    return np.stack(rows)


@pytest.mark.parametrize("unit", ["tokens", "pages"])
@pytest.mark.parametrize("slots", [BUDGET, UNEVEN])
def test_recency_as_the_learned_priority_is_the_lru_under_each_allocation(streams, slots, unit):
    tokens, slots = (
        (streams.tokens(), slots) if unit == "tokens" else (streams, np.array(slots) // 16)
    )
    lru = policies.simulate(tokens, "lru", slots)
    ids = dataclasses.replace(tokens, unit="pages")  # one priority per id, also for tokens
    for layer in range(tokens.layers):
        cap = np.broadcast_to(slots, tokens.layers)[layer]
        score = recency(tokens, layer, cap)
        _, misses, cold, _ = learned.prefetch_sim(ids, cap, score, layer=layer)
        assert np.array_equal(misses, lru.misses[:, layer]) and lru.misses[:, layer].sum() > 0
        assert np.array_equal(cold, lru.cold[:, layer])


@pytest.mark.parametrize("slots", [[BUDGET, BUDGET], UNEVEN])
def test_skipping_at_rate_zero_is_the_lru_under_each_allocation(streams, slots):
    lru = policies.simulate(streams.tokens(), "lru", slots)
    counts = skipping.replay(streams, slots, skipping.Rule())
    assert np.array_equal(counts[..., skipping.F_FETCH], lru.misses)
    assert np.array_equal(counts[..., skipping.F_MISS], lru.misses)
    assert np.array_equal(skipping.cold(counts), lru.cold)
    assert not counts[..., skipping.F_OMIT].any()


def test_skipping_with_one_capacity_per_layer_replays_each_layer_at_its_own(streams):
    rule = skipping.parse_rule("score_1of2")
    even = skipping.replay(streams, [BUDGET, BUDGET], rule, jobs=2)
    assert np.array_equal(even, skipping.replay(streams, BUDGET, rule))
    uneven = skipping.replay(streams, UNEVEN, rule)
    for layer, cap in enumerate(UNEVEN):
        assert np.array_equal(uneven[:, layer], skipping.replay_layer(streams, layer, cap, rule)[0])
    assert uneven[..., skipping.F_OMIT].sum() > 0
    assert not np.array_equal(uneven, even)


def test_both_documents_share_the_lru_and_the_split(books, out):
    fit_file = learned.fit_path(out.parent)
    split = combine.split_of(fit_file, "pg19-test-00", BUDGET)
    assert (
        sum(split) == 2 * BUDGET
        and split == learned.read_fit(fit_file)["split"]["budgets"]["all"][str(BUDGET)]
    )
    one = results.read(out / "learned" / "replay" / "1b" / "pg19-test-00.json")
    two = results.read(out / "skip" / "replay" / "3" / "pg19-test-00.json")
    assert one["unit"] == two["unit"] == "tokens"
    assert two["fit_sha256"] == one["fit_sha256"] == results.file_sha256(fit_file)
    a = {(r["method"], r["variant"]): r for r in one["rows"]}
    b = {(r["method"], r["variant"]): r for r in two["rows"]}
    assert set(b) == {
        (m, v) for m in ("lru", *combine.SKIP_RULES) for v in ("newest-extra", "newest-extra+split")
    }
    assert {("lru", "default"), ("lru", "split"), ("linear", "k0"), ("linear", "k0+split")} <= set(
        a
    )
    # The same cache in both documents: LRU on the equal split and on the fitted one.
    for mine, theirs in (("newest-extra", "default"), ("newest-extra+split", "split")):
        for field in ("requests", "misses", "cold"):
            assert b["lru", mine][field] == a["lru", theirs][field]
        assert b["lru", mine]["omitted"] == 0
    tokens = traces.load_streams(books / "pg19-test-00").tokens()
    assert a["lru", "split"]["misses"] == policies.simulate(tokens, "lru", split).misses.sum()
    with pytest.raises(FileExistsError):
        combine.run("pg19-test-00", out.parent, traces_dir=books, fit_file=fit_file, levers=LEVERS)
    with pytest.raises(ValueError, match="no split of 4096"):
        combine.split_of(fit_file, "pg19-test-00", 4096)
    with pytest.raises(ValueError, match="levers are"):
        combine.run("pg19-test-00", out.parent, traces_dir=books, fit_file=fit_file, levers=["x"])


def test_a_fit_that_does_not_cover_the_request_is_refused(books, streams, out, tmp_path):
    fit = learned.read_fit(learned.fit_path(out.parent))
    with pytest.raises(ValueError, match="1 capacities for 2 layers"):
        skipping.replay(streams, [BUDGET], skipping.Rule())
    where = dict(traces_dir=books, budgets=(BUDGET,))
    # A development book whose own entry is missing must not fall back to a fit that saw it.
    alone = fit | {"weights": {"all": fit["weights"]["all"]}}
    alone["split"] = fit["split"] | {"budgets": {"all": fit["split"]["budgets"]["all"]}}
    file = learned.write_fit(tmp_path / "alone.json", alone)
    with pytest.raises(ValueError, match="no split for pg19-dev-00"):
        combine.split_of(file, "pg19-dev-00", BUDGET)
    with pytest.raises(ValueError, match="no weights for pg19-dev-00"):
        combine.learned_priority(books / "pg19-dev-00", file)
    with pytest.raises(ValueError, match="no split for pg19-dev-00"):
        combine.run_skip("pg19-dev-00", tmp_path, fit_file=file, **where)
    wide = fit | {"layers": 3, "weights": {k: [*w, w[0]] for k, w in fit["weights"].items()}}
    wide["split"] = fit["split"] | {
        "budgets": {
            k: {b: [*caps, int(b)] for b, caps in v.items()}
            for k, v in fit["split"]["budgets"].items()
        }
    }
    file = learned.write_fit(tmp_path / "wide.json", wide)
    for run in (combine.run_skip, combine.run_pool):
        with pytest.raises(ValueError, match="a fit of 3 layers"):
            run("pg19-test-00", tmp_path, fit_file=file, **where)
    assert not list(tmp_path.glob("replay/*/*.json"))
    with pytest.raises(ValueError, match="a fit of 3 layers"):
        combine.learned_priority(books / "pg19-test-00", file)
    changed = shutil.copytree(books / "pg19-test-00", tmp_path / "pg19-test-00")
    scores = np.load(changed / "quest_scores.npy")
    scores[5, 0, 0] += 1
    np.save(changed / "quest_scores.npy", scores)  # no longer the payload of its checksums
    with pytest.raises(traces.TraceError, match="does not match"):
        combine.learned_priority(changed, learned.fit_path(out.parent))


def test_the_learned_priority_is_the_fitted_model_of_each_layer(books, streams, out):
    fit_file = learned.fit_path(out.parent)
    priority = combine.learned_priority(books / "pg19-test-00", fit_file, jobs=2)
    assert priority.shape[:2] == (streams.layers, streams.steps) and priority.dtype == np.float32
    assert np.array_equal(priority, combine.learned_priority(books / "pg19-test-00", fit_file))
    scores = traces.load_scores(books / "pg19-test-00")
    feats = learned.page_features(streams, scores, 1)[0]
    weights = learned.read_fit(fit_file)["weights"]["all"][1]
    assert np.array_equal(priority[1], learned.priority(feats, np.isfinite(scores[:, 1]), weights))


@pytest.mark.pool
def test_the_pool_document_holds_learned_eviction_on_each_split_beside_the_pool(
    books, streams, out, tmp_path
):
    fit_file = learned.fit_path(out.parent)
    where = dict(traces_dir=books, fit_file=fit_file, budgets=(BUDGET,), floor_tokens=128)
    path = combine.run_pool("pg19-test-00", tmp_path / "pool", **where)
    doc = results.read(path)  # validates
    assert (doc["block"], doc["unit"]) == ("2", "pages")
    assert doc["scores_sha256"] == traces.scores_id(books / "pg19-test-00")
    rows = {(r["method"], r["variant"]): r for r in doc["rows"]}
    assert list(rows) == [
        ("equal", "default"), ("equal", "linear"), ("fixed", "default"), ("fixed", "linear"),
        ("pool", "default"), ("pool", "exact"), ("pool", "exact+linear"),
    ]  # fmt: skip
    split = combine.split_of(fit_file, "pg19-test-00", BUDGET)
    assert rows["fixed", "linear"]["layer_budgets"] == split
    for method, tokens in (("equal", [BUDGET] * 2), ("fixed", split)):
        lru = budgets.fixed_split(streams, tokens)
        assert rows[method, "default"]["misses"] == lru.misses.sum()
        assert rows[method, "default"]["cold"] == rows[method, "linear"]["cold"] == lru.cold.sum()
    exact = budgets.shared_pool(streams, BUDGET, floor_tokens=128, variant="exact")
    assert rows["pool", "exact"]["misses"] == exact.misses.sum()
    record = accounting.record_bytes(streams.meta)
    pool = kvpool.Pool.from_budget(2, BUDGET, 128, record, 16, streams.n_ids)
    ranked = combine.pool_learned(
        streams, pool, combine.learned_priority(books / "pg19-test-00", fit_file)
    )
    assert [rows["pool", "exact+linear"][k] for k in ("requests", "misses", "cold")] == list(
        ranked[..., :3].sum((0, 1))
    )
    assert rows["pool", "exact+linear"]["cold"] == rows["pool", "exact"]["cold"]
    assert (
        rows["pool", "default"]["misses"]
        == budgets.shared_pool(streams, BUDGET, floor_tokens=128).misses.sum()
    )
    assert len({r["requests"] for r in doc["rows"]}) == 1
    lines = combine.table(tmp_path)
    assert {ln["baseline"] for ln in lines} == {rows["equal", "default"]["misses"]}
    with pytest.raises(FileExistsError):
        combine.run_pool("pg19-test-00", tmp_path / "pool", **where)


@pytest.mark.pool
def test_the_pool_ranks_each_layer_by_the_scores_it_has_produced(streams):
    record = accounting.record_bytes(streams.meta)

    class Watched(kvpool.Pool):
        calls = []

        def set_priority(self, layer, values):
            self.calls.append(("set", layer, np.array(values)))
            super().set_priority(layer, values)

        def serve(self, step, layer, pages, newest):
            self.calls.append(("serve", step, layer))
            return super().serve(step, layer, pages, newest)

    def pool(kind=kvpool.Pool):
        return kind.from_budget(2, BUDGET, 128, record, 16, streams.n_ids)

    rng = np.random.default_rng(0)
    priority = rng.random((2, streams.steps, streams.n_ids + 3), np.float32)
    watched = pool(Watched)
    counts = combine.pool_learned(streams, watched, priority)
    calls = iter(watched.calls)
    for t in range(streams.steps):  # a layer's row of the step arrives just before it is served
        for layer in range(2):
            kind, where, values = next(calls)
            assert (kind, where) == ("set", layer)
            assert np.array_equal(values, priority[layer, t, : streams.n_ids])
            assert next(calls) == ("serve", t, layer)
    plain = budgets.shared_pool(streams, BUDGET, floor_tokens=128, variant="exact")
    assert plain.misses.sum() > plain.cold.sum()  # the pool evicts on this trace
    assert not np.array_equal(counts[..., 1], plain.misses)
    for value in (0.0, -np.inf):  # ties fall back to the pool's own order
        same = combine.pool_learned(streams, pool(), np.full_like(priority, value))
        for column, name in enumerate(("requests", "misses", "cold", "occupancy")):
            assert np.array_equal(same[..., column], getattr(plain, name))
    # What a later layer scores in a step cannot change what an earlier layer of it misses.
    other = priority.copy()
    other[1, -1] = rng.random(priority.shape[2], np.float32)
    again = combine.pool_learned(streams, pool(), other)
    assert np.array_equal(again[:, 0], counts[:, 0])
    assert np.array_equal(again[:-1], counts[:-1])


@pytest.mark.pool
def test_the_pool_lever_runs_from_the_traces_to_its_document(books, tmp_path):
    budget = 4096  # the pool's default floor needs a budget above 2,048 tokens
    fit_file = learned.write_fit(tmp_path / "fit.json", learned.fit(books, budgets=(budget,)))
    where = dict(traces_dir=books, fit_file=fit_file, budgets=(budget,), levers=("pool",))
    root = combine.run("pg19-test-00", tmp_path, **where)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["combine", "fit.json"]
    doc = results.read(root / "pool" / "replay" / "2" / "pg19-test-00.json")
    assert ("pool", "exact+linear") in {(r["method"], r["variant"]) for r in doc["rows"]}
    combine.run("pg19-dev-00", tmp_path, **where)  # a development book: its own weights and split
    assert {ln["books"] for ln in combine.table(root)} == {"held-out", "other"}
    assert {(c["books"], c["requests"]) for c in combine.summary(combine.table(root))} == {
        ("held-out", 1), ("other", 1)
    }  # fmt: skip


@pytest.mark.pool
@pytest.mark.parametrize("slots", [[9, 9], [8, 10]])
def test_page_skipping_at_rate_zero_is_the_lru_under_each_split(streams, slots):
    lru = policies.simulate(streams, "lru", slots)
    private = kvpool.Pool(2, sum(slots), slots, streams.n_ids)  # no slot is shared
    counts = combine.pool_skip(streams, private, skipping.Rule())
    for column, want in enumerate((lru.requests, lru.misses, 0 * lru.misses, lru.misses, lru.cold)):
        assert np.array_equal(counts[..., column], want)


@pytest.mark.pool
def test_page_skipping_at_rate_zero_is_the_plain_pool_and_skips_by_the_quota(streams):
    def pool():
        record = accounting.record_bytes(streams.meta)
        return kvpool.Pool.from_budget(2, BUDGET, 128, record, 16, streams.n_ids)

    plain = budgets.shared_pool(streams, BUDGET, floor_tokens=128, variant="exact")
    counts = combine.pool_skip(streams, pool(), skipping.Rule())
    for column, want in enumerate(
        (plain.requests, plain.misses, 0 * plain.cold, plain.misses, plain.cold)
    ):
        assert np.array_equal(counts[..., column], want)
    half = combine.pool_skip(streams, pool(), skipping.parse_rule("score_1of2"))
    requests, misses, omitted, fetched, cold = half.sum((0, 1))
    assert misses == omitted + fetched and 0 < omitted and cold <= misses
    assert fetched < plain.misses.sum() < misses  # fewer pages move, more requests find none
    # Step by step: half of the pages that can be skipped, by the running quota of each layer.
    resident, credit = pool(), np.zeros(2, int)
    for t in range(streams.steps):
        for layer in range(2):
            pages = streams.step(layer, t)
            can = ~resident.resident(layer, pages) & (pages != streams.newest[t]) & (pages != 0)
            k, credit[layer] = divmod(credit[layer] + can.sum(), 2)
            assert half[t, layer, 2] == k
            keep = np.ones(len(pages), bool)
            keep[np.flatnonzero(can)[can.sum() - k :]] = False  # the lowest-ranked go
            assert (
                len(resident.serve(t, layer, pages[keep], streams.newest[t])) == half[t, layer, 3]
            )
    with pytest.raises(ValueError, match="score rule"):
        combine.pool_skip(streams, pool(), skipping.parse_rule("random_1of2"))


@pytest.mark.pool
def test_the_page_skipping_document_shares_its_lru_rows_with_the_pool_document(
    books, streams, out, tmp_path
):
    fit_file = learned.fit_path(out.parent)
    where = dict(traces_dir=books, fit_file=fit_file, budgets=(BUDGET,), floor_tokens=128)
    doc = results.read(combine.run_pool_skip("pg19-test-00", tmp_path / "pool-skip", **where))
    assert (doc["block"], doc["unit"]) == ("3", "pages")
    rows = {(r["method"], r["variant"]): r for r in doc["rows"]}
    assert set(rows) == {
        (m, v) for m in ("lru", *combine.SKIP_RULES) for v in ("default", "split", "pool")
    }
    split = combine.split_of(fit_file, "pg19-test-00", BUDGET)
    assert rows["lru", "default"]["misses"] == budgets.equal_split(streams, BUDGET).misses.sum()
    assert rows["lru", "split"]["misses"] == budgets.fixed_split(streams, split).misses.sum()
    exact = budgets.shared_pool(streams, BUDGET, floor_tokens=128, variant="exact")
    assert rows["lru", "pool"]["misses"] == exact.misses.sum()
    lines = combine.table(tmp_path)
    assert {ln["baseline"] for ln in lines} == {rows["lru", "default"]["misses"]}
    assert {ln["misses"] for ln in lines if ln["method"] != "lru"} == {
        r["fetched"] for r in doc["rows"] if r["method"] != "lru"
    }


def test_the_table_compares_every_row_with_the_lru_of_its_document(out, tmp_path):
    lines = combine.table(out, tmp_path / "table.csv")
    header = (tmp_path / "table.csv").read_text().splitlines()[0]
    assert header == ",".join(combine.COLUMNS) and len(lines) == 2 * (8 + 6)
    docs = {
        (lever, block): results.read(out / lever / "replay" / block / "pg19-test-01.json")
        for lever, block in (("learned", "1b"), ("skip", "3"))
    }
    for line in (ln for ln in lines if ln["request"] == "pg19-test-01"):
        doc = docs[line["lever"], "1b" if line["lever"] == "learned" else "3"]
        rows = {(r["method"], r["variant"]): r for r in doc["rows"]}
        row = rows[line["method"], line["variant"]]
        base = rows["lru", "default" if line["lever"] == "learned" else "newest-extra"]
        assert line["baseline"] == base["misses"] and line["requests"] == row["requests"]
        assert line["misses"] == row.get(
            "fetched", row["misses"]
        )  # skipped tokens are not waited for
        assert line["transfers"] == row.get("transfers", line["misses"])
    cells = {(c["lever"], c["method"], c["variant"]): c for c in combine.summary(lines)}
    lru = cells["skip", "lru", "newest-extra"]
    assert (lru["reduction"], lru["wins"], lru["requests"], lru["books"]) == (0.0, 0, 2, "held-out")
    assert lru["miss_rate"] == cells["learned", "lru", "default"]["miss_rate"]
    skipped = cells["skip", "score_1of2", "newest-extra"]
    assert skipped["wins"] == 2 and skipped["ci_low"] <= skipped["reduction"] <= skipped["ci_high"]
    assert skipped["transfers_change"] == pytest.approx(-skipped["reduction"])


def test_the_summary_pools_requests_before_dividing():
    line = dict(lever="skip", books="held-out", unit="tokens", method="m", budget=4096, variant="v")
    lines = [
        line | dict(request="a", requests=1000, misses=30, transfers=40, baseline=40),
        line | dict(request="b", requests=1000, misses=10, transfers=10, baseline=10),
    ]
    (cell,) = combine.summary(lines)
    assert cell["miss_rate"] == pytest.approx(0.02) and cell["reduction"] == pytest.approx(0.2)
    assert cell["wins"] == 1 and cell["transfers_change"] == pytest.approx(0.0)
    assert (cell["ci_low"], cell["ci_high"]) == pytest.approx((0.0, 0.25))


def test_cli_replays_the_held_out_books_and_prints_the_summary(books, out, tmp_path, capsys):
    fit = learned.fit_path(out.parent)  # the fit the `out` fixture made
    argv = ["--traces", str(books), "--out", str(tmp_path), "--fit", str(fit)]
    argv += ["--levers", *LEVERS]
    assert combine.main([*argv, "--budgets", str(BUDGET)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 8 + 6 and (tmp_path / "combine" / "table.csv").is_file()
    assert combine.main([*argv, "--budgets", str(BUDGET)]) == 1  # the results exist
    (tmp_path / "empty").mkdir()
    assert combine.main(["--traces", str(tmp_path / "empty"), "--out", str(tmp_path)]) == 1
