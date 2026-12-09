"""Block 1b: the simulators follow the shared accounting and a plain reference, the features mean
what they say, and the fit and the replay are reproducible."""

import dataclasses
import json

import numpy as np
import pytest
from conftest import make_streams, make_trace, write_trace

from kvmiss import accounting, results, traces
from kvmiss.replay import budgets as layer_budgets
from kvmiss.replay import learned, policies

SLOTS = (128, 160, 240)  # tokens; one step of the synthetic traces requests at most 127


@pytest.fixture(scope="module")
def tokens(tmp_path_factory):
    """Token streams of a synthetic trace long enough for evictions to matter: 200 steps."""
    path = make_trace(5, 200, 2, 40, tmp_path_factory.mktemp("long") / "t")
    return traces.load_streams(path).tokens()


@pytest.fixture(scope="module")
def books(tmp_path_factory):
    """A traces directory with three development books and one held-out book."""
    root = tmp_path_factory.mktemp("traces")
    for seed, name in enumerate(("pg19-dev-00", "pg19-dev-01", "pg19-dev-02", "pg19-test-00")):
        make_trace(seed, 200, 2, 40, root / name)
    return root


def random_score(streams, seed=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(streams.steps, -(-streams.n_ids // 16))).astype(np.float32)


def reference_prefetch_sim(s, layer, B, score, k_pages, evict_lag=0, period=1, page_size=16):
    """A plain NumPy reference of the prefetch simulator, on a `Streams` layer."""

    def best(items, keys, count):
        if count <= 0 or not len(items):
            return items[:0]
        if count < len(items):
            part = np.argpartition(keys, count - 1)[:count]
            items, keys = items[part], keys[part]
        return items[np.argsort(keys, kind="stable")]

    T, n = s.steps, s.n_ids
    page = np.arange(n) // page_size
    resident, requested = np.zeros(n, bool), np.zeros(n, bool)
    held = 0
    step_stalls, step_prefetched = np.zeros(T, np.int64), np.zeros(T, np.int64)
    for t in range(T):
        newest = int(s.newest[t])
        req = s.step(layer, t)
        req = req[req != newest]
        new = req[~resident[req]]
        step_stalls[t] = len(new)
        priority = score[t, page]
        requested[req] = True
        need = held + len(new) - B
        if need > 0:
            cand = np.flatnonzero(resident & ~requested)
            at = max(t - evict_lag, 0) // period * period
            known = priority if at == t else score[at, page]
            if at != t:
                known = np.where(np.isneginf(known) & np.isfinite(priority), np.inf, known)
            resident[cand[np.argpartition(known[cand], need - 1)[:need]]] = False
            held -= need
        resident[new] = True
        held += len(new)
        if k_pages and t % period == 0:
            absent = np.flatnonzero(~resident[:newest])
            want = best(absent, -priority[absent], k_pages * page_size)
            free = want[: max(B - held, 0)]
            rest = want[len(free) :]
            swap = np.flatnonzero(resident & ~requested)
            swap = best(swap, priority[swap], len(rest))
            m = min(len(rest), len(swap))
            gain = priority[rest[:m]] > priority[swap[:m]]
            swaps = m if gain.all() else int(np.argmin(gain))
            resident[swap[:swaps]] = False
            resident[free] = resident[rest[:swaps]] = True
            held += len(free)
            step_prefetched[t] = len(free) + swaps
        requested[req] = False
    return step_stalls, step_prefetched


# ---- simulators ----------------------------------------------------------------------------------


def test_score_policy_evicts_the_lowest_scoring_token():
    # Three slots hold pages 0, 1, 2; page 3 arrives and one must go; then page 1 is requested.
    s = make_streams([[[0, 1, 2], [3], [1]]], prompt_len=16 * 6 + 1)
    for at_step_1, refetch in (([5, 1, 9, 0, 0, 0, 0], 1), ([1, 5, 9, 0, 0, 0, 0], 0)):
        score = np.zeros((3, 7), np.float32)
        score[1] = at_step_1
        fast = learned.prefetch_sim(s, 3, score)
        assert fast[1].tolist() == [3, 1, refetch] and fast[2].tolist() == [3, 1, 0]
        assert fast[0].tolist() == [4, 2, 2] and fast[3].sum() == 0  # requests count the newest


def next_use(s, layer):
    """Belady as a priority `[step, id]`: minus the next step at or after each step that requests
    the id (`s.steps`: never again)."""
    upcoming = np.full(s.n_ids, s.steps)
    rows = np.empty((s.steps, s.n_ids), np.float32)
    for t in range(s.steps - 1, -1, -1):
        upcoming[s.step(layer, t)] = t
        rows[t] = -upcoming
    return rows


def test_belady_priorities_through_the_kernel_are_the_belady_kernel(tokens):
    # Catches a kernel that ranks by anything but the priorities it is given: farthest next use
    # first must give Belady's misses, which `test_policies` pins as optimal.
    ids = dataclasses.replace(tokens, unit="pages")  # one priority per id
    for slots in SLOTS:
        want = policies.simulate(tokens, "belady", slots)
        lru = policies.simulate(tokens, "lru", slots)
        for layer in range(tokens.layers):
            score = next_use(tokens, layer)
            _, miss, cold, _ = learned.prefetch_sim(ids, slots, score, layer=layer)
            assert (miss.sum(), cold.sum()) == (
                want.misses[:, layer].sum(),
                want.cold[:, layer].sum(),
            ), (slots, layer)
            assert miss.sum() < lru.misses[:, layer].sum()


@pytest.mark.parametrize(
    "k, lag, period", [(0, 0, 1), (1, 0, 1), (2, 0, 1), (1, 1, 1), (0, 1, 4), (1, 1, 4), (4, 1, 2)]
)
def test_the_kernel_follows_the_reference_simulator(tokens, k, lag, period):
    # Random real-valued priorities have no ties between pages, so the reference's unordered
    # selection and the kernel's ordered one must agree step by step.
    score = random_score(tokens)
    for slots in SLOTS:
        for layer in range(tokens.layers):
            want = reference_prefetch_sim(tokens, layer, slots, score, k, lag, period)
            got = learned.prefetch_sim(
                tokens, slots, score, k, layer=layer, evict_lag=lag, period=period
            )
            assert np.array_equal(got[1], want[0]), (slots, layer)
            assert np.array_equal(got[3], want[1]), (slots, layer)
            assert (got[2] <= got[1]).all()
            assert got[2].sum() <= accounting.cold_ids(tokens)[layer]
            if k == 0:
                assert got[2].sum() == accounting.cold_ids(tokens)[layer]
    assert k == 0 or got[3].sum() > 0


def test_ties_between_pages_go_to_the_lowest_id():
    # Equal priorities everywhere: page 0 goes first, then page 1, so page 2 is still cached.
    s = make_streams([[[0, 1], [2], [0], [2]]], prompt_len=16 * 6 + 1)
    score = np.zeros((4, 7), np.float32)
    assert learned.prefetch_sim(s, 2, score)[1].tolist() == [2, 1, 1, 0]


def test_prefetch_brings_in_a_high_scoring_page_before_it_is_requested():
    # Two slots; step 0 uses page 0, step 1 uses page 2, whose score was high from step 0 on.
    s = make_streams([[[0], [2]]], prompt_len=16 * 6 + 1)
    score = np.zeros((2, 7), np.float32)
    score[:, 2] = 5
    _, miss, cold, fetched = learned.prefetch_sim(s, 2, score, 0)
    assert (miss.sum(), cold.sum(), fetched.sum()) == (2, 2, 0)  # no prefetch: both stall
    _, miss, cold, fetched = learned.prefetch_sim(s, 2, score, 1)
    assert (miss.sum(), cold.sum(), fetched.sum()) == (1, 1, 1)  # page 2 came in after step 0
    assert accounting.cold_ids(s)[0] == 2  # compulsory ids: more than the cold misses


def test_prefetch_swaps_only_for_a_better_page():
    # Pages 1 and 2 fill both slots. After step 1, which uses page 1 only, page 3 may replace
    # the idle page 2 (priority 2) only if it outranks it; a tie is not enough.
    s = make_streams([[[1, 2], [1]]], prompt_len=16 * 6 + 1)
    for score_3, swapped in ((2.0, 0), (2.5, 1)):
        score = np.tile(np.array([-9, 1, 2, score_3, -9, -9, -9], np.float32), (2, 1))
        _, miss, _, fetched = learned.prefetch_sim(s, 2, score, 1)
        assert miss.tolist() == [2, 0] and fetched.tolist() == [0, swapped]


def test_prefetch_with_a_lag_evicts_by_the_priorities_of_the_step_before(tokens):
    # Catches a lag that also delays the prefetch, or a lagged eviction that reads the present.
    score = random_score(tokens)
    run = lambda sc, k, **kw: [a.tolist() for a in learned.prefetch_sim(tokens, 160, sc, k, **kw)]  # noqa: E731
    assert run(score, 1, evict_lag=0) == run(score, 1) != run(score, 1, evict_lag=1)
    shifted = np.concatenate([score[:1], score[:-1]])  # every step sees the step before
    assert run(shifted, 0) == run(score, 0, evict_lag=1)
    # Called every 4 steps: prefetches only then, and a miss evicts by the last call's values.
    fetched = np.array(run(score, 1, evict_lag=1, period=4)[3])
    assert fetched[::4].sum() > 0 and fetched.reshape(-1, 4)[:, 1:].sum() == 0
    held = np.repeat(score[::4], 4, axis=0)
    assert run(held, 0, evict_lag=1) == run(score, 0, evict_lag=1, period=4)


def test_simulators_reject_a_cache_smaller_than_one_step_and_bad_priorities(tokens):
    score = random_score(tokens)
    with pytest.raises(ValueError, match="cannot hold"):
        learned.prefetch_sim(tokens, 64, score)
    with pytest.raises(ValueError, match="NaN"):
        learned.prefetch_sim(tokens, 160, np.full_like(score, np.nan))
    with pytest.raises(ValueError, match="cover"):
        learned.prefetch_sim(tokens, 160, score[:, :3])


# ---- features and the fit ------------------------------------------------------------------------


def hand_trace(tmp_path, picks, scores):
    """A one-layer trace whose step t selects `picks[t]` (historical pages) with `scores`."""
    steps, pages = scores.shape
    prompt_len = 16 * (pages - 1) + 1  # the newest page is the last one throughout
    quest = np.array([[*p, pages - 1] for p in picks], np.int32).reshape(steps, 1, 1, -1)
    meta = {"request_id": "hand", "prompt_len": prompt_len, "page_size": 16, "num_layers": 1}
    meta |= {"num_kv_heads": 2, "head_dim": 16}
    arrays = {"quest": quest, "tokens": np.zeros(steps, np.int32)}
    arrays["quest_scores"] = scores.reshape(steps, 1, pages).astype(np.float16)
    path = write_trace(tmp_path / "hand", meta, arrays)
    return traces.load_streams(path), traces.load_scores(path)


def test_page_features_use_only_the_past_and_label_the_next_selection(tmp_path):
    scores = np.tile(np.array([3.0, 2.0, 1.0, 0.5]), (4, 1))
    s, sc = hand_trace(tmp_path, [[0], [1], [0], [2]], scores)
    feats, selected, seen, gap = learned.page_features(s, sc, 0)
    assert feats.shape == (4, 4, 5) and feats.dtype == np.float32
    assert selected[:, :3].argmax(1).tolist() == [0, 1, 0, 2] and selected[:, 3].all()
    assert seen[:, 0].tolist() == [False, True, True, True] and seen[:, 2].tolist() == [False] * 4
    assert gap[0, 0] == 2 and gap[1, 0] == 1 and gap[2, 0] > 4  # page 0: again at step 2 only
    assert feats[2, 1, 2] == np.float32(np.log1p(1))  # steps since page 1 was selected (step 1)
    assert feats[3, 0, 3] == np.float32(np.log1p(2))  # page 0 was selected twice before step 3
    assert feats[0, 0, 0] == np.float32(np.log2(1 / 127))  # the best score has rank 0
    assert feats[0, 1, 4] == np.float32(np.log1p(2))  # page 1 is two pages from the newest


def test_page_features_do_not_depend_on_later_steps(tmp_path):
    rng = np.random.default_rng(8)
    steps, pages, same = 14, 140, 6  # the hand trace keeps one newest page for 15 steps
    feats = []
    for name in ("a", "b"):  # the same first `same` steps, then different scores and selections
        scores = np.random.default_rng(5).normal(size=(steps, pages))
        scores[same:] = rng.normal(size=(steps - same, pages))
        picks = np.argsort(-scores[:, :-1], axis=1)[:, :127]
        s, sc = hand_trace(tmp_path / name, picks, scores)
        feats.append([learned.page_features(s, sc, 0, period=p)[0] for p in (1, 4)])
    for a, b in zip(*feats, strict=True):
        assert np.array_equal(a[:same], b[:same]) and not np.array_equal(a[same:], b[same:])


def test_page_features_with_a_period_smooth_at_the_call_steps_only(tmp_path):
    rng = np.random.default_rng(6)
    steps, pages, period = 12, 140, 4
    scores = rng.normal(size=(steps, pages))
    picks = np.argsort(-scores[:, :-1], axis=1)[:, :127]
    s, sc = hand_trace(tmp_path, picks, scores)
    every, held = learned.page_features(s, sc, 0)[0], learned.page_features(s, sc, 0, period=4)[0]
    off = np.arange(steps) % period != 0
    assert np.array_equal(every[off], held[off])
    assert np.array_equal(every[..., [0, 2, 3, 4]], held[..., [0, 2, 3, 4]])
    want = learned.smooth(np.asarray(sc[::period, 0]), learned.EMA**period)
    rank = np.argsort(np.argsort(-want, axis=1, kind="stable"), axis=1)
    assert np.allclose(held[::period, :, 1], np.log2((rank + 1) / 127))


def test_page_features_one_step_at_a_time_are_the_traces(books):
    # A policy running beside the decode sees one step's scores and then its selection: it must
    # compute the rows the fit was trained on, bit for bit.
    streams = traces.load_streams(books / "pg19-dev-00")
    scores = traces.load_scores(books / "pg19-dev-00")
    for layer in range(streams.layers):
        want = learned.page_features(streams, scores, layer)[0]
        online = learned.Features()
        for t in range(streams.steps):
            row = np.asarray(scores[t, layer], np.float32)
            n = int(np.isfinite(row).sum())
            assert np.array_equal(online.step(row[:n]), want[t, :n]), (layer, t)
            online.selected(streams.step(layer, t))


def test_linear_fit_recovers_known_weights():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40_000, 3)).astype(np.float32)
    y = x @ np.array([1.5, -2.0, 0.25]) + 4 + 0.1 * rng.normal(size=len(x))
    w = learned.fit_linear(x, y, ridge=1e-8)
    assert w.dtype == np.float32 and np.allclose(w, [1.5, -2.0, 0.25, 4], atol=0.02)


def test_priority_is_minus_the_predicted_wait_and_minus_infinity_for_missing_pages():
    feats = np.array([[[1.0, 2.0], [3.0, 4.0]]], np.float32)
    exists = np.array([[True, False]])
    got = learned.priority(feats, exists, [0.5, -1.0, 2.0])
    assert got.dtype == np.float32 and got.tolist() == [[-0.5, -np.inf]]


def test_training_rows_are_drawn_from_a_seed(books):
    s = traces.load_streams(books / "pg19-dev-00")
    parts = learned.page_features(s, traces.load_scores(books / "pg19-dev-00"), 1)
    a = learned.training_rows(*parts, np.random.default_rng(3), sample=100)
    b = learned.training_rows(*parts, np.random.default_rng(3), sample=100)
    c = learned.training_rows(*parts, np.random.default_rng(4), sample=100)
    assert len(a[0]) == 100 and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])
    assert (a[1] >= 1).all()  # the wait is counted from the next step on


@pytest.mark.parametrize("steps", [60, 100, 127, 128, 136])
def test_a_trace_shorter_than_the_edge_gives_no_training_rows(steps):
    # Up to EDGE + 8 steps no step is both past the start and EDGE steps before the end.
    shape = (steps, 5)
    seen, selected = np.ones(shape, bool), np.zeros(shape, bool)
    feats, gap = np.zeros((*shape, 5), np.float32), np.ones(shape, np.int64)
    x, y = learned.training_rows(feats, selected, seen, gap, np.random.default_rng(0))
    assert len(x) == len(y) == 0
    with pytest.raises(ValueError, match="too short"):
        learned.fit_wait(x, y)


@pytest.fixture(scope="module")
def model(books):
    return learned.fit(books, split=False)


def test_the_fit_is_reproducible_from_its_seed(books, model, tmp_path):
    assert model["dev"] == ["pg19-dev-00", "pg19-dev-01", "pg19-dev-02"]
    assert set(model["weights"]) == {"all", *model["dev"]} and model["layers"] == 2
    assert model == learned.fit(books, split=False)  # same books, same seed: the same numbers
    assert model == learned.fit(books, split=False, jobs=2)  # ... in worker processes too
    other = learned.fit(books, split=False, seed=1)
    assert other["weights"]["all"] != model["weights"]["all"]
    assert model["weights"]["all"] != model["weights"]["pg19-dev-00"]  # fitted without a book
    two = learned.fit(books, ["pg19-dev-01", "pg19-dev-02"], split=False)
    assert two["weights"]["all"] != model["weights"]["pg19-dev-00"]  # the draw depends on order
    path = learned.write_fit(tmp_path / "fit" / "linear.json", model)
    assert learned.read_fit(path) == model
    stored = np.asarray(learned.read_fit(path)["weights"]["all"], np.float32)
    assert np.array_equal(stored, np.asarray(model["weights"]["all"]).astype(np.float32))
    with pytest.raises(FileExistsError):
        learned.write_fit(path, model)
    with pytest.raises(ValueError, match="not a learned-eviction fit"):
        learned.check_fit(model | {"features": ["score_rank"]})
    with pytest.raises(FileNotFoundError):
        learned.fit(tmp_path)


def test_the_fit_weights_match_a_fit_by_hand(books, model):
    # weights["all"] of layer 1: rows drawn book after book from one generator, one ridge fit.
    rng = np.random.default_rng(0 + 1)
    x, gap = [], []
    for name in model["dev"]:
        s, sc = traces.load_streams(books / name), traces.load_scores(books / name)
        rows = learned.training_rows(*learned.page_features(s, sc, 1), rng)
        x.append(rows[0])
        gap.append(rows[1])
    want = learned.fit_linear(np.concatenate(x), np.log1p(np.minimum(np.concatenate(gap), 256)))
    assert np.array_equal(np.asarray(model["weights"]["all"][1], np.float32), want)


# ---- replay --------------------------------------------------------------------------------------

BUDGETS = (128, 160)


def replay(books, out, model, request="pg19-test-00", block="1b", **options):
    fit_file = out / "linear.json"
    if not fit_file.exists():
        learned.write_fit(fit_file, model)
    options = {"budgets": BUDGETS, "methods": ("lru", "linear")} | options
    return learned.run(request, out, block=block, traces_dir=books, fit_file=fit_file, **options)


def test_replay_writes_a_valid_result_with_the_prefetch_identities(books, model, tmp_path):
    path = replay(books, tmp_path, model)
    assert path == tmp_path / "replay" / "1b" / "pg19-test-00.json"
    doc = results.read(path)  # validates
    tok = traces.load_streams(books / "pg19-test-00").tokens()
    assert (doc["unit"], doc["trace_sha256"]) == ("tokens", tok.trace_id)
    assert doc["scores_sha256"] == traces.scores_id(books / "pg19-test-00")
    assert doc["fit_sha256"] == results.file_sha256(tmp_path / "linear.json")
    rows = {(r["method"], r["budget"], r["variant"]): r for r in doc["rows"]}
    assert set(rows) == {
        (m, b, v)
        for b in BUDGETS
        for m, v in (("lru", "default"), ("linear", "k0"), ("linear", "k1"))
    }
    compulsory = int(accounting.cold_ids(tok).sum())
    for budget in BUDGETS:
        lru = policies.simulate(tok, "lru", budget)
        row = rows["lru", budget, "default"]
        assert (row["requests"], row["misses"], row["cold"]) == lru.totals()
        for (_, b, _), r in rows.items():
            if b != budget:
                continue
            assert r["requests"] == row["requests"] and r["compulsory"] == compulsory
            assert r["transfers"] == r["misses"] + r["prefetched"]
            assert r["cold"] <= r["misses"] <= r["transfers"] and r["cold"] <= compulsory
        for key in (("lru", budget, "default"), ("linear", budget, "k0")):
            assert rows[key]["prefetched"] == 0 and rows[key]["cold"] == compulsory
        assert rows["linear", budget, "k1"]["prefetched"] > 0
        # The weights the replay used: the fit on all development books.
        s, sc = (
            traces.load_streams(books / "pg19-test-00"),
            traces.load_scores(books / "pg19-test-00"),
        )
        misses = 0
        for layer in range(2):
            score = learned.priority(
                learned.page_features(s, sc, layer)[0],
                np.isfinite(np.asarray(sc[:, layer])),
                model["weights"]["all"][layer],
            )
            misses += learned.prefetch_sim(tok, budget, score, 1, layer=layer)[1].sum()
        assert rows["linear", budget, "k1"]["misses"] == misses
    with pytest.raises(FileExistsError):
        replay(books, tmp_path, model)
    assert results.read(replay(books, tmp_path, model, force=True, jobs=2)) == doc
    with pytest.raises(ValueError, match="multiple of 16"):
        replay(books, tmp_path, model, budgets=(130,), force=True)
    with pytest.raises(FileNotFoundError, match="no such fit file"):  # a named fit is never made
        learned.run("pg19-test-00", tmp_path / "x", traces_dir=books, fit_file=tmp_path / "typo")
    assert not (tmp_path / "typo").exists()


def test_a_development_book_is_ranked_by_the_fit_without_it(books, model, tmp_path):
    doc = results.read(replay(books, tmp_path, model, "pg19-dev-01", "1b-dev", pages=(0,)))
    assert doc["block"] == "1b-dev"
    s, sc = traces.load_streams(books / "pg19-dev-01"), traces.load_scores(books / "pg19-dev-01")
    tok = s.tokens()

    def misses(name):
        total = 0
        for layer in range(2):
            feats = learned.page_features(s, sc, layer)[0]
            exists = np.isfinite(np.asarray(sc[:, layer]))
            score = learned.priority(feats, exists, model["weights"][name][layer])
            total += learned.prefetch_sim(tok, 128, score, layer=layer)[1].sum()
        return total

    row = next(r for r in doc["rows"] if (r["method"], r["budget"]) == ("linear", 128))
    assert row["misses"] == misses("pg19-dev-01")
    with pytest.raises(ValueError, match="1b-dev is for the books the model was fitted on"):
        replay(books, tmp_path, model, "pg19-dev-01", "1b")
    with pytest.raises(ValueError, match="1b-dev is for the books the model was fitted on"):
        replay(books, tmp_path, model, "pg19-test-00", "1b-dev")
    with pytest.raises(ValueError, match="block must be"):
        replay(books, tmp_path, model, block="2")
    with pytest.raises(ValueError, match="methods"):
        replay(books, tmp_path, model, methods=("fifo",))


def test_split_rows_replay_each_layer_at_its_fitted_budget(books, model, tmp_path):
    caps = {"128": [112 + 16, 144 - 16], "160": [128, 192]}
    with pytest.raises(ValueError, match="not a learned-eviction fit"):
        learned.check_fit(model | {"split": {"budgets": {"all": {"160": [128, 160]}}}})
    with_split = model | {"split": {"grid": [128, 256, 16], "budgets": {"all": caps}}}
    path = replay(books, tmp_path, with_split, pages=(1,), arrays=True)
    doc = results.read(path)
    rows = {(r["method"], r["budget"], r["variant"]): r for r in doc["rows"]}
    assert len(rows) == 8 and {v for _, _, v in rows} == {"default", "split", "k1", "k1+split"}
    tok = traces.load_streams(books / "pg19-test-00").tokens()
    lru = policies.simulate(tok, "lru", caps["160"])
    assert rows["lru", 160, "split"]["misses"] == lru.totals()[1]
    assert rows["lru", 128, "split"] == rows["lru", 128, "default"] | {"variant": "split"}
    assert rows["linear", 160, "k1+split"]["misses"] != rows["linear", 160, "k1"]["misses"]

    side = results.read_arrays(path, doc)  # per step and layer; sums are checked against the rows
    at = side["rows"].index(("lru", 160, "split"))
    assert side["capacity"][at].tolist() == caps["160"]
    assert np.array_equal(side["counts"]["misses"][at], lru.misses)
    assert side["counts"]["prefetched"][at].sum() == 0
    assert side["settings"] == {"record_bytes": 2 * 2 * 16 * 2}
    assert len(side["rows"]) == 8  # --arrays: every row


def test_the_split_is_fitted_on_the_development_books_lru_curves(books):
    model = learned.fit(books, budgets=(160,), grid=(128, 256, 16))
    split = model["split"]["budgets"]
    assert set(split) == {"all", *model["dev"]} and model["split"]["grid"] == [128, 256, 16]
    grid = layer_budgets.capacity_grid(128, 256, 16).tolist()
    curves = np.zeros((2, len(grid)), np.int64)
    for name in model["dev"][1:]:  # the split for the first book: the other books' curves
        tok = traces.load_streams(books / name).tokens()
        curves += np.stack([policies.simulate(tok, "lru", b).misses.sum(0) for b in grid], 1)
    caps = split["pg19-dev-00"]["160"]
    assert sum(caps) == 2 * 160 and min(caps) >= 128
    at = [grid.index(c) for c in caps]
    best = min(curves[0, i] + curves[1, 4 - i] for i in range(5))  # 2 layers share 4 steps
    assert curves[0, at[0]] + curves[1, at[1]] == best
    every = layer_budgets.capacity_grid(*learned.SPLIT_GRID)
    assert every[:2].tolist() == [2048, 2304] and every[-1] == 16384


def test_cli_fits_then_replays_and_reports_bad_input(books, tmp_path, capsys):
    argv = ["--block", "1b", "--traces", str(books), "--out", str(tmp_path), "--no-split"]
    argv += ["--budgets", "128", "--pages", "0", "1", "--methods", "lru", "linear"]
    assert learned.main(argv) == 0
    out = tmp_path / "replay" / "1b" / "pg19-test-00.json"
    assert capsys.readouterr().out.strip() == str(out)
    fit_file = learned.fit_path(tmp_path)
    assert json.loads(fit_file.read_text())["dev"] == learned.dev_requests(books)
    rows = [(r["method"], r["variant"]) for r in results.read(out)["rows"]]
    assert rows == [("lru", "default"), ("linear", "k0"), ("linear", "k1")]
    assert learned.main(argv) == 1  # refuses to overwrite
    assert "exists" in capsys.readouterr().err
    assert learned.main([*argv, "--force", "--request", "pg19-test-99"]) == 1  # no such trace
    fresh = [a if a != str(tmp_path) else str(tmp_path / "fresh") for a in argv]
    assert learned.main([*fresh, "--request", "pg19-test-99"]) == 1
    assert learned.main([*fresh, "--compare", "gbt"]) == 1  # 1b-dev only
    assert not learned.fit_path(tmp_path / "fresh").exists()  # refused before any fit
    dev = [a if a != "1b" else "1b-dev" for a in argv]
    assert learned.main([*dev, "--request", "pg19-dev-02"]) == 0
    assert (tmp_path / "replay" / "1b-dev" / "pg19-dev-02.json").exists()


def test_a_trace_without_scores_is_refused(tmp_path, model):
    make_trace(9, 200, 2, 40, tmp_path / "pg19-test-01", scores=False)
    learned.write_fit(tmp_path / "linear.json", model)
    with pytest.raises(traces.MissingScores):
        learned.run(
            "pg19-test-01", tmp_path, traces_dir=tmp_path, fit_file=tmp_path / "linear.json"
        )


# ---- other model types and the step-time model ---------------------------------------------------


def test_logistic_fit_recovers_known_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60_000, 2)).astype(np.float32)
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-(2 * x[:, 0] - x[:, 1] + 0.5)))).astype(np.float64)
    assert np.allclose(learned.fit_logistic(x, y, ridge=1e-6), [2, -1, 0.5], atol=0.08)


@pytest.mark.parametrize("name", learned.COMPARE)
def test_every_model_type_ranks_pages_that_come_back_sooner_higher(name):
    if name == "mlp":
        pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20_000, 5)).astype(np.float32)
    gap = np.exp(2.5 + 1.5 * x[:, 0] + 0.3 * rng.normal(size=len(x))).astype(np.int64)  # the wait
    keep = np.random.default_rng(0).permutation(len(x))
    predict = learned.fit_model(name, x, gap, keep)
    value = np.asarray(predict(x), np.float64)
    assert value.shape == (len(x),)
    assert value[gap <= 8].mean() > value[gap >= 64].mean()
    assert np.corrcoef(value, -x[:, 0])[0, 1] > 0.8
    again = learned.fit_model(name, x, gap, keep)
    assert np.array_equal(np.asarray(again(x[:100])), np.asarray(predict(x[:100])))
    assert np.asarray(predict(x[:100].astype(np.float64))).shape == (100,)
    with pytest.raises(ValueError, match="unknown model"):
        learned.fit_model("forest", x, gap, keep)


def test_step_time_charges_demand_fetches_and_only_the_prefetch_compute_cannot_hide():
    # Catches a prefetch charged in full, a demand fetch hidden behind compute, or requests
    # not summed.
    steps = learned.WARM + 4
    stalls = np.zeros((2, 1, 2, 1, steps), np.int32)  # [layer, book, column, budget, step]
    prefetched = np.zeros_like(stalls)
    stalls[0, 0, 0, 0, learned.WARM :] = 10  # column 0: 10 tokens missed at layer 0 every step
    prefetched[1, 0, 1, 0, learned.WARM :] = 1000  # column 1: 1000 tokens prefetched per step
    record, compute, overhead = 2048, 2.0, 0.5
    bandwidth = record * 1000.0  # 1000 tokens take 1 s
    t = learned.step_times(stalls, prefetched, 1, compute, overhead, bandwidth, record)
    assert np.allclose(t[:, 0], [2.0 + 0.5 + 0.01, 2.0])  # 1.5 s of prefetch hide behind 2 s
    t = learned.step_times(stalls, prefetched, 2, compute, overhead, bandwidth, record)
    assert np.allclose(t[:, 0], [2.0 + 0.5 + 0.02, 2.0 + 0.5])  # 2000 tokens: 0.5 s beyond


@pytest.fixture(scope="module")
def wide(tmp_path_factory):
    """Two traces with more pages than Quest's selection cut."""
    root = tmp_path_factory.mktemp("wide")
    for seed, name in enumerate(("a", "b")):
        make_trace(seed, 160, 1, 140, root / name)
    return root


def test_step_priorities_are_what_their_names_say(wide):
    own, other = str(wide / "a"), str(wide / "b")
    s, sc = traces.load_streams(wide / "a"), np.asarray(traces.load_scores(wide / "a")[:, 0])
    score = learned.step_priority("score", 4, 0, own)
    assert np.array_equal(score, learned.sampled_score(sc, 4))
    assert np.array_equal(score[::4], learned.smooth(sc[::4], 0.8**4))
    assert np.array_equal(score[1::4], learned.smooth(sc, 0.8)[1::4])
    # The fitted model: this trace ranked by a fit on the other, drawn with its own generator.
    o = traces.load_streams(wide / "b"), traces.load_scores(wide / "b")
    x, g = learned.training_rows(*learned.page_features(*o, 0, period=2), np.random.default_rng(7))
    mine = learned.page_features(s, sc, 0, period=2)[0]
    want = learned.priority(mine, np.isfinite(sc), learned.fit_wait(x, g))
    got = learned.step_priority("linear", 2, 0, own, [other], seed=7)
    assert got.dtype == np.float32 and np.array_equal(got, want)
    with pytest.raises(ValueError, match="unknown step-time model"):
        learned.step_priority("oracle", 1, 0, own)


def test_the_model_comparison_and_the_step_time_grid_replay_a_development_book(
    books, model, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(learned, "BUDGETS", BUDGETS)
    caps = {"128": [128, 128], "160": [144, 176]}
    split = {"grid": [112, 256, 16], "budgets": {name: caps for name in model["weights"]}}
    paths = []
    for request in model["dev"]:
        paths.append(
            replay(
                books,
                tmp_path,
                model | {"split": split},
                request,
                "1b-dev",
                pages=(0,),
                compare=("logit", "gbt_dist") if request == "pg19-dev-00" else (),
                steptime=("linear", "score"),
            )
        )
    doc = results.read(paths[0])
    rows = {(r["method"], r["budget"], r["variant"]): r for r in doc["rows"]}
    grid = {
        (m, b, f"k{k}+split+every{p}")
        for m in ("score", "linear")
        for b in BUDGETS
        for k in (1, 2, 4, 8)
        for p in (1, 2, 4)
    }
    base = {("lru", b, v) for b in BUDGETS for v in ("default", "split")}
    base |= {("linear", b, v) for b in BUDGETS for v in ("k0", "k0+split")}
    compared = {(m, b, "k0") for m in ("logit", "gbt_dist") for b in BUDGETS}
    assert set(rows) == grid | base | compared
    tok = traces.load_streams(books / "pg19-dev-00").tokens()
    lru = policies.simulate(tok, "lru", BUDGETS[0]).totals()[1]
    for name in ("logit", "gbt_dist"):
        r = rows[name, BUDGETS[0], "k0"]
        assert r["prefetched"] == 0 and r["cold"] == r["compulsory"] and r["misses"] != lru
    for (_, _, v), r in rows.items():
        if "every" in v:
            assert 0 < r["prefetched"] <= 200 * 2 * 8 * 16 // int(v[-1]) + 16 * 8 * 2
    with pytest.raises(ValueError, match="for block 1b-dev"):
        replay(books, tmp_path, model, steptime=("score",))
    with pytest.raises(ValueError, match="needs LRU and the split"):
        replay(books, tmp_path / "plain", model, "pg19-dev-00", "1b-dev", steptime=("score",))
    with pytest.raises(ValueError, match="compare takes"):
        replay(books, tmp_path, model, "pg19-dev-00", "1b-dev", compare=("forest",), force=True)

    # The sidecar holds what the table reads, and the table is the step-time model on it.
    side = results.read_arrays(paths[0], doc)
    assert set(side["rows"]) == grid | {
        ("lru", b, v) for b in BUDGETS for v in ("default", "split")
    }
    assert side["settings"]["timing"]["cost_ms"]["linear"] == list(learned.MODEL_COST_MS["linear"])
    assert side["settings"]["steptime"] == ["linear", "score"]
    assert learned.step_time_table(paths, "score")[4].shape == (14, 2)
    assert set(side["settings"]["timing"]) == set(results.TIMING)
    table = learned.step_time_table(paths, "linear")
    assert list(table) == list(learned.BATCHES) and table[1].shape == (14, 2)
    misses = policies.simulate(tok, "lru", BUDGETS[1]).misses[learned.WARM :]  # [step, layer]
    record = accounting.record_bytes(tok.meta)
    by_hand = 12e-3 + ((misses > 0) * 50e-6 + misses * record / 10.5e9).sum(1).mean()
    assert np.isclose(table[1][0, 1], 1e3 * by_hand)  # one request, LRU, equal split
    cost = np.array(learned.MODEL_COST_MS["linear"])
    free = learned.step_time_table(paths, "linear", cost_ms=[0.0] * 7)
    assert np.allclose(table[64][2:] - free[64][2:], (cost[-1] / np.repeat([1, 2, 4], 4))[:, None])
    assert np.allclose(table[64][:2], free[64][:2])  # LRU pays no policy cost
    # The printed report: per requests and budget, LRU with the split against the fastest setting.
    lines = learned.step_time_report(paths, ["linear", "score"]).splitlines()
    assert len(lines) == 2 * len(learned.BATCHES) * len(BUDGETS)
    lru, best = table[64][1, 1], table[64][2:, 1].min()
    assert lines[len(BUDGETS) * learned.BATCHES.index(64) + 1] == (
        f"step time 64 requests, {BUDGETS[1]} tokens: LRU + split {lru:.2f} ms, "
        f"linear {best:.2f} ms ({100 * (best / lru - 1):+.1f}%)"
    )
    score = learned.step_time_table(paths, "score")[1]
    assert lines[len(lines) // 2] == (
        f"step time  1 requests, {BUDGETS[0]} tokens: LRU + split {score[1, 0]:.2f} ms, "
        f"score {score[2:, 0].min():.2f} ms ({100 * (score[2:, 0].min() / score[1, 0] - 1):+.1f}%)"
    )
    # The command prints it once every development book has the grids, from all of them in the
    # fit's order, whichever books this call replayed; with a book missing it prints no table.
    dev = model["dev"]
    argv = ["--block", "1b-dev", "--traces", str(books), "--budgets", *map(str, BUDGETS)]
    argv += ["--pages", "0", "--methods", "lru", "linear", "--steptime", "linear", "score"]
    argv += ["--force", "--request", dev[-1]]
    capsys.readouterr()
    fit = ["--fit", str(tmp_path / "linear.json")]
    assert learned.main([*argv, *fit, "--out", str(tmp_path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[1:] == learned.step_time_report(paths, ["linear", "score"]).splitlines()
    alone = tmp_path / "alone"
    learned.write_fit(alone / "linear.json", learned.read_fit(tmp_path / "linear.json"))
    assert learned.main([*argv, "--out", str(alone), "--fit", str(alone / "linear.json")]) == 0
    missing = " ".join(r for r in dev if r != dev[-1])
    assert capsys.readouterr().out.splitlines()[1:] == [
        f"no step-time table: {missing} not replayed with these models"
    ]


def one_pass_rows_and_draws(books, dev, layer, seed=0):
    """One pass over all books for one layer: one generator draws every book's training rows, then
    for each book in order the subsets of its trees (same target), trees (wait) and network.
    Returns each book's `(inputs, waits, {model: subset})` for the fit on the other books."""
    rng = np.random.default_rng(seed + layer)
    rows = []
    for name in dev:
        s, sc = traces.load_streams(books / name), traces.load_scores(books / name)
        rows.append(learned.training_rows(*learned.page_features(s, sc, layer), rng))
    out = {}
    for i, name in enumerate(dev):
        x = np.concatenate([f for j, (f, _) in enumerate(rows) if j != i])
        gap = np.concatenate([g for j, (_, g) in enumerate(rows) if j != i])
        draws = {m: rng.permutation(len(x))[: learned.TRAIN] for m in ("gbt", "gbt_dist", "mlp")}
        out[name] = x, gap, draws
    return out


def test_the_model_comparison_draws_its_rows_as_one_pass_over_all_books(
    books, model, tmp_path, monkeypatch
):
    monkeypatch.setattr(learned, "TRAIN", 300)  # fewer than the rows, so the subset matters
    # Catches a generator that is reseeded per book or model, or not advanced past the books
    # before: the last book's trees must see the subset a single pass over all books gives them.
    request = model["dev"][-1]
    path = replay(
        books, tmp_path, model, request, "1b-dev", pages=(), methods=("lru",), compare=("gbt_dist",)
    )
    row = next(r for r in results.read(path)["rows"] if r["method"] == "gbt_dist")
    s, sc = traces.load_streams(books / request), traces.load_scores(books / request)
    tok, want = s.tokens(), 0
    for layer in range(2):
        x, gap, draws = one_pass_rows_and_draws(books, model["dev"], layer)[request]
        feats, _, seen, _ = learned.page_features(s, sc, layer)
        score = np.full(feats.shape[:2], -np.inf, np.float32)
        flat = feats[:, seen.any(0)].reshape(-1, 5)
        predict = learned.fit_model("gbt_dist", x, gap, draws["gbt_dist"])
        score[:, seen.any(0)] = predict(flat).reshape(len(feats), -1)
        want += learned.prefetch_sim(tok, row["budget"], score, layer=layer)[1].sum()
        first = learned.fit_model("gbt_dist", x, gap, draws["gbt"])  # another subset
        assert not np.array_equal(first(flat), predict(flat))
    assert row["misses"] == want


def test_development_traces_other_than_the_fitted_ones_are_refused(books, model, tmp_path):
    # Catches sibling traces read without a check: the comparison and the step-time grid fit on
    # the other development books, which must be the fitted ones and intact.
    import shutil

    moved = tmp_path / "traces"
    shutil.copytree(books, moved)
    shutil.rmtree(moved / "pg19-dev-02")
    make_trace(77, 200, 2, 40, moved / "pg19-dev-02")
    learned.write_fit(tmp_path / "linear.json", model)
    options = {"block": "1b-dev", "traces_dir": moved, "fit_file": tmp_path / "linear.json"}
    options |= {"budgets": BUDGETS, "methods": ("lru",), "pages": ()}
    learned.run("pg19-dev-00", tmp_path, **options)  # reads only its own trace
    with pytest.raises(ValueError, match="pg19-dev-02 is not the trace the model was fitted on"):
        learned.run("pg19-dev-00", tmp_path, **options, compare=("logit",), force=True)
    with pytest.raises(ValueError, match="pg19-dev-02 is not the trace the model was fitted on"):
        learned.run("pg19-dev-02", tmp_path, **options)
    scores = moved / "pg19-dev-01" / "quest_scores.npy"
    data = np.load(scores)
    data[5, 0, 0] += 1
    np.save(scores, data)  # a changed payload fails the checksums of the verified load
    with pytest.raises(ValueError):
        learned.run("pg19-dev-00", tmp_path, **options, compare=("logit",), force=True)
