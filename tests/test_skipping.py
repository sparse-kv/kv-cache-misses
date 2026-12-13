"""Block 3: the skip rule and its fixed-trace replay.

The golden counts pin the replay on fixed traces, step by step and layer by layer.
"""

from fractions import Fraction

import numpy as np
import pytest
from conftest import make_streams, make_trace

from kvmiss import prompts, results, skip_live, traces
from kvmiss.replay import policies, skipping
from kvmiss.replay.skipping import FIELDS, Rule, parse_rule

F = {name: i for i, name in enumerate(FIELDS)}
MASK = (1 << 64) - 1


def page_key_reference(seed: int, layer: int, step: int, page: int) -> int:
    """`skipping.page_key` in plain Python integers."""

    def mix(z):
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    h = mix((seed * 0x9E3779B97F4A7C15 + 1) & MASK)
    h = mix(h ^ (((layer + 1) * 0xD6E8FEB86659FD93) & MASK))
    h = mix(h ^ (((step + 1) * 0xA0761D6478BD642F) & MASK))
    return mix(h ^ (((page + 1) * 0xE7037ED1A0B428DB) & MASK))


@pytest.fixture(scope="module")
def long_dir(tmp_path_factory):
    """64 steps, 3 layers, 8 pages selected of about 40: small caches evict and reload."""
    return make_trace(0, 64, 3, 40, tmp_path_factory.mktemp("skip") / "syn-00")


@pytest.fixture(scope="module")
def long(long_dir):
    return traces.load_streams(long_dir)


# --- the rule ---------------------------------------------------------------------------------


def test_rule_names_and_validation():
    assert Rule().name == "lru" and parse_rule("lru") == parse_rule("none") == Rule()
    rule = parse_rule("score_1of2", 7)
    assert rule == Rule("score", Fraction(1, 2), 7) and rule.name == "score_1of2"
    assert parse_rule("random_2of4").name == "random_1of2"  # rates are reduced
    assert rule.as_dict() == {"name": "score_1of2", "mode": "score", "rate": [1, 2], "seed": 7}
    for bad in ("score", "score_3of2", "score_0of2", "best_1of2", "score_1of0", "score_xofy"):
        with pytest.raises(ValueError):
            parse_rule(bad)
    with pytest.raises(ValueError):
        Rule("none", Fraction(1, 2))


def test_page_key_is_the_documented_hash():
    cases = [(0, 0, 0, 0), (20261201, 47, 1023, 6317), (5, 0, 0, 1), (2**40, 3, 9, 1)]
    for case in cases:
        assert int(skipping.page_key(*case)) == page_key_reference(*case)
    assert int(skipping.page_key(5, 0, 0, 1)) == 12783418369202866090


def test_sticky_rule_names(mini):
    assert parse_rule("sticky_0.05") == Rule(bonus=0.05) and Rule(bonus=0.05).name == "sticky_0.05"
    both = Rule("score", Fraction(1, 4), 7, 0.1)
    assert both.name == "score_1of4+sticky_0.1" and parse_rule(both.name, 7) == both
    assert both.as_dict()["bonus"] == 0.1 and "bonus" not in Rule("score", Fraction(1, 4)).as_dict()
    every = Rule("score", Fraction(1, 4), 7, 0.1, "learned")
    assert every.name == "score_1of4+sticky_0.1+learned" and parse_rule(every.name, 7) == every
    assert parse_rule("learned") == Rule(evict="learned") and Rule(bonus=1e6).name == "sticky_1e06"
    assert parse_rule("sticky_1e06") == Rule(bonus=1e6)
    assert Rule(evict="learned").as_dict()["evict"] == "learned" and "evict" not in both.as_dict()
    for bad in (
        "sticky_0",
        "sticky_x",
        "score_1of2sticky_0.1",
        "sticky_0.1+score_1of2",
        "learned+sticky_0.1",
        "score_1of2+learned+learned",
        "score_1of2+",
    ):
        with pytest.raises(ValueError):
            parse_rule(bad)
    for bad in (dict(bonus=-0.1), dict(bonus=1e7), dict(evict="belady")):
        with pytest.raises(ValueError):
            Rule(**bad)
    for rule in (Rule(bonus=0.1), Rule(evict="learned")):  # the full model's levers only
        with pytest.raises(ValueError, match="full-model arms"):
            skipping.replay(mini, 4096, rule)


def test_hand_case():
    """Prompt of 64 tokens (pages 0-3). Step 0 selects pages 1, 2, 0 and the newest page 3."""
    streams = make_streams([[[1, 2, 0], [2, 1], [2, 1]]], 64)
    lru, mask = skipping.replay_layer(streams, 0, 256, Rule())
    # requests, misses, omitted, fetched, first fetches, eligible pages, omitted pages
    assert lru[:, :7].tolist() == [
        [64, 63, 0, 63, 63, 2, 0],  # all but the newest token; pages 1 and 2 are eligible
        [33, 0, 0, 0, 0, 0, 0],
        [34, 1, 0, 1, 1, 0, 0],  # token 64 was the newest at step 1 and never entered
    ]
    assert not mask.any()
    assert lru[0, F["miss_page0"]] == 16 and lru[0, F["miss_newest_page"]] == 15
    assert lru[0, F["miss_eligible"]] == 32 and lru[2, F["miss_newest_page"]] == 1
    # Half of 2 eligible pages: the lower-scoring one, page 2, is skipped. It was not inserted,
    # so the next step requests it again: one eligible page, credit 1 of 2, fetched.
    score, mask = skipping.replay_layer(streams, 0, 256, parse_rule("score_1of2"))
    assert score[:, :7].tolist() == [
        [64, 63, 16, 47, 47, 2, 1],
        [33, 16, 0, 16, 16, 1, 0],
        [34, 1, 0, 1, 1, 0, 0],
    ]
    assert mask.tolist() == [False, True] + [False] * 8
    assert score[0, F["omitted_never_fetched"]] == 16
    assert skipping.cold(score).tolist() == [63, 16, 1]
    # The random rule skips the page with the smaller hash: page 1 with seed 5.
    assert page_key_reference(5, 0, 0, 1) < page_key_reference(5, 0, 0, 2)
    _, mask = skipping.replay_layer(streams, 0, 256, parse_rule("random_1of2", 5))
    assert mask.tolist() == [True] + [False] * 9
    # Page 0, the newest page and partly cached pages are never skipped, whatever the rate.
    every, mask = skipping.replay_layer(streams, 0, 256, parse_rule("score_1of1"))
    assert mask.tolist() == [True, True, False, False, True, True, False, True, True, False]
    assert every[:, F["fetched"]].tolist() == [31, 0, 1]
    with pytest.raises(ValueError, match="fewer slots"):
        skipping.replay_layer(streams, 0, 62, Rule())
    with pytest.raises(ValueError, match="pages"):
        skipping.replay_layer(streams.tokens(), 0, 256, Rule())


# --- rate 0 is the LRU ------------------------------------------------------------------------


@pytest.mark.parametrize("trace,budgets", [("mini", (2048, 4096)), ("long", (128, 160, 256))])
def test_rate_zero_equals_lru_exactly(trace, budgets, request):
    streams = request.getfixturevalue(trace)
    for budget in budgets:
        got = skipping.replay(streams, budget, Rule())
        want = policies.simulate(streams.tokens(), "lru", budget)
        assert want.unit == "tokens"
        for name, have in (  # every step of every layer
            ("requests", got[..., F["requests"]]),
            ("misses", got[..., F["misses"]]),
            ("misses", got[..., F["fetched"]]),
            ("cold", skipping.cold(got)),
        ):
            assert np.array_equal(have, getattr(want, name)), (budget, name)
        assert not got[..., F["omitted"]].any() and not got[..., F["omitted_pages"]].any()


# --- golden counts on fixed traces ------------------------------------------------------------

# rule@budget -> totals in the order of FIELDS
GOLDEN_MINI = {
    "lru@2048": [130592, 24440, 0, 24440, 8396, 1505, 0, 88, 16, 256, 24080, 0],
    "score_1of2@2048": [130592, 25020, 12352, 12668, 6972, 1545, 772, 88, 16, 196, 24720, 7856],
    "random_1of2@2048": [130592, 27261, 13472, 13789, 7644, 1686, 842, 88, 16, 181, 26976, 7600],
    "lru@4096": [130592, 9240, 0, 9240, 8396, 570, 0, 88, 16, 16, 9120, 0],
    "score_1of2@4096": [130592, 14364, 7120, 7244, 7228, 891, 445, 88, 16, 4, 14256, 7104],
    "random_1of2@4096": [130592, 15452, 7664, 7788, 7676, 959, 479, 88, 16, 4, 15344, 7568],
    "score_1of4@4096": [130592, 10883, 2672, 8211, 7852, 672, 167, 88, 16, 27, 10752, 2608],
    "random_3of4@4096": [130592, 26876, 20064, 6812, 6812, 1673, 1254, 88, 16, 4, 26768, 20064],
    "score_1of1@4096": [130592, 128172, 128064, 108, 108, 8004, 8004, 88, 16, 4, 128064, 128064],
}
GOLDEN_LONG = {  # random rules with seed 7
    "lru@128": [23136, 2604, 0, 2604, 1138, 123, 0, 207, 64, 365, 1968, 0],
    "score_1of2@128": [23136, 3170, 1296, 1874, 994, 164, 81, 207, 64, 275, 2624, 834],
    "random_1of2@128": [23136, 3323, 1360, 1963, 1058, 172, 85, 207, 48, 316, 2752, 834],
    "score_1of10@128": [23136, 2716, 192, 2524, 1138, 129, 12, 207, 64, 381, 2064, 49],
    "random_1of1@128": [23136, 20178, 19936, 242, 242, 1246, 1246, 207, 32, 3, 19936, 19936],
    "score_1of2@160": [23136, 2364, 992, 1372, 1010, 126, 62, 207, 48, 93, 2016, 752],
    "random_1of2@256": [23136, 1958, 832, 1126, 1058, 105, 52, 207, 32, 39, 1680, 816],
}


@pytest.mark.parametrize(
    "trace,golden,seed", [("mini", GOLDEN_MINI, skipping.SEED), ("long", GOLDEN_LONG, 7)]
)
def test_counts_equal_the_golden_counts(trace, golden, seed, request):
    streams = request.getfixturevalue(trace)
    for key, want in golden.items():
        name, budget = key.split("@")
        got = skipping.replay(streams, int(budget), parse_rule(name, seed)).sum((0, 1)).tolist()
        assert got == want, key


def test_accounting_identities(long):
    for name in ("lru", "score_1of2", "random_1of4", "score_3of4"):
        rule = parse_rule(name, 3)
        counts = skipping.replay(long, 160, rule, jobs=2)
        total = skipping.totals(counts)
        assert total["misses"] == total["omitted"] + total["fetched"]
        assert total["omitted"] == 16 * total["omitted_pages"]
        assert total["miss_eligible"] == 16 * total["eligible_pages"]
        # The quota: per layer, exactly floor(p * eligible / q) pages are skipped.
        per_layer = counts.sum(0)
        p, q = rule.rate.numerator, rule.rate.denominator
        assert (
            per_layer[:, F["omitted_pages"]] == p * per_layer[:, F["eligible_pages"]] // q
        ).all()
        row = skipping.row(rule, 160, counts)
        assert row["cold"] == total["first_fetches"] + total["omitted_never_fetched"]
        assert (row["method"], row["budget"], row["variant"]) == (name, 160, "newest-extra")
    # Skipped tokens are requested again: skipping raises the raw misses and cuts the fetches.
    lru, skip = (
        skipping.totals(skipping.replay(long, 160, parse_rule(n))) for n in ("lru", "score_1of2")
    )
    assert skip["misses"] > lru["misses"] and skip["fetched"] < lru["fetched"]
    with pytest.raises(ValueError, match="fetched"):
        skipping.totals(np.array([10, 5, 1, 3, 0, 0, 0, 0, 0, 0, 5, 0]))


# --- the random arm ---------------------------------------------------------------------------


def test_random_arm_is_reproducible_from_its_seed(long):
    rule = parse_rule("random_1of2", skipping.SEED)
    first = [skipping.replay_layer(long, layer, 160, rule) for layer in range(long.layers)]
    again = [skipping.replay_layer(long, layer, 160, rule) for layer in range(long.layers)]
    other = [skipping.replay_layer(long, k, 160, parse_rule("random_1of2", 1)) for k in range(3)]
    for (counts, mask), (counts2, mask2) in zip(first, again, strict=True):
        assert np.array_equal(counts, counts2) and np.array_equal(mask, mask2)
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(first, other, strict=True))
    # The first step's choice is the eligible pages with the smallest hashes.
    counts, mask = first[1]
    step = long.step(1, 0)
    pages = step[:-1][step[:-1] != 0]  # everything is missing: all full pages but page 0
    keys = [page_key_reference(skipping.SEED, 1, 0, int(p)) for p in pages]
    k = int(counts[0, F["omitted_pages"]])
    chosen = set(pages[np.argsort(np.array(keys, np.uint64), kind="stable")[:k]].tolist())
    assert k == len(pages) // 2 and set(step[mask[: len(step)]].tolist()) == chosen


# --- the live state is the replay ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["lru", "score_1of2", "random_1of2"])
def test_state_fed_step_by_step_equals_the_replay(long, name):
    rule = parse_rule(name, skipping.SEED)
    state = skipping.State(long.layers, 160, long.prompt_len + long.steps, long.steps, rule, 16, 8)
    masks = [[] for _ in range(long.layers)]
    for t in range(long.steps):
        for layer in range(long.layers):
            masks[layer].append(state.step(layer, t, long.step(layer, t), long.prompt_len + t))
    assert np.array_equal(state.counts, skipping.replay(long, 160, rule))
    for layer in range(long.layers):
        want = skipping.replay_layer(long, layer, 160, rule)[1]
        assert np.array_equal(np.concatenate(masks[layer]), want)
    with pytest.raises(ValueError, match="built for 8"):
        state.step(0, 0, np.arange(9), 700)


def test_selections_are_the_recorded_pages(mini, mini_dir):
    quest = np.load(mini_dir / "quest.npy")[:, :, 0, :]
    assert np.array_equal(skip_live.selections(mini), quest)
    assert skip_live.selections(mini, 130).shape == (32, 2, 130)


# --- which requests are held out ------------------------------------------------------------------


def test_the_manifest_decides_what_is_held_out():
    other = (skipping.FROZEN, ["score_1of4"], None)
    assert len(skip_live.plan({"split": "validation"}, *other)[0]) == 2  # a dev request
    for row in [*({"split": s} for s in ("test", "multidomain", "sanity", "dev")), None]:
        with pytest.raises(ValueError, match="held-out"):  # None: not in the manifest
            skip_live.plan(row, *other)
    rows = {r["request_id"]: r for r in prompts.read_manifest()}  # the committed manifest
    dev = [r["request_id"] for r in rows.values() if r["split"] == skip_live.DEVELOPMENT]
    assert len(dev) == 10 and "pg19-dev-00" in dev and "pg19-test-00" not in dev
    assert rows["pg19-test-00"]["request_id"] == "pg19-test-00"
    assert prompts.request_row("absent") is None
    assert prompts.requests(split="validation") == [f"pg19-dev-{i:02d}" for i in range(10)]
    assert prompts.requests(split="test", workload="pg19") == [
        f"pg19-test-{i:02d}" for i in range(20)
    ]


# --- the replay command ---------------------------------------------------------------------------


def test_run_writes_a_valid_result_and_its_arrays(mini_dir, tmp_path):
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / "pg19-dev-00-mini").symlink_to(mini_dir)
    kwargs = dict(traces_dir=tmp_path / "traces")
    path = skipping.run("pg19-dev-00-mini", tmp_path / "out", **kwargs)
    assert path == tmp_path / "out" / "replay" / "3" / "pg19-dev-00-mini.json"
    doc = results.read(path)  # validates: misses = omitted + fetched, cold <= misses <= requests
    assert (doc["block"], doc["unit"]) == ("3", "tokens")
    assert doc["trace_sha256"] == traces.load_streams(mini_dir).trace_id
    rows = {(r["method"], r["budget"]): r for r in doc["rows"]}
    assert sorted(rows) == sorted(
        (m, b) for m in ("lru", "score_1of2", "random_1of2") for b in skipping.BUDGETS
    )
    for method in ("lru", "score_1of2", "random_1of2"):
        assert [rows[method, 4096][f] for f in FIELDS] == GOLDEN_MINI[f"{method}@4096"]
    for r in doc["rows"]:
        assert r["misses"] == r["omitted"] + r["fetched"] and r["variant"] == "newest-extra"
    arrays = results.read_arrays(path, doc)  # checks the hash and that the arrays sum to the rows
    assert set(arrays["counts"]) == set(skipping.ARRAYS)
    assert arrays["counts"]["misses"].shape == (12, 32, 2) and arrays["layers"].tolist() == [0, 1]
    assert arrays["capacity"][:, 0].tolist() == [b for b in skipping.BUDGETS for _ in range(3)]
    assert arrays["settings"]["rules"][2] == {
        "name": "random_1of2",
        "mode": "random",
        "rate": [1, 2],
        "seed": 20261201,
    }
    with pytest.raises(FileExistsError):
        skipping.run("pg19-dev-00-mini", tmp_path / "out", **kwargs)
    again = skipping.run("pg19-dev-00-mini", tmp_path / "again", jobs=2, **kwargs)
    assert results.read(again) == doc  # deterministic, the sidecar's hash included
    with pytest.raises(ValueError, match="block 3"):
        skipping.run("pg19-dev-00-mini", tmp_path / "other", block="1a", **kwargs)


def test_run_refuses_a_trace_wider_than_quest(long_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(skipping, "QUEST_BUDGET", 4 * traces.PAGE_SIZE)  # the trace selects 8
    with pytest.raises(ValueError, match="more pages per step than Quest"):
        skipping.run("syn-00", tmp_path, traces_dir=long_dir.parent)


def test_run_with_another_configuration_and_the_command_line(long_dir, tmp_path):
    config = skipping.FROZEN | {"seed": 7, "replay_capacities": [128, 256]}
    kwargs = dict(traces_dir=long_dir.parent, config=config)
    doc = results.read(skipping.run("syn-00", tmp_path / "api", **kwargs))
    rows = {f"{r['method']}@{r['budget']}": [r[f] for f in FIELDS] for r in doc["rows"]}
    assert len(rows) == 6
    for key in ("lru@128", "score_1of2@128", "random_1of2@128", "random_1of2@256"):
        assert rows[key] == GOLDEN_LONG[key], key
    assert [r.name for r in skipping.frozen_rules()] == ["lru", "score_1of2", "random_1of2"]
    shared = ["--traces", str(long_dir.parent), "--out", str(tmp_path)]
    assert skipping.main(["--request", "syn-00", *shared]) == 0
    doc = results.read(tmp_path / "replay" / "3" / "syn-00.json")
    assert sorted({r["budget"] for r in doc["rows"]}) == list(skipping.BUDGETS)
    assert skipping.main(["--request", "syn-00", *shared]) == 1  # exists
    assert skipping.main(["--request", "syn-00", *shared, "--force", "--jobs", "2"]) == 0
    assert skipping.main(["--request", "absent", *shared]) == 1
