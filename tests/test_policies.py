"""Block 1a: the classic eviction policies."""

import inspect
from functools import cache
from itertools import combinations

import numpy as np
import pytest
from conftest import make_streams, make_trace

from kvmiss import accounting, results, traces
from kvmiss.replay import policies
from kvmiss.replay.policies import POLICIES


def misses(policy, steps, slots, **options):
    """Per-step misses of one layer; `steps` holds one historical page, or a list, per step."""
    steps = [[x] if isinstance(x, int) else x for x in steps]
    streams = make_streams([steps], prompt_len=1000)
    return policies.simulate(streams, policy, slots, **options).misses[:, 0].tolist()


# --- hand-worked cases -------------------------------------------------------------------------

# Three slots, one page per step. After 1 2 3 1 the cache is full and page 1 was hit once.
SHARED = [1, 2, 3, 1, 4, 2, 5, 1]


@pytest.mark.parametrize(
    "policy, want",
    [
        # 4 evicts 2, 2 evicts 3, 5 evicts 1, so the last request of 1 misses.
        ("lru", [1, 1, 1, 0, 1, 1, 1, 1]),
        # Arrival order 1 2 3: 4 evicts 1, 2 still hits, 5 evicts 2, 1 misses.
        ("fifo", [1, 1, 1, 0, 1, 0, 1, 1]),
        # 4 evicts the latest arrival 3, 5 evicts 4; pages 1 and 2 never leave.
        ("lifo", [1, 1, 1, 0, 1, 0, 1, 0]),
        # 4 evicts 1 (just hit), 2 hits, 5 evicts 2, 1 misses.
        ("mru", [1, 1, 1, 0, 1, 0, 1, 1]),
        # Page 1 has two requests and stays; ties among the others go to the least recent.
        ("lfu", [1, 1, 1, 0, 1, 1, 1, 0]),
        # Page 1 is the only one with a second-to-last request, so it is evicted last.
        ("lru2", [1, 1, 1, 0, 1, 1, 1, 0]),
        # The hand clears page 1's bit and takes 2, then 3, then 1 (bit already cleared).
        ("clock", [1, 1, 1, 0, 1, 1, 1, 1]),
        # The hand clears page 1's bit once and then keeps moving toward newer pages: 2, 3, 4.
        ("sieve", [1, 1, 1, 0, 1, 1, 1, 0]),
        # No protected slot (3 * 5 // 16 = 0): a hit only moves to the newest end, as in LRU.
        ("2q_5of16", [1, 1, 1, 0, 1, 1, 1, 1]),
        # Two protected slots: page 1 is protected by its hit and regular pages go first.
        ("2q_11of16", [1, 1, 1, 0, 1, 1, 1, 0]),
        # 4 evicts 3 (never requested again), 5 evicts 2 (tie with 4: the smaller id).
        ("belady", [1, 1, 1, 0, 1, 0, 1, 0]),
    ],
)
def test_one_page_per_step(policy, want):
    assert misses(policy, SHARED, 3) == want


def test_lru2_keeps_the_history_of_evicted_pages():
    # Two slots. Page 2 is evicted and reloaded at step 4 with its first request remembered, so
    # at step 5 page 1 (second-to-last request at step 0) goes before page 2 (step 1), and 2 hits.
    steps = [1, 2, 1, 3, 2, 3, 2]
    assert misses("lru2", steps, 2) == [1, 1, 0, 1, 1, 1, 0]
    assert misses("lru", steps, 2) == [1, 1, 0, 1, 1, 0, 0]


def test_arrival_follows_rank_order_within_a_step():
    steps = [[1, 2, 3], [4], [2], [3], [1]]
    assert misses("fifo", steps, 3) == [3, 1, 0, 0, 1]  # 4 evicts 1, the best-ranked arrival
    assert misses("lifo", steps, 3) == [3, 1, 0, 1, 0]  # 4 evicts 3; then 3 evicts 4


def test_2q_full():
    # Four slots: A1in's share is 1, A1out holds 2 ids. Pages 1..4 fill A1in; 5 pushes 1 to
    # A1out; 1 and 2 return from A1out into Am; 6 and 7 push 4 and 5 out and trim 3 from A1out,
    # so 3 comes back as a new page; 1 hits in Am and becomes its most recent; 8 is new; 6 and 7
    # return from A1out, and with A1in at its share 7 evicts Am's least recent page, 2 (not 1,
    # because of the hit); 1 and 6 hit.
    steps = [1, 2, 3, 4, 5, 1, 2, 6, 7, 3, 1, 8, 6, 7, 1, 6]
    assert misses("2q_full", steps, 4) == [1] * 10 + [0, 1, 1, 1, 0, 0]


def test_s3fifo():
    # Four slots: S's share is 1, the ghost queue holds 3. Pages 1..4 fill S; 5 sends 1 to the
    # ghosts; 2 is hit once and 3 twice; 6 sends 2 to the ghosts (one hit is not enough); 7
    # promotes 3 to M and sends 4 to the ghosts; 1 returns from the ghosts into M; 3 hits; 8 is
    # new; 7 and 8 are hit twice each; 9 promotes both, leaving S empty, so M gives way: 3
    # (counter 3) is reinserted and 1 (counter 0) is dropped; 3 hits and 1 misses.
    steps = [1, 2, 3, 4, 5, 2, 3, 3, 6, 7, 1, 3, 8, 7, 7, 8, 8, 9, 3, 1]
    want = [1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1]
    assert misses("s3fifo", steps, 4) == want


def test_arc():
    # Two slots. 1 2 fill T1; the hit moves 1 to T2; 3 replaces 2 (to B1); 2 is a B1 ghost hit
    # (p = 1) and replaces 1 from T2 (to B2); 1 is a B2 ghost hit (p = 0) and replaces 3 from
    # T1; 3 is a B1 ghost hit (p = 1) and replaces 2 from T2; 1 hits; 4 is new and replaces 3;
    # 5 is new with a full directory (B2's oldest id is dropped) and replaces 1 from T2, since
    # |T1| = 1 is not above p; 4 hits; 1 is a B2 ghost hit (p = 0) and replaces 5; 4 hits.
    steps = [1, 2, 1, 3, 2, 1, 3, 1, 4, 5, 4, 1, 4]
    assert misses("arc", steps, 2) == [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0]


@pytest.mark.parametrize("policy", POLICIES)
def test_requested_pages_are_pinned(policy):
    # Three slots, pages 1 and 2 are hit while 4 misses: only page 3 can go, whatever the policy.
    assert misses(policy, [[1, 2, 3], [1, 2, 4], [1, 2], [3]], 3) == [3, 1, 0, 1]
    streams = make_streams([[[1, 2, 3], [1, 2, 4]]], prompt_len=1000)
    with pytest.raises(ValueError, match="cannot hold"):
        policies.simulate(streams, policy, 2)


# --- Bélády against exhaustive search ----------------------------------------------------------


def fewest_misses(streams, layer, slots) -> int:
    """The fewest misses any demand-only eviction sequence can reach, by exhaustive search."""
    steps = [
        frozenset(int(x) for x in streams.step(layer, t) if x != streams.newest[t])
        for t in range(streams.steps)
    ]

    @cache
    def best(t, cached):
        if t == len(steps):
            return 0
        missing = steps[t] - cached
        evictable = sorted(cached - steps[t])
        need = max(len(cached) + len(missing) - slots, 0)
        assert need <= len(evictable)
        return len(missing) + min(
            best(t + 1, (cached - frozenset(victims)) | missing)
            for victims in combinations(evictable, need)
        )

    return best(0, frozenset())


@pytest.mark.parametrize("seed", range(4))
def test_belady_is_optimal(tmp_path, seed):
    rng = np.random.default_rng(seed)
    layers = [[rng.choice(8, 3, replace=False).tolist() for _ in range(30)] for _ in range(2)]
    streams = make_streams(layers, prompt_len=1000)
    for slots in (3, 4, 5):
        got = policies.simulate(streams, "belady", slots).misses.sum(axis=0).tolist()
        assert got == [fewest_misses(streams, layer, slots) for layer in range(2)]
    drifting = make_trace(seed, 24, 2, 12, tmp_path / "t", select=4, scores=False)
    streams = traces.load_streams(drifting)
    for slots in (3, 5):
        got = policies.simulate(streams, "belady", slots).misses.sum(axis=0).tolist()
        assert got == [fewest_misses(streams, layer, slots) for layer in range(2)]


# --- properties of every policy ----------------------------------------------------------------


@pytest.mark.parametrize("policy", POLICIES)
def test_accounting_holds_for_every_policy(mini, policy):
    belady = policies.simulate(mini, "belady", 191).misses.sum(axis=0)
    c = policies.simulate(mini, policy, 191)
    assert c.unit == "pages" and c.misses.shape == (mini.steps, mini.layers)
    assert all(a.dtype == np.int64 for a in (c.requests, c.misses, c.cold))
    assert (c.requests == np.stack([np.diff(o) for o in mini.offsets], axis=1)).all()
    assert (c.cold <= c.misses).all() and (c.misses < c.requests).all()
    assert c.cold.sum(axis=0).tolist() == accounting.cold_ids(mini).tolist()
    assert (c.misses.sum(axis=0) >= belady).all()
    # With room for every page nothing is evicted and every miss is a cold one.
    roomy = policies.simulate(mini, policy, mini.n_ids)
    assert (roomy.misses == roomy.cold).all() and (roomy.cold == c.cold).all()
    # With exactly one step's selection the cache holds that step and nothing else.
    tight = policies.simulate(mini, policy, 127).misses
    assert (tight == policies.simulate(mini, "lru", 127).misses).all()
    # Slots may differ per layer.
    mixed = policies.simulate(mini, policy, [191, 255]).misses
    assert (mixed[:, 0] == c.misses[:, 0]).all()
    assert (mixed[:, 1] == policies.simulate(mini, policy, 255).misses[:, 1]).all()


def test_random_is_seeded_per_layer(mini):
    a = policies.simulate(mini, "random", 191)
    assert (a.misses == policies.simulate(mini, "random", 191).misses).all()
    assert (a.misses != policies.simulate(mini, "random", 191, seed=1).misses).any()
    # Every layer starts from the seed: a layer's counts do not depend on the layers before it.
    twice = make_streams([[[1, 2, 3], [4], [5], [1], [2], [3]]] * 2, prompt_len=1000)
    c = policies.simulate(twice, "random", 3)
    assert (c.misses[:, 0] == c.misses[:, 1]).all()
    assert inspect.signature(policies.simulate).parameters["seed"].default == 12345


def test_order_is_for_lru_only(mini):
    assert policies.simulate(mini, "lru", 191, order="rank").misses.sum() == 712
    for policy in POLICIES[1:]:
        with pytest.raises(ValueError, match="lru only"):
            policies.simulate(mini, policy, 191, order="rank")
    with pytest.raises(ValueError, match="unknown policy"):
        policies.simulate(mini, "opt", 191)


# --- golden counts and the reference LRU -------------------------------------------------------

# Page misses on the fixture, both layers: 3,072 tokens (191 slots), 4,096 tokens (255 slots,
# canonical) and 4,096 tokens with the newest page's slot outside the budget (256 slots).
GOLDEN = {
    "lru": (717, 577, 575),
    "fifo": (821, 663, 661),
    "lfu": (718, 560, 558),
    "lifo": (737, 575, 575),
    "mru": (944, 751, 746),
    "random": (787, 618, 597),
    "lru2": (721, 555, 555),
    "clock": (712, 566, 561),
    "sieve": (709, 557, 555),
    "s3fifo": (711, 572, 570),
    "arc": (714, 553, 553),
    "2q_full": (799, 663, 661),
    "2q_5of16": (717, 574, 571),
    "2q_11of16": (713, 560, 557),
    "belady": (599, 525, 524),
}


def test_golden_counts_on_the_fixture(mini):
    assert tuple(GOLDEN) == POLICIES
    slots = (
        accounting.historical_slots(3072),
        accounting.historical_slots(4096),
        accounting.historical_slots(4096, reserve_newest=False),
    )
    assert slots == (191, 255, 256)
    got = {p: tuple(int(policies.simulate(mini, p, s).misses.sum()) for s in slots) for p in GOLDEN}
    assert got == GOLDEN
    assert policies.simulate(mini, "lru", 255).totals() == (131072, 9232, 8368)


# --- the block's replay ------------------------------------------------------------------------


def test_run_writes_one_row_per_policy_budget_and_convention(mini, mini_dir, tmp_path):
    options = dict(traces_dir=mini_dir.parent, budgets=(3072, 4096))
    path = policies.run(mini_dir.name, tmp_path, **options)
    assert path == tmp_path / "replay" / "1a" / f"{mini_dir.name}.json"
    doc = results.read(path)
    assert (doc["block"], doc["unit"], doc["trace_sha256"]) == ("1a", "pages", mini.trace_id)
    got = {(r["method"], r["budget"], r["variant"]): r["misses"] for r in doc["rows"]}
    assert len(got) == len(doc["rows"]) == len(POLICIES) * 2 * 2
    for policy, (small, canonical, extra) in GOLDEN.items():
        assert got[(policy, 3072, "default")] == small
        assert got[(policy, 4096, "default")] == canonical
        assert got[(policy, 4096, "newest-extra")] == extra
    assert {(r["requests"], r["cold"]) for r in doc["rows"]} == {(8192, 523)}
    with pytest.raises(FileExistsError):
        policies.run(mini_dir.name, tmp_path, **options)
    with pytest.raises(ValueError, match="marker"):
        policies.run("absent", tmp_path, **options)


def test_main_selects_policies_capacity_and_order(mini_dir, tmp_path, capsys):
    common = ["--request", mini_dir.name, "--traces", str(mini_dir.parent), "--out", str(tmp_path)]
    args = [*common, "--policies", "lru", "--budgets", "4096", "--newest", "extra"]
    assert policies.main([*args, "--order", "rank"]) == 0
    path = results.path(tmp_path / "replay", "1a", mini_dir.name)
    (row,) = results.read(path)["rows"]
    assert (row["method"], row["variant"]) == ("lru", "newest-extra+rank-order")
    assert policies.main(args) == 1 and "exists" in capsys.readouterr().err
    assert policies.main([*args, "--force"]) == 0
    assert [r["misses"] for r in results.read(path)["rows"]] == [GOLDEN["lru"][2]]
    # A within-step order other than the default exists for LRU only.
    assert policies.main([*common, "--force", "--policies", "fifo", "--order", "rank"]) == 1
