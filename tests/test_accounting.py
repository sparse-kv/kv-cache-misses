import numpy as np
import pytest
from conftest import make_streams

from kvmiss import accounting, traces
from kvmiss.replay import budgets, policies


def test_historical_slots():
    assert accounting.historical_slots(4096) == 255
    assert accounting.historical_slots(4096, reserve_newest=False) == 256
    assert accounting.historical_slots(4096, unit="tokens") == 4096
    assert accounting.historical_slots(4096, reserve_newest=True, unit="tokens") == 4095
    assert accounting.historical_slots(4096, reserve_newest=False, unit="tokens") == 4096
    for bad in (0, -16, 4100):
        with pytest.raises(ValueError):
            accounting.historical_slots(bad)


def test_variant_labels():
    assert accounting.variant() == "default"
    assert accounting.variant(reserve_newest=False) == "newest-extra"
    assert accounting.variant(order="rank") == "rank-order"
    assert accounting.variant(reserve_newest=False, order="rank") == "newest-extra+rank-order"


def test_step_width_and_check_slots(mini):
    assert accounting.step_width(mini).tolist() == [127, 127]
    assert accounting.check_slots(mini, 127).tolist() == [127, 127]
    assert accounting.check_slots(mini, [127, 300]).tolist() == [127, 300]
    with pytest.raises(ValueError, match="cannot hold"):
        accounting.check_slots(mini, [127, 126])


def test_cold_ids_counts_distinct_historical_pages():
    streams = make_streams([[[1, 2], [2, 3], [1]], [[5], [5], [5]]], prompt_len=1000)
    assert accounting.cold_ids(streams).tolist() == [3, 1]


def test_counts_totals_convert_pages_once():
    a = np.array([[1, 2], [3, 4]], np.int64)
    pages = accounting.Counts(a, a, a, "pages")
    tokens = accounting.Counts(a, a, a, "tokens")
    assert pages.totals() == (160, 160, 160) and tokens.totals() == (10, 10, 10)
    assert pages.totals(warmup=1) == (112, 112, 112)
    assert accounting.to_tokens(3) == 48


def test_record_bytes(mini):
    assert accounting.record_bytes(mini.meta) == 2048


def brute_lru(streams, layer, slots, order):
    """Plain-Python LRU by the rules of `kvmiss.accounting`; `cache` is oldest first."""
    cache, seen, out = [], set(), []
    for t in range(streams.steps):
        step = [int(x) for x in streams.step(layer, t) if x != streams.newest[t]]
        hits = [x for x in step if x in cache]
        misses = [x for x in step if x not in cache]
        evictable = [x for x in cache if x not in step]
        need = len(cache) + len(misses) - slots
        assert need <= len(evictable)
        cache = [x for x in cache if x not in evictable[: max(need, 0)]]
        if order == "recency":
            hits = [x for x in cache if x in hits]
        else:
            hits, misses = hits[::-1], misses[::-1]
        cache = [x for x in cache if x not in hits] + misses + hits
        out.append((len(step) + 1, len(misses), len(set(misses) - seen)))
        seen |= set(misses)
    return np.array(out, np.int64)


def test_newest_is_a_request_and_a_hit_and_cold_is_first_load():
    # One layer, three historical slots; page 62 is the newest page throughout.
    s = make_streams([[[1, 2], [2, 3], [1, 4], [4], []]], prompt_len=1000)
    c = policies.simulate(s, "lru", 3)
    assert c.unit == "pages" and c.requests.shape == (5, 1) and c.requests.dtype == np.int64
    assert c.requests[:, 0].tolist() == [3, 3, 3, 2, 1]  # the newest page counts every step
    assert c.misses[:, 0].tolist() == [2, 1, 1, 0, 0]  # ... and never misses
    assert c.cold[:, 0].tolist() == [2, 1, 1, 0, 0]
    assert c.totals() == (12 * 16, 4 * 16, 4 * 16)  # tokens: pages x 16
    # A page loaded before, evicted and requested again is a miss but not a cold one.
    s = make_streams([[[1], [2], [3], [1]]], prompt_len=1000)
    c = policies.simulate(s, "lru", 2)
    assert c.misses[:, 0].tolist() == [1, 1, 1, 1] and c.cold[:, 0].tolist() == [1, 1, 1, 0]
    assert int(c.cold.sum()) == accounting.cold_ids(s)[0] == 3


def test_pages_of_the_current_step_are_pinned():
    # Two slots, both hit in step 1 while a third page misses: nothing can be evicted.
    s = make_streams([[[1, 2], [1, 2, 3]]], prompt_len=1000)
    with pytest.raises(ValueError):
        policies.simulate(s, "lru", 2)
    assert policies.simulate(s, "lru", 3).misses[:, 0].tolist() == [2, 1]
    # Page 1 is the least recent in step 1 but is requested there, so page 3 is evicted instead.
    s = make_streams([[[1, 2, 3], [1, 2, 4], [1], [3]]], prompt_len=1000)
    assert policies.simulate(s, "lru", 3).misses[:, 0].tolist() == [3, 1, 0, 1]
    # A layer that only ever reads the newest page needs no historical slot.
    s = make_streams([[[], []]], prompt_len=1000)
    assert policies.simulate(s, "lru", 0).totals() == (32, 0, 0)


def test_capacity_parameter():
    assert accounting.historical_slots(4096) == 255  # canonical: block 2
    assert accounting.historical_slots(4096, reserve_newest=False) == 256  # block 1a's convention
    s = make_streams([[[1, 2], [3], [1]]], prompt_len=1000)
    assert policies.simulate(s, "lru", accounting.historical_slots(48)).misses.sum() == 4
    extra = accounting.historical_slots(48, reserve_newest=False)
    assert policies.simulate(s, "lru", extra).misses.sum() == 3


def test_order_parameter():
    # "recency": the first step's misses age in rank order, so page 1 is the oldest;
    # "rank": the best-ranked page is the most recent, so page 3 is the oldest.
    s = make_streams([[[1, 2, 3], [4], [1], [3]]], prompt_len=1000)
    assert policies.simulate(s, "lru", 3, order="recency").misses[:, 0].tolist() == [3, 1, 1, 0]
    assert policies.simulate(s, "lru", 3, order="rank").misses[:, 0].tolist() == [3, 1, 0, 1]
    # Under both orders a step's hits end up more recent than its misses: page 2 (hit in step 1)
    # outlives page 3 (missed in step 1).
    s = make_streams([[[1, 2], [2, 3], [4, 5], [2], [3]]], prompt_len=1000)
    for order in accounting.ORDERS:
        assert policies.simulate(s, "lru", 3, order=order).misses[:, 0].tolist() == [2, 1, 2, 0, 1]
    with pytest.raises(ValueError):
        policies.simulate(s, "lru", 3, order="fifo")


def test_budget_below_the_selection_is_an_error(mini):
    with pytest.raises(ValueError, match="cannot hold"):
        budgets.equal_split(mini, 2032)
    with pytest.raises(ValueError, match="multiple of 16"):
        budgets.equal_split(mini, 4100)
    budgets.equal_split(mini, 2048)


@pytest.mark.parametrize("order", accounting.ORDERS)
def test_reference_lru_equals_brute_force(mini, synthetic_dir, order):
    synthetic = traces.load_streams(synthetic_dir)
    for streams, all_slots in ((mini, (127, 130, 191, 255)), (synthetic, (7, 9, 14))):
        for slots in all_slots:
            got = policies.simulate(streams, "lru", slots, order=order)
            for layer in range(streams.layers):
                want = brute_lru(streams, layer, slots, order)
                have = np.stack([a[:, layer] for a in (got.requests, got.misses, got.cold)], 1)
                assert np.array_equal(have, want)


def test_token_granular_replays_use_the_same_kernel(synthetic_dir):
    tokens = traces.load_streams(synthetic_dir).tokens()
    slots = accounting.historical_slots(160, reserve_newest=False, unit="tokens")
    got = policies.simulate(tokens, "lru", slots)
    assert got.unit == "tokens" and got.totals() == tuple(
        int(a.sum()) for a in (got.requests, got.misses, got.cold)
    )
    want = brute_lru(tokens, 2, slots, "recency")
    assert np.array_equal(got.misses[:, 2], want[:, 1]) and np.array_equal(
        got.cold[:, 2], want[:, 2]
    )


def test_golden_counts_on_the_fixture(mini):
    """(requests, misses, cold) in tokens; any LRU that replaces the reference must keep them."""
    golden = {
        (2048, True, "recency"): (131072, 24752, 8368),
        (4096, True, "recency"): (131072, 9232, 8368),
        (4096, True, "rank"): (131072, 9248, 8368),
        (4096, False, "recency"): (131072, 9200, 8368),
        (2048, False, "rank"): (131072, 24064, 8368),
    }
    for (budget, reserve, order), want in golden.items():
        got = budgets.equal_split(mini, budget, reserve_newest=reserve, order=order)
        assert got.totals() == want
    assert budgets.equal_split(mini, 4096).totals() == golden[(4096, True, "recency")]
    # Token-granular replays keep the whole budget for historical tokens unless told otherwise.
    tokens = mini.tokens()
    assert budgets.equal_split(tokens, 4096).totals() == (130592, 9240, 8396)
    assert budgets.fixed_split(tokens, [2048, 2048]).totals() == (130592, 24440, 8396)
    assert budgets.equal_split(tokens, 2048, reserve_newest=True).totals() == (130592, 24477, 8396)
    assert accounting.to_tokens(accounting.cold_ids(mini)).sum() == 8368
