"""The one definition of requests, misses, cold misses and capacity.

A layer's cache holds `slots` historical ids (pages, or tokens for token-granular replays). At
every decode step the layer requests the ids Quest selected:

- every requested id is one **request**, the newest one included;
- the **newest** id (the page or token being written) is always a hit: it lives in a reserved
  slot and never enters the historical slots;
- any other requested id that is not in the cache is a **miss** and is loaded; the cache starts
  empty;
- a miss on an id this layer never loaded before (by a miss or a prefetch) is also a **cold**
  miss, so `cold <= misses`; in a demand-only replay no policy avoids it and the total is
  `cold_ids`. A prefetch can load an id before its first request, so prefetching rows report
  `cold_ids` separately, as `compulsory` (see `results`);
- ids requested in the current step are **pinned**: they cannot be evicted during that step, so
  a cache with fewer slots than a step requests is an error, not a miss count.

Two parameters differ between the blocks and are explicit everywhere:

- `reserve_newest`: whether the reserved slot of the newest id comes out of the budget
  (`True`: 4,096 tokens = 255 historical pages, canonical for page replays) or is extra
  (`False`: 256 pages). Token-granular replays default to `False` (the newest
  token sits beside the full budget);
- `order`: how one step's ids are aged for LRU. `"recency"` (canonical): the step's misses, in
  rank order, become older than the step's hits, which keep their previous relative order.
  `"rank"`: misses, then hits, each from the worst rank to the best, so the best-ranked hit is
  the most recent.

Kernels count in their own unit; `to_tokens` is the one conversion from pages.
"""

from dataclasses import dataclass

import numpy as np

from kvmiss.traces import PAGE_SIZE, Streams, Unit

ORDERS = ("recency", "rank")
CANONICAL = "default"


@dataclass(frozen=True, eq=False)
class Counts:
    """Per decode step and layer, int64 `[steps, layers]`, in `unit`."""

    requests: np.ndarray
    misses: np.ndarray
    cold: np.ndarray
    unit: Unit

    def totals(self, warmup: int = 0) -> tuple[int, int, int]:
        """`(requests, misses, cold)` in tokens, summed over layers and the steps from `warmup`."""
        scale = PAGE_SIZE if self.unit == "pages" else 1
        return tuple(int(a[warmup:].sum()) * scale for a in (self.requests, self.misses, self.cold))


def to_tokens(pages):
    """Pages to tokens. A page counts as `PAGE_SIZE` tokens even when the newest page is partly
    filled, as in the shared-pool evaluation."""
    return pages * PAGE_SIZE


def historical_slots(
    budget_tokens: int, *, reserve_newest: bool | None = None, unit: Unit = "pages"
) -> int:
    """Historical slots of a per-layer budget: `budget / 16 - 1` pages, or `budget` tokens.
    `reserve_newest=None` means the unit's default: `True` for pages, `False` for tokens."""
    if budget_tokens <= 0 or budget_tokens % PAGE_SIZE:
        raise ValueError(
            f"budget must be a positive multiple of {PAGE_SIZE} tokens, got {budget_tokens}"
        )
    slots = budget_tokens // PAGE_SIZE if unit == "pages" else budget_tokens
    return slots - 1 if (unit == "pages" if reserve_newest is None else reserve_newest) else slots


def variant(*, reserve_newest: bool = True, order: str = "recency") -> str:
    """The `variant` label of a result row for an accounting choice."""
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    parts = ([] if reserve_newest else ["newest-extra"]) + (
        [] if order == "recency" else [f"{order}-order"]
    )
    return "+".join(parts) or CANONICAL


def step_width(streams: Streams) -> np.ndarray:
    """Per layer, the most historical ids requested in one step, int64 `[layers]`."""
    return np.array([int(np.diff(o).max()) - 1 for o in streams.offsets], np.int64)


def check_slots(streams: Streams, slots) -> np.ndarray:
    """Per-layer slots as int64 `[layers]`; `ValueError` if a layer cannot hold one step's
    selection (a budget below the selection size)."""
    slots = np.broadcast_to(np.asarray(slots, np.int64), (streams.layers,)).copy()
    short = np.flatnonzero(slots < step_width(streams))
    if len(short):
        raise ValueError(
            f"layer {short[0]}: {slots[short[0]]} slots cannot hold the "
            f"{step_width(streams)[short[0]]} historical {streams.unit} of one step"
        )
    return slots


def cold_ids(streams: Streams) -> np.ndarray:
    """Per layer, the distinct historical ids ever requested: the cold misses of any demand-only
    replay (from an empty cache). int64 `[layers]`."""
    out = np.empty(streams.layers, np.int64)
    for layer in range(streams.layers):
        ids = streams.ids[layer]
        out[layer] = len(
            np.unique(ids[ids != np.repeat(streams.newest, np.diff(streams.offsets[layer]))])
        )
    return out


def record_bytes(meta) -> int:
    """Bytes of keys and values one layer stores per cached token (bf16)."""
    return 2 * int(meta["num_kv_heads"]) * int(meta["head_dim"]) * 2
