"""Block 3: the skip rule (shared with the full-model arms) and its fixed-trace replay.

After Quest has selected a layer's pages and before the missing tokens are fetched, some pages
that are entirely missing from the cache are left out of the attention calculation. A skipped
token is neither a hit nor a fetch: it is not inserted, not touched and not marked as fetched,
and a later request for it may miss again. Nothing else changes: the cache is the
token-granular LRU of `policies.simulate` (budget in tokens, the newest token beside it), and
with no skipping the two are equal step for step.

One compiled step function, `_skip_step`, serves both uses, so they cannot drift apart:

- `replay` replays recorded selections (fixed requests: skipping does not alter later ones);
- `State` is the per-run state of a live model (`skip_live`), where each arm's own selections
  arrive one layer and step at a time.

An **eligible** page is selected by Quest, holds all 16 tokens, has no token in the cache, and
is neither the page of the newest token nor page 0. The decision uses the selection order, the
residency before service and the quota credit: nothing that would need the missing tokens.

Quota for the nominal rate p/q, per layer and per independent run:

    credit += p * eligible_pages;  k = credit // q;  credit %= q;  skip k pages.

`score` skips the k eligible pages that are last in the Quest order (lowest score); `random`
skips the k eligible pages with the smallest value of a counter-based hash of
`(seed, layer, step, page)`.

Result rows (blocks `3`, `3-model`, `4` and `4-heldout`, unit tokens): `method` is the rule's name
(`lru`, `score_1of2`, `random_1of2`, `sticky_0.1`, ...), `budget` the cache's token slots,
`variant` `VARIANT`. `misses` are the requested tokens absent before service,
`omitted + fetched`; `cold` are the misses on tokens never fetched before,
`first_fetches + omitted_never_fetched`.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numba
import numpy as np

from kvmiss import accounting, cli, prompts, results, traces
from kvmiss.traces import Streams

MODES = {"none": 0, "score": 1, "random": 2}

# Per-step counters, in tokens unless a name says pages.
FIELDS = (
    "requests",  # distinct tokens Quest requested, before skipping, the newest token included
    "misses",  # requested tokens not in the cache before service (the newest token is a hit)
    "omitted",  # missing tokens left out of the attention calculation
    "fetched",  # misses - omitted: missing tokens actually fetched
    "first_fetches",  # fetched tokens never fetched before (a skipped request is not a fetch)
    "eligible_pages",  # pages that met the eligibility rule
    "omitted_pages",  # k
    "miss_newest_page",  # missing tokens in the page of the newest token (protected)
    "miss_page0",  # missing tokens of a full, entirely missing page 0 (protected by its rule)
    "miss_partial",  # missing tokens in pages with at least one token in the cache (protected)
    "miss_eligible",  # missing tokens in eligible pages = 16 * eligible_pages
    "omitted_never_fetched",  # skipped tokens that had never been fetched
)
NF = len(FIELDS)
F_REQ, F_MISS, F_OMIT, F_FETCH, F_FIRST, F_ELIG, F_K = range(7)
F_MNEW, F_MP0, F_MPART, F_MELIG, F_ONEVER = range(7, NF)

# The frozen configuration, chosen on the ten dev books. Held-out requests run nothing else.
SEED = 20261201
BUDGETS = (3072, 4096, 6144, 8192)
FROZEN = {
    "score_rule": "score_1of2",
    "random_rule": "random_1of2",
    "seed": SEED,
    "capacity": 4096,
    "replay_capacities": list(BUDGETS),
}
# Block 4's arms (`skip_live` and figure 4), by series: a bonus so small that it nearly never
# changes the selection (the control), skipping at two rates on the same runs, the bonuses of the
# development grid, and learned eviction alone and under those bonuses.
BLOCK_4 = {
    "control": ("sticky_0.001",),
    "skipping": ("score_1of4", "score_1of2"),
    "sticky": ("sticky_0.05", "sticky_0.1", "sticky_0.2"),
    "learned": ("learned", "sticky_0.05+learned", "sticky_0.1+learned", "sticky_0.2+learned"),
}
# Block 4-heldout's arms, frozen from block 4: the control, the chosen bonus alone and with
# learned eviction, and the frozen skip rule on the same runs. Held-out requests run nothing else.
FROZEN_STICKY = ("sticky_0.001", "sticky_0.1", "sticky_0.1+learned", FROZEN["score_rule"])
MAX_BONUS = 1e6  # in standard deviations: far past any page's lead, and exact in float64
QUEST_BUDGET = 2048  # tokens Quest selects per layer and step in every trace
# The newest token sits beside the full budget.
VARIANT = accounting.variant(reserve_newest=False)
ARRAYS = ("requests", "misses", "omitted", "fetched", "cold")

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_K_LAYER = np.uint64(0xD6E8FEB86659FD93)
_K_STEP = np.uint64(0xA0761D6478BD642F)
_K_PAGE = np.uint64(0xE7037ED1A0B428DB)


@numba.njit(cache=True, nogil=True)
def _mix64(z):
    """The splitmix64 finaliser on uint64 (wrapping arithmetic)."""
    z = (z ^ (z >> np.uint64(30))) * _C1
    z = (z ^ (z >> np.uint64(27))) * _C2
    return z ^ (z >> np.uint64(31))


@numba.njit(cache=True, nogil=True)
def page_key(seed, layer, step, page):
    """Random-skip priority of a page: a stateless hash, so every run draws the same subset."""
    h = _mix64(np.uint64(seed) * _GOLDEN + np.uint64(1))
    h = _mix64(h ^ (np.uint64(layer + 1) * _K_LAYER))
    h = _mix64(h ^ (np.uint64(step + 1) * _K_STEP))
    return _mix64(h ^ (np.uint64(page + 1) * _K_PAGE))


@numba.njit(cache=True, nogil=True)
def _skip_step(
    pages, n_sel, kv_len, ps, layer, step, mode, p, q, seed,
    slot_tok, order, new_order, tok2slot, ever, hit_stamp, page_stamp, credit,
    misses, miss_slots, hits, elig, omit, keys, counts,
):  # fmt: skip
    """One layer at one decode step: decide the skipped pages from the state before service,
    then serve the remaining tokens as the LRU does. `pages[:n_sel]` is the ordered Quest
    selection (best first, the page of the newest token last). Writes `elig`, `omit`, `counts`."""
    B = len(slot_tok)
    stamp = step + 1
    nt = kv_len - 1
    if n_sel < 1 or pages[n_sel - 1] != nt // ps:
        raise ValueError("the page of the newest token must be the last selected page")
    n_req = 0
    n_miss = 0
    n_elig = 0
    m_new = 0
    m_p0 = 0
    m_part = 0
    for j in range(n_sel):
        pg = pages[j]
        lo = pg * ps
        if pg < 0 or lo >= kv_len:
            raise ValueError("selected page outside the KV length")
        if page_stamp[pg] == stamp:
            raise ValueError("duplicate page in one step")
        page_stamp[pg] = stamp
        hi = min(lo + ps, kv_len)
        resident = 0
        for x in range(lo, hi):
            if x == nt:
                continue
            s = tok2slot[x]
            if s >= 0:
                hit_stamp[s] = stamp
                resident += 1
        valid = hi - lo
        last = j == n_sel - 1
        missing = valid - resident - (1 if last else 0)
        n_req += valid
        n_miss += missing
        e = valid == ps and resident == 0 and not last and pg != 0
        elig[j] = e
        omit[j] = False
        if last:
            m_new += missing
        elif e:
            n_elig += 1
        elif pg == 0 and valid == ps and resident == 0:
            m_p0 += missing
        else:
            m_part += missing
    # Quota, then the skipped pages. Nothing below this line is known to the decision.
    k = 0
    if mode != 0:
        credit[0] += p * n_elig
        k = credit[0] // q
        credit[0] -= k * q
    if k > n_elig:
        raise ValueError("quota above the eligible pages (rate above 1)")
    if mode == 1 and k > 0:
        left = k
        for j in range(n_sel - 1, -1, -1):
            if elig[j]:
                omit[j] = True
                left -= 1
                if left == 0:
                    break
    elif mode == 2 and k > 0:
        n = 0
        for j in range(n_sel):
            if elig[j]:
                key = page_key(seed, layer, step, pages[j])
                i = n
                # insertion sort by key; equal keys keep rank order
                while i > 0 and keys[i - 1, 0] > key:
                    keys[i, 0] = keys[i - 1, 0]
                    keys[i, 1] = keys[i - 1, 1]
                    i -= 1
                keys[i, 0] = key
                keys[i, 1] = np.uint64(j)
                n += 1
        for i in range(k):
            omit[np.int64(keys[i, 1])] = True
    n_omit = 0
    n_omit_never = 0
    m = 0
    for j in range(n_sel):
        lo = pages[j] * ps
        hi = min(lo + ps, kv_len)
        if omit[j]:
            n_omit += hi - lo
            for x in range(lo, hi):
                if not ever[x]:
                    n_omit_never += 1
            continue
        for x in range(lo, hi):
            if x != nt and tok2slot[x] < 0:
                if m >= B:
                    raise ValueError("fewer slots than one step requests")
                misses[m] = x
                m += 1
    # Service: the LRU, unchanged. Hits keep their order above the fills, which enter in
    # request order; the least recently used slots that were not hit are refilled.
    pos = 0
    h = 0
    e_done = 0
    n_first = 0
    for i in range(B):
        s = order[i]
        if hit_stamp[s] == stamp:
            hits[h] = s
            h += 1
        elif e_done < m:
            old = slot_tok[s]
            if old >= 0:
                tok2slot[old] = -1
            x = misses[e_done]
            slot_tok[s] = x
            tok2slot[x] = s
            if not ever[x]:
                ever[x] = True
                n_first += 1
            miss_slots[e_done] = s
            e_done += 1
        else:
            new_order[pos] = s
            pos += 1
    if e_done < m:
        raise ValueError("fewer slots than one step requests")
    for j in range(m):
        new_order[pos] = miss_slots[j]
        pos += 1
    for j in range(h):
        new_order[pos] = hits[j]
        pos += 1
    for i in range(B):
        order[i] = new_order[i]
    if n_miss != n_omit + m or n_miss != m_new + m_p0 + m_part + ps * n_elig or n_omit != ps * k:
        raise ValueError("token accounting does not add up")
    counts[F_REQ] = n_req
    counts[F_MISS] = n_miss
    counts[F_OMIT] = n_omit
    counts[F_FETCH] = m
    counts[F_FIRST] = n_first
    counts[F_ELIG] = n_elig
    counts[F_K] = k
    counts[F_MNEW] = m_new
    counts[F_MP0] = m_p0
    counts[F_MPART] = m_part
    counts[F_MELIG] = ps * n_elig
    counts[F_ONEVER] = n_omit_never


@numba.njit(cache=True, nogil=True)
def _replay_layer(ids, offsets, prompt_len, ps, B, layer, mode, p, q, seed):
    """Replay one recorded layer (page ids and step offsets). Returns counts `[T, NF]` and the
    mask of the skipped entries of `ids`."""
    T = len(offsets) - 1
    width = 0
    for t in range(T):
        width = max(width, offsets[t + 1] - offsets[t])
    num_tokens = prompt_len + T
    slot_tok = np.full(B, -1, np.int32)
    order = np.arange(B).astype(np.int32)
    new_order = np.empty(B, np.int32)
    tok2slot = np.full(num_tokens, -1, np.int32)
    ever = np.zeros(num_tokens, np.bool_)
    hit_stamp = np.zeros(B, np.int32)
    page_stamp = np.zeros(num_tokens // ps + 2, np.int32)
    credit = np.zeros(1, np.int64)
    misses = np.empty(B + 1, np.int32)
    miss_slots = np.empty(B + 1, np.int32)
    hits = np.empty(B, np.int32)
    elig = np.zeros(width, np.bool_)
    omit = np.zeros(width, np.bool_)
    keys = np.empty((width, 2), np.uint64)
    counts = np.zeros((T, NF), np.int64)
    omitted = np.zeros(len(ids), np.bool_)
    for t in range(T):
        lo = offsets[t]
        n_sel = offsets[t + 1] - lo
        _skip_step(
            ids[lo : lo + n_sel], n_sel, prompt_len + t, ps, layer, t, mode, p, q, seed,
            slot_tok, order, new_order, tok2slot, ever, hit_stamp, page_stamp, credit,
            misses, miss_slots, hits, elig, omit, keys, counts[t],
        )  # fmt: skip
        for j in range(n_sel):
            omitted[lo + j] = omit[j]
    return counts, omitted


@dataclass(frozen=True)
class Rule:
    """One arm. `rate` is the nominal share p/q of the eligible pages that are skipped; `seed`
    matters for `random`. Two levers are not skipping, and only the full-model arms run them
    (`skip_live`): `bonus` is sticky selection (0 leaves Quest's selection as it is), and
    `evict` = `"learned"` evicts by block 1b's learned priority instead of recency (`""`)."""

    mode: str = "none"
    rate: Fraction = Fraction(0)
    seed: int = 0
    bonus: float = 0.0
    evict: str = ""

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {tuple(MODES)}")
        rate = Fraction(self.rate)
        if not 0 <= rate <= 1:
            raise ValueError("the skip rate must lie in [0, 1]")
        if (self.mode == "none") != (rate == 0):
            raise ValueError("mode 'none' and rate 0 go together")
        if not 0 <= self.bonus <= MAX_BONUS:
            raise ValueError(f"the bonus must lie in [0, {MAX_BONUS:g}]")
        if self.evict not in ("", "learned"):
            raise ValueError("evict is '' (recency) or 'learned'")
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "bonus", float(self.bonus))

    @property
    def name(self) -> str:
        rate = f"{self.rate.numerator}of{self.rate.denominator}"
        parts = [] if self.mode == "none" else [f"{self.mode}_{rate}"]
        parts += [f"sticky_{self.bonus:g}".replace("e+", "e")] if self.bonus else []
        return "+".join(parts + [self.evict] * bool(self.evict)) or "lru"

    def args(self) -> tuple[int, int, int, int]:
        return MODES[self.mode], self.rate.numerator, self.rate.denominator, self.seed

    def as_dict(self) -> dict:
        return (
            {
                "name": self.name,
                "mode": self.mode,
                "rate": [self.rate.numerator, self.rate.denominator],
                "seed": self.seed,
            }
            | ({"bonus": self.bonus} if self.bonus else {})
            | ({"evict": self.evict} if self.evict else {})
        )


def parse_rule(text: str, seed: int = 0) -> Rule:
    """`lru`, `score_1of10`, `random_1of4`, `sticky_0.1`, `learned`, and the parts joined by `+`
    in that order, as in `score_1of2+sticky_0.1+learned`: the names `Rule.name` gives."""
    if text in ("lru", "none"):
        return Rule()
    try:
        skip, bonus, evict = "", 0.0, ""
        for i, part in enumerate(text.split("+")):
            if part == "learned" and not evict:
                evict = part
            elif part.startswith("sticky_") and not (bonus or evict):
                bonus = float(part.removeprefix("sticky_"))
                if not bonus > 0:
                    raise ValueError("the bonus must be above 0")
            elif i == 0 and part:
                skip = part
            else:
                raise ValueError("write <skip rule>+sticky_<bonus>+learned, any of the three")
        if not skip:
            return Rule(bonus=bonus, evict=evict)
        mode, _, rate = skip.partition("_")
        p, _, q = rate.partition("of")
        return Rule(mode, Fraction(int(p), int(q)), seed, bonus, evict)
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"not a rule: {text!r} ({e})") from e


def replay_layer(
    streams: Streams, layer: int, capacity: int, rule: Rule
) -> tuple[np.ndarray, np.ndarray]:
    """Replay one layer's recorded page selections through a cache of `capacity` token slots
    under `rule`. Returns `counts`, int64 `[steps, len(FIELDS)]`, and the bool mask of the
    skipped entries of `streams.ids[layer]`."""
    if streams.unit != "pages":
        raise ValueError("the skip rule decides on pages: pass the page streams of a trace")
    if rule.bonus or rule.evict:
        raise ValueError(f"{rule.name}: only the full-model arms run this, not the replay")
    return _replay_layer(
        streams.ids[layer],
        streams.offsets[layer],
        streams.prompt_len,
        streams.page_size,
        int(capacity),
        int(layer),
        *rule.args(),
    )


def replay(streams: Streams, capacity, rule: Rule, *, jobs: int = 1) -> np.ndarray:
    """Every layer of `streams` through its own cache of `capacity` token slots, one number for
    every layer or one per layer: int64 `[steps, layers, len(FIELDS)]`."""
    capacities = [capacity] * streams.layers if np.ndim(capacity) == 0 else list(capacity)
    if len(capacities) != streams.layers:
        raise ValueError(f"{len(capacities)} capacities for {streams.layers} layers")
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        layers = pool.map(
            lambda k: replay_layer(streams, k, capacities[k], rule)[0], range(streams.layers)
        )
        return np.stack(list(layers), axis=1)


def cold(counts: np.ndarray) -> np.ndarray:
    """Misses on tokens never fetched before: fetched for the first time, or
    skipped while never fetched."""
    return counts[..., F_FIRST] + counts[..., F_ONEVER]


class State:
    """The caches, quota credits and counters of one independent run: one token-level cache
    per layer.

    `step` is called once per layer and decode step with that run's own Quest selection and
    returns the skipped entries of it; the counts of every step are kept in
    `counts[step, layer]`.
    """

    def __init__(
        self,
        layers: int,
        capacity: int,
        num_tokens: int,
        steps: int,
        rule: Rule,
        page_size: int = traces.PAGE_SIZE,
        width: int = QUEST_BUDGET // traces.PAGE_SIZE,
    ):
        self.rule, self.page_size = rule, int(page_size)
        self.layers, self.num_tokens, self.width = int(layers), int(num_tokens), int(width)
        B = int(capacity)
        self.slot_tok = np.full((layers, B), -1, np.int32)
        self.order = np.tile(np.arange(B, dtype=np.int32), (layers, 1))
        self.tok2slot = np.full((layers, num_tokens), -1, np.int32)
        self.ever = np.zeros((layers, num_tokens), np.bool_)
        self.hit_stamp = np.zeros((layers, B), np.int32)
        self.page_stamp = np.zeros((layers, num_tokens // page_size + 2), np.int32)
        self.credit = np.zeros((layers, 1), np.int64)
        self.counts = np.zeros((steps, layers, NF), np.int64)
        self._new_order = np.empty(B, np.int32)
        self._misses = np.empty(B + 1, np.int32)
        self._miss_slots = np.empty(B + 1, np.int32)
        self._hits = np.empty(B, np.int32)
        self._elig = np.zeros(width, np.bool_)
        self._omit = np.zeros(width, np.bool_)
        self._keys = np.empty((width, 2), np.uint64)

    def rank(self, layer: int, priority: np.ndarray) -> None:
        """Order a layer's slots for eviction by the `priority` of their token's page, lowest
        first and ties to the lower token, as block 1b evicts; empty slots come first. The next
        `step` evicts in this order instead of recency."""
        token = self.slot_tok[layer]
        key = np.where(token >= 0, priority[np.maximum(token, 0) // self.page_size], -np.inf)
        self.order[layer] = np.lexsort((token, key))

    def step(self, layer: int, step: int, pages: np.ndarray, kv_len: int) -> np.ndarray:
        """Serve one layer-step. `pages` is the ordered selection without padding. Returns a
        copy of the skipped mask over `pages`."""
        pages = np.ascontiguousarray(pages, dtype=np.int32)
        n = len(pages)
        if n > self.width:
            raise ValueError(f"{n} selected pages, the state was built for {self.width}")
        if kv_len > self.num_tokens:
            raise ValueError(f"KV length {kv_len}, the state was built for {self.num_tokens}")
        _skip_step(
            pages, n, int(kv_len), self.page_size, int(layer), int(step), *self.rule.args(),
            self.slot_tok[layer], self.order[layer], self._new_order, self.tok2slot[layer],
            self.ever[layer], self.hit_stamp[layer], self.page_stamp[layer], self.credit[layer],
            self._misses, self._miss_slots, self._hits, self._elig, self._omit, self._keys,
            self.counts[step, layer],
        )  # fmt: skip
        return self._omit[:n].copy()


def totals(counts: np.ndarray) -> dict[str, int]:
    """Sum counters over every leading axis and check the identities of the accounting."""
    flat = np.asarray(counts).reshape(-1, NF).sum(0)
    out = {name: int(v) for name, v in zip(FIELDS, flat, strict=True)}
    if out["misses"] != out["fetched"] + out["omitted"]:
        raise ValueError("misses != fetched + omitted")
    classes = ("miss_newest_page", "miss_page0", "miss_partial", "miss_eligible")
    if out["misses"] != sum(out[k] for k in classes):
        raise ValueError("misses do not split into their protection classes")
    return out


def row(rule: Rule, budget: int, counts: np.ndarray) -> dict:
    """The result row of one rule at one budget from its counts `[..., len(FIELDS)]`."""
    total = totals(counts)
    cold = total["first_fetches"] + total["omitted_never_fetched"]
    return results.row(rule.name, int(budget), VARIANT, cold=cold, **total)


def write(path: Path, doc: dict, rules: list[Rule], counts, capacity, settings: dict, force):
    """Write a result of block 3, 3-model, 4 or 4-heldout and its sidecar: `counts` is
    `[row, step, layer, field]`."""
    arrays = {name: counts[..., FIELDS.index(name)] for name in ARRAYS if name != "cold"}
    doc = results.write_arrays(
        path,
        doc,
        arrays | {"cold": cold(counts)},
        rows=[(r["method"], r["budget"], r["variant"]) for r in doc["rows"]],
        layers=range(counts.shape[2]),
        capacity=capacity,
        settings={"rules": [rule.as_dict() for rule in rules]} | settings,
        force=force,
    )
    return results.write(path, doc, force=force)


def widest(streams: Streams) -> int:
    """The most pages any layer selects at any step."""
    return max(int(np.diff(o).max(initial=0)) for o in streams.offsets)


def frozen_rules(config: dict = FROZEN) -> list[Rule]:
    """`lru`, then the frozen score rule and its random control."""
    pair = (config["score_rule"], config["random_rule"])
    return [Rule(), *(parse_rule(name, config["seed"]) for name in pair)]


def run(
    request: str,
    out_dir: Path = Path("out"),
    *,
    block: str = "3",
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    config: dict = FROZEN,
    jobs: int = 1,
) -> Path:
    """Replay one request and write `out_dir/replay/<block>/<request>.json`; returns that path.

    `lru` and the frozen pair are replayed at the frozen budgets on the recorded selections;
    each has its own caches and quota (`config`: `FROZEN` or another configuration of its
    keys). The sidecar holds `ARRAYS` per step and layer."""
    if block != "3":
        raise ValueError(f"skipping replays block 3, not {block!r}")
    target = results.path(Path(out_dir) / "replay", block, request)
    results.check_absent(target, results.arrays_path(target), force=force)
    streams = traces.load_streams(Path(traces_dir) / request)
    if widest(streams) > QUEST_BUDGET // streams.page_size:
        raise ValueError(f"{request}: selects more pages per step than Quest at {QUEST_BUDGET}")
    rules, budgets = frozen_rules(config), list(config["replay_capacities"])
    slots = [accounting.historical_slots(b, unit="tokens") for b in budgets]
    keys = [(rule, budget) for budget in budgets for rule in rules]
    capacities = {budget: slot for budget, slot in zip(budgets, slots, strict=True)}
    counts = np.stack([replay(streams, capacities[b], rule, jobs=jobs) for rule, b in keys])
    rows = [row(rule, budget, counts[i]) for i, (rule, budget) in enumerate(keys)]
    doc = results.new(block, request, rows, unit="tokens", trace_sha256=streams.trace_id)
    capacity = [[capacities[budget]] * streams.layers for _, budget in keys]
    return write(target, doc, rules, counts, capacity, {}, force)


def main(argv=None) -> int:
    p = cli.experiment_parser("kvmiss replay 3", ("3",))
    p.add_argument("--manifest", type=Path, default=prompts.MANIFEST)
    args = p.parse_args(argv)
    requests = args.request or prompts.requests(workload="pg19", manifest=args.manifest)
    if not requests:
        p.error("the manifest lists no PG-19 request: give --request")
    code = 0
    for request in requests:
        code |= cli.exit_code(
            run,
            request,
            args.out,
            block=args.block,
            traces_dir=args.traces,
            force=args.force,
            jobs=args.jobs,
        )
    return code
