"""Block 1a: classic eviction policies on one layer's cache.

Every policy plays by the rules of `kvmiss.accounting`: the cache starts empty, the newest id
sits in a reserved slot, ids requested in the current step cannot be evicted, and only the
choice of victim differs:

- `lru`: least recently requested. A step's hits end up more recent than its misses (`order`
  picks how the ids of one step are aged, see `accounting`). The one LRU of the repository.
- `fifo`: earliest arrival in the cache; hits change nothing. `lifo`: latest arrival.
- `lfu`: fewest requests since it entered the cache; ties go to the least recently requested.
- `mru`: most recently requested before this step.
- `random`: uniform over the evictable ids (numba generator, seeded at the start of each layer).
- `lru2` (O'Neil et al., SIGMOD'93, K = 2): oldest second-to-last request, ids requested once
  first, ties by LRU; the request history survives eviction.
- `2q_5of16`, `2q_11of16`: a two-queue policy with a protected share of 5/16 or 11/16
  of the slots (`_two_queue`).
- `clock`, `sieve`, `s3fifo`, `arc`, `2q_full` (the original 2Q): see each kernel.
- `belady`: the offline optimum, evicting the id whose next request is furthest away.

Except for LRU and Bélády, which make room for all of a step's misses at once, a kernel loads
the misses of a step one at a time, best rank first, evicting only when the cache is full.
Kernels that scan the cache skip pinned ids; queue-based ones skip them (CLOCK and SIEVE do not
clear their bits, ARC and 2Q take the oldest unpinned id) or rotate them (S3-FIFO).

Sizes derived from the slots (the protected share, S3-FIFO's small queue, 2Q's A1in and A1out)
follow the slots a layer is given, so they differ between the two capacity conventions.
"""

from functools import partial
from pathlib import Path

import numba
import numpy as np

from kvmiss import accounting, cli, prompts, results, traces
from kvmiss.accounting import Counts
from kvmiss.replay import parallel_map
from kvmiss.traces import Streams

POLICIES = (
    "lru", "fifo", "lfu", "lifo", "mru", "random", "lru2", "clock", "sieve", "s3fifo", "arc",
    "2q_full", "2q_5of16", "2q_11of16", "belady",
)  # fmt: skip
BUDGETS = (2048, 3072, 4096, 6144, 8192, 16384)
RANDOM_SEED = 12345

FIFO, LFU, LIFO, MRU, RANDOM, LRU2 = range(6)
SCAN = {"fifo": FIFO, "lfu": LFU, "lifo": LIFO, "mru": MRU, "random": RANDOM, "lru2": LRU2}
TWO_QUEUE = {"2q_5of16": 5, "2q_11of16": 11}  # protected sixteenths of the slots


@numba.njit(cache=True)
def _lru(ids, offsets, newest, n_ids, slots, rank_order):
    steps = len(offsets) - 1
    requests = np.zeros(steps, np.int64)
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    stamp = np.zeros(n_ids, np.int64)  # recency of resident ids, larger = more recent
    where = np.full(n_ids, -1, np.int64)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    resident = np.empty(max(slots, 1), np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    occupied = 0
    clock = 1
    for t in range(steps):
        n_hit = 0
        n_miss = 0
        for i in range(offsets[t], offsets[t + 1]):
            x = ids[i]
            requests[t] += 1
            if x == newest[t]:
                continue
            pinned[x] = t + 1
            if where[x] >= 0:
                hit[n_hit] = x
                n_hit += 1
            else:
                miss[n_miss] = x
                n_miss += 1
        need = occupied + n_miss - slots
        if need > 0:
            free = np.empty(occupied, np.int64)
            n_free = 0
            for s in range(occupied):
                if pinned[resident[s]] != t + 1:
                    free[n_free] = resident[s]
                    n_free += 1
            if n_free < need:
                raise ValueError("fewer slots than one step requests")
            victims = free[:n_free][np.argsort(stamp[free[:n_free]])[:need]]
            for v in victims:
                last = resident[occupied - 1]
                resident[where[v]] = last
                where[last] = where[v]
                where[v] = -1
                occupied -= 1
        for j in range(n_miss):
            x = miss[n_miss - 1 - j] if rank_order else miss[j]
            resident[occupied] = x
            where[x] = occupied
            occupied += 1
            stamp[x] = clock
            clock += 1
            if not seen[x]:
                seen[x] = True
                cold[t] += 1
        misses[t] = n_miss
        hits = hit[:n_hit][::-1] if rank_order else hit[:n_hit][np.argsort(stamp[hit[:n_hit]])]
        for x in hits:
            stamp[x] = clock
            clock += 1
    return requests, misses, cold


@numba.njit(cache=True)
def _split(ids, offsets, t, newest, pinned, resident, hit, miss):
    """Pin the ids of step `t` and split its historical ones into hits and misses (rank order)."""
    n_hit = 0
    n_miss = 0
    for i in range(offsets[t], offsets[t + 1]):
        x = ids[i]
        pinned[x] = t + 1
        if x == newest[t]:
            continue
        if resident[x]:
            hit[n_hit] = x
            n_hit += 1
        else:
            miss[n_miss] = x
            n_miss += 1
    return n_hit, n_miss


@numba.njit(cache=True)
def _load(x, t, resident, seen, misses, cold):
    resident[x] = True
    misses[t] += 1
    if not seen[x]:
        seen[x] = True
        cold[t] += 1


@numba.njit(cache=True)
def _scan(ids, offsets, newest, n_ids, slots, policy, seed):
    """FIFO, LFU, LIFO, MRU, Random and LRU-2: the victim is found by a scan over the cache."""
    np.random.seed(seed)  # noqa: NPY002 (numba's own generator; the stored counts depend on it)
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    recency = np.zeros(n_ids, np.int64)  # order of the last request
    arrival = np.zeros(n_ids, np.int64)  # order of entering the cache
    freq = np.zeros(n_ids, np.int64)  # requests since entering the cache
    prev = np.zeros(n_ids, np.int64)  # order of the second-to-last request, kept after eviction
    cache = np.empty(slots, np.int64)  # resident ids, unordered
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    occupied = 0
    clock = 1
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for j in range(n_hit):
            freq[hit[j]] += 1
        for j in range(n_miss):
            x = miss[j]
            if occupied == slots:
                best = -1
                if policy == RANDOM:
                    free = 0
                    for s in range(occupied):
                        if pinned[cache[s]] != t + 1:
                            free += 1
                    if free == 0:
                        raise ValueError("no evictable id")
                    pick = np.random.randint(free)  # noqa: NPY002
                    for s in range(occupied):
                        if pinned[cache[s]] != t + 1:
                            if pick == 0:
                                best = s
                                break
                            pick -= 1
                else:
                    for s in range(occupied):
                        v = cache[s]
                        if pinned[v] == t + 1:
                            continue
                        if best < 0:
                            best = s
                            continue
                        b = cache[best]
                        if policy == FIFO:
                            better = arrival[v] < arrival[b]
                        elif policy == LFU:
                            better = freq[v] < freq[b] or (
                                freq[v] == freq[b] and recency[v] < recency[b]
                            )
                        elif policy == LIFO:
                            better = arrival[v] > arrival[b]
                        elif policy == MRU:
                            better = recency[v] > recency[b]
                        else:
                            better = prev[v] < prev[b] or (
                                prev[v] == prev[b] and recency[v] < recency[b]
                            )
                        if better:
                            best = s
                    if best < 0:
                        raise ValueError("no evictable id")
                resident[cache[best]] = False
                cache[best] = cache[occupied - 1]
                occupied -= 1
            cache[occupied] = x
            occupied += 1
            _load(x, t, resident, seen, misses, cold)
            arrival[x] = clock
            prev[x] = recency[x]
            recency[x] = clock
            freq[x] = 1
            clock += 1
        # Hits end above this step's misses, keeping their previous recency order.
        if n_hit > 0:
            for x in hit[:n_hit][np.argsort(recency[hit[:n_hit]])]:
                prev[x] = recency[x]
                recency[x] = clock
                clock += 1
    return misses, cold


# Doubly linked FIFO lists over ids: `q[x]` is the list of id x (-1: none), `head` the oldest.


@numba.njit(cache=True)
def _unlink(x, q, prv, nxt, head, tail, qlen):
    a = q[x]
    p = prv[x]
    n = nxt[x]
    if p >= 0:
        nxt[p] = n
    else:
        head[a] = n
    if n >= 0:
        prv[n] = p
    else:
        tail[a] = p
    qlen[a] -= 1
    q[x] = -1


@numba.njit(cache=True)
def _append(x, a, q, prv, nxt, head, tail, qlen):
    q[x] = a
    prv[x] = tail[a]
    nxt[x] = -1
    if tail[a] >= 0:
        nxt[tail[a]] = x
    else:
        head[a] = x
    tail[a] = x
    qlen[a] += 1


@numba.njit(cache=True)
def _oldest_free(a, pinned, t, nxt, head):
    """Oldest unpinned id of list `a`, or -1."""
    o = head[a]
    while o >= 0 and pinned[o] == t + 1:
        o = nxt[o]
    return o


@numba.njit(cache=True)
def _two_queue(ids, offsets, newest, n_ids, slots, protected):
    """Two-queue eviction. Loaded ids enter the newest end of a FIFO "regular" queue;
    every hit moves, in rank order, to the newest end of a "protected" queue. Room for a step's
    misses is made at once: the oldest unpinned regular ids go first, then the oldest unpinned
    protected ones. After the step, the oldest protected ids beyond `protected` move to the
    newest end of regular."""
    q = np.full(n_ids, -1, np.int64)  # 0 regular, 1 protected
    prv = np.full(n_ids, -1, np.int64)
    nxt = np.full(n_ids, -1, np.int64)
    head = np.full(2, -1, np.int64)
    tail = np.full(2, -1, np.int64)
    qlen = np.zeros(2, np.int64)
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        need = qlen[0] + qlen[1] + n_miss - slots
        for a in range(2):
            x = head[a]
            while need > 0 and x >= 0:
                y = nxt[x]
                if pinned[x] != t + 1:
                    _unlink(x, q, prv, nxt, head, tail, qlen)
                    resident[x] = False
                    need -= 1
                x = y
        if need > 0:
            raise ValueError("no evictable id")
        for j in range(n_hit):
            x = hit[j]
            _unlink(x, q, prv, nxt, head, tail, qlen)
            _append(x, 1, q, prv, nxt, head, tail, qlen)
        for j in range(n_miss):
            x = miss[j]
            _append(x, 0, q, prv, nxt, head, tail, qlen)
            _load(x, t, resident, seen, misses, cold)
        while qlen[1] > protected:
            x = head[1]
            _unlink(x, q, prv, nxt, head, tail, qlen)
            _append(x, 0, q, prv, nxt, head, tail, qlen)
    return misses, cold


@numba.njit(cache=True)
def _clock(ids, offsets, newest, n_ids, slots):
    """CLOCK (second chance): circular slots; a hit sets the id's reference bit and a loaded id
    starts with it clear (as in libCacheSim). On a miss the hand clears set bits and replaces
    the first unpinned id whose bit is clear, then advances. Pinned ids are passed without
    clearing."""
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    ref = np.zeros(n_ids, np.bool_)
    cache = np.full(slots, -1, np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    hand = 0
    occupied = 0
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for j in range(n_hit):
            ref[hit[j]] = True
        for j in range(n_miss):
            x = miss[j]
            if occupied < slots:
                cache[occupied] = x
                occupied += 1
            else:
                turns = 0
                while True:
                    if turns > 3 * slots:
                        raise ValueError("clock: no evictable id")
                    v = cache[hand]
                    if pinned[v] == t + 1:
                        hand = (hand + 1) % slots
                    elif ref[v]:
                        ref[v] = False
                        hand = (hand + 1) % slots
                    else:
                        break
                    turns += 1
                resident[v] = False
                cache[hand] = x
                hand = (hand + 1) % slots
            ref[x] = False
            _load(x, t, resident, seen, misses, cold)
    return misses, cold


@numba.njit(cache=True)
def _sieve(ids, offsets, newest, n_ids, slots):
    """SIEVE (Zhang et al., NSDI'24): FIFO insertion order, a visited bit set on hits; the hand
    walks from the oldest id toward newer ones, clearing visited bits and evicting the first
    unvisited unpinned id, and stays where it stopped. Pinned ids are passed without clearing."""
    q = np.full(n_ids, -1, np.int64)
    prv = np.full(n_ids, -1, np.int64)
    nxt = np.full(n_ids, -1, np.int64)
    head = np.full(1, -1, np.int64)
    tail = np.full(1, -1, np.int64)
    qlen = np.zeros(1, np.int64)
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    visited = np.zeros(n_ids, np.bool_)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    hand = -1
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for j in range(n_hit):
            visited[hit[j]] = True
        for j in range(n_miss):
            x = miss[j]
            if qlen[0] >= slots:
                if qlen[0] == 0:
                    raise ValueError("sieve: no evictable id")
                o = hand if hand >= 0 else head[0]
                turns = 0
                while pinned[o] == t + 1 or visited[o]:
                    if pinned[o] != t + 1:
                        visited[o] = False
                    o = nxt[o] if nxt[o] >= 0 else head[0]
                    turns += 1
                    if turns > 3 * slots:
                        raise ValueError("sieve: no evictable id")
                hand = nxt[o]
                _unlink(o, q, prv, nxt, head, tail, qlen)
                resident[o] = False
            _append(x, 0, q, prv, nxt, head, tail, qlen)
            visited[x] = False
            _load(x, t, resident, seen, misses, cold)
    return misses, cold


@numba.njit(cache=True)
def _s3fifo(ids, offsets, newest, n_ids, slots):
    """S3-FIFO (Yang et al., SOSP'23): a small FIFO S (10% of the slots), a main FIFO M and a
    ghost FIFO G of ids evicted from S (as many as M's share). Hits increment a counter capped
    at 3. A loaded id enters S with counter 0, or M if it was in G when requested. Room is made
    from S while it holds its share, else from M. Leaving S, an id hit more than once moves to M
    with its counter (the paper's Algorithm 1), any other goes to G. Leaving M, an id with a
    nonzero counter is reinserted with the counter decremented, any other is dropped. Pinned ids
    rotate to the newest end of their queue; once a whole queue has rotated as pinned, the other
    queue is used."""
    S, M, G = 0, 1, 2
    q = np.full(n_ids, -1, np.int64)
    prv = np.full(n_ids, -1, np.int64)
    nxt = np.full(n_ids, -1, np.int64)
    head = np.full(3, -1, np.int64)
    tail = np.full(3, -1, np.int64)
    qlen = np.zeros(3, np.int64)
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    freq = np.zeros(n_ids, np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    small = max(1, slots // 10)
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for j in range(n_hit):
            x = hit[j]
            if freq[x] < 3:
                freq[x] += 1
        for j in range(n_miss):
            x = miss[j]
            in_g = q[x] == G  # classified before making room, which may trim G
            if in_g:
                _unlink(x, q, prv, nxt, head, tail, qlen)
            turns = 0
            rot_s = 0  # consecutive pinned ids rotated in S / in M
            rot_m = 0
            while qlen[S] + qlen[M] >= slots:
                turns += 1
                if turns > 16 * slots + 16:
                    raise ValueError("s3fifo: no evictable id")
                use_s = qlen[S] >= small or qlen[M] == 0
                if use_s and rot_s >= qlen[S]:
                    use_s = False
                elif not use_s and rot_m >= qlen[M]:
                    use_s = True
                if (use_s and rot_s >= qlen[S]) or (not use_s and rot_m >= qlen[M]):
                    raise ValueError("s3fifo: no evictable id")
                if use_s:
                    o = head[S]
                    _unlink(o, q, prv, nxt, head, tail, qlen)
                    if pinned[o] == t + 1:
                        _append(o, S, q, prv, nxt, head, tail, qlen)
                        rot_s += 1
                    elif freq[o] > 1:
                        rot_s = 0
                        rot_m = 0
                        _append(o, M, q, prv, nxt, head, tail, qlen)
                    else:
                        resident[o] = False
                        _append(o, G, q, prv, nxt, head, tail, qlen)
                        while qlen[G] > slots - small:
                            _unlink(head[G], q, prv, nxt, head, tail, qlen)
                else:
                    o = head[M]
                    _unlink(o, q, prv, nxt, head, tail, qlen)
                    if pinned[o] == t + 1:
                        _append(o, M, q, prv, nxt, head, tail, qlen)
                        rot_m += 1
                    elif freq[o] > 0:
                        rot_m = 0
                        freq[o] -= 1
                        _append(o, M, q, prv, nxt, head, tail, qlen)
                    else:
                        resident[o] = False
            _append(x, M if in_g else S, q, prv, nxt, head, tail, qlen)
            freq[x] = 0
            _load(x, t, resident, seen, misses, cold)
    return misses, cold


@numba.njit(cache=True)
def _arc(ids, offsets, newest, n_ids, slots):
    """ARC (Megiddo & Modha, FAST'03): resident LRU lists T1 / T2 for ids used once / more than
    once, ghost lists B1 / B2 of their evicted ids, and an adaptive target p for |T1|. Hits move
    to the newest end of T2, in rank order. Misses are loaded one at a time by ARC's cases: a
    ghost hit in B1 / B2 adapts p and enters T2; a new id enters T1 after case IV-A
    (|T1| + |B1| = c: drop B1's oldest id, or drop T1's oldest unpinned id outright if B1 is
    empty) or IV-B (drop B2's oldest id if the directory holds 2c). REPLACE takes the oldest
    unpinned id of the list it chooses, or of the other list if that one holds only pinned ids,
    and moves it to the matching ghost list."""
    T1, T2, B1, B2 = 0, 1, 2, 3
    q = np.full(n_ids, -1, np.int64)
    prv = np.full(n_ids, -1, np.int64)
    nxt = np.full(n_ids, -1, np.int64)
    head = np.full(4, -1, np.int64)
    tail = np.full(4, -1, np.int64)
    qlen = np.zeros(4, np.int64)
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    p = 0.0
    c = slots
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for j in range(n_hit):
            x = hit[j]
            _unlink(x, q, prv, nxt, head, tail, qlen)
            _append(x, T2, q, prv, nxt, head, tail, qlen)
        for j in range(n_miss):
            x = miss[j]
            in_b1 = q[x] == B1
            in_b2 = q[x] == B2
            if in_b1:
                p = min(float(c), p + max(qlen[B2] / max(qlen[B1], 1), 1.0))
                _unlink(x, q, prv, nxt, head, tail, qlen)
            elif in_b2:
                p = max(0.0, p - max(qlen[B1] / max(qlen[B2], 1), 1.0))
                _unlink(x, q, prv, nxt, head, tail, qlen)
            elif qlen[T1] + qlen[B1] >= c:
                if qlen[T1] < c:
                    _unlink(head[B1], q, prv, nxt, head, tail, qlen)
                else:
                    o = _oldest_free(T1, pinned, t, nxt, head)
                    if o < 0:
                        raise ValueError("arc: no evictable id")
                    _unlink(o, q, prv, nxt, head, tail, qlen)
                    resident[o] = False
            elif qlen[T1] + qlen[T2] + qlen[B1] + qlen[B2] >= 2 * c and qlen[B2] > 0:
                _unlink(head[B2], q, prv, nxt, head, tail, qlen)
            if qlen[T1] + qlen[T2] >= c:  # REPLACE
                take_t1 = qlen[T1] > 0 and (qlen[T1] > p or (in_b2 and qlen[T1] == p))
                o = _oldest_free(T1 if take_t1 else T2, pinned, t, nxt, head)
                ghost = B1 if take_t1 else B2
                if o < 0:
                    o = _oldest_free(T2 if take_t1 else T1, pinned, t, nxt, head)
                    ghost = B2 if take_t1 else B1
                if o < 0:
                    raise ValueError("arc: no evictable id")
                _unlink(o, q, prv, nxt, head, tail, qlen)
                resident[o] = False
                _append(o, ghost, q, prv, nxt, head, tail, qlen)
            _append(x, T2 if (in_b1 or in_b2) else T1, q, prv, nxt, head, tail, qlen)
            cached = qlen[T1] + qlen[T2]
            if cached > c or qlen[T1] + qlen[B1] > c or cached + qlen[B1] + qlen[B2] > 2 * c:
                raise ValueError("arc: invariant violated")
            _load(x, t, resident, seen, misses, cold)
    return misses, cold


@numba.njit(cache=True)
def _2q_full(ids, offsets, newest, n_ids, slots):
    """Full 2Q (Johnson & Shasha, VLDB'94): a FIFO A1in of new ids (25% of the slots; hits there
    move nothing), a ghost FIFO A1out of ids evicted from A1in (50% of the slots) and a main
    LRU Am. A miss whose id is in A1out when requested goes to Am, any other to A1in. Eviction
    takes the oldest unpinned A1in id while A1in is over its share (or Am is empty), otherwise
    the least recently used unpinned Am id; if the chosen queue holds only pinned ids the other
    is used. Ids evicted from A1in always go to A1out."""
    A1, AM, OUT = 0, 1, 2
    q = np.full(n_ids, -1, np.int64)
    prv = np.full(n_ids, -1, np.int64)
    nxt = np.full(n_ids, -1, np.int64)
    head = np.full(3, -1, np.int64)
    tail = np.full(3, -1, np.int64)
    qlen = np.zeros(3, np.int64)
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    k_in = max(1, slots // 4)
    k_out = max(1, slots // 2)
    for t in range(steps):
        n_hit, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for j in range(n_hit):
            x = hit[j]
            if q[x] == AM:
                _unlink(x, q, prv, nxt, head, tail, qlen)
                _append(x, AM, q, prv, nxt, head, tail, qlen)
        for j in range(n_miss):
            x = miss[j]
            in_out = q[x] == OUT  # classified before reclaiming, which may trim A1out
            if in_out:
                _unlink(x, q, prv, nxt, head, tail, qlen)
            if qlen[A1] + qlen[AM] >= slots:
                o = -1
                if qlen[A1] > k_in or qlen[AM] == 0:
                    o = _oldest_free(A1, pinned, t, nxt, head)
                from_a1 = o >= 0
                if o < 0:
                    o = _oldest_free(AM, pinned, t, nxt, head)
                    if o < 0:
                        o = _oldest_free(A1, pinned, t, nxt, head)
                        from_a1 = True
                        if o < 0:
                            raise ValueError("2q: no evictable id")
                _unlink(o, q, prv, nxt, head, tail, qlen)
                if from_a1:
                    _append(o, OUT, q, prv, nxt, head, tail, qlen)
                    while qlen[OUT] > k_out:
                        _unlink(head[OUT], q, prv, nxt, head, tail, qlen)
                resident[o] = False
            _append(x, AM if in_out else A1, q, prv, nxt, head, tail, qlen)
            _load(x, t, resident, seen, misses, cold)
    return misses, cold


@numba.njit(cache=True)
def _next_use(ids, offsets, n_ids):
    """For every request, the next step that requests the same id (the number of steps if none)."""
    steps = len(offsets) - 1
    out = np.empty(len(ids), np.int64)
    upcoming = np.full(n_ids, steps, np.int64)
    for t in range(steps - 1, -1, -1):
        for i in range(offsets[t], offsets[t + 1]):
            out[i] = upcoming[ids[i]]
        for i in range(offsets[t], offsets[t + 1]):
            upcoming[ids[i]] = t
    return out


@numba.njit(cache=True)
def _belady(ids, offsets, newest, n_ids, slots, next_use):
    """The offline optimum under the same rules: room for a step's misses is made by evicting
    the unpinned ids whose next request is furthest away (ties: the smallest id)."""
    steps = len(offsets) - 1
    misses = np.zeros(steps, np.int64)
    cold = np.zeros(steps, np.int64)
    resident = np.zeros(n_ids, np.bool_)
    seen = np.zeros(n_ids, np.bool_)
    pinned = np.zeros(n_ids, np.int64)
    upcoming = np.zeros(n_ids, np.int64)  # next request of each resident id
    cache = np.empty(slots, np.int64)
    width = np.max(offsets[1:] - offsets[:-1])
    hit = np.empty(width, np.int64)
    miss = np.empty(width, np.int64)
    occupied = 0
    for t in range(steps):
        _, n_miss = _split(ids, offsets, t, newest, pinned, resident, hit, miss)
        for _ in range(occupied + n_miss - slots):
            best = -1
            for s in range(occupied):
                v = cache[s]
                if pinned[v] == t + 1:
                    continue
                if best < 0:
                    best = s
                    continue
                b = cache[best]
                if upcoming[v] > upcoming[b] or (upcoming[v] == upcoming[b] and v < b):
                    best = s
            if best < 0:
                raise ValueError("no evictable id")
            resident[cache[best]] = False
            cache[best] = cache[occupied - 1]
            occupied -= 1
        for j in range(n_miss):
            x = miss[j]
            cache[occupied] = x
            occupied += 1
            _load(x, t, resident, seen, misses, cold)
        for i in range(offsets[t], offsets[t + 1]):
            if ids[i] != newest[t]:
                upcoming[ids[i]] = next_use[i]
    return misses, cold


QUEUE = {"clock": _clock, "sieve": _sieve, "s3fifo": _s3fifo, "arc": _arc, "2q_full": _2q_full}


def simulate(
    streams: Streams, policy: str, slots, *, order: str = "recency", seed: int = RANDOM_SEED
) -> Counts:
    """Replay every layer of `streams` through its own cache of `slots` historical ids (one int,
    or one per layer; see `accounting.historical_slots`). `order` applies to LRU only and
    `seed` to Random only (every layer starts from it)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; known: {POLICIES}")
    if order not in accounting.ORDERS:
        raise ValueError(f"order must be one of {accounting.ORDERS}")
    if policy != "lru" and order != "recency":
        raise ValueError(f"order {order!r} is defined for lru only, not for {policy!r}")
    slots = accounting.check_slots(streams, slots)
    requests, misses, cold = [], [], []
    for layer in range(streams.layers):
        args = (
            streams.ids[layer],
            streams.offsets[layer],
            streams.newest,
            streams.n_ids,
            int(slots[layer]),
        )
        if policy == "lru":
            out = _lru(*args, order == "rank")[1:]
        elif policy in SCAN:
            out = _scan(*args, SCAN[policy], seed)
        elif policy in TWO_QUEUE:
            out = _two_queue(*args, args[4] * TWO_QUEUE[policy] // 16)
        elif policy == "belady":
            out = _belady(*args, _next_use(*args[:2], streams.n_ids))
        else:
            out = QUEUE[policy](*args)
        requests.append(np.diff(streams.offsets[layer]))
        misses.append(out[0])
        cold.append(out[1])
    return Counts(*(np.stack(a, axis=1) for a in (requests, misses, cold)), unit=streams.unit)


def run(
    request: str,
    out_dir: Path = Path("out"),
    *,
    block: str = "1a",
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    policies: tuple[str, ...] = POLICIES,
    budgets: tuple[int, ...] = BUDGETS,
    reserve_newest: tuple[bool, ...] = (True, False),
    order: str = "recency",
) -> Path:
    """Replay one request and write `out_dir/replay/<block>/<request>.json`; returns that path.

    One row per policy, budget and capacity convention: `reserve_newest=True` is the canonical
    accounting (variant `default`), `False` the one block 1a's figure and table read
    (`newest-extra`). `order="rank"` is available for LRU alone."""
    path = results.path(Path(out_dir) / "replay", block, request)
    results.check_absent(path, force=force)
    streams = traces.load_streams(Path(traces_dir) / request)
    rows = []
    for policy in policies:
        for budget in budgets:
            for reserve in reserve_newest:
                slots = accounting.historical_slots(
                    budget, reserve_newest=reserve, unit=streams.unit
                )
                counts = simulate(streams, policy, slots, order=order)
                variant = accounting.variant(reserve_newest=reserve, order=order)
                rows.append(results.row(policy, budget, variant, **results.sums(counts)))
    doc = results.new(block, request, rows, unit=streams.unit, trace_sha256=streams.trace_id)
    return results.write(path, doc, force=force)


def main(argv=None) -> int:
    p = cli.experiment_parser("kvmiss replay 1a", ("1a",))
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES, metavar="NAME")
    p.add_argument("--budgets", nargs="+", type=int, default=BUDGETS, metavar="TOKENS")
    p.add_argument(
        "--newest",
        choices=("reserved", "extra", "both"),
        default="both",
        help="the newest page's slot comes out of the budget (reserved, canonical) or not "
        "(extra, as block 1a's figure and table read)",
    )
    p.add_argument("--order", choices=accounting.ORDERS, default="recency", help="lru only")
    args = p.parse_args(argv)
    job = partial(
        cli.exit_code,
        run,
        out_dir=args.out,
        block=args.block,
        traces_dir=args.traces,
        force=args.force,
        policies=tuple(args.policies),
        budgets=tuple(args.budgets),
        reserve_newest={"reserved": (True,), "extra": (False,), "both": (True, False)}[args.newest],
        order=args.order,
    )
    requests = args.request or prompts.requests(split="test", workload="pg19")
    if not requests:
        p.error("the manifest lists no PG-19 test request: give --request")
    return max(parallel_map(job, requests, args.jobs))
