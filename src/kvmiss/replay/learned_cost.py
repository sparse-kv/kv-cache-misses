"""Standalone GPU timing for the last column of Table 8, using synthetic page scores."""

import argparse
import json
import statistics
import time

from kvmiss.replay.learned import EMA, SELECTED

SHAPE = (32, 48, 6336)  # requests, layers, pages
CAPACITY = 4096 // 16
WARMUP, CALLS = 3, 50


def _rank(x):
    import torch

    order = x.argsort(descending=True)
    index = torch.arange(x.size(-1), device=x.device)
    ranks = torch.empty_like(order).scatter_(-1, order, index.expand_as(order))
    return ((ranks + 1) / SELECTED).log2()


def _priority(a, b, age, count, position, w):
    wait = w[0] * a + w[1] * b + w[2] * age.log1p() + w[3] * count.log1p()
    return -(wait + w[4] * position + w[5])


def _distance(scores, smooth, cut, scale, step, last, count, position, w):
    def feature(x):
        z = (x - cut) / scale
        return z.sign() * z.abs().log1p()

    return _priority(feature(scores), feature(smooth), step - last, count, position, w)


def _update(cache, picks, priority):
    import torch

    # The synthetic workload allows up to 32 demand evictions and one optional swap.
    active = torch.zeros_like(cache).scatter_(-1, picks, True)
    misses = (~cache.gather(-1, picks)).sum(-1, keepdim=True)
    victims = priority.masked_fill(active | ~cache, torch.inf).topk(33, largest=False)
    candidate = priority.masked_fill(active | cache, -torch.inf).max(-1, keepdim=True)
    boundary = misses.clamp_max(32)
    prefetch = candidate.values > victims.values.gather(-1, boundary)
    evict = torch.arange(33, device=cache.device) < boundary + prefetch
    cache.scatter_(-1, victims.indices, ~evict)
    cache.scatter_(-1, picks, True)
    cache.scatter_(-1, candidate.indices, prefetch)
    return victims.indices.masked_fill(~evict, -1), candidate.indices.masked_fill(~prefetch, -1)


def _measure(distance):
    import torch

    torch.manual_seed(0)
    w = torch.randn(6, SHAPE[1], 1, device="cuda")
    base = torch.randn(SHAPE, device="cuda")
    cache = torch.zeros_like(base, dtype=torch.bool)
    cache.scatter_(-1, base.topk(CAPACITY).indices, True)
    smooth = base.clone()
    last = torch.zeros_like(base)
    count = torch.zeros_like(base)
    samples = []
    for t in range(1, WARMUP + CALLS + 1):
        scores = base + 0.05 * torch.randn_like(base)
        picks = scores.topk(SELECTED).indices
        torch.cuda.synchronize()
        start = time.perf_counter()
        smooth.mul_(EMA).add_(scores, alpha=1 - EMA)
        position = torch.arange(SHAPE[-1] - 1, -1, -1, device="cuda", dtype=scores.dtype).log1p()
        step = torch.tensor(float(t), device="cuda")
        if distance is None:
            priority = _priority(_rank(scores), _rank(smooth), step - last, count, position, w)
        else:
            cut = scores.gather(-1, picks).amin(-1, keepdim=True)
            spread = scores.std(-1, keepdim=True) + 1e-6
            priority = distance(scores, smooth, cut, spread, step, last, count, position, w)
        _update(cache, picks, priority)
        last.scatter_(-1, picks, float(t))
        count.scatter_add_(-1, picks, torch.ones_like(picks, dtype=scores.dtype))
        torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        if t > WARMUP:
            samples.append(elapsed)
        if not (cache.sum(-1) == CAPACITY).all().item():
            raise ValueError("synthetic demand exceeded the eviction limit")
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kvmiss learned-cost", description=__doc__)
    parser.parse_args(argv)
    try:
        import torch
    except ImportError:
        parser.error("requires the gpu extra")
    if not torch.cuda.is_available():
        parser.error("requires a CUDA GPU and the gpu extra")
    with torch.no_grad():
        report = {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "shape": SHAPE,
            "capacity_pages": CAPACITY,
            "warmup": WARMUP,
            "linear": _measure(None),
            "distance": _measure(torch.compile(_distance)),
        }
    print(json.dumps(report, indent=2))
    return 0
