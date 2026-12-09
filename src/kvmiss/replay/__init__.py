"""The levers, replayed on recorded traces: eviction policies, learned eviction, per-layer
budgets, skipping, and their combinations."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor


def _one_thread() -> None:
    """Keep a worker's numerical libraries to one thread: the workers are the parallelism."""
    os.environ["OMP_NUM_THREADS"] = "1"


def parallel_map(fn, tasks, jobs: int) -> list:
    """`[fn(task) for task in tasks]`, in up to `jobs` spawned worker processes."""
    tasks = list(tasks)
    if jobs <= 1 or len(tasks) <= 1:
        return [fn(task) for task in tasks]
    context = multiprocessing.get_context("spawn")
    workers = min(jobs, len(tasks))
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_one_thread) as pool:
        return list(pool.map(fn, tasks))
