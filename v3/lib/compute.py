"""Optional local-first parallel map & Coiled burst-compute hook for modeling-agentic v3.

Defaults strictly to zero-cloud-spend local execution (`mode="local"`). Only dispatches to
an explicitly supplied Dask/Coiled client when `mode="auto"` or `mode="dask"` AND pilot
single-evaluation latency exceeds `latency_threshold_s` (e.g., heavy agent-based sweeps).
"""
from __future__ import annotations

import concurrent.futures
import os
import time
from typing import Any, Callable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def profile_unit_latency(fn: Callable[[T], R], sample_item: T) -> tuple[R, float]:
    """Run one pilot evaluation and return (result, wall_seconds)."""
    t0 = time.monotonic()
    res = fn(sample_item)
    return res, round(time.monotonic() - t0, 4)


def parallel_map(
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    mode: str = "local",
    max_workers: int | None = None,
    dask_client: Any | None = None,
    latency_threshold_s: float = 1.0,
    min_burst_items: int = 32,
    use_processes: bool = False,
) -> tuple[list[R], dict[str, Any]]:
    """Map `fn` over `items` in deterministic order with optional Dask/Coiled burst offload.

    Returns `(results, telemetry_dict)`.
    """
    seq = list(items)
    n = len(seq)
    if n == 0:
        return [], {"backend": "none", "n_items": 0, "pilot_seconds": 0.0, "total_seconds": 0.0}

    t_all = time.monotonic()
    first_res, pilot_s = profile_unit_latency(fn, seq[0])
    if n == 1:
        return [first_res], {
            "backend": "serial",
            "n_items": 1,
            "pilot_seconds": pilot_s,
            "total_seconds": round(time.monotonic() - t_all, 4),
        }

    rest = seq[1:]
    want_dask = (
        dask_client is not None
        and (mode == "dask" or (mode == "auto" and pilot_s >= latency_threshold_s and n >= min_burst_items))
    )

    if want_dask:
        futures = dask_client.map(fn, rest)
        rest_res = list(dask_client.gather(futures))
        backend = "dask_client"
    else:
        workers = max(1, min(max_workers or (os.cpu_count() or 2), len(rest)))
        if workers == 1 or pilot_s < 0.002:
            rest_res = [fn(x) for x in rest]
            backend = "local_serial"
        else:
            pool_cls = (
                concurrent.futures.ProcessPoolExecutor
                if use_processes
                else concurrent.futures.ThreadPoolExecutor
            )
            with pool_cls(max_workers=workers) as ex:
                rest_res = list(ex.map(fn, rest))
            backend = "local_process_pool" if use_processes else "local_thread_pool"

    return [first_res, *rest_res], {
        "backend": backend,
        "n_items": n,
        "pilot_seconds": pilot_s,
        "total_seconds": round(time.monotonic() - t_all, 4),
    }
