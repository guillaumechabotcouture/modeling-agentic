"""Local-first parallel map & Coiled/Dask burst-compute bridge for modeling-agentic v3.

Defaults strictly to zero-cloud-spend local execution (`$0` cloud spend for fast ODE models).
When a Coiled/Dask cluster is active in the environment (`MA_COMPUTE_SCHEDULER` or
`MA_COMPUTE_RESOURCE`) and projected CPU work exceeds `cpu_seconds_threshold`, `burst_map`
automatically fans out batches through `scripts/compute.py::map_fn()` with durable progress
records, worker-loss resubmission, and core-hour budget caps.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_REPO_ROOT = Path(__file__).resolve().parents[2]


def cloud_burst_available(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when a Coiled/Dask scheduler is configured and compute is not forced local.

    `MA_COMPUTE_RESOURCE` alone is a worker-pool selector and cannot dispatch without `MA_COMPUTE_SCHEDULER`.
    """
    env = os.environ if environ is None else environ
    if str(env.get("V3_COMPUTE_MODE") or "").strip().lower() == "local":
        return False
    if str(env.get("MA_COMPUTE_BACKEND") or "").strip().lower() == "local":
        return False
    return bool(str(env.get("MA_COMPUTE_SCHEDULER") or "").strip())


def compute_status(
    *,
    mode: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize active local vs cloud-burst configuration for telemetry and prompt gating."""
    env = os.environ if environ is None else environ
    eff_mode = (mode or str(env.get("V3_COMPUTE_MODE") or "auto")).strip().lower()
    if eff_mode not in ("local", "auto", "coiled", "dask"):
        eff_mode = "auto"
    scheduler = str(env.get("MA_COMPUTE_SCHEDULER") or "").strip() or None
    resource = str(env.get("MA_COMPUTE_RESOURCE") or "").strip() or None
    has_cluster = bool(scheduler) and str(env.get("MA_COMPUTE_BACKEND") or "").strip().lower() != "local"
    cloud_active = has_cluster and eff_mode != "local"
    return {
        "mode": eff_mode,
        "cloud_available": has_cluster,
        "cloud_active": cloud_active,
        "scheduler_set": bool(scheduler),
        "resource": resource,
        "max_core_hours": str(env.get("MA_COMPUTE_MAX_CORE_HOURS") or "").strip() or None,
        "target_workers": str(env.get("MA_COMPUTE_TARGET_WORKERS") or "").strip() or None,
    }


def _load_scripts_compute() -> Any:
    """Dynamically load `scripts/compute.py` from the repository root."""
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    mod_path = _REPO_ROOT / "scripts" / "compute.py"
    if not mod_path.is_file():
        raise RuntimeError(f"Retained compute backend not found at {mod_path}")
    mod_name = "ma_scripts_compute"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load compute backend spec from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_local_fn(run_dir: Path, fn_spec: str) -> Callable[[Any], Any]:
    """Load `path/to/file.py::func_name` relative to `run_dir` without spawning workers."""
    path_s, sep, fn_name = fn_spec.partition("::")
    if not sep or not fn_name:
        raise ValueError(f"fn_spec must be '<path.py>::<callable>', got {fn_spec!r}")
    p = Path(path_s)
    full = p if p.is_absolute() else (run_dir / p)
    for sp in (str(run_dir), str(full.parent), str(_REPO_ROOT)):
        if sp not in sys.path:
            sys.path.insert(0, sp)
    mod_name = f"v3_burst_pilot_{abs(hash(str(full)))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(full))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module for fn_spec={fn_spec!r}")
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules BEFORE exec_module so @dataclass with postponed annotations resolves cleanly
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise ValueError(f"{fn_spec}: {fn_name!r} is not callable")
    return fn


def profile_unit_latency(fn: Callable[[T], R], sample_item: T) -> tuple[R, float]:
    """Run one pilot evaluation and return (result, wall_seconds)."""
    t0 = time.monotonic()
    res = fn(sample_item)
    return res, round(time.monotonic() - t0, 4)


def burst_map(
    fn_spec: str,
    items: Sequence[Any],
    *,
    run_dir: str | Path,
    mode: str = "env",
    pilot_fn: Callable[[Any], Any] | None = None,
    cpu_seconds_threshold: float = 120.0,
    min_burst_items: int = 16,
    max_workers: int | None = None,
    max_core_hours: float | None = None,
    purpose: str | None = None,
    timeout_s: float | None = None,
    ledger: bool = True,
    use_processes: bool = False,
    environ: Mapping[str, str] | None = None,
    _compute_module: Any | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Map a worker-importable `fn_spec` over `items`, auto-bursting to Coiled/Dask when heavy.

    1. Profiles item 0 locally to measure exact single-item latency (`pilot_s`).
    2. Computes `projected_cpu_s = pilot_s * len(items)`.
    3. Routes remaining items through `scripts/compute.py::map_fn(..., backend='dask')` ONLY when:
       - `mode` is `'coiled'` / `'dask'` (fails closed if no cluster is configured), OR
       - `mode` is `'auto'` AND a cluster is configured (`MA_COMPUTE_SCHEDULER` / `MA_COMPUTE_RESOURCE`)
         AND `len(items) >= min_burst_items` AND `projected_cpu_s >= cpu_seconds_threshold`.
    4. Otherwise evaluates locally with zero cloud spend.
    """
    if max_core_hours is not None:
        if not (isinstance(max_core_hours, (int, float)) and not isinstance(max_core_hours, bool)
                and math.isfinite(float(max_core_hours)) and float(max_core_hours) > 0.0):
            raise ValueError(f"max_core_hours must be a finite positive number, got {max_core_hours!r}")
    env = os.environ if environ is None else environ
    eff_mode = (str(env.get("V3_COMPUTE_MODE") or "auto") if mode == "env" else mode).strip().lower()
    if eff_mode not in ("local", "auto", "coiled", "dask"):
        raise ValueError(f"Unsupported compute mode {mode!r}; expected local|auto|coiled|dask")

    run_path = Path(run_dir).resolve()
    seq = list(items)
    n = len(seq)
    st = compute_status(mode=eff_mode, environ=env)
    if n == 0:
        return [], {
            "backend": "none",
            "mode": eff_mode,
            "n_items": 0,
            "pilot_seconds": 0.0,
            "projected_cpu_seconds": 0.0,
            "total_seconds": 0.0,
            "cloud_available": st["cloud_available"],
        }

    if eff_mode in ("coiled", "dask") and not st["cloud_available"]:
        raise RuntimeError(
            f"compute mode '{eff_mode}' requested, but no Coiled/Dask cluster is configured "
            "(set MA_COMPUTE_SCHEDULER or MA_COMPUTE_RESOURCE via cloud/run_cluster.py or cloud/vm_job.py)."
        )

    t_all = time.monotonic()
    local_fn = pilot_fn if pilot_fn is not None else _load_local_fn(run_path, fn_spec)
    first_res, pilot_s = profile_unit_latency(local_fn, seq[0])
    projected_cpu_s = round(pilot_s * n, 3)

    if n == 1:
        return [first_res], {
            "backend": "local_serial",
            "mode": eff_mode,
            "n_items": 1,
            "pilot_seconds": pilot_s,
            "projected_cpu_seconds": projected_cpu_s,
            "total_seconds": round(time.monotonic() - t_all, 4),
            "cloud_available": st["cloud_available"],
        }

    rest = seq[1:]
    want_burst = (
        eff_mode in ("coiled", "dask")
        or (
            eff_mode == "auto"
            and st["cloud_available"]
            and n >= min_burst_items
            and projected_cpu_s >= cpu_seconds_threshold
        )
    )

    dask_summary: dict[str, Any] | None = None
    if want_burst:
        comp = _compute_module if _compute_module is not None else _load_scripts_compute()
        rows, dask_summary = comp.map_fn(
            str(run_path),
            fn_spec,
            rest,
            backend="dask",
            max_workers=max_workers,
            timeout_s=timeout_s,
            ledger=ledger,
            max_core_hours=max_core_hours,
            purpose=purpose or f"v3_burst:{fn_spec}",
        )
        rows_sorted = sorted(rows, key=lambda r: int(r.get("i", -1)))
        indices = [int(r.get("i", -1)) for r in rows_sorted]
        failed = [r for r in rows_sorted if not r.get("ok")]
        if failed or indices != list(range(len(rest))):
            sample = [f"i={r.get('i')}: {r.get('error', 'unknown')}" for r in failed[:5]]
            raise RuntimeError(
                f"Coiled/Dask burst_map failed ({len(failed)} failed, {len(rows_sorted)}/{len(rest)} returned, "
                f"indices_ok={indices == list(range(len(rest)))}): "
                + "; ".join(sample)
            )
        rest_res = [r["result"] for r in rows_sorted]
        backend = "coiled_dask"
    else:
        workers = max(1, min(max_workers or (os.cpu_count() or 2), len(rest)))
        if workers == 1 or pilot_s < 0.002:
            rest_res = [local_fn(x) for x in rest]
            backend = "local_serial"
        else:
            pool_cls = (
                concurrent.futures.ProcessPoolExecutor
                if use_processes
                else concurrent.futures.ThreadPoolExecutor
            )
            with pool_cls(max_workers=workers) as ex:
                rest_res = list(ex.map(local_fn, rest))
            backend = "local_process_pool" if use_processes else "local_thread_pool"

    meta: dict[str, Any] = {
        "backend": backend,
        "mode": eff_mode,
        "n_items": n,
        "pilot_seconds": pilot_s,
        "projected_cpu_seconds": projected_cpu_s,
        "total_seconds": round(time.monotonic() - t_all, 4),
        "cloud_available": st["cloud_available"],
    }
    if dask_summary is not None:
        meta["dask_summary"] = dask_summary
    return [first_res, *rest_res], meta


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
    fn_spec: str | None = None,
    run_dir: str | Path | None = None,
    cpu_seconds_threshold: float = 120.0,
    max_core_hours: float | None = None,
    purpose: str | None = None,
    _compute_module: Any | None = None,
) -> tuple[list[R], dict[str, Any]]:
    """Map `fn` over `items` in deterministic order with optional Dask/Coiled burst offload.

    When `fn_spec` and `run_dir` are supplied and `mode` is `'auto'`, `'coiled'`, or `'dask'`,
    delegates to `burst_map()` (durable `scripts/compute.py::map_fn` bridge). Otherwise runs
    locally or against an explicitly supplied `dask_client`.
    """
    if fn_spec and run_dir is not None and mode in ("env", "auto", "coiled", "dask"):
        return burst_map(
            fn_spec,
            items,
            run_dir=run_dir,
            mode=mode,
            pilot_fn=fn,
            cpu_seconds_threshold=cpu_seconds_threshold,
            min_burst_items=min_burst_items,
            max_workers=max_workers,
            max_core_hours=max_core_hours,
            purpose=purpose,
            use_processes=use_processes,
            _compute_module=_compute_module,
        )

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
