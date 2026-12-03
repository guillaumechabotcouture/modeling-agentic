#!/usr/bin/env python3
"""Workload-adaptive compute routing & ephemeral Coiled Dask burst for heavy ANALYZE steps (PR 8).

    python3 toolkit/analysis/compute_router.py --self-test

Default policy (`--compute local`) stays 100% local using multi-slot parallel workers (`MA_ENGINE_WORKERS`).
Under `--compute auto`, `ANALYZE` estimates local wall-clock runtime from `ENGINE_ADMIT`'s measured single-eval
latency (`engine_build/admission.json`) and spec workload size (`n_units`, `n_packages`, calibration structure,
`uncertainty.draws`):
- Fast models (`estimated_local_sec < 180s`) stay `--compute local` (zero cloud cold-start latency, $0 cloud cost).
- Private local data (`has_private_data=True`) stays local under `auto` unless the user explicitly opts in with
  `--compute coiled`.
- Heavy `ANALYZE` workloads (`>= 180s` estimated locally, or explicit `--compute coiled`) provision a short-lived
  ephemeral Coiled Dask cluster ONLY for the `ANALYZE` step (`MA_COMPUTE_SCHEDULER`), then tear it down
  unconditionally in a `finally:` block before `CRITIQUE` and `WRITE` (never holding idle VMs during LLM reasoning).
- Any Coiled unavailability, missing credentials, or startup error falls back cleanly to parallel local workers so
  cloud hiccups never abort a run. Nothing here names a disease or place.
"""
from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import secrets
import sys
import tempfile
import time
import types
from collections.abc import Callable, Mapping
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRODUCER = "toolkit/analysis/compute_router.py"
ROUTE_REL = "analysis/compute_route.json"
VALID_MODES = ("local", "auto", "coiled")
BURST_THRESHOLD_S = 180.0
DEFAULT_IDLE_TIMEOUT = "10 minutes"
DEFAULT_VM_TYPE = "Standard_D8s_v5"
DEFAULT_SCHEDULER_VM_TYPE = "Standard_D2s_v5"
MIN_BURST_WORKERS = 2
MAX_BURST_WORKERS = 8


def normalize_mode(mode: str | None) -> str:
    m = str(mode or "local").strip().lower()
    if m not in VALID_MODES:
        raise ValueError(f"compute mode must be one of {VALID_MODES}, got {mode!r}")
    return m


def _read_eval_ms(run_dir: str, spec_raw: Mapping[str, Any]) -> tuple[float, str, float | None]:
    """Read measured single-eval latency (ms) and optional `projected_psa_s` from `engine_build/admission.json`."""
    adm_p = os.path.join(run_dir, "engine_build", "admission.json")
    proj_psa_s: float | None = None
    if os.path.isfile(adm_p):
        try:
            adm = json.loads(open(adm_p, encoding="utf-8").read())
            if isinstance(adm, Mapping):
                checks = adm.get("checks")
                if isinstance(checks, Mapping):
                    a1 = checks.get("A1")
                    perf = a1.get("perf") if isinstance(a1, Mapping) else None
                    if isinstance(perf, Mapping):
                        pp = perf.get("projected_psa_s")
                        if isinstance(pp, (int, float)) and not isinstance(pp, bool) and pp > 0:
                            proj_psa_s = float(pp)
                        for key in ("median_ms", "p95_ms", "max_ms"):
                            v = perf.get(key)
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                                return float(v), f"admission.checks.A1.perf.{key}", proj_psa_s
        except (OSError, ValueError):
            pass
    eng = spec_raw.get("engine")
    if isinstance(eng, Mapping) and isinstance(eng.get("build"), Mapping):
        bkind = str(eng["build"].get("kind") or "closed_form")
        if bkind == "starsim_module":
            return 500.0, "default_starsim_module", proj_psa_s
        return 5.0, "default_built_closed_form", proj_psa_s
    return 1.5, "default_registered_engine", proj_psa_s


def _count_csv_rows(path: str) -> int:
    if not path or not os.path.isfile(path):
        return 0
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return sum(1 for _ in csv.DictReader(f))
    except OSError:
        return 0


def estimate_analyze_workload(
    run_dir: str,
    spec_raw: Mapping[str, Any],
    *,
    local_cores: int | None = None,
) -> dict[str, Any]:
    """Estimate `ANALYZE` engine evaluation count and local parallel wall-clock time in seconds."""
    if local_cores is not None:
        cores = max(1, int(local_cores))
    else:
        from lib import sys_limits as SL
        cores = SL.effective_cpu_count()
    eff_local_workers = min(4, cores)
    t_eval_ms, t_src, proj_psa_s = _read_eval_ms(run_dir, spec_raw)

    du = spec_raw.get("decision_units") if isinstance(spec_raw.get("decision_units"), Mapping) else {}
    units_rel = str(du.get("csv") or "")
    n_units = max(1, _count_csv_rows(os.path.join(run_dir, units_rel)) if units_rel else 1)

    opts = spec_raw.get("options") if isinstance(spec_raw.get("options"), Mapping) else {}
    pkgs = opts.get("packages")
    if isinstance(pkgs, Mapping) and not pkgs.get("generate"):
        n_packages = max(1, len(pkgs))
    elif isinstance(opts.get("components"), Mapping):
        n_packages = max(2, min(16, 2 ** min(len(opts["components"]), 4)))
    else:
        n_packages = 2

    an = spec_raw.get("analysis") if isinstance(spec_raw.get("analysis"), Mapping) else {}
    eval_kind = str(an.get("evaluation") or "direct")
    uq = spec_raw.get("uncertainty") if isinstance(spec_raw.get("uncertainty"), Mapping) else {}
    draws = max(1, int(uq.get("draws") or 200))

    cal = spec_raw.get("calibration") if isinstance(spec_raw.get("calibration"), Mapping) else {}
    cal_method = str(cal.get("method") or "none")
    cal_params = cal.get("parameters") if isinstance(cal.get("parameters"), list) else []
    p = len(cal_params)
    t_cfg = cal.get("targets") if isinstance(cal.get("targets"), Mapping) else {}
    n_target_rows = max(n_units, _count_csv_rows(os.path.join(run_dir, str(t_cfg.get("csv") or ""))))

    # Conservative deterministic estimate of calibration + point/UQ/decision-test engine evaluations
    d_cal = p + (n_units if cal.get("attribute") else 0)
    if cal_method == "none":
        est_cal_evals = 0
    elif cal_method == "likelihood":
        est_cal_evals = max(60, 40 * max(1, p + 1)) * max(1, n_target_rows)
    elif cal_method == "posterior":
        if d_cal <= 4:
            # Mode-centered Laplace IS (~900 draws) on slow engines vs 2^14 prior Sobol on fast engines
            est_draws_is = 900 if (t_eval_ms * n_target_rows >= 40.0) else 16384
            est_cal_evals = est_draws_is * n_target_rows
        elif not cal.get("attribute"):
            # Pure global parameters (no per-unit attribute): Laplace IS (~1200 draws) or mode-started Metropolis
            est_draws_g = 1200 if (d_cal <= 10 and t_eval_ms * n_target_rows >= 25.0) else 20000
            est_cal_evals = est_draws_g * n_target_rows
        elif p == 0:
            est_cal_evals = 42 * n_target_rows
        elif p == 1:
            est_cal_evals = 42 * 42 * n_target_rows
        else:
            n_prop = max(128, min(384, 64 * (2 ** min(p, 3))))
            # Scan + optimizer + Hessian + 1.5 adaptive IS stages, each integrating 1D z_u (25 pts) per unit
            est_cal_evals = int((32 + 25 * (2 * p + 1) + 1.5 * n_prop) * 25 * n_target_rows)
    else:
        est_cal_evals = 256 * n_packages

    if eval_kind == "emulator":
        em = an.get("emulator") if isinstance(an.get("emulator"), Mapping) else {}
        est_uq_evals = int(em.get("points") or 256) * n_packages
    else:
        est_uq_evals = (draws + 24) * n_units * n_packages

    total_evals = int(est_cal_evals + est_uq_evals)
    est_local_sec = (total_evals * (t_eval_ms / 1000.0)) / float(eff_local_workers)
    # Both UQ/batch fan-out AND posterior calibration batches (`mode_start._run_many_remote` +
    # `factorized_calibration`) dispatch to `MA_COMPUTE_SCHEDULER` when a Coiled burst is active.
    est_remote_cal_evals = int(est_cal_evals) if cal_method == "posterior" else 0
    est_remote_sec = ((est_remote_cal_evals + est_uq_evals) * (t_eval_ms / 1000.0)) / float(eff_local_workers)
    if proj_psa_s is not None:
        est_remote_sec = max(est_remote_sec, float(proj_psa_s) / float(eff_local_workers))
        est_local_sec = max(est_local_sec, float(proj_psa_s) / float(eff_local_workers))
    is_built = isinstance(spec_raw.get("engine"), Mapping) and isinstance((spec_raw.get("engine") or {}).get("build"), Mapping)
    if not is_built and os.path.isfile(os.path.join(run_dir, "engine_build", "admission.json")):
        is_built = True
    return {
        "t_eval_ms": round(float(t_eval_ms), 3),
        "t_eval_source": t_src,
        "local_cores": cores,
        "effective_local_workers": eff_local_workers,
        "n_units": n_units,
        "n_packages": n_packages,
        "draws": draws,
        "evaluation": eval_kind,
        "calibration_method": cal_method,
        "n_calibration_params": p,
        "n_target_rows": n_target_rows,
        "estimated_cal_evals": int(est_cal_evals),
        "estimated_uq_evals": int(est_uq_evals),
        "estimated_total_evals": total_evals,
        "estimated_local_sec": round(float(est_local_sec), 2),
        "estimated_remote_sec": round(float(est_remote_sec), 2),
        "requires_bwrap": bool(is_built),
    }


def _coiled_is_available() -> bool:
    """True when `coiled` is importable and Coiled credentials/token appear configured (no network call)."""
    try:
        import importlib.util
        if importlib.util.find_spec("coiled") is None:
            return False
    except (ImportError, ValueError):
        return False
    if os.environ.get("DASK_COILED__TOKEN") or os.environ.get("COILED_TOKEN"):
        return True
    for cfg in (
        os.path.expanduser("~/.config/dask/coiled.yaml"),
        os.path.expanduser("~/.coiled/config.yaml"),
    ):
        if os.path.isfile(cfg):
            return True
    return False


def _vm_cores(vm_type: str) -> int:
    import re
    m = re.search(r"_[A-Za-z](\d+)", str(vm_type or ""))
    if m:
        return max(1, int(m.group(1)))
    return 8


def decide_compute_route(
    mode: str,
    estimate: Mapping[str, Any],
    *,
    has_private_data: bool = False,
    scheduler_active: bool = False,
    coiled_available: bool | None = None,
    threshold_s: float = BURST_THRESHOLD_S,
) -> dict[str, Any]:
    """Pure deterministic compute routing decision for `ANALYZE`."""
    norm_mode = normalize_mode(mode)
    est_s = float(estimate.get("estimated_local_sec") or 0.0)
    est_rem_s = float(estimate.get("estimated_remote_sec") if estimate.get("estimated_remote_sec") is not None else est_s)
    avail = _coiled_is_available() if coiled_available is None else bool(coiled_available)

    if norm_mode == "local":
        return {
            "mode": norm_mode,
            "route": "local",
            "reason": "compute mode is local (using multi-slot parallel local workers)",
            "estimated_local_sec": est_s,
            "estimated_remote_sec": est_rem_s,
            "threshold_s": float(threshold_s),
            "target_workers": int(estimate.get("effective_local_workers") or 1),
        }
    # Check private-data locality BEFORE honoring an ambient MA_COMPUTE_SCHEDULER under auto mode.
    if norm_mode == "auto" and has_private_data:
        return {
            "mode": norm_mode,
            "route": "local",
            "reason": "private local data stays local under --compute auto (pass --compute coiled to explicitly opt in)",
            "estimated_local_sec": est_s,
            "estimated_remote_sec": est_rem_s,
            "threshold_s": float(threshold_s),
            "target_workers": int(estimate.get("effective_local_workers") or 1),
        }
    if scheduler_active:
        return {
            "mode": norm_mode,
            "route": "existing_scheduler",
            "reason": "external Dask scheduler (MA_COMPUTE_SCHEDULER) is already active",
            "estimated_local_sec": est_s,
            "estimated_remote_sec": est_rem_s,
            "threshold_s": float(threshold_s),
            "target_workers": 0,
        }
    if norm_mode == "auto" and est_rem_s < float(threshold_s):
        return {
            "mode": norm_mode,
            "route": "local",
            "reason": f"estimated local remote-eligible ANALYZE ({est_rem_s:.1f}s) is below burst threshold ({float(threshold_s):.0f}s)",
            "estimated_local_sec": est_s,
            "estimated_remote_sec": est_rem_s,
            "threshold_s": float(threshold_s),
            "target_workers": int(estimate.get("effective_local_workers") or 1),
        }
    if not avail:
        return {
            "mode": norm_mode,
            "route": "local_fallback",
            "reason": "Coiled is unavailable or unconfigured; falling back to parallel local workers",
            "estimated_local_sec": est_s,
            "estimated_remote_sec": est_rem_s,
            "threshold_s": float(threshold_s),
            "target_workers": int(estimate.get("effective_local_workers") or 1),
        }
    # Size ephemeral cluster proportionally to remote-eligible compute (bounded [MIN_BURST_WORKERS, MAX_BURST_WORKERS])
    want_w = max(MIN_BURST_WORKERS, min(MAX_BURST_WORKERS, int(math.ceil(max(est_rem_s, 1.0) / 180.0))))
    return {
        "mode": norm_mode,
        "route": "coiled_burst",
        "reason": (
            f"explicit --compute coiled requested (estimated remote {est_rem_s:.1f}s)"
            if norm_mode == "coiled"
            else f"estimated local remote-eligible ANALYZE ({est_rem_s:.1f}s) >= burst threshold ({float(threshold_s):.0f}s)"
        ),
        "estimated_local_sec": est_s,
        "estimated_remote_sec": est_rem_s,
        "threshold_s": float(threshold_s),
        "target_workers": want_w,
        "vm_type": DEFAULT_VM_TYPE,
        "idle_timeout": DEFAULT_IDLE_TIMEOUT,
        "requires_bwrap": bool(estimate.get("requires_bwrap")),
    }


def _scheduler_vm_types() -> list[str]:
    """Return priced scheduler VM types from `cloud/budget.py` (falling back to DEFAULT_SCHEDULER_VM_TYPE)."""
    try:
        from cloud import budget as CB
        types = list(CB.scheduler_vm_types())
        if types:
            return types
    except Exception:  # noqa: BLE001 -- optional cloud pricing helper
        pass
    return [DEFAULT_SCHEDULER_VM_TYPE]


def _export_cluster_tls(cluster: Any, addr: str) -> tuple[tempfile.TemporaryDirectory | None, dict[str, str]]:
    """Export cluster TLS credentials (`GatewaySecurity` or `distributed.Security`) via `compute.export_worker_env`.

    `scripts/compute.py:_security()` reads `MA_COMPUTE_TLS_DIR/{ca.pem,cert.pem,key.pem}` to connect to
    TLS-secured Dask schedulers (`tls://...`). Keeping the temp directory outside `run_dir` ensures run
    archives never capture private keys; callers MUST call `tls_tmp.cleanup()` in `finally:`.
    """
    sec = getattr(cluster, "security", None)
    if sec is None:
        if str(addr).startswith("tls://") and getattr(cluster, "require_tls", False):
            raise RuntimeError(f"TLS scheduler {addr} exposed no security object")
        return None, {"MA_COMPUTE_SCHEDULER": str(addr)}
    cert = (
        getattr(sec, "tls_client_cert", None)
        or getattr(sec, "tls_worker_cert", None)
        or getattr(sec, "tls_scheduler_cert", None)
        or getattr(sec, "tls_cert", None)
    )
    key = (
        getattr(sec, "tls_client_key", None)
        or getattr(sec, "tls_worker_key", None)
        or getattr(sec, "tls_scheduler_key", None)
        or getattr(sec, "tls_key", None)
    )
    # Coiled GatewaySecurity uses a self-signed scheduler certificate as both CA and client cert.
    ca = getattr(sec, "tls_ca_file", None) or cert
    if not any((ca, cert, key)):
        if str(addr).startswith("tls://"):
            raise RuntimeError(f"TLS scheduler {addr} security object lacked cert/key attributes")
        return None, {"MA_COMPUTE_SCHEDULER": str(addr)}
    import compute as _compute
    tls_tmp = tempfile.TemporaryDirectory(prefix="ma-burst-tls-")
    try:
        shim = types.SimpleNamespace(
            scheduler=types.SimpleNamespace(address=str(addr)),
            security=types.SimpleNamespace(tls_ca_file=ca, tls_client_cert=cert, tls_client_key=key),
        )
        env = _compute.export_worker_env(tls_tmp.name, worker=shim)
    except Exception:
        tls_tmp.cleanup()
        raise
    return tls_tmp, env


def _default_coiled_factory(name: str, decision: Mapping[str, Any]):
    """Provision a short-lived ephemeral Coiled Dask cluster with auto-shutdown safety guards."""
    import coiled
    import dask
    from cloud import coiled_ops as CO
    from cloud import worker_side as WS

    # Allow standard COILED_TOKEN env var in addition to DASK_COILED__TOKEN / ~/.config/dask/coiled.yaml.
    if not dask.config.get("coiled.token", None):
        tok = os.environ.get("DASK_COILED__TOKEN") or os.environ.get("COILED_TOKEN")
        if tok:
            dask.config.set({"coiled.token": tok})

    n_workers = int(decision.get("target_workers") or MIN_BURST_WORKERS)
    cl = coiled.Cluster(
        name=name,
        workspace=CO.WORKSPACE,
        n_workers=n_workers,
        worker_vm_types=[str(decision.get("vm_type") or DEFAULT_VM_TYPE)],
        scheduler_vm_types=_scheduler_vm_types(),
        worker_options={"nthreads": 1},
        spot_policy="on-demand",
        idle_timeout=str(decision.get("idle_timeout") or DEFAULT_IDLE_TIMEOUT),
        shutdown_on_close=True,
        wait_for_workers=True,
        tags={"ma-ephemeral-burst": "1"},
    )
    try:
        import cloudpickle
        cloudpickle.register_pickle_by_value(WS)
        prep_paths = [os.path.realpath(ROOT)]
        rd = decision.get("run_dir")
        if rd:
            prep_paths.append(os.path.realpath(str(rd)))
        with cl.get_client() as client:
            # Register an idempotent WorkerPlugin BEFORE dispatching work so BOTH current and late-joining
            # workers install bubblewrap and prepare bundle extraction roots prior to running any chunk.
            plugin = WS.make_burst_prep_plugin(prep_paths)
            try:
                client.register_plugin(plugin, name="ma-burst-worker-prep")
            except Exception:  # noqa: BLE001 -- fallback to immediate client.run
                client.wait_for_workers(1, timeout=900)
                client.run(WS.prepare_burst_worker, prep_paths)
            client.wait_for_workers(1, timeout=900)
            # Verify worker readiness explicitly (fail closed into local fallback if bwrap missing for built engines)
            prep_results = client.run(WS.prepare_burst_worker, prep_paths)
            if decision.get("requires_bwrap"):
                no_bwrap = [w for w, r in (prep_results or {}).items() if not (isinstance(r, Mapping) and r.get("bwrap"))]
                if no_bwrap:
                    raise RuntimeError(f"Coiled burst worker(s) lack bubblewrap required for BuiltEngine: {no_bwrap[:3]}")
    except BaseException:
        try:
            cl.close()
        except Exception:  # noqa: BLE001
            pass
        raise
    return cl


def _write_route_record(run_dir: str, payload: Mapping[str, Any]) -> None:
    try:
        from lib import safe_io as SIO
        SIO.write_nofollow(run_dir, ROUTE_REL, json.dumps(payload, indent=2, default=str).encode("utf-8"), atomic=True)
    except Exception:  # noqa: BLE001 -- advisory telemetry never fails analysis
        pass


@contextlib.contextmanager
def analyze_compute_context(
    run_dir: str,
    *,
    mode: str = "local",
    has_private_data: bool = False,
    threshold_s: float = BURST_THRESHOLD_S,
    log: Callable[[str], Any] = print,
    _coiled_factory: Callable[[str, Mapping[str, Any]], Any] | None = None,
    _coiled_available: bool | None = None,
):
    """Context manager wrapping `h_ANALYZE` execution: keeps fast/private runs local, or bursts heavy
    workloads to an ephemeral Coiled Dask cluster with guaranteed teardown before `CRITIQUE`/`WRITE`."""
    import yaml

    spec_raw: dict[str, Any] = {}
    spec_p = os.path.join(run_dir, "decision_spec.yaml")
    if os.path.isfile(spec_p):
        try:
            loaded = yaml.safe_load(open(spec_p, encoding="utf-8"))
            if isinstance(loaded, dict):
                spec_raw = loaded
        except Exception:  # noqa: BLE001
            spec_raw = {}

    estimate = estimate_analyze_workload(run_dir, spec_raw)
    sched_active = bool(os.environ.get("MA_COMPUTE_SCHEDULER"))
    decision = decide_compute_route(
        mode,
        estimate,
        has_private_data=has_private_data,
        scheduler_active=sched_active,
        coiled_available=_coiled_available,
        threshold_s=threshold_s,
    )
    record: dict[str, Any] = {
        "schema": "compute_route/1",
        "producer": PRODUCER,
        "estimate": estimate,
        "decision": decision,
        "burst_started": False,
        "burst_torn_down": False,
        "fallback": False,
    }
    _write_route_record(run_dir, record)

    if decision["route"] != "coiled_burst":
        log(f"[compute] route={decision['route']} ({decision['reason']})")
        # When routing locally (e.g. private data under --compute auto, or --compute local), clear any
        # ambient scheduler env so downstream calibration/fan-out cannot leak work to a remote cluster.
        if decision["route"] in ("local", "local_fallback") and (
            os.environ.get("MA_COMPUTE_SCHEDULER") or os.environ.get("MA_COMPUTE_TLS_DIR")
        ):
            prev_local = {k: os.environ.pop(k, None) for k in ("MA_COMPUTE_SCHEDULER", "MA_COMPUTE_TLS_DIR")}
            try:
                yield record
            finally:
                for k, v in prev_local.items():
                    if v is not None:
                        os.environ[k] = v
            return
        yield record
        return

    factory = _coiled_factory or _default_coiled_factory
    decision["run_dir"] = os.path.realpath(run_dir)
    tok = secrets.token_hex(4)
    cname = f"ma-burst-{tok}"
    cluster = None
    tls_tmp: tempfile.TemporaryDirectory | None = None
    env_keys = (
        "MA_COMPUTE_SCHEDULER",
        "MA_COMPUTE_TLS_DIR",
        "MA_COMPUTE_TARGET_WORKERS",
        "MA_COMPUTE_CORES_PER_WORKER",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    def _cleanup_cluster(cl_obj: Any, rec: dict[str, Any]) -> None:
        if cl_obj is None:
            return
        try:
            cl_obj.close()
            rec["burst_torn_down"] = True
            rec["teardown_status"] = "stopped"
        except Exception as e:  # noqa: BLE001
            rec["teardown_error"] = f"{type(e).__name__}: {e}"[:300]
            rec["teardown_status"] = "failed"
            cid = getattr(cl_obj, "cluster_id", None)
            if cid is not None:
                try:
                    import coiled
                    from cloud import coiled_ops as CO
                    coiled.delete_cluster(cluster_id=cid, workspace=CO.WORKSPACE)
                    rec["burst_torn_down"] = True
                    rec["teardown_status"] = "stop_requested"
                except Exception as e2:  # noqa: BLE001
                    rec["teardown_fallback_error"] = f"{type(e2).__name__}: {e2}"[:300]
                    rec["burst_torn_down"] = False

    t0 = time.monotonic()
    # Single unified try/finally covering BaseException (including KeyboardInterrupt) so startup
    # interruptions never leak live Coiled VMs, TLS private keys, or mutated process environment.
    try:
        try:
            log(f"[compute] starting ephemeral Coiled burst cluster {cname} "
                f"(workers={decision['target_workers']}, est_remote={decision.get('estimated_remote_sec', decision['estimated_local_sec']):.0f}s)")
            cluster = factory(cname, decision)
            record["cluster_name"] = cname
            record["cluster_id"] = getattr(cluster, "cluster_id", None)
            addr = getattr(cluster, "scheduler_address", None)
            if not addr:
                raise RuntimeError("ephemeral Coiled cluster returned empty scheduler_address")
            tls_tmp, cluster_env = _export_cluster_tls(cluster, str(addr))
            os.environ["MA_COMPUTE_SCHEDULER"] = str(addr)
            if cluster_env.get("MA_COMPUTE_TLS_DIR"):
                os.environ["MA_COMPUTE_TLS_DIR"] = cluster_env["MA_COMPUTE_TLS_DIR"]
            os.environ["MA_COMPUTE_TARGET_WORKERS"] = str(int(decision.get("target_workers") or MIN_BURST_WORKERS))
            os.environ["MA_COMPUTE_CORES_PER_WORKER"] = str(_vm_cores(str(decision.get("vm_type") or DEFAULT_VM_TYPE)))
            record["burst_started"] = True
            record["tls_configured"] = bool(cluster_env.get("MA_COMPUTE_TLS_DIR"))
            _write_route_record(run_dir, record)
        except Exception as e:  # noqa: BLE001 -- never crash ANALYZE on cloud startup failure
            record["fallback"] = True
            record["fallback_error"] = f"{type(e).__name__}: {e}"[:300]
            decision["route"] = "local_fallback"
            log(f"[compute] Coiled burst unavailable ({type(e).__name__}: {e}); falling back to parallel local workers")
            for k, prev in prev_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
            if tls_tmp is not None:
                try:
                    tls_tmp.cleanup()
                finally:
                    tls_tmp = None
            if cluster is not None:
                _cleanup_cluster(cluster, record)
                cluster = None
            _write_route_record(run_dir, record)

        yield record
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        if tls_tmp is not None:
            try:
                tls_tmp.cleanup()
            except Exception:  # noqa: BLE001 -- never let TLS tempdir error skip cluster teardown
                pass
        if cluster is not None:
            _cleanup_cluster(cluster, record)
            record["burst_wall_s"] = round(time.monotonic() - t0, 2)
            _write_route_record(run_dir, record)
            log(f"[compute] ephemeral Coiled cluster {cname} teardown={record.get('teardown_status')} ({record['burst_wall_s']}s)")


# --------------------------------------------------------------------------- self-test
def _self_test() -> int:
    import tempfile

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # CR1: local mode always stays local regardless of workload size
    heavy_est = {"estimated_local_sec": 2400.0, "effective_local_workers": 4}
    r1 = decide_compute_route("local", heavy_est, coiled_available=True)
    ok(r1["route"] == "local", f"CR1 local mode stays local even for heavy workloads ({r1})")

    # CR2: auto mode stays local for fast workloads (<180s) and for private data
    fast_est = {"estimated_local_sec": 45.0, "effective_local_workers": 4}
    r2a = decide_compute_route("auto", fast_est, coiled_available=True)
    r2b = decide_compute_route("auto", heavy_est, has_private_data=True, coiled_available=True)
    ok(r2a["route"] == "local" and r2b["route"] == "local",
       f"CR2 auto stays local for fast models ({r2a['route']}) and private data ({r2b['route']})")

    # CR3: auto mode bursts heavy public workloads when Coiled is available, falls back when unavailable
    r3a = decide_compute_route("auto", heavy_est, coiled_available=True)
    r3b = decide_compute_route("auto", heavy_est, coiled_available=False)
    ok(r3a["route"] == "coiled_burst" and MIN_BURST_WORKERS <= r3a["target_workers"] <= MAX_BURST_WORKERS
       and r3b["route"] == "local_fallback",
       f"CR3 auto bursts when heavy+available ({r3a['route']}, w={r3a['target_workers']}) and falls back otherwise ({r3b['route']})")

    # CR4: existing external MA_COMPUTE_SCHEDULER is respected without spawning a second cluster
    r4 = decide_compute_route("coiled", heavy_est, scheduler_active=True, coiled_available=True)
    ok(r4["route"] == "existing_scheduler", f"CR4 existing external scheduler respected ({r4})")

    # CR5: ephemeral burst context injects MA_COMPUTE_SCHEDULER during body and tears down cleanly even on exception
    events: list[str] = []

    class _FakeCluster:
        cluster_id = 999
        scheduler_address = "tls://fake-scheduler:8786"

        def close(self):
            events.append("closed")

    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "engine_build"), exist_ok=True)
        open(os.path.join(td, "engine_build", "admission.json"), "w", encoding="utf-8").write(
            json.dumps({"checks": {"A1": {"perf": {"median_ms": 496.5, "projected_psa_s": 1986.0}}}})
        )
        open(os.path.join(td, "units.csv"), "w", encoding="utf-8").write("id,pop\n" + "".join(f"u{i},1000\n" for i in range(20)))
        open(os.path.join(td, "decision_spec.yaml"), "w", encoding="utf-8").write(
            "decision_units: {csv: units.csv}\n"
            "options: {packages: {a: [], b: [x], c: [y], d: [z]}}\n"
            "uncertainty: {draws: 200}\n"
            "calibration: {method: posterior, parameters: [p1, p2], targets: {csv: units.csv}}\n"
        )
        prev = os.environ.pop("MA_COMPUTE_SCHEDULER", None)
        seen_sched = None
        caught = False
        try:
            try:
                with analyze_compute_context(
                    td, mode="auto", log=lambda *_: None,
                    _coiled_factory=lambda _n, _d: (events.append("created") or _FakeCluster()),
                    _coiled_available=True,
                ) as rec:
                    seen_sched = os.environ.get("MA_COMPUTE_SCHEDULER")
                    raise RuntimeError("simulated analyze failure")
            except RuntimeError:
                caught = True
        finally:
            if prev is not None:
                os.environ["MA_COMPUTE_SCHEDULER"] = prev
        ok(caught and seen_sched == "tls://fake-scheduler:8786" and "MA_COMPUTE_SCHEDULER" not in os.environ
           and events == ["created", "closed"] and rec["burst_torn_down"]
           and rec["estimate"]["t_eval_ms"] == 496.5
           and rec["estimate"]["t_eval_source"] == "admission.checks.A1.perf.median_ms",
           f"CR5 ephemeral burst reads A1.perf.median_ms, sets scheduler, and guarantees teardown on error ({events}, {rec['estimate']['t_eval_source']})")

        # CR6: cluster startup error falls back cleanly to parallel local workers without aborting ANALYZE
        def _boom(_n, _d):
            raise ConnectionError("no cloud quota")

        ran_body = False
        with analyze_compute_context(
            td, mode="coiled", log=lambda *_: None, _coiled_factory=_boom, _coiled_available=True,
        ) as rec6:
            ran_body = True
            sched6 = os.environ.get("MA_COMPUTE_SCHEDULER")
        ok(ran_body and rec6["fallback"] and sched6 is None and rec6["decision"]["route"] == "local_fallback",
           f"CR6 Coiled startup failure falls back gracefully to local ({rec6.get('fallback_error')})")

        # CR7: GatewaySecurity-style TLS credentials exported to 0o700 dir (0o600 PEMs) and removed on exit
        class _FakeGatewaySec:
            tls_scheduler_cert = "-----BEGIN CERTIFICATE-----\nFAKECERT\n-----END CERTIFICATE-----\n"
            tls_scheduler_key = "-----BEGIN PRIVATE KEY-----\nFAKEKEY\n-----END PRIVATE KEY-----\n"

        class _FakeTlsCluster(_FakeCluster):
            security = _FakeGatewaySec()

        seen_tls_dir = None
        tls_modes_ok = False
        tls_target_w = None
        with analyze_compute_context(
            td, mode="coiled", log=lambda *_: None,
            _coiled_factory=lambda _n, _d: _FakeTlsCluster(), _coiled_available=True,
        ) as rec7:
            seen_tls_dir = os.environ.get("MA_COMPUTE_TLS_DIR")
            tls_target_w = os.environ.get("MA_COMPUTE_TARGET_WORKERS")
            if seen_tls_dir and os.path.isdir(seen_tls_dir):
                dmode = os.stat(seen_tls_dir).st_mode & 0o777
                fmodes = [os.stat(os.path.join(seen_tls_dir, fn)).st_mode & 0o777
                          for fn in ("ca.pem", "cert.pem", "key.pem")]
                ca_txt = open(os.path.join(seen_tls_dir, "ca.pem"), encoding="utf-8").read()
                key_txt = open(os.path.join(seen_tls_dir, "key.pem"), encoding="utf-8").read()
                tls_modes_ok = (dmode == 0o700 and fmodes == [0o600, 0o600, 0o600]
                                and "FAKECERT" in ca_txt and "FAKEKEY" in key_txt)
        ok(bool(seen_tls_dir) and tls_modes_ok and bool(tls_target_w)
           and not os.path.exists(seen_tls_dir or "")
           and "MA_COMPUTE_TLS_DIR" not in os.environ
           and "MA_COMPUTE_TARGET_WORKERS" not in os.environ
           and rec7.get("tls_configured") is True,
           f"CR7 GatewaySecurity TLS exported (0700/0600) and cleaned up on exit (dir={seen_tls_dir})")

        # CR8: private data under --compute auto overrides ambient MA_COMPUTE_SCHEDULER AND clears it inside context
        r8 = decide_compute_route("auto", heavy_est, has_private_data=True, scheduler_active=True, coiled_available=True)
        prev8 = os.environ.get("MA_COMPUTE_SCHEDULER")
        os.environ["MA_COMPUTE_SCHEDULER"] = "tcp://ambient-sched:8786"
        try:
            with analyze_compute_context(td, mode="auto", has_private_data=True, log=lambda *_: None,
                                         _coiled_available=True) as _rec8:
                sched_inside8 = os.environ.get("MA_COMPUTE_SCHEDULER")
            sched_after8 = os.environ.get("MA_COMPUTE_SCHEDULER")
        finally:
            if prev8 is None:
                os.environ.pop("MA_COMPUTE_SCHEDULER", None)
            else:
                os.environ["MA_COMPUTE_SCHEDULER"] = prev8
        ok(r8["route"] == "local" and sched_inside8 is None and sched_after8 == "tcp://ambient-sched:8786",
           f"CR8 private data beats ambient scheduler under auto and clears env inside context "
           f"(route={r8['route']}, inside={sched_inside8}, after={sched_after8})")

        # CR9: local-only work (when estimated_remote_sec is below threshold) stays local
        cal_heavy_uq_fast = {"estimated_local_sec": 900.0, "estimated_remote_sec": 30.0, "effective_local_workers": 4}
        r9 = decide_compute_route("auto", cal_heavy_uq_fast, coiled_available=True)
        ok(r9["route"] == "local", f"CR9 below-threshold remote work does not spin up Coiled cluster ({r9})")

        # CR11: heavy posterior calibration counts toward estimated_remote_sec and triggers Coiled burst under auto
        import tempfile as _tf
        with _tf.TemporaryDirectory() as td11:
            os.makedirs(os.path.join(td11, "engine_build"), exist_ok=True)
            open(os.path.join(td11, "u.csv"), "w").write("id\n" + "\n".join(f"u{i}" for i in range(20)) + "\n")
            open(os.path.join(td11, "t.csv"), "w").write("unit,obs\n" + "\n".join(f"u{i},10" for i in range(20)) + "\n")
            open(os.path.join(td11, "engine_build", "admission.json"), "w").write(json.dumps({
                "checks": {"A1": {"perf": {"median_ms": 40.0}}}
            }))
            est11 = estimate_analyze_workload(
                td11,
                {
                    "decision_units": {"csv": "u.csv"},
                    "options": {"packages": {"none": [], "a": ["x"]}},
                    "uncertainty": {"draws": 50},
                    "calibration": {"method": "posterior", "parameters": ["p1", "p2"], "targets": {"csv": "t.csv"}},
                    "engine": {"build": {"id": "e1", "kind": "closed_form"}},
                },
                local_cores=2,
            )
            r11 = decide_compute_route("auto", est11, coiled_available=True)
            ok(est11["estimated_remote_sec"] >= 180.0 and r11["route"] == "coiled_burst",
               f"CR11 heavy posterior calibration is remote-eligible and triggers coiled_burst under auto "
               f"(rem_s={est11['estimated_remote_sec']}, route={r11['route']})")

        # CR10: BaseException (KeyboardInterrupt) inside body still cleans up TLS dir, env, and closes cluster
        ev10: list[str] = []

        class _FakeInterruptCluster(_FakeTlsCluster):
            def close(self):
                ev10.append("closed")

        tls10 = None
        caught_ki = False
        try:
            with analyze_compute_context(
                td, mode="coiled", log=lambda *_: None,
                _coiled_factory=lambda _n, _d: (ev10.append("created") or _FakeInterruptCluster()),
                _coiled_available=True,
            ) as rec10:
                tls10 = os.environ.get("MA_COMPUTE_TLS_DIR")
                raise KeyboardInterrupt("simulated ctrl-c")
        except KeyboardInterrupt:
            caught_ki = True
        ok(caught_ki and ev10 == ["created", "closed"] and bool(tls10) and not os.path.exists(tls10 or "")
           and "MA_COMPUTE_SCHEDULER" not in os.environ and rec10.get("teardown_status") == "stopped",
           f"CR10 KeyboardInterrupt triggers guaranteed cluster + TLS + env teardown ({ev10}, {rec10.get('teardown_status')})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    print(__doc__)
