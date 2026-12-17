"""Dashboard payload assembly, offline/live HTML rendering, sweep discovery, and critic digest."""
from __future__ import annotations

import functools
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from v3._dashboard.assets import DASHBOARD_CSS, DASHBOARD_HTML, DASHBOARD_JS

from v3._dashboard.common import (
    _as_list,
    _first_not_none,
    _is_confined_dir,
    _is_post_unlock_stage_name,
    _iter_stage_logs,
    _mask_secrets,
    _safe_json,
    _sanitize_json,
    _stage_name_from_log,
    _to_float,
)
from v3._dashboard.data_extract import (
    _build_generic_data_audit,
    _extract_benchmarks,
    _extract_data_inventory,
)
from v3._dashboard.fit_extract import (
    _extract_likelihood_weights,
    _extract_models_evolution,
    _load_fit_series,
    _parse_calib_traces,
    _pooled_split_wape_info,
)
from v3._dashboard.posterior_extract import (
    _extract_model_sources,
    _extract_policy_quantities,
    _extract_posterior_diagnostics,
)
from v3._dashboard.debug_extract import (
    _extract_live_debug,
    _resolve_holdout_seal,
)
from v3._dashboard.rigor_extract import _extract_scientific_rigor
from v3.lib.fit_contract import (
    load_diagnostic_timeseries,
    load_observation_provenance,
    redact_stream_metadata_for_sealed,
)

@functools.lru_cache(maxsize=1)
def _load_html_template() -> str:
    """Assemble the single-file offline HTML template from standalone pure-Python asset modules."""
    return (
        DASHBOARD_HTML
        .replace("/*__DASHBOARD_CSS__*/", DASHBOARD_CSS, 1)
        .replace("/*__DASHBOARD_JS__*/", DASHBOARD_JS, 1)
    )


def extract_workspace_payload(
    app_dir: Path,
    *,
    log_dir: Path | None = None,
    job_dir: Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract all calibration, weighting, model evolution, tension, debug, and time-series data for one workspace."""
    safe_log_dir = log_dir if (log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink()) else None
    safe_job_dir = job_dir if (job_dir is not None and job_dir.is_dir() and not job_dir.is_symlink()) else None

    seal_status, currently_sealed, holdout_looks, allow_holdout = _resolve_holdout_seal(app_dir, log_dir, seal_ledger)

    cal = _safe_json(app_dir / "output" / "calibration.json")
    meta = _safe_json(safe_log_dir / "v3_run_meta.json") if safe_log_dir is not None else {}
    state = _safe_json(safe_job_dir / "state.json") if safe_job_dir is not None else {}
    cap = _safe_json(safe_job_dir / "cap_projection.json") if safe_job_dir is not None else {}

    ens = cal.get("ensemble_stacking") if isinstance(cal.get("ensemble_stacking"), dict) else {}
    conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else (cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {})
    raw_sc = (cal.get("sampler") or {}).get("convergence") if isinstance(cal.get("sampler"), dict) else None
    samp_conv = raw_sc if isinstance(raw_sc, dict) else {}
    cal_m = cal.get("calibration_method") if isinstance(cal.get("calibration_method"), dict) else {}

    active_stage = str(meta.get("last_checkpoint") or cal.get("stage") or "stage2a")
    if not allow_holdout and _is_post_unlock_stage_name(active_stage):
        active_stage = "stage2a"
    newest_mt = 0.0
    if safe_log_dir is not None:
        logs = _iter_stage_logs(safe_log_dir)
        if not allow_holdout:
            logs = [(mt, p) for mt, p in logs if not _is_post_unlock_stage_name(_stage_name_from_log(p))]
        if logs:
            newest_mt, newest_p = logs[-1]
            active_stage = _stage_name_from_log(newest_p)

    stages = [
        {
            "stage": str(s.get("stage") or ""),
            "seconds": round(float(_to_float(s.get("seconds")) or 0.0), 1),
            "cost_usd": round(float(_to_float(s.get("cost_usd")) or 0.0), 2),
            "rc": s.get("rc"),
            "timed_out": bool(s.get("timed_out")),
        }
        for s in _as_list(meta.get("stages"))
        if isinstance(s, dict) and (allow_holdout or not _is_post_unlock_stage_name(str(s.get("stage") or "")))
    ]
    if active_stage and (not stages or stages[-1]["stage"] != active_stage) and active_stage.startswith("stage") and state.get("state") == "running":
        started_ts = _to_float(state.get("started")) or time.time()
        stages.append({
            "stage": active_stage + " (LIVE)",
            "seconds": round(max(0.0, time.time() - started_ts - sum(x["seconds"] for x in stages)), 0),
            "cost_usd": None, "rc": None, "timed_out": False, "active": True,
        })

    traces = _parse_calib_traces(safe_log_dir)
    for hk in ("H1", "H2", "H3"):
        eh_raw = (conv.get(hk) or {}).get("ess_history") if isinstance(conv.get(hk), dict) else None
        eh = [v for x in eh_raw if (v := _to_float(x)) is not None] if isinstance(eh_raw, list) else []
        if len(eh) >= 2:
            traces.insert(0, {
                "kind": "amis", "stage": "calibration.json", "label": f"Final {hk} AMIS (ESS={eh[-1]:.1f})",
                "points": [{"step": i + 1, "n_steps": len(eh), "ess": v, "evals": (i + 1) * 1500, "sec_per_1k": 0.0, "elapsed_s": 0.0} for i, v in enumerate(eh)],
            })

    series_map, fit_summary = _load_fit_series(app_dir, allow_holdout=allow_holdout, cal_doc=cal)
    diag_series, diag_summary, stream_meta_map = load_diagnostic_timeseries(app_dir, allow_holdout=allow_holdout, cal_doc=cal)
    obs_provenance = load_observation_provenance(
        app_dir,
        allow_holdout=allow_holdout,
        fit_series=series_map,
        diag_series=diag_series,
    )
    models = _extract_models_evolution(safe_log_dir, cal, fit_summary)
    lik_weights = _extract_likelihood_weights(cal, fit_summary)
    benchmarks = _extract_benchmarks(cal, series_map=series_map, allow_holdout=allow_holdout)
    data_audit, n_manifest = _build_generic_data_audit(app_dir, cal, fit_summary, benchmarks)
    data_inventory = _extract_data_inventory(app_dir, allow_holdout=allow_holdout, cal=cal)
    try:
        posterior_diag = _extract_posterior_diagnostics(app_dir, cal, allow_holdout=allow_holdout)
    except Exception:
        posterior_diag = {"present": False, "hypothesis_order": [], "hypotheses": {}, "total_flags": 0}
    try:
        model_sources = _extract_model_sources(app_dir, allow_holdout=allow_holdout)
    except Exception:
        model_sources = {"present": False, "files": [], "excluded_while_sealed": 0}
    try:
        policy_quantities = _extract_policy_quantities(app_dir, allow_holdout=allow_holdout)
    except Exception:
        policy_quantities = {"present": False, "redacted_while_sealed": not allow_holdout}
    debug_info = _extract_live_debug(app_dir, safe_log_dir, allow_holdout=allow_holdout)
    try:
        scientific_rigor = _extract_scientific_rigor(
            app_dir,
            cal,
            allow_holdout=allow_holdout,
            log_dir=safe_log_dir,
            verify_cal=debug_info.get("verify_cal"),
            verify_full=debug_info.get("verify_full"),
        )
    except Exception:
        scientific_rigor = {
            "present": False,
            "allow_holdout": bool(allow_holdout),
            "unlocked_sections_redacted": not allow_holdout,
            "summary": {
                "n_issues": 0,
                "burnin_status": "missing",
                "dt_halving_status": "missing",
                "n_tension_high": 0,
                "n_tension_moderate": 0,
                "n_mislabeled_pd": 0,
                "ordering_status": "missing",
                "sweeps_status": "missing",
                "holdout_decomp_status": "sealed" if not allow_holdout else "missing",
                "validation_guard_status": "sealed" if not allow_holdout else "missing",
            },
            "burnin": {"present": False, "per_metric": []},
            "dt_halving": {"present": False, "per_metric": []},
            "prior_tension": {"present": False, "n_total": 0, "n_tension": 0, "n_moderate": 0, "n_mislabeled_pd": 0, "parameters": []},
            "parameter_ordering": {"present": False, "declared_constraints": [], "missing_parameters": [], "verifier_violations": [], "constraints": []},
            "contracted_sweeps": {"present": False, "declared": [], "zero_variance_hits": [], "stage1_contracted": [], "stage1_uncontracted": []},
            "provenance": None,
            "holdout_decomposition": None,
            "validation_guard": None,
        }

    # Post-fitting Cross-Stream Tension Ranking (provenance reported only when explicitly tagged)
    tensions: list[dict[str, Any]] = []
    for r in fit_summary:
        if r["split"].startswith("rolling"):
            continue
        w_val, cov_val = r.get("wape_stacked"), r.get("ci_cov")
        if w_val is None:
            continue
        cov_miss = max(0.0, 0.80 - cov_val) if cov_val is not None else 0.0
        tensions.append({
            "kind": f"Fitted Stream ({r['split']})",
            "item": f"{r['metric']} [{r['stratum']}]",
            "provenance": "Unspecified (verify manifest)",
            "metric_str": f"WAPE={w_val:.2f}" + (f" · 95%CI={100*cov_val:.0f}%" if cov_val is not None else ""),
            "severity": "HIGH" if (w_val >= 0.70 or (cov_val is not None and cov_val < 0.60)) else ("MED" if w_val >= 0.45 else "LOW"),
            "score": round(w_val + 1.5 * cov_miss, 3),
            "note": f"n={r['n_obs']} · bias={r.get('bias')}",
        })
    for b in benchmarks:
        if b.get("role") in ("pivotal_target", "stage1_anchor"):
            continue
        obs, mod = b.get("observed"), _first_not_none(b.get("h1_modeled"), b.get("stacked_modeled"))
        if obs is None or mod is None:
            continue
        rel_err = abs(mod - obs) / max(abs(obs), 1e-6)
        h1_p, h2_p = b.get("h1_pass"), b.get("h2_pass")
        lo_b, hi_b = b.get("obs_low"), b.get("obs_high")
        out_of_obs_ci = (lo_b is not None and hi_b is not None and (mod < min(lo_b, hi_b) or mod > max(lo_b, hi_b)))
        failed = (h1_p is False) or (h2_p is False) or out_of_obs_ci
        explicit_pass = (not failed) and (
            (h1_p is True and h2_p is not False)
            or (h2_p is True and h1_p is not False)
            or (lo_b is not None and hi_b is not None and not out_of_obs_ci)
        )
        if failed:
            note_txt = "FAILED benchmark replay — examine model structure, data regularity, or geographic transferability."
        elif explicit_pass:
            note_txt = "Within reported benchmark interval."
        else:
            note_txt = "Pass/tolerance threshold not recorded — inspect observed vs modeled gap directly."
        sev = "HIGH" if (failed or (not explicit_pass and rel_err >= 0.70)) else ("MED" if rel_err > 0.25 else "LOW")
        mod_lbl = "H1" if b.get("h1_modeled") is not None else "Stacked"
        tensions.append({
            "kind": f"Benchmark ({b['role'] or 'external'})",
            "item": b["label"],
            "provenance": b["provenance"],
            "metric_str": f"obs={obs:.3g} vs {mod_lbl}={mod:.3g}" + (f" (H2={b['h2_modeled']:.3g})" if b.get("h2_modeled") is not None else ""),
            "severity": sev,
            "score": round((1.5 if failed else 0.0) + min(rel_err, 3.0), 3),
            "note": note_txt,
        })
    tensions.sort(key=lambda x: (-x["score"], x["item"]))

    fp = cal.get("fitted_parameters") if isinstance(cal.get("fitted_parameters"), dict) else {}
    param_counts = {str(k): len(v) for k, v in fp.items() if isinstance(v, dict)}
    c_h1 = conv.get("H1") if isinstance(conv.get("H1"), dict) else {}
    c_h2 = conv.get("H2") if isinstance(conv.get("H2"), dict) else {}
    ess_h1, ess_h2 = _to_float(c_h1.get("ess")), _to_float(c_h2.get("ess"))
    rhat_h1, rhat_h2 = _to_float(c_h1.get("rhat_max")), _to_float(c_h2.get("rhat_max"))
    ess_ov = _to_float(cal.get("ess")) or _to_float(samp_conv.get("ess_min")) or (min(v for v in (ess_h1, ess_h2) if v is not None) if any(v is not None for v in (ess_h1, ess_h2)) else None)
    rhat_ov = _to_float(cal.get("rhat_max")) or _to_float(samp_conv.get("rhat_max")) or (max(v for v in (rhat_h1, rhat_h2) if v is not None) if any(v is not None for v in (rhat_h1, rhat_h2)) else None)
    started, hb = _to_float(state.get("started")), _to_float(state.get("heartbeat"))
    tot_sec = _to_float(meta.get("total_seconds"))
    elapsed_h = round(((hb or time.time()) - started) / 3600.0, 2) if started else (round(tot_sec / 3600.0, 2) if tot_sec else None)

    vcal_km = (debug_info.get("verify_cal") or {}).get("key_metrics") or {}
    train_wape_info = _pooled_split_wape_info(
        series_map, fit_summary, lambda sp: sp.lower() in ("train", "fit", "calibration", "in_sample"),
        cal_doc=cal, app_dir=app_dir, allow_holdout=allow_holdout,
    )
    roll_wape_info = _pooled_split_wape_info(
        series_map, fit_summary, lambda sp: sp.lower().startswith(("rolling", "ro_", "cv", "backtest")),
        cal_doc=cal, app_dir=app_dir, allow_holdout=allow_holdout,
    )
    train_wape_ov = _to_float(vcal_km.get("train_wape"))
    roll_wape_ov = _to_float(vcal_km.get("rolling_origin_wape"))
    if train_wape_ov is None:
        train_wape_ov = train_wape_info["overall_wape"]
    if roll_wape_ov is None:
        roll_wape_ov = roll_wape_info["overall_wape"]

    run_id = safe_job_dir.name if safe_job_dir is not None else app_dir.parent.name
    return {
        "job_id": run_id,
        "title": title or run_id,
        "vm_state": state.get("state") or meta.get("status") or ("sealed" if currently_sealed else "completed"),
        "elapsed_hours": elapsed_h,
        "vm_cost_usd": _to_float(cap.get("usd")),
        "vm_cap_usd": _to_float(cap.get("cap_usd")),
        "llm_cost_usd": _to_float(meta.get("total_cost_usd")),
        "active_stage": active_stage,
        "last_sync_epoch": round(newest_mt, 1) if newest_mt else None,
        "last_sync_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(newest_mt)) if newest_mt else time.strftime("%Y-%m-%d %H:%M:%S"),
        "seal_status": seal_status,
        "holdout_looks": holdout_looks,
        "param_counts": param_counts,
        "ess_summary": {"H1": ess_h1, "H2": ess_h2, "overall": ess_ov},
        "rhat_summary": {"H1": rhat_h1, "H2": rhat_h2, "overall": rhat_ov},
        "wape_summary": {"train": train_wape_ov, "rolling": roll_wape_ov},
        "wape_scoring_audit": {
            "train": train_wape_info,
            "rolling": roll_wape_info,
        },
        "calibration_method": {
            "sampler": cal_m.get("sampler") or ((cal.get("sampler") or {}).get("method") if isinstance(cal.get("sampler"), dict) else None) or "Bayesian calibration",
            "likelihood": cal_m.get("likelihood") or "",
            "n_train_obs": cal_m.get("n_train_obs") or cal.get("n_train_obs"),
        },
        "ensemble_stacking": {
            "weights": ens.get("weights") if isinstance(ens.get("weights"), dict) else {},
            "regularized_weights": ens.get("regularized_weights") if isinstance(ens.get("regularized_weights"), dict) else {},
            "pseudo_bma_weights": ens.get("pseudo_bma_weights") if isinstance(ens.get("pseudo_bma_weights"), dict) else {},
            "member_lpd": ens.get("member_lpd") if isinstance(ens.get("member_lpd"), dict) else {},
            "stacked_lpd": _to_float(ens.get("stacked_lpd")),
            "effective_n_models": _to_float(ens.get("effective_n_models")),
            "ensemble_mode": ens.get("ensemble_mode") or "unknown",
            "stacking_reliability": ens.get("stacking_reliability") or "unknown",
            "method": ens.get("method") or "",
            "benchmark_pass_rates": ens.get("benchmark_pass_rates") if isinstance(ens.get("benchmark_pass_rates"), dict) else {},
        },
        "stages": stages,
        "traces": traces,
        "models": models,
        "likelihood_weights": lik_weights,
        "data_audit": data_audit,
        "data_inventory": data_inventory,
        "benchmarks": benchmarks,
        "tensions": tensions[:25],
        "tensions_total": len(tensions),
        "manifest_file_count": n_manifest,
        "fit_summary": fit_summary,
        "fit_series": series_map,
        "diagnostic_timeseries": {
            "present": bool(diag_series),
            "series": diag_series,
            "summary": diag_summary,
            "stream_metadata": redact_stream_metadata_for_sealed(stream_meta_map, allow_holdout=allow_holdout),
            "legacy_recorded_resolution_only": (not bool(diag_series)) and (not bool(stream_meta_map)),
        },
        "observation_provenance": obs_provenance,
        "posterior": posterior_diag,
        "scientific_rigor": scientific_rigor,
        "model_sources": model_sources,
        "policy": policy_quantities,
        "debug": debug_info,
    }



def render_html_string(
    payload: dict[str, Any],
    *,
    live_mode: bool = False,
    poll_interval_s: int = 15,
) -> str:
    """Render the complete dashboard HTML string from a payload dict (offline static or live-polling)."""
    clean_json = (
        json.dumps(_sanitize_json(payload), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    poll_ms = max(2, int(poll_interval_s)) * 1000
    # Substitute scalar config tokens BEFORE inserting payload JSON so payload text is never rewritten
    return (
        _load_html_template()
        .replace("__LIVE_MODE__", "true" if live_mode else "false")
        .replace("__POLL_MS__", str(poll_ms))
        .replace("__PAYLOAD_JSON__", clean_json)
    )


def _write_html(payload: dict[str, Any], out_path: Path) -> Path:
    parent = out_path.parent
    if parent.is_symlink():
        raise ValueError(f"Refusing to write calibration dashboard through symlinked directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise ValueError(f"Refusing to write calibration dashboard through symlinked directory: {parent}")
    if out_path.is_symlink():
        out_path.unlink()
    html = render_html_string(payload, live_mode=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".calib_dash_", suffix=".tmp", dir=str(parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(html)
        os.replace(str(tmp_p), str(out_path))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return out_path


def build_critic_diagnostic_digest(
    app_dir: str | Path,
    *,
    log_dir: str | Path | None = None,
    seal_ledger: dict[str, Any] | None = None,
    max_chars: int = 3800,
) -> str:
    """Build a compact (~2-3 KB), holdout-seal-safe orientation index for Stage-2a critics & G1 autopsy.

    Intentionally framed as a lightweight starting pointer — never a closed checklist — reporting total counts
    and explicit raw-file paths so the critic inspects workspace files directly for unexpected signals.
    """
    payload = extract_workspace_payload(
        Path(app_dir),
        log_dir=(Path(log_dir) if log_dir is not None else None),
        seal_ledger=seal_ledger,
    )
    all_traces = payload.get("traces") or []
    all_smc = [
        {
            "label": t["label"],
            "n_temps": len(t["points"]),
            "beta_end": round(float(t["points"][-1]["beta"]), 4),
            "acc_end": round(float(t["points"][-1]["acc"]), 3),
            "evals": int(t["points"][-1]["evals"]),
        }
        for t in all_traces
        if t.get("kind") == "smc" and t.get("points")
    ]
    all_amis = [
        {
            "label": t["label"],
            "ess_path": [round(float(p["ess"]), 1) for p in t["points"][-10:]],
        }
        for t in all_traces
        if t.get("kind") == "amis" and t.get("points")
    ]
    all_lik = payload.get("likelihood_weights") or []
    all_tens = payload.get("tensions") or []
    post_block = payload.get("posterior") or {}
    post_flags: dict[str, Any] = {}
    if post_block.get("present") and isinstance(post_block.get("hypotheses"), dict):
        for hk, hd in list(post_block["hypotheses"].items())[:3]:
            if not isinstance(hd, dict):
                continue
            fs = hd.get("flags_summary") or {}
            collin = [f"{c.get('p1')}~{c.get('p2')}(r={c.get('r')})" for c in (hd.get("collinear_pairs") or [])[:4]]
            bcrowd = [
                f"{p.get('name')}({int(round(100*float(p.get('boundary_mass') or 0)))}%)"
                for p in (hd.get("parameters") or [])
                if (p.get("boundary_mass") or 0) >= 0.10
            ][:4]
            if (
                hd.get("degenerate")
                or hd.get("rhat_max_inf")
                or collin
                or bcrowd
                or (fs.get("n_bad_rhat") or 0)
                or (fs.get("n_low_ess") or 0)
                or (fs.get("n_low_tail_ess") or 0)
                or (fs.get("n_flagged_chains") or 0)
            ):
                pf_entry: dict[str, Any] = {
                    "n_bad_rhat": fs.get("n_bad_rhat", 0),
                    "n_low_ess": fs.get("n_low_ess", 0),
                    "n_low_tail_ess": fs.get("n_low_tail_ess", 0),
                    "n_flagged_chains": fs.get("n_flagged_chains", 0),
                    "boundary_ge_10pct": bcrowd,
                    "collinear_ge_0p70": collin,
                }
                if hd.get("degenerate"):
                    pf_entry["degenerate"] = True
                if hd.get("rhat_max_inf"):
                    pf_entry["rhat_max_inf"] = True
                post_flags[str(hk)] = pf_entry
    compact = {
        "seal_status": payload.get("seal_status"),
        "holdout_looks": payload.get("holdout_looks"),
        "raw_workspace_pointers": [
            "output/calibration.json",
            "output/calibration_fit.csv",
            "output/posterior_diagnostics.json",
            "data_collected/manifest.json",
            "data_collected/data_forensics.md",
            "decision_contract.yaml",
            "model/",
        ],
        "counts": {
            "manifest_files": payload.get("manifest_file_count"),
            "fitted_streams_total": len(payload.get("fit_summary") or []),
            "likelihood_streams_total": len(all_lik),
            "benchmarks_total": sum(1 for b in (payload.get("benchmarks") or []) if b.get("role") not in ("pivotal_target", "stage1_anchor")),
            "tensions_total": payload.get("tensions_total", len(all_tens)),
            "smc_traces_total": len(all_smc),
            "amis_traces_total": len(all_amis),
        },
        "data_inventory_summary": [
            {"category": a["category"], "n_files": a["n_files"], "status": a["status"]}
            for a in (payload.get("data_audit") or [])
        ],
        "likelihood_weights_preview": [
            {"stream": w["stream"], "n_obs": w["n_obs"], "n_eff": w["n_eff_units"], "share_pct": w["share_pct"]}
            for w in all_lik[:6]
        ],
        "ensemble_weights": (payload.get("ensemble_stacking") or {}).get("weights") or {},
        "cross_stream_tensions_preview": [
            {"severity": t["severity"], "item": t["item"], "provenance": t["provenance"], "discrepancy": t["metric_str"]}
            for t in all_tens[:8]
        ],
        "recent_smc_traces": all_smc[-4:],
        "recent_amis_traces": all_amis[-5:],
    }
    if post_flags:
        compact["posterior_flags_preview"] = post_flags
    raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)
    if len(raw) > max_chars:
        compact["cross_stream_tensions_preview"] = compact["cross_stream_tensions_preview"][:5]
        compact["recent_amis_traces"] = compact["recent_amis_traces"][-3:]
        compact.pop("posterior_flags_preview", None) if len(json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)) > max_chars else None
        raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)[:max_chars]
    return (
        "\n\n## Host Workspace Orientation Index (Optional Starting Glance)\n"
        "This compact index summarizes selected counts and previews from the workspace — it is NOT a complete view "
        "or a closed checklist. Inspect the raw workspace files directly (`output/calibration.json`, "
        "`output/calibration_fit.csv`, `data_collected/manifest.json`, `data_collected/data_forensics.md`, `model/`) "
        "and pursue any unexpected structural, mechanistic, statistical, or data-quality signals you discover beyond what appears here:\n"
        f"```json\n{raw}\n```\n"
    )



def _job_activity_rank(job_dir: Path) -> tuple[int, float]:
    """Return `(is_running, newest_mtime)` so active jobs sort first, then most recently updated."""
    st = _safe_json(job_dir / "state.json")
    is_running = 1 if str(st.get("state") or "").strip().lower() == "running" else 0
    newest = 0.0
    for cand in (
        job_dir / "state.json",
        job_dir / "out" / "v3_logs" / "v3_run_meta.json",
        job_dir / "out" / "app" / "v3_verify_cal_report.json",
        job_dir / "out" / "app" / "output" / "calibration.json",
    ):
        if cand.is_file() and not cand.is_symlink():
            try:
                newest = max(newest, cand.stat().st_mtime)
            except OSError:
                pass
    log_dir = job_dir / "out" / "v3_logs"
    if log_dir.is_dir() and not log_dir.is_symlink():
        logs = _iter_stage_logs(log_dir)
        if logs:
            newest = max(newest, logs[-1][0])
    if newest <= 0.0:
        try:
            newest = job_dir.stat().st_mtime
        except OSError:
            newest = 0.0
    return is_running, newest


def discover_sweep_job_dirs(
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    *,
    max_runs: int = 16,
) -> list[tuple[str, Path]]:
    """Discover `(sweep_name, job_dir)` pairs across explicit sweep dirs and/or a sweeps root.

    Enforces zero-symlink confinement along every path segment (`vm_jobs/<cluster>/<job>/out/app`).
    Selects the most active/recent `max_runs` (running jobs first), then sorts stably to prevent UI tab jitter.
    """
    candidates: list[tuple[str, Path]] = []

    def _collect_from_sweep(sw_p: Path) -> None:
        if not sw_p.is_dir() or sw_p.is_symlink():
            return
        vm_jobs = sw_p / "vm_jobs"
        if _is_confined_dir(sw_p, vm_jobs):
            for jd in vm_jobs.glob("*/*"):
                if _is_confined_dir(vm_jobs, jd) and _is_confined_dir(jd, jd / "out" / "app"):
                    candidates.append((sw_p.name, jd))
        elif _is_confined_dir(sw_p, sw_p / "out" / "app"):
            candidates.append((sw_p.parent.name or sw_p.name, sw_p))

    for sw in (sweep_dirs or []):
        _collect_from_sweep(Path(sw))

    if sweeps_root is not None:
        root_p = Path(sweeps_root)
        if root_p.is_dir() and not root_p.is_symlink():
            for child in sorted(root_p.iterdir()):
                if _is_confined_dir(root_p, child) and _is_confined_dir(child, child / "vm_jobs"):
                    _collect_from_sweep(child)

    deduped: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for sname, jd in candidates:
        try:
            key = jd.resolve()
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        deduped.append((sname, jd))

    # Compute activity rank ONCE per job, select top `max_runs`, then sort stably by (running, sweep, cluster, job)
    scored: list[tuple[int, float, str, Path]] = []
    for sname, jd in deduped:
        is_run, newest = _job_activity_rank(jd)
        scored.append((is_run, newest, sname, jd))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2], t[3].parent.name, t[3].name))
    selected = scored[:max_runs] if max_runs and max_runs > 0 else scored
    selected.sort(key=lambda t: (-t[0], t[2], t[3].parent.name, t[3].name))
    return [(sname, jd) for _r, _m, sname, jd in selected]


def build_dashboard_payload(
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 16,
) -> dict[str, Any]:
    """Build a fresh dashboard JSON payload for a single workspace, explicit sweep(s), or sweeps root."""
    if sweep_dirs or sweeps_root is not None:
        pairs = discover_sweep_job_dirs(sweep_dirs=sweep_dirs, sweeps_root=sweeps_root, max_runs=max_runs)
        sweep_names = list(dict.fromkeys(sn for sn, _ in pairs))
        # Derive sweep-prefix stability from inputs (not currently discovered count) so IDs never flip mid-session
        multi_sweep = (len(sweep_dirs or []) > 1) or (sweeps_root is not None)
        per_sweep_job_counts: dict[tuple[str, str], int] = defaultdict(int)
        for sname, jd in pairs:
            per_sweep_job_counts[(sname, jd.name)] += 1

        runs: list[dict[str, Any]] = []
        for sname, jd in pairs:
            app_p = jd / "out" / "app"
            raw_log_p = jd / "out" / "v3_logs"
            safe_log_p = raw_log_p if _is_confined_dir(jd, raw_log_p) else None
            try:
                extract_fn = getattr(
                    sys.modules.get("v3.calibration_dashboard"),
                    "extract_workspace_payload",
                    extract_workspace_payload,
                )
                run = extract_fn(app_p, log_dir=safe_log_p, job_dir=jd)
            except Exception as exc:
                run = {
                    "job_id": jd.name,
                    "title": jd.name,
                    "vm_state": "syncing",
                    "elapsed_hours": None,
                    "vm_cost_usd": None,
                    "vm_cap_usd": None,
                    "llm_cost_usd": None,
                    "active_stage": "syncing",
                    "last_sync_epoch": None,
                    "last_sync_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "seal_status": "sealed",
                    "holdout_looks": 0,
                    "param_counts": {},
                    "ess_summary": {"H1": None, "H2": None, "overall": None},
                    "rhat_summary": {"H1": None, "H2": None, "overall": None},
                    "wape_summary": {"train": None, "rolling": None},
                    "calibration_method": {"sampler": "pending", "likelihood": "", "n_train_obs": None},
                    "ensemble_stacking": {"weights": {}, "regularized_weights": {}, "pseudo_bma_weights": {}, "member_lpd": {}, "stacked_lpd": None, "effective_n_models": None, "ensemble_mode": "unknown", "stacking_reliability": "unknown", "method": "", "benchmark_pass_rates": {}},
                    "stages": [], "traces": [], "models": [], "likelihood_weights": [], "data_audit": [],
                    "data_inventory": {"files": [], "claim_map": [], "stream_accounting": [], "role_summary": {}, "forensics_md": "", "sealed_redacted": True},
                    "benchmarks": [], "tensions": [], "tensions_total": 0, "manifest_file_count": 0,
                    "fit_summary": [], "fit_series": {},
                    "posterior": {"present": False, "hypothesis_order": [], "hypotheses": {}, "total_flags": 0},
                    "scientific_rigor": {"present": False, "allow_holdout": False, "unlocked_sections_redacted": True, "summary": {"n_issues": 0, "burnin_status": "missing", "dt_halving_status": "missing", "n_tension_high": 0, "n_tension_moderate": 0, "n_mislabeled_pd": 0, "ordering_status": "missing", "sweeps_status": "missing", "holdout_decomp_status": "sealed", "validation_guard_status": "sealed"}, "burnin": {"present": False, "per_metric": []}, "dt_halving": {"present": False, "per_metric": []}, "prior_tension": {"present": False, "n_total": 0, "n_tension": 0, "n_moderate": 0, "n_mislabeled_pd": 0, "parameters": []}, "parameter_ordering": {"present": False, "declared_constraints": [], "missing_parameters": [], "verifier_violations": [], "constraints": []}, "contracted_sweeps": {"present": False, "declared": [], "zero_variance_hits": [], "stage1_contracted": [], "stage1_uncontracted": []}, "provenance": None, "holdout_decomposition": None, "validation_guard": None},
                    "model_sources": {"present": False, "files": [], "excluded_while_sealed": 0},
                    "policy": {"present": False, "redacted_while_sealed": True},
                    "debug": {
                        "policy_gate": {"present": False},
                        "verify_cal": {"present": False, "ok": None, "stage": "", "hard_codes": [], "hard_failures": [], "warnings": [], "n_hard_failures_total": 0, "n_warnings_total": 0, "withheld_while_sealed": 0, "key_metrics": {}},
                        "verify_full": {"present": False, "redacted_while_sealed": False, "ok": None, "stage": "", "hard_codes": [], "hard_failures": [], "warnings": [], "n_hard_failures_total": 0, "n_warnings_total": 0, "withheld_while_sealed": 0, "key_metrics": {}},
                        "pivotal_targets": [], "critic_findings": [], "claim_tier_counts": {}, "repair_decisions": [],
                        "live_activity": {"active_log": "", "log_stage": "", "log_age_s": None, "heartbeat": None, "tail_truncated": False, "recent_events": [{"kind": "WARN", "text": f"Transient read error while syncing: {_mask_secrets(str(exc))[:180]}"}]},
                        "summary": {"verifier_ok": None, "verifier_stage": "", "n_hard_failures": 0, "n_warnings": 0, "n_pivotal_pass": 0, "n_pivotal_miss": 0, "n_pivotal_unknown": 0, "n_pivotal_total": 0, "n_critic_high": 0, "n_rollbacks": 0},
                    },
                }
            run["sweep_name"] = sname
            cluster_name = jd.parent.name
            dup_in_sweep = per_sweep_job_counts[(sname, jd.name)] > 1
            if multi_sweep and dup_in_sweep:
                run["job_id"] = f"{sname}/{cluster_name}/{jd.name}"
                run["title"] = f"{sname} · {cluster_name}/{jd.name}"
            elif multi_sweep:
                run["job_id"] = f"{sname}/{jd.name}"
                run["title"] = f"{sname} · {jd.name}"
            elif dup_in_sweep:
                run["job_id"] = f"{cluster_name}/{jd.name}"
                run["title"] = f"{cluster_name} · {jd.name}"
            runs.append(run)
        if title:
            scope_name = title
        elif sweeps_root is not None and not sweep_dirs:
            scope_name = f"{Path(sweeps_root).name} ({len(runs)} runs)"
        elif len(sweep_names) == 1:
            scope_name = sweep_names[0]
        elif sweep_names:
            scope_name = " vs ".join(sweep_names[:4]) + (f" (+{len(sweep_names) - 4})" if len(sweep_names) > 4 else "")
        else:
            scope_name = Path(sweep_dirs[0]).name if sweep_dirs else (Path(sweeps_root).name if sweeps_root else "live")
        return {
            "sweep_name": scope_name,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "generated_epoch": round(time.time(), 2),
            "runs": runs,
        }

    if app_dir is None:
        raise ValueError("Provide app_dir, sweep_dirs, or sweeps_root")
    app_p = Path(app_dir)
    log_p = Path(log_dir) if log_dir is not None else None
    runs_single: list[dict[str, Any]] = []
    if app_p.is_dir() and not app_p.is_symlink():
        extract_fn = getattr(
            sys.modules.get("v3.calibration_dashboard"),
            "extract_workspace_payload",
            extract_workspace_payload,
        )
        runs_single.append(extract_fn(app_p, log_dir=log_p, title=title, seal_ledger=seal_ledger))
    return {
        "sweep_name": title or app_p.parent.name or app_p.name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "generated_epoch": round(time.time(), 2),
        "runs": runs_single,
    }


def render_calibration_dashboard(
    app_dir: str | Path,
    *,
    log_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
) -> Path:
    """Render a standalone human-facing calibration dashboard HTML for a single workspace."""
    app_p = Path(app_dir)
    payload = build_dashboard_payload(app_dir=app_p, log_dir=log_dir, title=title, seal_ledger=seal_ledger)
    target = Path(out_path) if out_path is not None else (app_p / "output" / "calibration_dashboard.html")
    return _write_html(payload, target)


def render_sweep_calibration_dashboard(
    sweep_dir: str | Path | list[str | Path],
    *,
    out_path: str | Path,
    sweeps_root: str | Path | None = None,
    max_runs: int = 0,
) -> Path:
    """Render a multi-run comparative calibration dashboard from one or more sweep directories (`vm_jobs/*/*`)."""
    sw_list = list(sweep_dir) if isinstance(sweep_dir, (list, tuple)) else [sweep_dir]
    payload = build_dashboard_payload(sweep_dirs=sw_list, sweeps_root=sweeps_root, max_runs=max_runs)
    return _write_html(payload, Path(out_path))

