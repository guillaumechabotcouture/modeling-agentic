"""Scientific Rigor panel extraction (burn-in, dt-halving, prior tension, ordering, sweeps, holdout decomposition)."""
from __future__ import annotations

import json
import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

from v3._dashboard.common import (
    _HOLDOUT_DATA_FILE_RE,
    _HOLDOUT_KEY_RE,
    _as_list,
    _canon_hyp_key,
    _clean_metric_scalar,
    _confine_regular_file,
    _contains_holdout_disclosure,
    _first_not_none,
    _is_confined_dir,
    _is_holdout_fit_split,
    _is_holdout_hyp_key,
    _is_post_unlock_stage_name,
    _is_sealed_forbidden_key,
    _iter_stage_logs,
    _mask_secrets,
    _match_key_ci,
    _read_bounded_bytes,
    _read_json_status,
    _read_log_tail,
    _read_log_tail_info,
    _round_sig,
    _safe_json,
    _safe_json_any,
    _safe_yaml,
    _sanitize_json,
    _scrub_sealed_json_tree,
    _stage_name_from_log,
    _to_float,
)

_RIGOR_ORDER_KEYS = ("physical_ordering_constraints", "parameter_ordering_constraints", "ordering_constraints")
_RIGOR_SWEEP_KEYS = ("uncertain_parameters", "swept_parameters", "contracted_sweeps", "sensitivity_sweeps", "parameter_sweeps")
_RIGOR_ORDER_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|<|>)\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _rigor_scrub_text(raw: Any, *, allow_holdout: bool, limit: int = 240) -> str:
    txt = _mask_secrets(str(raw or "").strip())
    if not txt:
        return ""
    if not allow_holdout and _contains_holdout_disclosure(txt):
        return "[withheld while holdout seal active]"
    return txt[:limit]


def _rigor_extract_error_scalar(val: Any) -> tuple[float | None, str]:
    if (fv := _to_float(val)) is not None and math.isfinite(fv):
        return round(abs(fv), 4), f"{abs(fv):.4f}"
    if isinstance(val, dict):
        for k in ("wape", "mae", "rmse", "mape", "error", "value", "rel_error"):
            if (fv := _to_float(val.get(k))) is not None and math.isfinite(fv):
                return round(abs(fv), 4), f"{k}={abs(fv):.4f}"
        parts = []
        for k, v in list(val.items())[:4]:
            sv = _clean_metric_scalar(v)
            if sv is not None:
                parts.append(f"{k}={sv}")
        return None, ", ".join(parts)
    if isinstance(val, str) and val.strip():
        return None, _mask_secrets(val.strip())[:160]
    return None, ""


def _extract_scientific_rigor(
    app_dir: Path,
    cal: dict[str, Any],
    *,
    allow_holdout: bool,
    log_dir: Path | None = None,
    verify_cal: dict[str, Any] | None = None,
    verify_full: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract v4.5.0 Scientific Rigor & Epistemic Hygiene diagnostics (strictly holdout-seal-safe).

    Reuses the verifier's own burn-in and step-halving audit logic on a seal-filtered projection of
    `calibration.json` for exact mathematical parity, introduces explicit `unverified`/`falsified`/`error`
    states (never vacuous green PASS), and strictly withholds post-unlock sections (`provenance`,
    `holdout_decomposition`, `validation_guard`) whenever `not allow_holdout`.
    """
    from v3._verifier.calibration import (
        _audit_burnin_equilibrium,
        _audit_step_halving,
        _extract_burnin_block,
        _iter_active_hypothesis_blocks,
    )
    from v3._verifier.common import (
        _audit_contracted_sweep_variance,
        classify_hard_failure_code as _cls_code,
    )

    cal_safe = cal if allow_holdout else _scrub_sealed_json_tree(cal, allow_meta_keys=True)
    if not isinstance(cal_safe, dict):
        cal_safe = {}

    active_v = verify_full if (allow_holdout and isinstance(verify_full, dict) and verify_full.get("present")) else (verify_cal or {})
    v_present = bool(isinstance(active_v, dict) and active_v.get("present"))
    v_hcodes = {str(c) for c in _as_list(active_v.get("hard_codes"))}
    v_hfs = [str(h) for h in _as_list(active_v.get("hard_failures"))]
    v_km = active_v.get("key_metrics") if isinstance(active_v.get("key_metrics"), dict) else {}

    # Compute stacking weight map so disqualified hypotheses are excluded identically to the verifier
    ens_blk = cal_safe.get("ensemble_stacking") if isinstance(cal_safe.get("ensemble_stacking"), dict) else {}
    raw_w = ens_blk.get("weights") if isinstance(ens_blk.get("weights"), dict) else {}
    w_map = {str(k).strip().lower(): float(fv) for k, v in raw_w.items() if (fv := _to_float(v)) is not None}

    hyp_blocks = _iter_active_hypothesis_blocks(cal_safe, w_map, sealed_preholdout=(not allow_holdout))

    # Run real verifier step-halving & burn-in audits on seal-filtered cal_safe (zero disk writes!)
    sh_hard: list[str] = []
    sh_warn: list[str] = []
    sh_met: dict[str, Any] = {}
    _audit_step_halving(cal_safe, app_dir, w_map, sh_hard, sh_warn, sh_met, sealed_preholdout=(not allow_holdout))

    bi_hard: list[str] = []
    bi_warn: list[str] = []
    bi_met: dict[str, Any] = {}
    # Seed step-halving exact diff so burn-in dt_mismatch <= 2% exemption mirrors verifier identically
    for k in ("_dt_halving_max_rel_diff_exact", "dt_halving_max_rel_diff", "_dt_halving_dt_base"):
        if k in sh_met:
            bi_met[k] = sh_met[k]
    _audit_burnin_equilibrium(
        cal_safe, app_dir, bi_hard, bi_warn, bi_met,
        stage=("full" if allow_holdout else "cal"), w_map=w_map, sealed_preholdout=(not allow_holdout),
    )

    # ------------------------------------------------------------------
    # 1. Burn-in equilibrium & stationarity (#531)
    # ------------------------------------------------------------------
    bi_sources: list[tuple[str, Any]] = []
    top_bi, top_bi_present = _extract_burnin_block(cal_safe)
    if top_bi_present:
        bi_sources.append(("", top_bi))
    for h_lbl, h_sub in hyp_blocks:
        h_bi, h_bi_present = _extract_burnin_block(h_sub)
        if h_bi_present:
            bi_sources.append((h_lbl, h_bi))

    bi_present = bool(bi_sources)
    bi_max_drift = _to_float(bi_met.get("burnin_stationarity_max_rel_drift"))
    bi_dt_match = bi_met.get("burnin_dt_matches_prod_dt") if isinstance(bi_met.get("burnin_dt_matches_prod_dt"), bool) else None
    bi_tol: float | None = None
    bi_dt_prod: float | None = None
    bi_dt_burnin: float | None = None
    bi_cycle_avg = False
    bi_nonstat_just = bool(bi_met.get("burnin_non_stationary_justified"))
    bi_nonstat_txt = ""
    bi_note = ""
    bi_per_metric: list[dict[str, Any]] = []

    for h_lbl, bi in bi_sources:
        if not isinstance(bi, dict):
            continue
        tol_raw = _to_float(bi.get("max_rel_drift_tol"))
        blk_tol = min(max(tol_raw, 0.0), 0.05) if (tol_raw is not None and tol_raw >= 0.0) else 0.05
        if bi_tol is None:
            bi_tol = blk_tol
        atol_raw = _to_float(bi.get("atol"))
        atol_v = atol_raw if (atol_raw is not None and 0.0 <= atol_raw <= 1.0) else 1e-6
        dp = _to_float(bi.get("dt_prod"))
        db = _to_float(bi.get("dt_burnin"))
        if dp is not None and dp > 0 and bi_dt_prod is None:
            bi_dt_prod = dp
        if db is not None and db > 0 and bi_dt_burnin is None:
            bi_dt_burnin = db
        if bi.get("cycle_averaged") is True:
            bi_cycle_avg = True
        raw_jt = str(bi.get("non_stationary_justification") or "").strip()
        if bi.get("non_stationary_justified") is True and len(raw_jt) >= 15 and len(re.findall(r"[A-Za-z]{2,}", raw_jt)) >= 3:
            if not bi_nonstat_txt:
                bi_nonstat_txt = _rigor_scrub_text(raw_jt, allow_holdout=allow_holdout, limit=260)
        if not bi_note and bi.get("note"):
            bi_note = _rigor_scrub_text(bi.get("note"), allow_holdout=allow_holdout, limit=240)
        if isinstance(pm := bi.get("per_metric"), dict):
            for m_name, mv in pm.items():
                if not allow_holdout and _is_sealed_forbidden_key(m_name):
                    continue
                if not isinstance(mv, dict):
                    continue
                is_ca = mv.get("cycle_averaged") is True
                if is_ca:
                    bi_cycle_avg = True
                recomp: float | None = None
                cm_lo, cm_hi = _to_float(mv.get("cycle_mean_min")), _to_float(mv.get("cycle_mean_max"))
                cp_lo, cp_hi = _to_float(mv.get("cycle_peak_min")), _to_float(mv.get("cycle_peak_max"))
                lo_v, hi_v = _to_float(mv.get("min")), _to_float(mv.get("max"))
                st_v, en_v = _to_float(mv.get("start")), _to_float(mv.get("end"))
                rd_v = _to_float(mv.get("rel_drift"))
                if is_ca and cm_lo is not None and cm_hi is not None:
                    cm_sc = max(abs(cm_lo), abs(cm_hi))
                    recomp = abs(cm_hi - cm_lo) / cm_sc if cm_sc > atol_v else 0.0
                    if cp_lo is not None and cp_hi is not None:
                        cp_sc = max(abs(cp_lo), abs(cp_hi))
                        recomp = max(recomp, abs(cp_hi - cp_lo) / cp_sc if cp_sc > atol_v else 0.0)
                elif lo_v is not None and hi_v is not None:
                    sc = max(abs(lo_v), abs(hi_v), abs(st_v or 0.0), abs(en_v or 0.0))
                    recomp = abs(hi_v - lo_v) / sc if sc > atol_v else 0.0
                elif st_v is not None and en_v is not None:
                    sc = max(abs(st_v), abs(en_v))
                    recomp = abs(en_v - st_v) / sc if sc > atol_v else 0.0
                elif rd_v is not None:
                    recomp = abs(rd_v)
                eff_m_drift = max(x for x in (abs(rd_v) if rd_v is not None else None, recomp) if x is not None) if any(x is not None for x in (rd_v, recomp)) else None
                # Host-computed drift overrides self-reported passed=True when drift > blk_tol or non-finite!
                if mv.get("finite") is False:
                    mp_ok: bool | None = False
                elif eff_m_drift is not None and eff_m_drift > blk_tol:
                    mp_ok = False
                elif mv.get("passed") is False:
                    mp_ok = False
                elif eff_m_drift is not None:
                    mp_ok = True
                else:
                    mp_ok = None
                if len(bi_per_metric) < 16:
                    nc_f = _to_float(mv.get("n_cycles"))
                    raw_rd = _to_float(mv.get("raw_rel_drift"))
                    bi_per_metric.append({
                        "hypothesis": _rigor_scrub_text(h_lbl, allow_holdout=allow_holdout, limit=24),
                        "metric": _rigor_scrub_text(m_name, allow_holdout=allow_holdout, limit=64),
                        "rel_drift": round(eff_m_drift, 6) if eff_m_drift is not None else None,
                        "raw_rel_drift": round(abs(raw_rd), 6) if raw_rd is not None else None,
                        "cycle_averaged": is_ca,
                        "n_cycles": int(round(nc_f)) if nc_f is not None else None,
                        "cycle_period_years": _round_sig(_to_float(mv.get("cycle_period_years")), 4),
                        "start": _round_sig(st_v, 5),
                        "end": _round_sig(en_v, 5),
                        "passed": mp_ok,
                    })

    # Respect verifier hard failures (both live audit on cal_safe and persisted report)
    burnin_hard_fail = bool(bi_hard) or ("BURNIN_NON_EQUILIBRIUM" in v_hcodes) or any("BURNIN_NON_EQUILIBRIUM" in h for h in v_hfs)
    if not bi_present:
        bi_status = "fail" if burnin_hard_fail else "missing"
        bi_passed: bool | None = False if burnin_hard_fail else None
    elif burnin_hard_fail:
        bi_status = "fail"
        bi_passed = False
    elif bi_nonstat_just:
        bi_status = "exempt"
        bi_passed = True
    else:
        bi_status = "pass"
        bi_passed = True

    burnin_block = {
        "present": bi_present or burnin_hard_fail,
        "passed": bi_passed,
        "status": bi_status,
        "max_rel_drift": round(bi_max_drift, 6) if bi_max_drift is not None else None,
        "tol": bi_tol if bi_tol is not None else 0.05,
        "dt_matches_prod": bi_dt_match,
        "dt_prod": _round_sig(bi_dt_prod, 5),
        "dt_burnin": _round_sig(bi_dt_burnin, 5),
        "cycle_averaged": bi_cycle_avg,
        "non_stationary_justified": bi_nonstat_just,
        "non_stationary_justification": bi_nonstat_txt,
        "note": bi_note,
        "audit_issues": [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=240) for x in bi_hard[:6]],
        "per_metric": bi_per_metric,
    }

    # ------------------------------------------------------------------
    # 2. dt-Halving numerical invariance (#531) — exact verifier parity
    # ------------------------------------------------------------------
    ni_sources: list[tuple[str, dict[str, Any]]] = []
    top_ni = cal_safe.get("numerical_integrity") or cal_safe.get("step_halving") or cal_safe.get("numerics")
    if isinstance(top_ni, dict):
        ni_sources.append(("", top_ni))
    for h_lbl, h_sub in hyp_blocks:
        h_ni = h_sub.get("numerical_integrity") or h_sub.get("step_halving") or h_sub.get("numerics")
        if isinstance(h_ni, dict):
            ni_sources.append((h_lbl, h_ni))

    dt_rel = _first_not_none(
        _to_float(sh_met.get("_dt_halving_max_rel_diff_exact")),
        _to_float(sh_met.get("step_halving_recomputed_max_rel_diff")),
        _to_float(sh_met.get("dt_halving_max_rel_diff")),
        _to_float(v_km.get("step_halving_recomputed_max_rel_diff")),
        _to_float(v_km.get("dt_halving_max_rel_diff")),
    )
    dt_base: float | None = None
    dt_half: float | None = None
    dt_rtol: float | None = None
    dt_rows: list[dict[str, Any]] = []

    for h_lbl, ni in ni_sources:
        if dt_base is None:
            dt_base = _to_float(ni.get("dt_base"))
        if dt_half is None:
            dt_half = _to_float(ni.get("dt_half"))
        raw_rt = _to_float(ni.get("rtol"))
        blk_rtol = min(max(raw_rt, 0.0), 0.10) if raw_rt is not None else 0.10
        if dt_rtol is None:
            dt_rtol = blk_rtol
        if isinstance(ni.get("per_metric"), dict):
            for mk, mv in ni["per_metric"].items():
                if not allow_holdout and _is_sealed_forbidden_key(mk):
                    continue
                if not isinstance(mv, dict):
                    continue
                bv, hv = _to_float(mv.get("base")), _to_float(mv.get("half"))
                rd_rep = _to_float(mv.get("rel_diff"))
                rd_calc: float | None = None
                if bv is not None and hv is not None:
                    denom = max(abs(bv), abs(hv))
                    rd_calc = abs(bv - hv) / denom if denom > 1e-12 else 0.0
                rd = max(x for x in (abs(rd_rep) if rd_rep is not None else None, rd_calc) if x is not None) if any(x is not None for x in (rd_rep, rd_calc)) else None
                if rd is not None and (dt_rel is None or rd > dt_rel):
                    dt_rel = rd
                if len(dt_rows) < 12:
                    dt_rows.append({
                        "metric": _rigor_scrub_text(f"{h_lbl}:{mk}" if h_lbl else str(mk), allow_holdout=allow_holdout, limit=64),
                        "base": _round_sig(bv, 5),
                        "half": _round_sig(hv, 5),
                        "rel_diff": round(rd, 6) if rd is not None else None,
                        "passed": (mv.get("passed") if isinstance(mv.get("passed"), bool) else (rd <= blk_rtol if rd is not None else None)) if not sh_hard else (rd <= blk_rtol if rd is not None else False),
                    })
        elif isinstance(ni.get("values_base"), dict) and isinstance(ni.get("values_half"), dict):
            vb, vh = ni["values_base"], ni["values_half"]
            for mk in vb:
                if mk not in vh or (not allow_holdout and _is_sealed_forbidden_key(mk)):
                    continue
                bv, hv = _to_float(vb.get(mk)), _to_float(vh.get(mk))
                if bv is None or hv is None:
                    continue
                denom = max(abs(bv), abs(hv))
                rd = abs(bv - hv) / denom if denom > 1e-12 else 0.0
                if dt_rel is None or rd > dt_rel:
                    dt_rel = rd
                if len(dt_rows) < 12:
                    dt_rows.append({
                        "metric": _rigor_scrub_text(f"{h_lbl}:{mk}" if h_lbl else str(mk), allow_holdout=allow_holdout, limit=64),
                        "base": _round_sig(bv, 5),
                        "half": _round_sig(hv, 5),
                        "rel_diff": round(rd, 6),
                        "passed": rd <= blk_rtol,
                    })

    dt_hard_fail = bool(sh_hard) or ("NUM_STEP_HALVING" in v_hcodes) or any("NUM_STEP_HALVING" in h or "step-halving" in h.lower() for h in v_hfs)
    dt_present = bool(ni_sources or dt_rel is not None or dt_rows or dt_hard_fail)
    if not dt_present:
        dt_status = "missing"
        dt_passed: bool | None = None
    elif dt_hard_fail:
        dt_status = "fail"
        dt_passed = False
    elif dt_rel is not None or any(ni.get("passed") is True or ni.get("applicable") is False for _, ni in ni_sources):
        dt_status = "pass"
        dt_passed = True
    else:
        dt_status = "unverified"
        dt_passed = None

    dt_halving_block = {
        "present": dt_present,
        "passed": dt_passed,
        "status": dt_status,
        "max_rel_diff": round(dt_rel, 6) if dt_rel is not None else None,
        "dt_base": _round_sig(dt_base, 5),
        "dt_half": _round_sig(dt_half, 5),
        "rtol": _round_sig(dt_rtol if dt_rtol is not None else 0.10, 4),
        "audit_issues": [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=240) for x in sh_hard[:6]],
        "per_metric": dt_rows,
    }

    # ------------------------------------------------------------------
    # 3. Prior-vs-Posterior tension & mislabeled prior-dominated (#532)
    # ------------------------------------------------------------------
    tension_rows: list[dict[str, Any]] = []
    seen_tp: set[tuple[str, str]] = set()
    # Deduplicate counted parameter names across top-level / by_hypothesis / hypotheses
    high_tension_names: set[str] = set()
    mod_tension_names: set[str] = set()
    mislabeled_pd_names: set[str] = set()

    def _scan_ident(pmap: Any, pd_names: set[str], hyp_tag: str = "") -> None:
        if not isinstance(pmap, dict):
            return
        canon_h = _canon_hyp_key(hyp_tag) if hyp_tag else ""
        for pname, prec in pmap.items():
            if not isinstance(prec, dict):
                continue
            p_raw = str(pname).strip()
            if not p_raw or (not allow_holdout and _is_sealed_forbidden_key(p_raw)):
                continue
            p_str = _rigor_scrub_text(p_raw, allow_holdout=allow_holdout, limit=64)
            sig = (canon_h, p_str.lower())
            if sig in seen_tp:
                continue
            seen_tp.add(sig)
            pr_m = _to_float(prec.get("prior_mean"))
            pr_sd = _to_float(prec.get("prior_sd"))
            if pr_sd is not None and pr_sd < 0.0:
                pr_sd = None  # Never treat negative SD as degenerate zero-SD tension
            po_m = _first_not_none(_to_float(prec.get("post_mean")), _to_float(prec.get("post_median")))
            po_med = _first_not_none(_to_float(prec.get("post_median")), po_m)
            po_sd = _to_float(prec.get("post_sd"))
            if po_sd is not None and po_sd < 0.0:
                po_sd = None
            z_rep_raw = _to_float(prec.get("z_shift"))
            z_rep = abs(z_rep_raw) if z_rep_raw is not None else None
            z_calc: float | None = None
            if pr_m is not None and po_m is not None and pr_sd is not None:
                if pr_sd > 1e-12:
                    z_calc = abs(po_m - pr_m) / pr_sd
                elif abs(po_m - pr_m) > 1e-12:
                    z_calc = 999.0
            z_eff = max(x for x in (z_rep, z_calc) if x is not None) if any(x is not None for x in (z_rep, z_calc)) else None
            out95_raw = _to_float(prec.get("outside_prior_95_frac"))
            out95_fin = out95_raw if (out95_raw is not None and 0.0 <= out95_raw <= 1.0) else None
            is_tens = bool(
                prec.get("prior_posterior_tension") is True
                or (z_eff is not None and z_eff > 2.5)
                or (out95_fin is not None and out95_fin > 0.50)
            )
            lbl_id = _rigor_scrub_text(prec.get("identifiability") or prec.get("classification") or "unknown", allow_holdout=allow_holdout, limit=48).lower()
            is_pd_lbl = (lbl_id == "prior_dominated") or (p_raw in pd_names)
            mislabeled = bool(is_pd_lbl and ((z_eff is not None and z_eff > 1.5) or (out95_fin is not None and out95_fin > 0.25)))
            pr_ci_raw = prec.get("prior_95ci")
            po_ci_raw = prec.get("post_95ci")
            pr_ci = [_round_sig(_to_float(pr_ci_raw[0]), 5), _round_sig(_to_float(pr_ci_raw[1]), 5)] if (isinstance(pr_ci_raw, list) and len(pr_ci_raw) == 2 and _to_float(pr_ci_raw[0]) is not None and _to_float(pr_ci_raw[1]) is not None) else None
            po_ci = [_round_sig(_to_float(po_ci_raw[0]), 5), _round_sig(_to_float(po_ci_raw[1]), 5)] if (isinstance(po_ci_raw, list) and len(po_ci_raw) == 2 and _to_float(po_ci_raw[0]) is not None and _to_float(po_ci_raw[1]) is not None) else None
            sd_c = _to_float(prec.get("sd_contraction"))
            if sd_c is None and pr_sd is not None and po_sd is not None and pr_sd > 1e-12:
                sd_c = 1.0 - (po_sd / pr_sd)
            if is_tens:
                high_tension_names.add(p_str.lower())
            elif z_eff is not None and z_eff > 1.5:
                mod_tension_names.add(p_str.lower())
            if mislabeled:
                mislabeled_pd_names.add(p_str.lower())
            tension_rows.append({
                "name": p_str,
                "hypothesis": _rigor_scrub_text(hyp_tag, allow_holdout=allow_holdout, limit=24),
                "prior_mean": _round_sig(pr_m, 5),
                "prior_sd": _round_sig(pr_sd, 5),
                "prior_95ci": pr_ci,
                "post_median": _round_sig(po_med, 5),
                "post_mean": _round_sig(po_m, 5),
                "post_sd": _round_sig(po_sd, 5),
                "post_95ci": po_ci,
                "sd_contraction": round(sd_c, 3) if sd_c is not None and math.isfinite(sd_c) else None,
                "z_shift": round(z_eff, 3) if z_eff is not None else None,
                "outside_prior_95_frac": round(out95_fin, 3) if out95_fin is not None else None,
                "prior_posterior_tension": is_tens,
                "identifiability": lbl_id or "unknown",
                "mislabeled_prior_dominated": mislabeled,
                "source": _rigor_scrub_text(prec.get("source"), allow_holdout=allow_holdout, limit=140),
            })

    ident = cal_safe.get("identifiability") if isinstance(cal_safe.get("identifiability"), dict) else {}
    pdl_top = {str(x) for x in _as_list(ident.get("prior_dominated_params"))}
    if allow_holdout or not _is_holdout_hyp_key(str(ident.get("hypothesis") or "")):
        _scan_ident(ident.get("parameters"), pdl_top, str(ident.get("hypothesis") or ""))
    if isinstance(by_h := ident.get("by_hypothesis"), dict):
        for hk, hv in by_h.items():
            hks = str(hk)
            if not isinstance(hv, dict):
                continue
            if not allow_holdout and _is_sealed_forbidden_key(hks):
                continue
            hpdl = {str(x) for x in _as_list(hv.get("prior_dominated_params"))}
            _scan_ident(hv.get("parameters"), hpdl, hks)
    for h_lbl, h_sub in hyp_blocks:
        hi = h_sub.get("identifiability") if isinstance(h_sub.get("identifiability"), dict) else {}
        if isinstance(hi.get("parameters"), dict):
            hpdl = {str(x) for x in _as_list(hi.get("prior_dominated_params"))}
            _scan_ident(hi.get("parameters"), hpdl, h_lbl)

    tension_rows.sort(
        key=lambda r: (
            -(r["z_shift"] if r["z_shift"] is not None else -1.0),
            -(r["outside_prior_95_frac"] if r["outside_prior_95_frac"] is not None else -1.0),
            r["name"],
        )
    )
    mod_only_names = mod_tension_names - high_tension_names
    n_tens_high = len(high_tension_names)
    n_tens_mod = len(mod_only_names)
    n_mislabeled = len(mislabeled_pd_names)
    max_z = max((r["z_shift"] for r in tension_rows if r["z_shift"] is not None), default=None)
    prior_tension_block = {
        "present": bool(tension_rows),
        "n_total": len(tension_rows),
        "n_tension": n_tens_high,
        "n_moderate": n_tens_mod,
        "n_mislabeled_pd": n_mislabeled,
        "max_z_shift": round(max_z, 3) if max_z is not None else None,
        "parameters": tension_rows[:40],
    }

    # ------------------------------------------------------------------
    # 4. Physical / biological parameter ordering (#532)
    # ------------------------------------------------------------------
    contract_paths: list[tuple[str, Path]] = []
    for rel in ("decision_contract.yaml", "intervention_contract.yaml"):
        fp = _confine_regular_file(app_dir, rel)
        if fp is not None:
            contract_paths.append((rel, fp))
    # Strictly avoid reading output/model_spec.yaml while sealed!
    ms_doc: dict[str, Any] = {}
    ms_rel_label = ""
    if allow_holdout:
        for cand_ms in ("output/model_spec.yaml", "model_spec.yaml"):
            ms_fp = _confine_regular_file(app_dir, cand_ms)
            if ms_fp is not None:
                ms_doc = _safe_yaml(ms_fp, root=app_dir)
                ms_rel_label = cand_ms
                contract_paths.append((cand_ms, ms_fp))
                break

    declared_ordering: list[str] = []
    seen_decl_ord: set[str] = set()
    declared_sweeps: list[dict[str, Any]] = []
    seen_decl_sw: set[str] = set()

    def _scan_yaml_sweeps(container: Any, src_lbl: str) -> None:
        if not isinstance(container, dict):
            return
        for sk in _RIGOR_SWEEP_KEYS:
            raw = container.get(sk)
            if isinstance(raw, list):
                for it in raw:
                    if isinstance(it, str) and it.strip():
                        nm = it.strip()
                        if nm not in seen_decl_sw and len(declared_sweeps) < 20:
                            seen_decl_sw.add(nm)
                            declared_sweeps.append({"name": nm, "low": None, "high": None, "source": src_lbl})
                    elif isinstance(it, dict):
                        nm = str(it.get("name") or it.get("parameter") or it.get("param") or it.get("id") or "").strip()
                        if nm and nm not in seen_decl_sw and len(declared_sweeps) < 20:
                            lo = _first_not_none(_to_float(it.get("low")), _to_float(it.get("min")), _to_float(it.get("lo")))
                            hi = _first_not_none(_to_float(it.get("high")), _to_float(it.get("max")), _to_float(it.get("hi")))
                            if lo is None and hi is None:
                                for rk in ("range", "bounds", "sweep", "interval"):
                                    rv = it.get(rk)
                                    if isinstance(rv, list) and len(rv) >= 2:
                                        lo, hi = _to_float(rv[0]), _to_float(rv[-1])
                                        break
                            seen_decl_sw.add(nm)
                            declared_sweeps.append({"name": nm, "low": _round_sig(lo, 5), "high": _round_sig(hi, 5), "source": src_lbl})
            elif isinstance(raw, dict):
                for k, v in raw.items():
                    nm = str(k).strip()
                    if not nm or nm in seen_decl_sw or len(declared_sweeps) >= 20:
                        continue
                    lo = hi = None
                    if isinstance(v, list) and len(v) >= 2:
                        lo, hi = _to_float(v[0]), _to_float(v[-1])
                    elif isinstance(v, dict):
                        if v.get("fixed") is True or v.get("constant") is True:
                            continue
                        lo = _first_not_none(_to_float(v.get("low")), _to_float(v.get("min")), _to_float(v.get("lo")))
                        hi = _first_not_none(_to_float(v.get("high")), _to_float(v.get("max")), _to_float(v.get("hi")))
                        if lo is None and hi is None:
                            for rk in ("range", "bounds", "sweep", "interval"):
                                rv = v.get(rk)
                                if isinstance(rv, list) and len(rv) >= 2:
                                    lo, hi = _to_float(rv[0]), _to_float(rv[-1])
                                    break
                    seen_decl_sw.add(nm)
                    declared_sweeps.append({"name": nm, "low": _round_sig(lo, 5), "high": _round_sig(hi, 5), "source": src_lbl})

    for src_lbl, c_path in contract_paths:
        cdoc = ms_doc if (ms_rel_label and src_lbl == ms_rel_label and ms_doc) else _safe_yaml(c_path, root=app_dir)
        if not cdoc:
            continue
        for ok_k in _RIGOR_ORDER_KEYS:
            raw_oc = cdoc.get(ok_k)
            if not isinstance(raw_oc, list):
                continue
            for it in raw_oc:
                c_txt = ""
                if isinstance(it, str) and it.strip():
                    m = _RIGOR_ORDER_RE.match(it)
                    c_txt = f"{m.group(1)} {m.group(2)} {m.group(3)}" if m is not None else _rigor_scrub_text(it, allow_holdout=allow_holdout, limit=100)
                elif isinstance(it, dict):
                    if isinstance(it.get("constraint"), str) and it["constraint"].strip():
                        m = _RIGOR_ORDER_RE.match(it["constraint"])
                        c_txt = f"{m.group(1)} {m.group(2)} {m.group(3)}" if m is not None else _rigor_scrub_text(it["constraint"], allow_holdout=allow_holdout, limit=100)
                    elif it.get("lhs") and it.get("rhs") and str(it.get("op") or "").strip() in ("<", "<=", ">", ">="):
                        c_txt = f"{str(it['lhs']).strip()} {str(it['op']).strip()} {str(it['rhs']).strip()}"
                if c_txt and c_txt not in seen_decl_ord and len(declared_ordering) < 20:
                    seen_decl_ord.add(c_txt)
                    declared_ordering.append(c_txt)
        _scan_yaml_sweeps(cdoc, src_lbl)
        if isinstance(intervs := cdoc.get("interventions"), dict):
            for iv in intervs.values():
                _scan_yaml_sweeps(iv, src_lbl)
        elif isinstance(intervs, list):
            for iv in intervs:
                _scan_yaml_sweeps(iv, src_lbl)

    ord_constraints: list[dict[str, Any]] = []
    ord_missing: list[str] = []
    ord_passed_flags: list[bool] = []
    ord_n_viol_total = 0

    def _consume_ord(blk: Any, h_lbl: str) -> None:
        nonlocal ord_n_viol_total
        if not isinstance(blk, dict):
            return
        if isinstance(blk.get("passed"), bool):
            ord_passed_flags.append(blk["passed"])
        nv = _to_float(blk.get("n_violated"))
        if nv is not None and nv > 0:
            ord_n_viol_total += int(round(nv))
        for mp in _as_list(blk.get("missing_parameters")):
            s = _rigor_scrub_text(mp, allow_holdout=allow_holdout, limit=64)
            if s and s not in ord_missing and len(ord_missing) < 12:
                ord_missing.append(s)
        for it in _as_list(blk.get("constraints")):
            if not isinstance(it, dict) or len(ord_constraints) >= 24:
                continue
            vc = _to_float(it.get("violation_count"))
            vf = _to_float(it.get("violation_frac"))
            mm = _to_float(it.get("min_margin"))
            # Nonzero violation_count or violation_frac ALWAYS overrides self-reported passed=True!
            if (vc is not None and vc > 0.0) or (vf is not None and vf > 0.0):
                p_ok: bool | None = False
            elif it.get("passed") is False:
                p_ok = False
            elif it.get("passed") is True or (vc == 0.0 and (vf is None or vf == 0.0)):
                p_ok = True
            else:
                p_ok = None
            if p_ok is False:
                ord_passed_flags.append(False)
            ord_constraints.append({
                "hypothesis": _rigor_scrub_text(h_lbl, allow_holdout=allow_holdout, limit=24),
                "constraint": _rigor_scrub_text(it.get("constraint") or f"{it.get('lhs', '')} {it.get('op', '')} {it.get('rhs', '')}", allow_holdout=allow_holdout, limit=100),
                "violation_count": int(round(vc)) if vc is not None else None,
                "violation_frac": round(vf, 4) if vf is not None else None,
                "min_margin": _round_sig(mm, 4),
                "passed": p_ok,
            })

    top_ord = cal_safe.get("parameter_ordering") if isinstance(cal_safe.get("parameter_ordering"), dict) else cal_safe.get("physical_ordering")
    if isinstance(top_ord, dict):
        _consume_ord(top_ord, "")
    for h_lbl, h_sub in hyp_blocks:
        h_ord = h_sub.get("parameter_ordering") if isinstance(h_sub.get("parameter_ordering"), dict) else h_sub.get("physical_ordering")
        if isinstance(h_ord, dict):
            _consume_ord(h_ord, h_lbl)

    ord_code_fail = "PHYSICAL_ORDERING_VIOLATION" in v_hcodes
    ord_v_viols = [
        _rigor_scrub_text(h, allow_holdout=allow_holdout, limit=260)
        for h in v_hfs
        if "PHYSICAL_ORDERING_VIOLATION" in h or _cls_code(h) == "PHYSICAL_ORDERING_VIOLATION"
    ][:8]
    if ord_code_fail and not ord_v_viols:
        ord_v_viols.append("PHYSICAL_ORDERING_VIOLATION reported by verifier (details withheld while sealed)")

    ord_present = bool(ord_constraints or declared_ordering or ord_missing or ord_v_viols or ord_passed_flags or ord_code_fail)
    ord_has_evidence = bool(ord_constraints or (v_present and v_km.get("physical_ordering_constraints_declared") is not None))
    if not ord_present:
        ord_passed: bool | None = None
        ord_status = "missing"
    elif ord_code_fail or ord_v_viols or ord_missing or ord_n_viol_total > 0 or (ord_passed_flags and not all(ord_passed_flags)):
        ord_passed = False
        ord_status = "fail"
    elif ord_has_evidence:
        ord_passed = True
        ord_status = "pass"
    else:
        ord_passed = None
        ord_status = "unverified"

    ordering_block = {
        "present": ord_present,
        "passed": ord_passed,
        "status": ord_status,
        "n_constraints": max(len(ord_constraints), len(declared_ordering)),
        "n_violated": max(ord_n_viol_total, sum(1 for c in ord_constraints if c.get("passed") is False), len(ord_v_viols)),
        "declared_constraints": declared_ordering,
        "missing_parameters": ord_missing,
        "verifier_violations": ord_v_viols,
        "constraints": ord_constraints,
    }

    # ------------------------------------------------------------------
    # 5. Contracted uncertainty sweeps (#533)
    # ------------------------------------------------------------------
    out_dir_rig = app_dir / "output"
    sens_doc: dict[str, Any] = {}
    if allow_holdout and _is_confined_dir(app_dir, out_dir_rig):
        sens_p = _confine_regular_file(out_dir_rig, "sensitivity.json")
        if sens_p is not None:
            sens_doc = _safe_json(sens_p)

    sw_audit_hard: list[str] = []
    sw_audit_met: dict[str, Any] = {}
    _audit_contracted_sweep_variance(
        app_dir,
        sw_audit_hard,
        sw_audit_met,
        cal_doc=cal_safe,
        file_mode="cal",
        sealed_preholdout=(not allow_holdout),
    )
    if allow_holdout:
        _audit_contracted_sweep_variance(
            app_dir,
            sw_audit_hard,
            sw_audit_met,
            sens_doc=sens_doc,
            file_mode="psa",
            sealed_preholdout=False,
        )

    sw_code_fail = "CONTRACTED_SWEEP_ZERO_VARIANCE" in v_hcodes
    sweep_zero_hits = [
        _rigor_scrub_text(h, allow_holdout=allow_holdout, limit=260)
        for h in v_hfs
        if "CONTRACTED_SWEEP_ZERO_VARIANCE" in h or _cls_code(h) == "CONTRACTED_SWEEP_ZERO_VARIANCE"
    ][:8]
    for sh in sw_audit_hard:
        sh_clean = _rigor_scrub_text(sh, allow_holdout=allow_holdout, limit=260)
        if sh_clean and sh_clean not in sweep_zero_hits and len(sweep_zero_hits) < 8:
            sweep_zero_hits.append(sh_clean)
    if sw_code_fail and not sweep_zero_hits:
        sweep_zero_hits.append("CONTRACTED_SWEEP_ZERO_VARIANCE reported by verifier (details withheld while sealed)")

    pos_var_norm: set[str] = {
        re.sub(r"[\s\-]+", "_", str(x).lower())
        for x in _as_list(sw_audit_met.get("_contracted_sweep_pos_var"))
        if str(x).strip()
    }
    # Host-check post_sd on tension_rows for declared sweeps as well
    post_sd_by_norm: dict[str, float] = {}
    for tr in tension_rows:
        nk = re.sub(r"[\s\-]+", "_", tr["name"].lower())
        if tr.get("post_sd") is not None:
            prev_sd = post_sd_by_norm.get(nk)
            post_sd_by_norm[nk] = max(prev_sd, float(tr["post_sd"])) if prev_sd is not None else float(tr["post_sd"])
    sw_verified_pos = 0
    for sw_it in declared_sweeps:
        nk = re.sub(r"[\s\-]+", "_", sw_it["name"].lower())
        if nk in pos_var_norm:
            sw_verified_pos += 1
        elif nk in post_sd_by_norm:
            if post_sd_by_norm[nk] <= 1e-12:
                hit_msg = f"CONTRACTED_SWEEP_ZERO_VARIANCE: {sw_it['name']} has post_sd={post_sd_by_norm[nk]} in calibration.json"
                if hit_msg not in sweep_zero_hits:
                    sweep_zero_hits.append(hit_msg)
            else:
                sw_verified_pos += 1

    s1m = cal_safe.get("stage1_micro") if isinstance(cal_safe.get("stage1_micro"), dict) else {}
    s1_contracted = [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=64) for x in _as_list(s1m.get("contracted_params"))[:16] if x]
    s1_uncontracted = [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=64) for x in _as_list(s1m.get("uncontracted_params"))[:16] if x]
    sw_present = bool(declared_sweeps or sweep_zero_hits or s1_contracted or s1_uncontracted or sw_code_fail)
    sw_has_evidence = bool(
        (declared_sweeps and sw_verified_pos == len(declared_sweeps))
        or (allow_holdout and v_present and active_v.get("stage") == "full" and active_v.get("ok") is True)
        or (not declared_sweeps and (s1_contracted or s1_uncontracted))
    )
    if not sw_present:
        sw_passed: bool | None = None
        sw_status = "missing"
    elif sw_code_fail or sweep_zero_hits:
        sw_passed = False
        sw_status = "fail"
    elif sw_has_evidence:
        sw_passed = True
        sw_status = "pass"
    else:
        sw_passed = None
        sw_status = "unverified"
    sweeps_block = {
        "present": sw_present,
        "passed": sw_passed,
        "status": sw_status,
        "declared": declared_sweeps,
        "zero_variance_hits": sweep_zero_hits,
        "stage1_contracted": s1_contracted,
        "stage1_uncontracted": s1_uncontracted,
    }

    # ------------------------------------------------------------------
    # 6-8. STRICTLY UNLOCKED-ONLY SECTIONS (`allow_holdout=True` ONLY!)
    # ------------------------------------------------------------------
    provenance_block: dict[str, Any] | None = None
    holdout_decomp_block: dict[str, Any] | None = None
    validation_guard_block: dict[str, Any] | None = None
    ho_decomp_status = "sealed"
    val_guard_status = "sealed"

    if allow_holdout:
        # 6. Fixed-vs-calibrated provenance & base_topology_rationale (#532/#533) with verifier schema aliases
        fixed_list: list[dict[str, Any]] = []
        raw_fp = _first_not_none(
            ms_doc.get("fixed_parameters"),
            ms_doc.get("parameter_provenance"),
            ms_doc.get("fixed_parameter_provenance"),
        )
        if isinstance(raw_fp, dict):
            for fk, fv in list(raw_fp.items())[:30]:
                if isinstance(fv, dict):
                    fixed_list.append({
                        "name": str(fk)[:64],
                        "value": _clean_metric_scalar(fv.get("value")),
                        "source": _mask_secrets(str(fv.get("source") or "").strip())[:160],
                        "rationale": _mask_secrets(str(fv.get("rationale") or fv.get("note") or "").strip())[:220],
                    })
                else:
                    fixed_list.append({
                        "name": str(fk)[:64],
                        "value": _clean_metric_scalar(fv),
                        "source": "",
                        "rationale": "",
                    })
        elif isinstance(raw_fp, list):
            for it in raw_fp[:30]:
                if isinstance(it, dict):
                    nm = str(it.get("name") or it.get("parameter") or it.get("id") or "").strip()
                    if not nm:
                        continue
                    fixed_list.append({
                        "name": nm[:64],
                        "value": _clean_metric_scalar(it.get("value")),
                        "source": _mask_secrets(str(it.get("source") or "").strip())[:160],
                        "rationale": _mask_secrets(str(it.get("rationale") or it.get("note") or "").strip())[:220],
                    })
                elif isinstance(it, str) and it.strip():
                    fixed_list.append({"name": it.strip()[:64], "value": None, "source": "", "rationale": ""})
        btr_raw = _first_not_none(
            ms_doc.get("base_topology_rationale"),
            ms_doc.get("topology_rationale"),
            ms_doc.get("compartment_topology_rationale"),
        )
        btr = _mask_secrets(str(btr_raw or "").strip())[:900]
        provenance_block = {
            "present": bool(fixed_list or btr),
            "n_fixed": len(fixed_list),
            "fixed_parameters": fixed_list,
            "base_topology_rationale": btr,
        }

        # 7. Program-conditioned holdout decomposition & post_hoc_achievability (#533/#534)
        out_dir = app_dir / "output"
        ho_p = _confine_regular_file(out_dir, "holdout_eval.json") if _is_confined_dir(app_dir, out_dir) else None
        ho_doc = _safe_json(ho_p) if ho_p is not None else {}

        decomp_src: dict[str, Any] = {}
        for cand_d in (
            ho_doc.get("holdout_decomposition"),
            ho_doc.get("program_conditioned_holdout"),
            ho_doc,
            cal.get("program_conditioned_holdout"),
            cal.get("holdout_decomposition"),
            cal.get("holdout"),
        ):
            if isinstance(cand_d, dict) and (
                "programmatic_shift_error" in cand_d or "structural_dynamics_error" in cand_d
            ):
                decomp_src = cand_d
                break
        p_raw = decomp_src.get("programmatic_shift_error") if decomp_src else ho_doc.get("programmatic_shift_error")
        s_raw = decomp_src.get("structural_dynamics_error") if decomp_src else ho_doc.get("structural_dynamics_error")
        p_val, p_det = _rigor_extract_error_scalar(p_raw)
        s_val, s_det = _rigor_extract_error_scalar(s_raw)
        if not p_det and isinstance(ho_doc.get("programmatic_shift_error_note"), str):
            p_det = _mask_secrets(ho_doc["programmatic_shift_error_note"].strip())[:200]
        prog_cond = bool(
            v_km.get("holdout_program_conditioned_present") is True
            or (p_val is not None and s_val is not None)
        )
        pha_raw = sens_doc.get("post_hoc_achievability")
        if pha_raw is None:
            pha_raw = ho_doc.get("post_hoc_achievability")
        pha_rows: list[dict[str, str]] = []
        if isinstance(pha_raw, dict):
            for pk, pv in list(pha_raw.items())[:16]:
                if isinstance(pv, (dict, list)):
                    txt_v = _mask_secrets(json.dumps(_sanitize_json(pv), ensure_ascii=False))[:200]
                else:
                    txt_v = _mask_secrets(str(pv))[:200]
                pha_rows.append({"key": str(pk)[:64], "value": txt_v})
        elif isinstance(pha_raw, list):
            for idx_p, pv in enumerate(pha_raw[:12]):
                pha_rows.append({"key": f"item_{idx_p + 1}", "value": _mask_secrets(json.dumps(_sanitize_json(pv), ensure_ascii=False) if isinstance(pv, (dict, list)) else str(pv))[:200]})
        elif isinstance(pha_raw, str) and pha_raw.strip():
            pha_rows.append({"key": "summary", "value": _mask_secrets(pha_raw.strip())[:260]})

        struct_falsified = ho_doc.get("structure_falsified") if isinstance(ho_doc.get("structure_falsified"), bool) else None
        ho_present = bool(ho_doc or decomp_src or pha_rows)
        if not ho_present:
            ho_decomp_status = "missing"
        elif struct_falsified is True:
            ho_decomp_status = "falsified"
        elif prog_cond or s_val is not None:
            ho_decomp_status = "pass"
        else:
            ho_decomp_status = "unverified"
        holdout_decomp_block = {
            "present": ho_present,
            "mode": _mask_secrets(str(ho_doc.get("holdout_design_mode") or ho_doc.get("mode") or "").strip())[:160],
            "program_conditioned_present": prog_cond,
            "programmatic_shift_error": p_val,
            "programmatic_shift_error_detail": p_det,
            "structural_dynamics_error": s_val,
            "structural_dynamics_error_detail": s_det,
            "structure_falsified": struct_falsified,
            "interpretation": _mask_secrets(str(ho_doc.get("interpretation") or "").strip())[:480],
            "post_hoc_achievability_present": bool(pha_rows),
            "post_hoc_achievability_summary": pha_rows,
        }

        # 8. Failed-validation headline ICER & withheld-claim honesty guard (#534)
        cr_p = _confine_regular_file(out_dir, "claim_review.json") if _is_confined_dir(app_dir, out_dir) else None
        cr_doc = _safe_json(cr_p) if cr_p is not None else {}
        if not cr_doc and log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink():
            cr_lp = _confine_regular_file(log_dir, "claim_review.json")
            if cr_lp is not None:
                cr_doc = _safe_json(cr_lp)
        ans_p = _confine_regular_file(out_dir, "answer.json") if _is_confined_dir(app_dir, out_dir) else None
        ans_doc = _safe_json(ans_p) if ans_p is not None else {}
        ans_ready = str(ans_doc.get("decision_readiness") or "").strip().lower()
        cr_adm = str(cr_doc.get("study_admission") or "").strip().lower()
        effective_withheld: bool | None = None
        if cr_doc or ans_doc:
            effective_withheld = bool(
                cr_doc.get("all_policy_claims_withheld") is True
                or cr_adm == "block"
                or cr_doc.get("should_hard_block") is True
                or cr_doc.get("calibration_blocked") is True
                or ans_ready in ("blocked_calibration", "withheld", "block")
            )

        honesty_list: list[str] = []
        honesty_codes: list[str] = []
        honesty_err = False
        br_p = _confine_regular_file(out_dir, "publication_brief.md") if _is_confined_dir(app_dir, out_dir) else None
        if br_p is not None:
            try:
                from v3._verifier.policy import check_publication_brief_honesty as _chk_honesty

                raw_hon = _chk_honesty(app_dir)
                honesty_list = [_mask_secrets(str(x))[:280] for x in raw_hon[:12]]
                honesty_codes = sorted({_cls_code(str(x)) for x in raw_hon})
            except Exception as exc:
                honesty_err = True
                honesty_list = [f"Honesty verifier check failed to execute: {_mask_secrets(str(exc))[:180]}"]
        if br_p is None:
            icer_clean: bool | None = None
            breach_clean: bool | None = None
            val_guard_status = "unverified" if cr_doc else "missing"
        elif honesty_err:
            icer_clean = False
            breach_clean = False
            val_guard_status = "error"
        else:
            icer_clean = "FAILED_VALIDATION_HEADLINE_ICER" not in honesty_codes
            breach_clean = "POLICY_RECOMMENDATION_WITHHELD_BREACH" not in honesty_codes
            if not (icer_clean and breach_clean) or honesty_list:
                val_guard_status = "violation"
            else:
                val_guard_status = "clean"
        vg_present = bool(cr_doc or br_p is not None)
        validation_guard_block = {
            "present": vg_present,
            "all_policy_claims_withheld": effective_withheld,
            "study_admission": _mask_secrets(str(cr_doc.get("study_admission") or "").strip())[:64],
            "headline_icer_clean": icer_clean,
            "withheld_breach_clean": breach_clean,
            "honesty_issues": honesty_list,
        }

    # Separate hard failures from warnings (deduplicated per parameter!)
    n_hard_issues = (
        (1 if bi_status == "fail" else 0)
        + (1 if dt_status == "fail" else 0)
        + (1 if ord_status == "fail" else 0)
        + (1 if sw_status == "fail" else 0)
        + (1 if val_guard_status in ("violation", "error") else 0)
    )
    warn_param_union = high_tension_names | mislabeled_pd_names | mod_only_names
    n_warnings = (
        len(warn_param_union)
        + (1 if bi_status == "exempt" else 0)
        + (1 if ho_decomp_status == "falsified" else 0)
        + sum(1 for st in (dt_status, ord_status, sw_status) if st == "unverified")
    )
    n_issues = n_hard_issues + len(high_tension_names | mislabeled_pd_names)
    any_present = bool(
        bi_present
        or burnin_hard_fail
        or dt_present
        or prior_tension_block["present"]
        or ord_present
        or sw_present
        or (provenance_block and provenance_block["present"])
        or (holdout_decomp_block and holdout_decomp_block["present"])
        or (validation_guard_block and validation_guard_block["present"])
    )
    return {
        "present": any_present,
        "allow_holdout": bool(allow_holdout),
        "unlocked_sections_redacted": not allow_holdout,
        "summary": {
            "n_issues": n_issues,
            "n_hard_issues": n_hard_issues,
            "n_warnings": n_warnings,
            "burnin_status": bi_status,
            "dt_halving_status": dt_status,
            "n_tension_high": n_tens_high,
            "n_tension_moderate": n_tens_mod,
            "n_mislabeled_pd": n_mislabeled,
            "ordering_status": ord_status,
            "sweeps_status": sw_status,
            "holdout_decomp_status": ho_decomp_status,
            "validation_guard_status": val_guard_status,
        },
        "burnin": burnin_block,
        "dt_halving": dt_halving_block,
        "prior_tension": prior_tension_block,
        "parameter_ordering": ordering_block,
        "contracted_sweeps": sweeps_block,
        "provenance": provenance_block,
        "holdout_decomposition": holdout_decomp_block,
        "validation_guard": validation_guard_block,
    }


