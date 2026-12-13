"""Calibration fit, panel-strata gates, rolling-origin, holdout, convergence, and step-halving verification."""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

from v3._verifier.common import (
    HOLDOUT_SPLIT_ALIASES,
    _ESS_KEYS,
    _RHAT_KEYS,
    _detect_workspace_v352,
    _load_csv_rows,
    _to_float,
)

_HYP_METRIC_RE = re.compile(
    r"(?:__?h\d+(?:_only)?|__?hyp_?\d+(?:_only)?|__?unconditioned(?:__?free_run)?|__?free_run|__?filtered|__?only)$",
    re.I,
)


def _usable_row(r: dict[str, str]) -> bool:
    obs = _to_float(r.get("observed"))
    mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
    return obs is not None and mod is not None and math.isfinite(obs) and math.isfinite(mod)


def _has_numeric_holdout_struct(ho_obj: Any) -> bool:
    if not isinstance(ho_obj, dict) or not ho_obj:
        return False
    if _to_float(ho_obj.get("observed")) is not None and _to_float(ho_obj.get("modeled") or ho_obj.get("predicted")) is not None:
        return True
    if any(_to_float(ho_obj.get(k)) is not None for k in ("wape", "rmse", "mape", "r2", "log_wis", "n_rows")):
        if _to_float(ho_obj.get("n_rows")) == 0.0:
            return False
        return True
    for v in ho_obj.values():
        if isinstance(v, dict) and _has_numeric_holdout_struct(v):
            return True
        if isinstance(v, list) and any(isinstance(it, dict) and _has_numeric_holdout_struct(it) for it in v[:5]):
            return True
    return False


def _base_stream_name(m_name: str, all_mets: set[str]) -> str:
    cur = m_name
    while True:
        nxt = _HYP_METRIC_RE.sub("", cur)
        if nxt == cur or not nxt:
            return cur
        if nxt in all_mets:
            return nxt
        cur = nxt


def _primary_rows(rlist: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    all_mets = {str(r.get("metric") or "").strip() for r in rlist}
    kept: list[dict[str, str]] = []
    skipped_mets: set[str] = set()
    for r in rlist:
        m_name = str(r.get("metric") or "").strip()
        base_m = _base_stream_name(m_name, all_mets)
        if base_m != m_name and base_m in all_mets:
            skipped_mets.add(m_name)
            continue
        kept.append(r)
    return (kept if kept else rlist), len(skipped_mets)


def _wape(rlist: list[dict[str, str]]) -> float | None:
    num = den = 0.0
    for r in rlist:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        if obs is not None and mod is not None and math.isfinite(obs) and math.isfinite(mod):
            num += abs(mod - obs)
            den += abs(obs)
    return (num / den) if den > 1e-12 else None


def _is_sporadic_zero_median(obs_vals: list[float]) -> bool:
    """Canonical predicate for sporadic zero-median integer-count sub-strata (continuous rates remain gated)."""
    return bool(obs_vals) and statistics.median(obs_vals) == 0.0 and max(obs_vals) >= 2.0


def _audit_rolling_origin(
    ro_primary: list[dict[str, str]],
    ro_wape: float | None,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> list[dict[str, str]]:
    # Rolling-origin out-of-sample collapse audit: prevent retroactive in-sample era-switch fits
    # whose rolling forecasts crash toward zero or fail catastrophically out of sample!
    ro_usable = [r for r in ro_primary if _usable_row(r)]
    if len(ro_usable) >= 4:
        if ro_wape is not None:
            metrics["rolling_origin_wape"] = round(ro_wape, 4)
        nz_ro = [
            (_to_float(r.get("observed")), _to_float(r.get("modeled") if "modeled" in r else r.get("predicted")))
            for r in ro_usable
        ]
        nz_ro_pos = [(o, m) for o, m in nz_ro if o is not None and m is not None and o > 2.0]
        if len(nz_ro_pos) >= 3:
            n_zero_col = sum(1 for o, m in nz_ro_pos if m <= 0.10 * o)
            col_frac = n_zero_col / len(nz_ro_pos)
            metrics["rolling_origin_zero_collapse_frac"] = round(col_frac, 3)
            if col_frac >= 0.40:
                hard.append(
                    f"rolling-origin forecast collapse: {n_zero_col}/{len(nz_ro_pos)} ({100.0*col_frac:.0f}%) "
                    f"non-zero out-of-sample rolling forecasts collapsed to <=10% of observed (rolling WAPE={ro_wape if ro_wape is not None else -1:.3f}); "
                    f"replace retroactive era-switch overfitting with genuine endogenous dynamics"
                )
            elif col_frac >= 0.25:
                warn.append(
                    f"rolling-origin under-prediction collapse on {n_zero_col}/{len(nz_ro_pos)} non-zero fold points"
                )
        ro_strata = {
            str(r.get("stratum") or "").strip()
            for r in ro_usable
            if str(r.get("stratum") or "").strip().lower() not in ("", "national", "all", "total")
        }
        ro_obs_vals = [_to_float(r.get("observed")) for r in ro_usable]
        ro_obs_clean = [v for v in ro_obs_vals if v is not None and math.isfinite(v)]
        ro_obs_mean = statistics.fmean(ro_obs_clean) if ro_obs_clean else 0.0
        ro_obs_cv = (statistics.pstdev(ro_obs_clean) / abs(ro_obs_mean)) if (len(ro_obs_clean) >= 3 and abs(ro_obs_mean) > 1e-12) else 0.0
        is_volatile_ro_panel = (len(ro_strata) >= 4) or (ro_obs_cv >= 1.5)
        if ro_wape is not None:
            if not is_volatile_ro_panel and ro_wape > 0.75:
                hard.append(
                    f"poor rolling-origin out-of-sample calibration: rolling WAPE={ro_wape:.3f} (>0.75 across {len(ro_usable)} rows); "
                    f"model overfits in-sample shocks without out-of-sample predictive skill"
                )
            elif is_volatile_ro_panel and ro_wape > 1.25:
                hard.append(
                    f"catastrophic rolling-origin out-of-sample calibration on high-volatility panel: rolling WAPE={ro_wape:.3f} "
                    f"(>1.25 across {len(ro_usable)} rows, {len(ro_strata)} strata, obs_cv={ro_obs_cv:.2f})"
                )
            elif ro_wape > 0.50:
                warn.append(
                    f"elevated rolling-origin WAPE={ro_wape:.3f} (>0.50 across {len(ro_usable)} rows"
                    + (f", {len(ro_strata)} strata, obs_cv={ro_obs_cv:.2f}; compare against naive persistence baseline" if is_volatile_ro_panel else "")
                    + ")"
                )

    return ro_usable


def _audit_training_streams_and_panels(
    tr_primary: list[dict[str, str]],
    tr_wape: float | None,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> None:
    # In-sample calibration fidelity, amplitude-collapse & gated noise-sponge audit (primary streams)
    tr_by_stream: dict[str, list[tuple[float | None, float, float, float | None, float | None]]] = {}
    for r in tr_primary:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met = str(r.get("metric") or "metric").strip()
        strat = str(r.get("stratum") or "").strip()
        is_sub = bool(strat and strat.lower() not in ("national", "all", "total"))
        key = f"{met}[{strat}]" if is_sub else met
        per = _to_float(r.get("period") or r.get("year"))
        lo = _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower"))
        hi = _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))
        tr_by_stream.setdefault(key, []).append((per, obs, mod, lo, hi))

    # Pre-compute which sub-strata actually participate in aggregate panel gates so we NEVER downgrade
    # individual hard failures unless the stratum is genuinely covered by an aggregate panel gate (>=4 eligible strata).
    panel_eligible_strata: dict[str, set[str]] = {}
    for sk_pre, pts_pre in tr_by_stream.items():
        if not ("[" in sk_pre and sk_pre.endswith("]")):
            continue
        ord_pre = sorted([(p, o, m, lo, hi) for p, o, m, lo, hi in pts_pre if p is not None], key=lambda x: x[0])
        if len(ord_pre) < 5:
            if len(pts_pre) < 5:
                continue
            ord_pre = pts_pre
        obs_pre = [x[1] for x in ord_pre]
        if sum(abs(o) for o in obs_pre) <= 1e-12:
            continue
        if _is_sporadic_zero_median(obs_pre):
            continue
        base_m_pre = sk_pre.split("[", 1)[0]
        panel_eligible_strata.setdefault(base_m_pre, set()).add(sk_pre)

    train_stream_summary: dict[str, dict[str, Any]] = {}
    panel_tallies: dict[str, dict[str, int]] = {}
    for sk, pts in sorted(tr_by_stream.items()):
        ordered = sorted([(p, o, m, lo, hi) for p, o, m, lo, hi in pts if p is not None], key=lambda x: x[0])
        if len(ordered) < 5:
            if len(pts) < 5:
                continue
            ordered = pts
        obs_vals = [x[1] for x in ordered]
        mod_vals = [x[2] for x in ordered]
        den = sum(abs(o) for o in obs_vals)
        if den <= 1e-12:
            continue
        wape_tr = sum(abs(m - o) for o, m in zip(obs_vals, mod_vals)) / den
        mean_o = statistics.fmean(obs_vals)
        mean_m = statistics.fmean(mod_vals)
        obs_cv = (statistics.pstdev(obs_vals) / abs(mean_o)) if abs(mean_o) > 1e-12 else 0.0
        mod_cv = (statistics.pstdev(mod_vals) / abs(mean_m)) if abs(mean_m) > 1e-12 else 0.0
        max_o = max(obs_vals)
        max_m = max(mod_vals)
        peak_ratio = (max_m / max_o) if max_o > 1e-12 else 1.0
        # v3.5.1 Fix: Floor ci_low relative to stream scale AND check relative interval width so near-zero
        # elimination/stochastic intervals (e.g. [0.001, 35] around mean 20) do not blow up hi/lo ratios,
        # while genuine over-inflated noise sponges (e.g. [2, 500] around mean 20) still hard-fail.
        lo_floor = max(1e-6, 0.15 * abs(mean_o))
        hi_min_abs = 3.0 if abs(mean_o) >= 5.0 else 0.1
        pi_ratios = [
            hi / max(lo, lo_floor)
            for _, obs_i, _, lo, hi in ordered
            if lo is not None and hi is not None and hi > lo and hi > max(2.0 * abs(obs_i), hi_min_abs)
        ]
        rel_widths = [
            (hi - lo) / max(abs(obs_i), abs(mean_o), 1e-6)
            for _, obs_i, _, lo, hi in ordered
            if lo is not None and hi is not None and hi > lo
        ]
        med_pi_ratio = statistics.median(pi_ratios) if pi_ratios else None
        med_rel_width = statistics.median(rel_widths) if rel_widths else None
        is_substratum = "[" in sk and sk.endswith("]")
        base_met = sk.split("[", 1)[0] if is_substratum else sk
        eligible_set = panel_eligible_strata.get(base_met) or set()
        is_panel_stratum = is_substratum and (sk in eligible_set) and (len(eligible_set) >= 4)
        is_sporadic_substratum = is_substratum and _is_sporadic_zero_median(obs_vals)
        is_sporadic_panel_substratum = is_sporadic_substratum and (len(eligible_set) >= 4)

        rec: dict[str, Any] = {
            "n": len(ordered),
            "train_wape": round(wape_tr, 3),
            "obs_cv": round(obs_cv, 3),
            "mod_cv": round(mod_cv, 3),
            "peak_ratio": round(peak_ratio, 3),
        }
        if med_pi_ratio is not None:
            rec["median_pi_ratio"] = round(med_pi_ratio, 2)
        if len(ordered) >= 6:
            res_tr = [m - o for o, m in zip(obs_vals, mod_vals)]
            r0, r1 = res_tr[:-1], res_tr[1:]
            sd0 = statistics.pstdev(r0)
            sd1 = statistics.pstdev(r1)
            if sd0 > 1e-12 and sd1 > 1e-12:
                m0, m1 = statistics.fmean(r0), statistics.fmean(r1)
                ac1 = sum((a - m0) * (b - m1) for a, b in zip(r0, r1)) / (len(r0) * sd0 * sd1)
                rec["lag1_resid_autocorr"] = round(ac1, 3)
                if abs(ac1) >= 0.80 and wape_tr > 0.25:
                    warn.append(
                        f"strong systematic residual autocorrelation on '{sk}' (lag-1 r={ac1:.2f}, train WAPE={wape_tr:.3f}); "
                        f"check for missing seasonality, trend drift, or unmodeled feedback"
                    )
        train_stream_summary[sk] = rec

        if is_panel_stratum:
            pt = panel_tallies.setdefault(
                base_met, {"total": 0, "high_wape": 0, "amp_collapse": 0, "noise_sponge": 0}
            )
            pt["total"] += 1
        else:
            pt = None

        # Multi-stratum panels (>=4 sub-strata) emit per-stratum warnings + aggregate panel hard gates
        # (prevents individual exogenous shocks in multi-region/country panels from causing Goodhart loops).
        if wape_tr > 0.75 and len(ordered) >= 8 and obs_cv < 1.20:
            if is_panel_stratum:
                if pt is not None:
                    pt["high_wape"] += 1
                warn.append(
                    f"poor in-sample training fit on panel sub-stratum '{sk}': train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods)"
                )
            elif is_sporadic_panel_substratum:
                warn.append(
                    f"poor in-sample training fit on sporadic zero-median panel sub-stratum '{sk}': "
                    f"train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods)"
                )
            else:
                hard.append(
                    f"poor in-sample training fit on '{sk}': train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods); "
                    f"diagnose and fix model dynamics, observation scaling, or historical shocks before policy runs"
                )
        elif wape_tr > 0.45:
            warn.append(
                f"elevated in-sample training WAPE on '{sk}': train WAPE={wape_tr:.3f} (>0.45 across {len(ordered)} periods, obs_cv={obs_cv:.2f})"
            )
        if obs_cv > 0.40 and (mod_cv / max(obs_cv, 1e-9) < 0.25 or peak_ratio < 0.35):
            if is_sporadic_substratum:
                warn.append(
                    f"low-amplitude fit on sporadic zero-median sub-stratum '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f}, peak_ratio={peak_ratio:.2f}"
                )
            elif is_panel_stratum:
                if pt is not None:
                    pt["amp_collapse"] += 1
                warn.append(
                    f"low-amplitude fit on panel sub-stratum '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f} (ratio={mod_cv/max(obs_cv,1e-9):.2f}), "
                    f"peak_ratio={peak_ratio:.2f}"
                )
            else:
                hard.append(
                    f"flat-line / amplitude-collapse fit on volatile training series '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f} (ratio={mod_cv/max(obs_cv,1e-9):.2f}), "
                    f"peak_ratio={peak_ratio:.2f} (max_mod={max_m:.4g} vs max_obs={max_o:.4g})"
                )
        if med_pi_ratio is not None and med_pi_ratio > 12.0 and (med_rel_width is None or med_rel_width > 4.0):
            if is_panel_stratum:
                if pt is not None and wape_tr > 0.50:
                    pt["noise_sponge"] += 1
                warn.append(
                    f"wide predictive interval on panel sub-stratum '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
            elif is_sporadic_panel_substratum:
                warn.append(
                    f"wide predictive interval on sporadic zero-median panel sub-stratum '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
            elif (wape_tr > 0.35 or obs_cv < 0.80) and wape_tr > 0.25:
                hard.append(
                    f"over-inflated predictive noise band on '{sk}': median 95% PI width ratio (ci_high/ci_low) = "
                    f"{med_pi_ratio:.1f}x (>12x, train WAPE={wape_tr:.3f})"
                )
            else:
                warn.append(
                    f"wide predictive noise band on '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
    for base_met, pt in sorted(panel_tallies.items()):
        n_tot = pt["total"]
        if n_tot < 4:
            continue
        if pt["amp_collapse"] / n_tot >= 0.60:
            hard.append(
                f"panel-wide amplitude collapse on '{base_met}': {pt['amp_collapse']}/{n_tot} "
                f"({100.0 * pt['amp_collapse'] / n_tot:.0f}% >= 60%) non-sporadic sub-strata collapsed flat; "
                f"diagnose core mechanistic variability rather than per-stratum mean smoothing"
            )
        if pt["noise_sponge"] / n_tot >= 0.60:
            hard.append(
                f"panel-wide over-inflated predictive noise sponge on '{base_met}': {pt['noise_sponge']}/{n_tot} "
                f"({100.0 * pt['noise_sponge'] / n_tot:.0f}% >= 60%) sub-strata have 95% PI ratio >12x with train WAPE >0.50"
            )
        if pt["high_wape"] / n_tot >= 0.60:
            hard.append(
                f"panel-wide poor training fit on '{base_met}': {pt['high_wape']}/{n_tot} "
                f"({100.0 * pt['high_wape'] / n_tot:.0f}% >= 60%) sub-strata exceed train WAPE 0.75"
            )
    if tr_wape is not None and tr_wape > 0.65:
        hard.append(
            f"poor pooled primary training fit: pooled train WAPE={tr_wape:.3f} (>0.65); "
            f"diagnose and fix core model dynamics or observation scaling before policy runs"
        )
    if train_stream_summary:
        metrics["train_stream_summary"] = train_stream_summary
        ac_vals = [abs(v["lag1_resid_autocorr"]) for v in train_stream_summary.values() if "lag1_resid_autocorr" in v]
        if ac_vals:
            metrics["train_max_abs_lag1_autocorr"] = round(max(ac_vals), 3)



def _audit_holdout_streams(
    ho_primary: list[dict[str, str]],
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> None:
    # Per-stream holdout bias & trend-reversal audit (primary streams)
    by_stream: dict[str, list[tuple[float | None, float, float]]] = {}
    for r in ho_primary:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met = str(r.get("metric") or "metric").strip()
        strat = str(r.get("stratum") or "").strip()
        key = f"{met}[{strat}]" if strat and strat.lower() not in ("national", "all", "total") else met
        per = _to_float(r.get("period") or r.get("year"))
        by_stream.setdefault(key, []).append((per, obs, mod))

    stream_summary: dict[str, dict[str, Any]] = {}
    severe_streams: list[str] = []
    trend_reversals: list[str] = []
    for sk, pts in sorted(by_stream.items()):
        den = sum(abs(o) for _, o, _ in pts)
        if den <= 1e-12:
            continue
        wape_s = sum(abs(m - o) for _, o, m in pts) / den
        rel_errs = [(m - o) / abs(o) for _, o, m in pts if abs(o) > 1e-12]
        bias_s = sum(rel_errs) / len(rel_errs) if rel_errs else 0.0
        entry: dict[str, Any] = {"n": len(pts), "wape": round(wape_s, 3), "bias": round(bias_s, 3)}
        ordered = sorted([(p, o, m) for p, o, m in pts if p is not None], key=lambda x: x[0])
        if len(ordered) >= 3 and abs(ordered[0][1]) > 1e-12 and abs(ordered[0][2]) > 1e-12:
            obs_chg = (ordered[-1][1] - ordered[0][1]) / abs(ordered[0][1])
            mod_chg = (ordered[-1][2] - ordered[0][2]) / abs(ordered[0][2])
            entry["obs_chg"] = round(obs_chg, 3)
            entry["mod_chg"] = round(mod_chg, 3)
            if (obs_chg > 0.05 and mod_chg < -0.05) or (obs_chg < -0.05 and mod_chg > 0.05):
                entry["trend_reversed"] = True
                trend_reversals.append(f"{sk} (obs {obs_chg:+.1%} vs mod {mod_chg:+.1%})")
        stream_summary[sk] = entry
        if abs(bias_s) > 0.35 and wape_s > 0.35:
            severe_streams.append(f"{sk} (bias={bias_s:+.1%}, WAPE={wape_s:.1%})")
        elif abs(bias_s) > 0.15:
            warn.append(f"holdout stream bias >15%: {sk} (bias={bias_s:+.1%}, WAPE={wape_s:.1%})")

    if stream_summary:
        metrics["holdout_stream_summary"] = stream_summary
    if trend_reversals:
        warn.append(f"holdout trend reversal on {len(trend_reversals)} stream(s): {'; '.join(trend_reversals[:4])}")
    if severe_streams:
        warn.append(f"severe holdout stream bias (>35%) on {len(severe_streams)} stream(s): {'; '.join(severe_streams[:4])}")

    ho_cov_tot = ho_cov_in = 0
    for r in ho_primary:
        obs = _to_float(r.get("observed"))
        lo = _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower"))
        hi = _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))
        if obs is not None and lo is not None and hi is not None:
            ho_cov_tot += 1
            if lo - 1e-9 <= obs <= hi + 1e-9:
                ho_cov_in += 1
    if ho_cov_tot > 0:
        metrics["holdout_ci_coverage"] = f"{ho_cov_in}/{ho_cov_tot}"
        metrics["holdout_ci_coverage_pct"] = round(100.0 * ho_cov_in / ho_cov_tot, 2)



def _parse_strict_bool(val: Any) -> tuple[bool | None, bool]:
    """Parse boolean strictly; return `(parsed_bool_or_none, is_malformed)`.

    Accepts actual bools and explicit string literals ('true'/'false'/'yes'/'no'/'1'/'0');
    flags other non-None types/strings so quoted 'false' cannot silently pass!
    """
    if val is None:
        return None, False
    if isinstance(val, bool):
        return val, False
    if isinstance(val, str):
        sl = val.strip().lower()
        if sl in ("true", "yes", "1"):
            return True, False
        if sl in ("false", "no", "0"):
            return False, False
        return None, True
    return None, True


def _parse_nonneg_int(val: Any, field: str, hard: list[str]) -> int | None:
    """Strictly parse a finite nonnegative integer from JSON metadata (never crashes on 'Infinity' or truncates floats)."""
    if val is None:
        return None
    if isinstance(val, bool):
        hard.append(f"invalid ensemble_stacking count '{field}': boolean {val!r} is not a valid count")
        return None
    if isinstance(val, int):
        if val < 0:
            hard.append(f"invalid ensemble_stacking count '{field}': negative value {val}")
            return None
        return val
    try:
        fv = float(val)
    except (TypeError, ValueError):
        hard.append(f"invalid ensemble_stacking count '{field}': non-numeric value {val!r}")
        return None
    if not math.isfinite(fv) or fv < 0.0 or fv != math.trunc(fv):
        hard.append(f"invalid ensemble_stacking count '{field}': must be a finite nonnegative integer, got {val!r}")
        return None
    return int(fv)


def _audit_posterior_convergence(
    cal_doc: dict[str, Any],
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    stage: str,
    is_deep: bool = False,
) -> dict[str, float]:
    if cal_doc.get("degenerate") is True:
        hard.append("calibration.json reports degenerate=True (zero posterior mass)")

    # v3.5.2 Complete Multi-Hypothesis Convergence Scanner (fixes v3.5.1 first-match bug that hid H2 R-hat!)
    est_early = cal_doc.get("ensemble_stacking") if isinstance(cal_doc.get("ensemble_stacking"), dict) else {}
    w_map_raw = est_early.get("weights") if isinstance(est_early.get("weights"), dict) else {}
    w_map_norm = {str(k).lower(): float(v) for k, v in w_map_raw.items() if _to_float(v) is not None}

    def _is_legit_disqualified(key_l: str, sub: dict[str, Any]) -> bool:
        # Always check active stacking weight FIRST so an active hypothesis cannot bypass convergence via status='excluded'!
        has_active_weight = bool(w_map_norm and key_l in w_map_norm and w_map_norm[key_l] > 1e-6)
        if has_active_weight:
            return False
        if sub.get("discarded") is True or str(sub.get("status") or "").strip().lower() in ("discarded", "warmup", "excluded"):
            return True
        if sub.get("disqualified") is True:
            if sub.get("disqualified_after_unlock") is True:
                return False
            if w_map_norm and not any(wk != key_l and wv > 0.05 for wk, wv in w_map_norm.items()):
                return False
            return True
        if w_map_norm and key_l in w_map_norm and w_map_norm[key_l] <= 1e-6:
            if any(wk != key_l and wv > 0.05 for wk, wv in w_map_norm.items()):
                return True
        return False

    # Detect inference method (analytic/quadrature/deterministic exempt from chain R-hat)
    sampler_obj = cal_doc.get("sampler") if isinstance(cal_doc.get("sampler"), dict) else {}
    sampler_meth = str(
        sampler_obj.get("method") or cal_doc.get("inference_method") or cal_doc.get("method") or ""
    ).strip().lower()
    rhat_exempt = any(tok in sampler_meth for tok in ("analytic", "quadrature", "deterministic", "exact_grid"))
    is_mcmc = any(tok in sampler_meth for tok in ("mcmc", "nuts", "hmc", "metropolis", "gibbs", "emcee"))

    ess_entries: list[tuple[str, float | None, bool]] = []   # (path, val, is_minor_weight)
    rhat_entries: list[tuple[str, float | None, bool]] = []
    pk_entries: list[tuple[str, float | None]] = []

    def _scan_conv(obj: Any, path: str = "", in_fold: bool = False, minor_w: bool = False) -> None:
        if isinstance(obj, dict):
            leaf_l = path.split(".")[-1].lower() if path else ""
            active_here = bool(w_map_norm and leaf_l in w_map_norm and w_map_norm[leaf_l] > 1e-6)
            if not active_here:
                if in_fold and (obj.get("excluded") is True or str(obj.get("status") or "").lower() == "excluded"):
                    return
                if obj.get("discarded") is True or str(obj.get("status") or "").strip().lower() in ("discarded", "warmup"):
                    return
            lbl_sw = obj.get("label_switching_handled") is True
            id_rh = _to_float(obj.get("identified_rhat_max") or obj.get("summary_rhat_max"))
            if lbl_sw and id_rh is not None:
                rhat_entries.append((f"{path}.identified_rhat_max".lstrip("."), id_rh, minor_w))
            for k, v in obj.items():
                kl = str(k).lower()
                cur_p = f"{path}.{k}".lstrip(".")
                # Skip SMC tempering 'stages' (legitimately low intermediate ESS) & non-convergence metadata,
                # AND skip 'pilot' UNLESS it holds a named hypothesis (e.g. H2) not explicitly discarded!
                if kl in ("compute_telemetry", "stages", "priors", "fixed_parameters", "benchmark_replay", "external_benchmarks"):
                    continue
                if kl == "pilot" and isinstance(v, dict):
                    has_named_hyp = any(
                        re.fullmatch(r"h\d+|hyp_?\d+", str(pk_k), re.I) or str(pk_k).lower() in w_map_norm
                        for pk_k in v.keys()
                    )
                    if not has_named_hyp:
                        continue
                if isinstance(v, dict) and _is_legit_disqualified(kl, v):
                    continue
                child_minor = minor_w or (kl in w_map_norm and 0.0 < w_map_norm[kl] <= 0.05)
                child_fold = in_fold or ("fold" in kl or "rolling" in kl)
                if not child_fold:
                    if kl in _ESS_KEYS:
                        raw_v = v
                        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
                            ess_entries.append((cur_p, float(raw_v), child_minor))
                        else:
                            ess_entries.append((cur_p, _to_float(raw_v), child_minor))
                        continue
                    if kl in _RHAT_KEYS and not (lbl_sw and id_rh is not None):
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            rhat_entries.append((cur_p, float(v), child_minor))
                        else:
                            rhat_entries.append((cur_p, _to_float(v), child_minor))
                        continue
                    if kl == "rhat_by_param" and isinstance(v, dict) and not (lbl_sw and id_rh is not None):
                        for pk_n, pv in v.items():
                            fv = float(pv) if isinstance(pv, (int, float)) and not isinstance(pv, bool) else _to_float(pv)
                            rhat_entries.append((f"{cur_p}.{pk_n}", fv, child_minor))
                        continue
                    if kl in ("pareto_k", "pareto_k_max"):
                        fv = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else _to_float(v)
                        pk_entries.append((cur_p, fv))
                        continue
                if isinstance(v, dict):
                    if kl == "parameters" and not any(rk in v for rk in _RHAT_KEYS):
                        continue
                    _scan_conv(v, cur_p, child_fold, child_minor)
                elif isinstance(v, list) and child_fold is False:
                    for idx, it in enumerate(v[:30]):
                        if isinstance(it, dict):
                            _scan_conv(it, f"{cur_p}[{idx}]", child_fold, child_minor)

    _scan_conv(cal_doc)

    # Evaluate active posterior ESS (take min across active hypotheses)
    active_ess = [(p, v) for p, v, mw in ess_entries if not mw]
    minor_ess = [(p, v) for p, v, mw in ess_entries if mw]
    if not ess_entries:
        hard.append("calibration.json missing finite posterior ESS ('ess')")
    else:
        bad_nan_ess = [p for p, v in active_ess if v is None or not math.isfinite(v)]
        finite_active_ess = [(p, float(v)) for p, v in active_ess if v is not None and math.isfinite(v)]
        if bad_nan_ess:
            hard.append(f"calibration.json reports non-finite/malformed posterior ESS at {', '.join(bad_nan_ess[:3])}")
        elif finite_active_ess:
            min_p, min_e = min(finite_active_ess, key=lambda x: x[1])
            metrics["posterior_ess"] = min_e
            metrics["posterior_ess_min_path"] = min_p
            if min_e < 200:
                hard.append(f"low posterior ESS={min_e:.1f} (<200) at {min_p}; increase sampling budget or improve proposal")
            elif stage == "cal":
                # v3.6 P0-2: Host-owned deep-mode ESS floor (independent of builder-authored metadata!)
                # Hard floor in deep mode = 500.0; higher declared target (e.g. 1000.0) reported explicitly.
                samp_blk = cal_doc.get("sampler") if isinstance(cal_doc.get("sampler"), dict) else {}
                decl_target = _to_float(samp_blk.get("deep_mode_ess_target"))
                decl_met, decl_met_bad = _parse_strict_bool(samp_blk.get("deep_mode_ess_target_met"))
                if decl_met_bad:
                    hard.append(
                        f"malformed sampler.deep_mode_ess_target_met={samp_blk.get('deep_mode_ess_target_met')!r}; expected boolean"
                    )
                deep_active = bool(is_deep or decl_met is False or (decl_target is not None and decl_target >= 500.0))
                if deep_active:
                    hard_floor = 500.0
                    target_val = float(decl_target) if (decl_target is not None and decl_target >= hard_floor) else 1000.0
                    metrics["deep_ess_hard_floor"] = hard_floor
                    metrics["deep_ess_target"] = target_val
                    if min_e < hard_floor:
                        metrics["deep_ess_status"] = "below_hard_floor"
                        hard.append(
                            f"low deep-mode posterior ESS={min_e:.1f} (<{hard_floor:.0f} Stage-2a hard floor; target="
                            f"{target_val:.0f}) at {min_p}; increase sampling budget or tune proposal before Stage 2a.5"
                        )
                    elif min_e < target_val or decl_met is False:
                        metrics["deep_ess_status"] = "above_floor_below_target"
                        warn.append(
                            f"deep-mode posterior ESS={min_e:.1f} cleared hard floor ({hard_floor:.0f}) but missed target "
                            f"({target_val:.0f}) at {min_p}"
                        )
                    else:
                        metrics["deep_ess_status"] = "target_met"
        elif minor_ess:
            fin_m = [(p, float(v)) for p, v in minor_ess if v is not None and math.isfinite(v)]
            if fin_m:
                metrics["posterior_ess"] = min(v for _, v in fin_m)
        for mp, mv in minor_ess:
            if mv is not None and math.isfinite(mv) and mv < 200:
                warn.append(f"low posterior ESS={mv:.1f} (<200) on minor-weight hypothesis ({mp})")

    # v3.6 P0-2 / P1-2: Strictly validate explicit Stage-2a status fields (rejecting string 'false' loopholes
    # while tagging status-only readiness flags separately from global technical/convergence failures).
    if stage == "cal":
        cal_status_s = str(cal_doc.get("calibration_status") or cal_doc.get("status") or "").strip().lower()
        if cal_status_s in ("failed", "invalid", "blocked", "unconverged", "degenerate"):
            hard.append(
                f"calibration.json calibration_status explicitly reports '{cal_status_s}'; "
                f"resolve Stage-2a calibration failure before Stage 2a.5"
            )
        s2a_st = cal_doc.get("stage2a_status") if isinstance(cal_doc.get("stage2a_status"), dict) else {}
        rdy_v, rdy_bad = _parse_strict_bool(s2a_st.get("ready_for_policy_runs"))
        acc_v, acc_bad = _parse_strict_bool(s2a_st.get("acceptance_gates_cleared"))
        if rdy_bad or acc_bad:
            hard.append(
                "calibration.json stage2a_status has malformed non-boolean ready_for_policy_runs/acceptance_gates_cleared"
            )
        elif rdy_v is False or acc_v is False:
            hard.append(
                "calibration.json stage2a_status explicitly reports ready_for_policy_runs=False / acceptance_gates_cleared=False; "
                "resolve remaining Stage-2a convergence/fit gates before cross-family Stage 2a.5 review"
            )

    # Evaluate active posterior R-hat (take MAX across ALL active hypotheses — fixes v3.5.1 first-match bug!)
    if not rhat_exempt:
        active_rh = [(p, v) for p, v, mw in rhat_entries if not mw]
        if active_rh:
            bad_nan_rh = [p for p, v in active_rh if v is None or not math.isfinite(v)]
            fin_rh = [(p, float(v)) for p, v in active_rh if v is not None and math.isfinite(v)]
            if bad_nan_rh:
                hard.append(f"calibration.json reports non-finite R-hat at {', '.join(bad_nan_rh[:3])}")
            if fin_rh:
                max_p, max_r = max(fin_rh, key=lambda x: x[1])
                metrics["posterior_rhat"] = max_r
                metrics["posterior_rhat_max_path"] = max_p
                rhat_hard_thr = 1.20
                if max_r > rhat_hard_thr:
                    hard.append(
                        f"non-converged posterior chains: max R-hat={max_r:.4f} (>{rhat_hard_thr:.2f}) at {max_p}; "
                        f"fix sampler convergence or proposal geometry"
                    )
                elif max_r > 1.05:
                    metrics["posterior_rhat_borderline"] = True
                    warn.append(
                        f"borderline posterior chain R-hat={max_r:.4f} (>1.05, <={rhat_hard_thr:.2f}) at {max_p}; "
                        f"disclose moderate mixing caveat in Credibility Scope"
                    )
        elif is_mcmc:
            warn.append(f"MCMC sampler ('{sampler_meth}') reported no R-hat/PSRF diagnostic in calibration.json")

    fin_pk = [(p, float(v)) for p, v in pk_entries if v is not None and math.isfinite(v)]
    if fin_pk:
        pk_p, pk_v = max(fin_pk, key=lambda x: x[1])
        metrics["posterior_pareto_k"] = pk_v
        if pk_v > 1.0:
            hard.append(f"unreliable importance sampling tail: pareto_k={pk_v:.3f} (>1.0) at {pk_p}")
        elif pk_v > 0.7:
            warn.append(f"elevated importance-sampling pareto_k={pk_v:.3f} (>0.7) at {pk_p}")

    return w_map_norm


def _audit_step_halving(
    cal_doc: dict[str, Any],
    app_dir: Path,
    w_map_norm: dict[str, float],
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> None:
    # v3.5.2 Host-Recomputed Numerical Discretization / Step-Halving Integrity Check
    num_block = (
        cal_doc.get("numerical_integrity")
        or cal_doc.get("step_halving")
        or cal_doc.get("numerics")
    )
    s2a_st = cal_doc.get("stage2a_status") if isinstance(cal_doc.get("stage2a_status"), dict) else {}
    for sk_n, sv_n in s2a_st.items():
        if "numerical_gate_pass" in str(sk_n).lower():
            if sv_n is False:
                hard.append(f"calibration.json reports failed numerical step-halving gate ({sk_n}=False)")
            elif isinstance(sv_n, dict):
                failed_hyps = [
                    hk for hk, hv in sv_n.items()
                    if hv is False and not (w_map_norm and w_map_norm.get(str(hk).lower(), 1.0) <= 1e-6)
                ]
                if failed_hyps:
                    hard.append(
                        f"calibration.json reports failed numerical step-halving gate ({sk_n}) on {', '.join(failed_hyps)}"
                    )
    if isinstance(num_block, dict):
        td_mode = str(num_block.get("time_discretization") or "fixed_dt").strip().lower()
        exempt_td = td_mode in ("structural", "exact_discrete") or (td_mode == "adaptive" and num_block.get("applicable") is False)
        if not exempt_td:
            if num_block.get("passed") is False:
                hard.append("calibration.json numerical_integrity step-halving gate reported passed=False")
            vb_map = num_block.get("values_base")
            vh_map = num_block.get("values_half")
            if isinstance(vb_map, dict) and isinstance(vh_map, dict) and (vb_map or vh_map):
                common_step_keys = sorted(set(vb_map) & set(vh_map))
                if not common_step_keys:
                    hard.append(
                        "invalid step-halving numerical_integrity: values_base and values_half share 0 overlapping metric keys"
                    )
                dt_b = _to_float(num_block.get("dt_base"))
                dt_h = _to_float(num_block.get("dt_half"))
                if dt_b is None or dt_h is None or not (math.isfinite(dt_b) and math.isfinite(dt_h) and dt_b > 0 and dt_h > 0):
                    if "dt_base" in num_block or "dt_half" in num_block:
                        hard.append(
                            f"invalid step-halving discretization: non-positive or non-finite dt_base={dt_b!r}, dt_half={dt_h!r}"
                        )
                else:
                    ratio_dt = dt_h / dt_b
                    if td_mode == "fixed_dt" and not (0.45 <= ratio_dt <= 0.55):
                        hard.append(
                            f"invalid step-halving discretization: dt_half/dt_base={ratio_dt:.3f} (expected ~0.50)"
                        )
                    elif td_mode == "adaptive" and ratio_dt >= 0.90:
                        hard.append(
                            f"invalid adaptive solver tolerance check: dt_half/dt_base={ratio_dt:.3f} (expected strictly tighter tolerance)"
                        )
                raw_rtol = _to_float(num_block.get("rtol"))
                raw_atol = _to_float(num_block.get("atol"))
                if (raw_rtol is not None and (not math.isfinite(raw_rtol) or raw_rtol < 0)) or (
                    raw_atol is not None and (not math.isfinite(raw_atol) or raw_atol < 0 or raw_atol > 1.0)
                ):
                    hard.append(
                        f"invalid step-halving numerical_integrity tolerances: rtol={raw_rtol!r}, atol={raw_atol!r} (must be finite and bounded)"
                    )
                rtol_n = min(raw_rtol, 0.10) if (raw_rtol is not None and math.isfinite(raw_rtol) and raw_rtol >= 0) else 0.10
                atol_n = min(raw_atol, 1.0) if (raw_atol is not None and math.isfinite(raw_atol) and raw_atol >= 0) else 1e-6
                d_margin = _to_float(num_block.get("decision_margin"))
                mcse_map = num_block.get("mcse_by_metric") if isinstance(num_block.get("mcse_by_metric"), dict) else {}
                bad_step: list[str] = []
                recomp_max = 0.0
                for mk in common_step_keys:
                    v0 = _to_float(vb_map[mk])
                    v1 = _to_float(vh_map[mk])
                    if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
                        bad_step.append(f"{mk}=non-finite")
                        continue
                    adiff = abs(v1 - v0)
                    scale = max(abs(v0), abs(v1))
                    rdiff = (adiff / scale) if scale > atol_n else 0.0
                    recomp_max = max(recomp_max, rdiff)
                    mcse_k = max(0.0, _to_float(mcse_map.get(mk)) or 0.0)
                    if not math.isfinite(mcse_k):
                        mcse_k = 0.0
                    ok_k = adiff <= (atol_n + rtol_n * scale + 3.0 * mcse_k)
                    if not ok_k and d_margin is not None and math.isfinite(d_margin) and abs(d_margin) > atol_n:
                        if (adiff / abs(d_margin)) <= 0.20:
                            ok_k = True
                    if not ok_k:
                        bad_step.append(f"{mk} (rel={rdiff:.1%})")
                metrics["step_halving_recomputed_max_rel_diff"] = round(recomp_max, 4)
                if bad_step:
                    hard.append(
                        f"step-halving numerical discretization non-convergence (host-recomputed): {'; '.join(bad_step[:4])}"
                    )
    elif _detect_workspace_v352(app_dir):
        warn.append("calibration.json missing 'numerical_integrity' step-halving/discretization record")



def _audit_identifiability_and_saturation(
    cal_doc: dict[str, Any],
    app_dir: Path,
    tr_primary: list[dict[str, str]],
    tr_usable: list[dict[str, str]],
    ro_usable: list[dict[str, str]],
    tr_wape: float | None,
    ro_wape: float | None,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> None:
    # v3.5.2 Ratio-Based Anti-Saturation Gate (catches df~n memorizers & 2.1% smoothing dodgers cleanly!)
    ident = cal_doc.get("identifiability")
    if isinstance(ident, dict):
        params_dict = ident.get("parameters") if isinstance(ident.get("parameters"), dict) else {}
        n_free_host = len(params_dict) if params_dict else ident.get("n_free_params")
        n_free = ident.get("n_free_params")
        n_obs = ident.get("n_train_obs")
        opp = ident.get("obs_per_param")
        if isinstance(n_obs, (int, float)) and isinstance(n_free_host, int) and n_free_host > 0:
            opp = round(float(n_obs) / n_free_host, 2)
        frac_pd = ident.get("fraction_prior_dominated")
        pd_list = ident.get("prior_dominated_params") or []
        b_hits = ident.get("boundary_hits") or []
        metrics["identifiability"] = {
            "n_free_params": n_free,
            "n_free_params_host_counted": n_free_host,
            "n_train_obs": n_obs,
            "obs_per_param": opp,
            "n_data_constrained": ident.get("n_data_constrained"),
            "n_prior_dominated": ident.get("n_prior_dominated"),
            "fraction_prior_dominated": frac_pd,
            "prior_dominated_params": pd_list[:10],
            "boundary_hits": b_hits[:6],
        }
        if isinstance(opp, (int, float)) and opp < 1.5:
            warn.append(
                f"under-determined calibration: only {n_obs} training obs for {n_free_host} free params (obs_per_param={opp:.2f} < 1.5)"
            )
        if isinstance(frac_pd, (int, float)) and frac_pd > 0.40 and pd_list:
            warn.append(
                f"{100.0 * frac_pd:.0f}% of calibrated parameters are prior-dominated (<20% variance contraction): "
                f"{', '.join(str(x) for x in pd_list[:6])}"
            )
        severe_b_hits: list[str] = []

        def _scan_b_hits(obj: Any) -> None:
            if isinstance(obj, dict):
                bm = _to_float(obj.get("boundary_mass"))
                if bm is not None and bm >= 0.80:
                    severe_b_hits.append(f"{obj.get('name', 'param')} ({bm:.0%} pinned)")
                for k, v in obj.items():
                    if k == "boundary_hits" and isinstance(v, list):
                        for bh in v:
                            m_pct = re.search(r"(\d+(?:\.\d+)?)%", str(bh))
                            if m_pct and float(m_pct.group(1)) >= 80.0:
                                severe_b_hits.append(str(bh))
                    elif isinstance(v, dict):
                        bm2 = _to_float(v.get("boundary_mass"))
                        if bm2 is not None and bm2 >= 0.80:
                            severe_b_hits.append(f"{k} ({bm2:.0%} pinned)")
                        else:
                            _scan_b_hits(v)

        _scan_b_hits(ident)
        severe_b_hits = list(dict.fromkeys(severe_b_hits))
        if severe_b_hits:
            hard.append(
                f"severe posterior wall-pinning (>=80% mass at prior bound) on {', '.join(severe_b_hits[:4])}"
            )
        elif b_hits:
            warn.append(f"posterior boundary crowding on parameter(s): {', '.join(str(x) for x in b_hits[:5])}")
    else:
        hard.append(
            "calibration.json missing 'identifiability' block; use v3.lib.calib.identifiability_report(...) "
            "to audit data-constrained vs prior-dominated parameters"
        )

    # Ratio-based anti-saturation check (only when >=10 train rows & rolling-origin present on non-tiny streams!)
    if (
        len(tr_usable) >= 10
        and len(ro_usable) >= 4
        and tr_wape is not None
        and ro_wape is not None
        and tr_wape < 0.05
        and ro_wape > 0.35
        and tr_wape < 0.25 * ro_wape
    ):
        tr_obs_vals = [_to_float(r.get("observed")) for r in tr_primary]
        tr_obs_fin = [abs(x) for x in tr_obs_vals if x is not None and math.isfinite(x)]
        if tr_obs_fin and statistics.fmean(tr_obs_fin) >= 1e-3:
            hard.append(
                f"in-sample saturation detected: train WAPE={tr_wape:.4f} (<0.05 and <0.25x rolling WAPE={ro_wape:.3f}); "
                f"replace saturated per-observation latent intensities with a jointly calibrated mechanistic engine"
            )

    # Advisory self-reported coupling_audit check (explicit False -> HARD; missing without host probe -> WARN)
    ca = cal_doc.get("coupling_audit")
    if isinstance(ca, dict):
        if ca.get("same_engine_verified") is False:
            hard.append("calibration.json coupling_audit reports same_engine_verified=False")
        if (
            ca.get("historical_intervention_present") is True
            and ca.get("expected_effect_within_window", True) is not False
            and ca.get("counterfactual_direction_ok") is False
        ):
            hard.append("calibration.json coupling_audit reports counterfactual_direction_ok=False")
    elif _detect_workspace_v352(app_dir) and "host_coupling_probe" not in metrics:
        warn.append(
            "no host-callable v3_coupling_probe() or coupling_audit block found; add v3_coupling_probe(data_dir) for verified engine coupling"
        )



def _audit_ensemble_stacking(
    cal_doc: dict[str, Any],
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    stage: str = "full",
) -> None:
    # 1. Always audit rolling-origin per-fold R-hat even when ensemble_stacking is absent,
    # while honoring explicitly excluded/degenerate fold markers so excluded folds are governed
    # by the usable-fold-fraction check rather than double-penalized.
    ro_blk = cal_doc.get("rolling_origin") if isinstance(cal_doc.get("rolling_origin"), dict) else {}
    excl_folds_raw = ro_blk.get("excluded_folds")
    excl_fold_idxs: set[int] = set()
    excl_fold_names: set[str] = set()
    if isinstance(excl_folds_raw, list):
        for ef in excl_folds_raw:
            if isinstance(ef, int) and not isinstance(ef, bool):
                excl_fold_idxs.add(ef)
            elif ef is not None:
                excl_fold_names.add(str(ef).strip().lower())

    fold_rhat_map = ro_blk.get("fold_rhat_max") if isinstance(ro_blk.get("fold_rhat_max"), dict) else {}
    max_fold_rhat: float | None = None
    max_fold_rhat_hyp: str | None = None
    nonfinite_fold_rhat: list[str] = []

    def _record_fold_rhat(lbl: str, raw_val: Any) -> None:
        nonlocal max_fold_rhat, max_fold_rhat_hyp
        if raw_val is None:
            return
        if isinstance(raw_val, dict):
            if raw_val.get("excluded") is True or raw_val.get("degenerate") is True or str(raw_val.get("status") or "").lower() in ("excluded", "degenerate"):
                return
            raw_val = raw_val.get("rhat_max") if "rhat_max" in raw_val else raw_val.get("rhat")
            if raw_val is None:
                return
        fnum = _to_float(raw_val)
        if fnum is None or not math.isfinite(fnum):
            nonfinite_fold_rhat.append(lbl)
            return
        if max_fold_rhat is None or fnum > max_fold_rhat:
            max_fold_rhat = fnum
            max_fold_rhat_hyp = lbl

    for fk, fvals in fold_rhat_map.items():
        if str(fk).strip().lower() in excl_fold_names:
            continue
        if isinstance(fvals, list):
            for idx, fv in enumerate(fvals):
                if idx in excl_fold_idxs or str(idx) in excl_fold_names:
                    continue
                _record_fold_rhat(f"{fk}[{idx}]", fv)
        elif isinstance(fvals, dict):
            for subk, fv in fvals.items():
                if str(subk).strip().lower() in excl_fold_names:
                    continue
                _record_fold_rhat(f"{fk}.{subk}", fv)
        else:
            _record_fold_rhat(str(fk), fvals)

    # Also scan structured per-fold list records under rolling_origin.folds if present
    ro_folds_list = ro_blk.get("folds") if isinstance(ro_blk.get("folds"), list) else []
    for idx, fitem in enumerate(ro_folds_list):
        if not isinstance(fitem, dict):
            continue
        if (
            idx in excl_fold_idxs
            or fitem.get("excluded") is True
            or fitem.get("degenerate") is True
            or str(fitem.get("status") or "").strip().lower() in ("excluded", "degenerate")
        ):
            continue
        fname = str(fitem.get("fold") or fitem.get("origin") or f"fold_{idx}")
        if fname.strip().lower() in excl_fold_names:
            continue
        for rk in ("rhat_max", "max_rhat", "rhat", "psrf_max"):
            if rk in fitem and fitem[rk] is not None:
                _record_fold_rhat(fname, fitem[rk])

    if nonfinite_fold_rhat and stage == "cal":
        hard.append(
            f"non-converged rolling-origin fold posterior: non-finite fold R-hat at {', '.join(nonfinite_fold_rhat[:3])}"
        )
    if max_fold_rhat is not None:
        metrics["max_rolling_fold_rhat"] = round(max_fold_rhat, 4)
        if max_fold_rhat > 1.20:
            if stage == "cal":
                hard.append(
                    f"unconverged rolling-origin fold posterior: max fold R-hat={max_fold_rhat:.3f} (>1.20) on "
                    f"'{max_fold_rhat_hyp}'; fix fold sampler convergence before Stage 2a.5 review"
                )
            else:
                warn.append(
                    f"unconverged rolling-origin fold posterior: max fold R-hat={max_fold_rhat:.3f} (>1.20) on "
                    f"'{max_fold_rhat_hyp}'"
                )
        elif max_fold_rhat > 1.05:
            warn.append(
                f"borderline rolling-origin fold R-hat={max_fold_rhat:.3f} (>1.05, <=1.20) on '{max_fold_rhat_hyp}'"
            )

    # 2. Deep-Mode rolling-origin fold ESS, usable-fold count & stacking-collapse audit!
    est = cal_doc.get("ensemble_stacking")
    if isinstance(est, dict):
        w_map = est.get("weights") if isinstance(est.get("weights"), dict) else {}
        w_vals = [float(v) for v in w_map.values() if _to_float(v) is not None and float(v) > 0.0]
        host_eff_n = round(1.0 / max(sum(v * v for v in w_vals), 1e-12), 3) if w_vals else _to_float(est.get("effective_n_models"))
        eff_n = host_eff_n
        min_f_ess = _to_float(est.get("min_fold_ess_observed"))
        n_excl_raw = _parse_nonneg_int(est.get("n_degenerate_rows_excluded"), "n_degenerate_rows_excluded", hard)
        n_tot_raw = _parse_nonneg_int(est.get("n_rows_total"), "n_rows_total", hard)
        n_used_raw = _parse_nonneg_int(est.get("n_rows_used"), "n_rows_used", hard)
        n_excl_rows = n_excl_raw or 0
        n_tot_rows = n_tot_raw or 0
        if n_tot_raw is not None and n_excl_raw is not None and n_excl_raw > n_tot_raw:
            hard.append(
                f"invalid ensemble_stacking count 'n_degenerate_rows_excluded'={n_excl_raw} exceeds n_rows_total={n_tot_raw}"
            )
        if n_tot_raw is not None and n_used_raw is not None and n_used_raw > n_tot_raw:
            hard.append(
                f"invalid ensemble_stacking count 'n_rows_used'={n_used_raw} exceeds n_rows_total={n_tot_raw}"
            )
        # Derive effective usable rows when n_rows_total is known
        n_used_eff: int | None = n_used_raw
        if n_used_eff is None and n_tot_raw is not None:
            n_used_eff = max(0, n_tot_raw - n_excl_rows)

        if min_f_ess is None and n_excl_rows == 0:
            fold_ess_vals: list[float] = []

            def _collect_fold_ess(obj: Any, in_fold: bool = False) -> None:
                if isinstance(obj, dict):
                    if obj.get("excluded") is True or str(obj.get("status") or "").lower() == "excluded":
                        return
                    for k, v in obj.items():
                        kl = str(k).lower()
                        if in_fold and kl in ("ess", "min_ess", "fold_ess", "posterior_ess"):
                            fv = _to_float(v)
                            if fv is not None and math.isfinite(fv):
                                fold_ess_vals.append(fv)
                        elif isinstance(v, (dict, list)):
                            _collect_fold_ess(v, in_fold or ("fold" in kl or "rolling" in kl))
                elif isinstance(obj, list):
                    for item in obj:
                        _collect_fold_ess(item, in_fold)

            _collect_fold_ess(cal_doc)
            if fold_ess_vals:
                min_f_ess = min(fold_ess_vals)

        metrics["ensemble_stacking_audit"] = {
            "n_models": len(w_map),
            "n_nonzero_weights": sum(1 for v in w_vals if v > 1e-6),
            "effective_n_models": eff_n,
            "min_fold_ess": round(min_f_ess, 2) if min_f_ess is not None else None,
            "max_fold_rhat": round(max_fold_rhat, 4) if max_fold_rhat is not None else None,
            "n_rows_total": n_tot_raw,
            "n_rows_used": n_used_eff,
            "n_degenerate_rows_excluded": n_excl_rows,
            "stacking_reliability": est.get("stacking_reliability"),
        }
        # Independent of weights (catches all-degenerate fallback to uniform 0.5/0.5 weights too!):
        if len(w_map) >= 2 and n_tot_raw is not None and n_tot_raw > 0:
            if n_used_eff == 0:
                hard.append(
                    f"no usable rolling-origin folds for ensemble_stacking: 0/{n_tot_raw} rows survived "
                    f"(excluded={n_excl_rows}/{n_tot_raw}); fix fold posteriors before claiming stacked weights"
                )
            elif stage == "cal" and n_tot_raw >= 2 and n_used_eff is not None and (n_used_eff / n_tot_raw) < 0.50:
                hard.append(
                    f"degenerate rolling-origin stacking: only {n_used_eff}/{n_tot_raw} usable rows "
                    f"(<50%; excluded={n_excl_rows}/{n_tot_raw}); fix fold proposals before Stage 2a.5"
                )
        if len(w_map) >= 2:
            heavy_degenerate_drop = bool(n_excl_rows > 0 and n_tot_rows > 0 and (n_excl_rows / n_tot_rows) >= (1.0 / 3.0))
            if (
                min_f_ess is not None
                and min_f_ess < 25.0
                and eff_n is not None
                and eff_n <= 1.05
                and (n_excl_rows == 0 or (stage == "cal" and heavy_degenerate_drop))
            ):
                hard.append(
                    f"degenerate rolling-origin stacking collapse: min fold ESS={min_f_ess:.1f} (<25; "
                    f"excluded={n_excl_rows}/{n_tot_rows}) produced 1.0/0.0 weights (effective_n_models={eff_n:.2f}); "
                    f"fix fold proposals before Stage 2a.5"
                )
            elif min_f_ess is not None and min_f_ess < 50.0 and n_excl_rows == 0:
                warn.append(
                    f"low rolling-origin fold ESS={min_f_ess:.1f} (<50) in ensemble_stacking; "
                    f"verify stacking weights are not driven by degenerate fold posteriors"
                )
            if est.get("stacking_collapse_warning"):
                warn.append(str(est["stacking_collapse_warning"]))
            elif eff_n is not None and eff_n <= 1.05:
                warn.append(
                    f"ensemble_stacking collapsed to single model (effective_n_models={eff_n:.2f}, weights={w_map}); "
                    f"confirm regularized & per-hypothesis policy sensitivity are prominently reported"
                )




def check_calibration_and_holdout(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    sealed_preholdout: bool = False,
    stage: str = "full",
    is_deep: bool = False,
) -> None:
    fit_p = app_dir / "output" / "calibration_fit.csv"
    cal_p = app_dir / "output" / "calibration.json"
    if not fit_p.is_file():
        return
    rows = _load_csv_rows(fit_p)
    metrics["n_cal_fit_rows"] = len(rows)
    if len(rows) < 2:
        hard.append(f"calibration_fit.csv has only {len(rows)} row(s)")
        return

    splits = {str(r.get("split") or "").strip().lower() for r in rows if r.get("split")}
    ho_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in HOLDOUT_SPLIT_ALIASES]
    tr_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in ("train", "fit", "calibration", "in_sample")]
    ro_rows = [
        r for r in rows
        if (
            str(r.get("split") or "").strip().lower() in ("rolling_origin", "rolling", "cv", "backtest")
            or str(r.get("split") or "").strip().lower().startswith(("rolling_", "ro_", "backtest_", "cv_"))
        )
    ]
    metrics["cal_splits"] = sorted(splits)
    metrics["n_train_rows"] = len(tr_rows)
    metrics["n_holdout_rows"] = len(ho_rows)
    if ro_rows:
        metrics["n_rolling_origin_rows"] = len(ro_rows)

    cal_doc: dict[str, Any] = {}
    if cal_p.is_file():
        try:
            cal_doc = json.loads(cal_p.read_text(encoding="utf-8"))
        except Exception:
            cal_doc = {}

    ho_usable = [r for r in ho_rows if _usable_row(r)]
    tr_usable = [r for r in tr_rows if _usable_row(r)]
    metrics["n_train_usable_rows"] = len(tr_usable)
    metrics["n_holdout_usable_rows"] = len(ho_usable)

    has_struct_ho = isinstance(cal_doc, dict) and _has_numeric_holdout_struct(cal_doc.get("holdout"))
    ro_usable_pre = [r for r in ro_rows if _usable_row(r)]
    has_non_temporal_pre = isinstance(cal_doc, dict) and any(
        bool(cal_doc.get(k)) for k in ("cross_sectional_validation", "external_benchmarks", "benchmark_replay", "empirical_benchmarks")
    )
    if sealed_preholdout and stage == "cal":
        if not ro_usable_pre and not has_non_temporal_pre:
            hard.append(
                "sealed pre-holdout Stage 2a missing pre-holdout out-of-sample checks (rolling_origin rows in "
                "calibration_fit.csv or external/benchmark validation in calibration.json)"
            )
        if ho_usable:
            warn.append(
                f"sealed pre-holdout Stage 2a unexpectedly emitted {len(ho_usable)} split='holdout' row(s) before unlock"
            )
    else:
        if not ho_usable and not has_struct_ho:
            hard.append(
                "no usable numeric out-of-sample holdout rows found in calibration_fit.csv (split='holdout') "
                "or structured calibration.json['holdout']; fit on an explicit training slice and evaluate strictly out-of-sample holdout predictions"
            )
    if not tr_usable:
        hard.append("calibration_fit.csv has 0 usable numeric training rows (split='train')")

    tr_primary, n_tr_comp = _primary_rows(tr_rows)
    ho_primary, n_ho_comp = _primary_rows(ho_rows)
    ro_primary, _ = _primary_rows(ro_rows)
    if n_tr_comp or n_ho_comp:
        metrics["n_companion_hypothesis_streams_deduped"] = max(n_tr_comp, n_ho_comp)

    ho_wape = _wape(ho_primary)
    tr_wape = _wape(tr_primary)
    ro_wape = _wape(ro_primary)
    if tr_wape is not None:
        metrics["train_wape"] = round(tr_wape, 4)
    if ho_wape is not None:
        metrics["holdout_wape"] = round(ho_wape, 4)
        if ho_wape > 0.50:
            warn.append(f"high holdout WAPE={ho_wape:.3f} (>0.50); check model structure, baseline scale, or era shifts")

    ro_usable = _audit_rolling_origin(ro_primary, ro_wape, hard, warn, metrics)
    _audit_training_streams_and_panels(tr_primary, tr_wape, hard, warn, metrics)
    _audit_holdout_streams(ho_primary, hard, warn, metrics)

    if isinstance(cal_doc, dict):
        w_map_norm = _audit_posterior_convergence(cal_doc, hard, warn, metrics, stage=stage, is_deep=is_deep)
        _audit_step_halving(cal_doc, app_dir, w_map_norm, hard, warn, metrics)
        _audit_identifiability_and_saturation(
            cal_doc, app_dir, tr_primary, tr_usable, ro_usable, tr_wape, ro_wape, hard, warn, metrics,
        )
        _audit_ensemble_stacking(cal_doc, hard, warn, metrics, stage=stage)


def check_calibration_stage_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    for fp in (app_dir / "output" / "calibration.json", app_dir / "output" / "calibration_fit.csv"):
        if not fp.is_file() or fp.stat().st_size == 0:
            hard.append(f"missing or empty Stage-2a calibration deliverable: {fp.relative_to(app_dir)}")
    pngs = sorted((app_dir / "output").glob("*.png")) if (app_dir / "output").is_dir() else []
    cal_pngs = [p for p in pngs if re.search(r"cal|fit|holdout|fig1", p.name, re.I)]
    metrics["cal_pngs"] = [p.name for p in (cal_pngs or pngs)[:4]]
    if not pngs:
        hard.append("missing Stage-2a calibration/holdout diagnostic figure (output/fig1_calibration_holdout.png)")

