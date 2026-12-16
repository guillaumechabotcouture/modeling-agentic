"""Calibration fit, pre-lock sanity gates, panel-strata, rolling-origin, holdout, convergence & step-halving verification."""
from __future__ import annotations

import datetime
import math
import re
import statistics
from pathlib import Path
from typing import Any

from v3._verifier.common import (
    HOLDOUT_SPLIT_ALIASES,
    _ESS_KEYS,
    _POST_UNLOCK_REPLAY_SKIP_KEYS,
    _RHAT_KEYS,
    _SYNTH_ESS_KEYS,
    _collect_fork_invariance,
    _detect_workspace_v352,
    _infer_expected_replicate_specs,
    _load_csv_rows,
    _safe_read_json,
    _scan_json_replicate_balance,
    _scan_posterior_files_replicate_balance,
    _to_float,
)
from v3._verifier.policy import _scan_dict_tail_explosion

_HYP_METRIC_RE = re.compile(r"(?:__?h\d+(?:_only)?|__?hyp_?\d+(?:_only)?|__?unconditioned(?:__?free_run)?|__?free_run|__?filtered|__?only)$", re.I)
_SYNTH_REC_TOKENS = ("synthetic", "recovery", "sbc", "param_recovery", "sim_recovery")
_CONS_BOOL_KEYS = frozenset({"conservation_ok", "mass_conservation_ok", "population_conservation_ok", "compartment_conservation_ok", "state_conservation_ok", "sum_conservation_ok"})
_CONS_ERR_KEYS = frozenset({"conservation_rel_error", "relative_conservation_error", "max_conservation_rel_error", "max_rel_conservation_err", "rel_conservation_err", "conservation_err", "mass_conservation_rel_error", "population_conservation_rel_error", "conservation_error_rel", "rel_conservation_error", "max_mass_error_rel", "mass_conservation_error", "population_conservation_error", "conservation_error"})
_R2_KEYS = ("r2_ev", "train_r2_ev", "explained_variance_r2", "r2_explained_variance", "train_r2", "r2")
_TREND_OK_KEYS = ("trend_sign_ok", "trend_sign_match", "trend_match", "sign_match")
_TREND_REV_KEYS = ("trend_reversed", "trend_sign_reversed", "wrong_sign_trend", "inverted_trend")
_NON_CONVERGENCE_SKIP_KEYS = frozenset({
    "compute_telemetry", "stages", "priors", "fixed_parameters", "benchmark_replay", "external_benchmarks",
}) | _POST_UNLOCK_REPLAY_SKIP_KEYS
_CORE_PROD_BLOCKS = frozenset({
    "sampler", "conservation", "pre_lock_sanity", "synthetic_recovery",
    "numerical_integrity", "tail_explosion", "hypotheses", "models", "posterior", "fit",
})
_HIST_ATTEMPT_KEYS = frozenset({
    "attempts", "rejected_attempts", "pilot_runs", "prior_attempts", "diagnostic_attempts",
    "failed_attempts", "superseded_attempts", "ess_history", "adaptation_history",
    "attempt_history", "run_history",
})
_HIST_ATTEMPT_STATUSES = frozenset({"superseded", "rejected", "failed_attempt"})


def _obj_trend_reversed(obj: dict[str, Any]) -> bool:
    return (
        any(_parse_strict_bool(obj[b])[0] is False for b in _TREND_OK_KEYS if b in obj)
        or any(_parse_strict_bool(obj[b])[0] is True for b in _TREND_REV_KEYS if b in obj)
        or any((va := _to_float(obj.get(a))) is not None and (vb := _to_float(obj.get(b))) is not None and math.isfinite(va) and math.isfinite(vb) and va * vb < 0.0 for a, b in (("obs_slope", "mod_slope"), ("obs_trend", "mod_trend"), ("observed_trend", "modeled_trend"), ("obs_chg", "mod_chg")))
        or any((cv := _to_float(obj.get(c))) is not None and math.isfinite(cv) and cv < -0.10 for c in ("trend_corr", "slope_corr", "pearson_r", "corr"))
    )


def _sanity_has_reversed_trend(obj: dict[str, Any]) -> bool:
    if _obj_trend_reversed(obj):
        return True
    if isinstance(strata := obj.get("strata"), dict):
        neg_s = obj.get("negative_r2_strata") if isinstance(obj.get("negative_r2_strata"), list) else None
        targets = [strata[sn] for sn in neg_s if sn in strata] if neg_s else list(strata.values())
        if any(isinstance(sv, dict) and _obj_trend_reversed(sv) for sv in targets):
            return True
    if isinstance(chks := obj.get("checks"), dict) and isinstance(ask := chks.get("active_stratum_skill"), dict):
        return _sanity_has_reversed_trend(ask)
    return False


def _obs_mod(r: dict[str, str]) -> tuple[float | None, float | None]:
    return _to_float(r.get("observed")), _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))


def _usable_row(r: dict[str, str]) -> bool:
    o, m = _obs_mod(r)
    return o is not None and m is not None and math.isfinite(o) and math.isfinite(m)


def _has_numeric_holdout_struct(ho: Any) -> bool:
    if not isinstance(ho, dict) or not ho:
        return False
    if _to_float(ho.get("observed")) is not None and _to_float(ho.get("modeled") or ho.get("predicted")) is not None:
        return True
    if any(_to_float(ho.get(k)) is not None for k in ("wape", "rmse", "mape", "r2", "log_wis", "n_rows")):
        return _to_float(ho.get("n_rows")) != 0.0
    return any((isinstance(v, dict) and _has_numeric_holdout_struct(v)) or (isinstance(v, list) and any(isinstance(it, dict) and _has_numeric_holdout_struct(it) for it in v[:5])) for v in ho.values())


def _has_benchmark_struct(obj: Any) -> bool:
    """Require structured numeric or explicit boolean pass/fail benchmark evidence (reject bare strings like 'not run')."""
    if isinstance(obj, list):
        return any(isinstance(it, dict) and _has_benchmark_struct(it) for it in obj[:20])
    if not isinstance(obj, dict) or not obj:
        return False
    if _has_numeric_holdout_struct(obj):
        return True
    if any(isinstance(obj.get(bk), bool) for bk in ("passed", "pass", "ok", "within_ci", "reproduced")):
        return True
    return any(isinstance(v, (dict, list)) and _has_benchmark_struct(v) for v in obj.values())


def _primary_rows(rlist: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    all_mets = {str(r.get("metric") or "").strip() for r in rlist}
    kept, skipped = [], set()
    for r in rlist:
        m = cur = str(r.get("metric") or "").strip()
        while (nxt := _HYP_METRIC_RE.sub("", cur)) and nxt != cur:
            cur = nxt
            if cur in all_mets:
                break
        (skipped.add(m) if (cur != m and cur in all_mets) else kept.append(r))
    return (kept if kept else rlist), len(skipped)


def _wape(rlist: list[dict[str, str]]) -> float | None:
    pairs = [(o, m) for r in rlist for o, m in (_obs_mod(r),) if o is not None and m is not None and math.isfinite(o) and math.isfinite(m)]
    return (sum(abs(m - o) for o, m in pairs) / den) if (den := sum(abs(o) for o, _ in pairs)) > 1e-12 else None


def _is_sporadic_zero_median(obs: list[float]) -> bool:
    return bool(obs) and statistics.median(obs) == 0.0 and max(obs) >= 2.0


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3 or (sdx := statistics.pstdev(xs)) <= 1e-12 or (sdy := statistics.pstdev(ys)) <= 1e-12:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / (len(xs) * sdx * sdy)


def _parse_strict_bool(val: Any) -> tuple[bool | None, bool]:
    if val is None or isinstance(val, bool):
        return val, False
    if isinstance(val, str) and (sl := val.strip().lower()) in ("true", "yes", "1", "false", "no", "0"):
        return sl in ("true", "yes", "1"), False
    return None, True


def _parse_nonneg_int(val: Any, field: str, hard: list[str]) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        hard.append(f"invalid ensemble_stacking count '{field}': boolean {val!r}")
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        hard.append(f"invalid ensemble_stacking count '{field}': non-numeric {val!r}")
        return None
    if not math.isfinite(fv) or fv < 0.0 or fv != math.trunc(fv):
        hard.append(f"invalid ensemble_stacking count '{field}': expected finite nonnegative integer, got {val!r}")
        return None
    return int(fv)


_ISO_YM_RE = re.compile(r"^\s*(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?\s*$")


def _parse_period_num(val: Any) -> float | None:
    """Parse numeric periods or ISO date/year-month strings (`YYYY-MM-DD`, `YYYY-MM`) into ordered floats."""
    if (fv := _to_float(val)) is not None and math.isfinite(fv):
        return float(fv)
    s = str(val or "").strip()
    if (m := _ISO_YM_RE.match(s)):
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3) or 1)
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            try:
                d = datetime.date(yr, mo, dy)
                y0 = datetime.date(yr, 1, 1)
                y1 = datetime.date(yr + 1, 1, 1)
                return float(yr) + float((d - y0).days) / float((y1 - y0).days)
            except ValueError:
                return float(yr) + (float(mo) - 1.0) / 12.0
    return None


def _host_rolling_persistence_wape(ro_usable: list[dict[str, str]], tr_primary: list[dict[str, str]]) -> tuple[float | None, float | None]:
    """Host-computed carry-forward persistence WAPE and matched-row model WAPE for rolling-origin rows."""
    tr_series: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for r in tr_primary:
        obs, _ = _obs_mod(r)
        per = _parse_period_num(r.get("period") if r.get("period") not in (None, "") else r.get("year"))
        if obs is None or per is None or not (math.isfinite(obs) and math.isfinite(per)):
            continue
        k = (str(r.get("metric") or "").strip().lower(), str(r.get("stratum") or "").strip().lower())
        tr_series.setdefault(k, []).append((per, obs))
    for v in tr_series.values():
        v.sort(key=lambda x: x[0])

    # Group by (split, metric, stratum) so multi-year folds anchor carry-forward at the fold origin (< min_period)
    fold_min_p: dict[tuple[str, str, str], float] = {}
    for r in ro_usable:
        per = _parse_period_num(r.get("period") if r.get("period") not in (None, "") else r.get("year"))
        if per is None or not math.isfinite(per):
            continue
        gk = (str(r.get("split") or "").strip().lower(), str(r.get("metric") or "").strip().lower(), str(r.get("stratum") or "").strip().lower())
        if gk not in fold_min_p or per < fold_min_p[gk]:
            fold_min_p[gk] = per

    num_p = num_m = den = 0.0
    matched = 0
    for r in ro_usable:
        obs, mod = _obs_mod(r)
        per = _parse_period_num(r.get("period") if r.get("period") not in (None, "") else r.get("year"))
        if obs is None or mod is None or per is None or not (math.isfinite(obs) and math.isfinite(mod) and math.isfinite(per)):
            continue
        sp = str(r.get("split") or "").strip().lower()
        mk, sk = str(r.get("metric") or "").strip().lower(), str(r.get("stratum") or "").strip().lower()
        hist = tr_series.get((mk, sk))
        if not hist:
            continue
        cutoff = fold_min_p.get((sp, mk, sk), per) if sp not in ("rolling_origin", "rolling", "cv", "backtest") else per
        prev_vals = [val for tp, val in hist if tp < cutoff]
        if not prev_vals:
            continue
        num_p += abs(prev_vals[-1] - obs)
        num_m += abs(mod - obs)
        den += abs(obs)
        matched += 1
    if matched < max(4, int(0.6 * len(ro_usable))) or den <= 1e-12:
        return None, None
    return num_p / den, num_m / den


def _audit_rolling_origin(
    ro_primary: list[dict[str, str]], ro_wape: float | None, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, tr_primary: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    ro_usable = [r for r in ro_primary if _usable_row(r)]
    if len(ro_usable) < 4:
        return ro_usable
    if ro_wape is not None:
        metrics["rolling_origin_wape"] = round(ro_wape, 4)
    col_frac = 0.0
    nz_pos = [(o, m) for r in ro_usable for o, m in (_obs_mod(r),) if o is not None and m is not None and o > 2.0]
    if len(nz_pos) >= 3:
        n_col = sum(1 for o, m in nz_pos if m <= 0.10 * o)
        col_frac = n_col / len(nz_pos)
        metrics["rolling_origin_zero_collapse_frac"] = round(col_frac, 3)
        if col_frac >= 0.40:
            hard.append(f"rolling-origin forecast collapse: {n_col}/{len(nz_pos)} ({100.0 * col_frac:.0f}%) non-zero rolling forecasts <=10% of observed (rolling WAPE={ro_wape if ro_wape is not None else -1:.3f})")
        elif col_frac >= 0.25:
            warn.append(f"rolling-origin under-prediction collapse on {n_col}/{len(nz_pos)} non-zero fold points")
    ro_strata = {s for r in ro_usable if (s := str(r.get("stratum") or "").strip()) and s.lower() not in ("national", "all", "total")}
    ro_obs = [v for r in ro_usable if (v := _to_float(r.get("observed"))) is not None and math.isfinite(v)]
    ro_cv = (statistics.pstdev(ro_obs) / abs(statistics.fmean(ro_obs))) if (len(ro_obs) >= 3 and abs(statistics.fmean(ro_obs)) > 1e-12) else 0.0
    pos_obs = [abs(v) for v in ro_obs if abs(v) > 0.0]
    dyn_range = (max(pos_obs) / max(min(pos_obs), 1e-12)) if len(pos_obs) >= 2 else 1.0
    host_naive_wape, matched_ro_wape = _host_rolling_persistence_wape(ro_usable, tr_primary) if tr_primary else (None, None)
    if host_naive_wape is not None:
        metrics["rolling_origin_host_persistence_wape"] = round(host_naive_wape, 4)
    is_vol_panel = (len(ro_strata) >= 4) or (ro_cv >= 1.5)
    # Compare model vs persistence strictly on the SAME matched rows (preventing unmatched rows from masking a persistence loss)
    is_vol_regime_skilled = (
        not is_vol_panel
        and ((dyn_range >= 10.0) or (host_naive_wape is not None and host_naive_wape >= 1.0))
        and host_naive_wape is not None
        and matched_ro_wape is not None
        and ro_wape is not None
        and matched_ro_wape <= 0.80 * host_naive_wape
        and ro_wape <= 0.80 * host_naive_wape
        and col_frac < 0.40
    )
    if ro_wape is not None:
        if not is_vol_panel and not is_vol_regime_skilled and ro_wape > 0.75:
            hard.append(f"poor rolling-origin out-of-sample calibration: rolling WAPE={ro_wape:.3f} (>0.75 across {len(ro_usable)} rows)")
        elif (is_vol_panel or is_vol_regime_skilled) and ro_wape > 1.25:
            ctx_lbl = f"volatile panel ({len(ro_strata)} strata)" if is_vol_panel else f"high-volatility regime (dynamic range={dyn_range:.1f}x)"
            hard.append(f"catastrophic rolling-origin out-of-sample calibration on {ctx_lbl}: rolling WAPE={ro_wape:.3f} (>1.25)")
        elif is_vol_regime_skilled and ro_wape > 0.75:
            warn.append(
                f"elevated rolling-origin WAPE={ro_wape:.3f} (>0.75, <=1.25) on high-volatility regime (dynamic range={dyn_range:.1f}x), "
                f"beating host carry-forward persistence ({host_naive_wape:.3f}) by {100.0 * (1.0 - matched_ro_wape / max(host_naive_wape, 1e-9)):.0f}%; disclose regime-shift forecast caveat"
            )
        elif ro_wape > 0.50:
            warn.append(f"elevated rolling-origin WAPE={ro_wape:.3f} (>0.50 across {len(ro_usable)} rows)")
    return ro_usable


def _audit_training_streams_and_panels(tr_primary: list[dict[str, str]], tr_wape: float | None, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    tr_by_stream: dict[str, list[tuple[float | None, float, float, float | None, float | None]]] = {}
    for r in tr_primary:
        obs, mod = _obs_mod(r)
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met, strat = str(r.get("metric") or "metric").strip(), str(r.get("stratum") or "").strip()
        key = f"{met}[{strat}]" if (strat and strat.lower() not in ("national", "all", "total")) else met
        tr_by_stream.setdefault(key, []).append((_to_float(r.get("period") or r.get("year")), obs, mod, _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower")), _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))))

    ordered_by_stream, panel_eligible = {}, {}
    for sk, pts in sorted(tr_by_stream.items()):
        ordered = sorted([x for x in pts if x[0] is not None], key=lambda x: x[0])  # type: ignore[arg-type]
        if len(ordered) < 5:
            if len(pts) < 5:
                continue
            ordered = pts
        obs_v = [x[1] for x in ordered]
        if sum(abs(o) for o in obs_v) <= 1e-12:
            continue
        ordered_by_stream[sk] = ordered
        if "[" in sk and sk.endswith("]") and not _is_sporadic_zero_median(obs_v):
            panel_eligible.setdefault(sk.split("[", 1)[0], set()).add(sk)

    train_summary, panel_tallies = {}, {}
    for sk, ordered in ordered_by_stream.items():
        obs_vals, mod_vals = [x[1] for x in ordered], [x[2] for x in ordered]
        wape_tr = sum(abs(m - o) for o, m in zip(obs_vals, mod_vals)) / sum(abs(o) for o in obs_vals)
        mean_o, mean_m = statistics.fmean(obs_vals), statistics.fmean(mod_vals)
        obs_cv = (statistics.pstdev(obs_vals) / abs(mean_o)) if abs(mean_o) > 1e-12 else 0.0
        mod_cv = (statistics.pstdev(mod_vals) / abs(mean_m)) if abs(mean_m) > 1e-12 else 0.0
        peak_ratio = (max(mod_vals) / max(obs_vals)) if max(obs_vals) > 1e-12 else 1.0
        paired_hi = [x[4] for x in ordered if x[3] is not None and x[4] is not None and math.isfinite(x[3]) and math.isfinite(x[4]) and x[4] >= x[3]]
        peak_hi_ratio = (max(paired_hi) / max(obs_vals)) if (len(paired_hi) >= max(3, int(0.5 * len(ordered))) and max(obs_vals) > 1e-12) else None
        lo_floor, hi_min = max(1e-6, 0.15 * abs(mean_o)), (3.0 if abs(mean_o) >= 5.0 else 0.1)
        pi_ratios = [hi / max(lo, lo_floor) for _, oi, _, lo, hi in ordered if lo is not None and hi is not None and hi > lo and hi > max(2.0 * abs(oi), hi_min)]
        rel_widths = [(hi - lo) / max(abs(oi), abs(mean_o), 1e-6) for _, oi, _, lo, hi in ordered if lo is not None and hi is not None and hi > lo]
        med_pi, med_rw = (statistics.median(pi_ratios) if pi_ratios else None), (statistics.median(rel_widths) if rel_widths else None)

        is_sub = "[" in sk and sk.endswith("]")
        base_met = sk.split("[", 1)[0] if is_sub else sk
        elig_set = panel_eligible.get(base_met) or set()
        is_panel, is_spor = (is_sub and sk in elig_set and len(elig_set) >= 4), (is_sub and _is_sporadic_zero_median(obs_vals))
        is_spor_panel = is_spor and len(elig_set) >= 4

        rec: dict[str, Any] = {"n": len(ordered), "train_wape": round(wape_tr, 3), "obs_cv": round(obs_cv, 3), "mod_cv": round(mod_cv, 3), "peak_ratio": round(peak_ratio, 3)}
        if peak_hi_ratio is not None:
            rec["peak_hi_ratio"] = round(peak_hi_ratio, 3)
        if med_pi is not None:
            rec["median_pi_ratio"] = round(med_pi, 2)
        ss_tot = sum((o - mean_o) ** 2 for o in obs_vals)
        r2_ev = (1.0 - sum((m - o) ** 2 for o, m in zip(obs_vals, mod_vals)) / ss_tot) if ss_tot > 1e-12 else None
        if r2_ev is not None:
            rec["train_r2_ev"] = round(r2_ev, 3)
        if len(ordered) >= 6 and (ac1 := _pearson_corr([m - o for o, m in zip(obs_vals[:-1], mod_vals[:-1])], [m - o for o, m in zip(obs_vals[1:], mod_vals[1:])])) is not None:
            rec["lag1_resid_autocorr"] = round(ac1, 3)
            if abs(ac1) >= 0.80 and wape_tr > 0.25:
                warn.append(f"strong systematic residual autocorrelation on '{sk}' (lag-1 r={ac1:.2f}, train WAPE={wape_tr:.3f})")
        train_summary[sk] = rec

        pt = panel_tallies.setdefault(base_met, {"total": 0, "high_wape": 0, "amp_collapse": 0, "noise_sponge": 0, "neg_r2": 0}) if is_panel else None
        if pt is not None:
            pt["total"] += 1

        def _dispatch(tk: str, pmsg: str, smsg: str, hmsg: str, *, tally_cond: bool = True, spor_all: bool = False) -> None:
            if is_spor and spor_all:
                warn.append(smsg)
            elif is_panel and pt is not None:
                pt[tk] += int(tally_cond)
                warn.append(pmsg)
            elif is_spor_panel:
                warn.append(smsg)
            else:
                hard.append(hmsg)

        if r2_ev is not None and r2_ev < -0.10:
            xs = [x[0] if x[0] is not None else float(i) for i, x in enumerate(ordered)]
            tc_o, tc_m = _pearson_corr(xs, obs_vals), _pearson_corr(xs, mod_vals)
            oc, mc = (obs_vals[-1] - obs_vals[0]) / max(abs(obs_vals[0]), abs(mean_o), 1e-12), (mod_vals[-1] - mod_vals[0]) / max(abs(mod_vals[0]), abs(mean_m), 1e-12)
            if tc_o is not None and tc_m is not None and abs(tc_o) >= 0.45 and abs(tc_m) >= 0.35 and tc_o * tc_m < 0.0 and abs(oc) > 0.10 and abs(mc) > 0.05 and oc * mc < 0.0:
                _dispatch("neg_r2", f"negative training R2_ev={r2_ev:.3f} on panel sub-stratum '{sk}'", f"negative training R2_ev={r2_ev:.3f} on sporadic sub-stratum '{sk}'", f"NEGATIVE_TRAIN_R2: negative training explained-variance R2_ev={r2_ev:.3f} (<-0.10) with wrong-sign trend on '{sk}' (obs {oc:+.1%} vs mod {mc:+.1%})")

        if wape_tr > 0.75 and len(ordered) >= 8 and obs_cv < 1.20:
            _dispatch("high_wape", f"poor in-sample training fit on panel sub-stratum '{sk}': train WAPE={wape_tr:.3f}", f"poor in-sample training fit on sporadic zero-median panel sub-stratum '{sk}': train WAPE={wape_tr:.3f}", f"poor in-sample training fit on '{sk}': train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods)")
        elif wape_tr > 0.45:
            warn.append(f"elevated in-sample training WAPE on '{sk}': train WAPE={wape_tr:.3f} (>0.45, obs_cv={obs_cv:.2f})")

        if obs_cv > 0.40 and (mod_cv / max(obs_cv, 1e-9) < 0.25 or peak_ratio < 0.35):
            cv_ratio = mod_cv / max(obs_cv, 1e-9)
            stochastic_phase_jitter = (
                cv_ratio >= 0.35
                and peak_hi_ratio is not None
                and peak_hi_ratio >= 0.70
            )
            if stochastic_phase_jitter:
                warn.append(
                    f"stochastic peak-timing attenuation on volatile training series '{sk}': pointwise median peak_ratio={peak_ratio:.2f} (<0.35), "
                    f"but mod_cv/obs_cv={cv_ratio:.2f} (>=0.35) and 95% PI upper peak_ratio={peak_hi_ratio:.2f} (>=0.70); disclose outbreak timing uncertainty"
                )
            else:
                _dispatch("amp_collapse", f"low-amplitude fit on panel sub-stratum '{sk}'", f"low-amplitude fit on sporadic zero-median sub-stratum '{sk}'", f"flat-line / amplitude-collapse fit on volatile training series '{sk}': obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f}, peak_ratio={peak_ratio:.2f}", spor_all=True)

        if med_pi is not None and med_pi > 12.0 and (med_rw is None or med_rw > 4.0):
            if is_panel or is_spor_panel or ((wape_tr > 0.35 or obs_cv < 0.80) and wape_tr > 0.25):
                _dispatch("noise_sponge", f"wide predictive interval on panel sub-stratum '{sk}': PI={med_pi:.1f}x", f"wide predictive interval on sporadic zero-median panel sub-stratum '{sk}': PI={med_pi:.1f}x", f"over-inflated predictive noise band on '{sk}': median 95% PI width ratio (ci_high/ci_low) = {med_pi:.1f}x (>12x, train WAPE={wape_tr:.3f})", tally_cond=wape_tr > 0.50)
            else:
                warn.append(f"wide predictive noise band on '{sk}': median 95% PI ratio = {med_pi:.1f}x")

    for bm, pt in sorted(panel_tallies.items()):
        if (nt := pt["total"]) < 4:
            continue
        for k, msg in (
            ("amp_collapse", f"panel-wide amplitude collapse on '{bm}': {pt['amp_collapse']}/{nt} (>=60%) sub-strata collapsed flat"),
            ("noise_sponge", f"panel-wide over-inflated predictive noise sponge on '{bm}': {pt['noise_sponge']}/{nt} (>=60%) sub-strata have PI >12x with WAPE >0.50"),
            ("high_wape", f"panel-wide poor training fit on '{bm}': {pt['high_wape']}/{nt} (>=60%) sub-strata exceed train WAPE 0.75"),
            ("neg_r2", f"NEGATIVE_TRAIN_R2: panel-wide negative training explained-variance with wrong-sign trend on '{bm}': {pt['neg_r2']}/{nt} (>=60%)"),
        ):
            if pt[k] / nt >= 0.60:
                hard.append(msg)
    if tr_wape is not None and tr_wape > 0.65:
        hard.append(f"poor pooled primary training fit: pooled train WAPE={tr_wape:.3f} (>0.65)")
    if train_summary:
        metrics["train_stream_summary"] = train_summary
        if (ac_vals := [abs(v["lag1_resid_autocorr"]) for v in train_summary.values() if "lag1_resid_autocorr" in v]):
            metrics["train_max_abs_lag1_autocorr"] = round(max(ac_vals), 3)


def _extract_disruption_periods(cal_doc: dict[str, Any] | None) -> set[float]:
    if not isinstance(cal_doc, dict):
        return set()
    found: set[float] = set()
    for key in ("disruption_years", "disruption_periods", "shock_years", "shock_periods", "pandemic_years"):
        raw = cal_doc.get(key)
        if isinstance(raw, (list, tuple, set)):
            for x in raw:
                if (fv := _to_float(x)) is not None and math.isfinite(fv):
                    found.add(float(fv))
        elif (fv := _to_float(raw)) is not None and math.isfinite(fv):
            found.add(float(fv))
    return found


def _fit_ols_line(pts: list[tuple[float, float]]) -> tuple[float, float] | None:
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return my - slope * mx, slope


def _compute_holdout_baselines(
    ho_primary: list[dict[str, str]],
    tr_primary: list[dict[str, str]],
    cal_doc: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute host-authoritative naive holdout WAPEs (`flat_last_train`, `linear_trend`, and declared pre-disruption baselines)."""
    tr_by: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for r in tr_primary:
        obs, _ = _obs_mod(r)
        per = _parse_period_num(r.get("period") if r.get("period") not in (None, "") else r.get("year"))
        if obs is None or per is None or not (math.isfinite(obs) and math.isfinite(per)):
            continue
        k = (str(r.get("metric") or "").strip().lower(), str(r.get("stratum") or "").strip().lower())
        tr_by.setdefault(k, []).append((float(per), float(obs)))
    for vals in tr_by.values():
        vals.sort(key=lambda t: t[0])

    ho_by: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for r in ho_primary:
        obs, mod = _obs_mod(r)
        per = _parse_period_num(r.get("period") if r.get("period") not in (None, "") else r.get("year"))
        if obs is None or mod is None or per is None or not (math.isfinite(obs) and math.isfinite(mod) and math.isfinite(per)):
            continue
        k = (str(r.get("metric") or "").strip().lower(), str(r.get("stratum") or "").strip().lower())
        ho_by.setdefault(k, []).append((float(per), float(obs), float(mod)))

    declared_disrupt = _extract_disruption_periods(cal_doc)
    raw_pre_a = (cal_doc.get("pre_disruption_period") if cal_doc.get("pre_disruption_period") is not None else cal_doc.get("pre_disruption_year")) if isinstance(cal_doc, dict) else None
    explicit_pre_anchor = _parse_period_num(raw_pre_a)
    has_declared_disruption = bool(
        (explicit_pre_anchor is not None and math.isfinite(explicit_pre_anchor))
        or declared_disrupt
    )

    tot_obs = tot_mod = tot_flat_last = tot_trend = 0.0
    pre_obs = pre_mod = tot_flat_pre = tot_pre_trend = 0.0
    matched_rows = 0
    anchor_periods: set[float] = set()
    per_stream: dict[str, dict[str, Any]] = {}

    for k, ho_pts in sorted(ho_by.items()):
        ho_pts.sort(key=lambda t: t[0])
        min_ho_p = ho_pts[0][0]
        hist = [(p, o) for p, o in (tr_by.get(k) or []) if p < min_ho_p]
        if not hist:
            continue
        last_val = hist[-1][1]
        nonneg_series = all(o >= 0.0 for _, o in hist)
        ols_full = _fit_ols_line(hist[-5:])

        # Only compute pre-disruption baseline for streams that actually have observations before the declared disruption
        pre_hist: list[tuple[float, float]] | None = None
        if explicit_pre_anchor is not None and math.isfinite(explicit_pre_anchor):
            cand = [(p, o) for p, o in hist if p <= explicit_pre_anchor]
            pre_hist = cand if cand else None
        elif declared_disrupt:
            earliest_d = min(declared_disrupt)
            cand = [(p, o) for p, o in hist if p < earliest_d]
            pre_hist = cand if cand else None

        pre_anchor_v = pre_hist[-1][1] if pre_hist else None
        if pre_hist:
            anchor_periods.add(pre_hist[-1][0])
        ols_pre = _fit_ols_line(pre_hist[-5:]) if (pre_hist and len(pre_hist) >= 2) else None

        s_obs = s_mod = s_fl = s_tr = s_fp = s_ptr = 0.0
        for p, o, m in ho_pts:
            t_pred = (ols_full[0] + ols_full[1] * p) if ols_full is not None else last_val
            if nonneg_series:
                t_pred = max(0.0, t_pred)
            s_obs += abs(o)
            s_mod += abs(m - o)
            s_fl += abs(last_val - o)
            s_tr += abs(t_pred - o)
            if pre_anchor_v is not None:
                pt_pred = (ols_pre[0] + ols_pre[1] * p) if ols_pre is not None else pre_anchor_v
                if nonneg_series:
                    pt_pred = max(0.0, pt_pred)
                s_fp += abs(pre_anchor_v - o)
                s_ptr += abs(pt_pred - o)
            matched_rows += 1
        # Accumulate pooled errors even for zero-valued observed streams so errors on zero-count streams are never dropped
        tot_obs += s_obs
        tot_mod += s_mod
        tot_flat_last += s_fl
        tot_trend += s_tr
        if pre_anchor_v is not None:
            pre_obs += s_obs
            pre_mod += s_mod
            tot_flat_pre += s_fp
            tot_pre_trend += s_ptr
        if s_obs > 1e-12:
            mk, sk = k
            base_lbl = f"{mk}[{sk}]" if (sk and sk not in ("national", "all", "total")) else mk
            lbl = base_lbl if base_lbl not in per_stream else f"{mk}[{sk}]"
            s_entry: dict[str, Any] = {
                "n": len(ho_pts),
                "model_wape": round(s_mod / s_obs, 4),
                "flat_last_train_wape": round(s_fl / s_obs, 4),
                "linear_trend_wape": round(s_tr / s_obs, 4),
            }
            if pre_hist is not None and pre_anchor_v is not None:
                s_entry["pre_disruption_anchor_period"] = pre_hist[-1][0]
                s_entry["flat_pre_disruption_wape"] = round(s_fp / s_obs, 4)
                s_entry["pre_disruption_trend_wape"] = round(s_ptr / s_obs, 4)
            per_stream[lbl] = s_entry

    if matched_rows == 0 or tot_obs <= 1e-12:
        return None
    m_w = tot_mod / tot_obs
    fl_w = tot_flat_last / tot_obs
    tr_w = tot_trend / tot_obs
    out: dict[str, Any] = {
        "n_rows_matched": matched_rows,
        "disruption_declared": has_declared_disruption,
        "model_wape": round(m_w, 4),
        "flat_last_train_wape": round(fl_w, 4),
        "linear_trend_wape": round(tr_w, 4),
        "beats_flat_last_train": bool(m_w < fl_w - 1e-9),
        "beats_linear_trend": bool(m_w < tr_w - 1e-9),
        "streams": per_stream,
    }
    if has_declared_disruption and anchor_periods and pre_obs > 1e-12:
        pm_w = pre_mod / pre_obs
        fp_w = tot_flat_pre / pre_obs
        ptr_w = tot_pre_trend / pre_obs
        out["pre_disruption_anchor_periods"] = sorted(anchor_periods)[:6]
        out["pre_disruption_model_wape"] = round(pm_w, 4)
        out["flat_pre_disruption_wape"] = round(fp_w, 4)
        out["pre_disruption_trend_wape"] = round(ptr_w, 4)
        out["beats_flat_pre_disruption"] = bool(pm_w < fp_w - 1e-9)
        out["beats_pre_disruption_trend"] = bool(pm_w < ptr_w - 1e-9)
    return out


def _audit_holdout_streams(
    ho_primary: list[dict[str, str]],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    tr_primary: list[dict[str, str]] | None = None,
    cal_doc: dict[str, Any] | None = None,
) -> None:
    by_s: dict[str, list[tuple[float | None, float, float]]] = {}
    cov_tot = cov_in = 0
    for r in ho_primary:
        obs, mod = _obs_mod(r)
        lo, hi = _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower")), _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))
        if obs is not None and lo is not None and hi is not None:
            cov_tot += 1
            cov_in += int(lo - 1e-9 <= obs <= hi + 1e-9)
        if obs is not None and mod is not None and math.isfinite(obs) and math.isfinite(mod):
            met, strat = str(r.get("metric") or "metric").strip(), str(r.get("stratum") or "").strip()
            by_s.setdefault(f"{met}[{strat}]" if (strat and strat.lower() not in ("national", "all", "total")) else met, []).append((_to_float(r.get("period") or r.get("year")), obs, mod))
    summary, severe, reversals = {}, [], []
    for sk, pts in sorted(by_s.items()):
        if (den := sum(abs(o) for _, o, _ in pts)) <= 1e-12:
            continue
        wape_s = sum(abs(m - o) for _, o, m in pts) / den
        rels = [(m - o) / abs(o) for _, o, m in pts if abs(o) > 1e-12]
        bias_s = sum(rels) / len(rels) if rels else 0.0
        entry: dict[str, Any] = {"n": len(pts), "wape": round(wape_s, 3), "bias": round(bias_s, 3)}
        ordered = sorted([x for x in pts if x[0] is not None], key=lambda x: x[0])  # type: ignore[arg-type]
        if len(ordered) >= 3 and abs(ordered[0][1]) > 1e-12 and abs(ordered[0][2]) > 1e-12:
            oc, mc = (ordered[-1][1] - ordered[0][1]) / abs(ordered[0][1]), (ordered[-1][2] - ordered[0][2]) / abs(ordered[0][2])
            entry["obs_chg"], entry["mod_chg"] = round(oc, 3), round(mc, 3)
            if (oc > 0.05 and mc < -0.05) or (oc < -0.05 and mc > 0.05):
                entry["trend_reversed"] = True
                reversals.append(f"{sk} (obs {oc:+.1%} vs mod {mc:+.1%})")
        summary[sk] = entry
        if abs(bias_s) > 0.35 and wape_s > 0.35:
            severe.append(f"{sk} (bias={bias_s:+.1%}, WAPE={wape_s:.1%})")
    if summary:
        metrics["holdout_stream_summary"] = summary
    if reversals:
        warn.append(f"holdout trend reversal on {len(reversals)} stream(s): {'; '.join(reversals[:4])}")
    if severe:
        warn.append(f"severe holdout stream bias (>35%) on {len(severe)} stream(s): {'; '.join(severe[:4])}")
    if cov_tot:
        metrics["holdout_ci_coverage"], metrics["holdout_ci_coverage_pct"] = f"{cov_in}/{cov_tot}", round(100.0 * cov_in / cov_tot, 2)
    if tr_primary and ho_primary:
        tb = _compute_holdout_baselines(ho_primary, tr_primary, cal_doc=cal_doc)
        if tb is not None:
            metrics["holdout_baseline_benchmarks"] = tb
            beats_any = tb["beats_flat_last_train"] or tb["beats_linear_trend"] or bool(tb.get("beats_flat_pre_disruption")) or bool(tb.get("beats_pre_disruption_trend"))
            if not beats_any:
                extra = f", flat_pre_disruption={tb['flat_pre_disruption_wape']:.3f}" if "flat_pre_disruption_wape" in tb else ""
                warn.append(
                    f"HOLDOUT_UNDERPERFORMS_NAIVE_BASELINES: model holdout WAPE={tb['model_wape']:.3f} did not beat naive baselines "
                    f"(flat_last_train={tb['flat_last_train_wape']:.3f}, linear_trend={tb['linear_trend_wape']:.3f}{extra})"
                )
            elif "flat_pre_disruption_wape" in tb and not tb["beats_flat_pre_disruption"] and tb["model_wape"] > 1.15 * tb["flat_pre_disruption_wape"]:
                warn.append(
                    f"HOLDOUT_BEATEN_BY_PRE_DISRUPTION_BASELINE: model holdout WAPE={tb['model_wape']:.3f} exceeds declared flat_pre_disruption={tb['flat_pre_disruption_wape']:.3f} "
                    f"(even if beating flat_last_train={tb['flat_last_train_wape']:.3f}); disclose multi-baseline holdout sensitivity"
                )
    if isinstance(cal_doc, dict):
        t2 = cal_doc.get("holdout_test2_conditional") or cal_doc.get("conditional_holdout_replay")
        if isinstance(t2, dict) and t2:
            metrics["holdout_test2_conditional_present"] = True


def _is_legit_disqualified(key_l: str, sub: dict[str, Any], w_map: dict[str, float]) -> bool:
    if key_l in _CORE_PROD_BLOCKS:
        return False
    if w_map and key_l in w_map and w_map[key_l] > 1e-6:
        return False
    if sub.get("discarded") is True or str(sub.get("status") or "").strip().lower() in ("discarded", "warmup", "excluded"):
        return True
    if sub.get("disqualified") is True:
        return False if sub.get("disqualified_after_unlock") is True else not (w_map and not any(wk != key_l and wv > 0.05 for wk, wv in w_map.items()))
    return bool(w_map and key_l in w_map and w_map[key_l] <= 1e-6 and any(wk != key_l and wv > 0.05 for wk, wv in w_map.items()))


def _audit_convergence_and_prelock(
    cal_doc: dict[str, Any], hard: list[str], warn: list[str], metrics: dict[str, Any], *, stage: str, is_deep: bool = False,
) -> dict[str, float]:
    """Audit convergence (production vs synthetic-recovery ESS, R-hat, Pareto-k) + Bug #3 pre-lock sanity gates."""
    if cal_doc.get("degenerate") is True:
        hard.append("calibration.json reports degenerate=True (zero posterior mass)")
    est = cal_doc.get("ensemble_stacking") if isinstance(cal_doc.get("ensemble_stacking"), dict) else {}
    w_map = {str(k).lower(): float(v) for k, v in (est.get("weights") if isinstance(est.get("weights"), dict) else {}).items() if _to_float(v) is not None}
    samp = cal_doc.get("sampler") if isinstance(cal_doc.get("sampler"), dict) else {}
    meth = str(samp.get("method") or cal_doc.get("inference_method") or cal_doc.get("method") or "").strip().lower()
    rhat_exempt = any(t in meth for t in ("analytic", "quadrature", "deterministic", "exact_grid"))
    is_mcmc = any(t in meth for t in ("mcmc", "nuts", "hmc", "metropolis", "gibbs", "emcee"))

    ess_ent, synth_ess, synth_crash = [], [], []
    rhat_ent, synth_rhat, pk_ent = [], [], []
    surr_ent: list[tuple[str, dict[str, Any], bool]] = []
    cons_viols, neg_r2_hits, tail_flag_hits = [], [], []
    cons_seen, max_cons_err = False, None

    def _num(raw: Any) -> float | None:
        return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else _to_float(raw)

    def _scan(
        obj: Any, path: str = "", in_fold: bool = False, in_synth: bool = False, minor_w: bool = False,
        in_ho: bool = False, in_active_hyp: bool = False, in_hist_attempt: bool = False, in_conv_diag: bool = False,
    ) -> None:
        nonlocal cons_seen, max_cons_err
        if not isinstance(obj, dict):
            return
        raw_leaf = path.split(".")[-1].lower() if path else ""
        leaf = raw_leaf.split("[", 1)[0]
        is_list_item = "[" in raw_leaf
        is_active_hyp_root = bool(w_map and leaf in w_map and w_map[leaf] > 1e-6)
        is_core_block = bool(leaf in _CORE_PROD_BLOCKS)
        cur_active_hyp = in_active_hyp or is_active_hyp_root
        st_l = str(obj.get("status") or "").strip().lower()
        if not is_active_hyp_root and not is_core_block:
            if (
                (in_fold and (obj.get("excluded") is True or st_l == "excluded"))
                or (not cur_active_hyp and (obj.get("discarded") is True or st_l in ("discarded", "warmup")))
            ):
                return
        cur_hist_attempt = in_hist_attempt or (
            not is_core_block
            and not is_active_hyp_root
            and (is_list_item or in_conv_diag)
            and st_l in _HIST_ATTEMPT_STATUSES
        )
        if in_synth and not cur_hist_attempt and (obj.get("crashed") is True or st_l in ("crashed", "error", "failed")):
            synth_crash.append(path or "synthetic_recovery")
        # Bug #3 SOLVER_NON_CONSERVATION, TAIL_EXPLOSION & NEGATIVE_TRAIN_R2 (incl. v3.lib.calib.pre_lock_sanity_check schema)
        if isinstance(fl_raw := obj.get("flags"), list):
            fl_set = {str(x).strip().lower() for x in fl_raw if isinstance(x, str)}
            if "conservation_violation" in fl_set:
                cons_seen = True
                cons_viols.append(f"{path}.flags:conservation_violation".lstrip("."))
            if not cur_hist_attempt and "predictive_tail_explosion" in fl_set:
                tail_flag_hits.append(f"{path}.flags:predictive_tail_explosion".lstrip("."))
            if not in_ho and not in_fold and "negative_active_r2" in fl_set and _sanity_has_reversed_trend(obj):
                neg_r2_hits.append(f"{path or 'calibration.json'}.flags:negative_active_r2")
        for ck in _CONS_BOOL_KEYS & obj.keys():
            if obj[ck] is not None:
                cons_seen = True
                bv, bad = _parse_strict_bool(obj[ck])
                if bad or bv is False:
                    cons_viols.append(f"{path}.{ck}={obj[ck]!r}".lstrip("."))
        if ("conservation" in leaf or (bool(_CONS_ERR_KEYS & obj.keys()) and not ({"time_discretization", "values_base", "values_half", "dt_base", "dt_half"} & obj.keys()))) and "passed" in obj and obj["passed"] is not None:
            cons_seen = True
            bv, bad = _parse_strict_bool(obj["passed"])
            if bad or bv is False:
                cons_viols.append(f"{path}.passed={obj['passed']!r}".lstrip("."))
        for ek in _CONS_ERR_KEYS & obj.keys():
            if obj[ek] is not None:
                cons_seen = True
                fv = _to_float(obj[ek])
                if fv is None or not math.isfinite(fv):
                    cons_viols.append(f"{path}.{ek}={obj[ek]!r} (non-finite)".lstrip("."))
                else:
                    max_cons_err = abs(fv) if max_cons_err is None else max(max_cons_err, abs(fv))
                    if abs(fv) > 0.01:
                        cons_viols.append(f"{path}.{ek}={fv:.4g} (>0.01)".lstrip("."))
        if not cur_hist_attempt and (leaf == "tail_explosion" or "max_mean_over_median" in obj or "max_p95_over_median" in obj):
            if "passed" in obj and obj["passed"] is not None:
                pv, bad = _parse_strict_bool(obj["passed"])
                if bad or pv is False:
                    tail_flag_hits.append(f"{path}.passed={obj['passed']!r}".lstrip("."))
            med_h = next((_to_float(obj[k]) for k in ("median", "min_median", "max_median", "p50") if k in obj and _to_float(obj[k]) is not None), None)
            md_h = _to_float(obj.get("max_abs_mean_diff") if "max_abs_mean_diff" in obj else obj.get("abs_mean_diff"))
            pd_h = _to_float(obj.get("max_abs_p95_diff") if "max_abs_p95_diff" in obj else obj.get("abs_p95_diff"))
            triv_s = med_h is not None and math.isfinite(med_h) and med_h < 1.0
            triv_m = triv_s or (md_h is not None and math.isfinite(md_h) and abs(md_h) <= 10.0)
            triv_p = triv_s or (pd_h is not None and math.isfinite(pd_h) and abs(pd_h) <= 25.0)
            if "max_mean_over_median" in obj and obj["max_mean_over_median"] is not None:
                mv = _to_float(obj["max_mean_over_median"])
                if mv is None or not math.isfinite(mv) or (mv > 5.0 and not triv_m):
                    tail_flag_hits.append(f"{path}.max_mean_over_median={obj['max_mean_over_median']!r}".lstrip("."))
            if "max_p95_over_median" in obj and obj["max_p95_over_median"] is not None:
                pv95 = _to_float(obj["max_p95_over_median"])
                if pv95 is None or not math.isfinite(pv95) or (pv95 > 20.0 and not triv_p):
                    tail_flag_hits.append(f"{path}.max_p95_over_median={obj['max_p95_over_median']!r}".lstrip("."))
        if not in_ho and not in_fold:
            if isinstance(neg_s := obj.get("negative_r2_strata"), list) and neg_s and _sanity_has_reversed_trend(obj):
                neg_r2_hits.append(f"{path or 'calibration.json'}.negative_r2_strata={neg_s[:3]}")
            if (r2_k := next((rk for rk in _R2_KEYS if obj.get(rk) is not None), None)):
                if (r2_v := _to_float(obj[r2_k])) is not None and math.isfinite(r2_v) and r2_v < -0.10 and _obj_trend_reversed(obj):
                    neg_r2_hits.append(f"{path or 'calibration.json'}.{r2_k}={r2_v:.3f}")
        lbl_sw = obj.get("label_switching_handled") is True
        id_rh = _to_float(obj.get("identified_rhat_max") or obj.get("summary_rhat_max"))
        if not cur_hist_attempt and lbl_sw and id_rh is not None:
            (synth_rhat.append((f"{path}.identified_rhat_max".lstrip("."), id_rh)) if in_synth else rhat_ent.append((f"{path}.identified_rhat_max".lstrip("."), id_rh, minor_w)))
        is_surr_obj = (
            obj.get("surrogate_approximation") is True
            or isinstance(obj.get("surrogate_audit"), dict)
            or bool(_SURROGATE_METHOD_RE.search(str(obj.get("method") or obj.get("sampler_type") or "")))
        )
        if not in_fold and not cur_hist_attempt and not in_synth and is_surr_obj:
            surr_ent.append((path or "calibration.json", obj, minor_w))
        for k, v in obj.items():
            kl, cp = str(k).lower(), f"{path}.{k}".lstrip(".")
            if kl in _NON_CONVERGENCE_SKIP_KEYS:
                continue
            if kl == "pilot" and isinstance(v, dict) and not any(re.fullmatch(r"h\d+|hyp_?\d+", str(pk), re.I) or str(pk).lower() in w_map for pk in v):
                continue
            if isinstance(v, dict) and _is_legit_disqualified(kl, v, w_map):
                continue
            c_hist = cur_hist_attempt or (kl in _HIST_ATTEMPT_KEYS)
            c_conv_diag = in_conv_diag or (kl == "convergence_diagnosis")
            c_active_hyp = cur_active_hyp or (kl in w_map and w_map[kl] > 1e-6)
            cm = minor_w or (kl in w_map and 0.0 < w_map[kl] <= 0.05)
            cf, cs = in_fold or ("fold" in kl or "rolling" in kl), in_synth or any(t in kl for t in _SYNTH_REC_TOKENS)
            cho = in_ho or any(t in kl for t in ("holdout", "oos", "test", "validation"))
            if not cf and not c_hist:
                if kl in _SYNTH_ESS_KEYS:
                    synth_ess.append((cp, _num(v)))
                    continue
                if kl in _ESS_KEYS:
                    (synth_ess.append((cp, _num(v))) if cs else ess_ent.append((cp, _num(v), cm)))
                    continue
                if kl in _RHAT_KEYS and not (lbl_sw and id_rh is not None):
                    (synth_rhat.append((cp, _num(v))) if cs else rhat_ent.append((cp, _num(v), cm)))
                    continue
                if kl == "rhat_by_param" and isinstance(v, dict) and not (lbl_sw and id_rh is not None):
                    for pkn, pv in v.items():
                        (synth_rhat.append((f"{cp}.{pkn}", _num(pv))) if cs else rhat_ent.append((f"{cp}.{pkn}", _num(pv), cm)))
                    continue
                if kl in ("pareto_k", "pareto_k_max") and not cs:
                    pk_ent.append((cp, _num(v)))
                    continue
            if isinstance(v, dict) and not (kl == "parameters" and not any(rk in v for rk in _RHAT_KEYS)):
                _scan(v, cp, cf, cs, cm, cho, c_active_hyp, c_hist, c_conv_diag)
            elif isinstance(v, list) and not cf:
                for i, it in enumerate(v[:30]):
                    if isinstance(it, dict):
                        _scan(it, f"{cp}[{i}]", cf, cs, cm, cho, c_active_hyp, c_hist, c_conv_diag)

    _scan(cal_doc)
    _collect_fork_invariance(cal_doc, metrics)

    # Bug #3 TAIL_EXPLOSION, SOLVER_NON_CONSERVATION, NEGATIVE_TRAIN_R2 emission
    tail_hits: list[str] = list(dict.fromkeys(tail_flag_hits))
    _scan_dict_tail_explosion(cal_doc, "calibration.json", tail_hits)
    cons_viols = list(dict.fromkeys(cons_viols))
    neg_r2_hits = list(dict.fromkeys(neg_r2_hits))
    if tail_hits:
        hard.append(f"TAIL_EXPLOSION: explosive predictive tail in calibration.json: {'; '.join(tail_hits[:4])}")
    if cons_seen:
        metrics["solver_conservation_ok"] = not cons_viols
    if max_cons_err is not None:
        metrics["solver_max_conservation_rel_error"] = round(max_cons_err, 6)
    if cons_viols:
        hard.append(f"SOLVER_NON_CONSERVATION: solver mass/population non-conservation failure: {'; '.join(cons_viols[:4])}")
    if neg_r2_hits:
        hard.append(f"NEGATIVE_TRAIN_R2: negative training explained-variance (<-0.10) with wrong-sign trend: {'; '.join(neg_r2_hits[:4])}")

    # Production ESS (<50 hard CONV_ESS; 50<=ESS<200 soft warn; deep Stage 2a floor=500)
    active_ess, minor_ess = [(p, v) for p, v, mw in ess_ent if not mw], [(p, v) for p, v, mw in ess_ent if mw]
    if not active_ess:
        hard.append("calibration.json missing finite posterior ESS ('ess') for active model(s)")
    else:
        if (bad_ess := [p for p, v in active_ess if v is None or not math.isfinite(v)]):
            hard.append(f"calibration.json reports non-finite/malformed posterior ESS at {', '.join(bad_ess[:3])}")
        elif (fin_ess := [(p, float(v)) for p, v in active_ess if v is not None and math.isfinite(v)]):
            min_p, min_e = min(fin_ess, key=lambda x: x[1])
            metrics["posterior_ess"], metrics["posterior_ess_min_path"] = min_e, min_p
            decl_t = _to_float(samp.get("deep_mode_ess_target"))
            decl_m, decl_bad = _parse_strict_bool(samp.get("deep_mode_ess_target_met"))
            if stage == "cal" and decl_bad:
                hard.append(f"malformed sampler.deep_mode_ess_target_met={samp.get('deep_mode_ess_target_met')!r}")
            deep_on = stage == "cal" and bool(is_deep or decl_m is False or (decl_t is not None and decl_t >= 500.0))
            if min_e < 50.0:
                hard.append(f"low posterior ESS={min_e:.1f} (<50) at {min_p}; increase sampling budget or improve proposal")
            elif deep_on:
                tval = float(decl_t) if (decl_t is not None and decl_t >= 500.0) else 1000.0
                metrics["deep_ess_hard_floor"], metrics["deep_ess_target"] = 500.0, tval
                if min_e < 500.0:
                    metrics["deep_ess_status"] = "below_hard_floor"
                    hard.append(f"low deep-mode posterior ESS={min_e:.1f} (<500 Stage-2a hard floor; target={tval:.0f}) at {min_p}")
                elif min_e < tval or decl_m is False:
                    metrics["deep_ess_status"] = "above_floor_below_target"
                    warn.append(f"deep-mode posterior ESS={min_e:.1f} cleared hard floor (500) but missed target ({tval:.0f}) at {min_p}")
                else:
                    metrics["deep_ess_status"] = "target_met"
            elif min_e < 200.0:
                warn.append(f"moderate posterior ESS={min_e:.1f} (50<=ESS<200) at {min_p}; disclose Monte Carlo uncertainty caveat")
    for mp, mv in minor_ess:
        if mv is not None and math.isfinite(mv) and mv < 200.0:
            warn.append(f"low posterior ESS={mv:.1f} (<200) on minor-weight hypothesis ({mp})")

    # Synthetic-recovery ESS (crashed/NaN/<20 hard CONV_ESS; 20<=ESS<200 soft warn + caveat)
    if synth_crash:
        hard.append(f"synthetic-recovery posterior crashed at {', '.join(synth_crash[:3])}")
    if synth_ess:
        if (bad_se := [p for p, v in synth_ess if v is None or not math.isfinite(v)]):
            hard.append(f"synthetic-recovery posterior reports non-finite ESS at {', '.join(bad_se[:3])}")
        if (fin_se := [(p, float(v)) for p, v in synth_ess if v is not None and math.isfinite(v)]):
            sp_min, sv_min = min(fin_se, key=lambda x: x[1])
            metrics["synthetic_recovery_min_ess"] = round(sv_min, 2)
            if sv_min < 20.0:
                hard.append(f"critically low synthetic-recovery ESS={sv_min:.1f} (<20) at {sp_min}")
            elif sv_min < 200.0:
                warn.append(f"synthetic-recovery ESS={sv_min:.1f} (>=20, <200) at {sp_min}; disclose synthetic-recovery Monte Carlo caveat")

    if stage == "cal":
        if (cst := str(cal_doc.get("calibration_status") or cal_doc.get("status") or "").strip().lower()) in ("failed", "invalid", "blocked", "unconverged", "degenerate"):
            hard.append(f"calibration.json calibration_status explicitly reports '{cst}'")
        for sk in ("stage2a_status", "stage2a_verdict", "calibration_verdict"):
            s2a = cal_doc.get(sk) if isinstance(cal_doc.get(sk), dict) else {}
            if not s2a:
                continue
            rv, rb = _parse_strict_bool(s2a.get("ready_for_policy_runs"))
            av, ab = _parse_strict_bool(s2a.get("acceptance_gates_cleared"))
            uv, ub = _parse_strict_bool(s2a.get("ready_for_holdout_unlock"))
            hv, hb = _parse_strict_bool(s2a.get("holdout_unlock_ready"))
            st_norm = str(s2a.get("status") or "").strip().lower().replace("-", "_").replace(" ", "_")
            st_bad = st_norm in ("not_ready", "failed", "invalid", "blocked", "unconverged", "degenerate", "incomplete", "not_admitted")
            if rb or ab or ub or hb:
                hard.append(f"calibration.json {sk} has malformed non-boolean ready_for_policy_runs/acceptance_gates_cleared")
            elif sk == "stage2a_status" and (rv is False or av is False):
                hard.append("calibration.json stage2a_status explicitly reports ready_for_policy_runs=False / acceptance_gates_cleared=False")
            elif rv is False or av is False or uv is False or hv is False or st_bad:
                reasons = [
                    lbl for flag, lbl in (
                        (rv is False, "ready_for_policy_runs=False"),
                        (av is False, "acceptance_gates_cleared=False"),
                        (uv is False, "ready_for_holdout_unlock=False"),
                        (hv is False, "holdout_unlock_ready=False"),
                        (st_bad, f"status='{st_norm}'"),
                    ) if flag
                ]
                hard.append(f"calibration.json {sk} explicitly reports {', '.join(reasons)}")

    def _eval_rhat(items: list[tuple[str, float | None]], lbl: str, record_prod: bool) -> None:
        if (bad := [p for p, v in items if v is None or not math.isfinite(v)]):
            hard.append(f"{lbl} reports non-finite R-hat at {', '.join(bad[:3])}")
        if (fin := [(p, float(v)) for p, v in items if v is not None and math.isfinite(v)]):
            mp, mr = max(fin, key=lambda x: x[1])
            if record_prod:
                metrics["posterior_rhat"], metrics["posterior_rhat_max_path"] = mr, mp
            if mr > 1.20:
                hard.append(f"non-converged {lbl} chains: max R-hat={mr:.4f} (>1.20) at {mp}")
            elif mr > 1.05:
                if record_prod:
                    metrics["posterior_rhat_borderline"] = True
                warn.append(f"borderline {lbl} chain R-hat={mr:.4f} (>1.05, <=1.20) at {mp}; disclose moderate mixing caveat")

    if not rhat_exempt:
        active_rh = [(p, v) for p, v, mw in rhat_ent if not mw]
        if active_rh:
            _eval_rhat(active_rh, "posterior", True)
        elif is_mcmc:
            warn.append(f"MCMC sampler ('{meth}') reported no R-hat/PSRF diagnostic in calibration.json")
        if synth_rhat:
            _eval_rhat(synth_rhat, "synthetic-recovery", False)

    if (fin_pk := [(p, float(v)) for p, v in pk_ent if v is not None and math.isfinite(v)]):
        pk_p, pk_v = max(fin_pk, key=lambda x: x[1])
        metrics["posterior_pareto_k"] = pk_v
        if pk_v > 1.0:
            hard.append(f"unreliable importance sampling tail: pareto_k={pk_v:.3f} (>1.0) at {pk_p}")
        elif pk_v > 0.7:
            warn.append(f"elevated importance-sampling pareto_k={pk_v:.3f} (>0.7) at {pk_p}")

    # Surrogate calibration fidelity audit (blocks unverified or failed GP surrogates from passing silently)
    active_surr = [(sp, sobj) for sp, sobj, mw in surr_ent if not mw]
    if active_surr:
        _audit_surrogate_entries(cal_doc, hard, warn, metrics, active_surr=active_surr)
    return w_map


_SURROGATE_METHOD_RE = re.compile(r"\b(?:surrogate|surrogate_smc|gp_emulat|emulator)\b", re.I)
_VALID_SURR_STATUSES = frozenset({"verified_ok", "verified_warn", "verified_failed", "unverified"})


def _audit_surrogate_entries(
    cal_doc: dict[str, Any],
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    active_surr: list[tuple[str, dict[str, Any]]] | None = None,
    label_prefix: str = "",
) -> None:
    """Validate surrogate calibration audit blocks strictly (rejects missing/sparse audits and non-finite blowup)."""
    entries = active_surr
    if entries is None:
        entries = []

        def _collect(obj: Any, path: str) -> None:
            if not isinstance(obj, dict):
                return
            is_s = (
                obj.get("surrogate_approximation") is True
                or isinstance(obj.get("surrogate_audit"), dict)
                or bool(_SURROGATE_METHOD_RE.search(str(obj.get("method") or obj.get("sampler_type") or "")))
            )
            if is_s:
                entries.append((f"{label_prefix}:{path}" if label_prefix else (path or "calibration.json"), obj))
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in _NON_CONVERGENCE_SKIP_KEYS or kl in _HIST_ATTEMPT_KEYS or "fold" in kl or "rolling" in kl:
                    continue
                if isinstance(v, dict):
                    _collect(v, f"{path}.{k}".lstrip("."))

        _collect(cal_doc, "")
    if not entries:
        return
    metrics["surrogate_approximation"] = True
    worst_blowup: float | None = None
    statuses: list[str] = []
    for sp, sobj in entries:
        sa = sobj.get("surrogate_audit")
        if not isinstance(sa, dict):
            statuses.append("unverified")
            hard.append(f"SURROGATE_FIDELITY: surrogate calibration at {sp} missing surrogate_audit")
            continue
        n_ver = _to_float(sa.get("n_verified"))
        f_stat = str(sa.get("fidelity_status") or "").strip().lower()
        blowup_raw = sa.get("true_blowup_pct")
        blowup = _to_float(blowup_raw) if blowup_raw is not None else None
        swarn = sa.get("surrogate_warning")
        indep = sa.get("independent_fresh_seed")
        if blowup_raw is not None and (blowup is None or not math.isfinite(blowup) or blowup < 0.0):
            statuses.append("verified_failed")
            hard.append(f"SURROGATE_FIDELITY: surrogate calibration at {sp} reported invalid/non-finite true_blowup_pct={blowup_raw!r}")
            continue
        if blowup is not None and math.isfinite(blowup):
            worst_blowup = blowup if worst_blowup is None else max(worst_blowup, blowup)
        if n_ver is None or not math.isfinite(n_ver) or n_ver < 1 or f_stat == "unverified":
            statuses.append("unverified")
            hard.append(f"SURROGATE_FIDELITY: surrogate calibration at {sp} skipped simulator verification (n_verified={n_ver})")
        elif f_stat not in _VALID_SURR_STATUSES:
            statuses.append("unverified")
            hard.append(f"SURROGATE_FIDELITY: surrogate calibration at {sp} missing valid fidelity_status (got {sa.get('fidelity_status')!r})")
        elif f_stat == "verified_failed" or (blowup is not None and blowup > 20.0):
            statuses.append("verified_failed")
            detail = str(swarn).strip() if isinstance(swarn, str) and swarn.strip() else f"blowup_pct={blowup}"
            hard.append(f"SURROGATE_FIDELITY: surrogate calibration at {sp} failed simulator fidelity audit ({detail})")
        elif f_stat == "verified_warn" or (isinstance(swarn, str) and swarn.strip()):
            statuses.append("verified_warn")
            warn.append(f"surrogate fidelity caveat at {sp}: {swarn or f_stat}")
        else:
            statuses.append(f_stat)
        if indep is False and (n_ver is not None and n_ver >= 1) and f_stat != "verified_failed":
            warn.append(f"surrogate verification at {sp} reused the training evaluator (independent_fresh_seed=False); pass an independent fresh_loglik_fn for stochastic models")
    if worst_blowup is not None:
        metrics["surrogate_blowup_pct"] = round(worst_blowup, 2)
    for st_ord in ("verified_failed", "unverified", "verified_warn", "verified_ok"):
        if st_ord in statuses:
            metrics["surrogate_fidelity_status"] = st_ord
            break


def _audit_step_halving(cal_doc: dict[str, Any], app_dir: Path, w_map: dict[str, float], hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    for sk_n, sv_n in (cal_doc.get("stage2a_status") if isinstance(cal_doc.get("stage2a_status"), dict) else {}).items():
        if "numerical_gate_pass" not in str(sk_n).lower():
            continue
        if sv_n is False:
            hard.append(f"calibration.json reports failed numerical step-halving gate ({sk_n}=False)")
        elif isinstance(sv_n, dict) and (failed := [hk for hk, hv in sv_n.items() if hv is False and not (w_map and w_map.get(str(hk).lower(), 1.0) <= 1e-6)]):
            hard.append(f"calibration.json reports failed numerical step-halving gate ({sk_n}) on {', '.join(failed)}")
    nb = cal_doc.get("numerical_integrity") or cal_doc.get("step_halving") or cal_doc.get("numerics")
    if not isinstance(nb, dict):
        if _detect_workspace_v352(app_dir):
            warn.append("calibration.json missing 'numerical_integrity' step-halving/discretization record")
        return
    td = str(nb.get("time_discretization") or "fixed_dt").strip().lower()
    if td in ("structural", "exact_discrete") or (td == "adaptive" and nb.get("applicable") is False):
        return
    if nb.get("passed") is False:
        hard.append("calibration.json numerical_integrity step-halving gate reported passed=False")
    vb, vh = nb.get("values_base"), nb.get("values_half")
    if not (isinstance(vb, dict) and isinstance(vh, dict) and (vb or vh)):
        return
    if not (ck := sorted(set(vb) & set(vh))):
        hard.append("invalid step-halving numerical_integrity: values_base and values_half share 0 overlapping metric keys")
    dtb, dth = _to_float(nb.get("dt_base")), _to_float(nb.get("dt_half"))
    if dtb is None or dth is None or not (math.isfinite(dtb) and math.isfinite(dth) and dtb > 0 and dth > 0):
        if "dt_base" in nb or "dt_half" in nb:
            hard.append(f"invalid step-halving discretization: dt_base={dtb!r}, dt_half={dth!r}")
    elif (td == "fixed_dt" and not (0.45 <= dth / dtb <= 0.55)) or (td == "adaptive" and dth / dtb >= 0.90):
        hard.append(f"invalid step-halving discretization: dt_half/dt_base={dth / dtb:.3f}")
    rr, ra = _to_float(nb.get("rtol")), _to_float(nb.get("atol"))
    if (rr is not None and (not math.isfinite(rr) or rr < 0)) or (ra is not None and (not math.isfinite(ra) or ra < 0 or ra > 1.0)):
        hard.append(f"invalid step-halving numerical_integrity tolerances: rtol={rr!r}, atol={ra!r}")
    rtol = min(rr, 0.10) if (rr is not None and math.isfinite(rr) and rr >= 0) else 0.10
    atol = min(ra, 1.0) if (ra is not None and math.isfinite(ra) and ra >= 0) else 1e-6
    dm, mcse_m = _to_float(nb.get("decision_margin")), (nb.get("mcse_by_metric") if isinstance(nb.get("mcse_by_metric"), dict) else {})
    bad, rmax = [], 0.0
    for mk in ck:
        v0, v1 = _to_float(vb[mk]), _to_float(vh[mk])
        if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
            bad.append(f"{mk}=non-finite")
            continue
        adiff, sc = abs(v1 - v0), max(abs(v0), abs(v1))
        rmax = max(rmax, rd := (adiff / sc) if sc > atol else 0.0)
        mc = v if ((v := _to_float(mcse_m.get(mk))) is not None and math.isfinite(v) and v > 0.0) else 0.0
        if not (adiff <= (atol + rtol * sc + 3.0 * mc) or (dm is not None and math.isfinite(dm) and abs(dm) > atol and adiff / abs(dm) <= 0.20)):
            bad.append(f"{mk} (rel={rd:.1%})")
    metrics["step_halving_recomputed_max_rel_diff"] = round(rmax, 4)
    if bad:
        hard.append(f"step-halving numerical discretization non-convergence (host-recomputed): {'; '.join(bad[:4])}")


def _audit_identifiability_and_saturation(
    cal_doc: dict[str, Any], app_dir: Path, tr_primary: list[dict[str, str]], tr_usable: list[dict[str, str]],
    ro_usable: list[dict[str, str]], tr_wape: float | None, ro_wape: float | None, hard: list[str], warn: list[str], metrics: dict[str, Any],
) -> None:
    if isinstance(ident := cal_doc.get("identifiability"), dict):
        pdict = ident.get("parameters") if isinstance(ident.get("parameters"), dict) else {}
        nf, no = (len(pdict) if pdict else ident.get("n_free_params")), ident.get("n_train_obs")
        opp = round(float(no) / nf, 2) if (isinstance(no, (int, float)) and isinstance(nf, int) and nf > 0) else ident.get("obs_per_param")
        fpd, pdl, bh = ident.get("fraction_prior_dominated"), ident.get("prior_dominated_params") or [], ident.get("boundary_hits") or []
        metrics["identifiability"] = {"n_free_params": ident.get("n_free_params"), "n_free_params_host_counted": nf, "n_train_obs": no, "obs_per_param": opp, "n_data_constrained": ident.get("n_data_constrained"), "n_prior_dominated": ident.get("n_prior_dominated"), "fraction_prior_dominated": fpd, "prior_dominated_params": pdl[:10], "boundary_hits": bh[:6]}
        if isinstance(opp, (int, float)) and opp < 1.5:
            warn.append(f"under-determined calibration: {no} obs for {nf} params (obs_per_param={opp:.2f} < 1.5)")
        if isinstance(fpd, (int, float)) and fpd > 0.40 and pdl:
            warn.append(f"{100.0 * fpd:.0f}% of calibrated parameters are prior-dominated: {', '.join(str(x) for x in pdl[:6])}")
        if bh:
            warn.append(f"posterior boundary crowding on parameter(s): {', '.join(str(x) for x in bh[:5])}")
    else:
        hard.append("calibration.json missing 'identifiability' block; use v3.lib.calib.identifiability_report(...)")

    if len(tr_usable) >= 10 and len(ro_usable) >= 4 and tr_wape is not None and ro_wape is not None and tr_wape < 0.05 and ro_wape > 0.35 and tr_wape < 0.25 * ro_wape:
        if (obs_fin := [abs(x) for r in tr_primary if (x := _to_float(r.get("observed"))) is not None and math.isfinite(x)]) and statistics.fmean(obs_fin) >= 1e-3:
            hard.append(f"in-sample saturation detected: train WAPE={tr_wape:.4f} (<0.05 and <0.25x rolling WAPE={ro_wape:.3f})")

    if isinstance(ca := cal_doc.get("coupling_audit"), dict):
        if ca.get("same_engine_verified") is False:
            hard.append("calibration.json coupling_audit reports same_engine_verified=False")
        if ca.get("historical_intervention_present") is True and ca.get("expected_effect_within_window", True) is not False and ca.get("counterfactual_direction_ok") is False:
            hard.append("calibration.json coupling_audit reports counterfactual_direction_ok=False")
    elif _detect_workspace_v352(app_dir) and "host_coupling_probe" not in metrics:
        warn.append("no host-callable v3_coupling_probe() or coupling_audit block found")


def _audit_ensemble_stacking(cal_doc: dict[str, Any], hard: list[str], warn: list[str], metrics: dict[str, Any], *, stage: str = "full") -> None:
    ro = cal_doc.get("rolling_origin") if isinstance(cal_doc.get("rolling_origin"), dict) else {}
    ex_raw = ro.get("excluded_folds") if isinstance(ro.get("excluded_folds"), list) else []
    ex_i, ex_n = {e for e in ex_raw if isinstance(e, int) and not isinstance(e, bool)}, {str(e).strip().lower() for e in ex_raw if e is not None and not isinstance(e, int)}
    max_rh, max_hyp, nf_rh = None, None, []

    def _rec_rh(lbl: str, raw: Any) -> None:
        nonlocal max_rh, max_hyp
        if raw is None:
            return
        if isinstance(raw, dict):
            if raw.get("excluded") is True or raw.get("degenerate") is True or str(raw.get("status") or "").lower() in ("excluded", "degenerate"):
                return
            raw = raw.get("rhat_max") if "rhat_max" in raw else raw.get("rhat")
            if raw is None:
                return
        fv = _to_float(raw)
        if fv is None or not math.isfinite(fv):
            nf_rh.append(lbl)
        elif max_rh is None or fv > max_rh:
            max_rh, max_hyp = fv, lbl

    for fk, fvals in (ro.get("fold_rhat_max") if isinstance(ro.get("fold_rhat_max"), dict) else {}).items():
        if str(fk).strip().lower() in ex_n:
            continue
        pairs = ([(f"{fk}[{i}]", v) for i, v in enumerate(fvals) if i not in ex_i and str(i) not in ex_n] if isinstance(fvals, list)
                 else [(f"{fk}.{sk}", v) for sk, v in fvals.items() if str(sk).strip().lower() not in ex_n] if isinstance(fvals, dict) else [(str(fk), fvals)])
        for lbl, fv in pairs:
            _rec_rh(lbl, fv)

    fold_ess_direct: list[tuple[str, float | None]] = []
    for idx, fi in enumerate(ro.get("folds") if isinstance(ro.get("folds"), list) else []):
        if not isinstance(fi, dict) or idx in ex_i or fi.get("excluded") is True or fi.get("degenerate") is True or str(fi.get("status") or "").strip().lower() in ("excluded", "degenerate"):
            continue
        fn = str(fi.get("fold") or fi.get("origin") or f"fold_{idx}")
        if fn.strip().lower() in ex_n:
            continue
        if fi.get("crashed") is True or str(fi.get("status") or "").strip().lower() in ("crashed", "error", "failed"):
            hard.append(f"rolling-origin fold ESS crashed on '{fn}'")
        for rk in ("rhat_max", "max_rhat", "rhat", "psrf_max"):
            if fi.get(rk) is not None:
                _rec_rh(fn, fi[rk])
        for ek in ("ess", "min_ess", "fold_ess", "posterior_ess"):
            if fi.get(ek) is not None:
                fold_ess_direct.append((fn, _to_float(fi[ek])))

    if nf_rh and stage == "cal":
        hard.append(f"non-converged rolling-origin fold posterior: non-finite fold R-hat at {', '.join(nf_rh[:3])}")
    if max_rh is not None:
        metrics["max_rolling_fold_rhat"] = round(max_rh, 4)
        if max_rh > 1.20:
            (hard if stage == "cal" else warn).append(f"unconverged rolling-origin fold posterior: max fold R-hat={max_rh:.3f} (>1.20) on '{max_hyp}'")
        elif max_rh > 1.05:
            warn.append(f"borderline rolling-origin fold R-hat={max_rh:.3f} (>1.05, <=1.20) on '{max_hyp}'")
    if (bad_fe := [nm for nm, v in fold_ess_direct if v is None or not math.isfinite(v)]):
        hard.append(f"rolling-origin fold ESS non-finite at {', '.join(bad_fe[:3])}")
    fin_fe = [(nm, float(v)) for nm, v in fold_ess_direct if v is not None and math.isfinite(v)]

    if not isinstance(est := cal_doc.get("ensemble_stacking"), dict):
        if fin_fe:
            fnm, fmin = min(fin_fe, key=lambda x: x[1])
            metrics["min_rolling_fold_ess"] = round(fmin, 2)
            if fmin < 20.0:
                hard.append(f"critically low rolling-origin fold ESS={fmin:.1f} (<20) on '{fnm}'")
            elif fmin < 200.0:
                warn.append(f"low rolling-origin fold ESS={fmin:.1f} (>=20, <200) on '{fnm}'; disclose rolling-fold Monte Carlo caveat")
        return

    w_map = est.get("weights") if isinstance(est.get("weights"), dict) else {}
    w_vals = [float(v) for v in w_map.values() if _to_float(v) is not None and float(v) > 0.0]
    eff_n = round(1.0 / max(sum(v * v for v in w_vals), 1e-12), 3) if w_vals else _to_float(est.get("effective_n_models"))
    min_fe = _to_float(est.get("min_fold_ess_observed"))
    n_ex, n_tot, n_use = _parse_nonneg_int(est.get("n_degenerate_rows_excluded"), "n_degenerate_rows_excluded", hard), _parse_nonneg_int(est.get("n_rows_total"), "n_rows_total", hard), _parse_nonneg_int(est.get("n_rows_used"), "n_rows_used", hard)
    for lbl, nv in (("n_degenerate_rows_excluded", n_ex), ("n_rows_used", n_use)):
        if n_tot is not None and nv is not None and nv > n_tot:
            hard.append(f"invalid ensemble_stacking count '{lbl}'={nv} exceeds n_rows_total={n_tot}")
    n_ex_i, n_tot_i = n_ex or 0, n_tot or 0
    n_use_eff = n_use if n_use is not None else (max(0, n_tot - n_ex_i) if n_tot is not None else None)
    if min_fe is None and n_ex_i == 0 and fin_fe:
        min_fe = min(v for _, v in fin_fe)
    metrics["ensemble_stacking_audit"] = {"n_models": len(w_map), "n_nonzero_weights": sum(1 for v in w_vals if v > 1e-6), "effective_n_models": eff_n, "min_fold_ess": round(min_fe, 2) if min_fe is not None else None, "max_fold_rhat": round(max_rh, 4) if max_rh is not None else None, "n_rows_total": n_tot, "n_rows_used": n_use_eff, "n_degenerate_rows_excluded": n_ex_i, "stacking_reliability": est.get("stacking_reliability")}
    if len(w_map) >= 2 and n_tot is not None and n_tot > 0:
        if n_use_eff == 0:
            hard.append(f"no usable rolling-origin folds for ensemble_stacking: 0/{n_tot} rows survived (excluded={n_ex_i}/{n_tot})")
        elif stage == "cal" and n_tot >= 2 and n_use_eff is not None and (n_use_eff / n_tot) < 0.50:
            hard.append(f"degenerate rolling-origin stacking: only {n_use_eff}/{n_tot} usable rows (<50%; excluded={n_ex_i}/{n_tot})")
    if len(w_map) >= 2:
        heavy = bool(n_ex_i > 0 and n_tot_i > 0 and (n_ex_i / n_tot_i) >= (1.0 / 3.0))
        if min_fe is not None and min_fe < 20.0 and eff_n is not None and eff_n <= 1.05 and (n_ex_i == 0 or (stage == "cal" and heavy)):
            hard.append(f"degenerate rolling-origin stacking collapse: min fold ESS={min_fe:.1f} (<20; excluded={n_ex_i}/{n_tot_i}) produced 1.0/0.0 weights (effective_n_models={eff_n:.2f})")
        elif min_fe is not None and min_fe < 20.0 and n_ex_i == 0:
            hard.append(f"critically low rolling-origin fold ESS={min_fe:.1f} (<20) in ensemble_stacking")
        elif min_fe is not None and min_fe < 200.0 and n_ex_i == 0:
            warn.append(f"low rolling-origin fold ESS={min_fe:.1f} (>=20, <200) in ensemble_stacking; disclose rolling-fold Monte Carlo caveat")
        if est.get("stacking_collapse_warning"):
            warn.append(str(est["stacking_collapse_warning"]))
        elif eff_n is not None and eff_n <= 1.05:
            warn.append(f"ensemble_stacking collapsed to single model (effective_n_models={eff_n:.2f}, weights={w_map})")


def check_calibration_and_holdout(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, sealed_preholdout: bool = False, stage: str = "full", is_deep: bool = False,
) -> None:
    fit_p, cal_p = app_dir / "output" / "calibration_fit.csv", app_dir / "output" / "calibration.json"
    if not fit_p.is_file():
        return
    rows = _load_csv_rows(fit_p)
    metrics["n_cal_fit_rows"] = len(rows)
    if len(rows) < 2:
        hard.append(f"calibration_fit.csv has only {len(rows)} row(s)")
        return
    ho_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in HOLDOUT_SPLIT_ALIASES]
    tr_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in ("train", "fit", "calibration", "in_sample")]
    ro_rows = [r for r in rows if (sp := str(r.get("split") or "").strip().lower()) in ("rolling_origin", "rolling", "cv", "backtest") or sp.startswith(("rolling_", "ro_", "backtest_", "cv_"))]
    metrics["cal_splits"], metrics["n_train_rows"], metrics["n_holdout_rows"] = sorted({str(r.get("split") or "").strip().lower() for r in rows if r.get("split")}), len(tr_rows), len(ho_rows)
    if ro_rows:
        metrics["n_rolling_origin_rows"] = len(ro_rows)

    cal_doc = doc if isinstance(doc := _safe_read_json(cal_p), dict) else {}
    ho_usable, tr_usable = [r for r in ho_rows if _usable_row(r)], [r for r in tr_rows if _usable_row(r)]
    metrics["n_train_usable_rows"], metrics["n_holdout_usable_rows"] = len(tr_usable), len(ho_usable)
    has_non_temp = any(_has_benchmark_struct(cal_doc.get(k)) for k in ("cross_sectional_validation", "external_benchmarks", "benchmark_replay", "empirical_benchmarks"))
    is_phase2_recal = (
        isinstance(metrics.get("intervention_contract"), dict)
        and str(metrics["intervention_contract"].get("study_phase") or "").strip().lower() == "phase2_unblinded_recalibration"
    )
    if sealed_preholdout and stage == "cal":
        if not [r for r in ro_rows if _usable_row(r)] and not has_non_temp:
            hard.append("sealed pre-holdout Stage 2a missing pre-holdout out-of-sample checks (rolling_origin rows or external/benchmark validation)")
        if ho_usable:
            warn.append(f"sealed pre-holdout Stage 2a unexpectedly emitted {len(ho_usable)} split='holdout' row(s) before unlock")
    elif not ho_usable and not _has_numeric_holdout_struct(cal_doc.get("holdout")) and not _has_numeric_holdout_struct(_safe_read_json(app_dir / "output" / "holdout_eval.json")):
        if is_phase2_recal and ([r for r in ro_rows if _usable_row(r)] or has_non_temp):
            metrics["phase2_unblinded_recalibration_oos_via_rolling_or_benchmark"] = True
        else:
            hard.append("no usable numeric out-of-sample holdout rows found in calibration_fit.csv (split='holdout'), calibration.json['holdout'], or output/holdout_eval.json")
    if not tr_usable:
        hard.append("calibration_fit.csv has 0 usable numeric training rows (split='train')")

    tr_primary, n_tr_c = _primary_rows(tr_rows)
    ho_primary, n_ho_c = _primary_rows(ho_rows)
    ro_primary, _ = _primary_rows(ro_rows)
    if n_tr_c or n_ho_c:
        metrics["n_companion_hypothesis_streams_deduped"] = max(n_tr_c, n_ho_c)
    tr_wape, ho_wape, ro_wape = _wape(tr_primary), _wape(ho_primary), _wape(ro_primary)
    if tr_wape is not None:
        metrics["train_wape"] = round(tr_wape, 4)
    if ho_wape is not None:
        metrics["holdout_wape"] = round(ho_wape, 4)
        if ho_wape > 0.50:
            warn.append(f"high holdout WAPE={ho_wape:.3f} (>0.50)")

    ro_usable = _audit_rolling_origin(ro_primary, ro_wape, hard, warn, metrics, tr_primary=tr_primary)
    _audit_training_streams_and_panels(tr_primary, tr_wape, hard, warn, metrics)
    _audit_holdout_streams(ho_primary, warn, metrics, tr_primary=tr_primary, cal_doc=cal_doc)
    w_map = _audit_convergence_and_prelock(cal_doc, hard, warn, metrics, stage=stage, is_deep=is_deep)
    _audit_step_halving(cal_doc, app_dir, w_map, hard, warn, metrics)
    _audit_identifiability_and_saturation(cal_doc, app_dir, tr_primary, tr_usable, ro_usable, tr_wape, ro_wape, hard, warn, metrics)
    if isinstance(seal_aud := _safe_read_json(app_dir / "output" / "holdout_seal_audit.json"), dict):
        if seal_aud.get("predictions_unchanged") is False:
            hard.append("pre-unlock holdout prediction file was modified or deleted after holdout unlock (predictions_unchanged=False)")
    _audit_ensemble_stacking(cal_doc, hard, warn, metrics, stage=stage)
    rep_summary: list[dict[str, Any]] = []
    exp_n_map, exp_ids_map = _infer_expected_replicate_specs(cal_doc)
    _scan_json_replicate_balance(
        cal_doc, "output/calibration.json", hard, rep_summary,
        fallback_expected_n=exp_n_map, fallback_expected_ids=exp_ids_map,
    )
    _scan_posterior_files_replicate_balance(
        app_dir, hard, rep_summary, file_mode="cal",
        expected_n_replicates=exp_n_map, expected_ids=exp_ids_map,
    )
    if rep_summary:
        metrics["calibration_replicate_balance"] = rep_summary[:10]


def check_calibration_stage_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    for fp in (app_dir / "output" / "calibration.json", app_dir / "output" / "calibration_fit.csv"):
        if not fp.is_file() or fp.stat().st_size == 0:
            hard.append(f"missing or empty Stage-2a calibration deliverable: {fp.relative_to(app_dir)}")
    pngs = sorted((app_dir / "output").glob("*.png")) if (app_dir / "output").is_dir() else []
    cal_pngs = [p for p in pngs if re.search(r"cal|fit|holdout|fig1", p.name, re.I)]
    metrics["cal_pngs"] = [p.name for p in (cal_pngs or pngs)[:4]]
    if not pngs:
        hard.append("missing Stage-2a calibration/holdout diagnostic figure (output/fig1_calibration_holdout.png)")
