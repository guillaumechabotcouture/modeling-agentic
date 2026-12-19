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
    _CORE_PROD_BLOCKS,
    _ESS_KEYS,
    _HIST_ATTEMPT_KEYS,
    _IDENT_BLOCK_SIGNAL_KEYS,
    _IDENT_META_KEYS,
    _POST_UNLOCK_REPLAY_SKIP_KEYS,
    _REJECTED_HYP_CONTAINER_KEYS,
    _RHAT_KEYS,
    _SYNTH_ESS_KEYS,
    _audit_contracted_sweep_variance,
    _build_target_matcher,
    _collect_fork_invariance,
    _detect_workspace_v352,
    _detect_workspace_v45,
    _extract_declared_ordering_constraints,
    _first_finite_float,
    _is_holdout_key_name,
    _is_signed_metric,
    _is_superseded_hist_key,
    _load_csv_rows,
    _load_draw_columns_from_output,
    _match_target_name,
    _safe_read_json,
    _safe_read_yaml,
    _sha256,
    _to_float,
)
from v3._contract_utils import (
    has_symlink_component as _has_symlink_component,
    normalize_csv_row as _normalize_csv_row,
    row_ci_get as _row_ci_get,
)
from v3._verifier.policy import _scan_dict_tail_explosion
from v3.lib.fit_contract import (
    _row_is_explicit_missing,
    compute_group_aware_wape,
    detect_derived_summary_rows,
    is_primary_model_row,
    load_observation_provenance,
    load_stream_metadata,
    normalize_rows_for_unit_scale,
)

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
_HIST_ATTEMPT_STATUSES = frozenset({"superseded", "rejected", "failed_attempt"})
_WALL_STOP_RE = re.compile(r"(?:max[\s_-]*wall|wall[\s_-]*clock|time[\s_-]*out|timed[\s_-]*out|deadline|time[\s_-]*limit)", re.I)
_WALL_STOP_NEG_PREFIX_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:no|not|without|never|before)(?:[\s_-]+(?:the|a|an|any|hitting|reaching))?[\s_-]{0,3}$",
    re.I,
)
_WALL_STOP_NEG_SUFFIX_RE = re.compile(
    r"^[\s_-]{0,3}(?:not[\s_-]+(?:reached|hit|exceeded|triggered)|false|none|0)(?:$|[^a-z0-9])",
    re.I,
)


def _extract_wall_stop_reason(raw: Any) -> str | None:
    """Return normalized wall-clock/timeout stop string iff non-negated, else `None`."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        text = raw.strip()
    elif isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw if x is not None and not isinstance(x, bool) and str(x).strip()]
        text = "; ".join(parts)
    else:
        return None
    if not text:
        return None
    for m in _WALL_STOP_RE.finditer(text):
        prefix = text[max(0, m.start() - 28) : m.start()]
        suffix = text[m.end() : min(len(text), m.end() + 28)]
        if not _WALL_STOP_NEG_PREFIX_RE.search(prefix) and not _WALL_STOP_NEG_SUFFIX_RE.search(suffix):
            return text
    return None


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
    return _to_float(_row_ci_get(r, ("observed",))), _to_float(_row_ci_get(r, ("modeled", "predicted")))


def _usable_row(r: dict[str, str]) -> bool:
    if _row_is_explicit_missing(r):
        return False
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
        if not is_primary_model_row(r):
            skipped.add(str(r.get("metric") or "").strip() + ":" + str(r.get("model") or r.get("hypothesis") or "member"))
            continue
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


def _norm_period_key(val: Any) -> str:
    """Canonicalize period identifiers so '2021' and '2021.0' match while ISO dates stay zero-padded."""
    s = str(val or "").strip()
    if not s:
        return ""
    if (fv := _to_float(s)) is not None and math.isfinite(fv):
        if abs(fv - round(fv)) <= 1e-9:
            return str(int(round(fv)))
        return f"{fv:.8f}".rstrip("0").rstrip(".")
    if (m := _ISO_YM_RE.match(s)):
        yr, mo = int(m.group(1)), int(m.group(2))
        if m.group(3):
            return f"{yr:04d}-{mo:02d}-{int(m.group(3)):02d}"
        return f"{yr:04d}-{mo:02d}"
    return s.lower()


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


def _host_rolling_persistence_and_wis(
    ro_usable: list[dict[str, str]],
    tr_primary: list[dict[str, str]],
    *,
    stream_meta: dict[str, dict[str, Any]] | None = None,
    scoring_contract: dict[str, Any] | None = None,
) -> tuple[float | None, float | None, float | None, int, int, float | None]:
    """Host-computed persistence WAPE, model WAPE, 95% CI coverage, coverage/scored counts, and unit-invariant WIS ratio."""
    tr_series: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for r, _gk, sc_tr in normalize_rows_for_unit_scale(tr_primary, stream_meta=stream_meta):
        obs, _ = _obs_mod(r)
        per = _parse_period_num(_row_ci_get(r, ("period", "year", "date")))
        if obs is None or per is None or not (math.isfinite(obs) and math.isfinite(per)):
            continue
        k = (str(_row_ci_get(r, ("metric",)) or "").strip().lower(), str(_row_ci_get(r, ("stratum",)) or "").strip().lower())
        tr_series.setdefault(k, []).append((per, obs * sc_tr))
    for v in tr_series.values():
        v.sort(key=lambda x: x[0])

    # Group by (split, metric, stratum) so multi-year folds anchor carry-forward at the fold origin (< min_period)
    ro_scaled = normalize_rows_for_unit_scale(ro_usable, stream_meta=stream_meta)
    fold_min_p: dict[tuple[str, str, str], float] = {}
    for r, _gk, _sc in ro_scaled:
        per = _parse_period_num(_row_ci_get(r, ("period", "year", "date")))
        if per is None or not math.isfinite(per):
            continue
        gk = (
            str(_row_ci_get(r, ("split",)) or "").strip().lower(),
            str(_row_ci_get(r, ("metric",)) or "").strip().lower(),
            str(_row_ci_get(r, ("stratum",)) or "").strip().lower(),
        )
        if gk not in fold_min_p or per < fold_min_p[gk]:
            fold_min_p[gk] = per

    matched_pers_rows: list[dict[str, Any]] = []
    matched_model_rows: list[dict[str, Any]] = []
    matched_pers_anchors: list[float] = []
    for r, _gk, sc_ro in ro_scaled:
        obs, mod = _obs_mod(r)
        per = _parse_period_num(_row_ci_get(r, ("period", "year", "date")))
        if obs is None or mod is None or per is None or not (math.isfinite(obs) and math.isfinite(mod) and math.isfinite(per)):
            continue
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        mk = str(_row_ci_get(r, ("metric",)) or "").strip().lower()
        sk = str(_row_ci_get(r, ("stratum",)) or "").strip().lower()
        hist = tr_series.get((mk, sk))
        if not hist:
            continue
        cutoff = fold_min_p.get((sp, mk, sk), per) if sp not in ("rolling_origin", "rolling", "cv", "backtest") else per
        prev_vals = [val for tp, val in hist if tp < cutoff]
        if not prev_vals:
            continue
        # Convert normalized anchor back to rolling row's native scale so train=percent vs rolling=fraction stays exact
        pers_native = prev_vals[-1] / sc_ro if sc_ro > 0.0 else prev_vals[-1]
        matched_model_rows.append(dict(r))
        matched_pers_rows.append({**r, "modeled": pers_native, "predicted": pers_native})
        matched_pers_anchors.append(prev_vals[-1])
    if len(matched_model_rows) < max(4, int(0.6 * len(ro_usable))):
        return None, None, None, 0, 0, None
    pers_info = compute_group_aware_wape(matched_pers_rows, stream_meta=stream_meta, scoring_contract=scoring_contract)
    mod_info = compute_group_aware_wape(matched_model_rows, stream_meta=stream_meta, scoring_contract=scoring_contract)

    # Evaluate coverage and dimensionless within-group WIS-to-persistence ratio strictly on the scored matched rows
    # (same row population and unit groups as compute_group_aware_wape). Require valid ordered intervals on EVERY
    # scored matched row before granting a WIS ratio so selective omission of missed intervals can never pass.
    tagged_rows = [{**r, "__host_match_idx__": i} for i, r in enumerate(matched_model_rows)]
    scored_tagged, _ = detect_derived_summary_rows(tagged_rows, stream_meta=stream_meta)
    scored_scaled = normalize_rows_for_unit_scale(scored_tagged, stream_meta=stream_meta)
    n_scored_matched = len(scored_scaled)
    cov_hits = 0
    cov_n = 0
    group_wis_sum: dict[str, float] = {}
    group_pers_sum: dict[str, float] = {}
    for r, gkey, sc_ro in scored_scaled:
        m_idx = int(r["__host_match_idx__"])
        obs, mod = _obs_mod(r)
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        lo = _to_float(_row_ci_get(r, ("ci_low", "modeled_low", "lower")))
        hi = _to_float(_row_ci_get(r, ("ci_high", "modeled_high", "upper")))
        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and hi >= lo:
            cov_n += 1
            if lo <= obs <= hi:
                cov_hits += 1
            # Bracher et al. (2021) single-95%-interval WIS (alpha=0.05) inside each compatible unit group
            o_s, m_s, lo_s, hi_s = obs * sc_ro, mod * sc_ro, lo * sc_ro, hi * sc_ro
            wis_i = (0.5 * abs(m_s - o_s) + 0.025 * (hi_s - lo_s) + max(lo_s - o_s, 0.0) + max(o_s - hi_s, 0.0)) / 1.5
            pers_abs_i = abs(matched_pers_anchors[m_idx] - o_s)
            group_wis_sum[gkey] = group_wis_sum.get(gkey, 0.0) + wis_i
            group_pers_sum[gkey] = group_pers_sum.get(gkey, 0.0) + pers_abs_i

    cov_frac = (cov_hits / cov_n) if cov_n > 0 else None
    wis_ratio: float | None = None
    if n_scored_matched > 0 and cov_n == n_scored_matched and group_wis_sum:
        group_ratios: dict[str, float] = {}
        for gkey in sorted(group_wis_sum):
            w_s = group_wis_sum[gkey]
            p_s = group_pers_sum.get(gkey, 0.0)
            if p_s > 1e-12:
                group_ratios[gkey] = w_s / p_s
            elif w_s <= 1e-12:
                group_ratios[gkey] = 0.0
            else:
                group_ratios[gkey] = float("inf")
        if any(not math.isfinite(v) for v in group_ratios.values()):
            wis_ratio = float("inf")
        elif len(group_ratios) == 1:
            wis_ratio = next(iter(group_ratios.values()))
        else:
            # Combine dimensionless per-group WIS ratios with the exact scoring_contract weights (unit-scale invariant!)
            sc_map = scoring_contract if isinstance(scoring_contract, dict) else {}
            agg_rule = str(sc_map.get("aggregation_rule") or "").strip().lower()
            raw_w_in = sc_map.get("group_weights") if isinstance(sc_map.get("group_weights"), dict) else {}
            raw_w: dict[str, float] = {}
            for wk, wv in raw_w_in.items():
                wf = _to_float(wv)
                if wf is None or not math.isfinite(wf) or wf <= 0.0:
                    continue
                wkl = str(wk).strip().lower()
                if wkl in ("proportion:fraction", "proportion:percent", "proportion_fraction", "proportion_percent"):
                    wkl = "proportion"
                raw_w.setdefault(wkl, wf)
            if agg_rule == "weighted_group_mean" and raw_w and all(gk.lower() in raw_w for gk in group_ratios):
                w_tot = sum(raw_w[gk.lower()] for gk in group_ratios)
                wis_ratio = sum(group_ratios[gk] * raw_w[gk.lower()] for gk in group_ratios) / w_tot
            else:
                wis_ratio = statistics.fmean(group_ratios.values())
    return pers_info["gate_wape_exact"], mod_info["gate_wape_exact"], cov_frac, cov_n, n_scored_matched, wis_ratio


def _host_rolling_persistence_wape(
    ro_usable: list[dict[str, str]],
    tr_primary: list[dict[str, str]],
    *,
    stream_meta: dict[str, dict[str, Any]] | None = None,
    scoring_contract: dict[str, Any] | None = None,
) -> tuple[float | None, float | None]:
    """Host-computed carry-forward persistence WAPE and matched-row model WAPE using the shared grouping contract."""
    p_wape, m_wape, _, _, _, _ = _host_rolling_persistence_and_wis(
        ro_usable, tr_primary, stream_meta=stream_meta, scoring_contract=scoring_contract,
    )
    return p_wape, m_wape


def _audit_rolling_origin(
    ro_primary: list[dict[str, str]], ro_wape: float | None, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *,
    tr_primary: list[dict[str, str]] | None = None,
    stream_meta: dict[str, dict[str, Any]] | None = None,
    scoring_contract: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    ro_usable = [r for r in ro_primary if _usable_row(r)]
    if len(ro_usable) < 4:
        return ro_usable
    if ro_wape is not None:
        metrics["rolling_origin_wape"] = round(ro_wape, 4)
    col_frac = 0.0
    # Unit-aware collapse eligibility: normalize percentage-encoded proportions to [0, 1] before applying the
    # `observed > 2.0` count threshold so fraction vs percent encoding cannot flip the collapse gate (#546).
    nz_pos: list[tuple[float, float]] = []
    for r, gkey, sc in normalize_rows_for_unit_scale(ro_usable, stream_meta=stream_meta):
        o, m = _obs_mod(r)
        if o is None or m is None:
            continue
        o_eff = o * sc if gkey == "proportion" else o
        m_eff = m * sc if gkey == "proportion" else m
        if o_eff > 2.0:
            nz_pos.append((o_eff, m_eff))
    if len(nz_pos) >= 3:
        n_col = sum(1 for o, m in nz_pos if m <= 0.10 * o)
        col_frac = n_col / len(nz_pos)
        metrics["rolling_origin_zero_collapse_frac"] = round(col_frac, 3)
        if col_frac >= 0.40:
            hard.append(f"rolling-origin forecast collapse: {n_col}/{len(nz_pos)} ({100.0 * col_frac:.0f}%) non-zero rolling forecasts <=10% of observed (rolling WAPE={ro_wape if ro_wape is not None else -1:.3f})")
        elif col_frac >= 0.25:
            warn.append(f"rolling-origin under-prediction collapse on {n_col}/{len(nz_pos)} non-zero fold points")
    ro_strata = {s for r in ro_usable if (s := str(r.get("stratum") or "").strip()) and s.lower() not in ("national", "all", "total")}
    # Compute dimensionless volatility (CV and dynamic range) strictly WITHIN each (metric, stratum) stream
    # so incompatible units or fraction-vs-percent encodings never distort rolling-origin threshold selection (#546).
    ro_obs_by_stream: dict[tuple[str, str], list[float]] = {}
    for r, gkey, sc in normalize_rows_for_unit_scale(ro_usable, stream_meta=stream_meta):
        v = _to_float(_row_ci_get(r, ("observed",)))
        if v is not None and math.isfinite(v):
            sk = (str(_row_ci_get(r, ("metric",)) or "").strip().lower(), str(_row_ci_get(r, ("stratum",)) or "").strip().lower())
            ro_obs_by_stream.setdefault(sk, []).append(v * sc if gkey == "proportion" else v)
    stream_cvs: list[float] = []
    stream_dyn_ranges: list[float] = []
    for vals in ro_obs_by_stream.values():
        if len(vals) >= 3 and abs(mean_s := statistics.fmean(vals)) > 1e-12:
            stream_cvs.append(statistics.pstdev(vals) / abs(mean_s))
        pos_s = [abs(x) for x in vals if abs(x) > 0.0]
        if len(pos_s) >= 2:
            stream_dyn_ranges.append(max(pos_s) / max(min(pos_s), 1e-12))
    ro_cv = max(stream_cvs) if stream_cvs else 0.0
    dyn_range = max(stream_dyn_ranges) if stream_dyn_ranges else 1.0
    host_naive_wape, matched_ro_wape, ro_cov_95, ro_cov_n, ro_scored_matched_n, ro_wis_ratio = (
        _host_rolling_persistence_and_wis(ro_usable, tr_primary, stream_meta=stream_meta, scoring_contract=scoring_contract)
        if tr_primary
        else (None, None, None, 0, 0, None)
    )
    if host_naive_wape is not None:
        metrics["rolling_origin_host_persistence_wape"] = round(host_naive_wape, 4)
    if ro_cov_95 is not None:
        metrics["rolling_origin_cov95"] = round(ro_cov_95, 4)
    if ro_wis_ratio is not None and math.isfinite(ro_wis_ratio):
        metrics["rolling_origin_wis_persistence_ratio"] = round(ro_wis_ratio, 4)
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
    # v4.8.3: Small-denominator extreme regime crashes (where carry-forward persistence WAPE >= 2.0):
    # if the model cuts persistence error by >=50% on WAPE AND beats persistence on unit-invariant
    # within-group WIS (<=0.80) with valid ordered intervals on EVERY scored matched row and calibrated
    # 95% coverage (>=0.70 across >=4 rows), downgrade WAPE > 1.25 to a caveat warning instead of hard-blocking.
    # True blowouts or selective interval omissions remain 100% hard-blocked.
    is_extreme_crash_skilled = (
        host_naive_wape is not None
        and host_naive_wape >= 2.0
        and matched_ro_wape is not None
        and ro_wape is not None
        and matched_ro_wape <= 0.50 * host_naive_wape
        and ro_wape <= 0.50 * host_naive_wape
        and col_frac < 0.40
        and ro_scored_matched_n >= 4
        and ro_cov_n == ro_scored_matched_n
        and ro_cov_95 is not None
        and ro_cov_95 >= 0.70
        and ro_wis_ratio is not None
        and math.isfinite(ro_wis_ratio)
        and ro_wis_ratio <= 0.80
    )
    if ro_wape is not None:
        if is_extreme_crash_skilled and ro_wape > 0.75:
            metrics["rolling_origin_extreme_crash_skilled"] = True
            warn.append(
                f"elevated rolling-origin WAPE={ro_wape:.3f} on extreme small-denominator regime crash "
                f"(host persistence WAPE={host_naive_wape:.3f}), beating persistence by "
                f"{100.0 * (1.0 - matched_ro_wape / max(host_naive_wape, 1e-9)):.0f}% on WAPE and WIS "
                f"(95% coverage={100.0 * (ro_cov_95 or 0.0):.0f}% across {ro_cov_n} rows); disclose directional regime-crash caveat"
            )
        elif not is_vol_panel and not is_vol_regime_skilled and ro_wape > 0.75:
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


def _audit_training_streams_and_panels(
    tr_primary: list[dict[str, str]], tr_wape: float | None, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, stream_meta: dict[str, dict[str, Any]] | None = None,
) -> None:
    tr_by_stream: dict[str, list[tuple[float | None, float, float, float | None, float | None]]] = {}
    for r, _gk, sc in normalize_rows_for_unit_scale(tr_primary, stream_meta=stream_meta):
        obs, mod = _obs_mod(r)
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met, strat = str(_row_ci_get(r, ("metric",)) or "metric").strip(), str(_row_ci_get(r, ("stratum",)) or "").strip()
        key = f"{met}[{strat}]" if (strat and strat.lower() not in ("national", "all", "total")) else met
        lo_v = _to_float(_row_ci_get(r, ("ci_low", "modeled_low", "lower")))
        hi_v = _to_float(_row_ci_get(r, ("ci_high", "modeled_high", "upper")))
        tr_by_stream.setdefault(key, []).append((
            _to_float(_row_ci_get(r, ("period", "year"))),
            obs * sc,
            mod * sc,
            lo_v * sc if lo_v is not None else None,
            hi_v * sc if hi_v is not None else None,
        ))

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
            warn.append(
                f"low-amplitude / phase-attenuated fit on volatile training series '{sk}': "
                f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f}, peak_ratio={peak_ratio:.2f} (audit in Stage 2a.5 visual critic)"
            )

        if med_pi is not None and med_pi > 12.0 and (med_rw is None or med_rw > 4.0):
            warn.append(f"wide predictive noise band on '{sk}': median 95% PI width ratio = {med_pi:.1f}x (train WAPE={wape_tr:.3f})")

    for bm, pt in sorted(panel_tallies.items()):
        if (nt := pt["total"]) < 4:
            continue
        for k, msg in (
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
    *,
    equal_group_wape: float | None = None,
    stream_meta: dict[str, dict[str, Any]] | None = None,
    scoring_contract: dict[str, Any] | None = None,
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

    ho_by: dict[tuple[str, str], list[tuple[float, float, float, dict[str, str]]]] = {}
    for r in ho_primary:
        obs, mod = _obs_mod(r)
        per = _parse_period_num(r.get("period") if r.get("period") not in (None, "") else r.get("year"))
        if obs is None or mod is None or per is None or not (math.isfinite(obs) and math.isfinite(mod) and math.isfinite(per)):
            continue
        k = (str(r.get("metric") or "").strip().lower(), str(r.get("stratum") or "").strip().lower())
        ho_by.setdefault(k, []).append((float(per), float(obs), float(mod), r))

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
    rows_mod: list[dict[str, str]] = []
    rows_fl: list[dict[str, str]] = []
    rows_tr: list[dict[str, str]] = []
    rows_pre_mod: list[dict[str, str]] = []
    rows_fp: list[dict[str, str]] = []
    rows_ptr: list[dict[str, str]] = []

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
        for p, o, m, orig_r in ho_pts:
            t_pred = (ols_full[0] + ols_full[1] * p) if ols_full is not None else last_val
            if nonneg_series:
                t_pred = max(0.0, t_pred)
            s_obs += abs(o)
            s_mod += abs(m - o)
            s_fl += abs(last_val - o)
            s_tr += abs(t_pred - o)
            rows_mod.append({**orig_r, "observed": repr(o), "modeled": repr(m)})
            rows_fl.append({**orig_r, "observed": repr(o), "modeled": repr(last_val)})
            rows_tr.append({**orig_r, "observed": repr(o), "modeled": repr(t_pred)})
            if pre_anchor_v is not None:
                pt_pred = (ols_pre[0] + ols_pre[1] * p) if ols_pre is not None else pre_anchor_v
                if nonneg_series:
                    pt_pred = max(0.0, pt_pred)
                s_fp += abs(pre_anchor_v - o)
                s_ptr += abs(pt_pred - o)
                rows_pre_mod.append({**orig_r, "observed": repr(o), "modeled": repr(m)})
                rows_fp.append({**orig_r, "observed": repr(o), "modeled": repr(pre_anchor_v)})
                rows_ptr.append({**orig_r, "observed": repr(o), "modeled": repr(pt_pred)})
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
    raw_m_w = tot_mod / tot_obs
    raw_fl_w = tot_flat_last / tot_obs
    raw_tr_w = tot_trend / tot_obs
    # Score model & naive baselines using the unit-safe group-aware contract so percent-vs-fraction
    # encodings never flip holdout skill or claim confidence tiers (PR #565 review P1 #6).
    g_m_w = compute_group_aware_wape(rows_mod, stream_meta=stream_meta, scoring_contract=scoring_contract)["overall_wape_exact"]
    g_fl_w = compute_group_aware_wape(rows_fl, stream_meta=stream_meta, scoring_contract=scoring_contract)["overall_wape_exact"]
    g_tr_w = compute_group_aware_wape(rows_tr, stream_meta=stream_meta, scoring_contract=scoring_contract)["overall_wape_exact"]
    m_w = float(g_m_w) if g_m_w is not None and math.isfinite(g_m_w) else raw_m_w
    fl_w = float(g_fl_w) if g_fl_w is not None and math.isfinite(g_fl_w) else raw_fl_w
    tr_w = float(g_tr_w) if g_tr_w is not None and math.isfinite(g_tr_w) else raw_tr_w
    out: dict[str, Any] = {
        "n_rows_matched": matched_rows,
        "disruption_declared": has_declared_disruption,
        "model_wape": round(m_w, 4),
        "holdout_pooled_wape": round(raw_m_w, 4),
        "flat_last_train_wape": round(fl_w, 4),
        "linear_trend_wape": round(tr_w, 4),
        "beats_flat_last_train": bool(m_w < fl_w - 1e-9),
        "beats_linear_trend": bool(m_w < tr_w - 1e-9),
        "streams": per_stream,
    }
    if equal_group_wape is not None and math.isfinite(equal_group_wape):
        out["holdout_equal_group_wape"] = round(float(equal_group_wape), 4)
    elif g_m_w is not None and math.isfinite(g_m_w):
        out["holdout_equal_group_wape"] = round(float(g_m_w), 4)
    if per_stream:
        out["equal_stream_model_wape"] = round(statistics.fmean(s["model_wape"] for s in per_stream.values()), 4)
        out["equal_stream_flat_last_train_wape"] = round(statistics.fmean(s["flat_last_train_wape"] for s in per_stream.values()), 4)
        out["equal_stream_linear_trend_wape"] = round(statistics.fmean(s["linear_trend_wape"] for s in per_stream.values()), 4)
        out["equal_stream_beats_flat_last_train"] = bool(out["equal_stream_model_wape"] < out["equal_stream_flat_last_train_wape"] - 1e-9)
    if has_declared_disruption and anchor_periods and pre_obs > 1e-12:
        raw_pm_w = pre_mod / pre_obs
        raw_fp_w = tot_flat_pre / pre_obs
        raw_ptr_w = tot_pre_trend / pre_obs
        g_pm_w = compute_group_aware_wape(rows_pre_mod, stream_meta=stream_meta, scoring_contract=scoring_contract)["overall_wape_exact"] if rows_pre_mod else None
        g_fp_w = compute_group_aware_wape(rows_fp, stream_meta=stream_meta, scoring_contract=scoring_contract)["overall_wape_exact"] if rows_fp else None
        g_ptr_w = compute_group_aware_wape(rows_ptr, stream_meta=stream_meta, scoring_contract=scoring_contract)["overall_wape_exact"] if rows_ptr else None
        pm_w = float(g_pm_w) if g_pm_w is not None and math.isfinite(g_pm_w) else raw_pm_w
        fp_w = float(g_fp_w) if g_fp_w is not None and math.isfinite(g_fp_w) else raw_fp_w
        ptr_w = float(g_ptr_w) if g_ptr_w is not None and math.isfinite(g_ptr_w) else raw_ptr_w
        out["pre_disruption_anchor_periods"] = sorted(anchor_periods)[:6]
        out["pre_disruption_model_wape"] = round(pm_w, 4)
        out["flat_pre_disruption_wape"] = round(fp_w, 4)
        out["pre_disruption_trend_wape"] = round(ptr_w, 4)
        out["beats_flat_pre_disruption"] = bool(pm_w < fp_w - 1e-9)
        out["beats_pre_disruption_trend"] = bool(pm_w < ptr_w - 1e-9)
    return out


def _sanitize_json_summary(val: Any, *, _depth: int = 0) -> Any:
    """Bound and sanitize agent-written JSON payloads so NaN/Inf or huge nested blobs cannot pollute verifier metrics."""
    if _depth > 3:
        return None
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        return val[:200]
    if isinstance(val, dict):
        return {str(k)[:80]: _sanitize_json_summary(v, _depth=_depth + 1) for k, v in list(val.items())[:12]}
    if isinstance(val, list):
        return [_sanitize_json_summary(v, _depth=_depth + 1) for v in val[:12]]
    return None


def _has_valid_decomp_value(val: Any) -> bool:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return math.isfinite(float(val))
    if isinstance(val, dict) and val:
        return any(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in val.values()
        )
    return False


_GLOBAL_STRATA = frozenset({"", "all", "national", "total", "overall", "country"})


def _norm_stratum_key(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    return "__global__" if s in _GLOBAL_STRATA else s


def _verify_holdout_truth_against_vault(
    app_dir: Path,
    ho_primary: list[dict[str, str]],
    seal_aud: dict[str, Any] | None,
    hard: list[str] | None,
    warn: list[str],
    metrics: dict[str, Any],
) -> list[dict[str, str]]:
    """Cross-check holdout observed values against vault-restored CSVs and observation provenance without schema guessing."""
    data_dir = app_dir / "data_collected"
    ho_metrics_set = {str(r.get("metric") or "").strip().lower() for r in ho_primary if str(r.get("metric") or "").strip()}
    vault_truth_vals: dict[tuple[str, str, str], set[float]] = {}

    if isinstance(seal_aud, dict) and data_dir.is_dir() and not data_dir.is_symlink():
        vault_hashes = seal_aud.get("vault_holdout_file_sha256") if isinstance(seal_aud.get("vault_holdout_file_sha256"), dict) else {}
        data_tampered: list[str] = []
        for rel, exp_sha in sorted(vault_hashes.items()):
            rel_s = str(rel or "").strip().lstrip("/")
            if not rel_s or not isinstance(exp_sha, str) or not exp_sha.strip():
                continue
            fp = data_dir / rel_s
            if _has_symlink_component(fp, data_dir.resolve()) or not fp.is_file():
                data_tampered.append(f"data_collected/{rel_s} (missing)")
                continue
            try:
                if _sha256(fp) != exp_sha.strip().lower():
                    data_tampered.append(f"data_collected/{rel_s} (sha256 mismatch)")
            except OSError:
                data_tampered.append(f"data_collected/{rel_s} (unreadable)")
        if data_tampered:
            dmsg = f"HOLDOUT_DATA_FILE_TAMPERED: vault-restored holdout data file(s) altered after unlock ({'; '.join(data_tampered[:3])})"
            if hard is not None:
                hard.append(dmsg)
            else:
                warn.append(dmsg)

        cand_files: list[str] = []
        for lk in ("stripped_files", "quarantined_files"):
            for item in (seal_aud.get(lk) or ()):
                if isinstance(item, str) and item.strip() and item.strip() not in cand_files:
                    cand_files.append(item.strip())
        for rel in sorted(vault_hashes.keys()):
            if isinstance(rel, str) and rel.strip() and rel.strip() not in cand_files:
                cand_files.append(rel.strip())

        for rel in cand_files:
            if not rel.lower().endswith(".csv"):
                continue
            fp = data_dir / rel
            if _has_symlink_component(fp, data_dir.resolve()) or not fp.is_file():
                continue
            try:
                crows = _load_csv_rows(fp)
            except Exception:
                continue
            if not crows:
                continue
            hdr_low = {str(k).strip().lower(): str(k) for k in crows[0].keys() if k}
            p_col = next((hdr_low[c] for c in ("period", "year", "date", "time", "month", "week") if c in hdr_low), None)
            if p_col is None:
                continue
            s_col = next((hdr_low[c] for c in ("stratum", "region", "province", "state", "subnational", "location", "group", "age_group") if c in hdr_low), None)
            m_col = hdr_low.get("metric")
            v_col = next((hdr_low[c] for c in ("observed", "value", "obs") if c in hdr_low), None)
            wide_cols = [(hl, orig) for hl, orig in hdr_low.items() if hl in ho_metrics_set and orig not in (p_col, s_col, m_col)]
            for cr in crows:
                pkey = _norm_period_key(cr.get(p_col))
                if not pkey:
                    continue
                skey = _norm_stratum_key(cr.get(s_col)) if s_col is not None else "__global__"
                if m_col is not None and v_col is not None:
                    ml = str(cr.get(m_col) or "").strip().lower()
                    fv = _to_float(cr.get(v_col))
                    if ml in ho_metrics_set and fv is not None and math.isfinite(fv):
                        vault_truth_vals.setdefault((ml, skey, pkey), set()).add(float(fv))
                for ml, orig_c in wide_cols:
                    fv = _to_float(cr.get(orig_c))
                    if fv is not None and math.isfinite(fv):
                        vault_truth_vals.setdefault((ml, skey, pkey), set()).add(float(fv))

    # Also cross-check holdout observations registered in output/observation_provenance.json (#544)
    prov_p = app_dir / "output" / "observation_provenance.json"
    prov_truth_vals: dict[tuple[str, str, str], set[float]] = {}
    if prov_p.is_file() and not prov_p.is_symlink():
        try:
            prov_doc = load_observation_provenance(app_dir, allow_holdout=True)
        except Exception:
            prov_doc = {}
        stale_ho: list[str] = []
        for oid, orec in (prov_doc.get("observations_by_id") or {}).items():
            if not isinstance(orec, dict):
                continue
            sp = str(orec.get("split") or "").strip().lower()
            if sp not in HOLDOUT_SPLIT_ALIASES:
                continue
            if orec.get("stale"):
                stale_ho.append(str(oid))
                continue
            ml = str(orec.get("metric") or "").strip().lower()
            skey = _norm_stratum_key(orec.get("stratum"))
            pkey = _norm_period_key(orec.get("period"))
            if not (ml and pkey) or orec.get("transform") or orec.get("formula"):
                continue
            for ref in (orec.get("source_refs") or ()):
                if isinstance(ref, dict) and ref.get("digest_status") == "valid":
                    rv = _to_float(ref.get("raw_value"))
                    if rv is not None and math.isfinite(rv):
                        prov_truth_vals.setdefault((ml, skey, pkey), set()).add(float(rv))
        if stale_ho:
            smsg = f"HOLDOUT_OBS_PROVENANCE_STALE: {len(stale_ho)} holdout observation provenance record(s) have stale/missing source digests ({', '.join(stale_ho[:3])})"
            if hard is not None:
                hard.append(smsg)
            else:
                warn.append(smsg)

    unique_truth: dict[tuple[str, str, str], float] = {}
    for k, vals in vault_truth_vals.items():
        if len(vals) == 1:
            unique_truth[k] = next(iter(vals))
    for k, vals in prov_truth_vals.items():
        if k not in unique_truth and len(vals) == 1:
            unique_truth[k] = next(iter(vals))
    if not unique_truth:
        return ho_primary

    bound_rows: list[dict[str, str]] = []
    obs_tampered_hits: list[str] = []
    n_verified = 0
    for hr in ho_primary:
        obs_v, _ = _obs_mod(hr)
        ml = str(hr.get("metric") or "").strip().lower()
        skey = _norm_stratum_key(hr.get("stratum"))
        pkey = _norm_period_key(hr.get("period") if hr.get("period") not in (None, "") else hr.get("year"))
        raw_obs = unique_truth.get((ml, skey, pkey))
        if raw_obs is None or obs_v is None or not math.isfinite(obs_v):
            bound_rows.append(hr)
            continue
        tol = max(1e-6, 1e-4 * max(abs(raw_obs), 1.0))
        same_scale = abs(obs_v - raw_obs) <= tol
        pct_to_frac = abs(obs_v * 100.0 - raw_obs) <= max(1e-4, 1e-4 * max(abs(raw_obs), 1.0)) and 0.0 <= abs(obs_v) <= 1.0 + 1e-6 and abs(raw_obs) > 1.0
        frac_to_pct = abs(obs_v / 100.0 - raw_obs) <= max(1e-6, 1e-4 * max(abs(raw_obs), 1.0)) and 0.0 <= abs(raw_obs) <= 1.0 + 1e-6 and abs(obs_v) > 1.0
        if same_scale or pct_to_frac or frac_to_pct:
            n_verified += 1
            bound_rows.append(hr)
        else:
            obs_tampered_hits.append(f"{ml}[{skey}@{pkey}]: holdout_fit={obs_v:.4g} vs vault_truth={raw_obs:.4g}")
            bound_rows.append({**hr, "observed": repr(raw_obs)})

    if n_verified > 0:
        metrics["host_holdout_truth_verified_rows"] = n_verified
    if obs_tampered_hits:
        omsg = (
            "LOCKED_HOLDOUT_OBS_TAMPERED: holdout_fit.csv observed value(s) disagree with vault-restored "
            f"holdout data / verified provenance ({'; '.join(obs_tampered_hits[:3])})"
        )
        if hard is not None:
            hard.append(omsg)
        else:
            warn.append(omsg)
    return bound_rows


def _audit_holdout_streams(
    ho_primary: list[dict[str, str]],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    tr_primary: list[dict[str, str]] | None = None,
    cal_doc: dict[str, Any] | None = None,
    app_dir: Path | None = None,
    hard: list[str] | None = None,
    stage: str = "full",
    sealed_preholdout: bool = False,
    locked_contract_path: str | Path | None = None,
    equal_group_wape: float | None = None,
    stream_meta: dict[str, dict[str, Any]] | None = None,
    scoring_contract: dict[str, Any] | None = None,
) -> None:
    seal_aud = (
        _safe_read_json(app_dir / "output" / "holdout_seal_audit.json")
        if (app_dir is not None and not sealed_preholdout and stage != "cal")
        else None
    )
    if app_dir is not None and stage == "full" and not sealed_preholdout and ho_primary:
        ho_primary = _verify_holdout_truth_against_vault(
            app_dir, ho_primary, seal_aud if isinstance(seal_aud, dict) else None, hard, warn, metrics,
        )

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
    tb: dict[str, Any] | None = None
    if tr_primary and ho_primary:
        tb = _compute_holdout_baselines(
            ho_primary, tr_primary, cal_doc=cal_doc, equal_group_wape=equal_group_wape,
            stream_meta=stream_meta, scoring_contract=scoring_contract,
        )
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
    ho_eval_doc = (
        _safe_read_json(app_dir / "output" / "holdout_eval.json")
        if (app_dir is not None and not sealed_preholdout and stage != "cal")
        else None
    )
    # Issue #561 #4: Surface unconditioned holdout WAPE alongside program-conditioned WAPE when reported
    if isinstance(ho_eval_doc, dict):
        uncond_wape: float | None = None
        for uc_container in (
            ho_eval_doc,
            ho_eval_doc.get("holdout"),
            ho_eval_doc.get("unconditioned_holdout"),
            ho_eval_doc.get("program_conditioned_holdout"),
            ho_eval_doc.get("holdout_decomposition"),
        ):
            if not isinstance(uc_container, dict):
                continue
            for uk in ("unconditioned_holdout_wape", "unconditioned_wape", "free_run_holdout_wape"):
                if (uv := _to_float(uc_container.get(uk))) is not None and math.isfinite(uv) and uv >= 0.0:
                    uncond_wape = float(uv)
                    break
            if uncond_wape is not None:
                break
        if uncond_wape is not None:
            metrics["holdout_unconditioned_wape"] = round(uncond_wape, 4)
            if tb is not None:
                tb["unconditioned_model_wape"] = round(uncond_wape, 4)
                fl_ref = float(tb["flat_last_train_wape"])
                tb["unconditioned_beats_flat_last_train"] = bool(uncond_wape < fl_ref - 1e-9)
                if uncond_wape > fl_ref + 1e-6 and tb.get("beats_flat_last_train"):
                    warn.append(
                        f"HOLDOUT_UNCONDITIONED_UNDERPERFORMS_BASELINE: unconditioned holdout WAPE={uncond_wape:.3f} "
                        f"exceeds naive flat_last_train={fl_ref:.3f} (even though conditioned WAPE={tb['model_wape']:.3f} beat baseline); "
                        "report both conditioned and unconditioned holdout skill explicitly"
                    )
    p_err_valid: Any = None
    s_err_valid: Any = None
    p_cond_found = False

    def _scan_decomp_src(src_d: Any, *, allow_top_level: bool) -> None:
        nonlocal p_err_valid, s_err_valid, p_cond_found
        if not isinstance(src_d, dict):
            return
        containers: list[dict[str, Any]] = []
        for subk in ("holdout_decomposition", "program_conditioned_holdout", "holdout"):
            if isinstance(sv := src_d.get(subk), dict):
                containers.append(sv)
                if subk == "program_conditioned_holdout" and sv:
                    p_cond_found = True
        if allow_top_level:
            containers.append(src_d)
        for c in containers:
            if p_err_valid is None and _has_valid_decomp_value(c.get("programmatic_shift_error")):
                p_err_valid = _sanitize_json_summary(c.get("programmatic_shift_error"))
            if s_err_valid is None and _has_valid_decomp_value(c.get("structural_dynamics_error")):
                s_err_valid = _sanitize_json_summary(c.get("structural_dynamics_error"))

    # Canonical location is output/holdout_eval.json; in calibration.json only inspect nested holdout blocks
    # (never top-level calibration.json keys that would collide with holdout_seal frozen-state digest).
    _scan_decomp_src(ho_eval_doc, allow_top_level=True)
    _scan_decomp_src(cal_doc, allow_top_level=False)

    if p_err_valid is not None or s_err_valid is not None or p_cond_found:
        dec_rec: dict[str, Any] = {}
        if p_err_valid is not None:
            dec_rec["programmatic_shift_error"] = p_err_valid
        if s_err_valid is not None:
            dec_rec["structural_dynamics_error"] = s_err_valid
        if dec_rec:
            metrics["holdout_error_decomposition"] = dec_rec
        if p_err_valid is not None and s_err_valid is not None and len(ho_primary) > 0:
            metrics["holdout_program_conditioned_present"] = True
        elif p_err_valid is not None and s_err_valid is not None and hard is None:
            # Direct unit-level invocation without full holdout table still records decomposition presence
            metrics["holdout_program_conditioned_present"] = True

    # Enforce contract-declared holdout_design.mode == "program_conditioned" on unlocked full verification (#534)
    is_program_conditioned = False
    tb_locked: dict[str, Any] | None = None
    if app_dir is not None and stage == "full" and not sealed_preholdout:
        dc_doc = None
        for dp in (Path(locked_contract_path) if locked_contract_path is not None else None, app_dir / "decision_contract.yaml"):
            if dp is not None and dp.is_file() and not dp.is_symlink():
                dc_doc = _safe_read_yaml(dp)
                if isinstance(dc_doc, dict):
                    break
        hd_cfg = dc_doc.get("holdout_design") if isinstance(dc_doc, dict) and isinstance(dc_doc.get("holdout_design"), dict) else None
        if hd_cfg and str(hd_cfg.get("mode") or "").strip().lower() == "program_conditioned":
            is_program_conditioned = True
            missing_parts: list[str] = []
            if len(ho_primary) == 0:
                missing_parts.append("0 scored holdout rows in output/holdout_fit.csv or output/calibration_fit.csv")
            else:
                ind_targets = [str(x).strip().lower() for x in (hd_cfg.get("independent_burden_targets") or []) if str(x).strip()]
                if ind_targets:
                    ho_metrics = {str(r.get("metric") or "").strip().lower() for r in ho_primary}
                    if not any(any(t in hm or hm in t for hm in ho_metrics) for t in ind_targets):
                        missing_parts.append(f"none of declared independent_burden_targets {ind_targets[:4]} scored in holdout rows")
            if p_err_valid is None:
                missing_parts.append("missing finite programmatic_shift_error")
            if s_err_valid is None:
                missing_parts.append("missing finite structural_dynamics_error")
            if missing_parts:
                msg = f"program-conditioned holdout incomplete (output/holdout_eval.json): {'; '.join(missing_parts)}"
                if hard is not None:
                    hard.append(msg)
                else:
                    warn.append(msg)

        # v4.8.0 (A5): Host-independent scoring of cryptographically frozen pre_unlock_holdout_predictions.csv
        pre_pred_p = app_dir / "output" / "pre_unlock_holdout_predictions.csv"
        if pre_pred_p.is_file() and not pre_pred_p.is_symlink() and ho_primary:
            expected_pre_sha: str | None = None
            if isinstance(seal_aud, dict):
                for hmap_key in ("pre_unlock_predictions_sha256", "pre_holdout_core_hashes"):
                    hmap = seal_aud.get(hmap_key)
                    if isinstance(hmap, dict):
                        for cand_k in (pre_pred_p.name, f"output/{pre_pred_p.name}"):
                            val = hmap.get(cand_k)
                            if isinstance(val, str) and val.strip():
                                expected_pre_sha = val.strip().lower()
                                break
                    if expected_pre_sha:
                        break
            try:
                cur_pre_sha = _sha256(pre_pred_p)
            except OSError:
                cur_pre_sha = ""
            preds_flag_bad = isinstance(seal_aud, dict) and seal_aud.get("predictions_unchanged") is False
            if expected_pre_sha is None:
                metrics["host_locked_holdout_verified"] = False
                warn.append(
                    "UNVERIFIED_PRE_UNLOCK_PREDICTIONS: output/pre_unlock_holdout_predictions.csv lacks an authoritative "
                    "pre-unlock SHA-256 digest in output/holdout_seal_audit.json; refusing locked holdout forecast status"
                )
            elif (not cur_pre_sha) or (cur_pre_sha != expected_pre_sha) or preds_flag_bad:
                metrics["host_locked_holdout_verified"] = False
                tmsg = (
                    "LOCKED_HOLDOUT_FORECAST_TAMPERED: output/pre_unlock_holdout_predictions.csv SHA-256 does not match "
                    "authoritative pre-unlock digest in output/holdout_seal_audit.json"
                )
                if hard is not None:
                    hard.append(tmsg)
                else:
                    warn.append(tmsg)
            else:
                metrics["host_locked_holdout_verified"] = True
                try:
                    pre_rows_raw = _load_csv_rows(pre_pred_p)
                except Exception:
                    pre_rows_raw = []
                pre_rows, _ = _primary_rows(pre_rows_raw) if pre_rows_raw else ([], 0)
                if pre_rows:
                    pre_map: dict[tuple[str, str, str], float] = {}
                    ambiguous_pre: set[tuple[str, str, str]] = set()
                    for pr in pre_rows:
                        pm_v = _to_float(pr.get("modeled") or pr.get("predicted") or pr.get("median") or pr.get("point") or pr.get("forecast"))
                        if pm_v is None or not math.isfinite(pm_v):
                            continue
                        pk = (
                            str(pr.get("metric") or "").strip().lower(),
                            _norm_stratum_key(pr.get("stratum")),
                            _norm_period_key(pr.get("period") if pr.get("period") not in (None, "") else pr.get("year")),
                        )
                        if not (pk[0] and pk[2]):
                            continue
                        if pk in pre_map:
                            if abs(pre_map[pk] - float(pm_v)) > max(1e-6, 1e-6 * max(abs(pre_map[pk]), abs(float(pm_v)))):
                                ambiguous_pre.add(pk)
                        else:
                            pre_map[pk] = float(pm_v)
                    for apk in ambiguous_pre:
                        pre_map.pop(apk, None)
                    if ambiguous_pre:
                        warn.append(
                            f"AMBIGUOUS_PRE_UNLOCK_PREDICTIONS: {len(ambiguous_pre)} conflicting duplicate primary "
                            f"forecast key(s) in output/pre_unlock_holdout_predictions.csv ({sorted(ambiguous_pre)[:3]})"
                        )
                    locked_ho_rows: list[dict[str, str]] = []
                    max_pred_rel_diff = 0.0
                    tampered_hits: list[str] = []
                    for hr in ho_primary:
                        obs_v, mod_v = _obs_mod(hr)
                        if obs_v is None or not math.isfinite(obs_v):
                            continue
                        hk = (
                            str(hr.get("metric") or "").strip().lower(),
                            _norm_stratum_key(hr.get("stratum")),
                            _norm_period_key(hr.get("period") if hr.get("period") not in (None, "") else hr.get("year")),
                        )
                        locked_pred = pre_map.get(hk)
                        if locked_pred is None:
                            continue
                        locked_ho_rows.append({**hr, "observed": repr(obs_v), "modeled": repr(locked_pred)})
                        if mod_v is not None and math.isfinite(mod_v):
                            ad = abs(mod_v - locked_pred)
                            rd = ad / max(abs(locked_pred), 1e-9)
                            max_pred_rel_diff = max(max_pred_rel_diff, rd)
                            if not is_program_conditioned and rd > 0.05 and ad > 1e-6:
                                tampered_hits.append(f"{hk[0]}[{hk[1]}@{hk[2]}]: pre={locked_pred:.4g} vs post={mod_v:.4g}")
                    if locked_ho_rows:
                        metrics["host_locked_holdout_n_matched"] = len(locked_ho_rows)
                        locked_wape_info = compute_group_aware_wape(
                            locked_ho_rows, stream_meta=stream_meta, scoring_contract=scoring_contract,
                        )
                        if locked_wape_info["overall_wape_exact"] is not None:
                            metrics["host_locked_holdout_wape"] = round(float(locked_wape_info["overall_wape_exact"]), 4)
                        metrics["host_locked_holdout_max_pred_rel_diff"] = round(max_pred_rel_diff, 4)
                        if tr_primary:
                            tb_locked = _compute_holdout_baselines(
                                locked_ho_rows, tr_primary, cal_doc=cal_doc,
                                stream_meta=stream_meta, scoring_contract=scoring_contract,
                            )
                    if tampered_hits:
                        tmsg = (
                            "LOCKED_HOLDOUT_FORECAST_TAMPERED: post-unlock holdout_fit modeled values diverged >5% from "
                            f"byte-frozen output/pre_unlock_holdout_predictions.csv ({'; '.join(tampered_hits[:3])})"
                        )
                        if hard is not None:
                            hard.append(tmsg)
                        else:
                            warn.append(tmsg)

    # v4.8.0 (A5): Surface severe locked holdout failure using verified frozen predictions (when present) and
    # unit-safe group-aware baselines so small post-unlock nudges or non-contracted decomposition fields cannot dodge downgrade.
    def _tb_failed(b: dict[str, Any] | None) -> bool:
        if b is None:
            return False
        beats_any_b = (
            b["beats_flat_last_train"]
            or b["beats_linear_trend"]
            or bool(b.get("beats_flat_pre_disruption"))
            or bool(b.get("beats_pre_disruption_trend"))
        )
        return (not beats_any_b) and float(b["model_wape"]) > 0.65

    prog_cond_exempt = bool(is_program_conditioned and metrics.get("holdout_program_conditioned_present"))
    if (_tb_failed(tb_locked) or _tb_failed(tb)) and not prog_cond_exempt:
        metrics["host_holdout_failed"] = True


def _unweighted_active_hyps(cal_doc: dict[str, Any]) -> frozenset[str]:
    """Return lowercased names of non-rejected/non-discarded hypotheses in `hypotheses`/`models` (used only when `w_map` is empty)."""
    out: set[str] = set()
    for map_k in ("hypotheses", "models"):
        if not isinstance(hm := cal_doc.get(map_k), dict):
            continue
        for hk, hv in hm.items():
            if not isinstance(hv, dict):
                continue
            st_l = str(hv.get("status") or "").strip().lower()
            if (
                hv.get("discarded") is True
                or hv.get("disqualified") is True
                or st_l in ("discarded", "warmup", "excluded", "rejected", "disqualified")
            ):
                continue
            out.add(str(hk).strip().lower())
    return frozenset(out)


def _is_legit_disqualified(
    key_l: str,
    sub: dict[str, Any],
    w_map: dict[str, float],
    *,
    w_primary: dict[str, float] | None = None,
    in_rejected_container: bool = False,
    in_hyp_container: bool = False,
    in_active_hyp: bool = False,
    multi_model_reg_active: bool = False,
    unweighted_active_hyps: frozenset[str] = frozenset(),
) -> bool:
    if not key_l or key_l in _CORE_PROD_BLOCKS or sub.get("disqualified_after_unlock") is True:
        return False
    # Never let a diagnostic sub-block inside an active hypothesis (e.g. H1.fit_diagnostics.full_train
    # or H1.gp_fit) self-disqualify by counting its own parent hypothesis as "another active hypothesis".
    if in_active_hyp:
        return False
    st_l = str(sub.get("status") or "").strip().lower()
    explicit_rej = (
        in_rejected_container
        or sub.get("disqualified") is True
        or sub.get("discarded") is True
        or st_l in ("discarded", "warmup", "excluded", "rejected", "disqualified")
    )
    # When a hypothesis is explicitly rejected/disqualified and NOT in an active
    # multi-model regularized ensemble, check primary declared weights only when
    # another primary hypothesis actually carries weight > 0.05 (so all-zero primary
    # weights + diagnostic regularized_weights still fail closed).
    has_other_primary_active = bool(
        w_primary and any(wk != key_l and wv > 0.05 for wk, wv in w_primary.items())
    )
    w_eff = (
        w_primary
        if (w_primary and explicit_rej and not multi_model_reg_active and key_l in w_primary and has_other_primary_active)
        else w_map
    )
    if w_eff and key_l in w_eff and w_eff[key_l] > 1e-6:
        return False
    has_other_active = bool(w_eff and any(wk != key_l and wv > 0.05 for wk, wv in w_eff.items()))
    has_other_unweighted = bool(not w_eff and in_hyp_container and any(hk != key_l for hk in unweighted_active_hyps))
    is_hyp_or_rej = in_rejected_container or bool(w_eff and key_l in w_eff)
    if in_rejected_container:
        return has_other_active
    if sub.get("discarded") is True or st_l in ("discarded", "warmup", "excluded"):
        if key_l in ("pilot", "warmup", "burnin", "burn_in"):
            return not (w_eff and not has_other_active)
        if has_other_unweighted:
            return True
        return has_other_active and is_hyp_or_rej
    if sub.get("disqualified") is True or st_l in ("rejected", "disqualified"):
        return has_other_active and is_hyp_or_rej
    return bool(w_eff and key_l in w_eff and w_eff[key_l] <= 1e-6 and has_other_active)


_STACKING_SUBBLOCK_KEYS = ("all_arms", "primary", "stacked", "all_models", "ensemble", "full")
_PRIMARY_WEIGHT_MAP_KEYS = ("weights", "scenario_weights", "policy_weights", "effective_weights", "stage2b_weights", "ensemble_weights")
_WEIGHT_MAP_KEYS = ("weights", "regularized_weights", "scenario_weights", "policy_weights", "effective_weights", "stage2b_weights", "ensemble_weights")
_CHAIN_ID_COL_KEYS = (
    "chain_id", "chain", "cloud_id", "group_id", "replicate_id", "replicate",
    "posterior_chain_ids", "posterior_group_ids", "posterior_replicate_ids",
)
_DRAW_META_SKIP_KEYS = frozenset({
    "chain", "chain_id", "cloud", "cloud_id", "group", "group_id", "walker", "walker_id",
    "replicate", "replicate_id", "posterior_replicate_ids",
    "posterior_chain_ids", "posterior_group_ids", "posterior_walker_ids",
    "param_names", "parameter_names", "names", "columns",
    "weight", "weights", "log_weight", "log_weights", "loglik", "log_lik", "logpost", "log_post", "logprior", "log_prior",
    "draw", "draw_id", "idx", "index", "id", "iter", "iteration", "step", "round", "seed", "hypothesis", "model", "split",
})


def _extract_active_weight_map(cal_doc: dict[str, Any]) -> dict[str, float]:
    """Return max active weight per hypothesis across raw, regularized, and scenario/policy weight maps (#557 #5)."""
    w_map: dict[str, float] = {}

    def _ingest_wdict(d: Any) -> None:
        if not isinstance(d, dict):
            return
        for k, v in d.items():
            fv = _to_float(v)
            if fv is not None and math.isfinite(fv):
                kl = str(k).strip().lower()
                if kl:
                    w_map[kl] = max(w_map.get(kl, 0.0), float(fv))

    est = cal_doc.get("ensemble_stacking") if isinstance(cal_doc.get("ensemble_stacking"), dict) else {}
    containers: list[dict[str, Any]] = [cal_doc, est]
    for subk in _STACKING_SUBBLOCK_KEYS:
        if isinstance(est.get(subk), dict):
            containers.append(est[subk])
    for blk in containers:
        for wk in _WEIGHT_MAP_KEYS:
            _ingest_wdict(blk.get(wk))
    return w_map


def _extract_primary_weight_map(cal_doc: dict[str, Any]) -> tuple[dict[str, float], bool]:
    """Return `(w_primary, is_multi_model_mode)` from declared production weights (excluding diagnostic `regularized_weights`)."""
    w_primary: dict[str, float] = {}

    def _ingest_wdict(d: Any) -> None:
        if not isinstance(d, dict):
            return
        for k, v in d.items():
            fv = _to_float(v)
            if fv is not None and math.isfinite(fv):
                kl = str(k).strip().lower()
                if kl:
                    w_primary[kl] = max(w_primary.get(kl, 0.0), float(fv))

    est = cal_doc.get("ensemble_stacking") if isinstance(cal_doc.get("ensemble_stacking"), dict) else {}
    containers: list[dict[str, Any]] = [cal_doc, est]
    for subk in _STACKING_SUBBLOCK_KEYS:
        if isinstance(est.get(subk), dict):
            containers.append(est[subk])
    for blk in containers:
        for wk in _PRIMARY_WEIGHT_MAP_KEYS:
            _ingest_wdict(blk.get(wk))
    is_mm = any(
        str(blk.get("ensemble_mode") or "").strip().lower() == "multi_model_ensemble"
        for blk in containers
    )
    return w_primary, is_mm


def _extract_contract_rhat_max(app_dir: Path | None, locked_contract_path: str | Path | None = None) -> float | None:
    """Return finite tightened contract R-hat ceiling in (1.0, 1.20) from decision_contract.yaml if declared (#557 #3)."""
    cands = [Path(locked_contract_path)] if locked_contract_path is not None else []
    if app_dir is not None:
        cands.append(app_dir / "decision_contract.yaml")
    for cp in cands:
        if not cp.is_file() or cp.is_symlink():
            continue
        doc = _safe_read_yaml(cp)
        if not isinstance(doc, dict):
            continue
        for root_k in ("guardrails_fail_closed", "guardrails", "calibration_guardrails", "acceptance_gates"):
            blk = doc.get(root_k)
            if isinstance(blk, dict):
                conv = blk.get("convergence") if isinstance(blk.get("convergence"), dict) else blk
                for rk in ("rhat_max", "max_rhat", "r_hat_max"):
                    if (fv := _to_float(conv.get(rk))) is not None and math.isfinite(fv) and 1.0 < fv < 1.20:
                        return float(fv)
        if isinstance(conv_top := doc.get("convergence"), dict):
            for rk in ("rhat_max", "max_rhat", "r_hat_max"):
                if (fv := _to_float(conv_top.get(rk))) is not None and math.isfinite(fv) and 1.0 < fv < 1.20:
                    return float(fv)
        break
    return None


def _compute_split_rhat_1d(chains: list[list[float]]) -> float | None:
    """Standard Gelman-Rubin split-R-hat over >=2 chains each with >=10 finite draws."""
    halves: list[list[float]] = []
    for ch in chains:
        vals = [v for v in ch if math.isfinite(v)]
        if len(vals) < 10:
            continue
        mid = len(vals) // 2
        if mid >= 5:
            halves.append(vals[:mid])
            halves.append(vals[mid : 2 * mid])
    if len(halves) < 4:
        return None
    n = min(len(h) for h in halves)
    if n < 5:
        return None
    trimmed = [h[:n] for h in halves]
    pooled = [x for h in trimmed for x in h]
    v_min, v_max = min(pooled), max(pooled)
    mu_all = statistics.fmean(pooled)
    span = v_max - v_min
    if span <= 0.0 or span <= 1e-15 * abs(mu_all):
        return 1.0
    scale = statistics.pstdev(pooled)
    if not math.isfinite(scale) or scale <= 0.0:
        scale = span
    z_trimmed = [[(x - mu_all) / scale for x in h] for h in trimmed]
    m = len(z_trimmed)
    means = [statistics.fmean(h) for h in z_trimmed]
    vars_ = [sum((x - mu) ** 2 for x in h) / max(n - 1, 1) for h, mu in zip(z_trimmed, means)]
    w_var = statistics.fmean(vars_)
    grand = statistics.fmean(means)
    b_var = n * sum((mu - grand) ** 2 for mu in means) / max(m - 1, 1)
    if w_var <= 1e-12:
        return 1.0 if b_var <= 1e-12 else float("inf")
    var_hat = ((n - 1.0) / n) * w_var + (b_var / n)
    return math.sqrt(max(var_hat / w_var, 1.0))


_FOLD_DRAW_FILE_RE = re.compile(r"(?:^|[_\-.])(?:fold\d*|rolling|ro\d+|cv\d+)(?:$|[_\-.])", re.I)


def _draw_file_matches_token(stem_l: str, hyp_l: str) -> bool:
    if not hyp_l:
        return False
    return bool(re.search(rf"(?:^|[_\-.]){re.escape(hyp_l)}(?:$|[_\-.])", stem_l))


def _audit_frozen_draws_split_rhat(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    rhat_hard_cap: float,
    stage: str,
    w_map: dict[str, float] | None = None,
    w_primary: dict[str, float] | None = None,
    is_mm_reg: bool = False,
    cal_discarded_hyps: set[str] | None = None,
    cal_doc: dict[str, Any] | None = None,
) -> None:
    """Independently compute split-R-hat from frozen active full-train output/posterior_draws*.npz/.csv (#557 #3 / v4.8.2).

    Rolling-origin fold draw files (e.g. `posterior_draws_H1_fold_1.npz`) are audited separately as
    advisory fold diagnostics (`frozen_fold_draws_split_rhat_max`) rather than hard-blocking full-train
    Stage 2a, and draw files belonging solely to pre-unlock zero-weight/rejected hypotheses are skipped.
    """
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return
    out_res = out_dir.resolve()
    worst_sr: float | None = None
    worst_lbl = ""
    worst_fold_sr: float | None = None
    worst_fold_lbl = ""
    max_chains_seen = 0
    n_draw_files_seen = 0
    bad_hits: list[str] = []
    fold_warn_hits: list[str] = []

    # Collect any hypothesis marked disqualified_after_unlock=True — NEVER exempt from R-hat checks
    post_unlock_disq_hyps: set[str] = set()
    if isinstance(cal_doc, dict):
        for cont_k in ("hypotheses", "models", "rejected_hypotheses", "discarded_hypotheses"):
            cont = cal_doc.get(cont_k)
            if isinstance(cont, dict):
                for hk, hv in cont.items():
                    if isinstance(hv, dict) and hv.get("disqualified_after_unlock") is True:
                        post_unlock_disq_hyps.add(str(hk).strip().lower())
            elif isinstance(cont, list):
                for it in cont:
                    if isinstance(it, dict) and it.get("disqualified_after_unlock") is True:
                        it_k = str(
                            it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("id") or it.get("name") or ""
                        ).strip().lower()
                        if it_k:
                            post_unlock_disq_hyps.add(it_k)
        conv_blk = cal_doc.get("convergence")
        if isinstance(conv_blk, dict) and isinstance(ft_blk := conv_blk.get("full_train"), dict):
            for hk, hv in ft_blk.items():
                if isinstance(hv, dict) and hv.get("disqualified_after_unlock") is True:
                    post_unlock_disq_hyps.add(str(hk).strip().lower())

    w_eff_all = w_map or {}
    w_prim = w_primary or {}
    disc_set = {hk for hk in (cal_discarded_hyps or set()) if hk not in post_unlock_disq_hyps}
    active_hyps = {hk for hk, wv in w_eff_all.items() if wv > 1e-6}
    if w_prim and not is_mm_reg:
        # Exclude hypotheses explicitly zero-weighted in primary weights AND marked pre-unlock discarded/rejected
        active_hyps = {
            hk for hk in active_hyps
            if not (hk in disc_set and hk in w_prim and w_prim[hk] <= 1e-6)
        }
    active_hyps |= post_unlock_disq_hyps
    has_active_gt05 = any(w_eff_all.get(hk, 0.0) > 0.05 for hk in active_hyps if hk not in post_unlock_disq_hyps)
    zero_w_hyps = (
        {
            hk for hk, wv in w_eff_all.items()
            if wv <= 1e-6 and hk not in active_hyps and has_active_gt05
        }
        | {hk for hk in disc_set if hk not in active_hyps and has_active_gt05}
    ) - post_unlock_disq_hyps

    # Include unweighted active hypotheses & canonical convergence.full_train arms so fold-token names
    # (e.g. active `H1_cv1`, `H1_ro1`, or unweighted `fold_h1`) NEVER bypass full-train R-hat checks.
    protected_active_hyps = set(active_hyps)
    if isinstance(cal_doc, dict):
        if not w_eff_all:
            protected_active_hyps |= set(_unweighted_active_hyps(cal_doc))
        conv_blk = cal_doc.get("convergence")
        if isinstance(conv_blk, dict) and isinstance(ft_blk := conv_blk.get("full_train"), dict):
            for hk, hv in ft_blk.items():
                hkl = str(hk).strip().lower()
                if isinstance(hv, dict) and hkl and hkl not in zero_w_hyps and hkl not in _CORE_PROD_BLOCKS:
                    protected_active_hyps.add(hkl)

    def _is_fold_draw_file(stem_l: str) -> bool:
        if not _FOLD_DRAW_FILE_RE.search(stem_l):
            return False
        suffix_l = re.sub(r"^posterior_draws[_\-.]?", "", stem_l)
        if suffix_l and suffix_l in protected_active_hyps:
            return False
        # Preserve fail-closed checking if an active hypothesis itself contains any fold/cv/ro/rolling token
        return not any(
            _FOLD_DRAW_FILE_RE.search(hk) and _draw_file_matches_token(stem_l, hk)
            for hk in protected_active_hyps
        )

    def _is_rejected_only_draw_file(stem_l: str) -> bool:
        if not zero_w_hyps:
            return False
        if any(_draw_file_matches_token(stem_l, hk) for hk in protected_active_hyps):
            return False
        return any(_draw_file_matches_token(stem_l, zk) for zk in zero_w_hyps)

    def _eval_chain_table(src_name: str, chain_ids: list[Any], cols: dict[str, list[float]], *, is_fold_file: bool = False) -> None:
        nonlocal worst_sr, worst_lbl, worst_fold_sr, worst_fold_lbl, max_chains_seen
        by_cid: dict[str, list[int]] = {}
        for idx, cid in enumerate(chain_ids):
            if cid is None or (isinstance(cid, float) and not math.isfinite(cid)):
                continue
            by_cid.setdefault(str(cid).strip(), []).append(idx)
        valid_cids = [k for k, idxs in by_cid.items() if len(idxs) >= 10]
        if len(valid_cids) < 2:
            return
        if not is_fold_file:
            max_chains_seen = max(max_chains_seen, len(valid_cids))
        for col_name, vals in sorted(cols.items()):
            if col_name.strip().lower() in _DRAW_META_SKIP_KEYS:
                continue
            if len(vals) < len(chain_ids):
                continue
            chains = [[vals[i] for i in by_cid[cid] if i < len(vals)] for cid in sorted(valid_cids)]
            sr = _compute_split_rhat_1d(chains)
            if sr is None:
                continue
            lbl = f"{src_name}:{col_name}"
            if is_fold_file:
                if worst_fold_sr is None or sr > worst_fold_sr:
                    worst_fold_sr, worst_fold_lbl = sr, lbl
                if not math.isfinite(sr) or sr > rhat_hard_cap:
                    fold_warn_hits.append(f"{lbl}={sr:.4f}" if math.isfinite(sr) else f"{lbl}=inf")
            else:
                if worst_sr is None or sr > worst_sr:
                    worst_sr, worst_lbl = sr, lbl
                if not math.isfinite(sr) or sr > rhat_hard_cap:
                    bad_hits.append(f"{lbl}={sr:.4f}" if math.isfinite(sr) else f"{lbl}=inf")

    for pat in ("posterior_draws*.npz", "posterior_draws*.csv"):
        for fp in sorted(out_res.glob(pat)):
            if _has_symlink_component(fp, out_res) or not fp.is_file():
                continue
            try:
                if fp.stat().st_size == 0 or fp.stat().st_size > 64 * 1024 * 1024:
                    continue
            except OSError:
                continue
            stem_l = fp.stem.strip().lower()
            if _is_rejected_only_draw_file(stem_l):
                continue
            is_fold_f = _is_fold_draw_file(stem_l)
            if not is_fold_f:
                n_draw_files_seen += 1
            if fp.suffix.lower() == ".npz":
                try:
                    import numpy as _np
                    with _np.load(fp, allow_pickle=False) as z:
                        key_low = {str(k).strip().lower(): str(k) for k in z.files}
                        names_key = next((key_low[nk] for nk in ("param_names", "parameter_names", "names", "columns") if nk in key_low), None)
                        mat_key = next((key_low[mk] for mk in ("draws", "samples", "posterior", "posterior_draws", "theta") if mk in key_low), None)
                        ck = next((key_low[c] for c in _CHAIN_ID_COL_KEYS if c in key_low), None)
                        # Support 3D packed draws (n_chains, n_draws, n_params) even without explicit chain_id array
                        if names_key and mat_key:
                            try:
                                nm_arr = [str(x) for x in _np.asarray(z[names_key]).reshape(-1).tolist()]
                                mat = _np.asarray(z[mat_key], dtype=float)
                                if mat.ndim == 3 and mat.shape[2] == len(nm_arr) and mat.shape[0] >= 2 and mat.shape[1] >= 10:
                                    c_list_3d = [c_idx for c_idx in range(mat.shape[0]) for _ in range(mat.shape[1])]
                                    flat_m = mat.reshape(-1, mat.shape[2])
                                    cols_3d = {
                                        nm: [float(x) for x in flat_m[:, j].tolist()]
                                        for j, nm in enumerate(nm_arr)
                                        if nm.strip().lower() not in _DRAW_META_SKIP_KEYS
                                    }
                                    if cols_3d:
                                        _eval_chain_table(fp.name, c_list_3d, cols_3d, is_fold_file=is_fold_f)
                            except Exception:
                                pass
                        if ck is None:
                            continue
                        c_arr = _np.asarray(z[ck]).ravel()
                        n_rows = int(c_arr.size)
                        if n_rows < 20:
                            continue
                        c_list = [int(x) if isinstance(x, (_np.integer, int)) else str(x) for x in c_arr.tolist()]
                        num_cols: dict[str, list[float]] = {}
                        # Unpack packed 2D matrix (n_draws, n_params) + param_names when present (#557 / Codex P1 #5)
                        if names_key and mat_key:
                            try:
                                nm_arr = [str(x) for x in _np.asarray(z[names_key]).reshape(-1).tolist()]
                                mat = _np.asarray(z[mat_key], dtype=float)
                                if mat.ndim == 2 and mat.shape[0] == n_rows and mat.shape[1] == len(nm_arr):
                                    for j, nm in enumerate(nm_arr):
                                        if nm.strip().lower() not in _DRAW_META_SKIP_KEYS:
                                            num_cols[nm] = [float(x) for x in mat[:, j].tolist()]
                            except Exception:
                                pass
                        for k in z.files:
                            if k in (ck, names_key, mat_key) or str(k).strip().lower() in _DRAW_META_SKIP_KEYS:
                                continue
                            arr = _np.asarray(z[k])
                            if arr.ndim == 1 and arr.size == n_rows and _np.issubdtype(arr.dtype, _np.number):
                                num_cols.setdefault(str(k), [float(x) for x in arr.tolist()])
                        if num_cols:
                            _eval_chain_table(fp.name, c_list, num_cols, is_fold_file=is_fold_f)
                except Exception:
                    continue
            else:
                try:
                    rows = _load_csv_rows(fp)
                    if len(rows) < 20:
                        continue
                    hdr_low = {str(k).strip().lower(): str(k) for k in rows[0].keys() if k}
                    ck = next((hdr_low[c] for c in _CHAIN_ID_COL_KEYS if c in hdr_low), None)
                    if ck is None:
                        continue
                    c_list = [r.get(ck) for r in rows]
                    num_cols = {}
                    for hk in rows[0].keys():
                        if not hk or hk == ck or str(hk).strip().lower() in _DRAW_META_SKIP_KEYS:
                            continue
                        parsed = [_to_float(r.get(hk)) for r in rows]
                        if all(v is not None and math.isfinite(v) for v in parsed):
                            num_cols[str(hk)] = [float(v) for v in parsed if v is not None]
                    if num_cols:
                        _eval_chain_table(fp.name, c_list, num_cols, is_fold_file=is_fold_f)
                except Exception:
                    continue

    if worst_sr is not None:
        metrics["frozen_draws_split_rhat_max"] = round(worst_sr, 4) if math.isfinite(worst_sr) else 999.0
        metrics["frozen_draws_split_rhat_max_path"] = worst_lbl
        metrics["frozen_draws_n_chains"] = max_chains_seen
    elif n_draw_files_seen > 0:
        metrics["frozen_draws_n_chains"] = max_chains_seen
        warn.append(
            "SINGLE_SEED_RHAT_ONLY: frozen output/posterior_draws* file(s) contain <2 independent chain/replicate IDs; "
            "independent multi-seed split-R-hat could not be verified (prefer tempered_smc_amis(..., n_replicates=2) with chain_id saved)"
        )
    if worst_fold_sr is not None:
        metrics["frozen_fold_draws_split_rhat_max"] = round(worst_fold_sr, 4) if math.isfinite(worst_fold_sr) else 999.0
        metrics["frozen_fold_draws_split_rhat_max_path"] = worst_fold_lbl
    if fold_warn_hits:
        warn.append(
            f"elevated split-R-hat on rolling-origin fold posterior draw file(s) (advisory, ceiling {rhat_hard_cap:.2f}): "
            f"{', '.join(fold_warn_hits[:4])}"
        )
    if bad_hits:
        hard.append(
            f"CONV_RHAT: direct split-R-hat on frozen posterior draws exceeds ceiling ({rhat_hard_cap:.2f}): "
            f"{', '.join(bad_hits[:4])}"
        )


def _audit_convergence_and_prelock(
    cal_doc: dict[str, Any], hard: list[str], warn: list[str], metrics: dict[str, Any], *, stage: str, is_deep: bool = False,
    app_dir: Path | None = None, locked_contract_path: str | Path | None = None,
) -> dict[str, float]:
    """Audit convergence (production vs synthetic-recovery ESS, R-hat, Pareto-k, posterior_diagnostics.json cross-check) + pre-lock sanity gates."""
    if cal_doc.get("degenerate") is True:
        hard.append("calibration.json reports degenerate=True (zero posterior mass)")
    w_map = _extract_active_weight_map(cal_doc)
    w_primary, is_mm_reg = _extract_primary_weight_map(cal_doc)
    unweighted_hyps = _unweighted_active_hyps(cal_doc)
    contract_rhat_max = _extract_contract_rhat_max(app_dir, locked_contract_path)
    rhat_hard_cap = float(contract_rhat_max) if contract_rhat_max is not None else 1.20
    if contract_rhat_max is not None:
        metrics["contract_rhat_max"] = round(rhat_hard_cap, 4)
    samp = cal_doc.get("sampler") if isinstance(cal_doc.get("sampler"), dict) else {}
    meth = str(samp.get("method") or cal_doc.get("inference_method") or cal_doc.get("method") or "").strip().lower()
    rhat_exempt = any(t in meth for t in ("analytic", "quadrature", "deterministic", "exact_grid"))
    is_mcmc = any(t in meth for t in ("mcmc", "nuts", "hmc", "metropolis", "gibbs", "emcee"))

    ess_ent, synth_ess, synth_crash = [], [], []
    rhat_ent, synth_rhat, pk_ent = [], [], []
    surr_ent: list[tuple[str, dict[str, Any], bool]] = []
    wall_stop_ent: list[tuple[str, str, float | None, float | None, bool]] = []
    cons_viols, neg_r2_hits, tail_flag_hits = [], [], []
    cons_seen, max_cons_err = False, None
    canonical_conv = (
        cal_doc.get("convergence")
        if cal_doc.get("schema_writer") == "v3.lib.artifacts.v1" and isinstance(cal_doc.get("convergence"), dict)
        and isinstance(cal_doc["convergence"].get("full_train"), dict)
        else None
    )
    use_canonical_conv = canonical_conv is not None

    def _num(raw: Any) -> float | None:
        return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else _to_float(raw)

    def _scan(
        obj: Any, path: str = "", in_fold: bool = False, in_synth: bool = False, minor_w: bool = False,
        in_ho: bool = False, in_active_hyp: bool = False, in_hist_attempt: bool = False, in_conv_diag: bool = False,
        in_rejected: bool = False, in_hyp_map: bool = False,
    ) -> None:
        nonlocal cons_seen, max_cons_err
        if not isinstance(obj, dict):
            return
        raw_leaf = path.split(".")[-1].lower() if path else ""
        leaf = raw_leaf.split("[", 1)[0]
        is_list_item = "[" in raw_leaf
        item_hyp_k = (
            str(obj.get("hypothesis") or obj.get("hypothesis_id") or obj.get("model") or obj.get("id") or obj.get("name") or "").strip().lower()
            if is_list_item
            else ""
        )
        eff_leaf = item_hyp_k or leaf
        is_active_hyp_root = bool(w_map and eff_leaf in w_map and w_map[eff_leaf] > 1e-6)
        is_core_block = bool(eff_leaf in _CORE_PROD_BLOCKS)
        cur_active_hyp = in_active_hyp or is_active_hyp_root
        st_l = str(obj.get("status") or "").strip().lower()
        if not is_active_hyp_root and not is_core_block and obj.get("disqualified_after_unlock") is not True:
            _has_other_active_w = bool(w_map and any(wk != eff_leaf and wv > 0.05 for wk, wv in w_map.items()))
            _allow_discard_early = (
                not cur_active_hyp
                and not in_rejected
                and leaf not in _REJECTED_HYP_CONTAINER_KEYS
                and (
                    (eff_leaf in ("pilot", "warmup", "burnin", "burn_in") and not (w_map and not _has_other_active_w))
                    or (_has_other_active_w and bool(w_map and eff_leaf in w_map))
                )
            )
            if (
                (in_fold and (obj.get("excluded") is True or st_l == "excluded"))
                or (_allow_discard_early and (obj.get("discarded") is True or st_l in ("discarded", "warmup")))
            ):
                return
        cur_hist_attempt = in_hist_attempt or (
            not is_core_block
            and not is_active_hyp_root
            and not (is_list_item and leaf in _REJECTED_HYP_CONTAINER_KEYS)
            and obj.get("disqualified_after_unlock") is not True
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
        # Issue #561 #2 + Codex P1 #10: Check numerical compartment positivity (`min_state >= -1e-9`) for both scalar & per-arm dicts
        if not cur_hist_attempt:
            for ms_k in ("min_state", "policy_min_state", "min_compartment_state", "min_state_by_scenario", "policy_min_state_by_arm"):
                if ms_k not in obj or obj[ms_k] is None:
                    continue
                cons_seen = True
                raw_ms = obj[ms_k]
                if isinstance(raw_ms, dict):
                    for sk, sv in raw_ms.items():
                        inner = sv.get("min_state") if isinstance(sv, dict) and "min_state" in sv else sv
                        ms_v = _to_float(inner)
                        if ms_v is None or not math.isfinite(ms_v):
                            cons_viols.append(f"{path}.{ms_k}[{sk}]={inner!r} (non-finite)".lstrip("."))
                        elif ms_v < -1e-9:
                            cons_viols.append(f"{path}.{ms_k}[{sk}]={ms_v:.6g} (< -1e-9)".lstrip("."))
                else:
                    ms_v = _to_float(raw_ms)
                    if ms_v is None or not math.isfinite(ms_v):
                        cons_viols.append(f"{path}.{ms_k}={raw_ms!r} (non-finite)".lstrip("."))
                    elif ms_v < -1e-9:
                        cons_viols.append(f"{path}.{ms_k}={ms_v:.6g} (< -1e-9)".lstrip("."))
            if "prior_wall_passed" in obj and obj["prior_wall_passed"] is False and not in_fold and not in_synth:
                metrics["pre_lock_sanity_prior_wall_passed"] = False
                warn.append(
                    f"PRIOR_WALL_PILEUP: {path or 'calibration.json'} reported prior_wall_passed=False "
                    "(verify whether boundary pile-up reflects an active prior wall vs a zero-mode half-normal/exponential prior)"
                )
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
        if not in_fold and not cur_hist_attempt and not in_synth and (sr_hit := _extract_wall_stop_reason(obj.get("stopped_reason"))) is not None:
            loc_ess = next((_num(obj[ek]) for ek in ("ess", "posterior_ess", "effective_sample_size") if ek in obj and obj[ek] is not None), None)
            loc_rh = next((_num(obj[rk]) for rk in ("rhat_max", "rhat", "r_hat_max", "r_hat", "psrf", "split_rhat", "gelman_rubin") if rk in obj and obj[rk] is not None), None)
            wall_stop_ent.append((path or "calibration.json", sr_hit, loc_ess, loc_rh, minor_w))
        sib_keys = {str(x).strip().lower() for x in obj}
        for k, v in obj.items():
            kl, cp = str(k).lower(), f"{path}.{k}".lstrip(".")
            if kl in _NON_CONVERGENCE_SKIP_KEYS:
                continue
            if kl == "pilot" and isinstance(v, dict) and not any(re.fullmatch(r"h\d+|hyp_?\d+", str(pk), re.I) or str(pk).lower() in w_map for pk in v):
                continue
            if isinstance(v, dict) and _is_legit_disqualified(
                kl, v, w_map,
                w_primary=w_primary,
                in_rejected_container=in_rejected,
                in_hyp_container=in_hyp_map,
                in_active_hyp=cur_active_hyp,
                multi_model_reg_active=is_mm_reg,
                unweighted_active_hyps=unweighted_hyps,
            ):
                continue
            kl_is_active_hyp = bool(kl in w_map and w_map[kl] > 1e-6)
            c_active_hyp = cur_active_hyp or kl_is_active_hyp
            c_hist = cur_hist_attempt or _is_superseded_hist_key(kl, w_map, in_active_hyp=cur_active_hyp, sibling_keys=sib_keys)
            # Only direct children of rejected-hypothesis / hypotheses containers get container flags; never inherit.
            c_rejected = (kl in _REJECTED_HYP_CONTAINER_KEYS) and not c_active_hyp
            c_hyp_map = (kl in ("hypotheses", "models")) and not c_active_hyp
            c_conv_diag = in_conv_diag or (kl == "convergence_diagnosis")
            cm = minor_w or (kl in w_map and 0.0 < w_map[kl] <= 0.05)
            cf = in_fold or (("fold" in kl or "rolling" in kl) and not kl_is_active_hyp)
            cs = in_synth or (any(t in kl for t in _SYNTH_REC_TOKENS) and not kl_is_active_hyp)
            cho = in_ho or any(t in kl for t in ("holdout", "oos", "test", "validation"))
            if not cf and not c_hist and not use_canonical_conv:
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
                _scan(v, cp, cf, cs, cm, cho, c_active_hyp, c_hist, c_conv_diag, c_rejected, c_hyp_map)
            elif isinstance(v, list) and not cf:
                for i, it in enumerate(v[:30]):
                    if isinstance(it, dict):
                        it_k = str(
                            it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("id") or it.get("name") or ""
                        ).strip().lower()
                        if it_k and _is_legit_disqualified(
                            it_k, it, w_map,
                            w_primary=w_primary,
                            in_rejected_container=c_rejected,
                            in_hyp_container=c_hyp_map,
                            in_active_hyp=c_active_hyp,
                            multi_model_reg_active=is_mm_reg,
                            unweighted_active_hyps=unweighted_hyps,
                        ):
                            continue
                        it_active = c_active_hyp or bool(it_k and it_k in w_map and w_map[it_k] > 1e-6)
                        _scan(it, f"{cp}[{i}]", cf, cs, cm, cho, it_active, c_hist, c_conv_diag, False, False)

    _scan(cal_doc)
    if canonical_conv is not None:
        metrics["canonical_convergence_block"] = True
        ft_blk = canonical_conv.get("full_train") or {}
        if any(k in ft_blk for k in ("ess", "rhat_max", "pareto_k")):
            if "ess" in ft_blk:
                ess_ent.append(("convergence.full_train.ess", _num(ft_blk.get("ess")), False))
            if "rhat_max" in ft_blk and ft_blk.get("rhat_max") is not None:
                rhat_ent.append(("convergence.full_train.rhat_max", _num(ft_blk.get("rhat_max")), False))
            if "pareto_k" in ft_blk and ft_blk.get("pareto_k") is not None:
                pk_ent.append(("convergence.full_train.pareto_k", _num(ft_blk.get("pareto_k"))))
        canonical_covered_hyps: set[str] = set()
        for hk, hv in ft_blk.items():
            if not isinstance(hv, dict):
                continue
            hkl = str(hk).strip().lower()
            canonical_covered_hyps.add(hkl)
            if _is_legit_disqualified(hkl, hv, w_map, w_primary=w_primary, multi_model_reg_active=is_mm_reg):
                continue
            mw = bool(hkl in w_map and 0.0 < w_map[hkl] <= 0.05)
            if "ess" in hv:
                ess_ent.append((f"convergence.full_train.{hk}.ess", _num(hv.get("ess")), mw))
            if "rhat_max" in hv and hv.get("rhat_max") is not None:
                rhat_ent.append((f"convergence.full_train.{hk}.rhat_max", _num(hv.get("rhat_max")), mw))
            if "pareto_k" in hv and hv.get("pareto_k") is not None:
                pk_ent.append((f"convergence.full_train.{hk}.pareto_k", _num(hv.get("pareto_k"))))
        # Anti-bypass: always audit active hypotheses in cal_doc['hypotheses'/'models'] not covered by convergence.full_train
        for map_k in ("hypotheses", "models"):
            if not isinstance(hmap := cal_doc.get(map_k), dict):
                continue
            for hk, hv in hmap.items():
                if not isinstance(hv, dict):
                    continue
                hkl = str(hk).strip().lower()
                if hkl in canonical_covered_hyps or _is_legit_disqualified(hkl, hv, w_map, w_primary=w_primary, multi_model_reg_active=is_mm_reg):
                    continue
                if w_map and hkl not in w_map:
                    continue
                mw = bool(hkl in w_map and 0.0 < w_map[hkl] <= 0.05)
                src_blocks = [(f"{map_k}.{hk}", hv)]
                if isinstance(hs := hv.get("sampler"), dict):
                    src_blocks.append((f"{map_k}.{hk}.sampler", hs))
                for pfx, blk in src_blocks:
                    for ek in _ESS_KEYS:
                        if ek in blk and blk[ek] is not None:
                            ess_ent.append((f"{pfx}.{ek}", _num(blk[ek]), mw))
                    for rk in _RHAT_KEYS:
                        if rk in blk and blk[rk] is not None:
                            rhat_ent.append((f"{pfx}.{rk}", _num(blk[rk]), mw))
                    for pk_k in ("pareto_k", "pareto_k_max"):
                        if pk_k in blk and blk[pk_k] is not None:
                            pk_ent.append((f"{pfx}.{pk_k}", _num(blk[pk_k])))
        sr_blk = canonical_conv.get("synthetic_recovery")
        if isinstance(sr_blk, dict):
            if "ess" in sr_blk:
                synth_ess.append(("convergence.synthetic_recovery.ess", _num(sr_blk.get("ess"))))
            if "rhat_max" in sr_blk and sr_blk.get("rhat_max") is not None:
                synth_rhat.append(("convergence.synthetic_recovery.rhat_max", _num(sr_blk.get("rhat_max"))))
            for sk, sv in sr_blk.items():
                if isinstance(sv, dict):
                    if "ess" in sv:
                        synth_ess.append((f"convergence.synthetic_recovery.{sk}.ess", _num(sv.get("ess"))))
                    if "rhat_max" in sv and sv.get("rhat_max") is not None:
                        synth_rhat.append((f"convergence.synthetic_recovery.{sk}.rhat_max", _num(sv.get("rhat_max"))))
    _collect_fork_invariance(cal_doc, metrics)

    # Issue #536: Cross-check output/posterior_diagnostics.json + declared posterior_draws_sha256 bindings
    # Capture calibration.json-only convergence baseline before merging sidecar worst-case entries
    cal_only_active_ess_present = any(not mw for _, _, mw in ess_ent)
    cal_only_ess = [float(v) for _, v, mw in ess_ent if not mw and v is not None and math.isfinite(v)]
    cal_only_rhat = [float(v) for _, v, mw in rhat_ent if not mw and v is not None and math.isfinite(v)]
    cal_min_ess = min(cal_only_ess) if cal_only_ess else None
    cal_max_rhat = max(cal_only_rhat) if cal_only_rhat else None

    # Resolve discarded/disqualified hypotheses recorded in calibration.json (dict OR list containers) so legacy entries in merged sidecars do not block healthy fits
    cal_discarded_hyps: set[str] = set()
    for map_k in ("hypotheses", "models", *_REJECTED_HYP_CONTAINER_KEYS):
        in_rej_map = map_k in _REJECTED_HYP_CONTAINER_KEYS
        in_hyp_m = map_k in ("hypotheses", "models")
        hm = cal_doc.get(map_k)
        if isinstance(hm, dict):
            for hk, hv in hm.items():
                hkl = str(hk).strip().lower()
                if isinstance(hv, dict) and _is_legit_disqualified(
                    hkl, hv, w_map,
                    w_primary=w_primary,
                    in_rejected_container=in_rej_map,
                    in_hyp_container=in_hyp_m,
                    multi_model_reg_active=is_mm_reg,
                    unweighted_active_hyps=unweighted_hyps,
                ):
                    cal_discarded_hyps.add(hkl)
        elif isinstance(hm, list):
            for it in hm[:30]:
                if not isinstance(it, dict):
                    continue
                it_k = str(
                    it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("id") or it.get("name") or ""
                ).strip().lower()
                if it_k and _is_legit_disqualified(
                    it_k, it, w_map,
                    w_primary=w_primary,
                    in_rejected_container=in_rej_map,
                    in_hyp_container=in_hyp_m,
                    multi_model_reg_active=is_mm_reg,
                    unweighted_active_hyps=unweighted_hyps,
                ):
                    cal_discarded_hyps.add(it_k)

    # Fill missing sibling ESS/R-hat on top-level/sampler wall-stop blocks from calibration.json baseline
    wall_stop_ent = [
        (
            wp,
            wr,
            we if we is not None else (cal_min_ess if wp in ("calibration.json", "sampler") else None),
            wrh if wrh is not None else (cal_max_rhat if wp in ("calibration.json", "sampler") else None),
            wmw,
        )
        for wp, wr, we, wrh, wmw in wall_stop_ent
    ]

    decl_t_pre = _to_float(samp.get("deep_mode_ess_target"))
    decl_m_pre, _ = _parse_strict_bool(samp.get("deep_mode_ess_target_met"))
    deep_active_any_stage = bool(is_deep or decl_m_pre is False or (decl_t_pre is not None and decl_t_pre >= 300.0))
    eff_ess_floor_any = 300.0 if deep_active_any_stage else 50.0

    sidecar_doc: dict[str, Any] | None = None
    out_dir_raw = (app_dir / "output") if app_dir is not None else None
    if app_dir is not None and out_dir_raw is not None:
        if out_dir_raw.is_symlink():
            hard.append("STALE_CALIBRATION_MISMATCH: output/ must not be a symlink")
        else:
            out_dir = out_dir_raw.resolve()
            pd_p = out_dir_raw / "posterior_diagnostics.json"
            if pd_p.is_symlink():
                hard.append("STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json must not be a symlink")
            elif pd_p.exists():
                try:
                    if not pd_p.is_file() or pd_p.resolve().parent != out_dir:
                        hard.append("STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json is not a regular file inside output/")
                    elif pd_p.stat().st_size > 16 * 1024 * 1024:
                        hard.append("STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json exceeds 16 MiB size cap")
                    else:
                        loaded_pd = _safe_read_json(pd_p)
                        if isinstance(loaded_pd, dict):
                            sidecar_doc = loaded_pd
                        else:
                            hard.append("STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json is unreadable or not a JSON object")
                except OSError as exc:
                    hard.append(f"STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json unreadable ({exc})")

    if isinstance(sidecar_doc, dict):
        _SC_SIG_KEYS = set(_ESS_KEYS) | set(_RHAT_KEYS) | {"rhat_max_inf", "parameters", "stopped_reason", "degenerate", "pareto_k", "pareto_k_max"}
        sc_items: list[tuple[str, dict[str, Any]]] = []
        seen_sc_keys: set[str] = set()
        raw_hyps = sidecar_doc.get("hypotheses")
        if raw_hyps is not None and not isinstance(raw_hyps, dict):
            hard.append("STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json 'hypotheses' must be a JSON object")
        elif isinstance(raw_hyps, dict):
            for hk, hv in raw_hyps.items():
                if isinstance(hv, dict):
                    sc_items.append((str(hk), hv))
                    seen_sc_keys.add(str(hk).strip().lower())
                else:
                    hard.append(f"STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json hypothesis '{hk}' is not a JSON object")
        # Also inspect any top-level hypothesis dict entries or direct top-level convergence fields (prevents {"hypotheses":{},"ess":1} bypass)
        for tk, tv in sidecar_doc.items():
            tkl = str(tk).strip().lower()
            if tk != "hypotheses" and tkl == "hypotheses":
                hard.append(f"STALE_CALIBRATION_MISMATCH: non-canonical '{tk}' key in output/posterior_diagnostics.json")
                continue
            if tkl in ("hypotheses", "schema", "posterior_draws_sha256", "draws_sha256", "parameters", "metadata") or tkl in seen_sc_keys:
                continue
            if isinstance(tv, dict) and any(sk in tv for sk in _SC_SIG_KEYS):
                sc_items.append((str(tk), tv))
                seen_sc_keys.add(tkl)
        if any(k in sidecar_doc for k in _SC_SIG_KEYS):
            top_lbl = str(sidecar_doc.get("label") or "H1")
            if top_lbl.strip().lower() not in seen_sc_keys:
                sc_items.append((top_lbl, sidecar_doc))
                seen_sc_keys.add(top_lbl.strip().lower())
            else:
                sc_items.append((f"__top__:{top_lbl}", sidecar_doc))
        if not sc_items:
            hard.append("STALE_CALIBRATION_MISMATCH: output/posterior_diagnostics.json contains 0 hypothesis diagnostic records")

        sc_sib_keys = {lbl.strip().lower() for lbl, _ in sc_items}
        sidecar_active_ess: list[tuple[str, float | None]] = []
        sidecar_active_rhat: list[tuple[str, float | None]] = []
        sidecar_fold_bad: list[str] = []
        for hlbl, hobj in sc_items:
            hl = hlbl.strip().lower()
            is_active_w = bool(hl in w_map and w_map[hl] > 1e-6)
            is_active_primary = bool(hl in w_primary and w_primary[hl] > 1e-6) if (w_primary and not is_mm_reg and hl in w_primary) else is_active_w
            if (
                _is_superseded_hist_key(hl, w_map, sibling_keys=sc_sib_keys)
                or _is_legit_disqualified(hl, hobj, w_map, w_primary=w_primary, multi_model_reg_active=is_mm_reg)
                or (hl in cal_discarded_hyps and not is_active_primary and hobj.get("disqualified_after_unlock") is not True)
            ):
                continue
            is_fold_entry = ("fold" in hl or "rolling" in hl) and not is_active_w
            mw = bool(hl in w_map and 0.0 < w_map[hl] <= 0.05)
            ess_k = next((ek for ek in ("ess", "posterior_ess", "effective_sample_size") if ek in hobj), None)
            h_ess = _num(hobj.get(ess_k)) if ess_k is not None else None
            rh_k = next((rk for rk in ("rhat_max", "rhat", "r_hat_max", "r_hat", "psrf", "split_rhat", "gelman_rubin") if rk in hobj), None)
            h_rh = float("inf") if hobj.get("rhat_max_inf") is True else (_num(hobj.get(rh_k)) if rh_k is not None else None)
            h_sr = _extract_wall_stop_reason(hobj.get("stopped_reason"))
            sc_path = f"posterior_diagnostics.json:{hlbl}"

            if is_fold_entry:
                if hobj.get("degenerate") is True:
                    sidecar_fold_bad.append(f"{sc_path} (degenerate=True)")
                if rh_k is not None or hobj.get("rhat_max_inf") is True:
                    if h_rh is None or not math.isfinite(h_rh):
                        if stage == "cal":
                            sidecar_fold_bad.append(f"{sc_path}.rhat_max=non-finite")
                        else:
                            warn.append(f"unconverged rolling-origin fold posterior in {sc_path}: rhat_max=non-finite")
                    else:
                        prev_mfr = _to_float(metrics.get("max_rolling_fold_rhat"))
                        if prev_mfr is None or h_rh > prev_mfr:
                            metrics["max_rolling_fold_rhat"] = round(h_rh, 4)
                        if h_rh > rhat_hard_cap:
                            if stage == "cal":
                                sidecar_fold_bad.append(f"{sc_path}.rhat_max={h_rh:.3f} (>{rhat_hard_cap:.2f})")
                            else:
                                warn.append(f"unconverged rolling-origin fold posterior in {sc_path}: rhat_max={h_rh:.3f} (>{rhat_hard_cap:.2f})")
                if ess_k is not None:
                    if h_ess is None or not math.isfinite(h_ess):
                        sidecar_fold_bad.append(f"{sc_path}.ess=non-finite")
                    elif h_ess < 20.0:
                        sidecar_fold_bad.append(f"{sc_path}.ess={h_ess:.1f} (<20)")
                continue

            if hobj.get("degenerate") is True and not mw:
                hard.append(f"{sc_path} reports degenerate=True (zero posterior mass)")
            if ess_k is not None:
                ess_ent.append((f"{sc_path}.{ess_k}", h_ess, mw))
                if not mw:
                    sidecar_active_ess.append((hlbl, h_ess))
            elif not mw:
                sidecar_active_ess.append((hlbl, None))
                ess_ent.append((f"{sc_path}.ess", None, mw))
            if rh_k is not None or hobj.get("rhat_max_inf") is True:
                rhat_ent.append((f"{sc_path}.{rh_k or 'rhat_max'}", h_rh, mw))
                if not mw:
                    sidecar_active_rhat.append((hlbl, h_rh))
            for pk_k in ("pareto_k", "pareto_k_max"):
                if pk_k in hobj and hobj.get(pk_k) is not None:
                    pk_ent.append((f"{sc_path}.{pk_k}", _num(hobj.get(pk_k))))
            if h_sr is not None:
                wall_stop_ent.append((sc_path, h_sr, h_ess, h_rh, mw))

        if sidecar_fold_bad:
            hard.append(f"unconverged rolling-origin fold posterior in posterior_diagnostics.json: {'; '.join(sidecar_fold_bad[:4])}")

        # Explicit stale-calibration mismatch detection when calibration.json appears converged while posterior_diagnostics.json fails
        sc_fin_rhat = [float(v) for _, v in sidecar_active_rhat if v is not None and math.isfinite(v)]
        sc_nonfin_rhat = [lbl for lbl, v in sidecar_active_rhat if v is None or not math.isfinite(v)]
        sc_fin_ess = [float(v) for _, v in sidecar_active_ess if v is not None and math.isfinite(v)]
        sc_nonfin_ess = [lbl for lbl, v in sidecar_active_ess if v is None or not math.isfinite(v)]
        sc_worst_rhat = max(sc_fin_rhat) if sc_fin_rhat else None
        sc_min_ess = min(sc_fin_ess) if sc_fin_ess else None
        if sc_worst_rhat is not None:
            metrics["posterior_diagnostics_rhat_max"] = round(sc_worst_rhat, 4)
        if sc_min_ess is not None:
            metrics["posterior_diagnostics_min_ess"] = round(sc_min_ess, 2)

        stale_reasons: list[str] = []
        if not rhat_exempt and cal_max_rhat is not None and cal_max_rhat <= rhat_hard_cap:
            if sc_nonfin_rhat:
                stale_reasons.append(f"calibration.json rhat_max={cal_max_rhat:.3f}<={rhat_hard_cap:.2f} vs non-finite sidecar rhat at {', '.join(sc_nonfin_rhat[:3])}")
            elif sc_worst_rhat is not None and sc_worst_rhat > rhat_hard_cap:
                stale_reasons.append(f"calibration.json rhat_max={cal_max_rhat:.3f}<={rhat_hard_cap:.2f} vs posterior_diagnostics.json rhat_max={sc_worst_rhat:.3f}>{rhat_hard_cap:.2f}")
        if cal_min_ess is not None and cal_min_ess >= eff_ess_floor_any:
            if sc_nonfin_ess:
                stale_reasons.append(f"calibration.json ess={cal_min_ess:.1f}>={eff_ess_floor_any:.0f} vs non-finite/missing sidecar ess at {', '.join(sc_nonfin_ess[:3])}")
            elif sc_min_ess is not None and sc_min_ess < eff_ess_floor_any:
                stale_reasons.append(f"calibration.json ess={cal_min_ess:.1f}>={eff_ess_floor_any:.0f} vs posterior_diagnostics.json ess={sc_min_ess:.1f}<{eff_ess_floor_any:.0f}")
        if stale_reasons:
            hard.append(
                f"STALE_CALIBRATION_MISMATCH: stale calibration.json disagrees with posterior_diagnostics.json ({'; '.join(stale_reasons[:3])})"
            )

    # Surface early wall-stop notes as warnings (ESS and R-hat hard gates enforce actual convergence)
    for ws_path, ws_reason, ws_ess, _ws_rh, _ws_mw in wall_stop_ent:
        warn.append(f"sampler stopped early at {ws_path} (stopped_reason='{ws_reason}', ess={ws_ess!r})")

    # Issue #536: Verify any declared posterior_draws_sha256 / draws_sha256 hash bindings against disk files under output/
    if app_dir is not None and out_dir_raw is not None and not out_dir_raw.is_symlink():
        out_dir_res = out_dir_raw.resolve()
        cal_draw_hashes: dict[str, set[str]] = {}
        sc_draw_hashes: dict[str, set[str]] = {}
        hash_errors: list[str] = []

        def _norm_draw_rel(raw_fn: Any, src_lbl: str) -> str | None:
            if not isinstance(raw_fn, str) or not raw_fn.strip():
                hash_errors.append(f"{src_lbl}: empty or non-string posterior_draws_sha256 path {raw_fn!r}")
                return None
            rel_n = raw_fn.strip().replace("\\", "/")
            while rel_n.startswith("./"):
                rel_n = rel_n[2:]
            if rel_n.startswith("output/"):
                rel_n = rel_n[len("output/") :]
            p_chk = Path(rel_n)
            if not rel_n or p_chk.is_absolute() or ".." in p_chk.parts:
                hash_errors.append(f"{src_lbl}: unsafe posterior_draws_sha256 path {raw_fn!r}")
                return None
            return p_chk.as_posix()

        def _collect_draw_hashes(doc_obj: Any, dst: dict[str, set[str]], src_lbl: str, *, _depth: int = 0, _in_active: bool = False, _in_rejected: bool = False) -> None:
            if not isinstance(doc_obj, dict) or _depth > 3:
                return
            for hk in ("posterior_draws_sha256", "draws_sha256"):
                if hk not in doc_obj or doc_obj.get(hk) is None:
                    continue
                val = doc_obj.get(hk)
                if isinstance(val, dict):
                    for fn, digest in val.items():
                        rel_n = _norm_draw_rel(fn, f"{src_lbl}.{hk}")
                        if rel_n is not None:
                            dst.setdefault(rel_n, set()).add(str(digest or "").strip().lower() if isinstance(digest, str) else f"__bad__:{type(digest).__name__}")
                elif isinstance(val, str):
                    d_hex = val.strip().lower()
                    p_ref = doc_obj.get("posterior_draws_file") or doc_obj.get("draws_file") or doc_obj.get("draws_path")
                    rel_n = _norm_draw_rel(p_ref, f"{src_lbl}.{hk}")
                    if rel_n is not None:
                        dst.setdefault(rel_n, set()).add(d_hex)
                else:
                    hash_errors.append(f"{src_lbl}.{hk}: malformed binding type {type(val).__name__}")
            sib_k = {str(x).strip().lower() for x in doc_obj}
            for k, v in doc_obj.items():
                kl = str(k).lower()
                c_act = _in_active or bool(kl in w_map and w_map[kl] > 1e-6)
                c_rej = (kl in _REJECTED_HYP_CONTAINER_KEYS) and not c_act
                if _is_superseded_hist_key(kl, w_map, in_active_hyp=_in_active, sibling_keys=sib_k) or kl in _NON_CONVERGENCE_SKIP_KEYS:
                    continue
                if isinstance(v, dict) and not _is_legit_disqualified(
                    kl, v, w_map,
                    w_primary=w_primary,
                    in_rejected_container=_in_rejected,
                    in_active_hyp=_in_active,
                    multi_model_reg_active=is_mm_reg,
                ):
                    _collect_draw_hashes(v, dst, f"{src_lbl}.{k}", _depth=_depth + 1, _in_active=c_act, _in_rejected=c_rej)

        _collect_draw_hashes(cal_doc, cal_draw_hashes, "calibration.json")
        if isinstance(sidecar_doc, dict):
            _collect_draw_hashes(sidecar_doc, sc_draw_hashes, "posterior_diagnostics.json")

        all_bound_rels = sorted(set(cal_draw_hashes) | set(sc_draw_hashes))
        for rel_n in all_bound_rels:
            c_set = cal_draw_hashes.get(rel_n, set())
            s_set = sc_draw_hashes.get(rel_n, set())
            union_set = c_set | s_set
            if len(c_set) > 1:
                hash_errors.append(f"{rel_n}: conflicting posterior_draws_sha256 entries within calibration.json")
                continue
            if len(s_set) > 1:
                hash_errors.append(f"{rel_n}: conflicting posterior_draws_sha256 entries within posterior_diagnostics.json")
                continue
            if len(union_set) > 1:
                hash_errors.append(f"{rel_n}: calibration.json sha256 != posterior_diagnostics.json sha256")
                continue
            exp_hex = next(iter(union_set))
            if not re.fullmatch(r"[0-9a-f]{64}", exp_hex):
                hash_errors.append(f"{rel_n}: malformed posterior_draws_sha256={exp_hex!r}")
                continue
            cand_p = out_dir_res / rel_n
            if _has_symlink_component(cand_p, out_dir_res) or not cand_p.is_file():
                hash_errors.append(f"{rel_n}: declared draw file missing or symlinked")
                continue
            try:
                cand_res = cand_p.resolve()
                if out_dir_res not in cand_res.parents:
                    hash_errors.append(f"{rel_n}: path escapes output/")
                    continue
                actual_hex = _sha256(cand_res)
            except OSError as exc:
                hash_errors.append(f"{rel_n}: unreadable ({exc})")
                continue
            if actual_hex != exp_hex:
                hash_errors.append(f"{rel_n}: sha256 mismatch (declared {exp_hex[:12]} vs disk {actual_hex[:12]})")

        # If posterior_draws_sha256 bindings are declared, ensure NO on-disk posterior draw file under output/ (incl. subdirs) is left unbound
        if all_bound_rels:
            from v3.lib.calib import compute_posterior_draws_sha256 as _discover_disk_draws
            disk_draws = _discover_disk_draws(out_dir_raw)
            bound_set = set(all_bound_rels)
            unbound = sorted(rel for rel in disk_draws if rel not in bound_set)
            if unbound:
                hash_errors.append(f"unbound posterior draw file(s) omitted from posterior_draws_sha256: {', '.join(unbound[:4])}")

        if hash_errors:
            hard.append(f"STALE_CALIBRATION_MISMATCH: posterior_draws_sha256 binding failed: {'; '.join(hash_errors[:4])}")
        elif all_bound_rels:
            metrics["posterior_draws_sha256_verified"] = True

    # Bug #3 TAIL_EXPLOSION, SOLVER_NON_CONSERVATION, NEGATIVE_TRAIN_R2 emission
    tail_hits: list[str] = list(dict.fromkeys(tail_flag_hits))
    _scan_dict_tail_explosion(
        cal_doc, "calibration.json", tail_hits,
        w_map=w_map, w_primary=w_primary, multi_model_reg_active=is_mm_reg,
    )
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

    # Production ESS (<50 hard CONV_ESS; 50<=ESS<200 soft warn; deep Stage 2a floor=300, target=500)
    active_ess, minor_ess = [(p, v) for p, v, mw in ess_ent if not mw], [(p, v) for p, v, mw in ess_ent if mw]
    if not active_ess or not cal_only_active_ess_present:
        hard.append("calibration.json missing finite posterior ESS ('ess') for active model(s)")
    if active_ess:
        if (bad_ess := [p for p, v in active_ess if v is None or not math.isfinite(v)]):
            hard.append(f"calibration.json reports non-finite/malformed posterior ESS at {', '.join(bad_ess[:3])}")
        elif (fin_ess := [(p, float(v)) for p, v in active_ess if v is not None and math.isfinite(v)]):
            min_p, min_e = min(fin_ess, key=lambda x: x[1])
            metrics["posterior_ess"], metrics["posterior_ess_min_path"] = min_e, min_p
            decl_t = _to_float(samp.get("deep_mode_ess_target"))
            decl_m, decl_bad = _parse_strict_bool(samp.get("deep_mode_ess_target_met"))
            if stage == "cal" and decl_bad:
                hard.append(f"malformed sampler.deep_mode_ess_target_met={samp.get('deep_mode_ess_target_met')!r}")
            deep_on = stage == "cal" and bool(is_deep or decl_m is False or (decl_t is not None and decl_t >= 300.0))
            if min_e < 50.0:
                hard.append(f"low posterior ESS={min_e:.1f} (<50) at {min_p}; increase sampling budget or improve proposal")
            elif deep_on:
                tval = float(decl_t) if (decl_t is not None and decl_t >= 300.0) else 500.0
                metrics["deep_ess_hard_floor"], metrics["deep_ess_target"] = 300.0, tval
                if min_e < 300.0:
                    metrics["deep_ess_status"] = "below_hard_floor"
                    hard.append(f"low deep-mode posterior ESS={min_e:.1f} (<300 Stage-2a hard floor; target={tval:.0f}) at {min_p}")
                elif min_e < tval or decl_m is False:
                    metrics["deep_ess_status"] = "above_floor_below_target"
                    warn.append(f"deep-mode posterior ESS={min_e:.1f} cleared hard floor (300) but missed target ({tval:.0f}) at {min_p}")
                else:
                    metrics["deep_ess_status"] = "target_met"
            elif min_e < 200.0:
                warn.append(f"moderate posterior ESS={min_e:.1f} (50<=ESS<200) at {min_p}; disclose Monte Carlo uncertainty caveat")
    for mp, mv in minor_ess:
        if mv is not None and math.isfinite(mv) and mv < 200.0:
            warn.append(f"low posterior ESS={mv:.1f} (<200) on minor-weight hypothesis ({mp})")

    # Synthetic-recovery ESS (advisory warning; target >=80)
    if synth_crash:
        warn.append(f"synthetic-recovery posterior reported crash/error at {', '.join(synth_crash[:3])}")
    if synth_ess:
        if (bad_se := [p for p, v in synth_ess if v is None or not math.isfinite(v)]):
            warn.append(f"synthetic-recovery posterior reports non-finite ESS at {', '.join(bad_se[:3])}")
        if (fin_se := [(p, float(v)) for p, v in synth_ess if v is not None and math.isfinite(v)]):
            sp_min, sv_min = min(fin_se, key=lambda x: x[1])
            metrics["synthetic_recovery_min_ess"] = round(sv_min, 2)
            if sv_min < 80.0:
                warn.append(f"low synthetic-recovery ESS={sv_min:.1f} (<80 target) at {sp_min}; disclose synthetic-recovery Monte Carlo caveat")

    if stage == "cal":
        adv_only_flag = is_stage2a_verdict_advisory_only(cal_doc)
        has_verdict_container = any(
            isinstance(cal_doc.get(sk), dict) and bool(cal_doc.get(sk))
            for sk in ("stage2a_status", "stage2a_verdict", "calibration_verdict")
        )
        top_st_norm = str(cal_doc.get("calibration_status") or cal_doc.get("status") or "").strip().lower().replace("-", "_").replace(" ", "_")
        if has_verdict_container or top_st_norm:
            metrics["stage2a_status_advisory_only"] = adv_only_flag
        if top_st_norm.startswith(("blocked", "abstain")) or top_st_norm in ("failed", "invalid", "unconverged", "degenerate", "incomplete", "structural_failure", "structural_abstention", "honest_abstention"):
            hard.append(f"calibration.json calibration_status explicitly reports '{top_st_norm}'")
        for sk in ("stage2a_status", "stage2a_verdict", "calibration_verdict"):
            s2a = cal_doc.get(sk) if isinstance(cal_doc.get(sk), dict) else {}
            if not s2a:
                continue
            rv, rb = _parse_strict_bool(s2a.get("ready_for_policy_runs"))
            av, ab = _parse_strict_bool(s2a.get("acceptance_gates_cleared"))
            uv, ub = _parse_strict_bool(s2a.get("ready_for_holdout_unlock"))
            hv, hb = _parse_strict_bool(s2a.get("holdout_unlock_ready"))
            st_norm = str(s2a.get("status") or "").strip().lower().replace("-", "_").replace(" ", "_")
            dec_norm = str(s2a.get("decision") or "").strip().upper()
            abst_txt = str(s2a.get("abstention") or "").strip()
            abst_type = str(s2a.get("abstention_type") or "").strip().lower().replace("-", "_")
            explicit_abst = bool(
                abst_txt
                or s2a.get("structural_abstention")
                or dec_norm == "HONEST_ABSTENTION"
                or st_norm.startswith(("blocked", "abstain"))
                or st_norm in ("structural_failure", "structural_abstention", "honest_abstention", "timed_out", "timeout", "error", "running", "in_progress")
                or abst_type in ("structural_model_failure", "structural_abstention", "honest_abstention", "data_insufficient")
            )
            st_bad = explicit_abst or st_norm in ("not_ready", "failed", "invalid", "blocked", "unconverged", "degenerate", "incomplete", "not_admitted")
            if rb or ab or ub or hb:
                hard.append(f"calibration.json {sk} has malformed non-boolean ready_for_policy_runs/acceptance_gates_cleared")
            elif sk == "stage2a_status" and (rv is False or av is False) and not explicit_abst:
                hard.append("calibration.json stage2a_status explicitly reports ready_for_policy_runs=False / acceptance_gates_cleared=False")
            elif rv is False or av is False or uv is False or hv is False or st_bad:
                reasons = [
                    lbl for flag, lbl in (
                        (rv is False, "ready_for_policy_runs=False"),
                        (av is False, "acceptance_gates_cleared=False"),
                        (uv is False, "ready_for_holdout_unlock=False"),
                        (hv is False, "holdout_unlock_ready=False"),
                        (bool(st_norm) and st_bad, f"status='{st_norm}'"),
                        (bool(s2a.get("structural_abstention")), "structural_abstention=True"),
                        (dec_norm == "HONEST_ABSTENTION", "decision='HONEST_ABSTENTION'"),
                        (bool(abst_txt) and not st_norm, "abstention"),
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
            if mr > rhat_hard_cap:
                cap_note = f"contract rhat_max={rhat_hard_cap:.2f}" if contract_rhat_max is not None else "1.20"
                hard.append(f"non-converged {lbl} chains: max R-hat={mr:.4f} (>{cap_note}) at {mp}")
            elif mr > 1.05:
                if record_prod:
                    metrics["posterior_rhat_borderline"] = True
                warn.append(f"borderline {lbl} chain R-hat={mr:.4f} (>1.05, <={rhat_hard_cap:.2f}) at {mp}; disclose moderate mixing caveat")

    if not rhat_exempt:
        # Codex P1 #6: When an explicit contract rhat_max is declared, enforce it across ALL positive-weight hypotheses (incl. regularized 5% floor)
        active_rh = [(p, v) for p, v, mw in rhat_ent if (not mw or contract_rhat_max is not None)]
        if active_rh:
            _eval_rhat(active_rh, "posterior", True)
        elif is_mcmc:
            warn.append(f"MCMC sampler ('{meth}') reported no R-hat/PSRF diagnostic in calibration.json")
        if synth_rhat:
            _eval_rhat(synth_rhat, "synthetic-recovery", False)
        if app_dir is not None:
            _audit_frozen_draws_split_rhat(
                app_dir, hard, warn, metrics, rhat_hard_cap=rhat_hard_cap, stage=stage,
                w_map=w_map, w_primary=w_primary, is_mm_reg=is_mm_reg, cal_discarded_hyps=cal_discarded_hyps,
                cal_doc=cal_doc,
            )

    if (fin_pk := [(p, float(v)) for p, v in pk_ent if v is not None and math.isfinite(v)]):
        pk_p, pk_v = max(fin_pk, key=lambda x: x[1])
        metrics["posterior_pareto_k"] = pk_v
        if pk_v > 1.0:
            hard.append(f"unreliable importance sampling tail: pareto_k={pk_v:.3f} (>1.0) at {pk_p}")
        elif pk_v > 0.7:
            warn.append(f"elevated importance-sampling pareto_k={pk_v:.3f} (>0.7) at {pk_p}")

    # Surrogate calibration fidelity audit (blocks unverified or failed GP surrogates on ALL active hypotheses w > 1e-6)
    active_surr = [(sp, sobj) for sp, sobj, _mw in surr_ent]
    if active_surr:
        _audit_surrogate_entries(cal_doc, hard, warn, metrics, active_surr=active_surr, w_map=w_map)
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
    w_map: dict[str, float] | None = None,
) -> None:
    """Validate surrogate calibration audit blocks strictly (rejects missing/sparse audits and non-finite blowup)."""
    entries = active_surr
    if entries is None:
        entries = []
        w_eff_map = (
            _extract_active_weight_map(cal_doc)
            if w_map is None
            else {str(k).strip().lower(): float(v) for k, v in w_map.items()}
        )
        w_primary, is_mm_reg = _extract_primary_weight_map(cal_doc)
        unweighted_hyps = _unweighted_active_hyps(cal_doc)

        def _collect(obj: Any, path: str, *, _in_active: bool = False, _in_rejected: bool = False, _in_hyp_map: bool = False) -> None:
            if not isinstance(obj, dict):
                return
            is_s = (
                obj.get("surrogate_approximation") is True
                or isinstance(obj.get("surrogate_audit"), dict)
                or bool(_SURROGATE_METHOD_RE.search(str(obj.get("method") or obj.get("sampler_type") or "")))
            )
            if is_s:
                entries.append((f"{label_prefix}:{path}" if label_prefix else (path or "calibration.json"), obj))
            sib_k = {str(x).strip().lower() for x in obj}
            for k, v in obj.items():
                kl = str(k).lower()
                kl_is_act = bool(w_eff_map and kl in w_eff_map and w_eff_map[kl] > 1e-6)
                c_act = _in_active or kl_is_act
                c_rej = (kl in _REJECTED_HYP_CONTAINER_KEYS) and not c_act
                c_hyp = (kl in ("hypotheses", "models")) and not c_act
                if (
                    kl in _NON_CONVERGENCE_SKIP_KEYS
                    or _is_superseded_hist_key(kl, w_eff_map, in_active_hyp=_in_active, sibling_keys=sib_k)
                    or (("fold" in kl or "rolling" in kl) and not kl_is_act)
                    or (any(t in kl for t in _SYNTH_REC_TOKENS) and not kl_is_act)
                ):
                    continue
                if isinstance(v, dict) and _is_legit_disqualified(
                    kl, v, w_eff_map,
                    w_primary=w_primary,
                    in_rejected_container=_in_rejected,
                    in_hyp_container=_in_hyp_map,
                    in_active_hyp=_in_active,
                    multi_model_reg_active=is_mm_reg,
                    unweighted_active_hyps=unweighted_hyps,
                ):
                    continue
                if isinstance(v, dict):
                    _collect(v, f"{path}.{k}".lstrip("."), _in_active=c_act, _in_rejected=c_rej, _in_hyp_map=c_hyp)
                elif isinstance(v, list):
                    for i, it in enumerate(v[:30]):
                        if isinstance(it, dict):
                            it_k = str(
                                it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("id") or it.get("name") or ""
                            ).strip().lower()
                            if it_k and _is_legit_disqualified(
                                it_k, it, w_eff_map,
                                w_primary=w_primary,
                                in_rejected_container=c_rej,
                                in_hyp_container=c_hyp,
                                in_active_hyp=c_act,
                                multi_model_reg_active=is_mm_reg,
                                unweighted_active_hyps=unweighted_hyps,
                            ):
                                continue
                            it_act = c_act or bool(it_k and w_eff_map and it_k in w_eff_map and w_eff_map[it_k] > 1e-6)
                            _collect(it, f"{path}.{k}[{i}]".lstrip("."), _in_active=it_act, _in_rejected=False, _in_hyp_map=False)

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


def _iter_active_hypothesis_blocks(
    cal_doc: dict[str, Any],
    w_map: dict[str, float],
    *,
    sealed_preholdout: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    """Yield active (label, sub_dict) pairs for Deep Mode `hypotheses` / `models` containers."""
    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    w_primary, is_mm_reg = _extract_primary_weight_map(cal_doc)
    unweighted_hyps = _unweighted_active_hyps(cal_doc)
    for map_k in ("hypotheses", "models"):
        if not isinstance(hyps := cal_doc.get(map_k), dict):
            continue
        for hk, hv in hyps.items():
            if not isinstance(hv, dict):
                continue
            hkl = str(hk).strip().lower()
            if sealed_preholdout and _is_holdout_key_name(hk):
                continue
            if hkl in seen or _is_legit_disqualified(
                hkl, hv, w_map,
                w_primary=w_primary,
                in_hyp_container=True,
                multi_model_reg_active=is_mm_reg,
                unweighted_active_hyps=unweighted_hyps,
            ):
                continue
            seen.add(hkl)
            out.append((f"{map_k}.{hk}", hv))
    return out


def is_stage2a_verdict_advisory_only(cal_doc: Any) -> bool:
    """Return True iff calibration.json verdict containers reflect strictly advisory notes (not abstention/incomplete/error)."""
    if not isinstance(cal_doc, dict):
        return False
    top_st = str(cal_doc.get("calibration_status") or cal_doc.get("status") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if top_st.startswith(("blocked", "abstain")) or top_st in (
        "failed", "invalid", "unconverged", "degenerate", "incomplete",
        "structural_failure", "structural_abstention", "honest_abstention",
    ):
        return False
    verdict_containers = [
        cal_doc.get(vk)
        for vk in ("stage2a_status", "stage2a_verdict", "calibration_verdict")
        if isinstance(cal_doc.get(vk), dict) and cal_doc.get(vk)
    ]
    if not verdict_containers:
        return False
    for s2s in verdict_containers:
        st0 = str(s2s.get("status") or "").strip().lower().replace("-", "_").replace(" ", "_")
        dec0 = str(s2s.get("decision") or "").strip().upper()
        abst0 = str(s2s.get("abstention") or "").strip()
        abst_type0 = str(s2s.get("abstention_type") or "").strip().lower().replace("-", "_")
        malformed_bool = any(
            k in s2s and s2s[k] is not None and not isinstance(s2s[k], bool)
            for k in ("ready_for_policy_runs", "acceptance_gates_cleared", "ready_for_holdout_unlock", "holdout_unlock_ready")
        )
        if (
            malformed_bool
            or abst0
            or s2s.get("structural_abstention")
            or dec0 == "HONEST_ABSTENTION"
            or st0.startswith(("blocked", "abstain"))
            or st0 in (
                "structural_failure", "structural_abstention", "honest_abstention", "failed",
                "invalid", "degenerate", "incomplete", "timed_out", "timeout", "error",
                "unconverged", "running", "in_progress",
            )
            or abst_type0 in ("structural_model_failure", "structural_abstention", "honest_abstention", "data_insufficient")
        ):
            return False
    return True


_DT_FIT_KEYS = ("dt_fit", "calibration_dt", "fit_dt")
_DT_PROD_KEYS = ("dt_prod", "production_dt", "policy_dt")


def _audit_dt_fit_prod_parity(
    nb: dict[str, Any],
    lbl: str,
    hard: list[str],
    warn: list[str],
    *,
    dtb: float | None = None,
    parity_rmax: float | None = None,
    has_informative_sh: bool = False,
    has_sh_failures: bool = False,
) -> None:
    """Pre-unlock dt_fit == dt_prod parity check (rejects malformed/one-sided declarations and vacuous proofs)."""
    has_fit = any(k in nb for k in _DT_FIT_KEYS)
    has_prod = any(k in nb for k in _DT_PROD_KEYS)
    if not has_fit and not has_prod:
        return
    raw_fit = next((nb[k] for k in _DT_FIT_KEYS if k in nb), None)
    raw_prod = next((nb[k] for k in _DT_PROD_KEYS if k in nb), None)
    dt_fit = None if isinstance(raw_fit, bool) else _to_float(raw_fit)
    dt_prod = None if isinstance(raw_prod, bool) else _to_float(raw_prod)
    if (
        not has_fit or not has_prod
        or dt_fit is None or dt_prod is None
        or not (math.isfinite(dt_fit) and math.isfinite(dt_prod) and dt_fit > 0.0 and dt_prod > 0.0)
    ):
        hard.append(
            f"step-halving numerical discretization mismatch ({lbl}): incomplete or invalid timestep declaration "
            f"(dt_fit={raw_fit!r}, dt_prod={raw_prod!r})"
        )
        return
    dt_rel = abs(dt_fit - dt_prod) / max(dt_fit, dt_prod)
    if dt_rel <= 0.01:
        return
    covers_coarse = bool(dtb is not None and math.isfinite(dtb) and dtb >= 0.99 * max(dt_fit, dt_prod))
    if (
        not has_sh_failures
        and has_informative_sh
        and covers_coarse
        and parity_rmax is not None
        and math.isfinite(parity_rmax)
        and parity_rmax <= 0.05
        and nb.get("passed") is not False
    ):
        warn.append(
            f"calibration dt_fit={dt_fit:g} differs from production dt_prod={dt_prod:g} at {lbl} "
            f"(verified within step-halving diff={parity_rmax:.2%}; prefer dt_fit == dt_prod)"
        )
    else:
        hard.append(
            f"step-halving numerical discretization mismatch ({lbl}): calibration dt_fit={dt_fit:g} != "
            f"production dt_prod={dt_prod:g} ({100.0 * dt_rel:.1f}% diff) without verified informative step-halving proof covering max(dt_fit, dt_prod)"
        )


def _audit_single_step_halving(
    nb: dict[str, Any],
    lbl: str,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    is_primary: bool = True,
) -> None:
    td = str(nb.get("time_discretization") or "fixed_dt").strip().lower()
    if td in ("structural", "exact_discrete") or (td == "adaptive" and nb.get("applicable") is False):
        return
    hard_before = len(hard)
    if nb.get("passed") is False:
        hard.append(f"calibration.json {lbl} step-halving gate reported passed=False")
    # Also audit any nested lever/policy step-halving maps BEFORE early-return on missing baseline maps (Codex P1 #13)
    for lb_k, lh_k in (("lever_values_base", "lever_values_half"), ("policy_values_base", "policy_values_half")):
        lvb, lvh = nb.get(lb_k), nb.get(lh_k)
        if isinstance(lvb, dict) and isinstance(lvh, dict) and (lvb or lvh):
            sub_nb = {**nb, "values_base": lvb, "values_half": lvh}
            sub_nb.pop(lb_k, None)
            sub_nb.pop(lh_k, None)
            _audit_single_step_halving(sub_nb, f"{lbl}.{lb_k}", hard, warn, metrics, is_primary=False)
    vb, vh = nb.get("values_base"), nb.get("values_half")
    if not (isinstance(vb, dict) and isinstance(vh, dict) and (vb or vh)):
        _audit_dt_fit_prod_parity(nb, lbl, hard, warn, has_sh_failures=(len(hard) > hard_before))
        return
    if not (ck := sorted(set(vb) & set(vh))):
        hard.append(f"invalid step-halving {lbl}: values_base and values_half share 0 overlapping metric keys")
    dtb, dth = _to_float(nb.get("dt_base")), _to_float(nb.get("dt_half"))
    if dtb is None or dth is None or not (math.isfinite(dtb) and math.isfinite(dth) and dtb > 0 and dth > 0):
        if "dt_base" in nb or "dt_half" in nb:
            hard.append(f"invalid step-halving discretization ({lbl}): dt_base={dtb!r}, dt_half={dth!r}")
    elif (td == "fixed_dt" and not (0.45 <= dth / dtb <= 0.55)) or (td == "adaptive" and dth / dtb >= 0.90):
        hard.append(f"invalid step-halving discretization ({lbl}): dt_half/dt_base={dth / dtb:.3f}")
    rr, ra = _to_float(nb.get("rtol")), _to_float(nb.get("atol"))
    if (rr is not None and (not math.isfinite(rr) or rr < 0)) or (ra is not None and (not math.isfinite(ra) or ra < 0 or ra > 1.0)):
        hard.append(f"invalid step-halving {lbl} tolerances: rtol={rr!r}, atol={ra!r}")
    rtol = min(rr, 0.10) if (rr is not None and math.isfinite(rr) and rr >= 0) else 0.10
    atol = min(ra, 1.0) if (ra is not None and math.isfinite(ra) and ra >= 0) else 1e-6
    dm, mcse_m = _to_float(nb.get("decision_margin")), (nb.get("mcse_by_metric") if isinstance(nb.get("mcse_by_metric"), dict) else {})
    bad, rmax, parity_rmax, has_nonfinite, n_nonzero, n_parity_informative = [], 0.0, 0.0, False, 0, 0
    for mk in ck:
        v0, v1 = _to_float(vb[mk]), _to_float(vh[mk])
        if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
            bad.append(f"{mk}=non-finite")
            has_nonfinite = True
            continue
        adiff, sc = abs(v1 - v0), max(abs(v0), abs(v1))
        if sc > 1e-12:
            n_parity_informative += 1
            parity_rmax = max(parity_rmax, adiff / sc)
        if sc > atol:
            n_nonzero += 1
        rmax = max(rmax, rd := (adiff / sc) if sc > atol else 0.0)
        mc = v if ((v := _to_float(mcse_m.get(mk))) is not None and math.isfinite(v) and v > 0.0) else 0.0
        if not (adiff <= (atol + rtol * sc + 3.0 * mc) or (dm is not None and math.isfinite(dm) and abs(dm) > atol and adiff / abs(dm) <= 0.20)):
            bad.append(f"{mk} (rel={rd:.1%})")
    if is_primary:
        metrics["step_halving_recomputed_max_rel_diff"] = round(rmax, 4)
        if not has_nonfinite and ck and n_nonzero > 0:
            metrics["dt_halving_max_rel_diff"] = round(rmax, 6)
            metrics["_dt_halving_max_rel_diff_exact"] = rmax
            if dtb is not None and math.isfinite(dtb) and dtb > 0:
                metrics["_dt_halving_dt_base"] = dtb
    if bad:
        hard.append(f"step-halving numerical discretization non-convergence ({lbl}, host-recomputed): {'; '.join(bad[:4])}")
    elif rmax > 0.01:
        warn.append(f"dt_halving_max_rel_diff={rmax:.4f} ({lbl}, >1%): verify timestep invariance on calibration and policy outputs")
    _audit_dt_fit_prod_parity(
        nb, lbl, hard, warn,
        dtb=dtb,
        parity_rmax=(parity_rmax if (not has_nonfinite and ck and n_parity_informative > 0) else None),
        has_informative_sh=(not has_nonfinite and n_parity_informative > 0),
        has_sh_failures=(len(hard) > hard_before),
    )


_STEP_HALVING_POLICY_TOKENS = (
    "lever", "policy", "intervention", "averted", "prevented", "avoided",
    "scenario", "arm", "icer", "daly", "qaly", "cost", "delta", "inc", "vacc", "screen", "treat",
)


def _audit_step_halving(
    cal_doc: dict[str, Any],
    app_dir: Path,
    w_map: dict[str, float],
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    sealed_preholdout: bool = False,
    stage: str = "full",
    locked_contract_path: str | Path | None = None,
) -> None:
    for sk_n, sv_n in (cal_doc.get("stage2a_status") if isinstance(cal_doc.get("stage2a_status"), dict) else {}).items():
        if "numerical_gate_pass" not in str(sk_n).lower():
            continue
        if sv_n is False:
            hard.append(f"calibration.json reports failed numerical step-halving gate ({sk_n}=False)")
        elif isinstance(sv_n, dict) and (failed := [hk for hk, hv in sv_n.items() if hv is False and not (w_map and w_map.get(str(hk).lower(), 1.0) <= 1e-6)]):
            hard.append(f"calibration.json reports failed numerical step-halving gate ({sk_n}) on {', '.join(failed)}")
    nb = cal_doc.get("numerical_integrity") or cal_doc.get("step_halving") or cal_doc.get("numerics")
    found_any = False
    all_sh_keys: list[str] = []
    if isinstance(nb, dict):
        found_any = True
        _audit_single_step_halving(nb, "numerical_integrity", hard, warn, metrics, is_primary=True)
        for vk in ("values_base", "lever_values_base", "policy_values_base"):
            if isinstance(nb.get(vk), dict):
                all_sh_keys.extend(str(k).lower() for k in nb[vk])
    for h_lbl, h_sub in _iter_active_hypothesis_blocks(cal_doc, w_map, sealed_preholdout=sealed_preholdout):
        h_nb = h_sub.get("numerical_integrity") or h_sub.get("step_halving") or h_sub.get("numerics")
        if isinstance(h_nb, dict):
            found_any = True
            _audit_single_step_halving(h_nb, f"{h_lbl}.numerical_integrity", hard, warn, metrics, is_primary=(not isinstance(nb, dict)))
            for vk in ("values_base", "lever_values_base", "policy_values_base"):
                if isinstance(h_nb.get(vk), dict):
                    all_sh_keys.extend(str(k).lower() for k in h_nb[vk])
    if not found_any and _detect_workspace_v352(app_dir):
        warn.append("calibration.json missing 'numerical_integrity' step-halving/discretization record")
    elif found_any and all_sh_keys and stage == "full" and not sealed_preholdout:
        from v3.snapshots import extract_contract_policy_levers
        dc_p = Path(locked_contract_path) if locked_contract_path is not None else (app_dir / "decision_contract.yaml")
        contract_levers = extract_contract_policy_levers(app_dir, contract_path=dc_p)
        if contract_levers and not any(any(tok in k for tok in _STEP_HALVING_POLICY_TOKENS) for k in all_sh_keys):
            warn.append(
                "STEP_HALVING_BASELINE_ONLY: numerical_integrity step-halving check covers baseline outputs only; "
                "include at least one active policy/intervention lever output (e.g. cases_averted / dalys_averted) in dt/2 checks"
            )


_BURNIN_RESULT_KEYS = frozenset({
    "burnin_stationarity_max_rel_drift", "burnin_dt_matches_prod_dt", "per_metric", "passed", "non_stationary_justified",
})


def _extract_burnin_block(doc: dict[str, Any]) -> tuple[Any, bool]:
    """Return (burnin_block, explicitly_present_key) without mistaking a config-only `burnin: {years: 50}` dict for a result."""
    if "burnin_equilibrium" in doc:
        return doc.get("burnin_equilibrium"), True
    nb = doc.get("numerical_integrity") if isinstance(doc.get("numerical_integrity"), dict) else {}
    if "burnin_equilibrium" in nb:
        return nb.get("burnin_equilibrium"), True
    if isinstance(b_alt := doc.get("burnin"), dict) and any(k in b_alt for k in _BURNIN_RESULT_KEYS):
        return b_alt, True
    if any(k in doc for k in ("burnin_stationarity_max_rel_drift", "burnin_dt_matches_prod_dt")):
        return doc, True
    return None, False


def _audit_single_burnin_block(
    bi: Any,
    lbl: str,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    is_primary: bool = True,
) -> None:
    if not isinstance(bi, dict):
        hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): malformed burnin_equilibrium payload (expected dict, got {type(bi).__name__})")
        return

    ns_just_flag, ns_bad = _parse_strict_bool(bi.get("non_stationary_justified"))
    if ns_bad:
        hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): malformed non_stationary_justified={bi.get('non_stationary_justified')!r}")
        return
    raw_ns = bi.get("non_stationary_justification") if "non_stationary_justification" in bi else bi.get("justification")
    ns_text = raw_ns.strip() if isinstance(raw_ns, str) else ""
    valid_nonstat = bool(ns_just_flag is True and len(ns_text) >= 15 and len(re.findall(r"[A-Za-z]{2,}", ns_text)) >= 3)

    # Strictly validate atol in [0, 1.0] (matching _audit_step_halving so atol=1e9/nan cannot suppress drift)
    if "atol" in bi and bi.get("atol") is not None:
        atol_b = _to_float(bi.get("atol"))
        if atol_b is None or not math.isfinite(atol_b) or atol_b < 0.0 or atol_b > 1.0:
            hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): invalid atol={bi.get('atol')!r} (must be finite in [0.0, 1.0])")
            return
        atol_v = atol_b
    else:
        atol_v = 1e-6

    rep_drift = _to_float(bi.get("burnin_stationarity_max_rel_drift"))
    recomp_drift: float | None = None
    nonfinite_metric = False
    metric_failed_flag = False
    if isinstance(pm := bi.get("per_metric"), dict) and pm:
        for mv in pm.values():
            if not isinstance(mv, dict):
                nonfinite_metric = True
                continue
            if mv.get("finite") is False:
                nonfinite_metric = True
                continue
            if mv.get("passed") is False:
                metric_failed_flag = True
            # Reject any non-finite value on any present numeric field
            for fk in ("min", "max", "start", "end", "rel_drift", "cycle_mean_min", "cycle_mean_max", "cycle_peak_min", "cycle_peak_max"):
                if fk in mv and mv.get(fk) is not None:
                    fv = _to_float(mv.get(fk))
                    if fv is None or not math.isfinite(fv):
                        nonfinite_metric = True
            if nonfinite_metric:
                continue
            lo_v, hi_v = _to_float(mv.get("min")), _to_float(mv.get("max"))
            st_v, en_v = _to_float(mv.get("start")), _to_float(mv.get("end"))
            rd_v = _to_float(mv.get("rel_drift"))
            cm_lo, cm_hi = _to_float(mv.get("cycle_mean_min")), _to_float(mv.get("cycle_mean_max"))
            cp_lo, cp_hi = _to_float(mv.get("cycle_peak_min")), _to_float(mv.get("cycle_peak_max"))
            if mv.get("cycle_averaged") is True and cm_lo is not None and cm_hi is not None:
                cm_sc = max(abs(cm_lo), abs(cm_hi))
                cur = abs(cm_hi - cm_lo) / cm_sc if cm_sc > atol_v else 0.0
                if cp_lo is not None and cp_hi is not None:
                    cp_sc = max(abs(cp_lo), abs(cp_hi))
                    cur = max(cur, abs(cp_hi - cp_lo) / cp_sc if cp_sc > atol_v else 0.0)
                recomp_drift = cur if recomp_drift is None else max(recomp_drift, cur)
            elif lo_v is not None and hi_v is not None:
                sc = max(abs(lo_v), abs(hi_v), abs(st_v) if st_v is not None else 0.0, abs(en_v) if en_v is not None else 0.0)
                cur = abs(hi_v - lo_v) / sc if sc > atol_v else 0.0
                recomp_drift = cur if recomp_drift is None else max(recomp_drift, cur)
            elif st_v is not None and en_v is not None:
                sc = max(abs(st_v), abs(en_v))
                cur = abs(en_v - st_v) / sc if sc > atol_v else 0.0
                recomp_drift = cur if recomp_drift is None else max(recomp_drift, cur)
            elif rd_v is not None:
                recomp_drift = abs(rd_v) if recomp_drift is None else max(recomp_drift, abs(rd_v))

    eff_drift: float | None = None
    if rep_drift is not None and math.isfinite(rep_drift) and rep_drift >= 0.0:
        eff_drift = rep_drift
    if recomp_drift is not None and math.isfinite(recomp_drift):
        eff_drift = recomp_drift if eff_drift is None else max(eff_drift, recomp_drift)

    # Strictly validate dt_prod / dt_burnin when present
    if "dt_prod" in bi and bi.get("dt_prod") is not None:
        dt_p = _to_float(bi.get("dt_prod"))
        if dt_p is None or not math.isfinite(dt_p) or dt_p <= 0.0:
            hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): invalid dt_prod={bi.get('dt_prod')!r}")
            return
    else:
        dt_p = None
    if "dt_burnin" in bi and bi.get("dt_burnin") is not None:
        dt_b = _to_float(bi.get("dt_burnin"))
        if dt_b is None or not math.isfinite(dt_b) or dt_b <= 0.0:
            hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): invalid dt_burnin={bi.get('dt_burnin')!r}")
            return
    else:
        dt_b = None

    dt_match, dt_bad = _parse_strict_bool(bi.get("burnin_dt_matches_prod_dt"))
    if dt_bad:
        hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): malformed burnin_dt_matches_prod_dt={bi.get('burnin_dt_matches_prod_dt')!r}")
        return
    if dt_p is not None and dt_b is not None:
        dt_match = abs(dt_b - dt_p) <= 1e-3 * max(dt_b, dt_p)

    if is_primary:
        if eff_drift is not None:
            metrics["burnin_stationarity_max_rel_drift"] = round(eff_drift, 6)
        if dt_match is not None:
            metrics["burnin_dt_matches_prod_dt"] = dt_match
    elif eff_drift is not None:
        prev_d = _to_float(metrics.get("burnin_stationarity_max_rel_drift"))
        metrics["burnin_stationarity_max_rel_drift"] = round(max(prev_d, eff_drift) if prev_d is not None else eff_drift, 6)

    tol_raw = _to_float(bi.get("max_rel_drift_tol"))
    tol = min(max(tol_raw, 0.0), 0.05) if (tol_raw is not None and math.isfinite(tol_raw) and tol_raw >= 0.0) else 0.05

    passed_flag, p_bad = _parse_strict_bool(bi.get("passed"))
    if nonfinite_metric or (bi.get("burnin_stationarity_max_rel_drift") is not None and (rep_drift is None or not math.isfinite(rep_drift) or rep_drift < 0.0)):
        hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): burn-in stationarity trajectory contains non-finite or invalid drift values")
        return
    if eff_drift is None and not valid_nonstat:
        hard.append(f"BURNIN_NON_EQUILIBRIUM ({lbl}): burnin_equilibrium block contains no finite drift measurement (empty or stub record)")
        return
    if p_bad or ((passed_flag is False or metric_failed_flag) and not valid_nonstat):
        hard.append(
            f"BURNIN_NON_EQUILIBRIUM ({lbl}): burn-in equilibrium check reported passed={bi.get('passed')!r} "
            f"(max_rel_drift={eff_drift if eff_drift is not None else 'unknown'})"
        )
        return
    if eff_drift is not None and eff_drift > tol:
        if not valid_nonstat:
            hard.append(
                f"BURNIN_NON_EQUILIBRIUM ({lbl}): burn-in stationarity max_rel_drift={eff_drift:.4f} (>{tol:.2%}) at production dt "
                "without documented non-stationary historical baseline justification"
            )
            return
        metrics["burnin_non_stationary_justified"] = True
        warn.append(
            f"BURNIN_NON_STATIONARY_EXEMPTED ({lbl}): burn-in drift={eff_drift:.4f} (>{tol:.2%}) exempted via documented "
            f"non_stationary_justification ({ns_text[:100]}); disclose explicitly in report.md"
        )
    if dt_match is False:
        # Require strictly host-recomputed non-negative dt_halving_max_rel_diff <= 2% (never self-reported bi value)
        dt_halv = _to_float(metrics.get("_dt_halving_max_rel_diff_exact"))
        if dt_halv is None:
            dt_halv = _to_float(metrics.get("dt_halving_max_rel_diff"))
        dt_halv_base = _to_float(metrics.get("_dt_halving_dt_base"))
        dt_scale_ok = True
        if dt_halv_base is not None and dt_p is not None and dt_b is not None:
            dt_scale_ok = dt_halv_base <= max(dt_p, dt_b) * 1.05
        if dt_halv is None or not math.isfinite(dt_halv) or dt_halv < 0.0 or dt_halv > 0.02 or not dt_scale_ok:
            hard.append(
                f"BURNIN_NON_EQUILIBRIUM ({lbl}): burn-in timestep differs from production dt (burnin_dt_matches_prod_dt=False) "
                f"without host-verified dt-halving invariance <= 2% at relevant dt (dt_halving_max_rel_diff={dt_halv!r})"
            )
        else:
            warn.append(
                f"burn-in timestep differs from production dt ({lbl}, burnin_dt_matches_prod_dt=False, dt_halving_max_rel_diff={dt_halv:.4f}); "
                "prefer running burn-in at production dt until equilibrium"
            )


def _audit_burnin_equilibrium(
    cal_doc: dict[str, Any],
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    stage: str = "full",
    w_map: dict[str, float] | None = None,
    sealed_preholdout: bool = False,
) -> None:
    """Verify pre-calibration burn-in stationarity at production dt and burn-in/production dt consistency (#531)."""
    top_bi, top_present = _extract_burnin_block(cal_doc)
    found_any = False
    n_hard_before = len(hard)
    if top_present:
        found_any = True
        _audit_single_burnin_block(top_bi, "calibration.json", hard, warn, metrics, is_primary=True)
    for h_lbl, h_sub in _iter_active_hypothesis_blocks(cal_doc, w_map or {}, sealed_preholdout=sealed_preholdout):
        h_bi, h_present = _extract_burnin_block(h_sub)
        if h_present:
            found_any = True
            _audit_single_burnin_block(h_bi, h_lbl, hard, warn, metrics, is_primary=(not top_present))
    if found_any:
        metrics["burnin_ok"] = len(hard) == n_hard_before
    elif _detect_workspace_v45(app_dir):
        metrics["burnin_ok"] = False
        warn.append("calibration.json missing 'burnin_equilibrium' stationarity check; use v3.lib.calib.check_burnin_equilibrium(...)")


def _collect_identifiability_blocks(
    cal_doc: dict[str, Any],
    w_map: dict[str, float] | None = None,
    *,
    sealed_preholdout: bool = False,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Collect active nested identifiability blocks across by_hypothesis, direct ident[H], and hypotheses/models[H]."""
    ident = cal_doc.get("identifiability") if isinstance(cal_doc.get("identifiability"), dict) else {}
    nested: list[tuple[str, dict[str, Any]]] = []
    by_norm: dict[str, int] = {}
    wm = w_map or {}
    w_primary, is_mm_reg = _extract_primary_weight_map(cal_doc)

    def _add_block(lbl: str, blk: dict[str, Any], norm_k: str) -> None:
        if norm_k in by_norm:
            prev_lbl, prev_blk = nested[by_norm[norm_k]]
            prev_has_p = isinstance(prev_blk.get("parameters"), dict) and bool(prev_blk["parameters"])
            cur_has_p = isinstance(blk.get("parameters"), dict) and bool(blk["parameters"])
            if cur_has_p and not prev_has_p:
                # Merge missing parameters/scalars from hypotheses[H].identifiability without letting empty by_hypothesis suppress tension/ordering
                merged = dict(prev_blk)
                for mk, mv in blk.items():
                    if mk not in merged or not merged[mk]:
                        merged[mk] = mv
                nested[by_norm[norm_k]] = (prev_lbl, merged)
            elif cur_has_p and prev_has_p and blk != prev_blk:
                # Keep second genuinely distinct parameterized block so conflicting records are both audited
                nested.append((lbl, blk))
            return
        by_norm[norm_k] = len(nested)
        nested.append((lbl, blk))

    if isinstance(by_h_raw := ident.get("by_hypothesis"), dict):
        sib_by = {str(x).strip().lower() for x in by_h_raw}
        for hk, hv in by_h_raw.items():
            if not isinstance(hv, dict):
                continue
            if sealed_preholdout and _is_holdout_key_name(hk):
                continue
            hkl = str(hk).strip().lower()
            if _is_legit_disqualified(hkl, hv, wm, w_primary=w_primary, multi_model_reg_active=is_mm_reg) or _is_superseded_hist_key(hkl, wm, sibling_keys=sib_by):
                continue
            _add_block(str(hk), hv, hkl)

    sib_top = {str(x).strip().lower() for x in ident}
    for hk, hv in ident.items():
        hkl = str(hk).strip().lower()
        if hkl in _IDENT_META_KEYS or not isinstance(hv, dict):
            continue
        if not any(sk in hv for sk in _IDENT_BLOCK_SIGNAL_KEYS):
            continue
        if sealed_preholdout and _is_holdout_key_name(hk):
            continue
        if _is_legit_disqualified(hkl, hv, wm, w_primary=w_primary, multi_model_reg_active=is_mm_reg) or _is_superseded_hist_key(hkl, wm, sibling_keys=sib_top):
            continue
        _add_block(str(hk), hv, hkl)

    for h_lbl, h_sub in _iter_active_hypothesis_blocks(cal_doc, wm, sealed_preholdout=sealed_preholdout):
        hi = h_sub.get("identifiability") if isinstance(h_sub.get("identifiability"), dict) else None
        if hi is not None:
            h_short = h_lbl.split(".")[-1].strip().lower()
            _add_block(h_lbl, hi, h_short)

    return ident, nested


def _safe_finite_int(val: Any) -> tuple[int | None, bool]:
    """Return `(int_val, is_invalid_nonfinite)` rejecting bools, NaN, Inf, and overflowing floats."""
    if val is None:
        return None, False
    if isinstance(val, bool):
        return None, True
    if isinstance(val, int):
        return (int(val), False) if val >= 0 else (None, True)
    if isinstance(val, float):
        if not math.isfinite(val) or val < 0.0 or not val.is_integer() or val > 1e12:
            return None, True
        return int(val), False
    return None, True


def _safe_finite_float(val: Any) -> tuple[float | None, bool]:
    if val is None:
        return None, False
    if isinstance(val, bool):
        return None, True
    if isinstance(val, (int, float)):
        try:
            fv = float(val)
        except OverflowError:
            return None, True
        if not math.isfinite(fv) or fv < 0.0:
            return None, True
        return fv, False
    return None, True


def _audit_parameter_ordering(
    cal_doc: dict[str, Any],
    app_dir: Path,
    hard: list[str],
    metrics: dict[str, Any],
    *,
    locked_contract_path: str | Path | None = None,
    w_map: dict[str, float] | None = None,
    sealed_preholdout: bool = False,
) -> None:
    """Enforce declarative physical/biological parameter ordering constraints across posterior draws (#532)."""
    viols: list[str] = []

    def _check_ord_block(ord_blk: Any, src_lbl: str) -> None:
        if ord_blk is None:
            return
        if not isinstance(ord_blk, dict):
            viols.append(f"{src_lbl}: malformed parameter_ordering payload")
            return
        p_ok, p_bad = _parse_strict_bool(ord_blk.get("passed"))
        if p_bad or p_ok is False:
            viols.append(f"{src_lbl} reported passed={ord_blk.get('passed')!r}")
        nv = _to_float(ord_blk.get("n_violated"))
        if nv is not None and math.isfinite(nv) and nv > 0.0:
            viols.append(f"{src_lbl} reported n_violated={int(nv)}")
        if isinstance(mp := ord_blk.get("missing_parameters"), list) and mp:
            viols.append(f"{src_lbl} missing parameter(s): {', '.join(str(x) for x in mp[:4])}")
        if isinstance(c_list := ord_blk.get("constraints"), list):
            for it in c_list:
                if not isinstance(it, dict):
                    continue
                vc = _to_float(it.get("violation_count"))
                vf = _to_float(it.get("violation_frac"))
                cp_ok, cp_bad = _parse_strict_bool(it.get("passed"))
                if cp_bad or cp_ok is False or (vc is not None and vc > 0.0) or (vf is not None and vf > 0.0):
                    viols.append(f"{src_lbl}: {it.get('constraint') or 'constraint'} (violations={it.get('violation_count')}, frac={it.get('violation_frac')})")

    _check_ord_block(cal_doc.get("parameter_ordering") if "parameter_ordering" in cal_doc else cal_doc.get("physical_ordering"), "calibration.json parameter_ordering")
    for h_lbl, h_sub in _iter_active_hypothesis_blocks(cal_doc, w_map or {}, sealed_preholdout=sealed_preholdout):
        if "parameter_ordering" in h_sub or "physical_ordering" in h_sub:
            _check_ord_block(h_sub.get("parameter_ordering") if "parameter_ordering" in h_sub else h_sub.get("physical_ordering"), f"{h_lbl} parameter_ordering")

    declared = _extract_declared_ordering_constraints(app_dir, locked_contract_path=locked_contract_path, sealed_preholdout=sealed_preholdout)
    if declared:
        metrics["physical_ordering_constraints_declared"] = len(declared)
        needed = {nm for lhs, _, rhs in declared for nm in (lhs, rhs)}
        checked_triples: set[tuple[str, str, str]] = set()
        # 1. Independently evaluate against frozen posterior draw tables
        for src, cols in _load_draw_columns_from_output(app_dir, needed, file_mode="cal"):
            for lhs, op, rhs in declared:
                if lhs not in cols or rhs not in cols:
                    continue
                xs, ys = cols[lhs], cols[rhs]
                n_cmp = min(len(xs), len(ys))
                if n_cmp == 0:
                    continue
                checked_triples.add((lhs, op, rhs))
                bad_n = 0
                for a, b in zip(xs[:n_cmp], ys[:n_cmp]):
                    if not (math.isfinite(a) and math.isfinite(b)):
                        bad_n += 1
                    elif (op == "<" and not (a < b)) or (op == "<=" and not (a <= b)) or (op == ">" and not (a > b)) or (op == ">=" and not (a >= b)):
                        bad_n += 1
                if bad_n > 0:
                    viols.append(f"{src}: '{lhs} {op} {rhs}' violated in {bad_n}/{n_cmp} draws")
        # 2. Independently evaluate against calibration.json identifiability posterior medians (top-level + Deep Mode + direct ident[H])
        pdict_sources: list[tuple[str, dict[str, Any]]] = []
        ident, nested_id_ord = _collect_identifiability_blocks(cal_doc, w_map or {}, sealed_preholdout=sealed_preholdout)
        if isinstance(ident.get("parameters"), dict) and ident["parameters"] and (not sealed_preholdout or not _is_holdout_key_name(ident.get("hypothesis"))):
            pdict_sources.append(("calibration.json medians", ident["parameters"]))
        for hk, hv in nested_id_ord:
            if isinstance(hv.get("parameters"), dict) and hv["parameters"]:
                pdict_sources.append((f"identifiability.{hk} medians", hv["parameters"]))

        exact_n, norm_n = _build_target_matcher(needed)
        for src_lbl, pdict in pdict_sources:
            resolved_p: dict[str, dict[str, Any]] = {}
            for k, v in pdict.items():
                if isinstance(v, dict) and (hit := _match_target_name(str(k), exact_n, norm_n)) is not None:
                    resolved_p[hit] = v
            for lhs, op, rhs in declared:
                lp, rp = resolved_p.get(lhs), resolved_p.get(rhs)
                if not (isinstance(lp, dict) and isinstance(rp, dict)):
                    continue
                lv = _first_finite_float(lp, ("post_median", "post_mean"))
                rv = _first_finite_float(rp, ("post_median", "post_mean"))
                if lv is None or rv is None:
                    continue
                checked_triples.add((lhs, op, rhs))
                if (op == "<" and not (lv < rv)) or (op == "<=" and not (lv <= rv)) or (op == ">" and not (lv > rv)) or (op == ">=" and not (lv >= rv)):
                    viols.append(f"{src_lbl}: '{lhs} {op} {rhs}' violated ({lv:.6g} vs {rv:.6g})")

        # Prevent vacuous pass when declared constraints could not be verified against any draw file or calibration summary
        unverified = [f"'{lhs} {op} {rhs}'" for (lhs, op, rhs) in declared if (lhs, op, rhs) not in checked_triples]
        if unverified:
            viols.append(f"declared ordering constraint(s) unverified (missing/unreadable parameters in draws and calibration.json): {', '.join(unverified[:4])}")

    dedup = list(dict.fromkeys(viols))
    if dedup:
        metrics["physical_ordering_violations"] = dedup[:10]
        hard.append(f"PHYSICAL_ORDERING_VIOLATION: physical/biological parameter ordering violated: {'; '.join(dedup[:4])}")


def _audit_identifiability_and_saturation(
    cal_doc: dict[str, Any], app_dir: Path, tr_primary: list[dict[str, str]], tr_usable: list[dict[str, str]],
    ro_usable: list[dict[str, str]], tr_wape: float | None, ro_wape: float | None, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, w_map: dict[str, float] | None = None, sealed_preholdout: bool = False,
) -> None:
    ident, nested_idents = _collect_identifiability_blocks(cal_doc, w_map or {}, sealed_preholdout=sealed_preholdout)
    if ident or nested_idents:
        pdict = ident.get("parameters") if isinstance(ident.get("parameters"), dict) else {}
        ident_bad_fields: list[str] = []

        def _extract_ident_scalars(blk: dict[str, Any], blk_lbl: str) -> dict[str, Any]:
            bp = blk.get("parameters") if isinstance(blk.get("parameters"), dict) else {}
            bnf_decl_i, bnf_bad = _safe_finite_int(blk.get("n_free_params"))
            if bnf_bad:
                ident_bad_fields.append(f"{blk_lbl}.n_free_params={blk.get('n_free_params')!r}")
            if bp and bnf_decl_i is not None and bnf_decl_i > 0:
                bnf_host: int | None = max(len(bp), bnf_decl_i)
            else:
                bnf_host = len(bp) if bp else bnf_decl_i
            bno_f, bno_bad = _safe_finite_float(blk.get("n_train_obs"))
            if bno_bad:
                ident_bad_fields.append(f"{blk_lbl}.n_train_obs={blk.get('n_train_obs')!r}")
            bno: int | float | None = int(bno_f) if (bno_f is not None and bno_f.is_integer()) else bno_f
            bopp_decl, bopp_bad = _safe_finite_float(blk.get("obs_per_param"))
            if bopp_bad:
                ident_bad_fields.append(f"{blk_lbl}.obs_per_param={blk.get('obs_per_param')!r}")
            bopp = (
                round(float(bno) / bnf_host, 2)
                if (bno is not None and isinstance(bnf_host, int) and bnf_host > 0)
                else bopp_decl
            )
            bpdl = blk.get("prior_dominated_params") if isinstance(blk.get("prior_dominated_params"), list) else []
            bbh = blk.get("boundary_hits") if isinstance(blk.get("boundary_hits"), list) else []
            bndc, bndc_bad = _safe_finite_int(blk.get("n_data_constrained"))
            if bndc_bad:
                ident_bad_fields.append(f"{blk_lbl}.n_data_constrained={blk.get('n_data_constrained')!r}")
            bnpd, bnpd_bad = _safe_finite_int(blk.get("n_prior_dominated"))
            if bnpd_bad:
                ident_bad_fields.append(f"{blk_lbl}.n_prior_dominated={blk.get('n_prior_dominated')!r}")
            bfpd, bfpd_bad = _safe_finite_float(blk.get("fraction_prior_dominated"))
            if bfpd_bad:
                ident_bad_fields.append(f"{blk_lbl}.fraction_prior_dominated={blk.get('fraction_prior_dominated')!r}")
            if bp and bndc is None:
                bndc = sum(1 for pv in bp.values() if isinstance(pv, dict) and str(pv.get("identifiability") or pv.get("classification") or "").strip().lower() == "data_constrained")
            if bp and bnpd is None:
                bnpd = sum(1 for pv in bp.values() if isinstance(pv, dict) and str(pv.get("identifiability") or pv.get("classification") or "").strip().lower() == "prior_dominated")
            if bfpd is None and bnpd is not None and isinstance(bnf_host, int) and bnf_host > 0:
                bfpd = round(float(bnpd) / bnf_host, 4)
            return {
                "n_free_params": bnf_decl_i if bnf_decl_i is not None else bnf_host,
                "n_free_params_host_counted": bnf_host,
                "n_train_obs": bno,
                "obs_per_param": bopp,
                "n_data_constrained": bndc,
                "n_prior_dominated": bnpd,
                "fraction_prior_dominated": bfpd,
                "prior_dominated_params": bpdl,
                "boundary_hits": bbh,
            }

        top_s = _extract_ident_scalars(ident, "identifiability")
        nf, no, opp = top_s["n_free_params_host_counted"], top_s["n_train_obs"], top_s["obs_per_param"]
        nf_decl = top_s["n_free_params"]
        ndc, npd, fpd = top_s["n_data_constrained"], top_s["n_prior_dominated"], top_s["fraction_prior_dominated"]
        pdl, bh = list(top_s["prior_dominated_params"]), list(top_s["boundary_hits"])
        by_hyp_summary: dict[str, dict[str, Any]] = {}
        if nested_idents:
            sub_rows = [(hk, _extract_ident_scalars(hv, f"identifiability.{hk}")) for hk, hv in nested_idents]
            for hk, sr in sub_rows:
                by_hyp_summary[hk] = {
                    "n_free_params": sr["n_free_params"],
                    "n_train_obs": sr["n_train_obs"],
                    "obs_per_param": sr["obs_per_param"],
                    "n_data_constrained": sr["n_data_constrained"],
                    "n_prior_dominated": sr["n_prior_dominated"],
                    "fraction_prior_dominated": sr["fraction_prior_dominated"],
                }
            vals_nf_d = [sr["n_free_params"] for _, sr in sub_rows if isinstance(sr["n_free_params"], int)]
            if vals_nf_d:
                nf_decl = max(vals_nf_d) if nf_decl is None else max(nf_decl, *vals_nf_d)
            vals_nf = [sr["n_free_params_host_counted"] for _, sr in sub_rows if isinstance(sr["n_free_params_host_counted"], int)]
            if vals_nf:
                nf = max(vals_nf) if nf is None else max(nf, *vals_nf)
            vals_no = [sr["n_train_obs"] for _, sr in sub_rows if sr["n_train_obs"] is not None]
            if vals_no:
                no = min(vals_no) if no is None else min(no, *vals_no)
            vals_opp = [float(sr["obs_per_param"]) for _, sr in sub_rows if sr["obs_per_param"] is not None]
            if vals_opp:
                opp = round(min(vals_opp) if opp is None else min(float(opp), *vals_opp), 2)
            elif opp is None and no is not None and isinstance(nf, int) and nf > 0:
                opp = round(float(no) / nf, 2)
            vals_ndc = [sr["n_data_constrained"] for _, sr in sub_rows if isinstance(sr["n_data_constrained"], int)]
            if vals_ndc:
                ndc = min(vals_ndc) if ndc is None else min(ndc, *vals_ndc)
            vals_npd = [sr["n_prior_dominated"] for _, sr in sub_rows if isinstance(sr["n_prior_dominated"], int)]
            if vals_npd:
                npd = max(vals_npd) if npd is None else max(npd, *vals_npd)
            vals_fpd = [float(sr["fraction_prior_dominated"]) for _, sr in sub_rows if sr["fraction_prior_dominated"] is not None]
            if vals_fpd:
                fpd = round(max(vals_fpd) if fpd is None else max(float(fpd), *vals_fpd), 4)
            pdl = list(dict.fromkeys([*(str(x) for x in pdl), *(str(x) for _, sr in sub_rows for x in sr["prior_dominated_params"])]))
            bh = list(dict.fromkeys([*(str(x) for x in bh), *(str(x) for _, sr in sub_rows for x in sr["boundary_hits"])]))
        if ident_bad_fields:
            hard.append(f"calibration.json identifiability reports invalid/non-finite numeric count(s): {', '.join(ident_bad_fields[:4])}")
        metrics["identifiability"] = {
            "n_free_params": nf_decl, "n_free_params_host_counted": nf, "n_train_obs": no, "obs_per_param": opp,
            "n_data_constrained": ndc, "n_prior_dominated": npd, "fraction_prior_dominated": fpd,
            "prior_dominated_params": pdl[:10], "boundary_hits": bh[:6],
            **({"by_hypothesis": by_hyp_summary} if by_hyp_summary else {}),
        }
        if isinstance(opp, (int, float)) and opp < 1.5:
            warn.append(f"under-determined calibration: {no} obs for {nf} params (obs_per_param={opp:.2f} < 1.5)")
        if isinstance(fpd, (int, float)) and fpd > 0.40 and pdl:
            warn.append(f"{100.0 * fpd:.0f}% of calibrated parameters are prior-dominated: {', '.join(str(x) for x in pdl[:6])}")
        if bh:
            warn.append(f"posterior boundary crowding on parameter(s): {', '.join(str(x) for x in bh[:5])}")
        # Issue #532: Host recomputation of prior-vs-posterior tension & mislabeled prior-dominated check
        # Walk top-level identifiability + Deep Mode by_hypothesis / hypotheses blocks.
        tension_by_name: dict[str, dict[str, Any]] = {}
        mislabeled_pd: list[str] = []

        def _scan_ident_params(pmap: Any, pd_names: set[str], hyp_tag: str = "") -> None:
            if not isinstance(pmap, dict):
                return
            for pname, prec in pmap.items():
                if not isinstance(prec, dict):
                    continue
                pr_m = _to_float(prec.get("prior_mean"))
                pr_sd = _to_float(prec.get("prior_sd"))
                po_m = _first_finite_float(prec, ("post_mean", "post_median"))
                z_rep_raw = _to_float(prec.get("z_shift"))
                z_rep = abs(z_rep_raw) if (z_rep_raw is not None and math.isfinite(z_rep_raw)) else None
                z_calc: float | None = None
                if pr_m is not None and po_m is not None and math.isfinite(pr_m) and math.isfinite(po_m) and pr_sd is not None and math.isfinite(pr_sd):
                    if pr_sd > 1e-12:
                        z_calc = abs(po_m - pr_m) / pr_sd
                    elif abs(po_m - pr_m) > 1e-12:
                        z_calc = 999.0
                z_eff = max(x for x in (z_rep, z_calc) if x is not None and math.isfinite(x)) if any(x is not None and math.isfinite(x) for x in (z_rep, z_calc)) else None
                out95 = _to_float(prec.get("outside_prior_95_frac"))
                out95_fin = out95 if (out95 is not None and math.isfinite(out95)) else None
                is_tens = bool(
                    prec.get("prior_posterior_tension") is True
                    or (z_eff is not None and z_eff > 2.5)
                    or (out95_fin is not None and out95_fin > 0.50)
                )
                if is_tens:
                    p_key = str(pname)
                    rec = {
                        "name": p_key,
                        "z_shift": round(z_eff, 3) if z_eff is not None else None,
                        "outside_prior_95_frac": round(out95_fin, 3) if out95_fin is not None else None,
                    }
                    if hyp_tag:
                        rec["hypothesis"] = hyp_tag
                    prev = tension_by_name.get(p_key)
                    if prev is None or ((rec["z_shift"] or 0.0) > (prev.get("z_shift") or 0.0)):
                        tension_by_name[p_key] = rec
                lbl_id = str(prec.get("identifiability") or prec.get("classification") or "").strip().lower()
                is_pd_lbl = (lbl_id == "prior_dominated") or (str(pname) in pd_names)
                if is_pd_lbl and ((z_eff is not None and z_eff > 1.5) or (out95_fin is not None and out95_fin > 0.25)):
                    if z_eff is not None and z_eff > 1.5:
                        mislabeled_pd.append(f"{pname} (z_shift={z_eff:.2f})")
                    else:
                        mislabeled_pd.append(f"{pname} (outside_prior_95={out95_fin:.0%})")

        if not sealed_preholdout or not _is_holdout_key_name(ident.get("hypothesis")):
            _scan_ident_params(pdict, {str(x) for x in pdl})
        for hk, hv in nested_idents:
            if isinstance(hv.get("parameters"), dict):
                hpdl = {str(x) for x in (hv.get("prior_dominated_params") if isinstance(hv.get("prior_dominated_params"), list) else [])}
                _scan_ident_params(hv.get("parameters"), hpdl, hyp_tag=str(hk))

        tension_list = list(tension_by_name.values())
        if tension_list:
            metrics["prior_posterior_tension_params"] = tension_list
            t_desc = ", ".join(
                f"{t['name']} (z={t['z_shift']}, out95={t['outside_prior_95_frac']})"
                for t in tension_list[:6]
            )
            warn.append(
                f"PRIOR_POSTERIOR_TENSION: posterior shifted substantially outside prior support on {len(tension_list)} parameter(s): "
                f"{t_desc}; document an explicit mechanistic explanation in report.md and Stage 5 brief"
            )
        dedup_pd = list(dict.fromkeys(mislabeled_pd))
        if dedup_pd:
            warn.append(
                f"identifiability mislabeled location-shifted parameter(s) as 'prior_dominated': {', '.join(dedup_pd[:5])} "
                "(use v3.lib.calib.identifiability_report accounting for z_shift and outside_prior_95_frac)"
            )
    else:
        hard.append("calibration.json missing 'identifiability' block; use v3.lib.calib.identifiability_report(...)")

    if isinstance(ca := cal_doc.get("coupling_audit"), dict):
        if ca.get("same_engine_verified") is False:
            hard.append("calibration.json coupling_audit reports same_engine_verified=False")
        if ca.get("historical_intervention_present") is True and ca.get("expected_effect_within_window", True) is not False and ca.get("counterfactual_direction_ok") is False:
            hard.append("calibration.json coupling_audit reports counterfactual_direction_ok=False")
    elif _detect_workspace_v352(app_dir) and "host_coupling_probe" not in metrics:
        warn.append("no host-callable v3_coupling_probe() or coupling_audit block found")


def _audit_ensemble_stacking(cal_doc: dict[str, Any], hard: list[str], warn: list[str], metrics: dict[str, Any], *, stage: str = "full", w_map: dict[str, float] | None = None) -> None:
    ro = cal_doc.get("rolling_origin") if isinstance(cal_doc.get("rolling_origin"), dict) else {}
    ex_raw = ro.get("excluded_folds") if isinstance(ro.get("excluded_folds"), list) else []
    ex_i, ex_n = {e for e in ex_raw if isinstance(e, int) and not isinstance(e, bool)}, {str(e).strip().lower() for e in ex_raw if e is not None and not isinstance(e, int)}
    max_rh: float | None = _to_float(metrics.get("max_rolling_fold_rhat"))
    max_hyp: str | None = "posterior_diagnostics.json" if max_rh is not None else None
    nf_rh: list[str] = []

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

    def _scan_ro_block(ro_blk: dict[str, Any], pfx: str, fold_ess_out: list[tuple[str, float | None]]) -> None:
        for fk, fvals in (ro_blk.get("fold_rhat_max") if isinstance(ro_blk.get("fold_rhat_max"), dict) else {}).items():
            if str(fk).strip().lower() in ex_n:
                continue
            pairs = ([(f"{pfx}{fk}[{i}]", v) for i, v in enumerate(fvals) if i not in ex_i and str(i) not in ex_n] if isinstance(fvals, list)
                     else [(f"{pfx}{fk}.{sk}", v) for sk, v in fvals.items() if str(sk).strip().lower() not in ex_n] if isinstance(fvals, dict) else [(f"{pfx}{fk}", fvals)])
            for lbl, fv in pairs:
                _rec_rh(lbl, fv)
        for rk in ("max_fold_rhat", "max_rolling_fold_rhat", "rhat_max"):
            if ro_blk.get(rk) is not None and not isinstance(ro_blk.get(rk), dict):
                _rec_rh(f"{pfx}{rk}", ro_blk[rk])
        folds_raw = ro_blk.get("folds")
        if isinstance(folds_raw, list):
            for idx, fi in enumerate(folds_raw):
                if not isinstance(fi, dict) or idx in ex_i or fi.get("excluded") is True or fi.get("degenerate") is True or str(fi.get("status") or "").strip().lower() in ("excluded", "degenerate"):
                    continue
                fn = f"{pfx}{fi.get('fold') or fi.get('origin') or f'fold_{idx}'}"
                if str(fi.get("fold") or fi.get("origin") or f"fold_{idx}").strip().lower() in ex_n:
                    continue
                if fi.get("crashed") is True or str(fi.get("status") or "").strip().lower() in ("crashed", "error", "failed"):
                    hard.append(f"rolling-origin fold ESS crashed on '{fn}'")
                for rk in ("rhat_max", "max_rhat", "rhat", "psrf_max"):
                    if fi.get(rk) is not None:
                        _rec_rh(fn, fi[rk])
                for ek in ("ess", "min_ess", "fold_ess", "posterior_ess"):
                    if fi.get(ek) is not None:
                        fold_ess_out.append((fn, _to_float(fi[ek])))
        elif isinstance(folds_raw, dict):
            for fk, fi in folds_raw.items():
                if str(fk).strip().lower() in ex_n or not isinstance(fi, dict):
                    continue
                if fi.get("excluded") is True or fi.get("degenerate") is True or str(fi.get("status") or "").strip().lower() in ("excluded", "degenerate"):
                    continue
                fn = f"{pfx}{fk}"
                if fi.get("crashed") is True or str(fi.get("status") or "").strip().lower() in ("crashed", "error", "failed"):
                    hard.append(f"rolling-origin fold ESS crashed on '{fn}'")
                for rk in ("rhat_max", "max_rhat", "rhat", "psrf_max"):
                    if fi.get(rk) is not None:
                        _rec_rh(fn, fi[rk])
                for ek in ("ess", "min_ess", "fold_ess", "posterior_ess"):
                    if fi.get(ek) is not None:
                        fold_ess_out.append((fn, _to_float(fi[ek])))

    fold_ess_direct: list[tuple[str, float | None]] = []
    _scan_ro_block(ro, "", fold_ess_direct)
    # Also inspect active hypotheses' rolling_origin, folds, and nested fit_diagnostics.fold* blocks (#557 #3 / #570)
    for h_lbl, h_sub in _iter_active_hypothesis_blocks(cal_doc, w_map or {}):
        if isinstance(h_ro := h_sub.get("rolling_origin"), dict):
            _scan_ro_block(h_ro, f"{h_lbl}.rolling_origin.", fold_ess_direct)
        if isinstance(h_sub.get("folds"), (list, dict)):
            _scan_ro_block({"folds": h_sub.get("folds")}, f"{h_lbl}.", fold_ess_direct)
        for fd_k in ("fit_diagnostics", "fold_diagnostics", "per_fold"):
            if isinstance(fd_blk := h_sub.get(fd_k), dict):
                nested_folds = {
                    fk: fv
                    for fk, fv in fd_blk.items()
                    if isinstance(fv, dict) and ("fold" in str(fk).lower() or "rolling" in str(fk).lower())
                }
                if nested_folds:
                    _scan_ro_block({"folds": nested_folds}, f"{h_lbl}.{fd_k}.", fold_ess_direct)
            elif fd_k != "fit_diagnostics" and isinstance(h_sub.get(fd_k), list):
                _scan_ro_block({"folds": h_sub[fd_k]}, f"{h_lbl}.{fd_k}.", fold_ess_direct)
        direct_folds = {
            fk: fv
            for fk, fv in h_sub.items()
            if isinstance(fv, dict)
            and str(fk).lower() not in ("rolling_origin", "folds", "fit_diagnostics", "fold_diagnostics", "per_fold")
            and ("fold" in str(fk).lower() or "rolling" in str(fk).lower())
        }
        if direct_folds:
            _scan_ro_block({"folds": direct_folds}, f"{h_lbl}.", fold_ess_direct)

    # v4.7.0: Also ingest canonical `convergence.folds` mapping from typed `write_calibration_bundle(...)`
    conv_blk = cal_doc.get("convergence") if isinstance(cal_doc.get("convergence"), dict) else {}
    if isinstance(cfolds := conv_blk.get("folds"), dict):
        for fk, fv in cfolds.items():
            fkl = str(fk).strip().lower()
            if fkl in ex_n or not isinstance(fv, dict):
                continue
            if fv.get("excluded") is True or fv.get("degenerate") is True or str(fv.get("status") or "").strip().lower() in ("excluded", "degenerate"):
                continue
            if fv.get("crashed") is True or str(fv.get("status") or "").strip().lower() in ("crashed", "error", "failed"):
                hard.append(f"rolling-origin fold ESS crashed on 'convergence.folds.{fk}'")
            for rk in ("rhat_max", "max_rhat", "rhat", "psrf_max"):
                if fv.get(rk) is not None:
                    _rec_rh(f"convergence.folds.{fk}", fv[rk])
            for ek in ("ess", "min_ess", "fold_ess", "posterior_ess"):
                if fv.get(ek) is not None:
                    fold_ess_direct.append((f"convergence.folds.{fk}", _to_float(fv[ek])))

    # Unwrap nested ensemble_stacking sub-block (e.g. `ensemble_stacking.all_arms`) when top-level weights are absent (#557 #4)
    est_raw = cal_doc.get("ensemble_stacking") if isinstance(cal_doc.get("ensemble_stacking"), dict) else None
    est: dict[str, Any] | None = est_raw
    est_sub_label = ""
    if isinstance(est_raw, dict):
        has_top_w = isinstance(est_raw.get("weights"), dict) and bool(est_raw.get("weights"))
        if not has_top_w:
            for subk in _STACKING_SUBBLOCK_KEYS:
                subv = est_raw.get(subk)
                if isinstance(subv, dict) and (
                    (isinstance(subv.get("weights"), dict) and subv["weights"])
                    or subv.get("n_rows_total") is not None
                    or subv.get("min_fold_ess_observed") is not None
                ):
                    est = subv
                    est_sub_label = f".{subk}"
                    break
        # Also collect any fold R-hats declared directly inside ensemble_stacking (top or unwrapped sub-block)
        for e_cand, epfx in ((est_raw, "ensemble_stacking."), *(([(est, f"ensemble_stacking{est_sub_label}.")] if est is not est_raw and isinstance(est, dict) else []))):
            _scan_ro_block(e_cand, epfx, fold_ess_direct)
            for fd_k in ("fold_diagnostics", "per_fold"):
                if isinstance(e_cand.get(fd_k), (list, dict)):
                    _scan_ro_block({"folds": e_cand[fd_k]}, f"{epfx}{fd_k}.", fold_ess_direct)

    rhat_fold_cap = _to_float(metrics.get("contract_rhat_max")) or 1.20
    if nf_rh and stage == "cal":
        hard.append(f"non-converged rolling-origin fold posterior: non-finite fold R-hat at {', '.join(nf_rh[:3])}")
    if max_rh is not None:
        metrics["max_rolling_fold_rhat"] = round(max_rh, 4)
        if max_rh > rhat_fold_cap:
            (hard if stage == "cal" else warn).append(f"unconverged rolling-origin fold posterior: max fold R-hat={max_rh:.3f} (>{rhat_fold_cap:.2f}) on '{max_hyp}'")
        elif max_rh > 1.05:
            warn.append(f"borderline rolling-origin fold R-hat={max_rh:.3f} (>1.05, <={rhat_fold_cap:.2f}) on '{max_hyp}'")
    if (bad_fe := [nm for nm, v in fold_ess_direct if v is None or not math.isfinite(v)]):
        hard.append(f"rolling-origin fold ESS non-finite at {', '.join(bad_fe[:3])}")
    fin_fe = [(nm, float(v)) for nm, v in fold_ess_direct if v is not None and math.isfinite(v)]

    if not isinstance(est, dict):
        if fin_fe:
            fnm, fmin = min(fin_fe, key=lambda x: x[1])
            metrics["min_rolling_fold_ess"] = round(fmin, 2)
            if fmin < 20.0:
                hard.append(f"critically low rolling-origin fold ESS={fmin:.1f} (<20) on '{fnm}'")
            elif fmin < 200.0:
                warn.append(f"low rolling-origin fold ESS={fmin:.1f} (>=20, <200) on '{fnm}'; disclose rolling-fold Monte Carlo caveat")
        return

    w_map_est = est.get("weights") if isinstance(est.get("weights"), dict) else {}
    w_vals = [float(v) for v in w_map_est.values() if _to_float(v) is not None and float(v) > 0.0]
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
    metrics["ensemble_stacking_audit"] = {
        "n_models": len(w_map_est), "n_nonzero_weights": sum(1 for v in w_vals if v > 1e-6),
        "effective_n_models": eff_n, "min_fold_ess": round(min_fe, 2) if min_fe is not None else None,
        "max_fold_rhat": round(max_rh, 4) if max_rh is not None else None,
        "n_rows_total": n_tot, "n_rows_used": n_use_eff, "n_degenerate_rows_excluded": n_ex_i,
        "stacking_reliability": est.get("stacking_reliability"),
        **({"source_path": f"ensemble_stacking{est_sub_label}"} if est_sub_label else {}),
    }
    if len(w_map_est) >= 2 and n_tot is not None and n_tot > 0:
        if n_use_eff == 0:
            hard.append(f"no usable rolling-origin folds for ensemble_stacking: 0/{n_tot} rows survived (excluded={n_ex_i}/{n_tot})")
        elif stage == "cal" and n_tot >= 2 and n_use_eff is not None and (n_use_eff / n_tot) < 0.50:
            hard.append(f"degenerate rolling-origin stacking: only {n_use_eff}/{n_tot} usable rows (<50%; excluded={n_ex_i}/{n_tot})")
    if len(w_map_est) >= 2:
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
            warn.append(f"ensemble_stacking collapsed to single model (effective_n_models={eff_n:.2f}, weights={w_map_est})")
    elif fin_fe:
        fnm, fmin = min(fin_fe, key=lambda x: x[1])
        metrics["min_rolling_fold_ess"] = round(fmin, 2)
        if fmin < 20.0:
            hard.append(f"critically low rolling-origin fold ESS={fmin:.1f} (<20) on '{fnm}'")
        elif fmin < 200.0:
            warn.append(f"low rolling-origin fold ESS={fmin:.1f} (>=20, <200) on '{fnm}'; disclose rolling-fold Monte Carlo caveat")


def check_calibration_and_holdout(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, sealed_preholdout: bool = False, stage: str = "full", is_deep: bool = False,
    locked_contract_path: str | Path | None = None,
) -> None:
    fit_p, cal_p = app_dir / "output" / "calibration_fit.csv", app_dir / "output" / "calibration.json"
    ho_fit_p = app_dir / "output" / "holdout_fit.csv"
    if not fit_p.is_file():
        return
    rows = [_normalize_csv_row(raw_r) for raw_r in _load_csv_rows(fit_p)]
    if stage != "cal" and not sealed_preholdout and ho_fit_p.is_file() and not ho_fit_p.is_symlink():
        ho_file_rows = []
        bad_ho_splits: list[str] = []
        for raw_r in _load_csv_rows(ho_fit_p):
            nr = _normalize_csv_row(raw_r)
            raw_sp = str(nr.get("split") or "").strip().lower()
            if not raw_sp:
                nr["split"] = "holdout"
                ho_file_rows.append(nr)
            elif raw_sp in HOLDOUT_SPLIT_ALIASES:
                ho_file_rows.append(nr)
            else:
                bad_ho_splits.append(raw_sp)
        if bad_ho_splits:
            hard.append(
                f"holdout_fit.csv contains {len(bad_ho_splits)} non-holdout split row(s) "
                f"({sorted(set(bad_ho_splits))[:4]}); holdout_fit.csv may only contain holdout-split rows"
            )
        if ho_file_rows:
            rows.extend(ho_file_rows)
            metrics["n_holdout_fit_csv_rows"] = len(ho_file_rows)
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
            hard.append("no usable numeric out-of-sample holdout rows found in output/holdout_fit.csv, output/holdout_eval.json, calibration_fit.csv (split='holdout'), or calibration.json['holdout']")
    if not tr_usable:
        hard.append("calibration_fit.csv has 0 usable numeric training rows (split='train')")

    tr_primary, n_tr_c = _primary_rows(tr_rows)
    ho_primary, n_ho_c = _primary_rows(ho_rows)
    ro_primary, _ = _primary_rows(ro_rows)
    if n_tr_c or n_ho_c:
        metrics["n_companion_hypothesis_streams_deduped"] = max(n_tr_c, n_ho_c)

    # Issue #546: Unit-safe, overlap-free WAPE scoring (shared with dashboard)
    meta_errors: list[str] = []
    stream_meta = load_stream_metadata(app_dir, cal_doc, errors=meta_errors)
    for me in meta_errors:
        hard.append(f"stream metadata error: {me}")
    scoring_contract = cal_doc.get("scoring_contract") if isinstance(cal_doc.get("scoring_contract"), dict) else None
    tr_wape_info = compute_group_aware_wape(tr_primary, stream_meta=stream_meta, scoring_contract=scoring_contract)
    ho_wape_info = compute_group_aware_wape(ho_primary, stream_meta=stream_meta, scoring_contract=scoring_contract)
    ro_wape_info = compute_group_aware_wape(ro_primary, stream_meta=stream_meta, scoring_contract=scoring_contract)
    tr_wape = tr_wape_info["overall_wape_exact"]
    tr_gate_wape = tr_wape_info["gate_wape_exact"]
    ho_wape = ho_wape_info["overall_wape_exact"]
    ro_wape = ro_wape_info["overall_wape_exact"]
    ro_gate_wape = ro_wape_info["gate_wape_exact"]

    if tr_wape_info["all_rows_excluded"]:
        hard.append("all usable training rows were excluded from WAPE scoring (0 scored training rows remain)")
    if ro_wape_info["all_rows_excluded"]:
        hard.append("all usable rolling-origin rows were excluded from WAPE scoring (0 scored rolling rows remain)")
    if ho_wape_info["all_rows_excluded"]:
        hard.append("all usable holdout rows were excluded from WAPE scoring (0 scored holdout rows remain)")

    # Gate zero-denominator groups that exhibit severe nonzero prediction error (prevents all-zero observed
    # streams with huge predicted counts/proportions from vanishing from the calibration gate, #546).
    for split_lbl, winfo in (("training", tr_wape_info), ("rolling-origin", ro_wape_info)):
        for zg in winfo.get("zero_denom_nonzero_error_groups") or ():
            g_nm = str(zg.get("group") or "group")
            mae = float(zg.get("mean_abs_err") or 0.0)
            thresh = 0.15 if g_nm == "proportion" else 1.0
            if mae > thresh:
                hard.append(
                    f"zero-denominator WAPE group '{g_nm}' has severe prediction error on all-zero observed {split_lbl} "
                    f"stream(s): mean_abs_err={mae:.4g} (>{thresh:g}, abs_err_sum={zg.get('abs_err_sum')}, n_rows={zg.get('n_rows')})"
                )

    if tr_wape is not None:
        metrics["train_wape"] = round(tr_wape, 4)
    metrics["train_wape_by_group"] = tr_wape_info["groups"]
    metrics["train_wape_aggregation_rule"] = tr_wape_info["aggregation_rule"]
    metrics["train_scoring_population"] = tr_wape_info["scoring_population"]
    if tr_wape_info["excluded_streams"]:
        metrics["train_excluded_streams"] = tr_wape_info["excluded_streams"]
    if tr_wape_info["comparability_warnings"]:
        metrics["train_wape_comparability_warnings"] = tr_wape_info["comparability_warnings"]
        for cw in tr_wape_info["comparability_warnings"]:
            if "unknown unit comparability" in cw or "zero observed denominator" in cw or "incomplete group_weights" in cw:
                warn.append(f"train WAPE comparability: {cw}")
    if ho_wape is not None:
        metrics["holdout_wape"] = round(ho_wape, 4)
        if ho_wape > 0.50:
            warn.append(f"high holdout WAPE={ho_wape:.3f} (>0.50)")
    if ho_wape_info["n_groups"] > 1 or ho_wape_info["excluded_streams"] or ho_wape_info["zero_denominator_groups"]:
        metrics["holdout_wape_by_group"] = ho_wape_info["groups"]
        metrics["holdout_scoring_population"] = ho_wape_info["scoring_population"]
    if ho_wape_info["comparability_warnings"]:
        metrics["holdout_wape_comparability_warnings"] = ho_wape_info["comparability_warnings"]
        for cw in ho_wape_info["comparability_warnings"]:
            if "unknown unit comparability" in cw or "zero observed denominator" in cw or "incomplete group_weights" in cw:
                warn.append(f"holdout WAPE comparability: {cw}")
    if ro_wape_info["n_groups"] > 1 or ro_wape_info["excluded_streams"] or ro_wape_info["zero_denominator_groups"]:
        metrics["rolling_origin_wape_by_group"] = ro_wape_info["groups"]
        metrics["rolling_origin_scoring_population"] = ro_wape_info["scoring_population"]
    if ro_wape_info["comparability_warnings"]:
        metrics["rolling_origin_wape_comparability_warnings"] = ro_wape_info["comparability_warnings"]
        for cw in ro_wape_info["comparability_warnings"]:
            if "unknown unit comparability" in cw or "zero observed denominator" in cw or "incomplete group_weights" in cw:
                warn.append(f"rolling_origin WAPE comparability: {cw}")

    # Pass the exact retained scoring population to downstream WAPE audits so excluded derived summaries
    # never trigger hard per-stream calibration failures (#546).
    tr_scored = tr_wape_info["scored_rows"]
    ro_scored = ro_wape_info["scored_rows"]
    ho_scored = ho_wape_info["scored_rows"]
    tr_scored_usable = [r for r in tr_scored if _usable_row(r)]
    ro_usable = _audit_rolling_origin(
        ro_scored, ro_gate_wape, hard, warn, metrics,
        tr_primary=tr_scored, stream_meta=stream_meta, scoring_contract=scoring_contract,
    )
    _audit_training_streams_and_panels(tr_scored, tr_gate_wape, hard, warn, metrics, stream_meta=stream_meta)
    _audit_holdout_streams(
        ho_scored, warn, metrics, tr_primary=tr_scored, cal_doc=cal_doc, app_dir=app_dir,
        hard=hard, stage=stage, sealed_preholdout=sealed_preholdout, locked_contract_path=locked_contract_path,
        equal_group_wape=ho_wape, stream_meta=stream_meta, scoring_contract=scoring_contract,
    )
    # Issue #561 #4: Audit prediction intervals on non-negative count/proportion fit rows (unclipped Gaussian CI < 0 or > 1)
    neg_ci_hits: list[str] = []
    oob_prop_hits: list[str] = []
    for r, gk, _sc in normalize_rows_for_unit_scale([*tr_scored, *ro_scored, *ho_scored], stream_meta=stream_meta):
        met = str(_row_ci_get(r, ("metric",)) or "").strip()
        if not met or _is_signed_metric(met):
            continue
        obs, mod = _obs_mod(r)
        lo_v = _to_float(_row_ci_get(r, ("ci_low", "modeled_low", "lower")))
        hi_v = _to_float(_row_ci_get(r, ("ci_high", "modeled_high", "upper")))
        sp = str(_row_ci_get(r, ("split",)) or "").strip()
        per = str(_row_ci_get(r, ("period", "year")) or "").strip()
        if lo_v is not None and math.isfinite(lo_v) and lo_v < -1e-9 and (obs is None or obs >= 0.0) and (mod is None or mod >= 0.0):
            neg_ci_hits.append(f"{sp}:{met}@{per}(ci_low={lo_v:.4g})")
        if (
            gk == "proportion"
            and hi_v is not None and math.isfinite(hi_v)
            and (obs is None or 0.0 <= obs <= 1.0 + 1e-6)
            and (mod is None or 0.0 <= mod <= 1.0 + 1e-6)
            and hi_v > 1.0 + 1e-6
        ):
            oob_prop_hits.append(f"{sp}:{met}@{per}(ci_high={hi_v:.4g})")
    if neg_ci_hits:
        metrics["negative_nonneg_ci_rows"] = len(neg_ci_hits)
        warn.append(
            f"UNCLIPPED_NEGATIVE_CI: {len(neg_ci_hits)} non-negative fit row(s) have ci_low < 0 "
            f"(e.g. {', '.join(neg_ci_hits[:4])}); use proper bounded/non-negative predictive intervals"
        )
    if oob_prop_hits:
        metrics["oob_proportion_ci_rows"] = len(oob_prop_hits)
        warn.append(
            f"OOB_PROPORTION_CI: {len(oob_prop_hits)} unit-interval proportion fit row(s) have ci_high > 1.0 "
            f"(e.g. {', '.join(oob_prop_hits[:4])}); bound proportion predictive intervals to [0, 1]"
        )
    w_map = _audit_convergence_and_prelock(
        cal_doc, hard, warn, metrics, stage=stage, is_deep=is_deep, app_dir=app_dir,
        locked_contract_path=locked_contract_path,
    )
    _audit_step_halving(
        cal_doc, app_dir, w_map, hard, warn, metrics,
        sealed_preholdout=sealed_preholdout, stage=stage, locked_contract_path=locked_contract_path,
    )
    _audit_burnin_equilibrium(cal_doc, app_dir, hard, warn, metrics, stage=stage, w_map=w_map, sealed_preholdout=sealed_preholdout)
    _audit_identifiability_and_saturation(cal_doc, app_dir, tr_scored, tr_scored_usable, ro_usable, tr_wape, ro_wape, hard, warn, metrics, w_map=w_map, sealed_preholdout=sealed_preholdout)
    _audit_parameter_ordering(cal_doc, app_dir, hard, metrics, locked_contract_path=locked_contract_path, w_map=w_map, sealed_preholdout=sealed_preholdout)
    _audit_contracted_sweep_variance(
        app_dir, hard, metrics, warn=warn, cal_doc=cal_doc, file_mode="cal", locked_contract_path=locked_contract_path, sealed_preholdout=sealed_preholdout,
    )
    if isinstance(seal_aud := _safe_read_json(app_dir / "output" / "holdout_seal_audit.json"), dict):
        if seal_aud.get("predictions_unchanged") is False:
            hard.append("pre-unlock holdout prediction file was modified or deleted after holdout unlock (predictions_unchanged=False)")
    _audit_ensemble_stacking(cal_doc, hard, warn, metrics, stage=stage, w_map=w_map)


def check_calibration_stage_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    for fp in (app_dir / "output" / "calibration.json", app_dir / "output" / "calibration_fit.csv"):
        if not fp.is_file() or fp.stat().st_size == 0:
            hard.append(f"missing or empty Stage-2a calibration deliverable: {fp.relative_to(app_dir)}")
    pngs = sorted((app_dir / "output").glob("*.png")) if (app_dir / "output").is_dir() else []
    cal_pngs = [p for p in pngs if re.search(r"cal|fit|holdout|fig1", p.name, re.I)]
    metrics["cal_pngs"] = [p.name for p in (cal_pngs or pngs)[:4]]
    if not pngs:
        hard.append("missing Stage-2a calibration/holdout diagnostic figure (output/fig1_calibration_holdout.png)")
