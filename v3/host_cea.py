"""Layer-1 domain-free scenario horizon collapse, elapsed-year discounting, DALY parity, and CEA summary.

Imports only Layer-0/1 modules (v3.error_codes, v3.schema, v3.host_data, v3.lib.cea)
plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import FailureCode, Violation, fail_v
from v3.host_data import (
    _ISO_STEP_DIV,
    _NS_PER_YEAR,
    _est_pkey,
    check_finite_numeric_cols,
    parse_period_key,
    period_cmp_key,
    period_step_delta,
    step_period,
)
from v3.lib.cea import efficiency_frontier
from v3.lib.v5_audit_helpers import filter_scenarios_after_origin, resolve_health_direction, select_cea_cost_cols
from v3.schema import ManifestV2, SchemaError, TargetSpec

__all__ = [
    "estimand_horizon",
    "period_step_delta",
    "stratum_agg",
    "summarize_scenarios",
    "target_reducer",
    "validate_estimand_windows",
]

_MORT_TOK = ("death", "mortal")
_DALY_TOK = ("daly",)
_DENOM_TOL = 1e-12


def _sf(subj, msg):
    return fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, subj, str(msg))


def _period_offset_years(kind0, k0, p0, k, p, ppy):
    if kind0 in ("int", "float"):
        return (float(k) - float(k0)) / ppy
    if kind0 in _ISO_STEP_DIV:
        return float(period_step_delta(p0, p)) / _ISO_STEP_DIV[kind0]
    if kind0 in ("ts:naive", "ts:tz"):
        return float(k - k0) / _NS_PER_YEAR
    return (p.start_time - p0.start_time).total_seconds() / (365.25 * 86400.0)


_SUPPORTED_PERIOD_KINDS = frozenset({"int", "float", "iso:Y", "iso:M", "iso:D", "iso:W", "ts:naive", "ts:tz"})


def _elapsed_years(periods, periods_per_year=1.0):
    if not periods:
        return np.array([], dtype=float), None
    if not (math.isfinite(ppy := float(periods_per_year)) and ppy > 0.0):
        return None, "periods_per_year must be finite positive"
    parsed = [parse_period_key(p) for p in periods]
    kind0, k0 = parsed[0]
    if any(k != kind0 for k, _ in parsed):
        return None, f"mixed period granularities in scenario trajectory ({sorted({k for k, _ in parsed})})"
    if kind0 not in _SUPPORTED_PERIOD_KINDS and not kind0.startswith("period:"):
        return None, f"unsupported period kind for discounting: {kind0}"
    return np.array(
        [max(0.0, _period_offset_years(kind0, k0, periods[0], k, p, ppy)) for (_, k), p in zip(parsed, periods)], dtype=float,
    ), None


def estimand_horizon(manifest: ManifestV2, origin: Any, *, periods_per_year: float = 1.0, min_horizon: int = 0) -> int:
    """Compute maximum integer horizon steps needed after `origin` (at least `min_horizon`) to cover all estimands."""
    steps = [
        s for est in manifest.estimands
        if (bnd := est.period_end if est.period_end is not None else est.period_start) is not None
        and (s := period_step_delta(origin, bnd, periods_per_year=periods_per_year)) is not None
    ]
    return max(int(min_horizon), max(steps, default=0))


def target_reducer(target: TargetSpec) -> str:
    """Resolve canonical temporal reducer ('min' | 'sum' | 'mean' | 'last') from TargetSpec kind/aggregation."""
    if target.conservation_role == "min_state":
        return "min"
    if target.aggregation is not None:
        return target.aggregation
    return "mean" if target.kind == "event_metric" else ("last" if target.kind == "observable" else "sum")


def stratum_agg(target: TargetSpec | None) -> str:
    """Resolve cross-stratum aggregation ('min' | 'sum' | 'mean') from TargetSpec additivity, independent of temporal reducer."""
    if target is None:
        return "mean"
    if target.conservation_role == "min_state":
        return "min"
    return "sum" if (target.kind in ("health_flow", "resource_flow", "cost_flow") or target.aggregation == "sum") else "mean"


def _reduce_series(vals, reducer):
    if reducer == "min":
        return float(np.min(vals))
    return float(vals[-1]) if reducer in ("last", "snapshot") else float(np.mean(vals) if reducer == "mean" else np.sum(vals))


def _order_by_period(df):
    return df.iloc[sorted(range(len(df)), key=lambda i: period_cmp_key(df["period"].iloc[i]))]


def _collapse_horizon(scen_df, targets, discount_rate, periods_per_year):
    keys = ["scenario", "draw_id", *(["seed"] if "seed" in scen_df.columns else ())]
    present = [t for t in targets if t.target_id in scen_df.columns]
    has_s = "stratum" in scen_df.columns
    reds = {t.target_id: target_reducer(t) for t in present}
    aggs = {t.target_id: stratum_agg(t) for t in present} if has_s else None
    disc_ids = {
        t.target_id for t in present
        if reds[t.target_id] == "sum" and t.kind in ("cost_flow", "health_flow")
        and "discounted" not in (t.cost_basis or "").lower().split("_") and discount_rate != 0.0
    }
    u_rows, d_rows = [], []
    for dkey, grp in scen_df.groupby(keys, sort=True):
        base = dict(zip(keys, dkey if isinstance(dkey, tuple) else (dkey,)))
        ordered = _order_by_period(grp.groupby("period", sort=False).agg(aggs).reset_index() if has_s else grp)
        years, err = _elapsed_years(ordered["period"].tolist(), periods_per_year)
        if err is not None:
            return None, None, [_sf("scenarios:periods", err)]
        dvec, u_rec, d_rec = np.power(1.0 + float(discount_rate), -years), dict(base), dict(base)
        for tid, red in reds.items():
            vals = ordered[tid].to_numpy(float)
            u_rec[tid] = uv = _reduce_series(vals, red)
            d_rec[tid] = float(np.dot(vals, dvec)) if tid in disc_ids else uv
        u_rows.append(u_rec)
        d_rows.append(d_rec)
    return pd.DataFrame(u_rows), pd.DataFrame(d_rows), []


def _validate_scenario_grid(scen_df, expected_scenarios):
    present_sc = sorted(str(s) for s in scen_df["scenario"].unique())
    if expected_scenarios and (missing := sorted({str(s) for s in expected_scenarios} - set(present_sc))):
        return [_sf("scenarios:missing", f"missing scenarios {missing}")]
    gcols = [c for c in ("draw_id", "seed", "period", "stratum") if c in scen_df.columns]
    ref = None
    for sc in present_sc:
        grid = sorted(scen_df.loc[scen_df["scenario"] == sc, gcols].itertuples(index=False, name=None))
        if len(set(grid)) != len(grid):
            return [_sf(f"scenarios:{sc}", "duplicate grid rows")]
        if ref is None:
            ref = grid
        elif grid != ref:
            return [_sf(f"scenarios:{sc}", "scenario grid mismatch vs baseline")]
    return []


def _find_tagged(targets, tokens):
    return next(
        (t for k in ("health_flow", "observable") for t in targets if t.kind == k and any(w in t.target_id.lower() for w in tokens)),
        None,
    )


def _mean_se(arr):
    return float(np.mean(arr)), (float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0)


def _aligned_pair(df, keys, sc, comp, cols):
    s, b = (df.loc[df["scenario"] == x, [*keys, *cols]].set_index(keys) for x in (sc, comp))
    return s.join(b, lsuffix="_s", rsuffix="_b", how="inner")


def _check_daly_mort(disc_df, scens, baseline, mort_t, daly_t):
    """Verify mortality/DALY directional parity on the paired discounted draw-level CEA estimand."""
    if not (mort_t and daly_t and baseline in scens):
        return []
    m_ben, d_ben = resolve_health_direction(mort_t), resolve_health_direction(daly_t)
    if m_ben is None or d_ben is None:
        return []
    mid, did, keys = mort_t.target_id, daly_t.target_id, ["draw_id", *(["seed"] if "seed" in disc_df.columns else ())]
    ms, ds, viols = (-1.0 if m_ben else 1.0), (-1.0 if d_ben else 1.0), []
    for sc in scens:
        if sc != baseline and not (al := _aligned_pair(disc_df, keys, sc, baseline, (mid, did))).empty:
            dm, se_m = _mean_se(ms * (al[f"{mid}_s"].to_numpy(float) - al[f"{mid}_b"].to_numpy(float)))
            dd, se_d = _mean_se(ds * (al[f"{did}_s"].to_numpy(float) - al[f"{did}_b"].to_numpy(float)))
            if abs(dm) > max(1e-9, 2.0 * se_m) and abs(dd) > max(1e-9, 2.0 * se_d) and dm * dd < 0.0:
                msg = f"mortality ({dm:.4g}) vs DALY ({dd:.4g}) inverted vs {baseline}"
                viols.append(fail_v(FailureCode.DALY_MORTALITY_SIGN_INVERSION, f"scenario:{sc}", msg, dd, 0.0))
    return viols


def _cea_summary(disc_df, targets, baseline, discount_rate, mort_id, daly_id):
    base_d = {
        "available": False, "baseline_scenario": baseline, "discount_rate": float(discount_rate),
        "frontier": [], "mortality_target": mort_id, "daly_target": daly_id,
    }
    avail = set(disc_df.columns)
    cost_cols, cost_label, cost_v = select_cea_cost_cols(targets, avail)
    if cost_v:
        return {**base_d, "reason": "ambiguous_cost_targets"}, cost_v
    hts = [t for t in targets if t.kind == "health_flow" and t.target_id in avail]
    health_t = next((t for t in hts if "qaly" in t.target_id.lower() or "daly" in t.target_id.lower()), hts[0] if hts else None)
    if not cost_cols or health_t is None:
        return {**base_d, "reason": "missing cost_flow or health_flow target columns"}, []
    hid = health_t.target_id
    if (higher := resolve_health_direction(health_t)) is None:
        return (
            {**base_d, "reason": "ambiguous_health_direction"},
            [_sf(f"cea:health_direction:{hid}", f"ambiguous health_flow direction for {hid!r}")],
        )
    if baseline not in (scens := sorted(str(s) for s in disc_df["scenario"].unique())):
        return {**base_d, "reason": f"baseline scenario {baseline!r} missing"}, [_sf("cea:baseline", f"baseline {baseline!r} missing")]
    means = disc_df.groupby("scenario", sort=True)[list(dict.fromkeys([*cost_cols, hid]))].mean()
    base_h = float(means.loc[baseline, hid])
    costs = [float(sum(means.loc[s, c] for c in cost_cols)) for s in scens]
    effects = [float(means.loc[s, hid] if higher else base_h - means.loc[s, hid]) for s in scens]
    frontier = efficiency_frontier(scens, costs, effects)
    return {
        **base_d, "available": True, "cost_target": cost_label, "health_target": hid,
        "health_direction": "higher_is_better" if higher else "burden_averted_vs_baseline",
        "frontier": frontier, "frontier_strategies": [r["strategy"] for r in frontier if r["status"] == "frontier"],
    }, []


def _q3(vals):
    return float(np.median(vals)), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _q_row(scen, tid, vals, kind):
    pt, lo, hi = _q3(vals)
    return {"scenario": scen, "target_id": tid, "point": pt, "ci_low": lo, "ci_high": hi, "units_or_kind": kind}


def _pair_contrast(sv, cv, contrast, higher):
    if contrast == "relative_reduction":
        if np.any(np.abs(cv) <= _DENOM_TOL):
            return None, "zero_comparator_denominator"
        return 100.0 * ((sv - cv) if (higher is True) else (cv - sv)) / np.abs(cv), None
    return ((sv - cv) if (higher is not False) else (cv - sv)), None


def _default_contrast_rows(undisc_df, present, scens, baseline_scenario):
    if baseline_scenario not in scens:
        return []
    keys = ["draw_id", *(["seed"] if "seed" in undisc_df.columns else ())]
    seen, rows = {t.target_id for t in present}, []
    for t in present:
        has_h = t.kind == "health_flow" or (t.kind == "observable" and t.health_direction is not None)
        if not has_h or (hi := resolve_health_direction(t)) is None:
            continue
        tid = t.target_id
        specs = (
            (f"incremental_{tid}", "contrast_incremental", "difference"),
            (f"{tid}_pct_change", "contrast_pct_change", "relative_reduction"),
        ) if hi else (
            (f"{tid}_averted_net", "contrast_averted", "difference"),
            (f"{tid}_pct_reduction_net", "contrast_pct_reduction", "relative_reduction"),
        )
        for sc in scens:
            if not (al := _aligned_pair(undisc_df, keys, sc, baseline_scenario, (tid,))).empty:
                sv, bv = al[f"{tid}_s"].to_numpy(float), al[f"{tid}_b"].to_numpy(float)
                for oid, uk, ctype in specs:
                    val, err = _pair_contrast(sv, bv, ctype, hi)
                    if oid not in seen and err is None and val is not None:
                        rows.append(_q_row(sc, oid, val, uk))
    return rows


def _window_bad(vals, lo_k, hi_k):
    return not vals or (lo_k is not None and min(vals) > lo_k[1]) or (hi_k is not None and max(vals) < hi_k[1])


def _window_slice(sub, pks, lo_k, hi_k):
    mask = [(lo_k is None or pk[1] >= lo_k[1]) and (hi_k is None or pk[1] <= hi_k[1]) for pk in pks]
    pks_m = [pk[1] for pk, keep in zip(pks, mask) if keep]
    if not pks_m:
        return None, "empty_period_window"
    if _window_bad(pks_m, lo_k, hi_k):
        return None, "truncated_period_window"
    if gcols := [c for c in ("scenario", "draw_id", "seed") if c in sub.columns]:
        by_g = {}
        for gk, pk, keep in zip(sub[gcols].itertuples(index=False, name=None), pks, mask):
            if keep:
                by_g.setdefault(gk, []).append(pk[1])
        if any(_window_bad(vals, lo_k, hi_k) for vals in by_g.values()):
            return None, "truncated_period_window"
    return sub.loc[mask], None


def _parse_est_bounds(est):
    return (
        _est_pkey(est.period_start) if est.period_start is not None else None,
        _est_pkey(est.period_end) if est.period_end is not None else None,
    )


def validate_estimand_windows(manifest: ManifestV2, holdout_origin: Any) -> tuple[list[Violation], tuple[str, ...]]:
    """Validate estimand windows against the post-holdout_origin Stage-2b grid; flag retrospective IDs non-blocking."""
    if holdout_origin is None or not manifest.estimands:
        return [], ()
    try:
        hk, hv = _est_pkey(holdout_origin)
        stepped = step_period(holdout_origin, 1)
    except SchemaError as exc:
        return [_sf("stage2a:holdout_origin", f"invalid holdout_origin={holdout_origin!r}: {exc}")], ()
    nxt, int_orig = (repr(stepped) if stepped is not None else f"> {holdout_origin!r}"), isinstance(stepped, int)
    trial_eids = {t.estimand_id for t in manifest.trials}
    viols, retro = [], []
    for est in manifest.estimands:
        try:
            lo_k, hi_k = _parse_est_bounds(est)
        except SchemaError as exc:
            viols.append(_sf(f"estimand:{est.estimand_id}", str(exc)))
            continue
        if not (lo_k or hi_k):
            continue
        err = None
        if (lo_k and lo_k[0] != hk) or (hi_k and hi_k[0] != hk):
            err = "period kind mismatch"
        elif hi_k and hi_k[1] <= hv:
            retro.append(est.estimand_id)
        elif int_orig and any(k and not float(k[1]).is_integer() for k in (lo_k, hi_k)):
            err = "fractional period bound on integer grid"
        elif lo_k and lo_k[1] <= hv:
            note = "; move trial window to TrialSpec" if est.estimand_id in trial_eids else ""
            err = f"period_start={est.period_start!r} <= origin{note}"
        if err:
            viols.append(_sf(f"estimand:{est.estimand_id}", f"{err} (holdout_origin={holdout_origin!r}; first valid: {nxt})"))
    return viols, tuple(retro)


def _slice_estimand_df(scen_df, est):
    if est.target_id not in scen_df.columns:
        return None, "missing_target_column"
    sub = scen_df
    if est.stratum is not None:
        if "stratum" not in sub.columns:
            return None, "missing_stratum_column"
        if (sub := sub.loc[sub["stratum"].astype(str) == est.stratum]).empty:
            return None, "missing_stratum_rows"
    if est.period_start is None and est.period_end is None:
        return sub, None
    try:
        pks = [_est_pkey(v) for v in sub["period"].tolist()]
        lo_k, hi_k = _parse_est_bounds(est)
    except SchemaError:
        return None, "invalid_period_bound"
    if len(kinds := {k for k, _ in pks}) > 1:
        return None, "mixed_period_kinds"
    k0 = next(iter(kinds), "")
    return (None, "period_kind_mismatch") if ((lo_k and lo_k[0] != k0) or (hi_k and hi_k[0] != k0)) else _window_slice(sub, pks, lo_k, hi_k)


def _reduce_estimand_draws(df, tid, reducer, keys, target=None):
    has_s, agg = "stratum" in df.columns, stratum_agg(target)
    return pd.Series({
        kv: _reduce_series(
            _order_by_period(grp.groupby("period", sort=False)[tid].agg(agg).reset_index() if has_s else grp)[tid].to_numpy(float),
            reducer,
        )
        for kv, grp in df.groupby(list(keys), sort=True)
    }, dtype=float)


def _est_record(est, comp, status, reason=None, q=None, source_kind=""):
    return {
        **asdict(est), "comparator": comp, "unit": est.unit or f"estimand_{est.contrast}",
        "source_kind": source_kind, "status": status, "reason": reason,
        "point": q["point"] if q else None, "ci_low": q["ci_low"] if q else None, "ci_high": q["ci_high"] if q else None,
    }


def _eval_estimand_vals(sub, est, comp, t_map):
    keys = ["draw_id", *(["seed"] if "seed" in sub.columns else ())]
    tgt, tid = t_map.get(est.target_id), est.target_id
    if (s_df := sub.loc[sub["scenario"] == est.scenario]).empty:
        return None, "missing_scenario_rows"
    s_vals = _reduce_estimand_draws(s_df, tid, est.reducer, keys, tgt)
    if est.contrast == "level":
        return s_vals.to_numpy(dtype=float), None
    if (c_df := sub.loc[sub["scenario"] == comp]).empty:
        return None, "missing_comparator_rows"
    jn = pd.concat(
        [s_vals.rename("s"), _reduce_estimand_draws(c_df, tid, est.reducer, keys, tgt).rename("c")], axis=1, join="inner"
    ).dropna()
    if jn.empty:
        return None, "unmatched_draws"
    hi = (est.direction == "benefit") if est.direction is not None else (resolve_health_direction(tgt) if tgt else None)
    return _pair_contrast(jn["s"].to_numpy(float), jn["c"].to_numpy(float), est.contrast, hi)


def _run_estimand(scen_df, est, baseline, t_map):
    comp = (est.comparator or baseline) if est.contrast != "level" else None
    sub, err = _slice_estimand_df(scen_df, est)
    if err is not None or sub is None:
        return None, comp, err
    arr, e2 = _eval_estimand_vals(sub, est, comp, t_map)
    return arr, comp, e2


def _append_estimands(scen_df, manifest, baseline_scenario, rows):
    if not manifest.estimands:
        return []
    t_map, seen, recs = {t.target_id: t for t in manifest.targets}, {(r["scenario"], r["target_id"]) for r in rows}, []
    for est in manifest.estimands:
        src_k = getattr(t_map.get(est.target_id), "kind", "")
        arr, comp, err = _run_estimand(scen_df, est, baseline_scenario, t_map)
        if err or arr is None:
            recs.append(_est_record(est, comp, "not_produced", err or "empty_period_window", source_kind=src_k))
        else:
            q = _q_row(est.scenario, est.estimand_id, arr, est.unit or f"estimand_{est.contrast}")
            recs.append(_est_record(est, comp, "produced", None, q, source_kind=src_k))
            if (q["scenario"], q["target_id"]) not in seen:
                rows.append(q)
                seen.add((q["scenario"], q["target_id"]))
    return recs


def _preflight_scenarios(scen_df, manifest, expected_scenarios):
    if not isinstance(scen_df, pd.DataFrame) or scen_df.empty:
        return [], "empty", [_sf("scenarios", "empty scenario DataFrame")]
    if miss := sorted({"scenario", "draw_id", "period"} - set(scen_df.columns)):
        return [], "missing cols", [_sf("scenarios", f"missing columns {miss}")]
    if gv := _validate_scenario_grid(scen_df, expected_scenarios):
        return [], "grid_invalid", gv
    if miss_t := [t.target_id for t in manifest.targets if t.kind in ("cost_flow", "health_flow") and t.target_id not in scen_df.columns]:
        return [], "missing targets", [_sf("scenarios:targets", f"missing {miss_t}")]
    present = [t for t in manifest.targets if t.target_id in scen_df.columns]
    v = check_finite_numeric_cols(scen_df, [t.target_id for t in present], "scenarios", nan_msg="NaN/Inf in scenario outputs")
    return present, ("non-finite" if v else ""), v


def summarize_scenarios(
    scen_df: pd.DataFrame,
    manifest: ManifestV2,
    *,
    baseline_scenario: str,
    discount_rate: float = 0.03,
    periods_per_year: float = 1.0,
    expected_scenarios: Sequence[str] = (),
    origin: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[Violation]]:
    """Summarize scenario projections into canonical scenarios.csv, CEA frontier, and parity violations."""
    cols_out = ["scenario", "target_id", "point", "ci_low", "ci_high", "units_or_kind"]
    _empty = lambda r, v: (pd.DataFrame(columns=cols_out), {"available": False, "reason": r, "frontier": []}, v)
    if isinstance(scen_df, pd.DataFrame) and not scen_df.empty and origin is not None:
        scen_df, orig_v = filter_scenarios_after_origin(scen_df, origin)
        if orig_v or scen_df is None:
            return _empty("origin_filter", orig_v)
    present, reason, viols = _preflight_scenarios(scen_df, manifest, expected_scenarios)
    if viols:
        return _empty(reason, viols)
    undisc_df, disc_df, col_v = _collapse_horizon(scen_df, present, discount_rate, periods_per_year)
    if col_v or undisc_df is None or disc_df is None:
        return _empty("period_error", col_v)
    scens = sorted(str(s) for s in undisc_df["scenario"].unique())
    rows = _default_contrast_rows(undisc_df, present, scens, baseline_scenario) + [
        _q_row(sc, t.target_id, undisc_df.loc[undisc_df["scenario"] == sc, t.target_id].to_numpy(float), t.kind)
        for sc in scens for t in present
    ]
    est_records = _append_estimands(scen_df, manifest, baseline_scenario, rows)
    mort_t, daly_t = _find_tagged(present, _MORT_TOK), _find_tagged(present, _DALY_TOK)
    viols.extend(_check_daly_mort(disc_df, scens, baseline_scenario, mort_t, daly_t))
    cea, cea_v = _cea_summary(
        disc_df, present, baseline_scenario, discount_rate, getattr(mort_t, "target_id", None), getattr(daly_t, "target_id", None),
    )
    return pd.DataFrame(rows, columns=cols_out), ({**cea, "estimands": est_records} if est_records else cea), viols + cea_v
