"""Layer-1 domain-free scenario horizon collapse, elapsed-year discounting, DALY parity, and CEA summary.

Imports only Layer-0/1 modules (v3.error_codes, v3.schema, v3.host_data, v3.lib.cea)
plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import FailureCode, Violation, fail_v
from v3.host_data import check_finite_numeric_cols, parse_period_key, period_cmp_key
from v3.lib.cea import efficiency_frontier
from v3.lib.v5_audit_helpers import (
    filter_scenarios_after_origin,
    resolve_health_direction,
    select_cea_cost_cols,
)
from v3.schema import EstimandSpec, ManifestV2, SchemaError, TargetSpec

__all__ = ["estimand_horizon", "period_step_delta", "stratum_agg", "summarize_scenarios", "target_reducer"]

_MORT_TOK = ("death", "mortal")
_DALY_TOK = ("daly",)
_NS_PER_YEAR = 365.25 * 86400.0 * 1e9
_DENOM_TOL = 1e-12


def _sf(subj, msg):
    return fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, subj, msg)


def _period_offset_years(kind0, k0, p0, k, p, ppy):
    if kind0 in ("int", "float"):
        return (float(k) - float(k0)) / ppy
    if kind0 == "iso:Y":
        return float(k[0].year - k0[0].year)
    if kind0 == "iso:M":
        return (k[0].year - k0[0].year) + (k[0].month - k0[0].month) / 12.0
    if kind0 in ("iso:D", "iso:W"):
        return (k[0] - k0[0]).days / 365.25
    if kind0 in ("ts:naive", "ts:tz"):
        return float(k - k0) / _NS_PER_YEAR
    return (p.start_time - p0.start_time).total_seconds() / (365.25 * 86400.0)


_SUPPORTED_PERIOD_KINDS = frozenset({"int", "float", "iso:Y", "iso:M", "iso:D", "iso:W", "ts:naive", "ts:tz"})


def _elapsed_years(periods, periods_per_year=1.0):
    if not periods:
        return np.array([], dtype=float), None
    if not (math.isfinite(float(periods_per_year)) and float(periods_per_year) > 0.0):
        return None, "periods_per_year must be finite positive"
    parsed = [parse_period_key(p) for p in periods]
    kind0, k0 = parsed[0]
    if any(k != kind0 for k, _ in parsed):
        return None, f"mixed period granularities in scenario trajectory ({sorted({k for k, _ in parsed})})"
    if kind0 not in _SUPPORTED_PERIOD_KINDS and not kind0.startswith("period:"):
        return None, f"unsupported period kind for discounting: {kind0}"
    ppy = float(periods_per_year)
    offsets = [max(0.0, _period_offset_years(kind0, k0, periods[0], k, p, ppy)) for (_, k), p in zip(parsed, periods)]
    return np.array(offsets, dtype=float), None


def _est_pkey(val):
    kind, key = period_cmp_key(val)
    return ("num", float(key)) if kind in ("int", "float") else (kind, key)


def period_step_delta(origin, end, *, periods_per_year=1.0):
    """Compute integer forecast step delta from `origin` to `end`, or None if incompatible/unparseable."""
    if origin is None or end is None:
        return None
    try:
        ok, orig_v = _est_pkey(origin)
        ek, end_v = _est_pkey(end)
    except SchemaError:
        return None
    if ok != ek:
        return None
    p = float(periods_per_year)
    ppy = max(1.0, p) if math.isfinite(p) and p > 0.0 else 1.0
    if ok == "num":
        mult = 1.0 if isinstance(origin, (int, np.integer)) and not isinstance(origin, bool) and end_v.is_integer() else ppy
        return math.ceil((end_v - orig_v) * mult)
    if ok.startswith("iso:"):
        return (
            end_v.year - orig_v.year if ok == "iso:Y"
            else (end_v.year - orig_v.year) * 12 + end_v.month - orig_v.month if ok == "iso:M"
            else (end_v - orig_v).days // (7 if ok == "iso:W" else 1)
        )
    if ok.startswith("period:"):
        return end_v - orig_v
    return math.ceil((end_v - orig_v) / _NS_PER_YEAR * ppy) if ok in ("ts:naive", "ts:tz") else None


def estimand_horizon(manifest: ManifestV2, origin: Any, *, periods_per_year: float = 1.0) -> int:
    """Compute maximum positive integer horizon steps needed after `origin` to cover all manifest estimands."""
    steps = [
        s for est in manifest.estimands
        if est.period_end is not None and (s := period_step_delta(origin, est.period_end, periods_per_year=periods_per_year)) is not None
    ]
    return max(0, max(steps, default=0))


def target_reducer(target: TargetSpec) -> str:
    """Resolve canonical temporal reducer ('min' | 'sum' | 'mean' | 'last') from TargetSpec kind/aggregation."""
    if target.conservation_role == "min_state":
        return "min"
    if target.aggregation is not None:
        return target.aggregation
    if target.kind == "event_metric":
        return "mean"
    if target.kind == "observable":
        return "last"
    return "sum"


def stratum_agg(target: TargetSpec | None) -> str:
    """Resolve cross-stratum aggregation ('min' | 'sum' | 'mean') from TargetSpec additivity, independent of temporal reducer."""
    if target is None:
        return "mean"
    if target.conservation_role == "min_state":
        return "min"
    if target.kind in ("health_flow", "resource_flow", "cost_flow") or target.aggregation == "sum":
        return "sum"
    return "mean"


def _reduce_series(vals, reducer):
    if reducer == "min":
        return float(np.min(vals))
    if reducer in ("last", "snapshot"):
        return float(vals[-1])
    if reducer == "mean":
        return float(np.mean(vals))
    return float(np.sum(vals))


def _order_by_period(df):
    return df.iloc[sorted(range(len(df)), key=lambda i: period_cmp_key(df["period"].iloc[i]))]


def _collapse_draw(base, grp, present, has_stratum, discount_rate, periods_per_year):
    reducers = {t.target_id: target_reducer(t) for t in present}
    by_p = grp.groupby("period", sort=False).agg(
        {t.target_id: stratum_agg(t) for t in present}
    ).reset_index() if has_stratum else grp
    ordered = _order_by_period(by_p)
    years, err = _elapsed_years(ordered["period"].tolist(), periods_per_year)
    if err is not None:
        return None, None, err
    disc_vec = np.power(1.0 + float(discount_rate), -years)
    u_rec, d_rec = dict(base), dict(base)
    for t in present:
        vals, red = ordered[t.target_id].to_numpy(dtype=float), reducers[t.target_id]
        u_val = _reduce_series(vals, red)
        basis = set(t.cost_basis.strip().lower().split("_")) if t.cost_basis else set()
        use_d = red == "sum" and t.kind in ("cost_flow", "health_flow") and ("discounted" not in basis) and discount_rate != 0.0
        u_rec[t.target_id], d_rec[t.target_id] = u_val, (float(np.dot(vals, disc_vec)) if use_d else u_val)
    return u_rec, d_rec, None


def _validate_scenario_grid(scen_df, expected_scenarios):
    viols = []
    present_sc = sorted(str(s) for s in scen_df["scenario"].unique())
    if expected_scenarios:
        missing_sc = sorted(set(str(s) for s in expected_scenarios) - set(present_sc))
        if missing_sc:
            viols.append(_sf("scenarios:missing", f"missing scenarios {missing_sc}"))
    gcols = [c for c in ("draw_id", "seed", "period", "stratum") if c in scen_df.columns]
    ref_grid = None
    for sc in present_sc:
        sub = scen_df.loc[scen_df["scenario"] == sc]
        grid = sorted(tuple(r) for r in sub[gcols].itertuples(index=False, name=None))
        if len(set(grid)) != len(grid):
            viols.append(_sf(f"scenarios:{sc}", "duplicate grid rows"))
            break
        if ref_grid is None:
            ref_grid = grid
        elif grid != ref_grid:
            viols.append(_sf(f"scenarios:{sc}", "scenario grid mismatch vs baseline"))
            break
    return viols


def _collapse_horizon(scen_df, targets, discount_rate, periods_per_year):
    keys = ["scenario", "draw_id"] + (["seed"] if "seed" in scen_df.columns else [])
    present = [t for t in targets if t.target_id in scen_df.columns]
    has_s = "stratum" in scen_df.columns
    u_rows, d_rows = [], []
    for dkey, grp in scen_df.groupby(keys, sort=True):
        kt = dkey if isinstance(dkey, tuple) else (dkey,)
        u_r, d_r, err = _collapse_draw(dict(zip(keys, kt)), grp, present, has_s, discount_rate, periods_per_year)
        if err is not None:
            return None, None, [_sf("scenarios:periods", err)]
        u_rows.append(u_r)
        d_rows.append(d_r)
    return pd.DataFrame(u_rows), pd.DataFrame(d_rows), []


def _find_tagged(targets, tokens):
    return next(
        (
            t for kind in ("health_flow", "observable") for t in targets
            if t.kind == kind and any(tok in t.target_id.lower() for tok in tokens)
        ),
        None,
    )


def _mean_se(arr):
    mean_v = float(np.mean(arr))
    se_v = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return mean_v, se_v


def _aligned_pair(df, keys, sc, comp, cols):
    sub = df.loc[df["scenario"] == sc, [*keys, *cols]].set_index(keys)
    base = df.loc[df["scenario"] == comp, [*keys, *cols]].set_index(keys)
    return sub.join(base, lsuffix="_s", rsuffix="_b", how="inner")


def _check_daly_mort(disc_df, scens, baseline, mort_t, daly_t):
    """Verify mortality/DALY directional parity on the paired discounted draw-level CEA estimand."""
    if mort_t is None or daly_t is None or baseline not in scens:
        return []
    mort_id, daly_id = mort_t.target_id, daly_t.target_id
    m_ben, d_ben = resolve_health_direction(mort_t), resolve_health_direction(daly_t)
    if m_ben is None or d_ben is None:
        return []
    keys = ["draw_id"] + (["seed"] if "seed" in disc_df.columns else [])
    m_sgn, d_sgn = (-1.0 if m_ben else 1.0), (-1.0 if d_ben else 1.0)
    viols = []
    for sc in scens:
        if sc == baseline:
            continue
        al = _aligned_pair(disc_df, keys, sc, baseline, (mort_id, daly_id))
        if al.empty:
            continue
        dm, se_m = _mean_se(m_sgn * (al[f"{mort_id}_s"].to_numpy(float) - al[f"{mort_id}_b"].to_numpy(float)))
        dd, se_d = _mean_se(d_sgn * (al[f"{daly_id}_s"].to_numpy(float) - al[f"{daly_id}_b"].to_numpy(float)))
        if abs(dm) > max(1e-9, 2.0 * se_m) and abs(dd) > max(1e-9, 2.0 * se_d) and (dm * dd < 0.0):
            msg = f"mortality delta ({dm:.4g}) and DALY delta ({dd:.4g}) inverted vs {baseline}"
            viols.append(fail_v(FailureCode.DALY_MORTALITY_SIGN_INVERSION, f"scenario:{sc}", msg, dd, 0.0))
    return viols


def _pick_health_t(targets, avail):
    health_ts = [t for t in targets if t.kind == "health_flow" and t.target_id in avail]
    return next(
        (t for t in health_ts if "qaly" in t.target_id.lower() or "daly" in t.target_id.lower()),
        health_ts[0] if health_ts else None,
    )


def _cea_summary(disc_df, targets, baseline, discount_rate, mort_id, daly_id):
    def _unavail(reason):
        return {
            "available": False, "reason": reason, "baseline_scenario": baseline, "discount_rate": float(discount_rate),
            "frontier": [], "mortality_target": mort_id, "daly_target": daly_id,
        }

    avail = set(disc_df.columns)
    cost_cols, cost_label, cost_v = select_cea_cost_cols(targets, avail)
    if cost_v:
        return _unavail("ambiguous_cost_targets"), cost_v
    health_t = _pick_health_t(targets, avail)
    if not cost_cols or health_t is None:
        return _unavail("missing cost_flow or health_flow target columns"), []
    if (higher := resolve_health_direction(health_t)) is None:
        msg = f"ambiguous health_flow direction for {health_t.target_id!r}; declare health_direction='benefit'|'burden'"
        return _unavail("ambiguous_health_direction"), [_sf(f"cea:health_direction:{health_t.target_id}", msg)]
    scens = sorted(str(s) for s in disc_df["scenario"].unique())
    if baseline not in scens:
        return _unavail(f"baseline scenario {baseline!r} missing"), [_sf("cea:baseline", f"baseline {baseline!r} missing from scenarios")]
    means = disc_df.groupby("scenario", sort=True)[list(dict.fromkeys([*cost_cols, health_t.target_id]))].mean()
    base_h = float(means.loc[baseline, health_t.target_id])
    costs = [float(sum(means.loc[s, c] for c in cost_cols)) for s in scens]
    effects = [float(means.loc[s, health_t.target_id]) if higher else float(base_h - means.loc[s, health_t.target_id]) for s in scens]
    frontier = efficiency_frontier(scens, costs, effects)
    return {
        "available": True, "baseline_scenario": baseline, "cost_target": cost_label, "health_target": health_t.target_id,
        "health_direction": "higher_is_better" if higher else "burden_averted_vs_baseline",
        "discount_rate": float(discount_rate), "frontier": frontier,
        "frontier_strategies": [r["strategy"] for r in frontier if r["status"] == "frontier"],
        "mortality_target": mort_id, "daly_target": daly_id,
    }, []


def _q_row(scen, tid, vals, kind):
    return {
        "scenario": scen, "target_id": tid,
        "point": float(np.median(vals)), "ci_low": float(np.quantile(vals, 0.025)),
        "ci_high": float(np.quantile(vals, 0.975)), "units_or_kind": kind,
    }


def _pair_contrast(sv, cv, contrast, higher):
    if contrast == "relative_reduction":
        if np.any(np.abs(cv) <= _DENOM_TOL):
            return None, "zero_comparator_denominator"
        return 100.0 * ((sv - cv) if (higher is True) else (cv - sv)) / np.abs(cv), None
    return ((sv - cv) if (higher is not False) else (cv - sv)), None


def _default_contrast_rows(undisc_df, present, scens, baseline_scenario):
    if baseline_scenario not in scens:
        return []
    keys = ["draw_id"] + (["seed"] if "seed" in undisc_df.columns else [])
    seen = {t.target_id for t in present}
    rows: list[dict[str, Any]] = []
    for t in present:
        if t.kind != "health_flow" and not (t.kind == "observable" and t.health_direction is not None):
            continue
        if (hi := resolve_health_direction(t)) is None:
            continue
        tid = t.target_id
        dm = (f"incremental_{tid}", "contrast_incremental") if hi else (f"{tid}_averted", "contrast_averted")
        pm = (f"{tid}_pct_change", "contrast_pct_change") if hi else (f"{tid}_pct_reduction", "contrast_pct_reduction")
        for sc in scens:
            al = _aligned_pair(undisc_df, keys, sc, baseline_scenario, (tid,))
            if al.empty:
                continue
            sv, bv = al[f"{tid}_s"].to_numpy(float), al[f"{tid}_b"].to_numpy(float)
            diff, _ = _pair_contrast(sv, bv, "difference", hi)
            if dm[0] not in seen and diff is not None:
                rows.append(_q_row(sc, dm[0], diff, dm[1]))
            pct, err = _pair_contrast(sv, bv, "relative_reduction", hi)
            if pm[0] not in seen and err is None and pct is not None:
                rows.append(_q_row(sc, pm[0], pct, pm[1]))
    return rows


def _window_slice(sub, pks, lo_k, hi_k):
    mask = [(lo_k is None or pk[1] >= lo_k[1]) and (hi_k is None or pk[1] <= hi_k[1]) for pk in pks]
    pks_m = [pk[1] for pk, keep in zip(pks, mask) if keep]
    if not pks_m:
        return None, "empty_period_window"
    if (lo_k is not None and min(pks_m) > lo_k[1]) or (hi_k is not None and max(pks_m) < hi_k[1]):
        return None, "truncated_period_window"
    if gcols := [c for c in ("scenario", "draw_id", "seed") if c in sub.columns]:
        by_g = {}
        for gk, pk, keep in zip(sub[gcols].itertuples(index=False, name=None), pks, mask):
            vals = by_g.setdefault(gk, [])
            if keep:
                vals.append(pk[1])
        if any(
            not vals or (lo_k is not None and min(vals) > lo_k[1]) or (hi_k is not None and max(vals) < hi_k[1])
            for vals in by_g.values()
        ):
            return None, "truncated_period_window"
    return sub.loc[mask], None


def _slice_estimand_df(scen_df, est):
    if est.target_id not in scen_df.columns:
        return None, "missing_target_column"
    sub = scen_df
    if est.stratum is not None:
        if "stratum" not in sub.columns:
            return None, "missing_stratum_column"
        sub = sub.loc[sub["stratum"].astype(str) == est.stratum]
        if sub.empty:
            return None, "missing_stratum_rows"
    if est.period_start is None and est.period_end is None:
        return sub, None
    try:
        pks = [_est_pkey(v) for v in sub["period"].tolist()]
        lo_k = _est_pkey(est.period_start) if est.period_start is not None else None
        hi_k = _est_pkey(est.period_end) if est.period_end is not None else None
    except SchemaError:
        return None, "invalid_period_bound"
    kinds = {k for k, _ in pks}
    if len(kinds) > 1:
        return None, "mixed_period_kinds"
    k0 = next(iter(kinds), "")
    if (lo_k and lo_k[0] != k0) or (hi_k and hi_k[0] != k0):
        return None, "period_kind_mismatch"
    return _window_slice(sub, pks, lo_k, hi_k)


def _reduce_estimand_draws(df, tid, reducer, keys, target=None):
    has_s, agg = "stratum" in df.columns, stratum_agg(target)
    return pd.Series(
        {
            kv: _reduce_series(
                _order_by_period(grp.groupby("period", sort=False)[tid].agg(agg).reset_index() if has_s else grp)[tid].to_numpy(float),
                reducer,
            )
            for kv, grp in df.groupby(list(keys), sort=True)
        },
        dtype=float,
    )


def _est_record(est, comp, status, reason=None, q=None, source_kind=""):
    return {
        **asdict(est), "comparator": comp, "unit": est.unit or f"estimand_{est.contrast}",
        "source_kind": source_kind, "status": status, "reason": reason,
        "point": q["point"] if q else None, "ci_low": q["ci_low"] if q else None, "ci_high": q["ci_high"] if q else None,
    }


def _eval_estimand_vals(sub, est, comp, t_map):
    keys = ["draw_id"] + (["seed"] if "seed" in sub.columns else [])
    tgt = t_map.get(est.target_id)
    s_df = sub.loc[sub["scenario"] == est.scenario]
    if s_df.empty:
        return None, "missing_scenario_rows"
    s_vals = _reduce_estimand_draws(s_df, est.target_id, est.reducer, keys, tgt)
    if est.contrast == "level":
        return s_vals.to_numpy(dtype=float), None
    c_df = sub.loc[sub["scenario"] == comp]
    if c_df.empty:
        return None, "missing_comparator_rows"
    jn = pd.concat(
        [s_vals.rename("s"), _reduce_estimand_draws(c_df, est.target_id, est.reducer, keys, tgt).rename("c")],
        axis=1, join="inner",
    ).dropna()
    if jn.empty:
        return None, "unmatched_draws"
    hi = (est.direction == "benefit") if est.direction is not None else (resolve_health_direction(tgt) if tgt else None)
    return _pair_contrast(jn["s"].to_numpy(dtype=float), jn["c"].to_numpy(dtype=float), est.contrast, hi)


def _append_estimands(scen_df, manifest, baseline_scenario, rows):
    if not manifest.estimands:
        return []
    t_map = {t.target_id: t for t in manifest.targets}
    seen = {(r["scenario"], r["target_id"]) for r in rows}
    recs: list[dict[str, Any]] = []
    for est in manifest.estimands:
        comp = (est.comparator or baseline_scenario) if est.contrast != "level" else None
        src_k = t_map[est.target_id].kind if est.target_id in t_map else ""
        sub, err = _slice_estimand_df(scen_df, est)
        arr = None
        if err is None and sub is not None:
            arr, err = _eval_estimand_vals(sub, est, comp, t_map)
        if err or arr is None:
            recs.append(_est_record(est, comp, "not_produced", err or "empty_period_window", source_kind=src_k))
            continue
        q = _q_row(est.scenario, est.estimand_id, arr, est.unit or f"estimand_{est.contrast}")
        recs.append(_est_record(est, comp, "produced", None, q, source_kind=src_k))
        if (q["scenario"], q["target_id"]) not in seen:
            rows.append(q)
            seen.add((q["scenario"], q["target_id"]))
    return recs


def _target_quantiles(undisc_df, present, cols_out, baseline_scenario):
    rows = []
    scens = sorted(str(s) for s in undisc_df["scenario"].unique())
    for scen in scens:
        sub = undisc_df.loc[undisc_df["scenario"] == scen]
        for t in present:
            rows.append(_q_row(scen, t.target_id, sub[t.target_id].to_numpy(dtype=float), t.kind))
    rows.extend(_default_contrast_rows(undisc_df, present, scens, baseline_scenario))
    return rows, scens


def _preflight_scenarios(scen_df, manifest, expected_scenarios):
    if not isinstance(scen_df, pd.DataFrame) or scen_df.empty:
        return [], "empty", [_sf("scenarios", "empty scenario DataFrame")]
    missing = sorted({"scenario", "draw_id", "period"} - set(scen_df.columns))
    if missing:
        return [], "missing cols", [_sf("scenarios", f"missing columns {missing}")]
    grid_v = _validate_scenario_grid(scen_df, expected_scenarios)
    if grid_v:
        return [], "grid_invalid", grid_v
    req_t = [t.target_id for t in manifest.targets if t.kind in ("cost_flow", "health_flow")]
    miss_t = [tid for tid in req_t if tid not in scen_df.columns]
    if miss_t:
        return [], "missing targets", [_sf("scenarios:targets", f"missing {miss_t}")]
    present = [t for t in manifest.targets if t.target_id in scen_df.columns]
    viols = check_finite_numeric_cols(
        scen_df, [t.target_id for t in present], "scenarios", nan_msg="NaN/Inf in scenario outputs"
    )
    return present, ("non-finite" if viols else ""), viols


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
    rows, scens = _target_quantiles(undisc_df, present, cols_out, baseline_scenario)
    est_records = _append_estimands(scen_df, manifest, baseline_scenario, rows)
    mort_t, daly_t = _find_tagged(present, _MORT_TOK), _find_tagged(present, _DALY_TOK)
    viols.extend(_check_daly_mort(disc_df, scens, baseline_scenario, mort_t, daly_t))
    cea, cea_v = _cea_summary(
        disc_df, present, baseline_scenario, discount_rate,
        mort_t.target_id if mort_t else None, daly_t.target_id if daly_t else None,
    )
    if est_records:
        cea["estimands"] = est_records
    return pd.DataFrame(rows, columns=cols_out), cea, viols + cea_v
