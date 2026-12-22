"""Layer-1 domain-free scenario horizon collapse, elapsed-year discounting, DALY parity, and CEA summary.

Imports only Layer-0/1 modules (v3.error_codes, v3.schema, v3.host_data, v3.lib.cea)
plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, Violation
from v3.host_data import parse_period_key
from v3.lib.cea import efficiency_frontier
from v3.lib.v5_audit_helpers import (
    filter_scenarios_after_origin,
    resolve_health_direction,
    select_cea_cost_cols,
)
from v3.schema import ManifestV2

__all__ = ["summarize_scenarios"]

_MORT_TOK = ("death", "mortal")
_DALY_TOK = ("daly",)
_NS_PER_YEAR = 365.25 * 86400.0 * 1e9


def _fail(code, subject, detail, observed=None, limit=None):
    return Violation(code, CheckState.FAIL, subject, observed=observed, limit=limit, detail=detail)


def _pkey(val):
    kind, key = parse_period_key(val)
    return (kind, key[1] if kind.startswith("iso:") else key)


def _check_finite_cols(df, cols, split):
    viols = []
    for col in cols:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", "non-numeric column"))
            continue
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "NaN/Inf in scenario outputs"))
    return viols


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


def _collapse_draw(base, grp, present, has_stratum, discount_rate, periods_per_year):
    if has_stratum:
        agg = {t.target_id: ("min" if t.conservation_role == "min_state" else "sum") for t in present}
        by_p = grp.groupby("period", sort=False).agg(agg).reset_index()
    else:
        by_p = grp
    order = sorted(range(len(by_p)), key=lambda i: _pkey(by_p["period"].iloc[i]))
    ordered = by_p.iloc[order]
    years, err = _elapsed_years(ordered["period"].tolist(), periods_per_year)
    if err is not None:
        return None, None, err
    disc_vec = np.power(1.0 + float(discount_rate), -years)
    u_rec, d_rec = dict(base), dict(base)
    for t in present:
        vals = ordered[t.target_id].to_numpy(dtype=float)
        if t.conservation_role == "min_state":
            u_val = d_val = float(np.min(vals))
        elif t.kind == "event_metric":
            u_val = d_val = float(np.mean(vals))
        else:
            u_val = float(np.sum(vals))
            basis_toks = set(t.cost_basis.strip().lower().split("_")) if t.cost_basis else set()
            already = "discounted" in basis_toks
            use_d = (t.kind in ("cost_flow", "health_flow")) and not already and discount_rate != 0.0
            d_val = float(np.dot(vals, disc_vec)) if use_d else u_val
        u_rec[t.target_id], d_rec[t.target_id] = u_val, d_val
    return u_rec, d_rec, None


def _validate_scenario_grid(scen_df, expected_scenarios):
    viols = []
    present_sc = sorted(str(s) for s in scen_df["scenario"].unique())
    if expected_scenarios:
        missing_sc = sorted(set(str(s) for s in expected_scenarios) - set(present_sc))
        if missing_sc:
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:missing", f"missing scenarios {missing_sc}"))
    gcols = [c for c in ("draw_id", "seed", "period", "stratum") if c in scen_df.columns]
    ref_grid = None
    for sc in present_sc:
        sub = scen_df.loc[scen_df["scenario"] == sc]
        grid = sorted(tuple(r) for r in sub[gcols].itertuples(index=False, name=None))
        if len(set(grid)) != len(grid):
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"scenarios:{sc}", "duplicate grid rows"))
            break
        if ref_grid is None:
            ref_grid = grid
        elif grid != ref_grid:
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"scenarios:{sc}", "scenario grid mismatch vs baseline"))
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
            return None, None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:periods", err)]
        u_rows.append(u_r)
        d_rows.append(d_r)
    return pd.DataFrame(u_rows), pd.DataFrame(d_rows), []


def _is_benefit(target):
    if isinstance(target, str):
        from v3.schema import TargetSpec

        return bool(resolve_health_direction(TargetSpec(target, "health_flow")))
    return resolve_health_direction(target)


def _find_tagged(targets, tokens):
    for kind in ("health_flow", "observable"):
        for t in targets:
            if t.kind == kind and any(tok in t.target_id.lower() for tok in tokens):
                return t
    return None


def _mean_se(arr):
    mean_v = float(np.mean(arr))
    se_v = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return mean_v, se_v


def _check_daly_mort(disc_df, scens, baseline, mort_t, daly_t):
    """Verify mortality/DALY directional parity on the paired discounted draw-level CEA estimand."""
    if mort_t is None or daly_t is None or baseline not in scens:
        return []
    mort_id, daly_id = mort_t.target_id, daly_t.target_id
    m_ben, d_ben = resolve_health_direction(mort_t), resolve_health_direction(daly_t)
    if m_ben is None or d_ben is None:
        return []
    keys = ["draw_id"] + (["seed"] if "seed" in disc_df.columns else [])
    base = disc_df.loc[disc_df["scenario"] == baseline, [*keys, mort_id, daly_id]].set_index(keys)
    m_sgn, d_sgn = (-1.0 if m_ben else 1.0), (-1.0 if d_ben else 1.0)
    viols = []
    for sc in scens:
        if sc == baseline:
            continue
        sub = disc_df.loc[disc_df["scenario"] == sc, [*keys, mort_id, daly_id]].set_index(keys)
        aligned = sub.join(base, lsuffix="_s", rsuffix="_b", how="inner")
        if aligned.empty:
            continue
        dm, se_m = _mean_se(m_sgn * (aligned[f"{mort_id}_s"].to_numpy(dtype=float) - aligned[f"{mort_id}_b"].to_numpy(dtype=float)))
        dd, se_d = _mean_se(d_sgn * (aligned[f"{daly_id}_s"].to_numpy(dtype=float) - aligned[f"{daly_id}_b"].to_numpy(dtype=float)))
        if abs(dm) > max(1e-9, 2.0 * se_m) and abs(dd) > max(1e-9, 2.0 * se_d) and (dm * dd < 0.0):
            msg = f"mortality delta ({dm:.4g}) and DALY delta ({dd:.4g}) inverted vs {baseline}"
            viols.append(_fail(FailureCode.DALY_MORTALITY_SIGN_INVERSION, f"scenario:{sc}", msg, dd, 0.0))
    return viols


def _pick_cost_cols(targets, avail):
    cols, label, _ = select_cea_cost_cols(targets, avail)
    return cols, label


def _pick_health_t(targets, avail):
    health_ts = [t for t in targets if t.kind == "health_flow" and t.target_id in avail]
    if not health_ts:
        return None
    for t in health_ts:
        if "qaly" in t.target_id.lower() or "daly" in t.target_id.lower():
            return t
    return health_ts[0]


def _cea_unavailable(reason, baseline, discount_rate, mort_id, daly_id):
    return {
        "available": False, "reason": reason,
        "baseline_scenario": baseline, "discount_rate": float(discount_rate),
        "frontier": [], "mortality_target": mort_id, "daly_target": daly_id,
    }


def _cea_summary(disc_df, targets, baseline, discount_rate, mort_id, daly_id):
    avail = set(disc_df.columns)
    cost_cols, cost_label, cost_v = select_cea_cost_cols(targets, avail)
    if cost_v:
        return _cea_unavailable("ambiguous_cost_targets", baseline, discount_rate, mort_id, daly_id), cost_v
    health_t = _pick_health_t(targets, avail)
    if not cost_cols or health_t is None:
        return _cea_unavailable("missing cost_flow or health_flow target columns", baseline, discount_rate, mort_id, daly_id), []
    higher = resolve_health_direction(health_t)
    if higher is None:
        msg = f"ambiguous health_flow direction for {health_t.target_id!r}; declare health_direction='benefit'|'burden'"
        return _cea_unavailable("ambiguous_health_direction", baseline, discount_rate, mort_id, daly_id), [
            _fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"cea:health_direction:{health_t.target_id}", msg)
        ]
    scens = sorted(str(s) for s in disc_df["scenario"].unique())
    if baseline not in scens:
        return _cea_unavailable(f"baseline scenario {baseline!r} missing", baseline, discount_rate, mort_id, daly_id), [
            _fail(FailureCode.SCHEMA_VALIDATION_ERROR, "cea:baseline", f"baseline {baseline!r} missing from scenarios")
        ]
    means = disc_df.groupby("scenario", sort=True)[list(dict.fromkeys([*cost_cols, health_t.target_id]))].mean()
    base_h = float(means.loc[baseline, health_t.target_id])
    costs = [float(sum(means.loc[s, c] for c in cost_cols)) for s in scens]
    effects = [float(means.loc[s, health_t.target_id]) if higher else float(base_h - means.loc[s, health_t.target_id]) for s in scens]
    frontier = efficiency_frontier(scens, costs, effects)
    return {
        "available": True, "baseline_scenario": baseline, "cost_target": cost_label,
        "health_target": health_t.target_id,
        "health_direction": "higher_is_better" if higher else "burden_averted_vs_baseline",
        "discount_rate": float(discount_rate), "frontier": frontier,
        "frontier_strategies": [r["strategy"] for r in frontier if r["status"] == "frontier"],
        "mortality_target": mort_id, "daly_target": daly_id,
    }, []


def _target_quantiles(undisc_df, present, cols_out):
    rows = []
    scens = sorted(str(s) for s in undisc_df["scenario"].unique())
    for scen in scens:
        sub = undisc_df.loc[undisc_df["scenario"] == scen]
        for t in present:
            vals = sub[t.target_id].to_numpy(dtype=float)
            rows.append({
                "scenario": scen, "target_id": t.target_id, "point": float(np.median(vals)),
                "ci_low": float(np.quantile(vals, 0.025)), "ci_high": float(np.quantile(vals, 0.975)),
                "units_or_kind": t.kind,
            })
    return pd.DataFrame(rows, columns=cols_out), scens


def _preflight_scenarios(scen_df, manifest, expected_scenarios):
    if not isinstance(scen_df, pd.DataFrame) or scen_df.empty:
        return [], "empty", [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios", "empty scenario DataFrame")]
    missing = sorted({"scenario", "draw_id", "period"} - set(scen_df.columns))
    if missing:
        return [], "missing cols", [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios", f"missing columns {missing}")]
    grid_v = _validate_scenario_grid(scen_df, expected_scenarios)
    if grid_v:
        return [], "grid_invalid", grid_v
    req_t = [t.target_id for t in manifest.targets if t.kind in ("cost_flow", "health_flow")]
    miss_t = [tid for tid in req_t if tid not in scen_df.columns]
    if miss_t:
        return [], "missing targets", [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:targets", f"missing {miss_t}")]
    present = [t for t in manifest.targets if t.target_id in scen_df.columns]
    viols = _check_finite_cols(scen_df, [t.target_id for t in present], "scenarios")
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
    if isinstance(scen_df, pd.DataFrame) and not scen_df.empty and origin is not None:
        scen_df, orig_v = filter_scenarios_after_origin(scen_df, origin)
        if orig_v or scen_df is None:
            return pd.DataFrame(columns=cols_out), {"available": False, "reason": "origin_filter", "frontier": []}, orig_v
    present, reason, viols = _preflight_scenarios(scen_df, manifest, expected_scenarios)
    if viols:
        return pd.DataFrame(columns=cols_out), {"available": False, "reason": reason, "frontier": []}, viols
    undisc_df, disc_df, col_v = _collapse_horizon(scen_df, present, discount_rate, periods_per_year)
    if col_v or undisc_df is None or disc_df is None:
        return pd.DataFrame(columns=cols_out), {"available": False, "reason": "period_error", "frontier": []}, col_v
    summary_df, scens = _target_quantiles(undisc_df, present, cols_out)
    mort_t, daly_t = _find_tagged(present, _MORT_TOK), _find_tagged(present, _DALY_TOK)
    mort_id, daly_id = (mort_t.target_id if mort_t else None), (daly_t.target_id if daly_t else None)
    viols.extend(_check_daly_mort(disc_df, scens, baseline_scenario, mort_t, daly_t))
    cea, cea_v = _cea_summary(disc_df, present, baseline_scenario, discount_rate, mort_id, daly_id)
    return summary_df, cea, viols + cea_v
