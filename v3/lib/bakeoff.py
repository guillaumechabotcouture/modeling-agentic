"""Zone-B domain-free Multi-Hypothesis Rolling OOS Bake-Off, Residual & PPC Diagnostics, and Stacking.

Speaks native v5 contracts (`v3.host_scoring.score_predictions`, `PolicyThresholds`,
standardized `pred_df`/`obs_df` DataFrames) so builders can compare competing mechanistic
hypotheses rapidly on strictly pre-origin rolling OOS data before committing to full MCMC.

Imports only Layer-0/1 modules (`v3.error_codes`, `v3.host_data`, `v3.host_scoring`) plus
stdlib/numpy/scipy/pandas. Zero Zone-A AST impact, zero domain literals.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from v3.error_codes import FailureCode, PolicyThresholds
from v3.host_data import parse_period_key
from v3.host_scoring import (
    _collapse_unstratified_pred,
    _obs_lookup,
    _origin_anchors,
    _paired_ratio,
    _persistence_ratio,
    _persistence_totals,
    score_predictions,
)

__all__ = [
    "autonomous_ppc_diagnostics",
    "prior_posterior_contraction",
    "residual_diagnostics",
    "rolling_bakeoff",
    "stacking_weights",
]

_INVALID_SCORE_CODES = frozenset({
    FailureCode.SCHEMA_VALIDATION_ERROR,
    FailureCode.NONFINITE_OUTPUT,
})


def _pkey_sort(val: Any) -> tuple[Any, ...]:
    kind, key = parse_period_key(val)
    return (kind, key[1] if kind.startswith("iso:") else key)


def _empirical_crps_1d(samples: np.ndarray, obs: float) -> float:
    m = samples.size
    if m == 0:
        return float("nan")
    term1 = float(np.mean(np.abs(samples - obs)))
    if m == 1:
        return term1
    xs = np.sort(samples)
    xs_c = xs - xs[0]
    coeff = 2.0 * np.arange(m, dtype=float) - float(m - 1)
    return max(0.0, term1 - float(np.dot(coeff, xs_c)) / float(m * m))


def _cross_expected_abs_diff(u: np.ndarray, v: np.ndarray) -> float:
    """Exact O((m+n) log n) computation of E|U - V| centered to avoid catastrophic cancellation."""
    u_a = np.asarray(u, dtype=float).ravel()
    v_s = np.sort(np.asarray(v, dtype=float).ravel())
    m, n = u_a.size, v_s.size
    if m == 0 or n == 0:
        return float("nan")
    # Center both arrays by v_s[0] before prefix sums to prevent large-offset cancellation
    shift = float(v_s[0])
    u_c = u_a - shift
    v_c = v_s - shift
    cs = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    np.cumsum(v_c, out=cs[1:])
    idx = np.searchsorted(v_c, u_c, side="right")
    left = idx * u_c - cs[idx]
    right = (cs[n] - cs[idx]) - (n - idx) * u_c
    return max(0.0, float(np.sum(left + right) / float(m * n)))


def _collapse_if_unstratified(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    target_cols: Sequence[str],
    period_col: str,
) -> pd.DataFrame:
    if "stratum" not in pred_df.columns or "stratum" in obs_df.columns:
        return pred_df
    grp_cols = [c for c in ("scenario", "draw_id", "seed", period_col) if c in pred_df.columns]
    if not grp_cols:
        grp_cols = [period_col]
    return pred_df.groupby(grp_cols, sort=False, as_index=False)[list(target_cols)].sum()


def _series_structural_stats(
    values: np.ndarray,
    *,
    lags: Sequence[int],
    zero_tol: float = 1e-9,
) -> dict[str, float]:
    y = np.asarray(values, dtype=float).ravel()
    n = y.size
    if n == 0 or not np.all(np.isfinite(y)):
        out = {"zero_fraction": float("nan"), "longest_zero_run": float("nan"), "peak_to_mean": float("nan")}
        for lag in lags:
            out[f"acf_lag_{int(lag)}"] = float("nan")
        return out
    is_zero = np.abs(y) <= zero_tol
    zero_frac = float(np.mean(is_zero))
    longest = 0
    cur = 0
    for z in is_zero:
        if z:
            cur += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    mean_abs = float(np.mean(np.abs(y)))
    peak_ratio = float(np.max(y) / mean_abs) if mean_abs > zero_tol else 0.0
    out = {
        "zero_fraction": zero_frac,
        "longest_zero_run": float(longest),
        "peak_to_mean": peak_ratio,
    }
    yl = np.log1p(np.maximum(y, 0.0)) if float(np.min(y)) >= 0.0 else y
    yc = yl - float(np.mean(yl))
    denom = float(np.dot(yc, yc))
    for lag_raw in lags:
        lag = int(lag_raw)
        key = f"acf_lag_{lag}"
        if lag <= 0 or lag >= n or denom <= 1e-18:
            out[key] = float("nan")
        else:
            out[key] = float(np.dot(yc[:-lag], yc[lag:]) / denom)
    return out


def autonomous_ppc_diagnostics(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    target_cols: Sequence[str],
    *,
    period_col: str = "period",
    lags: Sequence[int] = (1, 2, 4),
    zero_tol: float = 1e-9,
) -> dict[str, Any]:
    """Compare observed vs trajectory-level predictive structural summaries (ACF, zeros, peaks)."""
    norm_pred = _collapse_if_unstratified(pred_df, obs_df, target_cols, period_col)
    has_stratum = ("stratum" in obs_df.columns) and ("stratum" in norm_pred.columns)
    traj_cols = [c for c in ("scenario", "draw_id", "seed") if c in norm_pred.columns]
    results: dict[str, dict[str, Any]] = {}
    n_outside = 0
    n_checked = 0

    strata = sorted(obs_df["stratum"].dropna().unique().tolist()) if has_stratum else [None]
    for col in target_cols:
        if col not in obs_df.columns or col not in norm_pred.columns:
            continue
        for st in strata:
            obs_sub = obs_df if st is None else obs_df.loc[obs_df["stratum"] == st]
            obs_sub = obs_sub.dropna(subset=[col]).copy()
            if len(obs_sub) < 3:
                continue
            obs_sub["_pk"] = obs_sub[period_col].map(_pkey_sort)
            obs_sub = obs_sub.sort_values("_pk")
            obs_periods = obs_sub[period_col].tolist()
            obs_vals = obs_sub[col].to_numpy(dtype=float)

            pred_sub = norm_pred if st is None else norm_pred.loc[norm_pred["stratum"] == st]
            pred_sub = pred_sub.loc[pred_sub[period_col].isin(obs_periods)].copy()
            if pred_sub.empty:
                continue
            pred_sub["_pk"] = pred_sub[period_col].map(_pkey_sort)

            obs_stats = _series_structural_stats(obs_vals, lags=lags, zero_tol=zero_tol)
            sim_stats_list: list[dict[str, float]] = []
            if traj_cols:
                for _, grp in pred_sub.groupby(traj_cols, sort=False):
                    g_ord = grp.sort_values("_pk")
                    if len(g_ord) == len(obs_periods):
                        sim_stats_list.append(
                            _series_structural_stats(g_ord[col].to_numpy(dtype=float), lags=lags, zero_tol=zero_tol)
                        )
            else:
                g_ord = pred_sub.sort_values("_pk")
                if len(g_ord) == len(obs_periods):
                    sim_stats_list.append(
                        _series_structural_stats(g_ord[col].to_numpy(dtype=float), lags=lags, zero_tol=zero_tol)
                    )
            if not sim_stats_list:
                continue

            entry: dict[str, Any] = {"n_trajectories": len(sim_stats_list), "metrics": {}}
            for m_key, o_val in obs_stats.items():
                s_vals = np.asarray([d[m_key] for d in sim_stats_list], dtype=float)
                s_fin = s_vals[np.isfinite(s_vals)]
                if not math.isfinite(o_val) or s_fin.size == 0:
                    continue
                q05, q50, q95 = (float(x) for x in np.quantile(s_fin, [0.05, 0.50, 0.95]))
                in_90 = bool(q05 - 1e-12 <= o_val <= q95 + 1e-12)
                n_checked += 1
                if not in_90:
                    n_outside += 1
                entry["metrics"][m_key] = {
                    "obs": round(o_val, 4),
                    "pred_q05": round(q05, 4),
                    "pred_q50": round(q50, 4),
                    "pred_q95": round(q95, 4),
                    "obs_in_90pi": in_90,
                }
            label = f"{col}:{st}" if st is not None else str(col)
            results[label] = entry

    return {
        "n_metrics_checked": int(n_checked),
        "n_outside_90pi": int(n_outside),
        "series": results,
    }


def residual_diagnostics(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    target_cols: Sequence[str],
    *,
    period_col: str = "period",
    top_k: int = 10,
) -> dict[str, Any]:
    """Build per-(target, stratum, period) residual table and per-stratum calibration metrics."""
    norm_pred = _collapse_if_unstratified(pred_df, obs_df, target_cols, period_col)
    has_stratum = ("stratum" in obs_df.columns) and ("stratum" in norm_pred.columns)
    keys = [period_col, "stratum"] if has_stratum else [period_col]
    pred_groups = {(k if isinstance(k, tuple) else (k,)): g for k, g in norm_pred.groupby(keys, sort=False)}

    rows: list[dict[str, Any]] = []
    p_vals = obs_df[period_col].tolist()
    s_vals = obs_df["stratum"].tolist() if has_stratum else [None] * len(obs_df)
    for col in target_cols:
        if col not in obs_df.columns or col not in norm_pred.columns:
            continue
        for pv, sv, raw_y in zip(p_vals, s_vals, obs_df[col].tolist()):
            if pd.isna(raw_y) or isinstance(raw_y, (bool, np.bool_)):
                continue
            y = float(raw_y)
            if not math.isfinite(y):
                continue
            key = (pv, sv) if has_stratum else (pv,)
            grp = pred_groups.get(key)
            if grp is None or grp.empty:
                continue
            s = grp[col].to_numpy(dtype=float)
            s = s[np.isfinite(s)]
            if s.size == 0:
                continue
            q025, q50, q975 = (float(x) for x in np.quantile(s, [0.025, 0.50, 0.975]))
            sd = float(np.std(s, ddof=1)) if s.size > 1 else 0.0
            abs_err = abs(q50 - y)
            width = max(0.0, q975 - q025)
            z_res = (y - q50) / max(sd, width / 3.92, 1e-9)
            rows.append({
                "target": str(col),
                "stratum": str(sv) if has_stratum else "__all__",
                "period": pv,
                "obs": y,
                "pred_q025": q025,
                "pred_q50": q50,
                "pred_q975": q975,
                "abs_err": abs_err,
                "signed_err": q50 - y,
                "z_resid": z_res,
                "in_95pi": float(q025 <= y <= q975),
                "interval_width": width,
                "crps": _empirical_crps_1d(s, y),
            })

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return {
            "table": res_df,
            "worst_residuals": [],
            "by_group": {},
            "sharpness_ratio": None,
            "bias_ratio": None,
        }

    by_group: dict[str, dict[str, float | int | None]] = {}
    for (tgt, st), g in res_df.groupby(["target", "stratum"], sort=True):
        obs_sum = float(np.sum(np.abs(g["obs"])))
        obs_mean = float(np.mean(np.abs(g["obs"])))
        label = f"{tgt}:{st}" if has_stratum else str(tgt)
        by_group[label] = {
            "n_rows": int(len(g)),
            "wape": round(float(np.sum(g["abs_err"]) / obs_sum), 4) if obs_sum > 1e-12 else None,
            "mean_crps": round(float(np.mean(g["crps"])), 4),
            "coverage_95": round(float(np.mean(g["in_95pi"])), 4),
            "sharpness_ratio": round(float(np.mean(g["interval_width"]) / obs_mean), 4) if obs_mean > 1e-12 else None,
            "bias_ratio": round(float(np.sum(g["signed_err"]) / obs_sum), 4) if obs_sum > 1e-12 else None,
            "max_abs_z": round(float(np.max(np.abs(g["z_resid"]))), 2),
        }

    tot_obs = float(np.sum(np.abs(res_df["obs"])))
    mean_obs = float(np.mean(np.abs(res_df["obs"])))
    sharpness = float(np.mean(res_df["interval_width"]) / mean_obs) if mean_obs > 1e-12 else None
    bias = float(np.sum(res_df["signed_err"]) / tot_obs) if tot_obs > 1e-12 else None

    worst_df = res_df.assign(_rank_z=res_df["z_resid"].abs()).sort_values(
        ["_rank_z", "crps"], ascending=[False, False]
    ).head(max(1, int(top_k)))
    worst_records = [
        {
            "target": str(r["target"]),
            "stratum": str(r["stratum"]),
            "period": r["period"],
            "obs": round(float(r["obs"]), 3),
            "pred_q50": round(float(r["pred_q50"]), 3),
            "pred_95pi": [round(float(r["pred_q025"]), 3), round(float(r["pred_q975"]), 3)],
            "z_resid": round(float(r["z_resid"]), 2),
            "crps": round(float(r["crps"]), 3),
        }
        for _, r in worst_df.iterrows()
    ]
    return {
        "table": res_df,
        "worst_residuals": worst_records,
        "by_group": by_group,
        "sharpness_ratio": round(sharpness, 4) if sharpness is not None else None,
        "bias_ratio": round(bias, 4) if bias is not None else None,
    }


def _paired_persistence_ratio_host(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    target_cols: Sequence[str],
    *,
    period_col: str = "period",
    origin_obs_df: pd.DataFrame | None = None,
    origin: Any = None,
) -> float | None:
    """Compute host-exact pooled model WAPE / carry-forward persistence WAPE over comparable cells."""
    if not isinstance(pred_df, pd.DataFrame) or pred_df.empty or not isinstance(obs_df, pd.DataFrame) or obs_df.empty:
        return None
    if period_col not in pred_df.columns or period_col not in obs_df.columns:
        return None
    if "stratum" in obs_df.columns and "stratum" not in pred_df.columns:
        return None
    norm_pred = _collapse_unstratified_pred(pred_df, obs_df, target_cols, period_col)
    has_s = ("stratum" in norm_pred.columns) and ("stratum" in obs_df.columns)
    keys = [period_col, "stratum"] if has_s else [period_col]
    pred_groups = {(k if isinstance(k, tuple) else (k,)): g for k, g in norm_pred.groupby(keys, sort=False)}
    tot_pe, tot_po, tot_me = 0.0, 0.0, 0.0
    req_anc = (origin_obs_df is not None) or (origin is not None)
    for col in target_cols:
        if col not in obs_df.columns or col not in norm_pred.columns:
            continue
        obs_map, obs_v = _obs_lookup(obs_df, keys, col, "rolling")
        if obs_v and not obs_map:
            continue
        pers_rows: list[tuple[Any, Any, float, float]] = []
        for k, y in obs_map.items():
            grp = pred_groups.get(k)
            if grp is None or grp.empty:
                continue
            s = grp[col].to_numpy(dtype=float)
            if not np.isfinite(s).all():
                return None
            pers_rows.append((k[0], k[1] if has_s else None, y, abs(float(np.median(s)) - y)))
        if not pers_rows:
            continue
        anc, anc_v = _origin_anchors(origin_obs_df, obs_df, keys, col, origin) if origin_obs_df is not None else (None, [])
        if anc_v:
            continue
        pe, po, me = _persistence_totals(pers_rows, anc, require_anchor=req_anc)
        if _persistence_ratio(pe, po) is None:
            continue
        tot_pe += pe
        tot_po += po
        tot_me += me
    pooled_p = _persistence_ratio(tot_pe, tot_po)
    pooled_m = _paired_ratio(tot_me, tot_po) if pooled_p is not None else None
    if pooled_p is None or pooled_p <= 0.0 or pooled_m is None or not math.isfinite(pooled_m):
        return None
    ratio = float(pooled_m / pooled_p)
    return ratio if math.isfinite(ratio) else None


def prior_posterior_contraction(
    prior_draws: Mapping[str, np.ndarray],
    post_draws: Mapping[str, np.ndarray],
    *,
    weak_contraction_thresh: float = 0.85,
) -> dict[str, Any]:
    """Quantify parameter identifiability via posterior-to-prior SD contraction and mean shift."""
    common = sorted(set(prior_draws.keys()) & set(post_draws.keys()))
    per_param: dict[str, dict[str, Any]] = {}
    prior_dominated: list[str] = []

    for name in common:
        pr = np.asarray(prior_draws[name], dtype=float).ravel()
        po = np.asarray(post_draws[name], dtype=float).ravel()
        pr = pr[np.isfinite(pr)]
        po = po[np.isfinite(po)]
        if pr.size < 2 or po.size < 2:
            continue
        pr_m, pr_sd = float(np.mean(pr)), float(np.std(pr, ddof=1))
        po_m, po_sd = float(np.mean(po)), float(np.std(po, ddof=1))
        sd_ratio = po_sd / max(pr_sd, 1e-12)
        z_shift = abs(po_m - pr_m) / max(pr_sd, 1e-12)
        flagged = bool(sd_ratio >= float(weak_contraction_thresh) and z_shift < 0.5)
        if flagged:
            prior_dominated.append(name)
        per_param[name] = {
            "prior_mean": round(pr_m, 5),
            "prior_sd": round(pr_sd, 5),
            "post_mean": round(po_m, 5),
            "post_sd": round(po_sd, 5),
            "sd_ratio": round(sd_ratio, 4),
            "z_shift": round(z_shift, 3),
            "prior_dominated": flagged,
        }

    return {
        "n_params": len(per_param),
        "n_prior_dominated": len(prior_dominated),
        "prior_dominated_params": prior_dominated,
        "per_param": per_param,
    }


def rolling_bakeoff(
    candidates: Mapping[str, pd.DataFrame],
    obs_df: pd.DataFrame,
    *,
    target_cols: Sequence[str],
    period_col: str = "period",
    policy: PolicyThresholds | None = None,
    acf_lags: Sequence[int] = (1,),
    top_k_residuals: int = 6,
    origin_obs_df: pd.DataFrame | None = None,
    origin: Any = None,
) -> dict[str, Any]:
    """Run a head-to-head rolling OOS bake-off across competing hypotheses.

    Invalid/incomplete forecasts (host SCHEMA_VALIDATION_ERROR or NONFINITE_OUTPUT) are
    flagged and ranked strictly below valid candidates; if no candidate is valid, winner is None.
    Ranking uses full-precision (mean_crps, equal_group_wape).
    Pass `origin_obs_df` (observations strictly <= rolling origin) to evaluate carry-forward
    persistence from the true origin value matching host scoring.
    """
    if not candidates:
        raise ValueError("rolling_bakeoff requires at least one candidate")
    pol = policy if policy is not None else PolicyThresholds()
    entries: dict[str, dict[str, Any]] = {}
    raw_keys: dict[str, tuple[int, float, float]] = {}

    for cid, pred_df in candidates.items():
        cid_s = str(cid)
        rep = score_predictions(
            pred_df,
            obs_df,
            split="rolling",
            target_cols=target_cols,
            policy=pol,
            period_col=period_col,
            independent_oos=True,
            origin_obs_df=origin_obs_df,
            origin=origin,
        )
        hard_viols = [v for v in rep.violations if v.code in _INVALID_SCORE_CODES]
        is_valid = (
            len(hard_viols) == 0
            and rep.n_rows > 0
            and rep.mean_crps is not None
            and math.isfinite(float(rep.mean_crps))
        )
        if is_valid:
            res = residual_diagnostics(pred_df, obs_df, target_cols, period_col=period_col, top_k=top_k_residuals)
            ppc = autonomous_ppc_diagnostics(pred_df, obs_df, target_cols, period_col=period_col, lags=acf_lags)
        else:
            res = {"table": pd.DataFrame(), "worst_residuals": [], "by_group": {}, "sharpness_ratio": None, "bias_ratio": None}
            ppc = {"n_metrics_checked": 0, "n_outside_90pi": 0, "series": {}}

        flags: list[str] = []
        if not is_valid:
            codes = sorted({v.code.value for v in hard_viols}) or ["EMPTY_SCORE"]
            flags.append(f"INVALID_FORECAST({','.join(codes)})")
        if rep.beats_persistence is False:
            flags.append("LOSES_TO_PERSISTENCE")
        if rep.coverage_95 is not None and rep.coverage_95 < 0.70:
            flags.append("UNDERCOVERED_95PI")
        if res["sharpness_ratio"] is not None and res["sharpness_ratio"] > 3.0:
            flags.append("WIDE_TAILS")
        if ppc["n_metrics_checked"] > 0 and ppc["n_outside_90pi"] > 0:
            flags.append(f"PPC_STRUCT_MISS({ppc['n_outside_90pi']}/{ppc['n_metrics_checked']})")

        paired_pr = (
            _paired_persistence_ratio_host(
                pred_df, obs_df, target_cols, period_col=period_col, origin_obs_df=origin_obs_df, origin=origin
            )
            if is_valid
            else None
        )
        pers_ratio = round(paired_pr, 4) if paired_pr is not None else None

        crps_raw = float(rep.mean_crps) if (rep.mean_crps is not None and math.isfinite(float(rep.mean_crps))) else float("inf")
        eqw_raw = float(rep.equal_group_wape) if (rep.equal_group_wape is not None and math.isfinite(float(rep.equal_group_wape))) else float("inf")
        raw_keys[cid_s] = (0 if is_valid else 1, crps_raw, eqw_raw)

        entries[cid_s] = {
            "candidate_id": cid_s,
            "valid": bool(is_valid),
            "n_rows": int(rep.n_rows),
            "mean_crps": round(crps_raw, 4) if math.isfinite(crps_raw) else None,
            "pooled_wape": round(float(rep.pooled_wape), 4) if (rep.pooled_wape is not None and math.isfinite(float(rep.pooled_wape))) else None,
            "equal_group_wape": round(eqw_raw, 4) if math.isfinite(eqw_raw) else None,
            "persistence_wape": round(float(rep.pooled_persistence_wape), 4) if (rep.pooled_persistence_wape is not None and math.isfinite(float(rep.pooled_persistence_wape))) else None,
            "persistence_ratio": pers_ratio,
            "beats_persistence": rep.beats_persistence,
            "coverage_95": round(float(rep.coverage_95), 4) if rep.coverage_95 is not None else None,
            "sharpness_ratio": res["sharpness_ratio"],
            "bias_ratio": res["bias_ratio"],
            "flags": flags,
            "by_group": res["by_group"],
            "worst_residuals": res["worst_residuals"],
            "autonomous_ppc": ppc,
            "score_report": rep.to_dict(),
        }

    ranking = sorted(entries.keys(), key=lambda c: (raw_keys[c], c))
    winner = ranking[0] if (ranking and entries[ranking[0]]["valid"]) else None

    lines = [
        "| Rank | Candidate | Mean CRPS | Equal-Grp WAPE | Pooled WAPE | Pers Ratio | 95% Cov | Sharpness | Flags |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rk, cid in enumerate(ranking, start=1):
        e = entries[cid]

        def _fmt(v: Any, spec: str = ".3f") -> str:
            return f"{v:{spec}}" if isinstance(v, (int, float)) and math.isfinite(v) else "-"

        pr_str = f"{_fmt(e['persistence_ratio'], '.2f')}x" if e["persistence_ratio"] is not None else "-"
        lines.append(
            f"| {rk} | `{cid}` | {_fmt(e['mean_crps'], '.2f')} | {_fmt(e['equal_group_wape'])} "
            f"| {_fmt(e['pooled_wape'])} | {pr_str} "
            f"| {_fmt(e['coverage_95'], '.2f')} | {_fmt(e['sharpness_ratio'], '.2f')} "
            f"| {', '.join(e['flags']) if e['flags'] else 'OK'} |"
        )

    return {
        "winner": winner,
        "ranking": ranking,
        "candidates": entries,
        "report_md": "\n".join(lines),
    }


def _validate_stacking_inputs(
    candidates: Mapping[str, pd.DataFrame],
    obs_df: pd.DataFrame,
    target_cols: Sequence[str],
    period_col: str,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    if not isinstance(obs_df, pd.DataFrame) or obs_df.empty:
        raise ValueError("obs_df must be a non-empty DataFrame")
    if period_col not in obs_df.columns:
        raise ValueError(f"obs_df missing period column {period_col!r}")
    obs_has_s = "stratum" in obs_df.columns
    keys = [period_col, "stratum"] if obs_has_s else [period_col]
    if obs_df.duplicated(subset=keys).any():
        raise ValueError(f"obs_df contains duplicate observation keys on {keys}")

    norm_preds: dict[str, pd.DataFrame] = {}
    for cid, df in candidates.items():
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError(f"Candidate {cid!r} predictions must be a non-empty DataFrame")
        if period_col not in df.columns:
            raise ValueError(f"Candidate {cid!r} missing period column {period_col!r}")
        if obs_has_s and "stratum" not in df.columns:
            raise ValueError(f"Candidate {cid!r} missing required 'stratum' column matching obs_df")
        if "scenario" in df.columns and "scenario" not in obs_df.columns:
            if int(df["scenario"].nunique(dropna=False)) > 1:
                raise ValueError(f"Candidate {cid!r} contains multiple scenarios; filter to baseline before stacking")
        pred_key_cols = [c for c in ("scenario", "draw_id", "seed", period_col, "stratum") if c in df.columns]
        if pred_key_cols and df.duplicated(subset=pred_key_cols).any():
            raise ValueError(f"Candidate {cid!r} contains duplicate prediction rows on {pred_key_cols}")
        norm_preds[str(cid)] = _collapse_if_unstratified(df, obs_df, target_cols, period_col)
    return norm_preds, keys


def _round_simplex(weights: np.ndarray, *, lo: float = 0.0, decimals: int = 6) -> np.ndarray:
    """Round simplex weights to `decimals` while preserving sum==1.0 and w >= lo."""
    k = weights.size
    unit = 10**decimals
    lo_int = int(math.ceil(lo * unit - 1e-12))
    if lo_int * k > unit:
        raise ValueError(f"min_weight={lo} infeasible for {k} candidates")
    scaled = np.maximum(weights * unit, float(lo_int))
    floored = np.floor(scaled).astype(int)
    floored = np.maximum(floored, lo_int)
    rem = unit - int(np.sum(floored))
    if rem > 0:
        frac = scaled - floored
        order = np.argsort(-frac, kind="mergesort")
        for idx in order[:rem]:
            floored[idx] += 1
    elif rem < 0:
        frac = scaled - floored
        order = np.argsort(frac, kind="mergesort")
        need = -rem
        for idx in order:
            take = min(need, int(floored[idx] - lo_int))
            if take > 0:
                floored[idx] -= take
                need -= take
            if need == 0:
                break
    return floored.astype(float) / float(unit)


def stacking_weights(
    candidates: Mapping[str, pd.DataFrame],
    obs_df: pd.DataFrame,
    *,
    target_cols: Sequence[str],
    period_col: str = "period",
    min_weight: float = 0.0,
) -> dict[str, Any]:
    """Compute exact convex CRPS-optimal stacking weights on rolling OOS predictions.

    Uses the energy-distance identity for mixture empirical CRPS:
      CRPS(sum_k w_k F_k, y) = sum_k w_k E|X_k - y| - 0.5 sum_{j,k} w_j w_k E|X_j - X_k|
    normalized per target strictly over scored intersection cells (falling back to prediction
    scale for all-zero targets so the QP stays well-conditioned).

    Returns both full `weights` (exact sum 1.0) and `active_weights` (strictly positive subset
    renormalized to 1.0 for direct drop-in into `ManifestV2.active_hypotheses`).
    """
    cids = [str(c) for c in candidates.keys()]
    k_n = len(cids)
    if k_n == 0:
        raise ValueError("stacking_weights requires at least one candidate")
    lo = float(min_weight)
    if not math.isfinite(lo) or lo < 0.0 or lo > (1.0 / float(k_n)) + 1e-12:
        raise ValueError(f"min_weight must lie in [0, 1/{k_n}], got {min_weight}")
    lo = min(lo, 1.0 / float(k_n))

    norm_preds, keys = _validate_stacking_inputs(candidates, obs_df, target_cols, period_col)
    if k_n == 1:
        return {
            "weights": {cids[0]: 1.0},
            "active_weights": {cids[0]: 1.0},
            "stacked_norm_crps": None,
            "best_single_norm_crps": None,
            "crps_gain_pct": 0.0,
        }

    grouped = {
        cid: {(k if isinstance(k, tuple) else (k,)): g for k, g in df.groupby(keys, sort=False)}
        for cid, df in norm_preds.items()
    }

    # First collect strictly matched scored cells per target so normalization uses ONLY scored cells
    per_target_cells: list[tuple[str, list[tuple[float, list[np.ndarray]]]]] = []
    obs_p_vals = obs_df[period_col].tolist()
    obs_s_vals = obs_df["stratum"].tolist() if ("stratum" in obs_df.columns) else [None] * len(obs_df)
    has_s_obs = "stratum" in obs_df.columns
    for col in target_cols:
        if col not in obs_df.columns:
            continue
        cells: list[tuple[float, list[np.ndarray]]] = []
        for pv, sv, raw_y in zip(obs_p_vals, obs_s_vals, obs_df[col].tolist()):
            if pd.isna(raw_y) or isinstance(raw_y, (bool, np.bool_)):
                continue
            y = float(raw_y)
            if not math.isfinite(y):
                continue
            cell_key = (pv, sv) if has_s_obs else (pv,)
            s_list: list[np.ndarray] = []
            ok_cell = True
            for cid in cids:
                grp = grouped[cid].get(cell_key)
                if grp is None or col not in grp.columns:
                    ok_cell = False
                    break
                arr = grp[col].to_numpy(dtype=float)
                arr = arr[np.isfinite(arr)]
                if arr.size == 0:
                    ok_cell = False
                    break
                s_list.append(arr)
            if ok_cell:
                cells.append((y, s_list))
        if cells:
            per_target_cells.append((str(col), cells))

    n_cells = sum(len(cells) for _, cells in per_target_cells)
    if n_cells == 0:
        w_unif = _round_simplex(np.full(k_n, 1.0 / float(k_n), dtype=float), lo=lo)
        w_map = {cids[i]: float(w_unif[i]) for i in range(k_n)}
        return {
            "weights": w_map,
            "active_weights": {k: v for k, v in w_map.items() if v > 0.0},
            "stacked_norm_crps": None,
            "best_single_norm_crps": None,
            "crps_gain_pct": 0.0,
            "n_cells": 0,
        }

    a_acc = np.zeros(k_n, dtype=float)
    g_acc = np.zeros((k_n, k_n), dtype=float)
    for _, cells in per_target_cells:
        obs_mean_abs = float(np.mean([abs(y) for y, _ in cells]))
        if obs_mean_abs > 1e-12:
            scale_t = obs_mean_abs
        else:
            # All-zero target: fall back to pooled forecast magnitude so QP stays well-conditioned
            pred_abs = [float(np.mean(np.abs(s))) for _, s_list in cells for s in s_list]
            scale_t = max(float(np.mean(pred_abs)) if pred_abs else 1.0, 1.0)
        for y, s_list in cells:
            for j in range(k_n):
                a_acc[j] += float(np.mean(np.abs(s_list[j] - y))) / scale_t
                for m in range(j, k_n):
                    val = _cross_expected_abs_diff(s_list[j], s_list[m]) / scale_t
                    g_acc[j, m] += val
                    if m != j:
                        g_acc[m, j] += val

    a = a_acc / float(n_cells)
    G = g_acc / float(n_cells)
    single_scores = a - 0.5 * np.diag(G)
    best_single = float(np.min(single_scores))

    def _obj(w: np.ndarray) -> float:
        return float(np.dot(a, w) - 0.5 * float(w @ G @ w))

    def _jac(w: np.ndarray) -> np.ndarray:
        return a - (G @ w)

    w0 = np.full(k_n, 1.0 / float(k_n), dtype=float)
    opt = minimize(
        _obj,
        w0,
        jac=_jac,
        method="SLSQP",
        bounds=[(lo, 1.0)] * k_n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k_n)}],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    w_opt = np.clip(opt.x if opt.success and np.all(np.isfinite(opt.x)) else w0, lo, 1.0)
    w_sum = float(np.sum(w_opt))
    w_opt = (w_opt / w_sum) if w_sum > 0.0 else w0
    stacked_score = _obj(w_opt)
    if stacked_score > best_single + 1e-9 and lo == 0.0:
        best_i = int(np.argmin(single_scores))
        w_opt = np.zeros(k_n, dtype=float)
        w_opt[best_i] = 1.0
        stacked_score = best_single

    w_round = _round_simplex(w_opt, lo=lo, decimals=6)
    stacked_round = _obj(w_round)
    gain_pct = 100.0 * (best_single - stacked_round) / max(best_single, 1e-12)
    w_map = {cids[i]: float(w_round[i]) for i in range(k_n)}
    active_idx = [i for i in range(k_n) if w_round[i] > 1e-4]
    if active_idx:
        act_raw = np.array([w_opt[i] for i in active_idx], dtype=float)
        act_raw /= float(np.sum(act_raw))
        act_r = _round_simplex(act_raw, lo=0.0, decimals=6)
        active_map = {cids[active_idx[j]]: float(act_r[j]) for j in range(len(active_idx)) if act_r[j] > 0.0}
    else:
        best_i = int(np.argmin(single_scores))
        active_map = {cids[best_i]: 1.0}

    return {
        "weights": w_map,
        "active_weights": active_map,
        "single_norm_crps": {cids[i]: round(float(single_scores[i]), 6) for i in range(k_n)},
        "stacked_norm_crps": round(float(stacked_round), 6),
        "best_single_norm_crps": round(float(best_single), 6),
        "crps_gain_pct": round(float(gain_pct), 3),
        "n_cells": int(n_cells),
    }
