"""Zone-B pure deterministic helpers for Stage-1 splitting, stratum filtering, and horizon/spec assembly.

Zero domain literals. Layer-1 module importing only stdlib/pandas and Layer-0 SchemaError.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from v3.host_data import parse_period_key
from v3.schema import SchemaError

__all__ = [
    "build_stage1_docs",
    "compute_split_counts",
    "filter_holdout_strata",
    "partition_obs_frames",
    "prepare_stage1_splits",
    "resolve_stage1_horizons",
]


def _opt_pos_int(raw: Any, label: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise SchemaError(f"{label} must be a positive integer, got {raw!r}")
    return int(raw)


def compute_split_counts(n_total: int, hold_opt: int | None, roll_opt: int | None) -> tuple[int, int]:
    """Compute chronological holdout and rolling period counts with fail-closed bounds."""
    h_opt, r_opt = _opt_pos_int(hold_opt, "holdout_periods"), _opt_pos_int(roll_opt, "rolling_periods")
    n_hold = h_opt if h_opt is not None else max(1, min(math.ceil(0.2 * n_total), n_total - 4))
    if not (1 <= n_hold <= n_total - 4):
        raise SchemaError(f"holdout_periods={n_hold} out of valid range [1, {n_total - 4}] for N={n_total}")
    rem = n_total - n_hold
    n_roll = r_opt if r_opt is not None else max(1, min(math.ceil(0.2 * rem), rem - 3))
    if not (1 <= n_roll <= rem - 3):
        raise SchemaError(f"rolling_periods={n_roll} out of valid range [1, {rem - 3}] for N-n_hold={rem}")
    return n_hold, n_roll


def partition_obs_frames(
    obs_df: pd.DataFrame,
    row_cmps: Sequence[Any],
    ordered_cmps: Sequence[Any],
    n_train: int,
    n_roll: int,
) -> dict[str, pd.DataFrame]:
    """Deterministically sort and partition observations into train, rolling, holdout, and visible frames."""
    t_s = set(ordered_cmps[:n_train])
    r_s = set(ordered_cmps[n_train : n_train + n_roll])
    sets = {"train": t_s, "rolling": r_s, "holdout": set(ordered_cmps[n_train + n_roll :]), "visible": t_s | r_s}
    has_s = "stratum" in obs_df.columns
    idx = sorted(range(len(obs_df)), key=lambda i: (row_cmps[i], str(obs_df["stratum"].iloc[i]) if has_s else ""))
    odf = obs_df.iloc[idx].reset_index(drop=True)
    oc = [row_cmps[i] for i in idx]
    return {k: odf.loc[[c in s for c in oc]].copy() for k, s in sets.items()}


def filter_holdout_strata(frames: dict[str, pd.DataFrame]) -> tuple[list[str], int]:
    """Drop holdout-only unseen strata absent from visible pre-holdout observations; fail closed if empty or period lost."""
    hold_df, vis_df = frames["holdout"], frames["visible"]
    if "stratum" not in hold_df.columns or "stratum" not in vis_df.columns:
        return [], 0
    vis_s = {str(x).strip() for x in vis_df["stratum"].tolist()}
    strata = [str(x).strip() for x in hold_df["stratum"].tolist()]
    mask = [s in vis_s for s in strata]
    if all(mask):
        return [], 0
    dropped = sorted({s for s, keep in zip(strata, mask) if not keep})
    kept = hold_df.loc[mask].copy()
    if kept.empty:
        raise SchemaError(f"Holdout split has no strata present in pre-holdout observations: {dropped}")
    before_p = set(hold_df["period"].tolist())
    after_p = set(kept["period"].tolist())
    if after_p != before_p:
        lost = sorted(str(p) for p in (before_p - after_p))
        raise SchemaError(f"Holdout stratum filtering dropped entire holdout period(s) {lost} (unseen strata: {dropped})")
    frames["holdout"] = kept
    return dropped, int(len(hold_df) - len(kept))


def _min_horizon_span(origin: Any, last_period: Any, n_periods: int) -> int:
    if isinstance(origin, int) and not isinstance(origin, bool) and isinstance(last_period, int) and not isinstance(last_period, bool):
        return max(n_periods, int(last_period) - int(origin))
    k1, v1 = parse_period_key(origin)
    k2, v2 = parse_period_key(last_period)
    if k1 == k2 == "iso:year":
        return max(n_periods, int(v2[1][0]) - int(v1[1][0]))
    if k1 == k2 == "iso:month":
        return max(n_periods, (int(v2[1][0]) - int(v1[1][0])) * 12 + (int(v2[1][1]) - int(v1[1][1])))
    return n_periods


def resolve_stage1_horizons(
    n_roll: int,
    n_hold: int,
    prop: Mapping[str, Any],
    *,
    roll_span: int | None = None,
    hold_span: int | None = None,
) -> tuple[int, int]:
    """Resolve Stage-2a probe horizon and holdout/policy horizon against actual elapsed spans."""
    min_roll = max(n_roll, roll_span or n_roll)
    min_hold = max(n_hold, hold_span or n_hold)
    p_hor, pol_hor = prop.get("probe_horizon"), prop.get("policy_horizon")
    if p_hor is not None and p_hor < min_roll:
        raise SchemaError(f"probe_horizon ({p_hor}) must be >= rolling span ({min_roll})")
    if pol_hor is not None and pol_hor < min_hold:
        raise SchemaError(f"policy_horizon ({pol_hor}) must be >= holdout span ({min_hold})")
    return (p_hor if p_hor is not None else min_roll), (pol_hor if pol_hor is not None else min_hold)


def prepare_stage1_splits(
    obs_df: pd.DataFrame,
    row_cmps: Sequence[Any],
    ord_cmps: Sequence[Any],
    p_map: Mapping[Any, Any],
    prop: Mapping[str, Any],
    *,
    holdout_periods: int | None = None,
    rolling_periods: int | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], Any, dict[str, Any]]:
    """Compute chronological splits, drop holdout-only unseen strata, and resolve horizons + receipt metadata."""
    n_hold, n_roll = compute_split_counts(
        len(ord_cmps),
        holdout_periods if holdout_periods is not None else prop["holdout_periods"],
        rolling_periods if rolling_periods is not None else prop["rolling_periods"],
    )
    n_train = len(ord_cmps) - n_hold - n_roll
    frames = partition_obs_frames(obs_df, row_cmps, ord_cmps, n_train, n_roll)
    dropped_strata, dropped_rows = filter_holdout_strata(frames)
    origin = p_map[ord_cmps[n_train - 1]]
    h_cmp = ord_cmps[n_train + n_roll - 1]
    holdout_origin = p_map[h_cmp]
    roll_span = _min_horizon_span(origin, holdout_origin, n_roll)
    hold_span = _min_horizon_span(holdout_origin, p_map[ord_cmps[-1]], n_hold)
    horizon, holdout_horizon = resolve_stage1_horizons(n_roll, n_hold, prop, roll_span=roll_span, hold_span=hold_span)
    split = {
        "origin": origin,
        "horizon": horizon,
        "holdout_origin": holdout_origin,
        "holdout_horizon": holdout_horizon,
    }
    meta = {
        "n_total_periods": len(ord_cmps),
        "n_train_periods": n_train,
        "n_rolling_periods": n_roll,
        "n_holdout_periods": n_hold,
        "driver_mode": prop["driver_mode"],
        "dropped_holdout_only_strata": dropped_strata,
        "dropped_holdout_only_rows": dropped_rows,
    }
    return frames, split, h_cmp, meta


def build_stage1_docs(
    prop: Mapping[str, Any],
    targets: Sequence[str],
    split: Mapping[str, Any],
    vault_csv: Path,
    driver_names: Sequence[str],
    sources_doc: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble sanitized Stage-1 proposal and verified v5_spec document."""
    opt = {
        k: (list(v) if k == "allowed_realized_drivers" else v)
        for k in ("active_scenario", "allowed_realized_drivers", "policy_information_cutoff")
        if (v := prop[k]) is not None
    }
    if prop["probe_levers"]:
        opt["probe_levers"] = [([lid, uc] if uc is not None else lid) for lid, uc in prop["probe_levers"]]
    common: dict[str, Any] = {
        "origin": split["origin"],
        "horizon": int(split["horizon"]),
        "holdout_origin": split["holdout_origin"],
        "baseline_scenario": prop["baseline_scenario"],
        "driver_mode": prop["driver_mode"],
        **{k: list(prop[k]) for k in ("scenarios", "claim_ids", "policy_claim_ids")},
        **{k: float(prop[k]) for k in ("discount_rate", "periods_per_year")},
        **opt,
    }
    spec: dict[str, Any] = {
        "obs_train_csv": "obs_train.csv",
        "obs_rolling_csv": "obs_rolling.csv",
        "obs_holdout_csv": str(vault_csv),
        "holdout_horizon": int(split["holdout_horizon"]),
        "scored_targets": list(targets),
        **common,
    }
    if driver_names:
        spec["driver_csvs"] = {name: f"drivers/{name}.csv" for name in sorted(driver_names)}
    return {"sources": sources_doc, "sanitized_proposal": {"targets": list(targets), **common}, "spec": spec}
