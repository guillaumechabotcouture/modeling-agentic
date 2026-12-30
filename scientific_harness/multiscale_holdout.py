"""Domain-agnostic Multi-Scale Holdout X-Ray (kills scalar composite-score blindness).

Always evaluates aggregate totals, medians, 80%/90% predictive intervals, Weighted Interval Score (WIS),
zero-run / lull-duration summaries, and unfitted marginal checks alongside per-source log scores.

Zero domain literals.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def weighted_interval_score(obs: float, samples: np.ndarray, alphas: tuple[float, ...] = (0.20, 0.10)) -> float:
    """Proper scoring rule (Bracher et al. 2021) for predictive count distributions."""
    s = np.asarray(samples, dtype=np.float64).ravel()
    if len(s) == 0 or not np.all(np.isfinite(s)) or not np.isfinite(obs):
        raise ValueError("obs and samples must be non-empty and finite")
    med = float(np.median(s))
    score = 0.5 * abs(float(obs) - med)
    for a in alphas:
        lo = float(np.quantile(s, a / 2.0))
        hi = float(np.quantile(s, 1.0 - a / 2.0))
        is_a = (hi - lo) + (2.0 / a) * max(lo - float(obs), 0.0) + (2.0 / a) * max(float(obs) - hi, 0.0)
        score += 0.5 * a * is_a
    return float(score / (len(alphas) + 0.5))


def zero_run_lengths(series_1d: np.ndarray) -> list[int]:
    """Return lengths of all consecutive zero runs in a nonnegative discrete count series."""
    arr = np.asarray(series_1d, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)) or bool(np.any(arr < 0.0)):
        raise ValueError("series_1d must be a non-empty 1D array of finite nonnegative counts")
    runs: list[int] = []
    cur = 0
    for v in arr:
        if float(v) == 0.0:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
                cur = 0
    if cur > 0:
        runs.append(cur)
    return runs


def evaluate_multiscale_holdout(
    fold_name: str,
    obs_total_series: np.ndarray,
    sim_total_series: np.ndarray,
    per_source_neg_lpd: dict[str, float],
    unfitted_marginals: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Produce a full multi-scale X-ray on one held-out fold.

    Args:
      obs_total_series: shape (H,) observed aggregate counts per period.
      sim_total_series: shape (S, H) predictive simulated aggregate counts across S draws/replicates.
      per_source_neg_lpd: dict mapping source channel name -> held-out negative log predictive density.
      unfitted_marginals: optional dict of held-out marginal checks (e.g., age shares, subgroup gaps).
    """
    obs_t = np.asarray(obs_total_series, dtype=np.float64)
    sim_t = np.asarray(sim_total_series, dtype=np.float64)
    if obs_t.ndim != 1 or len(obs_t) == 0:
        raise ValueError(f"obs_total_series must be non-empty 1D, got shape {obs_t.shape}")
    if sim_t.ndim != 2 or sim_t.shape[0] == 0 or sim_t.shape[1] != len(obs_t):
        raise ValueError(f"sim_total_series must have shape (S>=1, H={len(obs_t)}), got {sim_t.shape}")
    if not (np.all(np.isfinite(obs_t)) and np.all(np.isfinite(sim_t))):
        raise ValueError("obs_total_series and sim_total_series must be finite")
    if bool(np.any(obs_t < 0.0)) or bool(np.any(sim_t < 0.0)):
        raise ValueError("Count series must be nonnegative")

    obs_sum = float(np.sum(obs_t))
    sim_sums = np.sum(sim_t, axis=1)
    med = float(np.median(sim_sums))
    mean = float(np.mean(sim_sums))
    pi80 = [float(np.quantile(sim_sums, 0.10)), float(np.quantile(sim_sums, 0.90))]
    pi90 = [float(np.quantile(sim_sums, 0.05)), float(np.quantile(sim_sums, 0.95))]
    wis = weighted_interval_score(obs_sum, sim_sums)

    obs_runs = zero_run_lengths(obs_t)
    obs_max_run = int(max(obs_runs, default=0))
    sim_max_runs = [max(zero_run_lengths(sim_t[i]), default=0) for i in range(len(sim_t))]
    run_q10, run_q50, run_q90 = [float(np.quantile(sim_max_runs, q)) for q in (0.10, 0.50, 0.90)]
    severe_median_miss = bool(
        (obs_sum > 0.0 and (med / obs_sum < 0.25 or med / obs_sum > 3.0))
        or (obs_sum == 0.0 and med >= 3.0)
    )
    lull_miss = bool(len(obs_t) >= 4 and (obs_max_run < run_q10 or obs_max_run > run_q90))

    return {
        "fold": fold_name,
        "per_source_neg_lpd": {k: round(float(v), 2) for k, v in per_source_neg_lpd.items()},
        "composite_neg_lpd": round(float(sum(per_source_neg_lpd.values())), 2),
        "aggregate_counts": {
            "obs_total": round(obs_sum, 1),
            "pred_median": round(med, 1),
            "pred_mean": round(mean, 1),
            "pred_pi80": [round(pi80[0], 1), round(pi80[1], 1)],
            "pred_pi90": [round(pi90[0], 1), round(pi90[1], 1)],
            "obs_in_pi80": bool(pi80[0] <= obs_sum <= pi80[1]),
            "obs_in_pi90": bool(pi90[0] <= obs_sum <= pi90[1]),
            "wis_total": round(wis, 2),
            "p_zero_total_pct": round(100.0 * float(np.mean(sim_sums == 0.0)), 1),
        },
        "lull_diagnostics": {
            "obs_max_zero_run": obs_max_run,
            "pred_max_zero_run_q10_50_90": [round(run_q10, 1), round(run_q50, 1), round(run_q90, 1)],
        },
        "unfitted_marginals": unfitted_marginals or {},
        "red_flags": {
            "severe_median_miss": severe_median_miss,
            "outside_pi80": not bool(pi80[0] <= obs_sum <= pi80[1]),
            "lull_miss": lull_miss,
        },
    }
