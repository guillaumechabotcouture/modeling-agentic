"""Disease-agnostic cost-effectiveness, paired PSA, fiscal feasibility, and price-surface primitives.

Provides exact, transparent NumPy implementations for Stage 2b policy evaluation:
  - efficiency_frontier: exact strict + extended (weak) dominance frontier and incremental ICERs
  - paired_psa_summary:  paired CEAC, CEAF, EVPI (>= 0), quadrant probabilities, and incremental 95% UIs
  - budget_feasible_strategies: median peak-spend screen + joint chance-constrained annual budget caps
  - price_threshold_1d:  exact break-even unit price at each WTP (and optional peak-year budget cap)
  - optimal_strategy_grid_2d: bivariate optimal-strategy map over two competing unit prices
  - do_no_harm_frontier: unrestricted + Do-No-Harm non-inferiority frontier screening
  - budget_cap_affordability_grid: chance-constrained affordability & per-cap unit price ceilings
  - risk_gradient_policy_curve: 1D risk-gradient policy sweep with per-level Do-No-Harm & switch cutoffs
  - strategy_phase_map_2d: 2D decision-space phase map with compact boundary transition extraction
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from decimal import Decimal
from typing import Any, Sequence

import numpy as np


def efficiency_frontier(
    names: Sequence[str],
    costs: Sequence[float] | np.ndarray,
    effects: Sequence[float] | np.ndarray,
    *,
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Compute exact strict + extended (weak) dominance efficiency frontier.

    Assumes higher `effects` (e.g., QALYs gained or DALYs averted) and lower `costs` are preferred.
    Returns one row per strategy sorted by ascending cost with `status` in
    {"frontier", "strictly_dominated", "extendedly_dominated"}, `comparator`, `inc_cost`,
    `inc_effect`, and `icer` (None when dominated or baseline).
    """
    n = len(names)
    if len(costs) != n or len(effects) != n or n == 0:
        raise ValueError("names, costs, and effects must be non-empty sequences of equal length")
    c = np.asarray(costs, dtype=float)
    e = np.asarray(effects, dtype=float)
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(e))):
        raise ValueError("costs and effects must all be finite")
    if len(set(str(nm) for nm in names)) != n:
        raise ValueError("strategy names must be unique")

    # Sort by ascending cost, breaking ties by descending effect (best effect first at equal cost)
    order = sorted(range(n), key=lambda i: (c[i], -e[i]))

    # Step 1: Remove strictly dominated strategies (strictly worse on at least one of cost/effect;
    # identical (cost, effect) ties are preserved as tied frontier strategies rather than strictly dominated)
    strict_dom: dict[int, str] = {}
    survivors: list[int] = []
    best_eff = -float("inf")
    best_cost = float("inf")
    best_name = ""
    for i in order:
        is_exact_tie = bool(survivors) and abs(c[i] - best_cost) <= tol and abs(e[i] - best_eff) <= tol
        if survivors and (e[i] <= best_eff + tol) and not is_exact_tie:
            strict_dom[i] = best_name
        else:
            survivors.append(i)
            if not is_exact_tie:
                best_eff = float(e[i])
                best_cost = float(c[i])
                best_name = str(names[i])

    # Step 2: Lower convex hull in (effect, cost) space removes extendedly (weakly) dominated strategies,
    # grouping exact (cost, effect) ties onto a single vertex so tied frontier arms never dominate each other.
    groups: list[list[int]] = []
    for idx in survivors:
        if groups and abs(c[idx] - c[groups[-1][0]]) <= tol and abs(e[idx] - e[groups[-1][0]]) <= tol:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    hull_groups: list[list[int]] = []
    ext_dom: set[int] = set()
    for grp in groups:
        idx = grp[0]
        while len(hull_groups) >= 2:
            a, b = hull_groups[-2][0], hull_groups[-1][0]
            # Slope(a -> b) >= Slope(b -> idx) means b is extendedly dominated by convex combo of a and idx
            slope_ab = (c[b] - c[a]) / max(e[b] - e[a], tol)
            slope_bi = (c[idx] - c[b]) / max(e[idx] - e[b], tol)
            if slope_ab >= slope_bi - tol:
                ext_dom.update(hull_groups.pop())
            else:
                break
        hull_groups.append(grp)

    hull_pos: dict[int, int] = {}
    for pos, grp in enumerate(hull_groups):
        for idx in grp:
            hull_pos[idx] = pos
    rows: list[dict[str, Any]] = []
    for i in order:
        rec: dict[str, Any] = {
            "strategy": str(names[i]),
            "cost": float(c[i]),
            "effect": float(e[i]),
        }
        if i in strict_dom:
            rec.update({
                "status": "strictly_dominated",
                "dominated_by": strict_dom[i],
                "comparator": None,
                "inc_cost": None,
                "inc_effect": None,
                "icer": None,
            })
        elif i in ext_dom:
            rec.update({
                "status": "extendedly_dominated",
                "dominated_by": "convex_combination_on_frontier",
                "comparator": None,
                "inc_cost": None,
                "inc_effect": None,
                "icer": None,
            })
        else:
            pos = hull_pos[i]
            if pos == 0:
                rec.update({
                    "status": "frontier",
                    "dominated_by": None,
                    "comparator": None,
                    "inc_cost": 0.0,
                    "inc_effect": 0.0,
                    "icer": None,
                })
            else:
                prev = hull_groups[pos - 1][0]
                dc = float(c[i] - c[prev])
                de = float(e[i] - e[prev])
                rec.update({
                    "status": "frontier",
                    "dominated_by": None,
                    "comparator": str(names[prev]),
                    "inc_cost": dc,
                    "inc_effect": de,
                    "icer": float(dc / de) if de > tol else float("inf"),
                })
        rows.append(rec)
    return rows


def paired_psa_summary(
    names: Sequence[str],
    cost_draws: np.ndarray,
    effect_draws: np.ndarray,
    wtp_grid: Sequence[float] | np.ndarray,
    *,
    reference_index: int = 0,
    draw_weights: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute paired probabilistic sensitivity analysis outputs (CEAC, CEAF, EVPI, quadrants).

    Parameters
    ----------
    names : sequence of str, length S
        Unique strategy names.
    cost_draws : ndarray of shape (D, S)
        Paired finite total cost draws across D Monte Carlo iterations and S strategies.
    effect_draws : ndarray of shape (D, S)
        Paired finite total effectiveness draws (higher is better, e.g., QALYs or DALYs averted).
    wtp_grid : sequence of float, length W
        Non-empty finite willingness-to-pay thresholds (currency per unit effect).
    reference_index : int
        Index of baseline/reference strategy for incremental summaries and quadrant probabilities.
    draw_weights : optional sequence of float, length D
        Optional non-negative draw weights (default uniform 1/D) enabling exact weighted ensemble PSA.
    """
    C = np.asarray(cost_draws, dtype=float)
    E = np.asarray(effect_draws, dtype=float)
    wtp = np.asarray(wtp_grid, dtype=float)
    if C.ndim != 2 or E.shape != C.shape or C.shape[0] == 0 or C.shape[1] == 0:
        raise ValueError(f"cost_draws and effect_draws must be non-empty 2D of matching shape (D, S), got {C.shape} vs {E.shape}")
    if not (np.all(np.isfinite(C)) and np.all(np.isfinite(E))):
        raise ValueError("cost_draws and effect_draws must contain only finite values")
    if wtp.ndim != 1 or wtp.size == 0 or not np.all(np.isfinite(wtp)):
        raise ValueError("wtp_grid must be a non-empty 1D sequence of finite numbers")
    n_draws, n_strat = C.shape
    if len(names) != n_strat or len(set(str(nm) for nm in names)) != n_strat:
        raise ValueError("names must be unique and match second dimension of cost_draws")
    if not (0 <= reference_index < n_strat):
        raise ValueError("reference_index out of range")

    if draw_weights is None:
        dw = np.full(n_draws, 1.0 / n_draws, dtype=float)
    else:
        dw = np.asarray(draw_weights, dtype=float)
        if dw.shape != (n_draws,) or not np.all(np.isfinite(dw)) or np.any(dw < 0) or float(np.sum(dw)) <= 0.0:
            raise ValueError("draw_weights must be finite, non-negative, length D, with positive sum")
        dw = dw / float(np.sum(dw))

    def _wquantile(vals: np.ndarray, q: float) -> float:
        order = np.argsort(vals)
        cdf = np.cumsum(dw[order])
        idx = min(int(np.searchsorted(cdf, q)), vals.size - 1)
        return float(vals[order[idx]])

    mean_c = dw @ C
    mean_e = dw @ E
    frontier = efficiency_frontier(names, mean_c, mean_e)

    # Incremental distributions vs reference_index (preserving exact draw pairing)
    dC = C - C[:, [reference_index]]
    dE = E - E[:, [reference_index]]
    increments: dict[str, dict[str, Any]] = {}
    for j, nm in enumerate(names):
        dc_j = dC[:, j]
        de_j = dE[:, j]
        if j == reference_index:
            p_ne = p_se = p_nw = p_sw = 0.0
        else:
            p_ne = float(np.sum(dw[(de_j > 0) & (dc_j >= 0)]))
            p_se = float(np.sum(dw[(de_j > 0) & (dc_j < 0)]))
            p_nw = float(np.sum(dw[(de_j <= 0) & (dc_j >= 0)]))
            p_sw = float(np.sum(dw[(de_j <= 0) & (dc_j < 0)]))
        mean_dc = float(dw @ dc_j)
        mean_de = float(dw @ de_j)
        # Expected-value ratio (finite in NE/SE/SW; inf only in NW dominated)
        ev_icer: float | None
        if j == reference_index:
            ev_icer = None
        elif abs(mean_de) > 1e-12:
            if mean_de > 0:
                ev_icer = float(mean_dc / mean_de)
            elif mean_dc < 0:
                # SW quadrant (cheaper, less effective): finite savings-per-effect-lost ratio
                ev_icer = float(mean_dc / mean_de)
            else:
                ev_icer = float("inf")
        else:
            ev_icer = float("inf") if mean_dc >= 0 else float("-inf")
        # Conditional positive-effect draw ICER quantiles (avoiding misleading ratios across quadrants)
        pos_mask = de_j > 1e-12
        cond_icer_q = None
        if j != reference_index and int(np.sum(pos_mask)) >= 5:
            ratios = dc_j[pos_mask] / de_j[pos_mask]
            w_pos = dw[pos_mask]
            w_pos = w_pos / float(np.sum(w_pos))
            ord_r = np.argsort(ratios)
            cdf_r = np.cumsum(w_pos[ord_r])
            cond_icer_q = [
                float(ratios[ord_r[min(int(np.searchsorted(cdf_r, q)), ratios.size - 1)]])
                for q in (0.025, 0.5, 0.975)
            ]

        increments[str(nm)] = {
            "mean_inc_cost": mean_dc,
            "median_inc_cost": _wquantile(dc_j, 0.5),
            "inc_cost_95ui": [_wquantile(dc_j, 0.025), _wquantile(dc_j, 0.975)],
            "mean_inc_effect": mean_de,
            "median_inc_effect": _wquantile(de_j, 0.5),
            "inc_effect_95ui": [_wquantile(de_j, 0.025), _wquantile(de_j, 0.975)],
            "ev_icer_vs_ref": ev_icer,
            "conditional_pos_effect_icer_q025_q50_q975": cond_icer_q,
            "quadrants": {"NE": round(p_ne, 4), "SE_dominant": round(p_se, 4), "NW_dominated": round(p_nw, 4), "SW": round(p_sw, 4)},
        }

    # CEAC, CEAF, and EVPI across WTP grid
    ceac: list[dict[str, Any]] = []
    ceaf: list[dict[str, Any]] = []
    evpi: list[dict[str, Any]] = []
    for lam in wtp:
        nmb = float(lam) * E - C  # (D, S)
        # Optimal strategy per draw (ties go to first listed strategy)
        best_per_draw = np.argmax(nmb, axis=1)
        probs = {str(names[j]): float(np.sum(dw[best_per_draw == j])) for j in range(n_strat)}
        ceac.append({"wtp": float(lam), "p_optimal": probs})

        # Optimal expected-NMB strategy (CEAF)
        mean_nmb = dw @ nmb
        best_ev_idx = int(np.argmax(mean_nmb))
        max_mean_nmb = float(mean_nmb[best_ev_idx])
        ceaf.append({
            "wtp": float(lam),
            "optimal_strategy": str(names[best_ev_idx]),
            "p_optimal": probs[str(names[best_ev_idx])],
            "expected_nmb": max_mean_nmb,
        })

        # EVPI = E[max_s NMB_s] - max_s E[NMB_s] >= 0 (clamp tiny finite FP roundoff only)
        e_max_nmb = float(dw @ np.max(nmb, axis=1))
        diff = e_max_nmb - max_mean_nmb
        evpi_val = 0.0 if (diff < 0.0 and abs(diff) <= 1e-9 * max(1.0, abs(e_max_nmb))) else max(0.0, diff)
        evpi.append({"wtp": float(lam), "evpi": evpi_val})

    return {
        "n_draws": int(n_draws),
        "reference_strategy": str(names[reference_index]),
        "frontier": frontier,
        "increments_vs_ref": increments,
        "ceac": ceac,
        "ceaf": ceaf,
        "evpi": evpi,
    }


def _budget_cap_tol(cap_f: float) -> float:
    """Consistent relative IEEE-754 tolerance for budget-cap comparisons (e.g. (cap / p) * p)."""
    return 1e-9 * max(1.0, abs(float(cap_f)))


def budget_feasible_strategies(
    names: Sequence[str],
    annual_spend_draws: np.ndarray,
    nmb_draws: np.ndarray,
    annual_caps: Sequence[float],
    *,
    prob_threshold: float = 0.95,
) -> list[dict[str, Any]]:
    """Rank strategies under strict annual cash-flow budget caps.

    Parameters
    ----------
    names : sequence of str, length S
    annual_spend_draws : ndarray of shape (D, S, T)
        Undiscounted annual gross or net programme cash flows across D draws, S strategies, T years.
    nmb_draws : ndarray of shape (D, S)
        Net monetary benefit draws at the evaluation WTP threshold.
    annual_caps : sequence of float
        Budget caps to test.
    prob_threshold : float
        Minimum joint probability across draws of staying <= cap in EVERY year t in 1..T.
    """
    spend = np.asarray(annual_spend_draws, dtype=float)
    nmb = np.asarray(nmb_draws, dtype=float)
    if spend.ndim != 3 or spend.shape[0] == 0 or spend.shape[1] == 0 or spend.shape[2] == 0:
        raise ValueError(f"annual_spend_draws must be non-empty 3D (D, S, T), got {spend.shape}")
    if not (np.all(np.isfinite(spend)) and np.all(np.isfinite(nmb))):
        raise ValueError("annual_spend_draws and nmb_draws must contain only finite values")
    if not (0.0 <= float(prob_threshold) <= 1.0):
        raise ValueError(f"prob_threshold must be in [0, 1], got {prob_threshold}")
    D, S, _T = spend.shape
    if nmb.shape != (D, S) or len(names) != S or len(set(str(nm) for nm in names)) != S:
        raise ValueError("Dimension mismatch or duplicate names in budget_feasible_strategies")

    peak_per_draw = np.max(spend, axis=2)  # (D, S)
    median_peak = np.median(peak_per_draw, axis=0)
    mean_nmb = np.mean(nmb, axis=0)

    out: list[dict[str, Any]] = []
    for cap in annual_caps:
        cap_f = float(cap)
        cap_tol = _budget_cap_tol(cap_f)
        p_all_years_ok = np.mean(peak_per_draw <= cap_f + cap_tol, axis=0)  # (S,)
        median_ok = median_peak <= cap_f + cap_tol
        chance_ok = p_all_years_ok >= prob_threshold - 1e-12

        med_feas = [j for j in range(S) if median_ok[j]]
        ch_feas = [j for j in range(S) if chance_ok[j]]
        best_med = str(names[max(med_feas, key=lambda j: mean_nmb[j])]) if med_feas else None
        best_ch = str(names[max(ch_feas, key=lambda j: mean_nmb[j])]) if ch_feas else None

        out.append({
            "annual_cap": cap_f,
            "prob_threshold": float(prob_threshold),
            "best_median_feasible": best_med,
            "best_chance_constrained": best_ch,
            "per_strategy": {
                str(names[j]): {
                    "median_peak_spend": float(median_peak[j]),
                    "p_within_cap_all_years": round(float(p_all_years_ok[j]), 4),
                    "median_feasible": bool(median_ok[j]),
                    "chance_feasible": bool(chance_ok[j]),
                    "near_cliff": bool(0.0 <= float(p_all_years_ok[j]) <= 1.0 and abs(float(p_all_years_ok[j]) - float(prob_threshold)) <= 0.02 + 1e-12),
                    "expected_nmb": float(mean_nmb[j]),
                }
                for j in range(S)
            },
        })
    return out


def price_threshold_1d(
    inc_non_product_cost: float,
    inc_effect: float,
    inc_doses: float,
    wtp: float,
    *,
    peak_non_product_spend: float | None = None,
    peak_doses: float | None = None,
    annual_budget_cap: float | None = None,
) -> dict[str, Any]:
    """Compute exact unit price interval [floor, ceiling] where a strategy breaks even on NMB (and optional budget cap).

    Solves: inc_non_product_cost + price * inc_doses <= wtp * inc_effect
    and optionally: peak_non_product_spend + price * peak_doses <= annual_budget_cap.
    Explicitly handles infeasible fixed costs, unbounded prices, and reversed inequalities (`inc_doses < 0`).
    """
    margin = float(wtp * inc_effect - inc_non_product_cost)
    ce_lo, ce_hi = float("-inf"), float("inf")
    ce_feasible = True
    if abs(inc_doses) <= 1e-12:
        if margin < -1e-12:
            ce_feasible = False
    elif inc_doses > 0:
        ce_hi = margin / float(inc_doses)
    else:
        # Negative incremental doses flip the inequality: price >= margin / inc_doses (a price floor!)
        ce_lo = margin / float(inc_doses)

    b_lo, b_hi = float("-inf"), float("inf")
    budget_feasible = True
    budget_checked = annual_budget_cap is not None
    if budget_checked:
        base_spend = float(peak_non_product_spend or 0.0)
        cap_tol = _budget_cap_tol(float(annual_budget_cap))
        b_margin = float(annual_budget_cap) - base_spend
        if -cap_tol <= b_margin < 0.0:
            b_margin = 0.0
        pd = float(peak_doses or 0.0)
        if abs(pd) <= 1e-12:
            if b_margin < -cap_tol:
                budget_feasible = False
        elif pd > 0:
            b_hi = b_margin / pd
            if math.isfinite(b_hi) and abs(b_hi - round(b_hi, 9)) <= 1e-12 * max(1.0, abs(b_hi)):
                b_hi = float(round(b_hi, 9))
        else:
            b_lo = b_margin / pd

    joint_lo = max(ce_lo, b_lo)
    joint_hi = min(ce_hi, b_hi)
    joint_feasible = ce_feasible and budget_feasible and (joint_lo <= joint_hi + 1e-12)

    def _fin(v: float, ok: bool) -> float | None:
        return float(v) if (ok and math.isfinite(v)) else None

    return {
        "ce_feasible": ce_feasible,
        "ce_price_floor": _fin(ce_lo, ce_feasible),
        "ce_price_ceiling": _fin(ce_hi, ce_feasible),
        "budget_feasible": budget_feasible if budget_checked else None,
        "budget_price_floor": _fin(b_lo, budget_feasible) if budget_checked else None,
        "budget_price_ceiling": _fin(b_hi, budget_feasible) if budget_checked else None,
        "joint_feasible": joint_feasible,
        "joint_price_floor": _fin(joint_lo, joint_feasible),
        "joint_price_ceiling": _fin(joint_hi, joint_feasible),
    }


def annual_budget_price_ceiling(
    non_product_spend: Sequence[Sequence[float]] | np.ndarray,
    eligible_units: Sequence[Sequence[float]] | np.ndarray,
    annual_budget_cap: float,
    *,
    probability: float = 0.95,
) -> dict[str, float | bool | None]:
    """Solve a chance constraint for one nonnegative product price across all years.

    Inputs are paired (draw, year) matrices. A draw meets the cap only when every
    year satisfies spend + price * eligible_units <= annual_budget_cap.
    """
    spend = np.asarray(non_product_spend, dtype=float)
    units = np.asarray(eligible_units, dtype=float)
    if spend.ndim != 2 or not spend.size or units.shape != spend.shape:
        raise ValueError("spend and eligible units must be nonempty paired (draw, year) matrices")
    if not (np.isfinite(spend).all() and np.isfinite(units).all() and np.all(units >= 0)):
        raise ValueError("annual spend must be finite and eligible units must be finite and nonnegative")
    if not (math.isfinite(annual_budget_cap) and 0 < probability <= 1):
        raise ValueError("cap must be finite and probability must be in (0, 1]")
    cap_tol = _budget_cap_tol(annual_budget_cap)
    margins = annual_budget_cap - spend
    margins = np.where((margins < 0.0) & (margins >= -cap_tol), 0.0, margins)
    year_ceilings = np.where(margins >= -cap_tol, np.inf, -np.inf)
    np.divide(margins, units, out=year_ceilings, where=units > 0)
    draw_ceilings = year_ceilings.min(axis=1)
    required = math.ceil(Decimal(str(probability)) * len(draw_ceilings))
    index = len(draw_ceilings) - required
    ceiling = float(np.partition(draw_ceilings, index)[index])
    if math.isfinite(ceiling) and abs(ceiling - round(ceiling, 9)) <= 1e-12 * max(1.0, abs(ceiling)):
        ceiling = float(round(ceiling, 9))
    if -1e-12 <= ceiling < 0.0:
        ceiling = 0.0
    return {
        "feasible": ceiling >= 0,
        "unbounded": ceiling == math.inf,
        "price_ceiling": ceiling if 0 <= ceiling < math.inf else None,
    }


def optimal_strategy_grid_2d(
    names: Sequence[str],
    base_non_product_cost: Sequence[float] | np.ndarray,
    effect: Sequence[float] | np.ndarray,
    doses_product_a: Sequence[float] | np.ndarray,
    doses_product_b: Sequence[float] | np.ndarray,
    price_a_grid: Sequence[float] | np.ndarray,
    price_b_grid: Sequence[float] | np.ndarray,
    wtp: float,
) -> dict[str, Any]:
    """Evaluate highest-expected-NMB strategy across a 2D (price_a, price_b) negotiation surface."""
    c0 = np.asarray(base_non_product_cost, dtype=float)
    eff = np.asarray(effect, dtype=float)
    da = np.asarray(doses_product_a, dtype=float)
    db = np.asarray(doses_product_b, dtype=float)
    pa = np.asarray(price_a_grid, dtype=float)
    pb = np.asarray(price_b_grid, dtype=float)
    n_s = len(names)
    if not (len(c0) == len(eff) == len(da) == len(db) == n_s):
        raise ValueError("Strategy vectors must all match len(names)")

    # Broadcast shape: (len(pa), len(pb), n_s)
    total_cost = c0[None, None, :] + pa[:, None, None] * da[None, None, :] + pb[None, :, None] * db[None, None, :]
    nmb = float(wtp) * eff[None, None, :] - total_cost
    winner_idx = np.argmax(nmb, axis=2)  # (len(pa), len(pb))
    shares = {str(names[j]): round(float(np.mean(winner_idx == j)), 4) for j in range(n_s)}

    return {
        "wtp": float(wtp),
        "names": [str(nm) for nm in names],
        "price_a_grid": pa.tolist(),
        "price_b_grid": pb.tolist(),
        "winner_index": winner_idx,
        "winner_shares": shares,
    }


_HEALTH_FALLBACKS = ("qalys", "effect", "health", "dalys_averted", "qalys_gained")


def _coerce_arms(arms: Any, *, health_key: str | None = "qalys", cost_key: str = "cost", allow_fallback: bool = False) -> tuple[list[str], np.ndarray, np.ndarray, str | None]:
    src = list(arms.items()) if isinstance(arms, Mapping) else list(arms)
    raw = [(str(k), v) for k, v in src] if isinstance(arms, Mapping) else [
        (str(r[next(c for c in ("id", "strategy", "arm", "name") if c in r)]), r)
        for r in src if isinstance(r, Mapping) and any(c in r for c in ("id", "strategy", "arm", "name"))
    ]
    if not raw or len(raw) != len(src):
        raise ValueError("arms must be a non-empty mapping or sequence of arm dicts with id/strategy/arm/name")
    ids, costs, health, seen, flagged = [], [], [], set(), None
    for aid, rec in raw:
        hk = health_key if (isinstance(rec, Mapping) and health_key is not None and health_key in rec) else (next((k for k in _HEALTH_FALLBACKS if isinstance(rec, Mapping) and k in rec), None) if (health_key is None or allow_fallback) else None)
        if not isinstance(rec, Mapping) or aid in seen or cost_key not in rec or hk is None:
            raise ValueError(f"Invalid, duplicate, or incomplete arm {aid!r}")
        cv, hv = float(rec[cost_key]), float(rec[hk])
        if not (math.isfinite(cv) and math.isfinite(hv)):
            raise ValueError(f"Non-finite cost/health for arm {aid!r}")
        seen.add(aid)
        flagged = aid if (flagged is None and (rec.get("is_reference") or rec.get("is_baseline"))) else flagged
        ids.append(aid)
        costs.append(cv)
        health.append(hv)
    return ids, np.asarray(costs, dtype=float), np.asarray(health, dtype=float), flagged


def _dnh_partition(arms: Any, *, reference_id: str | None, health_key: str | None, cost_key: str, health_tolerance: float, higher_health_better: bool = True, enforce: bool = True, allow_fallback: bool = False, tol: float = 1e-12) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, int, list[int], list[str]]:
    ids, costs, raw_h, flagged = _coerce_arms(arms, health_key=health_key, cost_key=cost_key, allow_fallback=allow_fallback)
    ref_key = str(reference_id) if reference_id is not None else (flagged or ids[0])
    if enforce and ref_key not in ids:
        raise ValueError(f"reference_id {ref_key!r} not found in arms {ids}")
    ref_idx = ids.index(ref_key) if ref_key in ids else 0
    eff = (1.0 if higher_health_better else -1.0) * raw_h
    h_delta = eff - float(eff[ref_idx])
    elig_idx = [i for i in range(len(ids)) if (not enforce or h_delta[i] >= -health_tolerance - tol)]
    elig_set = {ids[i] for i in elig_idx}
    return ids, costs, raw_h, eff, h_delta, ids[ref_idx], ref_idx, elig_idx, [ids[i] for i in sorted(range(len(ids)), key=lambda i: (costs[i], ids[i])) if ids[i] not in elig_set]


def do_no_harm_frontier(
    arms: Any, *, reference_id: str | None = None, health_key: str = "qalys", cost_key: str = "cost",
    health_tolerance: float = 0.0, higher_health_better: bool = True, wtp: float | None = None, tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute unrestricted and Do-No-Harm efficiency frontiers excluding health-worsening arms."""
    h_tol = float(health_tolerance)
    if not (math.isfinite(h_tol) and h_tol >= 0.0) or (wtp is not None and not math.isfinite(float(wtp))):
        raise ValueError("health_tolerance must be finite >= 0 and wtp (if provided) must be finite")
    ids, costs, raw_h, eff, h_delta, ref_key, ref_idx, elig_idx, excluded = _dnh_partition(arms, reference_id=reference_id, health_key=health_key, cost_key=cost_key, health_tolerance=h_tol, higher_health_better=higher_health_better, allow_fallback=(health_key == "qalys"), tol=tol)
    elig_set, raw_by, d_by = {ids[i] for i in elig_idx}, dict(zip(ids, raw_h.tolist())), dict(zip(ids, h_delta.tolist()))
    enrich = lambda rows: [{**r, "health": raw_by[r["strategy"]], "health_delta_vs_ref": d_by[r["strategy"]], "do_no_harm_eligible": r["strategy"] in elig_set} for r in rows]
    unres_f = enrich(efficiency_frontier(ids, costs, eff, tol=tol))
    dnh_f = enrich(efficiency_frontier([ids[i] for i in elig_idx], costs[elig_idx], eff[elig_idx], tol=tol))
    unres_ids, dnh_ids = [r["strategy"] for r in unres_f if r["status"] == "frontier"], [r["strategy"] for r in dnh_f if r["status"] == "frontier"]
    rec = dnh_ids[0] if wtp is None else ids[max(elig_idx, key=lambda i: (float(float(wtp) * eff[i] - costs[i]), float(eff[i]), -float(costs[i]), -i))]
    return {"reference_id": ref_key, "reference_health": float(raw_h[ref_idx]), "reference_cost": float(costs[ref_idx]), "health_tolerance": h_tol, "unrestricted_frontier": unres_f, "do_no_harm_frontier": dnh_f, "excluded_harmful_ids": excluded, "recommended_do_no_harm": rec, "unrestricted_frontier_ids": unres_ids, "do_no_harm_frontier_ids": dnh_ids, "rules_diverge": unres_ids != dnh_ids}


def _coerce_draw_panels(draw_costs: Any, draw_health: Any, unit_volumes: Any, names: Sequence[str] | None) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None]:
    if isinstance(draw_costs, Mapping) != isinstance(draw_health, Mapping):
        raise ValueError("draw_costs and draw_health must both be mappings or both be arrays")
    if isinstance(draw_costs, Mapping):
        ck, hk = [str(k) for k in draw_costs], [str(k) for k in draw_health]
        arms = [str(k) for k in (names if names is not None else ck)]
        if not ck or set(ck) != set(hk) or len(arms) != len(ck) or set(arms) != set(ck):
            raise ValueError("draw_costs, draw_health, and names must share non-empty identical arm keys")
    else:
        ci, hi = np.asarray(draw_costs, dtype=float), np.asarray(draw_health, dtype=float)
        if ci.ndim not in (2, 3) or hi.ndim not in (2, 3) or ci.shape[:2] != hi.shape[:2] or 0 in ci.shape:
            raise ValueError(f"Expected cost/health shape (D, S[, T]), got {ci.shape} vs {hi.shape}")
        arms = [str(n) for n in names] if names is not None else [f"arm_{j}" for j in range(ci.shape[1])]
        if len(arms) != ci.shape[1] or len(set(arms)) != ci.shape[1]:
            raise ValueError("names must be unique and match number of arms")
        draw_costs, draw_health = {a: ci[:, j] for j, a in enumerate(arms)}, {a: hi[:, j] for j, a in enumerate(arms)}
        if unit_volumes is not None and not isinstance(unit_volumes, Mapping):
            va = np.asarray(unit_volumes, dtype=float)
            if not ((va.ndim == 1 and va.shape == (len(arms),)) or (va.ndim in (2, 3) and va.shape[1] == len(arms))):
                raise ValueError(f"unit_volumes shape {va.shape} incompatible with {len(arms)} arms")
            unit_volumes = {a: (va[j] if va.ndim == 1 else va[:, j]) for j, a in enumerate(arms)}
    c_list = [a[:, None] if a.ndim == 1 else a for a in (np.asarray(draw_costs[k], dtype=float) for k in arms)]
    h_list = [np.sum(a, axis=1) if a.ndim == 2 else a for a in (np.asarray(draw_health[k], dtype=float) for k in arms)]
    if any(c.ndim != 2 or h.ndim != 1 or c.shape[0] != h.shape[0] or 0 in c.shape for c, h in zip(c_list, h_list)) or len({c.shape for c in c_list}) != 1:
        raise ValueError("All arms must share identical non-empty (D, T) cost and matching health draw shapes")
    C, H = np.stack(c_list, axis=1), np.column_stack(h_list)
    if not (np.all(np.isfinite(C)) and np.all(np.isfinite(H))):
        raise ValueError("draw_costs and draw_health must contain only finite values")
    if unit_volumes is None:
        return arms, C, H, None
    D, _, T = C.shape
    if not isinstance(unit_volumes, Mapping) or any(str(k) not in arms for k in unit_volumes):
        raise ValueError("unit_volumes must be a mapping over known arm IDs or compatible array")
    v_list = [(np.full((D, T), float(va)) if va.ndim == 0 else (va[:, None] if va.ndim == 1 and va.shape == (D,) and T == 1 else (np.broadcast_to(va[None, :], (D, T)).copy() if va.ndim == 1 and va.shape == (T,) else va))) for va in (np.zeros((D, T), dtype=float) if k not in unit_volumes else np.asarray(unit_volumes[k], dtype=float) for k in arms)]
    if any(v.shape != (D, T) for v in v_list) or not (np.all(np.isfinite(V := np.stack(v_list, axis=1))) and np.all(V >= 0.0)):
        raise ValueError(f"unit_volumes must be finite, non-negative, and broadcast to ({D}, {T})")
    return arms, C, H, V


def budget_cap_affordability_grid(
    draw_costs: Any, draw_health: Any, *, budget_caps: Sequence[float] | np.ndarray, wtp: float,
    assurance: float = 0.95, unit_volumes: Any = None, price_grid: Sequence[float] | np.ndarray | None = None,
    reference_id: str | None = None, names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate chance-constrained annual budget affordability and exact per-cap unit price ceilings."""
    wtp_f, ass_f, caps = float(wtp), float(assurance), np.asarray(budget_caps, dtype=float)
    if not (math.isfinite(wtp_f) and math.isfinite(ass_f) and 0.0 < ass_f <= 1.0) or caps.ndim != 1 or caps.size == 0 or not np.all(np.isfinite(caps)):
        raise ValueError("wtp finite, assurance in (0, 1], and budget_caps non-empty finite 1D required")
    prices = np.asarray(price_grid, dtype=float) if price_grid is not None else None
    if prices is not None and (unit_volumes is None or prices.ndim != 1 or prices.size == 0 or not np.all(np.isfinite(prices))):
        raise ValueError("price_grid must be non-empty finite 1D and requires unit_volumes")
    arms, C, H, V = _coerce_draw_panels(draw_costs, draw_health, unit_volumes, names)
    D, S, T = C.shape
    ref_key = str(reference_id) if reference_id is not None else arms[0]
    if ref_key not in arms:
        raise ValueError(f"reference_id {ref_key!r} not found in arms {arms}")
    ref_idx, req = arms.index(ref_key), math.ceil(Decimal(str(ass_f)) * D)
    peak_c, tot_c, tot_v = np.max(C, axis=2), np.sum(C, axis=2), (np.sum(V, axis=2) if V is not None else None)
    mean_nmb = np.mean(wtp_f * H - tot_c, axis=0)
    uncon_best = arms[int(np.argmax(mean_nmb))]
    pair_price: list[tuple[float | None, float | None, bool, float]] = []
    for j in range(S if tot_v is not None else 0):
        dc0, dh, dv = float(np.mean(tot_c[:, j] - tot_c[:, ref_idx])), float(np.mean(H[:, j] - H[:, ref_idx])), float(np.mean(tot_v[:, j] - tot_v[:, ref_idx]))
        cn, ce = (None, None) if j == ref_idx else (price_threshold_1d(dc0, 0.0, dv, 0.0), price_threshold_1d(dc0, dh, dv, wtp_f))
        pair_price.append((None, None, True, 0.0) if cn is None else (cn["ce_price_ceiling"], ce["ce_price_ceiling"], bool(ce["ce_feasible"]), max(0.0, ce["ce_price_floor"] or 0.0)))

    def _screen(peaks: np.ndarray, nmbs: np.ndarray, cap_f: float) -> tuple[np.ndarray, np.ndarray, list[int], str]:
        cnt = np.sum(peaks <= cap_f + _budget_cap_tol(cap_f), axis=0)
        ok = cnt >= req
        f_idx = sorted([j for j in range(S) if ok[j]], key=lambda j: (-float(nmbs[j]), j))
        return cnt, ok, f_idx, (arms[f_idx[0]] if f_idx else "none_feasible")

    cap_rows: list[dict[str, Any]] = []
    for cap_f in caps.tolist():
        cnt, ok, f_idx, best_arm = _screen(peak_c, mean_nmb, cap_f)
        per_arm: dict[str, dict[str, Any]] = {}
        for j, aid in enumerate(arms):
            p_aff = float(cnt[j] / D)
            rec: dict[str, Any] = {
                "p_affordable": p_aff, "feasible": bool(ok[j]),
                "near_cliff": bool(0.0 <= p_aff <= 1.0 and abs(p_aff - ass_f) <= 0.02 + 1e-12),
                "expected_nmb": float(mean_nmb[j]), "mean_peak_cost": float(np.mean(peak_c[:, j])),
                "assurance_peak_cost": float(np.partition(peak_c[:, j], req - 1)[req - 1]),
            }
            if V is not None:
                b = annual_budget_price_ceiling(C[:, j, :], V[:, j, :], cap_f, probability=ass_f)
                cn_c, ce_c, ce_ok, ce_lo = pair_price[j]
                b_hi, ce_hi = (math.inf if b["unbounded"] else (b["price_ceiling"] if b["price_ceiling"] is not None else -math.inf)), (ce_c if ce_c is not None else math.inf)
                j_hi = min(b_hi, ce_hi)
                j_ok = bool(b["feasible"]) and ce_ok and (ce_lo <= j_hi + 1e-12) and (j_hi >= -1e-12)
                both_fin = math.isfinite(b_hi) and math.isfinite(ce_hi)
                bind = (
                    "infeasible" if not j_ok
                    else "unbounded" if not (math.isfinite(b_hi) or math.isfinite(ce_hi))
                    else "both" if (both_fin and abs(b_hi - ce_hi) <= 1e-9 * max(1.0, abs(b_hi), abs(ce_hi)))
                    else ("budget_cap" if b_hi < ce_hi else "cost_effectiveness")
                )
                rec.update({"budget_price_ceiling": b["price_ceiling"], "budget_price_feasible": bool(b["feasible"]), "budget_price_unbounded": bool(b["unbounded"]), "cost_neutral_price_ceiling": cn_c, "ce_price_ceiling": ce_c, "joint_price_ceiling": float(max(0.0, j_hi)) if (j_ok and math.isfinite(j_hi)) else None, "binding_constraint": bind})
            per_arm[aid] = rec
        row: dict[str, Any] = {"budget_cap": cap_f, "best_feasible_arm": best_arm, "feasible_arms": [arms[j] for j in f_idx], "cap_binds": best_arm != uncon_best, "per_arm": per_arm}
        if prices is not None and V is not None and tot_v is not None:
            pg_rows = []
            for pf in prices.tolist():
                p_nmb = np.mean(wtp_f * H - (tot_c + pf * tot_v), axis=0)
                p_cnt, p_ok, p_f, p_best = _screen(np.max(C + pf * V, axis=2), p_nmb, cap_f)
                pg_rows.append({"price": pf, "best_feasible_arm": p_best, "feasible_arms": [arms[j] for j in p_f], "per_arm": {arms[j]: {"p_affordable": float(p_cnt[j] / D), "feasible": bool(p_ok[j]), "expected_nmb": float(p_nmb[j])} for j in range(S)}})
            row.update({"price_grid_results": pg_rows, "max_grid_affordable_price": {aid: max((r["price"] for r in pg_rows if r["per_arm"][aid]["feasible"]), default=None) for aid in arms}})
        cap_rows.append(row)
    return {"arms": arms, "reference_id": ref_key, "wtp": wtp_f, "assurance": ass_f, "n_draws": int(D), "n_years": int(T), "unconstrained_best_arm": uncon_best, "caps": cap_rows}


def _interp_segment_switches(x0: float, x1: float, r0: dict[str, Any], r1: dict[str, Any], h_tol: float, tol: float) -> list[dict[str, Any]]:
    w0, w1 = r0["optimal_arm"], r1["optimal_arm"]
    e0, e1, n0, n1, h0, h1 = set(r0["eligible_arms"]), set(r1["eligible_arms"]), r0["nmb_by_arm"], r1["nmb_by_arm"], r0["h_delta_by_arm"], r1["h_delta_by_arm"]
    shared = [a for a in n0 if a in n1]
    if w0 not in shared or w1 not in shared:
        return [] if w0 == w1 else [{"threshold": float(x0 + 0.5 * (x1 - x0)), "from_strategy": w0, "to_strategy": w1, "interval": [x0, x1], "reason": "menu_change"}]

    elig_iv: dict[str, tuple[float, float]] = {}
    dnh_entry: dict[str, float] = {}
    dnh_exit: dict[str, float] = {}
    pts: list[float] = [0.0, 1.0]
    for a in shared:
        ok0, ok1 = a in e0, a in e1
        if ok0 and ok1:
            elig_iv[a] = (0.0, 1.0)
        elif not ok0 and ok1:
            if a in h0 and a in h1 and (dh := h1[a] - h0[a]) > tol:
                t_en = min(max((-h_tol - h0[a]) / dh, 0.0), 1.0)
                elig_iv[a] = (t_en, 1.0)
                dnh_entry[a] = t_en
                pts.append(t_en)
            else:
                elig_iv[a] = (0.5, 1.0)
                pts.append(0.5)
        elif ok0 and not ok1:
            if a in h0 and a in h1 and (dh := h0[a] - h1[a]) > tol:
                t_ex = min(max((h0[a] + h_tol) / dh, 0.0), 1.0)
                elig_iv[a] = (0.0, t_ex)
                dnh_exit[a] = t_ex
                pts.append(t_ex)
            else:
                elig_iv[a] = (0.0, 0.5)
                pts.append(0.5)

    cands = list(elig_iv)
    for i, a in enumerate(cands):
        alo, ahi = elig_iv[a]
        sa = n1[a] - n0[a]
        for b in cands[i + 1:]:
            blo, bhi = elig_iv[b]
            ov_lo, ov_hi = max(alo, blo), min(ahi, bhi)
            if ov_hi < ov_lo - tol:
                continue
            ds = (n1[b] - n0[b]) - sa
            if abs(ds) > tol:
                tx = (n0[a] - n0[b]) / ds
                if ov_lo - tol <= tx <= ov_hi + tol and 0.0 < tx < 1.0:
                    pts.append(min(max(tx, 0.0), 1.0))

    eps_t = max(1e-9, 10.0 * tol)
    pts.sort()
    uniq: list[float] = [0.0]
    for p in pts:
        if p > uniq[-1] + eps_t and p < 1.0 - eps_t:
            uniq.append(p)
    uniq.append(1.0)

    def _best_at(t: float) -> str | None:
        best: tuple[str, float, float] | None = None
        for a in cands:
            lo_a, hi_a = elig_iv[a]
            if not (lo_a <= t <= hi_a):
                continue
            na = n0[a] + t * (n1[a] - n0[a])
            ha = (h0[a] + t * (h1[a] - h0[a])) if (a in h0 and a in h1) else 0.0
            if best is None or na > best[1] + tol or (abs(na - best[1]) <= tol and ha > best[2] + tol):
                best = (a, na, ha)
        return best[0] if best is not None else None

    def _reason(prev: str, nxt: str, t_sw: float) -> str:
        if nxt in dnh_entry and abs(t_sw - dnh_entry[nxt]) <= max(1e-7, eps_t):
            return "do_no_harm_entry"
        if prev in dnh_exit and abs(t_sw - dnh_exit[prev]) <= max(1e-7, eps_t):
            return "do_no_harm_exit"
        if (nxt not in e0 and nxt not in dnh_entry) or (prev not in e1 and prev not in dnh_exit):
            return "menu_change"
        return "nmb_crossover"

    out: list[dict[str, Any]] = []
    cur = w0
    for k in range(len(uniq) - 1):
        t_lo, t_hi = uniq[k], uniq[k + 1]
        win = _best_at(0.5 * (t_lo + t_hi))
        if win is not None and win != cur:
            out.append({"threshold": float(x0 + t_lo * (x1 - x0)), "from_strategy": cur, "to_strategy": win, "interval": [x0, x1], "reason": _reason(cur, win, t_lo)})
            cur = win
    if cur != w1:
        out.append({"threshold": float(x1), "from_strategy": cur, "to_strategy": w1, "interval": [x0, x1], "reason": _reason(cur, w1, 1.0)})
    return out


def _eval_arm_menu(arms: Any, *, wtp: float, reference_id: str | None, enforce_do_no_harm: bool, health_key: str | None, cost_key: str, health_tolerance: float, min_gap: float, tol: float) -> dict[str, Any]:
    ids, costs, raw_h, _, h_delta, ref_key, _, elig_idx, excl = _dnh_partition(arms, reference_id=reference_id, health_key=health_key, cost_key=cost_key, health_tolerance=health_tolerance, enforce=enforce_do_no_harm, allow_fallback=(health_key is None), tol=tol)
    nmb_by = {ids[i]: float(wtp * raw_h[i] - costs[i]) for i in range(len(ids))}
    ranked = sorted(elig_idx, key=lambda i: (-nmb_by[ids[i]], -float(raw_h[i]), float(costs[i]), i))
    opt_arm, opt_nmb, runner = ids[ranked[0]], nmb_by[ids[ranked[0]]], (ids[ranked[1]] if len(ranked) > 1 else None)
    ties = [ids[i] for i in ranked[1:] if (opt_nmb - nmb_by[ids[i]]) <= min_gap + tol]
    return {"reference_id": ref_key, "optimal_arm": opt_arm, "optimal_nmb": opt_nmb, "runner_up_arm": runner, "nmb_gap": (float(opt_nmb - nmb_by[runner]) if runner is not None else None), "is_practical_tie": bool(ties), "practical_tie_arms": ties, "eligible_arms": [ids[i] for i in elig_idx], "excluded_harmful_ids": excl, "nmb_by_arm": nmb_by, "h_delta_by_arm": dict(zip(ids, h_delta.tolist()))}


def risk_gradient_policy_curve(
    arms_by_level: Any, *, wtp: float, reference_id: str | None = None, enforce_do_no_harm: bool = True,
    min_material_nmb_gap: float = 0.0, health_key: str | None = None, cost_key: str = "cost",
    health_tolerance: float = 0.0, tol: float = 1e-12,
) -> dict[str, Any]:
    """Sweep optimal strategy over a 1D risk gradient, rebuilding Do-No-Harm at every level."""
    wtp_f, gap_f, h_tol = float(wtp), float(min_material_nmb_gap), float(health_tolerance)
    if not (math.isfinite(wtp_f) and math.isfinite(gap_f) and gap_f >= 0.0 and math.isfinite(h_tol) and h_tol >= 0.0):
        raise ValueError("wtp must be finite and min_material_nmb_gap / health_tolerance must be finite >= 0")
    pairs = [(float(k), v) for k, v in arms_by_level.items()] if isinstance(arms_by_level, Mapping) else [(float(it["level"]), it["arms"]) if isinstance(it, Mapping) and "level" in it and "arms" in it else (float(it[0]), it[1]) for it in arms_by_level]
    if not pairs or not all(math.isfinite(lv) for lv, _ in pairs) or len({lv for lv, _ in pairs}) != len(pairs):
        raise ValueError("arms_by_level must have non-empty unique finite levels")
    pairs.sort(key=lambda t: t[0])
    evals = [{"level": lv, **_eval_arm_menu(a, wtp=wtp_f, reference_id=reference_id, enforce_do_no_harm=enforce_do_no_harm, health_key=health_key, cost_key=cost_key, health_tolerance=h_tol, min_gap=gap_f, tol=tol)} for lv, a in pairs]
    switches = [sw for i in range(len(evals) - 1) for sw in _interp_segment_switches(evals[i]["level"], evals[i + 1]["level"], evals[i], evals[i + 1], h_tol, tol)]
    return {"levels": [r["level"] for r in evals], "wtp": wtp_f, "enforce_do_no_harm": bool(enforce_do_no_harm), "min_material_nmb_gap": gap_f, "optimal_by_level": [r["optimal_arm"] for r in evals], "per_level": [{k: v for k, v in r.items() if k != "h_delta_by_arm"} for r in evals], "switch_thresholds": switches}


def strategy_phase_map_2d(
    grid_results: Any, *, x_values: Sequence[float] | np.ndarray, y_values: Sequence[float] | np.ndarray, wtp: float,
    enforce_do_no_harm: bool = True, reference_id: str | None = None, health_key: str | None = None,
    cost_key: str = "cost", health_tolerance: float = 0.0, tol: float = 1e-12,
) -> dict[str, Any]:
    """Map optimal strategy across a 2D decision grid and extract compact boundary transitions."""
    xg, yg, wtp_f, h_tol = np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float), float(wtp), float(health_tolerance)
    if xg.ndim != 1 or xg.size == 0 or yg.ndim != 1 or yg.size == 0 or not (np.all(np.isfinite(xg)) and np.all(np.isfinite(yg)) and math.isfinite(wtp_f) and math.isfinite(h_tol) and h_tol >= 0.0):
        raise ValueError("x_values/y_values must be non-empty finite 1D; wtp finite; health_tolerance >= 0")
    nx, ny = xg.size, yg.size
    is_arr = isinstance(grid_results, Mapping) and bool(grid_results) and all(isinstance(k, str) and isinstance(v, Mapping) for k, v in grid_results.items())
    arm_grids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for aid, spec in (grid_results.items() if is_arr else ()):
        ck = cost_key if cost_key in spec else ("costs" if "costs" in spec else None)
        hk = health_key if (health_key and health_key in spec) else next((k for k in (*_HEALTH_FALLBACKS, "effects") if k in spec), None)
        if ck is None or hk is None:
            raise ValueError(f"Grid array entry {aid!r} missing cost or health array")
        ca, ha = np.asarray(spec[ck], dtype=float), np.asarray(spec[hk], dtype=float)
        ca, ha = (np.mean(ca, axis=2) if ca.ndim == 3 else ca), (np.mean(ha, axis=2) if ha.ndim == 3 else ha)
        if ca.shape != (nx, ny) or ha.shape != (nx, ny):
            raise ValueError(f"Grid arrays for {aid!r} must have shape ({nx}, {ny}[, D])")
        arm_grids[aid] = (ca, ha)

    key_mode: str | None = None
    if isinstance(grid_results, Mapping) and not is_arr:
        if all(((float(xg[ix]), float(yg[iy])) in grid_results or (x_values[ix], y_values[iy]) in grid_results) for ix in range(nx) for iy in range(ny)):
            key_mode = "coord"
        elif all((ix, iy) in grid_results for ix in range(nx) for iy in range(ny)):
            key_mode = "index"
        else:
            raise KeyError(f"grid_results mapping must cover all ({nx}x{ny}) coordinate (x, y) or index (ix, iy) keys")

    def _cell(ix: int, iy: int) -> Any:
        if callable(grid_results):
            return grid_results(float(xg[ix]), float(yg[iy]))
        if is_arr:
            return {aid: {cost_key: float(ca[ix, iy]), "qalys": float(ha[ix, iy])} for aid, (ca, ha) in arm_grids.items()}
        if not isinstance(grid_results, Mapping):
            return grid_results[ix][iy]
        if key_mode == "coord":
            fk = (float(xg[ix]), float(yg[iy]))
            return grid_results[fk] if fk in grid_results else grid_results[(x_values[ix], y_values[iy])]
        return grid_results[(ix, iy)]

    cells = [[_eval_arm_menu(_cell(ix, iy), wtp=wtp_f, reference_id=reference_id, enforce_do_no_harm=enforce_do_no_harm, health_key=("qalys" if is_arr else health_key), cost_key=cost_key, health_tolerance=h_tol, min_gap=0.0, tol=tol) for iy in range(ny)] for ix in range(nx)]
    opt_grid = [[cells[ix][iy]["optimal_arm"] for iy in range(ny)] for ix in range(nx)]
    strats = list(dict.fromkeys(opt_grid[ix][iy] for ix in range(nx) for iy in range(ny)))
    opt_idx = np.array([[strats.index(opt_grid[ix][iy]) for iy in range(ny)] for ix in range(nx)], dtype=int)
    trans = [{"axis": "y", "fixed_x": float(xg[ix]), "y_interval": sw["interval"], "y_threshold": sw["threshold"], "from_strategy": sw["from_strategy"], "to_strategy": sw["to_strategy"], "reason": sw["reason"]} for ix in range(nx) for iy in range(ny - 1) for sw in _interp_segment_switches(float(yg[iy]), float(yg[iy + 1]), cells[ix][iy], cells[ix][iy + 1], h_tol, tol)] + [{"axis": "x", "fixed_y": float(yg[iy]), "x_interval": sw["interval"], "x_threshold": sw["threshold"], "from_strategy": sw["from_strategy"], "to_strategy": sw["to_strategy"], "reason": sw["reason"]} for iy in range(ny) for ix in range(nx - 1) for sw in _interp_segment_switches(float(xg[ix]), float(xg[ix + 1]), cells[ix][iy], cells[ix + 1][iy], h_tol, tol)]
    pair_keys = list(dict.fromkeys((tr["from_strategy"], tr["to_strategy"]) for tr in trans))
    return {"x_values": xg.tolist(), "y_values": yg.tolist(), "wtp": wtp_f, "enforce_do_no_harm": bool(enforce_do_no_harm), "strategies": strats, "optimal_grid": opt_grid, "optimal_index": opt_idx, "nmb_grid": np.array([[cells[ix][iy]["optimal_nmb"] for iy in range(ny)] for ix in range(nx)], dtype=float), "excluded_harmful_grid": [[cells[ix][iy]["excluded_harmful_ids"] for iy in range(ny)] for ix in range(nx)], "strategy_shares": {s: round(float(np.mean(opt_idx == i)), 4) for i, s in enumerate(strats)}, "boundary_transitions": trans, "n_transitions": len(trans), "transition_pairs": [{"from_strategy": p[0], "to_strategy": p[1], "n_segments": sum(1 for t in trans if (t["from_strategy"], t["to_strategy"]) == p), "axes": sorted({t["axis"] for t in trans if (t["from_strategy"], t["to_strategy"]) == p})} for p in pair_keys]}
