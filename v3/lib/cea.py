"""Disease-agnostic cost-effectiveness, paired PSA, fiscal feasibility, and price-surface primitives.

Provides exact, transparent NumPy implementations for Stage 2b policy evaluation:
  - efficiency_frontier: exact strict + extended (weak) dominance frontier and incremental ICERs
  - paired_psa_summary:  paired CEAC, CEAF, EVPI (>= 0), quadrant probabilities, and incremental 95% UIs
  - budget_feasible_strategies: median peak-spend screen + joint chance-constrained annual budget caps
  - price_threshold_1d:  exact break-even unit price at each WTP (and optional peak-year budget cap)
  - optimal_strategy_grid_2d: bivariate optimal-strategy map over two competing unit prices
"""
from __future__ import annotations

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
        is_exact_tie = survivors and abs(c[i] - best_cost) <= tol and abs(e[i] - best_eff) <= tol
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
        p_all_years_ok = np.mean(peak_per_draw <= cap_f + 1e-9, axis=0)  # (S,)
        median_ok = median_peak <= cap_f + 1e-9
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
        b_margin = float(annual_budget_cap) - base_spend
        pd = float(peak_doses or 0.0)
        if abs(pd) <= 1e-12:
            if b_margin < -1e-12:
                budget_feasible = False
        elif pd > 0:
            b_hi = b_margin / pd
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
    margins = annual_budget_cap - spend
    year_ceilings = np.where(margins >= 0, np.inf, -np.inf)
    np.divide(margins, units, out=year_ceilings, where=units > 0)
    draw_ceilings = year_ceilings.min(axis=1)
    required = math.ceil(Decimal(str(probability)) * len(draw_ceilings))
    index = len(draw_ceilings) - required
    ceiling = float(np.partition(draw_ceilings, index)[index])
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
