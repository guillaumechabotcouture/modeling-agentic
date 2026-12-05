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

    # Sort by ascending cost, breaking ties by descending effect (best effect first at equal cost)
    order = sorted(range(n), key=lambda i: (c[i], -e[i]))

    # Step 1: Remove strictly dominated strategies (higher or equal cost, lower or equal effect)
    strict_dom: dict[int, str] = {}
    survivors: list[int] = []
    best_eff = -float("inf")
    best_name = ""
    for i in order:
        if e[i] <= best_eff + tol and survivors:
            strict_dom[i] = best_name
        else:
            survivors.append(i)
            best_eff = float(e[i])
            best_name = str(names[i])

    # Step 2: Lower convex hull in (effect, cost) space removes extendedly (weakly) dominated strategies
    hull: list[int] = []
    ext_dom: set[int] = set()
    for idx in survivors:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # Slope(a -> b) >= Slope(b -> idx) means b is extendedly dominated by convex combo of a and idx
            slope_ab = (c[b] - c[a]) / max(e[b] - e[a], tol)
            slope_bi = (c[idx] - c[b]) / max(e[idx] - e[b], tol)
            if slope_ab >= slope_bi - tol:
                ext_dom.add(hull.pop())
            else:
                break
        hull.append(idx)

    hull_pos = {idx: pos for pos, idx in enumerate(hull)}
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
                prev = hull[pos - 1]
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
) -> dict[str, Any]:
    """Compute paired probabilistic sensitivity analysis outputs (CEAC, CEAF, EVPI, quadrants).

    Parameters
    ----------
    names : sequence of str, length S
        Strategy names.
    cost_draws : ndarray of shape (D, S)
        Paired total cost draws across D Monte Carlo iterations and S strategies.
    effect_draws : ndarray of shape (D, S)
        Paired total effectiveness draws (higher is better, e.g., QALYs or DALYs averted).
    wtp_grid : sequence of float, length W
        Willingness-to-pay thresholds (currency per unit effect).
    reference_index : int
        Index of baseline/reference strategy for incremental summaries and quadrant probabilities.
    """
    C = np.asarray(cost_draws, dtype=float)
    E = np.asarray(effect_draws, dtype=float)
    wtp = np.asarray(wtp_grid, dtype=float)
    if C.ndim != 2 or E.shape != C.shape:
        raise ValueError(f"cost_draws and effect_draws must be 2D of matching shape (D, S), got {C.shape} vs {E.shape}")
    n_draws, n_strat = C.shape
    if len(names) != n_strat:
        raise ValueError("len(names) must match second dimension of cost_draws")
    if not (0 <= reference_index < n_strat):
        raise ValueError("reference_index out of range")

    mean_c = np.mean(C, axis=0)
    mean_e = np.mean(E, axis=0)
    frontier = efficiency_frontier(names, mean_c, mean_e)

    # Incremental distributions vs reference_index (preserving exact draw pairing)
    dC = C - C[:, [reference_index]]
    dE = E - E[:, [reference_index]]
    increments: dict[str, dict[str, Any]] = {}
    for j, nm in enumerate(names):
        dc_j = dC[:, j]
        de_j = dE[:, j]
        p_ne = float(np.mean((de_j > 0) & (dc_j >= 0)))
        p_se = float(np.mean((de_j > 0) & (dc_j < 0)))
        p_nw = float(np.mean((de_j <= 0) & (dc_j >= 0)))
        p_sw = float(np.mean((de_j <= 0) & (dc_j < 0)))
        mean_dc = float(np.mean(dc_j))
        mean_de = float(np.mean(de_j))
        # Expected-value ratio (None/inf when expected incremental effect <= 0)
        ev_icer: float | None
        if j == reference_index:
            ev_icer = None
        elif mean_de > 1e-12:
            ev_icer = float(mean_dc / mean_de)
        else:
            ev_icer = float("inf") if mean_dc >= 0 else float("-inf")
        # Conditional positive-effect draw ICER quantiles (avoiding misleading ratios across quadrants)
        pos_mask = de_j > 1e-12
        cond_icer_q = None
        if j != reference_index and int(np.sum(pos_mask)) >= 5:
            ratios = dc_j[pos_mask] / de_j[pos_mask]
            cond_icer_q = [float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.5)), float(np.quantile(ratios, 0.975))]

        increments[str(nm)] = {
            "mean_inc_cost": mean_dc,
            "median_inc_cost": float(np.median(dc_j)),
            "inc_cost_95ui": [float(np.quantile(dc_j, 0.025)), float(np.quantile(dc_j, 0.975))],
            "mean_inc_effect": mean_de,
            "median_inc_effect": float(np.median(de_j)),
            "inc_effect_95ui": [float(np.quantile(de_j, 0.025)), float(np.quantile(de_j, 0.975))],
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
        # Optimal strategy per draw
        best_per_draw = np.argmax(nmb, axis=1)
        probs = {str(names[j]): float(np.mean(best_per_draw == j)) for j in range(n_strat)}
        ceac.append({"wtp": float(lam), "p_optimal": probs})

        # Optimal expected-NMB strategy (CEAF)
        mean_nmb = np.mean(nmb, axis=0)
        best_ev_idx = int(np.argmax(mean_nmb))
        max_mean_nmb = float(mean_nmb[best_ev_idx])
        ceaf.append({
            "wtp": float(lam),
            "optimal_strategy": str(names[best_ev_idx]),
            "p_optimal": probs[str(names[best_ev_idx])],
            "expected_nmb": max_mean_nmb,
        })

        # EVPI = E[max_s NMB_s] - max_s E[NMB_s] >= 0
        e_max_nmb = float(np.mean(np.max(nmb, axis=1)))
        evpi_val = max(0.0, e_max_nmb - max_mean_nmb)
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
    if spend.ndim != 3:
        raise ValueError(f"annual_spend_draws must be 3D (D, S, T), got {spend.shape}")
    D, S, _T = spend.shape
    if nmb.shape != (D, S) or len(names) != S:
        raise ValueError("Dimension mismatch between names, annual_spend_draws, and nmb_draws")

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
) -> dict[str, float | None]:
    """Compute exact unit price ceiling where an intervention breaks even on NMB (and optional budget cap).

    Solves: inc_non_product_cost + price * inc_doses <= wtp * inc_effect
    and optionally: peak_non_product_spend + price * peak_doses <= annual_budget_cap.
    """
    if inc_doses <= 1e-12:
        ce_ceiling = float("inf") if (wtp * inc_effect - inc_non_product_cost) >= 0 else None
    else:
        ce_ceiling = float((wtp * inc_effect - inc_non_product_cost) / inc_doses)

    budget_ceiling: float | None = None
    if annual_budget_cap is not None and peak_doses is not None and peak_doses > 1e-12:
        base_spend = float(peak_non_product_spend or 0.0)
        budget_ceiling = float((annual_budget_cap - base_spend) / peak_doses)

    joint_ceiling: float | None = ce_ceiling
    if budget_ceiling is not None:
        if joint_ceiling is None:
            joint_ceiling = budget_ceiling
        else:
            joint_ceiling = min(joint_ceiling, budget_ceiling)

    return {
        "ce_price_ceiling": None if ce_ceiling is None or not math.isfinite(ce_ceiling) else ce_ceiling,
        "budget_price_ceiling": budget_ceiling,
        "joint_price_ceiling": None if joint_ceiling is None or not math.isfinite(joint_ceiling) else joint_ceiling,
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
