#!/usr/bin/env python3
"""Deterministic cost-effectiveness analysis core (docs/design/cost-effectiveness-deliverable.md §5).

    python3 toolkit/analysis/cea.py --self-test

Computes discounted costs and composed health measures (DALYs or QALYs) by perspective, strong and extended
dominance frontiers, net monetary benefit (NMB) with Stinnett & Mullahy (1998) frontier consistency check,
the five-case degenerate-ratio guard (§5.4), evaluated price grids, and Brent-bracketed threshold prices
cross-checked against closed-form linear solutions (§5.6). Nothing here names a disease.
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Callable, Mapping

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from toolkit.alloc import costs as acosts  # noqa: E402
from toolkit.spec import cea as CEASPEC  # noqa: E402

PRODUCER = "toolkit/analysis/cea.py"
THRESHOLDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thresholds.yaml")
EXPECTED_KINDS = ("engine", "batch", "calibration", "uncertainty", "cost_effectiveness",
                  "decision_tests", "figures", "claims")
EXPECTED_ROLES = ("uncertainty_report", "claims_spec", "claims_ledger", "results")


def load_thresholds() -> dict:
    """Read cost_effectiveness thresholds from `thresholds.yaml` (never restated in code)."""
    doc = yaml.safe_load(open(THRESHOLDS_FILE, encoding="utf-8")) or {}
    ce = doc.get("cost_effectiveness")
    if not isinstance(ce, Mapping):
        raise ValueError(f"cost_effectiveness section missing from {THRESHOLDS_FILE}")
    return dict(ce)


# --------------------------------------------------------------------------- Discounting & health measures (§5.1)
from toolkit.analysis.bundle_math import (  # noqa: E402
    discount_start_of_year,
    discount_uniform,
    yll_discounted,
)


# --------------------------------------------------------------------------- Degenerate-ratio guard (§5.4)
def evaluate_ratio_guard(
    delta_cost: float,
    delta_health: float,
    *,
    ref_health: float = 0.0,
    effect_floor_rel: float | None = None,
    effect_floor_abs: float | None = None,
) -> tuple[str, float | None]:
    """Classify (ΔC, ΔE) into the five §5.4 states; return `(status, icer_or_None)`.
    An ICER number is returned ONLY in the north-east quadrant (`delta_health > eps` and `delta_cost > 0`)."""
    if effect_floor_rel is None or effect_floor_abs is None:
        th = load_thresholds()
        effect_floor_rel = float(th["effect_floor_rel"]) if effect_floor_rel is None else float(effect_floor_rel)
        effect_floor_abs = float(th["effect_floor_abs"]) if effect_floor_abs is None else float(effect_floor_abs)
    dc, de = float(delta_cost), float(delta_health)
    if not (math.isfinite(dc) and math.isfinite(de)):
        raise ValueError(f"non-finite incremental values: dc={dc}, de={de}")
    eps = max(float(effect_floor_rel) * abs(float(ref_health)), 0.0) + float(effect_floor_abs)
    if de > eps:
        if dc > 0.0:
            return "icer", dc / de
        return "dominant", None
    if abs(de) <= eps:
        return "no_health_difference", None
    # de < -eps
    if dc >= 0.0:
        return "dominated", None
    return "less_health_lower_cost", None


# --------------------------------------------------------------------------- Incremental analysis & NMB (§5.2, §5.3)
def incremental_analysis(
    strategies: Mapping[str, tuple[float, float]],
    reference: str,
    *,
    ref_health_loss: float = 0.0,
    effect_floor_rel: float | None = None,
    effect_floor_abs: float | None = None,
) -> dict:
    """Run §5.2 dominance + extended dominance over `{strategy: (cost, health)}` (higher health is better).
    Returns `{"frontier": [ids], "strategies": {id: {...}}}` with §5.4 ratio guard enforced on every row."""
    if len(strategies) < 2:
        raise ValueError("incremental_analysis requires at least two strategies")
    if reference not in strategies:
        raise ValueError(f"reference {reference!r} not in strategies")
    th = load_thresholds()
    ef_rel = float(th["effect_floor_rel"]) if effect_floor_rel is None else float(effect_floor_rel)
    ef_abs = float(th["effect_floor_abs"]) if effect_floor_abs is None else float(effect_floor_abs)
    tie_tol = float(th["nmb_tie_rel"])
    order_idx = {name: i for i, name in enumerate(strategies)}

    def _same(a: float, b: float) -> bool:
        return abs(a - b) <= tie_tol * max(1.0, abs(a), abs(b))

    # 1. Sort by cost ascending, ties by health descending, preserving declaration order on exact ties
    ordered = sorted(strategies.keys(), key=lambda s: (float(strategies[s][0]), -float(strategies[s][1]), order_idx[s]))
    status: dict[str, str] = {}
    vs: dict[str, str | list[str] | None] = {}

    # 2. Strong dominance (and exact ties -> identical)
    surviving: list[str] = []
    for s in ordered:
        cs, es = float(strategies[s][0]), float(strategies[s][1])
        ident = next((t for t in surviving if _same(float(strategies[t][0]), cs) and _same(float(strategies[t][1]), es)), None)
        if ident is not None:
            status[s] = "identical"
            vs[s] = ident
            continue
        dom_by = next(
            (t for t in surviving
             if float(strategies[t][0]) <= cs and float(strategies[t][1]) >= es
             and (float(strategies[t][0]) < cs or float(strategies[t][1]) > es)),
            None,
        )
        if dom_by is not None:
            status[s] = "dominated"
            vs[s] = dom_by
            continue
        surviving.append(s)

    # 3. Extended dominance: repeat until ICERs along the remaining list are strictly increasing
    frontier = list(surviving)
    changed = True
    while changed and len(frontier) >= 3:
        changed = False
        for i in range(1, len(frontier) - 1):
            c_prev, e_prev = map(float, strategies[frontier[i - 1]])
            c_cur, e_cur = map(float, strategies[frontier[i]])
            c_next, e_next = map(float, strategies[frontier[i + 1]])
            de1 = e_cur - e_prev
            de2 = e_next - e_cur
            if de1 <= 0.0:
                status[frontier[i]] = "dominated"
                vs[frontier[i]] = frontier[i - 1]
                frontier.pop(i)
                changed = True
                break
            icer1 = (c_cur - c_prev) / de1
            icer2 = (c_next - c_cur) / de2 if de2 > 0.0 else float("inf")
            if icer1 >= icer2 - 1e-12 * max(1.0, abs(icer1), abs(icer2)):
                status[frontier[i]] = "extendedly_dominated"
                vs[frontier[i]] = [frontier[i - 1], frontier[i + 1]]
                frontier.pop(i)
                changed = True
                break

    for rank, s in enumerate(frontier):
        status[s] = "frontier"
        vs[s] = frontier[rank - 1] if rank > 0 else None

    c_ref, e_ref = map(float, strategies[reference])
    rows: dict[str, dict] = {}
    for s in strategies:
        cs, es = map(float, strategies[s])
        dc_ref, de_ref = cs - c_ref, es - e_ref
        ref_status, _ = evaluate_ratio_guard(
            dc_ref, de_ref, ref_health=ref_health_loss, effect_floor_rel=ef_rel, effect_floor_abs=ef_abs,
        )
        row: dict = {
            "cost": cs,
            "health": es,
            "delta_cost_vs_ref": dc_ref,
            "delta_health_vs_ref": de_ref,
            "ref_quadrant_status": ref_status,
            "status": status[s],
            "vs": vs[s],
            "frontier_rank": frontier.index(s) if s in frontier else None,
            "delta_cost": None,
            "delta_health": None,
            "icer": None,
            "icer_status": None,
        }
        if s in frontier and row["frontier_rank"] > 0:
            prev = frontier[row["frontier_rank"] - 1]
            cp, ep = map(float, strategies[prev])
            dc_f, de_f = cs - cp, es - ep
            ist, iv = evaluate_ratio_guard(
                dc_f, de_f, ref_health=ref_health_loss, effect_floor_rel=ef_rel, effect_floor_abs=ef_abs,
            )
            row["delta_cost"] = dc_f
            row["delta_health"] = de_f
            row["icer_status"] = ist
            row["icer"] = iv
        rows[s] = row
    return {"frontier": frontier, "strategies": rows}


def _frontier_choice_at_lambda(strategies: Mapping[str, tuple[float, float]], frontier: list[str], lam: float) -> str:
    """Select the highest-effect frontier strategy whose incremental ICER vs predecessor is <= `lam`."""
    chosen = frontier[0]
    for i in range(1, len(frontier)):
        c0, e0 = map(float, strategies[frontier[i - 1]])
        c1, e1 = map(float, strategies[frontier[i]])
        de = e1 - e0
        if de > 0.0 and (c1 - c0) / de <= lam:
            chosen = frontier[i]
        else:
            break
    return chosen


def nmb_choice(
    strategies: Mapping[str, tuple[float, float]],
    lam: float,
    *,
    reference: str | None = None,
    frontier: list[str] | None = None,
    tie_rel: float | None = None,
) -> dict:
    """Compute `NMB(s, lam) = lam * E(s) - C(s)` and choose argmax; verify Stinnett & Mullahy (1998)
    equivalence with the incremental frontier (raises RuntimeError on non-tie disagreement)."""
    th = load_thresholds()
    tol = float(th["nmb_tie_rel"]) if tie_rel is None else float(tie_rel)
    lam_f = float(lam)
    if lam_f < 0.0 or not math.isfinite(lam_f):
        raise ValueError(f"nmb_choice: lambda must be finite >= 0 (got {lam!r})")
    nmb = {s: lam_f * float(e) - float(c) for s, (c, e) in strategies.items()}
    best_val = max(nmb.values())
    scale = max(1.0, abs(best_val), *(abs(v) for v in nmb.values()))
    tied = [s for s, v in nmb.items() if abs(best_val - v) <= tol * scale]
    is_tie = len(tied) > 1
    chosen = tied[0]
    if frontier is None:
        ref = reference if reference in strategies else next(iter(strategies))
        frontier = incremental_analysis(strategies, ref)["frontier"]
    f_chosen = _frontier_choice_at_lambda(strategies, frontier, lam_f)
    if not is_tie and chosen != f_chosen:
        # Check if frontier choice is within numerical tie tolerance of NMB best
        if abs(nmb[chosen] - nmb[f_chosen]) > tol * scale:
            raise RuntimeError(f"NMB argmax ({chosen}, NMB={nmb[chosen]:.6g}) disagrees with frontier ICER choice "
                               f"({f_chosen}, NMB={nmb[f_chosen]:.6g}) at lambda={lam_f:g}")
    return {"lambda": lam_f, "nmb": nmb, "chosen": chosen, "tie": is_tie, "tied": tied if is_tie else []}


# --------------------------------------------------------------------------- Price grid & threshold price (§5.5, §5.6)
def threshold_price(
    eval_strategies: Callable[[float], Mapping[str, tuple[float, float]]],
    target: str,
    lam: float,
    lo: float,
    hi: float,
    grid: list[float],
    *,
    closed_form: float | None = None,
) -> dict:
    """Evaluate `eval_strategies(p)` across `grid` and bracket any switching price `p*` in `[lo, hi]` where
    `g(p) = NMB(target, lam, p) - max_{t != target} NMB(t, lam, p)` crosses zero via `scipy.optimize.brentq`.
    Never extrapolates outside `[lo, hi]`; cross-checks against `closed_form` when supplied (§5.6)."""
    from scipy.optimize import brentq

    lo_f, hi_f, lam_f = float(lo), float(hi), float(lam)
    if not (hi_f > lo_f):
        raise ValueError(f"threshold_price: invalid range [{lo_f}, {hi_f}]")
    pts = sorted({float(g) for g in grid})
    if any(p < lo_f - 1e-12 or p > hi_f + 1e-12 for p in pts):
        raise ValueError("threshold_price: grid points must lie inside [lo, hi]")

    def g_val(p: float) -> tuple[float, dict]:
        st = eval_strategies(float(p))
        if target not in st or len(st) < 2:
            raise ValueError(f"threshold_price: target {target!r} missing or fewer than 2 strategies")
        nmbs = {s: lam_f * float(e) - float(c) for s, (c, e) in st.items()}
        best_other = max(v for s, v in nmbs.items() if s != target)
        return nmbs[target] - best_other, nmbs

    cells: list[dict] = []
    g_pts: list[tuple[float, float]] = []
    for p in pts:
        gp, nmbs = g_val(p)
        chosen = max(nmbs, key=lambda s: nmbs[s])
        cells.append({"price": p, "nmb": nmbs, "chosen": chosen, "margin": gp})
        g_pts.append((p, gp))

    xtol = 1e-6 * (hi_f - lo_f)
    roots: list[dict] = []
    for (p0, g0), (p1, g1) in zip(g_pts, g_pts[1:]):
        if g0 == 0.0:
            roots.append({"value": p0, "bracket": [p0, p0]})
        elif g0 * g1 < 0.0:
            eval_log: list[tuple[float, float]] = [(p0, g0), (p1, g1)]

            def _wrapped(x: float) -> float:
                gx, _ = g_val(x)
                eval_log.append((float(x), gx))
                return gx

            root = float(brentq(_wrapped, p0, p1, xtol=xtol))
            # Tightest evaluated bracket from real harness evaluations bracketing the sign change
            lo_br = max((x for x, gx in eval_log if (gx >= 0.0) == (g0 >= 0.0) and x <= root + xtol), default=p0)
            hi_br = min((x for x, gx in eval_log if (gx >= 0.0) == (g1 >= 0.0) and x >= root - xtol), default=p1)
            if lo_br > hi_br:
                lo_br, hi_br = hi_br, lo_br
            roots.append({"value": root, "bracket": [float(lo_br), float(hi_br)]})
    if g_pts[-1][1] == 0.0 and (not roots or abs(roots[-1]["value"] - g_pts[-1][0]) > xtol):
        roots.append({"value": g_pts[-1][0], "bracket": [g_pts[-1][0], g_pts[-1][0]]})

    if not roots:
        if all(g > 0.0 for _, g in g_pts):
            res = {"status": "above_range", "value": None, "bracket": None, "range": [lo_f, hi_f], "cells": cells}
        else:
            res = {"status": "below_range", "value": None, "bracket": None, "range": [lo_f, hi_f], "cells": cells}
        return res

    primary = roots[0]
    if closed_form is not None and lo_f <= float(closed_form) <= hi_f:
        if abs(primary["value"] - float(closed_form)) > max(10.0 * xtol, 1e-6 * max(1.0, abs(float(closed_form)))):
            raise RuntimeError(f"threshold_price: Brent root ({primary['value']:.6g}) disagrees with closed form "
                               f"({float(closed_form):.6g})")
    out: dict = {
        "status": "threshold" if len(roots) == 1 else "multiple_thresholds",
        "value": primary["value"],
        "bracket": primary["bracket"],
        "range": [lo_f, hi_f],
        "cells": cells,
    }
    if len(roots) > 1:
        out["all_thresholds"] = roots
    return out


# --------------------------------------------------------------------------- Totals composition (§5.1)
def compose_perspective_totals(
    spec,
    units: list[dict],
    events_by_strategy: Mapping[str, Mapping[str, Mapping[str, float]]],
    prog_costs_by_strategy: Mapping[str, Mapping[str, float]],
    *,
    life_table: list[tuple[float, float]] | None = None,
    weight_overrides: Mapping[str, float] | None = None,
    cost_mult: Mapping[str, float] | None = None,
    discount_overrides: Mapping[str, float] | None = None,
    timing_override: str | None = None,
    consequence_overrides: Mapping[str, float] | None = None,
    strategies: list[str] | None = None,
    horizon_override: Mapping | None = None,
) -> dict:
    """Compose discounted total costs and health (relative to reference) per perspective and strategy (§5.1).

    `events_by_strategy`: `{strategy: {outcome: {age_group: total_event_count_over_window}}}`
    `prog_costs_by_strategy`: `{strategy: {cost_item_id: undiscounted_base_year_cost_from_floor_False}}`
    """
    raw = spec.raw if hasattr(spec, "raw") else spec
    ce = raw["cost_effectiveness"]
    th = dict(ce["time_horizon"], **horizon_override) if isinstance(horizon_override, Mapping) else ce["time_horizon"]
    h_disc = horizon_override.get("discounting") if isinstance(horizon_override, Mapping) else None
    disc = dict(ce["discounting"], **h_disc) if isinstance(h_disc, Mapping) else ce["discounting"]
    t0, t1 = float(th["start"]), float(th["stop"])
    b_yr = float(disc["base_year"])
    d_ov = dict(discount_overrides or {})
    r_c = float(d_ov.get("costs", disc["costs"]["rate"]))
    r_h = float(d_ov.get("health", disc["health"]["rate"]))
    if timing_override == "start":
        df_c = (1.0 + r_c) ** (-(t0 - b_yr)) if r_c > 0.0 else 1.0
        df_h = (1.0 + r_h) ** (-(t0 - b_yr)) if r_h > 0.0 else 1.0
    elif timing_override == "end":
        df_c = (1.0 + r_c) ** (-(t1 - b_yr)) if r_c > 0.0 else 1.0
        df_h = (1.0 + r_h) ** (-(t1 - b_yr)) if r_h > 0.0 else 1.0
    else:
        df_c = discount_uniform(t0, t1, r_c, b_yr)
        df_h = discount_uniform(t0, t1, r_h, b_yr)
    df_start = (1.0 + r_c) ** (-(t0 - b_yr)) if r_c > 0.0 else 1.0
    df_annual = discount_start_of_year(t0, t1, r_c, b_yr) / max(t1 - t0, 1e-12)

    opts = raw["options"]
    prices_cfg = opts.get("prices") or {}
    item_meta = {str(it["id"]): it for it in (opts.get("cost_items") or [])}
    payers_map = {str(k): str(v) for k, v in (ce.get("payers") or {}).items()}
    cc_list = list(ce.get("consequence_costs") or [])
    hm = ce["health_measure"]
    hkind = hm["kind"]
    w_ov = dict(weight_overrides or {})
    c_mult = dict(cost_mult or {})
    cc_ov = dict(consequence_overrides or {})

    if life_table is None and th.get("deaths") == "lifetime" and any(
        isinstance(cfg, Mapping) and cfg.get("death") is True for cfg in (hm.get("events") or {}).values()
    ):
        life_table, lt_errs = CEASPEC.load_life_table(spec)
        if lt_errs:
            raise ValueError("; ".join(lt_errs))

    ref = ce["reference"]
    strat_list = list(dict.fromkeys([ref, *(strategies if strategies is not None else ce["strategies"])]))
    health_loss: dict[str, float] = {}
    costs_by_payer: dict[str, dict[str, float]] = {}

    for s in strat_list:
        ev_s = events_by_strategy[s]
        # Programme costs by payer
        p_tot: dict[str, float] = {p: 0.0 for p in CEASPEC.PAYERS}
        for iid, raw_c in (prog_costs_by_strategy.get(s) or {}).items():
            it = item_meta[iid]
            py = payers_map.get(iid, "health_system")
            mult = float(c_mult.get(iid, 1.0))
            if it.get("years") is not None:
                disc_c = float(raw_c) * mult * df_annual
            elif it.get("basis") == "per_outcome":
                disc_c = float(raw_c) * mult * df_c
            else:
                disc_c = float(raw_c) * mult * df_start
            p_tot[py] += disc_c
        # Consequence costs by payer (never floored)
        for cc in cc_list:
            oc = str(cc["outcome"])
            n_ev = sum(float(v) for v in (ev_s.get(oc) or {}).values())
            base_v = float(cc_ov.get(str(cc["id"]), cc["value"]))
            unit_val = base_v * acosts._factor(cc, prices_cfg) * float(c_mult.get(str(cc["id"]), 1.0))
            p_tot[str(cc["payer"])] += n_ev * unit_val * df_c
        costs_by_payer[s] = p_tot

        # Health loss (DALYs lost or QALYs lost)
        hl = 0.0
        aae = hm.get("age_at_event") or {}
        for oc, cfg in (hm.get("events") or {}).items():
            by_g = ev_s.get(oc) or {}
            if cfg.get("death") is True:
                for g, cnt in by_g.items():
                    if th.get("deaths") == "lifetime":
                        rem_L = CEASPEC.interpolate_life_table(life_table or [], float(aae[g]))
                        hl += float(cnt) * yll_discounted(rem_L, r_h) * df_h
                    else:
                        hl += float(cnt) * 0.5 * (t1 - t0) * df_h
            else:
                wkey = "yld" if hkind == "dalys" else "qaly"
                w_field = "weight" if hkind == "dalys" else "decrement"
                w_sub = cfg[wkey]
                wv = float(w_ov.get(oc, w_sub[w_field]))
                dur = float(w_sub["duration_years"])
                hl += sum(float(v) for v in by_g.values()) * wv * dur * df_h
        health_loss[s] = hl

    ref_hl = health_loss[ref]
    # E(s) = health gained relative to reference (DALYs averted or QALYs gained -> higher is better)
    health_rel = {s: ref_hl - health_loss[s] for s in strat_list}

    out: dict[str, dict] = {}
    for p in ce["perspectives"]:
        if p == "health_system":
            c_map = {s: costs_by_payer[s]["health_system"] for s in strat_list}
        else:
            c_map = {s: sum(costs_by_payer[s].values()) for s in strat_list}
        out[p] = {
            "strategies_ce": {s: (c_map[s], health_rel[s]) for s in strat_list},
            "costs_by_payer": costs_by_payer,
            "health_loss": health_loss,
            "ref_health_loss": ref_hl,
        }
    return out


# --------------------------------------------------------------------------- Probabilistic CEA (§5.7)
def _interval_stats(vals: np.ndarray, level: float) -> dict:
    a = (1.0 - float(level)) / 2.0
    v = np.asarray(vals, dtype=float)
    return {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "ci_low": float(np.quantile(v, a)),
        "ci_high": float(np.quantile(v, 1.0 - a)),
    }


def probabilistic_summary(
    draws_by_strategy: Mapping[str, tuple[np.ndarray, np.ndarray]],
    reference: str,
    thresholds: list[dict],
    *,
    ceac_grid: list[float] | None = None,
    level: float = 0.95,
    population: float = 1.0,
    ref_health_loss_draws: np.ndarray | None = None,
) -> dict:
    """Probabilistic CEA over the uncertainty draws (§5.7): ΔC/ΔE intervals, quadrant shares,
    CEAC (summing to 1), CEAF (argmax of expected NMB per Fenwick et al. 2001), EVPI with SE,
    and ICER at the means under §5.4 guard (never an ICER interval)."""
    strat_names = list(draws_by_strategy.keys())
    if len(strat_names) < 2 or reference not in draws_by_strategy:
        raise ValueError("probabilistic_summary requires >=2 strategies including reference")
    c_mat = np.vstack([np.asarray(draws_by_strategy[s][0], dtype=float) for s in strat_names])
    e_mat = np.vstack([np.asarray(draws_by_strategy[s][1], dtype=float) for s in strat_names])
    if c_mat.shape != e_mat.shape or c_mat.ndim != 2 or c_mat.shape[1] == 0:
        raise ValueError("probabilistic_summary: mismatched or empty draw arrays")
    n_strat, n_draws = c_mat.shape
    ref_idx = strat_names.index(reference)
    ref_c, ref_e = c_mat[ref_idx], e_mat[ref_idx]
    ref_hl_mean = float(np.mean(ref_health_loss_draws)) if ref_health_loss_draws is not None else 0.0

    dc_int: dict[str, dict] = {}
    de_int: dict[str, dict] = {}
    quad: dict[str, dict] = {}
    icer_means: dict[str, dict] = {}
    for idx, s in enumerate(strat_names):
        dc = c_mat[idx] - ref_c
        de = e_mat[idx] - ref_e
        dc_int[s] = _interval_stats(dc, level)
        de_int[s] = _interval_stats(de, level)
        quad[s] = {
            "ne": float(np.mean((de > 0.0) & (dc > 0.0))),
            "se": float(np.mean((de > 0.0) & (dc <= 0.0))),
            "sw": float(np.mean((de <= 0.0) & (dc <= 0.0))),
            "nw": float(np.mean((de <= 0.0) & (dc > 0.0))),
        }
        st_m, iv_m = evaluate_ratio_guard(float(np.mean(dc)), float(np.mean(de)), ref_health=ref_hl_mean)
        icer_means[s] = {"status": st_m, "icer": iv_m}

    th_lams = [float(t["lambda"] if "lambda" in t else t["usd_per_unit"]) for t in thresholds]
    if ceac_grid is None:
        lam_max = max(th_lams) * 2.0 if th_lams else 1000.0
        lam_max = max(lam_max, 1.0)
        base_grid = np.linspace(0.0, lam_max, 25).tolist()
        lam_grid = sorted({float(x) for x in (*base_grid, *th_lams)})
    else:
        lam_grid = sorted({float(x) for x in (*ceac_grid, *th_lams)})

    shares: dict[str, list[float]] = {s: [] for s in strat_names}
    ceaf: list[str] = []
    lam_to_idx: dict[float, int] = {}
    for j, lam in enumerate(lam_grid):
        lam_to_idx[lam] = j
        nmb = lam * e_mat - c_mat
        best_d = np.max(nmb, axis=0)
        tol = 1e-12 * np.maximum(1.0, np.abs(best_d))
        wins = nmb >= (best_d[None, :] - tol[None, :])
        n_win = np.maximum(1, np.sum(wins, axis=0))
        frac = wins / n_win[None, :]
        for idx, s in enumerate(strat_names):
            shares[s].append(float(np.mean(frac[idx])))
        mean_nmb = np.mean(nmb, axis=1)
        ceaf.append(strat_names[int(np.argmax(mean_nmb))])

    pop = max(float(population), 1.0)
    th_out: dict[str, dict] = {}
    for t in thresholds:
        tid = str(t["id"])
        lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
        nmb = lam * e_mat - c_mat
        mean_nmb = np.mean(nmb, axis=1)
        ceaf_idx = int(np.argmax(mean_nmb))
        ceaf_s = strat_names[ceaf_idx]
        best_d = np.max(nmb, axis=0)
        gains = np.maximum(0.0, best_d - nmb[ceaf_idx])
        evpi = float(np.mean(gains))
        evpi_se = float(np.std(gains, ddof=1) / math.sqrt(n_draws)) if n_draws > 1 else 0.0
        p_ce = shares[ceaf_s][lam_to_idx[lam]]
        th_out[tid] = {
            "lambda": lam,
            "expected_nmb": {s: float(mean_nmb[idx]) for idx, s in enumerate(strat_names)},
            "ceaf_chosen": ceaf_s,
            "p_cost_effective": float(p_ce),
            "p_cost_effective_pct": float(100.0 * p_ce),
            "evpi": evpi,
            "evpi_se": evpi_se,
            "evpi_per_person": evpi / pop,
        }

    min_draws = int(load_thresholds()["min_draws"])
    return {
        "draws": int(n_draws),
        "status": "computed" if n_draws >= min_draws else "indicative",
        "quadrant_share": quad,
        "delta_cost_interval": dc_int,
        "delta_health_interval": de_int,
        "icer_at_means": icer_means,
        "ceac": {"lambda": lam_grid, "share": shares, "ceaf": ceaf},
        "thresholds": th_out,
    }


# --------------------------------------------------------------------------- Run collector, artifact & claims (§7)
def _cid(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", str(name))


def _population_total(A) -> float:
    units = [A.by_id[i] for i in A.ids]
    tot = 0.0
    for u in units:
        for col in ("population", "pop", "n_people", "cohort_size"):
            if col in u and u[col] is not None:
                try:
                    v = float(u[col])
                    if v > 0.0:
                        tot += v
                        break
                except (TypeError, ValueError):
                    pass
    return tot if tot > 0.0 else float(max(len(units), 1))


def extract_events_and_prog_costs(A, out: Mapping, *, cost_overrides: Mapping[str, float] | None = None) -> tuple[dict, dict]:
    """Aggregate engine outcomes by age group and unfloored per-item programme costs (`floor=False`) per strategy."""
    ce = A.spec.raw["cost_effectiveness"]
    strategies = list(ce["strategies"])
    hm_events = list((ce["health_measure"].get("events") or {}).keys())
    cc_outcomes = [str(cc["outcome"]) for cc in (ce.get("consequence_costs") or [])]
    needed_outcomes = list(dict.fromkeys([*hm_events, *cc_outcomes]))

    units = [A.by_id[i] for i in A.ids]
    alloc = dict(A.alloc)
    if cost_overrides:
        items_copy = []
        for it in alloc.get("cost_items") or []:
            it2 = dict(it)
            if str(it2["id"]) in cost_overrides:
                it2["value"] = float(cost_overrides[str(it2["id"])])
            items_copy.append(it2)
        alloc["cost_items"] = items_copy
    fn = lambda u, p: out[str(u[A.spec.uid])]["cost"][p]  # noqa: E731
    cm = acosts.cost_matrix(alloc, units, outcome=fn, floor=False)

    events_by_s: dict[str, dict[str, dict[str, float]]] = {s: {oc: {} for oc in needed_outcomes} for s in strategies}
    prog_by_s: dict[str, dict[str, float]] = {s: {} for s in strategies}
    seen_outcomes: set[str] = set()
    for i in A.ids:
        row_u = out[i]
        yg_u = row_u.get("y_group") or {}
        y_u = row_u.get("y") or {}
        for s in strategies:
            for oc in needed_outcomes:
                by_g = (yg_u.get(s) or {}).get(oc)
                if isinstance(by_g, Mapping) and by_g:
                    seen_outcomes.add(oc)
                    for g, val in by_g.items():
                        events_by_s[s][oc][str(g)] = events_by_s[s][oc].get(str(g), 0.0) + float(val)
                elif s in y_u and oc in y_u[s]:
                    seen_outcomes.add(oc)
                    events_by_s[s][oc]["all"] = events_by_s[s][oc].get("all", 0.0) + float(y_u[s][oc])
            for iid, val in cm[i][s]["items"].items():
                prog_by_s[s][iid] = prog_by_s[s].get(iid, 0.0) + float(val)
    if A.ids and strategies:
        missing_oc = [oc for oc in needed_outcomes if oc not in seen_outcomes]
        if missing_oc:
            raise ValueError(
                f"cost_effectiveness outcome(s) {missing_oc} missing from engine outputs "
                "(must be produced by the engine and included in spec.outcomes())"
            )
    return events_by_s, prog_by_s


def extract_reported_outcomes(A, out: Mapping) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate every declared `spec.outcomes()` (primary + `outcomes_reported`) by strategy and subgroup."""
    ce = A.spec.raw["cost_effectiveness"]
    strategies = list(ce["strategies"])
    reported = list(dict.fromkeys(A.spec.outcomes()))
    res: dict[str, dict[str, dict[str, float]]] = {oc: {s: {} for s in strategies} for oc in reported}
    for i in A.ids:
        row_u = out[i]
        yg_u = row_u.get("y_group") or {}
        y_u = row_u.get("y") or {}
        for s in strategies:
            for oc in reported:
                by_g = (yg_u.get(s) or {}).get(oc)
                if isinstance(by_g, Mapping) and by_g:
                    for g, val in by_g.items():
                        res[oc][s][str(g)] = res[oc][s].get(str(g), 0.0) + float(val)
                elif s in y_u and oc in y_u[s]:
                    res[oc][s]["all"] = res[oc][s].get("all", 0.0) + float(y_u[s][oc])
    return res


class Collector:
    """Hooks into `uncertainty.run`'s `on_draw(out, events, cost, sampled)` so CEA reads the run's exact draws (§5.7)."""

    def __init__(self, A):
        self.A = A
        self.ce = A.spec.raw["cost_effectiveness"]
        self.perspectives = list(self.ce["perspectives"])
        self.strategies = list(self.ce["strategies"])
        self.reported_outcomes = list(dict.fromkeys(A.spec.outcomes()))
        self.life_table = None
        th = self.ce["time_horizon"]
        hm = self.ce["health_measure"]
        if th.get("deaths") == "lifetime" and any(
            isinstance(cfg, Mapping) and cfg.get("death") is True for cfg in (hm.get("events") or {}).values()
        ):
            self.life_table, errs = CEASPEC.load_life_table(A.spec)
            if errs:
                raise ValueError("; ".join(errs))
        self.costs: dict[str, dict[str, list[float]]] = {
            p: {s: [] for s in self.strategies} for p in self.perspectives
        }
        self.health: dict[str, dict[str, list[float]]] = {
            p: {s: [] for s in self.strategies} for p in self.perspectives
        }
        self.outcome_totals: dict[str, dict[str, list[float]]] = {
            oc: {s: [] for s in self.strategies} for oc in self.reported_outcomes
        }
        self.outcome_groups: dict[str, dict[str, dict[str, list[float]]]] = {
            oc: {} for oc in self.reported_outcomes
        }
        self.ref_hl: list[float] = []
        self.n_draws = 0

    def add(self, out, events, cost, sampled=None) -> None:
        smp = sampled or {}
        w_ov = {k[3:]: float(v) for k, v in smp.items() if isinstance(k, str) and k.startswith("hw:")}
        c_mult = {k[5:]: float(v) for k, v in smp.items() if isinstance(k, str) and k.startswith("cost:")}
        evs, prog = extract_events_and_prog_costs(self.A, out)
        units = [self.A.by_id[i] for i in self.A.ids]
        tot = compose_perspective_totals(
            self.A.spec, units, evs, prog, life_table=self.life_table, weight_overrides=w_ov, cost_mult=c_mult,
        )
        for p in self.perspectives:
            for s in self.strategies:
                c_val, e_val = tot[p]["strategies_ce"][s]
                self.costs[p][s].append(float(c_val))
                self.health[p][s].append(float(e_val))
        rep_ev = extract_reported_outcomes(self.A, out)
        for oc in self.reported_outcomes:
            all_grps = sorted({g for s in self.strategies for g in rep_ev[oc][s]})
            has_sub = len(all_grps) > 1 or any(g != "all" for g in all_grps)
            for s in self.strategies:
                self.outcome_totals[oc][s].append(float(sum(rep_ev[oc][s].values())))
            seen_grps = set(all_grps) if has_sub else set()
            if has_sub:
                for g in all_grps:
                    gd = self.outcome_groups[oc].setdefault(g, {s: [0.0] * self.n_draws for s in self.strategies})
                    for s in self.strategies:
                        gd[s].append(float(rep_ev[oc][s].get(g, 0.0)))
            for g, gd in self.outcome_groups[oc].items():
                if g not in seen_grps:
                    for s in self.strategies:
                        gd[s].append(0.0)
        self.ref_hl.append(float(tot[self.perspectives[0]]["ref_health_loss"]))
        self.n_draws += 1


def _strategy_record_with_status(row: dict, is_ref: bool) -> dict:
    """Expose §7 strategy row where `status` is `"icer"` only in the valid north-east frontier case."""
    out = dict(row)
    if out["status"] == "frontier":
        if is_ref and out["frontier_rank"] == 0:
            out["status"] = "reference"
        elif out["icer_status"] is not None:
            out["status"] = out["icer_status"]
    return out


def find_switching_bracket(
    eval_fn: Callable[[float], Mapping[str, tuple[float, float]]],
    lo: float,
    hi: float,
    lam: float,
    *,
    reference: str | None = None,
    max_evals: int | None = None,
    bracket_rel: float | None = None,
) -> dict:
    """Bisection switching-value search on real evaluations within `[lo, hi]` (§6).
    Never extrapolates; returns evaluated bracket `flips_at: [a, b]` or `no_flip_in_range`."""
    th = load_thresholds()
    cap = int(th["max_switch_evaluations"]) if max_evals is None else int(max_evals)
    rel_tol = float(th["switch_bracket_rel"]) if bracket_rel is None else float(bracket_rel)
    lo_f, hi_f, lam_f = float(lo), float(hi), float(lam)
    span = hi_f - lo_f
    if span <= 0.0:
        raise ValueError(f"find_switching_bracket: invalid range [{lo_f}, {hi_f}]")

    def _eval(x: float) -> tuple[str, dict[str, float]]:
        st = eval_fn(float(x))
        ref = reference if reference in st else next(iter(st))
        ch = nmb_choice(st, lam_f, reference=ref)
        return ch["chosen"], ch["nmb"]

    c_lo, nmb_lo = _eval(lo_f)
    c_hi, nmb_hi = _eval(hi_f)
    evals = 2
    if c_lo == c_hi:
        return {
            "verdict": "no_flip_in_range",
            "chosen_lo": c_lo,
            "chosen_hi": c_hi,
            "flips_at": None,
            "flip_lo": None,
            "flip_hi": None,
            "evaluations": evals,
            "non_monotone": False,
        }

    # Track NMB margin (NMB[c_hi] - NMB[c_lo]) across evaluated x to flag non-monotonicity
    pts: list[tuple[float, float]] = [
        (lo_f, nmb_lo[c_hi] - nmb_lo[c_lo]),
        (hi_f, nmb_hi[c_hi] - nmb_hi[c_lo]),
    ]
    a, b = lo_f, hi_f
    ca, cb = c_lo, c_hi
    while evals < cap and (b - a) > rel_tol * span:
        mid = 0.5 * (a + b)
        cm, nmb_m = _eval(mid)
        evals += 1
        pts.append((mid, nmb_m[c_hi] - nmb_m[c_lo]))
        if cm == ca:
            a = mid
        else:
            b, cb = mid, cm
    pts.sort(key=lambda t: t[0])
    diffs = [p1[1] - p0[1] for p0, p1 in zip(pts, pts[1:])]
    non_mono = any(d < -1e-9 for d in diffs) and any(d > 1e-9 for d in diffs)
    return {
        "verdict": "flips",
        "chosen_lo": ca,
        "chosen_hi": cb,
        "flips_at": [float(a), float(b)],
        "flip_lo": float(a),
        "flip_hi": float(b),
        "evaluations": evals,
        "non_monotone": non_mono,
    }


def run_switching_tests(A, out0: Mapping, *, life_table=None) -> list[dict]:
    """Generate and execute harness §6 CEA decision tests (discount_rate, health_weight, consequence_cost, timing)."""
    ce = A.spec.raw["cost_effectiveness"]
    first_p = ce["perspectives"][0]
    ref = ce["reference"]
    thresholds = list(ce["thresholds"])
    units = [A.by_id[i] for i in A.ids]
    evs0, prog0 = extract_events_and_prog_costs(A, out0)
    base_tot = compose_perspective_totals(A.spec, units, evs0, prog0, life_table=life_table)[first_p]["strategies_ce"]
    base_chosen = {
        str(t["id"]): nmb_choice(base_tot, float(t["lambda"] if "lambda" in t else t["usd_per_unit"]),
                                 reference=ref)["chosen"]
        for t in thresholds
    }

    rows: list[dict] = []

    def _discrete_row(tid: str, inp: str, cases: list[tuple[str, dict]]) -> dict:
        th_map: dict[str, dict] = {}
        max_nmb_span = 0.0
        for j, t in enumerate(thresholds):
            t_id = str(t["id"])
            lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
            changed = []
            nmbs_case = []
            for label, kw in cases:
                ce_c = compose_perspective_totals(A.spec, units, evs0, prog0, life_table=life_table, **kw)[first_p]["strategies_ce"]
                ch = nmb_choice(ce_c, lam, reference=ref)
                nmbs_case.append(max(ch["nmb"].values()) - ch["nmb"][ref])
                if ch["chosen"] != base_chosen[t_id]:
                    changed.append({"case": label, "chosen": ch["chosen"]})
            if j == 0 and len(nmbs_case) >= 2:
                max_nmb_span = max(nmbs_case) - min(nmbs_case)
            th_map[t_id] = {
                "verdict": "flips" if changed else "no_flip_in_range",
                "flips_at": None,
                "flip_lo": None,
                "flip_hi": None,
                "changes": changed,
                "evaluations": len(cases),
            }
        return {
            "test_id": tid, "input": inp, "range": None, "nmb_span": float(max_nmb_span),
            "scenarios": [str(lbl) for lbl, _ in cases], "thresholds": th_map,
        }

    # 1. Discount rate tests (0% both; 5% both; 0% health only) with uniform-cancellation audit
    dr_cases = [
        ("zero_both", {"discount_overrides": {"costs": 0.0, "health": 0.0}}),
        ("five_both", {"discount_overrides": {"costs": 0.05, "health": 0.05}}),
        ("zero_health_only", {"discount_overrides": {"health": 0.0}}),
    ]
    dr_row = _discrete_row("discount_rate", "discount_rate", dr_cases)
    # Detect mathematical uniform_accrual cancellation where shifting both rates identically leaves every ICER invariant
    ce_0b = compose_perspective_totals(A.spec, units, evs0, prog0, life_table=life_table,
                                       discount_overrides={"costs": 0.0, "health": 0.0})[first_p]["strategies_ce"]
    ce_5b = compose_perspective_totals(A.spec, units, evs0, prog0, life_table=life_table,
                                       discount_overrides={"costs": 0.05, "health": 0.05})[first_p]["strategies_ce"]
    max_icer_shift = 0.0
    n_icers_checked = 0
    r_c0, r_h0 = base_tot[ref]
    for s_k in ce["strategies"]:
        if s_k == ref:
            continue
        dh_b = float(base_tot[s_k][1] - r_h0)
        if abs(dh_b) <= 1e-12:
            continue
        ic_b = float(base_tot[s_k][0] - r_c0) / dh_b
        for ce_alt in (ce_0b, ce_5b):
            dh_a = float(ce_alt[s_k][1] - ce_alt[ref][1])
            if abs(dh_a) <= 1e-12:
                continue
            ic_a = float(ce_alt[s_k][0] - ce_alt[ref][0]) / dh_a
            rel_s = abs(ic_a - ic_b) / max(1.0, abs(ic_b))
            max_icer_shift = max(max_icer_shift, rel_s)
            n_icers_checked += 1
    if n_icers_checked > 0 and max_icer_shift <= 1e-9:
        dr_row["uniform_rate_invariant"] = True
        dr_row["note"] = (
            "equal-rate cost and health discounting (0%/5% both) cancels identically under uniform_accrual "
            "without lifetime YLLs or time-resolved flows; use deaths: lifetime (with life_table) or annual "
            "windows to test equal-rate discount sensitivity"
        )
    else:
        dr_row["uniform_rate_invariant"] = False
    rows.append(dr_row)

    # 2. Timing bounds when uniform_accrual
    if (ce.get("discounting") or {}).get("timing", "uniform_accrual") == "uniform_accrual":
        rows.append(_discrete_row("timing", "timing", [
            ("start_of_window", {"timing_override": "start"}),
            ("end_of_window", {"timing_override": "end"}),
        ]))

    # 3. Health-weight range tests with switching bisection
    hm = ce["health_measure"]
    wkey = "yld" if hm["kind"] == "dalys" else "qaly"
    for oc, cfg in sorted((hm.get("events") or {}).items()):
        if not isinstance(cfg, Mapping) or cfg.get("death") is True:
            continue
        wsub = cfg.get(wkey) or {}
        rng = wsub.get("range")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            lo, hi = float(rng[0]), float(rng[1])

            def _eval_w(v: float, _oc: str = oc) -> dict[str, tuple[float, float]]:
                return compose_perspective_totals(
                    A.spec, units, evs0, prog0, life_table=life_table, weight_overrides={_oc: float(v)},
                )[first_p]["strategies_ce"]

            th_map = {}
            span_0 = 0.0
            for j, t in enumerate(thresholds):
                t_id = str(t["id"])
                lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                sw = find_switching_bracket(_eval_w, lo, hi, lam, reference=ref)
                th_map[t_id] = sw
                if j == 0:
                    s_lo, s_hi = _eval_w(lo), _eval_w(hi)
                    m_lo = max(lam * e - c for c, e in s_lo.values()) - (lam * s_lo[ref][1] - s_lo[ref][0])
                    m_hi = max(lam * e - c for c, e in s_hi.values()) - (lam * s_hi[ref][1] - s_hi[ref][0])
                    span_0 = abs(m_hi - m_lo)
            rows.append({"test_id": f"health_weight_{_cid(oc)}", "input": f"health_weight:{oc}",
                         "range": [lo, hi], "nmb_span": float(span_0), "thresholds": th_map})

    # 4. Consequence-cost range tests with switching bisection
    for cc in (ce.get("consequence_costs") or []):
        rng = cc.get("range")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            cid_cc = str(cc["id"])
            lo, hi = float(rng[0]), float(rng[1])

            def _eval_cc(v: float, _cid: str = cid_cc) -> dict[str, tuple[float, float]]:
                return compose_perspective_totals(
                    A.spec, units, evs0, prog0, life_table=life_table, consequence_overrides={_cid: float(v)},
                )[first_p]["strategies_ce"]

            th_map = {}
            span_0 = 0.0
            for j, t in enumerate(thresholds):
                t_id = str(t["id"])
                lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                sw = find_switching_bracket(_eval_cc, lo, hi, lam, reference=ref)
                th_map[t_id] = sw
                if j == 0:
                    s_lo, s_hi = _eval_cc(lo), _eval_cc(hi)
                    m_lo = max(lam * e - c for c, e in s_lo.values()) - (lam * s_lo[ref][1] - s_lo[ref][0])
                    m_hi = max(lam * e - c for c, e in s_hi.values()) - (lam * s_hi[ref][1] - s_hi[ref][0])
                    span_0 = abs(m_hi - m_lo)
            rows.append({"test_id": f"consequence_cost_{_cid(cid_cc)}", "input": f"consequence_cost:{cid_cc}",
                         "range": [lo, hi], "nmb_span": float(span_0), "thresholds": th_map})

    rows.sort(key=lambda r: (-float(r["nmb_span"]), r["test_id"]))
    return rows


def allocation_addon(A, out0: Mapping, cost0: Mapping, plan: Mapping[str, str], *, life_table=None) -> dict:
    """§9 Composition with allocation: per-unit frontiers, per-package totals, plan vs comparator,
    and no-envelope NMB-optimal plan solved via `A.solve` with the budget row removed (CE14)."""
    ce = A.spec.raw["cost_effectiveness"]
    first_p = ce["perspectives"][0]
    ref = ce["reference"]
    thresholds = list(ce["thresholds"])
    hm_events = list((ce["health_measure"].get("events") or {}).keys())
    cc_outcomes = [str(cc["outcome"]) for cc in (ce.get("consequence_costs") or [])]
    needed = list(dict.fromkeys([*hm_events, *cc_outcomes]))

    units = [A.by_id[i] for i in A.ids]
    fn = lambda u, p: out0[str(u[A.spec.uid])]["cost"][p]  # noqa: E731
    cm = acosts.cost_matrix(A.alloc, units, outcome=fn, floor=False)

    # 1. Per-unit totals & incremental frontier over each unit's feasible packages
    feas_map = (A.feas.get("feasible") if isinstance(A.feas, Mapping) and "feasible" in A.feas else A.feas) or {}
    per_unit: dict[str, dict] = {}
    unit_ce: dict[str, dict[str, tuple[float, float]]] = {}
    for u_id in A.ids:
        u_row = A.by_id[u_id]
        u_feas = feas_map.get(u_id) or {}
        feas_pks = [p for p in ce["strategies"] if (bool(u_feas.get(p)) if isinstance(u_feas, Mapping) else p in u_feas)]
        if ref not in feas_pks:
            feas_pks = [ref, *feas_pks]
        evs_u: dict[str, dict[str, dict[str, float]]] = {}
        prog_u: dict[str, dict[str, float]] = {}
        eval_pks = list(dict.fromkeys([*ce["strategies"], *A.pk]))
        for s in eval_pks:
            evs_u[s] = {}
            yg_u = out0[u_id].get("y_group") or {}
            y_u = out0[u_id].get("y") or {}
            for oc in needed:
                by_g = (yg_u.get(s) or {}).get(oc)
                if isinstance(by_g, Mapping) and by_g:
                    evs_u[s][oc] = {str(g): float(v) for g, v in by_g.items()}
                else:
                    evs_u[s][oc] = {"all": float((y_u.get(s) or {}).get(oc, 0.0))}
            prog_u[s] = {iid: float(v) for iid, v in cm[u_id][s]["items"].items()}
        tot_u = compose_perspective_totals(
            A.spec, [u_row], evs_u, prog_u, life_table=life_table, strategies=eval_pks
        )[first_p]
        ce_feas = {p: tot_u["strategies_ce"][p] for p in feas_pks}
        unit_ce[u_id] = tot_u["strategies_ce"]
        inc_u = incremental_analysis(ce_feas, ref, ref_health_loss=tot_u["ref_health_loss"]) if len(ce_feas) >= 2 else {
            "frontier": list(ce_feas.keys()), "strategies": {},
        }
        chosen_by_t = {
            str(t["id"]): nmb_choice(ce_feas, float(t["lambda"] if "lambda" in t else t["usd_per_unit"]),
                                     reference=ref, frontier=inc_u["frontier"])["chosen"]
            for t in thresholds
        }
        per_unit[u_id] = {
            "feasible": feas_pks,
            "frontier": inc_u["frontier"],
            "strategies": {s: _strategy_record_with_status(r, s == ref) for s, r in inc_u["strategies"].items()},
            "chosen_by_threshold": chosen_by_t,
            "plan_package": plan[u_id],
        }

    # 2. Per-package summary across units receiving each package in `plan`
    by_pkg: dict[str, dict] = {}
    for pk in list(dict.fromkeys([*ce["strategies"], *(plan[i] for i in A.ids)])):
        u_ids = [i for i in A.ids if plan[i] == pk]
        if not u_ids:
            continue
        dc = sum(unit_ce[i][pk][0] - unit_ce[i][ref][0] for i in u_ids)
        de = sum(unit_ce[i][pk][1] - unit_ce[i][ref][1] for i in u_ids)
        st_p, iv_p = evaluate_ratio_guard(dc, de)
        by_pkg[pk] = {"units": len(u_ids), "delta_cost": float(dc), "delta_health": float(de),
                      "status": st_p, "icer": iv_p}

    # 3. Recommended plan vs comparator (funded plan)
    plan_c = sum(unit_ce[i][plan[i]][0] for i in A.ids)
    plan_e = sum(unit_ce[i][plan[i]][1] for i in A.ids)
    ref_c = sum(unit_ce[i][ref][0] for i in A.ids)
    ref_e = sum(unit_ce[i][ref][1] for i in A.ids)
    p_dc, p_de = plan_c - ref_c, plan_e - ref_e
    p_st, p_iv = evaluate_ratio_guard(p_dc, p_de)
    plan_vs_ref = {
        "cost": float(plan_c), "health": float(plan_e),
        "delta_cost": float(p_dc), "delta_health": float(p_de),
        "status": p_st, "icer": p_iv,
        "nmb_by_threshold": {
            str(t["id"]): float(float(t["lambda"] if "lambda" in t else t["usd_per_unit"]) * p_de - p_dc)
            for t in thresholds
        },
    }

    # 4. No-envelope plan at each threshold using toolkit ILP (`A.solve` with unbinding budget)
    # Scope candidates strictly to `ce["strategies"]` so no_envelope stays consistent with per_unit frontiers/choices.
    from toolkit.analysis.core import auxiliary
    no_env: dict[str, dict] = {}
    ce_strat_set = set(ce["strategies"])
    zero_cost = {i: {p: 0.0 for p in A.pk} for i in A.ids}
    for t in thresholds:
        tid = str(t["id"])
        lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
        nmb_ben = {
            i: {p: (lam * unit_ce[i][p][1] - unit_ce[i][p][0]) if (p in ce_strat_set and p in unit_ce[i]) else -1e18 for p in A.pk}
            for i in A.ids
        }
        with auxiliary(A, "cea_no_envelope"):
            sol_ne = A.solve(nmb_ben, zero_cost, budget=1e18, budget_exact=False)
        ch_ne = sol_ne["choice"]
        ne_c = sum(unit_ce[i][ch_ne[i]][0] for i in A.ids)
        ne_e = sum(unit_ce[i][ch_ne[i]][1] for i in A.ids)
        diff_u = [i for i in A.ids if ch_ne[i] != plan[i]]
        no_env[tid] = {
            "lambda": lam,
            "choice": ch_ne,
            "cost": float(ne_c),
            "health": float(ne_e),
            "n_units_differ": len(diff_u),
            "units_differ": diff_u,
            "savings_note": "consequence savings are reported beside the envelope and never added to it",
        }

    return {
        "perspective": first_p,
        "per_unit": per_unit,
        "by_package": by_pkg,
        "plan_vs_reference": plan_vs_ref,
        "no_envelope": no_env,
        "implied_price_note": "derived from frontier marginal cost per unit health at envelope; LP relaxation solver.budget_dual is not used",
    }


def _horizon_budget_impact(ce: Mapping, A, evs: Mapping, prog: Mapping, tot: Mapping,
                           p: str, first_chosen: str, horizon_len: float) -> dict:
    """Compute undiscounted per-payer and per-strategy fiscal budget impact over `horizon_len`."""
    ref = ce["reference"]
    payers_map = {str(k): str(v) for k, v in (ce.get("payers") or {}).items()}
    prices_cfg = A.spec.raw["options"].get("prices") or {}
    p_payers = ("health_system",) if p == "health_system" else tuple(CEASPEC.PAYERS)
    ce_map = tot[p]["strategies_ce"]
    undisc_prog_py: dict[str, dict[str, float]] = {}
    undisc_cons_py: dict[str, dict[str, float]] = {}
    for s_tag in ce["strategies"]:
        pg_py = {py: 0.0 for py in CEASPEC.PAYERS}
        for iid, raw_c in (prog.get(s_tag) or {}).items():
            pg_py[payers_map.get(iid, "health_system")] += float(raw_c)
        cs_py = {py: 0.0 for py in CEASPEC.PAYERS}
        for cc in (ce.get("consequence_costs") or []):
            n_ev = sum(float(v) for v in (evs[s_tag].get(str(cc["outcome"])) or {}).values())
            u_val = float(cc["value"]) * acosts._factor(cc, prices_cfg)
            cs_py[str(cc["payer"])] += n_ev * u_val
        undisc_prog_py[s_tag] = pg_py
        undisc_cons_py[s_tag] = cs_py
    bi_by_payer = {
        py: ((undisc_prog_py[first_chosen][py] + undisc_cons_py[first_chosen][py])
             - (undisc_prog_py[ref][py] + undisc_cons_py[ref][py])) / horizon_len
        for py in CEASPEC.PAYERS
    }
    ref_prog_p = sum(undisc_prog_py[ref][py] for py in p_payers)
    ref_cons_p = sum(undisc_cons_py[ref][py] for py in p_payers)
    bi_by_strategy: dict[str, dict] = {}
    for s_tag in ce["strategies"]:
        gross_tot = sum(undisc_prog_py[s_tag][py] for py in p_payers)
        cons_tot = sum(undisc_cons_py[s_tag][py] for py in p_payers)
        gross_d = gross_tot - ref_prog_p
        cons_d = cons_tot - ref_cons_p
        net_tot = gross_d + cons_d
        tot_by_py = {
            py: float((undisc_prog_py[s_tag][py] + undisc_cons_py[s_tag][py])
                      - (undisc_prog_py[ref][py] + undisc_cons_py[ref][py]))
            for py in CEASPEC.PAYERS
        }
        bi_by_strategy[s_tag] = {
            "gross_program_total": float(gross_tot),
            "gross_program_annual": float(gross_tot / horizon_len),
            "consequence_total": float(cons_tot),
            "consequence_annual": float(cons_tot / horizon_len),
            "gross_delta_vs_ref": float(gross_d),
            "consequence_delta_vs_ref": float(cons_d),
            "net_total_vs_ref": float(net_tot),
            "net_annual_vs_ref": float(net_tot / horizon_len),
            "discounted_net_total_vs_ref": float(ce_map[s_tag][0] - ce_map[ref][0]),
            "total_by_payer": tot_by_py,
            "annual_by_payer": {py: float(v / horizon_len) for py, v in tot_by_py.items()},
        }
    return {
        "chosen": first_chosen,
        "reference": ref,
        "horizon_years": float(horizon_len),
        "annual_by_payer": bi_by_payer,
        "by_strategy": bi_by_strategy,
    }


def _evaluate_window_out(A, out0: Mapping, primary_win: tuple[float, float], target_win: tuple[float, float]) -> Mapping:
    """Return `out0` directly when `(start, stop)` matches the primary horizon; otherwise evaluate `A.model` on
    the requested `(start, stop)` window (DirectModel)."""
    if abs(target_win[0] - primary_win[0]) <= 1e-9 and abs(target_win[1] - primary_win[1]) <= 1e-9:
        return out0
    if not hasattr(A.model, "horizon") or not callable(getattr(A.model, "predict", None)):
        return out0
    from toolkit.engines.contract import Horizon as _Hz
    z0 = {i: v[0] for i, v in A.calibrate(A.theta0).items()}
    orig_hz = A.model.horizon
    A.model.horizon = _Hz(orig_hz.start, orig_hz.stop, (float(target_win[0]), float(target_win[1])),
                          dict(orig_hz.windows or {}))
    try:
        return A.model.predict(z0, A.theta0, A.ids)
    finally:
        A.model.horizon = orig_hz


def _run_reporting_horizons(A, out0: Mapping, evs0: Mapping, prog0: Mapping, units: list[dict],
                            life_table: list[tuple[float, float]] | None) -> tuple[dict, dict]:
    """Evaluate optional `cost_effectiveness.reporting_horizons` side-by-side with the primary horizon."""
    ce = A.spec.raw["cost_effectiveness"]
    rh_list = ce.get("reporting_horizons") or []
    if not rh_list:
        return {}, {}
    ref = ce["reference"]
    th_prim = ce["time_horizon"]
    prim_win = (float(th_prim["start"]), float(th_prim["stop"]))
    perspectives = list(ce["perspectives"])
    thresholds = list(ce["thresholds"])
    item_comp = {str(it["id"]): str(it["component"]) for it in (A.spec.raw["options"].get("cost_items") or []) if isinstance(it, Mapping)}
    win_cache: dict[tuple[float, float], tuple[Mapping, dict, dict]] = {prim_win: (out0, dict(evs0), dict(prog0))}
    horizons_out: dict[str, dict] = {}
    ctx_by_hid: dict[str, dict] = {}
    for rh in rh_list:
        hid = str(rh["id"])
        h_win = (float(rh["start"]), float(rh["stop"]))
        h_len = max(h_win[1] - h_win[0], 1e-12)
        if h_win not in win_cache:
            out_h = _evaluate_window_out(A, out0, prim_win, h_win)
            evs_h, prog_h = extract_events_and_prog_costs(A, out_h)
            win_cache[h_win] = (out_h, evs_h, prog_h)
        out_h, evs_h, prog_h = win_cache[h_win]
        tot_h = compose_perspective_totals(A.spec, units, evs_h, prog_h, life_table=life_table, horizon_override=rh)
        inc_prices = bool(rh.get("include_prices", True))
        p_map: dict[str, dict] = {}
        for p in perspectives:
            ce_map = tot_h[p]["strategies_ce"]
            inc = incremental_analysis(ce_map, ref, ref_health_loss=tot_h[p]["ref_health_loss"])
            strat_rows = {s: _strategy_record_with_status(r, s == ref) for s, r in inc["strategies"].items()}
            th_rec = {}
            for t in thresholds:
                tid = str(t["id"])
                lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                ch = nmb_choice(ce_map, lam, reference=ref, frontier=inc["frontier"])
                th_rec[tid] = {"lambda": lam, "chosen": ch["chosen"], "nmb": ch["nmb"], "tie": ch["tie"]}
            first_ch = th_rec[str(thresholds[0]["id"])]["chosen"]
            bi_h = _horizon_budget_impact(ce, A, evs_h, prog_h, tot_h, p, first_ch, h_len)
            prices_h: dict[str, dict] = {}
            if inc_prices:
                for pr in (ce.get("prices") or []):
                    pid = str(pr["id"])
                    iid = str(pr["cost_item"])
                    p_lo, p_hi = float(pr["range"][0]), float(pr["range"][1])
                    p_grid = [float(v) for v in pr["grid"]]
                    comp_name = item_comp.get(iid)
                    target_s = str(pr["strategy"]) if pr.get("strategy") else next(
                        (s for s in ce["strategies"] if s != ref and comp_name in (A.pk.get(s) or ())),
                        next((s for s in ce["strategies"] if s != ref), ref),
                    )
                    if target_s == ref:
                        target_s = next((s for s in ce["strategies"] if s != ref), ref)
                    def _eval_h(val: float, _iid: str = iid, _p: str = p, _out=out_h, _evs=evs_h, _rh=rh):
                        _, pg = extract_events_and_prog_costs(A, _out, cost_overrides={_iid: float(val)})
                        return compose_perspective_totals(A.spec, units, _evs, pg, life_table=life_table, horizon_override=_rh)[_p]["strategies_ce"]
                    thr_vs_ref_h: dict[str, dict] = {}
                    cs_vs_ref_h: dict | None = None
                    if target_s != ref:
                        for t in thresholds:
                            tid = str(t["id"])
                            t_lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                            thr_vs_ref_h[tid] = threshold_price(
                                lambda v, _e=_eval_h, _ts=target_s, _r=ref: {k: _e(v)[k] for k in (_r, _ts)},
                                target_s, t_lam, p_lo, p_hi, p_grid,
                            )
                        cs_vs_ref_h = threshold_price(
                            lambda v, _e=_eval_h, _ts=target_s, _r=ref: {k: _e(v)[k] for k in (_r, _ts)},
                            target_s, 0.0, p_lo, p_hi, p_grid,
                        )
                    prices_h[pid] = {
                        "cost_item": iid,
                        "strategy": target_s,
                        "threshold_vs_ref": thr_vs_ref_h,
                        **({"cost_saving_vs_ref": cs_vs_ref_h} if cs_vs_ref_h is not None else {}),
                    }
            p_map[p] = {
                "strategies": strat_rows,
                "frontier": inc["frontier"],
                "thresholds": th_rec,
                "budget_impact": bi_h,
                **({"prices": prices_h} if prices_h else {}),
            }
        horizons_out[hid] = {
            "id": hid,
            "start": h_win[0],
            "stop": h_win[1],
            "horizon_years": float(h_len),
            "deaths": str(rh["deaths"]),
            "perspectives": p_map,
        }
        ctx_by_hid[hid] = {"out": out_h, "evs": evs_h, "prog": prog_h, "tot": tot_h, "win": h_win, "len": h_len, "override": rh}
    return horizons_out, ctx_by_hid


def _run_budget_envelopes(A, out0: Mapping, evs0: Mapping, prog0: Mapping, tot0: Mapping,
                          persp_out: Mapping, horizons_out: Mapping, ctx_by_hid: Mapping,
                          units: list[dict], life_table: list[tuple[float, float]] | None) -> dict | None:
    """Evaluate standalone `cost_effectiveness.budget_envelopes` (Tier 1 fiscal feasibility + linear scaling;
    Tier 2 mechanistic `brentq` uptake scaling when `uptake_control` is declared)."""
    ce = A.spec.raw["cost_effectiveness"]
    be_cfg = ce.get("budget_envelopes")
    if not isinstance(be_cfg, Mapping) or not (be_cfg.get("envelopes") or []):
        return None
    from scipy.optimize import brentq
    from toolkit.engines.contract import Horizon as _Hz

    basis = str(be_cfg.get("basis") or "gross_program")
    period = str(be_cfg.get("period") or "annual")
    hid = str(be_cfg.get("horizon_id") or "primary")
    ref = ce["reference"]
    first_p = ce["perspectives"][0]
    thresholds = list(ce["thresholds"])
    uc_map = be_cfg.get("uptake_control") if isinstance(be_cfg.get("uptake_control"), Mapping) else {}

    if hid != "primary" and hid in ctx_by_hid:
        ctx = ctx_by_hid[hid]
        out_u0, evs_u0, prog_u0, tot_u0 = ctx["out"], ctx["evs"], ctx["prog"], ctx["tot"]
        h_win, h_len, h_ov = ctx["win"], ctx["len"], ctx["override"]
        bi_by_s = horizons_out[hid]["perspectives"][first_p]["budget_impact"]["by_strategy"]
    else:
        th_prim = ce["time_horizon"]
        out_u0, evs_u0, prog_u0, tot_u0 = out0, evs0, prog0, tot0
        h_win = (float(th_prim["start"]), float(th_prim["stop"]))
        h_len = max(h_win[1] - h_win[0], 1e-12)
        h_ov = None
        bi_by_s = persp_out[first_p]["budget_impact"]["by_strategy"]

    def _extract_spend(bi_s_row: Mapping) -> float:
        if basis == "net_health_system":
            return float(bi_s_row["net_annual_vs_ref"] if period == "annual" else bi_s_row["net_total_vs_ref"])
        if basis == "incremental_program":
            gd = float(bi_s_row["gross_delta_vs_ref"])
            return float(gd / h_len) if period == "annual" else gd
        return float(bi_s_row["gross_program_annual"] if period == "annual" else bi_s_row["gross_program_total"])

    ref_spend = _extract_spend(bi_by_s[ref]) if ref in bi_by_s else 0.0
    z0 = {i: v[0] for i, v in A.calibrate(A.theta0).items()} if uc_map else {}
    ce_base = tot_u0[first_p]["strategies_ce"]
    ref_c0, ref_h0 = ce_base[ref]
    non_ref = [s for s in ce["strategies"] if s != ref]

    def _eval_mech_strategy(s_name: str, param_name: str, u_val: float) -> tuple[float, float, float]:
        """Return `(spend, delta_cost_vs_ref, delta_health_vs_ref)` for strategy `s_name` at uptake `u_val`."""
        orig_hz = getattr(A.model, "horizon", None)
        orig_pkgs = getattr(A.model, "packages", None)
        try:
            if orig_hz is not None:
                A.model.horizon = _Hz(orig_hz.start, orig_hz.stop, h_win, dict(orig_hz.windows or {}))
            if isinstance(orig_pkgs, list):
                A.model.packages = [s_name]
            out_s = A.model.predict(z0, dict(A.theta0, **{param_name: float(u_val)}), A.ids)
        finally:
            if orig_hz is not None:
                A.model.horizon = orig_hz
            if orig_pkgs is not None:
                A.model.packages = orig_pkgs
        merged = {
            uid: {
                k: dict(out_u0[uid][k], **{s_name: out_s[uid][k][s_name]})
                for k in ("y", "y_group", "cost")
                if k in out_u0[uid] and k in out_s[uid]
            }
            for uid in A.ids
        }
        evs_m, prog_m = extract_events_and_prog_costs(A, merged)
        tot_m = compose_perspective_totals(A.spec, units, evs_m, prog_m, life_table=life_table, horizon_override=h_ov)
        bi_m = _horizon_budget_impact(ce, A, evs_m, prog_m, tot_m, first_p, s_name, h_len)["by_strategy"][s_name]
        c_m, h_m = tot_m[first_p]["strategies_ce"][s_name]
        return _extract_spend(bi_m), float(c_m - ref_c0), float(h_m - ref_h0)

    env_results: dict[str, dict] = {}
    for env in be_cfg["envelopes"]:
        eid = str(env["id"])
        cap_usd = float(env["usd"])
        headroom_usd = float(cap_usd - ref_spend)
        strat_res: dict[str, dict] = {}
        for s_name in non_ref:
            full_spend = _extract_spend(bi_by_s[s_name])
            dc_full = float(ce_base[s_name][0] - ref_c0)
            dh_full = float(ce_base[s_name][1] - ref_h0)
            fits = full_spend <= cap_usd + 1e-9
            gap = float(full_spend - cap_usd)
            extra_meta: dict[str, float] = {}
            if fits:
                scale = 1.0
                spend_eff, dc_eff, dh_eff = full_spend, dc_full, dh_full
                mode = "full_scale_fits"
            elif s_name in uc_map and hasattr(A.model, "predict"):
                uc_s = uc_map[s_name]
                pm = str(uc_s["parameter"])
                lo, hi = float(uc_s["bounds"][0]), float(uc_s["bounds"][1])
                sp_lo, dc_lo, dh_lo = _eval_mech_strategy(s_name, pm, lo)
                sp_hi, dc_hi, dh_hi = _eval_mech_strategy(s_name, pm, hi)
                if sp_hi <= cap_usd + 1e-9:
                    scale, spend_eff, dc_eff, dh_eff, mode = hi, sp_hi, dc_hi, dh_hi, "mechanistic_fits_at_hi"
                elif sp_lo >= cap_usd - 1e-9:
                    # The declared uptake_control parameter alone cannot bring spend under cap (e.g. a base
                    # component or status-quo baseline remains active at u=lo). Apply transparent fractional
                    # population scaling on incremental spend when headroom > 0, else mark infeasible at cap.
                    extra_meta["mechanistic_floor_spend_usd"] = float(sp_lo)
                    extra_meta["mechanistic_u_lo"] = float(lo)
                    inc_lo = float(sp_lo - ref_spend) if basis == "gross_program" else float(sp_lo)
                    if headroom_usd > 1e-6 and inc_lo > 1e-6:
                        alpha = max(0.0, min(1.0, headroom_usd / inc_lo))
                        spend_eff = float(ref_spend + alpha * inc_lo) if basis == "gross_program" else float(alpha * sp_lo)
                        dc_eff, dh_eff = float(alpha * dc_lo), float(alpha * dh_lo)
                        scale = float(alpha)
                        mode = "linear_proportional_below_mech_floor"
                    else:
                        scale, spend_eff, dc_eff, dh_eff, mode = lo, sp_lo, dc_lo, dh_lo, "mechanistic_above_cap_at_lo"
                else:
                    try:
                        u_star = float(brentq(lambda u_: _eval_mech_strategy(s_name, pm, u_)[0] - cap_usd, lo, hi, xtol=1e-4, maxiter=24))
                        spend_eff, dc_eff, dh_eff = _eval_mech_strategy(s_name, pm, u_star)
                        scale, mode = u_star, "mechanistic_brentq"
                    except ValueError:
                        inc_f = float(full_spend - ref_spend) if basis == "gross_program" else float(full_spend)
                        alpha = max(0.0, min(1.0, headroom_usd / max(inc_f, 1e-12))) if headroom_usd > 0.0 else 0.0
                        spend_eff = float(ref_spend + alpha * inc_f) if basis == "gross_program" else float(alpha * full_spend)
                        scale, dc_eff, dh_eff, mode = alpha, alpha * dc_full, alpha * dh_full, "linear_proportional"
            else:
                inc_f = float(full_spend - ref_spend) if basis == "gross_program" else float(full_spend)
                if basis == "gross_program" and headroom_usd <= 1e-6 and full_spend > cap_usd + 1e-9:
                    scale, spend_eff, dc_eff, dh_eff, mode = 0.0, full_spend, dc_full, dh_full, "infeasible_below_ref_spend"
                else:
                    scale = max(0.0, min(1.0, headroom_usd / max(inc_f, 1e-12))) if inc_f > 0.0 else 1.0
                    spend_eff = float(ref_spend + scale * inc_f) if basis == "gross_program" else float(scale * full_spend)
                    dc_eff, dh_eff, mode = scale * dc_full, scale * dh_full, "linear_proportional"
            feasible_at_cap = bool(spend_eff <= cap_usd * 1.01 + 1e-6)
            icer_eff = (dc_eff / dh_eff) if dh_eff > 1e-12 else None
            nmb_by_t = {
                str(t["id"]): float((t["lambda"] if "lambda" in t else t["usd_per_unit"]) * dh_eff - dc_eff)
                for t in thresholds
            }
            strat_res[s_name] = {
                "full_scale_spend": float(full_spend),
                "fits_envelope": bool(fits),
                "feasible_at_cap": feasible_at_cap,
                "budget_gap_usd": float(gap),
                "scaling_mode": mode,
                "scale": float(scale),
                "spend": float(spend_eff),
                "delta_cost_vs_ref": float(dc_eff),
                "delta_health_vs_ref": float(dh_eff),
                "icer_vs_ref": float(icer_eff) if icer_eff is not None else None,
                "nmb_by_threshold": nmb_by_t,
                **extra_meta,
            }
        # Rank strategies strictly among feasible-at-cap arms (never letting an above-cap arm win or pollute ranking)
        feasible = [s for s in non_ref if strat_res[s]["feasible_at_cap"]]
        best_h = max(feasible, key=lambda s: strat_res[s]["delta_health_vs_ref"]) if feasible else ref
        best_by_t = {}
        for t in thresholds:
            tid = str(t["id"])
            cand = [(ref, 0.0)] + [(s, strat_res[s]["nmb_by_threshold"][tid]) for s in feasible]
            best_by_t[tid] = max(cand, key=lambda kv: kv[1])[0]
        env_results[eid] = {
            "id": eid,
            "usd": cap_usd,
            "reference_spend": float(ref_spend),
            "headroom_over_ref_usd": headroom_usd,
            **({"source": str(env["source"])} if env.get("source") else {}),
            "best_strategy": best_h,
            "best_by_threshold": best_by_t,
            "strategies": strat_res,
        }
    return {
        "basis": basis,
        "period": period,
        "perspective": first_p,
        "horizon_id": hid,
        "horizon_years": float(h_len),
        "reference_spend": float(ref_spend),
        "envelopes": env_results,
    }


def write_price_surfaces_csv(run_dir: str, cea_res: Mapping, S=None) -> str | None:
    """Write tidy `analysis/cea_price_surfaces.csv` whenever 2D price surfaces were evaluated (standalone or add-on)."""
    surf_csv_rows: list[list] = []
    for p_name, pdoc in (cea_res.get("perspectives") or {}).items():
        for sid, sdoc in (pdoc.get("price_surfaces") or {}).items():
            xg, yg = sdoc["x_grid"], sdoc["y_grid"]
            for tid, td in (sdoc.get("thresholds") or {}).items():
                for iy, py_val in enumerate(yg):
                    for ix, px_val in enumerate(xg):
                        surf_csv_rows.append([
                            sid, p_name, tid, sdoc["x_price"], px_val, sdoc["y_price"], py_val,
                            td["chosen_grid"][iy][ix], td["margin_grid"][iy][ix],
                        ])
    if not surf_csv_rows:
        return None
    import csv as _csv, io as _io
    from toolkit.analysis.artifacts import _safe_io
    buf = _io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["surface_id", "perspective", "threshold_id", "x_price_id", "x_price",
                "y_price_id", "y_price", "chosen", "margin_nmb"])
    w.writerows(surf_csv_rows)
    rel = "analysis/cea_price_surfaces.csv"
    _safe_io().write_nofollow(run_dir, rel, buf.getvalue().encode("utf-8"), atomic=True)
    full = os.path.join(run_dir, "analysis", "cea_price_surfaces.csv")
    if S is not None:
        S.deliverable(full, PRODUCER, "cea_price_surfaces")
    return full


def run_cea(A, out0: Mapping, cost0: Mapping, collector: Collector | None = None, *,
            plan: Mapping[str, str] | None = None, uq_level: float = 0.95) -> dict:
    """Compute the full `analysis/cost_effectiveness.yaml` payload (§7) from the point evaluation and UQ collector."""
    ce = A.spec.raw["cost_effectiveness"]
    ref = ce["reference"]
    perspectives = list(ce["perspectives"])
    thresholds = list(ce["thresholds"])
    hm = ce["health_measure"]
    th = ce["time_horizon"]
    units = [A.by_id[i] for i in A.ids]
    pop = _population_total(A)

    life_table = collector.life_table if collector is not None else None
    any_lifetime = th.get("deaths") == "lifetime" or any(
        isinstance(rh, Mapping) and rh.get("deaths") == "lifetime"
        for rh in (ce.get("reporting_horizons") or [])
    )
    if life_table is None and any_lifetime and any(
        isinstance(cfg, Mapping) and cfg.get("death") is True for cfg in (hm.get("events") or {}).values()
    ):
        life_table, errs = CEASPEC.load_life_table(A.spec)
        if errs:
            raise ValueError("; ".join(errs))

    evs0, prog0 = extract_events_and_prog_costs(A, out0)
    tot0 = compose_perspective_totals(A.spec, units, evs0, prog0, life_table=life_table)
    horizon_len = max(float(th["stop"]) - float(th["start"]), 1e-12)

    persp_out: dict[str, dict] = {}
    _surf_xy_cache: dict[tuple[str, float, str, float], dict] = {}
    for p in perspectives:
        ce_map = tot0[p]["strategies_ce"]
        inc = incremental_analysis(ce_map, ref, ref_health_loss=tot0[p]["ref_health_loss"])
        strat_rows = {s: _strategy_record_with_status(r, s == ref) for s, r in inc["strategies"].items()}
        prob = None
        if collector is not None and collector.n_draws > 0:
            dbs = {s: (np.asarray(collector.costs[p][s]), np.asarray(collector.health[p][s])) for s in ce["strategies"]}
            prob = probabilistic_summary(
                dbs, ref, thresholds, level=uq_level, population=pop,
                ref_health_loss_draws=np.asarray(collector.ref_hl, dtype=float),
            )
        th_rec: dict[str, dict] = {}
        for t in thresholds:
            tid = str(t["id"])
            lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
            ch = nmb_choice(ce_map, lam, reference=ref, frontier=inc["frontier"])
            entry = {
                "lambda": lam,
                "chosen": ch["chosen"],
                "nmb": ch["nmb"],
                "tie": ch["tie"],
            }
            if prob is not None:
                pt = prob["thresholds"][tid]
                entry.update(
                    ceaf_chosen=pt["ceaf_chosen"],
                    p_cost_effective=pt["p_cost_effective"],
                    p_cost_effective_pct=pt["p_cost_effective_pct"],
                    evpi=pt["evpi"],
                    evpi_se=pt["evpi_se"],
                    evpi_per_person=pt["evpi_per_person"],
                )
            th_rec[tid] = entry

        # Evaluated price grids & threshold prices (§5.5, §5.6)
        item_comp = {str(it["id"]): str(it["component"]) for it in (A.spec.raw["options"].get("cost_items") or [])}
        prices_out: dict[str, dict] = {}
        for pr in (ce.get("prices") or []):
            pid = str(pr["id"])
            iid = str(pr["cost_item"])
            lo, hi = float(pr["range"][0]), float(pr["range"][1])
            grid = [float(x) for x in pr["grid"]]

            _price_cache: dict[float, dict[str, tuple[float, float]]] = {}

            def _eval_at_price(pval: float, _iid: str = iid, _p: str = p, _cache=_price_cache) -> dict[str, tuple[float, float]]:
                pv = float(pval)
                if pv not in _cache:
                    _, prog_p = extract_events_and_prog_costs(A, out0, cost_overrides={_iid: pv})
                    t_p = compose_perspective_totals(A.spec, units, evs0, prog_p, life_table=life_table)
                    _cache[pv] = t_p[_p]["strategies_ce"]
                return _cache[pv]

            ce_lo = _eval_at_price(lo)
            ce_hi = _eval_at_price(hi)
            affected = [
                s for s in ce["strategies"]
                if abs(float(ce_hi[s][0]) - float(ce_lo[s][0])) > 1e-6 * max(1.0, abs(float(ce_lo[s][0])), abs(float(ce_hi[s][0])))
            ]
            explicit_target = str(pr["strategy"]) if pr.get("strategy") else None
            fallback_target = (
                explicit_target
                if (explicit_target and (not affected or explicit_target in affected))
                else (
                    affected[0]
                    if affected
                    else next(
                        (s for s in ce["strategies"] if s != ref and item_comp.get(iid) in (A.pk.get(s) or ())),
                        next((s for s in ce["strategies"] if s != ref), ref),
                    )
                )
            )
            t_by_lam: dict[str, dict] = {}
            first_target = fallback_target
            last_cells = []
            for idx_t, t in enumerate(thresholds):
                tid = str(t["id"])
                t_lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                if explicit_target and (not affected or explicit_target in affected):
                    target_t = explicit_target
                elif affected:
                    target_t = max(affected, key=lambda s: t_lam * float(ce_lo[s][1]) - float(ce_lo[s][0]))
                else:
                    target_t = fallback_target
                if idx_t == 0:
                    first_target = target_t
                tp = threshold_price(_eval_at_price, target_t, t_lam, lo, hi, grid)
                last_cells = tp["cells"]
                t_by_lam[tid] = {
                    "strategy": target_t,
                    "status": tp["status"],
                    "value": tp["value"],
                    "bracket_lo": tp["bracket"][0] if tp.get("bracket") else None,
                    "bracket_hi": tp["bracket"][1] if tp.get("bracket") else None,
                    "bracket": tp.get("bracket"),
                    "cells": tp["cells"],
                }
            # Strategy-specific break-even prices vs reference (every non-ref strategy whose relative cost
            # vs reference changes across [lo, hi], including reference-only price items!)
            thr_vs_ref: dict[str, dict[str, dict]] = {}
            rel_affected = [
                s for s in ce["strategies"]
                if s != ref and abs(
                    (float(ce_hi[s][0]) - float(ce_hi[ref][0]))
                    - (float(ce_lo[s][0]) - float(ce_lo[ref][0]))
                ) > 1e-6 * max(1.0, abs(float(ce_hi[s][0])), abs(float(ce_lo[s][0])),
                               abs(float(ce_hi[ref][0])), abs(float(ce_lo[ref][0])))
            ]
            cost_saving_vs_ref: dict[str, dict] = {}
            for s_aff in rel_affected:
                def _eval_vs_ref(pval: float, _s: str = s_aff) -> dict[str, tuple[float, float]]:
                    full = _eval_at_price(pval)
                    return {ref: full[ref], _s: full[_s]}

                thr_vs_ref[s_aff] = {}
                for t in thresholds:
                    tid = str(t["id"])
                    t_lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                    tp_r = threshold_price(_eval_vs_ref, s_aff, t_lam, lo, hi, grid)
                    thr_vs_ref[s_aff][tid] = {
                        "status": tp_r["status"],
                        "value": tp_r["value"],
                        "bracket_lo": tp_r["bracket"][0] if tp_r.get("bracket") else None,
                        "bracket_hi": tp_r["bracket"][1] if tp_r.get("bracket") else None,
                    }
                tp_cs = threshold_price(_eval_vs_ref, s_aff, 0.0, lo, hi, grid)
                cs_rec = {
                    "status": tp_cs["status"],
                    "value": tp_cs["value"],
                    "bracket_lo": tp_cs["bracket"][0] if tp_cs.get("bracket") else None,
                    "bracket_hi": tp_cs["bracket"][1] if tp_cs.get("bracket") else None,
                }
                cost_saving_vs_ref[s_aff] = cs_rec
                if "cost_saving" not in thr_vs_ref[s_aff]:
                    thr_vs_ref[s_aff]["cost_saving"] = dict(cs_rec)
            # Head-to-head pairwise break-even prices among competing active strategies with distinct price slopes
            active_non_ref = [s for s in ce["strategies"] if s != ref]
            pair_thr: dict[str, dict] = {}
            pair_n = 0
            for idx_a in range(len(active_non_ref)):
                for idx_b in range(idx_a + 1, len(active_non_ref)):
                    if pair_n >= 10:
                        break
                    s_a, s_b = active_non_ref[idx_a], active_non_ref[idx_b]
                    dc_a = float(ce_hi[s_a][0]) - float(ce_lo[s_a][0])
                    dc_b = float(ce_hi[s_b][0]) - float(ce_lo[s_b][0])
                    if abs(dc_a - dc_b) <= 1e-6 * max(1.0, abs(dc_a), abs(dc_b)):
                        continue
                    pair_n += 1

                    def _eval_pair(pval: float, _a: str = s_a, _b: str = s_b) -> dict[str, tuple[float, float]]:
                        full = _eval_at_price(pval)
                        return {_a: full[_a], _b: full[_b]}

                    pk_id = f"{s_a}__vs__{s_b}"
                    pair_by_t: dict[str, dict] = {}
                    for t in thresholds:
                        tid = str(t["id"])
                        t_lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                        tp_ab = threshold_price(_eval_pair, s_a, t_lam, lo, hi, grid)
                        pair_by_t[tid] = {
                            "status": tp_ab["status"],
                            "value": tp_ab["value"],
                            "bracket_lo": tp_ab["bracket"][0] if tp_ab.get("bracket") else None,
                            "bracket_hi": tp_ab["bracket"][1] if tp_ab.get("bracket") else None,
                        }
                    pair_thr[pk_id] = {"strategy_a": s_a, "strategy_b": s_b, "thresholds": pair_by_t}
            prices_out[pid] = {
                "cost_item": iid, "strategy": first_target, "grid": grid,
                "cells": last_cells, "threshold": t_by_lam,
                **({"threshold_vs_ref": thr_vs_ref} if thr_vs_ref else {}),
                **({"cost_saving_vs_ref": cost_saving_vs_ref} if cost_saving_vs_ref else {}),
                **({"pairwise_thresholds": pair_thr} if pair_thr else {}),
            }

        # Evaluated 2D bivariate price surfaces (explicit or auto-synthesized when >=2 prices declared)
        price_by_id = {str(pr["id"]): pr for pr in (ce.get("prices") or []) if isinstance(pr, Mapping) and pr.get("id")}
        item_val_map = {
            str(it["id"]): float(it["value"])
            for it in (A.spec.raw["options"].get("cost_items") or [])
            if isinstance(it, Mapping) and it.get("id") and it.get("value") is not None
        }
        surfaces_out: dict[str, dict] = {}
        for ps in CEASPEC.effective_price_surfaces(ce):
            sid = str(ps["id"])
            ps_persps = ps.get("perspectives")
            if isinstance(ps_persps, list) and p not in ps_persps:
                continue
            pr_x, pr_y = price_by_id[str(ps["x_price"])], price_by_id[str(ps["y_price"])]
            ix_item, iy_item = str(pr_x["cost_item"]), str(pr_y["cost_item"])
            x_grid = [float(v) for v in pr_x["grid"]]
            y_grid = [float(v) for v in pr_y["grid"]]
            y_lo, y_hi = float(pr_y["range"][0]), float(pr_y["range"][1])
            y_target = (prices_out.get(str(ps["y_price"])) or {}).get("strategy") or (
                str(pr_y["strategy"]) if pr_y.get("strategy") else next(
                    (s for s in ce["strategies"] if s != ref and item_comp.get(iy_item) in (A.pk.get(s) or ())),
                    next((s for s in ce["strategies"] if s != ref), ref),
                )
            )
            # Precompute strategy (cost, health) once per (px, py) cell across all perspectives & thresholds
            cell_ce: list[list[dict[str, tuple[float, float]]]] = []
            for py_val in y_grid:
                row_ce: list[dict[str, tuple[float, float]]] = []
                for px_val in x_grid:
                    ckey = (ix_item, float(px_val), iy_item, float(py_val))
                    t_xy = _surf_xy_cache.get(ckey)
                    if t_xy is None:
                        _, prog_xy = extract_events_and_prog_costs(
                            A, out0, cost_overrides={ix_item: px_val, iy_item: py_val},
                        )
                        t_xy = compose_perspective_totals(A.spec, units, evs0, prog_xy, life_table=life_table)
                        _surf_xy_cache[ckey] = t_xy
                    row_ce.append(t_xy[p]["strategies_ce"])
                cell_ce.append(row_ce)

            surf_by_t: dict[str, dict] = {}
            for t in thresholds:
                tid = str(t["id"])
                t_lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                chosen_grid: list[list[str]] = []
                margin_grid: list[list[float]] = []
                counts_s: dict[str, int] = {s: 0 for s in ce["strategies"]}
                n_cells = len(y_grid) * len(x_grid)
                for iy in range(len(y_grid)):
                    c_row: list[str] = []
                    m_row: list[float] = []
                    for ix in range(len(x_grid)):
                        ch_xy = nmb_choice(cell_ce[iy][ix], t_lam, reference=ref)
                        best_s = ch_xy["chosen"]
                        nmbs_sorted = sorted(ch_xy["nmb"].values(), reverse=True)
                        margin = float(nmbs_sorted[0] - nmbs_sorted[1]) if len(nmbs_sorted) >= 2 else 0.0
                        c_row.append(best_s)
                        m_row.append(round(margin, 2))
                        counts_s[best_s] = counts_s.get(best_s, 0) + 1
                    chosen_grid.append(c_row)
                    margin_grid.append(m_row)
                n_sw = 0
                for iy in range(len(y_grid)):
                    for ix in range(len(x_grid)):
                        if ix + 1 < len(x_grid) and chosen_grid[iy][ix] != chosen_grid[iy][ix + 1]:
                            n_sw += 1
                        if iy + 1 < len(y_grid) and chosen_grid[iy][ix] != chosen_grid[iy + 1][ix]:
                            n_sw += 1
                # Exact indifference contour along y for each x slice where choice changes
                breakeven_y: list[dict] = []
                for ix, px_val in enumerate(x_grid):
                    col_ch = [chosen_grid[iy][ix] for iy in range(len(y_grid))]
                    if len(set(col_ch)) > 1:
                        def _eval_y(yv: float, _px: float = px_val, _ix: str = ix_item, _iy: str = iy_item, _p: str = p):
                            _, prog_b = extract_events_and_prog_costs(A, out0, cost_overrides={_ix: _px, _iy: float(yv)})
                            return compose_perspective_totals(A.spec, units, evs0, prog_b, life_table=life_table)[_p]["strategies_ce"]
                        tp_y = threshold_price(_eval_y, y_target, t_lam, y_lo, y_hi, y_grid)
                        breakeven_y.append({
                            "x": px_val,
                            "y_threshold": tp_y.get("value"),
                            "status": tp_y.get("status"),
                            "chosen_y_lo": col_ch[0],
                            "chosen_y_hi": col_ch[-1],
                        })
                surf_by_t[tid] = {
                    "lambda": t_lam,
                    "chosen_grid": chosen_grid,
                    "margin_grid": margin_grid,
                    "share_optimal_pct": {s: round(100.0 * cnt / max(n_cells, 1), 2) for s, cnt in counts_s.items()},
                    "n_switches": n_sw,
                    "breakeven_y_by_x": breakeven_y,
                }
            surfaces_out[sid] = {
                "x_price": str(ps["x_price"]),
                "y_price": str(ps["y_price"]),
                "x_cost_item": ix_item,
                "y_cost_item": iy_item,
                "x_base_price": item_val_map.get(ix_item),
                "y_base_price": item_val_map.get(iy_item),
                "x_grid": x_grid,
                "y_grid": y_grid,
                "auto": bool(ps.get("auto", False)),
                "thresholds": surf_by_t,
            }

        # Undiscounted budget impact per year by payer (§5.9) + full per-strategy fiscal decomposition
        first_chosen = th_rec[str(thresholds[0]["id"])]["chosen"]
        payers_map = {str(k): str(v) for k, v in (ce.get("payers") or {}).items()}
        prices_cfg = A.spec.raw["options"].get("prices") or {}
        p_payers = ("health_system",) if p == "health_system" else tuple(CEASPEC.PAYERS)

        undisc_prog_py: dict[str, dict[str, float]] = {}
        undisc_cons_py: dict[str, dict[str, float]] = {}
        for s_tag in ce["strategies"]:
            pg_py = {py: 0.0 for py in CEASPEC.PAYERS}
            for iid, raw_c in (prog0.get(s_tag) or {}).items():
                pg_py[payers_map.get(iid, "health_system")] += float(raw_c)
            cs_py = {py: 0.0 for py in CEASPEC.PAYERS}
            for cc in (ce.get("consequence_costs") or []):
                n_ev = sum(float(v) for v in (evs0[s_tag].get(str(cc["outcome"])) or {}).values())
                u_val = float(cc["value"]) * acosts._factor(cc, prices_cfg)
                cs_py[str(cc["payer"])] += n_ev * u_val
            undisc_prog_py[s_tag] = pg_py
            undisc_cons_py[s_tag] = cs_py

        bi_by_payer: dict[str, float] = {
            py: ((undisc_prog_py[first_chosen][py] + undisc_cons_py[first_chosen][py])
                 - (undisc_prog_py[ref][py] + undisc_cons_py[ref][py])) / horizon_len
            for py in CEASPEC.PAYERS
        }
        ref_prog_p = sum(undisc_prog_py[ref][py] for py in p_payers)
        ref_cons_p = sum(undisc_cons_py[ref][py] for py in p_payers)
        bi_by_strategy: dict[str, dict] = {}
        for s_tag in ce["strategies"]:
            gross_tot = sum(undisc_prog_py[s_tag][py] for py in p_payers)
            cons_tot = sum(undisc_cons_py[s_tag][py] for py in p_payers)
            gross_d = gross_tot - ref_prog_p
            cons_d = cons_tot - ref_cons_p
            net_tot = gross_d + cons_d
            tot_by_py = {
                py: float((undisc_prog_py[s_tag][py] + undisc_cons_py[s_tag][py])
                          - (undisc_prog_py[ref][py] + undisc_cons_py[ref][py]))
                for py in CEASPEC.PAYERS
            }
            bi_by_strategy[s_tag] = {
                "gross_program_total": float(gross_tot),
                "gross_program_annual": float(gross_tot / horizon_len),
                "consequence_total": float(cons_tot),
                "consequence_annual": float(cons_tot / horizon_len),
                "gross_delta_vs_ref": float(gross_d),
                "consequence_delta_vs_ref": float(cons_d),
                "net_total_vs_ref": float(net_tot),
                "net_annual_vs_ref": float(net_tot / horizon_len),
                "discounted_net_total_vs_ref": float(ce_map[s_tag][0] - ce_map[ref][0]),
                "total_by_payer": tot_by_py,
                "annual_by_payer": {py: float(v / horizon_len) for py, v in tot_by_py.items()},
            }

        p_block: dict = {
            "strategies": strat_rows,
            "frontier": inc["frontier"],
            "thresholds": th_rec,
            "prices": prices_out,
            **({"price_surfaces": surfaces_out} if surfaces_out else {}),
            "budget_impact": {
                "chosen": first_chosen,
                "reference": ref,
                "horizon_years": float(horizon_len),
                "annual_by_payer": bi_by_payer,
                "by_strategy": bi_by_strategy,
            },
        }
        if prob is not None:
            p_block["uncertainty"] = {
                "draws": prob["draws"],
                "status": prob["status"],
                "quadrant_share": prob["quadrant_share"],
                "delta_cost_interval": prob["delta_cost_interval"],
                "delta_health_interval": prob["delta_health_interval"],
                "icer_at_means": prob["icer_at_means"],
            }
            p_block["ceac"] = prob["ceac"]
        persp_out[p] = p_block

    agree: dict[str, str] = {}
    if len(perspectives) >= 2:
        p0, p1 = perspectives[0], perspectives[1]
        for t in thresholds:
            tid = str(t["id"])
            c0 = persp_out[p0]["thresholds"][tid]["chosen"]
            c1 = persp_out[p1]["thresholds"][tid]["chosen"]
            agree[tid] = "agree" if c0 == c1 else "differ"

    first_p = perspectives[0]
    first_t = str(thresholds[0]["id"])
    hl_chosen = persp_out[first_p]["thresholds"][first_t]["chosen"]
    hl_row = persp_out[first_p]["strategies"][hl_chosen]
    headline = {
        "perspective": first_p,
        "threshold_id": first_t,
        "lambda": float(thresholds[0]["lambda"] if "lambda" in thresholds[0] else thresholds[0]["usd_per_unit"]),
        "chosen": hl_chosen,
        "reference": ref,
        "frontier_vs": hl_row.get("vs"),
        "status": hl_row["status"],
        "delta_cost": hl_row["delta_cost_vs_ref"],
        "delta_health": hl_row["delta_health_vs_ref"],
        "icer": hl_row["icer"] if hl_row["status"] == "icer" else None,
    }
    switching = run_switching_tests(A, out0, life_table=life_table)
    addon = allocation_addon(A, out0, cost0, plan, life_table=life_table) if (
        plan is not None and not CEASPEC.is_cea(A.spec.raw)
    ) else None
    # Per-stratum CEA summary for multi-unit standalone CEA studies
    per_unit_sa: dict[str, dict] | None = None
    per_unit_targeting: dict[str, dict[str, list[str]]] | None = None
    if CEASPEC.is_cea(A.spec.raw) and len(A.ids) > 1:
        hm_events = list((hm.get("events") or {}).keys())
        cc_outcomes = [str(cc["outcome"]) for cc in (ce.get("consequence_costs") or [])]
        needed_u = list(dict.fromkeys([*hm_events, *cc_outcomes]))
        fn_u = lambda u, pk_: out0[str(u[A.spec.uid])]["cost"][pk_]  # noqa: E731
        cm_u = acosts.cost_matrix(A.alloc, units, outcome=fn_u, floor=False)
        per_unit_sa = {}
        for u_id in A.ids:
            u_row = A.by_id[u_id]
            evs_u: dict[str, dict[str, dict[str, float]]] = {}
            prog_u: dict[str, dict[str, float]] = {}
            for s in ce["strategies"]:
                evs_u[s] = {}
                yg_u = out0[u_id].get("y_group") or {}
                y_u = out0[u_id].get("y") or {}
                for oc in needed_u:
                    by_g = (yg_u.get(s) or {}).get(oc)
                    if isinstance(by_g, Mapping) and by_g:
                        evs_u[s][oc] = {str(g): float(v) for g, v in by_g.items()}
                    else:
                        evs_u[s][oc] = {"all": float((y_u.get(s) or {}).get(oc, 0.0))}
                prog_u[s] = {iid: float(v) for iid, v in cm_u[u_id][s]["items"].items()}
            tot_u = compose_perspective_totals(A.spec, [u_row], evs_u, prog_u, life_table=life_table)[first_p]
            ce_u = tot_u["strategies_ce"]
            inc_u = incremental_analysis(ce_u, ref, ref_health_loss=tot_u["ref_health_loss"])
            chosen_u: dict[str, str] = {}
            nmb_u: dict[str, dict[str, float]] = {}
            for t in thresholds:
                tid = str(t["id"])
                lam_t = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
                ch_u = nmb_choice(ce_u, lam_t, reference=ref, frontier=inc_u["frontier"])
                chosen_u[tid] = ch_u["chosen"]
                nmb_u[tid] = {s: float(v) for s, v in ch_u["nmb"].items()}
            per_unit_sa[u_id] = {
                "frontier": inc_u["frontier"],
                "strategies": {s: _strategy_record_with_status(r, s == ref) for s, r in inc_u["strategies"].items()},
                "chosen_by_threshold": chosen_u,
                "nmb_by_threshold": nmb_u,
            }
        per_unit_targeting = {}
        for t in thresholds:
            tid = str(t["id"])
            by_s: dict[str, list[str]] = {}
            for u_id in A.ids:
                cs = per_unit_sa[u_id]["chosen_by_threshold"][tid]
                by_s.setdefault(cs, []).append(u_id)
            per_unit_targeting[tid] = by_s
    # Declarative disaggregated outcome tables (all outcomes_reported, signed vs_reference, optional subgroups + PSA)
    rep0 = extract_reported_outcomes(A, out0)
    ot_by_strat: dict[str, dict[str, dict]] = {}
    ot_by_group: dict[str, dict[str, dict[str, dict]]] = {}
    for oc, s_map in rep0.items():
        ref_tot = float(sum(s_map[ref].values()))
        ot_by_strat[oc] = {}
        has_ot_psa = collector is not None and collector.n_draws > 0 and oc in collector.outcome_totals
        arr_r = np.asarray(collector.outcome_totals[oc][ref], dtype=float) if has_ot_psa else None
        for s in ce["strategies"]:
            tot_s = float(sum(s_map[s].values()))
            rec_s: dict = {
                "total": tot_s,
                "delta_vs_ref": float(tot_s - ref_tot),
                "averted_vs_ref": float(ref_tot - tot_s),
            }
            if has_ot_psa and arr_r is not None:
                arr_s = np.asarray(collector.outcome_totals[oc][s], dtype=float)
                rec_s["total_psa"] = _interval_stats(arr_s, uq_level)
                rec_s["delta_vs_ref_psa"] = _interval_stats(arr_s - arr_r, uq_level)
                rec_s["averted_vs_ref_psa"] = _interval_stats(arr_r - arr_s, uq_level)
            ot_by_strat[oc][s] = rec_s
        all_grps = sorted({g for s in ce["strategies"] for g in s_map[s]})
        if len(all_grps) > 1 or any(g != "all" for g in all_grps):
            ot_by_group[oc] = {}
            for g in all_grps:
                ref_g = float(s_map[ref].get(g, 0.0))
                ot_by_group[oc][g] = {}
                gd_psa = (collector.outcome_groups.get(oc) or {}).get(g) if (collector is not None and collector.n_draws > 0) else None
                arr_rg = np.asarray(gd_psa[ref], dtype=float) if isinstance(gd_psa, dict) and ref in gd_psa else None
                for s in ce["strategies"]:
                    tot_g = float(s_map[s].get(g, 0.0))
                    rec_g: dict = {
                        "total": tot_g,
                        "delta_vs_ref": float(tot_g - ref_g),
                        "averted_vs_ref": float(ref_g - tot_g),
                    }
                    if arr_rg is not None and isinstance(gd_psa, dict) and s in gd_psa:
                        arr_sg = np.asarray(gd_psa[s], dtype=float)
                        rec_g["total_psa"] = _interval_stats(arr_sg, uq_level)
                        rec_g["delta_vs_ref_psa"] = _interval_stats(arr_sg - arr_rg, uq_level)
                        rec_g["averted_vs_ref_psa"] = _interval_stats(arr_rg - arr_sg, uq_level)
                    ot_by_group[oc][g][s] = rec_g
    outcome_tables = {
        "outcomes": list(rep0.keys()),
        "by_strategy": ot_by_strat,
        **({"by_group": ot_by_group} if ot_by_group else {}),
    }
    horizons_out, ctx_by_hid = _run_reporting_horizons(A, out0, evs0, prog0, units, life_table)
    budget_env_out = _run_budget_envelopes(
        A, out0, evs0, prog0, tot0, persp_out, horizons_out, ctx_by_hid, units, life_table,
    )
    res_doc = {
        "perspectives": persp_out,
        "perspectives_agree": agree,
        "headline": headline,
        "health_measure": {"kind": hm["kind"], "events": hm["events"]},
        "timing": (ce.get("discounting") or {}).get("timing", "uniform_accrual"),
        "population": pop,
        "switching": switching,
        "outcome_tables": outcome_tables,
    }
    if horizons_out:
        res_doc["horizons"] = horizons_out
    if budget_env_out is not None:
        res_doc["budget_envelopes"] = budget_env_out
    if per_unit_sa is not None:
        res_doc["per_unit"] = per_unit_sa
    if per_unit_targeting is not None:
        res_doc["per_unit_targeting"] = per_unit_targeting
    if addon is not None:
        res_doc["plan"] = addon
    return res_doc


def claims(_c, art_rel: str, cea_data: dict, spec, uq_interval: dict | None = None) -> list[dict]:
    """Emit §7 cost-effectiveness claims; `.icer` claims are emitted ONLY when strategy status is `"icer"`."""
    raw = spec.raw if hasattr(spec, "raw") else spec
    ce = raw["cost_effectiveness"]
    prices_cfg = raw["options"].get("prices") or {}
    cur = str(prices_cfg.get("currency") or "USD")
    byr = int(prices_cfg.get("base_year") or ce["discounting"]["base_year"])
    cur_unit = f"{cur} ({byr})"
    hkind = ce["health_measure"]["kind"]
    h_unit = "DALYs averted" if hkind == "dalys" else "QALYs gained"
    icer_unit = f"{cur_unit} per {'DALY averted' if hkind == 'dalys' else 'QALY gained'}"

    out: list[dict] = []
    seen_ids: dict[str, tuple[str, str]] = {}

    def _add(cdict: dict) -> None:
        cid = str(cdict["id"])
        sig = (str(cdict.get("artifact") or ""), str(cdict.get("field") or ""))
        if cid in seen_ids:
            if seen_ids[cid] != sig:
                raise ValueError(
                    f"CEA claim ID collision: {cid!r} maps to both {seen_ids[cid]} and {sig}"
                )
            return
        seen_ids[cid] = sig
        out.append(cdict)

    for p, pdoc in cea_data["perspectives"].items():
        pc = _cid(p)
        uq_p = pdoc.get("uncertainty")
        for s, row in pdoc["strategies"].items():
            sc = _cid(s)
            base_f = f"data.perspectives.{p}.strategies.{s}"
            _add(_c(f"cea.{pc}.{sc}.cost", "currency", art_rel, f"{base_f}.cost", cur_unit))
            _add(_c(f"cea.{pc}.{sc}.health", "scalar", art_rel, f"{base_f}.health", h_unit))
            if uq_p is not None and uq_interval is not None:
                _add(_c(
                    f"cea.{pc}.{sc}.delta_cost", "currency", art_rel,
                    f"data.perspectives.{p}.uncertainty.delta_cost_interval.{s}.median", cur_unit, interval=uq_interval,
                ))
                _add(_c(
                    f"cea.{pc}.{sc}.delta_health", "scalar", art_rel,
                    f"data.perspectives.{p}.uncertainty.delta_health_interval.{s}.median", h_unit, interval=uq_interval,
                ))
            else:
                _add(_c(f"cea.{pc}.{sc}.delta_cost", "currency", art_rel, f"{base_f}.delta_cost_vs_ref", cur_unit))
                _add(_c(f"cea.{pc}.{sc}.delta_health", "scalar", art_rel, f"{base_f}.delta_health_vs_ref", h_unit))
            _add(_c(f"cea.{pc}.{sc}.status", "label", art_rel, f"{base_f}.status"))
            if row.get("status") == "icer" and row.get("icer") is not None:
                _add(_c(f"cea.{pc}.{sc}.icer", "currency", art_rel, f"{base_f}.icer", icer_unit))

        for tid, tdoc in pdoc["thresholds"].items():
            tc = _cid(tid)
            tf = f"data.perspectives.{p}.thresholds.{tid}"
            _add(_c(f"cea.{pc}.{tc}.chosen", "label", art_rel, f"{tf}.chosen"))
            for s in tdoc["nmb"]:
                _add(_c(f"cea.{pc}.{tc}.{_cid(s)}.nmb", "currency", art_rel, f"{tf}.nmb.{s}", cur_unit))
            if "p_cost_effective_pct" in tdoc:
                _add(_c(f"cea.{pc}.{tc}.p_ce", "percentage", art_rel, f"{tf}.p_cost_effective_pct", "%"))
                _add(_c(f"cea.{pc}.{tc}.evpi", "currency", art_rel, f"{tf}.evpi", cur_unit))
                _add(_c(f"cea.{pc}.{tc}.evpi_per_person", "currency", art_rel, f"{tf}.evpi_per_person", cur_unit))

        for pid, prdoc in (pdoc.get("prices") or {}).items():
            prc = _cid(pid)
            for tid, tr in (prdoc.get("threshold") or {}).items():
                tc = _cid(tid)
                pf = f"data.perspectives.{p}.prices.{pid}.threshold.{tid}"
                _add(_c(f"cea.{pc}.{prc}.{tc}.status", "label", art_rel, f"{pf}.status"))
                if tr.get("value") is not None:
                    _add(_c(f"cea.{pc}.{prc}.{tc}.threshold", "currency", art_rel, f"{pf}.value", cur_unit))
                    _add(_c(f"cea.{pc}.{prc}.{tc}.bracket_lo", "currency", art_rel, f"{pf}.bracket_lo", cur_unit))
                    _add(_c(f"cea.{pc}.{prc}.{tc}.bracket_hi", "currency", art_rel, f"{pf}.bracket_hi", cur_unit))
            for s_aff, s_by_t in (prdoc.get("threshold_vs_ref") or {}).items():
                sc_a = _cid(s_aff)
                for tid, tr_r in (s_by_t or {}).items():
                    tc = _cid(tid)
                    pfr = f"data.perspectives.{p}.prices.{pid}.threshold_vs_ref.{s_aff}.{tid}"
                    _add(_c(f"cea.{pc}.{prc}.vs_ref.{sc_a}.{tc}.status", "label", art_rel, f"{pfr}.status"))
                    if tr_r.get("value") is not None:
                        _add(_c(f"cea.{pc}.{prc}.vs_ref.{sc_a}.{tc}.threshold", "currency", art_rel, f"{pfr}.value", cur_unit))
            for s_aff, tr_cs in (prdoc.get("cost_saving_vs_ref") or {}).items():
                sc_a = _cid(s_aff)
                if isinstance(tr_cs, Mapping):
                    pfcs = f"data.perspectives.{p}.prices.{pid}.cost_saving_vs_ref.{s_aff}"
                    _add(_c(f"cea.{pc}.{prc}.vs_ref.{sc_a}.zero_wtp.status", "label", art_rel, f"{pfcs}.status"))
                    if tr_cs.get("value") is not None:
                        _add(_c(f"cea.{pc}.{prc}.vs_ref.{sc_a}.zero_wtp.threshold", "currency", art_rel, f"{pfcs}.value", cur_unit))
            for pk_id, pentry in (prdoc.get("pairwise_thresholds") or {}).items():
                pkc = _cid(pk_id)
                for tid, tr_p in (pentry.get("thresholds") or {}).items():
                    tc = _cid(tid)
                    pfp = f"data.perspectives.{p}.prices.{pid}.pairwise_thresholds.{pk_id}.thresholds.{tid}"
                    _add(_c(f"cea.{pc}.{prc}.pair.{pkc}.{tc}.status", "label", art_rel, f"{pfp}.status"))
                    if tr_p.get("value") is not None:
                        _add(_c(f"cea.{pc}.{prc}.pair.{pkc}.{tc}.threshold", "currency", art_rel, f"{pfp}.value", cur_unit))

        for sid, sdoc in (pdoc.get("price_surfaces") or {}).items():
            sfc = _cid(sid)
            for tid, td in (sdoc.get("thresholds") or {}).items():
                tc = _cid(tid)
                sf_p = f"data.perspectives.{p}.price_surfaces.{sid}.thresholds.{tid}"
                _add(_c(f"cea.{pc}.surface.{sfc}.{tc}.n_switches", "count", art_rel, f"{sf_p}.n_switches", "switches"))
                for strat in (td.get("share_optimal_pct") or {}):
                    _add(_c(
                        f"cea.{pc}.surface.{sfc}.{tc}.share.{_cid(strat)}", "percentage", art_rel,
                        f"{sf_p}.share_optimal_pct.{strat}", "%",
                    ))

        bi_doc = pdoc.get("budget_impact") or {}
        bi_ref = str(bi_doc.get("reference") or ce["reference"])
        for s_bi in (bi_doc.get("by_strategy") or {}):
            if s_bi == bi_ref:
                continue
            sc_bi = _cid(s_bi)
            bf_bi = f"data.perspectives.{p}.budget_impact.by_strategy.{s_bi}"
            _add(_c(f"cea.{pc}.budget_impact.{sc_bi}.gross_total", "currency", art_rel, f"{bf_bi}.gross_program_total", cur_unit))
            _add(_c(f"cea.{pc}.budget_impact.{sc_bi}.gross_delta", "currency", art_rel, f"{bf_bi}.gross_delta_vs_ref", cur_unit))
            _add(_c(f"cea.{pc}.budget_impact.{sc_bi}.consequence_delta", "currency", art_rel, f"{bf_bi}.consequence_delta_vs_ref", cur_unit))
            _add(_c(f"cea.{pc}.budget_impact.{sc_bi}.net_total", "currency", art_rel, f"{bf_bi}.net_total_vs_ref", cur_unit))
            _add(_c(f"cea.{pc}.budget_impact.{sc_bi}.net_annual", "currency", art_rel, f"{bf_bi}.net_annual_vs_ref", cur_unit))
            _add(_c(f"cea.{pc}.budget_impact.{sc_bi}.discounted_net_total", "currency", art_rel, f"{bf_bi}.discounted_net_total_vs_ref", cur_unit))

    per_unit_map = cea_data.get("per_unit") or {}
    if len(per_unit_map) <= 50:
        for uid, udoc in per_unit_map.items():
            uc = _cid(uid)
            for tid in (udoc.get("chosen_by_threshold") or {}):
                tc = _cid(tid)
                _add(_c(f"cea.unit.{uc}.{tc}.chosen", "label", art_rel, f"data.per_unit.{uid}.chosen_by_threshold.{tid}"))
            for tid, smap in (udoc.get("nmb_by_threshold") or {}).items():
                tc = _cid(tid)
                for s_u in (smap or {}):
                    _add(_c(
                        f"cea.unit.{uc}.{tc}.{_cid(s_u)}.nmb", "currency", art_rel,
                        f"data.per_unit.{uid}.nmb_by_threshold.{tid}.{s_u}", cur_unit,
                    ))

    for tid in cea_data.get("perspectives_agree") or {}:
        tc = _cid(tid)
        _add(_c(f"cea.perspectives_agree.{tc}", "label", art_rel, f"data.perspectives_agree.{tid}"))

    for j, sw in enumerate(cea_data.get("switching") or []):
        sw_id = _cid(sw["test_id"])
        for tid, tr in (sw.get("thresholds") or {}).items():
            tc = _cid(tid)
            sf = f"data.switching[{j}].thresholds.{tid}"
            _add(_c(f"cea.dt.{sw_id}.{tc}.verdict", "label", art_rel, f"{sf}.verdict"))
            if tr.get("flip_lo") is not None and tr.get("flip_hi") is not None:
                _add(_c(f"cea.dt.{sw_id}.{tc}.flip_lo", "scalar", art_rel, f"{sf}.flip_lo"))
                _add(_c(f"cea.dt.{sw_id}.{tc}.flip_hi", "scalar", art_rel, f"{sf}.flip_hi"))

    ot = cea_data.get("outcome_tables") or {}
    for oc, s_map in (ot.get("by_strategy") or {}).items():
        occ = _cid(oc)
        for s, row in (s_map or {}).items():
            sc = _cid(s)
            bf = f"data.outcome_tables.by_strategy.{oc}.{s}"
            _add(_c(f"cea.outcome.{occ}.{sc}.total", "scalar", art_rel, f"{bf}.total", oc))
            if isinstance(row.get("averted_vs_ref_psa"), dict) and uq_interval is not None:
                _add(_c(f"cea.outcome.{occ}.{sc}.averted_vs_ref", "scalar", art_rel,
                        f"{bf}.averted_vs_ref_psa.median", oc, interval=uq_interval))
            else:
                _add(_c(f"cea.outcome.{occ}.{sc}.averted_vs_ref", "scalar", art_rel, f"{bf}.averted_vs_ref", oc))
    for oc, g_map in (ot.get("by_group") or {}).items():
        occ = _cid(oc)
        for g, s_map in (g_map or {}).items():
            gc = _cid(g)
            for s, row in (s_map or {}).items():
                sc = _cid(s)
                bfg = f"data.outcome_tables.by_group.{oc}.{g}.{s}"
                _add(_c(f"cea.outcome.{occ}.grp.{gc}.{sc}.total", "scalar", art_rel, f"{bfg}.total", oc))
                if isinstance(row.get("averted_vs_ref_psa"), dict) and uq_interval is not None:
                    _add(_c(f"cea.outcome.{occ}.grp.{gc}.{sc}.averted_vs_ref", "scalar", art_rel,
                            f"{bfg}.averted_vs_ref_psa.median", oc, interval=uq_interval))
                else:
                    _add(_c(f"cea.outcome.{occ}.grp.{gc}.{sc}.averted_vs_ref", "scalar", art_rel,
                            f"{bfg}.averted_vs_ref", oc))

    for hid, hdoc in (cea_data.get("horizons") or {}).items():
        hc = _cid(hid)
        for p, pdoc in (hdoc.get("perspectives") or {}).items():
            pc = _cid(p)
            for s, srow in (pdoc.get("strategies") or {}).items():
                sc = _cid(s)
                bf_h = f"data.horizons.{hid}.perspectives.{p}.strategies.{s}"
                _add(_c(f"cea.horizon.{hc}.{pc}.{sc}.cost", "currency", art_rel, f"{bf_h}.cost", cur_unit))
                _add(_c(f"cea.horizon.{hc}.{pc}.{sc}.health", "scalar", art_rel, f"{bf_h}.health", h_unit))
                if srow.get("status") == "icer" and srow.get("icer") is not None:
                    _add(_c(f"cea.horizon.{hc}.{pc}.{sc}.icer", "currency", art_rel, f"{bf_h}.icer", icer_unit))
            bi_h = pdoc.get("budget_impact") or {}
            bi_ref_h = str(bi_h.get("reference") or ce["reference"])
            for s_bi in (bi_h.get("by_strategy") or {}):
                if s_bi == bi_ref_h:
                    continue
                sc_bi = _cid(s_bi)
                bf_bi = f"data.horizons.{hid}.perspectives.{p}.budget_impact.by_strategy.{s_bi}"
                _add(_c(f"cea.horizon.{hc}.{pc}.budget_impact.{sc_bi}.gross_annual", "currency", art_rel, f"{bf_bi}.gross_program_annual", cur_unit))
                _add(_c(f"cea.horizon.{hc}.{pc}.budget_impact.{sc_bi}.net_annual", "currency", art_rel, f"{bf_bi}.net_annual_vs_ref", cur_unit))
            for pid, prdoc in (pdoc.get("prices") or {}).items():
                prc = _cid(pid)
                for tid, tr_v in (prdoc.get("threshold_vs_ref") or {}).items():
                    tc = _cid(tid)
                    if isinstance(tr_v, dict) and tr_v.get("value") is not None:
                        _add(_c(f"cea.horizon.{hc}.{pc}.{prc}.{tc}.threshold_vs_ref", "currency", art_rel,
                                f"data.horizons.{hid}.perspectives.{p}.prices.{pid}.threshold_vs_ref.{tid}.value", cur_unit))
                cs_v = prdoc.get("cost_saving_vs_ref")
                if isinstance(cs_v, dict) and cs_v.get("value") is not None:
                    _add(_c(f"cea.horizon.{hc}.{pc}.{prc}.cost_saving_vs_ref", "currency", art_rel,
                            f"data.horizons.{hid}.perspectives.{p}.prices.{pid}.cost_saving_vs_ref.value", cur_unit))

    be_doc = cea_data.get("budget_envelopes")
    if isinstance(be_doc, Mapping):
        for eid, edoc in (be_doc.get("envelopes") or {}).items():
            ec = _cid(eid)
            _add(_c(f"cea.envelope.{ec}.best_strategy", "label", art_rel, f"data.budget_envelopes.envelopes.{eid}.best_strategy"))
            for s_e, srow in (edoc.get("strategies") or {}).items():
                sc_e = _cid(s_e)
                bf_e = f"data.budget_envelopes.envelopes.{eid}.strategies.{s_e}"
                _add(_c(f"cea.envelope.{ec}.{sc_e}.scale", "scalar", art_rel, f"{bf_e}.scale", "share"))
                _add(_c(f"cea.envelope.{ec}.{sc_e}.spend", "currency", art_rel, f"{bf_e}.spend", cur_unit))
                _add(_c(f"cea.envelope.{ec}.{sc_e}.delta_health", "scalar", art_rel, f"{bf_e}.delta_health_vs_ref", h_unit))
                if srow.get("icer_vs_ref") is not None:
                    _add(_c(f"cea.envelope.{ec}.{sc_e}.icer_vs_ref", "currency", art_rel, f"{bf_e}.icer_vs_ref", icer_unit))

    hl = cea_data["headline"]
    _add(_c("cea.headline.chosen", "label", art_rel, "data.headline.chosen"))
    _add(_c("cea.headline.status", "label", art_rel, "data.headline.status"))
    _add(_c("cea.headline.delta_cost", "currency", art_rel, "data.headline.delta_cost", cur_unit))
    _add(_c("cea.headline.delta_health", "scalar", art_rel, "data.headline.delta_health", h_unit))
    if hl.get("status") == "icer" and hl.get("icer") is not None:
        _add(_c("cea.headline.icer", "currency", art_rel, "data.headline.icer", icer_unit))
    return out


def results_lines(cea_data: dict, spec) -> list[str]:
    """Render the §7 cost-effectiveness section for `results.md`, with every number and verdict as a claim."""
    L = ["", "## Cost-effectiveness", ""]
    hl = cea_data["headline"]
    hl_ref = hl.get("reference") or "reference"
    hl_vs = hl.get("frontier_vs")
    if hl.get("status") == "icer":
        icer_part = (
            f"; frontier incremental ICER (vs {hl_vs}): [CLAIM:cea.headline.icer]"
            if (hl_vs and hl_vs != hl_ref)
            else f"; incremental ICER (vs {hl_ref}): [CLAIM:cea.headline.icer]"
        )
    else:
        icer_part = ""
    L.append(
        "Headline choice (first perspective, first threshold): **[CLAIM:cea.headline.chosen]** "
        f"(status: [CLAIM:cea.headline.status]; deterministic incremental cost vs {hl_ref}: "
        f"[CLAIM:cea.headline.delta_cost]; deterministic incremental health vs {hl_ref}: "
        "[CLAIM:cea.headline.delta_health]"
        + icer_part
        + ")."
    )
    for p, pdoc in cea_data["perspectives"].items():
        pc = _cid(p)
        has_uq = isinstance(pdoc.get("uncertainty"), dict)
        dc_hdr = "ΔCost vs ref (PSA median, 95% UI)" if has_uq else "ΔCost vs ref (det.)"
        dh_hdr = "ΔHealth vs ref (PSA median, 95% UI)" if has_uq else "ΔHealth vs ref (det.)"
        L += ["", f"### Perspective: {p}", "",
              f"| Strategy | Cost (det.) | Health (det.) | {dc_hdr} | {dh_hdr} | Status | Frontier ICER (det., vs prev.) |",
              "|---|---:|---:|---:|---:|---|---:|"]
        for s, row in pdoc["strategies"].items():
            sc = _cid(s)
            if row.get("status") == "icer" and row.get("icer") is not None:
                vs_arm = row.get("vs")
                icer_cell = f"[CLAIM:cea.{pc}.{sc}.icer] (vs {vs_arm})" if vs_arm else f"[CLAIM:cea.{pc}.{sc}.icer]"
            else:
                icer_cell = "—"
            L.append(
                f"| {s} | [CLAIM:cea.{pc}.{sc}.cost] | [CLAIM:cea.{pc}.{sc}.health] | "
                f"[CLAIM:cea.{pc}.{sc}.delta_cost] | [CLAIM:cea.{pc}.{sc}.delta_health] | "
                f"[CLAIM:cea.{pc}.{sc}.status] | {icer_cell} |"
            )
        L += ["", "| Threshold | Chosen | P(cost-effective) | EVPI | EVPI / person |",
              "|---|---|---:|---:|---:|"]
        for tid, tdoc in pdoc["thresholds"].items():
            tc = _cid(tid)
            if "p_cost_effective_pct" in tdoc:
                L.append(
                    f"| {tid} | [CLAIM:cea.{pc}.{tc}.chosen] | [CLAIM:cea.{pc}.{tc}.p_ce] | "
                    f"[CLAIM:cea.{pc}.{tc}.evpi] | [CLAIM:cea.{pc}.{tc}.evpi_per_person] |"
                )
            else:
                L.append(f"| {tid} | [CLAIM:cea.{pc}.{tc}.chosen] | — | — | — |")
        if pdoc.get("prices"):
            L += ["", "| Price input | Target strategy | Threshold | Status | Threshold price | Bracket |",
                  "|---|---|---|---|---:|---|"]
            extra_price_rows: list[str] = []
            for pid, prdoc in pdoc["prices"].items():
                prc = _cid(pid)
                for tid, tr in (prdoc.get("threshold") or {}).items():
                    tc = _cid(tid)
                    tgt_s = str(tr.get("strategy") or prdoc.get("strategy") or "—")
                    if tr.get("value") is not None:
                        L.append(
                            f"| {pid} | {tgt_s} | {tid} | [CLAIM:cea.{pc}.{prc}.{tc}.status] | "
                            f"[CLAIM:cea.{pc}.{prc}.{tc}.threshold] | "
                            f"[[CLAIM:cea.{pc}.{prc}.{tc}.bracket_lo], [CLAIM:cea.{pc}.{prc}.{tc}.bracket_hi]] |"
                        )
                    else:
                        L.append(f"| {pid} | {tgt_s} | {tid} | [CLAIM:cea.{pc}.{prc}.{tc}.status] | — | — |")
                vs_ref_map = prdoc.get("threshold_vs_ref") or {}
                if vs_ref_map:
                    for s_aff, s_by_t in vs_ref_map.items():
                        sc_a = _cid(s_aff)
                        for tid, tr_r in (s_by_t or {}).items():
                            tc = _cid(tid)
                            val_c = f"[CLAIM:cea.{pc}.{prc}.vs_ref.{sc_a}.{tc}.threshold]" if tr_r.get("value") is not None else "—"
                            extra_price_rows.append(
                                f"| {pid} | {s_aff} vs {hl_ref} | {tid} | [CLAIM:cea.{pc}.{prc}.vs_ref.{sc_a}.{tc}.status] | {val_c} |"
                            )
                for s_aff, tr_cs in (prdoc.get("cost_saving_vs_ref") or {}).items():
                    if isinstance(tr_cs, Mapping) and "cost_saving" in ((vs_ref_map.get(s_aff) or {})):
                        # User threshold already occupies "cost_saving" in threshold_vs_ref; surface dedicated zero-WTP row too
                        if (vs_ref_map[s_aff]["cost_saving"].get("value") != tr_cs.get("value")
                                or vs_ref_map[s_aff]["cost_saving"].get("status") != tr_cs.get("status")):
                            sc_a = _cid(s_aff)
                            val_c = f"[CLAIM:cea.{pc}.{prc}.vs_ref.{sc_a}.zero_wtp.threshold]" if tr_cs.get("value") is not None else "—"
                            extra_price_rows.append(
                                f"| {pid} | {s_aff} vs {hl_ref} | zero_wtp | [CLAIM:cea.{pc}.{prc}.vs_ref.{sc_a}.zero_wtp.status] | {val_c} |"
                            )
                for pk_id, pentry in (prdoc.get("pairwise_thresholds") or {}).items():
                    pkc = _cid(pk_id)
                    lbl_p = f"{pentry['strategy_a']} vs {pentry['strategy_b']}"
                    for tid, tr_p in (pentry.get("thresholds") or {}).items():
                        if tr_p.get("value") is not None:
                            tc = _cid(tid)
                            extra_price_rows.append(
                                f"| {pid} | {lbl_p} | {tid} | [CLAIM:cea.{pc}.{prc}.pair.{pkc}.{tc}.status] | "
                                f"[CLAIM:cea.{pc}.{prc}.pair.{pkc}.{tc}.threshold] |"
                            )
            if extra_price_rows:
                L += ["", "#### Strategy-specific & pairwise price thresholds", "",
                      "| Price input | Comparison | Threshold | Status | Break-even price |",
                      "|---|---|---|---|---:|"] + extra_price_rows
        if pdoc.get("price_surfaces"):
            L += ["", "#### Two-way price surfaces", "",
                  "| Surface (X × Y) | Threshold | Strategy shares optimal | Grid switches |",
                  "|---|---|---|---:|"]
            for sid, sdoc in pdoc["price_surfaces"].items():
                sfc = _cid(sid)
                xy_lbl = f"{sid} ({sdoc['x_price']} × {sdoc['y_price']})"
                for tid, td in (sdoc.get("thresholds") or {}).items():
                    tc = _cid(tid)
                    shares_txt = ", ".join(
                        f"{s}: [CLAIM:cea.{pc}.surface.{sfc}.{tc}.share.{_cid(s)}]"
                        for s in (td.get("share_optimal_pct") or {})
                    )
                    L.append(f"| {xy_lbl} | {tid} | {shares_txt} | [CLAIM:cea.{pc}.surface.{sfc}.{tc}.n_switches] |")
        bi_doc = pdoc.get("budget_impact") or {}
        bi_ref = str(bi_doc.get("reference") or hl_ref)
        bi_strats = [s for s in (bi_doc.get("by_strategy") or {}) if s != bi_ref]
        if bi_strats:
            L += ["", "#### Fiscal budget impact vs reference (undiscounted over horizon)", "",
                  "| Strategy | Gross programme Δ | Consequence cost Δ | Net total Δ (horizon) | Net annual Δ | Discounted net Δ |",
                  "|---|---:|---:|---:|---:|---:|"]
            for s_bi in bi_strats:
                sc_bi = _cid(s_bi)
                L.append(
                    f"| {s_bi} | [CLAIM:cea.{pc}.budget_impact.{sc_bi}.gross_delta] | "
                    f"[CLAIM:cea.{pc}.budget_impact.{sc_bi}.consequence_delta] | "
                    f"[CLAIM:cea.{pc}.budget_impact.{sc_bi}.net_total] | "
                    f"[CLAIM:cea.{pc}.budget_impact.{sc_bi}.net_annual] | "
                    f"[CLAIM:cea.{pc}.budget_impact.{sc_bi}.discounted_net_total] |"
                )
    per_unit_map = cea_data.get("per_unit") or {}
    if 0 < len(per_unit_map) <= 50:
        th_ids_u = [str(t["id"]) for t in (spec.raw if hasattr(spec, "raw") else spec)["cost_effectiveness"]["thresholds"]]
        L += ["", "### Per-stratum optimal strategy", "",
              "| Stratum | " + " | ".join(th_ids_u) + " |",
              "|---|" + "|".join("---" for _ in th_ids_u) + "|"]
        for uid, udoc in per_unit_map.items():
            uc = _cid(uid)
            L.append("| " + str(uid) + " | " + " | ".join(
                f"[CLAIM:cea.unit.{uc}.{_cid(tid)}.chosen]" for tid in th_ids_u
            ) + " |")
    elif len(per_unit_map) > 50:
        L += ["", "### Per-stratum optimal strategy", "",
              f"Per-stratum NMB and optimal choices for all {len(per_unit_map)} strata are recorded in "
              "`analysis/cost_effectiveness.yaml` (`data.per_unit`; individual unit claims omitted above 50 strata)."]
    if cea_data.get("perspectives_agree"):
        L += ["", "Perspective agreement by threshold: " + ", ".join(
            f"{tid}: [CLAIM:cea.perspectives_agree.{_cid(tid)}]" for tid in cea_data["perspectives_agree"]
        ) + "."]
    if cea_data.get("switching"):
        th_ids = [str(t["id"]) for t in (spec.raw if hasattr(spec, "raw") else spec)["cost_effectiveness"]["thresholds"]]
        L += ["", "### Switching tests", "",
              "| Input | " + " | ".join(th_ids) + " |",
              "|---|" + "|".join("---" for _ in th_ids) + "|"]
        for sw in cea_data["switching"]:
            sw_id = _cid(sw["test_id"])
            cells = []
            for tid in th_ids:
                tc = _cid(tid)
                tr = (sw.get("thresholds") or {}).get(tid) or {}
                if tr.get("flip_lo") is not None and tr.get("flip_hi") is not None:
                    cells.append(f"[CLAIM:cea.dt.{sw_id}.{tc}.verdict] ([CLAIM:cea.dt.{sw_id}.{tc}.flip_lo]–[CLAIM:cea.dt.{sw_id}.{tc}.flip_hi])")
                else:
                    cells.append(f"[CLAIM:cea.dt.{sw_id}.{tc}.verdict]")
            L.append(f"| {sw['input']} | " + " | ".join(cells) + " |")
        for sw in cea_data["switching"]:
            if sw.get("note"):
                L.append(f"- Note ({sw['input']}): {sw['note']}")
    ot = cea_data.get("outcome_tables") or {}
    if ot.get("by_strategy"):
        L += ["", "### Disaggregated outcomes by strategy", "",
              "| Outcome | Strategy | Total (det.) | Averted vs ref (negative = excess) |",
              "|---|---|---:|---:|"]
        for oc, s_map in ot["by_strategy"].items():
            occ = _cid(oc)
            for s in s_map:
                sc = _cid(s)
                L.append(
                    f"| {oc} | {s} | [CLAIM:cea.outcome.{occ}.{sc}.total] | "
                    f"[CLAIM:cea.outcome.{occ}.{sc}.averted_vs_ref] |"
                )
    if ot.get("by_group"):
        L += ["", "#### Subgroup outcomes", "",
              "| Outcome | Subgroup | Strategy | Total (det.) | Averted vs ref (negative = excess) |",
              "|---|---|---|---:|---:|"]
        for oc, g_map in ot["by_group"].items():
            occ = _cid(oc)
            for g, s_map in g_map.items():
                gc = _cid(g)
                for s in s_map:
                    sc = _cid(s)
                    L.append(
                        f"| {oc} | {g} | {s} | [CLAIM:cea.outcome.{occ}.grp.{gc}.{sc}.total] | "
                        f"[CLAIM:cea.outcome.{occ}.grp.{gc}.{sc}.averted_vs_ref] |"
                    )
    horizons_map = cea_data.get("horizons") or {}
    if horizons_map:
        first_p_name = next(iter(cea_data.get("perspectives") or {}), "health_system")
        pc0 = _cid(first_p_name)
        L += ["", "### Multi-horizon CEA & fiscal comparison", "",
              "| Horizon | Window | Deaths | Strategy | Gross annual spend | Net annual Δ | Status / ICER |",
              "|---|---|---|---|---:|---:|---:|"]
        for hid, hdoc in horizons_map.items():
            hc = _cid(hid)
            pdoc_h = (hdoc.get("perspectives") or {}).get(first_p_name) or {}
            bi_h_s = (pdoc_h.get("budget_impact") or {}).get("by_strategy") or {}
            ref_h = str((pdoc_h.get("budget_impact") or {}).get("reference") or "")
            win_str = f"{hdoc.get('start'):g}–{hdoc.get('stop'):g}"
            for s, srow in (pdoc_h.get("strategies") or {}).items():
                if s == ref_h:
                    continue
                sc = _cid(s)
                ga = f"[CLAIM:cea.horizon.{hc}.{pc0}.budget_impact.{sc}.gross_annual]" if s in bi_h_s else "n/a"
                na = f"[CLAIM:cea.horizon.{hc}.{pc0}.budget_impact.{sc}.net_annual]" if s in bi_h_s else "n/a"
                ic_str = f"[CLAIM:cea.horizon.{hc}.{pc0}.{sc}.icer]" if (srow.get("status") == "icer" and srow.get("icer") is not None) else str(srow.get("status") or "")
                L.append(f"| `{hid}` | {win_str} | {hdoc.get('deaths')} | {s} | {ga} | {na} | {ic_str} |")

    be_doc = cea_data.get("budget_envelopes")
    if isinstance(be_doc, Mapping) and (be_doc.get("envelopes") or {}):
        L += ["", f"### Budget-constrained strategy comparison ({be_doc.get('basis')}, {be_doc.get('period')}, horizon `{be_doc.get('horizon_id')}`)", "",
              "| Envelope | Cap | Strategy | Mode | Scale | Spend | Δ Health | Best at cap |",
              "|---|---:|---|---|---:|---:|---:|---|"]
        for eid, edoc in (be_doc.get("envelopes") or {}).items():
            ec = _cid(eid)
            for s_e, srow in (edoc.get("strategies") or {}).items():
                sc_e = _cid(s_e)
                mode_lbl = str(srow.get("scaling_mode") or "")
                if srow.get("feasible_at_cap") is False:
                    mode_lbl = f"{mode_lbl} (infeasible > cap)" if mode_lbl else "infeasible (> cap)"
                L.append(
                    f"| `{eid}` | {float(edoc['usd']):,.0f} | {s_e} | {mode_lbl} | "
                    f"[CLAIM:cea.envelope.{ec}.{sc_e}.scale] | [CLAIM:cea.envelope.{ec}.{sc_e}.spend] | "
                    f"[CLAIM:cea.envelope.{ec}.{sc_e}.delta_health] | [CLAIM:cea.envelope.{ec}.best_strategy] |"
                )

    L.append("")
    return L


def headline(run_dir: str) -> dict:
    """Headline numbers for a standalone cost_effectiveness run (impact ledger before/after a fix)."""
    from toolkit.analysis.artifacts import read
    d = read(run_dir, "analysis/cost_effectiveness.yaml")["data"]
    hl = d.get("headline") or {}
    out = {
        "cea_chosen": hl.get("chosen"),
        "cea_status": hl.get("status"),
        "cea_delta_cost": float(hl["delta_cost"]) if hl.get("delta_cost") is not None else None,
        "cea_delta_health": float(hl["delta_health"]) if hl.get("delta_health") is not None else None,
    }
    if hl.get("icer") is not None:
        out["cea_icer"] = float(hl["icer"])
    return out


def _run_spec_decision_tests(A, z0: Mapping, out0: Mapping, life_table, run_dir: str, S) -> list[dict]:
    """Execute spec-declared `analysis.decision_tests` (`parameter_value`, `cost_items`, `unit_attribute`) on
    standalone CEA strategies, writing harness-produced result YAMLs under `models/decision_tests/` with both
    unconditional optimal choice and conditional active-strategy rankings."""
    from toolkit.analysis.artifacts import _safe_io, plain
    raw_tests = ((A.spec.raw.get("analysis") or {}).get("decision_tests") or [])
    if not raw_tests:
        return []
    ce = A.spec.raw["cost_effectiveness"]
    first_p = ce["perspectives"][0]
    ref = ce["reference"]
    active_strats = [s for s in ce["strategies"] if s != ref]
    thresholds = list(ce["thresholds"])
    units = [A.by_id[i] for i in A.ids]
    evs0, prog0 = extract_events_and_prog_costs(A, out0)
    base_ce = compose_perspective_totals(A.spec, units, evs0, prog0, life_table=life_table)[first_p]["strategies_ce"]
    base_chosen: dict[str, str] = {}
    base_active_rank: dict[str, list[str]] = {}
    base_active_top: dict[str, str | None] = {}
    for t in thresholds:
        t_id = str(t["id"])
        lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
        ch0 = nmb_choice(base_ce, lam, reference=ref)
        base_chosen[t_id] = ch0["chosen"]
        rk0 = sorted(active_strats, key=lambda s: (-float(ch0["nmb"][s]), s))
        base_active_rank[t_id] = rk0
        base_active_top[t_id] = rk0[0] if rk0 else None

    def _eval_choices(ce_map: Mapping[str, tuple[float, float]]) -> dict:
        ch_map: dict[str, str] = {}
        active_rank: dict[str, list[str]] = {}
        active_top: dict[str, str | None] = {}
        nmb_vs_ref: dict[str, dict[str, float]] = {}
        diff = False
        active_diff = False
        for t in thresholds:
            t_id = str(t["id"])
            lam = float(t["lambda"] if "lambda" in t else t["usd_per_unit"])
            ch_res = nmb_choice(ce_map, lam, reference=ref)
            ch = ch_res["chosen"]
            nmbs = ch_res["nmb"]
            ref_nmb = float(nmbs.get(ref, 0.0))
            ch_map[t_id] = ch
            nmb_vs_ref[t_id] = {s: round(float(nmbs[s]) - ref_nmb, 2) for s in ce["strategies"] if s in nmbs}
            rk = sorted(active_strats, key=lambda s: (-float(nmbs[s]), s))
            active_rank[t_id] = rk
            active_top[t_id] = rk[0] if rk else None
            if ch != base_chosen[t_id]:
                diff = True
            if rk != base_active_rank[t_id]:
                active_diff = True
        return {
            "chosen_by_threshold": ch_map,
            "changed": diff,
            "active_top_by_threshold": active_top,
            "active_ranking_by_threshold": active_rank,
            "active_ranking_changed": active_diff,
            "nmb_vs_ref_by_threshold": nmb_vs_ref,
        }

    def _policy_note(changed_any: bool, active_changed_any: bool) -> str | None:
        if not changed_any and active_changed_any:
            return (f"Unconditional optimal strategy remains unchanged (baseline: {base_chosen}), "
                    "but conditional ranking among active strategies shifts under this perturbation.")
        return None

    pkg_components = {str(k): sorted(v) for k, v in A.pk.items()}

    def _pkg_benefit_delta(ce_v: Mapping, out_v: Mapping) -> dict[str, float]:
        deltas: dict[str, float] = {}
        for k in A.pk:
            dh = 0.0
            if k in ce_v and k in base_ce:
                dh = abs(float(ce_v[k][1]) - float(base_ce[k][1]))
            dy = max(
                (abs(float(((out_v.get(i) or {}).get("y") or {}).get(k, {}).get(A.primary, 0.0))
                     - float(((out0.get(i) or {}).get("y") or {}).get(k, {}).get(A.primary, 0.0)))
                 for i in A.ids),
                default=0.0,
            )
            deltas[str(k)] = max(dh, dy)
        return deltas

    out_rows: list[dict] = []
    for dt in raw_tests:
        if not isinstance(dt, Mapping):
            continue
        tid = str(dt.get("id") or "")
        ttype = str(dt.get("type") or "")
        stmt = str(dt.get("text") or tid)
        safe_id = _cid(tid) or "dt"
        rel = f"models/decision_tests/{safe_id}.yaml"

        if ttype == "parameter_value":
            pname = str(dt.get("parameter") or "")
            vals = list(dt.get("values") or [])
            if not pname or not vals:
                out_rows.append({"test_id": tid, "path": None, "status": "not_run", "verdict": "NOT_RUN",
                                 "can_move_plan": False, "statement": f"{stmt} (missing parameter or values)",
                                 "decision_changes": False, "active_ranking_changes": False})
                continue
            companions = (
                {str(wk): float(wv) for wk, wv in dt["with"].items()}
                if isinstance(dt.get("with"), Mapping) and dt["with"] else {}
            )
            base_val = A.theta0.get(pname)
            rows_v = []
            ident_flags: list[bool] = []
            ben_delta = {str(k): 0.0 for k in A.pk}
            max_cost_delta = 0.0
            changed_any = False
            active_changed_any = False
            for val in vals:
                v_f = float(val)
                is_id = (
                    base_val is not None
                    and abs(v_f - float(base_val)) <= 1e-12 * max(1.0, abs(float(base_val)))
                    and all(
                        wk in A.theta0 and abs(wv - float(A.theta0[wk])) <= 1e-12 * max(1.0, abs(float(A.theta0[wk])))
                        for wk, wv in companions.items()
                    )
                )
                ident_flags.append(bool(is_id))
                theta_v = dict(A.theta0, **companions, **{pname: v_f})
                out_v, _, _ = A.evaluate(theta_v, z0)
                evs_v, prog_v = extract_events_and_prog_costs(A, out_v)
                ce_v = compose_perspective_totals(A.spec, units, evs_v, prog_v, life_table=life_table)[first_p]["strategies_ce"]
                for k_d, d_val in _pkg_benefit_delta(ce_v, out_v).items():
                    if d_val > ben_delta[k_d]:
                        ben_delta[k_d] = d_val
                for k_c in ce_v:
                    if k_c in base_ce:
                        max_cost_delta = max(max_cost_delta, abs(float(ce_v[k_c][0]) - float(base_ce[k_c][0])))
                ev = _eval_choices(ce_v)
                changed_any = changed_any or ev["changed"]
                active_changed_any = active_changed_any or ev["active_ranking_changed"]
                rows_v.append({"value": v_f, **ev})
            max_ben_d = max((float(v) for v in ben_delta.values()), default=0.0)
            no_effect = bool(any(not fl for fl in ident_flags) and max_ben_d <= 1e-12 and max_cost_delta <= 1e-12)
            pnote = _policy_note(changed_any, active_changed_any)
            if no_effect:
                pnote = (
                    f"uninformative test: varying {pname!r} produced zero change in strategy outcomes or costs "
                    "(observation-only or uncoupled parameter; NO_CHANGE does not establish policy robustness)"
                )
            doc = {
                "produced_by": "harness", "producer": PRODUCER, "test_id": tid, "type": ttype,
                "status": "run",
                "varied": {"parameter": pname, "values": [float(v) for v in vals]},
                "criterion": f"NMB-optimal strategy ({first_p} perspective) across declared thresholds",
                "baseline_chosen": base_chosen, "baseline_active_ranking": base_active_rank,
                "decision_changes": bool(changed_any), "active_ranking_changes": bool(active_changed_any),
                "no_effect": no_effect,
                "max_benefit_delta": float(max_ben_d),
                "max_cost_delta": float(max_cost_delta),
                **({"policy_note": pnote} if pnote else {}),
                **({"with": companions} if companions else {}),
                "perturbation_identity": ident_flags,
                "missing_subtraction": [],
                "benefit_change_by_package": ben_delta,
                "package_components": pkg_components,
                "results": rows_v,
            }
            _safe_io().write_nofollow(run_dir, rel, yaml.safe_dump(plain(doc), sort_keys=False).encode("utf-8"), atomic=True)
            S.deliverable(os.path.join(run_dir, rel), PRODUCER, "decision_test")
            out_rows.append({
                "test_id": tid, "path": rel, "status": "ok",
                "verdict": "CHANGES_PLAN" if changed_any else "NO_CHANGE",
                "can_move_plan": not no_effect, "no_effect": no_effect,
                "max_benefit_delta": float(max_ben_d), "max_cost_delta": float(max_cost_delta),
                "statement": stmt, "decision_changes": bool(changed_any),
                "active_ranking_changes": bool(active_changed_any),
            })
        elif ttype == "cost_items":
            mults = {str(k): float(v) for k, v in (dt.get("multipliers") or {}).items()}
            if not mults:
                out_rows.append({"test_id": tid, "path": None, "status": "not_run", "verdict": "NOT_RUN",
                                 "can_move_plan": False, "statement": f"{stmt} (missing multipliers)",
                                 "decision_changes": False, "active_ranking_changes": False})
                continue
            ce_m = compose_perspective_totals(
                A.spec, units, evs0, prog0, life_table=life_table, cost_mult=mults,
            )[first_p]["strategies_ce"]
            ev = _eval_choices(ce_m)
            diff = ev["changed"]
            active_diff = ev["active_ranking_changed"]
            pnote = _policy_note(diff, active_diff)
            doc = {
                "produced_by": "harness", "producer": PRODUCER, "test_id": tid, "type": ttype,
                "status": "run",
                "varied": {"cost_item_multipliers": mults},
                "criterion": f"NMB-optimal strategy ({first_p} perspective) across declared thresholds",
                "baseline_chosen": base_chosen, "baseline_active_ranking": base_active_rank,
                "decision_changes": bool(diff), "active_ranking_changes": bool(active_diff),
                **({"policy_note": pnote} if pnote else {}),
                "perturbation_identity": [all(abs(m - 1.0) <= 1e-12 for m in mults.values())],
                "missing_subtraction": [],
                "benefit_change_by_package": {str(k): 0.0 for k in A.pk},
                "package_components": pkg_components,
                "results": [{"multipliers": mults, **ev}],
            }
            _safe_io().write_nofollow(run_dir, rel, yaml.safe_dump(plain(doc), sort_keys=False).encode("utf-8"), atomic=True)
            S.deliverable(os.path.join(run_dir, rel), PRODUCER, "decision_test")
            out_rows.append({
                "test_id": tid, "path": rel, "status": "ok",
                "verdict": "CHANGES_PLAN" if diff else "NO_CHANGE",
                "can_move_plan": True, "statement": stmt, "decision_changes": bool(diff),
                "active_ranking_changes": bool(active_diff),
            })
        elif ttype == "unit_attribute":
            from toolkit.analysis import decision_tests as _DT
            pl = _DT.plan_test(A.spec, dt, _DT.runtime_evidence(A))
            if pl.get("status") != "runs":
                out_rows.append({
                    "test_id": tid, "path": None, "status": "not_run", "verdict": "NOT_RUN",
                    "can_move_plan": False, "statement": f"{stmt} ({pl.get('why') or 'unit_attribute not runnable'})",
                    "decision_changes": False, "active_ranking_changes": False,
                })
                continue
            rows_v = []
            ident_flags = []
            ben_delta = {str(k): 0.0 for k in A.pk}
            max_cost_delta = 0.0
            changed_any = False
            active_changed_any = False
            for pt in pl.get("perturbations") or []:
                ident_flags.append(bool(pt.get("identity")))
                A2 = _DT.arm_analysis(A, pt["_rows"])
                out_v, _, _ = A2.evaluate(A2.theta0, z0)
                evs_v, prog_v = extract_events_and_prog_costs(A2, out_v)
                ce_v = compose_perspective_totals(
                    A2.spec, A2.spec.units(), evs_v, prog_v, life_table=life_table,
                )[first_p]["strategies_ce"]
                for k_d, d_val in _pkg_benefit_delta(ce_v, out_v).items():
                    if d_val > ben_delta[k_d]:
                        ben_delta[k_d] = d_val
                for k_c in ce_v:
                    if k_c in base_ce:
                        max_cost_delta = max(max_cost_delta, abs(float(ce_v[k_c][0]) - float(base_ce[k_c][0])))
                ev = _eval_choices(ce_v)
                changed_any = changed_any or ev["changed"]
                active_changed_any = active_changed_any or ev["active_ranking_changed"]
                rows_v.append({"value": pt.get("value"), **ev})
            max_ben_d = max((float(v) for v in ben_delta.values()), default=0.0)
            no_effect = bool(any(not fl for fl in ident_flags) and max_ben_d <= 1e-12 and max_cost_delta <= 1e-12)
            pnote = _policy_note(changed_any, active_changed_any)
            if no_effect:
                pnote = (
                    "uninformative test: varying unit_attribute produced zero change in strategy outcomes or costs "
                    "(NO_CHANGE does not establish policy robustness)"
                )
            doc = {
                "produced_by": "harness", "producer": PRODUCER, "test_id": tid, "type": ttype,
                "status": "run",
                "varied": dict(pl.get("info") or {}),
                "criterion": f"NMB-optimal strategy ({first_p} perspective) across declared thresholds",
                "baseline_chosen": base_chosen, "baseline_active_ranking": base_active_rank,
                "decision_changes": bool(changed_any), "active_ranking_changes": bool(active_changed_any),
                "no_effect": no_effect,
                "max_benefit_delta": float(max_ben_d),
                "max_cost_delta": float(max_cost_delta),
                **({"policy_note": pnote} if pnote else {}),
                "perturbation_identity": ident_flags,
                "missing_subtraction": [],
                "benefit_change_by_package": ben_delta,
                "package_components": pkg_components,
                "results": rows_v,
            }
            _safe_io().write_nofollow(run_dir, rel, yaml.safe_dump(plain(doc), sort_keys=False).encode("utf-8"), atomic=True)
            S.deliverable(os.path.join(run_dir, rel), PRODUCER, "decision_test")
            out_rows.append({
                "test_id": tid, "path": rel, "status": "ok",
                "verdict": "CHANGES_PLAN" if changed_any else "NO_CHANGE",
                "can_move_plan": not no_effect, "no_effect": no_effect,
                "max_benefit_delta": float(max_ben_d), "max_cost_delta": float(max_cost_delta),
                "statement": stmt, "decision_changes": bool(changed_any),
                "active_ranking_changes": bool(active_changed_any),
            })
        else:
            out_rows.append({
                "test_id": tid, "path": None, "status": "not_run", "verdict": "NOT_RUN",
                "can_move_plan": False,
                "statement": f"{stmt} (standalone cost_effectiveness does not run allocation test type {ttype!r})",
                "decision_changes": False, "active_ranking_changes": False,
            })
    return out_rows


def run_standalone(
    run_dir: str,
    spec,
    S,
    eng,
    arts: dict,
    data_in: list,
    eng_files: list,
    A,
    out0: Mapping,
    cost0: Mapping,
    z0: Mapping,
    cal: dict,
    events0: list,
    *,
    draws=None,
    log=print,
    t0: float | None = None,
    anchor=None,
    calibration_fit=None,
) -> dict:
    """Standalone `deliverable.kind: cost_effectiveness` path of `toolkit/analysis/run.py`:
    evaluates CEA point & probabilistic uncertainty draws (no envelope/ILP solve), spec decision tests,
    CEA figures, claims ledger, results.md, and finalizes the manifest."""
    import time
    from toolkit.analysis import claims as CL, figures as FG, uncertainty as UQ
    from toolkit.analysis.artifacts import _safe_io
    from toolkit.analysis.core import AnalysisBlocked, q as _q
    from toolkit.spec import priors as PRI

    t0 = time.time() if t0 is None else t0
    ce = spec.raw["cost_effectiveness"]
    ce_strats = list(ce["strategies"])
    first_p = ce["perspectives"][0]
    ref = ce["reference"]

    # Guard point evaluation against model corrections bearing on any CEA strategy
    pt_hits = [e for e in events0 if e.get("package") in ("*", *ce_strats)]
    if pt_hits:
        raise AnalysisBlocked("point strategies", pt_hits)

    # Uncertainty draws (no allocation ILP solve)
    from toolkit.analysis import burden as BV
    bcol = BV.Collector(A) if BV.section(spec.raw) is not None else None
    bcol = bcol if bcol is None or bcol.refs else None
    ccol = Collector(A)
    diag_spec = (spec.raw.get("analysis") or {}).get("diagnostics") or {}
    diag_comp = getattr(A, "comp", ref)
    dcol = CL.DiagnosticCollector(diag_spec.keys(), A.ids, ce_strats, diag_comp) if diag_spec else None
    scope = spec.uncertainty_scope()
    pre = UQ.evaluate_draws(A, draws)
    nd, sd, D = pre["draws"], pre["seed"], pre["drawer"]
    outs_u: list[dict] = []
    samples: dict[str, list] = {}
    corr_any = 0
    clamped_draws = []
    for d, r in enumerate(pre["rows"]):
        if r["clamped"]:
            clamped_draws.append({"draw": d, "units": len(r["clamped"]), "examples": r["clamped"][:5]})
        corr_any += bool(r["events"])
        draw_hits = [e for e in r["events"] if e.get("package") in ("*", *ce_strats)]
        if draw_hits:
            raise AnalysisBlocked(f"uncertainty draw {d}", draw_hits)
        if bcol is not None:
            bcol.add(r["out"], r["events"], r["cost"])
        if dcol is not None:
            dcol.add(r["out"], r["events"], r["cost"])
        ccol.add(r["out"], r["events"], r["cost"], r["sampled"])
        c_ref = ccol.costs[first_p][ref][-1]
        e_ref = ccol.health[first_p][ref][-1]
        row_u: dict[str, float] = {}
        for s in ce_strats:
            if s != ref:
                row_u[f"{s}_delta_cost"] = ccol.costs[first_p][s][-1] - c_ref
                row_u[f"{s}_delta_health"] = ccol.health[first_p][s][-1] - e_ref
        outs_u.append(row_u)
        for k, v in (r["sampled"] or {}).items():
            samples.setdefault(k, []).append(v)

    prov = None
    if A.method == "posterior" and D.post_draws is not None:
        from toolkit.analysis import calibration as C
        smp = C.sample_of(A.lik)
        found = C.check_provenance(smp, D.records)
        prov = {
            "sample_id": smp["sample_id"],
            "draws": len(D.records),
            "rows": [r["row"] for r in D.records],
            "applied": D.records,
            "findings": found,
            "alarms": C.spread_alarm(smp, D.records),
        }
        if found:
            raise ValueError(
                f"uncertainty: {len(found)} draws are not rows of the canonical posterior sample "
                f"(e.g. {found[0]})"
            )
        pd_post = list((A.lik or {}).get("prior_dominated") or [])
        if pd_post:
            import sys as _sys
            _sc_dir = os.path.join(ROOT, "scripts")
            if _sc_dir not in _sys.path:
                _sys.path.insert(0, _sc_dir)
            import render_claims
            meta = dict(scope["interval"])
            meta["prior_dominated"] = sorted(set(meta.get("prior_dominated") or []) | set(pd_post))
            scope = dict(scope, interval=meta, label=render_claims.interval_label(meta))
    if D.jc_draws is not None:
        from toolkit.analysis import calibration as C
        smp = A.joint["sample"]
        found = C.check_provenance(smp, D.jc_records)
        if found:
            raise ValueError(
                f"uncertainty: {len(found)} draws are not rows of the joint calibration's region sample "
                f"(e.g. {found[0]})"
            )
        prov = dict(
            prov or {},
            joint_calibration={
                "sample_id": smp["sample_id"],
                "draws": len(D.jc_records),
                "rows": [r["row"] for r in D.jc_records],
                "alarms": C.spread_alarm(smp, D.jc_records),
            },
        )
    plan_ = PRI.plan(spec)
    plan_["emulator_error"] = (getattr(A.model, "accuracy", {}) or {}).get("error_model") if "emulator" in D.src else None
    unc_data = {
        "draws": nd,
        "seed": sd,
        "covers": scope["covers"],
        "excludes": scope["excludes"],
        "label": scope["label"],
        "interval": scope["interval"],
        "fixed_plan": {"not_applicable": "cost_effectiveness deliverable: no allocation plan"},
        "calibration_clamped": {"draws": len(clamped_draws), "max_units": max((c["units"] for c in clamped_draws), default=0),
                                "per_draw": clamped_draws},
        "model_corrections": {"draws_with_corrections": corr_any, "draws_with_corrections_on_plan": 0},
        "draw_plan": plan_,
        "prior_dominated": sorted(set(plan_["prior_dominated"]) | set((A.lik or {}).get("prior_dominated") or [])),
    }
    if prov is not None:
        unc_data["draw_provenance"] = prov
    d_psa = dcol.summarize(level=scope["level"]) if dcol is not None else {}
    if d_psa:
        unc_data["diagnostics"] = d_psa
    arts["uncertainty"] = S.write("uncertainty", unc_data, UQ.PRODUCER, [arts["calibration"]] + eng_files)
    agg = UQ.summarise_outputs(outs_u, samples, nd, level=scope["level"], summary=_q)
    rep = {
        "producer": UQ.PRODUCER, "produced_by": "harness", "n_draws": nd, "n_draws_requested": nd,
        "n_successful": nd - len(agg["errors"]), "n_failed": len(agg["errors"]), "seed": sd,
        "interval_label": scope["label"], "interval": scope["interval"], "covers": scope["covers"],
        "excludes": scope["excludes"], "degenerate_outputs": agg["degenerate_outputs"],
        "sampler_varied_parameters": len(agg["varied_params"]), "scalar_outputs": agg["scalar_outputs"],
        "categorical_outputs": agg["categorical_outputs"], "parameter_samples": agg["parameter_samples"],
        "backend": "local",
        "sources_drawn": [x["kind"] for x in plan_["sources"] if x["status"] == "drawn"],
        "sources_not_drawn": [{k: x[k] for k in ("kind", "status", "reason") if k in x} for x in plan_["sources"]
                              if x["status"] != "drawn"],
        "parameters_drawn": [{k: x.get(k) for k in ("name", "source_kind", "dist", "range", "source")}
                             for x in plan_["drawn"]],
        "parameters_fixed": [{k: x.get(k) for k in ("name", "kind", "value", "reason")} for x in plan_["fixed"]
                             if x["status"] == "fixed"],
        "not_exposed": plan_["not_exposed"], "emulator_error": plan_["emulator_error"],
    }
    S.deliverable(UQ.write_report(run_dir, rep), UQ.PRODUCER, "uncertainty_report")
    log(f"UQ (cost_effectiveness): {nd} draws ({scope['label']})")

    # Point + probabilistic CEA
    cea_res = run_cea(A, out0, cost0, collector=ccol, plan=None, uq_level=scope["level"])
    d_pt = CL.summarize_diagnostics_point(diag_spec, out0, A.ids, ce_strats, diag_comp)
    if d_pt:
        cea_res["diagnostics"] = d_pt
    cea_in = [arts["calibration"], arts["uncertainty"]]
    lt_p = ((spec.raw.get("cost_effectiveness") or {}).get("health_measure") or {}).get("life_table")
    lt_csv = lt_p.get("csv") if isinstance(lt_p, dict) else (lt_p if isinstance(lt_p, str) else None)
    if isinstance(lt_csv, str) and lt_csv:
        cea_in.append(spec.resolve(lt_csv))
    arts["cost_effectiveness"] = S.write("cost_effectiveness", cea_res, PRODUCER, cea_in)
    write_price_surfaces_csv(run_dir, cea_res, S=S)
    log(f"cost_effectiveness: perspectives={list(cea_res['perspectives'])}, headline={cea_res['headline']['chosen']}")

    # External burden validation (validation.burden), identical to run.py's allocation path
    bvd = None
    if bcol is not None:
        hl_ch = cea_res["headline"]["chosen"]
        pt_stub = {
            "averted": {
                oc: sum(float(out0[i]["y"][ref][oc]) - float(out0[i]["y"][hl_ch][oc]) for i in A.ids)
                for oc in A.outcomes
            }
        }
        bvd = BV.run(A, out0, z0, pt_stub, bcol, level=scope["level"], events0=events0)
        arts["burden_validation"] = S.write(
            "burden_validation", bvd, BV.PRODUCER,
            [arts["calibration"], arts["uncertainty"], BV.csv_path(spec)],
        )
        log(f"burden validation (cost_effectiveness): {bvd['summary']}")

    # Spec-declared decision tests on CEA strategies
    dts = _run_spec_decision_tests(A, z0, out0, ccol.life_table, run_dir, S)
    arts["decision_tests"] = S.write("decision_tests", {"tests": dts}, PRODUCER, [arts["cost_effectiveness"]] + eng_files)

    # Figures
    rend = FG.render(run_dir)
    figs = rend["figures"]
    arts["figures"] = S.write("figures", {"figures": figs, "not_produced": rend["not_produced"],
                                          "tiers": rend["tiers"], "groups": rend["groups"],
                                          "overviews": rend.get("overviews") or {}}, FG.PRODUCER,
                              sorted({s for f in figs for s in f["sources"]}))
    for fgd in figs:
        S.deliverable(os.path.join(run_dir, fgd["path"]), FG.PRODUCER, "figure")

    # Admitted held-out trial benchmarks (agent-built engines)
    tb = CL.load_admitted_trial_benchmarks(run_dir)
    if tb is not None:
        arts["trial_benchmarks"] = S.write("trial_benchmarks", tb, PRODUCER,
                                           [os.path.join(run_dir, "engine_build", "admission.json")])

    # Claims ledger + results.md
    cl_list = [CL._c("uq.draws", "count", arts["uncertainty"], "data.draws", "draws")]
    cl_list += claims(CL._c, arts["cost_effectiveness"], cea_res, spec, uq_interval=scope["interval"])
    for j, drow in enumerate(dts):
        cl_list.append(CL._c(f"dt.{_cid(drow['test_id'])}.verdict", "label", arts["decision_tests"],
                             f"data.tests[{j}].verdict"))
    for r_sv in CL._spec_rows(A, claimable=True):
        n_sv, f_sv = r_sv["name"], f"data.spec_values.{r_sv['name']}"
        cl_list.append(CL._c(f"spec_value.{n_sv}.value", "scalar", arts["engine"], f"{f_sv}.value", r_sv["units"]))
        cl_list.append(CL._c(f"spec_value.{n_sv}.card_value", "scalar", arts["engine"], f"{f_sv}.card_value", r_sv["units"]))
    from toolkit.analysis import calibration_fit as CFIT
    if d_pt:
        cl_list += CL.diagnostic_claims(
            CL._c, arts["cost_effectiveness"], "data.diagnostics", arts["uncertainty"],
            d_pt, d_psa, diag_comp, uq_interval=scope["interval"],
        )
    if tb is not None:
        cl_list += CL.trial_benchmark_claims(arts["trial_benchmarks"], tb)
    if calibration_fit is not None and "calibration_fit" in arts:
        cl_list += CFIT.claims(CL._c, arts["calibration_fit"], calibration_fit)
    if bvd is not None and "burden_validation" in arts:
        cl_list += BV.claims(CL._c, arts["burden_validation"], bvd)
    if anchor is not None and "burden_anchor" in arts:
        cl_list += BV.anchor_claims(CL._c, arts["burden_anchor"], anchor)

    _safe_io().write_nofollow(
        run_dir, CL.SPEC_REL.replace(os.sep, "/"),
        yaml.safe_dump({"producer": PRODUCER, "produced_by": "harness", "claims": cl_list}, sort_keys=False, width=120).encode("utf-8"),
        atomic=True,
    )
    B, R = CL._scripts()
    doc, errs = B.write(run_dir)
    if errs or doc is None:
        raise RuntimeError(f"claims ledger: {errs}")
    if doc.get("unresolved"):
        raise RuntimeError(f"claims ledger: unresolved harness claims {doc['unresolved'][:3]}")
    loaded_claims = R.load_claims(os.path.join(run_dir, "models", "claims_ledger.yaml"))
    md_lines = [
        "# Results (Cost-Effectiveness Analysis)",
        "",
        f"Uncertainty draws: [CLAIM:uq.draws] ({scope['label']}).",
        *results_lines(cea_res, spec),
    ]
    if d_pt:
        md_lines += CL.diagnostics_results_lines(d_pt, d_psa, diag_comp)
    if dts:
        md_lines += ["", "## Decision tests", "", "| Test | Verdict | Statement |", "|---|---|---|"]
        for drow in dts:
            stmt_d = str(drow["statement"])
            if drow.get("no_effect") is True:
                stmt_d += " *(no_effect: zero outcome & cost delta)*"
            md_lines.append(f"| {drow['test_id']} | [CLAIM:dt.{_cid(drow['test_id'])}.verdict] | {stmt_d} |")
        md_lines.append("")
    if tb is not None:
        md_lines += CL.trial_benchmark_markdown(tb)
    if calibration_fit is not None:
        md_lines += CFIT.results_lines(calibration_fit)
    if anchor is not None:
        md_lines += BV.anchor_results_lines(anchor)
    if bvd is not None:
        md_lines += BV.results_lines(bvd)
    rendered, unresolved = R.render_text("\n".join(md_lines) + "\n", loaded_claims)
    if unresolved:
        raise RuntimeError(f"results.md: unresolved claims {unresolved}")
    _safe_io().write_nofollow(run_dir, "results.md", rendered.encode("utf-8"), atomic=True)
    c_rec = {"n_claims": len(loaded_claims), "unresolved": doc.get("unresolved") or [],
             "ledger": "models/claims_ledger.yaml", "spec": CL.SPEC_REL, "results": "results.md"}
    arts["claims"] = S.write("claims", c_rec, PRODUCER,
                             [arts["cost_effectiveness"], arts["uncertainty"], arts["decision_tests"], arts["calibration"]]
                             + ([arts["trial_benchmarks"]] if tb is not None else [])
                             + ([arts["calibration_fit"]] if calibration_fit is not None and "calibration_fit" in arts else [])
                             + ([arts["burden_validation"]] if bvd is not None and "burden_validation" in arts else [])
                             + ([arts["burden_anchor"]] if anchor is not None and "burden_anchor" in arts else []))
    for rel_c, role_c in ((c_rec["spec"], "claims_spec"), (c_rec["ledger"], "claims_ledger"), (c_rec["results"], "results")):
        S.deliverable(os.path.join(run_dir, rel_c), PRODUCER, role_c)

    S.manifest["wall_s"] = round(time.time() - t0, 1)
    S.manifest["deliverable_kind"] = "cost_effectiveness"
    S.manifest["expected"] = {
        "kinds": list(EXPECTED_KINDS) + (["emulator"] if A.model.kind == "emulator" else [])
        + (["burden_validation"] if bvd is not None else [])
        + (["burden_anchor"] if anchor else []),
        "roles": list(EXPECTED_ROLES),
        "decision_tests": {x["test_id"]: x["path"] for x in dts if x.get("path")},
    }
    S.finalize("complete")
    if os.environ.get("MA_SKIP_EXPORT_BUNDLE") != "1":
        try:
            from toolkit.analysis import export_bundle as EB
            eb_info = EB.export_run(run_dir, verify=False, record_verification=True)
            v_st = (eb_info.get("verified") or {}).get("status", "unverified")
            log(f"model_bundle: exported {eb_info['n_files']} standalone files (verify={v_st})")
        except Exception as _eb_err:  # noqa: BLE001 -- non-fatal for exotic test engines
            log(f"model_bundle: skipped ({type(_eb_err).__name__}: {_eb_err})")
    return {"artifacts": arts, "cost_effectiveness": cea_res, "uncertainty": unc_data,
            "decision_tests": dts, "calibration": cal, "burden_validation": bvd, "wall_s": S.manifest["wall_s"]}


# --------------------------------------------------------------------------- Self-test (CE1-CE4, CE6-CE13, CE15)
def _self_test() -> int:
    fails: list[str] = []

    def ok(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # CE1: six strategies — dominance, extended dominance, frontier, ICERs, NMB choices
    ce1_st = {"A": (0.0, 0.0), "B": (100.0, 1.0), "C": (300.0, 1.5),
              "D": (250.0, 3.0), "E": (600.0, 4.0), "F": (1000.0, 4.2)}
    inc1 = incremental_analysis(ce1_st, "A")
    st1 = inc1["strategies"]
    c100 = nmb_choice(ce1_st, 100.0, reference="A", frontier=inc1["frontier"])
    c500 = nmb_choice(ce1_st, 500.0, reference="A", frontier=inc1["frontier"])
    ok(inc1["frontier"] == ["A", "D", "E", "F"]
       and st1["C"]["status"] == "dominated" and st1["C"]["vs"] == "D"
       and st1["B"]["status"] == "extendedly_dominated" and st1["B"]["vs"] == ["A", "D"]
       and abs(st1["D"]["icer"] - 250.0 / 3.0) < 1e-9
       and abs(st1["E"]["icer"] - 350.0) < 1e-9
       and abs(st1["F"]["icer"] - 2000.0) < 1e-9
       and c100["chosen"] == "D" and abs(c100["nmb"]["D"] - 50.0) < 1e-9
       and c500["chosen"] == "E" and abs(c500["nmb"]["E"] - 1400.0) < 1e-9,
       f"CE1 dominance, extended dominance, frontier ICERs, and NMB choices match hand calculation ({inc1['frontier']})")

    # CE2: threshold price by Brent cross-checked against closed form + above_range guard
    def _eval_ce2(p: float) -> dict[str, tuple[float, float]]:
        return dict(ce1_st, E=(200.0 + 10.0 * p, 4.0))

    tp500 = threshold_price(_eval_ce2, "E", 500.0, 0.0, 100.0, [0.0, 25.0, 50.0, 75.0, 100.0], closed_form=55.0)
    tp200 = threshold_price(_eval_ce2, "E", 200.0, 0.0, 100.0, [0.0, 20.0, 40.0, 60.0, 100.0], closed_form=25.0)
    tp_abv = threshold_price(_eval_ce2, "E", 200.0, 0.0, 20.0, [0.0, 10.0, 20.0])
    ok(tp500["status"] == "threshold" and abs(tp500["value"] - 55.0) < 1e-4
       and tp500["bracket"][0] <= 55.0 <= tp500["bracket"][1]
       and tp200["status"] == "threshold" and abs(tp200["value"] - 25.0) < 1e-4
       and tp_abv["status"] == "above_range" and tp_abv["value"] is None,
       f"CE2 Brent threshold price matches closed form (55, 25) and never extrapolates outside range ({tp500['value']}, {tp200['value']}, {tp_abv['status']})")

    # CE3: five-case degenerate-ratio guard
    g_zero = evaluate_ratio_guard(10.0, 0.0)
    g_dom = evaluate_ratio_guard(10.0, -1.0)
    g_sw = evaluate_ratio_guard(-10.0, -1.0)
    g_eps = evaluate_ratio_guard(10.0, 1e-14)
    g_best = evaluate_ratio_guard(-10.0, 1.0)
    g_ne = evaluate_ratio_guard(10.0, 2.0)
    ok(g_zero == ("no_health_difference", None)
       and g_dom == ("dominated", None)
       and g_sw == ("less_health_lower_cost", None)
       and g_eps == ("no_health_difference", None)
       and g_best == ("dominant", None)
       and g_ne == ("icer", 5.0),
       f"CE3 degenerate-ratio guard emits numeric ICER only in north-east quadrant ({g_zero}, {g_dom}, {g_sw}, {g_eps}, {g_best}, {g_ne})")

    # CE7: Stinnett & Mullahy (1998) property test over 500 random strategy sets and lambda values
    rng = np.random.default_rng(1998)
    ce7_ok = True
    for _ in range(500):
        k = int(rng.integers(3, 9))
        st = {f"s{i}": (float(rng.uniform(0.0, 2000.0)), float(rng.uniform(0.0, 10.0))) for i in range(k)}
        lam = float(rng.uniform(1.0, 1000.0))
        try:
            nmb_choice(st, lam, reference="s0")
        except RuntimeError:
            ce7_ok = False
            break
    ok(ce7_ok, "CE7 NMB argmax equals frontier ICER choice across 500 random strategy sets and lambda values")

    # CE11: Murray (1994) continuous discounted YLL
    y30 = yll_discounted(30.0, 0.03)
    y0 = yll_discounted(30.0, 0.0)
    ok(abs(y30 - 19.78101) < 1e-3 and abs(y0 - 30.0) < 1e-12,
       f"CE11 Murray (1994) continuous discounted YLL: L=30 r=3% -> {y30:.3f}, r=0 -> {y0:.1f}")

    # CE12: discounting timing conventions (100/yr for 3 years at 3%)
    c_soy = 100.0 * discount_start_of_year(0.0, 3.0, 0.03, 0.0)
    c_unif = 300.0 * discount_uniform(0.0, 3.0, 0.03, 0.0)
    ok(abs(c_soy - 291.347) < 1e-3 and abs(c_unif - 287.083) < 1e-3,
       f"CE12 start-of-year ({c_soy:.3f}) and uniform-accrual ({c_unif:.3f}) discounting match hand values")

    # CE13: perspectives composition — societal equals health_system + household
    import tempfile
    from toolkit.spec import schema
    with tempfile.TemporaryDirectory() as d:
        raw = CEASPEC.toy_cea_spec(d, standalone=True)
        sp = schema.Spec(raw, d, os.path.join(d, "spec.yaml"))
        evs = {
            "none": {"cases": {"all": 1000.0}},
            "pkg_a": {"cases": {"all": 600.0}},
            "pkg_b": {"cases": {"all": 400.0}},
        }
        prog = {"none": {}, "pkg_a": {"cost_a": 100000.0}, "pkg_b": {"cost_b": 250000.0}}
        tot = compose_perspective_totals(sp, sp.units(), evs, prog)
        hs_a = tot["health_system"]["strategies_ce"]["pkg_a"][0]
        soc_a = tot["societal"]["strategies_ce"]["pkg_a"][0]
        hh_a = tot["societal"]["costs_by_payer"]["pkg_a"]["household"]
        ok(hh_a > 0.0 and abs(soc_a - (hs_a + hh_a)) < 1e-9,
           f"CE13 societal total ({soc_a:.2f}) equals health_system ({hs_a:.2f}) + household ({hh_a:.2f})")

    # CE4: Drummond et al. (4th ed., 2015, Ch. 4 Table 4.5) mutually exclusive programmes with SD & ED
    drum_st = {"A": (4147.0, 0.593), "B": (8363.0, 0.658), "C": (8907.0, 0.787), "D": (9078.0, 0.758)}
    inc4 = incremental_analysis(drum_st, "A")
    st4 = inc4["strategies"]
    ok(inc4["frontier"] == ["A", "C"]
       and st4["D"]["status"] == "dominated" and st4["D"]["vs"] == "C"
       and st4["B"]["status"] == "extendedly_dominated" and st4["B"]["vs"] == ["A", "C"]
       and abs(st4["C"]["icer"] - (8907.0 - 4147.0) / (0.787 - 0.593)) < 1e-6,
       f"CE4 Drummond et al. (2015, 4th ed., Table 4.5) frontier={inc4['frontier']}, C ICER={st4['C']['icer']:.2f}")

    # CE6: Gray et al. (2011, Ch. 2 Table 2.1) incremental table + probabilistic CEAC exercise
    gray_st = {"A": (0.0, 0.0), "B": (10000.0, 0.40), "C": (22000.0, 0.55), "D": (25000.0, 0.50), "E": (40000.0, 1.00)}
    inc6 = incremental_analysis(gray_st, "A")
    st6 = inc6["strategies"]
    rng6 = np.random.default_rng(2011)
    n6 = 4000
    gray_draws = {
        "A": (np.zeros(n6), np.zeros(n6)),
        "B": (rng6.normal(10000.0, 1000.0, n6), rng6.normal(0.40, 0.04, n6)),
        "E": (rng6.normal(40000.0, 3000.0, n6), rng6.normal(1.00, 0.08, n6)),
    }
    p6 = probabilistic_summary(gray_draws, "A", [{"id": "t35", "lambda": 35000.0}, {"id": "t80", "lambda": 80000.0}])
    ceac_sums6 = [sum(p6["ceac"]["share"][s][j] for s in gray_draws) for j in range(len(p6["ceac"]["lambda"]))]
    ok(inc6["frontier"] == ["A", "B", "E"]
       and st6["D"]["status"] == "dominated"
       and st6["C"]["status"] == "extendedly_dominated" and st6["C"]["vs"] == ["B", "E"]
       and abs(st6["B"]["icer"] - 25000.0) < 1e-6 and abs(st6["E"]["icer"] - 50000.0) < 1e-6
       and all(abs(x - 1.0) < 1e-9 for x in ceac_sums6)
       and p6["thresholds"]["t35"]["ceaf_chosen"] == "B" and p6["thresholds"]["t80"]["ceaf_chosen"] == "E",
       f"CE6 Gray et al. (2011, Table 2.1) frontier={inc6['frontier']}, CEAC sums to 1, CEAF switches B->E")

    # CE8: Fenwick et al. (2001) — CEAF picks highest expected NMB even when another strategy has higher CEAC
    n8 = 1000
    b_nmb_c = np.where(np.arange(n8) < 700, 90.0, 140.0)   # at lam=100, E=1 -> NMB(B)=+10 (70%) or -40 (30%), mean=-5
    dbs8 = {"A": (np.zeros(n8), np.zeros(n8)), "B": (b_nmb_c, np.ones(n8))}
    p8 = probabilistic_summary(dbs8, "A", [{"id": "t100", "lambda": 100.0}], ceac_grid=[100.0])
    ok(p8["ceac"]["share"]["B"][0] > 0.69 and p8["thresholds"]["t100"]["ceaf_chosen"] == "A"
       and abs(p8["thresholds"]["t100"]["p_cost_effective"] - 0.30) < 1e-9,
       f"CE8 Fenwick (2001): B has CEAC {p8['ceac']['share']['B'][0]:.2f} but CEAF picks A (p_ce={p8['thresholds']['t100']['p_cost_effective']:.2f})")

    # CE9: Analytic normal CEAC — ΔE ~ N(1, 0.5^2), ΔC ~ N(300, 200^2), lam=500 -> Φ(200 / sqrt(102500)) ≈ 0.7339
    rng9 = np.random.default_rng(9001)
    n9 = 20000
    de9 = rng9.normal(1.0, 0.5, n9)
    dc9 = rng9.normal(300.0, 200.0, n9)
    p9 = probabilistic_summary({"A": (np.zeros(n9), np.zeros(n9)), "B": (dc9, de9)}, "A",
                               [{"id": "t500", "lambda": 500.0}], ceac_grid=[500.0])
    z9 = (500.0 * 1.0 - 300.0) / math.sqrt(500.0 ** 2 * 0.25 + 200.0 ** 2)
    phi9 = 0.5 * (1.0 + math.erf(z9 / math.sqrt(2.0)))
    mc_se9 = math.sqrt(phi9 * (1.0 - phi9) / n9)
    got9 = p9["ceac"]["share"]["B"][0]
    ok(abs(got9 - phi9) < 4.0 * mc_se9,
       f"CE9 analytic normal CEAC at lam=500: got {got9:.4f}, exact {phi9:.4f} (4*SE={4*mc_se9:.4f})")

    # CE10: Unit normal loss EVPI — ΔNMB ~ N(10, 20^2) -> EVPI = σ φ(μ/σ) + μ Φ(μ/σ) - max(0, μ) ≈ 3.9559
    rng10 = np.random.default_rng(10001)
    n10 = 20000
    dnmb10 = rng10.normal(10.0, 20.0, n10)
    # Set lam=1, E=dnmb10, C=0 so NMB(B) - NMB(A) = dnmb10
    p10 = probabilistic_summary({"A": (np.zeros(n10), np.zeros(n10)), "B": (np.zeros(n10), dnmb10)}, "A",
                                [{"id": "t1", "lambda": 1.0}], ceac_grid=[1.0])
    mu10, sig10 = 10.0, 20.0
    r10 = mu10 / sig10
    exact_evpi10 = sig10 * (math.exp(-0.5 * r10 * r10) / math.sqrt(2.0 * math.pi)) + mu10 * (
        0.5 * (1.0 + math.erf(r10 / math.sqrt(2.0)))) - max(0.0, mu10)
    got10 = p10["thresholds"]["t1"]["evpi"]
    se10 = p10["thresholds"]["t1"]["evpi_se"]
    ok(abs(got10 - exact_evpi10) < 4.0 * max(se10, 0.05),
       f"CE10 unit normal loss EVPI: got {got10:.3f} (SE={se10:.3f}), exact {exact_evpi10:.3f}")

    # CE15: Collector reads uncertainty.run's exact draws without extra evaluations; uncertainty.yaml byte-identical
    import copy
    from toolkit.analysis import artifacts as ART, claims as CL, core as CORE, model as MOD, uncertainty as UQ
    with tempfile.TemporaryDirectory() as d15:
        raw_base = CEASPEC.toy_cea_spec(d15, standalone=False)
        raw_base["uncertainty"] = {
            "draws": 15, "seed": 77,
            "sources": [{"kind": "engine_parameters"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy test"},
                {"kind": "costs", "reason": "negotiated price grid"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"kind": "health_weights", "reason": "held fixed in CE15 parity check"},
            ],
        }
        raw_no_cea = copy.deepcopy(raw_base)
        raw_no_cea.pop("cost_effectiveness", None)
        raw_no_cea["uncertainty"]["excluded"] = [
            x for x in raw_no_cea["uncertainty"]["excluded"] if x.get("kind") != "health_weights"
        ]
        sp_no = schema.Spec(raw_no_cea, d15, os.path.join(d15, "spec_no.yaml"))
        sp_ce = schema.Spec(raw_base, d15, os.path.join(d15, "spec_ce.yaml"))
        m_no = MOD.DirectModel(sp_no)
        m_ce = MOD.DirectModel(sp_ce)
        A_no = CORE.Analysis(sp_no, m_no)
        A_ce = CORE.Analysis(sp_ce, m_ce)
        z_no = {i: None for i in A_no.ids}
        out_no, ben_no, cost_no = A_no.evaluate(A_no.theta0, z_no)
        plan_no = A_no.solve(ben_no, cost_no)["choice"]
        u_no = UQ.run(A_no, plan_no, "total_averted", draws=15, seed=77)
        z_ce = {i: None for i in A_ce.ids}
        out_ce, ben_ce, cost_ce = A_ce.evaluate(A_ce.theta0, z_ce)
        plan_ce = A_ce.solve(ben_ce, cost_ce)["choice"]
        ccol15 = Collector(A_ce)
        u_ce = UQ.run(A_ce, plan_ce, "total_averted", draws=15, seed=77, on_draw=ccol15.add)
        # Note: draw_plan/excludes lists `health_weights` only when CEA section is present; compare draws & quantiles
        u_no_cmp = {k: v for k, v in u_no["data"].items() if k not in ("excludes", "label", "interval", "draw_plan")}
        u_ce_cmp = {k: v for k, v in u_ce["data"].items() if k not in ("excludes", "label", "interval", "draw_plan")}
        y_no = yaml.safe_dump(ART.plain(u_no_cmp), sort_keys=False)
        y_ce = yaml.safe_dump(ART.plain(u_ce_cmp), sort_keys=False)
        cea_doc15 = run_cea(A_ce, out_ce, cost_ce, collector=ccol15, uq_level=0.95)
        st15 = ART.Store(d15, "sha", True, {"name": "toy"})
        rel15 = st15.write("cost_effectiveness", cea_doc15, PRODUCER, [])
        cl15 = claims(CL._c, rel15, cea_doc15, sp_ce, uq_interval=u_ce["data"]["interval"])
        rl15 = results_lines(cea_doc15, sp_ce)
        os.makedirs(os.path.join(d15, "models"), exist_ok=True)
        with open(os.path.join(d15, "models", "claims_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump({"producer": PRODUCER, "produced_by": "harness", "claims": cl15}, f, sort_keys=False)
        B15, R15 = CL._scripts()
        bdoc15, berrs15 = B15.write(d15)
        loaded15 = R15.load_claims(os.path.join(d15, "models", "claims_ledger.yaml"))
        _, unres15 = R15.render_text("\n".join(rl15), loaded15)
        # Also verify health_weights stream draws hw:cases without altering engine_parameters draws
        raw_hw = copy.deepcopy(raw_base)
        raw_hw["uncertainty"]["sources"].append({"kind": "health_weights"})
        raw_hw["uncertainty"]["excluded"] = [
            x for x in raw_hw["uncertainty"]["excluded"] if x.get("kind") != "health_weights"
        ]
        sp_hw = schema.Spec(raw_hw, d15, os.path.join(d15, "spec_hw.yaml"))
        A_hw = CORE.Analysis(sp_hw, MOD.DirectModel(sp_hw))
        out_hw, ben_hw, cost_hw = A_hw.evaluate(A_hw.theta0, {i: None for i in A_hw.ids})
        plan_hw = A_hw.solve(ben_hw, cost_hw)["choice"]
        ccol_hw = Collector(A_hw)
        u_hw = UQ.run(A_hw, plan_hw, "total_averted", draws=15, seed=77, on_draw=ccol_hw.add)
        ok(y_no == y_ce and ccol15.n_draws == 15 and m_ce.runs == m_no.runs
           and u_hw["data"]["fixed_plan"] == u_no["data"]["fixed_plan"]
           and "hw:cases" in (u_hw["report"].get("parameter_samples") or {})
           and cea_doc15["perspectives"]["health_system"]["uncertainty"]["draws"] == 15
           and cea_doc15["perspectives"]["health_system"]["uncertainty"]["status"] == "indicative"
           and not berrs15 and not (bdoc15 or {}).get("unresolved") and not unres15,
           f"CE15 uncertainty draws identical with/without CEA & with health_weights stream (runs={m_ce.runs}), collector reads exact 15 draws, claims+results render ({len(loaded15)} claims, unres={unres15})")

    # CE_SW1: switching-value bisection brackets a true flip on real evaluations and detects no-flip
    def _sw_eval(x: float) -> dict[str, tuple[float, float]]:
        return {"A": (0.0, 0.0), "B": (100.0, float(x))}

    sw_flip = find_switching_bracket(_sw_eval, 0.0, 2.0, 100.0, reference="A", max_evals=12, bracket_rel=0.01)
    sw_none = find_switching_bracket(_sw_eval, 0.0, 0.5, 100.0, reference="A")
    ok(sw_flip["verdict"] == "flips" and sw_flip["flip_lo"] <= 1.0 <= sw_flip["flip_hi"]
       and (sw_flip["flip_hi"] - sw_flip["flip_lo"]) <= 0.02 + 1e-9
       and sw_none["verdict"] == "no_flip_in_range" and sw_none["flips_at"] is None,
       f"CE_SW1 switching bisection brackets flip at 1.0 ({sw_flip['flips_at']}) and reports no_flip_in_range")

    # CE14: allocation add-on (§9) on four units, three packages, binding budget
    with tempfile.TemporaryDirectory() as d14:
        raw14 = CEASPEC.toy_cea_spec(d14, standalone=False)
        with open(os.path.join(d14, "units.csv"), "w", encoding="utf-8") as f:
            f.write("id,pop,x\nu1,10000,-0.5\nu2,10000,0.0\nu3,10000,0.5\nu4,10000,1.0\n")
        raw14["constraints"] = {"envelope_usd": 350000.0}  # binds: all pkg_b would cost 1,000,000
        raw14["cost_effectiveness"]["thresholds"] = [{"id": "t_hi", "usd_per_unit": 500000.0, "source": "test"}]
        sp14 = schema.Spec(raw14, d14, os.path.join(d14, "spec14.yaml"))
        A14 = CORE.Analysis(sp14, MOD.DirectModel(sp14))
        out14, ben14, cost14 = A14.evaluate(A14.theta0, {i: None for i in A14.ids})
        plan14 = A14.solve(ben14, cost14)["choice"]
        addon14 = allocation_addon(A14, out14, cost14, plan14)
        ne_choice = addon14["no_envelope"]["t_hi"]["choice"]
        unit_argmax = {u: addon14["per_unit"][u]["chosen_by_threshold"]["t_hi"] for u in A14.ids}
        ok(len(addon14["per_unit"]) == 4 and ne_choice == unit_argmax
           and addon14["plan_vs_reference"]["delta_health"] > 0.0
           and "budget_dual" in addon14["implied_price_note"],
           f"CE14 allocation add-on: 4 per-unit frontiers, no-envelope ILP == per-unit NMB argmax ({ne_choice}), plan vs ref delta_E={addon14['plan_vs_reference']['delta_health']:.2f}")

    # CE_STANDALONE_E2E: standalone deliverable.kind: cost_effectiveness runs through api.pipeline_steps,
    # toolkit/analysis/run.py, contract.gate_findings (0 findings), and api.headline cleanly.
    from toolkit.analysis import api as API, contract as CT, run as ARUN
    with tempfile.TemporaryDirectory() as d_st:
        raw_st = CEASPEC.toy_cea_spec(d_st, standalone=True)
        raw_st["uncertainty"] = {
            "draws": 8, "seed": 11,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy standalone test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"parameter": "synergy", "reason": "toy standalone test"},
            ],
        }
        raw_st["analysis"]["decision_tests"] = [
            {"id": "dt_eff_a", "type": "parameter_value", "parameter": "eff_a", "values": [0.1, 0.9],
             "text": "Does varying eff_a change the optimal strategy?"},
        ]
        sp_path = os.path.join(d_st, "decision_spec.yaml")
        with open(sp_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(raw_st, f, sort_keys=False)
        steps_st = API.pipeline_steps(sp_path, d_st)
        r_st = ARUN.run(d_st, "decision_spec.yaml", draws=8, unsigned=True, log=lambda *_: None)
        gf_st = [f for f in CT.gate_findings(d_st) if f.get("kind") != "analysis_contract_unsigned"]
        hl_st = API.headline(d_st)
        ok(steps_st and steps_st[0]["outputs"] == ["analysis/manifest.json", "results.md"]
           and "cost_effectiveness" in r_st and not gf_st
           and os.path.isfile(os.path.join(d_st, "results.md"))
           and os.path.isfile(os.path.join(d_st, "models", "decision_tests", "dt_eff_a.yaml"))
           and hl_st.get("cea_chosen") in ("none", "pkg_a", "pkg_b"),
           f"CE_STANDALONE_E2E standalone CEA runs end-to-end through api/run/contract with 0 findings "
           f"(outs={steps_st[0]['outputs']}, gf={gf_st}, hl={hl_st})")

    # CE_SURF1: 2D bivariate price_surfaces + multi-stratum standalone CEA end-to-end (CSV, claims, figure, 0 contract findings)
    with tempfile.TemporaryDirectory() as d_sf:
        raw_sf = CEASPEC.toy_cea_spec(d_sf, standalone=True)
        with open(os.path.join(d_sf, "units.csv"), "w", encoding="utf-8") as f:
            f.write("id,pop,x\nstratum_lo,10000,0.0\nstratum_hi,10000,1.0\n")
        raw_sf["cost_effectiveness"]["prices"].append({
            "id": "price_a", "cost_item": "cost_a", "role": "unknown",
            "range": [5.0, 200.0], "grid": [5.0, 40.0, 100.0, 200.0],
        })
        raw_sf["cost_effectiveness"]["prices"][0]["range"] = [10.0, 500.0]
        raw_sf["cost_effectiveness"]["prices"][0]["grid"] = [10.0, 100.0, 250.0, 500.0]
        raw_sf["cost_effectiveness"]["price_surfaces"] = [
            {"id": "a_vs_b", "x_price": "price_a", "y_price": "p_b"},
        ]
        raw_sf["uncertainty"] = {
            "draws": 6, "seed": 13,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy surface test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"parameter": "synergy", "reason": "toy surface test"},
            ],
        }
        sp_sf_path = os.path.join(d_sf, "decision_spec.yaml")
        with open(sp_sf_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(raw_sf, f, sort_keys=False)
        r_sf = ARUN.run(d_sf, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
        gf_sf = [f for f in CT.gate_findings(d_sf) if f.get("kind") != "analysis_contract_unsigned"]
        cea_sf = r_sf["cost_effectiveness"]
        sf_hs = cea_sf["perspectives"]["health_system"].get("price_surfaces", {}).get("a_vs_b")
        ok(isinstance(sf_hs, dict) and len(sf_hs["x_grid"]) == 4 and len(sf_hs["y_grid"]) == 4
           and os.path.isfile(os.path.join(d_sf, "analysis", "cea_price_surfaces.csv"))
           and os.path.isfile(os.path.join(d_sf, "figures", "price_surface.png"))
           and isinstance(cea_sf.get("per_unit"), dict) and set(cea_sf["per_unit"]) == {"stratum_lo", "stratum_hi"}
           and not gf_sf,
           f"CE_SURF1 2D bivariate price surface + multi-stratum standalone CEA + figure pass with 0 findings "
           f"(gf={gf_sf}, units={sorted((cea_sf.get('per_unit') or {}).keys())})")
        # CE16: 1-way price threshold skips unaffected strategy (none) and keeps per-threshold cells & target strategy
        pr_hs = cea_sf["perspectives"]["health_system"]["prices"]["p_b"]
        th_keys = list(pr_hs["threshold"].keys())
        ok(pr_hs["strategy"] == "pkg_b" and pr_hs["strategy"] != "none"
           and all(pr_hs["threshold"][k].get("strategy") == "pkg_b"
                   and isinstance(pr_hs["threshold"][k].get("cells"), list)
                   for k in th_keys),
           f"CE16 1-way price target skips unaffected ref and preserves per-threshold cells ({pr_hs['strategy']})")
        md_sf = open(os.path.join(d_sf, "results.md"), encoding="utf-8").read()
        ok("Cost (det.)" in md_sf and "PSA median, 95% UI" in md_sf and "Target strategy" in md_sf,
           "CE16b results.md labels deterministic vs PSA-median columns and price target strategy explicitly")

    # CE17: standalone CEA with validation.burden writes analysis/burden_validation.yaml with 0 contract findings
    from toolkit.analysis import burden as BV_T
    with tempfile.TemporaryDirectory() as d_bv:
        raw_bv = CEASPEC.toy_cea_spec(d_bv, standalone=True)
        with open(os.path.join(d_bv, "units.csv"), "w", encoding="utf-8") as f:
            f.write("id,region,pop,x\nu1,r0,10000,0.0\n")
        raw_bv["decision_units"]["region"] = "region"
        raw_bv["validation"] = {"burden": {"csv": "refs.csv"}}
        with open(os.path.join(d_bv, "refs.csv"), "w", encoding="utf-8") as f:
            f.write(",".join(BV_T.COLUMNS) + "\n")
            f.write("R1,r0,,cases,count,,2025,5000,3000,7000,estimated,synthetic ref,ratio,0.2,5.0,EXT-REF-1,\n")
        raw_bv["uncertainty"] = {
            "draws": 6, "seed": 19,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy burden test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"parameter": "synergy", "reason": "toy burden test"},
            ],
        }
        with open(os.path.join(d_bv, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw_bv, f, sort_keys=False)
        r_bv = ARUN.run(d_bv, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
        gf_bv = [f for f in CT.gate_findings(d_bv) if f.get("kind") != "analysis_contract_unsigned"]
        ok(os.path.isfile(os.path.join(d_bv, "analysis", "burden_validation.yaml"))
           and isinstance(r_bv.get("burden_validation"), dict)
           and not gf_bv,
           f"CE17 standalone CEA runs validation.burden and passes contract with 0 findings (gf={gf_bv})")

    # CE18 (PR 4): conditional active-strategy ranking in decision tests when reference wins unconditionally,
    # plus per-strategy `threshold_vs_ref`, `pairwise_thresholds`, and disaggregated `outcome_tables` claims.
    with tempfile.TemporaryDirectory() as d_pr4:
        raw_p4 = CEASPEC.toy_cea_spec(d_pr4, standalone=True)
        # Set high programme costs + low WTP so reference ("none") wins unconditionally across all eff_a values,
        # while active ranking between pkg_a and pkg_b flips between eff_a=0.05 and eff_a=0.95!
        for it in raw_p4["options"]["cost_items"]:
            it["value"] = 500.0
        raw_p4["cost_effectiveness"]["thresholds"] = [{"id": "low_wtp", "usd_per_unit": 50.0, "source": "test"}]
        raw_p4["cost_effectiveness"]["prices"][0]["range"] = [1.0, 500.0]
        raw_p4["cost_effectiveness"]["prices"][0]["grid"] = [1.0, 50.0, 200.0, 500.0]
        raw_p4["analysis"]["decision_tests"] = [
            {"id": "dt_rank_shift", "type": "parameter_value", "parameter": "eff_a", "values": [0.05, 0.95],
             "text": "Does varying eff_a flip the conditional ranking among active strategies?"},
        ]
        raw_p4["uncertainty"] = {
            "draws": 6, "seed": 23,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy pr4 test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"parameter": "synergy", "reason": "toy pr4 test"},
            ],
        }
        with open(os.path.join(d_pr4, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw_p4, f, sort_keys=False)
        r_p4 = ARUN.run(d_pr4, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
        gf_p4 = [f for f in CT.gate_findings(d_pr4) if f.get("kind") != "analysis_contract_unsigned"]
        dt_doc = yaml.safe_load(open(os.path.join(d_pr4, "models", "decision_tests", "dt_rank_shift.yaml"), encoding="utf-8"))
        cea_p4 = r_p4["cost_effectiveness"]
        pr_p4 = cea_p4["perspectives"]["health_system"]["prices"]["p_b"]
        ot_p4 = cea_p4.get("outcome_tables") or {}
        md_p4 = open(os.path.join(d_pr4, "results.md"), encoding="utf-8").read()
        ok(dt_doc["decision_changes"] is False and dt_doc["active_ranking_changes"] is True
           and bool(dt_doc.get("policy_note"))
           and dt_doc["results"][0]["active_top_by_threshold"]["low_wtp"] != dt_doc["results"][1]["active_top_by_threshold"]["low_wtp"]
           and "nmb_vs_ref_by_threshold" in dt_doc["results"][0]
           and "pkg_b" in (pr_p4.get("threshold_vs_ref") or {})
           and bool(pr_p4.get("pairwise_thresholds"))
           and "cases" in (ot_p4.get("by_strategy") or {})
           and "averted_vs_ref_psa" in ot_p4["by_strategy"]["cases"]["pkg_a"]
           and "### Disaggregated outcomes by strategy" in md_p4
           and not gf_p4,
           f"CE18 conditional active ranking flips despite NO_CHANGE, threshold_vs_ref/pairwise, outcome_tables+claims pass 0 findings "
           f"(dt_ch={dt_doc['decision_changes']}, act_ch={dt_doc['active_ranking_changes']}, gf={gf_p4})")

    # CE19 (PR 16): full per-strategy fiscal budget impact even when reference wins, cost_saving (lambda=0)
    # threshold on single-active-arm spec, per-stratum NMB + targeting summary, and deliverables.yaml audit.
    with tempfile.TemporaryDirectory() as d_p16:
        from toolkit.spec import deliverables as DELIV
        raw_p16 = CEASPEC.toy_cea_spec(d_p16, standalone=True)
        with open(os.path.join(d_p16, "units.csv"), "w", encoding="utf-8") as f:
            f.write("id,pop,x\nstratum_lo,10000,0.0\nstratum_hi,10000,1.0\n")
        # Keep only reference + 1 active arm ("pkg_b") at high price so reference wins at base price,
        # while cost_saving (lambda=0) threshold still solves on single-active-arm spec.
        raw_p16["options"]["packages"] = {"none": [], "pkg_b": ["b"]}
        raw_p16["cost_effectiveness"]["strategies"] = ["none", "pkg_b"]
        b_items = [it for it in raw_p16["options"]["cost_items"] if it["component"] == "b"]
        b_iid = str(b_items[0]["id"])
        b_items[0]["value"] = 500.0
        raw_p16["options"]["cost_items"] = b_items
        raw_p16["cost_effectiveness"]["payers"] = {b_iid: "health_system"}
        raw_p16["cost_effectiveness"]["thresholds"] = [{"id": "low_wtp", "usd_per_unit": 20.0, "source": "test"}]
        raw_p16["cost_effectiveness"]["prices"] = [{
            "id": "p_b", "cost_item": b_iid, "strategy": "pkg_b", "role": "negotiated",
            "range": [0.0, 500.0], "grid": [0.0, 50.0, 200.0, 500.0],
        }]
        raw_p16["uncertainty"] = {
            "draws": 6, "seed": 29,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy pr16 test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"parameter": "synergy", "reason": "toy pr16 test"},
            ],
        }
        with open(os.path.join(d_p16, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw_p16, f, sort_keys=False)
        deliv_p16 = {
            "deliverables": [
                {"id": "d_arm", "kind": "standalone_arm", "description": "Package B vs none", "spec_ref": "options.packages.pkg_b"},
                {"id": "d_bi", "kind": "budget_impact", "description": "Fiscal budget impact", "spec_ref": "cost_effectiveness"},
                {"id": "d_cs", "kind": "cost_saving_price", "description": "Cost-saving price for B", "spec_ref": "cost_effectiveness.prices[id=p_b]"},
                {"id": "d_sub", "kind": "subgroup_targeting", "description": "Per-stratum NMB targeting", "spec_ref": "options.packages.pkg_b"},
            ]
        }
        with open(os.path.join(d_p16, "deliverables.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(deliv_p16, f, sort_keys=False)
        r_p16 = ARUN.run(d_p16, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
        gf_p16 = [f for f in CT.gate_findings(d_p16) if f.get("kind") != "analysis_contract_unsigned"]
        cea_16 = r_p16["cost_effectiveness"]
        hs_16 = cea_16["perspectives"]["health_system"]
        bi_16 = hs_16["budget_impact"]
        cs_16 = hs_16["prices"]["p_b"]["threshold_vs_ref"]["pkg_b"].get("cost_saving") or {}
        md_16 = open(os.path.join(d_p16, "results.md"), encoding="utf-8").read()
        aud_16 = DELIV.audit_deliverables(d_p16, write=True)
        ok(
            bi_16["chosen"] == "none"
            and bi_16["by_strategy"]["pkg_b"]["gross_program_total"] > 0.0
            and bi_16["by_strategy"]["pkg_b"]["net_total_vs_ref"] != 0.0
            and bi_16["horizon_years"] > 0.0
            and cs_16.get("status") in ("threshold", "above_range", "below_range", "multiple_thresholds")
            and "#### Fiscal budget impact vs reference" in md_16
            and "cost_saving" in md_16
            and "per_unit_targeting" in cea_16
            and all("nmb_by_threshold" in u for u in (cea_16.get("per_unit") or {}).values())
            and aud_16["status"] == "complete"
            and aud_16["counts"]["delivered"] == 4
            and not gf_p16,
            f"CE19 per-strategy fiscal BI (even when ref wins), 1-arm cost_saving price, per_unit_targeting+NMB, "
            f"deliverables audit complete & 0 contract findings (bi_chosen={bi_16['chosen']}, cs={cs_16.get('status')}, "
            f"aud={aud_16['counts']}, gf={gf_p16})",
        )

        # CE20 (PR 17 #1 & #5):
        # (a) allocation_addon handles subset cost_effectiveness.strategies when plan[i] selects an extra A.pk package.
        # (b) DirectModel + summarize_diagnostics_point + DiagnosticCollector emit per-package point+PSA diagnostics & md.
        with tempfile.TemporaryDirectory() as d20:
            raw20 = CEASPEC.toy_cea_spec(d20, standalone=False)
            raw20["cost_effectiveness"]["strategies"] = ["none", "pkg_a"]
            raw20["analysis"]["diagnostics"] = {"base_prev": {"metric": "prev", "window": "decision"}}
            sp20 = schema.Spec(raw20, d20, os.path.join(d20, "decision_spec.yaml"))
            m20 = MOD.DirectModel(sp20)
            A20 = CORE.Analysis(sp20, m20)
            z20 = {i: None for i in A20.ids}
            out20, _ben20, cost20 = A20.evaluate(A20.theta0, z20)
            plan20 = {i: "pkg_b" for i in A20.ids}
            addon20 = allocation_addon(A20, out20, cost20, plan20)
            dspec20 = raw20["analysis"]["diagnostics"]
            dpt20 = CL.summarize_diagnostics_point(dspec20, out20, A20.ids, A20.pk, A20.comp)
            dcol20 = CL.DiagnosticCollector(dspec20.keys(), A20.ids, A20.pk, A20.comp)
            dcol20.add(out20)
            dcol20.add(out20)
            dpsa20 = dcol20.summarize(0.95)
            dcl20 = CL.diagnostic_claims(CL._c, "analysis/point.yaml", "data.diagnostics", "analysis/uncertainty.yaml",
                                         dpt20, dpsa20, A20.comp)
            dmd20 = "\n".join(CL.diagnostics_results_lines(dpt20, dpsa20, A20.comp))
            no_env_pkgs20 = {
                pkg for ne_d in (addon20.get("no_envelope") or {}).values()
                for pkg in (ne_d.get("packages") or {})
            }
            ok(
                "pkg_b" in addon20["by_package"]
                and "pkg_b" not in no_env_pkgs20
                and isinstance(addon20["plan_vs_reference"]["cost"], float)
                and set(dpt20["base_prev"]["by_package"]) == set(A20.pk)
                and set(dpsa20["base_prev"]["by_package"]) == set(A20.pk)
                and any(c["id"] == "diag.base_prev.pkg_b.median" for c in dcl20)
                and any(c["id"] == "diag.base_prev.pkg_b.psa_median" for c in dcl20)
                and "## Engine diagnostics (declared in analysis.diagnostics)" in dmd20
                and "[CLAIM:diag.base_prev.pkg_b.median]" in dmd20
                and "[CLAIM:diag.base_prev.pkg_b.psa_median]" in dmd20,
                f"CE20 allocation_addon supports subset strategies while keeping no_envelope scoped to ce.strategies, "
                f"and DirectModel diagnostics emit claim-backed point+PSA+md "
                f"(addon_pkgs={sorted(addon20['by_package'])}, no_env={sorted(no_env_pkgs20)})",
            )

        # CE21 (PR 18): standalone CEA with calibration.method == "posterior" writes draw_provenance into
        # analysis/uncertainty.yaml so contract.gate_findings emits ZERO analysis_contract_uncovered_parameter.
        with tempfile.TemporaryDirectory() as d21:
            raw21 = CEASPEC.toy_cea_spec(d21, standalone=True)
            cal_csv = os.path.join(d21, "cal_targets.csv")
            with open(cal_csv, "w", encoding="utf-8") as cf21:
                cf21.write("unit,start,stop,package,observed,exposure\n")
                for urow in schema.Spec(raw21, d21, os.path.join(d21, "decision_spec.yaml")).units():
                    cf21.write(f"{urow['id']},2026,2027,none,746,1000\n")
            raw21["decision_units"].pop("engine_attributes", None)
            raw21["calibration"] = {
                "method": "posterior",
                "attribute": "x",
                "range": [0.05, 0.95],
                "scale": "linear",
                "parameters": [],
                "observation": {"model": "poisson"},
                "priors": {"x": {"dist": "uniform", "range": [0.05, 0.95], "source": "toy"}},
                "targets": {"csv": "cal_targets.csv", "outcome": "cases", "unit": "unit", "start": "start",
                            "stop": "stop", "package": "package", "observed": "observed", "exposure": "exposure"},
            }
            raw21["uncertainty"]["sources"] = [{"kind": "calibration"}, {"kind": "health_weights"}]
            raw21["uncertainty"]["excluded"] = [
                {"kind": "engine_parameters", "reason": "held at point values in CE21"},
                {"parameter": "synergy", "reason": "toy test"},
                {"kind": "costs", "reason": "negotiated price grid"},
                {"kind": "emulator", "reason": "direct evaluation"},
            ]
            with open(os.path.join(d21, "decision_spec.yaml"), "w", encoding="utf-8") as sf21:
                yaml.safe_dump(raw21, sf21, sort_keys=False)
            r21 = ARUN.run(d21, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
            cal21_sid = ((r21["calibration"].get("sample") or {}).get("sample_id"))
            unc21_prov = r21["uncertainty"].get("draw_provenance") or {}
            gf21 = [f for f in CT.gate_findings(d21) if f.get("kind") != "analysis_contract_unsigned"]
            ok(
                bool(cal21_sid)
                and unc21_prov.get("sample_id") == cal21_sid
                and len(unc21_prov.get("applied") or []) == 6
                and not any(f.get("kind") == "analysis_contract_uncovered_parameter" for f in gf21),
                f"CE21 standalone CEA posterior writes draw_provenance matching calibration sample_id and clears contract gate "
                f"(sid={str(cal21_sid)[:10]}, prov_sid={str(unc21_prov.get('sample_id'))[:10]}, gf={[f.get('kind') for f in gf21]})",
            )

        # CE22 (PR 19): standalone CEA decision_tests satisfy departure_verdicts contract (effective departure -> 0 findings,
        # cost-only departure -> departure_test_ineffective), AND CEA outcomes omitted from outcomes_reported are still
        # extracted into consequence_costs (while truly missing outcomes fail closed with ValueError).
        with tempfile.TemporaryDirectory() as d22:
            raw22 = CEASPEC.toy_cea_spec(d22, standalone=True)
            # Remove "cases" from outcomes_reported while keeping it in health_measure.events & consequence_costs
            # (with primary objective.outcome = "dalys" so "cases" is ONLY referenced by cost_effectiveness!)
            raw22["objective"]["outcome"] = "dalys"
            raw22["outcomes_reported"] = ["dalys"]
            raw22["engine_departures"] = [
                {"engine": "toy", "component": "a", "reason": "parity check", "decision_test": "dt_eff_a"},
            ]
            raw22["analysis"]["decision_tests"] = [
                {"id": "dt_eff_a", "type": "parameter_value", "parameter": "eff_a", "values": [0.1, 0.9],
                 "text": "Departure check varying eff_a"},
                {"id": "dt_cost_only", "type": "cost_items", "multipliers": {"cost_a": 2.0},
                 "text": "Cost-only perturbation cannot carry clinical departure"},
            ]
            with open(os.path.join(d22, "decision_spec.yaml"), "w", encoding="utf-8") as sf22:
                yaml.safe_dump(raw22, sf22, sort_keys=False)
            sp22 = schema.load(os.path.join(d22, "decision_spec.yaml"))
            r22 = ARUN.run(d22, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
            dt_rec22 = yaml.safe_load(open(os.path.join(d22, "models", "decision_tests", "dt_eff_a.yaml"), encoding="utf-8"))
            dt_cost22 = yaml.safe_load(open(os.path.join(d22, "models", "decision_tests", "dt_cost_only.yaml"), encoding="utf-8"))
            hs22 = r22["cost_effectiveness"]["perspectives"]["health_system"]["strategies"]
            # "none" has zero programme cost items, so positive total cost proves unrepeated "cases" consequence cost was extracted!
            conseq_nonzero = float((hs22.get("none") or {}).get("cost", 0.0)) > 0.0
            from toolkit.analysis import decision_tests as _DT22
            tgt22 = {"a": {"components": ["a"], "estimand": "main"}}
            v_ok22 = _DT22.departure_verdicts(
                [{"engine": "toy", "component": "a", "decision_test": "dt_eff_a"}],
                tgt22,
                {str(dt_rec22.get("test_id")): dt_rec22},
            )
            # Negative check: pointing departure to cost-only test must still fail closed (effective=False)
            v_bad22 = _DT22.departure_verdicts(
                [{"engine": "toy", "component": "a", "decision_test": "dt_cost_only"}],
                tgt22,
                {str(dt_cost22.get("test_id")): dt_cost22},
            )
            # Fail-closed check: missing needed_outcome raises ValueError instead of silent 0.0
            from toolkit.analysis import core as _ACORE
            A22 = _ACORE.Analysis(sp22, d22)
            out22_missing = {i: {"y": {k: {"dalys": 1.0} for k in A22.pk}, "y_group": {},
                                 "cost": {k: {"doses_a": 1.0, "doses_b": 1.0} for k in A22.pk}} for i in A22.ids}
            raised_missing = False
            try:
                extract_events_and_prog_costs(A22, out22_missing)
            except ValueError:
                raised_missing = True
            ok(
                "cases" in sp22.outcomes()
                and conseq_nonzero
                and dt_rec22.get("status") == "run"
                and isinstance(dt_rec22.get("benefit_change_by_package"), dict)
                and bool(v_ok22) and v_ok22[0]["effective"] is True
                and bool(v_bad22) and v_bad22[0]["effective"] is False
                and raised_missing,
                f"CE22 standalone CEA departure contract parity + unrepeated CEA outcomes + fail-closed missing outcome "
                f"(outcomes={sp22.outcomes()}, conseq={conseq_nonzero}, v_ok={v_ok22}, v_bad={v_bad22}, raised={raised_missing})",
            )

        # CE23 (PR 20): multi-horizon reporting_horizons + auto 2D price_surfaces + standalone budget_envelopes
        with tempfile.TemporaryDirectory() as d23:
            raw23 = CEASPEC.toy_cea_spec(d23, standalone=True)
            raw23["horizon"] = {"start": 2026.0, "stop": 2036.0}
            raw23["objective"]["horizon"] = [2026.0, 2036.0]
            raw23["cost_effectiveness"]["time_horizon"] = {"start": 2026.0, "stop": 2036.0, "deaths": "window"}
            # Add second price item WITHOUT explicit price_surfaces -> auto 2D surface!
            raw23["cost_effectiveness"]["prices"].append({
                "id": "p_a", "cost_item": "cost_a", "role": "unknown",
                "range": [5.0, 100.0], "grid": [5.0, 25.0, 100.0],
            })
            raw23["cost_effectiveness"].pop("price_surfaces", None)
            raw23["cost_effectiveness"]["reporting_horizons"] = [
                {"id": "fiscal_2yr", "start": 2026.0, "stop": 2028.0, "deaths": "window", "include_prices": True},
            ]
            raw23["cost_effectiveness"]["budget_envelopes"] = {
                "basis": "gross_program",
                "period": "annual",
                "horizon_id": "fiscal_2yr",
                "envelopes": [{"id": "tight_10k", "usd": 10000.0}, {"id": "wide_5m", "usd": 5000000.0}],
            }
            yaml.safe_dump(raw23, open(os.path.join(d23, "decision_spec.yaml"), "w"), sort_keys=False)
            sp23 = schema.load(os.path.join(d23, "decision_spec.yaml"))
            errs23 = schema.validate(sp23)
            r23 = ARUN.run(d23, "decision_spec.yaml", draws=4, unsigned=True, log=lambda *_: None)
            ce23 = r23["cost_effectiveness"]
            hs23 = ce23["perspectives"]["health_system"]
            has_auto_sf = bool(hs23.get("price_surfaces")) and os.path.isfile(os.path.join(d23, "analysis", "cea_price_surfaces.csv"))
            has_hz23 = "fiscal_2yr" in (ce23.get("horizons") or {})
            be23 = ce23.get("budget_envelopes") or {}
            tight_a = (((be23.get("envelopes") or {}).get("tight_10k") or {}).get("strategies") or {}).get("pkg_a") or {}
            wide_a = (((be23.get("envelopes") or {}).get("wide_5m") or {}).get("strategies") or {}).get("pkg_a") or {}
            res_md23 = open(os.path.join(d23, "results.md"), encoding="utf-8").read()
            ok(
                errs23 == [] and has_auto_sf and has_hz23
                and wide_a.get("fits_envelope") is True
                and isinstance(tight_a.get("scale"), float) and 0.0 <= tight_a["scale"] <= 1.0
                and "Multi-horizon CEA & fiscal comparison" in res_md23
                and "Budget-constrained strategy comparison" in res_md23,
                f"CE23 multi-horizon + auto 2D price_surfaces + budget_envelopes E2E (errs={errs23}, auto_sf={has_auto_sf}, hz={has_hz23}, tight_a={tight_a})",
            )

        # CE23b (PR 20.1): priced cost item shared by reference strategy (ref = pkg_a) does NOT pick ref as
        # target_s in reporting_horizons or price_surfaces (no threshold_price len(st)<2 crash).
        with tempfile.TemporaryDirectory() as d23b:
            raw23b = CEASPEC.toy_cea_spec(d23b, standalone=True)
            raw23b["horizon"] = {"start": 2026.0, "stop": 2036.0}
            raw23b["objective"]["horizon"] = [2026.0, 2036.0]
            raw23b["cost_effectiveness"]["time_horizon"] = {"start": 2026.0, "stop": 2036.0, "deaths": "window"}
            raw23b["comparator"] = {"package": "pkg_a", "text": "status quo a"}
            raw23b["options"]["components"]["b"].pop("group", None)
            raw23b["options"]["packages"]["pkg_ab"] = ["a", "b"]
            raw23b["cost_effectiveness"]["reference"] = "pkg_a"
            raw23b["cost_effectiveness"]["strategies"] = ["pkg_a", "pkg_b", "pkg_ab"]
            raw23b["cost_effectiveness"]["prices"] = [
                {"id": "p_a", "cost_item": "cost_a", "role": "unknown", "range": [5.0, 100.0], "grid": [5.0, 25.0, 100.0]},
                {"id": "p_b", "cost_item": "cost_b", "role": "unknown", "range": [10.0, 200.0], "grid": [10.0, 50.0, 200.0]},
            ]
            raw23b["cost_effectiveness"].pop("price_surfaces", None)
            raw23b["cost_effectiveness"]["reporting_horizons"] = [
                {"id": "fiscal_2yr", "start": 2026.0, "stop": 2028.0, "deaths": "window", "include_prices": True},
            ]
            yaml.safe_dump(raw23b, open(os.path.join(d23b, "decision_spec.yaml"), "w"), sort_keys=False)
            r23b = ARUN.run(d23b, "decision_spec.yaml", draws=4, unsigned=True, log=lambda *_: None)
            hz_p23b = (((r23b["cost_effectiveness"].get("horizons") or {}).get("fiscal_2yr") or {})
                       .get("perspectives") or {}).get("health_system", {}).get("prices", {})
            ok(
                "p_a" in hz_p23b and hz_p23b["p_a"].get("strategy") != "pkg_a"
                and bool((r23b["cost_effectiveness"]["perspectives"]["health_system"]).get("price_surfaces")),
                f"CE23b priced item shared with ref avoids target_s==ref crash in reporting_horizons & price_surfaces ({hz_p23b.get('p_a')})",
            )

        # CE24 (PR 21): incremental_program budget basis, proportional fallback below mechanistic floor,
        # feasible_at_cap enforcement, discount_rate 5% + uniform_rate_invariant audit, and no_effect decision test.
        with tempfile.TemporaryDirectory() as d24:
            raw24 = CEASPEC.toy_cea_spec(d24, standalone=True)
            raw24["horizon"] = {"start": 2026.0, "stop": 2036.0}
            raw24["objective"]["horizon"] = [2026.0, 2036.0]
            raw24["cost_effectiveness"]["time_horizon"] = {"start": 2026.0, "stop": 2036.0, "deaths": "window"}
            raw24["cost_effectiveness"]["budget_envelopes"] = {
                "basis": "incremental_program",
                "period": "annual",
                "envelopes": [{"id": "cap_small", "usd": 1000.0}],
                "uptake_control": {"pkg_a": {"parameter": "eff_a", "bounds": [0.1, 0.8]}},
            }
            raw24.setdefault("analysis", {})["decision_tests"] = [
                {
                    "id": "dt_inert_synergy",
                    "type": "parameter_value",
                    "parameter": "synergy",
                    "values": [0.0, 0.5],
                    "text": "varying synergy (unused when packages have only single components) is inert",
                    "finding": "synergy is inert for single-component packages",
                },
            ]
            yaml.safe_dump(raw24, open(os.path.join(d24, "decision_spec.yaml"), "w"), sort_keys=False)
            sp24 = schema.load(os.path.join(d24, "decision_spec.yaml"))
            errs24 = schema.validate(sp24)
            r24 = ARUN.run(d24, "decision_spec.yaml", draws=4, unsigned=True, log=lambda *_: None)
            ce24 = r24["cost_effectiveness"]
            be24 = ce24.get("budget_envelopes") or {}
            env24 = (be24.get("envelopes") or {}).get("cap_small") or {}
            st24 = (env24.get("strategies") or {}).get("pkg_a") or {}
            dr24 = next((sw for sw in (ce24.get("switching") or []) if sw.get("test_id") == "discount_rate"), {})
            dt24_rows = r24.get("decision_tests") or []
            dt24_inert = next((x for x in dt24_rows if x.get("test_id") == "dt_inert_synergy"), {})
            # Second check: per_outcome cost items + deaths: window under uniform_accrual -> uniform_rate_invariant=True
            with tempfile.TemporaryDirectory() as d24b:
                raw24b = CEASPEC.toy_cea_spec(d24b, standalone=True)
                raw24b["horizon"] = {"start": 2026.0, "stop": 2036.0}
                raw24b["objective"]["horizon"] = [2026.0, 2036.0]
                raw24b["cost_effectiveness"]["time_horizon"] = {"start": 2026.0, "stop": 2036.0, "deaths": "window"}
                raw24b.setdefault("analysis", {})["cost_outputs"] = {
                    "a_doses": {"cost_driver": "a_doses"}, "b_doses": {"cost_driver": "b_doses"},
                }
                for it_b in raw24b["options"]["cost_items"]:
                    it_b["basis"] = "per_outcome"
                    it_b["outcome"] = "a_doses" if it_b["id"] == "cost_a" else "b_doses"
                yaml.safe_dump(raw24b, open(os.path.join(d24b, "decision_spec.yaml"), "w"), sort_keys=False)
                r24b = ARUN.run(d24b, "decision_spec.yaml", draws=4, unsigned=True, log=lambda *_: None)
                dr24b = next(
                    (sw for sw in (r24b["cost_effectiveness"].get("switching") or []) if sw.get("test_id") == "discount_rate"),
                    {},
                )
            ok(
                errs24 == []
                and be24.get("basis") == "incremental_program"
                and st24.get("scaling_mode") == "linear_proportional_below_mech_floor"
                and st24.get("feasible_at_cap") is True
                and float(st24.get("spend", 1e18)) <= 1010.0
                and "five_both" in (dr24.get("scenarios") or {})
                and dr24.get("uniform_rate_invariant") is False
                and dr24b.get("uniform_rate_invariant") is True
                and "uniform_accrual" in str(dr24b.get("note") or "")
                and dt24_inert.get("no_effect") is True
                and dt24_inert.get("can_move_plan") is False,
                f"CE24 incremental_program + feasible_at_cap + five_both + uniform_rate_invariant + no_effect dt "
                f"(errs={errs24}, mode={st24.get('scaling_mode')}, spend={st24.get('spend')}, "
                f"dr_inv={dr24.get('uniform_rate_invariant')}/{dr24b.get('uniform_rate_invariant')}, dt={dt24_inert})",
            )

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    print(__doc__)
