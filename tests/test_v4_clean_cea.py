#!/usr/bin/env python3
"""Unit tests for v4-clean CEA & decision-space cartography primitives in v3.lib.cea."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import v3.lib as v3_lib
from v3.lib import cea


def test_exports_and_zero_domain_literals() -> None:
    """New CEA helpers are exported cleanly from v3.lib and v3.lib.cea with zero domain literals."""
    for name in (
        "do_no_harm_frontier",
        "budget_cap_affordability_grid",
        "risk_gradient_policy_curve",
        "strategy_phase_map_2d",
    ):
        assert hasattr(cea, name)
        assert getattr(v3_lib, name) is getattr(cea, name)
        assert name in v3_lib.__all__

    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|meningococcal|typhoid|"
        r"rabies|cholera|polio|ebola|influenza|covid|hiv|rsv|hpv|lenacapavir|nirsevimab|"
        r"palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil|kerala|tanzania|india|kenya)\b",
        re.I,
    )
    for rel in ("v3/lib/cea.py", "v3/lib/__init__.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"


def test_do_no_harm_frontier_excludes_harmful_and_restores_soc() -> None:
    """Do-No-Harm removes cost-saving harmful arms and restores extendedly dominated SOC."""
    # On unrestricted frontier: DropSOC=(0,8), SOC=(100,10) [slope 50], Enhanced=(120,11) [slope 40 vs DropSOC]
    # -> SOC is extendedly dominated unrestricted, but restored as anchor once DropSOC is excluded!
    arms = [
        {"id": "DropSOC", "cost": 0.0, "qalys": 8.0},
        {"id": "SOC", "cost": 100.0, "qalys": 10.0},
        {"id": "Enhanced", "cost": 120.0, "qalys": 11.0},
        {"id": "WorseDominated", "cost": 110.0, "qalys": 9.5},
    ]
    res = cea.do_no_harm_frontier(arms, reference_id="SOC")
    assert res["reference_id"] == "SOC"
    assert res["excluded_harmful_ids"] == ["DropSOC", "WorseDominated"]
    assert res["unrestricted_frontier_ids"] == ["DropSOC", "Enhanced"]
    assert res["do_no_harm_frontier_ids"] == ["SOC", "Enhanced"]
    assert res["rules_diverge"] is True
    assert res["recommended_do_no_harm"] == "SOC"

    unres_by = {r["strategy"]: r for r in res["unrestricted_frontier"]}
    dnh_by = {r["strategy"]: r for r in res["do_no_harm_frontier"]}
    assert unres_by["SOC"]["status"] == "extendedly_dominated"
    assert dnh_by["SOC"]["status"] == "frontier" and dnh_by["SOC"]["comparator"] is None
    assert dnh_by["Enhanced"]["comparator"] == "SOC"
    assert abs(dnh_by["Enhanced"]["icer"] - 20.0) < 1e-9

    # With WTP above ICER (20), Enhanced is recommended; below ICER, SOC is recommended
    assert cea.do_no_harm_frontier(arms, reference_id="SOC", wtp=50.0)["recommended_do_no_harm"] == "Enhanced"
    assert cea.do_no_harm_frontier(arms, reference_id="SOC", wtp=10.0)["recommended_do_no_harm"] == "SOC"


def test_do_no_harm_frontier_tolerance_dominant_and_orientation() -> None:
    """Verify health_tolerance, cost-saving dominant arms, dict inputs, and lower-is-better health."""
    arms_map = {
        "SOC": {"cost": 100.0, "qalys": 10.0},
        "NearEq": {"cost": 70.0, "qalys": 9.95},
        "Harmful": {"cost": 10.0, "qalys": 8.0},
        "Dominant": {"cost": 80.0, "qalys": 10.5},
    }
    # Strict tolerance=0 excludes NearEq & Harmful; Dominant beats SOC on cost AND health
    strict = cea.do_no_harm_frontier(arms_map)  # reference_id=None defaults to first arm ("SOC")
    assert strict["reference_id"] == "SOC"
    assert strict["excluded_harmful_ids"] == ["Harmful", "NearEq"]
    assert strict["do_no_harm_frontier_ids"] == ["Dominant"]
    assert strict["recommended_do_no_harm"] == "Dominant"

    # Tolerance=0.1 admits NearEq; NearEq becomes lowest-cost DNH anchor, Dominant has ICER=(80-70)/(10.5-9.95)
    tol_res = cea.do_no_harm_frontier(arms_map, health_tolerance=0.1)
    assert tol_res["excluded_harmful_ids"] == ["Harmful"]
    assert tol_res["do_no_harm_frontier_ids"] == ["NearEq", "Dominant"]
    assert tol_res["recommended_do_no_harm"] == "NearEq"

    # Lower-is-better health metric (e.g. burden count where lower is healthier)
    burden_arms = [
        {"strategy": "Drop", "cost": 0.0, "dalys": 50.0},
        {"strategy": "SOC", "cost": 100.0, "dalys": 20.0, "is_reference": True},
        {"strategy": "Better", "cost": 140.0, "dalys": 12.0},
    ]
    b_res = cea.do_no_harm_frontier(burden_arms, health_key="dalys", higher_health_better=False)
    assert b_res["reference_id"] == "SOC"
    assert b_res["excluded_harmful_ids"] == ["Drop"]
    assert b_res["do_no_harm_frontier_ids"] == ["SOC", "Better"]
    dnh_b = {r["strategy"]: r for r in b_res["do_no_harm_frontier"]}
    assert abs(dnh_b["Better"]["icer"] - 5.0) < 1e-9  # (140-100) / (20-12) = 5.0

    # Validation checks
    with pytest.raises(ValueError):
        cea.do_no_harm_frontier([])
    with pytest.raises(ValueError):
        cea.do_no_harm_frontier(arms_map, reference_id="Missing")
    with pytest.raises(ValueError):
        cea.do_no_harm_frontier(arms_map, health_tolerance=-0.1)
    with pytest.raises(ValueError):
        cea.do_no_harm_frontier(arms_map, health_key="missing_metric")


def test_budget_cap_affordability_grid_chance_constraint_and_none_feasible() -> None:
    """Chance constraint checks EVERY year across draws and reports 'none_feasible' when no arm clears."""
    D = 100
    # Arm Low: constant $200/yr across 3 years
    # Arm Spike: Year 1 is $600 in 20% of draws (so mean annual spend < $400, median <= $300,
    #            but 95% joint all-years affordability FAILS at cap=$500!)
    # Arm High: $800/yr every draw
    c_low = np.full((D, 3), 200.0)
    c_spike = np.full((D, 3), 250.0)
    c_spike[:20, 0] = 600.0
    c_high = np.full((D, 3), 800.0)

    h_low = np.full(D, 10.0)
    h_spike = np.full(D, 25.0)
    h_high = np.full(D, 45.0)

    res = cea.budget_cap_affordability_grid(
        {"Low": c_low, "Spike": c_spike, "High": c_high},
        {"Low": h_low, "Spike": h_spike, "High": h_high},
        budget_caps=[100.0, 500.0, 900.0],
        wtp=100.0,
        assurance=0.95,
    )
    assert res["unconstrained_best_arm"] == "High"
    c100, c500, c900 = res["caps"]

    assert c100["best_feasible_arm"] == "none_feasible"
    assert c100["feasible_arms"] == []
    assert c100["cap_binds"] is True

    assert c500["per_arm"]["Spike"]["p_affordable"] == pytest.approx(0.80)
    assert c500["per_arm"]["Spike"]["feasible"] is False
    assert c500["per_arm"]["Low"]["feasible"] is True
    assert c500["best_feasible_arm"] == "Low"
    assert c500["cap_binds"] is True

    assert c900["best_feasible_arm"] == "High"
    assert c900["cap_binds"] is False

    # Relaxing assurance to 0.75 makes Spike feasible at cap=$500!
    res75 = cea.budget_cap_affordability_grid(
        {"Low": c_low, "Spike": c_spike},
        {"Low": h_low, "Spike": h_spike},
        budget_caps=[500.0],
        wtp=100.0,
        assurance=0.75,
    )
    assert res75["caps"][0]["best_feasible_arm"] == "Spike"


def test_budget_cap_affordability_grid_separates_cost_neutral_ce_and_budget_ceilings() -> None:
    """Front-loaded Year-1 volumes separate budget affordability ceiling from cost-neutral & CE ceilings."""
    # 4 draws x 2 years. Reference SOC has non-product spend $100/yr (total $200), 0 units, health=10.
    # Arm New has non-product spend $50/yr (total $100 -> saves $100 non-product over 2 years),
    # health=15 (+5 health vs SOC), and front-loaded units: Year 1 = 20 units, Year 2 = 5 units (total 25 units).
    # - Pairwise cost-neutrality (wtp=0): -100 + p * 25 <= 0  =>  p <= $4.00
    # - Pairwise WTP CE (wtp=20):         -100 + p * 25 <= 100 => p <= $8.00
    # - Annual budget cap = $90 (at 100% assurance): Year 1 binds: 50 + 20*p <= 90 => p <= $2.00!
    # - Annual budget cap = $250 (at 100% assurance): Year 1 allows p <= $10.00 -> CE binds at $8.00!
    D = 4
    c_soc = np.full((D, 2), 100.0)
    c_new = np.full((D, 2), 50.0)
    h_soc = np.full(D, 10.0)
    h_new = np.full(D, 15.0)
    v_new = np.tile([20.0, 5.0], (D, 1))

    res = cea.budget_cap_affordability_grid(
        {"SOC": c_soc, "New": c_new},
        {"SOC": h_soc, "New": h_new},
        budget_caps=[40.0, 90.0, 250.0],
        wtp=20.0,
        assurance=1.0,
        unit_volumes={"New": v_new},
        price_grid=[1.0, 2.0, 3.0, 5.0],
    )
    c40, c90, c250 = res["caps"]

    # Tight cap $40: even non-product cost ($50) exceeds cap -> infeasible
    assert c40["per_arm"]["New"]["budget_price_feasible"] is False
    assert c40["per_arm"]["New"]["budget_price_ceiling"] is None
    assert c40["per_arm"]["New"]["binding_constraint"] == "infeasible"

    # Cap $90: budget ceiling ($2) < cost-neutral ($4) < CE ($8) -> budget_cap binds!
    n90 = c90["per_arm"]["New"]
    assert n90["budget_price_ceiling"] == pytest.approx(2.0)
    assert n90["cost_neutral_price_ceiling"] == pytest.approx(4.0)
    assert n90["ce_price_ceiling"] == pytest.approx(8.0)
    assert n90["joint_price_ceiling"] == pytest.approx(2.0)
    assert n90["binding_constraint"] == "budget_cap"
    assert c90["max_grid_affordable_price"]["New"] == pytest.approx(2.0)
    # At price=3.0 under cap=90, neither SOC ($100) nor New ($50+60=$110) clears cap -> none_feasible
    pg_p3 = next(r for r in c90["price_grid_results"] if r["price"] == 3.0)
    assert pg_p3["best_feasible_arm"] == "none_feasible"

    # Cap $250: budget ceiling ($10) > CE ($8) -> cost_effectiveness binds!
    n250 = c250["per_arm"]["New"]
    assert n250["budget_price_ceiling"] == pytest.approx(10.0)
    assert n250["joint_price_ceiling"] == pytest.approx(8.0)
    assert n250["binding_constraint"] == "cost_effectiveness"
    assert c250["per_arm"]["SOC"]["binding_constraint"] == "unbounded"

    # Cap $210: budget ceiling == (210-50)/20 == $8.00 == CE ceiling -> both bind!
    res_both = cea.budget_cap_affordability_grid(
        {"SOC": c_soc, "New": c_new}, {"SOC": h_soc, "New": h_new},
        budget_caps=[210.0], wtp=20.0, assurance=1.0, unit_volumes={"New": v_new},
    )
    assert res_both["caps"][0]["per_arm"]["New"]["binding_constraint"] == "both"

    # Verify exact chance-constrained order statistic on heterogeneous draws + array input support
    draws_c = np.array([[[15, 20], [15, 20]], [[25, 20], [25, 20]], [[35, 40], [35, 40]], [[0, 50], [0, 50]]], dtype=float)
    draws_h = np.ones((4, 2), dtype=float)
    vols = np.array([[[0, 0], [1, 2]], [[0, 0], [1, 2]], [[0, 0], [1, 2]], [[0, 0], [0, 0]]], dtype=float)
    arr_res = cea.budget_cap_affordability_grid(
        draws_c, draws_h, budget_caps=[50.0], wtp=10.0, assurance=0.75, unit_volumes=vols, names=["Ref", "Prod"],
    )
    p_ceil = arr_res["caps"][0]["per_arm"]["Prod"]["budget_price_ceiling"]
    assert p_ceil == pytest.approx(15.0)
    assert np.mean(np.all(draws_c[:, 1, :] + p_ceil * vols[:, 1, :] <= 50.0, axis=1)) >= 0.75
    assert np.mean(np.all(draws_c[:, 1, :] + (p_ceil + 0.01) * vols[:, 1, :] <= 50.0, axis=1)) < 0.75

    with pytest.raises(ValueError):
        cea.budget_cap_affordability_grid({"A": [10.0]}, {"A": [1.0]}, budget_caps=[20.0], wtp=10.0, price_grid=[1.0])


def test_risk_gradient_policy_curve_rebuilds_dnh_and_interpolates_switches() -> None:
    """Rebuilds Do-No-Harm per level, flags materiality ties, and interpolates exact switch cutoffs."""
    # Level 0.5 -> 2.5 (passed unsorted!):
    # SOC: cost=100, qalys=10.0 -> NMB = 400 (at wtp=50)
    # ArmX: cost=40, qalys = 8.0 + 2.0 * level (h_delta = 2*level - 2, crosses 0 at level=1.0!)
    #   At level=0.5: qalys=9.0 (<10.0 -> HARMFUL, excluded despite NMB=410 > 400!)
    #   At level=1.5: qalys=11.0 (>=10.0 -> ELIGIBLE, NMB=510 > 400 -> WINS!)
    #   Exact Do-No-Harm entry threshold = 1.0!
    # ArmY: cost=340, qalys = 9.0 + 5.0 * level (at level=1.5: qalys=16.5, NMB=485; at level=2.5: qalys=21.5, NMB=735)
    #   ArmX at level=2.5: qalys=13.0, NMB=610.
    #   ArmY overtakes ArmX when 50*(9+5L)-340 = 50*(8+2L)-40 => 150L = 250 => L = 5/3 (~1.6667)!
    def make_arms(lv: float) -> list[dict[str, float | str]]:
        return [
            {"id": "SOC", "cost": 100.0, "qalys": 10.0},
            {"id": "ArmX", "cost": 40.0, "qalys": 8.0 + 2.0 * lv},
            {"id": "ArmY", "cost": 340.0, "qalys": 9.0 + 5.0 * lv},
        ]

    curve = cea.risk_gradient_policy_curve(
        {2.5: make_arms(2.5), 0.5: make_arms(0.5), 1.5: make_arms(1.5)},
        wtp=50.0,
        reference_id="SOC",
        enforce_do_no_harm=True,
        min_material_nmb_gap=30.0,
    )
    assert curve["levels"] == [0.5, 1.5, 2.5]
    assert curve["optimal_by_level"] == ["SOC", "ArmX", "ArmY"]
    assert curve["per_level"][0]["excluded_harmful_ids"] == ["ArmX"]
    assert curve["per_level"][1]["excluded_harmful_ids"] == []
    # At level=1.5: ArmX NMB=510, ArmY NMB=485 -> gap=25 <= 30 -> practical tie flagged!
    assert curve["per_level"][1]["is_practical_tie"] is True
    assert curve["per_level"][1]["practical_tie_arms"] == ["ArmY"]
    # At level=2.5: ArmY NMB=735, ArmX NMB=610 -> gap=125 > 30 -> not a tie
    assert curve["per_level"][2]["is_practical_tie"] is False

    sw = curve["switch_thresholds"]
    assert len(sw) == 2
    assert sw[0]["from_strategy"] == "SOC" and sw[0]["to_strategy"] == "ArmX"
    assert sw[0]["reason"] == "do_no_harm_entry"
    assert sw[0]["threshold"] == pytest.approx(1.0)
    assert sw[1]["from_strategy"] == "ArmX" and sw[1]["to_strategy"] == "ArmY"
    assert sw[1]["reason"] == "nmb_crossover"
    assert sw[1]["threshold"] == pytest.approx(5.0 / 3.0)

    # Disabling Do-No-Harm lets harmful ArmX win already at level=0.5!
    unres = cea.risk_gradient_policy_curve(
        {0.5: make_arms(0.5), 1.5: make_arms(1.5), 2.5: make_arms(2.5)},
        wtp=50.0,
        reference_id="SOC",
        enforce_do_no_harm=False,
    )
    assert unres["optimal_by_level"] == ["ArmX", "ArmX", "ArmY"]
    assert len(unres["switch_thresholds"]) == 1

    # Intermediate arm popping above chord inside a single coarse segment [0, 1]
    coarse = cea.risk_gradient_policy_curve(
        [
            (0.0, {"A": {"cost": 0.0, "qalys": 10.0}, "M": {"cost": 2.0, "qalys": 10.0}, "B": {"cost": 10.0, "qalys": 10.0}}),
            (1.0, {"A": {"cost": 10.0, "qalys": 10.0}, "M": {"cost": 2.0, "qalys": 10.0}, "B": {"cost": 0.0, "qalys": 10.0}}),
        ],
        wtp=1.0,
        enforce_do_no_harm=False,
    )
    assert [(s["from_strategy"], s["to_strategy"]) for s in coarse["switch_thresholds"]] == [("A", "M"), ("M", "B")]
    assert [s["threshold"] for s in coarse["switch_thresholds"]] == pytest.approx([0.2, 0.8])

    # Delayed NMB crossover after Do-No-Harm entry (enters DNH at L=1.0 with lower NMB, catches SOC at L=1.2)
    delayed = cea.risk_gradient_policy_curve(
        {
            0.5: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Late": {"cost": 120.0, "qalys": 9.0}},
            1.5: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Late": {"cost": 120.0, "qalys": 11.0}},
        },
        wtp=50.0,
        reference_id="SOC",
    )
    assert delayed["switch_thresholds"][0]["reason"] == "nmb_crossover"
    assert delayed["switch_thresholds"][0]["threshold"] == pytest.approx(1.2)

    # Do-No-Harm exit: arm wins at L=0.5 (h_delta=+1), becomes harmful at L=1.5 (h_delta=-1) -> exits at L=1.0
    exit_c = cea.risk_gradient_policy_curve(
        {
            0.5: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Fading": {"cost": 10.0, "qalys": 11.0}},
            1.5: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Fading": {"cost": 10.0, "qalys": 9.0}},
        },
        wtp=50.0,
        reference_id="SOC",
    )
    assert exit_c["optimal_by_level"] == ["Fading", "SOC"]
    assert exit_c["switch_thresholds"][0]["reason"] == "do_no_harm_exit"
    assert exit_c["switch_thresholds"][0]["threshold"] == pytest.approx(1.0)


def test_strategy_phase_map_2d_formats_dnh_and_boundaries() -> None:
    """2D phase map handles all input formats, enforces per-cell Do-No-Harm, and extracts exact boundaries."""
    xs = [10.0, 30.0, 50.0]  # unit price
    ys = [1.0, 2.0, 3.0]     # risk multiplier
    wtp = 100.0

    # SOC: cost=100, qalys=10 (NMB = 900)
    # Prod: cost=50 + 2*x, qalys=9.5 + 0.5*y (at y=1: qalys=10.0, NMB=950-2x; at y=2: qalys=10.5, NMB=1000-2x)
    #   Prod beats SOC iff 50*(y-1) + 50 > 2*x <=> x < 25*y
    # HarmfulCheap: cost=0, qalys=9.0 (NMB=900 at wtp=100, cost=0 -> if cost=-10, NMB=910 beats SOC when DNH off!)
    def cell_fn(x: float, y: float) -> dict[str, dict[str, float]]:
        return {
            "SOC": {"cost": 100.0, "qalys": 10.0},
            "Prod": {"cost": 50.0 + 2.0 * x, "qalys": 9.5 + 0.5 * y},
            "HarmfulCheap": {"cost": -10.0, "qalys": 9.0},
        }

    # Build all 4 input formats and verify exact agreement
    nested = [[cell_fn(x, y) for y in ys] for x in xs]
    tuple_map = {(x, y): cell_fn(x, y) for x in xs for y in ys}
    arm_arrays = {
        arm: {
            "cost": np.array([[cell_fn(x, y)[arm]["cost"] for y in ys] for x in xs]),
            "qalys": np.array([[cell_fn(x, y)[arm]["qalys"] for y in ys] for x in xs]),
        }
        for arm in ("SOC", "Prod", "HarmfulCheap")
    }

    r_fn = cea.strategy_phase_map_2d(cell_fn, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC", enforce_do_no_harm=True)
    r_nest = cea.strategy_phase_map_2d(nested, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC", enforce_do_no_harm=True)
    r_map = cea.strategy_phase_map_2d(tuple_map, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC", enforce_do_no_harm=True)
    r_arr = cea.strategy_phase_map_2d(arm_arrays, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC", enforce_do_no_harm=True)

    expected_grid = [
        ["Prod", "Prod", "Prod"],  # x=10 < 25*y for all y in {1,2,3}
        ["SOC", "Prod", "Prod"],   # x=30: SOC at y=1 (30>25), Prod at y=2,3 (30<50,75)
        ["SOC", "Prod", "Prod"],   # x=50: SOC at y=1, tie at y=2 (Prod has higher qalys 10.5>10 -> Prod wins!)
    ]
    for r in (r_fn, r_nest, r_map, r_arr):
        assert r["optimal_grid"] == expected_grid
        assert all(r["excluded_harmful_grid"][i][j] == ["HarmfulCheap"] for i in range(3) for j in range(3))
        assert sum(r["strategy_shares"].values()) == pytest.approx(1.0)
        assert r["n_transitions"] == len(r["boundary_transitions"]) > 0

    # Check exact interpolated boundaries:
    # At fixed_y=1.0 along x: Prod (x=10) -> SOC (x=30) crosses at exact x = 25.0!
    x_tr = [t for t in r_fn["boundary_transitions"] if t["axis"] == "x" and t["fixed_y"] == 1.0]
    assert len(x_tr) == 1 and x_tr[0]["x_threshold"] == pytest.approx(25.0)
    # At fixed_x=30.0 along y: SOC (y=1) -> Prod (y=2) crosses at exact y = 30/25 = 1.2!
    y_tr = [t for t in r_fn["boundary_transitions"] if t["axis"] == "y" and t["fixed_x"] == 30.0]
    assert len(y_tr) == 1 and y_tr[0]["y_threshold"] == pytest.approx(1.2)
    assert r_fn["transition_pairs"]

    # Turning off Do-No-Harm lets HarmfulCheap (NMB=910) displace SOC (NMB=900)
    r_unres = cea.strategy_phase_map_2d(cell_fn, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC", enforce_do_no_harm=False)
    assert r_unres["optimal_grid"][1][0] == "HarmfulCheap"
    assert r_unres["optimal_grid"][2][0] == "HarmfulCheap"

    # 3D (Nx, Ny, D) draw-averaged array input & (ix, iy) integer-key dict input
    arm_arrays_3d = {
        arm: {
            "costs": np.repeat(arm_arrays[arm]["cost"][:, :, None], 5, axis=2),
            "effects": np.repeat(arm_arrays[arm]["qalys"][:, :, None], 5, axis=2),
        }
        for arm in arm_arrays
    }
    idx_map = {(ix, iy): cell_fn(xs[ix], ys[iy]) for ix in range(3) for iy in range(3)}
    assert cea.strategy_phase_map_2d(arm_arrays_3d, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC")["optimal_grid"] == expected_grid
    assert cea.strategy_phase_map_2d(idx_map, x_values=xs, y_values=ys, wtp=wtp, reference_id="SOC")["optimal_grid"] == expected_grid

    # Uniform 1x1 grid edge case
    r_1x1 = cea.strategy_phase_map_2d(cell_fn, x_values=[10.0], y_values=[2.0], wtp=wtp, reference_id="SOC")
    assert r_1x1["optimal_grid"] == [["Prod"]]
    assert r_1x1["n_transitions"] == 0 and r_1x1["boundary_transitions"] == [] and r_1x1["transition_pairs"] == []


def test_cea_regression_fixes_budget_inf_equal_endpoints_and_phase_map_keys() -> None:
    """Regressions: (1) finite budget vs inf CE ceiling -> budget_cap; (2) equal-endpoint interior DNH entry/exit; (3) index-vs-coord phase map keys."""
    # 1. Budget ceiling finite while ce_price_ceiling is None/inf -> binding_constraint MUST be 'budget_cap' (NOT 'both')
    # Negative incremental doses vs reference yields a CE floor with ce_price_ceiling=None (ce_hi=inf)
    D = 4
    c_ref = np.full((D, 2), 100.0)
    c_alt = np.full((D, 2), 50.0)
    h_ref = np.full(D, 10.0)
    h_alt = np.full(D, 12.0)
    v_ref = np.full((D, 2), 20.0)
    v_alt = np.full((D, 2), 10.0)  # dv = -20 < 0 -> ce_price_ceiling is None!
    res_b = cea.budget_cap_affordability_grid(
        {"Ref": c_ref, "Alt": c_alt}, {"Ref": h_ref, "Alt": h_alt},
        budget_caps=[90.0], wtp=20.0, assurance=1.0, unit_volumes={"Ref": v_ref, "Alt": v_alt},
    )
    alt_r = res_b["caps"][0]["per_arm"]["Alt"]
    assert alt_r["ce_price_ceiling"] is None
    assert alt_r["budget_price_ceiling"] == pytest.approx(4.0)
    assert alt_r["binding_constraint"] == "budget_cap"

    # Symmetric case: budget_price_unbounded=True (inf) while ce_price_ceiling is finite -> 'cost_effectiveness' (NOT 'both')
    # Ref has 0 units, Alt has 0 units on Year 1/2? Wait: use non-zero dv with 0 max budget spend? No, annual_budget_price_ceiling is unbounded when units==0,
    # or check a case where budget cap is very large vs finite CE -> already tested; directly test zero-unit non-ref? If units==0, dv==0 so ce is None too.
    # Instead verify equal-endpoint interior Do-No-Harm entry at 0.25 and exit/crossover at 0.55!

    # 2a. Equal endpoints (winner(0)==winner(1)=='SOC'): arm enters DNH at 0.25, loses NMB at 0.55
    curve_en = cea.risk_gradient_policy_curve(
        {
            0.0: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Win": {"cost": -5.0, "qalys": 9.0}},
            1.0: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Win": {"cost": 295.0, "qalys": 13.0}},
        },
        wtp=50.0, reference_id="SOC", enforce_do_no_harm=True,
    )
    assert curve_en["optimal_by_level"] == ["SOC", "SOC"]
    sw_en = curve_en["switch_thresholds"]
    assert [(s["from_strategy"], s["to_strategy"], s["reason"]) for s in sw_en] == [
        ("SOC", "Win", "do_no_harm_entry"),
        ("Win", "SOC", "nmb_crossover"),
    ]
    assert [s["threshold"] for s in sw_en] == pytest.approx([0.25, 0.55])

    # 2b. Equal endpoints (winner(0)==winner(1)=='SOC'): arm crosses NMB at 0.25, exits DNH at 0.55
    curve_ex = cea.risk_gradient_policy_curve(
        {
            0.0: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Fade": {"cost": 180.0, "qalys": 11.1}},
            1.0: {"SOC": {"cost": 100.0, "qalys": 10.0}, "Fade": {"cost": -20.0, "qalys": 9.1}},
        },
        wtp=50.0, reference_id="SOC", enforce_do_no_harm=True,
    )
    assert curve_ex["optimal_by_level"] == ["SOC", "SOC"]
    sw_ex = curve_ex["switch_thresholds"]
    assert [(s["from_strategy"], s["to_strategy"], s["reason"]) for s in sw_ex] == [
        ("SOC", "Fade", "nmb_crossover"),
        ("Fade", "SOC", "do_no_harm_exit"),
    ]
    assert [s["threshold"] for s in sw_ex] == pytest.approx([0.25, 0.55])

    # 2c. Equal endpoints (winner(0)==winner(1)=='SOC'): B enters DNH at 0.25, C overtakes at 0.40 and exits DNH at 0.55
    curve_3 = cea.risk_gradient_policy_curve(
        {
            0.0: {
                "SOC": {"cost": 100.0, "qalys": 10.0},
                "ArmB": {"cost": 0.0, "qalys": 9.0},      # h_delta=-1 -> +3 (enters 0.25), NMB=450 -> 350
                "ArmC": {"cost": 185.0, "qalys": 11.1},   # h_delta=+1.1 -> -0.9 (exits 0.55), NMB=370 -> 470 (equals B at 0.40)
            },
            1.0: {
                "SOC": {"cost": 100.0, "qalys": 10.0},
                "ArmB": {"cost": 300.0, "qalys": 13.0},
                "ArmC": {"cost": -15.0, "qalys": 9.1},
            },
        },
        wtp=50.0, reference_id="SOC", enforce_do_no_harm=True,
    )
    assert curve_3["optimal_by_level"] == ["SOC", "SOC"]
    sw_3 = curve_3["switch_thresholds"]
    assert [(s["from_strategy"], s["to_strategy"], s["reason"]) for s in sw_3] == [
        ("SOC", "ArmB", "do_no_harm_entry"),
        ("ArmB", "ArmC", "nmb_crossover"),
        ("ArmC", "SOC", "do_no_harm_exit"),
    ]
    assert [s["threshold"] for s in sw_3] == pytest.approx([0.25, 0.40, 0.55])

    # 3. Phase map index-vs-coordinate key collision: x_values=[1, 2], y_values=[0] with index-keyed {(0,0), (1,0)}
    cell_x1 = {"SOC": {"cost": 100.0, "qalys": 10.0}, "Alt": {"cost": 150.0, "qalys": 10.0}}  # SOC wins
    cell_x2 = {"SOC": {"cost": 100.0, "qalys": 10.0}, "Alt": {"cost": 50.0, "qalys": 10.0}}   # Alt wins
    pm_idx = cea.strategy_phase_map_2d({(0, 0): cell_x1, (1, 0): cell_x2}, x_values=[1, 2], y_values=[0], wtp=50.0, reference_id="SOC")
    assert pm_idx["optimal_grid"] == [["SOC"], ["Alt"]]
    pm_coord = cea.strategy_phase_map_2d({(1, 0): cell_x1, (2, 0): cell_x2}, x_values=[1, 2], y_values=[0], wtp=50.0, reference_id="SOC")
    assert pm_coord["optimal_grid"] == [["SOC"], ["Alt"]]


def test_existing_cea_invariants_backward_compatibility() -> None:
    """All v3.7.1 CEA primitives preserve exact signatures, return shapes, and invariants."""
    # Regression: lowest-cost arm strictly dominating higher-cost worse-effect arm
    ef_dom0 = {r["strategy"]: r for r in cea.efficiency_frontier(["SOC", "Dominant"], [100.0, 80.0], [10.0, 10.5])}
    assert ef_dom0["Dominant"]["status"] == "frontier"
    assert ef_dom0["SOC"]["status"] == "strictly_dominated" and ef_dom0["SOC"]["dominated_by"] == "Dominant"

    ef = cea.efficiency_frontier(["A", "B", "C"], [0.0, 100.0, 150.0], [0.0, 1.0, 3.0])
    by_s = {r["strategy"]: r for r in ef}
    assert by_s["B"]["status"] == "extendedly_dominated"
    assert by_s["C"]["comparator"] == "A" and by_s["C"]["icer"] == pytest.approx(50.0)

    # Weighted PSA invariants: EVPI >= 0, CEAC sums to 1
    rng = np.random.default_rng(7)
    C = np.column_stack([np.zeros(80), rng.normal(500.0, 60.0, 80)])
    E = np.column_stack([np.zeros(80), rng.normal(2.0, 0.4, 80)])
    w = rng.uniform(0.5, 2.0, 80)
    psa = cea.paired_psa_summary(["Ref", "Alt"], C, E, [0.0, 250.0, 500.0], draw_weights=w)
    assert all(abs(sum(r["p_optimal"].values()) - 1.0) < 1e-9 for r in psa["ceac"])
    assert all(r["evpi"] >= 0.0 for r in psa["evpi"])

    # Negative incremental doses yields a price floor in price_threshold_1d
    pt_neg = cea.price_threshold_1d(inc_non_product_cost=100.0, inc_effect=0.0, inc_doses=-10.0, wtp=50.0)
    assert pt_neg["ce_feasible"] is True and pt_neg["ce_price_floor"] == pytest.approx(10.0)
    assert pt_neg["ce_price_ceiling"] is None
    assert math.isfinite(pt_neg["joint_price_floor"])
