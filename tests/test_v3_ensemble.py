#!/usr/bin/env python3
"""Self-tests for v3/lib/ensemble.py and Deep Research Mode (`--mode deep`) orchestration."""
from __future__ import annotations

import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import verifier
from v3.lib import ensemble
from v3.orchestrator import V3Config, V3Orchestrator


def test_bayesian_stacking_Recovers_optimal_mixture() -> None:
    """Verify Yao-Vehtari stacking finds interior convex blend when two models specialize on different regimes."""
    # First 50 points predicted sharply by H1, next 50 points predicted sharply by H2
    obs = np.ones(100) * 100.0
    h1_med = np.concatenate([np.full(50, 100.0), np.full(50, 140.0)])
    h2_med = np.concatenate([np.full(50, 140.0), np.full(50, 100.0)])
    sd = np.full(100, 10.0)
    lp1 = ensemble.log_pred_from_intervals(obs, h1_med, h1_med - 1.96 * sd, h1_med + 1.96 * sd)
    lp2 = ensemble.log_pred_from_intervals(obs, h2_med, h2_med - 1.96 * sd, h2_med + 1.96 * sd)
    L = np.column_stack([lp1, lp2])
    st = ensemble.bayesian_stacking_weights(L, model_names=["H1_exog", "H2_feedback"])
    assert st["converged"] is True
    # Exact symmetry -> stacking weights must both be ~0.50 and strictly beat either single model!
    assert abs(st["weights"]["H1_exog"] - 0.5) < 0.02, st
    assert abs(st["weights"]["H2_feedback"] - 0.5) < 0.02, st
    assert st["stacked_lpd"] > max(st["member_lpd"].values()) + 50.0
    assert abs(st["effective_n_models"] - 2.0) < 0.05


def test_stacking_penalizes_noise_sponge() -> None:
    """Proper interval log-score MUST penalize an accurate-mean noise-sponge relative to a well-calibrated model."""
    obs = np.full(40, 100.0)
    lp_sharp = ensemble.log_pred_from_intervals(obs, obs, obs - 15.0, obs + 15.0)
    lp_sponge = ensemble.log_pred_from_intervals(obs, obs, obs - 300.0, obs + 300.0)
    st = ensemble.bayesian_stacking_weights(np.column_stack([lp_sharp, lp_sponge]), model_names=["Sharp", "Sponge"])
    assert st["weights"]["Sharp"] > 0.99, st


def test_structural_variance_decomposition_and_ensemble_psa() -> None:
    """Verify Law of Total Variance, EVPI_structure > 0 when hypotheses disagree, and minimax regret."""
    rng = np.random.default_rng(7)
    D = 500
    # H1 favors StrategyA (high effect, moderate cost); H2 favors StrategyB (StrategyA weaker under H2!)
    c_h1 = np.column_stack([np.zeros(D), rng.normal(1000, 50, D), rng.normal(1400, 50, D)])
    e_h1 = np.column_stack([np.zeros(D), rng.normal(4.0, 0.2, D), rng.normal(3.6, 0.2, D)])

    c_h2 = np.column_stack([np.zeros(D), rng.normal(1000, 50, D), rng.normal(1400, 50, D)])
    e_h2 = np.column_stack([np.zeros(D), rng.normal(1.2, 0.2, D), rng.normal(3.5, 0.2, D)])

    # Check exact Law of Total Variance on a synthetic 2-component mixture
    vd = ensemble.structural_variance_decomposition(
        {"H1": np.full(100, 10.0), "H2": np.full(100, 20.0)},
        {"H1": 0.5, "H2": 0.5},
    )
    assert abs(vd["ensemble_mean"] - 15.0) < 1e-9
    assert abs(vd["between_model_structural_var"] - 25.0) < 1e-9
    assert abs(vd["within_model_parametric_var"]) < 1e-9
    assert vd["structural_variance_share"] == 1.0

    # Combine PSA across H1 (w=0.5) & H2 (w=0.5) at WTP=1000
    # Under H1: NMB(A)=3000, NMB(B)=2200 -> H1 picks A (regret of B = 800)
    # Under H2: NMB(A)=200,  NMB(B)=2100 -> H2 picks B (regret of A = 1900)
    # Ensemble expected NMB: A=1600, B=2150 -> Ensemble & Minimax-Regret BOTH pick B!
    # Structural EVPI = 0.5*3000 + 0.5*2100 - 2150 = 2550 - 2150 = 400 > 0!
    comb = ensemble.combine_ensemble_psa(
        ["SOC", "StratA", "StratB"],
        {"H1": c_h1, "H2": c_h2},
        {"H1": e_h1, "H2": e_h2},
        {"H1": 0.5, "H2": 0.5},
        wtp_grid=[0.0, 1000.0, 2000.0],
        headline_wtp=1000.0,
        n_ensemble_draws=1000,
        seed=42,
    )
    assert comb["unanimous_structural_concordance"] is False
    assert comb["per_hypothesis_optimal"] == {"H1": "StratA", "H2": "StratB"}
    assert comb["ensemble_optimal_strategy"] == "StratB"
    assert comb["minimax_regret_strategy"] == "StratB"
    ev_1000 = next(r for r in comb["evpi_structure"] if abs(r["wtp"] - 1000.0) < 1e-6)
    assert 300.0 < ev_1000["evpi_structure"] < 500.0, ev_1000
    assert ev_1000["evpi_structure"] <= ev_1000["evpi_total"] + 1e-6


def test_deep_mode_orchestrator_wiring() -> None:
    """Verify `--mode deep` injects competing-hypothesis prompts cleanly into Stage 1, 2a, 2a.5, and 2b."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        logs = Path(td) / "logs"
        prompts_seen: dict[str, str] = {}

        def mock_builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int) -> dict[str, Any]:
            prompts_seen[tag] = prompt
            (app / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage2b_policy_report":
                (app / "output" / "report.md").write_text("Deep ensemble report", encoding="utf-8")
            elif tag == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# IMRaD\n" + ("Deep text. " * 450), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.2, "turns": 2, "cost_usd": 3.0, "final_text": "ok"}

        def mock_critic(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float) -> dict[str, Any]:
            prompts_seen[tag] = prompt
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.2, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

        cfg = V3Config(app_dir=app, log_dir=logs, mode="deep")
        meta = V3Orchestrator(cfg, builder_runner=mock_builder, critic_runner=mock_critic, verify_runner=mock_verify).run("Deep test")
        assert meta["mode"] == "deep"
        assert "competing_hypotheses" in prompts_seen["stage1_acquire_eda"]
        assert "bayesian_stacking_weights" in prompts_seen["stage2a_model_calibrate"]
        assert "combine_ensemble_psa" in prompts_seen["stage2b_policy_report"]
        assert meta["stage5_pub_brief_ok"] is True


def test_student_t_log_pred_resists_outlier_collapse() -> None:
    """Student-t interval predictive log-density resists 1-2 outlier strata while still penalizing noise sponges."""
    # H2 is slightly better on 18 regular points, but has 2 extreme 8-sigma outlier strata
    obs = np.full(20, 100.0)
    h1_med = np.full(20, 106.0)
    h2_med = np.full(20, 101.0)
    h2_med[0] = 180.0
    h2_med[1] = 20.0
    sd = np.full(20, 10.0)
    lo1, hi1 = h1_med - 1.96 * sd, h1_med + 1.96 * sd
    lo2, hi2 = h2_med - 1.96 * sd, h2_med + 1.96 * sd

    lp1_g = ensemble.log_pred_from_intervals(obs, h1_med, lo1, hi1, df=None)
    lp2_g = ensemble.log_pred_from_intervals(obs, h2_med, lo2, hi2, df=None)
    lp1_t = ensemble.log_pred_from_intervals(obs, h1_med, lo1, hi1, df=5.0)
    lp2_t = ensemble.log_pred_from_intervals(obs, h2_med, lo2, hi2, df=5.0)

    # Under Gaussian, the two 8-sigma outliers crush H2's total LPD; under Student-t (df=5), H2 retains major stacking weight!
    st_t = ensemble.bayesian_stacking_weights(np.column_stack([lp1_t, lp2_t]), model_names=["H1", "H2"])
    assert st_t["weights"]["H2"] > 0.35, st_t
    assert float(np.sum(lp2_t)) > float(np.sum(lp2_g)) + 20.0

    # Student-t MUST still strictly penalize noise-sponge intervals
    lp_sharp = ensemble.log_pred_from_intervals(obs, obs, obs - 15.0, obs + 15.0, df=5.0)
    lp_sponge = ensemble.log_pred_from_intervals(obs, obs, obs - 300.0, obs + 300.0, df=5.0)
    st_sp = ensemble.bayesian_stacking_weights(np.column_stack([lp_sharp, lp_sponge]), model_names=["Sharp", "Sponge"])
    assert st_sp["weights"]["Sharp"] > 0.99, st_sp

    # Log-scale Student-t also works cleanly and rejects non-positive df
    lp_log = ensemble.log_pred_from_intervals(obs, obs, obs * 0.8, obs * 1.25, log_scale=True, df=5.0)
    assert np.all(np.isfinite(lp_log))
    try:
        ensemble.log_pred_from_intervals(obs, obs, obs - 10.0, obs + 10.0, df=0.0)
        raise AssertionError("expected ValueError for df=0")
    except ValueError:
        pass


def test_deep_mode_monotonic_scaled_repair_caps() -> None:
    """PR-10 regression: Deep Mode repair caps MUST scale monotonically above cumulative spend (never < prev spend)."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        logs = Path(td) / "logs"
        caps_seen: list[tuple[str, float]] = []
        cum = {"usd": 0.0}
        verify_calls = {"n": 0}

        def mock_builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int) -> dict[str, Any]:
            caps_seen.append((tag, budget))
            # Cumulative Claude session spend climbs to $44.07 by Stage 2b (reproducing 5UU5VL3!)
            if tag == "stage1_acquire_eda":
                cum["usd"] = 7.5
            elif tag == "stage2a_model_calibrate":
                cum["usd"] = 20.5
            elif tag == "stage2b_policy_report":
                cum["usd"] = 44.07
            else:
                # Repair stage MUST receive strictly positive headroom above cumulative spend!
                assert budget >= cum["usd"] + 3.0, f"{tag} cap ${budget} <= cum ${cum['usd']}!"
                cum["usd"] += 1.8
            (app / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# IMRaD\n" + ("Deep text. " * 450), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 2, "cost_usd": cum["usd"], "final_text": "ok"}

        def mock_critic(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float) -> dict[str, Any]:
            if tag == "stage4a_critic_math":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.2,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "fix math",
                        "critical_issues": [{"id": "M-01", "severity": "HIGH", "axis": "math_sampler", "claim": "bug", "evidence": "x", "fix": "y"}],
                    }),
                }
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.2, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            verify_calls["n"] += 1
            # Fail first full verification to force stage3_verify_repair_1 right after $44.07 Stage 2b!
            if stage == "full" and verify_calls["n"] == 2:
                return {"stage": stage, "ok": False, "hard_failures": ["synthetic"], "warnings": [], "metrics": {}}
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

        cfg = V3Config(app_dir=app, log_dir=logs, mode="deep", max_verify_repairs=2)
        V3Orchestrator(cfg, builder_runner=mock_builder, critic_runner=mock_critic, verify_runner=mock_verify).run("Deep cap test")
        # Verify monotonic non-decreasing caps across ALL builder stages including Stage 3 and Stage 4a repairs!
        cap_vals = [b for _, b in caps_seen]
        assert cap_vals == sorted(cap_vals), f"Non-monotonic caps: {caps_seen}"
        assert any(t == "stage3_verify_repair_1" and b >= 49.0 for t, b in caps_seen), caps_seen
        assert any(t == "stage4a_critic_repair" and b >= 50.0 for t, b in caps_seen), caps_seen


def test_verifier_multi_hypothesis_parity_and_subvariant_arms() -> None:
    """PR-10 regression: verifier handles multi-hypothesis model_spec params, __H1/__sens subvariants, and task-contract keys."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        out = app / "output"
        out.mkdir(parents=True, exist_ok=True)

        # 1. Multi-hypothesis model_spec.yaml where H1 and H2 both list 'alpha' (different medians!) + task-contract keys
        (out / "calibration.json").write_text(
            json.dumps({"identifiability": {"parameters": {"alpha": {"post_median": 0.25}, "beta": {"post_median": 1.40}}}}),
            encoding="utf-8",
        )
        (out / "model_spec.yaml").write_text(
            "\n".join([
                "geography: Generic Region",
                "paradigm: Competing-hypothesis cohort ensemble",
                "target_population: Under-5 cohort",
                "compartments: [S, I, R]",
                "comparators: [S0, S1]",
                "time_horizon: 10 years",
                "primary_outcomes: [cases, deaths, dalys]",
                "assumptions: [A1]",
                "limitations: [L1]",
                "calibration: {method: AMIS}",
                "parameters:",
                "  H1:",
                "    alpha: {post_median: 0.25}",
                "    beta: {post_median: 1.40}",
                "  H2:",
                "    alpha: {post_median: 0.42}",
                "    beta: {post_median: 1.85}",
            ]),
            encoding="utf-8",
        )
        hard_p: list[str] = []
        warn_p: list[str] = []
        met_p: dict[str, Any] = {}
        verifier.check_cross_file_parity(app, hard_p, warn_p, met_p)
        assert not hard_p, f"Multi-hypothesis parity falsely failed: {hard_p}"

        # Also check task-contract model_spec keys pass all 8/8 slots cleanly
        for fn, body in [
            ("bibliography.json", "{}"), ("calibration_fit.csv", "a\n1\n"), ("scenarios.csv", "a\n1\n"),
            ("sensitivity.json", "{}"), ("answer.json", "{}"), ("report.md", "hi"),
        ]:
            (out / fn).write_text(body, encoding="utf-8")
        (app / "model").mkdir(exist_ok=True)
        (app / "model" / "reproduce.py").write_text("pass\n", encoding="utf-8")
        hard_d: list[str] = []
        warn_d: list[str] = []
        met_d: dict[str, Any] = {}
        verifier.check_deliverables(app, hard_d, warn_d, met_d)
        assert met_d.get("model_spec_slots_valid") == "8/8", (hard_d, met_d)

        # 2. Sub-variant arms (S1 == S1__H1 and S1 == S1__sens_base) allowed; distinct primary arms (S1 == S2) STILL rejected!
        rows_ok = [
            "scenario,metric,perspective,point,ci_low,ci_high",
            "S1,cases,health_system,100,80,120",
            "S1,deaths,health_system,10,8,12",
            "S1,cost,health_system,1000,900,1100",
            "S1__H1,cases,health_system,100,80,120",
            "S1__H1,deaths,health_system,10,8,12",
            "S1__H1,cost,health_system,1000,900,1100",
            "S1__sens_base,cases,health_system,100,80,120",
            "S1__sens_base,deaths,health_system,10,8,12",
            "S1__sens_base,cost,health_system,1000,900,1100",
            "S2,cases,health_system,150,120,180",
            "S2,deaths,health_system,15,12,18",
            "S2,cost,health_system,1500,1300,1700",
        ]
        (out / "scenarios.csv").write_text("\n".join(rows_ok) + "\n", encoding="utf-8")
        hard_s: list[str] = []
        verifier.check_invariants_and_policy(app, hard_s, [], {})
        assert not hard_s, f"Sub-variant arms falsely flagged: {hard_s}"

        rows_bad = rows_ok[:-3] + [
            "S2,cases,health_system,100,80,120",
            "S2,deaths,health_system,10,8,12",
            "S2,cost,health_system,1000,900,1100",
        ]
        (out / "scenarios.csv").write_text("\n".join(rows_bad) + "\n", encoding="utf-8")
        hard_bad: list[str] = []
        verifier.check_invariants_and_policy(app, hard_bad, [], {})
        assert any("collapsed/duplicate" in h for h in hard_bad), hard_bad


def test_zero_domain_literals_in_ensemble() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    txt = (REPO_ROOT / "v3" / "lib" / "ensemble.py").read_text(encoding="utf-8")
    m = forbidden.search(txt)
    assert m is None, f"Forbidden domain literal {m.group(0)!r} found in v3/lib/ensemble.py"


def run_self_tests() -> None:
    tests = [
        test_bayesian_stacking_Recovers_optimal_mixture,
        test_stacking_penalizes_noise_sponge,
        test_student_t_log_pred_resists_outlier_collapse,
        test_structural_variance_decomposition_and_ensemble_psa,
        test_deep_mode_orchestrator_wiring,
        test_deep_mode_monotonic_scaled_repair_caps,
        test_verifier_multi_hypothesis_parity_and_subvariant_arms,
        test_zero_domain_literals_in_ensemble,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_ensemble: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
