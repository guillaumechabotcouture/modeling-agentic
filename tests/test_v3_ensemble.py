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

        cfg = V3Config(app_dir=app, log_dir=logs, mode="deep", consortium_boxloop=False, max_verify_repairs=2)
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
        warn_bad: list[str] = []
        verifier.check_invariants_and_policy(app, hard_bad, warn_bad, {})
        # v4.7.0 Bucket C pruning: collapsed/duplicate arm check demoted to warning for Stage 4b critic.
        assert any("identical policy strategy arm" in w for w in warn_bad), (hard_bad, warn_bad)


def test_fold_ess_gated_stacking_and_collapse_protection() -> None:
    """v3.2 regression: degenerate rolling-origin folds (ESS < 50) must NOT collapse stacking to 1.0/0.0."""
    # Rows 0-3 are degenerate folds (ESS=2) favoring H2; rows 4-9 are well-sampled folds (ESS=200) favoring H1/H2 mix
    L = np.array([
        [-30.0, -2.0],
        [-28.0, -2.1],
        [-31.0, -1.9],
        [-29.0, -2.0],
        [-2.0, -4.0],
        [-2.1, -3.8],
        [-3.5, -2.2],
        [-2.0, -3.9],
        [-3.4, -2.3],
        [-2.2, -3.7],
    ])
    fold_ess = np.array([
        [2.0, 200.0],
        [3.5, 180.0],
        [4.0, 210.0],
        [1.8, 190.0],
        [180.0, 220.0],
        [170.0, 210.0],
        [195.0, 205.0],
        [160.0, 190.0],
        [185.0, 215.0],
        [175.0, 200.0],
    ])
    # Without fold_ess filtering, the 4 degenerate rows distort stacking heavily toward H2
    st_raw = ensemble.bayesian_stacking_weights(L, model_names=["H1", "H2"])
    # With fold_ess filtering (min_fold_ess=50), the 4 degenerate rows are excluded -> H1 gets >0.55 weight!
    st_filt = ensemble.bayesian_stacking_weights(L, model_names=["H1", "H2"], fold_ess=fold_ess, min_fold_ess=50.0)
    assert st_filt["n_degenerate_rows_excluded"] == 4
    assert st_filt["n_rows_used"] == 6
    assert st_filt["min_fold_ess_observed"] == 1.8
    assert st_filt["weights"]["H1"] > 0.55 and st_filt["weights"]["H1"] > st_raw["weights"]["H1"] + 0.25

    # When ALL folds are degenerate (ESS=2), fall back to benchmark_pass_rates instead of 1.0/0.0 collapse!
    st_all_deg = ensemble.bayesian_stacking_weights(
        L[:4],
        model_names=["H1", "H2"],
        fold_ess=fold_ess[:4],
        min_fold_ess=50.0,
        benchmark_pass_rates={"H1": 12 / 13, "H2": 11 / 13},
    )
    assert st_all_deg["stacking_reliability"] == "degraded_low_fold_ess"
    assert st_all_deg["weights"]["H1"] > 0.50 and st_all_deg["effective_n_models"] > 1.9

    # min_weight_floor enforces simplex lower bound cleanly
    st_fl = ensemble.bayesian_stacking_weights(L[:4], model_names=["H1", "H2"], min_weight_floor=0.15)
    assert st_fl["weights"]["H1"] >= 0.1499 and abs(sum(st_fl["weights"].values()) - 1.0) < 1e-3

    # Collapse warning fires when 1.0 weight goes to a mechanistically weaker model
    st_warn = ensemble.bayesian_stacking_weights(
        L[:4], model_names=["H1", "H2"], benchmark_pass_rates={"H1": 0.95, "H2": 0.75}
    )
    assert "stacking_collapse_warning" in st_warn
    assert st_warn["regularized_weights"]["H1"] > 0.04


def test_v32_verifier_gates_and_timeout_guard() -> None:
    """v3.2 regression: companion _h1/_h2 dedup, degenerate fold-ESS gate, holdout-honesty, deliverables & timeout guard."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        out = app / "output"
        mod = app / "model"
        out.mkdir(parents=True, exist_ok=True)
        mod.mkdir(parents=True, exist_ok=True)

        # 1. Companion _h1/_h2 streams deduplicated when primary stacked stream exists; degenerate fold ESS < 25 hard-fails
        cal_csv = [
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
            "2016,ALL,cases,train,100,102,80,125",
            "2017,ALL,cases,train,110,108,85,130",
            "2018,ALL,cases,train,90,92,70,115",
            "2019,ALL,cases,train,130,126,95,155",
            "2020,ALL,cases,train,80,82,60,105",
            "2023,ALL,cases,holdout,100,98,75,125",
            # Companion H1 stream with terrible holdout should NOT distort primary stacked holdout_wape!
            "2023,ALL,cases_h1,holdout,100,900,500,1400",
        ]
        (out / "calibration_fit.csv").write_text("\n".join(cal_csv) + "\n", encoding="utf-8")
        (out / "calibration.json").write_text(
            json.dumps({
                "ess": 850.0,
                "rhat_max": 1.01,
                "identifiability": {"n_free_params": 2, "n_train_obs": 5, "obs_per_param": 2.5, "parameters": {}},
                "ensemble_stacking": {
                    "weights": {"h1": 0.0, "h2": 1.0},
                    "effective_n_models": 1.0,
                    "min_fold_ess_observed": 2.0,
                },
            }),
            encoding="utf-8",
        )
        hard_c: list[str] = []
        warn_c: list[str] = []
        met_c: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard_c, warn_c, met_c)
        assert met_c["holdout_wape"] < 0.05, f"Companion _h1 contaminated primary holdout WAPE: {met_c}"
        assert met_c.get("n_companion_hypothesis_streams_deduped") == 1
        assert any("degenerate rolling-origin stacking collapse" in h for h in hard_c), hard_c

        # 2. Holdout honesty + required_deliverables checks in check_report_audit
        (mod / "holdout_evaluations_log.json").write_text(json.dumps([{"look": 1}, {"look": 2}, {"look": 3}]), encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            "required_deliverables:\n  - id: fork_a\n    artifact: output/missing_fork.csv\n",
            encoding="utf-8",
        )
        (out / "report.md").write_text(
            ("# Report\n" + ("Detailed quantitative analysis text. " * 250) +
             "\nThe model was evaluated on a strictly untouched holdout set. Secondary fork was not implemented.\n"),
            encoding="utf-8",
        )
        (out / "bibliography.json").write_text(
            json.dumps({"papers": [{"id": "p1"}, {"id": "p2"}, {"id": "p3"}], "parameters": [{"value": 1, "source": "s"}] * 4}),
            encoding="utf-8",
        )
        (out / "answer.json").write_text(json.dumps({"headline": 1, "holdout_looks": 1}), encoding="utf-8")
        hard_r: list[str] = []
        warn_r: list[str] = []
        verifier.check_report_audit(app, hard_r, warn_r, {})
        # v4.7.0 Bucket C pruning: prose regex on report.md retired; structured answer.json holdout_looks contradiction & missing deliverable still hard-fail!
        assert any("contradicting authoritative audit count 3" in h for h in hard_r), hard_r
        assert any("required_deliverables artifact(s) missing" in h for h in hard_r), hard_r
        assert any("not implemented / omitted from code" in w for w in warn_r), warn_r

        # 3. Orchestrator Deep Mode timeout guard & 1800s cal repair timeout
        logs = Path(td) / "logs"
        seen_prompts: dict[str, str] = {}
        seen_tmo: dict[str, int] = {}

        def mock_builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int) -> dict[str, Any]:
            seen_prompts[tag] = prompt
            seen_tmo[tag] = timeout_s
            timed_out = (tag == "stage2a_cal_repair_1")
            if tag == "stage5_publish_imrad":
                (out / "publication_brief.md").write_text("# Brief\n" + ("Summary. " * 450), encoding="utf-8")
            return {"rc": 143 if timed_out else 0, "timed_out": timed_out, "seconds": 0.1, "turns": 0 if timed_out else 2, "cost_usd": 0.0 if timed_out else 5.0, "final_text": "ok"}

        def mock_critic(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float) -> dict[str, Any]:
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        cal_v = {"n": 0}

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            if stage == "cal":
                cal_v["n"] += 1
                return {"stage": "cal", "ok": cal_v["n"] >= 3, "hard_failures": [] if cal_v["n"] >= 3 else ["cal_err"], "warnings": [], "metrics": {}}
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

        cfg = V3Config(app_dir=app, log_dir=logs, mode="deep", max_verify_repairs=1)
        V3Orchestrator(cfg, builder_runner=mock_builder, critic_runner=mock_critic, verify_runner=mock_verify).run("Timeout guard test")
        assert seen_tmo["stage2a_cal_repair_1"] is None
        assert seen_tmo["stage2a_cal_repair_2"] is None
        assert "IMPORTANT CONTINUATION HANDOFF" in seen_prompts["stage2a_cal_repair_2"]


def test_rolling_origin_collapse_and_credibility_figure_discovery() -> None:
    """v3.2.1 regression: rolling-origin zero-collapse & high WAPE hard-fail; Stage 2a.5 critic sees fig1 + fig2."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        out = app / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "calibration.json").write_text(
            json.dumps({
                "ess": 900.0,
                "rhat_max": 1.01,
                "identifiability": {"n_free_params": 2, "n_train_obs": 6, "obs_per_param": 3.0, "parameters": {}},
            }),
            encoding="utf-8",
        )
        # 1. Collapsed rolling-origin forecasts (4/5 non-zero rows <= 10% of obs, rolling WAPE > 0.75) -> HARD FAIL!
        bad_rows = [
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
            "2016,ALL,cases,train,100,98,80,120",
            "2017,ALL,cases,train,110,108,85,130",
            "2018,ALL,cases,train,95,97,75,118",
            "2019,ALL,cases,train,120,118,95,142",
            "2020,ALL,cases,train,85,88,68,108",
            "2023,ALL,cases,holdout,100,95,75,120",
            "2019,ALL,cases,rolling_origin,120,2,0,12",
            "2020,ALL,cases,rolling_origin,85,1,0,9",
            "2021,ALL,cases,rolling_origin,90,3,0,15",
            "2022,ALL,cases,rolling_origin,110,4,0,18",
            "2023,ALL,cases,rolling_origin,100,80,55,115",
        ]
        (out / "calibration_fit.csv").write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
        hard_b: list[str] = []
        warn_b: list[str] = []
        met_b: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard_b, warn_b, met_b)
        assert met_b.get("rolling_origin_zero_collapse_frac", 0.0) >= 0.79, met_b
        assert met_b.get("rolling_origin_wape", 0.0) > 0.75, met_b
        assert any("rolling-origin forecast collapse" in h for h in hard_b), hard_b
        assert any("poor rolling-origin out-of-sample calibration" in h for h in hard_b), hard_b

        # 2. Well-calibrated rolling-origin forecasts -> ZERO rolling-origin hard failures or warnings!
        good_rows = bad_rows[:7] + [
            "2019,ALL,cases,rolling_origin,120,112,85,140",
            "2020,ALL,cases,rolling_origin,85,90,65,115",
            "2021,ALL,cases,rolling_origin,90,84,62,110",
            "2022,ALL,cases,rolling_origin,110,104,80,132",
            "2023,ALL,cases,rolling_origin,100,96,74,122",
        ]
        (out / "calibration_fit.csv").write_text("\n".join(good_rows) + "\n", encoding="utf-8")
        hard_g: list[str] = []
        warn_g: list[str] = []
        met_g: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard_g, warn_g, met_g)
        assert not any("rolling-origin" in h for h in hard_g), hard_g
        assert not any("rolling-origin" in w for w in warn_g), warn_g
        assert met_g.get("rolling_origin_zero_collapse_frac") == 0.0
        assert met_g.get("rolling_origin_wape", 1.0) < 0.15

        # 3. Stage 2a.5 visual critic helper discovers BOTH fig1_data_and_fit.png and fig2_model_credibility.png
        for fn in ("fig1_data_and_fit.png", "fig2_model_credibility.png", "fig4_ce_frontier.png"):
            (out / fn).write_bytes(b"\x89PNG\r\n\x1a\n")
        orch = V3Orchestrator(V3Config(app_dir=app, log_dir=Path(td) / "logs", mode="deep"))
        cal_pngs = [Path(p).name for p in orch._find_output_pngs(cal_only=True)]
        assert "fig1_data_and_fit.png" in cal_pngs and "fig2_model_credibility.png" in cal_pngs, cal_pngs
        assert "fig4_ce_frontier.png" not in cal_pngs, cal_pngs


def test_v322_fixes_codex_timeout_splits_autocorr_and_lop() -> None:
    """v3.2.2 regression: Codex approval_policy=never, Claude Bash timeout env, rolling_fold* splits, lag-1 autocorr, & LOP."""
    from v3.adapters import claude_cli, codex_cli

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        seen_cmd: list[str] = []
        seen_env: dict[str, str] = {}

        def fake_codex_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
            seen_cmd[:] = list(cmd)
            return 0, [
                'Rejected("approval request failed")',
                '{"type":"item.completed","item":{"type":"command_execution","exit_code":1,"aggregated_output":"bwrap: No permissions to create a new namespace"}}',
                '{"type":"item.completed","item":{"type":"command_execution","exit_code":0,"aggregated_output":"ok"}}',
                '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}',
            ], False

        orig_ro_sup = codex_cli._read_only_sandbox_supported
        orig_which = codex_cli.shutil.which
        try:
            codex_cli._read_only_sandbox_supported = lambda: True
            codex_cli.shutil.which = lambda name, *a, **kw: "/usr/bin/codex-linux-sandbox" if name == "codex-linux-sandbox" else orig_which(name, *a, **kw)
            r_cx = codex_cli.run_codex(
                "audit", model="gpt-5.4", cwd=tmp, codex_home=tmp / "cx", log_path=tmp / "cx.log",
                read_only=True, popen_fn=fake_codex_popen,
            )
            assert "--sandbox" in seen_cmd and "read-only" in seen_cmd
            assert "-c" in seen_cmd and 'approval_policy="never"' in seen_cmd, seen_cmd
            assert r_cx["tool_rejections"] == 2, r_cx
            assert r_cx["commands_executed"] == 2 and r_cx["commands_failed"] == 1, r_cx

            # Unprivileged Linux container fallback: bypasses bwrap and enforces SHA-256 read-only guard!
            ws_ro = tmp / "ws_ro"
            ws_ro.mkdir()
            (ws_ro / "model.py").write_text("x = 1\n", encoding="utf-8")

            def fake_codex_container_clean(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
                seen_cmd[:] = list(cmd)
                return 0, ['{"type":"item.completed","item":{"type":"command_execution","exit_code":0}}'], False

            codex_cli._read_only_sandbox_supported = lambda: False
            r_ct = codex_cli.run_codex(
                "audit", model="gpt-5.4", cwd=ws_ro, codex_home=tmp / "cx2", log_path=tmp / "cx2.log",
                read_only=True, popen_fn=fake_codex_container_clean,
            )
            assert "--dangerously-bypass-approvals-and-sandbox" in seen_cmd and "--sandbox" not in seen_cmd, seen_cmd
            assert r_ct["read_only_mutations"] == [] and r_ct["commands_executed"] == 1 and r_ct["commands_failed"] == 0

            def fake_codex_container_mutates(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
                (Path(cwd) / "model.py").write_text("x = 999\n", encoding="utf-8")
                return 0, [], False

            r_mut = codex_cli.run_codex(
                "audit", model="gpt-5.4", cwd=ws_ro, codex_home=tmp / "cx3", log_path=tmp / "cx3.log",
                read_only=True, popen_fn=fake_codex_container_mutates,
            )
            assert r_mut["read_only_mutations"] == ["model.py"], r_mut
        finally:
            codex_cli._read_only_sandbox_supported = orig_ro_sup
            codex_cli.shutil.which = orig_which

        def fake_claude_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
            seen_env.update(env)
            return 0, ['{"type":"result","result":"done","num_turns":1,"total_cost_usd":0.1}'], False

        claude_cli.run_claude(
            "work", model="claude-sonnet-4-6", cwd=tmp, cfg_dir=tmp / "cl_cfg", log_path=tmp / "cl.log",
            popen_fn=fake_claude_popen,
        )
        assert seen_env.get("BASH_DEFAULT_TIMEOUT_MS") == "600000"
        assert seen_env.get("BASH_MAX_TIMEOUT_MS") == "1800000"

        # Rolling-fold split naming (rolling_fold1/rolling_fold2) + high training residual autocorr warning
        app = tmp / "app"
        out = app / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "calibration.json").write_text(
            json.dumps({
                "ess": 600.0, "rhat_max": 1.01,
                "identifiability": {"n_free_params": 2, "n_train_obs": 6, "obs_per_param": 3.0, "parameters": {}},
            }),
            encoding="utf-8",
        )
        cal_rows = [
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
            "2016,ALL,cases,train,100,60,45,80",
            "2017,ALL,cases,train,120,65,50,85",
            "2018,ALL,cases,train,140,70,55,90",
            "2019,ALL,cases,train,160,75,60,95",
            "2020,ALL,cases,train,180,80,65,100",
            "2021,ALL,cases,train,200,85,70,105",
            "2022,ALL,cases,holdout,210,195,160,235",
            "2019,ALL,cases,rolling_fold1,160,2,0,10",
            "2020,ALL,cases,rolling_fold1,180,3,0,12",
            "2021,ALL,cases,rolling_fold2,200,4,0,14",
            "2022,ALL,cases,rolling_fold2,210,5,0,16",
        ]
        (out / "calibration_fit.csv").write_text("\n".join(cal_rows) + "\n", encoding="utf-8")
        hard_v: list[str] = []
        warn_v: list[str] = []
        met_v: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard_v, warn_v, met_v)
        assert met_v.get("rolling_origin_zero_collapse_frac") == 1.0, met_v
        assert any("rolling-origin forecast collapse" in h for h in hard_v), hard_v
        assert met_v.get("train_max_abs_lag1_autocorr", 0.0) >= 0.80, met_v
        assert any("autocorrelation" in w for w in warn_v), warn_v

    # Equal-weight LOP concordance in combine_ensemble_psa: skewed 0.90/0.10 stacked weights diverge from 50/50 LOP!
    D = 200
    c_h1 = np.column_stack([np.zeros(D), np.full(D, 100.0), np.full(D, 100.0)])
    e_h1 = np.column_stack([np.zeros(D), np.full(D, 3.0), np.full(D, 2.0)])  # H1 prefers S1 (+1000)
    c_h2 = np.column_stack([np.zeros(D), np.full(D, 100.0), np.full(D, 100.0)])
    e_h2 = np.column_stack([np.zeros(D), np.full(D, 0.5), np.full(D, 4.0)])  # H2 strongly prefers S2 (+3500)
    comb_div = ensemble.combine_ensemble_psa(
        ["SOC", "S1", "S2"], {"H1": c_h1, "H2": c_h2}, {"H1": e_h1, "H2": e_h2},
        {"H1": 0.90, "H2": 0.10}, wtp_grid=[1000.0], headline_wtp=1000.0,
    )
    assert comb_div["ensemble_optimal_strategy"] == "S1", comb_div
    assert comb_div["equal_weight_lop_optimal_strategy"] == "S2", comb_div
    assert comb_div["lop_agrees_with_stacked"] is False
    assert comb_div["lop_regret_of_stacked_opt"] > 1000.0

    comb_same = ensemble.combine_ensemble_psa(
        ["SOC", "S1", "S2"], {"H1": c_h1, "H2": c_h2}, {"H1": e_h1, "H2": e_h2},
        {"H1": 0.50, "H2": 0.50}, wtp_grid=[1000.0], headline_wtp=1000.0,
    )
    assert comb_same["lop_agrees_with_stacked"] is True and comb_same["lop_regret_of_stacked_opt"] == 0.0

    # v3.2.3 Stage 4b secondary-arm, portfolio-nesting & sensitivity parity checks present in signoff prompt
    from v3.prompts import templates
    assert "Secondary-Arm, Portfolio-Nesting & Sensitivity-Code Parity" in templates.CRITIC_SIGNOFF_PROMPT
    assert "Horizon truncation & scale/reference parity" in templates.CRITIC_SIGNOFF_PROMPT
    assert "abrupt exogenous regime/disruption breaks" in templates.STAGE1_PROMPT

    # v3.3.0 Lesson 2: decoupled_mechanism_fork_summary prevents surveillance stacking transfer onto unobserved MoA
    fk_c = {
        "disease_modifying": np.tile([0.0, 10.0, 50.0], (20, 1)),
        "infection_blocking": np.tile([0.0, 10.0, 50.0], (20, 1)),
    }
    fk_e = {
        "disease_modifying": np.tile([0.0, 0.022, 0.022], (20, 1)),   # NMB at 1000: [0, +12, -28] -> opt S1
        "infection_blocking": np.tile([0.0, 0.032, 0.095], (20, 1)),  # NMB at 1000: [0, +22, +45] -> opt S2
    }
    dm = ensemble.decoupled_mechanism_fork_summary(
        ["SOC", "S1_targeted", "S2_universal"], fk_c, fk_e, headline_wtp=1000.0
    )
    assert dm["weighting_policy"] == "orthogonal_equal_weight_no_surveillance_transfer"
    assert dm["unanimous_fork_concordance"] is False
    assert dm["minimax_regret_strategy"] == "S1_targeted", dm
    assert dm["equal_weight_optimal_strategy"] == "S1_targeted", dm
    # v3.3.0 prompt invariants
    assert "free_run_vs_filtered_audit" in templates.STAGE2A_PROMPT
    assert "decoupled_mechanism_fork_summary" in templates.DEEP_STAGE2B_ADDENDUM
    assert "Data Forensics, Contradictions & Vintage Reconciliation Table" in templates.STAGE2B_PROMPT
    assert "compartment/lineage scope" in templates.SPEC_MATH_PROMPT


def test_zero_domain_literals_in_ensemble() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|wpv1|cvdpv2|bopv|fipv|"
        r"lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|afghanistan|brazil)\b",
        re.I,
    )
    for rel in ("v3/lib/ensemble.py", "v3/lib/acquire.py", "v3/lib/calib.py", "v3/verifier.py", "v3/orchestrator.py", "v3/consortium.py", "v3/snapshots.py", "v3/prompts/templates.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"


def run_self_tests() -> None:
    tests = [
        test_bayesian_stacking_Recovers_optimal_mixture,
        test_stacking_penalizes_noise_sponge,
        test_student_t_log_pred_resists_outlier_collapse,
        test_fold_ess_gated_stacking_and_collapse_protection,
        test_structural_variance_decomposition_and_ensemble_psa,
        test_deep_mode_orchestrator_wiring,
        test_deep_mode_monotonic_scaled_repair_caps,
        test_verifier_multi_hypothesis_parity_and_subvariant_arms,
        test_v32_verifier_gates_and_timeout_guard,
        test_rolling_origin_collapse_and_credibility_figure_discovery,
        test_v322_fixes_codex_timeout_splits_autocorr_and_lop,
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
