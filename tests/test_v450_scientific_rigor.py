"""Unit, adversarial, and integration tests for v4.5.0 scientific rigor & epistemic hygiene:
- Issue #531: Burn-in equilibrium & production-dt stationarity + dt-halving invariance checks
- Issue #532: Prior-vs-posterior tension flags, physical ordering constraints, fixed-param provenance
- Issue #533: physics_memo-to-code conformance prompts, contracted-sweep zero-variance gate, post-hoc achievability
- Issue #534: Program-conditioned holdout validation & failed-validation headline ICER suppression
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import v3
from v3._verifier.calibration import (
    _audit_burnin_equilibrium,
    _audit_holdout_streams,
    _audit_identifiability_and_saturation,
    _audit_parameter_ordering,
    _audit_step_halving,
)
from v3._verifier.common import (
    STRUCTURAL_REPAIR_CODES,
    _audit_contracted_sweep_variance,
    classify_hard_failure_code,
)
from v3._verifier.policy import (
    check_deliverables,
    check_publication_brief_honesty,
    check_report_audit,
)
from tests.test_v3_verifier import _write_valid_workspace
from v3 import holdout_seal
from v3.lib.calib import (
    PriorSpec,
    check_burnin_equilibrium,
    check_parameter_ordering,
    check_step_halving_convergence,
    identifiability_report,
)
from v3.orchestrator import V3Orchestrator
from v3.prompts import templates
from v3.snapshots import _CRITICAL_TECHNICAL_HARD_CODES


# ---------------------------------------------------------------------------
# Issue #531 — Burn-in equilibrium & timestep (dt) invariance
# ---------------------------------------------------------------------------

def test_issue_531_check_burnin_equilibrium_stationary_and_drift():
    # Stationary trajectory passes (dict & callable forms)
    stat_traj = {"prevalence": np.linspace(0.1000, 0.1008, 40), "incidence": np.full(40, 25.0)}
    res_ok = check_burnin_equilibrium(stat_traj, dt_prod=1.0 / 12.0, dt_burnin=1.0 / 12.0)
    assert res_ok["passed"] is True
    assert res_ok["burnin_dt_matches_prod_dt"] is True
    assert res_ok["burnin_stationarity_max_rel_drift"] < 0.01

    res_fn = check_burnin_equilibrium(lambda dt: {"prev": [0.20, 0.201, 0.2005]}, dt_prod=0.05)
    assert res_fn["passed"] is True
    assert res_fn["burnin_dt_matches_prod_dt"] is True

    # 75% transient drift fails
    drift_traj = {"incidence": np.linspace(100.0, 25.0, 20)}
    res_bad = check_burnin_equilibrium(drift_traj, dt_prod=0.05, dt_burnin=0.05)
    assert res_bad["passed"] is False
    assert res_bad["burnin_stationarity_max_rel_drift"] >= 0.74

    # Non-monotonic oscillation where start == end STILL fails (range drift)
    osc_traj = {"incidence": [10.0, 25.0, 10.0]}
    res_osc = check_burnin_equilibrium(osc_traj, dt_prod=0.05, dt_burnin=0.05)
    assert res_osc["passed"] is False
    assert res_osc["burnin_stationarity_max_rel_drift"] == pytest.approx(0.6, abs=1e-4)

    # Coarse burn-in dt != prod dt fails without verified dt_halving <= 2%
    res_dt_fail = check_burnin_equilibrium(stat_traj, dt_prod=0.05, dt_burnin=0.25)
    assert res_dt_fail["burnin_dt_matches_prod_dt"] is False
    assert res_dt_fail["passed"] is False

    # Coarse burn-in dt != prod dt passes helper when dt_halving <= 2% supplied
    res_dt_ok = check_burnin_equilibrium(
        stat_traj, dt_prod=0.05, dt_burnin=0.25, dt_halving_max_rel_diff=0.004
    )
    assert res_dt_ok["burnin_dt_matches_prod_dt"] is False
    assert res_dt_ok["passed"] is True

    # Non-stationary justification requires substantive prose (>= 15 chars, >= 3 words)
    res_ns_short = check_burnin_equilibrium(
        drift_traj, dt_prod=0.05, dt_burnin=0.05,
        non_stationary_justified=True, non_stationary_justification="short",
    )
    assert res_ns_short["passed"] is False
    res_ns_ok = check_burnin_equilibrium(
        drift_traj, dt_prod=0.05, dt_burnin=0.05,
        non_stationary_justified=True,
        non_stationary_justification="Active historical epidemic expansion prior to t0 documented in baseline census",
    )
    assert res_ns_ok["passed"] is True


def test_issue_531_verifier_burnin_host_recomputation_and_dt_halving(tmp_path: Path):
    # Spoofed passed=True + spoofed max_rel_drift_tol=0.90 still caught via per_metric recomputation
    cal_spoof = {
        "burnin_equilibrium": {
            "passed": True,
            "burnin_stationarity_max_rel_drift": 0.005,
            "max_rel_drift_tol": 0.90,
            "dt_prod": 0.05,
            "dt_burnin": 0.05,
            "per_metric": {"cases": {"start": 100.0, "end": 25.0, "min": 25.0, "max": 100.0}},
        }
    }
    hard, warn, metrics = [], [], {}
    _audit_burnin_equilibrium(cal_spoof, tmp_path, hard, warn, metrics, stage="cal")
    assert any("BURNIN_NON_EQUILIBRIUM" in h for h in hard)
    assert "BURNIN_NON_EQUILIBRIUM" in {classify_hard_failure_code(h) for h in hard}
    assert metrics["burnin_stationarity_max_rel_drift"] >= 0.74

    # dt mismatch hard-fails without dt_halving <= 2%, warns when dt_halving <= 2%
    cal_dt = {
        "burnin_equilibrium": {
            "passed": True,
            "burnin_stationarity_max_rel_drift": 0.005,
            "dt_prod": 0.05,
            "dt_burnin": 0.25,
            "burnin_dt_matches_prod_dt": False,
        }
    }
    h1, w1, m1 = [], [], {}
    _audit_burnin_equilibrium(cal_dt, tmp_path, h1, w1, m1, stage="cal")
    assert any("BURNIN_NON_EQUILIBRIUM" in h for h in h1)

    h2, w2, m2 = [], [], {"dt_halving_max_rel_diff": 0.005}
    _audit_burnin_equilibrium(cal_dt, tmp_path, h2, w2, m2, stage="cal")
    assert not h2
    assert any("burnin_dt_matches_prod_dt=False" in w for w in w2)

    # Step-halving emits dt_halving_max_rel_diff & warns when > 1%
    sh = check_step_halving_convergence(
        lambda dt: {"burden": 100.0 + (2.0 if dt > 0.06 else 0.0)},
        dt_base=0.1, rtol=0.05,
    )
    assert sh["dt_halving_max_rel_diff"] == pytest.approx(2.0 / 102.0, abs=1e-4)
    h3, w3, m3 = [], [], {}
    _audit_step_halving({"numerical_integrity": sh}, tmp_path, {}, h3, w3, m3)
    assert not h3
    assert m3["dt_halving_max_rel_diff"] == pytest.approx(2.0 / 102.0, abs=1e-4)
    assert any("dt_halving_max_rel_diff" in w for w in w3)

    # Legacy workspace without burnin_equilibrium stays clean; v4.5+ workspace warns in stage="cal"
    h4, w4, m4 = [], [], {}
    _audit_burnin_equilibrium({}, tmp_path, h4, w4, m4, stage="cal")
    assert not h4 and not w4
    (tmp_path / "v3_run_meta.json").write_text(json.dumps({"version": "4.5.0"}), encoding="utf-8")
    h5, w5, m5 = [], [], {}
    _audit_burnin_equilibrium({}, tmp_path, h5, w5, m5, stage="cal")
    assert not h5
    assert any("burnin_equilibrium" in w for w in w5)


# ---------------------------------------------------------------------------
# Issue #532 — Prior-vs-posterior tension, physical ordering, provenance
# ---------------------------------------------------------------------------

def test_issue_532_identifiability_report_tension_and_no_false_prior_dominated():
    rng = np.random.default_rng(7)
    priors = [
        PriorSpec("shifted_param", "normal", 0.50, 0.10, lo=0.0, hi=2.0),
        PriorSpec("moderate_shift", "normal", 0.50, 0.10, lo=0.0, hi=2.0),
        PriorSpec("nuisance_param", "normal", 0.50, 0.10, lo=0.0, hi=2.0),
    ]
    n = 4000
    prior_draws = {
        "shifted_param": rng.normal(0.50, 0.10, n),
        "moderate_shift": rng.normal(0.50, 0.10, n),
        "nuisance_param": rng.normal(0.50, 0.10, n),
    }
    # shifted_param has SAME SD as prior (contraction ~ 0) but shifted +4 SDs!
    # moderate_shift has SAME SD as prior but shifted +1.8 SDs.
    # nuisance_param is unchanged from prior.
    post_draws = {
        "shifted_param": rng.normal(0.90, 0.10, n),
        "moderate_shift": rng.normal(0.68, 0.10, n),
        "nuisance_param": rng.normal(0.50, 0.10, n),
    }
    rep = identifiability_report(priors, prior_draws, post_draws, np.ones(n), n_train_obs=30)
    sp = rep["parameters"]["shifted_param"]
    assert sp["z_shift"] > 3.5
    assert sp["outside_prior_95_frac"] > 0.90
    assert sp["prior_posterior_tension"] is True
    assert sp["identifiability"] == "data_constrained"
    assert "shifted_param" not in rep["prior_dominated_params"]
    assert "shifted_param" in rep["prior_tension_params"]
    assert rep["n_prior_tension"] == 1

    mp = rep["parameters"]["moderate_shift"]
    assert 1.5 < mp["z_shift"] < 2.5
    assert mp["prior_posterior_tension"] is False
    assert mp["identifiability"] == "partially_identified"
    assert "moderate_shift" not in rep["prior_dominated_params"]

    np_rec = rep["parameters"]["nuisance_param"]
    assert np_rec["prior_posterior_tension"] is False
    assert np_rec["identifiability"] == "prior_dominated"
    assert "nuisance_param" in rep["prior_dominated_params"]


def test_issue_532_verifier_tension_host_recomp_and_report_disclosure(tmp_path: Path):
    cal_doc = {
        "identifiability": {
            "fraction_prior_dominated": 0.5,
            "prior_dominated_params": ["theta_a"],
            "boundary_hits": [],
            "parameters": {
                # Deliberately omit z_shift and mislabel prior_dominated to verify host recomputation
                "theta_a": {
                    "prior_mean": 0.50,
                    "prior_sd": 0.10,
                    "post_mean": 0.92,
                    "post_median": 0.92,
                    "post_sd": 0.09,
                    "identifiability": "prior_dominated",
                }
            },
        }
    }
    hard, warn, metrics = [], [], {}
    _audit_identifiability_and_saturation(cal_doc, tmp_path, [], [], [], None, None, hard, warn, metrics)
    assert not hard
    assert any("PRIOR_POSTERIOR_TENSION" in w for w in warn)
    assert any("mislabeled location-shifted" in w for w in warn)
    assert "PRIOR_POSTERIOR_TENSION" in {classify_hard_failure_code(w) for w in warn}
    assert metrics["prior_posterior_tension_params"][0]["name"] == "theta_a"
    assert metrics["prior_posterior_tension_params"][0]["z_shift"] == pytest.approx(4.2, abs=0.05)

    # report.md audit flags missing explanation, clears once discussed
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("# Report\nEverything fit well without mentioning parameters.\n", encoding="utf-8")
    h_r, w_r = [], []
    check_report_audit(tmp_path, h_r, w_r, metrics)
    assert any("PRIOR_POSTERIOR_TENSION" in w for w in w_r)

    (out_dir / "report.md").write_text(
        "# Report\nParameter `theta_a` exhibited prior-posterior tension (z-shift = 4.2) driven by under-reporting in early surveillance.\n",
        encoding="utf-8",
    )
    h_r2, w_r2 = [], []
    check_report_audit(tmp_path, h_r2, w_r2, metrics)
    assert not any("PRIOR_POSTERIOR_TENSION" in w for w in w_r2)


def test_issue_532_parameter_ordering_helper_and_verifier_gate(tmp_path: Path):
    good = {"rate_low": [0.1, 0.2, 0.3, 0.4], "rate_high": [0.5, 0.6, 0.7, 0.8]}
    r_ok = check_parameter_ordering(good, ["rate_low < rate_high"])
    assert r_ok["passed"] is True
    assert r_ok["n_violated"] == 0

    bad = {"rate_low": [0.1, 0.9, 0.3, 0.4], "rate_high": [0.5, 0.6, 0.7, 0.8]}
    r_bad = check_parameter_ordering(bad, [{"lhs": "rate_low", "op": "<", "rhs": "rate_high"}], weights=[0.1, 0.7, 0.1, 0.1])
    assert r_bad["passed"] is False
    assert r_bad["constraints"][0]["violation_count"] == 1
    assert r_bad["constraints"][0]["violation_frac"] == pytest.approx(0.7, abs=1e-6)

    # Rejects arbitrary code / non-identifier strings (no eval)
    with pytest.raises(ValueError):
        check_parameter_ordering(good, ["__import__('os').system('echo x') < rate_high"])

    # Verifier independently audits contract-declared constraints against frozen .npz draws and medians
    (tmp_path / "decision_contract.yaml").write_text(
        yaml.safe_dump({"parameter_ordering_constraints": ["rate_low < rate_high"]}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "posterior_draws.npz", rate_low=np.array([0.8, 0.9, 0.7, 0.85]), rate_high=np.array([0.4, 0.5, 0.3, 0.45]))
    cal_doc = {
        "identifiability": {
            "parameters": {
                "rate_low": {"post_median": 0.82},
                "rate_high": {"post_median": 0.42},
            }
        }
    }
    hard, metrics = [], {}
    _audit_parameter_ordering(cal_doc, tmp_path, hard, metrics)
    assert any("PHYSICAL_ORDERING_VIOLATION" in h for h in hard)
    assert "PHYSICAL_ORDERING_VIOLATION" in {classify_hard_failure_code(h) for h in hard}
    assert len(metrics["physical_ordering_violations"]) >= 2


def test_issue_532_model_spec_fixed_parameter_provenance_v45(tmp_path: Path):
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "v3_run_meta.json").write_text(json.dumps({"version": "4.5.0"}), encoding="utf-8")
    spec = {
        "model_type": "compartmental_ode",
        "population": "national_cohort",
        "compartments": ["S", "I", "R"],
        "parameters": {"beta": 0.3},
        "interventions": ["status_quo", "arm_b"],
        "time_horizon": "10 years",
        "outcomes": ["cases", "dalys"],
        "calibration": {"method": "amis_imis"},
    }
    (out_dir / "model_spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    (out_dir / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    (out_dir / "fig2.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    (out_dir / "fig3.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    h1, w1, m1 = [], [], {}
    check_deliverables(tmp_path, h1, w1, m1)
    assert any("fixed_parameters" in w for w in w1)
    assert any("base_topology_rationale" in w for w in w1)

    spec["fixed_parameters"] = [{"name": "gamma", "value": 0.14, "source": "Ref 1", "rationale": "Clinical shedding duration"}]
    spec["base_topology_rationale"] = "Age-stratified SEIR captures herd immunity and waning with minimal unidentifiable states."
    (out_dir / "model_spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    h2, w2, m2 = [], [], {}
    check_deliverables(tmp_path, h2, w2, m2)
    assert not any("fixed_parameters" in w for w in w2)
    assert not any("base_topology_rationale" in w for w in w2)


# ---------------------------------------------------------------------------
# Issue #533 — Contracted-sweep zero-variance & physics_memo conformance
# ---------------------------------------------------------------------------

def test_issue_533_contracted_sweep_zero_variance_cal_and_psa(tmp_path: Path):
    (tmp_path / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "contracted_sweeps": [
                {"name": "efficacy_param", "range": [0.4, 0.9]},
                {"name": "cost_unit", "low": 2.0, "high": 10.0},
            ],
            "uncertain_parameters": {"waning_rate": [0.05, 0.25]},
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Silently frozen constant in frozen posterior .npz + collapsed SD in calibration.json
    np.savez(
        out_dir / "posterior_draws.npz",
        efficacy_param=np.full(50, 0.65),
        waning_rate=np.linspace(0.06, 0.22, 50),
    )
    cal_doc = {
        "identifiability": {
            "parameters": {
                "efficacy_param": {"post_sd": 0.0, "post_95ci": [0.65, 0.65]},
                "waning_rate": {"post_sd": 0.04, "post_95ci": [0.07, 0.21]},
            }
        }
    }
    hard_cal, met_cal = [], {}
    _audit_contracted_sweep_variance(tmp_path, hard_cal, met_cal, cal_doc=cal_doc, file_mode="cal")
    assert any("CONTRACTED_SWEEP_ZERO_VARIANCE" in h for h in hard_cal)
    assert "CONTRACTED_SWEEP_ZERO_VARIANCE" in {classify_hard_failure_code(h) for h in hard_cal}
    assert any("efficacy_param" in x for x in met_cal["contracted_sweep_zero_variance_hits"])

    # 2. Silently frozen constant in Stage 3 PSA CSV + sensitivity.json
    (out_dir / "psa_draws.csv").write_text(
        "draw,cost_unit,waning_rate\n" + "\n".join(f"{i},5.0,{0.06 + i * 0.01:.3f}" for i in range(10)) + "\n",
        encoding="utf-8",
    )
    sens_doc = {"psa_parameters": {"cost_unit": {"sd": 0.0}, "waning_rate": {"sd": 0.03}}}
    hard_psa, met_psa = [], {}
    _audit_contracted_sweep_variance(tmp_path, hard_psa, met_psa, sens_doc=sens_doc, file_mode="psa")
    assert any("CONTRACTED_SWEEP_ZERO_VARIANCE" in h for h in hard_psa)
    assert any("cost_unit" in x for x in met_psa["contracted_sweep_zero_variance_hits"])

    # 3. Passes cleanly when all contracted sweeps have genuine non-zero variance
    np.savez(
        out_dir / "posterior_draws.npz",
        efficacy_param=np.linspace(0.45, 0.85, 50),
        waning_rate=np.linspace(0.06, 0.22, 50),
    )
    (out_dir / "psa_draws.csv").write_text(
        "draw,cost_unit,waning_rate\n" + "\n".join(f"{i},{2.5 + i * 0.5:.2f},{0.06 + i * 0.01:.3f}" for i in range(10)) + "\n",
        encoding="utf-8",
    )
    cal_ok = {"identifiability": {"parameters": {"efficacy_param": {"post_sd": 0.11}, "waning_rate": {"post_sd": 0.04}}}}
    sens_ok = {"psa_parameters": {"cost_unit": {"sd": 1.4}, "waning_rate": {"sd": 0.03}}}
    h_ok1, m_ok1 = [], {}
    _audit_contracted_sweep_variance(tmp_path, h_ok1, m_ok1, cal_doc=cal_ok, file_mode="cal")
    assert not h_ok1
    h_ok2, m_ok2 = [], {}
    _audit_contracted_sweep_variance(tmp_path, h_ok2, m_ok2, sens_doc=sens_ok, file_mode="psa")
    assert not h_ok2


def test_issue_533_prompt_conformance_ablation_and_post_hoc_guidance():
    assert "physics_memo.md" in templates.STAGE2A_MECH_CRITIC_PROMPT
    assert "physics_memo.md" in templates.SPEC_MATH_PROMPT
    assert "post_hoc_achievability" in templates.STAGE2B_PROMPT
    assert "post_hoc_achievability" in templates.SPEC_POLICY_PROSE_PROMPT
    assert "single-factor ablation" in templates.DEEP_STAGE1_ADDENDUM.lower()
    assert "single-factor ablation" in templates.STAGE15_PHYSICS_MEMO_PROMPT.lower()


# ---------------------------------------------------------------------------
# Issue #534 — Program-conditioned holdout & failed-validation headline ICERs
# ---------------------------------------------------------------------------

def test_issue_534_program_conditioned_holdout_seal_compatible_and_audited(tmp_path: Path):
    ws = tmp_path / "ws_534"
    _write_valid_workspace(ws)
    (ws / "data_collected" / "series.csv").write_text(
        "year,coverage,cases\n2019,0.50,100\n2020,0.55,110\n2021,0.60,120\n2022,0.85,75\n2023,0.90,65\n",
        encoding="utf-8",
    )
    dc = yaml.safe_load((ws / "decision_contract.yaml").read_text(encoding="utf-8"))
    dc["holdout_design"] = {
        "mode": "program_conditioned",
        "exogenous_programmatic_inputs": ["coverage"],
        "independent_burden_targets": ["cases"],
    }
    dc["holdout_seal"] = {
        "mode": "tabular_filter",
        "strict_single_look": True,
        "rules": [{"glob": "series.csv", "column": "year", "op": ">=", "value": 2022}],
    }
    (ws / "decision_contract.yaml").write_text(yaml.safe_dump(dc), encoding="utf-8")

    mgr = holdout_seal.HoldoutSealManager(ws, state_dir=ws / ".state")
    assert mgr.seal_from_contract(before_agent_access=True)["seal_status"] == "sealed"
    assert mgr.unlock_for_holdout()["holdout_looks"] == 1

    # Write clean program-conditioned holdout_eval.json reporting programmatic_shift_error vs structural_dynamics_error
    ho_eval = {
        "holdout_design_mode": "program_conditioned",
        "exogenous_programmatic_inputs": ["coverage"],
        "independent_burden_targets": ["cases"],
        "holdout_decomposition": {
            "programmatic_shift_error": {"wape": 0.42},
            "structural_dynamics_error": {"wape": 0.14},
        },
        "refit_after_unlock": False,
    }
    (ws / "output" / "holdout_eval.json").write_text(json.dumps(ho_eval, indent=2), encoding="utf-8")

    led = mgr.record_post_unlock_evaluation(label="program_conditioned_eval")
    assert led["holdout_looks"] == 1
    integ = mgr.verify_frozen_integrity(led)
    assert integ["ok"] is True and integ["core_ok"] is True
    assert integ["metadata_schema_violations"] == []

    # Confirm verifier surfaces program-conditioned holdout metrics
    warn, metrics = [], {}
    _audit_holdout_streams([], warn, metrics, app_dir=ws)
    assert metrics["holdout_program_conditioned_present"] is True
    assert metrics["holdout_error_decomposition"]["programmatic_shift_error"] == {"wape": 0.42}
    assert metrics["holdout_error_decomposition"]["structural_dynamics_error"] == {"wape": 0.14}


def test_issue_534_failed_validation_headline_icer_suppression(tmp_path: Path):
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    review_doc = {
        "all_policy_claims_withheld": True,
        "study_admission": "block",
        "policy_recommendation_allowed": False,
    }
    (out_dir / "claim_review.json").write_text(json.dumps(review_doc), encoding="utf-8")

    # 1. Headline ICER table MUST trigger FAILED_VALIDATION_HEADLINE_ICER
    bad_table_brief = """# Validation Failure Summary

**Recommended strategy:** Policy recommendations are withheld pending recalibration.

## Executive Decision Table
| Strategy | Incremental Cost | ICER ($/DALY) | Frontier |
|---|---|---|---|
| Arm A | $1,000,000 | $1,250/DALY | Non-dominated |
| Arm B | $2,000,000 | Strictly dominated | Dominated |
"""
    (out_dir / "publication_brief.md").write_text(bad_table_brief, encoding="utf-8")
    iss1 = check_publication_brief_honesty(tmp_path)
    assert any("FAILED_VALIDATION_HEADLINE_ICER" in x for x in iss1)
    assert "FAILED_VALIDATION_HEADLINE_ICER" in {classify_hard_failure_code(x) for x in iss1}

    # 2. Putting ICER table in plain Technical Appendix (not explicitly quarantined) STILL fails
    bad_tech_app = """# Validation Failure Summary

**Recommended strategy:** Policy recommendations are withheld pending recalibration.

## Technical Appendix
| Strategy | ICER ($/DALY) |
|---|---|
| Arm A | $1,250/DALY |
"""
    (out_dir / "publication_brief.md").write_text(bad_tech_app, encoding="utf-8")
    iss2 = check_publication_brief_honesty(tmp_path)
    assert any("FAILED_VALIDATION_HEADLINE_ICER" in x for x in iss2)

    # 3. Headline prose citing modeled ICER value also caught
    bad_prose_brief = """# Validation Failure Summary

**Recommended strategy:** Policy recommendations are withheld pending recalibration.

Arm A yielded an ICER of $1,420/DALY across the 10-year horizon.
"""
    (out_dir / "publication_brief.md").write_text(bad_prose_brief, encoding="utf-8")
    iss3 = check_publication_brief_honesty(tmp_path)
    assert any("FAILED_VALIDATION_HEADLINE_ICER" in x for x in iss3)

    # 4. Clean brief: model-free unit-price table + WTP mention in headline, exploratory ICER strictly below quarantined heading -> PASS
    clean_brief = """# Validation Failure Summary

**Recommended strategy:** Policy recommendations are withheld because pre-registered external validation failed.

## Model-Free Unit Price & Budget Accounting
Modeled ICERs are withheld; willingness-to-pay threshold context is $500/DALY.

| Commodity | Unit Price | Annual Budget at 1M Doses |
|---|---|---|
| Product A | $4.50 | $4,500,000 |
| Product B | $6.00 | $6,000,000 |

## Quarantined Diagnostics — Do Not Use for Policy
| Strategy | ICER ($/DALY) |
|---|---|
| Arm A | $1,250/DALY |
"""
    (out_dir / "publication_brief.md").write_text(clean_brief, encoding="utf-8")
    iss4 = check_publication_brief_honesty(tmp_path)
    assert not any("FAILED_VALIDATION_HEADLINE_ICER" in x for x in iss4)
    assert iss4 == []


# ---------------------------------------------------------------------------
# Orchestrator residual brief, version sync, AST & domain-agnostic hygiene
# ---------------------------------------------------------------------------

def test_v450_residual_brief_surfaces_tension_and_burnin(tmp_path: Path):
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration.json").write_text(
        json.dumps({
            "identifiability": {
                "parameters": {
                    "beta_0": {"z_shift": 3.4, "outside_prior_95_frac": 0.96, "prior_posterior_tension": True}
                }
            },
            "burnin_equilibrium": {
                "passed": False,
                "burnin_stationarity_max_rel_drift": 0.62,
                "burnin_dt_matches_prod_dt": False,
            },
        }),
        encoding="utf-8",
    )
    orch = V3Orchestrator.__new__(V3Orchestrator)
    orch.app_dir = tmp_path
    orch.state_dir = tmp_path / "_state"
    orch.state_dir.mkdir(exist_ok=True)
    brief = orch._calibration_residual_brief()
    assert any("beta_0" in s for s in brief.get("prior_posterior_tension_flags", []))
    assert brief["burnin_non_equilibrium"]["max_rel_drift"] == pytest.approx(0.62)


def test_v450_version_sync_hard_codes_ast_and_domain_agnostic():
    assert tuple(int(x) for x in v3.__version__.split(".")[:3]) >= (4, 5, 0)
    plugin = json.loads((ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__
    for code in ("BURNIN_NON_EQUILIBRIUM", "PHYSICAL_ORDERING_VIOLATION", "CONTRACTED_SWEEP_ZERO_VARIANCE"):
        assert code in STRUCTURAL_REPAIR_CODES
        assert code in _CRITICAL_TECHNICAL_HARD_CODES

    # Python 3.10 AST compatibility across all v3/ python files
    for py_path in sorted((ROOT / "v3").rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_path), feature_version=(3, 10))

    # Zero domain-specific disease/country literals in modified v3/ files
    forbidden = ("polio", "measles", "ethiopia", "pakistan", "afghanistan", "cameroon", "colombia", "sweden", "pertussis", "typhoid", "dengue", "malaria", "hiv", "tuberculosis", "chagas")
    checked_files = [
        ROOT / "v3" / "lib" / "calib.py",
        ROOT / "v3" / "_verifier" / "common.py",
        ROOT / "v3" / "_verifier" / "calibration.py",
        ROOT / "v3" / "_verifier" / "policy.py",
        ROOT / "v3" / "prompts" / "templates.py",
        ROOT / "v3" / "orchestrator.py",
    ]
    for fp in checked_files:
        low = fp.read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert f" {word} " not in low, f"Domain literal {word!r} found in {fp.name}"


# ---------------------------------------------------------------------------
# 3-Model Adversarial Review Regression Tests (Codex + Claude + Gemini)
# ---------------------------------------------------------------------------

def test_v450_review_hardening_burnin_seasonal_window_precision_and_bypasses(tmp_path: Path):
    # 1. Seasonal limit cycle at exact periodic equilibrium PASSES (Claude P0-2)
    t = np.arange(0, 120) / 12.0  # 10 years monthly
    seasonal_eq = {"incidence": 100.0 * (1.0 + 0.3 * np.sin(2.0 * np.pi * t))}
    r_seas = check_burnin_equilibrium(seasonal_eq, dt_prod=1.0 / 12.0, dt_burnin=1.0 / 12.0)
    assert r_seas["passed"] is True
    assert r_seas["per_metric"]["incidence"]["cycle_averaged"] is True
    assert r_seas["burnin_stationarity_max_rel_drift"] < 0.01
    h_s, w_s, m_s = [], [], {}
    _audit_burnin_equilibrium({"burnin_equilibrium": r_seas}, tmp_path, h_s, w_s, m_s, stage="cal")
    assert not h_s

    # Drifting seasonal transient STILL FAILS
    seasonal_drift = {"incidence": np.linspace(100.0, 25.0, 120) * (1.0 + 0.3 * np.sin(2.0 * np.pi * t))}
    r_sbad = check_burnin_equilibrium(seasonal_drift, dt_prod=1.0 / 12.0, dt_burnin=1.0 / 12.0)
    assert r_sbad["passed"] is False

    # 2. stability_window_years actually slices trailing window (Codex P1-5)
    r_win = check_burnin_equilibrium({"x": [10.0] + [1.0] * 30}, dt_prod=1.0, dt_burnin=1.0, stability_window_years=20.0)
    assert r_win["passed"] is True
    assert r_win["burnin_stationarity_max_rel_drift"] == pytest.approx(0.0, abs=1e-6)

    # 3. Precision retention on tiny numbers (Codex P1-4)
    r_tiny = check_burnin_equilibrium({"x": [1.0049e-6, 1.0251e-6]}, dt_prod=0.05, dt_burnin=0.05, max_rel_drift_tol=0.02)
    assert r_tiny["passed"] is True
    h_t, w_t, m_t = [], [], {}
    _audit_burnin_equilibrium({"burnin_equilibrium": r_tiny}, tmp_path, h_t, w_t, m_t, stage="cal")
    assert not h_t

    # 4. Positional dt_prod & max_rel_drift alias match exoskeleton_api.md (Codex P2 / Gemini P0-5)
    r_pos = check_burnin_equilibrium(lambda dt: {"x": [1.0, 1.01, 1.0]}, 0.05, max_rel_drift=0.05)
    assert r_pos["passed"] is True

    # 5. Helper rejects spoofed atol / negative dt_halving_max_rel_diff (Codex P0-1 / Gemini P0-3)
    with pytest.raises(ValueError):
        check_burnin_equilibrium({"x": [100.0, 25.0]}, dt_prod=0.05, atol=100.0)
    with pytest.raises(ValueError):
        check_burnin_equilibrium({"x": [100.0, 25.0]}, dt_prod=0.05, atol=float("nan"))
    with pytest.raises(ValueError):
        check_burnin_equilibrium({"x": [1.0, 1.0]}, dt_prod=0.05, dt_burnin=0.25, dt_halving_max_rel_diff=-1.0)

    # 6. Host verifier catches all burn-in spoofs (empty {}, atol=1e9, start='inf', missing min/max, dt_burnin=-1, Deep Mode H1)
    spoofs = [
        {"burnin_equilibrium": {}},
        {"burnin_equilibrium": {"passed": True}},
        {"burnin_equilibrium": {"passed": True, "atol": 1e9, "per_metric": {"x": {"min": 25.0, "max": 100.0}}}},
        {"burnin_equilibrium": {"passed": True, "per_metric": {"x": {"start": "inf", "end": 25.0, "min": 25.0, "max": 100.0}}}},
        {"burnin_equilibrium": {"passed": True, "per_metric": {"x": {"start": 100.0, "end": 25.0, "passed": False}}}},
        {"burnin_equilibrium": {"passed": True, "burnin_stationarity_max_rel_drift": 0.0, "dt_prod": 0.1, "dt_burnin": -1.0}},
        {"burnin_equilibrium": {"passed": False, "burnin_stationarity_max_rel_drift": 0.8, "non_stationary_justified": True, "non_stationary_justification": ["a", "b", "c", "d", "e"]}},
        {"hypotheses": {"H1": {"burnin_equilibrium": {"passed": False, "burnin_stationarity_max_rel_drift": 0.75}}}},
    ]
    for cal_s in spoofs:
        hh, ww, mm = [], [], {}
        _audit_burnin_equilibrium(cal_s, tmp_path, hh, ww, mm, stage="cal")
        assert any("BURNIN_NON_EQUILIBRIUM" in x for x in hh), f"Spoof bypassed verifier: {cal_s}"

    # 7. Valid non-stationary justification emits traceable warning (Claude P0-1)
    h_ns, w_ns, m_ns = [], [], {}
    _audit_burnin_equilibrium(
        {"burnin_equilibrium": {
            "passed": True, "burnin_stationarity_max_rel_drift": 0.45,
            "non_stationary_justified": True,
            "non_stationary_justification": "Documented active historical epidemic wave prior to start year",
        }},
        tmp_path, h_ns, w_ns, m_ns, stage="cal",
    )
    assert not h_ns
    assert m_ns.get("burnin_non_stationary_justified") is True
    assert any("BURNIN_NON_STATIONARY_EXEMPTED" in w for w in w_ns)

    # 8. Config-only burnin dict does NOT false-fail (Claude P2)
    h_cfg, w_cfg, m_cfg = [], [], {}
    _audit_burnin_equilibrium({"burnin": {"years": 50}}, tmp_path, h_cfg, w_cfg, m_cfg, stage="cal")
    assert not h_cfg


def test_v450_review_hardening_identifiability_ordering_and_sweeps(tmp_path: Path):
    # 1. identifiability_report handles degenerate prior draws ([0.0]), tiny magnitudes, 2D (N,1), zero-weight NaN
    p_deg = [PriorSpec("p_small_a", "normal", 0.0, 1.0, lo=-1.0, hi=1000.0), PriorSpec("p_small_b", "uniform", 1e-8, 2e-8)]
    rep = identifiability_report(
        p_deg,
        {"p_small_a": np.array([0.0]), "p_small_b": np.linspace(1e-8, 2e-8, 100)},
        {"p_small_a": np.array([[100.0], [100.0], [float("nan")]]), "p_small_b": np.linspace(1.1e-8, 1.9e-8, 3)},
        np.array([0.5, 0.5, 0.0]),
        n_train_obs=10,
    )
    assert rep["parameters"]["p_small_a"]["prior_posterior_tension"] is True
    assert rep["parameters"]["p_small_a"]["identifiability"] == "data_constrained"
    assert rep["parameters"]["p_small_b"]["post_sd"] > 0.0

    # 2. check_parameter_ordering ignores zero-weight rejected IS proposal draws & supports {"constraint": ...}
    ord_w = check_parameter_ordering(
        {"a": [0.9, 0.1, 0.2], "b": [0.1, 0.5, 0.6]},
        [{"constraint": "a < b"}],
        weights=[0.0, 0.5, 0.5],
    )
    assert ord_w["passed"] is True
    assert ord_w["constraints"][0]["violation_count"] == 0

    # 3. 2D .npz & misaligned CSV with blank/NaN caught by BOTH ordering and sweep checks (Codex P0-4 / P1-2)
    (tmp_path / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "parameter_ordering_constraints": ["a < b"],
            "contracted_sweeps": ["a"],
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "posterior_draws.npz", a=np.full((2, 50), 10.0), b=np.ones((2, 50)))
    h_ord, m_ord = [], {}
    _audit_parameter_ordering({}, tmp_path, h_ord, m_ord)
    assert any("PHYSICAL_ORDERING_VIOLATION" in h for h in h_ord)
    h_sw, m_sw = [], {}
    _audit_contracted_sweep_variance(tmp_path, h_sw, m_sw, cal_doc={}, file_mode="cal")
    assert any("CONTRACTED_SWEEP_ZERO_VARIANCE" in h for h in h_sw)

    # CSV row alignment preserved on blank/NaN cell (9 < 1 violation MUST NOT shift to 9 < 100)
    (out_dir / "posterior_draws.npz").unlink()
    (out_dir / "posterior_draws.csv").write_text("a,b\n,100\n9,1\n0,1\n0,1\n0,1\n", encoding="utf-8")
    h_csv, m_csv = [], {}
    _audit_parameter_ordering({}, tmp_path, h_csv, m_csv)
    assert any("PHYSICAL_ORDERING_VIOLATION" in h for h in h_csv)

    # 4. Zero-inflated posterior (sd > 0, ci95=[0, 0]) and single-factor ablation arm do NOT false-fail (Codex P1-3 / Claude P1-6)
    (out_dir / "posterior_draws.csv").unlink()
    h_zi, m_zi = [], {}
    _audit_contracted_sweep_variance(
        tmp_path, h_zi, m_zi,
        cal_doc={
            "hypotheses": {
                "H1": {"identifiability": {"parameters": {"a": {"post_sd": 0.099, "post_95ci": [0.0, 0.0]}}}},
                "H2": {"identifiability": {"parameters": {"a": {"post_sd": 0.0, "post_95ci": [0.0, 0.0]}}}},
            }
        },
        file_mode="cal",
    )
    assert not h_zi

    # 5. Deep Mode by_hypothesis tension + boundary_hits=True crash guard + "prior-vs-posterior tension" + word boundary (Codex P0-3/P0-7, Claude P2)
    h_id, w_id, m_id = [], [], {}
    _audit_identifiability_and_saturation(
        {
            "identifiability": {
                "boundary_hits": True,
                "by_hypothesis": {
                    "H1": {"parameters": {"beta": {"prior_mean": 0.0, "prior_sd": 0.0, "post_mean": 100.0, "identifiability": "prior_dominated"}}}
                },
            }
        },
        tmp_path, [], [], [], None, None, h_id, w_id, m_id,
    )
    assert not h_id
    assert any("PRIOR_POSTERIOR_TENSION" in w for w in w_id)
    # "beta-binomial" must NOT satisfy parameter "beta"
    (out_dir / "report.md").write_text("# Report\nWe used a beta-binomial likelihood with prior-vs-posterior tension.\n", encoding="utf-8")
    h_rp1, w_rp1 = [], []
    check_report_audit(tmp_path, h_rp1, w_rp1, m_id)
    assert any("PRIOR_POSTERIOR_TENSION" in w for w in w_rp1)
    # Actual parameter `beta` + "prior-vs-posterior tension" clears warning
    (out_dir / "report.md").write_text("# Report\nParameter `beta` showed prior-vs-posterior tension due to local bias.\n", encoding="utf-8")
    h_rp2, w_rp2 = [], []
    check_report_audit(tmp_path, h_rp2, w_rp2, m_id)
    assert not any("PRIOR_POSTERIOR_TENSION" in w for w in w_rp2)


def test_v450_review_hardening_headline_icer_and_program_conditioned_holdout(tmp_path: Path):
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "claim_review.json").write_text(json.dumps({"all_policy_claims_withheld": True, "study_admission": "block"}), encoding="utf-8")

    # All of these MUST be caught (Codex P0-6/P1-1, Gemini P0-1/P0-2, Claude P1-2/P1-3)
    bad_briefs = [
        # Blocked H1 banner MUST NOT disable detection!
        "# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)\n\n| Strategy | ICER ($/DALY) |\n|---|---|\n| A | $1,250/DALY |\n",
        # Heading reordering bypass: quarantined section followed by Executive Decision Table
        "# Summary\n\n## Quarantined Diagnostics — Do Not Use for Policy\nNone.\n\n## Executive Decision Table\n| Strategy | ICER ($/DALY) |\n|---|---|\n| A | 1250 |\n",
        # Bare numeric NMB & Model rank columns
        "# Summary\n\n| Strategy | NMB (USD) | Model rank |\n|---|---|---|\n| A | 23000 | 1 |\n",
        # Key-value ICER table
        "# Summary\n\n| Metric | Value |\n|---|---|\n| ICER (Arm A vs SQ) | $512/DALY |\n",
        # Inline WTP prose (WTP mention MUST NOT excuse headline modeled ICER!)
        "# Summary\n\nArm A yielded an ICER of **$1,420/DALY**, well below the $3,000/DALY WTP threshold.\n",
        # Bullet ICER & US$
        "# Summary\n\n- **Arm A:** US$1,250/DALY (cost-saving)\n",
    ]
    for idx, txt in enumerate(bad_briefs):
        (out_dir / "publication_brief.md").write_text(txt, encoding="utf-8")
        iss = check_publication_brief_honesty(tmp_path)
        assert any("FAILED_VALIDATION_HEADLINE_ICER" in x for x in iss), f"Bad brief #{idx} bypassed detector!"

    # All of these MUST PASS cleanly (zero false positives: WTP tables, literature tables, negated ICERs, prior studies)
    good_brief = """# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)

**Recommended strategy:** Policy recommendations are withheld pending recalibration.

No ICER was calculated at $500 per dose. Smith et al. (2019) reported an ICER of $800/DALY in neighboring settings.

## Willingness-to-Pay Threshold Context
| Threshold Basis | WTP Threshold (USD/QALY) |
|---|---|
| 0.5x GDP per capita | $500 |

## Published Literature Context
| Study | Published ICER ($/DALY) |
|---|---|
| Smith et al. 2019 | $300/DALY |

## Quarantined Diagnostics — Do Not Use for Policy
| Strategy | ICER ($/DALY) |
|---|---|
| Arm A | 1,250 |
"""
    (out_dir / "publication_brief.md").write_text(good_brief, encoding="utf-8")
    assert check_publication_brief_honesty(tmp_path) == []

    # Program-conditioned holdout with 0 holdout rows or missing structural_dynamics_error MUST hard-fail in stage="full" (Codex P0-5)
    (tmp_path / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "holdout_design": {
                "mode": "program_conditioned",
                "exogenous_programmatic_inputs": ["coverage"],
                "independent_burden_targets": ["cases"],
            }
        }),
        encoding="utf-8",
    )
    (out_dir / "holdout_eval.json").write_text(json.dumps({"programmatic_shift_error": {"wape": 0.0}}), encoding="utf-8")
    h_ho, w_ho, m_ho = [], [], {}
    _audit_holdout_streams([], w_ho, m_ho, app_dir=tmp_path, hard=h_ho, stage="full", sealed_preholdout=False)
    assert any("program-conditioned holdout incomplete" in h for h in h_ho)
    assert not m_ho.get("holdout_program_conditioned_present")

    # Pre-existing verifier crash guards (Codex P0-7): non-UTF8 CSV & unhashable draw_ids=[{}]
    from v3._verifier.common import _load_csv_rows
    from v3._verifier.repro import _collect_prob_draw_counts
    bad_csv = tmp_path / "bad_utf8.csv"
    bad_csv.write_bytes(b"period,observed\n2020,10\xff\n")
    rows = _load_csv_rows(bad_csv)
    assert len(rows) == 1
    counts = _collect_prob_draw_counts({"paired_psa_summary": {"method": "monte_carlo", "draw_ids": [{}, {"k": 1}, {}]}})
    assert counts and counts[0][1] == 2
