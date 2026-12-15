#!/usr/bin/env python3
"""Focused v4-clean regression tests for Bug #1 (Stage 2a.5 acceptance), Bug #2 (CONV_ESS & 3-tier claims),
FIT_AMPLITUDE_COLLAPSE G1 SMC wiring, and strict single-look post-unlock calibration.json immutability."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import claim_review
from v3.holdout_seal import HoldoutSealManager, calibration_state_digest, strip_post_unlock_metadata
from v3.orchestrator import V3Config, V3Orchestrator


def test_bug1_stage2a5_never_rolls_back_clean_cal_and_excludes_synthetic_recheck_ids() -> None:
    """Bug #1: Stage 2a.5 MUST keep a candidate achieving after_ok=True & after_hards=0 even if
    the recheck critic leaves prose open or emits synthetic stage2a5_finding_recheck:* issues,
    and MUST keep when real open pivotal issues drop after excluding synthetic recheck IDs."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1a. cal_before ok=False (2 hards) -> repair produces ok=True (0 hards) + synthetic recheck issue -> MUST KEEP!
        app = root / "clean_cal_keep"
        model = app / "model" / "fit.py"
        seen_tags: list[str] = []

        def b_clean(*, tag: str, **_: Any) -> dict[str, Any]:
            seen_tags.append(tag)
            (app / "model").mkdir(parents=True, exist_ok=True)
            (app / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app / "decision_contract.yaml").write_text("primary_claims:\n  rank: Primary strategy ranking\n", encoding="utf-8")
            elif tag == "stage2a_model_calibrate":
                model.write_text("version = 'broken_v0'\n", encoding="utf-8")
            elif tag == "stage2a5_pre_policy_repair":
                model.write_text("version = 'clean_v1'\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        def c_clean(*, tag: str, **_: Any) -> dict[str, Any]:
            seen_tags.append(tag)
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Fix observation scale",
                        "critical_issues": [{
                            "id": "M1", "severity": "HIGH", "claim": "Wrong observation scale",
                            "affected_claims": ["rank"], "decision_impact": "pivotal", "root_cause": "fixable_formulation_or_data",
                        }],
                    }),
                }
            if tag == "stage2a5_finding_recheck":
                # Critic leaves M1 open AND adds a brand-new synthetic critical_issue (`stage2a5_finding_recheck:1`)!
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "assessments": [{"review_id": "pre_policy_mechanistic:1", "status": "open", "evidence": "Still checking"}],
                        "critical_issues": [{
                            "severity": "HIGH", "claim": "Synthetic follow-up remark",
                            "affected_claims": ["rank"], "decision_impact": "pivotal", "root_cause": "fixable_formulation_or_data",
                        }],
                    }),
                }
            if tag == "stage2a5_pivotal_backtrack_recheck":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "PASS",
                        "assessments": [
                            {"review_id": "pre_policy_mechanistic:1", "status": "resolved", "artifact": "model/fit.py", "evidence": "Fixed in clean_v1"},
                            {"review_id": "stage2a5_finding_recheck:1", "status": "resolved", "artifact": "model/fit.py", "evidence": "Cleared"},
                        ],
                    }),
                }
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        def v_clean(*, stage: str, **_: Any) -> dict[str, Any]:
            if stage == "cal" and model.is_file() and "clean_v1" in model.read_text(encoding="utf-8"):
                return {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {"train_wape": 0.12}}
            if stage == "cal":
                return {"ok": False, "hard_failures": ["poor in-sample training fit", "poor rolling-origin out-of-sample calibration"], "hard_codes": ["FIT_TRAIN_WAPE", "FIT_ROLLING_WAPE"], "metrics": {"train_wape": 0.80}}
            return {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {"train_wape": 0.12}}

        meta = V3Orchestrator(
            V3Config(app_dir=app, log_dir=root / "logs_clean", state_dir=root / "state_clean", mode="standard", consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=False, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_clean, critic_runner=c_clean, verify_runner=v_clean,
        ).run("Bug 1 clean calibration keep test")
        assert "stage2a5_finding_repair" not in seen_tags
        pre_logs = [e for e in meta["repair_progress_log"] if e["loop"] == "stage2a5_pre_policy_repair"]
        assert pre_logs and pre_logs[0]["action"] == "keep", pre_logs
        assert model.read_text(encoding="utf-8") == "version = 'clean_v1'\n"
        assert meta["status"] == "completed" and meta["verify_ok"] is True

        # 1b. Synthetic recheck ID excluded from new_open_real -> real open pivotal drop (1 -> 0) keeps candidate even when ok=False!
        app_syn = root / "synth_excl"
        model_s = app_syn / "model" / "fit.py"

        def b_syn(*, tag: str, **_: Any) -> dict[str, Any]:
            (app_syn / "model").mkdir(parents=True, exist_ok=True)
            (app_syn / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app_syn / "decision_contract.yaml").write_text("primary_claims:\n  c1: Claim 1\n  c2: Claim 2\n", encoding="utf-8")
            elif tag == "stage2a_model_calibrate":
                model_s.write_text("v = 0\n", encoding="utf-8")
            elif tag == "stage2a5_pivotal_backtrack":
                model_s.write_text("v = 1\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        def c_syn(*, tag: str, **_: Any) -> dict[str, Any]:
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "critical_issues": [{
                            "id": "M1", "severity": "HIGH", "claim": "Real pivotal issue",
                            "affected_claims": ["c1"], "decision_impact": "pivotal_direction", "root_cause": "fixable_formulation_or_data",
                        }],
                    }),
                }
            if tag == "stage2a5_finding_recheck":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({"verdict": "REVISE", "assessments": [{"review_id": "pre_policy_mechanistic:1", "status": "open", "evidence": "open"}]})}
            if tag == "stage2a5_pivotal_backtrack_recheck":
                # Closes real issue pre_policy_mechanistic:1, while adding a synthetic recheck issue!
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "assessments": [{"review_id": "pre_policy_mechanistic:1", "status": "resolved", "artifact": "model/fit.py", "evidence": "Fixed v=1"}],
                        "critical_issues": [{
                            "severity": "HIGH", "claim": "Synthetic recheck note",
                            "affected_claims": ["c1"], "decision_impact": "pivotal_direction", "root_cause": "fixable_formulation_or_data",
                        }],
                    }),
                }
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        # Scoped PIVOTAL_TARGET_MISS keeps ok=False both before and after backtrack (same hard count, no severity regression)
        def v_syn(*, stage: str, **_: Any) -> dict[str, Any]:
            if stage == "cal":
                return {
                    "ok": False, "hard_failures": ["calibration.json stage2a_status explicitly reports ready_for_policy_runs=False"],
                    "hard_codes": ["STAGE2A_STATUS_NOT_READY"], "metrics": {"train_wape": 0.15},
                }
            return {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {}}

        meta_syn = V3Orchestrator(
            V3Config(app_dir=app_syn, log_dir=root / "logs_syn", state_dir=root / "state_syn", mode="standard", consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=False, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_syn, critic_runner=c_syn, verify_runner=v_syn,
        ).run("Bug 1 synthetic recheck ID exclusion test")
        bt_logs = [e for e in meta_syn["repair_progress_log"] if e["loop"] == "stage2a5_pivotal_backtrack"]
        assert bt_logs and bt_logs[0]["action"] == "keep", bt_logs
        assert model_s.read_text(encoding="utf-8") == "v = 1\n"

        # 1c. Genuine regression (after_hards > prev_hards, after_ok=False) MUST still roll back cleanly!
        app_reg = root / "reg_rb"
        model_r = app_reg / "model" / "fit.py"

        def b_reg(*, tag: str, **_: Any) -> dict[str, Any]:
            (app_reg / "model").mkdir(parents=True, exist_ok=True)
            (app_reg / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app_reg / "decision_contract.yaml").write_text("primary_claims:\n  c1: Claim 1\n", encoding="utf-8")
            elif tag == "stage2a_model_calibrate":
                model_r.write_text("state = 'baseline'\n", encoding="utf-8")
            elif tag in ("stage2a5_pre_policy_repair", "stage2a5_pivotal_backtrack"):
                model_r.write_text("state = 'regressed'\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.2, "final_text": "ok"}

        def v_reg(*, stage: str, **_: Any) -> dict[str, Any]:
            if stage == "cal" and model_r.is_file() and "regressed" in model_r.read_text(encoding="utf-8"):
                return {"ok": False, "hard_failures": ["non-converged posterior chains: max R-hat=1.80", "poor in-sample training fit"], "hard_codes": ["CONV_RHAT", "FIT_TRAIN_WAPE"], "metrics": {"train_wape": 0.90}}
            return {"ok": False, "hard_failures": ["poor in-sample training fit"], "hard_codes": ["FIT_TRAIN_WAPE"], "metrics": {"train_wape": 0.80}}

        meta_reg = V3Orchestrator(
            V3Config(app_dir=app_reg, log_dir=root / "logs_reg", state_dir=root / "state_reg", mode="standard", consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=False, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_reg,
            critic_runner=lambda **kw: {
                "rc": 0, "cost_usd": 0.1,
                "final_text": json.dumps({"verdict": "REVISE", "critical_issues": [{"id": "M1", "severity": "HIGH", "claim": "Fix fit", "affected_claims": ["c1"], "decision_impact": "pivotal"}]})
                if kw["tag"] == "stage2a5_mech_benchmark_critic" else '{"verdict":"PASS","critical_issues":[]}',
            },
            verify_runner=v_reg,
        ).run("Bug 1 regression rollback test")
        assert model_r.read_text(encoding="utf-8") == "state = 'baseline'\n"
        assert any(e["action"] == "rollback_stop" for e in meta_reg["repair_progress_log"]), meta_reg["repair_progress_log"]

        # 1d. Wall-clock reserve >= 35% for Stage 2b-5 enforced cleanly!
        orch_res = V3Orchestrator(V3Config(app_dir=root / "res_a", log_dir=root / "res_l", state_dir=root / "res_s", run_deadline_s=10000))
        orch_res._run_deadline_mono = time.monotonic() + 3200.0  # 32% remaining (< 35% reserve)
        assert orch_res._has_stage2a5_budget() is False
        orch_res._run_deadline_mono = time.monotonic() + 4000.0  # 40% remaining (>= 35% reserve)
        assert orch_res._has_stage2a5_budget() is True


def test_bug2_conv_ess_soft_downgrade_and_three_tier_claim_promotion() -> None:
    """Bug #2: Synthetic-recovery/fold CONV_ESS downgrades to soft caveat when primary_wape <= 0.25,
    catastrophic failures still hard-block, and 3-tier classification promotes fork-invariant directional claims."""
    claims = {"emp": "Observed baseline trend", "dir_rank": "Strategy A outperforms SOC directionally", "exact_icer": "Exact ICER below threshold"}
    cmeta = {
        "emp": {"statement": claims["emp"], "claim_type": "empirical_forensic", "data_files": ["s.csv"], "bib_refs": [], "assumptions": [], "has_empirical_origin": True},
        "dir_rank": {"statement": claims["dir_rank"], "claim_type": "directional_policy", "data_files": ["s.csv"], "bib_refs": [], "assumptions": [], "has_empirical_origin": True},
        "exact_icer": {"statement": claims["exact_icer"], "claim_type": "quantitative_policy", "data_files": ["s.csv"], "bib_refs": [], "assumptions": [], "has_empirical_origin": True},
    }

    # 1. Synthetic-recovery CONV_ESS + primary_wape=0.14 <= 0.25 -> ADMITTED with soft caveat!
    cal_synth_ess = {
        "ok": False,
        "hard_failures": ["low posterior ESS=38.0 (<200) at synthetic_recovery.ess"],
        "hard_codes": ["CONV_ESS"],
        "metrics": {"primary_wape": 0.14, "posterior_ess": 38.0, "posterior_ess_min_path": "synthetic_recovery.ess", "posterior_rhat": 1.03},
    }
    det_ok, _, cavs = V3Orchestrator._deterministic_cal_ok(cal_synth_ess, claims)
    assert det_ok is True and "conv_ess_soft_caveat" in cavs, (det_ok, cavs)
    admitted, reason = V3Orchestrator._policy_gate_decision(cal_synth_ess, {"all_claims_pivotal_blocked": False, "all_policy_claims_pivotal_blocked": False}, claims, claim_meta=cmeta)
    assert admitted is True and reason == "admitted_conv_ess_caveat", (admitted, reason)

    # 2. Rolling-origin fold CONV_ESS + rolling_origin_wape=0.22 <= 0.25 -> ADMITTED with soft caveat!
    cal_fold_ess = {
        "ok": False,
        "hard_failures": ["low fold ESS=41.0 (<50) on rolling_origin.fold_2"],
        "hard_codes": ["CONV_ESS"],
        "metrics": {"rolling_origin_wape": 0.22, "posterior_ess": 640.0, "posterior_rhat": 1.02},
    }
    admitted_f, reason_f = V3Orchestrator._policy_gate_decision(cal_fold_ess, {}, claims, claim_meta=cmeta)
    assert admitted_f is True and reason_f == "admitted_conv_ess_caveat", (admitted_f, reason_f)

    # 3. Catastrophic cases MUST ALL HARD-BLOCK!
    must_block_cases = [
        ("collapsed_prod_ess", {"ok": False, "hard_failures": ["low posterior ESS=28.0 (<200) at sampler.ess"], "hard_codes": ["CONV_ESS"], "metrics": {"primary_wape": 0.14, "posterior_ess": 28.0, "posterior_ess_min_path": "sampler.ess"}}),
        ("crashed_nan_chain", {"ok": False, "hard_failures": ["calibration.json reports non-finite/malformed posterior ESS at sampler.ess"], "hard_codes": ["CONV_ESS"], "metrics": {"primary_wape": 0.14}}),
        ("high_rhat", {"ok": False, "hard_failures": ["non-converged posterior chains: max R-hat=1.35 (>1.20)"], "hard_codes": ["CONV_RHAT"], "metrics": {"primary_wape": 0.14, "posterior_rhat": 1.35}}),
        ("conv_ess_poor_wape", {"ok": False, "hard_failures": ["low fold ESS=41.0"], "hard_codes": ["CONV_ESS"], "metrics": {"primary_wape": 0.35}}),
        ("catastrophic_wape", {"ok": False, "hard_failures": ["poor in-sample training fit"], "hard_codes": ["FIT_TRAIN_WAPE"], "metrics": {"primary_wape": 0.62}}),
        ("amp_collapse", {"ok": False, "hard_failures": ["flat-line / amplitude-collapse"], "hard_codes": ["FIT_AMPLITUDE_COLLAPSE"], "metrics": {"primary_wape": 0.18}}),
        ("tail_explosion", {"ok": False, "hard_failures": ["tail explosion in forecast"], "hard_codes": ["TAIL_EXPLOSION"], "metrics": {"primary_wape": 0.18}}),
        ("non_conservation", {"ok": False, "hard_failures": ["compartment mass non-conservation"], "hard_codes": ["SOLVER_NON_CONSERVATION"], "metrics": {"primary_wape": 0.10}}),
        ("neg_train_r2", {"ok": False, "hard_failures": ["negative training R2"], "hard_codes": ["NEGATIVE_TRAIN_R2"], "metrics": {"primary_wape": 0.18}}),
    ]
    for label, cal_bad in must_block_cases:
        adm_b, rsn_b = V3Orchestrator._policy_gate_decision(cal_bad, {}, claims, claim_meta=cmeta)
        assert adm_b is False and rsn_b == "generic_calibration_failed", (label, adm_b, rsn_b)

    # 4. 3-tier claim classification: directional mechanistic finding holding across hypotheses -> directional_conditional!
    finding = [{
        "review_id": "pre_policy_mechanistic:1", "review_source": "pre_policy_mechanistic", "severity": "HIGH",
        "claim": "Absolute amplitude scale uncertain across hypotheses, though ranking holds.",
        "affected_claims": ["emp", "dir_rank", "exact_icer"], "scope_known": True,
        "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data",
    }]
    rev_fork = claim_review.assess_claims(
        claims, finding, {"verdict": "SKIPPED"}, claim_meta=cmeta,
        fork_invariance={"dir_rank": {"direction_invariant": True, "magnitude_sensitive": True}},
        deterministic_calibration_ok=True,
    )
    assert rev_fork["claim_tiers"] == {
        "emp": "high_confidence",
        "dir_rank": "directional_conditional",
        "exact_icer": "exploratory_withheld",
    }, rev_fork["claim_tiers"]
    assert rev_fork["tier_counts"] == {"high_confidence": 1, "directional_conditional": 1, "exploratory_withheld": 1}
    assert rev_fork["study_admission"] == "admit_scoped" and rev_fork["should_hard_block"] is False
    adm_fork, rsn_fork = V3Orchestrator._policy_gate_decision({"ok": True, "hard_failures": []}, rev_fork, claims, claim_meta=cmeta)
    assert adm_fork is True and rsn_fork == "scoped_partial_claims", (adm_fork, rsn_fork)

    # 5. Host policy_gate.json records ready_for_policy_runs, study_admission, claim_tiers WITHOUT mutating calibration.json!
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        (app / "output").mkdir(parents=True)
        raw_cal = json.dumps({"fitted_params": {"beta": 1.2}, "stage2a_status": {"ready_for_policy_runs": False}})
        (app / "output" / "calibration.json").write_text(raw_cal, encoding="utf-8")
        orch = V3Orchestrator(V3Config(app_dir=app, log_dir=Path(td) / "logs", state_dir=Path(td) / "state"))
        orch._write_host_policy_gate_artifact(policy_admitted=True, gate_reason="admitted_conv_ess_caveat", cal_rep=cal_synth_ess, review=rev_fork)
        assert (app / "output" / "calibration.json").read_text(encoding="utf-8") == raw_cal
        pg = json.loads((app / "output" / "policy_gate.json").read_text(encoding="utf-8"))
        assert pg["policy_admitted"] is True and pg["ready_for_policy_runs"] is True
        assert pg["conv_ess_soft_caveat"] is True and pg["study_admission"] == "admit_scoped"
        assert pg["claim_tiers"] == rev_fork["claim_tiers"]


def test_single_look_post_unlock_calibration_json_immutability_and_g1_amplitude_wiring() -> None:
    """Goal 3 & 4: Post-unlock calibration.json immutability catches parameter/payload/CI tampering while
    allowing metadata updates; FIT_AMPLITUDE_COLLAPSE triggers G1 with explicit SMC/process-noise directive."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, state = root / "app", root / "state"
        (app / "data_collected").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "data_collected" / "series.csv").write_text("year,cases\n2017,10\n2018,12\n2019,20\n", encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - {glob: '*.csv', column: year, op: '>=', value: 2019}\n",
            encoding="utf-8",
        )
        (app / "model" / "calibrate.py").write_text("BETA = 1.1\n", encoding="utf-8")
        (app / "output" / "posterior_samples.npz").write_bytes(b"frozen_posterior")
        base_cal = {
            "stage": "stage2a",
            "status": "ok",
            "wall_seconds": 10.0,
            "stage2a_status": {"ready_for_policy_runs": False, "acceptance_gates_cleared": False},
            "fitted_params": {"beta": 1.1, "gamma": 0.25},
            "rolling_origin": {"wape": 0.14},
            "sampler": {"ess": 700.0, "rhat_max": 1.02, "sec_per_1k_evals": 0.05},
        }
        (app / "output" / "calibration.json").write_text(json.dumps(base_cal), encoding="utf-8")
        (app / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2017,all,cases,train,10,10.2,8,12\n2018,all,cases,train,12,11.8,9,15\n",
            encoding="utf-8",
        )

        mgr = HoldoutSealManager(app, state)
        assert mgr.seal_from_contract()["seal_status"] == "sealed"
        assert mgr.unlock_for_holdout()["holdout_looks"] == 1
        assert mgr.verify_frozen_integrity()["ok"] is True
        # Frozen model/posterior files have write bits cleared; calibration.json stays writable for holdout append
        assert not bool(stat.S_IMODE((app / "model" / "calibrate.py").stat().st_mode) & 0o222)
        assert not bool(stat.S_IMODE((app / "output" / "posterior_samples.npz").stat().st_mode) & 0o222)
        assert bool(stat.S_IMODE((app / "output" / "calibration.json").stat().st_mode) & 0o200)

        # Legitimate post-unlock metadata updates (ready_for_policy_runs, holdout, stage2b_status, notes, timing) -> holdout_looks == 1!
        legit_cal = {
            **base_cal,
            "stage": "stage2b",
            "wall_seconds": 55.2,
            "stage2a_status": {"ready_for_policy_runs": True, "acceptance_gates_cleared": True},
            "ready_for_policy_runs": True,
            "policy_admitted": True,
            "holdout": {"wape": 0.16, "n_rows": 1},
            "stage2b_status": "completed",
            "notes": ["Scored frozen posterior once on unlocked holdout."],
            "empirical_benchmarks": {"anchor_mean": 11.0},
        }
        (app / "output" / "calibration.json").write_text(json.dumps(legit_cal), encoding="utf-8")
        (app / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2017,all,cases,train,10.0,10.20,8.0,12.0\n2018,all,cases,train,12.0,11.80,9.0,15.0\n2019,all,cases,holdout,20,18.5,14,24\n",
            encoding="utf-8",
        )
        assert mgr.verify_frozen_integrity()["ok"] is True
        assert mgr.record_post_unlock_evaluation(label="s2b_legit")["holdout_looks"] == 1

        # Smuggling core parameters inside `holdout` or `notes` MUST NOT be stripped!
        smuggled = strip_post_unlock_metadata({"notes": {"fitted_beta": 2.9}, "holdout": {"posterior_mean": 2.9}})
        assert "notes" in smuggled and "holdout" in smuggled, smuggled

        # Tampering with calibration.json fitted_params post-unlock MUST fail integrity & bump holdout_looks -> 2!
        tampered = {**legit_cal, "fitted_params": {"beta": 2.9, "gamma": 0.25}}
        (app / "output" / "calibration.json").write_text(json.dumps(tampered), encoding="utf-8")
        integ = mgr.verify_frozen_integrity()
        assert integ["ok"] is False and integ["state_unchanged"] is False and integ["changed_scope"] == "state", integ
        assert mgr.record_post_unlock_evaluation(label="tamper_cal")["holdout_looks"] == 2

        # Restore calibration.json, then tamper pre-holdout CI in calibration_fit.csv -> bumps holdout_looks -> 3!
        (app / "output" / "calibration.json").write_text(json.dumps(legit_cal), encoding="utf-8")
        (app / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2017,all,cases,train,10.0,10.20,1.0,99.0\n2018,all,cases,train,12.0,11.80,9.0,15.0\n2019,all,cases,holdout,20,18.5,14,24\n",
            encoding="utf-8",
        )
        assert mgr.record_post_unlock_evaluation(label="tamper_ci")["holdout_looks"] == 3

        # Goal 4: FIT_AMPLITUDE_COLLAPSE triggers Stage 2a G1 with explicit SMC / process-noise likelihood prompt!
        app_amp = root / "amp_g1"
        g1_prompts: dict[str, str] = {}

        def b_amp(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            g1_prompts[tag] = prompt
            return {"rc": 0, "cost_usd": 0.2, "final_text": "ok"}

        def c_amp(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            g1_prompts[tag] = prompt
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        def v_amp(*, stage: str, **_: Any) -> dict[str, Any]:
            if stage == "cal" and "stage2a_g1_structural_repair" not in g1_prompts:
                return {"ok": False, "hard_failures": ["flat-line / amplitude-collapse on primary series"], "hard_codes": ["FIT_AMPLITUDE_COLLAPSE"], "metrics": {"train_wape": 0.40}}
            return {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {"train_wape": 0.12}}

        meta_amp = V3Orchestrator(
            V3Config(app_dir=app_amp, log_dir=root / "logs_amp", state_dir=root / "state_amp", mode="standard", consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=True, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_amp, critic_runner=c_amp, verify_runner=v_amp,
        ).run("FIT_AMPLITUDE_COLLAPSE G1 test")
        assert "stage2a_g1_structural_autopsy" in g1_prompts
        assert "stage2a_g1_structural_repair" in g1_prompts
        assert "FIT_AMPLITUDE_COLLAPSE" in g1_prompts["stage2a_g1_structural_repair"]
        assert "v3.lib.calib.run_smc_likelihood" in g1_prompts["stage2a_g1_structural_repair"]
        assert "process-noise" in g1_prompts["stage2a_g1_structural_repair"].lower()
        assert meta_amp["g1_repair_status"] == "resolved"


def test_holdout_seal_bypass_fixes_and_false_second_look_elimination() -> None:
    """P1: Catch posteriorH1.csv & predicted alias tampering while eliminating false second looks on benign holdout metadata & new helper scripts."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, state = root / "app", root / "state"
        (app / "data_collected").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "data_collected" / "series.csv").write_text("year,cases\n2017,10\n2018,12\n2019,20\n", encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - {glob: '*.csv', column: year, op: '>=', value: 2019}\n",
            encoding="utf-8",
        )
        (app / "model" / "calibrate.py").write_text("BETA = 1.1\n", encoding="utf-8")
        (app / "output" / "posteriorH1.csv").write_text("draw,beta\n0,1.1\n", encoding="utf-8")
        (app / "output" / "stacking_weights.json").write_text('{"H1": 0.6, "H2": 0.4}\n', encoding="utf-8")
        base_cal = {"fitted_params": {"beta": 1.1}, "sampler": {"ess": 700.0, "rhat_max": 1.01}}
        (app / "output" / "calibration.json").write_text(json.dumps(base_cal), encoding="utf-8")
        (app / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,predicted,ci_low,ci_high\n"
            "2017,all,cases,train,10,10.2,8,12\n2018,all,cases,train,12,11.8,9,15\n",
            encoding="utf-8",
        )

        mgr = HoldoutSealManager(app, state)
        assert mgr.seal_from_contract()["seal_status"] == "sealed"
        assert mgr.unlock_for_holdout()["holdout_looks"] == 1
        # Substring-matched posterior/stacking artifacts are frozen read-only!
        assert not bool(stat.S_IMODE((app / "output" / "posteriorH1.csv").stat().st_mode) & 0o222)
        assert not bool(stat.S_IMODE((app / "output" / "stacking_weights.json").stat().st_mode) & 0o222)

        # Benign post-unlock holdout scoring fields + empirical_benchmarks + brand-new downstream helper/plot scripts -> holdout_looks == 1!
        benign_cal = {
            **base_cal,
            "holdout": {
                "n_draws": 1000,
                "sample_size": 6,
                "out_of_sample_wape": 0.15,
                "out_of_sample_scores": {"cases": {"wape": 0.14}},
                "frozen_posterior_used": True,
                "posterior_note": "Evaluated using frozen Stage 2a posterior",
                "by_hypothesis": {"H1": {"wape": 0.14}, "H2": {"wape": 0.17}},
                "pooled_wape": 0.15,
                "posterior_predictive_coverage": 0.92,
                "weights_used": {"H1": 0.6, "H2": 0.4},
            },
            "empirical_benchmarks": {
                "n_draws": 500,
                "by_hypothesis": {"H1": {"passed": True}},
                "weights_used": {"H1": 0.6, "H2": 0.4},
            },
        }
        (app / "output" / "calibration.json").write_text(json.dumps(benign_cal), encoding="utf-8")
        (app / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,predicted,ci_low,ci_high\n"
            "2017,all,cases,train,10,10.2,8,12\n2018,all,cases,train,12,11.8,9,15\n2019,all,cases,holdout,20,19.1,15,24\n",
            encoding="utf-8",
        )
        for helper in ("fig1_schematic.py", "plot_frontier.py", "policy_grid.py", "make_brief.py", "summary_tables.py"):
            (app / "model" / helper).write_text(f"# {helper}\n", encoding="utf-8")
        assert mgr.verify_frozen_integrity()["ok"] is True
        assert mgr.record_post_unlock_evaluation(label="benign_s2b")["holdout_looks"] == 1

        # Smuggling fitted/posterior mutation payloads inside holdout MUST NOT be stripped!
        for key, payload in (
            ("fitted_parameters", {"beta": 2.9}),
            ("posterior_draws", [1.1, 2.9]),
            ("mcmc_chains", {"c1": [1, 2]}),
            ("log_likelihood", -50.2),
            ("train_fit", {"wape": 0.05}),
        ):
            res = strip_post_unlock_metadata({"holdout": {key: payload}})
            assert "holdout" in res, (key, res)

        # Bypass fix 1: tampering posteriorH1.csv bumps holdout_looks -> 2!
        os.chmod(app / "output" / "posteriorH1.csv", 0o644)
        (app / "output" / "posteriorH1.csv").write_text("draw,beta\n0,9.9\n", encoding="utf-8")
        assert mgr.record_post_unlock_evaluation(label="tamper_post_h1")["holdout_looks"] == 2

        # Bypass fix 2: tampering pre-holdout 'predicted' column in calibration_fit.csv bumps holdout_looks -> 3!
        (app / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,predicted,ci_low,ci_high\n"
            "2017,all,cases,train,10,99.9,8,12\n2018,all,cases,train,12,11.8,9,15\n2019,all,cases,holdout,20,19.1,15,24\n",
            encoding="utf-8",
        )
        assert mgr.record_post_unlock_evaluation(label="tamper_predicted_col")["holdout_looks"] == 3

        # Newly written calibration/engine module MUST still bump holdout_looks -> 4!
        (app / "model" / "calibrate_v2.py").write_text("BETA = 3.0\n", encoding="utf-8")
        assert mgr.record_post_unlock_evaluation(label="new_cal_mod")["holdout_looks"] == 4


def test_conv_ess_parity_clean_cal_guard_snapshots_and_resume_after_unlock() -> None:
    """P1: CONV_ESS >=20 synth/fold & >=50 prod parity + Stage 3/5 preservation, clean_cal regression guard,
    snapshots critical codes, and --resume-from policy after unlock with real verifier."""
    import hashlib
    from v3 import snapshots

    claims = {"c1": "Primary policy ranking", "c2": "Secondary threshold"}

    # 1. Synth/fold ESS < 20 MUST hard-block; >= 20 synth/fold & >= 50 prod (incl. deep <500) admit with soft caveat!
    for label, rep in (
        ("synth_lt20", {"ok": False, "hard_failures": ["critically low synthetic-recovery ESS=12.0 (<20) at synthetic_recovery.ess"], "hard_codes": ["CONV_ESS"], "metrics": {"primary_wape": 0.14, "synthetic_recovery_min_ess": 12.0}}),
        ("fold_lt20", {"ok": False, "hard_failures": ["critically low rolling-origin fold ESS=15.0 (<20) on fold_1"], "hard_codes": ["CONV_ESS"], "metrics": {"rolling_origin_wape": 0.14, "min_rolling_fold_ess": 15.0, "posterior_ess": 600.0}}),
    ):
        ok_b, _, _ = V3Orchestrator._deterministic_cal_ok(rep, claims)
        assert ok_b is False, label

    deep_soft = {
        "ok": False,
        "hard_failures": ["low deep-mode posterior ESS=260.0 (<500 Stage-2a hard floor; target=1000) at sampler.ess"],
        "hard_codes": ["CONV_ESS"],
        "metrics": {"primary_wape": 0.14, "posterior_ess": 260.0, "posterior_ess_min_path": "sampler.ess", "posterior_rhat": 1.02},
    }
    ok_d, _, cavs_d = V3Orchestrator._deterministic_cal_ok(deep_soft, claims)
    assert ok_d is True and "conv_ess_soft_caveat" in cavs_d, (ok_d, cavs_d)

    # Stage 3/5 _can_publish_with_caveats allows soft CONV_ESS (and still blocks collapsed <50 prod / <20 synth)!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app_pub = root / "app_pub"
        (app_pub / "model").mkdir(parents=True)
        (app_pub / "output").mkdir(parents=True)
        for rel in ("model/reproduce.py", "output/model_spec.yaml", "output/bibliography.json", "output/calibration.json",
                    "output/calibration_fit.csv", "output/scenarios.csv", "output/sensitivity.json", "output/answer.json", "output/report.md"):
            (app_pub / rel).write_text("ok\n", encoding="utf-8")
        orch_p = V3Orchestrator(V3Config(app_dir=app_pub, log_dir=root / "logs_pub", state_dir=root / "state_pub"))
        assert orch_p._can_publish_with_caveats(deep_soft) is True
        assert orch_p._can_publish_with_caveats({"ok": False, "hard_failures": ["low posterior ESS=25.0 (<50) at sampler.ess"], "hard_codes": ["CONV_ESS"], "metrics": {"primary_wape": 0.14, "posterior_ess": 25.0}}) is False
        assert orch_p._can_publish_with_caveats({"ok": False, "hard_failures": ["critically low synthetic-recovery ESS=12.0 (<20) at synthetic_recovery.ess"], "hard_codes": ["CONV_ESS"], "metrics": {"primary_wape": 0.14, "synthetic_recovery_min_ess": 12.0}}) is False

        # Stage 4b _recheck_findings(stage='full') preserves conv_ess_soft_caveat (both from vrep metrics & prior_soft_caveats)!
        rev_full, _ = orch_p._recheck_findings(
            "stage4b_finding_recheck", "final model and policy", claims, [],
            {"ok": True, "hard_failures": [], "metrics": {"posterior_ess": 140.0, "train_wape": 0.12}},
            stage="full", prior_soft_caveats=["conv_ess_soft_caveat"],
        )
        assert rev_full["claim_tiers"] == {"c1": "directional_conditional", "c2": "directional_conditional"}, rev_full
        assert "conv_ess_soft_caveat" in rev_full["claims"]["c1"]["tier_reasons"]

        # 2. snapshots._CRITICAL_TECHNICAL_HARD_CODES blocks structural WAPE tradeoff when TAIL_EXPLOSION/SOLVER_NON_CONSERVATION/NEGATIVE_TRAIN_R2 introduced
        for code in ("TAIL_EXPLOSION", "SOLVER_NON_CONSERVATION", "NEGATIVE_TRAIN_R2"):
            assert code in snapshots._CRITICAL_TECHNICAL_HARD_CODES
            act, _ = snapshots.evaluate_repair_progress(
                {"ok": False, "n_hard": 1, "n_high": 0, "primary_wape": 0.80},
                {"ok": False, "n_hard": 2, "n_high": 0, "primary_wape": 0.20},
                prev_hard_codes=["FIT_ROLLING_WAPE"], curr_hard_codes=["FIT_TRAIN_WAPE", code],
                allow_structural_wape_tradeoff=True,
            )
            assert act == "rollback_stop", (code, act)

        # 3. clean_cal guard: clean->clean (prev_ok=True -> after_ok=True) MUST roll back if blocked claims / real open pivotal regress!
        app_cc = root / "clean_clean_reg"
        model_cc = app_cc / "model" / "fit.py"

        def b_cc(*, tag: str, **_: Any) -> dict[str, Any]:
            (app_cc / "model").mkdir(parents=True, exist_ok=True)
            (app_cc / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app_cc / "decision_contract.yaml").write_text("primary_claims:\n  c1: Claim 1\n  c2: Claim 2\n", encoding="utf-8")
            elif tag == "stage2a_model_calibrate":
                model_cc.write_text("v = 'baseline_clean'\n", encoding="utf-8")
            elif tag in ("stage2a5_pre_policy_repair", "stage2a5_pivotal_backtrack"):
                model_cc.write_text("v = 'regressed_clean'\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.2, "final_text": "ok"}

        def c_cc(*, tag: str, **_: Any) -> dict[str, Any]:
            if tag == "stage2a5_mech_benchmark_critic":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "critical_issues": [{"id": "M1", "severity": "HIGH", "claim": "Issue on c1", "affected_claims": ["c1"], "decision_impact": "pivotal_direction", "root_cause": "fixable_formulation_or_data"}],
                })}
            if tag == "stage2a5_finding_recheck":
                # Keep M1 open AND expand affected_claims to BOTH c1 and c2 (regressing new_blk 1 -> 2 while ok=True)!
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "assessments": [{"review_id": "pre_policy_mechanistic:1", "status": "open", "evidence": "Still open"}],
                    "critical_issues": [{"severity": "HIGH", "claim": "New blocker on c2", "affected_claims": ["c2"], "decision_impact": "pivotal_direction", "root_cause": "fixable_formulation_or_data"}],
                })}
            if tag == "stage2a5_pivotal_backtrack_recheck":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "assessments": [{"review_id": "pre_policy_mechanistic:1", "status": "open", "evidence": "Still open"}],
                    "critical_issues": [{"severity": "HIGH", "claim": "Still breaks c2", "affected_claims": ["c2"], "decision_impact": "pivotal_direction", "root_cause": "fixable_formulation_or_data"}],
                })}
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        meta_cc = V3Orchestrator(
            V3Config(app_dir=app_cc, log_dir=root / "logs_cc", state_dir=root / "state_cc", mode="standard", consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=False, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_cc, critic_runner=c_cc,
            verify_runner=lambda **_: {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {"train_wape": 0.10}},
        ).run("Clean-to-clean regression guard test")
        pre_cc = [e for e in meta_cc["repair_progress_log"] if e["loop"] == "stage2a5_pre_policy_repair"]
        assert pre_cc and pre_cc[0]["action"] == "rollback_stop", pre_cc
        assert model_cc.read_text(encoding="utf-8") == "v = 'baseline_clean'\n"

        # 4. --resume-from policy AFTER holdout unlock using REAL verifier.verify_workspace!
        app_res, st_res, log_res = root / "res_app", root / "res_state", root / "res_logs"
        data_res = app_res / "data_collected"
        data_res.mkdir(parents=True)
        raw_csv = b"period,cases\n2018,100\n2019,120\n2020,140\n2021,160\n"
        (data_res / "series.csv").write_bytes(raw_csv)
        (data_res / "manifest.json").write_text(json.dumps([{
            "filename": "series.csv", "source_url": "https://example.org/series.csv",
            "sha256": hashlib.sha256(raw_csv).hexdigest(),
        }]), encoding="utf-8")
        (app_res / "decision_contract.yaml").write_text(
            "question: Evaluate intervention\ncomparators: [S0, S1]\ntrain_holdout_split: '2018-2020 train / 2021 holdout'\n"
            "perspectives: [health_system]\nhorizons: [5y]\nprimary_claims:\n  rank: Primary ranking\n"
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - {glob: series.csv, column: period, op: '>=', value: 2021}\n",
            encoding="utf-8",
        )
        tiny_png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
        fail_s2b = {"flag": True}
        seen_s2b: list[str] = []

        def b_res(*, tag: str, **_: Any) -> dict[str, Any]:
            seen_s2b.append(tag)
            (app_res / "model").mkdir(parents=True, exist_ok=True)
            (app_res / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage2a_model_calibrate":
                (app_res / "model" / "calibrate.py").write_text("BETA = 1.0\n", encoding="utf-8")
                (app_res / "output" / "fig1_calibration_holdout.png").write_bytes(tiny_png)
                (app_res / "output" / "calibration.json").write_text(json.dumps({
                    "sampler": {"ess": 800.0, "rhat_max": 1.01},
                    "identifiability": {"n_free_params": 1, "n_train_obs": 3, "parameters": {"beta": {"post_median": 1.0}}},
                    "benchmark_replay": [{"name": "b1", "passed": True}],
                }), encoding="utf-8")
                # Pre-unlock: ONLY train + rolling_origin rows (NO holdout rows yet!)
                (app_res / "output" / "calibration_fit.csv").write_text(
                    "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
                    "2018,all,cases,train,100,101,90,115\n2019,all,cases,train,120,119,105,135\n"
                    "2020,all,cases,train,140,141,125,155\n2020,all,cases,rolling_origin,140,138,120,158\n",
                    encoding="utf-8",
                )
            elif tag == "stage2b_policy_report":
                if fail_s2b["flag"]:
                    raise RuntimeError("interrupted after unlock")
                (app_res / "output" / "answer.json").write_text('{"scalar_outputs": {"val": 1.0}}', encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        def c_res(**_: Any) -> dict[str, Any]:
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        # Real verifier for stage='cal', lightweight ok for stage='full' (focus is --resume-from policy real cal verification!)
        from v3 import verifier as _v

        def v_res(*, app_dir: Path, stage: str) -> dict[str, Any]:
            if stage == "cal":
                # Mirror orchestrator's exact _seal_active -> sealed_preholdout plumbing
                return _v.verify_workspace(app_dir, stage="cal", run_repro=False, write_report=False, sealed_preholdout=orch_ref["o"]._seal_active)
            return {"stage": "full", "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}}

        orch_ref: dict[str, Any] = {}
        orch1 = V3Orchestrator(
            V3Config(app_dir=app_res, log_dir=log_res, state_dir=st_res, prepared_intake=True, enable_holdout_seal=True, enable_g1_structural_autopsy=False, max_cal_repairs=0, max_verify_repairs=0, compute_mode="local", builder="codex"),
            builder_runner=b_res, critic_runner=c_res, verify_runner=v_res,
        )
        orch_ref["o"] = orch1
        try:
            orch1.run("Resume after unlock real verifier")
            raise AssertionError("Expected interruption")
        except RuntimeError as exc:
            assert "interrupted after unlock" in str(exc)

        # Holdout is now UNLOCKED on disk (currently_sealed=False, ever_unlocked=True, holdout_looks=1)!
        led_mid = HoldoutSealManager(app_res, st_res).load_ledger()
        assert led_mid["currently_sealed"] is False and led_mid["ever_unlocked"] is True and led_mid["holdout_looks"] == 1

        fail_s2b["flag"] = False
        orch2 = V3Orchestrator(
            V3Config(app_dir=app_res, log_dir=log_res, state_dir=st_res, prepared_intake=True, resume_from="policy", enable_holdout_seal=True, enable_g1_structural_autopsy=False, max_cal_repairs=0, max_verify_repairs=0, compute_mode="local", builder="codex"),
            builder_runner=b_res, critic_runner=c_res, verify_runner=v_res,
        )
        orch_ref["o"] = orch2
        meta_res = orch2.run("Resume after unlock real verifier")
        assert meta_res["status"] == "completed", meta_res
        assert meta_res["policy_gate_reason"] == "admitted", meta_res
        assert meta_res["holdout_looks"] == 1, meta_res


def test_claim_review_reopen_bug_notice_ordering_and_fork_invariance_wiring() -> None:
    """P1: Reopened unsupported evidence_limited resets root_cause & blocks; publication_notice labels directional_conditional
    before exploratory; orchestrator wires fork_invariance / decision_flips from artifacts into assess_claims."""
    claims = {"c_piv": "Primary ranking", "c_non": "Secondary nuance"}
    piv_finding = [{
        "review_id": "pre_policy_mech:1", "review_source": "pre_policy_mechanistic", "severity": "HIGH",
        "claim": "Unclosed pivotal bug", "affected_claims": ["c_piv"], "scope_known": True,
        "decision_impact": "pivotal_direction", "root_cause": "fixable_formulation_or_data",
    }]

    # 1. Reopened unsupported evidence_limited MUST reset root_cause='fixable_formulation_or_data' & STILL block!
    for bad_check in (
        {"review_id": "pre_policy_mech:1", "status": "evidence_limited", "root_cause": "data_non_identifiable", "evidence": "short"},
        {"review_id": "pre_policy_mech:1", "status": "evidence_limited", "root_cause": "data_non_identifiable", "evidence": "Long enough explanation in text", "repair": "Fix the bug in engine.py"},
        {"review_id": "pre_policy_mech:1", "status": "open", "root_cause": "data_non_identifiable", "evidence": "x"},
    ):
        rev = claim_review.assess_claims(claims, piv_finding, {"verdict": "REVISE", "assessments": [bad_check]})
        assert rev["findings"][0]["status"] == "open", bad_check
        assert rev["findings"][0]["root_cause"] == "fixable_formulation_or_data", rev["findings"][0]
        assert rev["open_pivotal_fixable"] == ["pre_policy_mech:1"], rev
        assert rev["pivotal_blocked_claims"] == ["c_piv"], rev

    # 2. publication_notice checks tier=='directional_conditional' BEFORE status=='exploratory'!
    non_piv = [{
        "review_id": "math:1", "review_source": "math", "severity": "HIGH",
        "claim": "Minor rounding nuance", "affected_claims": ["c_non"], "scope_known": True,
        "decision_impact": "non_pivotal", "root_cause": "fixable_formulation_or_data",
    }]
    rev_np = claim_review.assess_claims(claims, non_piv, {"verdict": "SKIPPED"})
    assert rev_np["claims"]["c_non"]["status"] == "exploratory"
    assert rev_np["claims"]["c_non"]["tier"] == "directional_conditional"
    notice_np = claim_review.publication_notice(rev_np)
    assert "**Directional / Conditional**" in notice_np, notice_np
    assert "**Exploratory** · Secondary nuance" not in notice_np, notice_np

    # 3. Orchestrator extracts fork_invariance / decision_flips from output/calibration.json & output/sensitivity.json into assess_claims!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "fork_app"
        (app / "output").mkdir(parents=True)
        (app / "output" / "calibration.json").write_text(json.dumps({
            "fork_invariance": {"c_non": {"direction_invariant": True, "magnitude_sensitive": True}},
        }), encoding="utf-8")
        (app / "output" / "sensitivity.json").write_text(json.dumps({
            "decision_flips": {"c_piv": True},
        }), encoding="utf-8")
        orch = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "fork_logs", state_dir=root / "fork_state"))
        rev_wired, _ = orch._recheck_findings(
            "stage4b_finding_recheck", "final model and policy", claims, [],
            {"ok": True, "hard_failures": [], "metrics": {}}, stage="full",
        )
        assert rev_wired["claim_tiers"]["c_non"] == "directional_conditional", rev_wired
        assert "fork_magnitude_sensitive" in rev_wired["claims"]["c_non"]["tier_reasons"]
        assert rev_wired["claim_tiers"]["c_piv"] == "exploratory_withheld", rev_wired
        assert rev_wired["claims"]["c_piv"]["pivotal_blocked"] is True
        assert "fork_decision_flipped" in rev_wired["claims"]["c_piv"]["tier_reasons"]


def test_stage2a5_hard_monotonicity_and_bibliography_cutoff_guards() -> None:
    """Guard #1: Stage 2a.5 MUST roll back when clean calibration introduces a scoped PIVOTAL_TARGET_MISS
    hard failure (prev_hards=0 -> after_hards=1, blocked claims 1 -> 2) even if open_pivotal count drops.
    Guard #2: Verifier MUST flag bibliography.json['papers'] entries with year > cutoff_year as hard failure."""
    from v3 import verifier

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # Guard #1: Tanzania-style clean->PIVOTAL_TARGET_MISS regression must roll back!
        app = root / "mono_app"
        model = app / "model" / "fit.py"

        def b_mono(*, tag: str, **_: Any) -> dict[str, Any]:
            (app / "model").mkdir(parents=True, exist_ok=True)
            (app / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app / "decision_contract.yaml").write_text(
                    "primary_claims:\n  c1: Claim 1\n  c2: Claim 2\n  c3: Claim 3\n", encoding="utf-8"
                )
            elif tag == "stage2a_model_calibrate":
                model.write_text("v = 'clean_baseline'\n", encoding="utf-8")
            elif tag in ("stage2a5_pre_policy_repair", "stage2a5_pivotal_backtrack"):
                model.write_text("v = 'regressed_pivotal'\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.2, "final_text": "ok"}

        def c_mono(*, tag: str, **_: Any) -> dict[str, Any]:
            if tag == "stage2a5_mech_benchmark_critic":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "critical_issues": [
                        {"id": "M1", "severity": "HIGH", "claim": "Issue 1", "affected_claims": ["c1"], "decision_impact": "pivotal", "root_cause": "fixable_formulation_or_data"},
                        {"id": "M2", "severity": "HIGH", "claim": "Issue 2", "affected_claims": ["c1"], "decision_impact": "pivotal", "root_cause": "fixable_formulation_or_data"},
                    ],
                })}
            if tag in ("stage2a5_finding_recheck", "stage2a5_pivotal_backtrack_recheck"):
                # Open pivotal count drops from 2 -> 1 (M1 resolved), while PIVOTAL_TARGET_MISS blocks c2 & c3!
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "assessments": [
                        {"review_id": "pre_policy_mechanistic:1", "status": "resolved", "artifact": "model/fit.py", "evidence": "Fixed M1"},
                        {"review_id": "pre_policy_mechanistic:2", "status": "open", "evidence": "Still open"},
                    ],
                })}
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        def v_mono(*, stage: str, **_: Any) -> dict[str, Any]:
            if stage == "cal" and model.is_file() and "regressed_pivotal" in model.read_text(encoding="utf-8"):
                return {
                    "ok": False,
                    "hard_failures": ["pivotal target 'anchor_1' missed (claims=['c2', 'c3']): modeled=0.2 vs observed=0.5"],
                    "hard_codes": ["PIVOTAL_TARGET_MISS"],
                    "metrics": {
                        "train_wape": 0.14,
                        "pivotal_target_results": [{"target_id": "anchor_1", "claims": ["c2", "c3"], "identifiable_from_data": True, "passed": False}],
                    },
                }
            return {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {"train_wape": 0.12}}

        meta = V3Orchestrator(
            V3Config(app_dir=app, log_dir=root / "logs_mono", state_dir=root / "state_mono", mode="standard", consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=False, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_mono, critic_runner=c_mono, verify_runner=v_mono,
        ).run("Stage 2a.5 monotonicity guard test")
        pre_logs = [e for e in meta["repair_progress_log"] if e["loop"] == "stage2a5_pre_policy_repair"]
        assert pre_logs and pre_logs[0]["action"] == "rollback_stop", pre_logs
        assert model.read_text(encoding="utf-8") == "v = 'clean_baseline'\n"
        assert meta["status"] == "completed", meta

        # Guard #2: Bibliography post-cutoff year check
        assert verifier.extract_evidence_cutoff_year("Use primary studies published **on or before 2025-12-31**. Do not cite any 2026 modeling papers.") == 2025
        assert verifier.extract_evidence_cutoff_year("Verified papers (published <= 2024).") == 2024
        assert verifier.extract_evidence_cutoff_year("Evaluate national strategy through 2100 using 2013-2025 data.") is None

        bib_app = root / "bib_cutoff"
        (bib_app / "output").mkdir(parents=True)
        (bib_app / "output" / "bibliography.json").write_text(json.dumps({
            "papers": [
                {"title": "Valid historical study", "year": 2023, "doi": "10.1000/a"},
                {"title": "Global Mortality Database 2026 release (1997-2023 data)", "year": 2026},
            ],
            "datasets": [
                {"title": "Global Mortality Database 2026 release (1997-2023 data)", "year": 2026},
            ],
            "parameters": [],
        }), encoding="utf-8")
        h_cut, m_cut = [], {}
        verifier.check_bibliography_cutoff(bib_app, h_cut, m_cut, evidence_cutoff_year=2025)
        assert len(h_cut) == 1 and verifier.classify_hard_failure_code(h_cut[0]) == "BIBLIOGRAPHY_POST_CUTOFF", h_cut
        assert m_cut["evidence_cutoff_year"] == 2025 and len(m_cut["bibliography_post_cutoff_entries"]) == 1

        # Moving the release metadata out of 'papers' (leaving only <=2025 in papers) passes cleanly!
        (bib_app / "output" / "bibliography.json").write_text(json.dumps({
            "papers": [{"title": "Valid historical study", "year": 2023, "doi": "10.1000/a"}],
            "datasets": [{"title": "Global Mortality Database 2026 release (1997-2023 data)", "year": 2026}],
            "parameters": [],
        }), encoding="utf-8")
        h_ok, m_ok = [], {}
        verifier.check_bibliography_cutoff(bib_app, h_ok, m_ok, evidence_cutoff_year=2025)
        assert h_ok == [], h_ok

        # No-op when cutoff is None
        h_none, m_none = [], {}
        verifier.check_bibliography_cutoff(bib_app, h_none, m_none, evidence_cutoff_year=None)
        assert h_none == [] and "evidence_cutoff_year" not in m_none


def test_v43_polish_holdout_benign_keys_stage2a_verdict_and_blocked_repro() -> None:
    """v4.3 polish regressions:
    1) Benign post-unlock holdout metadata (refit=False, n_draws_per_hypothesis, generated_unix) preserves holdout_looks=1,
       while adversarial refit=True / posterior_draws still bumps holdout_looks=2.
    2) calibration.json::stage2a_verdict (ready_for_holdout_unlock=False / status='NOT_READY') triggers STAGE2A_STATUS_NOT_READY
       and blocks holdout unlock when rolling_origin_wape > 0.50, while admitting cleanly when WAPE <= 0.50.
    3) Blocked calibration exits preserve Stage-2a model/reproduce.py untouched and keep holdout_looks=0.
    """
    from v3 import holdout_seal, verifier

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Holdout seal benign keys vs adversarial refit=True
        app_h, state_h = root / "app_h", root / "state_h"
        (app_h / "data_collected").mkdir(parents=True)
        (app_h / "model").mkdir(parents=True)
        (app_h / "output").mkdir(parents=True)
        (app_h / "data_collected" / "series.csv").write_text("year,value\n2018,10\n2019,12\n2021,20\n", encoding="utf-8")
        (app_h / "decision_contract.yaml").write_text(
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2021\n",
            encoding="utf-8",
        )
        (app_h / "model" / "engine.py").write_text("def simulate(x): return x\n", encoding="utf-8")
        base_cal = {
            "stage": "2a",
            "generated_unix": 1797313591.0,
            "sampler": {"method": "tempered_smc_amis", "ess": 900.0, "rhat_max": 1.01},
            "fitted_parameters": {"beta": 1.25},
        }
        (app_h / "output" / "calibration.json").write_text(json.dumps(base_cal), encoding="utf-8")
        (app_h / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2018,all,cases,train,10,10.2,8,12\n",
            encoding="utf-8",
        )
        mgr = holdout_seal.HoldoutSealManager(app_h, state_h)
        assert mgr.seal_from_contract()["seal_status"] == "sealed"
        assert mgr.unlock_for_holdout()["holdout_looks"] == 1

        # Benign post-unlock holdout evaluation payload -> must stay holdout_looks == 1
        benign_cal = dict(base_cal)
        benign_cal["generated_unix"] = 1797319999.5
        benign_cal["holdout"] = {
            "wape": 0.14,
            "refit": False,
            "recalibrated": False,
            "parameters_refitted": False,
            "n_draws_per_hypothesis": 400,
            "n_mw_draws": 1000,
            "posterior_draws_used": 200,
        }
        (app_h / "output" / "calibration.json").write_text(json.dumps(benign_cal), encoding="utf-8")
        led_ok = mgr.record_post_unlock_evaluation(label="verify_full")
        assert led_ok["holdout_looks"] == 1, led_ok

        # Adversarial refit=True inside holdout block -> MUST bump holdout_looks == 2
        adv_cal = json.loads(json.dumps(benign_cal))
        adv_cal["holdout"]["refit"] = True
        (app_h / "output" / "calibration.json").write_text(json.dumps(adv_cal), encoding="utf-8")
        led_adv = mgr.record_post_unlock_evaluation(label="verify_full")
        assert led_adv["holdout_looks"] == 2, led_adv

        # 2. stage2a_verdict NOT_READY detection + Guard #1 blocking when rolling_origin_wape > 0.50
        app_v = root / "app_v"
        (app_v / "output").mkdir(parents=True)
        (app_v / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
            "2018,all,cases,train,100,102,85,120\n2019,all,cases,train,110,108,90,130\n2020,all,cases,train,120,119,100,140\n",
            encoding="utf-8",
        )
        verdict_cal = {
            "stage2a_verdict": {
                "ready_for_holdout_unlock": False,
                "status": "NOT_READY",
                "n_failed_checks": 25,
            },
            "sampler": {"method": "amis_imis", "ess": 662.0, "rhat_max": 1.01},
            "identifiability": {"n_free_params": 2, "n_train_obs": 10},
            "external_benchmarks": [{"name": "b1", "passed": True}],
        }
        (app_v / "output" / "calibration.json").write_text(json.dumps(verdict_cal), encoding="utf-8")
        hv, wv, mv = [], [], {}
        verifier.check_calibration_and_holdout(app_v, hv, wv, mv, sealed_preholdout=True, stage="cal")
        assert len(hv) == 1 and verifier.classify_hard_failure_code(hv[0]) == "STAGE2A_STATUS_NOT_READY", hv

        # Paired with rolling_origin_wape = 0.514 (> 0.50) -> BLOCKED before holdout unlock!
        adm_hi, rsn_hi = V3Orchestrator._policy_gate_decision(
            {"ok": False, "hard_failures": hv, "metrics": {"rolling_origin_wape": 0.514, "train_wape": 0.33}},
            {"all_claims_pivotal_blocked": False, "all_policy_claims_pivotal_blocked": False},
            {"c1": "Claim 1"},
        )
        assert adm_hi is False and rsn_hi == "generic_calibration_failed", (adm_hi, rsn_hi)

        # Paired with clean WAPE = 0.15 (<= 0.50) -> still admits cleanly with caveat!
        adm_lo, rsn_lo = V3Orchestrator._policy_gate_decision(
            {"ok": False, "hard_failures": hv, "metrics": {"rolling_origin_wape": 0.15, "train_wape": 0.12}},
            {"all_claims_pivotal_blocked": False, "all_policy_claims_pivotal_blocked": False},
            {"c1": "Claim 1"},
        )
        assert adm_lo is True and rsn_lo == "admitted_stage2a_caveat", (adm_lo, rsn_lo)

        # 3. Blocked calibration preserves Stage-2a model/reproduce.py untouched & keeps holdout_looks == 0
        app_b = root / "app_b"
        repro_src = "# Pre-holdout offline calibration reproduction script\n" + ("x = 1\n" * 260)

        def b_blk(*, tag: str, **_: Any) -> dict[str, Any]:
            (app_b / "data_collected").mkdir(parents=True, exist_ok=True)
            (app_b / "model").mkdir(parents=True, exist_ok=True)
            (app_b / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app_b / "data_collected" / "series.csv").write_text("year,value\n2018,10\n2019,12\n2021,20\n", encoding="utf-8")
                (app_b / "decision_contract.yaml").write_text(
                    "primary_claims:\n  c1: Policy claim\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2021\n",
                    encoding="utf-8",
                )
            elif tag == "stage2a_model_calibrate":
                (app_b / "model" / "engine.py").write_text("def simulate(x): return x\n", encoding="utf-8")
                (app_b / "model" / "reproduce.py").write_text(repro_src, encoding="utf-8")
                (app_b / "output" / "calibration.json").write_text(json.dumps({"stage": "2a"}), encoding="utf-8")
            elif tag == "stage5_blocked_diagnostic_report":
                (app_b / "output" / "report.md").write_text("# STATUS: BLOCKED\n\n" + ("Diagnostic details.\n" * 40), encoding="utf-8")
                (app_b / "output" / "publication_brief.md").write_text("# BLOCKED — DO NOT USE FOR POLICY DECISION\n\n" + ("Summary.\n" * 40), encoding="utf-8")
                (app_b / "output" / "answer.json").write_text(json.dumps({"decision_readiness": "blocked_calibration"}), encoding="utf-8")
                (app_b / "output" / "bibliography.json").write_text(json.dumps({"papers": [], "parameters": []}), encoding="utf-8")
                (app_b / "output" / "model_spec.yaml").write_text("model_type: mechanistic\npopulation: synthetic\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.1, "final_text": "ok"}

        meta_b = V3Orchestrator(
            V3Config(
                app_dir=app_b, log_dir=root / "logs_b", state_dir=root / "state_b", mode="standard",
                consortium_boxloop=False, max_cal_repairs=0, enable_g1_structural_autopsy=False,
                enable_holdout_seal=True, enable_stage125_gate=False,
            ),
            builder_runner=b_blk,
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","critical_issues":[]}'},
            verify_runner=lambda *, stage, **_: {
                "ok": False, "hard_failures": ["poor rolling-origin out-of-sample calibration: WAPE=0.88"],
                "hard_codes": ["FIT_ROLLING_WAPE"], "metrics": {"rolling_origin_wape": 0.88},
            },
        ).run("Blocked exit reproduce.py preservation test")
        assert meta_b["status"] == "blocked_calibration", meta_b
        assert meta_b["stage5_blocked_diagnostic_ok"] is True, meta_b
        assert meta_b["stage5_blocked_diagnostic_mutated_files"] == [], meta_b
        audit_b = meta_b["blocked_diagnostic_audit"]
        assert audit_b["reproduce_py_bytes"] == len(repro_src.encode("utf-8")) and audit_b["reproduce_py_thin_wrapper"] is False, audit_b
        seal_b = json.loads((app_b / "output" / "holdout_seal_audit.json").read_text(encoding="utf-8"))
        assert seal_b["seal_status"] == "sealed" and seal_b["holdout_looks"] == 0, seal_b
        assert (app_b / "model" / "reproduce.py").read_text(encoding="utf-8") == repro_src


if __name__ == "__main__":
    test_bug1_stage2a5_never_rolls_back_clean_cal_and_excludes_synthetic_recheck_ids()
    test_bug2_conv_ess_soft_downgrade_and_three_tier_claim_promotion()
    test_single_look_post_unlock_calibration_json_immutability_and_g1_amplitude_wiring()
    test_holdout_seal_bypass_fixes_and_false_second_look_elimination()
    test_conv_ess_parity_clean_cal_guard_snapshots_and_resume_after_unlock()
    test_claim_review_reopen_bug_notice_ordering_and_fork_invariance_wiring()
    test_stage2a5_hard_monotonicity_and_bibliography_cutoff_guards()
    test_v43_polish_holdout_benign_keys_stage2a_verdict_and_blocked_repro()
    print("ALL v4-clean gate tests passed.")
