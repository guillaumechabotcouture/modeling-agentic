"""Comprehensive regression suite for v4.7.1 Wave-5 fixes (Issues #556-#562)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from v3 import claim_review, consortium, handoff, verifier
from v3._verifier.calibration import _audit_ensemble_stacking, check_calibration_and_holdout
from v3._verifier.policy import check_invariants_and_policy
from v3._verifier.repro import (
    _build_cleanroom_env,
    _run_cleanroom_coupling_probe,
    _validate_probe_common,
    check_offline_reproduction,
    check_pre_unlock_frozen_probe,
)
from v3.holdout_seal import HoldoutSealManager
from v3.lib import artifacts, calib, cea
from v3.lib.fit_contract import compute_group_aware_wape, redact_stream_metadata_for_sealed
from v3.orchestrator import V3Config, V3Orchestrator
from v3.snapshots import compute_exact_total_cost, evaluate_repair_progress, score_workspace_state


# ---------------------------------------------------------------------------
# Issue #556: split-specific scoring_role_by_split & rolled-back metadata reconciliation
# ---------------------------------------------------------------------------

def test_556_split_specific_scoring_role_and_sealed_redaction() -> None:
    stream_meta = {
        "notif_share_55plus": {
            "units": "proportion",
            "scoring_role_by_split": {
                "train": "derived_summary",
                "holdout": "holdout_independent_target",
            },
        },
        "cases_total": {"units": "cases", "scoring_role": "primary"},
    }
    rows = [
        {"split": "train", "metric": "cases_total", "stratum": "all", "period": "2018", "observed": "100", "modeled": "105"},
        {"split": "train", "metric": "notif_share_55plus", "stratum": "all", "period": "2018", "observed": "0.30", "modeled": "0.90"},
        {"split": "holdout", "metric": "notif_share_55plus", "stratum": "all", "period": "2022", "observed": "0.32", "modeled": "0.34"},
    ]
    tr = compute_group_aware_wape([r for r in rows if r["split"] == "train"], stream_meta=stream_meta)
    ho = compute_group_aware_wape([r for r in rows if r["split"] == "holdout"], stream_meta=stream_meta)
    assert len(tr["scored_rows"]) == 1 and tr["scored_rows"][0]["metric"] == "cases_total"
    assert len(tr["excluded_streams"]) == 1
    assert len(ho["scored_rows"]) == 1 and ho["scored_rows"][0]["metric"] == "notif_share_55plus"
    assert abs(ho["overall_wape_exact"] - (0.02 / 0.32)) < 1e-6

    # Sealed redaction strips holdout keys inside scoring_role_by_split while preserving train role
    redacted = redact_stream_metadata_for_sealed(stream_meta, allow_holdout=False)
    assert redacted["notif_share_55plus"]["scoring_role_by_split"] == {"train": "derived_summary"}


def test_556_reconcile_rolled_back_metadata_preserves_monotonic_on_model_edits() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, state = root / "app", root / "state"
        (app / "data_collected").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "data_collected" / "series.csv").write_text("year,val\n2019,10\n2020,12\n2022,15\n", encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            "holdout_seal:\n  strict_single_look: true\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2022\n",
            encoding="utf-8",
        )
        (app / "model" / "engine.py").write_text("X = 1\n", encoding="utf-8")
        (app / "output" / "calibration.json").write_text('{"ok": true}\n', encoding="utf-8")
        (app / "output" / "stream_metadata.json").write_text('{"schema": 1, "streams": {}}\n', encoding="utf-8")

        mgr = HoldoutSealManager(app, state)
        mgr.seal_from_contract()
        led0 = mgr.unlock_for_holdout()
        assert led0["holdout_looks"] == 1
        pre_digests = list(led0["seen_post_unlock_frozen_digests"])

        # Case A: brief stream_metadata.json edit followed by exact restore -> reconciles cleanly
        sm_p = app / "output" / "stream_metadata.json"
        orig_sm = sm_p.read_bytes()
        os.chmod(sm_p, 0o644)
        sm_p.write_text('{"schema": 1, "streams": {"a": {"units": "cases"}}}\n', encoding="utf-8")
        led_mut = mgr.record_post_unlock_evaluation(label="stage3_verify")
        assert led_mut["holdout_looks"] == 2
        sm_p.write_bytes(orig_sm)
        assert mgr.reconcile_rolled_back_metadata_attempt(pre_digests) is True
        led_rec = mgr.load_ledger()
        assert led_rec["holdout_looks"] == 1
        assert len(led_rec["rolled_back_metadata_attempts"]) == 1

        # Case B: model/engine.py mutation MUST NEVER be reconciled away even after restore!
        eng_p = app / "model" / "engine.py"
        orig_eng = eng_p.read_bytes()
        os.chmod(eng_p, 0o644)
        eng_p.write_text("X = 999\n", encoding="utf-8")
        led_code = mgr.record_post_unlock_evaluation(label="stage3_verify")
        assert led_code["holdout_looks"] == 2
        eng_p.write_bytes(orig_eng)
        assert mgr.reconcile_rolled_back_metadata_attempt(pre_digests) is False
        assert mgr.load_ledger()["holdout_looks"] == 2


# ---------------------------------------------------------------------------
# Issue #557: Stage-2a5 monotonic backtrack, policy_gate fail-closed, contract rhat,
#             direct draw split-Rhat, nested ensemble_stacking.all_arms, regularized w_map
# ---------------------------------------------------------------------------

def test_557_stage2a5_rejects_open_pivotal_regression_3_to_4() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        model_p = app / "model" / "engine.py"

        def b_fn(*, tag: str, **_: Any) -> dict[str, Any]:
            (app / "model").mkdir(parents=True, exist_ok=True)
            (app / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app / "decision_contract.yaml").write_text(
                    "primary_claims:\n  c1: Claim 1\n  c2: Claim 2\n", encoding="utf-8"
                )
            elif tag == "stage2a_model_calibrate":
                model_p.write_text("v = 'baseline'\n", encoding="utf-8")
            elif tag == "stage2a5_pivotal_backtrack":
                model_p.write_text("v = 'worsened'\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.2, "final_text": "ok"}

        def c_fn(*, tag: str, **_: Any) -> dict[str, Any]:
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "critical_issues": [
                            {"id": "M1", "severity": "HIGH", "claim": "Engine bug 1", "affected_claims": ["c1"], "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
                            {"id": "M2", "severity": "HIGH", "claim": "Engine bug 2", "affected_claims": ["c2"], "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
                        ],
                    }),
                }
            if tag == "stage2a_visual_cal_critic":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "critical_issues": [
                            {"id": "V1", "severity": "HIGH", "claim": "Calibration bug 3", "affected_claims": ["c1"], "decision_impact": "pivotal", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
                        ],
                    }),
                }
            if tag == "stage2a5_pivotal_backtrack_recheck":
                # Closes 1 prior finding while introducing 2 new HIGH pivotal findings -> 3 -> 4 regression!
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "assessments": [
                            {"review_id": "pre_policy_mechanistic:1", "status": "resolved", "artifact": "model/engine.py", "evidence": "closed"},
                            {"review_id": "pre_policy_mechanistic:2", "status": "open", "evidence": "open"},
                            {"review_id": "pre_policy_visual:1", "status": "open", "evidence": "open"},
                        ],
                        "critical_issues": [
                            {"severity": "HIGH", "claim": "New engine regression A", "affected_claims": ["c1"], "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
                            {"severity": "HIGH", "claim": "New engine regression B", "affected_claims": ["c2"], "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
                        ],
                    }),
                }
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        meta = V3Orchestrator(
            V3Config(
                app_dir=app, log_dir=root / "logs", state_dir=root / "state",
                mode="standard", consortium_boxloop=False, max_cal_repairs=0,
                enable_g1_structural_autopsy=False, enable_holdout_seal=False, enable_stage125_gate=False,
            ),
            builder_runner=b_fn,
            critic_runner=c_fn,
            verify_runner=lambda **kw: {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {}},
        ).run("Test 557 monotonic backtrack")
        bt_logs = [e for e in meta["repair_progress_log"] if e["loop"] == "stage2a5_pivotal_backtrack"]
        assert bt_logs and bt_logs[0]["action"] == "rollback_stop", bt_logs
        assert model_p.read_text(encoding="utf-8") == "v = 'baseline'\n"
        # Also blocked BEFORE Stage 2b because rollback left unresolved engine blockers!
        assert meta["status"] == "blocked_calibration", meta["status"]


def test_557_policy_gate_blocks_after_stage2a5_rollback_with_engine_blockers() -> None:
    claims = {"c1": "Claim 1", "c2": "Claim 2"}
    pre_rev = {
        "source": "stage2a5_pivotal_backtrack_rolled_back",
        "study_admission": "admit_scoped",
        "all_claims_pivotal_blocked": False,
        "all_policy_claims_pivotal_blocked": False,
        "claim_tiers": {"c1": "exploratory_withheld", "c2": "directional_conditional"},
        "open_pivotal_fixable": ["pre_policy_mechanistic:1", "pre_policy_mechanistic:2"],
        "findings": [
            {"review_id": "pre_policy_mechanistic:1", "review_source": "pre_policy_mechanistic", "severity": "HIGH", "defect_scope": "model_or_policy", "affected_claims": ["c1"], "scope_known": True},
            {"review_id": "pre_policy_mechanistic:2", "review_source": "pre_policy_mechanistic", "severity": "HIGH", "defect_scope": "model_or_policy", "affected_claims": ["c2"], "scope_known": True},
        ],
    }
    admitted, reason = V3Orchestrator._policy_gate_decision({"ok": True, "hard_failures": []}, pre_rev, claims)
    assert admitted is False and reason == "stage2a5_engine_blockers_unresolved", (admitted, reason)


def test_557_contract_rhat_frozen_draws_split_rhat_all_arms_and_regularized_weights() -> None:
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "output").mkdir(parents=True)
        (app / "decision_contract.yaml").write_text(
            "guardrails_fail_closed:\n  convergence:\n    rhat_max: 1.05\n",
            encoding="utf-8",
        )
        (app / "output" / "calibration_fit.csv").write_text(
            "split,metric,stratum,period,observed,modeled,ci_low,ci_high\n"
            "train,cases,all,2018,100,101,90,110\n"
            "train,cases,all,2019,110,109,98,120\n"
            "rolling_origin,cases,all,2020,120,118,105,130\n",
            encoding="utf-8",
        )
        # Save unconverged multi-chain posterior draws (2 wildly separated chains)
        rng = np.random.default_rng(7)
        c0 = rng.normal(1.0, 0.05, size=40)
        c1 = rng.normal(3.0, 0.05, size=40)
        np.savez(
            app / "output" / "posterior_draws.npz",
            chain_id=np.array([0] * 40 + [1] * 40),
            beta=np.concatenate([c0, c1]),
        )
        # H2 has raw weight 0.0 but regularized scenario_weight 0.25 -> MUST be audited!
        # ensemble_stacking puts weights under all_arms -> MUST be unwrapped (n_models == 2, NOT 0)!
        same_h1_ident = {"n_free_params": 2, "n_train_obs": 10, "parameters": {"beta": {"prior_mean": 1.0, "prior_sd": 0.5, "post_median": 1.0}}}
        cal_doc = {
            "sampler": {"method": "mcmc", "ess": 520.0, "rhat_max": 1.12},
            "pre_lock_sanity": {"prior_wall_passed": False},
            "ensemble_stacking": {
                "all_arms": {
                    "weights": {"H1": 1.0, "H2": 0.0},
                    "regularized_weights": {"H1": 0.75, "H2": 0.25},
                    "min_fold_ess_observed": 1.03,
                    "n_rows_total": 15,
                    "n_rows_used": 3,
                    "n_degenerate_rows_excluded": 12,
                    "stacking_reliability": "degraded_low_fold_ess",
                    "fold_rhat_max": {"H2": {"ro2": 1.67}},
                }
            },
            "hypotheses": {
                "H1": {"ess": 520.0, "rhat_max": 1.03, "identifiability": same_h1_ident},
                "H2": {"ess": 25.0, "rhat_max": 1.12, "identifiability": {"n_free_params": 2, "n_train_obs": 10, "parameters": {"gamma": {"prior_mean": 0.5, "prior_sd": 0.2, "post_median": 0.5}}}},
            },
            "identifiability": {
                "n_free_params": 2,
                "n_train_obs": 10,
                "by_hypothesis": {"H1": dict(same_h1_ident)},
            },
        }
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")

        hard: list[str] = []
        warn: list[str] = []
        metrics: dict[str, Any] = {}
        check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")

        assert metrics["contract_rhat_max"] == 1.05
        assert any("contract rhat_max=1.05" in h for h in hard), hard
        assert any("direct split-R-hat on frozen posterior draws" in h for h in hard), hard
        assert metrics["frozen_draws_split_rhat_max"] > 2.0
        # H2 low ESS=25 (<50) was audited because regularized_weights['H2'] == 0.25!
        assert any("ESS=25.0" in h for h in hard), hard
        # ensemble_stacking.all_arms unwrapped cleanly + max_fold_rhat populated!
        ea = metrics["ensemble_stacking_audit"]
        assert ea["n_models"] == 2 and ea["min_fold_ess"] == 1.03 and ea["max_fold_rhat"] == 1.67, ea
        assert ea["stacking_reliability"] == "degraded_low_fold_ess"
        assert any("3/15 usable rows" in h for h in hard), hard
        assert any("max fold R-hat=1.670" in h for h in hard), hard
        # Identical H1 identifiability was NOT duplicated into both "H1" and "hypotheses.H1"
        by_h_keys = list((metrics["identifiability"].get("by_hypothesis") or {}).keys())
        assert by_h_keys == ["H1", "hypotheses.H2"], by_h_keys
        # prior_wall_passed=False surfaced clearly in metrics and warning
        assert metrics.get("pre_lock_sanity_prior_wall_passed") is False
        assert any("PRIOR_WALL_PILEUP" in w for w in warn), warn


# ---------------------------------------------------------------------------
# Issue #558: Lexicographic rollback comparator, vm_job sync pruning, quarantine probe
# ---------------------------------------------------------------------------

def test_558_lexicographic_deliverable_comparator_never_rolls_back_first_calibration() -> None:
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "output").mkdir(parents=True)
        # Stage 12 timed out with 0 calibration deliverables -> 5 hard failures, 2 missing core deliverables
        s12 = score_workspace_state(app, {"stage": "cal", "ok": False, "hard_failures": ["a", "b", "c", "d", "e"]})
        assert s12["missing_core_deliverables"] == 2
        # Stage 13 produced calibration.json + calibration_fit.csv -> 18 internal hard failures, 0 missing core deliverables
        (app / "output" / "calibration.json").write_text('{"ok": false}\n', encoding="utf-8")
        (app / "output" / "calibration_fit.csv").write_text("split,metric,period,observed,modeled\ntrain,cases,2019,10,12\n", encoding="utf-8")
        s13 = score_workspace_state(app, {"stage": "cal", "ok": False, "hard_failures": [f"h{i}" for i in range(18)]})
        assert s13["missing_core_deliverables"] == 0

        action, reason = evaluate_repair_progress(s12, s13)
        assert action == "continue_improved" and reason == "created_core_deliverables:2->0", (action, reason)
        # Losing a core deliverable rolls back cleanly
        act_loss, rsn_loss = evaluate_repair_progress(s13, s12)
        assert act_loss == "rollback_stop" and rsn_loss == "lost_core_deliverables:0->2"


def test_558_vm_job_sync_outputs_prunes_rolled_back_files() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cloud"))
    import vm_job
    import worker_side as ws

    with tempfile.TemporaryDirectory() as td:
        old_jobs = ws.JOBS
        ws.JOBS = os.path.join(td, "jobs")
        try:
            job_dir = os.path.join(ws.JOBS, "j558")
            out_app = os.path.join(job_dir, "out", "app", "output")
            os.makedirs(out_app)
            Path(job_dir, "state.json").write_text(json.dumps({"state": "running", "heartbeat": 1e12}), encoding="utf-8")
            Path(job_dir, "job.log").write_text("started\n", encoding="utf-8")
            cal_p = Path(out_app, "calibration.json")
            rep_p = Path(out_app, "report.md")
            cal_p.write_text('{"stage": 13}\n', encoding="utf-8")
            rep_p.write_text("# Report\n", encoding="utf-8")

            dest = os.path.join(td, "local_sync")
            run = lambda fn, *a: fn(*a)  # noqa: E731
            st1 = vm_job.sync_outputs(run, "j558", dest)
            assert "out/app/output/calibration.json" in st1["fetched"]
            assert Path(dest, "out", "app", "output", "calibration.json").is_file()

            # Simulate rollback_stop deleting calibration.json on the VM
            cal_p.unlink()
            st2 = vm_job.sync_outputs(run, "j558", dest)
            assert "out/app/output/calibration.json" in st2["pruned"]
            assert not Path(dest, "out", "app", "output", "calibration.json").exists()
            assert Path(dest, "out", "app", "output", "report.md").is_file()
        finally:
            ws.JOBS = old_jobs


def test_558_quarantined_unpromoted_pre_unlock_probe_classification() -> None:
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "model").mkdir(parents=True)
        (app / "data_collected").mkdir(parents=True)
        (app / "quarantine_stage2a_g1").mkdir(parents=True)
        (app / "quarantine_stage2a_g1" / "QUARANTINE_STATUS.json").write_text(
            json.dumps({"promoted": False, "reason": "unconverged_replacement"}), encoding="utf-8"
        )
        (app / "model" / "engine.py").write_text(
            "from pathlib import Path\n"
            "def v3_coupling_probe(data_dir):\n"
            "    Path('model/frozen_map.json').read_text()\n"
            "    return {'same_engine_verified': True}\n",
            encoding="utf-8",
        )
        hard: list[str] = []
        warn: list[str] = []
        metrics: dict[str, Any] = {}
        check_pre_unlock_frozen_probe(app, hard, warn, metrics)
        assert metrics["pre_unlock_probe_status"] == "QUARANTINED_UNPROMOTED"
        assert len(hard) == 1 and verifier.classify_hard_failure_code(hard[0]) == "QUARANTINED_UNPROMOTED", hard


# ---------------------------------------------------------------------------
# Issue #559: Post-stage4b claim-tier answer sync, receipt refresh, handoff blocked_by_critic
# ---------------------------------------------------------------------------

def test_559_claim_review_sync_receipt_refresh_and_handoff_status() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        (app / "output").mkdir(parents=True)
        (app / "output" / "answer.json").write_text(
            json.dumps({
                "headline_value": 42.0,
                "claim_tiers": {"c1": "directional_conditional"},
                "claims": {"c1": {"status": "directional_conditional"}},
            }),
            encoding="utf-8",
        )
        (app / "output" / "publication_brief.md").write_text("# Clean Policy Brief\n\nBody text.\n", encoding="utf-8")
        (app / "output" / "governance_appendix.md").write_text("# Governance Appendix\n", encoding="utf-8")
        (app / "v3_verify_report.json").write_text(
            json.dumps({"stage": "full", "ok": True, "hard_failures": [], "warnings": [], "metrics": {"governance_appendix_present": False, "brief_clean_preamble_checked": False}}),
            encoding="utf-8",
        )
        review = {
            "study_admission": "block",
            "recheck_verdict": "REVISE",
            "claim_tiers": {"c1": "exploratory_withheld"},
            "tier_counts": {"high_confidence": 0, "directional_conditional": 0, "exploratory_withheld": 1},
            "open_pivotal_fixable": ["stage4b_finding_recheck:1"],
            "all_policy_claims_withheld": True,
        }
        orch = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "logs", state_dir=root / "state"))
        orch._sync_claim_review_to_answer_json(review)
        ans = json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))
        assert ans["study_admission"] == "block"
        assert ans["claim_tiers"] == {"c1": "exploratory_withheld"}
        assert ans["claims"]["c1"]["status"] == "exploratory_withheld"
        assert ans["decision_readiness"] == "blocked_by_critic"
        assert ans["claim_review_synced"] is True

        vrep_after = orch._refresh_post_stage5_verify_receipt(
            json.loads((app / "v3_verify_report.json").read_text(encoding="utf-8")), review
        )
        assert vrep_after["metrics"]["governance_appendix_present"] is True
        assert vrep_after["metrics"]["brief_clean_preamble_checked"] is True
        assert vrep_after["metrics"]["brief_clean_preamble_ok"] is True
        assert vrep_after["metrics"]["claim_review_open_high_pivotal"] == 1
        assert vrep_after["metrics"]["claim_review_study_admission"] == "block"

        handoff.write_handoff(app, verification=vrep_after, publication="published_with_caveats", claim_review=review)
        hd = json.loads((app / handoff.HANDOFF).read_text(encoding="utf-8"))
        assert hd["modeling"] == "blocked_by_critic"
        assert hd["study_admission"] == "block"
        assert hd["open_high_pivotal_findings"] == 1


# ---------------------------------------------------------------------------
# Issue #560: Relative floating-point <= cap boundary tolerance in v3.lib.cea
# ---------------------------------------------------------------------------

def test_560_cea_exact_cap_ieee754_boundary_schedules() -> None:
    caps = [50_000_000.0, 100_000_000.0, 200_000_000.0]
    unit_cost = 30.0
    # Construct exact IEEE-754 boundary schedules that exceed cap by ~2e-8..1e-7
    spends = np.zeros((20, 4, 3), dtype=float)
    spends[:, 0, :] = 10_000_000.0  # low baseline
    for idx, cap in enumerate(caps, start=1):
        doses = cap / unit_cost
        spends[:, idx, :] = doses * unit_cost + (cap * 4e-16)
    nmb = np.tile(np.array([1e6, 5e6, 1e7, 2e7]), (20, 1))
    names = ["SQ", "L4_cap50", "L4_cap100", "L4_cap200"]

    res = cea.budget_feasible_strategies(names, spends, nmb, caps, prob_threshold=0.95)
    assert res[0]["best_chance_constrained"] == "L4_cap50"
    assert res[0]["per_strategy"]["L4_cap50"]["p_within_cap_all_years"] == 1.0
    assert res[1]["best_chance_constrained"] == "L4_cap100"
    assert res[2]["best_chance_constrained"] == "L4_cap200"

    # budget_cap_affordability_grid agrees identically (health gains give positive NMB increasing with arm)
    grid = cea.budget_cap_affordability_grid(
        spends, np.tile(np.array([100.0, 500.0, 1000.0, 2000.0]), (20, 1)),
        budget_caps=caps, wtp=500_000.0, assurance=0.95, names=names,
    )
    assert [c["best_feasible_arm"] for c in grid["caps"]] == ["L4_cap50", "L4_cap100", "L4_cap200"]

    # annual_budget_price_ceiling snaps 29.999999999999986 cleanly to 30.0
    non_prod = np.full((10, 3), 12_345_678.9, dtype=float)
    elig = (50_000_000.0 - non_prod) / 30.0
    ceil_res = cea.annual_budget_price_ceiling(non_prod, elig, 50_000_000.0, probability=0.95)
    assert ceil_res["feasible"] is True
    assert ceil_res["price_ceiling"] == 30.0


# ---------------------------------------------------------------------------
# Issue #561: DALY/mortality sign inversion, min_state < 0, policy.py companion probe,
#             equal-group/pooled/unconditioned holdout + negative CI, marginal stage_cost_usd
# ---------------------------------------------------------------------------

def test_561_daly_mortality_sign_inversion_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "output").mkdir(parents=True)
        (app / "output" / "scenarios.csv").write_text(
            "scenario,metric,point,ci_low,ci_high\n"
            "SQ,deaths,1000,900,1100\n"
            "SQ,dalys,25000,22000,28000\n"
            "L1_L2,deaths_averted,-14.87,-25.0,-5.0\n"
            "L1_L2,dalys_averted,1535.26,1152.0,1980.0\n",
            encoding="utf-8",
        )
        hard, warn, metrics = [], [], {}
        check_invariants_and_policy(app, hard, warn, metrics)
        assert any(verifier.classify_hard_failure_code(h) == "DALY_MORTALITY_SIGN_INVERSION" for h in hard), hard
        assert len(metrics["daly_mortality_sign_inversions"]) == 1

        # When explicit daly_decomposition is documented in sensitivity.json, downgrades to advisory warning
        (app / "output" / "sensitivity.json").write_text(json.dumps({"daly_decomposition": {"yll": -365.4, "yld": 1900.7}}), encoding="utf-8")
        hard2, warn2, metrics2 = [], [], {}
        check_invariants_and_policy(app, hard2, warn2, metrics2)
        assert not any("DALY_MORTALITY_SIGN_INVERSION" in h for h in hard2), hard2
        assert any("DALY_MORTALITY_SIGN_INVERSION" in w for w in warn2), warn2


def test_561_min_state_positivity_and_companion_policy_probe() -> None:
    # 1. CouplingProbeResult supports min_state + _validate_probe_common hard-fails on min_state < -1e-9
    cpr = artifacts.CouplingProbeResult(
        status_quo_train_modeled={"cases|all|2019": 100.0},
        status_quo_outcomes={"deaths": 50.0},
        perturbed_outcomes={"deaths": 40.0},
        perturbed_scenario_name="L1",
        min_state={"SQ": 0.0, "L1": -2.0259},
    )
    pdict = cpr.to_dict()
    assert artifacts.CouplingProbeResult.from_dict(pdict).min_state == {"SQ": 0.0, "L1": -2.0259}
    hard, metrics = [], {}
    _validate_probe_common(pdict, hard, label="probe", metrics=metrics)
    assert metrics["host_coupling_min_state"] == -2.0259
    assert any(verifier.classify_hard_failure_code(h) == "SOLVER_NON_CONSERVATION" for h in hard), hard

    # 2. Companion policy.py:v3_coupling_probe() executes when frozen engine.py omits scenarios
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        tmp_root = app / "tmp"
        tmp_model, tmp_data = tmp_root / "model", tmp_root / "data_collected"
        for d in (app / "model", app / "output", tmp_model, tmp_data):
            d.mkdir(parents=True, exist_ok=True)
        eng_code = (
            "def v3_coupling_probe(data_dir):\n"
            "    return {'same_engine_verified': True, 'status_quo_train_modeled': {'cases|all|2019': 100.0}}\n"
        )
        pol_code = (
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'status_quo_scenarios': {'SQ|deaths': 50.0},\n"
            "        'intervention_scenarios': {'L1|deaths': 40.0},\n"
            "        'min_state': 0.0,\n"
            "    }\n"
        )
        (app / "model" / "engine.py").write_text(eng_code, encoding="utf-8")
        (app / "model" / "policy.py").write_text(pol_code, encoding="utf-8")
        (tmp_model / "engine.py").write_text(eng_code, encoding="utf-8")
        (tmp_model / "policy.py").write_text(pol_code, encoding="utf-8")
        cal_csv = tmp_root / "calibration_fit.csv"
        cal_csv.write_text("split,metric,stratum,period,observed,modeled\ntrain,cases,all,2019,98,100\n", encoding="utf-8")
        repro_rows = [
            {"scenario": "SQ", "metric": "deaths", "point": "50.0"},
            {"scenario": "L1", "metric": "deaths", "point": "40.0"},
        ]
        hard_c, warn_c, met_c = [], [], {}
        cr_env = _build_cleanroom_env(app, tmp_root, tmp_model, tmp_data, tmp_root / "output")
        _run_cleanroom_coupling_probe(
            app, tmp_root, tmp_model, tmp_data, cr_env, repro_rows, cal_csv, 60, hard_c, warn_c, met_c
        )
        assert not hard_c, hard_c
        assert met_c["host_coupling_probe_file"] == "engine.py"
        assert met_c["host_coupling_policy_probe_file"] == "policy.py"
        assert met_c["host_coupling_policy_checked"] == 1
        assert met_c["host_coupling_intervention_checked"] == 1


def test_561_holdout_equal_group_unconditioned_negative_ci_and_marginal_stage_cost() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        (app / "output").mkdir(parents=True)
        (app / "output" / "calibration_fit.csv").write_text(
            "split,metric,stratum,period,observed,modeled,ci_low,ci_high,units\n"
            "train,cases,all,2018,1000,1010,950,1070,cases\n"
            "train,cases,all,2019,1050,1040,980,1100,cases\n"
            "train,failure_share,all,2018,0.05,0.05,0.01,0.09,proportion\n"
            "train,failure_share,all,2019,0.06,0.06,0.02,0.10,proportion\n"
            "holdout,cases,all,2020,1100,1090,1020,1160,cases\n"
            "holdout,failure_share,all,2020,0.07,0.06,-0.0183,1.05,proportion\n",
            encoding="utf-8",
        )
        (app / "output" / "calibration.json").write_text(
            json.dumps({
                "sampler": {"method": "amis", "ess": 500.0, "rhat_max": 1.01},
                "identifiability": {"n_free_params": 2, "n_train_obs": 10},
            }),
            encoding="utf-8",
        )
        (app / "output" / "holdout_eval.json").write_text(
            json.dumps({"unconditioned_holdout_wape": 0.1286}),
            encoding="utf-8",
        )
        hard, warn, metrics = [], [], {}
        check_calibration_and_holdout(app, hard, warn, metrics, stage="full")
        hb = metrics["holdout_baseline_benchmarks"]
        assert "holdout_equal_group_wape" in hb and "holdout_pooled_wape" in hb
        assert hb["holdout_equal_group_wape"] != hb["holdout_pooled_wape"]
        assert metrics["holdout_unconditioned_wape"] == 0.1286
        assert any("HOLDOUT_UNCONDITIONED_UNDERPERFORMS_BASELINE" in w for w in warn), warn
        assert metrics["negative_nonneg_ci_rows"] == 1
        assert metrics["oob_proportion_ci_rows"] == 1
        assert any("UNCLIPPED_NEGATIVE_CI" in w for w in warn), warn
        assert any("OOB_PROPORTION_CI" in w for w in warn), warn

        # Marginal stage_cost_usd sums cleanly to compute_exact_total_cost!
        orch = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "logs", state_dir=root / "state"))
        orch._record_stage("s1", {"cost_usd": 12.5, "rc": 0}, role="builder", session_id="b1", cumulative_session=True)
        orch._record_stage("s2", {"cost_usd": 30.0, "rc": 0}, role="builder", session_id="b1", cumulative_session=True)
        orch._record_stage("c1", {"cost_usd": 1.25, "rc": 0}, role="critic", session_id=None, cumulative_session=False)
        orch._record_stage("s3", {"cost_usd": 45.75, "rc": 0}, role="builder", session_id="b1", cumulative_session=True)
        assert [s["stage_cost_usd"] for s in orch.stages] == [12.5, 17.5, 1.25, 15.75]
        assert [s.get("session_cumulative_cost_usd") for s in orch.stages] == [12.5, 30.0, None, 45.75]
        _, _, exact_tot = compute_exact_total_cost(orch.stages, "claude")
        assert abs(sum(s["stage_cost_usd"] for s in orch.stages) - exact_tot) < 1e-9


# ---------------------------------------------------------------------------
# Issue #562: Upfront Lab no-op probe exclusion & half-normal prior-wall mode exemption
# ---------------------------------------------------------------------------

def test_562_upfront_lab_noop_exclusion_and_halfnormal_prior_wall_exemption() -> None:
    base_a = {
        "charter": "A", "evidence_available": True, "eligible_winner": False, "ready_for_calibration": False,
        "readiness_failures": ["rolling_loses_to_persistence", "low_benchmark_pass_rate"],
        "pre_holdout_metrics": {"train_wape": 0.0349, "rolling_wape": 0.1908, "train_r2": 0.90},
        "reported_diagnostics": {"benchmark_pass_rate": 0.214},
    }
    noop_p = {
        "charter": "w1_p3_Lab_3", "probe_key": "w1_p3_Lab_3", "evidence_available": True,
        "eligible_winner": False, "ready_for_calibration": False,
        "readiness_failures": ["rolling_loses_to_persistence", "low_benchmark_pass_rate"],
        "pre_holdout_metrics": {"train_wape": 0.0349, "rolling_wape": 0.1908, "train_r2": 0.90},
        "reported_diagnostics": {"benchmark_pass_rate": 0.214},
        "hypothesis": {"base_charter": "A", "target_failure_code": "rolling_loses_to_persistence"},
    }
    active_p = {
        "charter": "w1_p2_Lab_2", "probe_key": "w1_p2_Lab_2", "evidence_available": True,
        "eligible_winner": False, "ready_for_calibration": False,
        "readiness_failures": ["rolling_loses_to_persistence"],
        "pre_holdout_metrics": {"train_wape": 0.08, "rolling_wape": 0.18, "train_r2": 0.85},
        "reported_diagnostics": {"benchmark_pass_rate": 0.50},
        "hypothesis": {"base_charter": "A", "target_failure_code": "low_benchmark_pass_rate"},
    }
    # No-op probe is detected and excluded; active probe wins ranking and benchmark improvement!
    assert consortium._is_noop_probe_vs_parent(noop_p, base_a) is True
    assert consortium._is_noop_probe_vs_parent(active_p, base_a) is False
    imp_noop, rsn_noop = consortium._probe_improved_enough([base_a], [noop_p])
    assert imp_noop is False and rsn_noop == "all_wave_probes_noop", (imp_noop, rsn_noop)
    assert noop_p["is_noop_probe"] is True
    # Active probe beats no-op probe even if no-op had lower raw train_wape
    assert consortium._prototype_rank_key(active_p) < consortium._prototype_rank_key(noop_p)

    # HalfNormal(0, 0.1) on [0, 0.5] concentrating at prior mode 0.001 MUST NOT trigger boundary_hits
    rng = np.random.default_rng(42)
    p_half = calib.PriorSpec("rho_CLf", "normal", 0.0, 0.1, lo=0.0, hi=0.5)
    p_interior = calib.PriorSpec("beta_int", "normal", 0.25, 0.1, lo=0.0, hi=0.5)
    prior_draws = {"rho_CLf": p_half.sample(1000, rng), "beta_int": p_interior.sample(1000, rng)}
    post_draws = {
        "rho_CLf": rng.uniform(0.0001, 0.005, size=200),
        "beta_int": rng.uniform(0.0001, 0.005, size=200),
    }
    id_rep = calib.identifiability_report(
        [p_half, p_interior], prior_draws, post_draws, np.ones(200) / 200.0, n_train_obs=20
    )
    assert id_rep["parameters"]["rho_CLf"]["boundary_mass"] == 0.0
    assert not any("rho_CLf" in bh for bh in id_rep["boundary_hits"])
    # Interior prior piling up at lower bound 0.0 IS still flagged!
    assert id_rep["parameters"]["beta_int"]["boundary_mass"] >= 0.99
    assert any("beta_int" in bh for bh in id_rep["boundary_hits"])
    # HalfNormal piling up at UPPER bound 0.5 IS still flagged!
    post_upper = {"rho_CLf": rng.uniform(0.492, 0.499, size=200)}
    id_up = calib.identifiability_report([p_half], {"rho_CLf": prior_draws["rho_CLf"]}, post_upper, np.ones(200) / 200.0, n_train_obs=20)
    assert id_up["parameters"]["rho_CLf"]["boundary_mass"] >= 0.99
    assert any("rho_CLf" in bh for bh in id_up["boundary_hits"])


# ---------------------------------------------------------------------------
# PR #563 Codex P0/P1 review regression suite
# ---------------------------------------------------------------------------

def test_pr563_review_p0_p1_regressions() -> None:
    # P0 #1: assess_claims() returns 'source', making rollback policy-gate check reachable in real calls!
    claims = {"c1": "Claim 1", "c2": "Claim 2"}
    findings = [
        {"review_id": "pre_policy_mechanistic:1", "review_source": "pre_policy_mechanistic", "severity": "HIGH", "claim": "Engine bug 1", "affected_claims": ["c1"], "scope_known": True, "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
        {"review_id": "pre_policy_mechanistic:2", "review_source": "pre_policy_mechanistic", "severity": "HIGH", "claim": "Engine bug 2", "affected_claims": ["c2"], "scope_known": True, "decision_impact": "pivotal_magnitude", "defect_scope": "model_or_policy", "root_cause": "fixable_formulation_or_data"},
    ]
    real_rev = claim_review.assess_claims(
        claims, findings, {"verdict": "SKIPPED"}, source="stage2a5_pivotal_backtrack_rolled_back",
        deterministic_calibration_ok=True, preserve_existing_statuses=True,
    )
    assert real_rev["source"] == "stage2a5_pivotal_backtrack_rolled_back"
    assert real_rev["all_claims_pivotal_blocked"] is False
    adm_rb, rsn_rb = V3Orchestrator._policy_gate_decision({"ok": True, "hard_failures": []}, real_rev, claims)
    assert adm_rb is False and rsn_rb == "stage2a5_engine_blockers_unresolved", (adm_rb, rsn_rb)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        (app / "output").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "data_collected").mkdir(parents=True)

        # P1 #3 + #5 + #6 + #10 + #13: sealed holdout_eval gating, packed draws + replicate_id,
        # minor-weight 5% contract R-hat, per-arm min_state dict, and lever-only dt/2 check
        (app / "decision_contract.yaml").write_text(
            "guardrails_fail_closed:\n  convergence:\n    rhat_max: 1.05\n", encoding="utf-8"
        )
        (app / "output" / "holdout_eval.json").write_text(
            json.dumps({"unconditioned_holdout_wape": 0.1286}), encoding="utf-8"
        )
        (app / "output" / "calibration_fit.csv").write_text(
            "split,metric,stratum,period,observed,modeled,ci_low,ci_high\n"
            "train,cases,all,2018,100,101,90,110\n"
            "train,cases,all,2019,110,109,98,120\n"
            "rolling_origin,cases,all,2020,120,118,105,130\n",
            encoding="utf-8",
        )
        rng = np.random.default_rng(11)
        packed = np.column_stack([
            np.concatenate([rng.normal(1.0, 0.05, 30), rng.normal(3.0, 0.05, 30)]),
            np.concatenate([rng.normal(0.5, 0.02, 30), rng.normal(0.5, 0.02, 30)]),
        ])
        np.savez(
            app / "output" / "posterior_draws.npz",
            draws=packed,
            param_names=np.array(["beta", "gamma"]),
            replicate_id=np.array([0] * 30 + [1] * 30),
        )
        cal_doc = {
            "sampler": {"method": "mcmc", "ess": 500.0, "rhat_max": 1.01},
            "ensemble_stacking": {"weights": {"H1": 0.95, "H2": 0.05}},
            "hypotheses": {
                "H1": {"ess": 500.0, "rhat_max": 1.01},
                "H2": {"ess": 500.0, "rhat_max": 1.65},  # 5% minor weight still obeys contract rhat_max=1.05!
            },
            "coupling_audit": {"same_engine_verified": True, "min_state": {"SQ": 0.0, "L1": 0.1}},  # valid dict!
            "numerical_integrity": {
                "dt_base": 0.1, "dt_half": 0.05,
                "lever_values_base": {"L1_cases_averted": 100.0},
                "lever_values_half": {"L1_cases_averted": 50.0},
            },
            "identifiability": {"n_free_params": 2, "n_train_obs": 10},
        }
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
        h_cal, w_cal, m_cal = [], [], {}
        check_calibration_and_holdout(app, h_cal, w_cal, m_cal, sealed_preholdout=True, stage="cal")
        # P1 #3: holdout_eval.json NOT leaked during sealed Stage 2a!
        assert "holdout_unconditioned_wape" not in m_cal
        # P1 #5: packed draws + replicate_id caught R-hat!
        assert m_cal.get("frozen_draws_split_rhat_max", 0.0) > 2.0
        # P1 #6: H2 5% floor R-hat=1.65 caught under contract rhat_max=1.05!
        assert any("1.6500" in h and "contract rhat_max=1.05" in h for h in h_cal), h_cal
        # P1 #10: valid per-arm min_state dict did NOT trigger SOLVER_NON_CONSERVATION!
        assert not any("SOLVER_NON_CONSERVATION" in h for h in h_cal), h_cal
        # P1 #13: lever-only step-halving 50% error caught even without baseline values_base!
        assert any("L1_cases_averted" in h for h in h_cal), h_cal

        # P1 #7 + #9: _sync_claim_review_to_answer_json preserves verdict polarities & statements,
        # and blocked_calibration handoff never reports modeling='verified'
        (app / "output" / "answer.json").write_text(
            json.dumps({
                "claims": {"c1": "Original claim text statement"},
                "claim_verdicts": {"c1": "refuted"},
                "claim_statuses": {"c1": "directional_conditional"},
            }),
            encoding="utf-8",
        )
        orch = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "logs", state_dir=root / "state"))
        orch._sync_claim_review_to_answer_json({
            "study_admission": "admit",
            "claim_tiers": {"c1": "high_confidence"},
            "tier_counts": {"high_confidence": 1, "directional_conditional": 0, "exploratory_withheld": 0},
        })
        ans_out = json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))
        assert ans_out["claims"]["c1"] == "Original claim text statement"
        assert ans_out["claim_verdicts"]["c1"] == "refuted"
        assert ans_out["claim_statuses"]["c1"] == "high_confidence"
        handoff.write_handoff(app, verification={"ok": True}, publication="blocked_calibration", claim_review=real_rev)
        hd_blk = json.loads((app / handoff.HANDOFF).read_text(encoding="utf-8"))
        assert hd_blk["modeling"] == "blocked_by_critic", hd_blk

        # P1 #12: DALY/mortality gate keeps total vs incremental comparisons separate and scopes decomposition per arm
        (app / "output" / "scenarios.csv").write_text(
            "scenario,metric,point,ci_low,ci_high\n"
            "L1_L2,deaths_averted,30.0,20.0,40.0\n"
            "L1_L2,dalys_averted,700.0,500.0,900.0\n"
            "L1_L2,incremental_deaths_averted,-10.0,-15.0,-5.0\n"
            "L1_L2,incremental_dalys_averted,-200.0,-300.0,-100.0\n"
            "L3,deaths_averted,-12.0,-20.0,-4.0\n"
            "L3,dalys_averted,900.0,600.0,1200.0\n",
            encoding="utf-8",
        )
        (app / "output" / "sensitivity.json").write_text(
            json.dumps({"daly_decomposition": {"L1_L2": {"yll": 100.0, "yld": 600.0}}}),
            encoding="utf-8",
        )
        h_dm, w_dm, m_dm = [], [], {}
        check_invariants_and_policy(app, h_dm, w_dm, m_dm)
        # L1_L2 has NO inversion (total +30/+700 and incremental -10/-200 are consistent); L3 IS hard-failed because decomp was scoped only to L1_L2!
        assert any("L3" in h and "DALY_MORTALITY_SIGN_INVERSION" in h for h in h_dm), h_dm
        assert not any("L1_L2" in h for h in h_dm), h_dm

        # P0 #2 + P1 #11: Cached clean-room repro & 0-match frozen scenario keys still execute companion policy.py and catch min_state=-2!
        app2 = root / "app2"
        cache_dir = root / "repro_cache"
        for d in (app2 / "model", app2 / "output", app2 / "data_collected"):
            d.mkdir(parents=True, exist_ok=True)
        (app2 / "data_collected" / "manifest.json").write_text(json.dumps({"datasets": []}), encoding="utf-8")
        (app2 / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'status_quo_train_modeled': {'cases|all|2019': 100.0},\n"
            "        'status_quo_scenarios': {'PRE_HOLDOUT_ARM|cases': 100.0},\n"
            "    }\n",
            encoding="utf-8",
        )
        (app2 / "model" / "policy.py").write_text(
            "import os\n"
            "def v3_coupling_probe(data_dir):\n"
            "    assert os.environ['DMB_DATA_DIR']\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'status_quo_scenarios': {'SQ|deaths': 50.0},\n"
            "        'intervention_scenarios': {'L1|deaths': 40.0},\n"
            "        'min_state': -2.0,\n"
            "    }\n",
            encoding="utf-8",
        )
        (app2 / "model" / "reproduce.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "out = Path(os.environ['DMB_OUT_DIR'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'scenarios.csv').write_text('scenario,metric,point\\nSQ,deaths,50.0\\nL1,deaths,40.0\\n')\n"
            "(out / 'calibration_fit.csv').write_text('split,metric,stratum,period,observed,modeled\\ntrain,cases,all,2019,98,100\\n')\n"
            "(out / 'calibration.json').write_text('{\"ok\": true}')\n"
            "(out / 'sensitivity.json').write_text('{\"ok\": true}')\n"
            "(out / 'answer.json').write_text('{\"ok\": true}')\n",
            encoding="utf-8",
        )
        (app2 / "output" / "scenarios.csv").write_text("scenario,metric,point\nSQ,deaths,50.0\nL1,deaths,40.0\n", encoding="utf-8")
        (app2 / "output" / "calibration_fit.csv").write_text("split,metric,stratum,period,observed,modeled\ntrain,cases,all,2019,98,100\n", encoding="utf-8")
        (app2 / "output" / "calibration.json").write_text('{"ok": true}', encoding="utf-8")
        (app2 / "output" / "sensitivity.json").write_text('{"ok": true}', encoding="utf-8")
        (app2 / "output" / "answer.json").write_text('{"ok": true}', encoding="utf-8")

        h_r1, w_r1, m_r1 = [], [], {}
        check_offline_reproduction(app2, h_r1, w_r1, m_r1, repro_cache_dir=cache_dir)
        assert any("SOLVER_NON_CONSERVATION" in h for h in h_r1), h_r1
        assert m_r1.get("host_coupling_policy_probe_file") == "policy.py"

        # Second call hits repro cache -> MUST STILL run companion policy.py with valid DMB_DATA_DIR and fail on min_state=-2!
        h_r2, w_r2, m_r2 = [], [], {}
        check_offline_reproduction(app2, h_r2, w_r2, m_r2, repro_cache_dir=cache_dir)
        assert m_r2.get("repro_cache_hit") is True
        assert any("SOLVER_NON_CONSERVATION" in h for h in h_r2), h_r2

