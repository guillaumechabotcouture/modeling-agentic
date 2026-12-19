"""Regression suite for PR 1 (v4.8.2): Stage-2a gate fixes, A4 dedup/carry-over, Lab timeouts & utility cost traps."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from v3 import claim_review, consortium, verifier
from v3.lib import artifacts
from v3.orchestrator import V3Config, V3Orchestrator


def _make_draws_npz(path: Path, c0_vals: np.ndarray, c1_vals: np.ndarray) -> None:
    np.savez(
        path,
        chain_id=np.array([0] * len(c0_vals) + [1] * len(c1_vals)),
        beta=np.concatenate([c0_vals, c1_vals]),
    )


def test_v482_frozen_draws_split_rhat_separates_folds_and_rejected_arms() -> None:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        out = app / "output"
        out.mkdir(parents=True)
        (out / "calibration_fit.csv").write_text(
            "split,metric,stratum,period,observed,modeled,ci_low,ci_high\n"
            "train,cases,all,2018,100,101,90,110\n"
            "train,cases,all,2019,110,109,98,120\n"
            "rolling_origin,cases,all,2020,120,118,105,130\n",
            encoding="utf-8",
        )
        # Converged active full-train draws (H1)
        _make_draws_npz(out / "posterior_draws_H1.npz", rng.normal(1.0, 0.05, 40), rng.normal(1.01, 0.05, 40))
        # Unconverged rolling-origin fold draws (should warn as advisory, NOT hard-fail Stage 2a!)
        _make_draws_npz(out / "posterior_draws_H1_fold_1.npz", rng.normal(1.0, 0.05, 40), rng.normal(3.0, 0.05, 40))
        # Unconverged zero-weight rejected arm draws (H2, weight 0.0 in rejected_hypotheses -> skipped!)
        _make_draws_npz(out / "posterior_draws_H2.npz", rng.normal(1.0, 0.05, 40), rng.normal(4.0, 0.05, 40))

        cal_doc = {
            "ensemble_weights": {"H1": 1.0, "H2": 0.0},
            "rejected_hypotheses": {"H2": {"status": "rejected", "reason": "stalled"}},
            "convergence": {
                "full_train": {"H1": {"rhat_max": 1.02, "ess": 420}},
            },
            "stage2a_status": {"ready_for_policy_runs": True},
        }
        (out / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")

        hard: list[str] = []
        warn: list[str] = []
        metrics: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
        hard_codes = [verifier.classify_hard_failure_code(h) for h in hard]
        assert "CONV_RHAT" not in hard_codes, (hard, warn, metrics)
        assert metrics.get("frozen_draws_split_rhat_max", 9.9) < 1.15
        assert metrics.get("frozen_fold_draws_split_rhat_max", 0.0) > 1.20
        assert any("rolling-origin fold posterior draw file" in w for w in warn), warn

        # Anti-bypass: an active hypothesis literally named 'fold_h1' MUST still fail closed!
        _make_draws_npz(out / "posterior_draws_fold_h1.npz", rng.normal(1.0, 0.05, 40), rng.normal(3.5, 0.05, 40))
        cal_doc2 = {
            "ensemble_weights": {"fold_h1": 1.0},
            "convergence": {"full_train": {"fold_h1": {"rhat_max": 1.02, "ess": 420}}},
            "stage2a_status": {"ready_for_policy_runs": True},
        }
        (out / "calibration.json").write_text(json.dumps(cal_doc2), encoding="utf-8")
        hard2: list[str] = []
        warn2: list[str] = []
        metrics2: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard2, warn2, metrics2, sealed_preholdout=True, stage="cal")
        assert any(verifier.classify_hard_failure_code(h) == "CONV_RHAT" for h in hard2), (hard2, metrics2)


def test_v482_write_calibration_bundle_auto_stage2a_status() -> None:
    fit_rows = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2018", "observed": 100.0, "modeled": 101.0, "ci_low": 90.0, "ci_high": 110.0},
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2019", "observed": 110.0, "modeled": 109.0, "ci_low": 98.0, "ci_high": 120.0},
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        artifacts.write_calibration_bundle(
            root / "good",
            calibration={"convergence": {"full_train": {"H1": {"rhat_max": 1.03, "ess": 450}}}},
            fit_rows=fit_rows,
            include_draws_sha256=False,
        )
        good = json.loads((root / "good" / "calibration.json").read_text(encoding="utf-8"))
        assert good["stage2a_status"]["ready_for_policy_runs"] is True
        assert good["stage2a_status"]["blockers"] == []

        artifacts.write_calibration_bundle(
            root / "bad",
            calibration={"convergence": {"full_train": {"H1": {"rhat_max": 1.35, "ess": 30}}}},
            fit_rows=fit_rows,
            include_draws_sha256=False,
        )
        bad = json.loads((root / "bad" / "calibration.json").read_text(encoding="utf-8"))
        assert bad["stage2a_status"]["ready_for_policy_runs"] is False
        assert len(bad["stage2a_status"]["blockers"]) == 2

        # Explicit caller-supplied stage2a_status is preserved untouched
        custom = {"ready_for_policy_runs": False, "abstention": "Honest structural abstention"}
        artifacts.write_calibration_bundle(
            root / "custom",
            calibration={"convergence": {"full_train": {"H1": {"rhat_max": 1.02, "ess": 500}}}, "stage2a_status": custom},
            fit_rows=fit_rows,
            include_draws_sha256=False,
        )
        assert json.loads((root / "custom" / "calibration.json").read_text(encoding="utf-8"))["stage2a_status"] == custom


def test_v482_deduplicate_findings_and_alias_binding() -> None:
    findings = [
        {
            "review_id": "pre_policy_visual:1",
            "review_source": "pre_policy_visual",
            "severity": "HIGH",
            "decision_impact": "pivotal_magnitude",
            "defect_scope": "data_or_denominator",
            "root_cause": "fixable_formulation_or_data",
            "affected_claims": ["c_surge", "c_evpi"],
            "scope_known": True,
            "claim": "The rolling folds are outcome-truncated, not fully input-vintaged.",
            "evidence": "model/engine.py reconstructs 2015 molecular effort using 2017 totals and postproc.py origin truncation leaks future targets.",
        },
        {
            "review_id": "pre_policy_mechanistic:2",
            "review_source": "pre_policy_mechanistic",
            "severity": "HIGH",
            "decision_impact": "pivotal_direction",
            "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data",
            "affected_claims": ["c_surge", "c_rank"],
            "scope_known": True,
            "claim": "Rolling-origin pipeline is not fully input-vintaged by origin.",
            "evidence": "model/engine.py uses 2017 molecular totals inside 2015 rolling fold reconstruction via postproc.py.",
        },
        {
            "review_id": "pre_policy_visual:9",
            "review_source": "pre_policy_visual",
            "severity": "HIGH",
            "decision_impact": "pivotal_magnitude",
            "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data",
            "affected_claims": ["c_cost"],
            "scope_known": True,
            "claim": "False-positive diagnostic unit cost table omits cartridge depreciation.",
            "evidence": "output/false_positive_cost_event_map.csv uses zero depreciation for molecular cartridges.",
        },
        {
            "review_id": "pivotal_target:t1",
            "review_source": "pivotal_target",
            "severity": "HIGH",
            "decision_impact": "pivotal",
            "root_cause": "fixable_formulation_or_data",
            "affected_claims": ["c_surge"],
            "scope_known": True,
            "claim": "Pivotal target t1 missed on rolling folds.",
            "evidence": "modeled=10 vs observed=100.",
        },
    ]
    dedup = claim_review.deduplicate_findings(findings)
    assert len(dedup) == 3, [d["review_id"] for d in dedup]
    by_id = {d["review_id"]: d for d in dedup}
    assert "pivotal_target:t1" in by_id
    # Stricter-impact pre_policy_mechanistic:2 is chosen as head, recording pre_policy_visual:1 as alias
    merged = by_id["pre_policy_mechanistic:2"]
    assert merged["decision_impact"] == "pivotal_direction"
    assert set(merged["affected_claims"]) == {"c_surge", "c_evpi", "c_rank"}
    assert "pre_policy_visual:1" in (merged.get("merged_from_ids") or [])
    assert set(merged.get("merged_sources") or []) == {"pre_policy_visual", "pre_policy_mechanistic"}

    # Recheck addressing the merged alias ID (pre_policy_visual:1) resolves the canonical cluster!
    recheck = {
        "verdict": "PASS",
        "assessments": [
            {"review_id": "pre_policy_visual:1", "status": "resolved", "evidence": "vintaging fixed in engine", "artifact": "model/engine.py"},
            {"review_id": "pre_policy_visual:9", "status": "evidence_limited", "root_cause": "data_non_identifiable", "evidence": "historical vintage cost table only"},
            {"review_id": "pivotal_target:t1", "status": "resolved", "evidence": "target passes now", "artifact": "output/calibration.json"},
        ],
    }
    assessed = claim_review.assess_claims(
        {"c_surge": "Surge", "c_evpi": "EVPI", "c_rank": "Rank", "c_cost": "Cost"},
        dedup,
        recheck,
        source="stage4b_finding_recheck",
        artifact_hashes={"model/engine.py": "sha256_eng", "output/calibration.json": "sha256_cal"},
        deterministic_calibration_ok=True,
    )
    fmap = {f["review_id"]: f for f in assessed["findings"]}
    assert fmap["pre_policy_mechanistic:2"]["status"] == "resolved", fmap["pre_policy_mechanistic:2"]
    assert fmap["pre_policy_visual:9"]["status"] == "evidence_limited", fmap["pre_policy_visual:9"]
    assert assessed["claim_tiers"]["c_cost"] == "directional_conditional"
    assert assessed["claim_tiers"]["c_surge"] == "high_confidence"

    # Prompt text explicitly guides pre_policy re-evaluation and data-vintage separation
    rp = claim_review.recheck_prompt({"c_cost": "Cost"}, dedup, "final_recheck", post_repair_round=True)
    assert "pre_policy:*" in rp and "data_non_identifiable" in rp


def test_v482_policy_gate_admits_clean_directional_conditional_after_rollback() -> None:
    claims = {"c_bad": "Affected policy claim", "c_clean": "Clean policy claim capped by soft fold ESS"}
    # c_clean is directional_conditional ONLY because of a benign soft caveat (not hit by engine_open)
    pre_rev = {
        "source": "stage2a5_pivotal_backtrack_rolled_back",
        "study_admission": "admit_scoped",
        "all_claims_pivotal_blocked": False,
        "all_policy_claims_pivotal_blocked": False,
        "pivotal_blocked_claims": ["c_bad"],
        "claim_tiers": {"c_bad": "exploratory_withheld", "c_clean": "directional_conditional"},
        "open_pivotal_fixable": ["pre_policy_mechanistic:1"],
        "findings": [
            {
                "review_id": "pre_policy_mechanistic:1",
                "review_source": "pre_policy_mechanistic",
                "severity": "HIGH",
                "decision_impact": "pivotal_direction",
                "defect_scope": "model_or_policy",
                "affected_claims": ["c_bad"],
                "scope_known": True,
            },
        ],
    }
    admitted, reason = V3Orchestrator._policy_gate_decision(
        {"ok": True, "hard_failures": [], "metrics": {"min_rolling_fold_ess": 140.0}},
        pre_rev,
        claims,
    )
    assert admitted is True and reason == "scoped_partial_claims", (admitted, reason)

    # Unmapped pivotal_direction engine bug STILL blocks globally after rollback
    pre_rev_global = dict(pre_rev)
    pre_rev_global["findings"] = [
        {
            "review_id": "pre_policy_mechanistic:1",
            "review_source": "pre_policy_mechanistic",
            "severity": "HIGH",
            "decision_impact": "pivotal_direction",
            "defect_scope": "model_or_policy",
            "affected_claims": [],
            "scope_known": False,
        },
    ]
    adm_g, rsn_g = V3Orchestrator._policy_gate_decision({"ok": True, "hard_failures": []}, pre_rev_global, claims)
    assert adm_g is False and rsn_g == "stage2a5_engine_blockers_unresolved", (adm_g, rsn_g)


def test_v482_stage2a_advisory_status_early_exit_and_utility_disallowed_tools(tmp_path: Path) -> None:
    app, logs, state = tmp_path / "app", tmp_path / "logs", tmp_path / "state"
    calls: list[dict[str, Any]] = []

    def _builder(
        *, tag: str, prompt: str, resume: bool = False, budget: float = 1.0,
        timeout_s: int | None = None, cwd: Path | None = None,
        disallowed_tools: tuple[str, ...] | None = None, **_: Any,
    ) -> dict[str, Any]:
        calls.append({"tag": tag, "resume": resume, "disallowed_tools": disallowed_tools})
        w = cwd or app
        (w / "data_collected").mkdir(parents=True, exist_ok=True)
        (w / "model").mkdir(parents=True, exist_ok=True)
        (w / "output").mkdir(parents=True, exist_ok=True)
        if tag == "stage1_acquire_eda":
            (w / "decision_contract.yaml").write_text("question: Test\nprimary_claims:\n  - id: c1\n    statement: Test claim\n", encoding="utf-8")
        elif tag == "stage15_physics_memo":
            (w / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
        elif tag == "stage2a_model_calibrate":
            # Soft aspirational blocker (NOT explicit structural abstention, NOT incomplete)
            (w / "output" / "calibration.json").write_text(
                json.dumps({"stage2a_status": {"ready_for_policy_runs": False, "blockers": ["fold H1_2015 ESS 886 < 1000"]}}),
                encoding="utf-8",
            )
        return {"rc": 0, "timed_out": False, "cost_usd": 0.2, "final_text": "ok"}

    def _verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "ok": False,
            "hard_failures": ["calibration.json stage2a_status explicitly reports ready_for_policy_runs=False"],
            "hard_codes": ["STAGE2A_STATUS_NOT_READY"],
            "metrics": {"train_wape": 0.12, "posterior_rhat": 1.03, "posterior_ess": 1200.0},
        }

    meta = V3Orchestrator(
        V3Config(
            app_dir=app, log_dir=logs, state_dir=state, mode="standard",
            enable_stage125_gate=False, enable_holdout_seal=False,
            enable_g1_structural_autopsy=True, max_cal_repairs=3,
            consortium_boxloop=False, stop_after="calibration_review",
        ),
        builder_runner=_builder,
        critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
        verify_runner=_verify,
    ).run("Advisory stage2a status early exit test")

    tags = [c["tag"] for c in calls]
    # Skipped redundant stage2a_cal_repair_* AND skipped G1!
    assert not any(t.startswith("stage2a_cal_repair_") for t in tags), tags
    assert not any("g1" in t for t in tags), tags
    assert any(e.get("reason") == "stage2a_advisory_status_only" for e in meta.get("repair_progress_log") or [])


def test_v482_blocked_diag_resume_false_and_consortium_routing_timeouts(tmp_path: Path) -> None:
    # 1. Consortium/Lab timeouts + Wave-1 1-Claude + 2-Codex routing + Agent tool disabled
    assert consortium._LAB_PROBE_TIMEOUT_S == 720
    assert consortium._CONSORTIUM_TEAM_A_TIMEOUT_S == 720
    assert consortium._LAB_WALL_CAP_S == 1800.0

    # Verify stage5_blocked_diagnostic_report uses resume=False & disallowed_tools=("Agent",)
    app, logs, state = tmp_path / "app2", tmp_path / "logs2", tmp_path / "state2"
    calls: list[dict[str, Any]] = []

    def _builder(
        *, tag: str, prompt: str, resume: bool = False, budget: float = 1.0,
        timeout_s: int | None = None, cwd: Path | None = None,
        disallowed_tools: tuple[str, ...] | None = None, **_: Any,
    ) -> dict[str, Any]:
        calls.append({"tag": tag, "resume": resume, "disallowed_tools": disallowed_tools})
        w = cwd or app
        (w / "data_collected").mkdir(parents=True, exist_ok=True)
        (w / "model").mkdir(parents=True, exist_ok=True)
        (w / "output").mkdir(parents=True, exist_ok=True)
        if tag == "stage1_acquire_eda":
            (w / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
        elif tag == "stage15_physics_memo":
            (w / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
        return {"rc": 0, "timed_out": False, "cost_usd": 0.1, "final_text": "ok"}

    meta = V3Orchestrator(
        V3Config(
            app_dir=app, log_dir=logs, state_dir=state, mode="standard",
            enable_stage125_gate=False, enable_holdout_seal=False,
            enable_g1_structural_autopsy=False, max_cal_repairs=0,
            consortium_boxloop=False,
        ),
        builder_runner=_builder,
        critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
        verify_runner=lambda **kw: {
            "stage": kw["stage"], "ok": False,
            "hard_failures": ["non-converged posterior chains: max R-hat=1.81 (>1.20)"],
            "hard_codes": ["CONV_RHAT"], "metrics": {"posterior_rhat": 1.81},
        },
    ).run("Blocked diagnostic utility test")

    assert meta["status"] == "blocked_calibration"
    diag_calls = [c for c in calls if c["tag"] == "stage5_blocked_diagnostic_report"]
    assert len(diag_calls) == 1, calls
    assert diag_calls[0]["resume"] is False
    assert diag_calls[0]["disallowed_tools"] == ("Agent",)


def test_v482_stage4b_pre_policy_carryover_preserves_evidence_limited_and_rechecks_open() -> None:
    claims = {"c1": "Claim 1", "c2": "Claim 2"}
    pre_findings = [
        {
            "review_id": "pre_policy_visual:1",
            "review_source": "pre_policy_visual",
            "severity": "HIGH",
            "status": "evidence_limited",
            "root_cause": "data_non_identifiable",
            "decision_impact": "pivotal_magnitude",
            "affected_claims": ["c1"],
            "scope_known": True,
            "claim": "External historical cost vintage lacks 2024 sub-stratum update.",
        },
        {
            "review_id": "pre_policy_mechanistic:2",
            "review_source": "pre_policy_mechanistic",
            "severity": "HIGH",
            "status": "open",
            "root_cause": "fixable_formulation_or_data",
            "decision_impact": "pivotal_direction",
            "affected_claims": ["c2"],
            "scope_known": True,
            "claim": "Policy lever timing had off-by-one step bug.",
        },
    ]
    # Simulate Stage 4b resolving the open pre_policy bug while preserving pre-verified evidence_limited
    ev_limited = [f for f in pre_findings if f["status"] == "evidence_limited"]
    open_pre = [f for f in pre_findings if f["status"] == "open"]
    recheck = {
        "verdict": "PASS",
        "assessments": [
            {
                "review_id": "pre_policy_mechanistic:2",
                "status": "resolved",
                "evidence": "Fixed in Stage 2b policy script",
                "artifact": "model/policy.py",
            },
        ],
    }
    assessed = claim_review.assess_claims(
        claims,
        open_pre,
        recheck,
        source="stage4b_finding_recheck",
        artifact_hashes={"model/policy.py": "sha256_pol"},
        deterministic_calibration_ok=True,
        pre_verified_evidence_limited=ev_limited,
    )
    assert assessed["open_pivotal_fixable"] == [], assessed
    assert assessed["claim_tiers"]["c1"] == "directional_conditional"
    assert assessed["claim_tiers"]["c2"] == "high_confidence"
    by_id = {f["review_id"]: f for f in assessed["findings"]}
    assert by_id["pre_policy_visual:1"]["status"] == "evidence_limited"
    assert by_id["pre_policy_mechanistic:2"]["status"] == "resolved"
