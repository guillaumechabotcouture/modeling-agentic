"""Zero-dollar verification suite for v5.0.2 hardening, evidence contract, and Issue #579.

100% synthetic and domain-free (no private paths or domain names). Covers:
1. 28-finding 3-archetype live-findings replay (7 + 11 + 10 findings across 12 claims):
   - Baseline WITHHELD reproduction & exact per-claim tiers
   - S4 abstention invariance via positive claim_tier_caps (WITHHELD even if critic returns [])
   - Counterfactual 2-stratum stochastic threshold resolution -> SCOPED while cost transfer stays WITHHELD
   - Coupled eradication fail-closed when wrong-sign mechanism stays open
2. All 8 formal evidence-contract properties (monotonicity, positive ceiling, policy abstention,
   claim locality, digest binding, evidence_limited preservation, review-failure safety, fixed objective)
3. All Issue #579 & Issue #580 #3 regressions:
   - Parallel straggler grace-window & per-branch receipt persistence
   - Monotonic tightening-only policy_thresholds validation & enforcement
   - Rolling fold_key honesty (retrospective_replay vs out_of_sample vs require_fold_posterior fail-closed)
   - Sliced-ABC independent_runs=1, collapsed n_unique_ancestors, cross-replicate R-hat & exact-MH surrogate
   - Per-stratum scoring (per_stratum WAPE/coverage/CRPS) & xarray .dataset deprecation hygiene
   - Pre-holdout CEA preview, policy_information_cutoff stamping, and Stage-5 brief token renderer
   - Bounded conditional pre-holdout critic repair & append-only digest-bound closure with safe rollback
"""
from __future__ import annotations

import json
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v5_phase2_host_runner import _ar1_chains, _build_valid_bundle
from tests.test_v5_phase2_workflow import (
    StubHoldoutConfig,
    StubHostEvalReceipt,
    StubStage2aConfig,
    StubStage2aReceipt,
    _make_decision,
)
from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, decide
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict
from v3.host_ledger import render_host_numbers, render_publication_brief
from v3.host_runner import (
    HoldoutEvalConfig,
    Stage2aEvalConfig,
    evaluate_sealed_holdout_and_scenarios,
    evaluate_stage2a_bundle,
)
from v3.host_scoring import score_predictions
from v3.posterior_audit import audit_posterior_artifact, save_posterior_netcdf
from v3.schema import (
    SCHEMA_VERSION,
    ClosureEvent,
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    ReviewFinding,
    ReviewLedger,
    SchemaError,
)
from v3.v5_cli import (
    extract_critic_closure_json,
    load_v5_study_bundle,
    load_v5_study_spec,
    make_cli_agents,
    parse_policy_thresholds,
)
from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState

ALL_INTEGRITY_PASS: dict[FailureCode, CheckState] = {
    code: CheckState.PASS for code in DEFAULT_REQUIRED_INVARIANTS
}


def _rf(
    fid: str,
    impact: str,
    affected: tuple[str, ...],
    *,
    remediation: str = "model",
    digest: str = "sha256:replay_v1",
    check: str = "audit_check",
) -> ReviewFinding:
    return ReviewFinding(
        finding_id=fid,
        reviewer="critic_b",
        reviewer_family="openai",
        artifact_digest=digest,
        entity="study_component",
        check=check,
        impact=impact,  # type: ignore[arg-type]
        affected_claims=affected,
        explanation=f"Synthetic replay finding {fid}.",
        requested_evidence="Provide verified artifact.",
        remediation=remediation,  # type: ignore[arg-type]
    )


def _build_28_finding_replay_fixture() -> dict[str, dict[str, Any]]:
    """Construct domain-free 28-finding (7 + 11 + 10) replay fixture across 3 archetypes (12 claims)."""
    d_abs, d_s2, d_ce = "sha256:abs_v1", "sha256:s2_v1", "sha256:ce_v1"

    # Archetype A: Abstention archetype (7 findings, 4 claims, positive evidence caps on policy claims)
    abs_claims = ("c_abs_calib", "c_abs_rank", "c_abs_cea", "c_abs_budget")
    abs_pol = ("c_abs_rank", "c_abs_cea", "c_abs_budget")
    abs_findings = (
        _rf("ABS-01", "pivotal_direction", ("c_abs_rank", "c_abs_cea"), remediation="external_evidence", digest=d_abs, check="unidentified_effect"),
        _rf("ABS-02", "pivotal_direction", ("c_abs_budget",), remediation="external_evidence", digest=d_abs, check="missing_price_anchor"),
        _rf("ABS-03", "pivotal_magnitude", ("c_abs_cea",), remediation="external_evidence", digest=d_abs, check="unbounded_cost_tail"),
        _rf("ABS-04", "pivotal_magnitude", ("c_abs_rank",), remediation="analysis", digest=d_abs, check="posterior_interval_width"),
        _rf("ABS-05", "methodology_caveat", ("c_abs_calib",), remediation="host_contract", digest=d_abs, check="retrospective_rolling_replay"),
        _rf("ABS-06", "methodology_caveat", ("c_abs_calib",), remediation="model", digest=d_abs, check="seasonality_simplification"),
        _rf("ABS-07", "minor", ("c_abs_calib",), remediation="analysis", digest=d_abs, check="doc_formatting"),
    )
    abs_caps = {cid: ClaimTier.WITHHELD for cid in abs_pol}

    # Archetype B: 2-stratum stochastic archetype (11 findings, 4 claims)
    s2_claims = ("c_s2_fit", "c_s2_threshold", "c_s2_coverage", "c_s2_cea")
    s2_pol = ("c_s2_threshold", "c_s2_coverage", "c_s2_cea")
    s2_findings = (
        _rf("S2-01", "pivotal_direction", ("c_s2_threshold",), remediation="model", digest=d_s2, check="threshold_estimand_bug"),
        _rf("S2-02", "pivotal_direction", ("c_s2_coverage",), remediation="analysis", digest=d_s2, check="coverage_denominator_bug"),
        _rf("S2-03", "pivotal_direction", ("c_s2_cea",), remediation="external_evidence", digest=d_s2, check="cost_transfer_unanchored"),
        _rf("S2-04", "pivotal_magnitude", ("c_s2_threshold",), remediation="model", digest=d_s2, check="stochastic_mc_noise"),
        _rf("S2-05", "pivotal_magnitude", ("c_s2_coverage",), remediation="model", digest=d_s2, check="stratum_mixing_bias"),
        _rf("S2-06", "pivotal_magnitude", ("c_s2_cea",), remediation="external_evidence", digest=d_s2, check="discount_sensitivity"),
        _rf("S2-07", "methodology_caveat", ("c_s2_fit",), remediation="host_contract", digest=d_s2, check="retrospective_rolling_replay"),
        _rf("S2-08", "methodology_caveat", ("c_s2_threshold",), remediation="analysis", digest=d_s2, check="finite_horizon_truncation"),
        _rf("S2-09", "methodology_caveat", ("c_s2_fit",), remediation="model", digest=d_s2, check="importation_rate_fixed"),
        _rf("S2-10", "minor", ("c_s2_fit",), remediation="analysis", digest=d_s2, check="label_clarity"),
        _rf("S2-11", "minor", ("c_s2_cea",), remediation="analysis", digest=d_s2, check="table_rounding"),
    )

    # Archetype C: Coupled eradication archetype (10 findings, 4 claims)
    ce_claims = ("c_ce_fit", "c_ce_mech", "c_ce_elim", "c_ce_cea")
    ce_pol = ("c_ce_mech", "c_ce_elim", "c_ce_cea")
    ce_findings = (
        _rf("CE-01", "pivotal_direction", ("c_ce_mech", "c_ce_elim", "c_ce_cea"), remediation="model", digest=d_ce, check="wrong_sign_mechanism"),
        _rf("CE-02", "pivotal_direction", ("c_ce_cea",), remediation="model", digest=d_ce, check="billed_denominator_error"),
        _rf("CE-03", "pivotal_direction", ("c_ce_elim",), remediation="analysis", digest=d_ce, check="elimination_window_mismatch"),
        _rf("CE-04", "pivotal_magnitude", ("c_ce_cea",), remediation="external_evidence", digest=d_ce, check="unit_cost_dispersion"),
        _rf("CE-05", "pivotal_magnitude", ("c_ce_elim",), remediation="model", digest=d_ce, check="coupled_corridor_coupling"),
        _rf("CE-06", "pivotal_magnitude", ("c_ce_mech",), remediation="model", digest=d_ce, check="waning_rate_identifiability"),
        _rf("CE-07", "methodology_caveat", ("c_ce_fit",), remediation="host_contract", digest=d_ce, check="retrospective_rolling_replay"),
        _rf("CE-08", "methodology_caveat", ("c_ce_fit",), remediation="model", digest=d_ce, check="reporting_delay_approx"),
        _rf("CE-09", "minor", ("c_ce_fit",), remediation="analysis", digest=d_ce, check="plot_legend"),
        _rf("CE-10", "minor", ("c_ce_cea",), remediation="analysis", digest=d_ce, check="note_typo"),
    )

    return {
        "archetype_abstention": {
            "digest": d_abs, "claims": abs_claims, "policy_claims": abs_pol,
            "findings": abs_findings, "caps": abs_caps,
        },
        "archetype_stochastic_2city": {
            "digest": d_s2, "claims": s2_claims, "policy_claims": s2_pol,
            "findings": s2_findings, "caps": {},
        },
        "archetype_coupled_eradication": {
            "digest": d_ce, "claims": ce_claims, "policy_claims": ce_pol,
            "findings": ce_findings, "caps": {},
        },
    }


# ---------------------------------------------------------------------------
# 1. 28-Finding Live-Findings Replay, S4 Invariance & Counterfactuals
# ---------------------------------------------------------------------------


def test_28_finding_replay_baseline_s4_invariance_and_counterfactuals() -> None:
    """Reproduces 7+11+10=28 findings across 12 claims, S4 abstention invariance, SCOPED counterfactual, and fail-closed."""
    fx = _build_28_finding_replay_fixture()
    pol = PolicyThresholds()
    assert sum(len(v["findings"]) for v in fx.values()) == 28
    assert sum(len(v["claims"]) for v in fx.values()) == 12

    # 1. Baseline replay: abstention & coupled-eradication land WITHHELD; 2-city has 1 model-bug claim WITHHELD and 2 external/analysis claims EXPLORATORY -> SCOPED!
    expected_baseline = {
        "archetype_abstention": (
            StudyVerdict.WITHHELD,
            {
                "c_abs_calib": ClaimTier.DIRECTIONAL,
                "c_abs_rank": ClaimTier.WITHHELD,
                "c_abs_cea": ClaimTier.WITHHELD,
                "c_abs_budget": ClaimTier.WITHHELD,
            },
        ),
        "archetype_stochastic_2city": (
            StudyVerdict.SCOPED,
            {
                "c_s2_fit": ClaimTier.DIRECTIONAL,
                "c_s2_threshold": ClaimTier.WITHHELD,
                "c_s2_coverage": ClaimTier.EXPLORATORY,
                "c_s2_cea": ClaimTier.EXPLORATORY,
            },
        ),
        "archetype_coupled_eradication": (
            StudyVerdict.WITHHELD,
            {
                "c_ce_fit": ClaimTier.DIRECTIONAL,
                "c_ce_mech": ClaimTier.WITHHELD,
                "c_ce_elim": ClaimTier.WITHHELD,
                "c_ce_cea": ClaimTier.WITHHELD,
            },
        ),
    }
    for name, cfg in fx.items():
        ev = ExperimentEvidence(
            cfg["claims"], cfg["policy_claims"], cfg["digest"],
            invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
            claim_tier_caps=cfg["caps"],
        )
        dec = decide(pol, ev, [], ReviewLedger(findings=cfg["findings"]))
        exp_verdict, exp_tiers = expected_baseline[name]
        assert dec.verdict == exp_verdict, name
        assert dec.claim_tiers == exp_tiers, name

    # 2. S4 invariant: abstention archetype stays WITHHELD even if critic returns [] OR resolves ALL 7 findings!
    abs_cfg = fx["archetype_abstention"]
    abs_ev = ExperimentEvidence(
        abs_cfg["claims"], abs_cfg["policy_claims"], abs_cfg["digest"],
        invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
        claim_tier_caps=abs_cfg["caps"],
    )
    dec_empty = decide(pol, abs_ev, [], ReviewLedger())
    assert dec_empty.verdict == StudyVerdict.WITHHELD
    assert all(dec_empty.claim_tiers[c] == ClaimTier.WITHHELD for c in abs_cfg["policy_claims"])

    all_resolved = tuple(
        ClosureEvent(f.finding_id, "critic_b", "openai", abs_cfg["digest"], "resolved", "All closed")
        for f in abs_cfg["findings"]
    )
    dec_res = decide(pol, abs_ev, [], ReviewLedger(findings=abs_cfg["findings"], closures=all_resolved))
    assert dec_res.verdict == StudyVerdict.WITHHELD
    assert dec_res.claim_tiers["c_abs_calib"] == ClaimTier.CERTIFIED
    assert all(dec_res.claim_tiers[c] == ClaimTier.WITHHELD for c in abs_cfg["policy_claims"])

    # 3. 2-stratum stochastic counterfactual: resolving threshold/coverage estimand defects while cost transfer stays
    #    evidence_limited yields StudyVerdict.SCOPED (threshold=DIRECTIONAL, cea=WITHHELD)!
    s2 = fx["archetype_stochastic_2city"]
    s2_closures = (
        ClosureEvent("S2-01", "critic_b", "openai", s2["digest"], "resolved", "Estimand fixed in code"),
        ClosureEvent("S2-02", "critic_b", "openai", s2["digest"], "resolved", "Denominator verified"),
        ClosureEvent("S2-03", "critic_b", "openai", s2["digest"], "evidence_limited", "No external cost anchor"),
    )
    s2_ev = ExperimentEvidence(
        s2["claims"], s2["policy_claims"], s2["digest"],
        invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
    )
    dec_s2 = decide(pol, s2_ev, [], ReviewLedger(findings=s2["findings"], closures=s2_closures))
    assert dec_s2.verdict == StudyVerdict.SCOPED
    assert dec_s2.claim_tiers["c_s2_threshold"] == ClaimTier.DIRECTIONAL
    assert dec_s2.claim_tiers["c_s2_coverage"] == ClaimTier.DIRECTIONAL
    assert dec_s2.claim_tiers["c_s2_cea"] == ClaimTier.EXPLORATORY

    # 4. Coupled eradication fail-closed: resolving ALL economic/scope findings while wrong-sign mechanism stays open
    #    STILL yields StudyVerdict.WITHHELD!
    ce = fx["archetype_coupled_eradication"]
    ce_closures = tuple(
        ClosureEvent(f.finding_id, "critic_b", "openai", ce["digest"], "resolved", "Resolved non-mechanism finding")
        for f in ce["findings"]
        if f.finding_id != "CE-01"
    )
    ce_ev = ExperimentEvidence(
        ce["claims"], ce["policy_claims"], ce["digest"],
        invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
    )
    dec_ce = decide(pol, ce_ev, [], ReviewLedger(findings=ce["findings"], closures=ce_closures))
    assert dec_ce.verdict == StudyVerdict.WITHHELD
    assert all(dec_ce.claim_tiers[c] == ClaimTier.WITHHELD for c in ce["policy_claims"])


# ---------------------------------------------------------------------------
# 2. All 8 Formal Evidence-Contract Properties
# ---------------------------------------------------------------------------


def test_eight_formal_evidence_contract_properties() -> None:
    """Verifies monotonicity, positive ceiling, policy abstention, locality, digest binding, evidence_limited, failure safety, objective."""
    pol = PolicyThresholds()
    claims, pol_claims, digest = ("c_desc", "c_pol1", "c_pol2"), ("c_pol1", "c_pol2"), "sha256:prop_v1"
    sev_tier = {ClaimTier.CERTIFIED: 0, ClaimTier.DIRECTIONAL: 1, ClaimTier.EXPLORATORY: 2, ClaimTier.WITHHELD: 3}
    sev_verd = {StudyVerdict.CERTIFIED: 0, StudyVerdict.SCOPED: 1, StudyVerdict.WITHHELD: 2, StudyVerdict.INVALID: 3}

    # P1: Monotonicity under added finding + cap
    ev_clean = ExperimentEvidence(claims, pol_claims, digest, invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True)
    d0 = decide(pol, ev_clean, [])
    f_mag = _rf("P-MAG", "pivotal_magnitude", ("c_pol1",), digest=digest)
    d1 = decide(pol, ev_clean, [], ReviewLedger(findings=(f_mag,)))
    ev_capped = ExperimentEvidence(
        claims, pol_claims, digest, invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
        claim_tier_caps={"c_pol1": ClaimTier.WITHHELD},
    )
    d2 = decide(pol, ev_capped, [], ReviewLedger(findings=(f_mag,)))
    assert sev_verd[d0.verdict] <= sev_verd[d1.verdict] <= sev_verd[d2.verdict]
    for cid in claims:
        assert sev_tier[d0.claim_tiers[cid]] <= sev_tier[d1.claim_tiers[cid]] <= sev_tier[d2.claim_tiers[cid]]

    # P2: Positive evidence ceiling rejects unknown claim_tier_caps keys with ValueError (never silently drops!)
    ev_bad_cap = ExperimentEvidence(
        claims, pol_claims, digest, invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
        claim_tier_caps={"c_typo_unknown": ClaimTier.WITHHELD},
    )
    with pytest.raises(ValueError, match="unknown claim_ids"):
        decide(pol, ev_bad_cap, [])

    # P3: Policy abstention -> WITHHELD even when descriptive claim is CERTIFIED and 0 blocking violations
    ev_all_pol_cap = ExperimentEvidence(
        claims, pol_claims, digest, invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True,
        claim_tier_caps={"c_pol1": ClaimTier.WITHHELD, "c_pol2": ClaimTier.WITHHELD},
    )
    d_abs = decide(pol, ev_all_pol_cap, [])
    assert d_abs.verdict == StudyVerdict.WITHHELD
    assert d_abs.claim_tiers["c_desc"] == ClaimTier.CERTIFIED

    # P4: Claim locality — finding on c_pol1 leaves c_desc and c_pol2 untouched
    assert d1.claim_tiers == {
        "c_desc": ClaimTier.CERTIFIED, "c_pol1": ClaimTier.DIRECTIONAL, "c_pol2": ClaimTier.CERTIFIED
    }

    # P5 & P6: Digest binding & evidence_limited / wont_fix non-closing preservation
    f_dir = _rf("P-DIR", "pivotal_direction", ("c_pol2",), remediation="external_evidence", digest=digest)
    l_el = ReviewLedger(
        findings=(f_dir,),
        closures=(ClosureEvent("P-DIR", "critic_b", "openai", digest, "evidence_limited", "Data absent"),),
    )
    l_wf = ReviewLedger(
        findings=(f_dir,),
        closures=(ClosureEvent("P-DIR", "critic_b", "openai", digest, "wont_fix", "Deferred"),),
    )
    l_res = ReviewLedger(
        findings=(f_dir,),
        closures=(ClosureEvent("P-DIR", "critic_b", "openai", digest, "resolved", "Fixed"),),
    )
    assert len(l_el.open_findings(digest)) == 1
    assert len(l_wf.open_findings(digest)) == 1
    assert len(l_res.open_findings(digest)) == 0
    assert len(l_res.open_findings("sha256:prop_v2")) == 1  # digest change reopens!

    # P8: Fixed objective — methodology_caveat caps to DIRECTIONAL, minor is non-downgrading, remediation validated
    f_cav = _rf("P-CAV", "methodology_caveat", ("c_desc",), digest=digest, check="rolling_leak")
    f_min = _rf("P-MIN", "minor", ("c_pol1",), digest=digest, check="style")
    d_cav = decide(pol, ev_clean, [], ReviewLedger(findings=(f_cav, f_min)))
    assert d_cav.verdict == StudyVerdict.SCOPED
    assert d_cav.claim_tiers == {
        "c_desc": ClaimTier.DIRECTIONAL, "c_pol1": ClaimTier.CERTIFIED, "c_pol2": ClaimTier.CERTIFIED
    }
    assert any("methodology_caveat" in r for r in d_cav.reasons)
    with pytest.raises(SchemaError, match="remediation"):
        _rf("P-BAD", "minor", ("c_desc",), remediation="invalid_remediation", digest=digest)
    assert ReviewFinding.from_dict({k: v for k, v in f_min.to_dict().items() if k != "remediation"}).remediation == "model"


# ---------------------------------------------------------------------------
# 3. Issue #579 #1: Parallel Straggler Grace-Window & Per-Branch Persistence
# ---------------------------------------------------------------------------


def test_issue579_parallel_straggler_grace_window_and_receipt_persistence(tmp_path: Path) -> None:
    """Fast unlocking branch wins after post_unlock_grace_s without blocking on slow sibling; receipt persisted."""
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    release_straggler = threading.Event()

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        if tag.startswith("branch_1"):
            release_straggler.wait(timeout=10.0)
        (work_dir / "model" / "interface.py").write_text(f'TAG = "{tag}"\n', encoding="utf-8")
        return {"tag": tag}

    def s2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        bid = work_dir.name
        dg = f"sha256:{bid}"
        return StubStage2aReceipt(True, dg, _make_decision(dg), rolling_report={"pooled_wape": 0.14})

    def ho_eval(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        dec = _make_decision("sha256:branch_0", review_ledger=cfg.review_ledger, has_cross_family_review=cfg.has_cross_family_review)
        return StubHostEvalReceipt("sha256:branch_0", False, 1, {"pooled_wape": 0.15}, None, None, dec)

    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(), holdout_config=StubHoldoutConfig(),
        max_repair_rounds=0, parallel_branches=2, post_unlock_grace_s=0.15, branch_deadline_s=5.0,
    )
    t0 = time.monotonic()
    try:
        res = V5Workflow(
            wf_cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [],
            stage2a_evaluator=s2a_eval, holdout_evaluator=ho_eval,
        ).run()
        elapsed = time.monotonic() - t0
    finally:
        release_straggler.set()

    assert elapsed < 2.5
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.winning_branch == "branch_0"
    assert (state_dir / "branches" / "branch_0" / "stage2a_receipt.json").is_file()
    wf_rcpt = json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    by_b = {row["branch_id"]: row for row in wf_rcpt["branch_candidates"]}
    assert by_b["branch_0"]["unlock_allowed"] is True
    assert by_b["branch_1"]["status"] == "timed_out"

    # Hard branch_deadline_s when ALL branches stall cleanly blocks with zero holdout looks
    stall_ev = threading.Event()
    ho_called = False

    def blocked_ho(*args: Any, **kwargs: Any) -> Any:
        nonlocal ho_called
        ho_called = True
        raise AssertionError("Holdout must not run on branch_deadline timeout")

    cfg_tmo = V5WorkflowConfig(
        app_dir=tmp_path / "t_app", state_dir=tmp_path / "t_state", vault_dir=tmp_path / "t_vault",
        stage2a_config=StubStage2aConfig(), holdout_config=StubHoldoutConfig(),
        max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.12,
    )
    (tmp_path / "t_app").mkdir()
    (tmp_path / "t_vault").mkdir()
    try:
        res_tmo = V5Workflow(
            cfg_tmo, builder_fn=lambda p, d, t: (stall_ev.wait(timeout=5.0), {})[1],
            stage2a_evaluator=s2a_eval, holdout_evaluator=blocked_ho,
        ).run()
    finally:
        stall_ev.set()
    assert res_tmo.final_state == WorkflowState.BLOCKED
    assert ho_called is False


# ---------------------------------------------------------------------------
# 4. Issue #579 #2: Monotonic Tightening-Only policy_thresholds & CLI Spec
# ---------------------------------------------------------------------------


def test_issue579_monotonic_policy_thresholds_and_spec_bundle(tmp_path: Path) -> None:
    """Tightening policy_thresholds succeeds & enforces stricter R-hat; any loosening/bool/unknown raises SchemaError."""
    tight = parse_policy_thresholds({
        "rhat_max": 1.05, "ess_min_deep": 400.0, "min_abc_accepted": 400,
        "train_wape_max": 0.40, "pareto_k_max": 0.5, "min_surrogate_verified": 100,
    })
    assert tight.rhat_max == pytest.approx(1.05)
    assert tight.ess_min_deep == pytest.approx(400.0)
    assert tight.min_abc_accepted == 400

    for bad_map in (
        {"rhat_max": 1.30},             # loosening
        {"ess_min_deep": 100.0},        # loosening
        {"min_abc_accepted": 200},      # loosening
        {"train_wape_max": 0.80},       # loosening
        {"rhat_max": True},             # bool
        {"rhat_max": float("nan")},     # non-finite
        {"min_abc_accepted": 350.5},    # non-int float
        {"not_a_threshold": 0.1},       # unknown key
    ):
        with pytest.raises(SchemaError):
            parse_policy_thresholds(bad_map)

    # Verify tighter rhat_max=1.05 actually rejects chains with R-hat ~1.06 that pass default 1.20!
    rng = np.random.default_rng(77)
    base = _ar1_chains(rng, 4, 400, 1.0, 0.2)
    base[0, :] += 0.10
    base[1, :] -= 0.10
    p_npz = tmp_path / "mid_rhat.npz"
    np.savez(p_npz, theta=base, draw=np.arange(400), **{"sample_stats/draws_ordered": np.array(True)})
    man = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "mid_rhat.npz", inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        parameters=(ParameterSpec("theta", "calibrated", -5.0, 5.0),),
    )
    assert audit_posterior_artifact(p_npz, spec=man.active_hypotheses[0], manifest=man, policy=PolicyThresholds(), is_deep=False) == []
    viols_tight = audit_posterior_artifact(p_npz, spec=man.active_hypotheses[0], manifest=man, policy=tight, is_deep=False)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in viols_tight)

    # Full spec bundle loading with claim_tier_caps, policy_information_cutoff, require_fold_posterior, timing knobs
    spec_path = tmp_path / "study_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump({
            "origin": 4, "horizon": 3, "scenarios": ["baseline", "arm_a"],
            "claim_ids": ["c_epi", "c_cea"], "policy_claim_ids": ["c_cea"],
            "claim_tier_caps": {"c_cea": "WITHHELD"},
            "policy_thresholds": {"rhat_max": 1.05, "ess_min_deep": 350},
            "policy_information_cutoff": "2024-12",
            "require_fold_posterior": True,
            "branch_deadline_s": 120.0, "post_unlock_grace_s": 30.0, "max_critic_repair_rounds": 1,
        }),
        encoding="utf-8",
    )
    bundle = load_v5_study_bundle(spec_path)
    assert bundle.policy.rhat_max == pytest.approx(1.05)
    assert bundle.stage2a_config.require_fold_posterior is True
    assert bundle.stage2a_config.preview_scenarios == ("arm_a",)
    assert bundle.holdout_config.claim_tier_caps == {"c_cea": ClaimTier.WITHHELD}
    assert bundle.holdout_config.policy_information_cutoff == "2024-12"
    assert bundle.branch_deadline_s == pytest.approx(120.0)
    assert bundle.post_unlock_grace_s == pytest.approx(30.0)
    assert bundle.max_critic_repair_rounds == 1
    s2a_c, ho_c = load_v5_study_spec(spec_path)
    assert s2a_c == bundle.stage2a_config and ho_c == bundle.holdout_config

    # Unknown claim in claim_tier_caps rejected in spec loader
    bad_cap_spec = tmp_path / "bad_cap.yaml"
    bad_cap_spec.write_text("origin: 4\nhorizon: 3\nclaim_ids: [c_epi]\nclaim_tier_caps:\n  c_bad: WITHHELD\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="unknown claim_id"):
        load_v5_study_bundle(bad_cap_spec)

    # Strict closure JSON parser fails closed on prose/array/extra keys/duplicate keys
    assert extract_critic_closure_json('{"closures": [], "new_findings": []}') == {"closures": [], "new_findings": []}
    assert extract_critic_closure_json('```json\n{"closures": [], "new_findings": []}\n```') == {"closures": [], "new_findings": []}
    for bad_cl in ("", "[]", "ok {}", '{"closures": []}', '{"closures": [], "new_findings": [], "x": 1}', '{"closures": [], "closures": [], "new_findings": []}'):
        with pytest.raises(SchemaError):
            extract_critic_closure_json(bad_cl)


# ---------------------------------------------------------------------------
# 5. Issue #579 #3/#4/#5, Issue #580 #3, Per-Stratum, Preview & Cutoff
# ---------------------------------------------------------------------------


def test_issue579_posterior_abc_replication_ancestors_exact_mh_and_xarray_hygiene(tmp_path: Path) -> None:
    """Catches sliced ABC independent_runs=1, collapsed n_unique_ancestors, shifted replicates; passes exact-MH & .dataset."""
    pol = PolicyThresholds()
    rng = np.random.default_rng(99)
    man_abc = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "abc.npz", inference_kind="abc_smc"),), (),
        EngineSpec("stochastic_abm", "fixed_dt", probe_replicates=2),
        parameters=(ParameterSpec("theta", "calibrated", -5.0, 5.0),),
    )
    h_abc = man_abc.active_hypotheses[0]

    # 1. Collapsed n_unique_ancestors caught (< max(20, 300 // 4) = 75)
    p_anc = tmp_path / "anc_low.npz"
    np.savez(p_anc, theta=rng.normal(size=400), log_weight=np.zeros(400), n_unique_ancestors=np.array(12))
    v_anc = audit_posterior_artifact(p_anc, spec=h_abc, manifest=man_abc, policy=pol)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL and "ancestors" in v.detail for v in v_anc)

    # 2. Sliced single population (shape (4, 100) with independent_runs=1) caught!
    p_slice = tmp_path / "sliced_abc.npz"
    np.savez(p_slice, theta=rng.normal(size=(4, 100)), log_weight=np.zeros((4, 100)), independent_runs=np.array(1))
    v_slice = audit_posterior_artifact(p_slice, spec=h_abc, manifest=man_abc, policy=pol)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL and "sliced" in v.detail for v in v_slice)

    # 3. replicate_id with <2 unique IDs on multi-row array caught; shifted 2 replicates caught; mixed 2 replicates pass!
    p_rep1 = tmp_path / "rep_one.npz"
    np.savez(p_rep1, theta=rng.normal(size=(2, 200)), log_weight=np.zeros((2, 200)), replicate_id=np.array([0, 0]))
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in audit_posterior_artifact(p_rep1, spec=h_abc, manifest=man_abc, policy=pol))

    p_rep_bad = tmp_path / "rep_shifted.npz"
    arr_bad = np.vstack([rng.normal(0.0, 0.2, 200), rng.normal(1.5, 0.2, 200)])
    np.savez(p_rep_bad, theta=arr_bad, log_weight=np.zeros((2, 200)), replicate_id=np.array([0, 1]), independent_runs=np.array(2))
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in audit_posterior_artifact(p_rep_bad, spec=h_abc, manifest=man_abc, policy=pol))

    p_rep_ok = tmp_path / "rep_ok.npz"
    np.savez(
        p_rep_ok, theta=rng.normal(0.0, 0.5, (2, 200)), log_weight=np.zeros((2, 200)),
        replicate_id=np.array([0, 1]), independent_runs=np.array(2), n_unique_ancestors=np.array(120),
    )
    assert audit_posterior_artifact(p_rep_ok, spec=h_abc, manifest=man_abc, policy=pol) == []

    # 4. Issue #580 #3: exact-MH proposal-emulator (mcmc + surrogate_audit with exact_mh=True & fidelity_status='ok')
    man_emh = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "emh.npz", inference_kind="mcmc", uses_surrogate=True),), (),
        EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        parameters=(ParameterSpec("theta", "calibrated", -5.0, 5.0),),
    )
    p_emh = tmp_path / "emh.npz"
    np.savez(
        p_emh, theta=_ar1_chains(rng, 4, 250, 0.0, 0.5), draw=np.arange(250),
        **{
            "sample_stats/draws_ordered": np.array(True),
            "surrogate_audit/exact_mh": np.array(True),
            "surrogate_audit/fidelity_status": np.array(["ok"]),
            "surrogate_audit/true_blowup_pct": np.array([0.0]),
            "surrogate_audit/n_verified": np.array([64]),
        },
    )
    assert audit_posterior_artifact(p_emh, spec=man_emh.active_hypotheses[0], manifest=man_emh, policy=pol) == []

    # 5. Issue #579 #5: zero deprecated .ds access in posterior_io.py / host_cleanroom.py + clean NetCDF load
    for rel in ("v3/posterior_io.py", "v3/host_cleanroom.py"):
        assert ".ds" not in (REPO_ROOT / rel).read_text(encoding="utf-8"), rel
    pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    nc_p = save_posterior_netcdf(
        tmp_path / "hygiene.nc",
        posterior={"theta": _ar1_chains(rng, 4, 250, 0.0, 0.5)},
        sample_stats={"draws_ordered": True},
        surrogate_audit={"exact_mh": True, "fidelity_status": "ok", "true_blowup_pct": 0.0, "n_verified": 64},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert audit_posterior_artifact(nc_p, spec=man_emh.active_hypotheses[0], manifest=man_emh, policy=pol) == []
    ds_warns = [w for w in caught if ".ds" in str(w.message) or "dataset" in str(w.message).lower()]
    assert ds_warns == []


def test_per_stratum_scoring_rolling_honesty_cea_preview_and_cutoff(tmp_path: Path) -> None:
    """Tests per_stratum scoring, rolling fold_key modes, pre-holdout CEA preview, and policy_information_cutoff."""
    # 1. Per-stratum scoring in host_scoring.py
    pred_rows = []
    for p in (1, 2):
        for d in range(5):
            pred_rows.append({"period": p, "stratum": "S_low", "draw_id": d, "y": 100.0 + (d - 2)})
            pred_rows.append({"period": p, "stratum": "S_high", "draw_id": d, "y": 250.0 + (d - 2)})
    obs_s = pd.DataFrame({
        "period": [1, 2, 1, 2], "stratum": ["S_low", "S_low", "S_high", "S_high"],
        "y": [100.0, 100.0, 200.0, 200.0],
    })
    rep = score_predictions(pd.DataFrame(pred_rows), obs_s, split="holdout", target_cols=["y"], policy=PolicyThresholds())
    assert set(rep.per_stratum) == {"S_low", "S_high"}
    assert rep.per_stratum["S_low"]["n_rows"] == 2
    assert rep.per_stratum["S_low"]["wape"] == pytest.approx(0.0, abs=1e-12)
    assert rep.per_stratum["S_high"]["wape"] == pytest.approx(0.25, rel=1e-9)
    assert rep.to_dict()["per_stratum"]["S_high"]["wape"] == pytest.approx(0.25, rel=1e-9)

    # 2. Rolling fold_key honesty + Stage-2a CEA preview + Holdout policy_information_cutoff
    app_dir, vault_dir = tmp_path / "app", tmp_path / "vault"
    vault_dir.mkdir()
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_dir)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)

    # 2a: fold_key=None, require_fold_posterior=False -> retrospective_replay + CEA preview populated
    s2a_retro = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), preview_scenarios=("arm_a", "arm_b"), timeout_s=60,
        ),
    )
    assert s2a_retro.decision.stage2a_unlock_allowed is True
    assert s2a_retro.rolling_report["rolling_mode"] == "retrospective_replay"
    assert s2a_retro.rolling_report["independent_out_of_sample"] is False
    prev = s2a_retro.probe_summary.get("stage2a_cea_preview")
    assert prev is not None and prev["available"] is True
    assert set(prev["preview_scenarios"]) == {"baseline", "arm_a", "arm_b"}

    # 2b: fold_key=None, require_fold_posterior=True -> fails closed!
    s2a_req = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), require_fold_posterior=True, timeout_s=60,
        ),
    )
    assert s2a_req.decision.stage2a_unlock_allowed is False
    assert s2a_req.rolling_report["independent_out_of_sample"] is False
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in s2a_req.violations)

    # 2c: Add distinct fold_posteriors['fold_1'] -> out_of_sample=True & finite max_rhat exposed!
    rng_f = np.random.default_rng(2027)
    fold_rate = np.clip(_ar1_chains(rng_f, 4, 250, 1.0, 0.05), 0.5, 1.5)
    fold_uc = np.full_like(fold_rate, 12.0) + 0.5 * rng_f.normal(size=fold_rate.shape)
    np.savez(
        app_dir / "output" / "posterior_H1_fold1.npz",
        rate=fold_rate,
        draw=np.arange(fold_rate.shape[1], dtype=np.int64),
        **{"operational_prior/unit_cost": fold_uc, "sample_stats/draws_ordered": np.array(True)},
    )
    man_p = app_dir / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"fold_1": "output/posterior_H1_fold1.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    s2a_oos = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key="fold_1", require_fold_posterior=True, timeout_s=60,
        ),
    )
    assert s2a_oos.decision.stage2a_unlock_allowed is True
    assert s2a_oos.rolling_report["rolling_mode"] == "out_of_sample"
    assert s2a_oos.rolling_report["independent_out_of_sample"] is True
    assert isinstance(s2a_oos.posterior_summary.get("max_rhat"), float)
    assert s2a_oos.posterior_summary["max_rhat"] <= 1.05
    assert s2a_oos.posterior_summary["rhat_nonfinite"] is False

    # 2d: Holdout policy_information_cutoff stamped in host_holdout_receipt.json & host_numbers.json
    ho_rcpt = evaluate_sealed_holdout_and_scenarios(
        app_dir, vault_dir, tmp_path / "state" / "ledger.json",
        HoldoutEvalConfig(
            origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
            obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            stage2a_receipt=s2a_oos, has_cross_family_review=True, timeout_s=60, max_eval_draws=8,
            policy_information_cutoff="2024-12",
        ),
    )
    assert ho_rcpt.policy_information_cutoff == "2024-12"
    disk_ho = json.loads((app_dir / "output" / "host_holdout_receipt.json").read_text(encoding="utf-8"))
    assert disk_ho["policy_information_cutoff"] == "2024-12"
    nums_p = render_host_numbers(app_dir, ho_rcpt)
    nums = json.loads(nums_p.read_text(encoding="utf-8"))
    assert nums["R:meta:policy_information_cutoff"] == "2024-12"


# ---------------------------------------------------------------------------
# 6. Stage-5 Brief Token Renderer & Conditional Pre-Holdout Critic Repair
# ---------------------------------------------------------------------------


def test_render_publication_brief_substitution_unmatched_and_symlink_refusal(tmp_path: Path) -> None:
    """render_publication_brief substitutes known tokens, lists unmatched fail-closed, and refuses symlinks."""
    out = tmp_path / "output"
    out.mkdir()
    nums_p = out / "host_numbers.json"
    nums_p.write_text(
        json.dumps({
            "R:decision:verdict": "SCOPED",
            "R:holdout_wape": 0.164321,
            "R:scen:arm_a:cases:point": 1200.0,
            "R:meta:holdout_looks": 1,
        }),
        encoding="utf-8",
    )
    brief_p = out / "publication_brief.md"
    brief_p.write_text(
        "Verdict={{R:decision:verdict}}, WAPE={{R:holdout_wape}}, Cases={{R:scen:arm_a:cases:point}}, "
        "Looks={{R:meta:holdout_looks}}, Missing={{R:not_present}}.\n",
        encoding="utf-8",
    )
    res = render_publication_brief(brief_p, nums_p)
    assert res["n_replaced"] == 4
    assert res["unmatched_tokens"] == ["R:not_present"]
    rendered = Path(res["rendered_path"]).read_text(encoding="utf-8")
    assert "Verdict=SCOPED" in rendered
    assert "WAPE=0.1643" in rendered
    assert "Cases=1200" in rendered
    assert "Looks=1" in rendered
    assert "{{R:not_present}}" in rendered

    sym_brief = out / "sym_brief.md"
    sym_brief.symlink_to(brief_p)
    with pytest.raises(Exception):
        render_publication_brief(sym_brief, nums_p)


def test_conditional_critic_repair_skip_success_and_rollback(tmp_path: Path) -> None:
    """Tests $0 skip on external_evidence, successful digest-bound closure merge, and clean rollback on failure."""
    # Case 1: Only external_evidence pivotal finding -> skips repair at $0 cost
    app1, st1, v1 = tmp_path / "a1", tmp_path / "s1", tmp_path / "v1"
    app1.mkdir()
    v1.mkdir()
    b_calls_1, cl_calls_1 = 0, 0

    def b1(p: str, d: Path, tag: str) -> Mapping[str, Any]:
        nonlocal b_calls_1
        b_calls_1 += 1
        return {"tag": tag}

    def cl1(p: str, d: Path, dg: str) -> Mapping[str, Any]:
        nonlocal cl_calls_1
        cl_calls_1 += 1
        return {"closures": [], "new_findings": []}

    ext_finding = [{
        "finding_id": "EXT-1", "entity": "cost", "check": "external_anchor", "impact": "pivotal_direction",
        "remediation": "external_evidence", "affected_claims": ["c_cea"],
        "explanation": "No external unit cost.", "requested_evidence": "External survey.",
    }]
    r1 = V5Workflow(
        V5WorkflowConfig(app1, st1, v1, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=1),
        builder_fn=b1, critic_fn=lambda p, d, dg: ext_finding, critic_closure_fn=cl1,
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, "sha256:d1", _make_decision("sha256:d1")),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
            "sha256:d1", False, 1, {"pooled_wape": 0.1}, None, None,
            _make_decision("sha256:d1", review_ledger=c.review_ledger, has_cross_family_review=c.has_cross_family_review),
        ),
    ).run()
    assert b_calls_1 == 1 and cl_calls_1 == 0
    assert r1.decision.verdict == StudyVerdict.SCOPED
    assert r1.decision.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY
    assert json.loads((st1 / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["critic_repair"]["attempted"] is False

    # Case 2: Repairable model finding + external_evidence finding -> repairs to digest_b, resolves model finding,
    # keeps external_evidence finding open, renders publication brief!
    app2, st2, v2 = tmp_path / "a2", tmp_path / "s2", tmp_path / "v2"
    app2.mkdir()
    v2.mkdir()
    ho_seen_digests: list[str] = []

    def b2(p: str, d: Path, tag: str) -> Mapping[str, Any]:
        (d / "model").mkdir(exist_ok=True)
        (d / "output").mkdir(exist_ok=True)
        ver = "v2" if "critic_repair" in tag else "v1"
        (d / "model" / "interface.py").write_text(f'VER = "{ver}"\n', encoding="utf-8")
        return {"ver": ver}

    def s2_eval(d: Path, c: Any, *, policy: Any = None) -> StubStage2aReceipt:
        txt = (d / "model" / "interface.py").read_text(encoding="utf-8")
        dg = "sha256:repaired_v2" if '"v2"' in txt else "sha256:orig_v1"
        return StubStage2aReceipt(True, dg, _make_decision(dg, claim_ids=("c_epi", "c_thr", "c_cea"), policy_claim_ids=("c_thr", "c_cea")))

    two_findings = [
        {
            "finding_id": "MOD-1", "entity": "estimand", "check": "threshold_bug", "impact": "pivotal_direction",
            "remediation": "model", "affected_claims": ["c_thr"],
            "explanation": "Wrong threshold formula.", "requested_evidence": "Fix formula.",
        },
        {
            "finding_id": "EXT-2", "entity": "cost", "check": "cost_transfer", "impact": "pivotal_direction",
            "remediation": "external_evidence", "affected_claims": ["c_cea"],
            "explanation": "No local cost data.", "requested_evidence": "Local cost study.",
        },
    ]

    def cl2(p: str, d: Path, dg: str) -> Mapping[str, Any]:
        assert dg == "sha256:repaired_v2"
        assert '"v2"' in (d / "model" / "interface.py").read_text(encoding="utf-8")
        return {
            "closures": [
                {"finding_id": "MOD-1", "resolution": "resolved", "evidence_note": "Verified fixed in v2"},
                {"finding_id": "EXT-2", "resolution": "evidence_limited", "evidence_note": "Still unanchored"},
            ],
            "new_findings": [],
        }

    def ho2(d: Path, v: Path, lp: Path, c: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        ho_seen_digests.append("sha256:repaired_v2")
        assert '"v2"' in (d / "model" / "interface.py").read_text(encoding="utf-8")
        dec = _make_decision(
            "sha256:repaired_v2", review_ledger=c.review_ledger, has_cross_family_review=c.has_cross_family_review,
            claim_ids=("c_epi", "c_thr", "c_cea"), policy_claim_ids=("c_thr", "c_cea"),
        )
        return StubHostEvalReceipt("sha256:repaired_v2", False, 1, {"pooled_wape": 0.12}, None, None, dec)

    def pub2(p: str, d: Path) -> Mapping[str, Any]:
        (d / "output" / "publication_brief.md").write_text(
            "Verdict={{R:decision:verdict}} Thr={{R:claim:c_thr:tier}} CEA={{R:claim:c_cea:tier}}.\n", encoding="utf-8"
        )
        return {"ok": True}

    s2a_2 = StubStage2aConfig(claim_ids=("c_epi", "c_thr", "c_cea"), policy_claim_ids=("c_thr", "c_cea"))
    ho_c2 = StubHoldoutConfig(claim_ids=("c_epi", "c_thr", "c_cea"), policy_claim_ids=("c_thr", "c_cea"))
    r2 = V5Workflow(
        V5WorkflowConfig(app2, st2, v2, s2a_2, ho_c2, max_critic_repair_rounds=1),
        builder_fn=b2, critic_fn=lambda p, d, dg: two_findings, critic_closure_fn=cl2, publisher_fn=pub2,
        stage2a_evaluator=s2_eval, holdout_evaluator=ho2,
    ).run()
    assert r2.final_state == WorkflowState.PUBLISHED
    assert r2.decision.verdict == StudyVerdict.SCOPED
    assert r2.decision.claim_tiers == {
        "c_epi": ClaimTier.CERTIFIED, "c_thr": ClaimTier.CERTIFIED, "c_cea": ClaimTier.EXPLORATORY
    }
    assert ho_seen_digests == ["sha256:repaired_v2"]
    rendered_brief = (app2 / "output" / "publication_brief_rendered.md").read_text(encoding="utf-8")
    assert "Verdict=SCOPED Thr=CERTIFIED CEA=EXPLORATORY." in rendered_brief
    rcpt2 = json.loads((st2 / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert rcpt2["critic_repair"]["promoted"] is True
    assert rcpt2["brief_render"]["n_replaced"] == 3 and rcpt2["brief_render"]["unmatched_tokens"] == []

    # Case 3: Closure failure (or builder self-closure) rolls back cleanly to digest_a + ledger_a (NEVER wipes ledger_a!)
    app3, st3, v3 = tmp_path / "a3", tmp_path / "s3", tmp_path / "v3"
    app3.mkdir()
    v3.mkdir()

    def bad_cl(p: str, d: Path, dg: str) -> Mapping[str, Any]:
        return {
            "closures": [{"finding_id": "MOD-1", "reviewer": "builder", "resolution": "resolved", "evidence_note": "spoof"}],
            "new_findings": [],
        }

    def ho3(d: Path, v: Path, lp: Path, c: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        assert '"v1"' in (d / "model" / "interface.py").read_text(encoding="utf-8")
        assert c.review_ledger is not None and len(c.review_ledger.findings) == 2
        dec = _make_decision(
            "sha256:orig_v1", review_ledger=c.review_ledger, has_cross_family_review=c.has_cross_family_review,
            claim_ids=("c_epi", "c_thr", "c_cea"), policy_claim_ids=("c_thr", "c_cea"),
        )
        return StubHostEvalReceipt("sha256:orig_v1", False, 1, {"pooled_wape": 0.12}, None, None, dec)

    r3 = V5Workflow(
        V5WorkflowConfig(app3, st3, v3, s2a_2, ho_c2, max_critic_repair_rounds=1),
        builder_fn=b2, critic_fn=lambda p, d, dg: two_findings, critic_closure_fn=bad_cl,
        stage2a_evaluator=s2_eval, holdout_evaluator=ho3,
    ).run()
    assert r3.decision.verdict == StudyVerdict.SCOPED
    assert r3.decision.claim_tiers["c_thr"] == ClaimTier.WITHHELD
    assert r3.decision.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY
    assert len(r3.review_ledger.findings) == 2
    assert json.loads((st3 / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["critic_repair"]["promoted"] is False


def test_make_cli_agents_isolates_branch_tmpdir_and_wires_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """make_cli_agents creates isolated per-branch TMPDIRs and returns working 4-tuple incl. critic_closure_fn."""
    from types import SimpleNamespace
    from v3 import v5_cli

    seen_calls: list[dict[str, Any]] = []

    def fake_run(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Mapping[str, Any]) -> dict[str, Any]:
        seen_calls.append({"provider": provider, "opts": dict(opts), "cfg_dir": cfg_dir})
        txt = '{"closures": [], "new_findings": []}' if "critic_closure" in str(cfg_dir) else "[]"
        return {"rc": 0, "timed_out": False, "final_text": txt, "read_only_mutations": []}

    monkeypatch.setattr(v5_cli, "_run_provider_cli", fake_run)
    args = SimpleNamespace(
        builder="claude", builder_model="m-b", critic="codex", critic_model="m-c",
        critic_fallback_model=None, idle_timeout=60, max_budget_usd=5.0,
    )
    b_fn, c_fn, p_fn, cl_fn = make_cli_agents(args, "instr", tmp_path / "logs", tmp_path / "state")
    b_fn("p0", tmp_path, "branch_0")
    b_fn("p1", tmp_path, "branch_1")
    assert c_fn("pc", tmp_path, "sha256:abc12345") == []
    assert cl_fn("pcl", tmp_path, "sha256:def67890") == {"closures": [], "new_findings": []}
    p_fn("pp", tmp_path)

    tmpdirs = [c["opts"]["extra_env"]["TMPDIR"] for c in seen_calls]
    assert tmpdirs[0] != tmpdirs[1]
    assert all(Path(td).is_dir() for td in tmpdirs)


# ---------------------------------------------------------------------------
# 7. PR A Hardening Regressions (Issue #579 Addendum P0-A/B/C + Codex/Opus)
# ---------------------------------------------------------------------------


def test_p0a_omp_threads_preserved_in_adapters_and_scaled_per_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-A: run_claude/run_codex preserve OMP_NUM_THREADS from extra_env/os.environ; make_cli_agents scales per branch."""
    from types import SimpleNamespace
    from v3 import v5_cli
    from v3.adapters.claude_cli import run_claude
    from v3.adapters.codex_cli import run_codex

    seen_envs: list[dict[str, str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> tuple[int, list[str], bool]:
        seen_envs.append(dict(kwargs["env"]))
        return 0, ['{"type":"result","result":"ok","total_cost_usd":0.0,"num_turns":1}\n'], False

    # 1. Default to "2" when unset in both os.environ and extra_env
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    run_claude("hi", model="claude-sonnet-4-6", cwd=tmp_path, cfg_dir=tmp_path / "c1", log_path=tmp_path / "c1.log", popen_fn=fake_popen)
    run_codex("hi", model="gpt-6.2-sol-healthcare", fallback_model=None, cwd=tmp_path, codex_home=tmp_path / "x1", log_path=tmp_path / "x1.log", popen_fn=fake_popen)
    assert seen_envs[0]["OMP_NUM_THREADS"] == "2" and seen_envs[1]["OMP_NUM_THREADS"] == "2"

    # 2. Preserve os.environ OMP_NUM_THREADS="16"
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    run_claude("hi", model="claude-sonnet-4-6", cwd=tmp_path, cfg_dir=tmp_path / "c2", log_path=tmp_path / "c2.log", popen_fn=fake_popen)
    run_codex("hi", model="gpt-6.2-sol-healthcare", fallback_model=None, cwd=tmp_path, codex_home=tmp_path / "x2", log_path=tmp_path / "x2.log", popen_fn=fake_popen)
    assert seen_envs[2]["OMP_NUM_THREADS"] == "16" and seen_envs[3]["OMP_NUM_THREADS"] == "16"

    # 3. Preserve extra_env OMP_NUM_THREADS="12" over os.environ
    run_claude(
        "hi", model="claude-sonnet-4-6", cwd=tmp_path, cfg_dir=tmp_path / "c3", log_path=tmp_path / "c3.log",
        extra_env={"OMP_NUM_THREADS": "12"}, popen_fn=fake_popen,
    )
    run_codex(
        "hi", model="gpt-6.2-sol-healthcare", fallback_model=None, cwd=tmp_path, codex_home=tmp_path / "x3", log_path=tmp_path / "x3.log",
        extra_env={"OMP_NUM_THREADS": "12"}, popen_fn=fake_popen,
    )
    assert seen_envs[4]["OMP_NUM_THREADS"] == "12" and seen_envs[5]["OMP_NUM_THREADS"] == "12"

    # 4. make_cli_agents computes per-branch OMP_NUM_THREADS + respects V5_BRANCH_OMP_THREADS + isolates TMPDIR
    import os

    captured: list[dict[str, str]] = []

    def fake_cli(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Mapping[str, Any]) -> dict[str, Any]:
        captured.append(dict(opts["extra_env"]))
        return {"rc": 0, "timed_out": False, "final_text": "[]", "read_only_mutations": []}

    monkeypatch.setattr(v5_cli, "_run_provider_cli", fake_cli)
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    monkeypatch.delenv("V5_BRANCH_OMP_THREADS", raising=False)
    args = SimpleNamespace(
        builder="claude", builder_model="m-b", critic="codex", critic_model="m-c",
        critic_fallback_model=None, idle_timeout=60, max_budget_usd=5.0, v5_parallel_branches=2,
    )
    b_fn, _, _, _ = make_cli_agents(args, "instr", tmp_path / "logs", tmp_path / "st_omp")
    b_fn("p0", tmp_path, "branch_0")
    assert captured[-1]["OMP_NUM_THREADS"] == "16"
    assert captured[-1]["OPENBLAS_NUM_THREADS"] == "2"
    assert captured[-1]["MKL_NUM_THREADS"] == "2"
    assert captured[-1]["NUMEXPR_NUM_THREADS"] == "2"
    assert captured[-1]["TMPDIR"] == captured[-1]["TEMP"] == captured[-1]["TMP"]
    assert Path(captured[-1]["TMPDIR"]).is_dir()

    monkeypatch.setenv("V5_BRANCH_OMP_THREADS", "8")
    b_fn("p1", tmp_path, "branch_1")
    assert captured[-1]["OMP_NUM_THREADS"] == "8"
    assert captured[-1]["TMPDIR"] != captured[-2]["TMPDIR"]


def test_p0b_straggler_cancel_event_stops_state_writes_and_reaps_real_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """P0-B/P1-1: cancel_event stops slow sibling eval/state writes AND make_cli_agents reaps real child process."""
    import os
    import subprocess
    from types import SimpleNamespace
    from v3 import v5_cli

    # Part 1: Workflow cancel_event wakes slow sibling and prevents eval / stage2a_receipt.json write
    app_dir, state_dir, vault_dir = tmp_path / "c_app", tmp_path / "c_state", tmp_path / "c_vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    b1_cancelled = threading.Event()
    eval_dirs: list[str] = []

    def cancellable_builder(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        if tag.startswith("branch_1"):
            assert cancel_event is not None
            if cancel_event.wait(timeout=5.0):
                b1_cancelled.set()
            return {"cancelled": True}
        (work_dir / "model" / "interface.py").write_text('TAG = "b0"\n', encoding="utf-8")
        return {"tag": tag}

    def s2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        eval_dirs.append(work_dir.name)
        dg = f"sha256:{work_dir.name}"
        return StubStage2aReceipt(True, dg, _make_decision(dg), rolling_report={"pooled_wape": 0.12})

    def ho_eval(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        dec = _make_decision("sha256:branch_0", review_ledger=cfg.review_ledger, has_cross_family_review=cfg.has_cross_family_review)
        return StubHostEvalReceipt("sha256:branch_0", False, 1, {"pooled_wape": 0.12}, None, None, dec)

    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(), holdout_config=StubHoldoutConfig(),
        max_repair_rounds=2, parallel_branches=2, post_unlock_grace_s=0.1, branch_deadline_s=5.0,
    )
    res = V5Workflow(
        wf_cfg, builder_fn=cancellable_builder, critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_eval, holdout_evaluator=ho_eval,
    ).run()
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.winning_branch == "branch_0"
    assert b1_cancelled.is_set()
    assert eval_dirs == ["branch_0"]
    assert not (state_dir / "branches" / "branch_1" / "stage2a_receipt.json").exists()

    # Diagnostic note when branch_deadline_s is set without post_unlock_grace_s
    app_n, st_n, v_n = tmp_path / "n_app", tmp_path / "n_state", tmp_path / "n_vault"
    app_n.mkdir()
    v_n.mkdir()
    V5Workflow(
        V5WorkflowConfig(app_n, st_n, v_n, StubStage2aConfig(), StubHoldoutConfig(), max_repair_rounds=0, parallel_branches=2, branch_deadline_s=5.0),
        builder_fn=lambda p, d, t: {}, critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_eval, holdout_evaluator=ho_eval,
    ).run()
    assert "branch_deadline_s set without post_unlock_grace_s" in capsys.readouterr().out

    # Part 2: make_cli_agents cancel_event kills a real sleeping child subprocess via reap_tagged_processes
    child_holder: dict[str, subprocess.Popen[bytes]] = {}
    started_ev = threading.Event()

    def real_sleeping_cli(
        provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Mapping[str, Any]
    ) -> dict[str, Any]:
        env = {**os.environ, **dict(opts["extra_env"])}
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=str(cwd), env=env, start_new_session=True,
        )
        child_holder["proc"] = proc
        started_ev.set()
        rc = proc.wait(timeout=15.0)
        return {"rc": rc, "timed_out": False, "final_text": "", "read_only_mutations": []}

    monkeypatch.setattr(v5_cli, "_run_provider_cli", real_sleeping_cli)
    args = SimpleNamespace(
        builder="claude", builder_model="m-b", critic="codex", critic_model="m-c",
        critic_fallback_model=None, idle_timeout=60, max_budget_usd=5.0, v5_parallel_branches=2,
    )
    b_fn, _, _, _ = make_cli_agents(args, "instr", tmp_path / "reap_logs", tmp_path / "reap_state")
    cancel_ev = threading.Event()
    err_box: list[Exception] = []
    res_box: list[Mapping[str, Any]] = []

    def _run_b() -> None:
        try:
            res_box.append(b_fn("sleep", tmp_path, "branch_1", cancel_event=cancel_ev))
        except Exception as exc:
            err_box.append(exc)

    t = threading.Thread(target=_run_b)
    t.start()
    assert started_ev.wait(timeout=5.0)
    time.sleep(0.1)
    assert child_holder["proc"].poll() is None
    t0 = time.monotonic()
    cancel_ev.set()
    t.join(timeout=6.0)
    elapsed = time.monotonic() - t0
    assert not t.is_alive()
    assert child_holder["proc"].poll() is not None
    assert elapsed < 4.5
    assert len(err_box) == 0 and len(res_box) == 1 and res_box[0].get("cancelled") is True

    # Part 3: Delayed-launch cancellation (cancel fires BEFORE subprocess spawns -> watcher keeps reaping until done)
    delayed_holder: dict[str, subprocess.Popen[bytes]] = {}
    entered_ev = threading.Event()
    proceed_ev = threading.Event()

    def delayed_sleeping_cli(
        provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Mapping[str, Any]
    ) -> dict[str, Any]:
        entered_ev.set()
        proceed_ev.wait(timeout=5.0)
        env = {**os.environ, **dict(opts["extra_env"])}
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=str(cwd), env=env, start_new_session=True,
        )
        delayed_holder["proc"] = proc
        rc = proc.wait(timeout=15.0)
        return {"rc": rc, "timed_out": False, "final_text": "", "read_only_mutations": []}

    monkeypatch.setattr(v5_cli, "_run_provider_cli", delayed_sleeping_cli)
    cancel_ev2 = threading.Event()
    err_box2: list[Exception] = []
    res_box2: list[Mapping[str, Any]] = []

    def _run_b2() -> None:
        try:
            res_box2.append(b_fn("sleep2", tmp_path, "branch_2", cancel_event=cancel_ev2))
        except Exception as exc:
            err_box2.append(exc)

    t2 = threading.Thread(target=_run_b2)
    t2.start()
    assert entered_ev.wait(timeout=5.0)
    cancel_ev2.set()
    time.sleep(0.35)  # Exceed old 2-attempt reaping window BEFORE spawning child
    proceed_ev.set()
    t2.join(timeout=8.0)
    assert not t2.is_alive()
    assert delayed_holder["proc"].poll() is not None
    assert len(err_box2) == 0 and len(res_box2) == 1 and res_box2[0].get("cancelled") is True


def test_p01_holdout_ledger_guard_blocks_critic_repair_when_looks_nonzero_or_corrupt(tmp_path: Path) -> None:
    """P0-1: Pre-populated holdout_ledger.json (looks=1, corrupt JSON, or symlink) blocks repair & closure."""
    from v3.host_ledger import check_pre_holdout_repair_allowed

    # Direct helper checks (unopened passes; symlink / corrupt / looks=1 / active reservation fail closed)
    assert check_pre_holdout_repair_allowed(tmp_path / "absent.json") == (True, None)
    sym = tmp_path / "sym_ledger.json"
    tgt = tmp_path / "real.json"
    tgt.write_text('{"holdout_looks": 0}', encoding="utf-8")
    sym.symlink_to(tgt)
    assert check_pre_holdout_repair_allowed(sym) == (False, "holdout_ledger_symlink")

    res_lp = tmp_path / "res_ledger.json"
    res_lp.write_text(json.dumps({"holdout_looks": 0, "status": "unopened", "pending_reservation": "tok"}), encoding="utf-8")
    assert check_pre_holdout_repair_allowed(res_lp)[0] is False

    # Malformed partial ledger lacking required schema fields (e.g. {"looks": 0}) MUST fail closed
    partial_lp = tmp_path / "partial_ledger.json"
    partial_lp.write_text(json.dumps({"looks": 0}), encoding="utf-8")
    assert check_pre_holdout_repair_allowed(partial_lp)[0] is False

    # Unsupported schema_version and non-boolean breach (e.g. null) MUST fail closed
    base_unopened = {
        "schema_version": 2, "status": "unopened", "holdout_looks": 0,
        "first_digest": None, "breach": False, "facts": {}, "events": [],
    }
    bad_sv = tmp_path / "bad_sv_ledger.json"
    bad_sv.write_text(json.dumps({**base_unopened, "schema_version": 99}), encoding="utf-8")
    assert check_pre_holdout_repair_allowed(bad_sv)[0] is False
    bad_br = tmp_path / "bad_breach_ledger.json"
    bad_br.write_text(json.dumps({**base_unopened, "breach": None}), encoding="utf-8")
    assert check_pre_holdout_repair_allowed(bad_br)[0] is False
    ok_lp = tmp_path / "ok_unopened_ledger.json"
    ok_lp.write_text(json.dumps(base_unopened), encoding="utf-8")
    assert check_pre_holdout_repair_allowed(ok_lp) == (True, None)

    # End-to-end workflow check for looks=1, malformed zero-look ledger, and corrupt JSON
    repairable_f = [{
        "finding_id": "M-1", "entity": "model", "check": "bug", "impact": "pivotal_direction",
        "remediation": "model", "affected_claims": ["c_cea"],
        "explanation": "Bug.", "requested_evidence": "Fix.",
    }]
    for case_name, raw_text in (
        ("looks_one", json.dumps({"looks": 1})),
        ("malformed_zero_looks", json.dumps({"looks": 0})),
        ("corrupt_json", "{not valid json"),
    ):
        app_d, st_d, v_d = tmp_path / f"a_{case_name}", tmp_path / f"s_{case_name}", tmp_path / f"v_{case_name}"
        app_d.mkdir()
        st_d.mkdir()
        v_d.mkdir()
        (st_d / "holdout_ledger.json").write_text(raw_text, encoding="utf-8")
        b_tags: list[str] = []
        cl_calls = 0

        def b_fn(p: str, d: Path, tag: str) -> Mapping[str, Any]:
            b_tags.append(tag)
            return {"tag": tag}

        def cl_fn(p: str, d: Path, dg: str) -> Mapping[str, Any]:
            nonlocal cl_calls
            cl_calls += 1
            return {"closures": [], "new_findings": []}

        V5Workflow(
            V5WorkflowConfig(app_d, st_d, v_d, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=1),
            builder_fn=b_fn, critic_fn=lambda p, d, dg: repairable_f, critic_closure_fn=cl_fn,
            stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, "sha256:d1", _make_decision("sha256:d1")),
            holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
                "sha256:d1", False, 1, {"pooled_wape": 0.1}, None, None,
                _make_decision("sha256:d1", review_ledger=c.review_ledger, has_cross_family_review=c.has_cross_family_review),
            ),
        ).run()
        assert b_tags == ["branch_0"], case_name
        assert cl_calls == 0, case_name
        wf_rcpt = json.loads((st_d / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
        assert wf_rcpt["critic_repair"]["attempted"] is False
        assert wf_rcpt["critic_repair"]["skipped_reason"], case_name


def test_p02_transactional_repair_promotion_rollback_and_error_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-2/P2-2/P2-4: Digest mismatch & ledger-write failure roll back model/, output/, stage2a_receipt & review_ledger."""
    from v3 import v5_workflow

    repair_f = [{
        "finding_id": "R-1", "entity": "m", "check": "bug", "impact": "pivotal_direction",
        "remediation": "model", "affected_claims": ["c_cea"],
        "explanation": "Bug.", "requested_evidence": "Fix.",
    }]

    def _run_rollback_case(case: str) -> None:
        app_d, st_d, v_d = tmp_path / f"tx_a_{case}", tmp_path / f"tx_s_{case}", tmp_path / f"tx_v_{case}"
        app_d.mkdir()
        v_d.mkdir()

        def b_fn(p: str, d: Path, tag: str) -> Mapping[str, Any]:
            (d / "model").mkdir(exist_ok=True)
            (d / "output").mkdir(exist_ok=True)
            ver = "v2_repaired" if "critic_repair" in tag else "v1_orig"
            (d / "model" / "interface.py").write_text(f'VER = "{ver}"\n', encoding="utf-8")
            (d / "output" / "marker.txt").write_text(f"{ver}\n", encoding="utf-8")
            return {"ver": ver}

        def s2_eval(d: Path, c: Any, *, policy: Any = None) -> StubStage2aReceipt:
            txt = (d / "model" / "interface.py").read_text(encoding="utf-8")
            dg = "sha256:v2_rep" if "v2_repaired" in txt else "sha256:v1_orig"
            return StubStage2aReceipt(True, dg, _make_decision(dg))

        def cl_fn(p: str, d: Path, dg: str) -> Mapping[str, Any]:
            return {
                "closures": [{"finding_id": "R-1", "resolution": "resolved", "evidence_note": "ok"}],
                "new_findings": [],
            }

        seen_ho_state: dict[str, Any] = {}

        def ho_eval(d: Path, v: Path, lp: Path, c: Any, *, policy: Any = None) -> StubHostEvalReceipt:
            seen_ho_state["iface"] = (d / "model" / "interface.py").read_text(encoding="utf-8")
            seen_ho_state["marker"] = (d / "output" / "marker.txt").read_text(encoding="utf-8")
            seen_ho_state["s2a_disk"] = json.loads((st_d / "stage2a_receipt.json").read_text(encoding="utf-8"))
            seen_ho_state["ledger_disk"] = json.loads((st_d / "review_ledger.json").read_text(encoding="utf-8"))
            dec = _make_decision("sha256:v1_orig", review_ledger=c.review_ledger, has_cross_family_review=c.has_cross_family_review)
            return StubHostEvalReceipt("sha256:v1_orig", False, 1, {"pooled_wape": 0.1}, None, None, dec)

        wf = V5Workflow(
            V5WorkflowConfig(app_d, st_d, v_d, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=1),
            builder_fn=b_fn, critic_fn=lambda p, d, dg: repair_f, critic_closure_fn=cl_fn,
            stage2a_evaluator=s2_eval, holdout_evaluator=ho_eval,
        )
        if case == "digest_mismatch":
            orig_pv = wf._promote_and_verify

            def fail_after_promote(src_dir: Path, expected_digest: str) -> None:
                orig_pv(src_dir, expected_digest)
                raise SchemaError("Promoted bundle digest mismatch simulated")

            monkeypatch.setattr(wf, "_promote_and_verify", fail_after_promote)
        else:
            orig_wj = v5_workflow._write_json

            def fail_on_ledger_write(path: Path, payload: Mapping[str, Any]) -> Path:
                if path == st_d / "review_ledger.json" and payload.get("closures"):
                    raise OSError("Simulated disk full on review_ledger.json")
                return orig_wj(path, payload)

            monkeypatch.setattr(v5_workflow, "_write_json", fail_on_ledger_write)

        res = wf.run()
        assert res.decision.verdict == StudyVerdict.WITHHELD
        assert 'VER = "v1_orig"' in seen_ho_state["iface"]
        assert seen_ho_state["marker"].strip() == "v1_orig"
        assert seen_ho_state["s2a_disk"]["committed_digest"] == "sha256:v1_orig"
        assert seen_ho_state["ledger_disk"]["closures"] == []
        wf_rcpt = json.loads((st_d / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
        assert wf_rcpt["critic_repair"]["promoted"] is False
        assert wf_rcpt["critic_repair"]["rounds"][0]["reason"].startswith("promotion_rollback:")
        assert not (st_d / ".repair_tx_1_bak").exists()

    _run_rollback_case("digest_mismatch")
    _run_rollback_case("ledger_write_fail")

    # Verify rollback failure preserves the recovery snapshot (.repair_tx_1_bak) intact instead of deleting it
    app_f, st_f, v_f = tmp_path / "f_a", tmp_path / "f_s", tmp_path / "f_v"
    app_f.mkdir()
    v_f.mkdir()
    (app_f / "model").mkdir()
    (app_f / "model" / "interface.py").write_text('VER = "v1_safe"\n', encoding="utf-8")
    wf_f = V5Workflow(
        V5WorkflowConfig(app_f, st_f, v_f, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=1),
        builder_fn=lambda p, d, t: {}, critic_fn=lambda p, d, dg: repair_f,
        critic_closure_fn=lambda p, d, dg: {
            "closures": [{"finding_id": "R-1", "resolution": "resolved", "evidence_note": "ok"}],
            "new_findings": [],
        },
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(
            True, "sha256:v2" if "critic_repair" in str(d) else "sha256:v1",
            _make_decision("sha256:v2" if "critic_repair" in str(d) else "sha256:v1"),
        ),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
            "sha256:v1", False, 1, {}, None, None, _make_decision("sha256:v1", review_ledger=c.review_ledger)
        ),
    )
    monkeypatch.setattr(wf_f, "_promote_and_verify", lambda src, dg: (_ for _ in ()).throw(SchemaError("promote boom")))
    monkeypatch.setattr(v5_workflow, "restore_repair_tx", lambda a, s, b: (_ for _ in ()).throw(OSError("restore boom")))
    with pytest.raises(OSError, match="restore boom"):
        wf_f.run()
    assert (st_f / ".repair_tx_1_bak" / "model" / "interface.py").is_file()
    assert 'VER = "v1_safe"' in (st_f / ".repair_tx_1_bak" / "model" / "interface.py").read_text(encoding="utf-8")

    # Verify successful repair followed by INVALID holdout preserves repaired stage2a_receipt & critic_repair metadata
    from v3.decide import StudyDecision
    from v3.error_codes import CheckState, Violation

    app_i, st_i, v_i = tmp_path / "inv_a", tmp_path / "inv_s", tmp_path / "inv_v"
    app_i.mkdir()
    v_i.mkdir()
    inv_res = V5Workflow(
        V5WorkflowConfig(app_i, st_i, v_i, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=1),
        builder_fn=lambda p, d, t: {}, critic_fn=lambda p, d, dg: repair_f,
        critic_closure_fn=lambda p, d, dg: {
            "closures": [{"finding_id": "R-1", "resolution": "resolved", "evidence_note": "ok"}],
            "new_findings": [],
        },
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(
            True, "sha256:v2_rep" if "critic_repair" in str(d) else "sha256:v1_orig",
            _make_decision("sha256:v2_rep" if "critic_repair" in str(d) else "sha256:v1_orig"),
        ),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
            "sha256:v2_rep", True, 1, {}, None, None,
            StudyDecision(
                StudyVerdict.INVALID, False, {"c_epi": ClaimTier.WITHHELD, "c_cea": ClaimTier.WITHHELD},
                {}, (Violation(FailureCode.HOLDOUT_EXPOSURE_BREACH, CheckState.FAIL, "holdout", detail="breach"),), (), (),
            ),
        ),
    ).run()
    assert inv_res.final_state == WorkflowState.BLOCKED
    assert inv_res.stage2a_receipt.committed_digest == "sha256:v2_rep"
    inv_rcpt = json.loads((st_i / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert inv_rcpt["stage2a_receipt"]["committed_digest"] == "sha256:v2_rep"
    assert inv_rcpt["critic_repair"]["promoted"] is True

    # Verify raw multiline/long closure error is sanitized
    app_e, st_e, v_e = tmp_path / "e_a", tmp_path / "e_s", tmp_path / "e_v"
    app_e.mkdir()
    v_e.mkdir()
    V5Workflow(
        V5WorkflowConfig(app_e, st_e, v_e, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=1),
        builder_fn=lambda p, d, t: {}, critic_fn=lambda p, d, dg: repair_f,
        critic_closure_fn=lambda p, d, dg: (_ for _ in ()).throw(RuntimeError("line1\nline2\n" + "x" * 300)),
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(
            True, "sha256:v2" if "critic_repair" in str(d) else "sha256:v1", _make_decision("sha256:v2" if "critic_repair" in str(d) else "sha256:v1")
        ),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt("sha256:v1", False, 1, {}, None, None, _make_decision("sha256:v1", review_ledger=c.review_ledger)),
    ).run()
    reason = json.loads((st_e / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["critic_repair"]["rounds"][0]["reason"]
    assert "\n" not in reason and len(reason) < 260


def test_p03_fail_closed_deep_abc_smc_replication_provenance(tmp_path: Path) -> None:
    """P0-3: Deep multi-row abc_smc fails closed when provenance missing or contradictory; passes when valid."""
    pol = PolicyThresholds()
    rng = np.random.default_rng(123)
    man = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "abc.npz", inference_kind="abc_smc"),), (),
        EngineSpec("stochastic_abm", "fixed_dt", probe_replicates=2),
        parameters=(ParameterSpec("theta", "calibrated", -5.0, 5.0),),
    )
    h_spec = man.active_hypotheses[0]

    # (a) Absent independent_runs AND absent replicate_id on deep multi-row -> FAILS!
    p_missing = tmp_path / "abc_missing_prov.npz"
    np.savez(p_missing, theta=rng.normal(size=(2, 200)), log_weight=np.zeros((2, 200)))
    v_miss = audit_posterior_artifact(p_missing, spec=h_spec, manifest=man, policy=pol, is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL and "missing replication provenance" in v.detail for v in v_miss)

    # (b) Contradictory independent_runs=1 with 2-value replicate_id -> FAILS!
    p_contra1 = tmp_path / "abc_contra1.npz"
    np.savez(
        p_contra1, theta=rng.normal(size=(2, 200)), log_weight=np.zeros((2, 200)),
        independent_runs=np.array(1), replicate_id=np.array([0, 1]),
    )
    v_c1 = audit_posterior_artifact(p_contra1, spec=h_spec, manifest=man, policy=pol, is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in v_c1)

    # (b2) Contradictory independent_runs=2 with 1-value replicate_id -> FAILS!
    p_contra2 = tmp_path / "abc_contra2.npz"
    np.savez(
        p_contra2, theta=rng.normal(size=(2, 200)), log_weight=np.zeros((2, 200)),
        independent_runs=np.array(2), replicate_id=np.array([0, 0]),
    )
    v_c2 = audit_posterior_artifact(p_contra2, spec=h_spec, manifest=man, policy=pol, is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in v_c2)

    # (b3) Contradictory independent_runs=3 with 2-value replicate_id=[0, 1] -> FAILS!
    p_contra3 = tmp_path / "abc_contra3.npz"
    np.savez(
        p_contra3, theta=rng.normal(0.0, 0.5, (2, 200)), log_weight=np.zeros((2, 200)),
        independent_runs=np.array(3), replicate_id=np.array([0, 1]),
    )
    v_c3 = audit_posterior_artifact(p_contra3, spec=h_spec, manifest=man, policy=pol, is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL and "contradictory" in v.detail for v in v_c3)

    # (b4) Count-only independent_runs=3 on 2 rows without replicate_id -> FAILS row count check!
    p_row_mis = tmp_path / "abc_row_mismatch.npz"
    np.savez(
        p_row_mis, theta=rng.normal(0.0, 0.5, (2, 200)), log_weight=np.zeros((2, 200)),
        independent_runs=np.array(3),
    )
    v_rm = audit_posterior_artifact(p_row_mis, spec=h_spec, manifest=man, policy=pol, is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL and "row count" in v.detail for v in v_rm)

    # (b5) Count-only independent_runs=2 on 2 shifted non-converged rows without replicate_id -> FAILS R-hat!
    shifted = np.vstack([rng.normal(-2.0, 0.2, 200), rng.normal(2.0, 0.2, 200)])
    p_shift = tmp_path / "abc_shifted_count_only.npz"
    np.savez(p_shift, theta=shifted, log_weight=np.zeros((2, 200)), independent_runs=np.array(2))
    v_sh = audit_posterior_artifact(p_shift, spec=h_spec, manifest=man, policy=pol, is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL and "R-hat" in v.detail for v in v_sh)

    # (c) Valid replicate_id with 2 converged replicates -> PASSES!
    p_valid = tmp_path / "abc_valid_rep.npz"
    np.savez(p_valid, theta=rng.normal(0.0, 0.5, (2, 200)), log_weight=np.zeros((2, 200)), replicate_id=np.array([0, 1]))
    assert audit_posterior_artifact(p_valid, spec=h_spec, manifest=man, policy=pol, is_deep=True) == []


def test_p0c_lexicographic_rank_key_and_verified_fold_provenance(tmp_path: Path) -> None:
    """P0-C #1 & P1-4: OOS rolling and tight R-hat outrank lower WAPE; duplicate fold & bad fold_key rejected."""
    from v3.v5_workflow import _compute_rank_key

    # 1. OOS rolling (WAPE=0.25) beats non-OOS rolling (WAPE=0.10)
    r_oos = StubStage2aReceipt(
        True, "sha256:oos", _make_decision("sha256:oos"),
        posterior_summary={"max_rhat": 1.01, "rhat_nonfinite": False},
        rolling_report={"pooled_wape": 0.25, "independent_out_of_sample": True},
    )
    r_retro = StubStage2aReceipt(
        True, "sha256:retro", _make_decision("sha256:retro"),
        posterior_summary={"max_rhat": 1.01, "rhat_nonfinite": False},
        rolling_report={"pooled_wape": 0.10, "independent_out_of_sample": False},
    )
    assert _compute_rank_key(r_oos) < _compute_rank_key(r_retro)
    assert len(_compute_rank_key(r_oos)) == 6

    # 2. Tight R-hat (1.01, WAPE=0.25) beats missing R-hat (None, WAPE=0.05) AND loose R-hat (1.12, WAPE=0.10)
    r_tight = StubStage2aReceipt(
        True, "sha256:tight", _make_decision("sha256:tight"),
        posterior_summary={"max_rhat": 1.01, "rhat_nonfinite": False},
        rolling_report={"pooled_wape": 0.25, "independent_out_of_sample": True},
    )
    r_missing = StubStage2aReceipt(
        True, "sha256:missing", _make_decision("sha256:missing"),
        posterior_summary={"max_rhat": None, "rhat_nonfinite": False},
        rolling_report={"pooled_wape": 0.05, "independent_out_of_sample": True},
    )
    r_loose = StubStage2aReceipt(
        True, "sha256:loose", _make_decision("sha256:loose"),
        posterior_summary={"max_rhat": 1.12, "rhat_nonfinite": False},
        rolling_report={"pooled_wape": 0.10, "independent_out_of_sample": True},
    )
    assert _compute_rank_key(r_tight) < _compute_rank_key(r_missing) < _compute_rank_key(r_loose)
    # Diagnostic error / missing file marks rhat_nonfinite=True (fails closed, never silently rank 0/1)
    from v3.posterior_audit import audit_posterior_with_stats

    miss_val, miss_nf = audit_posterior_with_stats(
        tmp_path / "does_not_exist.npz",
        spec=HypothesisRef("H1", 1.0, "does_not_exist.npz", inference_kind="mcmc"),
        manifest=ManifestV2(
            SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "does_not_exist.npz", inference_kind="mcmc"),), (),
            EngineSpec("deterministic_ode", "fixed_dt"), parameters=(ParameterSpec("a", "calibrated", 0.0, 1.0),),
        ),
        policy=PolicyThresholds(),
    )[1][:2]
    assert miss_val is None and miss_nf is True

    # 3. Duplicate fold posterior (copied full posterior) flagged unverified_duplicate_fold & fails if required
    app_d = tmp_path / "dup_fold_app"
    obs_train, obs_rolling, _ = _build_valid_bundle(app_d)
    man_p = app_d / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"fold_1": "output/posterior_H1.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")

    s2a_dup_opt = evaluate_stage2a_bundle(
        app_d,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key="fold_1", require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_dup_opt.rolling_report["rolling_mode"] == "unverified_duplicate_fold"
    assert s2a_dup_opt.rolling_report["independent_out_of_sample"] is False
    assert s2a_dup_opt.rolling_report["fold_identical_to_full"] is True

    s2a_dup_req = evaluate_stage2a_bundle(
        app_d,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key="fold_1", require_fold_posterior=True, timeout_s=60,
        ),
    )
    assert s2a_dup_req.decision.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT and "identical" in v.detail for v in s2a_dup_req.violations)

    # 4. Non-string / blank fold_key rejected by load_v5_study_bundle
    for bad_fk in (123, True, "   ", ""):
        sp = tmp_path / f"bad_fk_{type(bad_fk).__name__}_{len(str(bad_fk))}.yaml"
        sp.write_text(yaml.safe_dump({"origin": 4, "horizon": 3, "fold_key": bad_fk}), encoding="utf-8")
        with pytest.raises(SchemaError, match="fold_key"):
            load_v5_study_bundle(sp)

    # 5. Mixed multi-hypothesis ensemble where H1 reuses full posterior and H2 has genuine fold -> flagged identical!
    from v3.host_ledger import draws_identical

    ens_full = pd.DataFrame({"hypothesis_id": ["H1", "H1", "H2", "H2"], "a": [1.0, 2.0, 3.0, 4.0]})
    ens_mixed = pd.DataFrame({"hypothesis_id": ["H1", "H1", "H2", "H2"], "a": [1.0, 2.0, 9.0, 10.0]})
    ens_both_new = pd.DataFrame({"hypothesis_id": ["H1", "H1", "H2", "H2"], "a": [1.5, 2.5, 9.0, 10.0]})
    assert draws_identical(ens_full, ens_mixed) is True
    assert draws_identical(ens_full, ens_both_new) is False


def test_p0c_brief_direct_render_malformed_tokens_and_symlink_blocks_workflow(tmp_path: Path) -> None:
    """P0-C #3 / P1-2 / P1-3: Clean brief renders in place + archives template; malformed/unmatched/symlink -> BLOCKED."""
    def _run_pub(case: str, pub_fn: Any) -> tuple[Any, Path, Path]:
        app_d, st_d, v_d = tmp_path / f"b_a_{case}", tmp_path / f"b_s_{case}", tmp_path / f"b_v_{case}"
        app_d.mkdir()
        v_d.mkdir()
        res = V5Workflow(
            V5WorkflowConfig(app_d, st_d, v_d, StubStage2aConfig(), StubHoldoutConfig(), max_critic_repair_rounds=0),
            builder_fn=lambda p, d, t: {}, critic_fn=lambda p, d, dg: [], publisher_fn=pub_fn,
            stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, "sha256:b1", _make_decision("sha256:b1")),
            holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
                "sha256:b1", False, 1, {"pooled_wape": 0.125}, None, None,
                _make_decision("sha256:b1", review_ledger=c.review_ledger, has_cross_family_review=c.has_cross_family_review),
            ),
        ).run()
        return res, app_d, st_d

    # 1. Clean tokens -> publication_brief.template.md archived, publication_brief.md rendered in place, PUBLISHED!
    def pub_clean(p: str, d: Path) -> Mapping[str, Any]:
        (d / "output" / "publication_brief.md").write_text(
            "Verdict={{R:decision:verdict}} WAPE={{R:holdout_wape}}.\n", encoding="utf-8"
        )
        return {"ok": True}

    r_ok, app_ok, st_ok = _run_pub("clean", pub_clean)
    assert r_ok.final_state == WorkflowState.PUBLISHED
    assert (app_ok / "output" / "publication_brief.template.md").read_text(encoding="utf-8") == "Verdict={{R:decision:verdict}} WAPE={{R:holdout_wape}}.\n"
    assert (app_ok / "output" / "publication_brief.md").read_text(encoding="utf-8") == "Verdict=CERTIFIED WAPE=0.125.\n"
    assert (app_ok / "output" / "publication_brief_rendered.md").read_text(encoding="utf-8") == "Verdict=CERTIFIED WAPE=0.125.\n"
    br_ok = json.loads((st_ok / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["brief_render"]
    assert br_ok["primary_replaced"] is True and br_ok["render_ok"] is True and br_ok["malformed_tokens"] == []

    # 1b. Re-rendering with updated host_numbers.json preserves template and updates rendered numbers!
    nums_p = app_ok / "output" / "host_numbers.json"
    nums_doc = json.loads(nums_p.read_text(encoding="utf-8"))
    nums_doc["R:holdout_wape"] = 0.0625
    nums_p.write_text(json.dumps(nums_doc), encoding="utf-8")
    br_ok2 = render_publication_brief(app_ok / "output" / "publication_brief.md", nums_p, replace_primary=True)
    assert br_ok2["render_ok"] is True and br_ok2["n_replaced"] == 2 and br_ok2["primary_replaced"] is True
    assert (app_ok / "output" / "publication_brief.template.md").read_text(encoding="utf-8") == "Verdict={{R:decision:verdict}} WAPE={{R:holdout_wape}}.\n"
    assert (app_ok / "output" / "publication_brief.md").read_text(encoding="utf-8") == "Verdict=CERTIFIED WAPE=0.0625.\n"

    # 1c. Newly authored token-free primary brief MUST NOT be silently overwritten by older archived template!
    fresh_prose = "Fresh publisher summary without reference tokens.\n"
    (app_ok / "output" / "publication_brief.md").write_text(fresh_prose, encoding="utf-8")
    br_ok3 = render_publication_brief(app_ok / "output" / "publication_brief.md", nums_p, replace_primary=True)
    assert br_ok3["render_ok"] is True and br_ok3["n_replaced"] == 0
    assert (app_ok / "output" / "publication_brief.md").read_text(encoding="utf-8") == fresh_prose

    # 2. Malformed token (trailing whitespace) -> caught in malformed_tokens AND workflow ends BLOCKED!
    def pub_malf(p: str, d: Path) -> Mapping[str, Any]:
        (d / "output" / "publication_brief.md").write_text(
            "Verdict={{R:decision:verdict}} Bad={{R:claim:c_epi:tier }}.\n", encoding="utf-8"
        )
        return {"ok": True}

    r_mf, app_mf, st_mf = _run_pub("malformed", pub_malf)
    assert r_mf.final_state == WorkflowState.BLOCKED
    assert json.loads((app_mf / "output" / "host_decision.json").read_text(encoding="utf-8"))["final_state"] == "BLOCKED"
    br_mf = json.loads((st_mf / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["brief_render"]
    assert br_mf["primary_replaced"] is False and br_mf["render_ok"] is False
    assert "{{R:claim:c_epi:tier }}" in br_mf["malformed_tokens"]
    assert "{{R:claim:c_epi:tier }}" in (app_mf / "output" / "publication_brief.md").read_text(encoding="utf-8")

    # 3. Symlink publication_brief.md -> refused AND workflow ends BLOCKED!
    def pub_sym(p: str, d: Path) -> Mapping[str, Any]:
        tgt = d / "output" / "target.md"
        tgt.write_text("Verdict={{R:decision:verdict}}\n", encoding="utf-8")
        (d / "output" / "publication_brief.md").symlink_to(tgt)
        return {"ok": True}

    r_sy, app_sy, st_sy = _run_pub("symlink", pub_sym)
    assert r_sy.final_state == WorkflowState.BLOCKED
    assert json.loads((app_sy / "output" / "host_decision.json").read_text(encoding="utf-8"))["final_state"] == "BLOCKED"
    assert json.loads((st_sy / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["brief_render"]["error"] == "refused symlink"


def test_p2_templates_byte_size_and_polish_invariants() -> None:
    """P2-1 & Opus P2-5/6/7/9: v5_templates.py <= 5000 B, defensive caps, family norm, multi-target per_stratum, min_abc cap."""
    from v3.decide import _apply_claim_downgrades
    from v3.prompts import v5_templates

    tpl_bytes = (REPO_ROOT / "v3" / "prompts" / "v5_templates.py").read_bytes()
    assert len(tpl_bytes) <= 5000, f"v5_templates.py is {len(tpl_bytes)} bytes > 5000"
    assert "gate post-origin shocks by `origin`" in v5_templates.V5_STAGE2A_BUILD_PROMPT

    # P2-5: _apply_claim_downgrades defends against unknown claim_tier_caps key
    ev = ExperimentEvidence(("c1",), (), "sha256:d", claim_tier_caps={"unknown_c": ClaimTier.WITHHELD})
    with pytest.raises(SchemaError, match="Unknown claim_tier_caps target"):
        _apply_claim_downgrades({"c1": ClaimTier.CERTIFIED}, ev, (), ())

    # P2-6: reviewer_family whitespace normalized & case-insensitive match while rejecting " Builder "
    rf = ReviewFinding("F1", "c", "  OpenAI ", "sha256:d", "e", "chk", "minor", (), "x", "")
    ce = ClosureEvent("F1", "c", " openai  ", "sha256:d", "resolved", "done")
    assert rf.reviewer_family == "OpenAI" and ce.reviewer_family == "openai"
    assert ReviewLedger(findings=(rf,), closures=(ce,)).open_findings("sha256:d") == ()
    with pytest.raises(SchemaError, match="builder"):
        ClosureEvent("F1", "c", " Builder ", "sha256:d", "resolved", "spoof")

    # P2-7: multi-target per_stratum n_rows matches coverage_95/mean_crps denominator
    rows_p = [
        {"period": p, "stratum": "S1", "draw_id": d, "y1": 10.0, "y2": 20.0}
        for p in (1, 2) for d in (0, 1)
    ]
    obs_m = pd.DataFrame({"period": [1, 2], "stratum": ["S1", "S1"], "y1": [10.0, 10.0], "y2": [20.0, 20.0]})
    rep_m = score_predictions(pd.DataFrame(rows_p), obs_m, split="holdout", target_cols=["y1", "y2"], policy=PolicyThresholds())
    assert rep_m.per_stratum["S1"]["n_rows"] == 4

    # P2-9: upper bound on min_abc_accepted
    assert parse_policy_thresholds({"min_abc_accepted": 1_000_000}).min_abc_accepted == 1_000_000
    with pytest.raises(SchemaError, match="upper bound"):
        parse_policy_thresholds({"min_abc_accepted": 1_000_001})


# ---------------------------------------------------------------------------
# 10. v5.0.3 Live-Sweep Fixes: Auto-Rolling Fold, Deadline Prompt, Timeout Salvage, Closure Rule
# ---------------------------------------------------------------------------


def test_v503_auto_detect_rolling_fold_and_duplicate_guard(tmp_path: Path) -> None:
    """When fold_key=None, audited distinct fold_posteriors['rolling'] is auto-used; duplicate fold gets zero OOS credit."""
    # 1. Distinct audited 'rolling' fold with fold_key=None -> auto-used as genuine OOS rolling!
    app_ok = tmp_path / "auto_roll_ok"
    obs_train, obs_rolling, _ = _build_valid_bundle(app_ok)
    full_npz = dict(np.load(app_ok / "output" / "posterior_H1.npz"))
    rng = np.random.default_rng(77)
    roll_npz = {
        k: (np.clip(v + rng.normal(0.0, 0.02, v.shape), 0.55, 1.45) if k == "rate" else v)
        for k, v in full_npz.items()
    }
    np.savez(app_ok / "output" / "posterior_H1_rolling.npz", **roll_npz)
    man_p = app_ok / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_rolling.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")

    s2a_auto = evaluate_stage2a_bundle(
        app_ok,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_auto.decision.stage2a_unlock_allowed is True
    assert s2a_auto.rolling_report["fold_key"] == "rolling"
    assert s2a_auto.rolling_report["rolling_mode"] == "out_of_sample"
    assert s2a_auto.rolling_report["independent_out_of_sample"] is True

    # 2. Copied duplicate 'rolling' fold with fold_key=None -> detected as unverified_duplicate_fold, never OOS!
    app_dup = tmp_path / "auto_roll_dup"
    obs_train_d, obs_rolling_d, _ = _build_valid_bundle(app_dup)
    man_pd = app_dup / "output" / "manifest.yaml"
    man_dd = yaml.safe_load(man_pd.read_text(encoding="utf-8"))
    man_dd["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1.npz"}
    man_pd.write_text(yaml.safe_dump(man_dd, sort_keys=False), encoding="utf-8")

    s2a_dup = evaluate_stage2a_bundle(
        app_dup,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train_d, obs_rolling_df=obs_rolling_d, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_dup.rolling_report["rolling_mode"] == "unverified_duplicate_fold"
    assert s2a_dup.rolling_report["independent_out_of_sample"] is False
    assert s2a_dup.rolling_report["fold_identical_to_full"] is True

    # 3. No 'rolling' fold declared and fold_key=None -> retrospective_replay
    app_none = tmp_path / "auto_roll_none"
    obs_train_n, obs_rolling_n, _ = _build_valid_bundle(app_none)
    s2a_none = evaluate_stage2a_bundle(
        app_none,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train_n, obs_rolling_df=obs_rolling_n, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_none.rolling_report["rolling_mode"] == "retrospective_replay"
    assert s2a_none.rolling_report["independent_out_of_sample"] is False

    # 4. Codex P1-1: Reordered/chain-swapped/shuffled duplicate 'rolling' fold caught before subsampling!
    app_shuf = tmp_path / "auto_roll_shuf"
    obs_train_s, obs_rolling_s, _ = _build_valid_bundle(app_shuf)
    full_s = dict(np.load(app_shuf / "output" / "posterior_H1.npz"))
    shuf_s = {k: (v[::-1, ::-1].copy() if k == "rate" else v) for k, v in full_s.items()}
    np.savez(app_shuf / "output" / "posterior_H1_shuf.npz", **shuf_s)
    man_ps = app_shuf / "output" / "manifest.yaml"
    man_ds = yaml.safe_load(man_ps.read_text(encoding="utf-8"))
    man_ds["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_shuf.npz"}
    man_ps.write_text(yaml.safe_dump(man_ds, sort_keys=False), encoding="utf-8")

    s2a_shuf_auto = evaluate_stage2a_bundle(
        app_shuf,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train_s, obs_rolling_df=obs_rolling_s, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_shuf_auto.rolling_report["rolling_mode"] == "unverified_duplicate_fold"
    assert s2a_shuf_auto.rolling_report["independent_out_of_sample"] is False
    assert s2a_shuf_auto.rolling_report["fold_identical_to_full"] is True

    s2a_shuf_req = evaluate_stage2a_bundle(
        app_shuf,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train_s, obs_rolling_df=obs_rolling_s, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key="rolling", require_fold_posterior=True, timeout_s=60,
        ),
    )
    assert s2a_shuf_req.decision.stage2a_unlock_allowed is False

    # 5. Reordered duplicate rows in a mixed multi-hypothesis ensemble caught by draws_identical!
    from v3.host_ledger import draws_identical

    ens_a = pd.DataFrame({"hypothesis_id": ["H1", "H1", "H2", "H2"], "a": [1.0, 2.0, 3.0, 4.0]})
    ens_b_shuf = pd.DataFrame({"hypothesis_id": ["H1", "H1", "H2", "H2"], "a": [2.0, 1.0, 9.0, 10.0]})
    assert draws_identical(ens_a, ens_b_shuf) is True


def test_v503_deadline_prompt_and_timeout_salvage(tmp_path: Path) -> None:
    """Build prompt injects wall-clock deadline; timed-out branch with valid on-disk bundle is salvaged fail-closed."""
    from v3.host_brief import compose_build_prompt

    p_dl = compose_build_prompt(tmp_path, "branch_0", 5400.0)
    assert "90 min" in p_dl and "5400s" in p_dl
    p_no = compose_build_prompt(tmp_path, "branch_0", None)
    assert "Wall-clock deadline" not in p_no

    # 1. All branches time out, branch_1 already wrote model/interface.py + output/manifest.yaml -> salvaged & PUBLISHED!
    stall_ev = threading.Event()
    prompts_seen: list[str] = []

    def builder_salvage(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        prompts_seen.append(prompt)
        if tag == "branch_1":
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "salvaged"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        if cancel_event is not None:
            cancel_event.wait(timeout=5.0)
            return {"tag": tag, "reap_quiesced": True}
        else:
            stall_ev.wait(timeout=5.0)
        return {"tag": tag}

    def s2a_eval_ok(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        dg = f"sha256:{work_dir.name}"
        return StubStage2aReceipt(True, dg, _make_decision(dg), rolling_report={"pooled_wape": 0.11})

    def ho_eval_ok(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        dg = getattr(cfg, "expected_digest", None) or "sha256:branch_1"
        dec = _make_decision(dg, review_ledger=cfg.review_ledger, has_cross_family_review=cfg.has_cross_family_review)
        return StubHostEvalReceipt(dg, False, 1, {"pooled_wape": 0.12}, None, None, dec)

    app_s, st_s, v_s = tmp_path / "salv_app", tmp_path / "salv_st", tmp_path / "salv_v"
    app_s.mkdir()
    v_s.mkdir()
    try:
        res_s = V5Workflow(
            V5WorkflowConfig(
                app_s, st_s, v_s, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.18,
            ),
            builder_fn=builder_salvage, critic_fn=lambda p, d, dg: [],
            stage2a_evaluator=s2a_eval_ok, holdout_evaluator=ho_eval_ok,
        ).run()
    finally:
        stall_ev.set()

    assert res_s.final_state == WorkflowState.PUBLISHED
    assert res_s.winning_branch == "branch_1"
    assert any("Wall-clock deadline:" in p for p in prompts_seen)
    wf_r = json.loads((st_s / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    by_b = {row["branch_id"]: row for row in wf_r["branch_candidates"]}
    assert by_b["branch_1"]["status"] == "salvaged_after_timeout"
    assert by_b["branch_1"]["unlock_allowed"] is True
    assert by_b["branch_0"]["status"] == "timed_out"

    # 2. branch_0 finishes with unlock_allowed=False while branch_1 times out with valid bundle -> branch_1 salvaged!
    def builder_mixed(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        (work_dir / "model" / "interface.py").write_text(f'TAG = "{tag}"\n', encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        if tag == "branch_1" and cancel_event is not None:
            cancel_event.wait(timeout=5.0)
            return {"tag": tag, "reap_quiesced": True}
        return {"tag": tag}

    def s2a_eval_mixed(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        dg = f"sha256:{work_dir.name}"
        if work_dir.name == "branch_0":
            v_fail = Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, "H1")
            return StubStage2aReceipt(False, dg, _make_decision(dg, violations=(v_fail,)))
        return StubStage2aReceipt(True, dg, _make_decision(dg), rolling_report={"pooled_wape": 0.13})

    app_m, st_m, v_m = tmp_path / "mix_app", tmp_path / "mix_st", tmp_path / "mix_v"
    app_m.mkdir()
    v_m.mkdir()
    res_m = V5Workflow(
        V5WorkflowConfig(
            app_m, st_m, v_m, StubStage2aConfig(), StubHoldoutConfig(),
            max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.18,
        ),
        builder_fn=builder_mixed, critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_eval_mixed, holdout_evaluator=ho_eval_ok,
    ).run()
    assert res_m.final_state == WorkflowState.PUBLISHED
    assert res_m.winning_branch == "branch_1"

    # 3. Timed-out branch with files on disk that FAIL Stage-2a -> stays BLOCKED with zero holdout looks!
    ho_called = False

    def fail_ho(*args: Any, **kwargs: Any) -> Any:
        nonlocal ho_called
        ho_called = True
        raise AssertionError("Holdout must not run on failing salvaged bundle")

    def s2a_eval_fail(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        dg = f"sha256:{work_dir.name}"
        v_fail = Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, "H1")
        return StubStage2aReceipt(False, dg, _make_decision(dg, violations=(v_fail,)))

    app_f, st_f, v_f = tmp_path / "fail_app", tmp_path / "fail_st", tmp_path / "fail_v"
    app_f.mkdir()
    v_f.mkdir()
    res_f = V5Workflow(
        V5WorkflowConfig(
            app_f, st_f, v_f, StubStage2aConfig(), StubHoldoutConfig(),
            max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.15,
        ),
        builder_fn=builder_salvage, critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_eval_fail, holdout_evaluator=fail_ho,
    ).run()
    assert res_f.final_state == WorkflowState.BLOCKED
    assert ho_called is False

    # 4. Codex P1-2a: Builder that remains active beyond cancellation grace period -> NEVER salvaged!
    hang_ev = threading.Event()

    def builder_unresponsive(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag == "branch_1":
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "still_running"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        hang_ev.wait(timeout=5.0)
        return {"tag": tag}

    app_u, st_u, v_u = tmp_path / "unresp_app", tmp_path / "unresp_st", tmp_path / "unresp_v"
    app_u.mkdir()
    v_u.mkdir()
    try:
        res_u = V5Workflow(
            V5WorkflowConfig(
                app_u, st_u, v_u, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.15,
            ),
            builder_fn=builder_unresponsive, critic_fn=lambda p, d, dg: [],
            stage2a_evaluator=s2a_eval_ok, holdout_evaluator=fail_ho,
        ).run()
    finally:
        hang_ev.set()
    assert res_u.final_state == WorkflowState.BLOCKED
    assert ho_called is False

    # 5. Codex P1-2b: Confirmed-terminated branch with symlink inside model/ -> refused by salvage snapshot!
    def builder_symlink(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag == "branch_1":
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "sym"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
            ext_f = tmp_path / "ext_secret.txt"
            ext_f.write_text("secret", encoding="utf-8")
            (work_dir / "model" / "leak.txt").symlink_to(ext_f)
        if cancel_event is not None:
            cancel_event.wait(timeout=5.0)
            return {"tag": tag, "reap_quiesced": True}
        return {"tag": tag}

    app_sy, st_sy, v_sy = tmp_path / "sym_app", tmp_path / "sym_st", tmp_path / "sym_v"
    app_sy.mkdir()
    v_sy.mkdir()
    res_sy = V5Workflow(
        V5WorkflowConfig(
            app_sy, st_sy, v_sy, StubStage2aConfig(), StubHoldoutConfig(),
            max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.15,
        ),
        builder_fn=builder_symlink, critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_eval_ok, holdout_evaluator=fail_ho,
    ).run()
    assert res_sy.final_state == WorkflowState.BLOCKED
    assert ho_called is False

    # 6. Codex R2 P1: External symlink outside model/ and output/ is NEVER copied into salvage snapshot!
    def builder_outside_symlink(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag == "branch_1":
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "clean_sub"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
            ext_f = tmp_path / "ext_outside_secret.txt"
            ext_f.write_text("top_secret", encoding="utf-8")
            (work_dir / "outside_leak.txt").symlink_to(ext_f)
        if cancel_event is not None:
            cancel_event.wait(timeout=5.0)
            return {"tag": tag, "reap_quiesced": True}
        return {"tag": tag}

    app_os, st_os, v_os = tmp_path / "osym_app", tmp_path / "osym_st", tmp_path / "osym_v"
    app_os.mkdir()
    v_os.mkdir()
    res_os = V5Workflow(
        V5WorkflowConfig(
            app_os, st_os, v_os, StubStage2aConfig(), StubHoldoutConfig(),
            max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.15,
        ),
        builder_fn=builder_outside_symlink, critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_eval_ok, holdout_evaluator=ho_eval_ok,
    ).run()
    assert res_os.final_state == WorkflowState.PUBLISHED
    assert not (st_os / "salvage" / "branch_1" / "outside_leak.txt").exists()
    assert not (app_os / "outside_leak.txt").exists()


def test_v503_templates_closure_identifiability_rule_and_size() -> None:
    """v5.0.3 templates stay <= 5000 B, v3.lib.*-free, defer reports, name rolling fold & $TMPDIR, and guard S4-01 closure."""
    from v3.prompts import v5_templates

    tpl_bytes = (REPO_ROOT / "v3" / "prompts" / "v5_templates.py").read_bytes()
    assert len(tpl_bytes) <= 5000, f"v5_templates.py is {len(tpl_bytes)} bytes > 5000"
    assert "Defer reports" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "keyed as `rolling`" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "$TMPDIR" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "sensitivity runs never resolve" in v5_templates.V5_CRITIC_CLOSURE_PROMPT
    assert "evidence_limited" in v5_templates.V5_CRITIC_CLOSURE_PROMPT
    assert "methodology_caveat" in v5_templates.V5_CRITIC_CLOSURE_PROMPT


# ---------------------------------------------------------------------------
# 11. v5.0.4 Deep-Study Fixes: OOS Rolling Restrict, DE-MC 2D Export & Replicate ESS,
#     Bounded Critic Repair + Private Support, Cancel Attribution, Preflight --probes
# ---------------------------------------------------------------------------


def test_v504_oos_rolling_restrict_vs_replay_block_and_nan_guard(tmp_path: Path) -> None:
    """Honest OOS rolling WAPE miss restricts claims without blocking unlock; replay/duplicate/NaN still block."""
    from v3.host_scoring import _gate_viols

    pol = PolicyThresholds()
    # 1. NaN/Inf masking bug regression: both operand orders and +/-inf must NEVER hide non-finite WAPE, even on OOS!
    for rw, mw in ((0.2, float("nan")), (float("nan"), 0.2), (0.2, float("inf")), (float("-inf"), 0.2)):
        v_nf = _gate_viols("rolling", rw, mw, 4, pol, [], independent_oos=True)
        assert len(v_nf) == 1 and v_nf[0].code == FailureCode.ROLLING_FIT_FAIL

    # 2. Genuine audited distinct 'rolling' fold with volatile-collapse rolling obs (WAPE >> 0.75) -> UNLOCKS with RESTRICT!
    app_oos = tmp_path / "oos_miss"
    obs_train, obs_rolling, _ = _build_valid_bundle(app_oos)
    full_npz = dict(np.load(app_oos / "output" / "posterior_H1.npz"))
    rng = np.random.default_rng(123)
    roll_npz = {
        k: (np.clip(v + rng.normal(0.0, 0.02, v.shape), 0.55, 1.45) if k == "rate" else v)
        for k, v in full_npz.items()
    }
    np.savez(app_oos / "output" / "posterior_H1_rolling.npz", **roll_npz)
    man_p = app_oos / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_rolling.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")

    # Surge rolling observed cases by 10x so honest OOS rolling WAPE (~0.90) misses both 0.75 and persistence (~0.883)
    obs_collapse = obs_rolling.copy()
    obs_collapse["cases"] = obs_collapse["cases"] * 10.0

    s2a_oos = evaluate_stage2a_bundle(
        app_oos,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_collapse, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_oos.rolling_report["independent_out_of_sample"] is True
    assert s2a_oos.decision.stage2a_unlock_allowed is True
    assert any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT for v in s2a_oos.decision.restricting_violations)
    assert not any(v.code == FailureCode.ROLLING_FIT_FAIL for v in s2a_oos.decision.blocking_violations)
    assert s2a_oos.decision.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY

    # 3. Same surged rolling obs with NO rolling fold (retrospective replay) -> BLOCKED by ROLLING_FIT_FAIL!
    app_rep = tmp_path / "replay_miss"
    obs_tr2, obs_rl2, _ = _build_valid_bundle(app_rep)
    obs_c2 = obs_rl2.copy()
    obs_c2["cases"] = obs_c2["cases"] * 10.0
    s2a_rep = evaluate_stage2a_bundle(
        app_rep,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_tr2, obs_rolling_df=obs_c2, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_rep.rolling_report["independent_out_of_sample"] is False
    assert s2a_rep.decision.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.ROLLING_FIT_FAIL for v in s2a_rep.decision.blocking_violations)

    # 4. Duplicate copied 'rolling' fold with same surged obs -> NO OOS concession, BLOCKED!
    app_dup = tmp_path / "dup_miss"
    obs_tr3, obs_rl3, _ = _build_valid_bundle(app_dup)
    obs_c3 = obs_rl3.copy()
    obs_c3["cases"] = obs_c3["cases"] * 10.0
    mp3 = app_dup / "output" / "manifest.yaml"
    md3 = yaml.safe_load(mp3.read_text(encoding="utf-8"))
    md3["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1.npz"}
    mp3.write_text(yaml.safe_dump(md3, sort_keys=False), encoding="utf-8")
    s2a_dup = evaluate_stage2a_bundle(
        app_dup,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_tr3, obs_rolling_df=obs_c3, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60,
        ),
    )
    assert s2a_dup.decision.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.ROLLING_FIT_FAIL for v in s2a_dup.decision.blocking_violations)


def test_v504_demc_2d_netcdf_export_and_replicate_aware_ess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """de_mcmc_ensemble exports v5 2D (chain, draw) + replicate_id -> NetCDF/NPZ round-trip; host ESS caps dependent walkers & NaN."""
    import importlib.util
    from v3.lib.calib import PriorSpec, de_mcmc_ensemble
    from v3.posterior_io import bulk_ess, effective_bulk_ess, load_netcdf_bundle

    has_nc = importlib.util.find_spec("xarray") is not None and importlib.util.find_spec("h5netcdf") is not None

    def _save_post(stem: str, post: Mapping[str, np.ndarray], rep: Any = None, ss: Mapping[str, Any] | None = None) -> Path:
        if has_nc:
            out_p = tmp_path / f"{stem}.nc"
            save_posterior_netcdf(out_p, posterior=post, sample_stats=ss or {"draws_ordered": True}, replicate_id=rep)
            return out_p
        out_p = tmp_path / f"{stem}.npz"
        first = np.asarray(next(iter(post.values())))
        kw: dict[str, Any] = {**post, "draw": np.arange(first.shape[1]), "sample_stats/draws_ordered": np.array(True)}
        if rep is not None:
            kw["replicate_id"] = np.asarray(rep, dtype=int)
        np.savez(out_p, **kw)
        return out_p

    priors = [PriorSpec("a", "normal", 0.0, 2.0), PriorSpec("b", "normal", 0.0, 2.0)]

    def loglik(d: Mapping[str, np.ndarray]) -> np.ndarray:
        return -0.5 * ((d["a"] - 0.5) ** 2 + (d["b"] + 0.3) ** 2) / 0.25

    res = de_mcmc_ensemble(loglik, priors, n_replicates=2, n_chains_per_rep=6, n_steps=80, burnin_frac=0.3, seed=42)
    assert res["degenerate"] is False
    assert set(res["posterior"].keys()) == {"a", "b"}
    assert res["posterior"]["a"].ndim == 2 and res["posterior"]["a"].shape[0] == 12
    assert res["replicate_id"].shape == (12,) and set(res["replicate_id"].tolist()) == {0, 1}
    assert res["sample_stats"]["draws_ordered"] is True

    if has_nc:
        nc_p = tmp_path / "demc_post.nc"
        save_posterior_netcdf(
            nc_p, posterior=res["posterior"], sample_stats=res["sample_stats"], replicate_id=res["replicate_id"]
        )
        bundle = load_netcdf_bundle(nc_p)
        assert bundle.replicate_id is not None and bundle.replicate_id.shape == (12,)
        assert set(bundle.replicate_id.tolist()) == {0, 1}

        # Also verify replicate_id passed via sample_stats survives NetCDF round-trip
        nc_ss = tmp_path / "demc_ss.nc"
        save_posterior_netcdf(
            nc_ss, posterior=res["posterior"], sample_stats={**res["sample_stats"], "replicate_id": res["replicate_id"]}
        )
        b_ss = load_netcdf_bundle(nc_ss)
        assert b_ss.replicate_id is not None and b_ss.replicate_id.shape == (12,)

        # Contradictory replicate_id metadata MUST be rejected on both serialization and ingestion!
        with pytest.raises(ValueError, match="conflicting replicate_id"):
            save_posterior_netcdf(
                tmp_path / "conflict.nc",
                posterior=res["posterior"],
                coords={"replicate_id": ("chain", np.arange(12, dtype=int))},
                replicate_id=res["replicate_id"],
            )
        import xarray as xr

        nc_bad_rep = tmp_path / "conflict_read.nc"
        xr.DataTree.from_dict({
            "posterior": xr.Dataset(
                {"a": (("chain", "draw"), res["posterior"]["a"])},
                coords={"chain": np.arange(12), "draw": np.arange(res["posterior"]["a"].shape[1]), "replicate_id": ("chain", res["replicate_id"])},
            ),
            "sample_stats": xr.Dataset({"replicate_id": ("chain", np.arange(12, dtype=int)), "draws_ordered": True}),
        }).to_netcdf(nc_bad_rep, engine="h5netcdf")
        b_bad = load_netcdf_bundle(nc_bad_rep)
        assert "conflicting replicate_id" in b_bad.bad_dims

        # Contradictory sample_stats COORD replicate_id MUST ALSO be caught through full host audit!
        nc_bad_coord = tmp_path / "conflict_ss_coord.nc"
        xr.DataTree.from_dict({
            "posterior": xr.Dataset(
                {"a": (("chain", "draw"), res["posterior"]["a"])},
                coords={"chain": np.arange(12), "draw": np.arange(res["posterior"]["a"].shape[1]), "replicate_id": ("chain", res["replicate_id"])},
            ),
            "sample_stats": xr.Dataset(
                {"draws_ordered": True},
                coords={"chain": np.arange(12), "replicate_id": ("chain", np.arange(12, dtype=int))},
            ),
        }).to_netcdf(nc_bad_coord, engine="h5netcdf")
        man_c = ManifestV2(
            SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "conflict_ss_coord.nc", inference_kind="mcmc"),), (),
            EngineSpec("deterministic_ode", "fixed_dt"),
            parameters=(ParameterSpec("a", "calibrated", -10.0, 10.0),),
        )
        v_bad_coord = audit_posterior_artifact(nc_bad_coord, spec=man_c.active_hypotheses[0], manifest=man_c, policy=PolicyThresholds(), is_deep=True)
        assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "conflicting replicate_id" in v.detail for v in v_bad_coord)

        # Contradictory sample_stats ATTR replicate_id MUST ALSO be caught through full host audit!
        nc_bad_attr = tmp_path / "conflict_ss_attr.nc"
        xr.DataTree.from_dict({
            "posterior": xr.Dataset(
                {"a": (("chain", "draw"), res["posterior"]["a"])},
                coords={"chain": np.arange(12), "draw": np.arange(res["posterior"]["a"].shape[1]), "replicate_id": ("chain", res["replicate_id"])},
            ),
            "sample_stats": xr.Dataset({"draws_ordered": True}, attrs={"replicate_id": np.arange(12, dtype=int)}),
        }).to_netcdf(nc_bad_attr, engine="h5netcdf")
        v_bad_attr = audit_posterior_artifact(nc_bad_attr, spec=man_c.active_hypotheses[0], manifest=man_c, policy=PolicyThresholds(), is_deep=True)
        assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "conflicting replicate_id" in v.detail for v in v_bad_attr)

    # Independently permuted copies of 128 continuous draws across 32 walkers MUST fail deep ESS floor (<300) via audit!
    perm_rng = np.random.default_rng(31)
    src_128 = perm_rng.normal(size=128)
    perm_32 = np.vstack([perm_rng.permutation(src_128) for _ in range(32)])
    assert effective_bulk_ess(perm_32, np.arange(32, dtype=int)) <= 128.0
    p_perm = _save_post("perm_dup", {"a": perm_32}, np.arange(32, dtype=int))
    man_pm = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, p_perm.name, inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        parameters=(ParameterSpec("a", "calibrated", -20.0, 20.0),),
    )
    v_pm = audit_posterior_artifact(p_perm, spec=man_pm.active_hypotheses[0], manifest=man_pm, policy=PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in v_pm)

    # Exact pairwise (2x) permuted copies boundary + discrete controls + balanced binary + plain 2-tuple replicate_id=(0, 1)
    pair_src = perm_rng.normal(size=(2, 120))
    pair_4 = np.vstack([pair_src[0], perm_rng.permutation(pair_src[0]), pair_src[1], perm_rng.permutation(pair_src[1])])
    assert effective_bulk_ess(pair_4, np.arange(4, dtype=int)) <= 240.0
    p_pair = _save_post("pair_perm", {"a": pair_4}, np.arange(4, dtype=int))
    v_pair = audit_posterior_artifact(p_pair, spec=man_pm.active_hypotheses[0], manifest=man_pm, policy=PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in v_pair)
    for k_vals in (2, 5, 16, 20, 50, 100):
        disc_ctrl = perm_rng.integers(0, k_vals, size=(4, 400)).astype(float)
        assert effective_bulk_ess(disc_ctrl, None) > 800.0
    bal_bin = np.vstack([perm_rng.permutation(np.array([0.0] * 200 + [1.0] * 200)) for _ in range(4)])
    assert effective_bulk_ess(bal_bin, None) > 800.0
    if has_nc:
        nc_2t = tmp_path / "plain_2tuple.nc"
        save_posterior_netcdf(nc_2t, posterior={"a": pair_src}, sample_stats={"draws_ordered": True}, replicate_id=(0, 1))
        assert load_netcdf_bundle(nc_2t).replicate_id.tolist() == [0, 1]

    # Disguised duplicated walkers (unique IDs, missing IDs, AND cross-replicate repeated blocks [A,B] x 16) MUST ALL fail <300!
    rng = np.random.default_rng(7)
    dup_base = rng.normal(size=(2, 100))
    dup_32 = np.vstack([np.repeat(dup_base[r][None, :], 16, axis=0) for r in range(2)])
    assert effective_bulk_ess(dup_32, np.arange(32, dtype=int)) < 250.0
    assert effective_bulk_ess(dup_32, None) < 250.0
    cross_rep_dup = np.vstack([dup_base for _ in range(16)])
    cross_rep_ids = np.repeat(np.arange(16, dtype=int), 2)
    assert effective_bulk_ess(cross_rep_dup, cross_rep_ids) < 250.0
    p_cr = _save_post("cross_rep_dup", {"a": cross_rep_dup}, cross_rep_ids)
    man_cr = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, p_cr.name, inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        parameters=(ParameterSpec("a", "calibrated", -20.0, 20.0),),
    )
    v_cr = audit_posterior_artifact(p_cr, spec=man_cr.active_hypotheses[0], manifest=man_cr, policy=PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in v_cr)

    # Single-replicate DE-MC MUST preserve replicate_id (all zeros) so host MCMC audit rejects insufficient replication
    res_1r = de_mcmc_ensemble(loglik, priors, n_replicates=1, n_chains_per_rep=6, n_steps=60, burnin_frac=0.3, seed=42)
    assert res_1r["degenerate"] is False
    assert res_1r["replicate_id"] is not None and res_1r["replicate_id"].shape == (6,)
    assert set(res_1r["replicate_id"].tolist()) == {0}
    p_1r = _save_post("demc_1rep", res_1r["posterior"], res_1r["replicate_id"], res_1r["sample_stats"])
    man_ab = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, p_1r.name, inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        parameters=(ParameterSpec("a", "calibrated", -10.0, 10.0), ParameterSpec("b", "calibrated", -10.0, 10.0)),
    )
    v_1r = audit_posterior_artifact(p_1r, spec=man_ab.active_hypotheses[0], manifest=man_ab, policy=PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "replicate_id" in v.detail for v in v_1r)

    # Replicate-aware ESS traps: (a) synchronized walkers, (b) near-synchronized, (c) antithetic, (d) shared slow drift
    n_rep, w_per, s_len = 2, 16, 200
    rep_vec = np.repeat(np.arange(n_rep), w_per)
    iid_base = rng.normal(size=(n_rep, s_len))
    sync_arr = np.vstack([np.repeat(iid_base[r][None, :], w_per, axis=0) for r in range(n_rep)])
    sync_ess = effective_bulk_ess(sync_arr, rep_vec)
    assert sync_ess < 550.0  # True independent count is ~400, NOT 16 * 400 = 6400!
    near_sync = sync_arr + 0.05 * rng.normal(size=sync_arr.shape)
    assert effective_bulk_ess(near_sync, rep_vec) < 600.0
    anti_signs = np.where(np.arange(w_per) % 2 == 0, 1.0, -1.0)[:, None]
    anti_arr = np.vstack([anti_signs * iid_base[r][None, :] for r in range(n_rep)])
    assert effective_bulk_ess(anti_arr, rep_vec) < 550.0

    drift = np.zeros((n_rep, s_len))
    for r in range(n_rep):
        for t in range(1, s_len):
            drift[r, t] = 0.98 * drift[r, t - 1] + 0.15 * rng.normal()
    arr_dep = np.vstack([drift[r][None, :] + 0.25 * rng.normal(size=(w_per, s_len)) for r in range(n_rep)])
    naive_ess = bulk_ess(arr_dep)
    rep_aware_ess = effective_bulk_ess(arr_dep, rep_vec)
    assert rep_aware_ess < naive_ess and rep_aware_ess < 200.0

    # Lagged / circularly delayed copies & mixed-sign slow dependence MUST NOT evade replicate-aware ESS
    circ_iid = np.vstack([np.vstack([np.roll(iid_base[r], w * 12) for w in range(w_per)]) for r in range(n_rep)])
    assert effective_bulk_ess(circ_iid, rep_vec) < 600.0
    circ_slow = np.vstack([np.vstack([np.roll(drift[r], w * 12) for w in range(w_per)]) for r in range(n_rep)])
    assert effective_bulk_ess(circ_slow, rep_vec) < 100.0
    mixed_slow = np.vstack([anti_signs * drift[r][None, :] + 0.1 * rng.normal(size=(w_per, s_len)) for r in range(n_rep)])
    assert effective_bulk_ess(mixed_slow, rep_vec) < 100.0

    # Honest well-mixed independent walkers retain high ESS (no false penalty on converged DE-MC)
    honest_arr = rng.normal(size=(n_rep * w_per, s_len))
    assert effective_bulk_ess(honest_arr, rep_vec) > 2000.0

    # Weak widespread delayed dependence (below pairwise lag noise floor): batch-means catches it AND rejects via audit!
    w_rng = np.random.default_rng(19)
    shared_slow = np.zeros((n_rep, s_len + w_per))
    for r in range(n_rep):
        for t in range(1, s_len + w_per):
            shared_slow[r, t] = 0.94 * shared_slow[r, t - 1] + 0.34 * w_rng.normal()
    weak_del = np.vstack([
        np.vstack([
            0.60 * shared_slow[r, w:w + s_len] + 0.80 * w_rng.normal(size=s_len)
            for w in range(w_per)
        ])
        for r in range(n_rep)
    ])
    assert bulk_ess(weak_del) > 800.0  # Naive walker-level ESS clears deep threshold easily
    assert effective_bulk_ess(weak_del, rep_vec) < 300.0  # True ESS < deep floor (300)
    p_weak = _save_post("weak_delayed", {"a": weak_del}, rep_vec)
    man_w = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, p_weak.name, inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        parameters=(ParameterSpec("a", "calibrated", -20.0, 20.0),),
    )
    v_weak = audit_posterior_artifact(p_weak, spec=man_w.active_hypotheses[0], manifest=man_w, policy=PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in v_weak)

    # Large ensemble (>32 walkers/rep): heterogeneous delayed dependence concentrated in walkers 33..47 MUST be caught
    w_big = 48
    rep_big = np.repeat(np.arange(n_rep), w_big)
    base_big = rng.normal(size=(n_rep, s_len))
    big_blocks = []
    for r in range(n_rep):
        ind_part = rng.normal(size=(16, s_len))
        dep_part = np.vstack([np.roll(base_big[r], w * 7) for w in range(w_big - 16)])
        big_blocks.append(np.vstack([ind_part, dep_part]))
    big_arr = np.vstack(big_blocks)
    assert effective_bulk_ess(big_arr, rep_big) < 0.7 * bulk_ess(big_arr)

    # NaN ESS guard: effective_bulk_ess returns 0.0 on NaN AND audit_posterior_artifact fails closed if ESS is NaN
    assert effective_bulk_ess(np.array([[1.0, float("nan")], [1.0, 2.0]])) == 0.0
    man = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "post.npz", inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        parameters=(ParameterSpec("a", "calibrated", -5.0, 5.0),),
    )
    npz_nan_ess = tmp_path / "nan_ess.npz"
    np.savez(
        npz_nan_ess,
        a=rng.normal(0.0, 0.5, size=(2, 80)),
        draw=np.arange(80),
        **{"sample_stats/draws_ordered": np.array(True)},
    )
    monkeypatch.setattr("v3.posterior_audit.effective_bulk_ess", lambda *a, **kw: float("nan"))
    v_nan = audit_posterior_artifact(npz_nan_ess, spec=man.active_hypotheses[0], manifest=man, policy=PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in v_nan)


def test_v504_critic_repair_deadline_private_support_and_cancel_attribution(tmp_path: Path, monkeypatch: Any) -> None:
    """Critic repair deadline falls back cleanly; private support stages regular scripts only; cancel rc=143 attributed."""
    import os
    from types import SimpleNamespace
    from v3.error_codes import CheckState, Violation
    from v3.v5_cli import _run_cancellable_builder

    # 1. Hanging critic_repair exceeds critic_repair_deadline_s -> falls back cleanly to holdout & PUBLISHED!
    hang_ev = threading.Event()
    repair_prompts: list[str] = []
    staged_checks: dict[str, bool] = {}
    ext_secret = tmp_path / "secret.py"
    ext_secret.write_text("SECRET = 1\n", encoding="utf-8")

    def builder_with_support(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag.startswith("branch_"):
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "scripts").mkdir(exist_ok=True)
            (work_dir / "calib").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "orig"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
            (work_dir / "scripts" / "calibrate.py").write_text("# cal script\n", encoding="utf-8")
            (work_dir / "scripts" / "leak.py").symlink_to(ext_secret)
            (work_dir / "calib" / "big.nc").write_bytes(b"binary_nc")
            return {"tag": tag}
        repair_prompts.append(prompt)
        staged_checks["has_calibrate"] = (work_dir / "scripts" / "calibrate.py").is_file()
        staged_checks["cal_fresh"] = (
            (work_dir / "scripts" / "calibrate.py").read_text(encoding="utf-8") == "# cal script\n"
            if (work_dir / "scripts" / "calibrate.py").is_file()
            else False
        )
        staged_checks["has_symlink"] = (work_dir / "scripts" / "leak.py").exists() or (work_dir / "scripts" / "leak.py").is_symlink()
        staged_checks["has_app_evil"] = (work_dir / "scripts" / "evil_link.py").exists() or (work_dir / "scripts" / "evil_link.py").is_symlink()
        staged_checks["has_app_hard"] = (work_dir / "scripts" / "hard_app.py").exists()
        staged_checks["has_nc"] = (work_dir / "calib" / "big.nc").exists()
        if cancel_event is not None:
            cancel_event.wait(timeout=5.0)
            return {"tag": tag, "cancelled": True, "reap_quiesced": True}
        hang_ev.wait(timeout=5.0)
        return {"tag": tag}

    def s2a_ok(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        dg = "sha256:orig_v1"
        return StubStage2aReceipt(True, dg, _make_decision(dg), rolling_report={"pooled_wape": 0.10})

    def ho_ok(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        dec = _make_decision("sha256:orig_v1", review_ledger=cfg.review_ledger, has_cross_family_review=cfg.has_cross_family_review)
        return StubHostEvalReceipt("sha256:orig_v1", False, 1, {"pooled_wape": 0.11}, None, None, dec)

    f_fix = {
        "finding_id": "F-01", "entity": "model", "check": "bug", "impact": "pivotal_magnitude",
        "remediation": "model", "affected_claims": ["c_cea"], "explanation": "needs repair", "requested_evidence": "fix",
    }
    app_d, st_d, v_d = tmp_path / "cr_app", tmp_path / "cr_st", tmp_path / "cr_v"
    app_d.mkdir()
    (app_d / "scripts").mkdir()
    (app_d / "scripts" / "calibrate.py").write_text("STALE = 1\n", encoding="utf-8")
    (app_d / "scripts" / "evil_link.py").symlink_to(ext_secret)
    os.link(ext_secret, app_d / "scripts" / "hard_app.py")
    v_d.mkdir()
    try:
        res = V5Workflow(
            V5WorkflowConfig(
                app_d, st_d, v_d, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=0, parallel_branches=2, max_critic_repair_rounds=1,
                critic_repair_deadline_s=0.15,
            ),
            builder_fn=builder_with_support,
            critic_fn=lambda p, d, dg: [f_fix],
            critic_closure_fn=lambda p, d, dg: {"closures": [], "new_findings": []},
            stage2a_evaluator=s2a_ok,
            holdout_evaluator=ho_ok,
        ).run()
    finally:
        hang_ev.set()

    assert res.final_state == WorkflowState.PUBLISHED
    assert res.decision.verdict == StudyVerdict.SCOPED
    assert (app_d / "scripts" / "calibrate.py").read_text(encoding="utf-8") == "STALE = 1\n" and not (app_d / "calib").exists()
    assert staged_checks == {
        "has_calibrate": True, "cal_fresh": True, "has_symlink": False,
        "has_app_evil": False, "has_app_hard": False, "has_nc": False,
    }
    # Case-insensitive exclude_roots check in clone_for_branch
    from v3.host_ledger import clone_for_branch

    ci_src, ci_dst, ci_st = tmp_path / "ci_src", tmp_path / "ci_dst", tmp_path / "ci_st"
    (ci_src / "Scripts").mkdir(parents=True)
    (ci_src / "Scripts" / "old.py").write_text("OLD = 1\n", encoding="utf-8")
    (ci_src / "model").mkdir()
    (ci_src / "model" / "ok.py").write_text("OK = 1\n", encoding="utf-8")
    ci_st.mkdir()
    clone_for_branch(ci_src, ci_dst, ci_st, exclude_roots=("scripts",))
    assert not (ci_dst / "Scripts").exists() and (ci_dst / "model" / "ok.py").is_file()
    assert repair_prompts and "Wall-clock deadline:" in repair_prompts[0] and "staged locally" in repair_prompts[0]
    wf_r = json.loads((st_d / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_r["critic_repair"]["attempted"] is True and wf_r["critic_repair"]["promoted"] is False
    assert wf_r["critic_repair"]["rounds"][0]["reason"] == "critic_repair_deadline"

    # 2. Cancellation attribution in _run_cancellable_builder: host-cancelled rc=143 returns cleanly; unsolicited rc=143 raises!
    def fake_cli_cancel(*a: Any, **kw: Any) -> dict[str, Any]:
        return {"rc": 143, "timed_out": False, "final_text": ""}

    monkeypatch.setattr("v3.v5_cli._run_provider_cli", fake_cli_cancel)
    fake_args = SimpleNamespace(builder="claude", builder_model="test")
    ev_set = threading.Event()
    ev_set.set()
    out_c = _run_cancellable_builder(fake_args, "p", tmp_path, (tmp_path / "cfg", tmp_path / "a.jsonl"), {}, ev_set)
    assert out_c["cancelled"] is True and out_c["rc"] == 143

    ev_unset = threading.Event()
    with pytest.raises(RuntimeError, match="rc=143"):
        _run_cancellable_builder(fake_args, "p", tmp_path, (tmp_path / "cfg", tmp_path / "b.jsonl"), {}, ev_unset)

    # 3. Symlink confinement on BOTH source & destination parents (dir_fd + O_NOFOLLOW) + dotfiles/oversized/.npz
    from v3.host_brief import _safe_copy_confined, overlay_repair_support, snapshot_repair_support

    src_s = tmp_path / "sup_src"
    (src_s / "scripts" / "sub").mkdir(parents=True)
    (src_s / "scripts" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    (src_s / "scripts" / "sub" / "nested.py").write_text("N = 1\n", encoding="utf-8")
    (src_s / "scripts" / ".hidden.py").write_text("H = 1\n", encoding="utf-8")
    (src_s / "scripts" / "arr.npz").write_bytes(b"npz")
    (src_s / "scripts" / "huge.py").write_bytes(b"a" * (2 * 1024 * 1024 + 10))
    outside_tgt = tmp_path / "outside_victim"
    outside_tgt.mkdir()
    (outside_tgt / "keep.txt").write_text("KEEP", encoding="utf-8")
    (outside_tgt / "ext_hard.py").write_text("EXT = 1\n", encoding="utf-8")
    os.link(outside_tgt / "ext_hard.py", src_s / "scripts" / "hardlink.py")
    # Direct source intermediate symlink AND FIFO non-blocking guard (defeats TOCTOU dir/FIFO replacement)
    (src_s / "scripts" / "swap_dir").symlink_to(outside_tgt)
    dst_probe = tmp_path / "dst_probe"
    dst_probe.mkdir()
    assert _safe_copy_confined(src_s, Path("scripts/swap_dir/keep.txt"), dst_probe, Path("scripts/swap_dir/keep.txt")) is False
    assert not (dst_probe / "scripts" / "swap_dir" / "keep.txt").exists()
    if hasattr(os, "mkfifo"):
        from concurrent.futures import ThreadPoolExecutor

        fifo_p = src_s / "scripts" / "hang.py"
        os.mkfifo(fifo_p)
        pool_f = ThreadPoolExecutor(max_workers=1)
        try:
            fut_f = pool_f.submit(_safe_copy_confined, src_s, Path("scripts/hang.py"), dst_probe, Path("scripts/hang.py"))
            assert fut_f.result(timeout=2.0) is False
        finally:
            pool_f.shutdown(wait=False, cancel_futures=True)
        assert not (dst_probe / "scripts" / "hang.py").exists()
    bad_state = tmp_path / "bad_state"
    bad_state.mkdir()
    (bad_state / "repair_support").symlink_to(outside_tgt)
    assert snapshot_repair_support(src_s, bad_state, "sha256:abc") is None
    assert (outside_tgt / "keep.txt").read_text(encoding="utf-8") == "KEEP"
    assert not (outside_tgt / "sha256_abc").exists()

    good_state = tmp_path / "good_state"
    good_state.mkdir()
    snap = snapshot_repair_support(src_s, good_state, "sha256:abc")
    assert snap is not None and (snap / "scripts" / "ok.py").is_file()
    assert not (snap / "scripts" / ".hidden.py").exists()
    assert not (snap / "scripts" / "arr.npz").exists()
    assert not (snap / "scripts" / "huge.py").exists()
    assert not (snap / "scripts" / "hardlink.py").exists()

    # Snapshot replacement cleans up prior digest via dir_fd + O_NOFOLLOW and refuses symlinked repair_support on overlay
    snap2 = snapshot_repair_support(src_s, good_state, "sha256:abc")
    assert snap2 is not None and (snap2 / "scripts" / "ok.py").is_file()
    sym_anchor_state = tmp_path / "sym_anchor_state"
    sym_anchor_state.mkdir()
    (sym_anchor_state / "repair_support").symlink_to(good_state / "repair_support")
    ok_rep_dir = tmp_path / "ok_rep_dir"
    ok_rep_dir.mkdir()
    assert overlay_repair_support(sym_anchor_state / "repair_support" / "sha256_abc", ok_rep_dir, anchor_dir=sym_anchor_state) == []
    assert not (ok_rep_dir / "scripts").exists()

    bad_rep = tmp_path / "bad_repair"
    bad_rep.mkdir()
    (bad_rep / "scripts").symlink_to(outside_tgt)
    assert overlay_repair_support(snap, bad_rep) == []
    assert not (outside_tgt / "ok.py").exists()

    nested_rep = tmp_path / "nested_repair"
    (nested_rep / "scripts").mkdir(parents=True)
    (nested_rep / "scripts" / "sub").symlink_to(outside_tgt)
    staged_n = overlay_repair_support(snap, nested_rep)
    assert staged_n == ["scripts/ok.py"]
    assert not (outside_tgt / "nested.py").exists()

    # 4. Non-cooperative critic_repair builder ignoring cancel_event MUST fail closed (BLOCKED) without running holdout
    release_hung = threading.Event()
    ho_calls: list[int] = []

    def hung_builder(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("branch_"):
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "orig"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
            return {"tag": tag}
        release_hung.wait(timeout=3.0)
        return {"tag": tag}

    def ho_tripwire(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        ho_calls.append(1)
        return ho_ok(work_dir, v_dir, lp, cfg, policy=policy)

    app_h, st_h, v_h = tmp_path / "hung_app", tmp_path / "hung_st", tmp_path / "hung_v"
    app_h.mkdir()
    v_h.mkdir()
    try:
        res_h = V5Workflow(
            V5WorkflowConfig(
                app_h, st_h, v_h, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=0, parallel_branches=1, max_critic_repair_rounds=1,
                critic_repair_deadline_s=0.1,
            ),
            builder_fn=hung_builder,
            critic_fn=lambda p, d, dg: [f_fix],
            critic_closure_fn=lambda p, d, dg: {"closures": [], "new_findings": []},
            stage2a_evaluator=s2a_ok,
            holdout_evaluator=ho_tripwire,
        ).run()
    finally:
        release_hung.set()
    assert res_h.final_state == WorkflowState.BLOCKED
    assert ho_calls == []
    wf_h = json.loads((st_h / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_h["critic_repair"]["unterminated"] is True
    assert wf_h["critic_repair"]["rounds"][0]["reason"] == "critic_repair_unterminated"

    # 5. Completed cancellation future MUST affirmatively confirm reap_quiesced=True; missing/None/malformed/False all BLOCK
    from v3.host_brief import run_builder_with_deadline

    for bad_ret in (None, {}, {"reap_quiesced": None}, {"reap_quiesced": "yes"}, {"reap_quiesced": False}):
        def _bad_cancel_cb(p: str, wd: Path, t: str, ev: threading.Event | None) -> Any:
            assert ev is not None
            ev.wait(timeout=2.0)
            return bad_ret

        _, tmo_b, term_b = run_builder_with_deadline(_bad_cancel_cb, "p", tmp_path, "cr", 0.05, has_cancel=True, cancel_grace_s=1.0)
        assert tmo_b is True and term_b is False

    ho_calls_q: list[int] = []

    def unquiesced_builder(
        prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None
    ) -> Mapping[str, Any]:
        if tag.startswith("branch_"):
            (work_dir / "model").mkdir(exist_ok=True)
            (work_dir / "output").mkdir(exist_ok=True)
            (work_dir / "model" / "interface.py").write_text('TAG = "orig"\n', encoding="utf-8")
            (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
            return {"tag": tag}
        assert cancel_event is not None
        cancel_event.wait(timeout=3.0)
        return {"cancelled": True, "reap_quiesced": False}

    app_q, st_q, v_q = tmp_path / "unq_app", tmp_path / "unq_st", tmp_path / "unq_v"
    app_q.mkdir()
    v_q.mkdir()
    res_q = V5Workflow(
        V5WorkflowConfig(
            app_q, st_q, v_q, StubStage2aConfig(), StubHoldoutConfig(),
            max_repair_rounds=0, parallel_branches=1, max_critic_repair_rounds=1,
            critic_repair_deadline_s=0.1,
        ),
        builder_fn=unquiesced_builder,
        critic_fn=lambda p, d, dg: [f_fix],
        critic_closure_fn=lambda p, d, dg: {"closures": [], "new_findings": []},
        stage2a_evaluator=s2a_ok,
        holdout_evaluator=lambda *a, **kw: (ho_calls_q.append(1), ho_ok(*a, **kw))[1],
    ).run()
    assert res_q.final_state == WorkflowState.BLOCKED
    assert ho_calls_q == []
    wf_q = json.loads((st_q / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_q["critic_repair"]["unterminated"] is True
    assert wf_q["critic_repair"]["rounds"][0]["reason"] == "critic_repair_unterminated"

    # Also verify _run_cancellable_builder propagates reap_quiesced=False when reaper reports surviving processes
    monkeypatch.setattr(
        "v3.adapters._proc.reap_tagged_processes_detailed",
        lambda *a, **kw: {"quiesced": False, "inspection_ok": True, "surviving_pids": [99999]},
    )
    ev_mid = threading.Event()

    def _cli_sets_cancel(*a: Any, **kw: Any) -> dict[str, Any]:
        ev_mid.set()
        return {"rc": 143, "timed_out": False, "final_text": ""}

    monkeypatch.setattr("v3.v5_cli._run_provider_cli", _cli_sets_cancel)
    out_unq = _run_cancellable_builder(fake_args, "p", tmp_path, (tmp_path / "cfg", tmp_path / "u.jsonl"), {}, ev_mid)
    assert out_unq["cancelled"] is True and out_unq["reap_quiesced"] is False

    # 6. Parallel branch timeout where cancelled builder returns reap_quiesced=False MUST NOT be salvaged or promoted!
    def unquiesced_parallel_builder(
        prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None
    ) -> Mapping[str, Any]:
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        (work_dir / "model" / "interface.py").write_text(f'TAG = "{tag}"\n', encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        assert cancel_event is not None
        cancel_event.wait(timeout=3.0)
        return {"tag": tag, "cancelled": True, "reap_quiesced": False}

    app_ps, st_ps, v_ps = tmp_path / "ps_app", tmp_path / "ps_st", tmp_path / "ps_v"
    app_ps.mkdir()
    v_ps.mkdir()
    res_ps = V5Workflow(
        V5WorkflowConfig(
            app_ps, st_ps, v_ps, StubStage2aConfig(), StubHoldoutConfig(),
            max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.12,
        ),
        builder_fn=unquiesced_parallel_builder,
        critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=s2a_ok,
        holdout_evaluator=ho_ok,
    ).run()
    assert res_ps.final_state == WorkflowState.BLOCKED
    assert not (app_ps / "model" / "interface.py").exists()

    # 7. Cancellation arriving DURING Stage-2a eval after builder returned without reap_quiesced=True MUST NOT salvage!
    eval_gate = threading.Event()

    def fast_builder_no_q(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        (work_dir / "model" / "interface.py").write_text(f'TAG = "{tag}"\n', encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        return {"tag": tag}

    def slow_s2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        eval_gate.wait(timeout=0.35)
        return s2a_ok(work_dir, cfg, policy=policy)

    app_pe, st_pe, v_pe = tmp_path / "pe_app", tmp_path / "pe_st", tmp_path / "pe_v"
    app_pe.mkdir()
    v_pe.mkdir()
    try:
        res_pe = V5Workflow(
            V5WorkflowConfig(
                app_pe, st_pe, v_pe, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.10,
            ),
            builder_fn=fast_builder_no_q,
            critic_fn=lambda p, d, dg: [],
            stage2a_evaluator=slow_s2a_eval,
            holdout_evaluator=ho_ok,
        ).run()
    finally:
        eval_gate.set()
    assert res_pe.final_state == WorkflowState.BLOCKED
    assert not (app_pe / "model" / "interface.py").exists()

    # 8. Deterministic cancellation DURING final receipt serialization (after last check) without reap_quiesced=True MUST NOT salvage!
    from v3 import v5_workflow as wf_mod

    orig_wjson = wf_mod._write_json
    in_ser = threading.Event()
    rel_ser = threading.Event()

    def _pausing_wjson(path: Path, payload: Mapping[str, Any]) -> Path:
        if path.name == "stage2a_receipt.json" and "branches" in path.parts:
            in_ser.set()
            rel_ser.wait(timeout=0.35)
        return orig_wjson(path, payload)

    monkeypatch.setattr(wf_mod, "_write_json", _pausing_wjson)
    app_ps2, st_ps2, v_ps2 = tmp_path / "ps2_app", tmp_path / "ps2_st", tmp_path / "ps2_v"
    app_ps2.mkdir()
    v_ps2.mkdir()
    try:
        res_ps2 = V5Workflow(
            V5WorkflowConfig(
                app_ps2, st_ps2, v_ps2, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.10,
            ),
            builder_fn=fast_builder_no_q,
            critic_fn=lambda p, d, dg: [],
            stage2a_evaluator=s2a_ok,
            holdout_evaluator=ho_ok,
        ).run()
    finally:
        rel_ser.set()
    assert in_ser.is_set()
    assert res_ps2.final_state == WorkflowState.BLOCKED
    assert not (app_ps2 / "model" / "interface.py").exists()

    # 9. Cumulative quiescence across builder invocations: initial lacks reap_quiesced=True, repair returns True -> STILL BLOCKED!
    in_ser.clear()
    rel_ser.clear()
    call_seq: list[str] = []

    def mixed_q_builder(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        call_seq.append(tag)
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        (work_dir / "model" / "interface.py").write_text(f'TAG = "{tag}"\n', encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        if ":repair_" in tag:
            return {"tag": tag, "reap_quiesced": True}
        return {"tag": tag}

    eval_n = {"cnt": 0}

    def repair_then_ok_s2a(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        eval_n["cnt"] += 1
        if eval_n["cnt"] <= 2:
            v_f = Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, "H1")
            return StubStage2aReceipt(False, "sha256:bad", _make_decision("sha256:bad", violations=(v_f,)))
        return s2a_ok(work_dir, cfg, policy=policy)

    app_mq, st_mq, v_mq = tmp_path / "mq_app", tmp_path / "mq_st", tmp_path / "mq_v"
    app_mq.mkdir()
    v_mq.mkdir()
    try:
        res_mq = V5Workflow(
            V5WorkflowConfig(
                app_mq, st_mq, v_mq, StubStage2aConfig(), StubHoldoutConfig(),
                max_repair_rounds=1, parallel_branches=2, branch_deadline_s=0.12,
            ),
            builder_fn=mixed_q_builder,
            critic_fn=lambda p, d, dg: [],
            stage2a_evaluator=repair_then_ok_s2a,
            holdout_evaluator=ho_ok,
        ).run()
    finally:
        rel_ser.set()
    assert res_mq.final_state == WorkflowState.BLOCKED
    assert not (app_mq / "model" / "interface.py").exists()


def test_v504_preflight_probes_cli(tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """`python -m v3.host_runner preflight <app_dir> --smoke --probes ...` verifies probes locally without holdout."""
    from v3.host_runner import main as hr_main

    def _forbid_holdout(*a: Any, **kw: Any) -> Any:
        raise AssertionError("preflight must NEVER invoke sealed holdout evaluator")

    monkeypatch.setattr("v3.host_runner.evaluate_sealed_holdout_and_scenarios", _forbid_holdout)
    app_d = tmp_path / "pf_probes_app"
    _build_valid_bundle(app_d)
    rc_ok = hr_main([
        "preflight", str(app_d), "--smoke", "--probes",
        "--origin", "4", "--horizon", "3", "--baseline", "baseline", "--active", "arm_a",
    ])
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0 and out_ok["ok"] is True and out_ok["probes_ok"] is True
    assert out_ok["probe_summary"]["ran"] is True and out_ok["probe_summary"]["levers"]["L1"]["passed"] is True

    for bad_argv in (
        ["preflight", str(app_d), "--probes", "--origin", "4", "--horizon", "3"],
        ["preflight", str(app_d), "--probes", "--horizon", "3", "--active", "arm_a"],
        ["preflight", str(app_d), "--probes", "--origin", "4", "--active", "arm_a"],
        ["preflight", str(app_d), "--probes", "--origin", "4", "--horizon", "0", "--active", "arm_a"],
    ):
        rc_bad = hr_main(bad_argv)
        out_bad = json.loads(capsys.readouterr().out)
        assert rc_bad == 1 and out_bad["ok"] is False and out_bad["probes_ok"] is False


def test_v504b_bartlett_lag_cap_preserves_autocorrelated_mcmc_and_catches_copies() -> None:
    """Bartlett spectral null preserves legitimate autocorrelated MCMC & 6D DE-MCMC ESS while catching copies."""
    from v3.lib.calib import PriorSpec, de_mcmc_ensemble
    from v3.posterior_io import bulk_ess, effective_bulk_ess

    def _ar1(n_ch: int, s_len: int, phi: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = np.zeros((n_ch, s_len), dtype=float)
        sd = float(np.sqrt(1.0 - phi * phi))
        x[:, 0] = rng.normal(size=n_ch)
        for t in range(1, s_len):
            x[:, t] = phi * x[:, t - 1] + sd * rng.normal(size=n_ch)
        return x

    # 1. Independent autocorrelated chains (phi=0.85..0.95) must NOT be falsely crushed
    for n_ch, s_len, phi, seed in ((4, 2000, 0.90, 11), (8, 1000, 0.85, 12), (24, 840, 0.85, 13), (24, 840, 0.95, 14)):
        arr = _ar1(n_ch, s_len, phi, seed)
        raw = bulk_ess(arr)
        eff = effective_bulk_ess(arr, None)
        assert eff >= 0.85 * raw, f"Over-penalized honest AR1({phi}) {n_ch}x{s_len}: raw={raw:.1f} eff={eff:.1f}"

    # 2. Exact 6D correlated DE-MCMC quickstart (2x12 walkers x 1200 steps) must clear ess_min_deep=300
    rng = np.random.default_rng(7)
    d = 6
    a = rng.normal(0.0, 0.35, size=(d, d))
    inv_c = np.linalg.inv((a @ a.T) / d + 0.15 * np.eye(d))
    mu = rng.uniform(-0.5, 0.5, size=d)
    names = [f"p{i}" for i in range(d)]
    priors = [PriorSpec(n, "normal", 0.0, 2.0) for n in names]

    def _ll(th: dict[str, np.ndarray]) -> np.ndarray:
        x = np.column_stack([th[n] for n in names]) - mu[None, :]
        return -0.5 * np.einsum("bi,ij,bj->b", x, inv_c, x)

    res = de_mcmc_ensemble(_ll, priors, n_replicates=2, n_chains_per_rep=12, n_steps=1200, burnin_frac=0.3, seed=42)
    min_eff = min(effective_bulk_ess(res["posterior"][n], res["replicate_id"]) for n in names)
    assert min_eff >= 300.0, f"Honest 6D DE-MCMC quickstart failed deep ESS floor: {min_eff:.1f}"

    # 3. Attacks on autocorrelated & short chains MUST STILL BE CAUGHT (absolute < 300 + relative caps)!
    base = _ar1(1, 1000, 0.85, 21)[0]
    rng_n = np.random.default_rng(22)
    shifted = np.vstack([np.roll(base, k * 137) for k in range(4)])
    noisy_shifted = np.vstack([np.roll(base, k * 137) + 0.3 * rng_n.normal(size=1000) for k in range(4)])
    shared50 = 0.707 * _ar1(1, 840, 0.85, 23) + 0.707 * _ar1(12, 840, 0.85, 24)
    assert effective_bulk_ess(shifted, None) <= 0.35 * bulk_ess(shifted)
    assert effective_bulk_ess(noisy_shifted, None) <= 0.45 * bulk_ess(noisy_shifted)
    assert effective_bulk_ess(shared50, None) <= 0.30 * bulk_ess(shared50)

    # 4. Codex red-team adversarial regressions: 25% shared phi=0.95 (unclustered & shifted-replicates) + 32x25 short copies
    z_uncl = _ar1(25, 840, 0.95, 14)
    x_uncl = 0.5 * z_uncl[0] + float(np.sqrt(0.75)) * z_uncl[1:]
    assert effective_bulk_ess(x_uncl, None) < 300.0

    z_ra, z_rb = _ar1(13, 840, 0.95, 46), _ar1(13, 840, 0.95, 146)
    x_rep = np.vstack([
        *[0.5 * np.roll(z_ra[0], k * 37) + float(np.sqrt(0.75)) * z_ra[k + 1] for k in range(12)],
        *[0.5 * np.roll(z_rb[0], k * 37) + float(np.sqrt(0.75)) * z_rb[k + 1] for k in range(12)],
    ])
    assert effective_bulk_ess(x_rep, np.array([0] * 12 + [1] * 12)) < 300.0

    x_mix = 0.5 * _ar1(1, 840, 0.95, 14)[0] + float(np.sqrt(0.75)) * _ar1(24, 840, 0.90, 15)
    assert effective_bulk_ess(x_mix, None) < 300.0

    src25 = np.random.default_rng(77).normal(size=25)
    x_short = np.vstack([np.roll(src25, k * 3) + 0.05 * np.random.default_rng(78 + k).normal(size=25) for k in range(32)])
    assert effective_bulk_ess(x_short, None) < 100.0

    # Constant walker inside otherwise noisy walkers must be penalized via pre-centering row ptp guard
    mix_const = np.random.default_rng(91).normal(size=(4, 500))
    mix_const[0, :] = 0.0
    assert effective_bulk_ess(mix_const, None) <= 0.35 * bulk_ess(mix_const)
