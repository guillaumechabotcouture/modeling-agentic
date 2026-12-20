"""Proof-of-life & adversarial regression suite for Option II+ Phase 1 foundation.

100% synthetic, domain-free test suite (no private fixtures). Covers:
1. 8 synthetic study archetypes verifying all 4 StudyVerdicts AND exact per-claim ClaimTiers
2. Strict ManifestV2 (unique YAML keys, symlink refusal, engine/target/invariant/weight rules) & ReviewLedger
3. Decision monotonicity, fail-closed defaults, mandatory integrity invariants, unknown claim fail-closed
4. Posterior auditor (pure NumPy/NPZ + optional ArviZ/xarray .nc via pytest.importorskip)
5. HostData typed period slicing & host perturbation probes (ODE + stochastic ABM + all counterexamples)
6. Strict Zone-A AST complexity, DAG import hygiene, Py3.10 syntax, and zero-domain-literal guard across all 5 modules
"""
from __future__ import annotations

import ast
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.decide import (
    DEFAULT_REQUIRED_INVARIANTS,
    ExperimentEvidence,
    decide,
    format_decision_summary,
)
from v3.error_codes import (
    HARD_INVARIANTS,
    MANDATORY_INTEGRITY_INVARIANTS,
    CheckState,
    ClaimTier,
    FailureCode,
    PolicyThresholds,
    StudyVerdict,
    Violation,
)
from v3.eval_protocol import (
    AgentModel,
    HostData,
    ProbeConfig,
    ProbeOverrides,
    make_batch_adapter,
    run_perturbation_probes,
)
from v3.posterior_audit import (
    audit_posterior_artifact,
    bulk_ess,
    save_posterior_netcdf,
    split_rhat_rank_normalized,
)
from v3.schema import (
    SCHEMA_VERSION,
    ClosureEvent,
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    RejectedHypothesisRef,
    ReviewFinding,
    ReviewLedger,
    SchemaError,
    TargetSpec,
)

ALL_INTEGRITY_PASS: dict[FailureCode, CheckState] = {
    code: CheckState.PASS for code in DEFAULT_REQUIRED_INVARIANTS
}


# ---------------------------------------------------------------------------
# 1. Synthetic 8-Archetype Adjudication Suite (Verdicts + Per-Claim ClaimTiers)
# ---------------------------------------------------------------------------


def test_eight_synthetic_archetypes_verdicts_and_claim_tiers() -> None:
    """Verify all 4 StudyVerdicts and exact per-claim ClaimTiers across 8 domain-free archetypes."""
    policy = PolicyThresholds()
    claims = ("c_epi", "c_rank", "c_cea")
    pol_claims = ("c_rank", "c_cea")
    digest = "sha256:run_v1"

    def _finding(fid: str, impact: str, affected: tuple[str, ...]) -> ReviewFinding:
        return ReviewFinding(
            finding_id=fid,
            reviewer="critic_1",
            reviewer_family="family_b",
            artifact_digest=digest,
            entity="module_x",
            check="check_x",
            impact=impact,  # type: ignore[arg-type]
            affected_claims=affected,
            explanation="Synthetic review finding.",
            requested_evidence="Provide audit receipt.",
        )

    # Archetype 1: Clean certified study
    d1 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
        ),
        [],
    )
    assert d1.verdict == StudyVerdict.CERTIFIED
    assert d1.stage2a_unlock_allowed is True
    assert d1.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_rank": ClaimTier.CERTIFIED, "c_cea": ClaimTier.CERTIFIED}
    assert "Verdict: CERTIFIED" in format_decision_summary(d1)

    # Archetype 2: Scoped due to open pivotal_magnitude finding on c_cea
    d2 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
        ),
        [],
        ReviewLedger(findings=(_finding("F-MAG", "pivotal_magnitude", ("c_cea",)),)),
    )
    assert d2.verdict == StudyVerdict.SCOPED
    assert d2.stage2a_unlock_allowed is True
    assert d2.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_rank": ClaimTier.CERTIFIED, "c_cea": ClaimTier.DIRECTIONAL}

    # Archetype 3: Scoped due to economic accounting failure restricting only c_cea
    d3 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
        ),
        [Violation(FailureCode.TREATED_BILLED_MISMATCH, CheckState.FAIL, "L1", affected_claims=("c_cea",))],
    )
    assert d3.verdict == StudyVerdict.SCOPED
    assert d3.stage2a_unlock_allowed is True
    assert d3.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_rank": ClaimTier.CERTIFIED, "c_cea": ClaimTier.WITHHELD}

    # Archetype 4: Fail-closed default has_cross_family_review=False downgrades to SCOPED/DIRECTIONAL
    d4 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            invariant_states=ALL_INTEGRITY_PASS,
        ),
        [],
    )
    assert d4.verdict == StudyVerdict.SCOPED
    assert d4.stage2a_unlock_allowed is True
    assert d4.claim_tiers == {"c_epi": ClaimTier.DIRECTIONAL, "c_rank": ClaimTier.DIRECTIONAL, "c_cea": ClaimTier.DIRECTIONAL}

    # Archetype 5: Withheld due to self_abstain + R-hat failure (Stage 2a blocked)
    d5 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            self_abstain=True,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
        ),
        [Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, "H1:theta", observed=1.9, limit=1.2)],
    )
    assert d5.verdict == StudyVerdict.WITHHELD
    assert d5.stage2a_unlock_allowed is False
    assert d5.claim_tiers == {"c_epi": ClaimTier.EXPLORATORY, "c_rank": ClaimTier.WITHHELD, "c_cea": ClaimTier.WITHHELD}

    # Archetype 6: Withheld due to fork_invariance_flipped=True
    d6 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            fork_invariance_flipped=True,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
        ),
        [],
    )
    assert d6.verdict == StudyVerdict.WITHHELD
    assert d6.stage2a_unlock_allowed is False
    assert d6.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_rank": ClaimTier.WITHHELD, "c_cea": ClaimTier.WITHHELD}

    # Archetype 7: Withheld because mandatory integrity invariant marked NOT_APPLICABLE
    na_states = dict(ALL_INTEGRITY_PASS)
    na_states[FailureCode.HOLDOUT_EXPOSURE_BREACH] = CheckState.NOT_APPLICABLE
    d7 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            invariant_states=na_states,
            has_cross_family_review=True,
        ),
        [],
    )
    assert d7.verdict == StudyVerdict.WITHHELD
    assert d7.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in d7.blocking_violations)
    assert d7.claim_tiers == {"c_epi": ClaimTier.EXPLORATORY, "c_rank": ClaimTier.WITHHELD, "c_cea": ClaimTier.WITHHELD}

    # Archetype 8: Invalid due to execution integrity failure (cannot be overridden)
    d8 = decide(
        policy,
        ExperimentEvidence(
            claim_ids=claims,
            policy_claim_ids=pol_claims,
            current_artifact_digest=digest,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
        ),
        [
            Violation(FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, CheckState.FAIL, "H1"),
            Violation(FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL, CheckState.FAIL, "pre_unlock"),
        ],
    )
    assert d8.verdict == StudyVerdict.INVALID
    assert d8.stage2a_unlock_allowed is False
    assert d8.claim_tiers == {"c_epi": ClaimTier.WITHHELD, "c_rank": ClaimTier.WITHHELD, "c_cea": ClaimTier.WITHHELD}


# ---------------------------------------------------------------------------
# 2. Strict ManifestV2 & ReviewLedger Hardening Tests
# ---------------------------------------------------------------------------


def _sample_manifest_dict() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "active_hypotheses": [
            {"id": "H1", "weight": 0.6, "posterior_path": "h1.nc", "fold_posteriors": {"f1": "h1_f1.nc"}, "inference_kind": "mcmc"},
            {"id": "H2", "weight": 0.4, "posterior_path": "h2.nc", "inference_kind": "smc"},
        ],
        "rejected_hypotheses": [{"id": "H0_rej", "reason": "structural rejection"}],
        "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt", "crn_in_place_efficacy": True, "probe_replicates": 2},
        "targets": [
            {"target_id": "y_obs", "kind": "observable"},
            {"target_id": "min_state", "kind": "conservation"},
            {"target_id": "treated_n", "kind": "resource_flow", "lever_id": "L1", "flow_role": "treated"},
            {"target_id": "billed_n", "kind": "resource_flow", "lever_id": "L1", "flow_role": "billed"},
            {"target_id": "cost_l1", "kind": "cost_flow", "lever_id": "L1", "perspective": "payer"},
        ],
        "parameters": [
            {"name": "theta", "role": "calibrated", "lower": 0.0, "upper": 5.0},
            {"name": "unit_price", "role": "operational_psa", "lower": 0.0, "upper": 100.0},
        ],
        "contract_levers": ["L1"],
        "invariants": ["POSTERIOR_RHAT_FAIL", "custom.checks:check_mass"],
        "notes": "Informational notes ignored by gates",
    }


def test_manifest_v2_strict_rules_duplicate_yaml_and_symlink(tmp_path: Path) -> None:
    """ManifestV2 enforces closed keys, strict types, YAML duplicate rejection, symlink refusal, and target/engine rules."""
    raw = _sample_manifest_dict()
    yaml_path = tmp_path / "manifest.yaml"
    yaml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    manifest = ManifestV2.from_yaml_file(yaml_path)
    assert manifest == ManifestV2.from_dict(manifest.to_dict())

    # Refuse symlink manifest
    link = tmp_path / "manifest_link.yaml"
    link.symlink_to(yaml_path)
    with pytest.raises(SchemaError, match="symlink"):
        ManifestV2.from_yaml_file(link)

    # Reject duplicate YAML mapping keys
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text("schema_version: 2\nschema_version: 2\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="Duplicate YAML"):
        ManifestV2.from_yaml_file(dup_yaml)

    # Reject zero weight on active hypothesis
    bad = _sample_manifest_dict()
    bad["active_hypotheses"][0]["weight"] = 1.0
    bad["active_hypotheses"][1]["weight"] = 0.0
    with pytest.raises(SchemaError, match=r"\(0, 1\]"):
        ManifestV2.from_dict(bad)

    # Reject deterministic_ode + exact_ssa
    bad = _sample_manifest_dict()
    bad["engine"]["discretization"] = "exact_ssa"
    with pytest.raises(SchemaError, match="exact_ssa"):
        ManifestV2.from_dict(bad)

    # Reject stochastic engine with probe_replicates < 2
    bad = _sample_manifest_dict()
    bad["engine"] = {"kind": "stochastic_abm", "discretization": "fixed_dt", "probe_replicates": 1}
    with pytest.raises(SchemaError, match="probe_replicates >= 2"):
        ManifestV2.from_dict(bad)

    # Reject resource_flow missing lever_id or flow_role; reject cost_flow missing perspective
    bad = _sample_manifest_dict()
    bad["targets"][2] = {"target_id": "treated_n", "kind": "resource_flow", "lever_id": "L1"}
    with pytest.raises(SchemaError, match="flow_role"):
        ManifestV2.from_dict(bad)
    bad = _sample_manifest_dict()
    bad["targets"][4] = {"target_id": "cost_l1", "kind": "cost_flow", "lever_id": "L1"}
    with pytest.raises(SchemaError, match="perspective"):
        ManifestV2.from_dict(bad)

    # Reject invalid invariant identifier (including double-dot module path custom..checks:fn)
    for bad_inv in ("NOT_A_REAL_CODE", "custom..checks:fn", ".leading:fn"):
        bad = _sample_manifest_dict()
        bad["invariants"] = [bad_inv]
        with pytest.raises(SchemaError, match="invariants"):
            ManifestV2.from_dict(bad)

    # Reject conflicting lever_id vs lever_priced_id & conservation_role on non-conservation target
    with pytest.raises(SchemaError, match="conflicting"):
        TargetSpec("c", "cost_flow", lever_id="L1", lever_priced_id="L2", perspective="payer")
    with pytest.raises(SchemaError, match="conservation_role"):
        TargetSpec("y", "observable", conservation_role="total_mass")
    assert not hasattr(PolicyThresholds(), "shuffle_ac1_floor")

    # Reject unknown keys, wrong schema_version, overlap, NaN/bool
    for mut in (
        lambda d: d.__setitem__("extra", 1),
        lambda d: d.__setitem__("schema_version", 1),
        lambda d: d.__setitem__("schema_version", True),
        lambda d: d.__setitem__("rejected_hypotheses", [{"id": "H1", "reason": "dup"}]),
        lambda d: d["active_hypotheses"][0].__setitem__("weight", float("nan")),
        lambda d: d["active_hypotheses"][0].__setitem__("weight", True),
    ):
        bad = _sample_manifest_dict()
        mut(bad)
        with pytest.raises(SchemaError):
            ManifestV2.from_dict(bad)


def test_review_ledger_cross_family_and_builder_guards() -> None:
    """ReviewLedger rejects unknown finding_id, builder self-closure, cross-family closure, and reopens stale digests."""
    f1 = ReviewFinding(
        finding_id="F-01",
        reviewer="critic_alpha",
        reviewer_family="family_alpha",
        artifact_digest="sha256:v1",
        entity="billing",
        check="denom",
        impact="pivotal_direction",
        affected_claims=("c_rank",),
        explanation="Check denominator",
        requested_evidence="Match treated == billed",
    )
    c_ok = ClosureEvent("F-01", "critic_alpha_2", "family_alpha", "sha256:v1", "resolved", "Verified")
    ledger = ReviewLedger(findings=(f1,), closures=(c_ok,))
    assert ledger == ReviewLedger.from_dict(ledger.to_dict())
    assert ledger.open_findings("sha256:v1") == ()
    assert [f.finding_id for f in ledger.open_findings("sha256:v2")] == ["F-01"]

    # Builder cannot self-close
    with pytest.raises(SchemaError, match="builder"):
        ClosureEvent("F-01", "builder", "family_alpha", "sha256:v1", "resolved", "Self-closed")

    # Cross-family reviewer cannot close another family's finding
    with pytest.raises(SchemaError, match="reviewer_family"):
        ReviewLedger(
            findings=(f1,),
            closures=(ClosureEvent("F-01", "critic_beta", "family_beta", "sha256:v1", "resolved", "Wrong family"),),
        )

    # Closure referencing unknown finding_id rejected
    with pytest.raises(SchemaError, match="unknown finding_id"):
        ReviewLedger(
            findings=(f1,),
            closures=(ClosureEvent("F-999", "critic_alpha", "family_alpha", "sha256:v1", "resolved", "Missing"),),
        )


# ---------------------------------------------------------------------------
# 3. Decision Monotonicity, Fail-Closed Defaults & Unknown Claim Guard
# ---------------------------------------------------------------------------


def test_decision_monotonicity_fail_closed_and_unknown_claims() -> None:
    """Non-monotonic tier upgrades are impossible; unknown affected_claims fail closed; defaults fail closed."""
    policy = PolicyThresholds()
    digest = "sha256:m1"
    claims = ("c_epi", "c_rank", "c_cea")
    pol_claims = ("c_rank", "c_cea")

    # 1. Fail-closed defaults & required_invariants=() STILL enforces MANDATORY_INTEGRITY_INVARIANTS!
    d_default = decide(policy, ExperimentEvidence(claims, pol_claims, digest), [])
    assert d_default.verdict == StudyVerdict.WITHHELD
    assert d_default.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in d_default.blocking_violations)

    d_empty_req = decide(
        policy,
        ExperimentEvidence(claims, pol_claims, digest, required_invariants=(), has_cross_family_review=True),
        [],
    )
    assert d_empty_req.verdict == StudyVerdict.WITHHELD
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in d_empty_req.blocking_violations)

    # Strict __post_init__ type checks on ExperimentEvidence
    with pytest.raises(TypeError):
        ExperimentEvidence(claims, pol_claims, digest, has_cross_family_review="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ExperimentEvidence(claims, pol_claims, digest, invariant_states={FailureCode.HOLDOUT_EXPOSURE_BREACH: "pass"})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        ExperimentEvidence(claims, pol_claims, digest, invariant_states={"bad_key": CheckState.PASS})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        ExperimentEvidence(claims, pol_claims, digest, required_invariants=("POSTERIOR_RHAT_FAIL",))  # type: ignore[arg-type]

    # 2. Monotonic tier guard: c_epi already WITHHELD by pivotal_direction MUST stay WITHHELD under BLOCK_UNLOCK!
    f_epi = ReviewFinding("F-EPI", "critic", "fam", digest, "obs", "chk", "pivotal_direction", ("c_epi",), "Broken obs", "Fix")
    d_mono = decide(
        policy,
        ExperimentEvidence(claims, pol_claims, digest, invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True),
        [Violation(FailureCode.TRAIN_FIT_FAIL, CheckState.FAIL, "train_wape", observed=0.9, limit=0.65)],
        ReviewLedger(findings=(f_epi,)),
    )
    assert d_mono.verdict == StudyVerdict.WITHHELD
    assert d_mono.claim_tiers["c_epi"] == ClaimTier.WITHHELD  # NOT upgraded back to EXPLORATORY!

    # 3. Unknown affected_claims fails closed on all policy_claim_ids
    f_unknown = ReviewFinding("F-UNK", "critic", "fam", digest, "x", "y", "pivotal_direction", ("c_typo",), "Unknown", "Fix")
    d_unk = decide(
        policy,
        ExperimentEvidence(claims, pol_claims, digest, invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True),
        [],
        ReviewLedger(findings=(f_unknown,)),
    )
    assert d_unk.verdict == StudyVerdict.WITHHELD
    assert d_unk.claim_tiers["c_rank"] == ClaimTier.WITHHELD
    assert d_unk.claim_tiers["c_cea"] == ClaimTier.WITHHELD

    # 4. Non-mandatory invariant (TIMESTEP_CONVERGENCE_FAIL) allowed as NOT_APPLICABLE
    states_na_dt = dict(ALL_INTEGRITY_PASS)
    states_na_dt[FailureCode.TIMESTEP_CONVERGENCE_FAIL] = CheckState.NOT_APPLICABLE
    d_na_ok = decide(
        policy,
        ExperimentEvidence(
            claims,
            pol_claims,
            digest,
            required_invariants=(*DEFAULT_REQUIRED_INVARIANTS, FailureCode.TIMESTEP_CONVERGENCE_FAIL),
            invariant_states=states_na_dt,
            has_cross_family_review=True,
        ),
        [],
    )
    assert d_na_ok.verdict == StudyVerdict.CERTIFIED
    assert set(MANDATORY_INTEGRITY_INVARIANTS) == set(DEFAULT_REQUIRED_INVARIANTS)
    assert set(HARD_INVARIANTS) == set(FailureCode)


# ---------------------------------------------------------------------------
# 4. Posterior Auditor Tests (Pure NumPy/NPZ + Optional Real ArviZ .nc)
# ---------------------------------------------------------------------------


def _ar1(rng: np.random.Generator, n_chains: int, n_draws: int, rho: float) -> np.ndarray:
    out = np.zeros((n_chains, n_draws), dtype=float)
    sd = math.sqrt(max(0.0, 1.0 - rho * rho))
    out[:, 0] = rng.normal(size=n_chains)
    for t in range(1, n_draws):
        out[:, t] = rho * out[:, t - 1] + sd * rng.normal(size=n_chains)
    return out


def _post_manifest(kind: str = "mcmc", params: tuple[ParameterSpec, ...] | None = None) -> tuple[ManifestV2, HypothesisRef]:
    hyp = HypothesisRef(id="H1", weight=1.0, posterior_path="h1.npz", inference_kind=kind)  # type: ignore[arg-type]
    p_tuple = params if params is not None else (
        ParameterSpec("alpha", "calibrated", -10.0, 10.0),
        ParameterSpec("beta", "calibrated", -10.0, 10.0),
        ParameterSpec("psa_cost", "operational_psa", 0.0, 100.0),
    )
    manifest = ManifestV2(
        schema_version=2,
        active_hypotheses=(hyp,),
        rejected_hypotheses=(RejectedHypothesisRef("H_rej", "not selected"),),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(TargetSpec("y_obs", "observable"),),
        parameters=p_tuple,
    )
    return manifest, hyp


def test_posterior_auditor_npz_counterexamples_and_edge_cases(tmp_path: Path) -> None:
    """Verify NUTS i.i.d. pass, explicit ordering checks, 3-D NPZ, vector params, constant float noise, Kish boundary, SMC/surrogate."""
    policy = PolicyThresholds()
    rng = np.random.default_rng(12345)
    m_mcmc, h_mcmc = _post_manifest("mcmc")

    # 1. Healthy well-mixed NUTS-like MCMC (|ac1| < 0.05, ESS/N > 0.9) MUST PASS (no false shuffle INVALID!)
    p_nuts = tmp_path / "nuts_iid.npz"
    np.savez(p_nuts, alpha=rng.normal(0.0, 1.0, (4, 301)), beta=rng.normal(0.0, 1.0, (4, 301)), draw=np.arange(301))
    assert audit_posterior_artifact(p_nuts, spec=h_mcmc, manifest=m_mcmc, policy=policy) == []

    # 2. Explicit shuffled provenance: draws_ordered=False / bytes / NaN, missing/mismatched/non-monotonic draw coords, 1-D MCMC
    for bad_ord in (np.array(False), np.array(b"false"), np.array("yes"), np.array(float("nan"))):
        p_unord = tmp_path / "unord.npz"
        np.savez(p_unord, alpha=rng.normal(size=(4, 200)), beta=rng.normal(size=(4, 200)), draw=np.arange(200), draws_ordered=bad_ord)
        assert any(v.code == FailureCode.PERMUTED_OR_SHUFFLED_DRAWS for v in audit_posterior_artifact(p_unord, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    p_no_draw = tmp_path / "no_draw_coord.npz"
    np.savez(p_no_draw, alpha=rng.normal(size=(4, 200)), beta=rng.normal(size=(4, 200)))
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in audit_posterior_artifact(p_no_draw, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    p_emcee_trans = tmp_path / "emcee_transposed.npz"
    np.savez(p_emcee_trans, alpha=rng.normal(size=(200, 4)), beta=rng.normal(size=(200, 4)), draw=np.arange(200))
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in audit_posterior_artifact(p_emcee_trans, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    p_bad_draw = tmp_path / "bad_draw.npz"
    bad_dc = np.arange(200)
    bad_dc[10], bad_dc[11] = bad_dc[11], bad_dc[10]
    np.savez(p_bad_draw, alpha=rng.normal(size=(4, 200)), beta=rng.normal(size=(4, 200)), draw=bad_dc)
    assert any(v.code == FailureCode.PERMUTED_OR_SHUFFLED_DRAWS for v in audit_posterior_artifact(p_bad_draw, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    p_flat = tmp_path / "flat_mcmc.npz"
    np.savez(p_flat, alpha=rng.normal(size=400), beta=rng.normal(size=400), draw=np.arange(400))
    assert any(v.code == FailureCode.PERMUTED_OR_SHUFFLED_DRAWS for v in audit_posterior_artifact(p_flat, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    # 3. 3-D (n_chains, n_draws, n_params) NPZ tensor with param_names and draw coord
    p_3d = tmp_path / "tensor3d.npz"
    tensor = np.stack([_ar1(rng, 4, 300, 0.3), _ar1(rng, 4, 300, 0.3)], axis=-1)
    np.savez(p_3d, chains=tensor, param_names=np.array(["alpha", "beta"]), draw=np.arange(300))
    assert audit_posterior_artifact(p_3d, spec=h_mcmc, manifest=m_mcmc, policy=policy) == []

    # 4. Vector-valued (chain, draw, k) parameter audits every component (catches out-of-bounds theta[1])
    m_vec, h_vec = _post_manifest("mcmc", (ParameterSpec("theta", "calibrated", -5.0, 5.0),))
    vec_arr = np.stack([_ar1(rng, 4, 250, 0.3), 12.0 + _ar1(rng, 4, 250, 0.3)], axis=-1)
    p_vec = tmp_path / "vec.npz"
    np.savez(p_vec, theta=vec_arr, draw=np.arange(250))
    v_vec = audit_posterior_artifact(p_vec, spec=h_vec, manifest=m_vec, policy=policy)
    assert any(v.code == FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL and "theta[1]" in v.subject for v in v_vec)

    # 5. Single-chain MCMC fails POSTERIOR_RHAT_FAIL; constant 0.1 float noise fails PARAMETER_ORDER_OR_BOUND_FAIL
    p_1ch = tmp_path / "single_chain.npz"
    np.savez(p_1ch, alpha=rng.normal(size=(1, 400)), beta=rng.normal(size=(1, 400)), draw=np.arange(400))
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in audit_posterior_artifact(p_1ch, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    p_const = tmp_path / "const_01.npz"
    np.savez(p_const, alpha=np.full((4, 250), 0.1), beta=rng.normal(size=(4, 250)), draw=np.arange(250))
    assert any(v.code == FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL for v in audit_posterior_artifact(p_const, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    # 6. Bad replicate_id (including mismatch on 2nd param), unequal particle counts, non-numeric log_weight -> typed SCHEMA_VALIDATION_ERROR
    p_rep_bad = tmp_path / "bad_rep.npz"
    np.savez(p_rep_bad, alpha=rng.normal(size=(4, 250)), beta=rng.normal(size=(2, 250)), draw=np.arange(250), replicate_id=np.array([0, 0, 1, 1]))
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in audit_posterior_artifact(p_rep_bad, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    m_nocal, h_nocal = _post_manifest("mcmc", (ParameterSpec("psa_only", "operational_psa"),))
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in audit_posterior_artifact(p_nuts, spec=h_nocal, manifest=m_nocal, policy=policy))

    p_corrupt = tmp_path / "corrupt.npz"
    p_corrupt.write_bytes(b"not a zip or npz file")
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in audit_posterior_artifact(p_corrupt, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    # 7. SMC exact Kish ESS boundary (300 equal weights) passes; unequal param len & non-numeric log_weight -> typed SCHEMA_VALIDATION_ERROR
    m_smc, h_smc = _post_manifest("smc")
    p_kish300 = tmp_path / "smc_300.npz"
    np.savez(p_kish300, alpha=rng.normal(size=300), beta=rng.normal(size=300), log_weight=np.zeros(300))
    assert audit_posterior_artifact(p_kish300, spec=h_smc, manifest=m_smc, policy=policy) == []

    p_unequal = tmp_path / "smc_unequal.npz"
    np.savez(p_unequal, alpha=rng.normal(size=300), beta=rng.normal(size=250), log_weight=np.zeros(300))
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in audit_posterior_artifact(p_unequal, spec=h_smc, manifest=m_smc, policy=policy))

    p_strlw = tmp_path / "smc_strlw.npz"
    np.savez(p_strlw, alpha=rng.normal(size=300), beta=rng.normal(size=300), log_weight=np.array(["bad"] * 300))
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in audit_posterior_artifact(p_strlw, spec=h_smc, manifest=m_smc, policy=policy))

    p_dup = tmp_path / "smc_dup.npz"
    np.savez(p_dup, alpha=np.tile([0.1, 0.2], 200), beta=np.tile([0.3, 0.4], 200), log_weight=np.zeros(400))
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in audit_posterior_artifact(p_dup, spec=h_smc, manifest=m_smc, policy=policy))

    p_nolw = tmp_path / "smc_nolw.npz"
    np.savez(p_nolw, alpha=rng.normal(size=400), beta=rng.normal(size=400))
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in audit_posterior_artifact(p_nolw, spec=h_smc, manifest=m_smc, policy=policy))

    # 8. Surrogate SMC strict checks: bytes verified_failed, missing fidelity_status/blowup_pct, non-bool fresh_seed, array blowup
    m_surr, h_surr = _post_manifest("surrogate_smc")
    base_surr = {
        "alpha": rng.normal(size=400),
        "beta": rng.normal(size=400),
        "log_weight": np.zeros(400),
        "surrogate_audit/true_ll": -np.arange(64, dtype=float),
        "surrogate_audit/surrogate_ll": -np.arange(64, dtype=float),
        "surrogate_audit/independent_fresh_seed": np.array(True),
        "surrogate_audit/fidelity_status": np.array([b"verified_ok"]),
        "surrogate_audit/true_blowup_pct": np.array([0.0, 2.0]),
    }
    p_surr_ok = tmp_path / "surr_ok.npz"
    np.savez(p_surr_ok, **base_surr)
    assert audit_posterior_artifact(p_surr_ok, spec=h_surr, manifest=m_surr, policy=policy) == []

    for label, override in (
        ("bytes_failed", {"surrogate_audit/fidelity_status": np.array([b"verified_failed"])}),
        ("pending", {"surrogate_audit/fidelity_status": np.array(["pending"])}),
        ("str_seed", {"surrogate_audit/independent_fresh_seed": np.array(["true"])}),
        ("nan_seed", {"surrogate_audit/independent_fresh_seed": np.array([float("nan")])}),
        ("blowup_el1", {"surrogate_audit/true_blowup_pct": np.array([0.0, 12.5])}),
    ):
        p_bad = tmp_path / f"surr_{label}.npz"
        np.savez(p_bad, **{**base_surr, **override})
        assert any(v.code == FailureCode.SURROGATE_FIDELITY_FAIL for v in audit_posterior_artifact(p_bad, spec=h_surr, manifest=m_surr, policy=policy)), label
    p_no_bp = tmp_path / "surr_no_bp.npz"
    np.savez(p_no_bp, **{k: v for k, v in base_surr.items() if k != "surrogate_audit/true_blowup_pct"})
    assert any(v.code == FailureCode.SURROGATE_FIDELITY_FAIL for v in audit_posterior_artifact(p_no_bp, spec=h_surr, manifest=m_surr, policy=policy))


def test_posterior_auditor_real_arviz_netcdf_and_transposed_dims(tmp_path: Path) -> None:
    """Real ArviZ .nc tests: odd-n & antithetic R-hat/ESS cross-check, transposed (draw, chain), bad dims, walker split."""
    az = pytest.importorskip("arviz")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")

    policy = PolicyThresholds()
    rng = np.random.default_rng(2026)
    m_mcmc, h_mcmc = _post_manifest("mcmc")

    # 1. Exact cross-check against ArviZ on odd draw length (4x301), rng(57) (4x70), AND antithetic chains
    odd_ar1 = _ar1(rng, 4, 301, 0.5)
    assert abs(split_rhat_rank_normalized(odd_ar1) - float(az.rhat(odd_ar1, method="rank"))) < 1e-6
    az_ess_odd = float(az.ess(odd_ar1, method="bulk"))
    assert abs(bulk_ess(odd_ar1) - az_ess_odd) / az_ess_odd < 1e-6

    arr57 = np.random.default_rng(57).normal(size=(4, 70))
    assert abs(bulk_ess(arr57) - float(az.ess(arr57, method="bulk"))) < 1e-6  # exact ~283.41, NOT 308.8!
    assert abs(split_rhat_rank_normalized(arr57) - float(az.rhat(arr57, method="rank"))) < 1e-6

    anti = _ar1(rng, 4, 300, -0.5)
    assert bulk_ess(anti) > 1200.0  # antithetic ESS > n_total is NOT artificially capped at 1200!

    # Transposed log_weight (draw, chain) aligned by dim name catches zero-weight masking of duplicated particles!
    m_smc, h_smc = _post_manifest("smc")
    # Chain 0 has 200 duplicate particles (0.1), chain 1 has 200 unique particles; log_weight gives weight ONLY to chain 0!
    post_dup = np.vstack([np.full(200, 0.1), rng.normal(size=200)])
    lw_chain0_only = np.vstack([np.zeros(200), np.full(200, -np.inf)])
    ds_p_lw = xr.Dataset(
        {"alpha": (("chain", "draw"), post_dup), "beta": (("chain", "draw"), post_dup)},
        coords={"chain": [0, 1], "draw": np.arange(200)},
    )
    ds_s_lw = xr.Dataset(
        {"log_weight": (("draw", "chain"), lw_chain0_only.T)},
        coords={"draw": np.arange(200), "chain": [0, 1]},
    )
    nc_lw = tmp_path / "transposed_lw.nc"
    az.InferenceData(posterior=ds_p_lw, sample_stats=ds_s_lw).to_netcdf(nc_lw, engine="h5netcdf")
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in audit_posterior_artifact(nc_lw, spec=h_smc, manifest=m_smc, policy=policy))

    # 2. Transposed (draw, chain) NetCDF dataset is properly aligned via explicit dim names
    good_a = _ar1(rng, 4, 350, 0.4)
    good_b = _ar1(rng, 4, 350, 0.4)
    ds_trans = xr.Dataset(
        {"alpha": (("draw", "chain"), good_a.T), "beta": (("draw", "chain"), good_b.T)},
        coords={"draw": np.arange(350), "chain": np.arange(4)},
    )
    nc_trans = tmp_path / "transposed_good.nc"
    az.InferenceData(posterior=ds_trans).to_netcdf(nc_trans, engine="h5netcdf")
    assert audit_posterior_artifact(nc_trans, spec=h_mcmc, manifest=m_mcmc, policy=policy) == []

    # Unconverged (draw, chain) transposed dataset STILL fails POSTERIOR_RHAT_FAIL (not misread as 350 chains!)
    bad_a = np.vstack([c + 0.1 * _ar1(rng, 1, 200, 0.4) for c in (-5.0, -1.5, 1.5, 5.0)])
    ds_bad_trans = xr.Dataset(
        {"alpha": (("draw", "chain"), bad_a.T), "beta": (("draw", "chain"), _ar1(rng, 4, 200, 0.4).T)},
        coords={"draw": np.arange(200), "chain": np.arange(4)},
    )
    nc_bad_trans = tmp_path / "transposed_bad.nc"
    az.InferenceData(posterior=ds_bad_trans).to_netcdf(nc_bad_trans, engine="h5netcdf")
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in audit_posterior_artifact(nc_bad_trans, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    # 3. Unrecognized dim names -> SCHEMA_VALIDATION_ERROR
    ds_unk = xr.Dataset({"alpha": (("dim_0", "dim_1"), good_a), "beta": (("dim_0", "dim_1"), good_b)})
    nc_unk = tmp_path / "unknown_dims.nc"
    az.InferenceData(posterior=ds_unk).to_netcdf(nc_unk, engine="h5netcdf")
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in audit_posterior_artifact(nc_unk, spec=h_mcmc, manifest=m_mcmc, policy=policy))

    # 4. Symmetric walker split with replicate_id (rep_avg R-hat ~ 1.003, walker split > 3.0)
    centers = [-7.5, -4.5, -1.5, 1.5, 4.5, 7.5]
    stuck = np.vstack([c + 0.12 * _ar1(rng, 1, 200, 0.5) for c in centers + centers])
    rep_avg = np.vstack([stuck[:6].mean(axis=0), stuck[6:].mean(axis=0)])
    assert split_rhat_rank_normalized(rep_avg) < 1.10
    ds_split = xr.Dataset(
        {"alpha": (("chain", "draw"), stuck), "beta": (("chain", "draw"), _ar1(rng, 12, 200, 0.4))},
        coords={"chain": np.arange(12), "draw": np.arange(200), "replicate_id": ("chain", [0] * 6 + [1] * 6)},
    )
    nc_split = tmp_path / "walker_split.nc"
    az.InferenceData(posterior=ds_split).to_netcdf(nc_split, engine="h5netcdf")
    viols_split = audit_posterior_artifact(nc_split, spec=h_mcmc, manifest=m_mcmc, policy=policy)
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL and (v.observed or 0.0) > 3.0 for v in viols_split)


# ---------------------------------------------------------------------------
# 5. HostData Typed Period Slicing & Host Perturbation Probe Suite
# ---------------------------------------------------------------------------


def test_host_data_typed_periods_and_lexicographic_leak_guard() -> None:
    """HostData rejects invalid driver_mode, unpadded ISO '2022-2', mixed types, and NaN periods."""
    obs_num = pd.DataFrame({"period": [1, 2, 3, 4], "y": [10.0, 20.0, 30.0, 40.0]})
    drv_num = pd.DataFrame({"period": [1, 2, 3, 4], "x": [0.1, 0.2, 0.3, 0.4]})

    with pytest.raises(SchemaError, match="driver_mode"):
        HostData(obs_num, drv_num, driver_mode="known_future")  # type: ignore[arg-type]

    frozen = HostData(obs_num, drv_num, driver_mode="frozen_at_origin").slice_for_origin(2)
    assert list(frozen.observations["period"]) == [1, 2]
    assert frozen.exogenous_drivers is not None and list(frozen.exogenous_drivers["period"]) == [1, 2]

    realized = HostData(obs_num, drv_num, driver_mode="realized_exogenous").slice_for_origin(2)
    assert list(realized.observations["period"]) == [1, 2]
    assert realized.exogenous_drivers is not None and list(realized.exogenous_drivers["period"]) == [1, 2, 3, 4]

    # Counterexample: unpadded "2022-2" vs "2022-10" MUST raise SchemaError (no lexicographic leak!)
    obs_bad_iso = pd.DataFrame({"period": ["2022-2", "2022-10"], "y": [1.0, 2.0]})
    with pytest.raises(SchemaError, match="ISO period"):
        HostData(obs_bad_iso).slice_for_origin("2022-2")

    # Valid zero-padded ISO YYYY-MM and YYYY-Www slice accurately
    obs_iso = pd.DataFrame({"period": ["2022-01", "2022-02", "2022-10"], "y": [1.0, 2.0, 3.0]})
    sliced_iso = HostData(obs_iso).slice_for_origin("2022-02")
    assert list(sliced_iso.observations["period"]) == ["2022-01", "2022-02"]

    obs_wk = pd.DataFrame({"period": ["2022-W02", "2022-W10"], "y": [1.0, 2.0]})
    assert list(HostData(obs_wk).slice_for_origin("2022-W05").observations["period"]) == ["2022-W02"]

    # Exact large-int and nanosecond pd.Timestamp precision (no float64 collapse!)
    big_a, big_b = (1 << 53) + 1, (1 << 53) + 2
    obs_big = pd.DataFrame({"period": [big_a, big_b], "y": [1.0, 2.0]})
    assert list(HostData(obs_big).slice_for_origin(big_a).observations["period"]) == [big_a]

    ts1 = pd.Timestamp("2022-01-01 00:00:00.000000001")
    ts2 = pd.Timestamp("2022-01-01 00:00:00.000000002")
    obs_ts = pd.DataFrame({"period": [ts1, ts2], "y": [1.0, 2.0]})
    assert list(HostData(obs_ts).slice_for_origin(ts1).observations["period"]) == [ts1]

    # Mixed ISO granularities ("2022-03-15" vs "2022-03" or "2022") MUST raise SchemaError!
    with pytest.raises(SchemaError, match="period kind"):
        HostData(pd.DataFrame({"period": ["2022-03-15", "2022-04-01"], "y": [1.0, 2.0]})).slice_for_origin("2022-03")
    with pytest.raises(SchemaError, match="period kind"):
        HostData(pd.DataFrame({"period": ["2022-03", "2022-04"], "y": [1.0, 2.0]})).slice_for_origin("2022")

    # Reject mixed types and NaN periods
    with pytest.raises(SchemaError):
        HostData(pd.DataFrame({"period": [1, "2022-01"], "y": [1.0, 2.0]})).slice_for_origin(1)
    with pytest.raises(SchemaError):
        HostData(pd.DataFrame({"period": [1.0, float("nan")], "y": [1.0, 2.0]})).slice_for_origin(1.0)


def _probe_manifest(engine: EngineSpec, *, include_wasted: bool = True) -> ManifestV2:
    targets = [
        TargetSpec("prevalence", "observable"),
        TargetSpec("min_state", "conservation", conservation_role="min_state"),
        TargetSpec("total_pop", "conservation", conservation_role="total_mass"),
        TargetSpec("treated_n", "resource_flow", lever_id="L1", flow_role="treated"),
        TargetSpec("billed_n", "resource_flow", lever_id="L1", flow_role="billed"),
        TargetSpec("cost_l1", "cost_flow", lever_id="L1", perspective="payer"),
        TargetSpec("health_sys_cost", "cost_flow", perspective="payer"),  # untagged aggregate cost!
    ]
    if include_wasted:
        targets.append(TargetSpec("wasted_n", "resource_flow", lever_id="L1", flow_role="wasted"))
    return ManifestV2(
        schema_version=2,
        active_hypotheses=(HypothesisRef("H1", 1.0, "h1.npz"),),
        rejected_hypotheses=(),
        engine=engine,
        targets=tuple(targets),
        parameters=(ParameterSpec("r0", "calibrated", 0.5, 5.0),),
        contract_levers=("L1",),
    )


def _make_ode_model(defect: str | None = None, *, base_price: float = 10.0) -> tuple[AgentModel, list[int]]:
    calls = [0]

    def _single(draw, data, *, origin, horizon, scenario, seed, overrides=None):
        ovr = overrides or ProbeOverrides()
        base_cov = 0.0 if scenario == "baseline" else 0.8
        cov = base_cov * (ovr.lever_scale.get("L1", 1.0) if ovr.lever_scale else 1.0)
        eff = 0.5 * (ovr.effect_scale.get("L1", 1.0) if ovr.effect_scale else 1.0)
        p_mult = ovr.unit_price_mult.get("L1", 1.0) if ovr.unit_price_mult else 1.0
        price = base_price * p_mult
        dt_val = ovr.dt_scale if ovr.dt_scale is not None else 1.0

        eff_term = cov * eff
        if defect == "free_rider" and scenario != "baseline":
            eff_term = max(eff_term, 0.25)
        if defect == "small_prev_error" and scenario != "baseline" and ovr.effect_scale and ovr.effect_scale.get("L1") == 0.0:
            eff_term = -0.5  # shifts prevalence 0.02 -> 0.03 (50% error!)
        dt_bias = 0.30 * dt_val if defect == "coarse_dt" else 0.004 * dt_val

        rows = []
        for t in range(1, horizon + 1):
            prev = 0.02 * float(draw["r0"]) * (1.0 - eff_term) * (1.0 + dt_bias)
            if defect == "ode_seed_mod2":
                prev += 0.005 * (int(seed) % 2)
            treated = 1000.0 * cov
            wasted = 100.0 * cov
            billed = treated + wasted
            if defect == "wasted_ignored":
                billed = treated  # omits wasted!
            if defect == "ze_bad_billing" and ovr.effect_scale and ovr.effect_scale.get("L1") == 0.0:
                billed = treated  # omits wasted ONLY under zero_efficacy!
            if defect == "billed_changes_with_price":
                billed = billed * p_mult
            cost = billed * price
            if defect == "double_sensitivity":
                cost = billed * 0.8 * price
            if defect == "negative_cost":
                cost = -1.0
            total_pop = 1000.0 + (50.0 * t if defect == "mass_drift" else 0.0)
            row = {
                "period": origin + t,
                "prevalence": float("nan") if (defect == "nan_out" and t == 1) else prev,
                "min_state": -2.0 if defect == "neg_state" else 100.0,
                "total_pop": total_pop,
                "treated_n": treated,
                "wasted_n": wasted,
                "billed_n": billed,
                "cost_l1": cost,
                "health_sys_cost": 5000.0,  # untagged background cost stays constant!
            }
            if defect == "drop_target":
                row.pop("cost_l1")
            if defect == "nan_seed" and t == 1:
                row["seed"] = float("nan")
            if defect == "str_target":
                row["prevalence"] = "bad"
            if defect == "missing_draw_row" and t == 1 and float(draw["r0"]) > 1.2:
                continue
            rows.append(row)
        return pd.DataFrame(rows)

    base = make_batch_adapter(_single)

    class _Wrapped:
        def forecast_batch(self, draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
            calls[0] += 1
            return base.forecast_batch(
                draws, data, origin=origin, horizon=horizon, scenarios=scenarios, seeds=seeds, overrides=overrides
            )

    return _Wrapped(), calls


def _make_abm_model(defect: str | None = None) -> tuple[AgentModel, list[int]]:
    calls = [0]
    nonce = [0]

    def _single(draw, data, *, origin, horizon, scenario, seed, overrides=None):
        ovr = overrides or ProbeOverrides()
        base_cov = 0.0 if scenario == "baseline" else 0.7
        cov = base_cov * (ovr.lever_scale.get("L1", 1.0) if ovr.lever_scale else 1.0)
        eff = 0.45 * (ovr.effect_scale.get("L1", 1.0) if ovr.effect_scale else 1.0)
        price = 12.0 * (ovr.unit_price_mult.get("L1", 1.0) if ovr.unit_price_mult else 1.0)
        dt_val = ovr.dt_scale if ovr.dt_scale is not None else 1.0

        eff_seed = 42 if defect == "hardcoded_seed" else int(seed)
        if defect == "non_det_replay":
            nonce[0] += 1
            eff_seed += nonce[0] * 9973
        stream = 0 if (ovr.dt_scale is None and ovr.effect_scale is None) else (17 if ovr.dt_scale else 31)
        rng = np.random.default_rng(eff_seed * 1009 + stream)

        rows = []
        for t in range(1, horizon + 1):
            mean_y = 200.0 * float(draw["r0"]) * (1.0 - cov * eff) * (1.0 + 0.004 * dt_val)
            # Counterexample: +100 in period 1 and -100 in period 2 under effect_scale=0 (zero period-average bias!)
            if defect == "compensating_periods" and ovr.effect_scale and ovr.effect_scale.get("L1") == 0.0:
                mean_y += 100.0 if (t % 2 == 1) else -100.0
            y_val = max(0.0, float(mean_y + rng.normal(0.0, 2.0)))
            treated, wasted = 1000.0 * cov, 100.0 * cov
            billed = treated + wasted
            rows.append(
                {
                    "period": origin + t,
                    "prevalence": y_val,
                    "min_state": 50.0,
                    "total_pop": 1000.0,
                    "treated_n": treated,
                    "wasted_n": wasted,
                    "billed_n": billed,
                    "cost_l1": billed * price,
                    "health_sys_cost": 4000.0,
                }
            )
        return pd.DataFrame(rows)

    base = make_batch_adapter(_single)

    class _WrappedABM:
        def forecast_batch(self, draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
            calls[0] += 1
            return base.forecast_batch(
                draws, data, origin=origin, horizon=horizon, scenarios=scenarios, seeds=seeds, overrides=overrides
            )

    return _WrappedABM(), calls


def test_perturbation_probes_ode_all_counterexamples() -> None:
    """Verify billed=treated+wasted, unit_cost=0, 0.02->0.03 tolerance, missing target, mass drift, adaptive_ode skip."""
    data = HostData(pd.DataFrame({"period": [1, 2, 3], "y": [1.0, 2.0, 3.0]}))
    draws = pd.DataFrame({"r0": [1.0]})
    manifest = _probe_manifest(EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=2))
    cfg = ProbeConfig(origin=3, horizon=3, baseline_scenario="baseline", active_scenario="treat", lever_id="L1", unit_cost=10.0)
    policy = PolicyThresholds()

    # Clean ODE with untagged health_sys_cost & wasted_n passes in 7 calls
    clean, calls = _make_ode_model(None, base_price=10.0)
    assert isinstance(clean, AgentModel)
    assert run_perturbation_probes(clean, manifest, draws, data, cfg, policy) == []
    assert calls[0] == 7

    # unit_cost == 0.0 passes cleanly (zero_efficacy requires billed > 0, cost == 0 under 1x and 2x)
    zero_price, _ = _make_ode_model(None, base_price=0.0)
    cfg_zero = ProbeConfig(origin=3, horizon=3, baseline_scenario="baseline", active_scenario="treat", lever_id="L1", unit_cost=0.0)
    assert run_perturbation_probes(zero_price, manifest, draws, data, cfg_zero, policy) == []

    # adaptive_ode skips dt/2 probe (6 calls, 0 violations even with coarse_dt defect!)
    adapt_manifest = _probe_manifest(EngineSpec("deterministic_ode", "adaptive_ode", probe_replicates=2))
    adapt_model, adapt_calls = _make_ode_model("coarse_dt")
    assert run_perturbation_probes(adapt_model, adapt_manifest, draws, data, cfg, policy) == []
    assert adapt_calls[0] == 6

    # Missing declared targets in manifest -> UNVERIFIED_REQUIRED_INVARIANT (never silent PASS!)
    no_econ = ManifestV2(
        schema_version=2,
        active_hypotheses=(HypothesisRef("H1", 1.0, "h1.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=2),
        targets=(TargetSpec("prevalence", "observable"),),
    )
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in run_perturbation_probes(clean, no_econ, draws, data, cfg, policy))

    # Every injected defect triggers exact expected FailureCode
    for defect, expected in (
        ("free_rider", FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL),
        ("small_prev_error", FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL),
        ("billed_changes_with_price", FailureCode.PRICE_SCALING_INVARIANCE_FAIL),
        ("wasted_ignored", FailureCode.TREATED_BILLED_MISMATCH),
        ("ze_bad_billing", FailureCode.TREATED_BILLED_MISMATCH),
        ("double_sensitivity", FailureCode.TREATED_BILLED_MISMATCH),
        ("negative_cost", FailureCode.TREATED_BILLED_MISMATCH),
        ("neg_state", FailureCode.CONSERVATION_VIOLATION),
        ("mass_drift", FailureCode.CONSERVATION_VIOLATION),
        ("coarse_dt", FailureCode.TIMESTEP_CONVERGENCE_FAIL),
        ("nan_out", FailureCode.NONFINITE_OUTPUT),
        ("drop_target", FailureCode.SCHEMA_VALIDATION_ERROR),
        ("nan_seed", FailureCode.SCHEMA_VALIDATION_ERROR),
        ("str_target", FailureCode.SCHEMA_VALIDATION_ERROR),
        ("ode_seed_mod2", FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL),
    ):
        bad, _ = _make_ode_model(defect)
        viols = run_perturbation_probes(bad, manifest, draws, data, cfg, policy)
        assert any(v.code == expected for v in viols), f"{defect} missed {expected}: {viols}"

    # Incomplete Cartesian grid across 2 draws fails cleanly with SCHEMA_VALIDATION_ERROR
    inc_model, _ = _make_ode_model("missing_draw_row")
    viols_inc = run_perturbation_probes(inc_model, manifest, pd.DataFrame({"r0": [1.0, 1.5]}), data, cfg, policy)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in viols_inc)


def test_perturbation_probes_stochastic_abm_per_period_mcse() -> None:
    """Clean non-CRN stochastic ABM passes; compensating +100/-100 period shift is caught by per-period MCSE."""
    data = HostData(pd.DataFrame({"period": [1, 2, 3], "y": [1.0, 2.0, 3.0]}))
    draws = pd.DataFrame({"r0": [1.0]})
    policy = PolicyThresholds()
    cfg = ProbeConfig(origin=3, horizon=4, baseline_scenario="baseline", active_scenario="treat", lever_id="L1", unit_cost=12.0)

    abm_manifest = _probe_manifest(EngineSpec("stochastic_abm", "fixed_dt", crn_in_place_efficacy=False, probe_replicates=8))
    clean, calls = _make_abm_model(None)
    assert run_perturbation_probes(clean, abm_manifest, draws, data, cfg, policy) == []
    assert calls[0] == 7

    # Compensating +100/-100 shift across periods caught by per-period MCSE!
    comp, _ = _make_abm_model("compensating_periods")
    assert any(v.code == FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL for v in run_perturbation_probes(comp, abm_manifest, draws, data, cfg, policy))

    # Hardcoded seed & non-deterministic replay fail SEED_DETERMINISM_OR_VARIATION_FAIL
    for defect in ("hardcoded_seed", "non_det_replay"):
        bad, _ = _make_abm_model(defect)
        assert any(v.code == FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL for v in run_perturbation_probes(bad, abm_manifest, draws, data, cfg, policy)), defect

    # 52-week x 2-target correct stochastic ABM passes cleanly under family-wise Student-t MCSE (no 98% false-fail!)
    m_52w = ManifestV2(
        schema_version=2,
        active_hypotheses=(HypothesisRef("H1", 1.0, "h1.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("stochastic_abm", "fixed_dt", crn_in_place_efficacy=False, probe_replicates=8),
        targets=(
            TargetSpec("prevalence", "observable"),
            TargetSpec("incidence", "health_flow"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
            TargetSpec("treated_n", "resource_flow", lever_id="L1", flow_role="treated"),
            TargetSpec("billed_n", "resource_flow", lever_id="L1", flow_role="billed"),
            TargetSpec("cost_l1", "cost_flow", lever_id="L1", perspective="payer"),
        ),
        parameters=(ParameterSpec("r0", "calibrated", 0.5, 5.0),),
        contract_levers=("L1",),
    )

    def _single_52w(draw, data, *, origin, horizon, scenario, seed, overrides=None):
        ovr = overrides or ProbeOverrides()
        cov = (0.0 if scenario == "baseline" else 0.7) * (ovr.lever_scale.get("L1", 1.0) if ovr.lever_scale else 1.0)
        eff = 0.4 * (ovr.effect_scale.get("L1", 1.0) if ovr.effect_scale else 1.0)
        price = 10.0 * (ovr.unit_price_mult.get("L1", 1.0) if ovr.unit_price_mult else 1.0)
        tag = 0 if (ovr.dt_scale is None and ovr.effect_scale is None) else (17 if ovr.dt_scale else 31)
        rng = np.random.default_rng(int(seed) * 1009 + tag)
        t_arr = np.arange(1, horizon + 1)
        mean = 200.0 * (1.0 - cov * eff)
        return pd.DataFrame(
            {
                "period": origin + t_arr,
                "prevalence": np.maximum(0.0, mean + rng.normal(0.0, 5.0, size=horizon)),
                "incidence": np.maximum(0.0, 0.5 * mean + rng.normal(0.0, 3.0, size=horizon)),
                "min_state": np.full(horizon, 50.0),
                "treated_n": np.full(horizon, 1000.0 * cov),
                "billed_n": np.full(horizon, 1000.0 * cov),
                "cost_l1": np.full(horizon, 1000.0 * cov * price),
            }
        )

    cfg_52w = ProbeConfig(origin=3, horizon=52, baseline_scenario="baseline", active_scenario="treat", lever_id="L1", unit_cost=10.0)
    assert run_perturbation_probes(make_batch_adapter(_single_52w), m_52w, draws, data, cfg_52w, policy) == []

    # exact_ssa skips dt/2 probe (6 calls)
    ssa_manifest = _probe_manifest(EngineSpec("stochastic_compartmental", "exact_ssa", crn_in_place_efficacy=False, probe_replicates=8))
    clean_ssa, ssa_calls = _make_abm_model(None)
    assert run_perturbation_probes(clean_ssa, ssa_manifest, draws, data, cfg, policy) == []
    assert ssa_calls[0] == 6


# ---------------------------------------------------------------------------
# 6. Real-Model Fixes & Strict Zone-A AST Complexity / DAG Hygiene Check
# ---------------------------------------------------------------------------


def test_real_model_fixes_per_hyp_params_surrogate_io_and_summary(tmp_path: Path) -> None:
    """Covers real-model fixes #1 (per-hyp params), #2 (uses_surrogate + debias_pareto_k + RAM-MCMC), #4 (NPZ metadata + NaN-pad + save_posterior_netcdf), #8 (claim_tier_caps + grouped summary)."""
    policy = PolicyThresholds()
    rng = np.random.default_rng(909)

    # Fix 1: Per-hypothesis parameter scoping & disjoint same-name bounds
    h1 = HypothesisRef("H1", 0.5, "h1.npz", inference_kind="mcmc", uses_surrogate=True)
    h2 = HypothesisRef("H2", 0.5, "h2.npz", inference_kind="mcmc")
    m_scoped = ManifestV2(
        schema_version=2,
        active_hypotheses=(h1, h2),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(TargetSpec("y_obs", "observable"),),
        parameters=(
            ParameterSpec("s0", "calibrated", 0.01, 0.12, hypothesis_ids=("H1",)),
            ParameterSpec("s0", "calibrated", 0.002, 0.08, hypothesis_ids=("H2",)),
            ParameterSpec("h2_only", "calibrated", 0.0, 1.0, hypothesis_ids=("H2",)),
        ),
    )
    assert m_scoped == ManifestV2.from_dict(m_scoped.to_dict())
    # Reject overlapping hypothesis_ids or unknown hypothesis_id
    with pytest.raises(SchemaError, match="overlapping"):
        ManifestV2(
            schema_version=2,
            active_hypotheses=(h1, h2),
            rejected_hypotheses=(),
            engine=EngineSpec("deterministic_ode", "fixed_dt"),
            parameters=(ParameterSpec("s0", "calibrated", 0.0, 1.0), ParameterSpec("s0", "calibrated", 0.0, 0.5, hypothesis_ids=("H1",))),
        )
    with pytest.raises(SchemaError, match="unknown hypotheses"):
        ManifestV2(
            schema_version=2,
            active_hypotheses=(h1, h2),
            rejected_hypotheses=(),
            engine=EngineSpec("deterministic_ode", "fixed_dt"),
            parameters=(ParameterSpec("s0", "calibrated", 0.0, 1.0, hypothesis_ids=("H99",)),),
        )

    # H1 audited cleanly WITHOUT h2_only AND with string/JSON metadata keys in NPZ (Fix 4!)
    p_h1 = tmp_path / "h1.npz"
    np.savez(
        p_h1,
        s0=0.05 + 0.01 * rng.normal(size=(4, 300)),
        draw=np.arange(300),
        meta_json=np.array('{"run": "demo"}'),
        fold_ess_json=np.array("{}"),
        names=np.array(["s0"]),
        **{
            "surrogate_audit/true_ll": -np.arange(64, dtype=float),
            "surrogate_audit/surrogate_ll": -np.arange(64, dtype=float),
            "surrogate_audit/independent_fresh_seed": np.array(True),
            "surrogate_audit/fidelity_status": np.array(["verified_ok"]),
            "surrogate_audit/true_blowup_pct": np.array([0.5]),
            "surrogate_audit/debias_pareto_k": np.array([0.4]),
        },
    )
    assert audit_posterior_artifact(p_h1, spec=h1, manifest=m_scoped, policy=policy) == []

    # H2 enforces [0.002, 0.08] bound (0.10 fails on H2 even though allowed on H1!)
    p_h2_bad = tmp_path / "h2_bad.npz"
    np.savez(
        p_h2_bad,
        s0=np.clip(0.05 + 0.02 * rng.normal(size=(4, 300)), 0.01, 0.11),
        h2_only=np.clip(0.5 + 0.1 * rng.normal(size=(4, 300)), 0.05, 0.95),
        draw=np.arange(300),
    )
    assert any(v.code == FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL for v in audit_posterior_artifact(p_h2_bad, spec=h2, manifest=m_scoped, policy=policy))

    # Fix 2: noisy stochastic surrogate debias_pareto_k (~0.9) does NOT false-fail verified_ok,
    # while sabotaged surrogate_audit (verified_failed) IS caught even when uses_surrogate=False!
    p_h2_noisy_ok = tmp_path / "h2_noisy_ok.npz"
    np.savez(
        p_h2_noisy_ok,
        s0=np.clip(0.04 + 0.005 * rng.normal(size=(4, 300)), 0.005, 0.075),
        h2_only=np.clip(0.5 + 0.05 * rng.normal(size=(4, 300)), 0.1, 0.9),
        draw=np.arange(300),
        **{
            "surrogate_audit/true_ll": -np.arange(64, dtype=float),
            "surrogate_audit/surrogate_ll": -np.arange(64, dtype=float),
            "surrogate_audit/independent_fresh_seed": np.array(True),
            "surrogate_audit/fidelity_status": np.array(["verified_ok"]),
            "surrogate_audit/true_blowup_pct": np.array([0.0]),
            "surrogate_audit/debias_pareto_k": np.array([0.89]),
        },
    )
    assert audit_posterior_artifact(p_h2_noisy_ok, spec=h2, manifest=m_scoped, policy=policy) == []

    p_h2_sab = tmp_path / "h2_sab.npz"
    np.savez(
        p_h2_sab,
        s0=np.clip(0.04 + 0.005 * rng.normal(size=(4, 300)), 0.005, 0.075),
        h2_only=np.clip(0.5 + 0.05 * rng.normal(size=(4, 300)), 0.1, 0.9),
        draw=np.arange(300),
        **{
            "surrogate_audit/true_ll": -np.arange(64, dtype=float),
            "surrogate_audit/surrogate_ll": -np.arange(64, dtype=float),
            "surrogate_audit/independent_fresh_seed": np.array(True),
            "surrogate_audit/fidelity_status": np.array(["verified_failed"]),
            "surrogate_audit/true_blowup_pct": np.array([99.0]),
        },
    )
    assert any(v.code == FailureCode.SURROGATE_FIDELITY_FAIL for v in audit_posterior_artifact(p_h2_sab, spec=h2, manifest=m_scoped, policy=policy))

    # Fix 2b: surrogate_smc with uniform log_weight + chains enforces draws_ordered=False!
    h_surr_unif = HypothesisRef("H_surr_u", 1.0, "hsu.npz", inference_kind="surrogate_smc")
    m_surr_unif = ManifestV2(
        schema_version=2,
        active_hypotheses=(h_surr_unif,),
        rejected_hypotheses=(),
        engine=EngineSpec("stochastic_compartmental", "fixed_dt"),
        targets=(TargetSpec("y", "observable"), TargetSpec("ms", "conservation", conservation_role="min_state")),
        parameters=(ParameterSpec("p", "calibrated", -5.0, 5.0),),
    )
    p_hsu = tmp_path / "hsu.npz"
    np.savez(
        p_hsu,
        p=rng.normal(size=(4, 300)),
        draw=np.arange(300),
        log_weight=np.zeros((4, 300)),
        draws_ordered=np.array(False),
        **{
            "surrogate_audit/true_ll": -np.arange(64, dtype=float),
            "surrogate_audit/surrogate_ll": -np.arange(64, dtype=float),
            "surrogate_audit/independent_fresh_seed": np.array(True),
            "surrogate_audit/fidelity_status": np.array(["verified_ok"]),
            "surrogate_audit/true_blowup_pct": np.array([0.0]),
        },
    )
    assert any(
        v.code == FailureCode.PERMUTED_OR_SHUFFLED_DRAWS
        for v in audit_posterior_artifact(p_hsu, spec=h_surr_unif, manifest=m_surr_unif, policy=policy)
    )

    # Fix 2: surrogate_smc with RAM-MCMC chains (no log_weight) catches unconverged R-hat=3+!
    h_surr_mc = HypothesisRef("H_surr", 1.0, "hs.npz", inference_kind="surrogate_smc")
    m_surr_mc = ManifestV2(
        schema_version=2,
        active_hypotheses=(h_surr_mc,),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        parameters=(ParameterSpec("alpha", "calibrated", -10.0, 10.0),),
    )
    stuck = np.vstack([c + 0.1 * rng.normal(size=(1, 200)) for c in (-4.0, -1.0, 1.0, 4.0)])
    p_ram = tmp_path / "ram_surr.npz"
    np.savez(
        p_ram,
        alpha=stuck,
        draw=np.arange(200),
        **{
            "surrogate_audit/true_ll": -np.arange(64, dtype=float),
            "surrogate_audit/surrogate_ll": -np.arange(64, dtype=float),
            "surrogate_audit/independent_fresh_seed": np.array(True),
            "surrogate_audit/fidelity_status": np.array(["verified_ok"]),
            "surrogate_audit/true_blowup_pct": np.array([0.0]),
        },
    )
    assert any(v.code == FailureCode.POSTERIOR_RHAT_FAIL for v in audit_posterior_artifact(p_ram, spec=h_surr_mc, manifest=m_surr_mc, policy=policy))

    # Fix 4: unordered SMC with draws_ordered=False is NOT flagged as PERMUTED_OR_SHUFFLED_DRAWS; NaN-padded scalar unwraps cleanly
    m_smc, h_smc = _post_manifest("smc")
    p_smc_unord = tmp_path / "smc_unord.npz"
    np.savez(
        p_smc_unord,
        alpha=rng.normal(size=400),
        beta=rng.normal(size=400),
        log_weight=np.zeros(400),
        draws_ordered=np.array(False),
        n_unique_accepted=np.array([400.0, float("nan"), float("nan")]),
    )
    assert audit_posterior_artifact(p_smc_unord, spec=h_smc, manifest=m_smc, policy=policy) == []

    # Fix 8: monotonic claim_tier_caps & grouped format_decision_summary
    d_cap = decide(
        policy,
        ExperimentEvidence(
            ("c_epi", "c_rank", "c_cea"),
            ("c_rank", "c_cea"),
            "sha256:cap1",
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=True,
            claim_tier_caps={"c_cea": ClaimTier.EXPLORATORY},
        ),
        [],
    )
    assert d_cap.verdict == StudyVerdict.SCOPED
    assert d_cap.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_rank": ClaimTier.CERTIFIED, "c_cea": ClaimTier.EXPLORATORY}

    many_viols = [Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, f"p{i}") for i in range(12)]
    d_grp = decide(
        policy,
        ExperimentEvidence(("c1",), ("c1",), "sha256:grp", invariant_states=ALL_INTEGRITY_PASS, has_cross_family_review=True),
        many_viols,
    )
    summary = format_decision_summary(d_grp)
    assert "POSTERIOR_RHAT_FAIL×12" in summary


def test_real_model_fixes_save_netcdf_and_attrs_fallback(tmp_path: Path) -> None:
    """Covers Fix #4 canonical save_posterior_netcdf helper and NetCDF attrs scalar fallback."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")

    policy = PolicyThresholds()
    rng = np.random.default_rng(2027)
    m_surr, h_surr = _post_manifest("mcmc")
    h_surr_yes = HypothesisRef("H1", 1.0, "h1.nc", inference_kind="mcmc", uses_surrogate=True)

    nc_path = save_posterior_netcdf(
        tmp_path / "canonical.nc",
        posterior={"alpha": _ar1(rng, 4, 300, 0.35), "beta": _ar1(rng, 4, 300, 0.35)},
        sample_stats={"draws_ordered": True},
        surrogate_audit={
            "true_ll": -np.arange(64, dtype=float),
            "surrogate_ll": -np.arange(64, dtype=float),
            "independent_fresh_seed": True,
            "fidelity_status": "verified_ok",
            "true_blowup_pct": 0.0,
        },
        operational_prior={"psa_cost": rng.uniform(1.0, 50.0, size=(4, 300))},
        coords={"replicate_id": ("chain", [0, 0, 1, 1])},
    )
    assert audit_posterior_artifact(nc_path, spec=h_surr_yes, manifest=m_surr, policy=policy) == []

    # Attrs fallback on surrogate_audit group
    p_attrs = tmp_path / "attrs_fallback.nc"
    post_ds = xr.Dataset(
        {"alpha": (("chain", "draw"), _ar1(rng, 4, 300, 0.3)), "beta": (("chain", "draw"), _ar1(rng, 4, 300, 0.3))},
        coords={"chain": np.arange(4), "draw": np.arange(300)},
    )
    surr_ds = xr.Dataset(
        {
            "true_ll": (("ev",), -np.arange(64, dtype=float)),
            "surrogate_ll": (("ev",), -np.arange(64, dtype=float)),
            "independent_fresh_seed": ((), True),
        },
        attrs={"fidelity_status": "verified_ok", "true_blowup_pct": 1.0, "n_verified": 64},
    )
    xr.DataTree.from_dict({"posterior": post_ds, "surrogate_audit": surr_ds}).to_netcdf(p_attrs, engine="h5netcdf")
    assert audit_posterior_artifact(p_attrs, spec=h_surr_yes, manifest=m_surr, policy=policy) == []


def test_real_model_fixes_host_data_cross_iso_and_allowlist() -> None:
    """Covers Fix #7 cross-granularity ISO calendar end-date slicing and allowed_realized_drivers."""
    obs = pd.DataFrame({"period": ["2021-12-01", "2022-03-15", "2022-04-01"], "y": [1.0, 2.0, 3.0]})
    drv_annual = pd.DataFrame({"period": ["2021", "2022", "2023"], "pop": [100.0, 105.0, 110.0]})
    drv_monthly = pd.DataFrame({"period": ["2022-02", "2022-03", "2022-04"], "camp": [1.0, 2.0, 3.0]})

    # Frozen mode at 2022-03-15: 2021 (end Dec 31 2021) kept, 2022 (end Dec 31 2022) excluded; 2022-02 kept, 2022-03 (end Mar 31) excluded!
    hd_frozen = HostData(obs, {"demography": drv_annual, "campaigns": drv_monthly}, driver_mode="frozen_at_origin")
    s1 = hd_frozen.slice_for_origin("2022-03-15")
    assert list(s1.observations["period"]) == ["2021-12-01", "2022-03-15"]
    assert isinstance(s1.exogenous_drivers, dict)
    assert list(s1.exogenous_drivers["demography"]["period"]) == ["2021"]
    assert list(s1.exogenous_drivers["campaigns"]["period"]) == ["2022-02"]

    # At 2022-12 (end Dec 31 2022), annual driver 2022 IS included while 2023 is excluded
    obs_m = pd.DataFrame({"period": ["2022-11", "2022-12", "2023-01"], "y": [1.0, 2.0, 3.0]})
    s_yr = HostData(obs_m, drv_annual, driver_mode="frozen_at_origin").slice_for_origin("2022-12")
    assert isinstance(s_yr.exogenous_drivers, pd.DataFrame)
    assert list(s_yr.exogenous_drivers["period"]) == ["2021", "2022"]

    # allowed_realized_drivers: demography keeps future 2022/2023 while campaigns stays frozen at <= 2022-03-15!
    hd_allow = HostData(
        obs,
        {"demography": drv_annual, "campaigns": drv_monthly},
        driver_mode="realized_exogenous",
        allowed_realized_drivers=frozenset({"demography"}),
    )
    s2 = hd_allow.slice_for_origin("2022-03-15")
    assert isinstance(s2.exogenous_drivers, dict)
    assert list(s2.exogenous_drivers["demography"]["period"]) == ["2021", "2022", "2023"]
    assert list(s2.exogenous_drivers["campaigns"]["period"]) == ["2022-02"]


def test_real_model_fixes_crn_zero_cov_ledger_psa_cost_and_multilever() -> None:
    """Covers Fixes #3 (exact CRN zero_cov), #5 (ledger_residual), #6 (screened_negative, net_economic, PSA unit_cost col, multi-lever)."""
    data = HostData(pd.DataFrame({"period": [1, 2, 3], "y": [1.0, 2.0, 3.0]}))
    draws = pd.DataFrame({"r0": [1.0, 1.2], "unit_price": [10.0, 25.0]})
    policy = PolicyThresholds()

    manifest = ManifestV2(
        schema_version=2,
        active_hypotheses=(HypothesisRef("H1", 1.0, "h1.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("stochastic_abm", "fixed_dt", crn_in_place_efficacy=False, crn_zero_coverage=True, probe_replicates=6),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("open_pop_resid", "conservation", conservation_role="ledger_residual"),
            TargetSpec("l1_treated", "resource_flow", lever_id="L1", flow_role="treated"),
            TargetSpec("l1_screen_neg", "resource_flow", lever_id="L1", flow_role="screened_negative"),
            TargetSpec("l1_billed", "resource_flow", lever_id="L1", flow_role="billed"),
            TargetSpec("l1_gross_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("l1_net_cost", "cost_flow", lever_id="L1", perspective="societal", cost_basis="net_economic"),
            TargetSpec("l2_billed", "resource_flow", lever_id="L2", flow_role="billed"),
            TargetSpec("l2_gross_cost", "cost_flow", lever_id="L2", perspective="payer", cost_basis="gross_undiscounted"),
        ),
        parameters=(ParameterSpec("r0", "calibrated", 0.5, 5.0), ParameterSpec("unit_price", "operational_psa", 1.0, 100.0)),
        contract_levers=("L1", "L2"),
    )

    def _make_multi(defect: str | None = None) -> AgentModel:
        def _single(draw, data, *, origin, horizon, scenario, seed, overrides=None):
            ovr = overrides or ProbeOverrides()
            c1 = (0.0 if scenario == "baseline" else 0.5) * (ovr.lever_scale.get("L1", 1.0) if ovr.lever_scale else 1.0)
            c2 = (0.0 if scenario == "baseline" else 0.4) * (ovr.lever_scale.get("L2", 1.0) if ovr.lever_scale else 1.0)
            e1 = 0.4 * (ovr.effect_scale.get("L1", 1.0) if ovr.effect_scale else 1.0)
            e2 = 0.3 * (ovr.effect_scale.get("L2", 1.0) if ovr.effect_scale else 1.0)
            p1 = float(draw["unit_price"]) * (ovr.unit_price_mult.get("L1", 1.0) if ovr.unit_price_mult else 1.0)
            p2 = 5.0 * (ovr.unit_price_mult.get("L2", 1.0) if ovr.unit_price_mult else 1.0)
            # CRN holds under zero_cov (lever_scale=0), diverges under effect_scale=0 or dt_scale
            tag = 0 if (ovr.dt_scale is None and ovr.effect_scale is None) else (17 if ovr.dt_scale else 31)
            rng = np.random.default_rng(int(seed) * 1009 + tag)
            eff_tot = c1 * e1 + c2 * e2
            if defect == "subtle_free_rider" and scenario != "baseline" and c1 == 0.0 and c2 == 0.0:
                eff_tot = 0.015  # 1.5% free-rider leak caught by exact CRN zero_cov!
            rows = []
            for t in range(1, horizon + 1):
                cases = max(0.0, float(100.0 * float(draw["r0"]) * (1.0 - eff_tot) + rng.normal(0.0, 3.0)))
                treated, scr_neg = 400.0 * c1, 200.0 * c1
                billed = treated if defect == "omit_screened_neg" else (treated + scr_neg)
                gross1 = billed * (10.0 if defect == "hardcoded_psa_price" else p1)
                net1 = 0.0 if c1 == 0.0 else (gross1 - 8000.0)  # legitimately negative net_economic cost!
                b2 = 300.0 * c2
                rows.append(
                    {
                        "period": origin + t,
                        "cases": cases,
                        "open_pop_resid": 0.05 if defect == "bad_ledger_resid" else -1e-6,
                        "l1_treated": treated,
                        "l1_screen_neg": scr_neg,
                        "l1_billed": billed,
                        "l1_gross_cost": gross1,
                        "l1_net_cost": net1,
                        "l2_billed": b2,
                        "l2_gross_cost": b2 * p2,
                    }
                )
            return pd.DataFrame(rows)
        return make_batch_adapter(_single)

    cfg = ProbeConfig(
        origin=3, horizon=3, baseline_scenario="baseline", active_scenario="treat",
        lever_id="L1", lever_ids=("L1", "L2"), unit_cost="unit_price",
    )
    assert run_perturbation_probes(_make_multi(None), manifest, draws, data, cfg, policy) == []

    for defect, expected in (
        ("subtle_free_rider", FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL),
        ("bad_ledger_resid", FailureCode.CONSERVATION_VIOLATION),
        ("omit_screened_neg", FailureCode.TREATED_BILLED_MISMATCH),
        ("hardcoded_psa_price", FailureCode.TREATED_BILLED_MISMATCH),
    ):
        viols = run_perturbation_probes(_make_multi(defect), manifest, draws, data, cfg, policy)
        assert any(v.code == expected for v in viols), f"{defect} missed {expected}: {viols}"
        # Subjects between active and zero_eff are distinctly tagged (no duplicate identical violations)
        assert len(viols) == len({(v.code, v.subject) for v in viols})


def test_zone_a_complexity_budgets_hygiene_and_dag_all_modules() -> None:
    """All 7 new v3/ modules obey strict Zone-A AST ceilings (<=5500 AST), Py3.10 AST, DAG imports, and zero domain literals."""
    new_modules = [
        "v3/error_codes.py",
        "v3/schema.py",
        "v3/decide.py",
        "v3/host_data.py",
        "v3/posterior_io.py",
        "v3/posterior_audit.py",
        "v3/eval_protocol.py",
    ]
    branch_types = (
        ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
        ast.With, ast.AsyncWith, ast.IfExp, ast.BoolOp, ast.comprehension, ast.Lambda,
    )
    forbidden_imports = ("v3._verifier", "v3.orchestrator", "v3.snapshots", "v3.holdout_seal", "v3._dashboard")
    forbidden_domain = re.compile(
        r"\b(?:polio|measles|covid|sars-cov|tuberculosis|malaria|dengue|hiv|hpv|ebola|cholera|"
        r"pakistan|afghanistan|england|wales|colombia|india|nigeria|ethiopia|brazil)\b",
        re.I,
    )
    allowed_v3_imports = {
        "v3/error_codes.py": set(),
        "v3/schema.py": {"v3.error_codes"},
        "v3/decide.py": {"v3.error_codes", "v3.schema"},
        "v3/host_data.py": {"v3.error_codes", "v3.schema"},
        "v3/posterior_io.py": set(),
        "v3/posterior_audit.py": {"v3.error_codes", "v3.schema", "v3.posterior_io"},
        "v3/eval_protocol.py": {"v3.error_codes", "v3.schema", "v3.host_data"},
    }

    for rel in new_modules:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        assert "from __future__ import annotations" in src
        hit = forbidden_domain.search(src)
        assert hit is None, f"Forbidden domain literal {hit.group(0)!r} in {rel}"

        long_lines = [
            (i + 1, len(line))
            for i, line in enumerate(src.splitlines())
            if len(line) > 140 and not line.lstrip().startswith("#")
        ]
        assert long_lines == [], f"{rel} has code lines > 140 chars: {long_lines}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(f) for f in forbidden_imports)
                    if alias.name.startswith("v3."):
                        assert alias.name in allowed_v3_imports[rel], f"{rel} disallowed import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(f) for f in forbidden_imports)
                if node.module.startswith("v3."):
                    assert node.module in allowed_v3_imports[rel], f"{rel} disallowed import {node.module}"

        mod_branches = sum(
            (len(n.values) - 1) if isinstance(n, ast.BoolOp) else ((1 + len(n.ifs)) if isinstance(n, ast.comprehension) else 1)
            for n in ast.walk(tree)
            if isinstance(n, branch_types)
        )
        mod_ast = sum(1 for _ in ast.walk(tree))
        assert mod_branches <= 250, f"{rel} mod_branches={mod_branches} > 250"
        assert mod_ast <= 5500, f"{rel} mod_ast={mod_ast} > 5500"

        for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            cc = 1 + sum(
                (len(n.values) - 1) if isinstance(n, ast.BoolOp) else ((1 + len(n.ifs)) if isinstance(n, ast.comprehension) else 1)
                for n in ast.walk(fn)
                if isinstance(n, branch_types)
            )
            fn_ast = sum(1 for _ in ast.walk(fn))
            pos = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            if pos and pos[0] in ("self", "cls"):
                pos = pos[1:]
            fn_args = len(pos) + len(fn.args.kwonlyargs) + bool(fn.args.vararg) + bool(fn.args.kwarg)
            assert cc <= 20, f"{rel}:{fn.name} cc={cc} > 20"
            assert fn_ast <= 450, f"{rel}:{fn.name} ast={fn_ast} > 450"
            assert fn_args <= 7, f"{rel}:{fn.name} args={fn_args} > 7"
