"""Layer-0 closed failure taxonomy, check states, verdicts, and policy thresholds.

Pure Python stdlib module with zero internal v3 imports and zero domain literals.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class FailureBucket(str, Enum):
    """Orthogonal top-level grouping for all hard verification invariants."""

    EXECUTION_INTEGRITY = "EXECUTION_INTEGRITY"
    NUMERICAL_VALIDITY = "NUMERICAL_VALIDITY"
    ECONOMIC_ACCOUNTING = "ECONOMIC_ACCOUNTING"
    SCIENTIFIC_ADEQUACY = "SCIENTIFIC_ADEQUACY"


class FailureCode(str, Enum):
    """Closed 26-code set of orthogonal invariant failures (no catch-all)."""

    # Execution integrity (7)
    HOLDOUT_EXPOSURE_BREACH = "HOLDOUT_EXPOSURE_BREACH"
    INCOMPLETE_PRE_UNLOCK_SEAL = "INCOMPLETE_PRE_UNLOCK_SEAL"
    FROZEN_INTEGRITY_VIOLATION = "FROZEN_INTEGRITY_VIOLATION"
    CLEANROOM_REPLAY_MISMATCH = "CLEANROOM_REPLAY_MISMATCH"
    SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
    UNVERIFIED_REQUIRED_INVARIANT = "UNVERIFIED_REQUIRED_INVARIANT"
    PERMUTED_OR_SHUFFLED_DRAWS = "PERMUTED_OR_SHUFFLED_DRAWS"

    # Numerical validity (8)
    NONFINITE_OUTPUT = "NONFINITE_OUTPUT"
    CONSERVATION_VIOLATION = "CONSERVATION_VIOLATION"
    TIMESTEP_CONVERGENCE_FAIL = "TIMESTEP_CONVERGENCE_FAIL"
    PARAMETER_ORDER_OR_BOUND_FAIL = "PARAMETER_ORDER_OR_BOUND_FAIL"
    POSTERIOR_RHAT_FAIL = "POSTERIOR_RHAT_FAIL"
    POSTERIOR_ESS_FAIL = "POSTERIOR_ESS_FAIL"
    SURROGATE_FIDELITY_FAIL = "SURROGATE_FIDELITY_FAIL"
    SEED_DETERMINISM_OR_VARIATION_FAIL = "SEED_DETERMINISM_OR_VARIATION_FAIL"

    # Economic accounting (5)
    ZERO_COVERAGE_INVARIANCE_FAIL = "ZERO_COVERAGE_INVARIANCE_FAIL"
    ZERO_EFFICACY_INVARIANCE_FAIL = "ZERO_EFFICACY_INVARIANCE_FAIL"
    PRICE_SCALING_INVARIANCE_FAIL = "PRICE_SCALING_INVARIANCE_FAIL"
    TREATED_BILLED_MISMATCH = "TREATED_BILLED_MISMATCH"
    DALY_MORTALITY_SIGN_INVERSION = "DALY_MORTALITY_SIGN_INVERSION"

    # Scientific adequacy (6)
    TRAIN_FIT_FAIL = "TRAIN_FIT_FAIL"
    ROLLING_FIT_FAIL = "ROLLING_FIT_FAIL"
    OOS_ROLLING_FIT_RESTRICT = "OOS_ROLLING_FIT_RESTRICT"
    PIVOTAL_TARGET_MISS = "PIVOTAL_TARGET_MISS"
    UNFORCED_SKELETON_COLLAPSE = "UNFORCED_SKELETON_COLLAPSE"
    SELF_DECLARED_NOT_READY = "SELF_DECLARED_NOT_READY"


class CheckState(str, Enum):
    """Four-state check outcome; UNVERIFIED never silently becomes PASS."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNVERIFIED = "UNVERIFIED"


class Consequence(str, Enum):
    """Deterministic decision consequence attached to each invariant."""

    INVALID_RUN = "INVALID_RUN"
    BLOCK_UNLOCK = "BLOCK_UNLOCK"
    RESTRICT_CLAIMS = "RESTRICT_CLAIMS"
    ADVISORY = "ADVISORY"


class ClaimTier(str, Enum):
    """Ordered epistemic confidence tier for individual study claims."""

    CERTIFIED = "CERTIFIED"
    DIRECTIONAL = "DIRECTIONAL"
    EXPLORATORY = "EXPLORATORY"
    WITHHELD = "WITHHELD"


class StudyVerdict(str, Enum):
    """Top-level deterministic study verdict."""

    CERTIFIED = "CERTIFIED"
    SCOPED = "SCOPED"
    WITHHELD = "WITHHELD"
    INVALID = "INVALID"


@dataclass(frozen=True)
class InvariantSpec:
    """Metadata and enforcement consequence for a single FailureCode."""

    code: FailureCode
    bucket: FailureBucket
    consequence: Consequence
    prevent_by_construction_note: str
    empirical_trigger_ref: str


@dataclass(frozen=True)
class Violation:
    """Typed evidence record produced when an invariant fails or is unverified."""

    code: FailureCode
    state: CheckState
    subject: str
    observed: float | None = None
    limit: float | None = None
    affected_claims: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class PolicyThresholds:
    """Single source of truth for all numeric verification thresholds."""

    ess_min_deep: float = 300.0
    ess_min_standard: float = 50.0
    rhat_max: float = 1.20
    pareto_k_max: float = 0.7
    min_surrogate_verified: int = 64
    surrogate_blowup_max_pct: float = 5.0
    min_state_tol: float = -1e-9
    conservation_rel_tol: float = 0.01
    dt_halving_rel_tol: float = 0.05
    probe_crn_rel_tol: float = 1e-4
    probe_atol: float = 1e-9
    probe_mcse_z: float = 3.0
    train_wape_max: float = 0.65
    rolling_wape_max: float = 0.75
    min_abc_accepted: int = 300

    def ess_min(self, *, is_deep: bool) -> float:
        """Return effective sample size floor for deep vs. standard mode."""
        return self.ess_min_deep if is_deep else self.ess_min_standard


_EI, _NV = FailureBucket.EXECUTION_INTEGRITY, FailureBucket.NUMERICAL_VALIDITY
_EA, _SA = FailureBucket.ECONOMIC_ACCOUNTING, FailureBucket.SCIENTIFIC_ADEQUACY
_INV, _BLK, _RST = Consequence.INVALID_RUN, Consequence.BLOCK_UNLOCK, Consequence.RESTRICT_CLAIMS

_INVARIANT_ROWS: tuple[tuple[FailureCode, FailureBucket, Consequence, str, str], ...] = (
    (FailureCode.HOLDOUT_EXPOSURE_BREACH, _EI, _INV,
     "Host slices observations and exogenous drivers strictly at period <= origin.", "audit:holdout_exposure"),
    (FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL, _EI, _INV,
     "Verify every contracted blind target and PI column before unlocking holdout.", "audit:pre_unlock_seal"),
    (FailureCode.FROZEN_INTEGRITY_VIOLATION, _EI, _INV,
     "Hash frozen posterior and code artifacts before unlock and verify immutability.", "audit:frozen_bundle"),
    (FailureCode.CLEANROOM_REPLAY_MISMATCH, _EI, _INV,
     "Execute model replay offline from source in an empty output directory.", "audit:cleanroom_replay"),
    (FailureCode.SCHEMA_VALIDATION_ERROR, _EI, _INV,
     "Validate strict ManifestV2 and ledger schemas with closed keys on load.", "audit:manifest_v2_schema"),
    (FailureCode.UNVERIFIED_REQUIRED_INVARIANT, _EI, _BLK,
     "Track four-state CheckState so UNVERIFIED required invariants never certify.", "audit:four_state_lattice"),
    (FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, _EI, _INV,
     "Verify explicit chain/draw ordering metadata and monotonic draw indices.", "audit:ordered_draw_provenance"),
    (FailureCode.NONFINITE_OUTPUT, _NV, _BLK,
     "Reject NaN and Inf across all posterior draws and forecast probe outputs.", "audit:numerical_finiteness"),
    (FailureCode.CONSERVATION_VIOLATION, _NV, _BLK,
     "Check non-negativity and conservation drift on every host probe call.", "audit:host_probe_conservation"),
    (FailureCode.TIMESTEP_CONVERGENCE_FAIL, _NV, _BLK,
     "Run host dt/2 halving probe with per-period MCSE bounds for fixed-dt models.", "audit:dt_halving_parity"),
    (FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, _NV, _BLK,
     "Check calibrated parameter presence, non-zero range, and declared bounds.", "audit:param_role_separation"),
    (FailureCode.POSTERIOR_RHAT_FAIL, _NV, _BLK,
     "Host-compute Vehtari rank-normalized split-R-hat including replicate splits.", "audit:ordered_walker_rhat"),
    (FailureCode.POSTERIOR_ESS_FAIL, _NV, _BLK,
     "Host-compute bulk ESS, Kish ESS, Pareto-k, and unique particle floors.", "audit:posterior_ess_tails"),
    (FailureCode.SURROGATE_FIDELITY_FAIL, _NV, _BLK,
     "Require fresh-seed verified evaluations in surrogate_audit within blowup limit.", "audit:surrogate_fresh_evals"),
    (FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL, _NV, _BLK,
     "Verify exact replay on equal seeds and variation on distinct seeds when stochastic.", "audit:seed_contract"),
    (FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL, _EA, _RST,
     "Run host lever_scale=0 probe requiring baseline epi parity and zero lever flows.", "audit:zero_coverage_probe"),
    (FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL, _EA, _RST,
     "Run host effect_scale=0 probe requiring baseline epi parity with active billing.", "audit:zero_efficacy_probe"),
    (FailureCode.PRICE_SCALING_INVARIANCE_FAIL, _EA, _RST,
     "Run host unit_price_mult=2 probe requiring unchanged epi/billed and 2x lever cost.", "audit:price_scaling_probe"),
    (FailureCode.TREATED_BILLED_MISMATCH, _EA, _RST,
     "Verify billed == treated + wasted and cost == billed * unit_cost parity.", "audit:billing_denominator"),
    (FailureCode.DALY_MORTALITY_SIGN_INVERSION, _EA, _RST,
     "Check consistent direction between averted burden and economic outcome flows.", "audit:burden_sign_parity"),
    (FailureCode.TRAIN_FIT_FAIL, _SA, _BLK,
     "Evaluate in-sample pooled WAPE against PolicyThresholds.train_wape_max.", "audit:train_wape_gate"),
    (FailureCode.ROLLING_FIT_FAIL, _SA, _BLK,
     "Evaluate origin-only rolling WAPE against PolicyThresholds.rolling_wape_max.", "audit:origin_rolling_wape"),
    (FailureCode.OOS_ROLLING_FIT_RESTRICT, _SA, _RST,
     "Restrict claims when audited independent OOS rolling WAPE exceeds PolicyThresholds.rolling_wape_max.",
     "audit:oos_rolling_restrict"),
    (FailureCode.PIVOTAL_TARGET_MISS, _SA, _BLK,
     "Gate contracted pivotal calibration targets before Stage-2a unlock.", "audit:pivotal_target_gate"),
    (FailureCode.UNFORCED_SKELETON_COLLAPSE, _SA, _BLK,
     "Gate latent-forcing models on zero-innovation mechanistic skeleton skill.", "audit:skeleton_skill_gate"),
    (FailureCode.SELF_DECLARED_NOT_READY, _SA, _BLK,
     "Honor explicit Stage-2a abstention and not-ready flags unconditionally.", "audit:self_abstain_gate"),
)

HARD_INVARIANTS: dict[FailureCode, InvariantSpec] = {
    code: InvariantSpec(code, bucket, cons, note, ref)
    for code, bucket, cons, note, ref in _INVARIANT_ROWS
}

MANDATORY_INTEGRITY_INVARIANTS: frozenset[FailureCode] = frozenset(
    code for code, spec in HARD_INVARIANTS.items() if spec.consequence == Consequence.INVALID_RUN
)

if set(HARD_INVARIANTS) != set(FailureCode):
    raise RuntimeError("HARD_INVARIANTS must biject with FailureCode")
