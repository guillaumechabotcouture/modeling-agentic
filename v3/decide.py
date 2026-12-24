"""Layer-0 pure deterministic decision policy.

Consumes typed ExperimentEvidence, Violations, and ReviewLedger; emits StudyDecision.
Fail-closed defaults, strict monotonic claim tiers, zero overrides.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from v3.error_codes import (
    HARD_INVARIANTS,
    MANDATORY_INTEGRITY_INVARIANTS,
    CheckState,
    ClaimTier,
    Consequence,
    FailureBucket,
    FailureCode,
    PolicyThresholds,
    StudyVerdict,
    Violation,
    viol_from_dict,
    viol_to_dict,
)
from v3.schema import ReviewFinding, ReviewLedger, SchemaError

# Monotonic severity order: downgrades ONLY move toward higher severity (WITHHELD).
_TIER_SEVERITY: dict[ClaimTier, int] = {
    ClaimTier.CERTIFIED: 0,
    ClaimTier.DIRECTIONAL: 1,
    ClaimTier.EXPLORATORY: 2,
    ClaimTier.WITHHELD: 3,
}

DEFAULT_REQUIRED_INVARIANTS: tuple[FailureCode, ...] = tuple(
    sorted(MANDATORY_INTEGRITY_INVARIANTS, key=lambda c: c.value)
)


@dataclass(frozen=True)
class ExperimentEvidence:
    """Typed immutable study-level evidence consumed by decide() (fail-closed defaults)."""

    claim_ids: tuple[str, ...]
    policy_claim_ids: tuple[str, ...]
    current_artifact_digest: str
    is_deep: bool = True
    self_abstain: bool = False
    fork_invariance_flipped: bool = False
    required_invariants: tuple[FailureCode, ...] = DEFAULT_REQUIRED_INVARIANTS
    invariant_states: Mapping[FailureCode, CheckState] = field(default_factory=dict)
    has_cross_family_review: bool = False
    scoping_caveats: tuple[str, ...] = ()
    claim_tier_caps: Mapping[str, ClaimTier] = field(default_factory=dict)
    ungrounded_assumption_caps: Mapping[str, ClaimTier] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.current_artifact_digest, str) or not self.current_artifact_digest.strip():
            raise ValueError("ExperimentEvidence.current_artifact_digest must be a non-empty str")
        for name in ("is_deep", "self_abstain", "fork_invariance_flipped", "has_cross_family_review"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"ExperimentEvidence.{name} must be a strict bool")
        for code in self.required_invariants:
            if not isinstance(code, FailureCode):
                raise TypeError(f"ExperimentEvidence.required_invariants entry must be FailureCode, got {code!r}")
        for k, v in self.invariant_states.items():
            if not isinstance(k, FailureCode) or not isinstance(v, CheckState):
                raise TypeError(f"ExperimentEvidence.invariant_states must map FailureCode -> CheckState, got {k!r}: {v!r}")
        for attr in ("claim_tier_caps", "ungrounded_assumption_caps"):
            for cid, cap in getattr(self, attr).items():
                if not isinstance(cid, str) or not cid.strip() or not isinstance(cap, ClaimTier):
                    raise TypeError(f"ExperimentEvidence.{attr} must map non-empty str -> ClaimTier, got {cid!r}: {cap!r}")


@dataclass(frozen=True)
class StudyDecision:
    """Immutable final study decision emitted by decide()."""

    verdict: StudyVerdict
    stage2a_unlock_allowed: bool
    claim_tiers: dict[str, ClaimTier]
    blocking_violations: tuple[Violation, ...]
    restricting_violations: tuple[Violation, ...]
    open_pivotal_findings: tuple[ReviewFinding, ...]
    reasons: tuple[str, ...]


def decision_to_dict(dec: StudyDecision) -> dict[str, Any]:
    """Serialize a StudyDecision to a JSON-safe dict."""
    return {
        "verdict": dec.verdict.value, "stage2a_unlock_allowed": bool(dec.stage2a_unlock_allowed),
        "claim_tiers": {k: v.value for k, v in dec.claim_tiers.items()},
        "blocking_violations": [viol_to_dict(v) for v in dec.blocking_violations],
        "restricting_violations": [viol_to_dict(v) for v in dec.restricting_violations],
        "open_pivotal_findings": [f.to_dict() for f in dec.open_pivotal_findings],
        "reasons": list(dec.reasons),
    }


def decision_from_dict(raw: Mapping[str, Any]) -> StudyDecision:
    """Deserialize a StudyDecision from a JSON dict."""
    return StudyDecision(
        StudyVerdict(str(raw["verdict"])), bool(raw["stage2a_unlock_allowed"]),
        {str(k): ClaimTier(str(v)) for k, v in dict(raw.get("claim_tiers", {})).items()},
        tuple(viol_from_dict(v) for v in raw.get("blocking_violations", ())),
        tuple(viol_from_dict(v) for v in raw.get("restricting_violations", ())),
        tuple(ReviewFinding.from_dict(f) for f in raw.get("open_pivotal_findings", ())),
        tuple(str(r) for r in raw.get("reasons", ())),
    )


def _downgrade(current: ClaimTier, target: ClaimTier) -> ClaimTier:
    return target if _TIER_SEVERITY[target] > _TIER_SEVERITY[current] else current


def _downgrade_claims(
    claim_tiers: dict[str, ClaimTier],
    targets: Sequence[str],
    tier: ClaimTier,
    fallback: Sequence[str],
    reasons: list[str],
) -> None:
    unknown: list[str] = []
    for cid in targets:
        if cid in claim_tiers:
            claim_tiers[cid] = _downgrade(claim_tiers[cid], tier)
        else:
            unknown.append(cid)
    if unknown:
        for cid in fallback:
            if cid in claim_tiers:
                claim_tiers[cid] = _downgrade(claim_tiers[cid], tier)
        reasons.append(f"unknown affected_claims {unknown} -> fail-closed downgrade to {tier.value}")


def _collect_active_violations(
    evidence: ExperimentEvidence,
    violations: Sequence[Violation],
) -> list[Violation]:
    active = [v for v in violations if v.state in (CheckState.FAIL, CheckState.UNVERIFIED)]
    present_codes = {v.code for v in active}
    checked_codes = tuple(
        dict.fromkeys((*DEFAULT_REQUIRED_INVARIANTS, *evidence.required_invariants, *evidence.invariant_states.keys()))
    )
    for code in checked_codes:
        state = evidence.invariant_states.get(code, CheckState.UNVERIFIED)
        if state == CheckState.UNVERIFIED:
            active.append(
                Violation(
                    FailureCode.UNVERIFIED_REQUIRED_INVARIANT,
                    CheckState.UNVERIFIED,
                    code.value,
                    detail=f"invariant {code.value} is UNVERIFIED",
                )
            )
        elif state == CheckState.NOT_APPLICABLE and code in MANDATORY_INTEGRITY_INVARIANTS:
            active.append(
                Violation(
                    FailureCode.UNVERIFIED_REQUIRED_INVARIANT,
                    CheckState.UNVERIFIED,
                    code.value,
                    detail=f"mandatory integrity invariant {code.value} cannot be NOT_APPLICABLE",
                )
            )
        elif state == CheckState.FAIL and code not in present_codes:
            active.append(Violation(code, CheckState.FAIL, code.value, detail=f"invariant {code.value} failed"))
            present_codes.add(code)
    if evidence.self_abstain and FailureCode.SELF_DECLARED_NOT_READY not in present_codes:
        active.append(
            Violation(
                FailureCode.SELF_DECLARED_NOT_READY,
                CheckState.FAIL,
                "stage2a_readiness",
                detail="study self-declared not ready or abstained",
            )
        )
    return active


def _partition_violations(
    active: Sequence[Violation],
) -> tuple[tuple[Violation, ...], tuple[Violation, ...], tuple[Violation, ...]]:
    invalid: list[Violation] = []
    block: list[Violation] = []
    restrict: list[Violation] = []
    for violation in active:
        cons = HARD_INVARIANTS[violation.code].consequence
        if cons == Consequence.INVALID_RUN:
            invalid.append(violation)
        elif cons == Consequence.BLOCK_UNLOCK:
            block.append(violation)
        elif cons == Consequence.RESTRICT_CLAIMS:
            restrict.append(violation)
    return tuple(invalid), tuple(block), tuple(restrict)


def _apply_cap_map(
    claim_tiers: dict[str, ClaimTier],
    caps: Mapping[str, ClaimTier],
    fallback: Sequence[str],
    reasons: list[str],
    prefix: str,
    field_name: str,
) -> None:
    for cid, cap in caps.items():
        if cid not in claim_tiers:
            raise SchemaError(f"Unknown {field_name} target: {cid}")
        _downgrade_claims(claim_tiers, (cid,), cap, fallback, reasons)
        if cap != ClaimTier.CERTIFIED:
            reasons.append(f"{prefix}: {cid}<={cap.value}")


def _pivotal_direction_tier(finding: ReviewFinding, closures: Mapping[str, str]) -> ClaimTier:
    is_unfixed_model_bug = finding.remediation == "model" and closures.get(finding.finding_id) != "evidence_limited"
    return ClaimTier.WITHHELD if is_unfixed_model_bug else ClaimTier.EXPLORATORY


def _apply_claim_downgrades(
    claim_tiers: dict[str, ClaimTier],
    evidence: ExperimentEvidence,
    open_findings: Sequence[ReviewFinding],
    restrict_violations: Sequence[Violation],
    active_closures: Mapping[str, str] | None = None,
) -> list[str]:
    reasons: list[str] = []
    fallback = evidence.policy_claim_ids or tuple(claim_tiers)
    closures = active_closures or {}
    for finding in open_findings:
        targets = finding.affected_claims or fallback
        if finding.impact == "pivotal_direction":
            _downgrade_claims(claim_tiers, targets, _pivotal_direction_tier(finding, closures), fallback, reasons)
            reasons.append(f"open pivotal_direction finding {finding.finding_id} ({finding.check})")
        elif finding.impact == "pivotal_magnitude":
            _downgrade_claims(claim_tiers, targets, ClaimTier.DIRECTIONAL, fallback, reasons)
            reasons.append(f"open pivotal_magnitude finding {finding.finding_id} ({finding.check})")
        elif finding.impact == "methodology_caveat":
            _downgrade_claims(claim_tiers, targets, ClaimTier.DIRECTIONAL, fallback, reasons)
            reasons.append(f"open methodology_caveat finding {finding.finding_id} ({finding.check})")
    for violation in restrict_violations:
        targets = violation.affected_claims or fallback
        bucket = HARD_INVARIANTS[violation.code].bucket
        tier = ClaimTier.WITHHELD if bucket == FailureBucket.ECONOMIC_ACCOUNTING else ClaimTier.EXPLORATORY
        _downgrade_claims(claim_tiers, targets, tier, fallback, reasons)
        reasons.append(f"restricting violation {violation.code.value} on {violation.subject}")
    if evidence.fork_invariance_flipped:
        _downgrade_claims(claim_tiers, fallback, ClaimTier.WITHHELD, fallback, reasons)
        reasons.append("fork_invariance_flipped")
    if not evidence.has_cross_family_review:
        _downgrade_claims(claim_tiers, tuple(claim_tiers), ClaimTier.DIRECTIONAL, fallback, reasons)
        reasons.append("missing_cross_family_review")
    _apply_cap_map(claim_tiers, evidence.claim_tier_caps, fallback, reasons, "claim_tier_cap", "claim_tier_caps")
    _apply_cap_map(
        claim_tiers,
        evidence.ungrounded_assumption_caps,
        fallback,
        reasons,
        "ungrounded_assumption_flip",
        "ungrounded_assumption_caps",
    )
    reasons.extend(f"scoping_caveat: {caveat}" for caveat in evidence.scoping_caveats)
    return reasons


def _apply_blocking_tiers(
    verdict: StudyVerdict,
    claim_tiers: dict[str, ClaimTier],
    evidence: ExperimentEvidence,
    blocking: Sequence[Violation],
    reasons: list[str],
) -> None:
    fallback = evidence.policy_claim_ids or tuple(claim_tiers)
    dig = str(evidence.current_artifact_digest or "").strip().lower()
    no_model = (not dig) or dig.startswith("invalid:")
    if verdict == StudyVerdict.INVALID or no_model:
        _downgrade_claims(claim_tiers, tuple(claim_tiers), ClaimTier.WITHHELD, fallback, reasons)
        if no_model:
            reasons.append("no model produced")
        return
    _downgrade_claims(claim_tiers, fallback, ClaimTier.WITHHELD, fallback, reasons)
    for violation in blocking:
        if violation.affected_claims:
            _downgrade_claims(claim_tiers, violation.affected_claims, ClaimTier.WITHHELD, fallback, reasons)
    _downgrade_claims(claim_tiers, tuple(claim_tiers), ClaimTier.EXPLORATORY, fallback, reasons)


def _final_verdict(claim_tiers, reasons, open_pivotal, restrict_v):
    any_down = any(tier != ClaimTier.CERTIFIED for tier in claim_tiers.values())
    return StudyVerdict.SCOPED if (any_down or reasons or open_pivotal or restrict_v) else StudyVerdict.CERTIFIED


def _active_closures(review_ledger: ReviewLedger | None, digest: str) -> dict[str, str]:
    if review_ledger is None:
        return {}
    return {ev.finding_id: ev.resolution for ev in review_ledger.closures if ev.reviewed_artifact_digest == digest}


def decide(
    policy: PolicyThresholds,
    evidence: ExperimentEvidence,
    violations: Sequence[Violation],
    review_ledger: ReviewLedger | None = None,
) -> StudyDecision:
    """Deterministically adjudicate study verdict, unlock gate, and claim tiers."""
    if not isinstance(policy, PolicyThresholds):
        raise TypeError("policy must be a PolicyThresholds instance")
    all_claims = tuple(dict.fromkeys((*evidence.claim_ids, *evidence.policy_claim_ids)))
    registered = set(all_claims)
    for attr in ("claim_tier_caps", "ungrounded_assumption_caps"):
        unknown_caps = sorted(cid for cid in getattr(evidence, attr) if cid not in registered)
        if unknown_caps:
            raise ValueError(f"{attr} references unknown claim_ids: {unknown_caps}")
    invalid_v, block_v, restrict_v = _partition_violations(_collect_active_violations(evidence, violations))
    blocking = invalid_v + block_v
    open_all = review_ledger.open_findings(evidence.current_artifact_digest) if review_ledger is not None else ()
    active_closures = _active_closures(review_ledger, evidence.current_artifact_digest)
    open_pivotal = tuple(f for f in open_all if f.impact in ("pivotal_direction", "pivotal_magnitude"))
    claim_tiers: dict[str, ClaimTier] = {cid: ClaimTier.CERTIFIED for cid in all_claims}
    reasons = _apply_claim_downgrades(claim_tiers, evidence, open_all, restrict_v, active_closures=active_closures)

    if invalid_v or block_v:
        verdict = StudyVerdict.INVALID if invalid_v else StudyVerdict.WITHHELD
        _apply_blocking_tiers(verdict, claim_tiers, evidence, blocking, reasons)
        block_reasons = tuple(f"{v.code.value} ({v.subject})" for v in blocking) + tuple(reasons)
        return StudyDecision(verdict, False, claim_tiers, blocking, restrict_v, open_pivotal, block_reasons)

    all_policy_withheld = bool(evidence.policy_claim_ids) and all(
        claim_tiers.get(cid) == ClaimTier.WITHHELD for cid in evidence.policy_claim_ids
    )
    if all_policy_withheld or evidence.fork_invariance_flipped:
        unlock_ok = not evidence.fork_invariance_flipped
        return StudyDecision(StudyVerdict.WITHHELD, unlock_ok, claim_tiers, blocking, restrict_v, open_pivotal, tuple(reasons))

    verdict = _final_verdict(claim_tiers, reasons, open_pivotal, restrict_v)
    return StudyDecision(verdict, True, claim_tiers, blocking, restrict_v, open_pivotal, tuple(reasons))


def _group_violation_codes(violations: Sequence[Violation]) -> str:
    if not violations:
        return "none"
    counts: dict[str, int] = {}
    for v in violations:
        counts[v.code.value] = counts.get(v.code.value, 0) + 1
    return ", ".join(f"{code}×{n}" if n > 1 else code for code, n in counts.items())


def format_decision_summary(decision: StudyDecision) -> str:
    """Format an already-computed StudyDecision into concise human-readable prose."""
    blocking_txt = _group_violation_codes(decision.blocking_violations)
    restrict_txt = _group_violation_codes(decision.restricting_violations)
    pivotal_txt = ", ".join(f.finding_id for f in decision.open_pivotal_findings) or "none"
    lines = [
        f"Verdict: {decision.verdict.value}",
        f"Stage-2a Unlock Allowed: {decision.stage2a_unlock_allowed}",
        f"Blocking Violations ({len(decision.blocking_violations)}): {blocking_txt}",
        f"Restricting Violations ({len(decision.restricting_violations)}): {restrict_txt}",
        f"Open Pivotal Findings ({len(decision.open_pivotal_findings)}): {pivotal_txt}",
    ]
    if decision.claim_tiers:
        tiers = ", ".join(f"{cid}={tier.value}" for cid, tier in sorted(decision.claim_tiers.items()))
        lines.append(f"Claim Tiers: {tiers}")
    if decision.reasons:
        lines.append("Reasons: " + "; ".join(decision.reasons))
    return "\n".join(lines)
