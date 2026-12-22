"""Layer-0 strict ManifestV2 and cross-family ReviewLedger schemas.

Stdlib + PyYAML + v3.error_codes only; zero domain literals.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import yaml

from v3.error_codes import FailureCode

SCHEMA_VERSION = 2

InferenceKind = Literal["mcmc", "smc", "abc_smc", "surrogate_smc"]
EngineKind = Literal["deterministic_ode", "stochastic_compartmental", "stochastic_abm"]
DiscretizationKind = Literal["fixed_dt", "exact_ssa", "adaptive_ode"]
TargetKind = Literal["observable", "health_flow", "resource_flow", "cost_flow", "event_metric", "conservation"]
FlowRole = Literal["treated", "billed", "wasted", "screened_negative"]
ConservationRole = Literal["min_state", "total_mass", "ledger_residual"]
CostRole = Literal["total", "component"]
HealthDirection = Literal["benefit", "burden"]
ParameterRole = Literal["calibrated", "marginalized", "prior_propagated", "operational_psa"]
FindingImpact = Literal["pivotal_direction", "pivotal_magnitude", "methodology_caveat", "minor"]
RemediationKind = Literal["model", "analysis", "external_evidence", "host_contract"]
ClosureResolution = Literal["resolved", "evidence_limited", "wont_fix"]

_INFERENCE_KINDS = frozenset({"mcmc", "smc", "abc_smc", "surrogate_smc"})
_ENGINE_KINDS = frozenset({"deterministic_ode", "stochastic_compartmental", "stochastic_abm"})
_DISCRETIZATION_KINDS = frozenset({"fixed_dt", "exact_ssa", "adaptive_ode"})
_TARGET_KINDS = frozenset({"observable", "health_flow", "resource_flow", "cost_flow", "event_metric", "conservation"})
_FLOW_ROLES = frozenset({"treated", "billed", "wasted", "screened_negative"})
_CONSERVATION_ROLES = frozenset({"min_state", "total_mass", "ledger_residual"})
_COST_ROLES = frozenset({"total", "component"})
_HEALTH_DIRECTIONS = frozenset({"benefit", "burden"})
_PARAM_ROLES = frozenset({"calibrated", "marginalized", "prior_propagated", "operational_psa"})
_IMPACTS = frozenset({"pivotal_direction", "pivotal_magnitude", "methodology_caveat", "minor"})
_REMEDIATIONS = frozenset({"model", "analysis", "external_evidence", "host_contract"})
_RESOLUTIONS = frozenset({"resolved", "evidence_limited", "wont_fix"})
_VALID_FAILURE_NAMES = frozenset(c.value for c in FailureCode)
_CALLABLE_REF_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")


class SchemaError(ValueError):
    """Raised whenever a ManifestV2 or ReviewLedger payload fails strict validation."""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader rejecting duplicate mapping keys."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise SchemaError(f"Duplicate YAML mapping key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _req_mapping(raw: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise SchemaError(f"{ctx}: expected mapping, got {type(raw).__name__}")
    return raw


def _deny_unknown(mapping: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    unknown = sorted(str(k) for k in mapping if k not in allowed)
    if unknown:
        raise SchemaError(f"{ctx}: unknown keys {unknown}")


def _req_finite(value: Any, ctx: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"{ctx}: expected finite number, got {type(value).__name__}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SchemaError(f"{ctx}: non-convertible number ({exc})") from exc
    if not math.isfinite(out):
        raise SchemaError(f"{ctx}: value must be finite, got {value!r}")
    return out


def _opt_finite(value: Any, ctx: str) -> float | None:
    return None if value is None else _req_finite(value, ctx)


def _req_bool(value: Any, ctx: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaError(f"{ctx}: expected bool, got {type(value).__name__}")
    return value


def _req_int(value: Any, ctx: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"{ctx}: expected int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise SchemaError(f"{ctx}: expected int >= {min_value}, got {value}")
    return value


def _req_str(value: Any, ctx: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaError(f"{ctx}: expected str, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise SchemaError(f"{ctx}: expected non-empty str")
    return value


def _opt_str(value: Any, ctx: str) -> str | None:
    return None if value is None else _req_str(value, ctx)


def _req_choice(value: Any, allowed: frozenset[str], ctx: str) -> Any:
    text = _req_str(value, ctx)
    if text not in allowed:
        raise SchemaError(f"{ctx}: {text!r} not in {sorted(allowed)}")
    return text


def _req_seq(value: Any, ctx: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SchemaError(f"{ctx}: expected sequence, got {type(value).__name__}")
    return value


def _req_str_tuple(value: Any, ctx: str) -> tuple[str, ...]:
    return tuple(_req_str(item, f"{ctx}[{i}]") for i, item in enumerate(_req_seq(value, ctx)))


def _req_str_dict(value: Any, ctx: str) -> dict[str, str]:
    return {_req_str(k, f"{ctx}.key"): _req_str(v, f"{ctx}[{k!r}]") for k, v in _req_mapping(value, ctx).items()}


def _check_unique(ids: Sequence[str], ctx: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise SchemaError(f"{ctx}: duplicate identifier {item!r}")
        seen.add(item)


def _validate_invariants(entries: Sequence[str]) -> None:
    _check_unique(entries, "ManifestV2.invariants")
    for item in entries:
        text = _req_str(item, "ManifestV2.invariants")
        if text not in _VALID_FAILURE_NAMES and not _CALLABLE_REF_RE.match(text):
            raise SchemaError(f"ManifestV2.invariants: invalid FailureCode or module:func ref {text!r}")


def _validate_scoped_params(params: Sequence[ParameterSpec], active_ids: set[str]) -> None:
    seen_by_name: dict[str, set[str]] = {}
    for p in params:
        if p.hypothesis_ids is not None:
            unknown = sorted(set(p.hypothesis_ids) - active_ids)
            if unknown:
                raise SchemaError(f"ParameterSpec({p.name}).hypothesis_ids references unknown hypotheses {unknown}")
        covered = active_ids if p.hypothesis_ids is None else set(p.hypothesis_ids)
        prior = seen_by_name.setdefault(p.name, set())
        overlap = sorted(prior & covered)
        if overlap:
            raise SchemaError(f"ManifestV2.parameters: overlapping declarations for {p.name!r} on {overlap}")
        prior.update(covered)


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, (tuple, list)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    return obj


@dataclass(frozen=True)
class HypothesisRef:
    """Active hypothesis included in ensemble calibration and auditing."""

    id: str
    weight: float
    posterior_path: str
    fold_posteriors: dict[str, str] = field(default_factory=dict)
    inference_kind: InferenceKind = "mcmc"
    uses_surrogate: bool = False
    _KEYS = frozenset({"id", "weight", "posterior_path", "fold_posteriors", "inference_kind", "uses_surrogate"})

    def __post_init__(self) -> None:
        _req_str(self.id, "HypothesisRef.id")
        weight = _req_finite(self.weight, f"HypothesisRef({self.id}).weight")
        if weight <= 0.0 or weight > 1.0:
            raise SchemaError(f"HypothesisRef({self.id}).weight must lie in (0, 1], got {weight}")
        _req_str(self.posterior_path, f"HypothesisRef({self.id}).posterior_path")
        _req_choice(self.inference_kind, _INFERENCE_KINDS, f"HypothesisRef({self.id}).inference_kind")
        _req_bool(self.uses_surrogate, f"HypothesisRef({self.id}).uses_surrogate")
        _req_str_dict(self.fold_posteriors, f"HypothesisRef({self.id}).fold_posteriors")

    @property
    def effective_uses_surrogate(self) -> bool:
        """True when uses_surrogate is set or inference_kind is surrogate_smc."""
        return self.uses_surrogate or self.inference_kind == "surrogate_smc"

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "active_hypotheses") -> HypothesisRef:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        return cls(
            id=_req_str(data.get("id"), f"{ctx}.id"),
            weight=_req_finite(data.get("weight"), f"{ctx}.weight"),
            posterior_path=_req_str(data.get("posterior_path"), f"{ctx}.posterior_path"),
            fold_posteriors=_req_str_dict(data.get("fold_posteriors", {}), f"{ctx}.fold_posteriors"),
            inference_kind=_req_choice(data.get("inference_kind", "mcmc"), _INFERENCE_KINDS, f"{ctx}.inference_kind"),
            uses_surrogate=_req_bool(data.get("uses_surrogate", False), f"{ctx}.uses_surrogate"),
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True)
class RejectedHypothesisRef:
    """Explicitly rejected hypothesis; disjoint from active_hypotheses and never audited."""

    id: str
    reason: str
    _KEYS = frozenset({"id", "reason"})

    def __post_init__(self) -> None:
        _req_str(self.id, "RejectedHypothesisRef.id")
        _req_str(self.reason, f"RejectedHypothesisRef({self.id}).reason")

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "rejected_hypotheses") -> RejectedHypothesisRef:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        return cls(id=_req_str(data.get("id"), f"{ctx}.id"), reason=_req_str(data.get("reason"), f"{ctx}.reason"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EngineSpec:
    """Simulator engine class and numerical discretization contract."""

    kind: EngineKind
    discretization: DiscretizationKind
    crn_in_place_efficacy: bool = True
    crn_zero_coverage: bool = True
    probe_replicates: int = 8
    _KEYS = frozenset({"kind", "discretization", "crn_in_place_efficacy", "crn_zero_coverage", "probe_replicates"})

    def __post_init__(self) -> None:
        _req_choice(self.kind, _ENGINE_KINDS, "EngineSpec.kind")
        _req_choice(self.discretization, _DISCRETIZATION_KINDS, "EngineSpec.discretization")
        _req_bool(self.crn_in_place_efficacy, "EngineSpec.crn_in_place_efficacy")
        _req_bool(self.crn_zero_coverage, "EngineSpec.crn_zero_coverage")
        _req_int(self.probe_replicates, "EngineSpec.probe_replicates", min_value=1)
        if self.kind == "deterministic_ode" and self.discretization == "exact_ssa":
            raise SchemaError("EngineSpec: deterministic_ode cannot use exact_ssa discretization")
        if self.kind != "deterministic_ode" and self.probe_replicates < 2:
            raise SchemaError("EngineSpec: stochastic engines require probe_replicates >= 2")

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "engine") -> EngineSpec:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        return cls(
            kind=_req_choice(data.get("kind"), _ENGINE_KINDS, f"{ctx}.kind"),
            discretization=_req_choice(data.get("discretization"), _DISCRETIZATION_KINDS, f"{ctx}.discretization"),
            crn_in_place_efficacy=_req_bool(data.get("crn_in_place_efficacy", True), f"{ctx}.crn_in_place_efficacy"),
            crn_zero_coverage=_req_bool(data.get("crn_zero_coverage", True), f"{ctx}.crn_zero_coverage"),
            probe_replicates=_req_int(data.get("probe_replicates", 8), f"{ctx}.probe_replicates", min_value=1),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TargetSpec:
    """Typed declaration of an output column evaluated by host probes and audits."""

    target_id: str
    kind: TargetKind
    lever_id: str | None = None
    flow_role: FlowRole | None = None
    conservation_role: ConservationRole | None = None
    perspective: str | None = None
    cost_basis: str | None = None
    lever_priced_id: str | None = None
    cost_role: CostRole | None = None
    health_direction: HealthDirection | None = None
    _KEYS = frozenset({
        "target_id", "kind", "lever_id", "flow_role", "conservation_role",
        "perspective", "cost_basis", "lever_priced_id", "cost_role", "health_direction",
    })

    def __post_init__(self) -> None:
        _req_str(self.target_id, "TargetSpec.target_id")
        _req_choice(self.kind, _TARGET_KINDS, f"TargetSpec({self.target_id}).kind")
        if self.flow_role is not None:
            _req_choice(self.flow_role, _FLOW_ROLES, f"TargetSpec({self.target_id}).flow_role")
        if self.conservation_role is not None:
            _req_choice(self.conservation_role, _CONSERVATION_ROLES, f"TargetSpec({self.target_id}).conservation_role")
            if self.kind != "conservation":
                raise SchemaError(f"TargetSpec({self.target_id}): conservation_role only allowed on conservation targets")
        if self.cost_role is not None:
            _req_choice(self.cost_role, _COST_ROLES, f"TargetSpec({self.target_id}).cost_role")
            if self.kind != "cost_flow":
                raise SchemaError(f"TargetSpec({self.target_id}): cost_role only allowed on cost_flow targets")
        if self.health_direction is not None:
            _req_choice(self.health_direction, _HEALTH_DIRECTIONS, f"TargetSpec({self.target_id}).health_direction")
            if self.kind not in ("health_flow", "observable"):
                raise SchemaError(f"TargetSpec({self.target_id}): health_direction only allowed on health_flow/observable")
        for attr in ("lever_id", "perspective", "cost_basis", "lever_priced_id"):
            _opt_str(getattr(self, attr), f"TargetSpec({self.target_id}).{attr}")
        if self.lever_id is not None and self.lever_priced_id is not None and self.lever_id != self.lever_priced_id:
            raise SchemaError(f"TargetSpec({self.target_id}): conflicting lever_id and lever_priced_id")
        if self.kind == "resource_flow" and (self.lever_id is None or self.flow_role is None):
            raise SchemaError(f"TargetSpec({self.target_id}): resource_flow requires lever_id and flow_role")
        if self.kind == "cost_flow" and self.perspective is None:
            raise SchemaError(f"TargetSpec({self.target_id}): cost_flow requires perspective")

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "targets") -> TargetSpec:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        flow_raw = data.get("flow_role")
        cons_raw = data.get("conservation_role")
        crole_raw = data.get("cost_role")
        hdir_raw = data.get("health_direction")
        return cls(
            target_id=_req_str(data.get("target_id"), f"{ctx}.target_id"),
            kind=_req_choice(data.get("kind"), _TARGET_KINDS, f"{ctx}.kind"),
            lever_id=_opt_str(data.get("lever_id"), f"{ctx}.lever_id"),
            flow_role=None if flow_raw is None else _req_choice(flow_raw, _FLOW_ROLES, f"{ctx}.flow_role"),
            conservation_role=None if cons_raw is None else _req_choice(cons_raw, _CONSERVATION_ROLES, f"{ctx}.conservation_role"),
            perspective=_opt_str(data.get("perspective"), f"{ctx}.perspective"),
            cost_basis=_opt_str(data.get("cost_basis"), f"{ctx}.cost_basis"),
            lever_priced_id=_opt_str(data.get("lever_priced_id"), f"{ctx}.lever_priced_id"),
            cost_role=None if crole_raw is None else _req_choice(crole_raw, _COST_ROLES, f"{ctx}.cost_role"),
            health_direction=None if hdir_raw is None else _req_choice(hdir_raw, _HEALTH_DIRECTIONS, f"{ctx}.health_direction"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParameterSpec:
    """Typed parameter role separating calibrated parameters from PSA/marginalized inputs."""

    name: str
    role: ParameterRole
    lower: float | None = None
    upper: float | None = None
    hypothesis_ids: tuple[str, ...] | None = None
    _KEYS = frozenset({"name", "role", "lower", "upper", "hypothesis_ids"})

    def __post_init__(self) -> None:
        _req_str(self.name, "ParameterSpec.name")
        _req_choice(self.role, _PARAM_ROLES, f"ParameterSpec({self.name}).role")
        lo = _opt_finite(self.lower, f"ParameterSpec({self.name}).lower")
        hi = _opt_finite(self.upper, f"ParameterSpec({self.name}).upper")
        if lo is not None and hi is not None and lo > hi:
            raise SchemaError(f"ParameterSpec({self.name}): lower ({lo}) > upper ({hi})")
        if self.hypothesis_ids is not None:
            hids = _req_str_tuple(self.hypothesis_ids, f"ParameterSpec({self.name}).hypothesis_ids")
            if not hids:
                raise SchemaError(f"ParameterSpec({self.name}).hypothesis_ids must be non-empty when set")
            _check_unique(hids, f"ParameterSpec({self.name}).hypothesis_ids")

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "parameters") -> ParameterSpec:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        hids_raw = data.get("hypothesis_ids")
        return cls(
            name=_req_str(data.get("name"), f"{ctx}.name"),
            role=_req_choice(data.get("role"), _PARAM_ROLES, f"{ctx}.role"),
            lower=_opt_finite(data.get("lower"), f"{ctx}.lower"),
            upper=_opt_finite(data.get("upper"), f"{ctx}.upper"),
            hypothesis_ids=None if hids_raw is None else _req_str_tuple(hids_raw, f"{ctx}.hypothesis_ids"),
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True)
class ManifestV2:
    """Strict closed study manifest; notes is informational and ignored by all gates."""

    schema_version: int
    active_hypotheses: tuple[HypothesisRef, ...]
    rejected_hypotheses: tuple[RejectedHypothesisRef, ...]
    engine: EngineSpec
    targets: tuple[TargetSpec, ...] = ()
    parameters: tuple[ParameterSpec, ...] = ()
    contract_levers: tuple[str, ...] = ()
    invariants: tuple[str, ...] = ()
    notes: str = ""
    _KEYS = frozenset({
        "schema_version", "active_hypotheses", "rejected_hypotheses", "engine",
        "targets", "parameters", "contract_levers", "invariants", "notes",
    })

    def __post_init__(self) -> None:
        ver = _req_int(self.schema_version, "ManifestV2.schema_version")
        if ver != SCHEMA_VERSION:
            raise SchemaError(f"ManifestV2.schema_version must be {SCHEMA_VERSION}, got {ver}")
        if not self.active_hypotheses:
            raise SchemaError("ManifestV2.active_hypotheses must be non-empty")
        active_ids = [h.id for h in self.active_hypotheses]
        rejected_ids = [h.id for h in self.rejected_hypotheses]
        _check_unique(active_ids, "ManifestV2.active_hypotheses")
        _check_unique(rejected_ids, "ManifestV2.rejected_hypotheses")
        overlap = sorted(set(active_ids) & set(rejected_ids))
        if overlap:
            raise SchemaError(f"ManifestV2: active and rejected hypothesis IDs overlap: {overlap}")
        total_weight = sum(h.weight for h in self.active_hypotheses)
        if total_weight <= 0.0 or abs(total_weight - 1.0) > 1e-3:
            raise SchemaError(f"ManifestV2: active hypothesis weights must sum to ~1.0, got {total_weight}")
        _check_unique([t.target_id for t in self.targets], "ManifestV2.targets")
        _validate_scoped_params(self.parameters, set(active_ids))
        _check_unique(self.contract_levers, "ManifestV2.contract_levers")
        _validate_invariants(self.invariants)
        _req_str(self.notes, "ManifestV2.notes", allow_empty=True)

    @classmethod
    def from_dict(cls, raw: Any) -> ManifestV2:
        data = _req_mapping(raw, "ManifestV2")
        _deny_unknown(data, cls._KEYS, "ManifestV2")
        return cls(
            schema_version=_req_int(data.get("schema_version"), "ManifestV2.schema_version"),
            active_hypotheses=tuple(
                HypothesisRef.from_dict(x, f"active_hypotheses[{i}]")
                for i, x in enumerate(_req_seq(data.get("active_hypotheses"), "ManifestV2.active_hypotheses"))
            ),
            rejected_hypotheses=tuple(
                RejectedHypothesisRef.from_dict(x, f"rejected_hypotheses[{i}]")
                for i, x in enumerate(_req_seq(data.get("rejected_hypotheses", ()), "ManifestV2.rejected_hypotheses"))
            ),
            engine=EngineSpec.from_dict(data.get("engine"), "engine"),
            targets=tuple(
                TargetSpec.from_dict(x, f"targets[{i}]")
                for i, x in enumerate(_req_seq(data.get("targets", ()), "ManifestV2.targets"))
            ),
            parameters=tuple(
                ParameterSpec.from_dict(x, f"parameters[{i}]")
                for i, x in enumerate(_req_seq(data.get("parameters", ()), "ManifestV2.parameters"))
            ),
            contract_levers=_req_str_tuple(data.get("contract_levers", ()), "ManifestV2.contract_levers"),
            invariants=_req_str_tuple(data.get("invariants", ()), "ManifestV2.invariants"),
            notes=_req_str(data.get("notes", ""), "ManifestV2.notes", allow_empty=True),
        )

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> ManifestV2:
        file_path = Path(path)
        if file_path.is_symlink():
            raise SchemaError(f"Refusing symlink manifest path: {file_path}")
        try:
            payload = yaml.load(file_path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
        except (OSError, yaml.YAMLError) as exc:
            raise SchemaError(f"Failed to read ManifestV2 YAML {file_path}: {exc}") from exc
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True)
class ReviewFinding:
    """Structured cross-family critique finding keyed to an exact artifact digest."""

    finding_id: str
    reviewer: str
    reviewer_family: str
    artifact_digest: str
    entity: str
    check: str
    impact: FindingImpact
    affected_claims: tuple[str, ...]
    explanation: str
    requested_evidence: str
    remediation: RemediationKind = "model"
    _KEYS = frozenset({
        "finding_id", "reviewer", "reviewer_family", "artifact_digest", "entity",
        "check", "impact", "affected_claims", "explanation", "requested_evidence", "remediation",
    })

    def __post_init__(self) -> None:
        for attr in ("finding_id", "reviewer", "reviewer_family", "artifact_digest", "entity", "check", "explanation"):
            _req_str(getattr(self, attr), f"ReviewFinding.{attr}")
        object.__setattr__(self, "reviewer_family", self.reviewer_family.strip())
        _req_choice(self.impact, _IMPACTS, "ReviewFinding.impact")
        _req_str_tuple(self.affected_claims, "ReviewFinding.affected_claims")
        _req_str(self.requested_evidence, "ReviewFinding.requested_evidence", allow_empty=True)
        _req_choice(self.remediation, _REMEDIATIONS, "ReviewFinding.remediation")

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "ReviewFinding") -> ReviewFinding:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        return cls(
            finding_id=_req_str(data.get("finding_id"), f"{ctx}.finding_id"),
            reviewer=_req_str(data.get("reviewer"), f"{ctx}.reviewer"),
            reviewer_family=_req_str(data.get("reviewer_family"), f"{ctx}.reviewer_family"),
            artifact_digest=_req_str(data.get("artifact_digest"), f"{ctx}.artifact_digest"),
            entity=_req_str(data.get("entity"), f"{ctx}.entity"),
            check=_req_str(data.get("check"), f"{ctx}.check"),
            impact=_req_choice(data.get("impact"), _IMPACTS, f"{ctx}.impact"),
            affected_claims=_req_str_tuple(data.get("affected_claims", ()), f"{ctx}.affected_claims"),
            explanation=_req_str(data.get("explanation"), f"{ctx}.explanation"),
            requested_evidence=_req_str(data.get("requested_evidence", ""), f"{ctx}.requested_evidence", allow_empty=True),
            remediation=_req_choice(data.get("remediation", "model"), _REMEDIATIONS, f"{ctx}.remediation"),
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True)
class ClosureEvent:
    """Append-only resolution record scoped to a single reviewed artifact digest."""

    finding_id: str
    reviewer: str
    reviewer_family: str
    reviewed_artifact_digest: str
    resolution: ClosureResolution
    evidence_note: str
    _KEYS = frozenset({
        "finding_id", "reviewer", "reviewer_family", "reviewed_artifact_digest", "resolution", "evidence_note",
    })

    def __post_init__(self) -> None:
        for attr in ("finding_id", "reviewer", "reviewer_family", "reviewed_artifact_digest", "evidence_note"):
            _req_str(getattr(self, attr), f"ClosureEvent.{attr}")
        object.__setattr__(self, "reviewer_family", self.reviewer_family.strip())
        if self.reviewer.strip().lower() == "builder" or self.reviewer_family.lower() == "builder":
            raise SchemaError("ClosureEvent: builder cannot self-close review findings")
        _req_choice(self.resolution, _RESOLUTIONS, "ClosureEvent.resolution")

    @classmethod
    def from_dict(cls, raw: Any, ctx: str = "ClosureEvent") -> ClosureEvent:
        data = _req_mapping(raw, ctx)
        _deny_unknown(data, cls._KEYS, ctx)
        return cls(
            finding_id=_req_str(data.get("finding_id"), f"{ctx}.finding_id"),
            reviewer=_req_str(data.get("reviewer"), f"{ctx}.reviewer"),
            reviewer_family=_req_str(data.get("reviewer_family"), f"{ctx}.reviewer_family"),
            reviewed_artifact_digest=_req_str(data.get("reviewed_artifact_digest"), f"{ctx}.reviewed_artifact_digest"),
            resolution=_req_choice(data.get("resolution"), _RESOLUTIONS, f"{ctx}.resolution"),
            evidence_note=_req_str(data.get("evidence_note"), f"{ctx}.evidence_note"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReviewLedger:
    """Structured critique ledger with automatic digest-based closure invalidation."""

    findings: tuple[ReviewFinding, ...] = ()
    closures: tuple[ClosureEvent, ...] = ()
    _KEYS = frozenset({"findings", "closures"})

    def __post_init__(self) -> None:
        _check_unique([f.finding_id for f in self.findings], "ReviewLedger.findings")
        by_id = {f.finding_id: f for f in self.findings}
        for event in self.closures:
            finding = by_id.get(event.finding_id)
            if finding is None:
                raise SchemaError(f"ReviewLedger: closure references unknown finding_id {event.finding_id!r}")
            if event.reviewer_family.strip().lower() != finding.reviewer_family.strip().lower():
                raise SchemaError(
                    f"ReviewLedger: closure reviewer_family {event.reviewer_family!r} "
                    f"!= finding reviewer_family {finding.reviewer_family!r} for {event.finding_id!r}"
                )

    def open_findings(self, current_artifact_digest: str) -> tuple[ReviewFinding, ...]:
        """Return findings still open at current_artifact_digest; stale closures auto-reopen."""
        digest = _req_str(current_artifact_digest, "current_artifact_digest")
        latest = {e.finding_id: e for e in self.closures if e.reviewed_artifact_digest == digest}
        return tuple(
            f for f in self.findings if not (f.finding_id in latest and latest[f.finding_id].resolution == "resolved")
        )

    @classmethod
    def from_dict(cls, raw: Any) -> ReviewLedger:
        data = _req_mapping(raw, "ReviewLedger")
        _deny_unknown(data, cls._KEYS, "ReviewLedger")
        return cls(
            findings=tuple(
                ReviewFinding.from_dict(x, f"findings[{i}]")
                for i, x in enumerate(_req_seq(data.get("findings", ()), "ReviewLedger.findings"))
            ),
            closures=tuple(
                ClosureEvent.from_dict(x, f"closures[{i}]")
                for i, x in enumerate(_req_seq(data.get("closures", ()), "ReviewLedger.closures"))
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))
