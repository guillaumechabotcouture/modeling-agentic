"""Layer-2 transactional, file-locked single-look holdout ledger, vault loader, and fact store.

Provides advisory interprocess locking (`fcntl.flock`), write-ahead look reservation
before holdout data access, sticky breach persistence, config/vault fingerprinting, and
immutable factual evidence caching so `decide()` is always recomputed with current review
evidence and claim caps. Imports only Layer-0/2 modules + stdlib/pandas. Zero domain literals.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.host_brief import (
    canonical_cols_equal,
    extract_wape,
    fold_duplicates_full,
    render_brief_checked,
    render_host_numbers,
    render_publication_brief,
)
from v3.host_cleanroom import (
    decision_to_dict,
    read_text_nofollow,
    viol_from_dict,
    viol_to_dict,
    write_json_atomic,
    write_text_atomic,
)
from v3.schema import ClosureEvent, ReviewFinding, ReviewLedger, SchemaError

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None

__all__ = [
    "LedgerCorruptError",
    "apply_rolling_provenance",
    "check_pre_holdout_repair_allowed",
    "clone_for_branch",
    "commit_holdout_facts",
    "compute_eval_fingerprint",
    "compute_holdout_cfg_fingerprint",
    "compute_invariant_states",
    "deserialize_invariant_states",
    "deserialize_violations",
    "draws_identical",
    "extract_wape",
    "fold_audit_passed",
    "fold_duplicates_full",
    "hash_bytes",
    "is_vault_isolated",
    "ledger_lock",
    "load_ledger_strict",
    "load_sealed_df",
    "load_sealed_snapshot",
    "merge_critic_closure",
    "merge_stage2a_into",
    "parse_critic_findings",
    "promote_branch",
    "record_tamper_breach",
    "render_brief_checked",
    "render_host_numbers",
    "render_publication_brief",
    "repairable_pivotal_findings",
    "reserve_holdout_look",
    "restore_if_tampered",
    "restore_repair_tx",
    "salvage_timed_out_branches",
    "serialize_invariant_states",
    "serialize_violations",
    "snapshot_files",
    "snapshot_repair_tx",
    "vault_data_digest",
    "verify_dir_isolation",
    "write_holdout_outputs",
]

_REPAIRABLE_REMEDIATIONS = frozenset({"model", "analysis"})
_PIVOTAL_IMPACTS = frozenset({"pivotal_direction", "pivotal_magnitude"})

_SEALED_CSVS = ("holdout.csv", "obs_holdout.csv", "sealed_holdout.csv", "truth.csv")
_LOOK_KEYS = ("holdout_looks", "looks", "looks_count")
_NONEMPTY_LEDGER_KEYS = ("events", "look_records", "facts", "breach_reasons")
_ACTIVE_RES_KEYS = ("pending_reservation", "reservation", "reserved_fingerprint", "committed_fingerprint", "first_digest")
_PROBE_CODES = (
    FailureCode.CONSERVATION_VIOLATION,
    FailureCode.TIMESTEP_CONVERGENCE_FAIL,
    FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL,
    FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL,
    FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL,
    FailureCode.PRICE_SCALING_INVARIANCE_FAIL,
    FailureCode.TREATED_BILLED_MISMATCH,
)


class LedgerCorruptError(RuntimeError):
    """Raised when the persistent single-look holdout ledger is malformed or tampered."""


def hash_bytes(raw: bytes) -> str:
    """Return prefixed SHA-256 digest of raw bytes."""
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def resolve_vault_csv(vault_root: Path, holdout_csv_path: str | Path | None = None) -> Path | None:
    """Resolve a non-symlink sealed holdout CSV inside vault_root or explicit holdout_csv_path."""
    if holdout_csv_path is not None:
        p = Path(holdout_csv_path)
        return p.resolve() if (p.is_file() and not p.is_symlink()) else None
    if not vault_root.is_dir():
        return None
    for name in _SEALED_CSVS:
        cand = vault_root / name
        if cand.is_file() and not cand.is_symlink() and cand.resolve().is_relative_to(vault_root):
            return cand.resolve()
    csvs = sorted(
        p.resolve()
        for p in vault_root.glob("*.csv")
        if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(vault_root)
    )
    return csvs[0] if len(csvs) == 1 else None


def is_vault_isolated(app_root: Path, vault_root: Path, holdout_csv_path: str | Path | None = None) -> bool:
    """Verify vault_root and optional holdout_csv_path do not overlap app_root."""
    if vault_root == app_root or app_root in vault_root.parents or vault_root in app_root.parents:
        return False
    if holdout_csv_path is not None and Path(holdout_csv_path).resolve().is_relative_to(app_root):
        return False
    return True


def vault_data_digest(
    vault_root: Path,
    *,
    obs_holdout_df: pd.DataFrame | None = None,
    holdout_csv_path: str | Path | None = None,
) -> str:
    """Compute SHA-256 over the sealed holdout dataset without modifying workspace state."""
    if obs_holdout_df is not None:
        return hash_bytes(obs_holdout_df.to_csv(index=False).encode("utf-8"))
    csv_p = resolve_vault_csv(vault_root, holdout_csv_path)
    return hash_bytes(csv_p.read_bytes()) if csv_p is not None else "missing"


def load_sealed_snapshot(
    vault_root: Path,
    *,
    obs_holdout_df: pd.DataFrame | None = None,
    holdout_csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """Read sealed holdout once and return (DataFrame, canonical SHA-256 digest) from the same snapshot."""
    if obs_holdout_df is not None:
        df = obs_holdout_df.copy()
        return df, hash_bytes(df.to_csv(index=False).encode("utf-8"))
    csv_p = resolve_vault_csv(vault_root, holdout_csv_path)
    if csv_p is None:
        return None, "missing"
    raw = csv_p.read_bytes()
    import io

    return pd.read_csv(io.BytesIO(raw)), hash_bytes(raw)


def load_sealed_df(
    vault_root: Path,
    *,
    obs_holdout_df: pd.DataFrame | None = None,
    holdout_csv_path: str | Path | None = None,
) -> pd.DataFrame | None:
    """Load sealed holdout DataFrame after write-ahead reservation."""
    if obs_holdout_df is not None:
        return obs_holdout_df.copy()
    csv_p = resolve_vault_csv(vault_root, holdout_csv_path)
    return pd.read_csv(csv_p) if csv_p is not None else None


def compute_eval_fingerprint(spec_map: Mapping[str, Any], holdout_data_digest: str) -> str:
    """Bind cached holdout numerical facts to the full evaluation config and sealed dataset."""
    payload = {**dict(spec_map), "holdout_data_digest": str(holdout_data_digest)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hash_bytes(encoded)


@contextlib.contextmanager
def ledger_lock(ledger_path: Path) -> Iterator[None]:
    """Serialize concurrent holdout evaluations with an exclusive advisory file lock."""
    lock_path = ledger_path.with_name(f"{ledger_path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
        yield
    finally:
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _default_ledger() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "status": "unopened",
        "holdout_looks": 0,
        "first_digest": None,
        "breach": False,
        "breach_reasons": [],
        "facts": {},
        "events": [],
    }


_REQUIRED_LEDGER_KEYS = frozenset({"schema_version", "status", "holdout_looks", "first_digest", "breach", "facts", "events"})
_VALID_STATUSES = frozenset({"unopened", "in_progress", "committed"})


def _no_dup_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise LedgerCorruptError(f"Duplicate JSON key in holdout ledger: {k!r}")
        out[k] = v
    return out


def load_ledger_strict(ledger_path: Path) -> dict[str, Any]:
    """Load persistent holdout ledger or raise LedgerCorruptError on malformed/symlinked/incomplete files."""
    if ledger_path.is_symlink():
        raise LedgerCorruptError(f"Refusing symlinked ledger: {ledger_path}")
    if not ledger_path.exists():
        return _default_ledger()
    try:
        raw = json.loads(read_text_nofollow(ledger_path), object_pairs_hook=_no_dup_json_pairs)
    except LedgerCorruptError:
        raise
    except Exception as exc:
        raise LedgerCorruptError(f"Corrupt holdout ledger JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise LedgerCorruptError("Holdout ledger must be a JSON object")
    missing = sorted(_REQUIRED_LEDGER_KEYS - set(raw.keys()))
    if missing:
        raise LedgerCorruptError(f"Holdout ledger missing required keys: {missing}")
    sv = raw["schema_version"]
    if isinstance(sv, bool) or sv != 2:
        raise LedgerCorruptError(f"Holdout ledger has unsupported schema_version: {sv!r}")
    if not isinstance(raw["breach"], bool):
        raise LedgerCorruptError(f"Holdout ledger breach must be bool, got {raw['breach']!r}")
    if raw["status"] not in _VALID_STATUSES:
        raise LedgerCorruptError(f"Holdout ledger has invalid status: {raw['status']!r}")
    looks = raw["holdout_looks"]
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 0:
        raise LedgerCorruptError(f"Holdout ledger has invalid holdout_looks: {looks!r}")
    if raw["status"] == "committed" and looks < 1:
        raise LedgerCorruptError("Holdout ledger status='committed' with holdout_looks < 1")
    return dict(raw)


def _check_ledger_fields_unopened(raw: Mapping[str, Any]) -> tuple[bool, str | None]:
    if raw.get("breach"):
        return False, "holdout_ledger_breach"
    if raw.get("status") != "unopened":
        return False, f"holdout_ledger_status_{raw.get('status')}"
    if raw.get("holdout_looks") != 0:
        return False, "holdout_ledger_holdout_looks_nonzero"
    for key in _LOOK_KEYS:
        if key in raw:
            val = raw[key]
            if isinstance(val, bool) or not isinstance(val, int) or val != 0:
                return False, f"holdout_ledger_{key}_nonzero"
    for key in _NONEMPTY_LEDGER_KEYS:
        if key in raw and (not isinstance(raw[key], (list, dict)) or len(raw[key]) != 0):
            return False, f"holdout_ledger_{key}_nonempty"
    for key in _ACTIVE_RES_KEYS:
        if raw.get(key) is not None:
            return False, f"holdout_ledger_{key}_active"
    return True, None


def check_pre_holdout_repair_allowed(ledger_path: Path) -> tuple[bool, str | None]:
    """Fail-closed check ensuring persistent holdout ledger has valid schema and zero looks before repair."""
    lp = Path(ledger_path)
    if lp.is_symlink():
        return False, "holdout_ledger_symlink"
    if not lp.exists():
        return True, None
    try:
        raw = load_ledger_strict(lp)
    except Exception as exc:
        return False, f"holdout_ledger_invalid:{type(exc).__name__}"
    return _check_ledger_fields_unopened(raw)


def reserve_holdout_look(
    ledger_path: Path,
    ledger: dict[str, Any],
    *,
    digest: str,
    eval_fingerprint: str,
) -> dict[str, Any]:
    """Durably record an in-progress first look BEFORE loading holdout truth or running cleanroom."""
    ledger["status"] = "in_progress"
    ledger["holdout_looks"] = max(1, int(ledger.get("holdout_looks", 0)) + 1)
    ledger["first_digest"] = digest
    ledger["reserved_fingerprint"] = eval_fingerprint
    ledger.setdefault("events", []).append(
        {"event": "reserve", "digest": digest, "eval_fingerprint": eval_fingerprint, "look": ledger["holdout_looks"]}
    )
    write_json_atomic(ledger_path, ledger)
    return ledger


def commit_holdout_facts(
    ledger_path: Path,
    ledger: dict[str, Any],
    *,
    digest: str,
    eval_fingerprint: str,
    facts: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist immutable numerical holdout evidence BEFORE publishing workspace outputs."""
    ledger["status"] = "committed"
    ledger["first_digest"] = digest
    ledger["committed_fingerprint"] = eval_fingerprint
    ledger.setdefault("facts", {})[digest] = {"eval_fingerprint": eval_fingerprint, **dict(facts)}
    ledger.setdefault("events", []).append(
        {"event": "commit", "digest": digest, "eval_fingerprint": eval_fingerprint, "look": ledger["holdout_looks"]}
    )
    write_json_atomic(ledger_path, ledger)
    return ledger


def record_tamper_breach(
    ledger_path: Path,
    ledger: dict[str, Any],
    *,
    digest: str,
    reason: str,
) -> tuple[int, dict[str, Any]]:
    """Persist a sticky HOLDOUT_EXPOSURE_BREACH event so reverting cannot erase the breach."""
    looks = int(ledger.get("holdout_looks", 1)) + 1
    ledger["holdout_looks"] = looks
    ledger["breach"] = True
    reasons = list(ledger.get("breach_reasons", []))
    if reason not in reasons:
        reasons.append(reason)
    ledger["breach_reasons"] = reasons
    ledger.setdefault("events", []).append({"event": "breach", "digest": digest, "look": looks, "reason": reason})
    write_json_atomic(ledger_path, ledger)
    return looks, ledger


def serialize_invariant_states(states: Mapping[FailureCode, CheckState]) -> dict[str, str]:
    """Encode FailureCode -> CheckState map for JSON ledger persistence."""
    return {code.value: state.value for code, state in states.items()}


def deserialize_invariant_states(raw: Mapping[str, str]) -> dict[FailureCode, CheckState]:
    """Decode FailureCode -> CheckState map from JSON ledger persistence."""
    return {FailureCode(str(k)): CheckState(str(v)) for k, v in raw.items()}


def serialize_violations(viols: Sequence[Violation]) -> list[dict[str, Any]]:
    """Encode Violation tuple/list for immutable ledger storage."""
    return [viol_to_dict(v) for v in viols]


def deserialize_violations(raw: Sequence[Mapping[str, Any]]) -> tuple[Violation, ...]:
    """Decode Violation tuple from immutable ledger storage."""
    return tuple(viol_from_dict(v) for v in raw)


def write_holdout_outputs(app_root: Path, receipt: Any, scen_df: pd.DataFrame | None) -> tuple[str, str]:
    """Atomically write scenarios.csv, host_holdout_receipt.json, and host_decision.json."""
    out_dir = app_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    scen_path, scen_sha = "", str(getattr(receipt, "scenarios_sha256", "") or "")
    if scen_df is not None and not scen_df.empty:
        sp = out_dir / "scenarios.csv"
        csv_text = scen_df.to_csv(index=False)
        write_text_atomic(sp, csv_text)
        scen_path, scen_sha = str(sp), hash_bytes(csv_text.encode("utf-8"))
    r_dict = receipt.to_dict()
    if scen_path:
        r_dict["scenarios_csv_path"], r_dict["scenarios_sha256"] = scen_path, scen_sha
    write_json_atomic(out_dir / "host_holdout_receipt.json", r_dict)
    write_json_atomic(out_dir / "host_decision.json", decision_to_dict(receipt.decision))
    return scen_path, scen_sha


# ---------------------------------------------------------------------------
# Host Invariant State Aggregation, Config Fingerprinting & Token Rendering
# ---------------------------------------------------------------------------


def compute_invariant_states(
    violations: Sequence[Violation],
    f: Any,
    required: Sequence[FailureCode] = (),
) -> dict[FailureCode, CheckState]:
    """Compute four-state invariant map from violations and stage execution flags."""
    failed = {v.code for v in violations if v.state == CheckState.FAIL}
    unver = {v.code for v in violations if v.state == CheckState.UNVERIFIED}
    req_set = set(required)
    sealed = f.manifest_ok and f.digest_ok and f.posterior_audited and f.cleanroom_ran and f.holdout_seal_ok
    rows = (
        (FailureCode.SCHEMA_VALIDATION_ERROR, f.manifest_ok, False),
        (FailureCode.FROZEN_INTEGRITY_VIOLATION, f.digest_ok, False),
        (FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, f.posterior_audited, False),
        (FailureCode.CLEANROOM_REPLAY_MISMATCH, f.cleanroom_ran, False),
        (FailureCode.HOLDOUT_EXPOSURE_BREACH, f.cleanroom_ran and f.holdout_seal_ok, False),
        (FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL, sealed, False),
        (FailureCode.POSTERIOR_RHAT_FAIL, f.posterior_audited, True),
        (FailureCode.POSTERIOR_ESS_FAIL, f.posterior_audited, True),
        (FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, f.posterior_audited, True),
        (FailureCode.TRAIN_FIT_FAIL, f.train_ran, True),
        (FailureCode.ROLLING_FIT_FAIL, f.rolling_ran, True),
        *((c, f.probes_ran, not f.probes_required) for c in _PROBE_CODES),
    )
    out: dict[FailureCode, CheckState] = {}
    for code, ran, opt in rows:
        is_opt = opt and (code not in req_set)
        if code in failed:
            out[code] = CheckState.FAIL
        elif code in unver:
            out[code] = CheckState.UNVERIFIED
        else:
            out[code] = CheckState.PASS if ran else (CheckState.NOT_APPLICABLE if is_opt else CheckState.UNVERIFIED)
    if f.unsupported_invariants:
        out[FailureCode.UNVERIFIED_REQUIRED_INVARIANT] = CheckState.UNVERIFIED
    return out


def merge_stage2a_into(
    viols: Sequence[Violation],
    ist: Mapping[FailureCode, CheckState],
    s2a: Any,
) -> tuple[list[Violation], dict[FailureCode, CheckState]]:
    """Merge Stage-2a violations, decision blockers (incl. self_abstain), and invariant states."""
    if s2a is None:
        return list(viols), dict(ist)
    merged_v, out_ist = list(viols), dict(ist)
    seen = {(v.code, v.subject, v.detail) for v in merged_v}
    extra_v = tuple(s2a.violations) + tuple(s2a.decision.blocking_violations) + tuple(s2a.decision.restricting_violations)
    for v in extra_v:
        if (v.code, v.subject, v.detail) not in seen:
            merged_v.append(v)
            seen.add((v.code, v.subject, v.detail))
    for code, state in s2a.invariant_states.items():
        if state == CheckState.FAIL:
            out_ist[code] = CheckState.FAIL
        elif state == CheckState.UNVERIFIED and out_ist.get(code) != CheckState.FAIL:
            out_ist[code] = CheckState.UNVERIFIED
        elif state == CheckState.PASS and out_ist.get(code) == CheckState.NOT_APPLICABLE:
            out_ist[code] = CheckState.PASS
    for v in merged_v:
        if v.state == CheckState.FAIL:
            out_ist[v.code] = CheckState.FAIL
    return merged_v, out_ist


def compute_holdout_cfg_fingerprint(cfg: Any, pol: PolicyThresholds) -> str:
    """Compute canonical fingerprint over HoldoutEvalConfig and effective PolicyThresholds."""
    scens = tuple(dict.fromkeys((cfg.baseline_scenario, *cfg.scenarios)))
    train_dig = hash_bytes(cfg.obs_train_df.to_csv(index=False).encode("utf-8")) if cfg.obs_train_df is not None else "none"
    drv_dig = {k: hash_bytes(v.to_csv(index=False).encode("utf-8")) for k, v in sorted(cfg.driver_dfs.items())}
    spec_map: dict[str, Any] = {
        "origin": repr(cfg.origin), "horizon": repr(cfg.horizon), "scenarios": list(scens),
        "baseline_scenario": cfg.baseline_scenario, "is_deep": bool(cfg.is_deep),
        "driver_mode": cfg.driver_mode, "allowed_drv": sorted(cfg.allowed_realized_drivers) if cfg.allowed_realized_drivers else None,
        "train_dig": train_dig, "drv_dig": drv_dig, "max_eval_draws": int(cfg.max_eval_draws),
        "discount_rate": float(cfg.discount_rate), "periods_per_year": float(cfg.periods_per_year),
        "scored_targets": list(cfg.scored_targets), "rhat_max": pol.rhat_max,
        "ess_min": pol.ess_min_deep if cfg.is_deep else pol.ess_min_standard,
    }
    if getattr(cfg, "policy_information_cutoff", None) is not None:
        spec_map["policy_information_cutoff"] = repr(cfg.policy_information_cutoff)
    return compute_eval_fingerprint(spec_map, "cfg_only")


# ---------------------------------------------------------------------------
# Strict Cross-Family ReviewLedger Parsing, Closure Merge & Tamper Snapshots
# ---------------------------------------------------------------------------


def _parse_finding_items(
    raw_findings: Sequence[Any] | None,
    *,
    committed_digest: str,
    critic_family: str,
    ctx_prefix: str = "critic_findings",
) -> tuple[ReviewFinding, ...]:
    if raw_findings is None:
        raise SchemaError(f"{ctx_prefix} returned None instead of a list of findings")
    if isinstance(raw_findings, (str, bytes, Mapping)) or not isinstance(raw_findings, Sequence):
        raise SchemaError(f"{ctx_prefix} must be a sequence of finding mappings, got {type(raw_findings).__name__}")
    parsed: list[ReviewFinding] = []
    for idx, item in enumerate(raw_findings):
        if isinstance(item, ReviewFinding):
            payload = item.to_dict()
        elif isinstance(item, Mapping):
            payload = dict(item)
        else:
            raise SchemaError(f"{ctx_prefix}[{idx}]: expected mapping, got {type(item).__name__}")
        if "artifact_digest" in payload and payload["artifact_digest"] != committed_digest:
            raise SchemaError(f"{ctx_prefix}[{idx}]: artifact_digest {payload['artifact_digest']!r} != {committed_digest!r}")
        payload.setdefault("reviewer", f"{critic_family}_critic")
        payload["reviewer_family"] = critic_family
        payload["artifact_digest"] = committed_digest
        parsed.append(ReviewFinding.from_dict(payload, ctx=f"{ctx_prefix}[{idx}]"))
    return tuple(parsed)


def parse_critic_findings(
    raw_findings: Sequence[Any] | None,
    *,
    committed_digest: str,
    critic_family: str,
) -> ReviewLedger:
    """Strictly parse cross-family ReviewFinding payloads bound to committed_digest."""
    return ReviewLedger(findings=_parse_finding_items(raw_findings, committed_digest=committed_digest, critic_family=critic_family))


def _parse_closure_events(
    raw_closures: Any,
    *,
    committed_digest: str,
    critic_family: str,
) -> tuple[ClosureEvent, ...]:
    if isinstance(raw_closures, (str, bytes, Mapping)) or not isinstance(raw_closures, Sequence):
        raise SchemaError(f"closures must be a sequence, got {type(raw_closures).__name__}")
    events: list[ClosureEvent] = []
    for idx, item in enumerate(raw_closures):
        if isinstance(item, ClosureEvent):
            payload = item.to_dict()
        elif isinstance(item, Mapping):
            payload = dict(item)
        else:
            raise SchemaError(f"closures[{idx}]: expected mapping, got {type(item).__name__}")
        for key in ("reviewer", "reviewer_family"):
            if str(payload.get(key, "")).strip().lower() == "builder":
                raise SchemaError(f"closures[{idx}]: builder cannot self-close review findings")
        if "reviewed_artifact_digest" in payload and payload["reviewed_artifact_digest"] != committed_digest:
            raise SchemaError(
                f"closures[{idx}]: reviewed_artifact_digest {payload['reviewed_artifact_digest']!r} != {committed_digest!r}"
            )
        if "reviewer_family" in payload and str(payload["reviewer_family"]).strip().lower() != critic_family.strip().lower():
            raise SchemaError(f"closures[{idx}]: reviewer_family {payload['reviewer_family']!r} != {critic_family!r}")
        payload.setdefault("reviewer", f"{critic_family}_critic")
        payload["reviewer_family"] = critic_family
        payload["reviewed_artifact_digest"] = committed_digest
        events.append(ClosureEvent.from_dict(payload, ctx=f"closures[{idx}]"))
    return tuple(events)


def merge_critic_closure(
    raw_payload: Any,
    *,
    ledger_a: ReviewLedger,
    committed_digest: str,
    critic_family: str,
) -> ReviewLedger:
    """Append-only merge of digest-bound critic closures and new findings onto ledger_a."""
    if not isinstance(raw_payload, Mapping):
        raise SchemaError(f"critic_closure_fn must return a mapping, got {type(raw_payload).__name__}")
    unknown = sorted(str(k) for k in raw_payload if k not in ("closures", "new_findings"))
    if unknown:
        raise SchemaError(f"critic_closure_fn returned unknown keys: {unknown}")
    if "closures" not in raw_payload or "new_findings" not in raw_payload:
        raise SchemaError("critic_closure_fn payload must contain both 'closures' and 'new_findings'")
    new_closures = _parse_closure_events(raw_payload["closures"], committed_digest=committed_digest, critic_family=critic_family)
    new_findings = _parse_finding_items(
        raw_payload["new_findings"], committed_digest=committed_digest, critic_family=critic_family, ctx_prefix="new_findings"
    )
    return ReviewLedger(findings=ledger_a.findings + new_findings, closures=ledger_a.closures + new_closures)


def repairable_pivotal_findings(ledger: ReviewLedger, digest: str) -> tuple[ReviewFinding, ...]:
    """Return open pivotal findings eligible for builder model/analysis repair."""
    return tuple(
        f for f in ledger.open_findings(digest)
        if f.impact in _PIVOTAL_IMPACTS and f.remediation in _REPAIRABLE_REMEDIATIONS
    )


def verify_dir_isolation(app_dir: Path, state_dir: Path, vault_dir: Path) -> None:
    """Verify app_dir, state_dir, and vault_dir are pairwise non-overlapping."""
    pairs = (
        ("vault_dir", vault_dir, "app_dir", app_dir),
        ("vault_dir", vault_dir, "state_dir", state_dir),
        ("state_dir", state_dir, "app_dir", app_dir),
    )
    for na, pa, nb, pb in pairs:
        ar, br = pa.resolve(), pb.resolve()
        if ar == br or ar in br.parents or br in ar.parents:
            raise ValueError(f"{na} ({ar}) must be strictly isolated from {nb} ({br})")


def snapshot_files(paths: Sequence[Path]) -> list[tuple[Path, bytes, str]]:
    """Capture content bytes and SHA-256 of existing non-symlink files."""
    snaps: list[tuple[Path, bytes, str]] = []
    for p in paths:
        if p.is_file() and not p.is_symlink():
            raw = p.read_bytes()
            snaps.append((p, raw, hashlib.sha256(raw).hexdigest()))
    return snaps


def restore_if_tampered(snapshots: Sequence[tuple[Path, bytes, str]]) -> list[str]:
    """Verify snapshotted files remain unaltered; restore any modified/deleted/symlinked file."""
    restored: list[str] = []
    for path, orig_bytes, orig_sha in snapshots:
        tampered = path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != orig_sha
        if tampered:
            if path.is_symlink() or path.exists():
                path.unlink()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(orig_bytes)
            restored.append(path.name)
    return restored


def _frame_numeric_equal(full_df: pd.DataFrame, fold_df: pd.DataFrame) -> bool:
    if full_df.shape != fold_df.shape or full_df.empty:
        return False
    shared = [
        c for c in full_df.columns
        if c not in ("draw_id", "hypothesis_id")
        and c in fold_df.columns
        and pd.api.types.is_numeric_dtype(full_df[c])
        and pd.api.types.is_numeric_dtype(fold_df[c])
    ]
    if not shared:
        return False
    return canonical_cols_equal(
        {c: full_df[c].to_numpy(dtype=float) for c in shared},
        {c: fold_df[c].to_numpy(dtype=float) for c in shared},
    )


def draws_identical(full_draws: pd.DataFrame, fold_draws: pd.DataFrame) -> bool:
    """Return True when fold draws match full draws identically overall or for any ensemble hypothesis."""
    if "hypothesis_id" in full_draws.columns and "hypothesis_id" in fold_draws.columns:
        for hid in dict.fromkeys(full_draws["hypothesis_id"].tolist()):
            f_h = full_draws.loc[full_draws["hypothesis_id"] == hid].reset_index(drop=True)
            r_h = fold_draws.loc[fold_draws["hypothesis_id"] == hid].reset_index(drop=True)
            if _frame_numeric_equal(f_h, r_h):
                return True
        return False
    return _frame_numeric_equal(full_draws, fold_draws)


def fold_audit_passed(manifest: Any, post_sum: Mapping[str, Any], fold_key: str) -> bool:
    """Return True iff every active hypothesis registered fold_key with zero audit violations."""
    hyps = post_sum.get("hypotheses")
    if not isinstance(hyps, Mapping):
        return False
    for hyp in manifest.active_hypotheses:
        h_rec = hyps.get(hyp.id)
        folds = h_rec.get("folds") if isinstance(h_rec, Mapping) else None
        if not isinstance(folds, Mapping) or fold_key not in folds or folds[fold_key] != 0:
            return False
    return True


def apply_rolling_provenance(
    r_dict: dict[str, Any],
    fold_key: str | None,
    require_fold: bool,
    fold_info: tuple[bool, bool],
) -> list[Violation]:
    """Stamp honest rolling_mode/independent_out_of_sample provenance and return any fold-duplicate violation."""
    fold_audited, draws_distinct = fold_info
    if fold_key is None:
        r_dict["rolling_mode"] = "retrospective_replay"
        r_dict["independent_out_of_sample"] = False
        return []
    r_dict["fold_key"] = fold_key
    if not draws_distinct:
        r_dict["rolling_mode"] = "unverified_duplicate_fold"
        r_dict["independent_out_of_sample"] = False
        r_dict["fold_identical_to_full"] = True
        if require_fold:
            msg = "fold posterior draws are identical to full posterior"
            return [Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.FAIL, "rolling:fold_provenance", detail=msg)]
        return []
    r_dict["rolling_mode"] = "out_of_sample" if fold_audited else "unverified_fold_audit"
    r_dict["independent_out_of_sample"] = bool(fold_audited)
    return []


def clone_for_branch(app_dir: Path, branch_dir: Path, state_dir: Path, *, exclude_roots: Sequence[str] = ()) -> None:
    """Clone workspace into an isolated branch directory excluding symlinks, hardlinks, state_dir, and exclude_roots."""
    if branch_dir.exists():
        shutil.rmtree(branch_dir)
    branch_dir.parent.mkdir(parents=True, exist_ok=True)
    app_res, state_res, ex_set = app_dir.resolve(), state_dir.resolve(), frozenset(r.lower() for r in exclude_roots)

    def _skip(p, is_root):
        if p.name in ("__pycache__", ".git") or (is_root and p.name.lower() in ex_set) or p.is_symlink():
            return True
        return (not p.is_dir() and p.lstat().st_nlink != 1) or p.resolve() == state_res

    def _ignore(src, names):
        src_p = Path(src).resolve()
        return {n for n in names if _skip(src_p / n, src_p == app_res)}

    shutil.copytree(app_dir, branch_dir, symlinks=False, ignore=_ignore)


def promote_branch(branch_dir: Path, app_dir: Path) -> None:
    """Stage-validate and promote model/ and output/ from winning branch with rollback safety."""
    branch_res = branch_dir.resolve()
    for sub in ("model", "output"):
        src = branch_dir / sub
        if not src.exists():
            continue
        for item in [src, *src.rglob("*")]:
            if item.is_symlink() and not item.resolve().is_relative_to(branch_res):
                raise SchemaError(f"Branch artifact symlink escapes {branch_res}: {item}")
    for sub in ("model", "output"):
        src, dst = branch_dir / sub, app_dir / sub
        if not src.exists():
            continue
        stage, backup = app_dir / f".promote_{sub}_new", app_dir / f".promote_{sub}_bak"
        for tmp in (stage, backup):
            if tmp.exists():
                shutil.rmtree(tmp)
        shutil.copytree(src, stage, symlinks=False)
        if dst.exists():
            dst.rename(backup)
        try:
            stage.rename(dst)
        except Exception:
            if backup.exists() and not dst.exists():
                backup.rename(dst)
            raise
        finally:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)


def snapshot_repair_tx(app_dir: Path, state_dir: Path, tx_bak: Path) -> None:
    """Snapshot app_dir/{model,output} and state_dir/{stage2a_receipt,review_ledger}.json before repair commit."""
    if tx_bak.exists():
        shutil.rmtree(tx_bak)
    tx_bak.mkdir(parents=True, exist_ok=True)
    for sub in ("model", "output"):
        src = app_dir / sub
        if src.exists():
            shutil.copytree(src, tx_bak / sub, symlinks=True)
    for fname in ("stage2a_receipt.json", "review_ledger.json"):
        src = state_dir / fname
        if src.is_file() and not src.is_symlink():
            shutil.copy2(src, tx_bak / fname)


def _restore_dir_staged(app_dir: Path, sub: str, bak: Path) -> None:
    dst = app_dir / sub
    if not bak.exists():
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        return
    stage, old = app_dir / f".restore_{sub}_new", app_dir / f".restore_{sub}_old"
    for tmp in (stage, old):
        if tmp.is_symlink():
            tmp.unlink()
        elif tmp.exists():
            shutil.rmtree(tmp)
    shutil.copytree(bak, stage, symlinks=True)
    if dst.is_symlink() or dst.exists():
        dst.rename(old)
    try:
        stage.rename(dst)
    except Exception:
        if (old.is_symlink() or old.exists()) and not (dst.is_symlink() or dst.exists()):
            old.rename(dst)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise
    if old.is_symlink():
        old.unlink()
    elif old.exists():
        shutil.rmtree(old, ignore_errors=True)


def restore_repair_tx(app_dir: Path, state_dir: Path, tx_bak: Path) -> None:
    """Restore app_dir/{model,output} and state_dir/{stage2a_receipt,review_ledger}.json via staged swap."""
    for sub in ("model", "output"):
        _restore_dir_staged(app_dir, sub, tx_bak / sub)
    for fname in ("stage2a_receipt.json", "review_ledger.json"):
        dst, bak = state_dir / fname, tx_bak / fname
        if bak.exists():
            tmp = state_dir / f".{fname}.restore.tmp"
            shutil.copy2(bak, tmp)
            os.replace(tmp, dst)
        elif dst.exists() or dst.is_symlink():
            dst.unlink()


def _snapshot_salvage_dir(bdir: Path, snap_dir: Path) -> Path | None:
    if bdir.is_symlink() or not bdir.is_dir():
        return None
    iface_p, man_p = bdir / "model" / "interface.py", bdir / "output" / "manifest.yaml"
    if iface_p.is_symlink() or not iface_p.is_file() or man_p.is_symlink() or not man_p.is_file():
        return None
    for sub in ("model", "output"):
        root = bdir / sub
        if root.is_symlink() or not root.is_dir() or any(p.is_symlink() for p in root.rglob("*")):
            return None
    if snap_dir.is_symlink():
        snap_dir.unlink()
    elif snap_dir.exists():
        shutil.rmtree(snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("model", "output"):
        shutil.copytree(
            bdir / sub, snap_dir / sub, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git")
        )
    return snap_dir


def salvage_timed_out_branches(
    branch_specs: Sequence[tuple[str, Path]],
    timed_out: Sequence[str],
    terminated_ids: Sequence[str],
    eval_fn: Any,
    state_dir: Path,
) -> tuple[list[tuple[str, Path, Any]], list[str]]:
    """Evaluate confirmed-terminated timed-out branches via symlink-free immutable snapshots."""
    salvaged: list[tuple[str, Path, Any]] = []
    still_out: list[str] = []
    t_set, term_set = set(timed_out), set(terminated_ids)
    for bid, bdir in branch_specs:
        if bid not in t_set:
            continue
        if bid in term_set:
            try:
                snap = _snapshot_salvage_dir(bdir, state_dir / "salvage" / bid)
                if snap is not None:
                    rcpt = eval_fn(snap, None)
                    if rcpt.decision.stage2a_unlock_allowed:
                        salvaged.append((bid, snap, rcpt))
                        continue
            except Exception:
                pass
        still_out.append(bid)
    return salvaged, sorted(still_out)
