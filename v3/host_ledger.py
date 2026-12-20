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
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import pandas as pd

from v3.error_codes import CheckState, FailureCode, Violation
from v3.host_cleanroom import decision_to_dict, viol_from_dict, viol_to_dict, write_json_atomic, write_text_atomic

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None

__all__ = [
    "LedgerCorruptError",
    "commit_holdout_facts",
    "compute_eval_fingerprint",
    "deserialize_invariant_states",
    "deserialize_violations",
    "hash_bytes",
    "is_vault_isolated",
    "ledger_lock",
    "load_ledger_strict",
    "load_sealed_df",
    "load_sealed_snapshot",
    "record_tamper_breach",
    "reserve_holdout_look",
    "serialize_invariant_states",
    "serialize_violations",
    "vault_data_digest",
    "write_holdout_outputs",
]

_SEALED_CSVS = ("holdout.csv", "obs_holdout.csv", "sealed_holdout.csv", "truth.csv")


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
        raw = json.loads(ledger_path.read_text(encoding="utf-8"), object_pairs_hook=_no_dup_json_pairs)
    except LedgerCorruptError:
        raise
    except Exception as exc:
        raise LedgerCorruptError(f"Corrupt holdout ledger JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise LedgerCorruptError("Holdout ledger must be a JSON object")
    missing = sorted(_REQUIRED_LEDGER_KEYS - set(raw.keys()))
    if missing:
        raise LedgerCorruptError(f"Holdout ledger missing required keys: {missing}")
    if raw["status"] not in _VALID_STATUSES:
        raise LedgerCorruptError(f"Holdout ledger has invalid status: {raw['status']!r}")
    looks = raw["holdout_looks"]
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 0:
        raise LedgerCorruptError(f"Holdout ledger has invalid holdout_looks: {looks!r}")
    if raw["status"] == "committed" and looks < 1:
        raise LedgerCorruptError("Holdout ledger status='committed' with holdout_looks < 1")
    return dict(raw)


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
