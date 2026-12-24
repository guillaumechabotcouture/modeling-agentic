"""Layer-2 transactional, file-locked single-look holdout ledger, vault loader, and fact store.

Provides advisory interprocess locking (`fcntl.flock`), write-ahead look reservation
before holdout data access, sticky breach persistence, config/vault fingerprinting, and
immutable factual evidence caching so `decide()` is always recomputed with current review
evidence and claim caps. Imports only Layer-0/2 modules + stdlib/pandas. Zero domain literals.
"""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import os
import shutil
import stat
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation, fin_float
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
from v3.lib.v5_audit_helpers import (
    apply_rolling_provenance_impl as apply_rolling_provenance,
    build_holdout_cfg_spec_map,
    check_ledger_fields_unopened as _check_ledger_fields_unopened,
    has_valid_holdout_receipt_on_disk,
    release_unscored_look as _release_unscored_look,
    sanitize_public_holdout_receipt,
)
from v3.schema import ClosureEvent, ReviewFinding, ReviewLedger, SchemaError, _bound_cmp_key, no_dup_json_pairs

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
    "load_heldout_trial_rows",
    "load_ledger_strict",
    "load_sealed_df",
    "load_sealed_snapshot",
    "load_sealed_snapshot_bundle",
    "merge_critic_closure",
    "merge_stage2a_into",
    "parse_critic_findings",
    "parse_heldout_trial_text",
    "promote_branch",
    "record_tamper_breach",
    "release_unscored_holdout_look",
    "render_brief_checked",
    "render_host_numbers",
    "render_publication_brief",
    "repairable_pivotal_findings",
    "reserve_holdout_look",
    "resolve_heldout_trial_csv",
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
_PROBE_CODES = (
    FailureCode.CONSERVATION_VIOLATION,
    FailureCode.TIMESTEP_CONVERGENCE_FAIL,
    FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL,
    FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL,
    FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL,
    FailureCode.PRICE_SCALING_INVARIANCE_FAIL,
    FailureCode.TREATED_BILLED_MISMATCH,
)
_S2A_ONLY_CODES = frozenset((*_PROBE_CODES, FailureCode.TRAIN_FIT_FAIL, FailureCode.ROLLING_FIT_FAIL))


class LedgerCorruptError(RuntimeError):
    """Raised when the persistent single-look holdout ledger is malformed or tampered."""


def hash_bytes(raw):
    """Return prefixed SHA-256 digest of raw bytes."""
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


_APP_SUBS = ("model", "output")
_TX_FILES = ("stage2a_receipt.json", "review_ledger.json")
_TRIAL_NUM_PAIRS = (("observed_point", "estimate"), ("observed_ci_low", "ci_low"), ("observed_ci_high", "ci_high"))


def _paths_overlap(a, b):
    return a == b or a in b.parents or b in a.parents


def _is_trial_csv(path, explicit_trial_csv=None):
    ex = str(explicit_trial_csv).strip() if explicit_trial_csv is not None else ""
    return bool(ex and path.resolve() == Path(ex).resolve()) or (
        path.name not in _SEALED_CSVS and "trial" in path.name.lower()
    )


def _pick_vault_file(vault_root, explicit, names, glob_pat, skip_fn):
    if explicit is not None:
        return p.resolve() if ((p := Path(explicit)).is_file() and not p.is_symlink()) else None
    if not vault_root.is_dir() or vault_root.is_symlink():
        return None
    v_root = vault_root.resolve()
    ok = lambda p: p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(v_root) and not skip_fn(p)
    for name in names:
        if ok(cand := vault_root / name):
            return cand.resolve()
    hits = sorted(p.resolve() for p in vault_root.glob(glob_pat) if ok(p))
    return hits[0] if len(hits) == 1 else None


def resolve_vault_csv(vault_root, holdout_csv_path=None, *, heldout_trial_csv=None):
    """Resolve a non-symlink sealed holdout CSV inside vault_root or explicit holdout_csv_path."""
    return _pick_vault_file(vault_root, holdout_csv_path, _SEALED_CSVS, "*.csv", lambda p: _is_trial_csv(p, heldout_trial_csv))


def resolve_heldout_trial_csv(vault_root, heldout_trial_csv=None):
    """Resolve a non-symlink sealed heldout trial CSV from explicit path or vault_root."""
    return _pick_vault_file(vault_root, heldout_trial_csv, ("heldout_trial.csv",), "*trial*.csv", lambda p: p.name in _SEALED_CSVS)


def _read_bytes_nofollow(path):
    try:
        if path.is_symlink():
            raise OSError("symlink")
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise SchemaError(f"Refusing symlink/unreadable file {path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SchemaError(f"Refusing non-regular file: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _trial_opt_val(k, v, idx):
    if not v or k == "endpoint":
        return v or None
    fv = fin_float(v)
    if k == "year":
        val = int(fv) if fv is not None and fv.is_integer() else (v if fv is None else None)
        if val is not None:
            _bound_cmp_key(val, f"heldout_trial_csv row {idx}.year")
            return val
    elif fv is not None and (0.0 <= fv <= 1.0 if k == "p_value" else fv >= 0 and fv.is_integer()):
        return fv if k == "p_value" else int(fv)
    raise SchemaError(f"heldout_trial_csv row {idx}.{k}: invalid {v!r}")


def _parse_trial_row(hdr, vals, idx):
    if len(vals) != len(hdr):
        raise SchemaError(f"heldout_trial_csv row {idx}: expected {len(hdr)} fields, got {len(vals)}")
    rec = {k: v.strip() for k, v in zip(hdr, vals)}
    tid, exp_est, exp_ep = rec.get("trial_id", ""), rec.get("estimand_id", ""), rec.get("endpoint", "")
    est, src = exp_est or exp_ep, rec.get("source_ref") or rec.get("source_label", "")
    pt, lo, hi = (fin_float(rec.get(a) or rec.get(b, "")) for a, b in _TRIAL_NUM_PAIRS)
    if not (tid and est and src) or None in (pt, lo, hi) or not (lo <= pt <= hi):
        raise SchemaError(f"heldout_trial_csv row {idx}: invalid or incomplete trial row")
    yr = rec.get("year") or None
    return {
        "trial_id": tid, "estimand_id": est, "observed_point": pt, "observed_ci_low": lo,
        "observed_ci_high": hi, "source_ref": src, "unit": rec.get("unit") or None,
        "stratum": rec.get("stratum") or None, "period_start": rec.get("period_start") or yr,
        "period_end": rec.get("period_end") or yr,
        "has_explicit_estimand_id": bool(exp_est), "has_explicit_endpoint": bool(exp_ep),
        **{k: _trial_opt_val(k, rec[k], idx) for k in ("endpoint", "year", "n_clusters", "n_enrolled", "p_value") if k in rec},
    }


def parse_heldout_trial_text(text, source_name="heldout_trial.csv"):
    """Parse and validate heldout trial CSV text without touching the filesystem."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    if len(rows) < 2:
        raise SchemaError(f"Empty heldout_trial_csv (requires >= 1 data row): {source_name}")
    hdr = [h.strip() for h in rows[0]]
    h_set = set(hdr)
    req = (("trial_id",), ("estimand_id", "endpoint"), *_TRIAL_NUM_PAIRS, ("source_ref", "source_label"))
    if any(not h for h in hdr) or len(h_set) != len(hdr) or any(h_set.isdisjoint(cs) for cs in req):
        raise SchemaError(f"Invalid or incomplete heldout_trial_csv header: {hdr}")
    return [_parse_trial_row(hdr, vals, idx) for idx, vals in enumerate(rows[1:], 1)]


def load_heldout_trial_rows(csv_path):
    """Load and validate sealed heldout trial CSV rows without following symlinks."""
    try:
        text = _read_bytes_nofollow(Path(csv_path)).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SchemaError(f"Failed reading heldout_trial_csv {csv_path}: {exc}") from exc
    return parse_heldout_trial_text(text, str(csv_path))


def is_vault_isolated(app_root, vault_root, holdout_csv_path=None, heldout_trial_csv=None):
    """Verify vault_root and optional holdout/trial CSV paths do not overlap app_root."""
    return not _paths_overlap(vault_root, app_root) and not any(
        _paths_overlap(Path(raw).resolve(), app_root)
        for raw in (holdout_csv_path, heldout_trial_csv) if raw is not None and str(raw).strip()
    )


def _vault_snapshot_core(vault_root, obs_df, csv_path, trial_csv, trial_specs, *, load_df, load_trials=False):
    csv_p = None if obs_df is not None else resolve_vault_csv(vault_root, csv_path, heldout_trial_csv=trial_csv)
    raw = obs_df.to_csv(index=False).encode("utf-8") if obs_df is not None else (_read_bytes_nofollow(csv_p) if csv_p else None)
    obs_dig, df = ("missing" if raw is None else hash_bytes(raw)), None
    if load_df:
        df = obs_df.copy() if obs_df is not None else (
            pd.read_csv(io.BytesIO(raw), dtype={"stratum": str}) if raw is not None else None
        )
    if trial_csv is None and not any(getattr(t, "is_heldout", False) for t in trial_specs):
        return (df, obs_dig, (None, None, False)) if load_trials else (df, obs_dig)
    t_path = resolve_heldout_trial_csv(vault_root, trial_csv)
    t_raw = _read_bytes_nofollow(t_path) if t_path is not None else None
    dig = hash_bytes(f"{obs_dig}|{'missing' if t_raw is None else hash_bytes(t_raw)}".encode("utf-8"))
    t_bundle = (None, None, False)
    if load_trials and t_raw is not None:
        try:
            t_bundle = (parse_heldout_trial_text(t_raw.decode("utf-8"), str(t_path)), None, True)
        except (SchemaError, UnicodeDecodeError) as exc:
            t_bundle = (None, str(exc), True)
    return (df, dig, t_bundle) if load_trials else (df, dig)


def vault_data_digest(
    vault_root, *, obs_holdout_df=None, holdout_csv_path=None, heldout_trial_csv=None, trial_specs=(),
):
    """Compute SHA-256 over the sealed holdout dataset (plus optional trial CSV) without modifying state."""
    return _vault_snapshot_core(
        vault_root, obs_holdout_df, holdout_csv_path, heldout_trial_csv, trial_specs, load_df=False,
    )[1]


def load_sealed_snapshot(
    vault_root, *, obs_holdout_df=None, holdout_csv_path=None, heldout_trial_csv=None, trial_specs=(),
):
    """Read sealed holdout once and return (DataFrame, canonical SHA-256 digest) from the same snapshot."""
    return _vault_snapshot_core(
        vault_root, obs_holdout_df, holdout_csv_path, heldout_trial_csv, trial_specs, load_df=True,
    )


def load_sealed_snapshot_bundle(
    vault_root, *, obs_holdout_df=None, holdout_csv_path=None, heldout_trial_csv=None, trial_specs=(),
):
    """Read sealed holdout and optional sealed trial CSV once, returning (df, digest, (rows, err, present))."""
    return _vault_snapshot_core(
        vault_root, obs_holdout_df, holdout_csv_path, heldout_trial_csv, trial_specs, load_df=True, load_trials=True,
    )


def load_sealed_df(vault_root, *, obs_holdout_df=None, holdout_csv_path=None, heldout_trial_csv=None):
    """Load sealed holdout DataFrame after write-ahead reservation."""
    return _vault_snapshot_core(vault_root, obs_holdout_df, holdout_csv_path, heldout_trial_csv, (), load_df=True)[0]


def compute_eval_fingerprint(spec_map, holdout_data_digest):
    """Bind cached holdout numerical facts to the full evaluation config and sealed dataset."""
    raw = json.dumps({**dict(spec_map), "holdout_data_digest": str(holdout_data_digest)}, sort_keys=True, separators=(",", ":"))
    return hash_bytes(raw.encode("utf-8"))


@contextlib.contextmanager
def ledger_lock(ledger_path):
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


_REQUIRED_LEDGER_KEYS = frozenset({"schema_version", "status", "holdout_looks", "first_digest", "breach", "facts", "events"})
_VALID_STATUSES = frozenset({"unopened", "in_progress", "committed"})


def load_ledger_strict(ledger_path):
    """Load persistent holdout ledger or raise LedgerCorruptError on malformed/symlinked/incomplete files."""
    if ledger_path.is_symlink():
        raise LedgerCorruptError(f"Refusing symlinked ledger: {ledger_path}")
    if not ledger_path.exists():
        return {
            "schema_version": 2, "status": "unopened", "holdout_looks": 0, "first_digest": None,
            "breach": False, "breach_reasons": [], "facts": {}, "events": [],
        }
    try:
        raw = json.loads(read_text_nofollow(ledger_path), object_pairs_hook=lambda p: no_dup_json_pairs(p, "holdout ledger"))
    except LedgerCorruptError:
        raise
    except Exception as exc:
        raise LedgerCorruptError(f"Corrupt holdout ledger JSON: {exc}") from exc
    if not isinstance(raw, dict) or _REQUIRED_LEDGER_KEYS - set(raw):
        raise LedgerCorruptError("Holdout ledger must be a JSON object with all required keys")
    sv, br, st, looks = raw["schema_version"], raw["breach"], raw["status"], raw["holdout_looks"]
    if (
        isinstance(sv, bool) or sv != 2 or not isinstance(br, bool) or st not in _VALID_STATUSES
        or isinstance(looks, bool) or not isinstance(looks, int) or looks < 0 or (st == "committed" and looks < 1)
    ):
        raise LedgerCorruptError(f"Invalid holdout ledger fields: sv={sv!r}, status={st!r}, looks={looks!r}")
    return dict(raw)


def check_pre_holdout_repair_allowed(ledger_path):
    """Fail-closed check ensuring persistent holdout ledger has valid schema and zero looks before repair."""
    if (lp := Path(ledger_path)).is_symlink():
        return False, "holdout_ledger_symlink"
    if not lp.exists():
        return True, None
    try:
        return _check_ledger_fields_unopened(load_ledger_strict(lp))
    except Exception as exc:
        return False, f"holdout_ledger_invalid:{type(exc).__name__}"


def _write_ledger_event(ledger_path, ledger, kind, digest, look, **extra):
    ledger.setdefault("events", []).append({"event": kind, "digest": digest, "look": look, **extra})
    write_json_atomic(ledger_path, ledger)
    return ledger


def reserve_holdout_look(ledger_path, ledger, *, digest, eval_fingerprint):
    """Durably record an in-progress first look BEFORE loading holdout truth or running cleanroom."""
    looks = max(1, int(ledger.get("holdout_looks", 0)) + 1)
    ledger.update({"status": "in_progress", "holdout_looks": looks, "first_digest": digest, "reserved_fingerprint": eval_fingerprint})
    return _write_ledger_event(ledger_path, ledger, "reserve", digest, looks, eval_fingerprint=eval_fingerprint)


def commit_holdout_facts(ledger_path, ledger, *, digest, eval_fingerprint, facts):
    """Persist immutable numerical holdout evidence BEFORE publishing workspace outputs."""
    ledger.update({"status": "committed", "first_digest": digest, "committed_fingerprint": eval_fingerprint})
    ledger.setdefault("facts", {})[digest] = {"eval_fingerprint": eval_fingerprint, **dict(facts)}
    return _write_ledger_event(ledger_path, ledger, "commit", digest, ledger["holdout_looks"], eval_fingerprint=eval_fingerprint)


def release_unscored_holdout_look(ledger_path, ledger, *, digest, reason):
    """Release reserved look when holdout cleanroom failed before scoring any holdout rows."""
    return _release_unscored_look(ledger_path, ledger, digest=digest, reason=reason, write_fn=write_json_atomic)


def record_tamper_breach(ledger_path, ledger, *, digest, reason):
    """Persist a sticky HOLDOUT_EXPOSURE_BREACH event so reverting cannot erase the breach."""
    looks = int(ledger.get("holdout_looks", 1)) + 1
    reasons = list(dict.fromkeys((*ledger.get("breach_reasons", ()), reason)))
    ledger.update({"holdout_looks": looks, "breach": True, "breach_reasons": reasons})
    _write_ledger_event(ledger_path, ledger, "breach", digest, looks, reason=reason)
    return looks, ledger


def serialize_invariant_states(states):
    """Encode FailureCode -> CheckState map for JSON ledger persistence."""
    return {code.value: state.value for code, state in states.items()}


def deserialize_invariant_states(raw):
    """Decode FailureCode -> CheckState map from JSON ledger persistence."""
    return {FailureCode(str(k)): CheckState(str(v)) for k, v in raw.items()}


def serialize_violations(viols):
    """Encode Violation tuple/list for immutable ledger storage."""
    return [viol_to_dict(v) for v in viols]


def deserialize_violations(raw):
    """Decode Violation tuple from immutable ledger storage."""
    return tuple(viol_from_dict(v) for v in raw)


def write_holdout_outputs(app_root, receipt, scen_df, *, preserve_receipt=False):
    """Atomically write scenarios.csv, host_holdout_receipt.json, and host_decision.json."""
    out_dir = app_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    scen_path, scen_sha = "", str(getattr(receipt, "scenarios_sha256", "") or "")
    if not (preserve_receipt and has_valid_holdout_receipt_on_disk(app_root)):
        if scen_df is not None and not scen_df.empty:
            scen_path = str(sp := out_dir / "scenarios.csv")
            write_text_atomic(sp, csv_text := scen_df.to_csv(index=False))
            scen_sha = hash_bytes(csv_text.encode("utf-8"))
        write_json_atomic(
            out_dir / "host_holdout_receipt.json",
            sanitize_public_holdout_receipt(receipt.to_dict(), scen_path, scen_sha),
        )
    write_json_atomic(out_dir / "host_decision.json", decision_to_dict(receipt.decision))
    return scen_path, scen_sha


# ---------------------------------------------------------------------------
# Host Invariant State Aggregation, Config Fingerprinting & Token Rendering
# ---------------------------------------------------------------------------


def compute_invariant_states(violations, f, required=()):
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
    out = {
        code: (
            CheckState.FAIL if code in failed else
            CheckState.UNVERIFIED if code in unver else
            CheckState.PASS if ran else (CheckState.NOT_APPLICABLE if opt and code not in req_set else CheckState.UNVERIFIED)
        )
        for code, ran, opt in rows
    }
    if f.unsupported_invariants:
        out[FailureCode.UNVERIFIED_REQUIRED_INVARIANT] = CheckState.UNVERIFIED
    return out


def merge_stage2a_into(viols, ist, s2a):
    """Merge Stage-2a violations, decision blockers (incl. self_abstain), and invariant states."""
    if s2a is None:
        return list(viols), dict(ist)
    by_k = {(v.code, v.subject, v.detail): v for v in viols}
    for v in (*s2a.violations, *s2a.decision.blocking_violations, *s2a.decision.restricting_violations):
        by_k.setdefault((v.code, v.subject, v.detail), v)
    merged_v, out_ist, ho_unver = list(by_k.values()), dict(ist), {v.code for v in viols if v.state == CheckState.UNVERIFIED}
    for code, state in s2a.invariant_states.items():
        cur = out_ist.get(code)
        if state == CheckState.FAIL or (state == CheckState.UNVERIFIED and cur != CheckState.FAIL) or (
            state == CheckState.PASS and (
                cur == CheckState.NOT_APPLICABLE
                or (cur == CheckState.UNVERIFIED and code in _S2A_ONLY_CODES and code not in ho_unver)
            )
        ):
            out_ist[code] = state
    out_ist.update({v.code: CheckState.FAIL for v in merged_v if v.state == CheckState.FAIL})
    return merged_v, out_ist


def compute_holdout_cfg_fingerprint(cfg, pol, *, legacy_defaults=False):
    """Compute canonical fingerprint over HoldoutEvalConfig and effective PolicyThresholds."""
    spec_map = build_holdout_cfg_spec_map(cfg, dataclasses.asdict(pol), hash_fn=hash_bytes, legacy_defaults=legacy_defaults)
    return None if spec_map is None else compute_eval_fingerprint(spec_map, "cfg_only")


# ---------------------------------------------------------------------------
# Strict Cross-Family ReviewLedger Parsing, Closure Merge & Tamper Snapshots
# ---------------------------------------------------------------------------


def _parse_review_items(raw_items, cls, digest_key, *, committed_digest, critic_family, ctx_prefix, is_closure=False):
    if (raw_items is None and not is_closure) or isinstance(raw_items, (str, bytes, Mapping)) or not isinstance(raw_items, Sequence):
        raise SchemaError(f"{ctx_prefix} must be a sequence, got {type(raw_items).__name__}")
    out, fam_l = [], critic_family.strip().lower()
    for idx, item in enumerate(raw_items):
        if not isinstance(item, (cls, Mapping)):
            raise SchemaError(f"{ctx_prefix}[{idx}]: expected mapping, got {type(item).__name__}")
        p = item.to_dict() if isinstance(item, cls) else dict(item)
        if is_closure and (
            any(str(p.get(k, "")).strip().lower() == "builder" for k in ("reviewer", "reviewer_family"))
            or ("reviewer_family" in p and str(p["reviewer_family"]).strip().lower() != fam_l)
        ):
            raise SchemaError(f"{ctx_prefix}[{idx}]: invalid reviewer_family/builder closure for {critic_family!r}")
        if digest_key in p and p[digest_key] != committed_digest:
            raise SchemaError(f"{ctx_prefix}[{idx}]: {digest_key} {p[digest_key]!r} != {committed_digest!r}")
        p.setdefault("reviewer", f"{critic_family}_critic")
        out.append(cls.from_dict({**p, "reviewer_family": critic_family, digest_key: committed_digest}, ctx=f"{ctx_prefix}[{idx}]"))
    return tuple(out)


def parse_critic_findings(raw_findings, *, committed_digest, critic_family):
    """Strictly parse cross-family ReviewFinding payloads bound to committed_digest."""
    return ReviewLedger(
        findings=_parse_review_items(
            raw_findings, ReviewFinding, "artifact_digest",
            committed_digest=committed_digest, critic_family=critic_family, ctx_prefix="critic_findings",
        )
    )


def merge_critic_closure(raw_payload, *, ledger_a, committed_digest, critic_family):
    """Append-only merge of digest-bound critic closures and new findings onto ledger_a."""
    if not isinstance(raw_payload, Mapping) or set(raw_payload) != {"closures", "new_findings"}:
        raise SchemaError("critic_closure_fn must return a mapping with keys ('closures', 'new_findings')")
    return ReviewLedger(
        findings=ledger_a.findings + _parse_review_items(
            raw_payload["new_findings"], ReviewFinding, "artifact_digest",
            committed_digest=committed_digest, critic_family=critic_family, ctx_prefix="new_findings",
        ),
        closures=ledger_a.closures + _parse_review_items(
            raw_payload["closures"], ClosureEvent, "reviewed_artifact_digest",
            committed_digest=committed_digest, critic_family=critic_family, ctx_prefix="closures", is_closure=True,
        ),
    )


def repairable_pivotal_findings(ledger, digest):
    """Return open pivotal findings eligible for builder model/analysis repair."""
    return tuple(
        f for f in ledger.open_findings(digest)
        if f.impact in _PIVOTAL_IMPACTS and f.remediation in _REPAIRABLE_REMEDIATIONS
    )


def verify_dir_isolation(app_dir, state_dir, vault_dir):
    """Verify app_dir, state_dir, and vault_dir are pairwise non-overlapping."""
    for na, pa, nb, pb in (
        ("vault_dir", vault_dir, "app_dir", app_dir),
        ("vault_dir", vault_dir, "state_dir", state_dir),
        ("state_dir", state_dir, "app_dir", app_dir),
    ):
        if _paths_overlap(ar := pa.resolve(), br := pb.resolve()):
            raise ValueError(f"{na} ({ar}) must be strictly isolated from {nb} ({br})")


def snapshot_files(paths):
    """Capture content bytes and SHA-256 of existing non-symlink files."""
    return [(p, raw := p.read_bytes(), hashlib.sha256(raw).hexdigest()) for p in paths if p.is_file() and not p.is_symlink()]


def restore_if_tampered(snapshots):
    """Verify snapshotted files remain unaltered; restore any modified/deleted/symlinked file."""
    restored = []
    for path, orig_bytes, orig_sha in snapshots:
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != orig_sha:
            _rm_path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(orig_bytes)
            restored.append(path.name)
    return restored


def _frame_numeric_equal(full_df, fold_df):
    if full_df.shape != fold_df.shape or full_df.empty:
        return False
    shared = [
        c for c in full_df.columns
        if c not in ("draw_id", "hypothesis_id") and c in fold_df.columns
        and all(pd.api.types.is_numeric_dtype(df[c]) for df in (full_df, fold_df))
    ]
    return bool(shared) and canonical_cols_equal(
        {c: full_df[c].to_numpy(dtype=float) for c in shared},
        {c: fold_df[c].to_numpy(dtype=float) for c in shared},
    )


def draws_identical(full_draws, fold_draws):
    """Return True when fold draws match full draws identically overall or for any ensemble hypothesis."""
    if "hypothesis_id" in full_draws.columns and "hypothesis_id" in fold_draws.columns:
        return any(
            _frame_numeric_equal(
                full_draws.loc[full_draws["hypothesis_id"] == hid].reset_index(drop=True),
                fold_draws.loc[fold_draws["hypothesis_id"] == hid].reset_index(drop=True),
            )
            for hid in dict.fromkeys(full_draws["hypothesis_id"].tolist())
        )
    return _frame_numeric_equal(full_draws, fold_draws)


def fold_audit_passed(manifest, post_sum, fold_key):
    """Return True iff every active hypothesis registered fold_key with zero audit violations."""
    hyps = post_sum.get("hypotheses")
    return isinstance(hyps, Mapping) and all(
        isinstance(folds := hyps[h.id].get("folds") if isinstance(hyps.get(h.id), Mapping) else None, Mapping)
        and folds.get(fold_key) == 0
        for h in manifest.active_hypotheses
    )


def clone_for_branch(app_dir, branch_dir, state_dir, *, exclude_roots=()):
    """Clone workspace into an isolated branch directory excluding symlinks, hardlinks, state_dir, and exclude_roots."""
    _rm_path(branch_dir)
    branch_dir.parent.mkdir(parents=True, exist_ok=True)
    app_res, state_res, ex_set = app_dir.resolve(), state_dir.resolve(), frozenset(r.lower() for r in exclude_roots)

    def _ignore(src, names):
        src_p = Path(src).resolve()
        is_root = src_p == app_res
        return {
            n for n in names
            if n in ("__pycache__", ".git") or (is_root and n.lower() in ex_set)
            or (p := src_p / n).is_symlink() or (not p.is_dir() and p.lstat().st_nlink != 1) or p.resolve() == state_res
        }

    shutil.copytree(app_dir, branch_dir, symlinks=False, ignore=_ignore)


def _swap_staged_dir(src, dst, *, tag, symlinks):
    stage, backup = dst.parent / f".{tag}_{dst.name}_new", dst.parent / f".{tag}_{dst.name}_bak"
    for tmp in (stage, backup):
        _rm_path(tmp)
    shutil.copytree(src, stage, symlinks=symlinks)
    if dst.is_symlink() or dst.exists():
        dst.rename(backup)
    keep_bak = False
    try:
        stage.rename(dst)
    except Exception:
        if (backup.is_symlink() or backup.exists()) and not (dst.is_symlink() or dst.exists()):
            keep_bak = True
            backup.rename(dst)
            keep_bak = False
        raise
    finally:
        _rm_path(stage, ignore_errors=True)
        if not keep_bak:
            _rm_path(backup, ignore_errors=True)


def _copy_app_subs(src_root, dst_root, **kw):
    for sub in _APP_SUBS:
        if (src := src_root / sub).exists():
            shutil.copytree(src, dst_root / sub, **kw)


def promote_branch(branch_dir, app_dir):
    """Stage-validate and promote model/ and output/ from winning branch with rollback safety."""
    branch_res = branch_dir.resolve()
    for sub in _APP_SUBS:
        if (src := branch_dir / sub).exists():
            for item in [src, *src.rglob("*")]:
                if item.is_symlink() and not item.resolve().is_relative_to(branch_res):
                    raise SchemaError(f"Branch artifact symlink escapes {branch_res}: {item}")
    for sub in _APP_SUBS:
        if (src := branch_dir / sub).exists():
            _swap_staged_dir(src, app_dir / sub, tag="promote", symlinks=False)


def snapshot_repair_tx(app_dir, state_dir, tx_bak):
    """Snapshot app_dir/{model,output} and state_dir/{stage2a_receipt,review_ledger}.json before repair commit."""
    _rm_path(tx_bak)
    tx_bak.mkdir(parents=True, exist_ok=True)
    _copy_app_subs(app_dir, tx_bak, symlinks=True)
    for fname in _TX_FILES:
        if (src := state_dir / fname).is_file() and not src.is_symlink():
            shutil.copy2(src, tx_bak / fname)


def _rm_path(p, *, ignore_errors=False):
    if p.is_symlink() or not p.is_dir():
        p.unlink(missing_ok=True)
    else:
        shutil.rmtree(p, ignore_errors=ignore_errors)


def restore_repair_tx(app_dir, state_dir, tx_bak):
    """Restore app_dir/{model,output} and state_dir/{stage2a_receipt,review_ledger}.json via staged swap."""
    for sub in _APP_SUBS:
        dst, bak = app_dir / sub, tx_bak / sub
        _swap_staged_dir(bak, dst, tag="restore", symlinks=True) if bak.exists() else _rm_path(dst)
    for fname in _TX_FILES:
        dst, bak = state_dir / fname, tx_bak / fname
        if bak.exists():
            shutil.copy2(bak, tmp := state_dir / f".{fname}.restore.tmp")
            os.replace(tmp, dst)
        elif dst.exists() or dst.is_symlink():
            _rm_path(dst)


def _snapshot_salvage_dir(bdir, snap_dir):
    if (
        bdir.is_symlink() or not bdir.is_dir()
        or any(p.is_symlink() or not p.is_file() for p in (bdir / "model" / "interface.py", bdir / "output" / "manifest.yaml"))
        or any((r := bdir / sub).is_symlink() or not r.is_dir() or any(p.is_symlink() for p in r.rglob("*")) for sub in _APP_SUBS)
    ):
        return None
    _rm_path(snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    _copy_app_subs(bdir, snap_dir, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    return snap_dir


def salvage_timed_out_branches(branch_specs, timed_out, terminated_ids, eval_fn, state_dir):
    """Evaluate confirmed-terminated timed-out branches via symlink-free immutable snapshots."""
    salvaged, still_out, t_set, term_set = [], [], set(timed_out), set(terminated_ids)
    for bid, bdir in branch_specs:
        if bid not in t_set:
            continue
        if bid in term_set:
            try:
                if (snap := _snapshot_salvage_dir(bdir, state_dir / "salvage" / bid)) is not None and (
                    rcpt := eval_fn(snap, None)
                ).decision.stage2a_unlock_allowed:
                    salvaged.append((bid, snap, rcpt))
                    continue
            except Exception:
                pass
        still_out.append(bid)
    return salvaged, sorted(still_out)
