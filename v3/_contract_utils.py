"""Shared zero-dependency contract primitives for seal, verifier, fit contract, and dashboard.

Centralizes case-insensitive CSV alias lookup, pre-holdout split classification, holdout-disclosure
regexes, symlink-safe path confinement, atomic file writes, and SHA-256 digests so all four
subsystems (`holdout_seal`, `lib._fit`, `_verifier`, `_dashboard`) enforce one exact contract
with zero drift or circular imports.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Holdout / pre-holdout split classification & disclosure patterns
# ---------------------------------------------------------------------------

HOLDOUT_SPLITS: tuple[str, ...] = (
    "holdout", "held_out", "heldout", "out_of_sample", "oos", "test", "val",
    "post_unlock", "sealed_eval", "forecast", "prospective", "projection", "unblinded",
)
PREHOLDOUT_SPLITS: tuple[str, ...] = (
    "train", "rolling", "cv", "cross_val", "fold", "backtest",
    "pre_holdout", "preholdout", "in_sample",
)
EXPLICIT_HOLDOUT_TOKENS: tuple[str, ...] = (
    "holdout", "held_out", "heldout", "out_of_sample", "oos",
    "post_unlock", "sealed_eval", "unblinded",
)
SAFE_PREHOLDOUT_SPLITS: tuple[str, ...] = PREHOLDOUT_SPLITS + ("pivotal_target", "stage1", "benchmark")
TRAIN_ONLY_SPLITS: frozenset[str] = frozenset({"train", "fit", "calibration", "in_sample", "training"})

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
HOLDOUT_PATH_RE = re.compile(
    r"(?:^|[/_.\-|:,;\s])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|unblind(?:ed)?|post_?cutoff|post_?unlock|out_of_sample|sealed_?eval|test_split|oos|stage2b)(?:[/_.\-|:,;\s]|$)",
    re.I,
)
HOLDOUT_TEXT_RE = re.compile(
    r"(?i)(?<![a-z])(?<!pre[-_ ])(?:holdout|held[-_ ]?out|out[-_ ]?of[-_ ]?sample|post[-_ ]?unlock|unblinded)(?![a-z])"
)
MISSING_STRS: frozenset[str] = frozenset({
    "", "na", "n/a", "nan", "null", "none", "missing", "unreported", "nd", "-", "—",
})


def is_holdout_fit_split(sp: str) -> bool:
    """Return True iff `sp` names a holdout/post-unlock/prospective split."""
    s = str(sp or "").strip().lower()
    if not s:
        return False
    if s.startswith(("pre_holdout", "preholdout", "pre-holdout")):
        return False
    if any(t in s for t in EXPLICIT_HOLDOUT_TOKENS):
        return True
    return not any(t in s for t in PREHOLDOUT_SPLITS) and any(t in s for t in HOLDOUT_SPLITS)


def is_allowed_preholdout_split(split: str) -> bool:
    """Return True iff `split` is an explicitly permitted pre-holdout split (fail-closed on blank/unknown)."""
    sp = str(split or "").strip()
    if not sp or is_holdout_fit_split(sp):
        return False
    low = sp.lower()
    return any(tok in low for tok in SAFE_PREHOLDOUT_SPLITS)


# ---------------------------------------------------------------------------
# Canonical CSV alias table & case-insensitive row helpers
# ---------------------------------------------------------------------------

MODEL_COL_CANDIDATES: tuple[str, ...] = ("model", "hypothesis", "model_id", "hypothesis_id", "member")

FIT_CSV_ALIASES: dict[str, tuple[str, ...]] = {
    "split": ("split",),
    "period": ("period", "year", "date"),
    "stratum": ("stratum",),
    "metric": ("metric",),
    "observed": ("observed",),
    "modeled": ("modeled", "predicted"),
    "ci_low": ("ci_low", "modeled_low", "ci_lo", "lower", "q025"),
    "ci_high": ("ci_high", "modeled_high", "ci_hi", "upper", "q975"),
    "ci50_low": ("ci50_low", "pi50_low", "q25"),
    "ci50_high": ("ci50_high", "pi50_high", "q75"),
    "pit": ("pit", "pit_value"),
    "model": MODEL_COL_CANDIDATES,
    "origin_period": ("origin_period", "forecast_origin", "origin", "fold"),
    "horizon": ("horizon", "lead_time", "horizon_steps"),
    "date_start": ("date_start", "start_date"),
    "date_end": ("date_end", "end_date"),
    "cadence": ("cadence", "resolution"),
    "units": ("units", "unit"),
    "unit_group": ("unit_group", "scoring_group", "scale_family"),
    "scoring_role": ("scoring_role", "likelihood_role"),
    "entered_objective": ("entered_objective",),
    "derived_from": ("derived_from", "aggregates_stream"),
    "is_missing": ("is_missing",),
    "obs_id": ("obs_id", "observation_id"),
}


def row_ci_get(row: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    """Case-insensitive alias lookup with non-empty duplicate preference, preserving bool `False` and numeric `0`."""
    low_m: dict[str, Any] = {}
    for k, v in row.items():
        if k is None:
            continue
        kl = str(k).strip().lower()
        cur_nonempty = v is not None and (not isinstance(v, str) or v.strip() != "")
        prev_nonempty = (
            kl in low_m
            and low_m[kl] is not None
            and (not isinstance(low_m[kl], str) or low_m[kl].strip() != "")
        )
        if kl not in low_m or (not prev_nonempty and cur_nonempty):
            low_m[kl] = v
    for nm in names:
        v = low_m.get(nm.lower())
        if v is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def row_ci_str_lower(r: Mapping[str, Any], names: tuple[str, ...]) -> str:
    """Case-insensitive alias lookup returning stripped lowercase string (for canonical digests)."""
    v = row_ci_get(r, names)
    return str(v).strip().lower() if v is not None else ""


def normalize_csv_row(raw_r: Mapping[str, Any]) -> dict[str, str]:
    """Normalize CSV header keys to stripped lowercase, preferring non-empty values on case duplicates."""
    nr: dict[str, str] = {}
    for k, v in raw_r.items():
        if k is None:
            continue
        kl = str(k).strip().lower()
        sv = "" if v is None else str(v)
        if kl not in nr or (not nr[kl].strip() and sv.strip()):
            nr[kl] = sv
    return nr


# ---------------------------------------------------------------------------
# Scalar, URL, symlink confinement & atomic I/O helpers
# ---------------------------------------------------------------------------

def to_float_opt(val: Any) -> float | None:
    """Parse finite float from numeric or comma-formatted string; return `None` for booleans, blanks, or non-finite values."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip().replace(",", "")
    if s.lower() in MISSING_STRS:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except (ValueError, OverflowError):
        return None


def safe_http_url(url: Any, *, max_len: int | None = None) -> str:
    """Allow strictly `http://` / `https://` URLs (optionally capped at `max_len`; blocks `javascript:`/`data:` XSS)."""
    s = str(url or "").strip()
    if s.startswith(("http://", "https://")) and (max_len is None or len(s) <= max_len):
        return s
    return ""


def has_symlink_component(path: Path, root: Path) -> bool:
    """Return True if `root` or any path component between `root` and `path` is a symlink."""
    cur = path
    while cur != root and cur != cur.parent:
        if cur.is_symlink():
            return True
        cur = cur.parent
    return root.is_symlink()


def confine_regular_file(root: Path, rel: str) -> Path | None:
    """Resolve `root / rel` strictly as a symlink-free regular file inside `root` (preserving relative `root`)."""
    if not root.is_dir() or root.is_symlink():
        return None
    rel_s = str(rel or "").strip().replace("\\", "/")
    while rel_s.startswith("./"):
        rel_s = rel_s[2:]
    if not rel_s:
        return None
    rel_p = Path(rel_s)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        return None
    cand = root / rel_p
    if has_symlink_component(cand, root) or not cand.is_file():
        return None
    try:
        root_res = root.resolve()
        cand_res = cand.resolve()
        if root_res not in cand_res.parents:
            return None
        return cand
    except OSError:
        return None


def sha256_file(path: Path) -> str:
    """Stream-compute hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text via temp file + `os.replace`, refusing symlinked targets or ancestors."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {p}")
    parent = p.parent
    _mac_sys = frozenset({"/tmp", "/var", "/etc"})
    for anc in (parent, *parent.parents):
        if str(anc) in _mac_sys or anc == anc.parent:
            break
        if anc.is_symlink():
            raise ValueError(f"Refusing to write through symlinked directory: {anc}")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}_", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if p.is_symlink():
            raise ValueError(f"Refusing to replace symlink: {p}")
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return p
