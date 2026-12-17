"""Shared dashboard helpers: confinement, secret masking, sealed JSON scrubbing, log reading, and stats."""
from __future__ import annotations

import gzip
import json
import math
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except Exception:
    yaml = None  # type: ignore[assignment]

from v3._contract_utils import (
    HOLDOUT_TEXT_RE as _HOLDOUT_DISCLOSURE_RE,
    MISSING_STRS as _MISSING_OBS_TOKENS,
    MODEL_COL_CANDIDATES as _MODEL_COL_CANDIDATES,
    SAFE_PREHOLDOUT_SPLITS as _SAFE_PREHOLDOUT_SPLITS,
    confine_regular_file as _confine_regular_file,
    is_allowed_preholdout_split as _is_allowed_preholdout_split,
    is_holdout_fit_split as _is_holdout_fit_split,
    row_ci_get as _row_ci_get,
    safe_http_url as _safe_http_url,
)
from v3.adapters._proc import redact_secrets as _proc_redact_secrets

def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so json.dumps(..., allow_nan=False) never crashes."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _is_confined_dir(root: Path, target: Path) -> bool:
    """Return True iff `target` is a directory strictly inside `root` with zero symlink components along the path."""
    if not root.is_dir() or root.is_symlink():
        return False
    try:
        rel = target.relative_to(root)
    except ValueError:
        return False
    cur = root
    for pt in rel.parts:
        cur = cur / pt
        if cur.is_symlink():
            return False
    try:
        if not cur.resolve().is_relative_to(root.resolve()):
            return False
    except OSError:
        return False
    return cur.is_dir() and not cur.is_symlink()


def _read_json_status(p: Path) -> tuple[str, Any]:
    """Read a regular non-symlink JSON file, distinguishing missing vs invalid/truncated vs valid."""
    try:
        if p.is_symlink() or p.parent.is_symlink():
            return "invalid", None
        if not p.exists():
            return "missing", None
        if not p.is_file():
            return "invalid", None
        obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        return "ok", obj
    except Exception:
        return "invalid", None


def _safe_json(p: Path) -> dict[str, Any]:
    st, obj = _read_json_status(p)
    return obj if (st == "ok" and isinstance(obj, dict)) else {}


def _safe_json_any(p: Path) -> Any:
    st, obj = _read_json_status(p)
    return obj if st == "ok" else None


def _safe_yaml(p: Path, *, root: Path | None = None, max_bytes: int = 256 * 1024) -> dict[str, Any]:
    """Read a confined regular non-symlink YAML file safely into a dict (or {})."""
    if yaml is None:
        return {}
    try:
        if root is not None:
            if p.is_symlink() or root.is_symlink():
                return {}
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = p.resolve().relative_to(root.resolve()).as_posix()
            fp = _confine_regular_file(root, rel)
            if fp is None:
                return {}
            p = fp
        elif p.is_symlink() or p.parent.is_symlink() or not p.is_file():
            return {}
        if p.stat().st_size > max_bytes:
            return {}
        obj = yaml.safe_load(p.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


_SECRET_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:sk-(?:ant|proj|live|test)?-[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{20,})"), "[REDACTED]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}"), "[REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}"), "[REDACTED]"),
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(Basic\s+)[A-Za-z0-9+/=]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(AccountKey=)([^;\s\"']{8,})"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(\b(?:x-api-key|api[_-]?key|authorization)\s*:\s*[\"']?)([^\s\"'`,;}{]{6,})"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(--(?:token|api[-_]?key|secret|password|passwd|auth)\s*(?:=|\s)\s*[\"']?)([^\s\"'`,;}{]{6,})"), r"\1[REDACTED]"),
    (re.compile(r"(?i)([\"']?[A-Z0-9_-]*(?:API[_-]?KEY|_KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIALS|CONNECTION_STRING|SAS)[\"']?\s*[=:]\s*[\"']?)([^\s\"'`,;}{]{6,})"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(https?://[^/\s:@]{1,80}:)([^/\s@]{3,})(@)"), r"\1[REDACTED]\3"),
    (re.compile(r"(?i)([?&]sig=)([^&\s\"']{8,})"), r"\1[REDACTED]"),
)

_HOLDOUT_KEY_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?<!pre[_-])(?:holdout|held_?out|oos|out_of_sample|post_?unlock|unblinded|post_hoc_achievability)(?:$|[^a-z0-9]|\d)"
)

_SEALED_META_ALLOWED_KEYS = frozenset({"holdout_looks", "holdout_sealed", "seal_status", "pre_unlock_seal_status"})



def _scrub_json_tree_secrets(obj: Any) -> Any:
    if isinstance(obj, str):
        return _mask_secrets(obj)
    if isinstance(obj, dict):
        return {str(k): _scrub_json_tree_secrets(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_json_tree_secrets(x) for x in obj]
    return obj



def _is_sealed_forbidden_key(key: Any) -> bool:
    s = str(key or "").strip().lower()
    if not s or s in _SEALED_META_ALLOWED_KEYS or s.startswith(("pre_holdout", "preholdout", "pre-holdout")):
        return False
    return bool(_HOLDOUT_KEY_RE.search(s) or _HOLDOUT_DATA_FILE_RE.search(s) or _is_holdout_hyp_key(s))


def _scrub_sealed_json_tree(obj: Any, *, allow_meta_keys: bool = True) -> Any:
    """Recursively strip holdout keys/hypotheses and scrub holdout disclosures & secrets for sealed views/bundles."""
    if isinstance(obj, str):
        masked = _mask_secrets(obj)
        return "[withheld while holdout seal active]" if _contains_holdout_disclosure(masked) else masked
    if isinstance(obj, dict):
        if _is_holdout_hyp_key(str(obj.get("hypothesis") or "")):
            return {}
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if allow_meta_keys and ks.lower() in _SEALED_META_ALLOWED_KEYS:
                out[ks] = _scrub_json_tree_secrets(v)
                continue
            if _is_sealed_forbidden_key(ks):
                continue
            out[ks] = _scrub_sealed_json_tree(v, allow_meta_keys=allow_meta_keys)
        return out
    if isinstance(obj, list):
        return [_scrub_sealed_json_tree(x, allow_meta_keys=allow_meta_keys) for x in obj]
    return obj
_POST_UNLOCK_STAGE_PREFIXES = (
    "stage2b", "stage3", "stage4", "stage5_pub", "stage5_final", "stage5_brief", "stage5_report", "stage5_cold",
)


def _is_post_unlock_stage_name(stage_name: str) -> bool:
    low = str(stage_name or "").strip().lower()
    if not low or low.startswith("stage5_blocked"):
        return False
    if low.startswith(_POST_UNLOCK_STAGE_PREFIXES):
        return True
    return bool(_HOLDOUT_DISCLOSURE_RE.search(low))


def _contains_holdout_disclosure(text: str) -> bool:
    return bool(_HOLDOUT_DISCLOSURE_RE.search(str(text or "")))


def _mask_secrets(text: str) -> str:
    """Scrub secret-like API keys, bearer/basic tokens, Azure keys, URL creds, and SAS signatures."""
    out = str(text or "")
    if not out:
        return ""
    out = _proc_redact_secrets(out)
    for pat, repl in _SECRET_TOKEN_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _read_log_tail_info(
    path: Path,
    max_bytes: int = 131072,
    max_gz_bytes: int = 256 * 1024 * 1024,
) -> tuple[str, bool]:
    """Read trailing `max_bytes` of a `.log` / `.log.gz` / `.jsonl(.gz)` file; return `(text, cap_hit)`."""
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
        return "", False
    try:
        if path.name.lower().endswith(".gz"):
            chunks: deque[bytes] = deque()
            kept = 0
            total_read = 0
            truncated = False
            cap_hit = False
            with gzip.open(path, "rb") as fh:
                while total_read < max_gz_bytes:
                    try:
                        blk = fh.read(min(65536, max_gz_bytes - total_read))
                    except (EOFError, OSError):
                        break
                    if not blk:
                        break
                    total_read += len(blk)
                    chunks.append(blk)
                    kept += len(blk)
                    while kept > max_bytes and len(chunks) > 1:
                        dropped = chunks.popleft()
                        kept -= len(dropped)
                        truncated = True
                else:
                    try:
                        if fh.read(1):
                            cap_hit = True
                    except (EOFError, OSError):
                        pass
            if cap_hit:
                return "", True
            raw = b"".join(chunks)
            if len(raw) > max_bytes:
                raw = raw[-max_bytes:]
                truncated = True
            txt = raw.decode("utf-8", errors="replace")
            if truncated:
                if "\n" not in txt:
                    return "", False
                txt = txt.split("\n", 1)[1]
            return txt, False
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - max_bytes)
            fh.seek(start)
            raw = fh.read(max_bytes)
        txt = raw.decode("utf-8", errors="replace")
        if start > 0:
            if "\n" not in txt:
                return "", False
            txt = txt.split("\n", 1)[1]
        return txt, False
    except Exception:
        return "", False


def _read_log_tail(path: Path, max_bytes: int = 131072, max_gz_bytes: int = 256 * 1024 * 1024) -> str:
    txt, _cap = _read_log_tail_info(path, max_bytes=max_bytes, max_gz_bytes=max_gz_bytes)
    return txt


def _to_float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _strip_hyp_suffix(metric: str) -> tuple[str, str]:
    m = str(metric or "").strip()
    low = m.lower()
    for suf, tag in (("__h1", "h1"), ("__h2", "h2"), ("__h3", "h3"), ("_h1", "h1"), ("_h2", "h2"), ("_h3", "h3")):
        if low.endswith(suf):
            return m[: -len(suf)], tag
    return m, "stacked"


def _read_text_maybe_gz(path: Path) -> str:
    try:
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                return fh.read()
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _stage_name_from_log(path: Path) -> str:
    nm = path.name
    if nm.lower().endswith(".log.gz"):
        return nm[:-7]
    if nm.lower().endswith(".jsonl.gz"):
        return nm[:-9]
    return path.stem


def _iter_stage_logs(log_dir: Path, prefix: str = "") -> list[tuple[float, Path]]:
    """Select newest log per stage stem (preferring .log.gz on mtime ties); preserve chronological mtime order."""
    best_by_stem: dict[str, tuple[float, int, Path]] = {}
    for pref_rank, pat in ((1, f"{prefix}*.log.gz"), (0, f"{prefix}*.log")):
        for p in log_dir.glob(pat):
            if not p.is_file() or p.is_symlink():
                continue
            st = _stage_name_from_log(p)
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            prev = best_by_stem.get(st)
            if prev is None or (mt, pref_rank) > (prev[0], prev[1]):
                best_by_stem[st] = (mt, pref_rank, p)
    return sorted((mt, p) for mt, _r, p in best_by_stem.values())



def _round_sig(val: float | None, sig: int = 6) -> float | None:
    """Round a finite float to `sig` significant digits so tiny-scale estimates (e.g. 1e-8) are preserved."""
    if val is None or not math.isfinite(val):
        return None
    if val == 0.0:
        return 0.0
    return float(f"{val:.{sig}g}")



_SEALED_EXCLUDED_MODEL_SCRIPT_RE = re.compile(
    r"(?:^|[/_.-])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|score_holdout|policy|scenarios?|cea|economics|sensitivity|stage2b|unblind(?:ed)?|post_?unlock|oos|brief)(?:[/_.-]|$)",
    re.I,
)
_HOLDOUT_DATA_FILE_RE = re.compile(
    r"(?:^|[/_.-])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|unblind(?:ed)?|post_?cutoff|post_?unlock|out_of_sample|sealed_?eval|test_split|oos|stage2b)(?:[/_.-]|$)",
    re.I,
)
_SPLIT_COL_NAMES = frozenset({"split", "data_split", "partition"})



def _is_holdout_hyp_key(key: str) -> bool:
    s = str(key or "").strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith(("pre_holdout", "preholdout", "pre-holdout")):
        return False
    return bool(
        _HOLDOUT_DATA_FILE_RE.search(s)
        or _HOLDOUT_KEY_RE.search(s)
        or _is_post_unlock_stage_name(s)
        or re.search(r"(?<!pre)(?:holdout|held_?out|out_of_sample|post_?unlock|unblinded)", low)
    )


def _canon_hyp_key(raw: str) -> str:
    """Canonicalize hypothesis aliases (H1 / hyp_1 / hypothesis_1 -> h1) for deduplication and matching."""
    low = str(raw or "").strip().lower()
    m = re.match(r"^(?:hyp(?:othesis)?[_-]?|h)(\d+)$", low)
    if m:
        return f"h{m.group(1)}"
    return low


def _match_key_ci(d: dict[str, Any], target: str) -> Any:
    if not isinstance(d, dict):
        return None
    if target in d:
        return d[target]
    c_tgt = _canon_hyp_key(target)
    tl = str(target).strip().lower()
    for k, v in d.items():
        ks = str(k).strip().lower()
        if ks == tl or _canon_hyp_key(ks) == c_tgt:
            return v
    return None


def _read_bounded_bytes(fp: Path, max_bytes: int) -> tuple[bytes, int, bool]:
    """Read at most `max_bytes + 1` bytes from a regular file without allocating full file size in RAM."""
    total_size = fp.stat().st_size
    with fp.open("rb") as fh:
        chunk = fh.read(max_bytes + 1)
    truncated = len(chunk) > max_bytes or total_size > max_bytes
    return chunk[:max_bytes], total_size, truncated


def _binomial_expected_coverage_95_bounds(
    n: int, p: float = 0.95
) -> tuple[int | None, int | None, float | None, float | None, bool]:
    """Return `(lo_k, hi_k, lo_frac, hi_frac, is_exact)` for K ~ Binomial(n, p) central 95% interval.

    Uses exact overflow-free log-PMF recurrence for n <= 5000 and normal approximation for n > 5000.
    Comparing integer `n_in_band` against `(lo_k, hi_k)` avoids decimal-rounding endpoint false positives.
    """
    if n <= 0 or not (0.0 < p < 1.0):
        return None, None, None, None, True
    if n > 5000:
        se = math.sqrt(p * (1.0 - p) / float(n))
        lo_f = max(0.0, p - 1.959964 * se)
        hi_f = min(1.0, p + 1.959964 * se)
        lo_k = max(0, int(math.floor(lo_f * float(n))))
        hi_k = min(n, int(math.ceil(hi_f * float(n))))
        return lo_k, hi_k, round(lo_f, 4), round(hi_f, 4), False
    # Overflow-free log-PMF around mode k0
    k0 = min(n, max(0, int(round(n * p))))
    odds = p / (1.0 - p)
    log_odds = math.log(odds)
    log_p = [0.0] * (n + 1)
    for k in range(k0 + 1, n + 1):
        log_p[k] = log_p[k - 1] + math.log(float(n - k + 1) / float(k)) + log_odds
    for k in range(k0 - 1, -1, -1):
        log_p[k] = log_p[k + 1] - math.log(float(n - k) / float(k + 1)) - log_odds
    m = max(log_p)
    weights = [math.exp(v - m) for v in log_p]
    total = sum(weights)
    if total <= 0.0:
        return None, None, None, None, True
    cdf = 0.0
    lo_k: int | None = None
    hi_k: int | None = None
    for k, w in enumerate(weights):
        cdf += w / total
        if lo_k is None and cdf >= 0.025:
            lo_k = k
        if hi_k is None and cdf >= 0.975:
            hi_k = k
            break
    if lo_k is None:
        lo_k = 0
    if hi_k is None:
        hi_k = n
    return lo_k, hi_k, round(float(lo_k) / float(n), 4), round(float(hi_k) / float(n), 4), True


def _binomial_expected_coverage_95(n: int, p: float = 0.95) -> tuple[float | None, float | None]:
    """95% expected empirical-coverage interval [q025, q975] for K/n where K ~ Binomial(n, p)."""
    _, _, lo_f, hi_f, _ = _binomial_expected_coverage_95_bounds(n, p)
    return lo_f, hi_f


_BUNDLE_SECRET_NAMES = frozenset({".env", "credentials.json", "secrets.json", "id_rsa", "id_ed25519"})
_BUNDLE_SECRET_SUFS = (".pem", ".key", ".p12", ".pfx", ".kdbx")


def _is_secret_filename(name: str) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return True
    if low in _BUNDLE_SECRET_NAMES or low.startswith(".env.") or low.endswith(_BUNDLE_SECRET_SUFS):
        return True
    return any(tok in low for tok in ("secret", "credential", "apikey", "api_key", "private_key"))


def _clean_metric_scalar(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, float):
        return round(val, 4) if math.isfinite(val) else None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return _mask_secrets(val)[:120]
    return None


