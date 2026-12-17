"""Domain-agnostic interactive HTML Calibration, Model Evolution & Live Debug Dashboard.

Automatically rendered to ``output/calibration_dashboard.html`` at Stage 2a checkpoints
(including blocked runs) and refreshed at Stage 5 completion, and optionally served live
over localhost (`--serve`) so human reviewers can inspect progress in real time:
  1. Fitting progression over time (stage timeline, Tempered SMC beta(t), AMIS ESS curves)
  2. Data-stream likelihood weighting & final model ensemble weighting (Stacking / Reg / BMA)
  3. Model evolution across Consortium charters, Upfront Lab waves, and full hypotheses
  4. Collected-vs-fitted data audit, external benchmark replay, and cross-stream tension ranking
  5. Small-multiples grid + interactive plot explorer across all fitted streams and folds
  6. Live Debug & Blockers forensics (heartbeat, verifier gates, pivotal checks, critic findings, decision trace, log tail)

Supports single-workspace rendering (`render_calibration_dashboard`), multi-run / multi-sweep
comparison (`render_sweep_calibration_dashboard`), and read-only local live server mode
(`serve_live_dashboard` / `python3 -m v3.calibration_dashboard --serve`).
Zero external CDN or third-party dependencies; strictly respects holdout-seal status.
"""
from __future__ import annotations

import argparse
import csv
import functools
import gzip
import json
import math
import os
import random
import re
import socket
import tempfile
import threading
import time
import urllib.parse
import webbrowser
import zipfile
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except Exception:
    yaml = None  # type: ignore[assignment]

from v3.adapters._proc import redact_secrets as _proc_redact_secrets
from v3.holdout_seal import _PREHOLDOUT_SPLITS, _is_holdout_fit_split
from v3.lib.fit_contract import (
    _lookup_stream_meta,
    compute_group_aware_wape,
    load_diagnostic_timeseries,
    load_observation_provenance,
    load_stream_metadata,
    normalize_model_tag,
    parse_calendar_bounds,
    redact_stream_metadata_for_sealed,
)


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _confine_regular_file(root: Path, rel: str) -> Path | None:
    """Resolve `root / rel` strictly inside `root` without following any symlinks."""
    if not root.is_dir() or root.is_symlink():
        return None
    raw = str(rel or "").strip()
    if not raw or Path(raw).is_absolute():
        return None
    parts = Path(raw).parts
    if not parts or any(pt in ("..", "") for pt in parts):
        return None
    cur = root
    for pt in parts:
        cur = cur / pt
        if cur.is_symlink():
            return None
    try:
        if not cur.resolve().is_relative_to(root.resolve()):
            return None
    except Exception:
        return None
    return cur if cur.is_file() else None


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
            rel = p.relative_to(root).as_posix()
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
_HOLDOUT_DISCLOSURE_RE = re.compile(
    r"(?i)(?<![a-z])(?<!pre[-_ ])(?:holdout|held[-_ ]?out|out[-_ ]?of[-_ ]?sample|post[-_ ]?unlock|unblinded)(?![a-z])"
)
_SEALED_META_ALLOWED_KEYS = frozenset({"holdout_looks", "holdout_sealed", "seal_status", "pre_unlock_seal_status"})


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


_SMC_TRACE_RE = re.compile(
    r"\[calib:smc\]\s+temp\s+(\d+):\s+beta=([0-9.eE+-]+)\s+max_ll=([0-9.eE+-]+)\s+"
    r"acc=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
)
_WF_SMC_TRACE_RE = re.compile(
    r"\[calib:wf-smc\]\s+t=(\d+)\s+betas=\[([^\]]+)\]\s+acc=([0-9.eE+-]+)\s+"
    r"med_ll=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
)
_SURR_SMC_TRACE_RE = re.compile(
    r"\[calib:surr-smc\]\s+t=(\d+)\s+beta=([0-9.eE+-]+)\s+acc=([0-9.eE+-]+)\s+"
    r"med_ll=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
)
_AMIS_TRACE_RE = re.compile(
    r"\[calib:smc-amis\]\s+step\s+(\d+)/(\d+):\s+ess=([0-9.eE+-]+)\s+"
    r"lik_evals=(\d+)\s+sec_per_1k=([0-9.eE+-]+)\s+elapsed=([0-9.eE+-]+)s"
)


@functools.lru_cache(maxsize=256)
def _parse_single_log_traces_cached(path_str: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    """Stream-parse SMC/AMIS trajectories from one stage log (cached by path, mtime_ns, size)."""
    _ = (mtime_ns, size)
    lp = Path(path_str)
    if not lp.is_file() or lp.is_symlink() or lp.parent.is_symlink():
        return ()
    stage_name = _stage_name_from_log(lp)
    smc_matches: list[tuple[int, dict[str, Any]]] = []
    amis_segs: list[list[dict[str, Any]]] = []
    seen_amis: set[tuple[Any, ...]] = set()
    seq_idx = 0

    def _scan_line(raw_line: str) -> None:
        nonlocal seq_idx
        if "[calib:" not in raw_line:
            return
        clean = raw_line.replace("\\n", "\n")
        base_seq = seq_idx
        seq_idx += 100000
        for m in _SMC_TRACE_RE.finditer(clean):
            beta, max_ll, acc, el = _to_float(m.group(2)), _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and max_ll is not None and acc is not None and el is not None:
                smc_matches.append((base_seq + m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": max_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in _WF_SMC_TRACE_RE.finditer(clean):
            b_vals = [v for tok in m.group(2).split(",") if (v := _to_float(tok.strip())) is not None]
            beta = min(b_vals) if b_vals else None
            acc, med_ll, el = _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and med_ll is not None and acc is not None and el is not None:
                smc_matches.append((base_seq + m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": med_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in _SURR_SMC_TRACE_RE.finditer(clean):
            beta, acc, med_ll, el = _to_float(m.group(2)), _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and med_ll is not None and acc is not None and el is not None:
                smc_matches.append((base_seq + m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": med_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in _AMIS_TRACE_RE.finditer(clean):
            ess, sp1k, el = _to_float(m.group(3)), _to_float(m.group(5)), _to_float(m.group(6))
            if ess is None or sp1k is None or el is None:
                continue
            pt = {"step": int(m.group(1)), "n_steps": int(m.group(2)), "ess": ess, "evals": int(m.group(4)), "sec_per_1k": sp1k, "elapsed_s": el}
            sig = (pt["step"], pt["evals"], round(pt["ess"], 1), round(pt["elapsed_s"], 1))
            if sig in seen_amis:
                continue
            seen_amis.add(sig)
            if not amis_segs or pt["step"] <= amis_segs[-1][-1]["step"] or pt["evals"] < amis_segs[-1][-1]["evals"]:
                amis_segs.append([pt])
            else:
                amis_segs[-1].append(pt)

    try:
        if lp.name.lower().endswith(".gz"):
            with gzip.open(lp, "rt", encoding="utf-8", errors="replace") as fh:
                try:
                    for ln in fh:
                        _scan_line(ln)
                except (EOFError, OSError):
                    pass
        else:
            with lp.open("rt", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    _scan_line(ln)
    except Exception:
        return ()

    smc_matches.sort(key=lambda pair: pair[0])
    smc_segs: list[list[dict[str, Any]]] = []
    seen_smc: set[tuple[Any, ...]] = set()
    for _pos, pt in smc_matches:
        sig = (pt["temp"], pt["evals"], round(pt["beta"], 5), round(pt["elapsed_s"], 1))
        if sig in seen_smc:
            continue
        seen_smc.add(sig)
        if not smc_segs or pt["temp"] <= smc_segs[-1][-1]["temp"]:
            smc_segs.append([pt])
        else:
            smc_segs[-1].append(pt)

    out: list[dict[str, Any]] = []
    for i, seg in enumerate(smc_segs, 1):
        if len(seg) >= 2:
            out.append({"kind": "smc", "stage": stage_name, "label": f"{stage_name} · SMC #{i} (β→{seg[-1]['beta']:.2f})", "points": seg})
    for i, seg in enumerate(amis_segs, 1):
        if len(seg) >= 2:
            out.append({"kind": "amis", "stage": stage_name, "label": f"{stage_name} · AMIS #{i} (ESS={seg[-1]['ess']:.1f})", "points": seg})
    return tuple(out)


def _parse_calib_traces(log_dir: Path | None) -> list[dict[str, Any]]:
    """Extract chronological SMC tempering & AMIS ESS trajectories from stage2a*.log(.gz) files."""
    if log_dir is None or not log_dir.is_dir() or log_dir.is_symlink():
        return []
    runs: list[dict[str, Any]] = []
    stage_files = _iter_stage_logs(log_dir, prefix="stage2a")
    for _mt, lp in stage_files:
        try:
            st = lp.stat()
        except OSError:
            continue
        for item in _parse_single_log_traces_cached(str(lp), st.st_mtime_ns, st.st_size):
            runs.append(dict(item))
    return runs


def _extract_likelihood_weights(cal: dict[str, Any], fit_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generically extract data-stream likelihood weights from calibration.json or fitted training rows."""
    streams: list[dict[str, Any]] = []
    cal_m = cal.get("calibration_method") if isinstance(cal.get("calibration_method"), dict) else {}
    samp = cal.get("sampler") if isinstance(cal.get("sampler"), dict) else {}

    # 1. Explicit structured stream_weights / likelihood_weights if emitted by model
    for key in ("likelihood_weights", "stream_weights", "data_stream_weights"):
        raw = cal.get(key) or cal_m.get(key) or samp.get(key)
        if isinstance(raw, list) and raw:
            tot = sum(float(_to_float(x.get("n_eff_units") or x.get("weight") or 0.0) or 0.0) for x in raw if isinstance(x, dict))
            for item in raw:
                if not isinstance(item, dict):
                    continue
                w = float(_to_float(item.get("n_eff_units") or item.get("weight") or 0.0) or 0.0)
                n_obs_f = _to_float(item.get("n_obs"))
                n_obs = int(round(n_obs_f)) if n_obs_f is not None else 0
                streams.append({
                    "stream": str(item.get("stream") or item.get("name") or "stream"),
                    "n_obs": n_obs,
                    "transform": str(item.get("transform") or "identity"),
                    "obs_sd": _to_float(item.get("obs_sd")),
                    "n_eff_units": round(w, 2),
                    "weight_per_cell": round(w / max(n_obs, 1), 4) if n_obs else round(w, 4),
                    "share_pct": round(100.0 * w / tot, 1) if tot > 0 else 0.0,
                    "note": str(item.get("note") or ""),
                })
            if streams:
                return streams

    # 2. Structured sampler.likelihood dict (e.g. {"stream_a": "description with n_eff=... / sd=..."})
    lik_obj = samp.get("likelihood") if isinstance(samp.get("likelihood"), dict) else {}
    if lik_obj:
        parsed: list[dict[str, Any]] = []
        for k, v in lik_obj.items():
            s = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            m_neff = re.search(r"(?:n_effective_units|n_eff|effective_units)\s*[=:]?\s*(\d+(?:\.\d+)?)", s, re.I)
            m_sd = re.search(r"(?:obs_sd|sd)\s*[=:]?\s*(\d+(?:\.\d+)?)", s, re.I)
            m_n = re.search(r"\b(\d+)\s*(?:cells|obs|rows|points|months|years)", s, re.I)
            m_tr = re.search(r"\b(sqrt|log1p|arcsine_sqrt|asin_sqrt|identity|proportion)\b", s, re.I)
            w_val = _to_float(m_neff.group(1)) if m_neff else (_to_float(m_n.group(1)) if m_n else 1.0)
            w_val = float(w_val) if w_val is not None else 1.0
            n_val = int(m_n.group(1)) if m_n else 0
            parsed.append({
                "stream": str(k),
                "n_obs": n_val,
                "transform": m_tr.group(1) if m_tr else "unspecified",
                "obs_sd": _to_float(m_sd.group(1)) if m_sd else None,
                "n_eff_units": round(w_val, 2),
                "weight_per_cell": round(w_val / max(n_val, 1), 4) if n_val else round(w_val, 4),
                "note": s[:220],
            })
        tot = sum(p["n_eff_units"] for p in parsed) or 1.0
        for p in parsed:
            p["share_pct"] = round(100.0 * p["n_eff_units"] / tot, 1)
        if parsed:
            return parsed

    # 3. Fallback: group training streams from calibration_fit*.csv by metric
    lik_desc = str(cal_m.get("likelihood") or "")
    by_metric: dict[str, int] = defaultdict(int)
    for r in fit_summary:
        if r["split"].startswith("train"):
            by_metric[r["metric"]] += int(r["n_obs"])
    tot_n = sum(by_metric.values()) or 1
    for m_name, cnt in sorted(by_metric.items(), key=lambda kv: -kv[1]):
        streams.append({
            "stream": m_name,
            "n_obs": cnt,
            "transform": "sqrt" if "sqrt" in lik_desc.lower() else ("log1p" if "log1p" in lik_desc.lower() else "model-defined"),
            "obs_sd": None,
            "n_eff_units": float(cnt),
            "weight_per_cell": 1.0,
            "share_pct": round(100.0 * cnt / tot_n, 1),
            "note": lik_desc[:200] if lik_desc else "Inferred from training rows in calibration_fit.csv (observation-count share).",
        })
    return streams


def _round_sig(val: float | None, sig: int = 6) -> float | None:
    """Round a finite float to `sig` significant digits so tiny-scale estimates (e.g. 1e-8) are preserved."""
    if val is None or not math.isfinite(val):
        return None
    if val == 0.0:
        return 0.0
    return float(f"{val:.{sig}g}")


_SAFE_PREHOLDOUT_SPLITS: tuple[str, ...] = tuple(_PREHOLDOUT_SPLITS) + ("pivotal_target", "stage1", "benchmark")
_SEALED_EXCLUDED_MODEL_SCRIPT_RE = re.compile(
    r"(?:^|[/_.-])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|score_holdout|policy|scenarios?|cea|economics|sensitivity|stage2b|unblind(?:ed)?|post_?unlock|oos|brief)(?:[/_.-]|$)",
    re.I,
)
_HOLDOUT_DATA_FILE_RE = re.compile(
    r"(?:^|[/_.-])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|unblind(?:ed)?|post_?cutoff|post_?unlock|out_of_sample|sealed_?eval|test_split|oos|stage2b)(?:[/_.-]|$)",
    re.I,
)
_SPLIT_COL_NAMES = frozenset({"split", "data_split", "partition"})


def _is_allowed_preholdout_split(split: str) -> bool:
    """Fail-closed pre-holdout split predicate shared across fit loading, CSV previews, draws & bundles."""
    sp = str(split or "").strip()
    if not sp or _is_holdout_fit_split(sp):
        return False
    low = sp.lower()
    return any(tok in low for tok in _SAFE_PREHOLDOUT_SPLITS)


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


_HYP_COMPANION_FILE_TAGS = frozenset({
    "by_hypothesis", "by_model", "hypotheses", "models", "members", "per_hypothesis", "per_model",
})
_MODEL_COL_CANDIDATES = ("model", "hypothesis", "model_id", "hypothesis_id", "member")
_MISSING_OBS_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "missing", "unreported", "nd", "-", "—"})


def _row_ci_get(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    for nm in names:
        if nm in row:
            v = row[nm]
            if v is not None and (not isinstance(v, str) or v.strip() != ""):
                return v
    low_m: dict[str, Any] = {}
    for k, v in row.items():
        if k is None:
            continue
        kl = str(k).strip().lower()
        cur_nonempty = v is not None and (not isinstance(v, str) or v.strip() != "")
        prev_nonempty = kl in low_m and low_m[kl] is not None and (not isinstance(low_m[kl], str) or low_m[kl].strip() != "")
        if kl not in low_m or (not prev_nonempty and cur_nonempty):
            low_m[kl] = v
    for nm in names:
        v = low_m.get(nm.lower())
        if v is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def _load_fit_series(
    app_dir: Path,
    *,
    allow_holdout: bool,
    cal_doc: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load calibration_fit.csv + companion hypothesis CSVs grouped by `(split, base_metric, stratum)` (#543, #545)."""
    grouped: dict[tuple[str, str, str], dict[tuple[str, str, str], dict[str, Any]]] = defaultdict(dict)
    series_warnings: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    series_units: dict[tuple[str, str, str], str] = {}
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}, []

    stream_meta = redact_stream_metadata_for_sealed(load_stream_metadata(app_dir, cal_doc), allow_holdout=allow_holdout)
    csv_files: list[tuple[Path, str, bool]] = []
    if (main_p := out_dir / "calibration_fit.csv").is_file() and not main_p.is_symlink():
        csv_files.append((main_p, "", True))
    for extra in sorted(out_dir.glob("calibration_fit_*.csv")):
        if not extra.is_file() or extra.is_symlink():
            continue
        if extra.name.lower().startswith("calibration_fit_diagnostic"):
            continue
        if not allow_holdout and _HOLDOUT_DATA_FILE_RE.search(extra.name):
            continue
        ftag = extra.stem.removeprefix("calibration_fit_")
        csv_files.append((extra, ftag, False))

    for fp, ftag, is_primary_file in csv_files:
        ftag_l = ftag.strip().lower()
        pref = f"{ftag}_" if ftag else ""
        try:
            with fp.open(encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                fnames_l = {str(c).strip().lower() for c in (reader.fieldnames or ()) if c}
                has_model_col = bool(fnames_l & set(_MODEL_COL_CANDIDATES))
                is_hyp_companion = (not is_primary_file) and (has_model_col or ftag_l in _HYP_COMPANION_FILE_TAGS)

                for row in reader:
                    split = str(_row_ci_get(row, ("split",)) or "").strip()
                    if not allow_holdout:
                        if not _is_allowed_preholdout_split(split):
                            continue
                    elif not split:
                        split = "unspecified"
                    raw_metric = str(_row_ci_get(row, ("metric",)) or "series").strip()
                    stratum = str(_row_ci_get(row, ("stratum",)) or "all").strip()
                    period = str(_row_ci_get(row, ("period", "year", "date")) or "").strip()
                    origin = str(_row_ci_get(row, ("origin_period", "forecast_origin", "origin", "fold")) or "").strip()
                    horizon = str(_row_ci_get(row, ("horizon", "lead_time", "horizon_steps")) or "").strip()
                    obs_id = str(_row_ci_get(row, ("obs_id", "observation_id")) or "").strip()
                    d_start = str(_row_ci_get(row, ("date_start", "start_date")) or "").strip()
                    d_end = str(_row_ci_get(row, ("date_end", "end_date")) or "").strip()
                    cad = str(_row_ci_get(row, ("cadence", "resolution")) or "").strip()
                    units_r = str(_row_ci_get(row, ("units", "unit")) or "").strip()

                    # Strip companion prefix (e.g. `by_hypothesis_cases` -> `cases`) when loading hypothesis companion files
                    clean_metric = raw_metric
                    if is_hyp_companion and pref and clean_metric.lower().startswith(pref.lower()):
                        clean_metric = clean_metric[len(pref) :] or clean_metric

                    raw_model = _row_ci_get(row, _MODEL_COL_CANDIDATES)
                    if has_model_col:
                        base_m, sfx_tag = _strip_hyp_suffix(clean_metric)
                        if raw_model is not None and str(raw_model).strip():
                            mtag = normalize_model_tag(raw_model)
                        elif sfx_tag != "stacked":
                            mtag = sfx_tag
                        else:
                            mtag = "__ambiguous__" if is_hyp_companion else "stacked"
                    else:
                        base_m, mtag = _strip_hyp_suffix(clean_metric)
                        if is_hyp_companion and mtag == "stacked":
                            mtag = "__ambiguous__"

                    if (not is_primary_file) and (not is_hyp_companion) and pref and not base_m.lower().startswith(pref.lower()):
                        base_m = pref + base_m

                    raw_obs = _row_ci_get(row, ("observed",))
                    raw_miss = str(_row_ci_get(row, ("is_missing",)) or "").strip().lower()
                    explicit_miss = raw_miss in ("true", "1", "yes")
                    if explicit_miss:
                        obs = None
                        is_missing = True
                    else:
                        obs = _to_float(raw_obs)
                        is_missing = (obs is None and str(raw_obs or "").strip().lower() in _MISSING_OBS_TOKENS)
                    mod = _to_float(_row_ci_get(row, ("modeled", "predicted")))
                    lo = _to_float(row.get("ci_low"))
                    hi = _to_float(row.get("ci_high"))
                    lo50 = _to_float(_first_not_none(row.get("ci50_low"), row.get("pi50_low"), row.get("q25")))
                    hi50 = _to_float(_first_not_none(row.get("ci50_high"), row.get("pi50_high"), row.get("q75")))
                    pit_v = _to_float(_first_not_none(row.get("pit"), row.get("pit_value")))
                    scoring_role_r = str(_row_ci_get(row, ("scoring_role", "likelihood_role")) or "").strip()
                    derived_from_r = str(_row_ci_get(row, ("derived_from", "aggregates_stream")) or "").strip()
                    unit_group_r = str(_row_ci_get(row, ("unit_group", "scoring_group", "scale_family")) or "").strip()
                    raw_ent_obj = _row_ci_get(row, ("entered_objective",))
                    entered_obj_r: bool | None = None
                    if raw_ent_obj is not None and str(raw_ent_obj).strip():
                        entered_obj_r = str(raw_ent_obj).strip().lower() not in ("false", "0", "no")
                    if obs is None and mod is None and not is_missing:
                        continue

                    cal_b = parse_calendar_bounds(period, date_start=d_start or None, date_end=d_end or None, cadence=cad or None)
                    key = (split, base_m, stratum)
                    if units_r and key not in series_units:
                        series_units[key] = units_r

                    # Full observation identity key prevents merging distinct sub-period/obs_id rows (#545, #546)
                    full_pt_key = (period, cal_b["date_start"] or d_start, cal_b["date_end"] or d_end, obs_id, origin, horizon)
                    is_primary_row = (mtag == "stacked") and (not is_hyp_companion)
                    rec = grouped[key].get(full_pt_key)
                    if rec is None and (not is_primary_row):
                        # Companion member rows may omit obs_id or date bounds; honor EVERY supplied identity field
                        # and only treat omitted companion fields as wildcards when matching a unique primary row.
                        eff_ds = cal_b["date_start"] or d_start
                        eff_de = cal_b["date_end"] or d_end
                        cands = [
                            (pk, rv) for pk, rv in grouped[key].items()
                            if pk[0] == period
                            and pk[4] == origin
                            and pk[5] == horizon
                            and (not d_start or pk[1] == eff_ds)
                            and (not d_end or pk[2] == eff_de)
                            and (not obs_id or pk[3] == obs_id)
                        ]
                        if len(cands) == 1:
                            rec = cands[0][1]
                        elif len(cands) > 1:
                            w_msg = f"ambiguous companion join at period={period} in {fp.name} ({len(cands)} distinct primary intervals share period)"
                            if w_msg not in series_warnings[key]:
                                series_warnings[key].append(w_msg)
                            continue
                    if rec is None:
                        rec = {
                            "period": period,
                            "obs": obs,
                            "is_missing": is_missing,
                            "_has_primary": is_primary_row,
                            "_primary_explicit_missing": bool(is_primary_row and explicit_miss),
                            **({"origin": origin} if origin else {}),
                            **({"horizon": horizon} if horizon else {}),
                            **({"obs_id": obs_id} if obs_id else {}),
                            **({"units": units_r} if (units_r and is_primary_row) else {}),
                            **({"unit_group": unit_group_r} if (unit_group_r and is_primary_row) else {}),
                            **({"scoring_role": scoring_role_r} if (scoring_role_r and is_primary_row) else {}),
                            **({"derived_from": derived_from_r} if (derived_from_r and is_primary_row) else {}),
                            **({"entered_objective": entered_obj_r} if (entered_obj_r is not None and is_primary_row) else {}),
                            **({"cadence": cad} if (cad and is_primary_row) else {}),
                            "date_start": cal_b["date_start"],
                            "date_end": cal_b["date_end"],
                            "t_start": cal_b["t_start"],
                            "t_end": cal_b["t_end"],
                            "t_mid": cal_b["t_mid"],
                            "span_years": cal_b["span_years"],
                            "is_calendar": cal_b["is_calendar"],
                        }
                        grouped[key][full_pt_key] = rec
                    else:
                        if is_primary_row:
                            had_primary = bool(rec.get("_has_primary"))
                            rec["_has_primary"] = True
                            if not had_primary:
                                # First primary row is authoritative for obs, missingness, and scoring metadata
                                if rec["obs"] is not None and obs is not None and abs(obs - rec["obs"]) > max(1e-9, 1e-6 * max(abs(obs), abs(rec["obs"]))):
                                    rec.setdefault("obs_conflicts", []).append({
                                        "model": "companion",
                                        "primary_obs": obs,
                                        "companion_obs": rec["obs"],
                                        "source_file": fp.name,
                                    })
                                    w_msg = f"conflicting observed value at period={period} ({obs} vs {rec['obs']} in {fp.name})"
                                    if w_msg not in series_warnings[key]:
                                        series_warnings[key].append(w_msg)
                                rec["obs"] = obs
                                rec["is_missing"] = is_missing
                                rec["_primary_explicit_missing"] = bool(explicit_miss)
                                for meta_k in ("units", "unit_group", "scoring_role", "derived_from", "entered_objective", "cadence"):
                                    rec.pop(meta_k, None)
                                if units_r:
                                    rec["units"] = units_r
                                if unit_group_r:
                                    rec["unit_group"] = unit_group_r
                                if scoring_role_r:
                                    rec["scoring_role"] = scoring_role_r
                                if derived_from_r:
                                    rec["derived_from"] = derived_from_r
                                if entered_obj_r is not None:
                                    rec["entered_objective"] = entered_obj_r
                                if cad:
                                    rec["cadence"] = cad
                            else:
                                if explicit_miss:
                                    rec["obs"] = None
                                    rec["is_missing"] = True
                                    rec["_primary_explicit_missing"] = True
                                elif obs is not None and rec["obs"] is None and not rec.get("_primary_explicit_missing"):
                                    rec["obs"] = obs
                                    rec["is_missing"] = False
                                if units_r and not rec.get("units"):
                                    rec["units"] = units_r
                                if unit_group_r and not rec.get("unit_group"):
                                    rec["unit_group"] = unit_group_r
                                if scoring_role_r and not rec.get("scoring_role"):
                                    rec["scoring_role"] = scoring_role_r
                                if derived_from_r and not rec.get("derived_from"):
                                    rec["derived_from"] = derived_from_r
                                if entered_obj_r is not None and "entered_objective" not in rec:
                                    rec["entered_objective"] = entered_obj_r
                                if cad and not rec.get("cadence"):
                                    rec["cadence"] = cad
                        elif rec["obs"] is not None and obs is not None and abs(obs - rec["obs"]) > max(1e-9, 1e-6 * max(abs(obs), abs(rec["obs"]))):
                            rec.setdefault("obs_conflicts", []).append({
                                "model": mtag,
                                "primary_obs": rec["obs"],
                                "companion_obs": obs,
                                "source_file": fp.name,
                            })
                            w_msg = f"conflicting observed value at period={period} ({rec['obs']} vs {obs} in {fp.name})"
                            if w_msg not in series_warnings[key]:
                                series_warnings[key].append(w_msg)
                        if obs_id and not rec.get("obs_id"):
                            rec["obs_id"] = obs_id

                    if mtag == "__ambiguous__":
                        w_msg = f"ambiguous model ID at period={period} in {fp.name} (missing/unrecognized model column; not overwriting ensemble)"
                        if w_msg not in series_warnings[key]:
                            series_warnings[key].append(w_msg)
                        rec["ambiguous_model_id"] = True
                        continue

                    if mtag == "stacked":
                        if is_hyp_companion and rec.get("stacked") is not None:
                            if mod is not None and abs(mod - rec["stacked"]) > max(1e-9, 1e-6 * max(abs(mod), abs(rec["stacked"]))):
                                w_msg = f"companion stacked conflict at period={period} in {fp.name} (kept primary ensemble)"
                                if w_msg not in series_warnings[key]:
                                    series_warnings[key].append(w_msg)
                            continue
                        rec["stacked"], rec["ci_low"], rec["ci_high"] = mod, lo, hi
                        if lo50 is not None and hi50 is not None:
                            rec["ci50_low"], rec["ci50_high"] = min(lo50, hi50), max(lo50, hi50)
                        if pit_v is not None and 0.0 <= pit_v <= 1.0:
                            rec["pit"] = round(pit_v, 4)
                    else:
                        hyps_d = rec.setdefault("hypotheses", {})
                        prev_entry = hyps_d.get(mtag)
                        prev_m = prev_entry.get("modeled") if isinstance(prev_entry, dict) else None
                        if prev_m is not None and mod is not None and abs(mod - prev_m) > max(1e-9, 1e-6 * max(abs(mod), abs(prev_m))):
                            w_msg = f"ambiguous duplicate model '{mtag}' at period={period} in {fp.name}"
                            if w_msg not in series_warnings[key]:
                                series_warnings[key].append(w_msg)
                            rec["ambiguous_model_id"] = True
                            # Deterministic, order-invariant resolution across conflicting duplicate predictions
                            canon_vals = sorted({float(prev_m), float(mod)})
                            chosen_m = canon_vals[0]
                            hyps_d[mtag] = {
                                **(prev_entry if isinstance(prev_entry, dict) else {}),
                                "modeled": chosen_m,
                                "ambiguous_values": canon_vals,
                            }
                            if mtag in ("h1", "h2", "h3"):
                                rec[mtag] = chosen_m
                        elif prev_m is not None and mod is None:
                            # Never overwrite a finite prediction with a blank duplicate regardless of row order
                            pass
                        else:
                            if mtag in ("h1", "h2", "h3"):
                                if mod is not None:
                                    rec[mtag] = mod
                                if lo is not None and hi is not None:
                                    rec[f"{mtag}_ci_low"], rec[f"{mtag}_ci_high"] = min(lo, hi), max(lo, hi)
                            hyps_d[mtag] = {
                                "modeled": mod,
                                **({"ci_low": min(lo, hi), "ci_high": max(lo, hi)} if (lo is not None and hi is not None) else {}),
                                **({"ci50_low": min(lo50, hi50), "ci50_high": max(lo50, hi50)} if (lo50 is not None and hi50 is not None) else {}),
                            }
        except (OSError, csv.Error):
            continue

    def _period_sort_key(r: dict[str, Any]) -> tuple[int, float, str, str, str]:
        tm = r.get("t_mid")
        if isinstance(tm, (int, float)) and math.isfinite(float(tm)):
            return (0, float(tm), str(r.get("period") or ""), str(r.get("origin") or ""), str(r.get("horizon") or ""))
        p = str(r.get("period") or "")
        f = _to_float(p)
        if f is not None:
            return (0, f, p, str(r.get("origin") or ""), str(r.get("horizon") or ""))
        return (1, 0.0, p, str(r.get("origin") or ""), str(r.get("horizon") or ""))

    def _role_group(split: str) -> str:
        sl = split.lower()
        if "pivotal" in sl:
            return "pivotal"
        if _is_holdout_fit_split(split):
            return "holdout"
        if sl.startswith("rolling"):
            return "rolling"
        if any(tok in sl for tok in ("unit", "cell", "native", "subnat", "monthly", "weekly")):
            return "likelihood_cell"
        if sl.startswith("train") or "pre_holdout" in sl:
            return "aggregate_train"
        return "other"

    series_map: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for (split, metric, stratum), pmap in sorted(grouped.items()):
        pts = sorted(pmap.values(), key=_period_sort_key)
        sid = f"{split}|{metric}|{stratum}"
        sm_ext = _lookup_stream_meta(stream_meta, split=split, metric=metric, stratum=stratum)

        n_cov_eval = 0
        n_in_band = 0
        n_out_of_band = 0
        has_ci50 = False
        has_pit = False
        n_observed = 0
        n_missing_gaps = 0
        n_reported_zeros = 0
        for r in pts:
            r.pop("_has_primary", None)
            r.pop("_primary_explicit_missing", None)
            o = r.get("obs")
            is_m = bool(r.get("is_missing")) or (o is None)
            if is_m:
                n_missing_gaps += 1
            else:
                n_observed += 1
                if o == 0.0:
                    n_reported_zeros += 1
            lo = r.get("ci_low")
            hi = r.get("ci_high")
            st = r.get("stacked")
            if r.get("ci50_low") is not None and r.get("ci50_high") is not None:
                has_ci50 = True
            if r.get("pit") is not None:
                has_pit = True
            if o is not None and not is_m and lo is not None and hi is not None:
                n_cov_eval += 1
                lo_c, hi_c = (lo, hi) if lo <= hi else (hi, lo)
                in_b = (lo_c - 1e-9 <= o <= hi_c + 1e-9)
                r["out_of_band"] = not in_b
                if in_b:
                    n_in_band += 1
                else:
                    n_out_of_band += 1
                if st is not None and (hi_c - lo_c) > 1e-12:
                    half_sd = ((hi_c - st) / 1.959964) if o >= st else ((st - lo_c) / 1.959964)
                    if half_sd <= 1e-12:
                        half_sd = (hi_c - lo_c) / 3.919928
                    z_val = (o - st) / half_sd
                    if math.isfinite(z_val):
                        r["z_resid"] = round(max(-12.0, min(12.0, z_val)), 3)

        def _wape(field: str) -> float | None:
            pairs = [(r["obs"], r.get(field)) for r in pts if r.get("obs") is not None and not r.get("is_missing") and r.get(field) is not None]
            if not pairs:
                return None
            denom = sum(abs(o) for o, _ in pairs)
            return round(sum(abs(m - o) for o, m in pairs) / denom, 4) if denom > 1e-12 else None

        ci_cov = round(n_in_band / n_cov_eval, 3) if n_cov_eval else None
        lo_k, hi_k, exp_lo, exp_hi, exp_exact = (
            _binomial_expected_coverage_95_bounds(n_cov_eval, 0.95)
            if n_cov_eval
            else (None, None, None, None, True)
        )
        cov_flagged = bool(
            n_cov_eval > 0
            and lo_k is not None
            and hi_k is not None
            and (n_in_band < lo_k or n_in_band > hi_k)
        )
        obs_vals = [r["obs"] for r in pts if r.get("obs") is not None and not r.get("is_missing")]
        st_pairs = [(r["obs"], r.get("stacked")) for r in pts if r.get("obs") is not None and not r.get("is_missing") and r.get("stacked") is not None]
        bias = _round_sig(sum(m - o for o, m in st_pairs) / len(st_pairs), 4) if st_pairs else None
        rgrp = _role_group(split)
        j_warns = series_warnings.get((split, metric, stratum), [])
        units_eff = str(sm_ext.get("units") or sm_ext.get("unit") or series_units.get((split, metric, stratum)) or "")
        src_cad = str(sm_ext.get("source_cadence") or "")
        exp_res = str(sm_ext.get("exported_resolution") or "")
        lik_tgt = str(sm_ext.get("likelihood_target") or "")
        agg_note = str(sm_ext.get("aggregation_note") or sm_ext.get("transformations") or "")
        entered_obj = sm_ext.get("entered_objective", True)
        is_cal_axis = any(r.get("is_calendar") for r in pts)
        legacy_res_only = not bool(sm_ext)

        series_map[sid] = {
            "id": sid, "split": split, "metric": metric, "stratum": stratum,
            "role_group": rgrp, "is_diagnostic": False, "entered_objective": bool(entered_obj),
            "likelihood_target": lik_tgt or "fitted_target",
            "source_cadence": src_cad or "recorded_only",
            "exported_resolution": exp_res or ("calendar" if is_cal_axis else "recorded_only"),
            "aggregation_note": agg_note,
            "units": units_eff,
            "legacy_recorded_resolution_only": legacy_res_only,
            "is_calendar_axis": is_cal_axis,
            "n_obs": n_observed, "n_total_periods": len(pts),
            "n_missing_gaps": n_missing_gaps, "n_reported_zeros": n_reported_zeros,
            "n_cov_eval": n_cov_eval,
            "n_out_of_band": n_out_of_band, "has_ci50": has_ci50, "has_pit": has_pit,
            **({"join_warnings": j_warns} if j_warns else {}),
            "points": pts,
        }
        summary_rows.append({
            "id": sid, "split": split, "metric": metric, "stratum": stratum,
            "role_group": rgrp, "is_diagnostic": False, "entered_objective": bool(entered_obj),
            "likelihood_target": lik_tgt or "fitted_target",
            "source_cadence": src_cad or "recorded_only",
            "exported_resolution": exp_res or ("calendar" if is_cal_axis else "recorded_only"),
            "units": units_eff,
            "legacy_recorded_resolution_only": legacy_res_only,
            "n_obs": n_observed, "n_total_periods": len(pts),
            "n_missing_gaps": n_missing_gaps, "n_reported_zeros": n_reported_zeros,
            "obs_mean": _round_sig(sum(obs_vals) / len(obs_vals), 5) if obs_vals else None,
            "wape_stacked": _wape("stacked"), "wape_h1": _wape("h1"), "wape_h2": _wape("h2"),
            "ci_cov": ci_cov, "n_cov_eval": n_cov_eval, "n_in_band": n_in_band,
            "n_out_of_band": n_out_of_band, "exp_cov_low": exp_lo, "exp_cov_high": exp_hi,
            "exp_cov_exact": exp_exact,
            "cov_flagged": cov_flagged, "has_ci50": has_ci50, "has_pit": has_pit,
            "bias": bias,
            **({"join_warnings": j_warns} if j_warns else {}),
        })
    return series_map, summary_rows


def _extract_models_evolution(log_dir: Path | None, cal: dict[str, Any], fit_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    if log_dir is not None:
        bo = _safe_json(log_dir / "consortium" / "consortium_bakeoff.json")
        for ch in ("A", "B"):
            entry = bo.get(ch)
            if isinstance(entry, dict) and entry.get("evidence_available"):
                pm = entry.get("pre_holdout_metrics") or {}
                rep = entry.get("reported_diagnostics") or {}
                models.append({
                    "id": f"Charter_{ch}", "phase": "Consortium R1",
                    "desc": str(rep.get("mechanism_summary") or rep.get("summary") or f"Round-1 Charter {ch}")[:140],
                    "train_wape": _to_float(pm.get("train_wape")), "rolling_wape": _to_float(pm.get("rolling_wape")),
                    "persistence_wape": _to_float(pm.get("naive_persistence_wape")),
                    "train_r2": _to_float(rep.get("free_run_train_r2") if rep.get("free_run_train_r2") is not None else pm.get("train_r2")),
                    "ess": None, "rhat": None, "member_lpd": None,
                    "failures": list(entry.get("readiness_failures") or []), "winner": False,
                })
        sb = _safe_json(log_dir / "consortium" / "lab" / "lab_scoreboard.json")
        win_id = sb.get("winning_probe_id") or sb.get("best_probe_id")
        for pid, entry in sorted((sb.get("probes") or {}).items()):
            if not isinstance(entry, dict):
                continue
            pm = entry.get("pre_holdout_metrics") or {}
            rep = entry.get("reported_diagnostics") or {}
            hyp = entry.get("hypothesis") if isinstance(entry.get("hypothesis"), dict) else {}
            wave = entry.get("lab_wave") or ("2" if "w2" in pid.lower() else "1")
            models.append({
                "id": pid, "phase": f"Upfront Lab W{wave}",
                "desc": str(hyp.get("single_mechanism_change") or hyp.get("title") or rep.get("charter") or pid)[:140],
                "train_wape": _to_float(pm.get("train_wape")), "rolling_wape": _to_float(pm.get("rolling_wape")),
                "persistence_wape": _to_float(pm.get("naive_persistence_wape")),
                "train_r2": _to_float(rep.get("free_run_train_r2") if rep.get("free_run_train_r2") is not None else pm.get("train_r2")),
                "ess": None, "rhat": None, "member_lpd": None,
                "failures": list(entry.get("readiness_failures") or []), "winner": (pid == win_id),
            })

    conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else (cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {})
    raw_sc = (cal.get("sampler") or {}).get("convergence") if isinstance(cal.get("sampler"), dict) else None
    samp_conv = raw_sc if isinstance(raw_sc, dict) else {}
    ens = cal.get("ensemble_stacking") if isinstance(cal.get("ensemble_stacking"), dict) else {}
    tr_fit = cal.get("train_fit") if isinstance(cal.get("train_fit"), dict) else {}
    ro_fit = cal.get("rolling_origin") if isinstance(cal.get("rolling_origin"), dict) else {}
    mlpd = ens.get("member_lpd") if isinstance(ens.get("member_lpd"), dict) else {}
    weights = ens.get("weights") if isinstance(ens.get("weights"), dict) else {}

    def _pooled_wape(split_pref: str, field: str) -> float | None:
        vals = [r[field] for r in fit_summary if r["split"].startswith(split_pref) and r.get(field) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    hyp_keys = [k for k in ("H1", "H2", "H3") if k in conv or k in weights or k in mlpd] or ["H1", "H2"]
    for h_key in [*hyp_keys, "stacked"]:
        ch = conv.get(h_key) if isinstance(conv.get(h_key), dict) else {}
        is_st = h_key == "stacked"
        label = "Stacked Ensemble" if is_st else f"Full {h_key}"
        ess_v = (_to_float(cal.get("ess")) or _to_float(samp_conv.get("ess_min"))) if is_st else _to_float(ch.get("ess"))
        rhat_v = (_to_float(cal.get("rhat_max")) or _to_float(samp_conv.get("rhat_max"))) if is_st else _to_float(ch.get("rhat_max"))
        sfx = "stacked" if is_st else f"_{h_key.lower()}"
        tf_h = tr_fit.get(sfx) if isinstance(tr_fit.get(sfx), dict) else (tr_fit.get(h_key) if isinstance(tr_fit.get(h_key), dict) else {})
        w_field = "wape_stacked" if is_st else f"wape_{h_key.lower()}"
        tr_w = _to_float(tf_h.get("monthly_wape") or tf_h.get("wape")) or _pooled_wape("train", w_field)
        tr_r2 = _to_float(tf_h.get("monthly_r2") or tf_h.get("r2") or tf_h.get("annual_r2"))
        ro_w, pers_w = None, None
        raw_pf = ro_fit.get("per_fold")
        pf = raw_pf.get(sfx if sfx in raw_pf else h_key) if isinstance(raw_pf, dict) else None
        if isinstance(pf, dict) and pf:
            ws = [v for x in pf.values() if isinstance(x, dict) and (v := _to_float(x.get("wape"))) is not None]
            ps = [v for x in pf.values() if isinstance(x, dict) and (v := _to_float(x.get("wape_persistence"))) is not None]
            if ws:
                ro_w = round(sum(ws) / len(ws), 4)
            if ps:
                pers_w = round(sum(ps) / len(ps), 4)
        if ro_w is None:
            ro_w = _pooled_wape("rolling", w_field)
        w_h = _to_float(weights.get(h_key)) if not is_st else None
        desc = (
            f"Ensemble mode: {ens.get('ensemble_mode', 'stacked')}"
            if is_st
            else (f"{ch.get('label') + ' · ' if ch.get('label') else ''}Stacking weight: {100.0 * w_h:.1f}%" if w_h is not None else str(ch.get("label") or "Full Bayesian fit"))
        )
        lpd_v = _to_float(ens.get("stacked_lpd")) if is_st else _to_float(mlpd.get(h_key))
        models.append({
            "id": label, "phase": "Stage 2a Full Calib", "desc": desc[:140],
            "train_wape": tr_w, "rolling_wape": ro_w, "persistence_wape": pers_w, "train_r2": tr_r2,
            "ess": round(ess_v, 1) if ess_v is not None else None,
            "rhat": round(rhat_v, 4) if rhat_v is not None else None,
            "member_lpd": round(lpd_v, 2) if lpd_v is not None else None,
            "failures": [], "winner": is_st,
        })
    return models


def _safe_http_url(url: Any) -> str:
    s = str(url or "").strip()
    return s if (s.startswith("https://") or s.startswith("http://")) else ""


def _normalize_stream_role(raw_role: str) -> str:
    rl = str(raw_role or "").strip().upper()
    if not rl:
        return "UNMAPPED"
    # Evaluate explicit exclusions / negations BEFORE positive keywords (e.g. "NOT USED IN LIKELIHOOD").
    if any(
        tok in rl
        for tok in (
            "NOT USED",
            "UNUSED",
            "EXCLUD",
            "OMITTED",
            "DROP",
            "STAGE 2B",
            "STAGE-2B",
            "STAGE2B",
            "NOT FITTED",
            "UNFITTED",
            "ARCHIVE ONLY",
        )
    ):
        return "NOT USED"
    if "LIKELIHOOD" in rl or "FITTED" in rl:
        return "LIKELIHOOD"
    if "FORCING" in rl:
        return "FORCING"
    if "ANCHOR" in rl or "STAGE-1" in rl or "STAGE 1" in rl or "PRIOR" in rl:
        return "STAGE-1 ANCHOR"
    if "BENCHMARK" in rl or "HELD" in rl:
        return "BENCHMARK"
    if "DERIVED" in rl or "CHECK" in rl:
        return "DERIVED CHECK"
    return rl[:22]


def _extract_stream_accounting(cal: dict[str, Any], *, allow_holdout: bool = False) -> list[dict[str, str]]:
    """Extract normalized, secret-scrubbed, holdout-seal-safe stream_accounting entries from calibration.json."""
    raw = cal.get("stream_accounting")
    entries: list[dict[str, str]] = []

    def _emit(st_raw: str, role_raw: str, treat_raw: str) -> None:
        st_s = str(st_raw or "").strip()
        if not st_s:
            return
        rl_s = str(role_raw or "").strip()
        tr_s = str(treat_raw or "").strip()
        if not allow_holdout:
            if (
                _HOLDOUT_DATA_FILE_RE.search(st_s)
                or _contains_holdout_disclosure(st_s)
                or _contains_holdout_disclosure(rl_s)
                or _contains_holdout_disclosure(tr_s)
            ):
                return
        role_norm = _normalize_stream_role(rl_s or tr_s)
        entries.append({
            "stream": _mask_secrets(st_s)[:200],
            "role_raw": _mask_secrets(rl_s)[:60],
            "role": role_norm,
            "treatment": _mask_secrets(tr_s)[:320],
        })

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                _emit(
                    str(item.get("stream") or item.get("file") or item.get("name") or ""),
                    str(item.get("role") or item.get("status") or ""),
                    str(item.get("treatment") or item.get("note") or item.get("reason") or ""),
                )
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                _emit(
                    str(k),
                    str(v.get("role") or v.get("status") or ""),
                    str(v.get("treatment") or v.get("note") or v.get("reason") or ""),
                )
            elif isinstance(v, str):
                _emit(str(k), "", v)
    return entries


def _match_file_to_accounting(filename: str, accounting: list[dict[str, str]]) -> tuple[str, str]:
    """Match a manifest filename against calibration.json stream_accounting entries (exact token -> glob -> stem)."""
    fn_l = filename.lower()
    stem_l = Path(filename).stem.lower()
    # 1. Exact filename token match (avoids e.g. cases.csv matching subnational_cases.csv)
    for ent in accounting:
        tokens = [t.strip("`\"'()[]{}") for t in re.split(r"[\s,;/+]+", ent["stream"].lower()) if t]
        if fn_l in tokens:
            return ent["role"], ent["treatment"]
    # 2. Prefix wildcard match (e.g., surv_region_*)
    for ent in accounting:
        for pat in re.findall(r"([a-z0-9_]+)\*", ent["stream"].lower()):
            if len(pat) >= 4 and fn_l.startswith(pat):
                return ent["role"], ent["treatment"]
    # 3. Exact stem token match
    for ent in accounting:
        tokens = [Path(t.strip("`\"'()[]{}")).stem for t in re.split(r"[\s,;/+]+", ent["stream"].lower()) if t]
        if len(stem_l) >= 6 and stem_l in tokens:
            return ent["role"], ent["treatment"]
    return "UNMAPPED", ""


def _build_csv_plot_sample(
    path: Path,
    *,
    allow_holdout: bool,
    max_rows: int = 100,
    max_cols: int = 8,
) -> dict[str, Any] | None:
    """Build a compact columnar sample of a regular CSV for inline Data View empirical plotting."""
    try:
        if path.stat().st_size > 8 * 1024 * 1024:
            return None
        with path.open(encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh)
            hdr = [str(c).strip() for c in next(rd, [])]
            if not hdr:
                return None
            split_idx = next((i for i, h in enumerate(hdr) if h.lower() in _SPLIT_COL_NAMES), None)
            all_rows: list[list[str]] = []
            for idx_r, row in enumerate(rd):
                if idx_r >= 4000:
                    break
                if not allow_holdout and split_idx is not None:
                    sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                    if not _is_allowed_preholdout_split(sp_val):
                        continue
                all_rows.append(row)
    except (OSError, csv.Error):
        return None
    if not all_rows:
        return None

    # Thin evenly to at most max_rows
    n_tot = len(all_rows)
    if n_tot > max_rows:
        step = float(n_tot - 1) / float(max_rows - 1)
        sampled = [all_rows[int(round(i * step))] for i in range(max_rows)]
    else:
        sampled = all_rows

    # Classify columns (numeric vs text) and pick up to max_cols informative columns
    ncols = min(len(hdr), max_cols)
    cols = hdr[:ncols]
    num_cols: list[str] = []
    cat_cols: list[str] = []
    col_vals: dict[str, list[Any]] = {}
    for j, cname in enumerate(cols):
        raw_c = [str(r[j]).strip() if j < len(r) else "" for r in sampled]
        parsed_nums = [_to_float(v) for v in raw_c]
        n_nonempty = sum(1 for v in raw_c if v != "")
        n_num = sum(1 for v in parsed_nums if v is not None)
        if n_nonempty > 0 and n_num >= max(1, int(0.75 * n_nonempty)):
            num_cols.append(cname)
            col_vals[cname] = [_round_sig(v, 6) for v in parsed_nums]
        else:
            cat_cols.append(cname)
            col_vals[cname] = [_mask_secrets(v)[:36] for v in raw_c]
    if not num_cols:
        return None
    return {
        "n_sampled": len(sampled),
        "n_total": n_tot,
        "columns": cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "values": col_vals,
    }


def _extract_data_inventory(app_dir: Path, *, allow_holdout: bool, cal: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract gathered/extracted file catalog with source links, stream accounting roles, CSV schemas/plots, and forensics."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    raw_files = [f for f in (man.get("files") or man.get("datasets") or []) if isinstance(f, dict)]
    accounting = _extract_stream_accounting(cal or {}, allow_holdout=allow_holdout)
    role_counts: dict[str, int] = defaultdict(int)
    items: list[dict[str, Any]] = []
    plot_budget_files = 0
    max_plot_files = 18

    for f in raw_files:
        fn = str(f.get("filename") or "").strip()
        if not fn:
            continue
        p = _confine_regular_file(data_dir, fn)
        ext = Path(fn).suffix.lower().lstrip(".") or "file"
        size_kb: float | None = None
        if p is not None:
            try:
                size_kb = round(p.stat().st_size / 1024.0, 1)
            except OSError:
                p = None
        model_role, model_treatment = _match_file_to_accounting(fn, accounting)
        role_counts[model_role] += 1

        # Holdout safety: when sealed, NEVER read arbitrary unblinded CSV rows (e.g., surveillance_subnational.csv);
        # only explicitly pre-split `*_train.csv` files (non-holdout) get safe previews & inline plots while sealed.
        is_explicit_train_csv = (
            ext == "csv"
            and fn.lower().endswith("_train.csv")
            and not _HOLDOUT_DATA_FILE_RE.search(fn)
        )
        can_preview_csv = (ext == "csv" and p is not None) and (allow_holdout or is_explicit_train_csv)

        n_rows: int | None = None
        cols: list[str] = []
        preview_rows: list[list[str]] = []
        plot_data: dict[str, Any] | None = None
        if ext == "csv" and p is not None:
            try:
                with p.open(encoding="utf-8", errors="replace") as fh:
                    rd = csv.reader(fh)
                    hdr = next(rd, [])
                    # Locate split column across the COMPLETE header before slicing displayed column chips
                    full_hdr = [str(c).strip() for c in hdr]
                    cols = full_hdr[:14]
                    split_idx = next((i for i, h in enumerate(full_hdr) if h.lower() in _SPLIT_COL_NAMES), None)
                    cnt = 0
                    for row in rd:
                        if not allow_holdout and split_idx is not None:
                            sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                            if not _is_allowed_preholdout_split(sp_val):
                                continue
                        cnt += 1
                        if can_preview_csv and len(preview_rows) < 8:
                            preview_rows.append([_mask_secrets(str(c))[:48] for c in row[:10]])
                    n_rows = cnt
            except Exception:
                pass
            if can_preview_csv and plot_budget_files < max_plot_files and (n_rows or 0) >= 2:
                plot_data = _build_csv_plot_sample(p, allow_holdout=allow_holdout)
                if plot_data is not None:
                    plot_budget_files += 1

        src_url = _safe_http_url(f.get("source_url") or f.get("url"))
        items.append({
            "filename": fn,
            "ext": ext,
            "source": _mask_secrets(str(f.get("source") or "")),
            "url": src_url,
            "description": _mask_secrets(str(f.get("description") or ""))[:240],
            "sha256": str(f.get("sha256") or "")[:12],
            "size_kb": size_kb,
            "n_rows": n_rows,
            "cols": cols,
            "preview_rows": preview_rows,
            "plot_data": plot_data,
            "model_role": model_role,
            "model_treatment": model_treatment,
            "from_wayback": bool(f.get("from_wayback")),
            "cache_tier": str(f.get("cache_tier") or ""),
        })

    # Extract decision_contract.yaml claim -> data_files provenance if present
    claim_map: list[dict[str, Any]] = []
    dc_p = _confine_regular_file(app_dir, "decision_contract.yaml")
    if dc_p is not None:
        try:
            import yaml as _yaml
            dc = _yaml.safe_load(dc_p.read_text(encoding="utf-8", errors="replace")) or {}
            if isinstance(dc, dict):
                ce = dc.get("claim_evidence") if isinstance(dc.get("claim_evidence"), dict) else {}
                pc = dc.get("primary_claims") if isinstance(dc.get("primary_claims"), dict) else {}
                for cid, meta in ce.items():
                    if isinstance(meta, dict):
                        claim_map.append({
                            "claim_id": str(cid),
                            "claim_type": str(meta.get("claim_type") or ""),
                            "statement": _mask_secrets(str(pc.get(cid) or meta.get("statement") or ""))[:220],
                            "data_files": [str(x) for x in (meta.get("data_files") or [])],
                            "bib_refs": [str(x) for x in (meta.get("bib_refs") or [])],
                            "source": _mask_secrets(str(meta.get("source") or ""))[:160],
                        })
        except Exception:
            pass

    forensics_md = ""
    if allow_holdout:
        f_p = _confine_regular_file(data_dir, "data_forensics.md")
        if f_p is not None:
            try:
                raw_for, _, _ = _read_bounded_bytes(f_p, 18000)
                forensics_md = _mask_secrets(raw_for.decode("utf-8", errors="replace"))
            except OSError:
                forensics_md = ""

    return {
        "files": items,
        "claim_map": claim_map,
        "stream_accounting": accounting,
        "role_summary": dict(role_counts),
        "forensics_md": forensics_md,
        "sealed_redacted": not allow_holdout,
    }


def _extract_benchmarks(
    cal: dict[str, Any],
    *,
    series_map: dict[str, Any] | None = None,
    allow_holdout: bool = True,
) -> list[dict[str, Any]]:
    """Parse benchmark_replay, Stage-1 micro anchors, and cross-hypothesis pivotal checks."""
    raw_br = cal.get("benchmark_replay")
    h1_list: list[dict[str, Any]] = []
    h2_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_br, list):
        h1_list = [b for b in raw_br if isinstance(b, dict)]
    elif isinstance(raw_br, dict):
        safe_br = {
            k: v
            for k, v in raw_br.items()
            if allow_holdout or not _is_sealed_forbidden_key(k)
        }
        low_map = {str(k).lower(): v for k, v in safe_br.items()}
        raw_h1 = low_map.get("h1")
        raw_h2 = low_map.get("h2")
        if isinstance(raw_h1, list):
            h1_list = [b for b in raw_h1 if isinstance(b, dict)]
        elif not h1_list:
            for v in safe_br.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    h1_list = [b for b in v if isinstance(b, dict)]
                    break
        if isinstance(raw_h2, list):
            for b in raw_h2:
                if isinstance(b, dict):
                    key = str(b.get("benchmark_id") or b.get("name") or b.get("label") or "")
                    if key:
                        h2_map[key] = b

    def _pass_flag(d: dict[str, Any]) -> bool | None:
        v = _first_not_none(d.get("pass"), d.get("passed"))
        return bool(v) if isinstance(v, bool) else None

    out: list[dict[str, Any]] = []
    for b in h1_list:
        bid = str(b.get("benchmark_id") or b.get("name") or b.get("label") or "")
        b2 = h2_map.get(bid, {})
        role = str(b.get("role") or "")
        prov = str(b.get("provenance") or b.get("geography") or "").strip()
        out.append({
            "id": bid,
            "label": str(b.get("label") or b.get("name") or bid),
            "role": role,
            "provenance": prov or ("External / held-out" if role == "held_out" else "Unspecified"),
            "observed": _to_float(_first_not_none(b.get("observed"), b.get("target"))),
            "obs_low": _to_float(b.get("obs_low")),
            "obs_high": _to_float(b.get("obs_high")),
            "h1_modeled": _to_float(_first_not_none(b.get("modeled"), b.get("engine"))),
            "h1_pass": _pass_flag(b),
            "h2_modeled": _to_float(_first_not_none(b2.get("modeled"), b2.get("engine"))),
            "h2_pass": _pass_flag(b2),
        })

    # Also surface Stage-1 micro-calibration anchors when benchmark_replay is empty
    s1 = cal.get("stage1_micro_calibration")
    if not out and isinstance(s1, dict):
        for pname, meta in s1.items():
            if not isinstance(meta, dict):
                continue
            s1_mu = _to_float(_first_not_none(meta.get("stage1_mean"), meta.get("mean")))
            s1_sd = _to_float(_first_not_none(meta.get("stage1_sd"), meta.get("sd")))
            arms = meta.get("arms") if isinstance(meta.get("arms"), list) else []
            if s1_mu is None:
                continue
            out.append({
                "id": f"stage1_{pname}",
                "label": f"Stage-1 micro anchor: {pname}" + (f" ({len(arms)} trial arms)" if arms else ""),
                "role": "stage1_anchor",
                "provenance": ", ".join(str(a)[:48] for a in arms[:2]) or "Stage-1 micro-calibration",
                "observed": s1_mu,
                "obs_low": (s1_mu - 1.96 * s1_sd) if s1_sd is not None else None,
                "obs_high": (s1_mu + 1.96 * s1_sd) if s1_sd is not None else None,
                "h1_modeled": None,
                "h1_pass": None,
                "h2_modeled": None,
                "h2_pass": None,
            })

    # Include hypothesis-level pivotal target series from calibration_fit.csv when present
    if series_map:
        seen_ids = {b["id"] for b in out}
        for sid, ser in sorted(series_map.items()):
            if str(ser.get("split") or "").lower() != "pivotal_target":
                continue
            pts = ser.get("points") or []
            if not pts:
                continue
            multi_p = len(pts) > 1
            for pt_idx, pt in enumerate(pts):
                per = str(pt.get("period") or pt_idx)
                bid = (
                    f"pivotal_{ser.get('metric')}_{ser.get('stratum')}_{per}"
                    if multi_p
                    else f"pivotal_{ser.get('metric')}_{ser.get('stratum')}"
                )
                if bid in seen_ids:
                    continue
                seen_ids.add(bid)
                out.append({
                    "id": bid,
                    "label": f"{ser.get('metric')} [{ser.get('stratum')}] ({pt.get('period')})",
                    "role": "pivotal_target",
                    "provenance": "Target-geography pivotal check",
                    "observed": pt.get("obs"),
                    "obs_low": None,
                    "obs_high": None,
                    "stacked_modeled": pt.get("stacked"),
                    "h1_modeled": pt.get("h1"),
                    "h1_pass": None,
                    "h2_modeled": pt.get("h2"),
                    "h2_pass": None,
                })
    return out


def _pure_python_collinear_pairs(
    cols: list[str],
    values: dict[str, list[float | None]],
    *,
    min_abs_r: float = 0.70,
    max_pairs: int = 12,
) -> list[dict[str, Any]]:
    """Pure-stdlib Pearson correlation scan over columnar draw arrays (zero NumPy required)."""
    d = len(cols)
    if d < 2:
        return []
    pairs: list[dict[str, Any]] = []
    for i in range(d):
        xi = values.get(cols[i]) or []
        for j in range(i + 1, d):
            xj = values.get(cols[j]) or []
            n_pair = min(len(xi), len(xj))
            xs: list[float] = []
            ys: list[float] = []
            for k in range(n_pair):
                a, b = xi[k], xj[k]
                if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
                    xs.append(a)
                    ys.append(b)
            n_ok = len(xs)
            if n_ok < 8:
                continue
            mx = sum(xs) / float(n_ok)
            my = sum(ys) / float(n_ok)
            sxx = sum((a - mx) * (a - mx) for a in xs)
            syy = sum((b - my) * (b - my) for b in ys)
            if sxx <= 1e-18 or syy <= 1e-18:
                continue
            r = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(sxx * syy)
            if math.isfinite(r) and abs(r) >= min_abs_r:
                pairs.append({"p1": cols[i], "p2": cols[j], "r": round(r, 3)})
    pairs.sort(key=lambda item: -abs(float(item["r"])))
    return pairs[:max_pairs]


def _weighted_quantile_summary(pairs: list[tuple[float, float]]) -> dict[str, float | None] | None:
    """Compute weighted mean, SD, and quantiles (q025, q25, median, q75, q975) from `(value, weight)` pairs."""
    clean = [(v, w) for v, w in pairs if math.isfinite(v) and math.isfinite(w) and w > 0.0]
    if not clean:
        return None
    w_tot = sum(w for _, w in clean)
    if w_tot <= 0.0:
        return None
    mu = sum(v * w for v, w in clean) / w_tot
    var = sum(w * (v - mu) * (v - mu) for v, w in clean) / w_tot
    sd = math.sqrt(max(0.0, var))
    clean.sort(key=lambda vw: vw[0])

    def _q(prob: float) -> float:
        acc = 0.0
        for v, w in clean:
            acc += w / w_tot
            if acc >= prob:
                return v
        return clean[-1][0]

    return {
        "post_mean": _round_sig(mu, 6),
        "post_sd": _round_sig(sd, 6),
        "post_q025": _round_sig(_q(0.025), 6),
        "post_q25": _round_sig(_q(0.25), 6),
        "post_median": _round_sig(_q(0.50), 6),
        "post_q75": _round_sig(_q(0.75), 6),
        "post_q975": _round_sig(_q(0.975), 6),
    }


def _load_draws_csv_sample(
    path: Path,
    *,
    allow_holdout: bool = False,
    max_draws: int = 300,
    max_cols: int = 24,
) -> dict[str, Any] | None:
    """Stream an entire output/posterior_draws*.csv (<=16 MiB) with split filtering, weight awareness & chain-stratified reservoir sampling."""
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
            return None
        with path.open(encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh)
            hdr = [str(c).strip() for c in next(rd, [])]
            if not hdr:
                return None

            split_idx = next((i for i, h in enumerate(hdr) if h.lower() in _SPLIT_COL_NAMES), None)
            chain_idx = next(
                (i for i, h in enumerate(hdr) if h.lower() in ("chain", "chain_id", "walker", "walker_id", "cloud", "group", "group_id")),
                None,
            )
            weight_idx = next((i for i, h in enumerate(hdr) if h.lower() in ("weight", "weights", "w")), None)
            logw_idx = next((i for i, h in enumerate(hdr) if h.lower() in ("log_weight", "log_weights", "logw", "log_w")), None)
            has_weights = (weight_idx is not None) or (logw_idx is not None)

            skip_cols = {
                "draw", "draw_id", "sample", "index", "idx",
                "weight", "weights", "w", "log_weight", "log_weights", "logw", "log_w",
                "loglik", "log_lik", "lp",
                "chain", "chain_id", "walker", "walker_id", "cloud", "group", "group_id",
                "split", "hypothesis", "model",
            }
            cand_indices = [i for i, h in enumerate(hdr) if h and h.lower() not in skip_cols][: max_cols + 8]
            if not cand_indices:
                return None

            rng = random.Random(20260418)
            n_total = 0

            # Weighted mode: keep up to 25,000 rows via uniform reservoir (unbiased relative weights) so exact
            # weighted stats and deterministic systematic resampling reflect true posterior mass.
            weighted_pool: list[tuple[list[float | None], int | None, float]] = []
            weighted_cap = 25000

            # Unweighted mode: per-chain Algorithm-R reservoirs across the COMPLETE file (never truncated at 5k).
            res_by_chain: dict[int | None, list[list[float | None]]] = defaultdict(list)
            seen_by_chain: dict[int | None, int] = defaultdict(int)
            per_chain_cap = max(max_draws, 400)
            max_chain_buckets = 32

            for row in rd:
                if not allow_holdout and split_idx is not None:
                    sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                    if not _is_allowed_preholdout_split(sp_val):
                        continue

                w_raw: float = 1.0
                if has_weights:
                    if weight_idx is not None:
                        wv = _to_float(row[weight_idx]) if weight_idx < len(row) else None
                        if wv is None or wv < 0.0:
                            continue
                        w_raw = wv
                    elif logw_idx is not None:
                        lwv = _to_float(row[logw_idx]) if logw_idx < len(row) else None
                        if lwv is None:
                            continue
                        w_raw = lwv

                ch_val: int | None = None
                if chain_idx is not None and chain_idx < len(row):
                    cv = _to_float(row[chain_idx])
                    if cv is not None:
                        ch_val = int(round(cv))

                vals_row = [_to_float(row[j]) if j < len(row) else None for j in cand_indices]
                n_total += 1

                if has_weights:
                    if len(weighted_pool) < weighted_cap:
                        weighted_pool.append((vals_row, ch_val, w_raw))
                    else:
                        j_rep = rng.randrange(n_total)
                        if j_rep < weighted_cap:
                            weighted_pool[j_rep] = (vals_row, ch_val, w_raw)
                else:
                    bucket = ch_val if (ch_val is not None and (ch_val in seen_by_chain or len(seen_by_chain) < max_chain_buckets)) else None
                    seen_by_chain[bucket] += 1
                    cnt_b = seen_by_chain[bucket]
                    buf = res_by_chain[bucket]
                    if len(buf) < per_chain_cap:
                        buf.append(vals_row)
                    else:
                        j_rep = rng.randrange(cnt_b)
                        if j_rep < per_chain_cap:
                            buf[j_rep] = vals_row
    except (OSError, csv.Error):
        return None

    if n_total == 0:
        return None

    sampled_rows: list[list[float | None]] = []
    sampled_chains: list[int | None] = []
    stats_source: list[tuple[list[float | None], float]] = []

    if has_weights:
        if not weighted_pool:
            return None
        if weight_idx is not None:
            raw_ws = [item[2] for item in weighted_pool]
            w_sum = sum(raw_ws)
            if w_sum <= 0.0:
                return None
            norm_ws = [w / w_sum for w in raw_ws]
        else:
            lws = [item[2] for item in weighted_pool]
            lmax = max(lws)
            exps = [math.exp(max(-700.0, lw - lmax)) for lw in lws]
            w_sum = sum(exps)
            if w_sum <= 0.0:
                return None
            norm_ws = [e / w_sum for e in exps]

        stats_source = [(item[0], w) for item, w in zip(weighted_pool, norm_ws)]

        # Deterministic weighted systematic resampling for corner plots & correlation scans
        m_out = min(max_draws, len(weighted_pool))
        cdf = 0.0
        idx_p = 0
        n_pool = len(weighted_pool)
        cdf = norm_ws[0]
        for k in range(m_out):
            u_k = (0.5 + float(k)) / float(m_out)
            while idx_p < n_pool - 1 and cdf < u_k:
                idx_p += 1
                cdf += norm_ws[idx_p]
            sampled_rows.append(weighted_pool[idx_p][0])
            sampled_chains.append(weighted_pool[idx_p][1])
    else:
        buckets = sorted(res_by_chain.keys(), key=lambda b: (b is None, b if b is not None else 0))
        tot_seen = sum(seen_by_chain[b] for b in buckets)
        if tot_seen <= 0:
            return None
        for b in buckets:
            buf = res_by_chain[b]
            if not buf:
                continue
            w_each = float(seen_by_chain[b]) / float(len(buf))
            for r_vals in buf:
                stats_source.append((r_vals, w_each))

        # Proportional stratified allocation across all seen chains (ensuring every chain is represented)
        quotas: dict[int | None, int] = {}
        rem_target = min(max_draws, tot_seen)
        for b in buckets:
            avail = len(res_by_chain[b])
            q = max(1, int(round(rem_target * float(seen_by_chain[b]) / float(tot_seen)))) if rem_target >= len(buckets) else 0
            quotas[b] = min(avail, q)
        # Adjust quotas cleanly to match rem_target without starving any chain
        while sum(quotas.values()) > rem_target:
            cand_b = max(buckets, key=lambda b: quotas[b])
            if quotas[cand_b] <= 1 and len(buckets) <= rem_target:
                break
            quotas[cand_b] -= 1
        while sum(quotas.values()) < rem_target:
            growable = [b for b in buckets if quotas[b] < len(res_by_chain[b])]
            if not growable:
                break
            best_b = max(growable, key=lambda b: seen_by_chain[b] / max(1, quotas[b]))
            quotas[best_b] += 1

        for b in buckets:
            q = quotas[b]
            if q <= 0:
                continue
            buf = res_by_chain[b]
            if len(buf) <= q:
                chosen = buf
            else:
                step = float(len(buf) - 1) / float(q - 1) if q > 1 else 0.0
                chosen = [buf[int(round(i * step))] for i in range(q)]
            for r_vals in chosen:
                sampled_rows.append(r_vals)
                sampled_chains.append(b)

    if not sampled_rows:
        return None

    keep_cols: list[str] = []
    values: dict[str, list[float | None]] = {}
    column_stats: dict[str, dict[str, float | None]] = {}
    for pos, j in enumerate(cand_indices):
        if len(keep_cols) >= max_cols:
            break
        col_name = hdr[j]
        vals = [r[pos] for r in sampled_rows]
        fin_vals = [v for v in vals if v is not None]
        if len(fin_vals) < max(2, int(0.5 * len(sampled_rows))):
            continue
        keep_cols.append(col_name)
        values[col_name] = [_round_sig(v, 6) for v in vals]
        stat = _weighted_quantile_summary([(r_vals[pos], w) for r_vals, w in stats_source if r_vals[pos] is not None])
        if stat is not None:
            column_stats[col_name] = stat

    if not keep_cols:
        return None
    out: dict[str, Any] = {
        "n": len(sampled_rows),
        "n_total": n_total,
        "columns": keep_cols,
        "values": values,
        "source_file": path.name,
        "weighted": bool(has_weights),
        "column_stats": column_stats,
    }
    if chain_idx is not None and all(c is not None for c in sampled_chains):
        ch_ints = [int(c) for c in sampled_chains if c is not None]
        if len(set(ch_ints)) >= 2:
            out["chain"] = ch_ints
    return out


def _sanitize_draws_block(draws: Any) -> dict[str, Any]:
    """Validate and normalize an untrusted draws block from JSON or CSV without ever raising."""
    empty: dict[str, Any] = {"n": 0, "columns": [], "values": {}}
    if not isinstance(draws, dict):
        return empty
    raw_cols = draws.get("columns")
    raw_vals = draws.get("values")
    if not isinstance(raw_cols, list) or not isinstance(raw_vals, dict):
        return empty
    raw_n = draws.get("n")
    hint_n: int | None = None
    if isinstance(raw_n, (int, float)) and not isinstance(raw_n, bool) and math.isfinite(float(raw_n)):
        hint_n = max(0, int(raw_n))

    clean_cols: list[str] = []
    clean_vals: dict[str, list[float | None]] = {}
    lengths: list[int] = []
    for c in raw_cols[:24]:
        cn = str(c).strip()
        arr = raw_vals.get(cn)
        if not cn or not isinstance(arr, list) or not arr:
            continue
        parsed = [_round_sig(_to_float(v), 6) for v in arr[:600]]
        if not any(v is not None for v in parsed):
            continue
        clean_cols.append(cn)
        clean_vals[cn] = parsed
        lengths.append(len(parsed))
    if not clean_cols:
        return empty
    n_clean = min(lengths)
    if hint_n is not None and hint_n > 0:
        n_clean = min(n_clean, hint_n)
    if n_clean <= 0:
        return empty
    for cn in clean_cols:
        clean_vals[cn] = clean_vals[cn][:n_clean]

    out: dict[str, Any] = {
        "n": n_clean,
        "columns": clean_cols,
        "values": clean_vals,
    }
    if isinstance(draws.get("n_total"), (int, float)) and not isinstance(draws.get("n_total"), bool):
        out["n_total"] = int(draws["n_total"])
    if isinstance(draws.get("source_file"), str):
        out["source_file"] = draws["source_file"][:120]
    if draws.get("weighted") is True:
        out["weighted"] = True
    for id_key in ("chain", "group", "walker"):
        arr_id = draws.get(id_key)
        if isinstance(arr_id, list) and len(arr_id) >= n_clean:
            parsed_ids: list[int] = []
            ok_ids = True
            for v in arr_id[:n_clean]:
                fv = _to_float(v)
                if fv is None:
                    ok_ids = False
                    break
                parsed_ids.append(int(round(fv)))
            if ok_ids and len(set(parsed_ids)) >= 2:
                out[id_key] = parsed_ids
    return out


def _extract_posterior_diagnostics(
    app_dir: Path,
    cal: dict[str, Any],
    *,
    allow_holdout: bool,
) -> dict[str, Any]:
    """Extract per-parameter posteriors, R-hat/ESS/Tail-ESS/MCSE, chain agreement & thinned draws.

    Priority (merged per canonical hypothesis so partial sidecars never hide sibling hypotheses):
      1. Phase-2 sidecar `output/posterior_diagnostics.json` (rich Vehtari diagnostics + chains + draws)
      2. Fallback for ALL existing runs: `calibration.json` (`identifiability`, `hypotheses`, `convergence`,
         `fitted_parameters`) + `output/posterior_draws_summary.json` + confined non-holdout
         `output/posterior_draws*.csv` (<=300 rows x <=24 numeric columns).
    """
    out_dir = app_dir / "output"
    hyps: dict[str, dict[str, Any]] = {}
    seen_canon: set[str] = set()

    raw_ens = cal.get("ensemble_stacking")
    raw_ens_w = raw_ens.get("weights") if isinstance(raw_ens, dict) else None
    ens_w: dict[str, Any] = raw_ens_w if isinstance(raw_ens_w, dict) else {}

    def _parse_rhat(raw_v: Any, explicit_inf: bool = False) -> tuple[float | None, bool]:
        if explicit_inf:
            return 999.0, True
        if isinstance(raw_v, str) and raw_v.strip().lower() in ("inf", "+inf", "infinity", "+infinity"):
            return 999.0, True
        if isinstance(raw_v, float) and math.isinf(raw_v) and raw_v > 0:
            return 999.0, True
        fv = _to_float(raw_v)
        if fv is None:
            return None, False
        if fv >= 999.0:
            return 999.0, True
        return round(fv, 4), False

    def _finalize_hyp(
        label: str,
        *,
        source: str,
        sampler: str,
        ess: float | None,
        rhat_max: float | None,
        rhat_max_inf: bool,
        pareto_k: float | None,
        stacking_weight: float | None,
        degenerate: bool,
        stopped_reason: str,
        params_map: dict[str, dict[str, Any]],
        chain_agree: list[dict[str, Any]],
        draws: dict[str, Any] | None,
        collinear: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        param_list: list[dict[str, Any]] = []
        n_bad_rhat = n_low_ess = n_low_tess = n_boundary = 0
        any_param_rhat_inf = False
        for pname, pm in params_map.items():
            if not isinstance(pm, dict):
                continue
            rhat, rhat_inf_p = _parse_rhat(pm.get("rhat"), bool(pm.get("rhat_inf")))
            if rhat_inf_p:
                any_param_rhat_inf = True
            ess_p = _to_float(pm.get("ess"))
            tess_p = _to_float(pm.get("tail_ess"))
            mcse_p = _round_sig(_to_float(pm.get("mcse")), 6)
            bm = _to_float(pm.get("boundary_mass"))
            vc = _to_float(pm.get("variance_contraction"))
            ci95 = pm.get("post_95ci") if isinstance(pm.get("post_95ci"), (list, tuple)) and len(pm["post_95ci"]) == 2 else None
            po_q025 = _round_sig(_to_float(_first_not_none(pm.get("post_q025"), ci95[0] if ci95 else None)), 6)
            po_q975 = _round_sig(_to_float(_first_not_none(pm.get("post_q975"), ci95[1] if ci95 else None)), 6)
            po_med = _round_sig(_to_float(_first_not_none(pm.get("post_median"), pm.get("post_mean"))), 6)
            po_mean = _round_sig(_to_float(_first_not_none(pm.get("post_mean"), po_med)), 6)
            po_sd = _round_sig(_to_float(pm.get("post_sd")), 6)
            pr_mean = _round_sig(_to_float(pm.get("prior_mean")), 6)
            pr_sd = _round_sig(_to_float(pm.get("prior_sd")), 6)
            lo = _round_sig(_to_float(pm.get("lo")), 6)
            hi = _round_sig(_to_float(pm.get("hi")), 6)
            pr_q025 = _to_float(pm.get("prior_q025"))
            pr_q975 = _to_float(pm.get("prior_q975"))
            prior_approx = False
            if (pr_q025 is None or pr_q975 is None) and pr_mean is not None and pr_sd is not None and pr_sd > 0.0:
                pr_q025 = pr_mean - 1.96 * pr_sd
                pr_q975 = pr_mean + 1.96 * pr_sd
                if lo is not None:
                    pr_q025 = max(lo, pr_q025)
                if hi is not None:
                    pr_q975 = min(hi, pr_q975)
                prior_approx = True

            if rhat_inf_p or (rhat is not None and rhat > 1.05):
                n_bad_rhat += 1
            if ess_p is not None and ess_p < 200.0:
                n_low_ess += 1
            if tess_p is not None and tess_p < 100.0:
                n_low_tess += 1
            if bm is not None and bm >= 0.10:
                n_boundary += 1

            param_list.append({
                "name": str(pname),
                "prior_mean": pr_mean,
                "prior_sd": pr_sd,
                "prior_q025": _round_sig(pr_q025, 6),
                "prior_q975": _round_sig(pr_q975, 6),
                "prior_approx": prior_approx,
                "lo": lo,
                "hi": hi,
                "post_mean": po_mean,
                "post_median": po_med,
                "post_sd": po_sd,
                "post_q025": po_q025,
                "post_q25": _round_sig(_to_float(pm.get("post_q25")), 6),
                "post_q75": _round_sig(_to_float(pm.get("post_q75")), 6),
                "post_q975": po_q975,
                "variance_contraction": vc,
                "boundary_mass": bm,
                "rhat": rhat,
                "rhat_inf": rhat_inf_p,
                "ess": round(ess_p, 1) if ess_p is not None else None,
                "tail_ess": round(tess_p, 1) if tess_p is not None else None,
                "mcse": mcse_p,
                "identifiability": str(pm.get("identifiability") or ""),
                "source": _mask_secrets(str(pm.get("source") or ""))[:140],
            })

        draws_clean = _sanitize_draws_block(draws)
        if collinear is None and draws_clean["n"] >= 8:
            collinear = _pure_python_collinear_pairs(draws_clean["columns"], draws_clean["values"], min_abs_r=0.70, max_pairs=12)
        collinear_list = [
            c for c in (collinear or [])
            if isinstance(c, dict) and c.get("p1") and c.get("p2") and _to_float(c.get("r")) is not None
        ]
        n_flag_ch = sum(1 for c in chain_agree if isinstance(c, dict) and c.get("flagged"))
        is_rhat_max_inf = bool(rhat_max_inf or any_param_rhat_inf or (rhat_max is not None and rhat_max >= 999.0))
        if is_rhat_max_inf and n_bad_rhat == 0:
            n_bad_rhat = 1

        return {
            "label": label,
            "source": source,
            "sampler": sampler,
            "ess": ess,
            "rhat_max": 999.0 if is_rhat_max_inf else rhat_max,
            "rhat_max_inf": is_rhat_max_inf,
            "pareto_k": pareto_k,
            "stacking_weight": stacking_weight,
            "degenerate": bool(degenerate),
            "stopped_reason": _mask_secrets(str(stopped_reason or ""))[:240],
            "parameters": param_list,
            "collinear_pairs": collinear_list,
            "chain_loglik_agreement": chain_agree,
            "draws": draws_clean,
            "flags_summary": {
                "n_params": len(param_list),
                "n_bad_rhat": n_bad_rhat,
                "n_low_ess": n_low_ess,
                "n_low_tail_ess": n_low_tess,
                "n_boundary": n_boundary,
                "n_collinear": len(collinear_list),
                "n_flagged_chains": n_flag_ch,
                "degenerate": bool(degenerate),
            },
        }

    # 1. Preferred Phase-2 sidecar: output/posterior_diagnostics.json (size-capped at 16 MiB)
    pd_p = _confine_regular_file(out_dir, "posterior_diagnostics.json") if out_dir.is_dir() else None
    if pd_p is not None:
        try:
            if pd_p.stat().st_size > 16 * 1024 * 1024:
                pd_p = None
        except OSError:
            pd_p = None
    if pd_p is not None:
        raw_pd = _safe_json(pd_p)
        raw_hyps = (
            raw_pd.get("hypotheses")
            if isinstance(raw_pd.get("hypotheses"), dict)
            else ({str(raw_pd.get("label") or "H1"): raw_pd} if isinstance(raw_pd.get("parameters"), dict) else {})
        )
        for hkey, hdata in raw_hyps.items():
            if not isinstance(hdata, dict):
                continue
            hk_str = str(hkey).strip()
            if not hk_str or (not allow_holdout and _is_holdout_hyp_key(hk_str)):
                continue
            params_d = hdata.get("parameters") if isinstance(hdata.get("parameters"), dict) else {}
            is_degen = bool(hdata.get("degenerate"))
            if not params_d and not is_degen:
                continue
            ck = _canon_hyp_key(hk_str)
            if ck in seen_canon:
                continue
            seen_canon.add(ck)
            rm_val, rm_inf = _parse_rhat(hdata.get("rhat_max"), bool(hdata.get("rhat_max_inf")))
            hyps[hk_str] = _finalize_hyp(
                hk_str,
                source="output/posterior_diagnostics.json",
                sampler=str(hdata.get("sampler") or ""),
                ess=_to_float(hdata.get("ess")),
                rhat_max=rm_val,
                rhat_max_inf=rm_inf,
                pareto_k=_to_float(hdata.get("pareto_k")),
                stacking_weight=_to_float(_match_key_ci(ens_w, hk_str)),
                degenerate=is_degen,
                stopped_reason=str(hdata.get("stopped_reason") or ""),
                params_map=params_d,
                chain_agree=[c for c in (hdata.get("chain_loglik_agreement") or []) if isinstance(c, dict)] if isinstance(hdata.get("chain_loglik_agreement"), list) else [],
                draws=hdata.get("draws") if isinstance(hdata.get("draws"), dict) else None,
                collinear=hdata.get("collinear_pairs") if isinstance(hdata.get("collinear_pairs"), list) else None,
            )

    # 2. Fallback / supplement from calibration.json + posterior_draws_summary.json + posterior_draws*.csv
    # Runs even when a partial sidecar exists, merging only hypotheses not yet covered by the sidecar.
    draw_csvs: dict[str, dict[str, Any]] = {}
    if out_dir.is_dir() and not out_dir.is_symlink():
        for fp in sorted(out_dir.glob("posterior_draws*.csv")):
            if not fp.is_file() or fp.is_symlink():
                continue
            nl = fp.name.lower()
            if "fold" in nl:
                continue
            if not allow_holdout and _HOLDOUT_DATA_FILE_RE.search(fp.name):
                continue
            if len(draw_csvs) >= 6:
                break
            stem = fp.stem.removeprefix("posterior_draws").lstrip("_") or "H1"
            if not allow_holdout and _is_holdout_hyp_key(stem):
                continue
            if _canon_hyp_key(stem) in seen_canon:
                continue
            sample = _load_draws_csv_sample(fp, allow_holdout=allow_holdout)
            if sample is not None:
                draw_csvs[stem] = sample

    cal_hyps = cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {}
    cal_conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else {}
    cal_ident = cal.get("identifiability") if isinstance(cal.get("identifiability"), dict) else {}
    cal_fp = cal.get("fitted_parameters") if isinstance(cal.get("fitted_parameters"), dict) else {}
    pds_p = _confine_regular_file(out_dir, "posterior_draws_summary.json") if out_dir.is_dir() else None
    pds = _safe_json(pds_p) if pds_p is not None else {}

    # Collect unique canonical hypothesis keys (preventing H1/hyp_1 duplication and filtering holdout keys)
    hyp_keys: list[str] = []
    seen_fallback_canon: set[str] = set(seen_canon)
    pds_hyps = {k: v for k, v in pds.items() if isinstance(v, dict) and ("names" in v or "posterior_median" in v)}
    for src_d in (cal_hyps, cal_fp, pds_hyps, draw_csvs):
        for k in src_d:
            ks = str(k).strip()
            if not ks or (not allow_holdout and _is_holdout_hyp_key(ks)):
                continue
            ck = _canon_hyp_key(ks)
            if ck not in seen_fallback_canon:
                seen_fallback_canon.add(ck)
                hyp_keys.append(ks)
    if not hyp_keys and not hyps and isinstance(cal_ident.get("parameters"), dict):
        id_h = str(cal_ident.get("hypothesis") or "H1").strip()
        if allow_holdout or not _is_holdout_hyp_key(id_h):
            hyp_keys.append(id_h)

    ident_primary_h = str(cal_ident.get("hypothesis") or "")
    ident_by_h = cal_ident.get("by_hypothesis") if isinstance(cal_ident.get("by_hypothesis"), dict) else {}
    total_hyps_est = len(hyps) + len(hyp_keys)

    for hk in hyp_keys:
        raw_hm = _match_key_ci(cal_hyps, hk)
        h_meta: dict[str, Any] = raw_hm if isinstance(raw_hm, dict) else {}
        raw_cm = _match_key_ci(cal_conv, hk)
        c_meta: dict[str, Any] = raw_cm if isinstance(raw_cm, dict) else {}
        raw_fm = _match_key_ci(cal_fp, hk)
        fp_meta: dict[str, Any] = raw_fm if isinstance(raw_fm, dict) else {}
        raw_pm = _match_key_ci(pds, hk) if isinstance(pds, dict) else None
        pds_meta: dict[str, Any] | None = raw_pm if isinstance(raw_pm, dict) else None
        raw_dd = _match_key_ci(draw_csvs, hk)
        draws_d: dict[str, Any] | None = raw_dd if isinstance(raw_dd, dict) else None
        if draws_d is None and len(draw_csvs) == 1 and total_hyps_est == 1:
            draws_d = next(iter(draw_csvs.values()))

        # Resolve identifiability parameter map for this hypothesis
        ident_params: dict[str, Any] = {}
        sub_id = _match_key_ci(ident_by_h, hk)
        if isinstance(sub_id, dict) and isinstance(sub_id.get("parameters"), dict):
            ident_params = sub_id["parameters"]
        elif (
            (allow_holdout or not _is_holdout_hyp_key(ident_primary_h))
            and (
                not ident_primary_h
                or _canon_hyp_key(ident_primary_h) == _canon_hyp_key(hk)
                or total_hyps_est == 1
            )
            and isinstance(cal_ident.get("parameters"), dict)
        ):
            ident_params = cal_ident["parameters"]

        rhat_map = (h_meta.get("rhat_by_param") if isinstance(h_meta.get("rhat_by_param"), dict) else None) or (
            c_meta.get("rhat_by_param") if isinstance(c_meta.get("rhat_by_param"), dict) else {}
        )
        ess_map = (h_meta.get("ess_by_param") if isinstance(h_meta.get("ess_by_param"), dict) else None) or (
            c_meta.get("ess_by_param") if isinstance(c_meta.get("ess_by_param"), dict) else {}
        )
        tess_map = h_meta.get("tail_ess_by_param") if isinstance(h_meta.get("tail_ess_by_param"), dict) else {}
        mcse_map = h_meta.get("mcse_by_param") if isinstance(h_meta.get("mcse_by_param"), dict) else {}

        merged_params: dict[str, dict[str, Any]] = {}
        for pn, pm in ident_params.items():
            if isinstance(pm, dict):
                merged_params[str(pn)] = dict(pm)

        # Supplement from fitted_parameters
        for pn, pv in fp_meta.items():
            ent = merged_params.setdefault(str(pn), {})
            if isinstance(pv, dict):
                for k_src, k_dst in (("median", "post_median"), ("mean", "post_mean"), ("sd", "post_sd"), ("q025", "post_q025"), ("q975", "post_q975"), ("ci_low", "post_q025"), ("ci_high", "post_q975")):
                    if ent.get(k_dst) is None and pv.get(k_src) is not None:
                        ent[k_dst] = pv[k_src]
            else:
                v = _to_float(pv)
                if v is not None and ent.get("post_median") is None:
                    ent["post_median"] = v

        # Supplement from posterior_draws_summary.json
        if isinstance(pds_meta, dict):
            p_meds = pds_meta.get("posterior_median") if isinstance(pds_meta.get("posterior_median"), dict) else {}
            p_q025 = pds_meta.get("q025") if isinstance(pds_meta.get("q025"), dict) else {}
            p_q975 = pds_meta.get("q975") if isinstance(pds_meta.get("q975"), dict) else {}
            p_names = pds_meta.get("names") if isinstance(pds_meta.get("names"), list) else list(p_meds.keys())
            for pn in p_names:
                ent = merged_params.setdefault(str(pn), {})
                if ent.get("post_median") is None and pn in p_meds:
                    ent["post_median"] = p_meds[pn]
                if ent.get("post_q025") is None and pn in p_q025:
                    ent["post_q025"] = p_q025[pn]
                if ent.get("post_q975") is None and pn in p_q975:
                    ent["post_q975"] = p_q975[pn]

        # Supplement quantiles directly from posterior_draws*.csv (using weighted stats when CSV has weights!)
        if isinstance(draws_d, dict):
            col_stats = draws_d.get("column_stats") if isinstance(draws_d.get("column_stats"), dict) else {}
            for pn, st in col_stats.items():
                if not isinstance(st, dict):
                    continue
                ent = merged_params.setdefault(str(pn), {})
                for k_s in ("post_median", "post_mean", "post_sd", "post_q25", "post_q75"):
                    if ent.get(k_s) is None and st.get(k_s) is not None:
                        ent[k_s] = st[k_s]
                if ent.get("post_q025") is None and not ent.get("post_95ci"):
                    ent["post_q025"] = st.get("post_q025")
                    ent["post_q975"] = st.get("post_q975")

        # Attach per-param diagnostics where recorded
        for pn, ent in merged_params.items():
            if ent.get("rhat") is None and pn in rhat_map:
                ent["rhat"] = rhat_map[pn]
            if ent.get("ess") is None and pn in ess_map:
                ent["ess"] = ess_map[pn]
            if ent.get("tail_ess") is None and pn in tess_map:
                ent["tail_ess"] = tess_map[pn]
            if ent.get("mcse") is None and pn in mcse_map:
                ent["mcse"] = mcse_map[pn]

        is_degen = bool(h_meta.get("degenerate") or c_meta.get("degenerate"))
        if not merged_params and not draws_d and not is_degen:
            continue

        src_tags = ["calibration.json"]
        if draws_d is not None:
            src_tags.append(str(draws_d.get("source_file") or "posterior_draws.csv"))
        rm_raw = _first_not_none(h_meta.get("rhat_max"), c_meta.get("rhat_max"), cal.get("rhat_max") if total_hyps_est == 1 else None)
        rm_val, rm_inf = _parse_rhat(rm_raw, bool(h_meta.get("rhat_max_inf") or c_meta.get("rhat_max_inf")))
        raw_ca = h_meta.get("chain_loglik_agreement")
        ca_list = [c for c in raw_ca if isinstance(c, dict)] if isinstance(raw_ca, list) else []
        hyps[hk] = _finalize_hyp(
            hk,
            source=" + ".join(src_tags),
            sampler=str((cal.get("sampler") or {}).get("method") if isinstance(cal.get("sampler"), dict) else (cal.get("sampler") or "")),
            ess=_to_float(_first_not_none(h_meta.get("ess"), c_meta.get("ess"), cal.get("ess") if total_hyps_est == 1 else None)),
            rhat_max=rm_val,
            rhat_max_inf=rm_inf,
            pareto_k=_to_float(_first_not_none(h_meta.get("pareto_k"), cal.get("pareto_k") if total_hyps_est == 1 else None)),
            stacking_weight=_to_float(_first_not_none(h_meta.get("stacking_weight"), _match_key_ci(ens_w, hk))),
            degenerate=is_degen,
            stopped_reason=str(h_meta.get("stopped_reason") or c_meta.get("stopped_reason") or ""),
            params_map=merged_params,
            chain_agree=ca_list,
            draws=draws_d,
        )

    tot_flags = sum(
        (
            h["flags_summary"]["n_bad_rhat"]
            + h["flags_summary"]["n_low_ess"]
            + h["flags_summary"]["n_low_tail_ess"]
            + h["flags_summary"]["n_boundary"]
            + h["flags_summary"]["n_flagged_chains"]
            + (1 if h.get("degenerate") else 0)
        )
        for h in hyps.values()
    )
    return {
        "present": bool(hyps),
        "hypothesis_order": list(hyps.keys()),
        "hypotheses": hyps,
        "total_flags": tot_flags,
    }


def _extract_model_sources(app_dir: Path, *, allow_holdout: bool) -> dict[str, Any]:
    """Read-only, confined, secret-scrubbed model & contract source files for the Model Source tab."""
    max_files = 14
    max_bytes = 20 * 1024
    files_out: list[dict[str, Any]] = []
    excluded_sealed = 0

    def _add_file(rel: str, kind: str) -> None:
        if len(files_out) >= max_files:
            return
        fp = _confine_regular_file(app_dir, rel)
        if fp is None:
            return
        if _is_secret_filename(fp.name.lower()):
            return
        try:
            raw_chunk, total_size, truncated = _read_bounded_bytes(fp, max_bytes)
        except OSError:
            return
        text = _mask_secrets(raw_chunk.decode("utf-8", errors="replace"))
        files_out.append({
            "path": rel,
            "kind": kind,
            "size_kb": round(total_size / 1024.0, 1),
            "n_lines": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
            "truncated": truncated,
            "content": text,
        })

    yaml_rels = ["decision_contract.yaml", "intervention_contract.yaml"]
    if allow_holdout:
        yaml_rels.extend(["output/model_spec.yaml", "model_spec.yaml"])
    else:
        for ms_rel in ("output/model_spec.yaml", "model_spec.yaml"):
            if _confine_regular_file(app_dir, ms_rel) is not None:
                excluded_sealed += 1
    for rel in yaml_rels:
        if any(f["path"] == rel for f in files_out):
            continue
        _add_file(rel, "yaml")

    model_dir = app_dir / "model"
    if _is_confined_dir(app_dir, model_dir):
        for p in sorted(model_dir.rglob("*.py")):
            if len(files_out) >= max_files:
                break
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(app_dir).as_posix()
            rel_parts_low = [pt.lower() for pt in p.relative_to(model_dir).parts]
            if "__pycache__" in rel or "_bak" in rel or not _is_confined_dir(model_dir, p.parent):
                continue
            if any(_is_secret_filename(pt) for pt in rel_parts_low):
                continue
            if not allow_holdout and _SEALED_EXCLUDED_MODEL_SCRIPT_RE.search(rel):
                excluded_sealed += 1
                continue
            _add_file(rel, "py")

    return {
        "present": bool(files_out),
        "files": files_out,
        "excluded_while_sealed": excluded_sealed,
    }


def _extract_policy_quantities(app_dir: Path, *, allow_holdout: bool) -> dict[str, Any]:
    """Extract unlocked policy answer, scenario comparisons, PSA summary & publication brief.

    Strictly withheld whenever the holdout seal is active (`not allow_holdout`).
    """
    if not allow_holdout:
        return {"present": False, "redacted_while_sealed": True}

    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {"present": False, "redacted_while_sealed": False}

    # 1. answer.json
    answer_summary: dict[str, Any] = {}
    ans_p = _confine_regular_file(out_dir, "answer.json")
    if ans_p is not None:
        ans = _safe_json(ans_p)
        if ans:
            scalars: dict[str, Any] = {}
            for k, v in ans.items():
                if k in ("recommended_strategy", "recommended_strategy_description", "decision_readiness", "headline_recommendation", "executive_summary", "status", "verdict"):
                    if isinstance(v, (str, int, float, bool)):
                        answer_summary[k] = _mask_secrets(str(v))[:400] if isinstance(v, str) else v
                elif isinstance(v, (int, float, bool)):
                    scalars[str(k)] = _clean_metric_scalar(v)
            answer_summary["scalars"] = scalars
            sw = ans.get("stacking_weights")
            if isinstance(sw, dict):
                answer_summary["stacking_weights"] = {str(k): _to_float(v) for k, v in sw.items()}
            cavs = ans.get("caveats") or ans.get("limitations") or ans.get("key_uncertainties")
            if isinstance(cavs, list):
                answer_summary["caveats"] = [_mask_secrets(str(x))[:220] for x in cavs[:8]]

    # 2. scenarios.csv
    scenarios_block: dict[str, Any] = {"rows": [], "metrics": [], "perspectives": [], "scenarios": []}
    sc_p = _confine_regular_file(out_dir, "scenarios.csv")
    if sc_p is not None:
        try:
            with sc_p.open(encoding="utf-8", errors="replace") as fh:
                rd = csv.DictReader(fh)
                rows_sc: list[dict[str, Any]] = []
                seen_m: list[str] = []
                seen_p: list[str] = []
                seen_s: list[str] = []
                for idx_r, r in enumerate(rd):
                    if idx_r >= 400:
                        break
                    sc = str(r.get("scenario") or r.get("strategy") or "").strip()
                    met = str(r.get("metric") or r.get("outcome") or "").strip()
                    pers = str(r.get("perspective") or "all").strip()
                    pt = _to_float(_first_not_none(r.get("point"), r.get("value"), r.get("median"), r.get("mean")))
                    lo = _to_float(_first_not_none(r.get("ci_low"), r.get("q025"), r.get("lower")))
                    hi = _to_float(_first_not_none(r.get("ci_high"), r.get("q975"), r.get("upper")))
                    if not sc or not met or pt is None:
                        continue
                    if met not in seen_m:
                        seen_m.append(met)
                    if pers not in seen_p:
                        seen_p.append(pers)
                    if sc not in seen_s:
                        seen_s.append(sc)
                    rows_sc.append({
                        "scenario": sc,
                        "metric": met,
                        "perspective": pers,
                        "point": _round_sig(pt, 6),
                        "ci_low": _round_sig(lo, 6),
                        "ci_high": _round_sig(hi, 6),
                        "horizon": str(r.get("horizon") or "").strip(),
                        "units": str(r.get("units") or "").strip(),
                    })
                scenarios_block = {"rows": rows_sc, "metrics": seen_m, "perspectives": seen_p, "scenarios": seen_s}
        except (OSError, csv.Error):
            pass

    # 3. sensitivity.json
    sens_summary: dict[str, Any] = {}
    sens_p = _confine_regular_file(out_dir, "sensitivity.json")
    if sens_p is not None:
        sens = _safe_json(sens_p)
        if sens:
            if isinstance(sens.get("psa_design"), dict):
                sens_summary["psa_design"] = {
                    str(k): _clean_metric_scalar(v)
                    for k, v in list(sens["psa_design"].items())[:12]
                    if _clean_metric_scalar(v) is not None
                }
            for k in ("evpi", "n_psa_draws", "n_draws", "willingness_to_pay", "wtp_threshold", "dominant_strategy", "optimal_strategy"):
                if k in sens and _clean_metric_scalar(sens[k]) is not None:
                    sens_summary[k] = _clean_metric_scalar(sens[k])
            if isinstance(sens.get("strategies"), dict):
                sens_summary["n_strategies"] = len(sens["strategies"])
            elif isinstance(sens.get("strategies"), list):
                sens_summary["n_strategies"] = len(sens["strategies"])

    # 4. publication_brief.md
    brief_md = ""
    brief_trunc = False
    br_p = _confine_regular_file(out_dir, "publication_brief.md")
    if br_p is not None:
        try:
            raw_b, _, brief_trunc = _read_bounded_bytes(br_p, 24 * 1024)
            brief_md = _mask_secrets(raw_b.decode("utf-8", errors="replace"))
        except OSError:
            pass

    present = bool(answer_summary or scenarios_block["rows"] or sens_summary or brief_md)
    return {
        "present": present,
        "redacted_while_sealed": False,
        "answer": answer_summary,
        "scenarios": scenarios_block,
        "sensitivity": sens_summary,
        "brief_md": brief_md,
        "brief_truncated": brief_trunc,
    }


def _build_generic_data_audit(app_dir: Path, cal: dict[str, Any], fit_summary: list[dict[str, Any]], benchmarks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Domain-agnostic inventory of collected manifest files alongside observed fitted-stream & benchmark counts."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    files = [f for f in (man.get("files") or man.get("datasets") or []) if isinstance(f, dict)]
    if not files:
        return [], 0

    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in files:
        fn = str(f.get("filename") or "").lower()
        src = str(f.get("source") or "").lower()
        desc = str(f.get("description") or "").lower()
        if fn.endswith(".csv"):
            if any(k in fn + " " + desc for k in ("sero", "age", "subgroup", "survey")):
                by_kind["Subgroup / serology / survey CSVs"].append(f)
            elif any(k in fn + " " + desc for k in ("subnational", "admin1", "adm1", "adm2", "province", "district", "region")):
                by_kind["Subnational tabular CSVs"].append(f)
            elif any(k in fn + " " + desc for k in ("weekly", "monthly", "snapshot", "this_week")):
                by_kind["Sub-annual / weekly / monthly CSVs"].append(f)
            else:
                by_kind["Surveillance, coverage & auxiliary CSVs"].append(f)
        elif fn.endswith(".pdf"):
            if any(k in fn + " " + src + " " + desc for k in ("budget", "price", "cost", "expenditure", "investment")):
                by_kind["Economic / budget / price PDFs"].append(f)
            else:
                by_kind["Institutional / advisory / bulletin PDFs"].append(f)
        elif fn.endswith(".xml"):
            by_kind["Scholarly full-text XML articles"].append(f)
        else:
            by_kind["API JSON & extracted text archives"].append(f)

    n_train_streams = sum(1 for r in fit_summary if r["split"].startswith("train"))
    n_non_agg_strata = len({r["stratum"] for r in fit_summary if r["split"].startswith("train") and r["stratum"].lower() not in ("all", "national", "total")})
    n_bm = sum(1 for b in benchmarks if b.get("role") not in ("pivotal_target", "stage1_anchor"))

    audit: list[dict[str, Any]] = []
    for cat in (
        "Subnational tabular CSVs",
        "Sub-annual / weekly / monthly CSVs",
        "Subgroup / serology / survey CSVs",
        "Surveillance, coverage & auxiliary CSVs",
        "Institutional / advisory / bulletin PDFs",
        "Scholarly full-text XML articles",
        "Economic / budget / price PDFs",
        "API JSON & extracted text archives",
    ):
        lst = by_kind.get(cat, [])
        sample = ", ".join(str(x.get("filename") or "") for x in lst[:3])
        if cat == "Institutional / advisory / bulletin PDFs" and not lst:
            status, note = "NONE_COLLECTED", "0 institutional/advisory/bulletin PDFs recorded in manifest."
        elif cat == "Subnational tabular CSVs":
            status = "COLLECTED" if lst else "NONE_COLLECTED"
            note = f"{len(lst)} file(s) collected; {n_non_agg_strata} non-aggregate strata in calibration_fit*.csv (verify explicit stream mapping). Sample: {sample}" if lst else "0 subnational CSVs in manifest."
        elif cat == "Subgroup / serology / survey CSVs":
            status = "COLLECTED" if lst else "NONE_COLLECTED"
            note = f"{len(lst)} file(s) collected; {n_bm} benchmark replays logged (verify likelihood vs benchmark role). Sample: {sample}" if lst else "0 subgroup/serology CSVs in manifest."
        elif not lst:
            continue
        else:
            status = "COLLECTED"
            extra = f" ({n_train_streams} train streams in calibration_fit*.csv)" if cat.startswith("Surveillance") else ""
            note = f"Sample: {sample}" + (f" (+{len(lst) - 3} more)" if len(lst) > 3 else "") + extra
        audit.append({"category": cat, "n_files": len(lst), "status": status, "detail": note})
    return audit, len(files)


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


def _summarize_verify_report(raw: dict[str, Any], *, allow_holdout: bool) -> dict[str, Any]:
    """Build a compact, holdout-seal-safe summary of a verifier report JSON."""
    if not raw:
        return {
            "present": False,
            "ok": None,
            "stage": "",
            "hard_codes": [],
            "hard_failures": [],
            "warnings": [],
            "n_hard_failures_total": 0,
            "n_warnings_total": 0,
            "withheld_while_sealed": 0,
            "key_metrics": {},
        }
    metrics_raw = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    safe_keys = (
        "train_wape",
        "rolling_origin_wape",
        "rolling_origin_host_persistence_wape",
        "posterior_ess",
        "posterior_pareto_k",
        "max_rolling_fold_rhat",
        "deep_ess_status",
        "solver_conservation_ok",
        "step_halving_recomputed_max_rel_diff",
        "dt_halving_max_rel_diff",
        "burnin_stationarity_max_rel_drift",
        "burnin_dt_matches_prod_dt",
        "physical_ordering_constraints_declared",
        "synthetic_recovery_min_ess",
        "train_max_abs_lag1_autocorr",
    )
    holdout_keys = (
        "holdout_wape",
        "holdout_ci_coverage",
        "holdout_r2",
        "holdout_host_persistence_wape",
        "holdout_program_conditioned_present",
    )
    key_metrics: dict[str, Any] = {}
    for k in safe_keys:
        if k in metrics_raw:
            v = metrics_raw.get(k)
            if isinstance(v, (bool, str, int, float)) or v is None:
                cv = _clean_metric_scalar(v)
                if not allow_holdout and isinstance(cv, str) and _contains_holdout_disclosure(cv):
                    continue
                key_metrics[k] = cv
    if allow_holdout:
        for k in holdout_keys:
            if k in metrics_raw:
                v = metrics_raw.get(k)
                if isinstance(v, (bool, str, int, float)) or v is None:
                    key_metrics[k] = _clean_metric_scalar(v)

    raw_hfs = [str(x) for x in _as_list(raw.get("hard_failures")) if x is not None]
    raw_warns = [str(x) for x in _as_list(raw.get("warnings")) if x is not None]
    raw_codes = [str(x) for x in _as_list(raw.get("hard_codes")) if x is not None]

    withheld = 0
    if allow_holdout:
        hfs = [_mask_secrets(x)[:400] for x in raw_hfs]
        warns = [_mask_secrets(x)[:360] for x in raw_warns]
        hcodes = raw_codes
    else:
        hfs = []
        for x in raw_hfs:
            if _contains_holdout_disclosure(x):
                withheld += 1
                hfs.append("[withheld while holdout seal active]")
            else:
                hfs.append(_mask_secrets(x)[:400])
        warns = []
        for x in raw_warns:
            if _contains_holdout_disclosure(x):
                withheld += 1
            else:
                warns.append(_mask_secrets(x)[:360])
        hcodes = [c for c in raw_codes if not _contains_holdout_disclosure(c)]

    return {
        "present": True,
        "ok": raw.get("ok") if isinstance(raw.get("ok"), bool) else None,
        "stage": str(raw.get("stage") or ""),
        "hard_codes": hcodes[:30],
        "hard_failures": hfs[:30],
        "warnings": warns[:30],
        "n_hard_failures_total": len(raw_hfs),
        "n_warnings_total": len(warns),
        "withheld_while_sealed": withheld,
        "key_metrics": key_metrics,
    }


def _parse_log_tail_activity(log_path: Path, *, max_events: int = 25, allow_holdout: bool = True) -> dict[str, Any]:
    """Extract latest heartbeat and last `max_events` non-heartbeat human-readable events from a stage log tail."""
    try:
        mt = log_path.stat().st_mtime
    except OSError:
        mt = 0.0
    now = time.time()
    log_age_s = round(max(0.0, now - mt), 1) if mt > 0 else None
    tail, cap_hit = _read_log_tail_info(log_path, max_bytes=131072)
    events: list[dict[str, str]] = []
    heartbeat: dict[str, Any] | None = None
    last_was_heartbeat = False

    def _push(kind: str, text: str) -> None:
        raw_one = " ".join(str(text or "").split())
        if not raw_one:
            return
        if not allow_holdout and _contains_holdout_disclosure(raw_one):
            return
        cleaned = _mask_secrets(raw_one)[:280]
        if cleaned:
            events.append({"kind": kind, "text": cleaned})

    for raw_ln in tail.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("{"):
            if not ln.endswith("}"):
                # Discard truncated/incomplete JSON lines so partial user/tool_result records never leak
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            ev_type = str(obj.get("type") or "")
            if ev_type == "tool_progress":
                el = _to_float(obj.get("elapsed_time_seconds"))
                heartbeat = {
                    "tool_name": str(obj.get("tool_name") or "tool"),
                    "elapsed_s": round(el, 1) if el is not None else None,
                    "age_s": log_age_s,
                    "stale": bool(log_age_s is not None and log_age_s > 180.0),
                }
                last_was_heartbeat = True
                continue
            last_was_heartbeat = False
            if ev_type == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                for blk in _as_list(msg.get("content")):
                    if not isinstance(blk, dict):
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "tool_use":
                        tname = str(blk.get("name") or "tool")
                        tinp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                        arg_preview = str(
                            tinp.get("command")
                            or tinp.get("file_path")
                            or tinp.get("path")
                            or tinp.get("pattern")
                            or tinp.get("description")
                            or ""
                        )
                        _push("TOOL", f"{tname}: {arg_preview}" if arg_preview else tname)
                    elif btype == "text":
                        txt = str(blk.get("text") or "").strip()
                        if txt:
                            _push("MSG", txt)
                continue
            if ev_type == "result":
                sub = str(obj.get("subtype") or "done")
                dur = _to_float(obj.get("duration_ms"))
                cost = _to_float(obj.get("total_cost_usd"))
                parts = [f"stage result: {sub}"]
                if obj.get("is_error"):
                    parts.append("ERROR")
                if dur is not None:
                    parts.append(f"{dur / 1000.0:.1f}s")
                if cost is not None:
                    parts.append(f"${cost:.2f}")
                _push("RESULT", " · ".join(parts))
                continue
            if ev_type in ("item.started", "item.completed"):
                item = obj.get("item") if isinstance(obj.get("item"), dict) else {}
                itype = str(item.get("type") or "")
                tag = "CMD" if ev_type == "item.started" else "DONE"
                if itype == "command_execution":
                    cmd_txt = str(item.get("command") or "")
                    ec = item.get("exit_code")
                    suffix = f" [rc={ec}]" if (ev_type == "item.completed" and ec is not None) else ""
                    masked_cmd = _mask_secrets(" ".join(cmd_txt.split()))
                    _push(tag, f"{masked_cmd[:240]}{suffix}")
                elif itype == "agent_message" and ev_type == "item.completed":
                    _push("MSG", str(item.get("text") or ""))
                elif itype == "file_change" and ev_type == "item.completed":
                    ch = [str(c.get("path") or "") for c in _as_list(item.get("changes")) if isinstance(c, dict)]
                    _push("EDIT", ", ".join(ch[:6]) or "file_change")
                continue
            if ev_type == "turn.completed":
                usg = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                _push("RESULT", f"turn completed (in={usg.get('input_tokens', 0)}, out={usg.get('output_tokens', 0)})")
                continue
            if ev_type == "system":
                sub = str(obj.get("subtype") or "")
                if sub:
                    _push("SYS", f"system:{sub}")
                continue
            continue
        last_was_heartbeat = False
        if "[calib:" in ln:
            _push("CALIB", ln)
        elif ln.startswith("[v3]") or "TIMEOUT" in ln or "ERROR" in ln or "Traceback" in ln:
            _push("WARN", ln)
        else:
            _push("LOG", ln)

    if heartbeat is not None:
        heartbeat["active"] = bool(last_was_heartbeat and not heartbeat.get("stale"))
    return {
        "active_log": log_path.name,
        "log_stage": _stage_name_from_log(log_path),
        "log_age_s": log_age_s,
        "heartbeat": heartbeat,
        "tail_truncated": bool(cap_hit),
        "recent_events": events[-max_events:],
    }


_PRE_POLICY_CRITIC_SOURCES = frozenset({
    "pre_policy_visual",
    "pre_policy_mechanistic",
    "pre_policy_mech",
    "calibration_verifier",
    "pivotal_target",
    "pivotal_targets",
    "stage2a5_finding_recheck",
    "stage2a5_pivotal_backtrack_recheck",
})


def _canonical_critic_source(src: str) -> str:
    low = str(src or "").strip().lower()
    if low in ("pre_policy_mech", "mech", "mechanistic"):
        return "pre_policy_mechanistic"
    if low in ("visual",):
        return "pre_policy_visual"
    return low or "critic"


def _is_pre_policy_finding_source(src: str) -> bool:
    low = _canonical_critic_source(src)
    if low in _PRE_POLICY_CRITIC_SOURCES:
        return True
    return low.startswith(("pre_policy_", "pivotal_target", "stage2a", "calibration_"))


def _extract_live_debug(
    app_dir: Path,
    log_dir: Path | None,
    *,
    allow_holdout: bool,
) -> dict[str, Any]:
    """Extract holdout-seal-safe live progress, verifier gates, pivotal checks, critic findings & decision trace."""
    out_ok = (app_dir / "output").is_dir() and not (app_dir / "output").is_symlink()
    log_ok = log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink()

    # 1. Policy gate artifact (pre-holdout decision)
    pg_raw = _safe_json(app_dir / "output" / "policy_gate.json") if out_ok else {}
    policy_gate: dict[str, Any]
    if pg_raw:
        pg_reason = _mask_secrets(str(pg_raw.get("policy_gate_reason") or ""))[:180]
        if not allow_holdout and _contains_holdout_disclosure(pg_reason):
            pg_reason = "[withheld while holdout seal active]"
        pg_codes = [str(c) for c in _as_list(pg_raw.get("hard_codes")) if c is not None and (allow_holdout or not _contains_holdout_disclosure(str(c)))][:20]
        pg_cavs = [_mask_secrets(str(c))[:180] for c in _as_list(pg_raw.get("soft_caveats")) if c is not None and (allow_holdout or not _contains_holdout_disclosure(str(c)))][:20]
        policy_gate = {
            "present": True,
            "policy_admitted": pg_raw.get("policy_admitted"),
            "ready_for_policy_runs": pg_raw.get("ready_for_policy_runs"),
            "policy_gate_reason": pg_reason,
            "study_admission": str(pg_raw.get("study_admission") or ""),
            "hard_codes": pg_codes,
            "soft_caveats": pg_cavs,
        }
    else:
        policy_gate = {"present": False}

    # 2. Verifier reports (cal is pre-holdout; full is post-holdout and redacted while sealed)
    vcal_raw = _safe_json(app_dir / "v3_verify_cal_report.json")
    if not vcal_raw and log_ok and log_dir is not None:
        vcal_raw = _safe_json(log_dir / "v3_verify_cal_report.json")
    verify_cal = _summarize_verify_report(vcal_raw, allow_holdout=allow_holdout)

    vfull_candidates = [app_dir / "v3_verify_report.json"]
    if out_ok:
        vfull_candidates.append(app_dir / "output" / "verifier_report.json")
    if log_ok and log_dir is not None:
        vfull_candidates.append(log_dir / "v3_verify_report.json")
    vfull_exists = any(p.is_file() and not p.is_symlink() and not p.parent.is_symlink() for p in vfull_candidates)
    if allow_holdout:
        vfull_raw: dict[str, Any] = {}
        for p in vfull_candidates:
            vfull_raw = _safe_json(p)
            if vfull_raw:
                break
        verify_full = _summarize_verify_report(vfull_raw, allow_holdout=True)
    else:
        verify_full = {
            "present": False,
            "redacted_while_sealed": bool(vfull_exists),
            "ok": None,
            "stage": "",
            "hard_codes": [],
            "hard_failures": [],
            "warnings": [],
            "n_hard_failures_total": 0,
            "n_warnings_total": 0,
            "withheld_while_sealed": 0,
            "key_metrics": {},
        }

    # 3. Pivotal target checks (authoritative verifier results FIRST, then agent-written checks fill missing detail)
    piv_by_id: dict[str, dict[str, Any]] = {}
    vcal_piv = ((vcal_raw.get("metrics") or {}).get("pivotal_target_results") if isinstance(vcal_raw.get("metrics"), dict) else None)
    vcal_piv_list: list[Any] = []
    if isinstance(vcal_piv, list):
        vcal_piv_list = vcal_piv
    elif isinstance(vcal_piv, dict):
        vcal_piv_list = [{"target_id": k, **v} for k, v in vcal_piv.items() if isinstance(v, dict)]

    piv_file = _safe_json_any(app_dir / "output" / "pivotal_target_checks.json") if out_ok else None
    piv_list: list[Any] = []
    if isinstance(piv_file, list):
        piv_list = piv_file
    elif isinstance(piv_file, dict):
        for k in ("targets", "checks", "results", "pivotal_targets"):
            if isinstance(piv_file.get(k), list):
                piv_list = piv_file[k]
                break
        else:
            piv_list = [{"target_id": k, **v} for k, v in piv_file.items() if isinstance(v, dict)]

    for is_authoritative, src_item in [(True, x) for x in vcal_piv_list] + [(False, x) for x in piv_list]:
        if not isinstance(src_item, dict):
            continue
        tid = str(src_item.get("target_id") or src_item.get("id") or src_item.get("name") or "").strip()
        if not tid:
            continue
        if not allow_holdout:
            fit_ref = str(src_item.get("fit_row_ref") or "")
            sp_tag = str(src_item.get("split") or "")
            if _HOLDOUT_KEY_RE.search(tid) or _contains_holdout_disclosure(tid) or _contains_holdout_disclosure(fit_ref) or (sp_tag and _is_holdout_fit_split(sp_tag)):
                continue
        cur = piv_by_id.setdefault(tid, {"target_id": tid})
        if cur.get("observed") is None:
            cur["observed"] = _to_float(_first_not_none(src_item.get("observed_anchor"), src_item.get("observed"), src_item.get("target_value")))
        if cur.get("modeled") is None:
            cur["modeled"] = _to_float(_first_not_none(src_item.get("modeled_point"), src_item.get("modeled"), src_item.get("modeled_value")))
        if cur.get("ci_low") is None:
            cur["ci_low"] = _to_float(src_item.get("ci_low"))
        if cur.get("ci_high") is None:
            cur["ci_high"] = _to_float(src_item.get("ci_high"))
        if cur.get("abs_error") is None:
            cur["abs_error"] = _to_float(src_item.get("abs_error"))
        if cur.get("max_abs_error") is None:
            cur["max_abs_error"] = _to_float(_first_not_none(src_item.get("max_abs_error"), src_item.get("tolerance"), src_item.get("tol")))
        p_val = _first_not_none(src_item.get("passed"), src_item.get("within_tolerance"), src_item.get("ok"))
        if isinstance(p_val, bool) and (is_authoritative or cur.get("passed") is None):
            cur["passed"] = p_val
        ci_cov = _first_not_none(src_item.get("ci_covers_anchor"), src_item.get("ci_covers"))
        if isinstance(ci_cov, bool) and (is_authoritative or cur.get("ci_covers_anchor") is None):
            cur["ci_covers_anchor"] = ci_cov
        if not cur.get("units") and src_item.get("units"):
            cur["units"] = _mask_secrets(str(src_item.get("units")))[:100]
        claims_raw = _as_list(src_item.get("affected_claims")) or _as_list(src_item.get("claims"))
        if claims_raw and not cur.get("claims"):
            cur["claims"] = [str(c) for c in claims_raw if c][:10]
    pivotal_targets: list[dict[str, Any]] = []
    for item in piv_by_id.values():
        if item.get("abs_error") is None and item.get("observed") is not None and item.get("modeled") is not None:
            item["abs_error"] = round(abs(item["modeled"] - item["observed"]), 4)
        if item.get("passed") is None and item.get("abs_error") is not None and item.get("max_abs_error") is not None:
            item["passed"] = bool(item["abs_error"] <= item["max_abs_error"] + 1e-12)
        item.setdefault("claims", [])
        item.setdefault("units", "")
        pivotal_targets.append(item)
    pivotal_targets.sort(key=lambda r: (0 if r.get("passed") is False else (1 if r.get("passed") is None else 2), r["target_id"]))

    # 4. Critic HIGH findings & claim review summary (strictly pre-policy only while sealed)
    critic_findings: list[dict[str, Any]] = []
    seen_crit_ids: set[tuple[str, str]] = set()
    seen_crit_text: set[tuple[str, str]] = set()

    def _add_critic_obj(source: str, obj: dict[str, Any]) -> None:
        if not isinstance(obj, dict):
            return
        canon_src = _canonical_critic_source(source)
        if not allow_holdout and not _is_pre_policy_finding_source(canon_src):
            return
        verdict = str(obj.get("verdict") or "")
        for iss in _as_list(obj.get("critical_issues")):
            if not isinstance(iss, dict):
                continue
            sev = str(iss.get("severity") or "HIGH").upper()
            if sev not in ("HIGH", "CRITICAL"):
                continue
            cid = str(iss.get("id") or iss.get("review_id") or "").strip()
            summary_txt = str(
                iss.get("claim")
                or iss.get("issue")
                or iss.get("description")
                or iss.get("summary")
                or iss.get("finding")
                or ""
            ).strip()
            if not summary_txt and isinstance(iss.get("claim_links"), dict):
                summary_txt = "; ".join(f"{k}: {v}" for k, v in list(iss["claim_links"].items())[:2])
            if not summary_txt:
                summary_txt = str(obj.get("summary") or "")
            if not allow_holdout and _contains_holdout_disclosure(summary_txt):
                continue
            norm_txt = " ".join(summary_txt.lower().split())[:100]
            id_sig = (canon_src, cid.lower()) if cid else None
            txt_sig = (canon_src, norm_txt) if norm_txt else None
            if (id_sig and id_sig in seen_crit_ids) or (txt_sig and txt_sig in seen_crit_text):
                continue
            if id_sig:
                seen_crit_ids.add(id_sig)
            if txt_sig:
                seen_crit_text.add(txt_sig)
            critic_findings.append({
                "source": canon_src,
                "verdict": verdict,
                "id": cid,
                "severity": sev,
                "axis": str(iss.get("axis") or ""),
                "decision_impact": str(iss.get("decision_impact") or ""),
                "root_cause": str(iss.get("root_cause") or ""),
                "affected_claims": [str(c) for c in _as_list(iss.get("affected_claims")) if c][:8],
                "summary": _mask_secrets(summary_txt)[:320],
            })

    pre_crit = _safe_json(app_dir / "cal_pre_policy_critique.json")
    if pre_crit:
        _add_critic_obj("pre_policy_visual", pre_crit.get("visual") or {})
        _add_critic_obj("pre_policy_mechanistic", pre_crit.get("mechanistic") or {})
        for mh in _as_list(pre_crit.get("merged_high")):
            if isinstance(mh, dict):
                gate_tag = _canonical_critic_source(str(mh.get("pre_policy_gate") or "merged"))
                if not gate_tag.startswith("pre_policy_"):
                    gate_tag = f"pre_policy_{gate_tag}"
                _add_critic_obj(gate_tag, {"verdict": "REVISE", "critical_issues": [mh]})
    if allow_holdout:
        cm_crit = _safe_json(app_dir / "cross_model_critique.json")
        if cm_crit:
            _add_critic_obj("cross_model", cm_crit)

    claim_rev: dict[str, Any] = {}
    if allow_holdout:
        claim_rev = _safe_json(app_dir / "output" / "claim_review.json") if out_ok else {}
        if not claim_rev and log_ok and log_dir is not None:
            claim_rev = _safe_json(log_dir / "claim_review.json") or _safe_json(log_dir / "pre_policy_claim_review.json")
    else:
        # While sealed, trust ONLY host-owned pre_policy_claim_review.json in log_dir (never agent-writable output/claim_review.json)
        if log_ok and log_dir is not None:
            claim_rev = _safe_json(log_dir / "pre_policy_claim_review.json")

    tier_counts: dict[str, int] = {}
    if isinstance(claim_rev.get("claims"), dict):
        for cinfo in claim_rev["claims"].values():
            if isinstance(cinfo, dict):
                t = str(cinfo.get("tier") or "unknown")
                tier_counts[t] = tier_counts.get(t, 0) + 1
    elif isinstance(pg_raw.get("claim_tiers"), dict):
        for t in pg_raw["claim_tiers"].values():
            ts = str(t or "unknown")
            tier_counts[ts] = tier_counts.get(ts, 0) + 1
    for cr_f in _as_list(claim_rev.get("findings")):
        if not isinstance(cr_f, dict):
            continue
        if str(cr_f.get("status") or "").lower() in ("resolved", "closed"):
            continue
        sev = str(cr_f.get("severity") or "HIGH").upper()
        if sev not in ("HIGH", "CRITICAL"):
            continue
        canon_src = _canonical_critic_source(str(cr_f.get("review_source") or "claim_review"))
        if not allow_holdout and not _is_pre_policy_finding_source(canon_src):
            continue
        claim_txt = str(cr_f.get("claim") or "")
        if not allow_holdout and _contains_holdout_disclosure(claim_txt):
            continue
        rid = str(cr_f.get("review_id") or "").strip()
        norm_txt = " ".join(claim_txt.lower().split())[:100]
        id_sig = (canon_src, rid.lower()) if rid else None
        txt_sig = (canon_src, norm_txt) if norm_txt else None
        if (id_sig and id_sig in seen_crit_ids) or (txt_sig and txt_sig in seen_crit_text):
            continue
        if id_sig:
            seen_crit_ids.add(id_sig)
        if txt_sig:
            seen_crit_text.add(txt_sig)
        critic_findings.append({
            "source": canon_src,
            "verdict": str(cr_f.get("status") or "open"),
            "id": rid,
            "severity": sev,
            "axis": str(cr_f.get("axis") or ""),
            "decision_impact": str(cr_f.get("decision_impact") or ""),
            "root_cause": str(cr_f.get("root_cause") or ""),
            "affected_claims": [str(c) for c in _as_list(cr_f.get("affected_claims")) if c][:8],
            "summary": _mask_secrets(claim_txt)[:320],
        })

    # 5. Orchestrator decision trace (decision_trace.jsonl OR decision_trace.jsonl.gz; newest valid wins)
    repair_decisions: list[dict[str, Any]] = []
    if log_ok and log_dir is not None:
        dt_cands: list[tuple[float, int, Path]] = []
        for pref_rank, name in ((1, "decision_trace.jsonl.gz"), (0, "decision_trace.jsonl")):
            cand = log_dir / name
            if cand.is_file() and not cand.is_symlink():
                try:
                    dt_cands.append((cand.stat().st_mtime, pref_rank, cand))
                except OSError:
                    continue
        if dt_cands:
            dt_cands.sort(reverse=True)
            dt_path = dt_cands[0][2]
            for ln in _read_log_tail(dt_path, max_bytes=131072).splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                gate = str(rec.get("gate") or "")
                reason_raw = str(rec.get("reason") or "")
                if not allow_holdout and (_is_post_unlock_stage_name(gate) or _contains_holdout_disclosure(gate) or _contains_holdout_disclosure(reason_raw)):
                    continue
                inp = rec.get("inputs") if isinstance(rec.get("inputs"), dict) else {}
                cand = rec.get("candidate") if isinstance(rec.get("candidate"), dict) else {}
                details: list[str] = []
                prev_sc = inp.get("prev_score") if isinstance(inp.get("prev_score"), dict) else (inp.get("prev_best") if isinstance(inp.get("prev_best"), dict) else None)
                curr_sc = cand.get("curr_score") if isinstance(cand.get("curr_score"), dict) else None
                if "prev_hards" in inp and "after_hards" in cand:
                    details.append(f"hards {inp.get('prev_hards')} -> {cand.get('after_hards')}")
                elif prev_sc is not None and curr_sc is not None:
                    details.append(f"hards {prev_sc.get('n_hard')} -> {curr_sc.get('n_hard')}")
                if isinstance(inp.get("before_open_pivotal"), list) and isinstance(cand.get("after_open_pivotal"), list):
                    details.append(f"open_pivotal {len(inp['before_open_pivotal'])} -> {len(cand['after_open_pivotal'])}")
                if cand.get("waves_executed") is not None:
                    details.append(f"waves={cand.get('waves_executed')}, probes={cand.get('n_probes_run')}")
                if isinstance(inp.get("hard_codes"), list) and inp["hard_codes"]:
                    safe_codes = [str(c) for c in inp["hard_codes"][:5] if allow_holdout or not _contains_holdout_disclosure(str(c))]
                    if safe_codes:
                        details.append("codes=" + ",".join(safe_codes))
                detail_str = _mask_secrets(" · ".join(details))[:240]
                if not allow_holdout and _contains_holdout_disclosure(detail_str):
                    detail_str = ""
                repair_decisions.append({
                    "ts": str(rec.get("ts") or ""),
                    "gate": gate,
                    "decision": str(rec.get("decision") or ""),
                    "reason": _mask_secrets(reason_raw)[:180],
                    "elapsed_s": _to_float(rec.get("elapsed_s")),
                    "total_cost_usd": _to_float(rec.get("total_cost_usd")),
                    "detail": detail_str,
                })
    repair_decisions = repair_decisions[-40:]

    # 6. Live activity tail from newest allowed stage log (excludes post-unlock logs while sealed)
    live_activity: dict[str, Any] = {
        "active_log": "",
        "log_stage": "",
        "log_age_s": None,
        "heartbeat": None,
        "tail_truncated": False,
        "recent_events": [],
    }
    if log_ok and log_dir is not None:
        logs = _iter_stage_logs(log_dir)
        if not allow_holdout:
            logs = [(mt, p) for mt, p in logs if not _is_post_unlock_stage_name(_stage_name_from_log(p))]
        if logs:
            live_activity = _parse_log_tail_activity(logs[-1][1], max_events=25, allow_holdout=allow_holdout)

    active_verify = verify_full if (allow_holdout and verify_full.get("present")) else verify_cal
    n_hard = int(active_verify.get("n_hard_failures_total") or len(active_verify.get("hard_failures") or []))
    n_warn = int(active_verify.get("n_warnings_total") or len(active_verify.get("warnings") or []))
    n_piv_pass = sum(1 for r in pivotal_targets if r.get("passed") is True)
    n_piv_miss = sum(1 for r in pivotal_targets if r.get("passed") is False)
    n_piv_unknown = sum(1 for r in pivotal_targets if r.get("passed") is None)
    n_rollbacks = sum(1 for d in repair_decisions if "rollback" in str(d.get("decision") or "").lower())

    return {
        "policy_gate": policy_gate,
        "verify_cal": verify_cal,
        "verify_full": verify_full,
        "pivotal_targets": pivotal_targets,
        "critic_findings": critic_findings[:30],
        "claim_tier_counts": tier_counts,
        "repair_decisions": repair_decisions,
        "live_activity": live_activity,
        "summary": {
            "verifier_ok": active_verify.get("ok"),
            "verifier_stage": active_verify.get("stage") or "",
            "n_hard_failures": n_hard,
            "n_warnings": n_warn,
            "n_pivotal_pass": n_piv_pass,
            "n_pivotal_miss": n_piv_miss,
            "n_pivotal_unknown": n_piv_unknown,
            "n_pivotal_total": len(pivotal_targets),
            "n_critic_high": len(critic_findings),
            "n_rollbacks": n_rollbacks,
        },
    }


_RIGOR_ORDER_KEYS = ("physical_ordering_constraints", "parameter_ordering_constraints", "ordering_constraints")
_RIGOR_SWEEP_KEYS = ("uncertain_parameters", "swept_parameters", "contracted_sweeps", "sensitivity_sweeps", "parameter_sweeps")
_RIGOR_ORDER_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|<|>)\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _rigor_scrub_text(raw: Any, *, allow_holdout: bool, limit: int = 240) -> str:
    txt = _mask_secrets(str(raw or "").strip())
    if not txt:
        return ""
    if not allow_holdout and _contains_holdout_disclosure(txt):
        return "[withheld while holdout seal active]"
    return txt[:limit]


def _rigor_extract_error_scalar(val: Any) -> tuple[float | None, str]:
    if (fv := _to_float(val)) is not None and math.isfinite(fv):
        return round(abs(fv), 4), f"{abs(fv):.4f}"
    if isinstance(val, dict):
        for k in ("wape", "mae", "rmse", "mape", "error", "value", "rel_error"):
            if (fv := _to_float(val.get(k))) is not None and math.isfinite(fv):
                return round(abs(fv), 4), f"{k}={abs(fv):.4f}"
        parts = []
        for k, v in list(val.items())[:4]:
            sv = _clean_metric_scalar(v)
            if sv is not None:
                parts.append(f"{k}={sv}")
        return None, ", ".join(parts)
    if isinstance(val, str) and val.strip():
        return None, _mask_secrets(val.strip())[:160]
    return None, ""


def _extract_scientific_rigor(
    app_dir: Path,
    cal: dict[str, Any],
    *,
    allow_holdout: bool,
    log_dir: Path | None = None,
    verify_cal: dict[str, Any] | None = None,
    verify_full: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract v4.5.0 Scientific Rigor & Epistemic Hygiene diagnostics (strictly holdout-seal-safe).

    Reuses the verifier's own burn-in and step-halving audit logic on a seal-filtered projection of
    `calibration.json` for exact mathematical parity, introduces explicit `unverified`/`falsified`/`error`
    states (never vacuous green PASS), and strictly withholds post-unlock sections (`provenance`,
    `holdout_decomposition`, `validation_guard`) whenever `not allow_holdout`.
    """
    from v3._verifier.calibration import (
        _audit_burnin_equilibrium,
        _audit_step_halving,
        _extract_burnin_block,
        _iter_active_hypothesis_blocks,
    )
    from v3._verifier.common import (
        _audit_contracted_sweep_variance,
        classify_hard_failure_code as _cls_code,
    )

    cal_safe = cal if allow_holdout else _scrub_sealed_json_tree(cal, allow_meta_keys=True)
    if not isinstance(cal_safe, dict):
        cal_safe = {}

    active_v = verify_full if (allow_holdout and isinstance(verify_full, dict) and verify_full.get("present")) else (verify_cal or {})
    v_present = bool(isinstance(active_v, dict) and active_v.get("present"))
    v_hcodes = {str(c) for c in _as_list(active_v.get("hard_codes"))}
    v_hfs = [str(h) for h in _as_list(active_v.get("hard_failures"))]
    v_km = active_v.get("key_metrics") if isinstance(active_v.get("key_metrics"), dict) else {}

    # Compute stacking weight map so disqualified hypotheses are excluded identically to the verifier
    ens_blk = cal_safe.get("ensemble_stacking") if isinstance(cal_safe.get("ensemble_stacking"), dict) else {}
    raw_w = ens_blk.get("weights") if isinstance(ens_blk.get("weights"), dict) else {}
    w_map = {str(k).strip().lower(): float(fv) for k, v in raw_w.items() if (fv := _to_float(v)) is not None}

    hyp_blocks = _iter_active_hypothesis_blocks(cal_safe, w_map, sealed_preholdout=(not allow_holdout))

    # Run real verifier step-halving & burn-in audits on seal-filtered cal_safe (zero disk writes!)
    sh_hard: list[str] = []
    sh_warn: list[str] = []
    sh_met: dict[str, Any] = {}
    _audit_step_halving(cal_safe, app_dir, w_map, sh_hard, sh_warn, sh_met, sealed_preholdout=(not allow_holdout))

    bi_hard: list[str] = []
    bi_warn: list[str] = []
    bi_met: dict[str, Any] = {}
    # Seed step-halving exact diff so burn-in dt_mismatch <= 2% exemption mirrors verifier identically
    for k in ("_dt_halving_max_rel_diff_exact", "dt_halving_max_rel_diff", "_dt_halving_dt_base"):
        if k in sh_met:
            bi_met[k] = sh_met[k]
    _audit_burnin_equilibrium(
        cal_safe, app_dir, bi_hard, bi_warn, bi_met,
        stage=("full" if allow_holdout else "cal"), w_map=w_map, sealed_preholdout=(not allow_holdout),
    )

    # ------------------------------------------------------------------
    # 1. Burn-in equilibrium & stationarity (#531)
    # ------------------------------------------------------------------
    bi_sources: list[tuple[str, Any]] = []
    top_bi, top_bi_present = _extract_burnin_block(cal_safe)
    if top_bi_present:
        bi_sources.append(("", top_bi))
    for h_lbl, h_sub in hyp_blocks:
        h_bi, h_bi_present = _extract_burnin_block(h_sub)
        if h_bi_present:
            bi_sources.append((h_lbl, h_bi))

    bi_present = bool(bi_sources)
    bi_max_drift = _to_float(bi_met.get("burnin_stationarity_max_rel_drift"))
    bi_dt_match = bi_met.get("burnin_dt_matches_prod_dt") if isinstance(bi_met.get("burnin_dt_matches_prod_dt"), bool) else None
    bi_tol: float | None = None
    bi_dt_prod: float | None = None
    bi_dt_burnin: float | None = None
    bi_cycle_avg = False
    bi_nonstat_just = bool(bi_met.get("burnin_non_stationary_justified"))
    bi_nonstat_txt = ""
    bi_note = ""
    bi_per_metric: list[dict[str, Any]] = []

    for h_lbl, bi in bi_sources:
        if not isinstance(bi, dict):
            continue
        tol_raw = _to_float(bi.get("max_rel_drift_tol"))
        blk_tol = min(max(tol_raw, 0.0), 0.05) if (tol_raw is not None and tol_raw >= 0.0) else 0.05
        if bi_tol is None:
            bi_tol = blk_tol
        atol_raw = _to_float(bi.get("atol"))
        atol_v = atol_raw if (atol_raw is not None and 0.0 <= atol_raw <= 1.0) else 1e-6
        dp = _to_float(bi.get("dt_prod"))
        db = _to_float(bi.get("dt_burnin"))
        if dp is not None and dp > 0 and bi_dt_prod is None:
            bi_dt_prod = dp
        if db is not None and db > 0 and bi_dt_burnin is None:
            bi_dt_burnin = db
        if bi.get("cycle_averaged") is True:
            bi_cycle_avg = True
        raw_jt = str(bi.get("non_stationary_justification") or "").strip()
        if bi.get("non_stationary_justified") is True and len(raw_jt) >= 15 and len(re.findall(r"[A-Za-z]{2,}", raw_jt)) >= 3:
            if not bi_nonstat_txt:
                bi_nonstat_txt = _rigor_scrub_text(raw_jt, allow_holdout=allow_holdout, limit=260)
        if not bi_note and bi.get("note"):
            bi_note = _rigor_scrub_text(bi.get("note"), allow_holdout=allow_holdout, limit=240)
        if isinstance(pm := bi.get("per_metric"), dict):
            for m_name, mv in pm.items():
                if not allow_holdout and _is_sealed_forbidden_key(m_name):
                    continue
                if not isinstance(mv, dict):
                    continue
                is_ca = mv.get("cycle_averaged") is True
                if is_ca:
                    bi_cycle_avg = True
                recomp: float | None = None
                cm_lo, cm_hi = _to_float(mv.get("cycle_mean_min")), _to_float(mv.get("cycle_mean_max"))
                cp_lo, cp_hi = _to_float(mv.get("cycle_peak_min")), _to_float(mv.get("cycle_peak_max"))
                lo_v, hi_v = _to_float(mv.get("min")), _to_float(mv.get("max"))
                st_v, en_v = _to_float(mv.get("start")), _to_float(mv.get("end"))
                rd_v = _to_float(mv.get("rel_drift"))
                if is_ca and cm_lo is not None and cm_hi is not None:
                    cm_sc = max(abs(cm_lo), abs(cm_hi))
                    recomp = abs(cm_hi - cm_lo) / cm_sc if cm_sc > atol_v else 0.0
                    if cp_lo is not None and cp_hi is not None:
                        cp_sc = max(abs(cp_lo), abs(cp_hi))
                        recomp = max(recomp, abs(cp_hi - cp_lo) / cp_sc if cp_sc > atol_v else 0.0)
                elif lo_v is not None and hi_v is not None:
                    sc = max(abs(lo_v), abs(hi_v), abs(st_v or 0.0), abs(en_v or 0.0))
                    recomp = abs(hi_v - lo_v) / sc if sc > atol_v else 0.0
                elif st_v is not None and en_v is not None:
                    sc = max(abs(st_v), abs(en_v))
                    recomp = abs(en_v - st_v) / sc if sc > atol_v else 0.0
                elif rd_v is not None:
                    recomp = abs(rd_v)
                eff_m_drift = max(x for x in (abs(rd_v) if rd_v is not None else None, recomp) if x is not None) if any(x is not None for x in (rd_v, recomp)) else None
                # Host-computed drift overrides self-reported passed=True when drift > blk_tol or non-finite!
                if mv.get("finite") is False:
                    mp_ok: bool | None = False
                elif eff_m_drift is not None and eff_m_drift > blk_tol:
                    mp_ok = False
                elif mv.get("passed") is False:
                    mp_ok = False
                elif eff_m_drift is not None:
                    mp_ok = True
                else:
                    mp_ok = None
                if len(bi_per_metric) < 16:
                    nc_f = _to_float(mv.get("n_cycles"))
                    raw_rd = _to_float(mv.get("raw_rel_drift"))
                    bi_per_metric.append({
                        "hypothesis": _rigor_scrub_text(h_lbl, allow_holdout=allow_holdout, limit=24),
                        "metric": _rigor_scrub_text(m_name, allow_holdout=allow_holdout, limit=64),
                        "rel_drift": round(eff_m_drift, 6) if eff_m_drift is not None else None,
                        "raw_rel_drift": round(abs(raw_rd), 6) if raw_rd is not None else None,
                        "cycle_averaged": is_ca,
                        "n_cycles": int(round(nc_f)) if nc_f is not None else None,
                        "cycle_period_years": _round_sig(_to_float(mv.get("cycle_period_years")), 4),
                        "start": _round_sig(st_v, 5),
                        "end": _round_sig(en_v, 5),
                        "passed": mp_ok,
                    })

    # Respect verifier hard failures (both live audit on cal_safe and persisted report)
    burnin_hard_fail = bool(bi_hard) or ("BURNIN_NON_EQUILIBRIUM" in v_hcodes) or any("BURNIN_NON_EQUILIBRIUM" in h for h in v_hfs)
    if not bi_present:
        bi_status = "fail" if burnin_hard_fail else "missing"
        bi_passed: bool | None = False if burnin_hard_fail else None
    elif burnin_hard_fail:
        bi_status = "fail"
        bi_passed = False
    elif bi_nonstat_just:
        bi_status = "exempt"
        bi_passed = True
    else:
        bi_status = "pass"
        bi_passed = True

    burnin_block = {
        "present": bi_present or burnin_hard_fail,
        "passed": bi_passed,
        "status": bi_status,
        "max_rel_drift": round(bi_max_drift, 6) if bi_max_drift is not None else None,
        "tol": bi_tol if bi_tol is not None else 0.05,
        "dt_matches_prod": bi_dt_match,
        "dt_prod": _round_sig(bi_dt_prod, 5),
        "dt_burnin": _round_sig(bi_dt_burnin, 5),
        "cycle_averaged": bi_cycle_avg,
        "non_stationary_justified": bi_nonstat_just,
        "non_stationary_justification": bi_nonstat_txt,
        "note": bi_note,
        "audit_issues": [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=240) for x in bi_hard[:6]],
        "per_metric": bi_per_metric,
    }

    # ------------------------------------------------------------------
    # 2. dt-Halving numerical invariance (#531) — exact verifier parity
    # ------------------------------------------------------------------
    ni_sources: list[tuple[str, dict[str, Any]]] = []
    top_ni = cal_safe.get("numerical_integrity") or cal_safe.get("step_halving") or cal_safe.get("numerics")
    if isinstance(top_ni, dict):
        ni_sources.append(("", top_ni))
    for h_lbl, h_sub in hyp_blocks:
        h_ni = h_sub.get("numerical_integrity") or h_sub.get("step_halving") or h_sub.get("numerics")
        if isinstance(h_ni, dict):
            ni_sources.append((h_lbl, h_ni))

    dt_rel = _first_not_none(
        _to_float(sh_met.get("_dt_halving_max_rel_diff_exact")),
        _to_float(sh_met.get("step_halving_recomputed_max_rel_diff")),
        _to_float(sh_met.get("dt_halving_max_rel_diff")),
        _to_float(v_km.get("step_halving_recomputed_max_rel_diff")),
        _to_float(v_km.get("dt_halving_max_rel_diff")),
    )
    dt_base: float | None = None
    dt_half: float | None = None
    dt_rtol: float | None = None
    dt_rows: list[dict[str, Any]] = []

    for h_lbl, ni in ni_sources:
        if dt_base is None:
            dt_base = _to_float(ni.get("dt_base"))
        if dt_half is None:
            dt_half = _to_float(ni.get("dt_half"))
        raw_rt = _to_float(ni.get("rtol"))
        blk_rtol = min(max(raw_rt, 0.0), 0.10) if raw_rt is not None else 0.10
        if dt_rtol is None:
            dt_rtol = blk_rtol
        if isinstance(ni.get("per_metric"), dict):
            for mk, mv in ni["per_metric"].items():
                if not allow_holdout and _is_sealed_forbidden_key(mk):
                    continue
                if not isinstance(mv, dict):
                    continue
                bv, hv = _to_float(mv.get("base")), _to_float(mv.get("half"))
                rd_rep = _to_float(mv.get("rel_diff"))
                rd_calc: float | None = None
                if bv is not None and hv is not None:
                    denom = max(abs(bv), abs(hv))
                    rd_calc = abs(bv - hv) / denom if denom > 1e-12 else 0.0
                rd = max(x for x in (abs(rd_rep) if rd_rep is not None else None, rd_calc) if x is not None) if any(x is not None for x in (rd_rep, rd_calc)) else None
                if rd is not None and (dt_rel is None or rd > dt_rel):
                    dt_rel = rd
                if len(dt_rows) < 12:
                    dt_rows.append({
                        "metric": _rigor_scrub_text(f"{h_lbl}:{mk}" if h_lbl else str(mk), allow_holdout=allow_holdout, limit=64),
                        "base": _round_sig(bv, 5),
                        "half": _round_sig(hv, 5),
                        "rel_diff": round(rd, 6) if rd is not None else None,
                        "passed": (mv.get("passed") if isinstance(mv.get("passed"), bool) else (rd <= blk_rtol if rd is not None else None)) if not sh_hard else (rd <= blk_rtol if rd is not None else False),
                    })
        elif isinstance(ni.get("values_base"), dict) and isinstance(ni.get("values_half"), dict):
            vb, vh = ni["values_base"], ni["values_half"]
            for mk in vb:
                if mk not in vh or (not allow_holdout and _is_sealed_forbidden_key(mk)):
                    continue
                bv, hv = _to_float(vb.get(mk)), _to_float(vh.get(mk))
                if bv is None or hv is None:
                    continue
                denom = max(abs(bv), abs(hv))
                rd = abs(bv - hv) / denom if denom > 1e-12 else 0.0
                if dt_rel is None or rd > dt_rel:
                    dt_rel = rd
                if len(dt_rows) < 12:
                    dt_rows.append({
                        "metric": _rigor_scrub_text(f"{h_lbl}:{mk}" if h_lbl else str(mk), allow_holdout=allow_holdout, limit=64),
                        "base": _round_sig(bv, 5),
                        "half": _round_sig(hv, 5),
                        "rel_diff": round(rd, 6),
                        "passed": rd <= blk_rtol,
                    })

    dt_hard_fail = bool(sh_hard) or ("NUM_STEP_HALVING" in v_hcodes) or any("NUM_STEP_HALVING" in h or "step-halving" in h.lower() for h in v_hfs)
    dt_present = bool(ni_sources or dt_rel is not None or dt_rows or dt_hard_fail)
    if not dt_present:
        dt_status = "missing"
        dt_passed: bool | None = None
    elif dt_hard_fail:
        dt_status = "fail"
        dt_passed = False
    elif dt_rel is not None or any(ni.get("passed") is True or ni.get("applicable") is False for _, ni in ni_sources):
        dt_status = "pass"
        dt_passed = True
    else:
        dt_status = "unverified"
        dt_passed = None

    dt_halving_block = {
        "present": dt_present,
        "passed": dt_passed,
        "status": dt_status,
        "max_rel_diff": round(dt_rel, 6) if dt_rel is not None else None,
        "dt_base": _round_sig(dt_base, 5),
        "dt_half": _round_sig(dt_half, 5),
        "rtol": _round_sig(dt_rtol if dt_rtol is not None else 0.10, 4),
        "audit_issues": [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=240) for x in sh_hard[:6]],
        "per_metric": dt_rows,
    }

    # ------------------------------------------------------------------
    # 3. Prior-vs-Posterior tension & mislabeled prior-dominated (#532)
    # ------------------------------------------------------------------
    tension_rows: list[dict[str, Any]] = []
    seen_tp: set[tuple[str, str]] = set()
    # Deduplicate counted parameter names across top-level / by_hypothesis / hypotheses
    high_tension_names: set[str] = set()
    mod_tension_names: set[str] = set()
    mislabeled_pd_names: set[str] = set()

    def _scan_ident(pmap: Any, pd_names: set[str], hyp_tag: str = "") -> None:
        if not isinstance(pmap, dict):
            return
        canon_h = _canon_hyp_key(hyp_tag) if hyp_tag else ""
        for pname, prec in pmap.items():
            if not isinstance(prec, dict):
                continue
            p_raw = str(pname).strip()
            if not p_raw or (not allow_holdout and _is_sealed_forbidden_key(p_raw)):
                continue
            p_str = _rigor_scrub_text(p_raw, allow_holdout=allow_holdout, limit=64)
            sig = (canon_h, p_str.lower())
            if sig in seen_tp:
                continue
            seen_tp.add(sig)
            pr_m = _to_float(prec.get("prior_mean"))
            pr_sd = _to_float(prec.get("prior_sd"))
            if pr_sd is not None and pr_sd < 0.0:
                pr_sd = None  # Never treat negative SD as degenerate zero-SD tension
            po_m = _first_not_none(_to_float(prec.get("post_mean")), _to_float(prec.get("post_median")))
            po_med = _first_not_none(_to_float(prec.get("post_median")), po_m)
            po_sd = _to_float(prec.get("post_sd"))
            if po_sd is not None and po_sd < 0.0:
                po_sd = None
            z_rep_raw = _to_float(prec.get("z_shift"))
            z_rep = abs(z_rep_raw) if z_rep_raw is not None else None
            z_calc: float | None = None
            if pr_m is not None and po_m is not None and pr_sd is not None:
                if pr_sd > 1e-12:
                    z_calc = abs(po_m - pr_m) / pr_sd
                elif abs(po_m - pr_m) > 1e-12:
                    z_calc = 999.0
            z_eff = max(x for x in (z_rep, z_calc) if x is not None) if any(x is not None for x in (z_rep, z_calc)) else None
            out95_raw = _to_float(prec.get("outside_prior_95_frac"))
            out95_fin = out95_raw if (out95_raw is not None and 0.0 <= out95_raw <= 1.0) else None
            is_tens = bool(
                prec.get("prior_posterior_tension") is True
                or (z_eff is not None and z_eff > 2.5)
                or (out95_fin is not None and out95_fin > 0.50)
            )
            lbl_id = _rigor_scrub_text(prec.get("identifiability") or prec.get("classification") or "unknown", allow_holdout=allow_holdout, limit=48).lower()
            is_pd_lbl = (lbl_id == "prior_dominated") or (p_raw in pd_names)
            mislabeled = bool(is_pd_lbl and ((z_eff is not None and z_eff > 1.5) or (out95_fin is not None and out95_fin > 0.25)))
            pr_ci_raw = prec.get("prior_95ci")
            po_ci_raw = prec.get("post_95ci")
            pr_ci = [_round_sig(_to_float(pr_ci_raw[0]), 5), _round_sig(_to_float(pr_ci_raw[1]), 5)] if (isinstance(pr_ci_raw, list) and len(pr_ci_raw) == 2 and _to_float(pr_ci_raw[0]) is not None and _to_float(pr_ci_raw[1]) is not None) else None
            po_ci = [_round_sig(_to_float(po_ci_raw[0]), 5), _round_sig(_to_float(po_ci_raw[1]), 5)] if (isinstance(po_ci_raw, list) and len(po_ci_raw) == 2 and _to_float(po_ci_raw[0]) is not None and _to_float(po_ci_raw[1]) is not None) else None
            sd_c = _to_float(prec.get("sd_contraction"))
            if sd_c is None and pr_sd is not None and po_sd is not None and pr_sd > 1e-12:
                sd_c = 1.0 - (po_sd / pr_sd)
            if is_tens:
                high_tension_names.add(p_str.lower())
            elif z_eff is not None and z_eff > 1.5:
                mod_tension_names.add(p_str.lower())
            if mislabeled:
                mislabeled_pd_names.add(p_str.lower())
            tension_rows.append({
                "name": p_str,
                "hypothesis": _rigor_scrub_text(hyp_tag, allow_holdout=allow_holdout, limit=24),
                "prior_mean": _round_sig(pr_m, 5),
                "prior_sd": _round_sig(pr_sd, 5),
                "prior_95ci": pr_ci,
                "post_median": _round_sig(po_med, 5),
                "post_mean": _round_sig(po_m, 5),
                "post_sd": _round_sig(po_sd, 5),
                "post_95ci": po_ci,
                "sd_contraction": round(sd_c, 3) if sd_c is not None and math.isfinite(sd_c) else None,
                "z_shift": round(z_eff, 3) if z_eff is not None else None,
                "outside_prior_95_frac": round(out95_fin, 3) if out95_fin is not None else None,
                "prior_posterior_tension": is_tens,
                "identifiability": lbl_id or "unknown",
                "mislabeled_prior_dominated": mislabeled,
                "source": _rigor_scrub_text(prec.get("source"), allow_holdout=allow_holdout, limit=140),
            })

    ident = cal_safe.get("identifiability") if isinstance(cal_safe.get("identifiability"), dict) else {}
    pdl_top = {str(x) for x in _as_list(ident.get("prior_dominated_params"))}
    if allow_holdout or not _is_holdout_hyp_key(str(ident.get("hypothesis") or "")):
        _scan_ident(ident.get("parameters"), pdl_top, str(ident.get("hypothesis") or ""))
    if isinstance(by_h := ident.get("by_hypothesis"), dict):
        for hk, hv in by_h.items():
            hks = str(hk)
            if not isinstance(hv, dict):
                continue
            if not allow_holdout and _is_sealed_forbidden_key(hks):
                continue
            hpdl = {str(x) for x in _as_list(hv.get("prior_dominated_params"))}
            _scan_ident(hv.get("parameters"), hpdl, hks)
    for h_lbl, h_sub in hyp_blocks:
        hi = h_sub.get("identifiability") if isinstance(h_sub.get("identifiability"), dict) else {}
        if isinstance(hi.get("parameters"), dict):
            hpdl = {str(x) for x in _as_list(hi.get("prior_dominated_params"))}
            _scan_ident(hi.get("parameters"), hpdl, h_lbl)

    tension_rows.sort(
        key=lambda r: (
            -(r["z_shift"] if r["z_shift"] is not None else -1.0),
            -(r["outside_prior_95_frac"] if r["outside_prior_95_frac"] is not None else -1.0),
            r["name"],
        )
    )
    mod_only_names = mod_tension_names - high_tension_names
    n_tens_high = len(high_tension_names)
    n_tens_mod = len(mod_only_names)
    n_mislabeled = len(mislabeled_pd_names)
    max_z = max((r["z_shift"] for r in tension_rows if r["z_shift"] is not None), default=None)
    prior_tension_block = {
        "present": bool(tension_rows),
        "n_total": len(tension_rows),
        "n_tension": n_tens_high,
        "n_moderate": n_tens_mod,
        "n_mislabeled_pd": n_mislabeled,
        "max_z_shift": round(max_z, 3) if max_z is not None else None,
        "parameters": tension_rows[:40],
    }

    # ------------------------------------------------------------------
    # 4. Physical / biological parameter ordering (#532)
    # ------------------------------------------------------------------
    contract_paths: list[tuple[str, Path]] = []
    for rel in ("decision_contract.yaml", "intervention_contract.yaml"):
        fp = _confine_regular_file(app_dir, rel)
        if fp is not None:
            contract_paths.append((rel, fp))
    # Strictly avoid reading output/model_spec.yaml while sealed!
    ms_doc: dict[str, Any] = {}
    ms_rel_label = ""
    if allow_holdout:
        for cand_ms in ("output/model_spec.yaml", "model_spec.yaml"):
            ms_fp = _confine_regular_file(app_dir, cand_ms)
            if ms_fp is not None:
                ms_doc = _safe_yaml(ms_fp, root=app_dir)
                ms_rel_label = cand_ms
                contract_paths.append((cand_ms, ms_fp))
                break

    declared_ordering: list[str] = []
    seen_decl_ord: set[str] = set()
    declared_sweeps: list[dict[str, Any]] = []
    seen_decl_sw: set[str] = set()

    def _scan_yaml_sweeps(container: Any, src_lbl: str) -> None:
        if not isinstance(container, dict):
            return
        for sk in _RIGOR_SWEEP_KEYS:
            raw = container.get(sk)
            if isinstance(raw, list):
                for it in raw:
                    if isinstance(it, str) and it.strip():
                        nm = it.strip()
                        if nm not in seen_decl_sw and len(declared_sweeps) < 20:
                            seen_decl_sw.add(nm)
                            declared_sweeps.append({"name": nm, "low": None, "high": None, "source": src_lbl})
                    elif isinstance(it, dict):
                        nm = str(it.get("name") or it.get("parameter") or it.get("param") or it.get("id") or "").strip()
                        if nm and nm not in seen_decl_sw and len(declared_sweeps) < 20:
                            lo = _first_not_none(_to_float(it.get("low")), _to_float(it.get("min")), _to_float(it.get("lo")))
                            hi = _first_not_none(_to_float(it.get("high")), _to_float(it.get("max")), _to_float(it.get("hi")))
                            if lo is None and hi is None:
                                for rk in ("range", "bounds", "sweep", "interval"):
                                    rv = it.get(rk)
                                    if isinstance(rv, list) and len(rv) >= 2:
                                        lo, hi = _to_float(rv[0]), _to_float(rv[-1])
                                        break
                            seen_decl_sw.add(nm)
                            declared_sweeps.append({"name": nm, "low": _round_sig(lo, 5), "high": _round_sig(hi, 5), "source": src_lbl})
            elif isinstance(raw, dict):
                for k, v in raw.items():
                    nm = str(k).strip()
                    if not nm or nm in seen_decl_sw or len(declared_sweeps) >= 20:
                        continue
                    lo = hi = None
                    if isinstance(v, list) and len(v) >= 2:
                        lo, hi = _to_float(v[0]), _to_float(v[-1])
                    elif isinstance(v, dict):
                        if v.get("fixed") is True or v.get("constant") is True:
                            continue
                        lo = _first_not_none(_to_float(v.get("low")), _to_float(v.get("min")), _to_float(v.get("lo")))
                        hi = _first_not_none(_to_float(v.get("high")), _to_float(v.get("max")), _to_float(v.get("hi")))
                        if lo is None and hi is None:
                            for rk in ("range", "bounds", "sweep", "interval"):
                                rv = v.get(rk)
                                if isinstance(rv, list) and len(rv) >= 2:
                                    lo, hi = _to_float(rv[0]), _to_float(rv[-1])
                                    break
                    seen_decl_sw.add(nm)
                    declared_sweeps.append({"name": nm, "low": _round_sig(lo, 5), "high": _round_sig(hi, 5), "source": src_lbl})

    for src_lbl, c_path in contract_paths:
        cdoc = ms_doc if (ms_rel_label and src_lbl == ms_rel_label and ms_doc) else _safe_yaml(c_path, root=app_dir)
        if not cdoc:
            continue
        for ok_k in _RIGOR_ORDER_KEYS:
            raw_oc = cdoc.get(ok_k)
            if not isinstance(raw_oc, list):
                continue
            for it in raw_oc:
                c_txt = ""
                if isinstance(it, str) and it.strip():
                    m = _RIGOR_ORDER_RE.match(it)
                    c_txt = f"{m.group(1)} {m.group(2)} {m.group(3)}" if m is not None else _rigor_scrub_text(it, allow_holdout=allow_holdout, limit=100)
                elif isinstance(it, dict):
                    if isinstance(it.get("constraint"), str) and it["constraint"].strip():
                        m = _RIGOR_ORDER_RE.match(it["constraint"])
                        c_txt = f"{m.group(1)} {m.group(2)} {m.group(3)}" if m is not None else _rigor_scrub_text(it["constraint"], allow_holdout=allow_holdout, limit=100)
                    elif it.get("lhs") and it.get("rhs") and str(it.get("op") or "").strip() in ("<", "<=", ">", ">="):
                        c_txt = f"{str(it['lhs']).strip()} {str(it['op']).strip()} {str(it['rhs']).strip()}"
                if c_txt and c_txt not in seen_decl_ord and len(declared_ordering) < 20:
                    seen_decl_ord.add(c_txt)
                    declared_ordering.append(c_txt)
        _scan_yaml_sweeps(cdoc, src_lbl)
        if isinstance(intervs := cdoc.get("interventions"), dict):
            for iv in intervs.values():
                _scan_yaml_sweeps(iv, src_lbl)
        elif isinstance(intervs, list):
            for iv in intervs:
                _scan_yaml_sweeps(iv, src_lbl)

    ord_constraints: list[dict[str, Any]] = []
    ord_missing: list[str] = []
    ord_passed_flags: list[bool] = []
    ord_n_viol_total = 0

    def _consume_ord(blk: Any, h_lbl: str) -> None:
        nonlocal ord_n_viol_total
        if not isinstance(blk, dict):
            return
        if isinstance(blk.get("passed"), bool):
            ord_passed_flags.append(blk["passed"])
        nv = _to_float(blk.get("n_violated"))
        if nv is not None and nv > 0:
            ord_n_viol_total += int(round(nv))
        for mp in _as_list(blk.get("missing_parameters")):
            s = _rigor_scrub_text(mp, allow_holdout=allow_holdout, limit=64)
            if s and s not in ord_missing and len(ord_missing) < 12:
                ord_missing.append(s)
        for it in _as_list(blk.get("constraints")):
            if not isinstance(it, dict) or len(ord_constraints) >= 24:
                continue
            vc = _to_float(it.get("violation_count"))
            vf = _to_float(it.get("violation_frac"))
            mm = _to_float(it.get("min_margin"))
            # Nonzero violation_count or violation_frac ALWAYS overrides self-reported passed=True!
            if (vc is not None and vc > 0.0) or (vf is not None and vf > 0.0):
                p_ok: bool | None = False
            elif it.get("passed") is False:
                p_ok = False
            elif it.get("passed") is True or (vc == 0.0 and (vf is None or vf == 0.0)):
                p_ok = True
            else:
                p_ok = None
            if p_ok is False:
                ord_passed_flags.append(False)
            ord_constraints.append({
                "hypothesis": _rigor_scrub_text(h_lbl, allow_holdout=allow_holdout, limit=24),
                "constraint": _rigor_scrub_text(it.get("constraint") or f"{it.get('lhs', '')} {it.get('op', '')} {it.get('rhs', '')}", allow_holdout=allow_holdout, limit=100),
                "violation_count": int(round(vc)) if vc is not None else None,
                "violation_frac": round(vf, 4) if vf is not None else None,
                "min_margin": _round_sig(mm, 4),
                "passed": p_ok,
            })

    top_ord = cal_safe.get("parameter_ordering") if isinstance(cal_safe.get("parameter_ordering"), dict) else cal_safe.get("physical_ordering")
    if isinstance(top_ord, dict):
        _consume_ord(top_ord, "")
    for h_lbl, h_sub in hyp_blocks:
        h_ord = h_sub.get("parameter_ordering") if isinstance(h_sub.get("parameter_ordering"), dict) else h_sub.get("physical_ordering")
        if isinstance(h_ord, dict):
            _consume_ord(h_ord, h_lbl)

    ord_code_fail = "PHYSICAL_ORDERING_VIOLATION" in v_hcodes
    ord_v_viols = [
        _rigor_scrub_text(h, allow_holdout=allow_holdout, limit=260)
        for h in v_hfs
        if "PHYSICAL_ORDERING_VIOLATION" in h or _cls_code(h) == "PHYSICAL_ORDERING_VIOLATION"
    ][:8]
    if ord_code_fail and not ord_v_viols:
        ord_v_viols.append("PHYSICAL_ORDERING_VIOLATION reported by verifier (details withheld while sealed)")

    ord_present = bool(ord_constraints or declared_ordering or ord_missing or ord_v_viols or ord_passed_flags or ord_code_fail)
    ord_has_evidence = bool(ord_constraints or (v_present and v_km.get("physical_ordering_constraints_declared") is not None))
    if not ord_present:
        ord_passed: bool | None = None
        ord_status = "missing"
    elif ord_code_fail or ord_v_viols or ord_missing or ord_n_viol_total > 0 or (ord_passed_flags and not all(ord_passed_flags)):
        ord_passed = False
        ord_status = "fail"
    elif ord_has_evidence:
        ord_passed = True
        ord_status = "pass"
    else:
        ord_passed = None
        ord_status = "unverified"

    ordering_block = {
        "present": ord_present,
        "passed": ord_passed,
        "status": ord_status,
        "n_constraints": max(len(ord_constraints), len(declared_ordering)),
        "n_violated": max(ord_n_viol_total, sum(1 for c in ord_constraints if c.get("passed") is False), len(ord_v_viols)),
        "declared_constraints": declared_ordering,
        "missing_parameters": ord_missing,
        "verifier_violations": ord_v_viols,
        "constraints": ord_constraints,
    }

    # ------------------------------------------------------------------
    # 5. Contracted uncertainty sweeps (#533)
    # ------------------------------------------------------------------
    out_dir_rig = app_dir / "output"
    sens_doc: dict[str, Any] = {}
    if allow_holdout and _is_confined_dir(app_dir, out_dir_rig):
        sens_p = _confine_regular_file(out_dir_rig, "sensitivity.json")
        if sens_p is not None:
            sens_doc = _safe_json(sens_p)

    sw_audit_hard: list[str] = []
    sw_audit_met: dict[str, Any] = {}
    _audit_contracted_sweep_variance(
        app_dir,
        sw_audit_hard,
        sw_audit_met,
        cal_doc=cal_safe,
        file_mode="cal",
        sealed_preholdout=(not allow_holdout),
    )
    if allow_holdout:
        _audit_contracted_sweep_variance(
            app_dir,
            sw_audit_hard,
            sw_audit_met,
            sens_doc=sens_doc,
            file_mode="psa",
            sealed_preholdout=False,
        )

    sw_code_fail = "CONTRACTED_SWEEP_ZERO_VARIANCE" in v_hcodes
    sweep_zero_hits = [
        _rigor_scrub_text(h, allow_holdout=allow_holdout, limit=260)
        for h in v_hfs
        if "CONTRACTED_SWEEP_ZERO_VARIANCE" in h or _cls_code(h) == "CONTRACTED_SWEEP_ZERO_VARIANCE"
    ][:8]
    for sh in sw_audit_hard:
        sh_clean = _rigor_scrub_text(sh, allow_holdout=allow_holdout, limit=260)
        if sh_clean and sh_clean not in sweep_zero_hits and len(sweep_zero_hits) < 8:
            sweep_zero_hits.append(sh_clean)
    if sw_code_fail and not sweep_zero_hits:
        sweep_zero_hits.append("CONTRACTED_SWEEP_ZERO_VARIANCE reported by verifier (details withheld while sealed)")

    pos_var_norm: set[str] = {
        re.sub(r"[\s\-]+", "_", str(x).lower())
        for x in _as_list(sw_audit_met.get("_contracted_sweep_pos_var"))
        if str(x).strip()
    }
    # Host-check post_sd on tension_rows for declared sweeps as well
    post_sd_by_norm: dict[str, float] = {}
    for tr in tension_rows:
        nk = re.sub(r"[\s\-]+", "_", tr["name"].lower())
        if tr.get("post_sd") is not None:
            prev_sd = post_sd_by_norm.get(nk)
            post_sd_by_norm[nk] = max(prev_sd, float(tr["post_sd"])) if prev_sd is not None else float(tr["post_sd"])
    sw_verified_pos = 0
    for sw_it in declared_sweeps:
        nk = re.sub(r"[\s\-]+", "_", sw_it["name"].lower())
        if nk in pos_var_norm:
            sw_verified_pos += 1
        elif nk in post_sd_by_norm:
            if post_sd_by_norm[nk] <= 1e-12:
                hit_msg = f"CONTRACTED_SWEEP_ZERO_VARIANCE: {sw_it['name']} has post_sd={post_sd_by_norm[nk]} in calibration.json"
                if hit_msg not in sweep_zero_hits:
                    sweep_zero_hits.append(hit_msg)
            else:
                sw_verified_pos += 1

    s1m = cal_safe.get("stage1_micro") if isinstance(cal_safe.get("stage1_micro"), dict) else {}
    s1_contracted = [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=64) for x in _as_list(s1m.get("contracted_params"))[:16] if x]
    s1_uncontracted = [_rigor_scrub_text(x, allow_holdout=allow_holdout, limit=64) for x in _as_list(s1m.get("uncontracted_params"))[:16] if x]
    sw_present = bool(declared_sweeps or sweep_zero_hits or s1_contracted or s1_uncontracted or sw_code_fail)
    sw_has_evidence = bool(
        (declared_sweeps and sw_verified_pos == len(declared_sweeps))
        or (allow_holdout and v_present and active_v.get("stage") == "full" and active_v.get("ok") is True)
        or (not declared_sweeps and (s1_contracted or s1_uncontracted))
    )
    if not sw_present:
        sw_passed: bool | None = None
        sw_status = "missing"
    elif sw_code_fail or sweep_zero_hits:
        sw_passed = False
        sw_status = "fail"
    elif sw_has_evidence:
        sw_passed = True
        sw_status = "pass"
    else:
        sw_passed = None
        sw_status = "unverified"
    sweeps_block = {
        "present": sw_present,
        "passed": sw_passed,
        "status": sw_status,
        "declared": declared_sweeps,
        "zero_variance_hits": sweep_zero_hits,
        "stage1_contracted": s1_contracted,
        "stage1_uncontracted": s1_uncontracted,
    }

    # ------------------------------------------------------------------
    # 6-8. STRICTLY UNLOCKED-ONLY SECTIONS (`allow_holdout=True` ONLY!)
    # ------------------------------------------------------------------
    provenance_block: dict[str, Any] | None = None
    holdout_decomp_block: dict[str, Any] | None = None
    validation_guard_block: dict[str, Any] | None = None
    ho_decomp_status = "sealed"
    val_guard_status = "sealed"

    if allow_holdout:
        # 6. Fixed-vs-calibrated provenance & base_topology_rationale (#532/#533) with verifier schema aliases
        fixed_list: list[dict[str, Any]] = []
        raw_fp = _first_not_none(
            ms_doc.get("fixed_parameters"),
            ms_doc.get("parameter_provenance"),
            ms_doc.get("fixed_parameter_provenance"),
        )
        if isinstance(raw_fp, dict):
            for fk, fv in list(raw_fp.items())[:30]:
                if isinstance(fv, dict):
                    fixed_list.append({
                        "name": str(fk)[:64],
                        "value": _clean_metric_scalar(fv.get("value")),
                        "source": _mask_secrets(str(fv.get("source") or "").strip())[:160],
                        "rationale": _mask_secrets(str(fv.get("rationale") or fv.get("note") or "").strip())[:220],
                    })
                else:
                    fixed_list.append({
                        "name": str(fk)[:64],
                        "value": _clean_metric_scalar(fv),
                        "source": "",
                        "rationale": "",
                    })
        elif isinstance(raw_fp, list):
            for it in raw_fp[:30]:
                if isinstance(it, dict):
                    nm = str(it.get("name") or it.get("parameter") or it.get("id") or "").strip()
                    if not nm:
                        continue
                    fixed_list.append({
                        "name": nm[:64],
                        "value": _clean_metric_scalar(it.get("value")),
                        "source": _mask_secrets(str(it.get("source") or "").strip())[:160],
                        "rationale": _mask_secrets(str(it.get("rationale") or it.get("note") or "").strip())[:220],
                    })
                elif isinstance(it, str) and it.strip():
                    fixed_list.append({"name": it.strip()[:64], "value": None, "source": "", "rationale": ""})
        btr_raw = _first_not_none(
            ms_doc.get("base_topology_rationale"),
            ms_doc.get("topology_rationale"),
            ms_doc.get("compartment_topology_rationale"),
        )
        btr = _mask_secrets(str(btr_raw or "").strip())[:900]
        provenance_block = {
            "present": bool(fixed_list or btr),
            "n_fixed": len(fixed_list),
            "fixed_parameters": fixed_list,
            "base_topology_rationale": btr,
        }

        # 7. Program-conditioned holdout decomposition & post_hoc_achievability (#533/#534)
        out_dir = app_dir / "output"
        ho_p = _confine_regular_file(out_dir, "holdout_eval.json") if _is_confined_dir(app_dir, out_dir) else None
        ho_doc = _safe_json(ho_p) if ho_p is not None else {}

        decomp_src: dict[str, Any] = {}
        for cand_d in (
            ho_doc.get("holdout_decomposition"),
            ho_doc.get("program_conditioned_holdout"),
            ho_doc,
            cal.get("program_conditioned_holdout"),
            cal.get("holdout_decomposition"),
            cal.get("holdout"),
        ):
            if isinstance(cand_d, dict) and (
                "programmatic_shift_error" in cand_d or "structural_dynamics_error" in cand_d
            ):
                decomp_src = cand_d
                break
        p_raw = decomp_src.get("programmatic_shift_error") if decomp_src else ho_doc.get("programmatic_shift_error")
        s_raw = decomp_src.get("structural_dynamics_error") if decomp_src else ho_doc.get("structural_dynamics_error")
        p_val, p_det = _rigor_extract_error_scalar(p_raw)
        s_val, s_det = _rigor_extract_error_scalar(s_raw)
        if not p_det and isinstance(ho_doc.get("programmatic_shift_error_note"), str):
            p_det = _mask_secrets(ho_doc["programmatic_shift_error_note"].strip())[:200]
        prog_cond = bool(
            v_km.get("holdout_program_conditioned_present") is True
            or (p_val is not None and s_val is not None)
        )
        pha_raw = sens_doc.get("post_hoc_achievability")
        if pha_raw is None:
            pha_raw = ho_doc.get("post_hoc_achievability")
        pha_rows: list[dict[str, str]] = []
        if isinstance(pha_raw, dict):
            for pk, pv in list(pha_raw.items())[:16]:
                if isinstance(pv, (dict, list)):
                    txt_v = _mask_secrets(json.dumps(_sanitize_json(pv), ensure_ascii=False))[:200]
                else:
                    txt_v = _mask_secrets(str(pv))[:200]
                pha_rows.append({"key": str(pk)[:64], "value": txt_v})
        elif isinstance(pha_raw, list):
            for idx_p, pv in enumerate(pha_raw[:12]):
                pha_rows.append({"key": f"item_{idx_p + 1}", "value": _mask_secrets(json.dumps(_sanitize_json(pv), ensure_ascii=False) if isinstance(pv, (dict, list)) else str(pv))[:200]})
        elif isinstance(pha_raw, str) and pha_raw.strip():
            pha_rows.append({"key": "summary", "value": _mask_secrets(pha_raw.strip())[:260]})

        struct_falsified = ho_doc.get("structure_falsified") if isinstance(ho_doc.get("structure_falsified"), bool) else None
        ho_present = bool(ho_doc or decomp_src or pha_rows)
        if not ho_present:
            ho_decomp_status = "missing"
        elif struct_falsified is True:
            ho_decomp_status = "falsified"
        elif prog_cond or s_val is not None:
            ho_decomp_status = "pass"
        else:
            ho_decomp_status = "unverified"
        holdout_decomp_block = {
            "present": ho_present,
            "mode": _mask_secrets(str(ho_doc.get("holdout_design_mode") or ho_doc.get("mode") or "").strip())[:160],
            "program_conditioned_present": prog_cond,
            "programmatic_shift_error": p_val,
            "programmatic_shift_error_detail": p_det,
            "structural_dynamics_error": s_val,
            "structural_dynamics_error_detail": s_det,
            "structure_falsified": struct_falsified,
            "interpretation": _mask_secrets(str(ho_doc.get("interpretation") or "").strip())[:480],
            "post_hoc_achievability_present": bool(pha_rows),
            "post_hoc_achievability_summary": pha_rows,
        }

        # 8. Failed-validation headline ICER & withheld-claim honesty guard (#534)
        cr_p = _confine_regular_file(out_dir, "claim_review.json") if _is_confined_dir(app_dir, out_dir) else None
        cr_doc = _safe_json(cr_p) if cr_p is not None else {}
        if not cr_doc and log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink():
            cr_lp = _confine_regular_file(log_dir, "claim_review.json")
            if cr_lp is not None:
                cr_doc = _safe_json(cr_lp)
        ans_p = _confine_regular_file(out_dir, "answer.json") if _is_confined_dir(app_dir, out_dir) else None
        ans_doc = _safe_json(ans_p) if ans_p is not None else {}
        ans_ready = str(ans_doc.get("decision_readiness") or "").strip().lower()
        cr_adm = str(cr_doc.get("study_admission") or "").strip().lower()
        effective_withheld: bool | None = None
        if cr_doc or ans_doc:
            effective_withheld = bool(
                cr_doc.get("all_policy_claims_withheld") is True
                or cr_adm == "block"
                or cr_doc.get("should_hard_block") is True
                or cr_doc.get("calibration_blocked") is True
                or ans_ready in ("blocked_calibration", "withheld", "block")
            )

        honesty_list: list[str] = []
        honesty_codes: list[str] = []
        honesty_err = False
        br_p = _confine_regular_file(out_dir, "publication_brief.md") if _is_confined_dir(app_dir, out_dir) else None
        if br_p is not None:
            try:
                from v3._verifier.policy import check_publication_brief_honesty as _chk_honesty

                raw_hon = _chk_honesty(app_dir)
                honesty_list = [_mask_secrets(str(x))[:280] for x in raw_hon[:12]]
                honesty_codes = sorted({_cls_code(str(x)) for x in raw_hon})
            except Exception as exc:
                honesty_err = True
                honesty_list = [f"Honesty verifier check failed to execute: {_mask_secrets(str(exc))[:180]}"]
        if br_p is None:
            icer_clean: bool | None = None
            breach_clean: bool | None = None
            val_guard_status = "unverified" if cr_doc else "missing"
        elif honesty_err:
            icer_clean = False
            breach_clean = False
            val_guard_status = "error"
        else:
            icer_clean = "FAILED_VALIDATION_HEADLINE_ICER" not in honesty_codes
            breach_clean = "POLICY_RECOMMENDATION_WITHHELD_BREACH" not in honesty_codes
            if not (icer_clean and breach_clean) or honesty_list:
                val_guard_status = "violation"
            else:
                val_guard_status = "clean"
        vg_present = bool(cr_doc or br_p is not None)
        validation_guard_block = {
            "present": vg_present,
            "all_policy_claims_withheld": effective_withheld,
            "study_admission": _mask_secrets(str(cr_doc.get("study_admission") or "").strip())[:64],
            "headline_icer_clean": icer_clean,
            "withheld_breach_clean": breach_clean,
            "honesty_issues": honesty_list,
        }

    # Separate hard failures from warnings (deduplicated per parameter!)
    n_hard_issues = (
        (1 if bi_status == "fail" else 0)
        + (1 if dt_status == "fail" else 0)
        + (1 if ord_status == "fail" else 0)
        + (1 if sw_status == "fail" else 0)
        + (1 if val_guard_status in ("violation", "error") else 0)
    )
    warn_param_union = high_tension_names | mislabeled_pd_names | mod_only_names
    n_warnings = (
        len(warn_param_union)
        + (1 if bi_status == "exempt" else 0)
        + (1 if ho_decomp_status == "falsified" else 0)
        + sum(1 for st in (dt_status, ord_status, sw_status) if st == "unverified")
    )
    n_issues = n_hard_issues + len(high_tension_names | mislabeled_pd_names)
    any_present = bool(
        bi_present
        or burnin_hard_fail
        or dt_present
        or prior_tension_block["present"]
        or ord_present
        or sw_present
        or (provenance_block and provenance_block["present"])
        or (holdout_decomp_block and holdout_decomp_block["present"])
        or (validation_guard_block and validation_guard_block["present"])
    )
    return {
        "present": any_present,
        "allow_holdout": bool(allow_holdout),
        "unlocked_sections_redacted": not allow_holdout,
        "summary": {
            "n_issues": n_issues,
            "n_hard_issues": n_hard_issues,
            "n_warnings": n_warnings,
            "burnin_status": bi_status,
            "dt_halving_status": dt_status,
            "n_tension_high": n_tens_high,
            "n_tension_moderate": n_tens_mod,
            "n_mislabeled_pd": n_mislabeled,
            "ordering_status": ord_status,
            "sweeps_status": sw_status,
            "holdout_decomp_status": ho_decomp_status,
            "validation_guard_status": val_guard_status,
        },
        "burnin": burnin_block,
        "dt_halving": dt_halving_block,
        "prior_tension": prior_tension_block,
        "parameter_ordering": ordering_block,
        "contracted_sweeps": sweeps_block,
        "provenance": provenance_block,
        "holdout_decomposition": holdout_decomp_block,
        "validation_guard": validation_guard_block,
    }


def _resolve_holdout_seal(
    app_dir: Path,
    log_dir: Path | None,
    seal_ledger: dict[str, Any] | None,
) -> tuple[str, bool, int, bool]:
    """Fail-closed, conflict-safe holdout seal resolution.

    Returns `(seal_status, currently_sealed, holdout_looks, allow_holdout)`.
    - Trusts an explicitly passed in-memory `seal_ledger` from `V3Orchestrator`.
    - For disk-discovered workspaces, distinguishes missing vs invalid/truncated JSON, fails closed on
      any invalid or conflicting sealed signal, and never lets agent-writable `holdout_seal_audit.json`
      unlock a workspace when host `log_dir` exists.
    """
    unlock_statuses = ("unlocked", "not_configured", "literature_only")
    sealed_statuses = ("sealed", "partially_sealed", "unknown")

    if isinstance(seal_ledger, dict) and seal_ledger:
        st = str(seal_ledger.get("seal_status") or "").strip().lower() or "sealed"
        if "currently_sealed" in seal_ledger and seal_ledger.get("configured", True):
            cs = bool(seal_ledger["currently_sealed"])
        else:
            cs = st not in unlock_statuses
        if st in sealed_statuses:
            cs = True
        lf = _to_float(seal_ledger.get("holdout_looks"))
        looks = int(round(lf)) if lf is not None else 0
        return st, cs, looks, (not cs) and (st in unlock_statuses)

    out_dir = app_dir / "output"
    if app_dir.is_symlink() or out_dir.is_symlink():
        return "sealed", True, 0, False
    if log_dir is not None and log_dir.is_symlink():
        return "sealed", True, 0, False

    led_st, led_obj = _read_json_status(log_dir / "holdout_seal_ledger.json") if (log_dir is not None and log_dir.is_dir()) else ("missing", None)
    meta_st, meta_obj = _read_json_status(log_dir / "v3_run_meta.json") if (log_dir is not None and log_dir.is_dir()) else ("missing", None)
    aud_st, aud_obj = _read_json_status(out_dir / "holdout_seal_audit.json") if out_dir.is_dir() else ("missing", None)

    # Fail closed on ANY malformed/truncated/symlinked seal file
    if "invalid" in (led_st, meta_st, aud_st):
        return "sealed", True, 0, False

    led = led_obj if isinstance(led_obj, dict) else {}
    meta = meta_obj if isinstance(meta_obj, dict) else {}
    aud = aud_obj if isinstance(aud_obj, dict) else {}

    # Fail closed if ANY present source signals sealed / partially_sealed / unknown
    for src in (led, meta, aud):
        if not src:
            continue
        s_status = str(src.get("seal_status") or "").strip().lower()
        if s_status in sealed_statuses:
            lf = _to_float(_first_not_none(led.get("holdout_looks"), meta.get("holdout_looks"), aud.get("holdout_looks")))
            return s_status, True, (int(round(lf)) if lf is not None else 0), False
        if src.get("currently_sealed") is True and src.get("configured", True):
            lf = _to_float(_first_not_none(led.get("holdout_looks"), meta.get("holdout_looks"), aud.get("holdout_looks")))
            return (s_status or "sealed"), True, (int(round(lf)) if lf is not None else 0), False

    # Require positive authoritative unlock evidence:
    # - When log_dir exists, host-owned `led` or `meta` MUST explicitly confirm unlock (agent `aud` cannot unlock alone).
    # - When log_dir is omitted (standalone single-app inspection), require explicit unlocked `aud`.
    has_host_dir = log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink()
    if has_host_dir:
        host_src = led if led.get("seal_status") or ("currently_sealed" in led) else meta
        h_status = str(host_src.get("seal_status") or "").strip().lower()
        h_sealed = bool(host_src.get("currently_sealed")) if ("currently_sealed" in host_src and host_src.get("configured", True)) else (h_status not in unlock_statuses)
        lf = _to_float(_first_not_none(led.get("holdout_looks"), meta.get("holdout_looks"), aud.get("holdout_looks")))
        looks = int(round(lf)) if lf is not None else 0
        if (not h_sealed) and (h_status in unlock_statuses):
            return h_status, False, looks, True
        return (h_status or "sealed"), True, looks, False

    a_status = str(aud.get("seal_status") or "").strip().lower()
    a_sealed = bool(aud.get("currently_sealed")) if "currently_sealed" in aud else (a_status not in unlock_statuses)
    lf = _to_float(aud.get("holdout_looks"))
    looks = int(round(lf)) if lf is not None else 0
    if (not a_sealed) and (a_status in unlock_statuses):
        return a_status, False, looks, True
    return (a_status or "sealed"), True, looks, False


def _pooled_split_wape_info(
    series_map: dict[str, Any],
    fit_summary: list[dict[str, Any]],
    split_pred: Any,
    *,
    cal_doc: dict[str, Any] | None = None,
    app_dir: Path | None = None,
    allow_holdout: bool = True,
) -> dict[str, Any]:
    """Compute unit-safe, overlap-free WAPE matching verifier `compute_group_aware_wape` semantics (#546)."""
    rows: list[dict[str, Any]] = []
    for r in fit_summary:
        if r.get("is_diagnostic"):
            continue
        sp = str(r.get("split") or "")
        if not split_pred(sp):
            continue
        ser = series_map.get(r["id"]) or {}
        for pt in _as_list(ser.get("points")):
            if not isinstance(pt, dict) or pt.get("is_missing"):
                continue
            o, m = pt.get("obs"), pt.get("stacked")
            if isinstance(o, (int, float)) and isinstance(m, (int, float)) and math.isfinite(o) and math.isfinite(m):
                row_out: dict[str, Any] = {
                    "split": sp,
                    "metric": r.get("metric"),
                    "stratum": r.get("stratum"),
                    "period": pt.get("period"),
                    "date_start": pt.get("date_start"),
                    "date_end": pt.get("date_end"),
                    "observed": float(o),
                    "modeled": float(m),
                }
                if pt.get("units"):
                    row_out["units"] = pt["units"]
                if pt.get("unit_group"):
                    row_out["unit_group"] = pt["unit_group"]
                if pt.get("scoring_role"):
                    row_out["scoring_role"] = pt["scoring_role"]
                if pt.get("derived_from"):
                    row_out["derived_from"] = pt["derived_from"]
                if pt.get("cadence"):
                    row_out["cadence"] = pt["cadence"]
                if "entered_objective" in pt:
                    row_out["entered_objective"] = pt["entered_objective"]
                elif ser.get("entered_objective") is False:
                    row_out["entered_objective"] = False
                rows.append(row_out)
    stream_meta = redact_stream_metadata_for_sealed(load_stream_metadata(app_dir, cal_doc), allow_holdout=allow_holdout)
    scoring_contract = cal_doc.get("scoring_contract") if isinstance(cal_doc, dict) and isinstance(cal_doc.get("scoring_contract"), dict) else None
    wape_out = compute_group_aware_wape(rows, stream_meta=stream_meta, scoring_contract=scoring_contract)
    # Strip raw row list from JSON payload (keep compact scoring_population + groups + warnings)
    return {k: v for k, v in wape_out.items() if k != "scored_rows"}


def _pooled_split_wape(
    series_map: dict[str, Any],
    fit_summary: list[dict[str, Any]],
    split_pred: Any,
    *,
    cal_doc: dict[str, Any] | None = None,
    app_dir: Path | None = None,
) -> float | None:
    """Compute unit-safe, overlap-free split WAPE matching verifier semantics (#546)."""
    return _pooled_split_wape_info(series_map, fit_summary, split_pred, cal_doc=cal_doc, app_dir=app_dir)["overall_wape"]


def extract_workspace_payload(
    app_dir: Path,
    *,
    log_dir: Path | None = None,
    job_dir: Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract all calibration, weighting, model evolution, tension, debug, and time-series data for one workspace."""
    safe_log_dir = log_dir if (log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink()) else None
    safe_job_dir = job_dir if (job_dir is not None and job_dir.is_dir() and not job_dir.is_symlink()) else None

    seal_status, currently_sealed, holdout_looks, allow_holdout = _resolve_holdout_seal(app_dir, log_dir, seal_ledger)

    cal = _safe_json(app_dir / "output" / "calibration.json")
    meta = _safe_json(safe_log_dir / "v3_run_meta.json") if safe_log_dir is not None else {}
    state = _safe_json(safe_job_dir / "state.json") if safe_job_dir is not None else {}
    cap = _safe_json(safe_job_dir / "cap_projection.json") if safe_job_dir is not None else {}

    ens = cal.get("ensemble_stacking") if isinstance(cal.get("ensemble_stacking"), dict) else {}
    conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else (cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {})
    raw_sc = (cal.get("sampler") or {}).get("convergence") if isinstance(cal.get("sampler"), dict) else None
    samp_conv = raw_sc if isinstance(raw_sc, dict) else {}
    cal_m = cal.get("calibration_method") if isinstance(cal.get("calibration_method"), dict) else {}

    active_stage = str(meta.get("last_checkpoint") or cal.get("stage") or "stage2a")
    if not allow_holdout and _is_post_unlock_stage_name(active_stage):
        active_stage = "stage2a"
    newest_mt = 0.0
    if safe_log_dir is not None:
        logs = _iter_stage_logs(safe_log_dir)
        if not allow_holdout:
            logs = [(mt, p) for mt, p in logs if not _is_post_unlock_stage_name(_stage_name_from_log(p))]
        if logs:
            newest_mt, newest_p = logs[-1]
            active_stage = _stage_name_from_log(newest_p)

    stages = [
        {
            "stage": str(s.get("stage") or ""),
            "seconds": round(float(_to_float(s.get("seconds")) or 0.0), 1),
            "cost_usd": round(float(_to_float(s.get("cost_usd")) or 0.0), 2),
            "rc": s.get("rc"),
            "timed_out": bool(s.get("timed_out")),
        }
        for s in _as_list(meta.get("stages"))
        if isinstance(s, dict) and (allow_holdout or not _is_post_unlock_stage_name(str(s.get("stage") or "")))
    ]
    if active_stage and (not stages or stages[-1]["stage"] != active_stage) and active_stage.startswith("stage") and state.get("state") == "running":
        started_ts = _to_float(state.get("started")) or time.time()
        stages.append({
            "stage": active_stage + " (LIVE)",
            "seconds": round(max(0.0, time.time() - started_ts - sum(x["seconds"] for x in stages)), 0),
            "cost_usd": None, "rc": None, "timed_out": False, "active": True,
        })

    traces = _parse_calib_traces(safe_log_dir)
    for hk in ("H1", "H2", "H3"):
        eh_raw = (conv.get(hk) or {}).get("ess_history") if isinstance(conv.get(hk), dict) else None
        eh = [v for x in eh_raw if (v := _to_float(x)) is not None] if isinstance(eh_raw, list) else []
        if len(eh) >= 2:
            traces.insert(0, {
                "kind": "amis", "stage": "calibration.json", "label": f"Final {hk} AMIS (ESS={eh[-1]:.1f})",
                "points": [{"step": i + 1, "n_steps": len(eh), "ess": v, "evals": (i + 1) * 1500, "sec_per_1k": 0.0, "elapsed_s": 0.0} for i, v in enumerate(eh)],
            })

    series_map, fit_summary = _load_fit_series(app_dir, allow_holdout=allow_holdout, cal_doc=cal)
    diag_series, diag_summary, stream_meta_map = load_diagnostic_timeseries(app_dir, allow_holdout=allow_holdout, cal_doc=cal)
    obs_provenance = load_observation_provenance(
        app_dir,
        allow_holdout=allow_holdout,
        fit_series=series_map,
        diag_series=diag_series,
    )
    models = _extract_models_evolution(safe_log_dir, cal, fit_summary)
    lik_weights = _extract_likelihood_weights(cal, fit_summary)
    benchmarks = _extract_benchmarks(cal, series_map=series_map, allow_holdout=allow_holdout)
    data_audit, n_manifest = _build_generic_data_audit(app_dir, cal, fit_summary, benchmarks)
    data_inventory = _extract_data_inventory(app_dir, allow_holdout=allow_holdout, cal=cal)
    try:
        posterior_diag = _extract_posterior_diagnostics(app_dir, cal, allow_holdout=allow_holdout)
    except Exception:
        posterior_diag = {"present": False, "hypothesis_order": [], "hypotheses": {}, "total_flags": 0}
    try:
        model_sources = _extract_model_sources(app_dir, allow_holdout=allow_holdout)
    except Exception:
        model_sources = {"present": False, "files": [], "excluded_while_sealed": 0}
    try:
        policy_quantities = _extract_policy_quantities(app_dir, allow_holdout=allow_holdout)
    except Exception:
        policy_quantities = {"present": False, "redacted_while_sealed": not allow_holdout}
    debug_info = _extract_live_debug(app_dir, safe_log_dir, allow_holdout=allow_holdout)
    try:
        scientific_rigor = _extract_scientific_rigor(
            app_dir,
            cal,
            allow_holdout=allow_holdout,
            log_dir=safe_log_dir,
            verify_cal=debug_info.get("verify_cal"),
            verify_full=debug_info.get("verify_full"),
        )
    except Exception:
        scientific_rigor = {
            "present": False,
            "allow_holdout": bool(allow_holdout),
            "unlocked_sections_redacted": not allow_holdout,
            "summary": {
                "n_issues": 0,
                "burnin_status": "missing",
                "dt_halving_status": "missing",
                "n_tension_high": 0,
                "n_tension_moderate": 0,
                "n_mislabeled_pd": 0,
                "ordering_status": "missing",
                "sweeps_status": "missing",
                "holdout_decomp_status": "sealed" if not allow_holdout else "missing",
                "validation_guard_status": "sealed" if not allow_holdout else "missing",
            },
            "burnin": {"present": False, "per_metric": []},
            "dt_halving": {"present": False, "per_metric": []},
            "prior_tension": {"present": False, "n_total": 0, "n_tension": 0, "n_moderate": 0, "n_mislabeled_pd": 0, "parameters": []},
            "parameter_ordering": {"present": False, "declared_constraints": [], "missing_parameters": [], "verifier_violations": [], "constraints": []},
            "contracted_sweeps": {"present": False, "declared": [], "zero_variance_hits": [], "stage1_contracted": [], "stage1_uncontracted": []},
            "provenance": None,
            "holdout_decomposition": None,
            "validation_guard": None,
        }

    # Post-fitting Cross-Stream Tension Ranking (provenance reported only when explicitly tagged)
    tensions: list[dict[str, Any]] = []
    for r in fit_summary:
        if r["split"].startswith("rolling"):
            continue
        w_val, cov_val = r.get("wape_stacked"), r.get("ci_cov")
        if w_val is None:
            continue
        cov_miss = max(0.0, 0.80 - cov_val) if cov_val is not None else 0.0
        tensions.append({
            "kind": f"Fitted Stream ({r['split']})",
            "item": f"{r['metric']} [{r['stratum']}]",
            "provenance": "Unspecified (verify manifest)",
            "metric_str": f"WAPE={w_val:.2f}" + (f" · 95%CI={100*cov_val:.0f}%" if cov_val is not None else ""),
            "severity": "HIGH" if (w_val >= 0.70 or (cov_val is not None and cov_val < 0.60)) else ("MED" if w_val >= 0.45 else "LOW"),
            "score": round(w_val + 1.5 * cov_miss, 3),
            "note": f"n={r['n_obs']} · bias={r.get('bias')}",
        })
    for b in benchmarks:
        if b.get("role") in ("pivotal_target", "stage1_anchor"):
            continue
        obs, mod = b.get("observed"), _first_not_none(b.get("h1_modeled"), b.get("stacked_modeled"))
        if obs is None or mod is None:
            continue
        rel_err = abs(mod - obs) / max(abs(obs), 1e-6)
        h1_p, h2_p = b.get("h1_pass"), b.get("h2_pass")
        lo_b, hi_b = b.get("obs_low"), b.get("obs_high")
        out_of_obs_ci = (lo_b is not None and hi_b is not None and (mod < min(lo_b, hi_b) or mod > max(lo_b, hi_b)))
        failed = (h1_p is False) or (h2_p is False) or out_of_obs_ci
        explicit_pass = (not failed) and (
            (h1_p is True and h2_p is not False)
            or (h2_p is True and h1_p is not False)
            or (lo_b is not None and hi_b is not None and not out_of_obs_ci)
        )
        if failed:
            note_txt = "FAILED benchmark replay — examine model structure, data regularity, or geographic transferability."
        elif explicit_pass:
            note_txt = "Within reported benchmark interval."
        else:
            note_txt = "Pass/tolerance threshold not recorded — inspect observed vs modeled gap directly."
        sev = "HIGH" if (failed or (not explicit_pass and rel_err >= 0.70)) else ("MED" if rel_err > 0.25 else "LOW")
        mod_lbl = "H1" if b.get("h1_modeled") is not None else "Stacked"
        tensions.append({
            "kind": f"Benchmark ({b['role'] or 'external'})",
            "item": b["label"],
            "provenance": b["provenance"],
            "metric_str": f"obs={obs:.3g} vs {mod_lbl}={mod:.3g}" + (f" (H2={b['h2_modeled']:.3g})" if b.get("h2_modeled") is not None else ""),
            "severity": sev,
            "score": round((1.5 if failed else 0.0) + min(rel_err, 3.0), 3),
            "note": note_txt,
        })
    tensions.sort(key=lambda x: (-x["score"], x["item"]))

    fp = cal.get("fitted_parameters") if isinstance(cal.get("fitted_parameters"), dict) else {}
    param_counts = {str(k): len(v) for k, v in fp.items() if isinstance(v, dict)}
    c_h1 = conv.get("H1") if isinstance(conv.get("H1"), dict) else {}
    c_h2 = conv.get("H2") if isinstance(conv.get("H2"), dict) else {}
    ess_h1, ess_h2 = _to_float(c_h1.get("ess")), _to_float(c_h2.get("ess"))
    rhat_h1, rhat_h2 = _to_float(c_h1.get("rhat_max")), _to_float(c_h2.get("rhat_max"))
    ess_ov = _to_float(cal.get("ess")) or _to_float(samp_conv.get("ess_min")) or (min(v for v in (ess_h1, ess_h2) if v is not None) if any(v is not None for v in (ess_h1, ess_h2)) else None)
    rhat_ov = _to_float(cal.get("rhat_max")) or _to_float(samp_conv.get("rhat_max")) or (max(v for v in (rhat_h1, rhat_h2) if v is not None) if any(v is not None for v in (rhat_h1, rhat_h2)) else None)
    started, hb = _to_float(state.get("started")), _to_float(state.get("heartbeat"))
    tot_sec = _to_float(meta.get("total_seconds"))
    elapsed_h = round(((hb or time.time()) - started) / 3600.0, 2) if started else (round(tot_sec / 3600.0, 2) if tot_sec else None)

    vcal_km = (debug_info.get("verify_cal") or {}).get("key_metrics") or {}
    train_wape_info = _pooled_split_wape_info(
        series_map, fit_summary, lambda sp: sp.lower() in ("train", "fit", "calibration", "in_sample"),
        cal_doc=cal, app_dir=app_dir, allow_holdout=allow_holdout,
    )
    roll_wape_info = _pooled_split_wape_info(
        series_map, fit_summary, lambda sp: sp.lower().startswith(("rolling", "ro_", "cv", "backtest")),
        cal_doc=cal, app_dir=app_dir, allow_holdout=allow_holdout,
    )
    train_wape_ov = _to_float(vcal_km.get("train_wape"))
    roll_wape_ov = _to_float(vcal_km.get("rolling_origin_wape"))
    if train_wape_ov is None:
        train_wape_ov = train_wape_info["overall_wape"]
    if roll_wape_ov is None:
        roll_wape_ov = roll_wape_info["overall_wape"]

    run_id = safe_job_dir.name if safe_job_dir is not None else app_dir.parent.name
    return {
        "job_id": run_id,
        "title": title or run_id,
        "vm_state": state.get("state") or meta.get("status") or ("sealed" if currently_sealed else "completed"),
        "elapsed_hours": elapsed_h,
        "vm_cost_usd": _to_float(cap.get("usd")),
        "vm_cap_usd": _to_float(cap.get("cap_usd")),
        "llm_cost_usd": _to_float(meta.get("total_cost_usd")),
        "active_stage": active_stage,
        "last_sync_epoch": round(newest_mt, 1) if newest_mt else None,
        "last_sync_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(newest_mt)) if newest_mt else time.strftime("%Y-%m-%d %H:%M:%S"),
        "seal_status": seal_status,
        "holdout_looks": holdout_looks,
        "param_counts": param_counts,
        "ess_summary": {"H1": ess_h1, "H2": ess_h2, "overall": ess_ov},
        "rhat_summary": {"H1": rhat_h1, "H2": rhat_h2, "overall": rhat_ov},
        "wape_summary": {"train": train_wape_ov, "rolling": roll_wape_ov},
        "wape_scoring_audit": {
            "train": train_wape_info,
            "rolling": roll_wape_info,
        },
        "calibration_method": {
            "sampler": cal_m.get("sampler") or ((cal.get("sampler") or {}).get("method") if isinstance(cal.get("sampler"), dict) else None) or "Bayesian calibration",
            "likelihood": cal_m.get("likelihood") or "",
            "n_train_obs": cal_m.get("n_train_obs") or cal.get("n_train_obs"),
        },
        "ensemble_stacking": {
            "weights": ens.get("weights") if isinstance(ens.get("weights"), dict) else {},
            "regularized_weights": ens.get("regularized_weights") if isinstance(ens.get("regularized_weights"), dict) else {},
            "pseudo_bma_weights": ens.get("pseudo_bma_weights") if isinstance(ens.get("pseudo_bma_weights"), dict) else {},
            "member_lpd": ens.get("member_lpd") if isinstance(ens.get("member_lpd"), dict) else {},
            "stacked_lpd": _to_float(ens.get("stacked_lpd")),
            "effective_n_models": _to_float(ens.get("effective_n_models")),
            "ensemble_mode": ens.get("ensemble_mode") or "unknown",
            "stacking_reliability": ens.get("stacking_reliability") or "unknown",
            "method": ens.get("method") or "",
            "benchmark_pass_rates": ens.get("benchmark_pass_rates") if isinstance(ens.get("benchmark_pass_rates"), dict) else {},
        },
        "stages": stages,
        "traces": traces,
        "models": models,
        "likelihood_weights": lik_weights,
        "data_audit": data_audit,
        "data_inventory": data_inventory,
        "benchmarks": benchmarks,
        "tensions": tensions[:25],
        "tensions_total": len(tensions),
        "manifest_file_count": n_manifest,
        "fit_summary": fit_summary,
        "fit_series": series_map,
        "diagnostic_timeseries": {
            "present": bool(diag_series),
            "series": diag_series,
            "summary": diag_summary,
            "stream_metadata": redact_stream_metadata_for_sealed(stream_meta_map, allow_holdout=allow_holdout),
            "legacy_recorded_resolution_only": (not bool(diag_series)) and (not bool(stream_meta_map)),
        },
        "observation_provenance": obs_provenance,
        "posterior": posterior_diag,
        "scientific_rigor": scientific_rigor,
        "model_sources": model_sources,
        "policy": policy_quantities,
        "debug": debug_info,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Calibration, Model Evolution &amp; Weighting Dashboard</title>
<style>
  :root { --bg:#f6f8fb; --card:#fff; --ink:#0f172a; --muted:#64748b; --border:#e2e8f0; --accent:#2563eb; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; background:var(--bg); color:var(--ink); line-height:1.45; }
  header { background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%); color:#fff; padding:18px 28px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px; border-bottom:3px solid var(--accent); }
  header h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.02em; }
  header .sub { font-size:12.5px; color:#cbd5e1; margin-top:3px; }
  .run-tabs { display:flex; gap:8px; flex-wrap:wrap; }
  .run-tab { background:rgba(255,255,255,0.1); color:#e2e8f0; border:1px solid rgba(255,255,255,0.2); padding:8px 14px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }
  .run-tab.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  main { max-width:1400px; margin:0 auto; padding:20px 24px 48px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(185px,1fr)); gap:12px; margin-bottom:18px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:13px 15px; }
  .kpi .lbl { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); font-weight:600; }
  .kpi .val { font-size:19px; font-weight:700; margin-top:4px; }
  .kpi .meta { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:18px; }
  @media (max-width:980px) { .grid-2 { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:18px; }
  .card h2 { margin:0 0 4px; font-size:15.5px; font-weight:700; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  .card .desc { font-size:12.5px; color:var(--muted); margin:0 0 12px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap; }
  .pill-ok { background:#dcfce7; color:#166534; } .pill-warn { background:#fef3c7; color:#92400e; }
  .pill-bad { background:#fee2e2; color:#991b1b; } .pill-blue { background:#dbeafe; color:#1e40af; }
  .pill-gray { background:#f1f5f9; color:#475569; } .pill-purple { background:#ede9fe; color:#5b21b6; }
  .prov-box { background:#f8fafc; border:1px solid var(--border); border-left:3px solid #7c3aed; border-radius:8px; padding:11px 14px; margin-top:10px; font-size:12px; }
  .prov-box.stale { border-left-color:#dc2626; background:#fef2f2; }
  .prov-box.gap { border-left-color:#d97706; background:#fffbeb; }
  .obs-chip { display:inline-flex; align-items:center; gap:4px; background:#eff6ff; border:1px solid #bfdbfe; color:#1e40af; border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600; cursor:pointer; margin:2px 4px 2px 0; }
  .obs-chip:hover { background:#dbeafe; border-color:#2563eb; }
  .obs-chip.stale { background:#fee2e2; border-color:#fca5a5; color:#991b1b; }
  .obs-chip.excl { background:#f1f5f9; border-color:#cbd5e1; color:#475569; cursor:default; }
  .controls { display:flex; flex-wrap:wrap; gap:10px 14px; align-items:center; margin-bottom:12px; padding:10px 12px; background:#f8fafc; border:1px solid var(--border); border-radius:8px; font-size:12.5px; }
  .controls label { display:inline-flex; align-items:center; gap:5px; font-weight:600; color:#334155; }
  .controls select { padding:4px 8px; border-radius:6px; border:1px solid #cbd5e1; background:#fff; font-size:12.5px; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--border); vertical-align:top; }
  th { background:#f8fafc; font-weight:600; color:#334155; font-size:11px; text-transform:uppercase; letter-spacing:0.03em; }
  tr.clickable { cursor:pointer; } tr.selected td { background:#eff6ff !important; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .bar-stack { display:flex; height:25px; border-radius:7px; overflow:hidden; background:#e2e8f0; margin:6px 0 8px; }
  .bar-seg { display:flex; align-items:center; justify-content:center; color:#fff; font-size:11px; font-weight:700; white-space:nowrap; overflow:hidden; padding:0 6px; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:#334155; margin:6px 0 10px; }
  .legend-item { display:inline-flex; align-items:center; gap:5px; }
  .swatch { width:11px; height:11px; border-radius:3px; display:inline-block; }
  .svg-wrap { position:relative; width:100%; overflow-x:auto; }
  .tooltip { position:fixed; pointer-events:none; background:rgba(15,23,42,0.95); color:#fff; padding:8px 10px; border-radius:7px; font-size:12px; line-height:1.4; box-shadow:0 4px 12px rgba(0,0,0,0.25); z-index:9999; display:none; max-width:300px; }
  .note-box { background:#eff6ff; border-left:3px solid var(--accent); padding:9px 12px; border-radius:6px; font-size:12.5px; color:#1e3a8a; margin-top:10px; }
  .stage-bar-row { display:grid; grid-template-columns:230px 1fr 125px; gap:10px; align-items:center; margin-bottom:6px; font-size:12px; }
  .stage-track { background:#f1f5f9; height:18px; border-radius:4px; overflow:hidden; }
  .stage-fill { height:100%; border-radius:4px; }
  .scroll-tbl { max-height:360px; overflow-y:auto; border:1px solid var(--border); border-radius:8px; }
  .small-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(275px,1fr)); gap:12px; margin-bottom:14px; }
  .mini-card { border:1px solid var(--border); border-radius:9px; padding:10px 11px; background:#fcfdff; cursor:pointer; }
  .mini-card:hover { border-color:var(--accent); } .mini-card.selected { border-color:var(--accent); background:#eff6ff; }
  .mini-hdr { display:flex; justify-content:space-between; align-items:baseline; font-size:12px; font-weight:700; margin-bottom:4px; gap:6px; }
  .mini-sub { font-size:11px; color:var(--muted); font-weight:500; }
  .subtabs { display:flex; gap:8px; margin-bottom:16px; border-bottom:2px solid var(--border); padding-bottom:8px; }
  .subtab { background:#fff; border:1px solid var(--border); color:#334155; padding:7px 14px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .subtab.active { background:#0f172a; color:#fff; border-color:#0f172a; }
  .search-inp { padding:5px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:12.5px; min-width:230px; }
  .col-chip { display:inline-block; background:#f1f5f9; color:#334155; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.5px; padding:1px 5px; border-radius:4px; margin:1px 2px 1px 0; }
  a.src-link { color:var(--accent); text-decoration:none; word-break:break-all; font-size:11.5px; }
  a.src-link:hover { text-decoration:underline; }
  pre.forensics { background:#0f172a; color:#e2e8f0; padding:14px; border-radius:8px; font-size:11.5px; overflow-x:auto; max-height:420px; white-space:pre-wrap; }
  .live-bar { display:none; align-items:center; gap:8px; flex-wrap:wrap; background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.18); padding:6px 10px; border-radius:8px; font-size:12px; color:#e2e8f0; }
  .live-bar.visible { display:flex; }
  .live-dot { width:9px; height:9px; border-radius:50%; background:#22c55e; display:inline-block; box-shadow:0 0 0 0 rgba(34,197,94,0.7); animation:livePulse 1.8s infinite; }
  .live-dot.paused { background:#f59e0b; animation:none; }
  .live-dot.err { background:#ef4444; animation:none; }
  @keyframes livePulse { 0%{box-shadow:0 0 0 0 rgba(34,197,94,0.7)} 70%{box-shadow:0 0 0 7px rgba(34,197,94,0)} 100%{box-shadow:0 0 0 0 rgba(34,197,94,0)} }
  .live-btn { background:rgba(255,255,255,0.14); color:#fff; border:1px solid rgba(255,255,255,0.22); border-radius:6px; padding:3px 9px; font-size:11.5px; font-weight:600; cursor:pointer; }
  .live-btn:hover { background:rgba(255,255,255,0.24); }
  .live-sel { background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.25); border-radius:6px; padding:2px 6px; font-size:11.5px; }
  .console-tail { background:#0f172a; color:#e2e8f0; border-radius:8px; padding:10px 12px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; max-height:380px; overflow-y:auto; }
  .ev-row { display:flex; gap:8px; align-items:flex-start; padding:3px 0; border-bottom:1px solid rgba(148,163,184,0.12); word-break:break-word; }
  .ev-tag { flex:0 0 auto; font-size:10px; font-weight:700; padding:1px 6px; border-radius:4px; background:#334155; color:#e2e8f0; min-width:50px; text-align:center; }
  .ev-tag.TOOL, .ev-tag.CMD { background:#1d4ed8; color:#dbeafe; }
  .ev-tag.CALIB { background:#0f766e; color:#ccfbf1; }
  .ev-tag.WARN { background:#991b1b; color:#fee2e2; }
  .ev-tag.RESULT, .ev-tag.DONE { background:#166534; color:#dcfce7; }
  .ev-tag.MSG { background:#6d28d9; color:#ede9fe; }
  .metric-chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
  .metric-chip { background:#f8fafc; border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:11.5px; }
  .fail-list { margin:8px 0 0; padding-left:18px; font-size:12px; color:#991b1b; }
  .fail-list li { margin-bottom:4px; }
  .warn-list { margin:8px 0 0; padding-left:18px; font-size:12px; color:#92400e; }
  .warn-list li { margin-bottom:4px; }
  .subtabs { display:flex; gap:7px; flex-wrap:wrap; margin-bottom:16px; border-bottom:2px solid var(--border); padding-bottom:8px; }
  .mode-pills { display:inline-flex; gap:4px; background:#e2e8f0; padding:3px; border-radius:7px; }
  .mode-pill { border:none; background:transparent; color:#334155; padding:4px 10px; border-radius:5px; font-size:12px; font-weight:600; cursor:pointer; }
  .mode-pill.active { background:#fff; color:#0f172a; box-shadow:0 1px 2px rgba(15,23,42,0.12); }
  .dl-btn { background:#fff; color:#334155; border:1px solid #cbd5e1; border-radius:6px; padding:4px 9px; font-size:11.5px; font-weight:600; cursor:pointer; }
  .dl-btn:hover { border-color:var(--accent); color:var(--accent); }
  .diag-bad { color:#b91c1c; font-weight:700; }
  .diag-warn { color:#b45309; font-weight:700; }
  .diag-muted { color:#64748b; }
  .warn-banner { background:#fef3c7; border:1px solid #f59e0b; color:#92400e; padding:10px 14px; border-radius:8px; font-size:12.5px; margin-bottom:14px; }
  .code-shell { background:#0f172a; color:#e2e8f0; border-radius:8px; overflow:auto; max-height:620px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; line-height:1.48; }
  .code-tbl { width:100%; border-collapse:collapse; font-family:inherit; font-size:inherit; }
  .code-tbl td { border:none; padding:1px 10px; vertical-align:top; white-space:pre; }
  .code-ln { width:48px; text-align:right; color:#64748b; user-select:none; border-right:1px solid rgba(148,163,184,0.2) !important; }
  .file-pills { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }
  .file-pill { background:#f8fafc; border:1px solid var(--border); color:#334155; padding:5px 10px; border-radius:7px; font-size:12px; font-weight:600; cursor:pointer; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .file-pill.active { background:#0f172a; color:#fff; border-color:#0f172a; }
  .param-chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
  .param-chip { display:inline-flex; align-items:center; gap:5px; background:#f8fafc; border:1px solid var(--border); padding:4px 8px; border-radius:6px; font-size:11.5px; cursor:pointer; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .param-chip.checked { background:#eff6ff; border-color:#2563eb; color:#1e40af; font-weight:600; }
  .role-bar { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Calibration, Model Evolution &amp; Diagnostics Microscope</h1>
    <div class="sub" id="header-sub">Loading...</div>
  </div>
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
    <div class="live-bar" id="live-bar">
      <span class="live-dot" id="live-dot"></span>
      <b id="live-label">LIVE</b>
      <button class="live-btn" id="live-toggle">Pause</button>
      <button class="live-btn" id="live-refresh">Refresh</button>
      <select class="live-sel" id="live-interval" title="Auto-refresh interval">
        <option value="5000">5s</option>
        <option value="15000">15s</option>
        <option value="30000">30s</option>
        <option value="60000">60s</option>
      </select>
      <span id="live-updated" style="color:#cbd5e1;font-size:11.5px"></span>
    </div>
    <button class="live-btn" id="copy-link-btn" title="Copy deep link to current run &amp; tab">Copy Link</button>
    <div class="run-tabs" id="run-tabs"></div>
  </div>
</header>
<main id="app"></main>
<div class="tooltip" id="tooltip"></div>
<script>
const DATA = __PAYLOAD_JSON__;
const LIVE_MODE = __LIVE_MODE__;
let POLL_MS = __POLL_MS__;
let livePaused = false;
let liveTimer = null;
let liveInFlight = false;
let livePendingForce = false;
let liveAbort = null;
let liveLastErr = "";
let liveLastOkAt = "";
const COLORS = ["#2563eb","#0d9488","#ea580c","#7c3aed","#d97706","#db2777","#0891b2","#4f46e5"];
const VALID_SUBVIEWS = ["calib","posterior","rigor","data","model","policy","debug"];
const tip = document.getElementById("tooltip");
let currentTab = DATA.runs.length ? DATA.runs[0].job_id : "";
let currentSubView = "calib";
let deepLinkNotice = "";
const dvUiByRun = {};
const fitUiByRun = {};
const postUiByRun = {};
const modelUiByRun = {};
const policyUiByRun = {};
const openDetailsState = {};
function fmt(v,d=3){ return (v===null||v===undefined||Number.isNaN(Number(v)))?"—":Number(v).toFixed(d); }
function fmtSig(v){ if(v===null||v===undefined||!Number.isFinite(Number(v))) return "—"; const x=Number(v); const ax=Math.abs(x); if(ax===0) return "0"; if(ax>=1000||ax<0.001) return x.toExponential(2); if(ax>=100) return x.toFixed(1); if(ax>=10) return x.toFixed(2); return x.toFixed(3); }
function fmtPct(v){ return (v===null||v===undefined||Number.isNaN(Number(v)))?"—":(Number(v)*100).toFixed(1)+"%"; }
function fmtAge(sec){ if(sec===null||sec===undefined||Number.isNaN(sec)) return "—"; const s=Math.max(0,Math.round(Number(sec))); if(s<60) return s+"s"; const m=Math.floor(s/60), r=s%60; if(m<60) return m+"m "+r+"s"; const h=Math.floor(m/60); return h+"h "+(m%60)+"m"; }
function esc(s){ return String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;"); }
function arrMin(a, init){ let m=(init!==undefined?init:Infinity); for(let i=0;i<a.length;i++){ const v=a[i]; if(v!=null&&Number.isFinite(v)&&v<m) m=v; } return Number.isFinite(m)?m:0; }
function arrMax(a, init){ let m=(init!==undefined?init:-Infinity); for(let i=0;i<a.length;i++){ const v=a[i]; if(v!=null&&Number.isFinite(v)&&v>m) m=v; } return Number.isFinite(m)?m:0; }
function sampleIndexedPts(pts, maxN){
  const n = pts.length;
  if (n <= maxN) return pts.map((p, i) => ({ p, i }));
  const keep = new Set();
  const step = (n - 1) / (maxN - 1);
  for (let k = 0; k < maxN; k++) keep.add(Math.round(k * step));
  let oobAdded = 0, gapAdded = 0;
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    if (!p || keep.has(i)) continue;
    if (p.out_of_band && oobAdded < 200) { keep.add(i); oobAdded++; }
    else if ((p.is_missing || p.obs == null) && gapAdded < 200) { keep.add(i); gapAdded++; }
  }
  return Array.from(keep).sort((a, b) => a - b).map(i => ({ p: pts[i], i }));
}
function downloadSvgFrom(containerId, filename){
  const host = document.getElementById(containerId);
  const svg = host ? host.querySelector("svg") : null;
  if (!svg) return;
  const clone = svg.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const blob = new Blob([new XMLSerializer().serializeToString(clone)], {type:"image/svg+xml;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename || "chart.svg";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function resolveInitialDeepLink(){
  try {
    const sp = new URLSearchParams(window.location.search || "");
    const t = (sp.get("tab") || "").trim().toLowerCase();
    if (VALID_SUBVIEWS.includes(t)) currentSubView = t;
    const rq = (sp.get("run") || "").trim();
    if (!rq || !DATA.runs.length) return;
    if (rq === "compare" && DATA.runs.length > 1) { currentTab = "compare"; return; }
    const exact = DATA.runs.filter(r => r.job_id === rq || r.title === rq);
    if (exact.length === 1) { currentTab = exact[0].job_id; return; }
    const low = rq.toLowerCase();
    const sub = DATA.runs.filter(r => (r.job_id || "").toLowerCase().includes(low) || (r.title || "").toLowerCase().includes(low));
    if (sub.length === 1) { currentTab = sub[0].job_id; return; }
    if (sub.length > 1) {
      deepLinkNotice = `Deep link ?run=${rq} is ambiguous (${sub.length} runs matched: ${sub.slice(0,4).map(r=>r.job_id).join(", ")}). Showing default run — pass a unique run ID.`;
    } else {
      deepLinkNotice = `Deep link ?run=${rq} matched 0 runs in this scope. Showing default run.`;
    }
  } catch(_e) {}
}
function syncUrlState(){
  try {
    if (!window.history || !window.history.replaceState) return;
    if (window.location.protocol !== "http:" && window.location.protocol !== "https:") return;
    const u = new URL(window.location.href);
    if (currentTab) u.searchParams.set("run", currentTab);
    if (currentSubView && currentTab !== "compare") u.searchParams.set("tab", currentSubView);
    else u.searchParams.delete("tab");
    window.history.replaceState(null, "", u.toString());
  } catch(_e) {}
}
function bindCopyLink(){
  const btn = document.getElementById("copy-link-btn");
  if (!btn) return;
  btn.onclick = () => {
    syncUrlState();
    let targetUrl = window.location.href;
    try {
      const u = new URL(window.location.href);
      if (currentTab) u.searchParams.set("run", currentTab);
      if (currentSubView && currentTab !== "compare") u.searchParams.set("tab", currentSubView);
      targetUrl = u.toString();
    } catch(_e) {}
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(targetUrl).then(() => {
        const old = btn.textContent; btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = old; }, 1400);
      }).catch(() => {});
    }
  };
}
let _TIPS = [];
function addTip(lines){ _TIPS.push(lines); return _TIPS.length - 1; }
function showTip(e, idx){
  const lines = _TIPS[idx];
  if (!lines) { tip.style.display="none"; return; }
  tip.textContent = "";
  lines.forEach(item => {
    const row = document.createElement("div");
    if (typeof item === "string") { row.textContent = item; }
    else {
      if (item.label) {
        const sp = document.createElement("span");
        if (item.color) sp.style.color = item.color;
        if (item.bold) sp.style.fontWeight = "700";
        sp.textContent = item.label;
        row.appendChild(sp);
      }
      if (item.text) {
        const sp2 = document.createElement("span");
        if (item.bold && !item.label) sp2.style.fontWeight = "700";
        sp2.textContent = item.text;
        row.appendChild(sp2);
      }
    }
    tip.appendChild(row);
  });
  tip.style.display="block";
  tip.style.left=Math.min(e.clientX+14,window.innerWidth-315)+"px";
  tip.style.top=Math.min(e.clientY+14,window.innerHeight-160)+"px";
}
function hideTip(){ tip.style.display="none"; }
document.addEventListener("mousemove", e => {
  const el = e.target && e.target.closest ? e.target.closest("[data-tip-idx]") : null;
  if (el) showTip(e, Number(el.getAttribute("data-tip-idx")));
  else hideTip();
});
document.addEventListener("mouseleave", hideTip);

function renderTabs(){
  document.getElementById("header-sub").textContent=`Scope: ${DATA.sweep_name} · Generated: ${DATA.generated_at}`;
  const box=document.getElementById("run-tabs"); box.innerHTML="";
  DATA.runs.forEach(r=>{ const b=document.createElement("button"); b.className="run-tab"+(currentTab===r.job_id?" active":""); b.textContent=r.title; b.onclick=()=>{currentTab=r.job_id;deepLinkNotice="";syncUrlState();render();}; box.appendChild(b); });
  if(DATA.runs.length>1){ const b=document.createElement("button"); b.className="run-tab"+(currentTab==="compare"?" active":""); b.textContent="Side-by-Side Comparison"; b.onclick=()=>{currentTab="compare";deepLinkNotice="";syncUrlState();render();}; box.appendChild(b); }
}

function makeLineChartSVG(seriesList, opts){
  const W=opts.width||620, H=opts.height||250, pad={l:54,r:18,t:18,b:36}, iw=W-pad.l-pad.r, ih=H-pad.t-pad.b;
  let xs=[], ys=[];
  seriesList.forEach(s=>s.pts.forEach(p=>{ if(Number.isFinite(p.x)&&Number.isFinite(p.y)){xs.push(p.x);ys.push(p.y);} }));
  if(opts.yRefs) opts.yRefs.forEach(r=>ys.push(r.y));
  if(!xs.length||!ys.length) return `<div style="padding:24px;color:#64748b;font-size:13px;">No trajectory points logged yet.</div>`;
  let xmin=arrMin(xs), xmax=arrMax(xs); if(xmin===xmax){xmin-=1;xmax+=1;}
  let ymin=opts.ymin!==undefined?opts.ymin:arrMin(ys), ymax=opts.ymax!==undefined?opts.ymax:arrMax(ys);
  if(opts.logY){ ymin=Math.max(0.5,ymin); ymax=Math.max(ymax*1.15,ymin*2); } else { const sp=ymax-ymin||1; if(opts.ymin===undefined) ymin=Math.max(0,ymin-0.05*sp); ymax+=0.08*sp; }
  const sx=x=>pad.l+((x-xmin)/(xmax-xmin))*iw;
  const sy=y=>opts.logY ? pad.t+ih-((Math.log10(Math.max(y,ymin))-Math.log10(ymin))/(Math.log10(ymax)-Math.log10(ymin)))*ih : pad.t+ih-((y-ymin)/(ymax-ymin))*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){
    const f=i/4, v=opts.logY?Math.pow(10,Math.log10(ymin)+f*(Math.log10(ymax)-Math.log10(ymin))):ymin+f*(ymax-ymin), yy=sy(v);
    svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/>`;
    svg+=`<text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${v>=100?Math.round(v):v.toFixed(v<2?2:1)}</text>`;
  }
  for(let i=0;i<=4;i++){ const v=xmin+(i/4)*(xmax-xmin); svg+=`<text x="${sx(v)}" y="${H-12}" text-anchor="middle" font-size="10.5" fill="#64748b">${Math.round(v)}</text>`; }
  svg+=`<text x="${pad.l+iw/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#475569">${esc(opts.xLabel||"")}</text>`;
  (opts.yRefs||[]).forEach(ref=>{ if(ref.y>=ymin&&ref.y<=ymax){ const yy=sy(ref.y); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="${ref.color}" stroke-dasharray="5,4" stroke-width="1.4"/><text x="${W-pad.r-4}" y="${yy-4}" text-anchor="end" font-size="10" font-weight="600" fill="${ref.color}">${esc(ref.label)}</text>`; }});
  seriesList.forEach((s,idx)=>{
    const col=s.color||COLORS[idx%COLORS.length];
    svg+=`<path d="${s.pts.map((p,i)=>`${i===0?"M":"L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.1"/>`;
    s.pts.forEach(p=>{ const tid=addTip(p.tipLines||[`${s.name}: (${p.x}, ${fmt(p.y,2)})`]); svg+=`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.3" fill="${col}" stroke="#fff" data-tip-idx="${tid}" style="cursor:pointer"/>`; });
  });
  return svg+`</svg>`;
}

function makeModelEvolutionSVG(models){
  const valid=models.filter(m=>m.train_wape!==null||m.rolling_wape!==null);
  if(!valid.length) return `<div style="padding:18px;color:#64748b">No model metrics available yet.</div>`;
  const W=720,H=250,pad={l:50,r:20,t:20,b:66},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const vals=[]; valid.forEach(m=>{ if(m.train_wape!=null) vals.push(Math.min(m.train_wape,4)); if(m.rolling_wape!=null) vals.push(Math.min(m.rolling_wape,4)); if(m.persistence_wape!=null) vals.push(m.persistence_wape); });
  const ymax=arrMax(vals,1)*1.12, sy=v=>pad.t+ih-(Math.min(v,ymax)/ymax)*ih, gw=iw/valid.length, bw=Math.min(22,Math.max(8,gw*0.34));
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const v=(i/4)*ymax, yy=sy(v); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-6}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${v.toFixed(2)}</text>`; }
  const pers=valid.find(m=>m.persistence_wape!=null)?.persistence_wape;
  if(pers!=null&&pers<=ymax){ const yy=sy(pers); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/><text x="${W-pad.r-4}" y="${yy-4}" text-anchor="end" font-size="10" font-weight="600" fill="#dc2626">Persistence WAPE = ${pers.toFixed(2)}</text>`; }
  valid.forEach((m,i)=>{
    const cx=pad.l+(i+0.5)*gw;
    if(m.train_wape!=null){ const y=sy(m.train_wape), tid=addTip([{text:String(m.id),bold:true},`Train WAPE: ${fmt(m.train_wape,3)}`]); svg+=`<rect x="${(cx-bw-1.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1,pad.t+ih-y).toFixed(1)}" rx="3" fill="#2563eb" data-tip-idx="${tid}" style="cursor:pointer"/>`; }
    if(m.rolling_wape!=null){ const y=sy(m.rolling_wape), tid=addTip([{text:String(m.id),bold:true},`Rolling WAPE: ${fmt(m.rolling_wape,3)}`]); svg+=`<rect x="${(cx+1.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1,pad.t+ih-y).toFixed(1)}" rx="3" fill="#0d9488" data-tip-idx="${tid}" style="cursor:pointer"/>`; }
    svg+=`<text x="${cx.toFixed(1)}" y="${H-46}" text-anchor="end" transform="rotate(-30 ${cx.toFixed(1)} ${H-46})" font-size="10.5" fill="${m.winner?'#0f172a':'#475569'}" font-weight="${m.winner?'700':'400'}">${esc(m.id.slice(0,18))}</text>`;
  });
  return svg+`</svg>`;
}

function getSeriesById(run, sid){
  return run?.fit_series?.[sid] || run?.diagnostic_timeseries?.series?.[sid] || null;
}

function lookupObsProvenance(run, series, pt){
  const prov = run?.observation_provenance;
  if (!prov || !series || !pt) return null;
  if (pt.obs_id && prov.observations_by_id && prov.observations_by_id[pt.obs_id]) {
    return prov.observations_by_id[pt.obs_id];
  }
  const fk = `${series.split}|${series.metric}|${series.stratum}|${pt.period}`;
  return prov.observations_by_fit_key?.[fk] || null;
}

function buildCalendarAxis(pts, padL, iw){
  const calPts = (pts || []).filter(p => p && p.is_calendar && p.t_mid != null && Number.isFinite(Number(p.t_mid)));
  const useCal = calPts.length > 0 && calPts.length === (pts || []).length;
  if (!useCal) {
    const n = (pts || []).length;
    const sxIdx = i => padL + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
    const step = Math.max(1, Math.ceil(n / 10));
    const ticks = [];
    for (let i = 0; i < n; i++) {
      if (i % step === 0 || i === n - 1) ticks.push({ x: sxIdx(i), lbl: String(pts[i]?.period || "") });
    }
    return { useCal: false, sxPt: (p, i) => sxIdx(i), sxVal: () => padL, ticks };
  }
  const bounds = [];
  calPts.forEach(p => {
    bounds.push(Number(p.t_mid));
    if (p.t_start != null && Number.isFinite(Number(p.t_start))) bounds.push(Number(p.t_start));
    if (p.t_end != null && Number.isFinite(Number(p.t_end))) bounds.push(Number(p.t_end));
  });
  let tMin = arrMin(bounds), tMax = arrMax(bounds);
  if (!(tMax > tMin)) { tMin -= 0.5; tMax += 0.5; }
  const span = tMax - tMin;
  const sxVal = t => padL + ((Number(t) - tMin) / span) * iw;
  const sxPt = (p, i) => sxVal(p?.t_mid != null ? p.t_mid : tMin);
  const nTicks = Math.min(8, Math.max(3, Math.round(iw / 110)));
  const ticks = [];
  for (let k = 0; k <= nTicks; k++) {
    const tv = tMin + (k / nTicks) * span;
    let lbl = "";
    if (span >= 3.5) {
      lbl = String(Math.round(tv));
    } else {
      const yr = Math.floor(tv);
      const t0Ms = Date.UTC(yr, 0, 1), t1Ms = Date.UTC(yr + 1, 0, 1);
      const dt = new Date(t0Ms + Math.round((tv - yr) * (t1Ms - t0Ms)));
      lbl = `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, "0")}`;
    }
    if (!ticks.length || ticks[ticks.length - 1].lbl !== lbl) {
      ticks.push({ x: sxVal(tv), lbl });
    }
  }
  return { useCal: true, sxPt, sxVal, tMin, tMax, ticks };
}

function makeDigitizedHistSVG(hist){
  if (!hist || !Array.isArray(hist.bin_edges) || !Array.isArray(hist.counts) || hist.bin_edges.length < 2 || !hist.counts.length) return "";
  const edges = hist.bin_edges.map(Number), counts = hist.counts.map(Number);
  const nBins = Math.min(counts.length, edges.length - 1);
  if (nBins <= 0) return "";
  const W = 420, H = 140, pad = { l: 42, r: 14, t: 22, b: 30 }, iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const xMin = edges[0], xMax = edges[nBins], yMax = arrMax(counts, 1) * 1.12;
  const sx = v => pad.l + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * iw;
  const sy = v => pad.t + ih - (Math.max(0, v) / Math.max(yMax, 1e-9)) * ih;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:460px;display:block">`;
  svg += `<text x="${pad.l}" y="14" font-size="10.5" font-weight="700" fill="#5b21b6">Reconstructed from digitized source data (${nBins} bins)</text>`;
  svg += `<line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t+ih}" stroke="#cbd5e1"/>`;
  for (let b = 0; b < nBins; b++) {
    const x0 = sx(edges[b]), x1 = sx(edges[b + 1]), y = sy(counts[b]), h = Math.max(1, pad.t + ih - y);
    const tid = addTip([`Bin [${fmtSig(edges[b])}, ${fmtSig(edges[b + 1])}]`, `Count / density: ${fmtSig(counts[b])}`, "Reconstructed from digitized source"]);
    svg += `<rect x="${(x0 + 0.8).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, x1 - x0 - 1.6).toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="rgba(124,58,237,0.62)" stroke="#5b21b6" stroke-width="0.6" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  }
  [0, Math.floor(nBins / 2), nBins].forEach(idx => {
    const v = edges[Math.min(idx, edges.length - 1)];
    svg += `<text x="${sx(v).toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="9" fill="#64748b">${fmtSig(v)}</text>`;
  });
  svg += `<text x="${pad.l-5}" y="${pad.t+8}" text-anchor="end" font-size="9" fill="#64748b">${fmtSig(yMax)}</text>`;
  svg += `<text x="${pad.l-5}" y="${pad.t+ih}" text-anchor="end" font-size="9" fill="#64748b">0</text></svg>`;
  return svg;
}

function makeMiniChartSVG(series){
  const pts=series?.points||[]; if(!pts.length) return "";
  const W=275,H=108,pad={l:34,r:8,t:8,b:20},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const drawPts = sampleIndexedPts(pts, 180);
  const ys=[];
  for(let k=0;k<drawPts.length;k++){
    const p=drawPts[k].p;
    if(p.obs!=null&&!p.is_missing)ys.push(p.obs);
    if(p.stacked!=null)ys.push(p.stacked);
    if(p.ci_low!=null)ys.push(p.ci_low);
    if(p.ci_high!=null)ys.push(p.ci_high);
  }
  const lo0=arrMin(ys,0), hi0=arrMax(ys,1e-6);
  const sp=(hi0-lo0)||Math.max(Math.abs(hi0),1e-6);
  const ymin=lo0<0?(lo0-0.08*sp):0;
  const ymax=hi0+0.08*sp;
  const ax=buildCalendarAxis(pts, pad.l, iw);
  const sx=(p,i)=>ax.sxPt(p,i);
  const sy=v=>pad.t+ih-((v-ymin)/Math.max(ymax-ymin,1e-12))*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block"><line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t+ih}" stroke="#e2e8f0"/>`;
  if(ymin<0&&ymax>0){ const y0=sy(0); svg+=`<line x1="${pad.l}" y1="${y0.toFixed(1)}" x2="${W-pad.r}" y2="${y0.toFixed(1)}" stroke="#cbd5e1" stroke-dasharray="3,2"/>`; }
  svg+=`<text x="${pad.l-4}" y="${pad.t+9}" text-anchor="end" font-size="8.5" fill="#64748b">${fmtSig(ymax)}</text><text x="${pad.l-4}" y="${pad.t+ih}" text-anchor="end" font-size="8.5" fill="#64748b">${fmtSig(ymin)}</text>`;
  svg+=`<text x="${pad.l}" y="${H-4}" font-size="8.5" fill="#64748b">${esc(pts[0].period)}</text><text x="${W-pad.r}" y="${H-4}" text-anchor="end" font-size="8.5" fill="#64748b">${esc(pts[pts.length-1].period)}</text>`;
  const ci=drawPts.filter(d=>d.p.ci_low!=null&&d.p.ci_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci_low,hi:d.p.ci_high}));
  if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.16)"/>`; }
  else if(ci.length===1){ const r=ci[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="4" stroke-opacity="0.35"/>`; }
  const ci50=drawPts.filter(d=>d.p.ci50_low!=null&&d.p.ci50_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci50_low,hi:d.p.ci50_high}));
  if(ci50.length>=2){ svg+=`<path d="${ci50.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci50.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.28)"/>`; }
  else if(ci50.length===1){ const r=ci50[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="6" stroke-opacity="0.45"/>`; }
  const st=drawPts.filter(d=>d.p.stacked!=null).map(d=>({x:sx(d.p,d.i),v:d.p.stacked}));
  if(st.length>=2) svg+=`<path d="${st.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.v).toFixed(1)}`).join(" ")}" fill="none" stroke="${series?.is_diagnostic?'#7c3aed':'#2563eb'}" stroke-width="1.8" ${series?.is_diagnostic?'stroke-dasharray="4,2"':''}/>`;
  else if(st.length===1) svg+=`<circle cx="${st[0].x.toFixed(1)}" cy="${sy(st[0].v).toFixed(1)}" r="3.0" fill="#2563eb" stroke="#fff" stroke-width="0.8"/>`;
  // Break observed line across missing gaps (checking intermediate unsampled points too!)
  let obsPath = "", prevIdx = -1, nObsDrawn = 0;
  drawPts.forEach(d => {
    const p = d.p;
    if (p.obs != null && !p.is_missing) {
      const xx = sx(p, d.i), yy = sy(p.obs);
      let bridgedGap = false;
      if (prevIdx >= 0 && d.i > prevIdx + 1) {
        for (let m = prevIdx + 1; m < d.i; m++) {
          if (!pts[m] || pts[m].is_missing || pts[m].obs == null) { bridgedGap = true; break; }
        }
      }
      obsPath += (prevIdx >= 0 && !bridgedGap ? " L" : " M") + `${xx.toFixed(1)},${yy.toFixed(1)}`;
      prevIdx = d.i; nObsDrawn++;
    } else {
      prevIdx = -1;
      const mx = sx(p, d.i);
      svg += `<line x1="${mx.toFixed(1)}" y1="${(pad.t+ih-3).toFixed(1)}" x2="${mx.toFixed(1)}" y2="${(pad.t+ih+2).toFixed(1)}" stroke="#d97706" stroke-width="1.4"/>`;
    }
  });
  if (obsPath && nObsDrawn >= 2) svg += `<path d="${obsPath.trim()}" fill="none" stroke="#0f172a" stroke-width="1.15" stroke-opacity="0.75"/>`;
  drawPts.forEach(d => {
    const p = d.p;
    if (p.obs != null && !p.is_missing) {
      const xx = sx(p, d.i), yy = sy(p.obs), oob = !!p.out_of_band;
      if (ax.useCal && p.t_start != null && p.t_end != null && (p.t_end - p.t_start) > 0.08) {
        svg += `<line x1="${ax.sxVal(p.t_start).toFixed(1)}" y1="${yy.toFixed(1)}" x2="${ax.sxVal(p.t_end).toFixed(1)}" y2="${yy.toFixed(1)}" stroke="#475569" stroke-width="1.5" stroke-opacity="0.45"/>`;
      }
      svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="${oob?(nObsDrawn>35?2.2:3.1):(nObsDrawn>35?1.5:2.3)}" fill="${oob?'#dc2626':'#0f172a'}" ${oob?'stroke="#fff" stroke-width="0.7"':''}/>`;
    }
  });
  return svg+`</svg>`;
}

function makeFitExplorerSVG(series, opts, run){
  const pts=series?.points||[]; if(!pts.length) return `<div style="padding:24px;color:#64748b">Select a stream to plot.</div>`;
  const W=940,H=320,pad={l:62,r:22,t:20,b:46},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const drawPts = sampleIndexedPts(pts, 800);
  const rawVals=[];
  for(let k=0;k<pts.length;k++){
    const p=pts[k];
    if(opts.showObs&&p.obs!=null&&!p.is_missing) rawVals.push(p.obs);
    if(opts.showStacked){
      if(p.stacked!=null) rawVals.push(p.stacked);
      if(p.ci_low!=null) rawVals.push(p.ci_low);
      if(p.ci_high!=null) rawVals.push(p.ci_high);
    }
    if(opts.showH1){
      if(p.h1!=null) rawVals.push(p.h1);
      if(p.h1_ci_low!=null) rawVals.push(p.h1_ci_low);
      if(p.h1_ci_high!=null) rawVals.push(p.h1_ci_high);
    }
    if(opts.showH2){
      if(p.h2!=null) rawVals.push(p.h2);
      if(p.h2_ci_low!=null) rawVals.push(p.h2_ci_low);
      if(p.h2_ci_high!=null) rawVals.push(p.h2_ci_high);
    }
    if(p.hypotheses && typeof p.hypotheses === "object"){
      Object.entries(p.hypotheses).forEach(([hk, hv]) => {
        if(hk==="h1"||hk==="h2"||!hv) return;
        if(hv.modeled!=null) rawVals.push(hv.modeled);
      });
    }
  }
  if(!rawVals.length) return `<div style="padding:24px;color:#64748b">No finite points.</div>`;
  let ymin, ymax, sy, tickVal;
  if(opts.logY){
    const pos = rawVals.filter(v => v > 0);
    const minPos = pos.length ? arrMin(pos) : 1e-6;
    const maxPos = pos.length ? arrMax(pos) : 1;
    const floorV = Math.max(1e-12, minPos * 0.5);
    ymin = Math.log10(floorV);
    ymax = Math.log10(Math.max(maxPos * 1.25, floorV * 10));
    sy = v => pad.t + ih - ((Math.log10(Math.max(v, floorV)) - ymin) / Math.max(ymax - ymin, 1e-9)) * ih;
    tickVal = f => Math.pow(10, ymin + f * (ymax - ymin));
  } else if(opts.sqrtY){
    const ty = v => Math.sqrt(Math.max(0, v));
    let maxTy = 0;
    for(let k=0;k<rawVals.length;k++){ const tv=ty(rawVals[k]); if(tv>maxTy) maxTy=tv; }
    ymax = maxTy * 1.08 || 1;
    ymin = 0;
    sy = v => pad.t + ih - (ty(v) / ymax) * ih;
    tickVal = f => Math.pow(f * ymax, 2);
  } else {
    const loVal = arrMin(rawVals, 0), hiVal = arrMax(rawVals);
    const sp = (hiVal - loVal) || Math.max(Math.abs(hiVal), 1e-6);
    ymin = loVal < 0 ? loVal - 0.08 * sp : 0;
    ymax = hiVal + 0.08 * sp;
    sy = v => pad.t + ih - ((v - ymin) / Math.max(ymax - ymin, 1e-12)) * ih;
    tickVal = f => ymin + f * (ymax - ymin);
  }
  const ax = buildCalendarAxis(pts, pad.l, iw);
  const sx = (p, i) => ax.sxPt(p, i);
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const f=i/4, rv=tickVal(f), yy=pad.t+ih-f*ih; svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${fmtSig(rv)}</text>`; }
  if(!opts.logY&&!opts.sqrtY&&ymin<0&&ymax>0){ const y0=sy(0); svg+=`<line x1="${pad.l}" y1="${y0.toFixed(1)}" x2="${W-pad.r}" y2="${y0.toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4,3"/>`; }
  ax.ticks.forEach(t => {
    svg+=`<line x1="${t.x.toFixed(1)}" y1="${pad.t}" x2="${t.x.toFixed(1)}" y2="${pad.t+ih}" stroke="#f1f5f9"/>`;
    svg+=`<text x="${t.x.toFixed(1)}" y="${H-16}" text-anchor="middle" font-size="10.5" fill="#64748b">${esc(t.lbl)}</text>`;
  });
  if(ax.useCal){
    svg+=`<text x="${pad.l}" y="${pad.t-5}" font-size="9.5" fill="#64748b">Shared calendar axis${series?.is_diagnostic?' · Diagnostic prediction (not scored)':''}</text>`;
  }
  if(opts.showStacked){
    const ci=drawPts.filter(d=>d.p.ci_low!=null&&d.p.ci_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci_low,hi:d.p.ci_high}));
    if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="${series?.is_diagnostic?'rgba(124,58,237,0.13)':'rgba(37,99,235,0.14)'}"/>`; }
    else if(ci.length===1){ const r=ci[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="5" stroke-opacity="0.35"/>`; }
    const ci50=drawPts.filter(d=>d.p.ci50_low!=null&&d.p.ci50_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci50_low,hi:d.p.ci50_high}));
    if(ci50.length>=2){ svg+=`<path d="${ci50.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci50.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="${series?.is_diagnostic?'rgba(124,58,237,0.24)':'rgba(37,99,235,0.28)'}"/>`; }
    else if(ci50.length===1){ const r=ci50[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="8" stroke-opacity="0.45"/>`; }
  }
  const addHypCI = (loK, hiK, fillCol) => {
    const band = drawPts.filter(d => d.p[loK] != null && d.p[hiK] != null).map(d => ({ x: sx(d.p, d.i), lo: d.p[loK], hi: d.p[hiK] }));
    if (band.length >= 2) {
      svg += `<path d="${band.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${band.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="${fillCol}"/>`;
    } else if (band.length === 1) {
      svg += `<line x1="${band[0].x.toFixed(1)}" y1="${sy(band[0].lo).toFixed(1)}" x2="${band[0].x.toFixed(1)}" y2="${sy(band[0].hi).toFixed(1)}" stroke="${fillCol}" stroke-width="5"/>`;
    }
  };
  if (opts.showH1) addHypCI("h1_ci_low", "h1_ci_high", "rgba(13,148,136,0.12)");
  if (opts.showH2) addHypCI("h2_ci_low", "h2_ci_high", "rgba(234,88,12,0.12)");

  const addL=(k,c,dash,w)=>{
    if (k === "obs") {
      let path = "", prevIdx = -1, cnt = 0;
      drawPts.forEach(d => {
        if (d.p.obs != null && !d.p.is_missing) {
          let bridgedGap = false;
          if (prevIdx >= 0 && d.i > prevIdx + 1) {
            for (let m = prevIdx + 1; m < d.i; m++) {
              if (!pts[m] || pts[m].is_missing || pts[m].obs == null) { bridgedGap = true; break; }
            }
          }
          path += (prevIdx >= 0 && !bridgedGap ? " L" : " M") + `${sx(d.p,d.i).toFixed(1)},${sy(d.p.obs).toFixed(1)}`;
          prevIdx = d.i; cnt++;
        } else { prevIdx = -1; }
      });
      if (path && cnt >= 2) svg += `<path d="${path.trim()}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
      return;
    }
    const v=drawPts.filter(d=>d.p[k]!=null).map(d=>({x:sx(d.p,d.i),val:d.p[k]}));
    if(v.length>=2) svg+=`<path d="${v.map((r,j)=>`${j===0?"M":"L"}${r.x.toFixed(1)},${sy(r.val).toFixed(1)}`).join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" ${dash?`stroke-dasharray="${dash}"`:""}/>`;
    else if(v.length===1) svg+=`<circle cx="${v[0].x.toFixed(1)}" cy="${sy(v[0].val).toFixed(1)}" r="4.3" fill="${c}" stroke="#fff" stroke-width="1.2"/>`;
  };
  if(opts.showH1) addL("h1","#0d9488","5,3",1.9);
  if(opts.showH2) addL("h2","#ea580c","3,3",1.9);
  // Extra hypotheses beyond H1/H2 (e.g. H3)
  const extraHyps = [...new Set(drawPts.flatMap(d => Object.keys(d.p.hypotheses || {})))].filter(k => k !== "h1" && k !== "h2" && k !== "stacked");
  extraHyps.slice(0, 4).forEach((hk, hi) => {
    const col = COLORS[(hi + 3) % COLORS.length];
    const v = drawPts.filter(d => d.p.hypotheses?.[hk]?.modeled != null).map(d => ({ x: sx(d.p, d.i), val: d.p.hypotheses[hk].modeled }));
    if (v.length >= 2) svg += `<path d="${v.map((r,j)=>`${j===0?"M":"L"}${r.x.toFixed(1)},${sy(r.val).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="1.6" stroke-dasharray="2,3"/>`;
  });
  if(opts.showStacked) addL("stacked", series?.is_diagnostic ? "#7c3aed" : "#2563eb", series?.is_diagnostic ? "6,3" : "", 2.4);
  if(opts.showObs) addL("obs","#0f172a","",1.4);

  const selIdx = (typeof opts.selectedPtIdx === "number" && opts.selectedPtIdx >= 0) ? opts.selectedPtIdx : -1;
  drawPts.forEach(({p,i})=>{
    const oob = !!p.out_of_band;
    const isMiss = !!p.is_missing || p.obs == null;
    const provRec = run ? lookupObsProvenance(run, series, p) : null;
    const xx = sx(p, i);
    const lines=[{text:`Period ${p.period}` + (p.date_start && p.date_end && p.date_start !== p.date_end ? ` (${p.date_start} → ${p.date_end})` : ""),bold:true}];
    if(p.origin || p.horizon) lines.push({label:"Forecast ID: ",text:`${p.origin ? 'origin=' + p.origin : ''}${p.origin && p.horizon ? ' · ' : ''}${p.horizon ? 'horizon=' + p.horizon : ''}`});
    if(isMiss){
      lines.push({label:"Observed: ",color:"#fbbf24",bold:true,text:"MISSING (gap — not reported zero)" + (p.missing_reason ? ` [${p.missing_reason}]` : "")});
    } else {
      const zeroTag = Number(p.obs) === 0 ? " (reported zero)" : "";
      lines.push({label:"Observed: ",color:oob?"#fca5a5":"",text:fmtSig(p.obs)+zeroTag+(oob?" (OUTSIDE 95% CI)":""),bold:true});
    }
    if(p.stacked!=null) lines.push({label:series?.is_diagnostic?"Diagnostic pred: ":"Stacked: ",color:"#93c5fd",bold:true,text:fmtSig(p.stacked)+(p.ci_low!=null&&p.ci_high!=null?` [${fmtSig(p.ci_low)}, ${fmtSig(p.ci_high)}]`:``)});
    if(p.ci50_low!=null&&p.ci50_high!=null) lines.push({label:"50% CI: ",color:"#bfdbfe",text:`[${fmtSig(p.ci50_low)}, ${fmtSig(p.ci50_high)}]`});
    if(p.h1!=null) lines.push({label:"H1: ",color:"#5eead4",text:fmtSig(p.h1)+(p.h1_ci_low!=null&&p.h1_ci_high!=null?` [${fmtSig(p.h1_ci_low)}, ${fmtSig(p.h1_ci_high)}]`:``)});
    if(p.h2!=null) lines.push({label:"H2: ",color:"#fdba74",text:fmtSig(p.h2)+(p.h2_ci_low!=null&&p.h2_ci_high!=null?` [${fmtSig(p.h2_ci_low)}, ${fmtSig(p.h2_ci_high)}]`:``)});
    extraHyps.slice(0, 4).forEach(hk => {
      const hv = p.hypotheses?.[hk];
      if (hv && hv.modeled != null) lines.push({label:`${hk.toUpperCase()}: `,text:fmtSig(hv.modeled)+(hv.ci_low!=null&&hv.ci_high!=null?` [${fmtSig(hv.ci_low)}, ${fmtSig(hv.ci_high)}]`:``)});
    });
    if(p.z_resid!=null) lines.push({label:"Std residual Z: ",text:fmt(p.z_resid,2)});
    if(p.pit!=null) lines.push({label:"PIT: ",text:fmt(p.pit,3)});
    if(p.obs_conflicts?.length) lines.push({label:"Conflict: ",color:"#fca5a5",bold:true,text:`${p.obs_conflicts.length} companion observed mismatch(es)`});
    if(provRec){
      lines.push({label:"Provenance: ",color:provRec.stale?"#fca5a5":"#86efac",text:(provRec.stale?"STALE DIGEST":provRec.provenance_status)+(provRec.is_reconstructed?" · Reconstructed":"")+" (click to inspect)"});
    } else if(!isMiss){
      lines.push({label:"Provenance: ",color:"#cbd5e1",text:"Click point for provenance details"});
    }
    const tid=addTip(lines);

    if(opts.showObs && !isMiss){
      const yy = sy(p.obs);
      if (ax.useCal && p.t_start != null && p.t_end != null && (p.t_end - p.t_start) > 0.04) {
        const x0 = ax.sxVal(p.t_start), x1 = ax.sxVal(p.t_end);
        svg += `<line x1="${x0.toFixed(1)}" y1="${yy.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${yy.toFixed(1)}" stroke="${oob?'#dc2626':'#334155'}" stroke-width="2.2" stroke-opacity="0.45"/>`;
        svg += `<line x1="${x0.toFixed(1)}" y1="${(yy-3).toFixed(1)}" x2="${x0.toFixed(1)}" y2="${(yy+3).toFixed(1)}" stroke="${oob?'#dc2626':'#334155'}" stroke-width="1.3" stroke-opacity="0.55"/>`;
        svg += `<line x1="${x1.toFixed(1)}" y1="${(yy-3).toFixed(1)}" x2="${x1.toFixed(1)}" y2="${(yy+3).toFixed(1)}" stroke="${oob?'#dc2626':'#334155'}" stroke-width="1.3" stroke-opacity="0.55"/>`;
      }
      if (i === selIdx) {
        svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="8.5" fill="none" stroke="#7c3aed" stroke-width="2.2"/>`;
      } else if (provRec?.stale) {
        svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="6.8" fill="none" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="2,2"/>`;
      }
      svg+=`<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="${oob?(drawPts.length>40?3.6:5.2):(drawPts.length>40?2.8:4.1)}" fill="${oob?'#dc2626':'#0f172a'}" stroke="#fff" stroke-width="1.2" data-tip-idx="${tid}" data-pt-idx="${i}" style="cursor:pointer"/>`;
    } else if(isMiss){
      // Explicit missing-gap marker on the baseline (distinct from reported zero!)
      const my = pad.t + ih - 5;
      svg += `<polygon points="${xx.toFixed(1)},${(my-4).toFixed(1)} ${(xx+4).toFixed(1)},${my.toFixed(1)} ${xx.toFixed(1)},${(my+4).toFixed(1)} ${(xx-4).toFixed(1)},${my.toFixed(1)}" fill="#fef3c7" stroke="#d97706" stroke-width="1.3" data-tip-idx="${tid}" style="cursor:pointer"/>`;
      if (p.stacked != null && opts.showStacked) {
        svg+=`<circle cx="${xx.toFixed(1)}" cy="${sy(p.stacked).toFixed(1)}" r="3.1" fill="${series?.is_diagnostic?'#7c3aed':'#2563eb'}" stroke="#fff" stroke-width="1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
      }
    } else if(p.stacked!=null){
      svg+=`<circle cx="${xx.toFixed(1)}" cy="${sy(p.stacked).toFixed(1)}" r="${drawPts.length>40?2.8:4.1}" fill="${series?.is_diagnostic?'#7c3aed':'#2563eb'}" stroke="#fff" stroke-width="1.2" data-tip-idx="${tid}" data-pt-idx="${i}" style="cursor:pointer"/>`;
    }
  });
  if(drawPts.length<pts.length){
    svg+=`<text x="${W-pad.r}" y="${pad.t-5}" text-anchor="end" font-size="9.5" fill="#64748b">Rendered ${drawPts.length} of ${pts.length} pts (full-res stats)</text>`;
  }
  return svg+`</svg>`;
}

function makePredVsObsSVG(series, opts){
  const pts=(series?.points||[]).filter(p=>p.obs!=null&&!p.is_missing&&p.stacked!=null);
  if(!pts.length) return `<div style="padding:24px;color:#64748b">No paired observed/modeled points in this stream.</div>`;
  const W=680,H=340,pad={l:64,r:28,t:20,b:46},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const drawPts = sampleIndexedPts(pts, 800);
  const allV=[];
  for(let k=0;k<pts.length;k++){ const p=pts[k]; allV.push(p.obs,p.stacked); if(p.ci_low!=null) allV.push(p.ci_low); if(p.ci_high!=null) allV.push(p.ci_high); }
  let mapV, ticks, vmin, vmax;
  if(opts.logY){
    const pos=allV.filter(v=>v>0);
    const lo=Math.max(1e-12,(pos.length?arrMin(pos):1e-6)*0.6);
    const hi=Math.max((pos.length?arrMax(pos):1)*1.3,lo*10);
    vmin=Math.log10(lo); vmax=Math.log10(hi);
    mapV=v=>(Math.log10(Math.max(v,lo))-vmin)/Math.max(vmax-vmin,1e-9);
    ticks=[0,0.25,0.5,0.75,1].map(f=>({f,val:Math.pow(10,vmin+f*(vmax-vmin))}));
  } else {
    const lo0=arrMin(allV,0), hi0=arrMax(allV);
    const sp=(hi0-lo0)||Math.max(Math.abs(hi0),1e-6);
    vmin=lo0<0?lo0-0.06*sp:0; vmax=hi0+0.08*sp;
    mapV=v=>(v-vmin)/Math.max(vmax-vmin,1e-12);
    ticks=[0,0.25,0.5,0.75,1].map(f=>({f,val:vmin+f*(vmax-vmin)}));
  }
  const sx=v=>pad.l+mapV(v)*iw, sy=v=>pad.t+ih-mapV(v)*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:720px;max-height:${H}px;display:block">`;
  ticks.forEach(t=>{
    const xx=pad.l+t.f*iw, yy=pad.t+ih-t.f*ih;
    svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/>`;
    svg+=`<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${pad.t+ih}" stroke="#f1f5f9"/>`;
    svg+=`<text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10" fill="#64748b">${fmtSig(t.val)}</text>`;
    svg+=`<text x="${xx}" y="${pad.t+ih+15}" text-anchor="middle" font-size="10" fill="#64748b">${fmtSig(t.val)}</text>`;
  });
  svg+=`<line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.4"/>`;
  svg+=`<text x="${pad.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Observed${opts.logY?' (log10)':''}</text>`;
  svg+=`<text x="16" y="${pad.t+ih/2}" text-anchor="middle" transform="rotate(-90 16 ${pad.t+ih/2})" font-size="11" font-weight="600" fill="#334155">Predicted Median &amp; 95% CI</text>`;
  drawPts.forEach(({p})=>{
    const x=sx(p.obs), y=sy(p.stacked), oob=!!p.out_of_band;
    if(p.ci_low!=null&&p.ci_high!=null){
      svg+=`<line x1="${x.toFixed(1)}" y1="${sy(p.ci_low).toFixed(1)}" x2="${x.toFixed(1)}" y2="${sy(p.ci_high).toFixed(1)}" stroke="${oob?'rgba(220,38,38,0.45)':'rgba(37,99,235,0.35)'}" stroke-width="1.6"/>`;
    }
    const tid=addTip([{text:`Period ${p.period}`,bold:true},`Observed: ${fmtSig(p.obs)}`,`Predicted: ${fmtSig(p.stacked)}`+(p.ci_low!=null?` [${fmtSig(p.ci_low)}, ${fmtSig(p.ci_high)}]`:""),oob?{label:"Status: ",color:"#fca5a5",text:"Outside 95% CI",bold:true}:"Inside 95% CI"]);
    svg+=`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${oob?4.8:3.8}" fill="${oob?'#dc2626':'#2563eb'}" stroke="#fff" stroke-width="1.1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  });
  if(drawPts.length<pts.length){
    svg+=`<text x="${W-pad.r}" y="${pad.t-4}" text-anchor="end" font-size="9.5" fill="#64748b">Rendered ${drawPts.length} of ${pts.length} pts</text>`;
  }
  return svg+`</svg>`;
}

function makeCoverageCalibrationSVG(rows){
  const valid = (rows||[]).filter(r => r.n_cov_eval > 0 && r.ci_cov != null);
  if (!valid.length) return `<div style="padding:20px;color:#64748b;font-size:12.5px">No streams with 95% predictive intervals in this filter.</div>`;
  // Sort flagged streams FIRST so out-of-range coverage is never hidden behind the 24-stream cap
  const sorted = valid.slice().sort((a,b) => (b.cov_flagged?1:0)-(a.cov_flagged?1:0) || (a.ci_cov-b.ci_cov));
  const list = sorted.slice(0, 24);
  const hiddenCnt = Math.max(0, sorted.length - list.length);
  const anyApprox = list.some(r => r.exp_cov_exact === false);
  const rowH = 22, W = 560, pad = {l:195, r:48, t:22, b:38}, H = Math.max(170, pad.t + pad.b + list.length * rowH);
  const iw = W - pad.l - pad.r;
  const sx = p => pad.l + Math.max(0, Math.min(1, p)) * iw;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  [0, 0.25, 0.5, 0.75, 0.95, 1.0].forEach(p => {
    const xx = sx(p);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H-pad.b}" stroke="${p===0.95?'#dc2626':'#e2e8f0'}" ${p===0.95?'stroke-dasharray="4,3" stroke-width="1.5"':''}/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${H-pad.b+14}" text-anchor="middle" font-size="9.5" fill="${p===0.95?'#dc2626':'#64748b'}" font-weight="${p===0.95?'700':'400'}">${Math.round(p*100)}%</text>`;
  });
  svg += `<text x="${sx(0.95).toFixed(1)}" y="${pad.t-6}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#dc2626">Nominal 95%</text>`;
  list.forEach((r, idx) => {
    const cy = pad.t + (idx + 0.5) * rowH;
    const lbl = `${r.metric} [${r.stratum}]`;
    svg += `<text x="${pad.l-8}" y="${cy+3.5}" text-anchor="end" font-size="10" fill="#334155">${esc(lbl.length>29?lbl.slice(0,28)+"…":lbl)}</text>`;
    if (r.exp_cov_low != null && r.exp_cov_high != null) {
      const x0 = sx(r.exp_cov_low), x1 = sx(r.exp_cov_high);
      svg += `<rect x="${x0.toFixed(1)}" y="${(cy-5).toFixed(1)}" width="${Math.max(2, x1-x0).toFixed(1)}" height="10" rx="3" fill="rgba(37,99,235,0.22)" stroke="rgba(37,99,235,0.45)" stroke-width="0.8"/>`;
    }
    const cx = sx(r.ci_cov);
    const flagged = !!r.cov_flagged;
    const bandKind = r.exp_cov_exact === false ? "Normal approx" : "Exact Binomial";
    const tid = addTip([
      {text:`${r.metric} [${r.stratum}] (${r.split})`, bold:true},
      `Observed 95% CI coverage: ${fmtPct(r.ci_cov)} (${r.n_in_band}/${r.n_cov_eval})`,
      r.exp_cov_low!=null ? `${bandKind}(n=${r.n_cov_eval}, 0.95): ${fmtPct(r.exp_cov_low)} – ${fmtPct(r.exp_cov_high)}` : "",
      flagged ? {label:"Flag: ", color:"#fca5a5", text:"Outside independent Binomial 95% range", bold:true} : "Within Binomial sampling expectation"
    ].filter(Boolean));
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${flagged?'#dc2626':'#0f172a'}" stroke="#fff" stroke-width="1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    svg += `<text x="${W-pad.r+6}" y="${cy+3.5}" font-size="9.5" fill="#64748b">n=${r.n_cov_eval}</text>`;
  });
  const cap = `Empirical 95% CI Coverage (blue = ${anyApprox?"Binomial/normal-approx":"exact Binomial(n, 0.95)"} iid bar${hiddenCnt?` · +${hiddenCnt} more`:""})`;
  svg += `<text x="${pad.l+iw/2}" y="${H-4}" text-anchor="middle" font-size="9.5" fill="#475569">${esc(cap)}</text></svg>`;
  return svg;
}

function makePitOrZHistSVG(run, rows){
  const pits = [], zs = [];
  (rows||[]).forEach(r => {
    const ser = run.fit_series?.[r.id];
    (ser?.points||[]).forEach(p => {
      if (p.pit != null && Number.isFinite(p.pit)) pits.push(Number(p.pit));
      if (p.z_resid != null && Number.isFinite(p.z_resid)) zs.push(Number(p.z_resid));
    });
  });
  const W = 500, H = 250, pad = {l:46, r:18, t:26, b:40}, iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  if (pits.length >= 6) {
    const nBins = 10, counts = new Array(nBins).fill(0);
    pits.forEach(u => { const b = Math.min(nBins - 1, Math.max(0, Math.floor(u * nBins))); counts[b]++; });
    const dens = counts.map(c => (c / pits.length) * nBins);
    const sorted = pits.slice().sort((a,b)=>a-b);
    let ks = 0; sorted.forEach((u,i)=>{ ks = Math.max(ks, Math.abs((i+1)/sorted.length - u), Math.abs(u - i/sorted.length)); });
    const ymax = arrMax(dens, 1.5) * 1.15;
    const bw = iw / nBins, sy = d => pad.t + ih - (d / ymax) * ih;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
    svg += `<text x="${pad.l}" y="15" font-size="11.5" font-weight="700" fill="#0f172a">Pooled PIT Distribution (n=${pits.length}, KS=${ks.toFixed(3)})</text>`;
    const yUnif = sy(1.0);
    svg += `<line x1="${pad.l}" y1="${yUnif.toFixed(1)}" x2="${W-pad.r}" y2="${yUnif.toFixed(1)}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/>`;
    counts.forEach((c, b) => {
      const x = pad.l + b * bw + 2, y = sy(dens[b]), h = Math.max(1, pad.t + ih - y);
      const tid = addTip([`PIT bin [${(b/nBins).toFixed(1)}, ${((b+1)/nBins).toFixed(1)}]`, `Count: ${c} / ${pits.length} (density ${dens[b].toFixed(2)})`]);
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw-4).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="rgba(37,99,235,0.65)" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    });
    [0,0.2,0.4,0.6,0.8,1.0].forEach(u=>{ svg+=`<text x="${(pad.l+u*iw).toFixed(1)}" y="${H-22}" text-anchor="middle" font-size="9.5" fill="#64748b">${u.toFixed(1)}</text>`; });
    svg += `<text x="${pad.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="10" fill="#475569">PIT quantile u (ideal = red uniform line at 1.0)</text></svg>`;
    return svg;
  }
  if (zs.length < 3) return `<div style="padding:20px;color:#64748b;font-size:12.5px">Insufficient points with 95% intervals to compute residual calibration histogram.</div>`;
  const zMin = -4, zMax = 4, nBins = 16, step = (zMax - zMin) / nBins, counts = new Array(nBins).fill(0);
  let in196 = 0;
  zs.forEach(z => {
    if (Math.abs(z) <= 1.96) in196++;
    const zc = Math.max(zMin, Math.min(zMax - 1e-6, z));
    counts[Math.floor((zc - zMin) / step)]++;
  });
  const dens = counts.map(c => c / (zs.length * step));
  const ymax = arrMax(dens, 0.45) * 1.15;
  const sx = z => pad.l + ((z - zMin) / (zMax - zMin)) * iw;
  const sy = d => pad.t + ih - (d / ymax) * ih;
  const bw = iw / nBins;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  svg += `<text x="${pad.l}" y="15" font-size="11.5" font-weight="700" fill="#0f172a">Standardized Residual Z-Scores (n=${zs.length} · ${(100*in196/zs.length).toFixed(1)}% within ±1.96)</text>`;
  counts.forEach((c, b) => {
    const zMid = zMin + (b + 0.5) * step;
    const oob = Math.abs(zMid) > 1.96;
    const x = pad.l + b * bw + 1.5, y = sy(dens[b]), h = Math.max(0.5, pad.t + ih - y);
    const tid = addTip([`Z bin [${(zMin+b*step).toFixed(1)}, ${(zMin+(b+1)*step).toFixed(1)}]`, `Count: ${c} / ${zs.length}`]);
    svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(3, bw-3).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${oob?'rgba(220,38,38,0.68)':'rgba(37,99,235,0.62)'}" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  });
  // Standard Normal N(0,1) reference curve
  const normPts = [];
  for (let i = 0; i <= 48; i++) {
    const z = zMin + (i / 48) * (zMax - zMin);
    const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
    normPts.push(`${i===0?"M":"L"}${sx(z).toFixed(1)},${sy(pdf).toFixed(1)}`);
  }
  svg += `<path d="${normPts.join(" ")}" fill="none" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.6"/>`;
  [-4,-2,0,2,4].forEach(z => { svg += `<text x="${sx(z).toFixed(1)}" y="${H-22}" text-anchor="middle" font-size="9.5" fill="#64748b">${z}</text>`; });
  svg += `<text x="${pad.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="10" fill="#475569">One-sided Z = (obs − median) / (half-CI95 / 1.96) · red curve = N(0,1)</text></svg>`;
  return svg;
}

function makeEmpiricalCsvSVG(plotData, xCol, yCol, grpCol){
  if (!plotData || !plotData.values) return "";
  const xv = plotData.values[xCol] || [], yv = plotData.values[yCol] || [], gv = grpCol ? (plotData.values[grpCol] || []) : null;
  const n = Math.min(xv.length, yv.length);
  if (!n) return `<div style="padding:14px;color:#64748b">No data rows to plot.</div>`;
  const groups = new Map();
  let xIsNum = true;
  for (let i = 0; i < n; i++) {
    if (yv[i] == null || !Number.isFinite(Number(yv[i]))) continue;
    const g = gv ? String(gv[i] ?? "all") : "all";
    if (!groups.has(g)) groups.set(g, []);
    const xn = Number(xv[i]);
    if (xv[i] === "" || xv[i] == null || !Number.isFinite(xn)) xIsNum = false;
    groups.get(g).push({ xRaw: String(xv[i] ?? i), xNum: Number.isFinite(xn) ? xn : i, y: Number(yv[i]), i });
  }
  const gEntries = Array.from(groups.entries()).slice(0, 8);
  if (!gEntries.length) return `<div style="padding:14px;color:#64748b">Selected Y column has no finite numeric values.</div>`;
  const W = 860, H = 250, pad = {l:58, r:20, t:16, b:40}, iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const allPts = gEntries.flatMap(([,pts]) => pts);
  const allY = allPts.map(p => p.y);
  let ymin = arrMin(allY, 0), ymax = arrMax(allY);
  const ysp = (ymax - ymin) || 1;
  ymin = ymin < 0 ? ymin - 0.06 * ysp : 0; ymax += 0.08 * ysp;
  const sy = v => pad.t + ih - ((v - ymin) / Math.max(ymax - ymin, 1e-9)) * ih;
  let sx, xTicks = [];
  if (xIsNum) {
    const xs = allPts.map(p => p.xNum);
    let xmin = arrMin(xs), xmax = arrMax(xs);
    if (xmin === xmax) { xmin -= 1; xmax += 1; }
    sx = p => pad.l + ((p.xNum - xmin) / (xmax - xmin)) * iw;
    for (let k = 0; k <= 4; k++) { const v = xmin + (k / 4) * (xmax - xmin); xTicks.push({x: pad.l + (k/4)*iw, lbl: fmtSig(v)}); }
  } else {
    const cats = [...new Set(allPts.map(p => p.xRaw))];
    const cIdx = new Map(cats.map((c,i)=>[c,i]));
    sx = p => pad.l + (cats.length <= 1 ? iw/2 : (cIdx.get(p.xRaw) / (cats.length - 1)) * iw);
    const step = Math.max(1, Math.ceil(cats.length / 8));
    cats.forEach((c,i)=>{ if(i%step===0||i===cats.length-1) xTicks.push({x: pad.l + (cats.length<=1?iw/2:(i/(cats.length-1))*iw), lbl: c.slice(0,14)}); });
  }
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for (let i = 0; i <= 4; i++) {
    const v = ymin + (i/4)*(ymax-ymin), yy = sy(v);
    svg += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-6}" y="${yy+4}" text-anchor="end" font-size="10" fill="#64748b">${fmtSig(v)}</text>`;
  }
  xTicks.forEach(t => { svg += `<text x="${t.x.toFixed(1)}" y="${H-16}" text-anchor="middle" font-size="9.5" fill="#64748b">${esc(t.lbl)}</text>`; });
  svg += `<text x="${pad.l+iw/2}" y="${H-3}" text-anchor="middle" font-size="10" fill="#475569">${esc(xCol)} vs ${esc(yCol)}${grpCol?" (by "+esc(grpCol)+")":""}</text>`;
  gEntries.forEach(([gName, pts], gi) => {
    const col = COLORS[gi % COLORS.length];
    const ord = xIsNum ? pts.slice().sort((a,b)=>a.xNum-b.xNum) : pts;
    if (ord.length >= 2) svg += `<path d="${ord.map((p,k)=>`${k===0?"M":"L"}${sx(p).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="1.8" stroke-opacity="0.85"/>`;
    ord.forEach(p => {
      const tid = addTip([grpCol ? {text:`${grpCol}: ${gName}`, bold:true} : null, `${xCol}: ${p.xRaw}`, `${yCol}: ${fmtSig(p.y)}`].filter(Boolean));
      svg += `<circle cx="${sx(p).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${ord.length>45?2.2:3.4}" fill="${col}" stroke="#fff" stroke-width="0.8" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    });
  });
  const leg = gEntries.length > 1 ? `<div class="legend" style="margin:4px 0 6px">${gEntries.map(([g],i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(g)}</span>`).join("")}${groups.size>8?`<span class="mini-sub">(+${groups.size-8} more groups)</span>`:""}</div>` : "";
  return leg + svg + `</svg>`;
}

function renderWeightBar(obj, title){
  const e=Object.entries(obj||{}).filter(([,v])=>v!=null); if(!e.length) return "";
  const pal={H1:"#0d9488",H2:"#ea580c",H3:"#7c3aed"};
  return `<div style="margin-bottom:10px"><div style="font-size:12px;font-weight:600;color:#334155">${esc(title)}</div><div class="bar-stack">`+
    e.map(([k,v],i)=>{ const p=Math.max(0,Number(v)*100); return p<0.2?"":`<div class="bar-seg" style="width:${p.toFixed(1)}%;background:${pal[k]||COLORS[i%COLORS.length]}">${esc(k)} ${p.toFixed(1)}%</div>`; }).join("")+`</div></div>`;
}

function renderWapeAuditBanner(run){
  const wa = run?.wape_scoring_audit?.train;
  if (!wa || !wa.n_scored_rows) return "";
  const grpEntries = Object.entries(wa.groups || {});
  const excl = wa.excluded_streams || [];
  const warns = wa.comparability_warnings || [];
  const multi = grpEntries.length > 1;
  const hasNote = multi || excl.length > 0 || warns.length > 0;
  if (!hasNote) return "";
  const pills = grpEntries.map(([gk, gv]) => {
    const wStr = gv.zero_denominator ? "zero-denom (n/a)" : fmt(gv.wape, 3);
    return `<span class="metric-chip"><b>${esc(gk)}</b>: WAPE=${wStr} (n=${gv.n_rows}${gv.units ? ", " + esc(gv.units) : ""})</span>`;
  }).join("");
  const exclHtml = excl.length
    ? `<div style="margin-top:4px;font-size:11.5px;color:#475569"><b>Excluded from pooled WAPE (${excl.length}):</b> ${excl.slice(0, 6).map(e => `<code>${esc(`${e.split||""}|${e.metric||""}|${e.stratum||""}`)}</code> <span class="pill pill-gray">${esc(e.reason)}</span>`).join(" ")}${excl.length > 6 ? ` +${excl.length - 6} more` : ""}</div>`
    : "";
  const warnHtml = warns.length
    ? `<div style="margin-top:4px;font-size:11.5px;color:#92400e"><b>Comparability audit:</b> ${warns.map(w => `<span class="pill pill-warn">${esc(w)}</span>`).join(" ")}</div>`
    : "";
  return `<div class="note-box" style="margin:0 0 10px">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <span><b>Unit-Safe WAPE Scoring Contract (Train):</b> Overall <b>${fmt(wa.overall_wape, 3)}</b> · Gate <b>${fmt(wa.gate_wape, 3)}</b> <span class="pill pill-blue">${esc(wa.aggregation_rule || "observation_weighted_within_group")}</span></span>
      <span class="mini-sub">Population: ${wa.n_scored_rows} scored row(s)${wa.n_excluded_rows ? ` · ${wa.n_excluded_rows} derived/excluded` : ""}</span>
    </div>
    <div class="metric-chips" style="margin:6px 0 2px">${pills}</div>
    ${exclHtml}${warnHtml}
  </div>`;
}

function renderProvenanceInspectorHtml(run, series, pt){
  if (!series || !pt) return "";
  const prov = run?.observation_provenance || {};
  const rec = lookupObsProvenance(run, series, pt);
  const hdrBase = `<b>Observation Provenance Inspector:</b> <code>${esc(series.split)} · ${esc(series.metric)} [${esc(series.stratum)}]</code> · Period <b>${esc(pt.period)}</b>`
    + (pt.date_start && pt.date_end && pt.date_start !== pt.date_end ? ` (${esc(pt.date_start)} → ${esc(pt.date_end)})` : "")
    + (pt.is_missing || pt.obs == null ? ` · <span class="pill pill-warn">MISSING GAP</span>` : ` · obs = <b>${fmtSig(pt.obs)}</b>`);
  if (!rec) {
    const gapMsg = prov.present
      ? "No machine-readable source locator is linked to this observation in <code>output/observation_provenance.json</code>."
      : "Legacy run without <code>output/observation_provenance.json</code> — point-to-source provenance locators were not recorded.";
    return `<div class="prov-box gap">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <span>${hdrBase} <span class="pill pill-warn">PROVENANCE GAP</span></span>
        <a href="#" id="fit-prov-close" style="color:#92400e;font-weight:600">Close</a>
      </div>
      <div style="margin-top:5px;color:#92400e">${gapMsg}</div>
    </div>`;
  }
  const stCls = rec.stale ? "stale" : (rec.provenance_status === "verified" ? "" : "gap");
  const stPill = rec.stale
    ? `<span class="pill pill-bad">STALE DIGEST — SOURCE CHANGED</span>`
    : (rec.provenance_status === "verified"
      ? `<span class="pill pill-ok">VERIFIED PROVENANCE</span>`
      : `<span class="pill pill-warn">${esc(rec.provenance_status || "INCOMPLETE")}</span>`);
  const reconPill = rec.is_reconstructed
    ? ` <span class="pill pill-purple">${esc(rec.reconstructed_label || "Reconstructed from digitized source")}</span>`
    : "";
  const tf = rec.transformation || {};
  const tfText = tf.expression || tf.note || "";
  const tfHtml = (tf.op && tf.op !== "direct") || tfText
    ? `<div style="margin-top:5px"><b>Transformation:</b> <span class="pill pill-blue">${esc(tf.op || "derived")}</span> ${esc(tfText)}</div>`
    : "";
  const metaParts = [];
  if (rec.units) metaParts.push(`Units: <b>${esc(rec.units)}</b>`);
  if (rec.denominator) metaParts.push(`Denominator: <b>${esc(rec.denominator)}</b>`);
  if (rec.role) metaParts.push(`Role: <b>${esc(rec.role)}</b>`);
  if (rec.digitization_uncertainty != null) metaParts.push(`Digitization uncertainty: <b>${esc(typeof rec.digitization_uncertainty === "object" ? JSON.stringify(rec.digitization_uncertainty) : String(rec.digitization_uncertainty))}</b>`);
  const refs = rec.source_refs || [];
  const refRows = refs.map(r => {
    const loc = r.locator || {};
    const locParts = [];
    if (loc.table_id) locParts.push(`table=${loc.table_id}`);
    if (loc.row_index != null) locParts.push(`row=${loc.row_index}`);
    if (loc.col_name || loc.column) locParts.push(`col=${loc.col_name || loc.column}`);
    if (loc.figure_id) locParts.push(`fig=${loc.figure_id}`);
    if (loc.panel) locParts.push(`panel=${loc.panel}`);
    if (loc.page != null) locParts.push(`p.${loc.page}`);
    if (Array.isArray(loc.bin_edges)) locParts.push(`bins=[${loc.bin_edges.slice(0, 6).join(", ")}${loc.bin_edges.length > 6 ? ", …" : ""}]`);
    Object.entries(loc).forEach(([k, v]) => {
      if (!["table_id", "row_index", "col_name", "column", "figure_id", "panel", "page", "bin_edges"].includes(k) && v != null && v !== "") {
        locParts.push(`${k}=${typeof v === "object" ? JSON.stringify(v) : v}`);
      }
    });
    const dPill = r.digest_status === "valid"
      ? `<span class="pill pill-ok">valid</span>`
      : (r.digest_status === "stale_digest" || r.digest_status === "source_missing"
        ? `<span class="pill pill-bad">${esc(r.digest_status)}</span>`
        : `<span class="pill pill-warn">${esc(r.digest_status || "unverified")}</span>`);
    return `<tr>
      <td><b><code>${esc(r.filename || r.source_id || "—")}</code></b>${r.source_id ? ` <button class="obs-chip" data-jump-src="${esc(r.source_id)}">Inspect source</button>` : ""}${r.source_url ? `<div><a class="src-link" href="${esc(r.source_url)}" target="_blank" rel="noopener noreferrer">${esc(r.source_url)}</a></div>` : ""}</td>
      <td>${esc(locParts.join(" · ") || "—")}</td>
      <td class="num">${r.raw_value != null ? `<b>${esc(String(r.raw_value))}</b>` : "—"}</td>
      <td>${esc(r.extraction_method || "—")}${r.excerpt ? `<div class="mini-sub">${esc(r.excerpt)}</div>` : ""}</td>
      <td>${dPill}</td>
    </tr>`;
  }).join("");
  return `<div class="prov-box ${stCls}">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <span>${hdrBase} ${stPill}${reconPill}</span>
      <a href="#" id="fit-prov-close" style="color:#475569;font-weight:600">Close</a>
    </div>
    ${metaParts.length ? `<div style="margin-top:4px;color:#334155">${metaParts.join(" · ")}</div>` : ""}
    ${tfHtml}
    ${refs.length ? `<div style="overflow-x:auto;margin-top:7px"><table style="background:#fff">
      <thead><tr><th>Source File / URL</th><th>Locator (Table/Row/Col or Figure/Bin)</th><th class="num">Raw Value</th><th>Extraction &amp; Excerpt</th><th>Digest</th></tr></thead>
      <tbody>${refRows}</tbody>
    </table></div>` : `<div class="mini-sub" style="margin-top:5px">No upstream source references listed.</div>`}
  </div>`;
}

function renderDataView(run){
  const inv = run.data_inventory || { files: [], claim_map: [], stream_accounting: [], role_summary: {}, forensics_md: "" };
  const prov = run.observation_provenance || { present: false, sources: {}, summary: {} };
  const provSources = Object.values(prov.sources || {});
  const provByFile = {};
  provSources.forEach(s => { if (s.filename) provByFile[s.filename] = s; });
  const pSum = prov.summary || {};
  const files = inv.files || [];
  const acct = inv.stream_accounting || [];
  const roleSum = inv.role_summary || {};
  const exts = ["ALL", ...new Set(files.map(f => f.ext.toUpperCase()))];
  const roles = ["ALL", ...new Set(files.map(f => f.model_role || "UNMAPPED"))];
  const nCsv = files.filter(f => f.ext === "csv").length;
  const nPdf = files.filter(f => f.ext === "pdf").length;
  const nXml = files.filter(f => f.ext === "xml").length;
  const nLinked = files.filter(f => f.url).length;
  if (!dvUiByRun[run.job_id]) dvUiByRun[run.job_id] = { ext: "ALL", role: "ALL", q: "", previewFile: "", xCol: "", yCol: "", grpCol: "", focusSourceId: "" };
  const dvState = dvUiByRun[run.job_id];
  if (!exts.includes(dvState.ext)) dvState.ext = "ALL";
  if (!roles.includes(dvState.role)) dvState.role = "ALL";

  const rolePillCls = r => r==="LIKELIHOOD"?"pill-ok":(r==="FORCING"?"pill-blue":(r==="STAGE-1 ANCHOR"||r==="BENCHMARK"?"pill-warn":"pill-gray"));
  const digestPill = st => st === "valid"
    ? `<span class="pill pill-ok">DIGEST VALID</span>`
    : (st === "stale_digest" || st === "source_missing" || st === "invalid_digest"
      ? `<span class="pill pill-bad">${esc(st.toUpperCase().replace(/_/g, " "))}</span>`
      : `<span class="pill pill-gray">${esc(st || "unverified")}</span>`);

  const provSectionHtml = prov.present
    ? `<div class="card">
        <h2>Source-to-Observation Provenance Lineage <span class="pill ${pSum.n_stale_sources ? 'pill-bad' : 'pill-ok'}">${pSum.n_fit_obs_verified || 0}/${pSum.n_fit_obs_total || 0} fit obs verified</span>${pSum.n_stale_sources ? ` <span class="pill pill-bad">${pSum.n_stale_sources} stale source(s)</span>` : ""}${pSum.n_fit_obs_provenance_gap ? ` <span class="pill pill-warn">${pSum.n_fit_obs_provenance_gap} provenance gap(s)</span>` : ""}${pSum.redacted_while_sealed ? ` <span class="pill pill-gray">${pSum.redacted_while_sealed} withheld while sealed</span>` : ""}</h2>
        <p class="desc">Bidirectional audit from each source artifact (and extracted table cells / figure panels / digitized histograms) to every derived or excluded observation. Click any derived observation chip to jump straight to that point on the Calibration Fit Explorer.</p>
        ${provSources.map(s => {
          const isFocus = dvState.focusSourceId && dvState.focusSourceId === s.source_id;
          const derived = (Array.isArray(s.derived_observations) ? s.derived_observations : []).filter(d => d && typeof d === "object");
          const excluded = (Array.isArray(s.excluded_observations) ? s.excluded_observations : []).filter(d => d && typeof d === "object");
          const els = (Array.isArray(s.elements) ? s.elements : []).filter(e => e && typeof e === "object");
          return `<div class="prov-box ${s.digest_status === 'stale_digest' || s.digest_status === 'source_missing' || s.digest_status === 'invalid_digest' ? 'stale' : ''}" id="dv-src-${esc(s.source_id)}" style="${isFocus ? 'box-shadow:0 0 0 2px #7c3aed;' : ''}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
              <span><b>${esc(s.title || s.filename || s.source_id)}</b> ${s.filename ? `<code>${esc(s.filename)}</code>` : ""} ${digestPill(s.digest_status)} <span class="pill pill-gray">${esc(s.extraction_method || "unspecified")}</span>${s.is_reconstructed ? ` <span class="pill pill-purple">${esc(s.reconstructed_label || "Reconstructed from digitized source")}</span>` : ""}</span>
              ${s.source_url ? `<a class="src-link" href="${esc(s.source_url)}" target="_blank" rel="noopener noreferrer">${esc(s.source_url)}</a>` : ""}
            </div>
            ${s.histogram ? `<div style="margin-top:8px">${makeDigitizedHistSVG(s.histogram)}</div>` : ""}
            <div style="margin-top:6px"><b>Derived observations (${derived.length}):</b> ${derived.length ? derived.map(d => `<button class="obs-chip ${d.stale ? 'stale' : ''}" data-jump-obs="${esc(d.fit_key || d.obs_id)}" data-jump-split="${esc(d.split)}" data-jump-metric="${esc(d.metric)}" data-jump-stratum="${esc(d.stratum)}" data-jump-period="${esc(d.period)}" data-jump-obsid="${esc(d.obs_id || "")}">${esc(d.metric)}[${esc(d.stratum)}] @ ${esc(d.period)}${d.value != null ? ` = ${fmtSig(d.value)}` : ""}${d.op && d.op !== "direct" ? ` (${esc(d.op)})` : ""}${d.stale ? " · STALE" : ""}</button>`).join("") : `<span class="mini-sub">None linked</span>`}</div>
            ${excluded.length ? `<div style="margin-top:4px"><b>Excluded observations (${excluded.length}):</b> ${excluded.map(d => `<span class="obs-chip excl">${esc(d.metric)} @ ${esc(d.period)}${d.expression ? ` — ${esc(d.expression)}` : ""}</span>`).join("")}</div>` : ""}
            ${s.exclusion_reason ? `<div style="margin-top:4px;font-size:11.5px;color:#92400e"><b>Exclusion reason:</b> ${esc(s.exclusion_reason)}</div>` : ""}
            ${els.length ? `<details style="margin-top:6px"><summary style="cursor:pointer;font-weight:600;font-size:11.5px;color:#334155">Source elements / cells (${els.length})</summary>
              <div style="overflow-x:auto;margin-top:5px"><table style="background:#fff"><thead><tr><th>Element</th><th>Locator</th><th class="num">Raw Value</th><th>Derived Observations</th></tr></thead><tbody>
                ${els.map(el => `<tr>
                  <td><b>${esc(el.label || el.element_id || "—")}</b></td>
                  <td><code>${esc(el.locator ? JSON.stringify(el.locator) : "—")}</code></td>
                  <td class="num">${el.raw_value != null ? esc(String(el.raw_value)) : "—"}</td>
                  <td>${(Array.isArray(el.derived_observations) ? el.derived_observations : []).filter(d => d && typeof d === "object").map(d => `<button class="obs-chip ${d.stale ? 'stale' : ''}" data-jump-obs="${esc(d.fit_key || d.obs_id)}" data-jump-split="${esc(d.split)}" data-jump-metric="${esc(d.metric)}" data-jump-stratum="${esc(d.stratum)}" data-jump-period="${esc(d.period)}" data-jump-obsid="${esc(d.obs_id || "")}">${esc(d.metric)} @ ${esc(d.period)}${d.value != null ? ` = ${fmtSig(d.value)}` : ""}${d.op && d.op !== "direct" ? ` (${esc(d.op)})` : ""}</button>`).join("") || `<span class="mini-sub">Unused</span>`}</td>
                </tr>`).join("")}
              </tbody></table></div>
            </details>` : ""}
          </div>`;
        }).join("")}
      </div>`
    : `<div class="warn-banner"><b>Legacy Provenance Gap:</b> <code>output/observation_provenance.json</code> is absent for this run (${pSum.n_fit_obs_total || 0} plotted observations have no machine-readable source locator).</div>`;

  const pane = document.getElementById("subview-pane");
  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Total Gathered Files</div><div class="val">${files.length}</div><div class="meta">${nLinked} with direct clickable source URLs</div></div>
      <div class="kpi"><div class="lbl">Extracted CSV Tables</div><div class="val">${nCsv}</div><div class="meta">${files.filter(f=>(f.preview_rows||[]).length).length} inspectable/plottable here</div></div>
      <div class="kpi"><div class="lbl">PDF &amp; Institutional Reports</div><div class="val">${nPdf}</div><div class="meta">Primary reports, bulletins &amp; economic docs</div></div>
      <div class="kpi"><div class="lbl">Observation Provenance</div><div class="val">${prov.present ? `${pSum.n_fit_obs_verified||0}/${pSum.n_fit_obs_total||0}` : "Legacy"}</div><div class="meta">${prov.present ? (pSum.n_stale_sources ? `${pSum.n_stale_sources} stale digest(s)` : `${pSum.n_sources||0} linked source(s)`) : "No provenance graph recorded"}</div></div>
    </div>
    ${provSectionHtml}
    ${acct.length ? `<div class="card">
      <h2>Data → Model Pipeline Accounting <span class="pill pill-blue">${acct.length} mapped evidence streams</span></h2>
      <p class="desc">Explains exactly how the ${files.length} scraped files map into likelihood cells, simulation forcing inputs, Stage-1 trial anchors, held-out external benchmarks, or unused/Stage-2b tables.</p>
      <div class="role-bar">${Object.entries(roleSum).map(([r,c])=>`<span class="pill ${rolePillCls(r)}">${esc(r)}: ${c}</span>`).join("")}</div>
      <details data-det-key="${esc(run.job_id)}:dv-acct" ${openDetailsState[run.job_id+":dv-acct"]!==false?'open':''}>
        <summary style="cursor:pointer;font-weight:600;font-size:12.5px;margin-bottom:8px">Show stream-by-stream accounting table</summary>
        <div class="scroll-tbl" data-scroll-key="dv-acct" style="max-height:290px"><table>
          <thead><tr><th>Role</th><th>Scraped Stream(s)</th><th>Treatment in Model</th></tr></thead>
          <tbody>${acct.map(a=>`<tr><td><span class="pill ${rolePillCls(a.role)}">${esc(a.role_raw||a.role)}</span></td><td><b><code>${esc(a.stream)}</code></b></td><td style="font-size:12px;color:#334155">${esc(a.treatment)}</td></tr>`).join("")}</tbody>
        </table></div>
      </details>
    </div>` : ""}
    <div class="card">
      <h2>Gathered &amp; Extracted Evidence Catalog (with Source Links &amp; Inline CSV Plotter)</h2>
      <p class="desc">Every file recorded in <code>data_collected/manifest.json</code> with its upstream source URL, model role, extracted schema/row count, and provenance.${inv.sealed_redacted ? " <b>Holdout seal active:</b> only explicitly pre-split <code>*_train.csv</code> files show row previews/plots while sealed; full CSV previews &amp; forensics unlock after Stage 2b." : " Click any CSV row to inspect extracted rows and plot its empirical time series."}</p>
      <div class="controls">
        <label>Role: <select id="dv-role">${roles.map(r => `<option value="${esc(r)}" ${r===dvState.role?'selected':''}>${esc(r)}</option>`).join("")}</select></label>
        <label>Type: <select id="dv-ext">${exts.map(e => `<option value="${esc(e)}" ${e===dvState.ext?'selected':''}>${esc(e)}</option>`).join("")}</select></label>
        <label>Search: <input class="search-inp" id="dv-q" value="${esc(dvState.q)}" placeholder="Filter by filename, source, role, column, or URL..." /></label>
        <span id="dv-count" style="color:#64748b;font-size:12px"></span>
      </div>
      <div id="dv-preview"></div>
      <div class="scroll-tbl" data-scroll-key="dv-files" style="max-height:520px" id="dv-table"></div>
    </div>
    ${(inv.claim_map||[]).length ? `<div class="card">
      <h2>Claim-to-Data Evidence Mapping (<code>decision_contract.yaml</code>)</h2>
      <div class="scroll-tbl" data-scroll-key="dv-claims"><table>
        <thead><tr><th>Claim ID</th><th>Type</th><th>Statement</th><th>Mapped Data Files</th><th>References</th></tr></thead>
        <tbody>${inv.claim_map.map(c => `<tr>
          <td><b>${esc(c.claim_id)}</b></td>
          <td><span class="pill pill-blue">${esc(c.claim_type)}</span></td>
          <td style="font-size:12px">${esc(c.statement)}</td>
          <td>${(c.data_files||[]).map(f => `<span class="col-chip">${esc(f)}</span>`).join("") || "—"}</td>
          <td style="font-size:11px;color:#475569">${(c.bib_refs||[]).map(esc).join(", ") || "—"}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    ${inv.forensics_md ? `<div class="card">
      <h2>Stage 1 Data Forensics Report (<code>data_collected/data_forensics.md</code>)</h2>
      <details data-det-key="${esc(run.job_id)}:dv-for" ${openDetailsState[run.job_id+":dv-for"]?'open':''}><summary style="cursor:pointer;font-weight:600;font-size:13px;margin-bottom:8px">Toggle full forensics notes</summary>
      <pre class="forensics">${esc(inv.forensics_md)}</pre></details>
    </div>` : ""}
  `;
  pane.querySelectorAll("details[data-det-key]").forEach(el => {
    el.addEventListener("toggle", () => { openDetailsState[el.getAttribute("data-det-key")] = el.open; });
  });
  pane.querySelectorAll("[data-jump-obs]").forEach(btn => {
    btn.onclick = () => {
      const sp = btn.getAttribute("data-jump-split") || "";
      const met = btn.getAttribute("data-jump-metric") || "";
      const st = btn.getAttribute("data-jump-stratum") || "all";
      const per = btn.getAttribute("data-jump-period") || "";
      const oid = btn.getAttribute("data-jump-obsid") || "";
      const fitId = `${sp}|${met}|${st}`;
      const diagId = `diag|${sp}|${met}|${st}`;
      const candIds = [];
      if (run.fit_series?.[fitId]) candIds.push(fitId);
      if (run.diagnostic_timeseries?.series?.[diagId]) candIds.push(diagId);
      Object.keys(run.diagnostic_timeseries?.series || {}).forEach(k => {
        if (k.startsWith(diagId + "|") && !candIds.includes(k)) candIds.push(k);
      });
      const findIdx = sid => {
        const pts = getSeriesById(run, sid)?.points || [];
        if (oid) {
          const oi = pts.findIndex(p => p && String(p.obs_id || "") === String(oid));
          if (oi >= 0) return oi;
        }
        return pts.findIndex(p => p && String(p.period) === String(per));
      };
      let targetId = "", pIdx = -1;
      for (const cid of candIds) {
        const idx = findIdx(cid);
        if (idx >= 0) { targetId = cid; pIdx = idx; break; }
      }
      if (!targetId && candIds.length) { targetId = candIds[0]; pIdx = findIdx(targetId); }
      if (targetId) {
        fitUiByRun[run.job_id] = Object.assign(
          { role: "ALL", split: "ALL", metric: "ALL", mode: "ts", showObs: true, showStacked: true, showH1: true, showH2: true, sqrtY: false, logY: false },
          fitUiByRun[run.job_id] || {},
          { role: "ALL", split: "ALL", metric: "ALL", mode: "ts", selectedId: targetId, selectedPtIdx: pIdx }
        );
        currentSubView = "calib";
        syncUrlState();
        renderRun(run);
      }
    };
  });

  function drawTable(){
    const ql = dvState.q.trim().toLowerCase();
    const flt = files.filter(f => {
      if (dvState.ext !== "ALL" && f.ext.toUpperCase() !== dvState.ext) return false;
      if (dvState.role !== "ALL" && (f.model_role || "UNMAPPED") !== dvState.role) return false;
      if (!ql) return true;
      return (f.filename + " " + f.source + " " + (f.model_role||"") + " " + (f.model_treatment||"") + " " + f.description + " " + f.url + " " + (f.cols||[]).join(" ")).toLowerCase().includes(ql);
    });
    document.getElementById("dv-count").textContent = `Showing ${flt.length} of ${files.length} files`;
    const pv = files.find(f => f.filename === dvState.previewFile);
    const pvHost = document.getElementById("dv-preview");
    if (pv && ((pv.preview_rows||[]).length || pv.plot_data)) {
      const pd = pv.plot_data;
      let plotSection = "";
      if (pd && (pd.numeric_cols||[]).length) {
        const allCols = pd.columns || [];
        const numCols = pd.numeric_cols || [];
        const catCols = pd.categorical_cols || [];
        const defaultX = allCols.find(c => /year|period|date|month|week|time/i.test(c)) || allCols[0];
        const defaultY = numCols.find(c => !/year|month|day|id$/i.test(c)) || numCols[0];
        const defaultG = catCols.find(c => /region|stratum|unit|group|subnational|province|district|indicator/i.test(c)) || "";
        if (!allCols.includes(dvState.xCol)) dvState.xCol = defaultX;
        if (!numCols.includes(dvState.yCol)) dvState.yCol = defaultY;
        if (dvState.grpCol && !allCols.includes(dvState.grpCol)) dvState.grpCol = defaultG;
        if (dvState.grpCol === "" && defaultG && dvState._lastPlotFile !== pv.filename) dvState.grpCol = defaultG;
        dvState._lastPlotFile = pv.filename;
        plotSection = `<div style="background:#fff;border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin:8px 0">
          <div class="controls" style="margin-bottom:8px">
            <label>X: <select id="dv-px">${allCols.map(c=>`<option value="${esc(c)}" ${c===dvState.xCol?'selected':''}>${esc(c)}</option>`).join("")}</select></label>
            <label>Y: <select id="dv-py">${numCols.map(c=>`<option value="${esc(c)}" ${c===dvState.yCol?'selected':''}>${esc(c)}</option>`).join("")}</select></label>
            <label>Group: <select id="dv-pg"><option value="">(none)</option>${allCols.map(c=>`<option value="${esc(c)}" ${c===dvState.grpCol?'selected':''}>${esc(c)}</option>`).join("")}</select></label>
            <button class="dl-btn" id="dv-dl-svg">Download SVG</button>
            <span class="mini-sub">Sampled ${pd.n_sampled} of ${pd.n_total} rows</span>
          </div>
          <div class="svg-wrap" id="dv-plot-svg">${makeEmpiricalCsvSVG(pd, dvState.xCol, dvState.yCol, dvState.grpCol)}</div>
        </div>`;
      }
      pvHost.innerHTML = `<div class="note-box" style="margin:0 0 12px">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
          <span><b>CSV Inspector: <code>${esc(pv.filename)}</code></b> (${pv.n_rows} rows) <span class="pill ${rolePillCls(pv.model_role)}">${esc(pv.model_role||"UNMAPPED")}</span></span>
          <a href="#" id="dv-close-pv" style="color:#1e40af;font-weight:600">Close inspector</a>
        </div>
        ${pv.model_treatment ? `<div style="font-size:11.5px;margin-top:4px;color:#1e3a8a"><b>Model treatment:</b> ${esc(pv.model_treatment)}</div>` : ""}
        ${plotSection}
        ${(pv.preview_rows||[]).length ? `<div style="overflow-x:auto;margin-top:6px"><table style="background:#fff">
          <thead><tr>${(pv.cols||[]).slice(0,10).map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>
          <tbody>${pv.preview_rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
        </table></div>` : ""}
      </div>`;
      const closeBtn = document.getElementById("dv-close-pv");
      if (closeBtn) closeBtn.onclick = e => { e.preventDefault(); dvState.previewFile = ""; drawTable(); };
      const px = document.getElementById("dv-px"), py = document.getElementById("dv-py"), pg = document.getElementById("dv-pg"), dl = document.getElementById("dv-dl-svg");
      if (px) px.onchange = e => { dvState.xCol = e.target.value; drawTable(); };
      if (py) py.onchange = e => { dvState.yCol = e.target.value; drawTable(); };
      if (pg) pg.onchange = e => { dvState.grpCol = e.target.value; drawTable(); };
      if (dl) dl.onclick = () => downloadSvgFrom("dv-plot-svg", pv.filename.replace(/\.csv$/i,"") + ".svg");
    } else {
      pvHost.innerHTML = "";
    }

    document.getElementById("dv-table").innerHTML = `<table>
      <thead><tr><th>File</th><th>Role / Type</th><th class="num">Size / Rows</th><th>Source &amp; Link</th><th>Description &amp; Extracted Columns</th></tr></thead>
      <tbody>` + flt.map(f => {
        const canOpen = (f.preview_rows||[]).length > 0 || !!f.plot_data;
        const ps = provByFile[f.filename];
        const provTag = ps
          ? ` · <span class="pill ${ps.digest_status==='stale_digest'||ps.digest_status==='source_missing'?'pill-bad':'pill-purple'}">${(ps.derived_observations||[]).length} obs${ps.digest_status==='stale_digest'?' · STALE':''}</span>`
          : "";
        return `<tr class="${canOpen ? 'clickable' : ''} ${f.filename===dvState.previewFile?'selected':''}" data-fn="${esc(f.filename)}">
          <td><b><code>${esc(f.filename)}</code></b><div style="font-size:10.5px;color:#64748b">sha256: ${esc(f.sha256 || "—")}${canOpen ? ' · <span style="color:#2563eb;font-weight:600">click to inspect/plot</span>' : ''}${f.from_wayback ? ' · <span class="pill pill-warn">Wayback</span>' : ''}${provTag}</div></td>
          <td><div><span class="pill ${rolePillCls(f.model_role)}">${esc(f.model_role||"UNMAPPED")}</span></div><div style="margin-top:3px"><span class="pill ${f.ext==='csv'?'pill-ok':(f.ext==='pdf'?'pill-blue':'pill-gray')}">${esc(f.ext.toUpperCase())}</span></div></td>
          <td class="num">${f.size_kb != null ? f.size_kb + " KB" : "—"}${f.n_rows != null ? `<div style="font-size:11px;color:#0f172a"><b>${f.n_rows}</b> rows</div>` : ""}</td>
          <td style="max-width:250px"><div style="font-weight:600;font-size:12px">${esc(f.source || "—")}</div>${f.url ? `<a class="src-link" href="${esc(f.url)}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()">${esc(f.url)}</a>` : `<span style="font-size:11px;color:#94a3b8">No URL recorded</span>`}</td>
          <td><div style="font-size:11.5px;color:#334155">${esc(f.description || "—")}</div>${f.model_treatment ? `<div style="font-size:11px;color:#1e40af;margin-top:2px"><b>Model:</b> ${esc(f.model_treatment)}</div>` : ""}${(f.cols||[]).length ? `<div style="margin-top:3px">${f.cols.slice(0,8).map(c => `<span class="col-chip">${esc(c)}</span>`).join("")}${f.cols.length > 8 ? `<span class="col-chip">+${f.cols.length - 8}</span>` : ""}</div>` : ""}</td>
        </tr>`;
      }).join("") + `</tbody></table>`;
    document.querySelectorAll("#dv-table tr[data-fn]").forEach(tr => {
      tr.onclick = () => {
        const fn = tr.getAttribute("data-fn");
        const hit = files.find(x => x.filename === fn);
        if (hit && ((hit.preview_rows||[]).length || hit.plot_data)) { dvState.previewFile = (dvState.previewFile === fn ? "" : fn); drawTable(); }
      };
    });
  }
  document.getElementById("dv-role").onchange = e => { dvState.role = e.target.value; drawTable(); };
  document.getElementById("dv-ext").onchange = e => { dvState.ext = e.target.value; drawTable(); };
  document.getElementById("dv-q").oninput = e => { dvState.q = e.target.value; drawTable(); };
  drawTable();
}

function makeForestSparkSVG(p, showPrior){
  const W = 210, H = 22, pad = 8, iw = W - 2 * pad;
  const vals = [];
  if (p.post_q025 != null) vals.push(p.post_q025);
  if (p.post_q975 != null) vals.push(p.post_q975);
  if (p.post_median != null) vals.push(p.post_median);
  if (showPrior) {
    if (p.prior_q025 != null) vals.push(p.prior_q025);
    if (p.prior_q975 != null) vals.push(p.prior_q975);
    if (p.lo != null) vals.push(p.lo);
    if (p.hi != null) vals.push(p.hi);
  }
  if (!vals.length) return `<span class="diag-muted">—</span>`;
  let xmin = arrMin(vals), xmax = arrMax(vals);
  if (xmin === xmax) { xmin -= 0.5; xmax += 0.5; }
  const sp = xmax - xmin; xmin -= 0.06 * sp; xmax += 0.06 * sp;
  const sx = v => pad + Math.max(0, Math.min(1, (v - xmin) / (xmax - xmin))) * iw;
  const flagged = !!p.rhat_inf || (p.rhat != null && p.rhat > 1.05) || (p.boundary_mass != null && p.boundary_mass >= 0.10);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="display:block;vertical-align:middle">`;
  svg += `<line x1="${pad}" y1="${H/2}" x2="${W-pad}" y2="${H/2}" stroke="#e2e8f0" stroke-width="1"/>`;
  if (showPrior && p.lo != null) svg += `<line x1="${sx(p.lo).toFixed(1)}" y1="2" x2="${sx(p.lo).toFixed(1)}" y2="${H-2}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1"/>`;
  if (showPrior && p.hi != null) svg += `<line x1="${sx(p.hi).toFixed(1)}" y1="2" x2="${sx(p.hi).toFixed(1)}" y2="${H-2}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1"/>`;
  if (showPrior && p.prior_q025 != null && p.prior_q975 != null) {
    const x0 = sx(p.prior_q025), x1 = sx(p.prior_q975);
    svg += `<rect x="${x0.toFixed(1)}" y="6" width="${Math.max(2, x1-x0).toFixed(1)}" height="10" rx="2" fill="rgba(148,163,184,0.32)"/>`;
  }
  if (p.post_q025 != null && p.post_q975 != null) {
    svg += `<line x1="${sx(p.post_q025).toFixed(1)}" y1="${H/2}" x2="${sx(p.post_q975).toFixed(1)}" y2="${H/2}" stroke="${flagged?'#dc2626':'#2563eb'}" stroke-width="3.2" stroke-linecap="round"/>`;
  }
  if (p.post_q25 != null && p.post_q75 != null) {
    svg += `<line x1="${sx(p.post_q25).toFixed(1)}" y1="${H/2}" x2="${sx(p.post_q75).toFixed(1)}" y2="${H/2}" stroke="${flagged?'#991b1b':'#1e3a8a'}" stroke-width="6" stroke-linecap="round"/>`;
  }
  if (p.post_median != null) {
    const tid = addTip([
      {text: p.name, bold:true},
      `Posterior median: ${fmtSig(p.post_median)}` + (p.post_q025!=null ? ` [${fmtSig(p.post_q025)}, ${fmtSig(p.post_q975)}]` : ""),
      p.prior_q025!=null ? `Prior 95%${p.prior_approx?" (approx)":""}: [${fmtSig(p.prior_q025)}, ${fmtSig(p.prior_q975)}]` : "",
      p.variance_contraction!=null ? `Variance contraction: ${(p.variance_contraction*100).toFixed(1)}%` : "",
      p.boundary_mass!=null ? `Boundary mass: ${(p.boundary_mass*100).toFixed(1)}%` : ""
    ].filter(Boolean));
    svg += `<circle cx="${sx(p.post_median).toFixed(1)}" cy="${H/2}" r="4.2" fill="${flagged?'#dc2626':'#0f172a'}" stroke="#fff" stroke-width="1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  }
  return svg + `</svg>`;
}

function makeCornerPlotSVG(hyp, selParams, opts){
  const draws = hyp?.draws || { n: 0, columns: [], values: {} };
  const k = selParams.length;
  if (!draws.n || k < 2) return `<div style="padding:18px;color:#64748b;font-size:12.5px">Select at least 2 parameters with persisted posterior draws to render the Pair / Corner Plot.</div>`;
  const cell = k <= 4 ? 175 : (k <= 5 ? 148 : 124);
  const gap = 10, padL = 56, padB = 34, padT = 16, padR = 14;
  const W = padL + k * cell + (k - 1) * gap + padR;
  const H = padT + k * cell + (k - 1) * gap + padB;
  const pMetaByName = {};
  (hyp.parameters || []).forEach(p => { pMetaByName[p.name] = p; });
  const idSrc = Array.isArray(draws.group) && draws.group.length === draws.n
    ? { arr: draws.group, lbl: "Group" }
    : (Array.isArray(draws.walker) && draws.walker.length === draws.n
      ? { arr: draws.walker, lbl: "Walker" }
      : (Array.isArray(draws.chain) && draws.chain.length === draws.n ? { arr: draws.chain, lbl: "Chain/Group" } : null));
  const chains = (opts.colorByChain && idSrc) ? idSrc.arr : null;
  const chainLbl = idSrc ? idSrc.lbl : "Chain";
  const uniqChains = chains ? [...new Set(chains)].sort((a,b)=>a-b) : [];

  const ranges = {};
  selParams.forEach(nm => {
    const arr = (draws.values[nm] || []).filter(v => v != null && Number.isFinite(v));
    let lo = arr.length ? arrMin(arr) : 0, hi = arr.length ? arrMax(arr) : 1;
    const pm = pMetaByName[nm];
    if (opts.showPrior && pm) {
      if (pm.prior_q025 != null) lo = Math.min(lo, pm.prior_q025);
      if (pm.prior_q975 != null) hi = Math.max(hi, pm.prior_q975);
      if (pm.lo != null) lo = Math.min(lo, pm.lo);
      if (pm.hi != null) hi = Math.max(hi, pm.hi);
    }
    const sp = (hi - lo) || 1;
    ranges[nm] = [lo - 0.05 * sp, hi + 0.05 * sp];
  });

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${Math.min(W, 980)}px;display:block">`;
  for (let row = 0; row < k; row++) {
    const yName = selParams[row];
    const yArr = draws.values[yName] || [];
    const [ylo, yhi] = ranges[yName];
    const y0 = padT + row * (cell + gap);
    for (let col = 0; col <= row; col++) {
      const xName = selParams[col];
      const xArr = draws.values[xName] || [];
      const [xlo, xhi] = ranges[xName];
      const x0 = padL + col * (cell + gap);
      svg += `<rect x="${x0}" y="${y0}" width="${cell}" height="${cell}" fill="#fcfdff" stroke="#cbd5e1" stroke-width="1"/>`;
      if (row === col) {
        // Diagonal marginal histogram + posterior median + optional prior range bar
        const nBins = 14, bins = new Array(nBins).fill(0);
        const fin = xArr.filter(v => v != null && Number.isFinite(v));
        fin.forEach(v => {
          const b = Math.min(nBins - 1, Math.max(0, Math.floor(((v - xlo) / Math.max(xhi - xlo, 1e-12)) * nBins)));
          bins[b]++;
        });
        const bMax = arrMax(bins, 1);
        const bw = (cell - 8) / nBins;
        const pm = pMetaByName[xName];
        if (opts.showPrior && pm && pm.prior_q025 != null && pm.prior_q975 != null) {
          const px0 = x0 + 4 + Math.max(0, Math.min(1, (pm.prior_q025 - xlo) / (xhi - xlo))) * (cell - 8);
          const px1 = x0 + 4 + Math.max(0, Math.min(1, (pm.prior_q975 - xlo) / (xhi - xlo))) * (cell - 8);
          svg += `<rect x="${px0.toFixed(1)}" y="${y0+4}" width="${Math.max(2, px1-px0).toFixed(1)}" height="7" rx="2" fill="rgba(148,163,184,0.45)"/>`;
        }
        bins.forEach((cnt, b) => {
          const bh = (cnt / bMax) * (cell - 26);
          svg += `<rect x="${(x0+4+b*bw).toFixed(1)}" y="${(y0+cell-4-bh).toFixed(1)}" width="${Math.max(2, bw-1).toFixed(1)}" height="${bh.toFixed(1)}" fill="rgba(37,99,235,0.62)"/>`;
        });
        if (pm && pm.post_median != null) {
          const mx = x0 + 4 + Math.max(0, Math.min(1, (pm.post_median - xlo) / (xhi - xlo))) * (cell - 8);
          svg += `<line x1="${mx.toFixed(1)}" y1="${y0+14}" x2="${mx.toFixed(1)}" y2="${y0+cell-4}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="3,2"/>`;
        }
        svg += `<text x="${x0+cell/2}" y="${y0+15}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">${esc(xName.slice(0,16))}</text>`;
      } else {
        // Lower-triangle scatter + Pearson r badge
        let sxSum = 0, sySum = 0, nPair = 0;
        const pts = [];
        for (let i = 0; i < draws.n; i++) {
          const xv = xArr[i], yv = yArr[i];
          if (xv == null || yv == null || !Number.isFinite(xv) || !Number.isFinite(yv)) continue;
          pts.push({ x: xv, y: yv, c: chains ? chains[i] : 0 });
          sxSum += xv; sySum += yv; nPair++;
        }
        let rVal = null;
        if (nPair >= 6) {
          const mx = sxSum / nPair, my = sySum / nPair;
          let sxx = 0, syy = 0, sxy = 0;
          pts.forEach(pt => { const dx = pt.x - mx, dy = pt.y - my; sxx += dx*dx; syy += dy*dy; sxy += dx*dy; });
          if (sxx > 1e-18 && syy > 1e-18) rVal = sxy / Math.sqrt(sxx * syy);
        }
        pts.forEach(pt => {
          const px = x0 + 5 + Math.max(0, Math.min(1, (pt.x - xlo) / Math.max(xhi - xlo, 1e-12))) * (cell - 10);
          const py = y0 + cell - 5 - Math.max(0, Math.min(1, (pt.y - ylo) / Math.max(yhi - ylo, 1e-12))) * (cell - 10);
          const ci = chains ? uniqChains.indexOf(pt.c) : 0;
          svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.0" fill="${COLORS[Math.max(0,ci)%COLORS.length]}" fill-opacity="0.52"/>`;
        });
        if (rVal != null && Number.isFinite(rVal)) {
          const absR = Math.abs(rVal);
          const rCol = absR >= 0.85 ? "#dc2626" : (absR >= 0.70 ? "#d97706" : "#64748b");
          const rBg = absR >= 0.85 ? "#fee2e2" : (absR >= 0.70 ? "#fef3c7" : "rgba(241,245,249,0.85)");
          svg += `<rect x="${x0+cell-52}" y="${y0+4}" width="48" height="15" rx="3" fill="${rBg}"/><text x="${x0+cell-28}" y="${y0+14.5}" text-anchor="middle" font-size="9.5" font-weight="${absR>=0.70?'700':'500'}" fill="${rCol}">r=${rVal.toFixed(2)}</text>`;
        }
      }
      if (col === 0 && row > 0) {
        svg += `<text x="${padL-6}" y="${y0+cell/2+3}" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">${esc(yName.slice(0,10))}</text>`;
      }
      if (row === k - 1) {
        svg += `<text x="${x0+4}" y="${y0+cell+12}" font-size="8.5" fill="#64748b">${fmtSig(xlo)}</text>`;
        svg += `<text x="${x0+cell-4}" y="${y0+cell+12}" text-anchor="end" font-size="8.5" fill="#64748b">${fmtSig(xhi)}</text>`;
        svg += `<text x="${x0+cell/2}" y="${y0+cell+25}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">${esc(xName.slice(0,14))}</text>`;
      }
    }
  }
  svg += `</svg>`;
  const leg = chains ? `<div class="legend" style="margin:4px 0 8px">${uniqChains.slice(0,12).map((c,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(chainLbl)} ${esc(c)}</span>`).join("")}${uniqChains.length>12?`<span class="mini-sub">(+${uniqChains.length-12} more)</span>`:""}</div>` : "";
  return leg + svg;
}

function renderPosteriorView(run){
  const post = run.posterior || { present: false, hypothesis_order: [], hypotheses: {}, total_flags: 0 };
  const pane = document.getElementById("subview-pane");
  if (!post.present || !(post.hypothesis_order || []).length) {
    pane.innerHTML = `<div class="card"><h2>Posterior Diagnostics &amp; Corner Plot</h2><p class="desc">No posterior parameter summaries or draws recorded yet for this run. Once Stage 2a writes <code>output/posterior_diagnostics.json</code>, <code>output/calibration.json</code>, or <code>output/posterior_draws*.csv</code>, parameter forest plots, convergence metrics, and interactive corner plots appear here automatically.</p></div>`;
    return;
  }
  if (!postUiByRun[run.job_id]) {
    postUiByRun[run.job_id] = { hyp: post.hypothesis_order[0], showPrior: true, colorByChain: true, selectedParams: null, userEdited: false };
  }
  const pui = postUiByRun[run.job_id];
  if (!post.hypotheses[pui.hyp]) { pui.hyp = post.hypothesis_order[0]; pui.selectedParams = null; pui.userEdited = false; }
  const hyp = post.hypotheses[pui.hyp];
  const params = hyp.parameters || [];
  const draws = hyp.draws || { n: 0, columns: [], values: {} };
  const fs = hyp.flags_summary || {};
  const collin = hyp.collinear_pairs || [];
  const chains = hyp.chain_loglik_agreement || [];

  // Default top 5 interesting params for corner plot; auto-reinitializes when draws arrive during live polling
  const availCols = draws.columns || [];
  const needsInit = !Array.isArray(pui.selectedParams)
    || (!pui.userEdited && pui.selectedParams.length === 0 && availCols.length > 0)
    || !pui.selectedParams.every(c => availCols.includes(c));
  if (needsInit) {
    const colSet = new Set();
    collin.slice(0, 3).forEach(cp => { if (availCols.includes(cp.p1)) colSet.add(cp.p1); if (availCols.includes(cp.p2)) colSet.add(cp.p2); });
    const ranked = params.slice().sort((a,b) => {
      const fa = ((a.rhat_inf||(a.rhat||0)>1.05)?4:0) + ((a.boundary_mass||0)>=0.10?2:0) + (colSet.has(a.name)?3:0) + (a.variance_contraction||0);
      const fb = ((b.rhat_inf||(b.rhat||0)>1.05)?4:0) + ((b.boundary_mass||0)>=0.10?2:0) + (colSet.has(b.name)?3:0) + (b.variance_contraction||0);
      return fb - fa;
    }).map(p => p.name).filter(n => availCols.includes(n));
    const initSel = [];
    ranked.forEach(n => { if (initSel.length < 5 && !initSel.includes(n)) initSel.push(n); });
    availCols.forEach(n => { if (initSel.length < 5 && !initSel.includes(n)) initSel.push(n); });
    pui.selectedParams = initSel;
  }

  const isDegen = !!hyp.degenerate;
  const nFlagTot = (fs.n_bad_rhat||0) + (fs.n_low_ess||0) + (fs.n_low_tail_ess||0) + (fs.n_boundary||0) + (fs.n_flagged_chains||0) + (isDegen?1:0);
  const densityKinds = [...new Set(chains.map(c => c.density_kind).filter(Boolean))];
  const densityLbl = densityKinds.includes("surrogate_loglik") ? "Surrogate Log-Likelihood" : "Exact Log-Likelihood";
  const hasChainIds = !!(draws.group || draws.walker || draws.chain);
  pane.innerHTML = `
    ${isDegen ? `<div class="warn-banner" style="background:#fef2f2;border-color:#fca5a5;color:#991b1b"><b>DEGENERATE SAMPLER (${esc(hyp.label)}):</b> ${esc(hyp.stopped_reason || "Sampler returned a degenerate posterior — intervals and convergence metrics are invalid.")}</div>` : ""}
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Hypothesis &amp; Source</div><div class="val" style="font-size:16px">${esc(hyp.label)} ${hyp.stacking_weight!=null?`<span class="pill pill-blue">${fmtPct(hyp.stacking_weight)}</span>`:""}</div><div class="meta">${esc(hyp.source||"")}</div></div>
      <div class="kpi"><div class="lbl">Free Parameters</div><div class="val">${params.length}</div><div class="meta">${fs.n_boundary||0} boundary-crowded (≥10%)</div></div>
      <div class="kpi"><div class="lbl">Convergence Flags</div><div class="val">${isDegen?'<span class="pill pill-bad">DEGENERATE</span>':(nFlagTot===0?'<span class="pill pill-ok">0 flagged</span>':`<span class="pill pill-bad">${nFlagTot} flagged</span>`)}</div><div class="meta">R̂&gt;1.05: ${fs.n_bad_rhat||0} · ESS&lt;200: ${fs.n_low_ess||0} · Tail&lt;100: ${fs.n_low_tail_ess||0}</div></div>
      <div class="kpi"><div class="lbl">Collinear Pairs (|r|≥0.70)</div><div class="val">${collin.length?`<span class="pill pill-warn">${collin.length} pairs</span>`:'<span class="pill pill-ok">0</span>'}</div><div class="meta">Draws persisted: ${draws.n||0}${draws.n_total&&draws.n_total>draws.n?` / ${draws.n_total}`:""}${hasChainIds?' (chain/group IDs)':''}${draws.weighted?' · weighted':''}</div></div>
    </div>
    ${post.hypothesis_order.length > 1 ? `<div class="controls"><b>Hypothesis:</b> <div class="mode-pills" id="post-hyp-pills">${post.hypothesis_order.map(hk=>`<button class="mode-pill ${hk===pui.hyp?'active':''}" data-phyp="${esc(hk)}">${esc(hk)}</button>`).join("")}</div></div>` : ""}
    ${collin.length ? `<div class="card">
      <h2>Strongly Collinear Parameter Pairs (|r| ≥ 0.70) <span class="pill pill-warn">${collin.length}</span></h2>
      <p class="desc">High posterior correlations indicate structural trade-offs (e.g., transmission rate vs. reporting or susceptibility vs. efficacy) that can stall samplers or explain trial-vs-macro tensions.</p>
      <div class="metric-chips">${collin.map(c=>`<span class="metric-chip" style="border-color:${Math.abs(c.r)>=0.85?'#fca5a5':'#fcd34d'};background:${Math.abs(c.r)>=0.85?'#fef2f2':'#fffbeb'}"><code>${esc(c.p1)}</code> ↔ <code>${esc(c.p2)}</code>: <b class="${Math.abs(c.r)>=0.85?'diag-bad':'diag-warn'}">r = ${c.r>=0?'+':''}${fmt(c.r,3)}</b></span>`).join("")}</div>
    </div>` : ""}
    <div class="card">
      <h2>Parameter Forest Plot &amp; Diagnostics <span style="display:inline-flex;gap:8px;align-items:center"><div class="mode-pills"><button class="mode-pill ${!pui.showPrior?'active':''}" id="pf-post">Fit to posterior</button><button class="mode-pill ${pui.showPrior?'active':''}" id="pf-prior">Show prior breadth</button></div></span></h2>
      <p class="desc">Passive diagnostics rule: cells remain muted neutral when healthy or unrecorded (<code>—</code>) and are highlighted <b>only</b> where flagged (red <code>R̂ &gt; 1.05</code> or <code>boundary ≥ 10%</code>; amber <code>ESS &lt; 200</code> or <code>Tail-ESS &lt; 100</code>).</p>
      <div class="scroll-tbl" data-scroll-key="post-params" style="max-height:540px"><table>
        <thead><tr><th>Parameter</th><th>Prior / Posterior 95% CI</th><th class="num">Median [95% CI]</th><th class="num">Contraction</th><th class="num">Boundary</th><th class="num">R̂</th><th class="num">Bulk ESS</th><th class="num">Tail ESS</th><th class="num">MCSE</th></tr></thead>
        <tbody>${params.map(p => {
          const isInfR = !!p.rhat_inf || (p.rhat != null && p.rhat >= 999);
          const rCls = (isInfR || (p.rhat != null && p.rhat > 1.05)) ? "diag-bad" : "diag-muted";
          const rTxt = isInfR ? "∞" : (p.rhat != null ? fmt(p.rhat, 4) : "—");
          const eCls = p.ess == null ? "diag-muted" : (p.ess < 200 ? "diag-warn" : "diag-muted");
          const tCls = p.tail_ess == null ? "diag-muted" : (p.tail_ess < 100 ? "diag-warn" : "diag-muted");
          const bCls = p.boundary_mass == null ? "diag-muted" : (p.boundary_mass >= 0.10 ? "diag-bad" : "diag-muted");
          return `<tr>
            <td><b><code>${esc(p.name)}</code></b>${p.source?`<div style="font-size:10.5px;color:#64748b;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(p.source)}">${esc(p.source)}</div>`:""}</td>
            <td>${makeForestSparkSVG(p, pui.showPrior)}</td>
            <td class="num"><b>${fmtSig(p.post_median)}</b>${p.post_q025!=null?`<div style="font-size:10.5px;color:#64748b">[${fmtSig(p.post_q025)}, ${fmtSig(p.post_q975)}]</div>`:""}</td>
            <td class="num">${p.variance_contraction!=null?fmtPct(p.variance_contraction):'<span class="diag-muted">—</span>'}</td>
            <td class="num ${bCls}">${p.boundary_mass!=null?fmtPct(p.boundary_mass):"—"}</td>
            <td class="num ${rCls}">${rTxt}</td>
            <td class="num ${eCls}">${p.ess!=null?fmt(p.ess,1):"—"}</td>
            <td class="num ${tCls}">${p.tail_ess!=null?fmt(p.tail_ess,1):"—"}</td>
            <td class="num diag-muted">${p.mcse!=null?fmtSig(p.mcse):"—"}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>
    </div>
    ${chains.length ? `<div class="card">
      <h2>Chain Log-Likelihood Agreement <span style="display:inline-flex;gap:6px;align-items:center"><span class="pill pill-gray">${esc(densityLbl)}</span><span class="pill ${fs.n_flagged_chains?'pill-bad':'pill-ok'}">${fs.n_flagged_chains||0} flagged / ${chains.length} chains</span></span></h2>
      <p class="desc">Compares each walker's stationary mean ${esc(densityLbl.toLowerCase())} against the leave-one-out median of other walkers to catch frozen chains, non-finite draws, or trapped local modes.</p>
      <div class="scroll-tbl" data-scroll-key="post-chains" style="max-height:280px"><table>
        <thead><tr><th>Chain / Group</th><th class="num">Draws</th><th class="num">Mean LL ± SD</th><th class="num">Δ vs Others</th><th class="num">Z-Score</th><th>Status</th></tr></thead>
        <tbody>${chains.slice().sort((a,b)=>(b.flagged?1:0)-(a.flagged?1:0)||a.chain-b.chain).map(c=>`<tr style="${c.flagged?'background:#fef2f2':''}">
          <td><b>Chain ${esc(c.chain)}</b> <span class="mini-sub">(group ${esc(c.group)})</span></td>
          <td class="num">${esc(c.n_draws)}${c.n_invalid?` <span class="pill pill-bad">${esc(c.n_invalid)} non-finite</span>`:""}</td>
          <td class="num">${c.mean_ll!=null?fmt(c.mean_ll,2):"—"} ± ${c.sd_ll!=null?fmt(c.sd_ll,2):"—"}</td>
          <td class="num ${c.flagged?'diag-bad':'diag-muted'}">${c.delta_ll!=null?(c.delta_ll>=0?'+':'')+fmt(c.delta_ll,2):"—"}</td>
          <td class="num ${c.flagged?'diag-bad':'diag-muted'}">${c.z_score!=null?fmt(c.z_score,2):"—"}</td>
          <td>${c.frozen?'<span class="pill pill-bad">FROZEN</span>':(c.n_invalid?'<span class="pill pill-bad">NON-FINITE</span>':(c.flagged?'<span class="pill pill-bad">OUTLIER</span>':'<span class="diag-muted">OK</span>'))}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    <div class="card">
      <h2>Interactive Pair / Corner Plot <span style="display:inline-flex;gap:8px;align-items:center">${draws.n?`<button class="dl-btn" id="corner-dl-svg">Download SVG</button>`:""}</span></h2>
      ${draws.n ? `
        <p class="desc">Select 2–7 parameters to inspect marginal histograms (diagonal) and 2D posterior correlations (lower triangle). Correlation badges highlight <b>only</b> when <code>|r| ≥ 0.70</code>.</p>
        <div class="controls">
          <div class="mode-pills"><button class="mode-pill ${!pui.showPrior?'active':''}" id="cp-post">Fit to posterior</button><button class="mode-pill ${pui.showPrior?'active':''}" id="cp-prior">Show prior breadth</button></div>
          ${hasChainIds ? `<label><input type="checkbox" id="cp-chain" ${pui.colorByChain?'checked':''}/> Color by chain/group</label>` : `<span class="mini-sub">Single-sample draws (no chain/group IDs persisted)</span>`}
          <span class="mini-sub">Showing ${pui.selectedParams.length} / ${availCols.length} params · ${draws.n} thinned draws</span>
        </div>
        <div class="param-chips" id="cp-params">${availCols.map(c=>{ const chk=pui.selectedParams.includes(c); return `<label class="param-chip ${chk?'checked':''}"><input type="checkbox" data-cp-param="${esc(c)}" ${chk?'checked':''}/> ${esc(c)}</label>`; }).join("")}</div>
        <div class="svg-wrap" id="corner-svg">${makeCornerPlotSVG(hyp, pui.selectedParams, pui)}</div>
      ` : `<p class="desc">No draw sample persisted for this hypothesis — pair/corner plot unavailable (pass <code>diagnostics_out_path="output/posterior_diagnostics.json"</code> on full-train fits or save <code>output/posterior_draws*.csv</code> to enable).</p>`}
    </div>
  `;

  pane.querySelectorAll("[data-phyp]").forEach(b => { b.onclick = () => { pui.hyp = b.getAttribute("data-phyp"); pui.selectedParams = null; pui.userEdited = false; renderPosteriorView(run); }; });
  const pfPost = document.getElementById("pf-post"), pfPrior = document.getElementById("pf-prior");
  if (pfPost) pfPost.onclick = () => { pui.showPrior = false; renderPosteriorView(run); };
  if (pfPrior) pfPrior.onclick = () => { pui.showPrior = true; renderPosteriorView(run); };
  const cpPost = document.getElementById("cp-post"), cpPrior = document.getElementById("cp-prior"), cpChain = document.getElementById("cp-chain"), cpDl = document.getElementById("corner-dl-svg");
  if (cpPost) cpPost.onclick = () => { pui.showPrior = false; renderPosteriorView(run); };
  if (cpPrior) cpPrior.onclick = () => { pui.showPrior = true; renderPosteriorView(run); };
  if (cpChain) cpChain.onchange = e => { pui.colorByChain = e.target.checked; renderPosteriorView(run); };
  if (cpDl) cpDl.onclick = () => downloadSvgFrom("corner-svg", `${run.job_id}_${pui.hyp}_corner.svg`);
  pane.querySelectorAll("[data-cp-param]").forEach(inp => {
    inp.onchange = () => {
      pui.userEdited = true;
      const nm = inp.getAttribute("data-cp-param");
      if (inp.checked) {
        if (!pui.selectedParams.includes(nm)) {
          if (pui.selectedParams.length >= 7) { inp.checked = false; return; }
          pui.selectedParams.push(nm);
        }
      } else {
        pui.selectedParams = pui.selectedParams.filter(x => x !== nm);
      }
      renderPosteriorView(run);
    };
  });
}

function renderModelView(run){
  const ms = run.model_sources || { present: false, files: [], excluded_while_sealed: 0 };
  const files = ms.files || [];
  const pane = document.getElementById("subview-pane");
  if (!ms.present || !files.length) {
    pane.innerHTML = `<div class="card"><h2>Model &amp; Contract Source</h2><p class="desc">No model or contract files available in this workspace yet.</p></div>`;
    return;
  }
  if (!modelUiByRun[run.job_id]) modelUiByRun[run.job_id] = { path: files[0].path };
  const mui = modelUiByRun[run.job_id];
  if (!files.some(f => f.path === mui.path)) mui.path = files[0].path;
  const active = files.find(f => f.path === mui.path) || files[0];
  const lines = String(active.content || "").split("\n");
  pane.innerHTML = `<div class="card">
    <h2>Model &amp; Contract Source <span style="display:inline-flex;gap:8px;align-items:center"><span class="pill pill-gray">${files.length} files</span>${ms.excluded_while_sealed?`<span class="pill pill-blue">${ms.excluded_while_sealed} Stage-2b+ script(s) hidden while sealed</span>`:""}<button class="dl-btn" id="model-copy-btn">Copy Source</button></span></h2>
    <p class="desc">Read-only, secret-scrubbed view of contracts and <code>model/*.py</code> sources (${active.n_lines} lines · ${active.size_kb} KB${active.truncated?' · truncated at 20 KiB':''}).</p>
    <div class="file-pills">${files.map(f=>`<button class="file-pill ${f.path===active.path?'active':''}" data-mfile="${esc(f.path)}">${esc(f.path)}</button>`).join("")}</div>
    <div class="code-shell" data-scroll-key="model-src"><table class="code-tbl"><tbody>${lines.map((ln,i)=>`<tr><td class="code-ln">${i+1}</td><td>${esc(ln)}</td></tr>`).join("")}</tbody></table></div>
  </div>`;
  pane.querySelectorAll("[data-mfile]").forEach(b => { b.onclick = () => { mui.path = b.getAttribute("data-mfile"); renderModelView(run); }; });
  const cpBtn = document.getElementById("model-copy-btn");
  if (cpBtn) cpBtn.onclick = () => {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(active.content || "").then(() => {
        const old = cpBtn.textContent; cpBtn.textContent = "Copied!";
        setTimeout(() => { cpBtn.textContent = old; }, 1400);
      }).catch(() => {});
    }
  };
}

function makeScenarioBarSVG(rows, metric){
  if (!rows.length) return `<div style="padding:16px;color:#64748b">No scenarios for this filter.</div>`;
  const rowH = 30, W = 780, pad = {l:210, r:90, t:18, b:32}, H = Math.max(140, pad.t + pad.b + rows.length * rowH);
  const iw = W - pad.l - pad.r;
  const allV = [0];
  rows.forEach(r => { allV.push(r.point); if (r.ci_low != null) allV.push(r.ci_low); if (r.ci_high != null) allV.push(r.ci_high); });
  let vmin = arrMin(allV), vmax = arrMax(allV);
  const sp = (vmax - vmin) || 1;
  vmin = vmin < 0 ? vmin - 0.14 * sp : 0; vmax += 0.14 * sp;
  const sx = v => pad.l + ((v - vmin) / Math.max(vmax - vmin, 1e-9)) * iw;
  const x0 = sx(0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  for (let i = 0; i <= 4; i++) {
    const v = vmin + (i/4)*(vmax-vmin), xx = sx(v);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H-pad.b}" stroke="#e2e8f0"/><text x="${xx.toFixed(1)}" y="${H-12}" text-anchor="middle" font-size="9.5" fill="#64748b">${fmtSig(v)}</text>`;
  }
  svg += `<line x1="${x0.toFixed(1)}" y1="${pad.t}" x2="${x0.toFixed(1)}" y2="${H-pad.b}" stroke="#64748b" stroke-width="1.2"/>`;
  rows.forEach((r, idx) => {
    const cy = pad.t + (idx + 0.5) * rowH;
    const xp = sx(r.point), bx = Math.min(x0, xp), bw = Math.max(2, Math.abs(xp - x0));
    const col = COLORS[idx % COLORS.length];
    const tid = addTip([{text:`${r.scenario} · ${metric}`, bold:true}, `Point: ${fmtSig(r.point)}`, r.ci_low!=null?`95% CI: [${fmtSig(r.ci_low)}, ${fmtSig(r.ci_high)}]`:"", r.perspective?`Perspective: ${r.perspective}`:""].filter(Boolean));
    svg += `<text x="${pad.l-8}" y="${cy+4}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">${esc(r.scenario.slice(0,28))}</text>`;
    svg += `<rect x="${bx.toFixed(1)}" y="${(cy-8).toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${col}" fill-opacity="0.72" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    if (r.ci_low != null && r.ci_high != null) {
      const xl = sx(r.ci_low), xh = sx(r.ci_high);
      svg += `<line x1="${xl.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xh.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
      svg += `<line x1="${xl.toFixed(1)}" y1="${(cy-4).toFixed(1)}" x2="${xl.toFixed(1)}" y2="${(cy+4).toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`;
      svg += `<line x1="${xh.toFixed(1)}" y1="${(cy-4).toFixed(1)}" x2="${xh.toFixed(1)}" y2="${(cy+4).toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`;
    }
    const rightEdge = Math.max(xp, r.ci_high != null ? sx(r.ci_high) : xp);
    const leftEdge = Math.min(xp, r.ci_low != null ? sx(r.ci_low) : xp);
    if (r.point < 0 && leftEdge > pad.l + 44) {
      svg += `<text x="${(leftEdge - 6).toFixed(1)}" y="${cy+4}" text-anchor="end" font-size="10" font-weight="600" fill="#0f172a">${fmtSig(r.point)}</text>`;
    } else {
      svg += `<text x="${(rightEdge + 6).toFixed(1)}" y="${cy+4}" font-size="10" font-weight="600" fill="#0f172a">${fmtSig(r.point)}</text>`;
    }
  });
  return svg + `</svg>`;
}

function renderPolicyView(run){
  const pol = run.policy || { present: false, redacted_while_sealed: true };
  const pane = document.getElementById("subview-pane");
  if (pol.redacted_while_sealed) {
    pane.innerHTML = `<div class="card"><h2>Policy Quantities, Scenarios &amp; Publication Brief <span class="pill pill-blue">SEALED</span></h2><div class="note-box"><b>Holdout seal active:</b> Policy scenarios (<code>scenarios.csv</code>), decision answer (<code>answer.json</code>), PSA sensitivity, and publication brief are strictly withheld while the holdout seal is active. They appear automatically once Stage 2b unlocks and completes.</div></div>`;
    return;
  }
  if (!pol.present) {
    pane.innerHTML = `<div class="card"><h2>Policy Quantities, Scenarios &amp; Publication Brief</h2><p class="desc">No Stage-2b policy outputs (<code>answer.json</code>, <code>scenarios.csv</code>, <code>publication_brief.md</code>) written yet.</p></div>`;
    return;
  }
  const ans = pol.answer || {}, sc = pol.scenarios || { rows: [], metrics: [], perspectives: [] }, sens = pol.sensitivity || {};
  if (!policyUiByRun[run.job_id]) policyUiByRun[run.job_id] = { metric: sc.metrics[0] || "", perspective: sc.perspectives[0] || "ALL" };
  const pui = policyUiByRun[run.job_id];
  if (sc.metrics.length && !sc.metrics.includes(pui.metric)) pui.metric = sc.metrics[0];
  if (pui.perspective !== "ALL" && !sc.perspectives.includes(pui.perspective)) pui.perspective = sc.perspectives[0] || "ALL";
  const fltSc = (sc.rows || []).filter(r => (!pui.metric || r.metric === pui.metric) && (pui.perspective === "ALL" || r.perspective === pui.perspective));

  pane.innerHTML = `
    <div class="card">
      <h2>Recommended Policy &amp; Decision Summary (<code>output/answer.json</code>)</h2>
      <div class="kpi-grid" style="margin-top:8px">
        <div class="kpi"><div class="lbl">Recommended Strategy</div><div class="val" style="font-size:16px">${esc(ans.recommended_strategy || ans.headline_recommendation || "—")}</div><div class="meta">${esc(ans.recommended_strategy_description || "")}</div></div>
        <div class="kpi"><div class="lbl">Decision Readiness</div><div class="val" style="font-size:16px">${esc(ans.decision_readiness || ans.status || ans.verdict || "—")}</div><div class="meta">${Object.entries(ans.stacking_weights||{}).map(([k,v])=>`${esc(k)} ${fmtPct(v)}`).join(" / ")}</div></div>
        ${Object.entries(ans.scalars||{}).slice(0,4).map(([k,v])=>`<div class="kpi"><div class="lbl">${esc(k)}</div><div class="val">${typeof v==="number"?fmtSig(v):esc(v)}</div></div>`).join("")}
      </div>
      ${(ans.caveats||[]).length ? `<div class="note-box"><b>Key Caveats:</b><ul style="margin:4px 0 0;padding-left:18px">${ans.caveats.map(c=>`<li>${esc(c)}</li>`).join("")}</ul></div>` : ""}
    </div>
    ${(sc.rows||[]).length ? `<div class="card">
      <h2>Scenario Comparison Explorer (<code>output/scenarios.csv</code>) <button class="dl-btn" id="pol-dl-svg">Download SVG</button></h2>
      <div class="controls">
        <label>Metric: <select id="pol-met">${sc.metrics.map(m=>`<option value="${esc(m)}" ${m===pui.metric?'selected':''}>${esc(m)}</option>`).join("")}</select></label>
        <label>Perspective: <select id="pol-pers"><option value="ALL" ${pui.perspective==='ALL'?'selected':''}>ALL</option>${sc.perspectives.map(p=>`<option value="${esc(p)}" ${p===pui.perspective?'selected':''}>${esc(p)}</option>`).join("")}</select></label>
        <span class="mini-sub">${fltSc.length} rows shown</span>
      </div>
      <div class="svg-wrap" id="pol-bar-svg">${makeScenarioBarSVG(fltSc, pui.metric)}</div>
      <div class="scroll-tbl" data-scroll-key="pol-scens" style="margin-top:10px;max-height:320px"><table>
        <thead><tr><th>Scenario</th><th>Metric</th><th>Perspective</th><th class="num">Point</th><th class="num">95% CI</th><th>Horizon / Units</th></tr></thead>
        <tbody>${fltSc.map(r=>`<tr><td><b>${esc(r.scenario)}</b></td><td>${esc(r.metric)}</td><td><span class="pill pill-gray">${esc(r.perspective)}</span></td><td class="num"><b>${fmtSig(r.point)}</b></td><td class="num">${r.ci_low!=null?`[${fmtSig(r.ci_low)}, ${fmtSig(r.ci_high)}]`:'—'}</td><td style="font-size:11.5px;color:#64748b">${esc([r.horizon,r.units].filter(Boolean).join(" · ")||"—")}</td></tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    ${Object.keys(sens).length ? `<div class="card">
      <h2>Probabilistic Sensitivity Analysis (<code>output/sensitivity.json</code>)</h2>
      <div class="metric-chips">${Object.entries(sens.psa_design||{}).map(([k,v])=>`<span class="metric-chip"><span style="color:#64748b">${esc(k)}:</span> <b>${esc(v)}</b></span>`).join("")}${Object.entries(sens).filter(([k])=>k!=="psa_design").map(([k,v])=>`<span class="metric-chip"><span style="color:#64748b">${esc(k)}:</span> <b>${esc(v)}</b></span>`).join("")}</div>
    </div>` : ""}
    ${pol.brief_md ? `<div class="card">
      <h2>Publication Brief (<code>output/publication_brief.md</code>${pol.brief_truncated?' · truncated at 24 KiB':''})</h2>
      <details data-det-key="${esc(run.job_id)}:pol-brief" ${openDetailsState[run.job_id+":pol-brief"]?'open':''}><summary style="cursor:pointer;font-weight:600;font-size:13px;margin-bottom:8px">Toggle publication brief</summary>
      <pre class="forensics">${esc(pol.brief_md)}</pre></details>
    </div>` : ""}
  `;
  pane.querySelectorAll("details[data-det-key]").forEach(el => {
    el.addEventListener("toggle", () => { openDetailsState[el.getAttribute("data-det-key")] = el.open; });
  });
  const pm = document.getElementById("pol-met"), pp = document.getElementById("pol-pers"), pdl = document.getElementById("pol-dl-svg");
  if (pm) pm.onchange = e => { pui.metric = e.target.value; renderPolicyView(run); };
  if (pp) pp.onchange = e => { pui.perspective = e.target.value; renderPolicyView(run); };
  if (pdl) pdl.onclick = () => downloadSvgFrom("pol-bar-svg", `${run.job_id}_scenarios.svg`);
}

function renderVerifyBlock(title, v, detKey){
  if(!v || !v.present){
    if(v && v.redacted_while_sealed) return `<div class="note-box"><b>${esc(title)}:</b> Withheld while holdout seal is active.</div>`;
    return `<div style="color:#64748b;font-size:12.5px;padding:6px 0">${esc(title)}: not generated yet.</div>`;
  }
  const nHardTot = v.n_hard_failures_total != null ? v.n_hard_failures_total : (v.hard_failures||[]).length;
  const nWarnTot = v.n_warnings_total != null ? v.n_warnings_total : (v.warnings||[]).length;
  const okPill = v.ok === true ? '<span class="pill pill-ok">PASS</span>' : (v.ok === false ? `<span class="pill pill-bad">FAIL (${nHardTot} hard)</span>` : '<span class="pill pill-gray">UNKNOWN</span>');
  const whPill = v.withheld_while_sealed ? ` <span class="pill pill-blue">${v.withheld_while_sealed} holdout note(s) withheld while sealed</span>` : "";
  const codes = (v.hard_codes||[]).map(c => `<span class="pill pill-bad" style="margin-right:4px">${esc(c)}</span>`).join("");
  const km = Object.entries(v.key_metrics||{});
  const kmHtml = km.length ? `<div class="metric-chips">${km.map(([k,val]) => `<span class="metric-chip"><span style="color:#64748b">${esc(k)}:</span> <b>${esc(val===null?"—":String(val))}</b></span>`).join("")}</div>` : "";
  const hfHtml = (v.hard_failures||[]).length ? `<ul class="fail-list">${v.hard_failures.map(f => `<li>${esc(f)}</li>`).join("")}</ul>` : `<div style="font-size:12px;color:#166534;margin-top:6px">Zero hard failures.</div>`;
  const isOpen = !!openDetailsState[detKey];
  const wHtml = (v.warnings||[]).length ? `<details data-det-key="${esc(detKey)}" ${isOpen?'open':''} style="margin-top:8px"><summary style="cursor:pointer;font-size:12px;font-weight:600;color:#92400e">Warnings (${nWarnTot})</summary><ul class="warn-list">${v.warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul></details>` : "";
  return `<div style="margin-bottom:12px"><div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px"><b>${esc(title)}</b> ${okPill}${whPill} ${codes}</div>${kmHtml}${hfHtml}${wHtml}</div>`;
}

function renderDebugView(run){
  const dbg = run.debug || {};
  const act = dbg.live_activity || {};
  const hb = act.heartbeat || null;
  const sum = dbg.summary || {};
  const pg = dbg.policy_gate || {};
  const piv = dbg.pivotal_targets || [];
  const crits = dbg.critic_findings || [];
  const decs = dbg.repair_decisions || [];
  const tiers = dbg.claim_tier_counts || {};
  const tierTxt = Object.entries(tiers).map(([k,v]) => `${k}: ${v}`).join(" · ") || "—";
  const pivPass = sum.n_pivotal_pass != null ? sum.n_pivotal_pass : piv.filter(p => p.passed === true).length;
  const pivBadgeCls = sum.n_pivotal_miss ? 'pill-bad' : (piv.length && pivPass === piv.length ? 'pill-ok' : (piv.length ? 'pill-warn' : 'pill-gray'));

  const hbVal = hb ? `${esc(hb.tool_name)} (${fmtAge(hb.elapsed_s)})` : (run.vm_state === "running" ? "Active (no tool heartbeat)" : "Idle / finished");
  const hbPill = hb ? (hb.active ? '<span class="pill pill-ok">LIVE</span>' : (hb.stale ? '<span class="pill pill-warn">STALE</span>' : '<span class="pill pill-gray">LAST</span>')) : '';
  const pgLabel = pg.present ? (pg.policy_admitted ? '<span class="pill pill-ok">ADMITTED</span>' : `<span class="pill pill-bad">BLOCKED</span>`) : '<span class="pill pill-gray">PENDING</span>';
  const vOkPill = sum.verifier_ok === true ? '<span class="pill pill-ok">PASS</span>' : (sum.verifier_ok === false ? `<span class="pill pill-bad">${sum.n_hard_failures||0} HARD</span>` : '<span class="pill pill-gray">PENDING</span>');
  const tailNotice = act.tail_truncated ? ' <span class="pill pill-warn">Compressed log exceeded tail scan cap</span>' : '';

  const pane = document.getElementById("subview-pane");
  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Active Stage Log</div><div class="val" style="font-size:14.5px;word-break:break-all">${esc(act.active_log || run.active_stage || "—")}</div><div class="meta">Updated ${act.log_age_s != null ? fmtAge(act.log_age_s) + " ago" : "—"}</div></div>
      <div class="kpi"><div class="lbl">Tool Heartbeat</div><div class="val" style="font-size:15px">${hbVal} ${hbPill}</div><div class="meta">${hb && hb.age_s != null ? "Log age: " + fmtAge(hb.age_s) : "State: " + esc(run.vm_state)}</div></div>
      <div class="kpi"><div class="lbl">Verifier Gates</div><div class="val" style="font-size:16px">${vOkPill} <span class="pill pill-warn">${sum.n_warnings||0} warn</span></div><div class="meta">Pivotal: ${pivPass}/${piv.length} pass (${sum.n_pivotal_miss||0} miss) · Rollbacks: ${sum.n_rollbacks||0}</div></div>
      <div class="kpi"><div class="lbl">Policy Gate &amp; Claim Tiers</div><div class="val" style="font-size:15px">${pgLabel}</div><div class="meta">${esc(pg.policy_gate_reason || tierTxt)}</div></div>
    </div>

    <div class="card">
      <h2>Verifier Gates &amp; Blockers <span class="pill pill-blue">${esc(sum.verifier_stage || "cal")}</span></h2>
      ${renderVerifyBlock("Pre-Holdout Calibration Verifier (v3_verify_cal_report.json)", dbg.verify_cal, run.job_id + ":vcal")}
      ${(dbg.verify_full && (dbg.verify_full.present || dbg.verify_full.redacted_while_sealed)) ? `<hr style="border:none;border-top:1px solid var(--border);margin:12px 0"/>` + renderVerifyBlock("Post-Unlock Full Verifier (v3_verify_report.json)", dbg.verify_full, run.job_id + ":vfull") : ""}
    </div>

    <div class="card">
      <h2>Pivotal Target Checks <span class="pill ${pivBadgeCls}">${pivPass}/${piv.length} pass${sum.n_pivotal_unknown ? ' · ' + sum.n_pivotal_unknown + ' n/a' : ''}</span></h2>
      <p class="desc">Contractual pivotal calibration anchors from verifier metrics and <code>output/pivotal_target_checks.json</code>. Missed targets appear first.</p>
      ${piv.length ? `<div class="scroll-tbl" data-scroll-key="dbg-piv"><table>
        <thead><tr><th>Status</th><th>Target ID</th><th class="num">Observed</th><th class="num">Modeled (95% CI)</th><th class="num">Abs Err / Tol</th><th>CI Covers</th><th>Affected Claims</th></tr></thead>
        <tbody>${piv.map(p => `<tr>
          <td>${p.passed === true ? '<span class="pill pill-ok">PASS</span>' : (p.passed === false ? '<span class="pill pill-bad">MISS</span>' : '<span class="pill pill-gray">N/A</span>')}</td>
          <td><b><code>${esc(p.target_id)}</code></b>${p.units ? `<div style="font-size:10.5px;color:#64748b">${esc(p.units)}</div>` : ""}</td>
          <td class="num"><b>${fmt(p.observed, 3)}</b></td>
          <td class="num">${fmt(p.modeled, 3)}${p.ci_low!=null&&p.ci_high!=null?`<div style="font-size:10.5px;color:#64748b">[${fmt(p.ci_low,3)}, ${fmt(p.ci_high,3)}]</div>`:""}</td>
          <td class="num"><b>${fmt(p.abs_error, 3)}</b> / ${fmt(p.max_abs_error, 3)}</td>
          <td>${p.ci_covers_anchor === true ? '<span class="pill pill-ok">YES</span>' : (p.ci_covers_anchor === false ? '<span class="pill pill-bad">NO</span>' : '—')}</td>
          <td>${(p.claims||[]).map(c => `<span class="col-chip">${esc(c)}</span>`).join("") || "—"}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : `<div style="color:#64748b;font-size:12.5px">No pivotal target checks written yet.</div>`}
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0">
        <h2>Critic HIGH Findings <span class="pill ${sum.n_critic_high ? 'pill-warn' : 'pill-ok'}">${sum.n_critic_high||crits.length}</span></h2>
        <p class="desc">Pre-policy visual/mechanistic critics, open claim-review findings${run.seal_status==='unlocked'||run.seal_status==='not_configured'||run.seal_status==='literature_only'?', and cross-model critique':''}.</p>
        ${crits.length ? `<div class="scroll-tbl" data-scroll-key="dbg-crit"><table>
          <thead><tr><th>Source</th><th>Impact / Axis</th><th>Summary &amp; Affected Claims</th></tr></thead>
          <tbody>${crits.map(c => `<tr>
            <td><b>${esc(c.source)}</b><div><span class="pill pill-bad">${esc(c.severity)}</span> ${c.id ? `<span class="col-chip">${esc(c.id)}</span>` : ""}</div></td>
            <td style="font-size:11.5px">${esc(c.decision_impact || c.verdict || "—")}${c.axis ? `<div style="color:#64748b">${esc(c.axis)}</div>` : ""}</td>
            <td style="font-size:12px">${esc(c.summary)}${(c.affected_claims||[]).length ? `<div style="margin-top:3px">${c.affected_claims.map(x => `<span class="col-chip">${esc(x)}</span>`).join("")}</div>` : ""}</td>
          </tr>`).join("")}</tbody>
        </table></div>` : `<div style="color:#64748b;font-size:12.5px">No HIGH critic findings logged yet.</div>`}
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>Gate &amp; Repair Decisions <span class="pill pill-blue">${decs.length}</span></h2>
        <p class="desc">Host orchestrator keep/rollback/gate trail from <code>decision_trace.jsonl(.gz)</code> (claim tiers: ${esc(tierTxt)}).</p>
        ${decs.length ? `<div class="scroll-tbl" data-scroll-key="dbg-dec"><table>
          <thead><tr><th>Gate</th><th>Decision</th><th>Reason &amp; Delta</th><th class="num">Elapsed / Cost</th></tr></thead>
          <tbody>${decs.slice().reverse().map(d => {
            const decLow = String(d.decision||"").toLowerCase();
            const dCls = decLow.includes("keep") || decLow.includes("admit") || decLow.includes("pass") ? "pill-ok" : (decLow.includes("rollback") || decLow.includes("block") || decLow.includes("fail") ? "pill-bad" : "pill-warn");
            return `<tr>
              <td><b><code>${esc(d.gate)}</code></b><div style="font-size:10.5px;color:#64748b">${esc(d.ts)}</div></td>
              <td><span class="pill ${dCls}">${esc(d.decision)}</span></td>
              <td style="font-size:11.5px"><b>${esc(d.reason)}</b>${d.detail ? `<div style="color:#475569">${esc(d.detail)}</div>` : ""}</td>
              <td class="num" style="white-space:nowrap">${d.elapsed_s != null ? (d.elapsed_s/3600).toFixed(2)+"h" : "—"}${d.total_cost_usd != null ? `<div style="font-size:10.5px;color:#64748b">$${fmt(d.total_cost_usd,2)}</div>` : ""}</td>
            </tr>`;
          }).join("")}</tbody>
        </table></div>` : `<div style="color:#64748b;font-size:12.5px">No orchestrator gate decisions recorded yet.</div>`}
      </div>
    </div>

    <div class="card">
      <h2>Live Activity Tail <span class="pill pill-gray">${(act.recent_events||[]).length} recent events</span>${tailNotice}</h2>
      <p class="desc">Last ${(act.recent_events||[]).length} non-heartbeat events from <code>${esc(act.active_log || "active log")}</code> (tail-bounded read; secrets redacted).</p>
      ${(act.recent_events||[]).length ? `<div class="console-tail" id="dbg-console" data-scroll-key="dbg-console">${act.recent_events.map(ev => `<div class="ev-row"><span class="ev-tag ${esc(ev.kind)}">${esc(ev.kind)}</span><span>${esc(ev.text)}</span></div>`).join("")}</div>` : `<div style="color:#64748b;font-size:12.5px">${act.tail_truncated ? "Compressed log exceeded tail scan cap; inspect raw log on disk." : "No stage log events available yet."}</div>`}
    </div>`;
  pane.querySelectorAll("details[data-det-key]").forEach(el => {
    el.addEventListener("toggle", () => { openDetailsState[el.getAttribute("data-det-key")] = el.open; });
  });
}

function makePriorTensionSVG(params){
  const arr = Array.isArray(params) ? params : [];
  const valid = arr.filter(p => p && typeof p === "object" && typeof p.z_shift === "number" && Number.isFinite(p.z_shift));
  if (!valid.length) return `<div style="padding:18px;color:#64748b;font-size:12.5px">No prior-vs-posterior z-shift values available yet.</div>`;
  const rows = valid.slice(0, 20);
  const W = 820, rowH = 26, pad = { l: 210, r: 74, t: 24, b: 30 };
  const H = Math.max(120, pad.t + pad.b + rows.length * rowH);
  const iw = W - pad.l - pad.r;
  const maxVal = Math.max(3.2, arrMax(rows.map(r => Math.min(r.z_shift, 12)), 3.2) * 1.12);
  const sx = v => pad.l + (Math.min(Math.max(0, Number(v)), maxVal) / maxVal) * iw;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${Math.min(560, H)}px;display:block">`;
  for (let i = 0; i <= 4; i++) {
    const tv = (i / 4) * maxVal, xx = sx(tv);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H-pad.b}" stroke="#e2e8f0"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="10" fill="#64748b">${tv.toFixed(1)}</text>`;
  }
  const refs = [{ z: 1.5, col: "#d97706", lbl: "z=1.5 shift" }, { z: 2.5, col: "#dc2626", lbl: "z=2.5 tension" }];
  refs.forEach(rf => {
    if (rf.z <= maxVal) {
      const rx = sx(rf.z);
      svg += `<line x1="${rx.toFixed(1)}" y1="${pad.t}" x2="${rx.toFixed(1)}" y2="${H-pad.b}" stroke="${rf.col}" stroke-dasharray="5,4" stroke-width="1.5"/>`;
      svg += `<text x="${rx.toFixed(1)}" y="${pad.t-6}" text-anchor="middle" font-size="10" font-weight="700" fill="${rf.col}">${esc(rf.lbl)}</text>`;
    }
  });
  rows.forEach((p, idx) => {
    const cy = pad.t + idx * rowH + rowH / 2;
    const z = p.z_shift;
    const clipped = z > maxVal;
    const col = p.prior_posterior_tension || z > 2.5 ? "#dc2626" : (z > 1.5 ? "#d97706" : "#2563eb");
    const bw = Math.max(2, sx(z) - pad.l);
    const nm = String(p.name ?? "param");
    const lbl = p.hypothesis ? `${nm} [${p.hypothesis}]` : nm;
    const tipLines = [
      { text: lbl, bold: true },
      `|z_shift|: ${fmt(z, 3)}${clipped ? " (bar clipped)" : ""}`,
      typeof p.outside_prior_95_frac === "number" ? `Outside prior 95% CI: ${fmtPct(p.outside_prior_95_frac)}` : "",
      Array.isArray(p.prior_95ci) && p.prior_95ci.length === 2 ? `Prior 95% CI: [${fmtSig(p.prior_95ci[0])}, ${fmtSig(p.prior_95ci[1])}]` : "",
      Array.isArray(p.post_95ci) && p.post_95ci.length === 2 ? `Post 95% CI: [${fmtSig(p.post_95ci[0])}, ${fmtSig(p.post_95ci[1])}]` : "",
      typeof p.sd_contraction === "number" ? `SD contraction: ${fmtPct(p.sd_contraction)}` : "",
      `Classification: ${String(p.identifiability || "unknown")}`,
    ].filter(Boolean);
    const tid = addTip(tipLines);
    const valTxt = z >= 99 ? "&gt;99" : esc(fmt(z, 2)) + (clipped ? "&#x2192;" : "");
    svg += `<text x="${pad.l-8}" y="${cy+4}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">${esc(lbl.slice(0, 30))}</text>`;
    svg += `<rect x="${pad.l}" y="${(cy-8).toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${col}" fill-opacity="0.82" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    svg += `<text x="${(pad.l + bw + 6).toFixed(1)}" y="${cy+4}" font-size="10.5" font-weight="700" fill="${col}">${valTxt}</text>`;
  });
  svg += `<text x="${pad.l + iw/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#475569">Prior-to-Posterior Location Shift |z_shift| = |post_mean - prior_mean| / prior_sd</text>`;
  return svg + `</svg>`;
}

function renderRigorView(run){
  const rig = (run && typeof run.scientific_rigor === "object" && run.scientific_rigor) ? run.scientific_rigor : {};
  const isSealed = rig.allow_holdout !== true || rig.unlocked_sections_redacted !== false;
  const sum = rig.summary || {};
  const bi = rig.burnin || {};
  const dt = rig.dt_halving || {};
  const pt = rig.prior_tension || {};
  const ptParams = Array.isArray(pt.parameters) ? pt.parameters.filter(p => p && typeof p === "object") : [];
  const po = rig.parameter_ordering || {};
  const sw = rig.contracted_sweeps || {};
  const prov = isSealed ? null : rig.provenance;
  const hd = isSealed ? null : rig.holdout_decomposition;
  const vg = isSealed ? null : rig.validation_guard;
  const pane = document.getElementById("subview-pane");

  const stPill = st => {
    if (st === "pass" || st === "clean") return '<span class="pill pill-ok">PASS</span>';
    if (st === "exempt") return '<span class="pill pill-warn">EXEMPT</span>';
    if (st === "unverified") return '<span class="pill pill-warn">UNVERIFIED</span>';
    if (st === "falsified") return '<span class="pill pill-bad">FALSIFIED</span>';
    if (st === "fail" || st === "violation" || st === "error") return '<span class="pill pill-bad">FAIL</span>';
    if (st === "sealed") return '<span class="pill pill-blue">SEALED</span>';
    return '<span class="pill pill-gray">N/A</span>';
  };
  const tensPill = (sum.n_tension_high || 0) > 0
    ? `<span class="pill pill-bad">${sum.n_tension_high} HIGH</span>`
    : ((sum.n_tension_moderate || 0) > 0 ? `<span class="pill pill-warn">${sum.n_tension_moderate} MOD</span>` : (pt.present ? '<span class="pill pill-ok">ALIGNED</span>' : '<span class="pill pill-gray">N/A</span>'));

  const kpi6Status = isSealed
    ? "sealed"
    : (sum.validation_guard_status === "violation" || sum.validation_guard_status === "error"
      ? sum.validation_guard_status
      : (sum.holdout_decomp_status && sum.holdout_decomp_status !== "missing" ? sum.holdout_decomp_status : sum.validation_guard_status));

  const unlockedHtml = isSealed
    ? `<div class="card">
         <h2>4. Post-Unlock Provenance, Holdout Decomposition &amp; Validation Guard <span class="pill pill-blue">SEALED</span></h2>
         <div class="note-box"><b>Holdout seal active:</b> Fixed-parameter provenance (<code>output/model_spec.yaml</code>), program-conditioned holdout error decomposition (<code>output/holdout_eval.json</code>), zero-refit <code>post_hoc_achievability</code>, and failed-validation headline ICER checks (<code>publication_brief.md</code>) are strictly withheld until Stage 2b unlock.</div>
       </div>`
    : `<div class="card">
         <h2>4. Fixed-vs-Calibrated Provenance &amp; Base Topology Rationale <span class="pill ${prov && prov.present ? 'pill-ok' : 'pill-gray'}">${prov ? (prov.n_fixed || 0) + ' fixed' : 'N/A'}</span></h2>
         <p class="desc">Explicit fixed structural constants and model-topology justification extracted from <code>output/model_spec.yaml</code>.</p>
         ${prov && prov.base_topology_rationale ? `<div class="note-box" style="margin-top:0;margin-bottom:12px"><b>Base Topology Rationale:</b> ${esc(prov.base_topology_rationale)}</div>` : `<div style="color:#64748b;font-size:12.5px;margin-bottom:10px">No <code>base_topology_rationale</code> recorded in <code>model_spec.yaml</code>.</div>`}
         ${prov && Array.isArray(prov.fixed_parameters) && prov.fixed_parameters.length ? `<div class="scroll-tbl" data-scroll-key="rig-fixed"><table>
           <thead><tr><th>Fixed Parameter</th><th class="num">Value</th><th>Source</th><th>Rationale</th></tr></thead>
           <tbody>${prov.fixed_parameters.map(f => `<tr><td><b><code>${esc(f.name)}</code></b></td><td class="num">${f.value != null ? esc(String(f.value)) : "—"}</td><td style="font-size:11.5px">${esc(f.source || "—")}</td><td style="font-size:11.5px;color:#334155">${esc(f.rationale || "—")}</td></tr>`).join("")}</tbody>
         </table></div>` : `<div style="color:#64748b;font-size:12.5px">No <code>fixed_parameters</code> table recorded yet.</div>`}
       </div>
       <div class="grid-2">
         <div class="card" style="margin-bottom:0">
           <h2>5A. Program-Conditioned Holdout Error Decomposition ${stPill(sum.holdout_decomp_status)}</h2>
           <p class="desc">Separates exogenous programmatic shift error from underlying structural dynamics error (<code>output/holdout_eval.json</code>) plus zero-refit <code>post_hoc_achievability</code>.</p>
           ${hd && hd.present ? `
             <div class="metric-chips">
               ${hd.mode ? `<span class="metric-chip"><span style="color:#64748b">Mode:</span> <b>${esc(hd.mode)}</b></span>` : ""}
               <span class="metric-chip"><span style="color:#64748b">Programmatic Shift Err:</span> <b>${hd.programmatic_shift_error != null ? fmt(hd.programmatic_shift_error, 4) : "—"}</b></span>
               <span class="metric-chip"><span style="color:#64748b">Structural Dynamics Err:</span> <b>${hd.structural_dynamics_error != null ? fmt(hd.structural_dynamics_error, 4) : "—"}</b></span>
               ${hd.structure_falsified != null ? `<span class="metric-chip"><span style="color:#64748b">Structure Falsified:</span> <b class="${hd.structure_falsified ? 'diag-bad' : ''}">${hd.structure_falsified ? 'YES' : 'NO'}</b></span>` : ""}
             </div>
             ${hd.programmatic_shift_error_detail ? `<div style="font-size:12px;color:#475569;margin-bottom:6px"><b>Programmatic note:</b> ${esc(hd.programmatic_shift_error_detail)}</div>` : ""}
             ${hd.interpretation ? `<div class="note-box" style="margin-top:6px">${esc(hd.interpretation)}</div>` : ""}
             ${Array.isArray(hd.post_hoc_achievability_summary) && hd.post_hoc_achievability_summary.length ? `<div style="margin-top:10px"><div style="font-size:12px;font-weight:700;margin-bottom:4px">Zero-Refit <code>post_hoc_achievability</code> Diagnostic</div><div class="scroll-tbl" data-scroll-key="rig-pha" style="max-height:220px"><table><thead><tr><th>Field</th><th>Value</th></tr></thead><tbody>${hd.post_hoc_achievability_summary.map(r => `<tr><td><code>${esc(r.key)}</code></td><td style="font-size:11.5px;word-break:break-word">${esc(r.value)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
           ` : `<div style="color:#64748b;font-size:12.5px">No post-unlock holdout decomposition recorded yet.</div>`}
         </div>
         <div class="card" style="margin-bottom:0">
           <h2>5B. Claim-Tiering &amp; Failed-Validation ICER Guard ${stPill(sum.validation_guard_status)}</h2>
           <p class="desc">Enforces honest withholding and suppression of headline modeled ICER tables when external validity fails (<code>claim_review.json</code> &amp; <code>publication_brief.md</code>).</p>
           ${vg && vg.present ? `
             <div class="metric-chips">
               <span class="metric-chip"><span style="color:#64748b">Study Admission:</span> <b>${esc(vg.study_admission || "—")}</b></span>
               <span class="metric-chip"><span style="color:#64748b">Claims Withheld:</span> <b>${vg.all_policy_claims_withheld === true ? "YES" : (vg.all_policy_claims_withheld === false ? "NO" : "—")}</b></span>
               <span class="metric-chip"><span style="color:#64748b">Headline ICER Guard:</span> ${vg.headline_icer_clean === true ? '<span class="pill pill-ok">CLEAN</span>' : (vg.headline_icer_clean === false ? '<span class="pill pill-bad">VIOLATION</span>' : '<span class="pill pill-gray">N/A</span>')}</span>
               <span class="metric-chip"><span style="color:#64748b">Withheld-Claim Guard:</span> ${vg.withheld_breach_clean === true ? '<span class="pill pill-ok">CLEAN</span>' : (vg.withheld_breach_clean === false ? '<span class="pill pill-bad">BREACH</span>' : '<span class="pill pill-gray">N/A</span>')}</span>
             </div>
             ${Array.isArray(vg.honesty_issues) && vg.honesty_issues.length ? `<ul class="fail-list">${vg.honesty_issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : (vg.headline_icer_clean === true ? `<div style="font-size:12px;color:#166534;margin-top:8px">Zero publication-brief honesty or headline-ICER violations detected.</div>` : `<div style="font-size:12px;color:#64748b;margin-top:8px">Publication brief not present yet — honesty check pending.</div>`)}
           ` : `<div style="color:#64748b;font-size:12.5px">No post-unlock claim review or publication brief generated yet.</div>`}
         </div>
       </div>`;

  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Burn-In Equilibrium</div><div class="val" style="font-size:16px">${stPill(sum.burnin_status)}</div><div class="meta">Max drift: ${bi.max_rel_drift != null ? fmtPct(bi.max_rel_drift) : "—"}${bi.cycle_averaged ? " · cycle-avg" : ""}</div></div>
      <div class="kpi"><div class="lbl">dt-Halving Invariance</div><div class="val" style="font-size:16px">${stPill(sum.dt_halving_status)}</div><div class="meta">Max rel diff: ${dt.max_rel_diff != null ? fmtPct(dt.max_rel_diff) : "—"}</div></div>
      <div class="kpi"><div class="lbl">Prior-Posterior Tension</div><div class="val" style="font-size:16px">${tensPill}</div><div class="meta">Max |z|: ${pt.max_z_shift != null ? fmt(pt.max_z_shift, 2) : "—"} · ${pt.n_total || 0} params</div></div>
      <div class="kpi"><div class="lbl">Physical Ordering</div><div class="val" style="font-size:16px">${stPill(sum.ordering_status)}</div><div class="meta">${po.n_constraints || 0} constraint(s)${po.n_violated ? " · " + po.n_violated + " violated" : ""}</div></div>
      <div class="kpi"><div class="lbl">Contracted Sweeps</div><div class="val" style="font-size:16px">${stPill(sum.sweeps_status)}</div><div class="meta">${(sw.declared || []).length} declared${(sw.zero_variance_hits || []).length ? " · " + sw.zero_variance_hits.length + " zero-var" : ""}</div></div>
      <div class="kpi"><div class="lbl">Holdout &amp; ICER Guard</div><div class="val" style="font-size:16px">${stPill(kpi6Status)}</div><div class="meta">${isSealed ? "Hidden while sealed" : "Unlocked audit active"}</div></div>
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0">
        <h2>1A. Burn-In Equilibrium &amp; Stationarity ${stPill(sum.burnin_status)}</h2>
        <p class="desc">End-of-burn-in equilibrium audit at production timestep <code>dt</code> (supports cycle-averaged periodic limit cycles).</p>
        ${bi.present ? `
          <div class="metric-chips">
            <span class="metric-chip"><span style="color:#64748b">Max Drift:</span> <b>${bi.max_rel_drift != null ? fmtPct(bi.max_rel_drift) : "—"}</b> (tol ${fmtPct(bi.tol != null ? bi.tol : 0.05)})</span>
            <span class="metric-chip"><span style="color:#64748b">dt Match:</span> <b>${bi.dt_matches_prod === true ? "YES" : (bi.dt_matches_prod === false ? "NO" : "—")}</b></span>
            ${bi.dt_prod != null ? `<span class="metric-chip"><span style="color:#64748b">dt_prod:</span> <b>${fmtSig(bi.dt_prod)}</b></span>` : ""}
            ${bi.cycle_averaged ? `<span class="metric-chip"><span class="pill pill-blue">Cycle-Averaged</span></span>` : ""}
          </div>
          ${bi.non_stationary_justified ? `<div class="warn-banner" style="margin-bottom:10px"><b>Non-Stationary Baseline Exempted:</b> ${esc(bi.non_stationary_justification)}</div>` : ""}
          ${Array.isArray(bi.audit_issues) && bi.audit_issues.length ? `<ul class="fail-list" style="margin-bottom:8px">${bi.audit_issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
          ${bi.note ? `<div style="font-size:12px;color:#475569;margin-bottom:8px">${esc(bi.note)}</div>` : ""}
          ${Array.isArray(bi.per_metric) && bi.per_metric.length ? `<div class="scroll-tbl" data-scroll-key="rig-bi"><table>
            <thead><tr><th>Metric</th><th class="num">Rel Drift</th><th class="num">Start → End</th><th>Mode</th><th>Status</th></tr></thead>
            <tbody>${bi.per_metric.map(m => `<tr>
              <td><b>${esc(m.metric)}</b>${m.hypothesis ? ` <span class="pill pill-gray">${esc(m.hypothesis)}</span>` : ""}</td>
              <td class="num"><b>${m.rel_drift != null ? fmtPct(m.rel_drift) : "—"}</b>${m.raw_rel_drift != null && m.cycle_averaged ? `<div style="font-size:10.5px;color:#64748b">raw ${fmtPct(m.raw_rel_drift)}</div>` : ""}</td>
              <td class="num" style="font-size:11.5px">${fmtSig(m.start)} → ${fmtSig(m.end)}</td>
              <td>${m.cycle_averaged ? `<span class="pill pill-blue">${esc(m.n_cycles || "?")}x ${m.cycle_period_years != null ? esc(m.cycle_period_years) + "y" : "cycle"}</span>` : '<span class="pill pill-gray">pointwise</span>'}</td>
              <td>${m.passed === true ? '<span class="pill pill-ok">PASS</span>' : (m.passed === false ? '<span class="pill pill-bad">FAIL</span>' : '—')}</td>
            </tr>`).join("")}</tbody>
          </table></div>` : ""}
        ` : `<div style="color:#64748b;font-size:12.5px">No <code>burnin_equilibrium</code> block found in <code>calibration.json</code>.</div>`}
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>1B. Timestep-Halving Invariance (<code>dt</code> vs <code>dt/2</code>) ${stPill(sum.dt_halving_status)}</h2>
        <p class="desc">Numerical convergence check comparing production timestep against half-step integration.</p>
        ${dt.present ? `
          <div class="metric-chips">
            <span class="metric-chip"><span style="color:#64748b">Max Rel Diff:</span> <b>${dt.max_rel_diff != null ? fmtPct(dt.max_rel_diff) : "—"}</b></span>
            ${dt.dt_base != null ? `<span class="metric-chip"><span style="color:#64748b">dt_base:</span> <b>${fmtSig(dt.dt_base)}</b></span>` : ""}
            ${dt.dt_half != null ? `<span class="metric-chip"><span style="color:#64748b">dt_half:</span> <b>${fmtSig(dt.dt_half)}</b></span>` : ""}
            ${dt.rtol != null ? `<span class="metric-chip"><span style="color:#64748b">rtol:</span> <b>${fmtPct(dt.rtol)}</b></span>` : ""}
          </div>
          ${Array.isArray(dt.audit_issues) && dt.audit_issues.length ? `<ul class="fail-list" style="margin-bottom:8px">${dt.audit_issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
          ${Array.isArray(dt.per_metric) && dt.per_metric.length ? `<div class="scroll-tbl" data-scroll-key="rig-dt"><table>
            <thead><tr><th>Metric</th><th class="num">Base (dt)</th><th class="num">Half (dt/2)</th><th class="num">Rel Diff</th><th>Status</th></tr></thead>
            <tbody>${dt.per_metric.map(m => `<tr>
              <td><b>${esc(m.metric)}</b></td>
              <td class="num">${fmtSig(m.base)}</td>
              <td class="num">${fmtSig(m.half)}</td>
              <td class="num"><b>${m.rel_diff != null ? fmtPct(m.rel_diff) : "—"}</b></td>
              <td>${m.passed === true ? '<span class="pill pill-ok">PASS</span>' : (m.passed === false ? '<span class="pill pill-bad">FAIL</span>' : '—')}</td>
            </tr>`).join("")}</tbody>
          </table></div>` : ""}
        ` : `<div style="color:#64748b;font-size:12.5px">No <code>numerical_integrity</code> dt-halving audit recorded yet.</div>`}
      </div>
    </div>

    <div class="card">
      <h2>2. Prior-vs-Posterior Location Tension (<code>|z_shift|</code> &amp; Outside-Prior-95% Mass) <span style="display:inline-flex;gap:8px;align-items:center">${tensPill}${ptParams.length ? '<button class="dl-btn" id="rig-dl-tension">Download SVG</button>' : ''}</span></h2>
      <p class="desc">Distinguishes genuinely data-informed location shifts from prior-dominated parameters; flags <code>|z_shift| &gt; 2.5</code> or <code>&gt;50%</code> posterior mass outside the prior 95% interval.</p>
      <div class="svg-wrap" id="rig-tension-svg">${makePriorTensionSVG(ptParams)}</div>
      ${ptParams.length ? `<div class="scroll-tbl" data-scroll-key="rig-tens" style="margin-top:12px"><table>
        <thead><tr><th>Parameter</th><th>Prior 95% CI</th><th>Post Median [95% CI]</th><th class="num">|z_shift|</th><th class="num">Out Prior 95%</th><th class="num">SD Contr.</th><th>Status</th></tr></thead>
        <tbody>${ptParams.map(p => `<tr>
          <td><b><code>${esc(String(p.name ?? "param"))}</code></b>${p.hypothesis ? ` <span class="pill pill-gray">${esc(p.hypothesis)}</span>` : ""}${p.source ? `<div style="font-size:10.5px;color:#64748b">${esc(p.source)}</div>` : ""}</td>
          <td style="font-size:11.5px">${Array.isArray(p.prior_95ci) && p.prior_95ci.length === 2 ? `[${fmtSig(p.prior_95ci[0])}, ${fmtSig(p.prior_95ci[1])}]` : "—"}</td>
          <td style="font-size:11.5px"><b>${fmtSig(p.post_median)}</b>${Array.isArray(p.post_95ci) && p.post_95ci.length === 2 ? ` [${fmtSig(p.post_95ci[0])}, ${fmtSig(p.post_95ci[1])}]` : ""}</td>
          <td class="num ${p.prior_posterior_tension ? 'diag-bad' : (typeof p.z_shift === 'number' && p.z_shift > 1.5 ? 'diag-warn' : '')}">${typeof p.z_shift === 'number' && Number.isFinite(p.z_shift) ? fmt(p.z_shift, 2) : "—"}</td>
          <td class="num ${typeof p.outside_prior_95_frac === 'number' && p.outside_prior_95_frac > 0.5 ? 'diag-bad' : ''}">${typeof p.outside_prior_95_frac === 'number' ? fmtPct(p.outside_prior_95_frac) : "—"}</td>
          <td class="num">${typeof p.sd_contraction === 'number' ? fmtPct(p.sd_contraction) : "—"}</td>
          <td>${p.prior_posterior_tension ? '<span class="pill pill-bad">TENSION</span>' : '<span class="pill pill-gray">' + esc(p.identifiability || "unknown") + '</span>'}${p.mislabeled_prior_dominated ? ' <span class="pill pill-warn">MISLABELED PD</span>' : ''}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : ""}
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0">
        <h2>3A. Physical &amp; Biological Parameter Ordering ${stPill(sum.ordering_status)}</h2>
        <p class="desc">Declarative inequality constraints verified across frozen posterior draws and medians.</p>
        ${Array.isArray(po.declared_constraints) && po.declared_constraints.length ? `<div style="margin-bottom:8px;font-size:12px"><b>Contract-declared:</b> ${po.declared_constraints.map(c => `<span class="col-chip">${esc(c)}</span>`).join(" ")}</div>` : ""}
        ${Array.isArray(po.verifier_violations) && po.verifier_violations.length ? `<ul class="fail-list" style="margin-bottom:8px">${po.verifier_violations.map(v => `<li>${esc(v)}</li>`).join("")}</ul>` : ""}
        ${Array.isArray(po.missing_parameters) && po.missing_parameters.length ? `<div class="warn-banner" style="margin-bottom:8px">Missing parameter(s): ${po.missing_parameters.map(x => `<code>${esc(x)}</code>`).join(", ")}</div>` : ""}
        ${Array.isArray(po.constraints) && po.constraints.length ? `<div class="scroll-tbl" data-scroll-key="rig-ord"><table>
          <thead><tr><th>Constraint</th><th class="num">Violations</th><th class="num">Min Margin</th><th>Status</th></tr></thead>
          <tbody>${po.constraints.map(c => `<tr>
            <td><b><code>${esc(c.constraint)}</code></b>${c.hypothesis ? ` <span class="pill pill-gray">${esc(c.hypothesis)}</span>` : ""}</td>
            <td class="num ${c.passed === false ? 'diag-bad' : ''}">${c.violation_count != null ? c.violation_count : "—"}${c.violation_frac != null ? ` (${fmtPct(c.violation_frac)})` : ""}</td>
            <td class="num">${fmtSig(c.min_margin)}</td>
            <td>${c.passed === true ? '<span class="pill pill-ok">PASS</span>' : (c.passed === false ? '<span class="pill pill-bad">FAIL</span>' : '—')}</td>
          </tr>`).join("")}</tbody>
        </table></div>` : (!(Array.isArray(po.declared_constraints) && po.declared_constraints.length) ? `<div style="color:#64748b;font-size:12.5px">No physical ordering constraints declared or logged.</div>` : "")}
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>3B. Contracted Uncertainty Sweeps &amp; Variance Audit ${stPill(sum.sweeps_status)}</h2>
        <p class="desc">Ensures contract-declared sensitivity/PSA sweeps retain nonzero draw variance (zero silent pinning).</p>
        ${Array.isArray(sw.zero_variance_hits) && sw.zero_variance_hits.length ? `<ul class="fail-list" style="margin-bottom:8px">${sw.zero_variance_hits.map(v => `<li>${esc(v)}</li>`).join("")}</ul>` : ""}
        ${Array.isArray(sw.declared) && sw.declared.length ? `<div class="scroll-tbl" data-scroll-key="rig-sw"><table>
          <thead><tr><th>Parameter</th><th class="num">Declared Range</th><th>Source</th></tr></thead>
          <tbody>${sw.declared.map(s => `<tr><td><b><code>${esc(s.name)}</code></b></td><td class="num">${s.low != null && s.high != null ? `[${fmtSig(s.low)}, ${fmtSig(s.high)}]` : "non-degenerate"}</td><td style="font-size:11.5px;color:#64748b">${esc(s.source)}</td></tr>`).join("")}</tbody>
        </table></div>` : `<div style="color:#64748b;font-size:12.5px">No contracted uncertainty sweeps declared in contract YAML.</div>`}
        ${(Array.isArray(sw.stage1_contracted) && sw.stage1_contracted.length) || (Array.isArray(sw.stage1_uncontracted) && sw.stage1_uncontracted.length) ? `<div style="margin-top:10px;font-size:12px"><b>Stage-1 Trial Anchoring:</b> ${(sw.stage1_contracted || []).map(x => `<span class="pill pill-ok" style="margin:2px">${esc(x)} (contracted)</span>`).join("")} ${(sw.stage1_uncontracted || []).map(x => `<span class="pill pill-warn" style="margin:2px">${esc(x)} (uncontracted)</span>`).join("")}</div>` : ""}
      </div>
    </div>
    ${unlockedHtml}
  `;
  const dlBtn = document.getElementById("rig-dl-tension");
  if (dlBtn) dlBtn.onclick = () => downloadSvgFrom("rig-tension-svg", `${run.job_id || "run"}_prior_tension.svg`);
}

function renderRun(run){
  _TIPS = [];
  const ens=run.ensemble_stacking||{}, essOv=run.ess_summary?.overall, rhatOv=run.rhat_summary?.overall;
  const ensTxt=Object.entries(ens.weights||{}).map(([k,v])=>`${k} ${(Number(v)*100).toFixed(0)}%`).join(" / ")||"Pending";
  const dsum = run.debug?.summary || {};
  const nBlk = (dsum.n_hard_failures || 0) + (dsum.n_pivotal_miss || 0);
  const dbgBadge = nBlk > 0
    ? ` <span class="pill pill-bad">${dsum.n_hard_failures||0} hard${dsum.n_pivotal_miss ? ' · ' + dsum.n_pivotal_miss + ' miss' : ''}</span>`
    : (dsum.verifier_ok === true ? ' <span class="pill pill-ok">PASS</span>' : (run.vm_state === "running" ? ' <span class="pill pill-warn">LIVE</span>' : ''));
  const postMeta = run.posterior || {};
  const postBadge = postMeta.total_flags > 0 ? ` <span class="pill pill-warn">${postMeta.total_flags} flag</span>` : (postMeta.present ? ` <span class="pill pill-gray">${(postMeta.hypothesis_order||[]).length}H</span>` : "");
  const rigMeta = run.scientific_rigor || {};
  const rigHard = rigMeta.summary?.n_hard_issues || 0;
  const rigWarn = rigMeta.summary?.n_warnings || 0;
  const rigBadge = rigHard > 0
    ? ` <span class="pill pill-bad">${rigHard} fail${rigWarn ? ' · ' + rigWarn + 'w' : ''}</span>`
    : (rigWarn > 0 ? ` <span class="pill pill-warn">${rigWarn} warn</span>` : (rigMeta.present ? ' <span class="pill pill-ok">PASS</span>' : ''));
  const modelCnt = (run.model_sources?.files || []).length;
  const polMeta = run.policy || {};
  const polBadge = polMeta.redacted_while_sealed ? ' <span class="pill pill-blue">SEALED</span>' : (polMeta.present ? ' <span class="pill pill-ok">READY</span>' : '');
  const noticeHtml = deepLinkNotice ? `<div class="warn-banner">${esc(deepLinkNotice)}</div>` : "";
  document.getElementById("app").innerHTML=`${noticeHtml}
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Stage &amp; State</div><div class="val" style="font-size:15px">${esc(run.active_stage)}</div><div class="meta">${esc(run.vm_state)} · ${esc(run.last_sync_local)}</div></div>
      <div class="kpi"><div class="lbl">Elapsed &amp; Cost</div><div class="val">${run.elapsed_hours!=null?run.elapsed_hours+"h":"—"}</div><div class="meta">${run.vm_cost_usd!=null?`VM $${fmt(run.vm_cost_usd,2)} · `:""}LLM $${fmt(run.llm_cost_usd,2)}</div></div>
      <div class="kpi"><div class="lbl">Posterior ESS</div><div class="val">${fmt(essOv,1)} ${essOv!=null?(essOv>=200?'<span class="pill pill-ok">PASS</span>':'<span class="pill pill-warn">LOW</span>'):""}</div><div class="meta">H1: ${fmt(run.ess_summary?.H1,1)} · H2: ${fmt(run.ess_summary?.H2,1)}</div></div>
      <div class="kpi"><div class="lbl">Max R-hat &amp; Dim</div><div class="val">${fmt(rhatOv,4)}</div><div class="meta">${Object.entries(run.param_counts||{}).map(([k,v])=>esc(k)+":"+esc(v)+"D").join(" · ")||"—"}</div></div>
      <div class="kpi"><div class="lbl">Ensemble Split</div><div class="val" style="font-size:16px">${esc(ensTxt)}</div><div class="meta">${esc(ens.ensemble_mode)} · ${esc(ens.stacking_reliability)}</div></div>
      <div class="kpi"><div class="lbl">Holdout Seal</div><div class="val" style="font-size:16px">${esc(run.seal_status)} <span class="pill pill-blue">looks=${run.holdout_looks}</span></div><div class="meta">Holdout &amp; policy hidden while sealed</div></div>
    </div>
    <div class="subtabs">
      <button class="subtab ${currentSubView==='calib'?'active':''}" id="btn-sv-calib">Calibration &amp; Fit</button>
      <button class="subtab ${currentSubView==='posterior'?'active':''}" id="btn-sv-posterior">Posterior &amp; Corner${postBadge}</button>
      <button class="subtab ${currentSubView==='rigor'?'active':''}" id="btn-sv-rigor">Scientific Rigor${rigBadge}</button>
      <button class="subtab ${currentSubView==='data'?'active':''}" id="btn-sv-data">Data View (${run.manifest_file_count||0})</button>
      <button class="subtab ${currentSubView==='model'?'active':''}" id="btn-sv-model">Model Source (${modelCnt})</button>
      <button class="subtab ${currentSubView==='policy'?'active':''}" id="btn-sv-policy">Policy &amp; Brief${polBadge}</button>
      <button class="subtab ${currentSubView==='debug'?'active':''}" id="btn-sv-debug">Live Debug &amp; Blockers${dbgBadge}</button>
    </div>
    <div id="subview-pane"></div>`;
  const bindSv = (id, key) => { const el = document.getElementById(id); if (el) el.onclick = () => { currentSubView = key; syncUrlState(); renderRun(run); }; };
  bindSv("btn-sv-calib", "calib");
  bindSv("btn-sv-posterior", "posterior");
  bindSv("btn-sv-rigor", "rigor");
  bindSv("btn-sv-data", "data");
  bindSv("btn-sv-model", "model");
  bindSv("btn-sv-policy", "policy");
  bindSv("btn-sv-debug", "debug");
  if (currentSubView === "posterior") { renderPosteriorView(run); return; }
  if (currentSubView === "rigor") { renderRigorView(run); return; }
  if (currentSubView === "data") { renderDataView(run); return; }
  if (currentSubView === "model") { renderModelView(run); return; }
  if (currentSubView === "policy") { renderPolicyView(run); return; }
  if (currentSubView === "debug") { renderDebugView(run); return; }
  document.getElementById("subview-pane").innerHTML=`
    <div class="card">
      <h2>1. Fitting Progression Over Time <span class="pill pill-blue">${run.stages.length} stages · ${run.traces.length} SMC/AMIS trajectories</span></h2>
      <div id="stage-timeline"></div>
      <div class="grid-2" style="margin-top:12px;margin-bottom:0">
        <div><div style="font-size:13px;font-weight:700">Tempered SMC (β: 0 → 1 vs Evaluations)</div><div class="legend" id="smc-legend"></div><div class="svg-wrap" id="smc-chart"></div></div>
        <div><div style="font-size:13px;font-weight:700">AMIS ESS Trajectory (Log Scale)</div><div class="legend" id="amis-legend"></div><div class="svg-wrap" id="amis-chart"></div></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>2A. Data-Stream Likelihood Weighting</h2><div id="lik-weight-bar"></div><div id="lik-weight-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>2B. Final Model Ensemble Weighting</h2><div id="ens-weight-bars"></div><div id="ens-weight-meta"></div></div>
    </div>
    <div class="card">
      <h2>3. Model Evolution (Prototypes → Full Hypotheses → Stacked Ensemble)</h2>
      <div class="legend"><span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Train WAPE</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>Rolling WAPE</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Persistence Baseline</span></div>
      <div class="svg-wrap" id="model-evol-chart"></div><div class="scroll-tbl" data-scroll-key="evol-tbl" style="margin-top:12px" id="model-evol-table"></div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>4A. Collected vs. Fitted Data Audit <span class="pill pill-gray">${run.manifest_file_count||0} manifest files</span></h2><div id="data-audit-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>4B. Benchmarks, Stage-1 Anchors &amp; Pivotal Targets</h2><div class="scroll-tbl" data-scroll-key="bm-tbl" id="benchmark-table"></div></div>
    </div>
    <div class="card">
      <h2>4C. Hardest-to-Fit Data &amp; Cross-Stream Tension Ranking <span class="pill pill-warn">Data Regularity &amp; Transferability</span></h2>
      <p class="desc">Ranks fitted streams and external benchmarks from highest discrepancy / failed replay to lowest to highlight potential data-reliability issues, model misspecification, or geographic-transferability tensions.</p>
      <div class="scroll-tbl" data-scroll-key="tens-tbl" id="tension-table"></div>
    </div>
    <div class="card">
      <h2>5. All Fitted &amp; Diagnostic Data Streams — Multi-Panel Overview &amp; Calibration Microscope <span style="display:inline-flex;gap:8px;align-items:center"><div class="mode-pills" id="fit-mode-pills"></div><button class="dl-btn" id="fit-dl-svg">Download SVG</button></span></h2>
      <div id="fit-wape-audit"></div>
      <div class="controls" id="fit-role-bar" style="margin-bottom:10px"></div>
      <div class="small-grid" id="small-multiples"></div>
      <div class="controls" id="fit-controls"></div>
      <div id="fit-stream-meta"></div>
      <div class="legend" id="fit-legend"></div>
      <div class="svg-wrap" id="fit-chart"></div>
      <div id="fit-prov-inspector"></div>
      <div class="scroll-tbl" data-scroll-key="fit-tbl" style="margin-top:12px" id="fit-table"></div>
    </div>`;

  const maxSec=arrMax(run.stages.map(s=>s.seconds||0),60);
  document.getElementById("stage-timeline").innerHTML=run.stages.map(s=>`<div class="stage-bar-row"><div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(s.stage)}">${esc(s.stage)}</div><div class="stage-track"><div class="stage-fill" style="width:${Math.max(2,Math.min(100,((s.seconds||0)/maxSec)*100)).toFixed(1)}%;background:${s.active?'#d97706':(s.stage.includes('lab')?'#7c3aed':'#2563eb')}"></div></div><div class="num" style="color:#475569">${((s.seconds||0)/60).toFixed(1)}m · ${s.cost_usd!=null?'$'+s.cost_usd.toFixed(2):'live'}</div></div>`).join("");

  const smcR=run.traces.filter(t=>t.kind==="smc").slice(-6), amisR=run.traces.filter(t=>t.kind==="amis").slice(-8);
  document.getElementById("smc-legend").innerHTML=smcR.map((t,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(t.label)}</span>`).join("");
  document.getElementById("smc-chart").innerHTML=makeLineChartSVG(smcR.map((t,i)=>({name:t.label,color:COLORS[i%COLORS.length],pts:t.points.map(p=>({x:p.evals,y:p.beta,tipLines:[{text:String(t.label),bold:true},`Temp ${p.temp}: β=${p.beta.toFixed(4)}`,`Acc=${(p.acc*100).toFixed(1)}% · evals=${p.evals}`]}))})),{xLabel:"SMC Evals",ymin:0,ymax:1.05,yRefs:[{y:1,label:"β=1.0",color:"#16a34a"}]});
  document.getElementById("amis-legend").innerHTML=amisR.map((t,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(t.label)}</span>`).join("");
  document.getElementById("amis-chart").innerHTML=makeLineChartSVG(amisR.map((t,i)=>({name:t.label,color:COLORS[i%COLORS.length],pts:t.points.map(p=>({x:p.step,y:Math.max(0.8,p.ess),tipLines:[{text:String(t.label),bold:true},`Step ${p.step}: ESS=${p.ess.toFixed(1)}`]}))})),{xLabel:"AMIS Step",logY:true,ymin:0.8,yRefs:[{y:200,label:"ESS=200 gate",color:"#dc2626"},{y:1000,label:"ESS=1000 target",color:"#16a34a"}]});

  const lw=run.likelihood_weights||[];
  if(lw.length){
    document.getElementById("lik-weight-bar").innerHTML=`<div class="bar-stack">`+lw.map((s,i)=>`<div class="bar-seg" style="width:${Math.max(4,s.share_pct)}%;background:${COLORS[i%COLORS.length]}">${s.share_pct>=10?s.share_pct+"%":""}</div>`).join("")+`</div>`;
    document.getElementById("lik-weight-table").innerHTML=`<table><thead><tr><th>Stream</th><th class="num">n_obs</th><th>Transform</th><th class="num">n_eff</th><th class="num">Share</th></tr></thead><tbody>`+lw.map((s,i)=>`<tr><td><span class="swatch" style="background:${COLORS[i%COLORS.length]};margin-right:6px"></span><b>${esc(s.stream)}</b><div style="font-size:11px;color:#64748b">${esc(s.note)}</div></td><td class="num">${s.n_obs}</td><td>${esc(s.transform)}${s.obs_sd!=null?`<div style="font-size:11px;color:#64748b">sd=${s.obs_sd}</div>`:""}</td><td class="num"><b>${s.n_eff_units}</b></td><td class="num"><b>${s.share_pct}%</b></td></tr>`).join("")+`</tbody></table>`;
  }
  document.getElementById("ens-weight-bars").innerHTML=renderWeightBar(ens.weights,"Final Stacking Weights")+renderWeightBar(ens.regularized_weights,"Regularized Weights")+renderWeightBar(ens.pseudo_bma_weights,"Pseudo-BMA Weights");
  const mlpd=ens.member_lpd||{}, bpr=ens.benchmark_pass_rates||{};
  document.getElementById("ens-weight-meta").innerHTML=`<table><thead><tr><th>Member</th><th class="num">Weight</th><th class="num">LPD</th><th class="num">Bench Pass</th></tr></thead><tbody>`+
    Object.keys(ens.weights||mlpd||{}).map(h=>`<tr><td><b>${esc(h)}</b></td><td class="num"><b>${fmtPct(ens.weights?.[h])}</b></td><td class="num">${fmt(mlpd[h],2)}</td><td class="num">${bpr[h]!=null?fmtPct(bpr[h]):"—"}</td></tr>`).join("")+
    `<tr style="background:#f8fafc"><td><b>Stacked</b></td><td class="num">eff_N=${fmt(ens.effective_n_models,2)}</td><td class="num"><b>${fmt(ens.stacked_lpd,2)}</b></td><td class="num">${esc(ens.stacking_reliability)}</td></tr></tbody></table>`+
    (ens.method?`<div class="note-box"><b>Method:</b> ${esc(ens.method)}</div>`:"");

  document.getElementById("model-evol-chart").innerHTML=makeModelEvolutionSVG(run.models);
  document.getElementById("model-evol-table").innerHTML=`<table><thead><tr><th>Model</th><th>Phase</th><th class="num">Train WAPE</th><th class="num">Roll WAPE</th><th class="num">R²</th><th class="num">ESS</th><th class="num">R-hat</th><th class="num">LPD</th><th>Notes</th></tr></thead><tbody>`+
    run.models.map(m=>`<tr style="${m.winner?'background:#eff6ff':''}"><td><b>${esc(m.id)}</b></td><td>${esc(m.phase)}</td><td class="num">${fmt(m.train_wape,3)}</td><td class="num">${fmt(m.rolling_wape,3)}</td><td class="num">${fmt(m.train_r2,3)}</td><td class="num">${fmt(m.ess,1)}</td><td class="num">${fmt(m.rhat,4)}</td><td class="num">${fmt(m.member_lpd,2)}</td><td style="font-size:11.5px">${esc(m.desc)}${(m.failures||[]).map(f=>` <span class="pill pill-warn">${esc(f)}</span>`).join("")}</td></tr>`).join("")+`</tbody></table>`;

  const sp=st=>st==="COLLECTED"?`<span class="pill pill-blue">COLLECTED</span>`:(st==="NONE_COLLECTED"?`<span class="pill pill-warn">NONE</span>`:`<span class="pill pill-gray">${esc(st)}</span>`);
  document.getElementById("data-audit-table").innerHTML=(run.data_audit||[]).length?`<table><thead><tr><th>Category</th><th class="num">Files</th><th>Status</th><th>Details</th></tr></thead><tbody>`+run.data_audit.map(a=>`<tr><td><b>${esc(a.category)}</b></td><td class="num">${a.n_files}</td><td>${sp(a.status)}</td><td style="font-size:11.5px;color:#334155">${esc(a.detail)}</td></tr>`).join("")+`</tbody></table>`:`<div style="color:#64748b">No manifest files found.</div>`;
  document.getElementById("benchmark-table").innerHTML=(run.benchmarks||[]).length?`<table><thead><tr><th>Benchmark / Target</th><th>Role</th><th class="num">Obs</th><th class="num">Stacked</th><th class="num">H1</th><th class="num">H2</th></tr></thead><tbody>`+run.benchmarks.map(b=>`<tr><td><b>${esc(b.label)}</b></td><td><span class="pill ${b.role==='pivotal_target'?'pill-blue':(b.role==='stage1_anchor'?'pill-warn':'pill-gray')}">${esc(b.role||"bench")}</span></td><td class="num"><b>${fmtSig(b.observed)}</b></td><td class="num">${fmtSig(b.stacked_modeled)}</td><td class="num">${fmtSig(b.h1_modeled)} ${b.h1_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h1_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td><td class="num">${fmtSig(b.h2_modeled)} ${b.h2_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h2_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No benchmark replays logged.</div>`;
  document.getElementById("tension-table").innerHTML=(run.tensions||[]).length?`<table><thead><tr><th>Tension</th><th>Item</th><th>Provenance</th><th>Discrepancy</th><th>Diagnostic</th></tr></thead><tbody>`+run.tensions.map(t=>`<tr><td><span class="pill ${t.severity==='HIGH'?'pill-bad':(t.severity==='MED'?'pill-warn':'pill-ok')}">${esc(t.severity)}</span></td><td><b>${esc(t.item)}</b><div style="font-size:10.5px;color:#64748b">${esc(t.kind)}</div></td><td><span class="pill pill-blue">${esc(t.provenance)}</span></td><td><b>${esc(t.metric_str)}</b></td><td style="font-size:11.5px;color:#334155">${esc(t.note)}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No tension diagnostics computed yet.</div>`;

  const fitSummary = run.fit_summary || [];
  const diagSummary = run.diagnostic_timeseries?.summary || [];
  const summary = [...fitSummary, ...diagSummary];
  const splits=["ALL",...new Set(summary.map(r=>r.split))], metrics=["ALL",...new Set(summary.map(r=>r.metric))];
  const roleOrder = { likelihood_cell: 0, aggregate_train: 1, holdout: 2, rolling: 3, pivotal: 4, diagnostic_timeseries: 5, other: 6 };
  const roleLabels = { ALL: "All Streams", likelihood_cell: "Likelihood / Subnational Cells", aggregate_train: "Aggregate / Train", rolling: "Rolling-Origin", holdout: "Holdout", pivotal: "Pivotal Targets", diagnostic_timeseries: "Diagnostic Time Series (not scored)", other: "Other" };
  const presentRoles = ["ALL", ...[...new Set(summary.map(r => r.role_group || "other"))].sort((a,b)=>(roleOrder[a]??9)-(roleOrder[b]??9))];
  const gridOrder = summary.slice().sort((a,b) => ((roleOrder[a.role_group]??9)-(roleOrder[b.role_group]??9)) || a.id.localeCompare(b.id));
  if (!fitUiByRun[run.job_id]) {
    fitUiByRun[run.job_id] = {role:"ALL",split:"ALL",metric:"ALL",mode:"ts",selectedId:gridOrder[0]?.id||summary[0]?.id||"",selectedPtIdx:-1,showObs:true,showStacked:true,showH1:true,showH2:true,sqrtY:false,logY:false};
  }
  const ui = fitUiByRun[run.job_id];
  if (!presentRoles.includes(ui.role)) ui.role = "ALL";
  if (!splits.includes(ui.split)) ui.split = "ALL";
  if (!metrics.includes(ui.metric)) ui.metric = "ALL";
  if (!["ts","pvo","cal"].includes(ui.mode)) ui.mode = "ts";
  if (!ui.selectedId || !summary.some(r=>r.id===ui.selectedId)) ui.selectedId = gridOrder[0]?.id||summary[0]?.id||"";

  const wapeAuditHost = document.getElementById("fit-wape-audit");
  if (wapeAuditHost) wapeAuditHost.innerHTML = renderWapeAuditBanner(run);

  function drawFit(){
    const modeDefs = [["ts","Time series"],["pvo","Pred vs Obs"],["cal","Calibration"]];
    document.getElementById("fit-mode-pills").innerHTML = modeDefs.map(([k,lbl]) => `<button class="mode-pill ${ui.mode===k?'active':''}" data-fmode="${k}">${lbl}</button>`).join("");
    document.querySelectorAll("#fit-mode-pills [data-fmode]").forEach(b => { b.onclick = () => { ui.mode = b.getAttribute("data-fmode"); drawFit(); }; });

    document.getElementById("fit-role-bar").innerHTML = `<b>View Group:</b> <div class="mode-pills">${presentRoles.map(rg => {
      const cnt = rg === "ALL" ? summary.length : summary.filter(r => (r.role_group||"other") === rg).length;
      return `<button class="mode-pill ${ui.role===rg?'active':''}" data-frole="${esc(rg)}">${esc(roleLabels[rg]||rg)} (${cnt})</button>`;
    }).join("")}</div>`;
    document.querySelectorAll("#fit-role-bar [data-frole]").forEach(b => { b.onclick = () => { ui.role = b.getAttribute("data-frole"); ui.selectedPtIdx = -1; drawFit(); }; });

    const flt=gridOrder.filter(r=>(ui.role==="ALL"||(r.role_group||"other")===ui.role)&&(ui.split==="ALL"||r.split===ui.split)&&(ui.metric==="ALL"||r.metric===ui.metric));
    if(flt.length&&!flt.some(r=>r.id===ui.selectedId)) { ui.selectedId=flt[0].id; ui.selectedPtIdx=-1; }
    document.getElementById("small-multiples").innerHTML=flt.slice(0,24).map(r=>`<div class="mini-card ${r.id===ui.selectedId?'selected':''}" data-mini="${esc(r.id)}"><div class="mini-hdr"><span>${esc(r.metric)} [${esc(r.stratum)}]${r.is_diagnostic?' <span class="pill pill-purple" style="font-size:9.5px;padding:1px 5px">Diag</span>':''}</span><span class="mini-sub">${esc(r.split)} · n=${r.n_obs}</span></div>${makeMiniChartSVG(getSeriesById(run, r.id))}<div class="mini-sub" style="display:flex;justify-content:space-between"><span>WAPE: <b>${fmt(r.wape_stacked,2)}</b></span><span>95% CI: <b class="${r.cov_flagged?'diag-bad':''}">${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}</b>${r.n_out_of_band?` <span style="color:#dc2626">(${r.n_out_of_band} out)</span>`:""}</span></div></div>`).join("");
    document.querySelectorAll("#small-multiples [data-mini]").forEach(el=>{el.onclick=()=>{ui.selectedId=el.getAttribute("data-mini");ui.selectedPtIdx=-1;drawFit();};});

    document.getElementById("fit-controls").innerHTML=`
      <label>Split: <select id="s-sp">${splits.map(s=>`<option value="${esc(s)}" ${s===ui.split?'selected':''}>${esc(s)}</option>`).join("")}</select></label>
      <label>Metric: <select id="s-me">${metrics.map(m=>`<option value="${esc(m)}" ${m===ui.metric?'selected':''}>${esc(m)}</option>`).join("")}</select></label>
      <label>Stream: <select id="s-st">${flt.map(r=>`<option value="${esc(r.id)}" ${r.id===ui.selectedId?'selected':''}>${r.is_diagnostic?'[Diag] ':''}${esc(r.split)} · ${esc(r.metric)} [${esc(r.stratum)}] (n=${r.n_obs})</option>`).join("")}</select></label>
      ${ui.mode==="ts" ? `
        <label><input type="checkbox" id="c-ob" ${ui.showObs?'checked':''}/> Obs</label>
        <label><input type="checkbox" id="c-st" ${ui.showStacked?'checked':''}/> Stacked+CI</label>
        <label><input type="checkbox" id="c-h1" ${ui.showH1?'checked':''}/> H1</label>
        <label><input type="checkbox" id="c-h2" ${ui.showH2?'checked':''}/> H2</label>
        <label><input type="checkbox" id="c-sq" ${ui.sqrtY?'checked':''}/> √Y</label>
        <label><input type="checkbox" id="c-lg" ${ui.logY?'checked':''}/> Log Y</label>
      ` : (ui.mode==="pvo" ? `<label><input type="checkbox" id="c-lg" ${ui.logY?'checked':''}/> Log axes</label>` : `<span class="mini-sub">Pooled across ${flt.filter(r=>!r.is_diagnostic).length} fitted stream(s)</span>`)}`;
    document.getElementById("s-sp").onchange=e=>{ui.split=e.target.value;ui.selectedPtIdx=-1;drawFit();};
    document.getElementById("s-me").onchange=e=>{ui.metric=e.target.value;ui.selectedPtIdx=-1;drawFit();};
    document.getElementById("s-st").onchange=e=>{ui.selectedId=e.target.value;ui.selectedPtIdx=-1;drawFit();};
    const bindChk = (id, key, fn) => { const el = document.getElementById(id); if (el) el.onchange = e => { ui[key] = e.target.checked; if (fn) fn(e.target.checked); drawFit(); }; };
    bindChk("c-ob", "showObs");
    bindChk("c-st", "showStacked");
    bindChk("c-h1", "showH1");
    bindChk("c-h2", "showH2");
    bindChk("c-sq", "sqrtY", v => { if (v) ui.logY = false; });
    bindChk("c-lg", "logY", v => { if (v) ui.sqrtY = false; });

    const fitDlBtn = document.getElementById("fit-dl-svg");
    if (fitDlBtn) {
      fitDlBtn.style.display = (ui.mode === "cal" || !flt.length) ? "none" : "inline-block";
      fitDlBtn.onclick = () => downloadSvgFrom("fit-chart", `${run.job_id}_${ui.mode}_${(ui.selectedId||"fit").replace(/[^a-zA-Z0-9_-]+/g,"_")}.svg`);
    }

    const fitLeg = document.getElementById("fit-legend");
    const fitChart = document.getElementById("fit-chart");
    const fitMeta = document.getElementById("fit-stream-meta");
    const fitProv = document.getElementById("fit-prov-inspector");
    if (!flt.length) {
      ui.selectedId = "";
      fitLeg.innerHTML = "";
      if (fitMeta) fitMeta.innerHTML = "";
      if (fitProv) fitProv.innerHTML = "";
      fitChart.innerHTML = `<div style="padding:24px;color:#64748b;font-size:13px">No streams match the active filter combination (group=${esc(ui.role)}, split=${esc(ui.split)}, metric=${esc(ui.metric)}).</div>`;
      document.getElementById("fit-table").innerHTML = "";
      return;
    }

    const activeSer = getSeriesById(run, ui.selectedId);
    if (fitMeta && activeSer) {
      const roleBadge = (activeSer.is_diagnostic || activeSer.entered_objective === false)
        ? `<span class="pill pill-purple">Diagnostic Prediction (not scored)</span>`
        : `<span class="pill pill-ok">Fitted Target</span>`;
      const resBadge = `<span class="pill pill-gray">Cadence: ${esc(activeSer.source_cadence || "recorded_only")} → ${esc(activeSer.exported_resolution || "recorded_only")}</span>`;
      const unitBadge = activeSer.units ? `<span class="pill pill-blue">Units: ${esc(activeSer.units)}</span>` : "";
      const missBadge = (activeSer.n_missing_gaps || activeSer.n_reported_zeros)
        ? `<span class="pill pill-gray">Gaps: ${activeSer.n_missing_gaps || 0} · Reported zeros: ${activeSer.n_reported_zeros || 0}</span>`
        : "";
      const legBadge = activeSer.legacy_recorded_resolution_only
        ? `<span class="pill pill-warn">Recorded resolution only (legacy)</span>`
        : "";
      const aggTxt = activeSer.aggregation_note ? `<div class="mini-sub" style="margin-top:4px"><b>Aggregation / transform:</b> ${esc(activeSer.aggregation_note)}</div>` : "";
      const warnTxt = (activeSer.join_warnings || []).length
        ? `<div class="warn-banner" style="margin:6px 0 4px;padding:7px 10px"><b>Join / Model Warnings:</b> ${(activeSer.join_warnings || []).map(w => esc(w)).join(" · ")}</div>`
        : "";
      fitMeta.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px">${roleBadge}${resBadge}${unitBadge}${missBadge}${legBadge}<span class="mini-sub">Click any observed point to inspect its source provenance</span></div>${aggTxt}${warnTxt}`;
    }

    if (ui.mode === "ts") {
      fitLeg.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#0f172a"></span>Observed (in 95% CI)</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Outside 95% CI</span><span class="legend-item"><span class="swatch" style="background:#fef3c7;border:1px solid #d97706"></span>Missing Gap</span><span class="legend-item"><span class="swatch" style="background:${activeSer?.is_diagnostic?'#7c3aed':'#2563eb'}"></span>${activeSer?.is_diagnostic?'Diagnostic Pred':'Stacked'} + 95% CI${activeSer?.has_ci50?' (inner 50% CI)':''}</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>H1</span><span class="legend-item"><span class="swatch" style="background:#ea580c"></span>H2</span>`;
      fitChart.innerHTML = makeFitExplorerSVG(activeSer, ui, run);
      fitChart.querySelectorAll("[data-pt-idx]").forEach(el => {
        el.onclick = () => {
          const idx = Number(el.getAttribute("data-pt-idx"));
          if (Number.isFinite(idx)) {
            ui.selectedPtIdx = (ui.selectedPtIdx === idx ? -1 : idx);
            drawFit();
          }
        };
      });
      if (fitProv) {
        const selPt = (activeSer && ui.selectedPtIdx >= 0 && ui.selectedPtIdx < (activeSer.points || []).length) ? activeSer.points[ui.selectedPtIdx] : null;
        fitProv.innerHTML = selPt ? renderProvenanceInspectorHtml(run, activeSer, selPt) : "";
        const closeP = document.getElementById("fit-prov-close");
        if (closeP) closeP.onclick = e => { e.preventDefault(); ui.selectedPtIdx = -1; drawFit(); };
        fitProv.querySelectorAll("[data-jump-src]").forEach(btn => {
          btn.onclick = () => {
            const sid = btn.getAttribute("data-jump-src") || "";
            dvUiByRun[run.job_id] = Object.assign({ ext: "ALL", role: "ALL", q: "", previewFile: "", xCol: "", yCol: "", grpCol: "" }, dvUiByRun[run.job_id] || {}, { focusSourceId: sid });
            currentSubView = "data";
            syncUrlState();
            renderRun(run);
          };
        });
      }
    } else if (ui.mode === "pvo") {
      if (fitProv) fitProv.innerHTML = "";
      fitLeg.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Inside 95% CI</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Outside 95% CI</span><span class="legend-item"><span class="swatch" style="background:#94a3b8"></span>1:1 Identity</span>`;
      fitChart.innerHTML = makePredVsObsSVG(activeSer, ui);
    } else {
      if (fitProv) fitProv.innerHTML = "";
      const scoredFlt = flt.filter(r => !r.is_diagnostic);
      fitLeg.innerHTML = `<span class="mini-sub"><b>Calibration Microscope:</b> Wide blue bars reflect short streams (small n) under independent Binomial(n, 0.95) draws (fitted targets only; diagnostic predictions excluded). Flagged streams sort first.</span>`;
      fitChart.innerHTML = `<div class="grid-2" style="margin-bottom:0">
        <div><div style="display:flex;justify-content:flex-end;margin-bottom:4px"><button class="dl-btn" id="fit-dl-cov">Download Coverage SVG</button></div><div id="fit-cal-cov">${makeCoverageCalibrationSVG(scoredFlt)}</div></div>
        <div><div style="display:flex;justify-content:flex-end;margin-bottom:4px"><button class="dl-btn" id="fit-dl-pit">Download PIT/Z SVG</button></div><div id="fit-cal-pit">${makePitOrZHistSVG(run, scoredFlt)}</div></div>
      </div>`;
      const bCov = document.getElementById("fit-dl-cov"), bPit = document.getElementById("fit-dl-pit");
      if (bCov) bCov.onclick = () => downloadSvgFrom("fit-cal-cov", `${run.job_id}_coverage_calibration.svg`);
      if (bPit) bPit.onclick = () => downloadSvgFrom("fit-cal-pit", `${run.job_id}_pit_z_calibration.svg`);
    }

    document.getElementById("fit-table").innerHTML=`<table><thead><tr><th>Role / Split</th><th>Metric</th><th>Stratum</th><th>Cadence</th><th class="num">n (Gaps)</th><th class="num">Obs Mean</th><th class="num">Stacked WAPE</th><th class="num">H1 WAPE</th><th class="num">H2 WAPE</th><th class="num">95% CI (Out)</th><th class="num">Bias</th></tr></thead><tbody>`+
      flt.map(r=>`<tr class="clickable ${r.id===ui.selectedId?'selected':''}" data-sid="${esc(r.id)}"><td><span class="pill ${r.is_diagnostic?'pill-purple':'pill-blue'}">${r.is_diagnostic?'diag: ':''}${esc(r.split)}</span></td><td><b>${esc(r.metric)}</b>${(r.join_warnings||[]).length?` <span class="pill pill-warn" title="${esc(r.join_warnings.join('; '))}">!</span>`:""}</td><td>${esc(r.stratum)}</td><td style="font-size:11px;color:#475569">${esc(r.exported_resolution||"—")}</td><td class="num">${r.n_obs}${r.n_missing_gaps?` <span class="diag-warn">(${r.n_missing_gaps})</span>`:""}</td><td class="num">${fmtSig(r.obs_mean)}</td><td class="num"><b>${fmt(r.wape_stacked,3)}</b></td><td class="num">${fmt(r.wape_h1,3)}</td><td class="num">${fmt(r.wape_h2,3)}</td><td class="num ${r.cov_flagged?'diag-bad':''}">${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}${r.n_out_of_band?` <span class="diag-bad">(${r.n_out_of_band})</span>`:""}</td><td class="num">${fmtSig(r.bias)}</td></tr>`).join("")+`</tbody></table>`;
    document.querySelectorAll("#fit-table [data-sid]").forEach(tr=>{tr.onclick=()=>{ui.selectedId=tr.getAttribute("data-sid");ui.selectedPtIdx=-1;drawFit();};});
  }
  drawFit();
}

function renderCompare(){
  document.getElementById("app").innerHTML=`<div class="card"><h2>Side-by-Side Run Comparison</h2><p class="desc">Click any run row to inspect its calibration trajectories, data view, and live debug blockers.</p><div class="scroll-tbl" style="max-height:none"><table><thead><tr><th>Run</th><th>State</th><th>Active Stage</th><th>Verifier &amp; Pivotal</th><th class="num">ESS (H1/H2)</th><th class="num">Max R-hat</th><th class="num">Train / Roll WAPE</th><th>Ensemble Split</th><th class="num">Elapsed / LLM Cost</th></tr></thead><tbody>`+
    DATA.runs.map(r=>{
      const ds = r.debug?.summary || {};
      const stLow = String(r.vm_state||"").toLowerCase();
      const stCls = stLow === "running" ? "pill-warn" : (stLow.includes("block") || stLow.includes("fail") ? "pill-bad" : "pill-ok");
      const vBadge = ds.verifier_ok === true
        ? '<span class="pill pill-ok">PASS</span>'
        : (ds.verifier_ok === false
          ? `<span class="pill pill-bad">${ds.n_hard_failures||0} hard</span> <span class="pill pill-warn">${ds.n_warnings||0}w</span>`
          : '<span class="pill pill-gray">Pending</span>');
      const pivPass = ds.n_pivotal_pass != null ? ds.n_pivotal_pass : (ds.n_pivotal_total ? Math.max(0, ds.n_pivotal_total - (ds.n_pivotal_miss||0) - (ds.n_pivotal_unknown||0)) : 0);
      const pivTag = ds.n_pivotal_total ? `<div style="font-size:10.5px;color:${ds.n_pivotal_miss?'#991b1b':(pivPass===ds.n_pivotal_total?'#166534':'#92400e')};margin-top:2px">Pivotal: ${pivPass}/${ds.n_pivotal_total}</div>` : "";
      const rs = r.scientific_rigor?.summary || {};
      const rHard = rs.n_hard_issues || 0, rWarn = rs.n_warnings || 0;
      const rigTag = r.scientific_rigor?.present ? `<div style="font-size:10.5px;color:${rHard?'#991b1b':(rWarn?'#92400e':'#166534')};margin-top:2px">Rigor: ${rHard?rHard+' fail':(rWarn?rWarn+' warn':'PASS')}</div>` : "";
      const tw = r.wape_summary?.train, rw = r.wape_summary?.rolling;
      return `<tr class="clickable" data-cmp-job="${esc(r.job_id)}">
        <td><b>${esc(r.title)}</b><div style="font-size:10.5px;color:#64748b">${esc(r.last_sync_local)}</div></td>
        <td><span class="pill ${stCls}">${esc(r.vm_state)}</span></td>
        <td><span class="pill pill-blue">${esc(r.active_stage)}</span></td>
        <td>${vBadge}${pivTag}${rigTag}</td>
        <td class="num"><b>${fmt(r.ess_summary?.H1,1)}</b> / ${fmt(r.ess_summary?.H2,1)}</td>
        <td class="num">${fmt(r.rhat_summary?.overall,4)}</td>
        <td class="num"><b>${fmt(tw,3)}</b> / ${fmt(rw,3)}</td>
        <td><b>${Object.entries(r.ensemble_stacking?.weights||{}).map(([k,v])=>`${esc(k)}: ${(Number(v)*100).toFixed(1)}%`).join(" / ")||"—"}</b></td>
        <td class="num">${r.elapsed_hours!=null?r.elapsed_hours+"h":"—"}<div style="font-size:10.5px;color:#64748b">${r.llm_cost_usd!=null?"$"+fmt(r.llm_cost_usd,2):"—"}</div></td>
      </tr>`;
    }).join("")+`</tbody></table></div></div>`;
  document.querySelectorAll("[data-cmp-job]").forEach(tr => {
    tr.onclick = () => { currentTab = tr.getAttribute("data-cmp-job"); deepLinkNotice = ""; syncUrlState(); render(); };
  });
}

function newestSyncAgeLabel(){
  const epochs = (DATA.runs || []).map(r => r.last_sync_epoch).filter(v => typeof v === "number" && Number.isFinite(v));
  if (!epochs.length) return "";
  const ageSec = Math.max(0, Date.now() / 1000 - arrMax(epochs));
  return ` · data ${fmtAge(ageSec)} ago`;
}

function updateLiveBar(){
  if (!LIVE_MODE) return;
  const bar = document.getElementById("live-bar");
  bar.classList.add("visible");
  const dot = document.getElementById("live-dot");
  const lbl = document.getElementById("live-label");
  const tgl = document.getElementById("live-toggle");
  const upd = document.getElementById("live-updated");
  const sel = document.getElementById("live-interval");
  if (sel) {
    if (!Array.from(sel.options).some(o => Number(o.value) === POLL_MS)) {
      const opt = document.createElement("option");
      opt.value = String(POLL_MS);
      opt.textContent = Math.round(POLL_MS / 1000) + "s";
      sel.appendChild(opt);
    }
    sel.value = String(POLL_MS);
  }
  dot.className = "live-dot" + (liveLastErr ? " err" : (livePaused ? " paused" : ""));
  lbl.textContent = liveLastErr ? (livePaused ? "PAUSED" : "RETRYING") : (livePaused ? "PAUSED" : "LIVE");
  tgl.textContent = livePaused ? "Resume" : "Pause";
  upd.textContent = liveLastErr
    ? (livePaused ? "Disconnected (paused)" : liveLastErr)
    : ((liveLastOkAt ? `Polled ${liveLastOkAt}` : `Every ${Math.round(POLL_MS/1000)}s`) + newestSyncAgeLabel());
}

function captureInnerScrolls(){
  const saved = {};
  document.querySelectorAll("[data-scroll-key]").forEach(el => {
    const k = el.getAttribute("data-scroll-key");
    const atBottom = (el.scrollHeight - el.clientHeight - el.scrollTop) < 12;
    saved[k] = { top: el.scrollTop, atBottom };
  });
  return saved;
}

function restoreInnerScrolls(saved){
  document.querySelectorAll("[data-scroll-key]").forEach(el => {
    const k = el.getAttribute("data-scroll-key");
    const rec = saved[k];
    if (!rec) return;
    if (k === "dbg-console" && rec.atBottom) el.scrollTop = el.scrollHeight;
    else el.scrollTop = rec.top;
  });
}

async function refreshLive(force){
  if (!LIVE_MODE) return;
  if (liveInFlight) {
    if (force) livePendingForce = true;
    return;
  }
  if (!force && (livePaused || document.hidden)) {
    scheduleLivePoll();
    return;
  }
  liveInFlight = true;
  const startedPaused = livePaused;
  const ctrl = (typeof AbortController !== "undefined") ? new AbortController() : null;
  liveAbort = ctrl;
  const tmoId = ctrl ? setTimeout(() => { try { ctrl.abort(); } catch(_e){} }, 15000) : null;
  try {
    const fetchOpts = { cache: "no-store" };
    if (ctrl) fetchOpts.signal = ctrl.signal;
    const resp = await fetch(force ? "/api/data?force=1" : "/api/data", fetchOpts);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const fresh = await resp.json();
    if (!fresh || !Array.isArray(fresh.runs)) throw new Error("Invalid payload");
    if (!force && !startedPaused && livePaused) return;
    const scrollY = window.scrollY;
    const innerScrolls = captureInnerScrolls();
    const ae = document.activeElement;
    const keepInput = ae && ae.id === "dv-q" ? { start: ae.selectionStart, end: ae.selectionEnd } : null;
    Object.assign(DATA, fresh);
    if (!DATA.runs.length) {
      currentTab = "";
    } else if (currentTab === "compare" && DATA.runs.length <= 1) {
      currentTab = DATA.runs[0].job_id;
    } else if (currentTab !== "compare" && !DATA.runs.some(r => r.job_id === currentTab)) {
      currentTab = DATA.runs[0].job_id;
    }
    liveLastErr = "";
    liveLastOkAt = new Date().toLocaleTimeString();
    render();
    restoreInnerScrolls(innerScrolls);
    window.scrollTo(0, scrollY);
    if (keepInput) {
      const inp = document.getElementById("dv-q");
      if (inp) {
        try { inp.focus({ preventScroll: true }); } catch(_e) { inp.focus(); }
        try { inp.setSelectionRange(keepInput.start, keepInput.end); } catch(_e){}
      }
    }
  } catch (err) {
    if (!(err && err.name === "AbortError" && livePaused)) {
      liveLastErr = "Disconnected — retrying";
    }
  } finally {
    if (tmoId) clearTimeout(tmoId);
    if (liveAbort === ctrl) liveAbort = null;
    liveInFlight = false;
    updateLiveBar();
    if (livePendingForce) {
      livePendingForce = false;
      refreshLive(true);
    } else {
      scheduleLivePoll();
    }
  }
}

function scheduleLivePoll(){
  if (!LIVE_MODE) return;
  if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
  if (!livePaused && !document.hidden) {
    liveTimer = setTimeout(() => refreshLive(false), POLL_MS);
  }
}

function initLiveMode(){
  if (!LIVE_MODE) return;
  const tgl = document.getElementById("live-toggle");
  const ref = document.getElementById("live-refresh");
  const sel = document.getElementById("live-interval");
  if (tgl) tgl.onclick = () => {
    livePaused = !livePaused;
    if (livePaused && liveAbort) { try { liveAbort.abort(); } catch(_e){} }
    updateLiveBar();
    scheduleLivePoll();
  };
  if (ref) ref.onclick = () => { refreshLive(true); };
  if (sel) sel.onchange = e => { POLL_MS = Math.max(2000, Number(e.target.value) || 15000); updateLiveBar(); scheduleLivePoll(); };
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !livePaused) refreshLive(false);
    else scheduleLivePoll();
  });
  liveLastOkAt = new Date().toLocaleTimeString();
  updateLiveBar();
  scheduleLivePoll();
}

function render(){
  renderTabs();
  if (!DATA.runs.length) {
    document.getElementById("app").innerHTML='<div class="card"><h2>Waiting for runs...</h2><p class="desc">No workspaces discovered yet under the watched path.</p></div>';
    return;
  }
  if (currentTab === "compare" && DATA.runs.length > 1) {
    renderCompare();
    return;
  }
  const r = DATA.runs.find(x => x.job_id === currentTab) || DATA.runs[0];
  currentTab = r.job_id;
  renderRun(r);
}
resolveInitialDeepLink();
bindCopyLink();
render();
initLiveMode();
</script>
</body>
</html>
"""


def render_html_string(
    payload: dict[str, Any],
    *,
    live_mode: bool = False,
    poll_interval_s: int = 15,
) -> str:
    """Render the complete dashboard HTML string from a payload dict (offline static or live-polling)."""
    clean_json = (
        json.dumps(_sanitize_json(payload), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    poll_ms = max(2, int(poll_interval_s)) * 1000
    # Substitute scalar config tokens BEFORE inserting payload JSON so payload text is never rewritten
    return (
        _HTML_TEMPLATE
        .replace("__LIVE_MODE__", "true" if live_mode else "false")
        .replace("__POLL_MS__", str(poll_ms))
        .replace("__PAYLOAD_JSON__", clean_json)
    )


def _write_html(payload: dict[str, Any], out_path: Path) -> Path:
    parent = out_path.parent
    if parent.is_symlink():
        raise ValueError(f"Refusing to write calibration dashboard through symlinked directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise ValueError(f"Refusing to write calibration dashboard through symlinked directory: {parent}")
    if out_path.is_symlink():
        out_path.unlink()
    html = render_html_string(payload, live_mode=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".calib_dash_", suffix=".tmp", dir=str(parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(html)
        os.replace(str(tmp_p), str(out_path))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return out_path


def build_critic_diagnostic_digest(
    app_dir: str | Path,
    *,
    log_dir: str | Path | None = None,
    seal_ledger: dict[str, Any] | None = None,
    max_chars: int = 3800,
) -> str:
    """Build a compact (~2-3 KB), holdout-seal-safe orientation index for Stage-2a critics & G1 autopsy.

    Intentionally framed as a lightweight starting pointer — never a closed checklist — reporting total counts
    and explicit raw-file paths so the critic inspects workspace files directly for unexpected signals.
    """
    payload = extract_workspace_payload(
        Path(app_dir),
        log_dir=(Path(log_dir) if log_dir is not None else None),
        seal_ledger=seal_ledger,
    )
    all_traces = payload.get("traces") or []
    all_smc = [
        {
            "label": t["label"],
            "n_temps": len(t["points"]),
            "beta_end": round(float(t["points"][-1]["beta"]), 4),
            "acc_end": round(float(t["points"][-1]["acc"]), 3),
            "evals": int(t["points"][-1]["evals"]),
        }
        for t in all_traces
        if t.get("kind") == "smc" and t.get("points")
    ]
    all_amis = [
        {
            "label": t["label"],
            "ess_path": [round(float(p["ess"]), 1) for p in t["points"][-10:]],
        }
        for t in all_traces
        if t.get("kind") == "amis" and t.get("points")
    ]
    all_lik = payload.get("likelihood_weights") or []
    all_tens = payload.get("tensions") or []
    post_block = payload.get("posterior") or {}
    post_flags: dict[str, Any] = {}
    if post_block.get("present") and isinstance(post_block.get("hypotheses"), dict):
        for hk, hd in list(post_block["hypotheses"].items())[:3]:
            if not isinstance(hd, dict):
                continue
            fs = hd.get("flags_summary") or {}
            collin = [f"{c.get('p1')}~{c.get('p2')}(r={c.get('r')})" for c in (hd.get("collinear_pairs") or [])[:4]]
            bcrowd = [
                f"{p.get('name')}({int(round(100*float(p.get('boundary_mass') or 0)))}%)"
                for p in (hd.get("parameters") or [])
                if (p.get("boundary_mass") or 0) >= 0.10
            ][:4]
            if (
                hd.get("degenerate")
                or hd.get("rhat_max_inf")
                or collin
                or bcrowd
                or (fs.get("n_bad_rhat") or 0)
                or (fs.get("n_low_ess") or 0)
                or (fs.get("n_low_tail_ess") or 0)
                or (fs.get("n_flagged_chains") or 0)
            ):
                pf_entry: dict[str, Any] = {
                    "n_bad_rhat": fs.get("n_bad_rhat", 0),
                    "n_low_ess": fs.get("n_low_ess", 0),
                    "n_low_tail_ess": fs.get("n_low_tail_ess", 0),
                    "n_flagged_chains": fs.get("n_flagged_chains", 0),
                    "boundary_ge_10pct": bcrowd,
                    "collinear_ge_0p70": collin,
                }
                if hd.get("degenerate"):
                    pf_entry["degenerate"] = True
                if hd.get("rhat_max_inf"):
                    pf_entry["rhat_max_inf"] = True
                post_flags[str(hk)] = pf_entry
    compact = {
        "seal_status": payload.get("seal_status"),
        "holdout_looks": payload.get("holdout_looks"),
        "raw_workspace_pointers": [
            "output/calibration.json",
            "output/calibration_fit.csv",
            "output/posterior_diagnostics.json",
            "data_collected/manifest.json",
            "data_collected/data_forensics.md",
            "decision_contract.yaml",
            "model/",
        ],
        "counts": {
            "manifest_files": payload.get("manifest_file_count"),
            "fitted_streams_total": len(payload.get("fit_summary") or []),
            "likelihood_streams_total": len(all_lik),
            "benchmarks_total": sum(1 for b in (payload.get("benchmarks") or []) if b.get("role") not in ("pivotal_target", "stage1_anchor")),
            "tensions_total": payload.get("tensions_total", len(all_tens)),
            "smc_traces_total": len(all_smc),
            "amis_traces_total": len(all_amis),
        },
        "data_inventory_summary": [
            {"category": a["category"], "n_files": a["n_files"], "status": a["status"]}
            for a in (payload.get("data_audit") or [])
        ],
        "likelihood_weights_preview": [
            {"stream": w["stream"], "n_obs": w["n_obs"], "n_eff": w["n_eff_units"], "share_pct": w["share_pct"]}
            for w in all_lik[:6]
        ],
        "ensemble_weights": (payload.get("ensemble_stacking") or {}).get("weights") or {},
        "cross_stream_tensions_preview": [
            {"severity": t["severity"], "item": t["item"], "provenance": t["provenance"], "discrepancy": t["metric_str"]}
            for t in all_tens[:8]
        ],
        "recent_smc_traces": all_smc[-4:],
        "recent_amis_traces": all_amis[-5:],
    }
    if post_flags:
        compact["posterior_flags_preview"] = post_flags
    raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)
    if len(raw) > max_chars:
        compact["cross_stream_tensions_preview"] = compact["cross_stream_tensions_preview"][:5]
        compact["recent_amis_traces"] = compact["recent_amis_traces"][-3:]
        compact.pop("posterior_flags_preview", None) if len(json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)) > max_chars else None
        raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)[:max_chars]
    return (
        "\n\n## Host Workspace Orientation Index (Optional Starting Glance)\n"
        "This compact index summarizes selected counts and previews from the workspace — it is NOT a complete view "
        "or a closed checklist. Inspect the raw workspace files directly (`output/calibration.json`, "
        "`output/calibration_fit.csv`, `data_collected/manifest.json`, `data_collected/data_forensics.md`, `model/`) "
        "and pursue any unexpected structural, mechanistic, statistical, or data-quality signals you discover beyond what appears here:\n"
        f"```json\n{raw}\n```\n"
    )


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _job_activity_rank(job_dir: Path) -> tuple[int, float]:
    """Return `(is_running, newest_mtime)` so active jobs sort first, then most recently updated."""
    st = _safe_json(job_dir / "state.json")
    is_running = 1 if str(st.get("state") or "").strip().lower() == "running" else 0
    newest = 0.0
    for cand in (
        job_dir / "state.json",
        job_dir / "out" / "v3_logs" / "v3_run_meta.json",
        job_dir / "out" / "app" / "v3_verify_cal_report.json",
        job_dir / "out" / "app" / "output" / "calibration.json",
    ):
        if cand.is_file() and not cand.is_symlink():
            try:
                newest = max(newest, cand.stat().st_mtime)
            except OSError:
                pass
    log_dir = job_dir / "out" / "v3_logs"
    if log_dir.is_dir() and not log_dir.is_symlink():
        logs = _iter_stage_logs(log_dir)
        if logs:
            newest = max(newest, logs[-1][0])
    if newest <= 0.0:
        try:
            newest = job_dir.stat().st_mtime
        except OSError:
            newest = 0.0
    return is_running, newest


def discover_sweep_job_dirs(
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    *,
    max_runs: int = 16,
) -> list[tuple[str, Path]]:
    """Discover `(sweep_name, job_dir)` pairs across explicit sweep dirs and/or a sweeps root.

    Enforces zero-symlink confinement along every path segment (`vm_jobs/<cluster>/<job>/out/app`).
    Selects the most active/recent `max_runs` (running jobs first), then sorts stably to prevent UI tab jitter.
    """
    candidates: list[tuple[str, Path]] = []

    def _collect_from_sweep(sw_p: Path) -> None:
        if not sw_p.is_dir() or sw_p.is_symlink():
            return
        vm_jobs = sw_p / "vm_jobs"
        if _is_confined_dir(sw_p, vm_jobs):
            for jd in vm_jobs.glob("*/*"):
                if _is_confined_dir(vm_jobs, jd) and _is_confined_dir(jd, jd / "out" / "app"):
                    candidates.append((sw_p.name, jd))
        elif _is_confined_dir(sw_p, sw_p / "out" / "app"):
            candidates.append((sw_p.parent.name or sw_p.name, sw_p))

    for sw in (sweep_dirs or []):
        _collect_from_sweep(Path(sw))

    if sweeps_root is not None:
        root_p = Path(sweeps_root)
        if root_p.is_dir() and not root_p.is_symlink():
            for child in sorted(root_p.iterdir()):
                if _is_confined_dir(root_p, child) and _is_confined_dir(child, child / "vm_jobs"):
                    _collect_from_sweep(child)

    deduped: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for sname, jd in candidates:
        try:
            key = jd.resolve()
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        deduped.append((sname, jd))

    # Compute activity rank ONCE per job, select top `max_runs`, then sort stably by (running, sweep, cluster, job)
    scored: list[tuple[int, float, str, Path]] = []
    for sname, jd in deduped:
        is_run, newest = _job_activity_rank(jd)
        scored.append((is_run, newest, sname, jd))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2], t[3].parent.name, t[3].name))
    selected = scored[:max_runs] if max_runs and max_runs > 0 else scored
    selected.sort(key=lambda t: (-t[0], t[2], t[3].parent.name, t[3].name))
    return [(sname, jd) for _r, _m, sname, jd in selected]


def build_dashboard_payload(
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 16,
) -> dict[str, Any]:
    """Build a fresh dashboard JSON payload for a single workspace, explicit sweep(s), or sweeps root."""
    if sweep_dirs or sweeps_root is not None:
        pairs = discover_sweep_job_dirs(sweep_dirs=sweep_dirs, sweeps_root=sweeps_root, max_runs=max_runs)
        sweep_names = list(dict.fromkeys(sn for sn, _ in pairs))
        # Derive sweep-prefix stability from inputs (not currently discovered count) so IDs never flip mid-session
        multi_sweep = (len(sweep_dirs or []) > 1) or (sweeps_root is not None)
        per_sweep_job_counts: dict[tuple[str, str], int] = defaultdict(int)
        for sname, jd in pairs:
            per_sweep_job_counts[(sname, jd.name)] += 1

        runs: list[dict[str, Any]] = []
        for sname, jd in pairs:
            app_p = jd / "out" / "app"
            raw_log_p = jd / "out" / "v3_logs"
            safe_log_p = raw_log_p if _is_confined_dir(jd, raw_log_p) else None
            try:
                run = extract_workspace_payload(app_p, log_dir=safe_log_p, job_dir=jd)
            except Exception as exc:
                run = {
                    "job_id": jd.name,
                    "title": jd.name,
                    "vm_state": "syncing",
                    "elapsed_hours": None,
                    "vm_cost_usd": None,
                    "vm_cap_usd": None,
                    "llm_cost_usd": None,
                    "active_stage": "syncing",
                    "last_sync_epoch": None,
                    "last_sync_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "seal_status": "sealed",
                    "holdout_looks": 0,
                    "param_counts": {},
                    "ess_summary": {"H1": None, "H2": None, "overall": None},
                    "rhat_summary": {"H1": None, "H2": None, "overall": None},
                    "wape_summary": {"train": None, "rolling": None},
                    "calibration_method": {"sampler": "pending", "likelihood": "", "n_train_obs": None},
                    "ensemble_stacking": {"weights": {}, "regularized_weights": {}, "pseudo_bma_weights": {}, "member_lpd": {}, "stacked_lpd": None, "effective_n_models": None, "ensemble_mode": "unknown", "stacking_reliability": "unknown", "method": "", "benchmark_pass_rates": {}},
                    "stages": [], "traces": [], "models": [], "likelihood_weights": [], "data_audit": [],
                    "data_inventory": {"files": [], "claim_map": [], "stream_accounting": [], "role_summary": {}, "forensics_md": "", "sealed_redacted": True},
                    "benchmarks": [], "tensions": [], "tensions_total": 0, "manifest_file_count": 0,
                    "fit_summary": [], "fit_series": {},
                    "posterior": {"present": False, "hypothesis_order": [], "hypotheses": {}, "total_flags": 0},
                    "scientific_rigor": {"present": False, "allow_holdout": False, "unlocked_sections_redacted": True, "summary": {"n_issues": 0, "burnin_status": "missing", "dt_halving_status": "missing", "n_tension_high": 0, "n_tension_moderate": 0, "n_mislabeled_pd": 0, "ordering_status": "missing", "sweeps_status": "missing", "holdout_decomp_status": "sealed", "validation_guard_status": "sealed"}, "burnin": {"present": False, "per_metric": []}, "dt_halving": {"present": False, "per_metric": []}, "prior_tension": {"present": False, "n_total": 0, "n_tension": 0, "n_moderate": 0, "n_mislabeled_pd": 0, "parameters": []}, "parameter_ordering": {"present": False, "declared_constraints": [], "missing_parameters": [], "verifier_violations": [], "constraints": []}, "contracted_sweeps": {"present": False, "declared": [], "zero_variance_hits": [], "stage1_contracted": [], "stage1_uncontracted": []}, "provenance": None, "holdout_decomposition": None, "validation_guard": None},
                    "model_sources": {"present": False, "files": [], "excluded_while_sealed": 0},
                    "policy": {"present": False, "redacted_while_sealed": True},
                    "debug": {
                        "policy_gate": {"present": False},
                        "verify_cal": {"present": False, "ok": None, "stage": "", "hard_codes": [], "hard_failures": [], "warnings": [], "n_hard_failures_total": 0, "n_warnings_total": 0, "withheld_while_sealed": 0, "key_metrics": {}},
                        "verify_full": {"present": False, "redacted_while_sealed": False, "ok": None, "stage": "", "hard_codes": [], "hard_failures": [], "warnings": [], "n_hard_failures_total": 0, "n_warnings_total": 0, "withheld_while_sealed": 0, "key_metrics": {}},
                        "pivotal_targets": [], "critic_findings": [], "claim_tier_counts": {}, "repair_decisions": [],
                        "live_activity": {"active_log": "", "log_stage": "", "log_age_s": None, "heartbeat": None, "tail_truncated": False, "recent_events": [{"kind": "WARN", "text": f"Transient read error while syncing: {_mask_secrets(str(exc))[:180]}"}]},
                        "summary": {"verifier_ok": None, "verifier_stage": "", "n_hard_failures": 0, "n_warnings": 0, "n_pivotal_pass": 0, "n_pivotal_miss": 0, "n_pivotal_unknown": 0, "n_pivotal_total": 0, "n_critic_high": 0, "n_rollbacks": 0},
                    },
                }
            run["sweep_name"] = sname
            cluster_name = jd.parent.name
            dup_in_sweep = per_sweep_job_counts[(sname, jd.name)] > 1
            if multi_sweep and dup_in_sweep:
                run["job_id"] = f"{sname}/{cluster_name}/{jd.name}"
                run["title"] = f"{sname} · {cluster_name}/{jd.name}"
            elif multi_sweep:
                run["job_id"] = f"{sname}/{jd.name}"
                run["title"] = f"{sname} · {jd.name}"
            elif dup_in_sweep:
                run["job_id"] = f"{cluster_name}/{jd.name}"
                run["title"] = f"{cluster_name} · {jd.name}"
            runs.append(run)
        if title:
            scope_name = title
        elif sweeps_root is not None and not sweep_dirs:
            scope_name = f"{Path(sweeps_root).name} ({len(runs)} runs)"
        elif len(sweep_names) == 1:
            scope_name = sweep_names[0]
        elif sweep_names:
            scope_name = " vs ".join(sweep_names[:4]) + (f" (+{len(sweep_names) - 4})" if len(sweep_names) > 4 else "")
        else:
            scope_name = Path(sweep_dirs[0]).name if sweep_dirs else (Path(sweeps_root).name if sweeps_root else "live")
        return {
            "sweep_name": scope_name,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "generated_epoch": round(time.time(), 2),
            "runs": runs,
        }

    if app_dir is None:
        raise ValueError("Provide app_dir, sweep_dirs, or sweeps_root")
    app_p = Path(app_dir)
    log_p = Path(log_dir) if log_dir is not None else None
    runs_single: list[dict[str, Any]] = []
    if app_p.is_dir() and not app_p.is_symlink():
        runs_single.append(extract_workspace_payload(app_p, log_dir=log_p, title=title, seal_ledger=seal_ledger))
    return {
        "sweep_name": title or app_p.parent.name or app_p.name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "generated_epoch": round(time.time(), 2),
        "runs": runs_single,
    }


def render_calibration_dashboard(
    app_dir: str | Path,
    *,
    log_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
) -> Path:
    """Render a standalone human-facing calibration dashboard HTML for a single workspace."""
    app_p = Path(app_dir)
    payload = build_dashboard_payload(app_dir=app_p, log_dir=log_dir, title=title, seal_ledger=seal_ledger)
    target = Path(out_path) if out_path is not None else (app_p / "output" / "calibration_dashboard.html")
    return _write_html(payload, target)


def render_sweep_calibration_dashboard(
    sweep_dir: str | Path | list[str | Path],
    *,
    out_path: str | Path,
    sweeps_root: str | Path | None = None,
    max_runs: int = 0,
) -> Path:
    """Render a multi-run comparative calibration dashboard from one or more sweep directories (`vm_jobs/*/*`)."""
    sw_list = list(sweep_dir) if isinstance(sweep_dir, (list, tuple)) else [sweep_dir]
    payload = build_dashboard_payload(sweep_dirs=sw_list, sweeps_root=sweeps_root, max_runs=max_runs)
    return _write_html(payload, Path(out_path))


class _LiveDashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _LiveDashboardHTTPServerV6(_LiveDashboardHTTPServer):
    address_family = socket.AF_INET6


def create_live_server(
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 16,
    host: str = "127.0.0.1",
    port: int = 8765,
    poll_interval_s: int = 15,
    cache_ttl_s: float = 2.0,
) -> tuple[_LiveDashboardHTTPServer, str]:
    """Create a read-only loopback HTTP server for live dashboard inspection.

    Returns `(server, url)`. Call `server.serve_forever()` to run and `server.shutdown(); server.server_close()` to stop.
    """
    bind_host = str(host or "127.0.0.1").strip()
    if bind_host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Live dashboard server only binds to loopback hosts ({sorted(_LOOPBACK_HOSTS)}), got: {bind_host!r}"
        )
    if app_dir is None and not sweep_dirs and sweeps_root is None:
        raise ValueError("Provide at least one of app_dir, sweep_dirs, or sweeps_root")

    poll_s = max(2, int(poll_interval_s))
    ttl_s = max(0.0, float(cache_ttl_s))
    build_lock = threading.Lock()
    cache_state: dict[str, Any] = {"ts": 0.0, "payload": None}
    bound_info: dict[str, int] = {"port": int(port)}

    def _get_payload(force: bool = False) -> dict[str, Any]:
        min_refresh = min(0.25, ttl_s) if force else ttl_s
        now = time.monotonic()
        cached = cache_state["payload"]
        if cached is not None and (now - float(cache_state["ts"])) < min_refresh:
            return cached
        with build_lock:
            now2 = time.monotonic()
            cached2 = cache_state["payload"]
            if cached2 is not None and (now2 - float(cache_state["ts"])) < min_refresh:
                return cached2
            fresh = _sanitize_json(
                build_dashboard_payload(
                    app_dir=app_dir,
                    log_dir=log_dir,
                    title=title,
                    sweep_dirs=sweep_dirs,
                    sweeps_root=sweeps_root,
                    max_runs=max_runs,
                )
            )
            cache_state["payload"] = fresh
            cache_state["ts"] = time.monotonic()
            return fresh

    csp_hdr = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; img-src data:; frame-ancestors 'none';"
    )

    def _validate_request_headers(
        route: str,
        req_headers: list[tuple[str, str]] | dict[str, str] | None,
    ) -> tuple[int, bytes] | None:
        if req_headers is None:
            return None
        pairs = list(req_headers.items()) if isinstance(req_headers, dict) else list(req_headers)
        host_vals = [str(v).strip().lower() for k, v in pairs if str(k).lower() == "host"]
        if len(host_vals) != 1 or not host_vals[0]:
            return 400, b'{"error":"invalid_host_header"}'
        p_num = bound_info["port"]
        allowed_hosts = {f"127.0.0.1:{p_num}", f"localhost:{p_num}", f"[::1]:{p_num}"}
        if p_num == 80:
            allowed_hosts.update({"127.0.0.1", "localhost", "[::1]"})
        if host_vals[0] not in allowed_hosts:
            return 403, b'{"error":"forbidden_host"}'
        if route.startswith("/api/"):
            allowed_origins = {f"http://{h}" for h in allowed_hosts}
            for k, v in pairs:
                kl = str(k).lower()
                vl = str(v).strip().lower()
                if kl == "origin" and vl and vl not in allowed_origins:
                    return 403, b'{"error":"forbidden_origin"}'
                if kl == "sec-fetch-site" and vl == "cross-site":
                    return 403, b'{"error":"forbidden_cross_site"}'
        return None

    def _dispatch(
        method: str,
        raw_path: str,
        req_headers: list[tuple[str, str]] | dict[str, str] | None = None,
    ) -> tuple[int, str, bytes, dict[str, str]]:
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
        }
        if str(method).upper() not in ("GET", "HEAD"):
            return 405, "application/json; charset=utf-8", b'{"error":"method_not_allowed"}', headers
        target = str(raw_path or "")
        if not target.startswith("/") or target.startswith("//"):
            return 400, "application/json; charset=utf-8", b'{"error":"invalid_request_target"}', headers
        try:
            parsed = urllib.parse.urlsplit(target)
        except ValueError:
            return 400, "application/json; charset=utf-8", b'{"error":"invalid_request_target"}', headers
        if parsed.scheme or parsed.netloc:
            return 400, "application/json; charset=utf-8", b'{"error":"invalid_request_target"}', headers
        route = parsed.path
        hdr_err = _validate_request_headers(route, req_headers)
        if hdr_err is not None:
            return hdr_err[0], "application/json; charset=utf-8", hdr_err[1], headers
        qs = urllib.parse.parse_qs(parsed.query)
        force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
        try:
            if route == "/api/health":
                cached = cache_state["payload"]
                if cached is None:
                    cached = _get_payload(force=False)
                health = {
                    "ok": True,
                    "live": True,
                    "sweep_name": cached.get("sweep_name", ""),
                    "n_runs": len(cached.get("runs") or []),
                    "generated_at": cached.get("generated_at", ""),
                    "poll_interval_s": poll_s,
                }
                return 200, "application/json; charset=utf-8", json.dumps(health).encode("utf-8"), headers
            if route in ("/", "/index.html"):
                headers["Content-Security-Policy"] = csp_hdr
                if str(method).upper() == "HEAD":
                    return 200, "text/html; charset=utf-8", b"", headers
                payload = _get_payload(force=force)
                html_bytes = render_html_string(payload, live_mode=True, poll_interval_s=poll_s).encode("utf-8")
                return 200, "text/html; charset=utf-8", html_bytes, headers
            if route == "/api/data":
                if str(method).upper() == "HEAD":
                    return 200, "application/json; charset=utf-8", b"", headers
                payload = _get_payload(force=force)
                data_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
                return 200, "application/json; charset=utf-8", data_bytes, headers
            return 404, "application/json; charset=utf-8", b'{"error":"not_found"}', headers
        except Exception as exc:
            err_body = json.dumps({"error": "internal_error", "detail": _mask_secrets(str(exc))[:200]}).encode("utf-8")
            return 500, "application/json; charset=utf-8", err_body, headers

    class _Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(10.0)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _handle_any(self, method: str) -> None:
            req_hdrs = list(self.headers.items())
            status, ctype, body, hdrs = _dispatch(method, self.path, req_hdrs)
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for hk, hv in hdrs.items():
                    self.send_header(hk, hv)
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                return

        def do_GET(self) -> None:
            self._handle_any("GET")

        def do_HEAD(self) -> None:
            self._handle_any("HEAD")

        def do_POST(self) -> None:
            self._handle_any("POST")

        def do_PUT(self) -> None:
            self._handle_any("PUT")

        def do_DELETE(self) -> None:
            self._handle_any("DELETE")

    srv_cls = _LiveDashboardHTTPServerV6 if ":" in bind_host else _LiveDashboardHTTPServer
    httpd = srv_cls((bind_host, int(port)), _Handler)
    actual_port = int(httpd.server_address[1])
    bound_info["port"] = actual_port
    httpd.dispatch_request = _dispatch  # type: ignore[attr-defined]
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return httpd, f"http://{url_host}:{actual_port}/"


def serve_live_dashboard(
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 16,
    host: str = "127.0.0.1",
    port: int = 8765,
    poll_interval_s: int = 15,
    open_browser: bool = False,
    cache_ttl_s: float = 2.0,
) -> int:
    """Start the local read-only live dashboard HTTP server and block until Ctrl-C."""
    httpd, url = create_live_server(
        app_dir=app_dir,
        log_dir=log_dir,
        title=title,
        sweep_dirs=sweep_dirs,
        sweeps_root=sweeps_root,
        max_runs=max_runs,
        host=host,
        port=port,
        poll_interval_s=poll_interval_s,
        cache_ttl_s=cache_ttl_s,
    )
    print(f"[LIVE DASHBOARD] Listening on {url} (poll={max(2, int(poll_interval_s))}s, read-only, Ctrl-C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[LIVE DASHBOARD] Shutting down.", flush=True)
    finally:
        httpd.server_close()
    return 0


_BUNDLE_SECRET_NAMES = frozenset({".env", "credentials.json", "secrets.json", "id_rsa", "id_ed25519"})
_BUNDLE_SECRET_SUFS = (".pem", ".key", ".p12", ".pfx", ".kdbx")
_BUNDLE_SKIP_DIRS = frozenset({
    "__pycache__", ".numba_cache", ".pytest_cache", ".mypy_cache", ".git",
    "staged", "checkpoints", "state_dir",
})
_BUNDLE_SKIP_SUFS = (".pyc", ".pyo", ".nbc", ".nbi", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".hdf5", ".so", ".dylib")
_BUNDLE_DATA_TEXT_SUFS = frozenset({".csv", ".tsv", ".json", ".yaml", ".yml", ".md", ".txt"})


def _bundle_slug(name: str, default: str = "run") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._-")
    return cleaned[:64] or default


def _is_secret_filename(name: str) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return True
    if low in _BUNDLE_SECRET_NAMES or low.startswith(".env.") or low.endswith(_BUNDLE_SECRET_SUFS):
        return True
    return any(tok in low for tok in ("secret", "credential", "apikey", "api_key", "private_key"))


def _scrub_json_bytes_for_bundle(
    path: Path,
    *,
    allow_holdout: bool,
    is_state_json: bool = False,
    is_verify_cal: bool = False,
    is_run_meta: bool = False,
) -> bytes | None:
    st, obj = _read_json_status(path)
    if st != "ok" or not isinstance(obj, dict):
        return None
    doc = json.loads(json.dumps(obj))
    if is_state_json:
        doc.pop("token", None)
        if isinstance(doc.get("cmd"), str):
            doc["cmd"] = _mask_secrets(doc["cmd"])
    if is_run_meta and not allow_holdout:
        if isinstance(doc.get("stages"), list):
            doc["stages"] = [
                s for s in doc["stages"]
                if isinstance(s, dict) and not _is_post_unlock_stage_name(str(s.get("stage") or ""))
            ]
        doc.pop("claim_review", None)
        doc.pop("publication", None)
        doc.pop("policy_summary", None)
        doc = _scrub_sealed_json_tree(doc, allow_meta_keys=True)
    if is_verify_cal and not allow_holdout:
        if isinstance(doc.get("hard_failures"), list):
            doc["hard_failures"] = [
                ("[withheld while holdout seal active]" if _contains_holdout_disclosure(str(x)) else _mask_secrets(str(x)))
                for x in doc["hard_failures"]
            ]
        if isinstance(doc.get("warnings"), list):
            doc["warnings"] = [
                _mask_secrets(str(x)) for x in doc["warnings"] if not _contains_holdout_disclosure(str(x))
            ]
        if isinstance(doc.get("hard_codes"), list):
            doc["hard_codes"] = [c for c in doc["hard_codes"] if not _contains_holdout_disclosure(str(c))]
        if isinstance(doc.get("metrics"), dict):
            doc["metrics"] = _scrub_sealed_json_tree(doc["metrics"], allow_meta_keys=True)
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _filter_fit_csv_for_sealed_bundle(path: Path) -> bytes:
    """Copy a calibration_fit*.csv omitting non-pre-holdout rows and scrubbing secrets."""
    import io

    buf = io.StringIO()
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames:
            return b""
        wr = csv.DictWriter(buf, fieldnames=rd.fieldnames, lineterminator="\n")
        wr.writeheader()
        for row in rd:
            sp = str(row.get("split") or "").strip()
            if not _is_allowed_preholdout_split(sp):
                continue
            cleaned = {k: (_mask_secrets(v) if isinstance(v, str) else v) for k, v in row.items() if k is not None}
            wr.writerow(cleaned)
    return buf.getvalue().encode("utf-8")


def _filter_generic_csv_for_sealed_bundle(
    path: Path,
    *,
    max_bytes: int = 25 * 1024 * 1024,
    require_split_col: bool = False,
) -> bytes:
    """Stream-filter a CSV/TSV for a sealed bundle: drop holdout/unknown split rows, holdout disclosures & scrub secrets."""
    import io

    if path.stat().st_size > max_bytes:
        return b""
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    buf = io.StringIO()
    modified = False
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.reader(fh, delimiter=delim)
        hdr = next(rd, [])
        if not hdr:
            return b""
        full_hdr = [str(c).strip() for c in hdr]
        split_idx = next((i for i, h in enumerate(full_hdr) if h.lower() in _SPLIT_COL_NAMES), None)
        if require_split_col and split_idx is None:
            return b""
        wr = csv.writer(buf, delimiter=delim, lineterminator="\n")
        masked_hdr = [_mask_secrets(c) for c in hdr]
        if masked_hdr != hdr:
            modified = True
        wr.writerow(masked_hdr)
        for row in rd:
            if split_idx is not None:
                sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                if not _is_allowed_preholdout_split(sp_val):
                    modified = True
                    continue
            if any(_contains_holdout_disclosure(str(c)) or _HOLDOUT_DATA_FILE_RE.search(str(c)) for c in row):
                modified = True
                continue
            masked_row = [_mask_secrets(c) for c in row]
            if masked_row != row:
                modified = True
            wr.writerow(masked_row)
    if not modified:
        # Preserve original exact bytes (e.g. CRLF from csv.DictWriter) so bundled source_sha256 stays valid!
        return path.read_bytes()
    return buf.getvalue().encode("utf-8")


def _scrub_json_tree_secrets(obj: Any) -> Any:
    if isinstance(obj, str):
        return _mask_secrets(obj)
    if isinstance(obj, dict):
        return {str(k): _scrub_json_tree_secrets(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_json_tree_secrets(x) for x in obj]
    return obj


def _scrub_sealed_sidecar_for_bundle(path: Path) -> bytes | None:
    st, obj = _read_json_status(path)
    if st != "ok" or not isinstance(obj, dict):
        return None
    doc = _scrub_sealed_json_tree(json.loads(json.dumps(obj)), allow_meta_keys=True)
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _scrub_sealed_calibration_json_for_bundle(path: Path) -> bytes | None:
    st, obj = _read_json_status(path)
    if st != "ok" or not isinstance(obj, dict):
        return None
    doc = json.loads(json.dumps(obj))
    if "stream_accounting" in doc:
        doc["stream_accounting"] = _extract_stream_accounting(doc, allow_holdout=False)
    if "stream_metadata" in doc:
        doc["stream_metadata"] = redact_stream_metadata_for_sealed(doc.get("stream_metadata"), allow_holdout=False)
    if "streams" in doc and isinstance(doc.get("streams"), dict):
        doc["streams"] = redact_stream_metadata_for_sealed(doc.get("streams"), allow_holdout=False)
    doc = _scrub_sealed_json_tree(doc, allow_meta_keys=True)
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _scrub_log_for_bundle(
    path: Path,
    *,
    allow_holdout: bool,
    is_decision_trace: bool = False,
    max_bytes: int = 32 * 1024 * 1024,
) -> bytes:
    """Read a `.log(.gz)` or `.jsonl(.gz)` file, redact secrets, and filter holdout/post-unlock lines when sealed."""
    out_lines: list[str] = []
    total = 0

    def _consume(fh: Any) -> None:
        nonlocal total
        for raw_ln in fh:
            if not allow_holdout:
                if _contains_holdout_disclosure(raw_ln):
                    continue
                if is_decision_trace:
                    try:
                        rec = json.loads(raw_ln)
                        if isinstance(rec, dict) and _is_post_unlock_stage_name(str(rec.get("gate") or "")):
                            continue
                    except Exception:
                        continue
            masked = _mask_secrets(raw_ln)
            total += len(masked.encode("utf-8", errors="replace"))
            if total > max_bytes:
                out_lines.append("[bundle] truncated remaining log bytes beyond cap\n")
                break
            out_lines.append(masked)

    try:
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                try:
                    _consume(fh)
                except (EOFError, OSError):
                    pass
        else:
            with path.open("rt", encoding="utf-8", errors="replace") as fh:
                _consume(fh)
    except OSError:
        return b""
    return "".join(out_lines).encode("utf-8")


def pack_run_bundle(
    out_zip: str | Path,
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 0,
    include_media: bool = False,
    max_file_mb: float = 25.0,
) -> tuple[Path, dict[str, Any]]:
    """Export a clean, secret-scrubbed, holdout-seal-safe `.zip` run bundle readable directly by the dashboard.

    Unzipping produces `<bundle_stem>/` containing:
      - `calibration_dashboard.html` (standalone offline dashboard; double-click with zero install)
      - `bundle_manifest.json` (run inventory, seal statuses, skipped files, viewer quickstart)
      - `vm_jobs/<sweep>/<job_id>/out/{app,v3_logs}` (directly compatible with `--sweep-dir <unzipped> --serve`)
    """
    out_p = Path(out_zip)
    if out_p.suffix.lower() != ".zip":
        out_p = out_p.with_suffix(".zip")
    parent = out_p.parent
    _mac_sys = frozenset({"/tmp", "/var", "/etc"})
    if parent.is_symlink() and str(parent) not in _mac_sys:
        raise ValueError(f"Refusing to write run bundle through symlinked directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if (parent.is_symlink() and str(parent) not in _mac_sys) or out_p.is_symlink():
        raise ValueError(f"Refusing to write run bundle to symlink path: {out_p}")

    # Resolve run tuples: (sweep_label, job_id_label, app_path, raw_log_path_or_None, safe_log_path_or_None, job_path_or_None)
    # Preserve raw_log_path distinctly from safe_log_path so symlinked/invalid host log_dir ALWAYS fails closed!
    run_specs: list[tuple[str, str, Path, Path | None, Path | None, Path | None]] = []
    if sweep_dirs or sweeps_root is not None:
        pairs = discover_sweep_job_dirs(sweep_dirs=sweep_dirs, sweeps_root=sweeps_root, max_runs=max_runs)
        for sname, jd in pairs:
            app_p = jd / "out" / "app"
            raw_log_p = jd / "out" / "v3_logs"
            has_raw_log = raw_log_p.exists() or raw_log_p.is_symlink()
            safe_log_p = raw_log_p if _is_confined_dir(jd, raw_log_p) else None
            run_specs.append((sname, jd.name, app_p, raw_log_p if has_raw_log else None, safe_log_p, jd))
    elif app_dir is not None:
        app_p = Path(app_dir)
        if not app_p.is_dir() or app_p.is_symlink():
            raise ValueError(f"app_dir does not exist or is a symlink: {app_p}")
        raw_log_p = Path(log_dir) if log_dir is not None else None
        safe_log_p = raw_log_p if (raw_log_p is not None and raw_log_p.is_dir() and not raw_log_p.is_symlink()) else None
        run_specs.append((_bundle_slug(title or app_p.parent.name or "local"), _bundle_slug(app_p.name), app_p, raw_log_p, safe_log_p, None))
    else:
        raise ValueError("Provide app_dir, sweep_dirs, or sweeps_root to pack_run_bundle")

    if not run_specs:
        raise ValueError("No valid runs discovered to pack")

    payload = build_dashboard_payload(
        app_dir=app_dir,
        log_dir=log_dir,
        title=title,
        sweep_dirs=sweep_dirs,
        sweeps_root=sweeps_root,
        max_runs=max_runs,
    )
    dash_html = render_html_string(payload, live_mode=False)

    root_dir = _bundle_slug(out_p.stem, default="modeling_bundle")
    max_file_bytes = max(1, int(float(max_file_mb) * 1024 * 1024))
    manifest_runs: list[dict[str, Any]] = []
    skipped_counts: dict[str, int] = defaultdict(int)
    packed_files = 0

    fd, tmp_name = tempfile.mkstemp(prefix=".ma_bundle_", suffix=".zip.tmp", dir=str(parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr(f"{root_dir}/calibration_dashboard.html", dash_html.encode("utf-8"))
            packed_files += 1

            used_slots: set[tuple[str, str]] = set()
            for idx, (sname, jid, app_p, raw_log_p, log_p, jd) in enumerate(run_specs):
                if raw_log_p is not None and log_p is None:
                    # Explicitly supplied or present host log_dir is invalid/symlinked -> fail closed!
                    seal_status, currently_sealed, holdout_looks, allow_holdout = "sealed", True, 0, False
                else:
                    seal_status, currently_sealed, holdout_looks, allow_holdout = _resolve_holdout_seal(app_p, raw_log_p, None)
                sw_slug = _bundle_slug(sname, default="sweep")
                job_slug = _bundle_slug(jid, default=f"run_{idx + 1}")
                if (sw_slug, job_slug) in used_slots:
                    job_slug = f"{job_slug}_{idx + 1}"
                used_slots.add((sw_slug, job_slug))
                arc_job = f"{root_dir}/vm_jobs/{sw_slug}/{job_slug}"
                run_file_count = 0

                def _write_bytes(arc_rel: str, data: bytes) -> None:
                    nonlocal packed_files, run_file_count
                    zf.writestr(f"{arc_job}/{arc_rel}", data)
                    packed_files += 1
                    run_file_count += 1

                _TEXT_SCRUB_SUFS = (".py", ".yaml", ".yml", ".json", ".md", ".txt", ".csv", ".tsv")

                def _copy_file_checked(src: Path, arc_rel: str, *, scrub_text: bool = False) -> None:
                    nonlocal packed_files, run_file_count
                    if not src.is_file() or src.is_symlink():
                        skipped_counts["symlink_or_missing"] += 1
                        return
                    try:
                        sz = src.stat().st_size
                    except OSError:
                        skipped_counts["io_error"] += 1
                        return
                    if sz > max_file_bytes:
                        skipped_counts["oversized"] += 1
                        return
                    if scrub_text and src.suffix.lower() in _TEXT_SCRUB_SUFS:
                        try:
                            raw_txt = src.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            skipped_counts["io_error"] += 1
                            return
                        zf.writestr(f"{arc_job}/{arc_rel}", _mask_secrets(raw_txt).encode("utf-8"))
                    else:
                        zf.write(src, arcname=f"{arc_job}/{arc_rel}")
                    packed_files += 1
                    run_file_count += 1

                # 1. Job-level metadata (state.json scrubbed, cap_projection.json)
                if jd is not None and jd.is_dir() and not jd.is_symlink():
                    st_bytes = _scrub_json_bytes_for_bundle(jd / "state.json", allow_holdout=allow_holdout, is_state_json=True)
                    if st_bytes is not None:
                        _write_bytes("state.json", st_bytes)
                    cap_p = jd / "cap_projection.json"
                    if cap_p.is_file() and not cap_p.is_symlink():
                        _copy_file_checked(cap_p, "cap_projection.json", scrub_text=True)

                # 2. Top-level app_dir contracts, reports & critiques (sealed-aware)
                top_files = [
                    "decision_contract.yaml",
                    "intervention_contract.yaml",
                    "v3_verify_cal_report.json",
                    "cal_pre_policy_critique.json",
                    "v3_handoff.json",
                    "v3_run_meta.json",
                ]
                if allow_holdout:
                    top_files.extend(["v3_verify_report.json", "cross_model_critique.json"])
                for fn in top_files:
                    fp = _confine_regular_file(app_p, fn)
                    if fp is None:
                        continue
                    if fn in ("v3_verify_cal_report.json", "v3_run_meta.json") and not allow_holdout:
                        cleaned = _scrub_json_bytes_for_bundle(
                            fp,
                            allow_holdout=False,
                            is_verify_cal=(fn == "v3_verify_cal_report.json"),
                            is_run_meta=(fn == "v3_run_meta.json"),
                        )
                        if cleaned is not None:
                            _write_bytes(f"out/app/{fn}", cleaned)
                    else:
                        _copy_file_checked(fp, f"out/app/{fn}", scrub_text=True)

                # 3. out/app/output/** (reports, briefs, CSVs, PNGs, JSONs; skip binary caches & post-unlock artifacts while sealed)
                _SEALED_OUTPUT_EXACT_SKIP = frozenset({
                    "verifier_report.json",
                    "answer.json",
                    "scenarios.csv",
                    "sensitivity.json",
                    "publication_brief.md",
                    "publication_brief.docx",
                    "publication_brief.pdf",
                    "publication_brief.html",
                    "report.md",
                    "report.html",
                    "report.pdf",
                    "report.docx",
                    "governance_appendix.md",
                    "governance_appendix.html",
                    "calibration_dashboard.html",
                    "holdout_eval.json",
                    "model_spec.yaml",
                })
                out_dir = app_p / "output"
                if _is_confined_dir(app_p, out_dir):
                    for p in sorted(out_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(out_dir)
                        rel_pos = rel.as_posix()
                        if any(part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(out_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if _is_secret_filename(nl) or any(_is_secret_filename(pt.lower()) for pt in rel.parts[:-1]):
                            skipped_counts["secret_name"] += 1
                            continue
                        if nl.endswith(_BUNDLE_SKIP_SUFS):
                            skipped_counts["binary_cache"] += 1
                            continue
                        if not allow_holdout:
                            # Explicitly allow holdout_seal_audit.json (the seal status record itself, zero holdout data)
                            if nl != "holdout_seal_audit.json":
                                if (
                                    nl in _SEALED_OUTPUT_EXACT_SKIP
                                    or nl.startswith(("publication_brief", "policy_", "trial_replay", "rct_replay", "prospective_eval", "cea_", "scenario", "model_spec"))
                                    or _HOLDOUT_DATA_FILE_RE.search(rel_pos)
                                    or _SEALED_EXCLUDED_MODEL_SCRIPT_RE.search(rel_pos)
                                ):
                                    skipped_counts["sealed_redacted"] += 1
                                    continue
                            if nl == "claim_review.json":
                                # While sealed, never pack agent-writable output/claim_review.json (host pre_policy_claim_review.json lives in v3_logs/)
                                skipped_counts["sealed_redacted"] += 1
                                continue
                            if (nl.startswith("calibration_fit") or nl.startswith("calibration_diagnostics") or nl == "diagnostic_timeseries.csv") and nl.endswith(".csv"):
                                _write_bytes(f"out/app/output/{rel_pos}", _filter_fit_csv_for_sealed_bundle(p))
                                continue
                            if nl == "observation_provenance.json":
                                red_prov = load_observation_provenance(app_p, allow_holdout=False)
                                _write_bytes(
                                    f"out/app/output/{rel_pos}",
                                    _mask_secrets(json.dumps({"schema": 1, "sources": red_prov["sources"], "observations": list(red_prov["observations_by_id"].values())}, indent=2)).encode("utf-8"),
                                )
                                continue
                            if nl == "stream_metadata.json":
                                st_sm, obj_sm = _read_json_status(p)
                                if st_sm == "ok" and isinstance(obj_sm, dict):
                                    raw_map = obj_sm.get("streams") if isinstance(obj_sm.get("streams"), dict) else obj_sm
                                    safe_sm = redact_stream_metadata_for_sealed(raw_map, allow_holdout=False)
                                    safe_sm = _scrub_sealed_json_tree(safe_sm, allow_meta_keys=True)
                                    out_sm = {"schema": obj_sm.get("schema", 1), "streams": safe_sm} if "streams" in obj_sm else safe_sm
                                    _write_bytes(
                                        f"out/app/output/{rel_pos}",
                                        (json.dumps(_sanitize_json(out_sm), indent=2, allow_nan=False) + "\n").encode("utf-8"),
                                    )
                                continue
                            if nl.startswith("posterior_draws") and nl.endswith(".csv"):
                                _write_bytes(f"out/app/output/{rel_pos}", _filter_generic_csv_for_sealed_bundle(p, max_bytes=max_file_bytes))
                                continue
                            if nl in ("posterior_diagnostics.json", "posterior_draws_summary.json"):
                                cleaned_pd = _scrub_sealed_sidecar_for_bundle(p)
                                if cleaned_pd is not None:
                                    _write_bytes(f"out/app/output/{rel_pos}", cleaned_pd)
                                continue
                            if nl == "calibration.json":
                                cleaned_cal = _scrub_sealed_calibration_json_for_bundle(p)
                                if cleaned_cal is not None:
                                    _write_bytes(f"out/app/output/{rel_pos}", cleaned_cal)
                                continue
                        _copy_file_checked(p, f"out/app/output/{rel_pos}", scrub_text=True)

                # 4. out/app/model/**/*.py (source code only; skip binary caches, secret files & post-unlock scripts while sealed)
                model_dir = app_p / "model"
                if _is_confined_dir(app_p, model_dir):
                    for p in sorted(model_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(model_dir)
                        rel_pos = rel.as_posix()
                        if any(part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(model_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if _is_secret_filename(nl) or any(_is_secret_filename(pt.lower()) for pt in rel.parts[:-1]):
                            skipped_counts["secret_name"] += 1
                            continue
                        if not allow_holdout and (nl.startswith("model_spec") or _SEALED_EXCLUDED_MODEL_SCRIPT_RE.search(rel_pos)):
                            skipped_counts["sealed_redacted"] += 1
                            continue
                        if nl.endswith(_BUNDLE_SKIP_SUFS) or ("_cache" in rel.parts[:-1] and not nl.endswith(".py")):
                            skipped_counts["binary_cache"] += 1
                            continue
                        if nl.endswith((".py", ".yaml", ".yml", ".json", ".md", ".txt")):
                            _copy_file_checked(p, f"out/app/model/{rel_pos}", scrub_text=True)
                        else:
                            skipped_counts["non_code_model_file"] += 1

                # 5. out/app/data_collected/** (manifest + scrubbed/filtered tabular/text by default; PDFs/XMLs when include_media=True)
                data_dir = app_p / "data_collected"
                if _is_confined_dir(app_p, data_dir):
                    for p in sorted(data_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(data_dir)
                        rel_pos = rel.as_posix()
                        if any(part.startswith(".") or part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(data_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if p.name.startswith(".") or _is_secret_filename(nl) or any(_is_secret_filename(pt.lower()) for pt in rel.parts[:-1]):
                            skipped_counts["secret_name"] += 1
                            continue
                        if not allow_holdout:
                            if nl == "data_forensics.md" or _HOLDOUT_DATA_FILE_RE.search(rel_pos):
                                skipped_counts["sealed_redacted"] += 1
                                continue
                        if (not include_media) and p.suffix.lower() not in _BUNDLE_DATA_TEXT_SUFS:
                            skipped_counts["raw_media_omitted"] += 1
                            continue
                        if not allow_holdout and p.suffix.lower() in (".csv", ".tsv"):
                            # Explicitly pre-split *_train.csv still get row-level split/holdout/secret filtering
                            # (preserving LF line endings & SHA-256 for clean train CSVs); unsplit CSVs lacking a
                            # split column are omitted while sealed because they may contain holdout rows!
                            filt = _filter_generic_csv_for_sealed_bundle(
                                p,
                                max_bytes=max_file_bytes,
                                require_split_col=not nl.endswith(("_train.csv", "_train.tsv")),
                            )
                            if filt:
                                _write_bytes(f"out/app/data_collected/{rel_pos}", filt)
                            else:
                                skipped_counts["sealed_redacted"] += 1
                            continue
                        _copy_file_checked(p, f"out/app/data_collected/{rel_pos}", scrub_text=True)

                # 6. out/v3_logs/ (metadata + scrubbed decision trace & stage logs; pre-unlock only while sealed)
                if log_p is not None and log_p.is_dir() and not log_p.is_symlink():
                    meta_names = ["v3_run_meta.json", "holdout_seal_ledger.json", "pre_policy_claim_review.json"]
                    if allow_holdout:
                        meta_names.append("claim_review.json")
                    for fn in meta_names:
                        fp = _confine_regular_file(log_p, fn)
                        if fp is None:
                            continue
                        if fn == "v3_run_meta.json" and not allow_holdout:
                            cleaned = _scrub_json_bytes_for_bundle(fp, allow_holdout=False, is_run_meta=True)
                            if cleaned is not None:
                                _write_bytes(f"out/v3_logs/{fn}", cleaned)
                        else:
                            _copy_file_checked(fp, f"out/v3_logs/{fn}")
                    # Scrub decision_trace.jsonl(.gz) -> write clean decision_trace.jsonl
                    dt_cands = []
                    for pr, nm in ((1, "decision_trace.jsonl.gz"), (0, "decision_trace.jsonl")):
                        cp = log_p / nm
                        if cp.is_file() and not cp.is_symlink():
                            try:
                                dt_cands.append((cp.stat().st_mtime, pr, cp))
                            except OSError:
                                pass
                    if dt_cands:
                        dt_cands.sort(reverse=True)
                        _write_bytes(
                            "out/v3_logs/decision_trace.jsonl",
                            _scrub_log_for_bundle(dt_cands[0][2], allow_holdout=allow_holdout, is_decision_trace=True),
                        )
                    # Scrub stage logs -> write clean <stage>.log (ZIP_DEFLATED compresses cleanly without double-gzip)
                    for _mt, lp in _iter_stage_logs(log_p):
                        st_name = _stage_name_from_log(lp)
                        if not allow_holdout and _is_post_unlock_stage_name(st_name):
                            skipped_counts["sealed_redacted"] += 1
                            continue
                        _write_bytes(f"out/v3_logs/{_bundle_slug(st_name)}.log", _scrub_log_for_bundle(lp, allow_holdout=allow_holdout))

                manifest_runs.append({
                    "sweep": sw_slug,
                    "job_id": job_slug,
                    "seal_status": seal_status,
                    "currently_sealed": currently_sealed,
                    "holdout_looks": holdout_looks,
                    "files_packed": run_file_count,
                })

            manifest_doc = {
                "schema": 1,
                "packed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "bundle_root": root_dir,
                "include_media": bool(include_media),
                "runs": manifest_runs,
                "total_files": packed_files + 1,
                "skipped_counts": dict(skipped_counts),
                "quickstart": {
                    "offline_html": f"Open {root_dir}/calibration_dashboard.html in any browser (zero install).",
                    "local_server": f"python3 -m v3.calibration_dashboard --sweep-dir ./{root_dir} --serve --open",
                },
            }
            zf.writestr(f"{root_dir}/bundle_manifest.json", (json.dumps(manifest_doc, indent=2) + "\n").encode("utf-8"))
        os.replace(str(tmp_p), str(out_p))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return out_p, manifest_doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render, live-serve, or bundle the interactive calibration & debug dashboard.")
    ap.add_argument("--app-dir", type=Path, default=None, help="Single workspace app_dir")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional v3_logs directory for single workspace")
    ap.add_argument("--title", default=None, help="Optional dashboard title override")
    ap.add_argument(
        "--sweep-dir",
        type=Path,
        action="append",
        default=[],
        help="Multi-run sweep directory containing vm_jobs/ or a single job bundle (repeatable)",
    )
    ap.add_argument(
        "--sweeps-root",
        type=Path,
        default=None,
        help="Root directory containing multiple Coiled sweep folders (auto-discovers active/recent runs)",
    )
    ap.add_argument("--max-runs", type=int, default=None, help="Maximum runs to display (default: 16 for --serve/--sweeps-root, unlimited for static/pack)")
    ap.add_argument("--out", type=Path, default=None, help="Output HTML path (static offline mode)")
    ap.add_argument("--pack-bundle", type=Path, default=None, help="Export a clean, secret-free shareable .zip bundle at this path")
    ap.add_argument("--include-media", action="store_true", help="With --pack-bundle: also include PDFs/XMLs in data_collected/ (larger zip)")
    ap.add_argument("--serve", action="store_true", help="Run a local read-only live HTTP server with auto-refresh")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback bind host for --serve (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Port for --serve (default: 8765)")
    ap.add_argument("--interval", type=int, default=15, help="Auto-refresh interval in seconds for --serve (default: 15)")
    ap.add_argument("--open", dest="open_browser", action="store_true", help="Open the live dashboard URL in the default browser")
    args = ap.parse_args(argv)

    has_sweeps = bool(args.sweep_dir) or (args.sweeps_root is not None)
    if not has_sweeps and args.app_dir is None:
        ap.error("Provide --app-dir, --sweep-dir, or --sweeps-root")

    eff_max_runs = args.max_runs if args.max_runs is not None else (16 if (args.serve or args.sweeps_root is not None) else 0)
    if args.pack_bundle is not None:
        zip_path, man = pack_run_bundle(
            args.pack_bundle,
            app_dir=args.app_dir,
            log_dir=args.log_dir,
            title=args.title,
            sweep_dirs=args.sweep_dir or None,
            sweeps_root=args.sweeps_root,
            max_runs=eff_max_runs,
            include_media=bool(args.include_media),
        )
        mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
        print(f"PACKED {zip_path} ({mb} MB, {len(man['runs'])} run(s), {man['total_files']} files)")
        return 0

    if args.serve:
        return serve_live_dashboard(
            app_dir=args.app_dir,
            log_dir=args.log_dir,
            title=args.title,
            sweep_dirs=args.sweep_dir or None,
            sweeps_root=args.sweeps_root,
            max_runs=eff_max_runs,
            host=args.host,
            port=args.port,
            poll_interval_s=args.interval,
            open_browser=args.open_browser,
        )

    if has_sweeps:
        if args.out is not None:
            out = args.out
        elif len(args.sweep_dir) == 1:
            out = args.sweep_dir[0] / "calibration_dashboard.html"
        elif args.sweeps_root is not None:
            out = args.sweeps_root / "calibration_dashboard.html"
        else:
            out = Path("calibration_dashboard.html")
        payload = build_dashboard_payload(
            sweep_dirs=args.sweep_dir or None,
            sweeps_root=args.sweeps_root,
            title=args.title,
            max_runs=eff_max_runs,
        )
        res = _write_html(payload, out)
    else:
        res = render_calibration_dashboard(args.app_dir, log_dir=args.log_dir, out_path=args.out, title=args.title)
    print(f"WROTE {res} ({round(res.stat().st_size / 1024, 1)} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
