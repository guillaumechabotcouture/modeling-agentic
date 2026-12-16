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

from v3.adapters._proc import redact_secrets as _proc_redact_secrets
from v3.holdout_seal import _PREHOLDOUT_SPLITS, _is_holdout_fit_split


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
    r"(?:^|_)(?:holdout|held_?out|oos|out_of_sample|post_?unlock|unblinded)(?:$|_)",
    re.I,
)
_HOLDOUT_DISCLOSURE_RE = re.compile(
    r"(?i)(?<!pre[-_ ])\b(?:holdout|held[-_ ]?out|out[-_ ]?of[-_ ]?sample|post[-_ ]?unlock|unblinded)\b"
)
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


def _load_fit_series(app_dir: Path, *, allow_holdout: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load calibration_fit.csv and any sibling calibration_fit_*.csv grouped by (split, base_metric, stratum)."""
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}, []
    csv_files: list[tuple[Path, str]] = []
    if (main_p := out_dir / "calibration_fit.csv").is_file() and not main_p.is_symlink():
        csv_files.append((main_p, ""))
    for extra in sorted(out_dir.glob("calibration_fit_*.csv")):
        if extra.is_file() and not extra.is_symlink():
            tag = extra.stem.removeprefix("calibration_fit_") + "_"
            csv_files.append((extra, tag))

    for fp, pref in csv_files:
        try:
            with fp.open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    split = str(row.get("split") or "").strip()
                    if not allow_holdout:
                        low_sp = split.lower()
                        if not split or _is_holdout_fit_split(split) or not any(tok in low_sp for tok in _PREHOLDOUT_SPLITS):
                            continue
                    elif not split:
                        split = "unspecified"
                    raw_metric = str(row.get("metric") or "series").strip()
                    stratum = str(row.get("stratum") or "all").strip()
                    period = str(row.get("period") or "").strip()
                    base_m, mtag = _strip_hyp_suffix(raw_metric)
                    if pref and not base_m.startswith(pref):
                        base_m = pref + base_m
                    obs = _to_float(row.get("observed"))
                    mod = _to_float(row.get("modeled"))
                    lo = _to_float(row.get("ci_low"))
                    hi = _to_float(row.get("ci_high"))
                    if obs is None and mod is None:
                        continue
                    key = (split, base_m, stratum)
                    rec = grouped[key].setdefault(period, {"period": period, "obs": obs})
                    if rec["obs"] is None and obs is not None:
                        rec["obs"] = obs
                    if mtag == "stacked":
                        rec["stacked"], rec["ci_low"], rec["ci_high"] = mod, lo, hi
                    else:
                        rec[mtag] = mod
        except (OSError, csv.Error):
            continue

    def _period_sort_key(p: str) -> tuple[int, float, str]:
        f = _to_float(p)
        if f is not None:
            return (0, f, p)
        m = re.match(r"^(\d{4})[-/](\d{1,2})", p)
        if m:
            return (0, int(m.group(1)) + (int(m.group(2)) - 1) / 12.0, p)
        return (1, 0.0, p)

    series_map: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for (split, metric, stratum), pmap in sorted(grouped.items()):
        pts = sorted(pmap.values(), key=lambda r: _period_sort_key(r["period"]))
        sid = f"{split}|{metric}|{stratum}"

        def _wape(field: str) -> float | None:
            pairs = [(r["obs"], r.get(field)) for r in pts if r.get("obs") is not None and r.get(field) is not None]
            if not pairs:
                return None
            denom = sum(abs(o) for o, _ in pairs)
            return round(sum(abs(m - o) for o, m in pairs) / denom, 4) if denom > 1e-12 else None

        cov_pairs = [(r["obs"], r.get("ci_low"), r.get("ci_high")) for r in pts if r.get("obs") is not None and r.get("ci_low") is not None and r.get("ci_high") is not None]
        ci_cov = round(sum(1 for o, lo, hi in cov_pairs if lo <= o <= hi) / len(cov_pairs), 3) if cov_pairs else None
        obs_vals = [r["obs"] for r in pts if r.get("obs") is not None]
        st_pairs = [(r["obs"], r.get("stacked")) for r in pts if r.get("obs") is not None and r.get("stacked") is not None]
        bias = round(sum(m - o for o, m in st_pairs) / len(st_pairs), 3) if st_pairs else None

        series_map[sid] = {"id": sid, "split": split, "metric": metric, "stratum": stratum, "n_obs": len(pts), "points": pts}
        summary_rows.append({
            "id": sid, "split": split, "metric": metric, "stratum": stratum, "n_obs": len(pts),
            "obs_mean": round(sum(obs_vals) / len(obs_vals), 2) if obs_vals else None,
            "wape_stacked": _wape("stacked"), "wape_h1": _wape("h1"), "wape_h2": _wape("h2"),
            "ci_cov": ci_cov, "bias": bias,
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


def _extract_data_inventory(app_dir: Path, *, allow_holdout: bool) -> dict[str, Any]:
    """Extract gathered/extracted file catalog with source links, CSV schemas, claim links, and forensics text."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    raw_files = [f for f in (man.get("files") or []) if isinstance(f, dict)]
    items: list[dict[str, Any]] = []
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
        n_rows: int | None = None
        cols: list[str] = []
        preview_rows: list[list[str]] = []
        if ext == "csv" and p is not None:
            try:
                with p.open(encoding="utf-8", errors="replace") as fh:
                    rd = csv.reader(fh)
                    hdr = next(rd, [])
                    cols = [str(c).strip() for c in hdr[:14]]
                    cnt = 0
                    for row in rd:
                        cnt += 1
                        if allow_holdout and len(preview_rows) < 3:
                            preview_rows.append([str(c)[:48] for c in row[:10]])
                    n_rows = cnt
            except Exception:
                pass
        src_url = _safe_http_url(f.get("source_url") or f.get("url"))
        items.append({
            "filename": fn,
            "ext": ext,
            "source": str(f.get("source") or ""),
            "url": src_url,
            "description": str(f.get("description") or "")[:240],
            "sha256": str(f.get("sha256") or "")[:12],
            "size_kb": size_kb,
            "n_rows": n_rows,
            "cols": cols,
            "preview_rows": preview_rows,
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
                            "statement": str(pc.get(cid) or meta.get("statement") or "")[:220],
                            "data_files": [str(x) for x in (meta.get("data_files") or [])],
                            "bib_refs": [str(x) for x in (meta.get("bib_refs") or [])],
                            "source": str(meta.get("source") or "")[:160],
                        })
        except Exception:
            pass

    forensics_md = ""
    if allow_holdout:
        f_p = _confine_regular_file(data_dir, "data_forensics.md")
        if f_p is not None:
            try:
                forensics_md = f_p.read_text(encoding="utf-8", errors="replace")[:18000]
            except OSError:
                forensics_md = ""

    return {"files": items, "claim_map": claim_map, "forensics_md": forensics_md, "sealed_redacted": not allow_holdout}


def _extract_benchmarks(cal: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse benchmark_replay across both dict ({H1/h1: [...], H2/h2: [...]}) and top-level list schemas."""
    raw_br = cal.get("benchmark_replay")
    h1_list: list[dict[str, Any]] = []
    h2_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_br, list):
        h1_list = [b for b in raw_br if isinstance(b, dict)]
    elif isinstance(raw_br, dict):
        low_map = {str(k).lower(): v for k, v in raw_br.items()}
        raw_h1 = low_map.get("h1")
        raw_h2 = low_map.get("h2")
        if isinstance(raw_h1, list):
            h1_list = [b for b in raw_h1 if isinstance(b, dict)]
        elif not h1_list:
            for v in raw_br.values():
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
    return out


def _build_generic_data_audit(app_dir: Path, cal: dict[str, Any], fit_summary: list[dict[str, Any]], benchmarks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Domain-agnostic inventory of collected manifest files alongside observed fitted-stream & benchmark counts."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    files = [f for f in (man.get("files") or []) if isinstance(f, dict)]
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
    n_bm = len(benchmarks)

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
        "synthetic_recovery_min_ess",
        "train_max_abs_lag1_autocorr",
    )
    holdout_keys = (
        "holdout_wape",
        "holdout_ci_coverage",
        "holdout_r2",
        "holdout_host_persistence_wape",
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
        if log_ok and log_dir is not None:
            claim_rev = _safe_json(log_dir / "pre_policy_claim_review.json")
        if not claim_rev and out_ok:
            cand_cr = _safe_json(app_dir / "output" / "claim_review.json")
            src_tag = str(cand_cr.get("source") or "").lower()
            if cand_cr and (not src_tag or src_tag.startswith(("pre_policy", "stage2a"))):
                claim_rev = cand_cr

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


def _pooled_split_wape(series_map: dict[str, Any], fit_summary: list[dict[str, Any]], split_pred: Any) -> float | None:
    """Compute pooled observation-weighted WAPE matching verifier semantics: sum(|obs-mod|) / sum(|obs|)."""
    abs_err = 0.0
    abs_obs = 0.0
    n_pts = 0
    for r in fit_summary:
        if not split_pred(str(r.get("split") or "")):
            continue
        ser = series_map.get(r["id"]) or {}
        for pt in _as_list(ser.get("points")):
            if not isinstance(pt, dict):
                continue
            o, m = pt.get("obs"), pt.get("stacked")
            if isinstance(o, (int, float)) and isinstance(m, (int, float)) and math.isfinite(o) and math.isfinite(m):
                abs_err += abs(float(o) - float(m))
                abs_obs += abs(float(o))
                n_pts += 1
    if n_pts == 0 or abs_obs <= 1e-12:
        return None
    return round(abs_err / abs_obs, 4)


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

    series_map, fit_summary = _load_fit_series(app_dir, allow_holdout=allow_holdout)
    models = _extract_models_evolution(safe_log_dir, cal, fit_summary)
    lik_weights = _extract_likelihood_weights(cal, fit_summary)
    benchmarks = _extract_benchmarks(cal)
    data_audit, n_manifest = _build_generic_data_audit(app_dir, cal, fit_summary, benchmarks)
    data_inventory = _extract_data_inventory(app_dir, allow_holdout=allow_holdout)
    debug_info = _extract_live_debug(app_dir, safe_log_dir, allow_holdout=allow_holdout)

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
        obs, mod = b.get("observed"), b.get("h1_modeled")
        if obs is None or mod is None:
            continue
        rel_err = abs(mod - obs) / max(abs(obs), 1e-6)
        failed = b.get("h1_pass") is False or b.get("h2_pass") is False
        tensions.append({
            "kind": f"Benchmark ({b['role'] or 'external'})",
            "item": b["label"],
            "provenance": b["provenance"],
            "metric_str": f"obs={obs:.3g} vs H1={mod:.3g}" + (f" (H2={b['h2_modeled']:.3g})" if b.get("h2_modeled") is not None else ""),
            "severity": "HIGH" if failed else ("MED" if rel_err > 0.25 else "LOW"),
            "score": round((1.5 if failed else 0.0) + min(rel_err, 3.0), 3),
            "note": "FAILED benchmark replay — examine model structure, data regularity, or geographic transferability." if failed else "Within reported benchmark interval.",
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
    train_wape_ov = _to_float(vcal_km.get("train_wape"))
    roll_wape_ov = _to_float(vcal_km.get("rolling_origin_wape"))
    if train_wape_ov is None:
        train_wape_ov = _pooled_split_wape(series_map, fit_summary, lambda sp: sp == "train")
    if roll_wape_ov is None:
        roll_wape_ov = _pooled_split_wape(series_map, fit_summary, lambda sp: sp.startswith("rolling"))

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
  .pill-gray { background:#f1f5f9; color:#475569; }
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
</style>
</head>
<body>
<header>
  <div>
    <h1>Calibration, Model Evolution &amp; Weighting Dashboard</h1>
    <div class="sub" id="header-sub">Loading...</div>
  </div>
  <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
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
const tip = document.getElementById("tooltip");
let currentTab = DATA.runs.length ? DATA.runs[0].job_id : "";
let currentSubView = "calib";
const dvUiByRun = {};
const fitUiByRun = {};
const openDetailsState = {};
function fmt(v,d=3){ return (v===null||v===undefined||Number.isNaN(v))?"—":Number(v).toFixed(d); }
function fmtPct(v){ return (v===null||v===undefined||Number.isNaN(v))?"—":(Number(v)*100).toFixed(1)+"%"; }
function fmtAge(sec){ if(sec===null||sec===undefined||Number.isNaN(sec)) return "—"; const s=Math.max(0,Math.round(Number(sec))); if(s<60) return s+"s"; const m=Math.floor(s/60), r=s%60; if(m<60) return m+"m "+r+"s"; const h=Math.floor(m/60); return h+"h "+(m%60)+"m"; }
function esc(s){ return String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;"); }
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
  DATA.runs.forEach(r=>{ const b=document.createElement("button"); b.className="run-tab"+(currentTab===r.job_id?" active":""); b.textContent=r.title; b.onclick=()=>{currentTab=r.job_id;render();}; box.appendChild(b); });
  if(DATA.runs.length>1){ const b=document.createElement("button"); b.className="run-tab"+(currentTab==="compare"?" active":""); b.textContent="Side-by-Side Comparison"; b.onclick=()=>{currentTab="compare";render();}; box.appendChild(b); }
}

function makeLineChartSVG(seriesList, opts){
  const W=opts.width||620, H=opts.height||250, pad={l:54,r:18,t:18,b:36}, iw=W-pad.l-pad.r, ih=H-pad.t-pad.b;
  let xs=[], ys=[];
  seriesList.forEach(s=>s.pts.forEach(p=>{ if(Number.isFinite(p.x)&&Number.isFinite(p.y)){xs.push(p.x);ys.push(p.y);} }));
  if(opts.yRefs) opts.yRefs.forEach(r=>ys.push(r.y));
  if(!xs.length||!ys.length) return `<div style="padding:24px;color:#64748b;font-size:13px;">No trajectory points logged yet.</div>`;
  let xmin=Math.min(...xs), xmax=Math.max(...xs); if(xmin===xmax){xmin-=1;xmax+=1;}
  let ymin=opts.ymin!==undefined?opts.ymin:Math.min(...ys), ymax=opts.ymax!==undefined?opts.ymax:Math.max(...ys);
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
  const ymax=Math.max(...vals,1)*1.12, sy=v=>pad.t+ih-(Math.min(v,ymax)/ymax)*ih, gw=iw/valid.length, bw=Math.min(22,Math.max(8,gw*0.34));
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

function makeMiniChartSVG(series){
  const pts=series?.points||[]; if(!pts.length) return "";
  const W=275,H=108,pad={l:32,r:8,t:8,b:20},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b,ys=[];
  pts.forEach(p=>{ if(p.obs!=null)ys.push(p.obs); if(p.stacked!=null)ys.push(p.stacked); if(p.ci_high!=null)ys.push(p.ci_high); });
  const ymax=Math.max(...ys,1e-6)*1.1, sx=i=>pad.l+(pts.length===1?iw/2:(i/(pts.length-1))*iw), sy=v=>pad.t+ih-(Math.max(0,v)/ymax)*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block"><line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t+ih}" stroke="#e2e8f0"/>`;
  svg+=`<text x="${pad.l-4}" y="${pad.t+9}" text-anchor="end" font-size="9" fill="#64748b">${ymax>=100?Math.round(ymax):ymax.toFixed(ymax<2?2:0)}</text><text x="${pad.l-4}" y="${pad.t+ih}" text-anchor="end" font-size="9" fill="#64748b">0</text>`;
  svg+=`<text x="${pad.l}" y="${H-4}" font-size="8.5" fill="#64748b">${esc(pts[0].period)}</text><text x="${W-pad.r}" y="${H-4}" text-anchor="end" font-size="8.5" fill="#64748b">${esc(pts[pts.length-1].period)}</text>`;
  const ci=pts.map((p,i)=>({i,lo:p.ci_low,hi:p.ci_high})).filter(r=>r.lo!=null&&r.hi!=null);
  if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${sx(r.i).toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.18)"/>`; }
  const st=pts.map((p,i)=>({i,v:p.stacked})).filter(r=>r.v!=null);
  if(st.length>=2) svg+=`<path d="${st.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.v).toFixed(1)}`).join(" ")}" fill="none" stroke="#2563eb" stroke-width="1.8"/>`;
  const ob=pts.map((p,i)=>({i,v:p.obs})).filter(r=>r.v!=null);
  if(ob.length>=2) svg+=`<path d="${ob.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.v).toFixed(1)}`).join(" ")}" fill="none" stroke="#0f172a" stroke-width="1.2"/>`;
  ob.forEach(r=>{ svg+=`<circle cx="${sx(r.i).toFixed(1)}" cy="${sy(r.v).toFixed(1)}" r="${ob.length>35?1.5:2.3}" fill="#0f172a"/>`; });
  return svg+`</svg>`;
}

function makeFitExplorerSVG(series, opts){
  const pts=series?.points||[]; if(!pts.length) return `<div style="padding:24px;color:#64748b">Select a stream to plot.</div>`;
  const W=940,H=300,pad={l:58,r:22,t:18,b:44},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b, ty=v=>opts.sqrtY?Math.sqrt(Math.max(0,v)):v, ys=[];
  pts.forEach(p=>{ if(opts.showObs&&p.obs!=null)ys.push(ty(p.obs)); if(opts.showStacked){if(p.stacked!=null)ys.push(ty(p.stacked));if(p.ci_low!=null)ys.push(ty(p.ci_low));if(p.ci_high!=null)ys.push(ty(p.ci_high));} if(opts.showH1&&p.h1!=null)ys.push(ty(p.h1)); if(opts.showH2&&p.h2!=null)ys.push(ty(p.h2)); });
  if(!ys.length) return `<div style="padding:24px;color:#64748b">No finite points.</div>`;
  const ymax=Math.max(...ys)*1.08||1, sx=i=>pad.l+(pts.length===1?iw/2:(i/(pts.length-1))*iw), sy=v=>pad.t+ih-(ty(v)/ymax)*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const v=(i/4)*ymax, rv=opts.sqrtY?v*v:v, yy=pad.t+ih-(i/4)*ih; svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${rv>=100?Math.round(rv):rv.toFixed(rv<1?2:1)}</text>`; }
  const step=Math.max(1,Math.ceil(pts.length/10));
  pts.forEach((p,i)=>{ if(i%step===0||i===pts.length-1) svg+=`<text x="${sx(i).toFixed(1)}" y="${H-14}" text-anchor="middle" font-size="10.5" fill="#64748b">${esc(p.period)}</text>`; });
  if(opts.showStacked){ const ci=pts.map((p,i)=>({i,lo:p.ci_low,hi:p.ci_high})).filter(r=>r.lo!=null&&r.hi!=null); if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${sx(r.i).toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.16)"/>`; } }
  const addL=(k,c,dash,w)=>{ const v=pts.map((p,i)=>({i,val:p[k]})).filter(r=>r.val!=null); if(v.length>=2) svg+=`<path d="${v.map((r,j)=>`${j===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.val).toFixed(1)}`).join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" ${dash?`stroke-dasharray="${dash}"`:""}/>`; };
  if(opts.showH1) addL("h1","#0d9488","5,3",1.9); if(opts.showH2) addL("h2","#ea580c","3,3",1.9); if(opts.showStacked) addL("stacked","#2563eb","",2.4); if(opts.showObs) addL("obs","#0f172a","",1.5);
  pts.forEach((p,i)=>{
    const lines=[{text:`Period ${p.period}`,bold:true}];
    if(p.obs!=null) lines.push({label:"Observed: ",text:fmt(p.obs,2),bold:true});
    if(p.stacked!=null) lines.push({label:"Stacked: ",color:"#93c5fd",bold:true,text:fmt(p.stacked,2)+(p.ci_low!=null&&p.ci_high!=null?` [${fmt(p.ci_low,1)}, ${fmt(p.ci_high,1)}]`:``)});
    if(p.h1!=null) lines.push({label:"H1: ",color:"#5eead4",text:fmt(p.h1,2)});
    if(p.h2!=null) lines.push({label:"H2: ",color:"#fdba74",text:fmt(p.h2,2)});
    const tid=addTip(lines);
    const yv=(opts.showObs&&p.obs!=null)?p.obs:p.stacked;
    if(yv!=null) svg+=`<circle cx="${sx(i).toFixed(1)}" cy="${sy(yv).toFixed(1)}" r="${pts.length>40?2.8:4.2}" fill="${opts.showObs&&p.obs!=null?'#0f172a':'#2563eb'}" stroke="#fff" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  });
  return svg+`</svg>`;
}

function renderWeightBar(obj, title){
  const e=Object.entries(obj||{}).filter(([,v])=>v!=null); if(!e.length) return "";
  const pal={H1:"#0d9488",H2:"#ea580c",H3:"#7c3aed"};
  return `<div style="margin-bottom:10px"><div style="font-size:12px;font-weight:600;color:#334155">${esc(title)}</div><div class="bar-stack">`+
    e.map(([k,v],i)=>{ const p=Math.max(0,Number(v)*100); return p<0.2?"":`<div class="bar-seg" style="width:${p.toFixed(1)}%;background:${pal[k]||COLORS[i%COLORS.length]}">${esc(k)} ${p.toFixed(1)}%</div>`; }).join("")+`</div></div>`;
}

function renderDataView(run){
  const inv = run.data_inventory || { files: [], claim_map: [], forensics_md: "" };
  const files = inv.files || [];
  const exts = ["ALL", ...new Set(files.map(f => f.ext.toUpperCase()))];
  const nCsv = files.filter(f => f.ext === "csv").length;
  const nPdf = files.filter(f => f.ext === "pdf").length;
  const nXml = files.filter(f => f.ext === "xml").length;
  const nLinked = files.filter(f => f.url).length;
  if (!dvUiByRun[run.job_id]) dvUiByRun[run.job_id] = { ext: "ALL", q: "", previewFile: "" };
  const dvState = dvUiByRun[run.job_id];
  if (!exts.includes(dvState.ext)) dvState.ext = "ALL";

  const pane = document.getElementById("subview-pane");
  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Total Gathered Files</div><div class="val">${files.length}</div><div class="meta">${nLinked} with direct clickable source URLs</div></div>
      <div class="kpi"><div class="lbl">Extracted CSV Tables</div><div class="val">${nCsv}</div><div class="meta">Structured tabular datasets in data_collected/</div></div>
      <div class="kpi"><div class="lbl">PDF &amp; Institutional Reports</div><div class="val">${nPdf}</div><div class="meta">Primary reports, bulletins &amp; economic docs</div></div>
      <div class="kpi"><div class="lbl">Scholarly XML Full-Text</div><div class="val">${nXml}</div><div class="meta">Open-access journal full-text &amp; tables</div></div>
    </div>
    <div class="card">
      <h2>Gathered &amp; Extracted Evidence Catalog (with Source Links)</h2>
      <p class="desc">Every file recorded in <code>data_collected/manifest.json</code> with its upstream source URL, extracted schema/row count, and provenance.${inv.sealed_redacted ? " <b>Holdout seal active:</b> CSV row previews and forensics notes are withheld until unlock." : " Click any CSV row to preview extracted sample rows."}</p>
      <div class="controls">
        <label>Type: <select id="dv-ext">${exts.map(e => `<option value="${esc(e)}" ${e===dvState.ext?'selected':''}>${esc(e)}</option>`).join("")}</select></label>
        <label>Search: <input class="search-inp" id="dv-q" value="${esc(dvState.q)}" placeholder="Filter by filename, source, column, or URL..." /></label>
        <span id="dv-count" style="color:#64748b;font-size:12px"></span>
      </div>
      <div id="dv-preview"></div>
      <div class="scroll-tbl" style="max-height:520px" id="dv-table"></div>
    </div>
    ${(inv.claim_map||[]).length ? `<div class="card">
      <h2>Claim-to-Data Evidence Mapping (<code>decision_contract.yaml</code>)</h2>
      <div class="scroll-tbl"><table>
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
      <details open><summary style="cursor:pointer;font-weight:600;font-size:13px;margin-bottom:8px">Toggle full forensics notes</summary>
      <pre class="forensics">${esc(inv.forensics_md)}</pre></details>
    </div>` : ""}
  `;

  function drawTable(){
    const ql = dvState.q.trim().toLowerCase();
    const flt = files.filter(f => {
      if (dvState.ext !== "ALL" && f.ext.toUpperCase() !== dvState.ext) return false;
      if (!ql) return true;
      return (f.filename + " " + f.source + " " + f.description + " " + f.url + " " + (f.cols||[]).join(" ")).toLowerCase().includes(ql);
    });
    document.getElementById("dv-count").textContent = `Showing ${flt.length} of ${files.length} files`;
    const pv = files.find(f => f.filename === dvState.previewFile);
    document.getElementById("dv-preview").innerHTML = (pv && (pv.preview_rows||[]).length) ? `<div class="note-box" style="margin:0 0 12px">
      <b>CSV Preview: <code>${esc(pv.filename)}</code></b> (${pv.n_rows} rows) — <a href="#" id="dv-close-pv" style="color:#1e40af">close</a>
      <div style="overflow-x:auto;margin-top:6px"><table style="background:#fff">
        <thead><tr>${(pv.cols||[]).slice(0,10).map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>
        <tbody>${pv.preview_rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>
    </div>` : "";
    const closeBtn = document.getElementById("dv-close-pv");
    if (closeBtn) closeBtn.onclick = e => { e.preventDefault(); dvState.previewFile = ""; drawTable(); };

    document.getElementById("dv-table").innerHTML = `<table>
      <thead><tr><th>File</th><th>Type</th><th class="num">Size / Rows</th><th>Source &amp; Link</th><th>Description &amp; Extracted Columns</th></tr></thead>
      <tbody>` + flt.map(f => `<tr class="${(f.preview_rows||[]).length ? 'clickable' : ''} ${f.filename===dvState.previewFile?'selected':''}" data-fn="${esc(f.filename)}">
        <td><b><code>${esc(f.filename)}</code></b><div style="font-size:10.5px;color:#64748b">sha256: ${esc(f.sha256 || "—")}${f.from_wayback ? ' · <span class="pill pill-warn">Wayback</span>' : ''}</div></td>
        <td><span class="pill ${f.ext==='csv'?'pill-ok':(f.ext==='pdf'?'pill-blue':'pill-gray')}">${esc(f.ext.toUpperCase())}</span></td>
        <td class="num">${f.size_kb != null ? f.size_kb + " KB" : "—"}${f.n_rows != null ? `<div style="font-size:11px;color:#0f172a"><b>${f.n_rows}</b> rows</div>` : ""}</td>
        <td style="max-width:260px"><div style="font-weight:600;font-size:12px">${esc(f.source || "—")}</div>${f.url ? `<a class="src-link" href="${esc(f.url)}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()">${esc(f.url)}</a>` : `<span style="font-size:11px;color:#94a3b8">No URL recorded</span>`}</td>
        <td><div style="font-size:11.5px;color:#334155">${esc(f.description || "—")}</div>${(f.cols||[]).length ? `<div style="margin-top:3px">${f.cols.slice(0,8).map(c => `<span class="col-chip">${esc(c)}</span>`).join("")}${f.cols.length > 8 ? `<span class="col-chip">+${f.cols.length - 8}</span>` : ""}</div>` : ""}</td>
      </tr>`).join("") + `</tbody></table>`;
    document.querySelectorAll("#dv-table tr[data-fn]").forEach(tr => {
      tr.onclick = () => {
        const fn = tr.getAttribute("data-fn");
        const hit = files.find(x => x.filename === fn);
        if (hit && (hit.preview_rows||[]).length) { dvState.previewFile = (dvState.previewFile === fn ? "" : fn); drawTable(); }
      };
    });
  }
  document.getElementById("dv-ext").onchange = e => { dvState.ext = e.target.value; drawTable(); };
  document.getElementById("dv-q").oninput = e => { dvState.q = e.target.value; drawTable(); };
  drawTable();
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

function renderRun(run){
  _TIPS = [];
  const ens=run.ensemble_stacking||{}, essOv=run.ess_summary?.overall, rhatOv=run.rhat_summary?.overall;
  const ensTxt=Object.entries(ens.weights||{}).map(([k,v])=>`${k} ${(Number(v)*100).toFixed(0)}%`).join(" / ")||"Pending";
  const dsum = run.debug?.summary || {};
  const nBlk = (dsum.n_hard_failures || 0) + (dsum.n_pivotal_miss || 0);
  const dbgBadge = nBlk > 0
    ? ` <span class="pill pill-bad">${dsum.n_hard_failures||0} hard${dsum.n_pivotal_miss ? ' · ' + dsum.n_pivotal_miss + ' miss' : ''}</span>`
    : (dsum.verifier_ok === true ? ' <span class="pill pill-ok">PASS</span>' : (run.vm_state === "running" ? ' <span class="pill pill-warn">LIVE</span>' : ''));
  document.getElementById("app").innerHTML=`
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Stage &amp; State</div><div class="val" style="font-size:15px">${esc(run.active_stage)}</div><div class="meta">${esc(run.vm_state)} · ${esc(run.last_sync_local)}</div></div>
      <div class="kpi"><div class="lbl">Elapsed &amp; Cost</div><div class="val">${run.elapsed_hours!=null?run.elapsed_hours+"h":"—"}</div><div class="meta">${run.vm_cost_usd!=null?`VM $${fmt(run.vm_cost_usd,2)} · `:""}LLM $${fmt(run.llm_cost_usd,2)}</div></div>
      <div class="kpi"><div class="lbl">Posterior ESS</div><div class="val">${fmt(essOv,1)} ${essOv!=null?(essOv>=200?'<span class="pill pill-ok">PASS</span>':'<span class="pill pill-warn">LOW</span>'):""}</div><div class="meta">H1: ${fmt(run.ess_summary?.H1,1)} · H2: ${fmt(run.ess_summary?.H2,1)}</div></div>
      <div class="kpi"><div class="lbl">Max R-hat &amp; Dim</div><div class="val">${fmt(rhatOv,4)}</div><div class="meta">${Object.entries(run.param_counts||{}).map(([k,v])=>esc(k)+":"+esc(v)+"D").join(" · ")||"—"}</div></div>
      <div class="kpi"><div class="lbl">Ensemble Split</div><div class="val" style="font-size:16px">${esc(ensTxt)}</div><div class="meta">${esc(ens.ensemble_mode)} · ${esc(ens.stacking_reliability)}</div></div>
      <div class="kpi"><div class="lbl">Holdout Seal</div><div class="val" style="font-size:16px">${esc(run.seal_status)} <span class="pill pill-blue">looks=${run.holdout_looks}</span></div><div class="meta">Holdout rows hidden while sealed</div></div>
    </div>
    <div class="subtabs">
      <button class="subtab ${currentSubView==='calib'?'active':''}" id="btn-sv-calib">Calibration, Models &amp; Weighting</button>
      <button class="subtab ${currentSubView==='data'?'active':''}" id="btn-sv-data">Data View (${run.manifest_file_count||0} Gathered &amp; Extracted Files)</button>
      <button class="subtab ${currentSubView==='debug'?'active':''}" id="btn-sv-debug">Live Debug &amp; Blockers${dbgBadge}</button>
    </div>
    <div id="subview-pane"></div>`;
  document.getElementById("btn-sv-calib").onclick = () => { currentSubView = "calib"; renderRun(run); };
  document.getElementById("btn-sv-data").onclick = () => { currentSubView = "data"; renderRun(run); };
  document.getElementById("btn-sv-debug").onclick = () => { currentSubView = "debug"; renderRun(run); };
  if (currentSubView === "data") { renderDataView(run); return; }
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
      <div class="svg-wrap" id="model-evol-chart"></div><div class="scroll-tbl" style="margin-top:12px" id="model-evol-table"></div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>4A. Collected vs. Fitted Data Audit <span class="pill pill-gray">${run.manifest_file_count||0} manifest files</span></h2><div id="data-audit-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>4B. External Benchmark Replay</h2><div class="scroll-tbl" id="benchmark-table"></div></div>
    </div>
    <div class="card">
      <h2>4C. Hardest-to-Fit Data &amp; Cross-Stream Tension Ranking <span class="pill pill-warn">Data Regularity &amp; Transferability</span></h2>
      <p class="desc">Ranks fitted streams and external benchmarks from highest discrepancy / failed replay to lowest to highlight potential data-reliability issues, model misspecification, or geographic-transferability tensions.</p>
      <div class="scroll-tbl" id="tension-table"></div>
    </div>
    <div class="card">
      <h2>5. All Fitted Data Streams — Multi-Panel Overview &amp; Interactive Explorer</h2>
      <div class="small-grid" id="small-multiples"></div>
      <div class="controls" id="fit-controls"></div>
      <div class="legend"><span class="legend-item"><span class="swatch" style="background:#0f172a"></span>Observed</span><span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Stacked + 95% CI</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>H1</span><span class="legend-item"><span class="swatch" style="background:#ea580c"></span>H2</span></div>
      <div class="svg-wrap" id="fit-chart"></div><div class="scroll-tbl" style="margin-top:12px" id="fit-table"></div>
    </div>`;

  const maxSec=Math.max(...run.stages.map(s=>s.seconds||0),60);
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
  document.getElementById("benchmark-table").innerHTML=(run.benchmarks||[]).length?`<table><thead><tr><th>Benchmark</th><th>Role</th><th class="num">Obs</th><th class="num">H1</th><th class="num">H2</th></tr></thead><tbody>`+run.benchmarks.map(b=>`<tr><td><b>${esc(b.label)}</b></td><td><span class="pill pill-gray">${esc(b.role)}</span></td><td class="num"><b>${fmt(b.observed,3)}</b></td><td class="num">${fmt(b.h1_modeled,3)} ${b.h1_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h1_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td><td class="num">${fmt(b.h2_modeled,3)} ${b.h2_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h2_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No benchmark replays logged.</div>`;
  document.getElementById("tension-table").innerHTML=(run.tensions||[]).length?`<table><thead><tr><th>Tension</th><th>Item</th><th>Provenance</th><th>Discrepancy</th><th>Diagnostic</th></tr></thead><tbody>`+run.tensions.map(t=>`<tr><td><span class="pill ${t.severity==='HIGH'?'pill-bad':(t.severity==='MED'?'pill-warn':'pill-ok')}">${esc(t.severity)}</span></td><td><b>${esc(t.item)}</b><div style="font-size:10.5px;color:#64748b">${esc(t.kind)}</div></td><td><span class="pill pill-blue">${esc(t.provenance)}</span></td><td><b>${esc(t.metric_str)}</b></td><td style="font-size:11.5px;color:#334155">${esc(t.note)}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No tension diagnostics computed yet.</div>`;

  const summary=run.fit_summary||[], splits=["ALL",...new Set(summary.map(r=>r.split))], metrics=["ALL",...new Set(summary.map(r=>r.metric))];
  const pref=[...summary.filter(r=>r.split.includes("native")),...summary.filter(r=>r.split==="train"),...summary.filter(r=>r.split.includes("holdout")),...summary.filter(r=>r.split.startsWith("rolling"))];
  const seenP=new Set(), gridOrder=pref.filter(r=>{if(seenP.has(r.id))return false;seenP.add(r.id);return true;});
  if (!fitUiByRun[run.job_id]) {
    fitUiByRun[run.job_id] = {split:"ALL",metric:"ALL",selectedId:gridOrder[0]?.id||summary[0]?.id||"",showObs:true,showStacked:true,showH1:true,showH2:true,sqrtY:false};
  }
  const ui = fitUiByRun[run.job_id];
  if (!splits.includes(ui.split)) ui.split = "ALL";
  if (!metrics.includes(ui.metric)) ui.metric = "ALL";
  if (!ui.selectedId || !summary.some(r=>r.id===ui.selectedId)) ui.selectedId = gridOrder[0]?.id||summary[0]?.id||"";
  function drawFit(){
    document.getElementById("small-multiples").innerHTML=gridOrder.slice(0,15).map(r=>`<div class="mini-card ${r.id===ui.selectedId?'selected':''}" data-mini="${esc(r.id)}"><div class="mini-hdr"><span>${esc(r.metric)} [${esc(r.stratum)}]</span><span class="mini-sub">${esc(r.split)} · n=${r.n_obs}</span></div>${makeMiniChartSVG(run.fit_series[r.id])}<div class="mini-sub" style="display:flex;justify-content:space-between"><span>WAPE: <b>${fmt(r.wape_stacked,2)}</b></span><span>95% CI: <b>${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}</b></span></div></div>`).join("");
    document.querySelectorAll("#small-multiples [data-mini]").forEach(el=>{el.onclick=()=>{ui.selectedId=el.getAttribute("data-mini");drawFit();};});
    const flt=summary.filter(r=>(ui.split==="ALL"||r.split===ui.split)&&(ui.metric==="ALL"||r.metric===ui.metric));
    if(flt.length&&!flt.some(r=>r.id===ui.selectedId)) ui.selectedId=flt[0].id;
    document.getElementById("fit-controls").innerHTML=`
      <label>Split: <select id="s-sp">${splits.map(s=>`<option value="${esc(s)}" ${s===ui.split?'selected':''}>${esc(s)}</option>`).join("")}</select></label>
      <label>Metric: <select id="s-me">${metrics.map(m=>`<option value="${esc(m)}" ${m===ui.metric?'selected':''}>${esc(m)}</option>`).join("")}</select></label>
      <label>Stream: <select id="s-st">${flt.map(r=>`<option value="${esc(r.id)}" ${r.id===ui.selectedId?'selected':''}>${esc(r.split)} · ${esc(r.metric)} [${esc(r.stratum)}] (n=${r.n_obs})</option>`).join("")}</select></label>
      <label><input type="checkbox" id="c-ob" ${ui.showObs?'checked':''}/> Obs</label>
      <label><input type="checkbox" id="c-st" ${ui.showStacked?'checked':''}/> Stacked+CI</label>
      <label><input type="checkbox" id="c-h1" ${ui.showH1?'checked':''}/> H1</label>
      <label><input type="checkbox" id="c-h2" ${ui.showH2?'checked':''}/> H2</label>
      <label><input type="checkbox" id="c-sq" ${ui.sqrtY?'checked':''}/> √Y</label>`;
    document.getElementById("s-sp").onchange=e=>{ui.split=e.target.value;drawFit();};
    document.getElementById("s-me").onchange=e=>{ui.metric=e.target.value;drawFit();};
    document.getElementById("s-st").onchange=e=>{ui.selectedId=e.target.value;drawFit();};
    document.getElementById("c-ob").onchange=e=>{ui.showObs=e.target.checked;drawFit();};
    document.getElementById("c-st").onchange=e=>{ui.showStacked=e.target.checked;drawFit();};
    document.getElementById("c-h1").onchange=e=>{ui.showH1=e.target.checked;drawFit();};
    document.getElementById("c-h2").onchange=e=>{ui.showH2=e.target.checked;drawFit();};
    document.getElementById("c-sq").onchange=e=>{ui.sqrtY=e.target.checked;drawFit();};
    document.getElementById("fit-chart").innerHTML=makeFitExplorerSVG(run.fit_series[ui.selectedId],ui);
    document.getElementById("fit-table").innerHTML=`<table><thead><tr><th>Split</th><th>Metric</th><th>Stratum</th><th class="num">n</th><th class="num">Obs Mean</th><th class="num">Stacked WAPE</th><th class="num">H1 WAPE</th><th class="num">H2 WAPE</th><th class="num">95% CI</th><th class="num">Bias</th></tr></thead><tbody>`+
      flt.map(r=>`<tr class="clickable ${r.id===ui.selectedId?'selected':''}" data-sid="${esc(r.id)}"><td><span class="pill pill-blue">${esc(r.split)}</span></td><td><b>${esc(r.metric)}</b></td><td>${esc(r.stratum)}</td><td class="num">${r.n_obs}</td><td class="num">${fmt(r.obs_mean,2)}</td><td class="num"><b>${fmt(r.wape_stacked,3)}</b></td><td class="num">${fmt(r.wape_h1,3)}</td><td class="num">${fmt(r.wape_h2,3)}</td><td class="num">${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}</td><td class="num">${fmt(r.bias,2)}</td></tr>`).join("")+`</tbody></table>`;
    document.querySelectorAll("#fit-table [data-sid]").forEach(tr=>{tr.onclick=()=>{ui.selectedId=tr.getAttribute("data-sid");drawFit();};});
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
      const tw = r.wape_summary?.train, rw = r.wape_summary?.rolling;
      return `<tr class="clickable" data-cmp-job="${esc(r.job_id)}">
        <td><b>${esc(r.title)}</b><div style="font-size:10.5px;color:#64748b">${esc(r.last_sync_local)}</div></td>
        <td><span class="pill ${stCls}">${esc(r.vm_state)}</span></td>
        <td><span class="pill pill-blue">${esc(r.active_stage)}</span></td>
        <td>${vBadge}${pivTag}</td>
        <td class="num"><b>${fmt(r.ess_summary?.H1,1)}</b> / ${fmt(r.ess_summary?.H2,1)}</td>
        <td class="num">${fmt(r.rhat_summary?.overall,4)}</td>
        <td class="num"><b>${fmt(tw,3)}</b> / ${fmt(rw,3)}</td>
        <td><b>${Object.entries(r.ensemble_stacking?.weights||{}).map(([k,v])=>`${esc(k)}: ${(Number(v)*100).toFixed(1)}%`).join(" / ")||"—"}</b></td>
        <td class="num">${r.elapsed_hours!=null?r.elapsed_hours+"h":"—"}<div style="font-size:10.5px;color:#64748b">${r.llm_cost_usd!=null?"$"+fmt(r.llm_cost_usd,2):"—"}</div></td>
      </tr>`;
    }).join("")+`</tbody></table></div></div>`;
  document.querySelectorAll("[data-cmp-job]").forEach(tr => {
    tr.onclick = () => { currentTab = tr.getAttribute("data-cmp-job"); render(); };
  });
}

function newestSyncAgeLabel(){
  const epochs = (DATA.runs || []).map(r => r.last_sync_epoch).filter(v => typeof v === "number" && Number.isFinite(v));
  if (!epochs.length) return "";
  const ageSec = Math.max(0, Date.now() / 1000 - Math.max(...epochs));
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
    compact = {
        "seal_status": payload.get("seal_status"),
        "holdout_looks": payload.get("holdout_looks"),
        "raw_workspace_pointers": [
            "output/calibration.json",
            "output/calibration_fit.csv",
            "data_collected/manifest.json",
            "data_collected/data_forensics.md",
            "decision_contract.yaml",
            "model/",
        ],
        "counts": {
            "manifest_files": payload.get("manifest_file_count"),
            "fitted_streams_total": len(payload.get("fit_summary") or []),
            "likelihood_streams_total": len(all_lik),
            "benchmarks_total": len(payload.get("benchmarks") or []),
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
    raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)
    if len(raw) > max_chars:
        compact["cross_stream_tensions_preview"] = compact["cross_stream_tensions_preview"][:5]
        compact["recent_amis_traces"] = compact["recent_amis_traces"][-3:]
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
                    "data_inventory": {"files": [], "claim_map": [], "forensics_md": "", "sealed_redacted": True},
                    "benchmarks": [], "tensions": [], "tensions_total": 0, "manifest_file_count": 0,
                    "fit_summary": [], "fit_series": {},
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
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for hk, hv in hdrs.items():
                self.send_header(hk, hv)
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(body)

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
        for k in list(doc.keys()):
            if _HOLDOUT_KEY_RE.search(str(k)) and str(k) != "holdout_looks":
                doc.pop(k, None)
        if isinstance(doc.get("verify_metrics"), dict):
            doc["verify_metrics"] = {k: v for k, v in doc["verify_metrics"].items() if not _HOLDOUT_KEY_RE.search(str(k))}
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
            doc["metrics"] = {k: v for k, v in doc["metrics"].items() if not _HOLDOUT_KEY_RE.search(str(k))}
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _filter_fit_csv_for_sealed_bundle(path: Path) -> bytes:
    """Copy a calibration_fit*.csv omitting holdout rows so sealed bundles never leak holdout observations."""
    import io

    buf = io.StringIO()
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames:
            return b""
        wr = csv.DictWriter(buf, fieldnames=rd.fieldnames)
        wr.writeheader()
        for row in rd:
            sp = str(row.get("split") or "").strip()
            low_sp = sp.lower()
            if not sp or _is_holdout_fit_split(sp) or not any(tok in low_sp for tok in _PREHOLDOUT_SPLITS):
                continue
            wr.writerow(row)
    return buf.getvalue().encode("utf-8")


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

    # Resolve run tuples: (sweep_label, job_id_label, app_path, log_path_or_None, job_path_or_None)
    run_specs: list[tuple[str, str, Path, Path | None, Path | None]] = []
    if sweep_dirs or sweeps_root is not None:
        pairs = discover_sweep_job_dirs(sweep_dirs=sweep_dirs, sweeps_root=sweeps_root, max_runs=max_runs)
        for sname, jd in pairs:
            app_p = jd / "out" / "app"
            raw_log_p = jd / "out" / "v3_logs"
            safe_log_p = raw_log_p if _is_confined_dir(jd, raw_log_p) else None
            run_specs.append((sname, jd.name, app_p, safe_log_p, jd))
    elif app_dir is not None:
        app_p = Path(app_dir)
        if not app_p.is_dir() or app_p.is_symlink():
            raise ValueError(f"app_dir does not exist or is a symlink: {app_p}")
        log_p = Path(log_dir) if log_dir is not None else None
        if log_p is not None and (not log_p.is_dir() or log_p.is_symlink()):
            log_p = None
        run_specs.append((_bundle_slug(title or app_p.parent.name or "local"), _bundle_slug(app_p.name), app_p, log_p, None))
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
            for idx, (sname, jid, app_p, log_p, jd) in enumerate(run_specs):
                seal_status, currently_sealed, holdout_looks, allow_holdout = _resolve_holdout_seal(app_p, log_p, None)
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

                def _copy_file_checked(src: Path, arc_rel: str) -> None:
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
                        _copy_file_checked(cap_p, "cap_projection.json")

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
                        _copy_file_checked(fp, f"out/app/{fn}")

                # 3. out/app/output/** (reports, briefs, CSVs, PNGs, JSONs; skip binary caches & post-unlock artifacts while sealed)
                out_dir = app_p / "output"
                if _is_confined_dir(app_p, out_dir):
                    for p in sorted(out_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(out_dir)
                        if any(part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(out_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if _is_secret_filename(nl):
                            skipped_counts["secret_name"] += 1
                            continue
                        if nl.endswith(_BUNDLE_SKIP_SUFS):
                            skipped_counts["binary_cache"] += 1
                            continue
                        if not allow_holdout:
                            if nl in ("verifier_report.json",):
                                skipped_counts["sealed_redacted"] += 1
                                continue
                            if nl == "claim_review.json":
                                cr_doc = _safe_json(p)
                                src_tag = str(cr_doc.get("source") or "").lower()
                                if src_tag and not src_tag.startswith(("pre_policy", "stage2a")):
                                    skipped_counts["sealed_redacted"] += 1
                                    continue
                            if nl.startswith("calibration_fit") and nl.endswith(".csv"):
                                _write_bytes(f"out/app/output/{rel.as_posix()}", _filter_fit_csv_for_sealed_bundle(p))
                                continue
                        _copy_file_checked(p, f"out/app/output/{rel.as_posix()}")

                # 4. out/app/model/**/*.py (source code only; skip binary caches, scratch backups & compiled artifacts)
                model_dir = app_p / "model"
                if _is_confined_dir(app_p, model_dir):
                    for p in sorted(model_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(model_dir)
                        if any(part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(model_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if _is_secret_filename(nl):
                            skipped_counts["secret_name"] += 1
                            continue
                        if nl.endswith(_BUNDLE_SKIP_SUFS) or ("_cache" in rel.parts[:-1] and not nl.endswith(".py")):
                            skipped_counts["binary_cache"] += 1
                            continue
                        if nl.endswith((".py", ".yaml", ".yml", ".json", ".md", ".txt")):
                            _copy_file_checked(p, f"out/app/model/{rel.as_posix()}")
                        else:
                            skipped_counts["non_code_model_file"] += 1

                # 5. out/app/data_collected/** (manifest + tabular/text by default; PDFs/XMLs when include_media=True)
                data_dir = app_p / "data_collected"
                if _is_confined_dir(app_p, data_dir):
                    for p in sorted(data_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(data_dir)
                        if any(part.startswith(".") or part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(data_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if p.name.startswith(".") or _is_secret_filename(nl):
                            skipped_counts["secret_name"] += 1
                            continue
                        if not allow_holdout and nl == "data_forensics.md":
                            skipped_counts["sealed_redacted"] += 1
                            continue
                        if (not include_media) and p.suffix.lower() not in _BUNDLE_DATA_TEXT_SUFS:
                            skipped_counts["raw_media_omitted"] += 1
                            continue
                        _copy_file_checked(p, f"out/app/data_collected/{rel.as_posix()}")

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
