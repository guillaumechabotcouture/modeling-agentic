"""Zone-B pluggable Open-Science inner research harness for Option II+ v5 builders.

Wraps the v5 builder callback (`--v5-builder-harness plain|research_loop|sprint`) to eliminate
contract-compliance plumbing tax, generate a fast deterministic data dossier over visible
pre-origin files, assign complementary modeling lenses across parallel branches, and guide
competing-hypothesis OOS bake-offs (`v3.lib.bakeoff`).

Strict architectural invariants:
- Layer 1 / Zone B: imports ONLY stdlib, numpy, pandas, yaml, and Layer-0/1 `v3` modules.
- Zero domain literals and zero hardcoded numeric gate thresholds.
- Never follows symlinks escaping `work_dir` and never accesses sealed holdout/vault paths.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import tempfile
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from v3.lib.quickstart import render_quickstart
from v3.schema import SchemaError

HARNESS_MODES: tuple[str, ...] = (
    "plain",
    "research_loop",
    "sprint",
)


class ReadOnlyMutationError(SchemaError):
    """Raised when a read-only critic or auxiliary agent mutates workspace files."""


__all__ = [
    "HARNESS_MODES",
    "ReadOnlyMutationError",
    "add_v5_cli_args",
    "advisory_log_root",
    "branch_env",
    "branch_lens_guidance",
    "build_harness_addendum",
    "check_v5_unsupported_flags",
    "extract_critic_closure_json",
    "extract_critic_findings_json",
    "generate_data_dossier",
    "provider_family",
    "resolve_v5_dirs",
    "resolve_v5_workflow_tuning",
    "safe_log_slug",
    "wrap_builder_fn",
    "write_quickstart_card",
]

_PROVIDER_FAMILIES = {
    "claude": "anthropic", "anthropic": "anthropic",
    "codex": "openai", "openai": "openai", "openai_api": "openai",
    "gemini": "google", "google": "google",
}

_V5_CLI_FLAGS: tuple[tuple[str, Any, Any, str], ...] = (
    ("--pipeline", ["v4", "v5"], "v4", "Execution pipeline: v4 (default) or Option II+ v5"),
    ("--v5-parallel-branches", int, 1, "Concurrent Stage-2a branches in --pipeline v5 (1..3)"),
    ("--v5-spec", Path, None, "YAML/JSON evaluation spec for --pipeline v5 (omit for Stage-1)"),
    ("--v5-vault-dir", Path, None, "Isolated holdout vault directory for --pipeline v5"),
    ("--v5-branch-deadline", float, None, "Hard Stage-2a branch deadline in seconds"),
    ("--v5-post-unlock-grace", float, None, "Grace window (s) for siblings after first unlock"),
    ("--v5-max-critic-repairs", int, None, "Bounded pre-holdout critic repair rounds"),
    ("--v5-critic-repair-deadline", float, None, "Hard critic-repair deadline in seconds"),
    ("--v5-dmb-export", "store_true", False, "Export DMB verifier outputs after V5Workflow"),
    ("--v5-builder-harness", ["plain", "research_loop", "sprint"], "plain", "Zone-B builder harness"),
    ("--v5-max-sprints", int, 4, "Maximum exploration sprints per branch under --v5-builder-harness sprint"),
    ("--v5-sprint-budget-usd", float, None, "Cumulative USD cap across sprints per branch"),
    ("--v5-sprint-evaluator", ["none", "llm"], "none", "Sprint evaluator mode: none (deterministic) or llm"),
)


def provider_family(cli_name: str) -> str:
    """Map CLI adapter name to canonical model family for cross-family review enforcement."""
    key = str(cli_name or "").strip().lower()
    if not key:
        raise ValueError("Provider CLI name must be non-empty")
    return _PROVIDER_FAMILIES.get(key, key)


def branch_env(tmp_root: Path, name: str, parallel_branches: int = 1) -> dict[str, str]:
    """Build isolated temp/threading environment variables for one v5 builder/publisher subprocess."""
    sub = tmp_root / name
    sub.mkdir(parents=True, exist_ok=True)
    raw = os.environ.get("V5_BRANCH_OMP_THREADS", "").strip()
    omp = raw if (raw.isdigit() and int(raw) > 0) else str(max(2, (os.cpu_count() or 2) // max(1, int(parallel_branches))))
    return {
        **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(sub)),
        "OMP_NUM_THREADS": omp,
        **dict.fromkeys(("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "2"),
    }


def add_v5_cli_args(ap: argparse.ArgumentParser) -> None:
    """Register opt-in Option II+ v5 flags on the main CLI ArgumentParser."""
    for flag, spec, default, help_s in _V5_CLI_FLAGS:
        k = "action" if spec == "store_true" else ("choices" if isinstance(spec, list) else "type")
        ap.add_argument(flag, **{k: spec, "default": default, "help": help_s})


def check_v5_unsupported_flags(args: Any, ap: argparse.ArgumentParser) -> None:
    """Reject legacy v4-only CLI flags when running under --pipeline v5."""
    bad = [
        f"--{name.replace('_', '-')}"
        for name in ("stop_after", "resume_from", "pre_access_holdout_seal", "intervention_contract", "disable_holdout_seal")
        if getattr(args, name, None)
    ]
    if bad:
        ap.error(f"--pipeline v5 does not support legacy v4 flag(s): {', '.join(bad)}")


def resolve_v5_dirs(args: Any) -> tuple[Path, Path, Path, Path]:
    """Resolve (app_dir, log_dir, state_dir, vault_dir) from parsed v5 CLI args."""
    def _res(raw: Any, fallback: Path) -> Path:
        return Path(raw).expanduser().resolve() if raw else fallback

    app_dir = Path(args.app_dir).expanduser().resolve()
    return (
        app_dir,
        _res(args.log_dir, app_dir / "v3_logs"),
        _res(args.state_dir, app_dir.with_name(f"{app_dir.name}_v5_state")),
        _res(args.v5_vault_dir, app_dir.with_name(f"{app_dir.name}_v5_vault")),
    )


def resolve_v5_workflow_tuning(args: Any, spec: Any) -> dict[str, Any]:
    """Resolve V5WorkflowConfig repair/deadline knobs cleanly, preventing v4 default leaks."""
    def _opt(attr: str, fallback: Any) -> Any:
        val = getattr(args, attr, None)
        return fallback if val is None else val

    harness = str(getattr(args, "v5_builder_harness", "plain") or "plain").strip().lower()
    raw_cal = getattr(args, "max_cal_repairs", None)
    if harness == "sprint":
        # Sprint Coordinator owns Stage-2a explore/pivot loops; keep outer repair rounds at 0
        # and default critic repair rounds to 2 so fixable model/analysis findings get closed.
        max_rep = 0
        default_cr = 2 if getattr(spec, "max_critic_repair_rounds", None) is None else spec.max_critic_repair_rounds
    else:
        # Guard against v3/cli.py's v4 default (--max-cal-repairs=4) leaking silently into v5
        max_rep = 2 if raw_cal is None else int(raw_cal)
        default_cr = 1 if getattr(spec, "max_critic_repair_rounds", None) is None else spec.max_critic_repair_rounds
    return {
        "max_repair_rounds": max_rep,
        "max_critic_repair_rounds": int(_opt("v5_max_critic_repairs", default_cr)),
        "branch_deadline_s": _opt("v5_branch_deadline", getattr(spec, "branch_deadline_s", None)),
        "post_unlock_grace_s": _opt("v5_post_unlock_grace", getattr(spec, "post_unlock_grace_s", None)),
        "critic_repair_deadline_s": _opt("v5_critic_repair_deadline", getattr(spec, "critic_repair_deadline_s", None)),
    }

_FULL_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(\[.*\])\s*```\s*$", re.S | re.I)
_FULL_OBJ_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(\{.*\})\s*```\s*$", re.S | re.I)


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SchemaError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_json_const(tok: str) -> Any:
    raise SchemaError(f"Non-standard JSON constant forbidden: {tok!r}")


def _parse_finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise SchemaError(f"Non-finite JSON float forbidden: {raw!r}")
    return val


def _parse_strict_json(text: str, fence_re: re.Pattern[str], brackets: tuple[str, str], exp_t: type, label: str) -> Any:
    raw = str(text or "").strip()
    if not raw:
        raise SchemaError(f"{label} returned empty output; explicit JSON required")
    m = fence_re.match(raw)
    cand = m.group(1).strip() if m else raw
    if not (cand.startswith(brackets[0]) and cand.endswith(brackets[1])):
        raise SchemaError(f"{label} output must be ONLY valid JSON (no surrounding prose)")
    try:
        parsed = json.loads(
            cand, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_json_const, parse_float=_parse_finite_float
        )
    except SchemaError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise SchemaError(f"{label} JSON parse error: {exc}") from exc
    if not isinstance(parsed, exp_t):
        raise SchemaError(f"{label} output must be a {exp_t.__name__}, got {type(parsed).__name__}")
    return parsed


def extract_critic_findings_json(text: str) -> list[dict[str, Any]]:
    """Strictly parse a bare or full-response fenced JSON array of ReviewFinding dicts (fail-closed)."""
    parsed = _parse_strict_json(text, _FULL_FENCE_RE, ("[", "]"), list, "Critic")
    if any(not isinstance(item, dict) for item in parsed):
        raise SchemaError("Every critic_findings item must be a JSON object")
    return parsed


def extract_critic_closure_json(text: str) -> dict[str, Any]:
    """Strictly parse a bare or fenced JSON object `{"closures": [...], "new_findings": [...]}`."""
    parsed = _parse_strict_json(text, _FULL_OBJ_FENCE_RE, ("{", "}"), dict, "Critic closure")
    if set(parsed) != {"closures", "new_findings"}:
        raise SchemaError(f"Critic closure keys must be exact {{'closures', 'new_findings'}}, got {sorted(parsed)}")
    if any(not isinstance(parsed[k], list) or any(not isinstance(i, dict) for i in parsed[k]) for k in parsed):
        raise SchemaError("Critic closure values must be JSON arrays of objects")
    return parsed

_TIME_COL_RE = re.compile(
    r"^(?:t|time|date|period|year|yr|week|wk|month|mo|day|quarter|qtr|iso_week|epi_week)$|"
    r"(?:^|_)(?:year|yr|date|period|week|wk|month|quarter|qtr|iso_week|epi_week)$",
    re.I,
)
_CSV_EXTS = frozenset({".csv", ".tsv"})
_STRUCT_EXTS = frozenset({".json", ".yaml", ".yml"})
_SKIP_DIRS = frozenset({"__pycache__", ".git", ".ipynb_checkpoints"})


def safe_log_slug(raw: str, max_len: int = 36) -> str:
    """Return a bounded, collision-resistant filename slug (keeps 16 hex chars for sha256 digests)."""
    text = str(raw or "").strip()
    if text.startswith("sha256:"):
        hex_part = re.sub(r"[^A-Za-z0-9_.-]+", "_", text[7:23]).strip("_") or "digest"
        return f"sha256_{hex_part}"
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "run"
    if len(clean) <= max_len and clean == text:
        return clean
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{clean[:max_len]}_{h}"


def advisory_log_root(log_dir: Path, state_dir: Path, work_dir: Path) -> Path:
    """Place read-only advisory logs outside `work_dir` when `log_dir` lies inside `work_dir`."""
    try:
        if Path(log_dir).resolve().is_relative_to(Path(work_dir).resolve()):
            return Path(state_dir) / "advisory_logs"
    except OSError:
        pass
    return Path(log_dir)


def _is_repair_tag(tag: str) -> bool:
    t = str(tag or "").strip().lower()
    return ":repair_" in t or t.startswith("critic_repair") or ":critic_repair" in t


def _branch_index(tag: str) -> int | None:
    m = re.match(r"^branch_(\d+)\b", str(tag or "").strip().lower())
    return int(m.group(1)) if m else None


def _safe_inside_dir(root: Path, rel_or_abs: str | Path, *, label: str) -> Path:
    """Resolve `rel_or_abs` strictly inside `root`, rejecting symlinks below `root` and escapes.

    Handles both relative `work_dir` paths and OS-level root symlinks (e.g. macOS `/var -> /private/var`)
    without false positives while checking every path component strictly beneath `root.resolve()`.
    """
    root_res = Path(root).resolve()
    p = Path(rel_or_abs)
    if not p.is_absolute():
        rel_parts = p.parts
        if any(part == ".." for part in rel_parts):
            raise ValueError(f"{label} escapes work_dir: {rel_or_abs}")
        cur = root_res
        for part in rel_parts:
            if part in ("", "."):
                continue
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"{label} refuses symlink path: {cur}")
        resolved = cur.resolve()
        if not resolved.is_relative_to(root_res):
            raise ValueError(f"{label} escapes work_dir: {rel_or_abs}")
        return resolved

    # Absolute path: align root prefix (handles /var -> /private/var) then check every child component
    root_abs = Path(os.path.abspath(str(root)))
    p_norm = Path(os.path.normpath(str(p)))
    rel: Path | None = None
    for base in (root_res, root_abs):
        try:
            rel = p_norm.relative_to(base)
            break
        except ValueError:
            continue
    if rel is None:
        resolved = p.resolve()
        if not resolved.is_relative_to(root_res):
            raise ValueError(f"{label} escapes work_dir: {rel_or_abs}")
        rel = resolved.relative_to(root_res)
    cur = root_res
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"{label} refuses symlink path: {cur}")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_res):
        raise ValueError(f"{label} escapes work_dir: {rel_or_abs}")
    return resolved


def _write_text_atomic_safe(root: Path, target: str | Path, text: str, *, label: str) -> Path:
    safe_target = _safe_inside_dir(root, target, label=label)
    safe_target.parent.mkdir(parents=True, exist_ok=True)
    _safe_inside_dir(root, safe_target.parent, label=f"{label}_dir")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_target.name}.", suffix=".tmp", dir=str(safe_target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, safe_target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return safe_target


def _human_size(n_bytes: int) -> str:
    val = float(max(0, int(n_bytes)))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.0f}{unit}" if unit == "B" else f"{val:.1f}{unit}"
        val /= 1024.0
    return f"{val:.1f}GB"


def _fmt_num(x: float) -> str:
    if not math.isfinite(x):
        return str(x)
    ax = abs(x)
    if ax == 0.0:
        return "0"
    if ax >= 1e6 or ax < 1e-3:
        return f"{x:.3g}"
    if abs(x - round(x)) < 1e-9 and ax < 1e6:
        return str(int(round(x)))
    return f"{x:.4g}"


def _resolve_visible_data_roots(root_res: Path, data_roots: Sequence[str] | None) -> tuple[str, ...]:
    """Select host-approved visible data roots without mixing legacy `data/` into Stage-1 `data_collected/`."""
    if data_roots is not None:
        return tuple(str(r).strip().strip("/") for r in data_roots if str(r).strip())
    dc = root_res / "data_collected"
    if dc.exists() and not dc.is_symlink() and dc.is_dir():
        return ("data_collected",)
    legacy = root_res / "data"
    if legacy.exists() and not legacy.is_symlink() and legacy.is_dir():
        return ("data",)
    return ("data_collected",)


def _collect_visible_data_files(
    work_dir: Path,
    *,
    max_files: int,
    data_roots: Sequence[str] | None = None,
) -> tuple[list[Path], int, tuple[str, ...]]:
    root_res = work_dir.resolve()
    roots = _resolve_visible_data_roots(root_res, data_roots)
    found: list[Path] = []
    total_seen = 0
    for sub_name in roots:
        try:
            sub = _safe_inside_dir(root_res, sub_name, label="data_root")
        except ValueError:
            continue
        if not sub.exists() or sub.is_symlink() or not sub.is_dir():
            continue
        for cur_root, dirs, names in os.walk(sub, followlinks=False):
            cur_p = Path(cur_root)
            dirs[:] = [
                d for d in sorted(dirs)
                if d not in _SKIP_DIRS and not d.startswith(".") and not (cur_p / d).is_symlink()
            ]
            for name in sorted(names):
                if name.startswith("."):
                    continue
                fp = cur_p / name
                if fp.is_symlink():
                    continue
                try:
                    res_fp = fp.resolve()
                    if not res_fp.is_relative_to(root_res) or not res_fp.is_file():
                        continue
                except OSError:
                    continue
                total_seen += 1
                if len(found) < max_files:
                    found.append(res_fp)
    return found, total_seen, roots


def _profile_csv_file(
    path: Path,
    rel_posix: str,
    *,
    max_csv_bytes: int = 25 * 1024 * 1024,
    sample_rows: int = 5000,
) -> list[str]:
    size_b = path.stat().st_size
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    truncated = size_b > max_csv_bytes
    try:
        df = pd.read_csv(
            path,
            sep=sep,
            nrows=sample_rows if truncated else None,
            low_memory=False,
        )
    except Exception as exc:
        return [f"- `{rel_posix}` ({_human_size(size_b)}): [read error: {type(exc).__name__}: {str(exc)[:100]}]"]

    n_rows, n_cols = int(len(df)), int(len(df.columns))
    row_lbl = f">={n_rows} rows (sampled)" if truncated else f"{n_rows} rows"
    col_names = [str(c) for c in df.columns]
    cols_disp = ", ".join(f"`{c}`" for c in col_names[:16])
    if len(col_names) > 16:
        cols_disp += f", ... (+{len(col_names) - 16} more)"
    lines = [f"- `{rel_posix}` ({row_lbl}, {n_cols} cols, {_human_size(size_b)}): {cols_disp}"]
    if n_rows == 0 or n_cols == 0:
        return lines

    time_spans: list[str] = []
    for c in df.columns:
        cs = str(c)
        if not _TIME_COL_RE.search(cs):
            continue
        ser = df[c].dropna()
        if ser.empty:
            continue
        try:
            lo, hi = ser.min(), ser.max()
            time_spans.append(f"{cs}=[{lo} .. {hi}]")
        except Exception:
            vals = sorted(str(v) for v in ser.unique())
            if vals:
                time_spans.append(f"{cs}=[{vals[0]} .. {vals[-1]}]")
        if len(time_spans) >= 3:
            break
    if time_spans:
        lines.append(f"  - Time span: {'; '.join(time_spans)}")

    cat_bits: list[str] = []
    for c in df.columns:
        ser = df[c]
        if pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser):
            continue
        uniq = ser.dropna().unique()
        nu = int(len(uniq))
        if 1 <= nu <= 12:
            vals = [str(v)[:36] for v in uniq[:10]]
            suffix = ", ..." if nu > 10 else ""
            cat_bits.append(f"{c}({nu}): [{', '.join(vals)}{suffix}]")
        if len(cat_bits) >= 4:
            break
    if cat_bits:
        lines.append(f"  - Strata/categories: {'; '.join(cat_bits)}")

    num_bits: list[str] = []
    for c in df.columns:
        cs = str(c)
        ser = df[c]
        if _TIME_COL_RE.search(cs) or not pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser):
            continue
        arr = pd.to_numeric(ser, errors="coerce").to_numpy(dtype=float)
        fin = arr[np.isfinite(arr)]
        miss_pct = 100.0 * float(arr.size - fin.size) / float(max(1, arr.size))
        if fin.size == 0:
            num_bits.append(f"{cs}(all NaN)")
        else:
            zero_pct = 100.0 * float(np.sum(fin == 0.0)) / float(fin.size)
            lo, med, hi = float(np.min(fin)), float(np.median(fin)), float(np.max(fin))
            extra = []
            if miss_pct >= 1.0:
                extra.append(f"miss={miss_pct:.0f}%")
            if zero_pct >= 5.0:
                extra.append(f"zero={zero_pct:.0f}%")
            ex_s = f", {', '.join(extra)}" if extra else ""
            num_bits.append(f"{cs}=[{_fmt_num(lo)}, med={_fmt_num(med)}, {_fmt_num(hi)}{ex_s}]")
        if len(num_bits) >= 6:
            break
    if num_bits:
        lines.append(f"  - Numeric: {'; '.join(num_bits)}")
    return lines


def _profile_structured_file(path: Path, rel_posix: str, *, max_bytes: int = 512 * 1024) -> str:
    size_b = path.stat().st_size
    if size_b > max_bytes:
        return f"- `{rel_posix}` ({_human_size(size_b)}, >{_human_size(max_bytes)} — inspect selectively)"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        obj = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except Exception as exc:
        return f"- `{rel_posix}` ({_human_size(size_b)}): [parse error: {type(exc).__name__}]"
    if isinstance(obj, dict):
        keys = [str(k) for k in list(obj.keys())[:12]]
        more = f", +{len(obj) - 12} more" if len(obj) > 12 else ""
        return f"- `{rel_posix}` ({_human_size(size_b)}, dict keys={len(obj)}): {', '.join(keys)}{more}"
    if isinstance(obj, list):
        return f"- `{rel_posix}` ({_human_size(size_b)}, list len={len(obj)})"
    return f"- `{rel_posix}` ({_human_size(size_b)}, {type(obj).__name__})"


def _is_driver_rel(rel_posix: str) -> bool:
    parts = [p.lower() for p in Path(rel_posix).parts]
    return "drivers" in parts


def generate_data_dossier(
    work_dir: str | Path,
    *,
    out_path: str | Path | None = None,
    max_files: int = 300,
    max_csv_profile: int = 40,
    data_roots: Sequence[str] | None = None,
) -> str:
    """Scan host-approved visible data directories inside `work_dir` and write a compact Markdown inventory."""
    root_res = Path(work_dir).resolve()
    files, total_seen, scanned_roots = _collect_visible_data_files(
        root_res, max_files=max_files, data_roots=data_roots
    )
    ext_counts = Counter(p.suffix.lower() or "(no ext)" for p in files)
    roots_disp = ", ".join(f"`{r}/`" for r in scanned_roots)

    lines: list[str] = [
        "# Visible Staged Data & Literature Dossier (Auto-Generated)",
        "",
        f"- Scanned root(s): {roots_disp} inside `{root_res.name}` (excludes sealed holdout/vault and unapproved legacy dirs).",
        f"- Visible files indexed: **{len(files)}**"
        + (f" (of {total_seen} total; capped at {max_files})" if total_seen > len(files) else ""),
    ]
    if ext_counts:
        summary = ", ".join(f"`{ext}`: {cnt}" for ext, cnt in ext_counts.most_common())
        lines.append(f"- File types: {summary}")
    lines.append("")

    if not files:
        lines.append(f"_No visible files found under {roots_disp}._")
        text = "\n".join(lines).rstrip() + "\n"
        if out_path is not None:
            _write_text_atomic_safe(root_res, out_path, text, label="data_dossier")
        return text

    csv_files = [p for p in files if p.suffix.lower() in _CSV_EXTS]
    obs_csvs = [p for p in csv_files if not _is_driver_rel(p.relative_to(root_res).as_posix())]
    drv_csvs = [p for p in csv_files if _is_driver_rel(p.relative_to(root_res).as_posix())]
    struct_files = [p for p in files if p.suffix.lower() in _STRUCT_EXTS]
    other_files = [p for p in files if p.suffix.lower() not in _CSV_EXTS and p.suffix.lower() not in _STRUCT_EXTS]

    budget_left = max(0, int(max_csv_profile))
    for sec_title, group in (
        ("Primary & Staged Tabular Files (Pre-Origin Observations / Reference Tables)", obs_csvs),
        ("Exogenous Driver / Covariate Tables (`drivers/` — check `driver_mode` & `origin` gating)", drv_csvs),
    ):
        if not group:
            continue
        lines.append(f"## {sec_title} ({len(group)})")
        profiled = group[:budget_left]
        budget_left = max(0, budget_left - len(profiled))
        for fp in profiled:
            rel = fp.relative_to(root_res).as_posix()
            lines.extend(_profile_csv_file(fp, rel))
        if len(group) > len(profiled):
            lines.append(f"- _... {len(group) - len(profiled)} additional CSV/TSV files omitted from full profile:_")
            for fp in group[len(profiled):]:
                rel = fp.relative_to(root_res).as_posix()
                lines.append(f"  - `{rel}` ({_human_size(fp.stat().st_size)})")
        lines.append("")

    if struct_files:
        lines.append(f"## Structured Metadata / Config Files ({len(struct_files)})")
        for fp in struct_files[:40]:
            rel = fp.relative_to(root_res).as_posix()
            lines.append(_profile_structured_file(fp, rel))
        if len(struct_files) > 40:
            lines.append(f"- _... {len(struct_files) - 40} additional JSON/YAML files._")
        lines.append("")

    if other_files:
        lines.append(f"## Documents, Spreadsheets & Other Evidence ({len(other_files)})")
        for fp in other_files[:120]:
            rel = fp.relative_to(root_res).as_posix()
            lines.append(f"- `{rel}` ({_human_size(fp.stat().st_size)})")
        if len(other_files) > 120:
            lines.append(f"- _... {len(other_files) - 120} additional non-CSV files._")
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    if out_path is not None:
        _write_text_atomic_safe(root_res, out_path, text, label="data_dossier")
    return text


def write_quickstart_card(work_dir: str | Path, *, rel_path: str = "scratch/v5_quickstart.md") -> Path:
    """Write the live v5.2a quickstart contract & Zone-B sampler card into `work_dir/scratch/`."""
    root_res = Path(work_dir).resolve()
    card = render_quickstart()
    return _write_text_atomic_safe(root_res, rel_path, card, label="quickstart_card")


def branch_lens_guidance(tag: str, parallel_branches: int) -> str:
    """Return domain-free complementary scientific modeling lens guidance for a branch."""
    idx = _branch_index(tag)
    if int(parallel_branches) <= 1 or idx is None:
        return (
            "Modeling lens (balanced competing-hypothesis design): compare a parsimonious, "
            "tightly identifiable baseline mechanism against a richer stratified or endogenous-feedback "
            "mechanism on strictly pre-origin rolling OOS data before committing to final calibration."
        )
    if idx == 0:
        return (
            "Branch 0 lens (Parsimonious & State-Space Precision): prioritize minimal identifiable "
            "parameterization, sharp well-calibrated predictive intervals, and rapid rock-solid MCMC "
            "convergence. When counts are low, intermittent, or stochastically noisy, test a filtered "
            "state-space likelihood (`v3.lib.calib_ssm.bootstrap_particle_filter` / `make_pf_loglik_batch`) "
            "against a deterministic baseline rather than absorbing structural error into extreme overdispersion."
        )
    if idx == 1:
        return (
            "Branch 1 lens (Stratified, Multi-Stream & Endogenous-Feedback Structure): prioritize "
            "exploiting finer staged strata (spatial, age, or corridor), secondary surveillance streams "
            "with their true denominators, dated pre-origin operational or policy shifts, and endogenous "
            "behavioral or programmatic feedback (where response effort or contact intensity reacts to "
            "observed incidence or outbreaks)."
        )
    return (
        f"Branch {idx} lens (Multi-Hypothesis Structural Ensemble / Stacking): construct 2-3 genuinely "
        "distinct mechanistic hypotheses that capture complementary regimes or strata, evaluate each on "
        "strictly pre-origin rolling OOS data, and combine non-dominated hypotheses via "
        "`v3.lib.bakeoff.stacking_weights(...)` inside a multi-hypothesis `ManifestV2`."
    )


def build_harness_addendum(
    harness: str,
    *,
    tag: str,
    parallel_branches: int = 1,
    dossier_rel: str | None = None,
    quickstart_rel: str = "scratch/v5_quickstart.md",
    advisory_rel: str | None = None,
    phase: str = "full",
) -> str:
    """Compose the Zone-B scientific harness addendum appended to the base v5 prompt."""
    if harness not in HARNESS_MODES:
        raise ValueError(f"Unknown v5 builder harness {harness!r}; expected one of {HARNESS_MODES}")
    if harness == "plain":
        return ""

    if _is_repair_tag(tag):
        lines = [
            "## Zone-B Repair & Self-Audit Contract",
            f"- Contract & fast-sampler reference card: `{quickstart_rel}` (read before grepping `v3/`).",
        ]
        if dossier_rel:
            lines.append(f"- Auto-generated data inventory: `{dossier_rel}`.")
        lines.extend([
            "- Before finishing, run `v3.lib.quickstart.self_audit_model(...)` (checks `ProbeOverrides` "
            "billing invariance under `effect_scale=0`, finite monotonicity at `lever_scale=0.5`, and "
            "pre-policy history) plus `python -m v3.host_runner preflight <app_dir> --smoke --probes ...`.",
            "- If a repair changes only accounting, lever post-processing, or decision horizon without "
            "altering the calibrated likelihood or parameter definitions, verify whether existing converged "
            "posteriors remain valid before spending compute re-running unchanged full MCMC.",
        ])
        return "\n".join(lines)

    lens = branch_lens_guidance(tag, parallel_branches)
    dossier_line = f"- Read `{dossier_rel}` and `{quickstart_rel}` FIRST (avoid grepping `v3/` internals)."
    if not dossier_rel:
        dossier_line = f"- Read `{quickstart_rel}` FIRST (avoid grepping `v3/` internals)."

    return "\n".join([
        "## Zone-B Open-Science Research Protocol",
        f"- {lens}",
        dossier_line,
        "- **Follow this disciplined scientific loop before committing to full MCMC:**",
        "  1. **Evidence inventory:** Review `scratch/data_dossier.md` and inspect key staged tables/documents "
        "(primary & secondary surveillance streams, finer strata, denominators, cost/trial files, dated pre-origin shifts).",
        "  2. **Competing-hypothesis bake-off (probabilistic calibration):** Prototype **at least 2 structurally "
        "distinct mechanistic hypotheses** (`H1`, `H2`, ...) with fast MAP / short-chain fits and compare them "
        "head-to-head on pre-origin CV scoring **CRPS, 95% interval coverage, and WAPE** using "
        "`v3.lib.bakeoff.rolling_bakeoff(..., origin_obs_df=train_obs_df)`, `residual_diagnostics(...)`, and "
        "`autonomous_ppc_diagnostics(...)`. Write the summary table to `scratch/bakeoff_summary.md`.",
        "  3. **Residual diagnosis & pre-MCMC accounting check:** Inspect worst per-stratum/period residuals, "
        "undercoverage (add explicit process/observation overdispersion if 95% intervals are under-covered), "
        "and verify cohort/dose/cost accounting (`self_audit_model`) BEFORE launching slow MCMC.",
        "  4. **Fast smooth calibration & pre-submit verification:** Benchmark `ms/eval` before MCMC: NEVER run raw "
        "`de_mcmc_ensemble` directly on a slow (`> 5 ms/eval`) or noisy small-K (`< 256`) fixed-seed particle filter; "
        "use a fast smooth likelihood (Numba deterministic skeleton / LNA / EKF cross-checked against high-K "
        "`calib_ssm`) OR `surrogate_smc_calib` / `emulator_proposal_imh`. Export via `save_sampler_result_netcdf(...)`, "
        "summarize the bake-off in `output/notes.md`, and verify ALL THREE before finishing: "
        "`v3.lib.quickstart.self_audit_model(...)`, `v3.lib.quickstart.check_train_fit_local(...)`, and "
        "`python -m v3.host_runner preflight <app_dir> --smoke --probes ...`.",
    ])


def _accepts_cancel_event(fn: Callable[..., Any]) -> bool:
    """Inspect callable signature upfront (never retry after invocation)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "cancel_event" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _call_base_builder(
    base_fn: Callable[..., Mapping[str, Any]],
    prompt: str,
    work_dir: Path,
    tag: str,
    cancel_event: threading.Event | None,
) -> dict[str, Any]:
    if _accepts_cancel_event(base_fn):
        res = base_fn(prompt, work_dir, tag, cancel_event=cancel_event)
    else:
        res = base_fn(prompt, work_dir, tag)
    return dict(res) if isinstance(res, Mapping) else {"raw_result": res}


def _prepare_scratch_assets(work_dir: Path, harness: str, *, is_repair: bool) -> tuple[str, str | None]:
    qs_rel = "scratch/v5_quickstart.md"
    write_quickstart_card(work_dir, rel_path=qs_rel)
    dossier_rel: str | None = None
    if harness in ("research_loop", "sprint"):
        dossier_rel = "scratch/data_dossier.md"
        dossier_p = Path(work_dir).resolve() / dossier_rel
        if not is_repair or not dossier_p.exists():
            generate_data_dossier(work_dir, out_path=dossier_rel)
    return qs_rel, dossier_rel


def _normalize_cancelled(base_res: Mapping[str, Any], *, reap_ok: bool) -> dict[str, Any]:
    return {**dict(base_res), "rc": 143, "cancelled": True, "reap_quiesced": bool(reap_ok)}


def wrap_builder_fn(
    base_builder_fn: Callable[..., Mapping[str, Any]],
    *,
    harness: str = "plain",
    parallel_branches: int = 1,
) -> Callable[..., Mapping[str, Any]]:
    """Wrap a v5 builder callback with the selected Zone-B scientific research harness.

    When `harness == "plain"`, returns `base_builder_fn` unchanged for exact v5.1 equivalence.
    For `harness == "sprint"`, use `v3.lib.sprint_coordinator.wrap_sprint_builder`.
    """
    mode = str(harness or "plain").strip().lower()
    if mode not in HARNESS_MODES:
        raise ValueError(f"Unknown --v5-builder-harness {mode!r}; expected one of {HARNESS_MODES}")
    if mode == "plain":
        return base_builder_fn

    par_n = max(1, int(parallel_branches))

    def wrapped_builder(
        prompt: str,
        work_dir: Path,
        tag: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {"rc": 143, "timed_out": False, "cancelled": True, "reap_quiesced": True}

        wd = Path(work_dir).resolve()
        is_repair = _is_repair_tag(tag)
        qs_rel, dossier_rel = _prepare_scratch_assets(wd, mode, is_repair=is_repair)
        addendum = build_harness_addendum(
            mode,
            tag=tag,
            parallel_branches=par_n,
            dossier_rel=dossier_rel,
            quickstart_rel=qs_rel,
            phase="full",
        )
        full_prompt = f"{prompt}\n\n{addendum}" if addendum else prompt
        res = _call_base_builder(base_builder_fn, full_prompt, wd, tag, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            return _normalize_cancelled(res, reap_ok=(res.get("reap_quiesced") is True))
        return res

    return wrapped_builder
