"""Layer-2 host reference-number rendering and Stage-5 publication brief substitution.

Renders immutable `output/host_numbers.json` tokens and deterministically substitutes
`{{R:...}}` placeholders in `output/publication_brief.md` with malformed-token scanning,
symlink refusal, and template archival. Zero domain literals.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import stat
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.host_cleanroom import (
    CleanroomError,
    CleanroomForecastProxy,
    audit_all_posteriors,
    compute_bundle_digest,
    load_ensemble_draws,
    load_hyp_posterior_cols,
    read_text_nofollow,
    viol_to_dict,
    write_json_atomic,
    write_text_atomic,
)
from v3.prompts.v5_templates import (
    V5_CRITIC_CLOSURE_PROMPT,
    V5_CRITIC_REPAIR_PROMPT,
    V5_CROSS_FAMILY_CRITIC_PROMPT,
    V5_STAGE2A_BUILD_PROMPT,
    V5_STAGE2A_REPAIR_PROMPT,
    V5_STAGE5_PUBLISH_PROMPT,
)
from v3.schema import ManifestV2, ReviewFinding, SchemaError

__all__ = [
    "canonical_cols_equal",
    "compose_build_prompt",
    "compose_critic_closure_prompt",
    "compose_critic_prompt",
    "compose_critic_repair_prompt",
    "compose_publish_prompt",
    "compose_repair_prompt",
    "extract_wape",
    "fold_duplicates_full",
    "get_field",
    "overlay_repair_support",
    "rank_key_json",
    "receipt_to_dict",
    "render_brief_checked",
    "render_host_numbers",
    "render_publication_brief",
    "run_builder_with_deadline",
    "run_preflight",
    "short_err",
    "snapshot_repair_support",
    "validate_opt_timeout",
    "write_json_nofollow",
]

_SUPPORT_DIRS = ("scripts", "calib", "analysis")
_SUPPORT_EXTS = frozenset({".py", ".yaml", ".yml", ".json", ".toml", ".txt", ".md", ".sh", ".cfg", ".ini", ".r", ".R"})
_SUPPORT_MAX_BYTES = 2 * 1024 * 1024

_WAPE_KEYS = ("pooled_wape", "equal_group_wape", "wape", "overall_wape", "mean_wape")
_POINT_COLS = ("point", "median", "mean", "value", "p50")
_LO_COLS = ("ci_low", "lo", "p05", "ci_lo", "q05", "low")
_HI_COLS = ("ci_high", "hi", "p95", "ci_hi", "q95", "high")
_INDEX_COLS = frozenset({"scenario", "period", "seed", "draw_id", "stratum"})
_BRIEF_TOKEN_RE = re.compile(r"\{\{(R:[^{}\s]+)\}\}")
_RESIDUAL_REF_RE = re.compile(r"\{\{\s*R:[^}]*\}\}")
_CLOSED_BRACES_RE = re.compile(r"\{\{[^}]*\}\}")
_UNCLOSED_REF_RE = re.compile(r"\{\{\s*R:[^\n]*")


def _to_finite(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read a key or attribute from a mapping or dataclass."""
    if obj is None:
        return default
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


_get_field = get_field


def write_json_nofollow(path: Path, payload: Mapping[str, Any]) -> Path:
    """Unlink symlink target if present and atomically write JSON payload."""
    if path.is_symlink():
        path.unlink()
    write_json_atomic(path, payload)
    return path


def extract_wape(report: Any, *, conservative: bool = False) -> float | None:
    """Extract finite WAPE scalar from a split report mapping or dataclass."""
    if report is None:
        return None
    if conservative:
        vals = [v for k in ("pooled_wape", "equal_group_wape") if (v := _to_finite(_get_field(report, k))) is not None]
        if vals:
            return max(vals)
    for key in _WAPE_KEYS:
        val = _to_finite(_get_field(report, key))
        if val is not None:
            return val
    return None


def _first_float(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        if (val := _to_finite(row.get(key))) is not None:
            return val
    return None


def _emit_group_token(tokens: dict[str, Any], scen: str, tgt: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if len(rows) == 1:
        row = rows[0]
        for suf, cols in (("point", _POINT_COLS), ("lo", _LO_COLS), ("hi", _HI_COLS)):
            if (val := _first_float(row, cols)) is not None:
                tokens[f"R:scen:{scen}:{tgt}:{suf}"] = val
        return
    for row in rows:
        per = str(row.get("period", "")).strip()
        if per and (pt := _first_float(row, _POINT_COLS)) is not None:
            tokens[f"R:scen:{scen}:{tgt}:{per}:point"] = pt


def _populate_long_scenarios(rows: Sequence[Mapping[str, Any]], tgt_col: str, tokens: dict[str, Any]) -> None:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        scen, tgt = str(row.get("scenario", "")).strip(), str(row.get(tgt_col, "")).strip()
        if scen and tgt:
            grouped.setdefault((scen, tgt), []).append(row)
    for (scen, tgt), grp in sorted(grouped.items()):
        _emit_group_token(tokens, scen, tgt, grp)


def _populate_wide_scenarios(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str], tokens: dict[str, Any]) -> None:
    target_cols = [c for c in fieldnames if c and c not in _INDEX_COLS]
    by_scen: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if scen := str(row.get("scenario", "")).strip():
            by_scen.setdefault(scen, []).append(row)
    for scen, grp in sorted(by_scen.items()):
        if len(grp) == 1:
            tokens.update({f"R:scen:{scen}:{c}:point": v for c in target_cols if (v := _to_finite(grp[0].get(c))) is not None})


def _populate_scenario_tokens(receipt: Any, tokens: dict[str, Any], app_dir: Path) -> None:
    in_mem = _get_field(receipt, "scenarios_rows")
    if in_mem:
        rows = list(in_mem)
        fnames = list(rows[0].keys()) if rows else []
        tgt_col = "target_id" if "target_id" in fnames else ("target" if "target" in fnames else "")
        if tgt_col:
            _populate_long_scenarios(rows, tgt_col, tokens)
            return
    csv_path_raw = _get_field(receipt, "scenarios_csv_path")
    if not csv_path_raw:
        return
    csv_path = Path(csv_path_raw) if Path(csv_path_raw).is_absolute() else (Path(app_dir) / str(csv_path_raw))
    if not csv_path.is_file() or csv_path.is_symlink():
        return
    expected_sha = str(_get_field(receipt, "scenarios_sha256", "") or "")
    if expected_sha:
        actual_sha = f"sha256:{hashlib.sha256(csv_path.read_bytes()).hexdigest()}"
        if actual_sha != expected_sha:
            raise SchemaError(f"scenarios.csv digest mismatch: {actual_sha} != {expected_sha}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames, rows = list(reader.fieldnames or ()), list(reader)
    if not rows or "scenario" not in fnames:
        return
    tgt_col = "target" if "target" in fnames else ("target_id" if "target_id" in fnames else "")
    if tgt_col:
        _populate_long_scenarios(rows, tgt_col, tokens)
    else:
        _populate_wide_scenarios(rows, fnames, tokens)


def _populate_holdout_tokens(report: Any, tokens: dict[str, Any]) -> None:
    if (wape := extract_wape(report)) is not None:
        tokens["R:holdout_wape"] = wape
    for attr, tok in (
        ("coverage_95", "R:holdout_coverage"), ("coverage_90", "R:holdout_coverage"),
        ("coverage", "R:holdout_coverage"), ("mean_crps", "R:holdout_crps"), ("crps", "R:holdout_crps"),
    ):
        if tok not in tokens and (val := _to_finite(_get_field(report, attr))) is not None:
            tokens[tok] = val
    per_target = _get_field(report, "per_target")
    if isinstance(per_target, Mapping):
        for tid, sub in sorted(per_target.items()):
            if (tw := extract_wape(sub)) is not None:
                tokens[f"R:holdout:{tid}:wape"] = tw
    per_stratum = _get_field(report, "per_stratum")
    if isinstance(per_stratum, Mapping):
        for sid, sub in sorted(per_stratum.items()):
            if (sw := extract_wape(sub)) is not None:
                tokens[f"R:holdout:stratum:{sid}:wape"] = sw


def _set_scalar_token(tokens: dict[str, Any], key: str, val: Any) -> None:
    num = _to_finite(val)
    if num is not None:
        tokens[key] = num
    elif isinstance(val, str):
        tokens[key] = val


def _populate_cea_tokens(cea: Any, tokens: dict[str, Any]) -> None:
    if not isinstance(cea, Mapping):
        return
    for key, val in sorted(cea.items()):
        if isinstance(val, Mapping):
            for sub_k, sub_v in sorted(val.items()):
                _set_scalar_token(tokens, f"R:cea:{key}:{sub_k}", sub_v)
        elif key == "frontier" and isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for row in val:
                strat = row.get("strategy") if isinstance(row, Mapping) else None
                if isinstance(strat, str) and strat:
                    for fk in ("cost", "effect", "inc_cost", "inc_effect", "icer", "comparator", "status"):
                        if fk in row:
                            _set_scalar_token(tokens, f"R:cea:frontier:{strat}:{fk}", row[fk])
        else:
            _set_scalar_token(tokens, f"R:cea:{key}", val)


def render_host_numbers(app_dir: Path, holdout_receipt: Any) -> Path:
    """Render authoritative immutable output/host_numbers.json reference tokens."""
    decision = holdout_receipt.decision
    tokens: dict[str, Any] = {
        "R:meta:committed_digest": str(holdout_receipt.committed_digest),
        "R:meta:holdout_looks": int(holdout_receipt.holdout_looks),
        "R:decision:verdict": decision.verdict.value,
        "R:decision:stage2a_unlock_allowed": bool(decision.stage2a_unlock_allowed),
    }
    cutoff = _get_field(holdout_receipt, "policy_information_cutoff")
    if cutoff is not None:
        ok_scalar = isinstance(cutoff, (int, float, str)) and not isinstance(cutoff, bool)
        tokens["R:meta:policy_information_cutoff"] = cutoff if ok_scalar else str(cutoff)
    for cid, tier in sorted(decision.claim_tiers.items()):
        tokens[f"R:claim:{cid}:tier"] = tier.value
    _populate_holdout_tokens(_get_field(holdout_receipt, "holdout_report"), tokens)
    _populate_scenario_tokens(holdout_receipt, tokens, Path(app_dir))
    _populate_cea_tokens(_get_field(holdout_receipt, "cea_summary"), tokens)
    out_path = Path(app_dir) / "output" / "host_numbers.json"
    if out_path.is_symlink():
        out_path.unlink()
    write_json_atomic(out_path, tokens)
    return out_path


def _format_brief_value(val: Any) -> str:
    if isinstance(val, bool) or isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return str(val)
        if val == 0.0:
            return "0"
        av = abs(val)
        if 1.0 <= av < 1e6 and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        if 1e3 <= av < 1e6:
            return f"{val:.2f}".rstrip("0").rstrip(".")
        return f"{val:.4g}"
    return str(val)


def _find_malformed_tokens(rendered: str, unmatched: Sequence[str]) -> list[str]:
    unmatched_full = {f"{{{{{k}}}}}" for k in unmatched}
    bad = [m for m in _RESIDUAL_REF_RE.findall(rendered) if m not in unmatched_full]
    stripped = _CLOSED_BRACES_RE.sub("", rendered)
    bad.extend(m.strip() for m in _UNCLOSED_REF_RE.findall(stripped))
    return list(dict.fromkeys(bad))


def _resolve_brief_source(src_brief: Path, template_path: Path, dest: Path, replace_primary: bool) -> tuple[str, bool]:
    src_text = read_text_nofollow(src_brief)
    has_refs = bool(_BRIEF_TOKEN_RE.search(src_text) or _RESIDUAL_REF_RE.search(src_text) or _UNCLOSED_REF_RE.search(src_text))
    reuse = bool(replace_primary and template_path.is_file() and dest.is_file() and not has_refs and src_text == read_text_nofollow(dest))
    return (read_text_nofollow(template_path) if reuse else src_text), reuse


def render_publication_brief(
    brief_path: Path,
    host_numbers_path: Path,
    out_path: Path | None = None,
    *,
    replace_primary: bool = False,
) -> dict[str, Any]:
    """Deterministically substitute {{R:...}} tokens from host_numbers.json into rendered publication brief."""
    src_brief, src_nums = Path(brief_path), Path(host_numbers_path)
    dest = Path(out_path) if out_path is not None else src_brief.with_name("publication_brief_rendered.md")
    template_path = src_brief.with_name("publication_brief.template.md")
    for label, p in (("brief", src_brief), ("host_numbers", src_nums), ("output brief", dest)):
        if p.is_symlink():
            raise SchemaError(f"Refusing symlink {label} path: {p}")
    if replace_primary and template_path.is_symlink():
        raise SchemaError(f"Refusing symlink template brief path: {template_path}")
    raw_brief, reuse_archived = _resolve_brief_source(src_brief, template_path, dest, replace_primary)
    numbers = json.loads(read_text_nofollow(src_nums))
    if not isinstance(numbers, Mapping):
        raise SchemaError("host_numbers.json must contain a JSON object")
    replaced = 0
    unmatched: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        nonlocal replaced
        key = match.group(1)
        if key in numbers:
            replaced += 1
            return _format_brief_value(numbers[key])
        unmatched.append(key)
        return match.group(0)

    rendered = _BRIEF_TOKEN_RE.sub(_sub, raw_brief)
    unmatched_dedup = list(dict.fromkeys(unmatched))
    malformed = _find_malformed_tokens(rendered, unmatched_dedup)
    write_text_atomic(dest, rendered)
    render_ok = not unmatched_dedup and not malformed
    primary_replaced = False
    if replace_primary:
        if not reuse_archived:
            write_text_atomic(template_path, raw_brief)
        if render_ok:
            write_text_atomic(src_brief, rendered)
            primary_replaced = True
    return {
        "rendered_path": str(dest),
        "primary_replaced": primary_replaced,
        "template_path": str(template_path) if replace_primary else None,
        "n_replaced": replaced,
        "unmatched_tokens": unmatched_dedup,
        "malformed_tokens": malformed,
        "render_ok": render_ok,
    }


def render_brief_checked(out_dir: Path, numbers_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Render output/publication_brief.md in place with template archival; return (summary, error_or_None)."""
    brief_path = out_dir / "publication_brief.md"
    err_rec = {
        "rendered_path": None, "primary_replaced": False, "template_path": None,
        "n_replaced": 0, "unmatched_tokens": [], "malformed_tokens": [], "render_ok": False,
    }
    if brief_path.is_symlink():
        return {**err_rec, "error": "refused symlink"}, "brief_render: refused symlink"
    if not brief_path.is_file():
        return None, None
    try:
        br = render_publication_brief(brief_path, numbers_path, replace_primary=True)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
        return {**err_rec, "error": msg}, f"brief_render: {msg}"
    if br.get("error"):
        return br, f"brief_render: {br['error']}"
    unm, malf = br.get("unmatched_tokens") or [], br.get("malformed_tokens") or []
    if unm or malf:
        return br, f"brief_render: unmatched={unm}, malformed={malf}"
    return br, None


def compose_build_prompt(work_dir: Path, branch_id: str, branch_deadline_s: float | None = None) -> str:
    """Compose the Stage-2a builder prompt with optional wall-clock branch deadline guidance."""
    dl_note = ""
    if branch_deadline_s is not None:
        dl_min = max(1, int(round(branch_deadline_s / 60.0)))
        dl_note = f"Wall-clock deadline: ~{dl_min} min ({int(branch_deadline_s)}s); finish preflight and stop cleanly before timeout.\n"
    return f"{V5_STAGE2A_BUILD_PROMPT}\nWorkspace: `{work_dir}`\nCandidate branch: `{branch_id}`\n{dl_note}"


def compose_repair_prompt(work_dir: Path, round_num: int, receipt: Any) -> str:
    """Compose a typed Stage-2a repair prompt from deduplicated host violations."""
    viols = tuple(getattr(receipt, "violations", ()) or ()) + tuple(receipt.decision.blocking_violations)
    dedup = list({(v.code, v.subject, v.detail): v for v in viols}.values())
    payload = json.dumps([viol_to_dict(v) for v in dedup], indent=2, sort_keys=True)
    return f"{V5_STAGE2A_REPAIR_PROMPT}\nWorkspace: `{work_dir}` (repair round {round_num})\n```json\n{payload}\n```\n"


def compose_critic_prompt(app_dir: Path, committed_digest: str, claim_ids: Sequence[str], s2a_path: Path) -> str:
    """Compose the cross-family read-only critic audit prompt."""
    return (
        f"{V5_CROSS_FAMILY_CRITIC_PROMPT}\nWorkspace: `{app_dir}`\nCommitted artifact_digest: `{committed_digest}`\n"
        f"Declared claim_ids: {json.dumps(list(claim_ids))}\nPre-holdout host diagnostics: `{s2a_path}`\n"
    )


def compose_critic_repair_prompt(
    work_dir: Path,
    round_num: int,
    findings: Sequence[ReviewFinding],
    deadline_s: float | None = None,
    *,
    has_support: bool = False,
) -> str:
    """Compose the bounded pre-holdout critic repair prompt for repairable pivotal findings."""
    payload = json.dumps([f.to_dict() for f in findings], indent=2, sort_keys=True)
    extras = ""
    if has_support:
        extras += "Winning calibration/analysis sources (`scripts/`, `calib/`, `analysis/`) are staged locally.\n"
    if deadline_s is not None:
        dl_min = max(1, int(round(deadline_s / 60.0)))
        extras += f"Wall-clock deadline: ~{dl_min} min ({int(deadline_s)}s); finish preflight and stop cleanly before timeout.\n"
    return f"{V5_CRITIC_REPAIR_PROMPT}\nWorkspace: `{work_dir}` (critic repair round {round_num})\n{extras}```json\n{payload}\n```\n"


def compose_critic_closure_prompt(
    work_dir: Path,
    digests: tuple[str, str],
    s2a_path: Path,
    open_findings: Sequence[ReviewFinding],
    claim_ids: Sequence[str],
) -> str:
    """Compose the cross-family read-only critic closure prompt for a repaired digest."""
    prev_d, new_d = digests
    payload = json.dumps([f.to_dict() for f in open_findings], indent=2, sort_keys=True)
    return (
        f"{V5_CRITIC_CLOSURE_PROMPT}\nWorkspace: `{work_dir}`\nPrevious artifact_digest: `{prev_d}`\n"
        f"New artifact_digest: `{new_d}`\nDeclared claim_ids: {json.dumps(list(claim_ids))}\n"
        f"Updated pre-holdout diagnostics: `{s2a_path}`\nOpen findings to re-audit:\n```json\n{payload}\n```\n"
    )


def compose_publish_prompt(app_dir: Path, numbers_path: Path, decision_path: Path) -> str:
    """Compose the Stage-5 narrative publisher prompt referencing locked host outputs."""
    return f"{V5_STAGE5_PUBLISH_PROMPT}\nWorkspace: `{app_dir}`\nHost numbers: `{numbers_path}`\nHost decision: `{decision_path}`\n"


def _canon_sort_order(cols: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    sort_keys: list[np.ndarray] = []
    for k in reversed(keys):
        arr = np.asarray(cols[k], dtype=float).reshape(-1)
        is_nan = np.isnan(arr).astype(np.int8)
        clean = np.where(np.isnan(arr), 0.0, arr)
        sort_keys.extend((clean, is_nan))
    return np.lexsort(tuple(sort_keys))


def canonical_cols_equal(cols_a: Mapping[str, np.ndarray], cols_b: Mapping[str, np.ndarray]) -> bool:
    """Order-invariant multiset row equality across shared numeric 1D columns."""
    shared = sorted(k for k in cols_a if k in cols_b)
    if not shared:
        return False
    n_a = int(np.asarray(cols_a[shared[0]]).size)
    n_b = int(np.asarray(cols_b[shared[0]]).size)
    if n_a == 0 or n_a != n_b:
        return False
    ord_a = _canon_sort_order(cols_a, shared)
    ord_b = _canon_sort_order(cols_b, shared)
    for k in shared:
        va = np.asarray(cols_a[k], dtype=float).reshape(-1)[ord_a]
        vb = np.asarray(cols_b[k], dtype=float).reshape(-1)[ord_b]
        if not np.allclose(va, vb, rtol=0.0, atol=0.0, equal_nan=True):
            return False
    return True


def fold_duplicates_full(app_root: Path, manifest: Any, fold_key: str) -> bool:
    """Return True if any active hypothesis's complete calibrated fold posterior duplicates its full posterior."""
    for hyp in manifest.active_hypotheses:
        fold_rel = hyp.fold_posteriors.get(fold_key)
        if not fold_rel:
            continue
        full_cols, n_full, _ = load_hyp_posterior_cols(app_root, hyp, manifest)
        fold_cols, n_fold, _ = load_hyp_posterior_cols(app_root, hyp, manifest, artifact_override=fold_rel)
        cal = {
            p.name for p in manifest.parameters
            if p.role == "calibrated" and (not p.hypothesis_ids or hyp.id in p.hypothesis_ids)
        }
        if cal:
            full_cols = {k: v for k, v in full_cols.items() if k in cal or k.split("[", 1)[0] in cal}
            fold_cols = {k: v for k, v in fold_cols.items() if k in cal or k.split("[", 1)[0] in cal}
        if n_full > 0 and n_full == n_fold and canonical_cols_equal(full_cols, fold_cols):
            return True
    return False


def validate_opt_timeout(val: float | None, name: str, *, allow_zero: bool = False) -> float | None:
    """Validate an optional finite timeout scalar."""
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be None or a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        cmp_s = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite {cmp_s}, got {val!r}")
    return fv


def short_err(exc: Exception) -> str:
    """Format a compact single-line exception description."""
    msg = " ".join(str(exc).split())[:200]
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def receipt_to_dict(receipt: Any) -> dict[str, Any] | None:
    """Convert receipt dataclass/object to a JSON-safe mapping."""
    if receipt is None:
        return None
    if hasattr(receipt, "to_dict") and callable(receipt.to_dict):
        return receipt.to_dict()
    if dataclasses.is_dataclass(receipt):
        return dataclasses.asdict(receipt)
    return {"repr": repr(receipt)}


def rank_key_json(rank_key: tuple[int, int, int, int, int, float]) -> list[Any]:
    """Serialize 6-tuple workflow rank key to JSON-safe list."""
    return [
        rank_key[0], rank_key[1], rank_key[2], rank_key[3], rank_key[4],
        rank_key[5] if math.isfinite(rank_key[5]) else None,
    ]


def _has_symlink_ancestor(path: Path, stop_at: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == stop_at or cur.parent == cur:
            return False
        cur = cur.parent


def _is_allowed_support_file(path: Path, sub_root: Path) -> bool:
    if _has_symlink_ancestor(path, sub_root) or not path.is_file():
        return False
    rel_parts = path.relative_to(sub_root).parts
    if any(p.startswith(".") or p == "__pycache__" for p in rel_parts):
        return False
    if path.suffix not in _SUPPORT_EXTS:
        return False
    try:
        return path.stat().st_size <= _SUPPORT_MAX_BYTES
    except OSError:
        return False


_O_NF = getattr(os, "O_NOFOLLOW", 0)
_O_DIR = getattr(os, "O_DIRECTORY", 0)
_O_NB = getattr(os, "O_NONBLOCK", 0)


def _iter_support_rels(root: Path):
    for sub in _SUPPORT_DIRS:
        sub_root = root / sub
        if sub_root.is_symlink() or not sub_root.is_dir():
            continue
        for item in sorted(sub_root.rglob("*")):
            if _is_allowed_support_file(item, sub_root):
                yield Path(sub) / item.relative_to(sub_root)


def _open_dir_confined(root: Path, parts: Sequence[str], *, create: bool) -> int:
    """Open root/parts via chained dir_fd + O_DIRECTORY | O_NOFOLLOW; raises OSError on any symlink."""
    cur_fd = os.open(root, os.O_RDONLY | _O_DIR | _O_NF)
    try:
        for part in parts:
            if part in ("", ".", ".."):
                raise OSError("invalid relative path part")
            if create:
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
            nxt_fd = os.open(part, os.O_RDONLY | _O_DIR | _O_NF, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except OSError:
        os.close(cur_fd)
        raise


def _safe_copy_confined(src_root: Path, src_rel: Path, dst_root: Path, dst_rel: Path) -> bool:
    """Copy src_root/src_rel -> dst_root/dst_rel using dir_fd + O_NOFOLLOW on BOTH ends with byte cap."""
    sdir = ddir = sfd = dfd = -1
    created = False
    try:
        sdir = _open_dir_confined(src_root, src_rel.parts[:-1], create=False)
        sfd = os.open(src_rel.name, os.O_RDONLY | _O_NF | _O_NB, dir_fd=sdir)
        st = os.fstat(sfd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > _SUPPORT_MAX_BYTES:
            return False
        ddir = _open_dir_confined(dst_root, dst_rel.parts[:-1], create=True)
        dfd = os.open(dst_rel.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NF, 0o644, dir_fd=ddir)
        created, total = True, 0
        with os.fdopen(sfd, "rb") as fin, os.fdopen(dfd, "wb") as fout:
            sfd = dfd = -1
            while chunk := fin.read(65536):
                total += len(chunk)
                if total > _SUPPORT_MAX_BYTES:
                    raise ValueError("support_size_exceeded")
                fout.write(chunk)
        return True
    except (OSError, ValueError):
        if created and ddir >= 0:
            try:
                os.unlink(dst_rel.name, dir_fd=ddir)
            except OSError:
                pass
        return False
    finally:
        for fd in (sfd, dfd, sdir, ddir):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass


def _rmtree_at(parent_fd: int, name: str) -> None:
    """Recursively delete name under parent_fd using dir_fd + O_NOFOLLOW (never follows symlinks)."""
    fd = os.open(name, os.O_RDONLY | _O_DIR | _O_NF, dir_fd=parent_fd)
    try:
        for ent in list(os.scandir(fd)):
            if ent.is_dir(follow_symlinks=False):
                _rmtree_at(fd, ent.name)
            else:
                os.unlink(ent.name, dir_fd=fd)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=parent_fd)


def _clear_snapshot_dest(state_dir: Path, safe_dig: str) -> bool:
    sup_fd = -1
    try:
        sup_fd = _open_dir_confined(state_dir, ("repair_support",), create=False)
        try:
            _rmtree_at(sup_fd, safe_dig)
        except FileNotFoundError:
            pass
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False
    finally:
        if sup_fd >= 0:
            os.close(sup_fd)


def snapshot_repair_support(src_dir: Path, state_dir: Path, digest: str) -> Path | None:
    """Snapshot symlink-free regular calibration/analysis source files privately under state_dir."""
    safe_dig = re.sub(r"[^A-Za-z0-9_.-]+", "_", digest or "")
    if (
        src_dir.is_symlink() or not src_dir.is_dir() or state_dir.is_symlink() or not state_dir.is_dir()
        or safe_dig in ("", ".", "..") or not _clear_snapshot_dest(state_dir, safe_dig)
    ):
        return None
    copied = sum(
        1 for rel in _iter_support_rels(src_dir)
        if _safe_copy_confined(src_dir, rel, state_dir, Path("repair_support") / safe_dig / rel)
    )
    return (state_dir / "repair_support" / safe_dig) if copied > 0 else None


def overlay_repair_support(support_dir: Path | None, repair_dir: Path, *, anchor_dir: Path | None = None) -> list[str]:
    """Overlay private regular support files into repair_dir without following symlinks or overwriting."""
    if (
        support_dir is None or support_dir.is_symlink() or not support_dir.is_dir()
        or repair_dir.is_symlink() or not repair_dir.is_dir()
    ):
        return []
    src_anchor, base_rel = support_dir, Path()
    if anchor_dir is not None:
        if anchor_dir.is_symlink() or not anchor_dir.is_dir() or _has_symlink_ancestor(support_dir, anchor_dir):
            return []
        try:
            base_rel, src_anchor = support_dir.relative_to(anchor_dir), anchor_dir
        except ValueError:
            return []
    return [
        rel.as_posix() for rel in _iter_support_rels(support_dir)
        if _safe_copy_confined(src_anchor, base_rel / rel, repair_dir, rel)
    ]


def run_builder_with_deadline(
    call_fn: Any,
    prompt: str,
    work_dir: Path,
    tag: str,
    deadline_s: float | None,
    *,
    has_cancel: bool = False,
    cancel_grace_s: float | None = None,
) -> tuple[Mapping[str, Any] | None, bool, bool]:
    """Invoke a builder with a wall-clock deadline; requires affirmative reap_quiesced=True on cancel."""
    if deadline_s is None:
        return call_fn(prompt, work_dir, tag, None), False, True
    grace_s = float(cancel_grace_s) if cancel_grace_s is not None else (12.0 if has_cancel else 0.25)
    cancel_ev = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(call_fn, prompt, work_dir, tag, cancel_ev)
    done_ok = False
    try:
        done, _ = wait({fut}, timeout=deadline_s)
        if done:
            done_ok = True
            return fut.result(), False, True
        cancel_ev.set()
        done2, _ = wait({fut}, timeout=grace_s)
        if not done2:
            return None, True, False
        done_ok = True
        try:
            res_c = fut.result()
        except Exception:
            return None, True, False
        quiesced = isinstance(res_c, Mapping) and res_c.get("reap_quiesced") is True
        return None, True, quiesced
    finally:
        pool.shutdown(wait=done_ok, cancel_futures=True)


def _pf_fail(code: FailureCode, subject: str, detail: str) -> Violation:
    return Violation(code, CheckState.FAIL, subject, detail=detail)


def _run_preflight_probes(app_root: Path, manifest: ManifestV2, pol: PolicyThresholds, opts: Mapping[str, Any], probes_fn: Any):
    orig, hor, act = opts.get("origin"), opts.get("horizon"), opts.get("active")
    if orig is None or hor is None or int(hor) < 1 or not act or not manifest.contract_levers:
        msg = "--probes requires --origin, --horizon (>=1), --active, and declared contract_levers"
        return {"ran": False, "levers": {}}, [_pf_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "preflight:probes", msg)]
    try:
        draws = load_ensemble_draws(app_root, manifest, 8)
        return probes_fn(app_root, manifest, draws, pol, opts)
    except (CleanroomError, SchemaError) as exc:
        code = getattr(exc, "failure_code", FailureCode.CLEANROOM_REPLAY_MISMATCH)
        return {"ran": False, "levers": {}}, [_pf_fail(code, "preflight:probes", str(exc))]


def run_preflight(
    app_dir: Path,
    *,
    smoke: bool,
    is_deep: bool,
    timeout_s: int,
    probe_opts: Mapping[str, Any] | None = None,
    probes_fn: Any = None,
) -> tuple[dict[str, Any], int]:
    """Run local manifest, digest, posterior, optional cleanroom smoke, and optional probe checks."""
    pol, app_root = PolicyThresholds(), app_dir.resolve()
    payload: dict[str, Any] = {
        "ok": False, "app_dir": str(app_root), "committed_digest": None,
        "manifest_ok": False, "posterior_ok": False, "smoke_ok": None, "probes_ok": None, "violations": [],
    }
    try:
        manifest = ManifestV2.from_yaml_file(app_root / "output" / "manifest.yaml")
        payload["manifest_ok"], payload["committed_digest"] = True, compute_bundle_digest(app_root)
    except SchemaError as exc:
        payload["violations"] = [viol_to_dict(_pf_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "preflight", str(exc)))]
        return payload, 1
    p_viols, post_sum = audit_all_posteriors(app_root, manifest, pol, is_deep)
    payload["posterior_summary"], payload["posterior_ok"] = post_sum, len(p_viols) == 0
    all_v = list(p_viols)
    if smoke:
        try:
            payload["smoke_ok"] = bool(CleanroomForecastProxy(app_root, timeout_s=timeout_s).smoke_check().get("ok"))
        except (CleanroomError, SchemaError) as exc:
            code = getattr(exc, "failure_code", FailureCode.CLEANROOM_REPLAY_MISMATCH)
            all_v.append(_pf_fail(code, "preflight:smoke", str(exc)))
            payload["smoke_ok"] = False
    if probe_opts and probe_opts.get("enabled") and probes_fn is not None:
        p_sum, pv = _run_preflight_probes(app_root, manifest, pol, {**probe_opts, "timeout_s": timeout_s}, probes_fn)
        payload["probe_summary"], payload["probes_ok"] = p_sum, len(pv) == 0
        all_v.extend(pv)
    payload["violations"] = [viol_to_dict(v) for v in all_v]
    payload["ok"] = len(all_v) == 0
    return payload, (0 if payload["ok"] else 1)
