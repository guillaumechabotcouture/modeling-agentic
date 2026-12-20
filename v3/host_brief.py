"""Layer-2 host reference-number rendering and Stage-5 publication brief substitution.

Renders immutable `output/host_numbers.json` tokens and deterministically substitutes
`{{R:...}}` placeholders in `output/publication_brief.md` with malformed-token scanning,
symlink refusal, and template archival. Zero domain literals.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3.host_cleanroom import read_text_nofollow, write_json_atomic, write_text_atomic
from v3.schema import SchemaError

__all__ = [
    "extract_wape",
    "render_brief_checked",
    "render_host_numbers",
    "render_publication_brief",
]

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


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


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
