"""Layer-1 pure data/table formatting helpers for v5 -> DMB export deliverables.

Stdlib-only, zero filesystem I/O, zero domain literals.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

_POINT_COLS = ("point", "median", "mean", "value", "p50")
_LO_COLS = ("ci_low", "lo", "p05", "ci_lo", "q05", "low")
_HI_COLS = ("ci_high", "hi", "p95", "ci_hi", "q95", "high")
_WIDE_SKIP = frozenset({"scenario", "period", "seed", "draw_id", "stratum"})


def fin_or_none(val: Any) -> float | None:
    """Return finite float or None (rejecting bools and non-finite numbers)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def int_or_none(val: Any) -> int | None:
    """Return int or None (rejecting bools)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _first_fin(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        if (fv := fin_or_none(row.get(k))) is not None:
            return fv
    return None


def parse_long_scenarios(rows: Sequence[Mapping[str, Any]], tgt_col: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse long-format scenarios CSV rows into nested {scenario: {target: summary}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        scen, tgt = str(row.get("scenario") or "").strip(), str(row.get(tgt_col) or "").strip()
        if not scen or not tgt:
            continue
        rec: dict[str, Any] = {
            "point": _first_fin(row, _POINT_COLS),
            "ci_low": _first_fin(row, _LO_COLS),
            "ci_high": _first_fin(row, _HI_COLS),
        }
        if row.get("units_or_kind"):
            rec["units_or_kind"] = str(row["units_or_kind"]).strip()
        out.setdefault(scen, {})[tgt] = rec
    return out


def parse_wide_scenarios(rows: Sequence[Mapping[str, Any]], fnames: Sequence[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse wide-format scenarios CSV rows into nested {scenario: {target: summary}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    t_cols = [c for c in fnames if c and c not in _WIDE_SKIP]
    for row in rows:
        scen = str(row.get("scenario") or "").strip()
        if not scen:
            continue
        for col in t_cols:
            if (val := fin_or_none(row.get(col))) is not None:
                out.setdefault(scen, {})[col] = {"point": val, "ci_low": None, "ci_high": None}
    return out


def extract_holdout_metrics(holdout_rcpt: Mapping[str, Any] | None, host_nums: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized holdout predictive metrics from holdout receipt and host_numbers."""
    rep = holdout_rcpt.get("holdout_report") if isinstance(holdout_rcpt, Mapping) else None
    rep_m = rep if isinstance(rep, Mapping) else {}
    looks = int_or_none(holdout_rcpt.get("holdout_looks")) if isinstance(holdout_rcpt, Mapping) else None
    if looks is None:
        looks = int_or_none(host_nums.get("R:meta:holdout_looks"))
    wape = fin_or_none(rep_m.get("pooled_wape"))
    cov = fin_or_none(rep_m.get("coverage_95"))
    crps = fin_or_none(rep_m.get("mean_crps"))
    return {
        "wape": wape if wape is not None else fin_or_none(host_nums.get("R:holdout_wape")),
        "equal_group_wape": fin_or_none(rep_m.get("equal_group_wape")),
        "coverage_95": cov if cov is not None else fin_or_none(host_nums.get("R:holdout_coverage")),
        "mean_crps": crps if crps is not None else fin_or_none(host_nums.get("R:holdout_crps")),
        "persistence_wape": fin_or_none(rep_m.get("persistence_wape")),
        "holdout_looks": int(looks) if looks is not None else 0,
    }


def cal_fit_row(split: str, target: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Format one calibration_fit.csv row from a split/target score mapping."""
    wape = _first_fin(metrics, ("wape", "pooled_wape", "equal_group_wape"))
    pers = fin_or_none(metrics.get("persistence_wape"))
    host_bp = metrics.get("beats_persistence")
    if isinstance(host_bp, bool):
        beats = "true" if host_bp else "false"
    else:
        beats = "" if (wape is None or pers is None) else ("true" if wape <= pers else "false")
    cov, crps = fin_or_none(metrics.get("coverage_95")), fin_or_none(metrics.get("mean_crps"))
    n_rows = int_or_none(metrics.get("n_rows"))
    return {
        "split": split, "target": target,
        "n_rows": "" if n_rows is None else str(n_rows),
        "wape": "" if wape is None else f"{wape:.6g}",
        "coverage_95": "" if cov is None else f"{cov:.6g}",
        "mean_crps": "" if crps is None else f"{crps:.6g}",
        "persistence_wape": "" if pers is None else f"{pers:.6g}",
        "beats_persistence": beats,
    }


def rows_for_split(split: str, report: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Expand one split score report into per-target plus overall calibration_fit rows."""
    if not isinstance(report, Mapping) or not report:
        return []
    rows: list[dict[str, Any]] = []
    per_t = report.get("per_target")
    if isinstance(per_t, Mapping):
        for tid, sub in sorted(per_t.items()):
            if isinstance(sub, Mapping):
                rows.append(cal_fit_row(split, str(tid), sub))
    has_ov = any(report.get(k) is not None for k in ("n_rows", "pooled_wape", "equal_group_wape", "coverage_95", "mean_crps"))
    if has_ov or rows:
        rows.append(cal_fit_row(split, "overall", report))
    return rows


def generate_fallback_report(answer: Mapping[str, Any]) -> str:
    """Generate a deterministic Markdown verification summary when no rendered brief exists."""
    lines = [
        "# Study Verification Summary", "",
        f"- **Final State:** `{answer['final_state']}`",
        f"- **Verdict:** `{answer['verdict']}`",
        f"- **Study Decision Verdict:** `{answer.get('study_verdict', answer['verdict'])}`",
        f"- **Committed Digest:** `{answer['committed_digest'] or 'none'}`",
        f"- **Open Pivotal Findings:** `{answer['open_pivotal_count']}`",
        "", "## Claim Tiers", "",
    ]
    tiers = answer.get("claim_tiers") or {}
    lines.extend([f"- `{cid}`: `{tier}`" for cid, tier in sorted(tiers.items())] if tiers else ["- None declared."])
    lines.extend(["", "## Blocking Violations", ""])
    bvs = answer.get("blocking_violations") or []
    if bvs:
        for v in bvs:
            rec = v if isinstance(v, Mapping) else {"code": str(v)}
            lines.append(f"- `{rec.get('code', 'UNKNOWN')}` ({rec.get('subject', '')}): {rec.get('detail', '')}")
    else:
        lines.append("- None.")
    nums = answer.get("host_numbers") or {}
    if isinstance(nums, Mapping) and nums:
        lines.extend(["", "## Key Host Numbers", ""])
        lines.extend(f"- `{k}`: `{v}`" for k, v in sorted(nums.items()))
    return "\n".join(lines) + "\n"
