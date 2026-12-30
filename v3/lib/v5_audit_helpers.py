"""Layer-1 (Zone B) pure helpers for v5.3.1 audit hardening (Issues #597-#604).

Hosts Stage-1 leak scanning, CEA cost/direction/origin helpers, host-authored
reproduce.py matching, unscored holdout look release, holdout SCOPED caps,
target-scaled CRPS, distributional fold-vs-main separation, untokenized brief
number auditing, Codex timeout cost estimation, OpenAI model mismatch guard,
and macOS uninspectable process detection.

Imports ONLY stdlib, numpy, pandas, Layer-0 (`v3.error_codes`, `v3.schema`),
and Layer-1 (`v3.host_data`). Zero domain literals; Py3.10 syntax compatible.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation, fail_v, fin_float
from v3.host_data import cmp_le_cross_calendar, iter_cross_calendar_matches, period_cmp_key
from v3.schema import SchemaError, TargetSpec

__all__ = [
    "HOST_REPRODUCE_TEMPLATE",
    "LITERATURE_EVIDENCE_COLUMNS",
    "STAGE1_VISIBLE_SOURCE_KEYS",
    "apply_rolling_provenance_impl",
    "audit_untokenized_brief_numbers",
    "build_holdout_cfg_spec_map",
    "build_holdout_facts_dict",
    "build_stage2a_forbidden_roots",
    "canonical_cols_equal",
    "check_driver_no_target_cols",
    "check_ledger_fields_unopened",
    "check_stage1_cli_result",
    "collect_fit_provenance",
    "compute_scaled_crps",
    "darwin_find_pids_with_env_tokens",
    "digest_mismatch_reason",
    "filter_scenarios_after_origin",
    "has_valid_holdout_receipt_on_disk",
    "holdout_coverage_viol",
    "is_host_authored_reproduce_py",
    "is_valid_evidence_ref",
    "ks_2samp_stat",
    "legacy_holdout_cap_viols",
    "lines_have_successful_result",
    "log_has_successful_result",
    "openai_parse_usage",
    "openai_retry_delay",
    "parse_cleanroom_response_json",
    "parse_codex_stream_usage",
    "parse_host_runner_argv",
    "parse_vintage_year",
    "period_exceeds_origin",
    "persistence_skill_viol",
    "posteriors_distributionally_duplicate",
    "read_posterior_fit_max_period",
    "release_unscored_look",
    "render_host_reproduce_source",
    "resolve_attempt_log_path",
    "resolve_codex_fallback_usage",
    "resolve_health_direction",
    "sanitize_visible_sources",
    "scan_visible_for_holdout_leak",
    "select_cea_cost_cols",
    "strip_proposal_config_for_leak_scan",
    "summarize_review_closures",
    "validate_literature_evidence",
    "validate_openai_model_name",
    "validate_source_file_bindings",
    "validate_source_file_path",
    "worst_skill_failure",
]

# ---------------------------------------------------------------------------
# #597: Stage-1 Visible Sources Sanitization, Driver Target Guard, & Leak Scan
# ---------------------------------------------------------------------------

STAGE1_VISIBLE_SOURCE_KEYS: tuple[str, ...] = ("url", "citation", "sha256", "file", "vintage_year")
LITERATURE_EVIDENCE_COLUMNS: tuple[str, ...] = (
    "parameter",
    "value",
    "low",
    "high",
    "unit",
    "population",
    "endpoint",
    "follow_up_window",
    "source_url_or_doi",
)
_EVIDENCE_TEXT_COLS: tuple[str, ...] = ("parameter", "unit", "population", "endpoint", "follow_up_window", "source_url_or_doi")
_EVIDENCE_NUM_COLS: tuple[str, ...] = ("value", "low", "high")
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])(-?\d{1,3}(?:,\d{3})+|-?\d+(?:\.\d+)?)(?![A-Za-z0-9])")
_KEY_COLS = frozenset({"period", "stratum", "scenario", "draw_id", "seed"})
_EV_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$", re.I | re.A)
_EV_DOI_RE = re.compile(
    r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?"
    r"(10\.\d{4,9}/(?:[^\s\"'<>\]\[,;()]+|\([^\s\"'<>\]\[,;()]+\))+)$",
    re.I | re.A,
)
_EV_PMID_RE = re.compile(r"^(?:pmid[:\s#]*|https?://pubmed\.ncbi\.nlm\.nih\.gov/)(\d{5,10})/?$", re.I | re.A)
_YEAR4_RE = re.compile(r"^[0-9]{4}$", re.A)
_SRC_FILE_RE = re.compile(r"^(?:observations|literature_evidence|drivers/[^/\\:\x00]+)\.csv$")


def _is_valid_http_url(s: str) -> bool:
    if re.search(r"\s", s):
        return False
    u = urlsplit(s)
    try:
        port = u.port
    except ValueError:
        return False
    return (
        u.scheme.lower() in ("http", "https")
        and bool(_EV_HOST_RE.fullmatch(str(u.hostname)))
        and (port is None or 1 <= port <= 65535)
    )


def is_valid_evidence_ref(raw: str) -> bool:
    """Return True iff raw is a structurally valid HTTP(S) URL, DOI, or PMID (rejecting bare prose)."""
    s = raw.strip() if isinstance(raw, str) else ""
    return bool(s and (_is_valid_http_url(s) or _EV_DOI_RE.match(s) or _EV_PMID_RE.match(s)))


def parse_vintage_year(raw: Any, *, strict: bool = False, ctx: str = "vintage_year") -> int | None:
    """Parse a 4-digit year in 1900..2100 from int or ASCII string, rejecting bools and floats."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    yr = raw if type(raw) is int else (int(s) if isinstance(raw, str) and _YEAR4_RE.match(s := raw.strip()) else None)
    if yr is not None and 1900 <= yr <= 2100:
        return yr
    if strict:
        raise SchemaError(f"{ctx}: invalid vintage_year {raw!r}")
    return None


def validate_source_file_path(
    raw_file: Any,
    valid_files: set[str] | frozenset[str] | None = None,
    *,
    base_dir: Path | None = None,
    ctx: str = "file",
) -> str:
    """Validate a strict relative Stage-1 CSV path without traversal or symlinks."""
    f = raw_file.strip() if isinstance(raw_file, str) else ""
    if not _SRC_FILE_RE.fullmatch(f) or f in ("drivers/.csv", "drivers/..csv"):
        raise SchemaError(f"{ctx}: invalid relative file path {raw_file!r}")
    if base_dir is not None:
        bd = Path(base_dir)
        tgt = bd / f
        if any(p.is_symlink() for p in (bd, tgt.parent, tgt)):
            raise SchemaError(f"Symlink forbidden for staged file {f!r}: {tgt}")
        if not tgt.resolve().is_relative_to(bd.resolve()):
            raise SchemaError(f"{ctx}: staged file outside base_dir: {f!r}")
        if not tgt.is_file():
            raise SchemaError(f"{ctx}: staged file missing: {f!r}")
    if valid_files is not None and f not in valid_files:
        raise SchemaError(f"{ctx}: unknown staged file {f!r}")
    return f


def validate_source_file_bindings(
    entries: Sequence[Mapping[str, Any]],
    *,
    valid_files: set[str] | frozenset[str] | None = None,
    base_dir: Path | None = None,
    require_bindings: bool = False,
) -> None:
    """Validate source `file` bindings (allowing multiple merged URLs per file) and require coverage when enabled."""
    bound: set[str] = set()
    for idx, item in enumerate(entries):
        if item.get("file") is None:
            continue
        f = validate_source_file_path(item["file"], valid_files, base_dir=base_dir, ctx=f"sources.json entry[{idx}].file")
        bound.add(f)
    if require_bindings and valid_files:
        missing = sorted({p for p in valid_files if p == "observations.csv" or p.startswith("drivers/")} - bound)
        if missing:
            raise SchemaError(f"sources.json missing explicit 'file' binding(s): {missing}")


def _le(a: float | None, b: float | None) -> bool:
    return a is None or b is None or a <= b + 1e-12 * max(abs(a), abs(b))


def _parse_ev_bound(raw: Any, idx: int, col: str) -> float | None:
    s = str(raw).strip()
    if not s:
        return None
    bv = _try_parse_cell_float(s)
    if bv is None:
        raise SchemaError(f"literature_evidence.csv row {idx}: {col!r} must be finite numeric, got {s!r}")
    return bv


def validate_literature_evidence(csv_path: Path, *, required: bool = False) -> pd.DataFrame | None:
    """Validate structured Stage-1 literature_evidence.csv (no free-text columns allowed)."""
    p = Path(csv_path)
    if p.is_symlink():
        raise SchemaError(f"Symlink forbidden for literature_evidence.csv: {p}")
    if not p.exists():
        if required:
            raise SchemaError(f"Mandatory literature_evidence.csv missing: {p}")
        return None
    if not p.is_file():
        raise SchemaError(f"literature_evidence.csv must be a regular file: {p}")
    try:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise SchemaError(f"Failed reading literature_evidence.csv: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if set(df.columns) != set(LITERATURE_EVIDENCE_COLUMNS) or len(df.columns) != len(LITERATURE_EVIDENCE_COLUMNS):
        raise SchemaError(f"literature_evidence.csv must have exact columns {list(LITERATURE_EVIDENCE_COLUMNS)} (got {list(df.columns)})")
    if required and df.empty:
        raise SchemaError("literature_evidence.csv must contain at least 1 row")
    clean_rows: list[dict[str, Any]] = []
    seen_rows: set[tuple[Any, ...]] = set()
    for idx, row in df.iterrows():
        rec: dict[str, Any] = {c: str(row[c]).strip() for c in _EVIDENCE_TEXT_COLS}
        if "" in (rec["parameter"], rec["unit"], rec["source_url_or_doi"]):
            raise SchemaError(f"literature_evidence.csv row {idx}: missing required parameter/unit/source_url_or_doi")
        if not is_valid_evidence_ref(rec["source_url_or_doi"]):
            raise SchemaError(f"literature_evidence.csv row {idx}: invalid source_url_or_doi {rec['source_url_or_doi']!r}")
        val = _try_parse_cell_float(row["value"])
        if val is None:
            raise SchemaError(f"literature_evidence.csv row {idx}: 'value' must be finite numeric, got {row['value']!r}")
        lo, hi = _parse_ev_bound(row["low"], idx, "low"), _parse_ev_bound(row["high"], idx, "high")
        if not (_le(lo, val) and _le(val, hi) and _le(lo, hi)):
            raise SchemaError(f"literature_evidence.csv row {idx}: value {val} outside bounds ({lo}, {hi})")
        lo_out, hi_out = ("" if lo is None else lo), ("" if hi is None else hi)
        sig = (val, lo_out, hi_out, *(rec[c].lower() for c in _EVIDENCE_TEXT_COLS))
        if sig in seen_rows:
            raise SchemaError(f"literature_evidence.csv row {idx}: duplicate evidence row for {rec['parameter']!r}")
        seen_rows.add(sig)
        rec.update({"value": val, "low": lo_out, "high": hi_out})
        clean_rows.append(rec)
    return pd.DataFrame(clean_rows, columns=list(LITERATURE_EVIDENCE_COLUMNS))


def _clean_source_val(k: str, raw: Any) -> Any:
    if k == "vintage_year":
        return parse_vintage_year(raw, strict=False)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def sanitize_visible_sources(sources_doc: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Strip free-text retrieval notes and ancillary metadata from builder-visible sources.json."""
    entries = sources_doc.get("sources") if isinstance(sources_doc, Mapping) else None
    if not isinstance(entries, list):
        return {"sources": []}
    return {
        "sources": [
            {k: cv for k in STAGE1_VISIBLE_SOURCE_KEYS if (cv := _clean_source_val(k, item.get(k))) is not None}
            for item in entries
            if isinstance(item, Mapping)
        ]
    }


def check_driver_no_target_cols(driver_name: str, columns: Sequence[str], targets: Sequence[str]) -> None:
    """Reject any driver CSV whose columns overlap with declared/observed study targets."""
    t_lower = {str(t).strip().lower(): str(t) for t in targets if str(t).strip()}
    bad = [str(c) for c in columns if str(c).strip().lower() in t_lower]
    if bad:
        raise SchemaError(
            f"Driver CSV {driver_name!r} contains target column(s) {sorted(bad)} "
            "(driver files cannot carry study target series)"
        )


_PERIOD_INT_RE = re.compile(r"^\d+$|^\d{4}")


def _is_distinctive_holdout_val(val: float, period_ints: set[int]) -> bool:
    if not math.isfinite(val):
        return False
    av = abs(val)
    if abs(val - round(val)) < 1e-9:
        iv = int(round(av))
        return iv >= 100 and iv not in period_ints
    frac = f"{av:.8f}".rstrip("0").split(".", 1)[-1]
    return len(frac) >= 2 or av >= 10.0


def _fin_col_floats(df: pd.DataFrame, col: str) -> list[float]:
    if col not in df.columns:
        return []
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)].tolist()


def _collect_distinctive_holdout_values(
    holdout_df: pd.DataFrame,
    visible_df: pd.DataFrame,
    targets: Sequence[str],
) -> tuple[list[tuple[str, float]], set[int]]:
    period_ints: set[int] = set()
    for df in (visible_df, holdout_df):
        if "period" in df.columns:
            for raw_p in df["period"].tolist():
                if (m := _PERIOD_INT_RE.match(str(raw_p).strip())):
                    period_ints.add(int(m.group(0)))

    vis_vals = [x for col in targets for x in _fin_col_floats(visible_df, col)]
    distinctive: list[tuple[str, float]] = []
    seen_pairs: set[tuple[str, float]] = set()
    for col in targets:
        for v in _fin_col_floats(holdout_df, col):
            if not _is_distinctive_holdout_val(v, period_ints):
                continue
            if any(abs(v - vv) <= max(1e-9, 1e-6 * abs(v)) for vv in vis_vals):
                continue
            rk = (col, round(v, 8))
            if rk not in seen_pairs:
                seen_pairs.add(rk)
                distinctive.append((col, v))
    return distinctive, period_ints


_PROPOSAL_HOST_CONFIG_KEYS: frozenset[str] = frozenset({
    "discount_rate",
    "periods_per_year",
    "origin",
    "horizon",
    "holdout_origin",
    "holdout_horizon",
    "holdout_periods",
    "rolling_periods",
    "policy_horizon",
    "probe_horizon",
})


def strip_proposal_config_for_leak_scan(proposal_doc: Mapping[str, Any]) -> str:
    """Serialize study_proposal fields excluding validated host-generated numeric config defaults."""
    filtered = {k: v for k, v in proposal_doc.items() if str(k) not in _PROPOSAL_HOST_CONFIG_KEYS}
    return json.dumps(filtered, sort_keys=True, default=str)


def _match_holdout_val(val: float, hold_vals: Sequence[tuple[str, float]]) -> tuple[str, float] | None:
    for col, hv in hold_vals:
        if abs(val - hv) <= max(1e-9, 1e-6 * abs(hv)):
            return col, hv
    return None


def _scan_text_for_holdout_vals(
    fname: str,
    text: str,
    hold_vals: Sequence[tuple[str, float]],
) -> None:
    if not text or not hold_vals:
        return
    for m in _NUM_TOKEN_RE.finditer(text):
        raw_tok = m.group(1)
        has_comma = "," in raw_tok
        has_dot = "." in raw_tok
        try:
            t_val = float(raw_tok.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(t_val):
            continue
        if not has_comma and not has_dot and 1900.0 <= t_val <= 2100.0:
            continue
        if (hit := _match_holdout_val(t_val, hold_vals)) is not None:
            col, hv = hit
            raise SchemaError(
                f"Stage-1 holdout leak detected in builder-visible {fname}: "
                f"token {raw_tok!r} matches sealed holdout {col}={hv}"
            )


def _try_parse_cell_float(val: Any) -> float | None:
    return fin_float(val.strip().replace(",", "") if isinstance(val, str) else val)


def _scan_driver_holdout_leak(
    drv_name: str,
    ddf: pd.DataFrame,
    leak_ctx: tuple[Sequence[str], Sequence[tuple[str, float]], set[int], Any],
    h_by_ps: Mapping[tuple[Any, str], dict[str, float]],
    h_by_p: Mapping[Any, Sequence[tuple[str, dict[str, float]]]],
    has_h_s: bool,
) -> None:
    targets, hold_vals, period_ints, holdout_origin_cmp = leak_ctx
    non_key_cols = [c for c in ddf.columns if c not in _KEY_COLS]
    if hold_vals:
        t_set = set(targets)
        for dcol in non_key_cols:
            if not pd.api.types.is_numeric_dtype(ddf[dcol]):
                txt_vals = [str(v) for v in ddf[dcol].dropna().tolist() if _try_parse_cell_float(v) is None]
                if txt_vals:
                    _scan_text_for_holdout_vals(f"drivers/{drv_name}.csv:{dcol}", "\n".join(txt_vals), hold_vals)
            elif dcol in t_set:
                hits = {
                    hit for raw_v in ddf[dcol].tolist()
                    if (dv := _try_parse_cell_float(raw_v)) is not None and (hit := _match_holdout_val(dv, hold_vals)) is not None
                }
                if len(hits) >= 2:
                    raise SchemaError(
                        f"Stage-1 holdout leak detected in driver {drv_name!r}: column {dcol!r} matches {len(hits)} distinctive sealed holdout values"
                    )
    has_d_s = "stratum" in ddf.columns
    aligned_by_series: dict[str, list[tuple[Mapping[str, Any], dict[str, float]]]] = {}
    for raw_p, row in zip(ddf["period"].tolist(), ddf.to_dict("records")):
        _, ck = period_cmp_key(raw_p)
        if cmp_le_cross_calendar(ck, holdout_origin_cmp):
            continue
        st_key = str(row["stratum"]).strip() if (has_h_s and has_d_s) else None
        for st_lbl, tvals in iter_cross_calendar_matches(ck, st_key, h_by_ps, h_by_p):
            aligned_by_series.setdefault(st_lbl, []).append((row, tvals))
    if not aligned_by_series:
        return
    for dcol in non_key_cols:
        for tcol in targets:
            for _, pairs in aligned_by_series.items():
                matched_n = distinctive_n = numeric_n = 0
                for row, tvals in pairs:
                    dv, hv = _try_parse_cell_float(row[dcol]), tvals.get(tcol)
                    if dv is None or hv is None or not math.isfinite(hv):
                        continue
                    numeric_n += 1
                    if abs(dv - hv) <= max(1e-9, 1e-6 * abs(hv)):
                        matched_n += 1
                        if _is_distinctive_holdout_val(hv, period_ints):
                            distinctive_n += 1
                if distinctive_n >= 2 or (distinctive_n >= 1 and numeric_n > 0 and matched_n == numeric_n):
                    raise SchemaError(
                        f"Stage-1 holdout leak detected in realized driver {drv_name!r}: "
                        f"post-cutoff column {dcol!r} matches sealed holdout target {tcol!r}"
                    )


def scan_visible_for_holdout_leak(
    holdout_df: pd.DataFrame,
    visible_df: pd.DataFrame,
    targets: Sequence[str],
    visible_texts: Mapping[str, str],
    drivers: Mapping[str, pd.DataFrame],
    holdout_origin_cmp: Any,
    *,
    evidence_df: pd.DataFrame | None = None,
) -> None:
    """Scan all builder-visible text artifacts, literature_evidence.csv, and realized drivers for sealed holdout values."""
    hold_vals, period_ints = _collect_distinctive_holdout_values(holdout_df, visible_df, targets)

    # 1. Text scan across builder-visible metadata files (sources.json, study_proposal.yaml, etc.)
    if hold_vals:
        for fname, text in sorted(visible_texts.items()):
            _scan_text_for_holdout_vals(fname, text, hold_vals)
        # 1b. Scan structured literature_evidence.csv (text + numeric cells)
        if evidence_df is not None and not evidence_df.empty:
            for col in _EVIDENCE_TEXT_COLS:
                if col in evidence_df.columns:
                    txt = "\n".join(str(v) for v in evidence_df[col].tolist() if str(v).strip())
                    _scan_text_for_holdout_vals(f"literature_evidence.csv:{col}", txt, hold_vals)
            for col in _EVIDENCE_NUM_COLS:
                if col not in evidence_df.columns:
                    continue
                for raw_v in evidence_df[col].tolist():
                    ev_val = _try_parse_cell_float(raw_v)
                    if ev_val is not None and (hit := _match_holdout_val(ev_val, hold_vals)) is not None:
                        tcol, hv = hit
                        raise SchemaError(
                            f"Stage-1 holdout leak detected in builder-visible literature_evidence.csv:{col}: "
                            f"value {raw_v!r} matches sealed holdout {tcol}={hv}"
                        )

    # 2. Scan driver string/text cells + aligned post-cutoff numeric cells (stratified or unstratified, mixed-dtype safe)
    if not drivers or holdout_df.empty:
        return
    h_by_ps: dict[tuple[Any, str], dict[str, float]] = {}
    h_by_p: dict[Any, list[tuple[str, dict[str, float]]]] = {}
    has_h_s = "stratum" in holdout_df.columns
    for raw_p, row in zip(holdout_df["period"].tolist(), holdout_df.to_dict("records")):
        _, ck = period_cmp_key(raw_p)
        tvals = {col: float(row[col]) for col in targets if col in holdout_df.columns}
        st_lbl = str(row["stratum"]).strip() if has_h_s else ""
        if has_h_s:
            h_by_ps[(ck, st_lbl)] = tvals
        h_by_p.setdefault(ck, []).append((st_lbl, tvals))

    leak_ctx = (targets, hold_vals, period_ints, holdout_origin_cmp)
    for drv_name, ddf in sorted(drivers.items()):
        if not ddf.empty and "period" in ddf.columns:
            _scan_driver_holdout_leak(drv_name, ddf, leak_ctx, h_by_ps, h_by_p, has_h_s)


# ---------------------------------------------------------------------------
# #598: Host CEA Cost Selection, Health Direction, & Pre-Origin Filtering
# ---------------------------------------------------------------------------

_BENEFIT_INV_TOKS: frozenset[str] = frozenset({"averted", "avoided", "prevented", "saved", "reduced", "reduction"})
_BURDEN_PHRASES: tuple[str, ...] = (
    "disability_adjusted_life_year", "years_of_life_lost", "years_lived_with_disability",
    "life_years_lost", "life_year_lost", "life_years_loss", "life_year_loss",
    "qalys_lost", "qaly_lost", "qalys_loss", "qaly_loss", "health_loss",
)
_BENEFIT_PHRASES: tuple[str, ...] = (
    "infection_free", "disease_free", "event_free", "symptom_free", "progression_free", "relapse_free",
    "quality_adjusted_life_year", "healthy_life_year", "healthy_year",
    "life_years_gained", "life_year_gained", "qalys_gained", "qaly_gained", "life_years_saved", "qalys_saved",
)
_BURDEN_TOKS: frozenset[str] = frozenset({
    "lost", "loss", "daly", "dalys", "yll", "yld", "death", "deaths", "mortality", "burden",
    "case", "cases", "infection", "infections", "hosp", "hospitalization", "hospitalizations",
    "incidence", "prevalence", "morbidity", "fatality",
})
_BENEFIT_GAIN_TOKS: frozenset[str] = frozenset({"gain", "gained", "benefit", "benefits"})
_TOTAL_ID_CORE_TOKS: frozenset[str] = frozenset({"total", "net", "overall"})
_TOTAL_ID_COST_TOKS: frozenset[str] = frozenset({"cost", "costs", "spend", "spending", "expenditure"})
_TOTAL_ID_MOD_TOKS: frozenset[str] = frozenset({
    "total", "net", "overall", "gross", "cost", "costs", "spend", "spending", "expenditure",
    "payer", "societal", "health", "healthcare", "system", "public", "program", "programme",
    "direct", "indirect", "annual", "cumulative", "discounted", "undiscounted", "disc", "undisc",
    "usd", "int", "real", "nominal", "economic", "budget", "fiscal", "govt", "government",
})
_DISC_STEM_TOKS: frozenset[str] = frozenset({"discounted", "undiscounted", "disc", "undisc"})


def resolve_health_direction(target: TargetSpec) -> bool | None:
    """Return True if higher is better (benefit), False if lower is better (burden), None if ambiguous."""
    explicit = getattr(target, "health_direction", None)
    if explicit in ("benefit", "burden"):
        return explicit == "benefit"
    low = re.sub(r"[^a-z0-9]+", "_", target.target_id.strip().lower()).strip("_")
    toks = set(filter(None, low.split("_")))
    has_inv = bool(toks & _BENEFIT_INV_TOKS)
    if any(p in low for p in _BURDEN_PHRASES) or bool(toks & {"daly", "dalys", "yll", "yld"}):
        return has_inv
    if any(p in low for p in _BENEFIT_PHRASES):
        return None if (toks & {"lost", "loss", "burden"}) else True
    has_ben_base = "life_year" in low or "life_years" in low or bool(toks & {"qaly", "qalys", "lyg"})
    has_burden, has_gain = bool(toks & _BURDEN_TOKS), bool(toks & _BENEFIT_GAIN_TOKS)
    if has_inv and (has_burden or has_ben_base or not (toks & {"lost", "loss"})):
        return True
    if not has_burden and (has_ben_base or has_gain):
        return True
    return False if (has_burden and not has_ben_base and not has_gain) else None


def _cost_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {t for t in re.split(r"[^a-z0-9]+", text.strip().lower()) if t}


def _is_unambiguous_total_cost(target: TargetSpec) -> bool:
    id_toks = _cost_tokens(target.target_id)
    if not (id_toks & _TOTAL_ID_CORE_TOKS) or not (id_toks & _TOTAL_ID_COST_TOKS):
        return False
    return all(tok in _TOTAL_ID_MOD_TOKS or re.fullmatch(r"(?:usd)?\d{4}", tok) for tok in id_toks)


def _cost_stem(target: TargetSpec) -> tuple[str, ...]:
    return tuple(t for t in re.split(r"[^a-z0-9]+", target.target_id.strip().lower()) if t and t not in _DISC_STEM_TOKS)


def _is_discounted_cost(target: TargetSpec) -> bool:
    return "discounted" in _cost_tokens(target.cost_basis)


def _cea_fail(msg: str, lkey: str = "") -> list[Violation]:
    subj = f"cea:cost_selection:{lkey}" if lkey else "cea:cost_selection"
    return [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, subj, msg)]


def _select_lever_cost_cols(lkey: str, cands: Sequence[TargetSpec]) -> tuple[list[str], list[Violation]]:
    explicit_comps = [t for t in cands if getattr(t, "cost_role", None) == "component"]
    unroled = [t for t in cands if getattr(t, "cost_role", None) is None]
    if explicit_comps:
        if any("net" in _cost_tokens(t.cost_basis) for t in unroled):
            return [], _cea_fail(f"ambiguous mix of explicit component and net cost for lever {lkey}: {[t.target_id for t in cands]}", lkey)
        comp_stems = {_cost_stem(t) for t in explicit_comps}
        if extra := [t for t in unroled if _cost_stem(t) not in comp_stems]:
            msg = f"unroled lever cost(s) {[t.target_id for t in extra]} alongside explicit cost_role='component'; declare cost_role on all"
            return [], _cea_fail(msg, lkey)
        return [t.target_id for t in explicit_comps], []
    net_c = [t for t in unroled if "net" in _cost_tokens(t.cost_basis)]
    if net_c:
        use_n = [t for t in net_c if not _is_discounted_cost(t)] or net_c
        if len(use_n) > 1:
            return [], _cea_fail(f"multiple net costs for lever {lkey}: {[t.target_id for t in use_n]}", lkey)
        return [use_n[0].target_id], []
    by_stem: dict[tuple[str, ...], list[TargetSpec]] = {}
    for t in unroled:
        by_stem.setdefault(_cost_stem(t), []).append(t)
    if any(not _is_discounted_cost(t) for t in unroled) and any(all(_is_discounted_cost(t) for t in grp) for grp in by_stem.values()):
        msg = f"mixed undiscounted/discounted gross costs {[t.target_id for t in unroled]} for lever {lkey}; declare cost_role='component'"
        return [], _cea_fail(msg, lkey)
    chosen: list[str] = []
    for grp in by_stem.values():
        chosen.extend(t.target_id for t in ([x for x in grp if not _is_discounted_cost(x)] or grp))
    return chosen, []


def select_cea_cost_cols(
    targets: Sequence[TargetSpec],
    avail: set[str],
) -> tuple[list[str], str, list[Violation]]:
    """Select CEA cost column(s) without dropping lever costs or double-counting totals; fail closed on ambiguity."""
    cost_ts = [t for t in targets if t.kind == "cost_flow" and t.target_id in avail]
    if not cost_ts:
        return [], "", []
    perspectives = sorted({t.perspective for t in cost_ts}, key=lambda x: str(x or ""))
    persp = "payer" if "payer" in perspectives else perspectives[0]
    scoped = [t for t in cost_ts if t.perspective == persp]
    unattached = [t for t in scoped if t.lever_id is None and t.lever_priced_id is None]
    attached = [t for t in scoped if t.lever_id is not None or t.lever_priced_id is not None]

    # 1. Explicit cost_role == "total" takes precedence (fail closed if >1 total in same perspective)
    explicit_totals = [t for t in scoped if getattr(t, "cost_role", None) == "total"]
    if explicit_totals:
        if len(explicit_totals) > 1:
            return [], "", _cea_fail(f"multiple cost_role='total' targets: {[t.target_id for t in explicit_totals]}")
        return [explicit_totals[0].target_id], explicit_totals[0].target_id, []

    # 2. Check unattached columns when no explicit total is declared
    comp_unattached: list[TargetSpec] = []
    inferred_totals: list[TargetSpec] = []
    ambiguous_unattached: list[TargetSpec] = []
    for t in unattached:
        if getattr(t, "cost_role", None) == "component":
            comp_unattached.append(t)
        elif _is_unambiguous_total_cost(t):
            inferred_totals.append(t)
        else:
            ambiguous_unattached.append(t)

    if inferred_totals:
        if len(inferred_totals) > 1:
            undisc = [t for t in inferred_totals if not _is_discounted_cost(t)]
            net_only = [t for t in (undisc or inferred_totals) if "net" in _cost_tokens(f"{t.cost_basis or ''} {t.target_id}")]
            picked = net_only if len(net_only) == 1 else undisc
            if len(picked) == 1:
                return [picked[0].target_id], picked[0].target_id, []
            return [], "", _cea_fail(f"ambiguous total cost targets {[t.target_id for t in inferred_totals]}; declare cost_role='total'")
        return [inferred_totals[0].target_id], inferred_totals[0].target_id, []

    if ambiguous_unattached:
        if not attached and not comp_unattached and len(ambiguous_unattached) == 1:
            return [ambiguous_unattached[0].target_id], ambiguous_unattached[0].target_id, []
        ids = [t.target_id for t in ambiguous_unattached]
        return [], "", _cea_fail(
            f"ambiguous unattached cost target(s) {ids} alongside other cost_flow targets; "
            "declare cost_role='total' or cost_role='component' in manifest"
        )

    # 3. Sum unattached component costs + ALL non-redundant per-lever costs
    chosen_ids: list[str] = [t.target_id for t in comp_unattached]
    by_lever: dict[str, list[TargetSpec]] = {}
    for t in attached:
        by_lever.setdefault(str(t.lever_id or t.lever_priced_id), []).append(t)
    for lkey in sorted(by_lever):
        l_ids, l_viols = _select_lever_cost_cols(lkey, by_lever[lkey])
        if l_viols:
            return [], "", l_viols
        chosen_ids.extend(l_ids)
    return chosen_ids, "+".join(chosen_ids), []


def filter_scenarios_after_origin(
    scen_df: pd.DataFrame,
    origin: Any,
) -> tuple[pd.DataFrame | None, list[Violation]]:
    """Filter scenario rows strictly to period > origin before horizon collapse and discounting."""
    if origin is None or scen_df.empty or "period" not in scen_df.columns:
        return scen_df, []
    try:
        o_kind, o_cmp = period_cmp_key(origin)
    except Exception as exc:
        return None, [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:origin", f"invalid origin {origin!r}: {exc}")]
    keep: list[bool] = []
    for raw_p in scen_df["period"].tolist():
        try:
            p_kind, p_cmp = period_cmp_key(raw_p)
        except Exception as exc:
            return None, [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:origin", f"invalid scenario period {raw_p!r}: {exc}")]
        cross_iso = o_kind.startswith("iso:") and p_kind.startswith("iso:")
        if not cross_iso and p_kind != o_kind:
            return None, [
                fail_v(
                    FailureCode.SCHEMA_VALIDATION_ERROR,
                    "scenarios:origin",
                    f"scenario period kind {p_kind!r} incompatible with origin kind {o_kind!r}",
                )
            ]
        keep.append(p_cmp > o_cmp)
    filtered = scen_df.loc[keep].copy()
    if filtered.empty:
        return None, [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:origin", f"no scenario rows strictly after origin {origin!r}")]
    return filtered, []


# ---------------------------------------------------------------------------
# #599: Host-Authored reproduce.py Canonical Exclusion & Unscored Look Release
# ---------------------------------------------------------------------------

_PREV_HOST_REPRODUCE_TEMPLATE = '''#!/usr/bin/env python3
"""Deterministic v5 DMB reproduction verifier (never accesses holdout vaults)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
PREFLIGHT_FLAGS = {preflight_flags!r}


def _check_regular(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"Missing or symlinked {{label}}: {{path}}")


def main() -> int:
    manifest = APP_DIR / "output" / "manifest.yaml"
    answer = APP_DIR / "output" / "answer.json"
    scenarios = APP_DIR / "output" / "scenarios.csv"
    _check_regular(manifest, "manifest.yaml")
    cmd = [sys.executable, "-m", "v3.host_runner", "preflight", str(APP_DIR), "--smoke", *PREFLIGHT_FLAGS]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    _check_regular(answer, "answer.json")
    _check_regular(scenarios, "scenarios.csv")
    parsed = json.loads(answer.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or parsed.get("pipeline") != "v5":
        raise SystemExit("Invalid v5 output/answer.json payload")
    print(f"[reproduce] ok verdict={{parsed.get('verdict')}} state={{parsed.get('final_state')}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

HOST_REPRODUCE_TEMPLATE = '''#!/usr/bin/env python3
"""Deterministic v5 DMB offline reproduction verifier (never accesses holdout vaults)."""
from __future__ import annotations

import calendar
import csv
import datetime as dt
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

APP_DIR = Path(__file__).resolve().parents[1]
PREFLIGHT_FLAGS = {preflight_flags!r}
_ISO_Y = re.compile(r"^(\\d{{4}})$")
_ISO_YM = re.compile(r"^(\\d{{4}})-(0[1-9]|1[0-2])$")
_ISO_YMD = re.compile(r"^(\\d{{4}})-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])$")
_ISO_W = re.compile(r"^(\\d{{4}})-W(0[1-9]|[1-4]\\d|5[0-3])$")


def _check_regular(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"Missing or symlinked {{label}}: {{path}}")


def _read_visible_observations(data_dir: Path) -> pd.DataFrame:
    obs_csv = data_dir / "observations.csv"
    if obs_csv.is_file() and not obs_csv.is_symlink():
        return pd.read_csv(obs_csv, dtype={{"stratum": str}})
    return pd.DataFrame({{"period": []}})


def _parse_period(val):
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return ("int", int(val))
    if isinstance(val, (float, np.floating)) and not isinstance(val, bool):
        return ("float", float(val))
    s = str(val).strip()
    if m := _ISO_YMD.match(s):
        d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return ("iso:D", (d, d))
    if m := _ISO_YM.match(s):
        y, mo = int(m.group(1)), int(m.group(2))
        return ("iso:M", (dt.date(y, mo, 1), dt.date(y, mo, calendar.monthrange(y, mo)[1])))
    if m := _ISO_W.match(s):
        y, w = int(m.group(1)), int(m.group(2))
        return ("iso:W", (dt.date.fromisocalendar(y, w, 1), dt.date.fromisocalendar(y, w, 7)))
    if m := _ISO_Y.match(s):
        y = int(m.group(1))
        return ("iso:Y", (dt.date(y, 1, 1), dt.date(y, 12, 31)))
    try:
        fv = float(s)
        return ("int", int(fv)) if fv.is_integer() and "." not in s else ("float", fv)
    except ValueError:
        return ("str", s)


def _cmp_key(kind, key):
    return key[1] if kind.startswith("iso:") else key


def _period_ord_key(val):
    k, v = _parse_period(val)
    return (0, float(v)) if k in ("int", "float") else ((1, v[1]) if k.startswith("iso:") else (2, str(v)))


def _elapsed_years(periods, ppy):
    parsed = [_parse_period(p) for p in periods]
    if not parsed:
        return np.array([], dtype=float)
    k0, v0 = parsed[0]
    out = []
    for k, v in parsed:
        if k0 in ("int", "float") and k in ("int", "float"):
            out.append(max(0.0, (float(v) - float(v0)) / ppy))
        elif k0 == "iso:Y" and k == "iso:Y":
            out.append(max(0.0, float(v[0].year - v0[0].year)))
        elif k0 == "iso:M" and k == "iso:M":
            out.append(max(0.0, (v[0].year - v0[0].year) + (v[0].month - v0[0].month) / 12.0))
        elif k0 in ("iso:D", "iso:W") and k in ("iso:D", "iso:W"):
            out.append(max(0.0, (v[0] - v0[0]).days / 365.25))
        else:
            out.append(max(0.0, float(len(out)) / ppy))
    return np.array(out, dtype=float)


def _infer_pre_period(periods):
    ordered = sorted(set(periods), key=_period_ord_key)
    first = ordered[0]
    k, v = _parse_period(first)
    if k == "int":
        return int(v) - 1
    if k == "float":
        step = (float(_parse_period(ordered[1])[1]) - float(v)) if len(ordered) >= 2 else 1.0
        return float(v) - (step if step > 0.0 else 1.0)
    if k == "iso:Y":
        return f"{{v[0].year - 1:04d}}"
    if k == "iso:M":
        return f"{{v[0].year - 1:04d}}-12" if v[0].month == 1 else f"{{v[0].year:04d}}-{{v[0].month - 1:02d}}"
    if k == "iso:D":
        return (v[0] - dt.timedelta(days=1)).isoformat()
    if k == "iso:W":
        iso = (v[0] - dt.timedelta(days=7)).isocalendar()
        return f"{{iso.year:04d}}-W{{iso.week:02d}}"
    return first


def _period_span(periods):
    ordered = sorted(set(periods), key=_period_ord_key)
    if len(ordered) <= 1:
        return len(ordered)
    k0, v0 = _parse_period(ordered[0])
    _, v1 = _parse_period(ordered[-1])
    if k0 == "int":
        return max(len(ordered), int(v1) - int(v0) + 1)
    if k0 == "iso:Y":
        return max(len(ordered), (v1[0].year - v0[0].year) + 1)
    if k0 == "iso:M":
        return max(len(ordered), (v1[0].year - v0[0].year) * 12 + (v1[0].month - v0[0].month) + 1)
    return len(ordered)


class _SimpleHostData:
    def __init__(self, obs_df, drivers, driver_mode="frozen_at_origin", allowed_realized_drivers=None):
        self.observations = obs_df
        self.exogenous_drivers = drivers
        self.driver_mode = driver_mode
        self.allowed_realized_drivers = allowed_realized_drivers

    def slice_for_origin(self, origin):
        ok, ov = _parse_period(origin)
        oc = _cmp_key(ok, ov)

        def _cal_end(k, v):
            if k.startswith("iso:"):
                return v[1]
            return dt.date(int(v), 12, 31) if (k == "int" and 1800 <= int(v) <= 2200) else None

        oe = _cal_end(ok, ov)

        def _filt(df, allow_cross):
            if df.empty or "period" not in df.columns:
                return df.copy()
            t_kind, keep = None, []
            for p in df["period"].tolist():
                pk, pv = _parse_period(p)
                if t_kind is None:
                    t_kind = pk
                elif pk != t_kind:
                    raise ValueError(f"Mixed period granularities {{t_kind!r}} and {{pk!r}}")
                if pk == ok:
                    keep.append(_cmp_key(pk, pv) <= oc)
                elif allow_cross and oe is not None and (pe := _cal_end(pk, pv)) is not None:
                    keep.append(pe <= oe)
                else:
                    raise ValueError(f"Incompatible period kind {{pk!r}} vs origin {{ok!r}}")
            return df.loc[keep].copy()

        obs = _filt(self.observations, False)
        drvs = {{}}
        for k, ddf in (self.exogenous_drivers or {{}}).items():
            allow = self.driver_mode == "realized_exogenous" and (
                self.allowed_realized_drivers is None or k in self.allowed_realized_drivers
            )
            drvs[k] = ddf.copy() if allow else _filt(ddf, True)
        return _SimpleHostData(obs, drvs, self.driver_mode, self.allowed_realized_drivers)


def _slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_")


def _put_scalar(scalars, used_raw, base_name, raw_id, entry):
    base = _slug(base_name)
    key, salt = base, 0
    while key in used_raw and used_raw[key] != raw_id:
        tag = f"{{raw_id}}\\x00{{salt}}" if salt else raw_id
        key = f"{{base}}_h{{hashlib.sha256(tag.encode('utf-8')).hexdigest()[:6]}}"
        salt += 1
    used_raw[key] = raw_id
    scalars[key] = entry


def _eff_frontier(names, costs, effects, tol=1e-12):
    n = len(names)
    c, e = np.asarray(costs, dtype=float), np.asarray(effects, dtype=float)
    order = sorted(range(n), key=lambda i: (c[i], -e[i]))
    strict_dom, survivors = set(), []
    best_e, best_c = -float("inf"), float("inf")
    for i in order:
        tie = bool(survivors) and abs(c[i] - best_c) <= tol and abs(e[i] - best_e) <= tol
        if survivors and (e[i] <= best_e + tol) and not tie:
            strict_dom.add(i)
        else:
            survivors.append(i)
            if not tie:
                best_e, best_c = float(e[i]), float(c[i])
    groups = []
    for idx in survivors:
        if groups and abs(c[idx] - c[groups[-1][0]]) <= tol and abs(e[idx] - e[groups[-1][0]]) <= tol:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    hull, ext_dom = [], set()
    for grp in groups:
        idx = grp[0]
        while len(hull) >= 2:
            a, b = hull[-2][0], hull[-1][0]
            if (c[b] - c[a]) / max(e[b] - e[a], tol) >= (c[idx] - c[b]) / max(e[idx] - e[b], tol) - tol:
                ext_dom.update(hull.pop())
            else:
                break
        hull.append(grp)
    hpos = {{idx: pos for pos, grp in enumerate(hull) for idx in grp}}
    out = []
    for i in order:
        if i in strict_dom or i in ext_dom:
            continue
        pos = hpos[i]
        if pos == 0:
            out.append((str(names[i]), 0.0, 0.0, None))
        else:
            p = hull[pos - 1][0]
            ic, ie = float(c[i] - c[p]), float(e[i] - e[p])
            out.append((str(names[i]), ic, ie, float(ic / ie) if ie > tol else None))
    return out


def _load_iface(app_dir: Path):
    root_s = str(app_dir.resolve())
    if sys.path[:1] != [root_s]:
        sys.path.insert(0, root_s)
    for k in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
        del sys.modules[k]
    mod = importlib.import_module("model.interface")
    fb = getattr(mod, "forecast_batch", None)
    if callable(fb):
        return fb
    f1 = getattr(mod, "forecast", None)
    if not callable(f1):
        raise SystemExit("model/interface.py missing callable forecast_batch or forecast")

    def _wrapped(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
        parts = []
        for did, row in draws.reset_index(drop=True).iterrows():
            dmap = row.to_dict()
            for sc in scenarios:
                for sd in seeds:
                    df = f1(dmap, data, origin=origin, horizon=horizon, scenario=sc, seed=sd, overrides=overrides)
                    df = df.copy()
                    df["scenario"], df["draw_id"], df["seed"] = sc, int(did), int(sd)
                    parts.append(df)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    return _wrapped


def _load_draws_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={{"hypothesis_id": str}}, float_precision="round_trip")


def _collapse_for_obs(p_df: pd.DataFrame, obs_df: pd.DataFrame, t_cols: list[str]) -> pd.DataFrame:
    if "stratum" not in p_df.columns or "stratum" in obs_df.columns:
        return p_df
    gcols = [c for c in ("scenario", "draw_id", "seed", "period") if c in p_df.columns] or ["period"]
    return p_df.groupby(gcols, sort=False, as_index=False)[t_cols].sum()


def _append_cal_rows(cal_rows, sp_name, p_df, sub_o, t_cols):
    if sub_o.empty or not t_cols or p_df.empty:
        return
    p_use = _collapse_for_obs(p_df, sub_o, t_cols)
    has_s = "stratum" in sub_o.columns and "stratum" in p_use.columns
    for _, orow in sub_o.iterrows():
        per = orow["period"]
        p_sub = p_use.loc[p_use["period"] == per]
        if has_s:
            p_sub = p_sub.loc[p_sub["stratum"].astype(str) == str(orow["stratum"])]
        if p_sub.empty:
            continue
        for col in t_cols:
            vals = p_sub[col].to_numpy(dtype=float)
            obs_v = float(orow[col])
            if not (math.isfinite(obs_v) and np.isfinite(vals).all()):
                raise SystemExit(f"Non-finite calibration forecast for {{sp_name}}:{{col}}")
            cal_rows.append({{
                "split": sp_name, "period": per,
                "stratum": str(orow["stratum"]) if has_s else "",
                "metric": col, "observed": obs_v,
                "modeled": float(np.median(vals)),
                "ci_low": float(np.quantile(vals, 0.025)), "ci_high": float(np.quantile(vals, 0.975)),
            }})


def _run_standalone_repro(app_dir: Path, out_dir: Path, data_dir: Path) -> dict:
    repro_dir = app_dir / "model" / "_dmb_repro"
    cfg = json.loads((repro_dir / "repro_config.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(cfg.get("answer_meta") or {{}})
    base_ans = {{k: v for k, v in meta.items() if k != "host_decision_meta"}}
    scen_hdr = ["scenario", "metric", "target_id", "point", "ci_low", "ci_high", "units_or_kind"]
    cal_hdr = ["split", "period", "stratum", "metric", "observed", "modeled", "ci_low", "ci_high"]
    if not cfg.get("published", False):
        (out_dir / "scenarios.csv").write_text(",".join(scen_hdr) + "\\n", encoding="utf-8")
        (out_dir / "calibration_fit.csv").write_text(",".join(cal_hdr) + "\\n", encoding="utf-8")
        ans = {{**base_ans, "scenarios": {{}}, "scalar_outputs": {{}}}}
        (out_dir / "answer.json").write_text(json.dumps(ans, indent=2, sort_keys=True, allow_nan=False) + "\\n", encoding="utf-8")
        return ans

    obs_df = _read_visible_observations(data_dir)
    drivers = {{}}
    drv_dir = data_dir / "drivers"
    if drv_dir.is_dir():
        for dp in sorted(drv_dir.glob("*.csv")):
            if dp.is_file() and not dp.is_symlink():
                drivers[dp.stem] = pd.read_csv(dp, dtype={{"stratum": str}})
    allow_raw = cfg.get("allowed_realized_drivers")
    allow = frozenset(str(x) for x in allow_raw) if isinstance(allow_raw, list) else None
    hd = _SimpleHostData(obs_df, drivers, str(cfg.get("driver_mode") or "frozen_at_origin"), allow)
    h_origin = cfg.get("holdout_origin", 0)
    h_hor = int(cfg.get("holdout_horizon") or 1)
    base_sc = str(cfg.get("baseline_scenario") or "baseline")
    scens = tuple(dict.fromkeys([base_sc, *(str(s) for s in (cfg.get("scenarios") or ()))]))
    sliced = hd if (obs_df.empty and not drivers) else hd.slice_for_origin(h_origin)
    draws = _load_draws_csv(repro_dir / "draws.csv")
    man = yaml.safe_load((repro_dir / "manifest.yaml").read_text(encoding="utf-8")) or {{}}
    runner = _load_iface(app_dir)
    raw_df = runner(draws, sliced, origin=h_origin, horizon=h_hor, scenarios=scens, seeds=(0,), overrides=None)
    if raw_df.empty:
        raise SystemExit("Offline reproduction produced empty scenario forecast")
    if "period" in raw_df.columns and h_origin is not None:
        raw_df = raw_df.loc[[_period_ord_key(v) > _period_ord_key(h_origin) for v in raw_df["period"].tolist()]].copy()
    targets = sorted(
        [t for t in (man.get("targets") or []) if isinstance(t, dict) and t.get("target_id") in raw_df.columns],
        key=lambda t: str(t["target_id"]),
    )
    if raw_df.empty or not targets:
        raise SystemExit("Offline reproduction produced no post-origin target forecasts")
    for t in targets:
        if not np.isfinite(raw_df[t["target_id"]].to_numpy(dtype=float)).all():
            raise SystemExit(f"Non-finite forecast values in scenario target {{t['target_id']}}")
    dr_raw, ppy_raw = cfg.get("discount_rate"), cfg.get("periods_per_year")
    dr = 0.03 if dr_raw is None else float(dr_raw)
    ppy = 1.0 if (ppy_raw is None or float(ppy_raw) <= 0.0) else float(ppy_raw)
    has_s = "stratum" in raw_df.columns
    gcols = ["scenario", "draw_id"] + (["seed"] if "seed" in raw_df.columns else [])
    u_rows, d_rows = [], []

    def _t_red(t):
        if t.get("conservation_role") == "min_state":
            return "min"
        if t.get("aggregation"):
            return str(t["aggregation"])
        k = str(t.get("kind") or "")
        return "mean" if k == "event_metric" else ("last" if k == "observable" else "sum")

    def _t_sagg(t):
        if not isinstance(t, dict):
            return "mean"
        if t.get("conservation_role") == "min_state":
            return "min"
        if str(t.get("kind") or "") in ("health_flow", "resource_flow", "cost_flow") or t.get("aggregation") == "sum":
            return "sum"
        return "mean"

    def _r_ser(vals, red):
        if red == "min":
            return float(np.min(vals))
        if red in ("last", "snapshot"):
            return float(vals[-1])
        return float(np.mean(vals)) if red == "mean" else float(np.sum(vals))

    def _h_dir(t):
        ex = t.get("health_direction")
        if ex == "benefit":
            return True
        if ex == "burden":
            return False
        low = re.sub(r"[^a-z0-9]+", "_", str(t.get("target_id") or "").strip().lower()).strip("_")
        toks = set(low.split("_")) if low else set()
        inv = bool(toks & {{"averted", "prevented", "saved", "avoided", "reduced", "reduction"}})
        bur_ph = ("years_of_life_lost", "life_years_lost", "years_lived_with_disability")
        ben_ph = ("life_years_gained", "life_years_saved", "qalys_gained")
        if any(p in low for p in bur_ph) or bool(toks & {{"daly", "dalys", "yll", "yld"}}):
            return True if inv else False
        if any(p in low for p in ben_ph):
            return None if (toks & {{"lost", "loss", "burden"}}) else True
        ben_b = "life_year" in low or "life_years" in low or bool(toks & {{"qaly", "qalys", "lyg"}})
        bur_toks = {{
            "death", "deaths", "mortality", "case", "cases", "infection", "infections",
            "incidence", "hospitalization", "hospitalizations", "hosp", "burden", "loss", "lost",
        }}
        bur = bool(toks & bur_toks)
        gain = bool(toks & {{"gain", "gained", "benefit"}})
        if inv and (bur or ben_b or not (toks & {{"lost", "loss"}})):
            return True
        if ben_b and not bur:
            return True
        if bur and not ben_b and not gain:
            return False
        if gain and not bur:
            return True
        return None

    def _est_pkey(val):
        k, v = _parse_period(val)
        if k == "str":
            raise ValueError(f"invalid period {{val!r}}")
        return ("num", float(v)) if k in ("int", "float") else (k, _cmp_key(k, v))

    for kvals, grp in raw_df.groupby(gcols, sort=False):
        k_t = kvals if isinstance(kvals, tuple) else (kvals,)
        base_r = dict(zip(gcols, k_t))
        reds = {{t["target_id"]: _t_red(t) for t in targets}}
        saggs = {{t["target_id"]: _t_sagg(t) for t in targets}}
        by_p = grp.groupby("period", sort=False).agg(saggs).reset_index() if has_s else grp
        order = sorted(range(len(by_p)), key=lambda i: _period_ord_key(by_p["period"].iloc[i]))
        ordered = by_p.iloc[order]
        dvec = np.power(1.0 + dr, -_elapsed_years(ordered["period"].tolist(), ppy))
        ur, dr_row = dict(base_r), dict(base_r)
        for t in targets:
            tid, kind = t["target_id"], str(t.get("kind") or "")
            vals = ordered[tid].to_numpy(dtype=float)
            red = reds[tid]
            uv = _r_ser(vals, red)
            already = "discounted" in str(t.get("cost_basis") or "").lower().split("_")
            use_d = red == "sum" and kind in ("cost_flow", "health_flow") and not already and dr != 0.0
            ur[tid], dr_row[tid] = uv, (float(np.dot(vals, dvec)) if use_d else uv)
        u_rows.append(ur)
        d_rows.append(dr_row)
    udf, ddf = pd.DataFrame(u_rows), pd.DataFrame(d_rows)
    s_out_rows, scen_map, scalars, used_raw = [], {{}}, {{}}, {{}}
    _skip_k = frozenset({{"conservation", "resource_flow"}})
    _skip_t = frozenset({{"min_state", "ledger_residual"}})
    is_wh = str(base_ans.get("verdict") or "") == "WITHHELD"
    sc_list = sorted(str(s) for s in udf["scenario"].unique())

    def _add_srow(sc, tid, vals, kind, *, to_map=True, to_scal=True):
        pt, lo, hi = float(np.median(vals)), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
        if not (math.isfinite(pt) and math.isfinite(lo) and math.isfinite(hi)):
            raise SystemExit(f"Non-finite quantile for {{sc}}:{{tid}}")
        s_out_rows.append({{
            "scenario": sc, "metric": tid, "target_id": tid,
            "point": pt, "ci_low": lo, "ci_high": hi, "units_or_kind": kind,
        }})
        if to_map:
            scen_map.setdefault(sc, {{}})[tid] = {{"point": pt, "ci_low": lo, "ci_high": hi, "units_or_kind": kind}}
        if to_scal and kind not in _skip_k and tid not in _skip_t:
            ent = {{"point": pt, "ci_low": lo, "ci_high": hi, "unit": kind}}
            _put_scalar(scalars, used_raw, f"{{sc}}_{{tid}}", f"scen:{{sc}}\\x00{{tid}}", ent)
        return pt, lo, hi

    if base_sc in sc_list:
        dkeys = ["draw_id"] + (["seed"] if "seed" in udf.columns else [])
        ex_tids = {{t["target_id"] for t in targets}}
        seen_c = set()
        bdf = udf.loc[udf["scenario"] == base_sc].set_index(dkeys)
        for t in targets:
            if t.get("kind") != "health_flow" and not (t.get("kind") == "observable" and t.get("health_direction")):
                continue
            hi_b = _h_dir(t)
            if hi_b is None:
                continue
            tid = t["target_id"]
            dn = f"incremental_{{tid}}" if hi_b else f"{{tid}}_averted_net"
            pn = f"{{tid}}_pct_change" if hi_b else f"{{tid}}_pct_reduction_net"
            for cn in (dn, pn):
                if cn in seen_c:
                    raise RuntimeError(f"Colliding default contrast name: {{cn!r}}")
                seen_c.add(cn)
            dk = "contrast_incremental" if hi_b else "contrast_averted"
            pk = "contrast_pct_change" if hi_b else "contrast_pct_reduction"
            for sc in sc_list:
                s_idx = udf.loc[udf["scenario"] == sc, [*dkeys, tid]].set_index(dkeys)
                al = s_idx.join(bdf[[tid]], lsuffix="_s", rsuffix="_b", how="inner")
                if al.empty:
                    continue
                sv, bv = al[f"{{tid}}_s"].to_numpy(dtype=float), al[f"{{tid}}_b"].to_numpy(dtype=float)
                diff = (sv - bv) if hi_b else (bv - sv)
                if dn not in ex_tids:
                    _add_srow(sc, dn, diff, dk)
                if pn not in ex_tids and np.all(np.abs(bv) > 1e-12):
                    _add_srow(sc, pn, 100.0 * diff / np.abs(bv), pk)
    for sc in sc_list:
        sub = udf.loc[udf["scenario"] == sc]
        for t in targets:
            _add_srow(sc, t["target_id"], sub[t["target_id"]].to_numpy(dtype=float), str(t.get("kind") or "count"))
    t_by_id = {{t["target_id"]: t for t in (man.get("targets") or []) if isinstance(t, dict) and t.get("target_id")}}
    est_records = []
    all_eids = set()
    for est in (man.get("estimands") or []):
        if not isinstance(est, dict):
            continue
        eid, tid, esc = str(est.get("estimand_id") or ""), str(est.get("target_id") or ""), str(est.get("scenario") or "")
        red, con = str(est.get("reducer") or "sum"), str(est.get("contrast") or "level")
        comp = (str(est.get("comparator") or base_sc)) if con != "level" else None
        unit = str(est.get("unit") or f"estimand_{{con}}")
        t_def = t_by_id.get(tid)
        src_k = str(t_def.get("kind") or "") if isinstance(t_def, dict) else ""
        is_diag = src_k in _skip_k or tid in _skip_t
        if eid:
            all_eids.add(eid)
        base_rec = {{
            "estimand_id": eid, "target_id": tid, "scenario": esc, "reducer": red, "contrast": con,
            "comparator": comp, "stratum": est.get("stratum"), "period_start": est.get("period_start"),
            "period_end": est.get("period_end"), "unit": unit, "direction": est.get("direction"),
            "source_kind": src_k, "status": "not_produced", "reason": None,
            "point": None, "ci_low": None, "ci_high": None,
        }}
        err, sub, arr = None, raw_df, None
        if tid not in raw_df.columns:
            err = "missing_target_column"
        elif est.get("stratum") is not None:
            if "stratum" not in sub.columns:
                err = "missing_stratum_column"
            else:
                sub = sub.loc[sub["stratum"].astype(str) == str(est["stratum"])]
                if sub.empty:
                    err = "missing_stratum_rows"
        ps, pe = est.get("period_start"), est.get("period_end")
        if err is None and (ps is not None or pe is not None):
            try:
                pks = [_est_pkey(v) for v in sub["period"].tolist()]
                lo_k = _est_pkey(ps) if ps is not None else None
                hi_k = _est_pkey(pe) if pe is not None else None
            except ValueError:
                err = "invalid_period_bound"
            else:
                kinds = {{k for k, _ in pks}}
                k0 = next(iter(kinds), "")
                if len(kinds) > 1:
                    err = "mixed_period_kinds"
                elif (lo_k and lo_k[0] != k0) or (hi_k and hi_k[0] != k0):
                    err = "period_kind_mismatch"
                else:
                    mask = [(lo_k is None or pk[1] >= lo_k[1]) and (hi_k is None or pk[1] <= hi_k[1]) for pk in pks]
                    pks_m = [pk[1] for pk, keep in zip(pks, mask) if keep]
                    if not pks_m:
                        err = "empty_period_window"
                    elif (lo_k is not None and min(pks_m) > lo_k[1]) or (hi_k is not None and max(pks_m) < hi_k[1]):
                        err = "truncated_period_window"
                    else:
                        gcols = [c for c in ("scenario", "draw_id", "seed") if c in sub.columns]
                        by_g = {{}}
                        if gcols:
                            for gk, pk, keep in zip(sub[gcols].itertuples(index=False, name=None), pks, mask):
                                vals = by_g.setdefault(gk, [])
                                if keep:
                                    vals.append(pk[1])
                        if by_g and any(
                            not vals or (lo_k is not None and min(vals) > lo_k[1]) or (hi_k is not None and max(vals) < hi_k[1])
                            for vals in by_g.values()
                        ):
                            err = "truncated_period_window"
                        else:
                            sub = sub.loc[mask]
        if err is None:
            ekeys = ["draw_id"] + (["seed"] if "seed" in sub.columns else [])
            sagg = _t_sagg(t_def)
            def _er(df_in):
                out_r = {{}}
                for kv, g in df_in.groupby(ekeys, sort=True):
                    bp = g.groupby("period", sort=False)[tid].agg(sagg).reset_index() if has_s else g
                    od = sorted(range(len(bp)), key=lambda i: _period_ord_key(bp["period"].iloc[i]))
                    out_r[kv] = _r_ser(bp.iloc[od][tid].to_numpy(dtype=float), red)
                return pd.Series(out_r, dtype=float)
            sdf = sub.loc[sub["scenario"] == esc]
            if sdf.empty:
                err = "missing_scenario_rows"
            else:
                sv_s = _er(sdf)
                if con == "level":
                    arr = sv_s.to_numpy(dtype=float)
                else:
                    cdf = sub.loc[sub["scenario"] == comp]
                    if cdf.empty:
                        err = "missing_comparator_rows"
                    else:
                        jn = pd.concat([sv_s.rename("s"), _er(cdf).rename("c")], axis=1, join="inner").dropna()
                        if jn.empty:
                            err = "unmatched_draws"
                        else:
                            sv_a, cv_a = jn["s"].to_numpy(dtype=float), jn["c"].to_numpy(dtype=float)
                            ed = est.get("direction")
                            hb = (ed == "benefit") if ed is not None else (_h_dir(t_def) if t_def else None)
                            if con == "relative_reduction":
                                if np.any(np.abs(cv_a) <= 1e-12):
                                    err = "zero_comparator_denominator"
                                else:
                                    arr = 100.0 * ((sv_a - cv_a) if (hb is True) else (cv_a - sv_a)) / np.abs(cv_a)
                            else:
                                arr = (sv_a - cv_a) if (hb is not False) else (cv_a - sv_a)
        if err is not None or arr is None:
            rec = {{**base_rec, "status": "withheld" if is_wh else "not_produced", "reason": "study_verdict_withheld" if is_wh else err}}
            est_records.append(rec)
            continue
        if (esc, eid) not in {{(r["scenario"], r["target_id"]) for r in s_out_rows}}:
            pt_e, lo_e, hi_e = _add_srow(esc, eid, arr, unit, to_map=not is_wh, to_scal=(not is_wh and not is_diag))
        else:
            pt_e, lo_e, hi_e = float(np.median(arr)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        if is_wh:
            est_records.append({{**base_rec, "status": "withheld", "reason": "study_verdict_withheld"}})
        else:
            est_records.append({{**base_rec, "status": "produced", "point": pt_e, "ci_low": lo_e, "ci_high": hi_e}})
            if not is_diag and eid:
                _put_scalar(scalars, used_raw, eid, f"est:{{eid}}", {{"point": pt_e, "ci_low": lo_e, "ci_high": hi_e, "unit": unit}})
    with (out_dir / "scenarios.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=scen_hdr, lineterminator="\\n")
        w.writeheader()
        w.writerows(s_out_rows)
    if is_wh:
        old_hn = base_ans.get("host_numbers") or {{}}
        clean_hn = {{
            hk: hv for hk, hv in old_hn.items()
            if not hk.startswith(("R:scen:", "R:cea:"))
            and not (hk.startswith("R:est:") and hk.rsplit(":", 1)[-1] in ("point", "lo", "hi"))
        }}
        decs = dict(base_ans.get("decisions") or {{}})
        decs["strategy_ranking"] = []
        base_ans = {{**base_ans, "host_numbers": clean_hn, "decisions": decs, "recommendation": None}}
    cea_sp = cfg.get("cea_spec")
    if not is_wh and isinstance(cea_sp, dict) and cea_sp.get("cost_targets") and cea_sp.get("health_target"):
        c_cols, h_col = list(cea_sp["cost_targets"]), str(cea_sp["health_target"])
        higher = bool(cea_sp.get("higher_is_better", False))
        if h_col in ddf.columns and all(c in ddf.columns for c in c_cols):
            means = ddf.groupby("scenario", sort=True)[list(dict.fromkeys([*c_cols, h_col]))].mean()
            if base_sc in means.index:
                bh = float(means.loc[base_sc, h_col])
                names_l = [str(s) for s in means.index]
                costs_l = [float(sum(means.loc[s, c] for c in c_cols)) for s in names_l]
                effs_l = [float(means.loc[s, h_col]) if higher else float(bh - means.loc[s, h_col]) for s in names_l]
                for st, ic, ie, icer in _eff_frontier(names_l, costs_l, effs_l):
                    for fk, fv, unit in (
                        ("icer", icer, "cost_per_health_unit"), ("inc_cost", ic, "cost"), ("inc_effect", ie, "health_unit"),
                    ):
                        if fv is not None and math.isfinite(fv):
                            ent = {{"point": float(fv), "ci_low": None, "ci_high": None, "unit": unit}}
                            _put_scalar(scalars, used_raw, f"{{st}}_{{fk}}", f"cea:{{st}}\\x00{{fk}}", ent)
    cal_rows = []
    t_orig = cfg.get("train_origin")
    if not obs_df.empty and t_orig is not None:
        t_hor = int(cfg.get("train_horizon") or 1)
        t_cols = [c for c in (cfg.get("scored_targets") or []) if c in obs_df.columns]
        tr_draws = _load_draws_csv(repro_dir / "train_draws.csv") if (repro_dir / "train_draws.csv").is_file() else draws
        rl_draws = _load_draws_csv(repro_dir / "rolling_draws.csv") if (repro_dir / "rolling_draws.csv").is_file() else tr_draws
        tr_hd = hd.slice_for_origin(t_orig)
        tr_obs = tr_hd.observations
        if not tr_obs.empty and t_cols:
            obs_ps = list(dict.fromkeys(tr_obs["period"].tolist()))
            ppc_o, ppc_h = _infer_pre_period(obs_ps), _period_span(obs_ps)
            p_tr = runner(
                tr_draws, hd.slice_for_origin(ppc_o), origin=ppc_o, horizon=int(ppc_h),
                scenarios=(base_sc,), seeds=(0,), overrides=None,
            )
            if "scenario" in p_tr.columns:
                p_tr = p_tr.loc[p_tr["scenario"] == base_sc]
            _append_cal_rows(cal_rows, "train", p_tr, tr_obs, t_cols)
        val_obs = obs_df.loc[~obs_df.index.isin(tr_obs.index)].copy()
        if not val_obs.empty and t_cols:
            p_v = runner(rl_draws, tr_hd, origin=t_orig, horizon=t_hor, scenarios=(base_sc,), seeds=(0,), overrides=None)
            if "scenario" in p_v.columns:
                p_v = p_v.loc[p_v["scenario"] == base_sc]
            _append_cal_rows(cal_rows, "rolling", p_v, val_obs, t_cols)
    with (out_dir / "calibration_fit.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cal_hdr, lineterminator="\\n")
        w.writeheader()
        w.writerows(cal_rows)
    if is_wh:
        scen_map = {{}}
        scalars = {{}}
    elif base_ans.get("verdict") in ("WITHHELD", "BLOCKED", "INVALID"):
        base_ans["recommendation"] = None
    elif "recommendation" not in base_ans and isinstance(base_ans.get("decisions"), dict):
        base_ans["recommendation"] = base_ans["decisions"].get("primary_recommendation")
    ans = {{**base_ans, "scenarios": scen_map, "scalar_outputs": scalars}}
    if est_records:
        ans["estimands"] = est_records
    (out_dir / "answer.json").write_text(json.dumps(ans, indent=2, sort_keys=True, allow_nan=False) + "\\n", encoding="utf-8")
    return ans


def main() -> int:
    env_out = os.environ.get("DMB_OUT_DIR", "").strip()
    env_data = os.environ.get("DMB_DATA_DIR", "").strip()
    data_dir = Path(env_data) if env_data else (APP_DIR / "data_collected")
    out_dir = Path(env_out) if env_out else (APP_DIR / "output")
    _read_visible_observations(data_dir)
    manifest = APP_DIR / "output" / "manifest.yaml"
    repro_cfg = APP_DIR / "model" / "_dmb_repro" / "repro_config.json"
    in_place = (not env_out) or (out_dir.resolve() == (APP_DIR / "output").resolve())
    if not (in_place and manifest.is_file()):
        _check_regular(repro_cfg, "repro_config.json")
        try:
            from v3.lib.dmb_format import run_dmb_repro_offline
        except ModuleNotFoundError:
            parsed = _run_standalone_repro(APP_DIR, out_dir, data_dir)
        else:
            parsed = run_dmb_repro_offline(APP_DIR, out_dir, data_dir)
        print(f"[reproduce] ok verdict={{parsed.get('verdict')}} state={{parsed.get('final_state')}}")
        return 0
    _check_regular(manifest, "manifest.yaml")
    if importlib.util.find_spec("v3") is not None:
        cmd = [sys.executable, "-m", "v3.host_runner", "preflight", str(APP_DIR), "--smoke", *PREFLIGHT_FLAGS]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    else:
        _check_regular(repro_cfg, "repro_config.json")
        with tempfile.TemporaryDirectory(prefix="dmb_repro_verify_") as td:
            _run_standalone_repro(APP_DIR, Path(td), data_dir)
    answer = out_dir / "answer.json"
    scenarios = out_dir / "scenarios.csv"
    _check_regular(answer, "answer.json")
    _check_regular(scenarios, "scenarios.csv")
    parsed = json.loads(answer.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or parsed.get("pipeline") != "v5":
        raise SystemExit("Invalid v5 output/answer.json payload")
    print(f"[reproduce] ok verdict={{parsed.get('verdict')}} state={{parsed.get('final_state')}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def sanitize_public_holdout_receipt(
    receipt_dict: Mapping[str, Any],
    scen_path: str = "",
    scen_sha: str = "",
) -> dict[str, Any]:
    """Return workspace-safe holdout receipt with raw holdout fit_rows stripped until publication."""
    out = dict(receipt_dict)
    if scen_path:
        out["scenarios_csv_path"], out["scenarios_sha256"] = scen_path, scen_sha
    hr = out.get("holdout_report")
    if isinstance(hr, Mapping) and "fit_rows" in hr:
        out["holdout_report"] = {k: v for k, v in hr.items() if k != "fit_rows"}
    return out


def _is_reg(p: Path) -> bool:
    return p.is_file() and not p.is_symlink()


def make_fit_row(
    split: str,
    key: tuple[Any, ...],
    has_stratum: bool,
    metric: str,
    observed: float,
    cell: Sequence[float],
) -> dict[str, Any]:
    """Create one JSON-safe per-observation calibration_fit row from a scored host cell."""
    p0 = key[0]
    if isinstance(p0, (pd.Timestamp, dt.datetime, dt.date)):
        p0 = p0.isoformat()
    elif isinstance(p0, pd.Period):
        p0 = str(p0)
    elif isinstance(p0, (np.integer, np.floating)):
        p0 = p0.item()
    return {
        "split": str(split), "period": p0,
        "stratum": str(key[1]) if (has_stratum and len(key) > 1) else "",
        "metric": str(metric), "observed": float(observed),
        "modeled": float(cell[3]), "ci_low": float(cell[4]), "ci_high": float(cell[5]),
    }


def record_scored_cell(
    split: str,
    key: tuple[Any, ...],
    has_stratum: bool,
    col: str,
    y: float,
    cell: Sequence[float],
    buckets: tuple[list[Any], list[Any], list[Any], list[Any], list[Any]],
) -> None:
    """Append scored cell diagnostics and per-observation fit row into target accumulators."""
    covs, crps_v, pers_rows, s_rows, fit_rows = buckets
    covs.append(cell[1])
    crps_v.append(cell[2])
    pers_rows.append((key[0], key[1] if has_stratum else None, y, cell[0]))
    if has_stratum:
        s_rows.append((str(key[1]), cell[0], abs(y), cell[1], cell[2]))
    fit_rows.append(make_fit_row(split, key, has_stratum, col, y, cell))


def merge_target_acc(
    acc: Sequence[Any],
    t_sum: Mapping[str, Any],
    dest: tuple[set[Any], list[Any], list[Any], list[Any], list[Any], list[Any], list[Any]],
) -> tuple[float, float]:
    """Merge per-target accumulator slices into split-level lists and return (abs_err, obs_abs)."""
    all_k, all_cov, all_crps, all_sr, all_fit, wapes, sc_crps = dest
    all_k.update(acc[0])
    for dst, idx in ((all_cov, 3), (all_crps, 4), (all_sr, 5), (all_fit, 7)):
        dst.extend(acc[idx])
    # Skip undefined 0/0 relative ratios on all-zero observed splits only when finite AND covered/near-zero.
    cov95 = t_sum.get("coverage_95")
    zero_obs_ok = (
        float(acc[2]) <= 0.0
        and (t_sum.get("mean_crps") is None or math.isfinite(float(t_sum["mean_crps"])))
        and (float(acc[1]) <= 1e-9 or (cov95 is not None and float(cov95) >= 0.5))
    )
    if not zero_obs_ok:
        for src_k, dst_l in (("wape", wapes), ("scaled_crps", sc_crps)):
            if t_sum[src_k] is not None:
                dst_l.append(float(t_sum[src_k]))
    return float(acc[1]), float(acc[2])


def render_host_reproduce_source(is_deep: bool) -> str:
    """Render canonical host-authored DMB reproduce.py source."""
    return HOST_REPRODUCE_TEMPLATE.format(preflight_flags=[] if is_deep else ["--standard"])


_CANONICAL_REPRODUCE_SHA256S: frozenset[str] = frozenset({
    hashlib.sha256(render_host_reproduce_source(True).encode()).hexdigest(),
    hashlib.sha256(render_host_reproduce_source(False).encode()).hexdigest(),
    "6950f18a1ac9c56c47a3f9b981a3b8ff57ac1dd3204c4e48bb187d8e8a8b71ab",
    "4b803a8323bee664c1e7e10f78cfea0f5381dce384b94b3040e98df075708b44",
    "f63740ebf95e6de9cd05d47bb6928fe993a97192640e3398c900e24200b59eab",
    "8f0836de2dd51f2658934a36e7de996bab078dd80567ead480714a6f8b329669",
    "be03accc3eb153c169dbdda44c3dbff0113052319ad91cdace43f15fa7a34209",
    "548eacbd1a7ccb38f3abc58c384706eac08c9cae976ab3d48b72a7f766a2635a",
    "5846b422c311d50560a4ac3e1552c3db300a414acc3b7be5fe537b3fe190ea2e",
    "a124569ff8adf2ce324200545e281965486ddc5cd504568119201420c9f8ce13",
    "1daf5cfc2b7fbc51dda2cabca683e5938ea8c9c0eec9bc49a490fd585d06689e",
    "9db913be5f7758a6d79b1f408ff7aa5653e7ab368050cd9e4931b2085d3b50be",
    "00305b69e2f08f6ce6c445262c4b389d4cd315cc564c00df0fb12a51d08895c5",
    "c7b62eb63f211819fa4ceb6c99a06229a2a5eed1f4c29ab8c014cfc85085a8d6",
})


def is_host_authored_reproduce_py(path: Path, model_dir: Path) -> bool:
    """Return True ONLY when path is model/reproduce.py matching an exact canonical host export template."""
    try:
        if path.name != "reproduce.py" or path.parent.resolve() != model_dir.resolve() or not _is_reg(path):
            return False
        return hashlib.sha256(path.read_bytes()).hexdigest() in _CANONICAL_REPRODUCE_SHA256S
    except OSError:
        return False


def has_valid_holdout_receipt_on_disk(app_root: Path) -> bool:
    """Return True if output/host_holdout_receipt.json already holds a non-INVALID committed receipt."""
    rp = Path(app_root) / "output" / "host_holdout_receipt.json"
    if not _is_reg(rp):
        return False
    try:
        raw = json.loads(rp.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(raw, dict):
        return False
    dec = raw.get("decision")
    verdict = dec.get("verdict") if isinstance(dec, Mapping) else None
    has_rep = isinstance(raw.get("holdout_report"), Mapping) and bool(raw.get("holdout_report"))
    return bool(has_rep or verdict in ("CERTIFIED", "SCOPED", "WITHHELD"))


_LOOK_KEYS_L = ("holdout_looks", "looks", "looks_count")
_NONEMPTY_LEDGER_KEYS_L = ("events", "look_records", "facts", "breach_reasons")
_ACTIVE_RES_KEYS_L = ("pending_reservation", "reservation", "reserved_fingerprint", "committed_fingerprint", "first_digest")


def check_ledger_fields_unopened(raw: Mapping[str, Any]) -> tuple[bool, str | None]:
    """Verify a loaded holdout ledger represents an unopened zero-look state."""
    if raw.get("breach"):
        return False, "holdout_ledger_breach"
    if raw.get("status") != "unopened":
        return False, f"holdout_ledger_status_{raw.get('status')}"
    if raw.get("holdout_looks") != 0:
        return False, "holdout_ledger_holdout_looks_nonzero"
    for k in _LOOK_KEYS_L:
        if k in raw and (type(raw[k]) is not int or raw[k] != 0):
            return False, f"holdout_ledger_{k}_nonzero"
    for k in _NONEMPTY_LEDGER_KEYS_L:
        if k in raw and (not isinstance(raw[k], (list, dict)) or len(raw[k]) != 0):
            return False, f"holdout_ledger_{k}_nonempty"
    for k in _ACTIVE_RES_KEYS_L:
        if raw.get(k) is not None:
            return False, f"holdout_ledger_{k}_active"
    return True, None


def collect_fit_provenance(app_root: Path, manifest: Any, eff_key: str, origin: Any) -> tuple[dict[str, Any], bool]:
    """Collect optional fit_max_period metadata per active hypothesis and flag any fold fitted past origin."""
    meta: dict[str, Any] = {}
    by_hyp: dict[str, dict[str, Any]] = {}
    exceeds = False
    for hyp in manifest.active_hypotheses:
        h_rec: dict[str, Any] = {}
        if (m_fp := read_posterior_fit_max_period(app_root / hyp.posterior_path)) is not None:
            m_lbl = str(m_fp[-1] if isinstance(m_fp, tuple) else m_fp)
            h_rec["main_fit_max_period"] = m_lbl
            meta.setdefault("main_fit_max_period", m_lbl)
        if (f_rel := hyp.fold_posteriors.get(eff_key)) and (f_fp := read_posterior_fit_max_period(app_root / f_rel)) is not None:
            f_lbl = str(f_fp[-1] if isinstance(f_fp, tuple) else f_fp)
            h_exc = period_exceeds_origin(f_fp, origin)
            h_rec.update({"fold_fit_max_period": f_lbl, "exceeds_origin": h_exc})
            if h_exc:
                exceeds = True
                meta.update({"fold_fit_max_period": f_lbl, "fold_fit_period_exceeds_origin": True})
            else:
                meta.setdefault("fold_fit_max_period", f_lbl)
        if h_rec:
            by_hyp[hyp.id] = h_rec
    if by_hyp:
        meta["fit_max_period_by_hypothesis"] = by_hyp
    return meta, exceeds


def openai_retry_delay(attempt: int, schedule: tuple[float, ...], headers: Any = None) -> float:
    """Compute bounded retry backoff honoring numeric Retry-After headers when present."""
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is not None:
        try:
            val = float(str(raw).strip())
            if math.isfinite(val) and val >= 0.0:
                return min(val, 30.0)
        except ValueError:
            pass
    return schedule[min(attempt, len(schedule) - 1)]


def openai_parse_usage(usage: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, cached_tokens, output_tokens) from OpenAI Chat or Responses usage dicts."""
    return _extract_usage_dict(usage) if isinstance(usage, dict) else (0, 0, 0)


def resolve_codex_fallback_usage(
    lines: Sequence[str],
    cur_usage: tuple[int, int, int],
    *,
    model: str,
    prompt: str,
    codex_home: Path,
    timed_out: bool,
    estimate_cost_fn: Callable[[str, int, int, int], float],
    min_mtime: float | None = None,
) -> tuple[int, int, int, float]:
    """Recover partial/estimated Codex token usage & cost when timed out or partial work occurred."""
    in_tok, cache_tok, out_tok = cur_usage
    if in_tok > 0 or out_tok > 0:
        return in_tok, cache_tok, out_tok, estimate_cost_fn(model, in_tok, cache_tok, out_tok)
    parsed = parse_codex_stream_usage(
        lines, model=model, prompt=prompt, codex_home=codex_home, timed_out=timed_out,
        estimate_cost_fn=estimate_cost_fn, min_mtime=min_mtime,
    )
    return parsed["in_tok"], parsed["cache_tok"], parsed["out_tok"], parsed["cost_usd"]


def build_holdout_facts_dict(
    h_rep: Any,
    cea: Mapping[str, Any],
    scen_info: tuple[str, Sequence[Mapping[str, Any]], str, Sequence[str]],
    ser_viols: list[dict[str, Any]],
    ser_ist: dict[str, str],
    cutoff: Any,
) -> dict[str, Any]:
    """Assemble immutable ledger facts payload for a committed holdout look."""
    out_csv, scen_rows, scen_sha, scen_cols = scen_info
    facts: dict[str, Any] = {
        "holdout_report": h_rep.to_dict() if h_rep is not None else {},
        "cea_summary": dict(cea),
        "scenarios_csv_path": out_csv,
        "scenarios_rows": list(scen_rows),
        "scenarios_cols": list(scen_cols),
        "scenarios_sha256": scen_sha,
        "violations": ser_viols,
        "invariant_states": ser_ist,
    }
    if cutoff is not None:
        facts["policy_information_cutoff"] = cutoff
    return facts


def digest_mismatch_reason(digest: str, cfg: Any) -> str | None:
    """Check whether bundle digest matches expected_digest and unlocked stage2a_receipt."""
    if cfg.expected_digest is not None and digest != cfg.expected_digest:
        return f"digest {digest} != expected_digest {cfg.expected_digest}"
    if (s2a := cfg.stage2a_receipt) is not None:
        if digest != s2a.committed_digest:
            return f"digest {digest} != stage2a_receipt.committed_digest {s2a.committed_digest}"
        if not s2a.decision.stage2a_unlock_allowed:
            return "stage2a_receipt did not allow Stage-2b unlock"
    return None


def release_unscored_look(
    ledger_path: Path,
    ledger: dict[str, Any],
    *,
    digest: str,
    reason: str,
    write_fn: Callable[[Path, Any], None],
) -> dict[str, Any]:
    """Release a reserved holdout look when cleanroom failed before any holdout comparison occurred."""
    prior_looks = int(ledger.get("holdout_looks", 1))
    ledger["status"] = "unopened"
    ledger["holdout_looks"] = max(0, prior_looks - 1)
    if ledger["holdout_looks"] == 0:
        ledger["first_digest"] = None
    ledger.pop("reserved_fingerprint", None)
    # Remove the matching uncommitted reserve event so unopened ledger invariants stay clean,
    # while recording a sanitized audit trail under unscored_attempts.
    evs = ledger.get("events")
    if isinstance(evs, list) and evs and isinstance(evs[-1], Mapping) and evs[-1].get("event") == "reserve":
        evs.pop()
    ledger.setdefault("unscored_attempts", []).append({
        "digest": digest,
        "reason": str(reason)[:240],
    })
    write_fn(ledger_path, ledger)
    return ledger


# ---------------------------------------------------------------------------
# #600: Slow-Exit Successful Result Line Detector
# ---------------------------------------------------------------------------


def _iter_json_dicts(lines: Sequence[str]):
    for raw in lines:
        if (s := raw.strip()).startswith("{"):
            try:
                ev = json.loads(s)
            except ValueError:
                continue
            if isinstance(ev, dict):
                yield ev


def lines_have_successful_result(lines: Sequence[str]) -> bool:
    """Return True when streamed CLI JSONL lines end in a clean non-error final result."""
    saw_ok = False
    for ev in _iter_json_dicts(lines):
        etype = ev.get("type")
        if etype == "result":
            saw_ok = not (bool(ev.get("is_error")) or str(ev.get("subtype") or "").startswith("error"))
        elif etype == "turn.completed":
            saw_ok = True
        elif etype in ("turn.failed", "error"):
            saw_ok = False
    return saw_ok


def log_has_successful_result(log_path: Path | None) -> bool:
    """Return True when a CLI JSONL log recorded a clean non-error final result line before slow exit."""
    if log_path is None or not _is_reg(p := Path(log_path)):
        return False
    try:
        return lines_have_successful_result(p.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return False


def resolve_attempt_log_path(log_path: Path | None, res: Mapping[str, Any]) -> Path | None:
    """Resolve the actual final-attempt JSONL log path across provider retries and model fallbacks."""
    if res.get("log_path"):
        return Path(str(res["log_path"]))
    if log_path is None:
        return None
    p = Path(log_path)
    n_ret = res.get("n_retries")
    sfxs = ["_fallback"] * bool(res.get("fallback_triggered"))
    if type(n_ret) is int and n_ret > 0:
        sfxs.append(f"_retry{n_ret}")
    for sfx in sfxs:
        cand = p.with_name(f"{p.stem}{sfx}{p.suffix}")
        if _is_reg(cand):
            return cand
    return p


def check_stage1_cli_result(
    res: Mapping[str, Any], staging_dir: Path, log_path: Path, *, ok_q: bool = True
) -> Mapping[str, Any]:
    """Validate Stage-1 CLI result requiring confirmed process quiescence and rejecting timed-out partial output."""
    if not ok_q:
        raise SchemaError("Stage-1 process quiescence verification failed before sealing")
    if bool(res.get("timed_out", False)):
        raise RuntimeError(f"Stage-1 acquisition CLI timed out (rc={res.get('rc')})")
    if int(res.get("rc", 1)) == 0:
        return res
    ok_res = (
        bool(res["result_received"]) if "result_received" in res
        else log_has_successful_result(resolve_attempt_log_path(log_path, res))
    )
    has_complete = all(_is_reg(staging_dir / "data_collected" / fn) for fn in ("observations.csv", "sources.json", "study_proposal.yaml"))
    if ok_res or (has_complete and res.get("result_received") is not False):
        return {**res, "acquire_warning": f"rc={res.get('rc')}, timed_out=False"}
    raise RuntimeError(f"Stage-1 acquisition CLI failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})")


def parse_cleanroom_response_json(
    resp_path: Path, returncode: int, stderr: str, stdout: str, read_nofollow_fn: Callable[[Path], str]
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Parse cleanroom worker response.json; return (resp, err_msg, is_perm_err)."""
    if not resp_path.exists() and not resp_path.is_symlink():
        err_txt = (stderr or stdout or "").strip()
        if "cleanroom_blocked:" in err_txt or "PermissionError" in err_txt:
            return None, err_txt, True
        return None, f"cleanroom exited {returncode} without response: {err_txt}", False
    try:
        resp = json.loads(read_nofollow_fn(resp_path))
    except (ValueError, OSError) as exc:
        return None, f"malformed cleanroom response: {exc}", False
    if not isinstance(resp, dict):
        return None, "non-object cleanroom response", False
    return resp, None, False


def summarize_review_closures(review_ledger: Any, committed_digest: str) -> list[dict[str, Any]]:
    """Summarize finding closure statuses and evidence notes so Stage-5 reports reflect completed repairs (#611)."""
    findings = (getattr(review_ledger, "findings", None) or ()) if review_ledger is not None else ()
    if not findings:
        return []
    closures = getattr(review_ledger, "closures", None) or ()
    open_ids = (
        {f.finding_id for f in review_ledger.open_findings(committed_digest)}
        if hasattr(review_ledger, "open_findings")
        else set()
    )
    latest = {str(ev.finding_id): ev for ev in closures if getattr(ev, "finding_id", None)}
    out: list[dict[str, Any]] = []
    for f in findings:
        fid = str(f.finding_id)
        cl = latest.get(fid)
        status = "open" if fid in open_ids else (str(getattr(cl, "resolution", "resolved")) if cl else "resolved")
        rec = {"finding_id": fid, "check": str(f.check), "impact": str(f.impact), "remediation": str(f.remediation), "status": status}
        if cl is not None:
            rec.update({
                "closure_resolution": str(getattr(cl, "resolution", "")),
                "evidence_note": str(getattr(cl, "evidence_note", "")),
                "reviewed_artifact_digest": str(getattr(cl, "reviewed_artifact_digest", "")),
            })
        out.append(rec)
    return out


def parse_host_runner_argv(argv: Sequence[str] | None = None) -> tuple[Any, dict[str, Any]]:
    """Parse `python -m v3.host_runner preflight ...` CLI arguments and probe options."""
    import argparse

    parser = argparse.ArgumentParser(prog="v3.host_runner", description="Host evaluation & preflight runner")
    sub = parser.add_subparsers(dest="command", required=True)
    pf = sub.add_parser("preflight", help="Validate manifest, digest, posteriors, and optional cleanroom smoke/probes")
    pf.add_argument("app_dir", help="Visible study workspace directory")
    pf.add_argument("--smoke", action="store_true", help="Run cleanroom import/interface smoke check")
    pf.add_argument("--probes", action="store_true", help="Run cleanroom perturbation & conservation probes (no holdout)")
    pf.add_argument("--origin", default=None, help="Forecast origin for --probes")
    pf.add_argument("--horizon", type=int, default=None, help="Forecast horizon for --probes")
    pf.add_argument("--baseline", default="baseline", help="Baseline scenario name for --probes")
    pf.add_argument("--active", default=None, help="Active scenario name for --probes")
    pf.add_argument("--standard", action="store_true", help="Use standard (non-deep) ESS floor")
    pf.add_argument("--timeout", type=int, default=60, help="Cleanroom smoke/probe timeout in seconds")
    args = parser.parse_args(list(argv) if argv is not None else None)
    orig: Any = args.origin
    if orig is not None:
        try:
            orig = int(orig)
        except ValueError:
            pass
    p_opts = {
        "enabled": bool(args.probes),
        "origin": orig,
        "horizon": args.horizon,
        "baseline": args.baseline,
        "active": args.active,
    }
    return args, p_opts


def build_stage2a_forbidden_roots(
    existing_forb: Sequence[str],
    existing_roll: Sequence[str],
    *,
    vault_dir: Path | None = None,
    state_dir: Path | None = None,
    holdout_csv: Any = None,
    app_dir: Path | None = None,
    base_dir: Path | None = None,
    **extra: Any,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build deduplicated (forbidden_roots, rolling_forbidden_roots) isolating vault, private notes, and all rolling copies."""
    rolling_csv = extra.pop("rolling_csv", None)
    heldout_trial_csv = extra.pop("heldout_trial_csv", None)
    if extra:
        raise TypeError(f"Unexpected keyword argument(s): {sorted(extra)}")
    forb_p = [p for p in (vault_dir, rolling_csv, holdout_csv, heldout_trial_csv) if p is not None]
    roll_p = [Path(app_dir) / "data_collected"] if app_dir is not None else []
    if base_dir is not None:
        forb_p.append(Path(base_dir) / "sources_host.json")
    if state_dir is not None:
        st = Path(state_dir)
        forb_p.extend((st / "holdout_ledger.json", st / "host_spec" / "obs_rolling.csv", st / "host_spec" / "sources_host.json"))
        roll_p.extend((st / "branches", st / "salvage", st / "sprints"))
    return (
        tuple(dict.fromkeys((*existing_forb, *(str(Path(p).resolve()) for p in forb_p)))),
        tuple(dict.fromkeys((*existing_roll, *(str(p.resolve()) for p in roll_p)))),
    )


_V531_POLICY_DEFAULTS: dict[str, Any] = {
    "holdout_min_rows": 6,
    "holdout_coverage_min": 0.50,
    "holdout_persistence_tol": 0.10,
}


def build_holdout_cfg_spec_map(
    cfg: Any,
    pol_dict: Mapping[str, Any],
    *,
    hash_fn: Callable[[bytes], str],
    legacy_defaults: bool = False,
) -> dict[str, Any] | None:
    """Assemble canonical HoldoutEvalConfig fingerprint mapping (optionally stripping v5.3.1 default policy fields)."""
    p_map = dict(pol_dict)
    if legacy_defaults:
        if any(p_map.get(k) != v for k, v in _V531_POLICY_DEFAULTS.items()):
            return None
        for k in _V531_POLICY_DEFAULTS:
            p_map.pop(k, None)
    scens = tuple(dict.fromkeys((cfg.baseline_scenario, *cfg.scenarios)))
    train_dig = hash_fn(cfg.obs_train_df.to_csv(index=False).encode("utf-8")) if cfg.obs_train_df is not None else "none"
    drv_dig = {k: hash_fn(v.to_csv(index=False).encode("utf-8")) for k, v in sorted(cfg.driver_dfs.items())}
    spec_map: dict[str, Any] = {
        "origin": repr(cfg.origin), "horizon": repr(cfg.horizon), "scenarios": list(scens),
        "baseline_scenario": cfg.baseline_scenario, "is_deep": bool(cfg.is_deep),
        "driver_mode": cfg.driver_mode, "allowed_drv": sorted(cfg.allowed_realized_drivers) if cfg.allowed_realized_drivers else None,
        "train_dig": train_dig, "drv_dig": drv_dig, "max_eval_draws": int(cfg.max_eval_draws),
        "discount_rate": float(cfg.discount_rate), "periods_per_year": float(cfg.periods_per_year),
        "scored_targets": list(cfg.scored_targets), "policy": p_map,
    }
    if getattr(cfg, "policy_information_cutoff", None) is not None:
        spec_map["policy_information_cutoff"] = repr(cfg.policy_information_cutoff)
    if ts := getattr(cfg, "trial_specs", ()):
        spec_map["trial_specs"] = [t.to_dict() for t in ts]
    return spec_map


def apply_rolling_provenance_impl(
    r_dict: dict[str, Any],
    fold_key: str | None,
    require_fold: bool,
    fold_info: tuple[bool, bool],
    *,
    fit_exceeds: bool = False,
) -> list[Violation]:
    """Stamp honest rolling_mode/independent_out_of_sample provenance and return any fold-provenance violation."""
    fold_audited, draws_distinct = fold_info
    if fold_key is None:
        r_dict.update({"rolling_mode": "retrospective_replay", "independent_out_of_sample": False})
        return []
    r_dict["fold_key"] = fold_key
    if fit_exceeds or not draws_distinct:
        r_dict["rolling_mode"] = "unverified_future_fit_fold" if fit_exceeds else "unverified_duplicate_fold"
        r_dict["independent_out_of_sample"] = False
        if fit_exceeds:
            r_dict["fold_fit_period_exceeds_origin"] = True
        if not draws_distinct:
            r_dict["fold_identical_to_full"] = True
        if require_fold:
            msg = (
                "fold posterior fit_max_period exceeds rolling origin or is malformed"
                if fit_exceeds
                else "fold posterior draws are identical to full posterior"
            )
            return [Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.FAIL, "rolling:fold_provenance", detail=msg)]
        return []
    r_dict["rolling_mode"] = "out_of_sample" if fold_audited else "unverified_fold_audit"
    r_dict["independent_out_of_sample"] = bool(fold_audited)
    return []


# ---------------------------------------------------------------------------
# #602 & #604: Holdout Verdict Cap (Option B) & Target-Scaled CRPS
# ---------------------------------------------------------------------------


def compute_scaled_crps(mean_crps: float | None, obs_abs: float, n_r: int) -> float | None:
    """Compute scale-free CRPS = mean_crps / mean(|y|) for a single target."""
    if mean_crps is None or n_r <= 0:
        return None
    if not (math.isfinite(mean_crps) and math.isfinite(obs_abs)):
        return float("inf")
    mean_obs = obs_abs / float(n_r)
    if mean_obs <= 0.0:
        return 0.0 if mean_crps == 0.0 else float("inf")
    return float(mean_crps / mean_obs)


def worst_skill_failure(
    pairs: Sequence[tuple[str, float | None, float | None]],
    policy: PolicyThresholds,
    *,
    tol_override: float | None = None,
) -> tuple[tuple[float, float], str, float, float, float] | None:
    """Return worst (score, label, model_wape, pers_wape, limit) pair exceeding persistence skill cap."""
    tol = float(policy.persistence_skill_tol if tol_override is None else tol_override)
    worst = None
    for label, mod_w, pers_w in pairs:
        mv, pv = fin_float(mod_w), fin_float(pers_w)
        if mv is None or pv is None or pv < policy.persistence_skill_min_wape:
            continue
        lim = pv * (1.0 + tol)
        if not math.isfinite(lim) or mv <= lim:
            continue
        score = (float("inf") if lim <= 0.0 else (mv / lim), mv - lim)
        if worst is None or score > worst[0]:
            worst = (score, label, mv, pv, lim)
    return worst


_PERS_SPECS = {
    ("train", False): (FailureCode.TRAIN_FIT_FAIL, "train:persistence_skill", "limit"),
    ("holdout", False): (FailureCode.OOS_ROLLING_FIT_RESTRICT, "holdout:persistence_skill", "cap"),
    ("rolling", True): (FailureCode.OOS_ROLLING_FIT_RESTRICT, "rolling:persistence_skill", "limit"),
    ("rolling", False): (FailureCode.ROLLING_FIT_FAIL, "rolling:persistence_skill", "limit"),
}


def persistence_skill_viol(
    split: str,
    pairs: Sequence[tuple[str, float | None, float | None]],
    policy: PolicyThresholds,
    *,
    independent_oos: bool = False,
) -> list[Violation]:
    """Emit persistence-skill violation for train, rolling, or holdout (Option B: cap holdout at SCOPED)."""
    spec = _PERS_SPECS.get((split, bool(independent_oos and split == "rolling")))
    if spec is None:
        return []
    tol_ovr = policy.holdout_persistence_tol if split == "holdout" else None
    worst = worst_skill_failure(pairs, policy, tol_override=tol_ovr)
    if worst is None:
        return []
    _, label, mv, pv, lim = worst
    code, subj, kind_lbl = spec
    pfx = "independent OOS rolling" if (split == "rolling" and independent_oos) else split
    tag = f" {label}" if label else ""
    sfx = "; capping verdict at SCOPED" if split == "holdout" else ""
    msg = f"{pfx}{tag} WAPE {mv:.4f} > persistence {kind_lbl} {lim:.4f} (persistence WAPE {pv:.4f}){sfx}"
    return [fail_v(code, subj, msg, mv, lim)]


def holdout_coverage_viol(
    split: str,
    coverage_95: float | None,
    n_rows: int,
    policy: PolicyThresholds,
    *,
    n_periods: int | None = None,
) -> list[Violation]:
    """Emit RESTRICT_CLAIMS violation when holdout or rolling 95% coverage collapses."""
    eff_n = int(n_periods if (split == "rolling" and n_periods is not None) else n_rows)
    if split not in ("holdout", "rolling") or eff_n < int(policy.holdout_min_rows):
        return []
    cov, lim = fin_float(coverage_95), float(policy.holdout_coverage_min)
    if cov is None or cov >= lim:
        return []
    sfx = "; capping verdict at SCOPED" if split == "holdout" else ""
    msg = f"{split} 95% coverage {cov:.4f} < {lim:.2f} across n_periods={eff_n}{sfx}"
    return [fail_v(FailureCode.OOS_ROLLING_FIT_RESTRICT, f"{split}:coverage", msg, cov, lim)]


def legacy_holdout_cap_viols(facts: Mapping[str, Any], policy: PolicyThresholds) -> list[Violation]:
    """Derive Option B holdout SCOPED cap violations from stored holdout_report on legacy-fingerprint replay."""
    rep = facts.get("holdout_report")
    if not isinstance(rep, Mapping) or not rep:
        return []
    n_rows = int(rep.get("n_rows") or 0)
    cov95 = rep.get("coverage_95")
    viols = holdout_coverage_viol("holdout", cov95, n_rows, policy)
    pairs = (
        ("pooled", rep.get("pooled_wape"), rep.get("pooled_persistence_wape")),
        ("equal_group", rep.get("equal_group_wape"), rep.get("equal_group_persistence_wape")),
    )
    viols.extend(persistence_skill_viol("holdout", pairs, policy))
    return viols


# ---------------------------------------------------------------------------
# #603: Distributional Fold-vs-Main Separation & Fit-Period Provenance
# ---------------------------------------------------------------------------


def _canon_sort_order_local(cols: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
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
    ord_a = _canon_sort_order_local(cols_a, shared)
    ord_b = _canon_sort_order_local(cols_b, shared)
    for k in shared:
        va = np.asarray(cols_a[k], dtype=float).reshape(-1)[ord_a]
        vb = np.asarray(cols_b[k], dtype=float).reshape(-1)[ord_b]
        if not np.allclose(va, vb, rtol=0.0, atol=0.0, equal_nan=True):
            return False
    return True


def _fin_sorted(arr: Any) -> np.ndarray:
    xa = np.asarray(arr, dtype=float).ravel()
    return np.sort(xa[np.isfinite(xa)])


def ks_2samp_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Exact pure-NumPy two-sample Kolmogorov-Smirnov statistic D = sup_x |F_a(x) - F_b(x)|."""
    xa, xb = _fin_sorted(a), _fin_sorted(b)
    if xa.size == 0 or xb.size == 0:
        return 0.0
    all_v = np.concatenate((xa, xb))
    cdf_a = np.searchsorted(xa, all_v, side="right") / float(xa.size)
    cdf_b = np.searchsorted(xb, all_v, side="right") / float(xb.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def posteriors_distributionally_duplicate(
    full_cols: Mapping[str, np.ndarray],
    fold_cols: Mapping[str, np.ndarray],
) -> bool:
    """Return True when fold posterior is distributionally near-identical to full posterior on every parameter."""
    shared = sorted(k for k in full_cols if k in fold_cols)
    if not shared:
        return False
    near_draw_all = dist_dup_all = True
    for k in shared:
        sa, sb = _fin_sorted(full_cols[k]), _fin_sorted(fold_cols[k])
        if sa.size == 0 or sb.size == 0:
            return False
        sd_a, sd_b = float(np.std(sa)), float(np.std(sb))
        sd_pool = max(sd_a, sd_b)
        mag = max(float(np.max(np.abs(sa))), float(np.max(np.abs(sb))), 1e-30)
        scale = sd_pool if sd_pool > 0.0 else mag
        ks = ks_2samp_stat(sa, sb)
        if sa.size != sb.size or float(np.max(np.abs(sa - sb))) > max(1e-3 * sd_pool, 1e-7 * mag) or (sd_pool > 0.0 and ks > 0.05):
            near_draw_all = False
        if not (abs(float(np.mean(sa)) - float(np.mean(sb))) <= 0.01 * scale and abs(sd_a - sd_b) <= 0.01 * scale and ks <= 0.025):
            dist_dup_all = False
    return near_draw_all or dist_dup_all


def _decode_prov_items(raw: Any) -> tuple[Any, ...]:
    return tuple(x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else x for x in np.asarray(raw).ravel().tolist())


def _prov_scalar(raw: Any) -> Any:
    items = _decode_prov_items(raw)
    return items if len(items) > 1 else (items[0] if items else "")


def read_posterior_fit_max_period(artifact_path: Path) -> Any:
    """Read optional fit_max_period provenance values from .npz or .nc (sample_stats var or attrs)."""
    if not _is_reg(p := Path(artifact_path)):
        return None
    try:
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for key in ("sample_stats/fit_max_period", "fit_max_period"):
                    if key in z.files:
                        return _prov_scalar(z[key])
        elif p.suffix == ".nc":
            import xarray as xr

            with xr.open_datatree(p, engine="h5netcdf") as tree:
                if "sample_stats" in tree.children:
                    ss = tree["sample_stats"]
                    ds = getattr(ss, "dataset", None) or getattr(ss, "ds", None)
                    if ds is not None and "fit_max_period" in ds.data_vars:
                        return _prov_scalar(ds["fit_max_period"].values)
                for node in (tree, tree.children.get("sample_stats"), tree.children.get("posterior")):
                    attrs = getattr(node, "attrs", None) or {}
                    if attrs.get("fit_max_period") is not None:
                        return _prov_scalar(attrs["fit_max_period"])
    except Exception:
        return None
    return None


def _normalize_period_for_origin(val: Any, ok: str) -> Any:
    if isinstance(val, (float, np.floating)) and math.isfinite(float(val)) and float(val).is_integer():
        val = int(round(float(val)))
    elif isinstance(val, np.integer):
        val = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if ok == "int" and re.fullmatch(r"[+-]?\d+(?:\.0+)?", s):
            return int(float(s))
        return s
    return val


def period_exceeds_origin(fit_period: Any, origin: Any) -> bool:
    """Return True if any declared fit_max_period exceeds rolling origin, fails parsing, or mismatches kind."""
    if fit_period is None or origin is None:
        return False
    try:
        ok, o_cmp = period_cmp_key(origin)
    except Exception:
        return True
    vals = fit_period if isinstance(fit_period, tuple) else (fit_period,)
    if not vals:
        return True
    for raw_v in vals:
        if raw_v is None:
            return True
        norm_v = _normalize_period_for_origin(raw_v, ok)
        try:
            fk, f_cmp = period_cmp_key(norm_v)
        except Exception:
            return True
        if (not (fk.startswith("iso:") and ok.startswith("iso:")) and fk != ok) or f_cmp > o_cmp:
            return True
    return False


# ---------------------------------------------------------------------------
# #604: Untokenized Brief Numbers, Codex Timeout Cost, OpenAI Model Check, Mac _proc
# ---------------------------------------------------------------------------

_BRIEF_REF_RE = re.compile(r"\{\{[^{}]*\}\}")
_BRIEF_CODE_BLOCK_RE = re.compile(r"```.*?```", re.S)
_BRIEF_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_BRIEF_URL_RE = re.compile(r"https?://\S+")
_BRIEF_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b|\b\d{4}-W\d{2}\b")
_BRIEF_LIST_NUM_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
_BRIEF_VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)*[a-z]?\b", re.I)
_BRIEF_CI_RANGE_RE = re.compile(r"\b2\.5%\s*[–—-]\s*97\.5%")
_BRIEF_CI_LABEL_RE = re.compile(
    r"\b(?:95|90|80|50|2\.5|97\.5)%\s*(?:ci|cri|ui|pi|credible|confidence|prediction|uncertainty|interval|coverage|quantile|percentile)\b",
    re.I,
)
_BRIEF_TYPED_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:[+-]?\$|\$[+-]?|[+-])?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\d+\.\d+%?|\d+%|\d{2,})(?![A-Za-z0-9_]|\.\d)"
    r"|(?<![A-Za-z0-9_.-])(?:[+-]?\$|\$[+-]?)\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)"
)


_BRIEF_STRIP_RES = (
    _BRIEF_CODE_BLOCK_RE, _BRIEF_INLINE_CODE_RE, _BRIEF_REF_RE, _BRIEF_URL_RE,
    _BRIEF_ISO_DATE_RE, _BRIEF_LIST_NUM_RE, _BRIEF_VERSION_RE, _BRIEF_CI_RANGE_RE, _BRIEF_CI_LABEL_RE,
)


def audit_untokenized_brief_numbers(raw_brief: str) -> list[str]:
    """Advisory audit: flag numeric literals in publication_brief.md outside {{R:...}} tokens (non-blocking)."""
    text = raw_brief
    for rx in _BRIEF_STRIP_RES:
        text = rx.sub(" ", text)
    flagged = [
        tok for m in _BRIEF_TYPED_NUM_RE.finditer(text)
        if not (len(tok := m.group(0)) == 4 and tok.isdigit() and 1900 <= int(tok) <= 2100)
    ]
    return list(dict.fromkeys(flagged))


def _extract_usage_dict(obj: Any) -> tuple[int, int, int]:
    if not isinstance(obj, Mapping):
        return 0, 0, 0
    inp = int(obj.get("input_tokens") or obj.get("prompt_tokens") or 0)
    out = int(obj.get("output_tokens") or obj.get("completion_tokens") or 0)
    det = obj.get("input_tokens_details") or obj.get("prompt_tokens_details")
    c_det = int(det.get("cached_tokens") or 0) if isinstance(det, Mapping) else 0
    return inp, c_det or int(obj.get("cached_input_tokens") or obj.get("cached_tokens") or 0), out


def _max_usage(best: tuple[int, int, int], ev: Mapping[str, Any], *sub_keys: str) -> tuple[int, int, int]:
    cands = [ev.get("usage")]
    for sk in sub_keys:
        if isinstance((sub := ev.get(sk)), Mapping):
            cands.append(sub.get("usage") or sub.get("total_token_usage"))
    for cand in cands:
        ci, cc, co = _extract_usage_dict(cand)
        if ci + co > best[0] + best[2]:
            best = (ci, cc, co)
    return best


def _scan_codex_session_usage(
    codex_home: Path,
    *,
    session_id: str | None = None,
    min_mtime: float | None = None,
) -> tuple[int, int, int]:
    sess_root = Path(codex_home) / "sessions"
    if not sess_root.is_dir() or (not session_id and min_mtime is None):
        return 0, 0, 0
    cand_files: list[tuple[float, Path]] = []
    for fp in sess_root.rglob("*.jsonl"):
        try:
            if not _is_reg(fp):
                continue
            mt = fp.stat().st_mtime
        except OSError:
            continue
        if session_id and session_id in fp.name:
            cand_files.append((mt + 1e9, fp))
        elif min_mtime is not None and mt >= float(min_mtime) - 0.05:
            cand_files.append((mt, fp))
    cand_files.sort(key=lambda pair: pair[0], reverse=True)
    for _, fp in cand_files[:3]:
        best = (0, 0, 0)
        matched_sid = not bool(session_id) or (session_id in fp.name)
        try:
            raw_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ev in _iter_json_dicts(raw_lines):
            pl = ev.get("payload")
            pl_id = str(pl.get("id") if isinstance(pl, dict) else "")
            if session_id and not matched_sid and session_id in (str(ev.get("session_id") or ""), str(ev.get("thread_id") or ""), pl_id):
                matched_sid = True
            payload = pl if isinstance(pl, dict) else ev
            best = _max_usage(best, ev, "payload")
            if isinstance((info := payload.get("info")), dict):
                best = _max_usage(best, {"usage": info.get("total_token_usage")})
        if matched_sid and best[0] + best[2] > 0:
            return best
    return 0, 0, 0


_CODEX_REJECT_MARKERS = ("approval request failed", "bwrap: No permissions", "No permissions to create a new namespace")


def parse_codex_stream_usage(
    lines: Sequence[str],
    *,
    model: str,
    prompt: str,
    codex_home: Path,
    timed_out: bool,
    estimate_cost_fn: Callable[[str, int, int, int], float],
    min_mtime: float | None = None,
) -> dict[str, Any]:
    """Parse Codex CLI JSONL output with invocation-bound fallback usage recovery."""
    in_tok = cache_tok = out_tok = commands_executed = commands_failed = out_chars = 0
    tool_rejections = sum(any(m in ln for m in _CODEX_REJECT_MARKERS) for ln in lines)
    fb = (0, 0, 0)
    final_text = ""
    session_id: str | None = None
    for ev in _iter_json_dicts(lines):
        etype = ev.get("type")
        if session_id is None and isinstance((sid := ev.get("thread_id") or ev.get("session_id")), str) and sid.strip():
            session_id = sid.strip()
        if etype == "turn.completed" and isinstance(ev.get("usage"), dict):
            ci, cc, co = _extract_usage_dict(ev["usage"])
            in_tok, cache_tok, out_tok = in_tok + ci, cache_tok + cc, out_tok + co
        else:
            fb = _max_usage(fb, ev, "response", "payload")
            if etype == "item.completed" and isinstance((it := ev.get("item")), dict):
                itype = it.get("type")
                if itype in ("agent_message", "reasoning") and isinstance((txt := it.get("text")), str):
                    out_chars += len(txt)
                    if itype == "agent_message":
                        final_text = txt
                elif itype == "command_execution":
                    commands_executed += 1
                    out_chars += len(str(it.get("command") or "")) + len(str(it.get("aggregated_output") or "")) // 4
                    if (ec := it.get("exit_code")) is not None and ec != 0:
                        commands_failed += 1
    if not (in_tok + out_tok):
        if fb[0] + fb[2] > 0:
            in_tok, cache_tok, out_tok = fb
        elif timed_out or commands_executed > 0 or out_chars > 0:
            si, sc, so = _scan_codex_session_usage(codex_home, session_id=session_id, min_mtime=min_mtime)
            if si + so > 0:
                in_tok, cache_tok, out_tok = si, sc, so
            else:
                in_tok = max(1, len(prompt) // 4) * max(1, commands_executed + 1)
                out_tok = max(1, max(out_chars // 4, 64 * max(1, commands_executed)))
    cost_usd = estimate_cost_fn(model, in_tok, cache_tok, out_tok)
    if cost_usd == 0.0 and in_tok + out_tok > 0:
        cost_usd = 0.0001
    return {
        "in_tok": in_tok, "cache_tok": cache_tok, "out_tok": out_tok, "cost_usd": cost_usd,
        "tool_rejections": tool_rejections, "commands_executed": commands_executed,
        "commands_failed": commands_failed, "final_text": final_text,
    }


def validate_openai_model_name(model: str | None, label: str = "model") -> None:
    """Reject non-OpenAI (e.g. Claude/Anthropic) model names at startup before any OpenAI API request."""
    if not model or not (low := str(model).strip().lower()):
        return
    if low.startswith(("claude", "anthropic/", "anthropic:")) or "claude-" in low:
        raise ValueError(f"OpenAI adapter received incompatible Anthropic/Claude {label}: {model!r}")


_DARWIN_CLI_PREFIXES: tuple[str, ...] = ("/bin/", "/usr/bin/", "/sbin/", "/usr/sbin/")


def _is_descendant_pid(pid: int, ancestor: int, ppid_map: Mapping[int, int]) -> bool:
    cur = pid
    seen: set[int] = set()
    while cur > 1 and cur not in seen:
        seen.add(cur)
        parent = ppid_map.get(cur)
        if parent is None:
            return False
        if parent == ancestor:
            return True
        cur = parent
    return False


def _darwin_pid_exec_path(lib: Any, pid: int, raw: bytes) -> str:
    nul = raw.find(b"\x00", 4) if len(raw) > 4 else -1
    if nul > 4:
        return raw[4:nul].decode("utf-8", errors="replace")
    fn = getattr(lib, "proc_pidpath", None)
    if fn is None:
        return ""
    try:
        pbuf = ctypes.create_string_buffer(4096)
        n = fn(int(pid), pbuf, ctypes.sizeof(pbuf))
        if isinstance(n, int) and n > 0:
            return pbuf.raw[:n].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    except Exception:
        pass
    return ""


def _darwin_alive(bsdinfo_fn: Callable[..., Any], lib: Any, pid: int) -> bool:
    st = bsdinfo_fn(pid, lib=lib)
    return st is not None and int(st.pbi_status) != 5


def darwin_find_pids_with_env_tokens(
    lib: Any,
    prot_pids: set[int],
    needles_b: tuple[bytes, ...],
    bsdinfo_fn: Callable[..., Any],
    parse_env_fn: Callable[[bytes], list[bytes]],
) -> tuple[set[int], bool]:
    """macOS KERN_PROCARGS2 token scan; flags inspection_ok=False for uninspectable child or recent orphan processes."""
    hits: set[int] = set()
    try:
        my_pid, my_uid = os.getpid(), os.getuid()
        my_info = bsdinfo_fn(my_pid, lib=lib)
        my_start = int(my_info.pbi_start_tvsec) if my_info is not None else 0
        argmax = 1024 * 1024
        am_val = ctypes.c_int(0)
        am_sz = ctypes.c_size_t(ctypes.sizeof(am_val))
        if lib.sysctl((ctypes.c_int * 2)(1, 8), 2, ctypes.byref(am_val), ctypes.byref(am_sz), None, 0) == 0 and am_val.value > 0:
            argmax = min(max(int(am_val.value), 262144), 2 * 1024 * 1024)
        if (nbytes_est := lib.proc_listpids(1, 0, None, 0)) <= 0:
            return set(), False
        pbuf = (ctypes.c_int32 * (nbytes_est // 4 + 64))()
        if (nbytes := lib.proc_listpids(1, 0, pbuf, ctypes.sizeof(pbuf))) < 0:
            return set(), False
        infos, ppid_map = {}, {}
        for i in range(max(0, nbytes // 4)):
            pid = int(pbuf[i])
            if pid > 1 and (inf := bsdinfo_fn(pid, lib=lib)) is not None:
                infos[pid], ppid_map[pid] = inf, int(inf.pbi_ppid)
        argbuf, uninspectable = ctypes.create_string_buffer(argmax), False
        for pid, info in infos.items():
            if pid in prot_pids or int(info.pbi_status) == 5:
                continue
            sz = ctypes.c_size_t(len(argbuf))
            ok_sys = lib.sysctl((ctypes.c_int * 3)(1, 49, pid), 3, argbuf, ctypes.byref(sz), None, 0) == 0 and sz.value >= 4
            raw = argbuf.raw[: sz.value] if ok_sys else b""
            if env_items := (parse_env_fn(raw) if raw else []):
                if any(nb in env_items for nb in needles_b):
                    hits.add(pid)
                continue
            if int(info.pbi_uid) != my_uid:
                continue
            is_desc = _is_descendant_pid(pid, my_pid, ppid_map)
            exec_p = _darwin_pid_exec_path(lib, pid, raw)
            is_recent_orphan = (
                int(info.pbi_ppid) == 1 and my_start > 0 and int(info.pbi_start_tvsec) >= my_start
                and (not exec_p or exec_p.startswith(_DARWIN_CLI_PREFIXES))
            )
            if (is_desc or is_recent_orphan) and _darwin_alive(bsdinfo_fn, lib, pid):
                import time as _t

                _t.sleep(0.05)
                if _darwin_alive(bsdinfo_fn, lib, pid):
                    uninspectable = True
        return hits, not uninspectable
    except Exception:
        return set(), False
