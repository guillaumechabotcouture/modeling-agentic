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
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.host_data import parse_period_key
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
    "ks_2samp_stat",
    "legacy_holdout_cap_viols",
    "lines_have_successful_result",
    "log_has_successful_result",
    "openai_parse_usage",
    "openai_retry_delay",
    "parse_cleanroom_response_json",
    "parse_codex_stream_usage",
    "parse_host_runner_argv",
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
    "worst_skill_failure",
]

# ---------------------------------------------------------------------------
# #597: Stage-1 Visible Sources Sanitization, Driver Target Guard, & Leak Scan
# ---------------------------------------------------------------------------

STAGE1_VISIBLE_SOURCE_KEYS: tuple[str, ...] = ("url", "citation", "sha256")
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
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d{1,3}(?:,\d{3})+|-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_KEY_COLS = frozenset({"period", "stratum", "scenario", "draw_id", "seed"})


def validate_literature_evidence(csv_path: Path) -> pd.DataFrame | None:
    """Validate optional structured Stage-1 literature_evidence.csv (no free-text columns allowed)."""
    p = Path(csv_path)
    if p.is_symlink():
        raise SchemaError(f"Symlink forbidden for literature_evidence.csv: {p}")
    if not p.exists():
        return None
    if not p.is_file():
        raise SchemaError(f"literature_evidence.csv must be a regular file: {p}")
    try:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise SchemaError(f"Failed reading literature_evidence.csv: {exc}") from exc
    cols = [str(c).strip() for c in df.columns]
    req = set(LITERATURE_EVIDENCE_COLUMNS)
    missing = sorted(req - set(cols))
    extra = sorted(set(cols) - req)
    if missing or extra or len(cols) != len(req):
        raise SchemaError(
            f"literature_evidence.csv must have exact columns {list(LITERATURE_EVIDENCE_COLUMNS)} "
            f"(missing={missing}, extra={extra})"
        )
    df.columns = cols
    clean_rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        rec: dict[str, Any] = {}
        for c in _EVIDENCE_TEXT_COLS:
            rec[c] = str(row[c]).strip()
        for req_s in ("parameter", "unit", "source_url_or_doi"):
            if not rec[req_s]:
                raise SchemaError(f"literature_evidence.csv row {idx}: missing required {req_s!r}")
        val = _try_parse_cell_float(row["value"])
        if val is None:
            raise SchemaError(f"literature_evidence.csv row {idx}: 'value' must be finite numeric, got {row['value']!r}")
        rec["value"] = val
        for bound_c in ("low", "high"):
            raw_b = str(row[bound_c]).strip()
            if not raw_b:
                rec[bound_c] = ""
            else:
                bv = _try_parse_cell_float(raw_b)
                if bv is None:
                    raise SchemaError(f"literature_evidence.csv row {idx}: {bound_c!r} must be finite numeric, got {raw_b!r}")
                rec[bound_c] = bv
        if rec["low"] != "" and rec["high"] != "":
            if float(rec["low"]) > float(rec["high"]) + 1e-9:
                raise SchemaError(f"literature_evidence.csv row {idx}: low ({rec['low']}) > high ({rec['high']})")
            if not (float(rec["low"]) - 1e-9 <= val <= float(rec["high"]) + 1e-9):
                raise SchemaError(f"literature_evidence.csv row {idx}: value ({val}) outside [low, high]")
        clean_rows.append(rec)
    return pd.DataFrame(clean_rows, columns=list(LITERATURE_EVIDENCE_COLUMNS))


def sanitize_visible_sources(sources_doc: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Strip free-text retrieval notes and ancillary metadata from builder-visible sources.json."""
    entries = sources_doc.get("sources") if isinstance(sources_doc, Mapping) else None
    if not isinstance(entries, list):
        return {"sources": []}
    out: list[dict[str, str]] = []
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        clean = {
            k: str(item[k]).strip()
            for k in STAGE1_VISIBLE_SOURCE_KEYS
            if isinstance(item.get(k), str) and str(item[k]).strip()
        }
        out.append(clean)
    return {"sources": out}


def check_driver_no_target_cols(driver_name: str, columns: Sequence[str], targets: Sequence[str]) -> None:
    """Reject any driver CSV whose columns overlap with declared/observed study targets."""
    t_lower = {str(t).strip().lower(): str(t) for t in targets if str(t).strip()}
    bad = [str(c) for c in columns if str(c).strip().lower() in t_lower]
    if bad:
        raise SchemaError(
            f"Driver CSV {driver_name!r} contains target column(s) {sorted(bad)} "
            "(driver files cannot carry study target series)"
        )


def _cmp_key_local(kind: str, key: Any) -> Any:
    return key[1] if kind.startswith("iso:") else key


def _is_distinctive_holdout_val(val: float, period_ints: set[int]) -> bool:
    if not math.isfinite(val):
        return False
    av = abs(val)
    is_int = abs(val - round(val)) < 1e-9
    if is_int:
        iv = int(round(av))
        if iv < 100:
            return False
        if iv in period_ints:
            return False
        return True
    # Decimal value (e.g., rates/proportions or precise counts): require >=2 decimal digits or >=10
    frac = f"{av:.8f}".rstrip("0").split(".", 1)[-1]
    return len(frac) >= 2 or av >= 10.0


def _collect_distinctive_holdout_values(
    holdout_df: pd.DataFrame,
    visible_df: pd.DataFrame,
    targets: Sequence[str],
) -> tuple[list[tuple[str, float]], set[int]]:
    period_ints: set[int] = set()
    for df in (visible_df, holdout_df):
        if "period" not in df.columns:
            continue
        for raw_p in df["period"].tolist():
            s = str(raw_p).strip()
            if s.isdigit():
                period_ints.add(int(s))
            elif len(s) >= 4 and s[:4].isdigit():
                period_ints.add(int(s[:4]))

    vis_vals: list[float] = []
    for col in targets:
        if col in visible_df.columns:
            arr = pd.to_numeric(visible_df[col], errors="coerce").to_numpy(dtype=float)
            vis_vals.extend(float(x) for x in arr if math.isfinite(float(x)))

    distinctive: list[tuple[str, float]] = []
    seen_pairs: set[tuple[str, float]] = set()
    for col in targets:
        if col not in holdout_df.columns:
            continue
        arr = pd.to_numeric(holdout_df[col], errors="coerce").to_numpy(dtype=float)
        for raw_v in arr:
            v = float(raw_v)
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
        for col, hv in hold_vals:
            tol = max(1e-9, 1e-6 * abs(hv))
            if abs(t_val - hv) <= tol:
                raise SchemaError(
                    f"Stage-1 holdout leak detected in builder-visible {fname}: "
                    f"token {raw_tok!r} matches sealed holdout {col}={hv}"
                )


def _try_parse_cell_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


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
                    if ev_val is None:
                        continue
                    for tcol, hv in hold_vals:
                        if abs(ev_val - hv) <= max(1e-9, 1e-6 * abs(hv)):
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
    for _, row in holdout_df.iterrows():
        pk_kind, pk_val = parse_period_key(row["period"])
        ck = _cmp_key_local(pk_kind, pk_val)
        tvals = {col: float(row[col]) for col in targets if col in holdout_df.columns}
        st_lbl = str(row["stratum"]).strip() if has_h_s else ""
        if has_h_s:
            h_by_ps[(ck, st_lbl)] = tvals
        h_by_p.setdefault(ck, []).append((st_lbl, tvals))

    for drv_name, ddf in sorted(drivers.items()):
        if ddf.empty or "period" not in ddf.columns:
            continue
        non_key_cols = [c for c in ddf.columns if c not in _KEY_COLS]
        # 2a. Scan any non-numeric text cells in visible driver CSVs (pre- or post-cutoff)
        if hold_vals:
            for dcol in non_key_cols:
                if not pd.api.types.is_numeric_dtype(ddf[dcol]):
                    txt_vals = [str(v) for v in ddf[dcol].dropna().tolist() if _try_parse_cell_float(v) is None]
                    if txt_vals:
                        _scan_text_for_holdout_vals(f"drivers/{drv_name}.csv:{dcol}", "\n".join(txt_vals), hold_vals)
        # 2b. Aligned post-cutoff numeric comparison (handles stratified vs unstratified, mixed dtypes, and partial copies)
        has_d_s = "stratum" in ddf.columns
        aligned_by_series: dict[str, list[tuple[Mapping[str, Any], dict[str, float]]]] = {}
        for _, row in ddf.iterrows():
            pk_kind, pk_val = parse_period_key(row["period"])
            ck = _cmp_key_local(pk_kind, pk_val)
            if ck <= holdout_origin_cmp:
                continue
            if has_h_s and has_d_s:
                st_lbl = str(row["stratum"]).strip()
                tvals = h_by_ps.get((ck, st_lbl))
                if tvals is not None:
                    aligned_by_series.setdefault(st_lbl, []).append((row, tvals))
            else:
                for st_lbl, tvals in h_by_p.get(ck, ()):
                    aligned_by_series.setdefault(st_lbl, []).append((row, tvals))
        if not aligned_by_series:
            continue
        for dcol in non_key_cols:
            for tcol in targets:
                for _, pairs in aligned_by_series.items():
                    matched_n = 0
                    distinctive_n = 0
                    numeric_n = 0
                    for row, tvals in pairs:
                        dv = _try_parse_cell_float(row[dcol])
                        hv = tvals.get(tcol)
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


def _fail_v(code: FailureCode, subject: str, detail: str, observed: float | None = None, limit: float | None = None) -> Violation:
    return Violation(code, CheckState.FAIL, subject, observed=observed, limit=limit, detail=detail)


def resolve_health_direction(target: TargetSpec) -> bool | None:
    """Return True if higher is better (benefit), False if lower is better (burden), None if ambiguous."""
    explicit = getattr(target, "health_direction", None)
    if explicit == "benefit":
        return True
    if explicit == "burden":
        return False
    low = re.sub(r"[^a-z0-9]+", "_", target.target_id.strip().lower()).strip("_")
    toks = set(low.split("_")) if low else set()
    has_inv = bool(toks & _BENEFIT_INV_TOKS)
    if any(p in low for p in _BURDEN_PHRASES) or bool(toks & {"daly", "dalys", "yll", "yld"}):
        return True if has_inv else False
    if any(p in low for p in _BENEFIT_PHRASES):
        if toks & {"lost", "loss", "burden"}:
            return None
        return True
    has_ben_base = ("life_year" in low or "life_years" in low or bool(toks & {"qaly", "qalys", "lyg"}))
    has_burden = bool(toks & _BURDEN_TOKS)
    has_gain = bool(toks & _BENEFIT_GAIN_TOKS)
    if has_inv:
        if has_burden or has_ben_base or not (toks & {"lost", "loss"}):
            return True
    if has_ben_base and not has_burden:
        return True
    if has_burden and not has_ben_base and not has_gain:
        return False
    if has_gain and not has_burden:
        return True
    return None


def _cost_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {t for t in re.split(r"[^a-z0-9]+", text.strip().lower()) if t}


def _is_unambiguous_total_cost(target: TargetSpec) -> bool:
    id_toks = _cost_tokens(target.target_id)
    if not (id_toks & _TOTAL_ID_CORE_TOKS) or not (id_toks & _TOTAL_ID_COST_TOKS):
        return False
    for tok in id_toks:
        if tok in _TOTAL_ID_MOD_TOKS:
            continue
        if re.fullmatch(r"(?:usd)?\d{4}", tok):
            continue
        return False
    return True


def _cost_stem(target: TargetSpec) -> tuple[str, ...]:
    raw = [t for t in re.split(r"[^a-z0-9]+", target.target_id.strip().lower()) if t]
    return tuple(t for t in raw if t not in _DISC_STEM_TOKS)


def _is_discounted_cost(target: TargetSpec) -> bool:
    return "discounted" in _cost_tokens(target.cost_basis)


def _select_lever_cost_cols(lkey: str, cands: Sequence[TargetSpec]) -> tuple[list[str], list[Violation]]:
    explicit_comps = [t for t in cands if getattr(t, "cost_role", None) == "component"]
    unroled = [t for t in cands if getattr(t, "cost_role", None) is None]
    if explicit_comps:
        if any("net" in _cost_tokens(t.cost_basis) for t in unroled):
            ids = [t.target_id for t in cands]
            return [], [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"cea:cost_selection:{lkey}", f"ambiguous mix of explicit component and net cost for lever {lkey}: {ids}")]
        comp_stems = {_cost_stem(t) for t in explicit_comps}
        extra = [t for t in unroled if _cost_stem(t) not in comp_stems]
        if extra:
            ids = [t.target_id for t in extra]
            return [], [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"cea:cost_selection:{lkey}", f"unroled lever cost(s) {ids} alongside explicit cost_role='component'; declare cost_role on all components")]
        return [t.target_id for t in explicit_comps], []
    net_c = [t for t in unroled if "net" in _cost_tokens(t.cost_basis)]
    if net_c:
        undisc_n = [t for t in net_c if not _is_discounted_cost(t)]
        use_n = undisc_n or net_c
        if len(use_n) > 1:
            ids = [t.target_id for t in use_n]
            return [], [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"cea:cost_selection:{lkey}", f"multiple net costs for lever {lkey}: {ids}")]
        return [use_n[0].target_id], []
    by_stem: dict[tuple[str, ...], list[TargetSpec]] = {}
    for t in unroled:
        by_stem.setdefault(_cost_stem(t), []).append(t)
    has_undisc_any = any(not _is_discounted_cost(t) for t in unroled)
    has_disc_only_stem = any(all(_is_discounted_cost(t) for t in grp) for grp in by_stem.values())
    if has_undisc_any and has_disc_only_stem:
        ids = [t.target_id for t in unroled]
        return [], [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"cea:cost_selection:{lkey}", f"mixed undiscounted/discounted gross costs {ids} for lever {lkey}; declare cost_role='component' explicitly")]
    chosen: list[str] = []
    for grp in by_stem.values():
        undisc_g = [t for t in grp if not _is_discounted_cost(t)]
        for t in (undisc_g if undisc_g else grp):
            chosen.append(t.target_id)
    return chosen, []


def select_cea_cost_cols(
    targets: Sequence[TargetSpec],
    avail: set[str],
) -> tuple[list[str], str, list[Violation]]:
    """Select CEA cost column(s) without dropping lever costs or double-counting totals; fail closed on ambiguity."""
    cost_ts = [t for t in targets if t.kind == "cost_flow" and t.target_id in avail]
    if not cost_ts:
        return [], "", []
    perspectives = sorted({t.perspective for t in cost_ts}, key=lambda x: "" if x is None else str(x))
    persp = "payer" if "payer" in perspectives else perspectives[0]
    scoped = [t for t in cost_ts if t.perspective == persp]
    unattached = [t for t in scoped if t.lever_id is None and t.lever_priced_id is None]
    attached = [t for t in scoped if t.lever_id is not None or t.lever_priced_id is not None]

    # 1. Explicit cost_role == "total" takes precedence (fail closed if >1 total in same perspective)
    explicit_totals = [t for t in scoped if getattr(t, "cost_role", None) == "total"]
    if explicit_totals:
        if len(explicit_totals) > 1:
            ids = [t.target_id for t in explicit_totals]
            return [], "", [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "cea:cost_selection", f"multiple cost_role='total' targets: {ids}")]
        return [explicit_totals[0].target_id], explicit_totals[0].target_id, []

    # 2. Check unattached columns when no explicit total is declared
    comp_unattached: list[TargetSpec] = []
    inferred_totals: list[TargetSpec] = []
    ambiguous_unattached: list[TargetSpec] = []
    for t in unattached:
        role = getattr(t, "cost_role", None)
        if role == "component":
            comp_unattached.append(t)
        elif _is_unambiguous_total_cost(t):
            inferred_totals.append(t)
        else:
            ambiguous_unattached.append(t)

    if inferred_totals:
        if len(inferred_totals) > 1:
            undisc = [t for t in inferred_totals if not _is_discounted_cost(t)]
            net_only = [t for t in (undisc or inferred_totals) if "net" in _cost_tokens(t.cost_basis) or "net" in _cost_tokens(t.target_id)]
            picked = net_only if len(net_only) == 1 else (undisc if len(undisc) == 1 else [])
            if len(picked) == 1:
                return [picked[0].target_id], picked[0].target_id, []
            ids = [t.target_id for t in inferred_totals]
            return [], "", [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "cea:cost_selection", f"ambiguous total cost targets {ids}; declare cost_role='total'")]
        return [inferred_totals[0].target_id], inferred_totals[0].target_id, []

    if ambiguous_unattached:
        if not attached and not comp_unattached and len(ambiguous_unattached) == 1:
            return [ambiguous_unattached[0].target_id], ambiguous_unattached[0].target_id, []
        ids = [t.target_id for t in ambiguous_unattached]
        return [], "", [
            _fail_v(
                FailureCode.SCHEMA_VALIDATION_ERROR,
                "cea:cost_selection",
                f"ambiguous unattached cost target(s) {ids} alongside other cost_flow targets; "
                "declare cost_role='total' or cost_role='component' in manifest",
            )
        ]

    # 3. Sum unattached component costs + ALL non-redundant per-lever costs
    chosen_ids: list[str] = [t.target_id for t in comp_unattached]
    by_lever: dict[str, list[TargetSpec]] = {}
    for t in attached:
        lkey = str(t.lever_id or t.lever_priced_id)
        by_lever.setdefault(lkey, []).append(t)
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
        o_kind, o_val = parse_period_key(origin)
    except Exception as exc:
        return None, [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:origin", f"invalid origin {origin!r}: {exc}")]
    o_cmp = _cmp_key_local(o_kind, o_val)
    keep: list[bool] = []
    for raw_p in scen_df["period"].tolist():
        try:
            p_kind, p_val = parse_period_key(raw_p)
        except Exception as exc:
            return None, [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:origin", f"invalid scenario period {raw_p!r}: {exc}")]
        cross_iso = o_kind.startswith("iso:") and p_kind.startswith("iso:")
        if not cross_iso and p_kind != o_kind:
            return None, [
                _fail_v(
                    FailureCode.SCHEMA_VALIDATION_ERROR,
                    "scenarios:origin",
                    f"scenario period kind {p_kind!r} incompatible with origin kind {o_kind!r}",
                )
            ]
        keep.append(_cmp_key_local(p_kind, p_val) > o_cmp)
    filtered = scen_df.loc[keep].copy()
    if filtered.empty:
        return None, [_fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "scenarios:origin", f"no scenario rows strictly after origin {origin!r}")]
    return filtered, []


# ---------------------------------------------------------------------------
# #599: Host-Authored reproduce.py Canonical Exclusion & Unscored Look Release
# ---------------------------------------------------------------------------

HOST_REPRODUCE_TEMPLATE = '''#!/usr/bin/env python3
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


def render_host_reproduce_source(is_deep: bool) -> str:
    """Render canonical host-authored DMB reproduce.py source."""
    return HOST_REPRODUCE_TEMPLATE.format(preflight_flags=[] if is_deep else ["--standard"])


_CANONICAL_REPRODUCE_BYTES: frozenset[bytes] = frozenset({
    render_host_reproduce_source(True).encode("utf-8"),
    render_host_reproduce_source(False).encode("utf-8"),
})


def is_host_authored_reproduce_py(path: Path, model_dir: Path) -> bool:
    """Return True ONLY when path is model/reproduce.py matching an exact canonical host export template."""
    try:
        if path.name != "reproduce.py" or path.parent.resolve() != model_dir.resolve():
            return False
        if path.is_symlink() or not path.is_file():
            return False
        return path.read_bytes() in _CANONICAL_REPRODUCE_BYTES
    except OSError:
        return False


def has_valid_holdout_receipt_on_disk(app_root: Path) -> bool:
    """Return True if output/host_holdout_receipt.json already holds a non-INVALID committed receipt."""
    rp = Path(app_root) / "output" / "host_holdout_receipt.json"
    if rp.is_symlink() or not rp.is_file():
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
    return bool(has_rep or (isinstance(verdict, str) and verdict in ("CERTIFIED", "SCOPED", "WITHHELD")))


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
    for key in _LOOK_KEYS_L:
        if key in raw:
            val = raw[key]
            if isinstance(val, bool) or not isinstance(val, int) or val != 0:
                return False, f"holdout_ledger_{key}_nonzero"
    for key in _NONEMPTY_LEDGER_KEYS_L:
        if key in raw and (not isinstance(raw[key], (list, dict)) or len(raw[key]) != 0):
            return False, f"holdout_ledger_{key}_nonempty"
    for key in _ACTIVE_RES_KEYS_L:
        if raw.get(key) is not None:
            return False, f"holdout_ledger_{key}_active"
    return True, None


def collect_fit_provenance(app_root: Path, manifest: Any, eff_key: str, origin: Any) -> tuple[dict[str, Any], bool]:
    """Collect optional fit_max_period metadata per active hypothesis and flag any fold fitted past origin."""
    meta: dict[str, Any] = {}
    by_hyp: dict[str, dict[str, Any]] = {}
    exceeds = False
    for hyp in manifest.active_hypotheses:
        m_fp = read_posterior_fit_max_period(app_root / hyp.posterior_path)
        h_rec: dict[str, Any] = {}
        if m_fp is not None:
            m_lbl = str(m_fp[-1] if isinstance(m_fp, tuple) else m_fp)
            h_rec["main_fit_max_period"] = m_lbl
            meta.setdefault("main_fit_max_period", m_lbl)
        f_rel = hyp.fold_posteriors.get(eff_key)
        if f_rel:
            f_fp = read_posterior_fit_max_period(app_root / f_rel)
            if f_fp is not None:
                f_lbl = str(f_fp[-1] if isinstance(f_fp, tuple) else f_fp)
                h_exc = period_exceeds_origin(f_fp, origin)
                h_rec["fold_fit_max_period"] = f_lbl
                h_rec["exceeds_origin"] = h_exc
                if h_exc:
                    exceeds = True
                    meta["fold_fit_max_period"] = f_lbl
                    meta["fold_fit_period_exceeds_origin"] = True
                else:
                    meta.setdefault("fold_fit_max_period", f_lbl)
        if h_rec:
            by_hyp[hyp.id] = h_rec
    if by_hyp:
        meta["fit_max_period_by_hypothesis"] = by_hyp
    return meta, exceeds


def openai_retry_delay(attempt: int, schedule: tuple[float, ...], headers: Any = None) -> float:
    """Compute bounded retry backoff honoring numeric Retry-After headers when present."""
    raw = headers.get("Retry-After") if headers is not None and hasattr(headers, "get") else None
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
    if not isinstance(usage, dict):
        return 0, 0, 0
    in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    return in_tok, cached or int(usage.get("cached_input_tokens") or 0), out_tok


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
    if cfg.stage2a_receipt is not None and digest != cfg.stage2a_receipt.committed_digest:
        return f"digest {digest} != stage2a_receipt.committed_digest {cfg.stage2a_receipt.committed_digest}"
    if cfg.stage2a_receipt is not None and not cfg.stage2a_receipt.decision.stage2a_unlock_allowed:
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


def lines_have_successful_result(lines: Sequence[str]) -> bool:
    """Return True when streamed CLI JSONL lines end in a clean non-error final result."""
    saw_ok = False
    for raw in lines:
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "result":
            if bool(ev.get("is_error")) or str(ev.get("subtype") or "").startswith("error"):
                saw_ok = False
            else:
                saw_ok = True
        elif etype == "turn.completed":
            saw_ok = True
        elif etype in ("turn.failed", "error"):
            saw_ok = False
    return saw_ok


def log_has_successful_result(log_path: Path | None) -> bool:
    """Return True when a CLI JSONL log recorded a clean non-error final result line before slow exit."""
    if log_path is None:
        return False
    p = Path(log_path)
    if p.is_symlink() or not p.is_file():
        return False
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    return lines_have_successful_result(lines)


def resolve_attempt_log_path(log_path: Path | None, res: Mapping[str, Any]) -> Path | None:
    """Resolve the actual final-attempt JSONL log path across provider retries and model fallbacks."""
    if res.get("log_path"):
        return Path(str(res["log_path"]))
    if log_path is None:
        return None
    p = Path(log_path)
    if bool(res.get("fallback_triggered")):
        fb = p.with_name(f"{p.stem}_fallback{p.suffix}")
        if fb.is_file() and not fb.is_symlink():
            return fb
    n_ret = res.get("n_retries")
    if isinstance(n_ret, int) and not isinstance(n_ret, bool) and n_ret > 0:
        rp = p.with_name(f"{p.stem}_retry{n_ret}{p.suffix}")
        if rp.is_file() and not rp.is_symlink():
            return rp
    return p


def check_stage1_cli_result(
    res: Mapping[str, Any], staging_dir: Path, log_path: Path, *, ok_q: bool = True
) -> Mapping[str, Any]:
    """Validate Stage-1 CLI result requiring confirmed process quiescence and rejecting timed-out partial output."""
    if not ok_q:
        raise SchemaError("Stage-1 process quiescence verification failed before sealing")
    if int(res.get("rc", 1)) == 0 and not bool(res.get("timed_out", False)):
        return res
    if bool(res.get("timed_out", False)):
        raise RuntimeError(f"Stage-1 acquisition CLI timed out (rc={res.get('rc')})")
    eff_log = resolve_attempt_log_path(log_path, res)
    if "result_received" in res:
        ok_res = bool(res.get("result_received"))
    else:
        ok_res = log_has_successful_result(eff_log)
    req_files = ("observations.csv", "sources.json", "study_proposal.yaml")
    has_complete = all(
        (staging_dir / "data_collected" / fn).is_file() and not (staging_dir / "data_collected" / fn).is_symlink()
        for fn in req_files
    )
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
    if review_ledger is None:
        return []
    findings = getattr(review_ledger, "findings", ()) or ()
    closures = getattr(review_ledger, "closures", ()) or ()
    if not findings:
        return []
    open_ids = {f.finding_id for f in review_ledger.open_findings(committed_digest)} if hasattr(review_ledger, "open_findings") else set()
    latest_by_id: dict[str, Any] = {}
    for ev in closures:
        fid = getattr(ev, "finding_id", None)
        if fid:
            latest_by_id[str(fid)] = ev
    out: list[dict[str, Any]] = []
    for f in findings:
        fid = str(f.finding_id)
        cl = latest_by_id.get(fid)
        status = "open" if fid in open_ids else (str(getattr(cl, "resolution", "resolved")) if cl is not None else "resolved")
        rec: dict[str, Any] = {
            "finding_id": fid,
            "check": str(f.check),
            "impact": str(f.impact),
            "remediation": str(f.remediation),
            "status": status,
        }
        if cl is not None:
            rec["closure_resolution"] = str(getattr(cl, "resolution", ""))
            rec["evidence_note"] = str(getattr(cl, "evidence_note", ""))
            rec["reviewed_artifact_digest"] = str(getattr(cl, "reviewed_artifact_digest", ""))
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
    rolling_csv: Path | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build deduplicated (forbidden_roots, rolling_forbidden_roots) isolating vault, private notes, and all rolling copies."""
    extra_f: list[str] = []
    extra_r: list[str] = []
    if vault_dir is not None:
        extra_f.append(str(Path(vault_dir).resolve()))
    if state_dir is not None:
        st = Path(state_dir)
        extra_f.extend([
            str((st / "holdout_ledger.json").resolve()),
            str((st / "host_spec" / "obs_rolling.csv").resolve()),
            str((st / "host_spec" / "sources_host.json").resolve()),
        ])
        extra_r.extend([
            str((st / "branches").resolve()),
            str((st / "salvage").resolve()),
            str((st / "sprints").resolve()),
        ])
    if base_dir is not None:
        extra_f.append(str((Path(base_dir) / "sources_host.json").resolve()))
    if rolling_csv is not None:
        extra_f.append(str(Path(rolling_csv).resolve()))
    if holdout_csv is not None:
        extra_f.append(str(Path(holdout_csv).resolve()))
    if app_dir is not None:
        extra_r.append(str((Path(app_dir) / "data_collected").resolve()))
    return tuple(dict.fromkeys((*existing_forb, *extra_f))), tuple(dict.fromkeys((*existing_roll, *extra_r)))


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
        r_dict["rolling_mode"] = "retrospective_replay"
        r_dict["independent_out_of_sample"] = False
        return []
    r_dict["fold_key"] = fold_key
    if fit_exceeds:
        r_dict["rolling_mode"] = "unverified_future_fit_fold"
        r_dict["independent_out_of_sample"] = False
        r_dict["fold_fit_period_exceeds_origin"] = True
        if not draws_distinct:
            r_dict["fold_identical_to_full"] = True
        if require_fold:
            msg = "fold posterior fit_max_period exceeds rolling origin or is malformed"
            return [Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.FAIL, "rolling:fold_provenance", detail=msg)]
        return []
    if not draws_distinct:
        r_dict["rolling_mode"] = "unverified_duplicate_fold"
        r_dict["independent_out_of_sample"] = False
        r_dict["fold_identical_to_full"] = True
        if require_fold:
            msg = "fold posterior draws are identical to full posterior"
            return [Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.FAIL, "rolling:fold_provenance", detail=msg)]
        return []
    r_dict["rolling_mode"] = "out_of_sample" if fold_audited else "unverified_fold_audit"
    r_dict["independent_out_of_sample"] = bool(fold_audited)
    return []


# ---------------------------------------------------------------------------
# #602 & #604: Holdout Verdict Cap (Option B) & Target-Scaled CRPS
# ---------------------------------------------------------------------------


def _fin_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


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
        if mod_w is None or isinstance(mod_w, bool) or not math.isfinite(mod_w):
            continue
        if pers_w is None or isinstance(pers_w, bool) or not math.isfinite(pers_w):
            continue
        mv, pv = float(mod_w), float(pers_w)
        if pv < policy.persistence_skill_min_wape:
            continue
        lim = pv * (1.0 + tol)
        if not math.isfinite(lim) or mv <= lim:
            continue
        score = (float("inf") if lim <= 0.0 else (mv / lim), mv - lim)
        if worst is None or score > worst[0]:
            worst = (score, label, mv, pv, lim)
    return worst


def persistence_skill_viol(
    split: str,
    pairs: Sequence[tuple[str, float | None, float | None]],
    policy: PolicyThresholds,
    *,
    independent_oos: bool = False,
) -> list[Violation]:
    """Emit persistence-skill violation for train, rolling, or holdout (Option B: cap holdout at SCOPED)."""
    if split not in ("train", "rolling", "holdout"):
        return []
    tol_ovr = policy.holdout_persistence_tol if split == "holdout" else None
    worst = worst_skill_failure(pairs, policy, tol_override=tol_ovr)
    if worst is None:
        return []
    _, label, mv, pv, lim = worst
    tag = f" {label}" if label else ""
    if split == "train":
        msg = f"train{tag} WAPE {mv:.4f} > persistence skill limit {lim:.4f} (persistence WAPE {pv:.4f})"
        return [_fail_v(FailureCode.TRAIN_FIT_FAIL, "train:persistence_skill", msg, _fin_opt(mv), _fin_opt(lim))]
    if split == "holdout":
        msg = f"holdout{tag} WAPE {mv:.4f} > persistence cap {lim:.4f} (persistence WAPE {pv:.4f}); capping verdict at SCOPED"
        return [_fail_v(FailureCode.OOS_ROLLING_FIT_RESTRICT, "holdout:persistence_skill", msg, _fin_opt(mv), _fin_opt(lim))]
    if independent_oos:
        msg = f"independent OOS rolling{tag} WAPE {mv:.4f} > persistence skill limit {lim:.4f} (persistence WAPE {pv:.4f})"
        return [_fail_v(FailureCode.OOS_ROLLING_FIT_RESTRICT, "rolling:persistence_skill", msg, _fin_opt(mv), _fin_opt(lim))]
    msg = f"rolling{tag} WAPE {mv:.4f} > persistence skill limit {lim:.4f} (persistence WAPE {pv:.4f})"
    return [_fail_v(FailureCode.ROLLING_FIT_FAIL, "rolling:persistence_skill", msg, _fin_opt(mv), _fin_opt(lim))]


def holdout_coverage_viol(
    split: str,
    coverage_95: float | None,
    n_rows: int,
    policy: PolicyThresholds,
) -> list[Violation]:
    """Emit RESTRICT_CLAIMS violation capping verdict at SCOPED when holdout 95% coverage collapses."""
    if split != "holdout" or n_rows < int(policy.holdout_min_rows):
        return []
    if coverage_95 is None or isinstance(coverage_95, bool) or not math.isfinite(float(coverage_95)):
        return []
    cov = float(coverage_95)
    lim = float(policy.holdout_coverage_min)
    if cov >= lim:
        return []
    msg = f"holdout 95% coverage {cov:.4f} < {lim:.2f} across n_rows={n_rows}; capping verdict at SCOPED"
    return [_fail_v(FailureCode.OOS_ROLLING_FIT_RESTRICT, "holdout:coverage", msg, _fin_opt(cov), _fin_opt(lim))]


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


def ks_2samp_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Exact pure-NumPy two-sample Kolmogorov-Smirnov statistic D = sup_x |F_a(x) - F_b(x)|."""
    xa = np.sort(np.asarray(a, dtype=float).ravel())
    xb = np.sort(np.asarray(b, dtype=float).ravel())
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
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
    near_draw_all = True
    dist_dup_all = True
    for k in shared:
        va = np.asarray(full_cols[k], dtype=float).ravel()
        vb = np.asarray(fold_cols[k], dtype=float).ravel()
        va = va[np.isfinite(va)]
        vb = vb[np.isfinite(vb)]
        if va.size == 0 or vb.size == 0:
            return False
        sa, sb = np.sort(va), np.sort(vb)
        sd_a = float(np.std(sa))
        sd_b = float(np.std(sb))
        sd_pool = max(sd_a, sd_b)
        mag = max(float(np.max(np.abs(sa))), float(np.max(np.abs(sb))), 1e-30)
        scale = sd_pool if sd_pool > 0.0 else mag
        draw_tol = max(1e-3 * sd_pool, 1e-7 * mag)
        ks = ks_2samp_stat(sa, sb)
        if sa.size != sb.size or float(np.max(np.abs(sa - sb))) > draw_tol or (sd_pool > 0.0 and ks > 0.05):
            near_draw_all = False
        mean_diff = abs(float(np.mean(sa)) - float(np.mean(sb)))
        sd_diff = abs(sd_a - sd_b)
        if not (mean_diff <= 0.01 * scale and sd_diff <= 0.01 * scale and ks <= 0.025):
            dist_dup_all = False
    return near_draw_all or dist_dup_all


def _decode_prov_items(raw: Any) -> tuple[Any, ...]:
    arr = np.asarray(raw).ravel()
    out: list[Any] = []
    for item in arr.tolist():
        val = item.decode("utf-8", errors="replace") if isinstance(item, (bytes, bytearray)) else item
        out.append(val)
    return tuple(out)


def read_posterior_fit_max_period(artifact_path: Path) -> Any:
    """Read optional fit_max_period provenance values from .npz or .nc (sample_stats var or attrs)."""
    p = Path(artifact_path)
    if p.is_symlink() or not p.is_file():
        return None
    try:
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for key in ("sample_stats/fit_max_period", "fit_max_period"):
                    if key in z.files:
                        items = _decode_prov_items(z[key])
                        return items if len(items) > 1 else (items[0] if items else "")
        elif p.suffix == ".nc":
            import xarray as xr

            with xr.open_datatree(p, engine="h5netcdf") as tree:
                if "sample_stats" in tree.children:
                    ss = tree["sample_stats"]
                    ds = getattr(ss, "ds", None)
                    if ds is not None and "fit_max_period" in ds.data_vars:
                        items = _decode_prov_items(ds["fit_max_period"].values)
                        return items if len(items) > 1 else (items[0] if items else "")
                nodes = [
                    tree,
                    tree["sample_stats"] if "sample_stats" in tree.children else None,
                    tree["posterior"] if "posterior" in tree.children else None,
                ]
                for node in nodes:
                    if node is None:
                        continue
                    attrs = getattr(node, "attrs", None) or {}
                    if "fit_max_period" in attrs and attrs["fit_max_period"] is not None:
                        items = _decode_prov_items(attrs["fit_max_period"])
                        return items if len(items) > 1 else (items[0] if items else "")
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
        ok, ov = parse_period_key(origin)
    except Exception:
        return True
    o_cmp = _cmp_key_local(ok, ov)
    vals = fit_period if isinstance(fit_period, tuple) else (fit_period,)
    if not vals:
        return True
    for raw_v in vals:
        if raw_v is None:
            return True
        norm_v = _normalize_period_for_origin(raw_v, ok)
        try:
            fk, fv = parse_period_key(norm_v)
        except Exception:
            return True
        cross_iso = fk.startswith("iso:") and ok.startswith("iso:")
        if not cross_iso and fk != ok:
            return True
        if _cmp_key_local(fk, fv) > o_cmp:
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


def audit_untokenized_brief_numbers(raw_brief: str) -> list[str]:
    """Flag numeric result literals typed directly into publication_brief.md outside {{R:...}} tokens."""
    text = _BRIEF_CODE_BLOCK_RE.sub(" ", raw_brief)
    text = _BRIEF_INLINE_CODE_RE.sub(" ", text)
    text = _BRIEF_REF_RE.sub(" ", text)
    text = _BRIEF_URL_RE.sub(" ", text)
    text = _BRIEF_ISO_DATE_RE.sub(" ", text)
    text = _BRIEF_LIST_NUM_RE.sub(" ", text)
    text = _BRIEF_VERSION_RE.sub(" ", text)
    text = _BRIEF_CI_RANGE_RE.sub(" ", text)
    text = _BRIEF_CI_LABEL_RE.sub(" ", text)
    flagged: list[str] = []
    seen: set[str] = set()
    for m in _BRIEF_TYPED_NUM_RE.finditer(text):
        tok = m.group(0)
        bare = tok.lstrip("+-").lstrip("$").lstrip("+-").rstrip("%").replace(",", "")
        # Allow standalone unsigned 4-digit calendar years (1900-2100) without $, %, +/-, comma, or decimals
        if bare.isdigit() and tok == bare and 1900 <= int(bare) <= 2100:
            continue
        if tok not in seen:
            seen.add(tok)
            flagged.append(tok)
    return flagged


def _extract_usage_dict(obj: Any) -> tuple[int, int, int]:
    if not isinstance(obj, Mapping):
        return 0, 0, 0
    inp = int(obj.get("input_tokens") or obj.get("prompt_tokens") or 0)
    out = int(obj.get("output_tokens") or obj.get("completion_tokens") or 0)
    cached = int(obj.get("cached_input_tokens") or obj.get("cached_tokens") or 0)
    if cached == 0:
        det = obj.get("input_tokens_details") or obj.get("prompt_tokens_details")
        if isinstance(det, Mapping):
            cached = int(det.get("cached_tokens") or 0)
    return inp, cached, out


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
            if not fp.is_file() or fp.is_symlink():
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
        best_in = best_cache = best_out = 0
        matched_sid = not bool(session_id) or (session_id in fp.name)
        try:
            raw_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw in raw_lines:
            s = raw.strip()
            if not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            if session_id and not matched_sid:
                if session_id in (str(ev.get("session_id") or ""), str(ev.get("thread_id") or ""), str((ev.get("payload") or {}).get("id") if isinstance(ev.get("payload"), dict) else "")):
                    matched_sid = True
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else ev
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            for cand in (info.get("total_token_usage"), payload.get("usage"), ev.get("usage")):
                ci, cc, co = _extract_usage_dict(cand)
                if ci + co > best_in + best_out:
                    best_in, best_cache, best_out = ci, cc, co
        if matched_sid and best_in + best_out > 0:
            return best_in, best_cache, best_out
    return 0, 0, 0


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
    in_tok = cache_tok = out_tok = 0
    fb_in = fb_cache = fb_out = 0
    tool_rejections = commands_executed = commands_failed = 0
    final_text = ""
    out_chars = 0
    session_id: str | None = None
    for line in lines:
        s = line.strip()
        if (
            "approval request failed" in s
            or "bwrap: No permissions" in s
            or "No permissions to create a new namespace" in s
        ):
            tool_rejections += 1
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if session_id is None:
            sid = ev.get("thread_id") or ev.get("session_id")
            if isinstance(sid, str) and sid.strip():
                session_id = sid.strip()
        if etype == "turn.completed" and isinstance(ev.get("usage"), dict):
            ci, cc, co = _extract_usage_dict(ev["usage"])
            in_tok += ci
            cache_tok += cc
            out_tok += co
        else:
            for cand in (
                ev.get("usage"),
                (ev.get("response") or {}).get("usage") if isinstance(ev.get("response"), dict) else None,
                (ev.get("payload") or {}).get("usage") if isinstance(ev.get("payload"), dict) else None,
            ):
                ci, cc, co = _extract_usage_dict(cand)
                if ci + co > fb_in + fb_out:
                    fb_in, fb_cache, fb_out = ci, cc, co
            if etype == "item.completed" and isinstance(ev.get("item"), dict):
                it = ev["item"]
                if it.get("type") == "agent_message" and isinstance(it.get("text"), str):
                    final_text = it["text"]
                    out_chars += len(final_text)
                elif it.get("type") == "reasoning" and isinstance(it.get("text"), str):
                    out_chars += len(it["text"])
                elif it.get("type") == "command_execution":
                    commands_executed += 1
                    out_chars += len(str(it.get("command") or "")) + len(str(it.get("aggregated_output") or "")) // 4
                    ec = it.get("exit_code")
                    if ec is not None and ec != 0:
                        commands_failed += 1
    if in_tok == 0 and out_tok == 0:
        if fb_in > 0 or fb_out > 0:
            in_tok, cache_tok, out_tok = fb_in, fb_cache, fb_out
        elif timed_out or commands_executed > 0 or out_chars > 0:
            si, sc, so = _scan_codex_session_usage(codex_home, session_id=session_id, min_mtime=min_mtime)
            if si > 0 or so > 0:
                in_tok, cache_tok, out_tok = si, sc, so
            else:
                in_tok = max(1, len(prompt) // 4) * max(1, commands_executed + 1)
                out_tok = max(1, max(out_chars // 4, 64 * max(1, commands_executed)))
    cost_usd = estimate_cost_fn(model, in_tok, cache_tok, out_tok)
    if cost_usd == 0.0 and (in_tok > 0 or out_tok > 0):
        cost_usd = 0.0001
    return {
        "in_tok": in_tok,
        "cache_tok": cache_tok,
        "out_tok": out_tok,
        "cost_usd": cost_usd,
        "tool_rejections": tool_rejections,
        "commands_executed": commands_executed,
        "commands_failed": commands_failed,
        "final_text": final_text,
    }


def validate_openai_model_name(model: str | None, label: str = "model") -> None:
    """Reject non-OpenAI (e.g. Claude/Anthropic) model names at startup before any OpenAI API request."""
    if model is None:
        return
    low = str(model).strip().lower()
    if not low:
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
        my_pid = os.getpid()
        my_uid = os.getuid()
        my_info = bsdinfo_fn(my_pid, lib=lib)
        my_start = int(my_info.pbi_start_tvsec) if my_info is not None else 0
        argmax = 1024 * 1024
        mib_am = (ctypes.c_int * 2)(1, 8)
        am_val = ctypes.c_int(0)
        am_sz = ctypes.c_size_t(ctypes.sizeof(am_val))
        if lib.sysctl(mib_am, 2, ctypes.byref(am_val), ctypes.byref(am_sz), None, 0) == 0 and am_val.value > 0:
            argmax = min(max(int(am_val.value), 262144), 2 * 1024 * 1024)
        nbytes_est = lib.proc_listpids(1, 0, None, 0)
        if nbytes_est <= 0:
            return set(), False
        pbuf = (ctypes.c_int32 * (nbytes_est // 4 + 64))()
        nbytes = lib.proc_listpids(1, 0, pbuf, ctypes.sizeof(pbuf))
        if nbytes < 0:
            return set(), False
        infos: dict[int, Any] = {}
        ppid_map: dict[int, int] = {}
        for i in range(max(0, nbytes // 4)):
            pid = int(pbuf[i])
            if pid <= 1:
                continue
            inf = bsdinfo_fn(pid, lib=lib)
            if inf is not None:
                infos[pid] = inf
                ppid_map[pid] = int(inf.pbi_ppid)
        argbuf = ctypes.create_string_buffer(argmax)
        uninspectable = False
        for pid, info in infos.items():
            if pid in prot_pids or int(info.pbi_status) == 5:
                continue
            mib = (ctypes.c_int * 3)(1, 49, pid)
            sz = ctypes.c_size_t(len(argbuf))
            ok_sys = lib.sysctl(mib, 3, argbuf, ctypes.byref(sz), None, 0) == 0 and sz.value >= 4
            raw = argbuf.raw[: sz.value] if ok_sys else b""
            env_items = parse_env_fn(raw) if raw else []
            if env_items:
                if any(nb in env_items for nb in needles_b):
                    hits.add(pid)
                continue
            if int(info.pbi_uid) != my_uid:
                continue
            is_desc = _is_descendant_pid(pid, my_pid, ppid_map)
            exec_p = _darwin_pid_exec_path(lib, pid, raw)
            is_recent_orphan = (
                int(info.pbi_ppid) == 1
                and my_start > 0
                and int(info.pbi_start_tvsec) >= my_start
                and (not exec_p or exec_p.startswith(_DARWIN_CLI_PREFIXES))
            )
            if is_desc or is_recent_orphan:
                still = bsdinfo_fn(pid, lib=lib)
                if still is not None and int(still.pbi_status) != 5:
                    import time as _t

                    _t.sleep(0.05)
                    still2 = bsdinfo_fn(pid, lib=lib)
                    if still2 is not None and int(still2.pbi_status) != 5:
                        uninspectable = True
        return hits, not uninspectable
    except Exception:
        return set(), False
