"""Stream metadata, model-tag normalization, and unit-safe overlap-free WAPE scoring (#545, #546)."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3._contract_utils import (
    HOLDOUT_PATH_RE as _HOLDOUT_PATH_RE,
    HOLDOUT_TEXT_RE as _HOLDOUT_TEXT_RE,
    MODEL_COL_CANDIDATES as _MODEL_COL_CANDIDATES,
    TRAIN_ONLY_SPLITS as _TRAIN_ONLY_SPLITS,
    confine_regular_file as _confine_file,
    is_allowed_preholdout_split as _is_allowed_preholdout_split,
    row_ci_get as _row_ci_get,
    to_float_opt as _to_float_opt,
)
from v3.lib._fit.calendar import parse_calendar_bounds

_HYP_SUFFIX_RE = re.compile(r"^(?P<base>.+?)[_-](?P<tag>h\d+[a-z]?|hyp\d+[a-z]?|stacked|ensemble)$", re.I)
_RATE_PHRASE_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:per[\s_/-]*(?:100k|100000|10k|10000|1000|million|1m|capita|person[\s_/-]*year|py)|/\s*(?:100k|1000|million|py|yr|year)|rate|hazard|density)(?:$|[^a-z0-9])",
    re.I,
)
_SEALED_OUTCOME_META_KEYS = frozenset({
    "observed", "obs", "actual", "truth", "modeled", "predicted", "ci_low", "ci_high", "wape", "holdout_wape", "values", "counts",
})


def normalize_model_tag(raw_model: Any) -> str:
    """Normalize explicit `model`/`hypothesis` column labels to canonical lowercase keys (`stacked`, `h1`, `h2`, ...)."""
    s = str(raw_model or "").strip().lower()
    if not s or s in ("stacked", "ensemble", "stacked_ensemble", "pooled", "bma", "consensus"):
        return "stacked"
    m = re.match(r"^(?:hyp(?:othesis)?|model)?[_\-\s]*h?(\d+[a-z]?)$", s)
    if m and (s.startswith(("h", "hyp", "model")) or s.isdigit()):
        return f"h{m.group(1)}"
    return re.sub(r"[^a-z0-9_]+", "_", s).strip("_") or "stacked"




# ---------------------------------------------------------------------------
# Issue #546: Unit-safe, overlap-aware WAPE scoring contract
# ---------------------------------------------------------------------------

_PROPORTION_TOKENS = frozenset({
    "coverage", "prevalence", "positivity", "proportion", "fraction", "share", "shares",
    "pct", "percent", "percentage", "seroprevalence", "cfr", "ifr", "uptake", "efficacy",
    "effectiveness", "sensitivity", "specificity", "probability", "prob", "ratio",
    "completion", "adherence", "retention", "fadeout", "fade_out", "zero_frac",
})
_RATE_TOKENS = frozenset({
    "rate", "per_100k", "per_1000", "per_10k", "per_million", "per_capita", "hazard",
    "per_person_year", "per_py", "density",
})
_COUNT_TYPE_TOKENS = (
    ("cases", frozenset({"cases", "case", "notifications", "notification", "detections", "detection", "incidence", "infections", "infection", "episodes", "episode", "outbreaks", "outbreak", "counts", "count"})),
    ("deaths", frozenset({"deaths", "death", "mortality", "fatalities", "fatality"})),
    ("hospitalizations", frozenset({"hospitalizations", "hospitalization", "admissions", "admission", "icu"})),
    ("doses", frozenset({"doses", "dose", "vaccinations", "treatments", "courses"})),
    ("tests", frozenset({"tests", "test", "samples", "sample", "isolates", "isolate", "specimens", "specimen"})),
    ("dalys", frozenset({"dalys", "daly", "qalys", "qaly", "yll", "yld"})),
    ("cost", frozenset({"cost", "costs", "spend", "expenditure", "usd", "gbp", "eur", "budget"})),
)
_EXPLICIT_PROPORTION_UNITS = frozenset({"proportion", "fraction", "prob", "probability", "share", "ratio", "unitless", "0-1", "[0,1]"})
_EXPLICIT_PERCENT_UNITS = frozenset({"%", "pct", "percent", "percentage", "percentage_points", "pp", "0-100"})
_COUNT_UNIT_CANON: dict[str, str] = {
    "count": "count", "counts": "count",
    "case": "cases", "cases": "cases", "notification": "cases", "notifications": "cases",
    "death": "deaths", "deaths": "deaths",
    "person": "persons", "persons": "persons", "people": "persons", "individual": "persons", "individuals": "persons",
    "event": "events", "events": "events",
    "admission": "hospitalizations", "admissions": "hospitalizations",
    "hospitalization": "hospitalizations", "hospitalizations": "hospitalizations",
    "dose": "doses", "doses": "doses",
    "test": "tests", "tests": "tests",
    "sample": "samples", "samples": "samples",
    "episode": "episodes", "episodes": "episodes",
}
_EXPLICIT_COUNT_UNITS = frozenset(_COUNT_UNIT_CANON)
_EXCLUDED_SCORING_ROLES = frozenset({"derived_summary", "diagnostic_only", "diagnostic", "excluded", "non_scored", "unscored", "contextual"})


def _tok_set(text: Any) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", str(text or "").strip().lower()) if t}


def _norm_unit_label(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    if s in _EXPLICIT_PERCENT_UNITS:
        return "percent"
    if s in _EXPLICIT_PROPORTION_UNITS:
        return "proportion"
    return re.sub(r"[^a-z0-9_/%]+", "_", s).strip("_")


def load_stream_metadata(
    app_dir: Path | None,
    cal_doc: Mapping[str, Any] | None = None,
    *,
    errors: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load per-stream metadata from `calibration.json['stream_metadata']` and/or `output/stream_metadata.json`."""
    merged: dict[str, dict[str, Any]] = {}

    def _ingest(raw: Any, source_label: str) -> None:
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict):
                    merged[str(k).strip()] = dict(v)
        elif isinstance(raw, list):
            for it in raw:
                if not isinstance(it, dict):
                    continue
                k = str(it.get("stream_id") or it.get("stream") or it.get("metric") or "").strip()
                if k:
                    merged[k] = dict(it)
        elif raw is not None and errors is not None:
            errors.append(f"malformed {source_label}: expected dict or list")

    if isinstance(cal_doc, Mapping):
        if "stream_metadata" in cal_doc or "streams" in cal_doc:
            _ingest(cal_doc.get("stream_metadata") if "stream_metadata" in cal_doc else cal_doc.get("streams"), "calibration.json['stream_metadata']")
    if app_dir is not None:
        sm_p = _confine_file(app_dir / "output", "stream_metadata.json")
        if sm_p is not None:
            if sm_p.stat().st_size > 4 * 1024 * 1024:
                if errors is not None:
                    errors.append("output/stream_metadata.json exceeds 4 MiB safety limit")
            else:
                try:
                    loaded = json.loads(sm_p.read_text(encoding="utf-8", errors="replace"))
                except Exception as exc:
                    if errors is not None:
                        errors.append(f"malformed output/stream_metadata.json: {exc}")
                else:
                    if isinstance(loaded, dict):
                        _ingest(loaded.get("streams") if "streams" in loaded else loaded, "output/stream_metadata.json")
                    elif isinstance(loaded, list):
                        _ingest(loaded, "output/stream_metadata.json")
                    elif errors is not None:
                        errors.append("malformed output/stream_metadata.json: root must be JSON object or list")
    return merged


def redact_stream_metadata_for_sealed(
    stream_meta: Mapping[str, Any] | None,
    *,
    allow_holdout: bool,
) -> dict[str, dict[str, Any]]:
    """Redact holdout entries, outcome fields, and holdout disclosures from stream metadata while sealed."""
    if not isinstance(stream_meta, Mapping):
        return {}
    if allow_holdout:
        return {str(k): dict(v) for k, v in stream_meta.items() if isinstance(v, Mapping)}

    safe: dict[str, dict[str, Any]] = {}
    for k, v in stream_meta.items():
        ks = str(k).strip()
        if not ks or not isinstance(v, Mapping):
            continue
        if _HOLDOUT_PATH_RE.search(ks) or _HOLDOUT_TEXT_RE.search(ks):
            continue
        # Check leading split token if key is `split|metric|stratum`
        parts = ks.split("|")
        if len(parts) >= 3 and parts[0].strip() and not _is_allowed_preholdout_split(parts[0].strip()):
            continue
        sp = str(v.get("split") or "").strip()
        if sp and not _is_allowed_preholdout_split(sp):
            continue
        cleaned: dict[str, Any] = {}
        for fk, fv in v.items():
            fkl = str(fk).strip().lower()
            if fkl in _SEALED_OUTCOME_META_KEYS or _HOLDOUT_PATH_RE.search(fkl) or _HOLDOUT_TEXT_RE.search(fkl):
                continue
            if isinstance(fv, str):
                if _HOLDOUT_TEXT_RE.search(fv) or _HOLDOUT_PATH_RE.search(fv):
                    cleaned[str(fk)] = "[redacted while sealed]"
                else:
                    cleaned[str(fk)] = fv
            elif isinstance(fv, (int, float, bool)) or fv is None:
                cleaned[str(fk)] = fv
            elif fkl in ("scoring_role_by_split", "likelihood_role_by_split") and isinstance(fv, Mapping):
                sub_clean = {
                    str(sk): str(sv)
                    for sk, sv in fv.items()
                    if isinstance(sv, str)
                    and _is_allowed_preholdout_split(str(sk))
                    and not _HOLDOUT_TEXT_RE.search(str(sv))
                }
                if sub_clean:
                    cleaned[str(fk)] = sub_clean
        safe[ks] = cleaned
    return safe


def is_primary_model_row(row: Mapping[str, Any]) -> bool:
    """Canonical primary/ensemble row check shared by verifier and dashboard (#545, #546)."""
    for col in _MODEL_COL_CANDIDATES:
        raw_m = row.get(col)
        if raw_m is None:
            for rk, rv in row.items():
                if rk is not None and str(rk).strip().lower() == col:
                    raw_m = rv
                    break
        if raw_m is not None and str(raw_m).strip():
            return normalize_model_tag(raw_m) == "stacked"
    met = str(row.get("metric") or "").strip()
    m = _HYP_SUFFIX_RE.match(met)
    if m:
        return normalize_model_tag(m.group("tag")) == "stacked"
    return True


def _lookup_stream_meta(
    stream_meta: Mapping[str, dict[str, Any]] | None,
    *,
    split: str,
    metric: str,
    stratum: str,
) -> dict[str, Any]:
    if not stream_meta:
        return {}
    cands = (
        f"{split}|{metric}|{stratum}",
        f"{metric}|{stratum}",
        f"{metric}[{stratum}]",
        metric,
    )
    for c in cands:
        if c in stream_meta:
            return stream_meta[c]
    low_map = {k.strip().lower(): v for k, v in stream_meta.items()}
    for c in cands:
        cl = c.strip().lower()
        if cl in low_map:
            return low_map[cl]
    return {}


def classify_stream_unit_group(
    metric: str,
    *,
    units: Any = None,
    unit_group: Any = None,
    obs_values: Sequence[float] | None = None,
) -> tuple[str, str, bool]:
    """Return `(group_key, unit_label, is_legacy_unknown)` preventing mixed-unit WAPE distortion (#546).

    - Explicit `unit_group` / `scoring_group` wins immediately (not legacy unknown).
    - Both fraction `[0, 1]` and percentage `[0, 100]` encodings map to the single canonical group `"proportion"`
      (with percent rows scale-normalized by `/ 100` before pooling) so scores and calibration gates are
      strictly invariant to fraction vs percentage-point reporting across any number of proportion streams.
    - Compound rate identifiers (`per_million`, `per_100k`, `per_capita`, `per_person_year`, etc.) match before
      count token inspection so `cases_per_million` is never pooled with raw case counts.
    - Unrecognized legacy metrics with no unit metadata get per-metric `legacy_untyped:<metric>` with
      `is_legacy_unknown=True` so callers report the comparability limitation and fail closed.
    """
    ug = str(unit_group or "").strip().lower()
    un = _norm_unit_label(units)
    if ug:
        if ug in ("proportion:fraction", "proportion:percent", "proportion_fraction", "proportion_percent", "percent", "percentage"):
            return "proportion", (un or ("percent" if "percent" in ug else "proportion")), False
        return ug, un or ug, False
    if un:
        if un == "percent":
            return "proportion", "percent", False
        if un == "proportion":
            return "proportion", "proportion", False
        if _RATE_PHRASE_RE.search(un) or "per_" in un or "/" in un:
            return f"rate:{un}", un, False
        if un in _COUNT_UNIT_CANON:
            canon_c = _COUNT_UNIT_CANON[un]
            return f"count:{canon_c}", canon_c, False
        return f"unit:{un}", un, False

    m_low = str(metric or "").strip().lower() or "metric"
    toks = _tok_set(m_low)
    if _RATE_PHRASE_RE.search(m_low) or (toks & _RATE_TOKENS):
        return f"rate:{m_low}", "rate", False
    if toks & _PROPORTION_TOKENS:
        if obs_values:
            max_abs = max((abs(float(v)) for v in obs_values if math.isfinite(float(v))), default=0.0)
            if max_abs > 1.05:
                return "proportion", "percent_inferred", False
            return "proportion", "proportion_inferred", False
        return "proportion", "proportion", False
    for fam_name, fam_toks in _COUNT_TYPE_TOKENS:
        if toks & fam_toks:
            return f"count:{fam_name}", fam_name, False
    return f"legacy_untyped:{m_low}", "unknown", True



def _row_is_explicit_missing(r: Mapping[str, Any]) -> bool:
    raw = _row_ci_get(r, ("is_missing",))
    if isinstance(raw, bool):
        return raw
    raw_miss = str(raw or "").strip().lower()
    return raw_miss in ("true", "1", "yes")


def _row_has_usable_pair(r: Mapping[str, Any]) -> bool:
    if _row_is_explicit_missing(r):
        return False
    o = _to_float_opt(_row_ci_get(r, ("observed",)))
    m = _to_float_opt(_row_ci_get(r, ("modeled", "predicted")))
    return o is not None and m is not None


def _metric_base_without_cadence(metric: str) -> str:
    s = str(metric or "").strip().lower()
    s = re.sub(r"(?:^|_)(?:annual|yearly|monthly|weekly|daily|quarterly|semiannual|biweekly|summary|total)(?=$|_)", "_", s)
    return re.sub(r"_+", "_", s).strip("_") or str(metric or "").strip().lower()


def _row_calendar_cadence_and_year(r: Mapping[str, Any]) -> tuple[str, int | None]:
    cb = parse_calendar_bounds(
        _row_ci_get(r, ("period", "year", "date")),
        date_start=_row_ci_get(r, ("date_start", "start_date")),
        date_end=_row_ci_get(r, ("date_end", "end_date")),
        cadence=_row_ci_get(r, ("cadence", "resolution")),
    )
    ds = cb.get("date_start")
    yr = int(ds[:4]) if isinstance(ds, str) and len(ds) >= 4 and ds[:4].isdigit() else None
    return str(cb.get("cadence") or ""), yr


def detect_derived_summary_rows(
    rows: Sequence[Mapping[str, Any]],
    stream_meta: Mapping[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate non-overlapping primary scored rows from derived/overlapping summary rows (#546)."""
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    def _split_specific_role(meta: Mapping[str, Any], sp: str) -> str:
        for map_k in ("scoring_role_by_split", "likelihood_role_by_split"):
            rmap = meta.get(map_k)
            if not isinstance(rmap, Mapping) or not rmap:
                continue
            low_rm = {str(k).strip().lower(): str(v).strip().lower() for k, v in rmap.items() if v is not None and str(v).strip()}
            if not low_rm:
                continue
            if sp and sp in low_rm:
                return low_rm[sp]
            if sp in _TRAIN_ONLY_SPLITS:
                for alias in ("train", "fit", "calibration", "in_sample"):
                    if alias in low_rm:
                        return low_rm[alias]
            elif sp in ("holdout", "test", "validation", "oos"):
                for alias in ("holdout", "test", "validation", "oos"):
                    if alias in low_rm:
                        return low_rm[alias]
            elif sp.startswith(("rolling", "ro_", "backtest", "cv")):
                for alias in ("rolling_origin", "rolling", "cv", "backtest"):
                    if alias in low_rm:
                        return low_rm[alias]
            if "default" in low_rm or "*" in low_rm:
                return low_rm.get("default") or low_rm.get("*") or ""
        return ""

    def _row_exclusion_reason(r: Mapping[str, Any]) -> str | None:
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        met = str(_row_ci_get(r, ("metric",)) or "").strip()
        strat = str(_row_ci_get(r, ("stratum",)) or "").strip().lower()
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        role = str(
            _row_ci_get(r, ("scoring_role", "likelihood_role"))
            or _split_specific_role(meta, sp)
            or meta.get("scoring_role")
            or meta.get("likelihood_role")
            or ""
        ).strip().lower()
        derived_from = str(
            _row_ci_get(r, ("derived_from", "aggregates_stream"))
            or meta.get("derived_from")
            or meta.get("aggregates_stream")
            or ""
        ).strip()
        raw_eo = _row_ci_get(r, ("entered_objective",))
        entered_obj = raw_eo if raw_eo is not None else meta.get("entered_objective")
        if isinstance(entered_obj, str):
            entered_obj = entered_obj.strip().lower() not in ("false", "0", "no")
        if role in _EXCLUDED_SCORING_ROLES:
            return f"scoring_role={role}"
        # Only training splits use `entered_objective=False` for exclusion; out-of-sample rolling/holdout
        # forecasts legitimately never entered the fitting objective and must stay scored unless explicitly
        # tagged `scoring_role` excluded or `derived_from`.
        if entered_obj is False and (not sp or sp in _TRAIN_ONLY_SPLITS):
            return "entered_objective=false"
        if derived_from:
            return f"derived_from={derived_from}"
        return None

    # First pass: record fine-cadence years ONLY for eligible rows with usable numeric (obs, mod) pairs
    fine_years_by_key: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    fine_row_counts: dict[tuple[str, str, str, int], int] = defaultdict(int)
    for raw in rows:
        r = dict(raw)
        if not _row_has_usable_pair(r):
            continue
        if _row_exclusion_reason(r) is not None:
            continue
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        met = str(_row_ci_get(r, ("metric",)) or "").strip()
        strat = str(_row_ci_get(r, ("stratum",)) or "").strip().lower()
        cad, yr = _row_calendar_cadence_and_year(r)
        if cad in ("daily", "weekly", "monthly", "quarterly", "semiannual") and yr is not None:
            bk = (sp, _metric_base_without_cadence(met), strat)
            fine_years_by_key[bk].add(yr)
            fine_row_counts[(*bk, yr)] += 1

    # Second pass: filter explicit derived/diagnostic roles AND overlapping annual summaries over valid fine-cadence rows
    for raw in rows:
        r = dict(raw)
        rsn = _row_exclusion_reason(r)
        if rsn is not None:
            excluded.append({**r, "_exclude_reason": rsn})
            continue
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        met = str(_row_ci_get(r, ("metric",)) or "").strip()
        strat = str(_row_ci_get(r, ("stratum",)) or "").strip().lower()
        cad, yr = _row_calendar_cadence_and_year(r)
        bk = (sp, _metric_base_without_cadence(met), strat)
        if cad == "annual" and yr is not None and yr in fine_years_by_key.get(bk, set()) and fine_row_counts.get((*bk, yr), 0) >= 2:
            excluded.append({**r, "_exclude_reason": "overlapping_annual_summary_over_finer_cadence"})
            continue
        kept.append(r)

    return kept, excluded


def compute_group_aware_wape(
    rows: Sequence[Mapping[str, Any]],
    *,
    stream_meta: Mapping[str, dict[str, Any]] | None = None,
    scoring_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute unit-safe, overlap-free WAPE shared by BOTH verifier and dashboard (#546)."""
    n_usable_input = sum(1 for r in rows if _row_has_usable_pair(r))
    scored_rows, excluded_rows = detect_derived_summary_rows(rows, stream_meta=stream_meta)
    sc = scoring_contract if isinstance(scoring_contract, Mapping) else {}
    agg_rule = str(sc.get("aggregation_rule") or "equal_group_mean").strip().lower()
    raw_weights_in = sc.get("group_weights") if isinstance(sc.get("group_weights"), Mapping) else {}
    # Canonicalize legacy proportion:* weight aliases to "proportion" unless conflicting
    raw_weights: dict[str, float] = {}
    for wk, wv in raw_weights_in.items():
        wf = _to_float_opt(wv)
        if wf is None:
            continue
        wkl = str(wk).strip().lower()
        if wkl in ("proportion:fraction", "proportion:percent", "proportion_fraction", "proportion_percent"):
            wkl = "proportion"
        raw_weights.setdefault(wkl, wf)

    # Collect per-stream numeric pairs first so inferred proportion scale sees all values of the stream
    stream_rows: dict[tuple[str, str, str], list[tuple[float, float, dict[str, Any]]]] = defaultdict(list)
    retained_numeric_rows: list[dict[str, Any]] = []
    for r in scored_rows:
        if _row_is_explicit_missing(r):
            continue
        o = _to_float_opt(_row_ci_get(r, ("observed",)))
        m = _to_float_opt(_row_ci_get(r, ("modeled", "predicted")))
        if o is None or m is None:
            continue
        retained_numeric_rows.append(r)
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        met = str(_row_ci_get(r, ("metric",)) or "series").strip()
        strat = str(_row_ci_get(r, ("stratum",)) or "all").strip()
        stream_rows[(sp, met, strat)].append((o, m, r))

    # Raw legacy pooled WAPE on retained scored rows (unscaled diagnostic)
    raw_num = sum(abs(m - o) for pts in stream_rows.values() for o, m, _ in pts)
    raw_den = sum(abs(o) for pts in stream_rows.values() for o, _, _ in pts)
    raw_pooled_wape = (raw_num / raw_den) if raw_den > 1e-12 else None

    _PROP_UG_ALIASES = frozenset({
        "proportion", "proportion:fraction", "proportion:percent",
        "proportion_fraction", "proportion_percent", "percent", "percentage",
    })
    group_buckets: dict[str, dict[str, Any]] = {}
    has_unknown_comp = False
    unknown_streams: list[str] = []

    for (sp, met, strat), pts in sorted(stream_rows.items()):
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        meta_u = meta.get("units") or meta.get("unit")
        meta_ug = meta.get("unit_group") or meta.get("scoring_group") or meta.get("scale_family")
        row_units_norm = {_norm_unit_label(_row_ci_get(r, ("units", "unit"))) for _, _, r in pts} - {""}
        row_ugs = {
            str(_row_ci_get(r, ("unit_group", "scoring_group", "scale_family")) or "").strip().lower()
            for _, _, r in pts
        } - {""}

        # Order-invariant stream unit & unit_group resolution (independent of CSV row order)
        if meta_ug:
            u_grp: Any = meta_ug
        elif row_ugs:
            u_grp = "proportion" if any(ug in _PROP_UG_ALIASES for ug in row_ugs) else sorted(row_ugs)[0]
        else:
            u_grp = None

        if meta_u:
            units: Any = meta_u
        elif row_units_norm:
            if row_units_norm == {"percent"}:
                units = "percent"
            elif row_units_norm <= {"proportion", "percent"}:
                units = "proportion"
            else:
                units = sorted(row_units_norm)[0]
        else:
            units = None

        gkey, u_lbl, is_unk = classify_stream_unit_group(
            met,
            units=units,
            unit_group=u_grp,
            obs_values=[o for o, _, _ in pts],
        )
        if is_unk:
            has_unknown_comp = True
            unknown_streams.append(f"{met}[{strat}]")
        gb = group_buckets.setdefault(
            gkey,
            {
                "group": gkey,
                "units": "proportion (0-1 normalized)" if gkey == "proportion" else u_lbl,
                "abs_err": 0.0,
                "abs_obs": 0.0,
                "n_rows": 0,
                "streams": [],
                "is_legacy_unknown": is_unk,
            },
        )
        # Per-row scale normalization inside the canonical "proportion" group (strictly order-invariant
        # even when a single stream mixes fraction and percentage rows)
        s_err = 0.0
        s_obs = 0.0
        for o, m, r_item in pts:
            if gkey == "proportion":
                ru = _norm_unit_label(_row_ci_get(r_item, ("units", "unit")) or meta_u)
                r_ug = str(_row_ci_get(r_item, ("unit_group", "scoring_group", "scale_family")) or meta_ug or "").strip().lower()
                if ru == "percent":
                    scale = 0.01
                elif ru == "proportion":
                    scale = 1.0
                elif "percent" in r_ug:
                    scale = 0.01
                elif "fraction" in r_ug:
                    scale = 1.0
                elif u_lbl in ("percent", "percent_inferred") or row_units_norm == {"percent"}:
                    scale = 0.01
                else:
                    scale = 1.0
            else:
                scale = 1.0
            s_err += abs(m * scale - o * scale)
            s_obs += abs(o * scale)
        gb["abs_err"] += s_err
        gb["abs_obs"] += s_obs
        gb["n_rows"] += len(pts)
        gb["streams"].append({
            "split": sp,
            "metric": met,
            "stratum": strat,
            "n_rows": len(pts),
            "wape": round(s_err / s_obs, 4) if s_obs > 1e-12 else None,
            "zero_denominator": s_obs <= 1e-12,
        })

    # Proportion-normalized pooled WAPE for fail-closed gating so fraction-vs-percent encoding
    # remains strictly gate-invariant even alongside untyped companion streams.
    norm_num = sum(gb["abs_err"] for gb in group_buckets.values())
    norm_den = sum(gb["abs_obs"] for gb in group_buckets.values())
    norm_pooled_wape = (norm_num / norm_den) if norm_den > 1e-12 else None

    groups_out: dict[str, dict[str, Any]] = {}
    valid_group_wapes: list[tuple[str, float]] = []
    zero_denom_groups: list[str] = []
    zero_denom_nonzero_error_groups: list[dict[str, Any]] = []
    for gkey, gb in sorted(group_buckets.items()):
        zden = gb["abs_obs"] <= 1e-12
        gw = (gb["abs_err"] / gb["abs_obs"]) if not zden else None
        zden_nonzero_err = bool(zden and gb["abs_err"] > 1e-12)
        if zden:
            zero_denom_groups.append(gkey)
            if zden_nonzero_err:
                zero_denom_nonzero_error_groups.append({
                    "group": gkey,
                    "units": gb["units"],
                    "n_rows": gb["n_rows"],
                    "abs_err_sum": round(gb["abs_err"], 6),
                    "mean_abs_err": round(gb["abs_err"] / max(gb["n_rows"], 1), 6),
                })
        elif gw is not None:
            valid_group_wapes.append((gkey, gw))
        groups_out[gkey] = {
            "units": gb["units"],
            "wape": round(gw, 4) if gw is not None else None,
            "n_rows": gb["n_rows"],
            "n_streams": len(gb["streams"]),
            "abs_obs_sum": round(gb["abs_obs"], 6),
            "abs_err_sum": round(gb["abs_err"], 6),
            "zero_denominator": zden,
            "zero_denom_nonzero_error": zden_nonzero_err,
            "is_legacy_unknown": gb["is_legacy_unknown"],
            "streams": gb["streams"],
        }

    overall_wape: float | None = None
    eff_weights: dict[str, float] = {}
    missing_weight_groups: list[str] = []
    if len(valid_group_wapes) == 1:
        gk0, gv0 = valid_group_wapes[0]
        overall_wape = gv0
        eff_weights[gk0] = 1.0
    elif len(valid_group_wapes) > 1:
        if agg_rule == "weighted_group_mean" and raw_weights:
            w_pairs: list[tuple[str, float, float]] = []
            for gk, gv in valid_group_wapes:
                w = raw_weights.get(gk.lower())
                if w is not None and w > 0.0:
                    w_pairs.append((gk, gv, w))
                else:
                    missing_weight_groups.append(gk)
            if w_pairs and not missing_weight_groups:
                w_sum = sum(w for _, _, w in w_pairs)
                overall_wape = sum(gv * w for _, gv, w in w_pairs) / w_sum
                eff_weights = {gk: round(w / w_sum, 4) for gk, _, w in w_pairs}
        if overall_wape is None:
            agg_rule = "equal_group_mean"
            overall_wape = sum(gv for _, gv in valid_group_wapes) / float(len(valid_group_wapes))
            eq_w = round(1.0 / float(len(valid_group_wapes)), 4)
            eff_weights = {gk: eq_w for gk, _ in valid_group_wapes}

    # Fail-closed guard for legacy files lacking explicit unit comparability metadata (#546 + Claude review #3):
    # - Truly untyped legacy metrics (`has_unknown_comp`) fail closed on max(overall_wape, raw_pooled_wape).
    # - Purely name-inferred same-dimension count families (`cases` + `deaths` with NO declared units) also
    #   fail closed on max(overall_wape, count_inferred_pooled) so a well-fit small-volume count stream cannot
    #   dilute a badly-fit high-volume count stream relative to legacy pooled gates (without affecting proportion
    #   fraction-vs-percent invariance!).
    has_only_inferred_counts = bool(
        len(groups_out) > 1
        and all(gk.startswith("count:") for gk in groups_out)
        and all(
            not (
                _row_ci_get(r, ("units", "unit", "unit_group", "scoring_group", "scale_family"))
                or _lookup_stream_meta(
                    stream_meta,
                    split=str(_row_ci_get(r, ("split",)) or "").strip().lower(),
                    metric=str(_row_ci_get(r, ("metric",)) or "").strip(),
                    stratum=str(_row_ci_get(r, ("stratum",)) or "all").strip(),
                ).get("units")
                or _lookup_stream_meta(
                    stream_meta,
                    split=str(_row_ci_get(r, ("split",)) or "").strip().lower(),
                    metric=str(_row_ci_get(r, ("metric",)) or "").strip(),
                    stratum=str(_row_ci_get(r, ("stratum",)) or "all").strip(),
                ).get("unit")
                or _lookup_stream_meta(
                    stream_meta,
                    split=str(_row_ci_get(r, ("split",)) or "").strip().lower(),
                    metric=str(_row_ci_get(r, ("metric",)) or "").strip(),
                    stratum=str(_row_ci_get(r, ("stratum",)) or "all").strip(),
                ).get("unit_group")
                or _lookup_stream_meta(
                    stream_meta,
                    split=str(_row_ci_get(r, ("split",)) or "").strip().lower(),
                    metric=str(_row_ci_get(r, ("metric",)) or "").strip(),
                    stratum=str(_row_ci_get(r, ("stratum",)) or "all").strip(),
                ).get("scoring_group")
                or _lookup_stream_meta(
                    stream_meta,
                    split=str(_row_ci_get(r, ("split",)) or "").strip().lower(),
                    metric=str(_row_ci_get(r, ("metric",)) or "").strip(),
                    stratum=str(_row_ci_get(r, ("stratum",)) or "all").strip(),
                ).get("scale_family")
            )
            for r in retained_numeric_rows
        )
    )
    gate_wape = overall_wape
    if (has_unknown_comp or has_only_inferred_counts) and len(groups_out) > 1 and overall_wape is not None and norm_pooled_wape is not None:
        gate_wape = max(overall_wape, norm_pooled_wape)
    elif gate_wape is None and norm_pooled_wape is not None:
        gate_wape = norm_pooled_wape

    excl_summary: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for er in excluded_rows:
        excl_summary[(
            str(_row_ci_get(er, ("split",)) or "").strip().lower(),
            str(_row_ci_get(er, ("metric",)) or "").strip(),
            str(_row_ci_get(er, ("stratum",)) or "").strip(),
            str(er.get("_exclude_reason") or "excluded"),
        )] += 1
    excluded_streams = [
        {"split": sp, "metric": met, "stratum": strat, "reason": rsn, "n_rows": cnt}
        for (sp, met, strat, rsn), cnt in sorted(excl_summary.items())
    ]

    all_rows_excluded = bool(n_usable_input > 0 and len(retained_numeric_rows) == 0)
    comp_warnings: list[str] = []
    if all_rows_excluded:
        comp_warnings.append(
            f"all {n_usable_input} usable row(s) were excluded from scoring (0 scored rows remain)"
        )
    if missing_weight_groups:
        comp_warnings.append(
            f"incomplete group_weights in scoring_contract (missing valid positive weights for {', '.join(missing_weight_groups[:4])}); fell back to equal_group_mean"
        )
    if has_unknown_comp and len(groups_out) > 1:
        comp_warnings.append(
            f"legacy streams with unknown unit comparability ({', '.join(unknown_streams[:4])}); "
            "declare stream_metadata.units/unit_group — gate fails closed on max(group_mean, raw_pooled)"
        )
    if zero_denom_groups:
        comp_warnings.append(f"zero observed denominator in WAPE group(s): {', '.join(zero_denom_groups[:4])}")
    if len(groups_out) > 1 and raw_pooled_wape is not None and overall_wape is not None and abs(raw_pooled_wape - overall_wape) > 0.05:
        comp_warnings.append(
            f"mixed-unit groups separated ({len(groups_out)} groups; dimensionless {agg_rule}={overall_wape:.4f} vs raw pooled={raw_pooled_wape:.4f})"
        )

    return {
        "overall_wape": round(overall_wape, 4) if overall_wape is not None else None,
        "overall_wape_exact": overall_wape,
        "raw_pooled_wape": round(raw_pooled_wape, 4) if raw_pooled_wape is not None else None,
        "gate_wape": round(gate_wape, 4) if gate_wape is not None else None,
        "gate_wape_exact": gate_wape,
        "aggregation_rule": "observation_weighted_within_group" if len(groups_out) <= 1 else agg_rule,
        "group_weights": eff_weights,
        "n_groups": len(groups_out),
        "groups": groups_out,
        "n_scored_rows": len(retained_numeric_rows),
        "n_excluded_rows": len(excluded_rows),
        "all_rows_excluded": all_rows_excluded,
        "excluded_streams": excluded_streams,
        "zero_denominator_groups": zero_denom_groups,
        "zero_denom_nonzero_error_groups": zero_denom_nonzero_error_groups,
        "has_unknown_comparability": has_unknown_comp,
        "comparability_warnings": comp_warnings,
        "scored_rows": retained_numeric_rows,
        "scoring_population": {
            "n_scored_rows": len(retained_numeric_rows),
            "n_excluded_rows": len(excluded_rows),
            "n_groups": len(groups_out),
            "group_names": sorted(groups_out),
            "excluded_streams": excluded_streams,
        },
    }


def normalize_rows_for_unit_scale(
    rows: Sequence[Mapping[str, Any]],
    *,
    stream_meta: Mapping[str, dict[str, Any]] | None = None,
) -> list[tuple[Mapping[str, Any], str, float]]:
    """Return `(row, group_key, scale)` normalizing percentage-encoded proportion rows by `0.01` (#546)."""
    _PROP_UG_ALIASES = frozenset({
        "proportion", "proportion:fraction", "proportion:percent",
        "proportion_fraction", "proportion_percent", "percent", "percentage",
    })
    by_stream: dict[tuple[str, str, str], list[tuple[int, Mapping[str, Any], float | None]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        met = str(_row_ci_get(r, ("metric",)) or "series").strip()
        strat = str(_row_ci_get(r, ("stratum",)) or "all").strip()
        by_stream[(sp, met, strat)].append((idx, r, _to_float_opt(_row_ci_get(r, ("observed",)))))
    out: list[tuple[Mapping[str, Any], str, float] | None] = [None] * len(rows)
    for (sp, met, strat), items in by_stream.items():
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        meta_u = meta.get("units") or meta.get("unit")
        meta_ug = meta.get("unit_group") or meta.get("scoring_group") or meta.get("scale_family")
        row_units_norm = {_norm_unit_label(_row_ci_get(r, ("units", "unit"))) for _, r, _ in items} - {""}
        row_ugs = {str(_row_ci_get(r, ("unit_group", "scoring_group", "scale_family")) or "").strip().lower() for _, r, _ in items} - {""}
        u_grp: Any = meta_ug or (("proportion" if any(ug in _PROP_UG_ALIASES for ug in row_ugs) else sorted(row_ugs)[0]) if row_ugs else None)
        if meta_u:
            units: Any = meta_u
        elif row_units_norm:
            units = "percent" if row_units_norm == {"percent"} else ("proportion" if row_units_norm <= {"proportion", "percent"} else sorted(row_units_norm)[0])
        else:
            units = None
        gkey, u_lbl, _ = classify_stream_unit_group(
            met, units=units, unit_group=u_grp, obs_values=[o for _, _, o in items if o is not None],
        )
        for idx, r, _ in items:
            if gkey == "proportion":
                ru = _norm_unit_label(_row_ci_get(r, ("units", "unit")) or meta_u)
                r_ug = str(_row_ci_get(r, ("unit_group", "scoring_group", "scale_family")) or meta_ug or "").strip().lower()
                if ru == "percent":
                    sc = 0.01
                elif ru == "proportion":
                    sc = 1.0
                elif "percent" in r_ug:
                    sc = 0.01
                elif "fraction" in r_ug:
                    sc = 1.0
                elif u_lbl in ("percent", "percent_inferred") or row_units_norm == {"percent"}:
                    sc = 0.01
                else:
                    sc = 1.0
            else:
                sc = 1.0
            out[idx] = (r, gkey, sc)
    return [x for x in out if x is not None]


