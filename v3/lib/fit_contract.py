"""Calibration stream metadata, diagnostic time-series, observation provenance, and unit-safe WAPE contract (Issues #543-#546).

Domain-agnostic, pure-Python helpers shared across:
  - Stage 2a model scripts (`write_diagnostic_timeseries`, `write_observation_provenance`, `write_stream_metadata`)
  - Deterministic exit verifier (`v3/_verifier/calibration.py`: unit-safe, overlap-free WAPE scoring)
  - Calibration dashboard & bundle packer (`v3/calibration_dashboard.py`: native calendar series, bidirectional provenance, holdout redaction)
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from v3.holdout_seal import _PREHOLDOUT_SPLITS, _is_holdout_fit_split

# ---------------------------------------------------------------------------
# Shared safety & parsing helpers
# ---------------------------------------------------------------------------

_SAFE_PREHOLDOUT_SPLITS: tuple[str, ...] = tuple(_PREHOLDOUT_SPLITS) + ("pivotal_target", "stage1", "benchmark")
_HOLDOUT_PATH_RE = re.compile(
    r"(?:^|[/_.-])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|unblind(?:ed)?|post_?cutoff|post_?unlock|out_of_sample|sealed_?eval|test_split|oos|stage2b)(?:[/_.-]|$)",
    re.I,
)
_HOLDOUT_TEXT_RE = re.compile(
    r"(?i)(?<![a-z])(?<!pre[-_ ])(?:holdout|held[-_ ]?out|out[-_ ]?of[-_ ]?sample|post[-_ ]?unlock|unblinded)(?![a-z])"
)
_MISSING_STRS = frozenset({"", "na", "n/a", "nan", "null", "none", "missing", "unreported", "nd", "-", "—"})

_ISO_YMD_RE = re.compile(r"^\s*(\d{4})[-/](\d{1,2})[-/](\d{1,2})\s*$")
_ISO_YM_RE = re.compile(r"^\s*(\d{4})[-/](\d{1,2})\s*$")
_ISO_Q_RE = re.compile(r"^\s*(\d{4})[-_\s]?[Qq]([1-4])\s*$")
_ISO_H_RE = re.compile(r"^\s*(\d{4})[-_\s]?[Hh]([1-2])\s*$")
_ISO_W_RE = re.compile(r"^\s*(\d{4})[-_\s]?[Ww](\d{1,2})\s*$")
_ISO_Y_RE = re.compile(r"^\s*(\d{4})(?:\.0+)?\s*$")
_YEAR_SPAN_RE = re.compile(r"^\s*(\d{4})\s*[-/–]\s*(\d{4})\s*$")
_MONTH_NAMES = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _to_float_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip().replace(",", "")
    if s.lower() in _MISSING_STRS:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except (ValueError, OverflowError):
        return None


def _is_allowed_preholdout_split(split: str) -> bool:
    sp = str(split or "").strip()
    if not sp or _is_holdout_fit_split(sp):
        return False
    low = sp.lower()
    return any(tok in low for tok in _SAFE_PREHOLDOUT_SPLITS)


def _has_symlink_component(path: Path, root: Path) -> bool:
    cur = path
    while cur != root and cur != cur.parent:
        if cur.is_symlink():
            return True
        cur = cur.parent
    return root.is_symlink()


def _confine_file(root: Path, rel: str) -> Path | None:
    if not root.is_dir() or root.is_symlink():
        return None
    rel_s = str(rel or "").strip().replace("\\", "/")
    while rel_s.startswith("./"):
        rel_s = rel_s[2:]
    if not rel_s:
        return None
    rel_p = Path(rel_s)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        return None
    cand = root / rel_p
    if _has_symlink_component(cand, root) or not cand.is_file():
        return None
    try:
        root_res = root.resolve()
        cand_res = cand.resolve()
        if root_res not in cand_res.parents:
            return None
        return cand_res
    except OSError:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> Path:
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {p}")
    parent = p.parent
    _mac_sys = frozenset({"/tmp", "/var", "/etc"})
    for anc in (parent, *parent.parents):
        if str(anc) in _mac_sys or anc == anc.parent:
            break
        if anc.is_symlink():
            raise ValueError(f"Refusing to write through symlinked directory: {anc}")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}_", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if p.is_symlink():
            raise ValueError(f"Refusing to replace symlink: {p}")
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return p


def _date_to_dec_year(d: datetime.date) -> float:
    y0 = datetime.date(d.year, 1, 1)
    y1 = datetime.date(d.year + 1, 1, 1)
    return float(d.year) + float((d - y0).days) / float((y1 - y0).days)


def _month_end(year: int, month: int) -> datetime.date:
    if month == 12:
        return datetime.date(year, 12, 31)
    return datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)


def _parse_single_date(raw: Any) -> datetime.date | None:
    s = str(raw or "").strip()
    if not s:
        return None
    if (m := _ISO_YMD_RE.match(s)):
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    if (m := _ISO_YM_RE.match(s)):
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), 1)
        except ValueError:
            return None
    return None


def parse_calendar_bounds(
    period: Any,
    *,
    date_start: Any = None,
    date_end: Any = None,
    cadence: Any = None,
) -> dict[str, Any]:
    """Parse period and optional ISO date bounds into calendar decimal-year coordinates `(t_start, t_end, t_mid)`."""
    p_str = str(period or "").strip()
    d0 = _parse_single_date(date_start)
    d1 = _parse_single_date(date_end)
    cad_in = str(cadence or "").strip().lower()
    inferred_cad = cad_in

    if d0 is not None and d1 is not None and d1 >= d0:
        t0 = _date_to_dec_year(d0)
        # End date is inclusive; shift by 1 day for interval width when spanning multiple days
        t1 = _date_to_dec_year(d1 + datetime.timedelta(days=1)) if d1 > d0 else t0
        span = max(0.0, t1 - t0)
        if not inferred_cad:
            days = (d1 - d0).days + 1
            if days <= 2:
                inferred_cad = "daily"
            elif days <= 10:
                inferred_cad = "weekly"
            elif days <= 40:
                inferred_cad = "monthly"
            elif days <= 105:
                inferred_cad = "quarterly"
            elif days <= 200:
                inferred_cad = "semiannual"
            elif days <= 370:
                inferred_cad = "annual"
            else:
                inferred_cad = "multi_year"
        return {
            "is_calendar": True,
            "date_start": d0.isoformat(),
            "date_end": d1.isoformat(),
            "t_start": round(t0, 6),
            "t_end": round(t1, 6),
            "t_mid": round(0.5 * (t0 + t1), 6),
            "span_years": round(span, 6),
            "cadence": inferred_cad or "irregular",
        }

    if (m := _ISO_YMD_RE.match(p_str)):
        try:
            dt = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            t0 = _date_to_dec_year(dt)
            return {
                "is_calendar": True,
                "date_start": dt.isoformat(),
                "date_end": dt.isoformat(),
                "t_start": round(t0, 6),
                "t_end": round(t0, 6),
                "t_mid": round(t0, 6),
                "span_years": 0.0,
                "cadence": inferred_cad or "daily",
            }
        except ValueError:
            pass
    if (m := _ISO_YM_RE.match(p_str)):
        yr, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            ds = datetime.date(yr, mo, 1)
            de = _month_end(yr, mo)
            t0 = _date_to_dec_year(ds)
            t1 = _date_to_dec_year(de + datetime.timedelta(days=1))
            return {
                "is_calendar": True,
                "date_start": ds.isoformat(),
                "date_end": de.isoformat(),
                "t_start": round(t0, 6),
                "t_end": round(t1, 6),
                "t_mid": round(0.5 * (t0 + t1), 6),
                "span_years": round(t1 - t0, 6),
                "cadence": inferred_cad or "monthly",
            }
    if (m := _ISO_Q_RE.match(p_str)):
        yr, q = int(m.group(1)), int(m.group(2))
        m0 = (q - 1) * 3 + 1
        ds, de = datetime.date(yr, m0, 1), _month_end(yr, m0 + 2)
        t0, t1 = _date_to_dec_year(ds), _date_to_dec_year(de + datetime.timedelta(days=1))
        return {
            "is_calendar": True,
            "date_start": ds.isoformat(),
            "date_end": de.isoformat(),
            "t_start": round(t0, 6),
            "t_end": round(t1, 6),
            "t_mid": round(0.5 * (t0 + t1), 6),
            "span_years": round(t1 - t0, 6),
            "cadence": inferred_cad or "quarterly",
        }
    if (m := _ISO_H_RE.match(p_str)):
        yr, h = int(m.group(1)), int(m.group(2))
        m0 = 1 if h == 1 else 7
        ds, de = datetime.date(yr, m0, 1), _month_end(yr, m0 + 5)
        t0, t1 = _date_to_dec_year(ds), _date_to_dec_year(de + datetime.timedelta(days=1))
        return {
            "is_calendar": True,
            "date_start": ds.isoformat(),
            "date_end": de.isoformat(),
            "t_start": round(t0, 6),
            "t_end": round(t1, 6),
            "t_mid": round(0.5 * (t0 + t1), 6),
            "span_years": round(t1 - t0, 6),
            "cadence": inferred_cad or "semiannual",
        }
    if (m := _ISO_W_RE.match(p_str)):
        yr, wk = int(m.group(1)), int(m.group(2))
        if 1 <= wk <= 53:
            try:
                ds = datetime.date.fromisocalendar(yr, wk, 1)
                de = ds + datetime.timedelta(days=6)
                t0, t1 = _date_to_dec_year(ds), _date_to_dec_year(de + datetime.timedelta(days=1))
                return {
                    "is_calendar": True,
                    "date_start": ds.isoformat(),
                    "date_end": de.isoformat(),
                    "t_start": round(t0, 6),
                    "t_end": round(t1, 6),
                    "t_mid": round(0.5 * (t0 + t1), 6),
                    "span_years": round(t1 - t0, 6),
                    "cadence": inferred_cad or "weekly",
                }
            except ValueError:
                pass
    if (m := _YEAR_SPAN_RE.match(p_str)):
        y0, y1 = int(m.group(1)), int(m.group(2))
        if 1800 <= y0 <= y1 <= 2200:
            ds, de = datetime.date(y0, 1, 1), datetime.date(y1, 12, 31)
            t0, t1 = float(y0), float(y1 + 1)
            return {
                "is_calendar": True,
                "date_start": ds.isoformat(),
                "date_end": de.isoformat(),
                "t_start": round(t0, 6),
                "t_end": round(t1, 6),
                "t_mid": round(0.5 * (t0 + t1), 6),
                "span_years": round(t1 - t0, 6),
                "cadence": inferred_cad or "multi_year",
            }
    if (m := _ISO_Y_RE.match(p_str)):
        yr = int(m.group(1))
        if 1800 <= yr <= 2200:
            return {
                "is_calendar": True,
                "date_start": f"{yr}-01-01",
                "date_end": f"{yr}-12-31",
                "t_start": float(yr),
                "t_end": float(yr + 1),
                "t_mid": float(yr) + 0.5,
                "span_years": 1.0,
                "cadence": inferred_cad or "annual",
            }
    # Decimal year or non-calendar numeric / categorical label (e.g. calendar month 1..12 seasonal profile)
    fv = _to_float_opt(p_str)
    if fv is not None and 1800.0 <= fv <= 2200.0:
        return {
            "is_calendar": True,
            "date_start": None,
            "date_end": None,
            "t_start": round(fv, 6),
            "t_end": round(fv, 6),
            "t_mid": round(fv, 6),
            "span_years": 0.0,
            "cadence": inferred_cad or "irregular",
        }
    return {
        "is_calendar": False,
        "date_start": None,
        "date_end": None,
        "t_start": fv,
        "t_end": fv,
        "t_mid": fv,
        "span_years": 0.0,
        "cadence": inferred_cad or ("seasonal_profile" if p_str.lower() in _MONTH_NAMES else "non_calendar"),
    }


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
_EXPLICIT_COUNT_UNITS = frozenset({"count", "counts", "cases", "deaths", "persons", "people", "individuals", "events", "notifications", "admissions", "hospitalizations", "doses", "tests", "samples", "episodes"})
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


def load_stream_metadata(app_dir: Path | None, cal_doc: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Load per-stream metadata from `calibration.json['stream_metadata']` and/or `output/stream_metadata.json`."""
    merged: dict[str, dict[str, Any]] = {}

    def _ingest(raw: Any) -> None:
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

    if isinstance(cal_doc, Mapping):
        _ingest(cal_doc.get("stream_metadata") or cal_doc.get("streams"))
    if app_dir is not None:
        sm_p = _confine_file(app_dir / "output", "stream_metadata.json")
        if sm_p is not None and sm_p.stat().st_size <= 4 * 1024 * 1024:
            try:
                loaded = json.loads(sm_p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(loaded, dict):
                    _ingest(loaded.get("streams") if "streams" in loaded else loaded)
                elif isinstance(loaded, list):
                    _ingest(loaded)
            except Exception:
                pass
    return merged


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
    - Explicit `units` normalizes into `proportion_fraction` vs `proportion_percent` vs `count:<unit>` vs `unit:<unit>`.
    - When metadata is omitted, recognized metric families (`cases`, `deaths`, `coverage`, `rate`, etc.) are
      grouped into compatible dimensional families so `cases` and `coverage` are NEVER pooled together,
      while compatible count streams (e.g., `cases` across strata) remain in a single pooled group!
    - Unrecognized legacy metrics with no unit metadata get per-metric `legacy_untyped:<metric>` with
      `is_legacy_unknown=True` so callers report the comparability limitation and fail closed.
    """
    ug = str(unit_group or "").strip().lower()
    un = _norm_unit_label(units)
    if ug:
        return ug, un or ug, False
    if un:
        if un == "percent":
            return "proportion:percent", "percent", False
        if un == "proportion":
            return "proportion:fraction", "proportion", False
        if un in _EXPLICIT_COUNT_UNITS:
            return f"count:{un}", un, False
        if "per_" in un or "/" in un or "rate" in un:
            return f"rate:{un}", un, False
        return f"unit:{un}", un, False

    toks = _tok_set(metric)
    m_low = str(metric or "").strip().lower() or "metric"
    if toks & _RATE_TOKENS or "per_100k" in m_low or "per_1000" in m_low or "per_capita" in m_low:
        return f"rate:{m_low}", "rate", False
    if toks & _PROPORTION_TOKENS:
        # Both fraction [0,1] and percentage [0,100] encodings map to a single dimensionless proportion group
        # per encoding scale so two differently-encoded proportion streams do not distort each other either.
        if obs_values:
            max_abs = max((abs(float(v)) for v in obs_values if math.isfinite(float(v))), default=0.0)
            if max_abs > 1.05:
                return "proportion:percent_inferred", "percent_inferred", False
            return "proportion:fraction_inferred", "fraction_inferred", False
        return "proportion:inferred", "proportion", False
    for fam_name, fam_toks in _COUNT_TYPE_TOKENS:
        if toks & fam_toks:
            return f"count:{fam_name}", fam_name, False
    return f"legacy_untyped:{m_low}", "unknown", True


def _metric_base_without_cadence(metric: str) -> str:
    s = str(metric or "").strip().lower()
    s = re.sub(r"(?:^|_)(?:annual|yearly|monthly|weekly|daily|quarterly|semiannual|biweekly|summary|total)(?=$|_)", "_", s)
    return re.sub(r"_+", "_", s).strip("_") or str(metric or "").strip().lower()


def _row_calendar_cadence_and_year(r: Mapping[str, Any]) -> tuple[str, int | None]:
    cb = parse_calendar_bounds(
        r.get("period") if r.get("period") not in (None, "") else r.get("year"),
        date_start=r.get("date_start"),
        date_end=r.get("date_end"),
        cadence=r.get("cadence"),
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

    # First pass: track fine-cadence (monthly/weekly/daily/quarterly) years present per (split, base_metric, stratum)
    fine_years_by_key: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    fine_row_counts: dict[tuple[str, str, str, int], int] = defaultdict(int)
    for raw in rows:
        r = dict(raw)
        sp = str(r.get("split") or "").strip().lower()
        met = str(r.get("metric") or "").strip()
        strat = str(r.get("stratum") or "").strip().lower()
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        role = str(r.get("scoring_role") or r.get("likelihood_role") or meta.get("scoring_role") or meta.get("likelihood_role") or "").strip().lower()
        if role in _EXCLUDED_SCORING_ROLES or meta.get("derived_from") or meta.get("aggregates_stream") or r.get("derived_from"):
            continue
        cad, yr = _row_calendar_cadence_and_year(r)
        if cad in ("daily", "weekly", "monthly", "quarterly", "semiannual") and yr is not None:
            bk = (sp, _metric_base_without_cadence(met), strat)
            fine_years_by_key[bk].add(yr)
            fine_row_counts[(sp, _metric_base_without_cadence(met), strat, yr)] += 1

    # Second pass: filter explicit derived/diagnostic roles AND automatic annual-overlapping-monthly summaries
    for raw in rows:
        r = dict(raw)
        sp = str(r.get("split") or "").strip().lower()
        met = str(r.get("metric") or "").strip()
        strat = str(r.get("stratum") or "").strip().lower()
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        role = str(r.get("scoring_role") or r.get("likelihood_role") or meta.get("scoring_role") or meta.get("likelihood_role") or "").strip().lower()
        derived_from = str(r.get("derived_from") or meta.get("derived_from") or meta.get("aggregates_stream") or "").strip()
        entered_obj = r.get("entered_objective") if "entered_objective" in r else meta.get("entered_objective")
        if isinstance(entered_obj, str):
            entered_obj = entered_obj.strip().lower() not in ("false", "0", "no")

        if role in _EXCLUDED_SCORING_ROLES:
            excluded.append({**r, "_exclude_reason": f"scoring_role={role}"})
            continue
        if entered_obj is False:
            excluded.append({**r, "_exclude_reason": "entered_objective=false"})
            continue
        if derived_from:
            excluded.append({**r, "_exclude_reason": f"derived_from={derived_from}"})
            continue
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
    """Compute unit-safe, overlap-free WAPE shared by BOTH verifier and dashboard (#546).

    - Excludes derived summaries / overlapping coarser summaries so counts are never double-weighted.
    - Computes exact observation-weighted pooled WAPE `sum(|m-o|)/sum(|o|)` WITHIN each compatible unit group.
    - Reports incompatible groups separately in `groups`.
    - Aggregates across incompatible groups using a dimensionless rule (`equal_group_mean` or contract-declared
      `weighted_group_mean`) so changing one stream's reporting units (e.g. fraction vs percentage points) leaves
      stream scores, group scores, overall score, and gate decisions 100% invariant.
    - Handles zero denominators explicitly (`wape=None`, `zero_denominator=True`).
    - For legacy untyped streams lacking unit metadata, reports `comparability_warnings` and sets
      `gate_wape = max(overall_wape, raw_pooled_wape)` so missing metadata never turns a failed check into a pass.
    """
    scored_rows, excluded_rows = detect_derived_summary_rows(rows, stream_meta=stream_meta)
    sc = scoring_contract if isinstance(scoring_contract, Mapping) else {}
    agg_rule = str(sc.get("aggregation_rule") or "equal_group_mean").strip().lower()
    raw_weights = sc.get("group_weights") if isinstance(sc.get("group_weights"), Mapping) else {}

    # Collect per-stream numeric pairs first so inferred proportion scale sees all values of the stream
    stream_rows: dict[tuple[str, str, str], list[tuple[float, float, dict[str, Any]]]] = defaultdict(list)
    for r in scored_rows:
        o = _to_float_opt(r.get("observed"))
        m = _to_float_opt(r.get("modeled") if r.get("modeled") not in (None, "") else r.get("predicted"))
        if o is None or m is None:
            continue
        sp = str(r.get("split") or "").strip().lower()
        met = str(r.get("metric") or "series").strip()
        strat = str(r.get("stratum") or "all").strip()
        stream_rows[(sp, met, strat)].append((o, m, r))

    # Raw legacy pooled WAPE on retained scored rows
    raw_num = sum(abs(m - o) for pts in stream_rows.values() for o, m, _ in pts)
    raw_den = sum(abs(o) for pts in stream_rows.values() for o, _, _ in pts)
    raw_pooled_wape = (raw_num / raw_den) if raw_den > 1e-12 else None

    group_buckets: dict[str, dict[str, Any]] = {}
    has_unknown_comp = False
    unknown_streams: list[str] = []

    for (sp, met, strat), pts in sorted(stream_rows.items()):
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        row0 = pts[0][2]
        units = row0.get("units") or row0.get("unit") or meta.get("units") or meta.get("unit")
        u_grp = row0.get("unit_group") or row0.get("scoring_group") or meta.get("unit_group") or meta.get("scoring_group") or meta.get("scale_family")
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
                "units": u_lbl,
                "abs_err": 0.0,
                "abs_obs": 0.0,
                "n_rows": 0,
                "streams": [],
                "is_legacy_unknown": is_unk,
            },
        )
        s_err = sum(abs(m - o) for o, m, _ in pts)
        s_obs = sum(abs(o) for o, _, _ in pts)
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

    groups_out: dict[str, dict[str, Any]] = {}
    valid_group_wapes: list[tuple[str, float]] = []
    zero_denom_groups: list[str] = []
    for gkey, gb in sorted(group_buckets.items()):
        zden = gb["abs_obs"] <= 1e-12
        gw = (gb["abs_err"] / gb["abs_obs"]) if not zden else None
        if zden:
            zero_denom_groups.append(gkey)
        elif gw is not None:
            valid_group_wapes.append((gkey, gw))
        groups_out[gkey] = {
            "units": gb["units"],
            "wape": round(gw, 4) if gw is not None else None,
            "n_rows": gb["n_rows"],
            "n_streams": len(gb["streams"]),
            "abs_obs_sum": round(gb["abs_obs"], 6),
            "zero_denominator": zden,
            "is_legacy_unknown": gb["is_legacy_unknown"],
            "streams": gb["streams"],
        }

    overall_wape: float | None = None
    eff_weights: dict[str, float] = {}
    if len(valid_group_wapes) == 1:
        gk0, gv0 = valid_group_wapes[0]
        overall_wape = gv0
        eff_weights[gk0] = 1.0
    elif len(valid_group_wapes) > 1:
        if agg_rule == "weighted_group_mean" and raw_weights:
            w_pairs: list[tuple[str, float, float]] = []
            for gk, gv in valid_group_wapes:
                w = _to_float_opt(raw_weights.get(gk))
                if w is not None and w > 0.0:
                    w_pairs.append((gk, gv, w))
            if w_pairs:
                w_sum = sum(w for _, _, w in w_pairs)
                overall_wape = sum(gv * w for _, gv, w in w_pairs) / w_sum
                eff_weights = {gk: round(w / w_sum, 4) for gk, _, w in w_pairs}
        if overall_wape is None:
            agg_rule = "equal_group_mean"
            overall_wape = sum(gv for _, gv in valid_group_wapes) / float(len(valid_group_wapes))
            eq_w = round(1.0 / float(len(valid_group_wapes)), 4)
            eff_weights = {gk: eq_w for gk, _ in valid_group_wapes}

    # Fail-closed guard for legacy files lacking comparability metadata (#546 acceptance test 4)
    gate_wape = overall_wape
    if has_unknown_comp and len(groups_out) > 1 and overall_wape is not None and raw_pooled_wape is not None:
        gate_wape = max(overall_wape, raw_pooled_wape)
    elif gate_wape is None and raw_pooled_wape is not None:
        gate_wape = raw_pooled_wape

    excl_summary: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for er in excluded_rows:
        excl_summary[(
            str(er.get("split") or "").strip().lower(),
            str(er.get("metric") or "").strip(),
            str(er.get("stratum") or "").strip(),
            str(er.get("_exclude_reason") or "excluded"),
        )] += 1
    excluded_streams = [
        {"split": sp, "metric": met, "stratum": strat, "reason": rsn, "n_rows": cnt}
        for (sp, met, strat, rsn), cnt in sorted(excl_summary.items())
    ]

    comp_warnings: list[str] = []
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
        "n_scored_rows": sum(len(pts) for pts in stream_rows.values()),
        "n_excluded_rows": len(excluded_rows),
        "excluded_streams": excluded_streams,
        "zero_denominator_groups": zero_denom_groups,
        "has_unknown_comparability": has_unknown_comp,
        "comparability_warnings": comp_warnings,
        "scoring_population": {
            "n_scored_rows": sum(len(pts) for pts in stream_rows.values()),
            "n_excluded_rows": len(excluded_rows),
            "n_groups": len(groups_out),
            "group_names": sorted(groups_out),
            "excluded_streams": excluded_streams,
        },
    }


# ---------------------------------------------------------------------------
# Issue #543: Separate diagnostic time-series writer & holdout-safe loader
# ---------------------------------------------------------------------------

DIAGNOSTIC_TS_COLUMNS = (
    "stream_id", "split", "metric", "stratum", "period", "date_start", "date_end",
    "cadence", "geography", "observed", "is_missing", "missing_reason",
    "modeled", "ci_low", "ci_high", "ci50_low", "ci50_high", "model",
    "entered_objective", "objective_target", "units", "obs_id",
)


def write_diagnostic_timeseries(
    out_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    stream_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Atomically write `output/calibration_diagnostics_timeseries.csv` (preserving missing gaps vs zeros)."""
    p = Path(out_path)
    extra_cols: list[str] = []
    seen = set(DIAGNOSTIC_TS_COLUMNS)
    for r in rows:
        for k in r:
            ks = str(k)
            if ks not in seen:
                seen.add(ks)
                extra_cols.append(ks)
    cols = [*DIAGNOSTIC_TS_COLUMNS, *sorted(extra_cols)]
    lines: list[str] = []
    import io
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    wr.writeheader()
    for r in rows:
        out_r: dict[str, Any] = {}
        for c in cols:
            v = r.get(c)
            if v is None:
                out_r[c] = ""
            elif isinstance(v, bool):
                out_r[c] = "true" if v else "false"
            else:
                out_r[c] = v
        wr.writerow(out_r)
    _atomic_write_text(p, buf.getvalue())
    if stream_metadata is not None:
        _atomic_write_text(p.parent / "stream_metadata.json", json.dumps({"schema": 1, "streams": dict(stream_metadata)}, indent=2))
    return p


def normalize_model_tag(raw_model: Any) -> str:
    """Normalize explicit `model`/`hypothesis` column labels to canonical lowercase keys (`stacked`, `h1`, `h2`, ...)."""
    s = str(raw_model or "").strip().lower()
    if not s or s in ("stacked", "ensemble", "stacked_ensemble", "pooled", "bma", "consensus"):
        return "stacked"
    m = re.match(r"^(?:hyp(?:othesis)?|model)?[_\-\s]*h?(\d+[a-z]?)$", s)
    if m and (s.startswith(("h", "hyp", "model")) or s.isdigit()):
        return f"h{m.group(1)}"
    return re.sub(r"[^a-z0-9_]+", "_", s).strip("_") or "stacked"


def load_diagnostic_timeseries(
    app_dir: Path,
    *,
    allow_holdout: bool,
    cal_doc: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load `output/calibration_diagnostics_timeseries.csv` cleanly without altering scored fit counts (#543)."""
    out_dir = app_dir / "output"
    stream_meta = load_stream_metadata(app_dir, cal_doc)
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}, [], stream_meta

    diag_files: list[Path] = []
    for cand_name in ("calibration_diagnostics_timeseries.csv", "diagnostic_timeseries.csv"):
        fp = _confine_file(out_dir, cand_name)
        if fp is not None:
            diag_files.append(fp)
    for extra in sorted(out_dir.glob("calibration_diagnostics_*.csv")):
        if not allow_holdout and _HOLDOUT_PATH_RE.search(extra.name):
            continue
        fp = _confine_file(out_dir, extra.name)
        if fp is not None and fp not in diag_files:
            diag_files.append(fp)

    grouped: dict[tuple[str, str, str], dict[tuple[str, str, str], dict[str, Any]]] = defaultdict(dict)
    meta_by_sid: dict[tuple[str, str, str], dict[str, Any]] = {}

    for fp in diag_files:
        try:
            with fp.open(encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    continue
                for row in reader:
                    split = str(row.get("split") or "").strip()
                    if not allow_holdout:
                        if not _is_allowed_preholdout_split(split):
                            continue
                    elif not split:
                        split = "unspecified"
                    metric = str(row.get("metric") or row.get("stream_id") or "diagnostic").strip()
                    stratum = str(row.get("stratum") or row.get("geography") or "all").strip()
                    period = str(row.get("period") or row.get("date_start") or "").strip()
                    if not period:
                        continue
                    d_start = str(row.get("date_start") or "").strip()
                    d_end = str(row.get("date_end") or "").strip()
                    cad = str(row.get("cadence") or "").strip()
                    geo = str(row.get("geography") or stratum).strip()
                    cal_b = parse_calendar_bounds(period, date_start=d_start or None, date_end=d_end or None, cadence=cad or None)

                    raw_obs = row.get("observed")
                    obs = _to_float_opt(raw_obs)
                    raw_miss = str(row.get("is_missing") or "").strip().lower()
                    is_missing = (raw_miss in ("true", "1", "yes")) or (obs is None and str(raw_obs or "").strip().lower() in _MISSING_STRS)
                    if obs is not None:
                        is_missing = False

                    mod = _to_float_opt(row.get("modeled") if row.get("modeled") not in (None, "") else row.get("predicted"))
                    lo = _to_float_opt(row.get("ci_low"))
                    hi = _to_float_opt(row.get("ci_high"))
                    lo50 = _to_float_opt(row.get("ci50_low"))
                    hi50 = _to_float_opt(row.get("ci50_high"))
                    mtag = normalize_model_tag(row.get("model") or row.get("hypothesis"))
                    obs_id = str(row.get("obs_id") or "").strip()
                    miss_reason = str(row.get("missing_reason") or "").strip()

                    gkey = (split, metric, stratum)
                    pkey = (period, d_start, d_end)
                    rec = grouped[gkey].setdefault(
                        pkey,
                        {
                            "period": period,
                            "obs": obs,
                            "is_missing": is_missing,
                            **({"missing_reason": miss_reason} if miss_reason else {}),
                            **({"obs_id": obs_id} if obs_id else {}),
                            "date_start": cal_b["date_start"],
                            "date_end": cal_b["date_end"],
                            "t_start": cal_b["t_start"],
                            "t_end": cal_b["t_end"],
                            "t_mid": cal_b["t_mid"],
                            "span_years": cal_b["span_years"],
                            "is_calendar": cal_b["is_calendar"],
                        },
                    )
                    if rec["obs"] is None and obs is not None:
                        rec["obs"] = obs
                        rec["is_missing"] = False
                    if mtag == "stacked":
                        if mod is not None:
                            rec["stacked"] = mod
                        if lo is not None and hi is not None:
                            rec["ci_low"], rec["ci_high"] = min(lo, hi), max(lo, hi)
                        if lo50 is not None and hi50 is not None:
                            rec["ci50_low"], rec["ci50_high"] = min(lo50, hi50), max(lo50, hi50)
                    else:
                        if mod is not None:
                            rec[mtag] = mod
                        if lo is not None and hi is not None:
                            rec[f"{mtag}_ci_low"], rec[f"{mtag}_ci_high"] = min(lo, hi), max(lo, hi)
                        rec.setdefault("hypotheses", {})[mtag] = {
                            "modeled": mod,
                            **({"ci_low": min(lo, hi), "ci_high": max(lo, hi)} if (lo is not None and hi is not None) else {}),
                        }
                    # Also support inline h1/h2 columns when present on stacked row
                    for hk in ("h1", "h2", "h3"):
                        hv = _to_float_opt(row.get(hk))
                        if hv is not None:
                            rec[hk] = hv
                            hlo = _to_float_opt(row.get(f"{hk}_ci_low"))
                            hhi = _to_float_opt(row.get(f"{hk}_ci_high"))
                            if hlo is not None and hhi is not None:
                                rec[f"{hk}_ci_low"], rec[f"{hk}_ci_high"] = min(hlo, hhi), max(hlo, hhi)
                                rec.setdefault("hypotheses", {})[hk] = {"modeled": hv, "ci_low": min(hlo, hhi), "ci_high": max(hlo, hhi)}

                    sm_row = meta_by_sid.setdefault(gkey, {})
                    if not sm_row.get("cadence") and cal_b.get("cadence"):
                        sm_row["cadence"] = cal_b["cadence"]
                    if not sm_row.get("geography") and geo:
                        sm_row["geography"] = geo
                    if not sm_row.get("objective_target") and row.get("objective_target"):
                        sm_row["objective_target"] = str(row.get("objective_target")).strip()
                    if "entered_objective" not in sm_row and str(row.get("entered_objective") or "").strip():
                        sm_row["entered_objective"] = str(row.get("entered_objective")).strip().lower() in ("true", "1", "yes")
                    if not sm_row.get("units") and row.get("units"):
                        sm_row["units"] = str(row.get("units")).strip()
        except (OSError, csv.Error):
            continue

    diag_series: dict[str, Any] = {}
    diag_summary: list[dict[str, Any]] = []
    for (split, metric, stratum), pmap in sorted(grouped.items()):
        pts = sorted(
            pmap.values(),
            key=lambda r: (0 if r.get("t_mid") is not None else 1, float(r["t_mid"]) if r.get("t_mid") is not None else 0.0, str(r.get("period") or "")),
        )
        sid = f"diag|{split}|{metric}|{stratum}"
        n_observed = sum(1 for r in pts if r.get("obs") is not None and not r.get("is_missing"))
        n_missing = sum(1 for r in pts if r.get("is_missing") or r.get("obs") is None)
        n_zeros = sum(1 for r in pts if r.get("obs") == 0.0 and not r.get("is_missing"))
        sm_ext = _lookup_stream_meta(stream_meta, split=split, metric=metric, stratum=stratum)
        sm_loc = meta_by_sid.get((split, metric, stratum), {})
        entered_obj = sm_ext.get("entered_objective") if "entered_objective" in sm_ext else sm_loc.get("entered_objective", False)
        obj_target = str(sm_ext.get("likelihood_target") or sm_loc.get("objective_target") or ("diagnostic_only" if not entered_obj else "fitted_target"))
        src_cad = str(sm_ext.get("source_cadence") or sm_loc.get("cadence") or "unspecified")
        exp_res = str(sm_ext.get("exported_resolution") or sm_loc.get("cadence") or "unspecified")
        agg_note = str(sm_ext.get("aggregation_note") or sm_ext.get("transformations") or "")
        date_starts = [r["date_start"] for r in pts if r.get("date_start")]
        date_ends = [r["date_end"] for r in pts if r.get("date_end")]
        obs_window = f"{min(date_starts)} to {max(date_ends)}" if (date_starts and date_ends) else f"{pts[0]['period']} to {pts[-1]['period']}"

        def _dwape(field: str) -> float | None:
            pairs = [(r["obs"], r.get(field)) for r in pts if r.get("obs") is not None and not r.get("is_missing") and r.get(field) is not None]
            if not pairs:
                return None
            den = sum(abs(o) for o, _ in pairs)
            return round(sum(abs(m - o) for o, m in pairs) / den, 4) if den > 1e-12 else None

        n_cov_eval = n_in_band = n_out_of_band = 0
        for r in pts:
            o, lo, hi = r.get("obs"), r.get("ci_low"), r.get("ci_high")
            if o is not None and not r.get("is_missing") and lo is not None and hi is not None:
                n_cov_eval += 1
                in_b = (min(lo, hi) - 1e-9 <= o <= max(lo, hi) + 1e-9)
                r["out_of_band"] = not in_b
                if in_b:
                    n_in_band += 1
                else:
                    n_out_of_band += 1

        diag_series[sid] = {
            "id": sid,
            "is_diagnostic": True,
            "entered_objective": bool(entered_obj),
            "likelihood_target": obj_target,
            "source_cadence": src_cad,
            "exported_resolution": exp_res,
            "geography": str(sm_ext.get("geography") or sm_loc.get("geography") or stratum),
            "observation_window": obs_window,
            "aggregation_note": agg_note,
            "units": str(sm_ext.get("units") or sm_loc.get("units") or ""),
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "role_group": "diagnostic_timeseries",
            "n_total_periods": len(pts),
            "n_obs": n_observed,
            "n_missing_gaps": n_missing,
            "n_reported_zeros": n_zeros,
            "n_cov_eval": n_cov_eval,
            "n_out_of_band": n_out_of_band,
            "is_calendar_axis": any(r.get("is_calendar") for r in pts),
            "points": pts,
        }
        diag_summary.append({
            "id": sid,
            "is_diagnostic": True,
            "entered_objective": bool(entered_obj),
            "likelihood_target": obj_target,
            "source_cadence": src_cad,
            "exported_resolution": exp_res,
            "observation_window": obs_window,
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "role_group": "diagnostic_timeseries",
            "n_obs": n_observed,
            "n_total_periods": len(pts),
            "n_missing_gaps": n_missing,
            "n_reported_zeros": n_zeros,
            "wape_stacked": _dwape("stacked"),
            "wape_h1": _dwape("h1"),
            "wape_h2": _dwape("h2"),
            "ci_cov": round(n_in_band / n_cov_eval, 3) if n_cov_eval else None,
            "n_cov_eval": n_cov_eval,
            "n_in_band": n_in_band,
            "n_out_of_band": n_out_of_band,
        })
    return diag_series, diag_summary, stream_meta


# ---------------------------------------------------------------------------
# Issue #544: Bidirectional observation <-> source provenance graph
# ---------------------------------------------------------------------------

def write_observation_provenance(
    out_path: str | Path,
    *,
    sources: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    observations: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> Path:
    """Atomically write `output/observation_provenance.json` carrying source/element/observation lineage."""
    src_map: dict[str, dict[str, Any]] = {}
    if isinstance(sources, Mapping):
        for k, v in sources.items():
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("source_id", str(k))
                src_map[str(k)] = rec
    else:
        for idx, v in enumerate(sources):
            if isinstance(v, Mapping):
                rec = dict(v)
                sid = str(rec.get("source_id") or f"src_{idx}")
                rec["source_id"] = sid
                src_map[sid] = rec

    obs_list: list[dict[str, Any]] = []
    if isinstance(observations, Mapping):
        for k, v in observations.items():
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("obs_id", str(k))
                obs_list.append(rec)
    else:
        for idx, v in enumerate(observations):
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("obs_id", f"obs_{idx}")
                obs_list.append(rec)

    payload = {"schema": 1, "sources": src_map, "observations": obs_list}
    return _atomic_write_text(Path(out_path), json.dumps(payload, indent=2, allow_nan=False))


def _is_sealed_safe_source_file(filename: str, *, allow_holdout: bool) -> bool:
    if allow_holdout:
        return True
    fn = str(filename or "").strip()
    if not fn:
        return True
    if _HOLDOUT_PATH_RE.search(fn):
        return False
    low = fn.lower()
    # Match calibration_dashboard._extract_data_inventory: while sealed, raw unsplit CSVs may contain holdout rows
    if low.endswith(".csv") and not low.endswith("_train.csv"):
        return False
    return True


def _safe_http_url(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.startswith(("http://", "https://")) and len(s) <= 500:
        return s
    return ""


def _redact_element_for_sealed(el: Mapping[str, Any], *, file_safe: bool, allow_holdout: bool) -> dict[str, Any] | None:
    if allow_holdout:
        return dict(el)
    sp = str(el.get("split") or "").strip()
    if sp and not _is_allowed_preholdout_split(sp):
        return None
    txt_check = " ".join(str(el.get(k) or "") for k in ("element_id", "label", "excerpt", "notes"))
    if _HOLDOUT_TEXT_RE.search(txt_check) or not file_safe:
        return None
    return dict(el)


def load_observation_provenance(
    app_dir: Path,
    *,
    allow_holdout: bool,
    fit_series: Mapping[str, Any] | None = None,
    diag_series: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load, digest-validate, and holdout-redact bidirectional observation<->source provenance (#544)."""
    out_dir = app_dir / "output"
    data_dir = app_dir / "data_collected"

    # Compute live SHA-256 digests of confined files under data_collected/ + read manifest digests
    live_digests: dict[str, str] = {}
    if data_dir.is_dir() and not data_dir.is_symlink():
        for p in sorted(data_dir.rglob("*")):
            if not p.is_file() or _has_symlink_component(p, data_dir):
                continue
            rel = p.relative_to(data_dir).as_posix()
            try:
                live_digests[rel] = _sha256_file(p.resolve())
            except OSError:
                continue

    prov_p = _confine_file(out_dir, "observation_provenance.json")
    raw_doc: dict[str, Any] = {}
    present = False
    if prov_p is not None and prov_p.stat().st_size <= 16 * 1024 * 1024:
        try:
            loaded = json.loads(prov_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                raw_doc = loaded
                present = True
        except Exception:
            raw_doc = {}

    raw_sources = raw_doc.get("sources") if isinstance(raw_doc.get("sources"), (dict, list)) else {}
    src_iter: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_sources, dict):
        src_iter = [(str(k), v) for k, v in raw_sources.items() if isinstance(v, dict)]
    elif isinstance(raw_sources, list):
        src_iter = [(str(v.get("source_id") or f"src_{i}"), v) for i, v in enumerate(raw_sources) if isinstance(v, dict)]

    sources_by_id: dict[str, dict[str, Any]] = {}
    stale_source_ids: set[str] = set()
    redacted_sources = 0

    for sid, srec in src_iter:
        fn = str(srec.get("filename") or "").strip()
        while fn.startswith("./"):
            fn = fn[2:]
        if fn.startswith("data_collected/"):
            fn = fn[len("data_collected/") :]
        role = str(srec.get("role") or "calibration").strip().lower()
        file_safe = _is_sealed_safe_source_file(fn, allow_holdout=allow_holdout)
        if not allow_holdout and (
            _HOLDOUT_PATH_RE.search(sid)
            or _HOLDOUT_PATH_RE.search(fn)
            or _HOLDOUT_TEXT_RE.search(role)
            or not file_safe
        ):
            redacted_sources += 1
            continue

        decl_sha = str(srec.get("source_sha256") or srec.get("sha256") or "").strip().lower()
        actual_sha = live_digests.get(fn) if fn else None
        digest_status = "unverified"
        if decl_sha and actual_sha:
            digest_status = "valid" if (actual_sha == decl_sha or actual_sha.startswith(decl_sha)) else "stale_digest"
        elif decl_sha and fn and fn not in live_digests:
            digest_status = "source_missing"
        if digest_status in ("stale_digest", "source_missing"):
            stale_source_ids.add(sid)

        media_type = str(srec.get("media_type") or srec.get("type") or "dataset").strip().lower()
        is_reconstructed = bool(
            srec.get("is_reconstructed")
            or media_type in ("histogram", "digitized_histogram", "digitized_figure")
            or "digitiz" in str(srec.get("extraction_method") or "").lower()
        )
        raw_els = srec.get("elements") if isinstance(srec.get("elements"), list) else []
        safe_els: list[dict[str, Any]] = []
        for el in raw_els:
            if not isinstance(el, dict):
                continue
            cleaned_el = _redact_element_for_sealed(el, file_safe=file_safe, allow_holdout=allow_holdout)
            if cleaned_el is not None:
                cleaned_el.setdefault("derived_observations", [])
                safe_els.append(cleaned_el)

        sources_by_id[sid] = {
            "source_id": sid,
            "filename": fn,
            "title": str(srec.get("title") or srec.get("label") or fn or sid),
            "media_type": media_type,
            "source_url": _safe_http_url(srec.get("source_url") or srec.get("url")),
            "source_sha256": decl_sha,
            "actual_sha256": actual_sha,
            "source_version": str(srec.get("source_version") or ""),
            "digest_status": digest_status,
            "extraction_method": str(srec.get("extraction_method") or "unspecified"),
            "is_reconstructed": is_reconstructed,
            "reconstructed_label": (
                "Reconstructed from digitized source data (original chart not embedded)"
                if is_reconstructed
                else ""
            ),
            "units": str(srec.get("units") or ""),
            "denominator": str(srec.get("denominator") or ""),
            "role": role,
            "exclusion_reason": str(srec.get("exclusion_reason") or ""),
            "locator": dict(srec["locator"]) if isinstance(srec.get("locator"), dict) else {},
            "histogram": dict(srec["histogram"]) if isinstance(srec.get("histogram"), dict) else None,
            "elements": safe_els,
            "derived_observations": [],
            "excluded_observations": [],
        }

    raw_obs = raw_doc.get("observations") if isinstance(raw_doc.get("observations"), (dict, list)) else []
    obs_iter: list[dict[str, Any]] = []
    if isinstance(raw_obs, dict):
        for k, v in raw_obs.items():
            if isinstance(v, dict):
                obs_iter.append({"obs_id": str(k), **v})
    elif isinstance(raw_obs, list):
        obs_iter = [v for v in raw_obs if isinstance(v, dict)]

    obs_by_id: dict[str, dict[str, Any]] = {}
    obs_by_fit_key: dict[str, dict[str, Any]] = {}
    redacted_obs = 0
    n_stale_obs = 0

    for idx, orec in enumerate(obs_iter):
        oid = str(orec.get("obs_id") or f"obs_{idx}").strip()
        split = str(orec.get("split") or "").strip()
        metric = str(orec.get("metric") or "").strip()
        stratum = str(orec.get("stratum") or "all").strip()
        period = str(orec.get("period") or "").strip()
        role = str(orec.get("role") or "calibration").strip().lower()
        fit_key = str(orec.get("fit_key") or (f"{split}|{metric}|{stratum}|{period}" if metric and period else "")).strip()

        if not allow_holdout:
            if (split and not _is_allowed_preholdout_split(split)) or _is_holdout_fit_split(split):
                redacted_obs += 1
                continue
            if _HOLDOUT_PATH_RE.search(oid) or _HOLDOUT_PATH_RE.search(fit_key) or _HOLDOUT_TEXT_RE.search(role):
                redacted_obs += 1
                continue

        raw_refs = orec.get("source_refs") if isinstance(orec.get("source_refs"), list) else []
        refs_out: list[dict[str, Any]] = []
        any_stale = False
        any_reconstructed = bool(orec.get("is_reconstructed"))
        skip_obs_due_to_sealed_source = False

        for rref in raw_refs:
            if not isinstance(rref, dict):
                continue
            rsid = str(rref.get("source_id") or "").strip()
            rfn = str(rref.get("filename") or (sources_by_id.get(rsid, {}).get("filename") if rsid else "") or "").strip()
            while rfn.startswith("./"):
                rfn = rfn[2:]
            if rfn.startswith("data_collected/"):
                rfn = rfn[len("data_collected/") :]
            if not allow_holdout and (
                (rsid and rsid not in sources_by_id and rsid in {k for k, _ in src_iter})
                or not _is_sealed_safe_source_file(rfn, allow_holdout=False)
                or _HOLDOUT_PATH_RE.search(rfn)
            ):
                skip_obs_due_to_sealed_source = True
                break

            ref_decl_sha = str(rref.get("source_sha256") or rref.get("sha256") or sources_by_id.get(rsid, {}).get("source_sha256") or "").strip().lower()
            ref_actual_sha = live_digests.get(rfn) if rfn else None
            ref_status = "valid"
            if rsid in stale_source_ids:
                ref_status = "stale_digest"
            elif ref_decl_sha and ref_actual_sha:
                if not (ref_actual_sha == ref_decl_sha or ref_actual_sha.startswith(ref_decl_sha)):
                    ref_status = "stale_digest"
            elif ref_decl_sha and rfn and rfn not in live_digests:
                ref_status = "source_missing"
            elif not ref_decl_sha and not rref.get("locator"):
                ref_status = "missing_locator"

            if ref_status in ("stale_digest", "source_missing"):
                any_stale = True
            src_obj = sources_by_id.get(rsid)
            if src_obj and src_obj.get("is_reconstructed"):
                any_reconstructed = True

            loc = dict(rref["locator"]) if isinstance(rref.get("locator"), dict) else {}
            if not loc and src_obj and src_obj.get("locator"):
                loc = dict(src_obj["locator"])
            if loc.get("bin_edges") or rref.get("bin_edges"):
                any_reconstructed = True

            refs_out.append({
                "source_id": rsid,
                "element_id": str(rref.get("element_id") or ""),
                "filename": rfn,
                "source_url": _safe_http_url(rref.get("source_url") or (src_obj.get("source_url") if src_obj else "")),
                "locator": loc,
                "raw_value": rref.get("raw_value"),
                "excerpt": str(rref.get("excerpt") or "")[:240],
                "extraction_method": str(rref.get("extraction_method") or (src_obj.get("extraction_method") if src_obj else "unspecified")),
                "digest_status": ref_status,
                "is_reconstructed": any_reconstructed,
            })

        if skip_obs_due_to_sealed_source:
            redacted_obs += 1
            continue

        if any_stale:
            n_stale_obs += 1
        has_locator = any(bool(r.get("locator")) for r in refs_out)
        prov_status = "stale_digest" if any_stale else ("verified" if (refs_out and has_locator) else "missing_locator")
        transf = orec.get("transformation")
        if isinstance(transf, str):
            transf_obj: dict[str, Any] = {"op": transf, "note": transf}
        elif isinstance(transf, dict):
            transf_obj = dict(transf)
        else:
            transf_obj = {"op": "direct", "note": ""}

        obs_entry = {
            "obs_id": oid,
            "fit_key": fit_key,
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "period": period,
            "value": _to_float_opt(orec.get("value")),
            "units": str(orec.get("units") or ""),
            "denominator": str(orec.get("denominator") or ""),
            "role": role,
            "transformation": transf_obj,
            "digitization_uncertainty": orec.get("digitization_uncertainty"),
            "is_reconstructed": any_reconstructed,
            "reconstructed_label": (
                "Reconstructed from digitized source (original plot not embedded)"
                if any_reconstructed
                else ""
            ),
            "provenance_status": prov_status,
            "stale": any_stale,
            "source_refs": refs_out,
        }
        obs_by_id[oid] = obs_entry
        if fit_key:
            obs_by_fit_key[fit_key] = obs_entry

        # Populate reverse links: source -> observations AND element -> observations
        rev_link = {
            "obs_id": oid,
            "fit_key": fit_key,
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "period": period,
            "value": obs_entry["value"],
            "role": role,
            "op": str(transf_obj.get("op") or "direct"),
            "expression": str(transf_obj.get("expression") or transf_obj.get("note") or ""),
            "stale": any_stale,
        }
        for rref in refs_out:
            rsid = rref.get("source_id") or ""
            rel_id = rref.get("element_id") or ""
            if rsid in sources_by_id:
                tgt_list = "excluded_observations" if role == "excluded" else "derived_observations"
                if rev_link not in sources_by_id[rsid][tgt_list]:
                    sources_by_id[rsid][tgt_list].append(rev_link)
                if rel_id:
                    for el in sources_by_id[rsid]["elements"]:
                        if str(el.get("element_id") or "") == rel_id and rev_link not in el["derived_observations"]:
                            el["derived_observations"].append(rev_link)

    # Count legacy observations in fit_series/diag_series that have NO provenance locator
    n_fit_total = 0
    n_fit_linked = 0
    n_fit_gaps = 0
    for smap in (fit_series or {}, diag_series or {}):
        if not isinstance(smap, Mapping):
            continue
        for ser in smap.values():
            if not isinstance(ser, Mapping):
                continue
            sp = str(ser.get("split") or "")
            met = str(ser.get("metric") or "")
            strat = str(ser.get("stratum") or "")
            for pt in ser.get("points") or ():
                if not isinstance(pt, Mapping) or pt.get("obs") is None or pt.get("is_missing"):
                    continue
                n_fit_total += 1
                fk = f"{sp}|{met}|{strat}|{pt.get('period', '')}"
                oid = str(pt.get("obs_id") or "")
                hit = (obs_by_id.get(oid) if oid else None) or obs_by_fit_key.get(fk)
                if hit is not None and hit.get("provenance_status") == "verified":
                    n_fit_linked += 1
                else:
                    n_fit_gaps += 1

    return {
        "present": present,
        "allow_holdout": bool(allow_holdout),
        "sources": sources_by_id,
        "observations_by_id": obs_by_id,
        "observations_by_fit_key": obs_by_fit_key,
        "summary": {
            "n_sources": len(sources_by_id),
            "n_observations": len(obs_by_id),
            "n_stale_sources": len(stale_source_ids),
            "n_stale_observations": n_stale_obs,
            "n_fit_obs_total": n_fit_total,
            "n_fit_obs_verified": n_fit_linked,
            "n_fit_obs_provenance_gap": n_fit_gaps,
            "redacted_while_sealed": redacted_sources + redacted_obs,
            "has_legacy_provenance_gap": (not present) or (n_fit_gaps > 0),
        },
    }
