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
_TRAIN_ONLY_SPLITS: frozenset[str] = frozenset({"train", "fit", "calibration", "in_sample", "training"})
_MODEL_COL_CANDIDATES: tuple[str, ...] = ("model", "hypothesis", "model_id", "hypothesis_id", "member")
_HYP_SUFFIX_RE = re.compile(r"^(?P<base>.+?)[_-](?P<tag>h\d+[a-z]?|hyp\d+[a-z]?|stacked|ensemble)$", re.I)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_HOLDOUT_PATH_RE = re.compile(
    r"(?:^|[/_.\-|:,;\s])(?<!pre_)(?<!pre-)(?:holdout\d*|held_?out\d*|unblind(?:ed)?|post_?cutoff|post_?unlock|out_of_sample|sealed_?eval|test_split|oos|stage2b)(?:[/_.\-|:,;\s]|$)",
    re.I,
)
_HOLDOUT_TEXT_RE = re.compile(
    r"(?i)(?<![a-z])(?<!pre[-_ ])(?:holdout|held[-_ ]?out|out[-_ ]?of[-_ ]?sample|post[-_ ]?unlock|unblinded)(?![a-z])"
)
_MISSING_STRS = frozenset({"", "na", "n/a", "nan", "null", "none", "missing", "unreported", "nd", "-", "—"})
_RATE_PHRASE_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:per[\s_/-]*(?:100k|100000|10k|10000|1000|million|1m|capita|person[\s_/-]*year|py)|/\s*(?:100k|1000|million|py|yr|year)|rate|hazard|density)(?:$|[^a-z0-9])",
    re.I,
)
_SEALED_OUTCOME_META_KEYS = frozenset({
    "observed", "obs", "actual", "truth", "modeled", "predicted", "ci_low", "ci_high", "wape", "holdout_wape", "values", "counts",
})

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
        if 1800 <= yr <= 2200 and 1 <= mo <= 12:
            try:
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
            except ValueError:
                pass
    if (m := _ISO_Q_RE.match(p_str)):
        yr, q = int(m.group(1)), int(m.group(2))
        if 1800 <= yr <= 2200:
            try:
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
            except ValueError:
                pass
    if (m := _ISO_H_RE.match(p_str)):
        yr, h = int(m.group(1)), int(m.group(2))
        if 1800 <= yr <= 2200:
            try:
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
            except ValueError:
                pass
    if (m := _ISO_W_RE.match(p_str)):
        yr, wk = int(m.group(1)), int(m.group(2))
        if 1800 <= yr <= 2200 and 1 <= wk <= 53:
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


def _row_ci_get(r: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    """Case-insensitive alias lookup matching `holdout_seal._fit_row_ci` while preserving bool `False` and numeric `0`."""
    for nm in names:
        if nm in r:
            v = r[nm]
            if v is not None and (not isinstance(v, str) or v.strip() != ""):
                return v
    low_m: dict[str, Any] = {}
    for k, v in r.items():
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

    def _row_exclusion_reason(r: Mapping[str, Any]) -> str | None:
        sp = str(_row_ci_get(r, ("split",)) or "").strip().lower()
        met = str(_row_ci_get(r, ("metric",)) or "").strip()
        strat = str(_row_ci_get(r, ("stratum",)) or "").strip().lower()
        meta = _lookup_stream_meta(stream_meta, split=sp, metric=met, stratum=strat)
        role = str(
            _row_ci_get(r, ("scoring_role", "likelihood_role"))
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
    wr = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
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
    raw_stream_meta = load_stream_metadata(app_dir, cal_doc)
    stream_meta = redact_stream_metadata_for_sealed(raw_stream_meta, allow_holdout=allow_holdout)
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

    grouped: dict[tuple[str, str, str, str], dict[tuple[str, str, str, str], dict[str, Any]]] = defaultdict(dict)
    meta_by_sid: dict[tuple[str, str, str, str], dict[str, Any]] = {}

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
                    explicit_sid = str(row.get("stream_id") or "").strip()
                    metric = str(row.get("metric") or explicit_sid or "diagnostic").strip()
                    stratum = str(row.get("stratum") or row.get("geography") or "all").strip()
                    period = str(row.get("period") or row.get("date_start") or "").strip()
                    if not period:
                        continue
                    d_start = str(row.get("date_start") or "").strip()
                    d_end = str(row.get("date_end") or "").strip()
                    cad = str(row.get("cadence") or "").strip()
                    geo = str(row.get("geography") or stratum).strip()
                    # Keep distinct geographies / explicit stream_ids separate so North & South never merge!
                    eff_stratum = (
                        f"{stratum} ({geo})"
                        if (geo and stratum and geo.lower() != stratum.lower() and geo.lower() not in stratum.lower())
                        else (stratum or geo or "all")
                    )
                    stream_disc = explicit_sid if (explicit_sid and explicit_sid.lower() not in (metric.lower(), f"{split}|{metric}|{stratum}".lower())) else ""
                    cal_b = parse_calendar_bounds(period, date_start=d_start or None, date_end=d_end or None, cadence=cad or None)

                    raw_obs = row.get("observed")
                    raw_miss = str(row.get("is_missing") or "").strip().lower()
                    explicit_miss = raw_miss in ("true", "1", "yes")
                    if explicit_miss:
                        obs = None
                        is_missing = True
                    else:
                        obs = _to_float_opt(raw_obs)
                        is_missing = (obs is None)

                    mod = _to_float_opt(row.get("modeled") if row.get("modeled") not in (None, "") else row.get("predicted"))
                    lo = _to_float_opt(row.get("ci_low"))
                    hi = _to_float_opt(row.get("ci_high"))
                    lo50 = _to_float_opt(row.get("ci50_low"))
                    hi50 = _to_float_opt(row.get("ci50_high"))
                    mtag = normalize_model_tag(row.get("model") or row.get("hypothesis"))
                    obs_id = str(row.get("obs_id") or "").strip()
                    miss_reason = str(row.get("missing_reason") or "").strip()

                    gkey = (split, metric, eff_stratum, stream_disc)
                    pkey = (period, d_start, d_end, obs_id)
                    is_primary_m = (mtag == "stacked")
                    rec = grouped[gkey].get(pkey)
                    if rec is None:
                        rec = {
                            "period": period,
                            "obs": obs,
                            "is_missing": is_missing,
                            "_explicit_missing": bool(explicit_miss),
                            "_has_primary": is_primary_m,
                            **({"missing_reason": miss_reason} if miss_reason else {}),
                            **({"obs_id": obs_id} if obs_id else {}),
                            "date_start": cal_b["date_start"],
                            "date_end": cal_b["date_end"],
                            "t_start": cal_b["t_start"],
                            "t_end": cal_b["t_end"],
                            "t_mid": cal_b["t_mid"],
                            "span_years": cal_b["span_years"],
                            "is_calendar": cal_b["is_calendar"],
                        }
                        grouped[gkey][pkey] = rec
                    else:
                        if explicit_miss:
                            rec["obs"] = None
                            rec["is_missing"] = True
                            rec["_explicit_missing"] = True
                            if miss_reason:
                                rec["missing_reason"] = miss_reason
                        elif obs is not None and not rec.get("_explicit_missing"):
                            if rec["obs"] is None or (is_primary_m and not rec.get("_has_primary")):
                                rec["obs"] = obs
                                rec["is_missing"] = False
                        if is_primary_m:
                            rec["_has_primary"] = True
                    if mtag == "stacked":
                        if mod is not None:
                            rec["stacked"] = mod
                        if lo is not None and hi is not None:
                            rec["ci_low"], rec["ci_high"] = min(lo, hi), max(lo, hi)
                        if lo50 is not None and hi50 is not None:
                            rec["ci50_low"], rec["ci50_high"] = min(lo50, hi50), max(lo50, hi50)
                    else:
                        if mtag in ("h1", "h2", "h3"):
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
                    if not sm_row.get("raw_stratum") and stratum:
                        sm_row["raw_stratum"] = stratum
                    if not sm_row.get("stream_id") and explicit_sid:
                        sm_row["stream_id"] = explicit_sid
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
    for gkey, pmap in sorted(grouped.items()):
        split, metric, stratum, stream_disc = gkey
        pts = sorted(
            pmap.values(),
            key=lambda r: (0 if r.get("t_mid") is not None else 1, float(r["t_mid"]) if r.get("t_mid") is not None else 0.0, str(r.get("period") or "")),
        )
        sid = f"diag|{split}|{metric}|{stratum}" + (f"|{stream_disc}" if stream_disc else "")
        n_observed = sum(1 for r in pts if r.get("obs") is not None and not r.get("is_missing"))
        n_missing = sum(1 for r in pts if r.get("is_missing") or r.get("obs") is None)
        n_zeros = sum(1 for r in pts if r.get("obs") == 0.0 and not r.get("is_missing"))
        sm_loc = meta_by_sid.get(gkey, {})
        sm_ext = (
            _lookup_stream_meta(stream_meta, split=split, metric=stream_disc or metric, stratum=sm_loc.get("raw_stratum") or stratum)
            or _lookup_stream_meta(stream_meta, split=split, metric=metric, stratum=stratum)
        )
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
            r.pop("_explicit_missing", None)
            r.pop("_has_primary", None)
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

    # Lazily hash ONLY confined files under data_collected/ actually referenced by provenance records
    _digest_cache: dict[str, str | None] = {}

    def _live_digest_for(rel_fn: str) -> str | None:
        if not rel_fn:
            return None
        if rel_fn in _digest_cache:
            return _digest_cache[rel_fn]
        fp = _confine_file(data_dir, rel_fn)
        if fp is None:
            _digest_cache[rel_fn] = None
            return None
        try:
            dg = _sha256_file(fp)
        except OSError:
            dg = None
        _digest_cache[rel_fn] = dg
        return dg

    raw_sources = raw_doc.get("sources") if isinstance(raw_doc.get("sources"), (dict, list)) else {}
    src_iter: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_sources, dict):
        src_iter = [(str(k), v) for k, v in raw_sources.items() if isinstance(v, dict)]
    elif isinstance(raw_sources, list):
        src_iter = [(str(v.get("source_id") or f"src_{i}"), v) for i, v in enumerate(raw_sources) if isinstance(v, dict)]

    sources_by_id: dict[str, dict[str, Any]] = {}
    source_split_by_id: dict[str, str] = {}
    source_had_redacted_el: set[str] = set()
    redacted_source_ids: set[str] = set()
    redacted_element_keys: set[tuple[str, str]] = set()
    stale_source_ids: set[str] = set()
    redacted_sources = 0

    for sid, srec in src_iter:
        fn = str(srec.get("filename") or "").strip()
        while fn.startswith("./"):
            fn = fn[2:]
        if fn.startswith("data_collected/"):
            fn = fn[len("data_collected/") :]
        role = str(srec.get("role") or "calibration").strip().lower()
        src_split = str(srec.get("split") or "").strip()
        src_txt = " ".join(str(srec.get(k) or "") for k in ("title", "label", "exclusion_reason", "notes"))
        file_safe = _is_sealed_safe_source_file(fn, allow_holdout=allow_holdout)
        if not allow_holdout and (
            _HOLDOUT_PATH_RE.search(sid)
            or _HOLDOUT_PATH_RE.search(fn)
            or _HOLDOUT_TEXT_RE.search(role)
            or _HOLDOUT_TEXT_RE.search(src_txt)
            or (src_split and not _is_allowed_preholdout_split(src_split))
            or not file_safe
        ):
            redacted_source_ids.add(sid)
            redacted_sources += 1
            continue

        decl_sha = str(srec.get("source_sha256") or srec.get("sha256") or "").strip().lower()
        actual_sha = _live_digest_for(fn) if fn else None
        if decl_sha and not _SHA256_HEX_RE.fullmatch(decl_sha):
            digest_status = "invalid_digest"
        elif fn and actual_sha is None:
            digest_status = "source_missing"
        elif decl_sha and actual_sha:
            digest_status = "valid" if actual_sha == decl_sha else "stale_digest"
        else:
            digest_status = "unverified_no_digest"
        if digest_status in ("stale_digest", "source_missing", "invalid_digest"):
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
            eid = str(el.get("element_id") or "").strip()
            cleaned_el = _redact_element_for_sealed(el, file_safe=file_safe, allow_holdout=allow_holdout)
            if cleaned_el is None:
                source_had_redacted_el.add(sid)
                if eid:
                    redacted_element_keys.add((sid, eid))
                continue
            # Always reset derived_observations so caller-supplied holdout links or null cannot leak/crash
            cleaned_el["derived_observations"] = []
            safe_els.append(cleaned_el)

        source_split_by_id[sid] = src_split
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
            "split": src_split,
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
    obs_redacted_el_keys: set[tuple[str, str]] = set()
    sources_with_redacted_obs: set[str] = set()

    for idx, orec in enumerate(obs_iter):
        oid = str(orec.get("obs_id") or f"obs_{idx}").strip()
        split = str(orec.get("split") or "").strip()
        metric = str(orec.get("metric") or "").strip()
        stratum = str(orec.get("stratum") or "all").strip()
        period = str(orec.get("period") or "").strip()
        role = str(orec.get("role") or "calibration").strip().lower()
        fit_key = str(orec.get("fit_key") or (f"{split}|{metric}|{stratum}|{period}" if metric and period else "")).strip()
        raw_refs = orec.get("source_refs") if isinstance(orec.get("source_refs"), list) else []

        def _mark_obs_redacted() -> None:
            nonlocal redacted_obs
            redacted_obs += 1
            for rr in raw_refs:
                if isinstance(rr, dict):
                    rs = str(rr.get("source_id") or "").strip()
                    re_id = str(rr.get("element_id") or "").strip()
                    if rs:
                        sources_with_redacted_obs.add(rs)
                    if rs and re_id:
                        obs_redacted_el_keys.add((rs, re_id))

        if not allow_holdout:
            eff_split = split or (fit_key.split("|", 1)[0].strip() if "|" in fit_key else "")
            if not _is_allowed_preholdout_split(eff_split):
                _mark_obs_redacted()
                continue
            if _HOLDOUT_PATH_RE.search(oid) or _HOLDOUT_PATH_RE.search(fit_key) or _HOLDOUT_TEXT_RE.search(role):
                _mark_obs_redacted()
                continue

        refs_out: list[dict[str, Any]] = []
        any_stale = False
        any_unverified = False
        any_reconstructed = bool(orec.get("is_reconstructed"))
        skip_obs_due_to_sealed_source = False

        for rref in raw_refs:
            if not isinstance(rref, dict):
                continue
            rsid = str(rref.get("source_id") or "").strip()
            rel_id = str(rref.get("element_id") or "").strip()
            rfn = str(rref.get("filename") or (sources_by_id.get(rsid, {}).get("filename") if rsid else "") or "").strip()
            while rfn.startswith("./"):
                rfn = rfn[2:]
            if rfn.startswith("data_collected/"):
                rfn = rfn[len("data_collected/") :]
            ref_split = str(rref.get("split") or "").strip()
            ref_txt = " ".join(str(rref.get(k) or "") for k in ("excerpt", "notes")) + " " + json.dumps(rref.get("locator") or "", default=str)
            if not allow_holdout and (
                (rsid and rsid in redacted_source_ids)
                or (rsid and rel_id and (rsid, rel_id) in redacted_element_keys)
                or (ref_split and not _is_allowed_preholdout_split(ref_split))
                or _HOLDOUT_TEXT_RE.search(ref_txt)
                or not _is_sealed_safe_source_file(rfn, allow_holdout=False)
                or _HOLDOUT_PATH_RE.search(rfn)
            ):
                skip_obs_due_to_sealed_source = True
                break

            ref_decl_sha = str(rref.get("source_sha256") or rref.get("sha256") or sources_by_id.get(rsid, {}).get("source_sha256") or "").strip().lower()
            ref_actual_sha = _live_digest_for(rfn) if rfn else None
            if ref_decl_sha and not _SHA256_HEX_RE.fullmatch(ref_decl_sha):
                ref_status = "invalid_digest"
            elif rfn and ref_actual_sha is None:
                ref_status = "source_missing"
            elif ref_decl_sha and ref_actual_sha:
                ref_status = "valid" if ref_actual_sha == ref_decl_sha else "stale_digest"
            elif rsid in stale_source_ids:
                ref_status = "stale_digest"
            elif not ref_decl_sha:
                ref_status = "unverified_no_digest" if rref.get("locator") else "missing_locator"
            else:
                ref_status = "unverified_no_digest"

            if ref_status in ("stale_digest", "source_missing", "invalid_digest"):
                any_stale = True
            elif ref_status != "valid":
                any_unverified = True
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
                "element_id": rel_id,
                "filename": rfn,
                "source_sha256": ref_decl_sha,
                "source_url": _safe_http_url(rref.get("source_url") or (src_obj.get("source_url") if src_obj else "")),
                "locator": loc,
                "raw_value": rref.get("raw_value"),
                "excerpt": str(rref.get("excerpt") or "")[:240],
                "extraction_method": str(rref.get("extraction_method") or (src_obj.get("extraction_method") if src_obj else "unspecified")),
                "digest_status": ref_status,
                "is_reconstructed": any_reconstructed,
            })

        if skip_obs_due_to_sealed_source:
            _mark_obs_redacted()
            continue

        if any_stale:
            n_stale_obs += 1
        has_locator = any(bool(r.get("locator")) for r in refs_out)
        if any_stale:
            prov_status = "stale_digest"
        elif not refs_out or not has_locator:
            prov_status = "missing_locator"
        elif any_unverified:
            prov_status = "unverified_no_digest"
        else:
            prov_status = "verified"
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

    # Graph-level post-redaction while sealed:
    # 1. Require affirmative pre-holdout evidence for every exported source element: an explicitly allowed
    #    element split, a surviving permitted observation link, OR an explicitly allowed parent source split
    #    with zero redacted children (so unlabeled, unreferenced cells in mixed-period PDFs never leak).
    # 2. Strip histogram payloads unless the source is demonstrably pre-holdout-safe with zero redacted children.
    if not allow_holdout:
        for sid, sobj in sources_by_id.items():
            had_redacted = (sid in source_had_redacted_el) or (sid in sources_with_redacted_obs)
            src_sp = source_split_by_id.get(sid, "")
            src_split_safe = (not had_redacted) and _is_allowed_preholdout_split(src_sp)
            if sobj["elements"]:
                kept_els: list[dict[str, Any]] = []
                for el in sobj["elements"]:
                    eid = str(el.get("element_id") or "").strip()
                    has_perm_links = bool(el.get("derived_observations"))
                    if (sid, eid) in obs_redacted_el_keys and not has_perm_links:
                        continue
                    el_sp = str(el.get("split") or "").strip()
                    el_split_safe = _is_allowed_preholdout_split(el_sp)
                    if has_perm_links or el_split_safe or src_split_safe:
                        kept_els.append(el)
                sobj["elements"] = kept_els
            if sobj.get("histogram") is not None:
                preholdout_proven = (not had_redacted) and (
                    _is_allowed_preholdout_split(src_sp)
                    or bool(sobj.get("derived_observations"))
                )
                if not preholdout_proven:
                    sobj["histogram"] = None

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
