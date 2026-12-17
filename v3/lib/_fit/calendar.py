"""Calendar period & interval-bound parsing (`parse_calendar_bounds`) for fit and diagnostic series (#543)."""
from __future__ import annotations

import datetime
import re
from typing import Any

from v3._contract_utils import to_float_opt as _to_float_opt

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

