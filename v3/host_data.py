"""Layer-1 typed period parsing and zero-leakage HostData origin slicing.

Imports only v3.schema.SchemaError plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

import calendar
import datetime as dt
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, Violation
from v3.schema import SchemaError

_DRIVER_MODES = frozenset({"frozen_at_origin", "realized_exogenous"})
_ISO_YEAR_RE = re.compile(r"^(\d{4})$")
_ISO_YM_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_ISO_YMD_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_ISO_WEEK_RE = re.compile(r"^(\d{4})-W(0[1-9]|[1-4]\d|5[0-3])$")


def parse_iso_calendar_span(text: str) -> tuple[str, tuple[dt.date, dt.date]]:
    """Parse strict zero-padded ISO-8601 period into (granularity_tag, (start_date, end_date))."""
    m = _ISO_YMD_RE.match(text)
    if m:
        d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return ("iso:D", (d, d))
    m = _ISO_YM_RE.match(text)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        last_day = calendar.monthrange(y, mo)[1]
        return ("iso:M", (dt.date(y, mo, 1), dt.date(y, mo, last_day)))
    m = _ISO_WEEK_RE.match(text)
    if m:
        y, w = int(m.group(1)), int(m.group(2))
        return ("iso:W", (dt.date.fromisocalendar(y, w, 1), dt.date.fromisocalendar(y, w, 7)))
    m = _ISO_YEAR_RE.match(text)
    if m:
        y = int(m.group(1))
        return ("iso:Y", (dt.date(y, 1, 1), dt.date(y, 12, 31)))
    raise SchemaError(f"Unparseable or non-zero-padded ISO period string: {text!r}")


def parse_period_key(val: Any) -> tuple[str, Any]:
    """Parse a period value into an exact typed comparable (kind_tag, key) pair."""
    if val is None or isinstance(val, bool) or pd.isna(val):
        raise SchemaError(f"Invalid missing/bool period value: {val!r}")
    if isinstance(val, (int, np.integer)):
        return ("int", int(val))
    if isinstance(val, (float, np.floating)):
        num = float(val)
        if not math.isfinite(num):
            raise SchemaError(f"Non-finite numeric period value: {val!r}")
        return ("float", num)
    if isinstance(val, pd.Period):
        return (f"period:{val.freqstr}", int(val.ordinal))
    if isinstance(val, (pd.Timestamp, np.datetime64, dt.datetime, dt.date)):
        ts = pd.Timestamp(val)
        tz_tag = "tz" if ts.tzinfo is not None else "naive"
        return (f"ts:{tz_tag}", int(ts.value))
    if isinstance(val, str):
        try:
            return parse_iso_calendar_span(val)
        except ValueError as exc:
            raise SchemaError(f"Invalid ISO calendar period {val!r}: {exc}") from exc
    raise SchemaError(f"Unsupported period type {type(val).__name__}: {val!r}")


def _cmp_key(kind: str, key: Any) -> Any:
    return key[1] if kind.startswith("iso:") else key


def _filter_period_df(
    df: pd.DataFrame,
    period_col: str,
    origin_kind: str,
    origin_key: Any,
    label: str,
    *,
    allow_cross_iso: bool = False,
) -> pd.DataFrame:
    if period_col not in df.columns:
        raise SchemaError(f"{label} missing period column {period_col!r}")
    origin_cmp = _cmp_key(origin_kind, origin_key)
    table_kind: str | None = None
    keep: list[bool] = []
    for raw in df[period_col].tolist():
        kind, key = parse_period_key(raw)
        if table_kind is None:
            table_kind = kind
        elif kind != table_kind:
            raise SchemaError(f"{label} mixes period granularities {table_kind!r} and {kind!r}")
        cross_iso = allow_cross_iso and origin_kind.startswith("iso:") and kind.startswith("iso:")
        if not cross_iso and kind != origin_kind:
            raise SchemaError(f"{label} period kind {kind!r} != origin kind {origin_kind!r}")
        keep.append(_cmp_key(kind, key) <= origin_cmp)
    return df.loc[keep].copy()


def _slice_single_driver(
    df: pd.DataFrame,
    period_col: str,
    origin_kind: str,
    origin_key: Any,
    driver_mode: str,
    allowed: frozenset[str] | None,
) -> pd.DataFrame:
    if driver_mode == "frozen_at_origin":
        return _filter_period_df(df, period_col, origin_kind, origin_key, "exogenous_drivers", allow_cross_iso=True)
    if allowed is None:
        return df.copy()
    if "driver" not in df.columns:
        return _filter_period_df(df, period_col, origin_kind, origin_key, "exogenous_drivers", allow_cross_iso=True)
    origin_cmp = _cmp_key(origin_kind, origin_key)
    if period_col not in df.columns:
        raise SchemaError(f"exogenous_drivers missing period column {period_col!r}")
    table_kind: str | None = None
    keep: list[bool] = []
    for raw_p, drv_name in zip(df[period_col].tolist(), df["driver"].tolist()):
        kind, key = parse_period_key(raw_p)
        if table_kind is None:
            table_kind = kind
        elif kind != table_kind:
            raise SchemaError(f"exogenous_drivers mixes period granularities {table_kind!r} and {kind!r}")
        cross_iso = origin_kind.startswith("iso:") and kind.startswith("iso:")
        if not cross_iso and kind != origin_kind:
            raise SchemaError(f"exogenous_drivers period kind {kind!r} != origin kind {origin_kind!r}")
        keep.append(str(drv_name) in allowed or _cmp_key(kind, key) <= origin_cmp)
    return df.loc[keep].copy()


@dataclass(frozen=True)
class HostData:
    """Host-owned data container enforcing zero-leakage slicing at origin."""

    observations: pd.DataFrame
    exogenous_drivers: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None
    driver_mode: Literal["frozen_at_origin", "realized_exogenous"] = "frozen_at_origin"
    allowed_realized_drivers: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.driver_mode not in _DRIVER_MODES:
            raise SchemaError(f"HostData.driver_mode {self.driver_mode!r} not in {sorted(_DRIVER_MODES)}")
        if self.allowed_realized_drivers is not None:
            if not isinstance(self.allowed_realized_drivers, frozenset) or any(
                not isinstance(x, str) or not x.strip() for x in self.allowed_realized_drivers
            ):
                raise SchemaError("HostData.allowed_realized_drivers must be a frozenset of non-empty strings")

    def slice_for_origin(self, origin: Any, period_col: str = "period") -> HostData:
        """Return a copy sliced strictly to period <= origin with exact typed ordering."""
        origin_kind, origin_key = parse_period_key(origin)
        obs = _filter_period_df(
            self.observations, period_col, origin_kind, origin_key, "observations", allow_cross_iso=False
        )
        drv: pd.DataFrame | dict[str, pd.DataFrame] | None = None
        if isinstance(self.exogenous_drivers, pd.DataFrame):
            drv = _slice_single_driver(
                self.exogenous_drivers,
                period_col,
                origin_kind,
                origin_key,
                self.driver_mode,
                self.allowed_realized_drivers,
            )
        elif isinstance(self.exogenous_drivers, Mapping):
            drv = {}
            for name, tbl in self.exogenous_drivers.items():
                allow_future = self.driver_mode == "realized_exogenous" and (
                    self.allowed_realized_drivers is None or name in self.allowed_realized_drivers
                )
                if allow_future:
                    drv[name] = tbl.copy()
                else:
                    drv[name] = _filter_period_df(
                        tbl, period_col, origin_kind, origin_key, f"exogenous_drivers[{name!r}]", allow_cross_iso=True
                    )
        return HostData(obs, drv, self.driver_mode, self.allowed_realized_drivers)


def _strict_int_values(series: pd.Series) -> list[int] | None:
    if series.isna().any() or pd.api.types.is_bool_dtype(series):
        return None
    try:
        vals = series.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(vals).all() or not np.all(np.floor(vals) == vals):
        return None
    return [int(v) for v in vals]


def _check_cartesian_grid(df, exp_scenarios, exp_seeds, n_draws, tag):
    cell_cols = ["period", "stratum"] if "stratum" in df.columns else ["period"]
    ref_cells = None
    for _, grp in df.groupby(["scenario", "seed", "draw_id"], sort=False):
        cells = frozenset(grp[cell_cols].itertuples(index=False, name=None))
        if not cells:
            return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="empty grid slice")]
        if ref_cells is None:
            ref_cells = cells
        elif cells != ref_cells:
            return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="incomplete Cartesian grid")]
    expected_rows = len(exp_scenarios) * len(exp_seeds) * n_draws * (len(ref_cells) if ref_cells else 0)
    if len(df) != expected_rows:
        msg = f"row count {len(df)} != Cartesian {expected_rows}"
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail=msg)]
    return []


def validate_grid_structure(df, exp_scenarios, exp_seeds, n_draws, tag) -> list[Violation]:
    """Validate Cartesian (scenario, seed, draw_id, period[, stratum]) completeness."""
    if df["scenario"].isna().any() or set(df["scenario"].unique()) != set(exp_scenarios):
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="unexpected scenario set")]
    seeds = _strict_int_values(df["seed"])
    if seeds is None or set(seeds) != {int(s) for s in exp_seeds}:
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="invalid/NaN or unexpected seeds")]
    draws = _strict_int_values(df["draw_id"])
    if draws is None or set(draws) != set(range(n_draws)):
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="invalid/NaN or incomplete draw_id")]
    if df["period"].isna().any() or int(df["period"].nunique()) < 1:
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="missing or empty periods")]
    has_stratum = "stratum" in df.columns
    if has_stratum and df["stratum"].isna().any():
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail="null stratum values")]
    keys = ["scenario", "seed", "draw_id", "period"] + (["stratum"] if has_stratum else [])
    if df.duplicated(subset=keys).any():
        return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail=f"duplicate rows on {keys}")]
    return _check_cartesian_grid(df, exp_scenarios, exp_seeds, n_draws, tag)


def merge_strict(left: pd.DataFrame, right: pd.DataFrame, cols, *, seed_key: str | None = "seed"):
    """Merge two probe outputs 1-to-1 on exact (draw_id, period[, stratum][, seed]) keys."""
    keys = ["draw_id", "period"] + (["stratum"] if "stratum" in left.columns and "stratum" in right.columns else [])
    if seed_key is not None:
        keys.append(seed_key)
    keep = list(dict.fromkeys(keys + list(cols)))
    try:
        merged = pd.merge(
            left[keep], right[keep], on=keys, how="outer", suffixes=("_l", "_r"), indicator=True, validate="one_to_one"
        )
    except Exception as exc:
        return None, [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, "grid_merge", detail=f"merge error: {exc}")]
    if len(merged) != len(left) or len(merged) != len(right) or not (merged["_merge"] == "both").all():
        return None, [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, "grid_merge", detail="mismatched row keys")]
    return merged, []
