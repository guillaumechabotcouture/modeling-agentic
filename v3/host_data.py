"""Layer-1 typed period parsing and zero-leakage HostData origin slicing.

Imports only v3.schema.SchemaError plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

import calendar
import datetime as dt
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, Violation, fail_v
from v3.schema import ManifestV2, SchemaError

_DRIVER_MODES = frozenset({"frozen_at_origin", "realized_exogenous"})
_OBS_KEY_COLS = frozenset({"period", "stratum", "scenario", "draw_id", "seed"})
_ISO_YEAR_RE = re.compile(r"^(\d{4})$")
_ISO_YM_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_ISO_YMD_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_ISO_WEEK_RE = re.compile(r"^(\d{4})-W(0[1-9]|[1-4]\d|5[0-3])$")


def parse_iso_calendar_span(text: str) -> tuple[str, tuple[dt.date, dt.date]]:
    """Parse strict zero-padded ISO-8601 period into (granularity_tag, (start_date, end_date))."""
    if m := _ISO_YMD_RE.match(text):
        d = dt.date(int(m[1]), int(m[2]), int(m[3]))
        return ("iso:D", (d, d))
    if m := _ISO_YM_RE.match(text):
        y, mo = int(m[1]), int(m[2])
        return ("iso:M", (dt.date(y, mo, 1), dt.date(y, mo, calendar.monthrange(y, mo)[1])))
    if m := _ISO_WEEK_RE.match(text):
        y, w = int(m[1]), int(m[2])
        return ("iso:W", (dt.date.fromisocalendar(y, w, 1), dt.date.fromisocalendar(y, w, 7)))
    if m := _ISO_YEAR_RE.match(text):
        y = int(m[1])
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


def _cmp_key(kind, key):
    return key[1] if kind.startswith("iso:") else key


def _cal_end_val(val):
    if isinstance(val, dt.date) and not isinstance(val, dt.datetime):
        return val
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool) and 1800 <= int(val) <= 2200:
        return dt.date(int(val), 12, 31)
    return None


def period_le(
    row_pk: tuple[str, Any],
    ref_pk: tuple[str, Any],
    label: str,
    *,
    allow_cross_calendar: bool = False,
) -> bool:
    """Return True iff row_pk <= ref_pk; optionally bridge calendar-year int (1800-2200) and ISO spans."""
    r_kind, r_key = row_pk
    o_kind, o_key = ref_pk
    if r_kind == o_kind:
        return bool(_cmp_key(r_kind, r_key) <= _cmp_key(o_kind, o_key))
    if allow_cross_calendar:
        r_end, o_end = (_cal_end_val(k[1] if kd.startswith("iso:") else (k if kd == "int" else None)) for kd, k in (row_pk, ref_pk))
        if r_end is not None and o_end is not None:
            return r_end <= o_end
    raise SchemaError(f"{label} period kind {r_kind!r} != origin kind {o_kind!r}")


def cmp_le_cross_calendar(a: Any, b: Any) -> bool:
    """Compare scalar/date period keys, bridging calendar-year int (1800-2200) and datetime.date."""
    num_t = (int, float, np.integer, np.floating)
    if type(a) is type(b) or (isinstance(a, num_t) and isinstance(b, num_t)):
        return bool(a <= b)
    ae, be = _cal_end_val(a), _cal_end_val(b)
    return bool(ae <= be) if (ae is not None and be is not None) else bool(a <= b)


def iter_cross_calendar_matches(
    ck: Any,
    st_lbl: str | None,
    h_by_ps: Mapping[tuple[Any, str], Any],
    h_by_p: Mapping[Any, Sequence[tuple[str, Any]]],
) -> list[tuple[str, Any]]:
    """Resolve bidirectional date<->int-year holdout entries for stratified or unstratified scan."""
    ce = _cal_end_val(ck)
    if ck in h_by_p:
        m_keys = (ck,)
    elif ce is not None and ck is ce and ce.year in h_by_p:
        m_keys = (ce.year,)
    elif ce is not None and ck is not ce:
        m_keys = tuple(k for k in h_by_p if type(k) is dt.date and k.year == ce.year)
    else:
        return []
    if st_lbl is not None:
        return [(st_lbl, tv) for mk in m_keys if (tv := h_by_ps.get((mk, st_lbl))) is not None]
    return [pair for mk in m_keys for pair in h_by_p.get(mk, ())]


def _filter_period_df(df, period_col, origin_pk, label, *, allow_cross_iso=False, allowed_drivers=None):
    if period_col not in df.columns:
        raise SchemaError(f"{label} missing period column {period_col!r}")
    table_kind = None
    drvs = df["driver"].tolist() if allowed_drivers is not None else (None,) * len(df)
    keep = []
    for raw, drv_name in zip(df[period_col].tolist(), drvs):
        kind, key = parse_period_key(raw)
        table_kind = table_kind or kind
        if kind != table_kind:
            raise SchemaError(f"{label} mixes period granularities {table_kind!r} and {kind!r}")
        le = period_le((kind, key), origin_pk, label, allow_cross_calendar=allow_cross_iso)
        keep.append((allowed_drivers is not None and str(drv_name) in allowed_drivers) or le)
    return df.loc[keep].copy()


def _slice_single_driver(df, period_col, origin_pk, driver_mode, allowed):
    if driver_mode != "frozen_at_origin" and allowed is None:
        return df.copy()
    allow_set = allowed if (driver_mode != "frozen_at_origin" and "driver" in df.columns) else None
    return _filter_period_df(
        df, period_col, origin_pk, "exogenous_drivers", allow_cross_iso=True, allowed_drivers=allow_set,
    )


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
        origin_pk = parse_period_key(origin)
        obs = _filter_period_df(self.observations, period_col, origin_pk, "observations", allow_cross_iso=False)
        drv = None
        if isinstance(self.exogenous_drivers, pd.DataFrame):
            drv = _slice_single_driver(
                self.exogenous_drivers, period_col, origin_pk, self.driver_mode, self.allowed_realized_drivers
            )
        elif isinstance(self.exogenous_drivers, Mapping):
            drv = {}
            for name, tbl in self.exogenous_drivers.items():
                allow_future = self.driver_mode == "realized_exogenous" and (
                    self.allowed_realized_drivers is None or name in self.allowed_realized_drivers
                )
                drv[name] = tbl.copy() if allow_future else _filter_period_df(
                    tbl, period_col, origin_pk, f"exogenous_drivers[{name!r}]", allow_cross_iso=True
                )
        return HostData(obs, drv, self.driver_mode, self.allowed_realized_drivers)


def _strict_int_values(series):
    if series.isna().any() or pd.api.types.is_bool_dtype(series):
        return None
    try:
        vals = series.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(vals).all() or not np.all(np.floor(vals) == vals):
        return None
    return [int(v) for v in vals]


def _grid_fail(tag, detail):
    return [Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, tag, detail=detail)]


def _check_cartesian_grid(df, exp_scenarios, exp_seeds, n_draws, tag):
    cell_cols = ["period", "stratum"] if "stratum" in df.columns else ["period"]
    ref_cells = None
    for _, grp in df.groupby(["scenario", "seed", "draw_id"], sort=False):
        cells = frozenset(grp[cell_cols].itertuples(index=False, name=None))
        if not cells:
            return _grid_fail(tag, "empty grid slice")
        if ref_cells is None:
            ref_cells = cells
        elif cells != ref_cells:
            return _grid_fail(tag, "incomplete Cartesian grid")
    expected_rows = len(exp_scenarios) * len(exp_seeds) * n_draws * (len(ref_cells) if ref_cells else 0)
    return _grid_fail(tag, f"row count {len(df)} != Cartesian {expected_rows}") if len(df) != expected_rows else []


def validate_grid_structure(df, exp_scenarios, exp_seeds, n_draws, tag) -> list[Violation]:
    """Validate Cartesian (scenario, seed, draw_id, period[, stratum]) completeness."""
    if df["scenario"].isna().any() or set(df["scenario"].unique()) != set(exp_scenarios):
        return _grid_fail(tag, "unexpected scenario set")
    seeds = _strict_int_values(df["seed"])
    if seeds is None or set(seeds) != {int(s) for s in exp_seeds}:
        return _grid_fail(tag, "invalid/NaN or unexpected seeds")
    draws = _strict_int_values(df["draw_id"])
    if draws is None or set(draws) != set(range(n_draws)):
        return _grid_fail(tag, "invalid/NaN or incomplete draw_id")
    if df["period"].isna().any() or int(df["period"].nunique()) < 1:
        return _grid_fail(tag, "missing or empty periods")
    has_stratum = "stratum" in df.columns
    if has_stratum and df["stratum"].isna().any():
        return _grid_fail(tag, "null stratum values")
    keys = ["scenario", "seed", "draw_id", "period"] + (["stratum"] if has_stratum else [])
    if df.duplicated(subset=keys).any():
        return _grid_fail(tag, f"duplicate rows on {keys}")
    return _check_cartesian_grid(df, exp_scenarios, exp_seeds, n_draws, tag)


def merge_strict(left: pd.DataFrame, right: pd.DataFrame, cols, *, seed_key: str | None = "seed"):
    """Merge two probe outputs 1-to-1 on exact (draw_id, period[, stratum][, seed]) keys."""
    keys = (
        ["draw_id", "period"]
        + (["stratum"] if "stratum" in left.columns and "stratum" in right.columns else [])
        + ([seed_key] if seed_key is not None else [])
    )
    keep = list(dict.fromkeys(keys + list(cols)))
    try:
        merged = pd.merge(
            left[keep], right[keep], on=keys, how="outer", suffixes=("_l", "_r"), indicator=True, validate="one_to_one"
        )
    except Exception as exc:
        return None, _grid_fail("grid_merge", f"merge error: {exc}")
    if len(merged) != len(left) or len(merged) != len(right) or not (merged["_merge"] == "both").all():
        return None, _grid_fail("grid_merge", "mismatched row keys")
    return merged, []


def infer_pre_period(periods: Sequence[Any]) -> Any:
    """Infer the period immediately preceding the earliest period in `periods`."""
    ordered = sorted(set(periods), key=parse_period_key)
    first = ordered[0]
    kind, key = parse_period_key(first)
    if kind == "int":
        return int(first) - 1
    if kind == "float":
        step = float(ordered[1]) - float(first) if len(ordered) >= 2 else 1.0
        return float(first) - (step if step > 0.0 else 1.0)
    if kind == "iso:Y":
        return f"{key[0].year - 1:04d}"
    if kind == "iso:M":
        y, mo = key[0].year, key[0].month
        return f"{y - 1:04d}-12" if mo == 1 else f"{y:04d}-{mo - 1:02d}"
    if kind == "iso:D":
        return (key[0] - dt.timedelta(days=1)).isoformat()
    if kind == "iso:W":
        iso = (key[0] - dt.timedelta(days=7)).isocalendar()
        return f"{iso.year:04d}-W{iso.week:02d}"
    if kind.startswith("period:"):
        return first - 1
    return first - ((ordered[1] - first) if len(ordered) >= 2 else pd.Timedelta(days=1))


def period_span(periods: Sequence[Any]) -> int:
    """Compute inclusive period span across ordered periods (handling gapped integer/ISO-year/month series)."""
    ordered = sorted(set(periods), key=parse_period_key)
    if len(ordered) <= 1:
        return len(ordered)
    kind, k0 = parse_period_key(ordered[0])
    _, k1 = parse_period_key(ordered[-1])
    if kind == "int":
        span = int(k1) - int(k0) + 1
    elif kind == "iso:Y":
        span = (k1[0].year - k0[0].year) + 1
    elif kind == "iso:M":
        span = (k1[0].year - k0[0].year) * 12 + (k1[0].month - k0[0].month) + 1
    else:
        return len(ordered)
    return max(len(ordered), span)


def before_period(origin: Any, min_p: Any) -> bool:
    """Return True iff typed `origin` strictly precedes `min_p` under the same period granularity."""
    ok, ov = parse_period_key(origin)
    pk, pv = parse_period_key(min_p)
    return ok == pk and bool(_cmp_key(ok, ov) < _cmp_key(pk, pv))


def resolve_obs_target_cols(
    manifest: ManifestV2,
    obs_df: pd.DataFrame,
    scored_targets: Sequence[str] = (),
    *,
    prefer_observable: bool = False,
) -> list[str]:
    """Resolve scored observation columns matching host runner or training PPC semantics."""
    if scored_targets:
        return list(scored_targets)
    if prefer_observable:
        obs_data = [t.target_id for t in manifest.targets if t.kind == "observable" and t.target_id in obs_df.columns]
    else:
        obs_data = [c for c in obs_df.columns if c not in _OBS_KEY_COLS]
    return obs_data or [t.target_id for t in manifest.targets if t.target_id in obs_df.columns]


def resolve_train_ppc_window(obs_df: pd.DataFrame, origin: Any = None, horizon: int | float | None = None) -> tuple[Any, int | float]:
    """Resolve (origin, horizon) for training PPC replay matching host runner semantics."""
    obs_p = list(dict.fromkeys(obs_df["period"].tolist()))
    if origin is not None and horizon is not None and before_period(origin, min(obs_p, key=parse_period_key)):
        return origin, horizon
    return infer_pre_period(obs_p), period_span(obs_p)


def period_cmp_key(val: Any) -> tuple[str, Any]:
    """Parse period value into comparable `(kind, cmp_key)`, raising SchemaError if invalid."""
    try:
        kind, key = parse_period_key(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SchemaError(f"Invalid period: {val!r}") from exc
    return (kind, _cmp_key(kind, key))


def safe_period_cmp(val: Any) -> tuple[str, Any] | None:
    """Return comparable `(kind, cmp_key)` tuple or None for invalid/overflowing periods."""
    try:
        return period_cmp_key(val)
    except SchemaError:
        return None


def check_finite_numeric_cols(
    df: pd.DataFrame,
    cols: Sequence[str],
    split: str,
    *,
    nan_msg: str = "NaN/Inf output",
) -> list[Violation]:
    """Validate that each listed column in `df` is non-bool numeric and finite."""
    viols = []
    for col in cols:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            viols.append(fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", "non-numeric column"))
            continue
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            viols.append(fail_v(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", nan_msg))
    return viols


def pick_evenly_spaced_draws(draws: pd.DataFrame, max_n: int) -> pd.DataFrame:
    """Deterministically subsample up to `max_n` evenly spaced rows with a fresh RangeIndex."""
    reset = draws.reset_index(drop=True)
    if len(reset) <= max_n:
        return reset
    return reset.iloc[np.linspace(0, len(reset) - 1, max(1, int(max_n)), dtype=int)].reset_index(drop=True)


def check_period_column(df: pd.DataFrame, pcol: str, subj: str) -> list[Violation]:
    """Validate that every period in `df[pcol]` parses cleanly under a single granularity."""
    p_kind = None
    for pv in df[pcol].tolist():
        pk = safe_period_cmp(pv)
        if pk is None or (p_kind is not None and pk[0] != p_kind):
            return _grid_fail(subj, f"invalid/mixed period {pv!r}")
        p_kind = pk[0]
    return []
