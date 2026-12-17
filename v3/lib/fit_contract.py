"""Calibration stream metadata, diagnostic time-series, observation provenance, and unit-safe WAPE contract (#543-#546).

Thin public façade re-exporting the modular implementation under `v3/lib/_fit/` and shared
zero-dependency contract primitives from `v3/_contract_utils.py`.
"""
from __future__ import annotations

from v3._contract_utils import (
    HOLDOUT_PATH_RE as _HOLDOUT_PATH_RE,
    HOLDOUT_TEXT_RE as _HOLDOUT_TEXT_RE,
    MISSING_STRS as _MISSING_STRS,
    MODEL_COL_CANDIDATES as _MODEL_COL_CANDIDATES,
    PREHOLDOUT_SPLITS as _PREHOLDOUT_SPLITS,
    SAFE_PREHOLDOUT_SPLITS as _SAFE_PREHOLDOUT_SPLITS,
    SHA256_HEX_RE as _SHA256_HEX_RE,
    TRAIN_ONLY_SPLITS as _TRAIN_ONLY_SPLITS,
    atomic_write_text as _atomic_write_text,
    confine_regular_file as _confine_file,
    has_symlink_component as _has_symlink_component,
    is_allowed_preholdout_split as _is_allowed_preholdout_split,
    is_holdout_fit_split as _is_holdout_fit_split,
    row_ci_get as _row_ci_get,
    safe_http_url as _safe_http_url,
    sha256_file as _sha256_file,
    to_float_opt as _to_float_opt,
)
from v3.lib._fit.calendar import parse_calendar_bounds
from v3.lib._fit.diagnostics import (
    DIAGNOSTIC_TS_COLUMNS,
    load_diagnostic_timeseries,
    write_diagnostic_timeseries,
)
from v3.lib._fit.provenance import (
    load_observation_provenance,
    write_observation_provenance,
)
from v3.lib._fit.wape import (
    _EXCLUDED_SCORING_ROLES,
    _lookup_stream_meta,
    _norm_unit_label,
    _row_has_usable_pair,
    _row_is_explicit_missing,
    classify_stream_unit_group,
    compute_group_aware_wape,
    detect_derived_summary_rows,
    is_primary_model_row,
    load_stream_metadata,
    normalize_model_tag,
    normalize_rows_for_unit_scale,
    redact_stream_metadata_for_sealed,
)

__all__ = [
    "DIAGNOSTIC_TS_COLUMNS",
    "classify_stream_unit_group",
    "compute_group_aware_wape",
    "detect_derived_summary_rows",
    "is_primary_model_row",
    "load_diagnostic_timeseries",
    "load_observation_provenance",
    "load_stream_metadata",
    "normalize_model_tag",
    "normalize_rows_for_unit_scale",
    "parse_calendar_bounds",
    "redact_stream_metadata_for_sealed",
    "write_diagnostic_timeseries",
    "write_observation_provenance",
]
