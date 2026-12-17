"""Domain-agnostic interactive HTML Calibration, Model Evolution & Live Debug Dashboard.

Thin public façade re-exporting the modular implementation under `v3/_dashboard/` (with
standalone `.html`/`.css`/`.js` assets in `v3/_dashboard/assets/`). Preserves 100% API and
CLI compatibility (`python3 -m v3.calibration_dashboard`).
"""
from __future__ import annotations

from v3._contract_utils import (
    PREHOLDOUT_SPLITS as _PREHOLDOUT_SPLITS,
    is_holdout_fit_split as _is_holdout_fit_split,
)
from v3._dashboard.bundle import (
    _filter_fit_csv_for_sealed_bundle,
    _filter_generic_csv_for_sealed_bundle,
    _scrub_json_bytes_for_bundle,
    _scrub_log_for_bundle,
    _scrub_sealed_calibration_json_for_bundle,
    _scrub_sealed_sidecar_for_bundle,
    pack_run_bundle,
)
from v3._dashboard.cli import main
from v3._dashboard.common import (
    _HOLDOUT_DATA_FILE_RE,
    _HOLDOUT_DISCLOSURE_RE,
    _HOLDOUT_KEY_RE,
    _SPLIT_COL_NAMES,
    _binomial_expected_coverage_95,
    _binomial_expected_coverage_95_bounds,
    _confine_regular_file,
    _contains_holdout_disclosure,
    _is_allowed_preholdout_split,
    _is_confined_dir,
    _is_holdout_hyp_key,
    _is_post_unlock_stage_name,
    _is_sealed_forbidden_key,
    _iter_stage_logs,
    _mask_secrets,
    _read_log_tail,
    _read_log_tail_info,
    _row_ci_get,
    _safe_http_url,
    _safe_json,
    _safe_yaml,
    _sanitize_json,
    _scrub_json_tree_secrets,
    _scrub_sealed_json_tree,
    _to_float,
)
from v3._dashboard.data_extract import (
    _build_csv_plot_sample,
    _build_generic_data_audit,
    _extract_benchmarks,
    _extract_data_inventory,
    _extract_stream_accounting,
    _match_file_to_accounting,
)
from v3._dashboard.fit_extract import (
    _extract_likelihood_weights,
    _extract_models_evolution,
    _load_fit_series,
    _parse_calib_traces,
    _pooled_split_wape,
    _pooled_split_wape_info,
)
from v3._dashboard.posterior_extract import (
    _extract_model_sources,
    _extract_policy_quantities,
    _extract_posterior_diagnostics,
    _load_draws_csv_sample,
    _pure_python_collinear_pairs,
    _weighted_quantile_summary,
)
from v3._dashboard.render import (
    _load_html_template,
    _write_html,
    build_critic_diagnostic_digest,
    build_dashboard_payload,
    discover_sweep_job_dirs,
    extract_workspace_payload,
    render_calibration_dashboard,
    render_html_string,
    render_sweep_calibration_dashboard,
)
from v3._dashboard.debug_extract import (
    _extract_live_debug,
    _parse_log_tail_activity,
    _resolve_holdout_seal,
    _summarize_verify_report,
)
from v3._dashboard.rigor_extract import _extract_scientific_rigor
from v3._dashboard.server import (
    _LiveDashboardHTTPServer,
    _LiveDashboardHTTPServerV6,
    create_live_server,
    serve_live_dashboard,
)
from v3.lib.fit_contract import (
    _lookup_stream_meta,
    compute_group_aware_wape,
    load_diagnostic_timeseries,
    load_observation_provenance,
    load_stream_metadata,
    normalize_model_tag,
    parse_calendar_bounds,
    redact_stream_metadata_for_sealed,
)

_HTML_TEMPLATE = _load_html_template()

__all__ = [
    "build_critic_diagnostic_digest",
    "build_dashboard_payload",
    "create_live_server",
    "discover_sweep_job_dirs",
    "extract_workspace_payload",
    "main",
    "pack_run_bundle",
    "render_calibration_dashboard",
    "render_html_string",
    "render_sweep_calibration_dashboard",
    "serve_live_dashboard",
]

if __name__ == "__main__":
    raise SystemExit(main())
