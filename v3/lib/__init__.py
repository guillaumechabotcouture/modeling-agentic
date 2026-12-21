"""Pure-Python scientific exoskeleton for modeling-agentic v3.

Modules are optional, transparent, and domain-agnostic:
  - v3.lib.acquire: Primary-source fetchers, JATS/PDF extraction, blinding filter, SHA-256 manifest
  - v3.lib.calib:   Exact truncated PriorSpec, vectorized AMIS/IMIS, identifiability & holdout scoring
  - v3.lib.cea:     Paired-PSA frontier (strict + extended dominance), Do-No-Harm frontiers,
                    budget-cap affordability & price ceilings, 1D risk curves, 2D strategy phase maps
  - v3.lib.plots:   Colorblind-safe publication styling and layout helpers
"""
from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset({
    "acquire",
    "acquire_cache",
    "acquire_figures",
    "acquire_scholarly",
    "acquire_sources",
    "artifacts",
    "bakeoff",
    "calib",
    "calib_samplers",
    "calib_ssm",
    "cea",
    "compute",
    "contracts",
    "ensemble",
    "fit_contract",
    "plots",
    "quickstart",
    "sbc",
})
_ATTR_MAP: dict[str, tuple[str, str]] = {
    "CouplingProbeResult": ("v3.lib.artifacts", "CouplingProbeResult"),
    "InterventionContract": ("v3.lib.contracts", "InterventionContract"),
    "InterventionLeverSpec": ("v3.lib.contracts", "InterventionLeverSpec"),
    "load_intervention_contract": ("v3.lib.contracts", "load_intervention_contract"),
    "run_calibration_suite": ("v3.lib.calib", "run_calibration_suite"),
    "write_calibration_bundle": ("v3.lib.artifacts", "write_calibration_bundle"),
    "write_holdout_eval": ("v3.lib.artifacts", "write_holdout_eval"),
    "write_policy_bundle": ("v3.lib.artifacts", "write_policy_bundle"),
    "build_posterior_diagnostics": ("v3.lib.calib", "build_posterior_diagnostics"),
    "check_burnin_equilibrium": ("v3.lib.calib", "check_burnin_equilibrium"),
    "check_parameter_ordering": ("v3.lib.calib", "check_parameter_ordering"),
    "compute_posterior_draws_sha256": ("v3.lib.calib", "compute_posterior_draws_sha256"),
    "autonomous_ppc_diagnostics": ("v3.lib.bakeoff", "autonomous_ppc_diagnostics"),
    "bootstrap_particle_filter": ("v3.lib.calib_ssm", "bootstrap_particle_filter"),
    "de_mcmc_ensemble": ("v3.lib.calib_samplers", "de_mcmc_ensemble"),
    "emulator_proposal_imh": ("v3.lib.calib_samplers", "emulator_proposal_imh"),
    "make_pf_loglik_1d": ("v3.lib.calib_ssm", "make_pf_loglik_1d"),
    "make_pf_loglik_batch": ("v3.lib.calib_ssm", "make_pf_loglik_batch"),
    "pf_loglik_variance_diagnostic": ("v3.lib.calib_ssm", "pf_loglik_variance_diagnostic"),
    "prior_posterior_contraction": ("v3.lib.bakeoff", "prior_posterior_contraction"),
    "render_quickstart": ("v3.lib.quickstart", "render_quickstart"),
    "residual_diagnostics": ("v3.lib.bakeoff", "residual_diagnostics"),
    "rolling_bakeoff": ("v3.lib.bakeoff", "rolling_bakeoff"),
    "save_sampler_result_netcdf": ("v3.lib.quickstart", "save_sampler_result_netcdf"),
    "self_audit_model": ("v3.lib.quickstart", "self_audit_model"),
    "stacking_weights": ("v3.lib.bakeoff", "stacking_weights"),
    "parallel_pool": ("v3.lib.calib", "parallel_pool"),
    "pre_lock_sanity_check": ("v3.lib.calib", "pre_lock_sanity_check"),
    "propagate_stage1_priors": ("v3.lib.calib", "propagate_stage1_priors"),
    "read_holdout_seal_audit": ("v3.lib.calib", "read_holdout_seal_audit"),
    "run_smc_likelihood": ("v3.lib.calib", "run_smc_likelihood"),
    "sbc_evaluate_record": ("v3.lib.sbc", "sbc_evaluate_record"),
    "sbc_uniformity_report": ("v3.lib.sbc", "sbc_uniformity_report"),
    "scoring_rule_loglik": ("v3.lib.calib", "scoring_rule_loglik"),
    "shutdown_parallel_pool": ("v3.lib.calib", "shutdown_parallel_pool"),
    "simulation_based_calibration": ("v3.lib.sbc", "simulation_based_calibration"),
    "surrogate_smc_calib": ("v3.lib.calib_samplers", "surrogate_smc_calib"),
    "tempered_smc_amis": ("v3.lib.calib", "tempered_smc_amis"),
    "thin_replicates_balanced": ("v3.lib.calib", "thin_replicates_balanced"),
    "waste_free_smc_mcmc": ("v3.lib.calib_samplers", "waste_free_smc_mcmc"),
    "write_posterior_diagnostics": ("v3.lib.calib", "write_posterior_diagnostics"),
    "budget_cap_affordability_grid": ("v3.lib.cea", "budget_cap_affordability_grid"),
    "do_no_harm_frontier": ("v3.lib.cea", "do_no_harm_frontier"),
    "risk_gradient_policy_curve": ("v3.lib.cea", "risk_gradient_policy_curve"),
    "strategy_phase_map_2d": ("v3.lib.cea", "strategy_phase_map_2d"),
    "draw_compartment_schematic": ("v3.lib.plots", "draw_compartment_schematic"),
    "compute_group_aware_wape": ("v3.lib.fit_contract", "compute_group_aware_wape"),
    "load_diagnostic_timeseries": ("v3.lib.fit_contract", "load_diagnostic_timeseries"),
    "load_observation_provenance": ("v3.lib.fit_contract", "load_observation_provenance"),
    "write_diagnostic_timeseries": ("v3.lib.fit_contract", "write_diagnostic_timeseries"),
    "write_observation_provenance": ("v3.lib.fit_contract", "write_observation_provenance"),
    "build_digitized_figure_provenance_source": ("v3.lib.acquire_figures", "build_digitized_figure_provenance_source"),
    "detect_bar_chart_plot_bbox": ("v3.lib.acquire_figures", "detect_bar_chart_plot_bbox"),
    "digitize_bar_chart_image": ("v3.lib.acquire_figures", "digitize_bar_chart_image"),
    "fetch_jats_figure_image": ("v3.lib.acquire_figures", "fetch_jats_figure_image"),
    "figure_locator": ("v3.lib.acquire_figures", "figure_locator"),
    "parse_jats_figures": ("v3.lib.acquire_figures", "parse_jats_figures"),
    "reconcile_digitized_series_to_totals": ("v3.lib.acquire_figures", "reconcile_digitized_series_to_totals"),
    "sample_dominant_bar_colors": ("v3.lib.acquire_figures", "sample_dominant_bar_colors"),
}

__all__ = [
    "acquire",
    "acquire_figures",
    "artifacts",
    "bakeoff",
    "calib",
    "calib_ssm",
    "cea",
    "compute",
    "contracts",
    "ensemble",
    "fit_contract",
    "plots",
    "quickstart",
    "sbc",
    "CouplingProbeResult",
    "InterventionContract",
    "InterventionLeverSpec",
    "build_posterior_diagnostics",
    "check_burnin_equilibrium",
    "check_parameter_ordering",
    "compute_group_aware_wape",
    "compute_posterior_draws_sha256",
    "autonomous_ppc_diagnostics",
    "bootstrap_particle_filter",
    "de_mcmc_ensemble",
    "emulator_proposal_imh",
    "make_pf_loglik_1d",
    "make_pf_loglik_batch",
    "pf_loglik_variance_diagnostic",
    "prior_posterior_contraction",
    "render_quickstart",
    "residual_diagnostics",
    "rolling_bakeoff",
    "save_sampler_result_netcdf",
    "self_audit_model",
    "stacking_weights",
    "load_diagnostic_timeseries",
    "load_intervention_contract",
    "load_observation_provenance",
    "parallel_pool",
    "propagate_stage1_priors",
    "pre_lock_sanity_check",
    "read_holdout_seal_audit",
    "run_calibration_suite",
    "run_smc_likelihood",
    "sbc_evaluate_record",
    "sbc_uniformity_report",
    "scoring_rule_loglik",
    "shutdown_parallel_pool",
    "simulation_based_calibration",
    "surrogate_smc_calib",
    "tempered_smc_amis",
    "thin_replicates_balanced",
    "waste_free_smc_mcmc",
    "write_calibration_bundle",
    "write_diagnostic_timeseries",
    "write_holdout_eval",
    "write_observation_provenance",
    "write_policy_bundle",
    "write_posterior_diagnostics",
    "draw_compartment_schematic",
    "do_no_harm_frontier",
    "budget_cap_affordability_grid",
    "build_digitized_figure_provenance_source",
    "detect_bar_chart_plot_bbox",
    "digitize_bar_chart_image",
    "fetch_jats_figure_image",
    "figure_locator",
    "parse_jats_figures",
    "reconcile_digitized_series_to_totals",
    "risk_gradient_policy_curve",
    "sample_dominant_bar_colors",
    "strategy_phase_map_2d",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"v3.lib.{name}")
        globals()[name] = mod
        return mod
    if name in _ATTR_MAP:
        mod_name, attr_name = _ATTR_MAP[name]
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
