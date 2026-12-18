# `v3.lib` Scientific Exoskeleton API Reference

Import with `PYTHONPATH="<skill_dir>/scripts"`:

## 1. Primary Data Acquisition (`v3.lib.acquire`)
- `store = EvidenceStore("data_collected", exclude_title_regex=r"...")`: in-memory blinding filter + SHA-256 manifest builder.
- `store.who_gho_search(query)` / `store.who_gho_fetch(indicator, country_iso, filename=...)`
- `store.dhs_search_indicators(query)` / `store.dhs_fetch(country_code, indicator_ids, breakdown="subnational", filename=...)`
- `store.world_bank_fetch(country_iso, indicator, date_range="2010:2025", filename=...)`
- `store.epmc_search(query, open_access_only=True)` / `store.epmc_fetch_fulltext_tables(pmcid)`
- `store.fetch_html_tables(url, prefix=...)` → direct HTML `<table>` + text extractor for recent-year open public-health bulletins not yet indexed on Europe PMC (with blinding filter & manifest provenance)
- `extract_pdf_text_and_tables(pdf_path)`
- `write_bibliography(out_path, papers=[...], parameters=[...])`

## 2. Bayesian Calibration & Identifiability (`v3.lib.calib`)
- `PriorSpec(name, dist="uniform"|"normal"|"lognormal"|"beta", a=..., b=..., lo=..., hi=...)`
- `amis_imis(loglik_fn, priors, n_init=8000, n_steps=5, n_batch=2000, n_post=500, ess_target=600.0, max_wall_s=None, seed=42)` → returns posterior draws, weights, `ess`, `rhat_max`, `pareto_k`, `stopped_reason`, `wall_seconds`.
- `tempered_smc_amis(loglik_fn, priors, ...)` → probit-space adaptive tempered SMC warm-start + exact Student-t defensive AMIS for sharp or correlated posteriors.
- `waste_free_smc_mcmc(loglik_fn, priors, ...)` → multi-cloud Waste-Free Tempered SMC + strictly independent local DE-MC / shrunk Cov-RW for noisy stochastic or cliff-bounded posteriors where importance weighting stalls (exact for deterministic, fixed-CRN, or unbiased non-negative likelihood estimators; Vehtari rank-normalized split-Rhat and FFT bulk-ESS).
- `surrogate_smc_calib(loglik_fn, priors, fresh_loglik_fn=..., ...)` → Waste-Free Tempered SMC + active-refined noise-aware Matérn-5/2 GP (pessimistic constant mean + basin-scaled cliff classifier) + independent-ensemble in-RAM MCMC + simulator fidelity audit (`surrogate_audit`, `surrogate_approximation: True`; verified by the host convergence audit).
- `identifiability_report(original_priors, prior_draws, all_draws, weights, n_train_obs=...)` → **ALWAYS pass the original pre-data `PriorSpec` list!** Computes `sd_contraction`, `z_shift`, `prior_95ci`, `outside_prior_95_frac`, auto-flags `prior_posterior_tension` (`z_shift > 2.5` or `outside_prior_95_frac > 0.50`), never labels shifted parameters `prior_dominated`, and flags boundary pileup (`>=80%` near bound).
- `check_burnin_equilibrium(simulate_fn, dt_prod=..., *, dt_burnin=None, max_rel_drift_tol=0.05, ...)` → verifies end-of-burn-in stationarity at production `dt` with initial-year drivers frozen (`burnin_stationarity_max_rel_drift`, `burnin_dt_matches_prod_dt`, `dt_halving_max_rel_diff`, optional `non_stationary_justified`).
- `check_parameter_ordering(draws, constraints, weights=None)` → evaluates declarative biological/physical parameter ordering constraints (e.g. `["p_a < p_b"]`) across posterior draws and medians.
- `v3.lib.sbc.simulation_based_calibration(sim_single_fn, make_loglik_fn, priors, fit_fn=..., n_sims=100, ...)` → optional, advisory simulation-based calibration of the sampler and likelihood code (not the model): ranks prior-drawn truths within their posteriors and returns `status` (`pass` | `miscalibrated` | `inconclusive`) with per-quantity verdicts (`posterior_too_narrow`, `posterior_too_wide`, `posterior_biased_high`, `posterior_biased_low`). Takes the same simulator / likelihood-factory pair as `synthetic_recovery_check`; pass the production sampler call as `fit_fn`. Costs `n_sims` full fits, so reserve it for fast models where posterior recovery is in doubt; importance-weighted ranks carry an approximate-null caveat.
- `score_holdout(observed, modeled, ci_low, ci_high)` & `ratio_persistence_baseline(...)` → WAPE, MAPE, RMSE, 95% PI coverage vs. naive persistence.

## 3. Economic Frontier & PSA (`v3.lib.cea`)
- `efficiency_frontier(strategies, costs, effects)` → exact strict + extended dominance frontier and incremental ICERs.
- `paired_psa_summary(strategies, cost_draws, effect_draws, wtp_grid=...)` → paired CEAC, CEAF, EVPI, quadrant probabilities, and `ci_low <= point <= ci_high` summaries.
- `budget_feasible_strategies(strategies, annual_cashflow_draws, annual_cap, prob_threshold=0.95)` → chance-constrained annual (not decade-average!) budget feasibility.
- `price_threshold_1d(...)` & `optimal_strategy_grid_2d(...)` → 1D/2D break-even price surfaces accounting for competing comparators and caps.

## 4. Competing-Hypothesis Structural Ensembles (`v3.lib.ensemble`)
- `log_pred_from_intervals(observed, modeled_median, ci_low, ci_high, log_scale=False, df=5.0)` → strictly proper Student-t (`df=5.0`, outlier-robust) or Gaussian (`df=None`) predictive log-density.
- `bayesian_stacking_weights(log_pred_matrix, model_names=["H1", "H2"], fold_ess=None, min_fold_ess=50.0, min_weight_floor=0.0, benchmark_pass_rates=None)` → fold-ESS-gated Yao-Vehtari convex stacking weights, `regularized_weights`, member LPDs, stacked LPD, `effective_n_models`, `stacking_reliability`.
- `structural_variance_decomposition(member_draws, weights)` → exact Law of Total Variance (`structural_variance_share` vs `parametric_variance_share`).
- `combine_ensemble_psa(strategies, cost_draws_by_hyp, effect_draws_by_hyp, weights, wtp_grid=..., headline_wtp=...)` → ensemble frontier/CEAC/CEAF, `EVPI_structure`, `per_hypothesis_optimal`, `unanimous_structural_concordance`, and `minimax_regret_strategy`.

## 5. Publication Plotting (`v3.lib.plots`)
- `apply_pub_style()` → colorblind-safe Okabe-Ito palette, clean spines, high-DPI defaults, legible typography.
