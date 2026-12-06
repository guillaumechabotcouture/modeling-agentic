# `v3.lib` Scientific Exoskeleton API Reference

Import with `PYTHONPATH="<skill_dir>/scripts"`:

## 1. Primary Data Acquisition (`v3.lib.acquire`)
- `store = EvidenceStore("data_collected", exclude_title_regex=r"...")`: in-memory blinding filter + SHA-256 manifest builder.
- `store.who_gho_search(query)` / `store.who_gho_fetch(indicator, country_iso, filename=...)`
- `store.dhs_search_indicators(query)` / `store.dhs_fetch(country_code, indicator_ids, breakdown="subnational", filename=...)`
- `store.world_bank_fetch(country_iso, indicator, date_range="2010:2025", filename=...)`
- `store.epmc_search(query, open_access_only=True)` / `store.epmc_fetch_fulltext_tables(pmcid)`
- `extract_pdf_text_and_tables(pdf_path)`
- `write_bibliography(out_path, papers=[...], parameters=[...])`

## 2. Bayesian Calibration & Identifiability (`v3.lib.calib`)
- `PriorSpec(name, dist="truncnorm"|"uniform"|"lognormal"|"beta", params=(...), lo=..., hi=...)`
- `amis_imis(priors, loglik_fn, n_init=..., n_rounds=..., n_per_round=..., seed=42)` → returns posterior draws, weights, `ess`, `rhat_max`, `pareto_k`, `post_median`, `post_ci95`.
- `identifiability_report(original_priors, posterior_draws, weights=...)` → **ALWAYS pass the original pre-data `PriorSpec` list!** Classifies each parameter as `data_constrained` vs `prior_dominated` and flags boundary pileup (`>=80%` near bound).
- `score_holdout(observed, modeled, ci_low, ci_high)` & `ratio_persistence_baseline(...)` → WAPE, MAPE, RMSE, 95% PI coverage vs. naive persistence.

## 3. Economic Frontier & PSA (`v3.lib.cea`)
- `efficiency_frontier(strategies, costs, effects)` → exact strict + extended dominance frontier and incremental ICERs.
- `paired_psa_summary(strategies, cost_draws, effect_draws, wtp_grid=...)` → paired CEAC, CEAF, EVPI, quadrant probabilities, and `ci_low <= point <= ci_high` summaries.
- `budget_feasible_strategies(strategies, annual_cashflow_draws, annual_cap, prob_threshold=0.95)` → chance-constrained annual (not decade-average!) budget feasibility.
- `price_threshold_1d(...)` & `optimal_strategy_grid_2d(...)` → 1D/2D break-even price surfaces accounting for competing comparators and caps.

## 4. Competing-Hypothesis Structural Ensembles (`v3.lib.ensemble`)
- `log_pred_from_intervals(observed, modeled_median, ci_low, ci_high, log_scale=False, df=5.0)` → strictly proper Student-t (`df=5.0`, outlier-robust) or Gaussian (`df=None`) predictive log-density.
- `bayesian_stacking_weights(log_pred_matrix, model_names=["H1", "H2"])` → Yao-Vehtari convex stacking weights, member LPDs, stacked LPD, `effective_n_models`.
- `structural_variance_decomposition(member_draws, weights)` → exact Law of Total Variance (`structural_variance_share` vs `parametric_variance_share`).
- `combine_ensemble_psa(strategies, cost_draws_by_hyp, effect_draws_by_hyp, weights, wtp_grid=..., headline_wtp=...)` → ensemble frontier/CEAC/CEAF, `EVPI_structure`, `per_hypothesis_optimal`, `unanimous_structural_concordance`, and `minimax_regret_strategy`.

## 5. Publication Plotting (`v3.lib.plots`)
- `apply_pub_style()` → colorblind-safe Okabe-Ito palette, clean spines, high-DPI defaults, legible typography.
