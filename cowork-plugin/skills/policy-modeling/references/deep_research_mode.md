# Deep Research Mode (`mode: deep`) — Competing Structural Hypotheses

Use Deep Research Mode when structural model uncertainty (not merely parameter uncertainty) could flip the policy decision.

1. **Declare Competing Hypotheses in Stage 1 (`decision_contract.yaml`):**
   - Define **2 genuinely distinct mechanistic architectures (`H1` and `H2`, optionally `H3`)** — e.g., exogenous forcing vs. endogenous transmission/reservoir feedback; aggregate cohort vs. risk/spatial metapopulation; contrasting waning, rebound, or behavioral-feedback physics.
   - Declare strictly **pre-holdout rolling-origin validation folds (`rolling_origin_folds`)** so stacking weights NEVER peek at the final holdout split.
2. **Independent Calibration & Heavy-Tailed Stacking in Stage 2a:**
   - Calibrate BOTH `H1` and `H2` independently (`ess >= 1000`, `rhat_max <= 1.05`) on pre-holdout folds and on the full training split; replay every external clinical/real-world benchmark through BOTH engines.
   - Compute per-observation predictive log-densities using **Student-t (`df=5.0`)** `v3.lib.ensemble.log_pred_from_intervals(..., df=5.0)` so 1–2 outlier strata cannot collapse stacking weights to `1.0 / 0.0`.
   - Compute convex stacking weights with `v3.lib.ensemble.bayesian_stacking_weights(L, model_names=["H1", "H2"])` and save the full `ensemble_stacking` summary inside `output/calibration.json`.
   - Evaluate `H1`, `H2`, and the stacked ensemble on the untouched final holdout split and compare side-by-side in `fig1_calibration_holdout.png`.
3. **Structural-Ensemble PSA & `EVPI_structure` in Stage 2b:**
   - Run paired PSA (`>=400` draws per hypothesis) through every hypothesis with `w_k >= 0.05`.
   - Combine using `v3.lib.ensemble.combine_ensemble_psa(...)`, storing `structural_variance_share`, `parametric_variance_share`, `evpi_structure`, `per_hypothesis_optimal`, `unanimous_structural_concordance`, and `minimax_regret_strategy` in `output/sensitivity.json["structural_ensemble"]`.
   - In the interactive HTML dashboard (`Tab 3`), users can drag the live `H1 ↔ H2` structural-weight slider to see whether structural assumptions flip the recommended strategy!
