# Deep Research Mode (`mode: deep`) — Competing Structural Hypotheses

Use Deep Research Mode when structural model uncertainty (not merely parameter uncertainty) could flip the policy decision.

1. **Pre-Code Physics Memo & Parallel Consortium Prototyping (`v3.4.0` Box's Loop):**
   - Before writing production simulation code, write `model/physics_memo.md` locking a **Dynamical Signature Contract** on training data ONLY (empirical amplitude/peak-to-trough ratios, seasonality, documented exogenous disruptions, external trial/waning benchmarks, and regime-contrast separation rules) alongside **2 orthogonal structural charters (`Charter A` and `Charter B`)**.
   - **Structural admissibility rule:** EVERY competing hypothesis / charter MUST retain core commission-required heterogeneity and stochasticity — do NOT pit a full model against a stripped-down homogeneous null that can absorb 100% weight on coarse macro counts.
   - Prototype and stress-test `Charter A` and `Charter B` strictly on **unconditioned free-run training + pre-holdout rolling-origin fits** (zero final-holdout peeking!), run an equation-level multimodal **Mechanism Autopsy** (`model/mechanism_autopsy.md`), and synthesize `Model v2` in a fresh context before proceeding to final holdout evaluation and Stage 2b!
   - Declare strictly **pre-holdout rolling-origin validation folds (`rolling_origin_folds`)** in `decision_contract.yaml` so stacking weights NEVER peek at the final holdout split.
2. **Independent Calibration & Fold-ESS-Gated Heavy-Tailed Stacking in Stage 2a:**
   - Calibrate BOTH `H1` and `H2` independently (`ess >= 1000` full train, `ess >= 100` per rolling-origin fold, `rhat_max <= 1.05`) using `amis_imis(..., max_wall_s=...)` so the entire script completes in `<= 5–8 min`; replay every external clinical/real-world benchmark through BOTH engines.
   - Compute per-observation predictive log-densities using **Student-t (`df=5.0`)** `v3.lib.ensemble.log_pred_from_intervals(..., df=5.0)`.
   - Compute fold-ESS-gated stacking weights with `v3.lib.ensemble.bayesian_stacking_weights(L, model_names=["H1", "H2"], fold_ess=..., min_fold_ess=50.0, benchmark_pass_rates=...)` so degenerate low-ESS folds never collapse weights to `1.0 / 0.0`, and save the full `ensemble_stacking` summary inside `output/calibration.json`.
   - Evaluate `H1`, `H2`, and the stacked ensemble on the final holdout split and compare side-by-side in `fig1_calibration_holdout.png`.
3. **Structural-Ensemble PSA & `EVPI_structure` in Stage 2b:**
   - Run paired PSA (`>=400` draws per hypothesis) through EVERY positive-weight / admissible hypothesis (`w_k > 0`, so both `combine_ensemble_psa(...)` and equal-weight LOP concordance have complete member draw matrices).
   - Combine using `v3.lib.ensemble.combine_ensemble_psa(...)`, storing `structural_variance_share`, `parametric_variance_share`, `evpi_structure`, `per_hypothesis_optimal`, `unanimous_structural_concordance`, and `minimax_regret_strategy` in `output/sensitivity.json["structural_ensemble"]`.
   - In the interactive HTML dashboard (`Tab 3`), users can drag the live `H1 ↔ H2` structural-weight slider to see whether structural assumptions flip the recommended strategy!
