---
description: "Stage 2a/2a.5: Build mechanistic model(s), run Bayesian calibration & trial replay, generate calibration plots + interactive dashboard, and pause at Human Gate 2."
argument-hint: "[optional steering adjustments to priors, model structure, or H1/H2 hypotheses]"
---

# Stage 2a / 2a.5 — Mechanistic Model, Bayesian Calibration, Trial Replay & Visual Gate

Read `decision_contract.yaml`, `data_collected/data_forensics.md`, and `steering_log.md` first. Incorporate any new user steering instructions from `$ARGUMENTS` directly into `decision_contract.yaml` and append a timestamped entry to `steering_log.md`.

Execute **ONLY Stage 2a / 2a.5** and **STOP at Human Gate 2 — do NOT lock final policy counterfactuals or `report.md` yet.**

## Execution Steps
0. **Pre-Code Physics Memo & Adversarial Box's Loop (`model/physics_memo.md`, strongly recommended in `mode: deep`):**
   - BEFORE writing model code, draft a concise **`model/physics_memo.md`** locking the **Dynamical Signature Contract** on training data ONLY (empirical amplitude/peak-to-trough ratio, periodicity, exogenous shock dates, spatial/age dispersion, trial/waning benchmarks, and non-collapsing regime contrasts) plus 2 orthogonal structural charters (`Charter A` & `Charter B`, both retaining core required heterogeneity/stochasticity).
   - Prototype and stress-test competing formulations strictly on **unconditioned free-run training + pre-holdout rolling-origin fits** (zero holdout peeking!), diagnose any equation, variance/overdispersion, damping, or regime-contrast collapse flaws via a blunt Mechanism Autopsy (`model/mechanism_autopsy.md`), and synthesize an improved `Model v2` that clears the pre-holdout free-run acceptance gates before evaluating the final holdout split!
1. **Build Clean, Vectorized Mechanistic Code (`model/`):**
   - Implement clean, fast, vectorized Python directly (`numpy`, `scipy`, `matplotlib`) faithful to the transmission/feedback, progression, age/risk, waning, rebound, and capacity dynamics required by `decision_contract.yaml`.
   - Keep core dynamics and calibration likelihood transparent and self-auditable (when assembling `model/reproduce.py` in Stage 2b, core equations will remain directly inspectable inside `model/reproduce.py`).
   - If `mode: deep` in `decision_contract.yaml`, implement **both genuinely distinct competing hypotheses (`H1` and `H2`)**, ensuring BOTH retain core commission-required heterogeneity/stochastic mechanisms (never a stripped-down homogeneous null).
2. **Pre-Calibration Gate, Granularity-Aligned Calibration & Proper Scoring (`output/calibration.json`, `output/calibration_fit.csv`):**
   - Run `v3.lib.calib.prior_predictive_check(...)` and fast `synthetic_recovery_check(...)` BEFORE full `amis_imis`, logging results in `output/calibration.json["pre_calibration"]` so prior mismatches or scale bugs are caught in seconds.
   - Fit raw unaggregated incidence at the **finest spatial × temporal granularity** retrieved in `data_collected/` (plus secondary surveillance with detection offsets; never unnecessarily collapse subnational/sub-annual tables into national annual sums!) using overdispersed observation likelihoods and demographic/process stochasticity when counts are small or elimination is an endpoint.
   - Anchor causal intervention efficacies and well-measured biological/cost parameters to randomized trials and primary tables rather than fitting them freely to confounded observational panel correlations; avoid free retroactive period-specific transmissibility multipliers that turn off at the holdout boundary.
   - Use `v3.lib.calib` (`PriorSpec`, `amis_imis(..., max_wall_s=...)`, `identifiability_report`, `score_holdout`, `weighted_interval_score`, `ratio_persistence_baseline`).
   - **CRITICAL:** Always pass the **original pre-data `PriorSpec`** (never a MAP-centered sampling proposal) to `identifiability_report()`. Target `ess >= 250` (`>= 1000` full train, `>= 100` rolling folds in Deep Mode) and `rhat_max <= 1.05` with zero `>=80%` prior-bound wall-pinning.
   - Fit FIRST on the declared training split ONLY, then evaluate raw mechanistic out-of-sample predictions on the declared holdout split and benchmark BOTH WAPE/MAPE AND **Weighted Interval Score (`WIS` / `log_wis` / `relative_wis_vs_naive`) + lag-1 residual autocorrelation** via `score_holdout(...)` against an explicit naive persistence baseline. (If holdout is ever inspected during debugging, log every look in `model/holdout_evaluations_log.json` and never call it "untouched"!)
   - If `mode: deep`: compute fold-ESS-gated pre-holdout rolling-origin Yao-Vehtari Bayesian stacking weights using heavy-tailed Student-t **`v3.lib.ensemble.log_pred_from_intervals(..., df=5.0)`** and `bayesian_stacking_weights(..., fold_ess=..., min_fold_ess=50.0, benchmark_pass_rates=...)`, saving `ensemble_stacking` into `output/calibration.json`.
3. **Same-Engine External Benchmark & Trial Replay:**
   - Replay EVERY declared trial/real-world benchmark in `decision_contract.yaml` through the **actual simulation engine** (never algebraic shortcuts) and record modeled vs. published 95% CIs in `output/calibration.json`.
4. **Generate Two Clean Diagnostic Figures + Calibration Gate + Interactive Dashboard:**
   - Use `v3.lib.plots.apply_pub_style()` and `humanize_label()` (**zero raw `snake_case` labels!**) to generate:
     - `output/fig1_data_and_fit.png` (clean temporal + spatial + secondary-surveillance fits vs observed data)
     - `output/fig2_model_credibility.png` (rolling-origin stress test + prior→posterior contraction + plain-English benchmark forest plot)
   - Run the automated Stage-2a verification gate:
     `python3 <plugin_scripts>/run_verifier.py --workspace . --stage cal`
     Fix any hard failures (amplitude collapse, rolling-origin zero-collapse, degenerate fold ESS, wall-pinning, poor train fit, missing holdout) before presenting to the user.
   - Update `output/study_status.json` (`"current_stage": "stage2a_complete"`, `"completed": ["stage1", "stage2a"]`).
   - Run `python3 <plugin_scripts>/build_dashboard.py --workspace . --out output/interactive_dashboard.html`.

## Mandatory Human Gate 2 — Visual Inspection & Steering Card
- Surface `output/fig1_calibration_holdout.png` AND present `output/interactive_dashboard.html` (Tab 2: Calibration, Holdout & Identifiability Explorer) so the user can visually inspect fits, strata, residuals, and prior-to-posterior contraction!
- Print a compact **Stage 2a Checkpoint Card**:
  - **Progress Rail:** `[✓ Stage 1: Forensics] → [✓ Stage 2a: Calibrate] → [○ Stage 2b: Policy] → [○ Stage 3: Verify] → [○ Stage 4: Critique] → [○ Stage 5: Publish]`
  - **Fit & Validation Summary:** Train WAPE, Holdout WAPE vs. Naive Persistence, ESS, R-hat, `data_constrained` vs. `prior_dominated` parameters, Trial Replay pass rate, and (if Deep Mode) `H1` vs `H2` Student-t stacking weights.
  - **Steering Menu (Ask the user before proceeding):**
    1. **Approve physics & calibration** → run `/modeling-agentic:policy`
    2. **Refine model or priors** (e.g., fix a specific residual, adjust a biological bound, add/modify `H2`)
    3. **Inspect figures & strata interactively** in `output/interactive_dashboard.html`
