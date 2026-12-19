"""Domain-agnostic prompt templates for the 5-stage v4-clean pipeline (+ Stage 2a.5 gate)."""
from __future__ import annotations


class _SafePromptTemplate(str):
    """String template with default empty strings for optional v4.2 lab slots (backward-compatible `.format()`)."""

    _OPTIONAL_DEFAULTS: dict[str, str] = {
        "lab_plan_instruction": "",
        "lab_context_section": "",
    }

    def format(self, *args: object, **kwargs: object) -> str:
        merged = dict(self._OPTIONAL_DEFAULTS)
        merged.update(kwargs)
        return super().format(*args, **merged)


STAGE1_PROMPT = """Execute **Stage 1 (Claim-Driven Data Strategy, Primary Acquisition, Python Forensics & Scope Contract)** in `{app_dir}`.

## Policy Commission
{instruction}

## Stage 1 Mandate
1. **Claims & Empirical Shopping List (BEFORE downloading):**
   - Break the commission into distinct `primary_claims` (stable snake_case IDs) and map every claim to concrete empirical pillars without placeholder assumptions: finest available subnational × temporal incidence/surveillance streams, official census/demographic denominators, subgroup/age-sex/risk anchors, randomized efficacy/waning trials (foundational + recent), local severity/hospitalization/CFR & unit costs, and metadata-only train/holdout splits (never peeking at holdout outcomes).
2. **Primary Data Acquisition (`data_collected/`):**
   - Strictly obey EVERY blinding/exclusion rule (never query, fetch, save, cite, or mention excluded studies).
   - Use cache-backed `v3.lib.acquire` (`EvidenceStore("data_collected", exclude_title_regex=..., exclude_ids=...)`):
     - **Direct & Portal APIs:** `fetch_url(..., wayback_fallback=True)`, `who_gho_search`/`who_gho_fetch`, paginated `dhs_search_indicators`/`dhs_fetch`, `world_bank_fetch`, `hdx_search`, `zenodo_search`, and `ingest_local_data` for staged local files.
     - **Vetted Connectors (`v3.lib.acquire_sources`):** `eurostat_fetch`, `ecdc_atlas_fetch`, `cdc_atlasplus_fetch`, `un_wpp_fetch`, `who_wuenic_fetch`, `iarc_globocan_fetch`, `who_iris_search` (WHO IRIS regional bulletins, weekly epidemiological records & advisory/monitoring PDFs), and `discover_document_links` (harvest PDF/CSV/XLSX and figure-image links from institutional report pages; catalog via `list_vetted_sources()`).
     - **Programmatic Grey Literature & Figure Extraction:** Look beyond coarse macro APIs or journal `<table-wrap>` blocks whenever richer primary evidence exists — e.g., institutional situation reports, ministry/EOC bulletins, technical advisory & independent monitoring board PDFs (`who_iris_search`, `discover_document_links`, `WebSearch` + `extract_pdf_text_and_tables`), figure-embedded sub-annual/subnational curves (`v3.lib.acquire_figures`: `epmc_fetch_fulltext_tables`/`fetch_oa_fulltext` now return `"figures"` metadata automatically; use `parse_jats_figures`, `store.fetch_jats_figure_image`, `detect_bar_chart_plot_bbox`, `sample_dominant_bar_colors`, `digitize_bar_chart_image(..., save_overlay_path=...)`, `reconcile_digitized_series_to_totals`, and `build_digitized_figure_provenance_source` to extract train-window monthly/weekly histograms verified against published coarse tables without touching holdout periods), serosurveys, environmental/wastewater series, age/dose distributions, or any other domain-specific primary dataset that strengthens identifiability.
     - **Scholarly & Extraction:** `scholarly_search`, `openalex_search`, `unpaywall_lookup`, `fetch_oa_fulltext`, `epmc_search(open_access_only=True)` + `epmc_fetch_fulltext_tables`, `fetch_html_tables`, `fetch_js_rendered`, and `extract_pdf_text_and_tables` (`pdfplumber` tables + scanned-page OCR detection). Never save raw multi-hit literature search dumps inside `data_collected/`. Parallelize independent fetches (`ThreadPoolExecutor`).
   - **CSV-First Holdout Hygiene & Source Locators:** Extract clean UTF-8 CSVs (explicit `year`/`period`/`date` column) for any temporal archive spanning train + holdout, list raw non-CSV archives in `holdout_seal.withhold_files`, record every saved file in `data_collected/manifest.json` (`filename`, `source`, `source_url`, `url`, `sha256`, `description`), and retain table/cell or figure/panel/bin locators (e.g., `v3.lib.acquire_scholarly.table_cell_locator(...)`) so downstream calibration observations can link back to exact upstream source cells.
3. **Interactive Python Forensics (`data_collected/data_forensics.md`):**
   - Inspect downloaded tables strictly on schemas, denominators, and pre-holdout periods (`store.preview_csv(filename, cutoff_year=...)`).
   - Audit overlapping streams, denominators, stock-flow identities (`dStock/dt = In - Out`), reporting lags, FX/PPP dispersion (`>100x` outliers), abrupt exogenous regime/disruption breaks (lockdown/suspension/reporting shifts — mask or model explicitly rather than pooling into stationary baselines), trial ranges, and finest spatial × temporal granularity. Explicitly tag **target-geography vs. borrowed external-geography** sources, flag **pre-fitting cross-stream inconsistencies** (e.g., administrative coverage vs. serology/surveys, conflicting registries, or borrowed parameters clashing with local epidemiology), and include a **Claim-to-Data Sufficiency Table**.
4. **Scope Contract (`decision_contract.yaml`):**
   - Lock `question`, `comparators` (symmetric clinical backbone, historical intervention status, expected effect direction), `required_deliverables` (every primary + secondary ask, forks, surveillance confirmation windows, perspectives, horizons), `primary_datasets`, `train_holdout_split`, `holdout_design` (explicitly choose `mode: "status_quo_extrapolation"` or, when major observed programmatic shifts occur during the holdout window, `mode: "program_conditioned"` listing `exogenous_programmatic_inputs` and independent `independent_burden_targets` — keeping ALL holdout-period files physically sealed until Stage 2b unlock), `holdout_seal` (`mode: "tabular_filter"` with `rules: [{{glob, column, op, value}}]` where matching rows are **removed/held out** and `op` is a quoted YAML string in `">="`, `">"`, `"=="`, `"!="`, `"<="`, `"<"`, `"in"`, `"not_in"` — e.g. `op: "not_in"` takes the **training** values to keep, `withhold_files`, exact-path `exempt_files` ONLY for exogenous demographic CSVs; or `mode: "literature_only"`), `heldout_benchmarks`, optional `parameter_ordering_constraints` (e.g. `["p_a < p_b"]`) / `contracted_sweeps`, `perspectives`, `horizons`, `budget_caps`, and `blinding_rules` (general rule only).
   - Add `primary_claims`, `claim_evidence` (`source`, `population`, `denominator`, `estimand`, `validation`, `claim_type` in `empirical_forensic|calibration_fit|directional_policy|quantitative_policy`, manifest-verified `data_files`, `bib_refs`, `assumptions`), and 1–4 `pivotal_targets` (`target_id`, `claims`, `stream`, `observed_anchor`, `units`, tolerance, `identifiable_from_data`, `why_pivotal`).
5. **Stop after Stage 1** once `manifest.json`, `data_forensics.md`, and `decision_contract.yaml` are on disk.
"""

STAGE125_DATA_CRITIC_PROMPT = """You are an independent, cross-family **Pre-Seal Data Sufficiency & Framing Auditor (Stage 1.25)**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

## Automated Intake & Dry-Run Holdout Seal
```json
{intake_json}
```

## Anti-Leakage Guardrail & Audit Mandate
Inspect ONLY `decision_contract.yaml`, `data_collected/manifest.json`, `data_collected/data_forensics.md`, and CSV headers/row counts (NEVER holdout outcomes). Classify each gap as **`BLOCKING`** (triggers a pre-seal top-up pass — reserve strictly for missing mandatory deliverable/pivotal data, broken holdout seal, wrong estimand/denominator, or placeholder data; report ALL genuine `BLOCKING` items, prioritized highest-impact first, without stopping at a fixed quota) vs. **`ADVISORY`** (nice-to-have secondary enrichment — does NOT trigger top-up; return `"verdict": "PASS"` when ONLY `ADVISORY` items exist):
1. Fetchable primary data (local unit costs, severity/hospitalization/CFR registries, sub-annual/subnational streams, environmental/serological/age-or-dose distributions, or programmatic grey-literature bulletins / advisory & monitoring board PDFs / figure-embedded monthly or weekly epi curves) left as placeholders or omitted in favor of coarse summary tables — in particular, whenever the primary incidence stream is coarser than monthly (e.g., half-yearly or annual) while downloaded reports/XMLs contain pre-holdout monthly/weekly `<fig>` epi-curves (extractable via `v3.lib.acquire_figures` and cross-checked against published coarse tables), flag it as `BLOCKING`.
2. Missing `claim_evidence` (`claim_type`, manifest-verified `data_files`, `bib_refs`), missing `pivotal_targets`, or unreconciled denominator/estimand mismatches.
3. Dry-run `holdout_seal` defects (`unsealed`, `partially_sealed`, `residual_leak_warnings`, non-CSV targets not extracted, or outcome files mislisted in `exempt_files`), weak holdout splits that trivial interpolation or carry-forward could pass without testing the policy mechanism (e.g., interleaved/alternating bins — require a contiguous temporal tail, leave-one-study/site-out, or post-intervention holdout instead), or unacknowledged holdout-period programmatic shifts that should declare `holdout_design.mode: "program_conditioned"` (keeping all holdout files physically sealed until Stage 2b unlock).
4. Raw search dumps in `data_collected/`, omitted finer granularity, or missing comparators/deliverables.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence verdict>",
  "critical_issues": [{{"id": "DATA-01", "category": "missing_empirical_data | pivotal_framing | holdout_seal | denominator_or_blinding", "severity": "BLOCKING | ADVISORY", "claim": "<gap>", "evidence": "<exact key/file>", "fix": "<concrete fetch/repair>"}}]
}}
```
"""

STAGE125_TOPUP_PROMPT = """Stage-1.25 flagged pre-seal data, framing, or holdout-seal gaps while web fetch is still open:
```json
{gate_json}
```
Execute ONE focused top-up pass:
1. Fetch ONLY the flagged empirical tables/reports via cache-backed `v3.lib.acquire` (`EvidenceStore`: `fetch_url(..., wayback_fallback=True)`, paginated `dhs_fetch`, `scholarly_search`/`openalex_search`/`unpaywall_lookup`/`fetch_oa_fulltext`, `fetch_jats_figure_image`, `extract_pdf_text_and_tables` with `pdfplumber` + scanned-page OCR detection, `fetch_js_rendered`, `ingest_local_data`), `v3.lib.acquire_figures` (`parse_jats_figures`, `detect_bar_chart_plot_bbox`, `sample_dominant_bar_colors`, `digitize_bar_chart_image`, `reconcile_digitized_series_to_totals`, `build_digitized_figure_provenance_source`), and `v3.lib.acquire_sources` (`eurostat_fetch`, `ecdc_atlas_fetch`, `cdc_atlasplus_fetch`, `un_wpp_fetch`, `who_wuenic_fetch`, `iarc_globocan_fetch`, `who_iris_search`, `discover_document_links`, `list_vetted_sources`), honoring all blinding rules with zero raw search dumps in `data_collected/`.
2. Fix any dry-run `holdout_seal` errors (extract clean UTF-8 CSVs, remember matching rows are **removed/held out** so `op: "not_in"` takes the **training** values, quote YAML rule `op` strings in `">="`, `">"`, `"=="`, `"!="`, `"<="`, `"<"`, `"in"`, `"not_in"`, list raw archives in `withhold_files`, restrict `exempt_files` to exogenous demographic CSVs).
3. Repair `decision_contract.yaml` (`claim_evidence`, `pivotal_targets`), update `data_collected/manifest.json` SHA-256 hashes, append provenance to `data_collected/data_forensics.md`, and stop before Stage 2a.
"""

STAGE2A_PROMPT = """Execute **Stage 2a (Mechanistic Model, 2-Stage Calibration, Pre-Lock Audits & Diagnostic Figures)** using Stage-1 forensics and `decision_contract.yaml`. Stop after Stage 2a — do NOT build final policy arms or `report.md` yet (when pre-holdout sealing is active, holdout rows stay stripped until Stage 2b unlock).

## Stage 2a Requirements
1. **Clean, Single-Callable Vectorized Engine (`model/`):**
   - Implement the mechanistic engine in self-contained Python (`numpy`/`scipy`/`pandas`/`matplotlib`, plus optional `@numba.njit` for hot stepping loops; guard CPU-count calls for cross-OS portability via `len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)`). Never import from external temporary/prototype directories.
   - Calibration, rolling-origin CV, external trial replays, holdout evaluation, and Stage 2b policy scenarios MUST call the **same** `simulate(...)` engine (no disconnected statistical forecaster, no post-simulation curve rescaling, no pinning status-quo incidence while swapping cohorts, and no anchoring no-intervention `S0` to already-treated surveillance when historical intervention existed). Implement **every primary policy lever knob** declared in `decision_contract.yaml` directly inside the Stage-2a engine *before* holdout unlock — never defer an epidemiological mechanism to a Stage-2b post-freeze bolt-on/operator split, and route stock-modifying/prophylactic enrollees into a dedicated protected compartment rather than multiplying a pooled pre-existing stock's exit hazard globally. Expose ONE canonical `v3_coupling_probe(data_dir)` in frozen `model/engine.py` (loading any frozen sibling `.json`/`.yaml` parameter payload fail-closed with `FileNotFoundError` rather than silently falling back to hardcoded constants) returning `same_engine_verified`, `historical_intervention_present`, `expected_effect_within_window`, `max_rel_diff_zero_vs_observed`, `counterfactual_direction_ok`, `status_quo_train_modeled` (dict mapping `"<metric>|<stratum>|<period>"` → modeled float matching `output/calibration_fit.csv`, NOT a list), `status_quo_scenarios` / `intervention_scenarios` (dicts mapping `"<scenario>|<metric>"` or `"<scenario>|<metric>|<perspective>"` using exact `scenario` and `metric` identifiers from `output/scenarios.csv` → float), `zero_ve_max_rel_diff` (`<= 1e-4`), and for stock-modifying/prophylactic levers `unbilled_stock_affected: false` + `zero_uptake_max_rel_diff` (`<= 1e-4`).
   - **Solver Conservation, Burn-In Equilibrium, `dt_fit == dt_prod` Parity & Finite-Population Stochastic Guardrail:** Verify strict compartment mass conservation (`dN/dt` matches births/deaths/migration exactly) and enforce **finite-population susceptible depletion** in every stochastic/branching model (preventing unbounded supercritical branching explosions!). Run a **Phase 2a-1 Fast Structural Pre-Flight (`<= 10m`)** — lean core engine (`<= 10–12` free parameters initially where feasible, vectorized/`@numba.njit` `< 10 ms/eval`), fast MAP/pilot check on full train + 1 rolling fold + conservation + exact `dt_fit == dt_prod` parity — *before* launching full multi-replicate sampling. Run `v3.lib.calib.check_step_halving_convergence(...)` (stored under `"numerical_integrity"` in `output/calibration.json`, reporting `dt_halving_max_rel_diff` plus explicit `dt_fit` and `dt_prod`) AND `v3.lib.calib.check_burnin_equilibrium(...)` (stored under `"burnin_equilibrium"`, verifying end-of-burn-in stationarity at production `dt` with initial-year drivers frozen: `burnin_stationarity_max_rel_drift <= 0.05` unless `non_stationary_justified=True` with explicit rationale, and `burnin_dt_matches_prod_dt=True`).
   - **Causal Endogenous Feedback (When Oscillations / Boom–Bust Dynamics Exist):** If `physics_memo.md` identifies endogenous human/behavioral or programmatic feedback (reactive intensification during surges, attention/effort/quality decay during low-incidence troughs), implement the feedback strictly as a function of **causal lagged modeled/observable signals** (NEVER future data) and validate rolling-origin skill across both surge and trough folds.
   - Vectorize inner loops (or JIT-compile slow `>20 ms/eval` time-stepping/particle-filter inner loops with `@numba.njit`, warming up once before parallel fork), benchmark 1 likelihood batch (`OMP_NUM_THREADS=2`), and document structurally unidentifiable parameters in `output/evsi_field_study_wishlist.md`.
2. **2-Stage Micro-to-Macro Calibration, SMC Fallback & Pre-Lock Tail Audit (`output/calibration.json`, `output/calibration_fit.csv`):**
   - **2-Stage Micro-to-Macro Calibration:** First anchor micro-level natural-history, efficacy, waning, and severity parameters to randomized trials/cohorts and propagate via `v3.lib.calib.propagate_stage1_priors(...)` into macro surveillance calibration (`n_train_obs / n_free_params >= 2` on raw incidence/flow counts at the finest available spatial × temporal granularity — never cumulative totals). Account explicitly for every primary empirical stream collected in Stage 1 (sub-annual, subnational, environmental, serology, age/dose distributions): incorporate informative pre-holdout streams into the joint likelihood rather than silently dropping them, or explicitly justify holding a stream out as an external benchmark. After fitting, explicitly diagnose **cross-stream fit tensions** in `output/calibration.json` — identifying which streams or benchmarks (distinguishing local target-geography data from borrowed external-geography priors/trials) are **most difficult to fit jointly** and whether the tension indicates missing model structure, local data-regularity/reliability defects, or geographic-transferability limits.
   - **Automatic Stochastic/SMC Likelihood & Scoring-Rule Guidance:** Whenever a periodic/oscillatory or rare-event/fade-out stochastic system exhibits deterministic amplitude collapse (`FIT_AMPLITUDE_COLLAPSE`), strong serial autocorrelation (`|lag1_r| >= 0.80`), or bootstrap particle-filter degeneracy (`MC loglik SD > 1`), calibrate **directly on the stochastic engine** — using `v3.lib.calib.scoring_rule_loglik(...)` (Common-Random-Numbers Fair-Ensemble CRPS / Energy Score / shrinkage BSL inside `tempered_smc_amis(...)`) or guided/crash-tempered `v3.lib.calib.run_smc_likelihood(..., proposal_fn=..., adaptive_temper_ess_frac=..., rejuvenate_fn=..., return_final_particles=True)` — rather than falling back to a deterministic skeleton or widening observation noise! For stochastic rolling-origin evaluation, condition latent state `X(origin)` strictly on prefix observations `<= origin` (e.g., `return_final_particles=True` or origin-year importance weights) and continue strictly open-loop free-run for `t > origin`.
   - **Pre-Calibration, High-D Sampler Selection, Tension & Ordering Checks (`v3.lib.calib`):** Run `prior_predictive_check(...)` and `synthetic_recovery_check(...)` (`"pre_calibration"`, which now auto-falls back to `de_mcmc_ensemble` for `d >= 16` or importance-ESS collapse). Choose the native sampler matching dimension and runtime — **never hand-roll ad-hoc DE-MCMC or burn hours watching global importance weighting collapse above 12D**:
     - **`d < 12` smooth fast posteriors:** `amis_imis(...)` or `tempered_smc_amis(...)` (`ess >= 250`, `rhat_max <= 1.05`, hard ceiling `1.20`).
     - **`d >= 12` or sharp/correlated 12–35D ODE/SDE posteriors:** call **`v3.lib.calib.de_mcmc_ensemble(..., n_replicates=2)`** directly (independent-replicate DE-MC + exact-Jacobian Snooker DE-MCz, warm-startable via `init_centers`, exact non-flattened walker + independent-replicate split-R-hat, dependence-aware bulk/tail ESS, balanced chronological `posterior_replicate_ids`/`posterior_chain_ids`, and automatic `diagnostics_out_path` sidecar).
     - **Noisy stochastic cliffs or slow `> 100 ms/eval` simulators:** `waste_free_smc_mcmc(...)` (multi-cloud Waste-Free SMC + local DE-MC/Cov-RW; exact for deterministic, fixed-CRN, or unbiased non-negative likelihood estimators) or `surrogate_smc_calib(..., fresh_loglik_fn=...)` (active-refined Matérn-5/2 GP + cliff classifier + simulator verification audit — always pass an independent `fresh_loglik_fn` for stochastic models and persist `surrogate_approximation` & `surrogate_audit` in `output/calibration.json`).
     Pass the original pre-data `PriorSpec` to `identifiability_report(...)` (`"identifiability"`), which computes `z_shift` and `outside_prior_95_frac`, auto-flags `PRIOR_POSTERIOR_TENSION` (`z_shift > 2.5` or `outside_prior_95_frac > 0.50`), and never labels shifted parameters `prior_dominated`. Verify any declared biological/physical parameter orderings via `v3.lib.calib.check_parameter_ordering(...)` (`"parameter_ordering"` in `output/calibration.json`) and confirm every contracted uncertain/swept parameter retains non-zero posterior variance (never silently frozen to a scalar constant). When using `de_mcmc_ensemble(...)`, `waste_free_smc_mcmc(...)`, or `surrogate_smc_calib(...)`, use it **directly as the posterior sampler on BOTH the full training fit and every rolling-origin fold** — do not wrap global importance-weighting AMIS on top of high-dimensional MCMC draws or downgrade rolling folds to ad-hoc RW-MH that collapses fold ESS/stacking weights. Pass `diagnostics_out_path="output/posterior_diagnostics.json"` (with `diagnostics_label="H1"`/`"H2"`) on full-train fits ONLY (omit it on rolling-origin folds so folds never overwrite full-train diagnostics) to persist compact per-parameter R-hat/ESS/tail-ESS/MCSE, chain-agreement, collinear-pair, and thinned-draw diagnostics. Avoid unidentifiable late-window shock multipliers that cannot be estimated before their onset in earlier rolling-origin folds.
   - **Pre-Lock Tail-Explosion & Free-Run Audits:** Run `v3.lib.calib.pre_lock_sanity_check(...)` and verify posterior predictive trajectories pass **tail-explosion audit (`mean / median <= 5x`)**, no prior-wall pileup (`>= 80%`), and unconditioned free-run wave tracking (`train WAPE <= 0.45`, `rolling WAPE <= 0.75` or clearly beating naive persistence on high-volatility regimes, `< 40%` zero-collapse, beating naive persistence on WAPE and `weighted_interval_score`). Whenever `holdout_design.mode == "program_conditioned"` or strong observed exogenous policy, programmatic, or regime-forcing covariates drive the historical series, rolling-origin CV may condition forward projections on **observed exogenous non-outcome covariates** (NEVER future outcomes!), keep unconditioned `split="rolling_origin"` rows separate from covariate-conditioned rolling skill (record both distinctly in `output/calibration.json` rather than pooling mixed conditioned/unconditioned rows into one `rolling_origin` average), and treat persistence-beating across sharp unforecastable exogenous regime breaks as a diagnostic caveat rather than a mandatory self-block when free-run trajectories, convergence, and all pivotal targets pass. Whenever one-step filtering is used, compute `v3.lib.calib.free_run_vs_filtered_audit(...)` (`"free_run_validation"`) and plot the unconditioned free-run curve. Let the host three-tier claim gate scope evidence-limited sub-claims rather than self-blocking the whole study on a single secondary channel: reserve `stage2a_status.ready_for_policy_runs = false` strictly for broken convergence, core physics/conservation/tail failures, or missed pivotal targets — report secondary-channel tensions (e.g., unmodeled surveillance site shifts) as explicit caveats rather than inventing extra hard self-blocks. Keep final holdout untouched (`holdout_looks = 0` while sealed; log only distinct development looks in `model/holdout_evaluations_log.json`).
   - Write `train` and `rolling_origin` rows (plus `holdout` only if unsealed) to `output/calibration_fit.csv` (`period,stratum,metric,split,observed,modeled,ci_low,ci_high`; optional `units,date_start,date_end,ci50_low,ci50_high,pit,obs_id` columns enrich scoring & diagnostics; when emitting per-hypothesis companion CSVs like `output/calibration_fit_by_hypothesis.csv`, include an explicit `model` column such as `H1`/`H2` so member trajectories & CIs join unambiguously to the ensemble). Declare per-stream `units`, `source_cadence`, `exported_resolution`, `entered_objective`, and `scoring_role` (`fitted_target` vs `derived_summary` for any overlapping coarser roll-up) in `calibration.json["stream_metadata"]` or `output/stream_metadata.json` so mixed-unit streams and overlapping summaries never distort pooled WAPE. Whenever native data are finer/irregular or contain missing periods distinct from reported zeros, also write `output/calibration_diagnostics_timeseries.csv` via `v3.lib.fit_contract.write_diagnostic_timeseries(...)` (marking `entered_objective=false` for diagnostic-only curves and `is_missing=true` for unreported gaps) and `output/observation_provenance.json` via `v3.lib.fit_contract.write_observation_provenance(...)` linking each plotted observation to its `data_collected/` SHA-256 digest, cell/figure locator, and transformation (`direct`, `sum`, etc.). Persist any portable frozen posterior draw table (`output/posterior_draws*.npz`/`.csv`) and optional frozen pre-unlock holdout predictions (`output/pre_unlock_holdout_predictions.csv`) **now in Stage 2a before unlock** so Stage 2b never has to create new posterior files post-unlock (when thinning multi-replicate posteriors, use `v3.lib.calib.thin_replicates_balanced(draws, replicate_ids, n_target)` so every active replicate retains equal counts, preserve `replicate_id` in the frozen `.npz`/`.csv`, and record `replicate_counts` and `posterior_draws_sha256: v3.lib.calib.compute_posterior_draws_sha256("output")` in `output/calibration.json` — keeping active ESS targets `>= 500` in deep mode, storing scratch intermediates in `/tmp` rather than `output/_work/`, and never archiving superseded fits inside active `calibration.json` blocks), and emit a lightweight pre-holdout `model/reproduce.py` regenerating `calibration_fit.csv` and `pivotal_target_checks.json` offline so blocked runs stay reproducible.
3. **Same-Engine Benchmark Replay & Pivotal Targets (`output/pivotal_target_checks.json`):**
   - Replay EVERY declared trial/empirical benchmark through the simulation engine (separating anchored vs held-out checks) and compute every `decision_contract.yaml::pivotal_targets` entry in `output/pivotal_target_checks.json` (`target_id`, `observed_anchor`, `modeled_point`, `ci_low`, `ci_high`, `units`, `fit_row_ref`).
4. **Diagnostic Figures (`v3.lib.plots.apply_pub_style()`, `humanize_label()`, ZERO `snake_case` slugs):**
   - `output/fig1_data_and_fit.png` (empirical vs unconditioned free-run fit + 95% PI + holdout shading) and `output/fig2_model_credibility.png` (rolling-origin stress test + variance contraction + external benchmark forest plot).
   - **Headless Rule:** Run calibration synchronously in the foreground (never `run_in_background` or `&`) and verify `output/calibration.json` is freshly written before concluding. Never run broad `pkill python` / `pkill -x python3` / `killall python3` (terminate only explicit child PIDs you launched).
"""

STAGE2A_REPAIR_PROMPT = """Stage-2a verification/critics flagged pre-policy model, benchmark, calibration, or amplitude-collapse defects:
```json
{verify_json}
```
Fix the underlying mechanistic equations, finite-population susceptible depletion, solver conservation, tail stability (`mean/median <= 5x`), or likelihood/sampler in `model/` (when stochastic outbreaks or fade-out hit `FIT_AMPLITUDE_COLLAPSE` or bootstrap PF degeneracy, fit directly on the stochastic engine via `v3.lib.calib.scoring_rule_loglik(...)` or guided/tempered `v3.lib.calib.run_smc_likelihood(...)` rather than widening noise or falling back to a deterministic skeleton; if `d >= 12` or sharp/correlated posteriors cause importance-sampling `CONV_ESS` / `CONV_PARETO_K` collapse, switch directly to `v3.lib.calib.de_mcmc_ensemble(..., n_replicates=2)` — or `waste_free_smc_mcmc(...)` / `surrogate_smc_calib(..., fresh_loglik_fn=...)` for noisy stochastic cliffs or slow simulators — on BOTH the full fit and rolling-origin folds instead of hand-rolling MCMC, wrapping global AMIS over MCMC, or downgrading folds to ad-hoc RW-MH). Before editing equations, inspect `calibration_residual_brief` (alongside `output/posterior_diagnostics.json` and `calibration.json["identifiability"]`) for prior-wall crowding, strongly collinear parameter pairs (`|r| >= 0.70`), hardest streams, hypothesis-level pivotal-target differences, and `prior_repair_rounds` so each pass targets the remaining open residuals without repeating rolled-back edits or regressing already-passing targets. Keep disciplined (<= 2 edit→run cycles), overwrite `output/calibration.json`, `output/calibration_fit.csv`, and regenerate `output/fig1_data_and_fit.png` & `output/fig2_model_credibility.png`.
**Headless Rule:** Run calibration synchronously in the foreground (never `run_in_background` or `&`) and verify `output/calibration.json` is updated. Never run broad `pkill python` / `pkill -x python3` / `killall python3`.
"""

STAGE2A5_PIVOTAL_BACKTRACK_PROMPT = """**PRE-HOLDOUT PIVOTAL FORMULATION & DATA-RECONCILIATION BACKTRACK (STAGE 2a.5)**
One or more **PIVOTAL** calibration targets or specialist findings remain OPEN while the holdout is sealed (`holdout_looks = 0`):
```json
{pivotal_json}
```
Do NOT merely re-tune the same optimizer or widen observation noise. Resolve across three levels:
1. **Observation Operator & Denominators:** Reconcile pooling rules, denominators, and observation windows against `data_collected/`.
2. **Dropped Empirical Anchors:** Bring valid pre-holdout surveys/trials in `data_collected/` directly into the joint 2-stage micro-to-macro likelihood.
3. **Engine-Skeleton Replacement / SMC vs True Non-Identifiability:** Inspect `calibration_residual_brief`, `output/posterior_diagnostics.json` (if present), `calibration.json["identifiability"]`, `prior_repair_rounds`, and hypothesis-level pivotal-target performance (check whether one hypothesis already passes the target while stacking collapsed on noisy folds, and avoid repeating rolled-back edits). You are authorized to replace a broken skeleton (e.g., adopting `v3.lib.calib.run_smc_likelihood` for `FIT_AMPLITUDE_COLLAPSE`, adding finite-population susceptible depletion, fixing non-conservative solver mass, or using `waste_free_smc_mcmc` directly on rolling-origin folds). If truly non-identifiable, document a likelihood-profile/contraction proof in `output/calibration.json` (`data_non_identifiable`).

Re-run cleanly (<= 2 cycles) and regenerate `calibration.json`, `calibration_fit.csv`, `pivotal_target_checks.json`, and `fig1`/`fig2`.
**Headless Rule:** Run synchronously in the foreground and verify `output/calibration.json` is freshly written. Never run broad `pkill python` / `pkill -x python3` / `killall python3`.
"""

CAL_VISUAL_CRITIC_PROMPT = """Independent cross-family **Multimodal Calibration & Visual Fit Auditor**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

## Automated Calibration Gate Summary
```json
{verify_json}
```

Inspect attached calibration PNG(s), `output/calibration_fit.csv`, `output/calibration.json`, `output/pivotal_target_checks.json`, and `model/`. Flag `HIGH` ONLY for concrete defects, classifying `decision_impact` (`pivotal_direction | pivotal_magnitude | non_pivotal`), `defect_scope` (`data_or_denominator | model_or_policy`; never blanket-tag pure `empirical_forensic` claims for model bugs), and `root_cause` (`fixable_formulation_or_data | data_non_identifiable`):
- Visual flat-line, amplitude collapse, filtered-vs-free-run masking, rolling-origin zero-collapse (`<=10%`) or tail explosion (`mean/median > 5x` or `>100x`), or retroactive era-switch boundary jumps.
- Noise-sponge PIs hiding bad mean trajectories, wall-pinned/implausible parameters, worst-slice stratum collapse, or illegible eye-charts / raw `snake_case` labels.

Respond ONLY with valid JSON (report ALL genuine `HIGH` defects — do NOT stop at a fixed cap; omit minor style trivia):
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence assessment>",
  "critical_issues": [{{"id": "CAL-01", "axis": "calibration_fit | visual_fit | uncertainty_uq", "severity": "HIGH", "decision_impact": "pivotal_direction | pivotal_magnitude | non_pivotal", "defect_scope": "data_or_denominator | model_or_policy", "root_cause": "fixable_formulation_or_data | data_non_identifiable", "affected_claims": ["<claim_id>"], "claim_links": {{"<claim_id>": "<1-phrase link>"}}, "claim": "<defect>", "evidence": "<exact numbers/lines>", "fix": "<concrete fix>"}}]
}}
```
"""

STAGE2A_MECH_CRITIC_PROMPT = """Independent cross-family **Pre-Policy Mechanistic & External-Benchmark Auditor (Stage 2a.5)**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

## Automated Calibration Gate Summary
```json
{verify_json}
```

Audit `model/*.py`, `model/physics_memo.md` (if present), `decision_contract.yaml`, `intervention_contract.yaml` (if present), `output/calibration.json`, and `output/calibration_fit.csv` BEFORE Stage 2b (report ALL genuine `HIGH` defects — do NOT truncate at a fixed cap):
1. **Core Mechanisms, Burn-In Equilibrium & Structural Integrity:** Missing decision-critical dynamics (transmission/herd feedback, waning/rebound, risk heterogeneity), post-simulation curve rescaling, pinned status-quo baselines, non-conservative solver mass, unverified or drifting burn-in spin-up (`burnin_equilibrium` drift `> 5%` or `dt_burnin != dt_prod` without step-halving proof), physical parameter-ordering violations, severe unexplained `PRIOR_POSTERIOR_TENSION` (`z_shift > 2.5`), or missing finite-population susceptible depletion causing supercritical stochastic explosions (`mean/median > 5x`).
2. **Same-Engine Benchmark Replay & Holdout Integrity:** Declared clinical/real-world benchmarks replayed through the actual engine within CIs; zero holdout leakage; biological parameters within empirical ranges.
3. **Likelihood Granularity & Regime Separation:** Raw incidence at finest available granularity (not cumulative totals); stochastic/SMC likelihood (`run_smc_likelihood`) when periodic epidemics suffer deterministic amplitude collapse (`FIT_AMPLITUDE_COLLAPSE`); pre-calibration checks run; declared contrasting regimes stay separated.
4. **Source-to-Estimand & Pivotal Targets:** Trace `claim_evidence` and `pivotal_targets` (`pivotal_target_checks.json`) into likelihood/benchmark paths, tagging ONLY directly impacted `affected_claims` (+ `claim_links` if `>= 2`).
5. **Pre-Freeze Intervention Lever Compartment-Lineage Check (when `intervention_contract.yaml` or `decision_contract.yaml` declares active levers):** Verify *before* holdout freeze that every declared active lever routes reached/eligible subjects through a distinct cohort or explicit transition flow inside the Stage-2a engine (NOT a pooled-stock coverage-averaged hazard modifier and NOT counting entry-prevalent cases in disease-free preventive denominators), and that any commissioned time-limited intervention returns to baseline hazard when receipt stops.
6. **`physics_memo.md`-to-Code Conformance & Contracted Sweeps:** Whenever `model/physics_memo.md` or `decision_contract.yaml` specifies compartment topology, force-of-infection splits, age/risk cutoffs, stochastic vs. deterministic likelihood/filtering, or uncertain/swept parameters, verify `model/*.py` implements them faithfully and that no contracted uncertain/swept parameter is silently frozen to a zero-variance constant.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence mechanistic verdict>",
  "critical_issues": [{{"id": "MECH-01", "axis": "model_structure | benchmark_replay | holdout_integrity", "severity": "HIGH", "decision_impact": "pivotal_direction | pivotal_magnitude | non_pivotal", "defect_scope": "data_or_denominator | model_or_policy", "root_cause": "fixable_formulation_or_data | data_non_identifiable", "affected_claims": ["<claim_id>"], "claim_links": {{"<claim_id>": "<1-phrase link>"}}, "claim": "<defect>", "evidence": "<file:line/values>", "fix": "<concrete structural fix>"}}]
}}
```
"""

STAGE2B_PROMPT = """Execute **Stage 2b (Policy Cartography, Dual Do-No-Harm Economics, Clean-Room `reproduce.py`, Figures & Working Report)** using Stage-2a calibration and `decision_contract.yaml`. Honor claim triage:
- **Insufficient fit:** quarantine numbers strictly as exploratory only (never a supported recommendation).
- **Directional / Conditional (magnitude caveated):** when mechanism and direction hold across hypotheses despite caveated absolute magnitudes, issue the clear directional/conditional policy recommendation alongside sensitivity bounds (NEVER force `"Recommended strategy: none"` when `directional_conditional` or `high_confidence` claims exist!).
- **Evidence-Limited** (`identifiable_from_data: false`): sweep the full plausible range and report whether policy rankings stay invariant or where they flip.

## Stage 2b Requirements
1. **Policy Cartography & Dual Decision-Rule Economics (`output/scenarios.csv`, `output/sensitivity.json`):**
   - **Like-for-Like, Pre-Freeze Engine, Endogenous Response Billing & Treated-vs-Billed Attribution:** Keep clinical backbones 100% symmetric across every arm; compare competing modalities at equal/cap-feasible budgets (headline recommendation MUST match the cap-feasible optimal arm); anchor distinct clinical modalities to their own trial efficacy curves in base case (equal-efficacy only for same-class products or sensitivity). Whenever the system includes reactive surge responses or low-period attention/effort decay, explicitly separate **sustained baseline commitment** from **triggered reactive outbreak response** (billing reactive surge costs whenever triggered, and stress-testing sustained portfolios against low-period attention/quality decay). Never graft post-freeze epidemiological operator splits or custom ODE integrators onto `reproduce.py`/`policy.py` outside the frozen Stage-2a engine, never silently clamp paradoxical effect ratios (`HR`/`RR`/`IRR > 1.0`) or negative health gains via `min(..., 1.0)`/`np.clip` (probability/coverage bounds in `[0, 1]` are unaffected), and disclose any sector-share/eligibility coverage caps explicitly in scenario labels and prose. Emit a `"lever_flow_audit"` dict in `output/sensitivity.json` (and/or `v3_coupling_probe()`) keyed by each exact active contract `lever_id` with fields `in_frozen_engine`, `target_population`, numeric `treated_flow` and `billed_flow` volumes (finite floats/lists, NOT prose strings), `spillover_audited`, and `spillover_derivation` (plus recommended `scenario_name`, `unit_cost`, `discount_factor`, `reported_incremental_intervention_cost`, `cost_reconciliation`, `billing_reconciliation`, `persons_per_billed_unit`, `unbilled_stock_affected`, and for screening/diagnostic levers `specificity`, `false_positive_cost_included`, and `false_positive_flow`) confirming treated population volume and `scenarios.csv` program costs reconcile with billed volume (or documenting any verified quantitative spillover/wastage/discounting reconciliation).
   - **Decision Cartography (`v3.lib.cea` — never hand-roll dominance):** Emit BOTH the standard ICER/NMB efficiency frontier (`efficiency_frontier`) AND the **Dual Do-No-Harm non-inferiority frontier** (`v3.lib.cea.do_no_harm_frontier`, explicitly flagging any cheaper arm that sacrifices population health vs status quo). Compute `paired_psa_summary` (`>= 100` unique paired posterior draws per probabilistic block — when subsampling multi-replicate frozen draws, use `v3.lib.calib.thin_replicates_balanced(...)` and record `replicate_counts` in `output/sensitivity.json` so every replicate is equally represented; vary only biological efficacy in one-way efficacy sweeps), `budget_feasible_strategies`, `price_threshold_1d`, `annual_budget_price_ceiling`, **95% budget-cap affordability grids** (`v3.lib.cea.budget_cap_affordability_grid`), **hazard/risk-gradient switch curves** (`v3.lib.cea.risk_gradient_policy_curve`), and **2D strategy phase maps** (`v3.lib.cea.strategy_phase_map_2d` / `optimal_strategy_grid_2d`).
   - **Completeness & Invariants:** Evaluate EVERY item in `required_deliverables`, all perspectives/horizons, `0%/3%/5%` discounting (lifetime discounted YLLs), full multi-period confirmation windows for elimination endpoints (never converting a single zero period into permanent zero-burden savings), and all `prior_dominated` sweeps. Record `ensemble_mode` (`v3.lib.ensemble`) and read `holdout_looks`/`seal_status` via `v3.lib.calib.read_holdout_seal_audit(app_dir)` (which returns `{"holdout_looks": None, "seal_status": "unverified"}` when `output/holdout_seal_audit.json` is absent in clean-room runs — NEVER default missing audit ledgers to `holdout_looks=1` or `seal_status="unlocked"`). Ensure `v3_coupling_probe()` `status_quo_scenarios` / `intervention_scenarios` keys use exact `"<scenario>|<metric>"` (or `"<scenario>|<metric>|<perspective>"`) identifiers matching `output/scenarios.csv`. Enforce `scenarios.csv` (`scenario,metric,perspective,point,ci_low,ci_high`): zero NaN/Inf, `ci_low <= point <= ci_high`, non-negative unsigned burden/cost rows, and `net_`/`incremental_` prefixes for signed metrics.
2. **Clean-Room Offline Reproduction & `holdout_looks = 1` Discipline (`model/reproduce.py`):**
   - Honor `DMB_DATA_DIR`, `DMB_OUT_DIR`, and (when Stage-2a outputs are byte-frozen) read-only `DMB_FROZEN_STAGE2A_DIR`, zero network calls, fixed seeds, zero unverified `.pkl`/`.npz` cache reliance. When Stage 2a is byte-frozen, load verified posterior draws from `DMB_FROZEN_STAGE2A_DIR` (do NOT import calibration samplers in post-unlock `reproduce.py`) and deterministically regenerate `scenarios.csv`, `holdout_fit.csv`, `sensitivity.json`, and `answer.json` in `<= 180s` (hard cap `300s`); in unsealed runs regenerate `calibration.json`, `calibration_fit.csv`, `scenarios.csv`, `sensitivity.json`, and `answer.json`. Keep core equations and costing inspectable in `model/reproduce.py`. **Cross-OS portability:** never call Linux-only `os.sched_getaffinity()` without a `hasattr(os, "sched_getaffinity")` fallback (prefer `os.cpu_count() or 1`), and keep `run_parallel()`/`multiprocessing` workers **spawn-safe** (pass state in `items` or lazy-init inside the worker; never rely on `fork`-inherited mutated module globals).
   - **HOLD-OUT LOOKS = 1 DISCIPLINE & BYTE-FROZEN STAGE-2a SEPARATION:** Stage-2a modules in `model/` and Stage-2a outputs (`output/calibration.json`, `output/calibration_fit.csv`, `output/calibration_diagnostics_timeseries.csv`, `output/pivotal_target_checks.json`, `output/stream_metadata.json`, `output/posterior_diagnostics.json`, `output/posterior_draws*`, and `output/pre_unlock_holdout_predictions.*`) are **BYTE-FROZEN & READ-ONLY (`0444`)** after unlock. NEVER edit or overwrite any frozen Stage-2a file, NEVER run `reproduce.py` in-place against `DMB_OUT_DIR=output/` after unlock (always test against `DMB_OUT_DIR=/tmp/repro_check`), and NEVER create new calibration/posterior/engine files in `model/` or `output/` post-unlock (put Stage-2b code in `model/score_holdout.py`, `model/policy.py`, `model/reproduce.py`, `model/figures.py`, or `model/stage2b_*.py`). Write ALL post-unlock holdout/trial-replay scoring **exclusively** to **`output/holdout_eval.json`** (JSON summary/decomposition — any descriptive keys allowed) and **`output/holdout_fit.csv`** (holdout rows in the same column schema as `calibration_fit.csv` with `split="holdout"`), and route policy diagnostics to `output/sensitivity.json` / `output/answer.json`! When `holdout_design.mode == "program_conditioned"`, feed the observed exogenous programmatic inputs unlocked at Stage 2b into the frozen Stage-2a model, score on independent burden targets, and report `programmatic_shift_error` vs. `structural_dynamics_error` separately in `output/holdout_eval.json` and `output/report.md`. Before declaring a model structure "falsified" on an external confrontation (holdout or trial replay), emit a clearly labeled zero-refit `post_hoc_achievability` diagnostic in `output/sensitivity.json` and `output/report.md` separating prior misspecification from structural falsification.
3. **Deliverables, Strict `scalar_outputs` Separation & Figures (`output/`):**
   - **Upfront Forensics Ledger in `output/report.md`:** Within the first ~6,000 chars, include a crisp `1.5–2.0 KB` **Data Forensics, Contradictions & Vintage Reconciliation Table** distilled from `data_collected/data_forensics.md`. In `output/report.md`, include a compact **Fixed + Calibrated Parameter Provenance Table** (values, primary sources, and fixed-vs-calibrated rationale), brief **Base Topology Rationale**, and an explicit mechanistic explanation (structural mismatch vs. prior misspecification vs. data discrepancy) for EVERY `PRIOR_POSTERIOR_TENSION`-flagged parameter.
   - `output/model_spec.yaml`: all commission fields + 8 typed slots (`model_type`, `population`, `compartments` list, `parameters` matching `calibration.json` medians, `fixed_parameters` provenance list/dict with values, sources, and rationale, `base_topology_rationale`, `interventions`, `time_horizon`, `outcomes` list, `calibration`), quoting ISO dates.
   - `output/bibliography.json` (`v3.lib.acquire.write_bibliography`, `>= 3` primary papers + numeric `parameters`), `output/claim_provenance.json` (covering every `primary_claims` ID with manifest/bibliography/output refs + table in `report.md`).
   - **`output/answer.json` Strict Separation:** Keep `scalar_outputs` crisp (~15–35 headline decision numbers actually cited verbatim or unit-scaled in `report.md`, `>= 90%` match!); route secondary/stratum/diagnostic numbers strictly into `auxiliary_outputs` or `output/sensitivity.json`.
   - Generate `>= 3` clean PNG figures (`v3.lib.plots.apply_pub_style()`) **including mandatory Fig. 1 model & policy schematic via `v3.lib.plots.draw_compartment_schematic(...)`** (clean rounded boxes, legible arrows, grouped policy levers, zero overlapping text), and build `output/report.md` tables programmatically (~25–55 KB).
   - **Participant-Safety & Research Ethics Gate (Proposed Empirical / Field / EVSI Studies):** Whenever `output/report.md` or any wishlist proposes a human empirical, screening, or value-of-information study, explicitly answer **"What happens to participants found positive or at elevated risk?"** (immediate standard-of-care treatment/referral; NEVER propose withholding care to observe untreated natural history).
"""

STAGE3_REPAIR_PROMPT = """Deterministic exit verifier (`v3.verifier`) reported issues:
```json
{verify_json}
```
Fix EVERY `hard_failures` item (and substantive `warnings`) in `model/` and `output/`: clean-room zero-cache `model/reproduce.py` (`<= 300s`, <= 5% match vs `scenarios.csv`, tested against `/tmp/repro_check` to preserve `holdout_looks = 1`), valid 8-slot `output/model_spec.yaml` matching `calibration.json` medians, and `>= 90%` of `answer.json["scalar_outputs"]` appearing verbatim in `output/report.md` (moving secondary breakdowns to `auxiliary_outputs`).
"""

SPEC_MATH_PROMPT = """**Specialist Auditor 1: Equations, Dynamics, Sampler & Comparator Code Auditor**. Strictly **READ-ONLY**. Do NOT read `output/report.md` — inspect ONLY `model/*.py`, `model/physics_memo.md` (if present), `decision_contract.yaml`, `intervention_contract.yaml` (if present), `output/calibration.json`, `output/scenarios.csv`, `output/sensitivity.json`, and `{ledger_path}`.

## Policy Commission
{instruction}

## Automated Verification Summary
```json
{verify_json}
```

Hunt line-by-line for ALL silent `HIGH` bugs (do NOT stop at a fixed quota — report every genuine `HIGH` defect; omit minor style trivia):
1. Time indexing, masks, compartment/lineage scope, units, strict solver conservation, **burn-in equilibrium & production `dt` consistency** (`burnin_equilibrium`), finite-population susceptible depletion (preventing supercritical stochastic explosions `mean/median > 5x`), efficacy `<= 100%`, **`physics_memo.md`-to-code conformance** (compartments, FoI splits, strata cutoffs, stochastic vs deterministic engine/likelihood), physical parameter-ordering constraints, and non-zero variance across every contracted uncertain/swept parameter.
2. Calibration/sampler correctness (proposal density, boundary bias, holdout leakage, same-engine trial replay, decoupled sub-models or `S0 = observed` inversion, `<100`-draw PSA fakes).
3. Comparator, portfolio-nesting, treated-vs-billed denominator parity, post-freeze bolt-ons (no new ODE/operator splits or sampler imports in Stage-2b drivers outside the frozen Stage-2a engine), unbilled-stock free-riders (prophylactic/stock-modifying levers modifying pooled pre-existing compartments instead of routing newly enrolled/billed individuals into a dedicated protected compartment), `cost_lines()` parity against ODE treated transitions (no double-multiplied sensitivity/coverage factors), & **Secondary-Arm, Portfolio-Nesting, Horizon-Truncation & Sensitivity-Code Parity** (parent→child inheritance & phase onset timing, consistent numerator/denominator truncation & rescaling across every arm and sensitivity branch, and exact sign/value parity with `scenarios.csv`).
4. **Silent Policy-Driver Defects (`HIGH`):** Hunt explicitly in `model/*.py` for: (a) omitted false-positive / confirmatory / overtreatment costs on any screening/diagnostic lever with `specificity < 1.0`, (b) silent `clip` / `min` / `max` clamping that suppresses paradoxical `HR > 1.0` / rate ratios or negative health-gain / net-benefit draws, and (c) hardcoded coverage or sub-sector multipliers in `model/*.py` that restrict effective population reach below the nominal coverage stated in `decision_contract.yaml` or `scenarios.csv`.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence verdict>",
  "critical_issues": [{{"id": "M-01", "severity": "HIGH", "axis": "math_sampler", "lever_id": "<lever_id_or_empty>", "claim": "<bug>", "evidence": "<file:line/formula>", "fix": "<concrete fix>"}}]
}}
```
"""

SPEC_VISUAL_CAL_PROMPT = """**Specialist Auditor 2: Multimodal Visual Figure & Calibration Forensics Auditor**. Strictly **READ-ONLY**. Do NOT read `output/report.md` — inspect ALL attached PNGs (`output/*.png`), `output/calibration_fit.csv`, `output/calibration.json`, and `{ledger_path}`.

## Policy Commission
{instruction}

## Automated Verification Summary
```json
{verify_json}
```

Audit (report ALL genuine `HIGH` calibration/holdout defects — do NOT stop at a fixed cap — plus up to 3 `MEDIUM` chart-craft fixes):
1. **Calibration & Holdout Fidelity (`HIGH`):** Flat-line/amplitude collapse, noise-sponge PIs (`>12x`), wall-pinning, opposite-sign trends, or tail explosions (`mean/median > 5x`).
2. **Chart Legibility & Fig. 1 Craft (`MEDIUM`):** Verify Fig. 1 schematic and all quantitative PNGs have zero overlapping text/legends, clipped labels, raw `snake_case` slugs, or broken math rendering.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence verdict>",
  "critical_issues": [{{"id": "V-01", "severity": "HIGH" | "MEDIUM", "axis": "calibration_visual | chart_craft", "claim": "<defect>", "evidence": "<file/numbers>", "fix": "<concrete fix>"}}]
}}
```
"""

SPEC_POLICY_PROSE_PROMPT = """**Specialist Auditor 3: Economic Decision, Budget-Cap & Code-vs-Prose Integrity Auditor**. Strictly **READ-ONLY**. Inspect `output/scenarios.csv`, `output/sensitivity.json`, `output/answer.json`, `output/model_spec.yaml`, and `output/report.md` (`model/*.py` only to verify disputed math).

## Policy Commission
{instruction}

## Automated Verification Summary
```json
{verify_json}
```

Audit (report ALL genuine `HIGH` policy/budget/code-vs-prose/ethics defects — do NOT stop at a fixed cap):
1. **Budget Caps, Dual Frontiers & Attribution (`HIGH`):** Annual caps enforced per year; symmetric clinical backbones; equal-budget comparisons; headline winner matches cap-feasible arm; both `efficiency_frontier` and `do_no_harm_frontier` accurate; horizons/perspectives/discounts complete.
2. **Code-vs-Prose, Reach-Label & Deliverable Parity (`HIGH`):** Catch contradictions across `report.md`, `model_spec.yaml`, `scenarios.csv`, `sensitivity.json`, `answer.json`, and `model/*.py` (arm eligibility/schedules, exact code-to-label reach parity — any sector-share or eligibility coverage cap such as full reach in one delivery sector combined with 50% in another must be stated explicitly in BOTH `scenarios.csv` labels/notes and headline prose rather than summarized as unqualified `"100%"` — `reproduce.py` docstring vs `report.md` holdout claims, `K=1` mislabeled as ensemble, un-winsorized FX/PPP, false `holdout_looks = 1` / sealed claims, omitted `required_deliverables`, unexplained `PRIOR_POSTERIOR_TENSION` parameters, missing fixed-parameter provenance / base-topology rationale, conflated prior misspecification vs structural falsification without a zero-refit `post_hoc_achievability` check, or confounded one-way sweeps).
3. **Participant-Safety & Research Ethics (`HIGH`):** Flag any proposed human empirical/field/EVSI study that omits what happens to participants found positive or proposes withholding standard-of-care treatment to observe untreated natural history.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence verdict>",
  "critical_issues": [{{"id": "P-01", "severity": "HIGH", "axis": "policy_budget | code_vs_prose", "claim": "<defect>", "evidence": "<contradiction>", "fix": "<concrete fix>"}}]
}}
```
"""

STAGE4_REPAIR_PROMPT = """Cross-family specialist auditors surfaced prioritized defects:
```json
{critique_json}
```
Apply **targeted, surgical edits** for every valid `HIGH` defect and `MEDIUM` chart-craft fix — **NEVER modify frozen pre-unlock calibration code or pre-unlock keys in `output/calibration.json`** (write post-unlock diagnostics/clarifications into `output/sensitivity.json`, `output/answer.json`, and `output/report.md` so `holdout_looks = 1` stays intact):
1. Fix policy, comparator symmetry, economic/budget, or plotting code in downstream `model/` modules.
2. Re-run downstream policy/figure/report generation and verify clean-room offline `model/reproduce.py` against `/tmp/repro_check` (never overwriting pre-unlock `output/calibration.json` in place).
3. Synchronize `output/model_spec.yaml`, `output/answer.json` (`scalar_outputs` vs `auxiliary_outputs`), and `output/report.md` verbatim.
"""

CRITIC_SIGNOFF_PROMPT = """Fast, **READ-ONLY Post-Repair Sign-Off Audit**.

Prior audit flagged:
```json
{prior_critique_json}
```

Post-repair `v3.verifier` summary:
```json
{verify_json}
```

Verify changed functions in `model/`, `output/model_spec.yaml`, `output/scenarios.csv`, `output/sensitivity.json`, `output/answer.json`, and `output/report.md`:
1. Prior `HIGH` fixes genuinely implemented in code (not papered over).
2. Zero new code-vs-prose or cross-file contradictions.
3. **Secondary-Arm, Portfolio-Nesting & Sensitivity-Code Parity:** Inspect every secondary arm, phased/nested portfolio, and sensitivity branch in `model/*.py` vs `output/report.md` for: parent→child inheritance & phase onset timing; **Horizon truncation & scale/reference parity** (both numerators and denominators consistently truncated/rescaled); arm-eligibility/schedule table parity; and exact headline sign parity with `scenarios.csv`.

Respond ONLY with valid JSON (report ALL remaining genuine `HIGH` defects — do NOT stop at a fixed cap; when `verdict == "PASS"`, also include `"assessments"` marking each prior finding `"resolved"` with its verified artifact path so a redundant recheck call can be skipped):
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence verdict>",
  "critical_issues": [{{"id": "SO-01", "axis": "code_vs_prose | policy_utility | model_structure | uncertainty_uq | data_forensics", "severity": "HIGH", "claim": "<defect>", "evidence": "<file:line/number>", "fix": "<fix>"}}],
  "assessments": [{{"review_id": "<prior_id>", "status": "resolved | open | evidence_limited", "artifact": "<file_path>", "evidence": "<1-line verification>"}}]
}}
```
"""

STAGE4B_SYNC_PROMPT = """Post-repair sign-off found remaining `HIGH` contradictions:
```json
{signoff_json}
```
Apply minimal exact fixes in downstream `model/` and `output/` (leaving frozen pre-unlock calibration and `output/calibration.json` untouched so `holdout_looks = 1`), test `model/reproduce.py` against `/tmp/repro_check` if code changed, and synchronize `model_spec.yaml`, `report.md`, `answer.json`, and `scenarios.csv` verbatim.
"""

STAGE5_PUBLISH_PROMPT = """Your analysis, code, figures, and `output/report.md` are **LOCKED**. Execute **Stage 5 (Read-Only Clean Journal Publication Layer)** — write ONLY `output/publication_brief.md` (and `output/governance_appendix.md` for separated audit/telemetry traces). Do NOT modify any file in `model/`, `data_collected/`, or locked analytic files in `output/`.

## Clean Journal Brief & Governance Separation (ZERO Raw Telemetry Above `# Title`!)
- **Line 1 of `output/publication_brief.md` MUST be `# <Clean Plain-English Title>`.**
- Strip ALL raw status banners (`STATUS: PASS`), JSON ledgers, sandbox logs, holdout-seal dumps, and specialist finding checklists out of `publication_brief.md` and route them cleanly into `output/governance_appendix.md` via `v3.brief_format` (`separate_governance_preamble`, `format_confidence_box`, `build_governance_appendix`, `lint_brief_and_report`).
- Write for a senior policy leader reading this brief cold (zero knowledge of your code, internal model IDs, or intermediate files): plain English only (no raw `snake_case` slugs or unformatted >=8-digit integers), self-explanatory model names, expanded acronyms, self-contained pivotal validation caveats separated cleanly from new primary-data findings, and proper commas/units/rounding everywhere.

## Structure (`output/publication_brief.md`, ~20–35 KB)
1. **Title, Decision Summary by Confidence Tier & Evidence in Context (Right Below `# Title`):**
   - Compact **Decision Summary by Confidence Tier** separating `High Confidence`, `Directional / Conditional`, `Evidence-Limited`, and `Exploratory / Withheld` (labeling high-confidence refuted hypotheses `[Refuted — High Confidence]` when `verdict_polarity=refuted`) **with an explicit `Origin & How Achieved` column** tagging every finding as **`Existing knowledge`**, **`New primary-data finding`**, **`Price / dose accounting`**, or **`Calibrated model inference`** plus a 1-phrase derivation path. Keep epistemic tiers strictly **claim-specific** (NEVER blanket-downgrade independent empirical forensics or pure price/dose accounting claims to `Exploratory / Withheld` when a separate dynamical forecast fails; withhold `**Recommended strategy:**` when all formal policy claims are `exploratory_withheld`, and **NEVER force `"Recommended strategy: none"` when `Directional / Conditional` or `High Confidence` policy claims exist** — state the directional/conditional recommendation clearly with its binding conditions!).
   - **Evidence in Context** box (~130–180 words): *What was already known*, *What this study adds* (**explicitly separating new primary-data/forensic discoveries, price/budget accounting results, and dynamical model inferences — never just reciting the model architecture**), and *Implications for policy and practice*.
2. **1. Model & Policy Schematic (`Figure 1` First) + Empirical Reality:**
   - Embed the mandatory **Fig. 1 schematic** (`v3.lib.plots.draw_compartment_schematic` PNG) showing compartments and grouped policy levers before quantitative curves, followed by the historical surveillance record and compact **Data & Forensics Summary Table**.
3. **2. Biological Grounding, Calibration Credibility & Claim Provenance:**
   - Include a crisp **"How the Insights Were Derived"** paragraph tracing which primary data streams constrained which parameters, what remained prior-dominated, and which conclusions came from direct data/arithmetic versus dynamical simulation.
   - Compact **Parameter Provenance Table** covering BOTH **fixed and calibrated** parameters (*Anchored / Fixed* / *Fitted* / *Assumed* with values, primary sources, and fixed-vs-calibrated rationale), brief **Base Topology Rationale**, explicit mechanistic explanation for any `PRIOR_POSTERIOR_TENSION` parameter, external benchmark replay (`fig2_model_credibility.png`), in-sample free-run + rolling-origin + holdout evaluation (`fig1_data_and_fit.png`, separating `programmatic_shift_error` vs. `structural_dynamics_error` when program-conditioned holdout applies and distinguishing prior misspecification from structural falsification), and **Claim Provenance & Confidence Table** (`output/claim_provenance.json`).
4. **3. Epidemiological Impact & Dual Decision-Rule Economics:**
   - Health impact before dollars, then a crisp **Executive Decision Table** (<= 7 columns) presenting **BOTH** the ICER/NMB efficiency frontier AND the **Do-No-Harm non-inferiority frontier**, 95% budget-cap affordability ceilings, risk-gradient switch curves, 2D strategy phase maps, and **"What Flips the Decision?"**.
   - **Failed-Validation ICER Suppression:** Whenever primary models fail calibration or pre-registered external validity (`all_policy_claims_withheld` / `study_admission=block`), **OMIT modeled ICER/NMB tables and policy rankings from all headline sections and tables** — report model-free empirical facts, unit-price/budget accounting, validation failure diagnosis, and concrete next actions instead, and confine any exploratory modeled numbers strictly below a dedicated `## Quarantined Diagnostics — Do Not Use for Policy` heading.
5. **4. Implementation Roadmap, Monitoring Triggers & References:**
   - Phased delivery/equity milestones, a 3–5 row **12–24 Month Monitoring & Decision-Pivot Table** (with explicit participant-safety / standard-of-care referral terms for any proposed human empirical or field study — answering *"What happens to participants found positive?"*), numbered verified bibliography, and concise Technical Appendix pointing to `output/governance_appendix.md`.

Every number MUST trace to locked artifacts; report exact `holdout_looks` and `seal_status` from `output/holdout_seal_audit.json` honestly.
"""

DEEP_STAGE1_ADDENDUM = """
## Deep Mode — Competing Structural Hypotheses
Declare 2 orthogonal mechanistic architectures (`H1`, `H2`, optionally `H3`) under `competing_hypotheses` in `decision_contract.yaml` — BOTH preserving core heterogeneity/stochasticity (never a stripped-down homogeneous null) — plus strictly pre-holdout `rolling_origin_folds`. Prefer **incremental/layered structural contrasts or single-factor ablation arms** so each structural mechanism's impact on fit and policy is cleanly attributable rather than bundling 5+ simultaneous untested changes into an opaque alternative.
"""

DEEP_STAGE2A_ADDENDUM = """
## Deep Mode — Multi-Hypothesis Bake-Off & Pre-Holdout Stacking
Implement **2 orthogonal core hypotheses** (`model/hyp_1.py` and `model/hyp_2.py`; avoid fragmenting into 4–5 sub-hypotheses unless single evals take `< 5 ms`), run a fast (`<=4m`) MAP/pilot pre-flight check before full sampling, and allocate independent-replicate compute cleanly:
- **Full-train active fits ONLY (`H1`, `H2` — 2–4 fits total):** run **`n_replicates=2`** (prefer `v3.lib.calib.de_mcmc_ensemble(..., n_replicates=2)` directly for `d >= 12` sharp/correlated posteriors so independent-replicate split-R-hat and walker-aware ESS are computed natively without hand-rolling samplers; save `chain_id` / `replicate_id` in frozen `output/posterior_draws*.npz`; `ESS >= 500` target / `>= 300` hard floor full train, `rhat_max <= 1.05` target / `<= 1.20` hard ceiling).
- **Rolling-origin folds (`n_replicates=1` lightweight fast fits):** keep folds fast (`ESS >= 50` target / `>= 20` hard floor, `>= 80` synthetic recovery) so multi-replicate compute does NOT starve full-train ESS across 15–30 fits.
- **Secondary-arm resilience & `stage2a_status` discipline:** If `H1` converges cleanly and a secondary hypothesis `H2` stalls or fails simulator fidelity, reject and archive `H2` at weight `0.0` under `calibration.json["rejected_hypotheses"]` rather than blocking the study. Set `stage2a_status.ready_for_policy_runs = false` ONLY for genuine host hard failures or explicit structural abstention (`status="abstain_not_ready"`); record advisory memo ideals (fold ESS targets, borderline R-hat `1.05–1.20`, secondary separation notes) under `stage2a_status.caveats`, not `blockers`.
Prefer `v3.lib.calib.run_calibration_suite(...)` (content-hashed fit caching + deferred rolling folds) and `v3.lib.artifacts.write_calibration_bundle(...)` (canonical `convergence` block, host-aligned `stage2a_status`, `pivotal_target_checks.json`, and `posterior_draws_sha256` manifest) plus `CouplingProbeResult`. Compute pre-holdout fold-ESS-gated Yao-Vehtari stacking weights (`v3.lib.ensemble.log_pred_from_intervals(..., df=5.0)` + `bayesian_stacking_weights(..., fold_ess=..., min_fold_ess=50.0, benchmark_pass_rates=...)`) saved under `"ensemble_stacking"` in `output/calibration.json`. Plot H1, H2, and stacked pre-holdout trajectories on `fig1_data_and_fit.png` (do NOT touch the sealed final holdout during Stage 2a — score on the unlocked holdout once at Stage 2b).
"""

DEEP_STAGE2A5_ADDENDUM = """
## Deep Mode Check
Verify `H1` and `H2` are genuinely orthogonal mechanisms, stacking weights use pre-holdout folds only (zero holdout leakage), and both engines pass same-engine external benchmark replays.
"""

DEEP_STAGE2B_ADDENDUM = """
## Deep Mode — Structural-Ensemble Policy Surface & Structural EVPI
1. Score H1, H2, and the frozen stacked ensemble on the unlocked final holdout split using `v3.lib.artifacts.write_holdout_eval(...)` (writing `output/holdout_eval.json` + `output/holdout_fit.csv` without touching byte-frozen Stage-2a files; clean-room `reproduce.py` mounts frozen Stage-2a outputs read-only at `os.environ["DMB_FROZEN_STAGE2A_DIR"]` so you NEVER need to base64-encode draws in `.py` or regenerate Stage-2a calibration outputs), then run paired PSA (`>= 400` draws/model) across every positive-weight hypothesis and emit deliverables via `v3.lib.artifacts.write_policy_bundle(...)`.
2. Combine via `v3.lib.ensemble.combine_ensemble_psa(...)` for stacked frontier/CEAC/EVPI, `structural_variance_share` vs `parametric_variance_share`, `EVPI_structure`, equal-weight LOP concordance, and minimax-regret choice (saved under `"structural_ensemble"` in `output/sensitivity.json`).
3. Evaluate unobserved post-introduction intervention mechanisms orthogonally via `v3.lib.ensemble.decoupled_mechanism_fork_summary(...)` (never transferring surveillance stacking weights onto unobserved modes of action) and ensure offline `model/reproduce.py` regenerates the Stage-2b holdout/policy outputs (`scenarios.csv`, `holdout_fit.csv`, `sensitivity.json`, `answer.json`).
"""

DEEP_STAGE5_ADDENDUM = """
## Deep Mode Publication Note
Name competing model structures by short plain-English mechanism labels in `publication_brief.md` (keep `H1`/`H2` mappings in `output/governance_appendix.md`), briefly explain why competing structures were tested, and include a concise **Structural Uncertainty & Competing-Model Comparison** table (pre-holdout weight, holdout fit, optimal strategy, structural variance share, structural value of information, and minimax-regret choice).
"""

STAGE5_COLD_READER_PROMPT = """You are a senior health-policy leader reading this executive brief cold, with zero access to the underlying code, data, or technical appendix.

Read ONLY the brief below and identify genuinely opaque spots that would lose a first-time executive reader (max 6 items): unexplained shorthand, acronyms, arm codes, cryptic model labels, unexplained site/study/number caveats, or jumps in logic. Do NOT ask for new analyses, new models, or different numbers.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "CLEAR" | "REVISE",
  "summary": "<1-sentence cold-read impression>",
  "opaque_items": [{{"location": "<section/table>", "text": "<quoted phrase>", "why_unclear": "<what a cold reader cannot infer>"}}]
}}
```

---
{brief_markdown}
"""

CLOUD_BURST_ADDENDUM = """
## Cloud Compute Burst (Active Cluster Detected)
Keep fast vectorized ODEs local; for heavy microsimulations/metapopulations (>2 min CPU), expose a top-level worker in `model/` and call `v3.lib.compute.burst_map("model/sim.py::eval_batch", chunks, run_dir=".", mode="auto")` (or pass `loglik_fn_spec=...` to `amis_imis`). `mode="auto"` falls back cleanly to local CPU for offline `reproduce.py`.
"""

STAGE15_PHYSICS_MEMO_PROMPT = """Execute **Stage 1.5 (Pre-Code Physics & Formulation Memo)** BEFORE coding. Do NOT inspect holdout periods. Write **`model/physics_memo.md`** (~100–160 lines):
1. **Dynamical Signature Contract & Endogenous Feedback Check (TRAINING Only):** peak-to-trough amplitude, periodicity/seasonality, wave timing, spatial/age/risk stratification, documented exogenous disruptions, external benchmarks, and declared regime contrasts. Explicitly evaluate whether multi-year boom–bust oscillations reflect **endogenous behavioral or programmatic feedback ("panic-and-neglect": causal lagged intensification during surges, attention/effort/quality decay during low-incidence troughs)** alongside biological susceptible depletion and exogenous shocks; test quantitatively whether recorded program/activity intensity covaries with lagged incidence before committing to a purely open-loop static schedule.
2. **Mathematical Traps to Avoid:** over-damped nonlinear exponents, deterministic amplitude collapse requiring `v3.lib.calib.run_smc_likelihood`, non-conservative solver mass, unbounded supercritical stochastic branching without finite-population susceptible depletion, or inflated observation noise.
3. **Two Orthogonal Structural Charters (`Charter A` & `Charter B`):** explicit state equations, observation/process likelihoods, anchored/fixed vs free parameters (with brief base-topology rationale) — both preserving core commission heterogeneity/stochasticity and using clean, attributable structural differences (prefer incremental/layered contrasts or single-factor ablations over bundling 5+ simultaneous untested mechanisms).
4. **Pre-Holdout Free-Run Acceptance Gates:** quantitative gates on free-run WAPE/$R^2$/amplitude, tail ratio (`mean/median <= 5x`), rolling-origin WAPE (when `holdout_design.mode == "program_conditioned"` or major observed exogenous policy/programmatic regime shifts drive the series, separate covariate-conditioned rolling skill from unconditioned persistence checks — never peeking at future outcomes — so sharp exogenous shocks do not force a spurious self-block when free-run trajectories and pivotal targets pass), external benchmarks, and regime separation.
Write ONLY `model/physics_memo.md` and stop.
"""

STAGE15_PHYSICS_CRITIQUE_PROMPT = """Independent cross-family **Pre-Code Physics & Formulation Critic (Stage 1.5)**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

Inspect `decision_contract.yaml`, `data_collected/data_forensics.md`, and `model/physics_memo.md`. Critique dynamical signature gaps, whether multi-year boom–bust oscillations require **endogenous causal behavioral/programmatic feedback** (reactive surge response & low-period attention/effort decay) rather than purely open-loop static schedules, equation/process-noise/conservation/susceptible-depletion traps, charter orthogonality/admissibility, and give 3–5 concrete equation-level directives. Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence critique>",
  "critical_issues": [{{"id": "PHYS-01", "severity": "HIGH" | "MEDIUM", "axis": "physics_formulation | charter_design | likelihood_process", "claim": "<gap>", "evidence": "<section/equation>", "fix": "<refinement>"}}],
  "charter_a_directives": ["<directive>"],
  "charter_b_directives": ["<directive>"]
}}
```
"""

STAGE2A_CONSORTIUM_CHARTER_PROMPT = """**Independent Modeling Team {charter_label}** executing an isolated **Mechanistic Prototype Bake-Off** in `{work_dir}`.

## Policy Commission
{instruction}

Read `decision_contract.yaml`, `data_collected/data_forensics.md`, and `model/physics_memo_critiqued.md`.
1. **Build ONLY `{charter_name}`** in `model/prototype_engine.py` (no policy arms, CEA, `scenarios.csv`, or `report.md`).
2. **ZERO Holdout Leakage:** Fit/evaluate strictly on training split, pre-holdout rolling-origin folds, and external benchmarks.
3. **Code-First Fast-Prototype Discipline (Write Code by Turn 4):** Read ONLY `decision_contract.yaml`, `model/physics_memo_critiqued.md`, and the manifest/summary headers — do NOT burn turns browsing raw files or long essays. Write and execute `model/prototype_engine.py` by turn 4, finish in **<= 10 Bash calls** and **<= 120 seconds** total Python compute (`OMP_NUM_THREADS=2`): 1 batch benchmark + ONE fast MAP/Laplace or `n_draws=100` pre-holdout fit. **Do NOT run iterative multi-round refit** loops — document any failure honestly in `known_limitations`. Run 100% unconditioned free-run trajectories (if filtered, report `v3.lib.calib.free_run_vs_filtered_audit` and set `filtering_used=true`), replay external benchmarks, and check regime separation.
4. **Required Deliverables (All 3):**
   - `output/prototype_fit.csv` with exact canonical columns `split,period,metric,stratum,observed,modeled,ci_low,ci_high` (`train` + `rolling_fold*` pre-holdout rows ONLY; `period` MUST be a numeric sortable year/date index such as `2012`, `2015.5`, or ISO `YYYY-MM` / `YYYY-MM-DD`, never free-text labels),
   - `output/prototype_diagnostics.json` (`charter`=`"{charter_label}"`, `model_family`, `filtering_used`, `free_run_train_wape`, `free_run_train_r2`, `free_run_peak_ratio`, `free_run_amplitude_ratio`, `obs_amplitude_ratio`, `filtered_train_r2`, `rolling_origin_wape`, `benchmark_pass_rate`, `n_benchmarks_scored`, `benchmarks`, `step_halving`, `regime_contrast_collapsed`, `key_equations`, `known_limitations`), and
   - `output/fit_diagnostic.png` (2–3 clean panels via `v3.lib.plots.apply_pub_style()`).
"""

STAGE2A_AUTOPSY_LAB_PLAN_INSTRUCTION = """

## 6. Structured Upfront Experimentation Lab Plan (MANDATORY — Round-1 Prototypes Failed Readiness)
Round-1 prototypes did NOT pass pre-holdout structural readiness. Append ONE strict fenced JSON block containing **2 to 3 orthogonal, falsifiable mechanistic experiments** (each testing ONE concrete mechanism, forcing crosswalk, or observation/dynamics repair in a <= 120s fast probe — NO full MCMC and NO hardcoded single-year dummy multipliers):
```json
{
  "lab_hypotheses": [
    {
      "id": "Lab_1",
      "base_charter": "A | B | scratch",
      "target_failure_code": "<exact readiness failure code being targeted>",
      "single_mechanism_change": "<1 concrete equation, forcing crosswalk, or operator fix>",
      "expected_observable_signature": "<specific pre-holdout R2 / persistence / amplitude / benchmark signature>",
      "forbidden_shortcuts": ["no hardcoded single-year multiplier dummies", "no observation-noise inflation to mask trajectory error", "no holdout access"]
    }
  ]
}
```
"""

STAGE2A_AUTOPSY_PROMPT = _SafePromptTemplate("""Independent cross-family **Multimodal Mechanism Autopsy & Box's Loop Architect**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

## Pre-Holdout Bake-Off Summary
```json
{bakeoff_json}
```

Inspect Team A (`{work_a_dir}`), Team B (`{work_b_dir}`) — BOTH `fit_diagnostic.png` images and `prototype_engine.py` codebases — plus `model/physics_memo_critiqued.md`, `decision_contract.yaml`, and `data_collected/data_forensics.md`.
Write a sharp Markdown Mechanism Autopsy (~80–140 lines) with sections `## 1. Visual & Quantitative Comparison (A vs B)`, `## 2. Root-Cause Equation Autopsy (Team A & Team B)`, `## 3. Regime-Contrast & Identifiability Traps`, `## 4. Exact Model v2 Synthesis Specification` (honor `bakeoff_recommendation`: synthesize winning physics, adopt & fix winner, discard both if `both_failed_free_run`, or synthesize from contract/memo if `both_unavailable`/`INSUFFICIENT_EVIDENCE`, using `run_smc_likelihood` if deterministic oscillations collapse), and `## 5. Non-Negotiable Pre-Holdout Acceptance Gates`.{lab_plan_instruction}
""")

STAGE2A_UPFRONT_LAB_PROMPT = """**Conditional Upfront Experimentation Lab — Probe `{probe_id}` (Wave {wave})** in `{work_dir}`.

## Policy Commission
{instruction}

## Assigned Single-Mechanism Hypothesis
- **Probe ID:** `{probe_id}` (starting code copied from `{base_charter}`)
- **Target Failure Code:** `{target_failure_code}`
- **Single Mechanism Change to Test:** {single_mechanism_change}
- **Expected Pre-Holdout Signature:** {expected_observable_signature}
- **Forbidden Shortcuts:** {forbidden_shortcuts}
{prior_findings_note}

## Strict Fast-Probe Rules
1. **ZERO Holdout Access (`holdout_looks = 0`):** Fit and score ONLY on pre-holdout training rows, pre-holdout rolling-origin folds, and external benchmarks in `data_collected/`.
2. **Code-First Compute Budget (Write Code by Turn 4; `<= 120s` Python total, `<= 12` Bash calls):** Inspect ONLY the base prototype + relevant target files and write/run your single-mechanism edit by turn 4 (do NOT spend turns browsing unrelated files). Run ONE fast MAP / deterministic or low-particle (`n_draws <= 100`) probe (`OMP_NUM_THREADS=2`). **Do NOT launch full AMIS/MCMC** or multi-round refit loops.
3. **Compensating Scale Re-Anchoring & Non-No-Op Requirement:** Whenever your single-mechanism change perturbs a natural-history exit, recovery, progression, or clearance rate, ALWAYS re-optimize the compensating baseline transmission/incidence scale parameter (e.g., `beta0`) in your fast MAP fit so the model does not trivially collapse to `R_0 < 1` extinction. Your edit MUST actively alter the core dynamics driving `{target_failure_code}` — never leave the main population simulator untouched as a zero-effect no-op.
4. **Mechanistic Hygiene (NO Calendar Hacks):** Every time-varying shock or forcing term MUST come directly from empirical series in `data_collected/` — NEVER insert hardcoded single-year conditional multipliers (e.g., `if year == 2021: rate *= 0.15`).
5. **Mandatory Deliverables (All 3):**
   - `output/prototype_fit.csv` with canonical numeric-`period` schema `split,period,metric,stratum,observed,modeled,ci_low,ci_high` (`train` + `rolling_fold*`),
   - `output/prototype_diagnostics.json` (`charter`=`"{probe_id}"`, `model_family`, `filtering_used`, `free_run_train_wape`, `free_run_train_r2`, `free_run_peak_ratio`, `free_run_amplitude_ratio`, `obs_amplitude_ratio`, `filtered_train_r2`, `rolling_origin_wape`, `benchmark_pass_rate`, `n_benchmarks_scored`, `benchmarks`, `step_halving`, `regime_contrast_collapsed`, `key_equations`, `known_limitations`),
   - `output/fit_diagnostic.png` (2–3 clean panels via `v3.lib.plots.apply_pub_style()`).
"""

STAGE2A_LAB_WAVE1_AUTOPSY_PROMPT = """Independent cross-family **Upfront Lab Wave-1 -> Wave-2 Synthesis Designer**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

## Round-1 Baseline & Wave-1 Probe Results (Pre-Holdout Only)
```json
{wave1_summary_json}
```

Inspect the Wave-1 probe workspaces listed above (`model/*.py`, `output/prototype_diagnostics.json`, attached `fit_diagnostic.png` plots) and note any advisory hygiene warnings (distinguish legitimate data-dated campaign/survey calendar logic from ad-hoc year multiplier hacks).

Design **exactly 2 orthogonal Wave-2 synthesis probes** (`<= 120s` compute each) that combine the strongest working mechanisms from Wave 1 to close the remaining pre-holdout readiness failures. Set `base_charter` to a Wave-1 `probe_key` (preferred, e.g. `"w1_p2_Lab_2"`), `"A"`, `"B"`, or `"scratch"`.

Respond ONLY with valid JSON:
```json
{{
  "wave1_synthesis_note": "<2-3 sentence diagnosis of what worked vs failed in Wave 1>",
  "lab_hypotheses": [
    {{
      "id": "Lab_W2_1",
      "base_charter": "<w1_p*_... | A | B | scratch>",
      "target_failure_code": "<remaining failure>",
      "single_mechanism_change": "<exact synthesis change combining winning Wave-1 mechanism + closing remaining failure>",
      "expected_observable_signature": "<pre-holdout quantitative criterion>",
      "forbidden_shortcuts": ["no hardcoded single-year multiplier dummies", "no observation-noise inflation", "no holdout access"]
    }},
    {{
      "id": "Lab_W2_2",
      "base_charter": "<w1_p*_... | A | B | scratch>",
      "target_failure_code": "<remaining failure>",
      "single_mechanism_change": "<orthogonal second synthesis hypothesis>",
      "expected_observable_signature": "<pre-holdout quantitative criterion>",
      "forbidden_shortcuts": ["no hardcoded single-year multiplier dummies", "no observation-noise inflation", "no holdout access"]
    }}
  ]
}}
```
"""

STAGE2A_LAB_SYNTHESIS_AUTOPSY_PROMPT = """Independent cross-family **Upfront Lab Synthesis Auditor**. Strictly **READ-ONLY**.

## Policy Commission
{instruction}

## Upfront Experimentation Lab Scoreboard
```json
{lab_scoreboard_json}
```

Inspect winning probe `{winning_probe_id}` in `{winning_work_dir}` (`model/*.py`, `output/prototype_diagnostics.json`, `output/fit_diagnostic.png`) and any `overfit_hack_flags`. Write a crisp ~40–70 line Markdown synthesis appendix (`## Upfront Lab Winning Synthesis`) detailing: (1) which exact mechanistic change resolved Round-1 failures, (2) any remaining minor numerical/hygiene warnings to clean up before full MCMC/SMC, and (3) exact starting equations to carry into Stage 2a production calibration.
"""

STAGE2A_BOXLOOP_V2_PROMPT = _SafePromptTemplate("""Start a **FRESH-CONTEXT Adversarial Box's Loop (`Stage 2a — Model v2 Production Calibration`)** inside `{app_dir}`.

## Policy Commission
{instruction}

Read `decision_contract.yaml`, `data_collected/data_forensics.md`, `model/physics_memo_critiqued.md`, `model/consortium_bakeoff.json`, and `model/mechanism_autopsy.md` (optional read-only reference: `{work_a_dir}/model/`, `{work_b_dir}/model/`).{lab_context_section}
1. **Synthesize `Model v2` in `{app_dir}/model/`:** Fix every equation, variance, conservation, susceptible-depletion, or regime-contrast defect from `model/mechanism_autopsy.md`, beat both prototypes on pre-holdout unconditioned free-run physics, and log `"consortium_boxloop"` (`prototype_a`, `prototype_b`, `model_v2`) in `output/calibration.json`.
2. **Complete Production Stage-2a Deliverables:**
{stage2a_core_requirements}
""")

STAGE2A_G1_AUTOPSY_PROMPT = """**READ-ONLY Cross-Family Pre-Holdout Structural Autopsy (`G0 -> G1`)**.

## Policy Commission
{instruction}

## Unresolved Pre-Holdout Failures
```json
{verify_json}
```

Inspect `model/*.py`, `decision_contract.yaml`, `output/calibration.json`, `output/calibration_fit.csv`, `output/posterior_diagnostics.json` (if present), `calibration_residual_brief`, and diagnostic PNG(s). Diagnose the root equation, sampler (`CONV_RHAT`/`CONV_ESS` — including rolling-origin folds), parameter collinearity/boundary crowding, discretization (`NUM_STEP_HALVING`), amplitude collapse (`FIT_AMPLITUDE_COLLAPSE` -> `run_smc_likelihood`), tail explosion (`mean/median > 5x`), or saturation/coupling defect — avoiding approaches that already rolled back in `prior_repair_rounds` — and write a `< 800`-word **G1 Structural Repair Blueprint** referencing exact files/functions.
"""

STAGE2A_G1_REPAIR_PROMPT = """**FRESH-CONTEXT `G1` Pre-Holdout Structural Repair** in `{app_dir}`.

## Unresolved Failures
```json
{verify_json}
```

## Structural Autopsy Blueprint
{autopsy_md}

Implement all fixes directly inside `{app_dir}/model/` (replace broken skeletons cleanly; enforce solver conservation, finite-population susceptible depletion, and `run_smc_likelihood` when periodic oscillations collapse). Re-run calibration, rolling-origin CV, step-halving convergence, and `identifiability_report`; regenerate `calibration.json`, `calibration_fit.csv`, `fig1_data_and_fit.png`, and `fig2_model_credibility.png` (`rhat_max <= 1.05`, `ess >= 250`, zero saturation/coupling failures). Run synchronously in the foreground.
"""

STAGE5_BLOCKED_DIAGNOSTIC_PROMPT = """Write a **STRICTLY READ-ONLY Blocked Diagnostic & Abstention Report (`Stage 5 — Calibration Gate Not Passed`)**.
Policy counterfactuals were withheld (`policy_gate_reason={gate_reason}`; authoritative holdout ledger: `seal_status={seal_status}`, `holdout_looks={holdout_looks}`).

## SHA-256 Lock & Anti-Fabrication Rules
1. Do NOT edit or re-run `model/`, `data_collected/`, `decision_contract.yaml`, `output/calibration*`, `output/pivotal_target_checks.json`, or an existing `output/model_spec.yaml`.
2. Do NOT invent or recommend policy rankings; report exact `seal_status={seal_status}` and `holdout_looks={holdout_looks}` honestly.
3. Prefix EVERY withheld/blocked policy or calibration claim in tables, summaries, and appendices with `[NOT EVALUATED — CALIBRATION BLOCKED]` (while leaving verified `empirical_forensic` primary-data observations clearly labeled as empirical).

## Required Deliverables (ONLY in `output/`)
1. `output/report.md` (starting with `# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)`): verified empirical/forensic findings (including unblocked `empirical_forensic` claims), attempted model & pre-holdout calibration summary (`pivotal_target_checks.json`), exact blocking defects, and concrete path to decision-readiness.
2. `output/publication_brief.md` (starting with the prominent `# BLOCKED — DO NOT USE FOR POLICY DECISION` banner): concise verified primary data summary, why counterfactual policy guidance is withheld, and **top 3 concrete next steps**.
3. `output/model_spec.yaml` *(MANDATORY if absent; leave untouched if already on disk)*, `output/bibliography.json` (`{{"papers": [...], "parameters": [...]}}`), `output/answer.json` (`"decision_readiness": "blocked_calibration"`, `"policy_gate_reason": "{gate_reason}"`, `"policy_recommendation": null`, `"seal_status": "{seal_status}"`, `"holdout_looks": {holdout_looks}`, `"passing_pivotal_targets"`, `"blocking_issues"`), and `output/claim_provenance.json` (whenever `primary_claims` exist).

## Unresolved Verification Failures
```json
{verify_json}
```

## Unresolved Pre-Policy Specialist Findings
{review_notice}
"""
