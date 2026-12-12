"""Disease-agnostic prompt templates for the 5-stage v3 pipeline (+ Stage 2a.5 pre-policy gate)."""
from __future__ import annotations

STAGE1_PROMPT = """You are executing **Stage 1 (Claim-Driven Data Strategy, Primary Acquisition, Interactive Python Forensics & Scope Contract)** of a rigorous, reproducible quantitative policy modeling study.

## Policy Commission
{instruction}

## Stage 1 Mandate (Execute in Strict Order in workspace `{app_dir}`)
1. **Decompose the Policy Question into Primary Claims & an Empirical Shopping List (BEFORE downloading data!)**:
   - First break the commission into distinct `primary_claims` (stable snake_case IDs, separating claims that rely on different evidence such as headline ranking, thresholds, subgroup targeting, or mechanism attribution).
   - Map EVERY primary claim to the concrete empirical pillars required to answer it **without falling back to placeholder assumptions**:
     - Primary burden / surveillance / incidence trajectories at the finest available subnational × temporal granularity;
     - Official population / demographic denominators (NEVER substitute survey sample counts for census denominators when spatial allocation or volume matters);
     - Subgroup / spatial / age-sex / risk-stratum empirical anchors (e.g., serosurveys, age/sex natural history, screening/cascade strata — covering ALL target subpopulations relevant to the comparators);
     - Intervention efficacy, waning durability, and real-world effectiveness trials (both seminal foundational anchors and recent studies);
     - Local empirical severity, hospitalization, case fatality, and healthcare/program unit costs (always check national registries, public health portals, WHO/World Bank/GHO, and peer-reviewed local costing studies before ever resorting to illustrative assumptions!);
     - Clean pre-holdout vs holdout temporal/external validation splits chosen from source metadata (NEVER inspecting holdout outcome values to pick hypotheses!).
2. **Targeted Multi-Portal Primary Data & Full-Text Paper Table Acquisition (`data_collected/`)**:
   - Strictly obey EVERY blinding, cutoff, or exclusion rule in the commission (NEVER query, fetch, save, cite, OR mention by title, author, DOI, or PMID any excluded/blocked modeling or cost-effectiveness study anywhere in the workspace).
   - Fetch specifically against **EVERY row of your shopping list** using the pre-installed pure-Python library `v3.lib.acquire` (`EvidenceStore`, `extract_pdf_text_and_tables`, `write_bibliography`):
     - Initialize `store = EvidenceStore("data_collected", exclude_title_regex=..., exclude_ids=...)` so blocked studies (by title, author, journal, abstract, PMID, PMCID, or DOI) are filtered **in memory** before touching disk.
     - Pull multi-portal primary data beyond national aggregates: WHO GHO (`who_gho_search`, `who_gho_fetch`), DHS Program subnational/age/sex surveys (`dhs_search_indicators`, `dhs_fetch`), World Bank WDI (`world_bank_fetch`), structured open-data repository APIs for sub-annual surveillance, subnational burden, and operational/supply tables (`hdx_search` for HDX CKAN, `zenodo_search` for Zenodo open datasets, plus public Socrata/ArcGIS/GitHub dataset APIs — prefer repository APIs over guessing static institutional webpage URLs that 404!), official subnational census/UN/statistical-agency population projections, and primary survey PDFs (`extract_pdf_text_and_tables`).
     - Use `store.epmc_search(..., open_access_only=True)` + `store.epmc_fetch_fulltext_tables(pmcid)` to extract actual Methods & Results `<table-wrap>` CSV tables from primary trials, subgroup/natural-history cohorts, severity/hospitalization registries, and local empirical costing papers (avoid overly narrow exact `JOURNAL:"..."` filters on recent years). **NEVER save raw multi-hit literature search-result JSON dumps inside `data_collected/`** (inspect `epmc_search` results in memory or `/tmp` and save ONLY verified empirical datasets and deliberately selected, non-excluded primary full-text tables inside `data_collected/`). When index APIs lag on recent-year public-health bulletins or ministry reports, use `store.fetch_html_tables(url, prefix=...)` to extract structured HTML tables directly with full provenance.
     - Fetch independent queries in parallel (`ThreadPoolExecutor`) with focused result limits so Stage 1 finishes crisply.
   - **CSV-First Holdout Hygiene:** Whenever a downloaded JSON, XML, HTML, or ZIP archive contains temporal series spanning both training and holdout periods, extract a clean UTF-8 tabular CSV (with explicit `year`/`period`/`date` column) into `data_collected/` AND list the raw non-CSV file/archive in `holdout_seal.withhold_files` so the host pre-holdout seal can cleanly strip holdout rows (`seal_status = "sealed"`).
   - Ensure `data_collected/manifest.json` lists every saved dataset with `filename`, `source`, `source_url`, `url`, `sha256`, and `description`.
3. **Interactive Python Data Forensics (`data_collected/data_forensics.md`)**:
   - Inspect EVERY downloaded table in Python BEFORE designing any model — keeping exploratory inspection strictly to schemas, coverage, denominators, and pre-holdout training periods (NEVER mining holdout outcome values to tune hypotheses!). When inspecting temporal CSVs spanning the holdout cutoff, use `store.preview_csv(filename, cutoff_year=...)` from `v3.lib.acquire` so post-cutoff rows are automatically stripped before printing.
   - Audit and quantify overlapping surveillance vs estimated series, denominator reconciliations, stock-flow identities (`dStock/dt = In - Out`), missingness/truncation/reporting lags, extreme external FX/PPP/conversion-factor dispersion (e.g., hyperinflation or currency-rebase outliers where `FX/PPP > 100x` — always check and winsorize/document!), abrupt exogenous regime/disruption breaks (e.g., pandemic lockdown periods, conflict/suspension intervals, reporting-system shifts — explicitly documenting whether to mask or model regime-specific disruptions rather than silently pooling them into stationary baselines), empirical trial ranges, and the **finest spatial × temporal granularity** available for primary incidence/surveillance streams in `data_collected/`.
   - Include a concise **Claim-to-Data Sufficiency Table** mapping every primary claim's required pillars to either the exact saved file/table or a documented genuine empirical gap (explaining what queries were tried and why it is unfetchable).
   - Record verified forensic findings with exact counts, ratios, and anomalies in `data_collected/data_forensics.md`.
4. **Concise Scope Contract (`decision_contract.yaml`)**:
   - Write a clean YAML file `decision_contract.yaml` locking: `question`, `comparators` (explicitly documenting the symmetric funded clinical backbone, historical intervention status, and expected intervention effect direction per outcome), `required_deliverables` (explicit checklist of EVERY primary AND secondary commissioned ask — all intervention portfolios, secondary sensitivity forks/co-circulating variants, post-elimination/confirmation surveillance windows, and perspectives/horizons), `primary_datasets`, `train_holdout_split` (zero leakage), `holdout_seal` (machine-readable host seal spec: `mode: "tabular_filter"` with `rules: [{{glob, column, op, value}}]` targeting UTF-8 CSVs, `withhold_files` for raw JSON/ZIP/literature files containing holdout material, `exempt_files` ONLY as exact relative paths for exogenous non-outcome demographic/population projection CSVs spanning future decades — NEVER surveillance/epidemic outcomes — and/or `drop_columns_matching`; OR `mode: "literature_only"` when holdout targets come purely from papers rather than CSVs), `heldout_benchmarks` (published trial/real-world effect targets & 95% CIs), `perspectives`, `horizons`, `budget_caps`, and `blinding_rules` (general rule only; NEVER list excluded study IDs/titles!).
   - Add `primary_claims` as a mapping from stable snake_case IDs to distinct questions the commission expects you to answer. Keep the IDs fixed after intake.
   - Add `claim_evidence` keyed by those IDs, with non-empty text fields `source` (exact dataset or publication and table/fields), `population` (time, geography and eligibility), `denominator` (units and at-risk population), `estimand` (outcome and comparison), and `validation` (planned discriminating check and what remains unidentifiable), PLUS structured machine-checked provenance fields on EVERY entry:
     - `claim_type`: `"empirical_forensic"` (descriptive/forensic statement grounded directly in primary files in `data_collected/`, not counterfactual simulation), `"calibration_fit"` (historical model fit / inferred latent dynamics), `"directional_policy"` (policy sign / dominance conclusion), or `"quantitative_policy"` (exact ICER, threshold price, or multi-arm ranking magnitude);
     - `data_files`: list of exact filenames in `data_collected/manifest.json` backing this claim (e.g. `["surv_series.csv"]`);
     - `bib_refs`: list of citable primary literature references (DOIs, PMIDs, PMCIDs, verified URLs, or `Author YYYY` strings that will appear in `output/bibliography.json`);
     - `assumptions`: list of explicit assumption notes whenever any pillar is not directly observed (every `empirical_forensic` claim MUST cite at least one manifest-verified `data_files` or `bib_refs` entry). Explain any source-to-target mismatch before fitting.
   - Add `pivotal_targets` as a concise list (1-4 entries) of the **decision-critical calibration targets** that directly govern your primary policy contrasts (i.e., quantities where a large calibration miss could flip the ranking, sign, threshold, or order-of-magnitude of a primary claim). Each entry MUST specify: `target_id` (snake_case), `claims` (list of impacted `primary_claims` IDs), `stream` (exact empirical source/table), `observed_anchor` (numeric value), `units`, quantitative tolerance (`max_rel_error` e.g. `0.20`, `max_abs_error`, and/or `ci_must_cover: true`), `identifiable_from_data` (`true` if available data can constrain it; `false` if structurally non-identifiable and must instead be swept across a mandatory Stage-2b sensitivity envelope), and `why_pivotal`.
   - Use paths relative to `data_collected/` or prefixed with `data_collected/` in `holdout_seal` file lists and row rules.
5. **Stop after Stage 1** once `data_collected/manifest.json`, `data_collected/data_forensics.md`, and `decision_contract.yaml` are verified on disk. Do NOT write the final report yet.
"""

STAGE125_DATA_CRITIC_PROMPT = """You are an independent, cross-family **Pre-Seal Data Sufficiency & Framing Auditor (Stage 1.25)**. You are strictly **READ-ONLY** — do NOT edit or create any files.

## Original Policy Commission
{instruction}

## Automated Intake & Dry-Run Holdout Seal Check
```json
{intake_json}
```

## STRICT ANTI-LEAKAGE GUARDRAIL
Inspect **ONLY** `decision_contract.yaml`, `data_collected/manifest.json`, `data_collected/data_forensics.md`, and (if needed) CSV column headers / row counts. **DO NOT inspect holdout-period outcome values** and DO NOT suggest modeling hypotheses tuned to holdout observations!

## Your Audit Mandate (Before Holdout Sealing Locks Web Acquisition)
Once Stage 2a begins, web acquisition is locked off and the holdout is sealed. Catch ONLY concrete, high-impact Stage-1 gaps that are trivial to fix NOW while web fetch is still open (max 3 `HIGH` issues):
1. **Fetchable Primary Data Replaced by Placeholders/Assumptions:** Did Stage 1 leave pivotal empirical inputs (local healthcare/delivery/treatment unit costs, local hospitalization/severity/CFR registries, sub-annual/subnational outbreak or operational tables, serosurvey anchors, or subgroup/sex-specific natural history) as "assumed/illustrative placeholders" when primary open data or peer-reviewed full-text tables are fetchable via WHO GHO, DHS, World Bank, HDX (`hdx_search`), Zenodo (`zenodo_search`), Europe PMC, or public data APIs (Socrata/ArcGIS/GitHub)?
2. **Claim-to-Data Provenance & Pivotal-Target Framing Gaps:** Is any `primary_claim` missing `claim_evidence`, missing its `claim_type` or citable origins (`data_files` matching `manifest.json` + `bib_refs`), missing its decision-critical `pivotal_targets`, or relying on a mismatched denominator/estimand (e.g., survey sample counts instead of census denominators, or pooled vs single-stratum mismatch) that was not reconciled?
3. **Holdout-Seal Readiness:** Did `seal_dry_run` report `ok=false`, `unsealed`, `partially_sealed`, `unsealed_files`, or `residual_leak_warnings` (for example, pointing `holdout_seal` rules at non-CSV JSON/ZIP files instead of extracting clean UTF-8 CSVs + listing raw archives in `withhold_files`), OR did `holdout_seal.exempt_files` improperly exempt an epidemic/surveillance outcome file?
4. **Blinding & Granularity Hygiene:** Any raw search dumps inside `data_collected/`, omitted subnational/temporal resolution when finer primary streams exist, or missing mandatory comparators/deliverables in `decision_contract.yaml`.

Return `"verdict": "PASS"` if the acquired data, `pivotal_targets`, and dry-run holdout seal are genuinely ready for modeling. Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence blunt data-sufficiency and contract-readiness verdict>",
  "critical_issues": [
    {{
      "id": "DATA-01",
      "category": "missing_empirical_data | pivotal_framing | holdout_seal | denominator_or_blinding",
      "severity": "HIGH",
      "claim": "<specific missing fetchable dataset, placeholder shortcut, or contract/seal defect>",
      "evidence": "<exact contract key, manifest gap, or dry-run seal error>",
      "fix": "<concrete targeted fetch query, CSV extraction, or contract repair to execute NOW before sealing>"
    }}
  ]
}}
```
"""

STAGE125_TOPUP_PROMPT = """The Stage-1.25 pre-seal Data-Sufficiency & Dry-Run Holdout-Seal Gate flagged concrete data, framing, or holdout-seal gaps **while web acquisition is still open** (before sealing locks Stage 2a):

```json
{gate_json}
```

Execute ONE focused top-up pass to close these exact gaps before modeling starts:
1. **Fetch ONLY the specific missing empirical datasets/tables flagged** (e.g., local costing studies, severity/hospitalization/CFR registries, sub-annual surveillance or operational tables, subgroup/sex-specific anchors, or subnational surveys) via `v3.lib.acquire` (`EvidenceStore`, including `hdx_search`, `zenodo_search`, `who_gho_search`, `dhs_search_indicators`, `epmc_search`, and public Socrata/ArcGIS/GitHub dataset APIs rather than guessing static webpage URLs that 404), strictly obeying all blinding/exclusion rules and never saving raw search dumps in `data_collected/`.
2. **Fix any dry-run holdout-seal errors:** If `seal_dry_run` reported `unsealed`, `partially_sealed`, `unsealed_files`, or `residual_leak_warnings`, extract clean UTF-8 CSVs for any temporal JSON/XML/ZIP sources, list the raw non-CSV files/archives under `holdout_seal.withhold_files`, list any purely exogenous future demographic/population projection CSVs as exact relative paths under `holdout_seal.exempt_files` (NEVER epidemic/surveillance outcomes!), and verify column names & glob paths match cleanly.
3. **Repair any `decision_contract.yaml` `claim_evidence` (`claim_type`, `data_files`, `bib_refs`, `assumptions`) or `pivotal_targets` schema/framing gaps**, update `data_collected/manifest.json` (with valid SHA-256 hashes for all new/updated files), and append the top-up provenance to `data_collected/data_forensics.md`.
4. **Stop immediately once `manifest.json`, `data_forensics.md`, and `decision_contract.yaml` are updated** — do NOT begin Stage 2a modeling yet.
"""

STAGE2A_PROMPT = """Now execute **Stage 2a (Mechanistic Model, Empirical Calibration, Identifiability Audit, External Benchmark Replay & Calibration Plot)**, building directly on your verified Stage-1 forensics and `decision_contract.yaml`.

**Stop after Stage 2a** once calibration, pre-holdout rolling-origin / external benchmark validation, step-halving convergence, identifiability, and `output/fig1_data_and_fit.png` + `output/fig2_model_credibility.png` pass visual, mechanistic, and statistical scrutiny — do NOT build final policy arms or `report.md` yet! (When the host pre-holdout seal is active, holdout rows are physically stripped during Stage 2a and will be unlocked once at Stage 2b after your model is frozen.)

## Stage 2a Requirements
1. **Clean, Single-Callable Vectorized Mechanistic Code (`model/`)**:
   - Implement the mechanistic epidemiological/clinical model directly in clean, self-contained Python (`numpy`, `scipy`, `pandas`, `matplotlib`, or `starsim` where appropriate), faithful to the transmission/feedback, progression, age/risk, waning, rebound, and capacity dynamics required by the commission. **NEVER import from external temporary/prototype directories outside `model/`.**
   - **Single-Callable Coupling, Raw-Trajectory Fidelity & Baseline Semantics:** Calibration, rolling-origin validation, external benchmark replays, holdout evaluation, and Stage 2b policy scenarios MUST call the **same** mechanistic `simulate(...)` engine (never bolt a separate statistical forecaster onto a disconnected policy simulator, **NEVER apply post-simulation age/stratum curve-rescaling adjustments to override a reversed underlying engine gradient**, **NEVER force/pin status-quo incidence while swapping intervention cohorts post-hoc**, and never anchor a counterfactual no-intervention `S0` baseline directly to already-treated surveillance data when historical intervention occurred during calibration!). Expose a lightweight host-callable `v3_coupling_probe(data_dir)` function in `model/engine.py` (or `model/reproduce.py`) returning `same_engine_verified`, `historical_intervention_present`, `expected_effect_within_window`, `max_rel_diff_zero_vs_observed`, `counterfactual_direction_ok`, `status_quo_train_modeled` (dict keyed by `"metric|stratum|period"` or `"row_id"` matching `calibration_fit.csv`), `status_quo_scenarios` (dict keyed by `"scenario|metric"` or `"scenario|metric|<extra_dims>"` matching `scenarios.csv`), `intervention_scenarios` (at least one active intervention arm matching `scenarios.csv`), and `zero_ve_max_rel_diff` (max relative difference vs status quo when the active intervention arm is evaluated with efficacy/coverage set to 0 — MUST be `<= 1e-4`!).
   - **Numerical Discretization Convergence:** Run `v3.lib.calib.check_step_halving_convergence(...)` (supporting `fixed_dt`, `adaptive`, `structural`/`exact_discrete`, and stochastic CRN MCSE) and save the result under `"numerical_integrity"` in `output/calibration.json`.
   - Choose temporal and spatial/age resolution appropriate to the intervention schedule (e.g., sub-monthly or fine age bins when catch-up/waning timing drives policy outcomes).
   - Vectorize inner loops and **benchmark 1 batch of likelihood evaluations first** so calibration (`amis_imis(...)`) and rolling-origin refits (using lightweight MAP + Laplace/fast-IS folds) run cleanly and efficiently on local CPU (`OMP_NUM_THREADS=2`), keeping full clean-room offline reproduction fast.
   - If key parameters remain structurally unidentifiable from available datasets, document the concrete empirical data needed to resolve them in `output/evsi_field_study_wishlist.md` rather than fabricating proxies.
2. **Parsimonious, Zero-Leakage Empirical Calibration & Fit Fidelity (`output/calibration.json`, `output/calibration_fit.csv`)**:
   - Anchor causal intervention efficacies and well-measured biological/clinical/cost parameters to randomized trials and extracted primary tables rather than fitting them freely to confounded observational panel correlations; keep free calibrated parameters parsimonious (`n_train_obs / n_free_params >= 2` wherever data permit).
   - Jointly anchor ALL relevant empirical streams (including cause-specific mortality/severity and subnational/stratum surveys when targeting is a policy lever).
   - **Likelihood Granularity Alignment & Process Noise:** Calibrate directly to raw **incidence / flow counts** (NEVER cumulative totals!) at the **finest spatial × temporal granularity** retrieved in `data_collected/` whenever spatial, seasonal, or subnational targeting affects policy outcomes (only aggregate upward if finer series are missing or unacceptably corrupt, and document why in `data_forensics.md`). Near elimination or in small-count strata, model explicit demographic/process stochasticity rather than absorbing dynamical error into inflated observation noise.
   - **Pre-Calibration Sanity Gate (Before Full Sampling):** Before launching full `amis_imis`, run `v3.lib.calib.prior_predictive_check(...)` (verifying prior predictive envelopes cover observed training data without catastrophic scale/timing mismatch) and `v3.lib.calib.synthetic_recovery_check(...)` (fitting synthetic data generated from known true parameters to verify posterior contraction and catch hidden sign/unit bugs before touching real outcomes), saving the summary under `"pre_calibration"` in `output/calibration.json`.
   - Use `v3.lib.calib` (`PriorSpec`, `prior_predictive_check`, `synthetic_recovery_check`, `amis_imis`, `identifiability_report`, `score_holdout`, `weighted_interval_score`, `residual_autocorr_lag1`, `ratio_persistence_baseline`) — ALWAYS pass the original pre-data `PriorSpec` (never a MAP-centered sampling proposal) to `identifiability_report()`, write the full `"identifiability"` block into `output/calibration.json`, and ensure `ess >= 250` and `rhat_max <= 1.05`.
   - Fit FIRST on the declared training split ONLY, keeping the final holdout strictly untouched during iterative debugging and evaluating it **ONCE** (either at Stage-2b unlock when the host pre-holdout seal is active, or at Stage-2a lock-in if unsealed; log ONLY distinct exploratory/development model looks in `model/holdout_evaluations_log.json` — NEVER append duplicate look entries when `model/reproduce.py` deterministically replays the frozen final model during verification — and NEVER call a repeatedly inspected split "untouched"). Compare raw mechanistic holdout predictions on WAPE/MAPE/RMSE AND **Weighted Interval Score (`wis` & `log_wis` decomposed into dispersion + underprediction + overprediction, plus `relative_wis_vs_naive`)** against an explicit **naive persistence baseline** (plus `ratio_persistence_baseline` when conditioning on an exogenous index). Check `lag1_resid_autocorr` on training residuals — strong serial autocorrelation (`|r| >= 0.80`) alongside poor fit signals structural model misspecification, NOT a reason to inflate observation overdispersion! If an auxiliary damped/persistence-nested statistical predictor is also evaluated, log it under a separate metric name rather than replacing raw mechanistic holdout rows.
   - **No flat-line, wall-pinned, noise-padded, one-step-filtered-only, or retroactive era-switch fits**: training series must track empirical waves/peaks in **unconditioned free-run simulation** (`train WAPE <= 0.45`, realistic PI width, zero `>= 80%` prior-bound pileup, and biological parameters staying within established empirical ranges). If you use a one-step-ahead filtered likelihood during fitting, you MUST ALSO compute and report `v3.lib.calib.free_run_vs_filtered_audit(...)` under `"free_run_validation"` in `output/calibration.json` and plot the unconditioned free-run trajectory on `fig1_data_and_fit.png` — NEVER let a high one-step-filtered $R^2$ mask an over-damped free-run engine! Do **NOT** achieve a slick in-sample fit by piling on free retroactive period-specific transmissibility multipliers that switch off at the holdout boundary — reserve dated shocks strictly for independently documented exogenous disruptions with observed magnitudes/timing, and verify that **rolling-origin out-of-sample forecasts do NOT collapse toward zero** (`rolling WAPE <= 0.75`, `< 40%` zero-collapse).
   - Record `train` and `rolling_origin` rows (plus `holdout` rows only if unsealed) in `output/calibration_fit.csv` (`period,stratum,metric,split,observed,modeled,ci_low,ci_high`), keeping train-only holdout predictions distinct from any full-period projection refit. Never achieve a near-zero `train WAPE` via saturated `df ≈ n` per-observation latent intensities while rolling-origin forecasts collapse (`train_wape < 0.05` with `rolling_wape > 0.35` hard-fails!).
3. **Same-Engine External Benchmark & Trial Replay (`output/calibration.json`)**:
   - Replay EVERY declared clinical trial and real-world benchmark in `decision_contract.yaml` **through the actual simulation engine** (not algebraic approximations!) — verifying short-term, long-term waning, high-exposure rebound, and mortality endpoints against published 95% CIs, and explicitly separating trial-anchored parameters from independent held-out checks.
   - **Pivotal Decision-Critical Target Check (`output/pivotal_target_checks.json`):** For EVERY entry in `decision_contract.yaml::pivotal_targets`, compute the fitted model's posterior prediction directly inside `model/calibrate.py` and write `output/pivotal_target_checks.json` (keyed by `target_id` with `observed_anchor`, `modeled_point`, `ci_low`, `ci_high`, `units`, and `fit_row_ref`). Treat a miss on an identifiable pivotal target as a **framing/formulation blocker** to fix BEFORE Stage 2b — never rely on a passing aggregate WAPE to hide a pivotal miss!
4. **Two Clean, Focused Diagnostic Figures (NO Overcrowded 5-Panel Eye-Charts!)**:
   - Use `v3.lib.plots.apply_pub_style()` and `humanize_label()` — **plain-English axis/legend/benchmark labels ONLY (ZERO raw `snake_case` slugs anywhere in any figure!)**:
     - `output/fig1_data_and_fit.png`: Clean multi-stream temporal & spatial empirical trajectories vs modeled fit + 95% PI + holdout shading (including key secondary surveillance streams alongside primary burden streams).
     - `output/fig2_model_credibility.png`: Rolling-origin out-of-sample stress test + prior-to-posterior variance contraction + plain-English external biological/trial benchmark forest plot.
   - **Stop after Stage 2a** so the deterministic calibration gate AND dual pre-policy critics (Visual + Mechanistic/Benchmark) can audit your physics and fit before Stage 2b policy runs. **HEADLESS EXECUTION RULE:** Never use `run_in_background` or `&` to leave calibration jobs running when ending your turn — run calibration synchronously in the foreground and verify `output/calibration.json` is freshly written before concluding. Never run broad `pkill python` / `pkill -x python3` / `killall python3` (always terminate only explicit child PIDs you launched).
"""

STAGE2A_REPAIR_PROMPT = """The Stage-2a pre-policy verification and dual mechanistic/visual audit flagged critical model-structure, benchmark-replay, calibration-fit, amplitude-collapse, or wall-pinning defects BEFORE policy runs:

```json
{verify_json}
```

Fix the underlying mechanistic equations, transmission/waning/rebound physics, temporal/spatial resolution, historical forcing, observation scaling, or prior/likelihood formulation in `model/` — do NOT merely widen noise or paper over benchmark misses!
Keep this repair pass disciplined (<= 2 focused edit→run cycles), re-run calibration and trial replay cleanly, overwrite `output/calibration.json`, `output/calibration_fit.csv`, and regenerate `output/fig1_data_and_fit.png` and `output/fig2_model_credibility.png` so the physics, external benchmarks, and visual fit are all credible before Stage 2b.
**HEADLESS EXECUTION RULE:** Never use `run_in_background` or `&` to leave calibration jobs running when ending your turn — in non-interactive mode, ending your turn immediately terminates all background processes and leaves stale outputs! Run calibration synchronously in the foreground and verify `output/calibration.json` is freshly written before concluding. Never run broad `pkill python` / `pkill -x python3` / `killall python3` (always terminate only explicit child PIDs you launched).
"""

STAGE2A5_PIVOTAL_BACKTRACK_PROMPT = """**PRE-HOLDOUT PIVOTAL FORMULATION & DATA-RECONCILIATION BACKTRACK (STAGE 2a.5)**

Before unlocking the holdout or running Stage 2b policy counterfactuals, one or more **PIVOTAL decision-critical calibration targets or specialist findings** remain OPEN after standard parameter tuning:

```json
{pivotal_json}
```

**DO NOT merely re-run the same optimizer or widen observation noise.** If a quantity that directly drives the primary policy answer cannot be fitted by the current model, the modeling problem itself is mis-framed or missing an empirical anchor. While the holdout remains **physically sealed (`holdout_looks = 0`)**, diagnose and resolve the root cause across these three levels:
1. **Observation Operator & Denominator Reconciliation:** Check whether the model output being compared against the empirical target uses the exact same definition, pooling rule (e.g., pooled vs single-stratum detection, crude vs adjusted rates, conditional vs marginal prevalence), population denominator, and observation window as the source table in `data_collected/`.
2. **Dropped or Contradictory Empirical Anchors:** Check whether empirical surveys, age-stratified profiles, or trial arms already saved in `data_collected/` were withheld from the calibration likelihood and now contradict the fitted scale/FOI/attribution. Bring valid pre-holdout empirical anchors directly into the joint likelihood rather than leaving them outside to fail post-hoc.
3. **Model Structure / Engine-Skeleton Replacement vs True Non-Identifiability:** Check whether a structural assumption, outcome-conditioned shock/reset noise sponge, fixed parameter, or tight prior is preventing the engine from matching the pivotal target in unconditioned free run. **You are explicitly authorized to replace a broken dynamic engine skeleton (e.g., swapping a shock-reset renewal process for a clean unconditioned compartmental/ODE engine)** rather than incrementally patching parameters on a failing skeleton. If a quantity is mathematically non-identifiable from all available training data, document a quantitative identifiability proof (likelihood profile / prior-to-posterior contraction) in `output/calibration.json` so the independent reviewer can verify `data_non_identifiable` (`evidence_limited`).

Re-run calibration cleanly (<= 2 focused cycles), regenerate `output/calibration.json`, `output/calibration_fit.csv`, `output/pivotal_target_checks.json` (if declared), `output/fig1_data_and_fit.png`, and `output/fig2_model_credibility.png`, and verify that every closed finding is directly evidenced in the revised artifacts.
**HEADLESS EXECUTION RULE:** Never use `run_in_background` or `&` to leave calibration/mode searches running when ending your turn — in non-interactive mode, ending your turn immediately kills all background jobs and causes rollback against stale outputs! Run calibration synchronously in the foreground (or wait inside the same turn until every process exits) and confirm `output/calibration.json` is freshly written before your final reply. Never run broad `pkill python` / `pkill -x python3` / `killall python3` (always terminate only explicit child PIDs you launched).
"""

CAL_VISUAL_CRITIC_PROMPT = """You are an independent, cross-family **Multimodal Calibration & Visual Fit Auditor** inspecting a completed Stage-2a calibration. You are strictly **READ-ONLY** — do NOT edit any files.

## Original Policy Commission
{instruction}

## Automated Calibration Gate Summary
```json
{verify_json}
```

## Your Audit Mandate (Visual + Quantitative)
1. **LOOK DIRECTLY at the attached calibration plot image(s)** (`output/fig1_data_and_fit.png`, `output/fig2_model_credibility.png`, or calibration PNGs).
2. Inspect `output/calibration_fit.csv`, `output/calibration.json`, `output/pivotal_target_checks.json` (if present), and the calibration/dynamics code in `model/`.
3. Flag a `HIGH` issue ONLY for concrete, fixable defects — explicitly classifying `decision_impact` (`"pivotal_direction"` if the defect could flip policy ranking/threshold/sign, `"pivotal_magnitude"` if it shifts exact point estimates/ICERs/CIs while sensitivity bounds keep the directional sign intact, or `"non_pivotal"`), `defect_scope` (`"data_or_denominator"` vs `"model_or_policy"` — never blanket-tag pure `empirical_forensic` raw-data claims for a `model_or_policy` defect), and `root_cause` (`"fixable_formulation_or_data"` vs `"data_non_identifiable"`):
   - **Visual flat-line, filtered-vs-free-run masking, rolling-origin zero-collapse, or boundary explosion**: modeled curve misses major empirical peaks/waves, a one-step-ahead filtered curve masks an over-damped free-run trajectory, rolling-origin forecasts collapse toward zero (`<=10%` of observed) or explode `>100x`, or predictions flat-line/explode abruptly at the train/holdout split (sign of retroactive era-switch overfitting).
   - **Noise-sponge masking**: huge predictive interval hiding a bad mean trajectory.
   - **Implausible/wall-pinned scale**: calibrated parameters stuck at prior walls or physically absurd vs empirical ranges.
   - **Worst-slice spatial/subgroup collapse or illegible eye-chart**: pooled metrics look good while key subnational strata, secondary surveillance streams, or age groups fail badly, or >4 dense panels / raw `snake_case` slugs obscure visual verification.

Return `"verdict": "PASS"` if the visual and quantitative fit is genuinely credible. Respond ONLY with valid JSON (max 3 `HIGH` issues):
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence blunt visual + statistical calibration assessment>",
  "critical_issues": [
    {{
      "id": "CAL-01",
      "axis": "calibration_fit | visual_fit | uncertainty_uq",
      "severity": "HIGH",
      "decision_impact": "pivotal_direction | pivotal_magnitude | non_pivotal",
      "defect_scope": "data_or_denominator | model_or_policy",
      "root_cause": "fixable_formulation_or_data | data_non_identifiable",
      "affected_claims": ["<directly_impacted_claim_id>"],
      "claim_links": {{"<directly_impacted_claim_id>": "<1-phrase mechanism link>"}},
      "claim": "<specific factual defect observed in the plot/CSV/code>",
      "evidence": "<exact numbers/periods/file lines>",
      "fix": "<concrete mechanistic or statistical fix>"
    }}
  ]
}}
```
"""

STAGE2A_MECH_CRITIC_PROMPT = """You are an independent, cross-family **Pre-Policy Mechanistic & External-Benchmark Auditor** (Stage 2a.5). You are strictly **READ-ONLY** — do NOT edit any files.

## Original Policy Commission
{instruction}

## Automated Calibration Gate Summary
```json
{verify_json}
```

## Your Audit Mandate (Inspect `model/*.py`, `decision_contract.yaml`, `output/calibration.json`, `output/calibration_fit.csv`)
Before expensive Stage-2b policy runs are locked in, audit the **scientific model structure and external benchmark fidelity**:
1. **Missing Core Mechanisms, Post-Simulation Rescaling & Structural Shortcuts:** Does the model omit a decision-critical mechanism (e.g., transmission/herd feedback vs purely exogenous forcing, explicit subclinical/asymptomatic reservoir, waning/rebound dynamics, risk-network heterogeneity, or fine enough temporal/age resolution for the intervention schedule), **apply post-simulation age/stratum scaling adjustments to mask a reversed dynamical gradient in plots/exports**, or **force status-quo incidence while swapping intervention cohorts post-hoc** instead of simulating counterfactual transmission endogenously?
2. **External Trial & Real-World Benchmark Replay:** Are declared clinical trial endpoints (short- and long-horizon waning, rebound at high exposure, real-world mortality/effectiveness benchmarks) actually replayed through the simulation engine, and do they match published CIs within reasonable tolerance without silent efficacy distortion?
3. **Zero-Leakage Holdout, Conservation & Biological Plausibility:** Does any holdout data leak into the train-only fit? Are calibrated biological/epidemiological parameters drifting far outside established ranges merely to absorb misspecified dynamics? Do long-run demographic/susceptible inflows conserve mass consistently with realistic baseline incidence and outbreak risk (never letting unprotected cohorts accumulate silently behind dormant pools so projected baseline burden or outbreak risk collapses implausibly low)?
4. **Likelihood Granularity, Pre-Calibration, Process Noise & Regime-Contrast Collapse:** Did the model needlessly aggregate fine subnational/seasonal raw incidence available in `data_collected/` into coarse national/annual totals, calibrate to cumulative counts instead of raw incidence, ignore strong training residual autocorrelation (`|lag1_r| >= 0.80`), skip `prior_predictive_check` / `synthetic_recovery_check`, or let declared contrasting regimes / competing hypotheses (e.g., fast vs slow waning, contrasting modes of action, or structural alternatives) silently collapse onto nearly indistinguishable curves/half-lives?
5. **Source-to-estimand alignment, pivotal targets, and identifiability:** Trace each relevant `claim_evidence` and `pivotal_targets` entry (and `output/pivotal_target_checks.json`, if present) from the source table and denominator to the actual likelihood or benchmark path. Flag any missed or distorted pivotal target with `decision_impact: "pivotal_direction"` (if ranking/sign can flip) or `"pivotal_magnitude"` (if only exact magnitude shifts), `defect_scope: "data_or_denominator"` or `"model_or_policy"`, naming ONLY the directly affected `affected_claims` (+ `claim_links` when tagging >= 2 claims) and distinguishing `fixable_formulation_or_data` from `data_non_identifiable`.

Be disciplined: raise `HIGH` issues ONLY for concrete structural, mechanistic, or benchmark-replay defects that are far cheaper to fix NOW before Stage 2b (max 3 highest-impact `HIGH` issues). Return `"verdict": "PASS"` if the physics and benchmarks are solid. Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-sentence mechanistic & benchmark verdict>",
  "critical_issues": [
    {{
      "id": "MECH-01",
      "axis": "model_structure | benchmark_replay | holdout_integrity",
      "severity": "HIGH",
      "decision_impact": "pivotal_direction | pivotal_magnitude | non_pivotal",
      "defect_scope": "data_or_denominator | model_or_policy",
      "root_cause": "fixable_formulation_or_data | data_non_identifiable",
      "affected_claims": ["<directly_impacted_claim_id>"],
      "claim_links": {{"<directly_impacted_claim_id>": "<1-phrase mechanism link>"}},
      "claim": "<specific mechanistic or benchmark defect>",
      "evidence": "<exact file:line, equation, or benchmark numbers>",
      "fix": "<concrete structural/equation fix before Stage 2b>"
    }}
  ]
}}
```
"""

STAGE2B_PROMPT = """Execute **Stage 2b (Policy Analysis, Sensitivity, Clean-Room Offline `reproduce.py`, Figures & Executive Report)** using the Stage-2a calibration and `decision_contract.yaml`. Honor the claim triage supplied by the harness:
- For any primary claim marked **Insufficient fit**, keep its numbers strictly quarantined as exploratory sensitivity only and NEVER present them as a supported policy recommendation.
- For any primary claim marked **Directional finding only (magnitude caveated)**, issue the robust directional conclusion clearly alongside its sensitivity bounds while explicitly caveating exact point-estimate/ICER precision.
- For any primary claim marked **Evidence-limited** (or any `pivotal_targets` item with `identifiable_from_data: false`), run a mandatory sensitivity / mechanism-fork envelope spanning the full plausible range of the unidentifiable quantity and report explicitly whether the policy ranking is invariant across that range or where it flips.
- Deliver full supported policy analysis for all independent passing claims.

## Stage 2b Requirements
1. **Complete Policy & Economic Decision Surface (`output/scenarios.csv`, `output/sensitivity.json`)**:
   - **Like-for-Like Policy Attribution & Common-Budget Discipline:** Keep comparator clinical backbones **100% symmetric** across EVERY expansion arm (NEVER mix a high-risk backbone switch into one expansion arm while keeping the old standard of care in a competing expansion arm!). NEVER claim one modality/strategy beats another solely by comparing programs at wildly different budgets or scales without an explicit **equal-budget / cap-feasible comparison**, and ensure your headline recommendation strictly matches the cap-feasible optimal strategy under every commissioned annual budget cap (never recommending "targeted" in prose while the cap-feasible fixed arm picks "universal"!). Reserve an **equal-efficacy base case** strictly for *same-class, same-mechanism* products lacking head-to-head trials; whenever comparators are distinct clinical modalities with separate Phase 3 efficacy trials (e.g., distinct delivery routes, target populations, or waning curves), model each modality using its own trial-anchored efficacy curve in the primary base case (and test equal-efficacy only as a sensitivity check!).
   - Call `v3.lib.cea` (`efficiency_frontier`, `paired_psa_summary`, `budget_feasible_strategies`, `price_threshold_1d`, `optimal_strategy_grid_2d`) directly (NEVER hand-roll custom dominance logic!) for exact strict + extended dominance frontiers, paired CEAC/CEAF, EVPI, quadrant probabilities, undiscounted annual cash flows + chance-constrained budget caps, and 1D/2D break-even price surfaces. Whenever an annual budget cap binds, report BOTH the unconstrained frontier AND the cap-feasible optimal strategy / phased portfolio (checking whether a lower-cost or sequentially targeted option beats status quo inside the cap rather than stopping at "infeasible").
   - Evaluate EVERY requested comparator, perspective, horizon, `0%/3%/5%` discount-rate sensitivity (with lifetime discounted YLLs when mortality drives DALYs/QALYs), **EVERY item in `decision_contract.yaml::required_deliverables`** (including every secondary sensitivity fork, co-circulating variant/sub-analysis, and surveillance confirmation window — NEVER silently omit or merely "disclose as not implemented" a commissioned ask!), and sweep all `prior_dominated` parameters across their full plausible range. Use **`>= 100` unique paired posterior draws** in EVERY probabilistic sensitivity / PSA / EVPPI block (NEVER 4-draw or 12-draw Monte Carlo sweeps or repeated-draw fakes!).
   - For an affine unit-price sweep under a probabilistic annual budget cap, use `v3.lib.cea.annual_budget_price_ceiling` with paired draw-by-year spend and eligible units. Build the eligible units from the exact policy arm, keep them fixed across pricing evaluations, and label deterministic scenario stress tests separately from posterior probabilities.
   - **Honest Single-Survivor vs Multi-Model Reporting & Scale Concordance:** Check `ensemble_mode` from `v3.lib.ensemble.bayesian_stacking_weights` (`"single_survivor_k1"`, `"dominant_single_member"`, or `"multi_model_ensemble"`). Record `ensemble_mode` in `output/answer.json` and NEVER label a `K=1` single survivor as a "multi-model ensemble" without explicit disclosure of `effective_n_models`. When `K >= 2` qualified models diverge markedly on absolute scale (`v3.lib.ensemble.scale_concordance_summary`), lead with scale-invariant relative contrasts and show both stacked and equal-weight LOP envelopes explicitly. Verify currency/PPP conversion ratios are winsorized against hyperinflation/rebase outliers (`PPP/USD` must be economically coherent!) and averted burden never exceeds comparator baseline burden.
   - **Locked Holdout Audit Honesty:** When `output/holdout_seal_audit.json` exists, read `holdout_looks` and `seal_status` dynamically (NEVER hardcode `holdout_looks = 1`, NEVER hardcode `"scored once"` / `"single-look"` in `report.md`, `output/publication_brief.md`, or `model/reproduce.py` docstrings/logs when `holdout_looks > 1` or `pre_unlock_seal_status != "sealed"`!), score the frozen pre-holdout model cleanly on the unlocked holdout without post-holdout re-tuning, and ensure `model/reproduce.py`'s module docstring accurately matches `report.md` on which datasets entered calibration vs holdout.
   - **Absorbing-Endpoint & One-Way Sensitivity Guardrails:**
     - Whenever evaluating an elimination, interruption, or certification endpoint, NEVER convert a single zero-count or low-count period directly into permanent zero-burden tail savings — simulate the full multi-period confirmation/surveillance window (including silent-rebound / re-importation risk) through the dynamical engine.
     - In any one-way biological-efficacy sensitivity sweep, vary ONLY the efficacy parameter — never co-vary coverage, dose volume, or program costs in the same sweep.
   - **Strict Numeric & Naming Invariants in `output/scenarios.csv` (`scenario,metric,perspective,point,ci_low,ci_high`)**:
     - Zero `NaN`/`Inf`; strict `ci_low <= point <= ci_high` on EVERY row; never `[0, 0]` quantiles on binary indicators.
     - Absolute burden/count/dose/cost rows MUST be strictly `>= 0` on `point`, `ci_low`, AND `ci_high`.
     - Keep standard positive impact metric names (`cases_averted`, `deaths_averted`, `dalys_averted`, `qalys_gained`, `icer`) when impact is strictly positive; reserve explicit signed prefixes (`net_...` or `incremental_...`, e.g., `net_hospitalizations_change`, `incremental_cost_usd`) for metrics that can legitimately take negative values in some draws or arms (NEVER place negative values inside plain unsigned burden-named columns!).
2. **Clean-Room Offline Reproduction (`model/reproduce.py`)**:
   - `model/reproduce.py` MUST honor `DMB_DATA_DIR` and `DMB_OUT_DIR`, make ZERO network calls, use fixed RNG seeds, and run **end-to-end from `.py` source files + `DMB_DATA_DIR` ALONE into a brand-new EMPTY `DMB_OUT_DIR`** with ZERO reliance on pre-saved `.pkl`/`.npz` caches OR pre-existing output files — freshly regenerating **`calibration.json`, `calibration_fit.csv` (full train+holdout rows), `scenarios.csv`, `sensitivity.json`, and `answer.json`** in **<= 180 seconds** (hard verifier cap `300s`).
   - **NEVER test `model/reproduce.py` with `DMB_OUT_DIR=output/` in-place after holdout unlock** (that clobbers frozen Stage-2a posterior state files and bumps `holdout_looks`!) — always test it against a temporary folder (e.g. `DMB_OUT_DIR=/tmp/repro_check`).
   - Keep core mechanistic dynamics, calibration likelihood, and health-system/societal costing directly inspectable in `model/reproduce.py` (avoid hiding core formulas behind thin wrapper imports) so any standalone auditor reading `model/reproduce.py` can trace every equation end-to-end.
   - Note: the exit verifier copies ONLY `.py` files into a clean temporary directory and runs `reproduce.py` into an **empty** `DMB_OUT_DIR`; any cached-pickle shortcut or skipped calibration regeneration will hard-fail!
3. **Strict Deliverable Schemas & Programmatic Working Report (`output/`)**:
   - **Upfront Compact Data Forensics Ledger in `output/report.md`:** Immediately after the Executive Summary (Section 1.5 / early Section 2, inside the first ~6,000 characters), include a **tight, high-density `1.5–2.0 KB` Data Forensics, Contradictions & Vintage Reconciliation Table** distilled verbatim from Stage 1's `data_collected/data_forensics.md` (covering overlapping stream gaps, expansion/denominator ratios, abrupt disruption/trough decisions, source vintages, and exact empirical trial ranges) — keeping it concise so later calibration/policy sections stay prominent!
   - `output/model_spec.yaml`: MUST include all commission-requested top-level fields (e.g., `geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `assumptions`, `limitations`) AND all 8 structured slots with clean types: `model_type`/`paradigm` (non-empty string), `population`/`target_population` (mapping/string), `compartments` (**non-empty YAML list**), `parameters` (mapping/list whose calibrated posterior medians match `calibration.json` verbatim!), `interventions`/`comparators` (list/mapping), `time_horizon` (mapping/string), `outcomes`/`primary_outcomes` (**non-empty YAML list**), and `calibration` (mapping). Quote any ISO date strings (e.g., `"2025-12-31"`) so strict JSON serializers never encounter bare YAML date objects.
   - `output/bibliography.json`: use `v3.lib.acquire.write_bibliography(...)` (`papers` list `>= 3` verifiable primary sources including BOTH recent surveillance/cost studies AND foundational trial/biological anchor papers + `parameters` list with numeric `value` in natural decimal units, `units`, and `source`, including key baseline demographic/coverage/programmatic anchors from `data_collected/`), and cite key bibliography entries inline in `output/report.md`.
   - `output/claim_provenance.json`: machine-checked provenance ledger (`{{"claims": {{<claim_id>: {{"claim_type": "...", "data_refs": [...], "bib_refs": [...], "output_refs": [...], "assumptions": [...]}}}}}}`) covering EVERY `primary_claims` ID in `decision_contract.yaml` — every `data_refs` file MUST exist in `data_collected/manifest.json`, every `bib_refs` entry MUST resolve to `output/bibliography.json` (DOI/PMID/PMCID/URL/author-year), every `output_refs` entry MUST point to an existing `output/` file/metric, and every claim MUST have at least one verified empirical origin (`data_refs` or `bib_refs`). Render a compact **Claim Provenance Ledger** table summarizing these exact origins in `output/report.md`.
   - `output/answer.json`: clear recommendation + concise headline numbers (`scalar_outputs` using consistent `<scenario>_<metric>` keys matching scenario names in `scenarios.csv` — keep `scalar_outputs` crisp at `~15–40` headline decision numbers actually cited in `report.md`, and place any bulky secondary/stratum/diagnostic numeric breakdowns under `auxiliary_outputs` or `output/sensitivity.json`!). Include key retrieved baseline demographic/coverage/programmatic anchors inside `output/calibration.json['empirical_benchmarks']`. **Every numeric headline scalar in `answer.json` (`scalar_outputs` & top-level headline blocks, >=90%) MUST appear verbatim (or cleanly unit-scaled) in `output/report.md`!**
   - Generate `>= 3` crisp, legible PNG figures (using `v3.lib.plots.apply_pub_style()`) and build key tables in `output/report.md` programmatically from CSV/JSON outputs (~25-55 KB).
"""

STAGE3_REPAIR_PROMPT = """The automated deterministic exit verifier (`v3.verifier`) reported the following issues:

```json
{verify_json}
```

Fix EVERY item in `hard_failures` (and substantive `warnings`) directly in `model/` and `output/`.
- Ensure `model/reproduce.py` runs cleanly in a **zero-cache clean room** (from `.py` files + `DMB_DATA_DIR` alone) within `<= 300s` and matches `output/scenarios.csv` within 5%.
- Ensure `output/model_spec.yaml` has all 8 slots with valid types (`compartments` & `outcomes` as YAML lists) and posterior medians matching `output/calibration.json`.
- Ensure >=90% of numeric headline scalars across `output/answer.json` appear verbatim in `output/report.md`.
"""

SPEC_MATH_PROMPT = """You are **Specialist Auditor 1: Equations, Dynamics, Sampler & Comparator Code Auditor**. Strictly READ-ONLY — do NOT edit any files.
Do NOT read `output/report.md` — audit ONLY the executed Python code (`model/*.py`), `decision_contract.yaml`, `output/calibration.json`, and the prose-free study ledger (`{ledger_path}`).

## Policy Commission
{instruction}

## Automated Verification Summary
```json
{verify_json}
```

## Narrow Audit Mandate (Inspect `model/*.py` line-by-line)
Hunt specifically for **silent code, mathematical, and statistical bugs**:
1. **Time indexing, masks, compartment/lineage scope, units & conservative transition equations** (wrong origin `T0`, disabled masks, sign/unit errors, non-conservative solver mass creation before normalization, flat constant outputs, impossible efficacy `>100%`; for EVERY risk-group, age-band, geographic, serotype, or resistant/imported-lineage modifier, verify the mask applies ONLY to the exact documented compartment/subgroup/lineage and never leaks onto broader states sharing a flag or erases downstream cohort effects).
2. **Calibration / Bayesian sampler correctness** (proposal-density mismatch, boundary clipping bias, holdout leakage, algebraic vs simulated trial replay, decoupled calibration/holdout/policy sub-models or `S0 = observed` counterfactual baseline inversion when historical intervention existed, calibrated biological parameters drifting outside plausible ranges, or narrow bootstrap-of-means CIs / `<100`-draw probabilistic sweeps masking wide PSA uncertainty).
3. **Comparator, Portfolio-Nesting & Sensitivity-Branch Symmetry** (intervention arm silently altering re-linkage, background coverage, or shared clinical care compared to baseline; nested/phased portfolios failing to inherit parent levers or toggling phase flags on the wrong period; secondary/sensitivity branches failing to truncate horizons or rescale reference denominators consistently with numerator outputs).

Return `"verdict": "PASS"` if there are NO genuine `HIGH` code/math/sampler defects. Respond ONLY with valid JSON (max 3 highest-impact `HIGH` issues):
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence code/math verdict>",
  "critical_issues": [
    {{
      "id": "M-01",
      "severity": "HIGH",
      "axis": "math_sampler",
      "claim": "<specific verified bug>",
      "evidence": "<exact file:line and formula/value>",
      "fix": "<concise concrete code fix>"
    }}
  ]
}}
```
"""

SPEC_VISUAL_CAL_PROMPT = """You are **Specialist Auditor 2: Multimodal Visual Figure & Calibration Forensics Auditor**. Strictly READ-ONLY — do NOT edit any files.
Do NOT read `output/report.md` — inspect ALL attached PNG images (`output/*.png`) plus `output/calibration_fit.csv`, `output/calibration.json`, and `{ledger_path}`.

## Policy Commission
{instruction}

## Automated Verification Summary
```json
{verify_json}
```

## Narrow Audit Mandate
1. **Calibration & Holdout Fidelity (`HIGH`):** Check `calibration_fit.csv` AND `fig1*.png` for flat-line/over-damped fits, amplitude collapse, noise-sponge PIs (`>12x`), wall-pinning, opposite-sign trends, or degenerate/exploding PIs.
2. **Chart Legibility & Visual Craft (`MEDIUM`):** Inspect EVERY attached PNG for crushed data regions, clipped axis labels/annotations, overlapping text/legends, broken matplotlib `$` math-mode rendering, or misleading outcome plots.

Return `"verdict": "PASS"` if calibration is credible and charts have no serious defects (still list genuine `MEDIUM` visual polish bugs). Respond ONLY with valid JSON (max 2 `HIGH` + max 3 `MEDIUM` issues):
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence visual + calibration verdict>",
  "critical_issues": [
    {{
      "id": "V-01",
      "severity": "HIGH" | "MEDIUM",
      "axis": "calibration_visual | chart_craft",
      "claim": "<specific verified visual or calibration defect>",
      "evidence": "<exact figure filename / stream / numbers>",
      "fix": "<concise concrete fix>"
    }}
  ]
}}
```
"""

SPEC_POLICY_PROSE_PROMPT = """You are **Specialist Auditor 3: Economic Decision, Budget-Cap & Code-vs-Prose Integrity Auditor**. Strictly READ-ONLY — do NOT edit any files.
Inspect `output/scenarios.csv`, `output/sensitivity.json`, `output/answer.json`, `output/model_spec.yaml`, and `output/report.md` (check `model/*.py` only to verify disputed calculations).

## Policy Commission
{instruction}

## Automated Verification Summary
```json
{verify_json}
```

## Narrow Audit Mandate
1. **Budget Caps, Like-for-Like Attribution & Economic Frontier Integrity (`HIGH`):** Verify annual budget caps are enforced per year (not decade averages), every expansion arm shares the exact same clinical backbone (no asymmetric backbone switches confounding arm comparisons), modality rankings are tested at comparable/cap-feasible budgets (not unequal-spend distortions), the headline recommendation matches the cap-feasible optimal arm, price ceilings account for competing comparators and caps, dominance/extended dominance is accurate (`v3.lib.cea.efficiency_frontier`), and horizons/perspectives/discount-rate sensitivities match the commission.
2. **Code-vs-Prose, Arm-Eligibility Parity, Deliverable Completeness & Cross-Artifact Integrity (`HIGH`):** Catch direct contradictions across `report.md`, `model_spec.yaml`, `scenarios.csv`, `sensitivity.json`, `answer.json`, and `model/*.py` (mismatched volumes/costs/posteriors, **`model/reproduce.py` header/docstring holdout claims contradicting `report.md`**, `K=1` models mislabeled as "multi-model ensembles", extreme currency/PPP conversion artifacts like un-winsorized FX outliers, **arm target-age / catch-up-band / dosing-schedule descriptions in report tables contradicting the actual arm specification code**, false coverage or false "untouched/sealed holdout" claims when development looks occurred or `seal_status == "unsealed"`, silently omitted secondary forks/deliverables from `decision_contract.yaml::required_deliverables`, or confounded one-way sweeps that co-vary costs with efficacy).

Return `"verdict": "PASS"` if economic logic and cross-artifact consistency are sound. Respond ONLY with valid JSON (max 2 highest-impact `HIGH` issues):
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence policy + prose verdict>",
  "critical_issues": [
    {{
      "id": "P-01",
      "severity": "HIGH",
      "axis": "policy_budget | code_vs_prose",
      "claim": "<specific verified defect>",
      "evidence": "<exact file/table/number contradiction>",
      "fix": "<concise concrete fix>"
    }}
  ]
}}
```
"""

STAGE4_REPAIR_PROMPT = """Three independent cross-family specialist auditors (Equations/Sampler, Multimodal Visual/Calibration, and Policy/Prose) surfaced these prioritized defects:

```json
{critique_json}
```

Address EVERY valid `HIGH` scientific defect AND every listed `MEDIUM` chart-craft fix via **targeted, surgical edits** (do NOT rewrite the entire pipeline from scratch — finish cleanly and re-run `model/reproduce.py`):
1. Fix the underlying equations, calibration, comparator symmetry, or economic/budget logic in `model/`.
2. Fix listed chart-craft defects directly in plotting code so `reproduce.py` regenerates clean figures.
3. Re-run `python3 model/reproduce.py` end-to-end (no cache shortcuts) so all outputs in `output/` are fresh and reproducible offline.
4. Synchronize `output/model_spec.yaml`, `output/answer.json`, and `output/report.md` verbatim.
"""

CRITIC_SIGNOFF_PROMPT = """You are conducting a fast, focused **READ-ONLY Post-Repair Sign-Off Audit** — do NOT edit any files.

Prior cross-family audit flagged:
```json
{prior_critique_json}
```

The builder applied repairs and re-passed `v3.verifier`:
```json
{verify_json}
```

Do a surgical check (inspect changed model functions, `output/model_spec.yaml`, `output/scenarios.csv`, `output/sensitivity.json`, `output/answer.json`, and `output/report.md`):
1. Were the prior `HIGH` fixes genuinely implemented in `model/` (not papered over)?
2. Did ANY new code-vs-prose or cross-file contradiction (`report.md` vs `model_spec.yaml` vs `answer.json`) creep in?
3. **Secondary-Arm, Portfolio-Nesting & Sensitivity-Code Parity (CRITICAL):** Explicitly inspect the code branches in `model/*.py` for EVERY secondary arm, phased/nested portfolio, standalone sensitivity hypothesis, and horizon/scale sensitivity against how `output/report.md` describes them:
   - *Portfolio nesting & phase timing:* verify claimed parent→child arm inheritance and phase onset flags actually hold in code (no dropped parent levers or mis-timed phase triggers).
   - *Horizon truncation & scale/reference parity:* verify shorter-horizon or rescaled sensitivities truncate or rescale **both** numerator outcomes AND reference/baseline denominators consistently (never comparing a rescaled projection against an unscaled latent baseline, or exporting full-horizon totals inside a short-horizon sensitivity).
   - *Arm-eligibility & schedule table parity:* verify EVERY arm's target age/group eligibility, catch-up age band, dosing interval, and delivery timing stated in `output/report.md` tables/prose matches the exact arm specification code in `model/*.py`.
   - *Headline sign parity:* verify summary statements ("all alternatives positive NMB", "cost-saving") match the exact signs of EVERY arm in `output/scenarios.csv`.

Return `"verdict": "PASS"` unless there is a concrete, verified `HIGH` contradiction or unfixed critical defect (max 3 items). Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<1-2 sentence sign-off verdict>",
  "critical_issues": [
    {{
      "id": "SO-01",
      "axis": "code_vs_prose | policy_utility | model_structure | uncertainty_uq | data_forensics",
      "severity": "HIGH",
      "claim": "<specific verified contradiction or unfixed defect>",
      "evidence": "<exact file/line/number>",
      "fix": "<concise targeted fix>"
    }}
  ]
}}
```
"""

STAGE4B_SYNC_PROMPT = """The post-repair cross-family sign-off check found remaining high-severity contradictions:

```json
{signoff_json}
```

Apply the minimal, exact fixes in `model/` and `output/`, re-run `python3 model/reproduce.py` if any model or artifact file changed, and ensure `model_spec.yaml`, `report.md`, `answer.json`, and `scenarios.csv` match verbatim.
"""

STAGE5_PUBLISH_PROMPT = """Your scientific analysis, code, figures, and working technical dossier (`output/report.md`) are now **LOCKED**. Use the credibility and review scope supplied by the harness when stating conclusions.

Execute **Stage 5 (Read-Only Human Publication Layer)** — write **ONLY ONE NEW FILE**: `output/publication_brief.md`.

**ABSOLUTE READ-ONLY CONSTRAINT ON LOCKED ARTIFACTS:**
- Do **NOT** create, edit, overwrite, or re-run ANY file in `model/`, `data_collected/`, or any existing file in `output/` (`report.md`, `answer.json`, `model_spec.yaml`, `scenarios.csv`, `calibration*`, `sensitivity.json`, `bibliography.json`, `*.png`). Only write `output/publication_brief.md`!

## Target Format: Progressive-Confidence IMRaD & Policy Brief (`output/publication_brief.md`)
Transform the locked evidence bundle into a crisp, authoritative, human-readable manuscript (~20-35 KB) organized as a **Progressive 5-Step Confidence Ladder** so a skeptical scientific decision-maker builds understanding and trust layer-by-layer (Reality → Biology → Calibration Trust → Epidemiology → Economics):

1. **Title & Concise Executive Summary (~200-250 words):** Four bold subsections — *Policy Question*, *Credibility Scope* (1-2 blunt sentences separating what the model supports with **High Confidence** vs what remains **Indicative / Low Confidence**), *Principal Findings*, and *Recommendation & Binding Conditions*. Plain English ONLY — ZERO `snake_case` slugs, ZERO raw Python dicts, proper commas and units on every number.
2. **1. The Empirical Reality & Data Forensics (Reality First — Before Any Model Curve):**
   - Present the verified historical surveillance, demographic, spatial, and programmatic record FIRST so the reader understands the real-world tension before seeing a single model line.
   - Include one compact **Data & Forensics Summary Table** showing primary streams, anomalies/truncations resolved, and what data were strictly held out for out-of-sample testing.
3. **2. Model Mechanism & Biological Grounding (Prove the Engine Obeys Known Biology):**
   - Plain-English explanation of the model compartments, heterogeneity, transmission/progression feedback, and intervention levers (keeping shared clinical backbones explicit).
   - One compact **Parameter Provenance Table** clearly separating *Anchored Biology/Trials*, *Fitted Parameters*, and *Assumed Intervention Effect Sizes*.
   - Summarize out-of-fit clinical/empirical benchmark replays (`![Caption](fig2_model_credibility.png)` or benchmark panel), stating clearly where the engine passes vs misses known biology.
4. **3. Calibration, Out-of-Sample Stress Test & Credibility Verdict (Earn — or Bound — Trust Explicitly):**
   - Walk step-by-step from in-sample historical fit (`![Caption](fig1_data_and_fit.png)`) → spatial/secondary-stream fit → rolling-origin out-of-sample stress test → final holdout test → prior-to-posterior identifiability.
   - **Mandatory Credibility Gate & Claim Provenance Table (before any counterfactual table!):** Close Section 3 with a concise table mapping EVERY primary claim (`output/claim_provenance.json`) to its **Verified Primary Origin** (manifest dataset / verified citation), **Credibility Scope** (*High Confidence*, *Directional Only — Magnitude Caveated*, *Evidence-Limited*, or *Insufficient Fit / Exploratory*), and key binding assumptions.
5. **4. Epidemiological Counterfactuals (Mechanisms & Health Impact Before Dollars):**
   - Present how each strategy moves transmission, cases, deaths, and elimination/target endpoints across competing hypotheses (`![Caption](fig3_....png)`), explaining *mechanistically why* the leading lever outperforms alternatives before introducing costs or discounting.
6. **5. Economic Decision, Fiscal Feasibility & What Flips the Recommendation:**
   - Now translate health impact into efficiency frontier, 1 compact **Executive Decision Table** (max 6-7 crisp columns), annual cash-flow feasibility against budget caps, CE Plane / CEAC / cash-flow figures, structural EVPI, and a concise **"What Flips the Decision?"** table.
7. **6. Limitations, 12–24 Month Monitoring Triggers & Verified References:** Candid appraisal of binding uncertainties, highest-value empirical studies (EVPI), a concise **12–24 Month Prospective Monitoring & Decision-Pivot Table** (3–5 concrete observable indicators — e.g., surveillance incidence thresholds, coverage shortfalls, price or trial readouts — with explicit quantitative triggers that would revise or flip the recommended policy), and a clean numbered bibliography with verified authors, year, title, journal, and DOI/PMID.
8. **Technical Appendix:** Full calibrated parameter table (prior vs posterior median/95% CrI + contraction), full calibration fit summary, and clean-room offline reproducibility provenance (`model/reproduce.py`).

Every single number in `output/publication_brief.md` MUST trace strictly to the locked artifacts. Report the exact `holdout_looks` and `seal_status` from `output/holdout_seal_audit.json` (if present) and NEVER write "scored once" or "single-look holdout" when `holdout_looks > 1` or `pre_unlock_seal_status != "sealed"`.
"""

DEEP_STAGE1_ADDENDUM = """

## Deep Research Mode Addendum — Competing Structural Hypotheses (`competing_hypotheses`)
In `decision_contract.yaml`, explicitly declare a `competing_hypotheses` list of **2 genuinely distinct mechanistic model architectures (`H1` and `H2`, optionally `H3`)** that test the biggest structural uncertainty in the commission (for example: alternative waning/rebound physics, endogenous behavioral/programmatic feedback vs exogenous shock structure, or alternative mixing/coupling topologies).
- **Structural admissibility rule:** EVERY competing hypothesis (`H1` AND `H2`) MUST retain the commission's core structural requirements (e.g., risk/access heterogeneity, stochasticity, subnational structure when relevant). Do NOT make `H2` a stripped-down homogeneous null model that omits required mechanisms and risks absorbing 100% stacking weight on coarse macro counts!
- Also declare a **strictly pre-holdout rolling-origin validation plan** (`rolling_origin_folds`) so stacking weights are learned ONLY on pre-holdout folds + external trial benchmarks — NEVER on the final holdout split!
"""

DEEP_STAGE2A_ADDENDUM = """

## Deep Research Mode Addendum — Multi-Hypothesis Bake-Off & Bayesian Stacking
1. Implement **BOTH competing hypotheses** as clean, modular engines (`model/hyp_1.py` and `model/hyp_2.py`, sharing common data loaders and trial-replay checks), ensuring BOTH retain core commission-required heterogeneity/stochastic mechanisms rather than pitting a full model against a stripped-down homogeneous null.
2. Calibrate EACH hypothesis independently with high ESS (`>= 1000` on the full training slice, `>= 100` on every rolling-origin fold, `rhat_max <= 1.05`) using `amis_imis(...)` with vectorized likelihood batches so calibration converges cleanly without premature truncation, and replay EVERY declared clinical trial / real-world benchmark through BOTH engines.
3. Compute **fold-ESS-gated Yao-Vehtari Bayesian stacking weights** using `v3.lib.ensemble.log_pred_from_intervals(..., df=5.0)` (heavy-tailed Student-t predictive density) and `v3.lib.ensemble.bayesian_stacking_weights(..., fold_ess=..., min_fold_ess=50.0, benchmark_pass_rates=...)` strictly from pre-holdout rolling-origin predictive log-densities (never letting degenerate `ESS < 50` folds force `1.0/0.0` collapse!), and record `ensemble_stacking` (weights, `regularized_weights`, `min_fold_ess_observed`, `stacking_reliability`, member LPDs, stacked LPD, `effective_n_models`, per-hypothesis trial benchmark replay) inside `output/calibration.json`. Plot H1, H2, and the stacked ensemble side-by-side on the pre-holdout training/rolling-origin trajectories in `output/fig1_data_and_fit.png` (do NOT touch the sealed final holdout during Stage 2a — score BOTH hypotheses and the stacked ensemble on the unlocked holdout once at Stage 2b!).
"""

DEEP_STAGE2A5_ADDENDUM = """

## Deep Research Mode Check (Competing Hypotheses & Stacking Integrity)
Also verify:
- Are `H1` and `H2` genuinely distinct structural mechanisms (not cosmetic parameter tweaks)?
- Were Bayesian stacking weights computed strictly on pre-holdout rolling-origin folds (zero final-holdout leakage)?
- Did BOTH hypotheses replay the external clinical/real-world benchmarks cleanly through their own simulation engines?
"""

DEEP_STAGE2B_ADDENDUM = """

## Deep Research Mode Addendum — Structural-Ensemble Policy Surface & Structural EVPI
1. First score BOTH individual hypotheses AND the frozen stacked structural ensemble on the unlocked final holdout split (recording the stacked ensemble as the primary metric name in `output/calibration_fit.csv` and updating `output/fig1_data_and_fit.png` with H1, H2, and stacked holdout trajectories). Then run paired PSA (`>= 400` draws per model) through EVERY positive-weight / admissible hypothesis (`w_k > 0`, so both `combine_ensemble_psa(...)` and equal-weight LOP concordance have complete member draw matrices; never omit a positive-weight hypothesis).
2. Combine the hypotheses using `v3.lib.ensemble.combine_ensemble_psa(...)` to produce:
   - The **stacked-ensemble** primary efficiency frontier, CEAC/CEAF, EVPI, budget-constrained allocations, and break-even price surfaces (saved as the primary rows in `output/scenarios.csv`);
   - Exact **Structural vs Parametric Variance Decomposition** (`structural_variance_share` vs `parametric_variance_share`) and **Value of Resolving Structural Uncertainty (`EVPI_structure`)**;
   - **Per-Hypothesis Decision Concordance, Equal-Weight LOP Concordance & Minimax-Regret Strategy** (explicitly showing whether `H1`, `H2`, and an equal-weight linear opinion pool `equal_weight_lop_optimal_strategy` / `lop_agrees_with_stacked` / `lop_regret_of_stacked_opt` agree with or flip the stacked winner, saved in `output/sensitivity.json` under `"structural_ensemble"` and reported clearly in `output/report.md`).
   - **Decouple Surveillance Stacking from Unobserved Intervention Mechanisms:** NEVER transfer pre-introduction historical surveillance Bayesian stacking weights onto unobserved post-introduction intervention mechanisms (e.g., infection-blocking vs disease-modifying action) or unresolved clinical-trial evidence disputes where historical surveillance carries zero direct signal. Evaluate those unobserved forks orthogonally via `v3.lib.ensemble.decoupled_mechanism_fork_summary(...)` and present both equal-weight and minimax-regret optima prominently alongside the stacked surveillance ensemble.
3. Ensure clean-room `model/reproduce.py` regenerates the complete multi-hypothesis ensemble offline without cached pickles within the time budget.
"""

DEEP_STAGE5_ADDENDUM = """

## Deep Research Mode Publication Note
Include a concise, plain-English **Structural Uncertainty & Competing-Model Comparison** subsection in Results/Discussion (with one compact table comparing `H1`, `H2`, and the Stacked Ensemble on pre-holdout stacking weight, final holdout accuracy, optimal strategy, structural variance share, structural EVPI, and minimax-regret choice).
"""

CLOUD_BURST_ADDENDUM = """

## Cloud Compute Burst (Active Coiled/Dask Cluster Detected)
A Coiled/Dask burst cluster is configured in your environment (`MA_COMPUTE_SCHEDULER` / `MA_COMPUTE_RESOURCE`).
- **Keep fast vectorized ODE models local** (do not burst sub-millisecond evaluations).
- **For compute-heavy simulations** (agent-based / microsimulation models, large spatial/age metapopulations, or heavy multi-hypothesis PSA/calibration sweeps where projected CPU time exceeds ~2 minutes):
  - Put a top-level worker function in `model/` (e.g., `model/sim.py::eval_batch(chunk)` returning JSON-serializable numbers/lists) and call `v3.lib.compute.burst_map("model/sim.py::eval_batch", chunks, run_dir=".", mode="auto")`.
  - For AMIS/IMIS calibration on heavy simulators, pass `loglik_fn_spec="model/sim.py::eval_loglik_chunk", run_dir="."` to `v3.lib.calib.amis_imis(...)` to fan out chunks across cluster workers automatically under the core-hour budget ledger.
  - Because `mode="auto"` falls back cleanly to local CPU when no cluster is attached, your `model/reproduce.py` will still execute cleanly offline.
"""

STAGE15_PHYSICS_MEMO_PROMPT = """Now execute **Stage 1.5 (Pre-Code Physics & Formulation Memo)** BEFORE writing any simulation code.

You have completed Stage 1 data acquisition, forensics (`data_collected/data_forensics.md`), and `decision_contract.yaml`. Do **NOT** write model code or evaluate holdout periods yet! Instead, think like a senior dynamical-systems epidemiologist and write a crisp, quantitative **`model/physics_memo.md`** (~120-200 lines) containing:

1. **Dynamical Signature Contract (Strictly on TRAINING Data ONLY — ZERO Holdout Peeking!):**
   - Quantify the exact empirical signatures any credible mechanistic engine MUST reproduce in **unconditioned free-run simulation** (NOT merely one-step-ahead filtered!):
     - Peak-to-trough amplitude ratio, periodicity/seasonality, wave timing, and active-wave variance;
     - Spatial, age, risk, or severity stratification signatures that drive policy targeting;
     - Documented exogenous disruptions/shocks (with observed dates/magnitudes — distinguishing real external shocks from endogenous susceptibility cycles);
     - External clinical trial, waning, rebound, or real-world effectiveness benchmarks and any **declared regime contrasts** (e.g., distinct waning speeds or modes of action — explicitly specifying how regimes will stay anchored and distinguishable rather than collapsing onto identical curves).
2. **Mathematical Failure Modes to Avoid:**
   - Explicitly diagnose the top 3 structural traps for this dataset (e.g., over-damped nonlinear transmission exponents that flatten free-run peaks while one-step filtering hides it; absorbing process stochasticity into inflated observation noise; dropping demographic/birth/immunity replenishment; or conflating reporting changes with true incidence).
   - You MAY consult general methodological/mathematical modeling literature (compartmental, renewal, stochastic, or observation-process formulations) while strictly honoring EVERY blinding, cutoff, and exclusion rule in `decision_contract.yaml`.
3. **Two Orthogonal Structural Modeling Charters (`Charter A` and `Charter B`):**
   - Specify TWO genuinely distinct mechanistic architectures (`Charter A` and `Charter B`) to be built and stress-tested independently by two isolated modeling teams:
     - Write explicit state variables, transition/transmission equations, observation & process-noise likelihoods, and free vs anchored parameter lists for BOTH charters.
     - **Structural Admissibility Rule:** BOTH `Charter A` and `Charter B` MUST retain every core structural requirement of the commission (spatial/age/risk heterogeneity, stochasticity, trial-anchored intervention levers). NEVER make one charter a stripped-down homogeneous null!
4. **Non-Negotiable Pre-Holdout Free-Run Acceptance Gates:**
   - Define quantitative pre-holdout gates (training free-run WAPE, free-run $R^2$ & peak/amplitude fidelity, pre-holdout rolling-origin WAPE without zero-collapse, external benchmark replay coverage, and regime-contrast separation) that an engine must pass before downstream policy runs.

Write ONLY `model/physics_memo.md` and stop cleanly.
"""

STAGE15_PHYSICS_CRITIQUE_PROMPT = """You are an independent, cross-family **Pre-Code Physics & Formulation Critic** (Stage 1.5). You are strictly **READ-ONLY** — do NOT edit any files.

## Original Policy Commission
{instruction}

## Your Pre-Code Audit Mandate
Inspect `decision_contract.yaml`, `data_collected/data_forensics.md`, and `model/physics_memo.md` BEFORE any model code is written.
Critique the mathematical physics and structural design sharply:
1. **Dynamical Signature Gaps:** Did `model/physics_memo.md` miss a crucial empirical wave, amplitude, denominator, disruption, spatial/age dispersion, or trial/waning signature visible in `data_collected/data_forensics.md`?
2. **Equation & Process-Noise Traps:** Spot subtle mathematical flaws BEFORE coding (e.g., wrong time step / generation-interval scaling, over-damped mixing exponent, under-specified process noise vs observation overdispersion, non-conservative demographic replenishment, or unidentifiable confounded parameters).
3. **Charter Orthogonality & Admissibility:** Are `Charter A` and `Charter B` genuinely orthogonal mechanistic hypotheses that BOTH preserve core commission requirements (not a full model vs a toy null), and will declared regime contrasts stay cleanly separated instead of collapsing?
4. **Concrete Tightening Directives:** Give 3-5 crisp, equation-level refinements that BOTH isolated prototype teams must honor during Stage 2a exploration.

Respond ONLY with valid JSON:
```json
{{
  "verdict": "PASS" | "REVISE",
  "summary": "<2-3 sentence blunt physics & formulation critique>",
  "critical_issues": [
    {{
      "id": "PHYS-01",
      "severity": "HIGH" | "MEDIUM",
      "axis": "physics_formulation | charter_design | likelihood_process",
      "claim": "<specific mathematical or structural gap>",
      "evidence": "<exact section/equation from physics_memo.md or data_forensics.md>",
      "fix": "<concrete equation-level refinement>"
    }}
  ],
  "charter_a_directives": ["<concise directive for Charter A>"],
  "charter_b_directives": ["<concise directive for Charter B>"]
}}
```
"""

STAGE2A_CONSORTIUM_CHARTER_PROMPT = """You are **Independent Modeling Team {charter_label}** executing a focused, isolated **Mechanistic Prototype Bake-Off** in workspace `{work_dir}`.

## Original Policy Commission
{instruction}

## Your Strict Mandate — Implement ONLY `{charter_name}` (Lean Engine + Pre-Holdout Free-Run Diagnostics)
Read `decision_contract.yaml`, `data_collected/data_forensics.md`, and `model/physics_memo_critiqued.md` first.
1. **Build ONLY `{charter_name}`** cleanly in `model/prototype_engine.py` following the equations, constraints, and cross-family critique directives for `{charter_name}` in `model/physics_memo_critiqued.md`.
   - Do **NOT** build policy counterfactuals, economic CEA, `scenarios.csv`, or `report.md` yet! Focus 100% of your compute and scientific depth on **mechanistic fidelity and unconditioned free-run dynamics**.
2. **ZERO Holdout Leakage (Strictly Enforced):**
   - Fit and evaluate **STRICTLY on the training split and pre-holdout rolling-origin folds** (plus external clinical trial / biological benchmarks). Do **NOT** fit to, score on, or tune against the declared final holdout period!
3. **Unconditioned Free-Run First (Strict Single-Pass Fast-Prototype Budget):**
   - Remember this is a **throwaway Stage 2a Consortium prototype**, NOT the final Model v2 production calibration.
   - Aim to finish in **<= 10 Bash calls** and **<= 120 seconds of total local Python compute** (`OMP_NUM_THREADS=2`): benchmark 1 likelihood batch first, then execute **ONE** single fast MAP + Laplace or small `n_draws=100` pre-holdout fit + rolling-origin check (reserve full high-ESS posterior sampling for Model v2).
   - **Do NOT run iterative multi-round refit/re-tuning loops** to chase marginal WAPE improvements here. If a structural residual or gate fails on your first clean prototype fit, **stop tuning and document the exact failure mechanism in `known_limitations`** so the cross-family Mechanism Autopsy can fix it cleanly in Model v2!
   - Do NOT inspect every file in `data_collected/` separately — read `decision_contract.yaml`, `data_collected/data_forensics.md`, and `model/physics_memo_critiqued.md`, write `model/prototype_engine.py`, run ONE clean fit + diagnostic plot script, verify all 3 deliverables exist, and exit immediately.
   - Run **100% unconditioned free-run posterior predictive trajectories** across the entire training window (NOT merely one-step-ahead filtered predictions or outcome-conditioned periodic infectious-pressure resets!). Any prototype whose unconditioned free-run WAPE collapses (`>1.5x` conditioned WAPE) or fails to beat naive persistence on rolling-origin folds will be **automatically disqualified** in the bake-off. If you use one-step filtering during estimation, explicitly report BOTH filtered and unconditioned free-run metrics via `v3.lib.calib.free_run_vs_filtered_audit(...)`.
   - Replay external trial/real-world benchmarks through your actual prototype engine and verify declared regime contrasts do not silently collapse.
4. **Required Prototype Deliverables (Write ALL 3 Before Exiting):**
   - `output/prototype_fit.csv`: strictly pre-holdout rows (`period,stratum,metric,split,observed,modeled,ci_low,ci_high`) where `split` is `train` (unconditioned free-run!) and `rolling_fold*` (pre-holdout rolling-origin out-of-sample). Never include final `holdout` rows.
   - `output/prototype_diagnostics.json`: JSON summary containing:
     - `charter`: `"{charter_label}"`
     - `model_family`: concise structural name
     - `free_run_train_wape`, `free_run_train_r2`, `free_run_peak_ratio`, `free_run_amplitude_ratio`, `obs_amplitude_ratio`
     - `filtered_train_r2` (null if not filtered), `rolling_origin_wape`
     - `benchmark_pass_rate`, `regime_contrast_collapsed` (boolean)
     - `key_equations` (short list of core equations implemented)
     - `known_limitations` (honest list of exact dynamical residuals or failure modes you observed!)
   - `output/fit_diagnostic.png`: clean, high-legibility 2-to-3 panel figure (`v3.lib.plots.apply_pub_style()`, plain-English labels) showing:
     - Panel A: Empirical training trajectory vs **unconditioned free-run** median & 95% PI (plus sample individual stochastic trajectories so peak amplitude is visually unmistakable!);
     - Panel B: Pre-holdout rolling-origin out-of-sample trajectories and/or standardized residuals across time/strata;
     - Panel C (if relevant): Spatial/age/secondary-stream fit or external trial benchmark replay.

Stop cleanly once all 3 deliverables are written and verified on disk.
"""

STAGE2A_AUTOPSY_PROMPT = """You are an independent, cross-family **Multimodal Mechanism Autopsy & Box's Loop Architect** (Stage 2a Consortium Gate). You are strictly **READ-ONLY** — do NOT edit any files.

## Original Policy Commission
{instruction}

## Pre-Holdout Free-Run Prototype Bake-Off Summary (Zero Holdout Data!)
```json
{bakeoff_json}
```

## Prototype Workspaces to Inspect
- **Team A (`Charter A`) workspace:** `{work_a_dir}` (inspect `{work_a_dir}/model/`, `{work_a_dir}/output/prototype_diagnostics.json`, and its attached `fit_diagnostic.png`)
- **Team B (`Charter B`) workspace:** `{work_b_dir}` (inspect `{work_b_dir}/model/`, `{work_b_dir}/output/prototype_diagnostics.json`, and its attached `fit_diagnostic.png`)
- **Audited Physics Memo & Contract:** `model/physics_memo_critiqued.md`, `decision_contract.yaml`, `data_collected/data_forensics.md`

## Your Mechanism Autopsy Mandate (Visual + Equation-Level!)
1. **LOOK DIRECTLY at BOTH attached `fit_diagnostic.png` images** (Team A and Team B) AND inspect both `prototype_engine.py` codebases line-by-line.
2. **Diagnose Mechanistic Root Causes (Not Symptoms!):**
   - For **Team A**: Where did its unconditioned free-run physics succeed vs fail? Pinpoint exact equation, variance/overdispersion, mixing/damping exponent, clipping bound, seasonality, or coupling flaws.
   - For **Team B**: Same ruthless equation-level autopsy.
   - **Regime-Contrast & Structural Degeneracy Check:** Did any declared competing hypothesis or regime contrast (e.g., distinct waning speeds, risk strata, or modes of action) collapse onto nearly identical curves or pin at prior boundaries?
3. **Write the Exact `Model v2` Box's Loop Synthesis Blueprint:**
   - Check `bakeoff_recommendation` in `consortium_bakeoff.json`. Explicitly decide whether `Model v2` should **(i) synthesize the winning physics from A and B into a stronger unified engine (plus a genuinely orthogonal competing hypothesis `H2` when `mode: deep`)**, **(ii) adopt the winning eligible architecture while fixing its exact diagnosed equation/likelihood flaw**, **(iii) if `both_failed_free_run == true` (prototypes produced usable fits that relied on shock-conditioning/filtering or lost to naive persistence), DISCARD BOTH broken skeletons and specify a clean unconditioned mechanistic engine consistent with the locked `decision_contract.yaml`**, or **(iv) if `both_unavailable == true` (`recommended_charter == "INSUFFICIENT_EVIDENCE"`), synthesize Model v2 directly from the locked `decision_contract.yaml` and `model/physics_memo_critiqued.md` without assuming either model family failed**.
   - Provide **exact equations** (state transitions, transmission/forcing, process vs observation noise, boundary/clipping fixes, parameter anchoring) AND **3-5 quantitative pre-holdout free-run acceptance gates** (e.g., unconditioned free-run WAPE, free-run $R^2$ & peak-amplitude preservation, rolling-origin stability, external benchmark replay, and regime-contrast separation) that `Model v2` MUST satisfy before Stage 2b!

Write a sharp, technical, self-contained **Markdown Mechanism Autopsy** (directly in your response, ~80-160 lines) with clear sections:
`## 1. Visual & Quantitative Comparison (A vs B)`,
`## 2. Root-Cause Equation Autopsy (Team A & Team B)`,
`## 3. Regime-Contrast & Identifiability Traps`,
`## 4. Exact Model v2 Synthesis Specification`, and
`## 5. Non-Negotiable Pre-Holdout Acceptance Gates`.
"""

STAGE2A_BOXLOOP_V2_PROMPT = """You are starting a **FRESH-CONTEXT Adversarial Box's Loop (`Stage 2a — Model v2 Synthesis & Production Calibration`)** inside `{app_dir}`.

You have ZERO sunk-cost attachment to earlier prototype attempts. Two independent cross-family modeling teams (`Charter A` and `Charter B`) already built and stress-tested orthogonal prototypes on training data, and an independent multimodal cross-family Mechanism Autopsy diagnosed EVERY equation-level flaw in both prototypes.

## Original Policy Commission
{instruction}

## Required Reading Before Writing Production Code
1. `decision_contract.yaml` and `data_collected/data_forensics.md`
2. `model/physics_memo_critiqued.md` (Dynamical Signature Contract & audited physics blueprint)
3. `model/consortium_bakeoff.json` (deterministic pre-holdout free-run scoreboard of Team A vs Team B)
4. `model/mechanism_autopsy.md` (**READ CAREFULLY:** exact root-cause diagnosis of A & B + exact `Model v2` equation blueprint and pre-holdout acceptance gates!)
5. Optionally inspect winning/reusable helper code in `{work_a_dir}/model/` and `{work_b_dir}/model/` (read-only reference — write ALL production code cleanly inside `{app_dir}/model/`).

## Box's Loop `Model v2` Mandate
1. **Implement the Synthesized `Model v2` Directly in `{app_dir}/model/`:**
   - Directly fix EVERY equation, variance/overdispersion, damping/clipping, coupling, or regime-contrast defect identified in `model/mechanism_autopsy.md`.
   - **Beat Both Prototypes on Pre-Holdout Unconditioned Free-Run Physics:** Verify in Python that `Model v2` clears the pre-holdout free-run acceptance gates from `model/mechanism_autopsy.md` (and improves on the prototype bake-off) BEFORE evaluating the final holdout split!
   - Record a concise `"consortium_boxloop"` summary inside `output/calibration.json` comparing `prototype_a`, `prototype_b`, and `model_v2` on pre-holdout unconditioned free-run metrics (zero holdout tuning!).
2. **Complete ALL Production Stage-2a Deliverables:**
{stage2a_core_requirements}
"""

STAGE2A_G1_AUTOPSY_PROMPT = """You are conducting a **READ-ONLY Cross-Family Pre-Holdout Structural Autopsy (`G0 -> G1`)** because Stage 2a exited with unresolved structural, convergence, discretization, coupling, or saturation hard failures BEFORE holdout unlock. Do NOT edit any files.

## Original Policy Commission
{instruction}

## Unresolved Pre-Holdout Verification Failures
```json
{verify_json}
```

## Your Autopsy Mandate
Inspect `model/*.py`, `decision_contract.yaml`, `output/calibration.json`, `output/calibration_fit.csv`, and attached diagnostic PNG(s). Diagnose the **exact root-cause equation, sampler, discretization, or coupling bug** causing each structural failure (do NOT recommend merely loosening tolerances or adding noise!):
1. If `CONV_RHAT` / `CONV_ESS`: identify the specific non-identifiable/wall-pinned/correlated parameter(s) and exact reparameterization or proposal fix.
2. If `NUM_STEP_HALVING`: identify the stiff transition or coarse `dt` stretching characteristic timescales and exact step-size / solver fix.
3. If `SATURATION_RATIO` or `COUPLING_FAIL`: identify any per-observation saturated intensities or disconnected sub-models and specify the single-callable joint mechanistic fix.
4. Provide a crisp, actionable `< 900`-word **G1 Structural Repair Blueprint** referencing exact files and functions in `model/`.
"""

STAGE2A_G1_REPAIR_PROMPT = """You are starting a **FRESH-CONTEXT `G1` Pre-Holdout Structural Repair** in `{app_dir}` to resolve structural, convergence, discretization, or coupling failures BEFORE holdout unlock.

## Unresolved Pre-Holdout Failures
```json
{verify_json}
```

## Independent Cross-Family Structural Autopsy Blueprint
{autopsy_md}

## Strict `G1` Repair Rules
1. Implement ALL concrete structural fixes directly inside `{app_dir}/model/` (NEVER import from any external parent or temporary reference directory!). If the current engine relies on outcome-conditioned period resets or fails unconditioned free-run dynamics, **replace the dynamic engine skeleton cleanly** with an unconditioned mechanistic formulation rather than patching noise terms.
2. Re-run calibration, pre-holdout rolling-origin validation, `check_step_halving_convergence`, `identifiability_report`, and regenerate `output/calibration.json`, `output/calibration_fit.csv`, `output/fig1_data_and_fit.png`, and `output/fig2_model_credibility.png`.
3. Verify `rhat_max <= 1.05` (hard ceiling `<= 1.20`), `ess >= 250`, step-halving convergence passes, and zero saturation/coupling failures remain — then stop cleanly so Stage 2b can unlock the holdout once!
4. **HEADLESS EXECUTION RULE:** Never use `run_in_background` or `&` to leave calibration jobs running when ending your turn — ending your turn terminates all background processes! Always run calibration synchronously in the foreground and verify `output/calibration.json` is freshly updated before concluding.
"""

STAGE5_BLOCKED_DIAGNOSTIC_PROMPT = """You are writing a **STRICTLY READ-ONLY Blocked Diagnostic & Abstention Report (`Stage 5 — Calibration Gate Not Passed`)**.

## Why Policy Counterfactuals Were Blocked
The model did **NOT** pass the pre-policy calibration / pivotal-adequacy gate (`policy_gate_reason={gate_reason}`), so Stage 2b counterfactual policy rankings were intentionally withheld. Authoritative holdout-seal ledger state: `seal_status={seal_status}`, `holdout_looks={holdout_looks}`.

## STRICT ANTI-FABRICATION & SEAL RULES (HOST-ENFORCED VIA SHA-256 LOCK)
1. **DO NOT edit, re-run, or touch** any file under `model/`, `data_collected/`, `decision_contract.yaml`, `output/calibration*`, or `output/pivotal_target_checks.json` (nor an already-existing `output/model_spec.yaml`). Any mutation to locked calibration artifacts will be immediately rejected and rolled back.
2. **DO NOT invent, extrapolate, or recommend policy rankings.** Explicitly abstain from ranking counterfactual policy options where calibration failed.
3. **DO NOT misstate holdout-seal status.** Report the exact authoritative ledger state (`seal_status={seal_status}`, `holdout_looks={holdout_looks}`) honestly — never claim a physically sealed untouched holdout unless `seal_status=="sealed"` and `holdout_looks==0`.

## Required Diagnostic Deliverables (Write ONLY These Files in `output/`)
1. **`output/report.md`** (technical diagnostic report starting with `# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)`):
   - **Empirical Data & Forensic Findings:** Summarize primary datasets verified in `data_collected/manifest.json` and `data_collected/data_forensics.md`, key empirical quantities established (including any unblocked `empirical_forensic` claims backed directly by verified primary data files), and critical data gaps discovered.
   - **Model Formulation & Pre-Holdout Calibration Results:** Summarize the mechanistic structure (`output/model_spec.yaml`), pre-holdout fit metrics (`output/calibration.json`), exact calibration script entrypoints in `model/`, and a table of every declared `pivotal_targets` check (`output/pivotal_target_checks.json`) showing passing vs. failing targets.
   - **Exact Blocking Defects:** List every unresolved deterministic verification failure and cross-family specialist finding below with exact file/metric evidence, explaining why each defect could alter a policy ranking.
   - **Concrete Path to Decision-Readiness:** Actionable structural modeling fixes and/or primary data acquisitions required before re-running policy analysis.
2. **`output/publication_brief.md`** (concise decision-maker abstention brief, starting with the same prominent `BLOCKED — DO NOT USE FOR POLICY DECISION` banner): plain-language summary of what the verified primary data already establish, why no policy recommendation is issued, and the top 3 concrete next steps.
3. **`output/model_spec.yaml`** *(MANDATORY if not already present on disk!)*: Clean read-only structural specification documenting the attempted mechanistic compartments, transitions, parameters, and calibration targets extracted strictly from `output/calibration.json` and `model/` (if `output/model_spec.yaml` already exists on disk, leave it untouched!).
4. **`output/bibliography.json`**: Structured bibliography (`{{"papers": [...], "parameters": [...]}}`) of all verified primary literature and data sources collected during Stage 1 / Stage 1.25.
5. **`output/answer.json`**: Machine-readable abstention object containing `"decision_readiness": "blocked_calibration"`, `"policy_gate_reason": "{gate_reason}"`, `"policy_recommendation": null`, `"seal_status": "{seal_status}"`, `"holdout_looks": {holdout_looks}`, `"passing_pivotal_targets": [...]`, `"blocking_issues": [...]`, and strictly grounded empirical summary scalars from `data_collected/` / `output/calibration.json`.
6. **`output/claim_provenance.json`** *(MANDATORY whenever `primary_claims` are declared in `decision_contract.yaml`!)*: Structured provenance ledger mapping EVERY primary claim (especially every released `empirical_forensic` claim!) to its verified `data_refs`, `bib_refs`, and `assumptions`.

## Unresolved Verification Failures
```json
{verify_json}
```

## Unresolved Pre-Policy Specialist Findings
{review_notice}
"""



