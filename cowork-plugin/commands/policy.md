---
description: "Stage 2b: Run policy counterfactuals, paired PSA, efficiency frontier, budget caps, clean-room reproduce.py, interactive decision-flip dashboard, and pause at Human Gate 3."
argument-hint: "[optional steering for new scenarios, WTP thresholds, budget caps, or sensitivity sweeps]"
---

# Stage 2b — Policy Counterfactuals, Paired PSA, Economic Frontier & Interactive Workbench

Read `decision_contract.yaml`, `steering_log.md`, and `output/calibration.json` first. Record any new user directives from `$ARGUMENTS` in `decision_contract.yaml` and `steering_log.md`.

Execute **Stage 2b** and **STOP at Human Gate 3** with the live interactive Decision-Flip Workbench!

## Execution Steps
1. **Policy & Economic Decision Surface (`output/scenarios.csv`, `output/sensitivity.json`):**
   - Keep comparator clinical backbones strictly symmetric unless explicitly varied in `decision_contract.yaml` (**like-for-like attribution**: never bundle an auxiliary clinical/delivery upgrade onto one arm without modeling the clean single-change comparator, and compare competing delivery modalities at a **common budget or equal target-population reach** alongside unconstrained scale). Use an equal-efficacy base case ONLY for same-class, same-mechanism products lacking head-to-head trials; when comparing distinct clinical modalities with separate Phase 3 efficacy profiles, use each modality's trial-anchored efficacy curve in the primary base case.
   - ALWAYS compute the sequential efficiency frontier via `v3.lib.cea.efficiency_frontier` (never hand-roll dominance labels!) alongside `paired_psa_summary`, `budget_feasible_strategies`, `price_threshold_1d`, and `optimal_strategy_grid_2d` — explicitly separating the uncapped frontier from cap-feasible / budget-redesigned allocations under every annual budget cap (median AND 95% chance-constrained) plus WTP/price decision-switch thresholds.
   - If `mode: deep`, combine positive-weight hypotheses (`w_k >= 0.05`) using `v3.lib.ensemble.combine_ensemble_psa(...)` to report stacked-ensemble headline results, Equal-Weight Linear Opinion Pool concordance (`equal_weight_lop_optimal_strategy`, `lop_agrees_with_stacked`), `structural_variance_share` vs `parametric_variance_share`, `EVPI_structure`, per-hypothesis concordance, and minimax-regret strategy in `output/sensitivity.json["structural_ensemble"]`. NEVER transfer pre-introduction historical surveillance stacking weights onto unobserved post-introduction intervention mechanisms or clinical-trial disputes; evaluate those orthogonally via `v3.lib.ensemble.decoupled_mechanism_fork_summary(...)`.
   - Evaluate every requested perspective (`health_system`, `societal`), horizon, `0%/3%/5%` discount-rate sensitivity, and sweep all `prior_dominated` parameters across their full plausible range.
   - **Strict `scenarios.csv` Invariants (`scenario,metric,perspective,point,ci_low,ci_high,units`):** zero `NaN`/`Inf`; `ci_low <= point <= ci_high` everywhere; unsigned burden/count/cost rows strictly `>= 0`; any metric that can take negative values MUST use an explicit signed prefix (`net_` or `incremental_`).
2. **Self-Auditable, Clean-Room Offline `model/reproduce.py`:**
   - Honors `DMB_DATA_DIR` and `DMB_OUT_DIR`, zero network calls, fixed RNG seeds, runs end-to-end from `.py` source + `DMB_DATA_DIR` ALONE into a brand-new **empty `DMB_OUT_DIR`** (zero cached `.pkl`/`.npz` shortcuts and zero reliance on pre-existing output files — freshly regenerating `calibration.json`, `calibration_fit.csv`, `scenarios.csv`, `sensitivity.json`, and `answer.json`) within `<= 300s`.
   - Keep core mechanistic dynamics, calibration likelihood, and health-system/societal costing directly inspectable inside `model/reproduce.py` so any human or AI auditor can trace every equation end-to-end.
3. **Strict Schemas, Figures & Working Report (`output/`):**
   - `output/model_spec.yaml`: include all commission-requested keys (`geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `assumptions`, `limitations`) AND structured `compartments` (YAML list), `parameters` (matching `calibration.json` posterior medians verbatim), `outcomes` (YAML list), and `calibration`. Quote any ISO date strings (e.g., `"2025-12-31"`) so strict JSON serializers never encounter bare YAML date objects.
   - `output/bibliography.json`: built via `v3.lib.acquire.write_bibliography(...)` (`>=3` verified primary papers + `>=4` sourced numeric parameters).
   - `output/pivotal_target_checks.json`: modeled point, 95% CI, observed anchor, error, and pass/fail for every `pivotal_targets` entry in `decision_contract.yaml` (regenerated cleanly by `model/reproduce.py`).
   - `output/claim_provenance.json`: deterministic provenance manifest mapping EVERY `primary_claims` ID in `decision_contract.yaml` to its `claim_type`, epistemic `status`, verified `data_refs` (exact filenames from `data_collected/manifest.json`), `bib_refs` (verified references in `output/bibliography.json`), `output_refs`, and explicit `assumptions`. Scope conclusions strictly to what calibration supports (`Supported`, `Directional finding only (magnitude caveated)`, or `Exploratory only / insufficient fit`).
   - `output/answer.json`: headline `scalar_outputs`, `decisions`, and `scope_declarations`. Ensure `>=90%` of numeric headline scalars appear verbatim in `output/report.md`, and verify EVERY arm's target age/group eligibility, catch-up band, and dosing schedule in report tables matches the actual arm specification code verbatim.
   - Generate `>=3` crisp publication PNGs (`v3.lib.plots.apply_pub_style()`), include a compact `1.5–2.0 KB` **Data Forensics, Contradictions & Vintage Reconciliation Table** immediately after the Executive Summary in `output/report.md` (distilled verbatim from `data_collected/data_forensics.md`), and build key tables in `output/report.md` programmatically from CSV/JSON outputs.
4. **Refresh Interactive HTML5 Workbench:**
   - Update `output/study_status.json` (`"current_stage": "stage2b_complete"`, `"completed": ["stage1", "stage2a", "stage2b"]`).
   - Run `python3 <plugin_scripts>/build_dashboard.py --workspace . --out output/interactive_dashboard.html`.

## Mandatory Human Gate 3 — Interactive Policy Explorer & Steering Card
- Present `output/interactive_dashboard.html` (especially **Tab 3: Policy Frontier & Live WTP/Budget/H1-H2 Sliders** and **Tab 4: Figures Gallery**) right in the Artifact/Preview pane!
- Print a compact **Stage 2b Checkpoint Card**:
  - **Progress Rail:** `[✓ Stage 1] → [✓ Stage 2a] → [✓ Stage 2b: Policy] → [○ Stage 3: Verify] → [○ Stage 4: Critique] → [○ Stage 5: Publish]`
  - **Headline Decision & Flip Conditions:** Optimal strategy, ICERs (95% UI), annual peak budget feasibility, break-even price threshold(s), and (if Deep Mode) `H1`/`H2` concordance + `EVPI_structure`.
  - **Steering Menu (Ask the user before proceeding):**
    1. **Run deterministic clean-room verifier** → `/modeling-agentic:verify`
    2. **Run cross-family red-team critique** → `/modeling-agentic:critique`
    3. **Add/modify a scenario, budget cap, or sensitivity sweep** (iterate right here in Stage 2b!)
