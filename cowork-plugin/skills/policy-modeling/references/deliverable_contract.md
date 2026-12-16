# Deliverable Contract & `v3.verifier` Invariants

Every completed workspace conforms to these exact paths and schemas:

1. **`decision_contract.yaml`** *(+ optional shared **`intervention_contract.yaml`**)*: `question`, `mode` (`standard`|`deep`), `comparators` (recommended `<= 3–4` structurally distinct active levers per coupled engine), `primary_datasets`, `train_holdout_split`, `holdout_seal`, `heldout_benchmarks`, `primary_claims` (with `claim_type`: `empirical_forensic | calibration_fit | directional_policy | quantitative_policy`), `claim_evidence`, `pivotal_targets`, `perspectives`, `horizons`, `budget_caps`, and (Deep Mode) `competing_hypotheses` + `rolling_origin_folds`. When an optional `intervention_contract.yaml` is present (shared across sibling studies via `--intervention-contract` or workspace root), `v3.verifier` validates its `interventions` (`lever_id`, `target_eligibility_denominator`, `unit_cost_basis`), `economic_basis`, and optional `study_phase` / `phase2_recalibration_handoff` schema.
2. **`data_collected/manifest.json`**: lists every primary raw file with `filename`, `source`, `source_url`/`url` (`http://` or `https://`), `sha256`, and `description`.
3. **`model/reproduce.py`**:
   - Reads `DMB_DATA_DIR` (default `data_collected/`) and writes `DMB_OUT_DIR` (default `output/`).
   - Zero network calls; fixed RNG seeds; zero reliance on pre-saved `.pkl`/`.npz` caches; completes in `<= 300s`.
   - Keep core mechanistic dynamics, calibration likelihood, and health-system/societal costing directly inspectable inside `model/reproduce.py`.
4. **`output/model_spec.yaml`**:
   - Include ALL commission-requested top-level keys (`geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `assumptions`, `limitations`) AND structured `compartments` (YAML list), `parameters` (whose posterior medians match `calibration.json` within 5%; multi-hypothesis specs may list `H1` and `H2` sub-blocks), `outcomes` (YAML list), and `calibration` (mapping).
5. **`output/bibliography.json`**: `papers` (`>=3` verified primary sources with real DOI/PMID) and `parameters` (`>=4` entries with numeric `value`, `units`, `source`).
6. **`output/calibration.json`** & **`output/calibration_fit.csv`** (`period,stratum,metric,observed,modeled,ci_low,ci_high,split`):
   - Explicit `train` and `holdout` splits; `identifiability` block (`ess >= 250`, `rhat_max <= 1.05`, zero `>=80%` bound pileup); train WAPE `<= 0.45`; no flat-line amplitude collapse or `>12x` noise-sponge PIs.
7. **`output/scenarios.csv`** (`scenario,metric,perspective,point,ci_low,ci_high,units`):
   - Zero `NaN`/`Inf`; `ci_low <= point <= ci_high` on every row; no `[0,0]` CIs on non-zero binary indicators.
   - Unsigned burden/count/dose/cost rows strictly `>= 0` on `point`, `ci_low`, and `ci_high`.
   - Signed metrics that may be negative MUST carry explicit prefix `net_` or `incremental_` (or `delta_`).
   - Primary strategy arms must not collapse to identical numbers (explicit `__H*`/`__sens_*`/`__tier_*` sub-variants are compared separately from their parent arm).
8. **`output/sensitivity.json`**, **`output/pivotal_target_checks.json`**, **`output/claim_provenance.json`**, **`output/answer.json`**, **`output/report.md`**, and `>=3` **`output/*.png`** figures:
   - Every `primary_claims` ID in `decision_contract.yaml` must appear in `output/claim_provenance.json` with verified `data_refs` (present in `data_collected/manifest.json`), `bib_refs` (present in `output/bibliography.json`), and `output_refs`.
   - `>=90%` of numeric headline scalars across `answer.json` must appear verbatim (or cleanly unit-scaled) in `report.md`.
   - Zero false `100% holdout coverage` claims when actual `calibration_fit.csv` coverage is `< 100%`.
9. **`output/publication_brief.md`** & **`output/publication_brief.docx`** (Stage 5, strictly read-only on locked artifacts) + **`output/interactive_dashboard.html`**.
