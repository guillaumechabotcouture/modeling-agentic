---
description: "Stage 1: Acquire primary datasets, run interactive Python data forensics, draft decision_contract.yaml, and pause at Human Gate 1 for steering."
argument-hint: "[policy question, target population/geography, mode: standard|deep, and any local data file paths]"
---

# Stage 1 — Primary Data Acquisition, Python Forensics & Scope Contract

Follow the bundled `policy-modeling` skill (`skills/policy-modeling/SKILL.md`) and execute **ONLY Stage 1** for the user's request (`$ARGUMENTS`). **STOP at Human Gate 1 — do NOT write model equations or policy simulations yet.**

## Execution Steps
1. **Locate the bundled `v3` exoskeleton** inside this plugin (`skills/policy-modeling/scripts/`) and prepend it to `PYTHONPATH` when running Python scripts in the workspace (`data_collected/`, `model/`, `output/`).
2. **Decompose Decision Claims → Required-Data Shopping List FIRST:**
   - Before downloading anything, list the study's `primary_claims` (tagging each with `claim_type`: `empirical_forensic`, `calibration_fit`, `directional_policy`, or `quantitative_policy`) and map every claim to its required empirical pillars (surveillance/burden, official population denominators, intervention efficacy/waning, severity/fatality, local costing, and subnational/age strata). Fetch specifically against every row rather than letting placeholders substitute for fetchable primary sources.
3. **Acquire Primary Data & Inspect User Local Files (`data_collected/`):**
   - Strictly honor any blinding, exclusion, or cutoff constraints stated by the user.
   - Use `v3.lib.acquire.EvidenceStore("data_collected", exclude_title_regex=..., exclude_ids=...)` (passing blocked study keywords AND exact excluded DOIs/PMIDs/surnames in memory so raw search JSONs never retain excluded studies) to fetch primary public datasets (WHO GHO, DHS subnational surveys, World Bank WDI, Europe PMC open-access full-text `<table-wrap>` CSVs) alongside any local CSV/Excel/PDF files provided by the user.
   - When subnational/spatial allocation or volume scaling matters, retrieve official census/UN/statistical-agency subnational population tables rather than substituting survey sample counts.
   - Record every file in `data_collected/manifest.json` with `filename`, `source`, `source_url`, `url`, `sha256`, and `description`.
4. **Interactive Python Data Forensics (`data_collected/data_forensics.md`):**
   - Inspect EVERY acquired dataset in Python BEFORE proposing a model.
   - Diagnose overlapping surveillance vs. estimated series, stock-flow identities (`dStock/dt = In - Out`), missingness/truncation/reporting lags, era breaks and **abrupt exogenous disruption periods** (e.g., sudden system-wide reporting drops or service-delivery shocks—deciding explicitly whether to mask, model with a disruption-multiplier parameter, or preserve as a stress test), denominator reconciliations, empirical trial ranges, AND explicitly inventory the **finest retrievable spatial × temporal granularity** (plus any interactive-portal limits) in `data_collected/data_forensics.md`.
   - Summarize verified forensic anomalies with exact counts and ratios in `data_collected/data_forensics.md`.
5. **Draft Scope Contract (`decision_contract.yaml`) & Steering Log (`steering_log.md`):**
   - Lock: `question`, `mode` (`standard` or `deep`), `comparators` (with symmetric shared clinical backbone), `primary_datasets`, `train_holdout_split` (strict zero-leakage temporal or geographic split + `holdout_seal` rules), `heldout_benchmarks` (published trial/real-world effect targets & 95% CIs), `primary_claims` (with explicit `claim_type`), `claim_evidence` (`data_files`, `bib_refs`, `population`, `denominator`, `estimand`, `validation`), `pivotal_targets` (decision-critical empirical anchors with tolerance), `perspectives`, `horizons`, `budget_caps`, and (if `mode: deep`) `competing_hypotheses` (`H1` vs `H2` testing distinct structural mechanisms + `rolling_origin_folds`).
   - Initialize `steering_log.md` recording the user's initial framing and any explicit constraints.
6. **Update Status & Build Preliminary Dashboard:**
   - Write `output/study_status.json` (`{"current_stage": "stage1_complete", "completed": ["stage1"], "mode": "..."}`).
   - If quick empirical exploratory plots were saved under `output/`, run `skills/policy-modeling/scripts/build_dashboard.py` so the user can inspect data trends immediately.

## Mandatory Human Gate 1 — Checkpoint Card & Steering Menu
Present a concise **Stage 1 Checkpoint Card**:
- **Progress Rail:** `[✓ Stage 1: Forensics] → [○ Stage 2a: Calibrate] → [○ Stage 2b: Policy] → [○ Stage 3: Verify] → [○ Stage 4: Critique] → [○ Stage 5: Publish]`
- **Key Data Forensics & Contradictions Caught:** 3–5 concise bullets with exact verified numbers.
- **Proposed Scope Contract Summary:** Comparators, train/holdout split, external benchmarks, budget caps, and `standard` vs `deep` (`H1`/`H2`) choice.
- **Steering Menu (Ask the user before proceeding):**
  1. **Approve & proceed** → run `/modeling-agentic:calibrate`
  2. **Switch mode** (toggle Standard single-structure vs. Deep Mode `H1`/`H2` competing hypotheses)
  3. **Adjust contract** (edit comparators, add local/private data, change train/holdout years or budget caps)
  4. **Inspect raw forensics** (`data_collected/data_forensics.md` or `decision_contract.yaml`)
