---
description: "Stage 5: SHA-256 lock all verified workspace files, write a read-only IMRaD publication_brief.md, export styled .docx, and build the final Executive HTML Review Deck."
argument-hint: "[optional: target audience or journal/ministry tone]"
---

# Stage 5 — Read-Only Human Publication Layer (IMRaD Brief + `.docx` + HTML Deck)

**CRITICAL PRECONDITION:** Verify `output/v3_verify_report.json` shows `ok: true` (if not yet verified or if model files changed since verification, run `/modeling-agentic:verify` first!).

## Strict Read-Only Lock
1. Record SHA-256 hashes of EVERY file under `model/`, `data_collected/`, `decision_contract.yaml`, and existing files under `output/` (`report.md`, `answer.json`, `model_spec.yaml`, `scenarios.csv`, `calibration*`, `sensitivity.json`, `bibliography.json`, `*.png`) using:
   `python3 <plugin_scripts>/export_brief.py --workspace . --snapshot-hashes`
2. **ABSOLUTE CONSTRAINT:** Do **NOT** edit, overwrite, or re-run ANY locked file in `model/`, `data_collected/`, or existing `output/*` files. Write **ONLY**:
   - `output/publication_brief.md`
   - `output/publication_brief.docx` (generated programmatically via `export_brief.py`)
   - `output/interactive_dashboard.html` (final Executive Review Deck refreshed read-only)

## Target Manuscript Structure (`output/publication_brief.md`, ~20–35 KB)
Transform the locked evidence bundle into a crisp, authoritative IMRaD + policy manuscript tailored to `$ARGUMENTS` (if provided):
1. **Title & Structured Abstract (~250 words):** Four bold subsections — *Policy Question*, *Context & Methods*, *Principal Findings*, *Recommendation & Decision Conditions*. Plain English ONLY — zero `snake_case` slugs, zero raw Python dicts, proper commas and units on every number.
2. **1. Introduction:** Situate the epidemiological/policy problem, empirical context, and core decision tradeoffs.
3. **2. Methods:** Narrative prose + 2–3 compact summary tables (Data & Forensics; Strategies & Shared Clinical Backbone; Calibration & Economic Framework).
4. **3. Results:** Pair compact tables and inline figures (`![Caption](figX_....png)`) right where interpreted:
   - *3.1 Calibration, Trial Verification & Out-of-Sample Validation*
   - *3.2 Epidemiological Burden & Health Impact*
   - *3.3 Cost-Effectiveness, Efficiency Frontier & Fiscal Feasibility*
   - *3.4 Pricing, Equity, Structural Uncertainty & Decision-Flip Conditions* (if Deep Mode: include a compact `H1` vs `H2` vs Stacked Ensemble table with stacking weights, structural variance share, `EVPI_structure`, and minimax regret)
5. **4. Discussion & Policy Conclusions:** Mechanistic interpretation, actionable procurement/allocation thresholds, candid limitations & EVPI research priorities.
6. **5. References & Technical Appendix:** Numbered verified citations (authors, year, title, journal, DOI/PMID) + concise parameter & offline reproducibility provenance.

## Final Lock Verification & Export
3. Run:
   `python3 <plugin_scripts>/export_brief.py --workspace . --verify-lock --export-docx`
   - Confirms `0` locked files were mutated (if any locked file changed, STOP and flag the breach immediately!).
   - Converts `output/publication_brief.md` + inline PNGs into styled `output/publication_brief.docx` via `v3.publish.convert_md_to_docx`.
4. Refresh `output/interactive_dashboard.html` (`build_dashboard.py`), update `output/study_status.json` (`"current_stage": "published"`, adding `"stage5"`), and present clickable paths + side-panel preview for all 3 final human deliverables (`publication_brief.md`, `publication_brief.docx`, `interactive_dashboard.html`).
