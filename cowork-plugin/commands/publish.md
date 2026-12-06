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

## Target Manuscript Structure (`output/publication_brief.md`, ~20–35 KB — Progressive 5-Step Confidence Ladder)
Transform the locked evidence bundle into a crisp, authoritative manuscript tailored to `$ARGUMENTS` (if provided) that builds reviewer trust layer by layer (**Reality → Biology → Calibration Trust → Epidemiology → Economics**):
1. **Title & Concise Executive Summary (~200–250 words):** Four bold subsections — *Policy Question*, *Credibility Scope* (explicitly separating High-Confidence findings from Indicative/Low-Confidence estimates), *Principal Findings*, and *Recommendation & Binding Conditions*. Plain English ONLY — zero `snake_case` slugs, zero raw Python dicts, proper commas and units.
2. **1. The Empirical Reality & Data Forensics (Reality First):** Verified historical data, anomalies/truncations resolved, spatial/temporal structure, and held-out test set — *before* any model curves.
3. **2. Model Mechanism & Biological Grounding:** Plain-English compartments/heterogeneity/levers, Anchored vs Fitted vs Assumed parameter table, and external trial/biological benchmark replays (`fig2_model_credibility.png`).
4. **3. Calibration, Out-of-Sample Stress Test & Credibility Verdict:** Historical + spatial + secondary-stream fit (`fig1_data_and_fit.png`), rolling-origin & holdout performance, prior→posterior identifiability, and a **mandatory Credibility Gate Box** (*What this fit justifies with High Confidence* vs *What remains Indicative*) before any counterfactual tables.
5. **4. Epidemiological Counterfactuals (Impact Before Dollars):** Mechanistic health impact across strategies and competing hypotheses (`fig3_...png`) before attaching costs.
6. **5. Economic Decision, Fiscal Feasibility, What Flips the Recommendation & Prospective Testable Triggers:** Compact Executive Decision Table (max 6–7 columns), annual cash-flow caps & cap-feasible rankings, CE plane/CEAC figures, structural EVPI + Equal-Weight LOP vs Stacked concordance (if Deep Mode), **"What Flips the Decision?"** table, and a 3–5 row **12–24 Month Prospective Monitoring & Pivot Table (PRIME-NTD Principle #5)** specifying concrete field indicators that test the model/hypotheses prospectively.
7. **6. Limitations, Research Priorities, Verified References & Technical Appendix:** Binding uncertainties, EVPI priorities, numbered verified citations, full parameter table, and offline reproducibility provenance.

## Final Lock Verification & Export
3. Run:
   `python3 <plugin_scripts>/export_brief.py --workspace . --verify-lock --export-docx`
   - Confirms `0` locked files were mutated (if any locked file changed, STOP and flag the breach immediately!).
   - Converts `output/publication_brief.md` + inline PNGs into styled `output/publication_brief.docx` via `v3.publish.convert_md_to_docx`.
4. Refresh `output/interactive_dashboard.html` (`build_dashboard.py`), update `output/study_status.json` (`"current_stage": "published"`, adding `"stage5"`), and present clickable paths + side-panel preview for all 3 final human deliverables (`publication_brief.md`, `publication_brief.docx`, `interactive_dashboard.html`).
