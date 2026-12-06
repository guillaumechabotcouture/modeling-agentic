---
description: "Stage 3: Run the bundled v3 deterministic clean-room exit verifier, display the Green/Red Scorecard, and fix any hard failures."
argument-hint: "[optional: --stage cal|full or --no-repro for quick check]"
---

# Stage 3 — Deterministic Clean-Room Exit Verifier

Run the bundled `v3` deterministic exit verifier (`skills/policy-modeling/scripts/run_verifier.py`) on the active workspace (or call the host MCP tool `run_cleanroom_verifier` if connected).

## Execution Steps
1. Execute:
   - **If host MCP tool `run_cleanroom_verifier` is available:** call `run_cleanroom_verifier(workspace_dir=".", stage="full")` (or `stage="cal"` if requested via `$ARGUMENTS`).
   - **Otherwise:** run `python3 <plugin_scripts>/run_verifier.py --workspace . --stage full` (honoring any flags in `$ARGUMENTS`).
2. Save the structured report to `output/v3_verify_report.json` and refresh the interactive dashboard (`build_dashboard.py`) so **Tab 1 (Verification Gate)** lights up green/red!
3. **If `hard_failures` is non-empty:**
   - Summarize every hard failure clearly to the user, propose exact surgical fixes in `model/` and `output/`, and either apply them immediately (if straightforward schema/traceability/repro fixes) and re-verify, OR pause to ask if a scientific judgment call is required.
4. **If `ok == True`:**
   - Update `output/study_status.json` (`"current_stage": "stage3_verified"`, adding `"stage3"` to `"completed"`).
   - Print the **Green Verification Scorecard** (clean-room `reproduce.py` runtime & parity, `model_spec` 8/8, scalar traceability %, holdout WAPE, ESS/R-hat, citation & manifest counts) and ask:
     1. **Proceed to cross-family adversarial critique** → `/modeling-agentic:critique`
     2. **Skip straight to publication brief & `.docx`** → `/modeling-agentic:publish`
     3. **Inspect full dashboard** → `/modeling-agentic:dashboard`
