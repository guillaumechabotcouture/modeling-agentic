---
description: "Stage 4a/4b: Run 3-way parallel specialist adversarial audit (OpenAI/Gemini via MCP -> HTTPS -> native subagents), save cross_model_critique.json, and pause for human triage."
argument-hint: "[optional: providers=codex,gemini | openai | claude | native | signoff]"
---

# Stage 4a / 4b — 3-Way Specialist Adversarial Critique & Human Triage

Conduct an independent, read-only, 3-way specialist scientific audit covering:
- **S1 (`math_code` — PROSE-FREE):** inspects `model/*.py`, `decision_contract.yaml`, `output/calibration.json`, and `v3_study_ledger.json` (NEVER `report.md`) for silent math, time-indexing, sampler, unit, or comparator-symmetry bugs.
- **S2 (`visual_cal` — MULTIMODAL, PROSE-FREE):** inspects ALL `output/*.png` figures + `calibration_fit.csv` + `calibration.json` for flat-line fits, noise sponges, wall-pinning, trend reversals, and chart legibility bugs.
- **S3 (`policy_prose`):** inspects `scenarios.csv`, `sensitivity.json`, `answer.json`, `model_spec.yaml`, and `report.md` for annual budget-cap errors, frontier/dominance bugs, and code-vs-prose contradictions.

## 3-Tier Cross-Family Execution Chain (Always Prefer Opposite-Family Models!)
1. **Tier 1 (Preferred — Host MCP Server Connected):**
   - If MCP tool `run_cross_family_critique` is available, call it directly (`workspace_dir="."`, `providers` from `$ARGUMENTS` or `"auto"` which selects **OpenAI `gpt-rosalind-astra` (fallback `gpt-6.2-sol-healthcare`)/Codex + Google Gemini** when called from Claude, or **Anthropic Claude + Google Gemini** when called from Codex!).
   - If `$ARGUMENTS` requests `signoff`, call MCP tool `run_cross_family_signoff` instead — which verifies not only that Stage 4a fixes landed cleanly in code, but also audits **secondary and sensitivity arms** (parent→child phased/nested portfolio inheritance flags, short-horizon truncation parity, rescaled reference-denominator consistency, and headline net-benefit sign consistency against `output/scenarios.csv`).
2. **Tier 2 (Direct HTTPS / CLI Script — Claude Code or Egress-Enabled Environment):**
   - Otherwise, run `python3 <plugin_scripts>/cross_family_critic.py --workspace . --providers auto` (uses `codex` CLI, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` automatically via pure stdlib HTTP with multimodal base64 PNGs).
3. **Tier 3 (Zero-Key Graceful Fallback):**
   - If neither MCP nor external provider keys are reachable, launch the 3 bundled read-only specialist subagents in parallel (`math-code-auditor`, `visual-cal-auditor`, `policy-prose-auditor`) AND run `python3 <plugin_scripts>/cross_family_critic.py --workspace . --export-packet-only` to generate a 1-click pasteable `output/external_critic_packet.md`.
   - Clearly label the output: *"Same-family fallback audit (connect the local `modeling-agentic` MCP server for higher-recall OpenAI/Gemini cross-family critique)."*

## Mandatory Human Triage Gate (STOP Before Editing Code!)
1. Save merged findings (capped at `<= 4 HIGH` scientific + `<= 2 MEDIUM` chart-craft issues, prioritizing cross-provider consensus findings!) to `cross_model_critique.json` and refresh `output/interactive_dashboard.html` (Tab 1 displays the open findings).
2. Present a clean numbered **Critique Triage Table** (`ID | Severity | Source Model(s) | Axis | Claim & Exact Evidence | Proposed Surgical Fix`).
3. **STOP and ask the user which items to act on:**
   - *"Reply with e.g. `fix all`, `fix 1,2,4`, `note 3 as limitation`, or `skip to /modeling-agentic:publish`."*
4. Only after user approval: apply the chosen surgical fixes in `model/` and `output/`, re-run clean-room `model/reproduce.py`, re-verify via `/modeling-agentic:verify`, and optionally run a fast Stage 4b sign-off check (`providers=signoff`)!
