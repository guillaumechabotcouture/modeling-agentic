# `modeling-agentic` Cowork Plugin (`v4.3.0`)

Interactive quantitative policy modeling exoskeleton for **Claude Desktop Cowork**, **Claude Code**, and (via the symmetric host MCP bridge) **OpenAI Codex**. *(Looking for the unattended multi-model CLI mode instead? See the root [`README.md`](../README.md).)*

## What This Plugin Gives You
1. **Progressive Human-in-the-Loop Checkpoints:** Every stage pauses with a compact Checkpoint Card, diagnostic summary, and explicit steering menu (`decision_contract.yaml` + `steering_log.md`) so you control assumptions, data inputs, priors, pivotal targets, and comparators before expensive downstream runs.
2. **Interactive Zero-CDN HTML5 Workbench (`output/interactive_dashboard.html`):** Renders natively in Claude Desktop's side-panel Artifact viewer and offline in any browser — 4 interactive tabs covering Verification Gate, Calibration/Holdout/Identifiability Explorer, Live WTP & Budget-Cap Decision-Flip Sliders, and a Lightbox Figures Gallery.
3. **Bundled `v4.3.0` Pure-Python Exoskeleton:** Direct access to `v3.lib.{acquire,calib,cea,ensemble,plots}` (including Upfront Model Lab, `tempered_smc_amis`, persistent worker pools, `@numba.njit` support, and local paper/dataset ingestion), modular clean-room `v3.verifier` (`v3/_verifier/` — enforcing pivotal empirical targets, typed claim provenance, and spawn-safe cross-OS clean-room `reproduce.py`), and IMRaD `.docx` `v3.publish` using only standard scientific Python (`numpy`, `scipy`, `pyyaml`, `matplotlib`).
4. **Symmetric Cross-Family Multi-LLM Critique:** Pairs cleanly with the optional zero-dependency host `stdio` MCP server (`mcp_bridge/server.py`) so Claude Desktop can call **OpenAI (`codex` CLI / OpenAI API) + Google Gemini** for 3-way parallel specialist critique (and Codex can symmetrically call **Anthropic Claude + Gemini**), with graceful native subagent + pasteable review-packet fallback when offline.

## 30-Second Install in Claude Desktop (Cowork / Code)
1. **Install via local marketplace (works even on Enterprise/Team org accounts without an Upload Plugin button):**
   ```bash
   python3 scripts/build_cowork_plugin.py --out-dir ~/Documents/Claude/Plugins/modeling-agentic
   claude plugin marketplace add ~/Documents/Claude/Plugins/modeling-agentic
   claude plugin install modeling-agentic@modeling-agentic
   ```
   *(Or inside a Cowork/Code session run `/plugin marketplace add <path>` then `/plugin install modeling-agentic@modeling-agentic` and `/reload-plugins`. On personal plans with Upload enabled, you can alternatively upload `modeling-agentic.plugin` under **Customize → Plugins**, or upload `policy-modeling-skill.zip` under **Customize → Skills**.)*
2. *(Optional — unlocks OpenAI/Gemini cross-family critique directly inside Cowork)* Register the local host MCP server once:
   ```bash
   python3 ~/Documents/Claude/Plugins/modeling-agentic/plugins/modeling-agentic/mcp_bridge/install_mcp.py --target claude-desktop --env-file .env
   ```
   *(For OpenAI Codex CLI/App, run `--target codex` instead; add `--dry-run` first to preview changes.)*

## Progressive Slash Command Workflow
| Command | Stage | What Runs & Where It Pauses |
|---|---|---|
| `/modeling-agentic:start` | Stage 1 | Primary data acquisition, interactive Python forensics, 50-line `decision_contract.yaml` → **Human Gate 1** |
| `/modeling-agentic:calibrate` | Stage 2a / 2a.5 | Mechanistic model(s) (`H1`, optionally `H2` Deep Mode), AMIS/IMIS calibration, trial replay, Student-t stacking, calibration plot + dashboard → **Human Gate 2** |
| `/modeling-agentic:policy` | Stage 2b | Paired PSA, efficiency frontier, CEAC/CEAF, EVPI / `EVPI_structure`, annual budget caps, clean-room `reproduce.py`, interactive decision-flip sliders → **Human Gate 3** |
| `/modeling-agentic:verify` | Stage 3 | Runs bundled `v3.verifier` clean-room offline reproduction, invariants, schema & scalar traceability → Green/Red Scorecard |
| `/modeling-agentic:critique` | Stage 4a / 4b | 3-way parallel specialist audit (Cross-family OpenAI/Gemini MCP → HTTPS → Native subagents) → Interactive Human Triage |
| `/modeling-agentic:dashboard` | Anytime | Regenerates `output/interactive_dashboard.html` and surfaces it for instant side-panel visualization |
| `/modeling-agentic:publish` | Stage 5 | SHA-256 locks verified outputs, writes IMRaD `publication_brief.md`, exports styled `.docx` + standalone Executive HTML Deck |
