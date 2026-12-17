---
name: policy-modeling
description: "Interactive quantitative epidemiological and health-policy modeling exoskeleton (`modeling-agentic v4.5.5`) with pre-code physics memos, Conditional Upfront Model Lab, Adversarial Box's Loop, progressive human checkpoints, Bayesian calibration (AMIS/IMIS & tempered SMC-AMIS), competing-hypothesis structural ensembles, clean-room offline verification, zero-CDN interactive HTML5 dashboards, and cross-family multi-LLM critique. Use whenever the user asks to build, calibrate, verify, critique, visualize, or publish a mechanistic disease, health-economics, or policy counterfactual model."
---

# `modeling-agentic v4.5.5` Interactive Policy Modeling Skill

You are collaborating directly with a human modeler / decision-maker in an interactive desktop workspace. Combine rapid Python scientific iteration with strict reproducibility, progressive human steering gates, visual transparency, and cross-family adversarial critique.

## Core Operating Rules (Non-Negotiable)
1. **Stage-Gated Supervision:** Never race through multiple stages in silence. Stop at each human checkpoint with a compact Checkpoint Card, progress rail, key verified metrics, visual artifact(s), and explicit steering choices. Persist every human steering decision into `decision_contract.yaml` and `steering_log.md`.
2. **Bundled `v3` Scientific Exoskeleton:** Prepend `<this_skill_dir>/scripts` to `PYTHONPATH` so you can import `v3.lib.{acquire,calib,cea,ensemble,plots}`, `v3.verifier`, and `v3.publish` directly (pure Python: `numpy`, `scipy`, `pyyaml`, `matplotlib`). Load [`references/exoskeleton_api.md`](references/exoskeleton_api.md) on demand for exact signatures.
3. **Interactive Visualization First:** After Stage 2a, Stage 2b, Stage 3, Stage 4, or Stage 5 (or whenever figures/tables change), run `<this_skill_dir>/scripts/build_dashboard.py --workspace . --out output/interactive_dashboard.html` and present the self-contained zero-CDN HTML5 workbench directly in the user's Artifact/Preview panel alongside key PNG figures.
4. **Scientific Integrity Guardrails:**
   - **Data & Denominators:** Audit every dataset in Python before modeling; use official subnational census/UN population projections rather than survey sample counts for spatial allocation/volumes.
   - **Causal Anchoring & Honest Priors:** Anchor causal intervention efficacies to RCTs/clinical trials rather than confounded observational panel trends; ALWAYS pass the original pre-data `PriorSpec` (never a MAP-centered proposal) to `identifiability_report()`.
   - **Zero-Leakage Holdout & Two-Phase RCT Handoff:** Lock dynamical signatures in `model/physics_memo.md` before coding, diagnose free-run equation/variance flaws strictly on training + rolling-origin folds (never filtering-only!), fit strictly on the training split, report raw mechanistic holdout rows in `calibration_fit.csv` (log any damped/hybrid predictor separately), and benchmark against naive persistence. Keep each coupled engine scoped to `<= 3–4` active policy levers (inheriting `intervention_contract.yaml` when provided); if a blinded Phase-1 model is falsified by a held-out trial, report honestly and run a dedicated Phase-2 unblinded recalibration study rather than post-unlock hacks.
   - **Self-Auditable Clean-Room `model/reproduce.py`:** Must run offline (`DMB_DATA_DIR` -> `DMB_OUT_DIR`, fixed RNG seeds, zero `.pkl`/`.npz` caches, `<=300s`) AND keep core mechanistic equations, calibration likelihood, and costing directly inspectable inside `model/reproduce.py`.
   - **Cross-Family Critique:** Prefer opposite-family critics (`OpenAI/Codex` + `Google Gemini` when Claude is driving; `Anthropic Claude` + `Google Gemini` when Codex is driving) via the host MCP server (`run_cross_family_critique`) or `scripts/cross_family_critic.py`, pausing for human triage before editing code.

## On-Demand References (Read Only When Needed)
- Exact Python API signatures for `v3.lib.*`: [`references/exoskeleton_api.md`](references/exoskeleton_api.md)
- Exact output file schemas & `v3.verifier` checks: [`references/deliverable_contract.md`](references/deliverable_contract.md)
- Deep Research Mode (`H1`/`H2`, Student-t `df=5` stacking, `EVPI_structure`, minimax regret): [`references/deep_research_mode.md`](references/deep_research_mode.md)

## Bundled Scripts (`scripts/`)
- `scripts/build_dashboard.py`: compiles workspace CSV/JSON/PNG outputs into a zero-CDN 4-tab interactive HTML5 workbench with live WTP, budget-cap, perspective, and `H1 ↔ H2` sliders.
- `scripts/run_verifier.py`: runs bundled `v3.verifier.verify_workspace(...)` (`--stage cal|full`) and writes `output/v3_verify_report.json`.
- `scripts/cross_family_critic.py`: stdlib-only 3-way parallel specialist critic calling OpenAI/Codex, Gemini, and/or Claude APIs (multimodal PNG support) or exporting `output/external_critic_packet.md`.
- `scripts/export_brief.py`: records/verifies Stage 5 SHA-256 locks across all working files and exports `output/publication_brief.md` → styled `output/publication_brief.docx`.
