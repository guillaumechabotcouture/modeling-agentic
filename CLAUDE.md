# CLAUDE.md — `modeling-agentic v5.3` Engineering Rules

> **Dev Workflow & Milestone Anchor:** Read `docs/V5_MILESTONES.md` (living scorecard, invariants, deletion ledger) and follow `docs/DEV_WORKFLOW.md`
> (Intersection-First fan-out across Antigravity + Codex `gpt-6.3-astra` + Claude `claude-opus-5-5`, plus Sol-HC `gpt-6.2-sol-healthcare` for scientific autopsies;
> single upfront Go/No-Go gate, Two-Patch Clean-Slate Rule, dual Codex+Claude diff audit before PRs, and pause before paid Coiled sweeps).

## Non-Negotiable Architecture & Anti-Bloat Rules
1. **Branch Target & Workspace Safety:** All `v5` PRs target `feat/v501-phase2-host-eval-runner` — **NEVER** merge to `main`. Never touch the root `v2` checkout, read-only benchmark repos, or unrelated Coiled clusters.
2. **Anti-Bloat & Zero Zone-B Smuggling:** Zone B (`ZONE_B_SCIENTIFIC_ALLOWLIST` in `tests/test_arch_complexity_budgets.py`) is strictly for builder-facing scientific kernels (`calib_samplers`, `cea`, `sbc`, `acquire`, etc.). **Never** smuggle control-plane/orchestration/audit helpers into `v3/lib/`, and **never** bump `zone_a_aggregate_ast` or `control_helper_aggregate_ast`. Any new file under `v3/lib/` outside `ZONE_B_SCIENTIFIC_ALLOWLIST` automatically falls under Zone-A strict ceilings.
3. **Delete Brittle Heuristics — Never Bandage Prose with Regexes:** Never hard-block study publication on regex heuristics over free-form LLM prose (e.g., `untokenized_numbers` is advisory-only). Hard-block **only** on structural contract failures (broken/unmatched `{{R:...}}` placeholders, bundle digest mismatch, schema/cleanroom violations, holdout contamination). Before adding any new gate, read `docs/V5_LESSONS_LEARNED.md` and `docs/VERIFIER_RULE_PRUNING_LOG.md`.
4. **Test Real Seams & Real Artifacts Before Launching Coiled:** Never run a paid Coiled sweep before passing the 15-second preflight gate:
   ```bash
   python3 scripts/v5_smoke_suite.py --tier preflight --payload-dir <staged_dir> --live-eval-smoke
   ```
   Never mock across adjacent control-plane seams (e.g., `audit_all_posteriors -> Stage2aEvalReceipt -> sprint_coordinator -> sprint_evaluator`) when the real call executes in `<1s`.
5. **Scientific Mission First:** Bias every engineering hour toward better scientific modeling, inference, and policy insight — not defensive whack-a-mole cages. Keep the builder thin and sovereign; keep the host cleanroom deterministic and minimal.
6. **Code Hygiene & Independent Review:**
   - Zero domain literals (disease, pathogen, country, or product names) in `v3/`, `cloud/`, `scripts/`, or checked-in test fixtures.
   - Python `3.10+` AST compatibility across `v3/`, `cloud/`, `scripts/`; `python -O` safe; `<= 140`-char code lines.
   - Run an independent `codex exec -m gpt-6.3-astra --sandbox read-only` diff audit (never Claude Haiku) before opening a PR.
   - Verify `0` orphaned Coiled VMs after any cloud run (`coiled cluster list`).

## Required Pre-PR Checks
```bash
pytest -q tests/test_arch_*.py tests/test_v5*.py
python3 -O -m pytest -q tests/test_v533_live_ab_hotfixes.py tests/test_v532_dmb_export_605.py
python3 scripts/v5_smoke_suite.py --tier preflight
```
