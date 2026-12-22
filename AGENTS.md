# AGENTS.md — `modeling-agentic v5.3` Agent Rules

> **Dev Workflow & Milestone Anchor:** Read `docs/V5_MILESTONES.md` (living scorecard, invariants, deletion ledger) and follow `docs/DEV_WORKFLOW.md`
> (Intersection-First fan-out across Antigravity + Codex `gpt-6.3-astra` + Claude `claude-opus-5-5`, plus Sol-HC `gpt-6.2-sol-healthcare` for scientific autopsies;
> single upfront Go/No-Go gate, Two-Patch Clean-Slate Rule, dual Codex+Claude diff audit before PRs, and pause before paid Coiled sweeps).

## Non-Negotiable Engineering Rules
1. **Branch Target & Boundaries:** All `v5` PRs target `feat/v501-phase2-host-eval-runner` (**never** `main`). Do not modify root `v2` files, read-only benchmark repos, or unrelated Coiled clusters.
2. **Anti-Bloat & Zero Zone-B Smuggling:** `ZONE_B_SCIENTIFIC_ALLOWLIST` in `tests/test_arch_complexity_budgets.py` is reserved exclusively for builder-facing scientific kernels (`calib_samplers`, `cea`, `sbc`, `acquire`, etc.). Do **not** place control-plane/audit/orchestration helpers in `v3/lib/` or loosen `zone_a_aggregate_ast` / `control_helper_aggregate_ast` in `tests/architecture_ratchet.json`. Any unallowlisted new file under `v3/lib/` is automatically enforced as Zone A.
3. **No Prose Regex Kill-Switches:** Never hard-block study publication on regex parsing of English prose (`untokenized_numbers` is advisory-only). Hard-block strictly on structural contract failures (unresolved/malformed `{{R:...}}` tokens, digest mismatch, cleanroom/schema violations, holdout seal breaches). Read `docs/V5_LESSONS_LEARNED.md` and `docs/VERIFIER_RULE_PRUNING_LOG.md` before proposing any new gate.
4. **Pre-Coiled Real-Artifact Preflight Required:** Before launching any Coiled sweep, run:
   ```bash
   python3 scripts/v5_smoke_suite.py --tier preflight --payload-dir <staged_dir> --live-eval-smoke
   ```
   Test real seams end-to-end (real `evaluate_stage2a_bundle -> sprint_coordinator -> sprint_evaluator`, real brief fixtures, real `.v5_payload` dry-runs) instead of mocking intermediate dictionaries.
5. **Advance Science Over Caging:** Prefer deleting brittle rules or fixing structural seams over stacking exception regexes.
6. **Hygiene & Review:**
   - Zero domain literals (diseases, pathogens, countries, products) in `v3/`, `cloud/`, `scripts/`, or fixtures.
   - Python `3.10+` AST compatible, `python -O` safe, `<= 140`-char code lines.
   - Audit PR diffs with `codex exec -m gpt-6.3-astra --sandbox read-only` (never Claude Haiku) before pushing.
   - Confirm `0` live Coiled clusters remain after cloud runs.

## Pre-PR Verification
```bash
pytest -q tests/test_arch_*.py tests/test_v5*.py
python3 -O -m pytest -q tests/test_v533_live_ab_hotfixes.py tests/test_v532_dmb_export_605.py
python3 scripts/v5_smoke_suite.py --tier preflight
```
