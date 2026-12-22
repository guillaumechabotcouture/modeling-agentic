# Multi-Model Intersection-First Development Workflow

Prevent LLM additive bloat and single-model blind spots by running independent frontier models in parallel and synthesizing their **simplest common core** — biasing toward deletion and structural invariants rather than taking the union of every model's proposals.

## Model Roster

- **Engineering default (3 models):** Antigravity + Codex (`gpt-6.3-astra`) + Claude (`claude-opus-5-5`).
- **Scientific / epidemiological autopsies (4 models):** Add Sol-HC (`gpt-6.2-sol-healthcare`) as a 4th specialist.
- **Review discipline:** Never use Claude Haiku for code or PR diff reviews.

## 4-Gate Development Loop

1. **Gate 1 — Design / Autopsy Fan-Out (Before Any Code):**
   Write a concise prompt requiring: (a) target scientific metric, (b) explicit **deletion / simplification budget**, (c) why every check is a structural contract rather than a prose heuristic, and (d) a `<2 min` local falsification test. Run `fanout.py` in parallel while Antigravity drafts its own independent proposal:
   ```bash
   python3 ~/.agents/skills/multi-model-swarm/scripts/fanout.py \
     --prompt-file <scratch>/prompt.md \
     --cwd <repo_or_worktree> \
     --out-dir <scratch>/swarm_out \
     --models codex,claude [--include-sol-hc]
   ```
   Verify every model exits `rc=0` in `<scratch>/swarm_out/manifest.json` before synthesizing.
2. **Gate 2 — Intersection Synthesis & Single Upfront Go/No-Go Gate:**
   Compare all proposals, explicitly **reject union-of-features committee bloat**, and present a 1-page synthesized spec + deletion budget + expected scientific delta to the user for **Go/No-Go approval** before writing milestone code. Once approved, execute Gates 3–4 and PR merge autonomously.
3. **Gate 3 — Constrained Implementation Under CI Ratchets (Single Agent or `/teamwork`):**
   Implement strictly to the approved minimal spec under mechanical Zone-A and `control_helper` AST ratchets (`tests/test_arch_complexity_budgets.py`, `tests/architecture_ratchet.json`). Hand approved specs + `docs/V5_MILESTONES.md` + repo rules to `/teamwork` to parallelize disjoint code, unit/parity tests, and `$0` offline falsification. Only race parallel worktrees across models on high-uncertainty architectural forks.
4. **Gate 4 — Dual Codex+Claude Diff Audit & Real-Artifact Preflight:**
   Run independent P0/P1/P2 diff audits via `fanout.py --models codex,claude` (Codex `gpt-6.3-astra` + Claude `claude-opus-5-5`), resolve valid findings without loosening AST ratchets, update `docs/V5_MILESTONES.md`, and pass both `pytest` (`python3` and `python3 -O`) and the real-seam preflight gate before merging:
   ```bash
   python3 scripts/v5_smoke_suite.py --tier preflight --payload-dir <staged_dir> --live-eval-smoke
   ```

## Anti-Drift & Continuous Hygiene Rules (Preventing Patch Accumulation)

- **Spec-Anchored Repo Truth (`docs/V5_MILESTONES.md`):** Read `docs/V5_MILESTONES.md` at the start of every session or `/teamwork` handoff, and update its measured scorecard + deletion ledger at the close of every milestone PR. Never rely on ephemeral chat history as the sole specification.
- **Two-Patch Clean-Slate Rule:** If the same seam fails twice across successive patches, stop stacking conditional hotfixes — reset context, restate the clean structural invariant from the spec, and consolidate or rewrite the seam cleanly once.
- **Separate Feature vs. Garbage-Collection / DRY PRs:** Keep feature PR diffs tightly scoped to the milestone spec; run dedicated small GC/DRY PRs before or between milestones when paying down AST budgets, and record an explicit retirement condition in `docs/V5_MILESTONES.md` for every temporary workaround.
- **Fresh Context Per Milestone:** Reset or compact conversation context between milestones so stale debugging assumptions never leak into the next milestone.

## Non-Negotiable Principles & Guardrails

- **Zero Bloat & Zero Zone-B Smuggling:** `ZONE_B_SCIENTIFIC_ALLOWLIST` in `tests/test_arch_complexity_budgets.py` is strictly for builder-facing scientific kernels (`calib_samplers`, `cea`, `sbc`, `acquire`, etc.). Never hide control-plane, audit, or orchestration logic inside `v3/lib/`, and never loosen `zone_a_aggregate_ast`, `control_helper_aggregate_ast`, or `zone_b_scientific_allowlist` without explicit user approval.
- **Zero Prose Regex Bandaging:** Never hard-block study publication on regex heuristics over free-form LLM prose (`untokenized_numbers` is advisory-only). Hard-block strictly on structural contract failures (unresolved/malformed `{{R:...}}` placeholders, bundle digest mismatch, schema/cleanroom violations, holdout seal breaches). Read `docs/V5_LESSONS_LEARNED.md` and `docs/VERIFIER_RULE_PRUNING_LOG.md` before proposing any new gate.
- **Test Real Adjacent Seams:** Never mock across adjacent control-plane seams when the real seam executes locally in `<1s`.
- **Branch & Workspace Boundaries:** All `v5` PRs target `feat/v501-phase2-host-eval-runner` — **never** merge `v5` to `main` (defer `v4` retirement and merge-to-main until `v5` breaks `>= 0.85` on DMB Track B Live E2E). Zero-touch legacy `v4` control plane, root `v2` workspace, read-only benchmark repos, and unrelated Coiled clusters.
- **Paid Cloud Pause Gate:** Always pause for explicit user Go/No-Go approval **before** launching any paid Coiled sweep (after `--tier preflight` passes), and confirm `0` live Coiled clusters afterward (`coiled cluster list`).
- **Code Hygiene:** Zero domain literals in `v3/`, `cloud/`, `scripts/`, or checked-in fixtures; Python `3.10+` AST compatible; `python -O` safe; `<= 140`-char code lines.
