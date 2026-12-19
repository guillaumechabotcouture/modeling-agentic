# Verifier Rule Pruning & De-Caging Log (Institutional Memory)

> **Purpose:** Record every verifier rule, AST heuristic, prose regex, or orchestrator gate **removed or demoted to warning** during the `v4.6.0`–`v4.7.0` de-caging refactor (PRs `#552` and `#553`), **why** it originally existed, **why** it was cut or demoted, **what replaces it today**, and **under what empirical evidence we would ever consider re-introducing a variant**.
>
> **Anti-Amnesia Policy:** Before adding a new hard verifier gate or re-hardening any rule below, check this ledger and run `python scripts/harness_autopsy.py <runs_root>` on recent Split-A runs. Default hierarchy:
> 1. **Prevent by construction** in `v3/lib/` (typed artifact writers, contract loaders, balanced thinners, cached suites).
> 2. **Verify physical/mathematical invariants** (Bucket A: conservation, convergence, SHA-256 byte-freeze, finite bounds, clean-room repro, CEA dominance, treated=billed flow).
> 3. **Delegate judgment / visual / prose checks** to the multimodal & semantic critics (Stage 4a / Stage 4b) or offline rubric grading (`v3/brief_assessment.py`).
> 4. **Only add a deterministic hard gate** if a failure mode recurs in **>=3 of 20** Split-A runs, cannot be prevented by construction in `v3/lib/`, AND has a near-zero false-positive rate.

---

## Quick-Reference Ledger

| # | Rule / Code / Function | Version & PR | Disposition | Replaced By |
|---|---|---|---|---|
| 1 | `holdout_seal.py` semantic JSON key/schema allowlist (`_validate_post_unlock_metadata_schema`, `_BENIGN_POST_UNLOCK_KEYS`) | `v4.6.0` (PR `#552`) | **Deleted** | Strict **byte-level SHA-256 freeze** of Stage-2a outputs (`calibration.json`, `calibration_fit.csv`, `pivotal_target_checks.json`) + separate post-unlock `output/holdout_eval.json` & `output/holdout_fit.csv` |
| 2 | `holdout_seal.py` narrow operator whitelist rejecting `not_in`, `notin`, `startswith`, etc. | `v4.6.0` (PR `#552`) | **Normalized** | Operator alias normalization (`not_in`/`notin`/`ne`, `eq`, `gt`/`ge`/`lt`/`le`, `startswith`/`endswith`, `contains`/`regex`) |
| 3 | `REPLICATE_IMBALANCE` recursive scanner (`_infer_expected_replicate_specs`, `_scan_json_replicate_balance`, `_scan_posterior_files_replicate_balance` in `v3/_verifier/common.py`, `calibration.py`, `policy.py`, `repro.py`) | `v4.7.0` (PR `#553`) | **Deleted (~400 LOC)** | Prevention by construction: `v3.lib.thin_replicates_balanced()` (Issue `#529`) + Stage 4a/4b audit |
| 4 | Negation-blind holdout prose regexes (`_UNTOUCHED_HOLDOUT_RE`, `_HO_CTX_PAT`, `_ONCE_VERB_PAT` in `common.py` & `policy.py` across `report.md`, `reproduce.py`, `publication_brief.md`) | `v4.7.0` (PR `#553`) | **Deleted from live verifier** | Structured `answer.json` (`holdout_looks`, `physically_sealed_holdout`) hard checks + byte-freeze `HOLDOUT_LOOKS_MISMATCH` + offline rubric `v3/brief_assessment.py` (`overclaim_single_look`) + Stage 4b critic |
| 5 | `check_unbilled_stock_freeriders` AST heuristic (`v3/_verifier/repro.py`, ~220 LOC) | `v4.7.0` (PR `#553`) | **Deleted** | Host **dynamic zero-uptake invariance probe** in `check_pre_unlock_frozen_probe` + Stage 2a.5 mechanistic critic compartment-lineage checklist + `TREATED_BILLED_MISMATCH` flow reconciliation |
| 6 | `check_policy_driver_advisories` AST heuristic (`v3/_verifier/repro.py`, ~160 LOC) | `v4.7.0` (PR `#553`) | **Deleted** | Stage 4a math/code critic + Stage 4b critic review of `model/reproduce.py` & `model/policy.py` |
| 7 | `CONV_WALL_STOP` hard failure (`v3/_verifier/calibration.py`, `common.py`, `snapshots.py`) | `v4.7.0` (PR `#553`) | **Demoted to warning** | Hard `CONV_ESS` (`<300` deep / `<50` standard), hard `CONV_RHAT` (`>1.20`), hard `STALE_CALIBRATION_MISMATCH` (if the run actually failed to converge, those catch it directly!) |
| 8 | `SATURATION_RATIO` hard failure (`train_wape < 0.05` vs `rolling_wape > 0.35`, `v3/_verifier/calibration.py`) | `v4.7.0` (PR `#553`) | **Deleted** | Hard `FIT_ROLLING_WAPE` (scale-invariant persistence-relative OOS gate) + Stage 4a overfitting audit |
| 9 | `ECON_RATIO_EXTREME` PPP/USD currency ratio heuristic (`v3/_verifier/policy.py`, `common.py`) | `v4.7.0` (PR `#553`) | **Deleted** | Stage 4a/4b economic plausibility review + `scenarios.csv` finite/sign/bound/CEA checks |
| 10 | Deep-mode ESS hard floor `500` / target `1000` (`v3/_verifier/calibration.py`) | `v4.7.0` (PR `#553`) | **Right-sized to `300` floor / `500` target** | Hard floor `300` (sufficient for <1% Monte Carlo SE on quantiles) + soft warning `300 <= ESS < 500` + `v3.lib.artifacts.write_calibration_bundle()` canonical `convergence` block |
| 11 | Synthetic-recovery ESS `<20` & crash hard `CONV_ESS` (`v3/_verifier/calibration.py`) | `v4.7.0` (PR `#553`) | **Demoted to warning (`<80` target)** | Advisory warning passed to Stage 4a critic; eliminates Goodharting where builders weakened synthetic tests just to pass ESS |
| 12 | Per-stream & panel `FIT_AMPLITUDE_COLLAPSE` & `FIT_NOISE_SPONGE` hard gates (`v3/_verifier/calibration.py`) | `v4.7.0` (PR `#553`) | **Demoted to Stage-4a warnings** | Hard `NEGATIVE_TRAIN_R2`, `FIT_TRAIN_WAPE`, `FIT_POOLED_TRAIN_WAPE`, `FIT_ROLLING_WAPE` + Stage 4a multimodal visual critic inspecting actual fit plots |
| 13 | `v3_coupling_probe()` train-row mismatch & `max_rel_diff_zero_vs_observed < 0.01` hard `COUPLING_FAIL` (`v3/_verifier/repro.py`) | `v4.7.0` (PR `#553`) | **Demoted to Stage-4a warnings** | Hard `COUPLING_FAIL` retained for **policy-scenario decoupling** (`scenarios.csv`), `same_engine_verified=False`, `counterfactual_direction_ok=False`, zero-uptake free-rider invariance, and tampered `calibration_fit.csv` regeneration |
| 14 | Collapsed/duplicate policy arm hard failure & `report.md < 8 KB` hard failure (`v3/_verifier/policy.py`) | `v4.7.0` (PR `#553`) | **Demoted to warnings (`<2 KB` report warn)** | Stage 4b critic review + `scenarios.csv` CEA/bounds + `answer.json <-> report.md` 90% numeric traceability hard gate |
| 15 | Post-unlock clean-room requirement to re-sample byte-frozen Stage-2a `calibration.json`/`calibration_fit.csv` in `reproduce.py` (`v3/_verifier/repro.py`) | `v4.7.0` (PR `#553`) | **Replaced by RO frozen staging** | `_stage_frozen_stage2a_outputs()` stages SHA-256-verified Stage-2a outputs read-only (`0444`, `<=64 MiB`) via `DMB_FROZEN_STAGE2A_DIR` + AST ban on post-unlock sampler imports in `check_post_freeze_boltons` |
| 16 | Recursive `calibration.json` ESS/R-hat crawler on typed bundles (`v3/_verifier/calibration.py`) | `v4.7.0` (PR `#553`) | **Fast-pathed when `schema_writer == "v3.lib.artifacts.v1"`** | Canonical `convergence` block emitted by `v3.lib.artifacts.write_calibration_bundle()` (legacy recursive crawler retained only for hand-written JSON) |
| 17 | `_audit_frozen_draws_split_rhat` hard-blocking full Stage 2a on rolling-fold & zero-weight/rejected draw files (`v3/_verifier/calibration.py`) | `v4.8.2` (PR `#572`) | **Scoped to active full-train draws** | Rolling-fold draw files (`fold*`/`rolling`/`ro*`/`cv*`, preserving active hyp names matching those tokens) emit advisory `frozen_fold_draws_split_rhat_max` warnings; pre-unlock rejected/zero-weight draw files are skipped while active full-train & post-unlock disqualifications remain fail-closed |
| 18 | Standalone non-abstention `STAGE2A_STATUS_NOT_READY` triggering 2–4h repair & `G1` churn (`v3/orchestrator.py`, `v3/lib/artifacts.py`) | `v4.8.2` (PR `#572`) | **Early-exit to Stage 2a.5 with caveats** | `write_calibration_bundle()` auto-derives host-aligned `stage2a_status`; orchestrator exits repair loop early (`stage2a_advisory_status_only`) when all host deterministic gates pass and verdict containers are non-abstention/complete, surfacing `scoped_exploratory_override=True` in `policy_gate.json` |
| 19 | Redundant `G1_structural` autopsy/repair loop enabled by default (`v3/orchestrator.py`) | `v4.8.3` | **Retired by default (`enable_g1_structural_autopsy=False`)** | Unified 2-loop Stage 2a repair (bounded Loop 1 technical repair + Loop 2 Stage 2a.5 multimodal/mechanistic review & fresh-frame backtrack); opt-in flag retained |
| 20 | Linear `FIT_ROLLING_WAPE > 1.25` hard-blocking extreme small-denominator regime crashes (`v3/_verifier/calibration.py`) | `v4.8.3` | **Persistence + WIS + coverage aware** | Downgrades to caveat warning ONLY when carry-forward persistence WAPE `>= 2.0`, model cuts WAPE by `>= 50%`, beats persistence on WIS (`<= 0.80x`), has `< 40%` zero collapse, and achieves `>= 70%` 95%-PI coverage (`>= 4` rows); true blowouts losing to persistence remain 100% hard-blocked |
| 21 | Un-deduplicated multi-critic `A4` finding flood & permanent `pre_policy` carry-over (`v3/claim_review.py`, `v3/orchestrator.py`) | `v4.8.2`–`v4.8.3` (PR `#572` / `#574`) | **TF-IDF dedup + batched recheck + vintage rubric** | Zero-dependency TF-IDF cross-critic deduplication (`merged_from_ids` alias coalescing), Stage 4a impact-prioritized repair, `<= 30`-item batched recheck, verified `evidence_limited` preservation, and explicit bug vs historical-vintage separation |

---

## Detailed Reasoning & Re-Introduction Criteria

### 1. Holdout Seal Metadata Allowlist -> Strict Byte-Freeze (`v4.6.0`, PR `#552`)
- **Original motivation:** Prevent post-unlock agents from smuggling re-calibrated parameters into `output/calibration.json` while claiming they only appended holdout metrics.
- **Why cut:** Maintaining an ever-growing allowlist of "benign" JSON keys caused **8 false `holdout_looks >= 2` poisonings** across 112 unique historical Split-A runs (`scripts/harness_autopsy.py`) whenever a legitimate post-unlock script added an innocuous diagnostic field (Issue `#528`).
- **Replacement:** Stage-2a outputs (`calibration.json`, `calibration_fit.csv`, `pivotal_target_checks.json`, posterior draw files) are strictly **byte-frozen** (SHA-256 hashed + `chmod 0444`). Post-unlock evaluation writes exclusively to separate files (`output/holdout_eval.json`, `output/holdout_fit.csv`) via `v3.lib.artifacts.write_holdout_eval()`.
- **When to reconsider:** Never revert to a JSON-key allowlist; byte-freeze is both strictly stronger (zero smuggling) and strictly simpler (zero false positives).

### 2. `REPLICATE_IMBALANCE` Scanner (`v4.7.0`, PR `#553`)
- **Original motivation (Issue `#529`):** Naive prefix slicing (`draws[:400]`) over concatenated multi-replicate posterior arrays silently dropped later replicates, collapsing multi-replicate uncertainty.
- **Why cut:** Required ~400 LOC of heuristic key/column guessing across JSON, CSV, and `.npz` files that repeatedly collided with CRN simulation replicate counts (`n_replicates=16` vs `n_chains=4`), catalog lists, and float-typed integer columns.
- **Replacement:** `v3.lib.thin_replicates_balanced()` prevents prefix-slice replicate dropping by construction (round-robin interleaved stratified thinning).
- **When to reconsider:** Only if `harness_autopsy.py` or Stage 4a reviews catch dropped replicates in >=3/20 runs *even when* `thin_replicates_balanced()` is available — in which case prefer adding replicate-balance validation inside `v3.lib.artifacts.write_calibration_bundle()` rather than resurrecting recursive file crawlers.

### 3. Negation-Blind Holdout Prose Regexes (`v4.7.0`, PR `#553`)
- **Original motivation:** Catch stale "scored once on an untouched holdout" prose in `report.md`, `reproduce.py`, or `publication_brief.md` after `holdout_looks >= 2` or Phase-2 unblinded recalibration.
- **Why cut:** Regexes over natural language cannot reliably parse negation, counterfactuals, or methodological discussion ("unlike a single-look untouched holdout..."), triggering brittle Stage 3 / Stage 5 repair loops on honest text.
- **Replacement:**
  - Machine-readable fields (`answer.json` `holdout_looks`, `scope_declarations.physically_sealed_holdout`) remain hard-gated against `holdout_seal_audit.json`.
  - Offline benchmark rubric `v3/brief_assessment.py` keeps `overclaim_single_look` scoring for paper/benchmark audits without blocking live runs.
  - Stage 4b critic checks prose honesty with full semantic context.
- **When to reconsider:** Only if offline `brief_assessment.py` shows `overclaim_single_look` recurring in >=15% of completed runs despite Stage 4b critic review — and even then, address via structured brief templates / critic prompt rather than raw prose regexes.

### 4. AST Heuristics (`check_unbilled_stock_freeriders`, `check_policy_driver_advisories`) (`v4.7.0`, PR `#553`)
- **Original motivation (Issues `#526`, `#527`):** Catch pooled recovered compartments receiving unbilled `(1 - ve)` protection or silent `min(hr, 1.0)` clamping in unfrozen policy drivers.
- **Why cut:** ~382 LOC of brittle variable-name regexes over Python ASTs (`R`, `ve`, `hr`, `_or_`, intermediate aliases) generated repeated false positives on legitimate variable names (e.g., natural partial immunity, `prob_death_or_hosp`) while missing semantically equivalent refactored expressions.
- **Replacement:**
  - Dynamic **host zero-uptake invariance probe** in `check_pre_unlock_frozen_probe` directly executes `simulate(uptake=0, ve=0)` vs `simulate(uptake=0, ve=0.8)` to catch free-rider stock effects behaviorally without variable-name guessing!
  - `check_lever_flow_audit` reconciles `treated_flow`, `billed_flow`, and `scenarios.csv` costs numerically.
  - Stage 2a.5 mechanistic critic explicitly audits compartment lineage before freeze.
- **When to reconsider:** Never resurrect variable-name AST heuristics; if a new behavioral failure recurs in >=3/20 runs, add a **dynamic behavioral invariant probe** or a `v3/lib/` helper instead.

### 5. `CONV_WALL_STOP`, `SATURATION_RATIO`, `ECON_RATIO_EXTREME` (`v4.7.0`, PR `#553`)
- **Original motivation:** Flag samplers that hit `max_wall_s`, overly smooth in-sample fits with poor rolling OOS WAPE, and hyperinflation PPP/USD blowups.
- **Why cut/demoted:**
  - `CONV_WALL_STOP` duplicated `CONV_ESS` / `CONV_RHAT` and falsely failed samplers that had already converged or cleared floor before a nominal wall deadline; now warns while `CONV_ESS`, `CONV_RHAT`, and `STALE_CALIBRATION_MISMATCH` enforce actual posterior quality.
  - `SATURATION_RATIO` penalized legitimate low-noise fits with structural regime shifts on rolling folds; `FIT_ROLLING_WAPE` already enforces persistence-relative OOS skill directly.
  - `ECON_RATIO_EXTREME` guessed currency pairs from column substrings (`_usd` vs `_ppp`), misfiring on heterogeneous denominators or parallel-market FX regimes; delegated to Stage 4a/4b economic review.
- **When to reconsider:** Only if `harness_autopsy.py` shows a concrete regression in convergence quality (`CONV_ESS`/`CONV_RHAT` passing while true posterior failed) or systematic FX blowups in >=3/20 runs.

### 6. Demoted Calibration Heuristics (Deep ESS `500->300`, Synthetic ESS, Amplitude Collapse / Noise Sponge, Probe Train-Row Mismatch) (`v4.7.0`, PR `#553`)
- **Original motivation:** Prevent under-sampled deep posteriors, flat-line models, over-inflated predictive intervals, and decoupled `reproduce.py` shims.
- **Why demoted / right-sized:**
  - Live telemetry over 112 unique Split-A runs (`scripts/harness_autopsy.py`) showed **182.9 min / 367.1 min (50%) of total wall-clock** was spent in repair stages (`88` total rollbacks), heavily driven by ESS `500/1000` churn (`18` runs, `35%` rollback rate, `271.8m` mean repair) and per-stratum amplitude/noise-band false positives on stochastic/intermittent series.
  - Hard-gating synthetic-recovery ESS induced Goodharting (agents simplifying synthetic recovery tests rather than improving the sampler).
  - Hard-gating single-trajectory `v3_coupling_probe()` train-row parity against multi-draw posterior-median `calibration_fit.csv` caused repeated false `COUPLING_FAIL` errors on stochastic/ensemble models.
- **Replacement:**
  - Deep ESS hard floor `300` / target `500` (with canonical `convergence` block via `write_calibration_bundle`).
  - Hard gates retained for `NEGATIVE_TRAIN_R2`, `FIT_TRAIN_WAPE`, `FIT_POOLED_TRAIN_WAPE`, `FIT_ROLLING_WAPE`, **policy-scenario coupling** (`scenarios.csv`), and **tampered `calibration_fit.csv` regeneration**.
  - Amplitude collapse, wide noise bands, synthetic-recovery ESS `<80`, and train-row probe divergences emit structured warnings directly into Stage 4a (where the multimodal visual + math critics inspect actual plots and code).
- **When to reconsider:** Monitor via `scripts/harness_autopsy.py` and benchmark grading (`v3/brief_assessment.py` + Split-B rubric). If flat-line / noise-sponge models slip past both `FIT_POOLED_TRAIN_WAPE` AND Stage 4a visual critic in >=3/20 runs, tighten the Stage 4a visual critic rubric first before considering any numeric threshold change.

### 7. RO Frozen Stage-2a Staging vs Full Re-Sampling in Clean-Room `reproduce.py` (`v4.7.0`, PR `#553`)
- **Original motivation:** Ensure `reproduce.py` cannot read unverified cached pickles or stale `output/` files when run offline.
- **Why changed:** Requiring `reproduce.py` to re-run a 10–30 minute MCMC/SMC calibration from scratch during clean-room verification *after* Stage-2a outputs were already SHA-256 byte-frozen wasted wall-clock and encouraged builders to write cheap shortcut samplers inside `reproduce.py`.
- **Replacement:** `_stage_frozen_stage2a_outputs()` verifies SHA-256 hashes from `holdout_seal_audit.json` (`pre_holdout_core_hashes` / `pre_holdout_state_hashes`), stages only verified files (`<=64 MiB`) read-only (`0444`) into `DMB_FROZEN_STAGE2A_DIR`, and `check_post_freeze_boltons` bans post-unlock sampler imports (`v3.lib.calib_samplers`, `run_calibration_suite`, `emcee`, `pymc`, etc.). `reproduce.py` deterministically regenerates `scenarios.csv`, `holdout_fit.csv`, `sensitivity.json`, and `answer.json` from the frozen draws.
- **When to reconsider:** Only if a clean-room integrity audit discovers a path where unverified Stage-2a files bypass SHA-256 verification (which would be a bug to fix inside `_stage_frozen_stage2a_outputs()`, not a reason to re-require redundant post-unlock MCMC).

### 8. Stage-2a Gate Simplification, `G1` Retirement & `A4` Triage (`v4.8.2`–`v4.8.3`, PR `#572`, Issues `#573` & `#574`)
- **Original motivation:** Prevent unconverged posterior draws, incomplete Stage-2a calibrations, catastrophic rolling-origin forecasts, and unfixed cross-critic defects from entering Stage 2b policy evaluation.
- **Why narrowed / simplified:** Forensic audit of 10 consecutive Coiled production runs (`tb-w6-01..06`, `v470`, `v472`) showed **60% (6/10) blocked before Stage 2b**, including **4/6 healthy empirical fits (`train WAPE = 0.07–0.15`, `ro WAPE = 0.10–0.15`)**, while **4/5 `G1_structural` runs ended in `rollback_stop` or `stop_diminishing`** (`60–131m / $15–$36` wasted each) and uncapped multi-critic reviews produced **113–114 un-deduplicated findings** (`63–84` open) causing 100% Stage-5 quarantining (`#574`).
- **Replacement:**
  - Active full-train `CONV_RHAT`, `CONV_ESS`, `SURROGATE_FIDELITY`, `TAIL_EXPLOSION`, `SOLVER_NON_CONSERVATION`, `NEGATIVE_TRAIN_R2`, `dt_fit == dt_prod` parity, and persistence-losing `FIT_ROLLING_WAPE` blowouts remain **100% Bucket A fail-closed**.
  - Rolling-fold draw files are reported as advisory `frozen_fold_draws_split_rhat_max`, standalone advisory `STAGE2A_STATUS_NOT_READY` exits repair early into Stage 2a.5 (`stage2a_advisory_status_only`), `G1_structural` defaults off (`enable_g1_structural_autopsy=False`), extreme small-denominator regime crashes (`persistence WAPE >= 2.0`) that beat persistence by `>= 50%` on WAPE & WIS with `>= 70%` 95% coverage downgrade to a caveat warning, and `A4` findings are TF-IDF deduplicated + impact-prioritized + batched (`<= 30`/chunk) with conservative fail-closed alias coalescing.
- **When to reconsider:** Monitor via Tier-0 offline replay and `scripts/harness_autopsy.py`. Never re-enable `G1_structural` by default unless Stage 2a.5 fresh-frame backtrack demonstrates systematic failure on a class of structural defects that `G1` uniquely resolved in `>= 3/20` runs.

### 9. Phase-0 Anti-Bloat Freeze: Hard Removal of Retired `G1`, Dead Tradeoff Branch & Demoted Hard Codes (`v4.8.4`)
- **Original motivation:** `G1_structural` autopsy/repair, its `evaluate_repair_progress(..., allow_structural_wape_tradeoff=True)` exception (`structural_wape_breakthrough`), and demoted hard-code remnants (`FIT_AMPLITUDE_COLLAPSE`, `FIT_NOISE_SPONGE`, `CONV_WALL_STOP`) remained in `v3/` as opt-in/unreachable dead code after v4.8.2–v4.8.3 retirement.
- **Why removed:** Dead opt-in paths and unreachable branches inflate Zone-A control-plane complexity (`-1,222` AST nodes removed across `orchestrator.py`, `snapshots.py`, `policy.py`, `cli.py`, `prompts/`) and drift silently across refactors (e.g., `v3/lib/contracts.py` schema divergence vs `v3/_verifier/policy.py`).
- **Replacement:**
  - Deleted `enable_g1_structural_autopsy`, CLI `--enable-g1-autopsy`/`--disable-g1-autopsy`, `STAGE2A_G1_*` prompts, `_FIT_AMPLITUDE_DIRECTIVE`, `_g1_repair_status` plumbing, and the dead `allow_structural_wape_tradeoff` / `_CRITICAL_TECHNICAL_HARD_CODES` branch in `v3/snapshots.py`.
  - Removed unreachable demoted entries from `_CATASTROPHIC_CAL_CODES`, `CAVEAT_PUBLISHABLE_CODES`, `panel_tallies`, and prompt templates (retaining `_FAILURE_CODE_RULES` classification entries in `common.py` solely for historical replay compatibility).
  - Enforced permanently by 4 stdlib mechanical CI architecture gates (`tests/test_arch_*.py` + `tests/architecture_ratchet.json` + `fetch-depth: 0` monotonicity in `.github/workflows/ci.yml`).
- **When to reconsider:** Do not re-introduce retired G1 branches or ad-hoc tradeoff flags; any new control-plane toggle must register under `EXPERIMENTAL_FLAG_EXPIRY` with a mandatory `(major, minor)` expiry version.
