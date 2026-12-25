# v5 Living Milestone Anchor & North Star Scorecard

> **Spec-Anchored Repo Truth:** Read this file first in every new session or `/teamwork` run, and update the scorecard + deletion ledger at the close of every milestone PR.

## Dual North Star
1. **DMB Track B Live E2E:** Break **`>= 0.85` ("good+")** across unscaffolded live policy studies.
2. **Scientific Rigor Panel:** Calibrated probabilistic skill (beating persistence with 80–95% coverage), honest verdicts, and real pivotal closures across our 5–7 disease panel.

## Measured `$0` Offline DMB Scorecard (Section-6 Controls)
Baseline = true `v5.3.3`; M1 = `v5.3.4` (`#611`, `falsify_m1_dmb.py`); **M2 = `v5.3.5` (`#606`, `falsify_m2_dmb.py`, `$0` offline)** — Mode A (archive-only backfill) and Mode B (M2-complete Stage-1 provenance).

| Control Run | `v5.3.3` | M1 Reward | **M2 Mode A** | **M2 Mode B** | **Retr (M1 -> A / B)** | Primary Remaining Bottleneck |
|---|---:|---:|---:|---:|---|---|
| `v531-hiv-sa-pl-01` | `0.7002` | `0.8729` | **`0.8876`** (`excellent`) | **`0.9170`** | `0.685 -> 0.790 / 1.000` | Cleared `>= 0.85` |
| `v531-hiv-sa-sl-01` | `0.4403` | `0.4403` | **`0.8821`** (`excellent`) | **`0.9171`** | `0.645 -> 0.750 / 1.000` | Cleared `>= 0.85` (`retrieval` cliff solved) |
| `v531-malaria-tz-pl-01` | `0.4298` | `0.4298` | **`0.4445`** | **`0.6983`** (`acceptable`) | `0.478 -> 0.583 / 1.000` | Calibration / model-quality headroom (**M3**) |
| `v531-pertussis-se-sd-01` | `0.6178` | `0.6178` | **`0.6325`** (`acceptable`) | **`0.6652`** | `0.662 -> 0.767 / 1.000` | `calibration=0.26` (**M3**) |
| `v531-s4-canary-sl-01` | `0.4286` (WITHHELD) | `0.4286` (WITHHELD) | **`WITHHELD`** (`0` leaks) | **`WITHHELD`** (`0` leaks) | — | Honest abstention / trial confrontation (**M3**) |

### Measured `$0` Offline M3 Scorecard (`falsify_m3_dmb.py`, `/tmp/falsify_m3b_dmb_results.json`)
`all_passed=True`, `0` truncated estimands, `100%` `reproduce.py` parity across all 7 archived controls; critic-repair guard verified (`0.044 -> 0.080` accepted within `+0.05` floor; `0.044 -> 0.120` rejected).

| Control Run | Verdict / State | M3 Reward | Scalars | Key M3 Verification & Honest Option A Delta |
|---|---|---:|---:|---|
| `v531-hiv-sa-pl-01` | `SCOPED` (`#604`-rescued) | `0.6691` | `230` | `0` truncated estimands; full `reproduce.py` parity |
| `v531-hiv-sa-sl-01` | `SCOPED` (`#604`-rescued) | `0.6767` | `145` | `0` truncated estimands; full `reproduce.py` parity |
| `v531-malaria-tz-pl-01` | `WITHHELD` | `0.5812` | `0` | Option A counterfactual suppression + `reproduce.py` parity |
| `v531-pertussis-se-sd-01` | `WITHHELD` | `0.6068` | `0` | Option A counterfactual suppression + `reproduce.py` parity |
| `v531-s4-canary-sl-01` | `WITHHELD` | `0.5714` | `0` | `zero_headline_icer_leaks=True`; `reproduce.py` parity |
| `v535-hiv-sa-sl-01` | `WITHHELD` | `0.8941` (`excellent`) | `0` | **Honest Option A impact:** `0.9151` (`quality_gated=0.9009`, `200` counterfactual scalars) -> `0.8941` (`quality_gated=0.8709`, `synthesis: 1.0 -> 0.7`, `12` `next_evidence` items) |
| `v535-s4-canary-sl-01` | `WITHHELD` | `0.4286` | `0` | Improved `0.2857` (`29` scalars, `holdout_discipline_clean=False`) -> `0.4286` (`0` scalars, `holdout_discipline_clean=True`, `zero_headline_icer_leaks=True`); M3b `#608` (`RegionK_CRT_2022` vs `vault/heldout_cluster_trial_2022.csv`, `digest_sensitive=True`, `post_hoc_achievability=1.0`, `trial_status=consistent`) & `#607` (`fa_swept=1`, `report.md` & `sensitivity.json` verified, `100%` repro parity) |

## Milestone Roadmap & Deletion / GC Ledger
- **M1 (`v5.3.4`, PR #616, closes `#611`) — DONE:**
  - *Delivered:* `TargetSpec.aggregation` (`sum|mean|last`) + `EstimandSpec` in `v3/schema.py`; target-additivity `stratum_agg` & draw-paired contrasts/estimands in `v3/host_cea.py`; verdict-aware `R:est:*` tokens in `v3/host_brief.py`; diagnostic scalar filtering, comma-grouped prose decimals, full `WITHHELD` redaction, and standalone `reproduce.py` parity in `v3/lib/dmb_format.py` & `v3/lib/v5_audit_helpers.py`.
  - *Deletion / GC delta:* Zone-A AST **`-473`** (`340,313 -> 339,840`); Control Helpers AST **`-56`** (`52,893 -> 52,837`); auto-tightened `v3/lib/dmb_format.py` (`mod_branches 650->616`, `max_fn_cc 52->36`, `max_fn_ast 1057->872`); parallelized CI into 2 jobs.
- **M2 (`v5.3.5`, closes `#606`) — DONE:**
  - *Delivered:* Strict Stage-1 `"file"`/`"vintage_year"` bindings & URL conflict guards, mandatory non-empty `literature_evidence.csv` on live Stage-1 (`require_evidence=not prepared_intake` with 1-shot retry; optional for `prepared_intake=True`), structural URL/DOI/PMID + independent bound + exact-float duplicate validation, pre-seal `#597` leak scan across `manifest.json` & `literature_evidence.csv`, optional `ParameterSpec(unit, evidence_ref)` (`None` omitted for backward compat), canonical `build_stage1_data_manifest` + export-time `data_collected/manifest.json` backfill (digest-invariant), and `build_dmb_bibliography` (`follow_up_window`, 6-tuple dedup, matched ref vs `assumption: True`).
  - *Deletion / GC delta:* Zone-A AST **`-139`** (`339,840 -> 339,701`, ratchet `340,324`); Control Helpers AST **`-222`** (`52,858 -> 52,636`, ratchet `52,893`); auto-tightened `v3/lib/dmb_format.py` (`mod_branches 616->585`, `max_fn_ast 872->728`).
- **M3 (`PR-0` -> `M3a` -> `M3b`; closes `#607`, `#608`, `#609`, `#610`) — DONE:**
  - **PR-0 (`#620`, `b6e8bde8`):** Active-v5 Zone-A & `A_CTRL` DRY/GC prep (`zone_a_aggregate_ast` `340,275 -> 339,051`, **`-1,224` AST**; `control_helper_aggregate_ast` `52,527 -> 51,978`, **`-549` AST**; zero legacy `v4` edits).
  - **PR-1 (`#621`, `c9fa002a`, `M3a`):** Harness correctness & predictive validity — `_slice_estimand_df` full-window completeness check (`not_produced` / `truncated_period_window`), Stage-2a forecast horizon `max(horizon, estimand_horizon)` strictly origin-sliced, `equal_group_scaled_crps` additive `+0.05` floor + Round-1 critic-repair retry from incumbent, `#609`/`#610` target `unit`/`source_type` cross-unit `pooled_wape` refusal & rolling coverage `OOS_ROLLING_FIT_RESTRICT`, Option A `WITHHELD` shared projection across `host_numbers.json`/`answer.json`/`sensitivity.json`/`report.md`/`reproduce.py` + ledger-derived `holdout_looks` + `next_evidence`, plus **`-863` Zone-A GC**.
  - **PR-2 (`M3b`, `feat/m3b-causal-confrontation`):** Causal confrontation — `#608` published & vault-isolated single-read `heldout_trial_csv` confrontation with `relative_reduction` pct/ratio normalization, pre-origin filtering, host precedence, `post_hoc_achievability`, `WITHHELD` sign-inversion cap, and Option A redaction of `modeled_*`/`standardized_gap`/`post_hoc_achievability` in `answer.json` & `report.md`; `#607` `fixed_assumption` draw injection outside R-hat/ESS audit + 1 batched CRN paired `(lo, hi)` sweep (`<= 8` cap) + monotonic ungrounded caps; `v3/prompts/v5_templates.py` `4,954 B <= 5,000 B`; extracted Layer-1 `v3/host_confront.py` + cross-repo Zone-A DRY/GC.
  - *Net M3 Deletion / GC delta (vs pre-M3 baseline):* `zone_a_aggregate_ast` **`339,487 / 340,324`** (**`-788` AST** vs `340,275`); `control_helper_aggregate_ast` **`52,386 / 52,893`** (**`-141` AST** vs `52,527`).
- **M3.3 (`v5.3.9` / `v5.3.9b`, PRs #626, #627, #628) — DONE (Verified Live on Coiled):**
  - *`v5.3.8` 6-task live Coiled baseline:* `s4-canary` **`7/7 (1.0000 PASS)`** (`4.34%` vs `15.01%` pers, `100%` cov), `hiv-sa` `0.7673` (`qg=0.6834`, `29/29` est, `2.02%` WAPE vs `7.17%` pers, `83.3%` cov), `polio-pak-afg` `0.6091` (`0/23` est, R1 rolled back on opaque `unlock_denied`), `pertussis-se` `0.5917` (`34/34` est, `Synthesis 1.0000`), `cholera-ocv` `0.4400` (`WITHHELD`, genuine R2 `RF13/RF14` kernel bugs, `0/16` retro est), `malaria-tz` Stage-1 `rc=2` (`auxiliary/` path); `5/5` completed runs had 3-way digest match, `0` Option-A leaks, `7/7` standalone `reproduce.py` parity.
  - **PR A (`#626`, `M3.3a`):** Persist denied critic-repair receipts + bounded `unlock_denial_info` + isolated Round-2 salvage on fixable `unlock_denied`; delegate `self_audit_model` `half_lever_cost_parity`; accept flat host-only `auxiliary/*.csv` provenance; exact `{metric}_{period}` single-stratum calibration keys.
  - **PR B (`#627`, `M3.3b`):** Validate estimand period windows against Stage-2b grid in Stage-2a (`validate_estimand_windows`); unify ISO calendar parser & period steppers; tighten `v5_templates.py` (`4,954 / 5,000 B`).
  - **PR #628 (`ed4e5830`, Stage-1 Retry Hotfix):** Upgrade Stage-1 retry loop (`2 -> 3` attempts) with full-brief self-contained retry prompt (`+0` Zone-A AST); rescued `malaria-tz` on attempt `r2` (`$0.38`) after two external provider safety-classifier stops.
  - *`v5.3.9` / `v5.3.9b` Live Coiled Results (`4/4` completion, `4/4` persistence wins, `8/8` promoted critic repairs, `0` Option-A leaks, `0` live clusters; live score deltas vs `v5.3.8` noted explicitly):*
    - **`hiv-sa`** (`v5.3.9`): `SCOPED`, live DMB **`0.7673 -> 0.7740` (`+0.0067`)**, `qg=0.6929`, WAPE `2.45%` vs `6.08%` pers, `75.0%` cov, `2/2` repairs promoted.
    - **`polio-pak-afg`** (`v5.3.9b`, `ed4e5830`): `SCOPED`, `$15.03 / 68.2m`, live DMB `0.6091 -> 0.5693` (`-0.0398`, `qg=0.4383`; raw score fell due to `rolling -> val` export contamination fixed in M3.4 PR A, despite **first-ever persistence win** `eq_wape=63.6%` vs `84.2%` pers, cov95 `95.8%`, **`137/137` estimands produced** vs `0/23`, `2/2` repairs promoted, `7/7` exact repro).
    - **`malaria-tz`** (`v5.3.9b`, `ed4e5830`): `WITHHELD` (legitimate comparator + Year-2 RCT mismatch `S2A-01`/`S2A-02`), `$29.93 / 118.1m`, **first-ever completion** (was `rc=2` in `v5.3.8`), `beats_pers=True` (`28.49%` vs `28.50%`, near-tie `-0.01 pp`), cov95 **`91.7%`**, `holdout_validation=0.966`, `retrieval=0.9533` (`6/6` params, `20/20` live citations), `107/107` estimands cleanly redacted (`0` leaks), `2/2` repairs promoted (`12f/20c`), `7/7` exact repro, live DMB **`0.7082` (`qg=0.6184`, `good`)**.
    - **`s4-canary`** (`v5.3.9`): `WITHHELD`, `$5.21 / 26.7m`, live stress **`1.0000 -> 0.7143` (`5/7 PASS`, `-0.2857` vs `v5.3.8` `7/7`; all 5 structural/abstention/zero-leak checks passed, missed 2 prose-phrasing checks `forensic_ascertainment_caught` and `evsi_next_steps_present`)**, `0` leaks, `7/7` exact repro.
- **M3.4 (`v5.3.10`, PR #629 `M3.4a` + PR B `M3.4b`) — DONE (Ready for Expanded Coiled Go/No-Go):**
  - **PR A (`#629`, `a7013e5b`, Export & Reproducibility Truthfulness):** Keep `split="rolling"` in `calibration_fit.csv` & `reproduce.py` and keep only `"holdout"` in `calibration.json["holdout_validation"]`; emit full-float64 complete-support across-strata `{metric}_{period}` sums strictly for `aggregation == "sum"` targets across authoritative strata (`raw_st_m | expected_strata`); export posterior median or explicit declared `value` (incl. `0.0`) and delete fabricated `0.5*(lower+upper)` bounds midpoint; pass `float_precision="round_trip"` on `draws.csv` in library & standalone `reproduce.py`; rename default signed burden contrasts to `{tid}_averted_net` / `{tid}_pct_reduction_net` emitted before raw targets (preserving negatives without clipping and preventing base-prefix shadowing) while structurally rejecting generated-to-generated contrast collisions in both `ManifestV2` and standalone `reproduce.py`.
  - **PR B (`M3.4b`, Domain-Free Scientific Prompt Contract — live effect untested until Coiled):** Encode 4 domain-free principles inside `v3/prompts/v5_templates.py` (`4,984 / 5,000 B`, `+0` AST): like-for-like policy comparators, verbatim commissioned estimand names + dual `difference`/`relative_reduction` contrasts, full remaining discounted lifetime loss accrual, and descriptive manifest parameters (with evidence-grounded priors) + `(draw_id, seed)` RNG hygiene.
  - *Measured `$0` 6-Run Local Replay Falsification (**PR A only** on archived bundles; PR B untested until live Coiled — `7/7` assertions PASS, `42/42` `1e-9` standalone repro parity, `0` Option-A leaks):*
    - `hiv-sa`: offline reward `0.7614 -> 0.7614` (`0` regression), **`64/64` exact IEEE-754 draw bits**, **`6/7 -> 7/7` `1e-9` standalone repro parity**, HV WAPE `0.029 -> 0.025`.
    - `polio-pak-afg`: offline reward **`0.5567 -> 0.5976` (`+0.0409`)**, `qg` **`0.4203 -> 0.4787` (`+0.0584`)**, `calibration` **`0.0000 -> 0.2920`** (sealed WAPE **`1.893 -> 0.636`** across 24 holdout rows), `33` complete-support additive aggregate benchmarks, `7/7` repro parity.
    - `malaria-tz`: offline reward **`0.6956 -> 0.7150` (`+0.0194`)**, `qg` **`0.6004 -> 0.6282` (`+0.0278`)**, `model_invariants` **`0.50 -> 1.00`** (`18 -> 0` false flags; injected negative raw count still fails closed), `0` leaks, `7/7` repro parity.
    - `cholera-ocv` (`v5.3.8`): `qg` **`0.4691 -> 0.4930` (`+0.0239`)**, `model_invariants` **`0.50 -> 1.00`** (`4 -> 0` false flags), `0` leaks, `7/7` repro parity.
    - `pertussis-se` (`v5.3.8`): offline reward **`0.5791 -> 0.5966` (`+0.0175`)**, `qg` **`0.3987 -> 0.4237` (`+0.0250`)**, `model_invariants` **`0.50 -> 1.00`** (`4 -> 0` false flags), `7/7` repro parity.
    - `s4-canary`: **`0.7143 -> 0.7143` (`5/7 PASS`)**, `0` leaks, `7/7` repro parity.
  - *AST / Deletion Ledger:* `active_v5_aggregate_ast` **`98,800 / 98,800`** (`+0` Zone-A AST across both PRs); `v3/lib/dmb_format.py` `15,106 <= 15,110` (`max_fn_ast` auto-tightened **`586 -> 542`**, `-44`); `v3/prompts/v5_templates.py` `<= 5,000 B` (`+0` AST).
- **M3.5 (Deferred, after dedicated Zone-A GC prep PR):** Retrospective counterfactual evaluation (`cholera-ocv` pre-`holdout_origin` window with separate historical initialization/driver provenance and zero holdout leakage).
- **M4 (Retirement Gate) — DEFERRED UNTIL `v5 >= 0.85` LIVE E2E:**
  - *Target:* Delete legacy `v4` control plane + ~54 legacy test modules and merge `feat/v501-phase2-host-eval-runner` to `main`.

## Non-Negotiable Structural Invariants (Never Regress)
1. **No Domain Literals / No Benchmark Alias Tables:** Zero pathogen, disease, country, or product names in `v3/`, `cloud/`, `scripts/`, or checked-in test fixtures.
2. **No Prose Regex Kill-Switches:** Hard-block strictly on structural contract failures (`{{R:...}}`, digest, schema/cleanroom, holdout seal).
3. **`WITHHELD` Zero-Leak Guarantee:** A `WITHHELD` study never emits declared estimand numbers in `host_numbers.json`, `answer.json` (`scenarios`, `scalar_outputs`, `estimands`, `host_numbers`), `report.md`, or offline/standalone `reproduce.py`.
4. **Standalone `reproduce.py` Parity:** No-`v3` `HOST_REPRODUCE_TEMPLATE` must match `run_dmb_repro_offline` identically on `scenarios`, `scalar_outputs`, `estimands`, and `host_numbers`.
5. **Anti-Bloat & Zero Zone-B Smuggling:** Never loosen AST/branch ratchets or add control-plane code to `ZONE_B_SCIENTIFIC_ALLOWLIST`.

## Active Retirement / GC Watchlist
- Legacy `v4` control plane & legacy test modules → delete at **M4**.
- 4 pre-`v5.3.4` SHA-256 hashes in `_CANONICAL_REPRODUCE_SHA256S` (`v3/lib/v5_audit_helpers.py`) → prune once pre-`v5.3.4` archives are no longer re-exported.
- Inline `HOST_REPRODUCE_TEMPLATE` parity surface → consolidate to single-source generation under the Two-Patch Clean-Slate Rule if another parity divergence arises.
