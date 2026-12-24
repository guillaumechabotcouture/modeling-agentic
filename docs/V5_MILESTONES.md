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
