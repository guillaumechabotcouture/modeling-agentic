# v5 Living Milestone Anchor & North Star Scorecard

> **Spec-Anchored Repo Truth:** Read this file first in every new session or `/teamwork` run, and update the scorecard + deletion ledger at the close of every milestone PR.

## Dual North Star
1. **DMB Track B Live E2E:** Break **`>= 0.85` ("good+")** across unscaffolded live policy studies.
2. **Scientific Rigor Panel:** Calibrated probabilistic skill (beating persistence with 80–95% coverage), honest verdicts, and real pivotal closures across our 5–7 disease panel.

## Measured `$0` Offline DMB Scorecard (Section-6 Controls)
Baseline = true `v5.3.3` (`fit_rows` restored); M1 = `v5.3.4` (`feat/v534-policy-estimands`, `#611`, `falsify_m1_dmb.py` `OVERALL PASS`).

| Control Run | `v5.3.3` Reward | **M1 Reward** | `v5.3.3` CF | **M1 CF** | `v5.3.3` NumC | **M1 NumC** | Primary Remaining Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---|
| `v531-hiv-sa-pl-01` | `0.7002` | **`0.8729`** (`+0.1727`) | `0.181` | **`0.915`** | `0.56` | **`1.00`** | Cleared `>= 0.85` |
| `v531-hiv-sa-sl-01` | `0.4403` | `0.4403` | `0.181` | **`0.976`** | `0.58` | **`1.00`** | `retrieval=0.645 < 0.65` gate cliff (**M2**) |
| `v531-malaria-tz-pl-01` | `0.4298` | `0.4298` | `0.181` | **`0.675`** | `0.43` | **`1.00`** | `retrieval=0.48 < 0.65` gate cliff (**M2**) |
| `v531-pertussis-se-sd-01` | `0.6178` | `0.6178` | `0.631` | `0.631` | `0.54` | **`1.00`** | `calibration=0.26` (**M3**); `Syn 0.64 -> 0.78` |
| `v531-s4-canary-sl-01` | `0.4286` (WITHHELD) | `0.4286` (WITHHELD) | — | — | — | — | Honest abstention / mechanism (**M3**); 0 leaks |

## Milestone Roadmap & Deletion / GC Ledger
- **M1 (`v5.3.4`, PR #616, closes `#611`) — DONE:**
  - *Delivered:* `TargetSpec.aggregation` (`sum|mean|last`) + `EstimandSpec` in `v3/schema.py`; target-additivity `stratum_agg` & draw-paired contrasts/estimands in `v3/host_cea.py`; verdict-aware `R:est:*` tokens in `v3/host_brief.py`; diagnostic scalar filtering, comma-grouped prose decimals, full `WITHHELD` redaction, and standalone `reproduce.py` parity in `v3/lib/dmb_format.py` & `v3/lib/v5_audit_helpers.py`.
  - *Deletion / GC delta:* Zone-A AST **`-473`** (`340,313 -> 339,840`); Control Helpers AST **`-56`** (`52,893 -> 52,837`); auto-tightened `v3/lib/dmb_format.py` (`mod_branches 650->616`, `max_fn_cc 52->36`, `max_fn_ast 1057->872`); parallelized CI into 2 jobs.
- **M2 (`#606` / `#608`) — NEXT:**
  - *Target:* Clear the `retrieval >= 0.65` gate cliff (`hiv-sa-sl`, `malaria-tz-pl`) by fixing Stage-1 dataset/parameter provenance (`source_url`, `literature_evidence.csv`, `bibliography.json`) via structural contracts — never hardcoded benchmark aliases.
- **M3 (`#609` / `#610` / `#607`) — QUEUED:**
  - *Target:* Calibration fit robustness (`pertussis-se-sd` `0.26 -> >= 0.65`) and S4 canary honest abstention / mechanism confrontation without adding prose regex kill-switches.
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
