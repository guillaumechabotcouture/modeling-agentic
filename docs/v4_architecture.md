# `modeling-agentic v4.1.0` Architecture Guide

`modeling-agentic v4.1.0` is an interactive-scientist exoskeleton for autonomous quantitative epidemiological and health-economics modeling. Instead of a rigid YAML modeling DSL (archived on branch `v2`), one persistent native-Python scientist session writes clean vectorized models backed by an optional scientific library (`v3/lib/`), hard host-side physical holdout sealing (`v3/holdout_seal.py`), a modular deterministic clean-room exit verifier (`v3/verifier.py` + `v3/_verifier/`), cross-family parallel adversarial auditors (Claude + Codex), and a SHA-256 read-only *Lancet*-grade publication layer (`v3/brief_format.py`, `v3/publish.py`, `v3/brief_assessment.py`).

## Pipeline Architecture

```mermaid
flowchart LR
  S1["Stage 1: Acquire (L1/L2 Cache + OA Waterfall + Connectors) + Forensics + Contract"] --> S125["Stage 1.25: Cross-Model Data-Sufficiency Gate + Top-Up"]
  S125 --> SEAL["Host Physical Holdout Seal (holdout_seal.py)"]
  SEAL --> S15["Stage 1.5 (--mode deep): Physics Memo + Parallel Consortium (Claude A + Codex B) + Autopsy"]
  S15 --> S2A["Stage 2a: Native Python Calibration + Rolling-Origin CV + Fig 1"]
  S2A --> VCAL["v3.verifier --stage cal (Guards #1-#2)"]
  VCAL --> S2A5["Stage 2a.5: Pre-Policy Visual + Mechanistic Gate (1 Backtrack or Honest blocked_calibration)"]
  S2A5 --> S2B["Stage 2b: Holdout Unlock + Policy Surface + Paired PSA + Clean-Room reproduce.py"]
  S2B --> S3["Stage 3: Deterministic Clean-Room Verifier (v3/_verifier/* + claim_provenance.json)"]
  S3 --> S4["Stage 4a/4b: 3-Way Cross-Family Parallel Auditors -> Surgical Repair -> Re-Gate"]
  S4 --> S5["Stage 5: SHA-256 Read-Only IMRaD Brief + Governance Appendix + Knowledge-Origin + .docx"]
```

## Package Map

| Path | Role |
|---|---|
| `v3/lib/acquire.py`, `acquire_cache.py`, `acquire_connectors.py` | Primary-source fetchers (WHO GHO, World Bank, DHS, Europe PMC + JATS `<table-wrap>` extractor, ReliefWeb, OA PDF waterfall + OCR fallback), persistent L1/L2 HTTP cache (`--acquire-cache-dir`), SHA-256 `manifest.json`, and `write_bibliography` |
| `v3/lib/calib.py` | Exact inverse-CDF truncated `PriorSpec` + normalized `logpdf`, vectorized `amis_imis`, `laplace_map_init`, `identifiability_report`, `score_holdout`, and `ratio_persistence_baseline` |
| `v3/lib/cea.py` | Strict + extended dominance `efficiency_frontier`, `paired_psa_summary` (CEAC/CEAF/EVPI/quadrants), chance-constrained `budget_feasible_strategies`, and 1D/2D price surfaces |
| `v3/lib/ensemble.py` | Deep Research Mode (`--mode deep`): Yao–Vehtari Bayesian stacking on pre-holdout rolling-origin folds, Law-of-Total-Variance structural vs parametric decomposition, `EVPI_structure`, and minimax-regret concordance |
| `v3/lib/plots.py` & `v3/schematic.py` | Publication-grade Okabe–Ito charts (`fig1_data_and_fit.png`, `fig2_model_credibility.png`, CE-plane/CEAC) and deterministic Fig. 1 compartment/workflow schematics |
| `v3/lib/compute.py` | Local-first `parallel_map` & durable `burst_map` bridging to `scripts/compute.py::map_fn()` (Coiled/Dask auto-burst when configured) |
| `v3/holdout_seal.py` | Host-side physical holdout sealing & ledger (`holdout_looks`), preventing any agent from viewing held-out observations prior to Stage 2a.5 clearance |
| `v3/consortium.py` | Parallel cross-family Consortium prototyping (Claude Charter A + Codex Charter B in isolated sandboxes) + Box's Loop mechanism triage |
| `v3/verifier.py` & `v3/_verifier/` | Modular deterministic verifier (`common.py`, `contract.py`, `calibration.py`, `repro.py`, `policy.py`): offline zero-cache `reproduce.py`, non-negative burden invariants, `model_spec.yaml`, calibration Guards #1–#2, cross-file parity, and `claim_provenance.json` |
| `v3/orchestrator.py`, `v3/snapshots.py`, `v3/claim_review.py` | Stage state machine, monotonic SHA-256 snapshots, Stage 5 read-only file lock, claim-tier review, and cumulative cost accounting |
| `v3/brief_format.py`, `v3/brief_assessment.py`, `v3/publish.py` | *Lancet*-grade executive IMRaD brief (`output/publication_brief.md`/`.docx`) + `output/governance_appendix.md` with knowledge-origin attribution (`Existing knowledge`, `New primary-data finding`, `Price / dose accounting`, `Calibrated model inference`) and orthogonal 3-axis rubric (`scripts/assess_briefs.py`) |
| `v3/adapters/` | Claude Code (`--continue` with exponential-backoff retry) & OpenAI Codex (`--sandbox read-only` + multimodal PNG attachment) CLI adapters with stall watchdog (`_proc.py`) |
| `v3/cli.py`, `v3/handoff.py`, `v3/harbor_agent.py` | Standalone CLI (`python main.py` / `python -m v3.cli`), decoupled downstream export/grading recovery (`python -m v3.handoff`), and Harbor benchmark `V3Agent` |
| `cloud/` | Retained Coiled/Dask VM & cluster infrastructure (`dmb_coiled_sweep.py`, `dmb_vm_entrypoint.py`, `vm_job.py`, `budget.py`, `coiled_ops.py`) |
| `cowork-plugin/` | Interactive human-in-the-loop Claude Desktop Cowork / Claude Code plugin with zero-CDN HTML5 decision-flip sliders |

## Checkpoints, Resume, & Prepared Intake

- **Checkpointing (`--state-dir`):** Pass a private directory *outside* `--app-dir`. The orchestrator writes named checkpoints (`intake`, `calibration_review`, `policy`) preserving provenance, review state, cumulative cost, and the irreversible holdout ledger.
- **Resuming (`--resume-from STAGE`):** Resume an interrupted run from `intake`, `calibration_review`, or `policy` using the same `--app-dir`, `--instruction-file`, `--mode`, and `--state-dir`. Once the holdout is unlocked, `calibration_review` cannot be re-entered (`holdout_looks` remains exact).
- **Prepared Intake (`--prepared-intake`):** Validates a staged `data_collected/` + `manifest.json` + `decision_contract.yaml` and applies the host-side `holdout_seal` *before* any agent executes.
- **Honest Refusal (`blocked_calibration`):** If pre-holdout calibration still fails Stage 2a.5 / verifier Guards #1–#2 after bounded repair, the run exits cleanly with `status = "blocked_calibration"`, `holdout_looks = 0`, `policy_recommendation: null`, and a diagnostic refusal brief rather than fabricating policy recommendations.
- **Downstream Recovery (`v3.handoff`):** Every run writes `v3_handoff.json` independently of `.docx` export and external grading:
  ```bash
  python -m v3.handoff export-docx --app-dir <workspace>
  python -m v3.handoff grade --app-dir <workspace> --tests-dir <benchmark-tests> --logs-dir <grade-dir>
  ```

## Cloud Compute Burst (Coiled/Dask)

- Defaults to `$0` local CPU execution (`--compute auto` runs locally unless a cluster is attached).
- When a Coiled/Dask cluster is attached (`MA_COMPUTE_SCHEDULER` / `MA_COMPUTE_RESOURCE`), `--compute auto` or `--compute coiled` fans heavy `v3.lib.compute.burst_map(...)` and `v3.lib.calib.amis_imis(..., loglik_fn_spec=...)` batches out through `scripts/compute.py::map_fn()` with durable progress ledgers and `--compute-cap-core-hours` caps.
- Full benchmark waves run on isolated Azure Coiled VMs via `cloud/dmb_coiled_sweep.py` (`Standard_D16s_v5`) with zero laptop Docker usage and verified cluster teardown.
