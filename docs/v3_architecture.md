# `modeling-agentic v3` Architecture Guide

`modeling-agentic v3` replaces `v2`'s ~135,000-LOC YAML-DSL waterfall with a **~3,900-LOC interactive-scientist exoskeleton**: one persistent native-Python scientist session backed by an optional pure-Python scientific library (`v3/lib/`), a hard clean-room deterministic exit verifier (`v3/verifier.py`), dual pre-policy and 3-way parallel cross-family adversarial critics (`v3/orchestrator.py`), and a strictly read-only post-sign-off IMRaD publication layer (`Stage 5` + `v3/publish.py`).

## Pipeline Architecture

```mermaid
flowchart LR
  S1["Stage 1: Acquire + Python Forensics + 50-line Contract"] --> S2A["Stage 2a: Native Python Model + Calibration + Trial Replay + Fig1"]
  S2A --> VCAL["v3.verifier --stage cal"]
  VCAL --> S2A5["Stage 2a.5 Dual Pre-Policy Gate: Visual-Cal + Mechanistic/Benchmark"]
  S2A5 --> S2B["Stage 2b: Policy Surface + Paired PSA + Clean-Room reproduce.py + Working Report"]
  S2B --> S3["Stage 3: Deterministic Exit Verifier (clean-room repro, invariants, scalar parity)"]
  S3 --> S4A["Stage 4a: 3-Way Parallel Cross-Family Specialists (<=4 HIGH + <=2 MED) -> Surgical Repair"]
  S4A --> S4B["Stage 4b: Post-Repair Sign-Off -> Sync Fix -> Mandatory Verifier Re-Gate"]
  S4B --> S5["Stage 5: Strictly Read-Only IMRaD publication_brief.md (SHA-256 Lock) + .docx"]
```

## Package Map

| Path | Role |
|---|---|
| `v3/lib/calib.py` | Exact inverse-CDF truncated `PriorSpec` + normalized `logpdf`, vectorized `amis_imis`, `laplace_map_init`, `identifiability_report`, `score_holdout`, `ratio_persistence_baseline` |
| `v3/lib/cea.py` | Strict + extended dominance `efficiency_frontier`, `paired_psa_summary` (CEAC/CEAF/EVPI/quadrants), chance-constrained `budget_feasible_strategies`, 1D/2D price surfaces |
| `v3/lib/acquire.py` | Primary-source fetchers (WHO GHO, World Bank, DHS, Europe PMC + JATS `<table-wrap>` extractor, PDF extractor), in-memory zero-mention blinding filter, SHA-256 `manifest.json`, `write_bibliography` |
| `v3/lib/plots.py` | Colorblind-safe Okabe-Ito publication styling & multi-panel calibration / CE-plane + CEAC helpers |
| `v3/lib/compute.py` | Local-first `parallel_map` & durable `burst_map` bridging straight to `scripts/compute.py::map_fn()` (Coiled/Dask auto-burst when `MA_COMPUTE_SCHEDULER`/`MA_COMPUTE_RESOURCE` active and projected CPU exceeds threshold) |
| `v3/lib/ensemble.py` | Deep Research Mode (`--mode deep`): Yao-Vehtari Bayesian stacking on pre-holdout rolling-origin folds, Law-of-Total-Variance structural vs parametric decomposition, `EVPI_structure`, and per-hypothesis concordance / minimax-regret |
| `v3/verifier.py` | Deterministic exit verifier: clean-room zero-cache offline `reproduce.py`, non-negative burden invariants, 8-slot typed `model_spec.yaml`, cross-file posterior parity, recursive >=90% `answer.json <-> report.md` traceability |
| `v3/orchestrator.py` | 5-stage + Stage 2a.5 state machine, monotonic snapshot rollback, SHA-256 read-only Stage 5 enforcement, non-double-counted cumulative cost accounting |
| `v3/adapters/` | Claude Code (`--continue` with 3x exponential-backoff retry on transient zero-turn drops) & OpenAI Codex (`--sandbox read-only` + multimodal PNG attachment) CLI adapters |
| `v3/publish.py` | Styled IMRaD Markdown -> Word `.docx` exporter with inline figures and shaded tables |
| `v3/cli.py` | Standalone CLI entrypoint (`python -m v3.cli`) |
| `v3/harbor_agent.py` | Harbor benchmark `V3Agent` adapter |

## Usage

### Local CLI (with optional Deep Mode & Coiled Cloud Burst)
```bash
python -m v3.cli \
  --instruction-file /path/to/commission.md \
  --app-dir /path/to/workspace \
  --mode standard \
  --compute auto \
  --builder claude --builder-model claude-fable-5-2 \
  --critic codex --critic-model gpt-6.2-sol \
  --export-docx
```

### Cloud Compute Burst (Coiled/Dask)
- Defaults to `$0` local execution when no cluster is attached or when vectorized ODE evaluations are fast (`pilot_s * n_items < 120s`).
- When a Coiled/Dask cluster is started/attached via `cloud/run_cluster.py` or `cloud/vm_job.py` (`MA_COMPUTE_SCHEDULER` / `MA_COMPUTE_RESOURCE`), `--compute auto` (or `--compute coiled`, which fails closed if unconfigured) injects burst instructions into Stages 2a & 2b and automatically fans out heavy `v3.lib.compute.burst_map(...)` and `v3.lib.calib.amis_imis(..., loglik_fn_spec=...)` workloads through `scripts/compute.py::map_fn()` — shipping `model/`, `data_collected/`, and `v3/` with durable progress ledgers, worker-loss resubmission, and core-hour caps (`--compute-cap-core-hours`).

### Harbor Benchmark Config Snippet
```json
{
  "agents": [
    {
      "import_path": "v3.harbor_agent:V3Agent",
      "kwargs": {
        "builder": "claude",
        "builder_model": "claude-fable-5-2",
        "critic": "codex",
        "critic_model": "gpt-6.2-sol",
        "max_verify_repairs": 2,
        "enable_stage2a5_mech_gate": true
      }
    }
  ]
}
```

### Self-Tests
```bash
python tests/test_v3_lib.py --self-test
python tests/test_v3_verifier.py --self-test
python tests/test_v3_orchestrator.py --self-test
python tests/test_v3_harbor_and_compute.py --self-test
```
