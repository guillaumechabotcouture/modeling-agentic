# modeling-agentic (`v3`)

Autonomous quantitative epidemiological and health-economics modeling system built around an **interactive native-Python scientist**, a **pure-Python scientific exoskeleton (`v3/lib/`)**, a **hard clean-room deterministic exit verifier (`v3/verifier.py`)**, **cross-family adversarial specialist critics (`v3/orchestrator.py`)**, **Deep Research Mode competing-hypothesis structural ensembles (`--mode deep`)**, a **strictly read-only IMRaD publication layer (`Stage 5` + `v3/publish.py`)**, and **optional Coiled/Dask cloud burst compute (`cloud/`)**.

> **Note:** Historical `v2` YAML-DSL waterfall machinery is preserved on the `v2` branch (and `v2-final` tag) for benchmark reproducibility.

## Architecture Overview

See [docs/v3_architecture.md](docs/v3_architecture.md) for the full 5-stage (+ Stage 2a.5 pre-policy gate) architecture diagram, module map, and benchmark instructions.

- **`v3/lib/`**: Optional pure-Python scientific primitives (`acquire`, `calib`, `cea`, `ensemble`, `plots`, `compute`) with zero YAML DSL and zero domain literals.
- **`v3/verifier.py`**: Hard deterministic exit gate (SHA-256 provenance, clean-room `.py`-only offline `reproduce.py`, typed 8-slot `model_spec.yaml`, cross-file posterior parity, non-negative burden invariants, recursive `>=90%` `answer.json <-> report.md` scalar traceability).
- **`v3/orchestrator.py` & `v3/adapters/`**: Persistent Claude Code (`--continue` with 3x exponential-backoff retry) builder + read-only multimodal OpenAI Codex specialist auditors + SHA-256 locked read-only Stage 5 IMRaD publication brief.
- **`v3/publish.py`**: Styled IMRaD Markdown to Word `.docx` exporter with inline figures and tables.
- **`v3/harbor_agent.py`**: Harbor benchmark `V3Agent` adapter.
- **`cloud/` & `scripts/compute.py`**: Coiled VM/Dask burst-compute and signed budget-guard infrastructure for heavy stochastic/ABM sweeps.

## Quickstart

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# Standard mode
.venv/bin/python main.py \
  --instruction-file /path/to/commission.md \
  --app-dir /path/to/workspace \
  --builder claude --builder-model claude-fable-5-2 \
  --critic codex --critic-model gpt-6.2-sol \
  --export-docx

# Deep Research Mode (competing-hypothesis Bayesian stacking + structural EVPI)
.venv/bin/python main.py \
  --instruction-file /path/to/commission.md \
  --app-dir /path/to/workspace \
  --mode deep \
  --export-docx
```

## Running Tests

```bash
.venv/bin/python main.py --self-test
.venv/bin/python tests/test_v3_lib.py --self-test
.venv/bin/python tests/test_v3_verifier.py --self-test
.venv/bin/python tests/test_v3_orchestrator.py --self-test
.venv/bin/python tests/test_v3_harbor_and_compute.py --self-test
.venv/bin/python tests/test_v3_ensemble.py --self-test
```
