# CLAUDE.md — `modeling-agentic v3` Engineering Rules

## Core Design Principles
1. **Zero Domain Literals in `v3/`:** Never hardcode disease, pathogen, country, or product names inside `v3/` code or prompts (enforced automatically by `tests/test_v3_*.py`).
2. **No YAML Modeling DSL:** The scientist writes clean, vectorized native Python directly and imports `v3.lib.{acquire,calib,cea,ensemble,plots,compute}` only where helpful.
3. **Hard Clean-Room Verification:** Every completed run must pass `v3.verifier.verify_workspace(...)` — including `.py`-only offline `reproduce.py` with network proxy-blocked and zero cached-posterior shortcuts.
4. **Working Format vs Human Publication Separation:** Never mutate verified working files (`report.md`, `answer.json`, `scenarios.csv`, `model_spec.yaml`, `calibration*`, `model/reproduce.py`) during Stage 5 IMRaD publication (`publication_brief.md` / `.docx`).
5. **Cloud Burst Discipline (`cloud/`):** Keep local CPU (`mode="local"`) as the default. Never launch Coiled/Dask clusters without checking `cloud/budget.py` caps and verifying teardown (`0` live VMs).

## Test Verification Before Any PR
Run all `v3` and retained `cloud/` self-tests before pushing:
```bash
.venv/bin/python main.py --self-test
.venv/bin/python tests/test_v3_lib.py --self-test
.venv/bin/python tests/test_v3_verifier.py --self-test
.venv/bin/python tests/test_v3_orchestrator.py --self-test
.venv/bin/python tests/test_v3_harbor_and_compute.py --self-test
.venv/bin/python tests/test_v3_ensemble.py --self-test
.venv/bin/python cloud/coiled_ops.py --self-test
.venv/bin/python cloud/no_cloud.py --self-test
.venv/bin/python cloud/supervisor.py --self-test
```
