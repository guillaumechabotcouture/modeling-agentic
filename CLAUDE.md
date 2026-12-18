# CLAUDE.md — `modeling-agentic v4.3` Engineering Rules

## Core Design Principles
1. **Zero Domain Literals in Core Harness:** Never hardcode disease, pathogen, country, or product names inside `v3/`, `cloud/`, `cowork-plugin/`, or `scripts/build_cowork_plugin.py` (enforced automatically by `tests/test_v3_*.py` and `tests/test_v4_*.py`).
2. **No YAML Modeling DSL:** The modeling scientist writes clean, vectorized native Python directly (with optional `@numba.njit` on hot stepping loops, warmed up once before parallel fork) and imports `v3.lib.{acquire,calib,cea,ensemble,plots,compute}` (including `tempered_smc_amis` and scope-managed `parallel_pool`) only where helpful.
3. **Hard Clean-Room Verification & Physical Holdout Seal:** Every completed run must pass `v3.verifier.verify_workspace(...)` (`v3/_verifier/{common,contract,calibration,repro,policy}`) — including `.py`-only offline `reproduce.py` with network proxy-blocked, zero cached-posterior shortcuts, sealed holdout integrity (`holdout_looks`), pre-policy calibration Guards #1–#2, and claim-level provenance (`claim_provenance.json`).
4. **Working Format vs Human Publication Separation:** Never mutate verified working files (`report.md`, `answer.json`, `scenarios.csv`, `model_spec.yaml`, `calibration*`, `model/reproduce.py`) during Stage 5 IMRaD publication (`output/publication_brief.md` / `.docx` + `output/governance_appendix.md`) or the Stage 5 zero-context Cold Reader clarity pass. Separate existing knowledge, primary-data findings, accounting/price arithmetic, and calibrated model inference cleanly.
5. **Cloud Burst Discipline (`cloud/`):** Keep local CPU (`--compute local` / `auto`) as the default. Verify teardown (`0` live VMs) after Coiled/Dask runs (see `python cloud/budget.py status` for read-only spend visibility; no keychain or budget limit gates launches).
6. **Python `3.10+` Compatibility:** Keep all code under `v3/`, `cloud/`, and `scripts/` compatible with Python `3.10–3.14` (avoid `3.11+`-only syntax).
7. **Prevent-by-Construction & Anti-Amnesia Rule Discipline:** Before adding or re-hardening any verifier regex/AST gate, consult `docs/VERIFIER_RULE_PRUNING_LOG.md` (which records every rule cut or demoted in `v4.6.0`–`v4.7.0`, why it existed, why it failed, and its replacement) and inspect empirical failure rates with `scripts/harness_autopsy.py`. Prefer typed helpers/writers in `v3/lib/` or Stage 4a/4b critic checks over brittle post-hoc cages.

## Test Verification Before Any PR
Run the full `pytest` suite (covers all `v3`, `v4`, Stage-1 cache/connectors, brief assessment, Cowork plugin, and cloud tests) plus the retained standalone `--self-test` scripts before pushing:
```bash
pytest -q tests/
python main.py --self-test
python cloud/budget.py --self-test
python cloud/coiled_ops.py --self-test
python cloud/no_cloud.py --self-test
python cloud/supervisor.py --self-test
```
