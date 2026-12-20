"""Layer-2 slim, threshold-free prompt templates for Option II+ v5 workflows.

Zero hardcoded numeric gate thresholds, zero v3.lib.* enumerations, zero domain literals.
"""
from __future__ import annotations

V5_STAGE2A_BUILD_PROMPT = """Build the mechanistic model and calibrate it on visible pre-holdout data only.

You may choose any appropriate scientific and inference tooling (Numba, SciPy, JAX, ABC-SMC,
Starsim, CamDL, or `v3.lib` helpers). Emit ONLY these three contracted deliverables:

1. `model/interface.py`: implement
   `forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None) -> pd.DataFrame`.
   Support `ProbeOverrides` (`lever_scale`, `effect_scale`, `unit_price_mult`, `dt_scale`),
   separate baseline dynamics from incremental lever efficacy, and emit all declared typed targets
   plus conservation diagnostics (`min_state` and `ledger_residual`).
2. `output/posterior_{hyp_id}.nc`: save unshuffled, ordered `(chain, draw)` arrays via
   `v3.posterior_io.save_posterior_netcdf(...)` (include `sample_stats` and `surrogate_audit`
   when applicable).
3. `output/manifest.yaml`: strict `ManifestV2` (`schema_version: 2`) declaring active and rejected
   hypotheses, engine spec, typed targets, parameter roles, contract levers, and invariants.

Before finishing, run `python -m v3.host_runner preflight <app_dir> --smoke` on visible data
to verify manifest schema, bundle digest, posterior diagnostics, and interface importability.

Write free-form modeling notes and memos to `output/notes.md` (read by critics and humans, never
parsed by deterministic gates). Never inspect or fabricate post-origin holdout data.
"""

V5_STAGE2A_REPAIR_PROMPT = """Host Stage-2a verification reported typed `Violation` records below.

Each violation specifies `code`, `subject`, `observed`, `limit`, and `detail`. Diagnose and fix the
underlying scientific, numerical, accounting, or interface root causes in `model/` and rerun
calibration so the three contracted artifacts (`model/interface.py`, `output/posterior_{hyp_id}.nc`,
and `output/manifest.yaml`) are freshly regenerated and internally consistent.

Never suppress, mask, or alter evidence, never bypass probes or drop failing diagnostics, and never
inspect sealed holdout data. Verify fixes with `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CROSS_FAMILY_CRITIC_PROMPT = """You are an independent cross-family scientific critic (READ-ONLY).

Audit the committed Stage-2a model bundle (`model/`, `output/manifest.yaml`, `output/notes.md`,
and the host pre-holdout diagnostics) bound to the exact committed `artifact_digest` given below.

Return ONLY a valid JSON array of structured `ReviewFinding` objects (no surrounding prose). Each
item must contain exact keys:
- `finding_id`: unique short identifier string
- `entity`: model component, target, or hypothesis under review
- `check`: short check label
- `impact`: one of `pivotal_direction | pivotal_magnitude | methodology_caveat | minor`
- `affected_claims`: JSON array of impacted claim IDs
- `explanation`: concise technical justification
- `requested_evidence`: concrete evidence needed to resolve the finding

Return `[]` if no genuine scientific or accounting defects are found.
"""

V5_STAGE5_PUBLISH_PROMPT = """Write a concise scientific interpretation using locked host-rendered outputs.

Reference every quantitative figure and decision attribute strictly via host-rendered token IDs
(`{{R:...}}`) defined in `output/host_numbers.json`, and respect every authorized claim tier and
study verdict recorded in `output/host_decision.json`.

Write narrative outputs only (such as `output/publication_brief.md`). Never invent, round-override,
or alter numeric outputs, never upgrade or contradict authorized claim tiers or study verdicts, and
never modify `output/host_numbers.json`, `output/host_decision.json`, or committed `model/` files.
"""

__all__ = [
    "V5_STAGE2A_BUILD_PROMPT",
    "V5_STAGE2A_REPAIR_PROMPT",
    "V5_CROSS_FAMILY_CRITIC_PROMPT",
    "V5_STAGE5_PUBLISH_PROMPT",
]
