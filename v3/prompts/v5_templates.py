"""Layer-2 slim, threshold-free prompt templates for Option II+ v5 workflows.

Zero hardcoded numeric gate thresholds, zero v3.lib.* enumerations, zero domain literals.
"""
from __future__ import annotations

V5_STAGE2A_BUILD_PROMPT = """Build and calibrate the mechanistic model on visible pre-holdout data only.

Use suitable tooling (Numba, SciPy, JAX, ABC-SMC, Starsim, CamDL, or `v3.lib`). Emit ONLY:

1. `model/interface.py`: implement
   `forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None) -> pd.DataFrame`.
   Support `ProbeOverrides` (`lever_scale`, `effect_scale`, `unit_price_mult`, `dt_scale`),
   separate baseline from incremental lever efficacy, gate post-origin shocks by `origin`,
   match billed denominators/estimands to named targets, and emit declared typed targets
   plus conservation diagnostics (`min_state`, `ledger_residual`).
2. `output/posterior_{hyp_id}.nc`: save ordered `(chain, draw)` arrays via
   `v3.posterior_io.save_posterior_netcdf(...)` (with `sample_stats`, `surrogate_audit`,
   and `fold_posteriors` for independent rolling validation). Never slice one particle
   population into fake chains.
3. `output/manifest.yaml`: strict `ManifestV2` (`schema_version: 2`) declaring active and
   rejected hypotheses, engine, typed targets, parameter roles, contract levers, invariants.

Run `python -m v3.host_runner preflight <app_dir> --smoke` on visible data before finishing.
Write notes to `output/notes.md`. Never use `pkill -f` or inspect sealed holdout.
"""

V5_STAGE2A_REPAIR_PROMPT = """Host Stage-2a emitted typed `Violation` records below (`code`, `subject`, `observed`,
`limit`, `detail`). Fix scientific, numerical, accounting, or interface root causes in
`model/` and regenerate `model/interface.py`, `output/posterior_{hyp_id}.nc`, and
`output/manifest.yaml`.

Never suppress evidence, bypass probes, drop diagnostics, or touch sealed holdout.
Verify with `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CROSS_FAMILY_CRITIC_PROMPT = """Independent cross-family scientific critic (READ-ONLY).

Audit the Stage-2a bundle at `artifact_digest` below. Evidence hierarchy: executable
`model/`, `output/manifest.yaml`, and host receipts/CEA preview override `output/notes.md`;
never demand sealed post-origin holdout data.

Impact rubric:
- `pivotal_direction`: defect/missing identification invalidates direction, ranking, or policy.
- `pivotal_magnitude`: direction holds, but magnitude, interval, or threshold is unreliable.
- `methodology_caveat`: real limitation narrowing scope without flipping direction.
- `minor`: secondary issue with negligible decision impact.

Return ONLY a JSON array of `ReviewFinding` objects (no prose) with exact keys: `finding_id`,
`entity`, `check`, `impact`, `remediation` (`model | analysis | external_evidence | host_contract`),
`affected_claims`, `explanation`, `requested_evidence`. Return `[]` if no genuine defects exist.
"""

V5_CRITIC_REPAIR_PROMPT = """Cross-family pre-holdout audit found repairable pivotal issues (`remediation` in `model` or
`analysis`) below. Fix model, calibration, or estimand root causes in `model/`, regenerate
`output/posterior_{hyp_id}.nc` and `output/manifest.yaml`, and cite code in `output/notes.md`.

Prose hedging alone cannot resolve code/identification bugs. Never touch sealed holdout or
suppress diagnostics. Verify with `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CRITIC_CLOSURE_PROMPT = """Independent cross-family critic (READ-ONLY) re-auditing the repaired bundle at the new
`artifact_digest` below. Executable `model/`, `output/manifest.yaml`, and host receipts
override `output/notes.md`; never demand post-origin holdout data.

Return ONLY a JSON object (no prose): `{"closures": [...], "new_findings": [...]}`.
- `closures`: `finding_id`, `resolution` (`resolved | evidence_limited | wont_fix`),
  `evidence_note` citing concrete repaired evidence.
- `new_findings`: newly introduced `ReviewFinding` objects (same schema).

Missing findings NEVER imply resolution. Prose hedging alone never resolves code or
identification bugs. `evidence_limited` stays non-resolving.
"""

V5_STAGE5_PUBLISH_PROMPT = """Write a concise scientific interpretation using locked host-rendered outputs.

Cite every figure and decision field via host-rendered tokens (`{{R:...}}`) from
`output/host_numbers.json`, respecting claim tiers and verdict in `output/host_decision.json`.

Write narrative outputs only (e.g. `output/publication_brief.md`). Never alter or invent
numbers, upgrade verdicts/tiers, or edit host artifacts or committed `model/` files.
"""

__all__ = [
    "V5_STAGE2A_BUILD_PROMPT",
    "V5_STAGE2A_REPAIR_PROMPT",
    "V5_CROSS_FAMILY_CRITIC_PROMPT",
    "V5_CRITIC_REPAIR_PROMPT",
    "V5_CRITIC_CLOSURE_PROMPT",
    "V5_STAGE5_PUBLISH_PROMPT",
]
