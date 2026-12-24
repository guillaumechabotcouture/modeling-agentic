"""Layer-2 slim prompts for v5 (no thresholds, v3.lib.* enums, or domain literals)."""
from __future__ import annotations

V5_STAGE2A_BUILD_PROMPT = """Calibrate on visible pre-holdout data only.

Use SciPy/JAX/Starsim or `v3.lib`. Defer reports to Stage-5; emit ONLY:

1. `model/interface.py`: `forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None) -> pd.DataFrame`.
   Support `ProbeOverrides` (`lever_scale`, `effect_scale`, `unit_price_mult`, `dt_scale`),
   separate baseline/incremental efficacy, gate post-origin shocks by `origin`, align billed
   denominators/estimands, and emit declared targets + `min_state`/`ledger_residual`.
2. `output/posterior_{hyp_id}.nc`: save `(chain, draw)` arrays via
   `v3.posterior_io.save_posterior_netcdf(...)` (`sample_stats`, `surrogate_audit`,
   `fold_posteriors` keyed as `rolling`). Never split one run into fake chains.
3. `output/manifest.yaml`: `ManifestV2` (`schema_version: 2`) with hypotheses, engine, targets
   (`aggregation: sum|mean|last`, optional `unit`, `source_type: measured|modelled`),
   `estimands`, `trials` (`TrialSpec` reusing `estimand_id`), `parameters` (ground priors in
   `data_collected/literature_evidence.csv` with `unit`, `evidence_ref` URL/DOI/PMID or
   `"assumption"`; `role: fixed_assumption` requires `value`, `lower`, `upper`, `evidence_ref`),
   contract levers, and invariants.

Run `python -m v3.host_runner preflight <app_dir> --smoke`; notes -> `output/notes.md`.
Scratch -> `$TMPDIR`; never `pkill -f` or touch sealed holdout.
"""

V5_STAGE2A_REPAIR_PROMPT = """Host Stage-2a emitted typed `Violation` records below (`code`, `subject`, `observed`,
`limit`, `detail`). Fix scientific, numerical, accounting, or interface root causes in `model/`
and regenerate `model/interface.py`, `output/posterior_{hyp_id}.nc`, and `output/manifest.yaml`.

Never suppress evidence, bypass probes, drop diagnostics, or touch sealed holdout.
Verify with `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CROSS_FAMILY_CRITIC_PROMPT = """Independent cross-family scientific critic (READ-ONLY).

Audit the Stage-2a bundle at `artifact_digest` below. Executable `model/`, `output/manifest.yaml`,
and host receipts/CEA preview override `output/notes.md`; never demand sealed holdout data.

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
`analysis`) below. Fix root causes in `model/`, regenerate `output/posterior_{hyp_id}.nc` and
`output/manifest.yaml`, and cite code in `output/notes.md`.

Prose hedging alone cannot resolve code/identification bugs. Never touch sealed holdout or
suppress diagnostics. Verify with `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CRITIC_CLOSURE_PROMPT = """Independent cross-family critic (READ-ONLY) re-auditing the repaired bundle at the new
`artifact_digest` below. Executable `model/`, `output/manifest.yaml`, and host receipts override
`output/notes.md`; never demand post-origin holdout data.

Return ONLY a JSON object (no prose): `{"closures": [...], "new_findings": [...]}`.
- `closures`: `finding_id`, `resolution` (`resolved | evidence_limited | wont_fix`),
  `evidence_note` citing concrete repaired evidence.
- `new_findings`: newly introduced `ReviewFinding` objects (same schema).

Missing findings NEVER imply resolution; re-verify prior resolved findings (`resolved` only if
unregressed, else `wont_fix`). Prose or sensitivity runs never resolve open limits: for
`remediation=model`, use `evidence_limited` only after code repair (else `wont_fix`), or emit an
open `methodology_caveat`.
"""

V5_STAGE5_PUBLISH_PROMPT = """Write a concise scientific brief from locked host outputs.

Cite figures/decisions via exact `{{R:...}}` keys from `output/host_numbers.json` (including
`R:est:*`/`R:scen:*` contrasts; no literal `{{R:...}}` in prose), respecting tiers/verdict,
`NOT_PRODUCED`/`WITHHELD` statuses, and `review_findings_status` in `output/host_decision.json`.

Write `output/publication_brief.md` only. Never alter numbers, upgrade verdicts/tiers, or edit
host outputs or `model/`.
"""

__all__ = [
    "V5_STAGE2A_BUILD_PROMPT",
    "V5_STAGE2A_REPAIR_PROMPT",
    "V5_CROSS_FAMILY_CRITIC_PROMPT",
    "V5_CRITIC_REPAIR_PROMPT",
    "V5_CRITIC_CLOSURE_PROMPT",
    "V5_STAGE5_PUBLISH_PROMPT",
]
