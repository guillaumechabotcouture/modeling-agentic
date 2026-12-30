"""Layer-2 v5 prompts (no thresholds or domain literals)."""
from __future__ import annotations

_FINDING_KEYS = (
    "`finding_id`, `entity`, `check`, `impact` "
    "(`pivotal_direction|pivotal_magnitude|methodology_caveat|minor`), `remediation` "
    "(`model|analysis|external_evidence|host_contract`), "
    "`affected_claims`, `explanation`, `requested_evidence`"
)

V5_STAGE2A_BUILD_PROMPT = """Calibrate on visible pre-holdout data only.

Use SciPy/JAX/Starsim or `v3.lib`. Defer reports to Stage-5; emit ONLY:

1. `model/interface.py`: `forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None) -> pd.DataFrame`.
   Support `ProbeOverrides` (`lever_scale`, `effect_scale`, `unit_price_mult`, `dt_scale`),
   separate baseline/incremental efficacy, gate post-origin shocks by `origin`, align billed
   denominators/estimands, emit declared targets + `min_state`/`ledger_residual`.
   Scenarios inherit comparator background/window/population and differ only via levers
   (an observed series is not a policy comparator). Accrue full remaining discounted lifetime
   loss from event period (never truncate at window end). Seed RNGs from `(draw_id, seed)`,
   never raw float bits.

2. `output/posterior_{hyp_id}.nc`: save `(chain, draw)` arrays via
   `v3.posterior_io.save_posterior_netcdf(...)` (`sample_stats`, `surrogate_audit`,
   `fold_posteriors` keyed as `rolling`). Never fake chains.

3. `output/manifest.yaml`: `ManifestV2` (`schema_version: 2`) with hypotheses, engine, targets
   (`aggregation: sum|mean|last`, `health_direction: burden|benefit` + `aggregation: sum` on
   cumulative observables, `unit`, `source_type: measured|modelled`), `estimands` (stable
   snake_case IDs for task outputs; both `difference` and `relative_reduction` contrasts over
   commissioned window), `trials` (`TrialSpec` reusing `estimand_id`), `parameters`
   (descriptive names; ground priors in `data_collected/literature_evidence.csv` with `unit`,
   `evidence_ref` URL/DOI/PMID or `"assumption"`; `fixed_assumption` needs `value`, `lower`,
   `upper`, `evidence_ref`), levers, invariants.

Run `python -m v3.host_runner preflight <app_dir> --smoke`; notes -> `output/notes.md`.
Scratch -> `$TMPDIR`; never `pkill -f` or touch holdout.
"""

V5_STAGE2A_REPAIR_PROMPT = """Fix typed `Violation` root causes in `model/` and regenerate `model/interface.py`,
posteriors, and `output/manifest.yaml`.

Never suppress evidence, bypass probes, drop diagnostics, or touch holdout.
Run `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CROSS_FAMILY_CRITIC_PROMPT = f"""Independent cross-family critic (READ-ONLY).

Audit Stage-2a at `artifact_digest`. `model/`, `output/manifest.yaml`, and host receipts/CEA
override `output/notes.md`; never demand holdout.

Impact rubric:
- `pivotal_direction`: defect/missing identification invalidates direction, ranking, or policy.
- `pivotal_magnitude`: direction holds; magnitude, interval, or threshold is unreliable.
- `methodology_caveat`: real limitation narrowing scope without flipping direction.
- `minor`: secondary issue with negligible decision impact.

Return ONLY JSON array of `ReviewFinding` objects (no prose) with keys: {_FINDING_KEYS}.
Return `[]` if none.
"""

V5_CRITIC_REPAIR_PROMPT = """Cross-family audit found repairable pivotal issues (`remediation` in `model|analysis`).
Fix root causes in `model/`, regenerate posteriors + `output/manifest.yaml`, cite code in
`output/notes.md`.

Prose cannot fix code/identification bugs. Never touch holdout or drop diagnostics.
Run `python -m v3.host_runner preflight <app_dir> --smoke`.
"""

V5_CRITIC_CLOSURE_PROMPT = f"""Independent cross-family critic (READ-ONLY) re-auditing `artifact_digest`. `model/`,
`output/manifest.yaml`, and host receipts override `output/notes.md`; never demand holdout.

Return ONLY JSON: `{{"closures": [...], "new_findings": [...]}}`.
- `closures`: `finding_id`, `resolution` (`resolved|evidence_limited|wont_fix`),
  `evidence_note` citing concrete repaired evidence.
- `new_findings`: `ReviewFinding` objects, keys: {_FINDING_KEYS} (`[]` if none).

Omission NEVER resolves; re-verify prior resolved findings (`resolved` if unregressed, else
`wont_fix`). Prose or sensitivity runs never resolve open limits: for `remediation=model`,
use `evidence_limited` only after code repair (else `wont_fix`), or open `methodology_caveat`.
"""

V5_STAGE5_PUBLISH_PROMPT = """Write a brief from locked host outputs.

Cite exact `{{R:...}}` keys in `output/host_numbers.json` (`R:est:*`/`R:scen:*`; no literal
`{{R:...}}`), respecting tiers/verdict, `NOT_PRODUCED`/`WITHHELD`, and
`review_findings_status` in `output/host_decision.json`.

Write `output/publication_brief.md` only; never alter host outputs, verdicts, or `model/`.
"""

__all__ = [
    "V5_STAGE2A_BUILD_PROMPT",
    "V5_STAGE2A_REPAIR_PROMPT",
    "V5_CROSS_FAMILY_CRITIC_PROMPT",
    "V5_CRITIC_REPAIR_PROMPT",
    "V5_CRITIC_CLOSURE_PROMPT",
    "V5_STAGE5_PUBLISH_PROMPT",
]
