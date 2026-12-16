# Study Scoping, Shared Intervention Contracts & Two-Phase RCT Handoff Guide

When commissioning autonomous mechanistic policy studies (or multi-study sweeps evaluating competing interventions across sibling runs), three study-design guardrails prevent structural collapse, cross-study definition drift, and post-unlock holdout contamination—while leaving frontier models full freedom to discover dynamics and formulate hypotheses.

---

## 1. Lever-Scope Guardrail: Cap Coupled Engines at `<= 3–4` Structurally Distinct Levers

Packing `7+` structurally distinct intervention mechanisms and thousands of portfolio combinations into a single coupled ODE/stochastic engine under a finite wall-clock budget consistently forces undesirable compromises:
- **Collapsed cohort physics:** pooling distinct target stocks (e.g., applying a targeted treatment transition to an aggregate exposed pool while billing only the diagnosed subset).
- **Omitted pre-freeze knobs:** deferring secondary mechanisms to post-freeze Stage-2b shims or operator splits.
- **Critic saturation:** specialist code auditors hit per-stage issue budgets before auditing every lever's denominator alignment.

### Recommended Scoping Pattern
- **Single coupled engine (`<= 3–4` active levers):** Scope each coupled mechanistic study around **1 status-quo baseline + at most 3–4 structurally distinct active policy levers** (plus their pairwise/nested portfolios).
- **Broad multi-lever portfolios (`5+` levers):** Decompose into modular sibling studies (e.g., preventive vs. diagnostic/treatment vs. delivery-channel modules) that share a single machine-readable `intervention_contract.yaml`, followed by an explicit cross-study synthesis or portfolio-ranking stage.
- **Advisory, not rigid:** `v3.verifier` emits a non-blocking advisory warning when active interventions in `intervention_contract.yaml` exceed `4` so teams can still run larger coupled portfolios intentionally when warranted. When sibling studies share a single master catalog with `> 4` interventions, declare `study_active_levers` (the `<= 3–4` subset active in that specific study) so scope warnings and strict alignment checks apply only to that study's active levers.

---

## 2. Optional Shared `intervention_contract.yaml`

When running sibling studies or multi-model comparisons of the same intervention(s), pass a shared **`intervention_contract.yaml`** so every run inherits identical eligibility denominators, unit-cost bases, delivery durations, horizons, perspectives, and discounting rules. Cross-study ICER and budget-impact differences then reflect genuine biological or structural uncertainty rather than silent definition mismatches.

### Passing a Shared Contract
- **Local CLI (`main.py --v3` / `python -m v3.cli`):**
  ```bash
  python main.py --v3 \
    --instruction-file studies/study_a.md \
    --intervention-contract studies/intervention_contract.yaml \
    --app-dir work/study_a --state-dir state/study_a --mode deep
  ```
- **Local payload folder (`--local-data-dir`):** Place `intervention_contract.yaml` at the root of your `--local-data-dir` (or directly in `--app-dir/intervention_contract.yaml`) and it is auto-detected, staged into the workspace, and schema-validated by `v3.verifier`.
- **Azure Coiled sweeps (`cloud/dmb_coiled_sweep.py launch`):**
  ```bash
  python3 cloud/dmb_coiled_sweep.py launch \
    --sweep shared-contract-wave \
    --instruction-file studies/study_a.md \
    --intervention-contract studies/intervention_contract.yaml
  ```

### Schema (`intervention_contract.yaml`)
All fields remain strictly **optional** for standalone studies that do not ship an `intervention_contract.yaml`. When the file is present, `v3.verifier` validates JSON-safety, immutability against the locked intake copy, and the fields below:

```yaml
schema_version: "1.0"
contract_id: "shared-portfolio-v1"
# Optional: "standard" | "phase1_blinded_falsification" | "phase2_unblinded_recalibration"
study_phase: "standard"
# Optional: set true to hard-fail (instead of warn) if decision_contract.yaml omits an active lever_id
strict_contract_alignment: false
# Optional: when sibling studies share a >4-lever catalog, list only the <=3-4 lever_ids active in this study
study_active_levers: ["L1", "L2"]

economic_basis:
  perspectives: ["health_system", "societal"]
  horizon_years: 10
  discount_rates: [0.0, 0.03, 0.05]
  currency: "USD"
  price_year: 2025

interventions:
  - lever_id: "L1"
    name: "Targeted intervention A"
    target_eligibility_denominator: "diagnosed incident cases aged 15-49"
    unit_cost_basis: "per_person_treated"      # e.g., per_dose | per_course | per_person_year | per_household
    unit_cost: 45.0                            # finite >= 0 (optional if price-sweep only)
    delivery_duration_years: 1.0               # finite > 0 (optional)
    coverage_target: 0.80                      # 0.0 <= coverage_target <= 1.0 (optional)
    persons_per_billed_unit: 1.0               # finite > 0; >1 for household/multi-person kits (optional)
    notes: "Shared base-case definition; sensitivity sweeps may vary uptake and unit price."

  - lever_id: "L2"
    name: "Targeted intervention B"
    target_eligibility_denominator: "household contacts of index cases"
    unit_cost_basis: "per_household_kit"
    unit_cost: 120.0
    delivery_duration_years: 0.5
    coverage_target: 0.65
    persons_per_billed_unit: 4.0
```

---

## 3. Two-Phase RCT Confrontation Workflow (Blinded Falsification → Unblinded Recalibration)

When a study confronts a prospective randomized trial or held-out external benchmark:

1. **Phase 1 — Strictly Blinded Falsification (`study_phase: phase1_blinded_falsification`):**
   - Seal the prospective trial / holdout observations behind `holdout_seal` *before* Stage-1/Stage-2a calibration (`--pre-access-holdout-seal` or `holdout_seal` in `decision_contract.yaml`).
   - Calibrate strictly on pre-holdout data, freeze the engine & posterior, unlock **once** (`holdout_looks = 1`), and score the frozen posterior predictive distribution against the trial in `output/holdout_eval.json`.
   - **If the blinded model is falsified:** Report the falsification honestly! Do **not** graft post-unlock multipliers or refit parameters inside the Phase-1 workspace (which violates single-look integrity and leaves unpropagated uncertainty).

2. **Phase 2 — Dedicated Unblinded Recalibration (`study_phase: phase2_unblinded_recalibration`):**
   - Launch a **separate** clean workspace / run (without Phase-1's `holdout_seal.yaml`, unless intentionally sealing an *independent* secondary holdout) explicitly tagged `study_phase: phase2_unblinded_recalibration` in `intervention_contract.yaml` with a `phase2_recalibration_handoff` block:
     ```yaml
     study_phase: "phase2_unblinded_recalibration"
     phase2_recalibration_handoff:
       parent_phase1_study_id: "study-a-phase1-blinded"
       falsification_summary: "Blinded Phase-1 posterior over-predicted trial control incidence by 1.8x and under-estimated trial RR."
       unblinded_anchors:
         - "trial_control_arm_incidence"
         - "trial_intervention_rr"
     ```
   - Condition the full Stage-2a Bayesian calibration jointly on historical data **and** the unblinded trial anchors inside the mechanistic engine, propagating full updated posterior uncertainty into Stage-2b policy frontiers and sensitivity sweeps.
   - Clearly label the Phase-2 report and brief as an **unblinded post-falsification recalibration** (the verifier enforces explicit unblinded disclosure and rejects single-look/untouched holdout claims on the declared `unblinded_anchors` or when no independently sealed secondary holdout exists). Rolling-origin or external-benchmark checks satisfy out-of-sample verification in Phase 2 without requiring a fabricated `split='holdout'` row.

---

## 4. Minimal Task-Brief Template Snippet

Copy and adapt this compact block into any study `instruction.md`:

```markdown
## Study Scope & Governance
- **Active Policy Levers (<= 3–4 per coupled engine):** Evaluate `S0` (status quo) plus `L1`, `L2`, and `L3`.
- **Shared Intervention Contract (optional):** Honor `intervention_contract.yaml` (if present in the workspace) for eligibility denominators, unit-cost bases, horizon, perspectives, and discounting; document any sensitivity deviations explicitly.
- **Validation Phase:**
  - *Phase 1 (Blinded Falsification):* Hold out `[external trial / years >= YYYY]` behind `holdout_seal`, unlock once (`holdout_looks = 1`), and score frozen posterior predictions in `output/holdout_eval.json`. If falsified, report honestly and defer trial-conditioned forecasting to a dedicated Phase-2 unblinded recalibration study.
  - *Phase 2 (Unblinded Recalibration, if commissioned):* Anchor full Bayesian calibration jointly to historical data and the declared `phase2_recalibration_handoff.unblinded_anchors`, labeling all forecasts as unblinded recalibrated estimates.
```
