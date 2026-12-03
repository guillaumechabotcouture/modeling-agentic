---
name: decision-spec
description: >-
  Drafting decision_spec.yaml (architecture v2): the one owner-signed file that drives
  the harness analysis engine (toolkit/analysis). Use when planning a question that the
  analysis engine will answer: decision units, packages, objective, constraints
  (envelope, caps, coverage, eligibility, group rules), comparator, calibration targets,
  uncertainty sources declared up front, decision tests and the deliverable. Trigger
  phrases include "decision spec", "decision_spec.yaml", "sign the spec", "analysis
  engine", "uncertainty sources", "group rule", "decision test".
---

# Drafting the decision spec

The planner drafts `decision_spec.yaml` in the run directory; the owner signs it
(`python3 toolkit/spec/signoff.py sign <run_dir> --by owner`, or with the brief through
`scripts/decision_brief.py sign`, which freezes the spec with the brief). After that,
every number in the report comes from harness code reading this file. You do not write
calibration, emulation, uncertainty, optimisation, robustness, sensitivity, decision-test,
figure or claims code; you configure them here.

The schema, with every field, is the docstring of `toolkit/spec/schema.py`. Check your
draft with `python3 toolkit/spec/schema.py <run_dir>/decision_spec.yaml` until it prints
`spec valid`. A self-contained valid example is `schema.toy_spec()`; a full one is
`spike/decision_spec.v2.yaml`.

## Order of work

1. **Question and decision.** Copy the question. Name the decision maker by role and the
   decision date.
2. **Engine.** Pick an engine whose card (`describe()`) covers the interventions, outputs
   and unit attributes the question needs. Read its card: components and their values,
   unit attributes and ranges, outputs, age groups, fitted parameters and benchmarks. If no
   registered engine covers the mechanisms the question requires, declare an agent-built
   engine request under `engine.build` (see **Agent-built engines (`engine.build`)** below;
   never bend the question to an engine that omits an essential mechanism). Or write
   `engine: auto` (optionally `{auto: true, candidates: [...]}`): the engine is then chosen
   after sign-off by the harness, which records it in `engine_choice.json`; the decision
   sections are checked at sign-off and the engine-dependent ones once the choice exists.
3. **Decision units.** The units table (one row per unit), its id column, the mapping of
   each engine unit attribute to a column (or a value with its source), and the population
   groups (unit column and engine age groups). Every unit attribute on the engine card is
   bound, moved by the calibration, or, when the card gives it a default (the engine's
   `attribute_binding.yaml`), accepted by name with a reason in
   `decision_units.defaults_accepted: {attribute: reason}`. The sign-off sheet shows the owner
   each accepted default with what it assumes. An attribute left unbound is refused
   (`engine_attribute_unbound`): an engine never falls back to a default silently.

   **Derived data, not tables.** In a v2 run you do not write the units table or any other
   table the spec reads. Write a script per derived file under `data/derive/` and declare it
   in `data/derivations.yaml` (the format is in `scripts/pipeline.py`, section
   "derivations"): its staged inputs, its outputs under `data/derived/`, and the column
   accounting (every column of every staged table it reads is in `columns.uses`, or in
   `columns.ignores` with a reason; a staged table no derivation reads goes in
   `ignored_inputs` with a reason). The harness runs each script as
   `python <script> --inputs <paths> --outputs <paths>` in a sandbox: no network, read-only
   inputs, the standard library, numpy, pandas and pyyaml only. It runs it twice (the
   outputs must match) and once more without the ignored columns (the output must not
   change). It records the hashes of the script, inputs and outputs in
   `data/derivations_record.json`. The sign-off freezes that record, so a later change to a
   derived file needs a new sign-off. A failed script comes back to you with its error.
   Codes: `units_not_derived`, `data_ref_not_derived`, `derivation_stale`, `derivation_failed`,
   `derivation_nondeterministic`, `input_column_unaccounted`, `ignored_column_used`.
   When the units table has coordinates (`decision_units.coordinates: {lat, lon, area_km2}`)
   and the run's presentation file declares boundaries, the harness checks each unit's point
   and area against its polygon (`toolkit/spec/geometry.py`, `data/input_checks.json`). A
   `reciprocal_swap`, a point far outside its own polygon, or an area that matches another
   polygon blocks sign-off: fix the derivation, the crosswalk or the boundary file. If you
   believe the data are right, propose an exception by name with a reason in
   `decision_units.geometry_accepted`; only the owner's sign-off approves a HIGH one, and the
   run waits for the owner. Signing freezes the boundary declaration and files.
4. **Options.** Components, packages (`generate: true` for every combination with at most
   one per group, or the exact list the question offers, with its names), the engine map
   (component to engine component value), prices and cost items in toolkit/alloc form
   (the `allocation-toolkit` skill covers cost bases and the double-count rules). Use the
   package names the question uses: the deliverable is read against them.
5. **Objective.** The outcome (an engine per-capita output), the decision window, and
   discounting (`none` or a rate and base year).
6. **Constraints.** The envelope and any fixed costs outside the allocation; eligibility
   rules; caps; coverage limits; locks and other funders' footprints. **Group rules**: if a
   decision is taken for a group of units at once (a campaign run state by state, one
   procurement per region), write it as a group rule (`by:` the grouping column). An
   unwritten group rule is an owner decision taken silently (spike lesson 10).
7. **Comparator.** The package that represents what happens without the plan, and the
   text that says so.
8. **Calibration.** `emulator_inversion` (an attribute per unit to a target column, for a
   slow engine), `likelihood` or `posterior` (calibrated global `calibration.parameters`,
   optionally paired with a per-unit `calibration.attribute` + `range` + `scale`, fitted to a
   panel of empirical targets by unit, period, and package), or `none` (only when no empirical
   targets exist). Only parameters the engine card marks `calibrated` may be fitted per run.
   - **Global-only vs per-unit calibration:** `calibration.attribute` and `calibration.range` are
     optional for `likelihood` and `posterior`. Omit them to fit shared global
     `calibration.parameters` only (and avoid saturated `n_params >= n_train_rows` fits when
     units have only 1–2 observations). Whenever `attribute` is set, ALWAYS set `scale: linear`
     (native units) or `scale: log` (`range` in `log(attribute)` units) explicitly.
   - **Multi-outcome × multi-age-band × multi-likelihood panels:** A single `calibration.targets.csv`
     (and matching `holdout_csv`) can jointly anchor multiple empirical streams, age bands, and
     observation models without splitting runs. Required columns: `unit`, `start`, `package`,
     `observed` (plus `stop` when window length is not 1). Optional columns (all verified by
     `schema.py` and deduplicated per `(unit, package, t0, t1)` evaluation):
     - `outcome`: any engine `per_capita` output or `windows.<window>.<metric>` (defaults to
       `calibration.targets.outcome` or `objective.outcome`).
     - `age_group`: `all`, a single engine age group, or semicolon-joined groups (`g1;g2`,
       population-weighted from the units table).
     - `likelihood`: `poisson`, `negbin`, `binomial`, `betabinomial`, `normal`, or `lognormal`
       (defaults to `calibration.observation.model` or `poisson`). For mixed-likelihood panels
       under `posterior`, set `calibration.observation.model: mixed` (or `per_row`), with
       optional `dispersion` for `negbin`/`betabinomial`.
     - `exposure`: person-years for count models (`poisson`/`negbin`) or trial denominator `n`
       for proportion models (`binomial`/`betabinomial`; optional for `normal`/`lognormal`).
     - `se`: observation standard error (required for `normal`/`lognormal` rows when not
       derived from `exposure`) and `weight`: positive stream weight (default `1.0`).
   - Prefer `calibration.method: posterior` with sourced `calibration.priors` for coupled
     parameters, multi-stream panels, or sparse counts, and ALWAYS split an out-of-sample
     `calibration.targets.holdout_csv` when temporal or spatial splits exist.
   - Declare the target's frame: `calibration.target_frame: {band, source}` (for a panel,
     `calibration.targets.frame`), the population band the target measures. When that band
     differs from the engine output it is compared with, declare `mapping: {to: <output>,
     method, source}`; otherwise the target is refused (`target_frame_unmapped`). No source is
     the truth (v2d §3.4).
9. **Uncertainty: declare the sources up front.** Every kind in
   `schema.UNCERTAINTY_KINDS` is either a source or excluded with a reason. The report's
   interval label is rendered from this list ("95% UI over calibration; not covered: unit
   costs, ..."). An interval that covers two sources is not a full 95% UI; say what it
   leaves out (spike lesson 6). Engine parameters with published ranges (the engine's
   `priors.yaml`) are drawn in every draw without being listed, and the label names them.
   A scenario parameter (an achieved coverage, an added treatment rate) is held at its
   value unless you give it a published range in `uncertainty.priors: {name: {dist,
   range, source}}`; the label says it is held fixed. Fix a prior parameter only with
   `uncertainty.excluded: [{parameter, reason}]`. Each drawn prior gets an automatic
   `prior_range` decision test; do not declare one. A prior targets an engine parameter only
   (`prior_target_not_parameter`). A unit attribute bound to a data column is data: if the
   column is uncertain, declare that where it arises, as the observation of a latent quantity
   through a source with a sampling frame and a bias model. A rate measured per unit from
   counts (the package-rate engine in `trial_priors` mode, its `baseline_rate` bound to a
   panel's pooled rates) has sampling error unit by unit: declare
   `engine.config.baseline.sampling: {model: poisson, dispersion, outcomes, source}` (the
   panel's over-dispersion, 1 for Poisson; for a multi-year or multi-round panel, estimate
   empirical over-dispersion `max(1, chi2 / df)` from between-round residuals rather than
   hardcoding 1 when variance exceeds the mean), bind each unit's event counts as
   `baseline_events` (`columns: {<outcome>: <count column>}`), and list the `unit_rates`
   source, which draws each unit's rate independently. Whenever the engine card declares
   `baseline.sampling`, declare the `unit_rates` source or exclude it with a reason (the
   check refuses neither). A headline interval narrower than `thresholds.yaml
   uncertainty.interval_rel_width_min` of its magnitude is an owner item
   (`analysis_interval_degenerate`, a declarable HIGH): draw the uncertainty the headline
   rests on, or the owner declares the limitation. When field data dispute a
   column's values for some units, declare a `unit_attribute` decision test over the disputed
   values (`unit_attribute: {column, units: [ids] | all, values | scale | set_from}`); the
   column must feed an engine attribute that has a declared valid range, and on the emulator
   path an emulator feature.
10. **Analysis.** `evaluation: emulator` for engines too slow to run per unit and draw (give
    the design: points, hold-out share, features), `direct` otherwise; the stability
    hold-out group; sensitivity; and **decision tests** for each simplification,
    decision-layer feature or known engine limit the owner should see tested (an
    interaction benchmark the engine misses, a group rule, the envelope). Give each a
    `finding:` id when it answers a gate finding. Declare each test directly using its
    canonical type in `toolkit/spec/schema.py` (`DECISION_TEST_TYPES`: `parameter_value`,
    `interaction_rescale`, `group_rule`, `envelope`, `cost_items`, `unit_attribute`,
    `calibration_target`, `outcome_ratio`, `burden_scale`, `boundary_engine`).
11. **Deliverable.** The allocation file and its column names, and the headline output name
    the question asks for. When the question asks for the options that maximise an *expected*
    outcome over an uncertain input, write `deliverable.plan: expected_value`: the plan with the
    best mean over the uncertainty draws, per-unit means in the file and a mean claim
    (`toolkit/analysis/plan_rule.py`). Without it the plan is solved at the point values.
12. **Evidence dossier.** Each engine card declares, per component, the unit attributes,
    parameters and card tables its effect depends on (`decision_inputs`, read by
    `toolkit/engines/decision_inputs.py`). When the options use such a component, name the
    run's dossier (`evidence: {dossier: evidence_dossier.yaml}`) and give one entry per input
    (`<kind>:<name>`, format in `toolkit/spec/evidence_dossier.py`): the value the model uses
    and its source; field or trial observations (source, URL or table, year, sites, n,
    sampling frame, value) and how they compare with the model value on the same estimand,
    or `no_data` with the borrowing rule; the chosen value or range with its rule; and, for a
    range, the decision test that varies that input over the range (a `parameter_value` test
    of the parameter whose values cover the range, or the generated `prior_range_<parameter>`
    of a drawn prior; a unit attribute or card table takes a value). Sign-off refuses a
    missing, unparseable or incomplete dossier and a blank field, and lists what is missing,
    whether or not the spec names a dossier. The sheet shows the table and the signature
    binds the file, so an edit after sign-off needs a new sign-off.
    The gate checks coverage and validity only. A range must cite a decision test the run
    executes that varies the input: the automatic test the runner generates for it
    (`prior_range_<p>` or `fitted_range_<p>`), or a `parameter_value` test that runs on this
    run's path and covers the range. An input the run calibrates is varied by the
    calibration itself. The sheet shows, next to each choice, the value or range execution
    will use, and lists at its top every input where they differ, for the owner to decide;
    a difference never blocks signing. Signing binds every file the run reads (the spec, the
    files it names, the dossier and the engine's files), so any later change makes the run
    stale. Give observations as a list.
    In a v2 run the spec only names the dossier: the EVIDENCE stage, after the spec and
    before sign-off, scaffolds each entry with what execution uses and a bounded task fills
    the evidence (`toolkit/spec/evidence_dossier.py`); the record
    `evidence/dossier_draft.json` and the report declare every input with no data, every
    chosen value that differs from execution, every value left at the engine's and every
    source the harness could not locate.

## Closed-population epidemic questions (the compartmental engine)

For a question about an epidemic in a closed population (vaccine doses by age group, a catch-up campaign
by birth cohort, an outbreak's final size), the engine is
`toolkit.engines.compartmental.engine:CompartmentalEngine`. Name it with its configuration in the spec
(`engine: {ref, config}`); it is eligible only with a configuration. Read its `card.yaml`,
`ENGINE_NOTES.md` and `literature.yaml`.
- **Structure.** `structure: age_groups_contact_matrix` binds `contact` (a G x G matrix from the data, or
  a published matrix with its source). `birth_cohorts` mixes homogeneously. `groups` are the question's
  own group labels.
- **Run mode.** `mode: to_extinction` with `final_size: true` gives an outcome that is the epidemic's
  final size. `time_unit: year` reads the horizon in decimal years and turns on the figure hooks.
  `windowed` counts infections inside the window.
- **Generation interval.** `generation_interval: {seir: {latent_days, infectious_days}}`. The final size
  does not depend on it; timing does.
- **Immunity.** `initialiser: given` takes the susceptible share per group. Make it a calibrated
  parameter with `per_group_parameters: [s0]`. When both a cohort-level administrative coverage series
  and a finite-sample serosurvey exist, do **not** discard the cohort series and plug raw `1 - k/n`
  survey proportions into `initialiser: given` (`s0`) as fixed point values: small-sample binomial noise
  distorts unit rankings, leaves per-unit sampling error out of the draws, and makes state-only
  observation targets flat (refused by the validator). Instead, when the question fits `structure:
  birth_cohorts` (homogeneous mixing across cohorts, which `cohort_history` requires), use `initialiser:
  cohort_history` (binding the administrative dose coverages per birth cohort) and calibrate
  `coverage_scale` per unit (`calibration: {method: posterior, attribute: coverage_scale, scale: linear,
  ...}`) against the serosurvey's `binomial` (or `betabinomial` when a survey design effect is given)
  observations (`targets: {kind: observations, csv: ..., unit: ..., groups: ..., source: ..., latent:
  latent, observed: ..., n: ...}`, where the CSV's `latent` column holds `immunity` or `susceptible`,
  e.g. `u1,c1;c2,sero,immunity,124,200`). Where an age-contact matrix (`structure:
  age_groups_contact_matrix`) is required, keep that structure and calibrate per-group initial-state
  parameters (`per_group_parameters: [s0]`) against the survey likelihood rather than switching away from
  the contact matrix. This shrinks noisy bands toward the cohort series (or prior) while letting genuine
  multi-SD discrepancies move effective coverage, and propagates per-unit sampling uncertainty into both
  `expected_value` planning and the 95% UI. When you calibrate `coverage_scale`, start its prior from
  the card's sourced range
  (`attribute_binding.yaml`, `coverage_scale.prior`) and copy the source. First check the card's
  `applicability` assumptions against the question (coverage level, declared seroconversion, pathogen,
  setting), and recompute the ends where they differ. A narrower or wider range needs its own source. The
  results list the card's limitation for it: it is a simplification standing in for everything that
  separates reported from effective coverage; if a subset of age bands diverges from the administrative
  series while older bands agree, keep the calibrated `cohort_history` posterior, repeat that limitation
  in the report, and test sensitivity to band-specific susceptibility with a decision test.
- **Outcomes.** An outcome per infection (`outcomes: [o]`) is a unit attribute `ratio:<o>`, or calibrated
  per group with `per_group_parameters: [ratio:<o>]`.
- **Interventions.**
  - `kind: campaign` (targets, reach) or `kind: doses` (whole blocks to one group: `block_size`,
    `max_blocks`).
  - Protection is all-or-nothing, `efficacy:<component>`, declared in `engine_parameters` with its
    source.
  - `day` acts during the epidemic; the default, 0, acts before it.
- **Joint dose blocks within one unit.** Use one alloc component per (group, level), with `group:` the
  group so that a package takes at most one level per group. Map each to `{<engine component>: level}`
  and give it a fixed cost item. Use `packages: {generate: true, within_envelope: true}`: packages no
  plan can afford are dropped. When the question gives a fixed already-held supply that must be allocated in
  full (no unspent remainder), set `constraints.envelope_exact: true` (requires fixed unit costs: exclude
  `costs` from uncertainty sources and omit `affordability.enforce`). Use `deliverable.by_group` (columns
  `{group, quantity, value}`, `quantity: {<group>: <cost_outputs name>}`) for one row per group; it works
  with both `point` and `expected_value` plans.
- **Calibration to surveys and counts by group.** Use `calibration: {method: posterior, parameters,
  [attribute, range, scale], priors, sources, targets: {kind: observations, ...}}`. The format is in
  `toolkit/analysis/observed_targets.py`.
  - Each target row names its unit, the groups it covers, its source, and its latent quantity:
    `immunity`, `susceptible`, `attack_rate` or `outcome:<o>`.
  - Each source declares a frame, bias mechanisms (or `{none: reason}`) and a noise model: binomial or
    beta-binomial for shares, Poisson or negative binomial for counts.
  - Values the question gives (an efficacy, a seroconversion share, a reach) go in `engine_parameters`, each with
    `value`, `source`, `reason` and `basis: setting_data` (every field is required).
    Omit `units`, or copy the card's units string exactly. Give no `range` when the question
    says the value is known. With a `posterior` calibration, a drawn prior on a parameter it does not
    calibrate is refused, because the fit does not condition on it. Either calibrate the parameter (if the
    card marks it calibrated) or hold it at its value.
  - A per-unit attribute needs `scale` (`linear`, or `log` where the attribute is exp(z)); its `range` and prior
    are on that scale.
  - A parameter the data do not inform, such as a declared R0 range, may be calibrated with that range
    as its prior. It is then classed prior-dominated and gets its prior_range test.

## When the question asks for quantities, not an allocation

Some questions ask for estimates with intervals (a reproduction number, an attack rate) and a yes/no statement,
with nothing to allocate. Write `deliverable.kind: estimates`. The sections are in the docstring of
`toolkit/spec/estimates.py`, and `estimates.toy_spec()` is a valid example. Leave out `options`, `constraints`,
`comparator` and `objective`: they are refused.

- **One population.** The units table has one row (derived like any other), with the population column bound to the
  engine's population attribute.
- **Dynamics.** `dynamics.generation_interval` cites the question's file and its columns, and copies its values, lag 1
  first. The harness checks the values against the file. When generation-interval uncertainty could move an output,
  declare `dynamics.generation_interval.scale_range: {range: [lo, hi], steps?: 5, source}` (`0 < lo <= 1 <= hi`, odd
  `steps` in `[3, 9]`). `dynamics.transmissibility` is `constant`, `{knots: [...]}`, or a structural pool
  `{pool: [constant, {knots: [...], priors: {"transmissibility:1": ...}}], weighting?: marginal_likelihood | equal}`
  when alternative transmissibility structures could move the output (at most 15 combined variants).
- **Observation sources.** Each data set is a source with a frame and a measurement model: a reporting fraction is
  an `under_ascertainment` bias with a prior and a source, never an engine parameter. A reporting delay is
  `delay: {pmf, source}` on the engine's step grid. Overdispersion is `noise: {model: negbin, dispersion: {param,
  prior, source}}`. No source is the truth.
- **Calibration** is `posterior`. `calibration.priors` gives every engine parameter the card marks `calibrated`, and
  every unit attribute the data do not give (for example the susceptible share at the start, when there is no
  serosurvey). Each has a prior and a source. Take ranges from the engine's `ranges.yaml` or from the question, and
  keep their stated spread. A quantity the question does not give is a prior over its plausible range, never a
  midpoint. `calibration.targets` names the series file, its source, its step column (1 is the first step of the
  horizon) and its count column.
- **Names.** Each observation parameter (a bias parameter, a dispersion) has its own name. It must not be the name of a
  calibration prior, an engine parameter or an engine unit attribute. Frame exclusions are not supported for a count
  series. A reporting fraction's prior lies within [0, 1]. The engine must accept the corners of the prior box, taken
  at each prior's support ends. The validator runs the engine there; above 64 corners it samples them, and the
  analysis still stops on any refusal. For example, keep the susceptible share's lower end above the seed's upper end.
- **Uncertainty.** List `calibration` and `observation` as sources, plus `generation_interval` whenever `scale_range`
  is declared and `transmissibility_structure` whenever `transmissibility.pool` is declared. When a structural
  assumption is held fixed instead of varied or pooled, list it in `uncertainty.excluded: [{kind, reason}]` so the
  interval label states what it omits. Declared decision tests are refused: the automatic `prior_range` tests run.
- **Outputs.** `deliverable.windows` names the windows. Each output in `deliverable.outputs` is an engine window
  metric (read its card) with the name the question asks for. Check which reproduction number the question means.
  For example, `reff_ref` is the end of the window with the transmissibility of its start; `reff_end` uses the last
  step's. A yes/no question is `deliverable.decision` (a threshold rule with three descriptive statements). The
  harness computes the probability and picks the statement.
- **What the data do and do not determine** is computed, not written. Each undetermined parameter gets an automatic
  test at both ends of its declared range, and each output is classed `determined_by_data` or
  `set_by_declared_ranges`.

## Cost-effectiveness, fiscal horizons, 2D price surfaces, and budget envelopes

Whenever the question asks for cost-effectiveness, ICERs, net monetary benefit (NMB), WTP
thresholds, DALYs/QALYs, budget impact, threshold prices, or fixed-budget strategy comparisons,
declare a complete `cost_effectiveness` section (full schema in `toolkit/spec/cea.py`). Use
`deliverable.kind: cost_effectiveness` for standalone strategy evaluation (no allocation ILP),
or keep `deliverable.kind: package_per_unit` to attach CEA as an add-on to unit allocation.

- **Core accounting.** Declare `strategies` (include standalone single-component arms alongside
  combined arms when contrasting mechanisms), `reference` (funded status quo), `perspectives`
  (`health_system`, `societal`, ...), `time_horizon: {start, stop, deaths: window | lifetime}`,
  `payers` (mapping every cost item to its payer), `discounting: {costs: {rate}, health: {rate},
  base_year, timing: uniform_accrual | start_of_year}`, `health_measure: {kind: dalys | qalys,
  events: {<outcome>: {yld?: {...}, death?: true, yll_age_years?: ...}}}`, `consequence_costs`
  (averted medical/treatment cost offsets wired to engine outcomes), `thresholds: [{id,
  usd_per_unit, source}]`, and optional `budget_impact: {horizon_years, payers, ...}`. Mark
  `death: true` on mortality events so YLLs are never silently zero, keep background/backup care
  symmetric across arms, and match prices to the decision-maker's payer tier.
- **Multi-horizon reporting (`cost_effectiveness.reporting_horizons`).** When the question asks
  for both a short-term fiscal horizon and a longer epidemiological/lifetime horizon (e.g., 5–10
  years alongside 25 years or lifetime), declare `reporting_horizons: [{id, start, stop,
  deaths?: window | lifetime, discounting?: {...}, budget_impact?: {...}}]` (up to 6 secondary
  horizons). The harness evaluates each horizon's full discounted costs, health, frontier/ICERs,
  NMB choices, and fiscal budget impact, emits `cea.horizon.<id>.*` claims, renders multi-horizon
  tables in `results.md`, and verifies `spec_ref: cost_effectiveness.reporting_horizons[id=<id>]`
  in `deliverables.yaml`.
- **1-way threshold prices and automatic 2D price surfaces (`prices`, `price_surfaces`).**
  Declare uncertain or negotiated product prices in `prices: [{id, cost_item, role, range:
  [lo, hi], grid: [...], target_strategy?: ...}]`. Whenever two or more prices are declared and
  `price_surfaces` is omitted, the harness automatically computes the 2D bivariate NMB-optimal
  surface for the first pair (plus `analysis/cea_price_surfaces.csv` and `figures/price_surface.png`
  on true price coordinates with a base-price crosshair across WTP thresholds). Declare
  `price_surfaces: [{id, x_price, y_price}]` explicitly to pick specific pairs or multiple surfaces.
- **Budget-constrained standalone strategy comparison (`cost_effectiveness.budget_envelopes`).**
  When comparing standalone strategies under fixed annual or horizon spending caps, declare:

      cost_effectiveness:
        budget_envelopes:
          horizon_id: primary            # or any reporting_horizons id
          basis: gross_program           # or net_health_system
          period: annual                 # or horizon
          envelopes:
            - {id: cap_low, usd: 5000000}
            - {id: cap_mid, usd: 15000000}
          # Optional Tier 2 mechanistic uptake solver (for nonlinear / transmission engines):
          # uptake_control:
          #   arm_a: {parameter: uptake_a, bounds: [0.0, 1.0]}
          #   arm_b: {parameter: uptake_b, bounds: [0.0, 1.0]}

  For each envelope and strategy, the harness computes `full_scale_spend`, `fits_envelope`,
  `budget_gap_usd`, feasible `scale`, `spend`, `delta_cost_vs_ref`, `delta_health_vs_ref`,
  `icer_vs_ref`, `nmb_by_threshold`, `cea.envelope.*` claims, a summary table in `results.md`,
  and `figures/budget_frontier.png`. With `uptake_control`, strategies exceeding a cap are
  re-evaluated mechanistically via `brentq` over each strategy's `{parameter, bounds}` instead of
  linear proportional scaling.

## Agent-built engines (`engine.build`)

When no registered engine in `toolkit/engines/registry.yaml` captures the mechanisms a
question requires, declare `engine.build` instead of forcing an ill-fitting engine (the full
request schema and example are in `toolkit/engines/built/requested.py`). After spec sign-off,
the harness builds, admits (`A1`–`A11`), and signs the engine before analysis runs.

- **Contract and outputs.** Declare `kind: starsim_module` or `kind: closed_form`, the
  requested `age_groups`, `components`, `unit_attributes` (with valid ranges), `parameters`
  (with `kind`, `default`, `range`, and `decision_inputs` mapping components to their
  parameters and expected sign), `outputs` (`per_capita`, `windows`, `cost_drivers`), and
  `trials` (every published or stated efficacy/rate benchmark).
- **State observation targets.** When using `calibration: {method: posterior, targets: {kind:
  observations, ...}}` with `latent: immunity` or `latent: susceptible`, include `immunity`
  or `susceptible` in `engine.build.request.outputs.per_capita` so the admitted engine
  exposes per-group state shares through the standard `Outcomes` contract (agent-built
  engines do not implement `initial_state()`).
- **Benchmark coverage (A8).** Every active component value used in `options.engine_map`
  must be covered by either a benchmark entry in `engine.build.request.trials` (naming that
  component value in its arms) or an explicit `engine_departures` entry with a
  `decision_test` that varies its effect parameters; otherwise admission pauses for a spec
  amendment.
- **YAML types.** Quote ISO dates such as `decision_date: "2026-04-01"` so YAML loads them
  as strings rather than `datetime.date` objects.

## Engine benchmarks that are not in band

An engine is not eligible for a component the options use when a benchmark covering it (the engine's
`benchmark_coverage.yaml`) is `out_of_band`, `not_assessable` or `band_mis_based` in its verified record, or when
no benchmark covers the component. A cost-per-outcome benchmark gates only when the spec charges the component
through the engine cost output it prices; otherwise it is reported. The pre-sign check names each problem.
Prefer options and an engine the evidence supports. When the decision still needs that engine, declare a
departure for the owner to sign, never a silent one:

    engine_departures:
      - {engine: <card name>, benchmark: <id>, reason: "<why the decision may still use it>",
         decision_test: <an analysis.decision_tests id that varies that effect>}
      - {engine: <card name>, component: <engine component>, reason: "...", decision_test: <id>}

The decision test must run on this run's path and change the related effect
(toolkit/spec/preconditions.py `decision_test_runs`): a parameter_value test on an effect parameter the coverage
file names for it, with at least two values spanning its declared range (or `range_fraction` of it, stated in the
departure) and, on the emulator path, on an emulator input (a fitted parameter, a drawn prior or a spec value); or,
for an interaction benchmark only, an interaction_rescale test on that benchmark that rescales one of its two
components given the other. The run then checks what the test actually did; a departure whose test did not take
effect is a finding only the owner can resolve. Only components some
allowed package holds are checked. The owner's signature makes a departure
count; under `--signoff lead` (unattended runs, owner default D2) the lead's signature makes it count as
provisional (`provisional_lead`), and the results list it as not reviewed by the owner. The report declares each
departure as a limitation. A held-out benchmark is validation: its result stands, and no parameter is ever tuned toward it. A
fit target out of band means the engine's fit failed; it gates the same way.

## Calibration targets the run cannot meet (the conflict rule)

State the owner's default (D5) in every new spec; the harness adds it to a draft that has none:

    conflicts:
      policy: declare_and_test      # "stop" keeps a miss as a block
      never_declare: [<target, source or unit id>]    # optional: targets that must be met

Under it, a calibration miss nobody declared is held out, declared and tested automatically (its units' calibration
targets moved to each end of `test_scales`, the plan re-solved), and the run continues; it pauses for the owner only
when that test changes the plan (toolkit/analysis/conflicts.py). Declare known misses in
`calibration.joint.unmatched.declared` as before: they keep their own decision tests.

## What not to do

- Do not type a result, an effect size from the data, or an interval into the spec: the
  spec holds inputs and choices; the harness computes the rest.
- Do not leave an owner decision implicit (a group rule, a reserve, a cost item left out).
  If the question does not settle it, write the choice and flag it for the owner at
  sign-off.
- Do not mark a parameter `calibrated` that the engine card fixes or fits from its
  benchmark pack.
- Do not put digits in a decision test's `text`: it says in words what the test asks
  ("does the plan change if the effect is at the low end of its range?"). The values tested
  and the results are rendered from computed claims, and a text with a number is refused.
  The same holds for the yes, no and undetermined texts of `deliverable.decision.statements`:
  the harness renders the threshold and the probability.
- Cite a question's input files by their staged path (`data/inputs/<the path in the question>`),
  never by the repository path: only the staged copy is in the run directory.
- Do not give a value in `engine_parameters` for a parameter the engine card lists as
  `calibrated` or `fitted`: fitting sets it, and the entry is refused. Calibrate a `calibrated`
  one under `calibration`, or leave it to the engine; a `fitted` one is set by the engine's own
  fit (`calibration` accepts kind `calibrated` only): leave it out.
