# Policy Study Brief (Anonymized Real-Prose Fixture)

## Executive Summary
- Host study verdict: {{R:decision:verdict}} across the 2010–2025 evaluation window.
- Pooled holdout accuracy: WAPE {{R:holdout_wape}}, with 95% interval coverage {{R:holdout_coverage}}
  (medians with 95% intervals and 90% CIs across 2.5%–97.5% posterior quantiles).
- The 20-year results are not a paired extension of the 10-year rollout, because the
  3/5/12-month schedule collapses into one rate transition calibrated via 4-chain MCMC.
- The resulting ICER ({{R:cea:frontier:arm_a:icer}}) lies above both 0.5× and 1× GDP per capita
  (also evaluated against a 3× GDP per capita threshold and a 0.05 significance convention).

## Stratified Summary

| Stratum | Holdout WAPE |
|---|---:|
| 40–49 y | {{R:holdout:stratum:g40_49:wape}} |
| 50–64 y | {{R:holdout:stratum:g50_64:wape}} |
| 65+ y | {{R:holdout:stratum:g65p:wape}} |
| 0–4 yrs | {{R:holdout:stratum:g0_4:wape}} |
