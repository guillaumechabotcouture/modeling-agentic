"""Pure-Python scientific exoskeleton for modeling-agentic v3.

Modules are optional, transparent, and domain-agnostic:
  - v3.lib.acquire: Primary-source fetchers, JATS/PDF extraction, blinding filter, SHA-256 manifest
  - v3.lib.calib:   Exact truncated PriorSpec, vectorized AMIS/IMIS, identifiability & holdout scoring
  - v3.lib.cea:     Paired-PSA frontier (strict + extended dominance), Do-No-Harm frontiers,
                    budget-cap affordability & price ceilings, 1D risk curves, 2D strategy phase maps
  - v3.lib.plots:   Colorblind-safe publication styling and layout helpers
"""
from __future__ import annotations

from v3.lib import acquire, calib, cea, compute, ensemble, plots
from v3.lib.calib import (
    pre_lock_sanity_check,
    propagate_stage1_priors,
    run_smc_likelihood,
)
from v3.lib.cea import (
    budget_cap_affordability_grid,
    do_no_harm_frontier,
    risk_gradient_policy_curve,
    strategy_phase_map_2d,
)
from v3.lib.plots import draw_compartment_schematic

__all__ = [
    "acquire",
    "calib",
    "cea",
    "compute",
    "ensemble",
    "plots",
    "propagate_stage1_priors",
    "pre_lock_sanity_check",
    "run_smc_likelihood",
    "draw_compartment_schematic",
    "do_no_harm_frontier",
    "budget_cap_affordability_grid",
    "risk_gradient_policy_curve",
    "strategy_phase_map_2d",
]
