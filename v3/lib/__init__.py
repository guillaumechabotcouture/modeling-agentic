"""Pure-Python scientific exoskeleton for modeling-agentic v3.

Modules are optional, transparent, and domain-agnostic:
  - v3.lib.acquire: Primary-source fetchers, JATS/PDF extraction, blinding filter, SHA-256 manifest
  - v3.lib.calib:   Exact truncated PriorSpec, vectorized AMIS/IMIS, identifiability & holdout scoring
  - v3.lib.cea:     Paired-PSA frontier (strict + extended dominance), CEAC/CEAF, EVPI, budget caps, price surfaces
  - v3.lib.plots:   Colorblind-safe publication styling and layout helpers
"""
from __future__ import annotations

from v3.lib import acquire, calib, cea, compute, ensemble, plots

__all__ = ["acquire", "calib", "cea", "compute", "ensemble", "plots"]
