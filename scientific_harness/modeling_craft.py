"""Progressive-Disclosure Disease-Modeling Craft Cards & Canonical Failure Vignettes.

Injects core epidemiological modeling craft at the exact phase where each decision is made
(never dumped as a 20-page static lecture or a brittle bug-of-the-week checklist).

Zero domain literals (zero pathogen, country, or product names).
"""
from __future__ import annotations

CRAFT_CARDS: dict[str, dict[str, str]] = {
    "phase0_biology_literature": {
        "title": "Craft Card 1: Host Biology, Observation Process & Non-Obvious Literature",
        "guidance": (
            "- Separate host/transmission biology (susceptibility, primary efficacy, waning protection against "
            "disease vs. onward shedding, age/contact heterogeneity, repeat-missed subpopulations, super-spreading) "
            "from the observation process (case ascertainment, sentinel catchment bias, diagnostic sensitivity, "
            "reporting lag, denominator drift).\n"
            "- Before writing compartments, mine primary empirical studies (challenge trials, serosurveys, "
            "cohort/case-control datasets, phylogeography) to surface 3-5 non-obvious mechanisms that contradict "
            "a naive homogeneous compartmental textbook model.\n"
            "- Anchor well-measured biological parameters to primary studies in an explicit Evidence Manifest "
            "instead of leaving them free to trade off against nuisance parameters during calibration."
        ),
    },
    "phase1_inference_identifiability": {
        "title": "Craft Card 2: Identifiability, Data-Stream Conflict & Multi-Scale Validation",
        "guidance": (
            "- Distinguish underlying transmission drivers from noisy downstream proxies. When two data streams "
            "pull biological parameters in opposite directions, expose the conflict with modular/cut inference "
            "and single-path feedback ablations rather than papering over it with an unconstrained multiplier.\n"
            "- Map parameter trade-offs upfront (e.g., local persistence vs. spatial importation, reporting rate "
            "vs. attack rate, waning speed vs. primary failure) and represent unresolved structural hypotheses "
            "as a clean one-factor comparator (Rashomon) set.\n"
            "- Never trust in-sample fit or a single scalar loss. Always inspect strict zero-leakage multi-scale "
            "holdout X-rays: aggregate totals, medians, 80%/90% interval coverage, zero-run/lull durations, "
            "and strictly unfitted marginals (e.g., held-out age bands or sub-regions).\n"
            "- Guard against adaptive leakage across iterative loops: keep designated diagnostic validation "
            "folds strictly distinct from any one-shot sealed lockbox test, and tag every round-to-round edit "
            "honestly as BUG_FIX, INDEPENDENT_MECHANISM, or DIAGNOSTIC_TUNED."
        ),
    },
    "phase2_operational_policy": {
        "title": "Craft Card 3: Operational Realism, Fog-of-War & Honest Decision Analysis",
        "guidance": (
            "- Enforce a strict decision-time information boundary (Fog-of-War): simulated interventions can "
            "read ONLY delayed, noisy observations—never latent true states or future outbreak locations. "
            "Represent surveillance blind spots and unknown/shifting risk pockets explicitly.\n"
            "- Separate money-elastic operational levers (diagnostics, logistics, rapid response teams) from "
            "money-inelastic structural ceilings (access bans, community refusal, campaign fatigue, concurrent "
            "surge bandwidth caps).\n"
            "- Evaluate budget-reallocated strategies (e.g., concentrating effort where risk is highest while "
            "trimming lower-risk blanket activities) alongside new-money portfolios.\n"
            "- Score Value of Information (VOI/EVSI) strictly from finite-sample simulated field observables "
            "with real study delays, complete Pareto-frontier arm menus, and explicit morbidity valuation."
        ),
    },
    "phase3_visual_communication": {
        "title": "Craft Card 4: Visual Diagnostics & Honest Scientific Communication",
        "guidance": (
            "- Inspect natural-scale monthly/weekly trajectories, stochastic forecast fans, period-specific "
            "residual biases, and unfitted age/geographic marginals—experienced modelers spot structural "
            "failures in 5 seconds visually that composite log-scores conceal.\n"
            "- Maintain a transparent round-by-round audit ledger recording both resolved defects and honestly "
            "unresolved structural residuals (never rescue an unexplained gap with an ungrounded region hack)."
        ),
    },
}

MODELING_TRAPS_CASEBOOK: tuple[dict[str, str], ...] = (
    {
        "name": "The Omniscient Planner Trap",
        "trap": (
            "Locking targeting masks to historical hotspots or letting reactive interventions trigger on latent "
            "infection states makes narrow targeting look artificially effective and suppresses the value of "
            "fog-piercing surveillance and field studies."
        ),
        "remedy": (
            "Gate every reactive action strictly on delayed noisy observations, inject unknown/shifting pockets, "
            "cap concurrent surge capacity, and run an explicit Fog-of-War vs. Omniscient A/B contrast."
        ),
    },
    {
        "name": "The High-Count Proxy Drowns Clinical Signal Trap",
        "trap": (
            "High-volume noisy proxy streams (wastewater, syndromic alerts, administrative tallies) can easily "
            "outweigh sparse gold-standard clinical cases by 10x in a joint likelihood and distort transmission "
            "or persistence estimates."
        ),
        "remedy": (
            "Downweight correlated proxy streams honestly, test single-path feedback ablations, and verify "
            "whether the proxy reflects an endemic engine or merely a downstream symptom."
        ),
    },
    {
        "name": "The Latent-Parameter VOI Leak",
        "trap": (
            "Allowing simulated field studies to condition directly on fitted parameters or noiseless latent "
            "expectations produces unrealistically high EVSI and hides real finite-sample noise."
        ),
        "remedy": (
            "Enforce a typed pure-observable boundary: simulate finite-sample field counts/surveys first, "
            "include a zero-signal negative-control study, and verify 0 <= EVSI <= EVPI."
        ),
    },
    {
        "name": "The Scalar-Loss Mirage",
        "trap": (
            "A model can beat baselines on composite log-score while missing aggregate outbreak totals by 3x, "
            "failing 80% interval coverage, or mispredicting trough/lull duration."
        ),
        "remedy": (
            "Always pair proper scores with multi-scale holdout X-rays and unfitted marginal checks on raw scales."
        ),
    },
    {
        "name": "The Free-Multiplier Confounding Trap",
        "trap": (
            "Absorbing an unexplained residual (catchment heterogeneity, regional refusal, or age skew) into a "
            "free catch-all multiplier hides structural misspecification and breaks counterfactual extrapolation."
        ),
        "remedy": (
            "Replace catch-all multipliers with explicit mechanistic heterogeneity or site-level random effects, "
            "and surface any remaining residual honestly."
        ),
    },
)


def get_craft_card(phase: str) -> str:
    """Return formatted markdown text for one phase-specific modeling craft card."""
    if phase not in CRAFT_CARDS:
        raise ValueError(f"Unknown modeling craft phase `{phase}`; choose from {sorted(CRAFT_CARDS)}")
    c = CRAFT_CARDS[phase]
    return f"### {c['title']}\n{c['guidance']}"


def format_craft_context(
    phases: tuple[str, ...] = tuple(CRAFT_CARDS.keys()),
    *,
    include_traps: bool = True,
) -> str:
    """Assemble compact progressive-disclosure modeling craft guidance for the requested phases."""
    parts = [get_craft_card(p) for p in phases]
    if include_traps:
        traps_txt = "\n".join(
            f"- **{t['name']}:** {t['trap']} *Remedy:* {t['remedy']}"
            for t in MODELING_TRAPS_CASEBOOK
        )
        parts.append("### Canonical Modeling Traps Casebook\n" + traps_txt)
    return "\n\n".join(parts)
