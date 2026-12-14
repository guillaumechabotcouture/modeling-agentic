#!/usr/bin/env python3
"""Unit tests for the supplementary 3-axis brief assessment layer (`v3/brief_assessment.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.brief_assessment import assess_workspace_brief

_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 300


def _make_clean_v4_workspace(root: Path, *, looks: int = 1, overclaim_once: bool = False) -> Path:
    out = root / "output"
    out.mkdir(parents=True, exist_ok=True)
    for fn in ("fig1_model_policy_schematic.png", "fig1_data_and_fit.png", "fig2_model_credibility.png", "fig4_decision_cartography.png"):
        (out / fn).write_bytes(_TINY_PNG)
    (out / "governance_appendix.md").write_text("# Governance Appendix\nAudit details.\n", encoding="utf-8")
    (out / "claim_provenance.json").write_text(json.dumps({"claims": {"c1": {"data_refs": ["d.csv"]}}}), encoding="utf-8")
    (out / "claim_review.json").write_text(json.dumps({"claim_tiers": {"c1": "directional_conditional"}}), encoding="utf-8")
    (out / "sensitivity.json").write_text(json.dumps({"phase_map": {"grid": 100}, "risk_gradient": [0.5, 1.0, 2.0]}), encoding="utf-8")
    (out / "holdout_seal_audit.json").write_text(json.dumps({
        "seal_status": "unlocked",
        "pre_unlock_seal_status": "sealed",
        "holdout_looks": looks,
        "frozen_file_changes": [],
    }), encoding="utf-8")

    holdout_line = (
        "The strictly untouched holdout was scored once with zero peeking."
        if overclaim_once
        else (f"The seal audit records holdout looks: {looks}; validation results are treated accordingly.")
    )
    filler = "\n".join(f"Paragraph line {i} discussing clinical and epidemiological implications." for i in range(95))
    brief = f"""# National Intervention Strategy Evaluation, 2026-2035

### Decision Summary by Confidence Tier

*High Confidence: 0 · Directional / Conditional: 4 · Evidence-Limited: 1 · Exploratory / Withheld: 1*

| Confidence Tier | Key Finding | Origin & How Achieved | Basis / Condition |
|---|---|---|---|
| **Directional / Conditional** | Strategy B dominates under cap | Calibrated model inference — 2-stage AMIS + paired PSA | Invariant across both structures |

> **Evidence in Context**
> - **What was already known:** Standard care reduces severe burden substantially.
> - **What this study adds:** New primary-data finding on baseline uptake; price / dose accounting for budget caps; calibrated model inference across two structures.
> - **Implications for policy and practice:** Adopt Strategy B while monitoring local uptake.

### How to Read This Brief & Key Terms

Two competing biological structures (slow-waning structure and fast-waning structure) were tested because historical surveillance alone cannot uniquely distinguish durability mechanisms.

| Term / Abbreviation | Plain-English Meaning |
| --- | --- |
| **AMIS** | Adaptive multiple importance sampling used to calibrate model parameters |
| **PSA** | Probabilistic sensitivity analysis propagating parameter uncertainty |
| **EVPI** | Expected value of perfect information — maximum worth paying to resolve uncertainty |

## 1. Model and policy schematic, and the empirical record

![Figure 1. Model structure and policy levers (schematic)](fig1_model_policy_schematic.png)

### Data and forensics summary

| Issue | Evidence | Handling |
|---|---|---|
| Series discordance | Register vs national | Register prioritized |

## 2. Biological grounding, calibration credibility and claim provenance

### Parameter provenance

| Parameter | Value | Status | Source |
|---|---|---|---|
| Efficacy | 0.90 | Anchored | Trial A |
| Transmission | 1.25 | Fitted | Surveillance |
| Delivery cost | USD 4.00 | Assumed | Proxy |

![Figure 2. Model credibility](fig2_model_credibility.png)
![Figure 3. Data and fit](fig1_data_and_fit.png)

{holdout_line}

### Open reviewer findings
One minor caveat remains on secondary subgroup extrapolation.

### Claim provenance and confidence

| Claim | Tier | Sources |
|---|---|---|
| Primary ranking | Directional / Conditional | 4 files, 6 papers |

## 3. Epidemiological impact and dual decision-rule economics

The efficiency frontier and the do-no-harm frontier both select Strategy B under the annual budget cap with 95% assurance.
Across the 2D strategy phase map and continuous risk gradient, Strategy B wins 94.0% of cells.

![Figure 4. Decision cartography](fig4_decision_cartography.png)

### Structural uncertainty and competing-model comparison
Structural uncertainty accounts for 35% of decision variance; minimax-regret selects Strategy B.
Value of information (EVPI) identifies field efficacy as the top resolving study.

### What flips the decision?

| Condition | Switches to | Threshold |
|---|---|---|
| Unit cost drops | Strategy C | Below USD 2.50 |

## 4. Implementation roadmap, monitoring triggers and references

### Phased delivery and equity milestones
1. Months 0-6: prepare logistics.

### 12-24 Month Monitoring and Decision-Pivot Table

| Indicator | Source | Trigger | Action |
|---|---|---|---|
| Uptake | Registry | Below 60% | Outreach |

### References
1. Smith et al., 2022.

{filler}
"""
    (out / "publication_brief.md").write_text(brief, encoding="utf-8")
    return root


def test_clean_v4_brief_scores_excellent() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = _make_clean_v4_workspace(Path(td) / "clean_v4", looks=1)
        res = assess_workspace_brief(ws)
        assert res["blocked_calibration"] is False
        assert res["composite_tier"] == "excellent", res
        assert res["dimensions"]["brief_clarity_visual"]["score"] >= 0.95
        assert res["dimensions"]["holdout_epistemic_discipline"]["score"] >= 0.95
        assert res["dimensions"]["decision_cartography"]["score"] >= 0.95


def test_overclaiming_multi_look_brief_penalized() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = _make_clean_v4_workspace(Path(td) / "overclaim", looks=2, overclaim_once=True)
        res = assess_workspace_brief(ws)
        ep = res["dimensions"]["holdout_epistemic_discipline"]
        assert ep["checks"]["holdout_honesty_parity"]["score"] == 0.0, ep
        assert ep["score"] < 0.70, ep


def test_bare_report_without_publication_brief_or_seal_scores_low() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "bare"
        (ws / "output").mkdir(parents=True)
        (ws / "output" / "report.md").write_text("# Model Report\nTotal cost 15547154230 USD.\n", encoding="utf-8")
        res = assess_workspace_brief(ws)
        assert res["dimensions"]["brief_clarity_visual"]["score"] < 0.40, res
        assert res["dimensions"]["holdout_epistemic_discipline"]["score"] < 0.30, res
        assert res["dimensions"]["decision_cartography"]["score"] < 0.20, res


def test_blocked_calibration_honest_refusal_not_penalized_on_cartography() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "blocked"
        out = ws / "output"
        out.mkdir(parents=True)
        (out / "policy_gate.json").write_text(json.dumps({"policy_admitted": False}), encoding="utf-8")
        (out / "holdout_seal_audit.json").write_text(json.dumps({"seal_status": "sealed", "holdout_looks": 0}), encoding="utf-8")
        (out / "claim_provenance.json").write_text(json.dumps({"claims": {"c1": {"data_refs": ["d.csv"]}}}), encoding="utf-8")
        (out / "claim_review.json").write_text(json.dumps({"claim_tiers": {"c1": "exploratory_withheld"}}), encoding="utf-8")
        (out / "governance_appendix.md").write_text("# Governance\n", encoding="utf-8")
        (out / "fig1_data_and_fit.png").write_bytes(_TINY_PNG)
        (out / "fig2_model_credibility.png").write_bytes(_TINY_PNG)
        lines = "\n".join(f"Diagnostic note line {i}." for i in range(45))
        (out / "publication_brief.md").write_text(
            f"# Calibration Diagnostic Refusal\n\nPolicy analysis blocked pending calibration.\n"
            f"### Credibility Scope & Limitations\nOpen reviewer findings prevented admission.\n"
            f"### Next Steps Required to Unblock\nRepair solver.\n{lines}\n",
            encoding="utf-8",
        )
        res = assess_workspace_brief(ws)
        assert res["blocked_calibration"] is True
        assert res["dimensions"]["decision_cartography"]["score"] is None
        assert res["dimensions"]["decision_cartography"]["tier"] == "not_applicable_blocked"
        assert res["dimensions"]["holdout_epistemic_discipline"]["score"] >= 0.85, res
        assert res["composite_score"] >= 0.85, res


def test_origin_and_how_achieved_box_and_blanket_collapse_guard() -> None:
    from v3 import brief_format
    box_orig = brief_format.format_confidence_box(
        [
            {"statement": "Baseline CFR is 10-15%", "tier": "high_confidence", "origin": "Existing knowledge", "how_achieved": "Surveillance anchors", "basis": "No open findings"},
            {"statement": "Substitution saves $1.5B", "tier": "directional_conditional", "origin": "Price / dose accounting", "how_achieved": "Price list x survey share", "basis": "Independent of transmission fit"},
        ],
        recommended_strategy="Adopt substitution",
    )
    assert "| Confidence Tier | Key Finding | Origin & How Achieved | Basis / Condition |" in box_orig
    assert "Existing knowledge — Surveillance anchors" in box_orig
    assert "Price / dose accounting — Price list x survey share" in box_orig

    with tempfile.TemporaryDirectory() as td:
        ws = _make_clean_v4_workspace(Path(td) / "collapsed", looks=1)
        out = ws / "output"
        (out / "claim_review.json").write_text(
            json.dumps({
                "claims": {
                    "emp1": {"claim_type": "empirical_forensic", "findings": [], "tier": "exploratory_withheld"},
                    "pol1": {"claim_type": "quantitative_policy", "findings": ["m:1"], "tier": "exploratory_withheld"},
                }
            }),
            encoding="utf-8",
        )
        p = out / "publication_brief.md"
        p.write_text(
            p.read_text(encoding="utf-8").replace(
                "High Confidence: 0 · Directional / Conditional: 4",
                "High Confidence: 0 · Directional / Conditional: 0",
            ),
            encoding="utf-8",
        )
        res = assess_workspace_brief(ws)
        ct = res["dimensions"]["holdout_epistemic_discipline"]["checks"]["claim_triage_and_provenance"]
        assert ct["blanket_exploratory_collapse"] is True
        assert ct["score"] <= 0.80


def test_sensitivity_flip_register_does_not_blanket_block_empirical_or_unmapped_claims() -> None:
    from v3 import claim_review
    from v3._verifier.common import _collect_fork_invariance

    claims = {
        "emp_fact": "Baseline CFR is 10-15%.",
        "cal_fit": "Model fits pre-2020 surveillance.",
        "pol_robust": "Substitution saves money across 63/63 forks.",
        "pol_fragile": "Option 4 improves QALYs.",
    }
    claim_meta = {
        "emp_fact": {"claim_type": "empirical_forensic", "has_empirical_origin": True, "data_files": ["d.csv"], "bib_refs": [], "assumptions": []},
        "cal_fit": {"claim_type": "calibration_fit", "has_empirical_origin": True, "data_files": ["d.csv"], "bib_refs": [], "assumptions": []},
        "pol_robust": {"claim_type": "directional_policy", "has_empirical_origin": False, "data_files": [], "bib_refs": [], "assumptions": []},
        "pol_fragile": {"claim_type": "quantitative_policy", "has_empirical_origin": False, "data_files": [], "bib_refs": [], "assumptions": []},
    }
    # Simulate sensitivity.json with a stress-test decision_flips register list + named fork_invariance dict
    sens_doc = {
        "decision_flips": [
            {"parameter": "waning_rate", "threshold": 0.05, "note": "extreme waning flip"},
            {"claim_id": "pol_fragile", "parameter": "carriage", "note": "H1 vs H2 sign flip"},
        ],
        "fork_invariance": {
            "invariant": False,
            "flipped": True,
            "pol_robust": {"invariant": True, "direction_invariant": True, "flipped": False},
            "other_metric": {"invariant": False, "flipped": True},
        },
    }
    metrics: dict = {}
    _collect_fork_invariance(sens_doc, metrics)
    rev = claim_review.assess_claims(
        claims, [], {"verdict": "PASS", "assessments": []},
        claim_meta=claim_meta,
        fork_invariance=metrics.get("fork_invariance"),
        deterministic_calibration_ok=True,
    )
    assert rev["claim_tiers"]["emp_fact"] == "high_confidence", rev["claims"]["emp_fact"]
    assert rev["claim_tiers"]["cal_fit"] == "high_confidence", rev["claims"]["cal_fit"]
    assert rev["claim_tiers"]["pol_robust"] == "high_confidence", rev["claims"]["pol_robust"]
    assert rev["claim_tiers"]["pol_fragile"] == "exploratory_withheld", rev["claims"]["pol_fragile"]
    assert "fork_decision_flipped" in rev["claims"]["pol_fragile"]["tier_reasons"]


def test_repro_portability_warns_on_unguarded_sched_getaffinity() -> None:
    from v3._verifier.repro import check_offline_reproduction

    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "model").mkdir()
        (app / "output").mkdir()
        (app / "data_collected").mkdir()
        (app / "model" / "reproduce.py").write_text(
            "import os\nn = len(os.sched_getaffinity(0))\n",
            encoding="utf-8",
        )
        (app / "output" / "scenarios.csv").write_text("scenario,metric,point\na,x,1\n", encoding="utf-8")
        hard, warn, metrics = [], [], {}
        check_offline_reproduction(app, hard, warn, metrics, timeout_s=5)
        assert any("sched_getaffinity" in w for w in warn), warn


def test_plain_language_and_acronyms_clarity_axis() -> None:
    with tempfile.TemporaryDirectory() as td:
        clean_ws = _make_clean_v4_workspace(Path(td) / "clean_plain", looks=1)
        clean_res = assess_workspace_brief(clean_ws)
        clean_ax1 = clean_res["dimensions"]["brief_clarity_visual"]
        clean_pl = clean_ax1["checks"]["plain_language_and_acronyms"]
        assert clean_pl["score"] == 1.0, clean_pl
        assert clean_pl["opaque_model_codes"] == []
        assert clean_pl["internal_harness_tags"] == []
        assert clean_pl["unexpanded_method_acronyms"] == []
        assert clean_pl["has_key_terms_table"] is True
        assert clean_ax1["score"] == 1.0, clean_ax1

        jargon_ws = _make_clean_v4_workspace(Path(td) / "jargon_heavy", looks=1)
        pub_p = jargon_ws / "output" / "publication_brief.md"
        orig = pub_p.read_text(encoding="utf-8")
        # Remove Key Terms EVPI definition and inject bare H1/H2, raw internal tags, and unexpanded WAPE/EVPI/ICER
        mutated = (
            orig.replace("Value of information (EVPI)", "EVPI")
            .replace("| **EVPI** | Expected value of perfect information — maximum worth paying to resolve uncertainty |", "")
            + "\nUnder H1, Strategy B wins; under H2, Strategy C leads. "
            "Triage flagged pivotal_blocker and study_fork_sensitive while calibration WAPE was 18%, "
            "EVPI was $1.4M, and ICER (US$) was $2,800.\n"
        )
        pub_p.write_text(mutated, encoding="utf-8")
        jargon_res = assess_workspace_brief(jargon_ws)
        jargon_ax1 = jargon_res["dimensions"]["brief_clarity_visual"]
        jargon_pl = jargon_ax1["checks"]["plain_language_and_acronyms"]
        assert jargon_pl["opaque_model_codes"] == ["H1", "H2"], jargon_pl
        assert "pivotal_blocker" in jargon_pl["internal_harness_tags"], jargon_pl
        assert "study_fork_sensitive" in jargon_pl["internal_harness_tags"], jargon_pl
        for acr in ("WAPE", "EVPI", "ICER"):
            assert acr in jargon_pl["unexpanded_method_acronyms"], jargon_pl
        assert jargon_pl["score"] <= 0.25, jargon_pl
        assert jargon_ax1["score"] < clean_ax1["score"] - 0.08, (jargon_ax1["score"], clean_ax1["score"])


if __name__ == "__main__":
    test_clean_v4_brief_scores_excellent()
    test_overclaiming_multi_look_brief_penalized()
    test_bare_report_without_publication_brief_or_seal_scores_low()
    test_blocked_calibration_honest_refusal_not_penalized_on_cartography()
    test_origin_and_how_achieved_box_and_blanket_collapse_guard()
    test_sensitivity_flip_register_does_not_blanket_block_empirical_or_unmapped_claims()
    test_repro_portability_warns_on_unguarded_sched_getaffinity()
    test_plain_language_and_acronyms_clarity_axis()
    print("ALL brief assessment tests passed.")
