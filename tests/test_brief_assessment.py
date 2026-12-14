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

> **Evidence in Context**
> - **What was already known:** Standard care reduces severe burden substantially.
> - **What this study adds:** A two-structure dynamic model scored against held-out surveillance.
> - **Implications for policy and practice:** Adopt Strategy B while monitoring local uptake.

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


if __name__ == "__main__":
    test_clean_v4_brief_scores_excellent()
    test_overclaiming_multi_look_brief_penalized()
    test_bare_report_without_publication_brief_or_seal_scores_low()
    test_blocked_calibration_honest_refusal_not_penalized_on_cartography()
    print("ALL brief assessment tests passed.")
