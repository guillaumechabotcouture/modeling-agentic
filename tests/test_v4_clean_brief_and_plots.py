#!/usr/bin/env python3
"""Lean unit tests for v4-clean brief formatting, governance separation, Fig. 1 schematic, publish, handoff, and prompts."""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import brief_format, handoff, publish
from v3.lib import plots
from v3.prompts import templates


def _clean_brief_sample() -> str:
    return (
        "# Executive Policy Brief: Strategy A vs Baseline in Region X\n\n"
        + brief_format.format_confidence_box(
            [
                {"statement": "Strategy A averts 4,200 cases across 2025–2034", "tier": "high_confidence", "basis": "Converged posterior | 3 benchmarks"},
                {"statement": "Unit price ceiling stays below $4.50 at 95% budget cap", "tier": "directional_conditional", "condition": "Coverage >= 82%"},
            ],
            recommended_strategy="Strategy A",
            binding_conditions="subject to unit price <= $4.50",
            evidence_in_context={
                "already_known": "Baseline burden remains concentrated in high-risk strata.",
                "study_adds": "Dual frontier analysis confirms Strategy A dominates without sacrificing health.",
                "implications": "Phased adoption in high-risk strata is fiscally feasible under annual caps.",
            },
            fig1_path="figures/fig1_schematic.png",
        )
        + "\n## Key Findings\n\n"
        "Incremental cost is $12.6 million — an incremental cost-effectiveness ratio (ICER) of $3,000 per case averted — achieving 82% coverage. "
        "Baseline total burden is $15.55 billion (DOI: 10.1016/15547154230; PMID: 32762991; "
        "sha256: 0123456789abcdef12345678; ref DOC-12345678; code `15547154230`).\n\n"
        "| Strategy | Incremental Cost ($M) | Cases Averted | ICER (US$) |\n"
        "| --- | --- | --- | --- |\n"
        "| Baseline | 0.0 | 0 | — |\n"
        "| Strategy A | 12.6 | 4,200 | 3,000 |\n\n"
        "## Implementation Roadmap & Monitoring Triggers\n\n"
        "Phased rollout prioritizes high-risk strata with quarterly supply audits.\n"
    )


def test_separate_governance_preamble_telemetry_subtitles_and_blocked_runs() -> None:
    raw = (
        "---\ntitle: Policy Evaluation Brief\ndate: 2026-06-01\n---\n\n"
        "STATUS: PASS | verify_ok=true\n\n"
        '{"status": "PASS", "holdout_looks": 1, "hard_failures": []}\n\n'
        "## Outstanding specialist findings\n\n"
        "- [pivotal_direction | rev1] Defect in stratum_b\n\n"
        "## Holdout validation\n"
        "```json\n{\"seal_status\": \"unlocked\",\n\n\"holdout_looks\": 2}\n```\n\n"
        "> [!WARNING]\n> CALIBRATION_GATE: bubblewrap unavailable.\n\n"
        "---\n\n"
        "# Executive Policy Brief: Strategy A vs Strategy B\n\n"
        "Methods transparently discuss holdout_looks and specialist review.\n"
    )
    clean, gov = brief_format.separate_governance_preamble(raw)
    assert clean.startswith("---\ntitle: Policy Evaluation Brief\ndate: 2026-06-01\n---\n")
    assert "# Executive Policy Brief: Strategy A vs Strategy B" in clean
    assert "Methods transparently discuss holdout_looks" in clean
    above_h1 = clean.split("# Executive Policy Brief", 1)[0]
    for tok in ("STATUS: PASS", '"holdout_looks": 1', "pivotal_direction", "CALIBRATION_GATE", "bubblewrap", "[!WARNING]"):
        assert tok not in above_h1
        assert tok in gov
    assert brief_format.separate_governance_preamble(clean) == (clean, "")

    # Legitimate domain subtitles containing quarantine/specialist/seal must stay untouched
    for sub in ("**Quarantine & Isolation Policy Brief**", "*Specialist Diagnostic Screening Notice*", "*Cold-Chain Seal Integrity Review*"):
        md = f"{sub}\n\n# Executive Policy Brief\n\nBody.\n"
        c_md, ext = brief_format.separate_governance_preamble(md)
        assert ext == "" and sub in c_md

    # Blocked calibration abstention brief preserves BLOCKED banner, verified data & top 3 next steps
    blocked = brief_format.format_blocked_brief(
        "Region X Policy Evaluation",
        gate_reason="all_policy_claims_pivotal_blocked",
        seal_status="sealed",
        holdout_looks=0,
        verified_data_summary=["Primary surveillance spans 2015–2024.", "Denominator reconciled to census."],
        blocking_defects=["Pivotal amplitude target failed free-run check."],
        next_steps=["Switch to SMC likelihood.", "Add finite-population depletion.", "Re-verify benchmark replay.", "Extra step trimmed."],
    )
    assert blocked.startswith("# BLOCKED — DO NOT USE FOR POLICY DECISION")
    assert "Verified Primary Data Summary" in blocked
    assert "3. Re-verify benchmark replay." in blocked
    assert "4. Extra step trimmed." not in blocked
    assert brief_format.separate_governance_preamble(blocked) == (blocked, "")
    assert brief_format.lint_brief_and_report(blocked)["ok"] is True


def test_confidence_box_four_tiers_no_forced_none_and_evidence_in_context() -> None:
    # Directional / Conditional ONLY -> must still emit recommendation, NEVER "Recommended strategy: none"!
    box_dir = brief_format.format_confidence_box(
        [
            {"statement": "Strategy A outperforms baseline on direction", "tier": "directional_conditional", "condition": "Magnitude caveated"},
            {"statement": "Long-run spillover durability", "tier": "evidence_limited", "basis": "Non-identifiable from pre-rollout data"},
            {"statement": "Subgroup C exact ICER", "pivotal_blocked": True, "basis": "Calibration miss"},
        ],
        recommended_strategy="Strategy A",
        binding_conditions="if unit price <= $5.00",
        evidence_in_context={
            "already_known": "Existing care leaves residual burden.",
            "study_adds": "Directional advantage holds across structural hypotheses.",
            "implications": "Initiate conditional procurement with price ceiling.",
        },
        fig1_path="figures/fig1_schematic.png",
    )
    assert "**Recommended strategy:** Strategy A *(directional / conditional)* — if unit price <= $5.00" in box_dir
    assert "recommended strategy: none" not in box_dir.lower()
    assert box_dir.index("**Directional / Conditional**") < box_dir.index("**Evidence-Limited**") < box_dir.index("**Exploratory / Withheld**")
    assert "**What was already known:**" in box_dir and "**What this study adds:**" in box_dir and "**Implications for policy and practice:**" in box_dir
    assert "![Figure 1. Model Structure & Policy Levers](figures/fig1_schematic.png)" in box_dir

    # All-withheld claims -> abstains cleanly
    box_wh = brief_format.format_confidence_box(
        [{"statement": "Headline ICER", "pivotal_blocked": True}],
        recommended_strategy="Strategy A",
    )
    assert "Withheld pending calibration" in box_wh

    # Substring safety on tier normalization
    assert brief_format._normalize_confidence_tier({"tier": "allowed_with_conditions"}) == "Directional / Conditional"
    assert brief_format._normalize_confidence_tier({"tier": "below_threshold_pass"}) == "High Confidence"
    assert brief_format._normalize_confidence_tier({"tier": "low_confidence"}) == "Exploratory / Withheld"
    assert brief_format._normalize_confidence_tier({"status": "no_open_findings"}) == "High Confidence"
    assert brief_format._normalize_confidence_tier({"status": "evidence_limited"}) == "Evidence-Limited"


def test_linter_clean_pass_number_parsing_and_error_detection() -> None:
    brief = _clean_brief_sample()
    ans = {
        "scalar_outputs": {
            "strategy_a_incremental_cost_usd": 12_600_000.0,
            "strategy_a_cases_averted": 4200,
            "strategy_a_icer_usd": 3000.0,
            "strategy_a_coverage_rate": 0.82,
            "baseline_burden_usd": 15_547_154_230.0,
        }
    }
    res = brief_format.lint_brief_and_report(brief, answer_json=ans)
    assert res["ok"] is True, res
    assert res["errors"] == [] and res["warnings"] == []

    # Unit scaling does not misfire on "100 m", "6 m", "2 t", "Figure 1 b", or "10 - 20"
    vals = brief_format._extract_prose_numbers("Spend $5.2mn ($1.4bn total); buffer 100 m; age 6 m; mass 2 t; Figure 1 b; range 10 - 20.")
    assert any(abs(v - 5_200_000.0) < 1.0 for v in vals)
    assert any(abs(v - 1_400_000_000.0) < 1.0 for v in vals)
    assert not any(abs(v - 100_000_000.0) < 1.0 for v in vals)
    assert not any(v < 0 for v in vals)

    # Catch raw preamble, unformatted 8+ digit ints, missing Fig. 1, forced none, and missing scalar
    bad = (
        "STATUS: PASS\n\n# Bad Brief\n\n**Directional / Conditional** finding.\n"
        "Recommended strategy: none\n\nTotal spend was 15547154230 and net delta -12500000.\n"
    )
    bad_res = brief_format.lint_brief_and_report(bad, answer_json={"scalar_outputs": {"missing_val": 9876.0}})
    assert bad_res["ok"] is False
    for code in ("no_raw_preamble_above_title", "no_unformatted_large_integers", "fig1_schematic_present", "no_forced_none_recommendation", "headline_consistency"):
        assert any(code in e for e in bad_res["errors"]), (code, bad_res["errors"])
    assert "15547154230" in bad_res["metrics"]["unformatted_large_integers"]
    assert "-12500000" in bad_res["metrics"]["unformatted_large_integers"]


def test_draw_compartment_schematic_png_pdf_svg_and_thread_safety() -> None:
    import matplotlib as mpl

    assert plots.plot_model_policy_schematic is plots.draw_compartment_schematic
    assert plots._parse_edge_target("low-risk -> high-risk") == ("low-risk", "high-risk")
    assert plots._parse_edge_target("state-a → state-b") == ("state-a", "state-b")

    states = [
        {"id": "low-risk", "label": "Susceptible (Low-Risk)", "sublabel": "Baseline stratum", "group": "base"},
        {"id": "high-risk", "label": "Exposed / Latent", "sublabel": "Incubation", "group": "exposed"},
        {"id": "infectious_mild", "label": "Mild Infectious", "group": "infectious"},
        {"id": "infectious_severe", "label": "Severe Infectious", "group": "severe"},
        {"id": "recovered", "label": "Recovered", "sublabel": "Waning immunity", "group": "immune"},
    ]
    transitions = [
        {"from": "low-risk", "to": "high-risk", "label": "Force of infection"},
        {"from": "low-risk", "to": "infectious_mild", "label": "Direct onset"},
        {"from": "high-risk", "to": "infectious_mild", "label": "Mild progression"},
        {"from": "high-risk", "to": "infectious_severe", "label": "Severe progression"},
        {"from": "infectious_mild", "to": "recovered", "label": "Recovery"},
        {"from": "infectious_severe", "to": "recovered", "label": "Clinical recovery"},
        {"from": "recovered", "to": "low-risk", "label": "Immunity waning"},
        {"from": "infectious_mild", "to": "infectious_mild", "label": "Re-exposure"},
    ]
    levers = [
        {"name": "Lever A (Prophylaxis)", "targets": ["low-risk", "high-risk"], "effect": "Reduces susceptibility", "group": "prev"},
        {"name": "Lever B (Transmission Control)", "target": "low-risk -> high-risk", "effect": "-40% contact hazard", "group": "ctrl"},
        {"name": "Lever C (Early Treatment)", "target": ("high-risk", "infectious_severe"), "effect": "-55% severe risk", "group": "tx"},
    ]

    rc_before = dict(mpl.rcParams)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out_png = root / "fig1_schematic.png"
        saved = plots.draw_compartment_schematic(
            states, transitions, levers, out_path=out_png,
            title="Figure 1. Model Structure & Policy Levers",
            subtitle="Multi-state flow with feedback waning and grouped policy levers",
            extra_formats=("pdf", "svg"),
        )
        assert saved == out_png and out_png.stat().st_size > 10_000 and out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert out_png.with_suffix(".pdf").read_bytes()[:4] == b"%PDF"
        assert "<svg" in out_png.with_suffix(".svg").read_text(encoding="utf-8")

        def _worker(i: int) -> Path:
            return plots.draw_compartment_schematic(
                ["S", "I", "R"], [("S", "I", "beta"), ("I", "R", "gamma")],
                [{"name": "Lever 1", "target": "S->I", "effect": "-35%"}],
                out_path=root / f"w_{i}.png",
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for p in pool.map(_worker, range(4)):
                assert p.is_file() and p.stat().st_size > 5_000
    assert dict(mpl.rcParams) == rc_before

    with pytest.raises(ValueError):
        plots.draw_compartment_schematic([], [], out_path="/tmp/unused_schematic.png")


def test_publish_bundle_docx_symlink_guard_and_handoff_integration() -> None:
    from docx import Document

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        out = app / "output"
        (out / "figures").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "model" / "engine.py").write_text("x = 1\n", encoding="utf-8")

        plots.draw_compartment_schematic(["S", "E", "I", "R"], [("S", "E", "lambda"), ("E", "I", "sigma"), ("I", "R", "gamma")], [{"name": "Strategy A", "target": "S->E", "effect": "-50%"}], out_path=out / "figures" / "fig1_schematic.png")
        raw_brief = "STATUS: PASS\n\n## Outstanding specialist findings\n- [pivotal_magnitude] Minor CI width note\n\n---\n\n" + _clean_brief_sample()
        brief_p = out / "publication_brief.md"
        brief_p.write_text(raw_brief, encoding="utf-8")
        (out / "answer.json").write_text(json.dumps({"scalar_outputs": {"strategy_a_incremental_cost_usd": 12_600_000.0, "strategy_a_cases_averted": 4200, "strategy_a_icer_usd": 3000.0, "strategy_a_coverage_rate": 0.82, "baseline_burden_usd": 15_547_154_230.0}}), encoding="utf-8")
        (out / "holdout_seal_audit.json").write_text(json.dumps({"seal_status": "unlocked", "holdout_looks": 1}), encoding="utf-8")
        (out / "claim_review.json").write_text(json.dumps({"has_unresolved_findings": False, "claims": {"c1": {"status": "no_open_findings", "statement": "Strategy A dominates"}}}), encoding="utf-8")

        # 1. convert_md_to_docx cleans preamble in memory without mutating brief_p
        docx_clean = out / "clean.docx"
        info = publish.convert_md_to_docx(brief_p, docx_clean)
        assert info["bytes"] > 10_000 and info["n_figs"] == 1 and info["n_tables"] >= 2
        assert brief_p.read_text(encoding="utf-8") == raw_brief
        clean_txt = "\n".join(p.text for p in Document(str(docx_clean)).paragraphs)
        assert "STATUS: PASS" not in clean_txt and "pivotal_magnitude" not in clean_txt

        # 2. Symlink protection on governance_appendix.md
        outside = root / "secret.md"
        outside.write_text("KEEP", encoding="utf-8")
        (out / "governance_appendix.md").symlink_to(outside)
        with pytest.raises(ValueError, match="symlink"):
            publish.prepare_clean_publication_bundle(app)
        assert outside.read_text(encoding="utf-8") == "KEEP"
        (out / "governance_appendix.md").unlink()

        # 3. Bundle separation preserves author appendix notes, updates handoff, and is idempotent
        (out / "governance_appendix.md").write_text("## Author Note\nPreserved verbatim.\n", encoding="utf-8")
        assert "output/governance_appendix.md" not in handoff.artifact_hashes(app, include_brief=False)
        assert "output/governance_appendix.md" in handoff.artifact_hashes(app, include_brief=True)
        handoff.write_handoff(app, verification={"ok": True}, publication="published")

        res1 = publish.prepare_clean_publication_bundle(app)
        assert res1["preamble_stripped"] is True and res1["lint"]["ok"] is True, res1
        assert brief_p.read_text(encoding="utf-8").startswith("# Executive Policy Brief:")
        app_txt = (out / "governance_appendix.md").read_text(encoding="utf-8")
        assert "STATUS: PASS" in app_txt and "Preserved verbatim." in app_txt and "`holdout_looks`" in app_txt
        assert handoff._validated_handoff(app)["publication"] == "published"

        res2 = publish.prepare_clean_publication_bundle(app)
        assert res2["preamble_stripped"] is False and res2["extracted_preamble_chars"] == 0
        assert (out / "governance_appendix.md").read_text(encoding="utf-8") == app_txt


def test_v4_clean_prompts_contracts_and_zero_domain_literals() -> None:
    # Verify key v4-clean high-signal contracts exist in templates
    for tok in ("do_no_harm_frontier", "budget_cap_affordability_grid", "risk_gradient_policy_curve", "strategy_phase_map_2d", "draw_compartment_schematic", "auxiliary_outputs", "holdout_looks = 1"):
        assert tok in templates.STAGE2B_PROMPT, tok
    for tok in ("run_smc_likelihood", "FIT_AMPLITUDE_COLLAPSE", "mean / median <= 5x", "finite-population susceptible depletion"):
        assert tok in templates.STAGE2A_PROMPT, tok
    for tok in (
        "governance_appendix.md", "Evidence in Context", "Directional / Conditional", "draw_compartment_schematic",
        "How to Read This Brief & Key Terms", "First-Use Acronym Rule", "Self-Contained Pivotal Caveats", "Validation limits",
    ):
        assert tok in templates.STAGE5_PUBLISH_PROMPT, tok
    assert "NEVER use bare `H1` / `H2` / `H3`" in templates.DEEP_STAGE5_ADDENDUM
    assert "plain-English mechanism label" in templates.DEEP_STAGE5_ADDENDUM
    assert "value of knowing which model structure is right" in templates.DEEP_STAGE5_ADDENDUM
    assert "BLOCKED — DO NOT USE FOR POLICY DECISION" in templates.STAGE5_BLOCKED_DIAGNOSTIC_PROMPT

    # Zero disease/pathogen/drug/vaccine/country/task literals across all owned v3 files
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|chlamydia|pertussis|"
        r"typhoid|cholera|rabies|hpv|mpox|lassa|hiv|polio|influenza|ebola|zika|covid|rotavirus|"
        r"meningococcal|amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|kerala|colombia|china|sweden|kenya|india|uganda|tanzania|europe)\b",
        re.I,
    )
    for rel in ("v3/brief_format.py", "v3/brief_assessment.py", "v3/lib/plots.py", "v3/publish.py", "v3/handoff.py", "v3/prompts/templates.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"


def test_py311_fstring_compat_publish_v3_verify_fallback_and_stage5_wiring() -> None:
    """P0: Zero PEP-701 backslashes in f-strings, publish v3_verify_report.json fallback + review_notice routing,
    docx in-brief tier preservation, Stage 5 clean brief wiring, and blocked banner deduplication."""
    import io
    import tokenize
    from docx import Document
    from v3.orchestrator import V3Config, V3Orchestrator

    # 1. Python 3.11 f-string compatibility scan across all core v3/ & plugin packaging files
    for rel in (
        "v3/brief_format.py", "v3/brief_assessment.py", "v3/publish.py", "v3/orchestrator.py", "v3/claim_review.py",
        "v3/holdout_seal.py", "v3/snapshots.py", "scripts/build_cowork_plugin.py",
        "cowork-plugin/skills/policy-modeling/scripts/export_brief.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        depth = in_expr = 0
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.FSTRING_START:
                depth += 1
            elif tok.type == tokenize.FSTRING_END:
                depth = max(0, depth - 1)
            elif depth > 0:
                if tok.type == tokenize.OP and tok.string == "{":
                    in_expr += 1
                elif tok.type == tokenize.OP and tok.string == "}":
                    in_expr = max(0, in_expr - 1)
                elif in_expr > 0:
                    assert "\\" not in tok.string, f"Python 3.11-incompatible backslash in f-string expr at {rel}:{tok.start[0]}"

    # 2. publish.prepare_clean_publication_bundle reads app_root/v3_verify_report.json fallback & routes review_notice cleanly
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        out = app / "output"
        out.mkdir(parents=True)
        brief_p = out / "publication_brief.md"
        brief_p.write_text(_clean_brief_sample(), encoding="utf-8")
        (app / "v3_verify_report.json").write_text(json.dumps({"ok": True, "stage": "full", "runtime_s": 12.3}), encoding="utf-8")
        notice = "## Outstanding specialist findings\n\n- **Directional / Conditional** (conv_ess_soft_caveat) · Strategy A ranking\n\n"

        r1 = publish.prepare_clean_publication_bundle(app, review_notice=notice)
        assert r1["preamble_stripped"] is False and r1["governance_appendix_path"] is not None
        assert brief_p.read_text(encoding="utf-8").startswith("# Executive Policy Brief:")
        gov_txt = (out / "governance_appendix.md").read_text(encoding="utf-8")
        assert "Outstanding specialist findings" in gov_txt and "**Directional / Conditional**" in gov_txt
        assert "`runtime_s`" in gov_txt and "12.3" in gov_txt
        # Strictly idempotent on repeated invocation
        r2 = publish.prepare_clean_publication_bundle(app, review_notice=notice)
        assert (out / "governance_appendix.md").read_text(encoding="utf-8") == gov_txt and r2["preamble_stripped"] is False

        # convert_md_to_docx keeps clean H1 title AND preserves in-brief confidence tier caveats
        docx_p = out / "tier_brief.docx"
        publish.convert_md_to_docx(brief_p, docx_p)
        doc_paras = [p.text for p in Document(str(docx_p)).paragraphs if p.text.strip()]
        assert doc_paras[0].startswith("Executive Policy Brief:")
        tbl_txt = "\n".join(c.text for t in Document(str(docx_p)).tables for r in t.rows for c in r.cells)
        assert "Directional / Conditional" in tbl_txt and "High Confidence" in tbl_txt

        # 3. Stage 5 orchestrator strips raw preamble above H1 into governance_appendix.md while keeping publication_brief.md clean
        app_s5 = root / "app_s5"

        def b_s5(*, tag: str, prompt: str, **_: object) -> dict[str, object]:
            (app_s5 / "output").mkdir(parents=True, exist_ok=True)
            (app_s5 / "model").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (app_s5 / "decision_contract.yaml").write_text("primary_claims:\n  rank: Primary ranking\n", encoding="utf-8")
            elif tag == "stage5_publish_imrad":
                assert '"claim_tiers"' in prompt
                (app_s5 / "output" / "publication_brief.md").write_text(
                    "STATUS: PASS\n\n## Holdout validation\nseal_status=unlocked\n\n# Clean Lancet Brief\n\n" + ("Clinical policy prose. " * 260),
                    encoding="utf-8",
                )
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        meta_s5 = V3Orchestrator(
            V3Config(app_dir=app_s5, log_dir=root / "logs_s5", state_dir=root / "state_s5", enable_holdout_seal=False, enable_stage125_gate=False, max_cal_repairs=0),
            builder_runner=b_s5,
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'},
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "metrics": {"posterior_ess": 120.0}},
        ).run("Stage 5 clean bundle test")
        assert meta_s5["stage5_pub_brief_ok"] is True
        s5_brief = (app_s5 / "output" / "publication_brief.md").read_text(encoding="utf-8")
        assert s5_brief.startswith("# Clean Lancet Brief") and "STATUS: PASS" not in s5_brief
        s5_gov = (app_s5 / "output" / "governance_appendix.md").read_text(encoding="utf-8")
        assert "STATUS: PASS" in s5_gov and "conv_ess_soft_caveat" in s5_gov

        # 4. Blocked brief starting with '# BLOCKED — DO NOT USE FOR POLICY DECISION' gets NO duplicate '# STATUS: BLOCKED' header
        app_blk = root / "app_blk"

        def b_blk(*, tag: str, **_: object) -> dict[str, object]:
            (app_blk / "output").mkdir(parents=True, exist_ok=True)
            (app_blk / "model").mkdir(parents=True, exist_ok=True)
            if tag == "stage5_blocked_diagnostic_report":
                txt = "# BLOCKED — DO NOT USE FOR POLICY DECISION\n\n## Diagnostic Summary\n\n" + ("Verified data detail. " * 40)
                (app_blk / "output" / "publication_brief.md").write_text(txt, encoding="utf-8")
                (app_blk / "output" / "report.md").write_text(txt, encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.2, "final_text": "ok"}

        meta_blk = V3Orchestrator(
            V3Config(app_dir=app_blk, log_dir=root / "logs_blk", state_dir=root / "state_blk", enable_holdout_seal=False, enable_stage125_gate=False, enable_g1_structural_autopsy=False, max_cal_repairs=0),
            builder_runner=b_blk,
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","critical_issues":[]}'},
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": False, "hard_failures": ["coupling failed"], "hard_codes": ["COUPLING_FAIL"], "metrics": {}},
        ).run("Blocked banner dedup test")
        assert meta_blk["status"] == "blocked_calibration"
        blk_brief = (app_blk / "output" / "publication_brief.md").read_text(encoding="utf-8")
        assert blk_brief.startswith("# BLOCKED — DO NOT USE FOR POLICY DECISION")
        assert "# STATUS: BLOCKED" not in blk_brief


def test_plain_language_acronym_and_jargon_linter() -> None:
    """Verify bare H1/H2, raw internal harness tags, and unexpanded method acronyms are caught while clean briefs pass."""
    import ast

    # 0. Python 3.10 AST compatibility across modified v3 modules
    for rel in ("v3/prompts/templates.py", "v3/brief_format.py", "v3/brief_assessment.py"):
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel, feature_version=(3, 10))

    # 1. Jargon-heavy brief flags bare H1/H2, raw snake_case harness tags, and unexpanded WAPE/EVPI/ICER/QALYs
    jargon_brief = (
        "# Executive Policy Brief: Strategy A vs Baseline\n\n"
        "![Figure 1. Model Structure & Policy Levers](figures/fig1_schematic.png)\n\n"
        "Under H1, Strategy A dominates; under H2, Strategy B leads. "
        "This claim is flagged pivotal_blocker and study_fork_sensitive with EVPI_structure = $1.2M "
        "(holdout_looks = 1; evidence_limited; admit_scoped).\n\n"
        "Calibration WAPE was 14.2%, EVPI was $2.1M, and ICER (US$) was $3,000 per QALY gained "
        "across 4,200 QALYs averted.\n\n"
        "| Metric | Value |\n"
        "| --- | --- |\n"
        "| WAPE | 14.2% |\n\n"
        "## Implementation Roadmap & Monitoring\n\n"
        "Roll out in phases with quarterly checks.\n"
    )
    pl_bad = brief_format.lint_brief_plain_language(jargon_brief)
    assert pl_bad["ok"] is False
    assert pl_bad["opaque_model_codes"] == ["H1", "H2"]
    assert pl_bad["opaque_model_code_count"] == 2
    for tag in ("pivotal_blocker", "study_fork_sensitive", "EVPI_structure", "holdout_looks", "evidence_limited", "admit_scoped"):
        assert tag in pl_bad["internal_harness_tags"], pl_bad
    for acr in ("WAPE", "EVPI", "ICER", "QALY"):
        assert acr in pl_bad["unexpanded_method_acronyms"], pl_bad

    res_bad = brief_format.lint_executive_brief(jargon_brief)
    assert res_bad["ok"] is True  # surfaced as warnings without breaking strict error gate
    assert res_bad["metrics"]["checks"]["plain_language_and_acronyms"] is False
    for code in ("opaque_model_codes", "internal_harness_tags", "unexpanded_method_acronyms"):
        assert any(code in w for w in res_bad["warnings"]), (code, res_bad["warnings"])

    # 2. Fenced code blocks, image URLs, single QALY mention, and non-matching tokens (H1N1/H2O) do not false-positive
    edge_clean = (
        "# Executive Policy Brief: Clean Edge Cases\n\n"
        "![Figure 1. Model schematic](figures/fig1_H1_H2_fit.png)\n\n"
        "See reference archive https://example.org/H1/H2/pivotal_blocker and compound H2O. "
        "One mention of QALY stays below the threshold.\n\n"
        "```json\n{\"model\": \"H1\", \"alt\": \"H2\", \"status\": \"pivotal_blocker\", \"metric\": \"WAPE\"}\n```\n\n"
        "## Implementation Roadmap\n\nPhased delivery.\n"
    )
    pl_edge = brief_format.lint_brief_plain_language(edge_clean)
    assert pl_edge["ok"] is True, pl_edge

    # 3. Clean brief with plain-English model names, first-use expansions, and Key Terms table passes with 0 warnings
    clean_brief = (
        _clean_brief_sample()
        + "\n### How to Read This Brief & Key Terms\n\n"
        "We tested two competing biological structures — the slow-waning structure and the fast-waning structure — "
        "because historical surveillance alone cannot uniquely separate durability mechanisms.\n\n"
        "| Term / Abbreviation | Plain-English Meaning |\n"
        "| --- | --- |\n"
        "| **WAPE** | Weighted absolute percentage error (weighted forecast error) |\n"
        "| **EVPI** | Expected value of perfect information (value of knowing which structure is right) |\n"
        "| **QALY** | Quality-adjusted life-year combining survival and health quality |\n\n"
        "The slow-waning structure achieves WAPE of 12% and probabilistic sensitivity analysis (PSA) "
        "with effective sample size (ESS) above 500 shows structural EVPI of $0.8 million across 4,200 QALYs gained, "
        "with positive NMB (net monetary benefit) favoring Strategy A.\n\n"
        "- **CEAC**: Cost-effectiveness acceptability curve across willingness-to-pay thresholds.\n"
        "- **SMC** — Sequential Monte Carlo state-space likelihood estimation.\n"
    )
    pl_ok = brief_format.lint_brief_plain_language(clean_brief)
    assert pl_ok["ok"] is True, pl_ok
    assert pl_ok["has_key_terms_table"] is True
    for acr in ("ICER", "WAPE", "EVPI", "QALY", "PSA", "ESS", "NMB", "CEAC", "SMC"):
        assert acr in pl_ok["expanded_method_acronyms"], (acr, pl_ok)
    assert pl_ok["warnings"] == []
    res_ok = brief_format.lint_brief_and_report(clean_brief)
    assert res_ok["ok"] is True and res_ok["errors"] == [] and res_ok["warnings"] == [], res_ok
    assert res_ok["metrics"]["checks"]["plain_language_and_acronyms"] is True
