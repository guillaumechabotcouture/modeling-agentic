"""Unit tests for trimmed v4.4 epistemic, holdout-sealing, and advisory verifier upgrades."""
from __future__ import annotations

import ast
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from v3 import brief_format, claim_review
from v3._verifier.calibration import check_calibration_and_holdout
from v3._verifier.policy import check_cea_dominance_consistency, check_publication_brief_honesty
from v3.holdout_seal import HoldoutSealManager
from v3.lib.cea import budget_cap_affordability_grid, budget_feasible_strategies
from v3.orchestrator import V3Config, V3Orchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_pre_access_seal_frozen_predictions_and_clean_holdout_looks(tmp_path: Path) -> None:
    """Host pre-access seal sets sealed_before_agent_access=True, locks predictions, and preserves holdout_looks=1."""
    app_dir = tmp_path / "app"
    state_dir = tmp_path / "state"
    (app_dir / "data_collected").mkdir(parents=True)
    (app_dir / "model").mkdir(parents=True)
    (app_dir / "output").mkdir(parents=True)

    _write_csv(
        app_dir / "data_collected" / "surveillance.csv",
        ["year", "notifications"],
        [[2018, 100], [2019, 105], [2020, 88], [2021, 92], [2022, 112], [2023, 118], [2024, 124]],
    )
    seal_cfg = {
        "mode": "tabular_filter",
        "rules": [{"glob": "surveillance.csv", "column": "year", "op": ">=", "value": 2022}],
    }
    mgr = HoldoutSealManager(app_dir, state_dir)

    # 1. Host seals BEFORE Stage 1 ever starts
    led_pre = mgr.seal_from_contract(before_agent_access=True, seal_cfg_override=seal_cfg)
    assert led_pre["seal_status"] == "sealed"
    assert led_pre["sealed_before_agent_access"] is True
    assert led_pre["n_rows_stripped"] == 3
    rows_visible_s1 = list(csv.DictReader((app_dir / "data_collected" / "surveillance.csv").open()))
    assert [int(r["year"]) for r in rows_visible_s1] == [2018, 2019, 2020, 2021]

    # 2. Stage 1 aligns decision_contract.yaml; re-sealing preserves sealed_before_agent_access=True
    (app_dir / "decision_contract.yaml").write_text(
        yaml.safe_dump({"question": "Test", "holdout_seal": seal_cfg}),
        encoding="utf-8",
    )
    led_post_s1 = mgr.seal_from_contract(before_agent_access=False)
    assert led_post_s1["seal_status"] == "sealed"
    assert led_post_s1["sealed_before_agent_access"] is True

    # 3. Stage 2a emits frozen engine, calibration.json, and optional pre_unlock_holdout_predictions.csv
    (app_dir / "model" / "engine.py").write_text("def simulate(x): return x\n", encoding="utf-8")
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"posterior_ess": 1200, "rhat_max": 1.01}), encoding="utf-8")
    _write_csv(app_dir / "output" / "calibration_fit.csv", ["period", "stratum", "metric", "split", "observed", "modeled"], [[2019, "national", "notif", "train", 105, 104]])
    _write_csv(app_dir / "output" / "pre_unlock_holdout_predictions.csv", ["year", "pred"], [[2022, 110], [2023, 114], [2024, 119]])

    led_un = mgr.unlock_for_holdout()
    assert led_un["holdout_looks"] == 1
    assert "pre_unlock_holdout_predictions.csv" in led_un["pre_unlock_predictions_sha256"]

    # 4. Stage 4b/5 writes governance/provenance files -> holdout_looks stays 1
    (app_dir / "output" / "claim_provenance.json").write_text(json.dumps({"claims": {}}), encoding="utf-8")
    (app_dir / "output" / "governance_appendix.md").write_text("# Gov\n", encoding="utf-8")
    (app_dir / "output" / "publication_brief.md").write_text("# Brief\n", encoding="utf-8")
    led_eval = mgr.record_post_unlock_evaluation(label="stage5_verify")
    assert led_eval["holdout_looks"] == 1
    integ = mgr.verify_frozen_integrity(led_eval)
    assert integ["ok"] is True
    assert integ["frozen_prediction_path_verified"] is True

    audit = json.loads((app_dir / "output" / "holdout_seal_audit.json").read_text(encoding="utf-8"))
    assert audit["sealed_before_agent_access"] is True
    assert audit["holdout_looks"] == 1
    assert audit["frozen_prediction_path_verified"] is True

    # 5. Tampering with pre_unlock_holdout_predictions.csv is caught
    pred_p = app_dir / "output" / "pre_unlock_holdout_predictions.csv"
    os.chmod(pred_p, 0o644)
    pred_p.write_text("year,pred\n2022,112\n", encoding="utf-8")
    integ_tampered = mgr.verify_frozen_integrity()
    assert integ_tampered["ok"] is False
    assert integ_tampered["changed_scope"] == "pre_unlock_predictions"
    assert integ_tampered["frozen_prediction_path_verified"] is False


def test_orchestrator_loads_pre_access_seal_cfg_and_rejects_symlink(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    local_dir = tmp_path / "local_data"
    local_dir.mkdir()
    seal_yaml = local_dir / "holdout_seal.yaml"
    seal_yaml.write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "*.csv", "column": "year", "op": ">=", "value": 2023}]}}),
        encoding="utf-8",
    )
    orch_auto = V3Orchestrator(V3Config(app_dir=app_dir, log_dir=tmp_path / "logs", state_dir=tmp_path / "state"))
    cfg = orch_auto._load_pre_access_seal_cfg(validated_local=local_dir)
    assert cfg is not None and cfg["mode"] == "tabular_filter"

    sym = tmp_path / "sym_seal.yaml"
    sym.symlink_to(seal_yaml)
    orch_sym = V3Orchestrator(V3Config(app_dir=app_dir, log_dir=tmp_path / "logs2", state_dir=tmp_path / "state2", pre_access_holdout_seal=sym))
    with pytest.raises(ValueError, match="symlink"):
        orch_sym._load_pre_access_seal_cfg()


def test_claim_review_polarity_policy_withholding_and_brief_honesty(tmp_path: Path) -> None:
    """Explicit verdict_polarity (never prose-guessed), all_policy_claims_withheld on claim_review.json, and Stage-5 honesty gate."""
    claims = {
        "c_emp": "Historical registry coverage rose from 40% to 75%.",
        "c_ref": "Intervention A did not beat B, so B dominates at all thresholds.",
        "c_pol": "Scale up intervention B nationally.",
    }
    claim_meta = {
        "c_emp": {"statement": claims["c_emp"], "claim_type": "empirical_forensic", "has_empirical_origin": True, "data_files": ["reg.csv"], "bib_refs": [], "assumptions": []},
        "c_ref": {"statement": claims["c_ref"], "claim_type": "empirical_forensic", "has_empirical_origin": True, "data_files": ["trial.csv"], "bib_refs": [], "assumptions": []},
        "c_pol": {"statement": claims["c_pol"], "claim_type": "directional_policy", "has_empirical_origin": False, "data_files": [], "bib_refs": [], "assumptions": []},
    }
    findings = [
        {
            "review_id": "mech:M-01",
            "review_source": "mech",
            "severity": "HIGH",
            "claim": "Uncalibrated forward transmission dynamics.",
            "affected_claims": ["c_pol"],
            "scope_known": True,
            "decision_impact": "pivotal_direction",
            "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data",
        }
    ]
    rev = claim_review.assess_claims(claims, findings, {"verdict": "REVISE"}, claim_meta=claim_meta)
    assert rev["all_policy_claims_withheld"] is True
    assert rev["policy_tier_counts"]["exploratory_withheld"] == 1

    # Enrich polarities strictly from explicit declarations (never regex-guessing prose!)
    prov = {
        "claims": {
            "c_emp": {"verdict_polarity": "refuted"},
            "c_ref": {"realized_result": "Intervention A did not beat B, so B dominates."},
            "c_pol": {"verdict_polarity": "supported"},
        }
    }
    pols = claim_review.enrich_claim_polarities(rev, provenance_doc=prov)
    assert pols["c_emp"] == "refuted"
    # c_ref had NO explicit polarity -> must NOT be regex-guessed as refuted from prose!
    assert "c_ref" not in pols
    # c_pol is exploratory_withheld -> explicit "supported" downgraded to "not_evaluated" (since study_blocked)
    assert pols["c_pol"] == "not_evaluated"

    # format_confidence_box tags high-confidence refuted claims and withholds recommended strategy
    box = brief_format.format_confidence_box(
        [
            {"statement": "Dose-sparing arm matches full-dose.", "tier": "high_confidence", "verdict_polarity": "refuted", "claim_type": "empirical_forensic"},
            {"statement": "Adopt intervention B.", "tier": "exploratory_withheld", "claim_type": "directional_policy"},
        ],
        recommended_strategy="Adopt intervention B",
    )
    assert "[Refuted — High Confidence]" in box
    assert "Withheld pending calibration / verification" in box

    # Stage-5 honesty check catches positive recommendation when all policy claims are withheld
    app_dir = tmp_path / "brief_app"
    (app_dir / "output").mkdir(parents=True)
    (app_dir / "output" / "claim_review.json").write_text(json.dumps(rev), encoding="utf-8")
    (app_dir / "output" / "publication_brief.md").write_text("# Study\n\n**Recommended strategy:** Scale up intervention B nationally.\n", encoding="utf-8")
    issues = check_publication_brief_honesty(app_dir)
    assert any("POLICY_RECOMMENDATION_WITHHELD_BREACH" in s for s in issues)

    # Explicit withholding AND cautious "Do not adopt" phrasing are both accepted cleanly
    for ok_rec in (
        "**Recommended strategy:** Withheld pending calibration (exploratory only).",
        "**Recommended strategy:** Do not adopt intervention B until prospective calibration passes.",
    ):
        (app_dir / "output" / "publication_brief.md").write_text(f"# Study\n\n{ok_rec}\n", encoding="utf-8")
        assert check_publication_brief_honesty(app_dir) == []


def test_holdout_baselines_warn_only_and_no_auto_disruption_guess(tmp_path: Path) -> None:
    """Naturally declining series never invents a fake disruption; declared disruption adds pre-disruption baseline (warn-only)."""
    app_dir = tmp_path / "ho_app"
    (app_dir / "output").mkdir(parents=True)

    # Declining series with a >15% drop in the final training year (natural epidemic decline, NO disruption declared)
    fit_rows = [
        [2017, "national", "cases", "train", 1000, 990],
        [2018, "national", "cases", "train", 900, 905],
        [2019, "national", "cases", "train", 800, 810],
        [2020, "national", "cases", "train", 650, 660],
        [2021, "national", "cases", "holdout", 600, 595],
        [2022, "national", "cases", "holdout", 550, 560],
    ]
    _write_csv(app_dir / "output" / "calibration_fit.csv", ["period", "stratum", "metric", "split", "observed", "modeled"], fit_rows)
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"posterior_ess": 1200, "rhat_max": 1.01}), encoding="utf-8")

    hard, warn, metrics = [], [], {}
    check_calibration_and_holdout(app_dir, hard, warn, metrics, stage="full")
    hb = metrics["holdout_baseline_benchmarks"]
    assert hb["disruption_declared"] is False
    assert "flat_pre_disruption_wape" not in hb
    assert hb["beats_flat_last_train"] is True

    # Now declare an explicit disruption year (2020) and give a poor holdout forecast -> warn-only (zero new hard failures)
    bad_rows = [
        [2018, "national", "cases", "train", 1000, 1000],
        [2019, "national", "cases", "train", 1020, 1010],
        [2020, "national", "cases", "train", 700, 710],
        [2021, "national", "cases", "holdout", 1010, 820],
        [2022, "national", "cases", "holdout", 1030, 830],
    ]
    _write_csv(app_dir / "output" / "calibration_fit.csv", ["period", "stratum", "metric", "split", "observed", "modeled"], bad_rows)
    (app_dir / "output" / "calibration.json").write_text(
        json.dumps({"posterior_ess": 1200, "rhat_max": 1.01, "disruption_years": [2020], "holdout_test2_conditional": {"wape": 0.08}}),
        encoding="utf-8",
    )
    hard2, warn2, metrics2 = [], [], {}
    check_calibration_and_holdout(app_dir, hard2, warn2, metrics2, stage="full")
    hb2 = metrics2["holdout_baseline_benchmarks"]
    assert hb2["disruption_declared"] is True
    assert hb2["pre_disruption_anchor_periods"] == [2019.0]
    assert hb2["beats_flat_pre_disruption"] is False
    assert metrics2["holdout_test2_conditional_present"] is True
    assert any("HOLDOUT_BEATEN_BY_PRE_DISRUPTION_BASELINE" in w for w in warn2)
    assert not any("HOLDOUT_" in h for h in hard2)


def test_cea_near_cliff_and_advisory_incremental_icer_warning(tmp_path: Path) -> None:
    """cea.py exposes near_cliff; check_cea_dominance_consistency warns (not hard-fails) on average-bundle ICER masking."""
    rng = np.random.default_rng(42)
    # 100 draws: arm 1 exceeds cap on 6/100 draws -> p=0.94 (within +/-2% of 0.95 cutoff -> near_cliff=True)
    c_draws = np.zeros((100, 2, 2))
    c_draws[:, 0, :] = 50.0
    c_draws[:, 1, :] = 80.0
    c_draws[:6, 1, 0] = 110.0
    e_draws = np.tile(np.array([10.0, 25.0]), (100, 1))
    nmb_draws = 500.0 * e_draws - np.sum(c_draws, axis=2)
    res = budget_feasible_strategies(["S0", "S1"], c_draws, nmb_draws, annual_caps=[100.0], prob_threshold=0.95)
    by_s = res[0]["per_strategy"]
    assert by_s["S1"]["near_cliff"] is True
    assert by_s["S0"]["near_cliff"] is False

    grid = budget_cap_affordability_grid(c_draws, e_draws, budget_caps=[100.0], wtp=500.0, assurance=0.95, names=["S0", "S1"])
    assert grid["caps"][0]["per_arm"]["S1"]["near_cliff"] is True

    # Frontier incremental ICER masking -> advisory warning only (never hard-fails)
    app_dir = tmp_path / "cea_app"
    (app_dir / "output").mkdir(parents=True)
    # S0=(0,0), S1=(100,10) [ICER=10], S2=(600,15) [true inc ICER vs S1 = 500/5 = 100, avg vs S0 = 600/15 = 40]
    (app_dir / "output" / "answer.json").write_text(
        json.dumps({
            "frontier": [
                {"strategy": "S0", "cost": 0, "effect": 0, "dominance_status": "frontier"},
                {"strategy": "S1", "cost": 100, "effect": 10, "dominance_status": "frontier", "icer": 10},
                {"strategy": "S2", "cost": 600, "effect": 15, "dominance_status": "frontier", "icer": 40},
            ]
        }),
        encoding="utf-8",
    )
    hard, warn, metrics = [], [], {}
    check_cea_dominance_consistency(app_dir, hard, warn, metrics)
    assert hard == []
    assert any("FRONTIER_AVERAGE_ICER_MASKING" in w for w in warn)

    # When comparator explicitly names baseline, no warning is emitted
    (app_dir / "output" / "answer.json").write_text(
        json.dumps({
            "frontier": [
                {"strategy": "S0", "cost": 0, "effect": 0, "dominance_status": "frontier"},
                {"strategy": "S1", "cost": 100, "effect": 10, "dominance_status": "frontier", "icer": 10},
                {"strategy": "S2", "cost": 600, "effect": 15, "dominance_status": "frontier", "icer": 40, "comparator": "S0"},
            ]
        }),
        encoding="utf-8",
    )
    hard2, warn2, metrics2 = [], [], {}
    check_cea_dominance_consistency(app_dir, hard2, warn2, metrics2)
    assert hard2 == [] and warn2 == []


def test_v44_touched_files_python310_ast_and_zero_domain_literals() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|polio|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|tpt_courses|smear_pos|nigeria|ethiopia|pakistan|afghanistan|brazil|colombia)\b",
        re.I,
    )
    checked = (
        "v3/holdout_seal.py",
        "v3/claim_review.py",
        "v3/brief_format.py",
        "v3/orchestrator.py",
        "v3/cli.py",
        "v3/lib/cea.py",
        "v3/lib/acquire.py",
        "v3/lib/acquire_cache.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/common.py",
        "v3/_verifier/policy.py",
        "v3/prompts/templates.py",
        "cloud/dmb_vm_entrypoint.py",
    )
    for rel in checked:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))
        m = forbidden.search(src)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"
