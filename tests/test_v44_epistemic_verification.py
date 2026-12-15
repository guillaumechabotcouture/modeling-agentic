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


def test_pre_access_seal_manifest_preservation_downgrade_guard_and_tamper_looks(tmp_path: Path) -> None:
    """Multi-model review regressions: raw manifest preserved across Stage-1 sync, no literature_only downgrade, YAML dates, prediction tamper increments holdout_looks."""
    import datetime
    import hashlib
    from v3._verifier.common import _verify_manifest_files
    from v3.lib.acquire import EvidenceStore

    app_dir, state_dir = tmp_path / "app", tmp_path / "state"
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    _write_csv(local_dir / "surv.csv", ["date", "cases"], [["2021-01-01", 10], ["2022-06-01", 20], ["2023-06-01", 30]])
    (local_dir / "ho_only.csv").write_text("date,cases\n2023-01-01,99\n", encoding="utf-8")
    (local_dir / "holdout_seal.yaml").write_text("holdout_seal:\n  mode: tabular_filter\n", encoding="utf-8")

    # 1. holdout_seal.yaml must NOT be ingested as a scientific dataset
    ing = EvidenceStore(app_dir / "data_collected").ingest_local_data(local_dir)
    assert all("holdout_seal.yaml" not in it["filename"] for it in ing)

    # 2. Pre-access seal with unquoted YAML datetime.date cutoff + quarantined file
    seal_cfg = {
        "mode": "tabular_filter",
        "rules": [{"glob": "*surv.csv", "column": "date", "op": ">=", "value": datetime.date(2023, 1, 1)}],
        "withhold_files": ["*ho_only.csv"],
    }
    mgr = HoldoutSealManager(app_dir, state_dir)
    led1 = mgr.seal_from_contract(before_agent_access=True, seal_cfg_override=seal_cfg)
    assert led1["seal_status"] == "sealed" and led1["sealed_before_agent_access"] is True

    # 3. Stage 1 adds a new file and attempts to downgrade mode to literature_only -> host seal MUST hold
    EvidenceStore(app_dir / "data_collected").save_bytes("web_extra.csv", b"date,v\n2021-01-01,5\n", source="web", url="https://example.org/w", description="w")
    (app_dir / "decision_contract.yaml").write_text(
        yaml.safe_dump({"question": "T", "holdout_seal": {"mode": "literature_only"}}),
        encoding="utf-8",
    )
    # Dry-run seal check against pre-access vault succeeds (does NOT falsely report unsealed!)
    dr = mgr.dry_run_seal_check()
    assert dr["ok"] is True and dr["predicted_seal_status"] == "sealed", dr

    led2 = mgr.seal_from_contract(before_agent_access=False)
    assert led2["seal_status"] == "sealed" and led2["currently_sealed"] is True

    # 4. Unlock restores raw surv.csv + ho_only.csv + web_extra.csv with matching raw manifest SHA-256s!
    (app_dir / "model").mkdir(parents=True)
    (app_dir / "output").mkdir(parents=True)
    (app_dir / "model" / "engine.py").write_text("def sim(x): return x\n", encoding="utf-8")
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"posterior_ess": 1200, "rhat_max": 1.01}), encoding="utf-8")
    _write_csv(app_dir / "output" / "pre_unlock_holdout_predictions.csv", ["date", "pred"], [["2023-06-01", 28]])
    mgr.unlock_for_holdout()

    hard_m: list[str] = []
    _verify_manifest_files(app_dir, hard_m)
    assert hard_m == [], f"Manifest verification failed after pre-access unlock: {hard_m}"
    man_files = {it["filename"] for it in json.loads((app_dir / "data_collected" / "manifest.json").read_text())["files"]}
    assert "local_inputs/ho_only.csv" in man_files and "web_extra.csv" in man_files

    # 5. Editing frozen code WITHOUT touching pre_unlock_holdout_predictions.csv must NOT trigger prediction-tamper hard failure!
    eng_p = app_dir / "model" / "engine.py"
    os.chmod(eng_p, 0o644)
    eng_p.write_text("def sim(x): return x + 1\n", encoding="utf-8")
    mgr.record_post_unlock_evaluation(label="code_only_edit")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled"],
        [[2021, "national", "cases", "train", 10, 10], [2023, "national", "cases", "holdout", 30, 30]],
    )
    hard_c_only, warn_c_only, met_c_only = [], [], {}
    check_calibration_and_holdout(app_dir, hard_c_only, warn_c_only, met_c_only, stage="full")
    assert not any("predictions_unchanged=False" in h for h in hard_c_only), hard_c_only
    # Restore engine.py and verify legacy 4.4.0 ledger without freeze_digest_includes_preds stays compatible
    eng_p.write_text("def sim(x): return x\n", encoding="utf-8")
    legacy_led = mgr.load_ledger()
    legacy_led.pop("freeze_digest_includes_preds", None)
    _, _, legacy_dig, _ = mgr._compute_freeze_components(legacy_led)
    legacy_led["pre_holdout_freeze_digest"] = legacy_dig
    assert mgr.verify_frozen_integrity(legacy_led)["ok"] is True

    # 6. Tampering with pre_unlock_holdout_predictions.csv increments holdout_looks AND fails calibration verifier!
    pred_p = app_dir / "output" / "pre_unlock_holdout_predictions.csv"
    os.chmod(pred_p, 0o644)
    pred_p.write_text("date,pred\n2023-06-01,30\n", encoding="utf-8")
    led_tamper = mgr.record_post_unlock_evaluation(label="tamper_test")
    assert led_tamper["holdout_looks"] >= 3
    hard_v, warn_v, met_v = [], [], {}
    check_calibration_and_holdout(app_dir, hard_v, warn_v, met_v, stage="full")
    assert any("predictions_unchanged=False" in h for h in hard_v), hard_v

    # 7. Missing data_collected/ with pre-access seal config MUST persist pre_access_seal_cfg before Stage 1
    empty_app = tmp_path / "empty_pre_app"
    empty_app.mkdir()
    empty_mgr = HoldoutSealManager(empty_app, state_dir=tmp_path / "empty_pre_state")
    pre_def = empty_mgr.seal_from_contract(before_agent_access=True, seal_cfg_override={"mode": "tabular_filter", "rules": [{"glob": "*.csv", "column": "year", "op": ">=", "value": 2023}]})
    assert pre_def.get("pre_access_seal_cfg"), pre_def


def test_smc_tempering_corr_final_weights_and_scoring_rule_domain_safety() -> None:
    """Multi-model review regressions in v3/lib/calib.py."""
    from v3.lib.calib import run_smc_likelihood, scoring_rule_loglik

    # 1. proposal_fn + adaptive_temper_ess_frac must preserve exact log_corr (no dropped (1 - dg)*corr bias)
    init_fn = lambda n, rng: np.zeros((n, 1))
    step_fn = lambda x, t, rng: x
    prop_fn = lambda x, y, t, rng: (x + rng.normal(0.0, 1.0, size=x.shape), np.full(x.shape[0], 5.0))
    obs_ll = lambda x, y, t: -0.5 * ((float(y) - x[:, 0]) / 0.2) ** 2
    rej_fn = lambda x, y, t, g, rng: x

    r_no_t = run_smc_likelihood(init_fn, step_fn, obs_ll, [2.0], n_particles=32, seed=7, proposal_fn=prop_fn)
    r_with_t = run_smc_likelihood(
        init_fn, step_fn, obs_ll, [2.0], n_particles=32, seed=7,
        proposal_fn=prop_fn, adaptive_temper_ess_frac=0.90, rejuvenate_fn=rej_fn,
    )
    assert abs(r_with_t["loglik"] - r_no_t["loglik"]) < 0.75, (r_with_t["loglik"], r_no_t["loglik"])

    # 2. One dead -inf particle at t=T-1 must NOT zero out final_weights
    def obs_one_dead(x, y, t):
        out = np.zeros(x.shape[0])
        out[0] = -np.inf
        return out

    r_dead = run_smc_likelihood(init_fn, step_fn, obs_one_dead, [1.0], n_particles=8, seed=1, return_final_particles=True)
    assert not r_dead["collapsed"]
    assert abs(float(np.sum(r_dead["final_weights"])) - 1.0) < 1e-6 and r_dead["final_weights"][0] == 0.0

    # 3. adaptive_temper_ess_frac without rejuvenate_fn must fail fast
    with pytest.raises(ValueError, match="rejuvenate_fn"):
        run_smc_likelihood(init_fn, step_fn, obs_ll, [1.0], n_particles=16, adaptive_temper_ess_frac=0.2)

    # 4. scoring_rule_loglik rejects negative values under sqrt, avoids overflow-NaN=0 in energy, and combines temperature * n_effective_units
    r_neg = scoring_rule_loglik(np.array([[-100.0], [-100.0]]), np.array([0.0]), method="crps", transform="sqrt")
    assert r_neg["valid"] is False
    r_big = scoring_rule_loglik(np.array([[1e200], [2e200]]), np.array([0.0]), method="energy", transform="identity")
    assert r_big["valid"] is True and r_big["raw_score"] > 1e199
    r_comb = scoring_rule_loglik(np.array([[1.0, 2.0], [1.5, 2.5]]), np.array([1.2, 2.2]), temperature=2.0, n_effective_units=1.0)
    assert abs(r_comb["scale_weight"] - 1.0) < 1e-9


def test_ssrf_redirects_canonical_ipv6_and_secret_redaction_ordering() -> None:
    """Multi-model review regressions in SSRF guard and log secret scrubbing."""
    from v3.adapters._proc import redact_secrets
    from v3.lib.acquire_cache import _assert_safe_fetch_url, _request_with_safe_redirects

    for bad in (
        "http://[fd00:0ec2::254]/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://2852039166/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
    ):
        with pytest.raises(ValueError):
            _assert_safe_fetch_url(bad)

    # Redirect hop to IMDS must be blocked before fetching the redirect target
    class _FakeResp:
        def __init__(self, status_code: int, headers: dict[str, str], url: str) -> None:
            self.status_code, self.headers, self.url = status_code, headers, url

    calls: list[str] = []
    def _fake_req(method, url, **kwargs):
        calls.append(url)
        return _FakeResp(302, {"Location": "http://169.254.169.254/latest/meta-data/"}, url)

    with pytest.raises(ValueError, match="Blocked"):
        _request_with_safe_redirects(_fake_req, "GET", "https://example.org/redirect")
    assert calls == ["https://example.org/redirect"]

    # Blocked redirect in _http_request fails fast on attempt 1 (no retries, no Wayback)
    from unittest import mock
    from v3.lib import acquire as acq_mod
    from v3.lib.acquire_cache import SSRFBlockedError
    calls_fast: list[str] = []
    def _fake_http(method, url, **kwargs):
        calls_fast.append(url)
        return _FakeResp(302, {"Location": "http://169.254.169.254/latest/meta-data/"}, url)
    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_http), mock.patch("v3.lib.acquire.time.sleep"):
        with pytest.raises(SSRFBlockedError):
            acq_mod._http_request("GET", "https://example.org/redir2", retries=3, wayback_fallback=True, use_cache=False)
    assert calls_fast == ["https://example.org/redir2"]

    # Exact active env secret overlapping a token pattern must scrub the ENTIRE secret (no suffix leak)
    sec = "sk-ant-" + "api03-shortprefix_PLUS_EXTRA_TAIL_999"
    fake_g = "AIza" + "SyA" + "0" * 32
    fake_jwt = "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    cleaned = redact_secrets(f"hdr={sec} g={fake_g} auth=Bearer {fake_jwt}", env={"ANTHROPIC_AUTH_TOKEN": sec})
    assert "EXTRA_TAIL_999" not in cleaned and fake_g not in cleaned and fake_jwt not in cleaned


def test_honesty_regex_polarity_and_lab_wave2_parent_regressions(tmp_path: Path) -> None:
    """Multi-model review regressions in policy.py, brief_format.py, claim_review.py, and consortium.py."""
    from v3 import consortium

    # 1. Stage-5 honesty: bullet + affirmative lead with negative second sentence caught; prose without colon NOT false-rejected
    app = tmp_path / "h_app"
    (app / "output").mkdir(parents=True)
    (app / "output" / "claim_review.json").write_text(json.dumps({"all_policy_claims_withheld": True}), encoding="utf-8")
    (app / "output" / "publication_brief.md").write_text("# T\n\n- **Recommended strategy:** Adopt A. Do not fund B.\n", encoding="utf-8")
    assert any("POLICY_RECOMMENDATION_WITHHELD_BREACH" in s for s in check_publication_brief_honesty(app))

    (app / "output" / "publication_brief.md").write_text("# T\n\nRecommended strategy evaluation requires prospective data.\n", encoding="utf-8")
    assert check_publication_brief_honesty(app) == []
    for ok_line in (
        "Recommended strategy: Blocked — calibration failed.",
        "Recommended strategy: No strategy can be recommended until holdout passes.",
        "Recommended strategy: Option A vs. B comparison is withheld pending validation.",
    ):
        (app / "output" / "publication_brief.md").write_text(f"# T\n\n{ok_line}\n", encoding="utf-8")
        assert check_publication_brief_honesty(app) == [], ok_line

    # 2. brief_format prevents double [Refuted] prefixing and handles Directional / Conditional
    box = brief_format.format_confidence_box([
        {"statement": "[Refuted — High Confidence] H0 holds.", "tier": "high_confidence", "verdict_polarity": "refuted"},
        {"statement": "Dose-sparing matches full dose.", "tier": "directional_conditional", "verdict_polarity": "refuted"},
    ])
    assert box.count("[Refuted — High Confidence]") == 1
    assert "[Refuted — Directional / Conditional]" in box

    # 3. incremental_icer prioritized ahead of generic icer
    (app / "output" / "answer.json").write_text(
        json.dumps({"frontier": [
            {"strategy": "S0", "cost": 0, "effect": 0, "dominance_status": "frontier"},
            {"strategy": "S1", "cost": 100, "effect": 10, "dominance_status": "frontier", "icer": 10},
            {"strategy": "S2", "cost": 600, "effect": 15, "dominance_status": "frontier", "icer": 40, "incremental_icer": 100},
        ]}),
        encoding="utf-8",
    )
    h_c, w_c, m_c = [], [], {}
    check_cea_dominance_consistency(app, h_c, w_c, m_c)
    assert h_c == [] and w_c == []

    # 4. Lab Wave-2 parent lookup via parent_entries enforces baseline floor (cannot improve solely vs a regressed Wave-1 parent)
    base = [{"charter": "A", "evidence_available": True, "readiness_failures": ["f1"], "pre_holdout_metrics": {"rolling_wape": 0.90}}]
    w1_reg = [{"charter": "w1_p1", "probe_key": "w1_p1", "evidence_available": True, "readiness_failures": ["f1", "f2", "f3"], "pre_holdout_metrics": {"rolling_wape": 2.0}}]
    w2_still_bad = [{"charter": "w2_p1", "hypothesis": {"base_charter": "w1_p1"}, "evidence_available": True, "readiness_failures": ["f1", "f2"], "pre_holdout_metrics": {"rolling_wape": 1.0}}]
    imp_bad, _ = consortium._probe_improved_enough(base, w2_still_bad, parent_entries=w1_reg)
    assert imp_bad is False
    w1_good = [{"charter": "w1_p2", "probe_key": "w1_p2", "evidence_available": True, "readiness_failures": ["f1"], "pre_holdout_metrics": {"rolling_wape": 0.85}}]
    w2_good = [{"charter": "w2_p2", "hypothesis": {"base_charter": "w1_p2"}, "evidence_available": True, "readiness_failures": [], "pre_holdout_metrics": {"rolling_wape": 0.60}}]
    imp_ok, rsn_ok = consortium._probe_improved_enough(base, w2_good, parent_entries=w1_good)
    assert imp_ok is True and "resolved_readiness_failures:1->0" in rsn_ok, (imp_ok, rsn_ok)


def test_calibration_dashboard_generation_holdout_hiding_and_tensions(tmp_path: Path) -> None:
    """Verify domain-agnostic calibration_dashboard.html fails closed on holdout seal, blocks traversal/XSS, and stays leak-free."""
    import re
    from v3.calibration_dashboard import build_critic_diagnostic_digest, render_calibration_dashboard

    sentinel = "SENTINEL_SECRET_HOLDOUT_999888777"
    outside_csv = tmp_path / "outside_secret.csv"
    _write_csv(outside_csv, ["year", "secret"], [[2025, sentinel]])

    app = tmp_path / "dash_app"
    (app / "output").mkdir(parents=True)
    (app / "data_collected").mkdir(parents=True)
    (app / "data_collected" / "manifest.json").write_text(
        json.dumps({"files": [
            {"filename": "surveillance_subnational.csv", "source": "registry", "url": "https://data.example.org/surv.csv", "description": "province cases"},
            {"filename": "bad_link.txt", "source": "test", "url": "javascript:alert(1)", "description": "unsafe scheme"},
            {"filename": "../outside_secret.csv", "source": "traversal", "url": "https://data.example.org/t.csv", "description": "traversal"},
            {"filename": str(outside_csv), "source": "abs_traversal", "url": "https://data.example.org/a.csv", "description": "abs path"},
        ]}),
        encoding="utf-8",
    )
    _write_csv(
        app / "data_collected" / "surveillance_subnational.csv",
        ["year", "region", "cases"],
        [[2020, "region_a", 100], [2024, "region_a", sentinel]],
    )
    (app / "data_collected" / "data_forensics.md").write_text(f"Forensics note with {sentinel} <!-- <script>alert(1)</script>\n", encoding="utf-8")
    _write_csv(
        app / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [
            ["2020<img src=x onerror=alert(1)>", "region_a", "cases", "train", 100, 95, 80, 115],
            ["2021", "region_a", "cases", "pre_holdout", 120, 110, 95, 130],
            ["2023", "region_a", "cases", "holdout", 999888777, 210, 180, 240],
            ["2024", "region_a", "cases", "held_out", 999888777, 220, 190, 250],
            ["2024", "region_a", "cases", "test", 999888777, 220, 190, 250],
            ["2024", "region_a", "cases", "", 999888777, 220, 190, 250],
        ],
    )
    # Deliberately omit holdout_seal_audit.json while agent-written calibration.json claims unlocked + has NaN/null convergence/list per_fold!
    (app / "output" / "calibration.json").write_text(
        json.dumps({
            "ess": 850.0,
            "rhat_max": 1.01,
            "holdout_sealed": False,
            "holdout_looks": 1,
            "sampler": {"convergence": None, "likelihood": {"cases": "sqrt transform obs_sd=0.25. 10 cells."}},
            "rolling_origin": {"per_fold": [{"wape": 0.3}]},
            "fitted_parameters": {"H1<script>": {"p1": 1.0}},
            "convergence": {"H1": {"ess": 900.0, "rhat_max": 1.01, "ess_history": [100.0, 450.0, 900.0]}, "H2": {"ess": 850.0, "rhat_max": 1.01}},
            "ensemble_stacking": {"weights": {"H1": 0.65, "H2": 0.35}, "member_lpd": {"H1": -40.2, "H2": -42.1}, "stacked_lpd": -39.8, "effective_n_models": 1.83},
            "benchmark_replay": {"h1": [{"benchmark_id": "ext_serosurvey", "name": "External serosurvey", "role": "held_out", "target": 0.40, "engine": 0.72, "passed": False}]},
        }),
        encoding="utf-8",
    )

    # 1. Fail-closed with NO host holdout_seal_audit.json -> zero sentinel leakage across full HTML and critic digest!
    out_p = render_calibration_dashboard(app)
    assert out_p == app / "output" / "calibration_dashboard.html" and out_p.is_file()
    txt = out_p.read_text(encoding="utf-8")
    assert sentinel not in txt and "999888777" not in txt, "Sealed holdout sentinel leaked into HTML!"
    assert "onmousemove=" not in txt, "Unsafe inline onmousemove handler remained in HTML!"
    m = re.search(r"const DATA = (\{.*?\});\n", txt, re.S)
    assert m is not None
    payload = json.loads(m.group(1))
    run_data = payload["runs"][0]
    assert run_data["seal_status"] == "sealed" and run_data["holdout_looks"] == 0
    splits_seen = {r["split"] for r in run_data["fit_summary"]}
    assert "train" in splits_seen and "pre_holdout" in splits_seen
    assert not (splits_seen & {"holdout", "held_out", "test", "", "unspecified"})
    assert any(t["severity"] == "HIGH" and "External serosurvey" in t["item"] for t in run_data["tensions"])
    inv_files = {f["filename"]: f for f in run_data["data_inventory"]["files"]}
    assert inv_files["surveillance_subnational.csv"]["url"] == "https://data.example.org/surv.csv"
    assert inv_files["surveillance_subnational.csv"]["n_rows"] == 2
    assert inv_files["surveillance_subnational.csv"]["preview_rows"] == []
    assert inv_files["../outside_secret.csv"]["size_kb"] is None and inv_files[str(outside_csv)]["size_kb"] is None
    assert inv_files["bad_link.txt"]["url"] == ""
    assert run_data["data_inventory"]["forensics_md"] == ""

    digest = build_critic_diagnostic_digest(app)
    assert len(digest) < 4800 and "cross_stream_tensions_preview" in digest and "External serosurvey" in digest
    assert "raw_workspace_pointers" in digest and "NOT a complete view" in digest
    assert sentinel not in digest and "999888777" not in digest

    # 2. Host-authoritative sealed ledger overrides everything; falsy holdout_looks=0 preserved!
    render_calibration_dashboard(app, seal_ledger={"configured": True, "currently_sealed": True, "seal_status": "sealed", "holdout_looks": 0})
    txt_led = out_p.read_text(encoding="utf-8")
    assert sentinel not in txt_led and "999888777" not in txt_led

    # 3. Once host-authoritatively unlocked, holdout rows, CSV previews, and escaped forensics appear cleanly (and traversal stays blocked!)
    (app / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"currently_sealed": False, "seal_status": "unlocked", "holdout_looks": 1}),
        encoding="utf-8",
    )
    render_calibration_dashboard(app)
    txt2 = out_p.read_text(encoding="utf-8")
    assert "<!-- <script>" not in txt2, "Unescaped script/comment sequence leaked into JSON script block!"
    payload2 = json.loads(re.search(r"const DATA = (\{.*?\});\n", txt2, re.S).group(1))
    assert any(r["split"] == "holdout" for r in payload2["runs"][0]["fit_summary"])
    inv2 = {f["filename"]: f for f in payload2["runs"][0]["data_inventory"]["files"]}
    assert len(inv2["surveillance_subnational.csv"]["preview_rows"]) == 2
    assert inv2["../outside_secret.csv"]["preview_rows"] == [] and inv2[str(outside_csv)]["preview_rows"] == []
    assert sentinel in payload2["runs"][0]["data_inventory"]["forensics_md"]


