"""v4.7.0 tests: typed artifact writers, contract loader, Bucket C verifier pruning, RO frozen-draws cleanroom, Wave-2 speedups, and Tier-1 harness_autopsy."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import pytest

from v3 import __version__ as V3_VERSION
from v3._verifier.calibration import check_calibration_and_holdout
from v3._verifier.policy import check_invariants_and_policy, check_report_audit
from v3._verifier.repro import check_offline_reproduction, check_post_freeze_boltons
from v3.holdout_seal import HoldoutSealManager
from v3.lib.acquire import EvidenceStore
from v3.lib.artifacts import (
    SCHEMA_WRITER_TAG,
    CouplingProbeResult,
    write_calibration_bundle,
    write_holdout_eval,
    write_policy_bundle,
)
from v3.lib.calib import run_calibration_suite
from v3.lib.contracts import load_intervention_contract
from scripts import harness_autopsy


REPO_ROOT = Path(__file__).resolve().parents[1]


# ── Part A: Typed Artifact Writers & Contract Loader ─────────────────────────


def test_v470_typed_writers_and_canonical_convergence_immunity(tmp_path: Path) -> None:
    app = tmp_path / "app"
    out = app / "output"
    out.mkdir(parents=True)
    dc_p = app / "decision_contract.yaml"
    dc_p.write_text(
        "pivotal_targets:\n"
        "  - target_id: peak_incidence\n"
        "    observed_anchor: 150.0\n"
        "    acceptance_band: [120.0, 180.0]\n",
        encoding="utf-8",
    )
    # Write a draw file so write_calibration_bundle auto-populates posterior_draws_sha256
    (out / "posterior_draws.csv").write_text("draw,beta\n0,0.40\n1,0.42\n", encoding="utf-8")

    res = write_calibration_bundle(
        out,
        calibration={
            "params": {"beta": {"median": 0.41, "ci_low": 0.35, "ci_high": 0.47}},
            "sampler": {"method": "tempered_smc_amis"},
            # Plant historically false-positive nested metadata keys that used to trip recursive ESS/R-hat crawlers!
            "prototype_b": {"ess": 1.0, "rhat_max": 9.9},
            "importance_history": [{"step": 0, "ess": 5.0}],
            "identifiability": {"n_free_params": 1, "n_train_obs": 2, "parameters": {"beta": {"classification": "data_constrained"}}},
            "step_halving": {"passed": True, "max_rel_diff": 0.002},
            "burnin_equilibrium": {"passed": True, "burnin_stationarity_max_rel_drift": 0.001},
        },
        convergence={
            "full_train": {"ess": 380.0, "rhat_max": 1.02, "pareto_k": 0.35},
            "synthetic_recovery": {"ess": 95.0, "rhat_max": 1.03},
        },
        fit_rows=[
            {"split": "train", "metric": "cases", "stratum": "all", "period": 2019, "observed": 100.0, "modeled": 99.0, "ci_low": 90.0, "ci_high": 108.0},
            {"split": "train", "metric": "cases", "stratum": "all", "period": 2020, "observed": 120.0, "modeled": 121.0, "ci_low": 110.0, "ci_high": 132.0},
            {"split": "rolling_origin", "metric": "cases", "stratum": "all", "period": 2020, "observed": 120.0, "modeled": 118.0, "ci_low": 105.0, "ci_high": 135.0},
        ],
        pivotal_targets=[{"target_id": "peak_incidence", "modeled_point": 152.0, "passed": True}],
        decision_contract_path=dc_p,
    )
    assert Path(res["calibration_json"]).is_file()
    assert Path(res["pivotal_target_checks_json"]).is_file()
    assert "posterior_draws.csv" in res["posterior_draws_sha256"]

    piv_doc = json.loads((out / "pivotal_target_checks.json").read_text(encoding="utf-8"))
    assert piv_doc["targets"][0]["observed_anchor"] == 150.0
    assert piv_doc["schema_writer"] == SCHEMA_WRITER_TAG

    # Deep-mode verifier reads canonical convergence block (380 >= 300 hard floor!), ignoring prototype_b.ess=1.0!
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}
    check_calibration_and_holdout(app, hard, warn, metrics, stage="cal", sealed_preholdout=True, is_deep=True)
    assert hard == [], f"Unexpected hard failures: {hard}"
    assert metrics.get("canonical_convergence_block") is True
    assert metrics.get("posterior_ess") == pytest.approx(380.0)
    assert metrics.get("deep_ess_hard_floor") == 300.0
    assert metrics.get("deep_ess_target") == 500.0
    assert metrics.get("posterior_draws_sha256_verified") is True

    # write_holdout_eval rejects non-holdout split rows at write time!
    with pytest.raises(ValueError, match="non-holdout split"):
        write_holdout_eval(
            out,
            summary={"holdout_wape": 0.04},
            fit_rows=[{"split": "train", "metric": "cases", "stratum": "all", "period": 2019, "observed": 100, "modeled": 99}],
        )

    ho_res = write_holdout_eval(
        out,
        summary={"zero_refit": True, "holdout_wape": 0.03},
        fit_rows=[{"metric": "cases", "stratum": "all", "period": 2021, "observed": 150.0, "modeled": 148.0, "ci_low": 135.0, "ci_high": 160.0}],
    )
    assert ho_res["n_fit_rows"] == 1

    # write_policy_bundle validates scenarios CI ordering & writes canonical artifacts!
    with pytest.raises(ValueError, match="inverted CI"):
        write_policy_bundle(
            out,
            scenarios=[{"scenario": "s0", "metric": "cases", "value": 100.0, "ci_low": 120.0, "ci_high": 90.0}],
            answer={"scalar_outputs": {"cases": 100.0}},
        )

    pol_res = write_policy_bundle(
        out,
        scenarios=[
            {"scenario": "status_quo", "metric": "cases", "value": 200.0, "ci_low": 180.0, "ci_high": 220.0},
            {"scenario": "status_quo", "metric": "deaths", "value": 10.0, "ci_low": 8.0, "ci_high": 12.0},
            {"scenario": "interv_a", "metric": "cases", "value": 140.0, "ci_low": 125.0, "ci_high": 155.0},
            {"scenario": "interv_a", "metric": "deaths", "value": 7.0, "ci_low": 5.0, "ci_high": 9.0},
        ],
        answer={"scalar_outputs": {"cases_averted": 60.0}},
        sensitivity={"method": "paired_psa", "n_draws": 200},
        model_spec={"model_name": "SEIR"},
        claim_provenance=[{"claim_id": "C1", "source": "series.csv"}],
    )
    assert pol_res["n_scenarios"] == 4
    assert (out / "model_spec.yaml").is_file()
    assert "calibrated_parameters:" in (out / "model_spec.yaml").read_text(encoding="utf-8")

    # CouplingProbeResult round-trips cleanly
    probe = CouplingProbeResult(
        status_quo_train_modeled={"cases|all|2019": 99.0},
        status_quo_outcomes={"cases": 200.0},
        perturbed_outcomes={"cases": 140.0},
        perturbed_scenario_name="interv_a",
        zero_ve_invariance_ok=True,
        zero_ve_max_rel_diff=0.0,
    )
    pd_dict = probe.to_dict()
    assert pd_dict["schema_writer"] == SCHEMA_WRITER_TAG
    assert CouplingProbeResult.from_dict(pd_dict).perturbed_scenario_name == "interv_a"


def test_v470_load_intervention_contract(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    assert load_intervention_contract(app) is None
    (app / "intervention_contract.yaml").write_text(
        "study_phase: phase1_prospective\n"
        "interventions:\n"
        "  - id: lever_alpha\n"
        "    description: Expanded delivery\n"
        "    unit_cost_usd: 12.5\n"
        "    max_people_per_unit: 1.0\n"
        "    specificity: 0.92\n",
        encoding="utf-8",
    )
    ic = load_intervention_contract(app)
    assert ic is not None
    assert ic.study_phase == "phase1_prospective"
    assert ic.lever_ids() == ["lever_alpha"]
    assert ic.unit_cost("lever_alpha") == pytest.approx(12.5)
    assert ic.capacity_limit("lever_alpha") == pytest.approx(1.0)
    assert ic.specificity("lever_alpha") == pytest.approx(0.92)


# ── Part B: RO Frozen Stage-2a Staging + Post-Freeze Sampler Ban + Bucket C Pruning ──


def test_v470_cleanroom_mounts_frozen_stage2a_ro_and_skips_stage2a_regen(tmp_path: Path) -> None:
    app = tmp_path / "app"
    state = tmp_path / "state"
    (app / "data_collected").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    (app / "output").mkdir(parents=True)

    (app / "data_collected" / "series.csv").write_text("year,cases\n2019,100\n2020,120\n2021,150\n2022,180\n", encoding="utf-8")
    (app / "decision_contract.yaml").write_text(
        "holdout_seal:\n  rules:\n    - file: series.csv\n      column: year\n      op: '>='\n      value: 2021\n",
        encoding="utf-8",
    )
    (app / "model" / "engine.py").write_text("def simulate(beta):\n    return 200.0 * beta\n", encoding="utf-8")
    (app / "output" / "calibration.json").write_text(json.dumps({"params": {"beta": 0.5}}), encoding="utf-8")
    (app / "output" / "calibration_fit.csv").write_text("split,metric,stratum,period,observed,modeled\ntrain,cases,all,2019,100,98\n", encoding="utf-8")
    (app / "output" / "pivotal_target_checks.json").write_text(json.dumps({"targets": [{"target_id": "t1", "modeled_point": 100.0, "passed": True}]}), encoding="utf-8")
    (app / "output" / "posterior_draws.json").write_text(json.dumps({"draws": [0.45, 0.50, 0.55]}), encoding="utf-8")

    mgr = HoldoutSealManager(app, state)
    assert mgr.seal_from_contract()["seal_status"] == "sealed"
    mgr.unlock_for_holdout()

    # Stage-2b reproduce.py reads byte-frozen posterior_draws.json directly from DMB_FROZEN_STAGE2A_DIR
    # and does NOT need to regenerate already byte-frozen Stage-2a calibration_fit.csv or pivotal_target_checks.json!
    (app / "model" / "reproduce.py").write_text(
        "import json, os\nfrom pathlib import Path\nfrom engine import simulate\n"
        "fdir = Path(os.environ['DMB_FROZEN_STAGE2A_DIR'])\n"
        "draws = json.loads((fdir / 'posterior_draws.json').read_text())['draws']\n"
        "mean_val = sum(simulate(b) for b in draws) / len(draws)\n"
        "out = Path(os.environ['DMB_OUT_DIR'])\n"
        "(out / 'scenarios.csv').write_text(f'scenario,metric,value\\nstatus_quo,cases,{mean_val:.1f}\\ninterv_a,cases,{mean_val*0.8:.1f}\\n', encoding='utf-8')\n"
        "(out / 'holdout_fit.csv').write_text('split,metric,stratum,period,observed,modeled\\nholdout,cases,all,2021,150,148.0\\nholdout,cases,all,2022,180,175.0\\n', encoding='utf-8')\n"
        "(out / 'sensitivity.json').write_text(json.dumps({'method': 'deterministic', 'cases_lo': 80.0}), encoding='utf-8')\n"
        "(out / 'answer.json').write_text(json.dumps({'scalar_outputs': {'cases': mean_val}}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (app / "output" / "scenarios.csv").write_text("scenario,metric,value\nstatus_quo,cases,100.0\ninterv_a,cases,80.0\n", encoding="utf-8")
    (app / "output" / "holdout_fit.csv").write_text("split,metric,stratum,period,observed,modeled\nholdout,cases,all,2021,150,148.0\nholdout,cases,all,2022,180,175.0\n", encoding="utf-8")
    (app / "output" / "sensitivity.json").write_text(json.dumps({"method": "deterministic", "cases_lo": 80.0}), encoding="utf-8")
    (app / "output" / "answer.json").write_text(json.dumps({"scalar_outputs": {"cases": 100.0}}), encoding="utf-8")

    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}
    check_offline_reproduction(app, hard, warn, metrics, timeout_s=60)
    assert hard == [], f"Unexpected clean-room hard failures: {hard}"
    assert metrics.get("repro_frozen_stage2a_files", 0) >= 4
    assert metrics.get("repro_holdout_fit_rows") == "2/2"

    # Unfrozen Stage-2b driver importing calibration sampler triggers POST_FREEZE_BOLTON!
    (app / "model" / "sneaky_refit.py").write_text("from v3.lib.calib import tempered_smc_amis\n", encoding="utf-8")
    hb: list[str] = []
    wb: list[str] = []
    mb: dict[str, Any] = {}
    check_post_freeze_boltons(app, hb, wb, mb)
    assert any("POST_FREEZE_BOLTON" in h and "sampler" in h for h in hb)


def test_v470_bucket_c_prose_regex_and_collapsed_arm_pruned(tmp_path: Path) -> None:
    app = tmp_path / "app"
    (app / "output").mkdir(parents=True)
    # Negation sentence mentioning "untouched holdout" must NOT trigger false hard failure on report.md!
    (app / "output" / "report.md").write_text(
        "# Brief Report\nA future compliant test would require an untouched holdout.\n",
        encoding="utf-8",
    )
    (app / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"configured": True, "seal_status": "unlocked", "holdout_looks": 2, "frozen_integrity_ok": True, "strict_single_look": False}),
        encoding="utf-8",
    )
    hr: list[str] = []
    wr: list[str] = []
    mr: dict[str, Any] = {}
    check_report_audit(app, hr, wr, mr)
    assert hr == []

    # Identical arms in scenarios.csv emit warning (not hard failure) so stacked==H2 never false-fails!
    (app / "output" / "scenarios.csv").write_text(
        "scenario,metric,value\n"
        "stacked,cases,100\nstacked,deaths,10\nstacked,dalys,50\n"
        "h2_arm,cases,100\nh2_arm,deaths,10\nh2_arm,dalys,50\n",
        encoding="utf-8",
    )
    hi: list[str] = []
    wi: list[str] = []
    mi: dict[str, Any] = {}
    check_invariants_and_policy(app, hi, wi, mi)
    assert hi == []
    assert any("identical policy strategy arm" in w for w in wi)


# ── Part C: Wave-2 Speedups (run_calibration_suite + acquire_batch) ──────────


def test_v470_run_calibration_suite_caching_and_deferred_folds(tmp_path: Path) -> None:
    code_f = tmp_path / "engine.py"
    code_f.write_text("BETA = 0.5\n", encoding="utf-8")
    cache_d = tmp_path / "cal_cache"
    calls: list[tuple[str, str | None]] = []

    def fit_h1(fold_id: str | None) -> dict[str, Any]:
        calls.append(("H1", fold_id))
        return {"ess": 420.0, "fold": fold_id or "full"}

    def fit_h2(fold_id: str | None) -> dict[str, Any]:
        calls.append(("H2", fold_id))
        return {"ess": 350.0, "fold": fold_id or "full"}

    # 1) Deferred fold fast-fail: when pre_fold_gate returns False, rolling folds are skipped!
    res_fail = run_calibration_suite(
        {"H1": fit_h1, "H2": fit_h2},
        folds=("fold_1", "fold_2"),
        cache_dir=cache_d,
        code_files=[code_f],
        pre_fold_gate=lambda full: (False, "pivotal_miss"),
    )
    assert res_fail["folds_executed"] is False
    assert res_fail["pre_fold_gate_reason"] == "pivotal_miss"
    assert len(calls) == 2  # ONLY full_train ran!

    # 2) Passing gate reuses cached full_train fits (2 hits!) and runs ONLY the 4 rolling folds!
    res_ok = run_calibration_suite(
        {"H1": fit_h1, "H2": fit_h2},
        folds=("fold_1", "fold_2"),
        cache_dir=cache_d,
        code_files=[code_f],
        pre_fold_gate=lambda full: True,
        max_workers=2,
    )
    assert res_ok["folds_executed"] is True
    assert len(res_ok["cache_hits"]) == 2
    assert len(res_ok["cache_misses"]) == 4

    # 3) Editing prior_spec for H2 ONLY busts H2 while H1 stays 100% cached!
    res_h2_only = run_calibration_suite(
        {"H1": fit_h1, "H2": fit_h2},
        folds=("fold_1", "fold_2"),
        cache_dir=cache_d,
        code_files=[code_f],
        prior_specs={"H1": None, "H2": {"beta_lo": 0.2}},
        max_workers=2,
    )
    assert set(res_h2_only["cache_hits"]) == {"H1:full_train", "H1:fold_1", "H1:fold_2"}
    assert set(res_h2_only["cache_misses"]) == {"H2:full_train", "H2:fold_1", "H2:fold_2"}


def test_v470_evidence_store_acquire_batch(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "data_collected")
    results = store.acquire_batch(
        [
            {"name": "ok_task", "fn": lambda x: x * 2, "args": [21]},
            {"name": "bad_method", "method": "not_a_real_method"},
            {"name": "err_task", "fn": lambda: 1 / 0},
        ],
        max_workers=3,
    )
    assert [r["name"] for r in results] == ["ok_task", "bad_method", "err_task"]
    assert results[0] == {"name": "ok_task", "ok": True, "result": 42, "error": None}
    assert results[1]["ok"] is False and "Unsupported" in str(results[1]["error"])
    assert results[2]["ok"] is False and "ZeroDivisionError" in str(results[2]["error"])


# ── Part D: Tier-1 Read-Only Harness Autopsy ─────────────────────────────────


def test_v470_harness_autopsy_end_to_end(tmp_path: Path) -> None:
    run1 = tmp_path / "sweep_a" / "job_1" / "out"
    (run1 / "app" / "model").mkdir(parents=True)
    (run1 / "app" / "output").mkdir(parents=True)
    (run1 / "v3_logs").mkdir(parents=True)

    (run1 / "v3_logs" / "v3_run_meta.json").write_text(
        json.dumps({
            "launcher": "job_1",
            "status": "completed",
            "mode": "deep",
            "v3_version": "4.7.0",
            "builder": "claude",
            "stages": [
                {"stage": "stage2a_model_calibrate", "role": "builder", "session_id": "s2a", "claude_session_id": "u1", "cost_usd": 12.0, "cumulative_session": True, "seconds": 1200.0, "turns": 30},
                {"stage": "stage2a_cal_repair_1", "role": "builder", "session_id": "s2a", "claude_session_id": "u1", "cost_usd": 18.0, "cumulative_session": True, "seconds": 960.0, "turns": 15},
            ],
        }),
        encoding="utf-8",
    )
    (run1 / "v3_logs" / "decision_trace.jsonl").write_text(
        json.dumps({"gate": "stage2a_cal", "action": "rollback_stop", "reason": "no_improvement", "inputs": {"hard_codes": ["PIVOTAL_TARGET_MISS"]}}) + "\n",
        encoding="utf-8",
    )
    (run1 / "app" / "v3_verify_cal_report.json").write_text(json.dumps({"ok": False, "hard_codes": ["PIVOTAL_TARGET_MISS"]}), encoding="utf-8")
    (run1 / "app" / "output" / "holdout_seal_audit.json").write_text(json.dumps({"holdout_looks": 2, "frozen_integrity_ok": True}), encoding="utf-8")
    (run1 / "app" / "model" / "engine.py").write_text(
        "def rk4_step(y, dt):\n    return y\n\ndef negbin_loglik(obs, mu):\n    return 0.0\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "autopsy.json"
    out_md = tmp_path / "autopsy.md"
    rc = harness_autopsy.main([str(tmp_path / "sweep_a"), "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["n_runs"] == 1
    assert rep["summary"]["mean_total_usd"] == pytest.approx(18.0)
    assert rep["summary"]["false_holdout_looks_poison_runs"] == 1
    assert rep["summary"]["total_rollbacks"] == 1
    assert rep["failure_code_ledger"][0]["code"] == "PIVOTAL_TARGET_MISS"
    assert rep["failure_code_ledger"][0]["rollback_rate"] == 1.0
    skill_ids = {s["skill_id"] for s in rep["ast_skill_candidates"]}
    assert {"rk4_integrator", "negbin_likelihood"} <= skill_ids
    assert "# Modeling-Agentic Harness Autopsy Report" in out_md.read_text(encoding="utf-8")


def test_v470_version_sync_ast_and_zero_domain_literals() -> None:
    assert V3_VERSION == "4.7.0"
    assert "v4.7.0" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    plugin_doc = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_doc["version"] == "4.7.0"

    for sub in ("v3", "cloud", "scripts"):
        root = REPO_ROOT / sub
        if not root.is_dir():
            continue
        for pyf in sorted(root.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf), feature_version=(3, 10))

    forbidden = ("polio", "measles", "tuberculosis", "covid", "pakistan", "afghanistan", "england", "wales")
    for sub in ("v3", "cowork-plugin"):
        root = REPO_ROOT / sub
        for f in sorted(root.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix not in (".py", ".md", ".json", ".yaml", ".yml"):
                continue
            txt = f.read_text(encoding="utf-8", errors="replace").lower()
            for tok in forbidden:
                assert tok not in txt, f"Domain literal {tok!r} leaked into {f.relative_to(REPO_ROOT)}"
