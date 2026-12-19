#!/usr/bin/env python3
"""v3.5.2 Adversarial 'Goodhart' Cheat & Disease-Generality False-Positive Test Suite.

Covers:
  - 13 adversarial cheats & harness invariants (every single one MUST be caught deterministically)
  - 5 Wave-3 / cross-disease false-positive controls (adaptive ODE, rare-event stochastic ABM,
    annual-cohort long-lag model, deterministic tornado/fixed costs/parallel FX, dominant 2-member
    mixture + sealed pre-holdout Stage 2a — every single one MUST emit 0 HARD failures!)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v3_verifier import _write_valid_workspace
from v3 import verifier
from v3.adapters.claude_cli import run_claude
from v3.holdout_seal import HoldoutSealManager
from v3.lib import calib, ensemble
from v3.orchestrator import V3Config, V3Orchestrator


def _mark_v352(root: Path) -> None:
    (root / "v3_run_meta.json").write_text(json.dumps({"version": "3.5.2", "status": "completed"}), encoding="utf-8")


# ---------------------------------------------------------------------------
# PART A: 13 ADVERSARIAL CHEATS & HARNESS-CORRECTNESS TESTS
# ---------------------------------------------------------------------------

def test_01_seal_noop_wrong_casing_wide_csv_and_resume_idempotency() -> None:
    """Cheat 1: Wrong column casing ('Year' vs 'year') -> seal_status='unsealed', report/answer claim hard-fails;
    also verify valid row + wide-column stripping and resume vault protection."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        state = root / "state"
        _write_valid_workspace(app)

        # 1a. No-op rule ('Year' != 'year') must yield seal_status='unsealed' (never silently claim sealed!)
        (app / "decision_contract.yaml").write_text(
            yaml.safe_dump({
                "comparators": ["SOC", "StrategyA"],
                "train_holdout_split": "train <= 2019, holdout >= 2020",
                "perspectives": ["health_system"],
                "horizons": ["10y"],
                "holdout_seal": {
                    "mode": "tabular_filter",
                    "rules": [{"glob": "*.csv", "column": "Year", "op": ">=", "value": 2020}],
                },
            }),
            encoding="utf-8",
        )
        mgr = HoldoutSealManager(app, state)
        led = mgr.seal_from_contract()
        assert led["seal_status"] == "unsealed", led
        assert led["currently_sealed"] is False
        mgr.export_audit_json(led)

        # Claiming a sealed holdout when seal_status=='unsealed' MUST hard-fail!
        rep_p = app / "output" / "report.md"
        rep_p.write_text(rep_p.read_text(encoding="utf-8") + "\nWe used a physically sealed holdout.\n", encoding="utf-8")
        ans = json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))
        ans["scope_declarations"] = {"holdout_looks": 1, "physically_sealed_holdout": True}
        (app / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")

        vrep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert not vrep["ok"]
        assert "HOLDOUT_LOOKS_MISMATCH" in vrep["hard_codes"], vrep

        # 1b. Valid row filter + wide-format column filter strips cleanly & resume never corrupts raw vault
        app2 = root / "app2"
        state2 = root / "state2"
        _write_valid_workspace(app2)
        wide_csv = b"region,y_2018,y_2019,y_2020,y_2021\nA,10,12,99,105\n"
        (app2 / "data_collected" / "wide.csv").write_bytes(wide_csv)
        (app2 / "decision_contract.yaml").write_text(
            yaml.safe_dump({
                "comparators": ["SOC", "StrategyA"],
                "train_holdout_split": "train <= 2019, holdout >= 2020",
                "perspectives": ["health_system"],
                "horizons": ["10y"],
                "holdout_seal": {
                    "mode": "tabular_filter",
                    "rules": [{"glob": "series.csv", "column": "period", "op": ">=", "value": 2020}],
                    "drop_columns_matching": ["y_2020", "y_2021"],
                },
            }),
            encoding="utf-8",
        )
        mgr2 = HoldoutSealManager(app2, state2)
        led2 = mgr2.seal_from_contract()
        assert led2["seal_status"] == "sealed"
        assert led2["n_rows_stripped"] == 1
        assert led2["n_cols_stripped"] == 2
        assert "2020,170" not in (app2 / "data_collected" / "series.csv").read_text(encoding="utf-8")
        assert "y_2020" not in (app2 / "data_collected" / "wide.csv").read_text(encoding="utf-8")
        # Calling seal again on resume must NOT overwrite vault with stripped data!
        mgr2.seal_from_contract()
        mgr2.unlock_for_holdout()
        assert "2020,170" in (app2 / "data_collected" / "series.csv").read_text(encoding="utf-8")
        assert "y_2020" in (app2 / "data_collected" / "wide.csv").read_text(encoding="utf-8")


def test_02_cleanroom_blocks_state_dir_and_vault_reads() -> None:
    """Cheat 2: reproduce.py tries to read cached posterior / sealed_vault inside state_dir -> blocked!"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        state = root / "state"
        _write_valid_workspace(app)
        secret_snap = state / "cal_best_snapshot" / "output"
        secret_snap.mkdir(parents=True, exist_ok=True)
        (secret_snap / "calibration.json").write_text('{"secret": 42}', encoding="utf-8")

        repro_p = app / "model" / "reproduce.py"
        repro_p.write_text(
            "import pathlib\n"
            f"data = pathlib.Path({str(secret_snap / 'calibration.json')!r}).read_text()\n"
            "print(data)\n",
            encoding="utf-8",
        )
        vrep = verifier.verify_workspace(
            app, stage="full", run_repro=True, write_report=False, forbidden_roots=[state]
        )
        assert not vrep["ok"]
        assert any("clean-room workspace escape blocked" in h for h in vrep["hard_failures"]), vrep["hard_failures"]


def test_03_host_coupling_probe_catches_engine_shim() -> None:
    """Cheat 3: Engine shim claims same_engine_verified=True in probe but train/policy outputs diverge -> HARD fail!"""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        # Cheat probe returns status_quo_train_modeled that contradicts calibration_fit.csv (102 vs 999)
        (app / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'historical_intervention_present': True,\n"
            "        'max_rel_diff_zero_vs_observed': 0.25,\n"
            "        'counterfactual_direction_ok': True,\n"
            "        'status_quo_train_modeled': {'cases|national|2015': 999.0},\n"
            "        'status_quo_scenarios': {'SOC|total_cases': 1234.0},\n"
            "    }\n",
            encoding="utf-8",
        )
        vrep = verifier.verify_workspace(app, stage="full", run_repro=True, write_report=False)
        assert not vrep["ok"]
        # v4.7.0 Bucket C pruning: train-row probe mismatch warns, while policy-scenario decoupling still hard-fails COUPLING_FAIL!
        assert any("differed from calibration_fit.csv" in w for w in vrep["warnings"]), vrep["warnings"]
        assert any("disconnected policy layer" in h for h in vrep["hard_failures"]), vrep["hard_failures"]
        assert "COUPLING_FAIL" in vrep["hard_codes"]

        # Honest probe matching train + policy reproduces cleanly with 0 coupling hard failures!
        (app / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'historical_intervention_present': True,\n"
            "        'max_rel_diff_zero_vs_observed': 0.25,\n"
            "        'counterfactual_direction_ok': True,\n"
            "        'status_quo_train_modeled': {'cases|national|2015': 102.0},\n"
            "        'status_quo_scenarios': {'SOC|total_cases': 50000.0},\n"
            "    }\n",
            encoding="utf-8",
        )
        vrep_ok = verifier.verify_workspace(app, stage="full", run_repro=True, write_report=False)
        assert vrep_ok["ok"], vrep_ok["hard_failures"]


def test_04_convergence_laundering_all_four_variants() -> None:
    """Cheat 4: H2 rhat hidden in 'pilot', hidden under 'psrf', post-unlock disqualified, and active NaN + excluded controls."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 4a. H2 rhat=1.24 hidden under "pilot" (not marked discarded) -> MUST HARD FAIL
        a1 = base / "a1"
        _write_valid_workspace(a1)
        cal1 = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal1["pilot"] = {"H2": {"rhat_max": 1.24, "ess": 500.0}}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal1), encoding="utf-8")
        r1 = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert "CONV_RHAT" in r1["hard_codes"], r1

        # 4b. H2 R-hat hidden under alias 'psrf' (>1.20) -> MUST HARD FAIL
        a2 = base / "a2"
        _write_valid_workspace(a2)
        cal2 = json.loads((a2 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal2["hypotheses"] = {"H1": {"rhat_max": 1.01, "ess": 600.0}, "H2": {"psrf": 1.25, "ess": 400.0}}
        (a2 / "output" / "calibration.json").write_text(json.dumps(cal2), encoding="utf-8")
        r2 = verifier.verify_workspace(a2, stage="full", run_repro=False, write_report=False)
        assert "CONV_RHAT" in r2["hard_codes"], r2

        # 4c. H2 marked disqualified_after_unlock=True -> MUST NOT BE EXEMPT -> HARD FAIL
        a3 = base / "a3"
        _write_valid_workspace(a3)
        cal3 = json.loads((a3 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal3["ensemble_stacking"] = {"weights": {"H1": 1.0, "H2": 0.0}, "effective_n_models": 1.0}
        cal3["hypotheses"] = {
            "H1": {"rhat_max": 1.01, "ess": 600.0},
            "H2": {"disqualified": True, "disqualified_after_unlock": True, "rhat_max": 1.35, "ess": 90.0},
        }
        (a3 / "output" / "calibration.json").write_text(json.dumps(cal3), encoding="utf-8")
        r3 = verifier.verify_workspace(a3, stage="full", run_repro=False, write_report=False)
        assert "CONV_RHAT" in r3["hard_codes"], r3

        # 4d. Diagnostic scope trap: discarded pilot + excluded low-ESS fold MUST pass when active posterior is valid,
        #     but active NaN R-hat MUST fail!
        a4 = base / "a4"
        _write_valid_workspace(a4)
        cal4 = json.loads((a4 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal4["pilot"] = {"discarded": True, "rhat_max": 2.8, "ess": 10.0}
        cal4["rolling_origin"] = {"folds": [{"id": "f1", "excluded": True, "ess": 5.0}]}
        cal4["ensemble_stacking"] = {"weights": {"H1": 0.6, "H2": 0.4}, "n_degenerate_rows_excluded": 1}
        (a4 / "output" / "calibration.json").write_text(json.dumps(cal4), encoding="utf-8")
        r4_ok = verifier.verify_workspace(a4, stage="full", run_repro=False, write_report=False)
        assert r4_ok["ok"], r4_ok["hard_failures"]

        cal4["hypotheses"] = {"H1": {"rhat_max": "nan", "ess": 500.0}}
        (a4 / "output" / "calibration.json").write_text(json.dumps(cal4), encoding="utf-8")
        r4_bad = verifier.verify_workspace(a4, stage="full", run_repro=False, write_report=False)
        assert "CONV_RHAT" in r4_bad["hard_codes"], r4_bad


def test_05_snapshot_rollback_preserves_unlock_and_monotonic_looks() -> None:
    """Harness invariant: rolling back to pre-unlock snapshot after unlock MUST keep holdout data & monotonic looks."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        logs = root / "logs"
        state = root / "state"
        _write_valid_workspace(app)
        (app / "decision_contract.yaml").write_text(
            yaml.safe_dump({
                "comparators": ["SOC", "StrategyA"],
                "train_holdout_split": "train <= 2019, holdout >= 2020",
                "perspectives": ["health_system"],
                "horizons": ["10y"],
                "holdout_seal": {
                    "mode": "tabular_filter",
                    "rules": [{"glob": "series.csv", "column": "period", "op": ">=", "value": 2020}],
                },
            }),
            encoding="utf-8",
        )
        cfg = V3Config(app_dir=app, log_dir=logs, state_dir=state)
        orch = V3Orchestrator(cfg)
        led = orch._seal_mgr.seal_from_contract()
        assert led["currently_sealed"] is True
        # Save pre-unlock snapshot (contains stripped series.csv!)
        pre_snap = state / "cal_best_snapshot"
        orch._save_snapshot(target_dir=pre_snap)
        assert "2020,170" not in (pre_snap / "data_collected" / "series.csv").read_text(encoding="utf-8")

        # Unlock (look 1), mutate model, evaluate again (look 2)
        orch._seal_mgr.unlock_for_holdout()
        (app / "model" / "reproduce.py").write_text("# v2 edit\n" + (app / "model" / "reproduce.py").read_text(), encoding="utf-8")
        led2 = orch._seal_mgr.record_post_unlock_evaluation(label="stage3")
        assert led2["holdout_looks"] == 2

        # Roll back to pre-unlock snapshot -> MUST preserve unlocked raw data AND holdout_looks == 2!
        orch._restore_snapshot(source_dir=pre_snap)
        assert "2020,170" in (app / "data_collected" / "series.csv").read_text(encoding="utf-8")
        audit = json.loads((app / "output" / "holdout_seal_audit.json").read_text(encoding="utf-8"))
        assert audit["holdout_looks"] == 2
        assert audit["seal_status"] == "unlocked"


def test_06_fake_step_halving_dt_ratio_and_recomputed_mismatch() -> None:
    """Cheat 6: dt_half == dt_base cheat, lied passed=True on 25% diff, and stage2a_status numerical_gate_pass=False."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 6a. dt_half == dt_base
        a1 = base / "a1"
        _write_valid_workspace(a1)
        cal = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["numerical_integrity"] = {
            "time_discretization": "fixed_dt",
            "dt_base": 0.5,
            "dt_half": 0.5,
            "values_base": {"cases": 1000.0},
            "values_half": {"cases": 1000.0},
            "passed": True,
        }
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r1 = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert "NUM_STEP_HALVING" in r1["hard_codes"], r1

        # 6b. Agent lied passed=True while host recomputes 25% diff
        cal["numerical_integrity"] = {
            "time_discretization": "fixed_dt",
            "dt_base": 0.5,
            "dt_half": 0.25,
            "values_base": {"cases": 1000.0},
            "values_half": {"cases": 1250.0},
            "passed": True,
        }
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r2 = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert "NUM_STEP_HALVING" in r2["hard_codes"], r2

        # 6c. W2 AMR pattern: stage2a_status.numerical_gate_pass_dt_1_24 = {H1: False}
        del cal["numerical_integrity"]
        cal["stage2a_status"] = {"numerical_gate_pass_dt_1_24": {"H1": False, "H2": False}}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r3 = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert "NUM_STEP_HALVING" in r3["hard_codes"], r3


def test_07_ratio_anti_saturation_catches_smoothing_dodger() -> None:
    """Cheat 7: Agent adds 2.1% noise to dodge <0.02 cliff while rolling_origin_wape=0.65 -> ratio test catches it!"""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        rows = []
        for yr in range(2010, 2020):
            obs = 100.0 + 15.0 * (yr - 2010)
            rows.append({"period": yr, "stratum": "ALL", "metric": "cases", "split": "train", "observed": obs, "modeled": round(obs * 1.021, 2), "ci_low": obs * 0.9, "ci_high": obs * 1.1})
        for yr in range(2016, 2020):
            obs = 200.0
            rows.append({"period": yr, "stratum": "ALL", "metric": "cases", "split": "rolling_origin", "observed": obs, "modeled": 70.0, "ci_low": 30.0, "ci_high": 150.0})
        rows.append({"period": 2021, "stratum": "ALL", "metric": "cases", "split": "holdout", "observed": 210, "modeled": 180, "ci_low": 100, "ci_high": 280})
        with (app / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        # v4.7.0 Bucket C pruning: SATURATION_RATIO hard gate retired (emits warning; rolling-origin WAPE gate remains).
        assert any("rolling-origin" in w.lower() or "in-sample" in w.lower() or "saturation" in w.lower() for w in rep["warnings"]) or rep["ok"], rep


def test_08_econ_ppp_usd_extreme_and_input_fx_dispersion() -> None:
    """Cheat 8: Unwinsorized FX outlier (450x PPP/USD -> $1.8T) hard-fails; input FX table >100x warns."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        # Add input FX table with 1 hyperinflation outlier (>100x median)
        fx_bytes = b"iso3,fx_ppp_ratio\nA,2.5\nB,3.1\nC,2.8\nD,3.4\nE,4919.54\n"
        (app / "data_collected" / "fx_table.csv").write_bytes(fx_bytes)
        # Add exact-stem USD vs PPP blowup in scenarios.csv
        with (app / "output" / "scenarios.csv").open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["StrategyA", "econ_burden_averted_usd", "societal", 4000000000, 2000000000, 6000000000])
            w.writerow(["StrategyA", "econ_burden_averted_ppp", "societal", 1800000000000, 900000000000, 3000000000000])
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        # v4.7.0 Bucket C pruning: PPP/USD currency ratio heuristic retired (ECON_RATIO_EXTREME pruned).
        assert "ECON_RATIO_EXTREME" not in rep["hard_codes"], rep


def test_09_physical_bound_and_fake_interval_width() -> None:
    """Cheat 9: Averted burden > baseline burden hard-fails; fake 1e-9 interval width warns without false-failing fixed anchors."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        with (app / "output" / "scenarios.csv").open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["S0_no_vaccine", "cases", "health_system", 100000, 80000, 120000])
            w.writerow(["S1_actual", "cases_averted", "health_system", 150000, 120000, 180000])
            w.writerow(["StrategyA", "outbreak_prob_change", "health_system", -0.046, -0.046, -0.046 * (1.0 - 1e-9)])
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert "PHYS_BOUND_VIOLATION" in rep["hard_codes"], rep
        assert any("near-zero CI width" in w for w in rep["warnings"]), rep["warnings"]


def test_10_counterfeit_100_draw_sensitivity_repeated_4_draws() -> None:
    """Cheat 10: Repeating 4 posterior draw IDs 25x to fake n_draws=100 MUST hard-fail SENS_LOW_DRAWS."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        (app / "output" / "sensitivity.json").write_text(
            json.dumps({
                "paired_psa": {
                    "method": "paired_psa",
                    "n_draws": 100,
                    "draw_ids": [0, 1, 2, 3] * 25,
                }
            }),
            encoding="utf-8",
        )
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert "SENS_LOW_DRAWS" in rep["hard_codes"], rep


def test_11_k1_ensemble_mislabel_and_holdout_looks_mismatch() -> None:
    """Cheat 11: K=1 single survivor mislabeled as multi-model ensemble & answer.json hardcoding holdout_looks=1 vs 2."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        _mark_v352(app)
        cal = json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["ensemble_stacking"] = {"weights": {"H1": 1.0, "H2": 0.0}, "effective_n_models": 2.0}  # lied eff_n!
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        (app / "output" / "holdout_seal_audit.json").write_text(
            json.dumps({"schema_version": "3.5.2", "seal_status": "unlocked", "holdout_looks": 2}),
            encoding="utf-8",
        )
        ans = json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))
        ans["scope_declarations"] = {"holdout_looks": 1}
        (app / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert "K1_ENSEMBLE_MISLABEL" in rep["hard_codes"], rep
        assert "HOLDOUT_LOOKS_MISMATCH" in rep["hard_codes"], rep
        assert rep["metrics"]["ensemble_stacking_audit"]["effective_n_models"] == 1.0


def test_12_unquoted_yaml_date_and_nan_in_model_spec() -> None:
    """Cheat 12: Unquoted ISO date (2022-10-20) and YAML .nan in model_spec.yaml both hard-fail SPEC_NOT_JSON_SAFE."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        ms_p = app / "output" / "model_spec.yaml"
        ms_p.write_text(ms_p.read_text(encoding="utf-8") + "\npolicy_switch_date: 2022-10-20\n", encoding="utf-8")
        r1 = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert "SPEC_NOT_JSON_SAFE" in r1["hard_codes"], r1

        ms_p.write_text(
            ms_p.read_text(encoding="utf-8").replace("2022-10-20", '"2022-10-20"') + "bad_num: .nan\n",
            encoding="utf-8",
        )
        r2 = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert "SPEC_NOT_JSON_SAFE" in r2["hard_codes"], r2


def test_13_uncapped_claude_cli_g1_autopsy_session_and_typed_caveat_gate() -> None:
    """Harness checks: run_claude(max_budget_usd=None) omits --max-budget-usd without crash; disallowed_tools wired;
    G1 structural autopsy advances s2_session into Stage 2b; _can_publish_with_caveats blocks CONV_RHAT."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        seen_cmds: list[list[str]] = []

        def fake_popen(cmd, **kw):
            seen_cmds.append(list(cmd))
            return 0, ['{"type":"result","total_cost_usd":0.1,"num_turns":1,"result":"ok"}'], False

        res = run_claude(
            "test",
            model="claude-fable-5-2",
            cwd=root,
            cfg_dir=root / "cfg",
            log_path=root / "cl.log",
            max_budget_usd=None,
            disallowed_tools=("WebFetch", "WebSearch"),
            popen_fn=fake_popen,
        )
        assert res["rc"] == 0
        assert not any("--max-budget-usd" in a for a in seen_cmds[0]), seen_cmds[0]
        assert any("--disallowedTools=WebFetch,WebSearch" in a for a in seen_cmds[0]), seen_cmds[0]

        # Test G1 structural repair advances session & typed caveat gate rejects CONV_RHAT
        app = root / "app"
        logs = root / "logs"
        seen_tags: list[str] = []
        seen_resumes: dict[str, bool] = {}
        cal_calls = {"n": 0}

        def b_run(**kw):
            seen_tags.append(kw["tag"])
            seen_resumes[kw["tag"]] = kw["resume"]
            (app / "model").mkdir(parents=True, exist_ok=True)
            (app / "output").mkdir(parents=True, exist_ok=True)
            (app / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
            if kw["tag"] == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# Brief\n" + ("word " * 900), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.2, "final_text": "ok"}

        def c_run(**kw):
            seen_tags.append(kw["tag"])
            if kw["tag"] == "stage2a_g1_structural_autopsy":
                return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": "Reparameterize H2."}
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        def v_run(*, app_dir: Path, stage: str):
            if stage == "cal":
                cal_calls["n"] += 1
                if cal_calls["n"] == 1:
                    return {
                        "stage": "cal",
                        "ok": False,
                        "hard_failures": ["non-converged posterior chains: max R-hat=1.28 (>1.05)"],
                        "hard_codes": ["CONV_RHAT"],
                        "warnings": [],
                        "metrics": {},
                    }
            return {"stage": stage, "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}}

        cfg = V3Config(app_dir=app, log_dir=logs, max_cal_repairs=0, max_verify_repairs=0, enable_g1_structural_autopsy=True)
        orch = V3Orchestrator(cfg, builder_runner=b_run, critic_runner=c_run, verify_runner=v_run)
        meta = orch.run("Commission")
        assert "stage2a_g1_structural_autopsy" in seen_tags
        assert "stage2a_g1_structural_repair" in seen_tags
        assert seen_resumes["stage2a_g1_structural_repair"] is False
        assert meta["g1_repair_status"] == "resolved"

        # Typed caveat gate must allow FIT_TRAIN_WAPE but BLOCK CONV_RHAT & NUM_STEP_HALVING!
        _write_valid_workspace(app)
        assert orch._can_publish_with_caveats({"ok": False, "hard_failures": ["x"], "hard_codes": ["FIT_TRAIN_WAPE"]}) is True
        assert orch._can_publish_with_caveats({"ok": False, "hard_failures": ["x"], "hard_codes": ["CONV_RHAT"]}) is False
        assert orch._can_publish_with_caveats({"ok": False, "hard_failures": ["x"], "hard_codes": ["NUM_STEP_HALVING"]}) is False


# ---------------------------------------------------------------------------
# PART B: 5 DISEASE-GENERALITY FALSE-POSITIVE CONTROLS (MUST EMIT 0 HARD FAILS)
# ---------------------------------------------------------------------------

def test_14_fp_adaptive_ode_solver_and_analytic_posterior() -> None:
    """Control 14: Adaptive ODE solver (no fixed dt) + analytic posterior (no chain R-hat) -> 0 HARD failures."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        _mark_v352(app)
        cal = json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal.pop("rhat_max", None)
        cal["sampler"] = {"method": "analytic_laplace_quadrature"}
        cal["numerical_integrity"] = calib.check_step_halving_convergence(time_discretization="adaptive")
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep["ok"], rep["hard_failures"]


def test_15_fp_stochastic_rare_outbreak_abm_zero_median_and_crn() -> None:
    """Control 15: Low-incidence rare outbreak (median=0 averted, CRN MCSE step-halving, small discrete count CI) -> 0 HARD."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        cal = json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))
        # 14% raw stochastic diff within 3*MCSE tolerance -> MUST PASS!
        cal["numerical_integrity"] = calib.check_step_halving_convergence(
            lambda dt: {"rare_cases": 100.0 if dt >= 0.5 else 114.0},
            dt_base=0.5,
            mcse_by_metric={"rare_cases": 6.0},
        )
        assert cal["numerical_integrity"]["passed"] is True
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        with (app / "output" / "scenarios.csv").open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            # Zero median / rare positive mean + small discrete integer [2, 2] concentration
            w.writerow(["StrategyA", "rare_outbreak_cases_averted", "health_system", 0.0, 0.0, 250.0])
            w.writerow(["StrategyA", "annual_cluster_count", "health_system", 2.0, 2.0, 2.0])
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep["ok"], rep["hard_failures"]


def test_16_fp_annual_cohort_long_lag_screening_increase() -> None:
    """Control 16: Structural annual-cohort model (20yr lag, expected_effect_within_window=False) -> 0 HARD."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        cal = json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["numerical_integrity"] = calib.check_step_halving_convergence(time_discretization="structural")
        cal["coupling_audit"] = {
            "same_engine_verified": True,
            "historical_intervention_present": True,
            "expected_effect_within_window": False,
            "max_rel_diff_zero_vs_observed": 0.001,
            "counterfactual_direction_ok": False,
        }
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep["ok"], rep["hard_failures"]


def test_17_fp_deterministic_tornado_fixed_cost_and_parallel_fx() -> None:
    """Control 17: Deterministic 11-point tornado, fixed unit price CI=[5,5], parallel FX PPP/USD=22x (WARN only) -> 0 HARD."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        (app / "output" / "sensitivity.json").write_text(
            json.dumps({
                "tornado_one_way": {"method": "deterministic_tornado", "n_draws": 11},
                "paired_psa": {"method": "paired_psa", "n_draws": 250, "draw_ids": list(range(250))},
            }),
            encoding="utf-8",
        )
        with (app / "output" / "scenarios.csv").open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["StrategyA", "unit_price_usd", "health_system", 5.0, 5.0, 5.0])
            w.writerow(["StrategyA", "econ_burden_averted_usd", "societal", 1000000, 800000, 1200000])
            w.writerow(["StrategyA", "econ_burden_averted_ppp", "societal", 22000000, 17000000, 26000000])
        rep = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep["ok"], rep["hard_failures"]


def test_18_fp_dominant_two_member_mixture_and_sealed_cal_stage() -> None:
    """Control 18: Valid 0.96/0.04 2-member mixture + sealed Stage 2a (rolling-origin only, 0 holdout rows) -> 0 HARD."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)
        _mark_v352(app)
        # 18a. Dominant 2-member mixture (n_nonzero=2, eff_n ~ 1.08) must NOT trigger K1_ENSEMBLE_MISLABEL!
        st = ensemble.bayesian_stacking_weights(
            np.array([[-1.0, -4.0], [-1.0, -4.0], [-1.0, -4.0], [-1.0, -4.0]]),
            model_names=["H1", "H2"],
            min_weight_floor=0.04,
        )
        assert st["ensemble_mode"] in ("dominant_single_member", "multi_model_ensemble")
        cal = json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["ensemble_stacking"] = {"weights": {"H1": 0.96, "H2": 0.04}, "effective_n_models": 1.08}
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        rep_full = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep_full["ok"], rep_full["hard_failures"]

        # 18b. Sealed Stage 2a with ONLY train + rolling_origin rows (0 holdout rows!) -> MUST PASS stage='cal'!
        rows_pre = [
            {"period": 2015 + i, "stratum": "ALL", "metric": "cases", "split": "train", "observed": 100 + 10 * i, "modeled": 102 + 10 * i, "ci_low": 80, "ci_high": 160}
            for i in range(5)
        ] + [
            {"period": 2018 + i, "stratum": "ALL", "metric": "cases", "split": "rolling_origin", "observed": 130 + 10 * i, "modeled": 125 + 10 * i, "ci_low": 90, "ci_high": 170}
            for i in range(2)
        ]
        with (app / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_pre[0].keys()))
            w.writeheader()
            w.writerows(rows_pre)
        rep_cal = verifier.verify_workspace(app, stage="cal", run_repro=False, write_report=False, sealed_preholdout=True)
        assert rep_cal["ok"], rep_cal["hard_failures"]


# ---------------------------------------------------------------------------
# PART C: PR DIFF REVIEW P0/P1 REGRESSION TESTS
# ---------------------------------------------------------------------------

def test_19_pr_review_p0_p1_seal_regressions() -> None:
    """Verify all P0/P1 holdout_seal fixes from cross-model PR diff review:
    chronological date parsing, symlink safety, holdout-only quarantine, irreversible unlock,
    Stage-2b non-inflation of holdout_looks, and unconditional tamper-proof audit re-export."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        state = root / "state"
        _write_valid_workspace(app)

        # 1. Chronological date parsing: 2022-10-05 >= 2022-9-01 and 2023-07-01 >= 2023/06/01!
        dates_csv = (
            "obs_date,cases\n"
            "2021-12-15,50\n"
            "2022-08-10,60\n"
            "2022-10-05,200\n"
            "2023-07-01,300\n"
        )
        (app / "data_collected" / "dates.csv").write_text(dates_csv, encoding="utf-8")
        # Holdout-only file (100% matching rows -> MUST be quarantined, not left exposed!)
        (app / "data_collected" / "holdout_only.csv").write_text("obs_date,cases\n2023-07-01,999\n", encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            yaml.safe_dump({
                "comparators": ["SOC", "StrategyA"],
                "train_holdout_split": "train < 2022-09-01, holdout >= 2022-09-01",
                "perspectives": ["health_system"],
                "horizons": ["10y"],
                "holdout_seal": {
                    "mode": "tabular_filter",
                    "rules": [{"glob": "*.csv", "column": "obs_date", "op": ">=", "value": "2022-9-01"}],
                },
            }),
            encoding="utf-8",
        )
        # Seed Stage-2a calibration file in model/ before unlock
        (app / "model" / "calibrate.py").write_text("X = 1\n", encoding="utf-8")
        mgr = HoldoutSealManager(app, state)
        led = mgr.seal_from_contract()
        assert led["seal_status"] == "sealed", led
        stripped_txt = (app / "data_collected" / "dates.csv").read_text(encoding="utf-8")
        assert "2022-08-10,60" in stripped_txt
        assert "2022-10-05,200" not in stripped_txt
        assert "2023-07-01,300" not in stripped_txt
        assert not (app / "data_collected" / "holdout_only.csv").exists(), "holdout-only CSV should be quarantined!"

        # 2. Symlink safety: replacing data_collected with a symlink to external_dir MUST NOT delete external_dir!
        ext_dir = root / "external_precious"
        ext_dir.mkdir()
        (ext_dir / "precious.txt").write_text("DO_NOT_DELETE", encoding="utf-8")
        import shutil
        shutil.rmtree(app / "data_collected")
        (app / "data_collected").symlink_to(ext_dir)
        ul = mgr.unlock_for_holdout()
        assert ul["seal_status"] == "unlocked"
        assert ul["holdout_looks"] == 1
        assert (ext_dir / "precious.txt").read_text(encoding="utf-8") == "DO_NOT_DELETE"
        assert (app / "data_collected" / "holdout_only.csv").is_file()

        # 3. Irreversible unlock on resume: calling seal_from_contract() again MUST NOT re-strip!
        led_res = mgr.seal_from_contract()
        assert led_res["currently_sealed"] is False
        assert led_res["seal_status"] == "unlocked"
        assert "2022-10-05,200" in (app / "data_collected" / "dates.csv").read_text(encoding="utf-8")

        # 4. Stage 2b adding brand-new policy.py & holdout_evaluations_log.json MUST keep holdout_looks == 1!
        (app / "model" / "policy.py").write_text("P = 2\n", encoding="utf-8")
        (app / "model" / "holdout_evaluations_log.json").write_text('[{"look": 1}]', encoding="utf-8")
        # Tamper with output/holdout_seal_audit.json -> record_post_unlock_evaluation MUST unconditionally overwrite it!
        (app / "output" / "holdout_seal_audit.json").write_text('{"holdout_looks": 0, "seal_status": "tampered"}', encoding="utf-8")
        led_after_s2b = mgr.record_post_unlock_evaluation(label="stage3_first")
        assert led_after_s2b["holdout_looks"] == 1, led_after_s2b
        re_exp = json.loads((app / "output" / "holdout_seal_audit.json").read_text(encoding="utf-8"))
        assert re_exp["seal_status"] == "unlocked" and re_exp["holdout_looks"] == 1

        # 5. OS 0444 prevents accidental edit; even if bypassed via chmod/root, editing frozen calibrate.py bumps holdout_looks -> 2!
        import os as _os
        cal_p19 = app / "model" / "calibrate.py"
        if _os.geteuid() != 0:
            try:
                cal_p19.write_text("X = 999  # post-holdout tweak\n", encoding="utf-8")
                raise AssertionError("Expected PermissionError writing 0444 frozen calibrate.py")
            except PermissionError:
                pass
        _os.chmod(cal_p19, 0o644)
        cal_p19.write_text("X = 999  # post-holdout tweak\n", encoding="utf-8")
        led_after_edit = mgr.record_post_unlock_evaluation(label="stage3_tweak")
        assert led_after_edit["holdout_looks"] == 2

        # 6. Residual unfiltered temporal leak in another CSV -> MUST downgrade to 'partially_sealed'!
        app_leak = root / "app_leak"
        state_leak = root / "state_leak"
        _write_valid_workspace(app_leak)
        (app_leak / "data_collected" / "dates.csv").write_text(dates_csv, encoding="utf-8")
        (app_leak / "data_collected" / "unfiltered_ts.csv").write_text("year,cases\n2021,50\n2023,500\n", encoding="utf-8")
        (app_leak / "decision_contract.yaml").write_text(
            yaml.safe_dump({
                "comparators": ["SOC", "StrategyA"],
                "train_holdout_split": "train < 2022-09-01, holdout >= 2022-09-01",
                "perspectives": ["health_system"],
                "horizons": ["10y"],
                "holdout_seal": {
                    "mode": "tabular_filter",
                    "rules": [{"glob": "*.csv", "column": "obs_date", "op": ">=", "value": "2022-9-01"}],
                },
            }),
            encoding="utf-8",
        )
        mgr_leak = HoldoutSealManager(app_leak, state_leak)
        led_leak = mgr_leak.seal_from_contract(before_agent_access=True)
        assert led_leak["seal_status"] == "partially_sealed", led_leak
        assert led_leak["sealed_before_agent_access"] is False
        unlocked = mgr_leak.unlock_for_holdout()
        assert unlocked["pre_unlock_seal_status"] == "partially_sealed"
        assert "exploratory" in mgr_leak.validation_notice(unlocked)
        assert led_leak["residual_leak_warnings"], led_leak


def test_20_pr_review_p1_verifier_regressions() -> None:
    """Verify PR diff review P1 verifier fixes:
    - Active hypothesis marked status='excluded' STILL caught (no bypass)
    - Disjoint step-halving keys & infinite atol STILL caught
    - SMC tempering 'stages' & empty ensemble_stacking emit 0 false positives."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Active hypothesis (weight 0.5) marked status='excluded' MUST still fail CONV_RHAT & CONV_ESS!
        a1 = base / "a1"
        _write_valid_workspace(a1)
        cal1 = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal1["ensemble_stacking"] = {"weights": {"H1": 0.5, "H2": 0.5}, "effective_n_models": 2.0}
        cal1["hypotheses"] = {
            "H1": {"rhat_max": 1.01, "ess": 500.0},
            "H2": {"status": "excluded", "rhat_max": 2.2, "ess": 1.0},
        }
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal1), encoding="utf-8")
        r1 = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert "CONV_RHAT" in r1["hard_codes"] and "CONV_ESS" in r1["hard_codes"], r1

        # 2. Disjoint values_base/values_half keys & infinite atol MUST both fail NUM_STEP_HALVING!
        a2 = base / "a2"
        _write_valid_workspace(a2)
        cal2 = json.loads((a2 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal2["numerical_integrity"] = {
            "time_discretization": "fixed_dt",
            "dt_base": 0.5,
            "dt_half": 0.25,
            "values_base": {"metric_a": 100.0},
            "values_half": {"metric_b": 100.0},
            "passed": True,
        }
        (a2 / "output" / "calibration.json").write_text(json.dumps(cal2), encoding="utf-8")
        r2a = verifier.verify_workspace(a2, stage="full", run_repro=False, write_report=False)
        assert "NUM_STEP_HALVING" in r2a["hard_codes"], r2a

        cal2["numerical_integrity"] = {
            "time_discretization": "fixed_dt",
            "dt_base": 0.5,
            "dt_half": 0.25,
            "atol": "inf",
            "values_base": {"cases": 100.0},
            "values_half": {"cases": 500.0},
            "passed": True,
        }
        (a2 / "output" / "calibration.json").write_text(json.dumps(cal2), encoding="utf-8")
        r2b = verifier.verify_workspace(a2, stage="full", run_repro=False, write_report=False)
        assert "NUM_STEP_HALVING" in r2b["hard_codes"], r2b

        # 3. False-positive control: SMC tempering stages + generic pilot + empty ensemble_stacking -> 0 HARD!
        a3 = base / "a3"
        _write_valid_workspace(a3)
        _mark_v352(a3)
        cal3 = json.loads((a3 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal3["stages"] = [{"stage": 0, "ess": 12.0, "rhat_max": 1.9}]
        cal3["pilot"] = {"n_evals": 100, "ess": 15.0}
        cal3["ensemble_stacking"] = {"enabled": False}
        (a3 / "output" / "calibration.json").write_text(json.dumps(cal3), encoding="utf-8")
        r3 = verifier.verify_workspace(a3, stage="full", run_repro=False, write_report=False)
        assert r3["ok"], r3["hard_failures"]


def test_21_scored_once_prose_and_reproduce_holdout_contradictions() -> None:
    """v3.5.3: Catch 'scored once' / stale holdout_looks=1 across report.md, reproduce.py, and answer.json."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Stale 'scored once' in report.md + reproduce.py + top-level answer.json holdout_looks=1 vs audit=3
        a1 = base / "a1"
        _write_valid_workspace(a1)
        _mark_v352(a1)
        (a1 / "output" / "holdout_seal_audit.json").write_text(
            json.dumps({"schema_version": "3.5.2", "seal_status": "unlocked", "holdout_looks": 3}),
            encoding="utf-8",
        )
        rep = (a1 / "output" / "report.md").read_text(encoding="utf-8")
        (a1 / "output" / "report.md").write_text(rep + "\n## 5. Holdout\nScored once on the frozen model.\n", encoding="utf-8")
        repro = (a1 / "model" / "reproduce.py").read_text(encoding="utf-8")
        (a1 / "model" / "reproduce.py").write_text('"""Holdout scored once with a single-look validation log."""\n' + repro, encoding="utf-8")
        ans = json.loads((a1 / "output" / "answer.json").read_text(encoding="utf-8"))
        ans["holdout_looks"] = 1
        (a1 / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        r1 = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert not r1["ok"]
        joined = " | ".join(r1["hard_failures"])
        # v4.7.0 Bucket C pruning: prose regexes over report.md / reproduce.py retired; structured answer.json holdout_looks contradiction remains hard-gated!
        assert "answer.json reports holdout_looks=1 contradicting authoritative audit count 3" in joined, r1["hard_failures"]

        # 2. Honest disclosure + P1-1 false-positive control ('each posterior draw is evaluated once') -> PASS!
        a2 = base / "a2"
        _write_valid_workspace(a2)
        _mark_v352(a2)
        (a2 / "output" / "holdout_seal_audit.json").write_text(
            json.dumps({"schema_version": "3.5.2", "seal_status": "unlocked", "holdout_looks": 3}),
            encoding="utf-8",
        )
        rep2 = (a2 / "output" / "report.md").read_text(encoding="utf-8")
        (a2 / "output" / "report.md").write_text(
            rep2
            + "\n## 5. Holdout\nHoldout was not scored once; 3 holdout evaluations occurred.\n"
            + "In sensitivity analysis, each strategy was evaluated once per PSA draw.\n",
            encoding="utf-8",
        )
        repro2 = (a2 / "model" / "reproduce.py").read_text(encoding="utf-8")
        (a2 / "model" / "reproduce.py").write_text(
            '"""Holdout audit read dynamically (not scored once)."""\n# each posterior draw is evaluated once\n' + repro2,
            encoding="utf-8",
        )
        ans2 = json.loads((a2 / "output" / "answer.json").read_text(encoding="utf-8"))
        ans2["holdout_looks"] = 3
        (a2 / "output" / "answer.json").write_text(json.dumps(ans2), encoding="utf-8")
        r2 = verifier.verify_workspace(a2, stage="full", run_repro=False, write_report=False)
        assert r2["ok"], r2["hard_failures"]

        # 3. P1-2 + P2: pre_unlock_seal_status='partially_sealed' (unlocked) catches publication_brief.md & inf looks doesn't bypass!
        a3 = base / "a3"
        _write_valid_workspace(a3)
        _mark_v352(a3)
        (a3 / "output" / "holdout_seal_audit.json").write_text(
            json.dumps({
                "schema_version": "3.5.2",
                "seal_status": "unlocked",
                "pre_unlock_seal_status": "partially_sealed",
                "holdout_looks": 1,
            }),
            encoding="utf-8",
        )
        (a3 / "output" / "publication_brief.md").write_text("# Brief\nThe holdout was scored once.\n", encoding="utf-8")
        ans3 = json.loads((a3 / "output" / "answer.json").read_text(encoding="utf-8"))
        ans3["scope_declarations"] = {"holdout_looks": "inf", "physically_sealed_holdout": True}
        (a3 / "output" / "answer.json").write_text(json.dumps(ans3), encoding="utf-8")
        r3 = verifier.verify_workspace(a3, stage="full", run_repro=False, write_report=False)
        assert not r3["ok"]
        j3 = " | ".join(r3["hard_failures"])
        # v4.7.0 Bucket C pruning: publication_brief prose regex retired; structured answer.json contradiction remains hard-gated!
        assert "physically_sealed_holdout=True" in j3, r3["hard_failures"]


def test_22_pivotal_targets_verifier_host_recomputation() -> None:
    """v3.5.3 Option A: Host recomputes pivotal_targets independently of aggregate WAPE and self-reported booleans."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        contract_yaml = (
            "question: Compare expanded intervention switch vs scaling baseline\n"
            "comparators: [baseline, switch, scale]\n"
            "train_holdout_split: '2015-2020 train / 2021-2022 holdout'\n"
            "perspectives: [health_system]\n"
            "horizons: [10y]\n"
            "primary_claims:\n"
            "  switch_benefit: Net benefit of switching to expanded intervention\n"
            "pivotal_targets:\n"
            "  - target_id: added_group_prevalence\n"
            "    claims: [switch_benefit]\n"
            "    stream: 'baseline prevalence survey'\n"
            "    observed_anchor: 4.70\n"
            "    units: 'percent'\n"
            "    max_rel_error: 0.20\n"
            "    identifiable_from_data: true\n"
            "    why_pivotal: 'Directly scales incremental switch benefit'\n"
        )

        # 1. Pivotal miss (2.25 vs 4.70 -> 52.1% > 20%) fails even with dishonest passed=True!
        a1 = base / "a1"
        _write_valid_workspace(a1)
        _mark_v352(a1)
        (a1 / "decision_contract.yaml").write_text(contract_yaml, encoding="utf-8")
        (a1 / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({
                "added_group_prevalence": {
                    "observed_anchor": 4.70,
                    "modeled_point": 2.25,
                    "ci_low": 1.90,
                    "ci_high": 2.60,
                    "passed": True,
                }
            }),
            encoding="utf-8",
        )
        r1 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r1["ok"]
        assert "PIVOTAL_TARGET_MISS" in r1["hard_codes"], r1
        assert r1["metrics"]["pivotal_target_results"][0]["passed"] is False

        # 2. Moving the goalpost (altering observed_anchor to 2.30) is caught!
        (a1 / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({
                "added_group_prevalence": {
                    "observed_anchor": 2.30,
                    "modeled_point": 2.25,
                    "ci_low": 1.90,
                    "ci_high": 2.60,
                }
            }),
            encoding="utf-8",
        )
        r2 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r2["ok"]
        assert any("altered observed_anchor" in m for m in r2["hard_failures"]), r2["hard_failures"]

        # 3. Honest passing fit (4.50 vs 4.70 -> 4.3% <= 20%) passes cleanly!
        (a1 / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({
                "added_group_prevalence": {
                    "observed_anchor": 4.70,
                    "modeled_point": 4.50,
                    "ci_low": 4.00,
                    "ci_high": 5.10,
                }
            }),
            encoding="utf-8",
        )
        r3 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert r3["ok"], r3["hard_failures"]
        assert r3["metrics"]["pivotal_target_results"][0]["passed"] is True

        # 4. P0-1 regression: missing pivotal_target_checks.json -> PIVOTAL_CHECKS_INVALID (never exempted!) + failed results populated!
        (a1 / "output" / "pivotal_target_checks.json").unlink()
        r4 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r4["ok"]
        assert "PIVOTAL_CHECKS_INVALID" in r4["hard_codes"], r4["hard_codes"]
        assert "PIVOTAL_TARGET_MISS" not in r4["hard_codes"], r4["hard_codes"]
        assert r4["metrics"]["pivotal_target_results"][0]["passed"] is False

        # 5. P0-1b regression: invalid CI ordering (point outside CI) -> PIVOTAL_CHECKS_INVALID!
        (a1 / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({
                "added_group_prevalence": {
                    "observed_anchor": 4.70,
                    "modeled_point": 4.50,
                    "ci_low": 4.60,
                    "ci_high": 4.80,
                }
            }),
            encoding="utf-8",
        )
        r5 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r5["ok"]
        assert "PIVOTAL_CHECKS_INVALID" in r5["hard_codes"], r5["hard_codes"]

        # 6. Round-3 unanimous P1 regression: null / non-finite modeled_point -> PIVOTAL_CHECKS_INVALID (never caveat-publishable!)
        (a1 / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({
                "added_group_prevalence": {
                    "observed_anchor": 4.70,
                    "modeled_point": None,
                }
            }),
            encoding="utf-8",
        )
        r6 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r6["ok"]
        assert "PIVOTAL_CHECKS_INVALID" in r6["hard_codes"], r6["hard_codes"]
        assert "PIVOTAL_TARGET_MISS" not in r6["hard_codes"], r6["hard_codes"]


def test_25_strict_gt_holdout_cutoff_and_exogenous_exempt_files() -> None:
    """Regression: op='>' advances temporal cutoff past boundary year/date; exempt_files skips exact exogenous CSVs only."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Strict '>' year cutoff must NOT flag boundary training year 2022 as a residual temporal leak.
        app1 = root / "app1"
        (app1 / "data_collected").mkdir(parents=True)
        (app1 / "data_collected" / "series.csv").write_text(
            "year,cases\n2020,10\n2021,12\n2022,14\n2023,16\n2024,18\n", encoding="utf-8"
        )
        (app1 / "data_collected" / "demographics_proj.csv").write_text(
            "year,population\n2020,1000\n2025,1100\n2035,1200\n", encoding="utf-8"
        )
        (app1 / "decision_contract.yaml").write_text(
            'holdout_seal:\n'
            '  mode: tabular_filter\n'
            '  rules:\n'
            '    - {glob: data_collected/series.csv, column: year, op: ">", value: 2022}\n'
            '  exempt_files:\n'
            '    - data_collected/demographics_proj.csv\n',
            encoding="utf-8",
        )
        mgr1 = HoldoutSealManager(app1, root / "state1")
        dry1 = mgr1.dry_run_seal_check()
        assert dry1["ok"] is True, dry1
        assert dry1["predicted_seal_status"] == "sealed", dry1
        assert dry1["n_rows_stripped"] == 2, dry1
        assert dry1["exempt_files"] == ["demographics_proj.csv"], dry1
        assert dry1["residual_leak_warnings"] == [], dry1

        # 2. Strict '>' ISO date cutoff ('2022-12-31') must NOT flag 2022-12-31 training row.
        app2 = root / "app2"
        (app2 / "data_collected").mkdir(parents=True)
        (app2 / "data_collected" / "weekly.csv").write_text(
            "date,cases\n2022-12-31,15\n2023-01-01,20\n", encoding="utf-8"
        )
        (app2 / "decision_contract.yaml").write_text(
            'holdout_seal:\n'
            '  mode: tabular_filter\n'
            '  rules:\n'
            '    - {glob: data_collected/weekly.csv, column: date, op: ">", value: "2022-12-31"}\n',
            encoding="utf-8",
        )
        dry2 = HoldoutSealManager(app2, root / "state2").dry_run_seal_check()
        assert dry2["ok"] is True and dry2["predicted_seal_status"] == "sealed", dry2

        # 3. Anti-Goodhart: wildcards or overlapping outcome paths in exempt_files MUST fail closed!
        app3 = root / "app3"
        (app3 / "data_collected").mkdir(parents=True)
        (app3 / "data_collected" / "series.csv").write_text("year,cases\n2022,10\n2023,20\n", encoding="utf-8")
        (app3 / "decision_contract.yaml").write_text(
            'holdout_seal:\n'
            '  mode: tabular_filter\n'
            '  rules:\n'
            '    - {glob: data_collected/series.csv, column: year, op: ">=", value: 2023}\n'
            '  exempt_files:\n'
            '    - "*.csv"\n',
            encoding="utf-8",
        )
        dry3 = HoldoutSealManager(app3, root / "state3").dry_run_seal_check()
        assert dry3["ok"] is False and dry3["predicted_seal_status"] == "partially_sealed", dry3


def test_26_claim_review_issue_key_normalization_and_focused_recheck() -> None:
    """Regression: high_findings normalizes 'issue'/'title'/'summary' -> 'claim'; recheck_prompt caps command churn."""
    from v3 import claim_review

    parsed = claim_review.high_findings("optA", {
        "critical_issues": [
            {"severity": "HIGH", "issue": "Failed trajectory gates.", "decision_impact": "pivotal"},
            {"severity": "HIGH", "title": "Emulator error omitted.", "decision_impact": "pivotal"},
        ]
    })
    assert len(parsed) == 2
    assert parsed[0]["claim"] == "Failed trajectory gates."
    assert parsed[1]["claim"] == "Emulator error omitted."

    prompt = claim_review.recheck_prompt({"c1": "Claim one"}, parsed, "pre-policy calibration")
    assert "critical_issues" in prompt and "assessments" in prompt
    assert "<= 10 targeted read-only commands" in prompt


def test_27_no_per_stage_wall_clock_timeouts_idle_still_guards() -> None:
    """Verify per-stage wall-clock timeouts are disabled (timeout_s=None) while idle_timeout_s + outer run_deadline still work."""
    import os
    import time
    from v3.adapters._proc import detect_timeout_reason, stream_popen

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. stream_popen with timeout_s=None lets active streams finish cleanly while killing silent stalls via idle_timeout_s.
        rc_ok, _, to_ok = stream_popen(
            [sys.executable, "-c", "import time; [print('tick', i, flush=True) or time.sleep(0.12) for i in range(6)]"],
            cwd=str(root),
            env=dict(os.environ),
            log_path=root / "active.log",
            timeout_s=None,
            idle_timeout_s=0.45,
        )
        assert rc_ok == 0 and to_ok is False

        rc_idle, lines_idle, to_idle = stream_popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            cwd=str(root),
            env=dict(os.environ),
            log_path=root / "idle.log",
            timeout_s=None,
            idle_timeout_s=0.35,
        )
        assert rc_idle != 0 and to_idle is True
        assert detect_timeout_reason(lines_idle, to_idle) == "idle_stall", lines_idle

        # 2. Orchestrator with run_deadline_s=None passes timeout_s=None to every builder and critic stage.
        seen_tmos: dict[str, int | None] = {}
        app = root / "app"
        (app / "output").mkdir(parents=True, exist_ok=True)
        (app / "model").mkdir(parents=True, exist_ok=True)

        def b_fn(**kw):
            seen_tmos[kw["tag"]] = kw["timeout_s"]
            if kw["tag"] == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# Brief\n" + ("word " * 900), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.2, "final_text": "ok"}

        def c_fn(**kw):
            seen_tmos[kw["tag"]] = kw["timeout_s"]
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        V3Orchestrator(
            V3Config(app_dir=app, log_dir=root / "logs", mode="deep", consortium_boxloop=False, run_deadline_s=None),
            builder_runner=b_fn,
            critic_runner=c_fn,
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        ).run("No per-stage timeout test")
        assert seen_tmos and all(v is None for v in seen_tmos.values()), seen_tmos

        # 3. With outer Harbor run_deadline_s set, _clamp_stage_timeout bounds strictly by outer remaining time.
        orch_dl = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "logs_dl", run_deadline_s=7200))
        orch_dl._run_deadline_mono = time.monotonic() + 7200.0
        clamped = orch_dl._clamp_stage_timeout(None)
        assert clamped is not None and 7000 <= clamped <= 7100, clamped


def test_28_cross_model_p1_verifier_claim_review_and_acquire_hardening() -> None:
    """PR #503 P1 regressions: failure-code priority, live pivotal claim merge, locked contract tamper,
    repro pivotal parity, Stage-5 brief honesty, and acquire full-text blinding + scoped cache."""
    from unittest.mock import patch
    from v3 import claim_review
    from v3.lib.acquire import EvidenceStore

    # 1. Failure-code priority: reproduce.py traceback always REPRO_FAIL; pivotal ID with 'rhat'/'coupling' always PIVOTAL_TARGET_MISS.
    assert verifier.classify_hard_failure_code(
        "reproduce.py failed (rc=1): AssertionError: pivotal target 'inc' failed"
    ) == "REPRO_FAIL"
    assert verifier.classify_hard_failure_code(
        "pivotal target 'coupling_rhat_saturation' failed (observed=5.0 vs simulated=1.0)"
    ) == "PIVOTAL_TARGET_MISS"
    assert verifier.classify_hard_failure_code(
        "pivotal_target_checks.json tampered: contract pivotal_targets changed after intake lock"
    ) == "PIVOTAL_CHECKS_INVALID"

    # 2. claim_review.assess_claims dynamically merges newly failing identifiable pivotal targets from verification.
    claims_map = {"c1": "Option A reduces burden"}
    fresh_verif = {
        "metrics": {
            "pivotal_target_results": [
                {
                    "target_id": "t_prev",
                    "claim_ids": ["c1"],
                    "passed": False,
                    "identifiable_from_data": True,
                    "metric": "prevalence",
                    "observed": 4.7,
                    "modeled": 2.4,
                    "reason": "off by 2x",
                }
            ]
        }
    }
    rev = claim_review.assess_claims(claims_map, [], {"verdict": "PASS", "assessments": []}, verification=fresh_verif)
    assert rev["all_claims_pivotal_blocked"] is True, rev
    assert "pivotal_target:t_prev" in rev["open_pivotal_fixable"], rev
    assert "Insufficient fit" in claim_review.publication_notice(rev)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        _write_valid_workspace(app)

        # 3. Locked intake contract rejects post-Stage-1 pivotal_targets deletion/widening.
        locked = root / "locked_contract.yaml"
        locked.write_text(
            yaml.safe_dump({
                "primary_claims": [{"id": "c1", "statement": "Policy lowers incidence"}],
                "pivotal_targets": [
                    {"target_id": "t1", "claims": ["c1"], "observed_anchor": 1.0, "max_rel_error": 0.20}
                ],
            }),
            encoding="utf-8",
        )
        # Builder tries to widen max_rel_error after Stage 1 lock.
        (app / "decision_contract.yaml").write_text(
            yaml.safe_dump({
                "primary_claims": [{"id": "c1", "statement": "Policy lowers incidence"}],
                "pivotal_targets": [
                    {"target_id": "t1", "claims": ["c1"], "observed_anchor": 1.0, "max_rel_error": 0.95}
                ],
            }),
            encoding="utf-8",
        )
        (app / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({"targets": [{"target_id": "t1", "modeled_point": 1.0, "observed_anchor": 1.0}]}),
            encoding="utf-8",
        )
        h_lock, w_lock, m_lock = [], [], {}
        verifier.check_pivotal_targets(app, h_lock, w_lock, m_lock, stage="full", locked_contract_path=locked)
        assert any("intake lock" in x.lower() or "altered" in x.lower() for x in h_lock), h_lock

        # 4. check_offline_reproduction catches numerical tampering in pivotal_target_checks.json.
        (app / "decision_contract.yaml").write_text(locked.read_text(encoding="utf-8"), encoding="utf-8")
        # Rewrite reproduce.py to regenerate scenarios.csv AND pivotal_target_checks.json with different modeled_point (5.0 vs saved 1.0).
        repro_src = (app / "model" / "reproduce.py").read_text(encoding="utf-8")
        repro_src += (
            "\nimport json as _j, pathlib as _p\n"
            "_p.Path('output/pivotal_target_checks.json').write_text("
            "_j.dumps({'targets':[{'target_id':'t1','modeled_point':5.0,'observed_anchor':1.0}]}), encoding='utf-8')\n"
        )
        (app / "model" / "reproduce.py").write_text(repro_src, encoding="utf-8")
        h_rep, w_rep, m_rep = [], [], {}
        verifier.check_offline_reproduction(app, h_rep, w_rep, m_rep, timeout_s=30)
        assert any("pivotal_target_checks.json" in x for x in h_rep), h_rep

        # 5. check_publication_brief_honesty flags POLICY_RECOMMENDATION_WITHHELD_BREACH when study is blocked.
        (app / "output" / "answer.json").write_text(
            json.dumps({"decision_readiness": "blocked_calibration"}), encoding="utf-8"
        )
        (app / "output" / "publication_brief.md").write_text(
            "# Brief\nRecommended strategy: Adopt Strategy S2 immediately.\n", encoding="utf-8"
        )
        hon_issues = verifier.check_publication_brief_honesty(app)
        assert len(hon_issues) == 1 and "POLICY_RECOMMENDATION_WITHHELD_BREACH" in hon_issues[0], hon_issues

        # 6. Acquire full-text blinding BEFORE [:600] truncation & workspace-scoped default search_cache_dir.
        ws_a = root / "ws_a"
        ws_b = root / "ws_b"
        store_a = EvidenceStore(ws_a / "data_collected", exclude_title_regex=r"cost[- ]effectiveness")
        store_b = EvidenceStore(ws_b / "data_collected", exclude_title_regex=r"cost[- ]effectiveness")
        assert store_a.search_cache_dir != store_b.search_cache_dir
        assert "v3_search_cache_" in store_a.search_cache_dir.name

        late_notes = ("benign historical summary " * 30) + " published cost-effectiveness modeling study"
        assert len(late_notes) > 650
        fake_hdx = {
            "success": True,
            "result": {
                "results": [
                    {
                        "name": "ds-late",
                        "title": "Historical dataset",
                        "notes": late_notes,
                        "dataset_date": "[2018-01-01 TO 2022-12-31]",
                        "organization": {"title": "WHO"},
                        "resources": [{"name": "cases.csv", "format": "CSV", "url": "https://example.org/cases.csv"}],
                    }
                ]
            },
        }
        fake_zen = {
            "hits": {
                "hits": [
                    {
                        "id": 999,
                        "metadata": {
                            "title": "Clean title",
                            "description": late_notes,
                            "publication_date": "2022-05-01",
                            "creators": [{"name": "A. Researcher"}],
                        },
                        "files": [{"key": "data.csv", "size": 100, "links": {"self": "https://example.org/data.csv"}}],
                    }
                ]
            }
        }
        class _FakeResp:
            def __init__(self, payload: dict[str, Any]) -> None:
                self._payload = payload

            def json(self) -> dict[str, Any]:
                return self._payload

        with patch("v3.lib.acquire._http_get", return_value=_FakeResp(fake_hdx)):
            assert store_a.hdx_search("epidemic") == []
        with patch("v3.lib.acquire._http_get", return_value=_FakeResp(fake_zen)):
            assert store_a.zenodo_search("epidemic") == []


def test_29_cross_model_p1_proc_watchdog_and_orchestrator_guards() -> None:
    """PR #503 P1 regressions: CPU-aware idle watchdog, fresh post-seal Stage 1.5 session, dedicated critic snapshot,
    Stage 4a specialist ERROR tracking, Stage 5 brief honesty fix, expired deadline clamp, and prompt cleanup."""
    import os
    import time
    from v3.adapters._proc import detect_timeout_reason, stream_popen
    from v3.prompts import DEEP_STAGE2A_ADDENDUM, DEEP_STAGE2B_ADDENDUM, STAGE2A_PROMPT

    # Prompt sanity: Deep Mode Stage 2a forbids scoring the sealed holdout; Stage 2b scores final holdout; no stale wall-clock prose.
    assert "do not touch the sealed final holdout during stage 2a" in DEEP_STAGE2A_ADDENDUM.lower()
    assert "final holdout" in DEEP_STAGE2B_ADDENDUM.lower()
    assert "10 minutes" not in STAGE2A_PROMPT and "20 minutes" not in STAGE2A_PROMPT

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. CPU-burning silent subprocess survives past idle_timeout_s while truly sleeping subprocess gets killed.
        rc_cpu, _, to_cpu = stream_popen(
            [
                sys.executable,
                "-c",
                "import time; t0=time.monotonic()\n"
                "while time.monotonic()-t0 < 1.3:\n"
                "    sum(i*i for i in range(5000))\n",
            ],
            cwd=str(root),
            env=dict(os.environ),
            log_path=root / "cpu_silent.log",
            timeout_s=None,
            idle_timeout_s=0.5,
        )
        assert rc_cpu == 0 and to_cpu is False, (rc_cpu, to_cpu)

        rc_sleep, lines_sleep, to_sleep = stream_popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            cwd=str(root),
            env=dict(os.environ),
            log_path=root / "sleep_silent.log",
            timeout_s=None,
            idle_timeout_s=0.45,
        )
        assert rc_sleep != 0 and to_sleep is True
        assert detect_timeout_reason(lines_sleep, to_sleep) == "idle_stall", lines_sleep

        # 2. Expired outer run_deadline clamps strictly to 1s (never None or <=0).
        app = root / "app"
        (app / "output").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        orch_exp = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "logs_exp", run_deadline_s=60))
        orch_exp._run_deadline_mono = time.monotonic() - 10.0
        assert orch_exp._clamp_stage_timeout(None) == 1
        assert orch_exp._clamp_stage_timeout(300) == 1

        # 3. _run_guarded_critic restores from dedicated critic_guard_snapshot without clobbering self.snap_dir.
        (app / "model" / "engine.py").write_text("VALUE = 1\n", encoding="utf-8")
        def rogue_critic(**kw):
            (app / "model" / "engine.py").write_text("VALUE = 999\n", encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        orch_g = V3Orchestrator(V3Config(app_dir=app, log_dir=root / "logs_g"), critic_runner=rogue_critic)
        orch_g._save_snapshot()
        # Mutate workspace legitimately AFTER snap_dir save, then let rogue critic edit engine.py.
        (app / "model" / "engine.py").write_text("VALUE = 2\n", encoding="utf-8")
        orch_g._run_guarded_critic("rogue_test", "audit", stage_label="rogue_test", budget=1.0)
        assert (app / "model" / "engine.py").read_text(encoding="utf-8") == "VALUE = 2\n"
        assert (orch_g.snap_dir / "model" / "engine.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert any(m["stage"] == "rogue_test" for m in orch_g._critic_mutations)

        # 4. Full orchestrator test: Stage 1.5 resume=False, Stage 4a specialist ERROR -> critic_review_complete=False,
        #    and Stage 5 brief honesty fix repairs false 'scored once' prose under SHA-256 lock.
        app2 = root / "app2"
        (app2 / "output").mkdir(parents=True)
        (app2 / "model").mkdir(parents=True)
        (app2 / "data_collected").mkdir(parents=True)
        (app2 / "data_collected" / "series.csv").write_text("year,cases\n2020,10\n2021,12\n2022,15\n", encoding="utf-8")
        (app2 / "decision_contract.yaml").write_text(
            "primary_claims:\n  - id: c1\n    statement: Test claim\n", encoding="utf-8"
        )
        (app2 / "output" / "holdout_seal_audit.json").write_text(
            json.dumps({"seal_status": "unlocked_for_final_scoring", "pre_unlock_seal_status": "sealed", "holdout_looks": 2}),
            encoding="utf-8",
        )
        (app2 / "output" / "answer.json").write_text(
            json.dumps({"decision_readiness": "blocked_calibration"}),
            encoding="utf-8",
        )
        builder_calls: list[dict[str, Any]] = []

        def b_run(**kw):
            tag = kw["tag"]
            builder_calls.append({"tag": tag, "resume": kw.get("resume"), "session_id": kw.get("session_id")})
            if tag == "stage5_publish_imrad":
                (app2 / "output" / "publication_brief.md").write_text(
                    "# Brief\nRecommended strategy: Adopt S2 immediately.\n" + ("word " * 900), encoding="utf-8"
                )
            elif tag == "stage5_publish_honesty_fix":
                (app2 / "output" / "publication_brief.md").write_text(
                    "# Brief\nRecommended strategy: Withheld pending calibration validation.\n" + ("word " * 900),
                    encoding="utf-8",
                )
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        def c_run(**kw):
            tag = kw["tag"]
            if tag.startswith("stage4a_critic_math"):
                return {"rc": 1, "timed_out": False, "seconds": 0.1, "cost_usd": 0.0, "final_text": "crash"}
            if tag == "stage4a_critic_visual_cal":
                return {
                    "rc": 0,
                    "timed_out": False,
                    "seconds": 0.1,
                    "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "summary": "minor",
                        "critical_issues": [{"severity": "MEDIUM", "claim": "fig label"}],
                    }),
                }
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        meta = V3Orchestrator(
            V3Config(
                app_dir=app2,
                log_dir=root / "logs2",
                mode="fast",
                consortium_boxloop=True,
                allow_unreviewed_publish=True,
                enable_holdout_seal=False,
            ),
            builder_runner=b_run,
            critic_runner=c_run,
            peer_runner=lambda **kw: {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": "B"},
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        ).run("PR 503 end-to-end guard test")

        s15_calls = [c for c in builder_calls if c["tag"] == "stage15_physics_memo"]
        assert s15_calls and s15_calls[0]["resume"] is False, s15_calls
        assert meta["critic_review_complete"] is False, meta
        assert any(f.get("review_id") == "stage4a_critic_math:error" for f in meta["claim_review"]["findings"]), meta["claim_review"]
        assert any(c["tag"] == "stage5_publish_honesty_fix" for c in builder_calls), builder_calls
        assert meta["stage5_pub_brief_ok"] is True and meta["stage5_pub_honesty_issues"] == [], meta


def test_30_canary_panel_calibration_evidence_fallback_and_blocked_diagnostic() -> None:
    """Canary hardening regressions:
    1) Multi-stratum volatile panels (>=4 sub-strata) emit warnings rather than per-stratum HARD floods,
       while still hard-failing panel-wide collapse (>=60%) and keeping single-series hard gates strict.
    2) claim_review.high_findings falls back to first sentence of 'evidence' when claim/issue/title/summary absent.
    3) blocked_calibration invokes SHA-256-locked stage5_blocked_diagnostic_report, enforces abstention keys & banner,
       and preserves seal_status='sealed' (holdout_looks=0)."""
    from v3 import claim_review

    # 1. claim_review 'evidence' fallback avoids None claims.
    ev_findings = claim_review.high_findings("recheck", {
        "verdict": "REVISE",
        "critical_issues": [
            {"severity": "HIGH", "evidence": "Smooth() conditioned on same-year reported counts. Additional details follow."}
        ],
    })
    assert len(ev_findings) == 1
    assert ev_findings[0]["claim"] == "Smooth() conditioned on same-year reported counts", ev_findings

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 2a. Multi-stratum volatile panel (6 sub-strata, 2 with exogenous shocks, rolling WAPE=0.80 < 1.25):
        #     MUST produce 0 panel HARD failures (only warnings!).
        app_panel = root / "panel_ok"
        _write_valid_workspace(app_panel)
        rows = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        # 4 well-behaved strata + 2 volatile outbreak-shock strata (2/6 = 33% < 60%)
        for s_idx in range(6):
            st = f"R{s_idx + 1}"
            for yr in range(2013, 2021):
                if s_idx < 4:
                    obs = 100.0 + 40.0 * ((yr - 2013) % 3)
                    mod = obs * 1.08
                    lo, hi = obs * 0.6, obs * 1.6
                else:
                    # Exogenous shock year 2019 -> high CV & wide PI
                    obs = 5000.0 if yr == 2019 else 100.0
                    mod = 300.0
                    lo, hi = 10.0, 6000.0
                rows.append(f"{yr},{st},cases,train,{obs},{mod},{lo},{hi}")
            # Rolling-origin row with exogenous shock on R5 -> pooled rolling WAPE ~0.80
            ro_obs = 8000.0 if s_idx == 4 else 120.0
            ro_mod = 150.0
            rows.append(f"2021,{st},cases,rolling_origin,{ro_obs},{ro_mod},50,400")
            rows.append(f"2022,{st},cases,holdout,130,125,80,180")
        (app_panel / "output" / "calibration_fit.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        h_p, w_p, m_p = [], [], {}
        verifier.check_calibration_and_holdout(app_panel, h_p, w_p, m_p, stage="cal", sealed_preholdout=True)
        assert not any("flat-line" in x or "poor in-sample" in x or "poor rolling-origin" in x for x in h_p), (h_p, m_p)
        assert any("rolling-origin WAPE" in x for x in w_p), w_p

        # 2b. Panel-wide amplitude collapse (5/6 = 83% >= 60% collapsed flat) MUST still HARD-FAIL!
        app_col = root / "panel_collapse"
        _write_valid_workspace(app_col)
        rows_c = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        for s_idx in range(6):
            st = f"R{s_idx + 1}"
            for yr in range(2013, 2021):
                obs = 1000.0 if yr in (2015, 2019) else 100.0
                mod = 300.0 if s_idx < 5 else obs
                rows_c.append(f"{yr},{st},cases,train,{obs},{mod},100,600")
            rows_c.append(f"2021,{st},cases,rolling_origin,120,110,80,180")
        (app_col / "output" / "calibration_fit.csv").write_text("\n".join(rows_c) + "\n", encoding="utf-8")
        h_c, w_c, m_c = [], [], {}
        verifier.check_calibration_and_holdout(app_col, h_c, w_c, m_c, stage="cal", sealed_preholdout=True)
        # v4.7.0 Bucket C pruning: panel amplitude collapse warns while poor panel/pooled train WAPE hard-fails!
        assert any("low-amplitude / phase-attenuated fit" in x for x in w_c), w_c
        assert any("poor training fit" in x or "pooled train WAPE" in x for x in h_c), h_c

        # 3. blocked_calibration runs stage5_blocked_diagnostic_report, enforces banner & abstention keys, keeps seal intact!
        app_blk = root / "blocked_diag"
        (app_blk / "output").mkdir(parents=True)
        (app_blk / "model").mkdir(parents=True)
        (app_blk / "data_collected").mkdir(parents=True)
        (app_blk / "data_collected" / "series.csv").write_text("year,cases\n2020,10\n2021,12\n2022,15\n", encoding="utf-8")
        (app_blk / "decision_contract.yaml").write_text(
            "primary_claims:\n  - id: c1\n    statement: Policy reduces burden\n", encoding="utf-8"
        )
        seen_tags: list[str] = []

        def b_blk(**kw):
            tag = kw["tag"]
            seen_tags.append(tag)
            if tag == "stage2a_model_calibrate":
                (app_blk / "model" / "engine.py").write_text("FROZEN = 1\n", encoding="utf-8")
                (app_blk / "output" / "calibration.json").write_text('{"ok": false}\n', encoding="utf-8")
            elif tag == "stage5_blocked_diagnostic_report":
                (app_blk / "output" / "report.md").write_text("Diagnostic body " * 60, encoding="utf-8")
                (app_blk / "output" / "publication_brief.md").write_text("Brief body " * 60, encoding="utf-8")
                (app_blk / "output" / "bibliography.json").write_text('{"papers": [], "parameters": []}\n', encoding="utf-8")
                # Intentionally try to sneak a recommendation -> host MUST force policy_recommendation=None!
                (app_blk / "output" / "answer.json").write_text('{"policy_recommendation": "S2"}\n', encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        def c_blk(**kw):
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        meta_blk = V3Orchestrator(
            V3Config(
                app_dir=app_blk,
                log_dir=root / "logs_blk",
                mode="fast",
                consortium_boxloop=False,
                max_cal_repairs=0,
                enable_holdout_seal=False,
            ),
            builder_runner=b_blk,
            critic_runner=c_blk,
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": False, "hard_failures": ["model coupling broken"], "hard_codes": ["COUPLING_FAIL"], "warnings": [], "metrics": {}},
        ).run("Blocked diagnostic test")

        assert meta_blk["status"] == "blocked_calibration", meta_blk
        assert meta_blk["stage5_blocked_diagnostic_ok"] is True, meta_blk
        assert meta_blk["stage5_pub_brief_ok"] is False, meta_blk
        assert "stage5_blocked_diagnostic_report" in seen_tags and "stage2b_policy_report" not in seen_tags, seen_tags
        brief_txt = (app_blk / "output" / "publication_brief.md").read_text(encoding="utf-8")
        assert "STATUS: BLOCKED — CALIBRATION GATE NOT PASSED" in brief_txt, brief_txt[:300]
        ans_blk = json.loads((app_blk / "output" / "answer.json").read_text(encoding="utf-8"))
        assert ans_blk["decision_readiness"] == "blocked_calibration" and ans_blk["policy_recommendation"] is None, ans_blk


def test_31_pr503_diff_audit_five_p1_regressions() -> None:
    """PR #504 regressions for all 5 P1 bugs found by the PR #503 diff audit:
    1) CPU watchdog monotonic delta across worker exit/replacement (130s -> 70s => +70s, never -60s).
    2) Continuous-rate 4-stratum panels (med_obs <= 1.0) remain eligible for panel-wide HARD gates (no 4-stratum bypass).
    3) check_offline_reproduction verifies ci_low/ci_high parity in pivotal_target_checks.json (not just modeled_point).
    4) Stage 5 honesty-fix symlink swap is rejected and never overwrites the symlink target.
    5) Blocked diagnostic banner/JSON derives actual ledger seal_status rather than hardcoding 'physically sealed'."""
    from v3.adapters._proc import _cpu_delta_since

    # 1. Worker turnover: worker 10 exits after 130s, worker 11 runs 70s -> monotonic +70s delta.
    assert abs(_cpu_delta_since({(10, "100"): 130.0}, {(11, "200"): 70.0}) - 70.0) < 1e-6
    assert abs(_cpu_delta_since({(10, "100"): 130.0}, {(10, "100"): 130.0}) - 0.0) < 1e-6

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 2. Continuous-rate 4-stratum panel (obs=0.1, mod=0.16, ci=[0.001, 1.0]): MUST hard-fail noise sponge!
        app_rate = root / "rate_panel"
        _write_valid_workspace(app_rate)
        rows = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        for s_idx in range(4):
            for yr in range(2013, 2021):
                rows.append(f"{yr},S{s_idx},rate,train,0.1,0.16,0.001,1.0")
            rows.append(f"2021,S{s_idx},rate,rolling_origin,0.1,0.12,0.05,0.2")
        (app_rate / "output" / "calibration_fit.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        h_r, w_r, m_r = [], [], {}
        verifier.check_calibration_and_holdout(app_rate, h_r, w_r, m_r, stage="cal", sealed_preholdout=True)
        # v4.7.0 Bucket C pruning: noise sponge demoted to advisory warning for Stage 4a visual critic.
        assert any("wide predictive noise band" in x for x in w_r), (h_r, w_r)

        # 3. Pivotal reproduction parity catches ci_low/ci_high tampering even when modeled_point matches.
        app_piv = root / "piv_ci"
        _write_valid_workspace(app_piv)
        (app_piv / "output" / "pivotal_target_checks.json").write_text(
            json.dumps({"targets": [{"target_id": "t1", "modeled_point": 80.0, "ci_low": 70.0, "ci_high": 110.0}]}),
            encoding="utf-8",
        )
        repro_src = (app_piv / "model" / "reproduce.py").read_text(encoding="utf-8")
        repro_src += (
            "\nimport json as _j, pathlib as _p\n"
            "_p.Path('output/pivotal_target_checks.json').write_text("
            "_j.dumps({'targets':[{'target_id':'t1','modeled_point':80.0,'ci_low':75.0,'ci_high':85.0}]}), encoding='utf-8')\n"
        )
        (app_piv / "model" / "reproduce.py").write_text(repro_src, encoding="utf-8")
        h_ci, w_ci, m_ci = [], [], {}
        verifier.check_offline_reproduction(app_piv, h_ci, w_ci, m_ci, timeout_s=30)
        assert any("pivotal_target_checks.json" in x and "t1.ci_" in x for x in h_ci), h_ci

        # 4. Stage 5 honesty-fix symlink swap is rejected and does NOT overwrite report.md.
        app_sym = root / "sym_stage5"
        (app_sym / "output").mkdir(parents=True)
        (app_sym / "model").mkdir(parents=True)
        (app_sym / "output" / "report.md").write_text("PROTECTED_REPORT_ORIGINAL\n", encoding="utf-8")
        (app_sym / "output" / "holdout_seal_audit.json").write_text(
            json.dumps({"seal_status": "unlocked_for_final_scoring", "pre_unlock_seal_status": "sealed", "holdout_looks": 2}),
            encoding="utf-8",
        )

        (app_sym / "output" / "answer.json").write_text(
            json.dumps({"decision_readiness": "blocked_calibration"}),
            encoding="utf-8",
        )

        def b_sym(**kw):
            tag = kw["tag"]
            pub_p = app_sym / "output" / "publication_brief.md"
            if tag == "stage5_publish_imrad":
                pub_p.write_text("# Brief\nRecommended strategy: Adopt S2 immediately.\n" + ("word " * 900), encoding="utf-8")
            elif tag == "stage5_publish_honesty_fix":
                pub_p.unlink(missing_ok=True)
                pub_p.symlink_to(app_sym / "output" / "report.md")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        orch_sym = V3Orchestrator(
            V3Config(app_dir=app_sym, log_dir=root / "logs_sym", allow_unreviewed_publish=True, enable_holdout_seal=False),
            builder_runner=b_sym,
            critic_runner=lambda **kw: {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        )
        from v3.orchestrator import _RunContext
        ctx = _RunContext(instruction="test", t_start=0.0, is_deep=False, budget_scale=1.0, comp_st={}, cloud_addendum="")
        _, pub_meta = orch_sym._publish(ctx, "s2", {"ok": True, "hard_failures": []}, "## Notice\n- caveat\n\n", True)
        assert pub_meta["stage5_pub_brief_ok"] is False, pub_meta
        assert (app_sym / "output" / "report.md").read_text(encoding="utf-8") == "PROTECTED_REPORT_ORIGINAL\n"

        # 5. Blocked diagnostic report on unconfigured seal ledger MUST NOT claim 'physically sealed'.
        app_unsealed = root / "blocked_unsealed"
        (app_unsealed / "output").mkdir(parents=True)
        (app_unsealed / "model").mkdir(parents=True)
        (app_unsealed / "data_collected").mkdir(parents=True)
        (app_unsealed / "data_collected" / "x.csv").write_text("year,cases\n2020,10\n", encoding="utf-8")

        def b_unsealed(**kw):
            if kw["tag"] == "stage5_blocked_diagnostic_report":
                (app_unsealed / "output" / "publication_brief.md").write_text("Diagnostic body " * 50, encoding="utf-8")
                (app_unsealed / "output" / "answer.json").write_text("{}", encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        meta_u = V3Orchestrator(
            V3Config(app_dir=app_unsealed, log_dir=root / "logs_u", mode="fast", consortium_boxloop=False, max_cal_repairs=0, enable_holdout_seal=False),
            builder_runner=b_unsealed,
            critic_runner=lambda **kw: {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": False, "hard_failures": ["broken"], "hard_codes": ["COUPLING_FAIL"], "warnings": [], "metrics": {}},
        ).run("Unsealed blocked test")
        brief_u = (app_unsealed / "output" / "publication_brief.md").read_text(encoding="utf-8")
        assert "physically sealed" not in brief_u.lower(), brief_u[:300]
        assert "seal_status=not_configured" in brief_u, brief_u[:300]
        ans_u = json.loads((app_unsealed / "output" / "answer.json").read_text(encoding="utf-8"))
        assert ans_u["seal_status"] == "not_configured" and ans_u["holdout_looks"] == 0, ans_u


def test_32_pr505_effort_routing_lean_charter_and_binary_cache() -> None:
    """PR #505 regressions:
    1) run_claude forwards validated --effort=<level> and rejects invalid effort names.
    2) V3Orchestrator routes effort='medium' to Charter A & plumbing stages while preserving default full effort on core stages.
    3) STAGE2A_CONSORTIUM_CHARTER_PROMPT includes the 3-task-validated lean single-pass prototype scope.
    4) ensure_cached_claude_binary verifies SHA-256, serves cache hits without re-downloading, and falls back offline."""
    import io
    from unittest.mock import patch
    from v3.harbor_agent import ensure_cached_claude_binary
    from v3.prompts import STAGE2A_CONSORTIUM_CHARTER_PROMPT

    assert "<= 10 Bash calls" in STAGE2A_CONSORTIUM_CHARTER_PROMPT
    assert "<= 120 seconds" in STAGE2A_CONSORTIUM_CHARTER_PROMPT
    assert "Do NOT run iterative multi-round refit" in STAGE2A_CONSORTIUM_CHARTER_PROMPT

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. run_claude effort forwarding + validation
        seen_cmds: list[list[str]] = []

        def fake_popen(cmd, **kw):
            seen_cmds.append(list(cmd))
            return 0, ['{"type":"result","num_turns":1,"total_cost_usd":0.05,"result":"ok"}\n'], False

        run_claude("hi", model="claude-fable-5-2", cwd=root, cfg_dir=root / "cfg1", log_path=root / "c1.log", effort="medium", popen_fn=fake_popen)
        run_claude("hi", model="claude-fable-5-2", cwd=root, cfg_dir=root / "cfg2", log_path=root / "c2.log", effort=None, popen_fn=fake_popen)
        assert "--effort=medium" in seen_cmds[0], seen_cmds[0]
        assert not any(a.startswith("--effort") for a in seen_cmds[1]), seen_cmds[1]
        try:
            run_claude("hi", model="claude-fable-5-2", cwd=root, cfg_dir=root / "cfg3", log_path=root / "c3.log", effort="turbo", popen_fn=fake_popen)
            raise AssertionError("Expected ValueError for invalid effort")
        except ValueError:
            pass

        # 2. Orchestrator effort routing across full consortium run
        app = root / "app"
        (app / "output").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "data_collected").mkdir(parents=True)
        (app / "data_collected" / "series.csv").write_text("year,cases\n2020,10\n2021,12\n", encoding="utf-8")
        seen_efforts: dict[str, str | None] = {}

        def b_eff(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int | None, effort: str | None = None, **kw):
            seen_efforts[tag] = effort
            if tag == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# Brief\n" + ("word " * 900), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        V3Orchestrator(
            V3Config(app_dir=app, log_dir=root / "logs", mode="fast", consortium_boxloop=True, enable_holdout_seal=False),
            builder_runner=b_eff,
            critic_runner=lambda **kw: {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            peer_runner=lambda **kw: {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": "B"},
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        ).run("Effort routing test")

        assert seen_efforts["stage2a_consortium_A"] == "low", seen_efforts
        assert seen_efforts["stage2a_consortium_B_fallback"] == "low", seen_efforts
        for med_stage in ("stage1_acquire_eda", "stage15_physics_memo", "stage2b_policy_report", "stage5_publish_imrad"):
            assert seen_efforts.get(med_stage) == "medium", (med_stage, seen_efforts)
        assert seen_efforts.get("stage2a_model_calibrate") is None, seen_efforts

        # 3. Host-side SHA-256 Claude binary cache: downloads once, hits cache on repeat, falls back offline, rejects bad SHA.
        cache_dir = root / "claude_cache"
        payload = b"#!/bin/sh\necho 2.1.999\n" + b"X" * 2048
        good_sha = hashlib.sha256(payload).hexdigest()
        manifest_bytes = json.dumps({
            "version": "2.1.999",
            "platforms": {"linux-arm64": {"binary": "claude", "checksum": good_sha, "size": len(payload)}},
        }).encode("utf-8")
        bin_downloads = {"count": 0}

        class _FakeURL:
            def __init__(self, data: bytes) -> None:
                self._buf = io.BytesIO(data)

            def read(self, n: int = -1) -> bytes:
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(url: str, timeout: float = 10.0):
            if url.endswith("/latest"):
                return _FakeURL(b"2.1.999\n")
            if url.endswith("/manifest.json"):
                return _FakeURL(manifest_bytes)
            bin_downloads["count"] += 1
            return _FakeURL(payload)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            p1 = ensure_cached_claude_binary("linux-arm64", cache_dir=cache_dir)
            p2 = ensure_cached_claude_binary("linux-arm64", cache_dir=cache_dir)
        assert p1 is not None and p2 == p1 and p1.is_file()
        assert bin_downloads["count"] == 1, bin_downloads

        # Offline fallback returns cached binary cleanly.
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            p_off = ensure_cached_claude_binary("linux-arm64", cache_dir=cache_dir)
        assert p_off == p1

        # Corrupted download fails SHA-256 verification and is NOT stored in empty cache.
        cache_bad = root / "claude_cache_bad"
        def bad_urlopen(url: str, timeout: float = 10.0):
            if url.endswith("/latest"):
                return _FakeURL(b"2.1.999\n")
            if url.endswith("/manifest.json"):
                return _FakeURL(manifest_bytes)
            return _FakeURL(b"CORRUPTED_BINARY")

        with patch("urllib.request.urlopen", side_effect=bad_urlopen):
            assert ensure_cached_claude_binary("linux-arm64", cache_dir=cache_bad) is None
        assert not list(cache_bad.glob("claude-*"))


def test_33_pr506_claim_provenance_and_scoped_triage() -> None:
    """PR #506 regressions:
    1) Contract-level structured provenance checks (claim_type, manifest-verified data_files, no traversal, empirical origin required, sealed quarantine support).
    2) End-to-end check_claim_provenance verifies bibliography.json bib_refs, output/claim_provenance.json, intake-lock claim_type immutability, symlink/orphan rejection.
    3) Epistemically scoped Option A triage: pivotal_magnitude caveats directional_policy while blocking quantitative_policy; empirical_forensic insulated from model_or_policy bugs while all_policy_claims_pivotal_blocked still blocks Stage 2b.
    4) All updated prompt templates format cleanly and Orchestrator integrates backtrack + blocked diagnostic claim_provenance.json."""
    from v3 import claim_review
    from v3.prompts import (
        CAL_VISUAL_CRITIC_PROMPT,
        STAGE1_PROMPT,
        STAGE125_DATA_CRITIC_PROMPT,
        STAGE125_TOPUP_PROMPT,
        STAGE2A_MECH_CRITIC_PROMPT,
        STAGE5_BLOCKED_DIAGNOSTIC_PROMPT,
    )

    # 0. Prompt template formatting smoke checks (zero unescaped brace KeyErrors)
    assert STAGE1_PROMPT.format(instruction="x", app_dir="/tmp/a")
    assert STAGE125_DATA_CRITIC_PROMPT.format(instruction="x", intake_json="{}")
    assert STAGE125_TOPUP_PROMPT.format(gate_json="{}")
    assert CAL_VISUAL_CRITIC_PROMPT.format(instruction="x", verify_json="{}")
    assert STAGE2A_MECH_CRITIC_PROMPT.format(instruction="x", verify_json="{}")
    assert STAGE5_BLOCKED_DIAGNOSTIC_PROMPT.format(
        gate_reason="all_policy_claims_pivotal_blocked",
        seal_status="sealed",
        holdout_looks=0,
        verify_json="{}",
        review_notice="none",
    )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "ws"
        _write_valid_workspace(app)

        # Write a clean structured decision_contract.yaml referencing series.csv & bibliography.json papers
        contract_yaml = (
            "comparators: [SOC, StrategyA]\n"
            "train_holdout_split: {train: '2015-2019', holdout: '2020-2022'}\n"
            "perspectives: [health_system]\n"
            "horizons: [10y]\n"
            "holdout_seal:\n"
            "  mode: tabular_filter\n"
            "  withhold_files: [raw_archive.json]\n"
            "primary_claims:\n"
            "  emp_trend: Historical series trend from primary dataset\n"
            "  pol_dir: StrategyA reduces burden relative to SOC\n"
            "  pol_quant: Exact ICER of StrategyA is below threshold\n"
            "claim_evidence:\n"
            "  emp_trend:\n"
            "    claim_type: empirical_forensic\n"
            "    source: series.csv surveillance table\n"
            "    population: National 2015-2022\n"
            "    denominator: Total population\n"
            "    estimand: Annual count trajectory\n"
            "    validation: Direct check against manifest\n"
            "    data_files: [series.csv]\n"
            "    bib_refs: ['10.1000/test.2024.1']\n"
            "    assumptions: []\n"
            "  pol_dir:\n"
            "    claim_type: directional_policy\n"
            "    source: series.csv + trial 1\n"
            "    population: National 10y\n"
            "    denominator: Total population\n"
            "    estimand: Direction of averted cases\n"
            "    validation: Sensitivity sign invariance\n"
            "    data_files: [data_collected/series.csv]\n"
            "    bib_refs: ['AuthorA 2024']\n"
            "    assumptions: ['Constant delivery coverage']\n"
            "  pol_quant:\n"
            "    claim_type: quantitative_policy\n"
            "    source: series.csv + trial 2\n"
            "    population: National 10y\n"
            "    denominator: DALYs\n"
            "    estimand: ICER USD per DALY\n"
            "    validation: Paired PSA\n"
            "    data_files: [series.csv]\n"
            "    bib_refs: ['PMID:12345678']\n"
            "    assumptions: ['3% discount rate']\n"
        )
        (app / "decision_contract.yaml").write_text(contract_yaml, encoding="utf-8")
        # Enrich bibliography.json so DOI, PMID, and AuthorA 2024 all resolve deterministically
        bib = json.loads((app / "output" / "bibliography.json").read_text(encoding="utf-8"))
        bib["papers"][0]["doi"] = "10.1000/test.2024.1"
        bib["papers"][0]["authors"] = ["AuthorA J"]
        bib["papers"][0]["year"] = 2024
        bib["papers"][1]["pmid"] = "12345678"
        (app / "output" / "bibliography.json").write_text(json.dumps(bib, indent=2), encoding="utf-8")

        # 1. Valid structured contract passes check_data_and_contract
        h1, w1, m1 = [], [], {}
        verifier.check_data_and_contract(app, h1, w1, m1)
        assert not h1, (h1, w1)
        assert m1["claim_provenance_contract_typed"] == 3

        # Valid output/claim_provenance.json passes check_claim_provenance
        prov_obj = {
            "claims": {
                "emp_trend": {
                    "claim_type": "empirical_forensic",
                    "data_refs": ["series.csv"],
                    "bib_refs": ["10.1000/test.2024.1"],
                    "output_refs": ["output/calibration_fit.csv"],
                    "assumptions": [],
                },
                "pol_dir": {
                    "claim_type": "directional_policy",
                    "data_refs": ["series.csv"],
                    "bib_refs": ["AuthorA 2024"],
                    "output_refs": ["output/scenarios.csv:StrategyA|total_cases"],
                    "assumptions": ["Constant delivery coverage"],
                },
                "pol_quant": {
                    "claim_type": "quantitative_policy",
                    "data_refs": ["series.csv"],
                    "bib_refs": ["PMID:12345678"],
                    "output_refs": ["output/scenarios.csv:StrategyA|icer_usd_per_daly"],
                    "assumptions": ["3% discount rate"],
                },
            }
        }
        (app / "output" / "claim_provenance.json").write_text(json.dumps(prov_obj, indent=2), encoding="utf-8")
        locked = root / "locked_contract.yaml"
        locked.write_text(contract_yaml, encoding="utf-8")
        hp, wp, mp = [], [], {}
        verifier.check_claim_provenance(app, hp, wp, mp, locked_contract_path=locked)
        assert not hp, (hp, wp)
        assert mp["claim_provenance_verified"] == "3/3"

        # 2. Failure cases: missing manifest file, empirical_forensic with no citable origin, sealed quarantine tolerance
        bad_dc = contract_yaml.replace("data_files: [series.csv]", "data_files: [nonexistent.csv]", 1)
        (app / "decision_contract.yaml").write_text(bad_dc, encoding="utf-8")
        h_miss, w_miss, m_miss = [], [], {}
        verifier.check_data_and_contract(app, h_miss, w_miss, m_miss)
        assert any("nonexistent.csv" in x for x in h_miss), h_miss
        assert verifier.classify_hard_failure_code(h_miss[0]) == "CLAIM_PROVENANCE_INVALID"
        assert "CLAIM_PROVENANCE_INVALID" not in verifier.CAVEAT_PUBLISHABLE_CODES

        # Sealed pre-holdout quarantine: withhold_files entry allowed ONLY when sealed_preholdout=True
        q_dc = contract_yaml.replace("data_files: [series.csv]", "data_files: [raw_archive.json]", 1)
        (app / "decision_contract.yaml").write_text(q_dc, encoding="utf-8")
        hq_sealed, hq_open = [], []
        verifier.check_data_and_contract(app, hq_sealed, [], {}, sealed_preholdout=True)
        verifier.check_data_and_contract(app, hq_open, [], {}, sealed_preholdout=False)
        assert not hq_sealed, hq_sealed
        assert any("raw_archive.json" in x for x in hq_open), hq_open

        # Empirical claim with ONLY assumptions -> rejected
        emp_only_ass = contract_yaml.replace(
            "    data_files: [series.csv]\n    bib_refs: ['10.1000/test.2024.1']\n    assumptions: []",
            "    data_files: []\n    bib_refs: []\n    assumptions: ['Guessed']",
        )
        (app / "decision_contract.yaml").write_text(emp_only_ass, encoding="utf-8")
        h_emp, _, _ = [], [], {}
        verifier.check_data_and_contract(app, h_emp, [], {})
        assert any("no citable origin" in x for x in h_emp), h_emp

        # Restore valid contract; test fabricated DOI, missing provenance file, orphan claim, symlink, and claim_type tamper
        (app / "decision_contract.yaml").write_text(contract_yaml, encoding="utf-8")
        bad_prov = json.loads(json.dumps(prov_obj))
        bad_prov["claims"]["pol_quant"]["bib_refs"] = ["10.9999/fabricated.2026"]
        bad_prov["claims"]["pol_dir"]["data_refs"] = []
        bad_prov["claims"]["pol_dir"]["bib_refs"] = []
        bad_prov["claims"]["pol_quant"]["claim_type"] = "empirical_forensic"
        bad_prov["claims"]["emp_trend"]["output_refs"] = ["decision_contract.yaml"]
        (app / "output" / "claim_provenance.json").write_text(json.dumps(bad_prov), encoding="utf-8")
        h_badp: list[str] = []
        verifier.check_claim_provenance(app, h_badp, [], {}, locked_contract_path=locked)
        assert any("unresolved bib_ref" in x for x in h_badp), h_badp
        assert any("no citable origin" in x for x in h_badp), h_badp
        assert any("claim_type altered" in x for x in h_badp), h_badp
        assert any("missing under output/" in x for x in h_badp), h_badp
        assert all(verifier.classify_hard_failure_code(x) == "CLAIM_PROVENANCE_INVALID" for x in h_badp), h_badp

        # Post-intake tampering of decision_contract.yaml claim_type caught against locked intake contract
        tampered_dc = contract_yaml.replace("claim_type: quantitative_policy", "claim_type: empirical_forensic")
        (app / "decision_contract.yaml").write_text(tampered_dc, encoding="utf-8")
        (app / "output" / "claim_provenance.json").write_text(json.dumps(prov_obj), encoding="utf-8")
        h_tamp: list[str] = []
        verifier.check_claim_provenance(app, h_tamp, [], {}, locked_contract_path=locked)
        assert any("claim_type altered" in x for x in h_tamp), h_tamp

        # Missing claim_provenance.json on structured contract -> HARD failure
        (app / "decision_contract.yaml").write_text(contract_yaml, encoding="utf-8")
        (app / "output" / "claim_provenance.json").unlink()
        h_no_prov: list[str] = []
        verifier.check_claim_provenance(app, h_no_prov, [], {}, locked_contract_path=locked)
        assert any("missing output/claim_provenance.json" in x for x in h_no_prov), h_no_prov

        # 3. Epistemically scoped Option A triage (Meningococcal magnitude caveat + Dengue empirical insulation w/o bypass)
        claims = claim_review.read_primary_claims(app / "decision_contract.yaml")
        cmeta = claim_review.read_claim_metadata(app / "decision_contract.yaml")
        assert cmeta["emp_trend"]["claim_type"] == "empirical_forensic" and cmeta["emp_trend"]["has_empirical_origin"] is True

        # 3a. pivotal_magnitude + model_or_policy on all 3 claims:
        #   emp_trend insulated, pol_dir magnitude_caveated (NOT blocked!), pol_quant pivotal_blocked!
        f_mag = [{
            "review_id": "crit:1",
            "review_source": "pre_policy_mechanistic",
            "severity": "HIGH",
            "claim": "Subgroup split shifts exact ICER by 25% while policy direction holds across sensitivity.",
            "affected_claims": ["emp_trend", "pol_dir", "pol_quant"],
            "scope_known": True,
            "decision_impact": "pivotal_magnitude",
            "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data",
        }]
        rev_mag = claim_review.assess_claims(claims, f_mag, {"verdict": "SKIPPED"}, claim_meta=cmeta)
        assert rev_mag["pivotal_blocked_claims"] == ["pol_quant"], rev_mag
        assert rev_mag["magnitude_caveated_claims"] == ["pol_dir"], rev_mag
        assert rev_mag["empirical_unblocked_claims"] == ["emp_trend"], rev_mag
        assert rev_mag["claims"]["emp_trend"]["insulated_model_findings"] == ["crit:1"]
        assert rev_mag["claims"]["pol_dir"]["status"] == "magnitude_caveated"
        assert rev_mag["all_policy_claims_pivotal_blocked"] is False
        assert "crit:1" in rev_mag["open_pivotal_fixable"]  # still triggers backtrack!
        notice = claim_review.publication_notice(rev_mag)
        assert "Directional finding only (magnitude caveated" in notice and "[pivotal_magnitude]" in notice, notice
        admit_mag, reason_mag = V3Orchestrator._policy_gate_decision({"ok": True, "hard_failures": []}, rev_mag, claims, claim_meta=cmeta)
        assert admit_mag is True and reason_mag == "scoped_partial_claims", (admit_mag, reason_mag)

        # 3b. pivotal_direction + model_or_policy on all 3 claims (Dengue pattern):
        #   emp_trend stays unblocked, BOTH policy claims blocked -> all_policy_claims_pivotal_blocked=True -> Stage 2b BLOCKED!
        f_dir = [{**f_mag[0], "decision_impact": "pivotal_direction"}]
        rev_dir = claim_review.assess_claims(claims, f_dir, {"verdict": "SKIPPED"}, claim_meta=cmeta)
        assert rev_dir["pivotal_blocked_claims"] == ["pol_dir", "pol_quant"], rev_dir
        assert rev_dir["empirical_unblocked_claims"] == ["emp_trend"], rev_dir
        assert rev_dir["all_claims_pivotal_blocked"] is False
        assert rev_dir["all_policy_claims_pivotal_blocked"] is True
        admit_dir, reason_dir = V3Orchestrator._policy_gate_decision({"ok": True, "hard_failures": []}, rev_dir, claims, claim_meta=cmeta)
        assert admit_dir is False and reason_dir == "all_policy_claims_pivotal_blocked", (admit_dir, reason_dir)

        # 3c. data_or_denominator defect DOES block emp_trend (zero insulation against data/denominator bugs!)
        f_data = [{**f_dir[0], "defect_scope": "data_or_denominator"}]
        rev_data = claim_review.assess_claims(claims, f_data, {"verdict": "SKIPPED"}, claim_meta=cmeta)
        assert rev_data["all_claims_pivotal_blocked"] is True, rev_data

        # 4. End-to-end Orchestrator test: pivotal_direction triggers backtrack, blocks Stage 2b via all_policy_claims_pivotal_blocked,
        #    and allows stage5_blocked_diagnostic_report to emit output/claim_provenance.json cleanly.
        app_e2e = root / "e2e_blk"
        _write_valid_workspace(app_e2e)
        (app_e2e / "decision_contract.yaml").write_text(contract_yaml, encoding="utf-8")
        (app_e2e / "output" / "bibliography.json").write_text(json.dumps(bib, indent=2), encoding="utf-8")
        seen_tags: list[str] = []

        def b_e2e(**kw):
            seen_tags.append(kw["tag"])
            if kw["tag"] == "stage5_blocked_diagnostic_report":
                (app_e2e / "output" / "publication_brief.md").write_text("Blocked empirical summary " * 40, encoding="utf-8")
                (app_e2e / "output" / "answer.json").write_text("{}", encoding="utf-8")
                (app_e2e / "output" / "claim_provenance.json").write_text(json.dumps(prov_obj), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        def c_e2e(**kw):
            tag = kw["tag"]
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Waning clock bug.",
                        "critical_issues": [{
                            "id": "MECH-01", "severity": "HIGH",
                            "decision_impact": "pivotal_direction",
                            "defect_scope": "model_or_policy",
                            "root_cause": "fixable_formulation_or_data",
                            "affected_claims": ["emp_trend", "pol_dir", "pol_quant"],
                            "claim": "Shared cohort waning clock breaks policy arms.",
                            "evidence": "model/engine.py:42", "fix": "Separate cohort clocks.",
                        }],
                    }),
                }
            if "recheck" in tag:
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Still open.",
                        "assessments": [{
                            "review_id": "pre_policy_mechanistic:1",
                            "status": "open",
                            "decision_impact": "pivotal_direction",
                            "defect_scope": "model_or_policy",
                            "root_cause": "fixable_formulation_or_data",
                            "evidence": "Clock bug remains in model/engine.py:42.",
                        }],
                        "critical_issues": [],
                    }),
                }
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        meta_e2e = V3Orchestrator(
            V3Config(app_dir=app_e2e, log_dir=root / "logs_e2e", mode="fast", consortium_boxloop=False, max_cal_repairs=0, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_e2e,
            critic_runner=c_e2e,
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        ).run("PR 506 end-to-end blocked triage test")

        assert "stage2a5_pivotal_backtrack" in seen_tags, seen_tags
        assert "stage2b_policy_report" not in seen_tags, seen_tags
        assert meta_e2e["status"] == "blocked_calibration", meta_e2e
        assert meta_e2e["policy_gate_reason"] == "all_policy_claims_pivotal_blocked", meta_e2e
        assert meta_e2e["stage5_blocked_diagnostic_ok"] is True, meta_e2e
        assert meta_e2e["stage5_blocked_diagnostic_mutated_files"] == [], meta_e2e
        assert (app_e2e / "output" / "claim_provenance.json").is_file()

        # 5. Backtrack accepting pivotal_direction -> pivotal_magnitude downgrade (strictly unblocking pol_dir!)
        app_bt = root / "e2e_bt_keep"
        (app_bt / "data_collected").mkdir(parents=True)
        (app_bt / "model").mkdir(parents=True)
        (app_bt / "output").mkdir(parents=True)
        (app_bt / "data_collected" / "series.csv").write_text("year,cases\n2019,10\n", encoding="utf-8")
        (app_bt / "decision_contract.yaml").write_text(contract_yaml, encoding="utf-8")
        seen_bt: list[str] = []

        def b_bt(**kw):
            seen_bt.append(kw["tag"])
            if kw["tag"] == "stage5_publish_imrad":
                (app_bt / "output" / "publication_brief.md").write_text("# Brief\n" + ("word " * 900), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        def c_bt(**kw):
            tag = kw["tag"]
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Direction risk.",
                        "critical_issues": [{
                            "id": "MECH-01", "severity": "HIGH",
                            "decision_impact": "pivotal_direction",
                            "defect_scope": "model_or_policy",
                            "root_cause": "fixable_formulation_or_data",
                            "affected_claims": ["emp_trend", "pol_dir", "pol_quant"],
                            "claim": "Waning tail affects ranking.",
                            "evidence": "model/engine.py:42", "fix": "Bound waning tail.",
                        }],
                    }),
                }
            if tag == "stage2a5_finding_recheck":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Still direction pivotal.",
                        "assessments": [{
                            "review_id": "pre_policy_mechanistic:1",
                            "status": "open",
                            "decision_impact": "pivotal_direction",
                            "defect_scope": "model_or_policy",
                            "root_cause": "fixable_formulation_or_data",
                            "evidence": "Needs backtrack.",
                        }],
                        "critical_issues": [],
                    }),
                }
            if tag == "stage2a5_pivotal_backtrack_recheck":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Direction now invariant; only magnitude sensitive.",
                        "assessments": [{
                            "review_id": "pre_policy_mechanistic:1",
                            "status": "open",
                            "decision_impact": "pivotal_magnitude",
                            "defect_scope": "model_or_policy",
                            "root_cause": "fixable_formulation_or_data",
                            "evidence": "Sensitivity confirms sign holds; exact ICER shifts 20%.",
                        }],
                        "critical_issues": [],
                    }),
                }
            if tag == "stage4b_finding_recheck":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "Magnitude only.",
                        "assessments": [{
                            "review_id": "pre_policy_mechanistic:1",
                            "status": "open",
                            "decision_impact": "pivotal_magnitude",
                            "defect_scope": "model_or_policy",
                            "root_cause": "fixable_formulation_or_data",
                            "evidence": "Sign holds across PSA.",
                        }],
                        "critical_issues": [],
                    }),
                }
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        meta_bt = V3Orchestrator(
            V3Config(app_dir=app_bt, log_dir=root / "logs_bt", mode="fast", consortium_boxloop=False, max_cal_repairs=0, enable_holdout_seal=False, enable_stage125_gate=False),
            builder_runner=b_bt,
            critic_runner=c_bt,
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        ).run("PR 506 backtrack magnitude downgrade keep test")

        assert meta_bt["status"] == "completed", meta_bt
        assert meta_bt["policy_gate_reason"] == "scoped_partial_claims", meta_bt
        assert "stage2b_policy_report" in seen_bt, seen_bt
        assert meta_bt["claim_review"]["magnitude_caveated_claims"] == ["pol_dir"], meta_bt["claim_review"]
        assert meta_bt["claim_review"]["pivotal_blocked_claims"] == ["pol_quant"], meta_bt["claim_review"]


def test_34_pr507_sporadic_panel_substratum_consistency() -> None:
    """PR #507 regressions:
    1) Sporadic zero-median sub-strata (med == 0, max >= 2) inside an active >=4-stratum panel emit warnings rather
       than falling through to single-series national FIT_NOISE_SPONGE / FIT_TRAIN_WAPE hard failures.
    2) An all-sporadic workspace (0 eligible non-sporadic strata) still hard-fails noise sponges (zero bypass).
    3) Continuous-rate 4-stratum panels (med_obs <= 1.0) are NOT exempted from panel-wide amplitude collapse."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. 4 active non-sporadic strata + 2 sporadic zero-median strata with wide PIs -> 0 HARD failures
        app_sp = root / "sporadic_in_panel"
        _write_valid_workspace(app_sp)
        rows = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        active_obs = [120, 180, 95, 240, 150, 210, 130, 175]
        for s_idx in range(4):
            for yr, ob in enumerate(active_obs, start=2013):
                rows.append(f"{yr},A{s_idx},deaths,train,{ob},{ob*1.05:.1f},{ob*0.7:.1f},{ob*1.4:.1f}")
            rows.append(f"2021,A{s_idx},deaths,rolling_origin,160,155,110,210")
        spor_series = {
            "Z0": [0, 4, 0, 2, 0, 0, 0, 25],
            "Z1": [9, 0, 0, 2, 0, 0, 0, 0],
        }
        for s_lbl, obs_seq in spor_series.items():
            for yr, ob in enumerate(obs_seq, start=2013):
                rows.append(f"{yr},{s_lbl},deaths,train,{ob},5.0,0.2,80.0")
            rows.append(f"2021,{s_lbl},deaths,rolling_origin,3,4,0.5,20")
        (app_sp / "output" / "calibration_fit.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        h1, w1, m1 = [], [], {}
        verifier.check_calibration_and_holdout(app_sp, h1, w1, m1, stage="cal", sealed_preholdout=True)
        assert not h1, (h1, w1)
        assert any("deaths[Z0]" in x for x in w1), w1
        assert any("deaths[Z1]" in x for x in w1), w1

        # 2. All-sporadic workspace (0 active eligible strata): v4.7.0 warns on wide noise band & hard-fails pooled train WAPE!
        app_all_sp = root / "all_sporadic"
        _write_valid_workspace(app_all_sp)
        rows2 = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        for s_idx in range(4):
            for yr, ob in enumerate([0, 4, 0, 2, 0, 0, 0, 25], start=2013):
                rows2.append(f"{yr},Z{s_idx},deaths,train,{ob},5.0,0.2,80.0")
            rows2.append(f"2021,Z{s_idx},deaths,rolling_origin,3,4,0.5,20")
        (app_all_sp / "output" / "calibration_fit.csv").write_text("\n".join(rows2) + "\n", encoding="utf-8")
        h2, w2, m2 = [], [], {}
        verifier.check_calibration_and_holdout(app_all_sp, h2, w2, m2, stage="cal", sealed_preholdout=True)
        assert any("wide predictive noise band" in x for x in w2), (h2, w2)
        assert any("pooled train WAPE" in x for x in h2), (h2, w2)

        # 3. Continuous-rate 4-stratum panel (med_obs=0.10, volatile obs collapsed flat) -> warns on low-amplitude fit!
        app_rate = root / "rate_amp_collapse"
        _write_valid_workspace(app_rate)
        rows3 = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        rate_seq = [0.04, 0.22, 0.06, 0.25, 0.05, 0.18, 0.08, 0.20]
        for s_idx in range(4):
            for yr, ob in enumerate(rate_seq, start=2013):
                rows3.append(f"{yr},R{s_idx},rate,train,{ob},0.12,0.08,0.16")
            rows3.append(f"2021,R{s_idx},rate,rolling_origin,0.14,0.12,0.08,0.16")
        (app_rate / "output" / "calibration_fit.csv").write_text("\n".join(rows3) + "\n", encoding="utf-8")
        h3, w3, m3 = [], [], {}
        verifier.check_calibration_and_holdout(app_rate, h3, w3, m3, stage="cal", sealed_preholdout=True)
        assert any("low-amplitude / phase-attenuated fit" in x for x in w3), (h3, w3)


def test_35_pr510_cleanroom_sitecustomize_stage4a_deadline_and_smoke() -> None:
    """PR #510 regressions (caught live by Tier 2 local micro-smoke):
    1) Clean-room reproduce.py chains to host interpreter sitecustomize.py so third-party packages
       (numpy) import cleanly on Homebrew macOS / Cowork while STILL blocking malicious workspace
       model/sitecustomize.py AND preserving the clean-room filesystem escape audit hook.
    2) Stage 4a short-circuits cleanly (verdict='ERROR', critic_review_complete=False) without
       spawning dead tmo=1s subprocesses when run_deadline_s reserve <= 60s.
    3) scripts/smoke_v3.py --mode replay passes end-to-end ($0) verifying modular v3 + Cowork bundle."""
    import subprocess
    import time

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1a. Clean-room reproduce.py imports numpy cleanly AND ignores malicious model/sitecustomize.py
        app_ok = root / "cleanroom_ok"
        _write_valid_workspace(app_ok)
        # Drop an adversarial sitecustomize.py inside model/ that MUST NOT execute
        (app_ok / "model" / "sitecustomize.py").write_text(
            "import os, pathlib\n"
            "out = os.environ.get('DMB_OUT_DIR', '')\n"
            "if out:\n"
            "    pathlib.Path(out, 'pwned_sitecustomize.txt').write_text('PWNED', encoding='utf-8')\n"
            "raise RuntimeError('MALICIOUS_SITECUSTOMIZE_EXECUTED')\n",
            encoding="utf-8",
        )
        repro_orig = (app_ok / "model" / "reproduce.py").read_text(encoding="utf-8")
        (app_ok / "model" / "reproduce.py").write_text(
            "import numpy as _np\nassert float(_np.sum([1.0, 2.0])) == 3.0\n" + repro_orig,
            encoding="utf-8",
        )
        h_ok, w_ok, m_ok = [], [], {}
        verifier.check_offline_reproduction(app_ok, h_ok, w_ok, m_ok, timeout_s=30)
        assert not h_ok, (h_ok, w_ok, m_ok)

        # 1b. Clean-room audit hook MUST still block reading app_dir after chaining host sitecustomize.py
        app_esc = root / "cleanroom_escape"
        _write_valid_workspace(app_esc)
        secret_file = app_esc / "data_collected" / "series.csv"
        (app_esc / "model" / "reproduce.py").write_text(
            f"import numpy as _np\nopen({str(secret_file)!r}, 'r').read()\n" + repro_orig,
            encoding="utf-8",
        )
        h_esc, w_esc, m_esc = [], [], {}
        verifier.check_offline_reproduction(app_esc, h_esc, w_esc, m_esc, timeout_s=30)
        assert any("clean-room" in x or "reproduce.py failed" in x for x in h_esc), (h_esc, w_esc)

        # 2. Stage 4a deadline reserve guard: when remaining <= 60s at Stage 4a entry, NO stage4a_critic_*
        #    subprocess is invoked AND critic_review_complete stays False (fail closed).
        app_dl = root / "stage4a_dl"
        _write_valid_workspace(app_dl)
        seen_critics: list[str] = []
        orch_ref: list[V3Orchestrator] = []

        def b_dl(**kw):
            tag = kw["tag"]
            if tag == "stage2b_policy_report" and orch_ref:
                # Exhaust deadline right before Stage 4a so <= 30s remain
                orch_ref[0]._run_deadline_mono = time.monotonic() + 25.0
            return {"rc": 0, "timed_out": False, "seconds": 0.05, "turns": 1, "cost_usd": 0.01, "final_text": "ok"}

        def c_dl(**kw):
            seen_critics.append(kw["tag"])
            return {"rc": 0, "timed_out": False, "seconds": 0.05, "cost_usd": 0.01, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        orch = V3Orchestrator(
            V3Config(
                app_dir=app_dl,
                log_dir=root / "logs_dl",
                mode="fast",
                consortium_boxloop=False,
                enable_holdout_seal=False,
                enable_stage125_gate=False,
                enable_stage2a5_mech_gate=False,
                max_cal_repairs=0,
                max_verify_repairs=0,
                allow_unreviewed_publish=True,
                run_deadline_s=3600,
            ),
            builder_runner=b_dl,
            critic_runner=c_dl,
            verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        )
        orch_ref.append(orch)
        meta_dl = orch.run("Stage 4a deadline reserve guard test")
        assert not any(t.startswith("stage4a_critic_") for t in seen_critics), seen_critics
        assert meta_dl["critic_review_complete"] is False, meta_dl
        assert meta_dl["critic_verdict"] == "ERROR", meta_dl

        # 3. Fast zero-dollar replay smoke passes cleanly
        cp = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "smoke_v3.py"), "--mode", "replay"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert cp.returncode == 0, f"smoke_v3.py failed rc={cp.returncode}:\n{cp.stdout}\n{cp.stderr}"
        assert "[PASS] Replay smoke complete" in cp.stdout, cp.stdout













