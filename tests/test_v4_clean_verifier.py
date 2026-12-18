#!/usr/bin/env python3
"""Focused v4-clean verifier tests for Bug #3 pre-lock sanity gates, Bug #2 ESS distinction, and brief/schematic checks."""
from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v3_verifier import _write_valid_workspace
from v3 import verifier


def test_bug3_tail_explosion_calibration_scenarios_answer_and_fp_controls() -> None:
    """TAIL_EXPLOSION catches supercritical tails across calibration.json, scenarios.csv, and answer.json with zero FP on rare zeros."""
    assert "TAIL_EXPLOSION" in verifier.STRUCTURAL_REPAIR_CODES
    assert "TAIL_EXPLOSION" not in verifier.CAVEAT_PUBLISHABLE_CODES

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Pre-lock Stage 2a: calibration.json posterior predictive mean=7701 vs median=353 -> HARD TAIL_EXPLOSION
        a1 = base / "cal_tail"
        _write_valid_workspace(a1)
        cal = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["posterior_predictive"] = {"annual_cases": {"mean": 7701.0, "median": 353.0, "p95": 35000.0}}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_cal = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r_cal["ok"] and "TAIL_EXPLOSION" in r_cal["hard_codes"], r_cal

        # 2. scenarios.csv: mean/median > 5 & |mean-median| > 10 AND p95/median > 20 -> HARD TAIL_EXPLOSION
        a2 = base / "scen_tail"
        _write_valid_workspace(a2)
        rows = [
            {"scenario": "SOC", "metric": "total_cases", "perspective": "hs", "point": 353, "median": 353, "mean": 7701, "ci_low": 80, "ci_high": 25000},
            {"scenario": "SOC", "metric": "total_deaths", "perspective": "hs", "point": 10, "median": 10, "mean": 11, "ci_low": 5, "ci_high": 18},
            {"scenario": "StrategyA", "metric": "total_cases", "perspective": "hs", "point": 100, "median": 100, "mean": 120, "ci_low": 40, "ci_high": 2500},
            {"scenario": "StrategyA", "metric": "total_deaths", "perspective": "hs", "point": 5, "median": 5, "mean": 6, "ci_low": 2, "ci_high": 9},
        ]
        with (a2 / "output" / "scenarios.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        h2, w2, m2 = [], [], {}
        verifier.check_invariants_and_policy(a2, h2, w2, m2)
        assert any(verifier.classify_hard_failure_code(x) == "TAIL_EXPLOSION" for x in h2), h2
        assert any("7701" in x and "2500" in x for x in h2), h2

        # 3. answer.json scalar_outputs burden p95/median > 20 -> HARD TAIL_EXPLOSION
        a3 = base / "ans_tail"
        _write_valid_workspace(a3)
        ans = json.loads((a3 / "output" / "answer.json").read_text(encoding="utf-8"))
        ans["scalar_outputs"]["projected_deaths"] = {"median": 200.0, "p95": 5500.0}
        (a3 / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        h3: list[str] = []
        verifier.check_invariants_and_policy(a3, h3, [], {})
        assert any(verifier.classify_hard_failure_code(x) == "TAIL_EXPLOSION" for x in h3), h3

        # 4. False-positive controls: small zero-median mean=8 (<=10), rare-outbreak zero median with ci_high=250,
        #    moderate skew (4x mean/median, 15x p95/median), and non-burden cost metric -> 0 TAIL_EXPLOSION!
        a4 = base / "fp_ok"
        _write_valid_workspace(a4)
        cal4 = json.loads((a4 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal4["posterior_predictive"] = {
            "rare_cases": {"mean": 8.0, "median": 0.0, "p95": 35.0},
            "endemic_cases": {"mean": 400.0, "median": 100.0, "p95": 1500.0},
            "total_cost_usd": {"mean": 10000.0, "median": 500.0, "p95": 50000.0},
        }
        (a4 / "output" / "calibration.json").write_text(json.dumps(cal4), encoding="utf-8")
        r_ok = verifier.verify_workspace(a4, stage="full", run_repro=False, write_report=False)
        assert r_ok["ok"], r_ok["hard_failures"]


def test_bug3_solver_non_conservation_gate() -> None:
    """SOLVER_NON_CONSERVATION catches conservation_ok=False and relative error > 0.01 before lock."""
    assert "SOLVER_NON_CONSERVATION" in verifier.STRUCTURAL_REPAIR_CODES
    assert "SOLVER_NON_CONSERVATION" not in verifier.CAVEAT_PUBLISHABLE_CODES

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Explicit conservation_ok=False
        a1 = base / "cons_bool"
        _write_valid_workspace(a1)
        cal = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["numerical_integrity"] = {"time_discretization": "adaptive", "applicable": False, "conservation_ok": False}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r1 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r1["ok"] and "SOLVER_NON_CONSERVATION" in r1["hard_codes"], r1
        assert r1["metrics"].get("solver_conservation_ok") is False

        # 2. Relative conservation error > 0.01
        cal["numerical_integrity"] = {"time_discretization": "adaptive", "applicable": False, "conservation_rel_error": 0.025}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r2 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r2["ok"] and "SOLVER_NON_CONSERVATION" in r2["hard_codes"], r2
        assert r2["metrics"].get("solver_max_conservation_rel_error") == 0.025

        # 3. Clean conservation (error <= 0.01, conservation_ok=True) -> PASS
        cal["numerical_integrity"] = {"time_discretization": "adaptive", "applicable": False, "conservation_ok": True, "conservation_rel_error": 0.002}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r3 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert r3["ok"], r3["hard_failures"]
        assert r3["metrics"].get("solver_conservation_ok") is True


def test_bug3_negative_train_r2_csv_and_json_with_fp_controls() -> None:
    """NEGATIVE_TRAIN_R2 catches inverted primary training trajectories from CSV & JSON without false-failing aligned trends."""
    assert "NEGATIVE_TRAIN_R2" in verifier.STRUCTURAL_REPAIR_CODES
    assert "NEGATIVE_TRAIN_R2" not in verifier.CAVEAT_PUBLISHABLE_CODES

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Inverted training trajectory in calibration_fit.csv (rising obs vs falling mod, R2_ev < -0.10) -> HARD
        a1 = base / "inv_csv"
        _write_valid_workspace(a1)
        inv_rows = [
            {"period": 2015, "stratum": "national", "metric": "cases", "split": "train", "observed": 100, "modeled": 210, "ci_low": 160, "ci_high": 260},
            {"period": 2016, "stratum": "national", "metric": "cases", "split": "train", "observed": 130, "modeled": 180, "ci_low": 140, "ci_high": 220},
            {"period": 2017, "stratum": "national", "metric": "cases", "split": "train", "observed": 160, "modeled": 150, "ci_low": 110, "ci_high": 190},
            {"period": 2018, "stratum": "national", "metric": "cases", "split": "train", "observed": 190, "modeled": 120, "ci_low": 90, "ci_high": 160},
            {"period": 2019, "stratum": "national", "metric": "cases", "split": "train", "observed": 220, "modeled": 90, "ci_low": 60, "ci_high": 130},
            {"period": 2020, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 240, "modeled": 80, "ci_low": 50, "ci_high": 120},
        ]
        with (a1 / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(inv_rows[0].keys()))
            w.writeheader()
            w.writerows(inv_rows)
        r1 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r1["ok"] and "NEGATIVE_TRAIN_R2" in r1["hard_codes"], r1
        assert r1["metrics"]["train_stream_summary"]["cases"]["train_r2_ev"] < -0.10

        # 2. Reported r2_ev < -0.10 + trend_sign_ok=False in calibration.json -> HARD NEGATIVE_TRAIN_R2
        a2 = base / "inv_json"
        _write_valid_workspace(a2)
        cal2 = json.loads((a2 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal2["fit_diagnostics"] = {"primary_series": {"r2_ev": -0.45, "trend_sign_ok": False}}
        (a2 / "output" / "calibration.json").write_text(json.dumps(cal2), encoding="utf-8")
        r2 = verifier.verify_workspace(a2, stage="cal", run_repro=False, write_report=False)
        assert not r2["ok"] and "NEGATIVE_TRAIN_R2" in r2["hard_codes"], r2

        # 3. False-positive control: same-sign trend with level offset (R2_ev < -0.10 but same upward trend) -> NO NEGATIVE_TRAIN_R2
        a3 = base / "same_sign"
        _write_valid_workspace(a3)
        same_rows = [
            {"period": 2015 + i, "stratum": "national", "metric": "cases", "split": "train", "observed": 100 + 25 * i, "modeled": 70 + 18 * i, "ci_low": 50, "ci_high": 250}
            for i in range(5)
        ] + [{"period": 2020, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 225, "modeled": 160, "ci_low": 110, "ci_high": 250}]
        with (a3 / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(same_rows[0].keys()))
            w.writeheader()
            w.writerows(same_rows)
        r3 = verifier.verify_workspace(a3, stage="cal", run_repro=False, write_report=False)
        assert "NEGATIVE_TRAIN_R2" not in r3["hard_codes"], r3


def test_bug2_production_vs_synthetic_recovery_and_rolling_fold_ess() -> None:
    """Production ESS (<50 hard, 50-199 warn) separated cleanly from synthetic-recovery/rolling-fold ESS (<20/NaN hard, >=20 warn)."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Production ESS=120 (50<=ESS<200, standard mode) -> soft warning, 0 hard fails!
        a1 = base / "prod_mid"
        _write_valid_workspace(a1)
        cal = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["ess"] = 120.0
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_mid = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert r_mid["ok"], r_mid["hard_failures"]
        assert any("moderate posterior ESS=120.0" in w for w in r_mid["warnings"]), r_mid["warnings"]

        # 2. Production ESS=35 (<50) -> HARD CONV_ESS!
        cal["ess"] = 35.0
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_low = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert not r_low["ok"] and "CONV_ESS" in r_low["hard_codes"], r_low

        # 3. Synthetic-recovery ESS=28 (>=20) + rolling-fold ESS=26 (>=20) + R-hat=1.12 (<=1.20) -> soft warnings only, 0 HARD!
        cal["ess"] = 600.0
        cal["rhat_max"] = 1.12
        cal["synthetic_recovery"] = {"ess": 28.0, "rhat_max": 1.09}
        cal["rolling_origin"] = {"folds": [{"fold": "f1", "ess": 26.0, "rhat_max": 1.07}]}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_syn_ok = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert r_syn_ok["ok"], r_syn_ok["hard_failures"]
        assert r_syn_ok["metrics"].get("synthetic_recovery_min_ess") == 28.0
        assert r_syn_ok["metrics"].get("posterior_rhat_borderline") is True
        assert any("synthetic-recovery ESS=28.0" in w for w in r_syn_ok["warnings"]), r_syn_ok["warnings"]
        assert any("rolling-origin fold ESS=26.0" in w for w in r_syn_ok["warnings"]), r_syn_ok["warnings"]

        # 4. Synthetic-recovery ESS=14 (<80) & crash -> advisory warnings in v4.7.0 (Bucket C pruning)!
        cal["synthetic_recovery"] = {"ess": 14.0, "rhat_max": 1.02}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_syn_bad = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert r_syn_bad["ok"] and any("synthetic-recovery ESS=14.0" in w for w in r_syn_bad["warnings"]), r_syn_bad

        # 5. Synthetic-recovery crashed -> advisory warning!
        cal["synthetic_recovery"] = {"crashed": True, "ess": 50.0}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_syn_crash = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert r_syn_crash["ok"] and any("synthetic-recovery posterior reported crash" in w for w in r_syn_crash["warnings"]), r_syn_crash

        # 6. Rolling-fold ESS=12 (<20) -> HARD CONV_ESS!
        cal.pop("synthetic_recovery")
        cal["rolling_origin"] = {"folds": [{"fold": "f1", "ess": 12.0}]}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_fold_bad = verifier.verify_workspace(a1, stage="full", run_repro=False, write_report=False)
        assert not r_fold_bad["ok"] and "CONV_ESS" in r_fold_bad["hard_codes"], r_fold_bad


def test_scalar_aux_consistency_brief_preamble_governance_appendix_and_fig1_schematic() -> None:
    """Verify scalar_outputs vs auxiliary_outputs parity, clean publication_brief.md preamble, governance_appendix.md & Fig 1 schematic."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        _write_valid_workspace(app)

        # 1. Conflicting shared key between scalar_outputs and auxiliary_outputs -> HARD fail
        ans = json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))
        ans["auxiliary_outputs"] = {"soc_cases": 99999.0}
        (app / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        h1: list[str] = []
        verifier.check_invariants_and_policy(app, h1, [], {})
        assert any("scalar_outputs vs auxiliary_outputs" in x for x in h1), h1

        # Matching value -> PASS
        ans["auxiliary_outputs"]["soc_cases"] = 50000.0
        (app / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        h2: list[str] = []
        verifier.check_invariants_and_policy(app, h2, [], {})
        assert not h2, h2

        # 2. Dirty preamble in publication_brief.md warns + missing Fig 1 schematic warns
        (app / "output" / "publication_brief.md").write_text(
            "## Claim-Review Notice\nseal_status=unlocked\n\n# Decision Brief\nExecutive summary.\n",
            encoding="utf-8",
        )
        rep_dirty = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep_dirty["ok"], rep_dirty["hard_failures"]
        assert rep_dirty["metrics"].get("brief_clean_preamble_ok") is False
        assert rep_dirty["metrics"].get("governance_appendix_present") is False
        assert rep_dirty["metrics"].get("fig1_schematic_present") is False
        assert any("governance_appendix.md" in w for w in rep_dirty["warnings"]), rep_dirty["warnings"]
        assert any("Fig. 1 model/policy schematic" in w for w in rep_dirty["warnings"]), rep_dirty["warnings"]

        # 3. Clean publication_brief.md + separated governance_appendix.md + Fig 1 schematic -> 0 brief/schematic warnings!
        (app / "output" / "publication_brief.md").write_text(
            "# Decision Brief\n\n![Figure 1: Model and policy schematic](fig1_model_schematic.png)\n\nExecutive summary.\n",
            encoding="utf-8",
        )
        (app / "output" / "governance_appendix.md").write_text("# Governance Appendix\nseal_status=unlocked\n", encoding="utf-8")
        (app / "output" / "fig1_model_schematic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        rep_clean = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert rep_clean["ok"], rep_clean["hard_failures"]
        assert rep_clean["metrics"].get("brief_clean_preamble_ok") is True
        assert rep_clean["metrics"].get("governance_appendix_present") is True
        assert rep_clean["metrics"].get("fig1_schematic_present") is True
        assert not any("governance_appendix.md" in w or "Fig. 1 model/policy schematic" in w for w in rep_clean["warnings"]), rep_clean["warnings"]


def test_panel_wide_classification_codes() -> None:
    """Panel-wide amplitude collapse, noise sponge, and poor training fit map to specific FIT_* codes, never OTHER_HARD_FAILURE."""
    assert verifier.classify_hard_failure_code("panel-wide amplitude collapse on 'cases': 4/4 (>=60%) sub-strata collapsed flat") == "FIT_AMPLITUDE_COLLAPSE"
    assert verifier.classify_hard_failure_code("panel-wide over-inflated predictive noise sponge on 'cases': 4/4 (>=60%) sub-strata have PI >12x with WAPE >0.50") == "FIT_NOISE_SPONGE"
    assert verifier.classify_hard_failure_code("panel-wide over-inflated predictive noise on 'cases': 4/4") == "FIT_NOISE_SPONGE"
    assert verifier.classify_hard_failure_code("panel-wide poor training fit on 'cases': 4/4 (>=60%) sub-strata exceed train WAPE 0.75") == "FIT_TRAIN_WAPE"
    assert verifier.classify_hard_failure_code("catastrophic rolling-origin out-of-sample calibration on volatile panel: rolling WAPE=1.400") == "FIT_ROLLING_WAPE"


def test_prelock_sanity_and_synthetic_recovery_and_fork_invariance_alignment() -> None:
    """Verifier directly consumes calib.pre_lock_sanity_check, min_rep_ess, and extracts fork_invariance / decision_flips."""
    import numpy as np
    from v3 import claim_review
    from v3.lib import calib

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. pre_lock_sanity_check conservation failure -> SOLVER_NON_CONSERVATION
        a1 = base / "s_cons"
        _write_valid_workspace(a1)
        cal = json.loads((a1 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["pre_lock_sanity"] = calib.pre_lock_sanity_check(state_totals=np.array([1000.0, 980.0, 950.0]))
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r1 = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert not r1["ok"] and "SOLVER_NON_CONSERVATION" in r1["hard_codes"], r1
        assert r1["metrics"].get("solver_conservation_ok") is False
        assert r1["metrics"].get("solver_max_conservation_rel_error") == 0.05

        # Step-halving passed=False with clean conservation_rel_error=0.0001 must NOT false-trigger SOLVER_NON_CONSERVATION
        cal.pop("pre_lock_sanity")
        cal["numerical_integrity"] = {"time_discretization": "fixed_dt", "dt_base": 1.0, "dt_half": 0.5, "values_base": {"x": 100.0}, "values_half": {"x": 150.0}, "passed": False, "conservation_rel_error": 0.0001}
        (a1 / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r1b = verifier.verify_workspace(a1, stage="cal", run_repro=False, write_report=False)
        assert "NUM_STEP_HALVING" in r1b["hard_codes"] and "SOLVER_NON_CONSERVATION" not in r1b["hard_codes"], r1b

        # 2. pre_lock_sanity_check active_stratum_skill reversed trend -> NEGATIVE_TRAIN_R2; same-sign offset -> OK
        a2 = base / "s_r2"
        _write_valid_workspace(a2)
        cal2 = json.loads((a2 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal2["pre_lock_sanity"] = calib.pre_lock_sanity_check(
            observed=np.array([100.0, 88.0, 76.0, 64.0, 52.0]),
            modeled=np.array([100.0, 108.0, 116.0, 124.0, 132.0]),
        )
        (a2 / "output" / "calibration.json").write_text(json.dumps(cal2), encoding="utf-8")
        r2 = verifier.verify_workspace(a2, stage="cal", run_repro=False, write_report=False)
        assert not r2["ok"] and "NEGATIVE_TRAIN_R2" in r2["hard_codes"], r2

        # Same-sign level offset (negative R2 but trend_sign_reversed=False) -> NO NEGATIVE_TRAIN_R2
        cal2["pre_lock_sanity"] = calib.pre_lock_sanity_check(
            observed=np.array([100.0, 125.0, 150.0, 175.0, 200.0]),
            modeled=np.array([40.0, 65.0, 90.0, 115.0, 140.0]),
        )
        (a2 / "output" / "calibration.json").write_text(json.dumps(cal2), encoding="utf-8")
        r2_ok = verifier.verify_workspace(a2, stage="cal", run_repro=False, write_report=False)
        assert "NEGATIVE_TRAIN_R2" not in r2_ok["hard_codes"], r2_ok

        # 3. pre_lock_sanity_check tail_explosion -> TAIL_EXPLOSION; rare [0,0,0,0,1] -> OK
        a3 = base / "s_tail"
        _write_valid_workspace(a3)
        cal3 = json.loads((a3 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal3["pre_lock_sanity"] = calib.pre_lock_sanity_check(predictive_draws=np.concatenate([np.full(90, 10.0), np.full(10, 5000.0)]))
        (a3 / "output" / "calibration.json").write_text(json.dumps(cal3), encoding="utf-8")
        r3 = verifier.verify_workspace(a3, stage="cal", run_repro=False, write_report=False)
        assert not r3["ok"] and "TAIL_EXPLOSION" in r3["hard_codes"], r3

        cal3["pre_lock_sanity"] = calib.pre_lock_sanity_check(predictive_draws=np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
        (a3 / "output" / "calibration.json").write_text(json.dumps(cal3), encoding="utf-8")
        r3_ok = verifier.verify_workspace(a3, stage="cal", run_repro=False, write_report=False)
        assert r3_ok["ok"], r3_ok["hard_failures"]

        # 4. synthetic_recovery_check min_rep_ess: both 28 and 14 (<80) emit advisory warning in v4.7.0!
        a4 = base / "s_ess"
        _write_valid_workspace(a4)
        cal4 = json.loads((a4 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal4["synthetic_recovery"] = {"recovery_ok": True, "n_reps": 3, "min_rep_ess": 28.0, "parameters": {}}
        (a4 / "output" / "calibration.json").write_text(json.dumps(cal4), encoding="utf-8")
        r4_ok = verifier.verify_workspace(a4, stage="full", run_repro=False, write_report=False)
        assert r4_ok["ok"] and r4_ok["metrics"].get("synthetic_recovery_min_ess") == 28.0, r4_ok
        assert any("synthetic-recovery ESS=28.0" in w for w in r4_ok["warnings"]), r4_ok["warnings"]

        cal4["synthetic_recovery"]["min_rep_ess"] = 14.0
        (a4 / "output" / "calibration.json").write_text(json.dumps(cal4), encoding="utf-8")
        r4_warn = verifier.verify_workspace(a4, stage="full", run_repro=False, write_report=False)
        assert r4_warn["ok"] and any("synthetic-recovery ESS=14.0" in w for w in r4_warn["warnings"]), r4_warn

        # 5. fork_invariance / decision_flips extracted from calibration.json + sensitivity.json -> claim_review compatible
        a5 = base / "s_fork"
        _write_valid_workspace(a5)
        cal5 = json.loads((a5 / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal5["fork_invariance"] = {"claim_dir": {"direction_invariant": True, "magnitude_sensitive": True}}
        (a5 / "output" / "calibration.json").write_text(json.dumps(cal5), encoding="utf-8")
        sens5 = json.loads((a5 / "output" / "sensitivity.json").read_text(encoding="utf-8"))
        sens5["decision_flips"] = {"claim_flip": True, "claim_safe": False}
        sens5["mechanism_forks"] = {"unanimous_fork_concordance": False}
        (a5 / "output" / "sensitivity.json").write_text(json.dumps(sens5), encoding="utf-8")
        r5 = verifier.verify_workspace(a5, stage="full", run_repro=False, write_report=False)
        fi = r5["metrics"].get("fork_invariance")
        assert isinstance(fi, dict) and fi.get("flipped") is True, fi
        val_fi = claim_review.validate_fork_invariance(fi)
        assert val_fi["claim_dir"]["direction_invariant"] is True and val_fi["claim_dir"]["magnitude_sensitive"] is True
        assert val_fi["claim_flip"]["flipped"] is True and val_fi["claim_safe"]["flipped"] is False
        assert val_fi["__study__"]["flipped"] is True


def test_tail_explosion_false_positive_controls_and_true_positives() -> None:
    """Signed incremental, near-elimination, low-prevalence, and zero-median rare events produce 0 FP; supercritical tails fail."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        a_fp = base / "fp_scen"
        _write_valid_workspace(a_fp)
        rows = [
            {"scenario": "StrategyA", "metric": "incremental_cases", "perspective": "hs", "point": 1.0, "median": 1.0, "mean": 2.0, "ci_low": -25.0, "ci_high": 27.0},
            {"scenario": "StrategyA", "metric": "total_deaths", "perspective": "hs", "point": 0.2, "median": 0.2, "mean": 1.5, "ci_low": 0.0, "ci_high": 6.0},
            {"scenario": "StrategyA", "metric": "prevalence", "perspective": "hs", "point": 0.0005, "median": 0.0005, "mean": 0.004, "ci_low": 0.0001, "ci_high": 0.015},
            {"scenario": "SOC", "metric": "rare_outbreak_cases", "perspective": "hs", "point": 16.0, "median": 0.0, "mean": 16.0, "ci_low": 0.0, "ci_high": 160.0},
            {"scenario": "StrategyA", "metric": "cases_averted", "perspective": "hs", "point": 50.0, "median": 50.0, "mean": 400.0, "ci_low": 5.0, "ci_high": 1500.0},
            {"scenario": "StrategyA", "metric": "budget_savings_usd", "perspective": "hs", "point": 100.0, "median": 100.0, "mean": 900.0, "ci_low": 10.0, "ci_high": 3000.0},
            {"scenario": "SOC", "metric": "total_cases", "perspective": "hs", "point": 100.0, "median": 100.0, "mean": 110.0, "ci_low": 60.0, "ci_high": 180.0},
        ]
        with (a_fp / "output" / "scenarios.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        cal = json.loads((a_fp / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["posterior_predictive"] = {
            "incremental_cases": {"point": 1.0, "ci_low": -25.0, "ci_high": 27.0},
            "near_elim_deaths": {"point": 0.2, "median": 0.2, "ci_high": 6.0},
            "low_prevalence": {"point": 0.0005, "median": 0.0005, "p95": 0.015},
            "rare_zero_med_cases": {"mean": 16.0, "median": 0.0, "p95": 160.0},
        }
        (a_fp / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        h_fp: list[str] = []
        verifier.check_invariants_and_policy(a_fp, h_fp, [], {})
        assert not any(verifier.classify_hard_failure_code(x) == "TAIL_EXPLOSION" for x in h_fp), h_fp
        r_fp = verifier.verify_workspace(a_fp, stage="cal", run_repro=False, write_report=False)
        assert "TAIL_EXPLOSION" not in r_fp["hard_codes"], r_fp

        # True supercritical tail: p95=8000, med=350 -> MUST trigger TAIL_EXPLOSION
        a_tp = base / "tp_scen"
        _write_valid_workspace(a_tp)
        tp_rows = [
            {"scenario": "SOC", "metric": "total_cases", "perspective": "hs", "point": 350.0, "median": 350.0, "mean": 400.0, "ci_low": 100.0, "ci_high": 8000.0},
            {"scenario": "SOC", "metric": "total_deaths", "perspective": "hs", "point": 10.0, "median": 10.0, "mean": 11.0, "ci_low": 5.0, "ci_high": 18.0},
            {"scenario": "StrategyA", "metric": "total_cases", "perspective": "hs", "point": 353.0, "median": 353.0, "mean": 7701.0, "ci_low": 80.0, "ci_high": 20000.0},
            {"scenario": "StrategyA", "metric": "total_deaths", "perspective": "hs", "point": 8.0, "median": 8.0, "mean": 9.0, "ci_low": 4.0, "ci_high": 14.0},
        ]
        with (a_tp / "output" / "scenarios.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tp_rows[0].keys()))
            w.writeheader()
            w.writerows(tp_rows)
        h_tp: list[str] = []
        verifier.check_invariants_and_policy(a_tp, h_tp, [], {})
        assert any(verifier.classify_hard_failure_code(x) == "TAIL_EXPLOSION" for x in h_tp), h_tp
        assert any("8000" in x and "7701" in x for x in h_tp), h_tp


def test_calibration_ess_scanner_ignores_historical_diagnostic_attempts() -> None:
    """Bonus fix #1: Historical/diagnostic attempt containers (convergence_diagnosis.attempts, pilot_runs, etc.)
    with low ESS do NOT fail CONV_ESS when production ESS passes, while real low production ESS still hard-fails."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        app = base / "hist_ess"
        _write_valid_workspace(app)
        cal = json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["ess"] = 620.0
        cal["sampler"] = {
            "method": "tempered_smc",
            "ess": 620.0,
            "rhat_max": 1.01,
            "convergence_diagnosis": {
                "finding": "Earlier pilot attempts collapsed before switching proposal",
                "attempts": [
                    {"look": 1, "method": "pilot_is", "ess": 13.6, "status": "superseded"},
                    {"look": 2, "method": "pilot_pmc", "ess": 2.6, "ess_by_fit": {"hyp_1": 2.6}, "status": "superseded"},
                    {"look": 3, "method": "tempered_smc", "ess": 620.0, "status": "production"},
                ],
            },
            "pilot_runs": [{"ess": 4.2, "rhat_max": 2.4}],
            "prior_attempts": [{"ess": 1.8}],
            "failed_attempts": [{"ess": 0.9}],
            "rejected_attempts": [{"ess": 3.1}],
        }
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        res_ok = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert res_ok["ok"], res_ok["hard_failures"]
        assert res_ok["metrics"].get("posterior_ess") == 620.0

        # Real low production ESS still strictly triggers CONV_ESS even if historical attempts had high ESS!
        cal["ess"] = 18.0
        cal["sampler"]["ess"] = 18.0
        cal["sampler"]["convergence_diagnosis"]["attempts"] = [{"look": 1, "ess": 900.0, "status": "superseded"}]
        (app / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        res_bad = verifier.verify_workspace(app, stage="full", run_repro=False, write_report=False)
        assert not res_bad["ok"] and "CONV_ESS" in res_bad["hard_codes"], res_bad


def test_bonus_fix1_anti_laundering_core_blocks_minor_only_ess_and_historical_tail_safety() -> None:
    """Core production blocks & minor-only ESS still hard-fail; historical attempts with bad ESS/tail pass."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Legitimate historical attempts[2].ess=2.6 + explosive historical tail with healthy prod ess=820 -> PASS
        a_ok = base / "hist_ok"
        _write_valid_workspace(a_ok)
        cal = json.loads((a_ok / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal["ess"] = 820.0
        cal["sampler"] = {
            "method": "tempered_smc",
            "ess": 820.0,
            "rhat_max": 1.01,
            "convergence_diagnosis": {
                "attempts": [
                    {"look": 1, "ess": 12.0, "status": "superseded"},
                    {"look": 2, "ess": 5.5, "status": "rejected"},
                    {
                        "look": 3,
                        "ess": 2.6,
                        "status": "failed_attempt",
                        "posterior_predictive": {"annual_cases": {"mean": 9000.0, "median": 100.0, "p95": 40000.0}},
                        "tail_explosion": {"passed": False, "max_mean_over_median": 90.0},
                    },
                ],
            },
        }
        cal["attempts"] = [
            {"status": "superseded", "annual_cases": {"mean": 8500.0, "median": 100.0, "p95": 35000.0}},
        ]
        cal["fit_runs"] = [
            {"status": "failed_attempt", "annual_cases": {"mean": 7500.0, "median": 100.0, "p95": 30000.0}},
        ]
        (a_ok / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        r_ok = verifier.verify_workspace(a_ok, stage="full", run_repro=False, write_report=False)
        assert r_ok["ok"], r_ok["hard_failures"]
        assert "TAIL_EXPLOSION" not in r_ok["hard_codes"] and "CONV_ESS" not in r_ok["hard_codes"]
        assert r_ok["metrics"].get("posterior_ess") == 820.0

        # 2. sampler: {status: "superseded", ess: 4.0} MUST STILL HARD-FAIL CONV_ESS
        a_s = base / "core_sampler"
        _write_valid_workspace(a_s)
        cal_s = json.loads((a_s / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal_s["ess"] = 820.0
        cal_s["sampler"] = {"status": "superseded", "ess": 4.0}
        (a_s / "output" / "calibration.json").write_text(json.dumps(cal_s), encoding="utf-8")
        r_s = verifier.verify_workspace(a_s, stage="full", run_repro=False, write_report=False)
        assert not r_s["ok"] and "CONV_ESS" in r_s["hard_codes"], r_s

        # 3. hypotheses.h2.sampler: {status: "superseded", ess: 3.0} MUST STILL HARD-FAIL CONV_ESS
        a_h = base / "hyp_sampler"
        _write_valid_workspace(a_h)
        cal_h = json.loads((a_h / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal_h["ensemble_stacking"] = {"weights": {"h1": 0.5, "h2": 0.5}}
        cal_h["hypotheses"] = {
            "h1": {"ess": 700.0, "rhat_max": 1.01},
            "h2": {"sampler": {"status": "superseded", "ess": 3.0}, "rhat_max": 1.01},
        }
        (a_h / "output" / "calibration.json").write_text(json.dumps(cal_h), encoding="utf-8")
        r_h = verifier.verify_workspace(a_h, stage="full", run_repro=False, write_report=False)
        assert not r_h["ok"] and "CONV_ESS" in r_h["hard_codes"], r_h

        # 4. pre_lock_sanity: {status: "superseded", conservation_ok: False} MUST STILL HARD-FAIL SOLVER_NON_CONSERVATION
        a_c = base / "core_cons"
        _write_valid_workspace(a_c)
        cal_c = json.loads((a_c / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal_c["pre_lock_sanity"] = {"status": "superseded", "conservation_ok": False}
        (a_c / "output" / "calibration.json").write_text(json.dumps(cal_c), encoding="utf-8")
        r_c = verifier.verify_workspace(a_c, stage="cal", run_repro=False, write_report=False)
        assert not r_c["ok"] and "SOLVER_NON_CONSERVATION" in r_c["hard_codes"], r_c

        # 5. Minor-only ESS (active_ess empty, only w<=0.05 hypothesis reports ESS) MUST HARD-FAIL CONV_ESS
        a_m = base / "minor_only"
        _write_valid_workspace(a_m)
        cal_m = json.loads((a_m / "output" / "calibration.json").read_text(encoding="utf-8"))
        cal_m.pop("ess", None)
        cal_m["sampler"] = {"method": "smc"}
        cal_m["ensemble_stacking"] = {"weights": {"h1": 0.96, "h2": 0.04}}
        cal_m["hypotheses"] = {"h1": {"rhat_max": 1.01}, "h2": {"ess": 400.0, "rhat_max": 1.01}}
        (a_m / "output" / "calibration.json").write_text(json.dumps(cal_m), encoding="utf-8")
        r_m = verifier.verify_workspace(a_m, stage="full", run_repro=False, write_report=False)
        assert not r_m["ok"] and "CONV_ESS" in r_m["hard_codes"], r_m


def test_v44_stochastic_phase_jitter_and_scale_invariant_rolling_skill_gates() -> None:
    """v4.4 verifier gates:
    1) Stochastic peak-timing attenuation (mod_cv/obs_cv >= 0.35 and 95% PI upper peak_ratio >= 0.70) warns instead of hard-failing,
       while truly damped flat-line models (low mod_cv/obs_cv OR flat ci_high) STILL hard-fail FIT_AMPLITUDE_COLLAPSE.
    2) Volatile multi-order-of-magnitude regimes (dynamic range >= 10x) beating host-computed carry-forward persistence by >=20%
       warn between 0.75 and 1.25 instead of hard-failing, while unskilled models failing persistence skill STILL hard-fail FIT_ROLLING_WAPE.
    """
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1a. Stochastic phase jitter -> warns, 0 hard failures
        a_jit = base / "jit"
        (a_jit / "output").mkdir(parents=True)
        (a_jit / "output" / "calibration.json").write_text(json.dumps({
            "sampler": {"method": "tempered_smc_amis", "ess": 700.0, "rhat_max": 1.01},
            "identifiability": {"n_free_params": 2, "n_train_obs": 12},
            "external_benchmarks": [{"name": "b1", "passed": True}],
        }), encoding="utf-8")
        # Volatile monthly-like outbreak peaking at 1000; phase-jittered pointwise median peaks at 300 (peak_ratio=0.30 < 0.35)
        # with train WAPE < 0.55, mod_cv/obs_cv >= 0.35 and ci_high reaching 1200 (peak_hi_ratio=1.20)
        obs_j = [120, 140, 200, 320, 1000, 450, 260, 180, 140, 120, 130, 125]
        mod_j = [120, 145, 210, 280, 300, 290, 240, 175, 140, 125, 130, 125]
        hi_j = [260, 300, 500, 800, 1200, 950, 600, 380, 300, 260, 280, 270]
        rows_j = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        for i, (o, m, h) in enumerate(zip(obs_j, mod_j, hi_j), 1):
            rows_j.append(f"{i},all,cases,train,{o},{m},{max(1.0, m*0.2)},{h}")
        (a_jit / "output" / "calibration_fit.csv").write_text("\n".join(rows_j) + "\n", encoding="utf-8")
        h_j, w_j, _ = [], [], {}
        verifier.check_calibration_and_holdout(a_jit, h_j, w_j, {}, sealed_preholdout=True, stage="cal")
        assert h_j == [], h_j
        assert any("low-amplitude / phase-attenuated fit" in w for w in w_j), w_j

        # 1b. Truly flat deterministic model: in v4.7.0 amplitude collapse emits a warning while
        #     poor pooled/per-stream WAPE (>0.65) still hard-fails FIT_TRAIN_WAPE / FIT_POOLED_TRAIN_WAPE!
        rows_flat = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        for i, o in enumerate(obs_j, 1):
            rows_flat.append(f"{i},all,cases,train,{o},150,100,250")
        (a_jit / "output" / "calibration_fit.csv").write_text("\n".join(rows_flat) + "\n", encoding="utf-8")
        h_f, w_f, _ = [], [], {}
        verifier.check_calibration_and_holdout(a_jit, h_f, w_f, {}, sealed_preholdout=True, stage="cal")
        assert any("low-amplitude / phase-attenuated fit" in w for w in w_f), w_f

        # 2a. Volatile 2-stratum crash regime beating host carry-forward persistence by >20% -> warns (0.85 <= 1.25)
        a_vol = base / "vol"
        (a_vol / "output").mkdir(parents=True)
        (a_vol / "output" / "calibration.json").write_text(json.dumps({
            "sampler": {"method": "tempered_smc_amis", "ess": 900.0, "rhat_max": 1.01},
            "identifiability": {"n_free_params": 2, "n_train_obs": 16},
            "external_benchmarks": [{"name": "b1", "passed": True}],
        }), encoding="utf-8")
        tr_lines = [
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
            "2016,sA,cases,train,20,22,10,40", "2017,sA,cases,train,10,12,5,25", "2018,sA,cases,train,12,14,6,30",
            "2019,sA,cases,train,150,145,80,220", "2020,sA,cases,train,85,80,40,140", "2021,sA,cases,train,1,4,0,15", "2022,sA,cases,train,20,22,5,60",
            "2016,sB,cases,train,15,16,7,30", "2017,sB,cases,train,14,15,6,28", "2018,sB,cases,train,21,20,10,40",
            "2019,sB,cases,train,30,32,15,60", "2020,sB,cases,train,55,50,25,95", "2021,sB,cases,train,4,6,1,18", "2022,sB,cases,train,2,5,0,16",
        ]
        # Rolling folds: host carry-forward WAPE = ~1.55; model achieves WAPE ~0.87 (beating persistence by ~44%) with 0% zero-collapse
        ro_good = [
            "2019,sA,cases,rolling_fold1,150,55,20,180", "2020,sA,cases,rolling_fold1,85,45,15,150",
            "2019,sB,cases,rolling_fold1,30,22,10,60", "2020,sB,cases,rolling_fold1,55,20,8,70",
            "2020,sA,cases,rolling_fold2,85,68,30,130", "2021,sA,cases,rolling_fold2,1,5,0,20",
            "2020,sB,cases,rolling_fold2,55,25,10,80", "2021,sB,cases,rolling_fold2,4,3,0,15",
            "2021,sA,cases,rolling_fold3,1,32,2,90", "2022,sA,cases,rolling_fold3,20,78,10,160",
            "2021,sB,cases,rolling_fold3,4,28,2,80", "2022,sB,cases,rolling_fold3,2,50,5,120",
        ]
        (a_vol / "output" / "calibration_fit.csv").write_text("\n".join(tr_lines + ro_good) + "\n", encoding="utf-8")
        h_vg, w_vg, m_vg = [], [], {}
        verifier.check_calibration_and_holdout(a_vol, h_vg, w_vg, m_vg, sealed_preholdout=True, stage="cal")
        assert h_vg == [], h_vg
        assert m_vg.get("rolling_origin_host_persistence_wape", 0) > 1.3 and any("beating host carry-forward persistence" in w for w in w_vg), (m_vg, w_vg)

        # 2b. Unskilled model (WAPE > 0.80 * host_persistence or > 1.25) MUST STILL hard-fail FIT_ROLLING_WAPE
        ro_bad = [
            "2019,sA,cases,rolling_fold1,150,15,5,40", "2020,sA,cases,rolling_fold1,85,15,5,40",
            "2019,sB,cases,rolling_fold1,30,20,5,50", "2020,sB,cases,rolling_fold1,55,20,5,50",
            "2020,sA,cases,rolling_fold2,85,150,50,250", "2021,sA,cases,rolling_fold2,1,150,50,250",
            "2020,sB,cases,rolling_fold2,55,30,10,70", "2021,sB,cases,rolling_fold2,4,30,10,70",
            "2021,sA,cases,rolling_fold3,1,85,20,160", "2022,sA,cases,rolling_fold3,20,85,20,160",
            "2021,sB,cases,rolling_fold3,4,55,15,120", "2022,sB,cases,rolling_fold3,2,55,15,120",
        ]
        (a_vol / "output" / "calibration_fit.csv").write_text("\n".join(tr_lines + ro_bad) + "\n", encoding="utf-8")
        h_vb, w_vb, _ = [], [], {}
        verifier.check_calibration_and_holdout(a_vol, h_vb, w_vb, {}, sealed_preholdout=True, stage="cal")
        assert any(verifier.classify_hard_failure_code(x) == "FIT_ROLLING_WAPE" for x in h_vb), h_vb


def test_expanded_zero_domain_literals_in_verifier() -> None:
    """Strictly enforce zero disease/pathogen/country/task literals across v3/verifier.py and v3/_verifier/*.py."""
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|nirsevimab|"
        r"palivizumab|rsv|rsvpref|tak-?003|m72|pertussis|meningococcal|cholera|polio|hpv|hiv|"
        r"amr|nigeria|ethiopia|pakistan|brazil|colombia|kenya|india|bangladesh|uganda)\b",
        re.I,
    )
    for fp in [REPO_ROOT / "v3" / "verifier.py"] + sorted((REPO_ROOT / "v3" / "_verifier").glob("*.py")):
        m = forbidden.search(fp.read_text(encoding="utf-8"))
        assert m is None, f"Forbidden domain literal {m.group(0)!r} in {fp.relative_to(REPO_ROOT)}"
