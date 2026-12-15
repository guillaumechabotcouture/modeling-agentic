#!/usr/bin/env python3
"""Unit tests for v4.2 Consortium Scorer fixes, Readiness Gate, Upfront Experimentation Lab, and --stop-after."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import cli
from v3.consortium import (
    _extract_benchmark_summary,
    _extract_step_halving_failure,
    _parse_lab_hypotheses,
    _parse_period_float,
    _probe_improved_enough,
    _score_single_prototype,
    check_lab_probe_hygiene,
    evaluate_bakeoff_readiness,
    evaluate_lab_readiness,
    prepare_lab_probe_workspace,
    run_consortium_and_autopsy,
    run_upfront_lab,
    score_consortium_prototypes,
)
from v3.orchestrator import V3Config, V3Orchestrator
from v3.prompts import (
    STAGE2A_AUTOPSY_LAB_PLAN_INSTRUCTION,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_BOXLOOP_V2_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
    STAGE2A_UPFRONT_LAB_PROMPT,
    STAGE5_BLOCKED_DIAGNOSTIC_PROMPT,
)
from v3.snapshots import _to_float_safe


_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


def _write_proto(
    work_dir: Path,
    rows: list[str],
    diag: dict[str, Any],
    *,
    code: str = "def simulate(x):\n    return x\n" * 12,
    write_png: bool = True,
) -> None:
    (work_dir / "model").mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(parents=True, exist_ok=True)
    (work_dir / "model" / "prototype_engine.py").write_text(code, encoding="utf-8")
    (work_dir / "output" / "prototype_fit.csv").write_text(
        "split,period,metric,stratum,observed,modeled,ci_low,ci_high\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    (work_dir / "output" / "prototype_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    if write_png:
        (work_dir / "output" / "fit_diagnostic.png").write_bytes(_TINY_PNG)


def test_live_sanitized_fixtures_readiness_and_zero_false_noise_sponge() -> None:
    """Replay exact sanitized schemas from 5 live benchmark bake-offs:
    1. Dual-failure vector fixture -> needs_upfront_lab=True, 0 false noise_sponge on unfiltered A.
    2. Clean regime-collapsed fixture -> needs_upfront_lab=False, 0 false noise_sponge on unfiltered A.
    3. Clean high-R2 control fixture -> needs_upfront_lab=False, 0 false noise_sponge.
    4. Oscillatory collapse fixture -> needs_upfront_lab=True (neg R2, persistence, amplitude, benchmark <0.50).
    5. Stochastic explosion fixture -> needs_upfront_lab=True (damping_masked on A, amplitude/persistence on B).
    """
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # Fixture 1 (sanitized schema from dual-failure vector trial e4a2):
        # A: unfiltered (no conditioned_train_wape, filtering_used omitted), free_run_train_r2=-1.3296,
        #    mixed-stream CSV train_wape~0.246 vs free_run_train_wape=0.4978, rolling loses to persistence,
        #    numerics.step_halving max_rel_diff=0.204 > 0.10.
        # B: free_run_train_r2=-0.5165, benchmark_pass_rate=0.4286 (12/28), date-window periods.
        f1_a, f1_b = root / "f1_A", root / "f1_B"
        rows_f1_a = [
            "train,2012,survey_prev,region_1,31.8,14.2,10.0,25.0",
            "train,2015,survey_prev,region_1,38.4,12.3,8.0,22.0",
            "train,2017,survey_prev,region_1,17.3,15.4,10.0,24.0",
            "train,2015,incidence_rate,region_1,420.0,410.0,350.0,470.0",
            "train,2016,incidence_rate,region_1,440.0,435.0,370.0,495.0",
            "rolling_fold1,2019,survey_prev,region_1,20.5,34.5,24.0,48.0",
            "rolling_fold2,2021,survey_prev,region_1,25.2,41.7,30.0,55.0",
        ]
        diag_f1_a = {
            "charter": "A",
            "free_run_train_wape": 0.4978,
            "free_run_train_r2": -1.3296,
            "free_run_amplitude_ratio": 3.5233,
            "obs_amplitude_ratio": 3.0481,
            "filtered_train_r2": None,
            "rolling_origin_wape": 0.4202,
            "benchmark_pass_rate": 0.72,
            "regime_contrast_collapsed": True,
            "fit": {"free_run_audit": {"free_run": {"r2": -1.3296, "wape": 0.4978}, "damping_masked": False}},
            "benchmarks": [{"id": f"b{i}", "passed": i < 18} for i in range(25)],
            "numerics": {"step_halving": {"passed": False, "max_rel_diff": 0.204124, "rtol": 0.05}},
            "gate_summary": {"conservation": "pass"},
        }
        rows_f1_b = [
            "train,2012-03..2012-06,survey_prev,region_1,31.8,22.0,15.0,30.0",
            "train,2015-10..2016-02,survey_prev,region_1,38.4,24.0,16.0,32.0",
            "train,2017-10..2017-12,survey_prev,region_1,17.3,29.0,20.0,38.0",
            "rolling_fold1,2019-06..2019-09,survey_prev,region_1,20.5,35.0,25.0,45.0",
            "rolling_fold2,2021-05..2021-08,survey_prev,region_1,25.2,40.0,28.0,52.0",
        ]
        diag_f1_b = {
            "charter": "B",
            "free_run_train_wape": 0.4243,
            "free_run_train_r2": -0.5165,
            "free_run_amplitude_ratio": None,
            "obs_amplitude_ratio": None,
            "filtered_train_r2": None,
            "rolling_origin_wape": 0.6908,
            "benchmark_pass_rate": 0.42857,
            "benchmarks": [{"id": f"b{i}", "passed": i < 12} for i in range(28)],
            "train_by_stream": {"s1": {"n": 9}, "s2": {"n": 4}, "s3": {"n": 8}, "s4": {"n": 8}},
            "regime_contrast_collapsed": True,
            "process_ensemble": {"mass_or_nonnegativity_failed_steps": 0},
        }
        _write_proto(f1_a, rows_f1_a, diag_f1_a)
        _write_proto(f1_b, rows_f1_b, diag_f1_b)
        bo1 = score_consortium_prototypes(f1_a, f1_b)
        assert bo1["A"]["noise_sponge_collapse"] is False, bo1["A"]
        assert bo1["A"]["eligible_winner"] is False and bo1["A"]["ready_for_calibration"] is False
        assert any("negative_free_run_train_r2" in r for r in bo1["A"]["readiness_failures"])
        assert any("rolling_loses_to_persistence" in r for r in bo1["A"]["readiness_failures"])
        assert any("step_halving_nonconvergence" in r for r in bo1["A"]["readiness_failures"])
        assert bo1["B"]["eligible_winner"] is False and bo1["B"]["ready_for_calibration"] is False
        assert any("negative_free_run_train_r2" in r for r in bo1["B"]["readiness_failures"])
        assert any("low_benchmark_pass_rate" in r for r in bo1["B"]["readiness_failures"])
        assert bo1["B"]["pre_holdout_metrics"]["rolling_beats_persistence"] is False  # date-window parser works!
        assert bo1["needs_upfront_lab"] is True
        assert bo1["bakeoff_recommendation"]["recommended_charter"] == "NEITHER_REPLACE_SKELETON"

        # Fixture 2 (sanitized schema from clean trial 923c with regime_contrast_collapsed=True):
        # A: unfiltered (filtering_used=False), mixed-unit CSV (incidence~1200 + 1-VE~0.04 => huge CSV amp spread),
        #    reported free_run_train_wape=0.4878 vs CSV train_wape~0.050 -> MUST NOT trigger false noise_sponge!
        #    free_run_train_r2=0.7984, free_run_amplitude_ratio=4.50 vs obs=9.02 (0.499 >= 0.35), bench=12/13=0.923.
        # B: dict amplitude ratios, bench=1.0, regime_contrast_collapsed=True.
        f2_a, f2_b = root / "f2_A", root / "f2_B"
        rows_f2 = [
            "train,1,incidence_per_100k,tier_med,52.0,52.0,45.0,60.0",
            "train,2,incidence_per_100k,tier_high,214.0,214.1,190.0,240.0",
            "train,3,incidence_per_100k,tier_vhigh,1250.0,1213.0,1100.0,1360.0",
            "train,1,one_minus_ve,cohort_1,0.04,0.05,0.02,0.10",
            "train,2,one_minus_ve,cohort_2,0.20,0.22,0.12,0.32",
            "rolling_fold1,4,one_minus_ve,cohort_1,0.23,0.26,0.10,0.40",
        ]
        diag_f2_a = {
            "charter": "A",
            "free_run_train_wape": 0.4878,
            "free_run_train_r2": 0.7984,
            "free_run_amplitude_ratio": 4.50,
            "obs_amplitude_ratio": 9.02,
            "filtered_train_r2": 0.7984,
            "filtering_used": False,
            "rolling_origin_wape": 0.297,
            "benchmark_pass_rate": 0.9231,
            "regime_contrast_collapsed": True,
            "external_benchmarks": [{"id": f"eb{i}", "passed": i < 12} for i in range(13)],
            "step_halving": {"max_rel_diff": 0.0078, "pass_lt_1pct": True},
            "library_checks": {"free_run_vs_filtered_audit": {"damping_masked": False, "free_run": {"wape": 0.4673, "r2": 0.7984}}},
        }
        diag_f2_b = {
            "charter": "B",
            "free_run_train_wape": 0.1025,
            "free_run_train_r2": 0.7355,
            "free_run_amplitude_ratio": {"low": 3.80, "mid": 3.78, "high": 3.59},
            "obs_amplitude_ratio": {"low": 10.31, "mid": 3.76, "high": 5.75},
            "filtered_train_r2": None,
            "rolling_origin_wape": {"f1": 0.50, "f2": 0.33},
            "benchmark_pass_rate": 1.0,
            "external_benchmark_n_scored": 2,
            "regime_contrast_collapsed": True,
        }
        _write_proto(f2_a, rows_f2, diag_f2_a)
        _write_proto(f2_b, rows_f2, diag_f2_b)
        bo2 = score_consortium_prototypes(f2_a, f2_b)
        assert bo2["A"]["noise_sponge_collapse"] is False, bo2["A"]
        assert bo2["A"]["eligible_winner"] is True and bo2["A"]["ready_for_calibration"] is True
        assert bo2["A"]["readiness_failures"] == []
        assert bo2["B"]["eligible_winner"] is True and bo2["B"]["ready_for_calibration"] is True
        assert bo2["needs_upfront_lab"] is False

        # Fixture 3 (sanitized schema from clean high-R2 control trial c035):
        f3_a, f3_b = root / "f3_A", root / "f3_B"
        rows_f3 = [
            "train,2015,cases,all,120,116,95,140",
            "train,2016,cases,all,145,140,115,170",
            "train,2017,cases,all,180,175,145,210",
            "train,2018,cases,all,210,202,170,240",
            "rolling_fold1,2019,cases,all,250,242,200,290",
            "rolling_fold2,2020,cases,all,280,271,225,320",
        ]
        diag_f3 = {
            "charter": "A",
            "filtering_used": False,
            "free_run_train_wape": 0.04,
            "free_run_train_r2": 0.91,
            "free_run_amplitude_ratio": 2.1,
            "obs_amplitude_ratio": 2.3,
            "benchmark_pass_rate": 0.875,
            "external_benchmarks": [{"id": f"b{i}", "passed": i < 7} for i in range(8)],
            "step_halving": {"passed": True, "max_rel_diff": 0.004},
            "regime_contrast_collapsed": False,
        }
        _write_proto(f3_a, rows_f3, diag_f3)
        _write_proto(f3_b, rows_f3, {**diag_f3, "charter": "B", "free_run_train_r2": 0.86})
        bo3 = score_consortium_prototypes(f3_a, f3_b)
        assert bo3["needs_upfront_lab"] is False
        assert bo3["A"]["noise_sponge_collapse"] is False and bo3["B"]["noise_sponge_collapse"] is False
        assert bo3["A"]["ready_for_calibration"] is True and bo3["B"]["ready_for_calibration"] is True

        # Fixture 4 (sanitized schema from oscillatory collapse trial 02b9):
        f4_a, f4_b = root / "f4_A", root / "f4_B"
        rows_f4 = [
            "train,2015,cases,all,74,147,110,180",
            "train,2016,cases,all,33,143,105,180",
            "train,2017,cases,all,22,87,60,120",
            "train,2018,cases,all,33,123,80,175",
            "train,2019,cases,all,176,180,130,230",
            "rolling_fold1,2020,cases,all,140,308,260,360",
            "rolling_fold2,2021,cases,all,5,108,80,135",
        ]
        diag_f4_a = {
            "charter": "A",
            "free_run_train_wape": 1.9198,
            "free_run_train_r2": -2.8704,
            "free_run_amplitude_ratio": 3.552,
            "obs_amplitude_ratio": 29.5,
            "benchmark_pass_rate": 0.6667,
            "external_benchmarks": [{"id": f"b{i}", "pass": i < 4} for i in range(6)],
        }
        diag_f4_b = {
            "charter": "B",
            "free_run_train_wape": 4.3707,
            "free_run_train_r2": -4.5420,
            "free_run_amplitude_ratio": 30.89,
            "obs_amplitude_ratio": 35.2,
            "benchmark_pass_rate": 0.375,
            "benchmarks": {
                **{f"b{i}": {"passed": i < 6} for i in range(16)},
                "unscored_1": {"passed": None},
                "unscored_2": {"passed": None},
            },
        }
        _write_proto(f4_a, rows_f4, diag_f4_a)
        _write_proto(f4_b, rows_f4, diag_f4_b)
        bo4 = score_consortium_prototypes(f4_a, f4_b)
        assert bo4["needs_upfront_lab"] is True
        assert any("amplitude_collapse" in r for r in bo4["A"]["readiness_failures"])
        assert any("negative_free_run_train_r2" in r for r in bo4["A"]["readiness_failures"])
        assert any("low_benchmark_pass_rate" in r for r in bo4["B"]["readiness_failures"])

        # Fixture 5 (sanitized schema from stochastic explosion trial 3c27):
        f5_a, f5_b = root / "f5_A", root / "f5_B"
        rows_f5_a = [
            "train,2014,cases,all,12739,103266,50000,180000",
            "train,2015,cases,all,17745,211278,90000,320000",
            "train,2016,cases,all,4579,60922,20000,100000",
            "train,2017,cases,all,1921,232,100,800",
            "rolling_fold1,2018,cases,all,1752,35397,10000,60000",
            "rolling_fold1,2019,cases,all,3998,33776,10000,60000",
        ]
        diag_f5_a = {
            "charter": "A",
            "free_run_train_wape": 7.5446,
            "free_run_train_r2": -189.4161,
            "free_run_amplitude_ratio": 865.7,
            "obs_amplitude_ratio": 8.30,
            "free_run_vs_filtered_audit": {
                "damping_masked": True,
                "free_run": {"r2": -189.4161, "wape": 7.5446},
                "filtered": {"r2": -144.5339, "wape": 4.7603},
            },
            "benchmark_pass_rate": 0.8889,
        }
        diag_f5_b = {
            "charter": "B",
            "free_run_train_wape": 2.1577,
            "free_run_train_r2": -8.9010,
            "free_run_amplitude_ratio": 0.0792,
            "obs_amplitude_ratio": 8.2995,
            "rolling_origin_wape": {"f1": 0.84, "f2": 236.96, "f3": 158.16},
            "rolling_origin_persistence_wape": {"f1": 0.39, "f2": 1.05, "f3": 0.33},
            "benchmark_pass_rate": 0.6364,
        }
        _write_proto(f5_a, rows_f5_a, diag_f5_a)
        _write_proto(f5_b, rows_f5_a, diag_f5_b)
        bo5 = score_consortium_prototypes(f5_a, f5_b)
        assert bo5["needs_upfront_lab"] is True
        assert bo5["A"]["noise_sponge_collapse"] is True  # legitimate damping_masked=True!
        assert any("amplitude_collapse" in r for r in bo5["B"]["readiness_failures"])
        assert any("negative_free_run_train_r2" in r for r in bo5["B"]["readiness_failures"])

        # Direct evaluate_lab_readiness & evaluate_bakeoff_readiness conservation check + stale noise_sponge replay
        cons_bad = {
            "evidence_available": True,
            "pre_holdout_metrics": {"train_r2": 0.85, "rolling_beats_persistence": True},
            "reported_diagnostics": {"free_run_train_r2": 0.85, "numerics": {"conservation_ok": False}},
        }
        ok_c, fails_c = evaluate_lab_readiness(cons_bad)
        assert not ok_c and any("conservation_failure" in f for f in fails_c)
        # Replaying a legacy bakeoff JSON where unfiltered A was falsely flagged as noise-sponge
        legacy_bo = {
            "A": {
                "evidence_available": True,
                "eligible_winner": False,
                "model_py_files": ["prototype_engine.py"],
                "diagnostics_present": True,
                "disqualification_reasons": ["unconditioned free_run_wape=0.488 exceeds 1.5x conditioned_wape=0.050 (shock/filter noise-sponge)"],
                "pre_holdout_metrics": {"train_r2": 0.99, "rolling_beats_persistence": True},
                "reported_diagnostics": {"filtering_used": False, "free_run_train_r2": 0.80, "free_run_amplitude_ratio": 4.5, "obs_amplitude_ratio": 9.0, "benchmark_pass_rate": 0.92},
            },
            "B": {"evidence_available": False, "eligible_winner": False, "disqualification_reasons": ["missing"]},
        }
        needs_lab_legacy, _ = evaluate_bakeoff_readiness(legacy_bo)
        assert needs_lab_legacy is False


def test_period_parser_iso_dates_ranges_and_shared_grid_persistence() -> None:
    """Verify _parse_period_float handles numeric, YYYY-MM, YYYY-MM-DD, sub-annual, and year/date ranges cleanly."""
    assert _parse_period_float(2012) == 2012.0
    assert _parse_period_float("2015.5") == 2015.5
    ym = _parse_period_float("2019-06")
    ymd = _parse_period_float("2019-06-15")
    assert ym is not None and 2019.4 < ym < 2019.5
    assert ymd is not None and 2019.4 < ymd < 2019.5
    assert _parse_period_float("2019-2021") == 2020.0
    assert _parse_period_float("2019_2021") == 2020.0
    assert _parse_period_float("2015-17") == 2016.0
    assert _parse_period_float("2015-M01-M06") == _parse_period_float("2015-01..06") == _parse_period_float("2015-H1") == 2015.25
    assert _parse_period_float("2015-Q2") == 2015.375
    dr = _parse_period_float("2015-10..2016-02")
    assert dr is not None and 2015.9 < dr < 2016.0
    assert _parse_period_float("2015-02-30") is None
    assert _parse_period_float("unparseable_label") is None

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wa, wb = root / "p_A", root / "p_B"
        rows_a = [
            "train,2018-01,cases,all,100,98,80,120",
            "train,2018-06,cases,all,150,145,120,180",
            "train,2019-M01-M06,cases,all,200,192,160,240",
            "rolling_fold1,2019-10,cases,all,240,232,190,280",
            "rolling_fold1,2020-01,cases,all,280,268,220,330",
        ]
        rows_b = [
            "train,2018-01,cases,all,100,104,80,125",
            "train,2018-06,cases,all,150,156,125,185",
            "train,2019-01..06,cases,all,200,208,165,245",
            "rolling_fold1,2019-10,cases,all,240,252,200,300",
            "rolling_fold1,2020-01,cases,all,280,295,235,350",
        ]
        _write_proto(wa, rows_a, {"charter": "A", "filtering_used": False, "free_run_train_r2": 0.95})
        _write_proto(wb, rows_b, {"charter": "B", "filtering_used": False, "free_run_train_r2": 0.92})
        bo = score_consortium_prototypes(wa, wb)
        sg = bo["shared_grid_comparison"]
        assert sg["n_shared_train"] == 3 and sg["n_shared_rolling"] == 2
        assert bo["A"]["pre_holdout_metrics"]["n_persistence_matched_rows"] == 2
        assert bo["A"]["pre_holdout_metrics"]["rolling_beats_persistence"] is True
        assert bo["B"]["pre_holdout_metrics"]["rolling_beats_persistence"] is True


def test_check_lab_probe_hygiene_catches_hacks_and_ignores_data_forcing() -> None:
    """Static AST hygiene check catches hardcoded single-year multiplier hacks and stays silent on data-driven forcing."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Hardcoded year hacks -> caught!
        bad_dir = root / "bad_probe"
        (bad_dir / "model").mkdir(parents=True)
        (bad_dir / "model" / "prototype_engine.py").write_text(
            "import numpy as np\n"
            "def step(year, beta, years):\n"
            "    if year == 2021:\n"
            "        beta *= 0.15\n"
            "    foi = beta * 0.2 if year in (2020, 2021) else beta\n"
            "    arr = np.where(years == 2020, beta * 0.3, beta)\n"
            "    if 2020 <= year <= 2021:\n"
            "        rate = 0.25\n"
            "    return foi, arr\n",
            encoding="utf-8",
        )
        warns = check_lab_probe_hygiene(bad_dir)
        assert len(warns) >= 4, warns
        assert any("2021" in w for w in warns) and any("2020" in w for w in warns)

        # 2. Data-driven forcing, holdout cutoffs, and logging -> 0 warnings!
        clean_dir = root / "clean_probe"
        (clean_dir / "model").mkdir(parents=True)
        (clean_dir / "model" / "prototype_engine.py").write_text(
            "def step(year, beta, forcing_table, obs_df):\n"
            "    if year >= 2022:\n"
            "        return None\n"
            "    if year == 2021:\n"
            "        print('evaluating year 2021')\n"
            "    cov = forcing_table.get(year, 1.0)\n"
            "    row = obs_df[obs_df['year'] == year]\n"
            "    return beta * cov, row\n",
            encoding="utf-8",
        )
        assert check_lab_probe_hygiene(clean_dir) == []

        # 3. Broken syntax never crashes
        broken_dir = root / "broken_probe"
        (broken_dir / "model").mkdir(parents=True)
        (broken_dir / "model" / "bad.py").write_text("def oops(:\n", encoding="utf-8")
        assert check_lab_probe_hygiene(broken_dir) == []


def test_parse_lab_hypotheses_json_and_prompt_backward_compat() -> None:
    """Parse strict lab_hypotheses JSON, verify deterministic fallback, and confirm backward-compatible prompt formatting."""
    bakeoff = {
        "A": {"model_py_files": ["prototype_engine.py"], "eligible_winner": False, "ready_for_calibration": False, "readiness_failures": ["negative_free_run_train_r2:-1.2"]},
        "B": {"model_py_files": ["prototype_engine.py"], "eligible_winner": False, "ready_for_calibration": False, "readiness_failures": ["low_benchmark_pass_rate:0.40"]},
        "readiness_failures": ["A:negative_free_run_train_r2:-1.2", "B:low_benchmark_pass_rate:0.40"],
    }
    autopsy_with_json = (
        "## 1. Visual Comparison\nBoth failed.\n```json\n"
        + json.dumps({
            "lab_hypotheses": [
                {
                    "id": "Lab_Forcing",
                    "base_charter": "B",
                    "target_failure_code": "negative_free_run_train_r2",
                    "single_mechanism_change": "Fix council crosswalk mapping in forcing loader.",
                    "expected_observable_signature": "free_run_train_r2 > 0.3",
                    "forbidden_shortcuts": ["no hardcoded year dummies"],
                },
                {
                    "id": "Lab_Contact",
                    "base_charter": "A",
                    "target_failure_code": "low_benchmark_pass_rate",
                    "single_mechanism_change": "Apply secondary lethality post-contact instead of pre-contact.",
                    "expected_observable_signature": "benchmark_pass_rate >= 0.70",
                    "forbidden_shortcuts": ["no observation noise inflation"],
                },
            ]
        })
        + "\n```\n"
    )
    hyps = _parse_lab_hypotheses(autopsy_with_json, bakeoff)
    assert len(hyps) == 2
    assert hyps[0]["id"] == "Lab_Forcing" and hyps[0]["base_charter"] == "B"
    assert hyps[1]["id"] == "Lab_Contact" and hyps[1]["base_charter"] == "A"

    # Fallback when JSON is missing/malformed
    fb = _parse_lab_hypotheses("No JSON block here at all.", bakeoff)
    assert len(fb) == 2 and all(h["single_mechanism_change"] and h["forbidden_shortcuts"] for h in fb)

    # Backward-compatible formatting of STAGE2A_AUTOPSY_PROMPT & STAGE2A_BOXLOOP_V2_PROMPT without new optional kwargs
    old_aut = STAGE2A_AUTOPSY_PROMPT.format(instruction="Q", bakeoff_json="{}", work_a_dir="/a", work_b_dir="/b")
    assert "lab_hypotheses" not in old_aut
    new_aut = STAGE2A_AUTOPSY_PROMPT.format(
        instruction="Q", bakeoff_json="{}", work_a_dir="/a", work_b_dir="/b",
        lab_plan_instruction=STAGE2A_AUTOPSY_LAB_PLAN_INSTRUCTION,
    )
    assert "lab_hypotheses" in new_aut
    old_v2 = STAGE2A_BOXLOOP_V2_PROMPT.format(app_dir="/app", instruction="Q", work_a_dir="/a", work_b_dir="/b", stage2a_core_requirements="REQ")
    assert "FRESH-CONTEXT" in old_v2
    assert "prototype_fit.csv" in STAGE2A_UPFRONT_LAB_PROMPT


def _make_lab_orch(root: Path, *, max_rounds: int = 2, builder_fn: Any, peer_fn: Any = None, critic_fn: Any = None) -> tuple[V3Orchestrator, Path, Path, dict[str, Any]]:
    app, logs, state = root / "app", root / "logs", root / "state"
    (app / "data_collected").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    (app / "output").mkdir(parents=True)
    (app / "data_collected" / "series.csv").write_text("year,val\n2015,100\n2016,120\n", encoding="utf-8")
    (app / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
    (app / "model" / "physics_memo_critiqued.md").write_text("# Memo\n", encoding="utf-8")
    (app / "model" / "mechanism_autopsy.md").write_text("# Autopsy\n", encoding="utf-8")
    (logs / "consortium").mkdir(parents=True, exist_ok=True)
    work_a, work_b = state / "consortium" / "work_A", state / "consortium" / "work_B"
    bad_rows = [
        "train,2015,cases,all,100,220,160,280",
        "train,2016,cases,all,130,190,140,240",
        "train,2017,cases,all,160,150,110,190",
        "train,2018,cases,all,190,110,80,150",
        "rolling_fold1,2019,cases,all,220,60,30,100",
    ]
    _write_proto(work_a, bad_rows, {"charter": "A", "filtering_used": False, "free_run_train_r2": -1.40})
    _write_proto(work_b, bad_rows, {"charter": "B", "filtering_used": False, "free_run_train_r2": -1.10})
    bakeoff = score_consortium_prototypes(work_a, work_b)
    assert bakeoff["needs_upfront_lab"] is True

    cfg = V3Config(
        app_dir=app, log_dir=logs, state_dir=state, mode="deep",
        enable_holdout_seal=False, enable_upfront_lab=True, max_upfront_lab_rounds=max_rounds,
    )
    orch = V3Orchestrator(
        cfg,
        builder_runner=builder_fn,
        peer_runner=peer_fn or (lambda **kw: builder_fn(resume=False, **kw)),
        critic_runner=critic_fn or (lambda **_: {"rc": 0, "cost_usd": 0.15, "final_text": "## Upfront Lab Winning Synthesis\nCarry winning equations."}),
    )
    return orch, work_a, work_b, bakeoff


def test_run_upfront_lab_wave1_ready_wave2_improve_plateau_cap_and_holdout_zero() -> None:
    """Verify Wave-1 ready exit (+ hygiene ranking penalty), Wave-2 >=15% trigger, Wave-1 plateau stop, max-2-waves cap, and holdout_looks==0."""
    good_rows = [
        "train,2015,cases,all,100,98,80,120",
        "train,2016,cases,all,130,126,100,155",
        "train,2017,cases,all,160,155,125,190",
        "train,2018,cases,all,190,185,150,225",
        "rolling_fold1,2019,cases,all,220,214,175,260",
    ]
    improved_not_ready_rows = [
        "train,2015,cases,all,100,160,120,200",
        "train,2016,cases,all,130,150,110,190",
        "train,2017,cases,all,160,145,105,185",
        "train,2018,cases,all,190,135,95,175",
        "rolling_fold1,2019,cases,all,220,130,90,170",  # roll WAPE 0.409 vs baseline 0.727 (>40% gain!) but still loses to pers 0.136
    ]
    plateau_rows = [
        "train,2015,cases,all,100,215,160,270",
        "train,2016,cases,all,130,185,135,235",
        "train,2017,cases,all,160,150,110,190",
        "train,2018,cases,all,190,112,80,150",
        "rolling_fold1,2019,cases,all,220,65,30,105",  # tiny ~3% change -> plateau!
    ]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # Case A: Wave-1 ready exit + clean probe beats hygiene-flagged ready probe!
        seen_a: list[str] = []

        def b_case_a(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            seen_a.append(tag)
            if "Lab_1" in tag:
                # Passes readiness BUT has a hardcoded calendar-year multiplier hack!
                _write_proto(
                    cwd, good_rows, {"charter": "Lab_1", "filtering_used": False, "free_run_train_r2": 0.99},
                    code="def step(year, beta):\n    if year == 2021:\n        beta *= 0.15\n    return beta\n",
                )
            else:
                _write_proto(cwd, good_rows, {"charter": "Lab_2", "filtering_used": False, "free_run_train_r2": 0.96})
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch_a, wa, wb, bo_a = _make_lab_orch(root / "case_a", max_rounds=2, builder_fn=b_case_a)
        sb_a = run_upfront_lab(orch_a, "Test", work_a=wa, work_b=wb, bakeoff=bo_a, autopsy_md="fallback")
        assert sb_a["triggered"] is True and sb_a["status"] == "ready"
        assert sb_a["waves_executed"] == 1
        assert sb_a["winning_probe_id"] == "w1_p2_Lab_2"  # clean probe outranks hygiene-flagged Lab_1 via tie-breaker!
        assert sb_a["winning_hypothesis_id"] == "Lab_2"
        assert "w1_p1_Lab_1" in sb_a["hygiene_warnings"]
        assert "calendar_hack_suspected" not in sb_a["probes"]["w1_p1_Lab_1"]["readiness_failures"]
        assert sb_a["lab_unresolved_mechanisms"] is False
        assert sb_a["holdout_looks"] == 0
        # Synthesis autopsy cost ($0.15) is charged into final lab_cost_usd (> $2.00 probe cost)
        assert sb_a["lab_cost_usd"] >= 2.14, sb_a["lab_cost_usd"]
        assert sb_a["winning_archive_dir"] and (Path(sb_a["winning_archive_dir"]) / "summary.json").is_file()
        assert (Path(sb_a["winning_archive_dir"]) / "model" / "prototype_engine.py").is_file()
        assert (orch_a.app_dir / "model" / "lab_winning_probe" / "prototype_engine.py").is_file()
        assert (orch_a.app_dir / "model" / "lab_scoreboard.json").is_file()
        assert (orch_a.log_dir / "consortium" / "lab" / "lab_scoreboard.json").is_file()
        final_saved = json.loads((orch_a.log_dir / "consortium" / "lab" / "lab_scoreboard.json").read_text(encoding="utf-8"))
        assert final_saved["lab_cost_usd"] == sb_a["lab_cost_usd"]
        assert "provider_budget_enforcement" in final_saved
        assert "Upfront Lab Winning Synthesis" in (orch_a.app_dir / "model" / "mechanism_autopsy.md").read_text(encoding="utf-8")

        # Case B: Wave 1 improves >= 15% (not ready) -> triggers Wave 2 -> Wave 2 passes!
        def b_case_b(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            if "_w1_" in tag:
                _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.45})
            else:
                _write_proto(cwd, good_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": 0.94})
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch_b, wa_b, wb_b, bo_b = _make_lab_orch(root / "case_b", max_rounds=2, builder_fn=b_case_b)
        sb_b = run_upfront_lab(orch_b, "Test", work_a=wa_b, work_b=wb_b, bakeoff=bo_b, autopsy_md="fallback")
        assert sb_b["status"] == "ready" and sb_b["waves_executed"] == 2
        assert sb_b["winning_probe_id"] in ("w2_p1_Lab_W2_1", "w2_p2_Lab_W2_2")
        assert sb_b["winning_hypothesis_id"] in ("Lab_W2_1", "Lab_W2_2")
        assert sb_b["holdout_looks"] == 0

        # Case C: Wave 1 plateaus (<15% improvement) -> stops immediately after Wave 1 with negative-result ledger!
        def b_case_c(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            _write_proto(cwd, plateau_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -1.30})
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch_c, wa_c, wb_c, bo_c = _make_lab_orch(root / "case_c", max_rounds=2, builder_fn=b_case_c)
        sb_c = run_upfront_lab(orch_c, "Test", work_a=wa_c, work_b=wb_c, bakeoff=bo_c, autopsy_md="fallback")
        assert sb_c["status"] == "plateau_or_cap" and sb_c["waves_executed"] == 1
        assert sb_c["lab_unresolved_mechanisms"] is True and sb_c["winning_probe_id"] is None
        assert "Negative-Result Ledger" in (orch_c.app_dir / "model" / "mechanism_autopsy.md").read_text(encoding="utf-8")

        # Case D: Max-2-waves hard cap enforced even if max_upfront_lab_rounds=5 and probes keep improving!
        def b_case_d(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.35})
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch_d, wa_d, wb_d, bo_d = _make_lab_orch(root / "case_d", max_rounds=5, builder_fn=b_case_d)
        sb_d = run_upfront_lab(orch_d, "Test", work_a=wa_d, work_b=wb_d, bakeoff=bo_d, autopsy_md="fallback")
        assert sb_d["waves_executed"] == 2 and sb_d["status"] == "plateau_or_cap"
        assert sb_d["stop_reason"] == "max_waves_reached" and sb_d["holdout_looks"] == 0


def test_stop_after_consortium_cli_repair_trim_and_backtrack_floor() -> None:
    """Verify --stop-after consortium exits 0 with holdout_looks==0, Lab trims Stage 2a repairs 4->2, and backtrack timeout floor >= 2400s."""
    bad_rows = [
        "train,2015,cases,all,100,220,160,280",
        "train,2016,cases,all,130,190,140,240",
        "train,2017,cases,all,160,150,110,190",
        "train,2018,cases,all,190,110,80,150",
        "rolling_fold1,2019,cases,all,220,60,30,100",
    ]
    good_rows = [
        "train,2015,cases,all,100,98,80,120",
        "train,2016,cases,all,130,126,100,155",
        "train,2017,cases,all,160,155,125,190",
        "train,2018,cases,all,190,185,150,225",
        "rolling_fold1,2019,cases,all,220,214,175,260",
    ]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. stop_after="consortium" with physical holdout seal -> stops cleanly with holdout_looks == 0!
        app1, logs1, state1 = root / "app1", root / "logs1", root / "state1"
        seen1: list[str] = []

        def b1(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int | None, cwd: Path | None = None) -> dict[str, Any]:
            seen1.append(tag)
            w = cwd or app1
            (w / "data_collected").mkdir(parents=True, exist_ok=True)
            (w / "model").mkdir(parents=True, exist_ok=True)
            (w / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (w / "data_collected" / "series.csv").write_text(
                    "year,cases\n2015,100\n2016,130\n2017,160\n2018,190\n2019,220\n2022,300\n",
                    encoding="utf-8",
                )
                (w / "decision_contract.yaml").write_text(
                    "question: Test\n"
                    "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2022\n",
                    encoding="utf-8",
                )
            elif tag == "stage15_physics_memo":
                (w / "model" / "physics_memo.md").write_text("# Physics Memo\n", encoding="utf-8")
            elif tag in ("stage2a_consortium_A", "stage2a_consortium_B"):
                _write_proto(w, bad_rows, {"charter": tag[-1], "filtering_used": False, "free_run_train_r2": -1.3})
            elif tag.startswith("stage2a_upfront_lab_"):
                # Confirm sealed holdout row 2022 is NOT present inside lab sandbox!
                assert "2022" not in (w / "data_collected" / "series.csv").read_text(encoding="utf-8")
                _write_proto(w, good_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": 0.95})
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        meta1 = V3Orchestrator(
            V3Config(
                app_dir=app1, log_dir=logs1, state_dir=state1, mode="standard",
                enable_stage125_gate=False, enable_holdout_seal=True,
                enable_upfront_lab=True, max_upfront_lab_rounds=2, stop_after="consortium",
            ),
            builder_runner=b1,
            peer_runner=lambda **kw: b1(resume=False, **kw),
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
        ).run("Micro-test commission")

        assert meta1["status"] == "stopped_after_consortium"
        assert meta1["holdout_looks"] == 0
        assert meta1["seal_status"] == "sealed"
        assert meta1["upfront_lab"]["triggered"] is True
        assert meta1["upfront_lab"]["status"] == "ready"
        assert "stage2a_model_calibrate" not in seen1 and "stage2b_policy_report" not in seen1
        saved_meta = json.loads((logs1 / "v3_run_meta.json").read_text(encoding="utf-8"))
        assert saved_meta["status"] == "stopped_after_consortium"
        assert saved_meta["upfront_lab"]["waves_executed"] == 1

        # 2. CLI exits 0 on stopped_after_consortium and parses --no-upfront-lab / --max-upfront-lab-rounds / --stop-after
        inst_f = root / "inst.md"
        inst_f.write_text("Test commission", encoding="utf-8")
        with mock.patch.object(cli, "V3Orchestrator") as mock_orch_cls:
            mock_orch_cls.return_value.run.return_value = meta1
            rc = cli.main([
                "--instruction-file", str(inst_f),
                "--app-dir", str(root / "cli_app"),
                "--stop-after", "consortium",
                "--max-upfront-lab-rounds", "1",
                "--no-upfront-lab",
            ])
            assert rc == 0
            passed_cfg = mock_orch_cls.call_args.args[0]
            assert passed_cfg.stop_after == "consortium"
            assert passed_cfg.max_upfront_lab_rounds == 1
            assert passed_cfg.enable_upfront_lab is False

        # 3. When Lab ran (>=1 wave), Stage 2a trims max_cal_repairs from 4 -> 2
        app2, logs2, state2 = root / "app2", root / "logs2", root / "state2"
        seen2: list[str] = []
        v_calls = {"n": 0}

        def b2(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int | None, cwd: Path | None = None) -> dict[str, Any]:
            seen2.append(tag)
            w = cwd or app2
            (w / "data_collected").mkdir(parents=True, exist_ok=True)
            (w / "model").mkdir(parents=True, exist_ok=True)
            (w / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (w / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
            elif tag == "stage15_physics_memo":
                (w / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
            elif tag in ("stage2a_consortium_A", "stage2a_consortium_B"):
                _write_proto(w, bad_rows, {"charter": tag[-1], "filtering_used": False, "free_run_train_r2": -1.2})
            elif tag.startswith("stage2a_upfront_lab_"):
                _write_proto(w, good_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": 0.94})
            elif tag == "stage2a_model_calibrate":
                assert "Upfront Experimentation Lab Winning Probe" in prompt
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        def v2(*, app_dir: Path, stage: str) -> dict[str, Any]:
            v_calls["n"] += 1
            # Improve WAPE every step so ratchet never stops early; only the 4->2 cap stops at iter 2!
            return {"stage": stage, "ok": False, "hard_failures": ["high wape"], "hard_codes": ["FIT_TRAIN_WAPE"], "metrics": {"train_wape": max(0.05, 0.9 - 0.2 * v_calls["n"])}}

        meta2 = V3Orchestrator(
            V3Config(
                app_dir=app2, log_dir=logs2, state_dir=state2, mode="deep",
                enable_stage125_gate=False, enable_holdout_seal=False,
                enable_g1_structural_autopsy=False, max_cal_repairs=4,
                enable_upfront_lab=True, max_upfront_lab_rounds=2, stop_after="calibration_review",
            ),
            builder_runner=b2,
            peer_runner=lambda **kw: b2(resume=False, **kw),
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=v2,
        ).run("Repair trim test")
        cal_repairs = [t for t in seen2 if t.startswith("stage2a_cal_repair_")]
        assert cal_repairs == ["stage2a_cal_repair_1", "stage2a_cal_repair_2"], cal_repairs
        assert meta2["status"] == "stopped_after_calibration_review"

        # 4. stage2a5_pivotal_backtrack timeout floor >= 2400s when rem > 0.25 * run_deadline_s
        orch_t = V3Orchestrator(V3Config(app_dir=root / "t_app", log_dir=root / "t_log", state_dir=root / "t_st", run_deadline_s=10000))
        orch_t._run_deadline_mono = time.monotonic() + 3000.0  # 30% remaining (> 25%)
        assert orch_t._has_stage2a5_budget(min_reserve_share=0.25) is True
        bt_tmo = orch_t._pivotal_backtrack_timeout()
        assert bt_tmo is not None and bt_tmo >= 2400, bt_tmo


def test_p1_p2_sandbox_isolation_nested_py_seal_integrity_and_unique_probe_keys() -> None:
    """Verify isolated sandbox outside state_dir, nested .py copy, archive retention, duplicate IDs, and seal checks."""
    good_rows = [
        "train,2015,cases,all,100,98,80,120",
        "train,2016,cases,all,130,126,100,155",
        "train,2017,cases,all,160,155,125,190",
        "train,2018,cases,all,190,185,150,225",
        "rolling_fold1,2019,cases,all,220,214,175,260",
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. prepare_lab_probe_workspace copies nested .py files, skips __pycache__ and symlinks
        app_n = root / "app_n"
        (app_n / "data_collected").mkdir(parents=True)
        (app_n / "model").mkdir(parents=True)
        base_n = root / "base_n"
        (base_n / "model" / "sub").mkdir(parents=True)
        (base_n / "model" / "__pycache__").mkdir(parents=True)
        (base_n / "model" / "prototype_engine.py").write_text("X = 1\n", encoding="utf-8")
        (base_n / "model" / "sub" / "helper.py").write_text("Y = 2\n", encoding="utf-8")
        (base_n / "model" / "__pycache__" / "cached.py").write_text("Z = 3\n", encoding="utf-8")
        outside_py = root / "outside.py"
        outside_py.write_text("SECRET = 1\n", encoding="utf-8")
        (base_n / "model" / "link.py").symlink_to(outside_py)
        probe_n = root / "probe_n"
        prepare_lab_probe_workspace(app_n, probe_n, base_n)
        assert (probe_n / "model" / "prototype_engine.py").is_file()
        assert (probe_n / "model" / "sub" / "helper.py").is_file()
        assert not (probe_n / "model" / "__pycache__").exists()
        assert not (probe_n / "model" / "link.py").exists()

        # 2. Isolated sandbox outside state_dir + duplicate/colliding hypothesis IDs + winning_archive_dir + lab_winning_probe
        seen_cwds: list[Path] = []
        seen_tags: list[str] = []

        def b_iso(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            seen_tags.append(tag)
            seen_cwds.append(cwd.resolve())
            _write_proto(cwd, good_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": 0.95})
            (cwd / "model" / "sub").mkdir(exist_ok=True)
            (cwd / "model" / "sub" / "kernel.py").write_text("def k():\n    return 1\n", encoding="utf-8")
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch, wa, wb, bo = _make_lab_orch(root / "iso", max_rounds=1, builder_fn=b_iso)
        # Autopsy with colliding/duplicate hypothesis IDs ("Dup-ID" and "Dup ID" both normalize to Dup_ID)
        dup_autopsy = "```json\n" + json.dumps({
            "lab_hypotheses": [
                {"id": "Dup-ID", "base_charter": "A", "single_mechanism_change": "Mechanism 1"},
                {"id": "Dup-ID", "base_charter": "B", "single_mechanism_change": "Mechanism 2"},
                {"id": "Dup ID", "base_charter": "scratch", "single_mechanism_change": "Mechanism 3"},
            ]
        }) + "\n```"
        sb = run_upfront_lab(orch, "Test", work_a=wa, work_b=wb, bakeoff=bo, autopsy_md=dup_autopsy)
        state_res = orch.state_dir.resolve()
        assert len(seen_cwds) == 3 and len(set(seen_cwds)) == 3, seen_cwds
        for wd in seen_cwds:
            assert state_res not in wd.parents and wd != state_res, f"Sandbox leaked into state_dir: {wd}"
            assert (wd.parent.stat().st_mode & 0o777) == 0o700
        assert len(sb["probes"]) == 3
        assert all(k.startswith(f"w1_p{i}_") for i, k in enumerate(sb["probes"].keys(), start=1)), list(sb["probes"])
        assert sb["winning_archive_dir"] is not None
        win_arch = Path(sb["winning_archive_dir"])
        assert orch.log_dir.resolve() / "consortium" / "lab" in win_arch.parents
        assert (win_arch / "model" / "sub" / "kernel.py").is_file()
        assert (win_arch / "output" / "prototype_fit.csv").is_file()
        assert (win_arch / "output" / "prototype_diagnostics.json").is_file()
        assert (win_arch / "output" / "fit_diagnostic.png").is_file()
        assert (win_arch / "summary.json").is_file()
        assert (orch.app_dir / "model" / "lab_winning_probe" / "sub" / "kernel.py").is_file()

        # 3. Seal integrity check raises hard RuntimeError when app_dir/data_collected is mutated during a Lab wave
        def b_tamper(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            # Simulate a rogue probe mutating app_dir/data_collected/
            (orch_s.app_dir / "data_collected" / "series.csv").write_text("year,val\n2015,999999\n", encoding="utf-8")
            _write_proto(cwd, good_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": 0.95})
            return {"rc": 0, "cost_usd": 0.5, "final_text": "ok"}

        orch_s, wa_s, wb_s, bo_s = _make_lab_orch(root / "seal_tamper", max_rounds=1, builder_fn=b_tamper)
        orch_s._seal_active = True
        enforced = {"called": 0}
        orig_enforce = orch_s._seal_mgr.enforce_seal_state
        with mock.patch.object(
            orch_s._seal_mgr,
            "enforce_seal_state",
            side_effect=lambda: (enforced.__setitem__("called", enforced["called"] + 1), orig_enforce())[1],
        ):
            with pytest.raises(RuntimeError, match="Holdout seal integrity violation"):
                run_upfront_lab(orch_s, "Test", work_a=wa_s, work_b=wb_s, bakeoff=bo_s, autopsy_md="fallback")
        assert enforced["called"] >= 1


def test_p1_p2_affirmative_readiness_benchmarks_step_halving_persistence_and_bool_float() -> None:
    """Verify affirmative evidence gates, benchmark/step-halving/persistence/damping fixes, overflow safety, and bool rejection."""
    # 1. _to_float_safe rejects bools
    assert _to_float_safe(False) is None
    assert _to_float_safe(True) is None
    assert _to_float_safe(0.0) == 0.0
    assert _to_float_safe("1.5") == 1.5

    # 2. _extract_benchmark_summary: omitted count, explicit small count, benchmark_replay, and % normalization
    rate1, n1, known1 = _extract_benchmark_summary({"benchmark_pass_rate": 0.0})
    assert rate1 == 0.0 and n1 == 0 and known1 is False
    rate2, n2, known2 = _extract_benchmark_summary({"benchmark_pass_rate": 0.0, "n_benchmarks_scored": 2})
    assert rate2 == 0.0 and n2 == 2 and known2 is True
    rate3, n3, known3 = _extract_benchmark_summary({"benchmark_pass_rate": 35.0, "n_benchmarks_scored": 6})
    assert abs((rate3 or 0.0) - 0.35) < 1e-6 and n3 == 6 and known3 is True
    rate4, n4, known4 = _extract_benchmark_summary({
        "benchmark_replay": [{"passed": True}, {"passed": False}, {"passed": False}, {"passed": False}],
    })
    assert abs((rate4 or 0.0) - 0.25) < 1e-6 and n4 == 4 and known4 is True

    base_entry = {
        "model_py_files": ["prototype_engine.py"],
        "diagnostics_present": True,
        "pre_holdout_metrics": {"n_train_rows": 4, "n_train_periods": 4, "n_rolling_rows": 2, "train_r2": 0.85, "rolling_beats_persistence": True},
    }
    ok_omit, fails_omit = evaluate_lab_readiness({**base_entry, "reported_diagnostics": {"benchmark_pass_rate": 0.0}})
    assert not ok_omit and any("low_benchmark_pass_rate" in f for f in fails_omit), fails_omit
    ok_small, fails_small = evaluate_lab_readiness({**base_entry, "reported_diagnostics": {"benchmark_pass_rate": 0.0, "n_benchmarks_scored": 2}})
    assert ok_small and fails_small == [], fails_small
    ok_pct, fails_pct = evaluate_lab_readiness({**base_entry, "reported_diagnostics": {"benchmark_pass_rate": 35.0, "n_benchmarks_scored": 6}})
    assert not ok_pct and any("low_benchmark_pass_rate:0.350" in f for f in fails_pct), fails_pct
    ok_rep, fails_rep = evaluate_lab_readiness({
        **base_entry,
        "reported_diagnostics": {"benchmark_replay": [{"passed": True}, {"passed": False}, {"passed": False}, {"passed": False}]},
    })
    assert not ok_rep and any("low_benchmark_pass_rate:0.250" in f for f in fails_rep), fails_rep

    # 3. _extract_step_halving_failure: max_rd > 0.10 without passed=False; passed=False without max_rd; tight rtol exempt
    assert _extract_step_halving_failure({"step_halving": {"max_rel_diff": 0.25}}) is not None
    assert _extract_step_halving_failure({"step_halving": {"passed": False}}) is not None
    assert _extract_step_halving_failure({"step_halving": {"passed": False, "max_rel_diff": 0.03, "rtol": 0.01}}) is None

    # 4. persistence_wape == 0.0 falsy bug fixed (not dropped by `or`)
    ok_zero_p, fails_zero_p = evaluate_lab_readiness({
        "model_py_files": ["prototype_engine.py"],
        "diagnostics_present": True,
        "pre_holdout_metrics": {"n_train_rows": 4, "n_train_periods": 4, "n_rolling_rows": 1, "train_r2": 0.9},
        "reported_diagnostics": {"rolling_origin_by_fold": {"f1": {"wape": 0.20, "persistence_wape": 0.0}}},
    })
    assert not ok_zero_p and any("rolling_loses_to_persistence" in f for f in fails_zero_p), fails_zero_p

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 5. Two training rows with no model code / no diagnostics / missing rolling folds CANNOT pass ready_for_calibration
        bare = root / "bare"
        (bare / "output").mkdir(parents=True)
        (bare / "output" / "prototype_fit.csv").write_text(
            "split,period,metric,stratum,observed,modeled,ci_low,ci_high\n"
            "train,2015,cases,all,100,99,80,120\n"
            "train,2016,cases,all,150,149,120,180\n",
            encoding="utf-8",
        )
        sc_bare = _score_single_prototype(bare, "Bare")
        assert sc_bare["ready_for_calibration"] is False
        assert "missing_model_code" in sc_bare["readiness_failures"]
        assert "missing_prototype_diagnostics" in sc_bare["readiness_failures"]

        no_roll = root / "no_roll"
        _write_proto(
            no_roll,
            [
                "train,2015,cases,all,100,99,80,120",
                "train,2016,cases,all,130,128,100,160",
                "train,2017,cases,all,160,158,130,190",
                "train,2018,cases,all,190,188,150,220",
            ],
            {"charter": "NoRoll", "filtering_used": False, "free_run_train_r2": 0.99},
        )
        sc_nr = _score_single_prototype(no_roll, "NoRoll")
        assert sc_nr["ready_for_calibration"] is False
        assert "missing_rolling_origin_evaluation" in sc_nr["readiness_failures"]

        # 6. damping_masked mirrors into readiness_failures so needs_upfront_lab=True never has empty readiness_failures=[]
        dm_a, dm_b = root / "dm_A", root / "dm_B"
        good_rows = [
            "train,2015,cases,all,100,98,80,120",
            "train,2016,cases,all,130,126,100,155",
            "train,2017,cases,all,160,155,125,190",
            "train,2018,cases,all,190,185,150,225",
            "rolling_fold1,2019,cases,all,220,214,175,260",
        ]
        _write_proto(dm_a, good_rows, {"charter": "A", "free_run_train_r2": 0.92, "damping_masked": True})
        _write_proto(dm_b, good_rows, {"charter": "B", "free_run_train_r2": 0.91, "free_run_vs_filtered_audit": {"damping_masked": True}})
        bo_dm = score_consortium_prototypes(dm_a, dm_b)
        assert bo_dm["needs_upfront_lab"] is True
        assert bo_dm["readiness_failures"], "needs_upfront_lab=True must never have empty readiness_failures"
        assert "A:damping_masked" in bo_dm["readiness_failures"]
        assert "B:damping_masked" in bo_dm["readiness_failures"]

        # 7. Diverging 1e160 probe does not raise OverflowError and fails gracefully
        div_dir = root / "div"
        _write_proto(
            div_dir,
            [
                "train,2015,cases,all,100,1e160,0,1e160",
                "train,2016,cases,all,150,2e160,0,2e160",
                "train,2017,cases,all,200,3e160,0,3e160",
                "train,2018,cases,all,250,4e160,0,4e160",
                "rolling_fold1,2019,cases,all,300,5e160,0,5e160",
            ],
            {"charter": "Div", "filtering_used": False},
        )
        sc_div = _score_single_prototype(div_dir, "Div")
        assert sc_div["ready_for_calibration"] is False
        assert sc_div["pre_holdout_metrics"]["train_r2"] is not None and sc_div["pre_holdout_metrics"]["train_r2"] < 0.0
        assert any("negative_free_run_train_r2" in f for f in sc_div["readiness_failures"])

        # 8. Persistence origin uses latest pre-fold observation across train + earlier rolling folds!
        # Train ends at 2017=100; fold1 is 2019=200 (origin=2017=100, pers err=100);
        # fold2 is 2021=210 (latest pre-fold obs is 2019=200, NOT 2017=100 -> pers err=10, NOT 110!).
        # Total pers err = 100 + 10 = 110 / 410 = 0.2683 (stale bug gave 210 / 410 = 0.5122!).
        pers_dir = root / "pers_origin"
        _write_proto(
            pers_dir,
            [
                "train,2015,cases,all,80,80,70,90",
                "train,2017,cases,all,100,100,90,110",
                "rolling_fold1,2019,cases,all,200,130,100,220",  # mod err = 70
                "rolling_fold2,2021,cases,all,210,150,120,230",  # mod err = 60 -> total mod err = 130/410 = 0.3171
            ],
            {"charter": "PersOrigin", "filtering_used": False, "free_run_train_r2": 0.99},
        )
        sc_po = _score_single_prototype(pers_dir, "PersOrigin")
        assert abs(sc_po["pre_holdout_metrics"]["naive_persistence_wape"] - (110.0 / 410.0)) < 1e-3, sc_po["pre_holdout_metrics"]
        assert sc_po["pre_holdout_metrics"]["rolling_beats_persistence"] is False


def test_p1_p2_hygiene_hardening_and_wave2_improvement_math() -> None:
    """Verify AST hygiene catches subscripted params, word-bounded non-data tokens, nested loops, and blocks readiness; verify strict Wave-2 math."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Subscripted params, p_obs, pdf, nested for/while loops MUST be caught!
        sneaky = root / "sneaky"
        (sneaky / "model" / "sub").mkdir(parents=True)
        (sneaky / "model" / "prototype_engine.py").write_text(
            "def run(year, params, beta, p_obs, pdf, n):\n"
            "    if year == 2021:\n"
            "        x = params['beta'] * 0.15\n"
            "    if year == 2020:\n"
            "        beta[0] *= 0.15\n"
            "    if year == 2019:\n"
            "        for i in range(n):\n"
            "            beta[i] = beta[i] * 0.25\n"
            "    if year == 2018:\n"
            "        while n > 0:\n"
            "            p_obs = p_obs * 0.3\n"
            "            break\n"
            "    if year == 2017:\n"
            "        pdf = pdf * 0.4\n"
            "    return x\n",
            encoding="utf-8",
        )
        (sneaky / "model" / "sub" / "hidden.py").write_text(
            "def h(year, params):\n"
            "    if year == 2022:\n"
            "        params['foi'] = 0.2\n",
            encoding="utf-8",
        )
        warns = check_lab_probe_hygiene(sneaky)
        assert len(warns) >= 6, warns
        assert any("2021" in w for w in warns)
        assert any("2020" in w for w in warns)
        assert any("2019" in w for w in warns)
        assert any("2018" in w for w in warns)
        assert any("2017" in w for w in warns)
        assert any("sub/hidden.py" in w for w in warns)

        # Solo calendar-hack probe CANNOT pass readiness
        good_rows = [
            "train,2015,cases,all,100,98,80,120",
            "train,2016,cases,all,130,126,100,155",
            "train,2017,cases,all,160,155,125,190",
            "train,2018,cases,all,190,185,150,225",
            "rolling_fold1,2019,cases,all,220,214,175,260",
        ]
        (sneaky / "output").mkdir(parents=True)
        (sneaky / "output" / "prototype_fit.csv").write_text(
            "split,period,metric,stratum,observed,modeled,ci_low,ci_high\n" + "\n".join(good_rows) + "\n",
            encoding="utf-8",
        )
        (sneaky / "output" / "prototype_diagnostics.json").write_text(
            json.dumps({"charter": "Sneaky", "filtering_used": False, "free_run_train_r2": 0.99}),
            encoding="utf-8",
        )
        sc_sn = _score_single_prototype(sneaky, "Sneaky")
        # Hygiene warnings are advisory metadata for the independent Autopsy critic, not a hard AST disqualification
        assert sc_sn["hygiene_warnings"] and "calendar_hack_suspected" not in sc_sn["readiness_failures"]
        # Scored probes strictly outrank empty/unscored probes in _prototype_rank_key
        from v3.consortium import _prototype_rank_key
        empty_probe = {"eligible_winner": False, "evidence_available": False, "readiness_failures": ["missing_prototype_diagnostics"], "pre_holdout_metrics": {}}
        scored_probe = {"eligible_winner": False, "evidence_available": True, "readiness_failures": ["negative_free_run_train_r2:-1.633", "low_benchmark_pass_rate:0.33"], "pre_holdout_metrics": {"rolling_wape": 0.98}}
        assert _prototype_rank_key(scored_probe) < _prototype_rank_key(empty_probe)

        # Legitimate word-bounded data tables remain clean
        clean = root / "clean_data"
        (clean / "model").mkdir(parents=True)
        (clean / "model" / "prototype_engine.py").write_text(
            "def run(year, beta, df, forcing_table, obs, campaign_schedule):\n"
            "    if year == 2021:\n"
            "        a = forcing_table[year] * 0.5\n"
            "        b = df['val'].iloc[0] * 0.5\n"
            "        c = obs[year] * 0.5\n"
            "        d = campaign_schedule[year] * 0.5\n"
            "        return a + b + c + d\n"
            "    return beta\n",
            encoding="utf-8",
        )
        assert check_lab_probe_hygiene(clean) == []

    # 2. _probe_improved_enough strict math checks
    base_roll = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.020", "rolling_loses_to_persistence"],
        "pre_holdout_metrics": {"rolling_wape": 0.80, "train_wape": 0.30, "train_r2": -0.02},
        "reported_diagnostics": {"free_run_train_r2": -0.02},
    }]
    # Apples-to-oranges: probe has NO rolling WAPE and low train_wape=0.10, plus tiny -0.02 -> -0.015 wiggle -> REJECT!
    probe_apples = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.015", "missing_rolling_origin_evaluation"],
        "pre_holdout_metrics": {"train_wape": 0.10, "train_r2": -0.015},
        "reported_diagnostics": {"free_run_train_r2": -0.015},
    }]
    imp_ao, _ = _probe_improved_enough(base_roll, probe_apples)
    assert imp_ao is False

    # Regressing probe (introduces conservation_failure even while cutting rolling WAPE by 50%) -> REJECT!
    probe_regress = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.010", "conservation_failure:conservation_ok=false"],
        "pre_holdout_metrics": {"rolling_wape": 0.35, "train_r2": -0.01},
        "reported_diagnostics": {"free_run_train_r2": -0.01},
    }]
    imp_reg, _ = _probe_improved_enough(base_roll, probe_regress)
    assert imp_reg is False

    # Extra readiness failure count (3 > 2) -> REJECT!
    probe_more_fails = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.01", "rolling_loses_to_persistence", "amplitude_collapse:flagged"],
        "pre_holdout_metrics": {"rolling_wape": 0.35, "train_r2": -0.01},
        "reported_diagnostics": {"free_run_train_r2": -0.01},
    }]
    imp_mf, _ = _probe_improved_enough(base_roll, probe_more_fails)
    assert imp_mf is False

    # Genuine >= 15% SSE reduction on negative R2 (-1.0 -> -0.60 => 0.40 / 2.0 = 20%, abs_gain=0.40 >= 0.05) -> ACCEPT!
    base_neg = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-1.000", "rolling_loses_to_persistence"],
        "pre_holdout_metrics": {"rolling_wape": 0.80, "train_r2": -1.0},
        "reported_diagnostics": {"free_run_train_r2": -1.0},
    }]
    probe_sse = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.600", "rolling_loses_to_persistence"],
        "pre_holdout_metrics": {"rolling_wape": 0.78, "train_r2": -0.60},
        "reported_diagnostics": {"free_run_train_r2": -0.60},
    }]
    imp_sse, rsn_sse = _probe_improved_enough(base_neg, probe_sse)
    assert imp_sse is True and "free_run_r2_improved" in rsn_sse

    # Genuine >= 15% strict rolling improvement (0.80 -> 0.60 = 25%) -> ACCEPT!
    probe_roll_ok = [{
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.980", "rolling_loses_to_persistence"],
        "pre_holdout_metrics": {"rolling_wape": 0.60, "train_r2": -0.98},
        "reported_diagnostics": {"free_run_train_r2": -0.98},
    }]
    imp_ro, rsn_ro = _probe_improved_enough(base_neg, probe_roll_ok)
    assert imp_ro is True and "rolling_wape_improved" in rsn_ro


def test_p1_p2_lab_wall_cap_spend_cap_fallback_execution_failed_and_prompts() -> None:
    """Verify Wave-1 wall-cap skip, pre-wave spend reservation, clean fallback restaging, execution_failed, and prompts."""
    improved_not_ready_rows = [
        "train,2015,cases,all,100,160,120,200",
        "train,2016,cases,all,130,150,110,190",
        "train,2017,cases,all,160,145,105,185",
        "train,2018,cases,all,190,135,95,175",
        "rolling_fold1,2019,cases,all,220,130,90,170",
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Wall-cap skips Wave 1 when remaining runway (minus 180s reserve) < 120s!
        ran_w1 = {"n": 0}
        orch_w, wa_w, wb_w, bo_w = _make_lab_orch(
            root / "wall_skip",
            max_rounds=2,
            builder_fn=lambda **_: (ran_w1.__setitem__("n", ran_w1["n"] + 1), {"rc": 0, "cost_usd": 1.0, "final_text": "ok"})[1],
        )
        orch_w._run_deadline_mono = time.monotonic() + 250.0  # 250 - 180 = 70s < 120s!
        sb_w = run_upfront_lab(orch_w, "Test", work_a=wa_w, work_b=wb_w, bakeoff=bo_w, autopsy_md="fallback")
        assert ran_w1["n"] == 0
        assert sb_w["waves_executed"] == 0 and sb_w["stop_reason"] == "lab_wall_cap"

        # 2. Spend-cap stops before over-committing Wave 2 when Wave 1 spent $18.00 (rem $4.00 < $5.50)
        wave_calls: list[str] = []

        def b_expensive(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            wave_calls.append(tag)
            _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.45})
            return {"rc": 0, "cost_usd": 9.0, "final_text": "ok"}

        orch_sp, wa_sp, wb_sp, bo_sp = _make_lab_orch(root / "spend_stop", max_rounds=2, builder_fn=b_expensive)
        sb_sp = run_upfront_lab(orch_sp, "Test", work_a=wa_sp, work_b=wb_sp, bakeoff=bo_sp, autopsy_md="fallback")
        assert sb_sp["waves_executed"] == 1
        assert sb_sp["stop_reason"] == "lab_spend_cap"
        assert all("_w1_" in t for t in wave_calls)

        # 3. Spend-cap trims Wave 2 batch from 2 -> 1 when Wave 1 spent $14.00 (rem $8.00 -> 1 probe @ $5.50)
        trim_calls: list[str] = []

        def b_trim(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            trim_calls.append(tag)
            _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.45})
            return {"rc": 0, "cost_usd": 7.0, "final_text": "ok"}

        orch_tr, wa_tr, wb_tr, bo_tr = _make_lab_orch(root / "spend_trim", max_rounds=2, builder_fn=b_trim)
        sb_tr = run_upfront_lab(orch_tr, "Test", work_a=wa_tr, work_b=wb_tr, bakeoff=bo_tr, autopsy_md="fallback")
        w2_calls = [t for t in trim_calls if "_w2_" in t]
        assert sb_tr["waves_executed"] == 2 and len(w2_calls) == 1, (sb_tr, trim_calls)

        # 4. Peer fallback re-stages a clean probe_dir and records error under fallback tag/sid if fallback raises!
        fb_saw_residue = {"dirty": None}

        def peer_dirty(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            (cwd / "model" / "stale_residue.py").write_text("# dirty residue\n", encoding="utf-8")
            return {"rc": 1, "cost_usd": 0.1, "final_text": "failed"}

        def builder_fb_raises(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            if tag.endswith("_fallback"):
                fb_saw_residue["dirty"] = (cwd / "model" / "stale_residue.py").exists()
                raise RuntimeError("fallback_boom")
            _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -1.30})
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch_fb, wa_fb, wb_fb, bo_fb = _make_lab_orch(
            root / "fb_err", max_rounds=1, builder_fn=builder_fb_raises, peer_fn=peer_dirty,
        )
        run_upfront_lab(orch_fb, "Test", work_a=wa_fb, work_b=wb_fb, bakeoff=bo_fb, autopsy_md="fallback")
        assert fb_saw_residue["dirty"] is False, "Fallback did not re-stage clean probe_dir!"
        fb_stages = [s for s in orch_fb.stages if str(s.get("stage", "")).endswith("_fallback")]
        assert len(fb_stages) == 1 and fb_stages[0]["session_id"].endswith("_fallback") and "fallback_boom" in str(fb_stages[0].get("error"))

        # 5. bakeoff["execution_failed"] is True ONLY when ALL charter + lab runners failed AND zero usable artifacts exist
        app_ef, logs_ef, state_ef = root / "ef_app", root / "ef_logs", root / "ef_state"
        for sub in ("data_collected", "model", "output"):
            (app_ef / sub).mkdir(parents=True)
        (app_ef / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")

        def fail_builder(*, tag: str, cwd: Path | None = None, **_: Any) -> dict[str, Any]:
            if tag == "stage15_physics_memo":
                ((cwd or app_ef) / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
                return {"rc": 0, "cost_usd": 0.1, "final_text": "ok"}
            return {"rc": 1, "cost_usd": 0.1, "final_text": "boom"}

        orch_ef = V3Orchestrator(
            V3Config(app_dir=app_ef, log_dir=logs_ef, state_dir=state_ef, enable_holdout_seal=False, enable_upfront_lab=True, max_upfront_lab_rounds=1),
            builder_runner=fail_builder,
            peer_runner=lambda **kw: {"rc": 1, "cost_usd": 0.1, "final_text": "peer_boom"},
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
        )
        _, _, _, bo_ef, _, _ = run_consortium_and_autopsy(orch_ef, "Test", is_deep=False, budget_scale=1.0)
        assert bo_ef["execution_failed"] is True

        # If a runner succeeded with rc=0 (even with empty outputs), execution_failed MUST remain False
        app_ok, logs_ok, state_ok = root / "ok_app", root / "ok_logs", root / "ok_state"
        for sub in ("data_collected", "model", "output"):
            (app_ok / sub).mkdir(parents=True)
        (app_ok / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
        orch_ok = V3Orchestrator(
            V3Config(app_dir=app_ok, log_dir=logs_ok, state_dir=state_ok, enable_holdout_seal=False, enable_upfront_lab=False),
            builder_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": "ok"},
            peer_runner=lambda **_: {"rc": 1, "cost_usd": 0.1, "final_text": "err"},
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
        )
        _, _, _, bo_ok, _, _ = run_consortium_and_autopsy(orch_ok, "Test", is_deep=False, budget_scale=1.0)
        assert bo_ok["execution_failed"] is False

        # 6. force_budget=True forwarded when _call_builder supports it, omitted gracefully on minimal mock stubs
        seen_fb_flags: list[bool] = []
        orch_fb2, wa_fb2, wb_fb2, bo_fb2 = _make_lab_orch(
            root / "force_b", max_rounds=1,
            builder_fn=lambda *, tag, cwd, **_: (
                _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.5}),
                {"rc": 0, "cost_usd": 0.5, "final_text": "ok"},
            )[1],
        )
        orig_cb = orch_fb2._call_builder

        def cb_with_force(*args: Any, force_budget: bool = False, **kwargs: Any) -> dict[str, Any]:
            seen_fb_flags.append(force_budget)
            return orig_cb(*args, **kwargs)

        orch_fb2._call_builder = cb_with_force  # type: ignore[method-assign]
        run_upfront_lab(orch_fb2, "Test", work_a=wa_fb2, work_b=wb_fb2, bakeoff=bo_fb2, autopsy_md="fallback")
        assert seen_fb_flags and all(flag is True for flag in seen_fb_flags), seen_fb_flags

        # 7. Unexpected per-probe scoring exception is caught & marked failed instead of aborting the Lab run
        orch_ex, wa_ex, wb_ex, bo_ex = _make_lab_orch(
            root / "score_exc", max_rounds=1,
            builder_fn=lambda *, tag, cwd, **_: (
                _write_proto(cwd, improved_not_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.5}),
                {"rc": 0, "cost_usd": 0.5, "final_text": "ok"},
            )[1],
        )
        real_score = _score_single_prototype

        def flaky_score(wdir: Path, lbl: str) -> dict[str, Any]:
            if "_p1_" in lbl:
                raise OverflowError("simulated_overflow")
            return real_score(wdir, lbl)

        with mock.patch("v3.consortium._score_single_prototype", side_effect=flaky_score):
            sb_ex = run_upfront_lab(orch_ex, "Test", work_a=wa_ex, work_b=wb_ex, bakeoff=bo_ex, autopsy_md="fallback")
        assert sb_ex["n_probes_run"] == 2
        p1_key = [k for k in sb_ex["probes"] if "_p1_" in k][0]
        assert sb_ex["probes"][p1_key]["ready_for_calibration"] is False
        assert any("probe_scoring_error:OverflowError" in f for f in sb_ex["probes"][p1_key]["readiness_failures"])

    # 8. Prompt templates include n_benchmarks_scored/benchmarks and blocked calibration prefix
    assert "n_benchmarks_scored" in STAGE2A_CONSORTIUM_CHARTER_PROMPT and "`benchmarks`" in STAGE2A_CONSORTIUM_CHARTER_PROMPT
    assert "n_benchmarks_scored" in STAGE2A_UPFRONT_LAB_PROMPT and "`benchmarks`" in STAGE2A_UPFRONT_LAB_PROMPT
    assert "[NOT EVALUATED — CALIBRATION BLOCKED]" in STAGE5_BLOCKED_DIAGNOSTIC_PROMPT


def test_upfront_lab_wave1_autopsy_critic_synthesis_and_base_copy() -> None:
    """Verify Wave-1 -> Wave-2 critic autopsy runs with timeout_s, parses custom/probe_key bases, and copies Wave-1 model code."""
    w1_improved_rows = [
        "train,2015,cases,all,100,150,110,190",
        "train,2016,cases,all,130,145,105,185",
        "train,2017,cases,all,160,140,100,180",
        "train,2018,cases,all,190,135,95,175",
        "rolling_fold1,2019,cases,all,220,145,105,185",
    ]
    w2_ready_rows = [
        "train,2015,cases,all,100,101,85,120",
        "train,2016,cases,all,130,128,105,155",
        "train,2017,cases,all,160,162,130,195",
        "train,2018,cases,all,190,188,155,220",
        "rolling_fold1,2019,cases,all,220,218,180,255",
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        critic_calls: list[dict[str, Any]] = []
        w2_copied_markers: dict[str, bool] = {}

        def critic_fn(*, tag: str, prompt: str, timeout_s: int | None = None, **_: Any) -> dict[str, Any]:
            critic_calls.append({"tag": tag, "timeout_s": timeout_s, "prompt": prompt})
            if tag == "stage2a_lab_wave1_autopsy":
                payload = {
                    "wave1_synthesis_note": "Wave 1 p1 fixed forcing crosswalk; combine with p2 dispersion.",
                    "lab_hypotheses": [
                        {
                            "id": "Synth_Alpha",
                            "base_charter": "w1_p1_Lab_1",
                            "target_failure_code": "negative_free_run_train_r2",
                            "single_mechanism_change": "Add susceptible replenishment coupling on top of w1_p1_Lab_1.",
                            "expected_observable_signature": "Positive train R2 and rolling WAPE < persistence.",
                            "forbidden_shortcuts": ["no holdout access"],
                        },
                        {
                            "id": "Synth_Beta",
                            "base_charter": "Lab_2",
                            "target_failure_code": "rolling_loses_to_persistence",
                            "single_mechanism_change": "Combine Lab_2 stochastic forcing with empirical seasonality.",
                            "expected_observable_signature": "Rolling WAPE beats persistence.",
                            "forbidden_shortcuts": ["no holdout access"],
                        },
                    ],
                }
                return {"rc": 0, "cost_usd": 0.25, "final_text": "```json\n" + json.dumps(payload) + "\n```"}
            return {"rc": 0, "cost_usd": 0.2, "final_text": "## Upfront Lab Winning Synthesis\nCleared."}

        def builder_fn(*, tag: str, cwd: Path, **_: Any) -> dict[str, Any]:
            if "_w1_p1_" in tag:
                _write_proto(cwd, w1_improved_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.40})
                (cwd / "model" / "w1_p1_marker.py").write_text("W1_P1 = True\n", encoding="utf-8")
            elif "_w1_p2_" in tag:
                _write_proto(cwd, w1_improved_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": -0.45})
                (cwd / "model" / "w1_p2_marker.py").write_text("W1_P2 = True\n", encoding="utf-8")
            else:
                w2_copied_markers[tag] = (
                    (cwd / "model" / "w1_p1_marker.py").is_file()
                    if "Synth_Alpha" in tag
                    else (cwd / "model" / "w1_p2_marker.py").is_file()
                )
                _write_proto(cwd, w2_ready_rows, {"charter": tag, "filtering_used": False, "free_run_train_r2": 0.96})
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        orch, wa, wb, bo = _make_lab_orch(root / "w1_autopsy", max_rounds=2, builder_fn=builder_fn, critic_fn=critic_fn)
        sb = run_upfront_lab(orch, "Test", work_a=wa, work_b=wb, bakeoff=bo, autopsy_md="fallback")

        assert sb["waves_executed"] == 2
        assert sb["status"] == "ready"
        w1_critic = [c for c in critic_calls if c["tag"] == "stage2a_lab_wave1_autopsy"]
        assert len(w1_critic) == 1
        assert w1_critic[0]["timeout_s"] is not None and 45 <= w1_critic[0]["timeout_s"] <= 180
        assert "advisory_hygiene_warnings" in w1_critic[0]["prompt"]
        assert any("Synth_Alpha" in k for k in sb["probes"])
        assert any("Synth_Beta" in k for k in sb["probes"])
        assert w2_copied_markers and all(w2_copied_markers.values()), w2_copied_markers
        assert (orch.log_dir / "consortium" / "lab" / "wave1_autopsy.txt").is_file()


def test_lab_readiness_rejects_zero_train_row_observation_only_probe() -> None:
    """Regression: observation-only probes with n_train_rows=0 / missing fit CSV cannot pass ready_for_calibration."""
    obs_only = {
        "model_py_files": ["observation_only_probe.py"],
        "diagnostics_present": True,
        "fit_csv_present": False,
        "pre_holdout_metrics": {"n_train_rows": 0, "n_train_periods": 0, "n_rolling_rows": 0},
        "reported_diagnostics": {"probe_type": "observation_only", "free_run_train_r2": None, "n_benchmarks_scored": 0},
    }
    ok_obs, fails_obs = evaluate_lab_readiness(obs_only)
    assert not ok_obs
    assert "insufficient_train_fit_rows:0" in fails_obs, fails_obs

    # Even if prose JSON claims positive R2, a scored probe with fit_csv_present=False & n_train_rows=0 fails
    no_csv = {
        "model_py_files": ["prototype_engine.py"],
        "diagnostics_present": True,
        "fit_csv_present": False,
        "pre_holdout_metrics": {"n_train_rows": 0},
        "reported_diagnostics": {"free_run_train_r2": 0.92},
    }
    ok_nocsv, fails_nocsv = evaluate_lab_readiness(no_csv)
    assert not ok_nocsv
    assert "insufficient_train_fit_rows:0" in fails_nocsv, fails_nocsv

    # Synthetic dict omitting n_train_rows AND omitting all quantitative fit metrics also fails
    empty_metrics = {
        "model_py_files": ["prototype_engine.py"],
        "diagnostics_present": True,
        "pre_holdout_metrics": {},
        "reported_diagnostics": {"notes": "no quantitative fit"},
    }
    ok_empty, fails_empty = evaluate_lab_readiness(empty_metrics)
    assert not ok_empty
    assert "missing_fit_evaluation" in fails_empty, fails_empty


def test_probe_improved_enough_uses_parent_charter_not_exploding_sibling() -> None:
    """v4.4 regression: A Wave-1 probe cutting rolling WAPE -45% on Base A (3 fails) must NOT be discarded
    because exploding sibling Base B had 2 fails with 13.9 rolling WAPE."""
    base_a = {
        "charter": "A",
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.29", "rolling_loses_to_persistence", "amplitude_collapse:mod=12/obs=35"],
        "pre_holdout_metrics": {"rolling_wape": 2.97, "train_wape": 0.80, "train_r2": 0.04},
        "reported_diagnostics": {"free_run_train_r2": -0.29},
    }
    base_b = {
        "charter": "B",
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-5.75", "rolling_loses_to_persistence"],
        "pre_holdout_metrics": {"rolling_wape": 13.89, "train_wape": 1.40, "train_r2": -5.75},
        "reported_diagnostics": {"free_run_train_r2": -5.75},
    }
    probe_a_improved = {
        "charter": "w1_p1_Lab_1",
        "hypothesis": {"base_charter": "A"},
        "evidence_available": True,
        "readiness_failures": ["negative_free_run_train_r2:-0.05", "rolling_loses_to_persistence", "amplitude_collapse:mod=5/obs=35"],
        "pre_holdout_metrics": {"rolling_wape": 1.62, "train_wape": 0.83, "train_r2": 0.23},
        "reported_diagnostics": {"parent_charter": "A", "free_run_train_r2": -0.05},
    }
    improved, reason = _probe_improved_enough([base_a, base_b], [probe_a_improved])
    assert improved is True and reason.startswith("rolling_wape_improved:"), (improved, reason)

    # A probe that adds a NEW readiness failure relative to its OWN parent A (4 > 3) MUST still be rejected!
    probe_a_regressed = dict(probe_a_improved)
    probe_a_regressed["readiness_failures"] = list(probe_a_improved["readiness_failures"]) + ["tail_explosion:mean/med=9.0"]
    imp_bad, rsn_bad = _probe_improved_enough([base_a, base_b], [probe_a_regressed])
    assert imp_bad is False and rsn_bad == "regressed_or_severe_new_failure", (imp_bad, rsn_bad)


def test_zero_domain_literals_in_v42_modified_modules() -> None:
    """Guardrail: zero disease, pathogen, drug, vaccine, or country literals in v4.2 v3/ modules."""
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|chlamydia|pertussis|"
        r"typhoid|cholera|rabies|hpv|mpox|lassa|hiv|polio|influenza|ebola|zika|covid|rotavirus|"
        r"meningococcal|amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsv|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|kerala|colombia|china|sweden|kenya|india|uganda|tanzania|europe)\b",
        re.I,
    )
    for rel in (
        "v3/consortium.py",
        "v3/prompts/templates.py",
        "v3/orchestrator.py",
        "v3/cli.py",
        "v3/_verifier/calibration.py",
        "v3/brief_format.py",
        "v3/claim_review.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"
