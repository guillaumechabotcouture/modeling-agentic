#!/usr/bin/env python3
"""Self-tests for v3/verifier.py covering all gates + all 4 P0 overnight regression fixes + zero-domain-literal guard."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import verifier


def _write_valid_workspace(root: Path, *, use_cache_shortcut: bool = False) -> None:
    """Create a minimal, clean, fully valid v3 workspace fixture."""
    (root / "data_collected").mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(parents=True, exist_ok=True)
    (root / "output").mkdir(parents=True, exist_ok=True)

    raw_data = b"period,observed\n2015,100\n2016,120\n2017,150\n2018,140\n2019,160\n2020,170\n"
    (root / "data_collected" / "series.csv").write_bytes(raw_data)
    sha = hashlib.sha256(raw_data).hexdigest()
    (root / "data_collected" / "manifest.json").write_text(
        json.dumps({
            "files": [{
                "filename": "series.csv",
                "source": "Synthetic Primary Registry",
                "source_url": "https://example.org/series.csv",
                "url": "https://example.org/series.csv",
                "sha256": sha,
            }]
        }),
        encoding="utf-8",
    )
    (root / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "comparators": ["SOC", "StrategyA"],
            "train_holdout_split": "train 2015-2019, holdout 2020-2022",
            "perspectives": ["health_system", "societal"],
            "horizons": ["10y"],
        }),
        encoding="utf-8",
    )

    # Valid 8-slot model_spec.yaml with matching types & posterior median
    (root / "output" / "model_spec.yaml").write_text(
        yaml.safe_dump({
            "model_type": "Deterministic compartmental model",
            "population": {"total": 1000000},
            "compartments": ["S", "I", "R"],
            "parameters": {"beta": {"post_median": 0.42}, "gamma": {"value": 0.1}},
            "interventions": ["SOC", "StrategyA"],
            "time_horizon": {"years": 10},
            "outcomes": ["cases", "deaths", "cost_usd"],
            "calibration": {"method": "AMIS/IMIS", "train": "2015-2019", "holdout": "2020-2022"},
        }),
        encoding="utf-8",
    )

    (root / "output" / "bibliography.json").write_text(
        json.dumps({
            "papers": [
                {"id": "p1", "title": "Study 1", "doi": "10.1000/test1"},
                {"id": "p2", "title": "Study 2", "doi": "10.1000/test2"},
                {"id": "p3", "title": "Study 3", "doi": "10.1000/test3"},
            ],
            "parameters": [
                {"name": "p1", "value": 0.8, "units": "prob", "source": "p1"},
                {"name": "p2", "value": 0.2, "units": "rate", "source": "p2"},
                {"name": "p3", "value": 50.0, "units": "usd", "source": "p3"},
                {"name": "p4", "value": 10.0, "units": "days", "source": "p1"},
            ],
        }),
        encoding="utf-8",
    )

    (root / "output" / "calibration.json").write_text(
        json.dumps({
            "ess": 850.0,
            "rhat_max": 1.01,
            "identifiability": {
                "n_free_params": 2,
                "n_train_obs": 10,
                "obs_per_param": 5.0,
                "n_data_constrained": 2,
                "n_prior_dominated": 0,
                "fraction_prior_dominated": 0.0,
                "prior_dominated_params": [],
                "boundary_hits": [],
                "parameters": {
                    "beta": {"post_median": 0.42, "variance_contraction": 0.82, "boundary_mass": 0.01},
                },
            },
        }),
        encoding="utf-8",
    )

    cal_rows = [
        {"period": 2015, "stratum": "national", "metric": "cases", "split": "train", "observed": 100, "modeled": 102, "ci_low": 80, "ci_high": 125},
        {"period": 2016, "stratum": "national", "metric": "cases", "split": "train", "observed": 120, "modeled": 118, "ci_low": 95, "ci_high": 145},
        {"period": 2017, "stratum": "national", "metric": "cases", "split": "train", "observed": 150, "modeled": 148, "ci_low": 120, "ci_high": 175},
        {"period": 2018, "stratum": "national", "metric": "cases", "split": "train", "observed": 140, "modeled": 142, "ci_low": 115, "ci_high": 170},
        {"period": 2019, "stratum": "national", "metric": "cases", "split": "train", "observed": 160, "modeled": 158, "ci_low": 130, "ci_high": 185},
        {"period": 2020, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 170, "modeled": 168, "ci_low": 140, "ci_high": 200},
        {"period": 2021, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 185, "modeled": 180, "ci_low": 150, "ci_high": 215},
        {"period": 2022, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 195, "modeled": 192, "ci_low": 160, "ci_high": 230},
    ]
    with (root / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cal_rows[0].keys()))
        w.writeheader()
        w.writerows(cal_rows)

    scen_rows = [
        {"scenario": "SOC", "metric": "total_cases", "perspective": "health_system", "point": 50000, "ci_low": 42000, "ci_high": 58000},
        {"scenario": "SOC", "metric": "total_deaths", "perspective": "health_system", "point": 500, "ci_low": 400, "ci_high": 620},
        {"scenario": "SOC", "metric": "total_cost_usd", "perspective": "health_system", "point": 10000000, "ci_low": 8500000, "ci_high": 11500000},
        {"scenario": "StrategyA", "metric": "total_cases", "perspective": "health_system", "point": 35000, "ci_low": 29000, "ci_high": 41000},
        {"scenario": "StrategyA", "metric": "total_deaths", "perspective": "health_system", "point": 340, "ci_low": 270, "ci_high": 420},
        {"scenario": "StrategyA", "metric": "total_cost_usd", "perspective": "health_system", "point": 14500000, "ci_low": 12000000, "ci_high": 17000000},
        {"scenario": "StrategyA", "metric": "icer_usd_per_daly", "perspective": "health_system", "point": 1250, "ci_low": 900, "ci_high": 1800},
    ]
    with (root / "output" / "scenarios.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scen_rows[0].keys()))
        w.writeheader()
        w.writerows(scen_rows)

    (root / "output" / "sensitivity.json").write_text(json.dumps({"tornado": [{"param": "beta", "spread": 250}]}), encoding="utf-8")
    (root / "output" / "answer.json").write_text(
        json.dumps({
            "recommended_strategy": "StrategyA",
            "scalar_outputs": {
                "soc_cases": {"point": 50000, "ci_low": 42000, "ci_high": 58000},
                "strat_a_cases": {"point": 35000, "ci_low": 29000, "ci_high": 41000},
                "icer": {"point": 1250, "ci_low": 900, "ci_high": 1800},
            },
            "thresholds": {"break_even_price_usd": 4.25},
        }),
        encoding="utf-8",
    )

    body = (
        "# Synthetic Modeling Report\n\n"
        "Status quo produces 50,000 cases and 500 deaths at $10.0M cost. "
        "StrategyA reduces burden to 35,000 cases and 340 deaths at $14.5M cost, yielding an ICER of $1,250/DALY "
        "and a break-even unit price of $4.25. Calibrated beta median is 0.42 (DOI 10.1000/test1).\n\n"
        + ("Detailed methodological documentation and sensitivity analysis context. " * 140)
    )
    (root / "output" / "report.md").write_text(body, encoding="utf-8")
    (root / "output" / "fig1_calibration_holdout.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    (root / "output" / "fig2_ce_plane.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)

    if use_cache_shortcut:
        (root / "model" / "cached_post.pkl").write_bytes(b"fake_cache")
        repro_code = (
            "import os, pathlib, csv\n"
            "assert pathlib.Path('model/cached_post.pkl').is_file(), 'requires pre-saved cache!'\n"
            "out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
        )
    else:
        repro_code = (
            "import os, pathlib, csv\n"
            "data_p = pathlib.Path(os.environ['DMB_DATA_DIR']) / 'series.csv'\n"
            "assert data_p.is_file()\n"
            "with data_p.open(newline='', encoding='utf-8') as f:\n"
            "  obs_rows = list(csv.DictReader(f))\n"
            "base = sum(float(r['observed']) for r in obs_rows)\n"
            "scale = round(base * (50000.0 / 840.0))  # 840 * (50000/840) = 50000 computed from input CSV\n"
            "out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "rows = [\n"
            "  {'scenario': 'SOC', 'metric': 'total_cases', 'perspective': 'health_system', 'point': scale, 'ci_low': round(scale*0.84), 'ci_high': round(scale*1.16)},\n"
            "  {'scenario': 'SOC', 'metric': 'total_deaths', 'perspective': 'health_system', 'point': round(scale*0.01), 'ci_low': round(scale*0.008), 'ci_high': round(scale*0.0124)},\n"
            "  {'scenario': 'SOC', 'metric': 'total_cost_usd', 'perspective': 'health_system', 'point': round(scale*200), 'ci_low': round(scale*170), 'ci_high': round(scale*230)},\n"
            "  {'scenario': 'StrategyA', 'metric': 'total_cases', 'perspective': 'health_system', 'point': round(scale*0.70), 'ci_low': round(scale*0.58), 'ci_high': round(scale*0.82)},\n"
            "  {'scenario': 'StrategyA', 'metric': 'total_deaths', 'perspective': 'health_system', 'point': round(scale*0.0068), 'ci_low': round(scale*0.0054), 'ci_high': round(scale*0.0084)},\n"
            "  {'scenario': 'StrategyA', 'metric': 'total_cost_usd', 'perspective': 'health_system', 'point': round(scale*290), 'ci_low': round(scale*240), 'ci_high': round(scale*340)},\n"
            "  {'scenario': 'StrategyA', 'metric': 'icer_usd_per_daly', 'perspective': 'health_system', 'point': 1250, 'ci_low': 900, 'ci_high': 1800},\n"
            "]\n"
            "with (out / 'scenarios.csv').open('w', newline='', encoding='utf-8') as f:\n"
            "  w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))\n"
            "  w.writeheader()\n"
            "  w.writerows(rows)\n"
            "import json\n"
            "(out / 'calibration.json').write_text(json.dumps({'ess': 850.0, 'rhat_max': 1.01}), encoding='utf-8')\n"
            "cal_r = [{'period': r['period'], 'stratum': 'national', 'metric': 'cases', 'split': 'train' if int(r['period']) < 2020 else 'holdout', 'observed': r['observed'], 'modeled': r['observed'], 'ci_low': float(r['observed'])*0.8, 'ci_high': float(r['observed'])*1.2} for r in obs_rows]\n"
            "cal_r += [{'period': 2021, 'stratum': 'national', 'metric': 'cases', 'split': 'holdout', 'observed': 185, 'modeled': 180, 'ci_low': 150, 'ci_high': 215}, {'period': 2022, 'stratum': 'national', 'metric': 'cases', 'split': 'holdout', 'observed': 195, 'modeled': 192, 'ci_low': 160, 'ci_high': 230}]\n"
            "with (out / 'calibration_fit.csv').open('w', newline='', encoding='utf-8') as f:\n"
            "  w = csv.DictWriter(f, fieldnames=list(cal_r[0].keys()))\n"
            "  w.writeheader()\n"
            "  w.writerows(cal_r)\n"
            "(out / 'sensitivity.json').write_text(json.dumps({'tornado': [{'param': 'beta', 'spread': 250}]}), encoding='utf-8')\n"
            "(out / 'answer.json').write_text(json.dumps({'recommended_strategy': 'StrategyA'}), encoding='utf-8')\n"
        )
    (root / "model" / "reproduce.py").write_text(repro_code, encoding="utf-8")


def test_valid_workspace_passes() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        rep = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert rep["ok"], f"Expected PASS, got failures: {rep['hard_failures']}"
        assert rep["metrics"]["model_spec_slots_valid"] == "8/8"
        assert rep["metrics"]["answer_report_numeric_match_pct"] == 100.0


def test_p0_fix1_recursive_answer_json_traceability() -> None:
    """P0 #1: Missing nested headline numbers outside scalar_outputs MUST hard-fail."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        ans = json.loads((root / "output" / "answer.json").read_text(encoding="utf-8"))
        ans["extra_thresholds"] = {"unreported_a": 98765.0, "unreported_b": 43210.0}
        (root / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
        rep = verifier.verify_workspace(root, stage="full", run_repro=False)
        assert not rep["ok"]
        assert any("traceability gap" in f for f in rep["hard_failures"]), rep["hard_failures"]


def test_p0_fix2_negative_burden_and_ambiguous_signed_naming() -> None:
    """P0 #2: Signed impact metrics (*_averted) crossing zero PASS; negative unsigned burden or logistics cost MUST hard-fail."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        # 1. Legitimate averted metric whose 95% UI crosses zero MUST PASS
        with (root / "output" / "scenarios.csv").open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["StrategyA", "dalys_averted", "health_system", 250, -120, 600])
            w.writerow(["StrategyA", "inc_cases", "health_system", -15000, -21000, -9000])
        rep_ok = verifier.verify_workspace(root, stage="full", run_repro=False)
        assert rep_ok["ok"], f"Signed impact metrics falsely rejected: {rep_ok['hard_failures']}"

        # 2. Negative total_program_logistics_cost ('log' substring must NOT exempt 'logistics'!) MUST hard-fail
        with (root / "output" / "scenarios.csv").open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["StrategyA", "total_program_logistics_cost", "health_system", -50, -80, -10])
        rep = verifier.verify_workspace(root, stage="full", run_repro=False)
        assert not rep["ok"]
        assert any("non-negative metric" in f for f in rep["hard_failures"]), rep["hard_failures"]


def test_p0_fix3_cleanroom_blocks_cached_pickle_shortcut() -> None:
    """P0 #3: Clean-room offline repro copies only .py sources so pre-saved .pkl caches MUST fail."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root, use_cache_shortcut=True)
        rep = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep["ok"]
        assert any("clean-room offline reproduce.py failed" in f for f in rep["hard_failures"]), rep["hard_failures"]


def test_p0_fix4_model_spec_type_and_cross_file_parity() -> None:
    """P0 #4: Dict compartments in model_spec.yaml AND cross-file posterior drift MUST hard-fail."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        ms = yaml.safe_load((root / "output" / "model_spec.yaml").read_text(encoding="utf-8"))
        ms["compartments"] = {"infection": ["S", "I", "R"]}  # dict instead of list (Malaria Wave 2 bug!)
        ms["parameters"]["beta"]["post_median"] = 0.89  # cross-file drift vs 0.42 in calibration.json (RSV Wave 3A bug!)
        (root / "output" / "model_spec.yaml").write_text(yaml.safe_dump(ms), encoding="utf-8")
        rep = verifier.verify_workspace(root, stage="full", run_repro=False)
        assert not rep["ok"]
        assert any("field-type mismatch" in f for f in rep["hard_failures"]), rep["hard_failures"]
        assert any("cross-file posterior mismatch" in f for f in rep["hard_failures"]), rep["hard_failures"]


def test_gated_pi_ratio_and_amplitude_collapse() -> None:
    """Verify volatile accurate stream warns on >12x PI ratio while flat-line collapse hard-fails."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        # Replace train rows with flat-line collapse on volatile observed series
        flat_rows = [
            {"period": 2015, "stratum": "national", "metric": "cases", "split": "train", "observed": 10, "modeled": 50, "ci_low": 20, "ci_high": 90},
            {"period": 2016, "stratum": "national", "metric": "cases", "split": "train", "observed": 20, "modeled": 51, "ci_low": 20, "ci_high": 90},
            {"period": 2017, "stratum": "national", "metric": "cases", "split": "train", "observed": 180, "modeled": 52, "ci_low": 20, "ci_high": 90},
            {"period": 2018, "stratum": "national", "metric": "cases", "split": "train", "observed": 15, "modeled": 51, "ci_low": 20, "ci_high": 90},
            {"period": 2019, "stratum": "national", "metric": "cases", "split": "train", "observed": 250, "modeled": 53, "ci_low": 20, "ci_high": 90},
            {"period": 2020, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 100, "modeled": 55, "ci_low": 20, "ci_high": 90},
        ]
        with (root / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            w.writeheader()
            w.writerows(flat_rows)
        rep = verifier.verify_workspace(root, stage="cal", run_repro=False)
        assert not rep["ok"]
        # v4.7.0 Bucket C pruning: amplitude collapse warns for Stage 4a visual critic while pooled train WAPE (>0.65) hard-fails.
        assert any("low-amplitude / phase-attenuated fit" in w for w in rep["warnings"]), rep["warnings"]
        assert any("pooled train WAPE" in f or "poor in-sample training fit" in f for f in rep["hard_failures"]), rep["hard_failures"]


def test_v330_empty_dir_repro_catches_skipped_calibration() -> None:
    """v3.3.0 Lesson 4a: reproduce.py skipping calibration.json/calibration_fit.csv in empty DMB_OUT_DIR MUST hard-fail."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        src = (root / "model" / "reproduce.py").read_text(encoding="utf-8")
        # Strip calibration regeneration lines so only scenarios.csv/sensitivity.json/answer.json get written
        stripped = src.split("(out / 'calibration.json')")[0] + "(out / 'sensitivity.json').write_text('{}')\n(out / 'answer.json').write_text('{}')\n"
        (root / "model" / "reproduce.py").write_text(stripped, encoding="utf-8")
        rep = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep["ok"]
        assert any("empty DMB_OUT_DIR failed to regenerate" in f for f in rep["hard_failures"]), rep["hard_failures"]
        assert "calibration.json" in rep["metrics"]["repro_missing_artifacts"]
        assert "calibration_fit.csv" in rep["metrics"]["repro_missing_artifacts"]


def test_zero_domain_literals_in_v3_verifier() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    targets = [REPO_ROOT / "v3" / "verifier.py"] + sorted((REPO_ROOT / "v3" / "_verifier").glob("*.py"))
    for fp in targets:
        txt = fp.read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {fp.relative_to(REPO_ROOT)}"


def run_self_tests() -> None:
    tests = [
        test_valid_workspace_passes,
        test_p0_fix1_recursive_answer_json_traceability,
        test_p0_fix2_negative_burden_and_ambiguous_signed_naming,
        test_p0_fix3_cleanroom_blocks_cached_pickle_shortcut,
        test_p0_fix4_model_spec_type_and_cross_file_parity,
        test_gated_pi_ratio_and_amplitude_collapse,
        test_v330_empty_dir_repro_catches_skipped_calibration,
        test_zero_domain_literals_in_v3_verifier,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_verifier: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
