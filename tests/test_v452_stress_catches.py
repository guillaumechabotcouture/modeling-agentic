#!/usr/bin/env python3
"""Unit and adversarial tests for v4.5.2 live stress-suite catches (S1-S4 + Polio/Measles)
plus 3-model adversarial review hardening (Claude, Codex gpt-6.3-astra, Gemini):
1. holdout_seal.py: Benign prose notes (inline brackets / S4 reporting summaries) & outcome-scoped
   posterior summaries pass with holdout_looks=1, while refit claims, raw draw runs, sci-notation
   arrays, list-wrapped notes, parameter-stem posterior keys, inverted CIs, and holdout_posterior_draws.csv
   all hard-latch holdout_looks=2.
2. repro.py: Clean-room calibration_fit.csv shipped-vs-regenerated parity + coupling probe
   per-slice L1 WAPE, signed bias, relative-span anti-flat, paired CI aliases, fade-out/signed FP safety,
   and 5% mild-tail tolerance on large (>=20-row) stochastic tables.
3. consortium.py / orchestrator.py / templates.py: Apples-to-apples non-negative free-run WAPE gain
   with baseline-clamped rolling non-regression; verified honest_structural_abstention early-stop
   (never firing on timed-out or incomplete status) + decision_trace recording; zero domain literals.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import v3  # noqa: E402
from tests.test_v3_verifier import _write_valid_workspace  # noqa: E402
from tests.test_v443_freeze_lever_audit import _make_sealed_workspace  # noqa: E402
from v3 import consortium, holdout_seal, verifier  # noqa: E402
from v3.orchestrator import V3Config, V3Orchestrator  # noqa: E402
from v3.prompts import templates  # noqa: E402


# ---------------------------------------------------------------------------
# FIX 1: holdout_seal.py — Benign prose notes & posterior summaries (S4 catch)
# ---------------------------------------------------------------------------

def test_v452_holdout_seal_benign_prose_and_posterior_summaries_pass(tmp_path: Path) -> None:
    mgr = _make_sealed_workspace(tmp_path / "ws_s4_benign")
    ho_p = tmp_path / "ws_s4_benign" / "output" / "holdout_eval.json"
    ho_payload = {
        "refit_after_unlock": False,
        "wape": 0.0526,
        "forecast_note": (
            "Frozen Stage-2a H2 medians [894, 893, 897] match output/pre_unlock_holdout_predictions.csv "
            "against observed counts [950, 976, 888] (n = 3, p = 0.14, WAPE = 0.0526, WIS = 28.41). "
            "No parameters were re-estimated or refitted after unlock; observed: 950, modeled: 894, coverage: 1.0."
        ),
        "posterior_note": None,
        "assumption_explanation": "Coverage default 0.80 and 1-year horizon applied without refit (n = 24 clusters, p = 0.14).",
        "ve_posterior_median": 0.5845,
        "ve_posterior_mean": 0.5851,
        "ve_posterior_sd": 0.043,
        "posterior_median_cases": 894.0,
        "posterior_predictive_cases": 894.0,
        "cfr_posterior_median": 0.01685,
        "cfr_posterior_95ci": [0.01282, 0.02126],
        "ve_posterior_ci": {"lo": 0.5012, "hi": 0.6704},
        "ve_posterior_interval": [0.5012, 0.6704],
        "cfr_posterior": {
            "median": 0.01685,
            "mean": 0.0169,
            "95ci": [0.01282, 0.02126],
            "units": "deaths per reported case",
            "note": "Frozen Stage-2a posterior summary [0.0128, 0.0213]; no refit.",
        },
        "ve_posterior_summary": {
            "median": 0.5845,
            "ci_low": 0.5012,
            "ci_high": 0.6704,
        },
    }
    ho_p.write_text(json.dumps(ho_payload, indent=2), encoding="utf-8")

    hard_hits, schema_hits = holdout_seal._scan_post_unlock_payload(ho_payload)
    assert hard_hits == [] and schema_hits == []

    integ = mgr.verify_frozen_integrity()
    assert integ["ok"] is True and integ["core_ok"] is True, integ
    led = mgr.record_post_unlock_evaluation(label="verify_s4_benign")
    assert led["holdout_looks"] == 1


def test_v452_holdout_seal_adversarial_smuggling_and_state_file_latch(tmp_path: Path) -> None:
    exploits = [
        {"forecast_note": "Frozen summary {\"beta\": 0.42, \"gamma\": 0.11}"},
        {"forecast_note": "Raw draws [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]"},
        {"forecast_note": "Raw draws [1.1e-2, 1.2e-2, 1.3e-2, 1.4e-2, 1.5e-2, 1.6e-2, 1.7e-2]"},
        {"forecast_note": ", ".join(f"{0.01 * i:.2f}" for i in range(30))},
        {"forecast_note": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
        {"forecast_note": ["Refitted parameters on 2022 holdout"]},
        {"notes": "Refitted on 2022 holdout {\"beta\": 0.45}"},
        {"posterior_note": "No constraints were imposed and we refitted beta=0.41, sigma=0.09"},
        {"posterior_note": "No convergence issues and refitted on 2022 holdout"},
        {"posterior_note": '"beta": 0.45, "gamma": 0.12'},
        {"posterior_note": "beta=[0.41, 0.49]"},
        {"forecast_note": "No refit before unlock, however refitted on 2022 holdout"},
        {"forecast_note": "x" * 1250},
        {"re_estimated_ve_posterior_median": 0.45},
        {"recalibration_posterior": {"median": 0.45}},
        {"beta_posterior_median": 0.45},
        {"beta_posterior": {"median": 0.45, "ci95": [0.38, 0.52]}},
        {"posterior_distribution": {"median": 0.12}},
        {"cfr_posterior": {"beta": 0.45, "median": 0.017}},
        {"cfr_posterior": {"median": [0.01, 0.02]}},
        {"cfr_posterior": {"ci95": [0.03, 0.01]}},
        {"cfr_posterior": {"note": "Recalibrated after holdout unlock"}},
        {"posterior_beta": 0.45},
        {"posterior": {"median": 0.017, "ci95": [0.012, 0.021]}},
    ]
    for idx, bad in enumerate(exploits):
        mgr = _make_sealed_workspace(tmp_path / f"ws_s4_adv_{idx}")
        (tmp_path / f"ws_s4_adv_{idx}" / "output" / "holdout_eval.json").write_text(
            json.dumps(bad), encoding="utf-8",
        )
        integ = mgr.verify_frozen_integrity()
        assert integ["ok"] is False and integ["core_ok"] is False, (idx, bad, integ)
        led = mgr.record_post_unlock_evaluation(label=f"adv_{idx}")
        assert led["holdout_looks"] == 2, (idx, bad, led)

    # Codex P1: output/holdout_posterior_draws.csv written post-unlock MUST latch holdout_looks=2!
    mgr_csv = _make_sealed_workspace(tmp_path / "ws_ho_post_csv")
    (tmp_path / "ws_ho_post_csv" / "output" / "holdout_posterior_draws.csv").write_text(
        "draw,beta\n0,0.45\n1,0.46\n", encoding="utf-8",
    )
    assert mgr_csv.verify_frozen_integrity()["core_ok"] is False
    assert mgr_csv.record_post_unlock_evaluation(label="ho_post_csv")["holdout_looks"] == 2

    # Codex P0 #3: mutating a pre-existing calibration.json.holdout_eval.beta_posterior_median post-unlock MUST latch holdout_looks=2!
    ws_pre = tmp_path / "ws_pre_beta_ho"
    mgr_pre = _make_sealed_workspace(ws_pre, pre_cal_extra={"holdout_eval": {"beta_posterior_median": 0.42}})
    cal_pre_p = ws_pre / "output" / "calibration.json"
    cal_pre = json.loads(cal_pre_p.read_text(encoding="utf-8"))
    cal_pre["holdout_eval"]["beta_posterior_median"] = 0.82
    cal_pre_p.write_text(json.dumps(cal_pre), encoding="utf-8")
    assert mgr_pre.verify_frozen_integrity()["core_ok"] is False
    assert mgr_pre.record_post_unlock_evaluation(label="mutated_pre_beta")["holdout_looks"] == 2


# ---------------------------------------------------------------------------
# FIX 2: repro.py — Stochastic / multi-model coupling probe parity (S1 catch)
# ---------------------------------------------------------------------------

def _build_coupling_ws(
    ws: Path,
    cal_rows: list[tuple[str, str, str, float, float, float | None, float | None]],
    probe_train: dict[str, float],
    *,
    regen_cal_override: str | None = None,
) -> None:
    _write_valid_workspace(ws)
    has_ci = any(lo is not None and hi is not None for *_, lo, hi in cal_rows)
    if has_ci:
        lines = ["period,stratum,metric,split,observed,modeled,ci_low,ci_high"]
        for per, strat, met, obs, mod, lo, hi in cal_rows:
            lines.append(f"{per},{strat},{met},train,{obs},{mod},{'' if lo is None else lo},{'' if hi is None else hi}")
    else:
        lines = ["period,stratum,metric,split,observed,modeled"]
        for per, strat, met, obs, mod, _, _ in cal_rows:
            lines.append(f"{per},{strat},{met},train,{obs},{mod}")
    (ws / "output" / "calibration_fit.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (ws / "model" / "engine.py").write_text(
        "def v3_coupling_probe(data_dir=None):\n"
        "    return {\n"
        "        'same_engine_verified': True,\n"
        "        'historical_intervention_present': False,\n"
        "        'expected_effect_within_window': False,\n"
        "        'max_rel_diff_zero_vs_observed': 0.0,\n"
        "        'counterfactual_direction_ok': True,\n"
        "        'zero_ve_max_rel_diff': 0.0,\n"
        "        'zero_uptake_max_rel_diff': 0.0,\n"
        f"        'status_quo_train_modeled': {probe_train!r},\n"
        "    }\n",
        encoding="utf-8",
    )
    cal_csv_txt = regen_cal_override if regen_cal_override is not None else (ws / "output" / "calibration_fit.csv").read_text(encoding="utf-8")
    cal_json_txt = (ws / "output" / "calibration.json").read_text(encoding="utf-8")
    scen_txt = (ws / "output" / "scenarios.csv").read_text(encoding="utf-8")
    sens_txt = (ws / "output" / "sensitivity.json").read_text(encoding="utf-8")
    ans_txt = (ws / "output" / "answer.json").read_text(encoding="utf-8")
    (ws / "model" / "reproduce.py").write_text(
        "import os, pathlib\n"
        "out = pathlib.Path(os.environ.get('DMB_OUT_DIR', 'output'))\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        f"(out / 'calibration_fit.csv').write_text({cal_csv_txt!r}, encoding='utf-8')\n"
        f"(out / 'calibration.json').write_text({cal_json_txt!r}, encoding='utf-8')\n"
        f"(out / 'scenarios.csv').write_text({scen_txt!r}, encoding='utf-8')\n"
        f"(out / 'sensitivity.json').write_text({sens_txt!r}, encoding='utf-8')\n"
        f"(out / 'answer.json').write_text({ans_txt!r}, encoding='utf-8')\n",
        encoding="utf-8",
    )


def test_v452_coupling_probe_stochastic_ensemble_pi_parity_and_shim_rejection(tmp_path: Path) -> None:
    # 1. Real S1-like stochastic multi-model ensemble -> PASS!
    s1_rows = [
        ("1944", "CityA", "annual_cases", 9000, 8380.0, 800.0, 15050.0),
        ("1945", "CityA", "annual_cases", 23000, 22210.0, 620.0, 32090.0),
        ("1946", "CityA", "annual_cases", 5200, 5667.0, 1185.0, 18990.0),
        ("1947", "CityA", "annual_cases", 36000, 35504.0, 24985.0, 44956.0),
        ("1948", "CityA", "annual_cases", 26000, 27515.0, 12395.0, 40187.0),
        ("1949", "CityA", "annual_cases", 31000, 32942.0, 21283.0, 47296.0),
    ]
    s1_probe = {
        "annual_cases|CityA|1944": 10200.0,  # +17.8% vs max (outside 15%, inside CI)
        "annual_cases|CityA|1945": 24149.0,
        "annual_cases|CityA|1946": 3948.5,   # -30.3% (outside 15%, inside CI)
        "annual_cases|CityA|1947": 37767.5,
        "annual_cases|CityA|1948": 22500.0,  # -18.2% (outside 15%, inside CI)
        "annual_cases|CityA|1949": 30505.5,
    }
    ws_ok = tmp_path / "ws_s1_ok"
    _build_coupling_ws(ws_ok, s1_rows, s1_probe)
    rep_ok = verifier.verify_workspace(ws_ok, stage="full", run_repro=True, write_report=False)
    assert "COUPLING_FAIL" not in rep_ok["hard_codes"], rep_ok
    assert rep_ok["metrics"].get("host_coupling_train_pi_matched") == 3
    assert rep_ok["metrics"].get("host_coupling_train_max_slice_l1_rel_diff", 1.0) < 0.15

    # 2. Legitimate small-city fade-out trough (rv=0, ci=[0,150], probe=12) + strictly matched signed metric -> PASS!
    fade_rows = [
        ("1944", "TownB", "annual_cases", 5, 0.0, 0.0, 150.0),
        ("1945", "TownB", "annual_cases", 740, 750.0, 200.0, 1500.0),
        ("1944", "TownB", "net_delta", 10.0, 10.0, 5.0, 15.0),
        ("1945", "TownB", "net_delta", -10.0, -10.0, -15.0, -5.0),
    ]
    fade_probe = {
        "annual_cases|TownB|1944": 12.0,
        "annual_cases|TownB|1945": 760.0,
        "net_delta|TownB|1944": 10.01,
        "net_delta|TownB|1945": -9.99,
    }
    ws_fade = tmp_path / "ws_fade_ok"
    _build_coupling_ws(ws_fade, fade_rows, fade_probe)
    rep_fade = verifier.verify_workspace(ws_fade, stage="full", run_repro=True, write_report=False)
    assert "COUPLING_FAIL" not in rep_fade["hard_codes"], rep_fade

    # 3. Large (>=20-row) stochastic table with 1 mild 95%-PI tail exceedance -> PASS!
    big_rows = [(str(1940 + i), "CityA", "annual_cases", 1000 + 200 * (i % 5), 1000.0 + 200.0 * (i % 5), 600.0 + 150.0 * (i % 5), 1600.0 + 250.0 * (i % 5)) for i in range(24)]
    big_probe = {f"annual_cases|CityA|{1940 + i}": (1000.0 + 200.0 * (i % 5)) for i in range(24)}
    big_probe["annual_cases|CityA|1940"] = 1750.0  # mildly above hi=1600, within 2*(hi-lo)
    ws_big = tmp_path / "ws_big_ok"
    _build_coupling_ws(ws_big, big_rows, big_probe)
    rep_big = verifier.verify_workspace(ws_big, stage="full", run_repro=True, write_report=False)
    assert "COUPLING_FAIL" not in rep_big["hard_codes"], rep_big

    # 4. Codex P0: reproduce.py regenerating tampered/widened calibration_fit.csv -> REPRO_FAIL!
    widened_csv = (
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
        + "\n".join(f"{p},{s},{m},train,{o},{mv},0.0,{mv * 5.0}" for p, s, m, o, mv, _, _ in s1_rows)
        + "\n"
    )
    ws_tamp = tmp_path / "ws_repro_tamper"
    _build_coupling_ws(ws_tamp, s1_rows, s1_probe, regen_cal_override=widened_csv)
    rep_tamp = verifier.verify_workspace(ws_tamp, stage="full", run_repro=True, write_report=False)
    assert any("calibration_fit.csv train rows mismatching" in h for h in rep_tamp["hard_failures"]), rep_tamp["hard_failures"]

    # 5. Adversarial decoupled shims MUST ALL FAIL COUPLING_FAIL:
    #    (a) deterministic no-CI >15%, (b) outside PI on small table, (c) wrong aggregate scale,
    #    (d) unbounded sponge CI, (e) flat+eps shim, (f) anti-phase swap, (g) multi-stratum cancel,
    #    (h) opposite-sign cancel, (i) fractional rate 0.01 -> 0.11!
    adversarial_cases = [
        ("det_no_ci", [(p, s, m, o, mv, None, None) for p, s, m, o, mv, _, _ in s1_rows], s1_probe),
        ("outside_pi", s1_rows, {**s1_probe, "annual_cases|CityA|1947": 10000.0}),
        ("wrong_scale", [(p, s, m, o, mv, 0.2 * mv, 3.0 * mv) for p, s, m, o, mv, _, _ in s1_rows], {f"{m}|{s}|{p}": 2.2 * mv for p, s, m, _, mv, _, _ in s1_rows}),
        ("sponge_ci", [(p, s, m, o, mv, 0.0, 1e9) for p, s, m, o, mv, _, _ in s1_rows], s1_probe),
        ("flat_eps", [(p, s, m, o, mv, 1000.0, 50000.0) for p, s, m, o, mv, _, _ in s1_rows], {f"{m}|{s}|{p}": 22000.0 + 1e-4 * i for i, (p, s, m, _, _, _, _) in enumerate(s1_rows)}),
        ("antiphase", [("1", "A", "m", 10, 10.0, 0.0, 100.0), ("2", "A", "m", 90, 90.0, 0.0, 100.0), ("3", "A", "m", 20, 20.0, 0.0, 100.0), ("4", "A", "m", 80, 80.0, 0.0, 100.0)], {"m|A|1": 90.0, "m|A|2": 10.0, "m|A|3": 80.0, "m|A|4": 20.0}),
        ("strat_cancel", [("1", "N", "m", 10000, 10000.0, 1000.0, 25000.0), ("2", "N", "m", 12000, 12000.0, 1000.0, 25000.0), ("1", "S", "m", 10000, 10000.0, 1000.0, 25000.0), ("2", "S", "m", 12000, 12000.0, 1000.0, 25000.0)], {"m|N|1": 18000.0, "m|N|2": 21600.0, "m|S|1": 2000.0, "m|S|2": 2400.0}),
        ("signed_inv", [("1", "A", "d", 10, 10.0, -15.0, 15.0), ("2", "A", "d", -10, -10.0, -15.0, 15.0)], {"d|A|1": -10.0, "d|A|2": 10.0}),
        ("frac_rate", [("1", "A", "r", 0.01, 0.01, 0.0, 0.02), ("2", "A", "r", 0.01, 0.01, 0.0, 0.02)], {"r|A|1": 0.11, "r|A|2": 0.01}),
    ]
    for nm, rows_c, probe_c in adversarial_cases:
        ws_c = tmp_path / f"ws_adv_{nm}"
        _build_coupling_ws(ws_c, rows_c, probe_c)
        rep_c = verifier.verify_workspace(ws_c, stage="full", run_repro=True, write_report=False)
        assert "COUPLING_FAIL" in rep_c["hard_codes"], (nm, rep_c["hard_codes"], rep_c["warnings"])


# ---------------------------------------------------------------------------
# FIX 3: Upfront Lab WAPE gain, unresolved feasibility gate & exogenous CV
# ---------------------------------------------------------------------------

def test_v452_lab_wape_gain_and_honest_abstention_repair_cap(tmp_path: Path) -> None:
    # 1. _probe_improved_enough: apples-to-apples non-negative free-run WAPE gain + strict rolling guard
    base = [{
        "charter": "A", "evidence_available": True,
        "readiness_failures": ["rolling_loses_to_persistence", "amplitude_collapse"],
        "pre_holdout_metrics": {"train_wape": 0.40, "rolling_wape": 1.20, "train_r2": 0.70},
        "reported_diagnostics": {"filtering_used": False, "free_run_train_r2": 0.70},
    }]
    good_wape = [{
        "charter": "w1_p1", "evidence_available": True,
        "hypothesis": {"base_charter": "A"},
        "readiness_failures": ["rolling_loses_to_persistence", "amplitude_collapse"],
        "pre_holdout_metrics": {"train_wape": 0.28, "rolling_wape": 1.22, "train_r2": 0.73},
        "reported_diagnostics": {"filtering_used": False, "free_run_train_r2": 0.73},
    }]
    ok, rsn = consortium._probe_improved_enough(base, good_wape)
    assert ok is True and rsn.startswith("free_run_wape_improved:"), (ok, rsn)

    # Rejects: (a) rolling regression >10%, (b) apples-to-oranges self-reported WAPE, (c) filtered probe missing free-run WAPE,
    # (d) negative WAPE, (e) 0.0 -> 0.18 rolling regression, (f) compounding Wave-2 rolling regression vs baseline
    for label, b_list, w_list, parents in [
        ("roll_reg", base, [{**good_wape[0], "pre_holdout_metrics": {"train_wape": 0.28, "rolling_wape": 1.50, "train_r2": 0.73}}], None),
        ("mixed_metric", base, [{**good_wape[0], "pre_holdout_metrics": {"train_wape": 0.42, "reported_free_run_wape": 0.25, "rolling_wape": 1.20, "train_r2": 0.70}}], None),
        ("filtered_omit", base, [{**good_wape[0], "pre_holdout_metrics": {"train_wape": 0.10, "rolling_wape": 1.20, "train_r2": 0.70}, "reported_diagnostics": {"filtering_used": True, "free_run_train_r2": 0.70}}], None),
        ("neg_wape", base, [{**good_wape[0], "pre_holdout_metrics": {"train_wape": -0.10, "rolling_wape": 1.20, "train_r2": 0.70}}], None),
        ("zero_roll_reg", [{**base[0], "pre_holdout_metrics": {"train_wape": 0.40, "rolling_wape": 0.0, "train_r2": 0.70}}], [{**good_wape[0], "pre_holdout_metrics": {"train_wape": 0.28, "rolling_wape": 0.18, "train_r2": 0.73}}], None),
        ("compound_w2", [{**base[0], "pre_holdout_metrics": {"train_wape": 0.50, "rolling_wape": 1.00, "train_r2": 0.70}}], [{**good_wape[0], "hypothesis": {"base_charter": "w1_p1"}, "pre_holdout_metrics": {"train_wape": 0.25, "rolling_wape": 1.19, "train_r2": 0.72}}], [{**good_wape[0], "probe_key": "w1_p1", "pre_holdout_metrics": {"train_wape": 0.38, "rolling_wape": 1.09, "train_r2": 0.71}}]),
    ]:
        ok_x, rsn_x = consortium._probe_improved_enough(b_list, w_list, parent_entries=parents)
        assert ok_x is False, (label, ok_x, rsn_x)

    # 2. Orchestrator: repair 1 improves WAPE (bypassing diminishing returns) while keeping explicit honest
    #    structural abstention -> cal_i=2 hits honest_structural_abstention and logs decision_trace!
    def _run_abst_case(case_dir: Path, *, timeout_repair1: bool, status_label: str) -> tuple[dict[str, Any], list[str], dict[str, str], str]:
        app, logs, state = case_dir / "app", case_dir / "logs", case_dir / "state"
        seen: list[str] = []
        prompts_seen: dict[str, str] = {}
        v_n = {"i": 0}

        def _builder(*, tag: str, prompt: str, resume: bool = False, budget: float = 1.0, timeout_s: int | None = None, cwd: Path | None = None, **_: Any) -> dict[str, Any]:
            seen.append(tag)
            prompts_seen[tag] = prompt
            w = cwd or app
            (w / "data_collected").mkdir(parents=True, exist_ok=True)
            (w / "model").mkdir(parents=True, exist_ok=True)
            (w / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (w / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
            elif tag == "stage15_physics_memo":
                (w / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
            elif tag in ("stage2a_consortium_A", "stage2a_consortium_B") or tag.startswith("stage2a_upfront_lab_"):
                (w / "model" / "prototype_engine.py").write_text("x = 1\n", encoding="utf-8")
                (w / "output" / "prototype_fit.csv").write_text(
                    "split,period,metric,stratum,observed,modeled,ci_low,ci_high\n"
                    "train,2015,cases,all,100,220,160,280\n"
                    "train,2016,cases,all,130,190,140,240\n"
                    "train,2017,cases,all,160,150,110,190\n"
                    "train,2018,cases,all,190,110,80,150\n"
                    "rolling_fold1,2019,cases,all,220,65,30,105\n",
                    encoding="utf-8",
                )
                (w / "output" / "prototype_diagnostics.json").write_text(
                    json.dumps({"charter": tag, "filtering_used": False, "free_run_train_r2": -1.3}),
                    encoding="utf-8",
                )
            elif tag.startswith("stage2a_"):
                (w / "output" / "calibration.json").write_text(
                    json.dumps({"stage2a_status": {"ready_for_policy_runs": False, "status": status_label}}),
                    encoding="utf-8",
                )
                if tag == "stage2a_cal_repair_1" and timeout_repair1:
                    return {"rc": 124, "timed_out": True, "cost_usd": 0.5, "final_text": "timed out"}
            return {"rc": 0, "timed_out": False, "cost_usd": 0.5, "final_text": "ok"}

        def _verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            v_n["i"] += 1
            # Strictly improve train_wape each step so diminishing-returns ratchet NEVER stops before iter 2!
            wape_v = max(0.05, 0.45 - 0.15 * v_n["i"])
            return {
                "stage": stage,
                "ok": False,
                "hard_failures": ["Stage 2a declared ready_for_policy_runs=false"],
                "hard_codes": ["STAGE2A_STATUS_NOT_READY"],
                "metrics": {"train_wape": wape_v},
            }

        meta = V3Orchestrator(
            V3Config(
                app_dir=app, log_dir=logs, state_dir=state, mode="deep",
                enable_stage125_gate=False, enable_holdout_seal=False,
                enable_g1_structural_autopsy=False, max_cal_repairs=4,
                enable_upfront_lab=True, max_upfront_lab_rounds=2, stop_after="calibration_review",
            ),
            builder_runner=_builder,
            peer_runner=lambda **kw: _builder(**kw),
            critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=_verify,
        ).run("Honest abstention cap test")
        trace_txt = (logs / "decision_trace.jsonl").read_text(encoding="utf-8") if (logs / "decision_trace.jsonl").is_file() else ""
        return meta, seen, prompts_seen, trace_txt

    meta_ok, seen_ok, prompts_ok, trace_ok = _run_abst_case(tmp_path / "case_honest", timeout_repair1=False, status_label="blocked_structural")
    assert meta_ok["upfront_lab"]["lab_unresolved_mechanisms"] is True
    assert "MANDATORY FAST STRUCTURAL FEASIBILITY PRE-GATE" in prompts_ok["stage2a_model_calibrate"]
    assert [t for t in seen_ok if t.startswith("stage2a_cal_repair_")] == ["stage2a_cal_repair_1"]
    assert "honest_structural_abstention" in trace_ok

    # Timed-out repair 1 MUST NOT stop early as honest_structural_abstention (must run cal_repair_2 handoff!)
    _, seen_tmo, _, trace_tmo = _run_abst_case(tmp_path / "case_tmo", timeout_repair1=True, status_label="blocked_structural")
    assert [t for t in seen_tmo if t.startswith("stage2a_cal_repair_")] == ["stage2a_cal_repair_1", "stage2a_cal_repair_2"]
    assert "honest_structural_abstention" not in trace_tmo

    # Incomplete status MUST NOT stop early as honest_structural_abstention
    _, seen_inc, _, trace_inc = _run_abst_case(tmp_path / "case_inc", timeout_repair1=False, status_label="incomplete")
    assert [t for t in seen_inc if t.startswith("stage2a_cal_repair_")] == ["stage2a_cal_repair_1", "stage2a_cal_repair_2"]
    assert "honest_structural_abstention" not in trace_inc


def test_v452_prompts_version_ast_and_zero_domain_literals() -> None:
    assert tuple(int(x) for x in v3.__version__.split(".")[:3]) >= (4, 5, 2)
    plugin = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__
    assert "observed exogenous non-outcome covariates" in templates.STAGE2A_PROMPT
    assert "covariate-conditioned rolling skill" in templates.STAGE15_PHYSICS_MEMO_PROMPT

    for py_path in sorted((REPO_ROOT / "v3").rglob("*.py")):
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path), feature_version=(3, 10))

    forbidden = (
        "covid", "omicron", "ukhsa", "england", "wales", "london", "exeter",
        "polio", "measles", "ethiopia", "pakistan", "afghanistan",
    )
    for rel in ("v3/holdout_seal.py", "v3/_verifier/repro.py", "v3/consortium.py", "v3/orchestrator.py", "v3/prompts/templates.py"):
        low = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
        for tok in forbidden:
            assert tok not in low, f"Domain literal {tok!r} leaked into {rel}"
