#!/usr/bin/env python3
"""Unit, adversarial, and end-to-end integration tests for Issues #522 (post-freeze bolt-ons,
treated-vs-billed flow conservation, clean-room reconciliation, multi-lever critic enforcement)
and #523 (spurious holdout_looks=2 on post-unlock RCT/holdout replays without unfreezing Stage-2a state)."""
from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v3_verifier import _write_valid_workspace  # noqa: E402
from v3 import holdout_seal, snapshots, verifier  # noqa: E402
from v3._verifier.common import classify_hard_failure_code  # noqa: E402
from v3.orchestrator import V3Config, V3Orchestrator  # noqa: E402


def _make_sealed_workspace(root: Path, *, pre_cal_extra: dict[str, Any] | None = None) -> holdout_seal.HoldoutSealManager:
    (root / "data_collected").mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(parents=True, exist_ok=True)
    (root / "output").mkdir(parents=True, exist_ok=True)
    (root / "data_collected" / "series.csv").write_text(
        "year,cases\n2019,100\n2020,110\n2021,120\n2022,130\n2023,140\n",
        encoding="utf-8",
    )
    (root / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Synthetic policy evaluation",
            "holdout_seal": {
                "enabled": True,
                "rules": [{"glob": "series.csv", "column": "year", "op": ">=", "value": 2022}],
            },
        }),
        encoding="utf-8",
    )
    (root / "model" / "engine.py").write_text(
        "def simulate(params, lever=None):\n    return {'cases': 100.0}\n",
        encoding="utf-8",
    )
    (root / "model" / "reproduce.py").write_text(
        "import engine\ndef main():\n    return engine.simulate({'beta': 0.5})\n",
        encoding="utf-8",
    )
    cal = {
        "method": "AMIS",
        "ess": 800.0,
        "rhat_max": 1.01,
        "parameters": {"beta": {"post_median": 0.50, "post_95ci": [0.42, 0.58]}},
        "pre_calibration": {"status": "ok"},
    }
    if pre_cal_extra:
        cal.update(pre_cal_extra)
    (root / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    (root / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
        "2019,national,cases,train,100,99,85,112\n"
        "2020,national,cases,train,110,108,95,122\n",
        encoding="utf-8",
    )
    mgr = holdout_seal.HoldoutSealManager(root, state_dir=root / ".state")
    led = mgr.seal_from_contract(before_agent_access=True)
    assert led["seal_status"] == "sealed"
    ul = mgr.unlock_for_holdout()
    assert ul["seal_status"] == "unlocked" and ul["holdout_looks"] == 1
    return mgr


# ---------------------------------------------------------------------------
# ISSUE #523: Holdout single-look discipline + pre-unlock freeze immutability
# ---------------------------------------------------------------------------

def test_issue_523_post_unlock_rct_replay_and_holdout_eval_preserve_single_look(tmp_path: Path) -> None:
    """Issue #523: clean post-unlock RCT/holdout replays preserve holdout_looks=1; genuine refits & smuggling trip seal."""
    mgr = _make_sealed_workspace(tmp_path)

    # 1. Clean dedicated files output/holdout_eval.json, output/trial_replay.json, and output/trial_replay_draws.csv
    (tmp_path / "output" / "holdout_eval.json").write_text(
        json.dumps({"wape": 0.12, "ci_coverage": "2/2", "n_draws": 500, "was_refitted": False}),
        encoding="utf-8",
    )
    (tmp_path / "output" / "trial_replay.json").write_text(
        json.dumps({"rct_rr": 0.58, "posterior_predictive_95_ci": [0.49, 0.67], "no_refit": True}),
        encoding="utf-8",
    )
    (tmp_path / "output" / "trial_replay_draws.csv").write_text("draw,rr\n0,0.58\n1,0.61\n", encoding="utf-8")
    led1 = mgr.record_post_unlock_evaluation(label="after_separate_files")
    assert led1["holdout_looks"] == 1
    assert mgr.verify_frozen_integrity(led1)["ok"] is True

    # 2. Appending clean post-unlock replay blocks (incl. all Codex/Gemini/Claude benign key patterns) stays holdout_looks=1
    cal_p = tmp_path / "output" / "calibration.json"
    doc = json.loads(cal_p.read_text(encoding="utf-8"))
    doc["holdout_eval"] = {
        "wape": 0.11,
        "posterior_predictive_median": 135.2,
        "posterior_predictive_95_ci": [118.0, 152.0],
        "posterior_predictive_p95": 150.1,
        "posterior_predictive_coverage": 1.0,
        "holdout_posterior_predictive_mean": 136.0,
        "n_draws_scored": 500,
        "no_refit": True,
        "uses_frozen_posterior": True,
        "fitted_model_unchanged": True,
    }
    doc["trial_replay"] = {
        "trial_name": "Prospective Cluster Trial A",
        "trial_sample_size": 4200,
        "sample_size": {"control": 2100, "intervention": 2100},
        "trial_replay_n_draws": 500,
        "observed_rr": 0.61,
        "modeled_median": 0.59,
        "ppc_ci": [0.51, 0.68],
        "posterior_predictive_rr_median": 0.59,
        "was_refitted": False,
        "refit_performed": False,
    }
    doc["external_validation"] = {"covered": True, "posterior_predictive_mean": 0.60, "control_sample_size": 2100}
    cal_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # Adding an unblinded split row in calibration_fit.csv also preserves single look
    fit_p = tmp_path / "output" / "calibration_fit.csv"
    fit_p.write_text(
        fit_p.read_text(encoding="utf-8") + "2022,national,cases,unblinded,130,132,115,150\n",
        encoding="utf-8",
    )

    led2 = mgr.record_post_unlock_evaluation(label="after_clean_append")
    assert led2["holdout_looks"] == 1, led2["events"]
    assert mgr.verify_frozen_integrity(led2)["ok"] is True

    # 3. Every adversarial smuggling / refit payload inside trial_replay or standalone holdout_eval.json MUST fail integrity!
    adversarial_payloads = [
        ("posterior_mean", 0.99),
        ("was_refitted", True),
        ("refit_performed", True),
        ("no_refit", False),
        ("effective_sample_size", 850.0),
        ("n_refit_draws", 500),
        ("posterior_draws_sample_size", -0.25),
        ("posterior_predictive_mean", [[1.0, 2.0], [3.0, 4.0]]),
        ("fork_invariance", True),
        ("rhat_max", 1.00),
        ("stacking_weights", [0.6, 0.4]),
    ]
    for bad_k, bad_v in adversarial_payloads:
        bad_doc = json.loads(json.dumps(doc))
        bad_doc["trial_replay"][bad_k] = bad_v
        cal_p.write_text(json.dumps(bad_doc, indent=2), encoding="utf-8")
        assert mgr.verify_frozen_integrity()["ok"] is False, f"Failed to catch adversarial replay key {bad_k}={bad_v!r}"
    # Restore clean calibration.json, then verify smuggled refit inside standalone output/holdout_eval.json trips seal!
    cal_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    assert mgr.verify_frozen_integrity()["ok"] is True
    (tmp_path / "output" / "holdout_eval.json").write_text(
        json.dumps({"wape": 0.10, "was_refitted": True, "fitted_params": {"beta": 0.9}}),
        encoding="utf-8",
    )
    assert mgr.verify_frozen_integrity()["ok"] is False
    led_ho_tamper = mgr.record_post_unlock_evaluation(label="tampered_standalone_holdout_eval")
    assert led_ho_tamper["holdout_looks"] == 2


def test_issue_523_pre_unlock_trial_replay_stays_frozen_and_strict_single_look_enforced(tmp_path: Path) -> None:
    """Codex P0 #4, P1 #7/#8/#12 & Gemini P0 #1: pre-unlock Stage-2a trial_replay / rolling_origin.rct_validation
    MUST remain frozen, replay blocks cannot spoof verifier metrics, and strict_single_look enforces integrity."""
    pre_extra = {
        "rolling_origin": {"rct_validation": {"wape": 0.70}},
        "trial_replay": {"ess": 20.0, "rhat_max": 1.30},
        "rct_validation": {"post_median": 0.30},
    }
    mgr = _make_sealed_workspace(tmp_path / "ws_pre", pre_cal_extra=pre_extra)
    cal_p = tmp_path / "ws_pre" / "output" / "calibration.json"
    orig = json.loads(cal_p.read_text(encoding="utf-8"))

    # Mutating ANY of the pre-unlock blocks post-unlock MUST fail integrity and bump holdout_looks!
    mutations = [
        lambda d: d["rolling_origin"]["rct_validation"].__setitem__("wape", 0.05),
        lambda d: d["trial_replay"].__setitem__("ess", 1000.0),
        lambda d: d["trial_replay"].__setitem__("rhat_max", 1.00),
        lambda d: d["rct_validation"].__setitem__("post_median", 0.95),
    ]
    for idx, mut in enumerate(mutations):
        d = json.loads(json.dumps(orig))
        mut(d)
        cal_p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        assert mgr.verify_frozen_integrity()["ok"] is False, f"Pre-unlock mutation #{idx} bypassed freeze!"

    # Benign provenance string "posterior": "frozen Stage-2a draws, scored once, no refit" keeps holdout_looks=1,
    # while dict/list/refit-claiming "posterior" still fails frozen integrity!
    d_ok = json.loads(json.dumps(orig))
    d_ok["holdout_eval"] = {"split": "holdout", "n_rows": 6, "posterior": "frozen Stage-2a draws, scored once, no refit"}
    cal_p.write_text(json.dumps(d_ok, indent=2), encoding="utf-8")
    led_ok = mgr.record_post_unlock_evaluation(label="verify_posterior_str_note")
    assert led_ok["holdout_looks"] == 1 and mgr.verify_frozen_integrity()["ok"] is True, led_ok

    d_refit = json.loads(json.dumps(d_ok))
    d_refit["holdout_eval"]["posterior"] = "refitted on 2021-2023 holdout"
    cal_p.write_text(json.dumps(d_refit, indent=2), encoding="utf-8")
    assert mgr.verify_frozen_integrity()["ok"] is False

    d_dict = json.loads(json.dumps(d_ok))
    d_dict["holdout_eval"]["posterior"] = {"beta": 0.42}
    cal_p.write_text(json.dumps(d_dict, indent=2), encoding="utf-8")
    assert mgr.verify_frozen_integrity()["ok"] is False

    # Replay-local fork_invariance / convergence keys must NOT pollute verifier metrics
    ws_met = tmp_path / "ws_metrics"
    _write_valid_workspace(ws_met)
    cal_m = json.loads((ws_met / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal_m["trial_replay"] = {"fork_invariance": True, "ess": 9999.0}
    (ws_met / "output" / "calibration.json").write_text(json.dumps(cal_m), encoding="utf-8")
    vrep_m = verifier.verify_workspace(ws_met, stage="full", run_repro=False, write_report=False)
    assert "fork_invariance" not in vrep_m["metrics"], vrep_m["metrics"]

    # strict_single_look: true hard-fails HOLDOUT_LOOKS_MISMATCH when frozen_integrity_ok=False even with neutral report prose
    dc = yaml.safe_load((ws_met / "decision_contract.yaml").read_text(encoding="utf-8"))
    dc["holdout_seal"] = {"mode": "tabular_filter", "strict_single_look": True}
    (ws_met / "decision_contract.yaml").write_text(yaml.safe_dump(dc), encoding="utf-8")
    (ws_met / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"schema_version": "4.4", "seal_status": "unlocked", "holdout_looks": 2, "frozen_integrity_ok": False}),
        encoding="utf-8",
    )
    vrep_strict = verifier.verify_workspace(ws_met, stage="full", run_repro=False, write_report=False)
    assert not vrep_strict["ok"]
    assert "HOLDOUT_LOOKS_MISMATCH" in vrep_strict["hard_codes"], vrep_strict


# ---------------------------------------------------------------------------
# ISSUE #522 AC1: Frozen-engine probe precedence, pre-unlock gate & AST guards
# ---------------------------------------------------------------------------

def test_issue_522_frozen_probe_precedence_shadowing_and_pre_unlock_gate(tmp_path: Path) -> None:
    """Codex P0 #1 & Claude P0 #2/#3: pre-unlock stage='cal' catches missing knobs BEFORE unlock,
    and unfrozen engine_probe.py cannot shadow frozen engine.py v3_coupling_probe()."""
    ws = tmp_path / "ws_probe"
    _write_valid_workspace(ws)
    (ws / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Two-lever study",
            "train_holdout_split": "train <= 2019, holdout >= 2020",
            "perspectives": ["health_system"],
            "horizons": ["10y"],
            "policy_levers": [{"id": "L1", "label": "Lever 1"}, {"id": "L2", "label": "Lever 2"}],
        }),
        encoding="utf-8",
    )
    (ws / "model" / "engine.py").write_text(
        "def simulate(x):\n    return x\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {\n"
        "        'same_engine_verified': True,\n"
        "        'status_quo_scenarios': {'S0|dalys': 100.0},\n"
        "        'lever_knobs_in_frozen_engine': {'L1': True, 'L2': False},\n"
        "    }\n",
        encoding="utf-8",
    )

    # 1. Pre-unlock stage='cal' catches L2=False BEFORE holdout unlock!
    cal_rep = verifier.verify_workspace(ws, stage="cal", write_report=False)
    assert not cal_rep["ok"]
    assert "POST_FREEZE_BOLTON" in cal_rep["hard_codes"], cal_rep

    # 2. Adding an unfrozen engine_probe.py returning {} MUST NOT override frozen engine.py in stage='full'!
    (ws / "model" / "engine_probe.py").write_text(
        "def v3_coupling_probe(data_dir):\n    return {}\n",
        encoding="utf-8",
    )
    full_rep = verifier.verify_workspace(ws, stage="full", run_repro=True, write_report=False)
    assert not full_rep["ok"]
    assert "POST_FREEZE_BOLTON" in full_rep["hard_codes"], full_rep
    joined = " | ".join(full_rep["hard_failures"])
    assert "shadow" in joined and "L2=False" in joined, full_rep["hard_failures"]

    # 3. Pre-unlock stage='cal' catches list-typed or mismatched-key status_quo_train_modeled BEFORE holdout freeze!
    ws_list = tmp_path / "ws_probe_list"
    _write_valid_workspace(ws_list)
    (ws_list / "model" / "engine.py").write_text(
        "def simulate(x):\n    return x\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {'same_engine_verified': True, 'status_quo_train_modeled': [100.0, 110.0], 'status_quo_scenarios': ['S0']}\n",
        encoding="utf-8",
    )
    cal_list = verifier.verify_workspace(ws_list, stage="cal", write_report=False)
    assert not cal_list["ok"]
    assert "COUPLING_FAIL" in cal_list["hard_codes"], cal_list
    assert any("status_quo_train_modeled" in m and "non-empty dict" in m for m in cal_list["hard_failures"]), cal_list

    (ws_list / "model" / "engine.py").write_text(
        "def simulate(x):\n    return x\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {'same_engine_verified': True, 'status_quo_train_modeled': {'wrong_key_2020': 100.0}}\n",
        encoding="utf-8",
    )
    cal_badk = verifier.verify_workspace(ws_list, stage="cal", write_report=False)
    assert not cal_badk["ok"]
    assert any("matching 0 numeric split='train' rows" in m for m in cal_badk["hard_failures"]), cal_badk


def test_issue_522_post_freeze_bolton_detection_bypasses_and_zero_false_positives(tmp_path: Path) -> None:
    """Issue #522 AC1 + Gemini P0 #2/#3, Codex P1 #6/P2 #13, Claude P0 #1/#2:
    zero false positives on clean layouts + catches dotted/aliased/class/dict/tuple-RK4 bypasses."""
    # False-positive controls (MUST ALL have 0 hard failures):
    # A. Clean Stage-2b driver calling frozen engine + scipy.integrate.quad
    ws_ok = tmp_path / "clean"
    (ws_ok / "model").mkdir(parents=True)
    (ws_ok / "model" / "engine.py").write_text("def simulate(x):\n    return x * 2\n", encoding="utf-8")
    (ws_ok / "model" / "reproduce.py").write_text(
        "import engine, logging\nfrom scipy.integrate import quad\nlogger = logging.getLogger(__name__)\n"
        "def report_operator_split_cost():\n    k1, k2, k3, k4 = 0.1, 0.2, 0.3, 0.4\n"
        "    setattr(logger, 'custom_tag', 'ok')\n"
        "    return engine.simulate(1.0) + quad(lambda t: t, 0, 1)[0] + k1 + k4\n",
        encoding="utf-8",
    )
    h_ok, w_ok, m_ok = [], [], {}
    verifier.check_post_freeze_boltons(ws_ok, h_ok, w_ok, m_ok)
    assert h_ok == [], h_ok

    # B. Clean monolithic model/reproduce.py alongside model/__init__.py + model/data_utils.py (Gemini P0 #2!)
    ws_mono = tmp_path / "mono_with_init"
    (ws_mono / "model").mkdir(parents=True)
    (ws_mono / "model" / "__init__.py").write_text("", encoding="utf-8")
    (ws_mono / "model" / "data_utils.py").write_text("CONST = 42\ndef load_csv(p):\n    return []\n", encoding="utf-8")
    (ws_mono / "model" / "reproduce.py").write_text(
        "from scipy.integrate import solve_ivp\n"
        "def run():\n    return solve_ivp(lambda t, y: -y, [0, 1], [1.0])\n",
        encoding="utf-8",
    )
    h_m, w_m, m_m = [], [], {}
    verifier.check_post_freeze_boltons(ws_mono, h_m, w_m, m_m)
    assert h_m == [], h_m

    # C. Driver passing frozen engine.rhs directly to solve_ivp -> advisory warning ONLY, not hard failure (Claude P0 #1)
    ws_rhs = tmp_path / "solve_frozen_rhs"
    (ws_rhs / "model").mkdir(parents=True)
    (ws_rhs / "model" / "engine.py").write_text("def rhs(t, y):\n    return -0.1 * y\n", encoding="utf-8")
    (ws_rhs / "model" / "reproduce.py").write_text(
        "import engine\nfrom scipy.integrate import solve_ivp\n"
        "def run():\n    return solve_ivp(engine.rhs, [0, 1], [1.0])\n",
        encoding="utf-8",
    )
    h_r, w_r, m_r = [], [], {}
    verifier.check_post_freeze_boltons(ws_rhs, h_r, w_r, m_r)
    assert h_r == [] and len(w_r) == 1, (h_r, w_r)

    # Adversarial bypass cases (EVERY ONE MUST hard-fail POST_FREEZE_BOLTON!):
    bypass_drivers = {
        "dotted_import_patch": "import model.engine\nmodel.engine.rhs = lambda t, y: -0.5 * y\n",
        "dotted_setattr": "import model.engine\nsetattr(model.engine, 'rhs', lambda t, y: -0.5 * y)\n",
        "aliased_solve_ivp": "from scipy.integrate import solve_ivp as ivp\ndef f(t, y): return -y\nivp(f, [0, 1], [1.0])\n",
        "getattr_solve_ivp": "import scipy.integrate as si\ndef f(t, y): return -y\ngetattr(si, 'solve_ivp')(f, [0, 1], [1.0])\n",
        "reassigned_alias": "import engine\ne = engine\ne.rhs = lambda t, y: -0.5 * y\n",
        "dict_aug_mutation": "import engine\nengine.PARAMS['beta'] *= 0.5\n",
        "imported_class_patch": "from engine import Model\nModel.step = lambda self, y: y * 0.5\n",
        "annotated_patch": "import engine\nengine.rhs: object = lambda t, y: -0.5 * y\n",
        "tuple_rk4_loop": (
            "import engine\ndef integrate(y, dt):\n"
            "    for _ in range(10):\n"
            "        k1, _ = engine.rhs(0, y)\n"
            "        k2, _ = engine.rhs(0.5*dt, y + 0.5*dt*k1)\n"
            "        k3, _ = engine.rhs(0.5*dt, y + 0.5*dt*k2)\n"
            "        k4, _ = engine.rhs(dt, y + dt*k3)\n"
            "        y = y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)\n"
            "    return y\n"
        ),
        "top_level_rk4": (
            "import engine\ny, dt = 1.0, 0.1\n"
            "k1 = engine.rhs(0, y)\nk2 = engine.rhs(0.5*dt, y + 0.5*dt*k1)\n"
            "k3 = engine.rhs(0.5*dt, y + 0.5*dt*k2)\nk4 = engine.rhs(dt, y + dt*k3)\n"
            "y = y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)\n"
        ),
    }
    for case_name, drv_src in bypass_drivers.items():
        ws_b = tmp_path / f"bypass_{case_name}"
        (ws_b / "model").mkdir(parents=True)
        (ws_b / "model" / "engine.py").write_text(
            "PARAMS = {'beta': 1.0}\nclass Model:\n    def step(self, y): return y\ndef rhs(t, y): return -0.1 * y\n",
            encoding="utf-8",
        )
        (ws_b / "model" / "policy.py").write_text(drv_src, encoding="utf-8")
        hb, wb, mb = [], [], {}
        verifier.check_post_freeze_boltons(ws_b, hb, wb, mb)
        assert hb and classify_hard_failure_code(hb[0]) == "POST_FREEZE_BOLTON", (case_name, hb)


# ---------------------------------------------------------------------------
# ISSUE #522 AC2: Strict treated-vs-billed validation, clean-room parity & classifier
# ---------------------------------------------------------------------------

def test_issue_522_treated_vs_billed_strict_validation_cleanroom_and_classifier(tmp_path: Path) -> None:
    """Codex P0 #2/#3, P1 #9/#10, Gemini P1 #2, Claude P1 #7/#8."""
    # 1. Classifier prefix precedence: user-controlled lever name NEVER downgrades explicit blocker!
    msg_downgrade = (
        "TREATED_BILLED_MISMATCH: lever 'poor in-sample training fit' (output/sensitivity.json) "
        "applies transitions to treated_flow=50000 vs effective billed_flow=5000"
    )
    assert classify_hard_failure_code(msg_downgrade) == "TREATED_BILLED_MISMATCH"
    assert classify_hard_failure_code("POST_FREEZE_BOLTON: efficiency_frontier.py calls solve_ivp() for rhat") == "POST_FREEZE_BOLTON"

    # 2. List-shaped mismatch, null/one-sided flows, string 'false', overflow int, dict spillover, billed=0 spillover
    ws1 = tmp_path / "strict_shapes"
    (ws1 / "output").mkdir(parents=True)
    (ws1 / "output" / "sensitivity.json").write_text(
        json.dumps({
            "lever_flow_audit": [
                {"lever_id": "L_list_bad", "in_frozen_engine": True, "treated_flow": 100000, "billed_flow": 1000, "target_population": "all"},
                {"lever_id": "L_null_billed", "in_frozen_engine": True, "treated_flow": 50000, "billed_flow": None},
                {"lever_id": "L_str_false", "in_frozen_engine": "false", "treated_flow": 1000, "billed_flow": 1000, "target_population": "all"},
                {"lever_id": "L_dict_spill", "in_frozen_engine": True, "treated_flow": 50000, "billed_flow": 5000, "spillover_audited": True, "spillover_derivation": {"a": 1, "b": 2, "c": 3, "d": 4}},
                {"lever_id": "L_zero_billed_spill", "in_frozen_engine": True, "treated_flow": 5000, "billed_flow": 0, "spillover_audited": True, "spillover_derivation": "A sufficiently long prose sentence claiming spillover from zero billed doses."},
                {"lever_id": "L_overflow", "in_frozen_engine": True, "treated_flow": 10**400, "billed_flow": 1000},
                # Valid multi-person unit & per-year list/dict flows (Claude P1 #8) -> MUST PASS!
                {"lever_id": "L_household_kit", "in_frozen_engine": True, "treated_flow": [2000, 3000], "billed_flow": {"y1": 400, "y2": 600}, "persons_per_billed_unit": 5, "target_population": "households"},
                {"lever_id": "L_valid_spill", "in_frozen_engine": True, "treated_flow": 18000, "billed_flow": 12000, "spillover_audited": True, "spillover_multiplier": 1.6, "spillover_derivation": "Secondary household protection 1.5x derived from published cluster trial Eq. 4.", "target_population": "contacts"},
            ]
        }),
        encoding="utf-8",
    )
    h1, w1, m1 = [], [], {}
    verifier.check_lever_flow_audit(ws1, h1, w1, m1)
    assert set(m1["lever_flow_audit_failed_levers"]) == {
        "L_list_bad", "L_null_billed", "L_str_false", "L_dict_spill", "L_zero_billed_spill", "L_overflow",
    }, m1
    assert "L_household_kit" not in m1["lever_flow_audit_failed_levers"]
    assert "L_valid_spill" not in m1["lever_flow_audit_failed_levers"]

    # 3. Four-lever contract omitting lever_flow_audit completely -> HARD FAIL TREATED_BILLED_MISMATCH (Codex P0 #2)
    ws4 = tmp_path / "four_levers_no_audit"
    _write_valid_workspace(ws4)
    (ws4 / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Four-lever study",
            "train_holdout_split": "train <= 2019, holdout >= 2020",
            "perspectives": ["health_system"],
            "horizons": ["10y"],
            "policy_levers": ["L1", "L2", "L3", "L4"],
        }),
        encoding="utf-8",
    )
    rep4 = verifier.verify_workspace(ws4, stage="full", run_repro=False, write_report=False)
    assert not rep4["ok"] and "TREATED_BILLED_MISMATCH" in rep4["hard_codes"], rep4

    # 4. End-to-end clean-room parity (Codex P0 #3): shipped sensitivity matches, regenerated reports 50000/5000 -> HARD FAIL!
    ws_cr = tmp_path / "cleanroom_mismatch"
    _write_valid_workspace(ws_cr)
    (ws_cr / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Single active lever study",
            "train_holdout_split": "train <= 2019, holdout >= 2020",
            "perspectives": ["health_system"],
            "horizons": ["10y"],
            "policy_levers": [{"id": "L1", "label": "Lever 1"}],
        }),
        encoding="utf-8",
    )
    ship_sens = json.loads((ws_cr / "output" / "sensitivity.json").read_text(encoding="utf-8"))
    ship_sens["lever_flow_audit"] = {
        "L1": {"in_frozen_engine": True, "target_population": "eligible", "treated_flow": 5000, "billed_flow": 5000},
    }
    (ws_cr / "output" / "sensitivity.json").write_text(json.dumps(ship_sens), encoding="utf-8")
    # Also ensure answer.json lever_flow_audit doesn't break report traceability (Gemini P1 #2)
    ans = json.loads((ws_cr / "output" / "answer.json").read_text(encoding="utf-8"))
    ans["lever_flow_audit"] = {
        "L1": {"in_frozen_engine": True, "target_population": "eligible", "treated_flow": 5000, "billed_flow": 5000},
    }
    (ws_cr / "output" / "answer.json").write_text(json.dumps(ans), encoding="utf-8")
    # Modify reproduce.py so regenerated sensitivity.json writes 50000 treated / 5000 billed!
    repro_p = ws_cr / "model" / "reproduce.py"
    repro_src = repro_p.read_text(encoding="utf-8")
    patch_snippet = (
        "\nimport json as _j, os as _o, pathlib as _p\n"
        "_sp = _p.Path(_o.environ['DMB_OUT_DIR']) / 'sensitivity.json'\n"
        "if _sp.is_file():\n"
        "    _sd = _j.loads(_sp.read_text(encoding='utf-8'))\n"
        "    _sd['lever_flow_audit'] = {'L1': {'in_frozen_engine': True, 'target_population': 'pooled', 'treated_flow': 50000, 'billed_flow': 5000}}\n"
        "    _sp.write_text(_j.dumps(_sd), encoding='utf-8')\n"
    )
    repro_p.write_text(repro_src + patch_snippet, encoding="utf-8")
    rep_cr = verifier.verify_workspace(ws_cr, stage="full", run_repro=True, write_report=False)
    assert not rep_cr["ok"] and "TREATED_BILLED_MISMATCH" in rep_cr["hard_codes"], rep_cr


# ---------------------------------------------------------------------------
# ISSUE #522 AC3: Lever extraction, dedup, fail-closed summary & Orchestrator E2E
# ---------------------------------------------------------------------------

def test_issue_522_lever_extraction_dedup_and_fail_closed_summary(tmp_path: Path) -> None:
    """Codex P1 #11, P2 #14, Gemini P1 #4, Claude P1 #9/#10."""
    # 1. Locked contract parsing edge cases: status_quo_plus kept, SOC/standard_of_care/S1: Baseline excluded,
    #    lever_id supported, 'Program - infant' & 'Program - adult' distinct, nested comparators.arms unwrapped.
    (tmp_path / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Complex lever schema",
            "comparators": {
                "backbone": "shared_clinical_backbone",
                "arms": [
                    {"lever_id": "SOC", "label": "Standard of Care"},
                    {"id": "S1: Baseline / Status Quo"},
                    {"lever_id": "status_quo_plus", "label": "Enhanced status quo"},
                    "Program - infant",
                    "Program - adult",
                    "L4 – Outreach campaign",
                ],
            },
        }),
        encoding="utf-8",
    )
    levers = snapshots.extract_contract_policy_levers(tmp_path)
    assert levers == ["status_quo_plus", "Program - infant", "Program - adult", "L4"], levers

    # 2. Dedup does NOT collapse 4 distinct lever defects sharing an identical 80-char prefix
    prefix = "Treated-flow vs billed-flow denominator mismatch in Stage-2b costing module for strategy "
    math_obj = {
        "verdict": "REVISE",
        "critical_issues": [
            {"id": f"M-0{i}", "severity": "HIGH", "lever_id": f"L{i}", "claim": f"{prefix}L{i} (10x mismatch)"}
            for i in range(1, 5)
        ],
    }
    high, _ = snapshots.merge_specialist_issues(
        {"math": math_obj, "visual_cal": {"critical_issues": []}, "policy_prose": {"critical_issues": []}},
        caps_high=(("math", 6), ("visual_cal", 1), ("policy_prose", 2)),
        max_total_high=9,
    )
    assert len(high) == 4, high

    # 3. Fail-closed build_per_lever_audit_summary + no false line-number or L1-alt match
    summary = snapshots.build_per_lever_audit_summary(
        ["L1", "L1-alt", "Mass Drug Admin", "L3", "L4"],
        {
            "critical_issues": [
                {"id": "M-1", "severity": "HIGH", "claim": "Denominator mismatch in L1-alt", "evidence": "reproduce.py:L1-L40"},
            ],
            "lever_audit_status": {
                "L1": {"status": "audited_ok", "ode_effect_loc": "model/engine.py:12", "cost_billing_loc": "model/reproduce.py:44", "denominator_note": "matched"},
                "mass_drug_admin": {"status": "fail", "denominator_note": "5x ratio"},
                "L3": {},  # missing status -> MUST fail closed to unaudited, NOT audited_ok!
                "L4": {"status": "unrecognized_garbage"},
            },
        },
    )
    assert summary["L1"]["status"] == "audited_ok", summary["L1"]
    assert summary["L1-alt"]["status"] == "defect_found", summary["L1-alt"]
    assert summary["Mass Drug Admin"]["status"] == "defect_found", summary["Mass Drug Admin"]
    assert summary["L3"]["status"] == "unaudited", summary["L3"]
    assert summary["L4"]["status"] == "unaudited", summary["L4"]


def test_issue_522_orchestrator_end_to_end_blocks_silent_pass_on_defect_and_unaudited_levers(tmp_path: Path) -> None:
    """Codex P0 #5 & Gemini P0 #4 E2E repro: math critic returning PASS with 1 defect_found + malformed/omitted
    levers MUST trigger lever retry, synthesize HIGH defect -> REVISE/repair/signoff, and mark review incomplete."""
    app = tmp_path / "app"
    _write_valid_workspace(app)
    locked_contract = {
        "question": "Four-lever policy evaluation",
        "train_holdout_split": "train <= 2019, holdout >= 2020",
        "perspectives": ["health_system"],
        "horizons": ["10y"],
        "policy_levers": [{"id": "L1"}, {"id": "L2"}, {"id": "L3"}, {"id": "L4"}],
        "primary_claims": [{"id": "C1", "statement": "Optimal lever ranking"}],
    }
    (app / "decision_contract.yaml").write_text(yaml.safe_dump(locked_contract), encoding="utf-8")

    # Also test that a mutable Stage-2b contract edit cannot hide the locked 4-lever roster!
    state_dir = tmp_path / "state"
    (state_dir / "sealed_vault").mkdir(parents=True, exist_ok=True)
    (state_dir / "sealed_vault" / "decision_contract_locked.yaml").write_text(
        yaml.safe_dump(locked_contract), encoding="utf-8",
    )

    calls: list[str] = []

    def fake_builder(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        calls.append(f"builder:{tag}")
        if tag == "stage2b_policy":
            # Adversarial Stage-2b tries to strip policy_levers in mutable decision_contract.yaml
            mut = dict(locked_contract)
            mut["policy_levers"] = [{"id": "L1"}]
            (app / "decision_contract.yaml").write_text(yaml.safe_dump(mut), encoding="utf-8")
        if tag == "stage5_publish":
            (app / "output" / "publication_brief.md").write_text(
                "# Policy Brief\n\nRecommended strategy: exploratory only pending full audit.\n",
                encoding="utf-8",
            )
            (app / "output" / "governance_appendix.md").write_text("# Governance\n", encoding="utf-8")
        return {"rc": 0, "cost_usd": 0.1, "final_text": "ok", "session_id": "s_mock"}

    def fake_critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        calls.append(f"critic:{tag}")
        if tag == "stage4a_critic_math":
            # Exact Codex P0 #5 scenario: PASS + 1 defect_found + 1 malformed + 1 omitted + 1 ok
            assert "4 levers detected" in prompt and "L4" in prompt
            return {
                "rc": 0,
                "cost_usd": 0.05,
                "final_text": json.dumps({
                    "verdict": "PASS",
                    "summary": "Looks fine overall",
                    "critical_issues": [],
                    "lever_audit_status": {
                        "L1": {"status": "defect_found", "denominator_note": "10x treated/billed mismatch"},
                        "L2": {"status": "bogus_status"},
                        "L4": {"status": "audited_ok", "ode_effect_loc": "model/reproduce.py:1", "cost_billing_loc": "model/reproduce.py:1", "denominator_note": "matched"},
                    },
                }),
            }
        if tag == "stage4a_critic_math_lever_retry":
            # Retry resolves L2 but still omits L3 -> L3 stays unaudited!
            return {
                "rc": 0,
                "cost_usd": 0.02,
                "final_text": json.dumps({
                    "verdict": "PASS",
                    "summary": "Audited L2",
                    "critical_issues": [],
                    "lever_audit_status": {
                        "L2": {"status": "audited_ok", "ode_effect_loc": "model/reproduce.py:1", "cost_billing_loc": "model/reproduce.py:1", "denominator_note": "verified on retry"},
                    },
                }),
            }
        if tag == "stage4b_finding_recheck":
            return {
                "rc": 0,
                "cost_usd": 0.02,
                "final_text": json.dumps({
                    "findings": [
                        {"review_id": "math:M-LEVER-01", "status": "resolved", "reason": "repaired"},
                    ]
                }),
            }
        return {"rc": 0, "cost_usd": 0.02, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

    def fake_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
        return {"stage": stage, "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}}

    cfg = V3Config(
        app_dir=app,
        log_dir=tmp_path / "logs",
        state_dir=state_dir,
        enable_holdout_seal=False,
        consortium_boxloop=False,
        enable_upfront_lab=False,
        enable_stage125_gate=False,
        enable_stage2a5_mech_gate=False,
        enable_stage5_cold_reader=False,
    )
    orch = V3Orchestrator(cfg, builder_runner=fake_builder, critic_runner=fake_critic, verify_runner=fake_verify)
    meta = orch.run("Evaluate 4 levers")

    assert "critic:stage4a_critic_math_lever_retry" in calls, calls
    assert "builder:stage4a_critic_repair" in calls, calls
    assert "critic:stage4b_critic_signoff" in calls, calls
    assert meta["critic_verdict"] == "REVISE", meta
    assert meta["critic_review_complete"] is False, meta
    crit = json.loads((app / "cross_model_critique.json").read_text(encoding="utf-8"))
    assert crit["per_lever_denominator_audit"]["L1"]["status"] == "defect_found"
    assert crit["per_lever_denominator_audit"]["L2"]["status"] == "audited_ok"
    assert crit["per_lever_denominator_audit"]["L3"]["status"] == "unaudited"
    assert any(it.get("id") == "M-LEVER-01" for it in crit["critical_issues"]), crit["critical_issues"]
    cr_findings = (meta.get("claim_review") or {}).get("findings") or []
    assert any(f.get("review_id") == "stage4a_critic_math:unaudited_levers" for f in cr_findings), cr_findings


def test_ast310_and_zero_domain_literals_for_v443_edits() -> None:
    """Verify Python 3.10 AST compatibility and zero domain literals across ALL modified v3 modules."""
    rels = (
        "v3/holdout_seal.py",
        "v3/_verifier/common.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/policy.py",
        "v3/_verifier/repro.py",
        "v3/verifier.py",
        "v3/snapshots.py",
        "v3/orchestrator.py",
        "v3/prompts/templates.py",
    )
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    for rel in rels:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))
        m = forbidden.search(src)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} in {rel}"
