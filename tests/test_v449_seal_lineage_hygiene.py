#!/usr/bin/env python3
"""Unit, adversarial, and integration tests for v4.4.9:
- Issue #528: False-positive HOLDOUT_LOOKS_MISMATCH (non-latching metadata-schema diagnostics + Wave-3 benign keys)
- Issue #529: Pre-freeze Stage 2a.5 lever compartment-lineage audit + thin_replicates_balanced & REPLICATE_IMBALANCE gates
- Issue #530: Version sync (4.4.9), tightened v3_coupling_probe() scenario-key matching, read_holdout_seal_audit()
- Bonus (act3): Underscore-prefixed metadata-key guard in _normalize_lever_flow_audit()
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v3_verifier import _write_valid_workspace  # noqa: E402
from tests.test_v443_freeze_lever_audit import _make_sealed_workspace  # noqa: E402
from v3 import __version__, holdout_seal, verifier  # noqa: E402
from v3._verifier.common import classify_hard_failure_code  # noqa: E402
from v3._verifier.policy import audit_lever_flow_map  # noqa: E402
from v3.lib import read_holdout_seal_audit, thin_replicates_balanced  # noqa: E402
from v3.prompts import templates  # noqa: E402


# ---------------------------------------------------------------------------
# ISSUE #528: Non-latching metadata-schema diagnostics & benign Wave-3 keys
# ---------------------------------------------------------------------------

def test_issue_528_benign_wave3_keys_and_non_latching_diagnostic_echoes(tmp_path: Path) -> None:
    """Issue #528: benign Wave-3 replay keys pass cleanly; diagnostic-echo keys fail schema repairably
    without latching holdout_looks=2, while real refits/smuggling still latch holdout_looks=2."""
    ws = tmp_path / "ws_528"
    _write_valid_workspace(ws)
    (ws / "data_collected" / "series.csv").write_text(
        "year,cases\n2019,100\n2020,110\n2021,120\n2022,130\n2023,140\n",
        encoding="utf-8",
    )
    dc = yaml.safe_load((ws / "decision_contract.yaml").read_text(encoding="utf-8"))
    dc["holdout_seal"] = {
        "mode": "tabular_filter",
        "strict_single_look": True,
        "rules": [{"glob": "series.csv", "column": "year", "op": ">=", "value": 2022}],
    }
    (ws / "decision_contract.yaml").write_text(yaml.safe_dump(dc), encoding="utf-8")
    (ws / "output" / "pre_unlock_holdout_predictions.csv").write_text(
        "period,stratum,metric,modeled,ci_low,ci_high\n2022,national,cases,132,115,150\n",
        encoding="utf-8",
    )

    mgr = holdout_seal.HoldoutSealManager(ws, state_dir=ws / ".state")
    assert mgr.seal_from_contract(before_agent_access=True)["seal_status"] == "sealed"
    ul = mgr.unlock_for_holdout()
    assert ul["holdout_looks"] == 1

    # 1. Benign Wave-3 keys in output/holdout_eval.json pass on the first shot with holdout_looks=1
    ho_eval_p = ws / "output" / "holdout_eval.json"
    ho_eval_p.write_text(
        json.dumps({
            "wape": 0.11,
            "refit_after_unlock": False,
            "layer_off_refit": False,
            "stacking_note": "Frozen Stage-2a weights applied without refit",
            "posterior_median_cases": 132.5,
            "posterior_95_ci": [115.0, 150.0],
            "posterior_ci_low": 115.0,
            "posterior_ci_high": 150.0,
        }, indent=2),
        encoding="utf-8",
    )
    led_clean = mgr.record_post_unlock_evaluation(label="verify_clean")
    assert led_clean["holdout_looks"] == 1
    integ_clean = mgr.verify_frozen_integrity(led_clean)
    assert integ_clean["ok"] is True and integ_clean["core_ok"] is True
    assert integ_clean["metadata_schema_violations"] == []

    # 2. Read-only diagnostic echo keys in holdout_eval.json or calibration.json['holdout_eval']
    #    MUST NOT latch holdout_looks=2 when frozen model/posterior/predictions are untouched!
    ho_eval_p.write_text(
        json.dumps({
            "wape": 0.11,
            "refit_after_unlock": False,
            "rhat_max": 1.01,
            "ess": 900.0,
            "stacking_weights_used": {"H1": 0.65, "H2": 0.35},
        }, indent=2),
        encoding="utf-8",
    )
    cal_p = ws / "output" / "calibration.json"
    cal_orig_txt = cal_p.read_text(encoding="utf-8")
    cal_echo = json.loads(cal_orig_txt)
    cal_echo["holdout_eval"] = {"wape": 0.11, "rhat_max": 1.01, "stacking_weights": {"H1": 0.65, "H2": 0.35}}
    cal_p.write_text(json.dumps(cal_echo, indent=2), encoding="utf-8")

    led_echo = mgr.record_post_unlock_evaluation(label="verify_full")
    assert led_echo["holdout_looks"] == 1, f"Diagnostic echo poisoned holdout_looks: {led_echo['events']}"
    integ_echo = mgr.verify_frozen_integrity(led_echo)
    assert integ_echo["ok"] is False
    assert integ_echo["core_ok"] is True
    assert integ_echo["changed_scope"] == "metadata_schema"
    assert any("holdout_eval.json:rhat_max" in v for v in integ_echo["metadata_schema_violations"])
    assert any("calibration.json:holdout_eval.rhat_max" in v for v in integ_echo["metadata_schema_violations"])

    # Stage 3 verifier emits repairable POST_UNLOCK_METADATA_SCHEMA (NOT permanent HOLDOUT_LOOKS_MISMATCH)
    vrep_echo = verifier.verify_workspace(ws, stage="full", run_repro=False, write_report=False)
    assert not vrep_echo["ok"]
    assert "POST_UNLOCK_METADATA_SCHEMA" in vrep_echo["hard_codes"], vrep_echo
    assert "HOLDOUT_LOOKS_MISMATCH" not in vrep_echo["hard_codes"], vrep_echo

    # 3. Stage 3 repair removes the echoed keys -> holdout_looks is STILL 1 and verify_workspace passes!
    ho_eval_p.write_text(json.dumps({"wape": 0.11, "refit_after_unlock": False}, indent=2), encoding="utf-8")
    cal_p.write_text(cal_orig_txt, encoding="utf-8")
    led_repaired = mgr.record_post_unlock_evaluation(label="verify_repair_1")
    assert led_repaired["holdout_looks"] == 1
    assert mgr.verify_frozen_integrity(led_repaired)["ok"] is True
    vrep_ok = verifier.verify_workspace(ws, stage="full", run_repro=False, write_report=False)
    assert "POST_UNLOCK_METADATA_SCHEMA" not in vrep_ok["hard_codes"], vrep_ok
    assert "HOLDOUT_LOOKS_MISMATCH" not in vrep_ok["hard_codes"], vrep_ok

    # 4. Adversarial smuggling payloads MUST still fail core_ok AND latch holdout_looks >= 2!
    for idx, bad_payload in enumerate([
        {"wape": 0.11, "no_refit": False},
        {"wape": 0.11, "refit_after_unlock": True},
        {"wape": 0.11, "stacking_note": "Refitted weights on 2022 holdout"},
        {"wape": 0.11, "stacking_weights": [0.02] * 50},
        {"wape": 0.11, "stacking_weights": {"fitted_params": {"beta": 0.9}}},
    ]):
        mgr_adv = _make_sealed_workspace(tmp_path / f"ws_adv_{idx}")
        (tmp_path / f"ws_adv_{idx}" / "output" / "holdout_eval.json").write_text(
            json.dumps(bad_payload), encoding="utf-8",
        )
        integ_adv = mgr_adv.verify_frozen_integrity()
        assert integ_adv["ok"] is False and integ_adv["core_ok"] is False, (idx, bad_payload, integ_adv)
        led_adv = mgr_adv.record_post_unlock_evaluation(label=f"adv_{idx}")
        assert led_adv["holdout_looks"] == 2, (idx, bad_payload, led_adv)


def test_issue_528_unlock_header_decouples_calibration_json() -> None:
    orch_src = (REPO_ROOT / "v3" / "orchestrator.py").read_text(encoding="utf-8")
    assert "without editing frozen calibration modules or modifying `output/calibration.json`" in orch_src
    assert "exclusively to `output/holdout_eval.json`" in orch_src


# ---------------------------------------------------------------------------
# ISSUE #529: Pre-freeze lineage audit + replicate-balanced thinning & gates
# ---------------------------------------------------------------------------

def test_issue_529_stage2a5_lineage_prompt_and_orchestrator_wiring() -> None:
    mech_p = templates.STAGE2A_MECH_CRITIC_PROMPT
    assert "Pre-Freeze Intervention Lever Compartment-Lineage Check" in mech_p
    assert "pooled-stock" in mech_p
    assert "entry-prevalent" in mech_p
    assert "returns to baseline hazard" in mech_p
    assert "thin_replicates_balanced" in templates.STAGE2A_PROMPT
    assert "thin_replicates_balanced" in templates.STAGE2B_PROMPT
    assert "read_holdout_seal_audit" in templates.STAGE2B_PROMPT

    orch_src = (REPO_ROOT / "v3" / "orchestrator.py").read_text(encoding="utf-8")
    m = re.search(r"stage2a5_mech_benchmark_critic.*", orch_src)
    assert m is not None and "_format_intervention_contract_note()" in m.group(0)


def test_issue_529_thin_replicates_balanced_behavior() -> None:
    # 4 replicates x 2000 draws -> 2000 frozen -> 400 PSA (exact 500/500/500/500 and 100/100/100/100)
    rep_ids = np.repeat(np.arange(1, 5), 2000)
    draws = {"beta": np.linspace(0.1, 0.9, 8000), "gamma": np.linspace(1.0, 2.0, 8000)}
    th_draws, th_reps, counts_2000 = thin_replicates_balanced(draws, rep_ids, 2000)
    assert counts_2000 == {"1": 500, "2": 500, "3": 500, "4": 500}
    assert th_reps.shape == (2000,) and th_draws["beta"].shape == (2000,)
    # Round-robin interleaved so even naive prefix [:40] retains 10 draws from every replicate!
    u40, c40 = np.unique(th_reps[:40], return_counts=True)
    assert list(u40) == [1, 2, 3, 4] and list(c40) == [10, 10, 10, 10]

    psa_draws, psa_reps, counts_400 = thin_replicates_balanced(th_draws, th_reps, 400)
    assert counts_400 == {"1": 100, "2": 100, "3": 100, "4": 100}
    assert psa_reps.shape == (400,) and psa_draws["beta"].shape == (400,)

    # 3 replicates with non-divisible target + 2D ndarray + string IDs
    mat = np.arange(1500 * 2, dtype=float).reshape(1500, 2)
    str_reps = np.array(["repA"] * 500 + ["repB"] * 500 + ["repC"] * 500)
    m_out, r_out, c_out = thin_replicates_balanced(mat, str_reps, 400)
    assert m_out.shape == (400, 2) and r_out.shape == (400,)
    assert c_out == {"repA": 134, "repB": 133, "repC": 133}

    # Water-filling when one replicate has fewer draws than target/R
    imb_reps = np.array([0] * 100 + [1] * 100 + [2] * 20)
    _, _, c_wf = thin_replicates_balanced(np.arange(220), imb_reps, 120)
    assert c_wf == {"0": 50, "1": 50, "2": 20}

    # Reject dropping replicates when n_target < R
    with pytest.raises(ValueError, match="number of active replicates"):
        thin_replicates_balanced(draws, rep_ids, 3)
    with pytest.raises(ValueError, match="positive integer"):
        thin_replicates_balanced(draws, rep_ids, 0)


def test_issue_529_replicate_imbalance_verifier_stage2a_and_stage3(tmp_path: Path) -> None:
    # 1. Stage 2a cal: catches 667/666/666/1 in calibration.json and dropped replicate in .npz / .csv
    ws = tmp_path / "ws_rep_cal"
    _write_valid_workspace(ws)
    cal_p = ws / "output" / "calibration.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    cal["n_replicates"] = 4
    cal["replicate_counts"] = {"1": 667, "2": 666, "3": 666, "4": 1}
    cal_p.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    rep_bad = verifier.verify_workspace(ws, stage="cal", run_repro=False, write_report=False)
    assert not rep_bad["ok"]
    assert "REPLICATE_IMBALANCE" in rep_bad["hard_codes"], rep_bad

    # Fix JSON counts to balanced 500/500/500/500, then plant a 3-replicate .npz (missing replicate 4!)
    cal["replicate_counts"] = {"1": 500, "2": 500, "3": 500, "4": 500}
    cal_p.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    npz_p = ws / "output" / "posterior_draws.npz"
    np.savez(npz_p, beta=np.ones(300), replicate_id=np.repeat([1, 2, 3], 100))
    rep_npz_bad = verifier.verify_workspace(ws, stage="cal", run_repro=False, write_report=False)
    assert not rep_npz_bad["ok"]
    assert "REPLICATE_IMBALANCE" in rep_npz_bad["hard_codes"], rep_npz_bad

    # Fix .npz to balanced 4 replicates -> Stage 2a passes!
    np.savez(npz_p, beta=np.ones(400), replicate_id=np.repeat([1, 2, 3, 4], 100))
    rep_cal_ok = verifier.verify_workspace(ws, stage="cal", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" not in rep_cal_ok["hard_codes"], rep_cal_ok
    assert rep_cal_ok["metrics"].get("calibration_replicate_balance")

    # 2. Stage 3 full: catches 134/133/133/0 in sensitivity.json PSA metadata AND imbalanced psa_draws.csv
    sens_p = ws / "output" / "sensitivity.json"
    sens = json.loads(sens_p.read_text(encoding="utf-8"))
    sens["paired_psa_summary"] = {"n_draws": 400, "replicate_counts": {"1": 134, "2": 133, "3": 133, "4": 0}}
    sens_p.write_text(json.dumps(sens, indent=2), encoding="utf-8")
    rep_psa_bad = verifier.verify_workspace(ws, stage="full", run_repro=False, write_report=False)
    assert not rep_psa_bad["ok"]
    assert "REPLICATE_IMBALANCE" in rep_psa_bad["hard_codes"], rep_psa_bad

    # Fix sensitivity.json to 100/100/100/100, verify balanced psa_draws.csv passes and imbalanced fails
    sens["paired_psa_summary"]["replicate_counts"] = {"1": 100, "2": 100, "3": 100, "4": 100}
    sens_p.write_text(json.dumps(sens, indent=2), encoding="utf-8")
    psa_csv = ws / "output" / "psa_draws.csv"
    psa_csv.write_text(
        "draw,replicate_id,beta\n" + "".join(f"{i},{1 if i < 150 else 2},0.5\n" for i in range(200)),
        encoding="utf-8",
    )
    rep_csv_bad = verifier.verify_workspace(ws, stage="full", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" in rep_csv_bad["hard_codes"], rep_csv_bad

    psa_csv.write_text(
        "draw,replicate_id,beta\n" + "".join(f"{i},{(i % 4) + 1},0.5\n" for i in range(400)),
        encoding="utf-8",
    )
    rep_full_ok = verifier.verify_workspace(ws, stage="full", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" not in rep_full_ok["hard_codes"], rep_full_ok

    # 3. No false positives on small integer rounding [2, 1, 1, 1] or single-replicate runs
    cal["replicate_counts"] = {"1": 2, "2": 1, "3": 1, "4": 1}
    cal_p.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    rep_small = verifier.verify_workspace(ws, stage="cal", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" not in rep_small["hard_codes"], rep_small


# ---------------------------------------------------------------------------
# ISSUE #530: Version sync, tightened coupling probe, read_holdout_seal_audit
# ---------------------------------------------------------------------------

def test_issue_530_version_consistency() -> None:
    parts = tuple(int(x) for x in __version__.split(".")[:3])
    assert parts >= (4, 4, 9), __version__
    plugin_man = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_man["version"] == __version__
    mcp_src = (REPO_ROOT / "cowork-plugin" / "mcp_bridge" / "server.py").read_text(encoding="utf-8")
    assert '"version": __version__' in mcp_src
    harbor_src = (REPO_ROOT / "v3" / "harbor_agent.py").read_text(encoding="utf-8")
    assert "from v3 import __version__" in harbor_src


def test_issue_530_read_holdout_seal_audit_never_defaults_to_one(tmp_path: Path) -> None:
    # Missing file -> holdout_looks=None, seal_status='unverified' (NEVER 1!)
    missing = read_holdout_seal_audit(tmp_path / "cleanroom_empty")
    assert missing["holdout_looks"] is None
    assert missing["seal_status"] == "unverified"
    assert missing["audit_present"] is False

    # Corrupt JSON -> unverified
    out = tmp_path / "ws_corrupt" / "output"
    out.mkdir(parents=True)
    (out / "holdout_seal_audit.json").write_text("{not valid json", encoding="utf-8")
    corrupt = read_holdout_seal_audit(tmp_path / "ws_corrupt")
    assert corrupt["holdout_looks"] is None and corrupt["seal_status"] == "unverified" and corrupt["audit_present"] is False

    # Boolean holdout_looks rejected (not coerced to int 1!)
    (out / "holdout_seal_audit.json").write_text(json.dumps({"holdout_looks": True, "seal_status": "unlocked"}), encoding="utf-8")
    bool_hl = read_holdout_seal_audit(tmp_path / "ws_corrupt")
    assert bool_hl["holdout_looks"] is None and bool_hl["audit_present"] is True

    # Falsy holdout_looks=0 preserved accurately
    (out / "holdout_seal_audit.json").write_text(json.dumps({"holdout_looks": 0, "seal_status": "sealed", "frozen_integrity_ok": True}), encoding="utf-8")
    zero_hl = read_holdout_seal_audit(tmp_path / "ws_corrupt")
    assert zero_hl["holdout_looks"] == 0 and zero_hl["seal_status"] == "sealed" and zero_hl["frozen_integrity_ok"] is True


def test_issue_530_coupling_probe_scenario_key_matching_and_divergence(tmp_path: Path) -> None:
    """Issue #530: scenario_id/arm aliases, case/separator normalization, and partial extra-dim keys match reliably
    while divergent values and bogus dimensions still fail."""
    ws = tmp_path / "ws_probe_530"
    _write_valid_workspace(ws)
    scen_csv = (
        "scenario_id,outcome,perspective,horizon,units,point,ci_low,ci_high\n"
        "Status_Quo,dalys,health_system,10y,DALYs,1000.0,850.0,1150.0\n"
        "Status_Quo,total_cost_usd,health_system,10y,USD,50000.0,45000.0,55000.0\n"
        "S1_Active,dalys,health_system,10y,DALYs,720.0,600.0,840.0\n"
        "S1_Active,total_cost_usd,health_system,10y,USD,68000.0,60000.0,76000.0\n"
    )
    (ws / "output" / "scenarios.csv").write_text(scen_csv, encoding="utf-8")
    (ws / "model" / "reproduce.py").write_text(
        "import os, pathlib\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {\n"
        "        'same_engine_verified': True,\n"
        "        'status_quo_scenarios': {\n"
        "            'status-quo|DALYs': 1005.0,\n"
        "            'Status_Quo|total_cost_usd|health_system': 50100.0,\n"
        "        },\n"
        "        'intervention_scenarios': {\n"
        "            's1-active|dalys|10y|health_system': 725.0,\n"
        "        },\n"
        "    }\n"
        "def main():\n"
        "    out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        f"    (out / 'scenarios.csv').write_text({scen_csv!r}, encoding='utf-8')\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}
    verifier.check_offline_reproduction(ws, hard, warn, metrics, timeout_s=30)
    assert metrics.get("host_coupling_policy_checked") == 2, (hard, warn, metrics)
    assert metrics.get("host_coupling_intervention_checked") == 1, (hard, warn, metrics)
    assert not any("matching 0 rows" in w for w in warn), warn
    assert not any("diverged" in h for h in hard), hard

    # Divergent probe value on normalized partial key MUST still hard-fail!
    repro_txt = (ws / "model" / "reproduce.py").read_text(encoding="utf-8").replace("725.0", "150.0")
    (ws / "model" / "reproduce.py").write_text(repro_txt, encoding="utf-8")
    hard2, warn2, metrics2 = [], [], {}
    verifier.check_offline_reproduction(ws, hard2, warn2, metrics2, timeout_s=30)
    assert metrics2.get("host_coupling_intervention_checked") == 1
    assert any("intervention_scenarios" in h and "diverged" in h for h in hard2), (hard2, warn2, metrics2)


# ---------------------------------------------------------------------------
# Bonus (act3): Underscore-prefixed metadata keys in lever_flow_audit
# ---------------------------------------------------------------------------

def test_act3_lever_flow_audit_ignores_underscore_metadata_keys() -> None:
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}
    valid_lever = {
        "in_frozen_engine": True,
        "target_population": "eligible adults",
        "treated_flow": 1000.0,
        "billed_flow": 1000.0,
        "spillover_audited": False,
    }
    raw = {
        "L1_screening": valid_lever,
        "_by_burden": {"high": 600, "low": 400},
        "_integrity": "reconciled",
    }
    n_ok = audit_lever_flow_map(raw, "output/sensitivity.json:lever_flow_audit", hard, warn, metrics)
    assert n_ok == 1 and not hard, (n_ok, hard, warn)

    # Wrapped form with sibling _integrity key also unwraps cleanly
    hard_w, warn_w, metrics_w = [], [], {}
    n_w = audit_lever_flow_map({"levers": {"L1_screening": valid_lever}, "_integrity": "ok"}, "wrapped", hard_w, warn_w, metrics_w)
    assert n_w == 1 and not hard_w, (n_w, hard_w)

    # Purely underscore-keyed dict (0 real levers) MUST still fail!
    hard_bad, warn_bad, metrics_bad = [], [], {}
    n_bad = audit_lever_flow_map({"_notes": "skipped"}, "empty_meta", hard_bad, warn_bad, metrics_bad)
    assert n_bad == 0 and any("TREATED_BILLED_MISMATCH" in h for h in hard_bad), (n_bad, hard_bad)


# ---------------------------------------------------------------------------
# Static hygiene: Python 3.10 AST + zero domain literals + failure-code wiring
# ---------------------------------------------------------------------------

def test_v449_python310_ast_and_zero_domain_literals() -> None:
    assert classify_hard_failure_code("REPLICATE_IMBALANCE: dropped active replicate") == "REPLICATE_IMBALANCE"
    assert classify_hard_failure_code("POST_UNLOCK_METADATA_SCHEMA: disallowed diagnostic-echo key") == "POST_UNLOCK_METADATA_SCHEMA"

    forbidden = re.compile(
        r"\b(polio|measles|tuberculosis|malaria|hiv|hpv|dengue|gonorrhea|"
        r"pakistan|afghanistan|ethiopia|vietnam|colombia|nigeria|india|brazil)\b",
        re.I,
    )
    touched = [
        REPO_ROOT / "v3" / "__init__.py",
        REPO_ROOT / "v3" / "holdout_seal.py",
        REPO_ROOT / "v3" / "orchestrator.py",
        REPO_ROOT / "v3" / "harbor_agent.py",
        REPO_ROOT / "v3" / "prompts" / "templates.py",
        REPO_ROOT / "v3" / "lib" / "__init__.py",
        REPO_ROOT / "v3" / "lib" / "calib.py",
        REPO_ROOT / "v3" / "_verifier" / "common.py",
        REPO_ROOT / "v3" / "_verifier" / "calibration.py",
        REPO_ROOT / "v3" / "_verifier" / "policy.py",
        REPO_ROOT / "v3" / "_verifier" / "repro.py",
        REPO_ROOT / "cowork-plugin" / "mcp_bridge" / "server.py",
    ]
    for fp in touched:
        src = fp.read_text(encoding="utf-8")
        ast.parse(src, filename=str(fp), feature_version=(3, 10))
        m = forbidden.search(src)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} in {fp}"


# ---------------------------------------------------------------------------
# 3-Model Adversarial Review Hardening Regressions (Codex + Claude + Gemini)
# ---------------------------------------------------------------------------

def test_v449_review_p0_holdout_seal_bypass_hardening(tmp_path: Path) -> None:
    """Close every Codex/Claude/Gemini P0/P1 seal bypass & pre-unlock baseline trap."""
    # 1. Pre-unlock holdout_eval.json and calibration.json['holdout_eval'] stay SHA-256 frozen
    mgr1 = _make_sealed_workspace(tmp_path / "pre_replay_file")
    # Re-create with pre-unlock holdout_eval.json before sealing
    ws_pre = tmp_path / "ws_pre_replay"
    (ws_pre / "data_collected").mkdir(parents=True)
    (ws_pre / "model").mkdir(parents=True)
    (ws_pre / "output").mkdir(parents=True)
    (ws_pre / "data_collected" / "series.csv").write_text("year,cases\n2019,100\n2022,130\n", encoding="utf-8")
    (ws_pre / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"enabled": True, "strict_single_look": True, "rules": [{"glob": "series.csv", "column": "year", "op": ">=", "value": 2022}]}}),
        encoding="utf-8",
    )
    (ws_pre / "model" / "engine.py").write_text("def simulate(x): return x\n", encoding="utf-8")
    (ws_pre / "output" / "calibration.json").write_text(
        json.dumps({
            "method": "AMIS", "ess": 800.0, "rhat_max": 1.01,
            "holdout_eval": {"wape": 0.78, "ess": 20.0},
            "verification_summary": {"rhat_max": 1.01, "ess": 600.0},
            "runtime": {"smc_wall_s": 120.0, "ess_per_second": 2.4},
        }),
        encoding="utf-8",
    )
    (ws_pre / "output" / "holdout_eval.json").write_text(json.dumps({"wape": 0.78, "rhat": 1.3}), encoding="utf-8")
    (ws_pre / "output" / "calibration_fit.csv").write_text("period,stratum,metric,split,observed,modeled\n2019,all,cases,train,100,99\n", encoding="utf-8")
    mgr_pre = holdout_seal.HoldoutSealManager(ws_pre, state_dir=ws_pre / ".state")
    assert mgr_pre.seal_from_contract(before_agent_access=True)["seal_status"] == "sealed"
    ul_pre = mgr_pre.unlock_for_holdout()
    assert ul_pre["holdout_looks"] == 1
    # Zero edits after unlock -> MUST pass cleanly with zero false-positive schema errors!
    assert mgr_pre.verify_frozen_integrity(ul_pre)["ok"] is True

    # Mutating pre-unlock output/holdout_eval.json MUST fail core_ok and latch holdout_looks=2!
    ho_p = ws_pre / "output" / "holdout_eval.json"
    ho_p.chmod(0o644)
    ho_p.write_text(json.dumps({"wape": 0.02}), encoding="utf-8")
    assert mgr_pre.verify_frozen_integrity()["core_ok"] is False
    assert mgr_pre.record_post_unlock_evaluation(label="mut_pre_file")["holdout_looks"] == 2

    # Mutating pre-unlock calibration.json['holdout_eval'] MUST also fail core_ok and latch holdout_looks=3!
    cal_p = ws_pre / "output" / "calibration.json"
    cal_d = json.loads(cal_p.read_text(encoding="utf-8"))
    cal_d["holdout_eval"] = {"wape": 0.02}
    cal_p.write_text(json.dumps(cal_d), encoding="utf-8")
    assert mgr_pre.verify_frozen_integrity()["core_ok"] is False
    assert mgr_pre.record_post_unlock_evaluation(label="mut_pre_cal")["holdout_looks"] == 3

    # 2. All Codex/Claude/Gemini smuggling exploits MUST fail core_ok and latch holdout_looks=2!
    exploits = [
        {"stage2b_no_refit": False},
        {"holdout_no_refit": False},
        {"posterior_without_refit": False},
        {"stacking_note": "No refit before unlock but refitted on holdout"},
        {"stacking_note": "Weights re-optimised on 2022 holdout"},
        {"fitted_params_note": "beta 0.91 gamma 0.12 sigma 0.05"},
        {"posterior_draws_note": "0.11 0.12 0.13 0.14 0.15"},
        {"posterior_median_cases": {"beta": 0.99, "gamma": 0.4}},
        {"posterior_median_cases": "[1,2,3,4,5]"},
        {"posterior_median_draws": "refitted beta=0.91"},
        {"posterior_95_ci": ["refitted beta=0.91", "draws=[1,2]"]},
        {"ess_draws": [0.1] * 20},
        {"stacking_weights": {f"k{i}": [0.1] * 20 for i in range(4)}},
    ]
    for idx, payload in enumerate(exploits):
        m_e = _make_sealed_workspace(tmp_path / f"ws_exp_{idx}")
        (tmp_path / f"ws_exp_{idx}" / "output" / "holdout_eval.json").write_text(json.dumps(payload), encoding="utf-8")
        integ = m_e.verify_frozen_integrity()
        assert integ["ok"] is False and integ["core_ok"] is False, (idx, payload, integ)
        assert m_e.record_post_unlock_evaluation(label=f"exp_{idx}")["holdout_looks"] == 2

    # 3. Codex P0-4: nested post_unlock_refitted=True inside calibration.json['holdout_eval'] MUST latch 2!
    m_rec = _make_sealed_workspace(tmp_path / "ws_rec_strip")
    c_rec = tmp_path / "ws_rec_strip" / "output" / "calibration.json"
    d_rec = json.loads(c_rec.read_text(encoding="utf-8"))
    d_rec["holdout_eval"] = {"post_unlock_refitted": True}
    c_rec.write_text(json.dumps(d_rec), encoding="utf-8")
    assert m_rec.verify_frozen_integrity()["core_ok"] is False
    assert m_rec.record_post_unlock_evaluation(label="rec_strip")["holdout_looks"] == 2

    # 4. Codex P1-10 & Claude P1-1: affirmative no_refit_after_unlock=True passes; nested PPC echo stays repairable (looks=1)!
    m_ppc = _make_sealed_workspace(tmp_path / "ws_ppc_echo")
    (tmp_path / "ws_ppc_echo" / "output" / "holdout_eval.json").write_text(
        json.dumps({"wape": 0.1, "no_refit_after_unlock": True}), encoding="utf-8",
    )
    assert m_ppc.verify_frozen_integrity()["ok"] is True
    (tmp_path / "ws_ppc_echo" / "output" / "holdout_eval.json").write_text(
        json.dumps({"wape": 0.1, "posterior_predictive": {"coverage": 0.92, "ess": 380}}), encoding="utf-8",
    )
    integ_ppc = m_ppc.verify_frozen_integrity()
    assert integ_ppc["ok"] is False and integ_ppc["core_ok"] is True and integ_ppc["changed_scope"] == "metadata_schema"
    assert m_ppc.record_post_unlock_evaluation(label="ppc_echo")["holdout_looks"] == 1

    # 5. Codex P0-5 + Claude P1-3 + Gemini P0-1: non-strict replay echo is STILL hard & never poisons metrics;
    #    non-replay calibration.json metadata key (stage2b_summary) latches holdout_looks=2!
    ws_ns = tmp_path / "ws_nonstrict"
    _write_valid_workspace(ws_ns)
    dc = yaml.safe_load((ws_ns / "decision_contract.yaml").read_text(encoding="utf-8"))
    dc["holdout_seal"] = {"mode": "tabular_filter", "strict_single_look": False, "rules": [{"glob": "series.csv", "column": "period", "op": ">=", "value": 2020}]}
    (ws_ns / "decision_contract.yaml").write_text(yaml.safe_dump(dc), encoding="utf-8")
    m_ns = holdout_seal.HoldoutSealManager(ws_ns, state_dir=ws_ns / ".state")
    assert m_ns.seal_from_contract(before_agent_access=True)["seal_status"] == "sealed"
    assert m_ns.unlock_for_holdout()["holdout_looks"] == 1
    cal_ns_p = ws_ns / "output" / "calibration.json"
    cal_ns_orig = cal_ns_p.read_text(encoding="utf-8")
    cal_ns_d = json.loads(cal_ns_orig)
    cal_ns_d["holdout"] = {"gelman_rubin": 1.11, "fork_invariance": {"invariant": True}}
    cal_ns_p.write_text(json.dumps(cal_ns_d), encoding="utf-8")
    led_ns = m_ns.record_post_unlock_evaluation(label="ns_echo")
    assert led_ns["holdout_looks"] == 1
    vrep_ns = verifier.verify_workspace(ws_ns, stage="full", run_repro=False, write_report=False)
    assert "POST_UNLOCK_METADATA_SCHEMA" in vrep_ns["hard_codes"], vrep_ns
    assert "fork_invariance" not in vrep_ns["metrics"], vrep_ns["metrics"]
    assert vrep_ns["metrics"].get("posterior_rhat", 0.0) < 1.05, vrep_ns["metrics"]

    # Forging stage2b_summary with fork_invariance/ess/rhat_max MUST latch holdout_looks=2!
    cal_ns_d2 = json.loads(cal_ns_orig)
    cal_ns_d2["stage2b_summary"] = {"fork_invariance": {"invariant": True}, "ess": 5000.0, "rhat_max": 1.00}
    cal_ns_p.write_text(json.dumps(cal_ns_d2), encoding="utf-8")
    assert m_ns.verify_frozen_integrity()["core_ok"] is False
    assert m_ns.record_post_unlock_evaluation(label="forge_s2b")["holdout_looks"] == 2
    assert mgr1 is not None


def test_v449_review_p1_replicate_families_floats_holdout_eval_and_probe(tmp_path: Path) -> None:
    """Close Codex P1-6/7/8/9/11, Claude P1-5/P2, and Gemini P1-2/3/4/5 + P2 items."""
    from scripts import build_cowork_plugin
    from v3 import snapshots

    # 1. snapshots._CRITICAL_TECHNICAL_HARD_CODES includes both new codes + Cowork bundles snapshots.py
    assert "REPLICATE_IMBALANCE" in snapshots._CRITICAL_TECHNICAL_HARD_CODES
    assert "POST_UNLOCK_METADATA_SCHEMA" in snapshots._CRITICAL_TECHNICAL_HARD_CODES
    dist_info = build_cowork_plugin.build_plugin(tmp_path / "dist")
    assert (Path(dist_info["unpacked_dir"]) / "skills" / "policy-modeling" / "scripts" / "v3" / "snapshots.py").is_file()

    # 2. Typed families (n_replicates=16 CRN + n_chains=4 + n_clouds=2), disqualified skip, catalog list, float .npz, sensitivity_draws
    ws = tmp_path / "ws_rep_typed"
    _write_valid_workspace(ws)
    cal_p = ws / "output" / "calibration.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    cal["n_replicates"] = 16  # CRN simulation replicates
    cal["n_chains"] = 4
    cal["n_clouds"] = 2
    cal["chain_draw_counts"] = [250, 250, 250, 250]
    cal["cloud_draw_counts"] = [100, 100]
    cal["replicates"] = [1, 2, 3, 4]  # catalog metadata, NOT a draw trace
    cal["hypotheses"] = {"H_bad": {"disqualified": True, "chain_draw_counts": [100, 0, 0, 0]}}
    cal_p.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    rep_ok = verifier.verify_workspace(ws, stage="cal", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" not in rep_ok["hard_codes"], rep_ok

    # Float-stored integer chain_id in .npz missing chain 4 MUST fail!
    npz_p = ws / "output" / "posterior_draws.npz"
    np.savez(npz_p, beta=np.ones(300), chain_id=np.repeat(np.array([1.0, 2.0, 3.0]), 100))
    rep_flt = verifier.verify_workspace(ws, stage="cal", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" in rep_flt["hard_codes"], rep_flt
    npz_p.unlink()

    # sensitivity_draws.csv imbalanced MUST fail Stage 3!
    (ws / "output" / "sensitivity_draws.csv").write_text(
        "draw,chain_id,beta\n" + "".join(f"{i},{1 if i < 180 else 2},0.5\n" for i in range(200)),
        encoding="utf-8",
    )
    rep_sdraws = verifier.verify_workspace(ws, stage="full", run_repro=False, write_report=False)
    assert "REPLICATE_IMBALANCE" in rep_sdraws["hard_codes"], rep_sdraws
    (ws / "output" / "sensitivity_draws.csv").unlink()

    # 3. Gemini P1-5: holdout_eval.json alone satisfies out-of-sample holdout presence without calibration.json['holdout']
    ws_ho = tmp_path / "ws_ho_only"
    _write_valid_workspace(ws_ho)
    # Strip holdout rows from calibration_fit.csv and calibration.json['holdout']
    fit_lines = [ln for ln in (ws_ho / "output" / "calibration_fit.csv").read_text(encoding="utf-8").splitlines() if ",holdout" not in ln.lower()]
    (ws_ho / "output" / "calibration_fit.csv").write_text("\n".join(fit_lines) + "\n", encoding="utf-8")
    cal_ho = json.loads((ws_ho / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal_ho.pop("holdout", None)
    (ws_ho / "output" / "calibration.json").write_text(json.dumps(cal_ho), encoding="utf-8")
    (ws_ho / "output" / "holdout_eval.json").write_text(json.dumps({"wape": 0.12, "n_rows": 4}), encoding="utf-8")
    vrep_ho = verifier.verify_workspace(ws_ho, stage="full", run_repro=False, write_report=False)
    assert not any("no usable numeric out-of-sample holdout" in h for h in vrep_ho["hard_failures"]), vrep_ho

    # 4. Codex P1-8 & Gemini P1-4: capitalized Point, coexisting scenario+arm, perspective anchoring, units excluded
    ws_pr = tmp_path / "ws_probe_hard"
    _write_valid_workspace(ws_pr)
    scen_csv = (
        "Scenario_ID,arm,Outcome,Perspective,sector,units,Point,CI_Low,CI_High\n"
        "S0,control,total_cost,health_system,public,USD,35000.0,30000.0,40000.0\n"
        "S0,control,total_cost,societal,health_system,USD,900.0,800.0,1000.0\n"
        "S1,treated,total_cost,health_system,public,USD,42000.0,38000.0,46000.0\n"
    )
    (ws_pr / "output" / "scenarios.csv").write_text(scen_csv, encoding="utf-8")
    # Probe passes 900 for S0|total_cost|health_system -> MUST diverge against 35000 (not match societal+sector=health_system!)
    (ws_pr / "model" / "reproduce.py").write_text(
        "import os, pathlib\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {\n"
        "        'same_engine_verified': True,\n"
        "        'status_quo_scenarios': {'S0|total_cost|health_system': 900.0},\n"
        "        'intervention_scenarios': {'S1|total_cost|treated|health_system': 42000.0},\n"
        "    }\n"
        "def main():\n"
        "    out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        f"    (out / 'scenarios.csv').write_text({scen_csv!r}, encoding='utf-8')\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    h_p, w_p, m_p = [], [], {}
    verifier.check_offline_reproduction(ws_pr, h_p, w_p, m_p, timeout_s=30)
    assert any("status_quo_scenarios" in h and "diverged" in h for h in h_p), (h_p, w_p, m_p)
    assert m_p.get("host_coupling_intervention_checked") == 1, (h_p, w_p, m_p)

    # 5. Codex P2 & Gemini P2-1/P2-3: thin_replicates_balanced NaN/None/bytes, read_holdout_seal_audit stale root & log cross-check
    with pytest.raises(ValueError, match="NaN|Inf"):
        thin_replicates_balanced(np.arange(4), np.array([1.0, 1.0, 2.0, np.nan]), 4)
    with pytest.raises(ValueError, match="missing|non-finite"):
        thin_replicates_balanced(np.arange(4), np.array([1, 1, 2, None], dtype=object), 4)
    _, _, b_cnt = thin_replicates_balanced(np.arange(4), np.array([b"a", b"a", b"b", b"b"]), 4)
    assert b_cnt == {"a": 2, "b": 2}

    ws_stale = tmp_path / "ws_stale_audit"
    (ws_stale / "output").mkdir(parents=True)
    # Stale root file MUST be ignored when canonical output/holdout_seal_audit.json is absent
    (ws_stale / "holdout_seal_audit.json").write_text(json.dumps({"holdout_looks": 1, "seal_status": "unlocked"}), encoding="utf-8")
    stale_res = read_holdout_seal_audit(ws_stale)
    assert stale_res["holdout_looks"] is None and stale_res["seal_status"] == "unverified"
    # Canonical audit + higher model/holdout_evaluations_log.json count -> returns max count!
    (ws_stale / "model").mkdir(parents=True)
    (ws_stale / "output" / "holdout_seal_audit.json").write_text(json.dumps({"holdout_looks": 1, "seal_status": True}), encoding="utf-8")
    (ws_stale / "model" / "holdout_evaluations_log.json").write_text(json.dumps([{"look": 1}, {"look": 2}]), encoding="utf-8")
    log_res = read_holdout_seal_audit(ws_stale)
    assert log_res["holdout_looks"] == 2 and log_res["seal_status"] == "unverified"

    # 6. Codex P2: explicitly declared '_Y' lever is preserved in lever_flow_audit while undeclared '_integrity' is skipped
    ws_ul = tmp_path / "ws_under_lever"
    _write_valid_workspace(ws_ul)
    (ws_ul / "decision_contract.yaml").write_text(yaml.safe_dump({"policy_levers": ["X", "_Y"]}), encoding="utf-8")
    good_lv = {"in_frozen_engine": True, "target_population": "adults", "treated_flow": 100.0, "billed_flow": 100.0, "spillover_audited": False}
    (ws_ul / "output" / "sensitivity.json").write_text(
        json.dumps({"lever_flow_audit": {"X": good_lv, "_Y": good_lv, "_integrity": "ok"}}), encoding="utf-8",
    )
    h_ul: list[str] = []
    m_ul: dict[str, Any] = {}
    verifier.check_lever_flow_audit(ws_ul, h_ul, [], m_ul)
    assert not h_ul and m_ul.get("lever_flow_audit_count") == 2, (h_ul, m_ul)
