"""Regression tests for Issues #526 [P0] and #527 [P1] (v4.4.6 lever-audit & policy-driver hardening)."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import snapshots, verifier
from v3.orchestrator import V3Config, V3Orchestrator
from v3.prompts.templates import SPEC_MATH_PROMPT, SPEC_POLICY_PROSE_PROMPT

try:
    from tests.test_v3_verifier import _write_valid_workspace
except ModuleNotFoundError:
    from test_v3_verifier import _write_valid_workspace


# ---------------------------------------------------------------------------
# ISSUE #526 AC1: Always-on per-lever Stage 4a audit (<=3 levers) + file:line receipts
# ---------------------------------------------------------------------------

def test_issue_526_two_lever_stage4a_audit_retry_and_loc_receipts(tmp_path: Path) -> None:
    """A 2-lever study runs Stage 4a per_lever_denominator_audit, retries missing/receipt-less levers,
    and persists ode_effect_loc + cost_billing_loc in cross_model_critique.json."""
    app = tmp_path / "app_2lv"
    _write_valid_workspace(app)
    (app / "model" / "engine.py").write_text(
        "def simulate(uptake=0.0, ve=0.0):\n"
        "    return {'cases': 100.0 * (1.0 - uptake * ve)}\n",
        encoding="utf-8",
    )
    (app / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Two-lever comparison",
            "train_holdout_split": "train <= 2019, holdout >= 2020",
            "perspectives": ["health_system"],
            "horizons": ["10y"],
            "policy_levers": [{"id": "L1", "label": "Lever 1"}, {"id": "L2", "label": "Lever 2"}],
            "primary_claims": [{"id": "C1", "statement": "Optimal strategy"}],
        }),
        encoding="utf-8",
    )

    calls: list[str] = []

    def fake_builder(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        calls.append(f"builder:{tag}")
        if tag == "stage5_publish":
            (app / "output" / "publication_brief.md").write_text("# Brief\n", encoding="utf-8")
            (app / "output" / "governance_appendix.md").write_text("# Gov\n", encoding="utf-8")
        return {"rc": 0, "cost_usd": 0.05, "final_text": "ok", "session_id": "s1"}

    def fake_critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        calls.append(f"critic:{tag}")
        if tag == "stage4a_critic_math":
            assert "2 levers detected" in prompt and "ode_effect_loc" in prompt and "cost_billing_loc" in prompt
            # L1 lacks file:line receipts (must fail closed -> unaudited), L2 omitted -> triggers retry!
            return {
                "rc": 0,
                "cost_usd": 0.02,
                "final_text": json.dumps({
                    "verdict": "PASS",
                    "summary": "Initial pass",
                    "critical_issues": [],
                    "lever_audit_status": {
                        "L1": {"status": "audited_ok", "denominator_note": "matched without receipts"},
                    },
                }),
            }
        if tag == "stage4a_critic_math_lever_retry":
            assert "L1" in prompt and "L2" in prompt
            return {
                "rc": 0,
                "cost_usd": 0.02,
                "final_text": json.dumps({
                    "verdict": "PASS",
                    "summary": "Verified both levers with code receipts",
                    "critical_issues": [],
                    "lever_audit_status": {
                        "L1": {
                            "status": "audited_ok",
                            "ode_effect_loc": "model/engine.py:2",
                            "cost_billing_loc": "model/reproduce.py:1",
                            "denominator_note": "ODE inflow matches billing",
                        },
                        "L2": {
                            "status": "audited_ok",
                            "ode_effect_loc": "model/engine.py:2",
                            "cost_billing_loc": "model/reproduce.py:1",
                            "denominator_note": "ODE inflow matches billing",
                        },
                    },
                }),
            }
        return {"rc": 0, "cost_usd": 0.01, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

    def fake_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
        return {"stage": stage, "ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}}

    cfg = V3Config(
        app_dir=app,
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        enable_holdout_seal=False,
        consortium_boxloop=False,
        enable_upfront_lab=False,
        enable_stage125_gate=False,
        enable_stage2a5_mech_gate=False,
        enable_stage5_cold_reader=False,
    )
    orch = V3Orchestrator(cfg, builder_runner=fake_builder, critic_runner=fake_critic, verify_runner=fake_verify)
    meta = orch.run("Compare L1 and L2")

    assert "critic:stage4a_critic_math_lever_retry" in calls, calls
    assert meta["critic_review_complete"] is True, meta
    crit = json.loads((app / "cross_model_critique.json").read_text(encoding="utf-8"))
    pl = crit["per_lever_denominator_audit"]
    assert pl["L1"]["status"] == "audited_ok" and pl["L1"]["ode_effect_loc"] == "model/engine.py:2"
    assert pl["L1"]["cost_billing_loc"] == "model/reproduce.py:1" and pl["L1"]["receipts_complete"] is True
    assert pl["L2"]["status"] == "audited_ok" and pl["L2"]["ode_effect_loc"] == "model/engine.py:2"

    # Unit check: fabricated file / out-of-range line / path traversal / non-.py / empty blocked all downgrade -> unaudited
    bad_summary = snapshots.build_per_lever_audit_summary(
        ["L1", "L2", "L3", "L4", "L5", "L6"],
        {
            "lever_audit_status": {
                "L1": {"status": "audited_ok", "ode_effect_loc": "model/does_not_exist.py:1", "cost_billing_loc": "model/reproduce.py:1"},
                "L2": {"status": "audited_ok", "ode_effect_loc": "model/engine.py:1-9999", "cost_billing_loc": "model/reproduce.py:1"},
                "L3": {"status": "audited_ok", "ode_effect_loc": "../etc/passwd:1", "cost_billing_loc": "model/reproduce.py:1"},
                "L4": {"status": "audited_ok", "ode_effect_loc": "decision_contract.yaml:1", "cost_billing_loc": "output/scenarios.csv:1"},
                "L5": {"status": "blocked", "denominator_note": ""},
                "L6": {"status": "audited_ok", "ode_effect_loc": "model/engine.py#L2", "cost_billing_loc": "model/reproduce.py#L1", "denominator_note": "ok"},
            },
        },
        app_dir=app,
        require_loc_receipts=True,
    )
    assert all(bad_summary[k]["status"] == "unaudited" for k in ("L1", "L2", "L3", "L4", "L5")), bad_summary
    assert bad_summary["L6"]["status"] == "audited_ok", bad_summary["L6"]

    # Codex P0 #1: decision_contract using {key: StrategyA} + intervention_contract.yaml still extracts active lever!
    ws_key = tmp_path / "key_lever"
    _write_valid_workspace(ws_key)
    (ws_key / "decision_contract.yaml").write_text(
        yaml.safe_dump({"comparators": [{"key": "StrategyA"}]}), encoding="utf-8",
    )
    (ws_key / "intervention_contract.yaml").write_text(
        yaml.safe_dump({
            "interventions": [{
                "lever_id": "StrategyA",
                "target_eligibility_denominator": "eligible_adults",
                "unit_cost_basis": "per_dose",
                "unit_cost": 50.0,
            }],
        }),
        encoding="utf-8",
    )
    assert snapshots.extract_contract_policy_levers(ws_key) == ["StrategyA"]
    h_miss, w_miss, m_miss = [], [], {}
    verifier.check_lever_flow_audit(ws_key, h_miss, w_miss, m_miss)
    assert any("TREATED_BILLED_MISMATCH" in x and "omits mandatory structured" in x for x in h_miss), h_miss


# ---------------------------------------------------------------------------
# ISSUE #526 AC2: Unbilled-stock "free-rider" protection probe (dynamic + static)
# ---------------------------------------------------------------------------

def test_issue_526_unbilled_stock_freerider_caught_and_clean_routed_engine_passes(tmp_path: Path) -> None:
    """Frozen engine applying (1 - ve) protection to pre-existing stock when uptake=0 is caught by
    the host dynamic zero-uptake invariance probe; clean compartment-routed engines pass cleanly.
    (Note: the heuristic AST check_unbilled_stock_freeriders was pruned in v4.7.0 Bucket C cleanup.)"""
    # 1. Pooled R with (1 - ve) applied even when uptake=0 -> caught by host dynamic zero-uptake probe!
    ws_bad = tmp_path / "freerider_direct"
    _write_valid_workspace(ws_bad)
    (ws_bad / "model" / "engine.py").write_text(
        "def rhs(S, I, R, foi, gamma, ve, uptake):\n"
        "    billed_inflow = uptake * gamma * I\n"
        "    dS = -foi * S\n"
        "    dI = foi * S + foi * (1.0 - ve) * R - gamma * I\n"
        "    dR = gamma * I - foi * (1.0 - ve) * R\n"
        "    return dS, dI, dR, billed_inflow\n\n"
        "def simulate(uptake=0.0, ve=0.0):\n"
        "    # Pre-existing R0=500 gets free (1 - ve) protection even when uptake=0!\n"
        "    R0 = 500.0\n"
        "    reinf = 0.2 * (1.0 - ve) * R0\n"
        "    return {'reinf': reinf, 'billed': uptake * 100.0}\n\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {'same_engine_verified': True, 'status_quo_train_modeled': {'cases|all|2015': 102.0}}\n",
        encoding="utf-8",
    )
    rep_cal = verifier.verify_workspace(ws_bad, stage="cal", write_report=False)
    assert not rep_cal["ok"]
    assert "TREATED_BILLED_MISMATCH" in rep_cal["hard_codes"], rep_cal
    assert any("zero-uptake free-rider" in m for m in rep_cal["hard_failures"]), rep_cal["hard_failures"]

    # 2. Clean compartment-routed engine (R + R_protected) -> 0 hard failures in host dynamic zero-uptake probe!
    ws_clean = tmp_path / "clean_routed"
    _write_valid_workspace(ws_clean)
    (ws_clean / "model" / "engine.py").write_text(
        "def rhs(S, I, R, R_protected, foi, gamma, ve, uptake):\n"
        "    dS = -foi * S\n"
        "    dI = foi * S + foi * R + foi * (1.0 - ve) * R_protected - gamma * I\n"
        "    dR = (1.0 - uptake) * gamma * I - foi * R\n"
        "    dR_protected = uptake * gamma * I - foi * (1.0 - ve) * R_protected\n"
        "    return dS, dI, dR, dR_protected\n\n"
        "def simulate(uptake=0.0, ve=0.0):\n"
        "    R0 = 500.0\n"
        "    R_protected = uptake * 100.0\n"
        "    reinf = 0.2 * R0 + 0.2 * (1.0 - ve) * R_protected\n"
        "    return {'reinf': reinf, 'billed': R_protected}\n\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {\n"
        "        'same_engine_verified': True,\n"
        "        'unbilled_stock_affected': False,\n"
        "        'zero_uptake_max_rel_diff': 0.0,\n"
        "        'status_quo_train_modeled': {'cases|national|2015': 102.0},\n"
        "    }\n",
        encoding="utf-8",
    )
    h_c, w_c, m_c = [], [], {}
    verifier.check_pre_unlock_frozen_probe(ws_clean, h_c, w_c, m_c)
    assert h_c == [], h_c
    assert m_c["host_unbilled_stock_probe"]["host_zero_uptake_probe"]["max_rel_diff"] == 0.0

    # 3. Codex P1 #1 & Gemini P0-2: Valid simulate() echoing params/timing OR stochastic RNG -> 0 false hard-fails!
    ws_echo = tmp_path / "echo_stoch"
    _write_valid_workspace(ws_echo)
    (ws_echo / "model" / "engine.py").write_text(
        "import random, time\n"
        "def simulate(uptake=0.0, ve=0.0):\n"
        "    return {'cases': 100.0 * (1.0 - ve * uptake), 'params': {'ve': ve}, 'elapsed_s': time.perf_counter()}\n"
        "def v3_coupling_probe(data_dir):\n"
        "    return {'same_engine_verified': True, 'status_quo_train_modeled': {'cases|national|2015': 102.0}}\n",
        encoding="utf-8",
    )
    he, we, me = [], [], {}
    verifier.check_pre_unlock_frozen_probe(ws_echo, he, we, me)
    assert he == [], he
    assert me["host_unbilled_stock_probe"]["host_zero_uptake_probe"]["max_rel_diff"] == 0.0


# ---------------------------------------------------------------------------
# ISSUE #526 AC3: Cost reconciliation (0.8 * 0.8 sensitivity bug) & symmetric billing
# ---------------------------------------------------------------------------

def test_issue_526_cost_lines_double_sensitivity_and_symmetric_billing(tmp_path: Path) -> None:
    """cost_lines() double-multiplying sensitivity (0.8 * 0.8 vs ODE 0.8) is caught by scenarios.csv
    reconciliation (including auto-inherited unit_cost from intervention_contract.yaml)."""
    ws = tmp_path / "cost_double_sens"
    _write_valid_workspace(ws)
    (ws / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Screening lever",
            "train_holdout_split": "train <= 2019, holdout >= 2020",
            "perspectives": ["health_system"],
            "horizons": ["10y"],
            "policy_levers": [{"id": "ScreenTreat", "label": "Screen and treat"}],
        }),
        encoding="utf-8",
    )
    (ws / "intervention_contract.yaml").write_text(
        yaml.safe_dump({
            "interventions": [{
                "lever_id": "ScreenTreat",
                "target_eligibility_denominator": "screened_positive_cohort",
                "unit_cost_basis": "per_treated_person",
                "unit_cost": 100.0,
            }],
        }),
        encoding="utf-8",
    )
    # ODE treats 10000 * 0.8 = 8000 (expected cost = $800,000), but cost_lines() accidentally did 10000 * 0.8 * 0.8 * $100 = $640,000!
    (ws / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "SOC,total_cases,health_system,50000,45000,55000\n"
        "ScreenTreat,total_cases,health_system,42000,38000,46000\n"
        "ScreenTreat,incremental_intervention_cost,health_system,640000,600000,680000\n",
        encoding="utf-8",
    )
    sens = json.loads((ws / "output" / "sensitivity.json").read_text(encoding="utf-8"))
    # Self-reported treated_flow == billed_flow == 8000, unit_cost auto-inherited from intervention_contract.yaml!
    sens["lever_flow_audit"] = {
        "ScreenTreat": {
            "in_frozen_engine": True,
            "target_population": "screened_positive",
            "treated_flow": 8000,
            "billed_flow": 8000,
        },
    }
    (ws / "output" / "sensitivity.json").write_text(json.dumps(sens), encoding="utf-8")

    h_bad, w_bad, m_bad = [], [], {}
    verifier.check_lever_flow_audit(ws, h_bad, w_bad, m_bad)
    assert any("TREATED_BILLED_MISMATCH" in x and "scenarios.csv" in x for x in h_bad), (h_bad, m_bad)

    # Fixing cost_lines() to $800,000 passes cleanly!
    (ws / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "SOC,total_cases,health_system,50000,45000,55000\n"
        "ScreenTreat,total_cases,health_system,42000,38000,46000\n"
        "ScreenTreat,incremental_intervention_cost,health_system,800000,760000,840000\n",
        encoding="utf-8",
    )
    h_ok, w_ok, m_ok = [], [], {}
    verifier.check_lever_flow_audit(ws, h_ok, w_ok, m_ok)
    assert h_ok == [], h_ok

    # Explicit discount_factor reconciles discounted $680,000 cleanly EVEN when undiscounted $800,000 is ALSO in scenarios.csv (Gemini P0-3 / Codex P1 #3)!
    (ws / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,discount_rate,point,ci_low,ci_high\n"
        "ScreenTreat,incremental_intervention_cost,health_system,0%,800000,760000,840000\n"
        "ScreenTreat,incremental_intervention_cost,health_system,3%,680000,640000,720000\n",
        encoding="utf-8",
    )
    sens["lever_flow_audit"]["ScreenTreat"]["discount_factor"] = 0.85
    (ws / "output" / "sensitivity.json").write_text(json.dumps(sens), encoding="utf-8")
    h_df, w_df, m_df = [], [], {}
    verifier.check_lever_flow_audit(ws, h_df, w_df, m_df)
    assert h_df == [], h_df

    # Codex P0 #3 & Gemini P1-1: Overriding locked unit_cost=100 with unit_cost=80 CANNOT hide the $640k bug!
    (ws / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "ScreenTreat,incremental_intervention_cost,health_system,640000,600000,680000\n"
        "ScreenTreat,treatment_cost,health_system,800000,760000,840000\n",
        encoding="utf-8",
    )
    sens["lever_flow_audit"]["ScreenTreat"].pop("discount_factor", None)
    sens["lever_flow_audit"]["ScreenTreat"]["unit_cost"] = 80.0
    (ws / "output" / "sensitivity.json").write_text(json.dumps(sens), encoding="utf-8")
    h_ovc, w_ovc, m_ovc = [], [], {}
    verifier.check_lever_flow_audit(ws, h_ovc, w_ovc, m_ovc)
    assert any("contradicting locked intervention_contract.yaml unit_cost" in x for x in h_ovc), h_ovc
    assert any("scenarios.csv[incremental_intervention_cost]" in x for x in h_ovc), h_ovc

    # Gemini P0-3 (#526 x #527) & Codex P1 #3/#4: FP-inclusive screening cost + shared portfolio scenario + non-stock protected_compartment_routed=False ALL pass cleanly!
    ws_port = tmp_path / "port_and_fp"
    _write_valid_workspace(ws_port)
    (ws_port / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "ScreenA,incremental_intervention_cost,health_system,145000,130000,160000\n"
        "PortfolioAB,incremental_intervention_cost,health_system,1000000,900000,1100000\n",
        encoding="utf-8",
    )
    h_pf, w_pf, m_pf = [], [], {}
    verifier.audit_lever_flow_map(
        {
            "ScreenA": {
                "in_frozen_engine": True, "lever_type": "screening", "protected_compartment_routed": False,
                "target_population": "screened_adults", "treated_flow": 500, "billed_flow": 500, "unit_cost": 100.0,
                "specificity": 0.90, "false_positive_cost_included": True, "false_positive_flow": 950,
            },
            "PortA": {
                "in_frozen_engine": True, "scenario_name": "PortfolioAB",
                "target_population": "cohort", "treated_flow": 8000, "billed_flow": 8000, "unit_cost": 100.0,
            },
            "PortB": {
                "in_frozen_engine": True, "scenario_name": "PortfolioAB",
                "target_population": "cohort", "treated_flow": 2000, "billed_flow": 2000, "unit_cost": 100.0,
            },
        },
        "test", h_pf, w_pf, m_pf,
        scenario_program_costs=verifier.check_lever_flow_audit.__globals__["_extract_scenario_program_costs"](ws_port),
    )
    assert h_pf == [] and w_pf == [], (h_pf, w_pf)

    # Symmetric over-billing without reconciliation -> HARD FAIL (even with billing_from_ode_flux=True); documented screening -> PASS!
    h_ov, w_ov, m_ov = [], [], {}
    verifier.audit_lever_flow_map(
        {"L1": {"in_frozen_engine": True, "target_population": "eligible", "treated_flow": 6400, "billed_flow": 8000, "billing_from_ode_flux": True}},
        "test", h_ov, w_ov, m_ov,
    )
    assert any("TREATED_BILLED_MISMATCH" in x and "over-bills" in x for x in h_ov), h_ov

    h_scr_ok, w_scr_ok, m_scr_ok = [], [], {}
    verifier.audit_lever_flow_map(
        {
            "MassScreen": {
                "in_frozen_engine": True, "lever_type": "screening", "target_population": "screened_population",
                "treated_flow": 500, "billed_flow": 10000, "billing_from_ode_flux": False,
                "billing_reconciliation": "10,000 screening tests billed; 500 true positives routed to treatment",
            },
        },
        "test", h_scr_ok, w_scr_ok, m_scr_ok,
    )
    assert h_scr_ok == [], h_scr_ok

    h_wf, w_wf, m_wf = [], [], {}
    verifier.audit_lever_flow_map(
        {"L1": {"in_frozen_engine": True, "target_population": "eligible", "treated_flow": 6400, "billed_flow": 8000, "wastage_factor": 1.25}},
        "test", h_wf, w_wf, m_wf,
    )
    assert h_wf == [], h_wf


# ---------------------------------------------------------------------------
# ISSUE #527 AC1 & AC2: Silent HR/RR clamping AST advisory & false-positive costs
# ---------------------------------------------------------------------------

def test_issue_527_silent_clamping_advisory_and_imperfect_test_fp_costs(tmp_path: Path) -> None:
    """Imperfect screening test (specificity < 1.0) omitting false_positive_cost_included triggers warning.
    (Note: the heuristic AST check_policy_driver_advisories was pruned in v4.7.0 Bucket C cleanup.)"""
    assert not hasattr(verifier, "check_policy_driver_advisories")

    # Imperfect-test false-positive cost accounting
    # 1. specificity=0.90 omitting false_positive_cost_included -> warn!
    h1, w1, m1 = [], [], {}
    verifier.audit_lever_flow_map(
        {"ScreenA": {"in_frozen_engine": True, "target_population": "adults", "treated_flow": 500, "billed_flow": 500, "specificity": 0.90}},
        "test", h1, w1, m1,
    )
    assert h1 == [] and any("false_positive_cost_included" in w for w in w1), w1
    assert "ScreenA" in (m1.get("imperfect_test_fp_cost_issues") or []), m1

    # 2b. false_positive_cost_included=False with no justification -> warn!
    h2, w2, m2 = [], [], {}
    verifier.audit_lever_flow_map(
        {"ScreenA": {"in_frozen_engine": True, "target_population": "adults", "treated_flow": 500, "billed_flow": 500, "specificity": 0.90, "false_positive_cost_included": False}},
        "test", h2, w2, m2,
    )
    assert any("no documented justification" in w for w in w2), w2

    # 2c. false_positive_cost_included=True with positive false_positive_flow -> 0 warnings!
    h3, w3, m3 = [], [], {}
    verifier.audit_lever_flow_map(
        {
            "ScreenA": {
                "in_frozen_engine": True,
                "target_population": "adults",
                "treated_flow": 500,
                "billed_flow": 500,
                "specificity": 0.90,
                "false_positive_cost_included": True,
                "false_positive_flow": 950,
            }
        },
        "test", h3, w3, m3,
    )
    assert h3 == [] and w3 == [] and "imperfect_test_fp_cost_issues" not in m3, (h3, w3, m3)

    # 2d. false_positive_cost_included=False with explicit justification -> 0 warnings!
    h4, w4, m4 = [], [], {}
    verifier.audit_lever_flow_map(
        {
            "ScreenA": {
                "in_frozen_engine": True,
                "target_population": "adults",
                "treated_flow": 500,
                "billed_flow": 500,
                "specificity": 0.90,
                "false_positive_cost_included": False,
                "false_positive_justification": "Confirmatory reflex assay cost is bundled inside screening unit_cost.",
            }
        },
        "test", h4, w4, m4,
    )
    assert h4 == [] and w4 == [], (h4, w4)


# ---------------------------------------------------------------------------
# ISSUE #527 AC3: Prompt regression, Python 3.10 AST/f-string & zero domain literals
# ---------------------------------------------------------------------------

def test_issue_527_prompts_py310_ast_and_zero_domain_literals() -> None:
    """SPEC_MATH_PROMPT and SPEC_POLICY_PROSE_PROMPT cover all #526/#527 checks with zero domain literals."""
    assert "specificity < 1.0" in SPEC_MATH_PROMPT and "false-positive" in SPEC_MATH_PROMPT
    assert "HR > 1.0" in SPEC_MATH_PROMPT and "clip" in SPEC_MATH_PROMPT
    assert "sub-sector" in SPEC_MATH_PROMPT or "coverage" in SPEC_MATH_PROMPT
    assert "unbilled-stock free-rider" in SPEC_MATH_PROMPT
    assert "reach parity" in SPEC_POLICY_PROSE_PROMPT and "100%" in SPEC_POLICY_PROSE_PROMPT

    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    for rel in (
        "v3/snapshots.py",
        "v3/orchestrator.py",
        "v3/verifier.py",
        "v3/_verifier/contract.py",
        "v3/_verifier/policy.py",
        "v3/_verifier/repro.py",
        "v3/prompts/templates.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                for val in node.values:
                    if isinstance(val, ast.FormattedValue):
                        seg = ast.get_source_segment(src, val.value)
                        assert not (seg and "\\" in seg), f"PEP-701 f-string backslash in {rel}:{val.lineno}: {seg}"
        m = forbidden.search(src)
        assert m is None, f"Domain literal {m.group(0)!r} found in {rel}"
