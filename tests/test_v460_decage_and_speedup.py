"""v4.6.0 tests: de-caged OS byte-freeze holdout_seal, cost-telemetry fix, and Wave-1 speedups."""
from __future__ import annotations

import ast
import csv
import json
import os
import stat
import zipfile
from pathlib import Path
from typing import Any

import pytest

from v3 import __version__ as V3_VERSION
from v3._dashboard.bundle import pack_run_bundle
from v3._dashboard.fit_extract import _load_fit_series
from v3._verifier.calibration import check_calibration_and_holdout
from v3._verifier.repro import check_offline_reproduction
from v3.adapters import claude_cli, codex_cli
from v3.consortium import _CONSORTIUM_TEAM_A_TIMEOUT_S, _LAB_PROBE_TIMEOUT_S
from v3.holdout_seal import HoldoutSealManager
from v3.orchestrator import V3Config, V3Orchestrator
from v3.snapshots import compute_exact_total_cost, write_study_ledger
from v3.verifier import verify_workspace


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sealed_workspace(tmp_path: Path, *, with_pre_unlock_preds: bool = False) -> tuple[Path, Path, HoldoutSealManager]:
    app = tmp_path / "app"
    state = tmp_path / "state"
    (app / "data_collected").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    (app / "output").mkdir(parents=True)
    (app / "data_collected" / "series.csv").write_text(
        "year,cases\n2019,100\n2020,120\n2021,150\n2022,180\n",
        encoding="utf-8",
    )
    (app / "decision_contract.yaml").write_text(
        "holdout_seal:\n"
        "  rules:\n"
        "    - file: series.csv\n"
        "      column: year\n"
        "      op: '>='\n"
        "      value: 2021\n",
        encoding="utf-8",
    )
    (app / "model" / "engine.py").write_text("BETA = 0.42\n", encoding="utf-8")
    (app / "model" / "reproduce.py").write_text("print('driver')\n", encoding="utf-8")
    (app / "output" / "calibration.json").write_text(
        json.dumps({"params": {"beta": 0.42}, "wape": 0.08}),
        encoding="utf-8",
    )
    (app / "output" / "calibration_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled,lo95,hi95\n"
        "train,cases,all,2019,100,98,90,106\n"
        "train,cases,all,2020,120,122,112,132\n",
        encoding="utf-8",
    )
    (app / "output" / "calibration_diagnostics_timeseries.csv").write_text(
        "metric,stratum,period,observed,modeled,residual\ncases,all,2019,100,98,-2\n",
        encoding="utf-8",
    )
    (app / "output" / "pivotal_target_checks.json").write_text(
        json.dumps({"all_passed": True, "targets": []}),
        encoding="utf-8",
    )
    (app / "output" / "stream_metadata.json").write_text(
        json.dumps({"streams": [{"name": "cases", "unit": "count"}]}),
        encoding="utf-8",
    )
    (app / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"rhat_max": 1.01, "ess_min": 500}),
        encoding="utf-8",
    )
    (app / "output" / "posterior_draws.json").write_text(
        json.dumps({"draws": [{"beta": 0.41}, {"beta": 0.43}]}),
        encoding="utf-8",
    )
    if with_pre_unlock_preds:
        (app / "output" / "pre_unlock_holdout_predictions.csv").write_text(
            "metric,stratum,period,modeled,lo95,hi95\n"
            "cases,all,2021,148,135,160\n"
            "cases,all,2022,175,160,190\n",
            encoding="utf-8",
        )
    mgr = HoldoutSealManager(app, state)
    led = mgr.seal_from_contract()
    assert led["seal_status"] == "sealed"
    return app, state, mgr


# ── Part A: De-caged OS byte-freeze + separate Stage-2b holdout artifacts ────


def test_v460_byte_freeze_readonly_and_separate_holdout_artifacts(tmp_path: Path) -> None:
    app, _state, mgr = _make_sealed_workspace(tmp_path, with_pre_unlock_preds=True)
    led = mgr.unlock_for_holdout()
    assert led["seal_status"] == "unlocked"
    assert led["holdout_looks"] == 1

    # All Stage-2a core outputs, posterior state, engine module, and pre-unlock predictions are OS read-only (no write bits).
    frozen_paths = [
        app / "model" / "engine.py",
        app / "output" / "calibration.json",
        app / "output" / "calibration_fit.csv",
        app / "output" / "calibration_diagnostics_timeseries.csv",
        app / "output" / "pivotal_target_checks.json",
        app / "output" / "stream_metadata.json",
        app / "output" / "posterior_diagnostics.json",
        app / "output" / "posterior_draws.json",
        app / "output" / "pre_unlock_holdout_predictions.csv",
    ]
    for fp in frozen_paths:
        assert (fp.stat().st_mode & 0o222) == 0, f"expected OS read-only mode on {fp.name}"

    # Stage 2b writes arbitrary keys (including historically regex-flagged names like zero_refit, rhat_max,
    # stacking_weights) into separate output/holdout_eval.json and output/holdout_fit.csv.
    (app / "output" / "holdout_eval.json").write_text(
        json.dumps({
            "zero_refit": True,
            "rhat_max": 1.01,
            "stacking_weights": {"m1": 0.6, "m2": 0.4},
            "holdout_wape": 0.04,
            "coverage_95": 1.0,
        }),
        encoding="utf-8",
    )
    (app / "output" / "holdout_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled,lo95,hi95\n"
        "holdout,cases,all,2021,150,148,135,160\n"
        "holdout,cases,all,2022,180,175,160,190\n",
        encoding="utf-8",
    )
    (app / "model" / "reproduce.py").write_text("print('driver_policy_v2')\n", encoding="utf-8")

    led2 = mgr.record_post_unlock_evaluation(label="stage2b_verify")
    assert led2["holdout_looks"] == 1
    integ = mgr.verify_frozen_integrity()
    assert integ["ok"] is True
    assert integ["core_ok"] is True
    assert integ["metadata_schema_violations"] == []
    assert integ["frozen_prediction_path_verified"] is True

    # Dashboard fit extraction & study ledger read holdout_fit.csv when unlocked, and redact it when sealed.
    unlocked_map, _ = _load_fit_series(app, allow_holdout=True)
    assert any(k.startswith("holdout|") for k in unlocked_map)
    sealed_map, _ = _load_fit_series(app, allow_holdout=False)
    assert not any(k.startswith("holdout|") for k in sealed_map)

    ledger_p = app / "output" / "study_ledger.json"
    write_study_ledger(app, ledger_p)
    ledger_doc = json.loads(ledger_p.read_text(encoding="utf-8"))
    fit_sum = ledger_doc.get("calibration_fit_summary") or {}
    assert fit_sum.get("holdout:cases", {}).get("n") == 2

    # Tampering a byte-frozen Stage-2a output after chmod +w MUST latch holdout_looks == 2 with exact filename attribution.
    cal_p = app / "output" / "calibration.json"
    os.chmod(cal_p, cal_p.stat().st_mode | stat.S_IWUSR)
    cal_p.write_text(json.dumps({"params": {"beta": 0.99}, "wape": 0.01}), encoding="utf-8")
    led3 = mgr.record_post_unlock_evaluation(label="tamper_check")
    assert led3["holdout_looks"] == 2
    integ_tampered = mgr.verify_frozen_integrity()
    assert integ_tampered["ok"] is False
    assert integ_tampered["state_unchanged"] is False
    assert any("output/calibration.json (modified)" in d for d in integ_tampered["changed_details"])


def test_v460_dashboard_bundle_and_verifier_holdout_fit_handling(tmp_path: Path) -> None:
    app, state, mgr = _make_sealed_workspace(tmp_path)
    # Plant holdout_fit.csv while still sealed; bundle export MUST redact it completely.
    (app / "output" / "holdout_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled,lo95,hi95\n"
        "holdout,cases,all,2021,150,148,135,160\n"
        "holdout,cases,all,2022,180,175,160,190\n",
        encoding="utf-8",
    )
    sealed_zip = tmp_path / "sealed_bundle.zip"
    pack_run_bundle(out_zip=sealed_zip, app_dir=app, log_dir=state)
    with zipfile.ZipFile(sealed_zip, "r") as zf:
        names = zf.namelist()
    assert not any(n.endswith("holdout_fit.csv") for n in names), f"sealed bundle leaked holdout_fit.csv: {names}"

    # Sealed verifier ignores holdout_fit.csv; unlocked full verifier reads holdout_fit.csv cleanly!
    h_cal, w_cal, m_cal = [], [], {}
    check_calibration_and_holdout(app, h_cal, w_cal, m_cal, stage="cal", sealed_preholdout=True)
    assert "holdout" not in (m_cal.get("cal_splits") or [])

    mgr.unlock_for_holdout()
    h_full, w_full, m_full = [], [], {}
    check_calibration_and_holdout(app, h_full, w_full, m_full, stage="full", sealed_preholdout=False)
    assert "train" in (m_full.get("cal_splits") or [])
    assert "holdout" in (m_full.get("cal_splits") or [])
    assert (m_full.get("holdout_stream_summary") or {}).get("cases", {}).get("n") == 2
    assert not any("holdout" in h.lower() and "missing" in h.lower() for h in h_full)

    unlocked_zip = tmp_path / "unlocked_bundle.zip"
    pack_run_bundle(out_zip=unlocked_zip, app_dir=app, log_dir=state)
    with zipfile.ZipFile(unlocked_zip, "r") as zf:
        u_names = zf.namelist()
    assert any(n.endswith("holdout_fit.csv") for n in u_names)


# ── Part B: Cost-telemetry undercount fix ────────────────────────────────────


def test_v460_claude_stream_session_id_and_exact_cost_summation(tmp_path: Path) -> None:
    stream_lines = [
        json.dumps({"type": "system", "subtype": "init", "session_id": "uuid-abc-123"}) + "\n",
        json.dumps({
            "type": "result",
            "session_id": "uuid-abc-123",
            "total_cost_usd": 4.25,
            "num_turns": 7,
            "result": "done",
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        }) + "\n",
    ]

    def fake_popen(cmd, **kwargs):
        return 0, stream_lines, False

    res = claude_cli.run_claude(
        "hello",
        model="claude-fable-5-2",
        cwd=tmp_path,
        cfg_dir=tmp_path / "cfg",
        log_path=tmp_path / "run.log",
        popen_fn=fake_popen,
    )
    assert res["claude_session_id"] == "uuid-abc-123"
    assert res["cost_usd"] == pytest.approx(4.25)

    # Distinct Claude UUIDs MUST be summed even when logical session_id collides; identical UUIDs take max().
    stages = [
        {"role": "builder", "provider": "anthropic", "session_id": "s2", "claude_session_id": "uuid-1", "cost_usd": 10.0, "cumulative_session": True},
        {"role": "builder", "provider": "anthropic", "session_id": "s2", "claude_session_id": "uuid-1", "cost_usd": 18.0, "cumulative_session": True},
        {"role": "builder", "provider": "anthropic", "session_id": "s2", "claude_session_id": "uuid-2", "cost_usd": 12.5, "cumulative_session": True},
        {"role": "critic", "provider": "openai", "session_id": "c1", "cost_usd": 0.75, "cumulative_session": False},
    ]
    b_usd, c_usd, tot_usd = compute_exact_total_cost(stages, "claude")
    assert b_usd == pytest.approx(30.5)
    assert c_usd == pytest.approx(0.75)
    assert tot_usd == pytest.approx(31.25)


def test_v460_orchestrator_rotates_session_id_on_fresh_builder_call(tmp_path: Path) -> None:
    app = tmp_path / "app"
    logs = tmp_path / "logs"
    state = tmp_path / "state"
    (app / "output").mkdir(parents=True)
    logs.mkdir(parents=True)
    calls: list[dict[str, Any]] = []

    def fake_builder(prompt, **kwargs):
        idx = len(calls) + 1
        calls.append(kwargs)
        return {
            "provider": "anthropic",
            "model": "claude-fable-5-2",
            "claude_session_id": f"claude-uuid-{idx}",
            "rc": 0,
            "timed_out": False,
            "seconds": 1.0,
            "turns": 1,
            "cost_usd": 5.0 * idx,
            "cost_estimated": False,
            "input_tokens": 100,
            "cached_tokens": 0,
            "output_tokens": 50,
            "final_text": "ok",
        }

    cfg = V3Config(
        app_dir=app,
        log_dir=logs,
        state_dir=state,
        builder="claude",
        builder_model="claude-fable-5-2",
    )
    orch = V3Orchestrator(cfg, builder_runner=fake_builder)
    orch._call_builder("s2a", "prompt 1", resume=False, session_id="s2_main", effort="high")
    # Calling again with resume=False and the SAME logical session_id must rotate session_id automatically!
    orch._call_builder("s2b", "prompt 2", resume=False, session_id="s2_main", effort="medium")

    recorded = orch.stages
    assert recorded[0]["session_id"] == "s2_main"
    assert recorded[1]["session_id"] != "s2_main"
    assert recorded[1]["session_id"].startswith("s2_main_fresh_")
    assert recorded[0]["claude_session_id"] == "claude-uuid-1"
    assert recorded[1]["claude_session_id"] == "claude-uuid-2"
    assert calls[0]["effort"] == "high"
    assert calls[1]["effort"] == "medium"
    _, _, tot_usd = compute_exact_total_cost(orch.stages, "claude")
    assert tot_usd == pytest.approx(15.0)


# ── Part C: Wave-1 Speedups ──────────────────────────────────────────────────


def test_v460_parallel_cleanroom_and_sha256_memoized_repro_cache(tmp_path: Path) -> None:
    app = tmp_path / "app"
    cache_dir = tmp_path / "state" / "repro_cache"
    (app / "data_collected").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    (app / "output").mkdir(parents=True)
    (app / "data_collected" / "obs.csv").write_text("year,val\n2020,100\n2021,110\n", encoding="utf-8")

    # Deterministic engine with v3_coupling_probe() + reproduce.py that increments a workspace-external counter file
    # ONLY would not work because of forbidden_roots, so we track via metrics['repro_cache_hit'] & repro_seconds!
    (app / "model" / "engine.py").write_text(
        "def simulate(scale=1.0):\n"
        "    return {'cases|all|2020': 100.0 * scale, 'cases|all|2021': 110.0 * scale}\n\n"
        "def v3_coupling_probe(data_dir):\n"
        "    sq = simulate(1.0)\n"
        "    alt = simulate(0.8)\n"
        "    return {\n"
        "        'status_quo_train_modeled': {'cases|all|2020': sq['cases|all|2020']},\n"
        "        'status_quo_outcomes': {'cases': 210.0},\n"
        "        'perturbed_outcomes': {'cases': 168.0},\n"
        "        'perturbed_scenario_name': 'intervention_low',\n"
        "    }\n",
        encoding="utf-8",
    )
    (app / "model" / "reproduce.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "from engine import simulate\n"
        "out = Path(os.environ['DMB_OUT_DIR'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "sq = simulate(1.0)\n"
        "alt = simulate(0.8)\n"
        "(out / 'scenarios.csv').write_text(\n"
        "    'scenario,metric,value\\n'\n"
        "    f'status_quo,cases,{sq[\"cases|all|2020\"] + sq[\"cases|all|2021\"]:.1f}\\n'\n"
        "    f'intervention_low,cases,{alt[\"cases|all|2020\"] + alt[\"cases|all|2021\"]:.1f}\\n',\n"
        "    encoding='utf-8',\n"
        ")\n"
        "(out / 'calibration_fit.csv').write_text(\n"
        "    'split,metric,stratum,period,observed,modeled\\n'\n"
        "    f'train,cases,all,2020,100,{sq[\"cases|all|2020\"]:.1f}\\n'\n"
        "    f'holdout,cases,all,2021,110,{sq[\"cases|all|2021\"]:.1f}\\n',\n"
        "    encoding='utf-8',\n"
        ")\n"
        "(out / 'sensitivity.json').write_text(json.dumps({'method': 'deterministic', 'cases_lo': 150.0, 'cases_hi': 220.0}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (app / "output" / "scenarios.csv").write_text(
        "scenario,metric,value\nstatus_quo,cases,210.0\nintervention_low,cases,168.0\n",
        encoding="utf-8",
    )
    (app / "output" / "calibration_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled\n"
        "train,cases,all,2020,100,100.0\n"
        "holdout,cases,all,2021,110,110.0\n",
        encoding="utf-8",
    )
    (app / "output" / "sensitivity.json").write_text(
        json.dumps({"method": "deterministic", "cases_lo": 150.0, "cases_hi": 220.0}),
        encoding="utf-8",
    )

    # Run 1: Cold run executes reproduce.py || v3_coupling_probe() concurrently and populates cache.
    hard1: list[str] = []
    warn1: list[str] = []
    m1: dict[str, Any] = {}
    check_offline_reproduction(app, hard1, warn1, m1, timeout_s=60, repro_cache_dir=cache_dir)
    assert hard1 == []
    assert m1["repro_cache_hit"] is False
    assert m1.get("host_coupling_probe_file") == "engine.py"
    assert m1.get("host_coupling_train_checked", 0) >= 1

    # Run 2: Prose-only edit to output/answer.md hits SHA-256 clean-room cache (repro_seconds == 0.0).
    (app / "output" / "answer.md").write_text("# Updated prose only\n", encoding="utf-8")
    hard2: list[str] = []
    warn2: list[str] = []
    m2: dict[str, Any] = {}
    check_offline_reproduction(app, hard2, warn2, m2, timeout_s=60, repro_cache_dir=cache_dir)
    assert hard2 == []
    assert m2["repro_cache_hit"] is True
    assert m2["repro_seconds"] == 0.0
    assert m2.get("host_coupling_probe_file") == "engine.py"
    assert m2.get("host_coupling_train_checked", 0) >= 1

    # Run 3: Tampering live output/scenarios.csv MUST still be caught on cache hit!
    (app / "output" / "scenarios.csv").write_text(
        "scenario,metric,value\nstatus_quo,cases,999.0\nintervention_low,cases,168.0\n",
        encoding="utf-8",
    )
    hard3: list[str] = []
    warn3: list[str] = []
    m3: dict[str, Any] = {}
    check_offline_reproduction(app, hard3, warn3, m3, timeout_s=60, repro_cache_dir=cache_dir)
    assert m3["repro_cache_hit"] is True
    assert any("diverge" in h.lower() or "parity" in h.lower() or "scenarios.csv" in h.lower() for h in hard3)

    # Restore valid scenarios.csv, then edit model/reproduce.py -> cache MISS!
    (app / "output" / "scenarios.csv").write_text(
        "scenario,metric,value\nstatus_quo,cases,210.0\nintervention_low,cases,168.0\n",
        encoding="utf-8",
    )
    repro_p = app / "model" / "reproduce.py"
    repro_p.write_text(repro_p.read_text(encoding="utf-8") + "# cache-bust comment\n", encoding="utf-8")
    hard4: list[str] = []
    warn4: list[str] = []
    m4: dict[str, Any] = {}
    check_offline_reproduction(app, hard4, warn4, m4, timeout_s=60, repro_cache_dir=cache_dir)
    assert hard4 == []
    assert m4["repro_cache_hit"] is False


def test_v460_stage125_blocking_only_gate(tmp_path: Path) -> None:
    app = tmp_path / "app"
    logs = tmp_path / "logs"
    state = tmp_path / "state"
    (app / "data_collected").mkdir(parents=True)
    (app / "output").mkdir(parents=True)
    logs.mkdir(parents=True)
    import hashlib
    series_bytes = b"year,cases\n2019,10\n2020,20\n2021,30\n"
    (app / "data_collected" / "series.csv").write_bytes(series_bytes)
    (app / "data_collected" / "manifest.json").write_text(
        json.dumps([{
            "file": "series.csv",
            "source": "https://example.org/data",
            "url": "https://example.org/data",
            "sha256": hashlib.sha256(series_bytes).hexdigest(),
        }]),
        encoding="utf-8",
    )
    (app / "decision_contract.yaml").write_text(
        "decision_question: Compare intervention vs status quo\n"
        "policy_levers:\n"
        "  - id: intervention_a\n"
        "    description: Scale intervention\n"
        "claims:\n"
        "  C1:\n"
        "    statement: Main outcome\n"
        "holdout_seal:\n"
        "  rules:\n"
        "    - file: series.csv\n"
        "      column: year\n"
        "      op: '>='\n"
        "      value: 2021\n",
        encoding="utf-8",
    )

    cfg = V3Config(app_dir=app, log_dir=logs, state_dir=state, mode="deep")
    orch = V3Orchestrator(cfg, verify_runner=lambda *a, **k: {"ok": True, "hard_failures": [], "warnings": [], "metrics": {}})
    builder_calls: list[tuple[str, bool, str | None]] = []

    def fake_builder(label, prompt, **kwargs):
        builder_calls.append((label, bool(kwargs.get("resume")), kwargs.get("effort")))
        return {"rc": 0, "cost_usd": 0.1, "final_text": "ok"}

    # 1) ADVISORY-only REVISE should NOT trigger stage125_data_topup.
    orch._call_builder = fake_builder
    orch._call_critic = lambda label, prompt, **kwargs: {
        "rc": 0,
        "cost_usd": 0.05,
        "final_text": json.dumps({
            "verdict": "REVISE",
            "critical_issues": [{"severity": "ADVISORY", "claim": "Optional extra age breakdown would be nice"}],
        }),
    }
    orch._run_stage125_data_gate("Test study", is_deep=True, budget_scale=1.0, s1_session="s1")
    assert builder_calls == []

    # 2) BLOCKING REVISE triggers stage125_data_topup with a fresh session (resume=False).
    orch._call_critic = lambda label, prompt, **kwargs: {
        "rc": 0,
        "cost_usd": 0.05,
        "final_text": json.dumps({
            "verdict": "REVISE",
            "critical_issues": [{"severity": "BLOCKING", "claim": "Missing primary denominator file"}],
        }),
    }
    orch._run_stage125_data_gate("Test study", is_deep=True, budget_scale=1.0, s1_session="s1")
    assert len(builder_calls) == 1
    assert builder_calls[0][0] == "stage125_data_topup"
    assert builder_calls[0][1] is False


def test_v460_consolidated_stage2a5_single_pass_vs_triage_guard(tmp_path: Path) -> None:
    from v3.orchestrator import _CalibrationState, _RunContext

    app = tmp_path / "app"
    logs = tmp_path / "logs"
    state = tmp_path / "state"
    (app / "output").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    logs.mkdir(parents=True)
    (app / "decision_contract.yaml").write_text(
        "claims:\n  C1:\n    statement: Main policy claim\n    pivotal: true\n",
        encoding="utf-8",
    )

    cfg = V3Config(app_dir=app, log_dir=logs, state_dir=state, mode="deep", consolidate_stage2a5_repairs=True)
    orch = V3Orchestrator(cfg)
    ctx = _RunContext(instruction="Test study", t_start=0.0, is_deep=True, budget_scale=1.0, comp_st={}, cloud_addendum="")
    cal_rep = {"ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {"pivotal_target_results": []}}
    cal = _CalibrationState(
        verification=cal_rep, stop_reason="ok", timed_out=False, session="s2",
        claims={"C1": "Main policy claim"}, consortium={},
    )

    repair_calls: list[tuple[str, bool, bool]] = []
    recheck_calls: list[str] = []

    orch._save_snapshot = lambda **kwargs: None  # type: ignore[assignment]
    orch._checkpoint = lambda *args, **kwargs: None  # type: ignore[assignment]
    orch._call_critic = lambda label, prompt, **kwargs: {  # type: ignore[assignment]
        "rc": 0,
        "final_text": json.dumps({
            "verdict": "REVISE",
            "summary": "Severe structural misfit on primary stream",
            "critical_issues": [{
                "id": "F1",
                "severity": "HIGH",
                "decision_impact": "pivotal",
                "root_cause": "fixable_formulation_or_data",
                "affected_claims": ["C1"],
                "claim": "Primary wave amplitude is off by 3x",
                "fix": "Fix transmission scaling",
            }],
        }),
    }

    def fake_repair_pass(context, calibration, repair_tag, recheck_tag, repair_prompt, *, use_fresh_frame, is_pivotal_pass, **kwargs):
        repair_calls.append((repair_tag, bool(use_fresh_frame), bool(is_pivotal_pass)))
        return {"findings": [], "study_admission": "admit", "claim_tiers": {"C1": "tier_1"}, "tier_counts": {"tier_1": 1}}, cal_rep, True

    orch._run_stage2a5_repair_pass = fake_repair_pass  # type: ignore[assignment]
    orch._recheck_findings = lambda label, *args, **kwargs: (recheck_calls.append(label) or ({"findings": [], "study_admission": "admit"}, cal_rep))  # type: ignore[assignment]
    orch._run_policy = lambda *args, **kwargs: {"ok": True}  # type: ignore[assignment]

    orch._review_calibration(ctx, cal, fresh_session=False)
    # Consolidated single-pass skips stage2a5_pre_policy_repair and goes straight to unified stage2a5_pivotal_backtrack!
    assert repair_calls == [("stage2a5_pivotal_backtrack", True, True)]
    assert recheck_calls == []


def test_v460_codex_api_key_only_fast_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_cli.reset_unavailable_models()
    monkeypatch.setattr(codex_cli, "_host_codex_auth_path", lambda: None)
    seen_models: list[str] = []

    def fake_run_once(prompt, **kwargs):
        seen_models.append(kwargs["model"])
        return {
            "provider": "openai",
            "model": kwargs["model"],
            "rc": 0,
            "timed_out": False,
            "timeout_reason": None,
            "seconds": 0.5,
            "cost_usd": 0.01,
            "cost_estimated": True,
            "input_tokens": 100,
            "cached_tokens": 0,
            "output_tokens": 50,
            "commands_executed": 0,
            "commands_failed": 0,
            "tool_rejections": 0,
            "read_only_mutations": [],
            "final_text": '{"verdict": "PASS"}',
        }, []

    monkeypatch.setattr(codex_cli, "_run_codex_once", fake_run_once)
    # Using default popen_fn=stream_popen with OPENAI_API_KEY and no host auth skips gpt-rosalind-* immediately!
    res = codex_cli.run_codex(
        "audit",
        model="gpt-rosalind-astra",
        fallback_model="gpt-6.2-sol-healthcare",
        cwd=tmp_path,
        codex_home=tmp_path / "codex_home",
        log_path=tmp_path / "codex.log",
        extra_env={"OPENAI_API_KEY": "sk-test-12345"},
    )
    assert seen_models == ["gpt-6.2-sol-healthcare"]
    assert res["fallback_triggered"] is True
    assert res["fallback_reason"] == "api_key_only_fast_fallback"
    assert res["requested_model"] == "gpt-rosalind-astra"


def test_v460_consortium_and_config_defaults_and_version_sync() -> None:
    parts = tuple(int(x) for x in V3_VERSION.split(".")[:3])
    assert parts >= (4, 6, 0), V3_VERSION
    cfg = V3Config(app_dir=Path("/tmp/a"), log_dir=Path("/tmp/l"), state_dir=Path("/tmp/s"))
    assert cfg.max_upfront_lab_rounds == 1
    assert cfg.consolidate_stage2a5_repairs is True
    assert _CONSORTIUM_TEAM_A_TIMEOUT_S == 420
    assert _LAB_PROBE_TIMEOUT_S == 360

    # Version sync across README & cowork-plugin
    assert f"v{V3_VERSION}" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    plugin_doc = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_doc["version"] == V3_VERSION
    assert V3_VERSION in (REPO_ROOT / "cowork-plugin" / "README.md").read_text(encoding="utf-8")
    assert V3_VERSION in (REPO_ROOT / "cowork-plugin" / "skills" / "policy-modeling" / "SKILL.md").read_text(encoding="utf-8")


def test_v460_python310_ast_and_zero_domain_literals() -> None:
    # Python 3.10 AST compatibility across v3/ and cloud/
    for sub in ("v3", "cloud"):
        root = REPO_ROOT / sub
        if not root.is_dir():
            continue
        for pyf in sorted(root.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf), feature_version=(3, 10))

    # Zero domain-specific pathogen/geography literals in v3/ and cowork-plugin/
    forbidden = ("polio", "measles", "tuberculosis", "covid", "pakistan", "afghanistan", "england", "wales")
    for sub in ("v3", "cowork-plugin"):
        root = REPO_ROOT / sub
        for f in sorted(root.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix not in (".py", ".md", ".json", ".yaml", ".yml"):
                continue
            txt = f.read_text(encoding="utf-8", errors="replace").lower()
            for tok in forbidden:
                assert tok not in txt, f"Domain literal {tok!r} leaked into {f.relative_to(REPO_ROOT)}"


def test_v460_pr552_review_hardening(tmp_path: Path) -> None:
    # 1) Newly created Stage-2a core file post-unlock (e.g. stream_metadata.json) trips byte-freeze!
    app1, _s1, mgr1 = _make_sealed_workspace(tmp_path / "case1")
    (app1 / "output" / "stream_metadata.json").unlink()
    mgr1.unlock_for_holdout()
    assert mgr1.verify_frozen_integrity()["ok"] is True
    (app1 / "output" / "stream_metadata.json").write_text(json.dumps({"streams": []}), encoding="utf-8")
    led1 = mgr1.record_post_unlock_evaluation(label="new_core")
    assert led1["holdout_looks"] == 2
    integ1 = mgr1.verify_frozen_integrity()
    assert integ1["ok"] is False
    assert any("output/stream_metadata.json (new_core_file)" in d for d in integ1["changed_details"])

    # 2) Prefixed replay posterior/params files trip seal while plain holdout_eval.json / trial_replay.json pass!
    app2, _s2, mgr2 = _make_sealed_workspace(tmp_path / "case2")
    mgr2.unlock_for_holdout()
    (app2 / "output" / "trial_replay.json").write_text(json.dumps({"arm_a": 0.4}), encoding="utf-8")
    assert mgr2.record_post_unlock_evaluation(label="plain_replay")["holdout_looks"] == 1
    (app2 / "output" / "holdout_fit_posterior_draws.csv").write_text("draw,beta\n0,0.9\n", encoding="utf-8")
    assert mgr2.record_post_unlock_evaluation(label="prefixed_refit")["holdout_looks"] == 2

    # 3) Non-holdout rows injected into output/holdout_fit.csv fail verification and are ignored by dashboard & ledger!
    app3, _s3, mgr3 = _make_sealed_workspace(tmp_path / "case3")
    mgr3.unlock_for_holdout()
    (app3 / "output" / "holdout_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled\n"
        "train,cases,all,2019,100,100\n"
        "holdout,cases,all,2021,150,148\n",
        encoding="utf-8",
    )
    h3, w3, m3 = [], [], {}
    check_calibration_and_holdout(app3, h3, w3, m3, stage="full", sealed_preholdout=False)
    assert any("non-holdout split" in h for h in h3)
    assert m3.get("n_train_rows") == 2  # injected train row was NOT merged!
    ser_map3, _ = _load_fit_series(app3, allow_holdout=True)
    assert len(ser_map3["train|cases|all"]["points"]) == 2
    led_p3 = app3 / "output" / "ledger3.json"
    write_study_ledger(app3, led_p3)
    assert json.loads(led_p3.read_text(encoding="utf-8"))["calibration_fit_summary"]["train:cases"]["n"] == 2

    # 4) Clean-room parity enforces holdout_fit.csv reproduction & busts cache on extra_pythonpath change!
    app4 = tmp_path / "case4" / "app"
    cache4 = tmp_path / "case4" / "repro_cache"
    ext_lib = tmp_path / "case4" / "ext_lib"
    for d in (app4 / "data_collected", app4 / "model", app4 / "output", ext_lib):
        d.mkdir(parents=True)
    (ext_lib / "helper_mod.py").write_text("FACTOR = 1.0\n", encoding="utf-8")
    (app4 / "data_collected" / "obs.csv").write_text("year,val\n2020,100\n2021,110\n", encoding="utf-8")
    (app4 / "model" / "reproduce.py").write_text(
        "import os\nfrom pathlib import Path\nimport helper_mod\n"
        "out = Path(os.environ['DMB_OUT_DIR'])\n"
        "(out / 'scenarios.csv').write_text(f'scenario,metric,value\\nstatus_quo,cases,{210.0 * helper_mod.FACTOR:.1f}\\n', encoding='utf-8')\n"
        "(out / 'calibration_fit.csv').write_text('split,metric,stratum,period,observed,modeled\\ntrain,cases,all,2020,100,100.0\\n', encoding='utf-8')\n"
        "(out / 'holdout_fit.csv').write_text('split,metric,stratum,period,observed,modeled\\nholdout,cases,all,2021,110,110.0\\nholdout,cases,all,2022,120,120.0\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (app4 / "output" / "scenarios.csv").write_text("scenario,metric,value\nstatus_quo,cases,210.0\n", encoding="utf-8")
    (app4 / "output" / "calibration_fit.csv").write_text("split,metric,stratum,period,observed,modeled\ntrain,cases,all,2020,100,100.0\n", encoding="utf-8")
    (app4 / "output" / "holdout_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled\nholdout,cases,all,2021,110,110.0\nholdout,cases,all,2022,120,120.0\n",
        encoding="utf-8",
    )
    h4a, w4a, m4a = [], [], {}
    check_offline_reproduction(app4, h4a, w4a, m4a, timeout_s=60, extra_pythonpath=str(ext_lib), repro_cache_dir=cache4)
    assert h4a == []
    assert m4a["repro_cache_hit"] is False
    assert m4a.get("repro_holdout_fit_rows") == "2/2"

    # Mutating extra_pythonpath helper_mod.py MUST miss cache and fail parity!
    (ext_lib / "helper_mod.py").write_text("FACTOR = 2.50\n", encoding="utf-8")
    h4b, w4b, m4b = [], [], {}
    check_offline_reproduction(app4, h4b, w4b, m4b, timeout_s=60, extra_pythonpath=str(ext_lib), repro_cache_dir=cache4)
    assert m4b["repro_cache_hit"] is False
    assert h4b != []

    # Shipped holdout_fit.csv mismatch is caught cleanly!
    (ext_lib / "helper_mod.py").write_text("FACTOR = 1.0\n", encoding="utf-8")
    (app4 / "output" / "holdout_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled\nholdout,cases,all,2021,110,999.0\nholdout,cases,all,2022,120,120.0\n",
        encoding="utf-8",
    )
    h4c, w4c, m4c = [], [], {}
    check_offline_reproduction(app4, h4c, w4c, m4c, timeout_s=60, extra_pythonpath=str(ext_lib), repro_cache_dir=cache4)
    assert any("holdout fit rows mismatching" in h for h in h4c)

