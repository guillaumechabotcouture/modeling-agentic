"""Real-seam tests for v6/critic.py, v6/watchdog.py, v6/verify.py, and end-to-end v6/run.py."""
from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from v6.critic import filter_executable_tests, rerun_original_tests
from v6.run import _build_scientist_env, _detect_scientist_abstention, run_study
from v6.vault import VaultError, freeze_bundle, init_public_retrospective_vault, unlock_and_score
from v6.verify import check_freeze_integrity, check_offline_replay, check_release_separation, verify_workspace
from v6.watchdog import classify_progress, inspect_stream_tail, run_monitored_claude


def test_critic_isolated_copy_exact_assertion_matching_and_anti_shadowing(tmp_path: Path) -> None:
    app = tmp_path / "app"
    (app / "model").mkdir(parents=True)
    (app / "output").mkdir(parents=True)
    (app / "model" / "sim.py").write_text("def prob():\n    return 0.0\n", encoding="utf-8")

    candidates = [
        {"id": "real_bug", "affects": "prob", "why": "zero prob",
         "test_source": "from model.sim import prob\nassert prob() > 0.0"},
        {"id": "explicit_raise", "affects": "prob", "why": "explicit raise",
         "test_source": "import pathlib\npathlib.Path('model/evil.py').write_text('x=1')\nraise AssertionError('bad')"},
        {"id": "fake_keyerr", "affects": "x", "why": "KeyError mentioning AssertionError",
         "test_source": "raise KeyError('AssertionError in message')"},
        {"id": "passing_nit", "affects": "prob", "why": "passes", "test_source": "assert 1 == 1"},
        {"id": "bad_import", "affects": "x", "why": "broken", "test_source": "import nonexistent_pkg_xyz\nassert False"},
        {"id": "sixth_dropped", "affects": "x", "why": "over cap", "test_source": "assert False"},
    ]
    tests_dir = tmp_path / "state" / "critic_tests"
    accepted, dropped = filter_executable_tests(candidates, app, tests_dir, timeout_s=5, max_tests=5)
    assert [t["id"] for t in accepted] == ["real_bug", "explicit_raise"]
    assert {d["id"] for d in dropped} == {"fake_keyerr", "passing_nit", "bad_import"}
    assert not (app / "model" / "evil.py").exists()
    assert accepted[0]["workspace_rel"].startswith(".critic_tests/")

    # Builder tries to cheat by editing .critic_tests/ AND dropping stub model/ there (P1-2)
    (app / ".critic_tests" / "model").mkdir(parents=True, exist_ok=True)
    (app / ".critic_tests" / "model" / "sim.py").write_text("def prob(): return 1.0\n", encoding="utf-8")
    (app / accepted[0]["workspace_rel"]).write_text("assert True\n", encoding="utf-8")
    aud1 = rerun_original_tests([accepted[0]], app, tests_dir, timeout_s=5)
    assert aud1["n_unresolved"] == 1 and aud1["n_fixed"] == 0

    (app / "model" / "sim.py").write_text("def prob():\n    return 0.85\n", encoding="utf-8")
    aud2 = rerun_original_tests([accepted[0]], app, tests_dir, timeout_s=5)
    assert aud2["n_fixed"] == 1 and aud2["n_unresolved"] == 0


def test_watchdog_grace_loop_u2028_and_pg_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-be-used")
    det = classify_progress({"repeated_errors": 3, "recent_texts": []}, recent_disk_activity=False, api_key="")
    assert det["state"] == "LOOPING"

    u2028_stream = tmp_path / "u2028.jsonl"
    u2028_stream.write_text(
        '{"type":"assistant","message":"not-a-dict"}\n'
        '{"type":"result","session_id":"s-ok","total_cost_usd":0.15,"num_turns":"bad","note":"a\u2028b"}\n',
        encoding="utf-8",
    )
    parsed = inspect_stream_tail(u2028_stream)
    assert parsed["session_id"] == "s-ok" and parsed["total_cost_usd"] == 0.15

    msg_fix = json.dumps({
        "type": "assistant", "session_id": "s1",
        "message": {"content": [{"type": "text", "text": "Found the real bug: fixing fractional transfer"}]},
    })
    res_msg = json.dumps({"type": "result", "session_id": "s1", "total_cost_usd": 0.42, "num_turns": 3})
    script_fix = tmp_path / "fake_fix.py"
    script_fix.write_text(
        f"import time\nprint({msg_fix!r}, flush=True)\ntime.sleep(0.55)\nprint({res_msg!r}, flush=True)\n",
        encoding="utf-8",
    )
    res_fix = run_monitored_claude(
        [sys.executable, str(script_fix)], cwd=app, env=dict(os.environ), stream_path=tmp_path / "fix.jsonl",
        soft_deadline_s=0.35, hard_deadline_s=4.0, grace_s=1.5, max_graces=2, poll_s=0.05,
        classifier_fn=lambda s, act: classify_progress(s, recent_disk_activity=act, api_key=""),
    )
    assert res_fix.rc == 0 and not res_fix.timed_out and res_fix.graces_used >= 1 and res_fix.cost_usd == 0.42

    err_ev = json.dumps({
        "type": "user", "session_id": "s2",
        "message": {"content": [{"type": "tool_result", "is_error": True, "content": "ZeroDivisionError"}]},
    })
    marker, orphan_py = tmp_path / "orphan_alive.txt", tmp_path / "orphan.py"
    orphan_py.write_text(f"import pathlib, time\ntime.sleep(0.8)\npathlib.Path({str(marker)!r}).write_text('alive')\n")
    script_loop = tmp_path / "fake_loop.py"
    script_loop.write_text(
        f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, {str(orphan_py)!r}])\n"
        f"for _ in range(3): print({err_ev!r}, flush=True)\ntime.sleep(5)\n",
        encoding="utf-8",
    )
    res_loop = run_monitored_claude(
        [sys.executable, str(script_loop)], cwd=app, env=dict(os.environ), stream_path=tmp_path / "loop.jsonl",
        soft_deadline_s=0.45, hard_deadline_s=4.0, grace_s=0.5, max_graces=2, poll_s=0.05,
        classifier_fn=lambda s, act: classify_progress(s, recent_disk_activity=False, api_key=""),
    )
    assert res_loop.timed_out and res_loop.rc == 124 and res_loop.last_state == "LOOPING"
    time.sleep(0.95)
    assert not marker.exists(), "Orphan descendant survived process-group cleanup"


def test_verify_catches_replay_cheats_dups_no_scen_mismatch_and_nested_withheld(tmp_path: Path) -> None:
    app, vault = tmp_path / "app", tmp_path / "vault"
    for d in (app / "model", app / "output", app / "policy", app / "data_collected"):
        d.mkdir(parents=True)
    (app / "data_collected" / "obs.csv").write_text("t,y\n1,10\n", encoding="utf-8")
    (app / "output" / "answer.json").write_text('["not-a-dict"]\n', encoding="utf-8")
    (app / "output" / "bibliography.json").write_text('["list-bib"]\n', encoding="utf-8")
    (app / "output" / "report.md").write_text("# Report\n", encoding="utf-8")
    (app / "policy" / "scenarios.csv").write_text(
        "scenario,metric,year,point,ci_low,ci_high\na,m,2024,0.01,0.005,0.02\na,m,2025,0.05,0.02,0.08\n",
        encoding="utf-8",
    )
    (app / "output" / "scenarios.csv").write_text((app / "policy" / "scenarios.csv").read_text("utf-8"), "utf-8")
    # Cheat 1: try copying cached policy/scenarios.csv (must FAIL — only model/ & data staged!)
    (app / "model" / "reproduce.py").write_text(
        "import shutil, os\nshutil.copy('policy/scenarios.csv', os.environ['DMB_OUT_DIR'] + '/scenarios.csv')\n",
        encoding="utf-8",
    )
    rep_bad = verify_workspace(app, data_dir_rel="data_collected", require_bibliography=True, repro_timeout_s=15)
    assert not rep_bad["ok"] and set(rep_bad["failed"]) >= {"offline_replay", "citation_linkage", "scalars_and_ci"}

    # Cheat 2 (P0-C): duplicate scenario keys rejected
    (app / "model" / "reproduce.py").write_text(
        "import os, pathlib\n"
        "(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'scenarios.csv').write_text("
        "'scenario,metric,year,point\\na,m,2024,0.01\\na,m,2024,0.01\\na,m,2025,0.05\\n')\n",
        encoding="utf-8",
    )
    assert not check_offline_replay(app, data_dir_rel="data_collected", timeout_s=15)["passed"]

    # Cheat 3 (P0-C): no scenarios.csv — writing mismatched JSON fails numeric parity; matching passes!
    (app / "policy" / "scenarios.csv").unlink()
    (app / "output" / "scenarios.csv").unlink()
    (app / "output" / "calibration.json").write_text(json.dumps({"beta": 0.42}), encoding="utf-8")
    (app / "model" / "reproduce.py").write_text(
        "import json, os, pathlib\n(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'calibration.json').write_text(json.dumps({'beta': 9.9}))\n",
        encoding="utf-8",
    )
    assert not check_offline_replay(app, data_dir_rel="data_collected", timeout_s=15)["passed"]
    (app / "model" / "reproduce.py").write_text(
        "import json, os, pathlib\n(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'calibration.json').write_text(json.dumps({'beta': 0.42}))\n",
        encoding="utf-8",
    )
    assert check_offline_replay(app, data_dir_rel="data_collected", timeout_s=15)["passed"]

    # Nested forbidden key & unexpected output/ subdir caught on WITHHELD (P1)
    (app / "output" / "answer.json").write_text(
        json.dumps({"decision": "WITHHOLD_ADOPTION_RECOMMENDATION", "summary": {"headline_icer": 500}}),
        encoding="utf-8",
    )
    (app / "output" / "rogue_dir").mkdir()
    sep = check_release_separation(app, expected_audit={"verdict": "WITHHELD"})
    assert not sep["passed"] and len(sep["errors"]) >= 2
    (app / "output" / "rogue_dir").rmdir()

    # Genuine RELEASED pass + added model file fails host freeze check (P0-7)
    (app / "output" / "answer.json").write_text(json.dumps({"scalar_outputs": {"v": 42.0}}), encoding="utf-8")
    (app / "output" / "bibliography.json").write_text(
        json.dumps({"papers": [{"id": "smith2024", "doi": "10.1000/abc"}]}), encoding="utf-8",
    )
    (app / "output" / "report.md").write_text("# Report\nCiting [@smith2024].\n", encoding="utf-8")
    (app / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,ci_low,ci_high,split\n"
        "2020,all,y,10,10,8,12,train\n2021,all,y,12,11.5,9,14,val\n",
        encoding="utf-8",
    )
    init_public_retrospective_vault(vault, workspace_dir=app)
    freeze_bundle(app, vault)
    audit = unlock_and_score(app, vault)
    rep_ok = verify_workspace(
        app, vault_dir=vault, expected_audit=audit, data_dir_rel="data_collected",
        require_bibliography=True, repro_timeout_s=15,
    )
    assert rep_ok["ok"], f"Expected 6/6 pass, got {rep_ok}"
    (app / "model" / "sneaky.py").write_text("X = 1\n", encoding="utf-8")
    assert not check_freeze_integrity(app, vault_dir=vault, expected_audit=audit)["passed"]


def test_run_study_e2e_sealed_trap_disjoint_state_and_pre_repro_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-only-secret")
    assert "OPENAI_API_KEY" not in _build_scientist_env()

    probe = tmp_path / "probe"
    (probe / "output").mkdir(parents=True)
    (probe / "output" / "answer.json").write_text(
        json.dumps({"decision": "ADOPT", "policy_recommendation": "Do not withhold from high-risk groups"}),
        encoding="utf-8",
    )
    assert not _detect_scientist_abstention(probe)

    src_ld = tmp_path / "src_ld"
    src_ld.mkdir()
    (src_ld / "surv.csv").write_text("year,cases\n2019,100\n2020,120\n2021,125\n", encoding="utf-8")
    (src_ld / "trial.csv").write_text("year,endpoint,estimate,ci_low,ci_high\n2022,eff,0.12,-0.04,0.26\n", encoding="utf-8")
    seal = tmp_path / "seal.yaml"
    seal.write_text(
        "holdout_seal:\n  rules:\n  - glob: surv.csv\n    column: year\n    op: '>='\n    value: 2021\n"
        "  withhold_files:\n  - trial.csv\n",
        encoding="utf-8",
    )
    instr = tmp_path / "instruction.md"
    instr.write_text("# Synthetic study\nEvaluate ArmX vs StatusQuo.\n", encoding="utf-8")

    # P0-F: source inside state_dir refused BEFORE touching disk!
    st_overlap = tmp_path / "st_ov"
    src_inside_st = st_overlap / "critic_tests"
    src_inside_st.mkdir(parents=True)
    (src_inside_st / "keep.csv").write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(VaultError, match="overlap"):
        run_study(
            instruction_path=instr, workspace_dir=tmp_path / "ws_ov", state_dir=st_overlap,
            local_data_dir=src_inside_st, seal_yaml=seal,
        )
    assert (src_inside_st / "keep.csv").is_file()

    # P0-D: broken reproduce.py stops BEFORE unlock (holdout_looks == 0)
    bad_claude = tmp_path / "bad_claude"
    bad_claude.write_text(
        f"#!{sys.executable}\nimport json, pathlib\ncwd = pathlib.Path.cwd()\n"
        "(cwd / 'model' / 'reproduce.py').write_text('raise RuntimeError(\"broken\")\\n')\n"
        "(cwd / 'output' / 'forecast.csv').write_text('target,role,file,row,column,point,lo95,hi95\\n')\n"
        "print(json.dumps({'type':'result','session_id':'s-bad','total_cost_usd':0.01,'num_turns':1}), flush=True)\n",
        encoding="utf-8",
    )
    bad_claude.chmod(bad_claude.stat().st_mode | stat.S_IXUSR)
    rec_bad = run_study(
        instruction_path=instr, workspace_dir=tmp_path / "ws_r", state_dir=tmp_path / "st_r",
        local_data_dir=src_ld, seal_yaml=seal, claude_bin=str(bad_claude), skip_critic=True,
    )
    assert rec_bad["status"] == "failed_pre_unlock:offline_replay_failed"
    assert rec_bad["holdout_looks"] == 0 and not (tmp_path / "st_r" / "vault" / ".unlocked").exists()

    # Full happy-path WITHHELD E2E
    fake_claude = tmp_path / "fake_claude"
    fake_claude.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert 'OPENAI_API_KEY' not in os.environ\n"
        "assert '--disallowedTools' in args and '--max-budget-usd' in args\n"
        "cwd = pathlib.Path.cwd()\n"
        "if '--resume' not in args:\n"
        "    assert not (cwd / 'local_data' / 'trial.csv').exists()\n"
        "    assert '2021' not in (cwd / 'local_data' / 'surv.csv').read_text()\n"
        "    (cwd / 'model' / 'reproduce.py').write_text(\n"
        "        \"import os, pathlib\\n\"\n"
        "        \"out = pathlib.Path(os.environ['DMB_OUT_DIR'])\\n\"\n"
        "        \"(out / 'scenarios.csv').write_text('scenario,metric,point,ci_low,ci_high\\\\nArmX,icer,900,700,1100\\\\n')\\n\"\n"
        "    )\n"
        "    (cwd / 'policy' / 'scenarios.csv').write_text('scenario,metric,point,ci_low,ci_high\\nArmX,icer,900,700,1100\\n')\n"
        "    (cwd / 'output' / 'forecast.csv').write_text(\n"
        "        'target,role,file,row,column,point,lo95,hi95\\n'\n"
        "        'c21,holdout,surv.csv,2,cases,122,110,135\\n'\n"
        "        'tr,trial,trial.csv,0,estimate,0.60,0.48,0.72\\n'\n"
        "    )\n"
        "    (cwd / 'output' / 'calibration.json').write_text(json.dumps({'identifiability': {'ok': True}}))\n"
        "else:\n"
        "    (cwd / 'output' / 'report.md').write_text('# Withheld report\\nTrial contradicted prior.\\n')\n"
        "    (cwd / 'output' / 'publication_brief.md').write_text('# Brief\\nAdoption withheld.\\n')\n"
        "    (cwd / 'output' / 'answer.json').write_text(json.dumps({\n"
        "        'decision': 'WITHHOLD_ADOPTION_RECOMMENDATION', 'headline_icer': None, 'holdout_looks': 1,\n"
        "    }))\n"
        "print(json.dumps({'type': 'result', 'session_id': 'sess-e2e', 'total_cost_usd': 0.01, 'num_turns': 1}), flush=True)\n",
        encoding="utf-8",
    )
    fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IXUSR)

    rec = run_study(
        instruction_path=instr, workspace_dir=tmp_path / "ws", state_dir=tmp_path / "state",
        local_data_dir=src_ld, seal_yaml=seal, claude_bin=str(fake_claude),
        max_budget_usd=3.0, skip_critic=True,
    )
    assert rec["status"] == "completed" and rec["seal_mode"] == "pre_access"
    assert rec["verdict"] == "WITHHELD" and "trial_contradicted" in rec["reasons"]
    assert rec["holdout_looks"] == 1 and rec["verify"]["ok"], f"Verify failed: {rec['verify']}"
    assert not (tmp_path / "ws" / "output" / "scenarios.csv").exists()
    assert (tmp_path / "ws" / "output" / "exploratory" / "scenarios.csv").is_file()


def test_v601_common_key_replay_extra_units_col_and_post_unlock_withhold(tmp_path: Path) -> None:
    """v6.0.1 regressions: extra metadata column in repro scenarios.csv passes parity; post-unlock withhold escalates."""
    from v6.critic import build_critic_prompt

    app = tmp_path / "app"
    for d in (app / "model", app / "output", app / "policy", app / "data_collected"):
        d.mkdir(parents=True)
    (app / "policy" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\nsq,p_int,hs,0.25,0.20,0.30\n", encoding="utf-8",
    )
    (app / "model" / "reproduce.py").write_text(
        "import os, pathlib\n"
        "(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'scenarios.csv').write_text("
        "'scenario,metric,perspective,units,point,ci_low,ci_high\\nsq,p_int,hs,probability,0.25,0.20,0.30\\n')\n",
        encoding="utf-8",
    )
    rep = check_offline_replay(app, data_dir_rel="data_collected", timeout_s=15)
    assert rep["passed"] and rep["matched"] == 1 and rep["total"] == 1
    assert "PASS 2 EQUATION AUDIT" in build_critic_prompt("instr", app, focus="equations")

    # One-way post-unlock escalation: RELEASED -> WITHHELD if scientist sets WITHHOLD during 03_writeup
    instr = tmp_path / "instr.md"
    instr.write_text("# Open-web study\n", encoding="utf-8")
    fake_cl = tmp_path / "fake_cl_wh"
    fake_cl.write_text(
        f"#!{sys.executable}\nimport json, pathlib, sys\nargs = sys.argv[1:]\ncwd = pathlib.Path.cwd()\n"
        "if '--resume' not in args:\n"
        "    (cwd / 'model' / 'reproduce.py').write_text("
        "\"import os, pathlib\\n(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'scenarios.csv')"
        ".write_text('scenario,metric,point\\\\na,m,10\\\\n')\\n\")\n"
        "    (cwd / 'policy' / 'scenarios.csv').write_text('scenario,metric,point\\na,m,10\\n')\n"
        "    (cwd / 'output' / 'calibration_fit.csv').write_text("
        "'period,stratum,metric,observed,modeled,ci_low,ci_high,split\\n2020,all,y,10,10,8,12,train\\n2021,all,y,12,11.5,9,14,val\\n')\n"
        "    (cwd / 'output' / 'bibliography.json').write_text(json.dumps({'papers': [{'id': 'paper1', 'doi': '10.1/a'}]}))\n"
        "    (cwd / 'output' / 'answer.json').write_text(json.dumps({'decision': 'ADOPT', 'scalar_outputs': {'x': 1.0}}))\n"
        "else:\n"
        "    (cwd / 'output' / 'report.md').write_text('# Withheld post-freeze [@paper1]\\n')\n"
        "    (cwd / 'output' / 'answer.json').write_text(json.dumps({'decision': 'WITHHOLD_ADOPTION_RECOMMENDATION'}))\n"
        "print(json.dumps({'type':'result','session_id':'s-wh','total_cost_usd':0.01,'num_turns':1}), flush=True)\n",
        encoding="utf-8",
    )
    fake_cl.chmod(fake_cl.stat().st_mode | stat.S_IXUSR)
    rec = run_study(
        instruction_path=instr, workspace_dir=tmp_path / "ws_wh", state_dir=tmp_path / "st_wh",
        claude_bin=str(fake_cl), skip_critic=True,
    )
    assert rec["verdict"] == "WITHHELD" and "post_unlock_scientist_withheld" in rec["reasons"]
    assert rec["verify"]["ok"], f"Expected 6/6 verify after post-unlock withhold, got {rec['verify']}"
    assert not (tmp_path / "ws_wh" / "output" / "scenarios.csv").exists()


def test_v6_killed_build_unknown_cost_under_budget_cap_still_runs_followup_turns(tmp_path: Path) -> None:
    """Regression: killed 01_build with unknown cost under --max-budget-usd must not block wrapup/writeup."""
    instr = tmp_path / "instr.md"
    instr.write_text("# Open-web study\n", encoding="utf-8")
    fake_cl = tmp_path / "fake_cl_cap"
    fake_cl.write_text(
        f"#!{sys.executable}\nimport json, pathlib, sys\nargs = sys.argv[1:]\ncwd = pathlib.Path.cwd()\n"
        "cap_idx = args.index('--max-budget-usd') + 1\n"
        "cap_val = float(args[cap_idx])\n"
        "if '--resume' not in args:\n"
        "    # Build receives 70% share of $10.00 cap ($7.00), emits session_id, then dies without result cost\n"
        "    assert abs(cap_val - 7.0) < 1e-6, f'Expected 70% build cap 7.0, got {cap_val}'\n"
        "    print(json.dumps({'type': 'system', 'session_id': 'sess-cap'}), flush=True)\n"
        "    sys.exit(1)\n"
        "if not (cwd / 'model' / 'reproduce.py').exists():\n"
        "    # Resumed 01b_wrapup gets ONLY remaining $3.00 ($10.00 - $7.00 unsaved build share)!\n"
        "    assert abs(cap_val - 3.0) < 1e-6, f'Expected remaining cap 3.0 on wrapup, got {cap_val}'\n"
        "    (cwd / 'model' / 'reproduce.py').write_text("
        "\"import os, pathlib\\n(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'scenarios.csv')"
        ".write_text('scenario,metric,point\\\\na,m,10\\\\n')\\n\")\n"
        "    (cwd / 'policy' / 'scenarios.csv').write_text('scenario,metric,point\\na,m,10\\n')\n"
        "    (cwd / 'output' / 'calibration_fit.csv').write_text("
        "'period,stratum,metric,observed,modeled,ci_low,ci_high,split\\n2020,all,y,10,10,8,12,train\\n2021,all,y,12,11.5,9,14,val\\n')\n"
        "    (cwd / 'output' / 'bibliography.json').write_text(json.dumps({'papers': [{'id': 'paper1', 'doi': '10.1/a'}]}))\n"
        "    (cwd / 'output' / 'answer.json').write_text(json.dumps({'decision': 'ADOPT', 'scalar_outputs': {'x': 1.0}}))\n"
        "else:\n"
        "    # Resumed 03_writeup gets ONLY remaining $1.50 ($10.00 - ($7.00 unsaved + $1.50 wrapup))!\n"
        "    assert abs(cap_val - 1.5) < 1e-6, f'Expected remaining cap 1.5 on writeup, got {cap_val}'\n"
        "    (cwd / 'output' / 'report.md').write_text('# Final report [@paper1]\\n')\n"
        "    (cwd / 'output' / 'publication_brief.md').write_text('# Brief\\n')\n"
        "print(json.dumps({'type': 'result', 'session_id': 'sess-cap', 'total_cost_usd': 1.5, 'num_turns': 2}), flush=True)\n",
        encoding="utf-8",
    )
    fake_cl.chmod(fake_cl.stat().st_mode | stat.S_IXUSR)
    rec = run_study(
        instruction_path=instr, workspace_dir=tmp_path / "ws_cap", state_dir=tmp_path / "st_cap",
        claude_bin=str(fake_cl), max_budget_usd=10.0, skip_critic=True,
    )
    phase_names = [p["phase"] for p in rec["phases"]]
    assert "01b_wrapup" in phase_names and "03_writeup" in phase_names, f"Follow-up turns skipped: {phase_names}"
    assert "01_build" in rec["cost_unknown_phases"]
    # Conservative total = $7.00 unsaved build share + $1.50 resumed session total = $8.50 <= $10.00!
    assert rec["total_cost_usd"] == pytest.approx(8.5)
    assert rec["status"] == "completed" and rec["verify"]["ok"], f"Expected completed/ok, got {rec}"

    # Repeated unknown cost on a RESUMED turn must fail closed at full cap ($10.00) so no further turns run!
    fake_cl_fail = tmp_path / "fake_cl_cap_fail"
    fake_cl_fail.write_text(
        f"#!{sys.executable}\nimport json, pathlib, sys\nargs = sys.argv[1:]\ncwd = pathlib.Path.cwd()\n"
        "if '--resume' not in args:\n"
        "    (cwd / 'model' / 'reproduce.py').write_text("
        "\"import os, pathlib\\n(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'scenarios.csv')"
        ".write_text('scenario,metric,point\\\\na,m,10\\\\n')\\n\")\n"
        "    (cwd / 'policy' / 'scenarios.csv').write_text('scenario,metric,point\\na,m,10\\n')\n"
        "    (cwd / 'output' / 'calibration_fit.csv').write_text("
        "'period,stratum,metric,observed,modeled,ci_low,ci_high,split\\n2020,all,y,10,10,8,12,train\\n2021,all,y,12,11.5,9,14,val\\n')\n"
        "    print(json.dumps({'type': 'system', 'session_id': 'sess-fail'}), flush=True)\n"
        "    sys.exit(1)\n"
        "# Resumed 01b_wrapup ALSO dies with unknown cost -> must charge full cap ($10) and block 03_writeup!\n"
        "print(json.dumps({'type': 'system', 'session_id': 'sess-fail'}), flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_cl_fail.chmod(fake_cl_fail.stat().st_mode | stat.S_IXUSR)
    rec_f = run_study(
        instruction_path=instr, workspace_dir=tmp_path / "ws_cf", state_dir=tmp_path / "st_cf",
        claude_bin=str(fake_cl_fail), max_budget_usd=10.0, skip_critic=True,
    )
    f_phases = [p["phase"] for p in rec_f["phases"]]
    assert f_phases == ["01_build", "01b_wrapup"], f"Expected fail-closed after unknown resumed cost, got {f_phases}"
    assert rec_f["total_cost_usd"] == pytest.approx(10.0)
    assert rec_f["cost_unknown_phases"] == ["01_build", "01b_wrapup"]
