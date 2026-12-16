#!/usr/bin/env python3
"""Self-tests for the modeling-agentic Claude Cowork plugin, interactive dashboard, and symmetric MCP server."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO_ROOT / "cowork-plugin"
SCRIPTS_DIR = PLUGIN_SRC / "skills" / "policy-modeling" / "scripts"
MCP_DIR = PLUGIN_SRC / "mcp_bridge"
for p in (REPO_ROOT, SCRIPTS_DIR, MCP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_dashboard  # noqa: E402
import cross_family_critic  # noqa: E402
import install_mcp  # noqa: E402
from scripts import build_cowork_plugin  # noqa: E402

# 1x1 valid PNG bytes for synthetic figure embedding test
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _parse_frontmatter(path: Path) -> dict:
    txt = path.read_text(encoding="utf-8")
    assert txt.startswith("---\n"), f"Missing YAML frontmatter in {path}"
    end = txt.index("\n---\n", 4)
    data = yaml.safe_load(txt[4:end])
    assert isinstance(data, dict), f"Frontmatter not a mapping in {path}"
    return data


def test_plugin_manifest_and_frontmatter() -> None:
    from v3 import __version__

    man = json.loads((PLUGIN_SRC / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert man["name"] == "modeling-agentic"
    assert man["version"] == __version__
    assert len(man["description"]) > 40

    cmds = sorted((PLUGIN_SRC / "commands").glob("*.md"))
    assert {c.stem for c in cmds} == {"start", "calibrate", "policy", "verify", "critique", "dashboard", "publish"}
    for c in cmds:
        fm = _parse_frontmatter(c)
        assert fm.get("description"), f"Empty description in {c}"

    agents = sorted((PLUGIN_SRC / "agents").glob("*.md"))
    assert {a.stem for a in agents} == {"math-code-auditor", "visual-cal-auditor", "policy-prose-auditor"}
    for a in agents:
        fm = _parse_frontmatter(a)
        assert fm.get("name") == a.stem
        assert fm.get("description")

    skill_md = PLUGIN_SRC / "skills" / "policy-modeling" / "SKILL.md"
    sfm = _parse_frontmatter(skill_md)
    assert sfm.get("name") == "policy-modeling"
    for ref in ("exoskeleton_api.md", "deliverable_contract.md", "deep_research_mode.md"):
        assert (PLUGIN_SRC / "skills" / "policy-modeling" / "references" / ref).is_file()


def test_zero_domain_literals_in_cowork_plugin() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|afghanistan|brazil|polio|wpv1|cvdpv2)\b",
        re.I,
    )
    for root in (PLUGIN_SRC, REPO_ROOT / "scripts" / "build_cowork_plugin.py"):
        files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        for f in files:
            if f.suffix.lower() not in (".py", ".md", ".json", ".yaml", ".yml"):
                continue
            m = forbidden.search(f.read_text(encoding="utf-8", errors="replace"))
            assert m is None, f"Forbidden domain literal {m.group(0)!r} in {f}"


def _make_synthetic_workspace(ws: Path) -> None:
    (ws / "data_collected").mkdir(parents=True, exist_ok=True)
    (ws / "model").mkdir(parents=True, exist_ok=True)
    (ws / "output").mkdir(parents=True, exist_ok=True)
    (ws / "decision_contract.yaml").write_text("question: Synthetic test\nmode: deep\n", encoding="utf-8")
    (ws / "steering_log.md").write_text("- 2026-12-05: Keep RCT efficacy anchored.\n", encoding="utf-8")
    (ws / "output" / "fig1_calibration_holdout.png").write_bytes(TINY_PNG)
    (ws / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,ci_low,ci_high,split\n"
        "2020,region_a,incidence,100,98,85,112,train\n"
        "2021,region_a,incidence,110,108,94,122,train\n"
        "2022,region_a,incidence,120,118,102,134,holdout\n"
        "2022,region_a,incidence_h1,120,124,105,144,holdout\n"
        "2022,region_a,incidence_h2,120,112,96,128,holdout\n"
        "2021,region_a,incidence,110,106,92,121,rolling_fold1\n",
        encoding="utf-8",
    )
    (ws / "output" / "model_spec.yaml").write_text(
        "geography: Test Region\nparadigm: Compartmental ensemble\ncompartments: [S, I, R]\ncomparators: [S0, S1]\nprimary_outcomes: [dalys_averted]\n",
        encoding="utf-8",
    )
    (ws / "output" / "calibration.json").write_text(
        json.dumps({
            "method": "AMIS",
            "pre_calibration": {
                "prior_predictive": {"status": "ok", "coverage_frac": 0.92},
                "synthetic_recovery": {"recovery_ok": True, "parameters": {"beta": {"mean_shrinkage": 0.84}}},
            },
            "benchmark_replay": {
                "h1": [{"name": "seroconversion_rate_pct", "engine": 0.49, "target": 0.50, "ci": [0.42, 0.58], "passed": True, "role": "anchored"}],
                "h2": [{"name": "seroconversion_rate_pct", "engine": 0.47, "target": 0.50, "ci": [0.42, 0.58], "passed": True, "role": "anchored"}],
            },
            "identifiability": {
                "ess": 1200, "rhat_max": 1.01,
                "per_hypothesis": {
                    "h1": {"parameters": {
                        "beta": {"post_median": 0.42, "contraction_pct": 88.5, "classification": "data_constrained", "boundary_hit": False},
                        "waning": {"post_median": 0.15, "contraction_pct": 12.0, "classification": "prior_dominated", "boundary_hit": False},
                    }},
                    "h2": {"parameters": {
                        "beta": {"post_median": 0.39, "contraction_pct": 81.0, "classification": "data_constrained", "boundary_hit": False},
                    }},
                },
            },
            "ensemble_stacking": {"weights": {"H1": 0.65, "H2": 0.35}, "stacked_lpd": -12.4, "effective_n_models": 1.83},
        }),
        encoding="utf-8",
    )
    (ws / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high,units\n"
        "S0,incremental_cost_usd,health_system,0,0,0,USD\n"
        "S0,dalys_averted,health_system,0,0,0,DALYs\n"
        "S1,incremental_cost_usd,health_system,100000,85000,115000,USD\n"
        "S1,dalys_averted,health_system,400,320,480,DALYs\n"
        "S1__H1,incremental_cost_usd,health_system,100000,85000,115000,USD\n"
        "S1__H1,dalys_averted,health_system,450,360,540,DALYs\n"
        "S1__H2,incremental_cost_usd,health_system,100000,85000,115000,USD\n"
        "S1__H2,dalys_averted,health_system,310,240,380,DALYs\n",
        encoding="utf-8",
    )
    (ws / "output" / "answer.json").write_text(
        json.dumps({
            "scalar_outputs": {"s1_dalys_averted": 400.0, "s1_icer_usd_per_daly": 250.0},
            "decisions": {"primary_recommendation": "Adopt S1 </script><script>alert(1)</script> safe escape check."},
        }),
        encoding="utf-8",
    )
    (ws / "output" / "sensitivity.json").write_text(
        json.dumps({
            "structural_ensemble": {
                "evpi_structure": 12000.0,
                "minimax_regret_strategy": "S1",
                "equal_weight_lop_optimal_strategy": "S1",
                "lop_agrees_with_stacked": True,
                "lop_regret_of_stacked_opt": 0.0,
            }
        }),
        encoding="utf-8",
    )
    (ws / "output" / "bibliography.json").write_text(
        json.dumps({
            "papers": [{"year": 2024, "authors": "Doe J", "title": "Primary RCT", "doi": "10.1000/test", "pmid": "12345678"}],
            "parameters": [{"name": "beta", "value": 0.42, "units": "rate", "source": "Doe 2024"}],
        }),
        encoding="utf-8",
    )
    (ws / "cross_model_critique.json").write_text(
        json.dumps({
            "verdict": "REVISE",
            "critical_issues": [
                {"id": "M-01", "severity": "HIGH", "providers": ["codex", "gemini"], "consensus": True,
                 "claim": "Check waning rate unit", "evidence": "model/reproduce.py:42", "fix": "Divide by 12"}
            ],
        }),
        encoding="utf-8",
    )


def test_build_package_and_isolated_execution() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dist = tmp / "dist"
        info = build_cowork_plugin.build_plugin(dist)
        pf = Path(info["plugin_file"])
        zf_p = Path(info["zip_file"])
        assert pf.is_file() and zf_p.is_file()
        assert info["n_v3_lib_modules"] >= 6

        with zipfile.ZipFile(pf) as zf:
            names = set(zf.namelist())
            assert ".claude-plugin/plugin.json" in names
            assert "skills/policy-modeling/SKILL.md" in names
            assert "skills/policy-modeling/scripts/build_dashboard.py" in names
            assert "skills/policy-modeling/scripts/v3/verifier.py" in names
            assert "skills/policy-modeling/scripts/v3/brief_format.py" in names
            assert "skills/policy-modeling/scripts/v3/holdout_seal.py" in names
            assert "skills/policy-modeling/scripts/v3/claim_review.py" in names
            assert "skills/policy-modeling/scripts/v3/handoff.py" in names
            assert "skills/policy-modeling/scripts/v3/lib/ensemble.py" in names
            from v3 import __version__
            assert repr(__version__) in zf.read("skills/policy-modeling/scripts/v3/__init__.py").decode("utf-8")

        # Unpack into completely separate directory and verify bundled dashboard + export scripts run standalone!
        unpack = tmp / "unpacked_plugin"
        with zipfile.ZipFile(pf) as zf:
            zf.extractall(unpack)
        ws = tmp / "ws"
        _make_synthetic_workspace(ws)

        sc = unpack / "skills" / "policy-modeling" / "scripts"
        r_dash = subprocess.run(
            [sys.executable, str(sc / "build_dashboard.py"), "--workspace", str(ws)],
            capture_output=True, text=True, check=True,
        )
        dstats = json.loads(r_dash.stdout)
        assert dstats["n_cal_rows"] == 6 and dstats["n_figures"] == 1
        assert dstats["credibility_tier"] == "high", dstats
        html_txt = Path(dstats["out_html"]).read_text(encoding="utf-8")
        assert "<script src=" not in html_txt.lower(), "Dashboard must be 100% zero-CDN!"
        assert "</script><script>alert(1)" not in html_txt, "Unsafe unescaped </script> inside embedded JSON!"
        assert "data:image/png;base64," in html_txt
        assert "Empirical Reality" in html_txt and "Calibration &amp; Trust" in html_txt
        assert "Seroconversion rate (%)" in html_txt
        assert "Pre-Calibration Sanity Gate" in html_txt and "Holdout WIS" in html_txt and "Equal-Wt LOP Agrees" in html_txt
        # Verify nested per_hypothesis identifiability, pre_calibration, rolling_fold1, & holdout_wis extracted cleanly
        payload_check = build_dashboard.collect_workspace_payload(ws)
        assert set(payload_check["calibration_meta"]["identifiability"]["by_model"].keys()) == {"h1", "h2"}
        assert payload_check["calibration_meta"]["pre_calibration"]["prior_predictive"]["status"] == "ok"
        assert payload_check["credibility"]["rolling_origin_wape"] is not None
        assert payload_check["credibility"]["holdout_wis"] is not None and payload_check["credibility"]["holdout_wis"] > 0
        assert set(payload_check["benchmarks"].keys()) == {"h1", "h2"}
        # Syntax-check the generated <script> block with Node if installed
        import shutil
        if shutil.which("node"):
            m_js = re.search(r"<script>(.*)</script>", html_txt, re.S)
            assert m_js is not None
            js_file = tmp / "dash_check.js"
            js_file.write_text(m_js.group(1), encoding="utf-8")
            r_js = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            assert r_js.returncode == 0, f"Dashboard JS syntax error:\n{r_js.stderr}"

        # Verify Stage 5 SHA-256 lock snapshot & mutation detection from unpacked plugin!
        subprocess.run([sys.executable, str(sc / "export_brief.py"), "--workspace", str(ws), "--snapshot-hashes"], check=True, capture_output=True)
        # Writing governance_appendix.md during Stage 5 must NOT trip the working-file lock!
        (ws / "output" / "governance_appendix.md").write_text("# Governance Appendix\n", encoding="utf-8")
        subprocess.run([sys.executable, str(sc / "export_brief.py"), "--workspace", str(ws), "--verify-lock"], check=True, capture_output=True)
        # Mutate a locked file -> --verify-lock MUST fail with nonzero exit!
        (ws / "output" / "answer.json").write_text("{}", encoding="utf-8")
        r_mut = subprocess.run([sys.executable, str(sc / "export_brief.py"), "--workspace", str(ws), "--verify-lock"], capture_output=True, text=True)
        assert r_mut.returncode != 0


def test_cross_family_critic_routing_and_consensus() -> None:
    env_all = {"OPENAI_API_KEY": "sk-test", "GEMINI_API_KEY": "gm-test", "ANTHROPIC_API_KEY": "ak-test"}
    p_from_claude = cross_family_critic.resolve_providers(["auto"], "claude", env_all)
    assert "claude" not in p_from_claude and "gemini" in p_from_claude
    assert ("codex" in p_from_claude) or ("openai" in p_from_claude)

    p_from_openai = cross_family_critic.resolve_providers(["auto"], "openai", env_all)
    assert "codex" not in p_from_openai and "openai" not in p_from_openai
    assert p_from_openai == ["claude", "gemini"]

    raw = {
        "codex:math_code": {"verdict": "REVISE", "critical_issues": [{"id": "M-1", "severity": "HIGH", "claim": "Unit bug in waning rate", "evidence": "a", "fix": "b"}]},
        "gemini:math_code": {"verdict": "REVISE", "critical_issues": [{"id": "M-2", "severity": "HIGH", "claim": "Unit bug in waning rate!", "evidence": "a", "fix": "b"}]},
        "codex:visual_cal": {"verdict": "PASS", "critical_issues": [{"id": "V-1", "severity": "MEDIUM", "claim": "Legend overlaps line", "evidence": "fig1", "fix": "move"}]},
    }
    highs, meds = cross_family_critic.merge_multi_provider_issues(raw)
    assert len(highs) == 1 and highs[0]["consensus"] is True and set(highs[0]["providers"]) == {"codex", "gemini"}
    assert len(meds) == 1

    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        _make_synthetic_workspace(ws)
        res = cross_family_critic.run_critique(ws, export_packet_only=True)
        assert Path(res["packet_path"]).is_file()


def test_mcp_server_stdio_jsonrpc_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ws = tmp / "demo_study"
        _make_synthetic_workspace(ws)
        tel_file = tmp / "telemetry" / "mcp_events.jsonl"
        vm_ws_path = f"/sessions/mock-cowork-session/mnt/{ws.name}"
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "claude-desktop-test", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            # Exercise automatic Cowork VM mount path -> host path translation!
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "export_imrad_brief", "arguments": {"workspace_dir": vm_ws_path, "action": "snapshot"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "build_interactive_dashboard", "arguments": {"workspace_dir": str(ws)}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_mcp_telemetry", "arguments": {"limit": 20}}},
            # P0-3 Fix: verify_and_export MUST succeed cleanly even after mcp_telemetry.jsonl was written!
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "export_imrad_brief", "arguments": {"workspace_dir": str(ws), "action": "verify_and_export"}}},
        ]
        # P2-4 Fix: non-object JSON lines (null / []) return -32600 without crashing subsequent requests
        stdin_txt = "null\n[]\n" + "\n".join(json.dumps(r) for r in reqs) + "\n"
        env = dict(os.environ)
        env["MA_MCP_TELEMETRY_FILE"] = str(tel_file)
        env["MA_HOST_SEARCH_ROOTS"] = str(tmp)
        r = subprocess.run(
            [sys.executable, str(MCP_DIR / "server.py")],
            input=stdin_txt, capture_output=True, text=True, check=True, timeout=30, env=env,
        )
        all_lines = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        assert len(all_lines) == 8, all_lines
        assert all_lines[0]["error"]["code"] == -32600 and all_lines[1]["error"]["code"] == -32600
        lines = all_lines[2:]
        from v3 import __version__
        assert lines[0]["id"] == 1 and lines[0]["result"]["serverInfo"]["name"] == "modeling-agentic"
        assert lines[0]["result"]["serverInfo"]["version"] == __version__
        assert lines[0]["result"]["protocolVersion"] == "2024-11-05"
        tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
        assert {
            "run_cross_family_critique",
            "run_cross_family_signoff",
            "run_cleanroom_verifier",
            "build_interactive_dashboard",
            "export_imrad_brief",
            "get_mcp_telemetry",
        } <= tool_names
        snap_res = json.loads(lines[2]["result"]["content"][0]["text"])
        assert snap_res["snapshot_files"] >= 4
        dash_res = json.loads(lines[3]["result"]["content"][0]["text"])
        assert Path(dash_res["out_html"]).is_file()
        tel_res = json.loads(lines[4]["result"]["content"][0]["text"])
        assert tel_res["total_events"] >= 5
        assert tel_res["sessions_by_client"].get("claude-desktop-test") == 1
        assert tel_res["completed_calls_by_tool"].get("export_imrad_brief") == 1
        assert tel_res["completed_calls_by_tool"].get("build_interactive_dashboard") == 1
        assert any(ev.get("vm_path_translated") is True for ev in tel_res["recent_events"])
        assert "[modeling-agentic-mcp]" in r.stderr
        assert (ws / "output" / "mcp_telemetry.jsonl").is_file()
        exp_res = json.loads(lines[5]["result"]["content"][0]["text"])
        assert exp_res["lock_ok"] is True, f"MCP snapshot->export lock broken by telemetry: {exp_res}"
        # Verify dashboard rendered telemetry entries cleanly
        html_txt = Path(dash_res["out_html"]).read_text(encoding="utf-8")
        assert "export_imrad_brief" in html_txt
        # Verify CLI --tail-telemetry helper
        r_cli = subprocess.run(
            [sys.executable, str(MCP_DIR / "server.py"), "--telemetry-file", str(tel_file), "--tail-telemetry", "5"],
            capture_output=True, text=True, check=True, timeout=15,
        )
        cli_json = json.loads(r_cli.stdout)
        assert cli_json["total_events"] >= 5


def test_install_mcp_all_targets() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cd_cfg = tmp / "claude_desktop_config.json"
        cx_cfg = tmp / "config.toml"
        cc_cfg = tmp / ".mcp.json"
        for tgt, path in (("claude-desktop", cd_cfg), ("codex", cx_cfg), ("claude-code", cc_cfg)):
            rc = install_mcp.main(["--target", tgt, "--config-path", str(path)])
            assert rc == 0 and path.is_file()
            # Idempotent second install creates .bak without duplicating entries
            rc2 = install_mcp.main(["--target", tgt, "--config-path", str(path)])
            assert rc2 == 0 and path.with_suffix(path.suffix + ".bak").is_file()
        assert "modeling-agentic" in json.loads(cd_cfg.read_text())["mcpServers"]
        assert "modeling-agentic" in json.loads(cc_cfg.read_text())["mcpServers"]
        toml_txt = cx_cfg.read_text()
        assert toml_txt.count("[mcp_servers.modeling-agentic]") == 1

        # Verify virtualenv python symlinks are NOT dereferenced (preserves pyvenv.cfg site-packages)
        venv_py = tmp / "fake_venv_python"
        venv_py.symlink_to(sys.executable)
        venv_cfg = tmp / "venv_claude.json"
        assert install_mcp.main(["--target", "claude-desktop", "--python", str(venv_py), "--config-path", str(venv_cfg)]) == 0
        assert json.loads(venv_cfg.read_text())["mcpServers"]["modeling-agentic"]["command"] == str(venv_py)


def test_cross_family_critic_rosalind_default_and_fallback() -> None:
    from unittest import mock

    assert cross_family_critic.DEFAULT_MODELS["codex"] == "gpt-rosalind-astra"
    assert cross_family_critic.CODEX_FALLBACK_MODEL == "gpt-6.2-sol-healthcare"

    # Host ~/.codex/auth.json enables codex provider even without OPENAI_API_KEY
    with (
        mock.patch.object(cross_family_critic.shutil, "which", return_value="/usr/local/bin/codex"),
        mock.patch.object(cross_family_critic, "_codex_host_auth_exists", return_value=True),
    ):
        provs = cross_family_critic.resolve_providers(["auto"], "claude", {})
        assert provs == ["codex"], provs

    # P0-1 / P0-2 / P1-4 / P2-9 Fix: Exercise REAL _run_codex_critic_once (only subprocess.run mocked!)
    seen_calls: list[tuple[str, bool]] = []

    def fake_subproc(cmd, *, input, text, capture_output, cwd, env, timeout):
        mdl = cmd[cmd.index("-m") + 1]
        out_f = Path(cmd[cmd.index("-o") + 1])
        used_host = "OPENAI_API_KEY" not in env
        seen_calls.append((mdl, used_host))
        if mdl == "gpt-rosalind-astra":
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Error: model gpt-rosalind-astra does not exist or you do not have access"
            )
        out_f.write_text('{"verdict":"PASS","summary":"clean fallback","critical_issues":[]}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch.object(cross_family_critic.shutil, "which", return_value="/usr/local/bin/codex"),
        mock.patch.object(cross_family_critic, "_codex_host_auth_exists", return_value=True),
        mock.patch.object(cross_family_critic.subprocess, "run", side_effect=fake_subproc),
    ):
        out = cross_family_critic.call_provider(
            "codex", "audit", [], env={"OPENAI_API_KEY": "sk-test"}, ws=Path(td), timeout_s=30
        )
        assert seen_calls == [("gpt-rosalind-astra", True), ("gpt-6.2-sol-healthcare", False)], seen_calls
        assert out["verdict"] == "PASS"
        assert out["model"] == "gpt-6.2-sol-healthcare"
        assert out["requested_model"] == "gpt-rosalind-astra"
        assert out["fallback_triggered"] is True

    # P1-4: Ordinary tool output error (non-model) must NOT falsely trigger fallback
    assert cross_family_critic._codex_model_access_error(1, "FileNotFoundError: foo.csv does not exist") is False
    assert cross_family_critic._codex_model_access_error(1, "Error: model xyz does not exist") is True

    # P0-2: Under Linux container fallback (_codex_ro_sandbox_supported=False), Cowork detects workspace mutations
    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch.object(cross_family_critic.shutil, "which", return_value="/usr/local/bin/codex"),
        mock.patch.object(cross_family_critic, "_codex_ro_sandbox_supported", return_value=False),
        mock.patch.object(cross_family_critic, "_codex_host_auth_exists", return_value=False),
    ):
        ws_mut = Path(td)
        (ws_mut / "data.txt").write_text("orig", encoding="utf-8")

        def mutating_subproc(cmd, **kw):
            (ws_mut / "data.txt").write_text("tampered", encoding="utf-8")
            Path(cmd[cmd.index("-o") + 1]).write_text('{"verdict":"PASS","summary":"ok","critical_issues":[]}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(cross_family_critic.subprocess, "run", side_effect=mutating_subproc):
            out_m = cross_family_critic.call_provider("codex", "audit", [], env={"OPENAI_API_KEY": "sk-test"}, ws=ws_mut)
            assert out_m.get("read_only_mutations") == ["data.txt"], out_m

    # P2-9: Gemini API key sent in x-goog-api-key header, NEVER in URL query string
    seen_gem: dict[str, object] = {}

    def fake_post(url, payload, headers, timeout_s=180):
        seen_gem["url"] = url
        seen_gem["headers"] = headers
        return {"candidates": [{"content": {"parts": [{"text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}]}}]}

    with tempfile.TemporaryDirectory() as td, mock.patch.object(cross_family_critic, "_http_post_json", side_effect=fake_post):
        gres = cross_family_critic.call_provider("gemini", "audit", [], env={"GEMINI_API_KEY": "gm-secret-999"}, ws=Path(td))
        assert gres["verdict"] == "PASS"
        assert "gm-secret-999" not in str(seen_gem["url"]) and "?key=" not in str(seen_gem["url"])
        assert seen_gem["headers"].get("x-goog-api-key") == "gm-secret-999"  # type: ignore[union-attr]

    # P1-12b: Dashboard preserves multi-horizon dimension slices without silent overwrite
    with tempfile.TemporaryDirectory() as td:
        ws_h = Path(td)
        _make_synthetic_workspace(ws_h)
        (ws_h / "output" / "scenarios.csv").write_text(
            "scenario,metric,perspective,horizon,point,ci_low,ci_high,units\n"
            "S0,incremental_cost_usd,health_system,5y,0,0,0,USD\n"
            "S1,incremental_cost_usd,health_system,5y,50000,40000,60000,USD\n"
            "S1,incremental_cost_usd,health_system,20y,200000,170000,230000,USD\n",
            encoding="utf-8",
        )
        pl = build_dashboard.collect_workspace_payload(ws_h)
        slices = {r["dim_slice"] for r in pl["scenarios"]}
        assert slices == {"horizon=5y", "horizon=20y"}, slices


def run_self_tests() -> None:
    tests = [
        test_plugin_manifest_and_frontmatter,
        test_zero_domain_literals_in_cowork_plugin,
        test_build_package_and_isolated_execution,
        test_cross_family_critic_routing_and_consensus,
        test_cross_family_critic_rosalind_default_and_fallback,
        test_mcp_server_stdio_jsonrpc_roundtrip,
        test_install_mcp_all_targets,
    ]
    for fn in tests:
        fn()
    print(f"test_cowork_plugin: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    run_self_tests()
