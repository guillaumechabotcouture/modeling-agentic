#!/usr/bin/env python3
"""Self-tests for v3 orchestrator, adapters, Stage 2a.5 gate, Stage 5 SHA-256 lock, and zero-domain-literal guard."""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.adapters.claude_cli import run_claude
from v3.orchestrator import (
    V3Config,
    V3Orchestrator,
    compute_exact_total_cost,
    merge_specialist_issues,
    score_consortium_prototypes,
)


def test_full_pipeline_stage2a5_cap_and_cost_accounting() -> None:
    """Verify full 5-stage + Stage 2a.5 sequence, 3-way priority cap (<=4 HIGH + <=2 MED),
    Stage 4b post-sync verify re-gate, and non-double-counted cumulative Claude cost."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        logs = Path(td) / "logs"
        seen_stages: list[str] = []
        verify_calls: list[str] = []

        def mock_builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int) -> dict[str, Any]:
            seen_stages.append(tag)
            (app / "output").mkdir(parents=True, exist_ok=True)
            (app / "model").mkdir(parents=True, exist_ok=True)
            if tag == "stage2b_policy_report":
                (app / "output" / "report.md").write_text("Verified working report v1", encoding="utf-8")
                (app / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
            elif tag == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# IMRaD Brief\n" + ("Clean prose. " * 400), encoding="utf-8")
            # Simulate cumulative Claude --continue cost increasing monotonically across builder turns
            return {"rc": 0, "timed_out": False, "seconds": 1.0, "turns": 3, "cost_usd": 2.0 * len(seen_stages), "final_text": "ok"}

        def mock_critic(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float) -> dict[str, Any]:
            seen_stages.append(tag)
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.5, "cost_usd": 0.25,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "summary": "Missing feedback mechanism",
                        "critical_issues": [{"id": "MECH-01", "severity": "HIGH", "claim": "Add dynamic feedback", "evidence": "m.py:10", "fix": "add feedback"}],
                    }),
                }
            if tag == "stage4a_critic_math":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.5, "cost_usd": 0.30,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "math bugs",
                        "critical_issues": [
                            {"id": "M-1", "severity": "HIGH", "claim": "Bug 1", "evidence": "x", "fix": "y"},
                            {"id": "M-2", "severity": "HIGH", "claim": "Bug 2", "evidence": "x", "fix": "y"},
                            {"id": "M-3", "severity": "HIGH", "claim": "Bug 3 overflow", "evidence": "x", "fix": "y"},
                        ],
                    }),
                }
            if tag == "stage4a_critic_visual_cal":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.5, "cost_usd": 0.35,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "chart bugs",
                        "critical_issues": [
                            {"id": "V-1", "severity": "HIGH", "claim": "Visual high 1", "evidence": "fig1", "fix": "fix"},
                            {"id": "V-2", "severity": "MEDIUM", "claim": "Clipped label 1", "evidence": "fig2", "fix": "pad"},
                            {"id": "V-3", "severity": "MEDIUM", "claim": "Legend overlap 2", "evidence": "fig3", "fix": "move"},
                            {"id": "V-4", "severity": "MEDIUM", "claim": "Extra medium 3", "evidence": "fig4", "fix": "cap"},
                        ],
                    }),
                }
            if tag == "stage4a_critic_policy_prose":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.5, "cost_usd": 0.30,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "policy bugs",
                        "critical_issues": [
                            {"id": "P-1", "severity": "HIGH", "claim": "Budget cap bug", "evidence": "s", "fix": "f"},
                            {"id": "P-2", "severity": "HIGH", "claim": "Fifth high capped out", "evidence": "s", "fix": "f"},
                        ],
                    }),
                }
            if tag == "stage4b_critic_signoff":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.3, "cost_usd": 0.15,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "minor prose sync",
                        "critical_issues": [{"id": "SO-1", "severity": "HIGH", "claim": "Update table number", "evidence": "r", "fix": "sync"}],
                    }),
                }
            return {"rc": 0, "timed_out": False, "seconds": 0.2, "cost_usd": 0.10, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            verify_calls.append(stage)
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {"mock": True}}

        cfg = V3Config(app_dir=app, log_dir=logs, builder="claude", critic="codex")
        meta = V3Orchestrator(cfg, builder_runner=mock_builder, critic_runner=mock_critic, verify_runner=mock_verify).run("Test commission")

        # Verify Stage 2a.5 fired BEFORE Stage 2b
        assert "stage2a5_mech_benchmark_critic" in seen_stages
        assert "stage2a5_pre_policy_repair" in seen_stages
        assert seen_stages.index("stage2a5_pre_policy_repair") < seen_stages.index("stage2b_policy_report")

        # Verify Stage 4a priority cap: <= 4 HIGH and <= 2 MEDIUM
        assert meta["critic_n_high"] == 4
        assert meta["critic_n_med_chart"] == 2

        # Verify Stage 4b sync fix triggered post-sync verify re-gate
        assert "stage4b_sync_fix" in seen_stages
        assert verify_calls.count("full") >= 3

        # Verify Stage 5 telemetry logged accurately (P2 Fix #7!)
        assert meta["stage5_pub_brief_ok"] is True
        assert meta["stage5_pub_brief_bytes"] > 4000
        assert meta["stage5_mutated_files"] == []

        # Verify non-double-counted cost accounting (max(builder) + sum(critic))
        b_cost, c_cost, t_cost = compute_exact_total_cost(meta["stages"], "claude")
        assert abs(meta["builder_cost_usd"] - b_cost) < 1e-6
        assert abs(meta["critic_cost_usd"] - c_cost) < 1e-6
        assert abs(c_cost - (0.10 + 0.25 + 0.30 + 0.35 + 0.30 + 0.15)) < 1e-4
        assert abs(meta["total_cost_usd"] - t_cost) < 1e-6


def test_stage5_sha256_lock_restores_mutated_working_files() -> None:
    """If Stage 5 illegally edits a locked working file, orchestrator MUST log it, restore snapshot, and reject brief."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        logs = Path(td) / "logs"

        def mock_builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int) -> dict[str, Any]:
            (app / "output").mkdir(parents=True, exist_ok=True)
            (app / "model").mkdir(parents=True, exist_ok=True)
            if tag == "stage2b_policy_report":
                (app / "output" / "report.md").write_text("LOCKED_ORIGINAL_REPORT", encoding="utf-8")
            elif tag == "stage5_publish_imrad":
                # Deliberately tamper with locked working report.md AND write publication_brief.md
                (app / "output" / "report.md").write_text("TAMPERED_REPORT", encoding="utf-8")
                (app / "output" / "publication_brief.md").write_text("# IMRaD\n" + ("Good text. " * 450), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 1.0, "final_text": "ok"}

        def mock_critic(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float) -> dict[str, Any]:
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

        cfg = V3Config(app_dir=app, log_dir=logs)
        meta = V3Orchestrator(cfg, builder_runner=mock_builder, critic_runner=mock_critic, verify_runner=mock_verify).run("Lock test")
        assert "output/report.md" in meta["stage5_mutated_files"]
        assert (app / "output" / "report.md").read_text(encoding="utf-8") == "LOCKED_ORIGINAL_REPORT"
        assert meta["stage5_pub_brief_ok"] is False
        assert meta["stage5_rejected_mutated"] is True
        assert not (app / "output" / "publication_brief.md").exists()


def test_claude_adapter_exponential_backoff_retry() -> None:
    """P2 Fix #6: Verify 3x exponential-backoff auto-retry recovers from two back-to-back zero-turn rc=143 drops."""
    calls: list[int] = []
    sleeps: list[float] = []

    def fake_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
        calls.append(len(calls) + 1)
        if len(calls) <= 2:
            return 143, ["transient SIGTERM\n"], False
        return 0, [json.dumps({"type": "result", "total_cost_usd": 1.25, "num_turns": 4, "result": "done"}) + "\n"], False

    with tempfile.TemporaryDirectory() as td:
        res = run_claude(
            "hello",
            model="claude-fable-5-2",
            cwd=td,
            cfg_dir=Path(td) / "cfg",
            log_path=Path(td) / "s.log",
            resume=True,
            max_transient_retries=3,
            backoff_schedule_s=(5.0, 15.0, 30.0),
            popen_fn=fake_popen,
            sleep_fn=sleeps.append,
        )
    assert res["rc"] == 0 and res["turns"] == 4 and res["cost_usd"] == 1.25
    assert res["n_retries"] == 2
    assert sleeps == [5.0, 15.0]
    assert len(res["retry_events"]) == 2 and res["retry_events"][0]["rc"] == 143


def test_v340_consortium_boxloop_isolation_autopsy_and_multisession_cost() -> None:
    """Verify v3.4.0 Stage 1.5 -> isolated parallel A||B -> zero-leakage bake-off -> multimodal autopsy
    -> fresh-context Box's Loop Model v2 -> exact multi-session cost accounting & Session 2 cap monotonicity."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "app"
        logs = Path(td) / "logs"
        seen_stages: list[str] = []
        seen_resume: dict[str, bool] = {}
        seen_cwds: dict[str, Path] = {}
        seen_autopsy_imgs: list[str] = []
        s2_caps: list[float] = []
        s2_cum = {"usd": 0.0}
        tiny_png = b"\x89PNG\r\n\x1a\n" + b"0" * 64

        def mock_builder(
            *, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int, cwd: Path | None = None
        ) -> dict[str, Any]:
            seen_stages.append(tag)
            seen_resume[tag] = resume
            work = cwd or app
            seen_cwds[tag] = work
            (work / "output").mkdir(parents=True, exist_ok=True)
            (work / "model").mkdir(parents=True, exist_ok=True)
            (work / "data_collected").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                (work / "data_collected" / "raw.csv").write_text("t,y\n1,10\n", encoding="utf-8")
                (work / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
                return {"rc": 0, "timed_out": False, "seconds": 0.2, "turns": 2, "cost_usd": 4.0, "final_text": "s1"}
            if tag == "stage15_physics_memo":
                (work / "model" / "physics_memo.md").write_text("# Physics Memo\nCharter A vs Charter B\n", encoding="utf-8")
                # Cumulative Session 1 Claude cost increases from 4.0 -> 5.5
                return {"rc": 0, "timed_out": False, "seconds": 0.2, "turns": 1, "cost_usd": 5.5, "final_text": "memo"}
            if tag == "stage2a_consortium_A":
                # Isolated workspace A: write pre-holdout rows + a sneaky holdout row that MUST be ignored!
                (work / "model" / "prototype_engine.py").write_text("# Charter A\n", encoding="utf-8")
                (work / "output" / "fit_diagnostic.png").write_bytes(tiny_png)
                (work / "output" / "prototype_diagnostics.json").write_text(
                    json.dumps({"charter": "A", "model_family": "StateSpace", "free_run_train_wape": 0.22}),
                    encoding="utf-8",
                )
                (work / "output" / "prototype_fit.csv").write_text(
                    "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
                    "2015,ALL,cases,train,100,90,70,120\n"
                    "2016,ALL,cases,train,200,180,140,230\n"
                    "2017,ALL,cases,rolling_fold1,150,135,100,180\n"
                    "2022,ALL,cases,holdout,9999,1,0,2\n",
                    encoding="utf-8",
                )
                return {"rc": 0, "timed_out": False, "seconds": 0.3, "turns": 3, "cost_usd": 3.25, "final_text": "A"}
            # Session 2 stages (fresh context starting at stage2a_model_calibrate -> Stage 5)
            s2_caps.append(budget)
            if tag == "stage2a_model_calibrate":
                assert "mechanism_autopsy.md" in prompt
                assert "FRESH-CONTEXT Adversarial Box's Loop" in prompt
                s2_cum["usd"] = 11.0
            elif tag == "stage2b_policy_report":
                (work / "output" / "report.md").write_text("BoxLoop Model v2 report", encoding="utf-8")
                (work / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
                s2_cum["usd"] = 24.0
            elif tag == "stage5_publish_imrad":
                (work / "output" / "publication_brief.md").write_text("# IMRaD\n" + ("Verified prose. " * 450), encoding="utf-8")
                s2_cum["usd"] = 27.5
            else:
                s2_cum["usd"] += 1.0
            return {"rc": 0, "timed_out": False, "seconds": 0.2, "turns": 2, "cost_usd": s2_cum["usd"], "final_text": "ok"}

        def mock_peer(*, tag: str, prompt: str, cwd: Path, budget: float, timeout_s: int) -> dict[str, Any]:
            seen_stages.append(tag)
            seen_cwds[tag] = cwd
            assert (cwd / "data_collected" / "raw.csv").is_file()
            assert (cwd / "model" / "physics_memo_critiqued.md").is_file()
            (cwd / "model" / "prototype_engine.py").write_text("# Charter B\n", encoding="utf-8")
            (cwd / "output" / "fit_diagnostic.png").write_bytes(tiny_png)
            (cwd / "output" / "prototype_diagnostics.json").write_text(
                json.dumps({"charter": "B", "model_family": "Renewal", "free_run_train_wape": 0.31}),
                encoding="utf-8",
            )
            (cwd / "output" / "prototype_fit.csv").write_text(
                "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
                "2015,ALL,cases,train,100,75,50,120\n"
                "2016,ALL,cases,train,200,140,100,210\n",
                encoding="utf-8",
            )
            return {"rc": 0, "timed_out": False, "seconds": 0.4, "cost_usd": 1.75, "final_text": "B"}

        def mock_critic(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float) -> dict[str, Any]:
            seen_stages.append(tag)
            if tag == "stage15_physics_critic":
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.2, "cost_usd": 0.20,
                    "final_text": json.dumps({
                        "verdict": "PASS",
                        "summary": "Equations sound; keep overdispersion distinct from process noise.",
                        "critical_issues": [],
                        "charter_a_directives": ["Check amplitude ratio"],
                        "charter_b_directives": ["Avoid narrow dispersion clipping"],
                    }),
                }
            if tag == "stage2a_mechanism_autopsy":
                seen_autopsy_imgs.extend(images)
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.3, "cost_usd": 0.45,
                    "final_text": "## 1. Visual & Quantitative Comparison (A vs B)\nSynthesize Model v2 equations.",
                }
            return {
                "rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.10,
                "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []}),
            }

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

        cfg = V3Config(app_dir=app, log_dir=logs, mode="deep", builder="claude", critic="codex")
        meta = V3Orchestrator(
            cfg,
            builder_runner=mock_builder,
            critic_runner=mock_critic,
            peer_runner=mock_peer,
            verify_runner=mock_verify,
        ).run("Consortium test commission")

        assert meta["version"] == "3.5.2"
        assert meta["consortium_enabled"] is True
        assert meta["consortium_b_fallback_used"] is False
        assert meta["critic_fallback_model"] == "gpt-6.2-sol-healthcare"
        assert meta["physics_critic_verdict"] == "PASS"
        assert meta["consortium_autopsy_bytes"] > 40

        # Verify stage order & fresh-context Box's Loop reset (resume=False!)
        assert seen_resume["stage1_acquire_eda"] is False
        assert seen_resume["stage15_physics_memo"] is True
        assert seen_resume["stage2a_consortium_A"] is False
        assert seen_resume["stage2a_model_calibrate"] is False  # Fresh context anti-anchoring!
        assert seen_resume["stage2b_policy_report"] is True
        assert seen_stages.index("stage15_physics_critic") < seen_stages.index("stage2a_mechanism_autopsy")
        assert seen_stages.index("stage2a_mechanism_autopsy") < seen_stages.index("stage2a_model_calibrate")

        # Verify Team A and Team B ran in strictly isolated directories outside app_dir
        assert seen_cwds["stage2a_consortium_A"] != seen_cwds["stage2a_consortium_B"]
        assert seen_cwds["stage2a_consortium_A"] != app.resolve()
        assert seen_cwds["stage2a_consortium_B"] != app.resolve()
        # Verify multimodal autopsy received BOTH prototype PNGs
        assert len(seen_autopsy_imgs) == 2

        # Verify zero-leakage bake-off skipped the sneaky holdout row in Team A!
        bake_a = meta["consortium_bakeoff"]["A"]["pre_holdout_metrics"]
        assert bake_a["skipped_holdout_rows"] == 1
        assert bake_a["n_train_rows"] == 2 and bake_a["n_rolling_rows"] == 1
        assert abs(bake_a["train_wape"] - 0.1) < 1e-4
        assert (app / "model" / "mechanism_autopsy.md").is_file()
        assert (logs / "consortium" / "prototype_A_fit_diagnostic.png").is_file()
        assert (logs / "consortium" / "prototype_B_fit_diagnostic.png").is_file()

        # Verify Session 2 caps are monotonically non-decreasing
        assert s2_caps == sorted(s2_caps), s2_caps

        # Verify EXACT multi-session cost accounting:
        # Builder = max(S1: 4.0, 5.5) + Thread A (3.25) + Thread B (1.75) + max(S2: 11.0, 24.0, 27.5) = 38.00
        # Critic  = phys (0.20) + autopsy (0.45) + stage2a.5 (0.10 + 0.10) + stage4a (0.10*3) = 1.15
        assert abs(meta["builder_cost_usd"] - 38.00) < 1e-4, meta["builder_cost_usd"]
        assert abs(meta["critic_cost_usd"] - 1.15) < 1e-4, meta["critic_cost_usd"]
        assert abs(meta["total_cost_usd"] - 39.15) < 1e-4, meta["total_cost_usd"]

        # Verify backward-compatible legacy cost accounting (no session_id keys)
        lb, lc, lt = compute_exact_total_cost(
            [{"stage": "stage1", "cost_usd": 3.0}, {"stage": "stage2a", "cost_usd": 9.0}, {"stage": "stage4a_critic_math", "cost_usd": 0.4}],
            "claude",
        )
        assert (lb, lc, lt) == (9.0, 0.4, 9.4)


def test_v341_codex_fallback_workspace_write_claude_timeout_cost_and_thread_b_fallback() -> None:
    """Verify v3.4.1:
    1. Codex uses `--sandbox workspace-write` on host when read_only=False & falls back
       `gpt-rosalind-astra -> gpt-6.2-sol-healthcare` on model-access error (with process cache).
    2. Host ~/.codex/auth.json copy for gpt-rosalind-astra is 0600, strips OPENAI_API_KEY, and cleans up.
    3. Claude stream parser recovers turns/tokens/estimated cost from `assistant` events on timeout.
    4. Consortium automatically runs isolated fresh-context Charter B fallback if external Team B emits 0 files.
    """
    import os
    from unittest import mock
    from v3.adapters import codex_cli

    codex_cli.reset_unavailable_models()
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "home"
            (fake_home / ".codex").mkdir(parents=True)
            (fake_home / ".codex" / "auth.json").write_text('{"tokens": {"access": "host"}}', encoding="utf-8")

            # 1. Host login + workspace-write + fallback to gpt-6.2-sol-healthcare on model access error
            calls: list[tuple[list[str], dict[str, str], bool]] = []

            def fake_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
                auth_p = Path(env["CODEX_HOME"]) / "auth.json"
                calls.append((list(cmd), dict(env), auth_p.is_file()))
                mdl = cmd[cmd.index("--model") + 1]
                if mdl == "gpt-rosalind-astra":
                    return 1, ['{"error": "The model gpt-rosalind-astra does not exist or you do not have access"}'], False
                return (
                    0,
                    [
                        '{"type":"turn.completed","usage":{"input_tokens":10000,"cached_input_tokens":2000,"output_tokens":500}}',
                        '{"type":"item.completed","item":{"type":"agent_message","text":"fallback ok"}}',
                    ],
                    False,
                )

            with (
                mock.patch.object(codex_cli, "_read_only_sandbox_supported", return_value=True),
                mock.patch.object(codex_cli, "_host_codex_auth_path", return_value=fake_home / ".codex" / "auth.json"),
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-api-key-test"}, clear=False),
            ):
                ch = root / "cx_home"
                res1 = codex_cli.run_codex(
                    "build",
                    cwd=root,
                    codex_home=ch,
                    log_path=root / "cx1.log",
                    read_only=False,
                    popen_fn=fake_popen,
                )
                assert len(calls) == 2
                # First call used gpt-rosalind-astra with workspace-write & host login (OPENAI_API_KEY stripped)
                assert "--sandbox" in calls[0][0] and "workspace-write" in calls[0][0]
                assert "OPENAI_API_KEY" not in calls[0][1]
                assert calls[0][2] is True
                # Second call fell back to gpt-6.2-sol-healthcare with OPENAI_API_KEY restored
                assert calls[1][0][calls[1][0].index("--model") + 1] == "gpt-6.2-sol-healthcare"
                assert calls[1][1].get("OPENAI_API_KEY") == "sk-api-key-test"
                assert res1["model"] == "gpt-6.2-sol-healthcare"
                assert res1["requested_model"] == "gpt-rosalind-astra"
                assert res1["fallback_triggered"] is True
                assert res1["final_text"] == "fallback ok"
                assert not (ch / "auth.json").exists(), "ephemeral auth.json leaked"

                # Cached unavailability skips redundant primary probe on subsequent call
                calls.clear()
                res2 = codex_cli.run_codex(
                    "audit",
                    cwd=root,
                    codex_home=ch,
                    log_path=root / "cx2.log",
                    read_only=True,
                    popen_fn=fake_popen,
                )
                assert len(calls) == 1
                assert res2["model"] == "gpt-6.2-sol-healthcare"
                assert res2["fallback_reason"] == "cached_model_unavailable"

            # 2. Claude timeout fallback parses deduplicated assistant usage & estimates non-zero cost
            timeout_lines = [
                json.dumps({
                    "type": "assistant",
                    "message": {
                        "id": "msg_1",
                        "content": [{"type": "text", "text": "working"}],
                        "usage": {"input_tokens": 5000, "cache_creation_input_tokens": 10000, "cache_read_input_tokens": 100000, "output_tokens": 400},
                    },
                }),
                # Same msg_1 streamed again with larger output_tokens -> must take max, not double-count
                json.dumps({
                    "type": "assistant",
                    "message": {
                        "id": "msg_1",
                        "content": [{"type": "text", "text": "working more"}],
                        "usage": {"input_tokens": 5000, "cache_creation_input_tokens": 10000, "cache_read_input_tokens": 100000, "output_tokens": 1200},
                    },
                }),
                json.dumps({
                    "type": "assistant",
                    "message": {
                        "id": "msg_2",
                        "content": [{"type": "text", "text": "still running"}],
                        "usage": {"input_tokens": 2000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 200000, "output_tokens": 800},
                    },
                }),
            ]
            cl_res = run_claude(
                "proto",
                model="claude-fable-5-2",
                cwd=root,
                cfg_dir=root / "cl_tmo",
                log_path=root / "cl_tmo.log",
                popen_fn=lambda *a, **k: (143, timeout_lines, True),
            )
            assert cl_res["timed_out"] is True
            assert cl_res["turns"] == 2
            assert cl_res["cost_estimated"] is True
            assert cl_res["output_tokens"] == 2000
            assert cl_res["cached_tokens"] == 300000
            assert cl_res["input_tokens"] == 317000
            assert cl_res["cost_usd"] > 0.1

            # 3. Consortium Team B fallback triggers when external Team B emits 0 prototype files
            app = root / "app_fb"
            logs = root / "logs_fb"
            tiny_png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
            seen_tags: list[str] = []
            autopsy_imgs: list[str] = []

            def b_fn(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int, cwd: Path | None = None):
                seen_tags.append(tag)
                w = cwd or app
                (w / "model").mkdir(parents=True, exist_ok=True)
                (w / "output").mkdir(parents=True, exist_ok=True)
                (w / "data_collected").mkdir(parents=True, exist_ok=True)
                if tag == "stage1_acquire_eda":
                    (w / "decision_contract.yaml").write_text("question: Q\n", encoding="utf-8")
                elif tag == "stage15_physics_memo":
                    (w / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
                elif tag in ("stage2a_consortium_A", "stage2a_consortium_B_fallback"):
                    (w / "model" / "prototype_engine.py").write_text(f"# {tag}\n", encoding="utf-8")
                    (w / "output" / "fit_diagnostic.png").write_bytes(tiny_png)
                    (w / "output" / "prototype_fit.csv").write_text(
                        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2015,ALL,y,train,100,95,80,115\n",
                        encoding="utf-8",
                    )
                elif tag == "stage5_publish_imrad":
                    (w / "output" / "publication_brief.md").write_text("# Brief\n" + "ok " * 2000, encoding="utf-8")
                return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 1.0, "final_text": "ok"}

            def peer_declines(*, tag: str, prompt: str, cwd: Path, budget: float, timeout_s: int):
                seen_tags.append(tag)
                return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.05, "final_text": "declined"}

            def crit_fn(*, tag: str, prompt: str, images: list[str], timeout_s: int, budget: float):
                if tag == "stage2a_mechanism_autopsy":
                    autopsy_imgs.extend(images)
                    return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": "## Autopsy\nOK"}
                return {"rc": 0, "timed_out": False, "seconds": 0.1, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

            meta = V3Orchestrator(
                V3Config(app_dir=app, log_dir=logs, mode="deep"),
                builder_runner=b_fn,
                peer_runner=peer_declines,
                critic_runner=crit_fn,
                verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "warnings": [], "metrics": {}},
            ).run("Commission")
            assert "stage2a_consortium_B_fallback" in seen_tags
            assert meta["consortium_b_fallback_used"] is True
            assert len(autopsy_imgs) == 2
            assert meta["consortium_bakeoff"]["B"]["fit_csv_present"] is True

            # 4. v3.4.2 Stage clock awareness (V3_STAGE_DEADLINE_EPOCH + prompt header) & continuation handoff
            seen_envs: dict[str, dict[str, str]] = {}
            seen_hdrs: dict[str, str] = {}
            call_n = {"cal_rep": 0}

            def clock_builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: int, cwd: Path | None = None, extra_env: dict[str, str] | None = None):
                seen_envs[tag] = dict(extra_env or {})
                seen_hdrs[tag] = prompt
                w = cwd or (root / "app_clk")
                (w / "output").mkdir(parents=True, exist_ok=True)
                if tag == "stage2a_cal_repair_1":
                    call_n["cal_rep"] += 1
                    return {"rc": 143, "timed_out": True, "seconds": 1.0, "turns": 5, "cost_usd": 2.0, "final_text": ""}
                if tag == "stage5_publish_imrad":
                    (w / "output" / "publication_brief.md").write_text("# Brief\n" + "ok " * 2000, encoding="utf-8")
                return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 1.0, "final_text": "ok"}

            cal_checks = {"n": 0}

            def clock_verify(*, app_dir: Path, stage: str):
                if stage == "cal":
                    cal_checks["n"] += 1
                    return {"stage": "cal", "ok": cal_checks["n"] >= 3, "hard_failures": [] if cal_checks["n"] >= 3 else ["err"], "warnings": [], "metrics": {}}
                return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

            V3Orchestrator(
                V3Config(app_dir=root / "app_clk", log_dir=root / "logs_clk", mode="standard", max_verify_repairs=0),
                builder_runner=clock_builder,
                critic_runner=crit_fn,
                verify_runner=clock_verify,
            ).run("Clock test")
            assert "V3_STAGE_DEADLINE_EPOCH" in seen_envs["stage1_acquire_eda"]
            assert seen_envs["stage1_acquire_eda"]["V3_STAGE_TAG"] == "stage1_acquire_eda"
            assert "[STAGE CLOCK BUDGET:" in seen_hdrs["stage1_acquire_eda"]
            assert "Cap this repair pass at <= 2 focused edit-then-run cycles" in seen_hdrs["stage2a_cal_repair_1"]
            assert "CONTINUATION HANDOFF" in seen_hdrs["stage2a_cal_repair_2"]
    finally:
        codex_cli.reset_unavailable_models()


def test_zero_domain_literals_across_all_v3() -> None:
    """Guardrail: entire v3/ package must contain zero disease, pathogen, country, or product literals."""
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil|"
        r"typhoid|cholera|rabies|chlamydia|mpox|lassa|pertussis|hpv|kerala|colombia|china|sweden)\b",
        re.I,
    )
    for py in sorted((REPO_ROOT / "v3").rglob("*.py")):
        txt = py.read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {py.relative_to(REPO_ROOT)}"


def run_self_tests() -> None:
    tests = [
        test_full_pipeline_stage2a5_cap_and_cost_accounting,
        test_stage5_sha256_lock_restores_mutated_working_files,
        test_claude_adapter_exponential_backoff_retry,
        test_v340_consortium_boxloop_isolation_autopsy_and_multisession_cost,
        test_v341_codex_fallback_workspace_write_claude_timeout_cost_and_thread_b_fallback,
        test_zero_domain_literals_across_all_v3,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_orchestrator: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
