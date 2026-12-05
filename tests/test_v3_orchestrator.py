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
from v3.orchestrator import V3Config, V3Orchestrator, compute_exact_total_cost, merge_specialist_issues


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


def test_zero_domain_literals_across_all_v3() -> None:
    """Guardrail: entire v3/ package must contain zero disease, pathogen, country, or product literals."""
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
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
