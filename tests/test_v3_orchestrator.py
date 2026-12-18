#!/usr/bin/env python3
"""Self-tests for v3 orchestrator, adapters, Stage 2a.5 gate, Stage 5 SHA-256 lock, and zero-domain-literal guard."""
from __future__ import annotations

import json
import hashlib
import re
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import TestCase
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.adapters.claude_cli import run_claude
from v3 import handoff
from v3.claim_review import assess_claims, high_findings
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
            if tag == "stage1_acquire_eda":
                (app / "decision_contract.yaml").write_text(
                    "primary_claims:\n  mechanism: Mechanism estimate\n  ranking: Reference-price ranking\n",
                    encoding="utf-8",
                )
            elif tag == "stage2b_policy_report":
                assert "Outstanding specialist findings" in prompt
                (app / "output" / "report.md").write_text("Verified working report v1", encoding="utf-8")
                (app / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
            elif tag == "stage5_publish_imrad":
                assert "**Evidence-limited** · Mechanism estimate" in prompt
                assert "**Exploratory** · Reference-price ranking" not in prompt
                assert '"claim_tiers"' in prompt and '"tier_counts"' in prompt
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
            if tag == "stage4b_finding_recheck":
                packet = json.loads(prompt.split("\n\n", 1)[1])
                ids = {item["review_id"] for item in packet["findings"]}
                assert "math:3" in ids
                assessments = [
                    {"review_id": key, "status": "resolved", "evidence": "Recomputed from the final model.",
                     "artifact": "model/reproduce.py"}
                    for key in sorted(ids - {"pre_policy_mechanistic:1"})
                ]
                assessments.append({
                    "review_id": "pre_policy_mechanistic:1", "status": "evidence_limited",
                    "affected_claims": ["mechanism"], "evidence": "The observed endpoint does not distinguish the alternatives.",
                })
                return {
                    "rc": 0, "timed_out": False, "seconds": 0.2, "cost_usd": 0.20,
                    "final_text": json.dumps({"verdict": "REVISE", "assessments": assessments, "critical_issues": []}),
                }
            return {"rc": 0, "timed_out": False, "seconds": 0.2, "cost_usd": 0.10, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        def mock_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
            verify_calls.append(stage)
            return {"stage": stage, "ok": True, "hard_failures": [], "warnings": [], "metrics": {"mock": True}}

        cfg = V3Config(app_dir=app, log_dir=logs, builder="claude", critic="codex")
        meta = V3Orchestrator(cfg, builder_runner=mock_builder, critic_runner=mock_critic, verify_runner=mock_verify).run("Test commission")

        # Verify Stage 1.25 fired BEFORE Stage 2a, and Stage 2a.5 fired BEFORE Stage 2b
        assert "stage125_data_sufficiency_critic" in seen_stages
        assert seen_stages.index("stage125_data_sufficiency_critic") < seen_stages.index("stage2a_model_calibrate")
        assert "stage2a5_mech_benchmark_critic" in seen_stages
        assert "stage2a5_pre_policy_repair" in seen_stages
        assert seen_stages.index("stage2a5_pre_policy_repair") < seen_stages.index("stage2a5_finding_recheck")
        assert seen_stages.index("stage2a5_finding_recheck") < seen_stages.index("stage2b_policy_report")

        # Verify v4.8.0 (A4): Stage 4a preserves ALL 6 unique HIGH specialist findings (no artificial 4-HIGH truncation)
        assert meta["critic_n_high"] == 6
        assert meta["critic_n_med_chart"] == 3

        # Verify Stage 4b sync fix triggered post-sync verify re-gate
        assert "stage4b_sync_fix" in seen_stages
        assert seen_stages.index("stage4b_sync_fix") < seen_stages.index("stage4b_finding_recheck")
        assert verify_calls.count("full") >= 3

        # Verify Stage 5 telemetry logged accurately (P2 Fix #7!)
        assert meta["stage5_pub_brief_ok"] is True
        assert meta["stage5_pub_brief_bytes"] > 4000
        assert meta["stage5_mutated_files"] == []
        assert meta["publication_status"] == "published_with_caveats"
        assert meta["claim_review"]["claims"]["mechanism"]["status"] == "evidence_limited"
        assert meta["claim_review"]["claims"]["ranking"]["status"] == "no_open_findings"
        brief_txt = (app / "output" / "publication_brief.md").read_text(encoding="utf-8")
        assert brief_txt.startswith("# IMRaD Brief\n"), brief_txt[:120]
        assert "Outstanding specialist findings" not in brief_txt
        gov_p = app / "output" / "governance_appendix.md"
        assert gov_p.is_file()
        gov_txt = gov_p.read_text(encoding="utf-8")
        assert "Outstanding specialist findings" in gov_txt and "**Evidence-limited** · Mechanism estimate" in gov_txt

        # Verify non-double-counted cost accounting (max(builder) + sum(critic))
        b_cost, c_cost, t_cost = compute_exact_total_cost(meta["stages"], "claude")
        assert abs(meta["builder_cost_usd"] - b_cost) < 1e-6
        assert abs(meta["critic_cost_usd"] - c_cost) < 1e-6
        assert abs(c_cost - (0.10 + 0.10 + 0.25 + 0.10 + 0.30 + 0.35 + 0.30 + 0.15 + 0.20 + 0.10)) < 1e-4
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


def test_missing_or_duplicate_assessments_preserve_open_findings() -> None:
    claims = {"rank": "Strategy ranking", "threshold": "Threshold for the eligible strategy"}
    findings = high_findings("signoff", {"verdict": "REVISE", "critical_issues": [
        {"claim": "The threshold prices an ineligible arm", "affected_claims": ["threshold"]},
        {"claim": "The ranking missed a comparator", "affected_claims": ["rank"]},
    ]})
    review = assess_claims(claims, findings, {
        "verdict": "PASS",
        "assessments": [
            {"review_id": "signoff:1", "status": "resolved", "evidence": "Updated eligible-arm price sweep"},
            {"review_id": "signoff:1", "status": "resolved", "evidence": "Second answer for the same finding"},
        ],
    })
    assert review["has_unresolved_findings"]
    assert review["claims"]["rank"]["status"] == "exploratory"
    assert review["claims"]["threshold"]["status"] == "exploratory"
    check = {"verdict": "PASS", "assessments": [
        {"review_id": "signoff:1", "status": "resolved", "evidence": "Verifier passed"},
        {"review_id": "signoff:2", "status": "resolved", "evidence": "Comparator present in output rows",
         "artifact": "output/scenarios.csv"},
    ]}
    review = assess_claims(claims, findings, check, artifact_hashes={"output/scenarios.csv": "hash"})
    assert review["claims"]["rank"]["status"] == "no_open_findings"
    assert review["claims"]["threshold"]["status"] == "exploratory"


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
                # Fresh post-seal session (does not resume pre-seal Stage 1 context!)
                return {"rc": 0, "timed_out": False, "seconds": 0.2, "turns": 1, "cost_usd": 1.5, "final_text": "memo"}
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
                # Fresh Stage 5 session (v4.6.0): incremental cost $3.50 summed cleanly with $24.00 Stage 2b session!
                return {"rc": 0, "timed_out": False, "seconds": 0.2, "turns": 2, "cost_usd": 3.5, "final_text": "ok"}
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

        from v3 import __version__
        assert meta["version"] == __version__
        assert meta["consortium_enabled"] is True
        assert meta["consortium_b_fallback_used"] is False
        assert meta["critic_fallback_model"] == "gpt-6.2-sol-healthcare"
        assert meta["physics_critic_verdict"] == "PASS"
        assert meta["consortium_autopsy_bytes"] > 40

        # Verify stage order & fresh-context post-seal + Box's Loop resets (resume=False!)
        assert seen_resume["stage1_acquire_eda"] is False
        assert seen_resume["stage15_physics_memo"] is False  # Fresh post-seal session (zero pre-seal holdout memory)!
        assert seen_resume["stage2a_consortium_A"] is False
        assert seen_resume["stage2a_model_calibrate"] is False  # Fresh context anti-anchoring!
        assert seen_resume["stage2b_policy_report"] is True
        assert seen_resume["stage5_publish_imrad"] is False  # Fresh compact Stage 5 publish session (v4.6.0)!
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
        # Builder = S1 (4.0) + S1.5 sealed (1.5) + Thread A (3.25) + Thread B (1.75) + max(S2: 11.0, 24.0, 27.5) = 38.00
        # Critic  = stage125 (0.10) + phys (0.20) + autopsy (0.45) + stage2a.5 (0.10 + 0.10) + stage4a (0.10*3) + cold_reader (0.10) = 1.35
        assert abs(meta["builder_cost_usd"] - 38.00) < 1e-4, meta["builder_cost_usd"]
        assert abs(meta["critic_cost_usd"] - 1.35) < 1e-4, meta["critic_cost_usd"]
        assert abs(meta["total_cost_usd"] - 39.35) < 1e-4, meta["total_cost_usd"]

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
                mock.patch.object(codex_cli.shutil, "which", return_value="/usr/bin/codex-linux-sandbox"),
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
            assert "V3_STAGE_DEADLINE_EPOCH" not in seen_envs["stage1_acquire_eda"]
            assert seen_envs["stage1_acquire_eda"]["V3_STAGE_TAG"] == "stage1_acquire_eda"
            assert "[STAGE CLOCK BUDGET:" not in seen_hdrs["stage1_acquire_eda"]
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


def test_prepared_checkpoint_resume_preserves_holdout_and_reuses_policy() -> None:
    """Interrupt both boundaries, compare to a fresh run, and reject stale restores."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        def run_case(folder: Path, *, interrupt: bool) -> dict[str, Any]:
            app = folder / "app"
            data = app / "data_collected"
            data.mkdir(parents=True)
            raw = b"period,cases\n2020,40\n2021,60\n"
            (data / "series.csv").write_bytes(raw)
            (data / "manifest.json").write_text(json.dumps([{
                "filename": "series.csv", "source_url": "https://example.org/table",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }]))
            (app / "decision_contract.yaml").write_text("""
primary_claims:
  ranking: Reference-price ranking
claim_evidence:
  ranking:
    source: series.csv, cases column
    population: registered residents
    denominator: resident person-years
    estimand: incidence difference at reference price
    validation: hold out the final period
holdout_seal:
  mode: tabular_filter
  rules:
    - {glob: series.csv, column: period, op: '>=', value: 2021}
""")
            checkpoint = None
            fail_at = "stage2a_visual_cal_critic" if interrupt else None
            phases = []

            def builder(*, tag: str, prompt: str, resume: bool, **_: Any) -> dict[str, Any]:
                phases.append(tag)
                assert tag != "stage1_acquire_eda"
                if tag == "stage2a_model_calibrate":
                    assert b"2021,60" not in (data / "series.csv").read_bytes()
                    (app / "model" / "fit.py").write_text("parameter = 42\n")
                if tag == "stage2b_policy_report":
                    assert (data / "series.csv").read_bytes() == raw
                    assert (app / "model" / "fit.py").read_text() == "parameter = 42\n"
                    if checkpoint:
                        assert not resume and "Checkpoint commission" in prompt
                    if fail_at == tag:
                        (app / "output" / "partial.csv").write_text("unfinished\n")
                        raise RuntimeError("injected interruption")
                    assert not (app / "output" / "partial.csv").exists()
                    (app / "output" / "answer.json").write_text('{"ranking": "A"}')
                return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

            def critic(*, tag: str, **_: Any) -> dict[str, Any]:
                if fail_at == tag:
                    raise RuntimeError("injected interruption")
                return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS"}'}

            def run(commission: str = "Checkpoint commission") -> dict[str, Any]:
                cfg = V3Config(app_dir=app, log_dir=folder / "logs", state_dir=folder / "state",
                               prepared_intake=True, resume_from=checkpoint, compute_mode="local", builder="codex")
                return V3Orchestrator(
                    cfg, builder_runner=builder, critic_runner=critic,
                    verify_runner=lambda **_: {"ok": True},
                ).run(commission)

            if interrupt:
                with TestCase().assertRaisesRegex(RuntimeError, "injected interruption"):
                    run()
                checkpoint = "calibration_review"
                with TestCase().assertRaisesRegex(ValueError, "instruction_sha256"):
                    run("A different commission")
                fail_at = "stage2b_policy_report"
                with TestCase().assertRaisesRegex(RuntimeError, "injected interruption"):
                    run()
                with TestCase().assertRaisesRegex(ValueError, "after holdout unlock"):
                    run()
                checkpoint = "policy"
                stored_fit = folder / "state/checkpoints/policy/model/fit.py"
                stored_fit.write_text("parameter = -1\n")
                with TestCase().assertRaisesRegex(ValueError, "hashes do not match"):
                    run()
                stored_fit.write_text("parameter = 42\n")
                fail_at = None
            meta = run()
            assert phases.count("stage2a_model_calibrate") == 1
            assert meta["resumed_from"] == ("policy" if interrupt else None)
            assert meta["holdout_looks"] == 1 and meta["verify_ok"]
            audit = json.loads((app / "output" / "holdout_seal_audit.json").read_text())
            assert audit["pre_unlock_seal_status"] == "sealed" and audit["sealed_before_agent_access"]
            return {"claims": meta["claim_review"], "cost": meta["total_cost_usd"],
                    "answer": (app / "output" / "answer.json").read_text()}

        assert run_case(root / "fresh", interrupt=False) == run_case(root / "resume", interrupt=True)


def test_standalone_handoff_grade_retries_without_reexecuting_modeling() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        (app / "output").mkdir(parents=True)
        answer = app / "output" / "answer.json"
        answer.write_text('{"value": 42}')
        handoff.write_handoff(app, verification={"ok": True}, publication="skipped_or_blocked")
        tests = root / "tests"
        tests.mkdir()
        logs = root / "grade"

        def grader(command: list[str], **_: Any) -> None:
            workspace = Path(command[command.index("--workspace-dir") + 1])
            assert (workspace / "output" / "answer.json").read_text() == '{"value": 42}'
            (workspace / "output" / "answer.json").write_text("throwaway")
            verifier_logs = Path(command[command.index("--logs-dir") + 1])
            verifier_logs.mkdir()
            (verifier_logs / "reward.json").write_text('{"reward": 0.75}')

        with patch("v3.handoff.subprocess.run", side_effect=grader):
            with TestCase().assertRaisesRegex(ValueError, "incomplete grade"):
                handoff.grade_submission(app, tests, logs)
        assert not logs.exists()

        def complete_grader(command: list[str], **kw: Any) -> None:
            grader(command, **kw)
            (Path(command[command.index("--logs-dir") + 1]) / "dmb_report.json").write_text("{}")

        with patch("v3.handoff.subprocess.run", side_effect=complete_grader):
            assert json.loads(handoff.grade_submission(app, tests, logs).read_text()) == {"reward": 0.75}
        assert answer.read_text() == '{"value": 42}'
        answer.write_text('{"value": 10}')
        with TestCase().assertRaisesRegex(ValueError, "does not match"):
            handoff.grade_submission(app, tests, root / "altered")


def test_second_pre_policy_repair_requires_verified_target_closure() -> None:
    """Unified Stage 2a.5 deletes duplicate stage2a5_finding_repair while requiring verified target closure on backtrack."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for initial_ok, proof, retry_ok in ((True, False, True), (True, True, True), (False, True, False), (False, True, True)):
            app = root / f"{initial_ok}-{proof}-{retry_ok}"
            model = app / "model" / "fit.py"
            finding_id = "pre_policy_mechanistic:1"
            policy_admitted = bool(proof and (initial_ok or retry_ok))
            events = []
            resume_flags: dict[str, bool] = {}

            def builder(*, tag: str, prompt: str, resume: bool = False, **_: Any) -> dict[str, Any]:
                events.append(tag)
                resume_flags[tag] = resume
                if tag == "stage1_acquire_eda":
                    (app / "decision_contract.yaml").write_text("primary_claims:\n  effect: Policy effect\n")
                if tag == "stage2a_model_calibrate":
                    model.write_text("coefficient = 2\n")
                if tag == "stage2a5_pivotal_backtrack":
                    assert not resume  # fresh framing diagnosis on backtrack
                    assert finding_id in prompt
                    model.write_text("coefficient = 0.2\n")
                if tag == "stage2b_policy_report":
                    assert policy_admitted
                    assert model.read_text() == "coefficient = 0.2\n"
                    assert "Outstanding specialist findings" not in prompt
                return {"rc": 0, "cost_usd": 1, "final_text": "ok"}

            def critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
                events.append(tag)
                result: dict[str, Any] = {"verdict": "PASS"}
                if tag == "stage2a5_mech_benchmark_critic":
                    result = {"verdict": "REVISE", "critical_issues": [
                        {
                            "claim": "The likelihood uses the wrong observation scale",
                            "affected_claims": ["effect"],
                            "decision_impact": "pivotal",
                            "root_cause": "fixable_formulation_or_data",
                        },
                    ]}
                if tag == "stage2a5_finding_recheck":
                    assert json.loads(prompt.split("\n\n", 1)[1])["calibration_verification"]["ok"] == initial_ok
                    result["assessments"] = [{"review_id": finding_id, "status": "open", "repair":
                                              "Rescale the observation coefficient and check the fitted value"}]
                if tag == "stage2a5_pivotal_backtrack_recheck" and proof:
                    result["assessments"] = [{"review_id": finding_id, "status": "resolved",
                                              "artifact": "model/fit.py", "evidence": "The coefficient is 0.2"}]
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps(result)}

            def verify(*, stage: str, **_: Any) -> dict[str, Any]:
                ok = stage == "full" or initial_ok or retry_ok and model.read_text() == "coefficient = 0.2\n"
                return {"ok": ok, "hard_failures": [] if ok else ["The observation coefficient fails calibration."]}

            meta = V3Orchestrator(
                V3Config(app_dir=app, log_dir=app / "logs", builder="codex", compute_mode="local", max_cal_repairs=0),
                builder_runner=builder, critic_runner=critic, verify_runner=verify,
            ).run("Targeted repair control")
            assert "stage2a5_finding_repair" not in events
            assert "stage2a5_finding_recheck_retry" not in events
            assert "stage2a5_pivotal_backtrack" in events
            expected = "resolved" if proof else "open"
            assert meta["pre_policy_claim_review"]["findings"][0]["status"] == expected
            if policy_admitted and proof:
                assert meta["claim_review"]["findings"][0]["status"] == "resolved"
                assert not meta["claim_review"]["has_unresolved_findings"]
            if not policy_admitted:
                assert (app / handoff.HANDOFF).is_file()
                assert json.loads((app / handoff.HANDOFF).read_text())["publication"] == "blocked_calibration"
            assert ("stage2b_policy_report" in events) == policy_admitted
            assert meta["status"] == ("completed" if policy_admitted else "blocked_calibration")


def test_pivotal_triage_scoped_claims_and_p1_regressions() -> None:
    """Option A + PR diff P1-3/P1-4/P1-5/P1-7 regressions."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Partial-claim pivotal miss: claim_a fails pivotal target after backtrack, claim_b passes -> scoped Stage 2b!
        app1 = root / "scoped"
        seen1: list[str] = []
        s2b_prompts: list[str] = []

        def b1(*, tag: str, prompt: str, resume: bool = False, **_: Any) -> dict[str, Any]:
            seen1.append(tag)
            if tag == "stage1_acquire_eda":
                (app1 / "decision_contract.yaml").write_text(
                    "primary_claims:\n  claim_switch: Expanded intervention benefit\n  claim_base: Baseline ranking\n"
                )
            elif tag == "stage2a_model_calibrate":
                (app1 / "model" / "fit.py").write_text("v = 1\n")
            elif tag == "stage2b_policy_report":
                assert not resume  # P1-7: fresh session after rolled-back backtrack!
                s2b_prompts.append(prompt)
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        def c1(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            seen1.append(tag)
            # Anti-Goodhart + P1-1 test: reviewer tries BOTH 'resolved' AND 'evidence_limited'+'non_pivotal'
            # while deterministic pivotal_target still fails -> host override forces open/pivotal/fixable!
            if tag == "stage2a5_finding_recheck":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "PASS",
                    "assessments": [{
                        "review_id": "pivotal_target:inc_prev",
                        "status": "evidence_limited",
                        "decision_impact": "non_pivotal",
                        "artifact": "model/fit.py",
                        "evidence": "Claiming non-identifiable to bypass gate",
                    }],
                })}
            if tag == "stage2a5_pivotal_backtrack_recheck":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "PASS",
                    "assessments": [{
                        "review_id": "pivotal_target:inc_prev",
                        "status": "resolved",
                        "decision_impact": "non_pivotal",
                        "artifact": "model/fit.py",
                        "evidence": "Looks fine in prose",
                    }],
                })}
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS"}'}

        def v1(*, stage: str, **_: Any) -> dict[str, Any]:
            return {
                "ok": False if stage == "cal" else True,
                "hard_failures": ["pivotal target 'inc_prev' missed (claims=['claim_switch']): modeled=2.25 vs observed=4.7"] if stage == "cal" else [],
                "hard_codes": ["PIVOTAL_TARGET_MISS"] if stage == "cal" else [],
                "metrics": {
                    "pivotal_target_results": [{
                        "target_id": "inc_prev",
                        "claims": ["claim_switch"],
                        "identifiable_from_data": True,
                        "observed_anchor": 4.7,
                        "modeled_point": 2.25,
                        "rel_error": 0.521,
                        "passed": False,
                        "why_pivotal": "Scales expanded benefit",
                    }],
                },
            }

        m1 = V3Orchestrator(
            V3Config(app_dir=app1, log_dir=app1 / "logs", builder="codex", compute_mode="local", max_cal_repairs=0),
            builder_runner=b1, critic_runner=c1, verify_runner=v1,
        ).run("Two-claim scoped test")
        assert "stage2a5_pivotal_backtrack" in seen1
        assert m1["status"] == "completed" and m1["policy_gate_reason"] == "scoped_partial_claims"
        assert m1["pre_policy_claim_review"]["pivotal_blocked_claims"] == ["claim_switch"]
        assert m1["pre_policy_claim_review"]["unblocked_claims"] == ["claim_base"]
        assert "Insufficient fit" in s2b_prompts[0]

        # 2. Data-non-identifiable (evidence_limited) skips backtrack; P1-3 rechecks mutated resolved artifact; P1-4 fail-closed on ERROR.
        app2 = root / "ev_lim_and_p1"
        seen2: list[str] = []
        s4b_prompts: list[str] = []

        def b2(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            seen2.append(tag)
            if tag == "stage1_acquire_eda":
                (app2 / "decision_contract.yaml").write_text(
                    "primary_claims:\n  c_ident: Identifiable claim\n  c_unident: Unidentifiable claim\n"
                )
            elif tag == "stage2a_model_calibrate":
                (app2 / "model" / "fit.py").write_text("v = 1\n")
            elif tag == "stage2b_policy_report":
                # Mutate the artifact that closed pre_policy_mechanistic:1 -> P1-3 must force Stage 4b recheck!
                (app2 / "model" / "fit.py").write_text("v = 999\n")
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        def c2(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            seen2.append(tag)
            if tag == "stage2a_visual_cal_critic":
                return {"rc": 1, "cost_usd": 0.0, "final_text": ""}  # P1-4 critic ERROR
            if tag == "stage2a5_mech_benchmark_critic":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "critical_issues": [
                        {"claim": "Scale bug", "affected_claims": ["c_ident"], "decision_impact": "pivotal", "root_cause": "fixable_formulation_or_data"},
                        {"claim": "Unidentifiable duration", "affected_claims": ["c_unident"], "decision_impact": "pivotal", "root_cause": "data_non_identifiable"},
                    ],
                })}
            if tag == "stage2a5_finding_recheck":
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "PASS",
                    "assessments": [
                        {"review_id": "pre_policy_mechanistic:1", "status": "resolved", "artifact": "model/fit.py", "evidence": "Fixed v=1"},
                        {"review_id": "pre_policy_mechanistic:2", "status": "evidence_limited", "evidence": "Zero pre-split doses"},
                    ],
                })}
            if tag == "stage4b_finding_recheck":
                s4b_prompts.append(prompt)
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS"}'}

        m2 = V3Orchestrator(
            V3Config(app_dir=app2, log_dir=app2 / "logs", builder="codex", compute_mode="local", max_cal_repairs=0, consolidate_stage2a5_repairs=False),
            builder_runner=b2, critic_runner=c2, verify_runner=lambda **_: {"ok": True},
        ).run("Evidence-limited and P1-3/P1-4 test")
        assert "stage2a5_pivotal_backtrack" not in seen2  # no wasted backtrack when only evidence_limited/review_unavailable remain
        assert any(f["review_id"] == "pre_policy_visual:error" for f in m2["pre_policy_claim_review"]["findings"])
        assert s4b_prompts and "pre_policy_mechanistic:1" in s4b_prompts[0]  # P1-3 forced Stage 4b recheck after fit.py changed!


def test_stage125_data_sufficiency_dry_run_seal_and_topup() -> None:
    """Stage 1.25 catches non-CSV JSON holdout rules + missing empirical data BEFORE holdout seal locks Stage 2a."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        logs = root / "logs"
        seen: list[str] = []
        topup_prompts: list[str] = []
        s2a_saw_sealed = {"ok": False}

        def builder(*, tag: str, prompt: str, resume: bool = False, **_: Any) -> dict[str, Any]:
            seen.append(tag)
            data = app / "data_collected"
            data.mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                # Initial Stage 1 saves only a JSON surveillance file (unfilterable!) and omits local costing
                raw_json = b'[{"year": 2020, "cases": 100}, {"year": 2022, "cases": 250}]\n'
                (data / "surveillance.json").write_bytes(raw_json)
                (data / "manifest.json").write_text(json.dumps([{
                    "filename": "surveillance.json",
                    "source_url": "https://example.org/surv.json",
                    "sha256": hashlib.sha256(raw_json).hexdigest(),
                }]), encoding="utf-8")
                (app / "decision_contract.yaml").write_text(
                    "question: Evaluate intervention\n"
                    "comparators: [status_quo, expanded]\n"
                    "train_holdout_split: '2020 train / 2022 holdout'\n"
                    "perspectives: [health_system]\n"
                    "horizons: [10y]\n"
                    "primary_claims:\n  ranking: Strategy ranking\n"
                    "holdout_seal:\n"
                    "  mode: tabular_filter\n"
                    "  rules:\n"
                    "    - {glob: surveillance.json, column: year, op: '>=', value: 2022}\n",
                    encoding="utf-8",
                )
            elif tag == "stage125_data_topup":
                assert not resume  # Fresh compact Stage 1.25 top-up session (v4.6.0) while web fetch is still open
                topup_prompts.append(prompt)
                # Top-up extracts clean UTF-8 CSV, lists raw JSON under withhold_files, and fetches local unit costs
                csv_bytes = b"year,cases\n2020,100\n2022,250\n"
                cost_bytes = b"item,cost_usd\ndose,4.50\n"
                (data / "surveillance.csv").write_bytes(csv_bytes)
                (data / "local_costs.csv").write_bytes(cost_bytes)
                raw_json = (data / "surveillance.json").read_bytes()
                (data / "manifest.json").write_text(json.dumps([
                    {"filename": "surveillance.json", "source_url": "https://example.org/surv.json", "sha256": hashlib.sha256(raw_json).hexdigest()},
                    {"filename": "surveillance.csv", "source_url": "https://example.org/surv.json", "sha256": hashlib.sha256(csv_bytes).hexdigest()},
                    {"filename": "local_costs.csv", "source_url": "https://example.org/costs.csv", "sha256": hashlib.sha256(cost_bytes).hexdigest()},
                ]), encoding="utf-8")
                (app / "decision_contract.yaml").write_text(
                    "question: Evaluate intervention\n"
                    "comparators: [status_quo, expanded]\n"
                    "train_holdout_split: '2020 train / 2022 holdout'\n"
                    "perspectives: [health_system]\n"
                    "horizons: [10y]\n"
                    "primary_claims:\n  ranking: Strategy ranking\n"
                    "holdout_seal:\n"
                    "  mode: tabular_filter\n"
                    "  withhold_files: [surveillance.json]\n"
                    "  rules:\n"
                    "    - {glob: surveillance.csv, column: year, op: '>=', value: 2022}\n",
                    encoding="utf-8",
                )
            elif tag == "stage2a_model_calibrate":
                # Verify real host seal succeeded cleanly after Stage 1.25 top-up!
                csv_txt = (data / "surveillance.csv").read_text(encoding="utf-8")
                assert "2022,250" not in csv_txt and "2020,100" in csv_txt
                assert not (data / "surveillance.json").exists()
                assert (data / "local_costs.csv").is_file()
                s2a_saw_sealed["ok"] = True
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        def critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            seen.append(tag)
            if tag == "stage125_data_sufficiency_critic":
                assert "unsealed" in prompt or "non-CSV" in prompt
                return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({
                    "verdict": "REVISE",
                    "summary": "Missing local unit costs and unfilterable JSON holdout.",
                    "critical_issues": [{
                        "id": "DATA-01",
                        "category": "missing_empirical_data",
                        "severity": "HIGH",
                        "claim": "Unit costs left as placeholder instead of fetching empirical local costing table.",
                        "evidence": "manifest.json has no costing table",
                        "fix": "Fetch local unit costs and extract surveillance.csv",
                    }],
                })}
            return {"rc": 0, "cost_usd": 0.1, "final_text": '{"verdict":"PASS"}'}

        meta = V3Orchestrator(
            V3Config(app_dir=app, log_dir=logs, builder="codex", compute_mode="local", max_cal_repairs=0),
            builder_runner=builder, critic_runner=critic, verify_runner=lambda **_: {"ok": True},
        ).run("Stage 1.25 dry-run seal and top-up test")
        assert "stage125_data_sufficiency_critic" in seen
        assert "stage125_data_topup" in seen
        assert seen.index("stage125_data_topup") < seen.index("stage2a_model_calibrate")
        assert s2a_saw_sealed["ok"] is True
        assert meta["stage125_data_gate"]["topup_ran"] is True
        assert meta["stage125_data_gate"]["post_gate_seal_dry_run"]["predicted_seal_status"] == "sealed"
        assert meta["seal_status"] == "unlocked" and meta["holdout_looks"] == 1
        assert topup_prompts and "DATA-01" in topup_prompts[0]


def test_cli_preflight_check_and_dotenv_loading() -> None:
    """PR #511 regressions: .env auto-loading preserves exported vars and --check doctor reports ready/missing states."""
    import os
    from v3 import cli as v3_cli

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        env_p = root / "colleague.env"
        env_p.write_text(
            "# comment\n"
            "V3_TEST_COLL_A=from_file\n"
            "export V3_TEST_COLL_B='quoted_val'\n"
            "V3_TEST_COLL_EXISTING=should_not_override\n",
            encoding="utf-8",
        )
        old_vals = {k: os.environ.get(k) for k in ("V3_TEST_COLL_A", "V3_TEST_COLL_B", "V3_TEST_COLL_EXISTING")}
        try:
            os.environ.pop("V3_TEST_COLL_A", None)
            os.environ.pop("V3_TEST_COLL_B", None)
            os.environ["V3_TEST_COLL_EXISTING"] = "from_shell"
            loaded = v3_cli.load_dotenv_files([env_p])
            assert str(env_p.resolve()) in loaded
            assert os.environ.get("V3_TEST_COLL_A") == "from_file"
            assert os.environ.get("V3_TEST_COLL_B") == "quoted_val"
            assert os.environ.get("V3_TEST_COLL_EXISTING") == "from_shell"
        finally:
            for k, v in old_vals.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Healthy preflight check with host ~/.codex/auth.json + ANTHROPIC_API_KEY + preview model note
        fake_home = root / "home"
        (fake_home / ".codex").mkdir(parents=True)
        (fake_home / ".codex" / "auth.json").write_text('{"token":"ok"}\n', encoding="utf-8")
        ok_ready, lines_ok = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-fable-5-2",
            critic="codex",
            critic_model="gpt-rosalind-astra",
            critic_fallback_model="gpt-6.2-sol-healthcare",
            env={"ANTHROPIC_API_KEY": "sk-ant-test"},
            home=fake_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", f"{b} 1.0.0"),
        )
        joined_ok = "\n".join(lines_ok)
        assert ok_ready is True, joined_ok
        assert "[READY]" in joined_ok and "[NOTE] Preview/org model ID(s)" in joined_ok, joined_ok

        # Failing preflight check when codex binary and auth are absent
        empty_home = root / "empty_home"
        empty_home.mkdir()
        ok_bad, lines_bad = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-opus-4-6",
            critic="codex",
            critic_model="gpt-5.2",
            critic_fallback_model="gpt-5.2",
            env={},
            home=empty_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", "1.0") if b == "claude" else (None, ""),
        )
        joined_bad = "\n".join(lines_bad)
        assert ok_bad is False, joined_bad
        assert "[FAIL] CLI `codex` not found" in joined_bad and "[NOT READY]" in joined_bad, joined_bad
        assert "[NOTE] Preview/org model ID(s)" not in joined_bad, joined_bad

        # Issue #516 regression: host ~/.claude login files alone MUST FAIL preflight when isolated CLAUDE_CONFIG_DIR
        # is not logged in (matches actual runtime behavior in v3/adapters/claude_cli.py).
        host_claude_home = root / "host_claude_home"
        (host_claude_home / ".claude").mkdir(parents=True)
        (host_claude_home / ".claude" / "settings.json").write_text('{"theme":"dark"}\n', encoding="utf-8")
        (host_claude_home / ".claude" / ".credentials.json").write_text('{"token":"host"}\n', encoding="utf-8")
        (host_claude_home / ".codex").mkdir(parents=True)
        (host_claude_home / ".codex" / "auth.json").write_text('{"token":"ok"}\n', encoding="utf-8")
        ok_iso_fail, lines_iso_fail = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-opus-4-6",
            critic="codex",
            critic_model="gpt-5.2",
            critic_fallback_model="gpt-5.2",
            env={},
            home=host_claude_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", "2.1.345"),
            claude_auth_prober=lambda _bin, _env: (False, "not logged in inside isolated CLAUDE_CONFIG_DIR"),
        )
        joined_iso_fail = "\n".join(lines_iso_fail)
        assert ok_iso_fail is False, joined_iso_fail
        assert "[FAIL] Auth for `claude`" in joined_iso_fail and "CLAUDE_CONFIG_DIR" in joined_iso_fail, joined_iso_fail
        assert "ANTHROPIC_API_KEY" in joined_iso_fail and "[NOT READY]" in joined_iso_fail, joined_iso_fail

        # CLAUDE_CODE_OAUTH_TOKEN passes isolated auth check
        ok_oauth, lines_oauth = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-opus-4-6",
            critic="codex",
            critic_model="gpt-5.2",
            critic_fallback_model="gpt-5.2",
            env={"CLAUDE_CODE_OAUTH_TOKEN": "oauth-test-token"},
            home=host_claude_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", "2.1.345"),
        )
        joined_oauth = "\n".join(lines_oauth)
        assert ok_oauth is True and "[PASS] Auth for `claude`: CLAUDE_CODE_OAUTH_TOKEN" in joined_oauth, joined_oauth

        # Issue #517 regression: gateway/proxy ANTHROPIC_BASE_URL + ANTHROPIC_API_KEY emits [WARN] to use ANTHROPIC_AUTH_TOKEN
        ok_gw_warn, lines_gw_warn = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-opus-4-6",
            critic="codex",
            critic_model="gpt-5.2",
            critic_fallback_model="gpt-5.2",
            env={"ANTHROPIC_BASE_URL": "https://gateway.example.org/anthropic", "ANTHROPIC_API_KEY": "gw-key-123"},
            home=host_claude_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", "2.1.345"),
        )
        joined_gw_warn = "\n".join(lines_gw_warn)
        assert ok_gw_warn is True, joined_gw_warn
        assert "[WARN]" in joined_gw_warn and "ANTHROPIC_AUTH_TOKEN" in joined_gw_warn and "ANTHROPIC_BASE_URL" in joined_gw_warn, joined_gw_warn

        # Both ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN with ANTHROPIC_BASE_URL warns about API key precedence
        ok_gw_both, lines_gw_both = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-opus-4-6",
            critic="codex",
            critic_model="gpt-5.2",
            critic_fallback_model="gpt-5.2",
            env={
                "ANTHROPIC_BASE_URL": "https://gateway.example.org/anthropic",
                "ANTHROPIC_API_KEY": "gw-key-123",
                "ANTHROPIC_AUTH_TOKEN": "gw-token-123",
            },
            home=host_claude_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", "2.1.345"),
        )
        joined_gw_both = "\n".join(lines_gw_both)
        assert ok_gw_both is True and "precedence" in joined_gw_both and "unset `ANTHROPIC_API_KEY`" in joined_gw_both, joined_gw_both

        # Gateway/proxy with ANTHROPIC_AUTH_TOKEN only passes cleanly with zero gateway warning
        ok_gw_clean, lines_gw_clean = v3_cli.run_preflight_check(
            builder="claude",
            builder_model="claude-opus-4-6",
            critic="codex",
            critic_model="gpt-5.2",
            critic_fallback_model="gpt-5.2",
            env={"ANTHROPIC_BASE_URL": "https://gateway.example.org/anthropic", "ANTHROPIC_AUTH_TOKEN": "gw-token-123"},
            home=host_claude_home,
            cli_prober=lambda b: (f"/usr/local/bin/{b}", "2.1.345"),
        )
        joined_gw_clean = "\n".join(lines_gw_clean)
        assert ok_gw_clean is True and "[PASS] Auth for `claude`: ANTHROPIC_AUTH_TOKEN" in joined_gw_clean, joined_gw_clean
        assert "ANTHROPIC_BASE_URL" not in joined_gw_clean, joined_gw_clean

        # Real _probe_claude_isolated_auth passes an isolated empty CLAUDE_CONFIG_DIR and parses JSON output
        stub_claude = root / "stub_claude.sh"
        stub_claude.write_text(
            "#!/bin/sh\n"
            "if [ -z \"$CLAUDE_CONFIG_DIR\" ] || [ ! -d \"$CLAUDE_CONFIG_DIR\" ]; then exit 2; fi\n"
            "if [ \"${STUB_LOGGED_IN:-0}\" = \"1\" ]; then\n"
            "  printf '{\"loggedIn\": true, \"authMethod\": \"oauth\"}\\n'\n"
            "else\n"
            "  printf '{\"loggedIn\": false, \"authMethod\": \"none\"}\\n'\n"
            "fi\n",
            encoding="utf-8",
        )
        stub_claude.chmod(0o755)
        iso_no, _ = v3_cli._probe_claude_isolated_auth(str(stub_claude), {"STUB_LOGGED_IN": "0"})
        iso_yes, iso_yes_desc = v3_cli._probe_claude_isolated_auth(str(stub_claude), {"STUB_LOGGED_IN": "1"})
        assert iso_no is False and iso_yes is True and "oauth" in iso_yes_desc, (iso_no, iso_yes, iso_yes_desc)


def test_stage5_cold_reader_isolated_polish_and_lock() -> None:
    """Zero-context Stage 5 Cold Reader runs in an empty isolated dir, triggers 1 bounded polish, and preserves SHA-256 lock."""
    from v3.orchestrator import _RunContext

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, logs, state = root / "app", root / "logs", root / "state"
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "data_collected").mkdir(parents=True)
        (app / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
        (app / "output" / "answer.json").write_text('{"recommended_strategy": "S1"}\n', encoding="utf-8")
        (app / "output" / "report.md").write_text("# Report\nLocked working report.\n", encoding="utf-8")

        seen_cold_cwds: list[Path] = []
        seen_builder_tags: list[str] = []
        mutate_on_polish = False

        def fake_builder(tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            seen_builder_tags.append(tag)
            if tag == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text(
                    "# Executive Brief\n\n" + ("H1 outperforms H2 under WAPE and Q-P-B. " * 140) + "\n",
                    encoding="utf-8",
                )
            elif tag == "stage5_cold_read_polish":
                assert "opaque" in prompt.lower() or "H1" in prompt
                (app / "output" / "publication_brief.md").write_text(
                    "# Executive Brief\n\n" + ("The latency model outperforms the clearance-only model in plain English. " * 90) + "\n",
                    encoding="utf-8",
                )
                if mutate_on_polish:
                    (app / "output" / "answer.json").write_text('{"recommended_strategy": "TAMPERED"}\n', encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.2, "final_text": "done"}

        def fake_critic(tag: str, prompt: str, *, cwd: Path | None = None, **_: Any) -> dict[str, Any]:
            if tag == "stage5_cold_reader":
                assert cwd is not None and cwd.is_dir()
                assert cwd.resolve() != app.resolve() and app.resolve() not in cwd.resolve().parents
                assert list(cwd.iterdir()) == [], f"Cold reader dir must be empty, got {list(cwd.iterdir())}"
                seen_cold_cwds.append(cwd)
                return {
                    "rc": 0,
                    "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "summary": "Opaque shorthand needs plain-English names.",
                        "opaque_items": [{"location": "Summary", "text": "H1 / H2 / Q-P-B", "why_unclear": "Unexplained internal codes"}],
                    }),
                }
            return {"rc": 0, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","critical_issues":[]}'}

        orch = V3Orchestrator(
            V3Config(app_dir=app, log_dir=logs, state_dir=state, enable_holdout_seal=False),
            builder_runner=fake_builder,
            critic_runner=fake_critic,
        )
        ctx = _RunContext(instruction="Test", t_start=0.0, is_deep=True, budget_scale=1.0, comp_st={}, cloud_addendum="")
        _, info = orch._publish(ctx, "s2", {"ok": True, "hard_failures": [], "metrics": {}}, "", True)
        assert len(seen_cold_cwds) == 1
        assert seen_builder_tags == ["stage5_publish_imrad", "stage5_cold_read_polish"]
        assert info["stage5_cold_reader"] == {"ran": True, "verdict": "REVISE", "n_opaque": 1, "polished": True}
        assert info["stage5_pub_brief_ok"] is True
        assert "latency model" in (app / "output" / "publication_brief.md").read_text(encoding="utf-8")

        # Mutating a locked working file during cold-read polish must trigger SHA-256 rejection & rollback
        mutate_on_polish = True
        _, info_tamper = orch._publish(ctx, "s2", {"ok": True, "hard_failures": [], "metrics": {}}, "", True)
        assert info_tamper["stage5_rejected_mutated"] is True
        assert info_tamper["stage5_cold_reader"]["polished"] is False
        assert json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))["recommended_strategy"] == "S1"


def run_self_tests() -> None:
    tests = [
        test_full_pipeline_stage2a5_cap_and_cost_accounting,
        test_stage5_sha256_lock_restores_mutated_working_files,
        test_missing_or_duplicate_assessments_preserve_open_findings,
        test_prepared_checkpoint_resume_preserves_holdout_and_reuses_policy,
        test_standalone_handoff_grade_retries_without_reexecuting_modeling,
        test_second_pre_policy_repair_requires_verified_target_closure,
        test_pivotal_triage_scoped_claims_and_p1_regressions,
        test_stage125_data_sufficiency_dry_run_seal_and_topup,
        test_claude_adapter_exponential_backoff_retry,
        test_v340_consortium_boxloop_isolation_autopsy_and_multisession_cost,
        test_v341_codex_fallback_workspace_write_claude_timeout_cost_and_thread_b_fallback,
        test_zero_domain_literals_across_all_v3,
        test_cli_preflight_check_and_dotenv_loading,
        test_stage5_cold_reader_isolated_polish_and_lock,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_orchestrator: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
