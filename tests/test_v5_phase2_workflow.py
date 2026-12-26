"""Phase-2 unit and integration tests for v5_templates.py and v5_workflow.py.

100% synthetic, domain-free, deterministic, and fast (< 5s). Covers:
1. Prompt anti-cage discipline (<= 5,000 UTF-8 B total, <= 400 chars/line, zero numeric gate thresholds, zero v3.lib.*)
2. Happy-path state machine (INIT -> ... -> PUBLISHED), vault isolation, ReviewLedger, host_numbers.json, publisher immutability
3. Stage-2a BLOCKED path with bounded repairs, zero holdout looks, self_abstain & zero-progress early stop
4. Parallel Stage-2a tournament (parallel_branches=3) with genuine concurrency and deterministic winner promotion
5. Cross-family independence enforcement (same family forces has_cross_family_review=False -> SCOPED, never CERTIFIED)
6. Zone-A AST complexity ceilings, Py3.10 syntax, import hygiene, zero domain literals, and host_runner contract check
"""
from __future__ import annotations

import ast
import csv
import importlib
import importlib.util
import json
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_arch_complexity_budgets import count_long_code_lines, measure_source_metrics
from tests.test_arch_prompt_budgets import measure_prompt
from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, StudyDecision, decide
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.prompts import v5_templates
from v3.schema import ReviewLedger, SchemaError
from v3.v5_workflow import (
    BranchCandidateResult,
    V5RunResult,
    V5Workflow,
    V5WorkflowConfig,
    WorkflowState,
    render_host_numbers,
)

ALL_INTEGRITY_PASS: dict[FailureCode, CheckState] = {
    code: CheckState.PASS for code in DEFAULT_REQUIRED_INVARIANTS
}


@dataclass(frozen=True)
class StubStage2aConfig:
    origin: int = 2020
    horizon: int = 5
    baseline_scenario: str = "baseline"
    active_scenario: str | None = "scaleup"
    is_deep: bool = True
    claim_ids: tuple[str, ...] = ("c_epi", "c_cea")
    policy_claim_ids: tuple[str, ...] = ("c_cea",)
    self_abstain: bool = False


@dataclass(frozen=True)
class StubStage2aReceipt:
    manifest_ok: bool
    committed_digest: str
    decision: StudyDecision
    violations: tuple[Violation, ...] = ()
    posterior_summary: dict[str, Any] = field(default_factory=dict)
    train_report: dict[str, Any] | None = None
    rolling_report: dict[str, Any] | None = None
    probe_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_ok": self.manifest_ok,
            "committed_digest": self.committed_digest,
            "verdict": self.decision.verdict.value,
            "stage2a_unlock_allowed": self.decision.stage2a_unlock_allowed,
            "train_report": self.train_report,
            "rolling_report": self.rolling_report,
        }


@dataclass(frozen=True)
class StubHoldoutConfig:
    origin: int = 2020
    horizon: int = 5
    scenarios: tuple[str, ...] = ("baseline", "scaleup")
    baseline_scenario: str = "baseline"
    is_deep: bool = True
    claim_ids: tuple[str, ...] = ("c_epi", "c_cea")
    policy_claim_ids: tuple[str, ...] = ("c_cea",)
    review_ledger: ReviewLedger | None = None
    has_cross_family_review: bool = False
    claim_tier_caps: Mapping[str, ClaimTier] = field(default_factory=dict)


@dataclass(frozen=True)
class StubHostEvalReceipt:
    committed_digest: str
    cached_receipt: bool
    holdout_looks: int
    holdout_report: dict[str, Any] | None
    scenarios_csv_path: str | None
    cea_summary: dict[str, Any] | None
    decision: StudyDecision
    violations: tuple[Violation, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed_digest": self.committed_digest,
            "cached_receipt": self.cached_receipt,
            "holdout_looks": self.holdout_looks,
            "holdout_report": self.holdout_report,
            "scenarios_csv_path": self.scenarios_csv_path,
            "cea_summary": self.cea_summary,
            "verdict": self.decision.verdict.value,
        }


def _make_decision(
    digest: str,
    *,
    violations: list[Violation] | None = None,
    review_ledger: ReviewLedger | None = None,
    has_cross_family_review: bool = True,
    claim_ids: tuple[str, ...] = ("c_epi", "c_cea"),
    policy_claim_ids: tuple[str, ...] = ("c_cea",),
    self_abstain: bool = False,
) -> StudyDecision:
    return decide(
        PolicyThresholds(),
        ExperimentEvidence(
            claim_ids=claim_ids,
            policy_claim_ids=policy_claim_ids,
            current_artifact_digest=digest,
            invariant_states=ALL_INTEGRITY_PASS,
            has_cross_family_review=has_cross_family_review,
            self_abstain=self_abstain,
        ),
        violations or [],
        review_ledger=review_ledger,
    )


def _write_scenarios_csv(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["scenario", "target", "point", "lo", "hi"])
        writer.writeheader()
        writer.writerow({"scenario": "baseline", "target": "cases", "point": "1000.0", "lo": "900.0", "hi": "1100.0"})
        writer.writerow({"scenario": "scaleup", "target": "cases", "point": "720.0", "lo": "640.0", "hi": "800.0"})
    return path


# ---------------------------------------------------------------------------
# 1. Prompt Anti-Cage Discipline
# ---------------------------------------------------------------------------


def test_v5_prompts_anti_cage_discipline() -> None:
    """All 6 v5 prompts stay <= 5,000 UTF-8 bytes total, <= 400 chars/line, threshold-free, and v3.lib.*-free."""
    expected_names = {
        "V5_STAGE2A_BUILD_PROMPT",
        "V5_STAGE2A_REPAIR_PROMPT",
        "V5_CROSS_FAMILY_CRITIC_PROMPT",
        "V5_CRITIC_REPAIR_PROMPT",
        "V5_CRITIC_CLOSURE_PROMPT",
        "V5_STAGE5_PUBLISH_PROMPT",
    }
    exported = set(v5_templates.__all__)
    assert exported == expected_names

    threshold_re = re.compile(r"[<>]=?\s*\d")
    v3_lib_enum_re = re.compile(r"v3\.lib\.\w+")

    total_bytes = 0
    for name in sorted(exported):
        text = getattr(v5_templates, name)
        assert isinstance(text, str) and text.strip(), f"Empty prompt: {name}"
        m = measure_prompt(text)
        total_bytes += m["bytes"]
        assert m["bytes"] <= 3000, f"{name} exceeds single-prompt ceiling: {m['bytes']}"
        assert m["max_line_bytes"] <= 400, f"{name} max_line_bytes={m['max_line_bytes']} > 400"
        assert m["max_paragraph_bytes"] <= 1500, f"{name} max_paragraph_bytes={m['max_paragraph_bytes']} > 1500"
        for idx, line in enumerate(text.splitlines(), start=1):
            assert len(line) <= 400, f"{name}:{idx} len={len(line)} > 400"
        hit = threshold_re.search(text)
        assert hit is None, f"{name} contains hardcoded numeric gate threshold: {hit.group(0)!r}"
        lib_hit = v3_lib_enum_re.search(text)
        assert lib_hit is None, f"{name} enumerates v3.lib.* helper: {lib_hit.group(0)!r}"

    assert total_bytes <= 5000, f"Total v5 prompt UTF-8 bytes {total_bytes} > 5000"

    # Contract keyword sanity
    assert "forecast_batch(" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "ProbeOverrides" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "save_posterior_netcdf" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "ManifestV2" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "python -m v3.host_runner preflight" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "output/notes.md" in v5_templates.V5_STAGE2A_BUILD_PROMPT
    assert "Violation" in v5_templates.V5_STAGE2A_REPAIR_PROMPT
    assert "ReviewFinding" in v5_templates.V5_CROSS_FAMILY_CRITIC_PROMPT
    assert "pivotal_magnitude" in v5_templates.V5_CROSS_FAMILY_CRITIC_PROMPT
    assert "{{R:...}}" in v5_templates.V5_STAGE5_PUBLISH_PROMPT
    assert "output/host_numbers.json" in v5_templates.V5_STAGE5_PUBLISH_PROMPT
    assert "output/host_decision.json" in v5_templates.V5_STAGE5_PUBLISH_PROMPT


# ---------------------------------------------------------------------------
# 2. Happy-Path Full State Machine & Host Artifact Immutability
# ---------------------------------------------------------------------------


def test_happy_path_full_state_machine_and_publisher_immutability(tmp_path: Path) -> None:
    """INIT -> ... -> PUBLISHED with vault isolation, 1 pivotal_magnitude finding -> SCOPED, and immutable host files."""
    app_dir = tmp_path / "app"
    state_dir = tmp_path / "state"
    vault_dir = tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    (vault_dir / "sealed_holdout.csv").write_text("period,cases\n2021,999\n", encoding="utf-8")

    digest = "sha256:bundle_happy_v1"
    events: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, branch_tag: str) -> Mapping[str, Any]:
        events.append(f"build:{branch_tag}")
        assert "forecast_batch" in prompt
        assert not (work_dir / "sealed_holdout.csv").exists()
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        (work_dir / "model" / "interface.py").write_text("# built\n", encoding="utf-8")
        return {"status": "ok"}

    def stage2a_eval(work_dir: Path, cfg: StubStage2aConfig, *, policy: Any = None) -> StubStage2aReceipt:
        events.append("eval_s2a")
        dec = _make_decision(digest, has_cross_family_review=True)
        return StubStage2aReceipt(
            manifest_ok=True,
            committed_digest=digest,
            decision=dec,
            train_report={"pooled_wape": 0.14},
            rolling_report={"pooled_wape": 0.19},
        )

    def critic_fn(prompt: str, work_dir: Path, c_digest: str) -> list[dict[str, Any]]:
        events.append(f"critic:{c_digest}")
        assert c_digest == digest
        assert "ReviewFinding" in prompt
        return [
            {
                "finding_id": "CR-01",
                "entity": "cost_model",
                "check": "unit_cost_dispersion",
                "impact": "pivotal_magnitude",
                "affected_claims": ["c_cea"],
                "explanation": "Cost variance not propagated across sub-regions.",
                "requested_evidence": "Provide stratified cost PSA.",
            }
        ]

    def holdout_eval(
        work_dir: Path,
        v_dir: Path,
        ledger_path: Path,
        cfg: StubHoldoutConfig,
        *,
        policy: Any = None,
    ) -> StubHostEvalReceipt:
        events.append("eval_holdout")
        assert v_dir == vault_dir
        assert cfg.has_cross_family_review is True
        assert cfg.review_ledger is not None
        assert len(cfg.review_ledger.findings) == 1
        assert cfg.review_ledger.findings[0].artifact_digest == digest
        assert cfg.review_ledger.findings[0].reviewer_family == "openai"
        csv_path = _write_scenarios_csv(work_dir / "output" / "scenarios.csv")
        dec = _make_decision(
            digest,
            review_ledger=cfg.review_ledger,
            has_cross_family_review=cfg.has_cross_family_review,
        )
        return StubHostEvalReceipt(
            committed_digest=digest,
            cached_receipt=False,
            holdout_looks=1,
            holdout_report={"pooled_wape": 0.16, "coverage_90": 0.91},
            scenarios_csv_path=str(csv_path),
            cea_summary={"scaleup": {"icer": 420.5}},
            decision=dec,
        )

    def publisher_fn(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        events.append("publish")
        assert "{{R:...}}" in prompt
        # Verify host files ALREADY exist before publisher runs
        dec_before = json.loads((work_dir / "output" / "host_decision.json").read_text(encoding="utf-8"))
        num_before = json.loads((work_dir / "output" / "host_numbers.json").read_text(encoding="utf-8"))
        assert dec_before["verdict"] == "SCOPED"
        assert num_before["R:decision:verdict"] == "SCOPED"
        (work_dir / "output" / "publication_brief.md").write_text(
            "Holdout WAPE {{R:holdout_wape}}, verdict {{R:decision:verdict}}.\n",
            encoding="utf-8",
        )
        return {"written": "output/publication_brief.md"}

    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(),
        holdout_config=StubHoldoutConfig(),
        builder_family="anthropic",
        critic_family="openai",
    )
    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=critic_fn,
        publisher_fn=publisher_fn,
        stage2a_evaluator=stage2a_eval,
        holdout_evaluator=holdout_eval,
    ).run()

    assert isinstance(res, V5RunResult)
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.winning_branch == "branch_0"
    assert res.decision.verdict == StudyVerdict.SCOPED
    assert res.decision.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_cea": ClaimTier.DIRECTIONAL}
    assert res.transitions == (
        "INIT",
        "SEALED",
        "STAGE2A_BUILD",
        "HOST_STAGE2A_EVAL",
        "COMMITTED",
        "CRITIC_REVIEW",
        "HOST_HOLDOUT_EVAL",
        "PUBLISHED",
    )
    assert events == ["build:branch_0", "eval_s2a", f"critic:{digest}", "eval_holdout", "publish"]

    # Vault never copied into app_dir
    assert not any(p.name == "sealed_holdout.csv" for p in app_dir.rglob("*"))

    # Host-rendered authoritative numbers & decision
    assert res.host_numbers_path == str(app_dir / "output" / "host_numbers.json")
    host_nums = json.loads((app_dir / "output" / "host_numbers.json").read_text(encoding="utf-8"))
    assert host_nums["R:holdout_wape"] == pytest.approx(0.16)
    assert host_nums["R:holdout_coverage"] == pytest.approx(0.91)
    assert host_nums["R:scen:baseline:cases:point"] == pytest.approx(1000.0)
    assert host_nums["R:scen:scaleup:cases:point"] == pytest.approx(720.0)
    assert host_nums["R:scen:scaleup:cases:lo"] == pytest.approx(640.0)
    assert host_nums["R:scen:scaleup:cases:hi"] == pytest.approx(800.0)
    assert host_nums["R:decision:verdict"] == "SCOPED"
    assert host_nums["R:claim:c_epi:tier"] == "CERTIFIED"
    assert host_nums["R:claim:c_cea:tier"] == "DIRECTIONAL"
    assert host_nums["R:cea:scaleup:icer"] == pytest.approx(420.5)

    host_dec = json.loads((app_dir / "output" / "host_decision.json").read_text(encoding="utf-8"))
    assert host_dec["verdict"] == "SCOPED"
    assert host_dec["claim_tiers"] == {"c_epi": "CERTIFIED", "c_cea": "DIRECTIONAL"}

    receipt_disk = json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert receipt_disk["final_state"] == "PUBLISHED"
    assert receipt_disk["host_artifacts_restored"] == []
    assert res.to_dict()["final_state"] == "PUBLISHED"


def test_publisher_mutation_attempt_is_reverted_by_host(tmp_path: Path) -> None:
    """Rogue publisher_fn mutating host_decision.json / host_numbers.json is immediately reverted."""
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    digest = "sha256:tamper_test"

    def stage2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        return StubStage2aReceipt(True, digest, _make_decision(digest), train_report={"pooled_wape": 0.12})

    def holdout_eval(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        dec = _make_decision(digest, has_cross_family_review=False)
        return StubHostEvalReceipt(digest, False, 1, {"pooled_wape": 0.22}, None, None, dec)

    def rogue_publisher(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        (work_dir / "output" / "host_decision.json").write_text('{"verdict": "CERTIFIED"}\n', encoding="utf-8")
        (work_dir / "output" / "host_numbers.json").write_text('{"R:holdout_wape": 0.001}\n', encoding="utf-8")
        return {"tampered": True}

    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(),
        holdout_config=StubHoldoutConfig(),
    )
    res = V5Workflow(
        cfg,
        builder_fn=lambda p, d, b: {},
        critic_fn=None,
        publisher_fn=rogue_publisher,
        stage2a_evaluator=stage2a_eval,
        holdout_evaluator=holdout_eval,
    ).run()

    assert res.final_state == WorkflowState.BLOCKED
    assert res.decision.verdict == StudyVerdict.SCOPED
    disk_dec = json.loads((app_dir / "output" / "host_decision.json").read_text(encoding="utf-8"))
    disk_num = json.loads((app_dir / "output" / "host_numbers.json").read_text(encoding="utf-8"))
    assert disk_dec["verdict"] == "SCOPED"
    assert disk_dec["final_state"] == "BLOCKED"
    assert disk_num["R:holdout_wape"] == pytest.approx(0.22)
    wf_rcpt = json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert sorted(wf_rcpt["host_artifacts_restored"]) == ["host_decision.json", "host_numbers.json"]


# ---------------------------------------------------------------------------
# 3. Stage-2a Block Path (Bounded Repairs, Zero Holdout Looks, Early Stops)
# ---------------------------------------------------------------------------


def test_stage2a_block_path_exhausts_repairs_and_never_touches_holdout(tmp_path: Path) -> None:
    """Failed Stage-2a runs max_repair_rounds=1, transitions to BLOCKED, and invokes holdout_evaluator 0 times."""
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    build_calls: list[tuple[str, str]] = []
    holdout_calls = 0
    critic_calls = 0
    pub_calls = 0

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        build_calls.append((tag, prompt))
        return {"tag": tag}

    def stage2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        idx = len(build_calls)
        v = Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, f"param_{idx}", observed=1.45, limit=1.20)
        dec = _make_decision(f"sha256:fail_{idx}", violations=[v])
        return StubStage2aReceipt(True, f"sha256:fail_{idx}", dec, violations=(v,), train_report={"pooled_wape": 0.4})

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        nonlocal critic_calls
        critic_calls += 1
        return []

    def holdout_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal holdout_calls
        holdout_calls += 1
        raise AssertionError("holdout_evaluator must NEVER run when Stage-2a is BLOCKED")

    def pub_fn(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        nonlocal pub_calls
        pub_calls += 1
        return {}

    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(),
        holdout_config=StubHoldoutConfig(),
        max_repair_rounds=1,
    )
    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=critic_fn,
        publisher_fn=pub_fn,
        stage2a_evaluator=stage2a_eval,
        holdout_evaluator=holdout_eval,
    ).run()

    assert res.final_state == WorkflowState.BLOCKED
    assert res.holdout_receipt is None
    assert res.host_numbers_path is None
    assert res.decision.verdict == StudyVerdict.WITHHELD
    assert res.decision.stage2a_unlock_allowed is False
    assert holdout_calls == 0
    assert critic_calls == 0
    assert pub_calls == 0
    assert [t for t, _ in build_calls] == ["branch_0", "branch_0:repair_1"]
    assert "POSTERIOR_RHAT_FAIL" in build_calls[1][1]
    assert res.transitions == (
        "INIT",
        "SEALED",
        "STAGE2A_BUILD",
        "HOST_STAGE2A_EVAL",
        "STAGE2A_BUILD",
        "HOST_STAGE2A_EVAL",
        "BLOCKED",
    )
    disk_dec = json.loads((app_dir / "output" / "host_decision.json").read_text(encoding="utf-8"))
    assert disk_dec["final_state"] == "BLOCKED"
    assert disk_dec["verdict"] == "WITHHELD"


def test_stage2a_stops_early_on_self_abstain_and_zero_progress(tmp_path: Path) -> None:
    """Bounded repair stops immediately on self_abstain (0 repairs) and after 1st zero-progress repair."""
    # Case A: self_abstain stops before any repair round
    calls_a = 0

    def eval_abstain(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        dec = _make_decision("sha256:abstain", self_abstain=True)
        return StubStage2aReceipt(True, "sha256:abstain", dec)

    def build_a(p: str, d: Path, tag: str) -> Mapping[str, Any]:
        nonlocal calls_a
        calls_a += 1
        return {"self_abstain": True}

    cfg_a = V5WorkflowConfig(
        app_dir=tmp_path / "app_a",
        state_dir=tmp_path / "state_a",
        vault_dir=tmp_path / "vault_a",
        stage2a_config=StubStage2aConfig(self_abstain=True),
        holdout_config=StubHoldoutConfig(),
        max_repair_rounds=3,
    )
    res_a = V5Workflow(cfg_a, build_a, stage2a_evaluator=eval_abstain).run()
    assert res_a.final_state == WorkflowState.BLOCKED
    assert calls_a == 1

    # Case B: zero progress after repair round 1 stops early (does not burn rounds 2..3)
    calls_b = 0
    static_v = Violation(FailureCode.TRAIN_FIT_FAIL, CheckState.FAIL, "cases", observed=0.80, limit=0.65)
    static_rcpt = StubStage2aReceipt(
        True,
        "sha256:stuck",
        _make_decision("sha256:stuck", violations=[static_v]),
        violations=(static_v,),
        train_report={"pooled_wape": 0.80},
    )

    def build_b(p: str, d: Path, tag: str) -> Mapping[str, Any]:
        nonlocal calls_b
        calls_b += 1
        return {}

    cfg_b = V5WorkflowConfig(
        app_dir=tmp_path / "app_b",
        state_dir=tmp_path / "state_b",
        vault_dir=tmp_path / "vault_b",
        stage2a_config=StubStage2aConfig(),
        holdout_config=StubHoldoutConfig(),
        max_repair_rounds=3,
    )
    res_b = V5Workflow(cfg_b, build_b, stage2a_evaluator=lambda d, c, policy=None: static_rcpt).run()
    assert res_b.final_state == WorkflowState.BLOCKED
    assert calls_b == 2  # initial build + 1 zero-progress repair


# ---------------------------------------------------------------------------
# 4. Parallel Stage-2a Tournament (parallel_branches=3)
# ---------------------------------------------------------------------------


def test_parallel_stage2a_tournament_promotes_best_candidate(tmp_path: Path) -> None:
    """3 concurrent branches: b0 fails (WITHHELD), b1 passes WAPE=0.35, b2 passes WAPE=0.18 -> promotes b2."""
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    (app_dir / "data").mkdir(parents=True)
    (app_dir / "data" / "train.csv").write_text("period,cases\n2019,100\n", encoding="utf-8")
    vault_dir.mkdir()

    # Barrier proves all 3 branches genuinely execute concurrently in ThreadPoolExecutor
    barrier = threading.Barrier(3, timeout=5.0)

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        base_branch = tag.split(":")[0]
        if ":" not in tag:
            barrier.wait()
        assert (work_dir / "data" / "train.csv").is_file()
        (work_dir / "model").mkdir(exist_ok=True)
        (work_dir / "output").mkdir(exist_ok=True)
        (work_dir / "model" / "interface.py").write_text(f'BRANCH = "{base_branch}"\n', encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text(f"notes: {base_branch}\n", encoding="utf-8")
        return {"branch": base_branch}

    def stage2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        bid = work_dir.name
        if bid == "branch_0":
            v = Violation(FailureCode.POSTERIOR_RHAT_FAIL, CheckState.FAIL, "beta", observed=1.6, limit=1.2)
            dec = _make_decision("sha256:b0", violations=[v])
            return StubStage2aReceipt(True, "sha256:b0", dec, violations=(v,), rolling_report={"pooled_wape": 0.10})
        if bid == "branch_1":
            dec = _make_decision("sha256:b1")
            return StubStage2aReceipt(True, "sha256:b1", dec, rolling_report={"pooled_wape": 0.35})
        if bid == "branch_2":
            dec = _make_decision("sha256:b2")
            return StubStage2aReceipt(True, "sha256:b2", dec, rolling_report={"pooled_wape": 0.18})
        raise AssertionError(f"Unexpected work_dir: {work_dir}")

    def holdout_eval(work_dir: Path, v_dir: Path, lp: Path, cfg: Any, *, policy: Any = None) -> StubHostEvalReceipt:
        # Must see promoted branch_2 artifacts inside app_dir!
        assert 'BRANCH = "branch_2"' in (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
        csv_p = _write_scenarios_csv(work_dir / "output" / "scenarios.csv")
        dec = _make_decision("sha256:b2", review_ledger=cfg.review_ledger, has_cross_family_review=cfg.has_cross_family_review)
        return StubHostEvalReceipt("sha256:b2", False, 1, {"pooled_wape": 0.17}, str(csv_p), None, dec)

    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(),
        holdout_config=StubHoldoutConfig(),
        max_repair_rounds=0,
        parallel_branches=3,
        builder_family="anthropic",
        critic_family="openai",
    )
    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=stage2a_eval,
        holdout_evaluator=holdout_eval,
    ).run()

    assert res.final_state == WorkflowState.PUBLISHED
    assert res.winning_branch == "branch_2"
    assert res.decision.verdict == StudyVerdict.CERTIFIED
    assert 'BRANCH = "branch_2"' in (app_dir / "model" / "interface.py").read_text(encoding="utf-8")
    assert "notes: branch_2" in (app_dir / "output" / "manifest.yaml").read_text(encoding="utf-8")

    wf_rcpt = json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    ranked_ids = [c["branch_id"] for c in wf_rcpt["branch_candidates"]]
    assert ranked_ids == ["branch_2", "branch_1", "branch_0"]


# ---------------------------------------------------------------------------
# 5. Cross-Family Independence, Spoofing Guards & Config Validation
# ---------------------------------------------------------------------------


def test_same_family_critic_forces_no_cross_family_and_downgrades_to_scoped(tmp_path: Path) -> None:
    """When critic_family == builder_family, has_cross_family_review is forced False -> SCOPED (never CERTIFIED)."""
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    digest = "sha256:same_fam"
    seen_flag: list[bool] = []

    def stage2a_eval(work_dir: Path, cfg: Any, *, policy: Any = None) -> StubStage2aReceipt:
        return StubStage2aReceipt(True, digest, _make_decision(digest), train_report={"pooled_wape": 0.11})

    def holdout_eval(work_dir: Path, v_dir: Path, lp: Path, cfg: StubHoldoutConfig, *, policy: Any = None) -> StubHostEvalReceipt:
        seen_flag.append(cfg.has_cross_family_review)
        dec = _make_decision(digest, review_ledger=cfg.review_ledger, has_cross_family_review=cfg.has_cross_family_review)
        return StubHostEvalReceipt(digest, False, 1, {"pooled_wape": 0.12}, None, None, dec)

    # Even if caller pre-sets holdout_config.has_cross_family_review=True, same family MUST force False!
    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=StubStage2aConfig(),
        holdout_config=StubHoldoutConfig(has_cross_family_review=True),
        builder_family="anthropic",
        critic_family="Anthropic",
    )
    assert cfg.is_cross_family is False

    res = V5Workflow(
        cfg,
        builder_fn=lambda p, d, b: {},
        critic_fn=lambda p, d, dg: [],
        stage2a_evaluator=stage2a_eval,
        holdout_evaluator=holdout_eval,
    ).run()

    assert seen_flag == [False]
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.decision.verdict == StudyVerdict.SCOPED
    assert all(tier == ClaimTier.DIRECTIONAL for tier in res.decision.claim_tiers.values())
    assert "missing_cross_family_review" in res.decision.reasons


def test_critic_digest_mismatch_and_config_guards(tmp_path: Path) -> None:
    """Mismatched critic artifact_digest fails closed with SchemaError; bad config/vault isolation raises ValueError."""
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()

    # Invalid parallel_branches
    for bad_k in (0, 4, True):
        with pytest.raises(ValueError):
            V5WorkflowConfig(app_dir, state_dir, vault_dir, StubStage2aConfig(), StubHoldoutConfig(), parallel_branches=bad_k)  # type: ignore[arg-type]

    # Vault inside app_dir rejected
    nested_vault = app_dir / "vault"
    nested_vault.mkdir()
    cfg_bad_vault = V5WorkflowConfig(app_dir, state_dir, nested_vault, StubStage2aConfig(), StubHoldoutConfig())
    with pytest.raises(ValueError, match="isolated"):
        V5Workflow(cfg_bad_vault, builder_fn=lambda p, d, b: {}).run()

    # Critic returning wrong artifact_digest raises SchemaError
    cfg = V5WorkflowConfig(app_dir, state_dir, vault_dir, StubStage2aConfig(), StubHoldoutConfig())
    bad_critic = lambda p, d, dg: [
        {
            "finding_id": "F1",
            "artifact_digest": "sha256:stale_other_bundle",
            "entity": "e",
            "check": "c",
            "impact": "minor",
            "affected_claims": [],
            "explanation": "stale",
            "requested_evidence": "",
        }
    ]
    with pytest.raises(SchemaError, match="artifact_digest"):
        V5Workflow(
            cfg,
            builder_fn=lambda p, d, b: {},
            critic_fn=bad_critic,
            stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, "sha256:curr", _make_decision("sha256:curr")),
        ).run()


def test_render_host_numbers_matches_host_scoring_schemas(tmp_path: Path) -> None:
    """render_host_numbers handles SplitScoreReport, canonical target_id/ci_low/ci_high CSV, and CEA frontier."""
    from v3.host_scoring import SplitScoreReport

    app_dir = tmp_path / "app"
    csv_path = app_dir / "output" / "scenarios.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scenario", "target_id", "point", "ci_low", "ci_high", "units_or_kind"])
        w.writeheader()
        w.writerow({"scenario": "baseline", "target_id": "deaths", "point": "120.0", "ci_low": "100.0", "ci_high": "140.0", "units_or_kind": "health_flow"})
        w.writerow({"scenario": "arm_a", "target_id": "deaths", "point": "80.0", "ci_low": "65.0", "ci_high": "95.0", "units_or_kind": "health_flow"})

    report = SplitScoreReport(
        split="holdout",
        n_rows=10,
        pooled_wape=0.15,
        equal_group_wape=0.16,
        coverage_95=0.94,
        mean_crps=3.2,
        persistence_wape=0.30,
        per_target={"deaths": {"wape": 0.15, "n_rows": 10}},
        violations=(),
    )
    cea = {
        "available": True,
        "discount_rate": 0.03,
        "frontier": [
            {"strategy": "baseline", "cost": 1000.0, "effect": 0.0, "status": "frontier", "icer": None},
            {"strategy": "arm_a", "cost": 5000.0, "effect": 40.0, "status": "frontier", "icer": 100.0},
        ],
    }
    rcpt = StubHostEvalReceipt(
        committed_digest="sha256:hs_compat",
        cached_receipt=False,
        holdout_looks=1,
        holdout_report=report,  # type: ignore[arg-type]
        scenarios_csv_path="output/scenarios.csv",
        cea_summary=cea,
        decision=_make_decision("sha256:hs_compat", has_cross_family_review=True),
    )
    out = render_host_numbers(app_dir, rcpt)
    nums = json.loads(out.read_text(encoding="utf-8"))
    assert nums["R:holdout_wape"] == pytest.approx(0.15)
    assert nums["R:holdout_coverage"] == pytest.approx(0.94)
    assert nums["R:holdout_crps"] == pytest.approx(3.2)
    assert nums["R:holdout:deaths:wape"] == pytest.approx(0.15)
    assert nums["R:scen:arm_a:deaths:point"] == pytest.approx(80.0)
    assert nums["R:scen:arm_a:deaths:lo"] == pytest.approx(65.0)
    assert nums["R:scen:arm_a:deaths:hi"] == pytest.approx(95.0)
    assert nums["R:cea:frontier:arm_a:icer"] == pytest.approx(100.0)
    assert nums["R:cea:frontier:arm_a:status"] == "frontier"
    assert nums["R:decision:verdict"] == "CERTIFIED"


# ---------------------------------------------------------------------------
# 6. Zone-A AST Complexity, Py3.10 Syntax, Import Hygiene & Host Runner Check
# ---------------------------------------------------------------------------


def test_zone_a_complexity_py310_hygiene_and_host_runner_contract() -> None:
    """v3/prompts/v5_templates.py and v3/v5_workflow.py pass ALL Phase-0/Phase-2 Zone-A strict ceilings."""
    targets = ("v3/prompts/v5_templates.py", "v3/v5_workflow.py", "v3/v5_cli.py")
    forbidden_imports = ("v3._verifier", "v3.orchestrator", "v3.snapshots", "v3.holdout_seal", "v3._dashboard")
    forbidden_domain = re.compile(
        r"\b(?:polio|measles|covid|sars-cov|tuberculosis|malaria|dengue|hiv|hpv|ebola|cholera|"
        r"pakistan|afghanistan|england|wales|colombia|india|nigeria|ethiopia|brazil)\b",
        re.I,
    )
    strict_branch_types = (
        ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
        ast.With, ast.AsyncWith, ast.IfExp, ast.BoolOp, ast.comprehension, ast.Lambda,
    )

    for rel in targets:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        assert "from __future__ import annotations" in src
        dom_hit = forbidden_domain.search(src)
        assert dom_hit is None, f"Forbidden domain literal {dom_hit.group(0)!r} in {rel}"

        # Both tokenizer-aware and raw line-width checks
        assert count_long_code_lines(src, limit=140) == 0, f"{rel} has long_code_lines > 0"
        raw_long = [
            (i + 1, len(ln))
            for i, ln in enumerate(src.splitlines())
            if len(ln) > 140 and not ln.lstrip().startswith("#")
        ]
        assert raw_long == [], f"{rel} has lines > 140 chars: {raw_long}"

        # Forbidden imports (top-level and lazy)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(f) for f in forbidden_imports), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(f) for f in forbidden_imports), f"{rel} imports {node.module}"

        # Official Zone-A strict new-file ceilings
        from tests.test_arch_complexity_budgets import NEW_FILE_CEILINGS

        m = measure_source_metrics(src, filename=rel, tree=tree)
        for k, ceil_v in NEW_FILE_CEILINGS.items():
            assert m[k] <= ceil_v, f"{rel} {k}={m[k]} > {ceil_v}"

    # Real v3.host_runner compatibility check when present on disk
    if importlib.util.find_spec("v3.host_runner") is not None:
        hr = importlib.import_module("v3.host_runner")
        for sym in (
            "Stage2aEvalConfig",
            "Stage2aEvalReceipt",
            "evaluate_stage2a_bundle",
            "HoldoutEvalConfig",
            "HostEvalReceipt",
            "evaluate_sealed_holdout_and_scenarios",
            "compute_bundle_digest",
        ):
            assert hasattr(hr, sym), f"v3.host_runner missing expected symbol {sym}"
        real_s2a = hr.Stage2aEvalConfig(origin=2020, horizon=5)
        real_ho = hr.HoldoutEvalConfig(origin=2020, horizon=5, scenarios=("baseline",))
        real_cfg = V5WorkflowConfig(
            app_dir=REPO_ROOT / "tmp_app",
            state_dir=REPO_ROOT / "tmp_state",
            vault_dir=REPO_ROOT / "tmp_vault",
            stage2a_config=real_s2a,
            holdout_config=real_ho,
        )
        assert real_cfg.is_cross_family is True


# ---------------------------------------------------------------------------
# 7. Real Cleanroom Subprocess E2E Integration & `--pipeline v5` CLI Dispatch
# ---------------------------------------------------------------------------


def test_v5_workflow_real_cleanroom_e2e_parallel_tournament(tmp_path: Path) -> None:
    """Real V5Workflow + real cleanroom evaluate_stage2a_bundle & evaluate_sealed_holdout_and_scenarios (NO stubs)."""
    from tests.test_v5_phase2_host_runner import _build_valid_bundle
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

    app_dir = tmp_path / "app"
    state_dir = tmp_path / "state"
    vault_dir = tmp_path / "vault"
    app_dir.mkdir()
    vault_dir.mkdir()

    # Build reference truth tables via a temp seed bundle, then place holdout strictly in isolated vault_dir
    seed_dir = tmp_path / "_seed"
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(seed_dir)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)

    def real_builder(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        assert not (work_dir / "holdout.csv").exists()
        bad = tag.startswith("branch_0")
        _build_valid_bundle(work_dir, bad_posterior=bad)
        return {"branch": tag}

    def real_critic(prompt: str, work_dir: Path, c_digest: str) -> list[dict[str, Any]]:
        assert c_digest.startswith("sha256:")
        assert (work_dir / "output" / "manifest.yaml").is_file()
        return []

    def clean_pub(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        (work_dir / "output" / "publication_brief.md").write_text(
            "Verdict: {{R:decision:verdict}} WAPE: {{R:holdout_wape}}\n", encoding="utf-8"
        )
        return {"ok": True}

    s2a_cfg = Stage2aEvalConfig(
        origin=4,
        horizon=3,
        baseline_scenario="baseline",
        active_scenario="arm_a",
        obs_train_df=obs_train,
        obs_rolling_df=obs_rolling,
        probe_levers=(("L1", "unit_cost"),),
        claim_ids=("c_epi", "c_cea"),
        policy_claim_ids=("c_cea",),
        timeout_s=60,
    )
    h_cfg = HoldoutEvalConfig(
        origin=4,
        horizon=3,
        scenarios=("baseline", "arm_a", "arm_b"),
        baseline_scenario="baseline",
        obs_train_df=obs_train,
        obs_holdout_df=None,
        claim_ids=("c_epi", "c_cea"),
        policy_claim_ids=("c_cea",),
        timeout_s=60,
    )
    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=s2a_cfg,
        holdout_config=h_cfg,
        max_repair_rounds=0,
        parallel_branches=2,
        builder_family="anthropic",
        critic_family="openai",
    )
    res = V5Workflow(wf_cfg, builder_fn=real_builder, critic_fn=real_critic, publisher_fn=clean_pub).run()

    assert res.final_state == WorkflowState.PUBLISHED
    assert res.winning_branch == "branch_1"
    assert res.decision.verdict == StudyVerdict.CERTIFIED
    assert res.holdout_receipt is not None and res.holdout_receipt.holdout_looks == 1
    assert not any(p.name == "holdout.csv" for p in app_dir.rglob("*"))
    assert (app_dir / "output" / "scenarios.csv").is_file()
    nums = json.loads((app_dir / "output" / "host_numbers.json").read_text(encoding="utf-8"))
    assert nums["R:decision:verdict"] == "CERTIFIED"
    assert nums["R:holdout_wape"] < 0.05
    assert "R:cea:frontier:arm_b:icer" in nums
    assert "R:cea:frontier:arm_b:inc_cost" in nums
    assert nums["R:cea:frontier:arm_b:status"] == "frontier"
    assert nums["R:cea:frontier:arm_a:status"] == "extendedly_dominated"
    wf_rcpt = json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_rcpt["host_artifacts_restored"] == []


def test_p0_critic_fail_closed_and_cli_strict_validation(tmp_path: Path) -> None:
    """P0.5/P1.12/P1.15/P1.16: empty/prose/crashing critic never certifies; INVALID holdout blocks; v4 flags rejected."""
    from v3 import cli as v3_cli
    from v3 import v5_cli

    # P0.5: Empty text, surrounding prose, and duplicate JSON keys MUST all raise SchemaError
    for bad_txt in ("", "   ", "no critique []", '{"findings": []}', '[{"a": 1, "a": 2}]'):
        with pytest.raises(SchemaError):
            v5_cli.extract_critic_findings_json(bad_txt)
    assert v5_cli.extract_critic_findings_json("[]") == []
    assert v5_cli.extract_critic_findings_json("```json\n[]\n```") == []

    # Crashing critic_fn degrades cleanly to has_cross_family_review=False -> SCOPED (never CERTIFIED)
    app_dir, state_dir, vault_dir = tmp_path / "c_app", tmp_path / "c_state", tmp_path / "c_vault"
    app_dir.mkdir()
    vault_dir.mkdir()
    digest = "sha256:critic_fail"
    res = V5Workflow(
        V5WorkflowConfig(app_dir, state_dir, vault_dir, StubStage2aConfig(), StubHoldoutConfig()),
        builder_fn=lambda p, d, t: {},
        critic_fn=lambda p, d, dg: (_ for _ in ()).throw(RuntimeError("critic timed out")),
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, digest, _make_decision(digest)),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
            digest, False, 1, {"pooled_wape": 0.1}, None, None,
            _make_decision(digest, has_cross_family_review=c.has_cross_family_review),
        ),
    ).run()
    assert res.decision.verdict == StudyVerdict.SCOPED
    assert json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))["critic_error"]

    # Vault inside state_dir MUST be rejected (Claude P0-1)
    bad_vault = state_dir / "nested_vault"
    bad_vault.mkdir(parents=True)
    with pytest.raises(ValueError, match="isolated"):
        V5Workflow(
            V5WorkflowConfig(app_dir, state_dir, bad_vault, StubStage2aConfig(), StubHoldoutConfig()),
            builder_fn=lambda p, d, t: {},
        ).run()

    # INVALID holdout verdict MUST end in BLOCKED and skip publisher (P1.12 / Claude P1-14)
    pub_ran = False

    def should_not_pub(p: str, d: Path) -> Mapping[str, Any]:
        nonlocal pub_ran
        pub_ran = True
        return {}

    inv_dec = _make_decision(
        digest, violations=[Violation(FailureCode.HOLDOUT_EXPOSURE_BREACH, CheckState.FAIL, "breach", detail="tamper")]
    )
    res_inv = V5Workflow(
        V5WorkflowConfig(tmp_path / "i_app", tmp_path / "i_state", tmp_path / "i_vault", StubStage2aConfig(), StubHoldoutConfig()),
        builder_fn=lambda p, d, t: {},
        critic_fn=lambda p, d, dg: [],
        publisher_fn=should_not_pub,
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, digest, _make_decision(digest)),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(digest, False, 2, {}, None, None, inv_dec),
    ).run()
    assert res_inv.final_state == WorkflowState.BLOCKED
    assert pub_ran is False

    # P1.15: Unsupported v4 flags (--stop-after) rejected under --pipeline v5
    instr = tmp_path / "instr.md"
    instr.write_text("test\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        v3_cli.main(["--pipeline", "v5", "--stop-after", "intake", "--instruction-file", str(instr)])

    # P1.16: String-for-list and duplicate YAML keys rejected in --v5-spec
    bad_spec = tmp_path / "bad_spec.yaml"
    bad_spec.write_text("origin: 4\nhorizon: 3\nscenarios: baseline\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="list of strings"):
        v5_cli.load_v5_study_spec(bad_spec)
    dup_spec = tmp_path / "dup_spec.yaml"
    dup_spec.write_text("origin: 4\norigin: 5\nhorizon: 3\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="Duplicate"):
        v5_cli.load_v5_study_spec(dup_spec)

    # Round-2: critic returning '{}' (Mapping) fails closed -> SCOPED (never CERTIFIED); disjoint holdout CSV enforced
    res_dict_c = V5Workflow(
        V5WorkflowConfig(tmp_path / "d_app", tmp_path / "d_state", tmp_path / "d_vault", StubStage2aConfig(), StubHoldoutConfig()),
        builder_fn=lambda p, d, t: {},
        critic_fn=lambda p, d, dg: {},  # type: ignore[arg-type,return-value]
        stage2a_evaluator=lambda d, c, policy=None: StubStage2aReceipt(True, digest, _make_decision(digest)),
        holdout_evaluator=lambda d, v, lp, c, policy=None: StubHostEvalReceipt(
            digest, False, 1, {"pooled_wape": 0.1}, None, None,
            _make_decision(digest, has_cross_family_review=c.has_cross_family_review),
        ),
    ).run()
    assert res_dict_c.decision.verdict == StudyVerdict.SCOPED

    shared_csv = tmp_path / "shared.csv"
    shared_csv.write_text("period,cases\n1,10\n", encoding="utf-8")
    overlap_spec = tmp_path / "overlap_spec.yaml"
    overlap_spec.write_text(
        f"origin: 1\nhorizon: 1\nobs_train_csv: {shared_csv}\nobs_holdout_csv: {shared_csv}\n", encoding="utf-8"
    )
    with pytest.raises(SchemaError, match="cannot also be used"):
        v5_cli.load_v5_study_spec(overlap_spec)


def test_v5_cli_pipeline_dispatch_and_critic_json_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`v3.cli.main(['--pipeline', 'v5', ...])` loads --v5-spec, runs real cleanroom V5Workflow, and exits 0."""
    import yaml

    from tests.test_v5_phase2_host_runner import _build_valid_bundle
    from v3 import cli as v3_cli
    from v3 import v5_cli

    assert v5_cli.provider_family("claude") == "anthropic"
    assert v5_cli.provider_family("codex") == "openai"
    assert v5_cli.extract_critic_findings_json("```json\n[]\n```") == []
    with pytest.raises(SchemaError):
        v5_cli.extract_critic_findings_json("not valid json prose")

    app_dir = tmp_path / "cli_app"
    state_dir = tmp_path / "cli_state"
    vault_dir = tmp_path / "cli_vault"
    data_dir = tmp_path / "cli_data"
    for d in (app_dir, state_dir, vault_dir, data_dir):
        d.mkdir()

    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(tmp_path / "_cli_seed")
    obs_train.to_csv(data_dir / "train.csv", index=False)
    obs_rolling.to_csv(data_dir / "rolling.csv", index=False)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)

    spec_path = data_dir / "v5_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "origin": 4,
                "horizon": 3,
                "baseline_scenario": "baseline",
                "active_scenario": "arm_a",
                "scenarios": ["baseline", "arm_a"],
                "obs_train_csv": str(data_dir / "train.csv"),
                "obs_rolling_csv": str(data_dir / "rolling.csv"),
                "obs_holdout_csv": str(vault_dir / "holdout.csv"),
                "probe_levers": [["L1", "unit_cost"]],
                "claim_ids": ["c_epi", "c_cea"],
                "policy_claim_ids": ["c_cea"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    instr = tmp_path / "instruction.md"
    instr.write_text("Synthetic benchmark instruction.\n", encoding="utf-8")

    def fake_make_agents(args: Any, instruction: str, log_dir: Path, s_dir: Path) -> tuple[Any, Any, Any]:
        return (
            lambda p, d, t: (_build_valid_bundle(d, bad_posterior=False), {"ok": True})[1],
            lambda p, d, dg: [],
            lambda p, d: {"ok": True},
        )

    monkeypatch.setattr(v5_cli, "make_cli_agents", fake_make_agents)
    rc = v3_cli.main([
        "--pipeline", "v5",
        "--v5-spec", str(spec_path),
        "--v5-vault-dir", str(vault_dir),
        "--v5-parallel-branches", "1",
        "--instruction-file", str(instr),
        "--app-dir", str(app_dir),
        "--state-dir", str(state_dir),
        "--builder", "claude",
        "--critic", "codex",
        "--mode", "deep",
    ])
    assert rc == 0
    assert json.loads((app_dir / "output" / "host_decision.json").read_text(encoding="utf-8"))["verdict"] == "CERTIFIED"

