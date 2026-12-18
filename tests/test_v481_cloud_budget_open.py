"""Issue #567 regression tests: cloud budget limits and macOS keychain signing are completely removed."""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CLOUD_DIR = REPO_ROOT / "cloud"
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))


def test_567_no_tracked_owner_pubkey_and_zero_keychain_calls_in_cloud() -> None:
    assert not (CLOUD_DIR / "budget_owner.pub").exists()
    for fp in sorted(CLOUD_DIR.glob("*.py")):
        src = fp.read_text(encoding="utf-8")
        assert ("find-generic-" + "password") not in src, fp.name
        assert ("add-generic-" + "password") not in src, fp.name
        ast.parse(src, filename=str(fp), feature_version=(3, 10))


def test_567_open_cloud_launch_guards_and_optional_cap() -> None:
    import budget
    import coiled_ops
    import run_cluster
    import vm_job

    # No signed budget file, no scope prefix, no cap_usd -> all launch/reattach guards admit cleanly
    ok1, msg1 = budget.launch_budget_ok(scope=None, cap_usd=None, name="contributor-fork-test")
    assert ok1 is True and "no budget limit" in msg1.lower()

    ok2, msg2 = budget.reattach_budget_ok(scope=None, cap_usd=None, name="contributor-fork-test", cluster_id=99)
    assert ok2 is True

    # coiled_ops.budget_guard & run_cluster.budget_guard never refuse with cap_usd=None or empty budget_scope
    coiled_ops.budget_guard(None, None, "contributor-fork-test")
    cfg = run_cluster.RunConfig(
        name="contributor-fork-test",
        tree=str(REPO_ROOT),
        question_file="q.md",
        labels=("a",),
        cap_usd=None,
        budget_scope="",
    )
    run_cluster.budget_guard(cfg, reserve=True)

    # vm_job._budget_gate returns None immediately with no --cap-usd and no scope
    ns = mock.MagicMock(cap_usd=None, budget_scope=None)
    assert vm_job._budget_gate(ns, "contributor-fork-test", meter=True) is None


def test_567_dmb_coiled_sweep_optional_cap_and_scope(tmp_path: Path) -> None:
    import dmb_coiled_sweep as sweep

    dmb_root = tmp_path / "dmb"
    tdir = dmb_root / "tasks" / "demo-task"
    tdir.mkdir(parents=True)
    (tdir / "instruction.md").write_text("# Demo instruction for open collaboration dry-run\n", encoding="utf-8")
    out_root = tmp_path / "sweeps"
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=sk-ant-demo\nOPENAI_API_KEY=sk-oai-demo\n", encoding="utf-8")

    # Launch dry-run with NO --budget-scope and NO --cap-usd-per-vm succeeds cleanly
    rc = sweep.main([
        "launch",
        "--sweep", "open-collab",
        "--tasks", "demo-task",
        "--tree", str(REPO_ROOT),
        "--dmb-root", str(dmb_root),
        "--tasks-dir", str(dmb_root / "tasks"),
        "--out-root", str(out_root),
        "--env-file", str(env_file),
        "--dry-run",
    ])
    assert rc == 0

    cmd = sweep.build_vm_job_command(
        cluster_prefix="dmb-demo-task",
        job_id="demo-1234",
        task_id="demo-task",
        staged_dir=tmp_path / "staged",
        vm_job_out=tmp_path / "vm_out",
        store_prefix="outputs/dmb/open-collab/demo-1234",
        cpu=16,
        memory="64 GiB",
        pin_vm_type="Standard_D16s_v5",
        cap_usd=None,
        budget_scope="",
        max_hours=6.0,
        mode="deep",
        builder_model="claude-fable-5-2",
        critic_model="gpt-rosalind-astra",
        critic_fallback_model="gpt-6.2-sol-healthcare",
        run_deadline_s=18000,
        secret_env_names=["OPENAI_API_KEY"],
    )
    assert "--cap-usd" not in cmd
    assert "--budget-scope" not in cmd


def test_567_supervisor_reads_gh_token_from_env_without_keychain() -> None:
    import supervisor

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        return mock.MagicMock(returncode=0, stdout="")

    a = mock.MagicMock(name="sv-collab", cap_usd=None, max_hours=4.0, budget_scope=None, account="acct1", every=60)
    a.name = "sv-collab"
    with mock.patch.dict(os.environ, {"GH_TOKEN": "ghp_test_token_123456"}, clear=False), \
            mock.patch.object(supervisor.subprocess, "run", _fake_run):
        rc = supervisor.cmd_start(a)
    assert rc == 0
    assert len(seen_cmds) == 2
    assert not any("security" in c[0] for c in seen_cmds)
    assert "--secret-env" in seen_cmds[1] and "GH_TOKEN" in seen_cmds[1]
    assert "--cap-usd" not in seen_cmds[0] and "--cap-usd" not in seen_cmds[1]


def test_567_pr568_codex_p1_wait_liveness_unreadable_scopes_and_invalid_caps(tmp_path: Path) -> None:
    """PR #568 Codex review regressions: wait liveness guard, unreadable budget_scopes.yaml fallback, invalid caps."""
    import budget
    import vm_job

    # 1. P1: wait --cap-usd MUST NOT fall through to attach_existing if cluster liveness could not be confirmed 3x
    alerts: list[dict] = []
    ns_w = mock.MagicMock(job_id="j_live", cap_usd=10.0, budget_scope=None)
    with mock.patch.object(vm_job, "_clusters", side_effect=RuntimeError("listing timeout")), \
            mock.patch.object(vm_job.time, "sleep", lambda _s: None), \
            mock.patch.object(budget, "alert", lambda k, **f: alerts.append({"kind": k, **f}) or {}):
        with pytest.raises(vm_job._CapRefused, match="without attaching"):
            vm_job._wait_gate(ns_w, "any-cluster", 777, str(tmp_path), [])
    assert [a["kind"] for a in alerts] == ["cost_unreadable"]

    # 2. P2: unreadable optional budget_scopes.yaml never blocks _budget_gate when --cap-usd is set
    ns_b = mock.MagicMock(cap_usd=25.0, budget_scope=None)
    with mock.patch.object(budget, "scope_for_name", side_effect=budget.BudgetError("corrupt scopes yaml")), \
            mock.patch.object(budget, "job_meter", lambda s: (lambda cid: 1.5)):
        meter = vm_job._budget_gate(ns_b, "any-cluster", meter=True)
    assert callable(meter) and meter(1) == 1.5

    # 3. P2: invalid caps (0, -5, nan, inf) never raise uncaught BudgetError or build bogus far_over_cap meters
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        ok_b, msg_b = budget.launch_budget_ok(cap_usd=bad, name="c")
        assert ok_b is True and "disabled" in msg_b.lower()
        assert vm_job._budget_gate(mock.MagicMock(cap_usd=bad, budget_scope=None), "c", meter=True) is None
    for raw in ("0", "-5", "nan", "inf"):
        with pytest.raises(SystemExit):
            vm_job.main(["run", "c", "j", "--store", "outputs/x", "--cap-usd", raw, "--", "true"])

