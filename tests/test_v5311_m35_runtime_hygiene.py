"""M3.5 PR C tests: active-v5 provider subprocess env (#633), local-data rejection (#634), and default repair deadline."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from v3.lib.research_builder import (
    check_v5_unsupported_flags,
    resolve_v5_workflow_tuning,
)
import v3.v5_cli as v5_cli
import v3.v5_stage1 as v5_stage1
from v3.v5_stage1 import provider_subprocess_env


def test_pr_c_provider_subprocess_env_sets_bg_disable_and_prepends_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#633: provider_subprocess_env disables Claude background tasks and prepends REPO_ROOT without clobbering PYTHONPATH."""
    repo_root = str(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", f"/custom/first{os.pathsep}{repo_root}{os.pathsep}/custom/last")
    src = {"TMPDIR": str(tmp_path), "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "0"}
    env = provider_subprocess_env(src)

    assert src["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "0"  # input dict not mutated
    assert env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
    assert env["TMPDIR"] == str(tmp_path)
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts == [repo_root, "/custom/first", "/custom/last"]

    # End-to-end subprocess from an external working directory can import v3 cleanly.
    ext_cwd = tmp_path / "external_study"
    ext_cwd.mkdir()
    sub_env = {**os.environ, **provider_subprocess_env()}
    cp = subprocess.run(
        [sys.executable, "-c", "import v3.posterior_io, v3.host_runner; print('OK')"],
        cwd=str(ext_cwd), env=sub_env, capture_output=True, text=True, check=True,
    )
    assert cp.stdout.strip() == "OK"


def test_pr_c_v5_cli_and_stage1_propagate_provider_env_and_cleanroom_stays_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both v5_cli builder/critic/publisher funnel and Stage-1 acquisition propagate #633 env; cleanroom does not."""
    repo_root = str(Path(__file__).resolve().parents[1])
    seen_envs: list[dict[str, str]] = []

    def _fake_adapter(prompt, *, model, cwd, log_path, read_only=False, extra_env=None, **kw):
        seen_envs.append(dict(extra_env or {}))
        return {"rc": 0, "timed_out": False, "final_text": "[]"}

    import v3.adapters.claude_cli as claude_cli_mod

    monkeypatch.setattr(claude_cli_mod, "run_claude", _fake_adapter)
    monkeypatch.setattr(v5_cli, "_reap_ok", lambda *a, **kw: True)
    monkeypatch.setattr(v5_stage1, "_reap_ok", lambda *a, **kw: True)
    monkeypatch.setattr(v5_stage1, "_check_stage1_cli_result", lambda res, stg, lp, ok_q=True: res)

    args = SimpleNamespace(
        builder="claude", builder_model="claude-opus-5-6",
        critic="openai_api", critic_model="gpt-6.2-sol-healthcare",
        idle_timeout=60, max_budget_usd=None,
    )
    v5_cli._run_cancellable_builder(
        args, "prompt", tmp_path, (tmp_path / "cfg", tmp_path / "b.jsonl"), {"extra_env": {}}, None
    )
    acq = v5_stage1.make_stage1_acquire_fn(args, tmp_path / "vault", tmp_path / "state")
    acq("stage1 prompt", tmp_path / "staging")

    assert len(seen_envs) == 2
    for env in seen_envs:
        assert env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
        assert env["PYTHONPATH"].split(os.pathsep)[0] == repo_root

    # Cleanroom does not reference provider_subprocess_env or CLAUDE_CODE_DISABLE_BACKGROUND_TASKS.
    cr_src = (Path(__file__).resolve().parents[1] / "v3" / "host_cleanroom.py").read_text(encoding="utf-8")
    assert "provider_subprocess_env" not in cr_src
    assert "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS" not in cr_src


def test_pr_c_check_v5_unsupported_flags_rejects_local_data_flags() -> None:
    """#634: --pipeline v5 rejects --local-data-dir and --local-data-exclude-regex (incl. empty string) fail-closed."""
    ap = argparse.ArgumentParser()
    # Neither flag set -> passes cleanly.
    check_v5_unsupported_flags(SimpleNamespace(local_data_dir=None, local_data_exclude_regex=None), ap)

    for kw, flag_txt in (
        ({"local_data_dir": Path("/tmp/some_local")}, "--local-data-dir"),
        ({"local_data_exclude_regex": "secret.*"}, "--local-data-exclude-regex"),
        ({"local_data_exclude_regex": ""}, "--local-data-exclude-regex"),
    ):
        ap_mock = argparse.ArgumentParser()
        ap_mock.error = lambda msg: (_ for _ in ()).throw(ValueError(msg))  # type: ignore[method-assign]
        with pytest.raises(ValueError, match=flag_txt):
            check_v5_unsupported_flags(SimpleNamespace(**kw), ap_mock)


def test_pr_c_critic_repair_deadline_precedence_cli_gt_spec_gt_default_2700() -> None:
    """resolve_v5_workflow_tuning enforces CLI > spec > 2700.0s default for critic_repair_deadline_s."""
    base_args = SimpleNamespace(v5_builder_harness="sprint", max_cal_repairs=None, v5_critic_repair_deadline=None)
    spec_none = SimpleNamespace(
        max_critic_repair_rounds=None, branch_deadline_s=None, post_unlock_grace_s=None, critic_repair_deadline_s=None
    )
    spec_900 = SimpleNamespace(
        max_critic_repair_rounds=None, branch_deadline_s=None, post_unlock_grace_s=None, critic_repair_deadline_s=900.0
    )
    cli_1500 = SimpleNamespace(v5_builder_harness="sprint", max_cal_repairs=None, v5_critic_repair_deadline=1500.0)

    assert resolve_v5_workflow_tuning(base_args, spec_none)["critic_repair_deadline_s"] == 2700.0
    assert resolve_v5_workflow_tuning(base_args, spec_900)["critic_repair_deadline_s"] == 900.0
    assert resolve_v5_workflow_tuning(cli_1500, spec_900)["critic_repair_deadline_s"] == 1500.0
