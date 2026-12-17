"""Security and wiring unit tests for v3/lib/__init__.py, CLI, Orchestrator, Verifier, and Cloud launchers."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cloud"))

import dmb_coiled_sweep as sweep  # noqa: E402
import dmb_vm_entrypoint as vm_ep  # noqa: E402
from v3 import cli as v3_cli  # noqa: E402
from v3 import verifier  # noqa: E402
from v3._verifier import common as verifier_common  # noqa: E402
from v3._verifier import repro as verifier_repro  # noqa: E402
from v3.lib.acquire_cache import DEFAULT_CACHE_DIR  # noqa: E402
from v3.orchestrator import V3Config, V3Orchestrator  # noqa: E402


# ---------------------------------------------------------------------------
# 1. PEP 562 lazy v3/lib/__init__.py
# ---------------------------------------------------------------------------


def test_v3_lib_init_lazy_loading_and_exports() -> None:
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from v3.lib.acquire_cache import AcquireCache, make_cache_key\n"
        "for heavy in ('requests', 'numpy', 'scipy', 'pandas', 'matplotlib'):\n"
        "    assert heavy not in sys.modules, f'eagerly imported {heavy}'\n"
        "import v3.lib as vlib\n"
        "for sym in vlib.__all__:\n"
        "    assert hasattr(vlib, sym), f'missing {sym}'\n"
        "print('LAZY_OK')\n"
    )
    cp = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert "LAZY_OK" in cp.stdout


# ---------------------------------------------------------------------------
# 2. v3/cli.py pre-resolve symlink, overlap, prepared-intake, and regex checks
# ---------------------------------------------------------------------------


def test_cli_validates_cache_dir_and_local_data_dir_fail_fast(tmp_path: Path) -> None:
    instr = tmp_path / "instruction.md"
    instr.write_text("# Commission\nAnalyze baseline vs intervention.\n", encoding="utf-8")
    app_dir = tmp_path / "app"
    log_dir = tmp_path / "logs"
    state_dir = tmp_path / "state"
    valid_cache = tmp_path / "shared_cache"
    valid_local = tmp_path / "local_data"
    valid_local.mkdir()

    real_target = tmp_path / "real_target"
    real_target.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_target)

    # 1. Symlink --acquire-cache-dir rejected before .resolve()
    with pytest.raises(SystemExit):
        v3_cli.main(["--instruction-file", str(instr), "--app-dir", str(app_dir), "--acquire-cache-dir", str(sym_dir)])

    # 2. --acquire-cache-dir equal to or inside app_dir / log_dir / state_dir rejected
    for bad_cache in (app_dir, app_dir / "cache", log_dir, log_dir / "cache", state_dir, state_dir / "cache"):
        with pytest.raises(SystemExit):
            v3_cli.main([
                "--instruction-file", str(instr),
                "--app-dir", str(app_dir),
                "--log-dir", str(log_dir),
                "--state-dir", str(state_dir),
                "--acquire-cache-dir", str(bad_cache),
            ])

    # 3. Symlink, missing, non-dir, prepared-intake combo, or overlapping --local-data-dir rejected
    not_a_dir = tmp_path / "plain_file.csv"
    not_a_dir.write_text("a,b\n1,2\n", encoding="utf-8")
    (app_dir / "data_collected" / "nested").mkdir(parents=True)
    (app_dir / "inside_app").mkdir(parents=True)

    for bad_local_args in (
        ["--local-data-dir", str(sym_dir)],
        ["--local-data-dir", str(tmp_path / "does_not_exist")],
        ["--local-data-dir", str(not_a_dir)],
        ["--prepared-intake", "--state-dir", str(state_dir), "--local-data-dir", str(valid_local)],
        ["--local-data-dir", str(app_dir)],
        ["--local-data-dir", str(app_dir / "data_collected")],
        ["--local-data-dir", str(app_dir / "data_collected" / "nested")],
        ["--local-data-dir", str(app_dir / "inside_app")],
        ["--local-data-dir", str(tmp_path)],  # parent of app_dir / data_collected
    ):
        with pytest.raises(SystemExit):
            v3_cli.main(["--instruction-file", str(instr), "--app-dir", str(app_dir), *bad_local_args])

    # 4. Invalid --local-data-exclude-regex fails fast
    with pytest.raises(SystemExit):
        v3_cli.main([
            "--instruction-file", str(instr),
            "--app-dir", str(app_dir),
            "--local-data-dir", str(valid_local),
            "--local-data-exclude-regex", "[unclosed",
        ])

    # 5. Valid flags pass cleanly and forward --local-data-exclude-regex
    captured: list[V3Config] = []

    class _DummyOrch:
        def __init__(self, cfg: V3Config) -> None:
            captured.append(cfg)

        def run(self, instruction: str) -> dict[str, Any]:
            return {
                "status": "completed", "total_cost_usd": 0.0, "builder_cost_usd": 0.0,
                "critic_cost_usd": 0.0, "total_seconds": 0.1, "verify_ok": True,
                "stage5_pub_brief_ok": True, "stage5_pub_brief_bytes": 100,
            }

    with mock.patch.object(v3_cli, "V3Orchestrator", _DummyOrch):
        rc = v3_cli.main([
            "--instruction-file", str(instr),
            "--app-dir", str(app_dir),
            "--log-dir", str(log_dir),
            "--state-dir", str(state_dir),
            "--acquire-cache-dir", str(valid_cache),
            "--local-data-dir", str(valid_local),
            "--local-data-exclude-regex", r"restricted_cohort|secret_study",
        ])
    assert rc == 0
    assert captured[-1].acquire_cache_dir == valid_cache.resolve()
    assert captured[-1].local_data_dir == valid_local.resolve()
    assert captured[-1].local_data_exclude_regex == r"restricted_cohort|secret_study"


# ---------------------------------------------------------------------------
# 3. v3/orchestrator.py cache scrubbing, critic locking, forbidden_roots, blinding
# ---------------------------------------------------------------------------


def test_orchestrator_cache_scrubbing_outside_stage1_and_critics(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    log_dir = tmp_path / "logs"
    state_dir = tmp_path / "state"
    cache_dir = tmp_path / "cache"

    # Reject symlink or inside-workspace acquire_cache_dir in V3Orchestrator
    sym_cache = tmp_path / "sym_cache"
    cache_dir.mkdir()
    sym_cache.symlink_to(cache_dir)
    with pytest.raises(ValueError, match="symlink"):
        V3Orchestrator(V3Config(app_dir=app_dir, log_dir=log_dir, state_dir=state_dir, acquire_cache_dir=sym_cache))
    with pytest.raises(ValueError, match="protected"):
        V3Orchestrator(V3Config(app_dir=app_dir, log_dir=log_dir, state_dir=state_dir, acquire_cache_dir=app_dir / "c"))

    critic_envs: dict[str, dict[str, str]] = {}

    def _critic(*, tag: str, prompt: str, images: list[str], timeout_s: Any, budget: float, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        critic_envs[tag] = dict(extra_env or {})
        return {"rc": 0, "cost_usd": 0.01, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

    orch = V3Orchestrator(
        V3Config(
            app_dir=app_dir,
            log_dir=log_dir,
            state_dir=state_dir,
            acquire_cache_mode="readonly",
            acquire_cache_dir=cache_dir,
        ),
        critic_runner=_critic,
    )

    # Unsealed Stage 1 / Stage 1.25 receives cache settings + forbidden dirs
    for s1_tag in ("stage1_acquire_eda", "stage125_data_topup"):
        env_s1 = orch._acquire_cache_stage_env(s1_tag)
        assert env_s1["MA_ACQUIRE_CACHE"] == "readonly"
        assert env_s1["MA_ACQUIRE_CACHE_DIR"] == str(cache_dir.resolve())
        forb_parts = env_s1["MA_ACQUIRE_FORBIDDEN_DIRS"].split(os.pathsep)
        assert str(app_dir.resolve()) in forb_parts
        assert str(log_dir.resolve()) in forb_parts
        assert str(state_dir.resolve()) in forb_parts

    # Non-Stage-1 stages MUST scrub cache env (never return {}!)
    for non_s1_tag in ("stage15_physics_memo", "stage2a_model_calibrate", "stage2b_policy_report", "stage3_verify_repair_1", "stage5_publish_imrad"):
        env_other = orch._acquire_cache_stage_env(non_s1_tag)
        assert env_other == {
            "MA_ACQUIRE_CACHE": "off",
            "MA_ACQUIRE_CACHE_LOCKED": "1",
            "MA_ACQUIRE_CACHE_DIR": "",
            "MA_ACQUIRE_BLOB_ACCOUNT": "",
            "MA_ACQUIRE_BLOB_PREFIX": "",
        }

    # Sealed state ALWAYS sets V3_SEAL_ACTIVE=1 and locks even stage1_
    orch._seal_active = True
    env_sealed = orch._acquire_cache_stage_env("stage1_acquire_eda")
    assert env_sealed == {
        "MA_ACQUIRE_CACHE": "off",
        "MA_ACQUIRE_CACHE_LOCKED": "1",
        "V3_SEAL_ACTIVE": "1",
        "MA_ACQUIRE_CACHE_DIR": "",
        "MA_ACQUIRE_BLOB_ACCOUNT": "",
        "MA_ACQUIRE_BLOB_PREFIX": "",
    }

    # Critics ALWAYS receive locked cache env (both unsealed AND sealed) + v4.5.3 run process token (#538)
    orch._seal_active = False
    orch._call_critic("stage125_data_sufficiency_critic", "audit", budget=1.0)
    crit_env_s125 = critic_envs["stage125_data_sufficiency_critic"]
    assert crit_env_s125.get("_V3_RUN_PROC_TOKEN", "").startswith("v3run_")
    assert {k: v for k, v in crit_env_s125.items() if k != "_V3_RUN_PROC_TOKEN"} == {
        "MA_ACQUIRE_CACHE": "off",
        "MA_ACQUIRE_CACHE_LOCKED": "1",
        "MA_ACQUIRE_CACHE_DIR": "",
        "MA_ACQUIRE_BLOB_ACCOUNT": "",
        "MA_ACQUIRE_BLOB_PREFIX": "",
    }
    orch._seal_active = True
    orch._call_critic("stage2a_visual_cal_critic", "audit", budget=1.0)
    assert critic_envs["stage2a_visual_cal_critic"]["MA_ACQUIRE_CACHE"] == "off"
    assert critic_envs["stage2a_visual_cal_critic"]["MA_ACQUIRE_CACHE_LOCKED"] == "1"
    assert critic_envs["stage2a_visual_cal_critic"]["V3_SEAL_ACTIVE"] == "1"


def test_orchestrator_forbidden_roots_includes_local_and_cache_dirs(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    log_dir = tmp_path / "logs"
    state_dir = tmp_path / "state"
    local_dir = tmp_path / "local_inputs"
    cache_dir = tmp_path / "cache_dir"
    local_dir.mkdir()
    cache_dir.mkdir()

    orch = V3Orchestrator(
        V3Config(
            app_dir=app_dir,
            log_dir=log_dir,
            state_dir=state_dir,
            local_data_dir=local_dir,
            acquire_cache_dir=cache_dir,
        )
    )
    seen_forbidden: list[Path] = []

    def _fake_verify(app_d: Path, **kwargs: Any) -> dict[str, Any]:
        seen_forbidden.extend(kwargs.get("forbidden_roots") or [])
        return {"ok": True, "hard_failures": [], "warnings": [], "metrics": {}}

    with mock.patch.object(verifier, "verify_workspace", _fake_verify):
        orch._run_verify(stage="cal")

    for expected in (state_dir.resolve(), local_dir.resolve(), cache_dir.resolve(), DEFAULT_CACHE_DIR.resolve()):
        assert expected in seen_forbidden


def test_orchestrator_local_data_dir_blinding_deferral_and_overlap_rejection(tmp_path: Path) -> None:
    # 1. Fail fast if prepared_intake + local_data_dir are combined
    local_dir = tmp_path / "local_data"
    local_dir.mkdir()
    (local_dir / "public_series.csv").write_text("year,val\n2019,10\n", encoding="utf-8")
    (local_dir / "restricted_study.csv").write_text("year,val\n2019,99\n", encoding="utf-8")

    orch_pi = V3Orchestrator(
        V3Config(
            app_dir=tmp_path / "app_pi",
            log_dir=tmp_path / "logs_pi",
            state_dir=tmp_path / "state_pi",
            prepared_intake=True,
            local_data_dir=local_dir,
        )
    )
    with pytest.raises(ValueError, match="prepared_intake"):
        orch_pi.run("Commission.")

    # 2. Overlap / symlink validation in _validate_local_data_dir
    app_chk = tmp_path / "app_chk"
    (app_chk / "data_collected").mkdir(parents=True)
    sym_local = tmp_path / "sym_local"
    sym_local.symlink_to(local_dir)
    for bad in (sym_local, tmp_path / "missing_dir", app_chk, app_chk / "data_collected", tmp_path):
        with pytest.raises(ValueError):
            V3Orchestrator._validate_local_data_dir(bad, app_dir=app_chk)

    # 3. Blinding clause WITHOUT explicit exclusions -> defers pre-Stage-1 auto-ingest and notifies s1_prompt
    app_blind = tmp_path / "app_blind"
    seen_s1_prompt: list[str] = []

    def _builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: Any) -> dict[str, Any]:
        if tag == "stage1_acquire_eda":
            seen_s1_prompt.append(prompt)
        return {"rc": 0, "cost_usd": 0.01, "final_text": "ok"}

    def _critic(*, tag: str, prompt: str, images: list[str], timeout_s: Any, budget: float) -> dict[str, Any]:
        return {"rc": 0, "cost_usd": 0.01, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

    def _verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
        return {"ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {"primary_wape": 0.1}}

    orch_blind = V3Orchestrator(
        V3Config(
            app_dir=app_blind,
            log_dir=tmp_path / "logs_blind",
            mode="standard",
            consortium_boxloop=False,
            enable_holdout_seal=False,
            enable_stage125_gate=False,
            local_data_dir=local_dir,
            allow_unreviewed_publish=True,
        ),
        builder_runner=_builder,
        critic_runner=_critic,
        verify_runner=_verify,
    )
    orch_blind.run("Evaluate policy. Blinded protocol: do not consult restricted_study outputs.")
    assert not (app_blind / "data_collected" / "local_inputs").exists()
    assert seen_s1_prompt and "ingest_local_data" in seen_s1_prompt[0]
    assert str(local_dir.resolve()) in seen_s1_prompt[0]

    # 4. Blinding clause WITH explicit local_data_exclude_regex -> ingests BEFORE Stage 1 filtering blocked files!
    app_filt = tmp_path / "app_filt"
    orch_filt = V3Orchestrator(
        V3Config(
            app_dir=app_filt,
            log_dir=tmp_path / "logs_filt",
            mode="standard",
            consortium_boxloop=False,
            enable_holdout_seal=False,
            enable_stage125_gate=False,
            local_data_dir=local_dir,
            local_data_exclude_regex=r"restricted_study",
            allow_unreviewed_publish=True,
        ),
        builder_runner=_builder,
        critic_runner=_critic,
        verify_runner=_verify,
    )
    orch_filt.run("Evaluate policy. Blinded protocol: exclude restricted_study.")
    assert (app_filt / "data_collected" / "local_inputs" / "public_series.csv").is_file()
    assert not (app_filt / "data_collected" / "local_inputs" / "restricted_study.csv").exists()


# ---------------------------------------------------------------------------
# 4. Verifier local:// provenance & clean-room repro cache lock
# ---------------------------------------------------------------------------


def test_verifier_accepts_valid_local_scheme_and_rejects_traversal(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    data_dir = app_dir / "data_collected"
    (data_dir / "local_inputs").mkdir(parents=True)

    valid_bytes = b"year,cases\n2020,42\n"
    (data_dir / "local_inputs" / "hospital_panel.csv").write_bytes(valid_bytes)
    bad1_bytes = b"a,b\n1,2\n"
    (data_dir / "bad_trav.csv").write_bytes(bad1_bytes)
    bad2_bytes = b"a,b\n3,4\n"
    (data_dir / "bad_abs.csv").write_bytes(bad2_bytes)
    bad3_bytes = b"a,b\n5,6\n"
    (data_dir / "bad_empty.csv").write_bytes(bad3_bytes)

    manifest = {
        "files": [
            {
                "filename": "local_inputs/hospital_panel.csv",
                "source": "Local Institutional Dataset",
                "source_url": "local://survey/hospital_panel.csv",
                "sha256": hashlib.sha256(valid_bytes).hexdigest(),
            },
            {
                "filename": "bad_trav.csv",
                "source": "Bad Local",
                "source_url": "local://../escape.csv",
                "sha256": hashlib.sha256(bad1_bytes).hexdigest(),
            },
            {
                "filename": "bad_abs.csv",
                "source": "Bad Local",
                "source_url": "local:///etc/passwd",
                "sha256": hashlib.sha256(bad2_bytes).hexdigest(),
            },
            {
                "filename": "bad_empty.csv",
                "source": "Bad Local",
                "source_url": "local://",
                "sha256": hashlib.sha256(bad3_bytes).hexdigest(),
            },
        ]
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    hard: list[str] = []
    verified, url_files, urls, err = verifier_common._verify_manifest_files(app_dir, hard=hard)
    assert err is None and not hard
    assert len(verified) == 4
    assert url_files == {"local_inputs/hospital_panel.csv"}
    assert urls == {"local://survey/hospital_panel.csv"}


def test_repro_cleanroom_env_locks_acquire_cache(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    tmp_root = tmp_path / "cleanroom"
    tmp_model = tmp_root / "model"
    tmp_data = tmp_root / "data_collected"
    tmp_out = tmp_root / "output"
    for d in (app_dir, tmp_model, tmp_data, tmp_out):
        d.mkdir(parents=True)

    env = verifier_repro._build_cleanroom_env(app_dir, tmp_root, tmp_model, tmp_data, tmp_out)
    assert env["MA_ACQUIRE_CACHE"] == "off"
    assert env["MA_ACQUIRE_CACHE_LOCKED"] == "1"
    assert env["MA_ACQUIRE_CACHE_DIR"] == ""
    assert env["MA_ACQUIRE_BLOB_ACCOUNT"] == ""
    assert env["MA_ACQUIRE_BLOB_PREFIX"] == ""


# ---------------------------------------------------------------------------
# 5. Cloud VM entrypoint & Coiled sweep launcher wiring
# ---------------------------------------------------------------------------


def test_dmb_vm_entrypoint_skips_cache_env_for_bare_and_installs_pdf_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instr = tmp_path / "instruction.md"
    instr.write_text("# Policy Study\nCompare baseline vs intervention.\n", encoding="utf-8")

    # 1. configure_acquire_cache_env must do nothing when agent == bare
    bare_args = vm_ep.parse_args([
        "--agent", "bare",
        "--instruction-file", str(instr),
        "--task-id", "synthetic-task",
        "--acquire-cache-mode", "readwrite",
        "--acquire-cache-blob-prefix", "cache/shared",
    ])
    env_bare: dict[str, str] = {"MA_STORAGE_ACCOUNT": "acctdemo123"}
    vm_ep.configure_acquire_cache_env(bare_args, env_bare)
    assert "MA_ACQUIRE_CACHE" not in env_bare
    assert "MA_ACQUIRE_BLOB_PREFIX" not in env_bare
    assert "MA_ACQUIRE_BLOB_ACCOUNT" not in env_bare

    # 2. main() with --agent bare scrubs inherited MA_ACQUIRE_* from subprocess env
    captured_bare_env: dict[str, str] = {}

    def _fake_subproc_run(cmd: list[str], **kwargs: Any) -> Any:
        captured_bare_env.update(kwargs.get("env") or {})
        return type("_CP", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    class _FakePopen:
        pid = 42424

        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            captured_bare_env.update(kwargs.get("env") or {})

        def wait(self, timeout: Any = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setenv("MA_ACQUIRE_CACHE", "readwrite")
    monkeypatch.setenv("MA_ACQUIRE_BLOB_ACCOUNT", "acctdemo123")
    monkeypatch.setenv("MA_ACQUIRE_BLOB_PREFIX", "cache/shared")
    with (
        mock.patch.object(vm_ep.subprocess, "run", _fake_subproc_run),
        mock.patch.object(vm_ep.subprocess, "Popen", _FakePopen),
    ):
        rc = vm_ep.main([
            "--agent", "bare",
            "--instruction-file", str(instr),
            "--task-id", "synthetic-task",
            "--job-out", str(tmp_path / "job_out"),
            "--state-dir", str(tmp_path / "state"),
            "--skip-cli-bootstrap",
        ])
    assert rc == 0
    for k in ("MA_ACQUIRE_CACHE", "MA_ACQUIRE_CACHE_DIR", "MA_ACQUIRE_BLOB_ACCOUNT", "MA_ACQUIRE_BLOB_PREFIX"):
        assert k not in captured_bare_env
    path_parts = captured_bare_env.get("PATH", "").split(os.pathsep)
    py_bin = os.path.dirname(os.path.abspath(sys.executable))
    assert py_bin in path_parts and path_parts.index(py_bin) < path_parts.index("/usr/local/bin")

    # 3. ensure_python_deps installs pdfplumber, pypdf & optional numba when missing (and degrades cleanly if numba fails)
    installed_pkgs: list[str] = []
    real_import = __import__

    def _fake_import(name: str, *a: Any, **kw: Any) -> Any:
        if name in ("pdfplumber", "pypdf", "numba"):
            raise ImportError(name)
        return real_import(name, *a, **kw)

    def _fake_pip_run(cmd: list[str], **kwargs: Any) -> Any:
        installed_pkgs.extend(cmd)
        return type("_CP", (), {"returncode": 0})()

    with mock.patch("builtins.__import__", side_effect=_fake_import), mock.patch.object(vm_ep.subprocess, "run", _fake_pip_run):
        vm_ep.ensure_python_deps()
    assert "pdfplumber" in installed_pkgs
    assert "pypdf" in installed_pkgs
    assert "numba" in installed_pkgs

    def _fake_pip_opt_fail(cmd: list[str], **kwargs: Any) -> Any:
        if "numba" in cmd:
            return type("_CP", (), {"returncode": 1})()
        return type("_CP", (), {"returncode": 0})()

    with mock.patch("builtins.__import__", side_effect=_fake_import), mock.patch.object(vm_ep.subprocess, "run", _fake_pip_opt_fail):
        vm_ep.ensure_python_deps()


def test_dmb_coiled_sweep_forwards_acquire_cache_flags(tmp_path: Path) -> None:
    parsed = sweep.parse_args([
        "launch",
        "--sweep", "s1",
        "--tasks", "task-a",
        "--acquire-cache-mode", "readonly",
        "--acquire-cache-blob-prefix", "cache/acquire-v4",
    ])
    assert parsed.acquire_cache_mode == "readonly"
    assert parsed.acquire_cache_blob_prefix == "cache/acquire-v4"

    cmd_v3 = sweep.build_vm_job_command(
        cluster_prefix="ev-dmb-demo",
        job_id="demo-1234",
        task_id="task-a",
        staged_dir=tmp_path / "staged",
        vm_job_out=tmp_path / "out",
        store_prefix="outputs/dmb/s1/demo-1234",
        cpu=8,
        memory="32 GiB",
        pin_vm_type=None,
        cap_usd=10.0,
        budget_scope="ev",
        max_hours=4.0,
        mode="deep",
        builder_model="claude-fable-5-2",
        critic_model="gpt-rosalind-astra",
        critic_fallback_model="gpt-6.2-sol-healthcare",
        run_deadline_s=7200,
        secret_env_names=["OPENAI_API_KEY"],
        agent_mode="v3",
        acquire_cache_mode="readonly",
        acquire_cache_blob_prefix="cache/acquire-v4",
    )
    assert "--acquire-cache-mode" in cmd_v3
    assert cmd_v3[cmd_v3.index("--acquire-cache-mode") + 1] == "readonly"
    assert "--acquire-cache-blob-prefix" in cmd_v3
    assert cmd_v3[cmd_v3.index("--acquire-cache-blob-prefix") + 1] == "cache/acquire-v4"

    # Empty flags are omitted, and bare agent NEVER receives cache flags
    cmd_bare = sweep.build_vm_job_command(
        cluster_prefix="ev-bare-demo",
        job_id="bare-1234",
        task_id="task-a",
        staged_dir=tmp_path / "staged",
        vm_job_out=tmp_path / "out",
        store_prefix="outputs/dmb/s1/bare-1234",
        cpu=8,
        memory="32 GiB",
        pin_vm_type=None,
        cap_usd=10.0,
        budget_scope="ev",
        max_hours=4.0,
        mode="deep",
        builder_model="claude-fable-5-2",
        critic_model="gpt-rosalind-astra",
        critic_fallback_model="gpt-6.2-sol-healthcare",
        run_deadline_s=7200,
        secret_env_names=[],
        agent_mode="bare",
        acquire_cache_mode="readonly",
        acquire_cache_blob_prefix="cache/acquire-v4",
    )
    assert "--acquire-cache-mode" not in cmd_bare
    assert "--acquire-cache-blob-prefix" not in cmd_bare


def test_local_papers_and_datasets_stage1_inventory_and_cloud_upload(tmp_path: Path) -> None:
    """Verify Stage-1 prompt auto-inventory + Coiled payload bundling & VM forwarding for --local-data-dir & --instruction-file."""
    # 1. Stage-1 auto-inventory formatting (bounded at max_listed, clean KB/MB sizes)
    inv_empty = V3Orchestrator._format_local_inputs_inventory([])
    assert inv_empty == ""
    sample_ingested = [
        {"filename": "local_inputs/papers/trial_2025.pdf", "bytes": 2_200_000},
        {"filename": "local_inputs/data/surveillance.csv", "bytes": 18_432},
        {"filename": "local_inputs/notes.txt", "bytes": 512},
    ]
    inv = V3Orchestrator._format_local_inputs_inventory(sample_ingested, max_listed=2)
    assert "3 file(s)" in inv
    assert "`data_collected/local_inputs/papers/trial_2025.pdf` (2.1 MB)" in inv
    assert "`data_collected/local_inputs/data/surveillance.csv` (18.0 KB)" in inv
    assert "+1 more file(s)" in inv
    assert "extract_pdf_text_and_tables" in inv

    # 2. Orchestrator appends auto-inventory to Stage 1 prompt when --local-data-dir is auto-ingested
    local_dir = tmp_path / "my_papers_and_data"
    (local_dir / "papers").mkdir(parents=True)
    (local_dir / "papers" / "study_a.pdf").write_bytes(b"%PDF-1.4 fake pdf bytes")
    (local_dir / "counts.csv").write_text("year,cases\n2020,100\n2021,120\n", encoding="utf-8")
    (local_dir / ".hidden_secret").write_text("ignore me", encoding="utf-8")
    ext_file = tmp_path / "outside.txt"
    ext_file.write_text("outside", encoding="utf-8")
    (local_dir / "escape_link.txt").symlink_to(ext_file)

    captured_prompts: list[str] = []
    app_dir = tmp_path / "app"
    log_dir = tmp_path / "logs"
    state_dir = tmp_path / "state"
    orch = V3Orchestrator(
        V3Config(
            app_dir=app_dir,
            log_dir=log_dir,
            state_dir=state_dir,
            local_data_dir=local_dir,
            stop_after="intake",
            enable_stage125_gate=False,
            enable_holdout_seal=False,
        )
    )

    def _fake_call_builder(tag: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
        captured_prompts.append(prompt)
        (app_dir / "decision_contract.yaml").write_text("question: test\ncomparators: [A, B]\n", encoding="utf-8")
        (app_dir / "data_collected" / "data_forensics.md").write_text("# Forensics\n", encoding="utf-8")
        return {"rc": 0, "cost_usd": 0.1, "final_text": "done"}

    with mock.patch.object(orch, "_call_builder", side_effect=_fake_call_builder):
        orch.run("Evaluate policy A vs B using our internal surveillance data.")
    assert len(captured_prompts) == 1
    assert "User-Supplied Local Papers & Datasets (Pre-Ingested)" in captured_prompts[0]
    assert "local_inputs/papers/study_a.pdf" in captured_prompts[0]
    assert "local_inputs/counts.csv" in captured_prompts[0]
    assert ".hidden_secret" not in captured_prompts[0]
    assert "escape_link.txt" not in captured_prompts[0]

    # 3. Coiled payload staging bundles local_data_src cleanly (skipping dotfiles & symlinks) and rejects invalid combos
    fake_repo = tmp_path / "repo"
    (fake_repo / "cloud").mkdir(parents=True)
    (fake_repo / "scripts" / "lib").mkdir(parents=True)
    (fake_repo / "v3").mkdir(parents=True)
    (fake_repo / "v3" / "__init__.py").write_text("", encoding="utf-8")
    instr_p = tmp_path / "custom_commission.md"
    instr_p.write_text("# Custom Policy Commission\nCompare option A vs option B over 10 years.\n", encoding="utf-8")

    staged = sweep.stage_blinded_payload(
        repo_tree=fake_repo,
        instruction_path=instr_p,
        dest_dir=tmp_path / "staged_local",
        agent_mode="v3",
        local_data_src=local_dir,
    )
    assert (staged / ".dmb_payload" / "local_data" / "papers" / "study_a.pdf").is_file()
    assert (staged / ".dmb_payload" / "local_data" / "counts.csv").is_file()
    assert not (staged / ".dmb_payload" / "local_data" / ".hidden_secret").exists()
    assert not (staged / ".dmb_payload" / "local_data" / "escape_link.txt").exists()

    with pytest.raises(ValueError, match="cannot be used with agent_mode='bare'"):
        sweep.stage_blinded_payload(
            repo_tree=fake_repo, instruction_path=instr_p, dest_dir=tmp_path / "staged_bare",
            agent_mode="bare", local_data_src=local_dir,
        )

    # 4. build_vm_job_command & dmb_vm_entrypoint.build_v3_command forward --local-data-dir & regex cleanly
    cmd_cloud = sweep.build_vm_job_command(
        cluster_prefix="ev-dmb-custom",
        job_id="custom-1234",
        task_id="custom-commission",
        staged_dir=staged,
        vm_job_out=tmp_path / "out",
        store_prefix="outputs/dmb/s-custom/custom-1234",
        cpu=16,
        memory="64 GiB",
        pin_vm_type="Standard_D16s_v5",
        cap_usd=80.0,
        budget_scope="ev",
        max_hours=14.0,
        mode="deep",
        builder_model="claude-fable-5-2",
        critic_model="gpt-rosalind-astra",
        critic_fallback_model="gpt-6.2-sol-healthcare",
        run_deadline_s=46800,
        secret_env_names=["OPENAI_API_KEY"],
        local_data_rel_dir=".dmb_payload/local_data",
        local_data_exclude_regex="embargoed_trial",
    )
    assert cmd_cloud[cmd_cloud.index("--local-data-dir") + 1] == ".dmb_payload/local_data"
    assert cmd_cloud[cmd_cloud.index("--local-data-exclude-regex") + 1] == "embargoed_trial"

    ep_args = vm_ep.parse_args([
        "--instruction-file", str(instr_p),
        "--task-id", "custom-commission",
        "--local-data-dir", str(staged / ".dmb_payload" / "local_data"),
        "--local-data-exclude-regex", "embargoed_trial",
    ])
    v3_cmd = vm_ep.build_v3_command(ep_args, app_dir=tmp_path / "vm_app", log_dir=tmp_path / "vm_logs", state_dir=tmp_path / "vm_state")
    assert v3_cmd[v3_cmd.index("--local-data-dir") + 1] == str((staged / ".dmb_payload" / "local_data").resolve())
    assert v3_cmd[v3_cmd.index("--local-data-exclude-regex") + 1] == "embargoed_trial"

    # 5. Custom --instruction-file + --local-data-dir works end-to-end in sweep dry-run without needing --tasks
    parsed_custom = sweep.parse_args([
        "launch",
        "--sweep", "custom-test",
        "--instruction-file", str(instr_p),
        "--local-data-dir", str(local_dir),
        "--tree", str(fake_repo),
        "--out-root", str(tmp_path / "sweep_out"),
        "--dry-run",
    ])
    rc_dry = sweep.cmd_launch(parsed_custom)
    assert rc_dry == 0
    manifest_p = tmp_path / "sweep_out" / "custom-test" / "sweep_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(manifest["jobs"]) == 1
    jmeta = next(iter(manifest["jobs"].values()))
    assert jmeta["task_id"] == "custom-commission"
    assert jmeta["dataset_dir"] is None
    assert jmeta["local_data_src"] == str(local_dir.resolve())


def test_acquire_cache_default_prefix_container_preflight_telemetry_and_path_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify outputs/acquire-cache default, container preflight, ContainerNotFound warning, manifest/Stage-1 cache telemetry, and VM PATH precedence."""
    from v3.lib.acquire import EvidenceStore
    from v3.lib.acquire_cache import AcquireCache, DEFAULT_BLOB_PREFIX, check_blob_container, make_cache_key

    # 1. Default blob prefix is outputs/acquire-cache
    monkeypatch.delenv("MA_ACQUIRE_BLOB_PREFIX", raising=False)
    monkeypatch.delenv("MA_ACQUIRE_CACHE", raising=False)
    cache_default = AcquireCache(cache_dir=tmp_path / "l1_default")
    assert DEFAULT_BLOB_PREFIX == "outputs/acquire-cache"
    assert cache_default.blob_prefix == "outputs/acquire-cache"

    # 2. ContainerNotFound emits a single loud stderr warning & increments blob_errors; normal BlobNotFound stays silent
    class _MissingContainerBlobClient:
        def download_blob(self, timeout: int | None = None) -> Any:
            err = RuntimeError("The specified container does not exist. ErrorCode:ContainerNotFound")
            setattr(err, "error_code", "ContainerNotFound")
            raise err

    class _NormalMissBlobClient:
        def download_blob(self, timeout: int | None = None) -> Any:
            err = RuntimeError("The specified blob does not exist. ErrorCode:BlobNotFound")
            setattr(err, "error_code", "BlobNotFound")
            raise err

    class _FakeSvc:
        def __init__(self, *, container_exists: bool, blob_client_cls: Any) -> None:
            self._exists = container_exists
            self._cls = blob_client_cls

        def get_blob_client(self, container: str, name: str) -> Any:
            return self._cls()

        def get_container_client(self, container: str) -> Any:
            return type("_CC", (), {"exists": lambda _self: self._exists})()

    c_warn = AcquireCache(
        cache_dir=tmp_path / "l1_warn",
        mode="readonly",
        blob_account="modelingagentic",
        blob_prefix="acquire-cache/v1",
    )
    c_warn._blob_svc = _FakeSvc(container_exists=False, blob_client_cls=_MissingContainerBlobClient)
    k = make_cache_key("GET", "https://example.org/data.csv")
    assert c_warn.get(k) is None
    assert c_warn.get(k) is None
    err_txt = capsys.readouterr().err
    assert err_txt.count("[acquire-cache] WARNING:") == 1
    assert "outputs/acquire-cache" in err_txt
    assert c_warn.l2_health()["blob_errors"] == 2

    c_miss = AcquireCache(
        cache_dir=tmp_path / "l1_miss",
        mode="readonly",
        blob_account="modelingagentic",
        blob_prefix="outputs/acquire-cache",
    )
    c_miss._blob_svc = _FakeSvc(container_exists=True, blob_client_cls=_NormalMissBlobClient)
    assert c_miss.get(k) is None
    assert capsys.readouterr().err == ""
    assert c_miss.l2_health()["blob_errors"] == 0

    # 3. check_blob_container + sweep.validate_acquire_cache_blob_prefix preflight
    st_ok, _ = check_blob_container("modelingagentic", "outputs/acquire-cache", service=_FakeSvc(container_exists=True, blob_client_cls=_NormalMissBlobClient))
    assert st_ok == "ok"
    st_miss, detail_miss = check_blob_container("modelingagentic", "acquire-cache/v1", service=_FakeSvc(container_exists=False, blob_client_cls=_MissingContainerBlobClient))
    assert st_miss == "missing_container" and "outputs/acquire-cache" in detail_miss
    st_bad, _ = check_blob_container("modelingagentic", "noslash")
    assert st_bad == "invalid_prefix"

    with pytest.raises(SystemExit, match="<container>/<prefix>"):
        sweep.validate_acquire_cache_blob_prefix("noslash", "modelingagentic", check_remote=False)
    with pytest.raises(SystemExit, match="outputs/acquire-cache"):
        sweep.validate_acquire_cache_blob_prefix(
            "acquire-cache/v1",
            "modelingagentic",
            check_remote=True,
            service=_FakeSvc(container_exists=False, blob_client_cls=_MissingContainerBlobClient),
        )
    assert sweep.validate_acquire_cache_blob_prefix(
        "outputs/acquire-cache",
        "modelingagentic",
        check_remote=True,
        service=_FakeSvc(container_exists=True, blob_client_cls=_NormalMissBlobClient),
    ) == "outputs/acquire-cache"

    # 4. L1 + L2 cache hits record from_cache & cache_tier in manifest.json AND Stage-1 telemetry summary
    l2_store: dict[tuple[str, str], bytes] = {}
    url_l2 = "https://example.org/l2.csv"
    k_l2 = make_cache_key("GET", url_l2)
    payload_l2 = b"year,val\n2020,42\n"
    import hashlib as _hl
    import time as _tm
    meta_l2 = json.dumps({
        "sha256": _hl.sha256(payload_l2).hexdigest(),
        "bytes": len(payload_l2),
        "cached_at_epoch": _tm.time(),
        "cached_at_utc": "2026-12-15T00:00:00+00:00",
        "url": url_l2,
        "final_url": url_l2,
        "status_code": 200,
        "content_type": "text/csv",
        "headers": {},
        "from_wayback": False,
    }).encode("utf-8")
    l2_store[("outputs", f"acquire-cache/{k_l2[:2]}/{k_l2}.bin")] = payload_l2
    l2_store[("outputs", f"acquire-cache/{k_l2[:2]}/{k_l2}.meta.json")] = meta_l2

    class _MemBlobClient:
        def __init__(self, key_pair: tuple[str, str]) -> None:
            self._kp = key_pair

        def download_blob(self, timeout: int | None = None) -> Any:
            if self._kp not in l2_store:
                raise KeyError(self._kp)
            raw = l2_store[self._kp]
            return type("_DL", (), {"readall": lambda _self: raw})()

    class _MemBlobSvc:
        def get_blob_client(self, container: str, name: str) -> Any:
            return _MemBlobClient((container, name))

    app_dir = tmp_path / "app_tel"
    cache_tel = AcquireCache(
        cache_dir=tmp_path / "l1_tel",
        mode="readwrite",
        blob_account="modelingagentic",
        blob_prefix="outputs/acquire-cache",
    )
    cache_tel._blob_svc = _MemBlobSvc()
    store = EvidenceStore(app_dir / "data_collected", cache=cache_tel)
    # First fetch hits L2 Azure Blob and promotes to L1
    store.fetch_url(url_l2, "from_l2.csv", source="Test L2", description="L2 hit")
    # Second fetch hits local L1
    store.fetch_url(url_l2, "from_l1.csv", source="Test L1", description="L1 hit")

    man = json.loads((app_dir / "data_collected" / "manifest.json").read_text(encoding="utf-8"))
    by_fn = {f["filename"]: f for f in man["files"]}
    assert by_fn["from_l2.csv"]["from_cache"] is True
    assert by_fn["from_l2.csv"]["cache_tier"] == "l2_blob"
    assert by_fn["from_l1.csv"]["from_cache"] is True
    assert by_fn["from_l1.csv"]["cache_tier"] == "l1"

    orch = V3Orchestrator(V3Config(app_dir=app_dir, log_dir=tmp_path / "logs", state_dir=tmp_path / "state"))
    tel = orch._summarize_acquire_cache_telemetry()
    assert tel["http_calls"] == 2
    assert tel["l2_blob_hits"] == 1
    assert tel["l1_hits"] == 1
    assert tel["live_calls"] == 0
    assert tel["manifest_from_cache"] == 2
    assert tel["manifest_l2_blob"] == 1

    # 5. cmd_launch auto-defaults --acquire-cache-blob-prefix to outputs/acquire-cache when readonly/readwrite
    fake_repo = tmp_path / "fake_repo2"
    (fake_repo / "v3").mkdir(parents=True)
    (fake_repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
    instr_p = tmp_path / "study.md"
    instr_p.write_text("# Commission\nAnalyze primary surveillance trends carefully.\n", encoding="utf-8")
    parsed_def = sweep.parse_args([
        "launch",
        "--sweep", "def-cache",
        "--instruction-file", str(instr_p),
        "--tree", str(fake_repo),
        "--out-root", str(tmp_path / "sw_def"),
        "--acquire-cache-mode", "readonly",
        "--dry-run",
    ])
    captured_cmds: list[list[str]] = []
    orig_build = sweep.build_vm_job_command

    def _spy_build(*args: Any, **kwargs: Any) -> list[str]:
        cmd = orig_build(*args, **kwargs)
        captured_cmds.append(cmd)
        return cmd

    monkeypatch.setattr(sweep, "build_vm_job_command", _spy_build)
    assert sweep.cmd_launch(parsed_def) == 0
    assert captured_cmds and "--acquire-cache-blob-prefix" in captured_cmds[0]
    assert captured_cmds[0][captured_cmds[0].index("--acquire-cache-blob-prefix") + 1] == "outputs/acquire-cache"

    # 6. _prepend_bin_path moves existing entries to index 0 so /opt/coiled/env/bin always beats /usr/local/bin
    env_p = {"PATH": "/usr/local/bin:/opt/coiled/env/bin:/usr/bin"}
    vm_ep._prepend_bin_path(env_p, Path("/usr/local/bin"))
    vm_ep._prepend_bin_path(env_p, Path("/opt/coiled/env/bin"))
    vm_ep._prepend_bin_path(env_p, Path("/root/.local/bin"))
    assert env_p["PATH"].split(os.pathsep)[:3] == ["/root/.local/bin", "/opt/coiled/env/bin", "/usr/local/bin"]


# ---------------------------------------------------------------------------
# 6. Python 3.10 AST syntax check & zero-domain-literal guardrails
# ---------------------------------------------------------------------------


def test_python310_ast_and_zero_domain_literals_wiring() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    checked = (
        "v3/lib/__init__.py",
        "v3/lib/acquire.py",
        "v3/lib/acquire_sources.py",
        "v3/lib/acquire_cache.py",
        "scripts/seed_acquire_cache.py",
        "v3/cli.py",
        "v3/orchestrator.py",
        "v3/_verifier/common.py",
        "v3/_verifier/repro.py",
        "cloud/dmb_vm_entrypoint.py",
        "cloud/dmb_coiled_sweep.py",
        "tests/test_v4_acquire_wiring.py",
    )
    for rel in checked:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))
        if rel != "tests/test_v4_acquire_wiring.py":
            m = forbidden.search(src)
            assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"
