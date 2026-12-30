#!/usr/bin/env python3
"""Offline self-tests for Stage-0 Coiled DMB parallel runner (`cloud/dmb_coiled_sweep.py` & `dmb_vm_entrypoint.py`).

Runs strictly under `cloud/no_cloud.py::refusing()` so zero real Coiled or Azure API calls can ever occur.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
CLOUD_DIR = REPO / "cloud"
for p in (str(REPO), str(CLOUD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dmb_coiled_sweep as sweep  # noqa: E402
import dmb_vm_entrypoint as vm_ep  # noqa: E402
import no_cloud  # noqa: E402
import vm_job  # noqa: E402


def test_secret_env_allowlist_and_refusal() -> None:
    for key in ("GH_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        assert key in vm_job.SECRET_ENV_ALLOWED, f"{key} missing from SECRET_ENV_ALLOWED"
    with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret-123", "ANTHROPIC_AUTH_TOKEN": "gw-tok-456"}, clear=False):
        got = vm_job.secret_env(["OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN"])
        assert got == {"OPENAI_API_KEY": "sk-test-secret-123", "ANTHROPIC_AUTH_TOKEN": "gw-tok-456"}
    try:
        vm_job.secret_env(["AWS_SECRET_ACCESS_KEY"])
        raise AssertionError("unlisted secret must be refused")
    except SystemExit as exc:
        assert "allow-list" in str(exc)


def test_strict_blinding_payload_staging_and_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_repo = root / "repo"
        (fake_repo / "v3").mkdir(parents=True)
        (fake_repo / "cloud").mkdir(parents=True)
        (fake_repo / "evals").mkdir(parents=True)
        (fake_repo / "data").mkdir(parents=True)
        (fake_repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
        (fake_repo / ".env").write_text("ANTHROPIC_API_KEY=secret\n", encoding="utf-8")
        (fake_repo / "evals" / "secret.txt").write_text("hidden\n", encoding="utf-8")

        fake_task = root / "tasks" / "tier3-demo-2026"
        (fake_task / "tests").mkdir(parents=True)
        (fake_task / "instruction.md").write_text("# Policy Modeling Commission\nEvaluate strategies A vs B.\n", encoding="utf-8")
        (fake_task / "tests" / "problem_anatomy.yaml").write_text("secret: true\n", encoding="utf-8")
        (fake_task / "tests" / "dossier.yaml").write_text("human_truth: 42\n", encoding="utf-8")

        staged = sweep.stage_blinded_payload(
            repo_tree=fake_repo,
            instruction_path=fake_task / "instruction.md",
            dest_dir=root / "staged",
        )
        assert (staged / ".dmb_payload" / "instruction.md").is_file()
        assert (staged / "main.py").is_file()
        assert not (staged / ".env").exists(), ".env must never be staged into VM payload"
        assert not (staged / "evals").exists(), "evals/ must never be staged"
        assert not (staged / "data").exists(), "repo data/ must never be staged"
        assert not (staged / ".dmb_payload" / "tests").exists()

        # Inject forbidden truth file and confirm fail-closed blinding guard catches it
        (staged / ".dmb_payload" / "dossier.yaml").write_text("leak: 1\n", encoding="utf-8")
        try:
            sweep.assert_payload_blinded(staged)
            raise AssertionError("forbidden dossier.yaml must trigger BLINDING VIOLATION")
        except RuntimeError as exc:
            assert "BLINDING VIOLATION" in str(exc)


def test_vm_job_command_construction_and_dry_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dmb_root = root / "dmb"
        tdir = dmb_root / "tasks_e2e_v2_postcutoff_2026" / "tier3-pertussis-sweden-dynamics-2026"
        (tdir / "tests").mkdir(parents=True)
        (tdir / "instruction.md").write_text("# Sweden Pertussis Commission\nModel pertussis schedules.\n", encoding="utf-8")
        (tdir / "tests" / "problem_anatomy.yaml").write_text("secret: true\n", encoding="utf-8")

        out_root = root / "out"
        env_file = root / ".env"
        env_file.write_text("ANTHROPIC_API_KEY=sk-ant-demo\nOPENAI_API_KEY=sk-oai-demo\n", encoding="utf-8")

        rc = sweep.main([
            "launch",
            "--sweep", "v37-canary",
            "--tasks", "tier3-pertussis-sweden-dynamics-2026",
            "--tree", str(REPO),
            "--dmb-root", str(dmb_root),
            "--out-root", str(out_root),
            "--env-file", str(env_file),
            "--cpu", "16",
            "--memory", "64 GiB",
            "--pin-vm-type", "Standard_D16s_v5",
            "--budget-scope", "ev",
            "--cap-usd-per-vm", "25",
            "--dry-run",
        ])
        assert rc == 0
        mpath = out_root / "v37-canary" / "sweep_manifest.json"
        doc = json.loads(mpath.read_text(encoding="utf-8"))
        assert doc["budget_scope"] == "ev"
        assert doc["vm_spec"]["pin_vm_type"] == "Standard_D16s_v5"
        assert len(doc["jobs"]) == 1
        jid, info = next(iter(doc["jobs"].items()))
        assert info["cluster_prefix"].startswith("ev-dmb-"), info
        staged = out_root / "v37-canary" / "staged" / jid
        sweep.assert_payload_blinded(staged)
        assert not (staged / ".dmb_payload" / "tests").exists()
        # Verify vm_job command includes --shutdown-when-stored, --anthropic-key, --secret-env OPENAI_API_KEY
        cmd = sweep.build_vm_job_command(
            cluster_prefix=info["cluster_prefix"],
            job_id=jid,
            task_id=info["task_id"],
            staged_dir=staged,
            vm_job_out=Path(info["vm_job_out_root"]),
            store_prefix=info["store_prefix"],
            cpu=16,
            memory="64 GiB",
            pin_vm_type="Standard_D16s_v5",
            cap_usd=25.0,
            budget_scope="ev",
            max_hours=10.5,
            mode="deep",
            builder_model="claude-fable-5-2",
            critic_model="gpt-rosalind-astra",
            critic_fallback_model="gpt-6.2-sol-healthcare",
            run_deadline_s=35400,
            secret_env_names=["OPENAI_API_KEY"],
        )
        assert "--shutdown-when-stored" in cmd
        assert "--anthropic-key" in cmd
        assert "--secret-env" in cmd and "OPENAI_API_KEY" in cmd
        assert "--pin-vm-type" in cmd and "Standard_D16s_v5" in cmd
        # Confirm cloud/vm_job.py parses `--` split cleanly and accepts pipeline_id
        left, right = vm_job.split_command(cmd[2:])
        assert left[0] == "run" and right[0] == "python3"
        assert vm_job.job_pipeline(right) is None


def test_harbor_trial_assembly_and_vm_entrypoint_omp_sizing() -> None:
    assert vm_ep.compute_default_omp_threads(2) == 2
    assert vm_ep.compute_default_omp_threads(8) == 4
    assert vm_ep.compute_default_omp_threads(16) == 8
    assert vm_ep.compute_default_omp_threads(32) == 8

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        vm_out = root / "vm_out"
        (vm_out / "app" / "output").mkdir(parents=True)
        (vm_out / "app" / "model").mkdir(parents=True)
        (vm_out / "v3_logs").mkdir(parents=True)
        (vm_out / "app" / "output" / "report.md").write_text("# Report\n", encoding="utf-8")
        (vm_out / "app" / "model" / "reproduce.py").write_text("print('repro')\n", encoding="utf-8")
        (vm_out / "v3_logs" / "v3_run_meta.json").write_text('{"status": "completed", "verify_ok": true}\n', encoding="utf-8")
        (vm_out / "v3_logs" / "decision_trace.jsonl").write_text('{"gate": "policy_gate", "decision": "admit"}\n', encoding="utf-8")
        (vm_out / "v3_run.log").write_text("[v3] done\n", encoding="utf-8")

        trial_dir = sweep.assemble_harbor_trial_dir(
            vm_out_dir=vm_out,
            task_id="tier3-hpv-colombia-nonavalent-2026",
            sweep_name="coiled-v37-canary",
            jobs_root=root / "jobs",
            trial_suffix="abcd",
        )
        assert (trial_dir / "config.json").is_file()
        assert (trial_dir / "agent" / "v3_logs" / "decision_trace.jsonl").is_file()
        assert (trial_dir / "agent" / "v3_run.log").is_file()
        assert (trial_dir / "verifier" / "submission_snapshot" / "app" / "output" / "report.md").is_file()
        assert (trial_dir / "verifier" / "submission_snapshot" / "app" / "model" / "reproduce.py").is_file()


def test_bare_agent_staging_blob_sanitization_and_linux_repro() -> None:
    import importlib.util

    rs_spec = importlib.util.spec_from_file_location("results_store_mod", str(REPO / "scripts" / "results_store.py"))
    assert rs_spec and rs_spec.loader
    rs_mod = importlib.util.module_from_spec(rs_spec)
    rs_spec.loader.exec_module(rs_mod)

    # 1. URL-safe Azure Blob path sanitization preserves clean paths and hashes unsafe scraped filenames
    clean_b = "outputs/dmb/sweep1/app/output/report.md"
    assert rs_mod.sanitize_blob_path(clean_b) == clean_b
    dirty_b = "outputs/dmb/sweep1/app/data_collected/AER EARS-Net?v=2#final%.pdf"
    safe_b = rs_mod.sanitize_blob_path(dirty_b)
    assert safe_b.startswith("outputs/dmb/sweep1/app/data_collected/")
    assert safe_b.endswith(".pdf") and "?" not in safe_b and "#" not in safe_b and "%" not in safe_b and " " not in safe_b
    # Distinct unsafe strings mapping to same cleaned stem must NOT collide
    assert rs_mod.sanitize_blob_path("outputs/a/foo?1.pdf") != rs_mod.sanitize_blob_path("outputs/a/foo#2.pdf")

    # 2. Bare agent staging excludes v3/ exoskeleton completely and includes entrypoint + results_store + instruction.md
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_repo = root / "repo"
        (fake_repo / "v3").mkdir(parents=True)
        (fake_repo / "v3" / "orchestrator.py").write_text("# v3\n", encoding="utf-8")
        instr = root / "instruction.md"
        instr.write_text("# Policy Question\nEvaluate baseline vs intervention.\n", encoding="utf-8")
        staged_bare = sweep.stage_blinded_payload(
            repo_tree=fake_repo,
            instruction_path=instr,
            dest_dir=root / "staged_bare",
            agent_mode="bare",
        )
        assert (staged_bare / "cloud" / "dmb_vm_entrypoint.py").is_file()
        assert (staged_bare / "scripts" / "results_store.py").is_file()
        assert (staged_bare / "scripts" / "lib" / "safe_io.py").is_file(), "bare payload must include safe_io.py for read-back verification"
        assert (staged_bare / ".dmb_payload" / "instruction.md").is_file()
        assert not (staged_bare / "v3").exists(), "bare VM payload must never ship v3/ exoskeleton"

        # 2b. Verify bare + --micro-smoke or --canary-check is rejected before allocating any VM
        for bad_flag in ("--micro-smoke", "--canary-check"):
            try:
                vm_ep.main(["--agent", "bare", "--instruction-file", str(instr), "--task-id", "t1", bad_flag])
                raise AssertionError(f"Expected SystemExit for --agent bare {bad_flag}")
            except SystemExit as exc:
                assert "cannot be combined" in str(exc)

        # 2c. Verify worker_side.store_outputs disambiguates colliding sanitized names AND persists blob_map!
        import worker_side as ws
        out_col = root / "col_out"
        out_col.mkdir()
        (out_col / "report?.pdf").write_bytes(b"pdf-from-question")
        (out_col / "report__3c2d12e6.pdf").write_bytes(b"pdf-legit-name")
        store_mem: dict[str, bytes] = {}

        class _FakeStore:
            sanitize_blob_path = staticmethod(rs_mod.sanitize_blob_path)
            @staticmethod
            def is_sensitive_path(rel: str) -> bool:
                return False
            @staticmethod
            def upload_retry(path: str, blob: str, account: str | None) -> None:
                store_mem[blob] = Path(path).read_bytes()
            @staticmethod
            def download(blob: str, dest: str, account: str | None) -> None:
                Path(dest).write_bytes(store_mem[blob])

        rec = ws.store_outputs(str(out_col), "outputs/t", None, _FakeStore())
        assert rec["verified"] is True, rec
        assert len(store_mem) == 2, f"collision overwrote distinct file: {store_mem}"
        assert "report?.pdf" in (rec.get("blob_map") or {}), rec

        # 3. Bare Harbor assembly sets claude-code / bare- model_name and copies bare_logs
        vm_out = root / "vm_bare_out"
        (vm_out / "app" / "output").mkdir(parents=True)
        (vm_out / "app" / "model").mkdir(parents=True)
        (vm_out / "bare_logs").mkdir(parents=True)
        (vm_out / "app" / "output" / "report.md").write_text("# Bare\n", encoding="utf-8")
        (vm_out / "bare_logs" / "claude_stream.jsonl").write_text("{}\n", encoding="utf-8")
        td_bare = sweep.assemble_harbor_trial_dir(
            vm_out_dir=vm_out,
            task_id="tier3-demo-2026",
            sweep_name="coiled-bare-test",
            jobs_root=root / "jobs",
            trial_suffix="1234",
            agent_mode="bare",
        )
        cfg = json.loads((td_bare / "config.json").read_text(encoding="utf-8"))
        assert cfg["agent"]["name"] == "claude-code"
        assert cfg["agent"]["model_name"] == "anthropic/bare-claude-fable-5-2"
        assert (td_bare / "agent" / "bare_logs" / "claude_stream.jsonl").is_file()

        # 4. In-VM Bare clean-room repro helper copies .py only, strips API secrets, and checks scenarios+answer
        (vm_out / "app" / "output" / "scenarios.csv").write_text("scenario,metric,point\nS0,cases,100\n", encoding="utf-8")
        (vm_out / "app" / "model" / "reproduce.py").write_text(
            "import json, os, pathlib\n"
            "assert 'ANTHROPIC_API_KEY' not in os.environ\n"
            "out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
            "(out / 'scenarios.csv').write_text('scenario,metric,point\\nS0,cases,100\\n')\n"
            "(out / 'answer.json').write_text(json.dumps({'ok': True}))\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-secret-must-strip"}, clear=False):
            rep_r = vm_ep._run_bare_linux_repro_check(vm_out / "app", timeout_s=30)
        assert rep_r["ran"] is True and rep_r["ok"] is True and rep_r["rc"] == 0, rep_r

        # 5. collect --job-id with unknown ID returns rc=1 (never silently exits 0!)
        mpath = root / "out_c" / "sw1" / "sweep_manifest.json"
        mpath.parent.mkdir(parents=True)
        mpath.write_text(json.dumps({"sweep": "sw1", "jobs": {"j1": {"task_id": "t1", "vm_local_dir": str(root)}}}), encoding="utf-8")
        rc_unk = sweep.main(["collect", "--sweep", "sw1", "--out-root", str(root / "out_c"), "--job-id", "does-not-exist"])
        assert rc_unk == 1, rc_unk


def test_coiled_upfront_lab_and_prepared_intake_passthrough() -> None:
    """Verify --prepared-intake-dir, --stop-after consortium, --max-upfront-lab-rounds, and blinding guards."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        instr = root / "instruction.md"
        instr.write_text("# Policy Commission\nCompare strategies A and B.\n", encoding="utf-8")

        # 1. dmb_vm_entrypoint.build_v3_command forwards --prepared-intake, --stop-after, --max-upfront-lab-rounds, --no-upfront-lab, --consortium-timeout
        ep_args = vm_ep.parse_args([
            "--instruction-file", str(instr),
            "--task-id", "tier3-demo-2026",
            "--stop-after", "consortium",
            "--max-upfront-lab-rounds", "2",
            "--no-upfront-lab",
            "--consortium-timeout", "900",
            "--prepared-intake-dir", ".dmb_payload/prepared_intake",
        ])
        cmd = vm_ep.build_v3_command(
            ep_args,
            app_dir=root / "app",
            log_dir=root / "v3_logs",
            state_dir=root / "state",
        )
        assert "--stop-after" in cmd and cmd[cmd.index("--stop-after") + 1] == "consortium"
        assert "--max-upfront-lab-rounds" in cmd and cmd[cmd.index("--max-upfront-lab-rounds") + 1] == "2"
        assert "--no-upfront-lab" in cmd
        assert "--consortium-timeout" in cmd and cmd[cmd.index("--consortium-timeout") + 1] == "900"
        assert "--prepared-intake" in cmd

        # 2. stage_prepared_intake_into_app copies ONLY data_collected/ and decision_contract.yaml (model/ & output/ stay empty!)
        src_app = root / "src_app"
        (src_app / "data_collected").mkdir(parents=True)
        (src_app / "model").mkdir(parents=True)
        (src_app / "output").mkdir(parents=True)
        (src_app / "data_collected" / "series.csv").write_text("year,cases\n2018,100\n", encoding="utf-8")
        (src_app / "decision_contract.yaml").write_text("question: Demo\n", encoding="utf-8")
        (src_app / "model" / "stale_model.py").write_text("x = 1\n", encoding="utf-8")
        (src_app / "output" / "stale_report.md").write_text("# Old\n", encoding="utf-8")

        dst_app = root / "dst_app"
        (dst_app / "model").mkdir(parents=True)
        (dst_app / "output").mkdir(parents=True)
        (dst_app / "model" / "leftover.py").write_text("y = 2\n", encoding="utf-8")
        vm_ep.stage_prepared_intake_into_app(src_app, dst_app)
        assert (dst_app / "data_collected" / "series.csv").is_file()
        assert (dst_app / "decision_contract.yaml").is_file()
        assert list((dst_app / "model").iterdir()) == []
        assert list((dst_app / "output").iterdir()) == []

        # 3. stage_blinded_payload with prepared_intake_src stages ONLY data_collected/ + decision_contract.yaml & checks blinding
        fake_repo = root / "repo"
        (fake_repo / "v3").mkdir(parents=True)
        (fake_repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
        staged = sweep.stage_blinded_payload(
            repo_tree=fake_repo,
            instruction_path=instr,
            dest_dir=root / "staged_prep",
            prepared_intake_src=src_app,
        )
        prep_dir = staged / ".dmb_payload" / "prepared_intake"
        assert (prep_dir / "data_collected" / "series.csv").is_file()
        assert (prep_dir / "decision_contract.yaml").is_file()
        assert not (prep_dir / "model").exists()
        assert not (prep_dir / "output").exists()

        # Forbidden truth file inside prepared_intake data_collected/ fails closed!
        (src_app / "data_collected" / "dossier.yaml").write_text("leak: true\n", encoding="utf-8")
        try:
            sweep.stage_blinded_payload(
                repo_tree=fake_repo,
                instruction_path=instr,
                dest_dir=root / "staged_bad",
                prepared_intake_src=src_app,
            )
            raise AssertionError("forbidden dossier.yaml in prepared_intake must trigger BLINDING VIOLATION")
        except RuntimeError as exc:
            assert "BLINDING VIOLATION" in str(exc)
        (src_app / "data_collected" / "dossier.yaml").unlink()

        # 4. parse_prepared_intake_map supports repeatable, comma-separated, and JSON file formats + dry-run sweep launch
        map_json = root / "prep_map.json"
        map_json.write_text(json.dumps({"tier3-demo-2026": str(src_app)}), encoding="utf-8")
        assert sweep.parse_prepared_intake_map([str(map_json)])["tier3-demo-2026"] == src_app.resolve()
        parsed_multi = sweep.parse_prepared_intake_map([f"t1={src_app},t2={src_app}"])
        assert set(parsed_multi.keys()) == {"t1", "t2"}

        vm_cmd = sweep.build_vm_job_command(
            cluster_prefix="ev-dmb-demo",
            job_id="demo-1234",
            task_id="tier3-demo-2026",
            staged_dir=staged,
            vm_job_out=root / "vm_out",
            store_prefix="outputs/dmb/sw/demo-1234",
            cpu=8,
            memory="32 GiB",
            pin_vm_type=None,
            cap_usd=20.0,
            budget_scope="ev",
            max_hours=4.0,
            mode="deep",
            builder_model="claude-fable-5-2",
            critic_model="gpt-rosalind-astra",
            critic_fallback_model="gpt-6.2-sol-healthcare",
            run_deadline_s=7200,
            secret_env_names=["OPENAI_API_KEY"],
            stop_after="consortium",
            max_upfront_lab_rounds=2,
            consortium_timeout_s=900,
            prepared_intake_rel_dir=".dmb_payload/prepared_intake",
        )
        _, right = vm_job.split_command(vm_cmd[2:])
        assert "--stop-after" in right and right[right.index("--stop-after") + 1] == "consortium"
        assert "--max-upfront-lab-rounds" in right and right[right.index("--max-upfront-lab-rounds") + 1] == "2"
        assert "--consortium-timeout" in right and right[right.index("--consortium-timeout") + 1] == "900"
        assert "--prepared-intake-dir" in right and right[right.index("--prepared-intake-dir") + 1] == ".dmb_payload/prepared_intake"

        # 5. dmb_vm_entrypoint.main records upfront_lab in vm_run_summary.json and returns 0 vs 1 cleanly
        for meta_status, proc_rc, expected_rc in (
            ("stopped_after_consortium", 0, 0),
            ("consortium_execution_failed", 1, 1),
        ):
            job_out = root / f"jout_{meta_status}"
            log_d = job_out / "v3_logs"
            log_d.mkdir(parents=True, exist_ok=True)
            (log_d / "v3_run_meta.json").write_text(
                json.dumps({"status": meta_status, "verify_ok": False, "upfront_lab": {"triggered": True, "status": "ready"}}),
                encoding="utf-8",
            )

            class _FakeProc:
                def __init__(self) -> None:
                    self.stdout = iter(["[v3] done\n"])
                def wait(self) -> int:
                    return proc_rc

            with mock.patch.object(vm_ep.subprocess, "Popen", return_value=_FakeProc()):
                got_rc = vm_ep.main([
                    "--instruction-file", str(instr),
                    "--task-id", "tier3-demo-2026",
                    "--job-out", str(job_out),
                    "--state-dir", str(root / f"st_{meta_status}"),
                    "--stop-after", "consortium",
                    "--max-upfront-lab-rounds", "2",
                    "--prepared-intake-dir", str(src_app),
                    "--skip-cli-bootstrap",
                ])
            assert got_rc == expected_rc, (meta_status, got_rc, expected_rc)
            summary = json.loads((job_out / "vm_run_summary.json").read_text(encoding="utf-8"))
            assert summary["upfront_lab"] == {"triggered": True, "status": "ready"}
            assert (job_out / "app" / "data_collected" / "series.csv").is_file()
            assert list((job_out / "app" / "model").iterdir()) == []


def test_v6_agent_staging_and_vm_entrypoint_e2e() -> None:
    """Verify agent_mode='v6' stages ONLY v6/ (zero v3/ or docs/) and runs full entrypoint E2E."""
    import stat

    with tempfile.TemporaryDirectory(prefix="ma_v6_cloud_") as td:
        root = Path(td)
        instr = root / "instruction.md"
        instr.write_text("# Synthetic study\nEvaluate ArmX vs StatusQuo.\n", encoding="utf-8")
        src_ld = root / "src_ld"
        src_ld.mkdir()
        (src_ld / "surv.csv").write_text("year,cases\n2019,100\n2020,120\n2021,125\n", encoding="utf-8")
        (src_ld / "trial.csv").write_text("year,endpoint,estimate,ci_low,ci_high\n2022,eff,0.12,-0.04,0.26\n", encoding="utf-8")
        seal = root / "pre_access_holdout_seal.yaml"
        seal.write_text(
            "holdout_seal:\n  rules:\n  - glob: surv.csv\n    column: year\n    op: '>='\n    value: 2021\n"
            "  withhold_files:\n  - trial.csv\n",
            encoding="utf-8",
        )
        staged = root / "staged_v6"
        sweep.stage_blinded_payload(
            repo_tree=Path(__file__).resolve().parents[1], instruction_path=instr, dest_dir=staged, agent_mode="v6",
            local_data_src=src_ld, pre_access_seal_src=seal,
        )
        assert (staged / "v6" / "run.py").is_file()
        assert not (staged / "v3").exists() and not (staged / "docs").exists()
        assert (staged / ".dmb_payload" / "local_data" / "surv.csv").is_file()
        assert (staged / ".dmb_payload" / "pre_access_holdout_seal.yaml").is_file()

        bin_dir = root / "fake_bin"
        bin_dir.mkdir()
        fake_claude = bin_dir / "claude"
        fake_claude.write_text(
            f"#!{sys.executable}\nimport json, os, pathlib, sys\nargs = sys.argv[1:]\ncwd = pathlib.Path.cwd()\n"
            "if '--resume' not in args:\n"
            "    (cwd / 'model' / 'draws.pkl').write_bytes(b'FROZEN_PKL')\n"
            "    (cwd / 'model' / 'reproduce.py').write_text("
            "\"import os, pathlib\\n(pathlib.Path(os.environ['DMB_OUT_DIR']) / 'scenarios.csv')"
            ".write_text('scenario,metric,point,ci_low,ci_high\\\\nArmX,icer,900,700,1100\\\\n')\\n\")\n"
            "    (cwd / 'policy' / 'scenarios.csv').write_text('scenario,metric,point,ci_low,ci_high\\nArmX,icer,900,700,1100\\n')\n"
            "    (cwd / 'output' / 'forecast.csv').write_text("
            "'target,role,file,row,column,point,lo95,hi95\\nc21,holdout,surv.csv,2,cases,122,110,135\\ntr,trial,trial.csv,0,estimate,0.6,0.5,0.7\\n')\n"
            "else:\n"
            "    (cwd / 'output' / 'report.md').write_text('# Withheld report\\n')\n"
            "    (cwd / 'output' / 'answer.json').write_text(json.dumps("
            "{'decision':'WITHHOLD_ADOPTION_RECOMMENDATION','headline_icer':None,'holdout_looks':1}))\n"
            "print(json.dumps({'type':'result','session_id':'s-v6','total_cost_usd':0.02,'num_turns':1}), flush=True)\n",
            encoding="utf-8",
        )
        fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IXUSR)

        job_out = root / "job_out"
        with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}", "OPENAI_API_KEY": ""}):
            rc = vm_ep.main([
                "--agent", "v6", "--instruction-file", str(instr), "--task-id", "s4-demo",
                "--job-out", str(job_out), "--state-dir", str(root / "priv_state"),
                "--local-data-dir", str(src_ld), "--pre-access-holdout-seal", str(seal),
                "--run-deadline", "120", "--skip-cli-bootstrap",
            ])
        assert rc == 0, f"Expected rc=0 for v6 entrypoint, got {rc}"
        summary = json.loads((job_out / "vm_run_summary.json").read_text(encoding="utf-8"))
        assert summary["agent"] == "v6" and summary["verdict"] == "WITHHELD" and summary["verify_ok"] is True
        assert (job_out / "v6_logs" / "v6_run_receipt.json").is_file()
        assert (job_out / "app" / "model" / "draws.pkl").read_bytes() == b"FROZEN_PKL"


def main() -> int:
    with no_cloud.refusing():
        for fn in (
            test_secret_env_allowlist_and_refusal,
            test_strict_blinding_payload_staging_and_fail_closed,
            test_vm_job_command_construction_and_dry_run,
            test_harbor_trial_assembly_and_vm_entrypoint_omp_sizing,
            test_bare_agent_staging_blob_sanitization_and_linux_repro,
            test_coiled_upfront_lab_and_prepared_intake_passthrough,
            test_v6_agent_staging_and_vm_entrypoint_e2e,
        ):
            fn()
            print(f"PASS {fn.__name__}")
    print("ALL 5 Coiled DMB Stage-0/v3.7.1 offline self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
