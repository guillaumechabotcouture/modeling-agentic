#!/usr/bin/env python3
"""Unit, adversarial, and lifecycle integration tests for Issue #525: Coiled sweep storage & sync bloat reduction."""
from __future__ import annotations

import ast
import gzip
import json
import os
import re
import stat
import sys
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cloud"))

from cloud import dmb_coiled_sweep as sweep  # noqa: E402
from cloud import dmb_vm_entrypoint as vm_ep  # noqa: E402
import vm_job  # noqa: E402
import worker_side as ws  # noqa: E402
from v3 import calibration_dashboard as cdash  # noqa: E402
from v3 import holdout_seal  # noqa: E402


class _FakeStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    @staticmethod
    def is_sensitive_path(rel: str) -> bool:
        return ".env" in rel or "secret" in rel

    def upload_retry(self, local_path: str, blob_path: str, account: str | None) -> None:
        self.blobs[blob_path] = Path(local_path).read_bytes()

    def download(self, blob_path: str, local_path: str, account: str | None) -> None:
        Path(local_path).write_bytes(self.blobs[blob_path])


def test_scratch_cache_predicate_sync_store_and_protected_scientific_paths(tmp_path: Path) -> None:
    """Exclude model/_cache/*.pkl, __pycache__, .numba_cache, *.nbc/*.nbi/*.pyc; ALWAYS preserve data_collected & output/*.pkl."""
    # Excluded scratch & compiled paths (including leading dot-dirs like .numba_cache & .pytest_cache!)
    assert ws.is_scratch_cache_path("app/model/_cache/attempt1.pkl") is True
    assert ws.is_scratch_cache_path("app/model/__pycache__/engine.cpython-312.pyc") is True
    assert ws.is_scratch_cache_path(".numba_cache/kernel.dat") is True
    assert ws.is_scratch_cache_path("./.pytest_cache/v/cache/nodeids") is True
    assert ws.is_scratch_cache_path("app/model/jit_fn.nbc") is True
    assert ws.is_scratch_cache_path("app/model/jit_fn.nbi") is True
    assert ws.is_scratch_cache_path("app/model/scratch.pkl") is True
    assert ws.is_scratch_cache_path("v3_logs/.ma_gz_abc.tmp") is True

    # Preserved scientific outputs, frozen state, data_collected/* (even data_collected/_cache/!), and general non-model outputs
    assert ws.is_scratch_cache_path("app/model/reproduce.py") is False
    assert ws.is_scratch_cache_path("app/output/posterior_samples.npz") is False
    assert ws.is_scratch_cache_path("app/output/calibration_state.pkl") is False
    assert ws.is_scratch_cache_path("app/output/_cache/diagnostics.json") is False
    assert ws.is_scratch_cache_path("app/data_collected/raw_survey.pkl") is False
    assert ws.is_scratch_cache_path("app/data_collected/_cache/panel.csv") is False
    assert ws.is_scratch_cache_path("results.pkl") is False

    work_root = tmp_path / "vm_work"
    job_dir = work_root / "jobs" / "j525"
    out_dir = job_dir / "out"
    (out_dir / "app" / "model" / "_cache").mkdir(parents=True)
    (out_dir / "app" / "model" / "__pycache__").mkdir(parents=True)
    (out_dir / "app" / "output").mkdir(parents=True)
    (out_dir / "app" / "data_collected" / "_cache").mkdir(parents=True)
    (job_dir / "state.json").write_text(json.dumps({"job_id": "j525", "state": "running", "heartbeat": 1e12}), encoding="utf-8")
    (job_dir / "job.log").write_text("started\n", encoding="utf-8")

    (out_dir / "app" / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (out_dir / "app" / "model" / "_cache" / "retry1.pkl").write_bytes(b"X" * 2048)
    (out_dir / "app" / "model" / "__pycache__" / "engine.cpython-312.pyc").write_bytes(b"P" * 512)
    (out_dir / "app" / "model" / "kernel.nbc").write_bytes(b"N" * 512)
    (out_dir / "app" / "output" / "answer.json").write_text('{"ok": true}\n', encoding="utf-8")
    (out_dir / "app" / "output" / "calibration_state.pkl").write_bytes(b"POST" * 64)
    (out_dir / "app" / "data_collected" / "empirical.pkl").write_bytes(b"E" * 128)
    (out_dir / "app" / "data_collected" / "_cache" / "panel.csv").write_text("year,cases\n2020,10\n", encoding="utf-8")

    with mock.patch.object(ws, "JOBS", str(work_root / "jobs")):
        st_def = ws.job_state("j525")
        assert "out/app/model/reproduce.py" in st_def["files"]
        assert "out/app/output/calibration_state.pkl" in st_def["files"]
        assert "out/app/data_collected/empirical.pkl" in st_def["files"]
        assert "out/app/data_collected/_cache/panel.csv" in st_def["files"]
        assert "out/app/model/_cache/retry1.pkl" not in st_def["files"]
        assert "out/app/model/kernel.nbc" not in st_def["files"]
        assert (out_dir / "app" / "model" / "_cache" / "retry1.pkl").is_file()  # stays on VM scratch!

        dest_def = tmp_path / "sync_def"
        vm_job.sync_outputs(lambda fn, *a: fn(*a), "j525", str(dest_def))
        assert (dest_def / "out" / "app" / "output" / "calibration_state.pkl").is_file()
        assert (dest_def / "out" / "app" / "data_collected" / "_cache" / "panel.csv").is_file()
        assert not (dest_def / "out" / "app" / "model" / "_cache" / "retry1.pkl").exists()

        # Legacy 1-arg job_state worker fallback when include_scratch_cache=True!
        def legacy_runner(fn, *args):
            if fn is ws.job_state:
                if len(args) > 1:
                    raise TypeError("legacy job_state takes 1 positional argument")
                return ws.job_state(args[0], include_scratch_cache=True)
            return fn(*args)

        dest_opt = tmp_path / "sync_opt"
        vm_job.sync_outputs(legacy_runner, "j525", str(dest_opt), include_scratch_cache=True)
        assert (dest_opt / "out" / "app" / "model" / "_cache" / "retry1.pkl").is_file()

    fs_def = _FakeStore()
    rec_def = ws.store_outputs(str(out_dir), "outputs/sw/j525", None, fs_def)
    assert rec_def["verified"] is True, rec_def
    assert "app/output/calibration_state.pkl" in rec_def["files"]
    assert "app/data_collected/_cache/panel.csv" in rec_def["files"]
    assert "app/model/_cache/retry1.pkl" not in rec_def["files"]
    assert rec_def.get("skipped_scratch_count", 0) >= 3


def test_two_poll_compression_retires_stale_raw_logs_preserves_mtime_and_holdout_freeze(tmp_path: Path) -> None:
    """Two-poll lifecycle: mid-run raw log -> completion gzip (preserving mtime) -> final sync retires stale raw log,
    dashboard reads complete .log.gz in chronological order, and pruning preserves holdout_seal frozen integrity."""
    work_root = tmp_path / "vm_work"
    job_dir = work_root / "jobs" / "j_poll"
    out_dir = job_dir / "out"
    app_dir = out_dir / "app"
    log_dir = out_dir / "v3_logs"
    (app_dir / "model" / "_cache").mkdir(parents=True)
    (app_dir / "data_collected").mkdir(parents=True)
    (app_dir / "output").mkdir(parents=True)
    log_dir.mkdir(parents=True)
    (job_dir / "state.json").write_text(json.dumps({"job_id": "j_poll", "state": "running", "heartbeat": 1e12}), encoding="utf-8")

    # Setup holdout seal WITH model/_cache/retry.pkl present pre-unlock (Codex P0 #2!)
    (app_dir / "data_collected" / "series.csv").write_text("year,cases\n2019,10\n2021,20\n", encoding="utf-8")
    (app_dir / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"rules": [{"glob": "series.csv", "column": "year", "op": ">=", "value": 2021}]}}),
        encoding="utf-8",
    )
    (app_dir / "model" / "engine.py").write_text("def sim(): return 1\n", encoding="utf-8")
    (app_dir / "model" / "_cache" / "retry.pkl").write_bytes(b"BIG" * 2000)
    (app_dir / "model" / "engine.nbc").write_bytes(b"JIT" * 500)
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 500.0}), encoding="utf-8")
    mgr = holdout_seal.HoldoutSealManager(app_dir, state_dir=tmp_path / "state")
    mgr.seal_from_contract(before_agent_access=True)
    mgr.unlock_for_holdout()
    assert mgr.verify_frozen_integrity()["ok"] is True

    # Poll 1 (mid-run): 2 SMC steps in stage2a_calibrate.log
    cal_log = log_dir / "stage2a_calibrate.log"
    rep_log = log_dir / "stage2a_cal_repair_1.log"  # alphabetically BEFORE stage2a_calibrate.log!
    cal_log.write_text(
        "[calib:smc] temp 1: beta=0.10 max_ll=-500.0 acc=0.45 evals=200 elapsed=1.0s\n"
        "[calib:smc] temp 2: beta=0.50 max_ll=-210.0 acc=0.42 evals=400 elapsed=2.0s\n",
        encoding="utf-8",
    )
    os.utime(cal_log, (1700000100.0, 1700000100.0))
    local_sync = tmp_path / "local_sync"

    with mock.patch.object(ws, "JOBS", str(work_root / "jobs")):
        vm_job.sync_outputs(lambda fn, *a: fn(*a), "j_poll", str(local_sync))
        assert (local_sync / "out" / "v3_logs" / "stage2a_calibrate.log").is_file()

        # Completion: 3rd SMC step written + later repair log written + prune + compress
        cal_log.write_text(
            cal_log.read_text(encoding="utf-8")
            + "[calib:smc] temp 3: beta=1.00 max_ll=-95.0 acc=0.40 evals=600 elapsed=3.0s\n",
            encoding="utf-8",
        )
        rep_log.write_text(
            "[calib:smc] temp 1: beta=0.25 max_ll=-300.0 acc=0.44 evals=200 elapsed=1.0s\n"
            "[calib:smc] temp 2: beta=1.00 max_ll=-80.0 acc=0.41 evals=400 elapsed=2.0s\n",
            encoding="utf-8",
        )
        (log_dir / "decision_trace.jsonl").write_text('{"gate":"cal","decision":"admit"}\n', encoding="utf-8")
        os.utime(cal_log, (1700000200.0, 1700000200.0))  # earlier!
        os.utime(rep_log, (1700000500.0, 1700000500.0))  # later!

        p_stats = vm_ep._prune_ephemeral_caches(app_dir, include_scratch_cache=False)
        assert p_stats["files_removed"] >= 2
        assert not (app_dir / "model" / "_cache").exists()
        # Frozen holdout integrity MUST stay True after pruning ephemeral caches!
        assert mgr.verify_frozen_integrity()["ok"] is True

        gz_stats = vm_ep._compress_log_archives(log_dir)
        assert gz_stats["files_compressed"] == 2
        assert (log_dir / "decision_trace.jsonl").is_file()  # tiny <64 KiB contract trace stays uncompressed!

        # Poll 2 (final): retires stale local uncompressed stage2a_calibrate.log & preserves mtime ordering!
        vm_job.sync_outputs(lambda fn, *a: fn(*a), "j_poll", str(local_sync))
        synced_logs = local_sync / "out" / "v3_logs"
        assert not (synced_logs / "stage2a_calibrate.log").exists()
        assert (synced_logs / "stage2a_calibrate.log.gz").is_file()
        assert (synced_logs / "stage2a_cal_repair_1.log.gz").is_file()
        traces = cdash._parse_calib_traces(synced_logs)
        assert len(traces) == 2
        assert traces[0]["stage"] == "stage2a_calibrate" and len(traces[0]["points"]) == 3
        assert traces[1]["stage"] == "stage2a_cal_repair_1" and len(traces[1]["points"]) == 2

    # Bare mode preserves model/*.pkl while removing compiled bytecode; include_scratch_cache=True removes nothing!
    bare_app = tmp_path / "bare_app"
    (bare_app / "model" / "__pycache__").mkdir(parents=True)
    (bare_app / "model" / "saved_fit.pkl").write_bytes(b"BARE")
    (bare_app / "model" / "__pycache__" / "a.pyc").write_bytes(b"PYC")
    assert vm_ep._prune_ephemeral_caches(bare_app, include_scratch_cache=True)["files_removed"] == 0
    vm_ep._prune_ephemeral_caches(bare_app, include_scratch_cache=False, agent_mode="bare")
    assert (bare_app / "model" / "saved_fit.pkl").is_file()
    assert not (bare_app / "model" / "__pycache__").exists()


def test_scoped_staged_pruning_fail_closed_verification_and_safe_dedup(tmp_path: Path) -> None:
    """Scoped per-job staged/ pruning preserves sibling jobs, _job_storage_verified fails closed, and dedup is safe."""
    sweep_dir = tmp_path / "sw_demo"
    for jid in ("j_ok", "j_other_launch"):
        d = sweep_dir / "staged" / jid
        d.mkdir(parents=True)
        (d / "code.py").write_text("x = 1\n" * 200, encoding="utf-8")

    # 1. Fail-closed _job_storage_verified on missing state.json, missing stored, verified=False, rc!=0
    vm1 = sweep_dir / "vm_jobs" / "c1" / "j1"
    vm2 = sweep_dir / "vm_jobs" / "c2" / "j2"
    (vm1 / "out" / "app" / "data_collected").mkdir(parents=True)
    (vm2 / "out" / "app" / "data_collected").mkdir(parents=True)
    assert sweep._job_storage_verified(vm1, 0) is False  # missing state.json -> False!
    (vm1 / "state.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    assert sweep._job_storage_verified(vm1, 0) is False  # missing stored -> False!
    (vm1 / "state.json").write_text(json.dumps({"state": "done", "stored": {"verified": False}}), encoding="utf-8")
    assert sweep._job_storage_verified(vm1, 0) is False
    (vm1 / "state.json").write_text(json.dumps({"state": "done", "stored": {"verified": True}}), encoding="utf-8")
    assert sweep._job_storage_verified(vm1, 0) is True
    assert sweep._job_storage_verified(vm1, 1) is False

    # 2. Scoped prune_staged_tree removes ONLY j_ok, preserving j_other_launch!
    pruned = sweep.prune_staged_tree(sweep_dir, job_ids=["j_ok"])
    assert pruned["files_removed"] == 1
    assert not (sweep_dir / "staged" / "j_ok").exists()
    assert (sweep_dir / "staged" / "j_other_launch" / "code.py").is_file()

    # 3. Safe dedup: cross-study only (not intra-study), mode-matching, sets shared inode 0o444, no .hl.tmp collision
    shared = b"0123456789ABCDEF" * 512
    f1 = vm1 / "out" / "app" / "data_collected" / "panel.csv"
    f1_dup = vm1 / "out" / "app" / "data_collected" / "panel_copy.csv"
    f2 = vm2 / "out" / "app" / "data_collected" / "panel.csv"
    f2_ro = vm2 / "out" / "app" / "data_collected" / "panel_ro.csv"
    pre_tmp = vm2 / "out" / "app" / "data_collected" / ".panel.csv.hl.tmp"
    for fp in (f1, f1_dup, f2, f2_ro):
        fp.write_bytes(shared)
    os.chmod(f1, 0o644)
    os.chmod(f1_dup, 0o644)
    os.chmod(f2, 0o644)
    os.chmod(f2_ro, 0o444)  # different permission mode -> must NOT merge with 0644!
    pre_tmp.write_text("keep-me", encoding="utf-8")

    dedup = sweep.deduplicate_sweep_data_collected({
        "j1": {"status": "completed", "vm_local_dir": str(vm1)},
        "j2": {"status": "completed", "vm_local_dir": str(vm2)},
    })
    assert dedup["files_hardlinked"] == 1 and dedup["bytes_saved"] == len(shared), dedup
    assert os.path.samefile(f1, f2)
    assert not os.path.samefile(f1, f1_dup)  # intra-study files never hardlinked
    assert not os.path.samefile(f1, f2_ro)   # mismatched permissions never hardlinked
    assert (stat.S_IMODE(f1.stat().st_mode) & 0o222) == 0  # shared inode marked read-only!
    assert pre_tmp.read_text(encoding="utf-8") == "keep-me"  # no temp-file collision!


def test_ast310_and_zero_domain_literals_for_v444_storage_cleanup() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    for rel in (
        "cloud/worker_side.py",
        "cloud/vm_job.py",
        "cloud/dmb_vm_entrypoint.py",
        "cloud/dmb_coiled_sweep.py",
        "v3/calibration_dashboard.py",
        "v3/holdout_seal.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))
        if rel.startswith("v3/"):
            m = forbidden.search(src)
            assert m is None, f"Forbidden domain literal {m.group(0)!r} in {rel}"
