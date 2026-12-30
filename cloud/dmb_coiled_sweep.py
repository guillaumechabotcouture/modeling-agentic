#!/usr/bin/env python3
"""Parallel Coiled VM sweep launcher, collector, and Harbor-compatible DMB grader for v3.7 / v4.

Decouples DMB development and benchmarking from laptop Docker limits by running N studies
simultaneously on dedicated 8-16 vCPU (32-64 GiB RAM) Azure Coiled VMs via `cloud/vm_job.py`.

Strict invariants:
  1. ZERO benchmark leakage onto Coiled VMs: each job's staged directory contains ONLY the clean
     modeling-agentic tree plus `.dmb_payload/instruction.md` (explicitly verified free of `tests/`,
     `problem_anatomy.yaml`, `dossier.yaml`, `living_rubric.yaml`, and `_truth/`).
  2. Auto-shutdown & budget safety: every VM runs through `cloud/vm_job.py run` with `--store`,
     `--shutdown-when-stored`, `--cap-usd`, `--budget-scope`, and `--max-hours`.
  3. 100% Harbor-compatible trial collection: `collect` assembles `<dmb_jobs>/<sweep>/<task>__<id>/`
     containing `agent/v3_logs/`, `verifier/submission_snapshot/app/`, `verifier/dmb_report.json`,
     and `verifier/reward.json` (via `dmb grade-e2e`), immediately usable by `dmb judge-trial`
     and `dmb compare-trials`.

Usage:
    python3 cloud/dmb_coiled_sweep.py launch --sweep v37-coiled-b1 --tasks tier3-pertussis-sweden-dynamics-2026,tier3-hpv-colombia-nonavalent-2026 --dry-run
    python3 cloud/dmb_coiled_sweep.py status --sweep v37-coiled-b1
    python3 cloud/dmb_coiled_sweep.py collect --sweep v37-coiled-b1
    python3 cloud/dmb_coiled_sweep.py down --sweep v37-coiled-b1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VM_JOB_PY = REPO_ROOT / "cloud" / "vm_job.py"

DEFAULT_DMB_ROOT = Path(os.environ.get("DMB_ROOT", str(Path.home() / "disease-model-benchmark")))
DEFAULT_OUT_ROOT = Path(os.environ.get("MA_COILED_SWEEP_OUT", str(Path.home() / "modeling-agentic-keep" / "coiled_dmb")))
DEFAULT_ENV_FILE = Path(os.environ.get("MA_ENV_FILE", str(Path.home() / "modeling-agentic" / ".env")))
DEFAULT_ACQUIRE_CACHE_BLOB_PREFIX = "outputs/acquire-cache"

DEFAULT_TASK_SETS = (
    "tasks_e2e_v2_postcutoff_2026",
    "tasks_e2e_v2_stress",
    "tasks_e2e_v2_oos",
    "tasks_e2e_v2",
)

FORBIDDEN_PAYLOAD_NAMES = frozenset({
    "problem_anatomy.yaml",
    "dossier.yaml",
    "living_rubric.yaml",
    "adjudication_log.yaml",
    "rubric.yaml",
    "truth.json",
    "canonical_truth.json",
    "reference_study.json",
    "blinding.yaml",
    "test.sh",
    "ground_truth.json",
    "ground_truth.yaml",
})
FORBIDDEN_PAYLOAD_PREFIXES = (
    "truth.json",
    "canonical_truth.json",
    "reference_study.json",
    "living_rubric.yaml",
    "problem_anatomy.yaml",
    "dossier.yaml",
    "adjudication_log.yaml",
    "rubric.yaml",
    "ground_truth.",
)
FORBIDDEN_PAYLOAD_DIRS = frozenset({"tests", "_truth", "ground_truth"})

STAGE_SKIP_DIRS = frozenset({
    ".git",
    ".venv",
    ".pytest_cache",
    ".claude",
    "__pycache__",
    "prototype_runs",
    "evals",
    "changes",
    "data",
    "docs",
    "spike",
    "experiments",
    "cowork-plugin",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(s: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return (cleaned or "task")[:max_len].strip("-")


def _reject_symlink_ancestors(raw: Path, label: str) -> None:
    cur_p = raw if raw.is_absolute() else (Path.cwd() / raw)
    mac_sys_links = frozenset({"/var", "/tmp", "/etc"})
    while True:
        if cur_p.is_symlink() and str(cur_p) not in mac_sys_links:
            raise ValueError(f"{label} must not be or traverse a symlink: {raw}")
        if cur_p.parent == cur_p:
            break
        cur_p = cur_p.parent


def _sha256_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def locate_task_dir(task_id: str, dmb_root: Path = DEFAULT_DMB_ROOT, tasks_dir: Path | None = None) -> tuple[Path, Path]:
    """Return `(task_dir, dataset_dir)` for `task_id`, validating confinement and non-symlink `instruction.md`."""
    tid = str(task_id or "").strip()
    if not tid or tid in (".", "..") or "/" in tid or "\\" in tid or "\x00" in tid or Path(tid).name != tid:
        raise ValueError(f"Invalid task_id (must be a single safe directory name): {task_id!r}")
    search_dirs = [tasks_dir] if tasks_dir is not None else [dmb_root / name for name in DEFAULT_TASK_SETS]
    for ds in search_dirs:
        if not ds.is_dir():
            continue
        ds_res = ds.resolve()
        cand = ds / tid
        if cand.is_symlink():
            raise ValueError(f"Task directory must not be a symlink: {cand}")
        if not cand.is_dir():
            continue
        cand_res = cand.resolve()
        if not cand_res.is_relative_to(ds_res):
            raise ValueError(f"Task directory escapes dataset root: {cand}")
        instr = cand / "instruction.md"
        if instr.is_symlink():
            raise ValueError(f"Task instruction.md must not be a symlink: {instr}")
        if instr.is_file():
            if not instr.resolve().is_relative_to(cand_res):
                raise ValueError(f"Task instruction.md escapes task directory: {instr}")
            return cand, ds
    raise FileNotFoundError(
        f"Task {task_id!r} with instruction.md not found under {[str(d) for d in search_dirs]}"
    )


def _detect_task_local_data(task_dir: Path) -> Path | None:
    """Return resolved `task_dir/environment/local_data` if present (confined, symlink-free, non-empty), else None."""
    task_res = task_dir.resolve()
    env_dir = task_dir / "environment"
    if env_dir.is_symlink():
        raise ValueError(f"Task environment directory must not be a symlink: {env_dir}")
    if not env_dir.is_dir():
        return None
    ld_dir = env_dir / "local_data"
    if ld_dir.is_symlink():
        raise ValueError(f"Task local_data directory must not be a symlink: {ld_dir}")
    if not ld_dir.is_dir():
        return None
    ld_res = ld_dir.resolve()
    if not ld_res.is_relative_to(task_res):
        raise ValueError(f"Task local_data escapes task directory: {ld_dir}")
    has_file = False
    for p in ld_dir.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Task local_data must not contain symlinks: {p}")
        rel_parts = p.relative_to(ld_dir).parts
        if any(pt.startswith(".") for pt in rel_parts):
            continue
        if p.is_file():
            has_file = True
    return ld_res if has_file else None


def _detect_task_pre_access_seal(task_dir: Path) -> Path | None:
    """Return resolved `task_dir/environment/pre_access_holdout_seal.yaml` if present (confined, non-symlink), else None."""
    task_res = task_dir.resolve()
    env_dir = task_dir / "environment"
    if env_dir.is_symlink():
        raise ValueError(f"Task environment directory must not be a symlink: {env_dir}")
    if not env_dir.is_dir():
        return None
    seal_p = env_dir / "pre_access_holdout_seal.yaml"
    if seal_p.is_symlink():
        raise ValueError(f"Task pre_access_holdout_seal.yaml must not be a symlink: {seal_p}")
    if not seal_p.exists():
        return None
    if not seal_p.is_file():
        raise ValueError(f"Task pre_access_holdout_seal.yaml must be a regular file: {seal_p}")
    seal_res = seal_p.resolve()
    if not seal_res.is_relative_to(task_res):
        raise ValueError(f"Task pre_access_holdout_seal.yaml escapes task directory: {seal_p}")
    return seal_res


def _is_forbidden_payload_filename(name: str) -> bool:
    nl = str(name or "").strip().lower()
    return nl in FORBIDDEN_PAYLOAD_NAMES or any(nl.startswith(pfx) for pfx in FORBIDDEN_PAYLOAD_PREFIXES)


def assert_payload_blinded(stage_dir: Path, *, task_dir: Path | None = None) -> None:
    """Fail closed if any forbidden DMB grading/truth file, symlink, directory, or truth-matching hash exists in `.dmb_payload`."""
    dmb_payload = stage_dir / ".dmb_payload"
    if dmb_payload.is_symlink() or not dmb_payload.is_dir():
        raise RuntimeError(f"BLINDING VIOLATION: invalid or symlinked .dmb_payload directory: {dmb_payload}")
    forbidden_hashes: dict[str, str] = {}
    if task_dir is not None:
        tests_dir = task_dir / "tests"
        if tests_dir.is_dir() and not tests_dir.is_symlink():
            for tp in sorted(tests_dir.rglob("*")):
                if not tp.is_file() or tp.is_symlink():
                    continue
                try:
                    if tp.stat().st_size >= 32:
                        forbidden_hashes[_sha256_file_bytes(tp)] = tp.relative_to(task_dir).as_posix()
                except OSError:
                    continue
    for p in dmb_payload.rglob("*"):
        if p.is_symlink():
            raise RuntimeError(f"BLINDING VIOLATION: symlink {p} inside staged VM payload")
        if _is_forbidden_payload_filename(p.name):
            raise RuntimeError(f"BLINDING VIOLATION: forbidden file {p} inside staged VM payload")
        if p.is_dir() and p.name.lower() in FORBIDDEN_PAYLOAD_DIRS:
            raise RuntimeError(f"BLINDING VIOLATION: forbidden dir {p} inside staged VM payload")
        if forbidden_hashes and p.is_file():
            try:
                if p.stat().st_size >= 32:
                    h = _sha256_file_bytes(p)
                    if h in forbidden_hashes:
                        raise RuntimeError(
                            f"BLINDING VIOLATION: staged payload file {p} matches grading artifact {forbidden_hashes[h]}"
                        )
            except OSError:
                continue
    # Also ensure no DMB tests/truth accidentally copied anywhere under stage_dir/.dmb_payload
    instr = dmb_payload / "instruction.md"
    if instr.is_symlink() or not instr.is_file() or instr.stat().st_size < 20:
        raise RuntimeError(f"Missing, symlinked, or empty blinded instruction file: {instr}")


def parse_prepared_intake_map(raw_entries: list[str] | str | None) -> dict[str, Path]:
    """Parse repeatable/comma-separated `task_id=/path/to/app_dir` mappings or a JSON file path."""
    if not raw_entries:
        return {}
    items = [raw_entries] if isinstance(raw_entries, str) else list(raw_entries)
    out: dict[str, Path] = {}
    for raw in items:
        s = str(raw or "").strip()
        if not s:
            continue
        cand_p = Path(s).expanduser()
        if "=" not in s and cand_p.is_file():
            doc = json.loads(cand_p.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                raise ValueError(f"--prepared-intake-map JSON file must contain an object: {cand_p}")
            for k, v in doc.items():
                ks, vs = str(k).strip(), str(v or "").strip()
                if not ks or not vs:
                    raise ValueError(f"Invalid empty entry in --prepared-intake-map JSON {cand_p}: {k!r}={v!r}")
                out[ks] = Path(vs).expanduser().resolve()
            continue
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Invalid --prepared-intake-map entry {part!r}; expected task_id=/path/to/source_app_dir or JSON file")
            tid, p_str = part.split("=", 1)
            tid, p_str = tid.strip(), p_str.strip()
            if not tid or not p_str:
                raise ValueError(f"Invalid --prepared-intake-map entry {part!r}; empty task_id or path")
            out[tid] = Path(p_str).expanduser().resolve()
    return out


def stage_blinded_payload(
    *,
    repo_tree: Path,
    instruction_path: Path,
    dest_dir: Path,
    agent_mode: str = "v3",
    prepared_intake_src: Path | None = None,
    local_data_src: Path | None = None,
    pre_access_seal_src: Path | None = None,
    intervention_contract_src: Path | None = None,
    task_dir: Path | None = None,
) -> Path:
    """Create a clean, blinded payload directory containing the code tree + ONLY `instruction.md`.

    When `agent_mode == 'bare'`, stages ONLY `cloud/dmb_vm_entrypoint.py`, `scripts/results_store.py`,
    and `.dmb_payload/instruction.md` (zero exoskeleton code ever enters a Bare VM).
    When `agent_mode == 'v3'`, ships `repo_tree` and overlays runner `dmb_vm_entrypoint.py` + `results_store.py`
    so any branch/worktree (e.g. `v36-dev` or `v4`) runs cleanly on Coiled.
    """
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if agent_mode in ("bare", "v6"):
        (dest_dir / "cloud").mkdir(parents=True, exist_ok=True)
        (dest_dir / "scripts" / "lib").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "cloud" / "dmb_vm_entrypoint.py", dest_dir / "cloud" / "dmb_vm_entrypoint.py")
        shutil.copy2(REPO_ROOT / "scripts" / "results_store.py", dest_dir / "scripts" / "results_store.py")
        # Ship results_store.py's runtime dependencies (required for Azure read-back download verification!)
        for lib_fn in ("__init__.py", "safe_io.py"):
            src_lf = REPO_ROOT / "scripts" / "lib" / lib_fn
            if src_lf.is_file():
                shutil.copy2(src_lf, dest_dir / "scripts" / "lib" / lib_fn)
        if agent_mode == "v6":
            v6_src = repo_tree / "v6"
            if not v6_src.is_dir() or v6_src.is_symlink():
                raise FileNotFoundError(f"v6 package directory missing in repo_tree: {v6_src}")
            shutil.copytree(
                v6_src, dest_dir / "v6", symlinks=False,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".env*"),
            )
    else:
        # Copy strictly tracked/clean repo subdirs (never .git, .venv, .claude, evals, or local secrets)
        for item in sorted(repo_tree.iterdir()):
            if item.name in STAGE_SKIP_DIRS or item.name.startswith(".env"):
                continue
            if item.is_symlink():
                continue
            dst = dest_dir / item.name
            if item.is_dir():
                shutil.copytree(
                    item,
                    dst,
                    symlinks=False,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".env*"),
                )
            elif item.is_file():
                shutil.copy2(item, dst)
        # Ensure latest VM entrypoint & URL-safe results_store (+ safe_io) from this runner are always present
        (dest_dir / "cloud").mkdir(parents=True, exist_ok=True)
        (dest_dir / "scripts" / "lib").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "cloud" / "dmb_vm_entrypoint.py", dest_dir / "cloud" / "dmb_vm_entrypoint.py")
        shutil.copy2(REPO_ROOT / "scripts" / "results_store.py", dest_dir / "scripts" / "results_store.py")
        for lib_fn in ("__init__.py", "safe_io.py"):
            src_lf = REPO_ROOT / "scripts" / "lib" / lib_fn
            if src_lf.is_file():
                shutil.copy2(src_lf, dest_dir / "scripts" / "lib" / lib_fn)

    payload_dir = dest_dir / ".dmb_payload"
    payload_dir.mkdir(parents=True, exist_ok=True)
    if Path(instruction_path).is_symlink():
        raise ValueError(f"instruction_path must not be a symlink: {instruction_path}")
    shutil.copy2(instruction_path, payload_dir / "instruction.md")
    if prepared_intake_src is not None:
        if agent_mode == "bare":
            raise ValueError("prepared_intake_src cannot be used with agent_mode='bare'")
        raw_src = Path(prepared_intake_src).expanduser()
        if raw_src.is_symlink():
            raise ValueError(f"prepared_intake_src must not be a symlink: {raw_src}")
        src_root = raw_src.resolve()
        src_data = src_root / "data_collected"
        src_contract = src_root / "decision_contract.yaml"
        if not src_data.is_dir() or src_data.is_symlink():
            raise FileNotFoundError(f"Prepared intake source missing data_collected/: {src_data}")
        if not src_contract.is_file() or src_contract.is_symlink():
            raise FileNotFoundError(f"Prepared intake source missing decision_contract.yaml: {src_contract}")
        prep_dst = payload_dir / "prepared_intake"
        prep_dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src_data,
            prep_dst / "data_collected",
            symlinks=False,
            ignore=lambda d, names: [
                n for n in names
                if n in ("__pycache__", ".DS_Store") or n.startswith(".env") or os.path.islink(os.path.join(d, n))
            ],
        )
        shutil.copy2(src_contract, prep_dst / "decision_contract.yaml")
        src_prep_ic = src_root / "intervention_contract.yaml"
        if src_prep_ic.is_symlink():
            raise ValueError(f"Prepared intake intervention_contract.yaml must not be a symlink: {src_prep_ic}")
        if src_prep_ic.is_file():
            shutil.copy2(src_prep_ic, prep_dst / "intervention_contract.yaml")
    if local_data_src is not None:
        if prepared_intake_src is not None:
            raise ValueError("local_data_src cannot be combined with prepared_intake_src")
        if agent_mode == "bare":
            raise ValueError("local_data_src cannot be used with agent_mode='bare'")
        raw_local = Path(local_data_src).expanduser()
        _reject_symlink_ancestors(raw_local, "local_data_src")
        local_root = raw_local.resolve()
        if not local_root.is_dir():
            raise FileNotFoundError(f"local_data_src does not exist or is not a directory: {local_root}")
        dest_res = dest_dir.resolve()
        if local_root == dest_res or local_root in dest_res.parents or dest_res in local_root.parents:
            raise ValueError(f"local_data_src ({local_root}) must not overlap staging dir ({dest_res})")
        local_dst = payload_dir / "local_data"
        shutil.copytree(
            local_root,
            local_dst,
            symlinks=False,
            ignore=lambda d, names: [
                n for n in names
                if n.startswith(".") or n == "__pycache__" or os.path.islink(os.path.join(d, n))
            ],
        )
    if pre_access_seal_src is not None:
        if prepared_intake_src is not None:
            raise ValueError("pre_access_seal_src cannot be combined with prepared_intake_src")
        if agent_mode == "bare":
            raise ValueError("pre_access_seal_src cannot be used with agent_mode='bare'")
        raw_seal = Path(pre_access_seal_src).expanduser()
        _reject_symlink_ancestors(raw_seal, "pre_access_seal_src")
        if _is_forbidden_payload_filename(raw_seal.name):
            raise ValueError(f"BLINDING VIOLATION: pre_access_seal_src uses forbidden name: {raw_seal.name}")
        if not raw_seal.is_file():
            raise FileNotFoundError(f"pre_access_seal_src does not exist: {raw_seal}")
        try:
            import yaml as _yaml
            seal_doc = _yaml.safe_load(raw_seal.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"pre_access_seal_src invalid YAML ({raw_seal}): {exc}") from exc
        if not isinstance(seal_doc, dict) or not seal_doc:
            raise ValueError(f"pre_access_seal_src must be a non-empty YAML mapping: {raw_seal}")
        shutil.copy2(raw_seal.resolve(), payload_dir / "pre_access_holdout_seal.yaml")
    if intervention_contract_src is not None:
        if agent_mode == "bare":
            raise ValueError("intervention_contract_src cannot be used with agent_mode='bare'")
        raw_ic = Path(intervention_contract_src).expanduser()
        _reject_symlink_ancestors(raw_ic, "intervention_contract_src")
        if _is_forbidden_payload_filename(raw_ic.name):
            raise ValueError(f"BLINDING VIOLATION: intervention_contract_src uses forbidden name: {raw_ic.name}")
        if not raw_ic.is_file():
            raise FileNotFoundError(f"intervention_contract_src does not exist: {raw_ic}")
        shutil.copy2(raw_ic.resolve(), payload_dir / "intervention_contract.yaml")
    assert_payload_blinded(dest_dir, task_dir=task_dir)
    return dest_dir


def load_dotenv_to_env(env_file: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Load missing API keys from `.env` into a child process env dict without echoing values."""
    env = dict(os.environ if base_env is None else base_env)
    if not env_file.is_file():
        return env
    for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("export "):
            ln = ln[len("export "):].strip()
        if "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            env.setdefault(k, v)
    return env


def resolve_coiled_python(explicit: str | None = None) -> str:
    """Locate a Python interpreter with `coiled` installed (defaulting to current Python if available)."""
    if explicit:
        return explicit
    env_py = os.environ.get("MA_COILED_PYTHON")
    if env_py and Path(env_py).is_file():
        return env_py
    try:
        import coiled  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    for cand in (
        Path.home() / ".venvs" / "ma-coiled" / "bin" / "python3",
        Path.home() / "coiled-install-test" / ".venv" / "bin" / "python",
        REPO_ROOT / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def build_vm_job_command(
    *,
    cluster_prefix: str,
    job_id: str,
    task_id: str,
    staged_dir: Path,
    vm_job_out: Path,
    store_prefix: str,
    cpu: int,
    memory: str,
    pin_vm_type: str | None,
    cap_usd: float | None = None,
    budget_scope: str | None = None,
    max_hours: float = 16.0,
    mode: str,
    builder_model: str,
    critic_model: str,
    critic_fallback_model: str,
    run_deadline_s: int,
    secret_env_names: list[str],
    every_s: int = 90,
    keep_on_failure: bool = False,
    store_account: str | None = "modelingagentic",
    coiled_python: str | None = None,
    canary_check: bool = False,
    micro_smoke: bool = False,
    agent_mode: str = "v3",
    acquire_cache_mode: str = "",
    acquire_cache_blob_prefix: str = "",
    include_anthropic_key: bool = True,
    stop_after: str | None = None,
    no_upfront_lab: bool = False,
    max_upfront_lab_rounds: int | None = None,
    consortium_timeout_s: int | None = None,
    prepared_intake_rel_dir: str | None = None,
    local_data_rel_dir: str | None = None,
    local_data_exclude_regex: str | None = None,
    pre_access_holdout_seal_rel_path: str | None = None,
    include_scratch_cache: bool = False,
    intervention_contract_rel_path: str | None = None,
) -> list[str]:
    """Construct the exact `cloud/vm_job.py run` invocation for one dedicated Coiled VM study."""
    cmd = [
        resolve_coiled_python(coiled_python),
        str(VM_JOB_PY),
        "run",
        cluster_prefix,
        job_id,
        "--dir",
        str(staged_dir),
        "--out",
        str(vm_job_out),
        "--cpu",
        str(cpu),
        "--memory",
        memory,
        "--max-hours",
        str(max_hours),
        "--store",
        store_prefix,
        "--shutdown-when-stored",
        "--every",
        str(every_s),
    ]
    if cap_usd is not None:
        cmd.extend(["--cap-usd", str(cap_usd)])
    if budget_scope:
        cmd.extend(["--budget-scope", budget_scope])
    if include_anthropic_key:
        cmd.append("--anthropic-key")
    if pin_vm_type:
        cmd.extend(["--pin-vm-type", pin_vm_type])
    if store_account:
        cmd.extend(["--store-account", store_account])
    if keep_on_failure:
        cmd.append("--keep-on-failure")
    if include_scratch_cache or agent_mode in ("bare", "v6"):
        cmd.append("--include-scratch-cache")
    for sname in secret_env_names:
        cmd.extend(["--secret-env", sname])

    cmd.extend([
        "--",
        "python3",
        "cloud/dmb_vm_entrypoint.py",
        "--agent",
        agent_mode,
        "--instruction-file",
        ".dmb_payload/instruction.md",
        "--task-id",
        task_id,
        "--mode",
        mode,
        "--builder-model",
        builder_model,
        "--critic-model",
        critic_model,
        "--critic-fallback-model",
        critic_fallback_model,
        "--run-deadline",
        str(run_deadline_s),
        "--launcher",
        f"coiled_dmb:{job_id}",
    ])
    if canary_check:
        cmd.append("--canary-check")
    if micro_smoke:
        cmd.append("--micro-smoke")
    if include_scratch_cache:
        cmd.append("--include-scratch-cache")
    if agent_mode == "v3":
        eff_cache_mode = str(acquire_cache_mode or "").strip()
        eff_cache_prefix = str(acquire_cache_blob_prefix or "").strip()
        if eff_cache_mode:
            cmd.extend(["--acquire-cache-mode", eff_cache_mode])
        if eff_cache_prefix:
            cmd.extend(["--acquire-cache-blob-prefix", eff_cache_prefix])
        if stop_after:
            cmd.extend(["--stop-after", str(stop_after)])
        if no_upfront_lab:
            cmd.append("--no-upfront-lab")
        if max_upfront_lab_rounds is not None:
            cmd.extend(["--max-upfront-lab-rounds", str(max_upfront_lab_rounds)])
        if consortium_timeout_s is not None:
            cmd.extend(["--consortium-timeout", str(consortium_timeout_s)])
        if prepared_intake_rel_dir:
            cmd.extend(["--prepared-intake-dir", str(prepared_intake_rel_dir)])
        if local_data_rel_dir:
            cmd.extend(["--local-data-dir", str(local_data_rel_dir)])
        if local_data_exclude_regex:
            cmd.extend(["--local-data-exclude-regex", str(local_data_exclude_regex)])
        if pre_access_holdout_seal_rel_path:
            cmd.extend(["--pre-access-holdout-seal", str(pre_access_holdout_seal_rel_path)])
        if intervention_contract_rel_path:
            cmd.extend(["--intervention-contract", str(intervention_contract_rel_path)])
    return cmd


def _rmtree_safe(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        path.unlink()
        return
    if not path.is_dir():
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        path.unlink()
        return

    def _unlock_tree(root_dir: Path) -> None:
        stack = [root_dir]
        while stack:
            cur = stack.pop()
            try:
                st = os.lstat(cur)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                try:
                    os.chmod(cur, stat.S_IMODE(st.st_mode) | 0o700)
                except OSError:
                    pass
                try:
                    with os.scandir(cur) as it:
                        for ent in it:
                            try:
                                if ent.is_symlink():
                                    continue
                                if ent.is_dir(follow_symlinks=False):
                                    stack.append(Path(ent.path))
                                else:
                                    try:
                                        os.chmod(ent.path, 0o600)
                                    except OSError:
                                        pass
                            except OSError:
                                pass
                except OSError:
                    pass

    _unlock_tree(path)

    def _on_err(func: Any, p: str, _exc: Any) -> None:
        try:
            parent = os.path.dirname(p)
            if parent and not os.path.islink(parent):
                os.chmod(parent, 0o700)
            if not os.path.islink(p):
                os.chmod(p, 0o700 if os.path.isdir(p) else 0o600)
            func(p)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_err)
    else:
        shutil.rmtree(path, onerror=_on_err)


def assemble_harbor_trial_dir(
    *,
    vm_out_dir: Path,
    task_id: str,
    sweep_name: str,
    jobs_root: Path,
    trial_suffix: str | None = None,
    builder_model: str = "claude-fable-5-2",
    agent_mode: str = "v3",
) -> Path:
    """Assemble a 100% Harbor-compatible trial directory from a synced `vm_job` output folder.

    Layout matches `dmb grade-e2e`, `dmb judge-trial`, `dmb compare-trials`, and `v4_trace_replay.py`:
      <jobs_root>/<sweep_name>/<task_id[:32]>__<suffix>/
        config.json
        agent/v3_logs/... (or agent/bare_logs/...)
        agent/v3_run.log
        verifier/submission_snapshot/app/...
    """
    suffix = trial_suffix or secrets.token_hex(4)
    trial_name = f"{task_id[:32]}__{suffix}"
    trial_dir = jobs_root / sweep_name / trial_name
    agent_dir = trial_dir / "agent"
    snap_app = trial_dir / "verifier" / "submission_snapshot" / "app"

    if trial_dir.exists():
        _rmtree_safe(trial_dir)
    agent_dir.mkdir(parents=True, exist_ok=True)
    snap_app.parent.mkdir(parents=True, exist_ok=True)

    src_app = vm_out_dir / "app"
    if not src_app.is_dir():
        raise FileNotFoundError(f"Missing synced app/ directory under {vm_out_dir}")
    shutil.copytree(src_app, snap_app, symlinks=False)

    for log_sub in ("v3_logs", "bare_logs"):
        src_logs = vm_out_dir / log_sub
        if src_logs.is_dir():
            shutil.copytree(src_logs, agent_dir / log_sub, symlinks=False)
    for fname in ("v3_run.log", "vm_run_summary.json"):
        fp = vm_out_dir / fname
        if fp.is_file():
            shutil.copy2(fp, agent_dir / fname)

    is_bare = agent_mode == "bare" or ((vm_out_dir / "bare_logs").is_dir() and not (vm_out_dir / "v3_logs").is_dir())
    cfg = {
        "task_id": task_id,
        "sweep_name": sweep_name,
        "launcher": "coiled_dmb_bare" if is_bare else "coiled_dmb",
        "agent": {
            "name": "claude-code" if is_bare else "modeling-agentic-v3",
            "model_name": f"anthropic/bare-{builder_model}" if is_bare else f"anthropic/{builder_model}",
        },
        "collected_at": _utc_now(),
    }
    (trial_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return trial_dir


def _find_v45_stress_truth(dataset_dir: Path, task_id: str) -> Path | None:
    """Return canonical truth JSON path for a v4.5 stress-suite task (no `reference_study.json`), else None."""
    tests_dir = dataset_dir / task_id / "tests"
    if not tests_dir.is_dir() or tests_dir.is_symlink():
        return None
    if (tests_dir / "reference_study.json").is_file():
        return None
    for cand in (tests_dir / "_truth" / "truth.json", tests_dir / "canonical_truth.json"):
        if cand.is_file() and not cand.is_symlink():
            return cand
    return None


def grade_assembled_trial(
    *,
    trial_dir: Path,
    task_id: str,
    dataset_dir: Path,
    dmb_bin: Path,
    skip_reproduce: bool = False,
    repo_tree: Path | None = None,
) -> dict[str, Any]:
    """Grade an assembled trial dir (`dmb grade-e2e` or `v45_stress` grader) and emit `dmb_report.json` + `reward.json`."""
    snap_app = trial_dir / "verifier" / "submission_snapshot" / "app"
    ver_dir = trial_dir / "verifier"
    report_path = ver_dir / "dmb_report.json"

    grade_env = dict(os.environ)
    grade_env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    grade_env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    grade_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    grade_env.setdefault("DMB_REPRODUCE_TIMEOUT_SEC", "900")

    stress_truth = _find_v45_stress_truth(dataset_dir, task_id)
    if stress_truth is not None:
        dmb_repo = dataset_dir.parent
        py_bin = next(
            (str(c) for c in (dmb_bin.parent / "python", dmb_bin.parent / "python3") if c.is_file()),
            sys.executable,
        )
        pp_parts = [str(dmb_repo)]
        if repo_tree and repo_tree.is_dir():
            pp_parts.append(str(repo_tree))
        if prev_pp := grade_env.get("PYTHONPATH", ""):
            pp_parts.append(prev_pp)
        grade_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        cmd = [
            py_bin,
            "-m",
            "generators.v45_stress.grade_stress_suite",
            "--task",
            task_id,
            "--workspace",
            str(snap_app),
            "--truth",
            str(stress_truth),
            "--out-report",
            str(report_path),
            "--out-logs-dir",
            str(ver_dir),
        ]
        if skip_reproduce:
            cmd.append("--skip-repro")
        cp = subprocess.run(cmd, capture_output=True, text=True, env=grade_env, cwd=str(dmb_repo), timeout=1200)
        (ver_dir / "grade_e2e.log").write_text(cp.stdout + "\n--- STDERR ---\n" + cp.stderr, encoding="utf-8")
        # Stress grader exits 0 on pass, 1 on legitimate benchmark fail (after writing report_path), >1 or missing report on crash
        if cp.returncode not in (0, 1) or not report_path.is_file():
            raise RuntimeError(f"v45 stress grader failed (rc={cp.returncode}): {(cp.stderr or cp.stdout)[-600:]}")
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(rep, dict) or "overall_score" not in rep or "passed" not in rep:
            raise RuntimeError(f"v45 stress grader produced malformed report at {report_path}")
        score = float(rep.get("overall_score") or 0.0)
        rep.setdefault("quality", score)
        rep.setdefault("quality_gated", score if rep.get("passed") else 0.0)
        rep.setdefault("quality_living", score)
        rep.setdefault("contaminated", False)
        rep.setdefault("needs_adjudication", False)
        rep.setdefault("tier_rank", 1 if rep.get("passed") else 0)
        report_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        reward = {
            "contaminated": int(bool(rep.get("contaminated"))),
            "needs_adjudication": int(bool(rep.get("needs_adjudication"))),
            "passed": bool(rep.get("passed")),
            "quality": rep["quality"],
            "quality_gated": rep["quality_gated"],
            "quality_living": rep["quality_living"],
            "reward": score,
            "tier_rank": rep["tier_rank"],
        }
        (ver_dir / "reward.json").write_text(json.dumps(reward, indent=2) + "\n", encoding="utf-8")
        (ver_dir / "reward.txt").write_text(f"{score:.6f}\n", encoding="utf-8")
        return rep

    cmd = [
        str(dmb_bin),
        "grade-e2e",
        task_id,
        str(snap_app / "output"),
        "--workspace-dir",
        str(snap_app),
        "--tasks-dir",
        str(dataset_dir),
        "--out",
        str(report_path),
    ]
    if skip_reproduce:
        cmd.append("--skip-reproduce")
    if repo_tree and repo_tree.is_dir():
        prev_pp = grade_env.get("PYTHONPATH", "")
        grade_env["PYTHONPATH"] = str(repo_tree) + (os.pathsep + prev_pp if prev_pp else "")
    cp = subprocess.run(cmd, capture_output=True, text=True, env=grade_env, timeout=1200)
    (ver_dir / "grade_e2e.log").write_text(cp.stdout + "\n--- STDERR ---\n" + cp.stderr, encoding="utf-8")
    if cp.returncode != 0 or not report_path.is_file():
        raise RuntimeError(f"dmb grade-e2e failed (rc={cp.returncode}): {(cp.stderr or cp.stdout)[-600:]}")
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    reward = {
        "contaminated": int(bool(rep.get("contaminated"))),
        "needs_adjudication": int(bool(rep.get("needs_adjudication"))),
        "quality": rep.get("quality", 0.0),
        "quality_gated": rep.get("quality_gated", 0.0),
        "quality_living": rep.get("quality_living", 0.0),
        "reward": rep.get("quality_living", rep.get("quality_gated", 0.0)),
        "tier_rank": rep.get("tier_rank", 0),
    }
    (ver_dir / "reward.json").write_text(json.dumps(reward, indent=2) + "\n", encoding="utf-8")
    return rep


def _git_head_sha(repo_tree: Path) -> str | None:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_tree), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        sha = (cp.stdout or "").strip()
        return sha if (cp.returncode == 0 and len(sha) >= 7) else None
    except Exception:
        return None


def _git_is_dirty(repo_tree: Path) -> bool | None:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_tree), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return bool((cp.stdout or "").strip()) if cp.returncode == 0 else None
    except Exception:
        return None


def _tree_payload_digest(root: Path) -> str:
    """Deterministic SHA-256 digest of regular files under `root` for manifest provenance before staged/ pruning."""
    h = hashlib.sha256()
    if not root.is_dir() or root.is_symlink():
        return h.hexdigest()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root).as_posix()
        fh = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                fh.update(chunk)
        h.update(f"{rel}:{fh.hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


def _job_storage_verified(vm_local_dir: Path, rc: int | None) -> bool:
    """Fail-closed check: True ONLY when rc==0, state.json exists (non-symlink), state=='done', and stored.verified is True."""
    if rc != 0 or vm_local_dir.is_symlink():
        return False
    st_p = vm_local_dir / "state.json"
    if not st_p.is_file() or st_p.is_symlink():
        return False
    try:
        st = json.loads(st_p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False
    if not isinstance(st, dict) or st.get("state") != "done":
        return False
    stored = st.get("stored")
    return isinstance(stored, dict) and stored.get("verified") is True


def prune_staged_tree(sweep_dir: Path, *, job_ids: list[str] | tuple[str, ...] | None = None) -> dict[str, int]:
    """Remove ONLY the specified verified `sweep_dir/staged/<job_id>` directories (never wiping sibling/concurrent launches)."""
    staged_root = sweep_dir / "staged"
    if not staged_root.is_dir() or staged_root.is_symlink():
        return {"files_removed": 0, "bytes_freed": 0}
    targets = (
        [staged_root / jid for jid in job_ids if jid and "/" not in jid and jid not in (".", "..")]
        if job_ids is not None
        else [p for p in sorted(staged_root.iterdir()) if p.is_dir() and not p.is_symlink()]
    )
    files_removed = 0
    bytes_freed = 0
    for tdir in targets:
        if not tdir.is_dir() or tdir.is_symlink():
            continue
        for p in tdir.rglob("*"):
            if p.is_file() and not p.is_symlink():
                try:
                    bytes_freed += p.stat().st_size
                    files_removed += 1
                except OSError:
                    pass
        _rmtree_safe(tdir)
    # Remove empty staged/ parent only when no other launches' dirs remain
    try:
        if staged_root.is_dir() and not any(staged_root.iterdir()):
            staged_root.rmdir()
    except OSError:
        pass
    return {"files_removed": files_removed, "bytes_freed": bytes_freed}


def _has_symlink_ancestor(path: Path, stop_at: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == stop_at or cur.parent == cur:
            return False
        cur = cur.parent


def deduplicate_sweep_data_collected(jobs_meta: dict[str, Any]) -> dict[str, int]:
    """Hardlink byte-identical `app/data_collected/` files across DISTINCT completed sibling studies, marking shared inodes read-only."""
    stats = {"files_hardlinked": 0, "bytes_saved": 0}
    seen_by_key: dict[tuple[int, int, str], tuple[str, Path]] = {}
    linked_in_study: set[tuple[str, tuple[int, int, str]]] = set()
    for jid in sorted(jobs_meta):
        info = jobs_meta[jid]
        if info.get("status") != "completed":
            continue
        vm_local = Path(info["vm_local_dir"])
        data_dir = vm_local / "out" / "app" / "data_collected"
        if not data_dir.is_dir() or _has_symlink_ancestor(data_dir, vm_local):
            continue
        for p in sorted(data_dir.rglob("*")):
            if not p.is_file() or p.is_symlink() or _has_symlink_ancestor(p.parent, data_dir):
                continue
            try:
                st = p.stat()
                if st.st_size < 4096:
                    continue
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    while chunk := fh.read(1024 * 1024):
                        h.update(chunk)
                mode_perm = stat.S_IMODE(st.st_mode)
                key = (st.st_dev, mode_perm, h.hexdigest())
                canon_ent = seen_by_key.get(key)
                if canon_ent is None:
                    seen_by_key[key] = (jid, p)
                    continue
                canon_jid, canon = canon_ent
                # Never hardlink two files within the same study (even transitively through another study's canonical file)
                if canon_jid == jid or (jid, key) in linked_in_study or os.path.samefile(canon, p):
                    continue
                tmp_lnk = p.parent / f".hl.{secrets.token_hex(6)}.tmp"
                try:
                    os.link(canon, tmp_lnk)
                    # Clear write bits on shared inode so accidental local edits cannot silently mutate sibling studies
                    os.chmod(canon, mode_perm & ~0o222)
                    os.replace(tmp_lnk, p)
                    linked_in_study.add((jid, key))
                    stats["files_hardlinked"] += 1
                    if st.st_nlink == 1:
                        stats["bytes_saved"] += st.st_size
                except OSError:
                    try:
                        tmp_lnk.unlink(missing_ok=True)
                    except OSError:
                        pass
            except OSError:
                continue
    return stats


def _manifest_path(out_root: Path, sweep: str) -> Path:
    return out_root / sweep / "sweep_manifest.json"


def _write_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = _utc_now()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_acquire_cache_blob_prefix(
    blob_prefix: str,
    store_account: str,
    *,
    check_remote: bool = True,
    service: Any | None = None,
) -> str:
    """Validate `<container>/<prefix>` syntax and (when live-launching) verify the Azure Blob container exists."""
    cleaned = str(blob_prefix or "").strip().strip("/")
    if not cleaned:
        return ""
    if "/" not in cleaned or not cleaned.partition("/")[0] or not cleaned.partition("/")[2]:
        raise SystemExit(
            f"--acquire-cache-blob-prefix={blob_prefix!r} must be '<container>/<prefix>' "
            f"(e.g. {DEFAULT_ACQUIRE_CACHE_BLOB_PREFIX!r})"
        )
    if not check_remote:
        return cleaned
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from v3.lib.acquire_cache import check_blob_container

    status, detail = check_blob_container(store_account, cleaned, service=service)
    if status == "invalid_prefix":
        raise SystemExit(f"Invalid --acquire-cache-blob-prefix: {detail}")
    if status == "missing_container":
        raise SystemExit(
            f"Azure Blob L2 cache misconfigured: {detail}. "
            f"Pass e.g. --acquire-cache-blob-prefix {DEFAULT_ACQUIRE_CACHE_BLOB_PREFIX}"
        )
    if status == "unchecked":
        print(
            f"[WARN] Could not verify Azure Blob L2 cache container for {store_account}/{cleaned} ({detail}); continuing.",
            flush=True,
        )
    else:
        print(f"[ACQUIRE-CACHE] Verified Azure Blob L2 container: {detail}", flush=True)
    return cleaned


def cmd_launch(args: argparse.Namespace) -> int:
    sweep = _slug(args.sweep, max_len=28)
    dmb_root = Path(args.dmb_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    repo_tree = Path(args.tree).expanduser().resolve()
    env_file = Path(args.env_file).expanduser().resolve()
    tasks_dir_override = Path(args.tasks_dir).expanduser().resolve() if args.tasks_dir else None

    raw_tasks = getattr(args, "tasks", None) or ""
    raw_instr = getattr(args, "instruction_file", None)
    task_ids = [t.strip() for t in raw_tasks.split(",") if t.strip()]
    if bool(task_ids) == bool(raw_instr):
        raise SystemExit("Provide exactly one of --tasks or --instruction-file")

    local_data_src: Path | None = None
    if getattr(args, "local_data_dir", None):
        raw_ld = Path(args.local_data_dir).expanduser()
        try:
            _reject_symlink_ancestors(raw_ld, "--local-data-dir")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if not raw_ld.is_dir():
            raise SystemExit(f"--local-data-dir does not exist or is not a directory: {raw_ld}")
        local_data_src = raw_ld.resolve()
    if getattr(args, "local_data_exclude_regex", None):
        try:
            re.compile(str(args.local_data_exclude_regex), re.I)
        except re.error as exc:
            raise SystemExit(f"--local-data-exclude-regex invalid regex: {exc}") from exc

    intervention_contract_src: Path | None = None
    if getattr(args, "intervention_contract", None):
        raw_ic = Path(args.intervention_contract).expanduser()
        cur_p = raw_ic if raw_ic.is_absolute() else (Path.cwd() / raw_ic)
        mac_sys_links = frozenset({"/var", "/tmp", "/etc"})
        while True:
            if cur_p.is_symlink() and str(cur_p) not in mac_sys_links:
                raise SystemExit(f"--intervention-contract must not be or traverse a symlink: {raw_ic}")
            if cur_p.parent == cur_p:
                break
            cur_p = cur_p.parent
        if raw_ic.name.lower() in FORBIDDEN_PAYLOAD_NAMES:
            raise SystemExit(f"BLINDING VIOLATION: --intervention-contract uses forbidden file name: {raw_ic.name}")
        if not raw_ic.is_file():
            raise SystemExit(f"--intervention-contract does not exist: {raw_ic}")
        try:
            sys.path.insert(0, str(repo_tree))
            from v3 import verifier as _v3_verifier
            ic_doc = _v3_verifier._load_yaml_strict_unique(raw_ic.read_text(encoding="utf-8"))
            ic_hard, _, _ = _v3_verifier.validate_intervention_contract_doc(ic_doc)
        except Exception as exc:
            raise SystemExit(f"--intervention-contract parse/validation error ({raw_ic}): {exc}") from exc
        if ic_hard:
            raise SystemExit(f"--intervention-contract schema invalid: {'; '.join(ic_hard)}")
        intervention_contract_src = raw_ic.resolve()

    child_env = load_dotenv_to_env(env_file)
    agent_mode = getattr(args, "agent", "v3")
    prep_map = parse_prepared_intake_map(getattr(args, "prepared_intake_map", None))
    if agent_mode == "bare" and (args.canary_check or args.micro_smoke or getattr(args, "stop_after", None) or prep_map or local_data_src is not None or intervention_contract_src is not None):
        raise SystemExit("--agent bare cannot be combined with --canary-check, --micro-smoke, --stop-after, --prepared-intake-map, --local-data-dir, or --intervention-contract")
    if prep_map and local_data_src is not None:
        raise SystemExit("--local-data-dir cannot be combined with --prepared-intake-map")
    eff_cache_mode = str(getattr(args, "acquire_cache_mode", "") or "").strip()
    eff_cache_prefix = str(getattr(args, "acquire_cache_blob_prefix", "") or "").strip()
    if agent_mode != "bare" and eff_cache_mode in ("readonly", "readwrite") and not eff_cache_prefix:
        eff_cache_prefix = DEFAULT_ACQUIRE_CACHE_BLOB_PREFIX
    if agent_mode != "bare" and eff_cache_prefix and eff_cache_mode != "off":
        eff_cache_prefix = validate_acquire_cache_blob_prefix(
            eff_cache_prefix,
            args.store_account,
            check_remote=not args.dry_run,
        )
    secret_names = [] if agent_mode == "bare" else ["OPENAI_API_KEY"]
    for opt_k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "OPENAI_BASE_URL"):
        if child_env.get(opt_k):
            secret_names.append(opt_k)
    use_anthropic_key = bool(child_env.get("ANTHROPIC_API_KEY") or not child_env.get("ANTHROPIC_AUTH_TOKEN"))

    # Optional cluster name prefix when --budget-scope is explicitly supplied (never required; Issue #567)
    scope_prefix_map = {"ev": "ev", "wmt": "wmt", "f6": "f6", "sv": "sv"}
    raw_scope = str(getattr(args, "budget_scope", "") or "").strip()
    scope_pfx = scope_prefix_map.get(raw_scope, raw_scope)

    # Pre-resolve and pre-validate ALL study specs before creating sweep_dir or staging any payload!
    if raw_instr:
        instr_p = Path(raw_instr).expanduser()
        try:
            _reject_symlink_ancestors(instr_p, "--instruction-file")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        instr_p = instr_p.resolve()
        if not instr_p.is_file():
            raise SystemExit(f"--instruction-file does not exist: {instr_p}")
        custom_tid = _slug(instr_p.stem, max_len=32) or "custom-study"
        study_specs: list[tuple[str, Path, Path | None, Path | None]] = [(custom_tid, instr_p, None, None)]
    else:
        study_specs = []
        for tid in task_ids:
            tdir, ds_dir = locate_task_dir(tid, dmb_root=dmb_root, tasks_dir=tasks_dir_override)
            study_specs.append((tid, tdir / "instruction.md", ds_dir, tdir))

    resolved_studies: list[tuple[str, Path, Path | None, Path | None, Path | None, Path | None, Path | None]] = []
    for tid, instr_path, ds_dir, task_dir in study_specs:
        prep_src = prep_map.get(tid)
        task_ld = _detect_task_local_data(task_dir) if task_dir is not None else None
        task_seal = _detect_task_pre_access_seal(task_dir) if task_dir is not None else None
        if task_ld is not None:
            if agent_mode == "bare":
                raise SystemExit(
                    f"Task {tid!r} ships bundled local_data ({task_ld}), which is not supported in --agent bare mode"
                )
            if local_data_src is not None:
                raise SystemExit(
                    f"Task {tid!r} ships bundled local_data ({task_ld}); cannot silently override with --local-data-dir"
                )
        if task_seal is not None and agent_mode == "bare":
            raise SystemExit(
                f"Task {tid!r} ships pre_access_holdout_seal.yaml ({task_seal}), which is not supported in --agent bare mode"
            )
        eff_local_data_src = local_data_src if local_data_src is not None else (None if prep_src is not None else task_ld)
        eff_pre_seal_src = None if prep_src is not None else task_seal
        resolved_studies.append((tid, instr_path, ds_dir, task_dir, prep_src, eff_local_data_src, eff_pre_seal_src))

    sweep_dir = out_root / sweep
    sweep_dir.mkdir(parents=True, exist_ok=True)
    mpath = _manifest_path(out_root, sweep)

    jobs_meta: dict[str, Any] = {}
    launch_plan: list[tuple[str, list[str], Path, Path]] = []

    for tid, instr_path, ds_dir, task_dir, prep_src, eff_local_data_src, eff_pre_seal_src in resolved_studies:
        short = _slug(tid.removeprefix("tier3-"), max_len=16)
        jid_pfx = f"bare-{short[:11]}" if agent_mode == "bare" else short
        job_id = f"{jid_pfx}-{secrets.token_hex(2)}"
        prefix_head = f"{scope_pfx}-" if scope_pfx else ""
        cluster_prefix = f"{prefix_head}{'bare' if agent_mode == 'bare' else 'dmb'}-{short}"[:28].rstrip("-")
        staged = stage_blinded_payload(
            repo_tree=repo_tree,
            instruction_path=instr_path,
            dest_dir=sweep_dir / "staged" / job_id,
            agent_mode=agent_mode,
            prepared_intake_src=prep_src,
            local_data_src=eff_local_data_src,
            pre_access_seal_src=eff_pre_seal_src,
            intervention_contract_src=intervention_contract_src,
            task_dir=task_dir,
        )
        payload_sha = _tree_payload_digest(staged / ".dmb_payload")
        include_cache = bool(getattr(args, "include_scratch_cache", False))
        vm_out_root = sweep_dir / "vm_jobs"
        store_prefix = f"outputs/dmb/{sweep}/{job_id}"
        cmd = build_vm_job_command(
            cluster_prefix=cluster_prefix,
            job_id=job_id,
            task_id=tid,
            staged_dir=staged,
            vm_job_out=vm_out_root,
            store_prefix=store_prefix,
            cpu=args.cpu,
            memory=args.memory,
            pin_vm_type=args.pin_vm_type,
            cap_usd=args.cap_usd_per_vm,
            budget_scope=args.budget_scope,
            max_hours=args.max_hours,
            mode=args.mode,
            builder_model=args.builder_model,
            critic_model=args.critic_model,
            critic_fallback_model=args.critic_fallback_model,
            run_deadline_s=args.run_deadline,
            secret_env_names=secret_names,
            every_s=args.poll_every,
            keep_on_failure=args.keep_on_failure,
            store_account=args.store_account,
            coiled_python=args.coiled_python,
            canary_check=args.canary_check,
            micro_smoke=args.micro_smoke,
            agent_mode=agent_mode,
            acquire_cache_mode=eff_cache_mode,
            acquire_cache_blob_prefix=eff_cache_prefix,
            include_anthropic_key=use_anthropic_key,
            stop_after=getattr(args, "stop_after", None),
            no_upfront_lab=bool(getattr(args, "no_upfront_lab", False)),
            max_upfront_lab_rounds=getattr(args, "max_upfront_lab_rounds", None),
            consortium_timeout_s=getattr(args, "consortium_timeout", None),
            prepared_intake_rel_dir=".dmb_payload/prepared_intake" if prep_src is not None else None,
            local_data_rel_dir=".dmb_payload/local_data" if eff_local_data_src is not None else None,
            local_data_exclude_regex=getattr(args, "local_data_exclude_regex", None),
            pre_access_holdout_seal_rel_path=".dmb_payload/pre_access_holdout_seal.yaml" if eff_pre_seal_src is not None else None,
            include_scratch_cache=include_cache,
            intervention_contract_rel_path=".dmb_payload/intervention_contract.yaml" if intervention_contract_src is not None else None,
        )
        log_p = sweep_dir / "logs" / f"{job_id}.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        jobs_meta[job_id] = {
            "task_id": tid,
            "dataset_dir": str(ds_dir) if ds_dir is not None else None,
            "cluster_prefix": cluster_prefix,
            "job_id": job_id,
            "vm_job_out_root": str(vm_out_root),
            "vm_local_dir": str(vm_out_root / cluster_prefix / job_id),
            "store_prefix": store_prefix,
            "log_path": str(log_p),
            "payload_sha256": payload_sha,
            "prepared_intake_src": str(prep_src) if prep_src is not None else None,
            "local_data_src": str(eff_local_data_src) if eff_local_data_src is not None else None,
            "pre_access_holdout_seal_src": str(eff_pre_seal_src) if eff_pre_seal_src is not None else None,
            "intervention_contract_src": str(intervention_contract_src) if intervention_contract_src is not None else None,
            "status": "dry_run" if args.dry_run else "launching",
            "returncode": None,
            "trial_dir": None,
        }
        launch_plan.append((job_id, cmd, log_p, repo_tree))

    manifest = {
        "sweep": sweep,
        "agent": agent_mode,
        "created_at": _utc_now(),
        "repo_tree": str(repo_tree),
        "repo_git_sha": _git_head_sha(repo_tree),
        "repo_git_dirty": _git_is_dirty(repo_tree),
        "dmb_root": str(dmb_root),
        "vm_spec": {"cpu": args.cpu, "memory": args.memory, "pin_vm_type": args.pin_vm_type},
        "budget_scope": args.budget_scope,
        "cap_usd_per_vm": args.cap_usd_per_vm,
        "max_hours": args.max_hours,
        "builder_model": args.builder_model,
        "critic_model": args.critic_model,
        "include_scratch_cache": bool(getattr(args, "include_scratch_cache", False)),
        "keep_staged": bool(getattr(args, "keep_staged", False)),
        "jobs": jobs_meta,
    }
    _write_manifest(mpath, manifest)

    if args.dry_run:
        print(f"[DRY-RUN] Staged & verified blinded payloads for {len(launch_plan)} study(s) under {sweep_dir}:")
        for job_id, cmd, _, _ in launch_plan:
            print(f"  - {job_id} ({jobs_meta[job_id]['task_id']}): {' '.join(cmd[:14])} ...")
        print(f"[DRY-RUN] Manifest written to {mpath}. Zero cloud calls made.")
        return 0

    def _run_one(item: tuple[str, list[str], Path, Path]) -> tuple[str, int, float]:
        jid, cmd, lp, run_cwd = item
        t0 = time.monotonic()
        with lp.open("w", encoding="utf-8") as fh:
            cp = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=child_env, cwd=str(run_cwd))
        return jid, cp.returncode, round(time.monotonic() - t0, 1)

    print(f"[COILED-SWEEP] Launching {len(launch_plan)} dedicated Coiled VM(s) in parallel (sweep={sweep})...", flush=True)
    rc_all = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(launch_plan)) as ex:
        futs = [ex.submit(_run_one, item) for item in launch_plan]
        for f in concurrent.futures.as_completed(futs):
            jid, rc, dt = f.result()
            manifest["jobs"][jid]["status"] = "completed" if rc == 0 else "failed"
            manifest["jobs"][jid]["returncode"] = rc
            manifest["jobs"][jid]["elapsed_s"] = dt
            _write_manifest(mpath, manifest)
            print(f"[COILED-SWEEP] {jid} ({manifest['jobs'][jid]['task_id']}): rc={rc} in {dt}s", flush=True)
            if rc != 0:
                rc_all = 1

    # Deduplicate identical data_collected/ files across sibling completed studies in the sweep
    dedup_stats = deduplicate_sweep_data_collected(manifest["jobs"])
    if dedup_stats["files_hardlinked"]:
        manifest["data_collected_dedup"] = dedup_stats
        print(
            f"[COILED-SWEEP] Deduplicated {dedup_stats['files_hardlinked']} identical data_collected/ file(s) "
            f"({dedup_stats['bytes_saved'] / 1e6:.1f} MB saved via hardlinks)",
            flush=True,
        )

    # Auto-prune ONLY this launch's staged/<job_id> dirs once verified in storage (skip if --keep-staged or dirty tree)
    verified_jids = [
        jid for jid, info in manifest["jobs"].items()
        if _job_storage_verified(Path(info["vm_local_dir"]), info.get("returncode"))
    ]
    all_verified = rc_all == 0 and bool(manifest["jobs"]) and len(verified_jids) == len(manifest["jobs"])
    if all_verified and not getattr(args, "keep_staged", False) and manifest.get("repo_git_dirty") is not True:
        pruned = prune_staged_tree(sweep_dir, job_ids=verified_jids)
        manifest["staged_pruned_at"] = _utc_now()
        manifest["staged_pruned"] = pruned
        print(
            f"[COILED-SWEEP] Pruned staged/ for {len(verified_jids)} verified job(s) ({pruned['files_removed']} files, "
            f"{pruned['bytes_freed'] / 1e6:.1f} MB freed; provenance saved in sweep_manifest.json)",
            flush=True,
        )
    _write_manifest(mpath, manifest)
    return rc_all


def cmd_status(args: argparse.Namespace) -> int:
    mpath = _manifest_path(Path(args.out_root).expanduser().resolve(), _slug(args.sweep, max_len=28))
    if not mpath.is_file():
        raise SystemExit(f"Manifest not found: {mpath}")
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    print(f"Sweep: {doc['sweep']} | Updated: {doc.get('updated_at')} | VM: {doc.get('vm_spec')}")
    for jid, info in doc.get("jobs", {}).items():
        vm_out = Path(info["vm_local_dir"]) / "out"
        has_meta = (vm_out / "v3_logs" / "v3_run_meta.json").is_file()
        print(
            f"  {jid:24s} task={info['task_id']:38s} status={str(info['status']):10s} "
            f"rc={info.get('returncode')} meta={has_meta} trial={info.get('trial_dir')}"
        )
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    sweep = _slug(args.sweep, max_len=28)
    out_root = Path(args.out_root).expanduser().resolve()
    mpath = _manifest_path(out_root, sweep)
    if not mpath.is_file():
        raise SystemExit(f"Manifest not found: {mpath}")
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    dmb_root = Path(args.dmb_root or doc.get("dmb_root") or DEFAULT_DMB_ROOT).expanduser().resolve()
    jobs_root = dmb_root / "jobs"
    dmb_bin = dmb_root / ".venv" / "bin" / "dmb"

    failures = 0
    agent_mode = str(doc.get("agent") or "v3")
    jobs_dict = doc.get("jobs", {})
    only_job = getattr(args, "job_id", None)
    if only_job and only_job not in jobs_dict:
        print(f"[COLLECT-FAIL] unknown --job-id {only_job!r}; available: {sorted(jobs_dict.keys())}")
        return 1
    for jid, info in jobs_dict.items():
        if only_job and jid != only_job:
            continue
        vm_out = Path(info["vm_local_dir"]) / "out"
        if not (vm_out / "app").is_dir():
            print(f"[SKIP] {jid}: no synced app/ at {vm_out}")
            if only_job:
                failures += 1
            continue
        trial_dir = assemble_harbor_trial_dir(
            vm_out_dir=vm_out,
            task_id=info["task_id"],
            sweep_name=f"coiled-{sweep}",
            jobs_root=jobs_root,
            trial_suffix=jid.split("-")[-1],
            builder_model=doc.get("builder_model", "claude-fable-5-2"),
            agent_mode=agent_mode,
        )
        info["trial_dir"] = str(trial_dir)
        print(f"[COLLECT] {jid} -> {trial_dir}")
        if not args.skip_grade:
            if not info.get("dataset_dir"):
                print(f"  [SKIP-GRADE] {jid}: no dataset_dir recorded (custom instruction-file run)")
                continue
            # Grade against the exact staged code snapshot if kept, else fall back to recorded repo_tree (verifying git SHA!)
            staged_tree = out_root / sweep / "staged" / jid
            fallback_tree = Path(doc["repo_tree"]) if doc.get("repo_tree") else REPO_ROOT
            if agent_mode == "bare":
                grade_tree = None
            elif staged_tree.is_dir():
                grade_tree = staged_tree
            else:
                grade_tree = fallback_tree if fallback_tree.is_dir() else REPO_ROOT
                want_sha = doc.get("repo_git_sha")
                cur_sha = _git_head_sha(grade_tree)
                if want_sha and cur_sha and cur_sha != want_sha:
                    print(
                        f"  [WARN] staged/{jid} was pruned and fallback tree {grade_tree} is at {cur_sha[:10]} "
                        f"!= launch git SHA {str(want_sha)[:10]}; pass --keep-staged if grading dirty/drifted trees",
                        flush=True,
                    )
            try:
                rep = grade_assembled_trial(
                    trial_dir=trial_dir,
                    task_id=info["task_id"],
                    dataset_dir=Path(info["dataset_dir"]),
                    dmb_bin=dmb_bin,
                    skip_reproduce=args.skip_reproduce,
                    repo_tree=grade_tree,
                )
                print(
                    f"  [GRADE] {info['task_id']}: quality={rep.get('quality')} "
                    f"gated={rep.get('quality_gated')} living={rep.get('quality_living')} "
                    f"contam={rep.get('contaminated')}"
                )
            except Exception as exc:
                failures += 1
                print(f"  [GRADE-FAIL] {jid}: {exc}")
    _write_manifest(mpath, doc)
    return 1 if failures else 0


def cmd_down(args: argparse.Namespace) -> int:
    sweep = _slug(args.sweep, max_len=28)
    mpath = _manifest_path(Path(args.out_root).expanduser().resolve(), sweep)
    if not mpath.is_file():
        raise SystemExit(f"Manifest not found: {mpath}")
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    for jid, info in doc.get("jobs", {}).items():
        cmd = [
            resolve_coiled_python(getattr(args, "coiled_python", None)),
            str(VM_JOB_PY),
            "down",
            info["cluster_prefix"],
            jid,
            "--out",
            info["vm_job_out_root"],
        ]
        print(f"[DOWN] {' '.join(cmd)}")
        subprocess.run(cmd, check=False)
    return 0


def _resolve_live_sweep_arg(raw: str, out_root: Path) -> Path:
    """Resolve a `--sweep` argument without CWD shadowing, symlink traversal, or out_root escape."""
    text = str(raw or "").strip()
    if not text:
        raise SystemExit("Empty --sweep value")
    is_path_like = ("/" in text) or ("\\" in text) or text.startswith((".", "~"))
    if is_path_like:
        p = Path(text).expanduser()
        if p.is_symlink() or not p.is_dir():
            raise SystemExit(f"Sweep directory not found or is a symlink: {p}")
        return p
    slug = _slug(text, max_len=28)
    for rel_name in (slug, text):
        if "/" in rel_name or "\\" in rel_name or rel_name in (".", ".."):
            continue
        cand = out_root / rel_name
        if cand.is_symlink():
            raise SystemExit(f"Refusing symlinked sweep directory: {cand}")
        if cand.is_dir():
            try:
                if not cand.resolve().is_relative_to(out_root.resolve()):
                    raise SystemExit(f"Sweep path escapes --out-root: {cand}")
            except OSError as exc:
                raise SystemExit(f"Invalid sweep path {cand}: {exc}") from exc
            return cand
    raise SystemExit(f"Sweep directory not found under {out_root}: {text}")


def cmd_live(args: argparse.Namespace) -> int:
    raw_out = Path(args.out_root).expanduser()
    if raw_out.is_symlink():
        raise SystemExit(f"Refusing symlinked --out-root: {raw_out}")
    out_root = raw_out
    raw_sweeps = list(getattr(args, "sweep", None) or [])
    watch_all = bool(getattr(args, "all", False))
    sweep_dirs: list[Path] = []
    for raw in raw_sweeps:
        sweep_dirs.append(_resolve_live_sweep_arg(str(raw), out_root))
    sweeps_root: Path | None = None
    if watch_all or not sweep_dirs:
        if not out_root.is_dir():
            raise SystemExit(f"Sweeps root directory not found: {out_root}")
        sweeps_root = out_root

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from v3.calibration_dashboard import serve_live_dashboard

    return serve_live_dashboard(
        sweep_dirs=sweep_dirs or None,
        sweeps_root=sweeps_root,
        max_runs=int(getattr(args, "max_runs", 16)),
        host=str(getattr(args, "host", "127.0.0.1")),
        port=int(getattr(args, "port", 8765)),
        poll_interval_s=int(getattr(args, "interval", 15)),
        open_browser=bool(getattr(args, "open_browser", False)),
    )


def cmd_pack(args: argparse.Namespace) -> int:
    raw_out = Path(args.out_root).expanduser()
    if raw_out.is_symlink():
        raise SystemExit(f"Refusing symlinked --out-root: {raw_out}")
    raw_sweeps = list(getattr(args, "sweep", None) or [])
    if not raw_sweeps:
        raise SystemExit("Provide at least one --sweep to pack")
    sweep_dirs = [_resolve_live_sweep_arg(str(raw), raw_out) for raw in raw_sweeps]
    out_zip = Path(args.out).expanduser() if getattr(args, "out", None) else (Path.cwd() / f"{_slug('_'.join(d.name for d in sweep_dirs), max_len=48)}_bundle.zip")

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from v3.calibration_dashboard import pack_run_bundle

    zip_path, man = pack_run_bundle(
        out_zip,
        sweep_dirs=sweep_dirs,
        max_runs=int(getattr(args, "max_runs", 0)),
        include_media=bool(getattr(args, "include_media", False)),
    )
    mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
    print(f"[PACK] Wrote {zip_path} ({mb} MB, {len(man['runs'])} run(s), {man['total_files']} files)", flush=True)
    print(f"[PACK] Offline view: unzip {zip_path.name} && open {man['bundle_root']}/calibration_dashboard.html", flush=True)
    print(f"[PACK] Local server: python3 -m v3.calibration_dashboard --sweep-dir ./{man['bundle_root']} --serve --open", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Parallel Coiled VM benchmark runner for modeling-agentic v3.7/v4")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("launch", help="Stage blinded payloads and launch N studies in parallel on Coiled VMs")
    p_l.add_argument("--sweep", required=True, help="Short sweep tag (e.g. v37-coiled-b1)")
    p_l.add_argument("--tasks", default=None, help="Comma-separated DMB task IDs (mutually exclusive with --instruction-file)")
    p_l.add_argument("--instruction-file", default=None, help="Path to a custom study instruction markdown file (mutually exclusive with --tasks)")
    p_l.add_argument("--local-data-dir", default=None, help="Optional local folder of scientific papers & datasets to bundle and upload to the VM")
    p_l.add_argument("--local-data-exclude-regex", default=None, help="Optional case-insensitive regex to exclude matching files/content during local data ingest")
    p_l.add_argument("--intervention-contract", default=None, help="Optional shared intervention_contract.yaml to stage & validate across sibling studies")
    p_l.add_argument(
        "--agent", choices=["v3", "bare", "v6"], default="v3",
        help="Run v3 exoskeleton, unconstrained bare Claude baseline, or v6 thin trust shell",
    )
    p_l.add_argument("--tree", default=str(REPO_ROOT), help="Clean git tree to ship")
    p_l.add_argument("--dmb-root", default=str(DEFAULT_DMB_ROOT))
    p_l.add_argument("--tasks-dir", default=None, help="Optional single tasks_dir override")
    p_l.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p_l.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    p_l.add_argument("--cpu", type=int, default=32)
    p_l.add_argument("--memory", default="128 GiB")
    p_l.add_argument("--pin-vm-type", default="Standard_D32s_v5")
    p_l.add_argument("--budget-scope", default="", help="Optional convenience cluster prefix / scope label (not required)")
    p_l.add_argument("--cap-usd-per-vm", type=float, default=None, help="Optional advisory spend-alert threshold per VM (no limit enforced)")
    p_l.add_argument("--max-hours", type=float, default=16.0)
    p_l.add_argument("--run-deadline", type=int, default=54000)
    p_l.add_argument("--mode", choices=["standard", "deep"], default="deep")
    p_l.add_argument("--builder-model", default="claude-fable-5-2")
    p_l.add_argument("--critic-model", default="gpt-rosalind-astra")
    p_l.add_argument("--critic-fallback-model", default="gpt-6.2-sol-healthcare")
    p_l.add_argument("--poll-every", type=int, default=90)
    p_l.add_argument("--store-account", default="modelingagentic")
    p_l.add_argument("--keep-on-failure", action="store_true")
    p_l.add_argument("--include-scratch-cache", action="store_true", help="Opt-in: keep & sync model/_cache/*.pkl and compiled cache artifacts")
    p_l.add_argument("--keep-staged", action="store_true", help="Opt-in: retain staged/ directory after a verified sweep finishes")
    p_l.add_argument("--canary-check", action="store_true", help="Run fast ~5m VM infra/auth/prctl canary instead of full study")
    p_l.add_argument("--micro-smoke", action="store_true", help="Run full 5-stage synthetic E2E micro-smoke on Coiled VM")
    p_l.add_argument("--stop-after", choices=("intake", "consortium", "calibration_review"), default=None)
    p_l.add_argument("--no-upfront-lab", action="store_true")
    p_l.add_argument("--max-upfront-lab-rounds", type=int, default=None)
    p_l.add_argument("--consortium-timeout", type=int, default=None)
    p_l.add_argument(
        "--prepared-intake-map",
        action="append",
        default=[],
        help="Prepared-intake source mapping (`task_id=/path/to/source_app_dir`, repeatable/comma-separated, or JSON file)",
    )
    p_l.add_argument(
        "--acquire-cache-mode",
        choices=["", "off", "readonly", "readwrite"],
        default="",
        help="Optional Stage-1 HTTP acquisition cache mode forwarded to dmb_vm_entrypoint.py",
    )
    p_l.add_argument(
        "--acquire-cache-blob-prefix",
        default="",
        help=(
            "Azure Blob L2 acquisition cache '<container>/<prefix>' forwarded to dmb_vm_entrypoint.py "
            f"(defaults to {DEFAULT_ACQUIRE_CACHE_BLOB_PREFIX!r} when --acquire-cache-mode is readonly/readwrite)"
        ),
    )
    p_l.add_argument("--coiled-python", default=None, help="Python executable with `coiled` installed")
    p_l.add_argument("--dry-run", action="store_true", help="Stage blinded payloads & print commands without calling Coiled")

    p_s = sub.add_parser("status", help="Show status of a Coiled sweep")
    p_s.add_argument("--sweep", required=True)
    p_s.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))

    p_c = sub.add_parser("collect", help="Assemble Harbor-compatible trial dirs and run dmb grade-e2e")
    p_c.add_argument("--sweep", required=True)
    p_c.add_argument("--job-id", default=None, help="Optional single job_id to collect without re-collecting others")
    p_c.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p_c.add_argument("--dmb-root", default=None)
    p_c.add_argument("--skip-grade", action="store_true")
    p_c.add_argument("--skip-reproduce", action="store_true")

    p_d = sub.add_parser("down", help="Stop all recorded Coiled clusters in a sweep")
    p_d.add_argument("--sweep", required=True)
    p_d.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p_d.add_argument("--coiled-python", default=None)

    p_lv = sub.add_parser("live", help="Launch a local read-only live progress & debug dashboard")
    p_lv.add_argument("--sweep", action="append", default=[], help="Sweep name or directory to watch (repeatable)")
    p_lv.add_argument("--all", action="store_true", help="Auto-discover active and recent sweeps under --out-root")
    p_lv.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p_lv.add_argument("--max-runs", type=int, default=16)
    p_lv.add_argument("--host", default="127.0.0.1")
    p_lv.add_argument("--port", type=int, default=8765)
    p_lv.add_argument("--interval", type=int, default=15)
    p_lv.add_argument("--open", dest="open_browser", action="store_true")

    p_pk = sub.add_parser("pack", help="Export a clean, secret-free shareable .zip run bundle for colleagues")
    p_pk.add_argument("--sweep", action="append", required=True, help="Sweep name or directory to pack (repeatable)")
    p_pk.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p_pk.add_argument("--out", default=None, help="Output .zip path (defaults to ./<sweep>_bundle.zip)")
    p_pk.add_argument("--max-runs", type=int, default=0, help="Optional cap on runs packed (0 = all)")
    p_pk.add_argument("--include-media", action="store_true", help="Also include PDFs/XMLs in data_collected/ (larger zip)")

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {
        "launch": cmd_launch,
        "status": cmd_status,
        "collect": cmd_collect,
        "down": cmd_down,
        "live": cmd_live,
        "pack": cmd_pack,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
