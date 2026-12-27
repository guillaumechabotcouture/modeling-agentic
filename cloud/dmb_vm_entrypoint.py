#!/usr/bin/env python3
"""In-VM entrypoint for running modeling-agentic v3/v4 DMB studies on a dedicated Coiled Linux VM.

Responsibilities on the worker VM:
  1. Ensure native Linux `claude` and `codex` CLIs (and core scientific Python packages) are available.
  2. Configure multi-core BLAS thread caps cleanly for the dedicated VM (8-16 vCPU instead of laptop 2-thread cap).
  3. Run `python3 main.py --v3 ...` against ONLY the staged `instruction.md` (zero benchmark truth/rubric files
     ever enter the VM), writing workspace outputs to `$JOB_OUT/app` and logs/traces to `$JOB_OUT/v3_logs`.
  4. Record structured exit metadata in `$JOB_OUT/vm_run_summary.json` so clean `blocked_calibration` abstentions
     still upload verified outputs to Azure Storage and shut the VM down cleanly.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CLAUDE_BOOTSTRAP_URL = "https://downloads.claude.ai/claude-code-releases/bootstrap.sh"
DEFAULT_CODEX_VERSION = "0.163.0"


def _prepend_bin_path(env: dict[str, str], bin_dir: Path) -> None:
    cur = env.get("PATH", "")
    b = str(bin_dir)
    parts = [p for p in cur.split(os.pathsep) if p and p != b]
    env["PATH"] = os.pathsep.join([b] + parts)


def ensure_claude_cli(env: dict[str, str], bin_dir: Path) -> str:
    """Ensure the native Linux `claude` binary is installed and executable."""
    _prepend_bin_path(env, bin_dir)
    existing = shutil.which("claude", path=env.get("PATH", ""))
    if existing:
        return existing
    cmd = f"set -euo pipefail; curl -fsSL {CLAUDE_BOOTSTRAP_URL} | bash -s -- latest"
    cp = subprocess.run(["bash", "-lc", cmd], env=env, capture_output=True, text=True, timeout=900)
    if cp.returncode != 0:
        raise RuntimeError(f"claude CLI bootstrap failed (rc={cp.returncode}): {(cp.stderr or cp.stdout)[-600:]}")
    found = shutil.which("claude", path=env.get("PATH", ""))
    if not found:
        raise RuntimeError("claude CLI bootstrap exited 0 but `claude` binary not found on PATH")
    return found


def ensure_codex_cli(
    env: dict[str, str],
    bin_dir: Path,
    *,
    codex_version: str = DEFAULT_CODEX_VERSION,
) -> str | None:
    """Ensure standalone Rust `codex` CLI binary is installed (zero Node.js required; falls back to npm)."""
    _prepend_bin_path(env, bin_dir)
    existing = shutil.which("codex", path=env.get("PATH", ""))
    if existing:
        return existing
    if not env.get("OPENAI_API_KEY"):
        return None
    bin_dir.mkdir(parents=True, exist_ok=True)
    mach = platform.machine().lower()
    arch = "x86_64" if mach in ("x86_64", "amd64") else "aarch64"
    url = f"https://github.com/openai/codex/releases/download/rust-v{codex_version}/codex-{arch}-unknown-linux-musl.tar.gz"
    try:
        raw = urllib.request.urlopen(url, timeout=180).read()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            member = next(m for m in tf.getmembers() if m.isfile() and "codex" in Path(m.name).name)
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError("codex archive member unreadable")
            dst = bin_dir / "codex"
            dst.write_bytes(extracted.read())
            os.chmod(dst, 0o755)
        return str(bin_dir / "codex")
    except Exception as exc:
        # Clean fallback to npm if present on the VM image
        if shutil.which("npm", path=env.get("PATH", "")):
            cp = subprocess.run(
                ["npm", "install", "-g", "@openai/codex@latest", "--no-audit", "--no-fund"],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if cp.returncode == 0:
                return shutil.which("codex", path=env.get("PATH", ""))
        raise RuntimeError(f"codex CLI install failed from {url}: {exc}") from exc


def ensure_python_deps() -> None:
    """Ensure lightweight scientific, serialization, and JIT acceleration deps exist in the active Python env."""
    needed = [
        ("yaml", "PyYAML"),
        ("requests", "requests"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("pdfplumber", "pdfplumber"),
        ("pypdf", "pypdf"),
    ]
    missing = []
    for mod, pkg in needed:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            check=True,
            timeout=600,
        )
    # Optional native JIT accelerator (best-effort so wheel/arch edge cases never abort VM boot)
    optional = [("numba", "numba")]
    missing_opt = []
    for mod, pkg in optional:
        try:
            __import__(mod)
        except ImportError:
            missing_opt.append(pkg)
    if missing_opt:
        try:
            cp = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", *missing_opt],
                check=False,
                timeout=300,
            )
            if getattr(cp, "returncode", 0) != 0:
                print(f"[dmb-vm] optional dep install skipped ({missing_opt}, rc={cp.returncode})", flush=True)
        except Exception as exc:
            print(f"[dmb-vm] optional dep install skipped ({missing_opt}): {exc}", flush=True)


def compute_default_omp_threads(cpu_count: int | None = None) -> int:
    """Choose a balanced BLAS thread count for a dedicated VM without oversubscribing nested pools."""
    cpus = max(1, int(cpu_count or os.cpu_count() or 4))
    if cpus <= 4:
        return max(2, cpus)
    if cpus <= 8:
        return 4
    return min(8, cpus // 2)


def build_v3_command(args: argparse.Namespace, *, app_dir: Path, log_dir: Path, state_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "main.py"),
        "--v3",
        "--instruction-file",
        str(Path(args.instruction_file).resolve()),
        "--app-dir",
        str(app_dir),
        "--log-dir",
        str(log_dir),
        "--state-dir",
        str(state_dir),
        "--builder",
        args.builder,
        "--builder-model",
        args.builder_model,
        "--critic",
        args.critic,
        "--critic-model",
        args.critic_model,
        "--critic-fallback-model",
        args.critic_fallback_model,
        "--mode",
        args.mode,
        "--compute",
        args.compute,
        "--max-cal-repairs",
        str(args.max_cal_repairs),
        "--max-verify-repairs",
        str(args.max_verify_repairs),
        "--idle-timeout",
        str(args.idle_timeout),
        "--run-deadline",
        str(args.run_deadline),
        "--launcher",
        args.launcher,
        "--allow-unverified-exit0",
    ]
    if args.max_budget_usd is not None:
        cmd.extend(["--max-budget-usd", str(args.max_budget_usd)])
    if getattr(args, "acquire_cache_mode", "") == "off":
        cmd.append("--no-acquire-cache")
    if getattr(args, "stop_after", None):
        cmd.extend(["--stop-after", str(args.stop_after)])
    if getattr(args, "no_upfront_lab", False):
        cmd.append("--no-upfront-lab")
    if getattr(args, "max_upfront_lab_rounds", None) is not None:
        cmd.extend(["--max-upfront-lab-rounds", str(args.max_upfront_lab_rounds)])
    if getattr(args, "consortium_timeout", None) is not None:
        cmd.extend(["--consortium-timeout", str(args.consortium_timeout)])
    if getattr(args, "prepared_intake_dir", None):
        cmd.append("--prepared-intake")
    if getattr(args, "local_data_dir", None):
        raw_local = Path(args.local_data_dir).expanduser()
        cand_local = raw_local if (raw_local.exists() or raw_local.is_symlink()) else (REPO_ROOT / raw_local)
        if cand_local.is_symlink():
            raise ValueError(f"--local-data-dir must not be a symlink: {cand_local}")
        if not cand_local.is_dir():
            raise FileNotFoundError(f"--local-data-dir does not exist or is not a directory: {cand_local}")
        cmd.extend(["--local-data-dir", str(cand_local.resolve())])
    if getattr(args, "local_data_exclude_regex", None):
        cmd.extend(["--local-data-exclude-regex", str(args.local_data_exclude_regex)])
    if getattr(args, "pre_access_holdout_seal", None):
        raw_seal = Path(args.pre_access_holdout_seal).expanduser()
        repo_res = REPO_ROOT.resolve()
        cand_seal = raw_seal if (raw_seal.exists() or raw_seal.is_symlink()) else (repo_res / raw_seal)
        if cand_seal.is_symlink() or (cand_seal.parent.exists() and (cand_seal.parent.resolve() / cand_seal.name) != cand_seal.resolve()):
            raise ValueError(f"--pre-access-holdout-seal must not be a symlink: {cand_seal}")
        if not raw_seal.is_absolute():
            cur_s = repo_res
            for pt in raw_seal.parts:
                cur_s = cur_s / pt
                if cur_s.is_symlink():
                    raise ValueError(f"--pre-access-holdout-seal must not traverse a symlink: {raw_seal}")
        if not cand_seal.is_file():
            raise FileNotFoundError(f"--pre-access-holdout-seal does not exist: {cand_seal}")
        if not raw_seal.is_absolute() and repo_res not in cand_seal.resolve().parents:
            raise ValueError(f"Relative --pre-access-holdout-seal escapes repository root: {raw_seal}")
        cmd.extend(["--pre-access-holdout-seal", str(cand_seal.resolve())])
    if getattr(args, "intervention_contract", None):
        raw_ic = Path(args.intervention_contract).expanduser()
        repo_res = REPO_ROOT.resolve()
        if raw_ic.is_absolute():
            mac_sys_links = frozenset({"/var", "/tmp", "/etc"})
            chk = raw_ic
            while True:
                if chk.is_symlink() and str(chk) not in mac_sys_links:
                    raise ValueError(f"--intervention-contract must not be or traverse a symlink: {raw_ic}")
                if chk.parent == chk:
                    break
                chk = chk.parent
            cand_ic = raw_ic
        else:
            if ".." in raw_ic.parts:
                raise ValueError(f"Relative --intervention-contract escapes repository root: {raw_ic}")
            cand_ic = repo_res / raw_ic
            cur_ic = repo_res
            for pt in raw_ic.parts:
                cur_ic = cur_ic / pt
                if cur_ic.is_symlink():
                    raise ValueError(f"--intervention-contract must not traverse a symlink: {raw_ic}")
        if not cand_ic.is_file():
            raise FileNotFoundError(f"--intervention-contract does not exist: {cand_ic}")
        if not raw_ic.is_absolute() and repo_res not in cand_ic.resolve().parents:
            raise ValueError(f"Relative --intervention-contract escapes repository root: {raw_ic}")
        cmd.extend(["--intervention-contract", str(cand_ic.resolve())])
    if args.export_docx:
        cmd.append("--export-docx")
    return cmd


def stage_prepared_intake_into_app(prepared_intake_dir: Path, app_dir: Path) -> None:
    """Copy ONLY `data_collected/` and `decision_contract.yaml` into `app_dir`, keeping `model/` and `output/` empty."""
    raw_src = Path(prepared_intake_dir).expanduser()
    if raw_src.is_symlink():
        raise ValueError(f"--prepared-intake-dir must not be a symlink: {raw_src}")
    src = raw_src.resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"--prepared-intake-dir does not exist or is not a directory: {src}")
    src_data = src / "data_collected"
    src_contract = src / "decision_contract.yaml"
    if not src_data.is_dir() or src_data.is_symlink():
        raise FileNotFoundError(f"Prepared intake missing regular directory data_collected/: {src_data}")
    if not src_contract.is_file() or src_contract.is_symlink():
        raise FileNotFoundError(f"Prepared intake missing regular file decision_contract.yaml: {src_contract}")

    for clean_sub in ("model", "output", "data_collected"):
        dst_sub = app_dir / clean_sub
        if dst_sub.is_symlink():
            dst_sub.unlink()
        elif dst_sub.exists():
            _rmtree_safe(dst_sub)
    (app_dir / "model").mkdir(parents=True, exist_ok=True)
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_data,
        app_dir / "data_collected",
        symlinks=False,
        ignore=lambda d, names: [
            n for n in names
            if n in ("__pycache__", ".DS_Store") or n.startswith(".env") or os.path.islink(os.path.join(d, n))
        ],
    )
    dst_contract = app_dir / "decision_contract.yaml"
    if dst_contract.is_symlink():
        dst_contract.unlink()
    shutil.copy2(src_contract, dst_contract)
    src_ic = src / "intervention_contract.yaml"
    if src_ic.is_symlink():
        raise ValueError(f"Prepared intake intervention_contract.yaml must not be a symlink: {src_ic}")
    if src_ic.is_file():
        dst_ic = app_dir / "intervention_contract.yaml"
        if dst_ic.is_symlink():
            dst_ic.unlink()
        shutil.copy2(src_ic, dst_ic)


def configure_acquire_cache_env(args: argparse.Namespace, env: dict[str, str]) -> dict[str, str]:
    """Propagate optional Stage-1 HTTP acquisition cache (L1/L2 Azure Blob) settings into VM env."""
    if getattr(args, "agent", "v3") in ("bare", "v6"):
        return env
    mode = str(getattr(args, "acquire_cache_mode", "") or "").strip()
    prefix = str(getattr(args, "acquire_cache_blob_prefix", "") or "").strip()
    if mode:
        env["MA_ACQUIRE_CACHE"] = mode
    if prefix:
        env["MA_ACQUIRE_BLOB_PREFIX"] = prefix
        acct = (
            env.get("MA_ACQUIRE_BLOB_ACCOUNT")
            or env.get("MA_STORAGE_ACCOUNT")
            or env.get("COILED_STORAGE_ACCOUNT")
            or ""
        ).strip()
        if acct:
            env["MA_ACQUIRE_BLOB_ACCOUNT"] = acct
    return env


_COMPILED_CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".numba_cache"})
_COMPILED_CACHE_EXTS = (".nbc", ".nbi", ".pyc", ".pyo")
_SCRATCH_PICKLE_EXTS = (".pkl", ".pickle")
_EXEMPT_SMALL_JSONL = frozenset({"decision_trace.jsonl"})
_EXEMPT_SMALL_JSONL_MAX_BYTES = 64 * 1024


def _dir_size_and_count(path: Path) -> tuple[int, int]:
    total_b, count = 0, 0
    if path.is_file() and not path.is_symlink():
        try:
            return path.stat().st_size, 1
        except OSError:
            return 0, 0
    if path.is_dir() and not path.is_symlink():
        for p in path.rglob("*"):
            if p.is_file() and not p.is_symlink():
                try:
                    total_b += p.stat().st_size
                    count += 1
                except OSError:
                    pass
    return total_b, count


def _load_frozen_model_paths(app_dir: Path) -> set[str]:
    """Read frozen model relative paths recorded in holdout_seal_audit.json so pruning never breaks freeze digests."""
    aud_p = app_dir / "output" / "holdout_seal_audit.json"
    if not aud_p.is_file() or aud_p.is_symlink():
        return set()
    try:
        doc = json.loads(aud_p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(doc, dict) and isinstance(doc.get("pre_holdout_freeze_files"), list):
            return {str(x).replace("\\", "/") for x in doc["pre_holdout_freeze_files"] if isinstance(x, str)}
    except Exception:
        pass
    return set()


def _prune_ephemeral_caches(
    app_dir: Path,
    *,
    include_scratch_cache: bool = False,
    agent_mode: str = "v3",
) -> dict[str, int]:
    """Remove compiled bytecode/Numba caches and (for v3 unless opted in) `model/_cache` & `model/*.pkl` scratch files.

    Strictly preserves `data_collected/`, `output/`, frozen holdout-seal files, and bare-agent model pickles.
    """
    if include_scratch_cache or not app_dir.is_dir() or app_dir.is_symlink():
        return {"files_removed": 0, "bytes_freed": 0}
    files_removed = 0
    bytes_freed = 0
    frozen_model_rels = _load_frozen_model_paths(app_dir)
    handoff_rels: set[str] = set()
    ho_p = app_dir / "v3_handoff.json"
    if ho_p.is_file() and not ho_p.is_symlink():
        try:
            hdoc = json.loads(ho_p.read_text(encoding="utf-8"))
            if isinstance(hdoc, dict) and isinstance(hdoc.get("files"), dict):
                handoff_rels = {str(k).lstrip("/") for k in hdoc["files"] if isinstance(k, str)}
        except Exception:
            pass
    prune_model_scratch = (agent_mode not in ("bare", "v6"))

    # 1. Remove compiled cache directories anywhere outside data_collected/, plus model/_cache (only if free of .py/frozen/handoff files)
    for d in sorted((p for p in app_dir.rglob("*") if p.is_dir() and not p.is_symlink()), reverse=True):
        rel_parts = d.relative_to(app_dir).parts
        if "data_collected" in rel_parts:
            continue
        is_compiled_dir = d.name in _COMPILED_CACHE_DIRS
        is_model_cache_dir = prune_model_scratch and d.name == "_cache" and len(rel_parts) >= 2 and rel_parts[0] == "model"
        if not (is_compiled_dir or is_model_cache_dir):
            continue
        if d.name != "__pycache__":
            # Never remove a directory containing executable .py source files, frozen files, or v3_handoff.json-tracked files
            rel_dir_pfx = Path(*rel_parts).as_posix() + "/"
            has_py = any(f.is_file() and f.name.lower().endswith(".py") for f in d.rglob("*"))
            has_ho = any(hp.startswith(rel_dir_pfx) for hp in handoff_rels)
            has_fr = False
            if is_model_cache_dir and frozen_model_rels:
                prefix = Path(*rel_parts[1:]).as_posix() + "/"
                has_fr = any(fp.startswith(prefix) for fp in frozen_model_rels)
            if has_py or has_ho or has_fr:
                continue
        sz, cnt = _dir_size_and_count(d)
        _rmtree_safe(d)
        bytes_freed += sz
        files_removed += cnt

    # 2. Remove compiled bytecode / Numba binaries outside data_collected/, and unfrozen/untracked model/**/*.pkl (v3 only)
    for p in list(app_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel_parts = p.relative_to(app_dir).parts
        if "data_collected" in rel_parts:
            continue
        rel_posix = Path(*rel_parts).as_posix()
        nl = p.name.lower()
        is_compiled = nl.endswith(_COMPILED_CACHE_EXTS)
        is_model_pkl = prune_model_scratch and nl.endswith(_SCRATCH_PICKLE_EXTS) and (len(rel_parts) >= 2 and rel_parts[0] == "model")
        if is_model_pkl:
            if rel_posix in handoff_rels:
                continue
            if frozen_model_rels:
                rel_in_model = Path(*rel_parts[1:]).as_posix()
                if rel_in_model in frozen_model_rels:
                    continue
        if is_compiled or is_model_pkl:
            try:
                sz = p.stat().st_size
                os.chmod(p, 0o600)
                p.unlink(missing_ok=True)
                bytes_freed += sz
                files_removed += 1
            except OSError:
                pass
    return {"files_removed": files_removed, "bytes_freed": bytes_freed}


def _compress_log_archives(log_dir: Path) -> dict[str, int]:
    """Atomically gzip JSONL & stage .log transcripts inside `log_dir` on job completion, preserving original mtimes."""
    stats = {"files_compressed": 0, "raw_bytes": 0, "gz_bytes": 0, "bytes_saved": 0}
    if not log_dir.is_dir() or log_dir.is_symlink():
        return stats
    for p in sorted(log_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        nl = p.name.lower()
        if not (nl.endswith(".jsonl") or nl.endswith(".log")):
            continue
        gz_p = p.with_name(p.name + ".gz")
        if gz_p.is_symlink():
            continue
        if gz_p.exists():
            try:
                if p.stat().st_mtime_ns <= gz_p.stat().st_mtime_ns:
                    continue
            except OSError:
                continue
        tmp_gz: Path | None = None
        try:
            st0 = p.stat()
            if nl in _EXEMPT_SMALL_JSONL and st0.st_size < _EXEMPT_SMALL_JSONL_MAX_BYTES:
                continue
            fd, tmp_name = tempfile.mkstemp(prefix=".ma_gz_", suffix=".tmp", dir=str(p.parent))
            tmp_gz = Path(tmp_name)
            with os.fdopen(fd, "wb") as raw_fh, gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_fh, mtime=int(st0.st_mtime)) as dst_fh:
                with p.open("rb") as src_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            # Verify source was not concurrently modified by a stray writer before swapping & unlinking
            st1 = p.stat()
            if st1.st_size != st0.st_size or st1.st_mtime_ns != st0.st_mtime_ns:
                raise OSError("source log modified during compression")
            os.replace(tmp_gz, gz_p)
            tmp_gz = None
            try:
                os.utime(gz_p, (st0.st_atime, st0.st_mtime))
            except OSError:
                pass
            gz_sz = gz_p.stat().st_size
            p.unlink(missing_ok=True)
            stats["files_compressed"] += 1
            stats["raw_bytes"] += st0.st_size
            stats["gz_bytes"] += gz_sz
            stats["bytes_saved"] += max(0, st0.st_size - gz_sz)
        except OSError:
            if tmp_gz is not None:
                try:
                    tmp_gz.unlink(missing_ok=True)
                except OSError:
                    pass
    return stats


def _rmtree_safe(path: Path) -> None:
    if not path.exists() or path.is_symlink():
        return
    def _on_err(func: Any, p: str, _exc: Any) -> None:
        try:
            if not os.path.islink(os.path.dirname(p)):
                os.chmod(os.path.dirname(p), 0o700)
            if not os.path.islink(p):
                os.chmod(p, 0o700 if os.path.isdir(p) else 0o600)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_on_err)


def _run_bare_linux_repro_check(app_dir: Path, *, timeout_s: int = 180) -> dict[str, Any]:
    """Run an isolated in-VM clean-room `model/reproduce.py` check for Bare runs (`.py` only, stripped env, fail-safe)."""
    repro_p = app_dir / "model" / "reproduce.py"
    scen_p = app_dir / "output" / "scenarios.csv"
    if not repro_p.is_file() or not scen_p.is_file():
        return {"ran": False, "ok": None, "reason": "missing_reproduce_or_scenarios"}
    import tempfile

    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="vm_bare_repro_") as td:
            tmp_root = Path(td)
            tmp_model = tmp_root / "model"
            tmp_data = tmp_root / "data_collected"
            tmp_out = tmp_root / "output"
            tmp_model.mkdir(parents=True, exist_ok=True)
            tmp_out.mkdir(parents=True, exist_ok=True)
            # Copy ONLY regular .py source files under model/ (never pre-saved caches or symlinks!)
            src_model = app_dir / "model"
            for pyf in src_model.rglob("*.py"):
                if "__pycache__" in pyf.parts or pyf.is_symlink() or not pyf.is_file():
                    continue
                dst_p = tmp_model / pyf.relative_to(src_model)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pyf, dst_p)
            src_data = app_dir / "data_collected"
            if src_data.is_dir() and not src_data.is_symlink():
                shutil.copytree(
                    src_data, tmp_data, symlinks=False, ignore_dangling_symlinks=True,
                    ignore=lambda s, ns: [n for n in ns if os.path.islink(os.path.join(s, n))],
                )
            else:
                tmp_data.mkdir(parents=True, exist_ok=True)
            # Minimal stripped env (zero API keys / Azure secrets, offline proxy blocks)
            repro_env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": str(tmp_root),
                "PYTHONUNBUFFERED": "1",
                "DMB_DATA_DIR": str(tmp_data),
                "DMB_OUT_DIR": str(tmp_out),
                "V3_PARALLEL_START_METHOD": "spawn",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "NO_PROXY": "",
            }
            cp = subprocess.run(
                [sys.executable, str(tmp_model / "reproduce.py")],
                cwd=str(tmp_root),
                env=repro_env,
                capture_output=True,
                text=True,
                timeout=max(30, int(timeout_s)),
            )
            dt = round(time.monotonic() - t0, 1)
            out_scen = tmp_out / "scenarios.csv"
            out_ans = tmp_out / "answer.json"
            ok = (
                cp.returncode == 0
                and out_scen.is_file() and out_scen.stat().st_size > 20
                and out_ans.is_file() and out_ans.stat().st_size > 10
            )
            return {
                "ran": True,
                "ok": ok,
                "rc": cp.returncode,
                "elapsed_s": dt,
                "tail": (cp.stderr or cp.stdout or "")[-400:].strip() if not ok else "",
            }
    except subprocess.TimeoutExpired:
        return {"ran": True, "ok": False, "rc": -1, "elapsed_s": float(timeout_s), "tail": f"timed out after {timeout_s}s"}
    except Exception as exc:
        return {"ran": True, "ok": False, "rc": -1, "elapsed_s": round(time.monotonic() - t0, 1), "tail": str(exc)[:300]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Coiled Linux VM entrypoint for modeling-agentic v3/v4 DMB studies")
    ap.add_argument("--instruction-file", required=True, help="Path to blinded instruction.md")
    ap.add_argument("--task-id", required=True, help="DMB task identifier (recorded in vm_run_summary.json)")
    ap.add_argument(
        "--agent", choices=["v3", "bare", "v6"], default="v3",
        help="Agent runtime: v3 exoskeleton, unconstrained bare Claude CLI, or v6 thin trust shell",
    )
    ap.add_argument("--job-out", default=os.environ.get("JOB_OUT", ""), help="Output root synced by cloud/vm_job.py")
    ap.add_argument("--state-dir", default=str(Path.home() / ".ma_v3_state"), help="Private non-/tmp state dir outside app/ and v3_logs/")
    ap.add_argument("--builder", default="claude")
    ap.add_argument("--builder-model", default="claude-fable-5-2")
    ap.add_argument("--critic", default="codex")
    ap.add_argument("--critic-model", default="gpt-rosalind-astra")
    ap.add_argument("--critic-fallback-model", default="gpt-6.2-sol-healthcare")
    ap.add_argument("--mode", choices=["standard", "deep"], default="deep")
    ap.add_argument("--compute", choices=["local", "auto", "coiled"], default="local")
    ap.add_argument("--max-cal-repairs", type=int, default=4)
    ap.add_argument("--max-verify-repairs", type=int, default=3)
    ap.add_argument("--idle-timeout", type=int, default=480)
    ap.add_argument("--run-deadline", type=int, default=35400)
    ap.add_argument("--max-budget-usd", type=float, default=None)
    ap.add_argument("--stop-after", choices=("intake", "consortium", "calibration_review"), default=None)
    ap.add_argument("--no-upfront-lab", action="store_true")
    ap.add_argument("--max-upfront-lab-rounds", type=int, default=None)
    ap.add_argument("--consortium-timeout", type=int, default=None)
    ap.add_argument("--prepared-intake-dir", type=str, default=None)
    ap.add_argument("--local-data-dir", type=str, default=None, help="Optional staged folder of local papers & datasets forwarded to main.py --v3")
    ap.add_argument("--local-data-exclude-regex", type=str, default=None, help="Optional case-insensitive regex to exclude files/content during local data ingest")
    ap.add_argument("--pre-access-holdout-seal", type=str, default=None, help="Optional host pre-access holdout_seal YAML/JSON forwarded to main.py --v3")
    ap.add_argument("--include-scratch-cache", action="store_true", help="Keep model/_cache/*.pkl scratch files on completion instead of pruning before upload")
    ap.add_argument("--intervention-contract", type=str, default=None, help="Optional shared intervention_contract.yaml forwarded to main.py --v3")
    ap.add_argument("--omp-threads", type=int, default=0, help="0 = auto based on VM vCPU count")
    ap.add_argument("--codex-version", default=DEFAULT_CODEX_VERSION)
    ap.add_argument("--launcher", default="coiled_dmb")
    ap.add_argument(
        "--acquire-cache-mode",
        choices=["", "off", "readonly", "readwrite"],
        default=os.environ.get("MA_ACQUIRE_CACHE", ""),
        help="Optional Stage-1 HTTP acquisition cache mode (sets MA_ACQUIRE_CACHE)",
    )
    ap.add_argument(
        "--acquire-cache-blob-prefix",
        default=os.environ.get("MA_ACQUIRE_BLOB_PREFIX", ""),
        help="Optional Azure Blob prefix for shared L2 acquisition cache (sets MA_ACQUIRE_BLOB_PREFIX)",
    )
    ap.add_argument("--export-docx", action="store_true")
    ap.add_argument("--skip-cli-bootstrap", action="store_true", help="For unit tests / pre-baked images")
    ap.add_argument(
        "--canary-check",
        action="store_true",
        help="Fast ~5m VM infrastructure canary: bootstrap claude+codex, verify Linux prctl shield, run 1-turn live CLI auth checks, emit stub trial artifacts, and exit 0",
    )
    ap.add_argument(
        "--micro-smoke",
        action="store_true",
        help="Run full 5-stage synthetic prepared-intake E2E smoke (`scripts/smoke_v3.py --mode live-micro`) on the Coiled VM",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.agent == "bare" and (args.canary_check or args.micro_smoke or args.stop_after or args.prepared_intake_dir or args.local_data_dir or getattr(args, "pre_access_holdout_seal", None) or getattr(args, "intervention_contract", None)):
        raise SystemExit("--agent bare cannot be combined with --canary-check, --micro-smoke, --stop-after, --prepared-intake-dir, --local-data-dir, --pre-access-holdout-seal, or --intervention-contract")
    if args.agent == "v6" and (args.canary_check or args.micro_smoke or args.stop_after or args.prepared_intake_dir or getattr(args, "intervention_contract", None)):
        raise SystemExit("--agent v6 cannot be combined with --canary-check, --micro-smoke, --stop-after, --prepared-intake-dir, or --intervention-contract")
    if args.prepared_intake_dir and args.local_data_dir:
        raise SystemExit("--local-data-dir cannot be combined with --prepared-intake-dir")
    t0 = time.monotonic()
    job_out = Path(args.job_out or (REPO_ROOT / "_vm_out")).resolve()
    app_dir = job_out / "app"
    log_dir = job_out / "v3_logs"
    state_dir = Path(args.state_dir).resolve()
    for d in (app_dir, app_dir / "data_collected", app_dir / "model", app_dir / "output", log_dir, state_dir):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    bin_dir = Path.home() / ".local" / "bin"
    _prepend_bin_path(env, Path("/usr/local/bin"))
    _prepend_bin_path(env, Path(os.path.abspath(sys.executable)).parent)
    _prepend_bin_path(env, bin_dir)

    omp = args.omp_threads if args.omp_threads > 0 else compute_default_omp_threads()
    env.update({
        "IS_SANDBOX": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        "OMP_NUM_THREADS": str(omp),
        "OPENBLAS_NUM_THREADS": str(omp),
        "MKL_NUM_THREADS": str(omp),
        "NUMEXPR_NUM_THREADS": str(omp),
    })
    if args.agent == "v3":
        configure_acquire_cache_env(args, env)
    else:
        for k in (
            "MA_ACQUIRE_CACHE",
            "MA_ACQUIRE_CACHE_DIR",
            "MA_ACQUIRE_BLOB_ACCOUNT",
            "MA_ACQUIRE_BLOB_PREFIX",
            "MA_ACQUIRE_CACHE_LOCKED",
            "MA_ACQUIRE_FORBIDDEN_DIRS",
        ):
            env.pop(k, None)

    cli_info: dict[str, Any] = {"omp_threads": omp, "cpu_count": os.cpu_count()}
    if not args.skip_cli_bootstrap:
        ensure_python_deps()
        if args.agent in ("bare", "v6") or args.builder == "claude" or args.critic == "claude":
            cli_info["claude_bin"] = ensure_claude_cli(env, bin_dir)
        if args.agent == "v3" and (args.builder == "codex" or args.critic == "codex"):
            cli_info["codex_bin"] = ensure_codex_cli(env, bin_dir, codex_version=args.codex_version)

    if args.agent == "bare":
        bare_log_dir = job_out / "bare_logs"
        bare_log_dir.mkdir(parents=True, exist_ok=True)
        app_link = Path("/app")
        try:
            if not app_link.exists() and not app_link.is_symlink():
                app_link.symlink_to(app_dir)
        except Exception:
            pass
        use_app_link = False
        try:
            use_app_link = app_link.exists() and app_link.resolve() == app_dir.resolve()
        except OSError:
            use_app_link = False
        env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
        instr = Path(args.instruction_file).resolve().read_text(encoding="utf-8")
        if not use_app_link:
            instr = instr.replace("/app/", str(app_dir) + "/").replace("`/app`", f"`{app_dir}`")
        log_path = bare_log_dir / "claude_stream.jsonl"
        bare_cmd = [
            cli_info.get("claude_bin") or "claude",
            "-p", instr,
            "--model", args.builder_model,
            "--permission-mode", "bypassPermissions",
            "--output-format", "stream-json",
            "--verbose",
        ]
        print(f"[dmb-vm] Launching BARE task={args.task_id} model={args.builder_model} omp={omp} cpus={os.cpu_count()}", flush=True)
        timed_out = False
        with log_path.open("w", encoding="utf-8") as lf:
            proc_b = subprocess.Popen(
                bare_cmd,
                cwd=str(app_link if use_app_link else app_dir),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                bare_rc = proc_b.wait(timeout=args.run_deadline)
            except subprocess.TimeoutExpired:
                timed_out = True
                bare_rc = 124
                try:
                    os.killpg(proc_b.pid, signal.SIGTERM)
                    proc_b.wait(timeout=15)
                except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
                    try:
                        os.killpg(proc_b.pid, signal.SIGKILL)
                    except (ProcessLookupError, OSError):
                        proc_b.kill()
                    proc_b.wait()
        prune_stats = _prune_ephemeral_caches(
            app_dir, include_scratch_cache=bool(getattr(args, "include_scratch_cache", False)), agent_mode="bare",
        )
        log_gz_stats = _compress_log_archives(bare_log_dir)
        rem_repro_s = min(180, max(30, int(args.run_deadline - (time.monotonic() - t0))))
        repro_res = _run_bare_linux_repro_check(app_dir, timeout_s=rem_repro_s) if not timed_out else {"ran": False, "ok": None, "reason": "bare_timed_out"}
        summary = {
            "task_id": args.task_id,
            "agent": "bare",
            "model": args.builder_model,
            "rc": bare_rc,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "linux_vm_repro": repro_res,
            "storage_cleanup": {"pruned_cache": prune_stats, "compressed_logs": log_gz_stats},
            "cli_info": cli_info,
        }
        (job_out / "vm_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[dmb-vm] Finished BARE task={args.task_id} rc={bare_rc} timed_out={timed_out} repro_ok={repro_res.get('ok')} elapsed={summary['elapsed_s']}s", flush=True)
        return 0 if bare_rc == 0 else bare_rc

    if args.agent == "v6":
        v6_log_dir = job_out / "v6_logs"
        v6_log_dir.mkdir(parents=True, exist_ok=True)
        v6_state = state_dir / f"v6_{args.task_id}"
        if v6_state.exists():
            _rmtree_safe(v6_state)
        v6_state.mkdir(parents=True, exist_ok=True)
        app_link = Path("/app")
        try:
            if not app_link.exists() and not app_link.is_symlink():
                app_link.symlink_to(app_dir)
        except Exception:
            pass
        try:
            use_app_link = app_link.exists() and app_link.resolve() == app_dir.resolve()
        except OSError:
            use_app_link = False
        instr_src = Path(args.instruction_file).resolve()
        instr_use = instr_src
        if not use_app_link:
            instr_txt = instr_src.read_text(encoding="utf-8").replace("/app/", str(app_dir) + "/").replace("`/app`", f"`{app_dir}`")
            instr_use = v6_state / "instruction_rewritten.md"
            instr_use.write_text(instr_txt, encoding="utf-8")
        hard_s = max(600, int(args.run_deadline) - 1200) if int(args.run_deadline) > 1800 else max(60, int(args.run_deadline))
        soft_s = max(30, int(hard_s * 0.65))
        v6_cmd = [
            sys.executable, "-m", "v6.run",
            "--instruction", str(instr_use),
            "--workspace", str(app_dir),
            "--state-dir", str(v6_state),
            "--model", args.builder_model,
            "--critic-model", args.critic_model,
            "--critic-fallback-model", args.critic_fallback_model,
            "--claude-bin", cli_info.get("claude_bin") or shutil.which("claude", path=env.get("PATH", "")) or "claude",
            "--soft-deadline-s", str(soft_s),
            "--hard-deadline-s", str(hard_s),
        ]
        if args.max_budget_usd is not None:
            v6_cmd.extend(["--max-budget-usd", str(args.max_budget_usd)])
        if getattr(args, "local_data_dir", None):
            raw_ld = Path(args.local_data_dir).expanduser()
            cand_ld = raw_ld if raw_ld.exists() else (REPO_ROOT / raw_ld)
            v6_cmd.extend(["--local-data-dir", str(cand_ld.resolve())])
        if getattr(args, "pre_access_holdout_seal", None):
            raw_sl = Path(args.pre_access_holdout_seal).expanduser()
            cand_sl = raw_sl if raw_sl.exists() else (REPO_ROOT / raw_sl)
            v6_cmd.extend(["--seal-yaml", str(cand_sl.resolve())])
        print(
            f"[dmb-vm] Launching V6 task={args.task_id} model={args.builder_model} "
            f"critic={args.critic_model} soft={soft_s}s hard={hard_s}s",
            flush=True,
        )
        run_log_path = v6_log_dir / "v6_run.log"
        with run_log_path.open("w", encoding="utf-8") as log_fh:
            proc_v6 = subprocess.Popen(
                v6_cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1,
            )
            if proc_v6.stdout is not None:
                for line in proc_v6.stdout:
                    log_fh.write(line)
                    log_fh.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
            v6_rc = proc_v6.wait()
        rec_src = v6_state / "v6_run_receipt.json"
        rec_doc: dict[str, Any] = {}
        if rec_src.is_file():
            shutil.copy2(rec_src, v6_log_dir / "v6_run_receipt.json")
            try:
                rec_doc = json.loads(rec_src.read_text(encoding="utf-8"))
            except Exception:
                rec_doc = {}
        if (v6_state / "logs").is_dir():
            for lf in sorted((v6_state / "logs").iterdir()):
                if lf.is_file() and not lf.is_symlink():
                    shutil.copy2(lf, v6_log_dir / lf.name)
        prune_stats = _prune_ephemeral_caches(
            app_dir, include_scratch_cache=bool(getattr(args, "include_scratch_cache", False)), agent_mode="v6",
        )
        log_gz_stats = _compress_log_archives(v6_log_dir)
        summary = {
            "task_id": args.task_id, "agent": "v6", "model": args.builder_model,
            "critic_model": args.critic_model, "rc": v6_rc, "status": rec_doc.get("status"),
            "verdict": rec_doc.get("verdict"), "verify_ok": bool((rec_doc.get("verify") or {}).get("ok")),
            "holdout_looks": rec_doc.get("holdout_looks"), "total_cost_usd": rec_doc.get("total_cost_usd"),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "storage_cleanup": {"pruned_cache": prune_stats, "compressed_logs": log_gz_stats}, "cli_info": cli_info,
        }
        (job_out / "vm_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[dmb-vm] Finished V6 task={args.task_id} rc={v6_rc} status={summary['status']} "
            f"verdict={summary['verdict']} verify_ok={summary['verify_ok']} elapsed={summary['elapsed_s']}s",
            flush=True,
        )
        return 0 if v6_rc == 0 else v6_rc

    if args.canary_check:
        # 1. Verify Linux prctl(PR_SET_NAME, b"v3-orch") + pkill -x python3 immunity LIVE on Azure Linux
        sys.path.insert(0, str(REPO_ROOT))
        from v3 import cli as v3_cli

        prctl_ok = v3_cli._set_orchestrator_process_name("v3-orch")
        comm_val = Path("/proc/self/comm").read_text(encoding="utf-8").strip() if Path("/proc/self/comm").is_file() else "non-linux"
        # Safely verify `pkill -x python3` / `pgrep -x python3` will NEVER match our renamed PID (without killing Dask worker!)
        pgrep_res = subprocess.run(["bash", "-lc", "pgrep -x python3 || true"], capture_output=True, text=True)
        py3_pids = {ln.strip() for ln in (pgrep_res.stdout or "").splitlines() if ln.strip()}
        pkill_immune = str(os.getpid()) not in py3_pids
        ppid_comm = Path(f"/proc/{os.getppid()}/comm").read_text(encoding="utf-8").strip() if Path(f"/proc/{os.getppid()}/comm").is_file() else "unknown"

        # 2. Run zero-dollar v3 pre-flight check
        pf_cp = subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py"), "--v3", "--check",
             "--builder-model", args.builder_model, "--critic-model", args.critic_model,
             "--critic-fallback-model", args.critic_fallback_model],
            env=env, capture_output=True, text=True, timeout=60,
        )

        # 3. 1-turn live Claude + Codex minimal auth pings (~$0.03 total)
        claude_ping = subprocess.run(
            ["claude", "-p", "Reply with exactly: CANARY_CLAUDE_OK", "--model", args.builder_model,
             "--output-format", "json", "--permission-mode", "bypassPermissions", "--max-turns", "1"],
            env=env, capture_output=True, text=True, timeout=120,
        )
        from v3.adapters.codex_cli import run_codex

        (app_dir / "canary_probe.txt").write_text("CANARY_FILE_TOKEN_42\n", encoding="utf-8")
        codex_res = run_codex(
            "Run `cat canary_probe.txt` via shell (read-only) and reply with exactly: CANARY_CODEX_OK:<file_token>",
            model=args.critic_fallback_model,
            fallback_model=args.critic_fallback_model,
            cwd=app_dir,
            codex_home=state_dir / "canary_codex_home",
            log_path=log_dir / "canary_codex.log",
            read_only=True,
            timeout_s=120,
            idle_timeout_s=90,
            extra_env=env,
        )
        codex_rc = int(codex_res.get("rc") or 0)
        codex_text = str(codex_res.get("final_text") or "")
        codex_cmds = int(codex_res.get("commands_executed") or 0)
        codex_failed_cmds = int(codex_res.get("commands_failed") or 0)

        canary_ok = (
            prctl_ok
            and comm_val == "v3-orch"
            and pkill_immune
            and pf_cp.returncode == 0
            and claude_ping.returncode == 0
            and "CANARY_CLAUDE_OK" in claude_ping.stdout
            and codex_rc == 0
            and "CANARY_FILE_TOKEN_42" in codex_text
            and codex_cmds >= 1
            and codex_failed_cmds == 0
        )
        canary_report = {
            "canary_ok": canary_ok,
            "prctl_ok": prctl_ok,
            "proc_self_comm": comm_val,
            "pkill_immune": pkill_immune,
            "parent_comm": ppid_comm,
            "preflight_rc": pf_cp.returncode,
            "preflight_out": pf_cp.stdout[-800:],
            "claude_rc": claude_ping.returncode,
            "claude_out": claude_ping.stdout[-400:],
            "claude_err": claude_ping.stderr[-300:],
            "codex_rc": codex_rc,
            "codex_out": codex_text[-400:],
            "cli_info": cli_info,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        (app_dir / "output" / "canary_report.json").write_text(json.dumps(canary_report, indent=2) + "\n", encoding="utf-8")
        (log_dir / "v3_run_meta.json").write_text(
            json.dumps({"status": "canary_ok" if canary_ok else "canary_failed", "verify_ok": canary_ok, "canary": canary_report}, indent=2) + "\n",
            encoding="utf-8",
        )
        (log_dir / "decision_trace.jsonl").write_text(
            json.dumps({"gate": "coiled_canary", "decision": "pass" if canary_ok else "fail", "proc_self_comm": comm_val}) + "\n",
            encoding="utf-8",
        )
        (job_out / "v3_run.log").write_text(json.dumps(canary_report, indent=2) + "\n", encoding="utf-8")
        (job_out / "vm_run_summary.json").write_text(json.dumps(canary_report, indent=2) + "\n", encoding="utf-8")
        print(f"[dmb-vm] CANARY RESULT: ok={canary_ok} comm={comm_val} preflight={pf_cp.returncode} claude={claude_ping.returncode} codex={codex_rc} elapsed={canary_report['elapsed_s']}s", flush=True)
        return 0 if canary_ok else 1

    if args.micro_smoke:
        sys.path.insert(0, str(REPO_ROOT))
        from v3 import cli as v3_cli

        v3_cli._set_orchestrator_process_name("v3-orch")
        # Clear any pre-created empty subdirs / stale smoke outputs so smoke_v3.py starts in a spotless work-dir
        summary_p = job_out / "smoke_summary.json"
        if summary_p.exists():
            summary_p.unlink(missing_ok=True)
        for stale_sub in ("state", "app", "v3_logs"):
            _rmtree_safe(job_out / stale_sub)
        smoke_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "smoke_v3.py"),
            "--mode",
            "live-micro",
            "--work-dir",
            str(job_out),
            "--keep-workdir",
            "--deadline",
            str(min(args.run_deadline, 3600)),
            "--builder-model",
            args.builder_model,
            "--critic-model",
            args.critic_model,
            "--critic-fallback-model",
            args.critic_fallback_model,
        ]
        run_log_path = job_out / "v3_run.log"
        print(f"[dmb-vm] Launching live-micro E2E smoke omp={omp} cpus={os.cpu_count()} deadline={min(args.run_deadline, 3600)}s", flush=True)
        with run_log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(smoke_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fh.write(line)
                log_fh.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait()
        _prune_ephemeral_caches(app_dir, include_scratch_cache=bool(getattr(args, "include_scratch_cache", False)))
        _compress_log_archives(log_dir)
        print(f"[dmb-vm] live-micro smoke done rc={rc} elapsed={round(time.monotonic() - t0, 1)}s summary_exists={summary_p.is_file()}", flush=True)
        return 0 if (rc == 0 and summary_p.is_file()) else (rc or 1)

    if args.prepared_intake_dir:
        raw_prep = Path(args.prepared_intake_dir).expanduser()
        prep_dir = raw_prep if raw_prep.exists() else (REPO_ROOT / raw_prep)
        stage_prepared_intake_into_app(prep_dir, app_dir)

    cmd = build_v3_command(args, app_dir=app_dir, log_dir=log_dir, state_dir=state_dir)
    run_log_path = job_out / "v3_run.log"
    print(f"[dmb-vm] Launching task={args.task_id} omp={omp} cpus={os.cpu_count()} mode={args.mode}", flush=True)
    with run_log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            log_fh.write(line)
            log_fh.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()

    prune_stats = _prune_ephemeral_caches(app_dir, include_scratch_cache=bool(getattr(args, "include_scratch_cache", False)))
    log_gz_stats = _compress_log_archives(log_dir)

    meta_path = log_dir / "v3_run_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    v_metrics = meta.get("verify_metrics") if isinstance(meta.get("verify_metrics"), dict) else {}

    summary = {
        "task_id": args.task_id,
        "agent": "v3",
        "v3_rc": rc,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "status": meta.get("status"),
        "verify_ok": meta.get("verify_ok"),
        "repro_seconds": v_metrics.get("repro_seconds"),
        "total_cost_usd": meta.get("total_cost_usd"),
        "holdout_looks": meta.get("holdout_looks"),
        "upfront_lab": meta.get("upfront_lab"),
        "storage_cleanup": {"pruned_cache": prune_stats, "compressed_logs": log_gz_stats},
        "meta_present": meta_path.is_file(),
        "cli_info": cli_info,
    }
    (job_out / "vm_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[dmb-vm] Finished task={args.task_id} rc={rc} status={summary['status']} elapsed={summary['elapsed_s']}s", flush=True)
    # Exit 0 whenever the pipeline produced a valid run record (including clean blocked_calibration / stopped_after_consortium)
    # so cloud/vm_job.py --shutdown-when-stored uploads verified outputs and shuts down the VM cleanly.
    if summary["status"] == "consortium_execution_failed":
        return rc or 1
    return 0 if (rc == 0 and meta_path.is_file()) else (rc or 1)


if __name__ == "__main__":
    raise SystemExit(main())
