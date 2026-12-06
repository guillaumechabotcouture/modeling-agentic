"""OpenAI Codex CLI adapter supporting read-only multimodal auditing and builder execution."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from v3.adapters._proc import stream_popen


_RO_SANDBOX_CACHE: bool | None = None


def _read_only_sandbox_supported() -> bool:
    """Return True if Codex's `--sandbox read-only` can execute shell commands in this environment.

    On macOS (Seatbelt) this works natively; inside unprivileged Linux Docker containers,
    Codex's embedded `bwrap` requires `CLONE_NEWUSER`, which the container kernel denies
    (`bwrap: No permissions to create a new namespace`), blinding every code/policy critic.
    """
    global _RO_SANDBOX_CACHE
    if _RO_SANDBOX_CACHE is not None:
        return _RO_SANDBOX_CACHE
    if sys.platform != "linux":
        _RO_SANDBOX_CACHE = True
        return True
    try:
        r = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ctypes; rc = ctypes.CDLL(None).unshare(0x10000000); raise SystemExit(0 if rc == 0 else 1)",
            ],
            capture_output=True,
            timeout=5,
        )
        _RO_SANDBOX_CACHE = (r.returncode == 0)
    except Exception:
        _RO_SANDBOX_CACHE = False
    return _RO_SANDBOX_CACHE


def _snapshot_dir_hashes(root: Path, *, max_files: int = 2000, max_bytes: int = 5_000_000) -> dict[str, str]:
    """Fast SHA-256 snapshot of workspace files for read-only verification inside containers."""
    snap: dict[str, str] = {}
    if not root.is_dir():
        return snap
    skip_dirs = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fn in filenames:
            if count >= max_files:
                return snap
            p = Path(dirpath) / fn
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                st = p.stat()
                rel = str(p.relative_to(root))
                if st.st_size > max_bytes:
                    snap[rel] = f"size:{st.st_size}:mtime:{int(st.st_mtime)}"
                else:
                    snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
                count += 1
            except OSError:
                continue
    return snap


def estimate_openai_cost(model: str, inp: int, cached: int, out: int) -> float:
    m = model.lower()
    in_rate, cache_rate, out_rate = (2.5, 0.25, 15.0)
    if "mini" in m or "nano" in m:
        in_rate, cache_rate, out_rate = (0.4, 0.1, 1.6)
    uncached = max(0, inp - cached)
    return round((uncached * in_rate + cached * cache_rate + out * out_rate) / 1_000_000.0, 4)


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    """Create a 0600 file atomically without any world-readable window."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, json.dumps(payload).encode("utf-8"))
    finally:
        os.close(fd)


def run_codex(
    prompt: str,
    *,
    model: str,
    cwd: str | Path,
    codex_home: str | Path,
    log_path: Path,
    resume: bool = False,
    read_only: bool = False,
    images: list[str] | None = None,
    timeout_s: int = 3600,
    extra_env: dict[str, str] | None = None,
    popen_fn: Callable[..., tuple[int, list[str], bool]] = stream_popen,
) -> dict[str, Any]:
    """Run OpenAI Codex CLI (optionally attaching up to 6 PNG images for multimodal figure audit)."""
    os.makedirs(str(codex_home), mode=0o700, exist_ok=True)
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    api_key = env.get("OPENAI_API_KEY", "").strip()
    auth_p = Path(codex_home) / "auth.json"
    wrote_auth = False
    if api_key:
        _write_private_json(auth_p, {"OPENAI_API_KEY": api_key})
        wrote_auth = True

    env.update({
        "CODEX_HOME": str(codex_home),
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "PATH": f"/usr/local/bin:{env.get('PATH', '/usr/bin:/bin')}",
    })
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    cmd = ["codex", "exec"]
    if resume:
        cmd += ["resume", "--last"]
    use_ro_hash_guard = False
    if read_only:
        if _read_only_sandbox_supported():
            cmd += ["--sandbox", "read-only", "-c", 'approval_policy="never"']
        else:
            # Unprivileged Linux container (external Docker sandbox): embedded bwrap fails EPERM.
            # Bypass inner bwrap so read-only critics can actually run Python/rg audits, and verify
            # zero workspace mutations deterministically via pre/post SHA-256 snapshots.
            cmd += ["--dangerously-bypass-approvals-and-sandbox"]
            use_ro_hash_guard = True
    else:
        cmd += ["--dangerously-bypass-approvals-and-sandbox"]
    cmd += [
        "--skip-git-repo-check",
        "--model", model,
        "--json",
    ]
    valid_imgs = [p for p in (images or []) if Path(p).is_file()][:6]
    for img in valid_imgs:
        cmd += ["--image", img]
    cmd += ["--", prompt]

    pre_snap = _snapshot_dir_hashes(Path(cwd)) if use_ro_hash_guard else {}
    t0 = time.monotonic()
    print(
        f"[v3] running codex ({model}, resume={resume}, ro={read_only}, ro_guard={use_ro_hash_guard}, "
        f"imgs={len(valid_imgs)}, tmo={timeout_s}s)...",
        flush=True,
    )
    try:
        rc, lines, timed_out = popen_fn(
            cmd, cwd=str(cwd), env=env, log_path=log_path, stdin_text=None, timeout_s=timeout_s
        )
    finally:
        if wrote_auth:
            try:
                auth_p.unlink(missing_ok=True)
            except OSError:
                pass
    elapsed = round(time.monotonic() - t0, 1)

    read_only_mutations: list[str] = []
    if use_ro_hash_guard:
        post_snap = _snapshot_dir_hashes(Path(cwd))
        for k in sorted(set(pre_snap) | set(post_snap)):
            if pre_snap.get(k) != post_snap.get(k):
                read_only_mutations.append(k)
        if read_only_mutations:
            print(
                f"[v3] WARNING: read-only codex critic modified {len(read_only_mutations)} file(s): "
                f"{read_only_mutations[:5]}",
                flush=True,
            )

    in_tok = cache_tok = out_tok = 0
    tool_rejections = 0
    commands_executed = 0
    commands_failed = 0
    final_text = ""
    for line in lines:
        s = line.strip()
        if (
            "approval request failed" in s
            or "bwrap: No permissions" in s
            or "No permissions to create a new namespace" in s
        ):
            tool_rejections += 1
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            in_tok += int(u.get("input_tokens") or 0)
            cache_tok += int(u.get("cached_input_tokens") or 0)
            out_tok += int(u.get("output_tokens") or 0)
        elif ev.get("type") == "item.completed" and isinstance(ev.get("item"), dict):
            it = ev["item"]
            if it.get("type") == "agent_message" and isinstance(it.get("text"), str):
                final_text = it["text"]
            elif it.get("type") == "command_execution":
                commands_executed += 1
                ec = it.get("exit_code")
                if ec is not None and ec != 0:
                    commands_failed += 1

    cost_usd = estimate_openai_cost(model, in_tok, cache_tok, out_tok)
    print(
        f"[v3] codex done rc={rc} timed_out={timed_out} {elapsed}s "
        f"cmds={commands_executed} failed={commands_failed} rej={tool_rejections} "
        f"in={in_tok} cache={cache_tok} out={out_tok} est_cost=${cost_usd:.3f}",
        flush=True,
    )
    return {
        "provider": "openai",
        "model": model,
        "rc": rc,
        "timed_out": timed_out,
        "seconds": elapsed,
        "cost_usd": cost_usd,
        "cost_estimated": True,
        "input_tokens": in_tok,
        "cached_tokens": cache_tok,
        "output_tokens": out_tok,
        "commands_executed": commands_executed,
        "commands_failed": commands_failed,
        "tool_rejections": tool_rejections,
        "read_only_mutations": read_only_mutations,
        "final_text": final_text,
    }
