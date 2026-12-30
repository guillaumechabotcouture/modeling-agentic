"""OpenAI Codex CLI adapter supporting read-only multimodal auditing and builder execution."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from v3.adapters._proc import accepts_kwarg, build_cli_path, detect_timeout_reason, stream_popen
from v3.lib.v5_audit_helpers import lines_have_successful_result, resolve_codex_fallback_usage

DEFAULT_CODEX_MODEL = "gpt-rosalind-astra"
DEFAULT_CODEX_FALLBACK_MODEL = "gpt-6.2-sol-healthcare"

_RO_SANDBOX_CACHE: bool | None = None
_UNAVAILABLE_MODELS_LOCK = threading.Lock()
_UNAVAILABLE_MODELS: set[tuple[str, str]] = set()
_MODEL_PROXIMITY_RE = re.compile(
    r"(?:\bmodel\b.{0,48}\b(?:does not exist|is not supported|not supported)\b"
    r"|\b(?:does not exist|is not supported|not supported)\b.{0,48}\bmodel\b)",
    re.I,
)


def reset_unavailable_models() -> None:
    """Clear the per-process unavailable-model cache (intended for unit tests)."""
    with _UNAVAILABLE_MODELS_LOCK:
        _UNAVAILABLE_MODELS.clear()


def _auth_cache_fingerprint(env: dict[str, str]) -> str:
    """Compute a non-secret fingerprint scoping unavailable-model cache entries to auth identity + endpoint."""
    api_key = env.get("OPENAI_API_KEY", "").strip()
    force_key = bool(env.get("V3_FORCE_API_KEY_AUTH"))
    base_url = env.get("OPENAI_BASE_URL", "").strip()
    host_auth = _host_codex_auth_path()
    host_tag = "none"
    if host_auth is not None:
        try:
            st = host_auth.stat()
            host_tag = f"{st.st_size}:{int(st.st_mtime)}:{hashlib.sha256(host_auth.read_bytes()).hexdigest()[:12]}"
        except OSError:
            host_tag = "err"
    key_tag = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16] if api_key else "none"
    return hashlib.sha256(f"{key_tag}|{host_tag}|{int(force_key)}|{base_url}".encode("utf-8")).hexdigest()[:16]


def _extract_codex_error_text(lines: list[str]) -> str:
    """Extract only stderr/non-JSON lines and explicit JSON error/turn.failed payloads (ignore tool stdout)."""
    parts: list[str] = []
    for raw in lines[-60:]:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                ev = json.loads(s)
            except ValueError:
                parts.append(s)
                continue
            if isinstance(ev, dict):
                etype = str(ev.get("type") or "")
                if etype in ("error", "turn.failed") or ("error" in ev and etype != "item.completed"):
                    parts.append(json.dumps(ev))
            continue
        parts.append(s)
    return "\n".join(parts).lower()


def _is_model_access_error(
    rc: int,
    lines: list[str],
    in_tok: int,
    out_tok: int,
    commands_executed: int = 0,
) -> bool:
    """Return True when Codex exited non-zero BEFORE doing work because the requested model is unavailable."""
    if rc == 0 or out_tok > 0 or commands_executed > 0:
        return False
    blob = _extract_codex_error_text(lines)
    if not blob:
        return False
    markers = (
        "model_not_found",
        "do not have access",
        "not supported when using codex with a chatgpt account",
        "unsupported_model",
        "model is not available",
        "invalid model",
        "unknown model",
        "access denied to model",
    )
    if any(m in blob for m in markers):
        return True
    return bool(_MODEL_PROXIMITY_RE.search(blob))


def _host_codex_auth_path() -> Path | None:
    p = Path.home() / ".codex" / "auth.json"
    try:
        if p.is_file() and not p.is_symlink():
            return p
    except OSError:
        pass
    return None


def _read_only_sandbox_supported() -> bool:
    """Return True if Codex's `--sandbox read-only` can execute shell commands in this environment.

    On macOS (Seatbelt) this works natively; on Linux, Codex's embedded `codex-linux-sandbox`
    requires BOTH user namespaces (`CLONE_NEWUSER`) AND `bubblewrap` (`bwrap`). Inside Docker or
    cloud VMs without `bwrap` (or without user-namespace permission), `--sandbox read-only` fails
    with `Unable to spawn codex-linux-sandbox`, blinding every code/policy critic unless we fall
    back to `--dangerously-bypass-approvals-and-sandbox` + deterministic host SHA-256 `ro_guard`.
    """
    global _RO_SANDBOX_CACHE
    if _RO_SANDBOX_CACHE is not None:
        return _RO_SANDBOX_CACHE
    if sys.platform != "linux":
        _RO_SANDBOX_CACHE = True
        return True
    if shutil.which("bwrap") is None:
        _RO_SANDBOX_CACHE = False
        return False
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
    # Exclude orchestrator checkpoint / MCP telemetry files flushed concurrently by parent threads
    skip_files = {"v3_run_meta.json", "mcp_telemetry.jsonl"}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fn in filenames:
            if fn in skip_files or (fn.startswith(".v3_meta_") and fn.endswith(".tmp")):
                continue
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


def _copy_private_file(src: Path, dst: Path) -> None:
    """Copy a credential file atomically with 0600 permissions."""
    data = src.read_bytes()
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _run_codex_once(
    prompt: str,
    *,
    model: str,
    cwd: str | Path,
    codex_home: str | Path,
    log_path: Path,
    resume: bool,
    read_only: bool,
    images: list[str] | None,
    timeout_s: int,
    idle_timeout_s: int | None,
    extra_env: dict[str, str] | None,
    prefer_host_login: bool,
    popen_fn: Callable[..., tuple[int, list[str], bool]],
) -> tuple[dict[str, Any], list[str]]:
    """Execute a single Codex CLI invocation and return `(result_dict, raw_lines)`."""
    os.makedirs(str(codex_home), mode=0o700, exist_ok=True)
    env = {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        **os.environ,
        **(extra_env or {}),
    }
    api_key = env.get("OPENAI_API_KEY", "").strip()
    auth_p = Path(codex_home) / "auth.json"
    dst_cfg = Path(codex_home) / "config.toml"
    host_auth = _host_codex_auth_path() if prefer_host_login else None
    use_host_login = bool(
        host_auth is not None
        and not auth_p.exists()
        and (model.lower().startswith("gpt-rosalind") or not api_key)
        and not env.get("V3_FORCE_API_KEY_AUTH")
    )
    wrote_auth = False
    wrote_cfg = False
    if use_host_login and host_auth is not None:
        _copy_private_file(host_auth, auth_p)
        wrote_auth = True
        env.pop("OPENAI_API_KEY", None)
        # Copy non-secret config.toml if present so host Codex profile/enterprise settings stay aligned;
        # cleaned up in finally: so subsequent API-key invocations do not inherit host profile settings.
        host_cfg = host_auth.parent / "config.toml"
        if host_cfg.is_file() and not host_cfg.is_symlink() and not dst_cfg.exists():
            try:
                shutil.copy2(host_cfg, dst_cfg)
                wrote_cfg = True
            except OSError:
                pass
    elif api_key:
        _write_private_json(auth_p, {"OPENAI_API_KEY": api_key})
        wrote_auth = True

    env.update({
        "CODEX_HOME": str(codex_home),
        "PATH": build_cli_path(env.get("PATH"), include_local_bin=True),
    })
    if api_key and not use_host_login:
        env["OPENAI_API_KEY"] = api_key

    cmd = ["codex", "exec"]
    if resume:
        cmd += ["resume", "--last"]
    use_ro_hash_guard = False
    sandbox_ok = _read_only_sandbox_supported()
    if sandbox_ok and sys.platform == "linux":
        # Codex refuses to materialize helper PATH aliases (`codex-linux-sandbox`) when CODEX_HOME is under /tmp
        if str(Path(codex_home).resolve()).startswith("/tmp/") and shutil.which("codex-linux-sandbox") is None:
            sandbox_ok = False
    if read_only:
        if sandbox_ok:
            cmd += ["--sandbox", "read-only", "-c", 'approval_policy="never"']
        else:
            # Unprivileged Linux container (external Docker sandbox): embedded bwrap fails EPERM.
            # Bypass inner bwrap so read-only critics can actually run Python/rg audits, and verify
            # zero workspace mutations deterministically via pre/post SHA-256 snapshots.
            cmd += ["--dangerously-bypass-approvals-and-sandbox"]
            use_ro_hash_guard = True
    else:
        if sandbox_ok:
            # Enterprise ChatGPT Codex policy rejects --dangerously-bypass-approvals-and-sandbox
            # on host OSes where native workspace-write sandboxing works cleanly.
            cmd += ["--sandbox", "workspace-write", "-c", 'approval_policy="never"']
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
    # Pass prompt via stdin (`-`) rather than argv so >128 KB prompts never hit Linux MAX_ARG_STRLEN (Errno 7).
    cmd.append("-")

    pre_snap = _snapshot_dir_hashes(Path(cwd)) if use_ro_hash_guard else {}
    start_wall = time.time()
    t0 = time.monotonic()
    auth_mode = "host_login" if use_host_login else ("api_key" if api_key else "existing_home")
    idle_str = f", idle={idle_timeout_s}s" if idle_timeout_s else ""
    tmo_str = f"tmo={timeout_s}s" if timeout_s is not None else "tmo=none"
    print(
        f"[v3] running codex ({model}, auth={auth_mode}, resume={resume}, ro={read_only}, "
        f"ro_guard={use_ro_hash_guard}, imgs={len(valid_imgs)}, {tmo_str}{idle_str})...",
        flush=True,
    )
    pkw: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "log_path": log_path,
        "stdin_text": prompt,
        "timeout_s": timeout_s,
    }
    if idle_timeout_s is not None and accepts_kwarg(popen_fn, "idle_timeout_s"):
        pkw["idle_timeout_s"] = idle_timeout_s
    try:
        rc, lines, timed_out = popen_fn(cmd, **pkw)
    finally:
        if wrote_auth:
            try:
                auth_p.unlink(missing_ok=True)
            except OSError:
                pass
        if wrote_cfg:
            try:
                dst_cfg.unlink(missing_ok=True)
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
        if ev.get("type") == "item.completed" and isinstance(ev.get("item"), dict):
            it = ev["item"]
            if it.get("type") == "agent_message" and isinstance(it.get("text"), str):
                final_text = it["text"]
            elif it.get("type") == "command_execution":
                commands_executed += 1
                ec = it.get("exit_code")
                if ec is not None and ec != 0:
                    commands_failed += 1

    in_tok, cache_tok, out_tok, cost_usd = resolve_codex_fallback_usage(
        lines, (in_tok, cache_tok, out_tok), model=model, prompt=prompt,
        codex_home=Path(codex_home), timed_out=timed_out, estimate_cost_fn=estimate_openai_cost,
        min_mtime=start_wall,
    )
    tmo_reason = detect_timeout_reason(lines, timed_out)
    tmo_tag = f" ({tmo_reason})" if tmo_reason else ""
    print(
        f"[v3] codex done rc={rc} timed_out={timed_out}{tmo_tag} {elapsed}s "
        f"cmds={commands_executed} failed={commands_failed} rej={tool_rejections} "
        f"in={in_tok} cache={cache_tok} out={out_tok} est_cost=${cost_usd:.3f}",
        flush=True,
    )
    res = {
        "provider": "openai",
        "model": model,
        "rc": rc,
        "timed_out": timed_out,
        "timeout_reason": tmo_reason,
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
        "log_path": str(log_path),
        "result_received": lines_have_successful_result(lines),
    }
    return res, lines


def run_codex(
    prompt: str,
    *,
    model: str = DEFAULT_CODEX_MODEL,
    fallback_model: str | None = DEFAULT_CODEX_FALLBACK_MODEL,
    cwd: str | Path,
    codex_home: str | Path,
    log_path: Path,
    resume: bool = False,
    read_only: bool = False,
    images: list[str] | None = None,
    timeout_s: int | None = None,
    idle_timeout_s: int | None = None,
    extra_env: dict[str, str] | None = None,
    popen_fn: Callable[..., tuple[int, list[str], bool]] = stream_popen,
) -> dict[str, Any]:
    """Run OpenAI Codex CLI (multimodal up to 6 PNGs) with automatic fallback when primary model is unavailable."""
    stage_deadline = (time.monotonic() + float(timeout_s)) if (timeout_s is not None and float(timeout_s) > 0) else None
    req_model = model
    fb = (fallback_model or "").strip() or None
    eff_env = dict(os.environ)
    if extra_env:
        eff_env.update(extra_env)
    eff_api_key = eff_env.get("OPENAI_API_KEY", "").strip()
    force_key = bool(eff_env.get("V3_FORCE_API_KEY_AUTH"))
    host_auth_present = (not force_key) and (_host_codex_auth_path() is not None)
    auth_fp = _auth_cache_fingerprint(eff_env)
    cache_key = (req_model, auth_fp)
    # P1-2 Fix: Retain host login on fallback when no OPENAI_API_KEY is configured (ChatGPT-login-only users)
    fb_prefer_host = not bool(eff_api_key)

    with _UNAVAILABLE_MODELS_LOCK:
        cached_unavail = cache_key in _UNAVAILABLE_MODELS

    # Fast-path API-key fallback: gpt-rosalind-* is ChatGPT-login-only and guaranteed 404 on pure OPENAI_API_KEY
    # without host ChatGPT login; skip the wasted ~16.5s doomed primary probe on live Codex invocations.
    api_key_only_skip = bool(
        popen_fn is stream_popen
        and fb
        and fb != req_model
        and eff_api_key
        and not host_auth_present
        and req_model.strip().lower().startswith("gpt-rosalind")
    )

    if (cached_unavail or api_key_only_skip) and fb and fb != req_model:
        res, _ = _run_codex_once(
            prompt,
            model=fb,
            cwd=cwd,
            codex_home=codex_home,
            log_path=log_path,
            resume=resume,
            read_only=read_only,
            images=images,
            timeout_s=timeout_s,
            idle_timeout_s=idle_timeout_s,
            extra_env=extra_env,
            prefer_host_login=fb_prefer_host,
            popen_fn=popen_fn,
        )
        res["requested_model"] = req_model
        res["fallback_triggered"] = True
        res["fallback_reason"] = "api_key_only_fast_fallback" if api_key_only_skip and not cached_unavail else "cached_model_unavailable"
        return res

    res, lines = _run_codex_once(
        prompt,
        model=req_model,
        cwd=cwd,
        codex_home=codex_home,
        log_path=log_path,
        resume=resume,
        read_only=read_only,
        images=images,
        timeout_s=timeout_s,
        idle_timeout_s=idle_timeout_s,
        extra_env=extra_env,
        prefer_host_login=True,
        popen_fn=popen_fn,
    )
    if (
        fb
        and fb != req_model
        and not res["timed_out"]
        and _is_model_access_error(
            res["rc"], lines, res["input_tokens"], res["output_tokens"], int(res.get("commands_executed") or 0)
        )
    ):
        with _UNAVAILABLE_MODELS_LOCK:
            _UNAVAILABLE_MODELS.add(cache_key)
        rem_s: int | None = int(round(stage_deadline - time.monotonic())) if stage_deadline is not None else None
        if rem_s is not None and rem_s < 15:
            res["requested_model"] = req_model
            res["fallback_triggered"] = False
            res["fallback_reason"] = "deadline_exhausted"
            return res
        rem_str = f"rem={rem_s}s" if rem_s is not None else "rem=none"
        print(
            f"[v3] codex model '{req_model}' unavailable for current auth (rc={res['rc']}); "
            f"falling back to '{fb}' ({rem_str})...",
            flush=True,
        )
        fb_log = log_path.with_name(f"{log_path.stem}_fallback{log_path.suffix}")
        # If resuming failed on primary model, avoid resuming the failed attempt's session on fallback
        fb_resume = False if resume else False
        fb_prompt = (
            "NOTE: Continuing cleanly from existing workspace files on disk after model fallback.\n\n" + prompt
            if resume
            else prompt
        )
        fb_res, _ = _run_codex_once(
            fb_prompt,
            model=fb,
            cwd=cwd,
            codex_home=codex_home,
            log_path=fb_log,
            resume=fb_resume,
            read_only=read_only,
            images=images,
            timeout_s=rem_s,
            idle_timeout_s=idle_timeout_s,
            extra_env=extra_env,
            prefer_host_login=fb_prefer_host,
            popen_fn=popen_fn,
        )
        fb_res["requested_model"] = req_model
        fb_res["fallback_triggered"] = True
        fb_res["fallback_reason"] = "model_access_error"
        return fb_res

    res["requested_model"] = req_model
    res["fallback_triggered"] = False
    return res
