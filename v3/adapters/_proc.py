"""Non-blocking subprocess streaming with idle-stall watchdog and full process-group cleanup."""
from __future__ import annotations

import codecs
import ctypes
import inspect
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable


_SYSTEM_BIN_DIRS = frozenset({"/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"})
_SECRET_TOKEN_RE = re.compile(
    r"(?:\bsk-ant-[A-Za-z0-9_-]{8,}\b"
    r"|\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b"
    r"|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{24,}\b"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bAIza[0-9A-Za-z_-]{35}\b"
    r"|Bearer\s+[A-Za-z0-9._~+/-]{20,}=*"
    r"|AccountKey=[A-Za-z0-9+/=]{16,}"
    r"|[?&]sig=[A-Za-z0-9%+/=]{16,})"
)
_SECRET_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "HF_TOKEN",
    "COILED_TOKEN",
    "DASK_COILED__TOKEN",
    "AZURE_STORAGE_CONNECTION_STRING",
    "AZURE_STORAGE_KEY",
    "AZURE_STORAGE_SAS_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)


def _extract_env_secrets(env: dict[str, str] | None) -> tuple[str, ...]:
    if not env:
        return ()
    vals: list[str] = []
    seen: set[str] = set()
    for k in _SECRET_ENV_KEYS:
        v = str(env.get(k) or "").strip()
        if len(v) >= 8 and v not in seen:
            seen.add(v)
            vals.append(v)
            esc = v.replace("\\", "\\\\").replace('"', '\\"')
            if esc != v and esc not in seen:
                seen.add(esc)
                vals.append(esc)
    return tuple(sorted(vals, key=len, reverse=True))


def redact_secrets(text: str, env: dict[str, str] | None = None, *, _env_secrets: tuple[str, ...] | None = None) -> str:
    """Scrub exact active env secret values first, then known credential patterns, before persisting logs or errors."""
    out = text or ""
    for sec in (_env_secrets if _env_secrets is not None else _extract_env_secrets(env)):
        if sec in out:
            out = out.replace(sec, "[REDACTED_KEY]")
    return _SECRET_TOKEN_RE.sub("[REDACTED_KEY]", out)


def build_cli_path(
    base_path: str | None,
    *,
    include_local_bin: bool = False,
    python_executable: str | Path | None = None,
) -> str:
    """Build a subprocess PATH preserving the active Python env ahead of `/usr/local/bin`.

    Prepending `/usr/local/bin` ahead of the inherited `PATH` shadows conda/venv
    environments (e.g. Coiled's `/opt/coiled/env/bin` with `numba` and scientific
    packages) with a bare system Python. Instead, keep any non-system active Python
    `bin/` dir and the caller's existing `PATH` order first, and append `/usr/local/bin`
    only as a fallback if missing.
    """
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        if entry and entry not in seen:
            seen.add(entry)
            ordered.append(entry)

    py_raw = str(python_executable if python_executable is not None else sys.executable).strip()
    py_bin = os.path.dirname(os.path.abspath(py_raw)) if py_raw else ""
    if py_bin and py_bin not in _SYSTEM_BIN_DIRS:
        _add(py_bin)
    if include_local_bin:
        _add(str(Path.home() / ".local" / "bin"))
    for part in (base_path or "").split(os.pathsep):
        _add(part)
    for fallback in ("/usr/local/bin", "/usr/bin", "/bin"):
        _add(fallback)
    return os.pathsep.join(ordered)


def _pg_alive(pgid: int) -> bool:
    """Return True if any process in process group `pgid` is still alive."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _parse_ps_cputime(raw: str) -> float | None:
    """Parse POSIX `ps -o time=` format (`[[DD-]HH:]MM:SS[.ff]`) into CPU seconds."""
    s = raw.strip()
    if not s:
        return None
    days = 0.0
    if "-" in s:
        d_part, s = s.split("-", 1)
        try:
            days = float(d_part)
        except ValueError:
            return None
    parts = s.split(":")
    try:
        if len(parts) == 3:
            return days * 86400.0 + float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return days * 86400.0 + float(parts[0]) * 60.0 + float(parts[1])
        return float(parts[0])
    except ValueError:
        return None


def _pg_cpu_map_procfs(pgid: int) -> dict[tuple[int, str], float] | None:
    """Linux `/proc` reader: map `(pid, starttime)` -> user+system CPU seconds in process group `pgid`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    try:
        clk_tck = float(os.sysconf("SC_CLK_TCK"))
    except Exception:
        clk_tck = 100.0
    if clk_tck <= 0:
        clk_tck = 100.0
    out: dict[tuple[int, str], float] = {}
    target = int(pgid)
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        rp = raw.rfind(")")
        if rp < 0:
            continue
        fields = raw[rp + 2 :].split()
        # After '(comm) ': fields[0]=state, [1]=ppid, [2]=pgrp, ..., [11]=utime, [12]=stime, ..., [19]=starttime
        if len(fields) < 20:
            continue
        try:
            if int(fields[2]) != target:
                continue
            cpu_s = (int(fields[11]) + int(fields[12])) / clk_tck
            out[(int(entry.name), fields[19])] = cpu_s
        except ValueError:
            continue
    return out if out else None


def _pg_cpu_map_darwin(pgid: int) -> dict[tuple[int, str], float] | None:
    """macOS `libproc` fallback when `/bin/ps` is blocked (e.g., sandboxed runners)."""
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

        class _Timebase(ctypes.Structure):
            _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

        class _ProcTaskInfo(ctypes.Structure):
            _fields_ = [
                ("pti_virtual_size", ctypes.c_uint64),
                ("pti_resident_size", ctypes.c_uint64),
                ("pti_total_user", ctypes.c_uint64),
                ("pti_total_system", ctypes.c_uint64),
                ("pti_threads_user", ctypes.c_uint64),
                ("pti_threads_system", ctypes.c_uint64),
                ("pti_policy", ctypes.c_int32),
                ("pti_faults", ctypes.c_int32),
                ("pti_pageins", ctypes.c_int32),
                ("pti_cow_faults", ctypes.c_int32),
                ("pti_messages_sent", ctypes.c_int32),
                ("pti_messages_received", ctypes.c_int32),
                ("pti_syscalls_mach", ctypes.c_int32),
                ("pti_syscalls_unix", ctypes.c_int32),
                ("pti_csw", ctypes.c_int32),
                ("pti_threadnum", ctypes.c_int32),
                ("pti_numrunning", ctypes.c_int32),
                ("pti_priority", ctypes.c_int32),
            ]

        tbase = _Timebase()
        lib.mach_timebase_info.argtypes = [ctypes.POINTER(_Timebase)]
        lib.mach_timebase_info.restype = ctypes.c_int
        scale_s = 1e-9
        if lib.mach_timebase_info(ctypes.byref(tbase)) == 0 and tbase.denom:
            scale_s = (float(tbase.numer) / float(tbase.denom)) * 1e-9

        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listchildpids.restype = ctypes.c_int

        # BFS all descendant PIDs starting from the process-group leader.
        seen: set[int] = set()
        queue = [int(pgid)]
        buf = (ctypes.c_int32 * 256)()
        while queue and len(seen) < 256:
            pid = queue.pop()
            if pid <= 0 or pid in seen:
                continue
            seen.add(pid)
            nbytes = lib.proc_listchildpids(pid, buf, ctypes.sizeof(buf))
            if nbytes > 0:
                for i in range(min(256, nbytes // 4)):
                    cpid = int(buf[i])
                    if cpid > 0 and cpid not in seen:
                        queue.append(cpid)

        out: dict[tuple[int, str], float] = {}
        for pid in seen:
            info = _ProcTaskInfo()
            rc = lib.proc_pidinfo(pid, 4, 0, ctypes.byref(info), ctypes.sizeof(info))
            if rc > 0:
                out[(pid, "")] = (int(info.pti_total_user) + int(info.pti_total_system)) * scale_s
        return out if out else None
    except Exception:
        return None


def _pg_cpu_map(pgid: int) -> dict[tuple[int, str], float] | None:
    """Return per-process `(pid, starttime) -> CPU seconds` across live processes in process group `pgid`."""
    cmap = _pg_cpu_map_procfs(pgid)
    if cmap is not None:
        return cmap
    try:
        out = subprocess.check_output(
            ["ps", "-A", "-o", "pgid=,pid=,time="],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return _pg_cpu_map_darwin(pgid)
    res: dict[tuple[int, str], float] = {}
    target = str(int(pgid))
    for line in out.splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[0] == target:
            try:
                pid_i = int(cols[1])
            except ValueError:
                continue
            val = _parse_ps_cputime(cols[2])
            if val is not None:
                res[(pid_i, "")] = val
    return res if res else _pg_cpu_map_darwin(pgid)


def _cpu_delta_since(
    prev: dict[tuple[int, str], float] | None,
    curr: dict[tuple[int, str], float] | None,
) -> float:
    """Monotonic positive CPU delta across worker turnover (exiting workers never subtract from new workers)."""
    if not curr:
        return 0.0
    prev_m = prev or {}
    delta = 0.0
    for key, cpu_s in curr.items():
        old_s = prev_m.get(key)
        if old_s is None:
            delta += max(0.0, cpu_s)
        elif cpu_s >= old_s:
            delta += cpu_s - old_s
        else:
            # PID reuse when starttime tag is unavailable (ps/darwin): treat fresh counter as new CPU work.
            delta += max(0.0, cpu_s)
    return delta


def _pg_cpu_seconds(pgid: int) -> float | None:
    """Convenience total CPU seconds across live processes in process group `pgid`."""
    cmap = _pg_cpu_map(pgid)
    return sum(cmap.values()) if cmap is not None else None


def _terminate_pg(proc: subprocess.Popen[bytes], *, grace_s: float = 5.0) -> None:
    """Terminate an entire process group cleanly, escalating SIGTERM -> SIGKILL even if leader exits early."""
    pgid = proc.pid
    if proc.poll() is not None and not _pg_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    # Wait up to grace_s for BOTH leader and all descendants in pgid to exit cleanly
    t_end = time.monotonic() + max(0.2, float(grace_s))
    while time.monotonic() < t_end:
        leader_done = proc.poll() is not None
        if leader_done and not _pg_alive(pgid):
            return
        if not leader_done:
            try:
                proc.wait(timeout=min(0.1, max(0.01, t_end - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(min(0.05, max(0.01, t_end - time.monotonic())))

    # Escalate SIGKILL to the entire process group if leader OR any descendant survived SIGTERM
    if proc.poll() is None or _pg_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if `fn` accepts keyword argument `name` (or **kwargs)."""
    try:
        sig = inspect.signature(fn)
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        return False


def detect_timeout_reason(lines: list[str], timed_out: bool) -> str | None:
    """Classify timeout reason from stream markers ('idle_stall' vs 'hard_timeout')."""
    if not timed_out:
        return None
    for ln in reversed(lines[-6:]):
        if "[v3] IDLE STALL TIMEOUT" in ln:
            return "idle_stall"
    return "hard_timeout"


def stream_popen(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    log_path: Path,
    stdin_text: str | None = None,
    timeout_s: float | None = None,
    idle_timeout_s: float | None = None,
) -> tuple[int, list[str], bool]:
    """Run a CLI subprocess streaming stdout+stderr non-blockingly to log_path.

    Supports both:
      - `idle_timeout_s`: true stall/freeze watchdog (kills only when zero output arrives for N seconds)
      - `timeout_s`: optional hard wall-clock safety fuse (`None` = unlimited while streaming output)
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    now0 = time.monotonic()
    deadline = (now0 + float(timeout_s)) if (timeout_s is not None and float(timeout_s) > 0) else None
    idle_limit = float(idle_timeout_s) if (idle_timeout_s is not None and float(idle_timeout_s) > 0) else None
    last_activity = now0

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    assert proc.stdout is not None
    out_fd = proc.stdout.fileno()
    os.set_blocking(out_fd, False)

    stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else b""
    stdin_off = 0
    in_fd: int | None = None
    if proc.stdin is not None:
        if stdin_bytes:
            in_fd = proc.stdin.fileno()
            os.set_blocking(in_fd, False)
        else:
            try:
                proc.stdin.close()
            except Exception:
                pass

    lines: list[str] = []
    env_secrets = _extract_env_secrets(env if env is not None else dict(os.environ))
    buf = ""
    utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    timed_out = False
    idle_stalled = False
    seen_result_at: float | None = None
    last_pg_cpu_map: dict[tuple[int, str], float] | None = _pg_cpu_map(proc.pid) if idle_limit is not None else None
    acc_cpu_delta: float = 0.0
    last_cpu_sample_at: float = now0
    sel = selectors.DefaultSelector()
    sel.register(out_fd, selectors.EVENT_READ, data="out")
    if in_fd is not None:
        sel.register(in_fd, selectors.EVENT_WRITE, data="in")

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            eof = False
            while not eof:
                now = time.monotonic()
                rem_hard = (deadline - now) if deadline is not None else None
                rem_idle = (last_activity + idle_limit - now) if idle_limit is not None else None
                if rem_hard is not None and rem_hard <= 0:
                    timed_out = True
                    break
                if rem_idle is not None and rem_idle <= 0:
                    curr_map = _pg_cpu_map(proc.pid)
                    if curr_map is not None:
                        acc_cpu_delta += _cpu_delta_since(last_pg_cpu_map, curr_map)
                        last_pg_cpu_map = curr_map
                    min_cpu_delta = min(0.5, max(0.05, 0.20 * idle_limit))
                    if curr_map is not None and acc_cpu_delta >= min_cpu_delta:
                        # Process group is actively burning CPU (robust across worker pool exits/restarts).
                        acc_cpu_delta = 0.0
                        last_cpu_sample_at = now
                        last_activity = now
                        rem_idle = idle_limit
                    else:
                        timed_out = True
                        idle_stalled = True
                        break
                elif idle_limit is not None and (now - last_cpu_sample_at) >= min(10.0, max(0.25, idle_limit / 3.0)):
                    curr_map = _pg_cpu_map(proc.pid)
                    if curr_map is not None:
                        acc_cpu_delta += _cpu_delta_since(last_pg_cpu_map, curr_map)
                        last_pg_cpu_map = curr_map
                    last_cpu_sample_at = now
                if seen_result_at is not None and (now - seen_result_at) > 15.0:
                    break
                wait_candidates = [0.25]
                if rem_hard is not None:
                    wait_candidates.append(rem_hard)
                if rem_idle is not None:
                    wait_candidates.append(rem_idle)
                wait_s = min(wait_candidates)
                events = sel.select(timeout=max(0.01, wait_s))
                for key, _mask in events:
                    if key.data == "in" and in_fd is not None and proc.stdin is not None:
                        try:
                            written = os.write(in_fd, stdin_bytes[stdin_off : stdin_off + 65536])
                            stdin_off += written
                        except (BrokenPipeError, OSError):
                            stdin_off = len(stdin_bytes)
                        if stdin_off >= len(stdin_bytes):
                            try:
                                sel.unregister(in_fd)
                            except Exception:
                                pass
                            try:
                                proc.stdin.close()
                            except Exception:
                                pass
                            in_fd = None
                    elif key.data == "out":
                        try:
                            chunk = os.read(out_fd, 65536)
                        except BlockingIOError:
                            continue
                        except OSError:
                            chunk = b""
                        if not chunk:
                            eof = True
                            break
                        last_activity = time.monotonic()
                        acc_cpu_delta = 0.0
                        if idle_limit is not None and (last_activity - last_cpu_sample_at) >= 10.0:
                            c_now = _pg_cpu_map(proc.pid)
                            if c_now is not None:
                                last_pg_cpu_map = c_now
                                last_cpu_sample_at = last_activity
                        text = utf8_dec.decode(chunk, final=False)
                        buf += text
                        while "\n" in buf:
                            ln, buf = buf.split("\n", 1)
                            full_ln = redact_secrets(ln + "\n", _env_secrets=env_secrets)
                            lf.write(full_ln)
                            lines.append(full_ln)
                            if '"type":"result"' in full_ln or '"type": "result"' in full_ln:
                                seen_result_at = time.monotonic()
                if not events and proc.poll() is not None:
                    # Drain any remaining buffered bytes after child exit
                    try:
                        chunk = os.read(out_fd, 65536)
                    except (BlockingIOError, OSError):
                        chunk = b""
                    if chunk:
                        last_activity = time.monotonic()
                        buf += utf8_dec.decode(chunk, final=False)
                    else:
                        break
            tail_txt = utf8_dec.decode(b"", final=True)
            if tail_txt:
                buf += tail_txt
            if buf:
                safe_buf = redact_secrets(buf, _env_secrets=env_secrets)
                lf.write(safe_buf)
                lines.append(safe_buf)
            if timed_out:
                if idle_stalled:
                    marker = (
                        f"\n[v3] IDLE STALL TIMEOUT after {idle_limit:.0f}s without output; "
                        f"terminating process group gracefully\n"
                    )
                else:
                    marker = f"\n[v3] TIMEOUT after {timeout_s}s; terminating process group gracefully\n"
                lf.write(marker)
                lines.append(marker)
            if timed_out or proc.poll() is None or _pg_alive(proc.pid):
                _terminate_pg(proc)
    finally:
        sel.close()
        _terminate_pg(proc)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    rc = proc.returncode if proc.returncode is not None else (124 if timed_out else 0)
    return rc, lines, timed_out
