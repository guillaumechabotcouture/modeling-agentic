"""Non-blocking subprocess streaming with idle-stall watchdog and full process-group cleanup."""
from __future__ import annotations

import codecs
import inspect
import os
import selectors
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable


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
    buf = ""
    utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    timed_out = False
    idle_stalled = False
    seen_result_at: float | None = None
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
                    timed_out = True
                    idle_stalled = True
                    break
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
                        text = utf8_dec.decode(chunk, final=False)
                        buf += text
                        while "\n" in buf:
                            ln, buf = buf.split("\n", 1)
                            full_ln = ln + "\n"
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
                lf.write(buf)
                lines.append(buf)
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
