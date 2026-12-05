"""Non-blocking subprocess streaming with graceful process-group termination."""
from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
from pathlib import Path


def _terminate_pg(proc: subprocess.Popen[bytes]) -> None:
    """Terminate an entire process group cleanly, escalating SIGTERM -> SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def stream_popen(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    log_path: Path,
    stdin_text: str | None = None,
    timeout_s: float = 3600,
) -> tuple[int, list[str], bool]:
    """Run a CLI subprocess streaming stdout+stderr non-blockingly to log_path with strict timeout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + float(timeout_s)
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
    timed_out = False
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
                rem = deadline - now
                if rem <= 0:
                    timed_out = True
                    break
                if seen_result_at is not None and (now - seen_result_at) > 15.0:
                    break
                events = sel.select(timeout=min(0.25, rem))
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
                        text = chunk.decode("utf-8", errors="replace")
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
                        buf += chunk.decode("utf-8", errors="replace")
                    else:
                        break
            if buf:
                lf.write(buf)
                lines.append(buf)
            if timed_out:
                lf.write(f"\n[v3] TIMEOUT after {timeout_s}s; terminating process group gracefully\n")
            if timed_out or proc.poll() is None:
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
