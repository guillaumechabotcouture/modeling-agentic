"""Non-blocking subprocess streaming with graceful process-group termination."""
from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
from pathlib import Path


def stream_popen(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    log_path: Path,
    stdin_text: str | None = None,
    timeout_s: int = 3600,
) -> tuple[int, list[str], bool]:
    """Run a CLI subprocess streaming stdout+stderr line-by-line to log_path with graceful timeout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=cwd,
        env=env,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    if stdin_text is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_text)
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    lines: list[str] = []
    timed_out = False
    seen_result_at: float | None = None
    deadline = time.monotonic() + timeout_s
    sel = selectors.DefaultSelector()
    assert proc.stdout is not None
    sel.register(proc.stdout, selectors.EVENT_READ)
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            while True:
                now = time.monotonic()
                rem = deadline - now
                if rem <= 0:
                    timed_out = True
                    break
                if seen_result_at is not None and (now - seen_result_at) > 15.0:
                    break
                events = sel.select(timeout=min(2.0, rem))
                if events:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    lf.write(line)
                    lines.append(line)
                    if '"type":"result"' in line or '"type": "result"' in line:
                        seen_result_at = time.monotonic()
                elif proc.poll() is not None:
                    if sel.select(timeout=0.5):
                        line = proc.stdout.readline()
                        if line:
                            lf.write(line)
                            lines.append(line)
                            continue
                    break
            if timed_out or proc.poll() is None:
                if timed_out:
                    lf.write(f"\n[v3] TIMEOUT after {timeout_s}s; terminating process group gracefully\n")
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
                    except Exception:
                        pass
    finally:
        sel.close()
        try:
            proc.stdout.close()
        except Exception:
            pass

    rc = proc.returncode if proc.returncode is not None else (124 if timed_out else 0)
    return rc, lines, timed_out
