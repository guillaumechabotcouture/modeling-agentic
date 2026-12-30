"""LLM Progress Watchdog for bounded Claude Code runs (nudges, +20m grace, guaranteed cleanup)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

OPENAI_URL = "https://api.openai.com/v1/chat/completions"


@dataclass
class WatchdogResult:
    rc: int
    session_id: str | None
    elapsed_s: float
    cost_usd: float | None
    timed_out: bool
    hard_stopped: bool
    graces_used: int
    llm_calls_used: int
    last_state: str
    nudge_message: str


def inspect_stream_tail(stream_path: Path, max_events: int = 40) -> dict[str, Any]:
    """Stream-parse bounded tail of stream-json without loading full file into RAM."""
    out: dict[str, Any] = {
        "session_id": None, "total_cost_usd": None, "num_turns": 0,
        "recent_texts": [], "recent_tools": [], "repeated_errors": 0,
    }
    if not stream_path.is_file():
        return out
    tail: deque[dict[str, Any]] = deque(maxlen=max_events)
    with stream_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_ln in fh:
            s = raw_ln.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            tail.append(obj)
            if obj.get("session_id"):
                out["session_id"] = str(obj["session_id"])
            if obj.get("type") == "result":
                out["total_cost_usd"] = obj.get("total_cost_usd")
                try:
                    out["num_turns"] = int(obj.get("num_turns") or out["num_turns"])
                except (TypeError, ValueError):
                    pass
    err_counts: dict[str, int] = {}
    for obj in tail:
        t, msg = obj.get("type"), obj.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for blk in content:
            if not isinstance(blk, dict):
                continue
            if t == "assistant" and blk.get("type") == "text" and blk.get("text"):
                out["recent_texts"].append(str(blk["text"])[-220:].replace("\n", " "))
            elif t == "assistant" and blk.get("type") == "tool_use":
                out["recent_tools"].append(f"{blk.get('name')}:{str(blk.get('input'))[:100]}")
            elif t == "user" and blk.get("is_error"):
                sig = str(blk.get("content") or "")[:120]
                err_counts[sig] = err_counts.get(sig, 0) + 1
    out["recent_texts"], out["recent_tools"] = out["recent_texts"][-6:], out["recent_tools"][-8:]
    out["repeated_errors"] = max(err_counts.values(), default=0)
    return out


def _deterministic_classify(summary: dict[str, Any], recent_disk_activity: bool) -> dict[str, str]:
    texts = " ".join(summary.get("recent_texts") or []).lower()
    if int(summary.get("repeated_errors") or 0) >= 3 and not recent_disk_activity:
        return {"state": "LOOPING", "action": "NUDGE", "nudge": "Repeated error detected; simplify and finalize valid outputs."}
    if any(k in texts for k in ("found the real bug", "fixing", "root cause", "patch", "rerun", "calibrat")):
        return {"state": "FIXING", "action": "EXTEND_GRACE", "nudge": ""}
    if recent_disk_activity:
        return {"state": "COMPUTING", "action": "EXTEND_GRACE", "nudge": ""}
    return {"state": "POLISHING", "action": "NUDGE", "nudge": "Soft budget reached; write complete non-quick deliverables now."}


def classify_progress(
    summary: dict[str, Any], *, recent_disk_activity: bool, api_key: str | None = None, model: str = "gpt-5.4-mini",
) -> dict[str, str]:
    """Cheap token-capped LLM progress triage (<$0.01/call) with deterministic fallback."""
    key = os.environ.get("OPENAI_API_KEY", "").strip() if api_key is None else api_key.strip()
    if not key:
        return _deterministic_classify(summary, recent_disk_activity)
    prompt = (
        "Classify this modeling agent's live status into JSON "
        '{"state":"COMPUTING|FIXING|POLISHING|LOOPING","action":"EXTEND_GRACE|NUDGE","nudge":"<=20 words"}.\n'
        "Use EXTEND_GRACE if actively fixing a real bug or running a genuine computation; "
        "use NUDGE if polishing or repeating the same error.\n"
        f"recent_disk_activity={recent_disk_activity} repeated_errors={summary.get('repeated_errors')}\n"
        f"recent_tools={summary.get('recent_tools')}\nrecent_texts={summary.get('recent_texts')}\n"
    )
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 120, "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        OPENAI_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            doc = json.loads(json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"])
        st = str(doc.get("state") or "FIXING").upper()
        act = str(doc.get("action") or ("EXTEND_GRACE" if st in ("FIXING", "COMPUTING") else "NUDGE")).upper()
        st = st if st in ("COMPUTING", "FIXING", "POLISHING", "LOOPING") else "FIXING"
        act = act if act in ("EXTEND_GRACE", "NUDGE") else "EXTEND_GRACE"
        return {"state": st, "action": act, "nudge": str(doc.get("nudge") or "")[:200]}
    except Exception:
        return _deterministic_classify(summary, recent_disk_activity)


def _latest_mtime(root: Path) -> float:
    if not root.is_dir():
        return 0.0
    mtimes = []
    for p in root.rglob("*"):
        if p.is_file():
            try:
                mtimes.append(p.stat().st_mtime)
            except OSError:
                pass
    return max(mtimes, default=0.0)


def _cleanup_pg(pgid: int, proc: subprocess.Popen[Any]) -> None:
    """Terminate and force-kill the entire process group so no orphan descendants survive."""
    for sig, wait_s in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            continue


def run_monitored_claude(
    cmd: list[str], cwd: Path, env: dict[str, str], stream_path: Path, *,
    soft_deadline_s: float = 2700.0, hard_deadline_s: float = 5400.0,
    grace_s: float = 1200.0, max_graces: int = 2, poll_s: float = 15.0,
    classifier_fn: Callable[[dict[str, Any], bool], dict[str, str]] | None = None,
) -> WatchdogResult:
    """Run a Claude CLI turn with live watchdog grace extensions and guaranteed PG cleanup."""
    stream_path.parent.mkdir(parents=True, exist_ok=True)
    t0, deadline = time.monotonic(), min(float(soft_deadline_s), float(hard_deadline_s))
    graces_used = llm_calls = 0
    last_state, nudge_msg, timed_out, hard_stopped = "RUNNING", "", False, False
    last_disk_mt, last_activity_t = _latest_mtime(cwd), t0
    classify = classifier_fn or (lambda s, act: classify_progress(s, recent_disk_activity=act))
    rc: int | None = 1

    with stream_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
            stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        )
        pgid = proc.pid
        try:
            while (rc := proc.poll()) is None:
                now = time.monotonic()
                if (mt := _latest_mtime(cwd)) > last_disk_mt:
                    last_disk_mt, last_activity_t = mt, now
                elapsed = now - t0
                if elapsed >= hard_deadline_s:
                    timed_out, hard_stopped, last_state, rc = True, True, "HARD_CAP", 124
                    break
                if elapsed >= deadline:
                    verdict = classify(inspect_stream_tail(stream_path), (now - last_activity_t) <= max(300.0, poll_s * 4.0))
                    llm_calls += 1
                    last_state = verdict["state"]
                    if verdict["action"] == "EXTEND_GRACE" and graces_used < max_graces and deadline < hard_deadline_s:
                        graces_used += 1
                        deadline = min(hard_deadline_s, elapsed + grace_s)
                    else:
                        timed_out, rc = True, 124
                        nudge_msg = verdict.get("nudge") or "Soft budget reached; finalize complete outputs now."
                        break
                time.sleep(min(poll_s, max(0.05, deadline - (time.monotonic() - t0))))
        finally:
            _cleanup_pg(pgid, proc)

    tail = inspect_stream_tail(stream_path)
    return WatchdogResult(
        rc=int(rc if rc is not None else 1), session_id=tail.get("session_id"),
        elapsed_s=round(time.monotonic() - t0, 2), cost_usd=tail.get("total_cost_usd"),
        timed_out=timed_out, hard_stopped=hard_stopped, graces_used=graces_used,
        llm_calls_used=llm_calls, last_state=last_state, nudge_message=nudge_msg,
    )
