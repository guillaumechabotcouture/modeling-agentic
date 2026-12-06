"""Claude Code CLI adapter with persistent --continue session and exponential-backoff retry."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from v3.adapters._proc import stream_popen

_SECRET_RE = re.compile(r"\b(?:sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{16,})\b")


def _redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED_KEY]", text or "")


def _parse_claude_stream(lines: list[str]) -> tuple[float, int, int, int, int, str]:
    cost_usd = 0.0
    in_tok = cache_tok = out_tok = 0
    num_turns = 0
    final_text = ""
    for line in lines:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if ev.get("type") == "result":
            if isinstance(ev.get("total_cost_usd"), (int, float)):
                cost_usd = float(ev["total_cost_usd"])
            if isinstance(ev.get("result"), str):
                final_text = ev["result"]
            if isinstance(ev.get("num_turns"), int):
                num_turns = ev["num_turns"]
            u = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
            in_tok = (
                int(u.get("input_tokens") or 0)
                + int(u.get("cache_creation_input_tokens") or 0)
                + int(u.get("cache_read_input_tokens") or 0)
            )
            cache_tok = int(u.get("cache_read_input_tokens") or 0)
            out_tok = int(u.get("output_tokens") or 0)
        elif ev.get("type") == "assistant":
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            parts = msg.get("content") if isinstance(msg.get("content"), list) else []
            txts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
            if txts:
                final_text = "\n".join(txts)
    return cost_usd, in_tok, cache_tok, out_tok, num_turns, final_text


def run_claude(
    prompt: str,
    *,
    model: str,
    cwd: str | Path,
    cfg_dir: str | Path,
    log_path: Path,
    resume: bool = False,
    read_only: bool = False,
    max_budget_usd: float = 12.0,
    timeout_s: int = 3600,
    max_transient_retries: int = 3,
    backoff_schedule_s: tuple[float, ...] = (5.0, 15.0, 30.0),
    extra_env: dict[str, str] | None = None,
    popen_fn: Callable[..., tuple[int, list[str], bool]] = stream_popen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run Claude Code CLI with automatic exponential-backoff retry on transient zero-turn exits."""
    os.makedirs(str(cfg_dir), mode=0o700, exist_ok=True)
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    env.update({
        "IS_SANDBOX": "1",
        "ANTHROPIC_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CONFIG_DIR": str(cfg_dir),
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "BASH_DEFAULT_TIMEOUT_MS": "240000",
        "BASH_MAX_TIMEOUT_MS": "600000",
        "PATH": f"{os.path.expanduser('~')}/.local/bin:/usr/local/bin:{env.get('PATH', '/usr/bin:/bin')}",
    })
    cmd = [
        "claude",
        "--verbose",
        "--output-format=stream-json",
        f"--max-budget-usd={max_budget_usd:.2f}",
    ]
    if read_only:
        cmd += [
            "--permission-mode=bypassPermissions",
            "--allowedTools=Read,Glob,Grep",
            "--disallowedTools=Write,Edit,Bash,WebFetch,WebSearch",
        ]
    else:
        cmd += ["--permission-mode=bypassPermissions"]
    if resume:
        cmd.append("--continue")
    cmd.append("--print")

    retry_events: list[dict[str, Any]] = []
    attempt = 0
    while True:
        lp = log_path if attempt == 0 else log_path.with_name(f"{log_path.stem}_retry{attempt}{log_path.suffix}")
        t0 = time.monotonic()
        print(
            f"[v3] running claude ({model}, resume={resume}, ro={read_only}, "
            f"cap=${max_budget_usd:.2f}, tmo={timeout_s}s, attempt={attempt + 1})...",
            flush=True,
        )
        rc, lines, timed_out = popen_fn(
            cmd, cwd=str(cwd), env=env, log_path=lp, stdin_text=prompt, timeout_s=timeout_s
        )
        elapsed = round(time.monotonic() - t0, 1)
        cost_usd, in_tok, cache_tok, out_tok, num_turns, final_text = _parse_claude_stream(lines)
        print(
            f"[v3] claude done rc={rc} timed_out={timed_out} {elapsed}s turns={num_turns} cost=${cost_usd:.3f}",
            flush=True,
        )

        # P2 Fix #6: Exponential-backoff retry on transient zero-turn non-timeout CLI drops
        # Skip permanent CLI usage errors (rc == 2) and redact any secrets in logged error tails.
        if rc not in (0, 2) and not timed_out and num_turns == 0 and attempt < max_transient_retries:
            tail = _redact_secrets("".join(lines[-8:])[-400:].strip())
            delay = backoff_schedule_s[min(attempt, len(backoff_schedule_s) - 1)]
            retry_events.append({
                "attempt": attempt + 1,
                "rc": rc,
                "seconds": elapsed,
                "cost_usd": cost_usd,
                "tail": tail,
                "backoff_s": delay,
            })
            print(
                f"[v3] transient zero-turn exit (rc={rc}, {elapsed}s); retrying in {delay:.0f}s "
                f"({attempt + 1}/{max_transient_retries})...",
                flush=True,
            )
            sleep_fn(delay)
            attempt += 1
            continue

        return {
            "provider": "anthropic",
            "model": model,
            "rc": rc,
            "timed_out": timed_out,
            "seconds": elapsed,
            "turns": num_turns,
            "cost_usd": cost_usd,
            "input_tokens": in_tok,
            "cached_tokens": cache_tok,
            "output_tokens": out_tok,
            "final_text": final_text,
            "n_retries": attempt,
            "retry_events": retry_events,
        }
