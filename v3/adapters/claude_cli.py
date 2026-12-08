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


def estimate_anthropic_cost(
    model: str,
    uncached_in: int,
    cache_create: int,
    cache_read: int,
    out_tok: int,
) -> float:
    """Fallback USD estimate when Claude CLI exits before emitting its final `result` event (e.g., timeout)."""
    m = (model or "").lower()
    if "haiku" in m:
        in_r, cr_r, rd_r, out_r = (0.8, 1.0, 0.08, 4.0)
    elif "opus" in m:
        in_r, cr_r, rd_r, out_r = (5.0, 6.25, 0.50, 25.0)
    else:
        in_r, cr_r, rd_r, out_r = (3.0, 3.75, 0.30, 15.0)
    return round(
        (uncached_in * in_r + cache_create * cr_r + cache_read * rd_r + out_tok * out_r) / 1_000_000.0,
        4,
    )


def _parse_claude_stream(lines: list[str], *, model: str = "") -> tuple[float, int, int, int, int, str, bool]:
    """Parse Claude stream-json output, falling back to per-message assistant usage if killed on timeout."""
    cost_usd = 0.0
    in_tok = cache_tok = out_tok = 0
    num_turns = 0
    final_text = ""
    saw_result = False

    # Deduplicated fallback accumulator over streamed `assistant` message objects
    msg_usage: dict[str, tuple[int, int, int, int]] = {}
    anon_seq = 0

    for line in lines:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if ev.get("type") == "result":
            saw_result = True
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
            u = msg.get("usage") if isinstance(msg.get("usage"), dict) else None
            if u:
                mid = str(msg.get("id") or "")
                if not mid:
                    anon_seq += 1
                    mid = f"anon_{anon_seq}"
                u_in = int(u.get("input_tokens") or 0)
                u_cr = int(u.get("cache_creation_input_tokens") or 0)
                u_rd = int(u.get("cache_read_input_tokens") or 0)
                u_out = int(u.get("output_tokens") or 0)
                prev = msg_usage.get(mid)
                if prev is None:
                    msg_usage[mid] = (u_in, u_cr, u_rd, u_out)
                else:
                    msg_usage[mid] = (
                        max(prev[0], u_in),
                        max(prev[1], u_cr),
                        max(prev[2], u_rd),
                        max(prev[3], u_out),
                    )

    cost_estimated = False
    if not saw_result and msg_usage:
        uncached_sum = sum(v[0] for v in msg_usage.values())
        create_sum = sum(v[1] for v in msg_usage.values())
        read_sum = sum(v[2] for v in msg_usage.values())
        out_sum = sum(v[3] for v in msg_usage.values())
        in_tok = uncached_sum + create_sum + read_sum
        cache_tok = read_sum
        out_tok = out_sum
        num_turns = len(msg_usage)
        cost_usd = estimate_anthropic_cost(model, uncached_sum, create_sum, read_sum, out_sum)
        cost_estimated = True

    return cost_usd, in_tok, cache_tok, out_tok, num_turns, final_text, cost_estimated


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
        cost_usd, in_tok, cache_tok, out_tok, num_turns, final_text, cost_estimated = _parse_claude_stream(
            lines, model=model
        )
        est_tag = " est_cost" if cost_estimated else " cost"
        print(
            f"[v3] claude done rc={rc} timed_out={timed_out} {elapsed}s turns={num_turns}{est_tag}=${cost_usd:.3f}",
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
            "cost_estimated": cost_estimated,
            "input_tokens": in_tok,
            "cached_tokens": cache_tok,
            "output_tokens": out_tok,
            "final_text": final_text,
            "n_retries": attempt,
            "retry_events": retry_events,
        }
