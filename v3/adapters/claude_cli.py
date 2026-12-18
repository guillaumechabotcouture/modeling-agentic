"""Claude Code CLI adapter with persistent --continue session and exponential-backoff retry."""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from v3.adapters._proc import accepts_kwarg, build_cli_path, detect_timeout_reason, redact_secrets, stream_popen


def _redact_secrets(text: str, env: dict[str, str] | None = None) -> str:
    return redact_secrets(text, env=env if env is not None else os.environ)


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


def _parse_claude_stream(lines: list[str], *, model: str = "") -> tuple[float, int, int, int, int, str, bool, str | None]:
    """Parse Claude stream-json output, falling back to per-message assistant usage if killed on timeout."""
    cost_usd = 0.0
    in_tok = cache_tok = out_tok = 0
    num_turns = 0
    final_text = ""
    saw_result = False
    claude_session_id: str | None = None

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
        if isinstance(ev.get("session_id"), str) and ev["session_id"].strip():
            claude_session_id = ev["session_id"].strip()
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

    return cost_usd, in_tok, cache_tok, out_tok, num_turns, final_text, cost_estimated, claude_session_id


_VALID_CLAUDE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})


def run_claude(
    prompt: str,
    *,
    model: str,
    cwd: str | Path,
    cfg_dir: str | Path,
    log_path: Path,
    resume: bool = False,
    read_only: bool = False,
    max_budget_usd: float | None = None,
    timeout_s: int | None = None,
    idle_timeout_s: int | None = None,
    effort: str | None = None,
    disallowed_tools: Sequence[str] | None = None,
    max_transient_retries: int = 3,
    backoff_schedule_s: tuple[float, ...] = (5.0, 15.0, 30.0),
    extra_env: dict[str, str] | None = None,
    popen_fn: Callable[..., tuple[int, list[str], bool]] = stream_popen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run Claude Code CLI with automatic exponential-backoff retry on transient zero-turn exits."""
    eff_clean: str | None = None
    if effort is not None:
        eff_clean = str(effort).strip().lower()
        if eff_clean not in _VALID_CLAUDE_EFFORTS:
            raise ValueError(f"effort must be None or one of {sorted(_VALID_CLAUDE_EFFORTS)}, got {effort!r}")
    if max_budget_usd is not None:
        if isinstance(max_budget_usd, bool) or not (math.isfinite(float(max_budget_usd)) and float(max_budget_usd) > 0.0):
            raise ValueError(f"max_budget_usd must be None or a finite positive number, got {max_budget_usd!r}")
        max_budget_usd = float(max_budget_usd)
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
        "BASH_DEFAULT_TIMEOUT_MS": "600000",
        "BASH_MAX_TIMEOUT_MS": "1800000",
        "PATH": build_cli_path(env.get("PATH"), include_local_bin=True),
    })
    cmd = [
        "claude",
        "--verbose",
        "--output-format=stream-json",
    ]
    if eff_clean is not None:
        cmd.append(f"--effort={eff_clean}")
    if max_budget_usd is not None:
        cmd.append(f"--max-budget-usd={max_budget_usd:.2f}")
    if read_only:
        dis_list = ["Write", "Edit", "Bash", "WebFetch", "WebSearch"]
        if disallowed_tools:
            for t in disallowed_tools:
                if t and t not in dis_list:
                    dis_list.append(str(t))
        cmd += [
            "--permission-mode=bypassPermissions",
            "--allowedTools=Read,Glob,Grep",
            f"--disallowedTools={','.join(dis_list)}",
        ]
    else:
        cmd += ["--permission-mode=bypassPermissions"]
        if disallowed_tools:
            dis_clean = [str(t).strip() for t in disallowed_tools if str(t).strip()]
            if dis_clean:
                cmd.append(f"--disallowedTools={','.join(dis_clean)}")
    if resume:
        cmd.append("--continue")
    cmd.append("--print")

    retry_events: list[dict[str, Any]] = []
    attempt = 0
    stage_deadline = (time.monotonic() + float(timeout_s)) if (timeout_s is not None and float(timeout_s) > 0) else None
    popen_takes_idle = accepts_kwarg(popen_fn, "idle_timeout_s")
    while True:
        if stage_deadline is not None:
            rem_budget_s = stage_deadline - time.monotonic()
            if attempt > 0 and rem_budget_s < 15.0:
                break
            attempt_tmo: int | None = max(1, int(round(rem_budget_s)))
        else:
            attempt_tmo = None
        lp = log_path if attempt == 0 else log_path.with_name(f"{log_path.stem}_retry{attempt}{log_path.suffix}")
        t0 = time.monotonic()
        idle_str = f", idle={idle_timeout_s}s" if idle_timeout_s else ""
        eff_str = f", effort={eff_clean}" if eff_clean else ""
        tmo_str = f"tmo={attempt_tmo}s" if attempt_tmo is not None else "tmo=none"
        cap_str = f"cap=${max_budget_usd:.2f}" if max_budget_usd is not None else "cap=uncapped"
        print(
            f"[v3] running claude ({model}, resume={resume}, ro={read_only}{eff_str}, "
            f"{cap_str}, {tmo_str}{idle_str}, attempt={attempt + 1})...",
            flush=True,
        )
        pkw: dict[str, Any] = {
            "cwd": str(cwd),
            "env": env,
            "log_path": lp,
            "stdin_text": prompt,
            "timeout_s": attempt_tmo,
        }
        if popen_takes_idle and idle_timeout_s is not None:
            pkw["idle_timeout_s"] = idle_timeout_s
        rc, lines, timed_out = popen_fn(cmd, **pkw)
        elapsed = round(time.monotonic() - t0, 1)
        cost_usd, in_tok, cache_tok, out_tok, num_turns, final_text, cost_estimated, claude_session_id = _parse_claude_stream(
            lines, model=model
        )
        tmo_reason = detect_timeout_reason(lines, timed_out)
        est_tag = " est_cost" if cost_estimated else " cost"
        tmo_tag = f" ({tmo_reason})" if tmo_reason else ""
        print(
            f"[v3] claude done rc={rc} timed_out={timed_out}{tmo_tag} {elapsed}s turns={num_turns}{est_tag}=${cost_usd:.3f}",
            flush=True,
        )

        # P2 Fix #6 + P1-7 Fix: Exponential-backoff retry on transient zero-turn non-timeout CLI drops,
        # strictly bounded by the single monotonic stage deadline across attempts + backoff.
        if rc not in (0, 2) and not timed_out and num_turns == 0 and attempt < max_transient_retries:
            delay = backoff_schedule_s[min(attempt, len(backoff_schedule_s) - 1)]
            can_retry = True if stage_deadline is None else (stage_deadline - (time.monotonic() + float(delay))) >= 15.0
            if can_retry:
                tail = _redact_secrets("".join(lines[-8:])[-400:].strip())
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
            "claude_session_id": claude_session_id,
            "rc": rc,
            "timed_out": timed_out,
            "timeout_reason": tmo_reason,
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

    # Defensive fallback if loop exited due to exhausted deadline before retry
    return {
        "provider": "anthropic",
        "model": model,
        "rc": 124,
        "timed_out": True,
        "timeout_reason": "hard_timeout",
        "seconds": round(float(timeout_s), 1),
        "turns": 0,
        "cost_usd": 0.0,
        "cost_estimated": False,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "final_text": "",
        "n_retries": attempt,
        "retry_events": retry_events,
    }
