"""Stdlib-only OpenAI HTTP API adapter (Chat Completions & Responses) with single `run_bash` tool."""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from v3.adapters._proc import _terminate_pg, build_cli_path, redact_secrets
from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, _snapshot_dir_hashes, estimate_openai_cost
from v3.lib.sprint_evaluator import build_openai_request_body

__all__ = ["DEFAULT_OPENAI_API_MODEL", "DEFAULT_OPENAI_BASE_URL", "run_openai_api"]

DEFAULT_OPENAI_API_MODEL = DEFAULT_CODEX_FALLBACK_MODEL
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

_DEFAULT_CMD_TIMEOUT_S = 120
_MAX_CMD_TIMEOUT_S = 600
_DEFAULT_HTTP_TIMEOUT_S = 180.0
_MAX_TOOL_OUTPUT_CHARS = 16_000
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_DEFAULT_BACKOFF_S: tuple[float, ...] = (2.0, 6.0, 15.0)
_MODEL_ACCESS_MARKERS: tuple[str, ...] = (
    "model_not_found",
    "do not have access",
    "unsupported_model",
    "model is not available",
    "invalid model",
    "unknown model",
    "access denied to model",
)
_RESPONSES_REQUIRED_MARKERS: tuple[str, ...] = (
    "v1/responses",
    "responses api",
    "not a chat model",
    "only supported in the responses",
)
_MODEL_PROXIMITY_RE = re.compile(
    r"(?:\bmodel\b.{0,48}\b(?:does not exist|is not supported|not supported)\b"
    r"|\b(?:does not exist|is not supported|not supported)\b.{0,48}\bmodel\b)",
    re.I,
)
_TOOL_DESC = "Run a bash command in the workspace directory and return exit_code, stdout, and stderr."
_TOOL_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "description": "Shell command executed via `bash -lc` in workspace cwd."},
        "timeout_s": {"type": "integer", "description": "Per-command timeout in seconds (default 120, max 600)."},
    },
    "required": ["command"],
    "additionalProperties": False,
}
_ALLOWED_KWARGS = frozenset({
    "fallback_model", "cfg_dir", "idle_timeout_s", "max_budget_usd", "max_turns", "timeout_s",
    "reasoning_effort", "max_completion_tokens", "api_style", "max_transient_retries",
    "backoff_schedule_s", "cancel_event", "urlopen_fn", "sleep_fn",
    "enable_tools", "response_format", "system_prompt",
})


class _RunState:
    def __init__(self, model: str, t0: float, deadline: float | None, log_rel: str | None, pre_snap: dict[str, str]) -> None:
        self.model, self.t0, self.deadline, self.log_rel, self.pre_snap = model, t0, deadline, log_rel, pre_snap
        self.mutations: set[str] = set()
        self.fallback_triggered = self.timed_out = False
        self.fallback_reason = self.timeout_reason = None
        self.in_tok = self.cache_tok = self.out_tok = self.turns = 0
        self.commands_executed = self.commands_failed = self.n_retries = 0
        self.final_text, self.rc, self.stop_reason = "", 1, "unknown"


def _opt_pos_num(val: Any, name: str, *, as_int: bool = False) -> Any:
    if val is None or (as_int and str(val).strip() == ""):
        return None
    allowed = (int, str) if as_int else (int, float)
    if isinstance(val, bool) or not isinstance(val, allowed):
        raise ValueError(f"{name} must be a positive number, got {val!r}")
    num = int(val) if as_int else float(val)
    if not (math.isfinite(num) and num > 0):
        raise ValueError(f"{name} must be positive, got {val!r}")
    return num


def _build_env(extra_env: Mapping[str, str] | None) -> dict[str, str]:
    defaults = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "2")
    env: dict[str, str] = {**defaults, **os.environ, **dict(extra_env or {})}
    env["PATH"] = build_cli_path(env.get("PATH"), include_local_bin=True)
    if env.get("_V5_BRANCH_TOKEN") and not env.get("_V3_RUN_PROC_TOKEN"):
        env["_V3_RUN_PROC_TOKEN"] = env["_V5_BRANCH_TOKEN"]
    return env


def _parse_extra_tuning(env: Mapping[str, str], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    retries = kwargs.get("max_transient_retries", 3)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(f"max_transient_retries must be a non-negative int, got {retries!r}")
    sched = tuple(float(x) for x in kwargs.get("backoff_schedule_s", _DEFAULT_BACKOFF_S)) or _DEFAULT_BACKOFF_S
    effort = str(kwargs.get("reasoning_effort") or env.get("OPENAI_REASONING_EFFORT") or "").strip().lower() or None
    max_ct = _opt_pos_num(
        kwargs.get("max_completion_tokens") or env.get("OPENAI_MAX_COMPLETION_TOKENS"),
        "max_completion_tokens",
        as_int=True,
    )
    style = str(kwargs.get("api_style") or env.get("OPENAI_API_STYLE") or "").strip().lower()
    if style not in ("", "chat", "responses"):
        raise ValueError(f"api_style must be '', 'chat', or 'responses', got {style!r}")
    return {
        "reasoning_effort": effort, "max_completion_tokens": max_ct, "api_style": style,
        "max_transient_retries": retries, "backoff_schedule_s": sched,
        "enable_tools": bool(kwargs.get("enable_tools", True)),
        "response_format": kwargs.get("response_format"),
        "system_prompt": kwargs.get("system_prompt"),
    }


def _parse_run_cfg(
    model: str, cwd: str | Path, log_path: Path, read_only: bool, extra_env: Mapping[str, str] | None, kwargs: dict[str, Any]
) -> SimpleNamespace:
    unknown = sorted(set(kwargs) - _ALLOWED_KWARGS)
    if unknown:
        raise TypeError(f"run_openai_api() got unexpected keyword argument(s): {', '.join(unknown)}")
    env = _build_env(extra_env)
    max_turns = _opt_pos_num(kwargs.get("max_turns", 80), "max_turns", as_int=True)
    if max_turns is None:
        raise ValueError("max_turns must be a positive integer")
    cfg_raw = kwargs.get("cfg_dir")
    base_url = str(env.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/") or DEFAULT_OPENAI_BASE_URL
    return SimpleNamespace(
        req_model=str(model),
        fallback_model=str(kwargs.get("fallback_model") or "").strip() or None,
        cwd=Path(cwd),
        cfg_dir=Path(cfg_raw) if cfg_raw is not None else None,
        log_path=Path(log_path),
        read_only=bool(read_only),
        idle_timeout_s=_opt_pos_num(kwargs.get("idle_timeout_s"), "idle_timeout_s"),
        max_budget_usd=_opt_pos_num(kwargs.get("max_budget_usd"), "max_budget_usd"),
        max_turns=max_turns,
        timeout_s=_opt_pos_num(kwargs.get("timeout_s"), "timeout_s"),
        env=env,
        base_url=base_url,
        api_key=str(env.get("OPENAI_API_KEY") or "").strip(),
        cancel_event=kwargs.get("cancel_event"),
        urlopen_fn=kwargs.get("urlopen_fn") or urllib.request.urlopen,
        sleep_fn=kwargs.get("sleep_fn") or time.sleep,
        **_parse_extra_tuning(env, kwargs),
    )


def _is_cancelled(cfg: SimpleNamespace) -> bool:
    return bool(cfg.cancel_event is not None and cfg.cancel_event.is_set())


def _sleep_cancellable(delay: float, cfg: SimpleNamespace) -> bool:
    if _is_cancelled(cfg):
        return True
    if cfg.cancel_event is not None and cfg.sleep_fn is time.sleep:
        cfg.cancel_event.wait(timeout=delay)
    else:
        cfg.sleep_fn(delay)
    return _is_cancelled(cfg)


def _select_api_style(model: str, configured: str) -> str:
    if configured in ("chat", "responses"):
        return configured
    low = model.strip().lower()
    return "responses" if ("-codex" in low or low.startswith("codex-") or low.endswith("-pro")) else "chat"


def _system_prompt(cwd: Path, read_only: bool) -> str:
    base = (
        f"You are an autonomous modeling and software engineering agent working in `{cwd}`. "
        "Use `run_bash` to inspect files, run commands, and verify results. "
        "When finished, respond directly with your final answer without calling tools."
    )
    if not read_only:
        return base
    return (
        base + " READ-ONLY AUDIT MODE: You MUST NOT create, edit, move, or delete any file "
        "inside the workspace directory. Use `run_bash` strictly for read-only inspection; "
        "any workspace file mutation invalidates this audit."
    )


def _truncate_output(text: str, limit: int = _MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [truncated {len(text) - limit} chars] ...\n{text[-(limit - half):]}"


def _communicate_cancellable(
    proc: subprocess.Popen[bytes], eff_tmo: float, cancel_ev: Any
) -> tuple[bytes, bytes, bool, bool]:
    """Wait for `proc` respecting timeout and optional `cancel_ev`; returns `(out, err, timed_out, cancelled)`."""
    cmd_end = time.monotonic() + eff_tmo
    while True:
        if cancel_ev is not None and cancel_ev.is_set():
            return b"", b"", False, True
        rem = cmd_end - time.monotonic()
        if rem <= 0.0:
            return b"", b"", True, False
        chunk = min(0.1, rem) if cancel_ev is not None else rem
        try:
            out_b, err_b = proc.communicate(timeout=chunk)
            return out_b or b"", err_b or b"", False, False
        except subprocess.TimeoutExpired:
            if cancel_ev is None:
                return b"", b"", True, False


def _run_bash_tool(command: str, timeout_s: int, cfg: SimpleNamespace, deadline: float | None) -> tuple[int, bool, str]:
    eff_tmo = float(max(1, min(int(timeout_s), _MAX_CMD_TIMEOUT_S)))
    if deadline is not None:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return 124, True, "exit_code: 124\n[timed_out: true]\n--- stderr ---\nStage deadline exceeded."
        eff_tmo = min(eff_tmo, max(0.5, rem))

    cmd_tok = f"v3api_{os.getpid()}_{time.time_ns()}_{secrets.token_hex(4)}"
    proc = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(cfg.cwd),
        env={**cfg.env, "_V3_STAGE_PROC_TOKEN": cmd_tok},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = cancelled = False
    out_b = err_b = b""
    try:
        out_b, err_b, timed_out, cancelled = _communicate_cancellable(proc, eff_tmo, cfg.cancel_event)
        if timed_out or cancelled:
            _terminate_pg(proc, grace_s=2.0, stage_token=cmd_tok)
            try:
                out_b, err_b = proc.communicate(timeout=1.0)
            except Exception:
                out_b, err_b = b"", b""
    finally:
        # Always reap the process group & stage-tagged descendants even on normal rc==0 exit.
        _terminate_pg(proc, grace_s=1.0, stage_token=cmd_tok)
        for strm in (proc.stdout, proc.stderr):
            if strm is not None:
                try:
                    strm.close()
                except Exception:
                    pass
    rc = 143 if cancelled else (124 if timed_out else (proc.returncode if proc.returncode is not None else 1))
    tag = "[cancelled: true]\n" if cancelled else ("[timed_out: true]\n" if timed_out else "")
    body = (
        f"exit_code: {rc}\n{tag}--- stdout ---\n{(out_b or b'').decode('utf-8', errors='replace')}"
        f"\n--- stderr ---\n{(err_b or b'').decode('utf-8', errors='replace')}"
    )
    return rc, timed_out, _truncate_output(body)


def _is_model_access_http_error(status: int, body: str) -> bool:
    if status not in (400, 403, 404):
        return False
    low = (body or "").lower()
    return any(m in low for m in _MODEL_ACCESS_MARKERS) or bool(_MODEL_PROXIMITY_RE.search(low)) or (status == 404 and "model" in low)


def _retry_delay(attempt: int, schedule: tuple[float, ...], headers: Any = None) -> float:
    raw = headers.get("Retry-After") if headers is not None and hasattr(headers, "get") else None
    if raw is not None:
        try:
            val = float(str(raw).strip())
            if math.isfinite(val) and val >= 0.0:
                return min(val, 30.0)
        except ValueError:
            pass
    return schedule[min(attempt, len(schedule) - 1)]


def _build_request_body(
    style: str, model: str, conv: list[dict[str, Any]], cfg: SimpleNamespace
) -> tuple[str, dict[str, Any]]:
    tool_spec = {"name": "run_bash", "description": _TOOL_DESC, "parameters": _TOOL_PARAMS}
    return build_openai_request_body(
        style, model, conv, base_url=cfg.base_url, enable_tools=cfg.enable_tools, tool_spec=tool_spec,
        response_format=cfg.response_format, reasoning_effort=cfg.reasoning_effort,
        max_completion_tokens=cfg.max_completion_tokens,
    )


def _post_once(
    req: urllib.request.Request, req_tmo: float, attempt: int, cfg: SimpleNamespace, st: _RunState
) -> tuple[dict[str, Any] | None, int | None, str, float | None]:
    try:
        with cfg.urlopen_fn(req, timeout=req_tmo) as resp:
            raw = resp.read()
        parsed = json.loads(raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw))
        if not isinstance(parsed, dict):
            return None, None, f"expected JSON object from OpenAI API, got {type(parsed).__name__}", None
        return parsed, 200, "", None
    except urllib.error.HTTPError as exc:
        try:
            raw_err = exc.read()
            err_body = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err)
        except Exception:
            err_body = str(exc)
        delay = _retry_delay(attempt, cfg.backoff_schedule_s, getattr(exc, "headers", None)) if exc.code in _TRANSIENT_HTTP_CODES else None
        return None, exc.code, err_body, delay
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        is_tmo = isinstance(exc, TimeoutError) or (isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError))
        if is_tmo:
            st.timed_out = True
            st.timeout_reason = "hard_timeout" if (st.deadline is not None and time.monotonic() >= st.deadline) else "idle_stall"
            return None, None, str(exc), None
        return None, None, str(exc), _retry_delay(attempt, cfg.backoff_schedule_s)
    except ValueError as exc:
        return None, None, f"invalid JSON response: {exc}", None


def _post_json_with_retry(
    url: str, payload: dict[str, Any], cfg: SimpleNamespace, st: _RunState
) -> tuple[dict[str, Any] | None, int | None, str]:
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "modeling-agentic-v5/1.0",
    }
    base_tmo = cfg.idle_timeout_s if cfg.idle_timeout_s is not None else _DEFAULT_HTTP_TIMEOUT_S
    for attempt in range(cfg.max_transient_retries + 1):
        if _is_cancelled(cfg):
            return None, None, "cancelled"
        if st.deadline is not None:
            rem = st.deadline - time.monotonic()
            if rem <= 0.0:
                st.timed_out, st.timeout_reason = True, "hard_timeout"
                return None, None, "stage deadline exceeded"
            req_tmo = min(base_tmo, rem)
        else:
            req_tmo = base_tmo
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        parsed, status, err_body, delay = _post_once(req, req_tmo, attempt, cfg, st)
        if parsed is not None:
            return parsed, status, ""
        if _is_cancelled(cfg):
            return None, None, "cancelled"
        if (
            delay is not None
            and attempt < cfg.max_transient_retries
            and (st.deadline is None or (st.deadline - (time.monotonic() + delay)) > 1.0)
        ):
            st.n_retries += 1
            if _sleep_cancellable(delay, cfg):
                return None, None, "cancelled"
            continue
        return None, status, err_body
    return None, None, "exhausted retries"


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(b.get("text") or "") for b in content if isinstance(b, dict) and b.get("type") in ("text", "output_text")]
        return "\n".join(p for p in parts if p)
    return ""


def _parse_usage(usage: Any) -> tuple[int, int, int]:
    if not isinstance(usage, dict):
        return 0, 0, 0
    in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    return in_tok, cached or int(usage.get("cached_input_tokens") or 0), out_tok


def _turn(text: str, calls: list[dict[str, str]], usage: tuple[int, int, int], *, msg=None, items=None, fail=None) -> SimpleNamespace:
    return SimpleNamespace(
        text=text, tool_calls=calls, in_tok=usage[0], cached_tok=usage[1], out_tok=usage[2],
        assistant_msg=msg or {}, output_items=items or [], fail_reason=fail,
    )


def _parse_chat_response(data: dict[str, Any]) -> SimpleNamespace:
    usage = _parse_usage(data.get("usage"))
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return _turn("", [], usage, fail="empty_choices")
    choice = choices[0]
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    raw_tcs = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
    calls = [
        {
            "id": str(tc.get("id") or f"call_{i}"),
            "name": str((tc.get("function") or {}).get("name") or ""),
            "arguments": str((tc.get("function") or {}).get("arguments") or "{}"),
        }
        for i, tc in enumerate(raw_tcs)
        if isinstance(tc, dict)
    ]
    fr = choice.get("finish_reason")
    if fr not in ("stop", "tool_calls", None):
        fail: str | None = f"finish_reason:{fr}"
    elif fr == "tool_calls" and not calls:
        fail = "empty_tool_calls"
    else:
        fail = None
    asst_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
    if raw_tcs:
        asst_msg["tool_calls"] = raw_tcs
    return _turn(_extract_content_text(msg.get("content")), calls, usage, msg=asst_msg, fail=fail)


def _parse_responses_api(data: dict[str, Any]) -> SimpleNamespace:
    usage = _parse_usage(data.get("usage"))
    output = data.get("output") if isinstance(data.get("output"), list) else []
    kept_items = [item for item in output if isinstance(item, dict)]
    texts: list[str] = []
    calls: list[dict[str, str]] = []
    for idx, item in enumerate(kept_items):
        itype = str(item.get("type") or "")
        if itype == "message":
            txt = _extract_content_text(item.get("content"))
            if txt:
                texts.append(txt)
        elif itype == "function_call":
            cid = str(item.get("call_id") or item.get("id") or f"call_{idx}")
            calls.append({"id": cid, "name": str(item.get("name") or ""), "arguments": str(item.get("arguments") or "{}")})
    status = data.get("status")
    fail: str | None = None
    if data.get("error"):
        fail = "response_error"
    elif status is not None and status != "completed":
        inc = data.get("incomplete_details") if isinstance(data.get("incomplete_details"), dict) else {}
        fail = f"{status}:{inc['reason']}" if inc.get("reason") else str(status)
    final_txt = "\n".join(texts) if texts else str(data.get("output_text") or "")
    return _turn(final_txt, calls, usage, items=kept_items, fail=fail)


def _write_event(lf: Any, event: dict[str, Any], env: dict[str, str]) -> None:
    lf.write(redact_secrets(json.dumps(event, ensure_ascii=False), env=env) + "\n")
    lf.flush()


def _log_rel_path(cwd: Path, log_path: Path) -> str | None:
    try:
        return str(log_path.resolve().relative_to(cwd.resolve()))
    except (OSError, ValueError):
        return None


def _diff_snapshot(pre: dict[str, str], cwd: Path, exclude: str | None = None) -> list[str]:
    post = _snapshot_dir_hashes(cwd)
    return [k for k in sorted(set(pre) | set(post)) if k != exclude and pre.get(k) != post.get(k)]


def _parse_bash_args(call: dict[str, str]) -> tuple[str | None, int, str]:
    if call["name"] != "run_bash":
        return None, _DEFAULT_CMD_TIMEOUT_S, f"Error: unknown tool {call['name']!r}; only 'run_bash' is supported."
    try:
        args = json.loads(call["arguments"] or "{}")
    except ValueError as exc:
        return None, _DEFAULT_CMD_TIMEOUT_S, f"Error: invalid JSON arguments for run_bash: {exc}"
    if not isinstance(args, dict) or not isinstance(args.get("command"), str) or not args["command"].strip():
        return None, _DEFAULT_CMD_TIMEOUT_S, "Error: run_bash requires a non-empty string 'command' argument."
    raw_tmo = args.get("timeout_s", _DEFAULT_CMD_TIMEOUT_S)
    try:
        tmo = int(raw_tmo) if not isinstance(raw_tmo, bool) else _DEFAULT_CMD_TIMEOUT_S
    except (TypeError, ValueError):
        tmo = _DEFAULT_CMD_TIMEOUT_S
    return args["command"], max(1, min(tmo, _MAX_CMD_TIMEOUT_S)), ""


def _execute_tool_calls(
    calls: list[dict[str, str]],
    style: str,
    conv: list[dict[str, Any]],
    cfg: SimpleNamespace,
    st: _RunState,
    lf: Any,
) -> None:
    for call in calls:
        if _is_cancelled(cfg):
            return
        cmd, cmd_tmo_s, err_msg = _parse_bash_args(call)
        if cmd is None:
            tool_out = err_msg
        else:
            _write_event(lf, {"type": "item.started", "item": {"type": "command_execution", "command": cmd}}, cfg.env)
            rc, cmd_tmo, tool_out = _run_bash_tool(cmd, cmd_tmo_s, cfg, st.deadline)
            st.commands_executed += 1
            if rc != 0:
                st.commands_failed += 1
            _write_event(
                lf,
                {"type": "item.completed", "item": {"type": "command_execution", "command": cmd, "exit_code": rc}},
                cfg.env,
            )
            if cfg.read_only:
                mutated = _diff_snapshot(st.pre_snap, cfg.cwd, st.log_rel)
                if mutated:
                    st.mutations.update(mutated)
                    tool_out += f"\n[READ-ONLY WARNING: workspace mutated: {mutated[:5]}]"
            if cmd_tmo and st.deadline is not None and time.monotonic() >= st.deadline:
                st.timed_out, st.timeout_reason = True, "hard_timeout"
        conv.append(
            {"type": "function_call_output", "call_id": call["id"], "output": tool_out}
            if style == "responses"
            else {"role": "tool", "tool_call_id": call["id"], "content": tool_out}
        )
        if _is_cancelled(cfg) or st.timed_out:
            return


def _try_fallback_or_style_switch(
    status: int | None, err_body: str, style: str, cfg: SimpleNamespace, st: _RunState, lf: Any
) -> tuple[bool, str]:
    if st.turns != 0 or st.out_tok != 0 or st.commands_executed != 0 or status is None:
        return False, style
    # Switch chat -> responses on the SAME requested model before falling back to another model.
    low_err = (err_body or "").lower()
    if cfg.api_style == "" and style == "chat" and status in (400, 404) and any(m in low_err for m in _RESPONSES_REQUIRED_MARKERS):
        _write_event(lf, {"type": "api_style.fallback", "from": "chat", "to": "responses", "status": status}, cfg.env)
        return True, "responses"
    if cfg.fallback_model and cfg.fallback_model != st.model and _is_model_access_http_error(status, err_body):
        prev = st.model
        st.model, st.fallback_triggered, st.fallback_reason = cfg.fallback_model, True, "model_access_error"
        _write_event(lf, {"type": "model.fallback", "from_model": prev, "to_model": st.model, "status": status}, cfg.env)
        return True, _select_api_style(st.model, cfg.api_style)
    return False, style


def _record_turn_usage(parsed: SimpleNamespace, cfg: SimpleNamespace, st: _RunState, lf: Any) -> float:
    st.turns += 1
    st.in_tok += parsed.in_tok
    st.cache_tok += parsed.cached_tok
    st.out_tok += parsed.out_tok
    cost_usd = estimate_openai_cost(st.model, st.in_tok, st.cache_tok, st.out_tok)
    _write_event(
        lf,
        {
            "type": "turn.completed",
            "turn": st.turns,
            "model": st.model,
            "cost_usd": cost_usd,
            "usage": {"input_tokens": parsed.in_tok, "cached_input_tokens": parsed.cached_tok, "output_tokens": parsed.out_tok},
        },
        cfg.env,
    )
    if parsed.text and not parsed.fail_reason:
        _write_event(lf, {"type": "item.completed", "item": {"type": "agent_message", "text": parsed.text}}, cfg.env)
    return cost_usd


def _process_parsed_turn(
    parsed: SimpleNamespace,
    style: str,
    conv: list[dict[str, Any]],
    cfg: SimpleNamespace,
    st: _RunState,
    lf: Any,
) -> bool:
    cost_usd = _record_turn_usage(parsed, cfg, st, lf)
    if parsed.fail_reason:
        st.rc, st.stop_reason, st.final_text = 1, parsed.fail_reason, ""
        _write_event(lf, {"type": "error", "subtype": parsed.fail_reason}, cfg.env)
        return True
    over_cap = cfg.max_budget_usd is not None and (
        cost_usd > cfg.max_budget_usd or (bool(parsed.tool_calls) and cost_usd >= cfg.max_budget_usd)
    )
    if over_cap:
        st.rc, st.stop_reason, st.final_text = 1, "max_budget_exceeded", ""
        _write_event(
            lf,
            {"type": "error", "subtype": "max_budget_exceeded", "cost_usd": cost_usd, "max_budget_usd": cfg.max_budget_usd},
            cfg.env,
        )
        return True
    if parsed.tool_calls and not cfg.enable_tools:
        st.rc, st.stop_reason, st.final_text = 1, "tools_disabled_violation", ""
        _write_event(lf, {"type": "error", "subtype": "tools_disabled_violation"}, cfg.env)
        return True
    if not parsed.tool_calls:
        st.final_text, st.rc, st.stop_reason = parsed.text, 0, "completed"
        return True
    st.final_text = ""
    if _is_cancelled(cfg):
        st.rc, st.stop_reason = 143, "cancelled"
        return True
    conv.extend(parsed.output_items) if style == "responses" else conv.append(parsed.assistant_msg)
    _execute_tool_calls(parsed.tool_calls, style, conv, cfg, st, lf)
    if _is_cancelled(cfg):
        st.rc, st.stop_reason = 143, "cancelled"
        return True
    if st.timed_out:
        st.rc, st.stop_reason = 124, st.timeout_reason or "hard_timeout"
        return True
    return False


def _pre_turn_stop(cfg: SimpleNamespace, st: _RunState) -> bool:
    if _is_cancelled(cfg):
        st.rc, st.stop_reason, st.final_text = 143, "cancelled", ""
        return True
    if st.deadline is not None and time.monotonic() >= st.deadline:
        st.timed_out, st.timeout_reason, st.rc, st.stop_reason, st.final_text = True, "hard_timeout", 124, "hard_timeout", ""
        return True
    return False


def _run_agent_loop(prompt: str, cfg: SimpleNamespace, st: _RunState, lf: Any) -> None:
    style = _select_api_style(st.model, cfg.api_style)
    sys_msg = str(cfg.system_prompt) if cfg.system_prompt else _system_prompt(cfg.cwd, cfg.read_only)
    conv: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    while st.turns < cfg.max_turns:
        if _pre_turn_stop(cfg, st):
            return
        url, payload = _build_request_body(style, st.model, conv, cfg)
        data, status, err_body = _post_json_with_retry(url, payload, cfg, st)
        if data is None:
            if _is_cancelled(cfg):
                st.rc, st.stop_reason, st.final_text = 143, "cancelled", ""
                return
            switched, new_style = _try_fallback_or_style_switch(status, err_body, style, cfg, st, lf)
            if switched:
                style = new_style
                continue
            st.rc = 124 if st.timed_out else 1
            st.stop_reason, st.final_text = st.timeout_reason or "api_error", ""
            _write_event(lf, {"type": "error", "status": status, "message": err_body[:1000]}, cfg.env)
            return
        parsed = _parse_responses_api(data) if style == "responses" else _parse_chat_response(data)
        if _process_parsed_turn(parsed, style, conv, cfg, st, lf):
            return
    st.rc, st.stop_reason, st.final_text = 1, "max_turns_exceeded", ""
    _write_event(lf, {"type": "error", "subtype": "max_turns_exceeded", "max_turns": cfg.max_turns}, cfg.env)


def _finalize_run(lf: Any, cfg: SimpleNamespace, st: _RunState) -> dict[str, Any]:
    elapsed = round(time.monotonic() - st.t0, 1)
    cost_usd = estimate_openai_cost(st.model, st.in_tok, st.cache_tok, st.out_tok)
    shared = {
        "model": st.model, "cost_usd": cost_usd, "input_tokens": st.in_tok,
        "cached_tokens": st.cache_tok, "output_tokens": st.out_tok,
        "turns": st.turns, "commands_executed": st.commands_executed,
    }
    usage = {
        "input_tokens": st.in_tok, "cached_tokens": st.cache_tok,
        "cached_input_tokens": st.cache_tok, "output_tokens": st.out_tok,
    }
    _write_event(
        lf,
        {
            "type": "result", "subtype": "success" if st.rc == 0 else f"error_{st.stop_reason}",
            "is_error": st.rc != 0, "total_cost_usd": cost_usd, "num_turns": st.turns,
            "duration_ms": int(round(elapsed * 1000.0)), "result": st.final_text, "usage": usage, **shared,
        },
        cfg.env,
    )
    print(
        f"[v3] openai_api done model={st.model} rc={st.rc} timed_out={st.timed_out} {elapsed}s "
        f"turns={st.turns} cmds={st.commands_executed} in={st.in_tok} cache={st.cache_tok} "
        f"out={st.out_tok} est_cost=${cost_usd:.3f}",
        flush=True,
    )
    return {
        "provider": "openai", "requested_model": cfg.req_model,
        "fallback_triggered": st.fallback_triggered, "fallback_reason": st.fallback_reason,
        "rc": st.rc, "timed_out": st.timed_out, "timeout_reason": st.timeout_reason,
        "cancelled": st.stop_reason == "cancelled", "seconds": elapsed, "cost_estimated": True,
        "commands_failed": st.commands_failed, "read_only_mutations": sorted(st.mutations),
        "final_text": st.final_text, "n_retries": st.n_retries, "stop_reason": st.stop_reason, **shared,
    }


def run_openai_api(
    prompt: str,
    *,
    model: str = DEFAULT_OPENAI_API_MODEL,
    cwd: str | Path = ".",
    log_path: Path,
    read_only: bool = False,
    extra_env: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run an agentic OpenAI HTTP API loop (Chat Completions / Responses) with a single `run_bash` tool.

    Supported optional keyword arguments:
      fallback_model, cfg_dir, idle_timeout_s, max_budget_usd, max_turns (default 80), timeout_s,
      reasoning_effort, max_completion_tokens, api_style ('chat'|'responses'), cancel_event,
      max_transient_retries, backoff_schedule_s, urlopen_fn, sleep_fn.
    """
    cfg = _parse_run_cfg(model, cwd, log_path, read_only, extra_env, kwargs)
    cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg.cfg_dir is not None:
        os.makedirs(str(cfg.cfg_dir), mode=0o700, exist_ok=True)
    t0 = time.monotonic()
    deadline = (t0 + cfg.timeout_s) if cfg.timeout_s is not None else None
    log_rel = _log_rel_path(cfg.cwd, cfg.log_path) if cfg.read_only else None
    pre_snap = _snapshot_dir_hashes(cfg.cwd) if cfg.read_only else {}
    st = _RunState(model=cfg.req_model, t0=t0, deadline=deadline, log_rel=log_rel, pre_snap=pre_snap)
    with cfg.log_path.open("w", encoding="utf-8") as lf:
        if not cfg.api_key:
            st.rc, st.stop_reason = 1, "missing_api_key"
            _write_event(lf, {"type": "error", "message": "OPENAI_API_KEY is not set"}, cfg.env)
        else:
            _run_agent_loop(prompt, cfg, st, lf)
        if cfg.read_only:
            st.mutations.update(_diff_snapshot(st.pre_snap, cfg.cwd, st.log_rel))
        return _finalize_run(lf, cfg, st)
