"""Stdlib-only OpenAI HTTP API adapter (Chat Completions & Responses) with single `run_bash` tool."""
from __future__ import annotations

import http.client, json, math, os, re, secrets, subprocess, time, urllib.error, urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from v3.adapters._proc import _terminate_pg, build_cli_path, redact_secrets
from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, _snapshot_dir_hashes, estimate_openai_cost
from v3.lib.sprint_evaluator import build_openai_request_body
from v3.lib.v5_audit_helpers import openai_parse_usage, openai_retry_delay, validate_openai_model_name

__all__ = ["DEFAULT_OPENAI_API_MODEL", "DEFAULT_OPENAI_BASE_URL", "run_openai_api"]

DEFAULT_OPENAI_API_MODEL = DEFAULT_CODEX_FALLBACK_MODEL
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

_DEFAULT_BACKOFF_S = (2.0, 6.0, 15.0)


def _opt_pos_num(val, name, *, as_int=False):
    if val is None or (as_int and str(val).strip() == ""):
        return None
    if isinstance(val, bool) or not isinstance(val, (int, str) if as_int else (int, float)):
        raise ValueError(f"{name} must be a positive number, got {val!r}")
    num = int(val) if as_int else float(val)
    if not (math.isfinite(num) and num > 0):
        raise ValueError(f"{name} must be positive, got {val!r}")
    return num


def _parse_extra_tuning(env, kwargs):
    kw = kwargs.get
    if isinstance(retries := kw("max_transient_retries", 3), bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(f"max_transient_retries must be a non-negative int, got {retries!r}")
    sched = tuple(float(x) for x in kw("backoff_schedule_s", _DEFAULT_BACKOFF_S)) or _DEFAULT_BACKOFF_S
    if (style := str(kw("api_style") or env.get("OPENAI_API_STYLE") or "").strip().lower()) not in ("", "chat", "responses"):
        raise ValueError(f"api_style must be '', 'chat', or 'responses', got {style!r}")
    return {
        "reasoning_effort": str(kw("reasoning_effort") or env.get("OPENAI_REASONING_EFFORT") or "").strip().lower() or None,
        "max_completion_tokens": _opt_pos_num(
            kw("max_completion_tokens") or env.get("OPENAI_MAX_COMPLETION_TOKENS"),
            "max_completion_tokens", as_int=True,
        ),
        "api_style": style, "max_transient_retries": retries, "backoff_schedule_s": sched,
        "enable_tools": bool(kw("enable_tools", True)),
        "response_format": kw("response_format"),
        "system_prompt": kw("system_prompt"),
    }


def _parse_run_cfg(model, cwd, log_path, read_only, extra_env, kwargs):
    if unknown := sorted(set(kwargs) - {
        "fallback_model", "cfg_dir", "idle_timeout_s", "max_budget_usd", "max_turns", "timeout_s",
        "reasoning_effort", "max_completion_tokens", "api_style", "max_transient_retries",
        "backoff_schedule_s", "cancel_event", "urlopen_fn", "sleep_fn",
        "enable_tools", "response_format", "system_prompt",
    }):
        raise TypeError(f"run_openai_api() got unexpected keyword argument(s): {', '.join(unknown)}")
    kw = kwargs.get
    env = {
        **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "2"),
        **os.environ,
        **(extra_env or {}),
    }
    env["PATH"] = build_cli_path(env.get("PATH"), include_local_bin=True)
    if env.get("_V5_BRANCH_TOKEN") and not env.get("_V3_RUN_PROC_TOKEN"):
        env["_V3_RUN_PROC_TOKEN"] = env["_V5_BRANCH_TOKEN"]
    if (max_turns := _opt_pos_num(kw("max_turns", 80), "max_turns", as_int=True)) is None:
        raise ValueError("max_turns must be a positive integer")
    req_model, fb_model = str(model), str(kw("fallback_model") or "").strip() or None
    validate_openai_model_name(req_model, "model")
    validate_openai_model_name(fb_model, "fallback_model")
    base_url = str(env.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/") or DEFAULT_OPENAI_BASE_URL
    return SimpleNamespace(
        req_model=req_model, fallback_model=fb_model, cwd=Path(cwd),
        cfg_dir=Path(cfg_raw) if (cfg_raw := kw("cfg_dir")) is not None else None,
        log_path=Path(log_path), read_only=bool(read_only), max_turns=max_turns,
        env=env, base_url=base_url, api_key=str(env.get("OPENAI_API_KEY") or "").strip(),
        cancel_event=kw("cancel_event"),
        urlopen_fn=kw("urlopen_fn") or urllib.request.urlopen,
        sleep_fn=kw("sleep_fn") or time.sleep,
        **{k: _opt_pos_num(kw(k), k) for k in ("idle_timeout_s", "max_budget_usd", "timeout_s")},
        **_parse_extra_tuning(env, kwargs),
    )


def _is_cancelled(cfg):
    return bool(cfg.cancel_event and cfg.cancel_event.is_set())


def _select_api_style(model, configured):
    if configured:
        return configured
    low = model.strip().lower()
    return "responses" if ("-codex" in low or low.startswith("codex-") or low.endswith("-pro")) else "chat"


def _run_bash_tool(command, timeout_s, cfg, deadline):
    eff_tmo = float(max(1, min(int(timeout_s), 600)))
    if deadline is not None:
        if (rem := deadline - time.monotonic()) <= 0:
            return 124, True, "exit_code: 124\n[timed_out: true]\n--- stderr ---\nStage deadline exceeded."
        eff_tmo = min(eff_tmo, max(0.5, rem))

    cmd_tok = f"v3api_{os.getpid()}_{time.time_ns()}_{secrets.token_hex(4)}"
    proc = subprocess.Popen(
        ["bash", "-lc", command], cwd=str(cfg.cwd), env={**cfg.env, "_V3_STAGE_PROC_TOKEN": cmd_tok},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    out_b = err_b = b""
    reason = ""
    try:
        cmd_end = time.monotonic() + eff_tmo
        while True:
            if _is_cancelled(cfg):
                reason = "cancelled"
                break
            if (rem := cmd_end - time.monotonic()) <= 0.0:
                reason = "timed_out"
                break
            try:
                out_b, err_b = proc.communicate(timeout=min(0.1, rem) if cfg.cancel_event else rem)
                break
            except subprocess.TimeoutExpired:
                if not cfg.cancel_event:
                    reason = "timed_out"
                    break
        if reason:
            _terminate_pg(proc, grace_s=2.0, stage_token=cmd_tok)
            try:
                out_b, err_b = proc.communicate(timeout=1.0)
            except Exception:
                pass
    finally:
        # Always reap the process group & stage-tagged descendants even on normal rc==0 exit.
        _terminate_pg(proc, grace_s=1.0, stage_token=cmd_tok)
        for strm in (proc.stdout, proc.stderr):
            if strm:
                try:
                    strm.close()
                except Exception:
                    pass
    rc = {"cancelled": 143, "timed_out": 124}.get(reason, proc.returncode if proc.returncode is not None else 1)
    tag = f"[{reason}: true]\n" if reason else ""
    body = f"exit_code: {rc}\n{tag}--- stdout ---\n{_dec_bytes(out_b)}\n--- stderr ---\n{_dec_bytes(err_b)}"
    if len(body) > 16_000:
        body = f"{body[:8000]}\n... [truncated {len(body) - 16_000} chars] ...\n{body[-8000:]}"
    return rc, reason == "timed_out", body


def _is_model_access_http_error(status, body):
    if status not in (400, 403, 404):
        return False
    low = (body or "").lower()
    markers = (
        "model_not_found", "do not have access", "unsupported_model",
        "model is not available", "invalid model", "unknown model", "access denied to model",
    )
    prox = (
        r"(?:\bmodel\b.{0,48}\b(?:does not exist|is not supported|not supported)\b"
        r"|\b(?:does not exist|is not supported|not supported)\b.{0,48}\bmodel\b)"
    )
    return any(m in low for m in markers) or bool(re.search(prox, low, re.I)) or (status == 404 and "model" in low)


def _dec_bytes(raw):
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw or "")


def _hard_timeout(st, reason="hard_timeout"):
    st.timed_out, st.timeout_reason = True, reason


def _stop_err(st, rc, reason, *, emit=False, **extra):
    st.rc, st.stop_reason, st.final_text = rc, reason, ""
    if emit:
        st.emit({"type": "error", "subtype": reason, **extra})
    return True


def _post_once(req, req_tmo, attempt, cfg, st):
    try:
        with cfg.urlopen_fn(req, timeout=req_tmo) as resp:
            if not isinstance(parsed := json.loads(_dec_bytes(resp.read())), dict):
                return None, None, f"expected JSON object from OpenAI API, got {type(parsed).__name__}", None
        return parsed, 200, "", None
    except urllib.error.HTTPError as exc:
        try:
            err_body = _dec_bytes(exc.read())
        except Exception:
            err_body = str(exc)
        delay = (
            openai_retry_delay(attempt, cfg.backoff_schedule_s, getattr(exc, "headers", None))
            if exc.code in {408, 429, 500, 502, 503, 504} else None
        )
        return None, exc.code, err_body, delay
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        if isinstance(exc, TimeoutError) or (isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)):
            reason = (
                "hard_timeout" if (st.deadline is not None and time.monotonic() >= st.deadline)
                else ("idle_stall" if attempt >= cfg.max_transient_retries else None)
            )
            if reason:
                _hard_timeout(st, reason)
                return None, None, str(exc), None
        return None, None, str(exc), openai_retry_delay(attempt, cfg.backoff_schedule_s)
    except ValueError as exc:
        return None, None, f"invalid JSON response: {exc}", None


def _post_json_with_retry(url, payload, cfg, st):
    body = json.dumps(payload).encode("utf-8")
    hdrs = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "modeling-agentic-v5/1.0",
    }
    base_tmo = cfg.idle_timeout_s or 180.0
    for attempt in range(cfg.max_transient_retries + 1):
        if _is_cancelled(cfg):
            return None, None, "cancelled"
        req = urllib.request.Request(url, data=body, method="POST", headers=dict(hdrs))
        req_tmo = base_tmo
        if st.deadline is not None:
            if (rem := st.deadline - time.monotonic()) <= 0.0:
                _hard_timeout(st)
                return None, None, "stage deadline exceeded"
            req_tmo = min(base_tmo, rem)
        parsed, status, err_body, delay = _post_once(req, req_tmo, attempt, cfg, st)
        if parsed is not None:
            return parsed, status, ""
        if _is_cancelled(cfg):
            return None, None, "cancelled"
        if delay is not None:
            dl_soon = st.deadline is not None and (st.deadline - (time.monotonic() + delay)) <= 1.0
            if not dl_soon and attempt < cfg.max_transient_retries:
                st.n_retries += 1
                (cfg.cancel_event.wait if cfg.cancel_event is not None and cfg.sleep_fn is time.sleep else cfg.sleep_fn)(delay)
                continue
            if dl_soon:
                _hard_timeout(st)
        return None, status, err_body


def _extract_content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p for b in content
            if isinstance(b, dict) and b.get("type") in ("text", "output_text") and (p := str(b.get("text") or ""))
        )
    return ""


def _mk_call(cid, idx, fn):
    return {"id": str(cid or f"call_{idx}"), "name": str(fn.get("name") or ""), "arguments": str(fn.get("arguments") or "{}")}


def _turn(data, text, calls, *, msg=None, items=None, fail=None):
    in_t, cache_t, out_t = openai_parse_usage(data.get("usage"))
    return SimpleNamespace(
        text=text, tool_calls=calls, in_tok=in_t, cached_tok=cache_t, out_tok=out_t,
        assistant_msg=msg or {}, output_items=items or [], fail_reason=fail,
    )


def _parse_chat_response(data):
    if not isinstance(c := data.get("choices"), list) or not c or not isinstance(c[0], dict):
        return _turn(data, "", [], fail="empty_choices")
    choice = c[0]
    msg = m if isinstance(m := choice.get("message"), dict) else {}
    raw_tcs = t if isinstance(t := msg.get("tool_calls"), list) else []
    calls = [_mk_call(tc.get("id"), i, tc.get("function") or {}) for i, tc in enumerate(raw_tcs) if isinstance(tc, dict)]
    fr = choice.get("finish_reason")
    fail = (
        f"finish_reason:{fr}" if fr not in ("stop", "tool_calls", None)
        else ("empty_tool_calls" if fr == "tool_calls" and not calls else None)
    )
    asst_msg = {"role": "assistant", "content": msg.get("content"), **({"tool_calls": raw_tcs} if raw_tcs else {})}
    return _turn(data, _extract_content_text(msg.get("content")), calls, msg=asst_msg, fail=fail)


def _parse_responses_api(data):
    kept_items = [x for x in o if isinstance(x, dict)] if isinstance(o := data.get("output"), list) else []
    texts, calls = [], []
    for idx, item in enumerate(kept_items):
        if (itype := str(item.get("type") or "")) == "message":
            if txt := _extract_content_text(item.get("content")):
                texts.append(txt)
        elif itype == "function_call":
            calls.append(_mk_call(item.get("call_id") or item.get("id"), idx, item))
    if data.get("error"):
        fail = "response_error"
    elif (status := data.get("status")) is not None and status != "completed":
        inc = d if isinstance(d := data.get("incomplete_details"), dict) else {}
        fail = f"{status}:{inc['reason']}" if inc.get("reason") else str(status)
    else:
        fail = None
    return _turn(data, "\n".join(texts) if texts else str(data.get("output_text") or ""), calls, items=kept_items, fail=fail)


def _diff_snapshot(pre, cwd, exclude=None):
    post = _snapshot_dir_hashes(cwd)
    return [k for k in sorted(set(pre) | set(post)) if k != exclude and pre.get(k) != post.get(k)]


def _execute_tool_calls(calls, style, conv, cfg, st):
    for call in calls:
        if _is_cancelled(cfg) or st.timed_out:
            return
        cmd = None
        if call["name"] != "run_bash":
            tool_out = f"Error: unknown tool {call['name']!r}; only 'run_bash' is supported."
        else:
            try:
                args = json.loads(call["arguments"] or "{}")
            except ValueError as exc:
                tool_out = f"Error: invalid JSON arguments for run_bash: {exc}"
            else:
                if not isinstance(args, dict) or not isinstance(c := args.get("command"), str) or not c.strip():
                    tool_out = "Error: run_bash requires a non-empty string 'command' argument."
                else:
                    try:
                        cmd_tmo_s = 120 if isinstance(raw := args.get("timeout_s"), bool) else int(raw)
                    except (TypeError, ValueError):
                        cmd_tmo_s = 120
                    cmd = c
        if cmd is not None:
            st.emit({"type": "item.started", "item": {"type": "command_execution", "command": cmd}})
            rc, cmd_tmo, tool_out = _run_bash_tool(cmd, cmd_tmo_s, cfg, st.deadline)
            st.commands_executed += 1
            st.commands_failed += int(rc != 0)
            st.emit({"type": "item.completed", "item": {"type": "command_execution", "command": cmd, "exit_code": rc}})
            if cfg.read_only and (mutated := _diff_snapshot(st.pre_snap, cfg.cwd, st.log_rel)):
                st.mutations.update(mutated)
                tool_out += f"\n[READ-ONLY WARNING: workspace mutated: {mutated[:5]}]"
            if cmd_tmo and st.deadline is not None and time.monotonic() >= st.deadline:
                _hard_timeout(st)
        conv.append(
            {"type": "function_call_output", "call_id": call["id"], "output": tool_out}
            if style == "responses"
            else {"role": "tool", "tool_call_id": call["id"], "content": tool_out}
        )
        if _is_cancelled(cfg) or st.timed_out:
            return


def _try_fallback_or_style_switch(status, err_body, style, cfg, st):
    if st.turns or st.out_tok or st.commands_executed or status is None:
        return None
    # Switch chat -> responses on the SAME requested model before falling back to another model.
    low_err = (err_body or "").lower()
    if (
        cfg.api_style == "" and style == "chat" and status in (400, 404)
        and any(m in low_err for m in ("v1/responses", "responses api", "not a chat model", "only supported in the responses"))
    ):
        st.emit({"type": "api_style.fallback", "from": "chat", "to": "responses", "status": status})
        return "responses"
    if cfg.fallback_model and cfg.fallback_model != st.model and _is_model_access_http_error(status, err_body):
        prev = st.model
        st.model, st.fallback_triggered, st.fallback_reason = cfg.fallback_model, True, "model_access_error"
        st.emit({"type": "model.fallback", "from_model": prev, "to_model": st.model, "status": status})
        return _select_api_style(st.model, cfg.api_style)
    return None


def _cancelled_stop(cfg, st):
    return _is_cancelled(cfg) and _stop_err(st, 143, "cancelled")


def _process_parsed_turn(parsed, style, conv, cfg, st):
    st.turns += 1
    st.in_tok += parsed.in_tok
    st.cache_tok += parsed.cached_tok
    st.out_tok += parsed.out_tok
    cost_usd = estimate_openai_cost(st.model, st.in_tok, st.cache_tok, st.out_tok)
    st.emit({
        "type": "turn.completed", "turn": st.turns, "model": st.model, "cost_usd": cost_usd,
        "usage": {"input_tokens": parsed.in_tok, "cached_input_tokens": parsed.cached_tok, "output_tokens": parsed.out_tok},
    })
    if parsed.text and not parsed.fail_reason:
        st.emit({"type": "item.completed", "item": {"type": "agent_message", "text": parsed.text}})
    if parsed.fail_reason:
        return _stop_err(st, 1, parsed.fail_reason, emit=True)
    if cfg.max_budget_usd is not None and (
        cost_usd > cfg.max_budget_usd or (parsed.tool_calls and cost_usd >= cfg.max_budget_usd)
    ):
        return _stop_err(st, 1, "max_budget_exceeded", emit=True, cost_usd=cost_usd, max_budget_usd=cfg.max_budget_usd)
    if parsed.tool_calls and not cfg.enable_tools:
        return _stop_err(st, 1, "tools_disabled_violation", emit=True)
    if not parsed.tool_calls:
        st.final_text, st.rc, st.stop_reason = parsed.text, 0, "completed"
        return True
    st.final_text = ""
    if _cancelled_stop(cfg, st):
        return True
    conv.extend(parsed.output_items) if style == "responses" else conv.append(parsed.assistant_msg)
    _execute_tool_calls(parsed.tool_calls, style, conv, cfg, st)
    return _cancelled_stop(cfg, st) or (st.timed_out and _stop_err(st, 124, st.timeout_reason or "hard_timeout"))


def _run_agent_loop(prompt, cfg, st):
    style = _select_api_style(st.model, cfg.api_style)
    sys_msg = str(cfg.system_prompt) if cfg.system_prompt else (
        f"You are an autonomous modeling and software engineering agent working in `{cfg.cwd}`. "
        "Use `run_bash` to inspect files, run commands, and verify results. "
        "When finished, respond directly with your final answer without calling tools."
        + (
            " READ-ONLY AUDIT MODE: You MUST NOT create, edit, move, or delete any file "
            "inside the workspace directory. Use `run_bash` strictly for read-only inspection; "
            "any workspace file mutation invalidates this audit."
            if cfg.read_only else ""
        )
    )
    conv = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    tool_spec = {
        "name": "run_bash",
        "description": "Run a bash command in the workspace directory and return exit_code, stdout, and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command executed via `bash -lc` in workspace cwd."},
                "timeout_s": {"type": "integer", "description": "Per-command timeout in seconds (default 120, max 600)."},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    }
    while st.turns < cfg.max_turns:
        if _cancelled_stop(cfg, st):
            return
        if st.deadline is not None and time.monotonic() >= st.deadline:
            _hard_timeout(st)
            _stop_err(st, 124, "hard_timeout")
            return
        url, payload = build_openai_request_body(
            style, st.model, conv, base_url=cfg.base_url, enable_tools=cfg.enable_tools, tool_spec=tool_spec,
            response_format=cfg.response_format, reasoning_effort=cfg.reasoning_effort,
            max_completion_tokens=cfg.max_completion_tokens,
        )
        data, status, err_body = _post_json_with_retry(url, payload, cfg, st)
        if data is None:
            if _cancelled_stop(cfg, st):
                return
            if new_style := _try_fallback_or_style_switch(status, err_body, style, cfg, st):
                style = new_style
                continue
            st.rc, st.stop_reason, st.final_text = (124 if st.timed_out else 1), st.timeout_reason or "api_error", ""
            st.emit({"type": "error", "status": status, "message": err_body[:1000]})
            return
        parsed = _parse_responses_api(data) if style == "responses" else _parse_chat_response(data)
        if _process_parsed_turn(parsed, style, conv, cfg, st):
            return
    _stop_err(st, 1, "max_turns_exceeded", emit=True, max_turns=cfg.max_turns)


def _finalize_run(cfg, st):
    elapsed = round(time.monotonic() - st.t0, 1)
    cost_usd = estimate_openai_cost(st.model, st.in_tok, st.cache_tok, st.out_tok)
    shared = {
        "model": st.model, "cost_usd": cost_usd, "input_tokens": st.in_tok,
        "cached_tokens": st.cache_tok, "output_tokens": st.out_tok,
        "turns": st.turns, "commands_executed": st.commands_executed,
    }
    st.emit({
        "type": "result", "subtype": "success" if st.rc == 0 else f"error_{st.stop_reason}",
        "is_error": st.rc != 0, "total_cost_usd": cost_usd, "num_turns": st.turns,
        "duration_ms": int(round(elapsed * 1000.0)), "result": st.final_text,
        "usage": {
            "input_tokens": st.in_tok, "cached_tokens": st.cache_tok,
            "cached_input_tokens": st.cache_tok, "output_tokens": st.out_tok,
        },
        **shared,
    })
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
        "final_text": st.final_text, "log_path": str(cfg.log_path), "result_received": st.rc == 0,
        "n_retries": st.n_retries, "stop_reason": st.stop_reason, **shared,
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
    log_rel, pre_snap = None, {}
    if cfg.read_only:
        pre_snap = _snapshot_dir_hashes(cfg.cwd)
        try:
            log_rel = str(cfg.log_path.resolve().relative_to(cfg.cwd.resolve()))
        except (OSError, ValueError):
            pass
    with cfg.log_path.open("w", encoding="utf-8") as lf:
        def _emit(event):
            lf.write(redact_secrets(json.dumps(event, ensure_ascii=False), env=cfg.env) + "\n")
            lf.flush()

        st = SimpleNamespace(
            model=cfg.req_model, t0=t0, deadline=deadline, log_rel=log_rel, pre_snap=pre_snap, emit=_emit,
            mutations=set(), fallback_triggered=False, timed_out=False, fallback_reason=None, timeout_reason=None,
            in_tok=0, cache_tok=0, out_tok=0, turns=0, commands_executed=0, commands_failed=0, n_retries=0,
            final_text="", rc=1, stop_reason="unknown",
        )
        if not cfg.api_key:
            st.rc, st.stop_reason = 1, "missing_api_key"
            _emit({"type": "error", "message": "OPENAI_API_KEY is not set"})
        else:
            _run_agent_loop(prompt, cfg, st)
        if cfg.read_only:
            st.mutations.update(_diff_snapshot(st.pre_snap, cfg.cwd, st.log_rel))
        return _finalize_run(cfg, st)
