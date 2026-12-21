"""Unit and integration tests for v5.1a stdlib-only OpenAI HTTP API adapter & CLI wiring."""
from __future__ import annotations

import ast
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import cli as v3_cli
from v3 import v5_cli
from v3.adapters._proc import reap_tagged_processes_detailed
from v3.adapters.codex_cli import estimate_openai_cost
from v3.adapters.openai_api import run_openai_api
from v3.v5_workflow import V5WorkflowConfig


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _chat_tool_resp(
    cmd: str,
    *,
    call_id: str = "call_1",
    prompt_tokens: int = 1000,
    cached_tokens: int = 200,
    completion_tokens: int = 100,
    timeout_s: int | None = None,
) -> dict[str, Any]:
    arg_obj: dict[str, Any] = {"command": cmd}
    if timeout_s is not None:
        arg_obj["timeout_s"] = timeout_s
    return {
        "id": "chatcmpl-tool",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "run_bash", "arguments": json.dumps(arg_obj)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def _chat_final_resp(
    text: str,
    *,
    prompt_tokens: int = 1500,
    cached_tokens: int = 500,
    completion_tokens: int = 200,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-final",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def _http_error(code: int, body: dict[str, Any] | str, headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
    raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body.encode("utf-8")
    return urllib.error.HTTPError(
        url="https://api.openai.com/v1/chat/completions",
        code=code,
        msg=f"HTTP {code}",
        hdrs=headers or {},  # type: ignore[arg-type]
        fp=io.BytesIO(raw),
    )


def test_multiturn_run_bash_tool_loop_jsonl_and_cost(tmp_path: Path) -> None:
    """Multi-turn Chat Completions tool loop runs bash in cwd, redacts secrets, writes JSONL & exact cost."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "data.txt").write_text("alpha=42\n", encoding="utf-8")
    log_path = tmp_path / "logs" / "openai_api.jsonl"
    secret_key = "sk-proj-TestSecretKey1234567890abcdef"

    captured_requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    responses = iter([
        _chat_tool_resp(
            "cat data.txt && echo created > out.txt",
            call_id="c1",
            prompt_tokens=20_000,
            cached_tokens=5_000,
            completion_tokens=4_000,
        ),
        _chat_final_resp(
            '[{"status": "ok", "value": 42}]',
            prompt_tokens=30_000,
            cached_tokens=15_000,
            completion_tokens=6_000,
        ),
    ])

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        hdrs = dict(req.header_items())
        captured_requests.append((req.full_url, body, hdrs))
        return _FakeHTTPResponse(next(responses))

    res = run_openai_api(
        "Inspect data.txt and write out.txt.",
        model="gpt-5.2",
        cwd=work,
        cfg_dir=tmp_path / "cfg",
        log_path=log_path,
        read_only=False,
        idle_timeout_s=60,
        max_budget_usd=5.0,
        max_turns=10,
        reasoning_effort="high",
        max_completion_tokens=4096,
        extra_env={"OPENAI_API_KEY": secret_key, "OPENAI_BASE_URL": "https://proxy.example.test/v1/"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )

    assert res["rc"] == 0
    assert res["timed_out"] is False
    assert res["timeout_reason"] is None
    assert res["model"] == "gpt-5.2"
    assert res["final_text"] == '[{"status": "ok", "value": 42}]'
    assert res["turns"] == 2
    assert res["commands_executed"] == 1
    assert res["read_only_mutations"] == []
    assert res["input_tokens"] == 50_000
    assert res["cached_tokens"] == 20_000
    assert res["output_tokens"] == 10_000
    expected_cost = estimate_openai_cost("gpt-5.2", 50_000, 20_000, 10_000)
    assert res["cost_usd"] == pytest.approx(expected_cost, abs=1e-9)
    assert (work / "out.txt").read_text(encoding="utf-8").strip() == "created"

    # Verify HTTP request shape, endpoint normalization, reasoning_effort, max_completion_tokens, and tool feedback
    assert len(captured_requests) == 2
    url1, body1, hdrs1 = captured_requests[0]
    assert url1 == "https://proxy.example.test/v1/chat/completions"
    assert hdrs1["Authorization"] == f"Bearer {secret_key}"
    assert body1["reasoning_effort"] == "high"
    assert body1["max_completion_tokens"] == 4096
    assert body1["tools"][0]["function"]["name"] == "run_bash"
    tool_msgs = [m for m in captured_requests[1][1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "alpha=42" in tool_msgs[0]["content"]
    assert "exit_code: 0" in tool_msgs[0]["content"]

    # Verify structured JSONL log events, secret redaction, and final result event cost/tokens
    raw_log = log_path.read_text(encoding="utf-8")
    assert secret_key not in raw_log
    events = [json.loads(ln) for ln in raw_log.splitlines() if ln.strip()]
    turn_events = [e for e in events if e.get("type") == "turn.completed"]
    assert len(turn_events) == 2
    assert sum(e["usage"]["input_tokens"] for e in turn_events) == 50_000
    assert sum(e["usage"]["cached_input_tokens"] for e in turn_events) == 20_000
    assert sum(e["usage"]["output_tokens"] for e in turn_events) == 10_000
    final_ev = events[-1]
    assert final_ev["type"] == "result"
    assert final_ev["total_cost_usd"] == pytest.approx(expected_cost, abs=1e-9)
    assert final_ev["cost_usd"] == pytest.approx(expected_cost, abs=1e-9)
    assert final_ev["input_tokens"] == 50_000
    assert final_ev["cached_tokens"] == 20_000
    assert final_ev["output_tokens"] == 10_000
    assert final_ev["turns"] == 2


def test_responses_api_style_multiturn_loop(tmp_path: Path) -> None:
    """OPENAI_API_STYLE=responses calls /v1/responses and handles function_call / function_call_output."""
    work = tmp_path / "work_resp"
    work.mkdir()
    log_path = tmp_path / "resp.jsonl"
    seen_urls: list[str] = []
    seen_payloads: list[dict[str, Any]] = []

    resps = iter([
        {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {
                    "id": "rs_1",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Inspecting workspace"}],
                    "encrypted_content": "enc_reasoning_blob_1",
                },
                {
                    "id": "fc_item_1",
                    "type": "function_call",
                    "call_id": "fc_1",
                    "name": "run_bash",
                    "arguments": json.dumps({"command": "printf hello_responses"}),
                },
            ],
            "usage": {"input_tokens": 500, "output_tokens": 50, "input_tokens_details": {"cached_tokens": 100}},
        },
        {
            "id": "resp_2",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "[]"}],
                }
            ],
            "usage": {"input_tokens": 700, "output_tokens": 30, "input_tokens_details": {"cached_tokens": 200}},
        },
    ])

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        seen_urls.append(req.full_url)
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse(next(resps))

    res = run_openai_api(
        "Audit workspace.",
        model="gpt-5.2",
        cwd=work,
        log_path=log_path,
        read_only=True,
        extra_env={"OPENAI_API_KEY": "sk-proj-testkey1234567890", "OPENAI_API_STYLE": "responses"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )

    assert res["rc"] == 0
    assert res["final_text"] == "[]"
    assert res["commands_executed"] == 1
    assert res["input_tokens"] == 1200
    assert res["cached_tokens"] == 300
    assert res["output_tokens"] == 80
    assert all(u.endswith("/responses") for u in seen_urls)
    # P1-4: Verify reasoning items (incl. encrypted_content) are preserved verbatim in Turn 2 input replay
    t2_input = seen_payloads[1]["input"]
    reasoning_items = [it for it in t2_input if it.get("type") == "reasoning"]
    assert len(reasoning_items) == 1
    assert reasoning_items[0]["id"] == "rs_1" and reasoning_items[0]["encrypted_content"] == "enc_reasoning_blob_1"
    assert any(it.get("type") == "function_call_output" and "hello_responses" in it.get("output", "") for it in t2_input)


def test_read_only_mutation_detection_and_system_prompt(tmp_path: Path) -> None:
    """read_only=True injects read-only system prompt and records every workspace mutation."""
    work = tmp_path / "ro_work"
    work.mkdir()
    (work / "keep.txt").write_text("original\n", encoding="utf-8")
    seen_sys_prompts: list[str] = []

    resps = iter([
        _chat_tool_resp("echo tampered >> keep.txt && echo sneaky > extra.txt", call_id="c_ro"),
        _chat_final_resp("[]"),
    ])

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        seen_sys_prompts.append(body["messages"][0]["content"])
        return _FakeHTTPResponse(next(resps))

    res = run_openai_api(
        "Inspect workspace read-only.",
        model="gpt-5.2",
        cwd=work,
        log_path=tmp_path / "ro.jsonl",
        read_only=True,
        extra_env={"OPENAI_API_KEY": "sk-proj-rokey123456789012"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )

    assert res["rc"] == 0
    assert "READ-ONLY" in seen_sys_prompts[0]
    assert set(res["read_only_mutations"]) == {"extra.txt", "keep.txt"}


def test_transient_429_retry_and_fallback_model_on_404(tmp_path: Path) -> None:
    """Transient HTTP 429 retries with backoff; HTTP 404 model_not_found falls back to fallback_model."""
    work = tmp_path / "retry_work"
    work.mkdir()
    seen_models: list[str] = []
    sleeps: list[float] = []

    outcomes: list[Any] = [
        _http_error(429, {"error": {"message": "rate limited"}}, headers={"Retry-After": "1"}),
        _http_error(404, {"error": {"code": "model_not_found", "message": "The model `gpt-missing` does not exist"}}),
        _http_error(503, {"error": {"message": "upstream unavailable"}}),
        _FakeHTTPResponse(_chat_final_resp("fallback_ok", prompt_tokens=100, cached_tokens=0, completion_tokens=20)),
    ]

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        seen_models.append(body["model"])
        nxt = outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    res = run_openai_api(
        "Say hi.",
        model="gpt-missing",
        fallback_model="gpt-5.2-mini",
        cwd=work,
        log_path=tmp_path / "retry.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-retrykey123456789"},
        backoff_schedule_s=(0.25, 0.5, 1.0),
        urlopen_fn=fake_urlopen,
        sleep_fn=sleeps.append,
    )

    assert res["rc"] == 0
    assert res["model"] == "gpt-5.2-mini"
    assert res["requested_model"] == "gpt-missing"
    assert res["fallback_triggered"] is True
    assert res["fallback_reason"] == "model_access_error"
    assert res["final_text"] == "fallback_ok"
    assert res["n_retries"] == 2
    assert seen_models == ["gpt-missing", "gpt-missing", "gpt-5.2-mini", "gpt-5.2-mini"]
    assert sleeps == [1.0, 0.25]


def test_max_budget_usd_stop_guard(tmp_path: Path) -> None:
    """When cumulative estimated cost reaches max_budget_usd, stop loop before executing further tools."""
    work = tmp_path / "budget_work"
    work.mkdir()
    api_calls = 0

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal api_calls
        api_calls += 1
        # 100k input + 10k output on gpt-5.2 = (0.25 + 0.15) = $0.40 per turn
        return _FakeHTTPResponse(
            _chat_tool_resp(
                "echo should_not_run > marker.txt",
                call_id=f"c_{api_calls}",
                prompt_tokens=100_000,
                cached_tokens=0,
                completion_tokens=10_000,
            )
        )

    res = run_openai_api(
        "Keep running tools.",
        model="gpt-5.2",
        cwd=work,
        log_path=tmp_path / "budget.jsonl",
        max_budget_usd=0.20,
        max_turns=10,
        extra_env={"OPENAI_API_KEY": "sk-proj-budgetkey12345678"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )

    assert api_calls == 1
    assert res["rc"] == 1
    assert res["turns"] == 1
    assert res["commands_executed"] == 0
    assert res["cost_usd"] == pytest.approx(0.4, abs=1e-4)
    assert res["stop_reason"] == "max_budget_exceeded"
    assert not (work / "marker.txt").exists()


def test_extra_env_branch_token_propagation_and_reaping(tmp_path: Path) -> None:
    """extra_env `_V5_BRANCH_TOKEN` propagates to bash children so reap_tagged_processes_detailed kills them."""
    work = tmp_path / "reap_work"
    work.mkdir()
    token = f"v5br_test_{os.getpid()}_abcdef123456"
    pid_file = work / "child.pid"
    seen_env_file = work / "seen_tok.txt"

    resps = iter([
        _chat_tool_resp(
            f'printf "%s" "$_V5_BRANCH_TOKEN" > {seen_env_file} && '
            f'python3 -c "import os, time; open({str(pid_file)!r}, \'w\').write(str(os.getpid())); time.sleep(30)"',
            call_id="c_sleep",
            timeout_s=30,
        ),
        _chat_final_resp("reaped_done"),
    ])

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(next(resps))

    result_box: dict[str, Any] = {}

    def _runner() -> None:
        result_box["res"] = run_openai_api(
            "Run child.",
            model="gpt-5.2",
            cwd=work,
            log_path=tmp_path / "reap.jsonl",
            extra_env={"OPENAI_API_KEY": "sk-proj-reapkey1234567890", "_V5_BRANCH_TOKEN": token},
            urlopen_fn=fake_urlopen,
            sleep_fn=lambda _: None,
        )

    th = threading.Thread(target=_runner, daemon=True)
    th.start()

    # Wait for the tagged python child to materialize its PID, then reap it via _V5_BRANCH_TOKEN
    deadline = time.monotonic() + 10.0
    child_pid: int | None = None
    while time.monotonic() < deadline:
        if pid_file.is_file():
            raw_pid = pid_file.read_text(encoding="utf-8").strip()
            if raw_pid.isdigit():
                child_pid = int(raw_pid)
                break
        time.sleep(0.05)

    assert child_pid is not None, "child process did not start in time"
    assert seen_env_file.read_text(encoding="utf-8") == token

    reap_res = reap_tagged_processes_detailed([token], grace_s=2.0)
    assert reap_res["quiesced"] is True
    assert reap_res["inspection_ok"] is True

    th.join(timeout=10.0)
    assert not th.is_alive()
    assert result_box["res"]["commands_executed"] == 1
    assert result_box["res"]["commands_failed"] == 1

    # Confirm child PID is dead
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_command_timeout_kills_process_group_and_truncates_output(tmp_path: Path) -> None:
    """run_bash kills timed-out process groups cleanly and truncates huge outputs to ~16 KB."""
    work = tmp_path / "tmo_work"
    work.mkdir()
    captured_tool_outs: list[str] = []

    resps = iter([
        _chat_tool_resp("python3 -c \"print('X' * 40000)\"", call_id="c_big"),
        _chat_tool_resp("sleep 20", call_id="c_tmo", timeout_s=1),
        _chat_final_resp("done"),
    ])

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        for m in body["messages"]:
            if m.get("role") == "tool" and m["content"] not in captured_tool_outs:
                captured_tool_outs.append(m["content"])
        return _FakeHTTPResponse(next(resps))

    res = run_openai_api(
        "Test huge output and timeout.",
        model="gpt-5.2",
        cwd=work,
        log_path=tmp_path / "tmo.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-tmokey12345678901"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )

    assert res["rc"] == 0
    assert res["commands_executed"] == 2
    assert res["commands_failed"] == 1
    assert len(captured_tool_outs) == 2
    assert len(captured_tool_outs[0]) < 16_500 and "[truncated " in captured_tool_outs[0]
    assert "exit_code: 124" in captured_tool_outs[1] and "[timed_out: true]" in captured_tool_outs[1]


def test_v5_cli_dispatch_cross_family_mapping_and_cli_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v5_cli dispatches openai_api, maps openai_api->openai family, and v3.cli defaults to claude-opus-5-5."""
    from v3.adapters import openai_api as oa_mod

    # 1. Cross-family mapping
    assert v5_cli.provider_family("openai_api") == "openai"
    assert v5_cli.provider_family("claude") == "anthropic"
    assert v5_cli.provider_family("codex") == "openai"

    cfg_cross = V5WorkflowConfig(
        app_dir=tmp_path / "a", state_dir=tmp_path / "s", vault_dir=tmp_path / "v",
        stage2a_config=None, holdout_config=None,
        builder_family=v5_cli.provider_family("claude"),
        critic_family=v5_cli.provider_family("openai_api"),
    )
    assert cfg_cross.is_cross_family is True

    cfg_same = V5WorkflowConfig(
        app_dir=tmp_path / "a", state_dir=tmp_path / "s", vault_dir=tmp_path / "v",
        stage2a_config=None, holdout_config=None,
        builder_family=v5_cli.provider_family("codex"),
        critic_family=v5_cli.provider_family("openai_api"),
    )
    assert cfg_same.is_cross_family is False

    # 2. _run_provider_cli("openai_api", ...) dispatch + make_cli_agents wiring
    calls: list[dict[str, Any]] = []

    def fake_run_openai(prompt: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"prompt": prompt, **kwargs})
        txt = '{"closures": [], "new_findings": []}' if "critic_closure" in str(kwargs.get("cfg_dir")) else "[]"
        return {
            "rc": 0, "timed_out": False, "timeout_reason": None, "final_text": txt,
            "model": kwargs.get("model"), "cost_usd": 0.01, "input_tokens": 10,
            "cached_tokens": 0, "output_tokens": 5, "turns": 1,
            "commands_executed": 0, "read_only_mutations": [],
        }

    monkeypatch.setattr(oa_mod, "run_openai_api", fake_run_openai)
    args = SimpleNamespace(
        builder="openai_api", builder_model="gpt-5.2",
        critic="openai_api", critic_model="gpt-5.2", critic_fallback_model="gpt-5.2-mini",
        idle_timeout=90, max_budget_usd=3.5, v5_parallel_branches=1,
    )
    b_fn, c_fn, p_fn, cl_fn = v5_cli.make_cli_agents(args, "instr", tmp_path / "logs", tmp_path / "state")
    b_fn("build prompt", tmp_path, "branch_0")
    assert c_fn("critic prompt", tmp_path, "sha256:abcdef12345678") == []
    assert cl_fn("closure prompt", tmp_path, "sha256:abcdef12345678") == {"closures": [], "new_findings": []}
    p_fn("publish prompt", tmp_path)

    assert len(calls) == 4
    assert calls[0]["read_only"] is False and calls[0]["max_budget_usd"] == 3.5
    assert "_V5_BRANCH_TOKEN" in calls[0]["extra_env"]
    assert "cancel_event" in calls[0]
    assert calls[1]["read_only"] is True and calls[1]["fallback_model"] == "gpt-5.2-mini"
    assert calls[1]["max_budget_usd"] == 3.5
    assert calls[2]["read_only"] is True and calls[2]["max_budget_usd"] == 3.5
    assert calls[3]["read_only"] is False

    # 3. v3.cli DEFAULT_CLAUDE_MODEL, _PREVIEW_MODEL_IDS, choices, and preflight check for openai_api
    assert v3_cli.DEFAULT_CLAUDE_MODEL == "claude-opus-5-5"
    assert "claude-opus-5-5" in v3_cli._PREVIEW_MODEL_IDS
    ok_pf, pf_lines = v3_cli.run_preflight_check(
        builder="claude",
        builder_model=v3_cli.DEFAULT_CLAUDE_MODEL,
        critic="openai_api",
        critic_model="gpt-5.2",
        critic_fallback_model=None,
        env={"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_API_KEY": "sk-proj-test"},
        home=tmp_path,
        cli_prober=lambda b: (f"/usr/local/bin/{b}", "1.0") if b == "claude" else (None, ""),
    )
    pf_blob = "\n".join(pf_lines)
    assert ok_pf is True, pf_blob
    assert "[PASS] API `openai_api`" in pf_blob and "[PASS] Auth for `openai_api`: OPENAI_API_KEY" in pf_blob

    # 4. v3.cli.main accepts --builder openai_api and --critic openai_api and uses claude-opus-5-5 default
    seen_pf: list[dict[str, Any]] = []

    def fake_pf(**kwargs: Any) -> tuple[bool, list[str]]:
        seen_pf.append(kwargs)
        return True, ["OK"]

    monkeypatch.setattr(v3_cli, "run_preflight_check", fake_pf)
    monkeypatch.setattr(v3_cli, "load_dotenv_files", lambda _files=None: [])
    monkeypatch.delenv("V3_BUILDER_MODEL", raising=False)
    monkeypatch.delenv("V3_BUILDER", raising=False)
    monkeypatch.delenv("V3_CRITIC", raising=False)
    assert v3_cli.main(["--check", "--builder", "openai_api", "--critic", "openai_api"]) == 0
    assert seen_pf[-1]["builder"] == "openai_api"
    assert seen_pf[-1]["critic"] == "openai_api"
    assert seen_pf[-1]["builder_model"] == "claude-opus-5-5"


def test_urlerror_retry_idle_timeout_and_missing_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """URLError retries cleanly; TimeoutError maps to idle_stall; missing OPENAI_API_KEY fails closed."""
    work = tmp_path / "err_work"
    work.mkdir()

    # Missing OPENAI_API_KEY fails closed with rc=1 and structured JSONL result event
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    lp_no_key = tmp_path / "no_key.jsonl"
    res_no_key = run_openai_api("hi", model="gpt-5.2", cwd=work, log_path=lp_no_key, extra_env={"OPENAI_API_KEY": ""})
    assert res_no_key["rc"] == 1 and res_no_key["timed_out"] is False
    assert json.loads(lp_no_key.read_text(encoding="utf-8").splitlines()[-1])["type"] == "result"

    # Transient URLError retries and succeeds
    calls = 0

    def flaky_url(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.URLError("connection reset")
        return _FakeHTTPResponse(_chat_final_resp("recovered"))

    res_rec = run_openai_api(
        "hi", model="gpt-5.2", cwd=work, log_path=tmp_path / "rec.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-reckey1234567890"},
        urlopen_fn=flaky_url, sleep_fn=lambda _: None,
    )
    assert res_rec["rc"] == 0 and res_rec["final_text"] == "recovered" and res_rec["n_retries"] == 1

    # Idle socket TimeoutError sets timed_out=True, timeout_reason='idle_stall', rc=124
    def stalled_url(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        raise TimeoutError("timed out")

    res_tmo = run_openai_api(
        "hi", model="gpt-5.2", cwd=work, log_path=tmp_path / "idle.jsonl", idle_timeout_s=5,
        extra_env={"OPENAI_API_KEY": "sk-proj-tmokey1234567890"},
        urlopen_fn=stalled_url, sleep_fn=lambda _: None,
    )
    assert res_tmo["rc"] == 124 and res_tmo["timed_out"] is True and res_tmo["timeout_reason"] == "idle_stall"


def test_p1_1_log_inside_cwd_not_flagged_as_read_only_mutation(tmp_path: Path) -> None:
    """P1-1: Default critic log inside cwd/v3_logs/ must NOT trigger false read_only_mutations."""
    work = tmp_path / "app"
    work.mkdir()
    (work / "model.py").write_text("X = 1\n", encoding="utf-8")
    in_cwd_log = work / "v3_logs" / "v5_critic_test.jsonl"

    resps = iter([
        _chat_tool_resp("cat model.py", call_id="c_cat"),
        _chat_final_resp("[]"),
    ])

    res = run_openai_api(
        "Read-only audit.",
        model="gpt-5.2",
        cwd=work,
        log_path=in_cwd_log,
        read_only=True,
        extra_env={"OPENAI_API_KEY": "sk-proj-p11key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(next(resps)),
        sleep_fn=lambda _: None,
    )
    assert res["rc"] == 0
    assert in_cwd_log.is_file()
    assert res["read_only_mutations"] == []

    # And an actual workspace write while log_path is inside cwd IS still caught
    resps_mut = iter([
        _chat_tool_resp("echo sneaky > sneaky.txt", call_id="c_mut"),
        _chat_final_resp("[]"),
    ])
    res_mut = run_openai_api(
        "Read-only audit.",
        model="gpt-5.2",
        cwd=work,
        log_path=in_cwd_log,
        read_only=True,
        extra_env={"OPENAI_API_KEY": "sk-proj-p11key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(next(resps_mut)),
        sleep_fn=lambda _: None,
    )
    assert res_mut["read_only_mutations"] == ["sneaky.txt"]


def test_p1_2_background_child_reaped_on_rc0(tmp_path: Path) -> None:
    """P1-2: Backgrounded child launched from rc==0 run_bash is reaped before return and cannot mutate cwd."""
    work = tmp_path / "bg_work"
    work.mkdir()
    resps = iter([
        _chat_tool_resp("(sleep 0.6; touch delayed.txt) </dev/null >/dev/null 2>&1 &", call_id="c_bg"),
        _chat_final_resp("[]"),
    ])

    res = run_openai_api(
        "Inspect workspace.",
        model="gpt-5.2",
        cwd=work,
        log_path=tmp_path / "bg.jsonl",
        read_only=True,
        extra_env={"OPENAI_API_KEY": "sk-proj-p12key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(next(resps)),
        sleep_fn=lambda _: None,
    )
    assert res["rc"] == 0
    assert res["commands_executed"] == 1
    time.sleep(0.8)
    assert not (work / "delayed.txt").exists(), "Background child survived rc==0 run_bash and mutated workspace!"
    assert res["read_only_mutations"] == []


def test_p1_3_cancel_event_aborts_api_loop_backoff_and_bash(tmp_path: Path) -> None:
    """P1-3: cancel_event stops pre-request, during 429 backoff, and mid-bash with rc=143 and no extra API calls."""
    work = tmp_path / "cancel_work"
    work.mkdir()

    # A. Pre-set cancel_event -> zero HTTP calls
    ev_pre = threading.Event()
    ev_pre.set()
    pre_calls = 0

    def fail_if_called(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal pre_calls
        pre_calls += 1
        return _FakeHTTPResponse(_chat_final_resp("should_not_run"))

    r_pre = run_openai_api(
        "hi", model="gpt-5.2", cwd=work, log_path=tmp_path / "c_pre.jsonl",
        cancel_event=ev_pre, extra_env={"OPENAI_API_KEY": "sk-proj-c1key1234567890"},
        urlopen_fn=fail_if_called,
    )
    assert pre_calls == 0 and r_pre["rc"] == 143 and r_pre["stop_reason"] == "cancelled" and r_pre["cancelled"] is True

    # B. Cancelled during 429 backoff sleep -> wakes up immediately and makes no retry HTTP call
    ev_backoff = threading.Event()
    bo_calls = 0

    def flaky_429(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal bo_calls
        bo_calls += 1
        threading.Timer(0.05, ev_backoff.set).start()
        raise _http_error(429, {"error": {"message": "rate limited"}})

    t0 = time.monotonic()
    r_bo = run_openai_api(
        "hi", model="gpt-5.2", cwd=work, log_path=tmp_path / "c_bo.jsonl",
        cancel_event=ev_backoff, backoff_schedule_s=(10.0, 20.0),
        extra_env={"OPENAI_API_KEY": "sk-proj-c2key1234567890"},
        urlopen_fn=flaky_429,
    )
    assert time.monotonic() - t0 < 2.0
    assert bo_calls == 1 and r_bo["rc"] == 143 and r_bo["stop_reason"] == "cancelled"

    # C. Cancelled mid-run_bash -> kills bash promptly and does NOT call API for Turn 2
    ev_bash = threading.Event()
    bash_api_calls = 0

    def bash_then_fail(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal bash_api_calls
        bash_api_calls += 1
        threading.Timer(0.15, ev_bash.set).start()
        return _FakeHTTPResponse(_chat_tool_resp("sleep 30", call_id="c_slp", timeout_s=30))

    t1 = time.monotonic()
    r_bash = run_openai_api(
        "hi", model="gpt-5.2", cwd=work, log_path=tmp_path / "c_bash.jsonl",
        cancel_event=ev_bash, extra_env={"OPENAI_API_KEY": "sk-proj-c3key1234567890"},
        urlopen_fn=bash_then_fail,
    )
    assert time.monotonic() - t1 < 4.0
    assert bash_api_calls == 1 and r_bash["rc"] == 143 and r_bash["stop_reason"] == "cancelled"

    # D. End-to-end via v5_cli._run_cancellable_builder -> real run_openai_api -> stops after cancel_event
    ev_v5 = threading.Event()
    v5_calls = 0

    def v5_fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal v5_calls
        v5_calls += 1
        threading.Timer(0.1, ev_v5.set).start()
        return _FakeHTTPResponse(_chat_tool_resp("sleep 30", call_id="c_v5", timeout_s=30))

    import urllib.request as _ur

    orig_urlopen = _ur.urlopen
    _ur.urlopen = v5_fake_urlopen  # type: ignore[assignment]
    try:
        out_v5 = v5_cli._run_cancellable_builder(
            SimpleNamespace(builder="openai_api", builder_model="gpt-5.2"),
            "Run work",
            work,
            (tmp_path / "v5_cfg", tmp_path / "v5_cancel.jsonl"),
            {"read_only": False, "idle_timeout_s": 30, "extra_env": {"OPENAI_API_KEY": "sk-proj-v5ckey12345678"}},
            ev_v5,
        )
    finally:
        _ur.urlopen = orig_urlopen  # type: ignore[assignment]
    assert v5_calls == 1
    assert out_v5["cancelled"] is True and out_v5["rc"] == 143 and out_v5["reap_quiesced"] is True


def test_p1_5_fail_closed_on_incomplete_status_finish_reason_and_no_stale_text(tmp_path: Path) -> None:
    """P1-5: Fail closed on Responses status!=completed & Chat finish_reason!=stop/tool_calls; never reuse stale text."""
    work = tmp_path / "fc_work"
    work.mkdir()

    # A. Chat Turn 1 emits preamble text + tool call; Turn 2 truncates with finish_reason="length"
    turn1 = _chat_tool_resp("echo ok", call_id="c1")
    turn1["choices"][0]["message"]["content"] = "STALE_PREAMBLE"
    turn2_trunc = _chat_final_resp("partial_cut_off")
    turn2_trunc["choices"][0]["finish_reason"] = "length"
    resps_chat = iter([turn1, turn2_trunc])
    r_chat = run_openai_api(
        "Audit.", model="gpt-5.2", cwd=work, log_path=tmp_path / "fc_chat.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-p15key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(next(resps_chat)),
        sleep_fn=lambda _: None,
    )
    assert r_chat["rc"] == 1
    assert r_chat["stop_reason"] == "finish_reason:length"
    assert r_chat["final_text"] == ""

    # B. Chat Turn 1 emits preamble + tool call; Turn 2 returns clean stop with EMPTY content -> never leaks preamble
    turn1b = _chat_tool_resp("echo ok", call_id="c1b")
    turn1b["choices"][0]["message"]["content"] = "STALE_PREAMBLE"
    turn2_empty = _chat_final_resp("")
    resps_empty = iter([turn1b, turn2_empty])
    r_empty = run_openai_api(
        "Audit.", model="gpt-5.2", cwd=work, log_path=tmp_path / "fc_empty.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-p15key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(next(resps_empty)),
        sleep_fn=lambda _: None,
    )
    assert r_empty["rc"] == 0 and r_empty["final_text"] == ""

    # C. Responses API status="incomplete" fails closed with rc=1 and empty final_text
    resp_inc = {
        "id": "resp_inc",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "truncated"}]}],
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    r_inc = run_openai_api(
        "Audit.", model="gpt-5.2", cwd=work, log_path=tmp_path / "fc_resp.jsonl",
        api_style="responses", extra_env={"OPENAI_API_KEY": "sk-proj-p15key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(resp_inc),
        sleep_fn=lambda _: None,
    )
    assert r_inc["rc"] == 1
    assert r_inc["stop_reason"] == "incomplete:max_output_tokens"
    assert r_inc["final_text"] == ""


def test_p1_6_chat_to_responses_endpoint_fallback_before_model_fallback(tmp_path: Path) -> None:
    """P1-6: 404 saying model requires /v1/responses switches endpoint on SAME model BEFORE trying fallback_model."""
    work = tmp_path / "ep_work"
    work.mkdir()
    seen: list[tuple[str, str]] = []

    outcomes: list[Any] = [
        _http_error(404, {"error": {"message": "This model is only supported in v1/responses and not in v1/chat/completions."}}),
        _FakeHTTPResponse({
            "id": "resp_ok",
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "same_model_ok"}]}],
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }),
    ]

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        seen.append((req.full_url, body["model"]))
        nxt = outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    res = run_openai_api(
        "Say ok.",
        model="gpt-custom-responses-only",
        fallback_model="gpt-5.2-mini",
        cwd=work,
        log_path=tmp_path / "ep.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-p16key1234567890"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )
    assert res["rc"] == 0
    assert res["model"] == "gpt-custom-responses-only"
    assert res["fallback_triggered"] is False
    assert res["final_text"] == "same_model_ok"
    assert seen == [
        ("https://api.openai.com/v1/chat/completions", "gpt-custom-responses-only"),
        ("https://api.openai.com/v1/responses", "gpt-custom-responses-only"),
    ]


def test_p1_7_budget_guard_on_final_turn_over_cap(tmp_path: Path) -> None:
    """P1-7: Even a final no-tool-call response exceeding max_budget_usd fails closed (and critic gets max_budget_usd)."""
    work = tmp_path / "bud_final"
    work.mkdir()
    # 100k input + 10k output on gpt-5.2 = $0.40 > $0.20 max_budget_usd
    r_over = run_openai_api(
        "Answer.",
        model="gpt-5.2",
        cwd=work,
        log_path=tmp_path / "bud_over.jsonl",
        max_budget_usd=0.20,
        extra_env={"OPENAI_API_KEY": "sk-proj-p17key1234567890"},
        urlopen_fn=lambda req, timeout=0.0: _FakeHTTPResponse(
            _chat_final_resp("expensive_answer", prompt_tokens=100_000, cached_tokens=0, completion_tokens=10_000)
        ),
        sleep_fn=lambda _: None,
    )
    assert r_over["rc"] == 1
    assert r_over["stop_reason"] == "max_budget_exceeded"
    assert r_over["final_text"] == ""
    assert r_over["cost_usd"] == pytest.approx(0.4, abs=1e-4)


def test_p1_8_cli_rejects_openai_api_on_non_v5_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-8: v3.cli rejects --builder openai_api and --critic openai_api whenever --pipeline != v5."""
    instr = tmp_path / "instr.md"
    instr.write_text("test\n", encoding="utf-8")
    monkeypatch.setattr(v3_cli, "load_dotenv_files", lambda _files=None: [])

    for extra_args in (
        ["--instruction-file", str(instr), "--builder", "openai_api"],
        ["--pipeline", "v4", "--instruction-file", str(instr), "--critic", "openai_api"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            v3_cli.main(extra_args)
        assert excinfo.value.code == 2
        err_txt = capsys.readouterr().err
        assert "openai_api" in err_txt and "--pipeline v5" in err_txt


def test_openai_api_zone_a_py310_and_zero_domain_literals() -> None:
    """v3/adapters/openai_api.py obeys strict Zone-A ceilings, Py3.10 AST, and zero domain literals."""
    from tests.test_arch_complexity_budgets import NEW_FILE_CEILINGS, measure_source_metrics

    rel = "v3/adapters/openai_api.py"
    src = (REPO_ROOT / rel).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel, feature_version=(3, 10))
    assert "from __future__ import annotations" in src
    forbidden_domain = re.compile(
        r"\b(?:polio|measles|covid|sars-cov|tuberculosis|malaria|dengue|hiv|hpv|ebola|cholera|"
        r"pakistan|afghanistan|england|wales|colombia|india|nigeria|ethiopia|brazil)\b",
        re.I,
    )
    assert forbidden_domain.search(src) is None
    m = measure_source_metrics(src, filename=rel, tree=tree)
    for k, ceil_v in NEW_FILE_CEILINGS.items():
        assert m[k] <= ceil_v, f"{rel}: {k}={m[k]} > {ceil_v}"
