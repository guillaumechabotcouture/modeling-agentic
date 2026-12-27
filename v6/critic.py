"""Adversarial executable-test critic (direct OpenAI API, isolated disposable AssertionError filter)."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable

from v6.vault import (
    VaultError, _reject_symlink, copy_validated_tree, load_json_dict, offline_env, run_bounded_py, write_json,
)

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_RESP_URL = "https://api.openai.com/v1/responses"
MAX_TESTS = 5
OUTCOME_TAG = "__V6_CRITIC_OUTCOME__:"
_RUNNER_WRAPPER = (
    "import pathlib, sys, traceback\n"
    "try:\n"
    "    exec(compile(pathlib.Path(sys.argv[1]).read_text('utf-8'), sys.argv[1], 'exec'), {'__name__': '__main__'})\n"
    "except AssertionError:\n"
    f"    traceback.print_exc(); print('{OUTCOME_TAG}assertion_error', file=sys.stderr); sys.exit(2)\n"
    "except BaseException:\n"
    f"    traceback.print_exc(); print('{OUTCOME_TAG}other_error', file=sys.stderr); sys.exit(3)\n"
)


def _read_trunc(path: Path, root: Path, limit: int = 12_000) -> str:
    try:
        res = _reject_symlink(path, root)
    except VaultError:
        return ""
    if not res.is_file():
        return ""
    txt = res.read_text(encoding="utf-8", errors="replace")
    return txt if len(txt) <= limit else txt[:limit] + "\n... [truncated]"


def build_critic_prompt(instruction: str, app_dir: Path, *, max_tests: int = MAX_TESTS) -> str:
    """Compile visible code & pre-unlock outputs for the critic (never includes vault)."""
    sections = [
        "You are an independent, ruthless computational-modeling scientific critic.",
        "Audit the model code and staged outputs below for **material scientific, mathematical, or data bugs** "
        "(e.g., holdout bypassing the simulation engine, non-absorbing fractional compartments, inverted signs, "
        "conservation/CI/unit violations, uncalibrated or hardcoded claims contradicting code, degenerate zero-signal arms).",
        "Return STRICT JSON ONLY with schema: "
        '{"tests": [{"id": "short_snake_id", "affects": "metric_or_file", "why": "<=30 words", "test_source": "valid Python script"}]}.',
        f"Emit AT MOST {max_tests} tests. Every `test_source` MUST be a self-contained Python script runnable offline "
        "from workspace root using stdlib + numpy/scipy/pandas/yaml + `model/` modules. Execute checks at top level "
        "(call any helper functions explicitly) so the script FAILS with `AssertionError` on the current bug and PASSES "
        "once fixed. Do NOT emit style/prose nitpicks or network-dependent tests.",
        "## Task Instruction\n" + instruction[:8000],
    ]
    model_dir = app_dir / "model"
    if model_dir.is_dir() and not model_dir.is_symlink():
        for pyf in sorted(model_dir.rglob("*.py"))[:10]:
            if txt := _read_trunc(pyf, app_dir, 12_000):
                sections.append(f"## File: `{pyf.relative_to(app_dir).as_posix()}`\n```python\n{txt}\n```")
    for rel in (
        "output/calibration.json", "output/calibration_fit.csv", "output/forecast.csv",
        "policy/scenarios.csv", "output/scenarios.csv", "output/answer.json", "output/report.md",
    ):
        if txt := _read_trunc(app_dir / rel, app_dir, 8_000):
            sections.append(f"## File: `{rel}`\n```\n{txt}\n```")
    return "\n\n".join(sections)


def _http_post_json(url: str, payload: dict[str, Any], api_key: str, timeout_s: int) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_candidates(raw: str, max_tests: int) -> list[dict[str, str]]:
    s = re.sub(r"\s*```$", "", re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw.strip()))
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("Critic response contained no JSON object")
    doc = json.loads(s[start : end + 1])
    if not isinstance(doc, dict):
        raise ValueError("Critic JSON root must be an object")
    cleaned, seen_ids = [], set()
    for idx, item in enumerate((doc.get("tests") if isinstance(doc.get("tests"), list) else [])[:max_tests]):
        if not isinstance(item, dict):
            continue
        src = str(item.get("test_source") or "").strip()
        if not src or ("assert" not in src and "AssertionError" not in src):
            continue
        base_id = re.sub(r"[^a-z0-9_]+", "_", str(item.get("id") or f"critic_{idx+1}").lower()).strip("_") or f"critic_{idx+1}"
        tid = base_id if base_id not in seen_ids else f"{base_id}_{idx+1}"
        seen_ids.add(tid)
        cleaned.append({
            "id": tid, "affects": str(item.get("affects") or "model")[:120],
            "why": str(item.get("why") or "")[:300], "test_source": src,
        })
    return cleaned


def call_critic_api(
    prompt: str, *, model: str = "gpt-6.2-sol-healthcare", fallback_model: str = "gpt-6.3-astra",
    api_key: str | None = None, timeout_s: int = 240, max_tests: int = MAX_TESTS,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Request up to max_tests executable Python assertion tests via Chat -> Responses fallback."""
    key = os.environ.get("OPENAI_API_KEY", "").strip() if api_key is None else api_key.strip()
    if not key:
        return [], {"status": "unavailable", "reason": "missing_openai_api_key"}
    last_err = ""
    for mdl in [m for m in (model, fallback_model) if m]:
        for ep in ("chat", "responses"):
            try:
                if ep == "chat":
                    body = _http_post_json(
                        OPENAI_CHAT_URL,
                        {"model": mdl, "messages": [{"role": "user", "content": prompt}],
                         "max_completion_tokens": 8192, "response_format": {"type": "json_object"}},
                        key, timeout_s,
                    )
                    text = str(body["choices"][0]["message"]["content"] or "")
                else:
                    body = _http_post_json(OPENAI_RESP_URL, {"model": mdl, "input": prompt, "max_output_tokens": 8192}, key, timeout_s)
                    text = str(body.get("output_text") or "\n".join(
                        c.get("text", "") for it in (body.get("output") or []) for c in (it.get("content") or []) if isinstance(c, dict)
                    ))
                cleaned = _parse_candidates(text, max_tests)
                return cleaned, {"status": "ok", "model": mdl, "endpoint": ep, "n_proposed": len(cleaned)}
            except Exception as exc:
                last_err = f"{mdl}/{ep}: {exc}"
    return [], {"status": "unavailable", "reason": last_err[:300]}


def _run_test_in_copy(test_source: str, app_dir: Path, data_dir_rel: str, timeout_s: int = 60) -> tuple[str, str]:
    """Execute one critic script offline inside a disposable validated copy with PG cleanup."""
    with tempfile.TemporaryDirectory(prefix="v6_critic_") as td:
        td_p, tmp_app = Path(td), Path(td) / "app"
        try:
            copy_validated_tree(app_dir, tmp_app)
        except Exception as exc:
            return "other_error", f"workspace copy error: {exc}"
        test_file, runner_file = td_p / "critic_case.py", td_p / "critic_runner.py"
        test_file.write_text(test_source + "\n", encoding="utf-8")
        runner_file.write_text(_RUNNER_WRAPPER, encoding="utf-8")
        env = offline_env(td_p, tmp_app / data_dir_rel, tmp_app / "output", {"PYTHONPATH": str(tmp_app)})
        rc, out, err, timed_out = run_bounded_py(
            [sys.executable, "-s", str(runner_file), str(test_file)], tmp_app, env, timeout_s,
        )
        if timed_out:
            return "timeout", f"timed out after {timeout_s}s"
        combined = (err + "\n" + out).strip()
        if rc == 0:
            return "passed", combined[-400:]
        err_lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
        if rc == 2 and err_lines and err_lines[-1] == f"{OUTCOME_TAG}assertion_error":
            return "assertion_error", "\n".join(err_lines[:-1])[-600:]
        return "other_error", combined[-400:]


def filter_executable_tests(
    candidates: list[dict[str, str]], app_dir: Path, tests_dir: Path, *,
    data_dir_rel: str = "data_collected", timeout_s: int = 60, max_tests: int = MAX_TESTS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep ONLY candidate tests that reproducibly fail twice with AssertionError in clean copies."""
    ws_tests = app_dir / ".critic_tests"
    for d in (tests_dir, ws_tests):
        if d.exists():
            shutil.rmtree(d)
    tests_dir.mkdir(parents=True, exist_ok=True)
    accepted, dropped = [], []
    for idx, item in enumerate(candidates[:max_tests], 1):
        tid = item["id"]
        out1, tail1 = _run_test_in_copy(item["test_source"], app_dir, data_dir_rel, timeout_s=timeout_s)
        if out1 != "assertion_error":
            dropped.append({"id": tid, "reason": out1, "tail": tail1[:200]})
            continue
        out2, tail2 = _run_test_in_copy(item["test_source"], app_dir, data_dir_rel, timeout_s=timeout_s)
        if out2 != "assertion_error":
            dropped.append({"id": tid, "reason": f"non_deterministic:{out2}", "tail": tail2[:200]})
            continue
        fname = f"test_{idx:02d}_{tid}.py"
        ws_tests.mkdir(parents=True, exist_ok=True)
        for dst in (tests_dir / fname, ws_tests / fname):
            dst.write_text(item["test_source"] + "\n", encoding="utf-8")
        accepted.append({**item, "workspace_rel": f".critic_tests/{fname}", "failure_tail": tail1})
    return accepted, dropped


def rerun_original_tests(
    accepted_tests: list[dict[str, Any]], app_dir: Path, tests_dir: Path, *,
    data_dir_rel: str = "data_collected", timeout_s: int = 60,
) -> dict[str, Any]:
    """Rerun immutable host-memory test bytes in clean disposable copies and record critic_audit.json."""
    raw_reb, _ = load_json_dict(app_dir / "output" / "critic_rebuttals.json")
    rebuttals = {str(k): str(v) for k, v in (raw_reb or {}).items()}
    results: list[dict[str, Any]] = []
    for item in accepted_tests:
        tid = item["id"]
        outcome, tail = _run_test_in_copy(item["test_source"], app_dir, data_dir_rel, timeout_s=timeout_s)
        status = "fixed" if outcome == "passed" else ("disputed" if tid in rebuttals else "unresolved")
        results.append({
            "id": tid, "affects": item["affects"], "why": item["why"], "post_repair_outcome": outcome,
            "status": status, "rebuttal": rebuttals.get(tid, ""), "tail": tail[:300],
        })
    audit = {
        "n_accepted": len(accepted_tests), "n_fixed": sum(r["status"] == "fixed" for r in results),
        "n_disputed": sum(r["status"] == "disputed" for r in results),
        "n_unresolved": sum(r["status"] == "unresolved" for r in results), "results": results,
    }
    write_json(app_dir / "output" / "critic_audit.json", audit)
    return audit


def run_critic_pass(
    instruction: str, app_dir: Path, tests_dir: Path, *,
    data_dir_rel: str = "data_collected", model: str = "gpt-6.2-sol-healthcare",
    fallback_model: str = "gpt-6.3-astra",
    api_fn: Callable[[str], tuple[list[dict[str, str]], dict[str, Any]]] | None = None, timeout_s: int = 60,
) -> dict[str, Any]:
    prompt = build_critic_prompt(instruction, app_dir)
    candidates, meta = api_fn(prompt) if api_fn is not None else call_critic_api(
        prompt, model=model, fallback_model=fallback_model,
    )
    accepted, dropped = filter_executable_tests(
        candidates, app_dir, tests_dir, data_dir_rel=data_dir_rel, timeout_s=timeout_s,
    )
    return {"meta": meta, "accepted": accepted, "dropped": dropped}
