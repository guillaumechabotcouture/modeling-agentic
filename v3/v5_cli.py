"""Layer-6 opt-in Option II+ v5 CLI adapter.

Wires `--pipeline v5` from `v3.cli` (`python -m v3.cli --pipeline v5 ...`) to optional
Stage-1 live acquisition / host sealing (`v3.v5_stage1`), `V5Workflow`, the real
`v3.adapters.{claude_cli,codex_cli,openai_api}` adapters, and optional DMB output
export (`v3.v5_dmb_export`). Zero domain literals; zero `v3._verifier.*` imports.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any, Mapping

import yaml

from v3.error_codes import StudyVerdict
from v3.lib.research_builder import ReadOnlyMutationError, advisory_log_root, safe_log_slug
from v3.schema import SchemaError
from v3.v5_dmb_export import export_v5_to_dmb
from v3.v5_spec import V5StudySpec, load_v5_study_bundle, load_v5_study_spec, parse_policy_thresholds
from v3.v5_stage1 import resolve_or_acquire_v5_spec

__all__ = [
    "V5StudySpec",
    "add_v5_cli_args",
    "extract_critic_closure_json",
    "extract_critic_findings_json",
    "load_v5_study_bundle",
    "load_v5_study_spec",
    "make_cli_agents",
    "parse_policy_thresholds",
    "provider_family",
    "run_v5_from_cli_args",
]

_PROVIDER_FAMILIES = {
    "claude": "anthropic", "anthropic": "anthropic",
    "codex": "openai", "openai": "openai", "openai_api": "openai",
    "gemini": "google", "google": "google",
}
_FULL_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(\[.*\])\s*```\s*$", re.S | re.I)
_FULL_OBJ_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(\{.*\})\s*```\s*$", re.S | re.I)


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SchemaError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def provider_family(cli_name: str) -> str:
    """Map CLI adapter name to canonical model family for cross-family review enforcement."""
    key = str(cli_name or "").strip().lower()
    if not key:
        raise ValueError("Provider CLI name must be non-empty")
    return _PROVIDER_FAMILIES.get(key, key)


def _reject_json_const(tok: str) -> Any:
    raise SchemaError(f"Non-standard JSON constant forbidden: {tok!r}")


def _parse_finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise SchemaError(f"Non-finite JSON float forbidden: {raw!r}")
    return val


def _parse_strict_json(text: str, fence_re: re.Pattern[str], brackets: tuple[str, str], exp_t: type, label: str) -> Any:
    raw = str(text or "").strip()
    if not raw:
        raise SchemaError(f"{label} returned empty output; explicit JSON required")
    m = fence_re.match(raw)
    cand = m.group(1).strip() if m else raw
    if not (cand.startswith(brackets[0]) and cand.endswith(brackets[1])):
        raise SchemaError(f"{label} output must be ONLY valid JSON (no surrounding prose)")
    try:
        parsed = json.loads(
            cand, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_json_const, parse_float=_parse_finite_float
        )
    except SchemaError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise SchemaError(f"{label} JSON parse error: {exc}") from exc
    if not isinstance(parsed, exp_t):
        raise SchemaError(f"{label} output must be a {exp_t.__name__}, got {type(parsed).__name__}")
    return parsed


def extract_critic_findings_json(text: str) -> list[dict[str, Any]]:
    """Strictly parse a bare or full-response fenced JSON array of ReviewFinding dicts (fail-closed)."""
    parsed = _parse_strict_json(text, _FULL_FENCE_RE, ("[", "]"), list, "Critic")
    if any(not isinstance(item, dict) for item in parsed):
        raise SchemaError("Every critic_findings item must be a JSON object")
    return parsed


def extract_critic_closure_json(text: str) -> dict[str, Any]:
    """Strictly parse a bare or fenced JSON object `{"closures": [...], "new_findings": [...]}`."""
    parsed = _parse_strict_json(text, _FULL_OBJ_FENCE_RE, ("{", "}"), dict, "Critic closure")
    if set(parsed) != {"closures", "new_findings"}:
        raise SchemaError(f"Critic closure keys must be exact {{'closures', 'new_findings'}}, got {sorted(parsed)}")
    for key in ("closures", "new_findings"):
        seq = parsed[key]
        if not isinstance(seq, list) or any(not isinstance(item, dict) for item in seq):
            raise SchemaError(f"Critic closure '{key}' must be a JSON array of objects")
    return parsed


_CLI_PROVIDERS = {
    "claude": ("v3.adapters.claude_cli", "run_claude", "cfg_dir", ("max_budget_usd",)),
    "codex": ("v3.adapters.codex_cli", "run_codex", "codex_home", ("fallback_model",)),
    "openai_api": ("v3.adapters.openai_api", "run_openai_api", "cfg_dir", ("fallback_model", "max_budget_usd", "cancel_event")),
}


def _run_provider_cli(
    provider: str,
    prompt: str,
    *,
    model: str,
    cwd: Path,
    cfg_dir: Path,
    log_path: Path,
    opts: Mapping[str, Any],
) -> dict[str, Any]:
    if provider not in _CLI_PROVIDERS:
        raise ValueError(f"Unsupported CLI provider: {provider!r}")
    mod_name, fn_name, cfg_k, extra_ks = _CLI_PROVIDERS[provider]
    fn = getattr(__import__(mod_name, fromlist=[fn_name]), fn_name)
    kw = {cfg_k: cfg_dir, **{k: opts.get(k) for k in ("idle_timeout_s", "extra_env", *extra_ks)}}
    return fn(prompt, model=model, cwd=cwd, log_path=log_path, read_only=bool(opts.get("read_only", False)), **kw)


def _branch_omp_threads(parallel_branches: int) -> str:
    raw = os.environ.get("V5_BRANCH_OMP_THREADS", "").strip()
    return raw if (raw.isdigit() and int(raw) > 0) else str(max(2, (os.cpu_count() or 2) // max(1, int(parallel_branches))))


def _branch_env(tmp_root: Path, name: str, parallel_branches: int = 1) -> dict[str, str]:
    sub = tmp_root / name
    sub.mkdir(parents=True, exist_ok=True)
    return {
        **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(sub)),
        "OMP_NUM_THREADS": _branch_omp_threads(parallel_branches),
        **dict.fromkeys(("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "2"),
    }


def _watch_cancel_token(cancel_event, done_ev, token: str) -> None:
    from v3.adapters._proc import reap_tagged_processes_detailed

    while not done_ev.is_set():
        if cancel_event.wait(timeout=0.05):
            while not done_ev.is_set():
                reap_tagged_processes_detailed([token], grace_s=2.0)
                if done_ev.wait(timeout=0.2):
                    return
            return


def _run_cancellable_provider(
    prov: tuple[str, str],
    full_prompt: str,
    work_dir: Path,
    paths: tuple[Path, Path],
    opts: Mapping[str, Any],
    cancel_event: threading.Event | None,
    role_err: tuple[str, type[Exception]] = ("Builder", RuntimeError),
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        return {"rc": 143, "timed_out": False, "cancelled": True, "reap_quiesced": True}
    br_tok = f"v5br_{os.getpid()}_{secrets.token_hex(6)}"
    env_map = {**dict(opts.get("extra_env") or {}), "_V5_BRANCH_TOKEN": br_tok, "_V3_RUN_PROC_TOKEN": br_tok}
    run_opts = {**opts, "extra_env": env_map, "cancel_event": cancel_event}
    cfg_dir, log_path = paths
    done_ev = threading.Event()
    watcher = None
    if cancel_event is not None:
        watcher = threading.Thread(
            target=_watch_cancel_token, args=(cancel_event, done_ev, br_tok), daemon=True, name="v5_cancel_reaper"
        )
        watcher.start()
    try:
        res = _run_provider_cli(
            prov[0], full_prompt, model=prov[1], cwd=work_dir, cfg_dir=cfg_dir, log_path=log_path, opts=run_opts
        )
    finally:
        done_ev.set()
        if watcher is not None:
            watcher.join(timeout=0.5)
    if res.get("read_only_mutations"):
        raise ReadOnlyMutationError(f"Read-only {role_err[0]} mutated workspace files: {res['read_only_mutations'][:5]}")
    if cancel_event is not None and cancel_event.is_set():
        from v3.adapters._proc import reap_tagged_processes_detailed

        rr = reap_tagged_processes_detailed([br_tok], grace_s=2.0)
        ok_q = bool(rr.get("quiesced")) and bool(rr.get("inspection_ok"))
        return {**res, "cancelled": True, "reap_quiesced": ok_q}
    if int(res.get("rc", 1)) != 0 or bool(res.get("timed_out", False)):
        raise role_err[1](f"{role_err[0]} CLI failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})")
    return {**res, "reap_quiesced": True}


def _make_ro_runner(args: Any, instruction: str, state_dir: Path, log_dir: Path) -> Any:
    sessions_root, tmp_root = state_dir / "cli_sessions", state_dir / "tmp"

    def _ro(key: str, raw_tag: str, prompt: str, work_dir: Path, role: str, cancel_event: Any = None) -> dict[str, Any]:
        slug = safe_log_slug(raw_tag)
        sub = f"{key}_{slug}" if key == "advisory" else key
        tmp_dir = tmp_root / sub
        tmp_dir.mkdir(parents=True, exist_ok=True)
        lpath = (advisory_log_root(log_dir, state_dir, work_dir) if key == "advisory" else log_dir) / f"v5_{key}_{slug}.jsonl"
        lpath.parent.mkdir(parents=True, exist_ok=True)
        c_opts = {
            "read_only": True, "idle_timeout_s": args.idle_timeout,
            "max_budget_usd": getattr(args, "max_budget_usd", None),
            "fallback_model": getattr(args, "critic_fallback_model", None) or None,
            "extra_env": dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp_dir)),
        }
        return _run_cancellable_provider(
            (args.critic, args.critic_model), f"{instruction}\n\n{prompt}", work_dir,
            (sessions_root / sub, lpath), c_opts, cancel_event, (role, SchemaError),
        )

    return _ro


def _wrap_harness_builder(args: Any, raw_builder: Any, ro_fn: Any, par_n: int) -> Any:
    harness = str(getattr(args, "v5_builder_harness", "plain") or "plain")
    if harness == "plain":
        return raw_builder
    from v3.lib.research_builder import wrap_builder_fn

    return wrap_builder_fn(
        raw_builder, harness=harness, parallel_branches=par_n,
        advisory_fn=lambda p, wd, t, *, cancel_event=None: ro_fn("advisory", t, p, wd, "Advisory", cancel_event),
    )


def make_cli_agents(args: Any, instruction: str, log_dir: Path, state_dir: Path) -> tuple[Any, Any, Any, Any]:
    """Build real subprocess CLI builder, critic, publisher, and critic-closure callbacks with isolated env."""
    log_dir.mkdir(parents=True, exist_ok=True)
    sessions_root, tmp_root = state_dir / "cli_sessions", state_dir / "tmp"
    par_n = max(1, int(getattr(args, "v5_parallel_branches", 1) or 1))
    b_base = {"read_only": False, "idle_timeout_s": args.idle_timeout, "max_budget_usd": args.max_budget_usd}
    ro_fn = _make_ro_runner(args, instruction, state_dir, log_dir)

    def _raw_builder(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        safe_tag, base = safe_log_slug(tag), safe_log_slug(tag.split(":", 1)[0])
        paths = (sessions_root / f"builder_{base}", log_dir / f"v5_builder_{safe_tag}.jsonl")
        opts = {**b_base, "extra_env": _branch_env(tmp_root, f"builder_{base}", parallel_branches=par_n)}
        return _run_cancellable_provider(
            (args.builder, args.builder_model), f"{instruction}\n\n{prompt}", work_dir, paths, opts, cancel_event
        )

    builder_fn = _wrap_harness_builder(args, _raw_builder, ro_fn, par_n)

    def critic_fn(prompt: str, work_dir: Path, committed_digest: str) -> list[dict[str, Any]]:
        return extract_critic_findings_json(str(ro_fn("critic", committed_digest, prompt, work_dir, "Critic").get("final_text", "")))

    def critic_closure_fn(prompt: str, work_dir: Path, committed_digest: str) -> dict[str, Any]:
        raw = ro_fn("critic_closure", committed_digest, prompt, work_dir, "CriticClosure").get("final_text", "")
        return extract_critic_closure_json(str(raw))

    def publisher_fn(prompt: str, work_dir: Path) -> dict[str, Any]:
        opts = {**b_base, "extra_env": _branch_env(tmp_root, "publisher", parallel_branches=1)}
        return _run_cancellable_provider(
            (args.builder, args.builder_model), f"{instruction}\n\n{prompt}", work_dir,
            (sessions_root / "publisher", log_dir / "v5_publisher.jsonl"), opts, None, ("Publisher", RuntimeError),
        )

    return builder_fn, critic_fn, publisher_fn, critic_closure_fn


_V5_CLI_FLAGS: tuple[tuple[str, Any, Any, str], ...] = (
    ("--pipeline", ["v4", "v5"], "v4", "Execution pipeline: v4 (default) or Option II+ v5"),
    ("--v5-parallel-branches", int, 1, "Concurrent Stage-2a branches in --pipeline v5 (1..3)"),
    ("--v5-spec", Path, None, "YAML/JSON evaluation spec for --pipeline v5 (omit for Stage-1)"),
    ("--v5-vault-dir", Path, None, "Isolated holdout vault directory for --pipeline v5"),
    ("--v5-branch-deadline", float, None, "Hard Stage-2a branch deadline in seconds"),
    ("--v5-post-unlock-grace", float, None, "Grace window (s) for siblings after first unlock"),
    ("--v5-max-critic-repairs", int, None, "Bounded pre-holdout critic repair rounds"),
    ("--v5-critic-repair-deadline", float, None, "Hard critic-repair deadline in seconds"),
    ("--v5-dmb-export", "store_true", False, "Export DMB verifier outputs after V5Workflow"),
    ("--v5-builder-harness", ["plain", "quickstart", "research_loop", "research_loop_check"], "plain", "Zone-B builder harness"),
)


def add_v5_cli_args(ap: argparse.ArgumentParser) -> None:
    """Register opt-in Option II+ v5 flags on the main CLI ArgumentParser."""
    for flag, spec, default, help_s in _V5_CLI_FLAGS:
        k = "action" if spec == "store_true" else ("choices" if isinstance(spec, list) else "type")
        ap.add_argument(flag, **{k: spec, "default": default, "help": help_s})


def _check_v5_unsupported_flags(args: Any, ap: argparse.ArgumentParser) -> None:
    bad = [
        f"--{name.replace('_', '-')}"
        for name in ("stop_after", "resume_from", "pre_access_holdout_seal", "intervention_contract", "disable_holdout_seal")
        if getattr(args, name, None)
    ]
    if bad:
        ap.error(f"--pipeline v5 does not support legacy v4 flag(s): {', '.join(bad)}")


def _resolve_v5_dirs(args: Any) -> tuple[Path, Path, Path, Path]:
    def _res(raw: Any, fallback: Path) -> Path:
        return Path(raw).expanduser().resolve() if raw else fallback

    app_dir = Path(args.app_dir).expanduser().resolve()
    return (
        app_dir,
        _res(args.log_dir, app_dir / "v3_logs"),
        _res(args.state_dir, app_dir.with_name(f"{app_dir.name}_v5_state")),
        _res(args.v5_vault_dir, app_dir.with_name(f"{app_dir.name}_v5_vault")),
    )


def _make_workflow_config(
    args: Any,
    spec: V5StudySpec,
    dirs: tuple[Path, Path, Path],
    is_deep: bool,
) -> Any:
    from v3.v5_workflow import V5WorkflowConfig

    app_dir, state_dir, vault_dir = dirs

    def _opt(attr: str, fallback: Any) -> Any:
        return fallback if (val := getattr(args, attr, None)) is None else val

    spec_cr = 1 if spec.max_critic_repair_rounds is None else spec.max_critic_repair_rounds
    return V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=spec.stage2a_config, holdout_config=spec.holdout_config,
        max_repair_rounds=int(getattr(args, "max_cal_repairs", 2)), parallel_branches=int(args.v5_parallel_branches),
        builder_family=provider_family(args.builder), critic_family=provider_family(args.critic), is_deep=is_deep,
        max_critic_repair_rounds=int(_opt("v5_max_critic_repairs", spec_cr)),
        branch_deadline_s=_opt("v5_branch_deadline", spec.branch_deadline_s),
        post_unlock_grace_s=_opt("v5_post_unlock_grace", spec.post_unlock_grace_s),
        critic_repair_deadline_s=_opt("v5_critic_repair_deadline", spec.critic_repair_deadline_s),
    )


def run_v5_from_cli_args(args: Any, ap: argparse.ArgumentParser, instruction: str | None = None) -> int:
    """Validate CLI args, run optional Stage-1 sealing, execute V5Workflow, export DMB if set, return rc."""
    _check_v5_unsupported_flags(args, ap)
    if not (1 <= int(args.v5_parallel_branches) <= 3):
        ap.error("--v5-parallel-branches must be in 1..3")
    instr = instruction if instruction is not None else Path(args.instruction_file).expanduser().read_text(encoding="utf-8").strip()
    app_dir, log_dir, state_dir, vault_dir = _resolve_v5_dirs(args)
    is_deep = str(getattr(args, "mode", "standard")).lower() == "deep"
    try:
        spec_path = resolve_or_acquire_v5_spec(args, instr, (app_dir, log_dir, state_dir, vault_dir))
        spec = load_v5_study_bundle(
            spec_path, app_dir=app_dir, state_dir=state_dir,
            is_deep=is_deep, timeout_s=int(getattr(args, "repro_timeout", 180)),
        )
    except (SchemaError, ValueError, OSError, yaml.YAMLError) as exc:
        ap.error(f"--v5-spec invalid: {exc}")
    for d in (app_dir, state_dir, vault_dir):
        d.mkdir(parents=True, exist_ok=True)
    from v3.v5_workflow import V5Workflow, WorkflowState

    builder_fn, critic_fn, publisher_fn, critic_closure_fn = (*make_cli_agents(args, instr, log_dir, state_dir), None)[:4]
    wf_cfg = _make_workflow_config(args, spec, (app_dir, state_dir, vault_dir), is_deep)
    res = V5Workflow(
        wf_cfg, builder_fn=builder_fn, critic_fn=critic_fn, publisher_fn=publisher_fn,
        critic_closure_fn=critic_closure_fn, policy=spec.policy,
    ).run()
    dmb_info = export_v5_to_dmb(app_dir, state_dir, workflow_receipt=res.to_dict()) if getattr(args, "v5_dmb_export", False) else None
    exp_note = f" dmb_export={dmb_info['answer_json']}" if dmb_info else ""
    print(
        f"[v5] state={res.final_state.value} verdict={res.decision.verdict.value} "
        f"branch={res.winning_branch} host_numbers={res.host_numbers_path}{exp_note}",
        flush=True,
    )
    ok = res.final_state == WorkflowState.PUBLISHED and res.decision.verdict in (StudyVerdict.CERTIFIED, StudyVerdict.SCOPED)
    return 0 if (ok or bool(getattr(args, "allow_unverified_exit0", False))) else 1
