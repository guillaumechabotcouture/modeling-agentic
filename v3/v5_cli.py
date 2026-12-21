"""Layer-6 opt-in Option II+ v5 CLI adapter.

Wires `--pipeline v5` from `v3.cli` (`python -m v3.cli --pipeline v5 ...`) to optional
Stage-1 live acquisition / host sealing (`v3.v5_stage1`), `V5Workflow`, the real
`v3.adapters.{claude_cli,codex_cli,openai_api}` adapters, and optional DMB output
export (`v3.v5_dmb_export`). Zero domain literals; zero `v3._verifier.*` imports.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any, Mapping

import yaml

from v3.error_codes import StudyVerdict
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


def extract_critic_findings_json(text: str) -> list[dict[str, Any]]:
    """Strictly parse a bare or full-response fenced JSON array of ReviewFinding dicts (fail-closed)."""
    raw = str(text or "").strip()
    if not raw:
        raise SchemaError("Critic returned empty output; explicit JSON array (e.g. '[]') is required")
    m = _FULL_FENCE_RE.match(raw)
    candidate = m.group(1).strip() if m else raw
    if not (candidate.startswith("[") and candidate.endswith("]")):
        raise SchemaError("Critic output must be ONLY a valid JSON array (no surrounding prose)")
    try:
        parsed = json.loads(candidate, object_pairs_hook=_no_dup_pairs)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Critic JSON array parse error: {exc}") from exc
    if not isinstance(parsed, list):
        raise SchemaError(f"Critic output must be a JSON array, got {type(parsed).__name__}")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise SchemaError(f"critic_findings[{idx}] must be a JSON object, got {type(item).__name__}")
        out.append(item)
    return out


def extract_critic_closure_json(text: str) -> dict[str, Any]:
    """Strictly parse a bare or fenced JSON object `{"closures": [...], "new_findings": [...]}`."""
    raw = str(text or "").strip()
    if not raw:
        raise SchemaError("Critic closure returned empty output; explicit JSON object required")
    m = _FULL_OBJ_FENCE_RE.match(raw)
    candidate = m.group(1).strip() if m else raw
    if not (candidate.startswith("{") and candidate.endswith("}")):
        raise SchemaError("Critic closure output must be ONLY a valid JSON object (no surrounding prose)")
    try:
        parsed = json.loads(candidate, object_pairs_hook=_no_dup_pairs)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Critic closure JSON parse error: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SchemaError(f"Critic closure output must be a JSON object, got {type(parsed).__name__}")
    if set(parsed.keys()) != {"closures", "new_findings"}:
        raise SchemaError(f"Critic closure keys must be exact {{'closures', 'new_findings'}}, got {sorted(parsed)}")
    for key in ("closures", "new_findings"):
        seq = parsed[key]
        if not isinstance(seq, list) or any(not isinstance(item, dict) for item in seq):
            raise SchemaError(f"Critic closure '{key}' must be a JSON array of objects")
    return parsed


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
    common = {
        "model": model, "cwd": cwd, "log_path": log_path,
        "read_only": bool(opts.get("read_only", False)),
        "idle_timeout_s": opts.get("idle_timeout_s"), "extra_env": opts.get("extra_env"),
    }
    if provider == "claude":
        from v3.adapters.claude_cli import run_claude

        return run_claude(prompt, cfg_dir=cfg_dir, max_budget_usd=opts.get("max_budget_usd"), **common)
    if provider == "codex":
        from v3.adapters.codex_cli import run_codex

        return run_codex(prompt, codex_home=cfg_dir, fallback_model=opts.get("fallback_model"), **common)
    if provider == "openai_api":
        from v3.adapters.openai_api import run_openai_api

        return run_openai_api(
            prompt, cfg_dir=cfg_dir, fallback_model=opts.get("fallback_model"),
            max_budget_usd=opts.get("max_budget_usd"), cancel_event=opts.get("cancel_event"), **common,
        )
    raise ValueError(f"Unsupported CLI provider: {provider!r}")


def _sanitize_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_") or "run"


def _check_cli_ok(res: Mapping[str, Any], role: str, *, err_cls: type[Exception] = RuntimeError) -> None:
    if int(res.get("rc", 1)) != 0 or bool(res.get("timed_out", False)):
        raise err_cls(f"{role} CLI failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})")


def _branch_omp_threads(parallel_branches: int) -> str:
    raw = os.environ.get("V5_BRANCH_OMP_THREADS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return str(val)
        except ValueError:
            pass
    return str(max(2, (os.cpu_count() or 2) // max(1, int(parallel_branches))))


def _branch_env(tmp_root: Path, name: str, parallel_branches: int = 1) -> dict[str, str]:
    sub = tmp_root / name
    sub.mkdir(parents=True, exist_ok=True)
    td = str(sub)
    return {
        "TMPDIR": td,
        "TEMP": td,
        "TMP": td,
        "OMP_NUM_THREADS": _branch_omp_threads(parallel_branches),
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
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


def _run_cancellable_builder(args, full_prompt: str, work_dir: Path, paths, opts, cancel_event) -> dict[str, Any]:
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
            args.builder, full_prompt, model=args.builder_model, cwd=work_dir,
            cfg_dir=cfg_dir, log_path=log_path, opts=run_opts,
        )
    finally:
        done_ev.set()
        if watcher is not None:
            watcher.join(timeout=0.5)
    if cancel_event is not None and cancel_event.is_set():
        from v3.adapters._proc import reap_tagged_processes_detailed

        rr = reap_tagged_processes_detailed([br_tok], grace_s=2.0)
        ok_q = bool(rr.get("quiesced")) and bool(rr.get("inspection_ok"))
        return {**res, "cancelled": True, "reap_quiesced": ok_q}
    _check_cli_ok(res, "Builder")
    return {**res, "reap_quiesced": True}


def _run_ro_critic(
    args: Any,
    instruction: str,
    prompt: str,
    work_dir: Path,
    paths: tuple[Path, Path, Path],
    role: str,
) -> str:
    cfg_dir, log_path, tmp_dir = paths
    tmp_dir.mkdir(parents=True, exist_ok=True)
    td = str(tmp_dir)
    c_opts = {
        "read_only": True,
        "idle_timeout_s": args.idle_timeout,
        "max_budget_usd": getattr(args, "max_budget_usd", None),
        "fallback_model": getattr(args, "critic_fallback_model", None) or None,
        "extra_env": {"TMPDIR": td, "TEMP": td, "TMP": td},
    }
    res = _run_provider_cli(
        args.critic, f"{instruction}\n\n{prompt}", model=args.critic_model, cwd=work_dir,
        cfg_dir=cfg_dir, log_path=log_path, opts=c_opts,
    )
    _check_cli_ok(res, role, err_cls=SchemaError)
    if res.get("read_only_mutations"):
        raise SchemaError(f"Read-only critic mutated workspace files: {res['read_only_mutations'][:5]}")
    return str(res.get("final_text", ""))


def _run_publisher_cli(
    args: Any,
    full_prompt: str,
    work_dir: Path,
    paths: tuple[Path, Path, Path],
    b_base: Mapping[str, Any],
) -> dict[str, Any]:
    cfg_dir, log_path, tmp_root = paths
    res = _run_provider_cli(
        args.builder, full_prompt, model=args.builder_model, cwd=work_dir,
        cfg_dir=cfg_dir, log_path=log_path,
        opts={**b_base, "extra_env": _branch_env(tmp_root, "publisher", parallel_branches=1)},
    )
    _check_cli_ok(res, "Publisher")
    return res


def make_cli_agents(args: Any, instruction: str, log_dir: Path, state_dir: Path) -> tuple[Any, Any, Any, Any]:
    """Build real subprocess CLI builder, critic, publisher, and critic-closure callbacks with isolated env."""
    log_dir.mkdir(parents=True, exist_ok=True)
    sessions_root, tmp_root = state_dir / "cli_sessions", state_dir / "tmp"
    par_n = max(1, int(getattr(args, "v5_parallel_branches", 1) or 1))
    b_base = {"read_only": False, "idle_timeout_s": args.idle_timeout, "max_budget_usd": args.max_budget_usd}

    def builder_fn(
        prompt: str,
        work_dir: Path,
        tag: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        safe_tag, base = _sanitize_tag(tag), _sanitize_tag(tag.split(":", 1)[0])
        paths = (sessions_root / f"builder_{base}", log_dir / f"v5_builder_{safe_tag}.jsonl")
        opts = {**b_base, "extra_env": _branch_env(tmp_root, f"builder_{base}", parallel_branches=par_n)}
        return _run_cancellable_builder(args, f"{instruction}\n\n{prompt}", work_dir, paths, opts, cancel_event)

    def critic_fn(prompt: str, work_dir: Path, committed_digest: str) -> list[dict[str, Any]]:
        tag = committed_digest[:14].replace(":", "_")
        paths = (sessions_root / "critic", log_dir / f"v5_critic_{tag}.jsonl", tmp_root / "critic")
        return extract_critic_findings_json(_run_ro_critic(args, instruction, prompt, work_dir, paths, "Critic"))

    def critic_closure_fn(prompt: str, work_dir: Path, committed_digest: str) -> dict[str, Any]:
        tag = committed_digest[:14].replace(":", "_")
        paths = (sessions_root / "critic_closure", log_dir / f"v5_critic_closure_{tag}.jsonl", tmp_root / "critic_closure")
        return extract_critic_closure_json(_run_ro_critic(args, instruction, prompt, work_dir, paths, "CriticClosure"))

    def publisher_fn(prompt: str, work_dir: Path) -> dict[str, Any]:
        paths = (sessions_root / "publisher", log_dir / "v5_publisher.jsonl", tmp_root)
        return _run_publisher_cli(args, f"{instruction}\n\n{prompt}", work_dir, paths, b_base)

    return builder_fn, critic_fn, publisher_fn, critic_closure_fn


def add_v5_cli_args(ap: argparse.ArgumentParser) -> None:
    """Register opt-in Option II+ v5 flags on the main CLI ArgumentParser."""
    ap.add_argument("--pipeline", choices=["v4", "v5"], default="v4", help="Execution pipeline: v4 (default) or Option II+ v5")
    ap.add_argument("--v5-parallel-branches", type=int, default=1, help="Concurrent Stage-2a branches in --pipeline v5 (1..3)")
    ap.add_argument("--v5-spec", type=Path, default=None, help="YAML/JSON evaluation spec for --pipeline v5 (omit for Stage-1)")
    ap.add_argument("--v5-vault-dir", type=Path, default=None, help="Isolated holdout vault directory for --pipeline v5")
    ap.add_argument("--v5-branch-deadline", type=float, default=None, help="Hard Stage-2a branch deadline in seconds")
    ap.add_argument("--v5-post-unlock-grace", type=float, default=None, help="Grace window (s) for siblings after first unlock")
    ap.add_argument("--v5-max-critic-repairs", type=int, default=None, help="Bounded pre-holdout critic repair rounds")
    ap.add_argument("--v5-critic-repair-deadline", type=float, default=None, help="Hard critic-repair deadline in seconds")
    ap.add_argument("--v5-dmb-export", action="store_true", default=False, help="Export DMB verifier outputs after V5Workflow")


def _check_v5_unsupported_flags(args: Any, ap: argparse.ArgumentParser) -> None:
    unsupported = (
        ("--stop-after", getattr(args, "stop_after", None)),
        ("--resume-from", getattr(args, "resume_from", None)),
        ("--pre-access-holdout-seal", getattr(args, "pre_access_holdout_seal", None)),
        ("--intervention-contract", getattr(args, "intervention_contract", None)),
        ("--disable-holdout-seal", getattr(args, "disable_holdout_seal", False)),
    )
    bad = [flag for flag, val in unsupported if val]
    if bad:
        ap.error(f"--pipeline v5 does not support legacy v4 flag(s): {', '.join(bad)}")


def _resolve_v5_dirs(args: Any) -> tuple[Path, Path, Path, Path]:
    app_dir = Path(args.app_dir).expanduser().resolve()
    log_dir = Path(args.log_dir).expanduser().resolve() if args.log_dir else (app_dir / "v3_logs")
    state_dir = (
        Path(args.state_dir).expanduser().resolve()
        if args.state_dir is not None
        else app_dir.with_name(f"{app_dir.name}_v5_state")
    )
    vault_dir = (
        Path(args.v5_vault_dir).expanduser().resolve()
        if args.v5_vault_dir is not None
        else app_dir.with_name(f"{app_dir.name}_v5_vault")
    )
    return app_dir, log_dir, state_dir, vault_dir


def _make_workflow_config(
    args: Any,
    spec: V5StudySpec,
    dirs: tuple[Path, Path, Path],
    is_deep: bool,
) -> Any:
    from v3.v5_workflow import V5WorkflowConfig

    app_dir, state_dir, vault_dir = dirs
    cli_dl = getattr(args, "v5_branch_deadline", None)
    cli_gr = getattr(args, "v5_post_unlock_grace", None)
    cli_cr = getattr(args, "v5_max_critic_repairs", None)
    cli_cdl = getattr(args, "v5_critic_repair_deadline", None)
    spec_cr = spec.max_critic_repair_rounds if spec.max_critic_repair_rounds is not None else 1
    return V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=spec.stage2a_config, holdout_config=spec.holdout_config,
        max_repair_rounds=int(getattr(args, "max_cal_repairs", 2)), parallel_branches=int(args.v5_parallel_branches),
        builder_family=provider_family(args.builder), critic_family=provider_family(args.critic), is_deep=is_deep,
        max_critic_repair_rounds=int(cli_cr if cli_cr is not None else spec_cr),
        branch_deadline_s=cli_dl if cli_dl is not None else spec.branch_deadline_s,
        post_unlock_grace_s=cli_gr if cli_gr is not None else spec.post_unlock_grace_s,
        critic_repair_deadline_s=cli_cdl if cli_cdl is not None else spec.critic_repair_deadline_s,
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

    agents = make_cli_agents(args, instr, log_dir, state_dir)
    builder_fn, critic_fn, publisher_fn = agents[0], agents[1], agents[2]
    critic_closure_fn = agents[3] if len(agents) >= 4 else None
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
