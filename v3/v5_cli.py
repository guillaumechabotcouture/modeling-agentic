"""Layer-6 opt-in Option II+ v5 CLI adapter.

Wires `--pipeline v5` from `v3.cli` (`python -m v3.cli --pipeline v5 ...`) to optional
Stage-1 live acquisition / host sealing (`v3.v5_stage1`), `V5Workflow`, the real
`v3.adapters.{claude_cli,codex_cli,openai_api}` adapters, and optional DMB output
export (`v3.v5_dmb_export`). Zero domain literals; zero `v3._verifier.*` imports.
"""
from __future__ import annotations

import argparse
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Mapping

import yaml

from v3.error_codes import StudyVerdict
from v3.host_cleanroom import write_text_atomic
from v3.lib.dmb_format import extract_export_spec_config, persist_export_spec_config
from v3.lib.research_builder import (
    ReadOnlyMutationError,
    add_v5_cli_args,
    advisory_log_root,
    branch_env,
    check_v5_unsupported_flags,
    extract_critic_closure_json,
    extract_critic_findings_json,
    provider_family,
    resolve_v5_dirs,
    resolve_v5_workflow_tuning,
    safe_log_slug,
)
from v3.lib.v5_audit_helpers import build_stage2a_forbidden_roots, log_has_successful_result, resolve_attempt_log_path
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
    if opts.get("timeout_s") is not None:
        kw["timeout_s"] = opts["timeout_s"]
    return fn(prompt, model=model, cwd=cwd, log_path=log_path, read_only=bool(opts.get("read_only", False)), **kw)


def _watch_cancel_token(cancel_event, done_ev, token: str) -> None:
    from v3.adapters._proc import reap_tagged_processes_detailed

    while not done_ev.is_set():
        if cancel_event.wait(timeout=0.05):
            while not done_ev.is_set():
                reap_tagged_processes_detailed([token], grace_s=2.0)
                if done_ev.wait(timeout=0.2):
                    return
            return


def _finalize_builder_result(
    res: Mapping[str, Any],
    br_tok: str,
    cancel_event: threading.Event | None,
    role_err: tuple[str, type[Exception]],
    log_path: Path | None = None,
) -> dict[str, Any]:
    if res.get("read_only_mutations"):
        raise ReadOnlyMutationError(f"Read-only {role_err[0]} mutated workspace files: {res['read_only_mutations'][:5]}")
    from v3.adapters._proc import reap_tagged_processes_detailed

    is_can = cancel_event is not None and cancel_event.is_set()
    rr = reap_tagged_processes_detailed([br_tok], grace_s=2.0 if is_can else 1.0)
    ok_q = bool(rr.get("quiesced")) and bool(rr.get("inspection_ok"))
    if is_can:
        return {**res, "cancelled": True, "reap_quiesced": ok_q}
    rc = int(res.get("rc", 1))
    timed_out = bool(res.get("timed_out", False))
    if rc != 0 or timed_out:
        eff_log = resolve_attempt_log_path(log_path, res)
        res_ok = bool(res["result_received"]) if "result_received" in res else log_has_successful_result(eff_log)
        has_ok = role_err[0] == "Builder" and not timed_out and ok_q and res_ok
        if has_ok:
            return {**res, "rc": 0, "orig_rc": rc, "slow_exit_salvaged": True, "reap_quiesced": ok_q}
        err = role_err[1](f"{role_err[0]} CLI failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})")
        setattr(err, "reap_quiesced", ok_q)
        raw_c = res.get("cost_usd") if res.get("cost_usd") is not None else res.get("est_cost_usd")
        setattr(err, "cost_usd", float(raw_c) if isinstance(raw_c, (int, float)) and not isinstance(raw_c, bool) else 0.0)
        raise err
    return {**res, "reap_quiesced": ok_q}


def _run_cancellable_builder(
    args_or_prov: Any,
    full_prompt: str,
    work_dir: Path,
    paths: tuple[Path, Path],
    opts: Mapping[str, Any],
    cancel_event: threading.Event | None,
    role_err: tuple[str, type[Exception]] = ("Builder", RuntimeError),
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        return {"rc": 143, "timed_out": False, "cancelled": True, "reap_quiesced": True}
    prov, model = args_or_prov if isinstance(args_or_prov, tuple) else (args_or_prov.builder, args_or_prov.builder_model)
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
        res = _run_provider_cli(prov, full_prompt, model=model, cwd=work_dir, cfg_dir=cfg_dir, log_path=log_path, opts=run_opts)
    except Exception as exc:
        from v3.adapters._proc import reap_tagged_processes_detailed

        rr = reap_tagged_processes_detailed([br_tok], grace_s=2.0)
        setattr(exc, "reap_quiesced", bool(rr.get("quiesced")) and bool(rr.get("inspection_ok")))
        raise
    finally:
        done_ev.set()
        if watcher is not None:
            watcher.join(timeout=0.5)
    return _finalize_builder_result(res, br_tok, cancel_event, role_err, log_path=log_path)


def _make_ro_runner(args: Any, instruction: str, state_dir: Path, log_dir: Path) -> Any:
    sessions_root, tmp_root = state_dir / "cli_sessions", state_dir / "tmp"

    def _ro(key: str, raw_tag: str, prompt: str, work_dir: Path, role: str, cancel_event: Any = None) -> dict[str, Any]:
        slug = safe_log_slug(raw_tag)
        is_aux = key not in ("critic", "critic_closure")
        sub = f"{key}_{slug}" if is_aux else key
        tmp_dir = tmp_root / sub
        tmp_dir.mkdir(parents=True, exist_ok=True)
        lpath = (advisory_log_root(log_dir, state_dir, work_dir) if is_aux else log_dir) / f"v5_{key}_{slug}.jsonl"
        lpath.parent.mkdir(parents=True, exist_ok=True)
        c_opts = {
            "read_only": True, "idle_timeout_s": args.idle_timeout,
            "max_budget_usd": getattr(args, "max_budget_usd", None),
            "fallback_model": getattr(args, "critic_fallback_model", None) or None,
            "extra_env": dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp_dir)),
        }
        return _run_cancellable_builder(
            (args.critic, args.critic_model), f"{instruction}\n\n{prompt}", work_dir,
            (sessions_root / sub, lpath), c_opts, cancel_event, (role, SchemaError),
        )

    return _ro


def _make_sprint_evals(
    spec: Any, state_dir: Path, vault_dir: Path | None, app_dir: Path | None = None
) -> tuple[Any, Any]:
    import dataclasses
    from v3.host_runner import evaluate_stage2a_bundle

    s2a_base = getattr(spec, "stage2a_config", None) if spec is not None else None
    if s2a_base is None or not dataclasses.is_dataclass(s2a_base):
        return None, None
    h_csv = getattr(getattr(spec, "holdout_config", None), "holdout_csv_path", None)
    base_forb, roll_forb = build_stage2a_forbidden_roots(
        getattr(s2a_base, "forbidden_roots", ()) or (),
        getattr(s2a_base, "rolling_forbidden_roots", ()) or (),
        vault_dir=vault_dir, state_dir=state_dir, holdout_csv=h_csv, app_dir=app_dir,
    )
    pol = getattr(spec, "policy", None)
    t_cfg = dataclasses.replace(
        s2a_base, obs_rolling_df=None, fold_key=None, require_fold_posterior=False, forbidden_roots=base_forb
    )
    has_roll = getattr(s2a_base, "obs_rolling_df", None) is not None
    r_cfg = dataclasses.replace(s2a_base, forbidden_roots=base_forb, rolling_forbidden_roots=roll_forb) if has_roll else None
    return (
        lambda wd: evaluate_stage2a_bundle(wd, t_cfg, policy=pol),
        (lambda wd: evaluate_stage2a_bundle(wd, r_cfg, policy=pol)) if r_cfg is not None else None,
    )


def _make_sprint_llm(args: Any, state_dir: Path) -> Any:
    if str(getattr(args, "v5_sprint_evaluator", "none") or "none").strip().lower() != "llm":
        return None
    from v3.adapters.openai_api import run_openai_api

    ro_cwd = state_dir / "sprints" / "_eval_ro_cwd"
    ro_cwd.mkdir(parents=True, exist_ok=True)

    def _eval_llm(
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        log_path: Path | None,
        cancel_event: Any = None,
        max_budget_usd: float | None = None,
    ) -> dict[str, Any]:
        cap = 0.50 if max_budget_usd is None else min(0.50, max(0.01, float(max_budget_usd)))
        return run_openai_api(
            user_prompt,
            model=str(getattr(args, "critic_model", "") or ""),
            fallback_model=getattr(args, "critic_fallback_model", None) or None,
            cwd=ro_cwd,
            log_path=log_path or (state_dir / "sprints" / "evaluator.jsonl"),
            read_only=True, enable_tools=False, max_turns=1, response_format=schema,
            system_prompt=system_prompt,
            idle_timeout_s=min(float(getattr(args, "idle_timeout", 180) or 180), 180.0),
            max_budget_usd=cap, cancel_event=cancel_event,
        )

    return _eval_llm


def _wrap_harness_builder(
    args: Any,
    raw_builder: Any,
    par_n: int,
    state_dir: Path,
    *,
    spec: Any = None,
    vault_dir: Path | None = None,
    app_dir: Path | None = None,
) -> Any:
    harness = str(getattr(args, "v5_builder_harness", "plain") or "plain").strip().lower()
    if harness == "plain":
        return raw_builder
    if harness == "sprint":
        from v3.lib.sprint_coordinator import build_sprint_config, wrap_sprint_builder

        t_eval, r_eval = _make_sprint_evals(spec, state_dir, vault_dir, app_dir=app_dir)
        scfg = build_sprint_config(args, spec, state_dir=state_dir, parallel_branches=par_n)
        return wrap_sprint_builder(
            raw_builder, config=scfg, train_eval_fn=t_eval, rolling_eval_fn=r_eval,
            evaluator_llm_fn=_make_sprint_llm(args, state_dir),
        )
    from v3.lib.research_builder import wrap_builder_fn

    return wrap_builder_fn(raw_builder, harness=harness, parallel_branches=par_n)


def _make_raw_builder(
    args: Any, instruction: str, log_dir: Path, state_dir: Path, b_base: Mapping[str, Any], par_n: int
) -> Any:
    sessions_root, tmp_root = state_dir / "cli_sessions", state_dir / "tmp"

    def _raw_builder(
        prompt: str,
        work_dir: Path,
        tag: str,
        *,
        cancel_event: Any = None,
        max_budget_usd: float | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        safe_tag, base = safe_log_slug(tag), safe_log_slug(tag.split(":", 1)[0])
        cap = b_base["max_budget_usd"]
        if max_budget_usd is not None:
            cap = float(max_budget_usd) if cap is None else min(float(cap), float(max_budget_usd))
        opts = {
            **b_base,
            "max_budget_usd": cap,
            "timeout_s": timeout_s,
            "extra_env": branch_env(tmp_root, f"builder_{base}", parallel_branches=par_n),
        }
        return _run_cancellable_builder(
            args, f"{instruction}\n\n{prompt}", work_dir,
            (sessions_root / f"builder_{base}", log_dir / f"v5_builder_{safe_tag}.jsonl"), opts, cancel_event,
        )

    return _raw_builder


def make_cli_agents(
    args: Any,
    instruction: str,
    log_dir: Path,
    state_dir: Path,
    *,
    spec: Any = None,
    vault_dir: Path | None = None,
    app_dir: Path | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Build real subprocess CLI builder, critic, publisher, and critic-closure callbacks with isolated env."""
    log_dir.mkdir(parents=True, exist_ok=True)
    sessions_root, tmp_root = state_dir / "cli_sessions", state_dir / "tmp"
    par_n = max(1, int(getattr(args, "v5_parallel_branches", 1) or 1))
    b_base = {"read_only": False, "idle_timeout_s": args.idle_timeout, "max_budget_usd": args.max_budget_usd}
    ro_fn = _make_ro_runner(args, instruction, state_dir, log_dir)
    raw_b = _make_raw_builder(args, instruction, log_dir, state_dir, b_base, par_n)
    builder_fn = _wrap_harness_builder(args, raw_b, par_n, state_dir, spec=spec, vault_dir=vault_dir, app_dir=app_dir)

    def critic_fn(prompt: str, work_dir: Path, committed_digest: str) -> list[dict[str, Any]]:
        return extract_critic_findings_json(str(ro_fn("critic", committed_digest, prompt, work_dir, "Critic").get("final_text", "")))

    def critic_closure_fn(prompt: str, work_dir: Path, committed_digest: str) -> dict[str, Any]:
        raw = ro_fn("critic_closure", committed_digest, prompt, work_dir, "CriticClosure").get("final_text", "")
        return extract_critic_closure_json(str(raw))

    def publisher_fn(prompt: str, work_dir: Path) -> dict[str, Any]:
        opts = {**b_base, "extra_env": branch_env(tmp_root, "publisher", parallel_branches=1)}
        return _run_cancellable_builder(
            args, f"{instruction}\n\n{prompt}", work_dir,
            (sessions_root / "publisher", log_dir / "v5_publisher.jsonl"), opts, None, ("Publisher", RuntimeError),
        )

    return builder_fn, critic_fn, publisher_fn, critic_closure_fn


def _make_workflow_config(
    args: Any,
    spec: V5StudySpec,
    dirs: tuple[Path, Path, Path],
    is_deep: bool,
) -> Any:
    from v3.v5_workflow import V5WorkflowConfig

    app_dir, state_dir, vault_dir = dirs
    tuning = resolve_v5_workflow_tuning(args, spec)
    return V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=spec.stage2a_config, holdout_config=spec.holdout_config,
        max_repair_rounds=tuning["max_repair_rounds"], parallel_branches=int(args.v5_parallel_branches),
        builder_family=provider_family(args.builder), critic_family=provider_family(args.critic), is_deep=is_deep,
        max_critic_repair_rounds=tuning["max_critic_repair_rounds"],
        branch_deadline_s=tuning["branch_deadline_s"],
        post_unlock_grace_s=tuning["post_unlock_grace_s"],
        critic_repair_deadline_s=tuning["critic_repair_deadline_s"],
    )


def _build_agents_compat(
    args: Any, instr: str, log_dir: Path, state_dir: Path, spec: Any, vault_dir: Path, app_dir: Path | None = None
) -> tuple[Any, ...]:
    from v3.adapters._proc import accepts_kwarg

    kw: dict[str, Any] = {"spec": spec, "vault_dir": vault_dir} if accepts_kwarg(make_cli_agents, "spec") else {}
    if app_dir is not None and accepts_kwarg(make_cli_agents, "app_dir"):
        kw["app_dir"] = app_dir
    return (*make_cli_agents(args, instr, log_dir, state_dir, **kw), None)[:4]


def run_v5_from_cli_args(args: Any, ap: argparse.ArgumentParser, instruction: str | None = None) -> int:
    """Validate CLI args, run optional Stage-1 sealing, execute V5Workflow, export DMB if set, return rc."""
    check_v5_unsupported_flags(args, ap)
    if not (1 <= int(args.v5_parallel_branches) <= 3):
        ap.error("--v5-parallel-branches must be in 1..3")
    instr = instruction if instruction is not None else Path(args.instruction_file).expanduser().read_text(encoding="utf-8").strip()
    app_dir, log_dir, state_dir, vault_dir = resolve_v5_dirs(args)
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
    persist_export_spec_config(state_dir, spec, write_text_atomic)
    from v3.v5_workflow import V5Workflow, WorkflowState

    builder_fn, critic_fn, publisher_fn, critic_closure_fn = _build_agents_compat(
        args, instr, log_dir, state_dir, spec, vault_dir, app_dir
    )
    wf_cfg = _make_workflow_config(args, spec, (app_dir, state_dir, vault_dir), is_deep)
    res = V5Workflow(
        wf_cfg, builder_fn=builder_fn, critic_fn=critic_fn, publisher_fn=publisher_fn,
        critic_closure_fn=critic_closure_fn, policy=spec.policy,
    ).run()
    exp_cfg = extract_export_spec_config(spec)
    dmb_info = (
        export_v5_to_dmb(app_dir, state_dir, workflow_receipt=res.to_dict(), spec_config=exp_cfg)
        if getattr(args, "v5_dmb_export", False)
        else None
    )
    exp_note = f" dmb_export={dmb_info['answer_json']}" if dmb_info else ""
    print(
        f"[v5] state={res.final_state.value} verdict={res.decision.verdict.value} "
        f"branch={res.winning_branch} host_numbers={res.host_numbers_path}{exp_note}",
        flush=True,
    )
    ok = res.final_state == WorkflowState.PUBLISHED and res.decision.verdict in (StudyVerdict.CERTIFIED, StudyVerdict.SCOPED)
    return 0 if (ok or bool(getattr(args, "allow_unverified_exit0", False))) else 1
