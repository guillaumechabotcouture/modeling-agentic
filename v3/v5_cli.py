"""Layer-6 opt-in Option II+ v5 CLI adapter and strict study spec loader.

Wires `--pipeline v5` from `v3.cli` (`python -m v3.cli --pipeline v5 ...`) to `V5Workflow`
and the real `v3.adapters.{claude_cli,codex_cli}` subprocess adapters. Defers holdout truth
reading until Stage-2a commits. Zero domain literals; zero `v3._verifier.*` imports.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

from v3.error_codes import StudyVerdict
from v3.schema import SchemaError

if TYPE_CHECKING:
    import pandas as pd
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

__all__ = [
    "add_v5_cli_args",
    "extract_critic_findings_json",
    "load_v5_study_spec",
    "make_cli_agents",
    "provider_family",
    "run_v5_from_cli_args",
]

_PROVIDER_FAMILIES: dict[str, str] = {
    "claude": "anthropic", "anthropic": "anthropic",
    "codex": "openai", "openai": "openai",
    "gemini": "google", "google": "google",
}
_FULL_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(\[.*\])\s*```\s*$", re.S | re.I)


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML SafeLoader rejecting duplicate mapping keys."""


def _construct_unique_map(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for k_node, v_node in node.value:
        k = loader.construct_object(k_node, deep=deep)
        if k in out:
            raise SchemaError(f"Duplicate YAML mapping key in --v5-spec: {k!r}")
        out[k] = loader.construct_object(v_node, deep=deep)
    return out


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_map)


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


def _resolve_spec_path(raw: Any, base_dir: Path, label: str) -> Path:
    p = Path(str(raw)).expanduser()
    cand = p if p.is_absolute() else (base_dir / p)
    if cand.is_symlink():
        raise SchemaError(f"{label} must not be a symlink: {cand}")
    resolved = cand.resolve()
    if not resolved.is_file():
        raise SchemaError(f"{label} not found: {resolved}")
    return resolved


def _load_optional_csv(raw: Any, base_dir: Path, label: str) -> Any:
    if raw is None or str(raw).strip() == "":
        return None
    import pandas as pd

    return pd.read_csv(_resolve_spec_path(raw, base_dir, label))


def _load_driver_csvs(raw_map: Any, base_dir: Path) -> dict[str, Any]:
    if not raw_map:
        return {}
    if not isinstance(raw_map, Mapping):
        raise SchemaError("driver_csvs must be a mapping of driver_name -> csv_path")
    import pandas as pd

    return {
        str(name): pd.read_csv(_resolve_spec_path(path, base_dir, f"driver_csvs[{name}]"))
        for name, path in raw_map.items()
    }


def _req_str_list(raw: Any, label: str, *, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if raw is None:
        return default
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaError(f"{label} must be a list of strings, not {type(raw).__name__}")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise SchemaError(f"{label}[{idx}] must be a non-empty string")
        out.append(item.strip())
    return tuple(out)


def _req_pos_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise SchemaError(f"{label} must be a positive integer, got {raw!r}")
    return raw


def _parse_probe_levers(raw: Any) -> tuple[tuple[str, float | str | None], ...]:
    if not raw:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaError("probe_levers must be a sequence")
    out: list[tuple[str, float | str | None]] = []
    for idx, item in enumerate(raw):
        if isinstance(item, Mapping) and "lever_id" in item:
            out.append((str(item["lever_id"]), item.get("unit_cost")))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((str(item[0]), item[1]))
        elif isinstance(item, str) and item.strip():
            out.append((item.strip(), None))
        else:
            raise SchemaError(f"probe_levers[{idx}] must be a lever_id string, [id, unit_cost], or mapping")
    return tuple(out)


def _normalize_origin(raw: Any, obs_df: pd.DataFrame | None) -> Any:
    if isinstance(raw, dt.datetime):
        return raw.isoformat()
    if isinstance(raw, dt.date):
        return raw.isoformat()
    if obs_df is not None and "period" in obs_df.columns and not obs_df.empty:
        sample = obs_df["period"].iloc[0]
        if isinstance(sample, str) and not isinstance(raw, str):
            return str(raw)
    return raw


def _read_spec_mapping(spec_path: Path) -> dict[str, Any]:
    if spec_path.is_symlink():
        raise SchemaError(f"--v5-spec must not be a symlink: {spec_path}")
    resolved = spec_path.resolve()
    if not resolved.is_file():
        raise SchemaError(f"--v5-spec file not found: {resolved}")
    raw_text = resolved.read_text(encoding="utf-8")
    if resolved.suffix.lower() == ".json":
        doc = json.loads(raw_text, object_pairs_hook=_no_dup_pairs)
    else:
        doc = yaml.load(raw_text, Loader=_UniqueKeyLoader)
    if not isinstance(doc, dict):
        raise SchemaError(f"--v5-spec must parse to a mapping, got {type(doc).__name__}")
    return doc


def _validate_holdout_path(raw: Any, base_dir: Path, app_dir: Path | None, state_dir: Path | None) -> Path | None:
    if raw is None or str(raw).strip() == "":
        return None
    hp = _resolve_spec_path(raw, base_dir, "obs_holdout_csv")
    for label, forbidden in (("app_dir", app_dir), ("state_dir", state_dir)):
        if forbidden is not None and hp.is_relative_to(forbidden.resolve()):
            raise SchemaError(f"obs_holdout_csv ({hp}) must be physically outside {label} ({forbidden.resolve()})")
    return hp


def _parse_common_spec(doc: Mapping[str, Any], ref_obs: Any) -> dict[str, Any]:
    origin = _normalize_origin(doc["origin"], ref_obs)
    h_origin = _normalize_origin(doc.get("holdout_origin", doc["origin"]), ref_obs)
    horizon = _req_pos_int(doc["horizon"], "horizon")
    h_horizon = _req_pos_int(doc.get("holdout_horizon", horizon), "holdout_horizon")
    baseline = str(doc.get("baseline_scenario", "baseline"))
    raw_allowed = doc.get("allowed_realized_drivers")
    raw_dr = doc.get("discount_rate", 0.03)
    disc_r = float(raw_dr)
    if isinstance(raw_dr, bool) or not (math.isfinite(disc_r) and 0.0 <= disc_r < 1.0):
        raise SchemaError(f"discount_rate must be in [0, 1), got {raw_dr!r}")
    raw_ppy = doc.get("periods_per_year", 1.0)
    ppy = float(raw_ppy)
    if isinstance(raw_ppy, bool) or not (math.isfinite(ppy) and ppy > 0.0):
        raise SchemaError(f"periods_per_year must be finite positive, got {raw_ppy!r}")
    return {
        "origin": origin, "h_origin": h_origin, "horizon": horizon, "h_horizon": h_horizon,
        "baseline": baseline, "scenarios": _req_str_list(doc.get("scenarios"), "scenarios", default=(baseline,)),
        "allowed_drv": frozenset(_req_str_list(raw_allowed, "allowed_realized_drivers")) if raw_allowed is not None else None,
        "claim_ids": _req_str_list(doc.get("claim_ids"), "claim_ids"),
        "policy_ids": _req_str_list(doc.get("policy_claim_ids"), "policy_claim_ids"),
        "scored_targets": _req_str_list(doc.get("scored_targets"), "scored_targets"),
        "d_mode": str(doc.get("driver_mode", "frozen_at_origin")),
        "disc_r": disc_r, "ppy": ppy,
    }


def _build_eval_configs(
    doc: Mapping[str, Any],
    frames: tuple[Any, Any, Path | None, dict[str, Any]],
    is_deep: bool,
    timeout_s: int,
) -> tuple[Stage2aEvalConfig, HoldoutEvalConfig]:
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

    obs_train, obs_rolling, holdout_path, drivers = frames
    cmn = _parse_common_spec(doc, obs_train if obs_train is not None else obs_rolling)
    s2a_cfg = Stage2aEvalConfig(
        origin=cmn["origin"], horizon=cmn["horizon"], baseline_scenario=cmn["baseline"],
        active_scenario=str(doc["active_scenario"]) if doc.get("active_scenario") else None,
        is_deep=is_deep, obs_train_df=obs_train, obs_rolling_df=obs_rolling, driver_dfs=drivers,
        driver_mode=cmn["d_mode"], allowed_realized_drivers=cmn["allowed_drv"],
        probe_levers=_parse_probe_levers(doc.get("probe_levers")),
        claim_ids=cmn["claim_ids"], policy_claim_ids=cmn["policy_ids"], scored_targets=cmn["scored_targets"],
        fold_key=str(doc["fold_key"]) if doc.get("fold_key") else None,
        timeout_s=_req_pos_int(doc.get("stage2a_timeout_s", timeout_s), "stage2a_timeout_s"),
        max_ppc_draws=_req_pos_int(doc.get("max_ppc_draws", 32), "max_ppc_draws"),
    )
    h_cfg = HoldoutEvalConfig(
        origin=cmn["h_origin"], horizon=cmn["h_horizon"], scenarios=cmn["scenarios"], baseline_scenario=cmn["baseline"],
        is_deep=is_deep, obs_train_df=obs_train, obs_holdout_df=None, holdout_csv_path=holdout_path,
        driver_dfs=drivers, driver_mode=cmn["d_mode"], allowed_realized_drivers=cmn["allowed_drv"],
        claim_ids=cmn["claim_ids"], policy_claim_ids=cmn["policy_ids"], scored_targets=cmn["scored_targets"],
        timeout_s=_req_pos_int(doc.get("holdout_timeout_s", timeout_s), "holdout_timeout_s"),
        max_eval_draws=_req_pos_int(doc.get("max_eval_draws", 64), "max_eval_draws"),
        discount_rate=cmn["disc_r"], periods_per_year=cmn["ppy"],
    )
    return s2a_cfg, h_cfg


def load_v5_study_spec(
    spec_path: Path,
    *,
    app_dir: Path | None = None,
    state_dir: Path | None = None,
    is_deep: bool = True,
    timeout_s: int = 180,
) -> tuple[Stage2aEvalConfig, HoldoutEvalConfig]:
    """Load typed Stage2aEvalConfig and HoldoutEvalConfig (deferring holdout CSV read until commit)."""
    doc = _read_spec_mapping(spec_path)
    if "origin" not in doc or "horizon" not in doc:
        raise SchemaError("--v5-spec requires 'origin' and 'horizon' keys")
    base_dir = spec_path.resolve().parent
    holdout_path = _validate_holdout_path(doc.get("obs_holdout_csv"), base_dir, app_dir, state_dir)
    if holdout_path is not None:
        vis_raw = [doc.get("obs_train_csv"), doc.get("obs_rolling_csv")]
        if isinstance(doc.get("driver_csvs"), Mapping):
            vis_raw.extend(doc["driver_csvs"].values())
        for vr in vis_raw:
            if vr and str(vr).strip() and _resolve_spec_path(vr, base_dir, "visible_csv") == holdout_path:
                raise SchemaError(f"obs_holdout_csv ({holdout_path}) cannot also be used as visible pre-holdout data")
    frames = (
        _load_optional_csv(doc.get("obs_train_csv"), base_dir, "obs_train_csv"),
        _load_optional_csv(doc.get("obs_rolling_csv"), base_dir, "obs_rolling_csv"),
        holdout_path,
        _load_driver_csvs(doc.get("driver_csvs"), base_dir),
    )
    return _build_eval_configs(doc, frames, is_deep, timeout_s)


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
    read_only = bool(opts.get("read_only", False))
    idle_s = opts.get("idle_timeout_s")
    if provider == "claude":
        from v3.adapters.claude_cli import run_claude

        return run_claude(
            prompt, model=model, cwd=cwd, cfg_dir=cfg_dir, log_path=log_path,
            read_only=read_only, idle_timeout_s=idle_s, max_budget_usd=opts.get("max_budget_usd"),
        )
    if provider == "codex":
        from v3.adapters.codex_cli import run_codex

        return run_codex(
            prompt, model=model, fallback_model=opts.get("fallback_model"), cwd=cwd,
            codex_home=cfg_dir, log_path=log_path, read_only=read_only, idle_timeout_s=idle_s,
        )
    raise ValueError(f"Unsupported CLI provider: {provider!r}")


def _sanitize_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_") or "run"


def _check_cli_ok(res: Mapping[str, Any], role: str, *, err_cls: type[Exception] = RuntimeError) -> None:
    if int(res.get("rc", 1)) != 0 or bool(res.get("timed_out", False)):
        raise err_cls(f"{role} CLI failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})")


def make_cli_agents(args: Any, instruction: str, log_dir: Path, state_dir: Path) -> tuple[Any, Any, Any]:
    """Build real subprocess CLI builder, cross-family critic, and publisher callbacks."""
    log_dir.mkdir(parents=True, exist_ok=True)
    sessions_root = state_dir / "cli_sessions"
    b_opts = {"read_only": False, "idle_timeout_s": args.idle_timeout, "max_budget_usd": args.max_budget_usd}
    c_opts = {
        "read_only": True,
        "idle_timeout_s": args.idle_timeout,
        "fallback_model": getattr(args, "critic_fallback_model", None) or None,
    }

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> dict[str, Any]:
        safe_tag, base = _sanitize_tag(tag), _sanitize_tag(tag.split(":", 1)[0])
        res = _run_provider_cli(
            args.builder, f"{instruction}\n\n{prompt}", model=args.builder_model, cwd=work_dir,
            cfg_dir=sessions_root / f"builder_{base}", log_path=log_dir / f"v5_builder_{safe_tag}.jsonl", opts=b_opts,
        )
        _check_cli_ok(res, "Builder")
        return res

    def critic_fn(prompt: str, work_dir: Path, committed_digest: str) -> list[dict[str, Any]]:
        log_p = log_dir / f"v5_critic_{committed_digest[:14].replace(':', '_')}.jsonl"
        res = _run_provider_cli(
            args.critic, f"{instruction}\n\n{prompt}", model=args.critic_model, cwd=work_dir,
            cfg_dir=sessions_root / "critic", log_path=log_p, opts=c_opts,
        )
        _check_cli_ok(res, "Critic", err_cls=SchemaError)
        if res.get("read_only_mutations"):
            raise SchemaError(f"Read-only critic mutated workspace files: {res['read_only_mutations'][:5]}")
        return extract_critic_findings_json(str(res.get("final_text", "")))

    def publisher_fn(prompt: str, work_dir: Path) -> dict[str, Any]:
        res = _run_provider_cli(
            args.builder, f"{instruction}\n\n{prompt}", model=args.builder_model, cwd=work_dir,
            cfg_dir=sessions_root / "publisher", log_path=log_dir / "v5_publisher.jsonl", opts=b_opts,
        )
        _check_cli_ok(res, "Publisher")
        return res

    return builder_fn, critic_fn, publisher_fn


def add_v5_cli_args(ap: argparse.ArgumentParser) -> None:
    """Register opt-in Option II+ v5 flags on the main CLI ArgumentParser."""
    ap.add_argument("--pipeline", choices=["v4", "v5"], default="v4", help="Execution pipeline: v4 (default) or Option II+ v5")
    ap.add_argument("--v5-parallel-branches", type=int, default=1, help="Concurrent Stage-2a branches in --pipeline v5 (1..3)")
    ap.add_argument("--v5-spec", type=Path, default=None, help="YAML/JSON evaluation spec for --pipeline v5")
    ap.add_argument("--v5-vault-dir", type=Path, default=None, help="Isolated holdout vault directory for --pipeline v5")


def _check_v5_unsupported_flags(args: Any, ap: argparse.ArgumentParser) -> None:
    unsupported = (
        ("--stop-after", getattr(args, "stop_after", None)),
        ("--resume-from", getattr(args, "resume_from", None)),
        ("--prepared-intake", getattr(args, "prepared_intake", False)),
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


def run_v5_from_cli_args(args: Any, ap: argparse.ArgumentParser, instruction: str | None = None) -> int:
    """Validate CLI args, build V5Workflow, run Option II+ pipeline, and return process exit code."""
    _check_v5_unsupported_flags(args, ap)
    if not (1 <= int(args.v5_parallel_branches) <= 3):
        ap.error("--v5-parallel-branches must be in 1..3")
    if args.v5_spec is None:
        ap.error("--pipeline v5 requires --v5-spec <spec.yaml|spec.json>")
    instr = instruction if instruction is not None else Path(args.instruction_file).expanduser().read_text(encoding="utf-8").strip()
    app_dir, log_dir, state_dir, vault_dir = _resolve_v5_dirs(args)
    is_deep = str(getattr(args, "mode", "standard")).lower() == "deep"
    try:
        s2a_cfg, h_cfg = load_v5_study_spec(
            args.v5_spec, app_dir=app_dir, state_dir=state_dir,
            is_deep=is_deep, timeout_s=int(getattr(args, "repro_timeout", 180)),
        )
    except (SchemaError, ValueError, OSError, yaml.YAMLError) as exc:
        ap.error(f"--v5-spec invalid: {exc}")
    for d in (app_dir, state_dir, vault_dir):
        d.mkdir(parents=True, exist_ok=True)
    from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState

    builder_fn, critic_fn, publisher_fn = make_cli_agents(args, instr, log_dir, state_dir)
    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir, stage2a_config=s2a_cfg, holdout_config=h_cfg,
        max_repair_rounds=int(getattr(args, "max_cal_repairs", 2)), parallel_branches=int(args.v5_parallel_branches),
        builder_family=provider_family(args.builder), critic_family=provider_family(args.critic), is_deep=is_deep,
    )
    res = V5Workflow(wf_cfg, builder_fn=builder_fn, critic_fn=critic_fn, publisher_fn=publisher_fn).run()
    print(
        f"[v5] state={res.final_state.value} verdict={res.decision.verdict.value} "
        f"branch={res.winning_branch} host_numbers={res.host_numbers_path}",
        flush=True,
    )
    ok = res.final_state == WorkflowState.PUBLISHED and res.decision.verdict in (StudyVerdict.CERTIFIED, StudyVerdict.SCOPED)
    return 0 if (ok or bool(getattr(args, "allow_unverified_exit0", False))) else 1
