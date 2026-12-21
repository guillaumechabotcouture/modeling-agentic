"""Layer-6 opt-in Option II+ v5 CLI adapter and strict study spec loader.

Wires `--pipeline v5` from `v3.cli` (`python -m v3.cli --pipeline v5 ...`) to `V5Workflow`
and the real `v3.adapters.{claude_cli,codex_cli}` subprocess adapters. Defers holdout truth
reading until Stage-2a commits. Zero domain literals; zero `v3._verifier.*` imports.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import re
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

from v3.error_codes import ClaimTier, PolicyThresholds, StudyVerdict
from v3.schema import SchemaError

if TYPE_CHECKING:
    import pandas as pd
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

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
_LOWER_TIGHTER_FLOORS = {
    "rhat_max": 1.0,
    "pareto_k_max": 1e-9,
    "dt_halving_rel_tol": 0.0,
    "train_wape_max": 1e-9,
    "rolling_wape_max": 1e-9,
    "surrogate_blowup_max_pct": 0.0,
    "conservation_rel_tol": 0.0,
    "persistence_skill_min_wape": 0.0,
    "persistence_skill_tol": 0.0,
}
_HIGHER_TIGHTER_FLOATS = frozenset({"ess_min_deep", "ess_min_standard"})
_HIGHER_TIGHTER_INTS = frozenset({"min_abc_accepted", "min_surrogate_verified"})


@dataclass(frozen=True)
class V5StudySpec:
    """Validated Option II+ v5 evaluation configs, policy thresholds, and workflow timing knobs."""

    stage2a_config: Stage2aEvalConfig
    holdout_config: HoldoutEvalConfig
    policy: PolicyThresholds
    branch_deadline_s: float | None = None
    post_unlock_grace_s: float | None = None
    max_critic_repair_rounds: int | None = None
    critic_repair_deadline_s: float | None = None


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


def _parse_one_threshold(key: str, val: Any, defaults: PolicyThresholds) -> float | int:
    if key in _LOWER_TIGHTER_FLOORS:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SchemaError(f"policy_thresholds.{key} must be a finite number, got {val!r}")
        fv, lim, floor = float(val), float(getattr(defaults, key)), _LOWER_TIGHTER_FLOORS[key]
        if not math.isfinite(fv) or fv < floor or fv > lim:
            raise SchemaError(f"policy_thresholds.{key}={fv} must tighten default <= {lim} (and >= {floor})")
        return fv
    if key in _HIGHER_TIGHTER_FLOATS:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SchemaError(f"policy_thresholds.{key} must be a finite number, got {val!r}")
        fv, lim = float(val), float(getattr(defaults, key))
        if not math.isfinite(fv) or fv < lim:
            raise SchemaError(f"policy_thresholds.{key}={fv} must tighten default >= {lim}")
        return fv
    if key in _HIGHER_TIGHTER_INTS:
        if isinstance(val, bool) or not isinstance(val, int):
            raise SchemaError(f"policy_thresholds.{key} must be an integer, got {val!r}")
        lim = int(getattr(defaults, key))
        if val < lim:
            raise SchemaError(f"policy_thresholds.{key}={val} must tighten default >= {lim}")
        if key == "min_abc_accepted" and val > 1_000_000:
            raise SchemaError(f"policy_thresholds.{key}={val} exceeds upper bound 1000000")
        return val
    raise SchemaError(f"Unknown or non-overridable policy_thresholds key: {key!r}")


def parse_policy_thresholds(raw: Any) -> PolicyThresholds:
    """Validate optional policy_thresholds mapping with strict monotonic tightening-only bounds."""
    defaults = PolicyThresholds()
    if raw is None:
        return defaults
    if not isinstance(raw, Mapping):
        raise SchemaError(f"policy_thresholds must be a mapping, got {type(raw).__name__}")
    updates: dict[str, Any] = {}
    for key, val in raw.items():
        if not isinstance(key, str):
            raise SchemaError(f"policy_thresholds key must be str, got {type(key).__name__}")
        updates[key] = _parse_one_threshold(key, val, defaults)
    return dataclasses.replace(defaults, **updates)


def _parse_claim_tier_caps(raw: Any, valid_claims: frozenset[str]) -> dict[str, ClaimTier]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise SchemaError(f"claim_tier_caps must be a mapping, got {type(raw).__name__}")
    out: dict[str, ClaimTier] = {}
    for cid, tier_raw in raw.items():
        if not isinstance(cid, str) or not cid.strip():
            raise SchemaError(f"claim_tier_caps key must be a non-empty str, got {cid!r}")
        if cid not in valid_claims:
            raise SchemaError(f"claim_tier_caps references unknown claim_id {cid!r}")
        if not isinstance(tier_raw, str) or not tier_raw.strip():
            raise SchemaError(f"claim_tier_caps[{cid!r}] must be a ClaimTier string, got {tier_raw!r}")
        try:
            out[cid] = ClaimTier(tier_raw.strip().upper())
        except ValueError as exc:
            raise SchemaError(f"Invalid ClaimTier {tier_raw!r} for {cid!r}") from exc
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


def _opt_nonneg_int(raw: Any, label: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise SchemaError(f"{label} must be a non-negative integer, got {raw!r}")
    return raw


def _opt_timeout(raw: Any, label: str, *, allow_zero: bool = False) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SchemaError(f"{label} must be a finite number, got {raw!r}")
    fv = float(raw)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        raise SchemaError(f"{label} out of valid range, got {raw!r}")
    return fv


def _opt_bool(raw: Any, label: str, default: bool = False) -> bool:
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise SchemaError(f"{label} must be a strict bool, got {raw!r}")
    return raw


def _opt_nonempty_str(raw: Any, label: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaError(f"{label} must be a non-empty string, got {raw!r}")
    return raw.strip()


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
    if isinstance(raw, (dt.datetime, dt.date)):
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
    claim_ids = _req_str_list(doc.get("claim_ids"), "claim_ids")
    policy_ids = _req_str_list(doc.get("policy_claim_ids"), "policy_claim_ids")
    raw_cut = doc.get("policy_information_cutoff")
    cutoff = None if raw_cut is None else _normalize_origin(raw_cut, ref_obs)
    return {
        "origin": origin, "h_origin": h_origin, "horizon": horizon, "h_horizon": h_horizon,
        "baseline": baseline, "scenarios": _req_str_list(doc.get("scenarios"), "scenarios", default=(baseline,)),
        "allowed_drv": frozenset(_req_str_list(raw_allowed, "allowed_realized_drivers")) if raw_allowed is not None else None,
        "claim_ids": claim_ids, "policy_ids": policy_ids,
        "claim_tier_caps": _parse_claim_tier_caps(doc.get("claim_tier_caps"), frozenset((*claim_ids, *policy_ids))),
        "scored_targets": _req_str_list(doc.get("scored_targets"), "scored_targets"),
        "d_mode": str(doc.get("driver_mode", "frozen_at_origin")), "disc_r": disc_r, "ppy": ppy,
        "cutoff": cutoff, "req_fold": _opt_bool(doc.get("require_fold_posterior"), "require_fold_posterior"),
    }


def _build_eval_bundle(
    doc: Mapping[str, Any],
    frames: tuple[Any, Any, Path | None, dict[str, Any]],
    is_deep: bool,
    timeout_s: int,
) -> V5StudySpec:
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

    obs_train, obs_rolling, holdout_path, drivers = frames
    cmn = _parse_common_spec(doc, obs_train if obs_train is not None else obs_rolling)
    policy = parse_policy_thresholds(doc.get("policy_thresholds"))
    prev_scens = tuple(s for s in cmn["scenarios"] if s != cmn["baseline"])
    s2a_cfg = Stage2aEvalConfig(
        origin=cmn["origin"], horizon=cmn["horizon"], baseline_scenario=cmn["baseline"],
        active_scenario=str(doc["active_scenario"]) if doc.get("active_scenario") else None,
        is_deep=is_deep, obs_train_df=obs_train, obs_rolling_df=obs_rolling, driver_dfs=drivers,
        driver_mode=cmn["d_mode"], allowed_realized_drivers=cmn["allowed_drv"],
        probe_levers=_parse_probe_levers(doc.get("probe_levers")),
        claim_ids=cmn["claim_ids"], policy_claim_ids=cmn["policy_ids"], scored_targets=cmn["scored_targets"],
        fold_key=_opt_nonempty_str(doc.get("fold_key"), "fold_key"),
        timeout_s=_req_pos_int(doc.get("stage2a_timeout_s", timeout_s), "stage2a_timeout_s"),
        max_ppc_draws=_req_pos_int(doc.get("max_ppc_draws", 32), "max_ppc_draws"),
        require_fold_posterior=cmn["req_fold"], preview_scenarios=prev_scens,
        discount_rate=cmn["disc_r"], periods_per_year=cmn["ppy"],
    )
    h_cfg = HoldoutEvalConfig(
        origin=cmn["h_origin"], horizon=cmn["h_horizon"], scenarios=cmn["scenarios"], baseline_scenario=cmn["baseline"],
        is_deep=is_deep, obs_train_df=obs_train, obs_holdout_df=None, holdout_csv_path=holdout_path,
        driver_dfs=drivers, driver_mode=cmn["d_mode"], allowed_realized_drivers=cmn["allowed_drv"],
        claim_ids=cmn["claim_ids"], policy_claim_ids=cmn["policy_ids"], scored_targets=cmn["scored_targets"],
        claim_tier_caps=cmn["claim_tier_caps"],
        timeout_s=_req_pos_int(doc.get("holdout_timeout_s", timeout_s), "holdout_timeout_s"),
        max_eval_draws=_req_pos_int(doc.get("max_eval_draws", 64), "max_eval_draws"),
        discount_rate=cmn["disc_r"], periods_per_year=cmn["ppy"], policy_information_cutoff=cmn["cutoff"],
    )
    return V5StudySpec(
        s2a_cfg, h_cfg, policy,
        branch_deadline_s=_opt_timeout(doc.get("branch_deadline_s"), "branch_deadline_s"),
        post_unlock_grace_s=_opt_timeout(doc.get("post_unlock_grace_s"), "post_unlock_grace_s", allow_zero=True),
        max_critic_repair_rounds=_opt_nonneg_int(doc.get("max_critic_repair_rounds"), "max_critic_repair_rounds"),
        critic_repair_deadline_s=_opt_timeout(doc.get("critic_repair_deadline_s"), "critic_repair_deadline_s"),
    )


def load_v5_study_bundle(
    spec_path: Path,
    *,
    app_dir: Path | None = None,
    state_dir: Path | None = None,
    is_deep: bool = True,
    timeout_s: int = 180,
) -> V5StudySpec:
    """Load validated V5StudySpec including policy thresholds (deferring holdout CSV read until commit)."""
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
    return _build_eval_bundle(doc, frames, is_deep, timeout_s)


def load_v5_study_spec(
    spec_path: Path,
    *,
    app_dir: Path | None = None,
    state_dir: Path | None = None,
    is_deep: bool = True,
    timeout_s: int = 180,
) -> tuple[Stage2aEvalConfig, HoldoutEvalConfig]:
    """Load typed (Stage2aEvalConfig, HoldoutEvalConfig), validating all spec fields including policy_thresholds."""
    spec = load_v5_study_bundle(spec_path, app_dir=app_dir, state_dir=state_dir, is_deep=is_deep, timeout_s=timeout_s)
    return spec.stage2a_config, spec.holdout_config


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
    ap.add_argument("--v5-spec", type=Path, default=None, help="YAML/JSON evaluation spec for --pipeline v5")
    ap.add_argument("--v5-vault-dir", type=Path, default=None, help="Isolated holdout vault directory for --pipeline v5")
    ap.add_argument("--v5-branch-deadline", type=float, default=None, help="Hard Stage-2a branch deadline in seconds")
    ap.add_argument("--v5-post-unlock-grace", type=float, default=None, help="Grace window (s) for siblings after first unlock")
    ap.add_argument("--v5-max-critic-repairs", type=int, default=None, help="Bounded pre-holdout critic repair rounds")
    ap.add_argument("--v5-critic-repair-deadline", type=float, default=None, help="Hard critic-repair deadline in seconds")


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
        spec = load_v5_study_bundle(
            args.v5_spec, app_dir=app_dir, state_dir=state_dir,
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
    print(
        f"[v5] state={res.final_state.value} verdict={res.decision.verdict.value} "
        f"branch={res.winning_branch} host_numbers={res.host_numbers_path}",
        flush=True,
    )
    ok = res.final_state == WorkflowState.PUBLISHED and res.decision.verdict in (StudyVerdict.CERTIFIED, StudyVerdict.SCOPED)
    return 0 if (ok or bool(getattr(args, "allow_unverified_exit0", False))) else 1
