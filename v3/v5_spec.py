"""Layer-4 strict Option II+ v5 study specification loader and policy threshold parser.

Loads validated `V5StudySpec` bundles from YAML/JSON with duplicate-key rejection,
symlink refusal, vault isolation checks, and monotonic policy threshold tightening.
Defers holdout truth reading until Stage-2a commits. Zero domain literals.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

from v3.error_codes import ClaimTier, PolicyThresholds
from v3.schema import SchemaError

if TYPE_CHECKING:
    import pandas as pd
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

__all__ = [
    "V5StudySpec",
    "load_v5_study_bundle",
    "load_v5_study_spec",
    "parse_policy_thresholds",
    "parse_probe_levers",
    "read_unique_yaml",
]

_LOWER_TIGHTER_FLOORS: dict[str, float] = {
    "rhat_max": 1.0,
    "pareto_k_max": 1e-9,
    "dt_halving_rel_tol": 0.0,
    "train_wape_max": 1e-9,
    "rolling_wape_max": 1e-9,
    "surrogate_blowup_max_pct": 0.0,
    "conservation_rel_tol": 0.0,
    "persistence_skill_min_wape": 0.0,
    "persistence_skill_tol": 0.0,
    "holdout_persistence_tol": 0.0,
}
_HIGHER_TIGHTER_FLOATS = frozenset({"ess_min_deep", "ess_min_standard", "holdout_coverage_min"})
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
            raise SchemaError(f"Duplicate YAML mapping key: {k!r}")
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


def read_unique_yaml(raw_text: str) -> Any:
    """Parse YAML text rejecting duplicate mapping keys."""
    try:
        return yaml.load(raw_text, Loader=_UniqueKeyLoader)
    except SchemaError:
        raise
    except yaml.YAMLError as exc:
        raise SchemaError(f"YAML parse error: {exc}") from exc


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
        if not math.isfinite(fv) or fv < lim or (key == "holdout_coverage_min" and fv > 1.0):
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

    return pd.read_csv(_resolve_spec_path(raw, base_dir, label), dtype={"stratum": str})


def _load_driver_csvs(raw_map: Any, base_dir: Path) -> dict[str, Any]:
    if not raw_map:
        return {}
    if not isinstance(raw_map, Mapping):
        raise SchemaError("driver_csvs must be a mapping of driver_name -> csv_path")
    import pandas as pd

    return {
        str(name): pd.read_csv(_resolve_spec_path(path, base_dir, f"driver_csvs[{name}]"), dtype={"stratum": str})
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


def parse_probe_levers(raw: Any) -> tuple[tuple[str, float | str | None], ...]:
    """Parse and validate probe_levers entries into canonical (lever_id, unit_cost) pairs."""
    if not raw:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaError("probe_levers must be a sequence")
    out: list[tuple[str, float | str | None]] = []
    for idx, item in enumerate(raw):
        if isinstance(item, Mapping) and "lever_id" in item:
            lid = str(item["lever_id"]).strip()
            if not lid:
                raise SchemaError(f"probe_levers[{idx}].lever_id must be non-empty")
            out.append((lid, item.get("unit_cost")))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            lid = str(item[0]).strip()
            if not lid:
                raise SchemaError(f"probe_levers[{idx}][0] must be non-empty")
            out.append((lid, item[1]))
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
        doc = read_unique_yaml(raw_text)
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


def _vals_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    try:
        fa, fb = float(a), float(b)
        return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12) if (math.isfinite(fa) and math.isfinite(fb)) else fa == fb
    except (TypeError, ValueError):
        return bool(a == b)


def _merge_row(rows_by_k: dict[tuple[Any, ...], dict[str, Any]], rec: dict[str, Any], data_cols: list[str], p_kind: str | None) -> str:
    import pandas as pd
    from v3.host_data import parse_period_key

    pk = parse_period_key(rec["period"])
    if p_kind is not None and pk[0] != p_kind:
        raise SchemaError(f"obs_train_csv and obs_rolling_csv mix period kinds {p_kind!r} vs {pk[0]!r}")
    sv = rec.get("stratum")
    if "stratum" in rec and pd.isna(sv):
        raise SchemaError("obs_train_csv/obs_rolling_csv contains null stratum")
    norm_k = (pk[0], pk[1][1] if pk[0].startswith("iso:") else pk[1], sv)
    cur = rows_by_k.setdefault(norm_k, rec)
    if cur is not rec:
        for dc in data_cols:
            a, b = cur[dc], rec[dc]
            if pd.isna(b):
                continue
            if pd.isna(a):
                cur[dc] = b
            elif not _vals_equal(a, b):
                raise SchemaError(f"Conflicting obs_train vs obs_rolling value at {norm_k} for {dc!r}: {a} != {b}")
    return pk[0]


def _canonicalize_pre_holdout(df: Any, cols: list[str]) -> Any:
    import pandas as pd

    out = df.reset_index(drop=True)
    for dc in cols:
        if dc in ("period", "stratum") or pd.api.types.is_bool_dtype(out[dc]):
            continue
        non_na = [v for v in out[dc].tolist() if not pd.isna(v)]
        if non_na and any(isinstance(v, bool) for v in non_na):
            continue
        try:
            out[dc] = pd.to_numeric(out[dc], errors="raise").astype(float)
        except (TypeError, ValueError):
            pass
    return out


def _merge_pre_holdout(obs_train, obs_rolling, h_origin=None):
    if obs_train is None and obs_rolling is None:
        return None
    import pandas as pd
    from v3.host_data import HostData

    frames = [df for df in (obs_train, obs_rolling) if df is not None]
    if any("period" not in df.columns for df in frames):
        raise SchemaError("obs_train_csv and obs_rolling_csv must declare a 'period' column")
    if len(frames) == 2 and set(frames[0].columns) != set(frames[1].columns):
        raise SchemaError(f"obs_train_csv and obs_rolling_csv columns differ: {list(frames[0].columns)} vs {list(frames[1].columns)}")
    cols = list(frames[0].columns)
    data_cols = [c for c in cols if c not in ("period", "stratum")]
    sliced = [
        HostData(df[cols]).slice_for_origin(h_origin).observations if (h_origin is not None and not df.empty) else df[cols]
        for df in frames
    ]
    rows_by_k: dict[tuple[Any, ...], dict[str, Any]] = {}
    p_kind: str | None = None
    for df in sliced:
        cl = {c: df[c].tolist() for c in cols}
        for i in range(len(df)):
            p_kind = _merge_row(rows_by_k, {c: cl[c][i] for c in cols}, data_cols, p_kind)
    ordered = [rows_by_k[k] for k in sorted(rows_by_k, key=lambda x: (x[0], x[1], "" if x[2] is None else str(x[2])))]
    return _canonicalize_pre_holdout(pd.DataFrame(ordered, columns=cols), cols)


def _shared_spec_kwargs(cmn: Mapping[str, Any], is_deep: bool, drivers: dict[str, Any]) -> dict[str, Any]:
    return {
        "baseline_scenario": cmn["baseline"], "is_deep": is_deep, "driver_dfs": drivers,
        "driver_mode": cmn["d_mode"], "allowed_realized_drivers": cmn["allowed_drv"],
        "claim_ids": cmn["claim_ids"], "policy_claim_ids": cmn["policy_ids"],
        "scored_targets": cmn["scored_targets"], "discount_rate": cmn["disc_r"], "periods_per_year": cmn["ppy"],
    }


def _build_eval_bundle(
    doc: Mapping[str, Any],
    frames: tuple[Any, Any, Path | None, dict[str, Any], Any],
    is_deep: bool,
    timeout_s: int,
    *,
    rolling_csv_path: Path | None = None,
    base_dir: Path | None = None,
    app_dir: Path | None = None,
) -> V5StudySpec:
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig
    from v3.lib.v5_audit_helpers import build_stage2a_forbidden_roots

    obs_train, obs_rolling, holdout_path, drivers, pre_ho = frames
    cmn = _parse_common_spec(doc, obs_train if obs_train is not None else obs_rolling)
    shared = _shared_spec_kwargs(cmn, is_deep, drivers)
    s2a_forb, roll_forb = build_stage2a_forbidden_roots((), (), base_dir=base_dir, rolling_csv=rolling_csv_path, app_dir=app_dir)
    h_forb, _ = build_stage2a_forbidden_roots((), (), base_dir=base_dir)
    s2a_cfg = Stage2aEvalConfig(
        origin=cmn["origin"], horizon=cmn["horizon"],
        active_scenario=str(doc["active_scenario"]) if doc.get("active_scenario") else None,
        obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=parse_probe_levers(doc.get("probe_levers")),
        fold_key=_opt_nonempty_str(doc.get("fold_key"), "fold_key"),
        forbidden_roots=s2a_forb, rolling_forbidden_roots=roll_forb,
        timeout_s=_req_pos_int(doc.get("stage2a_timeout_s", timeout_s), "stage2a_timeout_s"),
        max_ppc_draws=_req_pos_int(doc.get("max_ppc_draws", 32), "max_ppc_draws"),
        require_fold_posterior=cmn["req_fold"],
        preview_scenarios=tuple(s for s in cmn["scenarios"] if s != cmn["baseline"]), **shared,
    )
    h_cfg = HoldoutEvalConfig(
        origin=cmn["h_origin"], horizon=cmn["h_horizon"], scenarios=cmn["scenarios"],
        obs_train_df=pre_ho, obs_holdout_df=None, holdout_csv_path=holdout_path,
        claim_tier_caps=cmn["claim_tier_caps"], forbidden_roots=h_forb,
        timeout_s=_req_pos_int(doc.get("holdout_timeout_s", timeout_s), "holdout_timeout_s"),
        max_eval_draws=_req_pos_int(doc.get("max_eval_draws", 64), "max_eval_draws"),
        policy_information_cutoff=cmn["cutoff"], **shared,
    )
    return V5StudySpec(
        s2a_cfg, h_cfg, parse_policy_thresholds(doc.get("policy_thresholds")),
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
    obs_tr = _load_optional_csv(doc.get("obs_train_csv"), base_dir, "obs_train_csv")
    raw_ro = doc.get("obs_rolling_csv")
    ro_path = _resolve_spec_path(raw_ro, base_dir, "obs_rolling_csv") if (raw_ro is not None and str(raw_ro).strip()) else None
    obs_ro = _load_optional_csv(raw_ro, base_dir, "obs_rolling_csv")
    ref_obs = obs_tr if obs_tr is not None else obs_ro
    h_orig = _normalize_origin(doc.get("holdout_origin", doc["origin"]), ref_obs)
    frames = (obs_tr, obs_ro, holdout_path, _load_driver_csvs(doc.get("driver_csvs"), base_dir), _merge_pre_holdout(obs_tr, obs_ro, h_orig))
    return _build_eval_bundle(doc, frames, is_deep, timeout_s, rolling_csv_path=ro_path, base_dir=base_dir, app_dir=app_dir)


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
