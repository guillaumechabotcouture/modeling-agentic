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

from v3.error_codes import ClaimTier, PolicyThresholds
from v3.schema import SchemaError, _req_str as _schema_req_str, no_dup_json_pairs, read_unique_yaml

if TYPE_CHECKING:
    from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig

__all__ = [
    "V5StudySpec",
    "load_v5_study_bundle",
    "load_v5_study_spec",
    "parse_policy_thresholds",
    "parse_probe_levers",
    "read_unique_yaml",
]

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


def _no_dup_pairs(pairs, kind="JSON"):
    return no_dup_json_pairs(pairs, ctx=kind)


def _req_str(raw, label):
    return _schema_req_str(raw, label, strip=True)


def _req_pos_int(raw, label, lo=1, hi=None):
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise SchemaError(f"{label} must be an integer, got {raw!r}")
    if raw < lo:
        raise SchemaError(f"{label}={raw} must be >= {lo}")
    if hi is not None and raw > hi:
        raise SchemaError(f"{label}={raw} exceeds upper bound {hi}")
    return raw


def _req_float(raw, label, lo=None, hi=None, *, lo_strict=False, hi_strict=False, coerce_str=False):
    if isinstance(raw, bool) or not (isinstance(raw, (int, float)) or (coerce_str and isinstance(raw, str))):
        raise SchemaError(f"{label} must be a finite number, got {raw!r}")
    try:
        fv = float(raw)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{label} must be a finite number, got {raw!r}") from exc
    bad_lo = lo is not None and (fv <= lo if lo_strict else fv < lo)
    bad_hi = hi is not None and (fv >= hi if hi_strict else fv > hi)
    if not math.isfinite(fv) or bad_lo or bad_hi:
        raise SchemaError(f"{label}={fv} out of valid range")
    return fv


def _req_str_list(raw, label, *, default=(), allow_empty=True):
    if raw is None:
        out = default
    elif isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaError(f"{label} must be a list of strings, not {type(raw).__name__}")
    else:
        out = tuple(_req_str(item, f"{label}[{idx}]") for idx, item in enumerate(raw))
    if not allow_empty and not out:
        raise SchemaError(f"{label} must be a non-empty list of strings")
    return out


def _opt_timeout(doc, key, *, allow_zero=False):
    return None if (raw := doc.get(key)) is None else _req_float(raw, key, 0.0, lo_strict=not allow_zero)


def _doc_pos_int(doc, key, default):
    return _req_pos_int(doc.get(key, default), key)


def _opt_bool(raw, label, default=False):
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise SchemaError(f"{label} must be a strict bool, got {raw!r}")
    return raw


def _parse_one_threshold(key, val, defaults):
    lbl = f"policy_thresholds.{key}"
    if key in _LOWER_TIGHTER_FLOORS:
        return _req_float(val, lbl, _LOWER_TIGHTER_FLOORS[key], float(getattr(defaults, key)))
    if key in _HIGHER_TIGHTER_FLOATS:
        return _req_float(val, lbl, float(getattr(defaults, key)), 1.0 if key == "holdout_coverage_min" else None)
    if key in _HIGHER_TIGHTER_INTS:
        return _req_pos_int(val, lbl, int(getattr(defaults, key)), 1_000_000 if key == "min_abc_accepted" else None)
    raise SchemaError(f"Unknown or non-overridable policy_thresholds key: {key!r}")


def parse_policy_thresholds(raw: Any) -> PolicyThresholds:
    """Validate optional policy_thresholds mapping with strict monotonic tightening-only bounds."""
    defaults = PolicyThresholds()
    if raw is None:
        return defaults
    if not isinstance(raw, Mapping):
        raise SchemaError(f"policy_thresholds must be a mapping, got {type(raw).__name__}")
    updates = {}
    for key, val in raw.items():
        if not isinstance(key, str):
            raise SchemaError(f"policy_thresholds key must be str, got {type(key).__name__}")
        updates[key] = _parse_one_threshold(key, val, defaults)
    return dataclasses.replace(defaults, **updates)


def _parse_claim_tier_caps(raw, valid_claims):
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise SchemaError(f"claim_tier_caps must be a mapping, got {type(raw).__name__}")
    out = {}
    for cid, tier_raw in raw.items():
        _req_str(cid, "claim_tier_caps key")
        if cid not in valid_claims:
            raise SchemaError(f"claim_tier_caps references unknown claim_id {cid!r}")
        tier = _req_str(tier_raw, f"claim_tier_caps[{cid!r}]")
        try:
            out[cid] = ClaimTier(tier.upper())
        except ValueError as exc:
            raise SchemaError(f"Invalid ClaimTier {tier_raw!r} for {cid!r}") from exc
    return out


def _resolve_spec_path(raw, base_dir, label):
    p = Path(str(raw)).expanduser()
    cand = p if p.is_absolute() else (base_dir / p)
    if cand.is_symlink():
        raise SchemaError(f"{label} must not be a symlink: {cand}")
    resolved = cand.resolve()
    if not resolved.is_file():
        raise SchemaError(f"{label} not found: {resolved}")
    return resolved


def _opt_spec_path(raw, base_dir, label):
    return None if (raw is None or not str(raw).strip()) else _resolve_spec_path(raw, base_dir, label)


def _read_csv(path):
    import pandas as pd

    return pd.read_csv(path, dtype={"stratum": str})


def _load_driver_csvs(raw_map, base_dir):
    if not raw_map:
        return {}
    if not isinstance(raw_map, Mapping):
        raise SchemaError("driver_csvs must be a mapping of driver_name -> csv_path")
    return {str(name): _read_csv(_resolve_spec_path(path, base_dir, f"driver_csvs[{name}]")) for name, path in raw_map.items()}


def parse_probe_levers(raw: Any) -> tuple[tuple[str, float | str | None], ...]:
    """Parse and validate probe_levers entries into canonical (lever_id, unit_cost) pairs."""
    if not raw:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaError("probe_levers must be a sequence")
    out = []
    for idx, item in enumerate(raw):
        if isinstance(item, Mapping) and "lever_id" in item:
            raw_id, cost = item["lever_id"], item.get("unit_cost")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            raw_id, cost = item
        elif isinstance(item, str):
            raw_id, cost = item, None
        else:
            raise SchemaError(f"probe_levers[{idx}] must be a lever_id string, [id, unit_cost], or mapping")
        lid = str(raw_id).strip()
        if not lid:
            raise SchemaError(f"probe_levers[{idx}] lever_id must be non-empty")
        out.append((lid, cost))
    return tuple(out)


def _normalize_origin(raw, obs_df):
    if isinstance(raw, (dt.datetime, dt.date)):
        return raw.isoformat()
    if obs_df is not None and "period" in obs_df.columns and not obs_df.empty:
        if isinstance(obs_df["period"].iloc[0], str) and not isinstance(raw, str):
            return str(raw)
    return raw


def _read_spec_mapping(spec_path):
    resolved = _resolve_spec_path(spec_path, Path("."), "--v5-spec")
    raw_text = resolved.read_text(encoding="utf-8")
    doc = json.loads(raw_text, object_pairs_hook=_no_dup_pairs) if resolved.suffix.lower() == ".json" else read_unique_yaml(raw_text)
    if not isinstance(doc, dict):
        raise SchemaError(f"--v5-spec must parse to a mapping, got {type(doc).__name__}")
    return doc


def _validate_holdout_path(raw, base_dir, app_dir, state_dir):
    hp = _opt_spec_path(raw, base_dir, "obs_holdout_csv")
    if hp is None:
        return None
    for label, forbidden in (("app_dir", app_dir), ("state_dir", state_dir)):
        if forbidden is not None and hp.is_relative_to(forbidden.resolve()):
            raise SchemaError(f"obs_holdout_csv ({hp}) must be physically outside {label} ({forbidden.resolve()})")
    return hp


def _vals_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    try:
        fa, fb = float(a), float(b)
        return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12) if (math.isfinite(fa) and math.isfinite(fb)) else fa == fb
    except (TypeError, ValueError):
        return bool(a == b)


def _merge_row(rows_by_k, rec, data_cols, p_kind):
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


def _canonicalize_pre_holdout(df, cols):
    import pandas as pd

    out = df.reset_index(drop=True)
    for dc in cols:
        if dc in ("period", "stratum") or pd.api.types.is_bool_dtype(out[dc]):
            continue
        if any(isinstance(v, bool) for v in out[dc].tolist() if not pd.isna(v)):
            continue
        try:
            out[dc] = pd.to_numeric(out[dc], errors="raise").astype(float)
        except (TypeError, ValueError):
            pass
    return out


def _merge_pre_holdout(obs_train, obs_rolling, h_origin=None):
    frames = [df for df in (obs_train, obs_rolling) if df is not None]
    if not frames:
        return None
    import pandas as pd
    from v3.host_data import HostData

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
    rows_by_k, p_kind = {}, None
    for df in sliced:
        for row in zip(*(df[c].tolist() for c in cols)):
            p_kind = _merge_row(rows_by_k, dict(zip(cols, row)), data_cols, p_kind)
    ordered = [rows_by_k[k] for k in sorted(rows_by_k, key=lambda x: (x[0], x[1], "" if x[2] is None else str(x[2])))]
    return _canonicalize_pre_holdout(pd.DataFrame(ordered, columns=cols), cols)


def _parse_shared_cfg(doc, is_deep, drivers):
    baseline = str(doc.get("baseline_scenario", "baseline"))
    raw_allowed = doc.get("allowed_realized_drivers")
    shared = {
        "baseline_scenario": baseline,
        "is_deep": is_deep,
        "driver_dfs": drivers,
        "driver_mode": str(doc.get("driver_mode", "frozen_at_origin")),
        "allowed_realized_drivers": (
            frozenset(_req_str_list(raw_allowed, "allowed_realized_drivers")) if raw_allowed is not None else None
        ),
        "claim_ids": _req_str_list(doc.get("claim_ids"), "claim_ids"),
        "policy_claim_ids": _req_str_list(doc.get("policy_claim_ids"), "policy_claim_ids"),
        "scored_targets": _req_str_list(doc.get("scored_targets"), "scored_targets"),
        "discount_rate": _req_float(doc.get("discount_rate", 0.03), "discount_rate", 0.0, 1.0, hi_strict=True, coerce_str=True),
        "periods_per_year": _req_float(doc.get("periods_per_year", 1.0), "periods_per_year", 0.0, lo_strict=True, coerce_str=True),
    }
    return shared, _req_str_list(doc.get("scenarios"), "scenarios", default=(baseline,))


def _compute_preview_horizon(s2a_orig, horizon, h_orig, h_horizon, ppy):
    from v3.host_cea import period_step_delta

    delta = 0 if h_orig is None else period_step_delta(s2a_orig, h_orig, periods_per_year=ppy)
    if delta is None or delta < 0:
        return None
    total = delta + h_horizon
    return total if total > horizon else None


def _build_s2a_cfg(doc, frames, shared, scens, timeout_s, roots):
    from v3.host_runner import Stage2aEvalConfig

    obs_tr, obs_ro, *_, h_orig = frames
    s2a_forb, roll_forb = roots
    raw_fk = doc.get("fold_key")
    s2a_orig = _normalize_origin(doc["origin"], obs_tr if obs_tr is not None else obs_ro)
    horizon = _req_pos_int(doc["horizon"], "horizon")
    prev_h = _compute_preview_horizon(
        s2a_orig, horizon, h_orig, _doc_pos_int(doc, "holdout_horizon", horizon), shared["periods_per_year"],
    )
    return Stage2aEvalConfig(
        origin=s2a_orig,
        horizon=horizon,
        active_scenario=str(doc["active_scenario"]) if doc.get("active_scenario") else None,
        obs_train_df=obs_tr, obs_rolling_df=obs_ro, probe_levers=parse_probe_levers(doc.get("probe_levers")),
        fold_key=None if raw_fk is None else _req_str(raw_fk, "fold_key"),
        forbidden_roots=s2a_forb, rolling_forbidden_roots=roll_forb,
        timeout_s=_doc_pos_int(doc, "stage2a_timeout_s", timeout_s),
        max_ppc_draws=_doc_pos_int(doc, "max_ppc_draws", 32),
        require_fold_posterior=_opt_bool(doc.get("require_fold_posterior"), "require_fold_posterior"),
        preview_scenarios=tuple(s for s in scens if s != shared["baseline_scenario"]),
        preview_horizon=prev_h, **shared,
    )


def _build_holdout_cfg(doc, frames, shared, scens, timeout_s, h_forb):
    from v3.host_runner import HoldoutEvalConfig

    obs_tr, obs_ro, holdout_path, _, pre_ho, h_orig = frames
    ref_obs, raw_cut = (obs_tr if obs_tr is not None else obs_ro), doc.get("policy_information_cutoff")
    horizon = _req_pos_int(doc["horizon"], "horizon")
    claims = frozenset((*shared["claim_ids"], *shared["policy_claim_ids"]))
    return HoldoutEvalConfig(
        origin=h_orig, horizon=_doc_pos_int(doc, "holdout_horizon", horizon), scenarios=scens,
        obs_train_df=pre_ho, obs_holdout_df=None, holdout_csv_path=holdout_path,
        claim_tier_caps=_parse_claim_tier_caps(doc.get("claim_tier_caps"), claims),
        forbidden_roots=h_forb, timeout_s=_doc_pos_int(doc, "holdout_timeout_s", timeout_s),
        max_eval_draws=_doc_pos_int(doc, "max_eval_draws", 64),
        policy_information_cutoff=None if raw_cut is None else _normalize_origin(raw_cut, ref_obs), **shared,
    )


def _build_eval_bundle(doc, frames, is_deep, timeout_s, *, rolling_csv_path=None, base_dir=None, app_dir=None):
    from v3.lib.v5_audit_helpers import build_stage2a_forbidden_roots

    shared, scens = _parse_shared_cfg(doc, is_deep, frames[3])
    s2a_roots = build_stage2a_forbidden_roots((), (), base_dir=base_dir, rolling_csv=rolling_csv_path, app_dir=app_dir)
    h_forb, _ = build_stage2a_forbidden_roots((), (), base_dir=base_dir)
    raw_cr = doc.get("max_critic_repair_rounds")
    return V5StudySpec(
        _build_s2a_cfg(doc, frames, shared, scens, timeout_s, s2a_roots),
        _build_holdout_cfg(doc, frames, shared, scens, timeout_s, h_forb),
        parse_policy_thresholds(doc.get("policy_thresholds")),
        branch_deadline_s=_opt_timeout(doc, "branch_deadline_s"),
        post_unlock_grace_s=_opt_timeout(doc, "post_unlock_grace_s", allow_zero=True),
        max_critic_repair_rounds=None if raw_cr is None else _req_pos_int(raw_cr, "max_critic_repair_rounds", 0),
        critic_repair_deadline_s=_opt_timeout(doc, "critic_repair_deadline_s"),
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
            if vr and _opt_spec_path(vr, base_dir, "visible_csv") == holdout_path:
                raise SchemaError(f"obs_holdout_csv ({holdout_path}) cannot also be used as visible pre-holdout data")
    tr_path = _opt_spec_path(doc.get("obs_train_csv"), base_dir, "obs_train_csv")
    ro_path = _opt_spec_path(doc.get("obs_rolling_csv"), base_dir, "obs_rolling_csv")
    obs_tr, obs_ro = (_read_csv(tr_path) if tr_path else None), (_read_csv(ro_path) if ro_path else None)
    h_orig = _normalize_origin(doc.get("holdout_origin", doc["origin"]), obs_tr if obs_tr is not None else obs_ro)
    frames = (
        obs_tr, obs_ro, holdout_path, _load_driver_csvs(doc.get("driver_csvs"), base_dir),
        _merge_pre_holdout(obs_tr, obs_ro, h_orig), h_orig,
    )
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
