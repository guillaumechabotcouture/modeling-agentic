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
from typing import TYPE_CHECKING, Mapping, Sequence

from v3.error_codes import ClaimTier, PolicyThresholds
from v3.schema import (
    SchemaError,
    TrialSpec,
    _req_bool as _s_bool,
    _req_int as _s_int,
    _req_mapping as _s_map,
    _req_seq as _s_seq,
    _req_str as _schema_req_str,
    no_dup_json_pairs,
    read_unique_yaml,
)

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
    v = _s_int(raw, label, min_value=lo)
    if hi is not None and v > hi:
        raise SchemaError(f"{label}={v} exceeds upper bound {hi}")
    return v


def _req_float(raw, label, lo=None, hi=None, *, lo_strict=False, hi_strict=False, coerce_str=False):
    if isinstance(raw, bool) or not (isinstance(raw, (int, float)) or (coerce_str and isinstance(raw, str))):
        raise SchemaError(f"{label} must be a finite number, got {raw!r}")
    try:
        fv = float(raw)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{label} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(fv) or (lo is not None and (fv <= lo if lo_strict else fv < lo)) or (
        hi is not None and (fv >= hi if hi_strict else fv > hi)
    ):
        raise SchemaError(f"{label}={fv} out of valid range")
    return fv


def _req_str_list(raw, label, *, default=(), allow_empty=True):
    if raw is None:
        out = default
    elif isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaError(f"{label} must be a list of strings, not {type(raw).__name__}")
    else:
        out = tuple(_req_str(x, f"{label}[{i}]") for i, x in enumerate(raw))
    if not allow_empty and not out:
        raise SchemaError(f"{label} must be a non-empty list of strings")
    return out


def _opt_timeout(doc, key, *, allow_zero=False):
    return None if (raw := doc.get(key)) is None else _req_float(raw, key, 0.0, lo_strict=not allow_zero)


def _doc_pos_int(doc, key, default):
    return _req_pos_int(doc.get(key, default), key)


def _opt_bool(raw, label, default=False):
    return default if raw is None else _s_bool(raw, label)


def _parse_one_threshold(key, val, defaults):
    lbl = f"policy_thresholds.{key}"
    if key in _LOWER_TIGHTER_FLOORS:
        return _req_float(val, lbl, _LOWER_TIGHTER_FLOORS[key], float(getattr(defaults, key)))
    if key in _HIGHER_TIGHTER_FLOATS:
        return _req_float(val, lbl, float(getattr(defaults, key)), 1.0 if key == "holdout_coverage_min" else None)
    if key in _HIGHER_TIGHTER_INTS:
        return _req_pos_int(val, lbl, int(getattr(defaults, key)), 1_000_000 if key == "min_abc_accepted" else None)
    raise SchemaError(f"Unknown or non-overridable policy_thresholds key: {key!r}")


def parse_policy_thresholds(raw):
    """Validate optional policy_thresholds mapping with strict monotonic tightening-only bounds."""
    defaults = PolicyThresholds()
    if raw is None:
        return defaults
    updates = {
        _req_str(k, "policy_thresholds key"): _parse_one_threshold(k, v, defaults)
        for k, v in _s_map(raw, "policy_thresholds").items()
    }
    return dataclasses.replace(defaults, **updates)


def _parse_claim_tier_caps(raw, valid_claims):
    if raw is None:
        return {}
    out = {}
    for cid, tier_raw in _s_map(raw, "claim_tier_caps").items():
        if _req_str(cid, "claim_tier_caps key") not in valid_claims:
            raise SchemaError(f"claim_tier_caps references unknown claim_id {cid!r}")
        tier = _req_str(tier_raw, f"claim_tier_caps[{cid!r}]")
        try:
            out[cid] = ClaimTier(tier.upper())
        except ValueError as exc:
            raise SchemaError(f"Invalid ClaimTier {tier_raw!r} for {cid!r}") from exc
    return out


def _resolve_spec_path(raw, base_dir, label, *, opt=False):
    if opt and (raw is None or not str(raw).strip()):
        return None
    p = Path(str(raw)).expanduser()
    cand = p if p.is_absolute() else (base_dir / p)
    if cand.is_symlink():
        raise SchemaError(f"{label} must not be a symlink: {cand}")
    if not (resolved := cand.resolve()).is_file():
        raise SchemaError(f"{label} not found: {resolved}")
    return resolved


def _load_driver_csvs(raw_map, base_dir):
    if not raw_map:
        return {}
    import pandas as pd

    return {
        str(n): pd.read_csv(_resolve_spec_path(p, base_dir, f"driver_csvs[{n}]"), dtype={"stratum": str})
        for n, p in _s_map(raw_map, "driver_csvs").items()
    }


def parse_probe_levers(raw):
    """Parse and validate probe_levers entries into canonical (lever_id, unit_cost) pairs."""
    if not raw:
        return ()
    out = []
    for idx, item in enumerate(_s_seq(raw, "probe_levers")):
        if isinstance(item, Mapping) and "lever_id" in item:
            raw_id, cost = item["lever_id"], item.get("unit_cost")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            raw_id, cost = item
        elif isinstance(item, str):
            raw_id, cost = item, None
        else:
            raise SchemaError(f"probe_levers[{idx}] must be a lever_id string, [id, unit_cost], or mapping")
        out.append((_req_str(raw_id, f"probe_levers[{idx}] lever_id"), cost))
    return tuple(out)


def _normalize_origin(raw, obs_df):
    if isinstance(raw, (dt.datetime, dt.date)):
        return raw.isoformat()
    if (
        obs_df is not None and "period" in obs_df.columns and not obs_df.empty
        and isinstance(obs_df["period"].iloc[0], str) and not isinstance(raw, str)
    ):
        return str(raw)
    return raw


def _read_spec_mapping(spec_path):
    resolved = _resolve_spec_path(spec_path, Path("."), "--v5-spec")
    raw_text = resolved.read_text(encoding="utf-8")
    doc = json.loads(raw_text, object_pairs_hook=_no_dup_pairs) if resolved.suffix.lower() == ".json" else read_unique_yaml(raw_text)
    if not isinstance(doc, dict):
        raise SchemaError(f"--v5-spec must parse to a mapping, got {type(doc).__name__}")
    return doc


def _validate_holdout_path(raw, base_dir, app_dir, state_dir, *, label="obs_holdout_csv"):
    if (hp := _resolve_spec_path(raw, base_dir, label, opt=True)) is None:
        return None
    for d_label, forbidden in (("app_dir", app_dir), ("state_dir", state_dir)):
        if forbidden is not None and hp.is_relative_to(forbidden.resolve()):
            raise SchemaError(f"{label} ({hp}) must be physically outside {d_label} ({forbidden.resolve()})")
    return hp


def _parse_trial_specs(raw):
    if raw is None:
        return ()
    out = tuple(TrialSpec.from_dict(x, f"trials[{i}]") for i, x in enumerate(_s_seq(raw, "trials")))
    if len({t.trial_id for t in out}) != len(out):
        raise SchemaError("trials: duplicate trial_id")
    return out


def _trial_forbidden_paths(holdout_path, trial_csv_path):
    if trial_csv_path is not None:
        return (str(trial_csv_path.resolve()),)
    if holdout_path is None or not holdout_path.parent.is_dir():
        return ()
    return tuple(
        str(c.resolve()) for c in sorted(holdout_path.parent.glob("*.csv"))
        if "trial" in c.name.lower() and c.is_file() and not c.is_symlink()
    )


def _check_holdout_distinct(doc, base_dir, holdout_path, trial_csv_path):
    if holdout_path is not None and holdout_path == trial_csv_path:
        raise SchemaError(f"heldout_trial_csv ({trial_csv_path}) must be distinct from obs_holdout_csv")
    if holdout_path is None and trial_csv_path is None:
        return
    drvs = doc["driver_csvs"].values() if isinstance(doc.get("driver_csvs"), Mapping) else ()
    for vr in (doc.get("obs_train_csv"), doc.get("obs_rolling_csv"), *drvs):
        if vr and (vp := _resolve_spec_path(vr, base_dir, "visible_csv", opt=True)) in (holdout_path, trial_csv_path) and vp is not None:
            lbl = "obs_holdout_csv" if vp == holdout_path else "heldout_trial_csv"
            raise SchemaError(f"{lbl} ({vp}) cannot also be used as visible pre-holdout data")


def _vals_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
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
    if "stratum" in rec and pd.isna(sv := rec.get("stratum")):
        raise SchemaError("obs_train_csv/obs_rolling_csv contains null stratum")
    norm_k = (pk[0], pk[1][1] if pk[0].startswith("iso:") else pk[1], rec.get("stratum"))
    if (cur := rows_by_k.setdefault(norm_k, rec)) is not rec:
        for dc in data_cols:
            if not pd.isna(b := rec[dc]):
                if pd.isna(a := cur[dc]):
                    cur[dc] = b
                elif not _vals_equal(a, b):
                    raise SchemaError(f"Conflicting obs_train vs obs_rolling value at {norm_k} for {dc!r}: {a} != {b}")
    return pk[0]


def _canonicalize_pre_holdout(df, cols):
    import pandas as pd

    out = df.reset_index(drop=True)
    for dc in cols:
        if dc not in ("period", "stratum") and not pd.api.types.is_bool_dtype(out[dc]) and not any(
            isinstance(v, bool) for v in out[dc].tolist() if not pd.isna(v)
        ):
            try:
                out[dc] = pd.to_numeric(out[dc], errors="raise").astype(float)
            except (TypeError, ValueError):
                pass
    return out


def _merge_pre_holdout(obs_train, obs_rolling, h_origin=None):
    if not (frames := [df for df in (obs_train, obs_rolling) if df is not None]):
        return None
    import pandas as pd
    from v3.host_data import HostData

    if any("period" not in df.columns for df in frames):
        raise SchemaError("obs_train_csv and obs_rolling_csv must declare a 'period' column")
    if len(frames) == 2 and set(frames[0].columns) != set(frames[1].columns):
        raise SchemaError(f"obs_train_csv and obs_rolling_csv columns differ: {list(frames[0].columns)} vs {list(frames[1].columns)}")
    cols = list(frames[0].columns)
    data_cols = [c for c in cols if c not in ("period", "stratum")]
    rows_by_k, p_kind = {}, None
    for df in frames:
        sub = HostData(df[cols]).slice_for_origin(h_origin).observations if (h_origin is not None and not df.empty) else df[cols]
        for rec in sub.to_dict("records"):
            p_kind = _merge_row(rows_by_k, rec, data_cols, p_kind)
    return _canonicalize_pre_holdout(
        pd.DataFrame(
            [rows_by_k[k] for k in sorted(rows_by_k, key=lambda x: (x[0], x[1], "" if x[2] is None else str(x[2])))],
            columns=cols,
        ),
        cols,
    )


def _parse_shared_cfg(doc, is_deep, drivers):
    baseline = str(doc.get("baseline_scenario", "baseline"))
    shared = {
        "baseline_scenario": baseline, "is_deep": is_deep, "driver_dfs": drivers,
        "driver_mode": str(doc.get("driver_mode", "frozen_at_origin")),
        "allowed_realized_drivers": (
            None if (raw_a := doc.get("allowed_realized_drivers")) is None
            else frozenset(_req_str_list(raw_a, "allowed_realized_drivers"))
        ),
        **{k: _req_str_list(doc.get(k), k) for k in ("claim_ids", "policy_claim_ids", "scored_targets")},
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

    obs_tr, obs_ro, *_, h_orig, _, _ = frames
    s2a_forb, roll_forb = roots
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
        fold_key=None if (raw_fk := doc.get("fold_key")) is None else _req_str(raw_fk, "fold_key"),
        forbidden_roots=s2a_forb, rolling_forbidden_roots=roll_forb,
        timeout_s=_doc_pos_int(doc, "stage2a_timeout_s", timeout_s),
        max_ppc_draws=_doc_pos_int(doc, "max_ppc_draws", 32),
        require_fold_posterior=_opt_bool(doc.get("require_fold_posterior"), "require_fold_posterior"),
        preview_scenarios=tuple(s for s in scens if s != shared["baseline_scenario"]),
        preview_horizon=prev_h, has_host_heldout_trial=bool(frames[6] or frames[7]), **shared,
    )


def _build_holdout_cfg(doc, frames, shared, scens, timeout_s, h_forb):
    from v3.host_runner import HoldoutEvalConfig

    obs_tr, obs_ro, holdout_path, _, pre_ho, h_orig, trial_csv_path, trial_specs = frames
    claims = frozenset((*shared["claim_ids"], *shared["policy_claim_ids"]))
    return HoldoutEvalConfig(
        origin=h_orig, horizon=_doc_pos_int(doc, "holdout_horizon", _req_pos_int(doc["horizon"], "horizon")), scenarios=scens,
        obs_train_df=pre_ho, obs_holdout_df=None, holdout_csv_path=holdout_path,
        claim_tier_caps=_parse_claim_tier_caps(doc.get("claim_tier_caps"), claims),
        forbidden_roots=h_forb, timeout_s=_doc_pos_int(doc, "holdout_timeout_s", timeout_s),
        max_eval_draws=_doc_pos_int(doc, "max_eval_draws", 64),
        policy_information_cutoff=(
            None if (raw_cut := doc.get("policy_information_cutoff")) is None
            else _normalize_origin(raw_cut, obs_tr if obs_tr is not None else obs_ro)
        ),
        heldout_trial_csv=trial_csv_path, trial_specs=trial_specs, **shared,
    )


def _build_eval_bundle(doc, frames, is_deep, timeout_s, *, rolling_csv_path=None, base_dir=None, app_dir=None):
    from v3.lib.v5_audit_helpers import build_stage2a_forbidden_roots

    shared, scens = _parse_shared_cfg(doc, is_deep, frames[3])
    trial_forb = _trial_forbidden_paths(frames[2], frames[6])
    s2a_roots = build_stage2a_forbidden_roots(trial_forb, (), base_dir=base_dir, rolling_csv=rolling_csv_path, app_dir=app_dir)
    h_forb, _ = build_stage2a_forbidden_roots(trial_forb, (), base_dir=base_dir)
    return V5StudySpec(
        _build_s2a_cfg(doc, frames, shared, scens, timeout_s, s2a_roots),
        _build_holdout_cfg(doc, frames, shared, scens, timeout_s, h_forb),
        parse_policy_thresholds(doc.get("policy_thresholds")),
        branch_deadline_s=_opt_timeout(doc, "branch_deadline_s"),
        post_unlock_grace_s=_opt_timeout(doc, "post_unlock_grace_s", allow_zero=True),
        max_critic_repair_rounds=(
            None if (raw_cr := doc.get("max_critic_repair_rounds")) is None
            else _req_pos_int(raw_cr, "max_critic_repair_rounds", 0)
        ),
        critic_repair_deadline_s=_opt_timeout(doc, "critic_repair_deadline_s"),
    )


def load_v5_study_bundle(spec_path, *, app_dir=None, state_dir=None, is_deep=True, timeout_s=180):
    """Load validated V5StudySpec including policy thresholds (deferring holdout CSV read until commit)."""
    import pandas as pd

    doc = _read_spec_mapping(spec_path)
    if "origin" not in doc or "horizon" not in doc:
        raise SchemaError("--v5-spec requires 'origin' and 'horizon' keys")
    base_dir = spec_path.resolve().parent
    holdout_path = _validate_holdout_path(doc.get("obs_holdout_csv"), base_dir, app_dir, state_dir)
    trial_csv_path = _validate_holdout_path(doc.get("heldout_trial_csv"), base_dir, app_dir, state_dir, label="heldout_trial_csv")
    _check_holdout_distinct(doc, base_dir, holdout_path, trial_csv_path)
    tr_path, ro_path = (_resolve_spec_path(doc.get(k), base_dir, k, opt=True) for k in ("obs_train_csv", "obs_rolling_csv"))
    obs_tr, obs_ro = (pd.read_csv(p, dtype={"stratum": str}) if p else None for p in (tr_path, ro_path))
    h_orig = _normalize_origin(doc.get("holdout_origin", doc["origin"]), obs_tr if obs_tr is not None else obs_ro)
    frames = (
        obs_tr, obs_ro, holdout_path, _load_driver_csvs(doc.get("driver_csvs"), base_dir),
        _merge_pre_holdout(obs_tr, obs_ro, h_orig), h_orig, trial_csv_path, _parse_trial_specs(doc.get("trials")),
    )
    return _build_eval_bundle(doc, frames, is_deep, timeout_s, rolling_csv_path=ro_path, base_dir=base_dir, app_dir=app_dir)


def load_v5_study_spec(spec_path, *, app_dir=None, state_dir=None, is_deep=True, timeout_s=180):
    """Load typed (Stage2aEvalConfig, HoldoutEvalConfig), validating all spec fields including policy_thresholds."""
    s = load_v5_study_bundle(spec_path, app_dir=app_dir, state_dir=state_dir, is_deep=is_deep, timeout_s=timeout_s)
    return s.stage2a_config, s.holdout_config
