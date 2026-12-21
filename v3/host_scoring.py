"""Layer-1 domain-free host predictive scoring and training PPC replay.

Re-exports `summarize_scenarios` from `v3.host_cea` for API continuity.
Imports only Layer-0/1 modules plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.eval_protocol import AgentModel
from v3.host_cea import summarize_scenarios
from v3.host_data import HostData, parse_period_key
from v3.schema import ManifestV2

__all__ = [
    "PPCReplayConfig",
    "SplitScoreReport",
    "before_period",
    "check_training_ppc_replay",
    "infer_pre_period",
    "period_span",
    "score_predictions",
    "summarize_scenarios",
]


def _fail(code, subject, detail, observed=None, limit=None):
    return Violation(code, CheckState.FAIL, subject, observed=observed, limit=limit, detail=detail)


def _fin(val):
    if val is None:
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _viol_dict(v):
    return {
        "code": v.code.value, "state": v.state.value, "subject": v.subject,
        "observed": _fin(v.observed), "limit": _fin(v.limit),
        "affected_claims": list(v.affected_claims), "detail": v.detail,
    }


def _pkey(val):
    kind, key = parse_period_key(val)
    return (kind, key[1] if kind.startswith("iso:") else key)


def _empirical_crps(samples, obs):
    """Exact O(M log M) empirical CRPS centered to avoid catastrophic cancellation."""
    m = samples.size
    term1 = float(np.mean(np.abs(samples - obs)))
    if m <= 1:
        return term1
    xs = np.sort(samples)
    xs_c = xs - xs[0]
    coeff = 2.0 * np.arange(m, dtype=float) - float(m - 1)
    return max(0.0, term1 - float(np.dot(coeff, xs_c)) / float(m * m))


@dataclass(frozen=True)
class SplitScoreReport:
    """Immutable predictive scoring report for train, rolling, or holdout split."""

    split: str
    n_rows: int
    pooled_wape: float | None
    equal_group_wape: float | None
    coverage_95: float | None
    mean_crps: float | None
    persistence_wape: float | None
    per_target: dict[str, dict[str, float | int | None]]
    violations: tuple[Violation, ...]
    per_stratum: dict[str, dict[str, float | int | None]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-safe plain dictionary."""
        pt = {
            k: {mk: (int(mv) if mk == "n_rows" and mv is not None else _fin(mv)) for mk, mv in m.items()}
            for k, m in self.per_target.items()
        }
        ps = {
            k: {mk: (int(mv) if mk == "n_rows" and mv is not None else _fin(mv)) for mk, mv in m.items()}
            for k, m in self.per_stratum.items()
        }
        return {
            "split": self.split, "n_rows": int(self.n_rows),
            "pooled_wape": _fin(self.pooled_wape), "equal_group_wape": _fin(self.equal_group_wape),
            "coverage_95": _fin(self.coverage_95), "mean_crps": _fin(self.mean_crps),
            "persistence_wape": _fin(self.persistence_wape),
            "per_target": pt, "per_stratum": ps, "violations": [_viol_dict(v) for v in self.violations],
        }


@dataclass(frozen=True)
class PPCReplayConfig:
    """Typed configuration for host training posterior-predictive replay."""

    origin: Any
    horizon: int | float
    baseline_scenario: str
    obs_df: pd.DataFrame
    max_draws: int = 48
    seed: int = 0
    target_cols: tuple[str, ...] = ()


def _empty_report(split, violations):
    return SplitScoreReport(split, 0, None, None, None, None, None, {}, tuple(violations))


def _check_cols(pred_df, obs_df, split, target_cols):
    viols = []
    if "stratum" in obs_df.columns and "stratum" not in pred_df.columns:
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:stratum", "pred_df missing stratum"))
    miss_p = [c for c in target_cols if c not in pred_df.columns]
    miss_o = [c for c in target_cols if c not in obs_df.columns]
    if miss_p:
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:pred_cols", f"missing {miss_p}"))
    if miss_o:
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:obs_cols", f"missing {miss_o}"))
    return viols


def _validate_inputs(pred_df, obs_df, split, target_cols, period_col):
    if not isinstance(pred_df, pd.DataFrame) or pred_df.empty:
        return [], [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:pred", "empty predictions")]
    if not isinstance(obs_df, pd.DataFrame) or obs_df.empty:
        return [], [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:obs", "empty observations")]
    if not target_cols:
        return [], [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:targets", "no target_cols")]
    if period_col not in pred_df.columns or period_col not in obs_df.columns:
        return [], [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:period", f"missing {period_col!r}")]
    viols = _check_cols(pred_df, obs_df, split, target_cols)
    if "scenario" in pred_df.columns and "scenario" not in obs_df.columns:
        if int(pred_df["scenario"].nunique(dropna=False)) > 1:
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:scenario", "multiple scenarios"))
    keys = [period_col, "stratum"] if ("stratum" in pred_df.columns and "stratum" in obs_df.columns) else [period_col]
    return keys, viols


def _collapse_unstratified_pred(pred_df, obs_df, target_cols, period_col):
    """If predictions are stratified but observations are aggregate, sum across strata per (draw, seed, period)."""
    if "stratum" not in pred_df.columns or "stratum" in obs_df.columns:
        return pred_df
    grp_cols = [c for c in ("scenario", "draw_id", "seed", period_col) if c in pred_df.columns]
    if not grp_cols:
        grp_cols = [period_col]
    return pred_df.groupby(grp_cols, sort=False, as_index=False)[list(target_cols)].sum()


def _persistence_wape(rows):
    by_s: dict[Any, list[tuple[Any, float]]] = {}
    for p_val, s_val, y_val in rows:
        by_s.setdefault(s_val, []).append((p_val, y_val))
    err_s, den_s = 0.0, 0.0
    for entries in by_s.values():
        if len(entries) < 2:
            continue
        ordered = sorted(entries, key=lambda item: _pkey(item[0]))
        for idx in range(1, len(ordered)):
            err_s += abs(ordered[idx - 1][1] - ordered[idx][1])
            den_s += abs(ordered[idx][1])
    return float(err_s / den_s) if den_s > 0.0 else None


def _obs_lookup(obs_df, keys, col, split):
    if pd.api.types.is_bool_dtype(obs_df[col]) or not pd.api.types.is_numeric_dtype(obs_df[col]):
        return {}, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", "non-numeric/bool observations")]
    obs_map: dict[tuple[Any, ...], float] = {}
    viols: list[Violation] = []
    for _, row in obs_df.iterrows():
        raw_y = row[col]
        if pd.isna(raw_y):
            continue
        if isinstance(raw_y, (bool, np.bool_)):
            return {}, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", "bool value in observations")]
        yv = float(raw_y)
        if not math.isfinite(yv):
            viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "non-finite observations"))
            continue
        key = tuple(row[kc] for kc in keys)
        if key in obs_map:
            return {}, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", f"duplicate observation key {key}")]
        obs_map[key] = yv
    return obs_map, viols


def _score_cell(samples, y):
    if not np.isfinite(samples).all():
        return None
    pt = float(np.median(samples))
    lo, hi = float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))
    err, crps = abs(pt - y), _empirical_crps(samples, y)
    if not (math.isfinite(err) and math.isfinite(crps)):
        return None
    return err, (1.0 if lo <= y <= hi else 0.0), crps


def _safe_wape(abs_err, obs_abs, n_r):
    if n_r == 0:
        return None
    if not (math.isfinite(abs_err) and math.isfinite(obs_abs)):
        return float("inf")
    if obs_abs == 0.0:
        return 0.0 if abs_err == 0.0 else float("inf")
    return float(abs_err / obs_abs)


def _target_summary(n_r, abs_err, obs_abs, covs, crps_v, pers_rows):
    return {
        "n_rows": n_r,
        "wape": _safe_wape(abs_err, obs_abs, n_r),
        "coverage_95": float(np.mean(covs)) if n_r > 0 else None,
        "mean_crps": float(np.mean(crps_v)) if n_r > 0 else None,
        "persistence_wape": _persistence_wape(pers_rows) if n_r >= 2 else None,
    }


def _empty_target_res(viols):
    return _target_summary(0, 0.0, 0.0, [], [], []), (set(), 0.0, 0.0, [], [], []), viols


def _score_one_target(pred_groups, obs_df, keys, col, split):
    obs_map, viols = _obs_lookup(obs_df, keys, col, split)
    if viols and not obs_map:
        return _empty_target_res(viols)
    matched, covs, crps_v, pers_rows, s_rows = set(), [], [], [], []
    abs_err, obs_abs, has_s = 0.0, 0.0, len(keys) > 1
    for k, y in obs_map.items():
        if k not in pred_groups:
            continue
        cell = _score_cell(pred_groups[k][col].to_numpy(dtype=float), y)
        if cell is None:
            viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "non-finite predictions or score overflow"))
            return _empty_target_res(viols)
        matched.add(k)
        abs_err += cell[0]
        obs_abs += abs(y)
        covs.append(cell[1])
        crps_v.append(cell[2])
        pers_rows.append((k[0], k[1] if has_s else None, y))
        if has_s:
            s_rows.append((str(k[1]), cell[0], abs(y), cell[1], cell[2]))
    if obs_map and len(matched) < len(obs_map):
        msg = f"incomplete predictions: matched {len(matched)}/{len(obs_map)} observed cells"
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}:coverage", msg, float(len(matched)), float(len(obs_map))))
    if not (math.isfinite(abs_err) and math.isfinite(obs_abs)):
        viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "score aggregation overflow"))
    summary = _target_summary(len(matched), abs_err, obs_abs, covs, crps_v, pers_rows)
    return summary, (matched, abs_err, obs_abs, covs, crps_v, s_rows), viols


def _check_finite(pred_df, cols, split):
    viols = []
    for col in cols:
        if pd.api.types.is_bool_dtype(pred_df[col]) or not pd.api.types.is_numeric_dtype(pred_df[col]):
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", "non-numeric column"))
            continue
        if not np.isfinite(pred_df[col].to_numpy(dtype=float)).all():
            viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "NaN/Inf in predictions"))
    return viols


def _gate_viols(split, pooled_wape, eq_wape, n_rows, policy, existing, *, independent_oos=False):
    viols = []
    if n_rows == 0 and not existing:
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:alignment", "zero matched obs rows"))
    cands = [w for w in (pooled_wape, eq_wape) if w is not None]
    has_nonfin = any(not math.isfinite(w) for w in cands)
    eff_wape = float("inf") if has_nonfin else (max(cands) if cands else None)
    if split == "train" and eff_wape is not None and (has_nonfin or eff_wape > policy.train_wape_max):
        msg = f"train WAPE {eff_wape:.4f} > {policy.train_wape_max}"
        viols.append(_fail(FailureCode.TRAIN_FIT_FAIL, "train:wape", msg, _fin(eff_wape), policy.train_wape_max))
    if split == "rolling" and eff_wape is not None and (has_nonfin or eff_wape > policy.rolling_wape_max):
        if independent_oos and not has_nonfin:
            msg = f"independent OOS rolling WAPE {eff_wape:.4f} > {policy.rolling_wape_max}"
            viols.append(_fail(FailureCode.OOS_ROLLING_FIT_RESTRICT, "rolling:wape", msg, _fin(eff_wape), policy.rolling_wape_max))
        else:
            msg = f"rolling WAPE {eff_wape:.4f} > {policy.rolling_wape_max}"
            viols.append(_fail(FailureCode.ROLLING_FIT_FAIL, "rolling:wape", msg, _fin(eff_wape), policy.rolling_wape_max))
    return viols


def _build_per_stratum(s_rows):
    by_s: dict[str, list[Any]] = {}
    for sid, err, ay, cov, crps in s_rows:
        ent = by_s.setdefault(sid, [0.0, 0.0, [], []])
        ent[0] += err
        ent[1] += ay
        ent[2].append(cov)
        ent[3].append(crps)
    out: dict[str, dict[str, float | int | None]] = {}
    for sid in sorted(by_s):
        ae, oa, covs, crps_v = by_s[sid]
        n_rows = len(covs)
        out[sid] = {
            "n_rows": n_rows,
            "wape": _safe_wape(ae, oa, n_rows),
            "coverage_95": float(np.mean(covs)) if covs else None,
            "mean_crps": float(np.mean(crps_v)) if crps_v else None,
        }
    return out


def _aggregate_targets(pred_groups, obs_df, keys, target_cols, split):
    per_t, all_k, all_cov, all_crps, all_sr, wapes, pers, viols = {}, set(), [], [], [], [], [], []
    tot_e, tot_o = 0.0, 0.0
    for col in target_cols:
        t_sum, acc, tv = _score_one_target(pred_groups, obs_df, keys, col, split)
        per_t[col] = t_sum
        viols.extend(tv)
        all_k.update(acc[0])
        tot_e += acc[1]
        tot_o += acc[2]
        all_cov.extend(acc[3])
        all_crps.extend(acc[4])
        all_sr.extend(acc[5])
        if t_sum["wape"] is not None:
            wapes.append(float(t_sum["wape"]))
        if t_sum["persistence_wape"] is not None:
            pers.append(float(t_sum["persistence_wape"]))
    n_r = len(all_k)
    pooled_w = _safe_wape(tot_e, tot_o, n_r)
    eq_w = float(np.mean(wapes)) if wapes else None
    crps_m = float(np.mean(all_crps)) if all_crps else None
    if crps_m is not None and not math.isfinite(crps_m):
        viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:crps", "non-finite mean CRPS"))
    per_s = _build_per_stratum(all_sr) if all_sr else {}
    cov_m = float(np.mean(all_cov)) if all_cov else None
    pers_m = float(np.mean(pers)) if pers else None
    return (n_r, pooled_w, eq_w, cov_m, crps_m, pers_m, per_t, per_s), viols


def _check_pred_grid(pred_df, split, period_col):
    key_cols = [c for c in ("scenario", "draw_id", "seed", period_col, "stratum") if c in pred_df.columns]
    if key_cols and pred_df.duplicated(subset=key_cols).any():
        return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:pred_grid", f"duplicate prediction rows on {key_cols}")]
    if "draw_id" in pred_df.columns:
        per_cell = [c for c in (period_col, "stratum") if c in pred_df.columns]
        counts = pred_df.groupby(per_cell, sort=False).size()
        if int(counts.nunique()) > 1:
            return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:pred_grid", "inconsistent draw counts across cells")]
    return []


def score_predictions(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    *,
    split: str,
    target_cols: Sequence[str],
    policy: PolicyThresholds,
    period_col: str = "period",
    independent_oos: bool = False,
) -> SplitScoreReport:
    """Score predictive trajectories against observations on WAPE, 95% PI coverage, and CRPS."""
    keys, s_viols = _validate_inputs(pred_df, obs_df, split, target_cols, period_col)
    if s_viols:
        return _empty_report(split, s_viols)
    grid_viols = _check_pred_grid(pred_df, split, period_col)
    if grid_viols:
        return _empty_report(split, grid_viols)
    f_viols = _check_finite(pred_df, target_cols, split)
    if f_viols:
        return _empty_report(split, f_viols)
    norm_pred = _collapse_unstratified_pred(pred_df, obs_df, target_cols, period_col)
    groups = {(k if isinstance(k, tuple) else (k,)): g for k, g in norm_pred.groupby(keys, sort=False)}
    stats, viols = _aggregate_targets(groups, obs_df, keys, target_cols, split)
    viols.extend(_gate_viols(split, stats[1], stats[2], stats[0], policy, viols, independent_oos=independent_oos))
    return SplitScoreReport(split, stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], stats[6], tuple(viols), stats[7])


def _evenly_spaced(draws, max_draws):
    reset = draws.reset_index(drop=True)
    if len(reset) <= max_draws:
        return reset
    return reset.iloc[np.linspace(0, len(reset) - 1, max(1, int(max_draws)), dtype=int)].reset_index(drop=True)


def _obs_targets(manifest, obs_df, explicit=()):
    if explicit:
        return list(explicit)
    cols = [t.target_id for t in manifest.targets if t.kind == "observable" and t.target_id in obs_df.columns]
    return cols or [t.target_id for t in manifest.targets if t.target_id in obs_df.columns]


def infer_pre_period(periods: Sequence[Any]) -> Any:
    """Infer the period immediately preceding the earliest period in `periods`."""
    ordered = sorted(set(periods), key=parse_period_key)
    first = ordered[0]
    kind, key = parse_period_key(first)
    if kind == "int":
        return int(first) - 1
    if kind == "float":
        step = float(ordered[1]) - float(first) if len(ordered) >= 2 else 1.0
        return float(first) - (step if step > 0.0 else 1.0)
    if kind == "iso:Y":
        return f"{int(str(first)) - 1:04d}"
    if kind == "iso:M":
        y, mo = key[0].year, key[0].month
        return f"{y - 1:04d}-12" if mo == 1 else f"{y:04d}-{mo - 1:02d}"
    if kind == "iso:D":
        return (key[0] - dt.timedelta(days=1)).isoformat()
    if kind == "iso:W":
        iso = (key[0] - dt.timedelta(days=7)).isocalendar()
        return f"{iso.year:04d}-W{iso.week:02d}"
    if kind.startswith("period:"):
        return first - 1
    return first - ((ordered[1] - first) if len(ordered) >= 2 else pd.Timedelta(days=1))


def period_span(periods: Sequence[Any]) -> int:
    """Compute inclusive period span across ordered periods (handling gapped integer/ISO-year/month series)."""
    ordered = sorted(set(periods), key=parse_period_key)
    if len(ordered) <= 1:
        return len(ordered)
    kind, k0 = parse_period_key(ordered[0])
    _, k1 = parse_period_key(ordered[-1])
    if kind == "int":
        return max(len(ordered), int(k1) - int(k0) + 1)
    if kind == "iso:Y":
        return max(len(ordered), (k1[0].year - k0[0].year) + 1)
    if kind == "iso:M":
        return max(len(ordered), (k1[0].year - k0[0].year) * 12 + (k1[0].month - k0[0].month) + 1)
    return len(ordered)


def before_period(origin: Any, min_p: Any) -> bool:
    """Return True iff typed `origin` strictly precedes `min_p` under the same period granularity."""
    ok, ov = parse_period_key(origin)
    pk, pv = parse_period_key(min_p)
    if ok != pk:
        return False
    return bool((ov[1] if ok.startswith("iso:") else ov) < (pv[1] if pk.startswith("iso:") else pv))


def check_training_ppc_replay(
    model: AgentModel,
    manifest: ManifestV2,
    draws: pd.DataFrame,
    data: HostData,
    *,
    cfg: PPCReplayConfig,
    policy: PolicyThresholds,
) -> SplitScoreReport:
    """Replay posterior draws over the training window and score predictive fit."""
    if not isinstance(draws, pd.DataFrame) or draws.empty:
        return _empty_report("train", [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:draws", "empty draws")])
    t_cols = _obs_targets(manifest, cfg.obs_df, cfg.target_cols)
    if not t_cols:
        return _empty_report("train", [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:targets", "no obs targets")])
    try:
        pred = model.forecast_batch(
            _evenly_spaced(draws, cfg.max_draws), data, origin=cfg.origin, horizon=int(cfg.horizon),
            scenarios=(cfg.baseline_scenario,), seeds=(int(cfg.seed),), overrides=None,
        )
    except Exception as exc:
        code = getattr(exc, "failure_code", FailureCode.CLEANROOM_REPLAY_MISMATCH)
        return _empty_report("train", [_fail(code, "train_ppc:exec", f"training PPC replay failed: {exc}")])
    if not isinstance(pred, pd.DataFrame) or pred.empty:
        return _empty_report("train", [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:pred", "empty forecast")])
    if "scenario" in pred.columns:
        pred = pred.loc[pred["scenario"] == cfg.baseline_scenario].copy()
    all_t = [t.target_id for t in manifest.targets if t.target_id in pred.columns]
    extra = [v for v in _check_finite(pred, all_t, "train") if v.subject.split(":", 1)[-1] not in t_cols]
    rep = score_predictions(pred, cfg.obs_df, split="train", target_cols=t_cols, policy=policy)
    if not extra:
        return rep
    return SplitScoreReport(
        rep.split, rep.n_rows, rep.pooled_wape, rep.equal_group_wape,
        rep.coverage_95, rep.mean_crps, rep.persistence_wape, rep.per_target, rep.violations + tuple(extra), rep.per_stratum,
    )
