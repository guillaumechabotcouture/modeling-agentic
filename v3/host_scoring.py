"""Layer-1 domain-free host predictive scoring and training PPC replay.

Re-exports `summarize_scenarios` from `v3.host_cea` for API continuity.
Imports only Layer-0/1 modules plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.eval_protocol import AgentModel
from v3.host_cea import summarize_scenarios
from v3.host_data import (
    HostData,
    before_period,
    check_period_column,
    infer_pre_period,
    parse_period_key,
    period_span,
    resolve_obs_target_cols,
    resolve_train_ppc_window,
    safe_period_cmp as _safe_pkey,
)
from v3.lib.v5_audit_helpers import (
    compute_scaled_crps,
    holdout_coverage_viol,
    merge_target_acc,
    persistence_skill_viol as _persistence_skill_viol,
    record_scored_cell,
)
from v3.schema import ManifestV2, SchemaError

__all__ = [
    "PPCReplayConfig",
    "SplitScoreReport",
    "before_period",
    "check_training_ppc_replay",
    "infer_pre_period",
    "period_span",
    "resolve_obs_target_cols",
    "resolve_train_ppc_window",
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
    if (pk := _safe_pkey(val)) is None:
        raise SchemaError(f"Invalid period: {val!r}")
    return pk


def _empirical_crps(samples, obs):
    """Exact O(M log M) empirical CRPS centered to avoid catastrophic cancellation."""
    m = samples.size
    term1 = float(np.mean(np.abs(samples - obs)))
    if m <= 1:
        return term1
    xs = np.sort(samples)
    return max(0.0, term1 - float(np.dot(2.0 * np.arange(m, dtype=float) - float(m - 1), xs - xs[0])) / float(m * m))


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
    per_target: dict[str, dict[str, Any]]
    violations: tuple[Violation, ...]
    per_stratum: dict[str, dict[str, float | int | None]] = field(default_factory=dict)
    beats_persistence: bool | None = None
    pooled_persistence_wape: float | None = None
    equal_group_persistence_wape: float | None = None
    equal_group_scaled_crps: float | None = None
    fit_rows: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-safe plain dictionary."""
        pt = {
            k: {
                mk: (
                    [str(x) for x in mv]
                    if isinstance(mv, (list, tuple))
                    else int(mv)
                    if mk == "n_rows" and mv is not None
                    else _fin(mv)
                )
                for mk, mv in m.items()
            }
            for k, m in self.per_target.items()
        }
        ps = {
            k: {mk: (int(mv) if mk == "n_rows" and mv is not None else _fin(mv)) for mk, mv in m.items()}
            for k, m in self.per_stratum.items()
        }
        sc_nonfin = self.equal_group_scaled_crps is not None and not math.isfinite(float(self.equal_group_scaled_crps))
        return {
            "split": self.split, "n_rows": int(self.n_rows),
            "pooled_wape": _fin(self.pooled_wape), "equal_group_wape": _fin(self.equal_group_wape),
            "coverage_95": _fin(self.coverage_95), "mean_crps": _fin(self.mean_crps),
            "equal_group_scaled_crps": _fin(self.equal_group_scaled_crps),
            "scaled_crps_nonfinite": sc_nonfin,
            "persistence_wape": _fin(self.persistence_wape),
            "pooled_persistence_wape": _fin(self.pooled_persistence_wape),
            "equal_group_persistence_wape": _fin(self.equal_group_persistence_wape),
            "beats_persistence": self.beats_persistence,
            "per_target": pt, "per_stratum": ps, "violations": [_viol_dict(v) for v in self.violations],
            "fit_rows": [dict(r) for r in self.fit_rows],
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
    if not viols:
        viols.extend(check_period_column(obs_df, period_col, f"{split}:obs_period"))
        viols.extend(check_period_column(pred_df, period_col, f"{split}:pred_period"))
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


def _origin_cutoff(obs_src, pcol, origin):
    if origin is not None:
        return (_safe_pkey(origin), True)
    raw_p = obs_src[pcol].tolist() if isinstance(obs_src, pd.DataFrame) else [k[0] for k in obs_src]
    pks = [pk for pv in raw_p if (pk := _safe_pkey(pv)) is not None]
    return (min(pks), False) if pks and len({p[0] for p in pks}) == 1 else (None, False)


def _bad_num_col(df, col, subj):
    if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
        return _fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, "non-numeric/bool observations")
    return None


def _parse_num_val(raw_y, subj):
    if pd.isna(raw_y):
        return None, None
    if isinstance(raw_y, (bool, np.bool_)):
        return None, _fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, "bool value in observations")
    yv = float(raw_y)
    if not math.isfinite(yv):
        return None, _fail(FailureCode.NONFINITE_OUTPUT, subj, "non-finite observations")
    return yv, None


def _scan_origin_rows(df, pcol, col, cut_pk, inc, has_s):
    subj, o_has_s = f"origin:{col}", "stratum" in df.columns
    s_iter = df["stratum"].tolist() if o_has_s else [None] * len(df)
    seen, by_sv = set(), {}
    for pv, sv, raw_y in zip(df[pcol].tolist(), s_iter, df[col].tolist()):
        pk = _safe_pkey(pv)
        if pk is None or pk[0] != cut_pk[0]:
            return None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, f"invalid/mismatched period {pv!r}")]
        if pk > cut_pk if inc else pk >= cut_pk:
            continue
        if o_has_s and pd.isna(sv):
            return None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, "null stratum")]
        okey = (pk, sv) if o_has_s else (pk,)
        if okey in seen:
            return None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, f"duplicate origin key {okey}")]
        seen.add(okey)
        yv, err = _parse_num_val(raw_y, subj)
        if err is not None:
            return None, [err]
        if yv is not None:
            by_sv.setdefault(sv if has_s else None, {}).setdefault(pk, []).append(yv)
    return ({sv: float(sum(pmap[max(pmap)])) for sv, pmap in by_sv.items() if pmap} or None), []


def _origin_anchors(origin_obs_df, obs_src, keys, col, origin=None):
    if origin_obs_df is None:
        return None, []
    subj = f"origin:{col}"
    if not isinstance(origin_obs_df, pd.DataFrame):
        return None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, "origin_obs_df must be a DataFrame")]
    pcol, has_s = keys[0], len(keys) > 1
    if origin_obs_df.empty or not {pcol, col, *(["stratum"] if has_s else [])}.issubset(origin_obs_df.columns):
        return None, []
    if (err := _bad_num_col(origin_obs_df, col, subj)) is not None:
        return None, [err]
    cut_pk, inc = _origin_cutoff(obs_src, pcol, origin)
    if cut_pk is None:
        return None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, "invalid origin or split period")]
    return _scan_origin_rows(origin_obs_df, pcol, col, cut_pk, inc, has_s)


def _persistence_totals(rows, anchors=None, *, require_anchor=False):
    by_s: dict[Any, list[tuple[Any, float, float]]] = {}
    for row in rows:
        by_s.setdefault(row[1], []).append((row[0], row[2], float(row[3]) if len(row) > 3 else 0.0))
    err_s, den_s, mod_s = 0.0, 0.0, 0.0
    for s_val, entries in by_s.items():
        ordered = sorted(entries, key=lambda item: _pkey(item[0]))
        if anchors is not None and s_val in anchors:
            anc, start = anchors[s_val], 0
        elif not require_anchor and len(ordered) >= 2:
            anc, start = ordered[0][1], 1
        else:
            continue
        for idx in range(start, len(ordered)):
            err_s += abs(anc - ordered[idx][1])
            den_s += abs(ordered[idx][1])
            mod_s += ordered[idx][2]
    return err_s, den_s, mod_s


def _persistence_ratio(err_s, den_s):
    if not (math.isfinite(err_s) and math.isfinite(den_s)) or den_s <= 0.0:
        return None
    return float(err_s / den_s)


def _paired_ratio(num_s, den_s):
    if not math.isfinite(den_s) or den_s <= 0.0:
        return None
    return float(num_s / den_s) if math.isfinite(num_s) else float("inf")


def _obs_lookup(obs_df, keys, col, split):
    subj = f"{split}:{col}"
    if (err := _bad_num_col(obs_df, col, subj)) is not None:
        return {}, [err]
    obs_map, viols, p_kind = {}, [], None
    pcol, has_s = keys[0], len(keys) > 1
    s_iter = obs_df["stratum"].tolist() if has_s else [None] * len(obs_df)
    for pv, sv, raw_y in zip(obs_df[pcol].tolist(), s_iter, obs_df[col].tolist()):
        if pd.isna(raw_y):
            continue
        pk = _safe_pkey(pv)
        if pk is None or (p_kind is not None and pk[0] != p_kind):
            return {}, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, f"invalid/mixed period {pv!r}")]
        p_kind = pk[0]
        yv, verr = _parse_num_val(raw_y, subj)
        if verr is not None:
            if verr.code == FailureCode.NONFINITE_OUTPUT:
                viols.append(verr)
                continue
            return {}, [verr]
        key = (pv, sv) if has_s else (pv,)
        if key in obs_map:
            return {}, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, f"duplicate observation key {key}")]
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
    return err, (1.0 if lo <= y <= hi else 0.0), crps, pt, lo, hi


def _safe_wape(abs_err, obs_abs, n_r):
    if n_r == 0:
        return None
    if not (math.isfinite(abs_err) and math.isfinite(obs_abs)):
        return float("inf")
    if obs_abs == 0.0:
        return 0.0 if abs_err == 0.0 else float("inf")
    return float(abs_err / obs_abs)


def _target_summary(n_r, abs_err, obs_abs, covs, crps_v, pers_rows, anc_spec=(None, False)):
    anchors, req_anc = anc_spec
    pe, po, me = _persistence_totals(pers_rows, anchors, require_anchor=req_anc) if n_r >= 1 else (0.0, 0.0, 0.0)
    m_crps = float(np.mean(crps_v)) if n_r > 0 else None
    return {
        "n_rows": n_r,
        "wape": _safe_wape(abs_err, obs_abs, n_r),
        "coverage_95": float(np.mean(covs)) if n_r > 0 else None,
        "mean_crps": m_crps,
        "scaled_crps": compute_scaled_crps(m_crps, obs_abs, n_r),
        "persistence_wape": _persistence_ratio(pe, po),
    }, (pe, po, me)


def _empty_target_res(viols):
    return _target_summary(0, 0.0, 0.0, [], [], [])[0], (set(), 0.0, 0.0, [], [], [], (0.0, 0.0, 0.0), []), viols


def _target_tail_viols(n_m, n_o, abs_err, obs_abs, split, col):
    viols = []
    if n_m < n_o:
        msg = f"incomplete predictions: matched {n_m}/{n_o} observed cells"
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}:coverage", msg, float(n_m), float(n_o)))
    if not math.isfinite(abs_err + obs_abs):
        viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "score aggregation overflow"))
    return viols


def _filter_unseen_strata(obs_map, orig_spec, obs_df, keys, split):
    orig_df, origin = orig_spec
    pcol = keys[0]
    if (
        split not in ("holdout", "rolling") or len(keys) < 2 or not obs_map
        or not isinstance(orig_df, pd.DataFrame) or not {pcol, "stratum"}.issubset(orig_df.columns)
    ):
        return obs_map, []
    cut_pk, inc = _origin_cutoff(obs_df, pcol, origin)
    if cut_pk is None:
        return obs_map, []
    vis = {
        str(sv) for pv, sv in zip(orig_df[pcol], orig_df["stratum"])
        if not pd.isna(sv) and (pk := _safe_pkey(pv)) and pk[0] == cut_pk[0] and (pk <= cut_pk if inc else pk < cut_pk)
    }
    kept = {k: y for k, y in obs_map.items() if k[1] is None or pd.isna(k[1]) or str(k[1]) in vis} if vis else {}
    return (kept, sorted({str(k[1]) for k in obs_map if k not in kept})) if kept else (obs_map, [])


def _score_one_target(pred_groups, obs_df, keys, col, split, orig_spec=(None, None)):
    obs_map, viols = _obs_lookup(obs_df, keys, col, split)
    if viols and not obs_map:
        return _empty_target_res(viols)
    has_s = len(keys) > 1
    obs_map, unseen_s = _filter_unseen_strata(obs_map, orig_spec, obs_df, keys, split)
    matched, covs, crps_v, pers_rows, s_rows, fit_rows = set(), [], [], [], [], []
    abs_err, obs_abs = 0.0, 0.0
    buckets = (covs, crps_v, pers_rows, s_rows, fit_rows)
    for k, y in obs_map.items():
        if k not in pred_groups:
            continue
        cell = _score_cell(pred_groups[k][col].to_numpy(dtype=float), y)
        if cell is None:
            return _empty_target_res(viols + [_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "non-finite output")])
        matched.add(k)
        abs_err += cell[0]
        obs_abs += abs(y)
        record_scored_cell(split, k, has_s, col, y, cell, buckets)
    viols.extend(_target_tail_viols(len(matched), len(obs_map), abs_err, obs_abs, split, col))
    origin_obs_df, origin = orig_spec
    anc, anc_v = _origin_anchors(origin_obs_df, obs_df, keys, col, origin) if (origin_obs_df is not None and obs_map) else (None, [])
    viols.extend(anc_v)
    req_anc = (origin_obs_df is not None) or (origin is not None)
    summary, pers_tot = _target_summary(len(matched), abs_err, obs_abs, covs, crps_v, pers_rows, (anc, req_anc))
    if unseen_s:
        summary["unseen_strata_skipped"] = unseen_s
    return summary, (matched, abs_err, obs_abs, covs, crps_v, s_rows, pers_tot, fit_rows), viols


def _check_finite(pred_df, cols, split):
    viols = []
    for col in cols:
        if pd.api.types.is_bool_dtype(pred_df[col]) or not pd.api.types.is_numeric_dtype(pred_df[col]):
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:{col}", "non-numeric column"))
            continue
        if not np.isfinite(pred_df[col].to_numpy(dtype=float)).all():
            viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "NaN/Inf in predictions"))
    return viols


def _gate_viols(split, pooled_wape, eq_wape, n_rows, policy, existing, **opts):
    independent_oos = bool(opts.pop("independent_oos", False))
    persistence_wape = opts.pop("persistence_wape", None)
    skill_pairs = opts.pop("skill_pairs", None)
    coverage_95 = opts.pop("coverage_95", None)
    if opts:
        raise TypeError(f"_gate_viols() got unexpected keyword argument(s): {sorted(opts)}")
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
    pairs = skill_pairs if skill_pairs is not None else (("", eff_wape, persistence_wape),)
    viols.extend(_persistence_skill_viol(split, pairs, policy, independent_oos=independent_oos))
    viols.extend(holdout_coverage_viol(split, coverage_95, n_rows, policy))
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


def _accum_persistence(p_acc, t_sum, pers_tot):
    if t_sum["persistence_wape"] is None:
        return
    pe, po, me = pers_tot
    p_acc[0] += pe
    p_acc[1] += po
    p_acc[2] += me
    p_acc[3].append(float(t_sum["persistence_wape"]))
    pm = _paired_ratio(me, po)
    if pm is not None:
        p_acc[4].append(pm)


def _summarize_persistence(p_acc, policy):
    tot_pe, tot_po, tot_me, pers, paired_w = p_acc
    pooled_p = _persistence_ratio(tot_pe, tot_po)
    pooled_m = _paired_ratio(tot_me, tot_po) if pooled_p is not None else None
    eq_p = float(np.mean(pers)) if pers else None
    eq_m = float(np.mean(paired_w)) if (eq_p is not None and paired_w) else None
    p_cands = [p for p in (pooled_p, eq_p) if p is not None and math.isfinite(p)]
    pers_m = max(p_cands) if p_cands else None
    pairs = (("pooled", pooled_m, pooled_p), ("equal_group", eq_m, eq_p))
    applicable = [
        (m, p) for _, m, p in pairs
        if p is not None and math.isfinite(p) and p >= policy.persistence_skill_min_wape
        and m is not None and not math.isnan(m)
    ]
    beats = None if not applicable else all(math.isfinite(m) and m <= p for m, p in applicable)
    return pers_m, pooled_p, eq_p, beats, pairs


def _aggregate_targets(pred_groups, obs_df, keys, target_cols, split, policy, orig_spec=(None, None)):
    per_t, all_k, all_cov, all_crps, all_sr, all_fit, wapes, sc_crps, viols = {}, set(), [], [], [], [], [], [], []
    tot_e, tot_o, p_acc = 0.0, 0.0, [0.0, 0.0, 0.0, [], []]
    eff_orig = (None, None) if split == "train" else orig_spec
    dest = (all_k, all_cov, all_crps, all_sr, all_fit, wapes, sc_crps)
    for col in target_cols:
        t_sum, acc, tv = _score_one_target(pred_groups, obs_df, keys, col, split, eff_orig)
        per_t[col] = t_sum
        viols.extend(tv)
        de, do = merge_target_acc(acc, t_sum, dest)
        tot_e += de
        tot_o += do
        _accum_persistence(p_acc, t_sum, acc[6])
    n_r = len(all_k)
    pooled_w = _safe_wape(tot_e, tot_o, n_r)
    eq_w = float(np.mean(wapes)) if wapes else None
    crps_m = float(np.mean(all_crps)) if all_crps else None
    eq_sc_crps = float(np.mean(sc_crps)) if sc_crps else None
    if crps_m is not None and not math.isfinite(crps_m):
        viols.append(_fail(FailureCode.NONFINITE_OUTPUT, f"{split}:crps", "non-finite mean CRPS"))
    per_s = _build_per_stratum(all_sr) if all_sr else {}
    cov_m = float(np.mean(all_cov)) if all_cov else None
    pers_m, pooled_p, eq_p, beats, pairs = _summarize_persistence(p_acc, policy)
    return (n_r, pooled_w, eq_w, cov_m, crps_m, pers_m, per_t, per_s, beats, pooled_p, eq_p, pairs, eq_sc_crps, tuple(all_fit)), viols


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
    **opts: Any,
) -> SplitScoreReport:
    """Score predictive trajectories against observations on WAPE, 95% PI coverage, and CRPS."""
    independent_oos = bool(opts.pop("independent_oos", False))
    origin_obs_df = opts.pop("origin_obs_df", None)
    origin = opts.pop("origin", None)
    if opts:
        raise TypeError(f"score_predictions() got unexpected keyword argument(s): {sorted(opts)}")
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
    stats, viols = _aggregate_targets(groups, obs_df, keys, target_cols, split, policy, (origin_obs_df, origin))
    viols.extend(
        _gate_viols(
            split, stats[1], stats[2], stats[0], policy, viols,
            independent_oos=independent_oos, skill_pairs=stats[11], coverage_95=stats[3],
        )
    )
    return SplitScoreReport(
        split, stats[0], stats[1], stats[2], stats[3], stats[4], stats[5],
        stats[6], tuple(viols), stats[7], stats[8], stats[9], stats[10], stats[12], stats[13],
    )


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
    return replace(rep, violations=rep.violations + tuple(extra))
