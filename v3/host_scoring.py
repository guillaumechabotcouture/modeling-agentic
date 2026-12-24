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

from v3.error_codes import FailureCode, PolicyThresholds, Violation, fail_v, fin_float, viol_to_dict
from v3.eval_protocol import AgentModel
from v3.host_cea import estimand_horizon, summarize_scenarios
from v3.host_data import (
    HostData,
    before_period,
    check_finite_numeric_cols,
    check_period_column,
    infer_pre_period,
    period_cmp_key,
    period_span,
    pick_evenly_spaced_draws,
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
from v3.schema import ManifestV2

__all__ = [
    "PPCReplayConfig",
    "SplitScoreReport",
    "before_period",
    "check_training_ppc_replay",
    "estimand_horizon",
    "infer_pre_period",
    "period_span",
    "resolve_obs_target_cols",
    "resolve_train_ppc_window",
    "score_predictions",
    "summarize_scenarios",
]


def _empirical_crps(samples, obs):
    """Exact O(M log M) empirical CRPS centered to avoid catastrophic cancellation."""
    m = samples.size
    term1 = float(np.mean(np.abs(samples - obs)))
    if m <= 1:
        return term1
    xs = np.sort(samples)
    return max(0.0, term1 - float(np.dot(2.0 * np.arange(m, dtype=float) - float(m - 1), xs - xs[0])) / float(m * m))


def _sv(subj, msg, obs=None, lim=None):
    return fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, subj, msg, obs, lim)


def _opt_mean(vals):
    return float(np.mean(vals)) if vals else None


def _ser_nested(mapping):
    return {
        k: {
            mk: (
                list(map(str, mv)) if isinstance(mv, (list, tuple))
                else int(mv) if mk in ("n_rows", "n_targets") and mv is not None
                else (None if mv is None else str(mv)) if mk in ("unit", "source_type")
                else fin_float(mv)
            )
            for mk, mv in m.items()
        }
        for k, m in mapping.items()
    }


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
    per_stratum: dict[str, dict[str, Any]] = field(default_factory=dict)
    beats_persistence: bool | None = None
    pooled_persistence_wape: float | None = None
    equal_group_persistence_wape: float | None = None
    equal_group_scaled_crps: float | None = None
    fit_rows: tuple[dict[str, Any], ...] = ()
    n_periods: int = 0
    small_n_warning: bool = False
    units_mixed: bool = False
    pooled_wape_refused_reason: str | None = None
    by_source_type: dict[str, dict[str, Any]] = field(default_factory=dict)
    rel_ci_width: float | None = None
    signed_bias: float | None = None
    collapse_frac: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-safe plain dictionary."""
        sc_nonfin = self.equal_group_scaled_crps is not None and not math.isfinite(float(self.equal_group_scaled_crps))
        return (
            {
                f: fin_float(getattr(self, f))
                for f in (
                    "pooled_wape", "equal_group_wape", "coverage_95", "mean_crps", "equal_group_scaled_crps",
                    "persistence_wape", "pooled_persistence_wape", "equal_group_persistence_wape",
                    "rel_ci_width", "signed_bias", "collapse_frac",
                )
            }
            | {name: _ser_nested(getattr(self, name)) for name in ("per_target", "per_stratum", "by_source_type")}
            | {
                "split": self.split, "n_rows": int(self.n_rows), "n_periods": int(self.n_periods),
                "small_n_warning": bool(self.small_n_warning), "units_mixed": bool(self.units_mixed),
                "pooled_wape_refused_reason": self.pooled_wape_refused_reason,
                "scaled_crps_nonfinite": sc_nonfin, "beats_persistence": self.beats_persistence,
                "violations": [viol_to_dict(v) for v in self.violations], "fit_rows": [dict(r) for r in self.fit_rows],
            }
        )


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


def _validate_inputs(pred_df, obs_df, split, target_cols, period_col):
    for tag, df, msg in (("pred", pred_df, "empty predictions"), ("obs", obs_df, "empty observations")):
        if not isinstance(df, pd.DataFrame) or df.empty:
            return [], [_sv(f"{split}:{tag}", msg)]
    if not target_cols:
        return [], [_sv(f"{split}:targets", "no target_cols")]
    if period_col not in pred_df.columns or period_col not in obs_df.columns:
        return [], [_sv(f"{split}:period", f"missing {period_col!r}")]
    need_s = "stratum" in obs_df.columns and "stratum" not in pred_df.columns
    viols = [_sv(f"{split}:stratum", "pred_df missing stratum")] if need_s else []
    for tag, df in (("pred_cols", pred_df), ("obs_cols", obs_df)):
        if miss := [c for c in target_cols if c not in df.columns]:
            viols.append(_sv(f"{split}:{tag}", f"missing {miss}"))
    if not viols:
        viols.extend(check_period_column(obs_df, period_col, f"{split}:obs_period"))
        viols.extend(check_period_column(pred_df, period_col, f"{split}:pred_period"))
    if "scenario" in pred_df.columns and "scenario" not in obs_df.columns and int(pred_df["scenario"].nunique(dropna=False)) > 1:
        viols.append(_sv(f"{split}:scenario", "multiple scenarios"))
    keys = [period_col, "stratum"] if ("stratum" in pred_df.columns and "stratum" in obs_df.columns) else [period_col]
    return keys, viols


def _collapse_unstratified_pred(pred_df, obs_df, target_cols, period_col):
    """If predictions are stratified but observations are aggregate, sum across strata per (draw, seed, period)."""
    if "stratum" not in pred_df.columns or "stratum" in obs_df.columns:
        return pred_df
    grp_cols = [c for c in ("scenario", "draw_id", "seed", period_col) if c in pred_df.columns] or [period_col]
    return pred_df.groupby(grp_cols, sort=False, as_index=False)[list(target_cols)].sum()


def _origin_cutoff(obs_src, pcol, origin):
    if origin is not None:
        return (_safe_pkey(origin), True)
    raw_p = obs_src[pcol].tolist() if isinstance(obs_src, pd.DataFrame) else [k[0] for k in obs_src]
    pks = [pk for pv in raw_p if (pk := _safe_pkey(pv)) is not None]
    return (min(pks), False) if pks and len({p[0] for p in pks}) == 1 else (None, False)


def _bad_num_col(df, col, subj):
    bad = pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col])
    return _sv(subj, "non-numeric/bool observations") if bad else None


def _parse_num_val(raw_y, subj):
    if pd.isna(raw_y):
        return None, None
    if isinstance(raw_y, (bool, np.bool_)):
        return None, _sv(subj, "bool value in observations")
    yv = float(raw_y)
    if not math.isfinite(yv):
        return None, fail_v(FailureCode.NONFINITE_OUTPUT, subj, "non-finite observations")
    return yv, None


def _row_triples(df, pcol, col, has_s):
    return zip(df[pcol].tolist(), df["stratum"].tolist() if has_s else [None] * len(df), df[col].tolist())


def _scan_origin_rows(df, pcol, col, cut_pk, inc, has_s):
    subj, o_has_s = f"origin:{col}", "stratum" in df.columns
    seen, by_sv = set(), {}
    for pv, sv, raw_y in _row_triples(df, pcol, col, o_has_s):
        pk = _safe_pkey(pv)
        if pk is None or pk[0] != cut_pk[0]:
            return None, [_sv(subj, f"invalid/mismatched period {pv!r}")]
        if pk > cut_pk if inc else pk >= cut_pk:
            continue
        if o_has_s and pd.isna(sv):
            return None, [_sv(subj, "null stratum")]
        okey = (pk, sv) if o_has_s else (pk,)
        if okey in seen:
            return None, [_sv(subj, f"duplicate origin key {okey}")]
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
        return None, [_sv(subj, "origin_obs_df must be a DataFrame")]
    pcol, has_s = keys[0], len(keys) > 1
    if origin_obs_df.empty or not {pcol, col, *(["stratum"] if has_s else [])}.issubset(origin_obs_df.columns):
        return None, []
    if (err := _bad_num_col(origin_obs_df, col, subj)) is not None:
        return None, [err]
    cut_pk, inc = _origin_cutoff(obs_src, pcol, origin)
    if cut_pk is None:
        return None, [_sv(subj, "invalid origin or split period")]
    return _scan_origin_rows(origin_obs_df, pcol, col, cut_pk, inc, has_s)


def _persistence_totals(rows, anchors=None, *, require_anchor=False):
    by_s: dict[Any, list[tuple[Any, float, float]]] = {}
    for row in rows:
        by_s.setdefault(row[1], []).append((row[0], row[2], float(row[3]) if len(row) > 3 else 0.0))
    err_s, den_s, mod_s = 0.0, 0.0, 0.0
    for s_val, entries in by_s.items():
        ordered = sorted(entries, key=lambda item: period_cmp_key(item[0]))
        has_anc = anchors is not None and s_val in anchors
        if not has_anc and (require_anchor or len(ordered) < 2):
            continue
        anc = anchors[s_val] if has_anc else ordered[0][1]
        for _, y_v, m_e in ordered[0 if has_anc else 1:]:
            err_s += abs(anc - y_v)
            den_s += abs(y_v)
            mod_s += m_e
    return err_s, den_s, mod_s


def _safe_ratio(num, den, *, inf_on_nonfin=False, n_rows=None):
    if n_rows == 0:
        return None
    if not (math.isfinite(num) and math.isfinite(den)):
        return float("inf") if (inf_on_nonfin and (n_rows is not None or (math.isfinite(den) and den > 0.0))) else None
    if den <= 0.0:
        return (0.0 if num == 0.0 else float("inf")) if (n_rows is not None and den == 0.0) else None
    return float(num / den)


def _persistence_ratio(err_s, den_s):
    return _safe_ratio(err_s, den_s)


def _paired_ratio(num_s, den_s):
    return _safe_ratio(num_s, den_s, inf_on_nonfin=True)


def _obs_lookup(obs_df, keys, col, split):
    subj = f"{split}:{col}"
    if (err := _bad_num_col(obs_df, col, subj)) is not None:
        return {}, [err]
    obs_map, viols, p_kind = {}, [], None
    pcol, has_s = keys[0], len(keys) > 1
    for pv, sv, raw_y in _row_triples(obs_df, pcol, col, has_s):
        if pd.isna(raw_y):
            continue
        pk = _safe_pkey(pv)
        if pk is None or (p_kind is not None and pk[0] != p_kind):
            return {}, [_sv(subj, f"invalid/mixed period {pv!r}")]
        p_kind = pk[0]
        yv, verr = _parse_num_val(raw_y, subj)
        if verr is not None:
            if verr.code == FailureCode.NONFINITE_OUTPUT:
                viols.append(verr)
                continue
            return {}, [verr]
        key = (pv, sv) if has_s else (pv,)
        if key in obs_map:
            return {}, [_sv(subj, f"duplicate observation key {key}")]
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


def _target_summary(n_r, abs_err, obs_abs, covs, crps_v, pers_rows, anc_spec=(None, False)):
    anchors, req_anc = anc_spec
    pe, po, me = _persistence_totals(pers_rows, anchors, require_anchor=req_anc) if n_r >= 1 else (0.0, 0.0, 0.0)
    m_crps = _opt_mean(crps_v)
    return {
        "n_rows": n_r, "wape": _safe_ratio(abs_err, obs_abs, inf_on_nonfin=True, n_rows=n_r),
        "coverage_95": _opt_mean(covs), "mean_crps": m_crps,
        "scaled_crps": compute_scaled_crps(m_crps, obs_abs, n_r), "persistence_wape": _safe_ratio(pe, po),
    }, (pe, po, me)


def _empty_target_res(viols):
    return _target_summary(0, 0.0, 0.0, [], [], [])[0], (set(), 0.0, 0.0, [], [], [], (0.0, 0.0, 0.0), []), viols


def _target_tail_viols(n_m, n_o, abs_err, obs_abs, split, col):
    viols = []
    if n_m < n_o:
        viols.append(_sv(f"{split}:{col}:coverage", f"incomplete predictions: matched {n_m}/{n_o} observed cells", float(n_m), float(n_o)))
    if not math.isfinite(abs_err + obs_abs):
        viols.append(fail_v(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "score aggregation overflow"))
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
            return _empty_target_res(viols + [fail_v(FailureCode.NONFINITE_OUTPUT, f"{split}:{col}", "non-finite output")])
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


def _rolling_wape_limit(policy, skill_pairs, persistence_wape, eff_wape, is_ind):
    if not is_ind:
        return policy.rolling_wape_max
    pers_vals = [fp for _, _, p in (skill_pairs or (("", eff_wape, persistence_wape),)) if (fp := fin_float(p)) is not None]
    return max(policy.rolling_wape_max, max(pers_vals)) if pers_vals else policy.rolling_wape_max


def _gate_viols(split, pooled_wape, eq_wape, n_rows, policy, existing, **opts):
    independent_oos = bool(opts.pop("independent_oos", False))
    persistence_wape = opts.pop("persistence_wape", None)
    skill_pairs = opts.pop("skill_pairs", None)
    coverage_95 = opts.pop("coverage_95", None)
    n_periods = opts.pop("n_periods", None)
    if opts:
        raise TypeError(f"_gate_viols() got unexpected keyword argument(s): {sorted(opts)}")
    viols = []
    if n_rows == 0 and not existing:
        viols.append(_sv(f"{split}:alignment", "zero matched obs rows"))
    cands = [w for w in (pooled_wape, eq_wape) if w is not None]
    has_nonfin = any(not math.isfinite(w) for w in cands)
    eff_wape = float("inf") if has_nonfin else max(cands, default=None)
    if split == "train" and eff_wape is not None and (has_nonfin or eff_wape > policy.train_wape_max):
        msg = f"train WAPE {eff_wape:.4f} > {policy.train_wape_max}"
        viols.append(fail_v(FailureCode.TRAIN_FIT_FAIL, "train:wape", msg, fin_float(eff_wape), policy.train_wape_max))
    if split == "rolling" and eff_wape is not None:
        is_ind = independent_oos and not has_nonfin
        eff_lim = _rolling_wape_limit(policy, skill_pairs, persistence_wape, eff_wape, is_ind)
        if has_nonfin or eff_wape > eff_lim:
            code = FailureCode.OOS_ROLLING_FIT_RESTRICT if is_ind else FailureCode.ROLLING_FIT_FAIL
            msg = f"{'independent OOS ' if is_ind else ''}rolling WAPE {eff_wape:.4f} > {eff_lim:.4g}"
            viols.append(fail_v(code, "rolling:wape", msg, fin_float(eff_wape), eff_lim))
    pairs = skill_pairs if skill_pairs is not None else (("", eff_wape, persistence_wape),)
    viols.extend(_persistence_skill_viol(split, pairs, policy, independent_oos=independent_oos))
    viols.extend(holdout_coverage_viol(split, coverage_95, n_rows, policy, n_periods=n_periods))
    return viols


def _build_per_stratum(s_rows):
    by_s: dict[str, list[Any]] = {}
    for sid, err, ay, cov, crps in s_rows:
        ent = by_s.setdefault(sid, [0.0, 0.0, [], []])
        ent[0] += err
        ent[1] += ay
        ent[2].append(cov)
        ent[3].append(crps)
    return {
        sid: {
            "n_rows": len(covs), "wape": _safe_ratio(ae, oa, inf_on_nonfin=True, n_rows=len(covs)),
            "coverage_95": _opt_mean(covs), "mean_crps": _opt_mean(crps_v),
        }
        for sid, (ae, oa, covs, crps_v) in sorted(by_s.items())
    }


def _accum_persistence(p_acc, t_sum, pers_tot):
    if (pw := t_sum["persistence_wape"]) is None:
        return
    for i in range(3):
        p_acc[i] += pers_tot[i]
    p_acc[3].append(float(pw))
    if (pm := _safe_ratio(pers_tot[2], pers_tot[1], inf_on_nonfin=True)) is not None:
        p_acc[4].append(pm)


def _diag_metrics(fit_rows):
    if not fit_rows:
        return None, None, None
    oa = cw = bs = 0.0
    cn = 0
    for r in fit_rows:
        y, m = r["observed"], r["modeled"]
        oa += abs(y)
        cw += r["ci_high"] - r["ci_low"]
        bs += m - y
        cn += abs(y) > 1e-6 and abs(m) <= 1e-6 * max(1.0, abs(y))
    return _safe_ratio(cw, oa), _safe_ratio(bs, oa), cn / len(fit_rows)


def _build_by_source_type(target_cols, per_t, cov_by_col, t_meta):
    return {
        st: {
            "n_targets": len(cols),
            "equal_group_wape": _opt_mean([w for c in cols if (w := fin_float(per_t[c]["wape"])) is not None]),
            "coverage_95": _opt_mean([v for c in cols for v in cov_by_col[c]]),
            "equal_group_scaled_crps": _opt_mean([s for c in cols if (s := fin_float(per_t[c]["scaled_crps"])) is not None]),
        }
        for st in ("measured", "modelled")
        if (cols := [c for c in target_cols if (t := t_meta.get(c)) is not None and t.source_type == st])
    }


def _summarize_persistence(p_acc, policy, *, units_mixed=False):
    tot_pe, tot_po, tot_me, pers, paired_w = p_acc
    pooled_p = None if units_mixed else _persistence_ratio(tot_pe, tot_po)
    pooled_m = _paired_ratio(tot_me, tot_po) if pooled_p is not None else None
    eq_p = _opt_mean(pers)
    eq_m = _opt_mean(paired_w) if eq_p is not None else None
    pairs = (("equal_group", eq_m, eq_p),) if units_mixed else (("pooled", pooled_m, pooled_p), ("equal_group", eq_m, eq_p))
    app = [
        (m, fp) for _, m, p in pairs
        if (fp := fin_float(p)) is not None and fp >= policy.persistence_skill_min_wape and m is not None and not math.isnan(m)
    ]
    beats = None if not app else all(math.isfinite(m) and m <= p for m, p in app)
    return max((fp for _, _, p in pairs if (fp := fin_float(p)) is not None), default=None), pooled_p, eq_p, beats, pairs


def _score_loop(pred_groups, obs_df, keys, target_cols, split, loop_ctx):
    eff_orig, t_meta = loop_ctx
    per_t, cov_by_col, viols, tot_e, tot_o, p_acc = {}, {}, [], 0.0, 0.0, [0.0, 0.0, 0.0, [], []]
    dest = (set(), [], [], [], [], [], [])
    for col in target_cols:
        t_sum, acc, tv = _score_one_target(pred_groups, obs_df, keys, col, split, eff_orig)
        t_sum["rel_ci_width"], t_sum["signed_bias"], t_sum["collapse_frac"] = _diag_metrics(acc[7])
        if (tspec := t_meta.get(col)) is not None:
            if tspec.unit is not None:
                t_sum["unit"] = tspec.unit
            if tspec.source_type is not None:
                t_sum["source_type"] = tspec.source_type
        per_t[col], cov_by_col[col] = t_sum, acc[3]
        viols.extend(tv)
        de, do = merge_target_acc(acc, t_sum, dest)
        tot_e, tot_o = tot_e + de, tot_o + do
        _accum_persistence(p_acc, t_sum, acc[6])
    return per_t, cov_by_col, viols, tot_e, tot_o, p_acc, dest


def _aggregate_targets(pred_groups, obs_df, keys, target_cols, split, policy, orig_spec=(None, None)):
    eff_orig = (None, None) if split == "train" else (orig_spec[0], orig_spec[1])
    man = orig_spec[2] if len(orig_spec) > 2 else None
    t_meta = {t.target_id: t for t in man.targets} if man is not None else {}
    units_mixed = len({t.unit.strip() for c in target_cols if (t := t_meta.get(c)) is not None and t.unit and t.unit.strip()}) > 1
    per_t, cov_by_col, viols, tot_e, tot_o, p_acc, dest = _score_loop(
        pred_groups, obs_df, keys, target_cols, split, (eff_orig, t_meta)
    )
    all_k, all_cov, all_crps, all_sr, all_fit, wapes, sc_crps = dest
    n_r, n_periods = len(all_k), len({k[0] for k in all_k})
    crps_m = _opt_mean(all_crps)
    if crps_m is not None and not math.isfinite(crps_m):
        viols.append(fail_v(FailureCode.NONFINITE_OUTPUT, f"{split}:crps", "non-finite mean CRPS"))
    pers_m, pooled_p, eq_p, beats, pairs = _summarize_persistence(p_acc, policy, units_mixed=units_mixed)
    pooled_w = None if units_mixed else _safe_ratio(tot_e, tot_o, inf_on_nonfin=True, n_rows=n_r)
    head7 = (n_r, pooled_w, _opt_mean(wapes), _opt_mean(all_cov), crps_m, pers_m, per_t)
    tail14 = (
        _build_per_stratum(all_sr) if all_sr else {}, beats, pooled_p, eq_p, _opt_mean(sc_crps), tuple(all_fit),
        n_periods, split in ("rolling", "holdout") and 0 < n_periods < int(policy.holdout_min_rows),
        units_mixed, "mixed_target_units" if units_mixed else None,
        _build_by_source_type(target_cols, per_t, cov_by_col, t_meta), *_diag_metrics(all_fit),
    )
    return head7, tail14, pairs, viols


def _check_pred_grid(pred_df, split, period_col):
    key_cols = [c for c in ("scenario", "draw_id", "seed", period_col, "stratum") if c in pred_df.columns]
    if key_cols and pred_df.duplicated(subset=key_cols).any():
        return [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:pred_grid", f"duplicate prediction rows on {key_cols}")]
    if "draw_id" in pred_df.columns:
        per_cell = [c for c in (period_col, "stratum") if c in pred_df.columns]
        counts = pred_df.groupby(per_cell, sort=False).size()
        if int(counts.nunique()) > 1:
            return [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, f"{split}:pred_grid", "inconsistent draw counts across cells")]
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
    manifest = opts.pop("manifest", None)
    if opts:
        raise TypeError(f"score_predictions() got unexpected keyword argument(s): {sorted(opts)}")
    keys, s_viols = _validate_inputs(pred_df, obs_df, split, target_cols, period_col)
    if pre_v := s_viols or _check_pred_grid(pred_df, split, period_col) or check_finite_numeric_cols(
        pred_df, target_cols, split, nan_msg="NaN/Inf in predictions"
    ):
        return _empty_report(split, pre_v)
    norm_pred = _collapse_unstratified_pred(pred_df, obs_df, target_cols, period_col)
    groups = {(k if isinstance(k, tuple) else (k,)): g for k, g in norm_pred.groupby(keys, sort=False)}
    head7, tail14, pairs, viols = _aggregate_targets(groups, obs_df, keys, target_cols, split, policy, (origin_obs_df, origin, manifest))
    viols.extend(
        _gate_viols(
            split, head7[1], head7[2], head7[0], policy, viols,
            independent_oos=independent_oos, skill_pairs=pairs, coverage_95=head7[3], n_periods=tail14[6],
        )
    )
    return SplitScoreReport(split, *head7, tuple(viols), *tail14)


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
        return _empty_report("train", [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:draws", "empty draws")])
    t_cols = resolve_obs_target_cols(manifest, cfg.obs_df, cfg.target_cols, prefer_observable=True)
    if not t_cols:
        return _empty_report("train", [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:targets", "no obs targets")])
    try:
        pred = model.forecast_batch(
            pick_evenly_spaced_draws(draws, cfg.max_draws), data, origin=cfg.origin, horizon=int(cfg.horizon),
            scenarios=(cfg.baseline_scenario,), seeds=(int(cfg.seed),), overrides=None,
        )
    except Exception as exc:
        code = getattr(exc, "failure_code", FailureCode.CLEANROOM_REPLAY_MISMATCH)
        return _empty_report("train", [fail_v(code, "train_ppc:exec", f"training PPC replay failed: {exc}")])
    if not isinstance(pred, pd.DataFrame) or pred.empty:
        return _empty_report("train", [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:pred", "empty forecast")])
    if "scenario" in pred.columns:
        pred = pred.loc[pred["scenario"] == cfg.baseline_scenario].copy()
    extra_cols = [t.target_id for t in manifest.targets if t.target_id in pred.columns and t.target_id not in t_cols]
    extra = check_finite_numeric_cols(pred, extra_cols, "train", nan_msg="NaN/Inf in predictions")
    rep = score_predictions(pred, cfg.obs_df, split="train", target_cols=t_cols, policy=policy, manifest=manifest)
    if not extra:
        return rep
    return replace(rep, violations=rep.violations + tuple(extra))
