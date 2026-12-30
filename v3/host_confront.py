"""Layer-1 external trial confrontation, fixed-assumption sensitivity sweeps, and CEA tier caps."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, ClaimTier, FailureCode, Violation, fail_v, fin_float, viol_to_dict
from v3.host_cea import _q3, _run_estimand, _sf, estimand_horizon, summarize_scenarios, validate_estimand_windows
from v3.host_data import pick_evenly_spaced_draws
from v3.lib.v5_audit_helpers import filter_scenarios_after_origin, is_valid_evidence_ref
from v3.schema import ManifestV2, SchemaError, TrialSpec

__all__ = [
    "derive_cea_caps", "effective_trials", "evaluate_trial_confrontation", "run_holdout_m3b",
    "run_stage2a_preview_cea", "sweep_fixed_assumptions",
]

_TSEV = (ClaimTier.CERTIFIED, ClaimTier.DIRECTIONAL, ClaimTier.EXPLORATORY, ClaimTier.WITHHELD)
_RATIO_U = frozenset({"ratio", "proportion", "fraction", "prop"})
_RR_U = _RATIO_U | frozenset({"pct", "percent", "%", "percentage"})
_OBS_K = ("observed_point", "observed_ci_low", "observed_ci_high")
_TNULL = (
    "source_ref", *_OBS_K, "modeled_point", "modeled_ci_low", "modeled_ci_high",
    "ci_overlap", "standardized_gap", "post_hoc_achievability",
)


def _txt(r, k):
    v = r.get(k)
    return "" if v is None or v != v else str(v).strip()


def _opt_b(tr_v, row_v, rn):
    if tr_v is not None:
        return tr_v
    if not isinstance(row_v, str):
        return row_v if row_v == row_v else None
    s = row_v.strip()
    if not s or (fv := fin_float(s)) is None or (not rn and len(s) == 4 and s.isdigit()):
        return s or None
    return int(fv) if fv.is_integer() and "." not in s else fv


def _row_ok(r, tr):
    if _txt(r, "trial_id") != tr.trial_id:
        return False
    ep, es = _txt(r, "endpoint"), _txt(r, "estimand_id")
    has_es = bool(r.get("has_explicit_estimand_id", es))
    return (not has_es or es == tr.estimand_id) and (
        ep == tr.endpoint.strip() if tr.endpoint is not None else (has_es or ep == tr.estimand_id)
    )


def _is_num_period(est, scen_df):
    ref = est.period_start if est and est.period_start is not None else (
        scen_df["period"].iloc[0] if isinstance(scen_df, pd.DataFrame) and not scen_df.empty else None
    )
    return isinstance(ref, (int, float, np.number)) and not isinstance(ref, bool)


def _heldout_obs(tr, rows, est, scen_df):
    hits = [r for r in (rows or ()) if _row_ok(r, tr)]
    if len(hits) != 1:
        raise SchemaError(f"{'Ambiguous' if hits else 'Missing'} sealed trial row for {tr.trial_id!r}")
    r = hits[0]
    vals = [fin_float(r.get(k)) for k in _OBS_K]
    src = _txt(r, "source_ref") or tr.source_ref or ""
    if None in vals or not (vals[1] <= vals[0] <= vals[2]) or not src:
        raise SchemaError(f"Invalid sealed trial row for {tr.trial_id!r}")
    obs = {
        **dict(zip(_OBS_K, vals)), "source_ref": src,
        **({"endpoint": ep} if (ep := tr.endpoint or _txt(r, "endpoint")) else {}),
        **{k: int(v) if k != "p_value" and v.is_integer() else v
           for k in ("n_clusters", "n_enrolled", "p_value") if (v := fin_float(r.get(k))) is not None},
    }
    rn = _is_num_period(est, scen_df)
    return obs, (
        tr.unit or _txt(r, "unit") or None, tr.stratum or _txt(r, "stratum") or None,
        _opt_b(tr.period_start, r.get("period_start"), rn), _opt_b(tr.period_end, r.get("period_end"), rn),
    )


def _unit_scale(est, tr_u, eff_u):
    tl, el = tr_u.lower(), eff_u.lower()
    if est.contrast != "relative_reduction":
        return False, (f"unit_mismatch:{tr_u}!={eff_u}" if tr_u and eff_u and tr_u != eff_u else None)
    if (tl and tl not in _RR_U) or (el and el not in _RR_U):
        return False, f"unit_mismatch:{tr_u}!={eff_u}"
    return bool((tl in _RATIO_U) or (not tl and el in _RATIO_U)), (None if (tl or el) else "ambiguous_relative_reduction_unit")


def _trial_arr(est, t_map, scen_df, baseline, meta):
    if est is None:
        return None, "missing_estimand"
    tr_u, tr_s, p0, p1 = meta
    eff_u = (est.unit or getattr(t_map.get(est.target_id), "unit", None) or "").strip()
    div100, u_err = _unit_scale(est, (tr_u or "").strip(), eff_u)
    if u_err:
        return None, u_err
    if tr_s is not None and est.stratum is not None and tr_s.strip() != est.stratum.strip():
        return None, f"stratum_mismatch:{tr_s}!={est.stratum}"
    if not isinstance(scen_df, pd.DataFrame) or scen_df.empty:
        return None, "empty_scenarios"
    eff = replace(
        est, stratum=est.stratum if tr_s is None else tr_s,
        period_start=est.period_start if p0 is None else p0, period_end=est.period_end if p1 is None else p1,
    )
    arr, _, err = _run_estimand(scen_df, eff, baseline, t_map)
    if err or arr is None or not arr.size or not np.isfinite(arr).all():
        return None, err or "empty_modeled_draws"
    return (arr / 100.0 if div100 else arr), None


def _compare_trial(tr, rec, arr):
    m_pt, m_lo, m_hi = _q3(arr)
    o_pt, o_lo, o_hi = (rec[k] for k in _OBS_K)
    ov = max(m_lo, o_lo) <= min(m_hi, o_hi)
    se_o = max((o_hi - o_lo) / 3.919928, 1e-12)
    se_m = max((m_hi - m_lo) / 3.919928, float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 1e-12)
    z, inv = abs(m_pt - o_pt) / math.hypot(se_o, se_m), (o_pt * m_pt < 0.0 and not ov)
    pha = float(np.mean((arr >= o_lo) & (arr <= o_hi)))
    disjoint = float(np.max(arr)) < o_lo or float(np.min(arr)) > o_hi
    ach_st = "structurally_unachievable" if (not ov and disjoint) else ("not_evaluated" if disjoint else "within_posterior_support")
    rec.update(zip(("status", "reason", *_TNULL[4:], "sign_inverted", "post_hoc_achievability_status"), (
        "consistent" if ov else "contradicted", None if ov else ("sign_inverted" if inv else "ci_disjoint"),
        m_pt, m_lo, m_hi, ov, z, pha, inv, ach_st,
    )))
    return [] if ov else [Violation(
        FailureCode.OOS_ROLLING_FIT_RESTRICT, CheckState.FAIL, f"trial:{tr.trial_id}", None, None, tuple(tr.affected_claims),
        f"trial {tr.trial_id} contradicted {tr.estimand_id}" + ("; sign_inverted" if inv else ""),
    )]


def _eval_one_trial(tr, scen_df, est_map, t_map, baseline, trial_rows, is_holdout):
    rec = {
        **dict.fromkeys(_TNULL), "trial_id": tr.trial_id, "estimand_id": tr.estimand_id, "is_heldout": bool(tr.is_heldout),
        "status": "incomparable", "reason": None, "sign_inverted": False,
        "post_hoc_achievability_status": "not_evaluated", "affected_claims": list(tr.affected_claims),
        **({"endpoint": tr.endpoint} if tr.endpoint is not None else {}),
    }
    if tr.is_heldout and not is_holdout:
        rec.update(status="sealed_unopened", reason="sealed_unopened", source_ref=tr.source_ref)
        return rec, []
    est = est_map.get(tr.estimand_id)
    obs, meta = _heldout_obs(tr, trial_rows, est, scen_df) if tr.is_heldout else (
        dict(zip(_OBS_K, (tr.observed_point, tr.observed_ci_low, tr.observed_ci_high)), source_ref=str(tr.source_ref)),
        (tr.unit, tr.stratum, tr.period_start, tr.period_end),
    )
    rec.update(obs)
    arr, reason = _trial_arr(est, t_map, scen_df, baseline, meta)
    if reason or arr is None:
        rec["reason"] = f"{reason}:{tr.estimand_id}" if reason == "missing_estimand" else reason
        return rec, []
    return rec, _compare_trial(tr, rec, arr)


def _tc_rep(recs, skipped=False, ignored_ho=()):
    st = [r["status"] for r in recs]
    return {
        "n_trials": len(recs), "n_consistent": st.count("consistent"), "n_contradicted": st.count("contradicted"),
        "n_incomparable": st.count("incomparable"),
        "sign_inverted_claims": sorted({c for r in recs if r["sign_inverted"] for c in r["affected_claims"]}),
        "sign_inverted_any": any(r["sign_inverted"] for r in recs), "trials": recs,
        **({"skipped": True} if skipped else {}),
        **({"ignored_builder_heldout_trials": list(ignored_ho)} if ignored_ho else {}),
    }


def effective_trials(
    trial_specs: Sequence[TrialSpec], manifest_trials: Sequence[TrialSpec]
) -> tuple[tuple[TrialSpec, ...], tuple[str, ...]]:
    """Resolve authoritative trials; host held-out specs exclusively govern sealed trials."""
    host = {t.trial_id: t for t in trial_specs}
    host_has_ho = any(t.is_heldout for t in host.values())
    kept, ignored_ho = list(host.values()), []
    for t in manifest_trials:
        if t.trial_id in host:
            continue
        if host_has_ho and t.is_heldout:
            ignored_ho.append(t.trial_id)
            continue
        kept.append(t)
    return tuple(kept), tuple(ignored_ho)


def evaluate_trial_confrontation(
    scen_df: pd.DataFrame,
    manifest: ManifestV2,
    *,
    baseline_scenario: str,
    trial_specs: Sequence[TrialSpec] = (),
    trial_rows: Sequence[Mapping[str, Any]] | None = None,
    is_holdout: bool = False,
    origin: Any = None,
) -> tuple[dict[str, Any], list[Violation]]:
    """Confront modeled estimand posteriors against published and sealed external trial benchmarks."""
    host = {t.trial_id: t for t in trial_specs}
    merged, ignored_ho = effective_trials(trial_specs, manifest.trials)
    if not merged:
        return _tc_rep([], ignored_ho=ignored_ho), []
    viols = [_sf(f"trial:{t.trial_id}", f"manifest.trials cannot redefine host trial {t.trial_id!r}")
             for t in manifest.trials if t.trial_id in host and t != host[t.trial_id]]
    if origin is not None and isinstance(scen_df, pd.DataFrame) and not scen_df.empty:
        scen_df, orig_v = filter_scenarios_after_origin(scen_df, origin)
        viols.extend(orig_v)
    est_map, t_map = {e.estimand_id: e for e in manifest.estimands}, {t.target_id: t for t in manifest.targets}
    recs = []
    for tr in merged:
        rec, tv = _eval_one_trial(tr, scen_df, est_map, t_map, baseline_scenario, trial_rows, is_holdout)
        recs.append(rec)
        viols.extend(tv)
    return _tc_rep(recs, ignored_ho=ignored_ho), viols


def _sum_cfg(df, manifest, cfg, scens):
    return summarize_scenarios(
        df, manifest, baseline_scenario=cfg.baseline_scenario, discount_rate=cfg.discount_rate,
        periods_per_year=cfg.periods_per_year, expected_scenarios=scens, origin=cfg.origin,
    )


def _un_rec(p, reason=None, **kw):
    ref = (p.evidence_ref or "").strip()
    return {
        "name": p.name, "value": p.value, "lower": p.lower, "upper": p.upper, "unit": p.unit,
        "hypothesis_ids": list(p.hypothesis_ids) if p.hypothesis_ids is not None else None,
        "evidence_ref": p.evidence_ref, "grounded": bool(is_valid_evidence_ref(ref) and ref.lower() != "assumption"),
        "swept": reason is None, "reason": reason, "frontier_flipped": False, "contrast_sign_flipped": False, **kw,
    }


def _sweep_out(all_f, swept, recs, reason=None):
    full = [*recs, *(_un_rec(p, "truncated_at_8") for p in all_f[len(recs):])] if len(recs) < len(all_f) else recs
    d = {"n_assumptions": len(all_f), "swept": swept, "truncated_at_8": len(all_f) > 8, "assumptions": full}
    return {**d, "failed": True, "reason": reason} if reason else d


def _health_contrast_map(df_o, cea_o, manifest, base_sc):
    h_tids = {t.target_id for t in manifest.targets if t.kind == "health_flow"}
    decl_eids = {e.estimand_id for e in manifest.estimands}
    cm = {}
    for r in cea_o.get("estimands") or ():
        if (
            r.get("contrast") == "level" or r.get("status") != "produced"
            or (pt := fin_float(r.get("point"))) is None or r.get("source_kind") == "cost_flow"
        ):
            continue
        is_h = (
            r.get("source_kind") == "health_flow" or r.get("target_id") in h_tids
            or (r.get("source_kind") == "event_metric" and r.get("direction") in ("benefit", "burden"))
        )
        if is_h:
            arm = next((s for s in (r.get("scenario"), r.get("comparator")) if s and s != base_sc), r.get("scenario"))
            cm[("e", arm, r["estimand_id"])] = (pt, fin_float(r.get("ci_low")), fin_float(r.get("ci_high")))
    if not df_o.empty:
        # _default_contrast_rows emits only contrast_averted / contrast_pct_reduction for health targets.
        cm.update({
            ("c", r.scenario, r.target_id): (pt, fin_float(r.ci_low), fin_float(r.ci_high))
            for r in df_o.itertuples(index=False)
            if r.units_or_kind in ("contrast_averted", "contrast_pct_reduction")
            and r.target_id not in decl_eids and (pt := fin_float(r.point)) is not None
        })
    return cm


def _has_definite_sign(triple):
    pt, lo_v, hi_v = triple
    return pt is not None and pt != 0.0 and lo_v is not None and hi_v is not None and (lo_v * hi_v > 0.0)


def _eval_sweep_block(bout, idx, n_sub, manifest, cfg_d):
    lo = idx * n_sub
    sub = bout[bout["draw_id"].between(lo, lo + n_sub - 1)].copy()
    if sub.empty or set(dids := sub["draw_id"].astype(int) - lo) != set(range(n_sub)):
        return False, False, [], {}
    sub["draw_id"] = dids
    df_o, cea_o, sv = summarize_scenarios(sub, manifest, **cfg_d)
    return (
        (not sv), bool(cea_o.get("available")), list(cea_o.get("frontier_strategies") or ()),
        _health_contrast_map(df_o, cea_o, manifest, cfg_d["baseline_scenario"]),
    )


def _sweep_batch(sub, params, shid):
    blocks, app, has_h = [sub.copy()], [], "hypothesis_id" in sub.columns
    for p in params:
        m = (
            np.ones(len(sub), dtype=bool) if p.hypothesis_ids is None
            else (sub["hypothesis_id"].isin(p.hypothesis_ids).to_numpy() if has_h else np.full(len(sub), shid in p.hypothesis_ids))
        )
        app.append(bool(np.any(m)))
        for val in (p.lower, p.upper):
            blk = sub.copy()
            existing = blk[p.name].to_numpy() if p.name in blk.columns else np.nan
            blk[p.name] = np.where(m, val, existing)
            blocks.append(blk)
    return pd.concat(blocks, ignore_index=True), app


def _contrast_sign_flipped(bc, lc, hc, common, primary_scens, *, has_cea):
    keys = [k for k in common if k[1] in primary_scens] if has_cea else list(common)
    return any(
        _has_definite_sign(bc[k]) and (bv := cm[k][0]) is not None and bc[k][0] * bv < 0.0
        for cm in (lc, hc)
        for k in keys
    )


def _sweep_recs(bout, n_sub, manifest, cfg_d, params, app, ref_frontier=None):
    pairs = [_eval_sweep_block(bout, j, n_sub, manifest, cfg_d) for j in range(1 + 2 * len(params))]
    b_ok, b_av, bf, bc = pairs[0]
    has_cea = bool(b_av or ref_frontier is not None)
    eff_fr = ref_frontier if ref_frontier is not None else (bf if b_av else ())
    prim = {s for s in eff_fr if s != cfg_d["baseline_scenario"]}
    recs, fail_n = [], 0
    for i, p in enumerate(params):
        if not app[i]:
            recs.append(_un_rec(p, "no_applicable_draws"))
            continue
        (lok, lav, lf, lc), (hok, hav, hf, hc) = pairs[1 + 2 * i], pairs[2 + 2 * i]
        common = set(bc) & set(lc) & set(hc)
        ok_av = (not b_av) or (lav and hav)
        ok_c = bool(common) if bc else True
        if not (b_ok and lok and hok and ok_av and ok_c):
            fail_n += 1
            recs.append(_un_rec(p, "sweep_block_invalid", failed=True))
        else:
            recs.append(_un_rec(
                p, frontier_flipped=bool(b_av and (lf != bf or hf != bf)),
                contrast_sign_flipped=_contrast_sign_flipped(bc, lc, hc, common, prim, has_cea=has_cea),
                nominal_frontier=bf, low_frontier=lf, high_frontier=hf,
            ))
    return recs, fail_n


def sweep_fixed_assumptions(
    proxy: Any,
    manifest: ManifestV2,
    draws: pd.DataFrame,
    sliced: Any,
    *,
    origin: Any,
    horizon: int | float,
    **opts: Any,
) -> dict[str, Any]:
    """Run a single batched paired (low, high) boundary sweep over up to 8 fixed_assumption parameters."""
    g = opts.get
    base_sc = str(g("baseline_scenario", "baseline"))
    scens = tuple(dict.fromkeys((base_sc, *g("scenarios", ("baseline",)))))
    cfg_d = dict(
        baseline_scenario=base_sc, discount_rate=float(g("discount_rate", 0.03)),
        periods_per_year=float(g("periods_per_year", 1.0)), expected_scenarios=scens, origin=origin,
    )
    def _fa_key(p):
        ref = (p.evidence_ref or "").strip()
        return (bool(is_valid_evidence_ref(ref) and ref.lower() != "assumption"), p.name)
    all_f = sorted((p for p in manifest.parameters if p.role == "fixed_assumption"), key=_fa_key)
    if not all_f or draws is None or draws.empty:
        return _sweep_out(all_f, 0, [_un_rec(p, "empty_draws") for p in all_f], "empty_draws" if all_f else None)
    params = all_f[:8]
    sub = pick_evenly_spaced_draws(draws, min(16, len(draws)))
    shid = manifest.active_hypotheses[0].id if len(manifest.active_hypotheses) == 1 else None
    batch_df, app = _sweep_batch(sub, params, shid)
    bout = proxy.forecast_batch(
        batch_df, sliced, origin=origin, horizon=int(horizon), scenarios=scens, seeds=(0,), overrides=None,
    )
    if not isinstance(bout, pd.DataFrame) or bout.empty or "draw_id" not in bout.columns:
        return _sweep_out(all_f, 0, [_un_rec(p, "invalid_sweep_output", failed=True) for p in params], "invalid_sweep_output")
    recs, fail_n = _sweep_recs(bout, len(sub), manifest, cfg_d, params, app, ref_frontier=g("nominal_frontier"))
    swept_n = sum(1 for r in recs if r.get("swept"))
    return _sweep_out(all_f, swept_n, recs, "sweep_block_failed" if fail_n else None)


def _cap_put(caps, cids, tier):
    idx = _TSEV.index(tier)
    for c in cids:
        if c not in caps or idx > _TSEV.index(caps[c]):
            caps[c] = tier


def _cap_fa(u_caps, fa, pol):
    for r in (rows := fa.get("assumptions") or ()):
        if not r.get("grounded", True):
            if r.get("contrast_sign_flipped"):
                _cap_put(u_caps, pol, ClaimTier.WITHHELD)
            elif r.get("frontier_flipped") or not r.get("swept", True):
                _cap_put(u_caps, pol, ClaimTier.EXPLORATORY)
    if (fa.get("error") or fa.get("failed")) and not rows:
        _cap_put(u_caps, pol, ClaimTier.EXPLORATORY)


def derive_cea_caps(cfg: Any, cea: Mapping[str, Any] | None) -> tuple[dict[str, ClaimTier], dict[str, ClaimTier]]:
    """Derive monotonic claim_tier_caps and ungrounded_assumption_caps from CEA confrontation & sweeps."""
    caps, u_caps = dict(cfg.claim_tier_caps), {}
    if not cea:
        return caps, u_caps
    pol, reg = tuple(cfg.policy_claim_ids or cfg.claim_ids), set((*cfg.claim_ids, *cfg.policy_claim_ids))
    tc = cea.get("trial_confrontation") or {}
    t_rows = tc.get("trials") or ()
    def _aff_targets(r):
        aff = tuple(r.get("affected_claims") or ())
        valid = tuple(c for c in aff if c in reg)
        return valid if (aff and len(valid) == len(aff)) else tuple(dict.fromkeys((*valid, *pol)))
    if bad_trials := [r for r in t_rows if r.get("sign_inverted") or r.get("status") == "contradicted"]:
        for r in bad_trials:
            _cap_put(caps, _aff_targets(r), ClaimTier.WITHHELD)
    elif tc.get("sign_inverted_any") or int(tc.get("n_contradicted") or 0) > 0:
        _cap_put(caps, [c for c in (tc.get("sign_inverted_claims") or pol) if c in reg], ClaimTier.WITHHELD)
    for r in t_rows:
        if r.get("is_heldout") and r.get("status") == "incomparable":
            _cap_put(caps, _aff_targets(r), ClaimTier.EXPLORATORY)
    _cap_fa(u_caps, cea.get("fixed_assumption_sensitivity") or {}, pol)
    return caps, u_caps


def _struct_err(cea, viols):
    return any(v.code in (FailureCode.SCHEMA_VALIDATION_ERROR, FailureCode.NONFINITE_OUTPUT) for v in viols) or (
        not cea.get("available") and bool(viols)
    )


def run_stage2a_preview_cea(prev_df, manifest, cfg, scens):
    """Summarize Stage-2a preview scenarios and confront non-heldout manifest trials."""
    _, cea, c_v = _sum_cfg(prev_df, manifest, cfg, scens)
    tc_rep, tc_v = (_tc_rep([], True), []) if _struct_err(cea, c_v) else evaluate_trial_confrontation(
        prev_df, manifest, baseline_scenario=cfg.baseline_scenario, origin=cfg.origin,
    )
    all_v = [*c_v, *tc_v]
    return {
        **cea, "trial_confrontation": tc_rep, "preview_scenarios": list(scens), "violations": [viol_to_dict(v) for v in all_v],
    }, [v for v in all_v if v.code == FailureCode.SCHEMA_VALIDATION_ERROR]


def _run_trial_m3b(ctx, scen_df, trial_bundle, cea, sv):
    if _struct_err(cea, sv):
        cea["trial_confrontation"] = _tc_rep([], True)
        return []
    c, (rows, t_err, t_ok) = ctx.cfg, trial_bundle
    if t_err:
        return [fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "sealed_holdout:trials", t_err)]
    eff_t, _ = effective_trials(c.trial_specs, ctx.manifest.trials)
    has_ho, tv = any(t.is_heldout for t in eff_t), []
    if (c.heldout_trial_csv is not None or has_ho) and not t_ok:
        code = FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL if has_ho else FailureCode.SCHEMA_VALIDATION_ERROR
        tv.append(fail_v(code, "sealed_holdout:trials", "missing heldout_trial_csv"))
        if has_ho:
            return tv
    try:
        cea["trial_confrontation"], tc_v = evaluate_trial_confrontation(
            scen_df, ctx.manifest, baseline_scenario=c.baseline_scenario,
            trial_specs=c.trial_specs, trial_rows=rows, is_holdout=True, origin=c.origin,
        )
        return [*tv, *tc_v]
    except SchemaError as exc:
        return [*tv, fail_v(FailureCode.SCHEMA_VALIDATION_ERROR, "sealed_holdout:trials", str(exc))]


def run_holdout_m3b(ctx, proxy, scen_df, draws, sliced, trial_bundle, *, horizon=None):
    """Summarize holdout scenarios and run sealed trial confrontation + fixed-assumption sweep."""
    c = ctx.cfg
    eval_hor = (
        int(horizon)
        if horizon is not None
        else estimand_horizon(ctx.manifest, c.origin, periods_per_year=c.periods_per_year, min_horizon=c.horizon)
    )
    s_df, cea, sv = _sum_cfg(scen_df, ctx.manifest, c, tuple(dict.fromkeys((c.baseline_scenario, *c.scenarios))))
    tv = _run_trial_m3b(ctx, scen_df, trial_bundle, cea, sv)
    if _struct_err(cea, sv):
        return s_df, cea, [*sv, *tv]
    try:
        cea["fixed_assumption_sensitivity"] = sweep_fixed_assumptions(
            proxy, ctx.manifest, draws, sliced, origin=c.origin, horizon=eval_hor,
            scenarios=c.scenarios, baseline_scenario=c.baseline_scenario,
            discount_rate=c.discount_rate, periods_per_year=c.periods_per_year,
            nominal_frontier=list(cea.get("frontier_strategies") or ()) if cea.get("available") else None,
        )
    except Exception as exc:
        code = getattr(exc, "failure_code", None)
        cea["fixed_assumption_sensitivity"] = {"error": str(exc), "failed": True}
        if code == FailureCode.HOLDOUT_EXPOSURE_BREACH:
            tv.append(fail_v(code, "holdout:assumption_sweep", str(exc)))
    return s_df, cea, [*sv, *tv]
