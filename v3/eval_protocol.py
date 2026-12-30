"""Layer-1 AgentModel protocol and host perturbation probe suite.

Imports only Layer-0 modules (v3.error_codes, v3.schema) and v3.host_data plus
numpy/scipy/pandas. Re-exports HostData for backwards compatibility.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
from scipy import stats

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation, fail_v, fin_float
from v3.host_data import HostData, check_finite_numeric_cols, merge_strict, validate_grid_structure
from v3.schema import ManifestV2, SchemaError

__all__ = [
    "AgentModel",
    "HostData",
    "ProbeConfig",
    "ProbeOverrides",
    "make_batch_adapter",
    "run_multi_lever_probes",
    "run_perturbation_probes",
]

_EPI = {"observable", "health_flow", "event_metric"}
_COST = {"cost_flow"}
_RES = {"resource_flow"}
_FLOW_KEYS = ("treated", "wasted", "screened_negative", "billed")
_SCH = FailureCode.SCHEMA_VALIDATION_ERROR
_CONS = FailureCode.CONSERVATION_VIOLATION
_SEED = FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL
_TB = FailureCode.TREATED_BILLED_MISMATCH
_PS = FailureCode.PRICE_SCALING_INVARIANCE_FAIL
_ZC = FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL
_ZE = FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL
_DT = FailureCode.TIMESTEP_CONVERGENCE_FAIL
_UNV = FailureCode.UNVERIFIED_REQUIRED_INVARIANT


def _arr(df, col):
    return df[col].to_numpy(dtype=float)


def _within_tol(a, b, atol, rtol):
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False, float("inf")
    diff = np.abs(a - b)
    ok = bool(np.all(diff <= atol + rtol * np.abs(b)))
    worst = float(np.max(diff / np.maximum(atol, np.abs(b))))
    return ok, worst


def _has_basis(target, pfx):
    return bool(target.cost_basis and target.cost_basis.strip().lower().startswith(pfx))


# ---------------------------------------------------------------------------
# AgentModel Protocol, ProbeConfig, & Batched Adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeOverrides:
    """Host-controlled perturbations passed to AgentModel.forecast_batch."""

    lever_scale: dict[str, float] | None = None
    effect_scale: dict[str, float] | None = None
    unit_price_mult: dict[str, float] | None = None
    dt_scale: float | None = None


@dataclass(frozen=True)
class ProbeConfig:
    """Typed target configuration for run_perturbation_probes."""

    origin: Any
    horizon: int
    baseline_scenario: str
    active_scenario: str
    lever_id: str
    unit_cost: float | str | None = None
    seeds: tuple[int, ...] | None = None
    lever_ids: tuple[str, ...] = ()

    def active_lever_ids(self) -> tuple[str, ...]:
        """Return all active lever IDs scaled together in multi-lever portfolios."""
        return self.lever_ids or (self.lever_id,)


@runtime_checkable
class AgentModel(Protocol):
    """Uniform batched forecast contract implemented by agent models."""

    def forecast_batch(
        self,
        draws: pd.DataFrame,
        data: HostData,
        *,
        origin: Any,
        horizon: int,
        scenarios: Sequence[str],
        seeds: Sequence[int],
        overrides: ProbeOverrides | None = None,
    ) -> pd.DataFrame: ...


class _BatchAdapter:
    """Adapter wrapping a single-(draw, scenario, seed) forecast function."""

    def __init__(self, single_fn):
        self._fn = single_fn

    def forecast_batch(
        self,
        draws: pd.DataFrame,
        data: HostData,
        *,
        origin: Any,
        horizon: int,
        scenarios: Sequence[str],
        seeds: Sequence[int],
        overrides: ProbeOverrides | None = None,
    ) -> pd.DataFrame:
        frames = []
        for idx, row in draws.reset_index(drop=True).iterrows():
            draw = row.to_dict()
            for sc in scenarios:
                for seed in seeds:
                    res = self._fn(
                        draw, data, origin=origin, horizon=horizon,
                        scenario=sc, seed=int(seed), overrides=overrides,
                    )
                    fr = res.copy() if isinstance(res, pd.DataFrame) else pd.DataFrame([dict(res)])
                    for k, v in (("draw_id", int(idx)), ("scenario", sc), ("seed", int(seed))):
                        if k not in fr.columns:
                            fr[k] = v
                    frames.append(fr)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def make_batch_adapter(
    single_forecast_fn: Callable[..., pd.DataFrame | Mapping[str, Any]],
) -> AgentModel:
    """Wrap a single-trajectory forecast callable into an AgentModel."""
    return _BatchAdapter(single_forecast_fn)


# ---------------------------------------------------------------------------
# Grid Validation, Strict 1-to-1 Alignment, Conservation, & Student-t MCSE
# ---------------------------------------------------------------------------


def _epi_cols(manifest):
    return [t.target_id for t in manifest.targets if t.kind in _EPI]


def _lever_targets(targets, lever_ids, kinds, gross=False):
    lid_set = {lever_ids} if isinstance(lever_ids, str) else set(lever_ids)
    return [
        t for t in targets
        if t.kind in kinds
        and (t.lever_id in lid_set or (t.lever_id is None and t.lever_priced_id in lid_set))
        and not (gross and _has_basis(t, ("net", "discounted")))
    ]


def _check_conservation_target(df, target, pol, tag):
    col, vals = target.target_id, _arr(df, target.target_id)
    if target.conservation_role == "ledger_residual":
        return (
            [fail_v(_CONS, f"{tag}:{col}", "ledger_residual > tol", mx, pol.conservation_rel_tol)]
            if (mx := float(np.abs(vals).max())) > pol.conservation_rel_tol else []
        )
    if (lo := float(vals.min())) < pol.min_state_tol:
        return [fail_v(_CONS, f"{tag}:{col}", "state < min_state_tol", lo, pol.min_state_tol)]
    if target.conservation_role == "total_mass":
        for _, grp in df.groupby([c for c in ("scenario", "draw_id", "seed", "stratum") if c in df.columns], sort=False):
            s = _arr(grp.sort_values("period"), col)
            if s.size >= 2:
                ok, w = _within_tol(s, np.full_like(s, s[0]), pol.probe_atol, pol.conservation_rel_tol)
                if not ok:
                    return [fail_v(_CONS, f"{tag}:{col}", "mass drift > tol", w, pol.conservation_rel_tol)]
    return []


def _validate_frame(df, manifest, pol, tag, exp_scenarios, exp_seeds, n_draws):
    if not isinstance(df, pd.DataFrame) or df.empty:
        return [fail_v(_SCH, tag, "empty or non-DataFrame forecast output")]
    t_ids = [t.target_id for t in manifest.targets]
    if missing := sorted(({"scenario", "draw_id", "period", "seed"} | set(t_ids)) - set(df.columns)):
        return [fail_v(_SCH, tag, f"missing required columns: {missing}")]
    if grid_viols := validate_grid_structure(df, exp_scenarios, exp_seeds, n_draws, tag):
        return grid_viols
    viols = check_finite_numeric_cols(df, t_ids, tag)
    bad = {v.subject[len(tag) + 1:] for v in viols}
    for t in manifest.targets:
        col = t.target_id
        if col in bad:
            continue
        if t.kind == "conservation":
            viols.extend(_check_conservation_target(df, t, pol, tag))
        if (t.kind == "resource_flow" or (t.kind == "cost_flow" and not _has_basis(t, "net"))) and (
            vmin := float(_arr(df, col).min())
        ) < -pol.probe_atol:
            msg = "negative resource flow" if t.kind == "resource_flow" else "negative gross cost"
            viols.append(fail_v(_TB, f"{tag}:{col}", msg, vmin, 0.0))
    return viols


def _mcse_parity(merged, cols, code, pol, rel_tol, mcse_z):
    n_seeds = int(merged["seed"].nunique())
    if n_seeds < 2:
        return [Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, "mcse", detail="need >=2 seeds")]
    grp_cols = ["period"] + (["stratum"] if "stratum" in merged.columns else [])
    n_cells = max(1, int(merged.groupby(grp_cols, sort=False).ngroups) * len(cols))
    alpha = float(2.0 * stats.norm.sf(mcse_z))
    t_crit = float(stats.t.ppf(1.0 - alpha / (2.0 * n_cells), df=n_seeds - 1))
    for col in cols:
        for grp_key, grp in merged.groupby(grp_cols, sort=True):
            by_s = grp.groupby("seed", sort=True)[[f"{col}_l", f"{col}_r"]].mean()
            diffs = _arr(by_s, f"{col}_l") - _arr(by_s, f"{col}_r")
            obs = abs(float(diffs.mean()))
            se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
            lim = pol.probe_atol + rel_tol * abs(float(_arr(by_s, f"{col}_r").mean())) + t_crit * se
            if not math.isfinite(obs) or not math.isfinite(lim) or obs > lim:
                return [fail_v(code, f"{col}@{grp_key}", "per-period Student-t MCSE failed", fin_float(obs), fin_float(lim))]
    return []


def _parity_check(df_p, df_r, cols, code, pol, rel_tol, mcse_z=None):
    merged, m_viols = merge_strict(df_p, df_r, cols)
    if m_viols or merged is None:
        return m_viols
    if mcse_z is not None:
        return _mcse_parity(merged, cols, code, pol, rel_tol, mcse_z)
    for col in cols:
        ok, worst = _within_tol(_arr(merged, f"{col}_l"), _arr(merged, f"{col}_r"), pol.probe_atol, rel_tol)
        if not ok:
            return [fail_v(code, col, "CRN parity failed", fin_float(worst), rel_tol)]
    return []


def _check_seeds(df_act, df_rep, df_b, manifest, pol, seeds_a, seeds_b):
    all_cols = [t.target_id for t in manifest.targets]
    m_rep, viols = merge_strict(df_act, df_rep, all_cols)
    if not viols and m_rep is not None:
        for col in all_cols:
            if not _within_tol(_arr(m_rep, f"{col}_l"), _arr(m_rep, f"{col}_r"), 0.0, 0.0)[0]:
                viols = [fail_v(_SEED, f"replay:{col}", "same seed mismatch")]
                break
    a_idx, b_idx = df_act.copy(), df_b.copy()
    for fr, sds in ((a_idx, seeds_a), (b_idx, seeds_b)):
        fr["_rep"] = fr["seed"].astype(int).map({int(s): i for i, s in enumerate(sds)})
    m_sb, sb_err = merge_strict(a_idx, b_idx, all_cols, seed_key="_rep")
    if sb_err or m_sb is None:
        return viols + sb_err
    if manifest.engine.kind == "deterministic_ode":
        for col in all_cols:
            ok, worst = _within_tol(_arr(m_sb, f"{col}_l"), _arr(m_sb, f"{col}_r"), pol.probe_atol, 0.0)
            if not ok:
                viols.append(fail_v(_SEED, f"ode:{col}", "ODE varied with seed", fin_float(worst), 0.0))
                break
    elif max(float(np.abs(_arr(m_sb, f"{c}_l") - _arr(m_sb, f"{c}_r")).max()) for c in _epi_cols(manifest)) == 0.0:
        viols.append(fail_v(_SEED, "stoch_seed", "stochastic ignored seed", 0.0))
    return viols


# ---------------------------------------------------------------------------
# Billing, PSA Unit Cost, Multi-Lever, & dt/2 Perturbation Checks
# ---------------------------------------------------------------------------


def _sum_cols(df, cols):
    return sum(_arr(df, c) for c in cols) if cols else 0.0


def _resolve_unit_cost(df, draws, cfg, pol):
    uc = cfg.unit_cost
    if uc is None:
        return None, False, []
    if isinstance(uc, str):
        if uc not in draws.columns or pd.api.types.is_bool_dtype(draws[uc]) or not pd.api.types.is_numeric_dtype(draws[uc]):
            return None, False, [fail_v(_SCH, uc, "invalid unit_cost col")]
        per_draw = draws.reset_index(drop=True)[uc].to_numpy(dtype=float)
        if not np.isfinite(per_draw).all():
            return None, False, [fail_v(FailureCode.NONFINITE_OUTPUT, uc, "non-finite unit_cost")]
        vec = per_draw[df["draw_id"].astype(int).to_numpy()]
        return vec, bool((np.abs(vec) <= pol.probe_atol).all()), []
    if isinstance(uc, bool) or not isinstance(uc, (int, float)) or not math.isfinite(float(uc)):
        return None, False, [fail_v(_SCH, "unit_cost", "invalid unit_cost")]
    val = float(uc)
    return np.full(len(df), val, dtype=float), abs(val) <= pol.probe_atol, []


def _check_cost_qty_parity(df, uc_vec, groups, res_t, cost_t, pol, tag):
    viols = []
    all_b = [t.target_id for t in res_t if t.flow_role == "billed"]
    all_nb = [t.target_id for t in res_t if t.flow_role != "billed"]
    by_grp = {}
    for ct in cost_t:
        by_grp.setdefault((ct.perspective, ct.cost_basis), []).append(ct)
    for gkey, g_costs in by_grp.items():
        g = groups.get(gkey)
        b_c = g["billed"] if (g and g["billed"]) else all_b
        nb_c = [c for r in _FLOW_KEYS[:3] for c in g[r]] if g else all_nb
        qty = _sum_cols(df, b_c) if b_c else _sum_cols(df, nb_c)
        totals = [t for t in g_costs if getattr(t, "cost_role", None) == "total"]
        cols = [t.target_id for t in (totals or g_costs)]
        ok, w = _within_tol(_sum_cols(df, cols), qty * uc_vec, pol.probe_atol, 1e-4)
        if not ok:
            viols.append(fail_v(_TB, f"{tag}:{'+'.join(cols)}", "cost != qty*unit_cost", fin_float(w), 1e-4))
    return viols


def _check_lever_billing_one(df, uc_vec, manifest, lid, pol, tag):
    viols = []
    res_t = _lever_targets(manifest.targets, lid, _RES)
    groups = {}
    for t in res_t:
        groups.setdefault((t.perspective, t.cost_basis), {r: [] for r in _FLOW_KEYS})[str(t.flow_role)].append(t.target_id)
    for key, roles in groups.items():
        nb = [c for r in _FLOW_KEYS[:3] for c in roles[r]]
        if roles["billed"] and nb:
            ok, w = _within_tol(_sum_cols(df, roles["billed"]), _sum_cols(df, nb), pol.probe_atol, 1e-4)
            if not ok:
                viols.append(fail_v(_TB, f"{tag}:{lid}:{key}", "billed != sum(flows)", fin_float(w), 1e-4))
    if uc_vec is not None and res_t:
        if cost_t := _lever_targets(manifest.targets, lid, _COST, gross=True):
            viols.extend(_check_cost_qty_parity(df, uc_vec, groups, res_t, cost_t, pol, tag))
    return viols


def _check_billing_parity(df, draws, manifest, cfg, pol, probe_tag):
    uc_vec, _, uc_err = _resolve_unit_cost(df, draws, cfg, pol)
    if uc_err:
        return uc_err
    lids = cfg.active_lever_ids()
    return [
        v for lid in lids
        for v in _check_lever_billing_one(df, uc_vec if (len(lids) == 1 or lid == cfg.lever_id) else None, manifest, lid, pol, probe_tag)
    ]


def _check_gross_price_scaling(merged, gross_cost, all_zero_uc, pol):
    viols = []
    for col in gross_cost:
        c1, c2 = _arr(merged, f"{col}_l"), _arr(merged, f"{col}_r")
        if all_zero_uc:
            if float(np.abs(c1).max()) > pol.probe_atol or float(np.abs(c2).max()) > pol.probe_atol:
                viols.append(fail_v(_PS, col, "non-zero cost when unit_cost=0"))
        else:
            ok, worst = _within_tol(c2, 2.0 * c1, pol.probe_atol, 1e-4)
            if float(c1.sum()) <= pol.probe_atol or not ok:
                viols.append(fail_v(_PS, col, "cost failed 2x scaling", fin_float(worst), 1e-4))
    return viols


def _check_price_probe(df_act, df_p2, draws, manifest, cfg, pol):
    lids = cfg.active_lever_ids()
    other_lids = tuple(lid for lid in lids if lid != cfg.lever_id)
    res_cols = [t.target_id for t in _lever_targets(manifest.targets, lids, _RES)]
    other_cost = [t.target_id for t in _lever_targets(manifest.targets, other_lids, _COST, gross=True)] if other_lids else []
    gross_cost = [t.target_id for t in _lever_targets(manifest.targets, cfg.lever_id, _COST, gross=True)]
    viols = _parity_check(df_p2, df_act, _epi_cols(manifest) + res_cols + other_cost, _PS, pol, 1e-6)
    _, all_zero_uc, uc_err = _resolve_unit_cost(df_act, draws, cfg, pol)
    viols.extend(uc_err)
    if gross_cost and not uc_err:
        merged, m_err = merge_strict(df_act, df_p2, gross_cost)
        if m_err or merged is None:
            return viols + m_err
        viols.extend(_check_gross_price_scaling(merged, gross_cost, all_zero_uc, pol))
    viols.extend(_check_billing_parity(df_act, draws, manifest, cfg, pol, "active"))
    return viols


def _first_nonpos(df, cols, code, msg, atol):
    for col in cols:
        if float(_arr(df, col).sum()) <= atol:
            return [fail_v(code, col, msg, 0.0, atol)]
    return []


def _check_lever_bounds(df, draws, manifest, cfg, pol, code, *, expect_zero):
    lids = cfg.active_lever_ids()
    if expect_zero:
        for t in _lever_targets(manifest.targets, lids, _COST | _RES):
            if (vmax := float(np.abs(_arr(df, t.target_id)).max())) > pol.probe_atol:
                return [fail_v(code, t.target_id, "non-zero lever flow/cost at zero coverage", vmax, 0.0)]
        return []
    for lid in lids:
        l_res = _lever_targets(manifest.targets, lid, _RES)
        act_res = [t.target_id for t in l_res if t.flow_role == "billed"] or [t.target_id for t in l_res]
        if err := _first_nonpos(df, act_res, code, "zero billed/resource flow at zero efficacy", pol.probe_atol):
            return err
    _, all_zero_uc, uc_err = _resolve_unit_cost(df, draws, cfg, pol)
    if uc_err or all_zero_uc:
        return uc_err
    return _first_nonpos(
        df, [t.target_id for t in _lever_targets(manifest.targets, cfg.lever_id, _COST, gross=True)],
        code, "zero gross cost at zero efficacy", pol.probe_atol,
    )


def _has_schema_err(viols):
    return any(v.code == _SCH for v in viols)


def _probe_call(call_active, ctx, seeds, tag, ovr=None):
    manifest, cfg, pol, n_draws = ctx
    df = call_active(seeds, ovr)
    return df, _validate_frame(df, manifest, pol, tag, (cfg.active_scenario,), seeds, n_draws)


def _lstat(n):
    return {"passed": n == 0, "n_violations": n}


def _run_probe_specs(call_active, ctx, specs, max_workers, err_fn=None):
    def _one(key, *args):
        try:
            return _probe_call(call_active, ctx, *args)
        except Exception as exc:
            if err_fn is None:
                raise
            return None, [err_fn(key, exc)]

    if max_workers <= 1 or len(specs) <= 1:
        return {sp[0]: _one(*sp) for sp in specs}
    with ThreadPoolExecutor(max_workers=min(int(max_workers), len(specs))) as pool:
        return {k: f.result() for k, f in [(sp[0], pool.submit(_one, *sp)) for sp in specs]}


def _frame_ok(pair):
    return pair[0] is not None and not _has_schema_err(pair[1])


def _eval_shared_results(res, ctx, df_base, df_act, seeds_a, seeds_b):
    manifest, cfg, pol, _ = ctx
    epi_cols, eng = _epi_cols(manifest), manifest.engine
    is_ode = eng.kind == "deterministic_ode"
    r_rep, r_sb = res["replay"], res["alt_seed"]
    viols = r_rep[1] + r_sb[1]
    if _frame_ok(r_rep) and _frame_ok(r_sb):
        viols.extend(_check_seeds(df_act, r_rep[0], r_sb[0], manifest, pol, seeds_a, seeds_b))
    checks = (
        ("zero_cov", df_base, _ZC, pol.probe_crn_rel_tol, is_ode or eng.crn_zero_coverage),
        ("zero_eff", df_base, _ZE, pol.probe_crn_rel_tol, is_ode or eng.crn_in_place_efficacy),
        ("dt_halving", df_act, _DT, pol.dt_halving_rel_tol, is_ode),
    )
    for k, ref_df, code, tol, crn_ok in checks:
        if k not in res:
            continue
        pair = res[k]
        viols.extend(pair[1])
        if _frame_ok(pair):
            viols.extend(_parity_check(pair[0], ref_df, epi_cols, code, pol, tol, None if crn_ok else pol.probe_mcse_z))
            if k == "zero_cov":
                viols.extend(_check_lever_bounds(pair[0], None, manifest, cfg, pol, code, expect_zero=True))
    return viols, res["zero_eff"]


def _eval_lever_specific(df_act, ze_pair, p2_pair, draws, ctx0, cfg):
    manifest, _, pol, _ = ctx0
    viols = []
    if _frame_ok(ze_pair):
        viols.extend(_check_lever_bounds(ze_pair[0], draws, manifest, cfg, pol, _ZE, expect_zero=False))
        viols.extend(_check_billing_parity(ze_pair[0], draws, manifest, cfg, pol, "zero_eff"))
    viols.extend(p2_pair[1])
    if _frame_ok(p2_pair):
        viols.extend(_check_price_probe(df_act, p2_pair[0], draws, manifest, cfg, pol))
    return viols


def _build_probe_specs(manifest, lids, seeds_a, configs):
    seeds_b = tuple(s + 1001 for s in seeds_a)
    specs = [
        ("replay", seeds_a, "replay", None), ("alt_seed", seeds_b, "alt_seed", None),
        ("zero_cov", seeds_a, "zero_cov", ProbeOverrides(lever_scale=dict.fromkeys(lids, 0.0))),
        ("zero_eff", seeds_a, "zero_eff", ProbeOverrides(effect_scale=dict.fromkeys(lids, 0.0))),
    ]
    if manifest.engine.discretization not in ("exact_ssa", "adaptive_ode"):
        specs.append(("dt_halving", seeds_a, "dt_halving", ProbeOverrides(dt_scale=0.5)))
    specs.extend((f"price2:{c.lever_id}", seeds_a, "price2", ProbeOverrides(unit_price_mult={c.lever_id: 2.0})) for c in configs)
    return seeds_b, specs


def _exec_multi_lever(model, manifest, draws, data, configs, pol, run_opts):
    c0, n_draws = configs[0], len(draws)
    sliced = data.slice_for_origin(c0.origin)
    seeds_a = c0.seeds or tuple(range(101, 101 + manifest.engine.probe_replicates))
    scen_pair = (c0.baseline_scenario, c0.active_scenario)

    def _call(seeds, ovr=None, scenarios=(c0.active_scenario,)):
        return model.forecast_batch(
            draws, sliced, origin=c0.origin, horizon=c0.horizon, scenarios=scenarios, seeds=seeds, overrides=ovr,
        )

    df_ref = _call(seeds_a, scenarios=scen_pair)
    v_ref = _validate_frame(df_ref, manifest, pol, "reference", scen_pair, seeds_a, n_draws)
    if _has_schema_err(v_ref):
        return {c.lever_id: _lstat(len(v_ref)) for c in configs}, v_ref
    df_base, df_act = (df_ref.loc[df_ref["scenario"] == s].copy() for s in scen_pair)
    ctx0 = (manifest, c0, pol, n_draws)
    seeds_b, specs = _build_probe_specs(manifest, c0.active_lever_ids(), seeds_a, configs)
    res = _run_probe_specs(_call, ctx0, specs, *run_opts)
    sh_viols, ze_pair = _eval_shared_results(res, ctx0, df_base, df_act, seeds_a, seeds_b)
    common_v, l_res, all_lv = [*v_ref, *sh_viols], {}, []
    for c in configs:
        lv = _eval_lever_specific(df_act, ze_pair, res[f"price2:{c.lever_id}"], draws, ctx0, c)
        l_res[c.lever_id] = _lstat(len(common_v) + len(lv))
        all_lv.extend(lv)
    return l_res, [*common_v, *all_lv]


def run_multi_lever_probes(
    model: AgentModel,
    manifest: ManifestV2,
    draws: pd.DataFrame,
    data: HostData,
    configs: Sequence[ProbeConfig],
    policy: PolicyThresholds | None = None,
    **opts: Any,
) -> tuple[dict[str, Any], list[Violation]]:
    """Run shared baseline/seed/zero/dt probes once across compatible levers plus per-lever price probes."""
    mw, err_fn = int(opts.pop("max_workers", 1)), opts.pop("error_mapper", None)
    if opts:
        raise TypeError(f"unexpected kwargs: {sorted(opts)}")
    if not configs:
        return {}, []
    shared = {(c.origin, c.horizon, c.baseline_scenario, c.active_scenario, c.seeds, c.active_lever_ids()) for c in configs}
    if len(shared) > 1 or len({c.lever_id for c in configs}) != len(configs):
        raise SchemaError("run_multi_lever_probes requires unique lever_ids with identical shared probe configuration")
    lids = configs[0].active_lever_ids()
    miss = [lid for lid in lids if not _lever_targets(manifest.targets, lid, _COST | _RES)]
    if not _epi_cols(manifest) or miss:
        mv = Violation(_UNV, CheckState.UNVERIFIED, ",".join(miss or lids), detail="missing epi/lever targets")
        return {c.lever_id: _lstat(1) for c in configs}, [mv]
    return _exec_multi_lever(model, manifest, draws, data, configs, policy or PolicyThresholds(), (mw, err_fn))


def run_perturbation_probes(
    model: AgentModel,
    manifest: ManifestV2,
    draws: pd.DataFrame,
    data: HostData,
    config: ProbeConfig,
    policy: PolicyThresholds | None = None,
    *,
    max_workers: int = 1,
) -> list[Violation]:
    """Run <= 7 host perturbation probes on model.forecast_batch and return Violations."""
    return run_multi_lever_probes(model, manifest, draws, data, (config,), policy, max_workers=max_workers)[1]
