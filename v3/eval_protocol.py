"""Layer-1 AgentModel protocol and host perturbation probe suite.

Imports only Layer-0 modules (v3.error_codes, v3.schema) and v3.host_data plus
numpy/scipy/pandas. Re-exports HostData for backwards compatibility.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
from scipy import stats

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation, fail_v, fin_float
from v3.host_data import HostData, check_finite_numeric_cols, merge_strict, validate_grid_structure
from v3.schema import ManifestV2

__all__ = [
    "AgentModel",
    "HostData",
    "ProbeConfig",
    "ProbeOverrides",
    "make_batch_adapter",
    "run_perturbation_probes",
]

_EPI = frozenset({"observable", "health_flow", "event_metric"})
_COST = frozenset({"cost_flow"})
_RES = frozenset({"resource_flow"})
_FLOW_KEYS = ("treated", "wasted", "screened_negative", "billed")
_SCH = FailureCode.SCHEMA_VALIDATION_ERROR
_NF = FailureCode.NONFINITE_OUTPUT
_CONS = FailureCode.CONSERVATION_VIOLATION
_SEED = FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL
_TB = FailureCode.TREATED_BILLED_MISMATCH
_PS = FailureCode.PRICE_SCALING_INVARIANCE_FAIL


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


def _lever_targets(targets, lever_ids, kinds, flow_roles=None):
    lid_set = {lever_ids} if isinstance(lever_ids, str) else set(lever_ids)
    out = []
    for t in targets:
        if t.kind not in kinds:
            continue
        if not (t.lever_id in lid_set or (t.lever_id is None and t.lever_priced_id in lid_set)):
            continue
        if flow_roles is not None and t.flow_role not in flow_roles:
            continue
        out.append(t)
    return out


def _check_conservation_target(df, target, pol, tag):
    col, vals = target.target_id, _arr(df, target.target_id)
    if target.conservation_role == "ledger_residual":
        if (mx := float(np.abs(vals).max())) > pol.conservation_rel_tol:
            return [fail_v(_CONS, f"{tag}:{col}", "ledger_residual > tol", mx, pol.conservation_rel_tol)]
        return []
    if (lo := float(vals.min())) < pol.min_state_tol:
        return [fail_v(_CONS, f"{tag}:{col}", "state < min_state_tol", lo, pol.min_state_tol)]
    if target.conservation_role == "total_mass":
        grp_cols = [c for c in ("scenario", "draw_id", "seed", "stratum") if c in df.columns]
        for _, grp in df.groupby(grp_cols, sort=False):
            s = _arr(grp.sort_values("period"), col)
            if s.size >= 2:
                ok, w = _within_tol(s, np.full_like(s, s[0]), pol.probe_atol, pol.conservation_rel_tol)
                if not ok:
                    return [fail_v(_CONS, f"{tag}:{col}", "mass drift > tol", w, pol.conservation_rel_tol)]
    return []


def _validate_frame(df, manifest, pol, tag, exp_scenarios, exp_seeds, n_draws):
    if not isinstance(df, pd.DataFrame) or df.empty:
        return [fail_v(_SCH, tag, "empty or non-DataFrame forecast output")]
    req_cols = {"scenario", "draw_id", "period", "seed"} | {t.target_id for t in manifest.targets}
    missing = sorted(req_cols - set(df.columns))
    if missing:
        return [fail_v(_SCH, tag, f"missing required columns: {missing}")]
    grid_viols = validate_grid_structure(df, exp_scenarios, exp_seeds, n_draws, tag)
    if grid_viols:
        return grid_viols
    viols = check_finite_numeric_cols(df, [t.target_id for t in manifest.targets], tag)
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


def _check_replay(df_act, df_rep, all_cols):
    m_rep, r_err = merge_strict(df_act, df_rep, all_cols)
    if r_err or m_rep is None:
        return r_err
    for col in all_cols:
        diff = np.abs(_arr(m_rep, f"{col}_l") - _arr(m_rep, f"{col}_r"))
        if not np.isfinite(diff).all() or float(diff.max()) > 0.0:
            return [fail_v(_SEED, f"replay:{col}", "same seed mismatch")]
    return []


def _check_seeds(df_act, df_rep, df_b, manifest, pol, seeds_a, seeds_b):
    all_cols = [t.target_id for t in manifest.targets]
    epi_cols = [t.target_id for t in manifest.targets if t.kind in _EPI]
    viols = _check_replay(df_act, df_rep, all_cols)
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
    elif max(float(np.abs(_arr(m_sb, f"{c}_l") - _arr(m_sb, f"{c}_r")).max()) for c in epi_cols) == 0.0:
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
            return None, False, [fail_v(_NF, uc, "non-finite unit_cost")]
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
    by_grp: dict[tuple[str | None, str | None], list[Any]] = {}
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
    groups: dict[tuple[str | None, str | None], dict[str, list[str]]] = {}
    for t in res_t:
        groups.setdefault((t.perspective, t.cost_basis), {r: [] for r in _FLOW_KEYS})[str(t.flow_role)].append(t.target_id)
    for key, roles in groups.items():
        nb = [c for r in _FLOW_KEYS[:3] for c in roles[r]]
        if roles["billed"] and nb:
            ok, w = _within_tol(_sum_cols(df, roles["billed"]), _sum_cols(df, nb), pol.probe_atol, 1e-4)
            if not ok:
                viols.append(fail_v(_TB, f"{tag}:{lid}:{key}", "billed != sum(flows)", fin_float(w), 1e-4))
    if uc_vec is not None and res_t:
        if cost_t := [t for t in _lever_targets(manifest.targets, lid, _COST) if not _has_basis(t, ("net", "discounted"))]:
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
    epi_cols = [t.target_id for t in manifest.targets if t.kind in _EPI]
    res_cols = [t.target_id for t in _lever_targets(manifest.targets, lids, _RES)]
    _gross = lambda ls: [t.target_id for t in _lever_targets(manifest.targets, ls, _COST) if not _has_basis(t, ("net", "discounted"))]
    other_cost = _gross(other_lids) if other_lids else []
    gross_cost = _gross(cfg.lever_id)
    viols = _parity_check(df_p2, df_act, epi_cols + res_cols + other_cost, _PS, pol, 1e-6)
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
        for col in [t.target_id for t in _lever_targets(manifest.targets, lids, _COST | _RES)]:
            if (vmax := float(np.abs(_arr(df, col)).max())) > pol.probe_atol:
                return [fail_v(code, col, "non-zero lever flow/cost at zero coverage", vmax, 0.0)]
        return []
    for lid in lids:
        l_res = _lever_targets(manifest.targets, lid, _RES)
        act_res = [t.target_id for t in l_res if t.flow_role == "billed"] or [t.target_id for t in l_res]
        if err := _first_nonpos(df, act_res, code, "zero billed/resource flow at zero efficacy", pol.probe_atol):
            return err
    _, all_zero_uc, uc_err = _resolve_unit_cost(df, draws, cfg, pol)
    if uc_err or all_zero_uc:
        return uc_err
    gross = [t.target_id for t in _lever_targets(manifest.targets, cfg.lever_id, _COST) if not _has_basis(t, ("net", "discounted"))]
    return _first_nonpos(df, gross, code, "zero gross cost at zero efficacy", pol.probe_atol)


def _has_schema_err(viols):
    return any(v.code == _SCH for v in viols)


def _probe_call(call_active, ctx, seeds, tag, ovr=None):
    manifest, cfg, pol, n_draws = ctx
    df = call_active(seeds, ovr)
    return df, _validate_frame(df, manifest, pol, tag, (cfg.active_scenario,), seeds, n_draws)


def _run_seed_probes(call_active, ctx, df_act, seeds_a):
    manifest, cfg, pol, _ = ctx
    seeds_b = tuple(s + 1001 for s in seeds_a)
    df_rep, v_rep = _probe_call(call_active, ctx, seeds_a, "replay")
    df_sb, v_sb = _probe_call(call_active, ctx, seeds_b, "alt_seed")
    v_s = v_rep + v_sb
    if not _has_schema_err(v_s):
        v_s.extend(_check_seeds(df_act, df_rep, df_sb, manifest, pol, seeds_a, seeds_b))
    return v_s


def _run_dt_probe(call_active, ctx, df_act, seeds_a):
    manifest, _, pol, _ = ctx
    if manifest.engine.discretization in ("exact_ssa", "adaptive_ode"):
        return []
    epi_cols = [t.target_id for t in manifest.targets if t.kind in _EPI]
    df_dt2, v_dt = _probe_call(call_active, ctx, seeds_a, "dt_halving", ProbeOverrides(dt_scale=0.5))
    if _has_schema_err(v_dt):
        return v_dt
    dt_z = pol.probe_mcse_z if manifest.engine.kind != "deterministic_ode" else None
    return v_dt + _parity_check(df_dt2, df_act, epi_cols, FailureCode.TIMESTEP_CONVERGENCE_FAIL, pol, pol.dt_halving_rel_tol, dt_z)


def _run_lever_and_dt(call_active, draws, ctx, df_base, df_act, seeds_a):
    manifest, cfg, pol, _ = ctx
    epi_cols = [t.target_id for t in manifest.targets if t.kind in _EPI]
    lids = cfg.active_lever_ids()
    _mz = lambda attr: None if (manifest.engine.kind == "deterministic_ode" or getattr(manifest.engine, attr)) else pol.probe_mcse_z
    viols = []
    for ovr, code, exp_zero, tag, m_z in (
        (
            ProbeOverrides(lever_scale={lid: 0.0 for lid in lids}),
            FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL, True, "zero_cov", _mz("crn_zero_coverage"),
        ),
        (
            ProbeOverrides(effect_scale={lid: 0.0 for lid in lids}),
            FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL, False, "zero_eff", _mz("crn_in_place_efficacy"),
        ),
    ):
        df_z, v_z = _probe_call(call_active, ctx, seeds_a, tag, ovr)
        viols.extend(v_z)
        if not _has_schema_err(v_z):
            viols.extend(_parity_check(df_z, df_base, epi_cols, code, pol, pol.probe_crn_rel_tol, m_z))
            viols.extend(_check_lever_bounds(df_z, draws, manifest, cfg, pol, code, expect_zero=exp_zero))
            if not exp_zero:
                viols.extend(_check_billing_parity(df_z, draws, manifest, cfg, pol, "zero_eff"))
    df_p2, v_p2 = _probe_call(call_active, ctx, seeds_a, "price2", ProbeOverrides(unit_price_mult={cfg.lever_id: 2.0}))
    viols.extend(v_p2)
    if not _has_schema_err(v_p2):
        viols.extend(_check_price_probe(df_act, df_p2, draws, manifest, cfg, pol))
    return viols + _run_dt_probe(call_active, ctx, df_act, seeds_a)


def run_perturbation_probes(
    model: AgentModel,
    manifest: ManifestV2,
    draws: pd.DataFrame,
    data: HostData,
    config: ProbeConfig,
    policy: PolicyThresholds | None = None,
) -> list[Violation]:
    """Run <= 7 host perturbation probes on model.forecast_batch and return Violations."""
    pol = policy if policy is not None else PolicyThresholds()
    lids = config.active_lever_ids()
    missing_lids = [lid for lid in lids if not _lever_targets(manifest.targets, lid, _COST | _RES)]
    if not [t for t in manifest.targets if t.kind in _EPI] or missing_lids:
        return [
            Violation(
                FailureCode.UNVERIFIED_REQUIRED_INVARIANT,
                CheckState.UNVERIFIED,
                ",".join(missing_lids or lids),
                detail=f"missing epi/lever targets for {missing_lids or list(lids)}",
            )
        ]
    n_draws, sliced = len(draws), data.slice_for_origin(config.origin)
    seeds_a = config.seeds or tuple(range(101, 101 + manifest.engine.probe_replicates))

    def _run_batch(scenarios, seeds, overrides=None):
        return model.forecast_batch(
            draws, sliced, origin=config.origin, horizon=config.horizon, scenarios=scenarios, seeds=seeds, overrides=overrides,
        )

    df_ref = _run_batch((config.baseline_scenario, config.active_scenario), seeds_a)
    viols = _validate_frame(df_ref, manifest, pol, "reference", (config.baseline_scenario, config.active_scenario), seeds_a, n_draws)
    if _has_schema_err(viols):
        return viols
    df_base = df_ref.loc[df_ref["scenario"] == config.baseline_scenario].copy()
    df_act = df_ref.loc[df_ref["scenario"] == config.active_scenario].copy()
    ctx = (manifest, config, pol, n_draws)
    _call = lambda s, ovr=None: _run_batch((config.active_scenario,), s, ovr)
    return viols + _run_seed_probes(_call, ctx, df_act, seeds_a) + _run_lever_and_dt(_call, draws, ctx, df_base, df_act, seeds_a)
