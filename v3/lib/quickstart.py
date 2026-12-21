"""Zone-B v5 Contract Quickstart, Universal NetCDF Bridge, and Pre-Submit Self-Audit.

Eliminates contract-archaeology turns by providing:
  - `python -m v3.lib.quickstart [--section all|interface|manifest|calib|bakeoff|ssm|audit]`:
    concise, live-tested templates and recipes for v5 modeling bundles.
  - `save_sampler_result_netcdf(path, res, ...)`: one-call bridge from ANY Zone-B sampler
    (`de_mcmc_ensemble`, `waste_free_smc_mcmc`, `surrogate_smc_calib`, `emulator_proposal_imh`)
    into a host-auditable `h5netcdf` posterior via `v3.posterior_io.save_posterior_netcdf`.
  - `self_audit_model(...)`: runs `v3.eval_protocol.run_perturbation_probes` PLUS three
    high-leverage pre-submit checks (billing invariance at `effect_scale=0`, per-cell
    intermediate `lever_scale=0.5` response + finite/billing parity, and optional
    fixed-calendar pre-policy invariance across all probe seeds).

Layer 1 only (imports `v3.error_codes`, `v3.eval_protocol`, `v3.host_data`,
`v3.posterior_io`, `v3.schema`). Zero Zone-A AST impact, zero domain literals.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.eval_protocol import AgentModel, ProbeConfig, ProbeOverrides, run_perturbation_probes
from v3.host_data import HostData, merge_strict, parse_period_key
from v3.posterior_io import save_posterior_netcdf
from v3.schema import ManifestV2

__all__ = [
    "render_quickstart",
    "save_sampler_result_netcdf",
    "self_audit_model",
]

_SECTIONS: dict[str, str] = {
    "interface": """\
## 1. Minimal `model/interface.py` Contract
```python
import numpy as np
import pandas as pd

LEVER = "main_lever"

def _ovr(overrides, attr, lever, default=1.0):
    d = getattr(overrides, attr, None) if overrides is not None else None
    return float(d.get(lever, default)) if d else default

def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    ls = _ovr(overrides, "lever_scale", LEVER, 1.0)
    es = _ovr(overrides, "effect_scale", LEVER, 1.0)   # scales biological efficacy ONLY, NEVER billed volume!
    upm = _ovr(overrides, "unit_price_mult", LEVER, 1.0)
    dts = float(getattr(overrides, "dt_scale", None) or 1.0) if overrides is not None else 1.0
    # Emit one row per (scenario, draw_id, seed, period[, stratum]) with all declared ManifestV2 targets
    # plus conservation columns (`min_state`, `ledger_residual`).
    # Gate any post-origin forcing or policy lever strictly by `period > origin`!
    ...
```""",
    "manifest": """\
## 2. Minimal `output/manifest.yaml` (`ManifestV2`)
```yaml
schema_version: 2
active_hypotheses:
  - id: h1
    weight: 1.0
    posterior_path: output/posterior_h1.nc
    fold_posteriors:
      rolling: output/posterior_h1_rolling.nc
    inference_kind: mcmc           # mcmc | smc | abc_smc | surrogate_smc
    uses_surrogate: false
rejected_hypotheses: []
engine:
  kind: stochastic_compartmental   # deterministic_ode | stochastic_compartmental | stochastic_abm
  discretization: fixed_dt         # fixed_dt | exact_ssa | adaptive_ode
  crn_in_place_efficacy: true
  crn_zero_coverage: true
  probe_replicates: 8
targets:
  - {target_id: cases, kind: observable}
  - {target_id: dalys, kind: health_flow}
  - {target_id: lever_doses, kind: resource_flow, lever_id: main_lever, flow_role: billed}
  - {target_id: lever_cost, kind: cost_flow, lever_id: main_lever, perspective: health_system, cost_basis: gross_undiscounted}
  - {target_id: net_cost, kind: cost_flow, perspective: health_system, cost_basis: net}
  - {target_id: min_state, kind: conservation, conservation_role: min_state}
  - {target_id: ledger_residual, kind: conservation, conservation_role: ledger_residual}
parameters:
  - {name: beta, role: calibrated, lower: 0.0, upper: 20.0}
contract_levers: [main_lever]
invariants: [CONSERVATION_VIOLATION, ZERO_COVERAGE_INVARIANCE_FAIL, ZERO_EFFICACY_INVARIANCE_FAIL]
```""",
    "calib": """\
## 3. Fast Built-In Calibration -> Host NetCDF (3 Lines)
```python
from v3.lib.calib import PriorSpec
from v3.lib.calib_samplers import de_mcmc_ensemble, waste_free_smc_mcmc, emulator_proposal_imh
from v3.lib.quickstart import save_sampler_result_netcdf

# PriorSpec(name, dist, a, b, lo=None, hi=None): uniform(lo,hi), normal(mean,sd), lognormal(median,sigma_log), beta(a,b), gamma(mean,cv)
priors = [PriorSpec("beta", "lognormal", 1.0, 0.5, lo=0.05, hi=20.0)]
# 1) High-D deterministic/CRN models (8-40D): loglik_batch_fn(dict[str, ndarray]) -> ndarray
res = de_mcmc_ensemble(loglik_batch_fn, priors, n_replicates=2, n_steps=2400, burnin_frac=0.35, seed=42)
# 2) Noisy/multimodal likelihoods: waste_free_smc_mcmc(loglik_batch_fn, priors, n_clouds=2, total_eval_budget=6000)
# 3) Expensive simulators (exact MH): emulator_proposal_imh(log_lik_1d_fn, priors, n_pilot=256, n_draws_per_chain=400)
save_sampler_result_netcdf("output/posterior_h1.nc", res)
```""",
    "bakeoff": """\
## 4. Fast Multi-Hypothesis Rolling OOS Bake-Off & Stacking
```python
from v3.lib.bakeoff import rolling_bakeoff, prior_posterior_contraction, stacking_weights

bo = rolling_bakeoff({"h1": pred_h1, "h2": pred_h2}, rolling_obs_df, target_cols=["cases"], acf_lags=(1, 2))
print(bo["report_md"])                       # CRPS, WAPE, persistence ratio, 95% cov, sharpness, PPC flags
ident = prior_posterior_contraction(res["prior_draws"], res["posterior_draws"])
stk = stacking_weights({"h1": pred_h1, "h2": pred_h2}, rolling_obs_df, target_cols=["cases"])
```""",
    "ssm": """\
## 5. Vectorized State-Space Particle Filter (Low-Count / Stochastic Dynamics)
```python
from v3.lib.calib_ssm import bootstrap_particle_filter, make_pf_loglik_batch, make_pf_loglik_1d, pf_loglik_variance_diagnostic

diag = pf_loglik_variance_diagnostic(build_fns_for_theta, theta_map, obs_vec, n_particles_grid=(64, 128, 256))
ll_fn = make_pf_loglik_batch(build_fns_for_theta, obs_vec, n_particles=diag["recommended_n_particles"] or 256)
# For emulator_proposal_imh: ll_1d = make_pf_loglik_1d(build_fns_for_theta, param_names, obs_vec, ...)
# Capture filtered latent states at both rolling and holdout origins in one pass:
pf = bootstrap_particle_filter(init_fn, step_fn, obs_ll_fn, obs_vec, extract_origins=(t_roll, t_full))
```""",
    "audit": """\
## 6. Pre-Submit Self-Audit (Probes + Billing & Pre-Policy Checks)
```python
from v3.eval_protocol import ProbeConfig
from v3.lib.quickstart import self_audit_model
from v3.schema import ManifestV2

audit = self_audit_model(
    model, ManifestV2.from_yaml_file("output/manifest.yaml"), draws_df, host_data,
    config=ProbeConfig(origin=origin, horizon=horizon, baseline_scenario="StatusQuo",
                       active_scenario="Intervention", lever_id="main_lever", unit_cost=unit_cost),
)
if not audit["ok"]:
    raise SystemExit(audit["violations"])
```
Then run: `python -m v3.host_runner preflight <app_dir> --smoke`.""",
}


def render_quickstart(section: str = "all") -> str:
    """Render concise v5 contract quickstart markdown (all sections or a single section)."""
    key = str(section or "all").strip().lower()
    if key == "all":
        header = "# v5 Modeling Contract & Zone-B Primitives Quickstart\n"
        return header + "\n\n".join(_SECTIONS[k] for k in ("interface", "manifest", "calib", "bakeoff", "ssm", "audit"))
    if key not in _SECTIONS:
        raise ValueError(f"Unknown quickstart section {section!r}; expected 'all' or one of {sorted(_SECTIONS)}")
    return _SECTIONS[key]


def save_sampler_result_netcdf(
    path: str | Path,
    res: Mapping[str, Any],
    *,
    operational_prior: Mapping[str, np.ndarray] | None = None,
    extra_sample_stats: Mapping[str, Any] | None = None,
) -> Path:
    """Save a Zone-B sampler result dict directly to a host-auditable h5netcdf bundle.

    Compatible with `de_mcmc_ensemble`, `waste_free_smc_mcmc`, `surrogate_smc_calib`,
    and `emulator_proposal_imh`. Validates shape uniformity across ALL posterior variables
    and requires >=2 unique replicate IDs whenever `replicate_id` is supplied.
    """
    if not isinstance(res, Mapping):
        raise TypeError(f"Expected sampler result mapping, got {type(res).__name__}")
    if bool(res.get("degenerate")):
        reason = res.get("stopped_reason") or "degenerate"
        raise ValueError(f"Refusing to save degenerate sampler result ({res.get('sampler', 'unknown')}: {reason})")
    post = res.get("posterior")
    if not isinstance(post, Mapping) or not post:
        raise ValueError(
            "Sampler result lacks non-empty 2D 'posterior' mapping {param: (chain, draw)}; "
            "cannot export host-auditable chains."
        )

    post_clean: dict[str, np.ndarray] = {}
    cd_shape: tuple[int, int] | None = None
    for k, v in post.items():
        arr = np.asarray(v, dtype=float)
        if arr.ndim < 2 or arr.shape[0] < 2 or arr.shape[1] < 4:
            raise ValueError(f"Posterior array {k!r} must have shape (chain>=2, draw>=4, ...), got {arr.shape}")
        if cd_shape is None:
            cd_shape = (int(arr.shape[0]), int(arr.shape[1]))
        elif arr.shape[:2] != cd_shape:
            raise ValueError(f"Posterior array {k!r} shape {arr.shape[:2]} != expected (chain, draw)={cd_shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Posterior array {k!r} contains non-finite values")
        post_clean[str(k)] = arr

    if cd_shape is None:
        raise ValueError("Empty posterior mapping")
    sample_stats: dict[str, Any] = {}
    if isinstance(res.get("sample_stats"), Mapping):
        sample_stats.update({str(k): v for k, v in res["sample_stats"].items() if v is not None})
    sample_stats.setdefault("draws_ordered", True)
    if extra_sample_stats:
        sample_stats.update({str(k): v for k, v in extra_sample_stats.items() if v is not None})

    rep_id = res.get("replicate_id")
    if rep_id is None and isinstance(sample_stats.get("replicate_id"), (np.ndarray, list, tuple)):
        rep_id = sample_stats["replicate_id"]
    if rep_id is not None:
        rep_arr = np.asarray(rep_id, dtype=int).ravel()
        if rep_arr.size != cd_shape[0]:
            raise ValueError(f"replicate_id length {rep_arr.size} != chain count {cd_shape[0]}")
        if int(np.unique(rep_arr).size) < 2:
            raise ValueError(
                f"replicate_id has only {int(np.unique(rep_arr).size)} unique replicate(s); "
                "host audit requires >= 2 independent replicates (run with n_replicates>=2)"
            )
    else:
        rep_arr = None

    surr_audit = res.get("surrogate_audit")
    surr_payload = (
        {str(k): v for k, v in surr_audit.items() if v is not None}
        if isinstance(surr_audit, Mapping) and surr_audit
        else None
    )

    return save_posterior_netcdf(
        path,
        posterior=post_clean,
        sample_stats=sample_stats,
        surrogate_audit=surr_payload,
        operational_prior=operational_prior,
        replicate_id=rep_arr,
    )


def _pkey_cmp(val: Any) -> tuple[Any, ...]:
    kind, key = parse_period_key(val)
    return (kind, key[1] if kind.startswith("iso:") else key)


def _billed_and_gross_cost_cols(manifest: ManifestV2, lever_ids: Sequence[str]) -> tuple[list[str], list[str]]:
    lset = set(lever_ids)
    res_cols: list[str] = []
    cost_cols: list[str] = []
    for t in manifest.targets:
        if not (t.lever_id in lset or (t.lever_id is None and t.lever_priced_id in lset)):
            continue
        if t.kind == "resource_flow" and t.flow_role == "billed":
            res_cols.append(t.target_id)
        elif t.kind == "cost_flow" and not (
            t.cost_basis and t.cost_basis.strip().lower().startswith(("net", "discounted"))
        ):
            cost_cols.append(t.target_id)
    return res_cols, cost_cols


def _check_all_targets_finite(df: pd.DataFrame, manifest: ManifestV2, tag: str) -> list[Violation]:
    viols: list[Violation] = []
    for t in manifest.targets:
        col = t.target_id
        if col not in df.columns:
            viols.append(Violation(FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL, f"{tag}:{col}", detail="missing column"))
            continue
        vals = df[col].to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            viols.append(Violation(FailureCode.NONFINITE_OUTPUT, CheckState.FAIL, f"{tag}:{col}", detail="NaN/Inf output"))
    return viols


def _resolve_uc_vec(df: pd.DataFrame, draws: pd.DataFrame, unit_cost: float | str | None) -> np.ndarray | None:
    if unit_cost is None:
        return None
    if isinstance(unit_cost, str):
        if unit_cost not in draws.columns:
            return None
        per_draw = draws.reset_index(drop=True)[unit_cost].to_numpy(dtype=float)
        return per_draw[df["draw_id"].astype(int).to_numpy()]
    if isinstance(unit_cost, bool) or not isinstance(unit_cost, (int, float)) or not math.isfinite(float(unit_cost)):
        return None
    return np.full(len(df), float(unit_cost), dtype=float)


def self_audit_model(
    model: AgentModel,
    manifest: ManifestV2,
    draws: pd.DataFrame,
    data: HostData,
    *,
    config: ProbeConfig,
    policy: PolicyThresholds | None = None,
    leadin_origin: Any = None,
    leadin_horizon: int | None = None,
    pre_policy_cutoff: Any = None,
) -> dict[str, Any]:
    """Run host perturbation probes plus pre-submit billing, mid-scale, and pre-policy checks.

    Note on `leadin_origin` / `pre_policy_cutoff`: supply these ONLY for models with a fixed
    calendar policy start (`period > pre_policy_cutoff`, defaulting to `config.origin` when
    omitted) to verify that active policy scenarios do not mutate history on `period <= cutoff`.
    """
    pol = policy if policy is not None else PolicyThresholds()
    viols: list[Violation] = list(run_perturbation_probes(model, manifest, draws, data, config, policy=pol))
    extra_checks: dict[str, str] = {}

    lids = config.active_lever_ids()
    billed_res_cols, gross_cost_cols = _billed_and_gross_cost_cols(manifest, lids)
    billed_cols = billed_res_cols + gross_cost_cols
    sliced = data.slice_for_origin(config.origin)
    seeds_a = config.seeds or tuple(range(101, 101 + manifest.engine.probe_replicates))

    if billed_cols:
        df_act = model.forecast_batch(
            draws, sliced, origin=config.origin, horizon=config.horizon,
            scenarios=(config.active_scenario,), seeds=seeds_a, overrides=None,
        )
        # 1. Strict billing invariance at effect_scale=0 (catches effect_scale leaking into billed quantities)
        df_ze = model.forecast_batch(
            draws, sliced, origin=config.origin, horizon=config.horizon,
            scenarios=(config.active_scenario,), seeds=seeds_a,
            overrides=ProbeOverrides(effect_scale={lid: 0.0 for lid in lids}),
        )
        merged, m_err = merge_strict(df_ze, df_act, billed_cols)
        if m_err or merged is None:
            viols.extend(m_err)
            extra_checks["billed_invariance_zero_efficacy"] = "FAIL"
        else:
            b_ok = True
            for col in billed_cols:
                a = merged[f"{col}_l"].to_numpy(dtype=float)
                b = merged[f"{col}_r"].to_numpy(dtype=float)
                diff = np.abs(a - b)
                tol = pol.probe_atol + 1e-4 * np.abs(b)
                if not (np.isfinite(diff).all() and bool(np.all(diff <= tol))):
                    worst = float(np.max(diff / np.maximum(pol.probe_atol, np.abs(b))))
                    viols.append(
                        Violation(
                            FailureCode.TREATED_BILLED_MISMATCH,
                            CheckState.FAIL,
                            f"self_audit:zero_eff_billed:{col}",
                            observed=worst,
                            limit=1e-4,
                            detail="billed flow/cost changed when effect_scale=0",
                        )
                    )
                    b_ok = False
            extra_checks["billed_invariance_zero_efficacy"] = "PASS" if b_ok else "FAIL"

        # 2. Intermediate lever_scale=0.5 sanity: full finiteness + per-cell bounds + cost==qty*uc parity
        df_half = model.forecast_batch(
            draws, sliced, origin=config.origin, horizon=config.horizon,
            scenarios=(config.active_scenario,), seeds=seeds_a,
            overrides=ProbeOverrides(lever_scale={lid: 0.5 for lid in lids}),
        )
        fin_viols = _check_all_targets_finite(df_half, manifest, "self_audit:half_lever")
        viols.extend(fin_viols)
        m_half, mh_err = merge_strict(df_half, df_act, billed_cols)
        if fin_viols or mh_err or m_half is None:
            viols.extend(mh_err)
            extra_checks["intermediate_lever_scale"] = "FAIL"
        else:
            h_ok = True
            for col in billed_cols:
                hv = m_half[f"{col}_l"].to_numpy(dtype=float)
                fv = m_half[f"{col}_r"].to_numpy(dtype=float)
                # Every cell must be non-negative and <= full cell; active positive cells must strictly scale down
                if float(np.min(hv)) < -pol.probe_atol:
                    viols.append(
                        Violation(
                            FailureCode.TREATED_BILLED_MISMATCH, CheckState.FAIL,
                            f"self_audit:half_lever:{col}", observed=float(np.min(hv)), limit=0.0,
                            detail="negative billed flow/cost at lever_scale=0.5",
                        )
                    )
                    h_ok = False
                    continue
                pos = fv > pol.probe_atol
                if np.any(pos):
                    over_full = hv[pos] > fv[pos] * (1.0 - 1e-4) + pol.probe_atol
                    at_zero = hv[pos] <= pol.probe_atol
                    if np.any(over_full) or np.any(at_zero):
                        viols.append(
                            Violation(
                                FailureCode.TREATED_BILLED_MISMATCH, CheckState.FAIL,
                                f"self_audit:half_lever:{col}",
                                observed=float(np.mean(hv[pos] / fv[pos])),
                                limit=0.5,
                                detail="cell-level lever_scale=0.5 flow/cost not strictly between 0 and full on active cells",
                            )
                        )
                        h_ok = False
            # Verify cost == qty * unit_cost parity at lever_scale=0.5 when unit_cost is known
            uc_vec = _resolve_uc_vec(df_half, draws, config.unit_cost)
            if h_ok and uc_vec is not None and billed_res_cols and gross_cost_cols:
                qty_half = sum(df_half[c].to_numpy(dtype=float) for c in billed_res_cols)
                for c_col in gross_cost_cols:
                    cost_half = df_half[c_col].to_numpy(dtype=float)
                    exp_half = qty_half * uc_vec
                    diff_c = np.abs(cost_half - exp_half)
                    if not bool(np.all(diff_c <= pol.probe_atol + 1e-4 * np.abs(exp_half))):
                        viols.append(
                            Violation(
                                FailureCode.TREATED_BILLED_MISMATCH, CheckState.FAIL,
                                f"self_audit:half_lever_cost_parity:{c_col}",
                                detail="gross cost != billed_qty * unit_cost at lever_scale=0.5",
                            )
                        )
                        h_ok = False
            extra_checks["intermediate_lever_scale"] = "PASS" if h_ok else "FAIL"

    # 3. Optional pre-policy history invariance across ALL probe seeds (for fixed-calendar policy start models)
    if leadin_origin is not None and leadin_horizon is not None:
        obs_cols = [t.target_id for t in manifest.targets if t.kind == "observable"]
        cutoff_val = config.origin if pre_policy_cutoff is None else pre_policy_cutoff
        if obs_cols:
            df_lead = model.forecast_batch(
                draws, data.slice_for_origin(leadin_origin), origin=leadin_origin, horizon=int(leadin_horizon),
                scenarios=(config.baseline_scenario, config.active_scenario), seeds=seeds_a, overrides=None,
            )
            cut_key = _pkey_cmp(cutoff_val)
            pre_mask = df_lead["period"].map(lambda p: _pkey_cmp(p) <= cut_key)
            pre_df = df_lead.loc[pre_mask]
            pre_base = pre_df.loc[pre_df["scenario"] == config.baseline_scenario].copy()
            pre_act = pre_df.loc[pre_df["scenario"] == config.active_scenario].copy()
            if pre_base.empty or pre_act.empty:
                viols.append(
                    Violation(
                        FailureCode.SCHEMA_VALIDATION_ERROR, CheckState.FAIL,
                        "self_audit:pre_origin:missing_rows",
                        detail="pre-policy history check produced empty baseline or active rows for period <= cutoff",
                    )
                )
                extra_checks["pre_origin_history_invariance"] = "FAIL"
            else:
                m_pre, mp_err = merge_strict(pre_act, pre_base, obs_cols)
                if mp_err or m_pre is None:
                    viols.extend(mp_err)
                    extra_checks["pre_origin_history_invariance"] = "FAIL"
                else:
                    p_ok = True
                    for col in obs_cols:
                        diff = np.abs(m_pre[f"{col}_l"].to_numpy(dtype=float) - m_pre[f"{col}_r"].to_numpy(dtype=float))
                        if not (np.isfinite(diff).all() and float(diff.max()) <= pol.probe_atol):
                            viols.append(
                                Violation(
                                    FailureCode.HOLDOUT_EXPOSURE_BREACH, CheckState.FAIL,
                                    f"self_audit:pre_origin:{col}",
                                    observed=float(diff.max()),
                                    limit=pol.probe_atol,
                                    detail="active scenario altered pre-policy observables (period <= cutoff)",
                                )
                            )
                            p_ok = False
                    extra_checks["pre_origin_history_invariance"] = "PASS" if p_ok else "FAIL"

    return {
        "ok": len(viols) == 0,
        "n_violations": len(viols),
        "extra_checks": extra_checks,
        "violations": [
            {
                "code": v.code.value,
                "state": v.state.value,
                "subject": v.subject,
                "observed": v.observed,
                "limit": v.limit,
                "detail": v.detail,
            }
            for v in viols
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print v5 modeling contract and Zone-B primitives quickstart.")
    parser.add_argument(
        "--section",
        default="all",
        choices=("all", "interface", "manifest", "calib", "bakeoff", "ssm", "audit"),
        help="Quickstart section to print (default: all).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(render_quickstart(args.section))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
