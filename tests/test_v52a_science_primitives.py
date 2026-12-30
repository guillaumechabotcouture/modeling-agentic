"""Tests for v5.2a Zone-B scientific primitives: calib_ssm, bakeoff, and quickstart."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from v3.error_codes import PolicyThresholds
from v3.eval_protocol import HostData, ProbeConfig, ProbeOverrides
from v3.lib import (
    autonomous_ppc_diagnostics,
    bootstrap_particle_filter,
    de_mcmc_ensemble,
    emulator_proposal_imh,
    make_pf_loglik_batch,
    pf_loglik_variance_diagnostic,
    prior_posterior_contraction,
    render_quickstart,
    residual_diagnostics,
    rolling_bakeoff,
    save_sampler_result_netcdf,
    self_audit_model,
    stacking_weights,
    surrogate_smc_calib,
    waste_free_smc_mcmc,
)
from v3.lib.calib import PriorSpec
from v3.posterior_audit import audit_posterior_artifact
from v3.schema import EngineSpec, HypothesisRef, ManifestV2, ParameterSpec, TargetSpec


# ---------------------------------------------------------------------------
# 1. State-Space Particle Filter (`v3.lib.calib_ssm`)
# ---------------------------------------------------------------------------


def _kalman_ar1_loglik(obs: np.ndarray, *, phi: float, q_sd: float, r_sd: float, x0_sd: float = 1.0) -> float:
    """Exact marginal log-likelihood of 1D linear-Gaussian AR(1) via Kalman filter."""
    m = 0.0
    v = x0_sd * x0_sd
    ll = 0.0
    for y in obs:
        m = phi * m
        v = (phi * phi) * v + q_sd * q_sd
        if not np.isnan(y):
            s = v + r_sd * r_sd
            ll += -0.5 * (math.log(2.0 * math.pi * s) + ((float(y) - m) ** 2) / s)
            k = v / s
            m = m + k * (float(y) - m)
            v = (1.0 - k) * v
    return ll


def _make_ar1_builders(q_sd: float = 0.5, r_sd: float = 0.6):
    def _build(th: dict[str, float]):
        phi = float(th["phi"])

        def init_fn(n_p: int, rng: np.random.Generator) -> np.ndarray:
            return rng.normal(0.0, 1.0, size=(n_p, 1))

        def step_fn(particles: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
            return phi * particles + rng.normal(0.0, q_sd, size=particles.shape)

        def obs_ll_fn(particles: np.ndarray, y: float, t: int) -> np.ndarray:
            diff = float(y) - particles[:, 0]
            return -0.5 * (math.log(2.0 * math.pi * r_sd * r_sd) + (diff * diff) / (r_sd * r_sd))

        return init_fn, step_fn, obs_ll_fn

    return _build


def test_bootstrap_particle_filter_matches_exact_kalman_and_extracts_origins() -> None:
    rng = np.random.default_rng(7)
    phi, q_sd, r_sd = 0.8, 0.5, 0.6
    T = 25
    x = np.zeros(T)
    y = np.zeros(T)
    cur = rng.normal(0.0, 1.0)
    for t in range(T):
        cur = phi * cur + rng.normal(0.0, q_sd)
        x[t] = cur
        y[t] = cur + rng.normal(0.0, r_sd)
    y[10] = np.nan  # missing observation must pass through without collapsing

    exact_ll = _kalman_ar1_loglik(y, phi=phi, q_sd=q_sd, r_sd=r_sd)
    init_fn, step_fn, obs_ll_fn = _make_ar1_builders(q_sd, r_sd)({"phi": phi})

    res = bootstrap_particle_filter(
        init_fn,
        step_fn,
        obs_ll_fn,
        y,
        n_particles=1024,
        seed=123,
        extract_origins=(9, 10, 24),
        return_one_step_pred=True,
        obs_pred_fn=lambda p, t, g: p[:, 0] + g.normal(0.0, r_sd, size=p.shape[0]),
    )
    assert not res["collapsed"]
    assert abs(res["loglik"] - exact_ll) < 0.25, (res["loglik"], exact_ll)
    assert set(res["origin_states"].keys()) == {9, 10, 24}
    for idx in (9, 10, 24):
        st = res["origin_states"][idx]
        assert st["particles"].shape == (1024, 1)
        assert abs(float(np.sum(st["weights"])) - 1.0) < 1e-10
        mean_st = float(np.tensordot(st["weights"], st["particles"], axes=(0, 0))[0])
        assert abs(mean_st - float(res["filtered_mean"][idx, 0])) < 1e-10
    assert res["one_step_pred"] is not None
    assert res["one_step_pred"].shape == (T, 1024)
    assert np.all(np.isfinite(res["one_step_pred"]))


def test_pf_batch_loglik_modes_and_variance_diagnostic() -> None:
    rng = np.random.default_rng(19)
    obs = rng.normal(0.0, 1.0, size=15)
    builder = _make_ar1_builders(0.5, 0.6)

    # Shared CRN mode is strictly deterministic across repeated calls
    ll_shared = make_pf_loglik_batch(builder, obs, n_particles=128, crn_mode="shared", seed=99, workers=2)
    th = {"phi": np.array([0.2, 0.6, 0.85])}
    v1 = ll_shared(th)
    v2 = ll_shared(th)
    assert v1.shape == (3,) and np.all(np.isfinite(v1))
    assert np.array_equal(v1, v2)

    # Per-eval mode draws fresh seeds across calls
    ll_fresh = make_pf_loglik_batch(builder, obs, n_particles=128, n_pf_reps=2, crn_mode="per_eval", seed=99)
    f1 = ll_fresh(th)
    f2 = ll_fresh(th)
    assert np.all(np.isfinite(f1)) and not np.array_equal(f1, f2)

    # Variance diagnostic picks a particle count meeting target SD
    diag = pf_loglik_variance_diagnostic(
        builder, {"phi": 0.6}, obs, n_particles_grid=(32, 128, 512), n_reps=10, seed=5, target_sd=1.2
    )
    assert len(diag["grid"]) == 3
    assert diag["recommended_n_particles"] in (32, 128, 512)
    assert diag["grid"][-1]["sd_loglik"] <= diag["grid"][0]["sd_loglik"] + 0.2


# ---------------------------------------------------------------------------
# 2. Multi-Hypothesis Rolling Bake-Off, PPC, Contraction, Stacking (`v3.lib.bakeoff`)
# ---------------------------------------------------------------------------


def _make_pred_df(obs_df: pd.DataFrame, *, mean_fn, sd_val: float, n_draws: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_draws):
        for _, r in obs_df.iterrows():
            mu = float(mean_fn(int(r["period"]), str(r["stratum"]), float(r["cases"])))
            y_sim = max(0.0, mu + rng.normal(0.0, sd_val))
            rows.append({
                "scenario": "baseline",
                "draw_id": d,
                "seed": 0,
                "period": int(r["period"]),
                "stratum": str(r["stratum"]),
                "cases": y_sim,
            })
    return pd.DataFrame(rows)


def test_rolling_bakeoff_ranks_and_flags_calibration_and_ppc_defects() -> None:
    periods = np.arange(1, 21)
    obs_rows = []
    for st, base in (("A", 100.0), ("B", 40.0)):
        for p in periods:
            # Alternating biennial-style oscillation
            val = base * (1.5 if p % 2 == 0 else 0.5)
            obs_rows.append({"period": int(p), "stratum": st, "cases": val})
    obs_df = pd.DataFrame(obs_rows)

    good = _make_pred_df(obs_df, mean_fn=lambda p, s, y: y * 1.02, sd_val=6.0, seed=1)
    narrow = _make_pred_df(obs_df, mean_fn=lambda p, s, y: y + 12.0, sd_val=0.5, seed=2)
    wide = _make_pred_df(obs_df, mean_fn=lambda p, s, y: y, sd_val=150.0, seed=3)
    flat = _make_pred_df(obs_df, mean_fn=lambda p, s, y: 70.0 if s == "A" else 28.0, sd_val=5.0, seed=4)

    bo = rolling_bakeoff(
        {"good": good, "narrow": narrow, "wide": wide, "flat": flat},
        obs_df,
        target_cols=["cases"],
        acf_lags=(1, 2),
    )
    assert bo["winner"] == "good"
    assert "UNDERCOVERED_95PI" in bo["candidates"]["narrow"]["flags"]
    assert "WIDE_TAILS" in bo["candidates"]["wide"]["flags"]
    assert any(f.startswith("PPC_STRUCT_MISS") for f in bo["candidates"]["flat"]["flags"])
    assert "| Rank | Candidate |" in bo["report_md"]

    # Autonomous PPC catches lag-2 periodicity collapse in flat model
    ppc_flat = autonomous_ppc_diagnostics(flat, obs_df, ["cases"], lags=(1, 2))
    assert ppc_flat["n_outside_90pi"] >= 2
    assert ppc_flat["series"]["cases:A"]["metrics"]["acf_lag_2"]["obs"] > 0.8

    # Residual diagnostics returns top worst residuals and per-group metrics
    rd = residual_diagnostics(narrow, obs_df, ["cases"], top_k=5)
    assert len(rd["worst_residuals"]) == 5
    assert "cases:A" in rd["by_group"] and "cases:B" in rd["by_group"]


def test_prior_posterior_contraction_flags_prior_dominated_params() -> None:
    rng = np.random.default_rng(11)
    prior = {"identifiable": rng.normal(0.0, 2.0, 2000), "unidentified": rng.normal(1.0, 1.0, 2000)}
    post = {"identifiable": rng.normal(1.5, 0.2, 1000), "unidentified": rng.normal(1.05, 0.98, 1000)}
    rep = prior_posterior_contraction(prior, post, weak_contraction_thresh=0.85)
    assert rep["prior_dominated_params"] == ["unidentified"]
    assert rep["per_param"]["identifiable"]["sd_ratio"] < 0.2
    assert rep["per_param"]["identifiable"]["prior_dominated"] is False


def test_stacking_weights_exact_convex_crps_mixture() -> None:
    # Analytical check: m1 = obs - 10, m2 = obs + 10 (deterministic point masses) ->
    # exact CRPS-optimal mixture is 50/50 with 50% CRPS reduction!
    obs_df = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [100.0, 120.0, 90.0, 110.0]})
    m1 = pd.DataFrame({
        "scenario": "b", "draw_id": 0, "seed": 0,
        "period": [1, 2, 3, 4], "cases": [90.0, 110.0, 80.0, 100.0],
    })
    m2 = pd.DataFrame({
        "scenario": "b", "draw_id": 0, "seed": 0,
        "period": [1, 2, 3, 4], "cases": [110.0, 130.0, 100.0, 120.0],
    })
    stk = stacking_weights({"m1": m1, "m2": m2}, obs_df, target_cols=["cases"])
    assert abs(stk["weights"]["m1"] - 0.5) < 1e-3
    assert abs(stk["weights"]["m2"] - 0.5) < 1e-3
    assert abs(stk["crps_gain_pct"] - 50.0) < 0.5


# ---------------------------------------------------------------------------
# 3. Quickstart CLI, Universal Sampler -> NetCDF Bridge, & Self-Audit
# ---------------------------------------------------------------------------


def test_quickstart_cli_and_manifest_snippet_valid() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "v3.lib.quickstart", "--section", "manifest"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    full = render_quickstart("all")
    assert "de_mcmc_ensemble" in full and "rolling_bakeoff" in full and "bootstrap_particle_filter" in full
    # Extract YAML block from manifest section and validate strictly with ManifestV2
    man_md = render_quickstart("manifest")
    yaml_body = man_md.split("```yaml\n", 1)[1].split("```", 1)[0]
    manifest = ManifestV2.from_dict(yaml.safe_load(yaml_body))
    assert manifest.schema_version == 2
    # Verify PriorSpec snippet parses and constructs cleanly
    cal_md = render_quickstart("calib")
    ps_line = next(ln for ln in cal_md.splitlines() if ln.strip().startswith("priors = [PriorSpec("))
    ns: dict[str, Any] = {"PriorSpec": PriorSpec}
    exec(ps_line, ns)
    assert len(ns["priors"]) == 1 and ns["priors"][0].name == "beta"


def _run_all_four_zone_b_samplers() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    priors = [
        PriorSpec("a", "normal", 0.0, 1.5, lo=-5.0, hi=5.0),
        PriorSpec("b", "normal", 0.0, 1.5, lo=-5.0, hi=5.0),
    ]

    def _ll(th: dict[str, np.ndarray]) -> np.ndarray:
        a = np.asarray(th["a"], dtype=float)
        b = np.asarray(th["b"], dtype=float)
        return -0.5 * (((a - 0.5) / 0.4) ** 2 + ((b + 0.3) / 0.5) ** 2)

    def _ll_1d(theta_vec: np.ndarray) -> float:
        a, b = float(theta_vec[0]), float(theta_vec[1])
        return -0.5 * (((a - 0.5) / 0.4) ** 2 + ((b + 0.3) / 0.5) ** 2)

    res_de = de_mcmc_ensemble(_ll, priors, n_replicates=2, n_chains_per_rep=6, n_steps=480, burnin_frac=0.30, seed=11)
    res_wf = waste_free_smc_mcmc(
        _ll, priors, n_clouds=2, n_smc_anc=12, p_smc_steps=4, n_chains_per_cloud=6,
        total_eval_budget=6000, seed=13,
    )
    res_surr = surrogate_smc_calib(
        _ll, priors, fresh_loglik_fn=lambda th: _ll(th), n_smc_anc=24, p_smc_steps=4, smc_max_evals=400,
        n_active_waves=1, active_batch=48, n_groups=2, chains_per_group=6, ram_sweeps=560, ram_burn=120,
        n_verify=64, seed=17,
    )
    res_imh = emulator_proposal_imh(
        _ll_1d, priors, n_pilot=96, n_replicates=2, n_draws_per_chain=420, n_burn=60,
        n_refine_rounds=1, n_verify_audit=64, seed=23,
    )
    return res_de, res_wf, res_surr, res_imh


def _make_two_param_manifest(h_ref: HypothesisRef) -> ManifestV2:
    return ManifestV2(
        schema_version=2,
        active_hypotheses=(h_ref,),
        rejected_hypotheses=(),
        engine=EngineSpec(kind="deterministic_ode", discretization="adaptive_ode", probe_replicates=2),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
            TargetSpec("ledger_residual", "conservation", conservation_role="ledger_residual"),
        ),
        parameters=(
            ParameterSpec("a", "calibrated", -5.0, 5.0),
            ParameterSpec("b", "calibrated", -5.0, 5.0),
        ),
        contract_levers=(),
        invariants=(),
    )


def _extract_rep_id(res: dict[str, Any]) -> np.ndarray | None:
    raw = res.get("replicate_id")
    if raw is None and isinstance(res.get("sample_stats"), dict):
        raw = res["sample_stats"].get("replicate_id")
    if raw is None and isinstance(res.get("coords"), dict):
        raw = res["coords"].get("replicate_id")
    return None if raw is None else np.asarray(raw, dtype=int)


def _save_result_npz(path: Path, res: dict[str, Any]) -> Path:
    post = {k: np.asarray(v, dtype=float) for k, v in res["posterior"].items()}
    first = next(iter(post.values()))
    arrays: dict[str, Any] = {f"posterior/{k}": v for k, v in post.items()}
    arrays["draw"] = np.arange(first.shape[1], dtype=int)
    for k, v in (res.get("sample_stats") or {}).items():
        if v is not None:
            arrays[f"sample_stats/{k}"] = np.asarray(v)
    rep_id = _extract_rep_id(res)
    if rep_id is not None:
        arrays["replicate_id"] = rep_id
    if isinstance(res.get("surrogate_audit"), dict):
        for k, v in res["surrogate_audit"].items():
            if v is not None and not isinstance(v, dict):
                arrays[f"surrogate_audit/{k}"] = np.asarray(v)
    np.savez(path, **arrays)
    return path


def test_all_zone_b_samplers_pass_host_audit_npz_and_validate_bridge(tmp_path: Path) -> None:
    policy = PolicyThresholds()
    res_de, res_wf, res_surr, res_imh = _run_all_four_zone_b_samplers()
    specs = (
        ("de.npz", res_de, "mcmc", False),
        ("wf.npz", res_wf, "mcmc", False),
        ("surr.npz", res_surr, "surrogate_smc", True),
        ("imh.npz", res_imh, "mcmc", False),
    )
    for fname, res, kind, uses_surr in specs:
        assert "posterior" in res and "a" in res["posterior"] and "b" in res["posterior"]
        arr_a = np.asarray(res["posterior"]["a"])
        assert arr_a.ndim == 2 and arr_a.shape[0] >= 2
        rep_id = _extract_rep_id(res)
        if fname != "imh.npz":
            assert rep_id is not None and len(np.unique(rep_id)) >= 2
        p_npz = _save_result_npz(tmp_path / fname, res)
        h_ref = HypothesisRef("h1", 1.0, str(p_npz), inference_kind=kind, uses_surrogate=uses_surr)
        viols = audit_posterior_artifact(p_npz, spec=h_ref, manifest=_make_two_param_manifest(h_ref), policy=policy)
        assert not viols, (fname, viols)

    with pytest.raises(ValueError, match="degenerate"):
        save_sampler_result_netcdf(tmp_path / "bad.nc", {"degenerate": True, "sampler": "test"})


def test_save_sampler_result_netcdf_passes_host_audit_for_all_zone_b_samplers(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    policy = PolicyThresholds()
    res_de, res_wf, res_surr, res_imh = _run_all_four_zone_b_samplers()
    specs = (
        ("de.nc", res_de, "mcmc", False),
        ("wf.nc", res_wf, "mcmc", False),
        ("surr.nc", res_surr, "surrogate_smc", True),
        ("imh.nc", res_imh, "mcmc", False),
    )
    for fname, res, kind, uses_surr in specs:
        p_nc = save_sampler_result_netcdf(tmp_path / fname, res)
        assert p_nc.is_file()
        h_ref = HypothesisRef("h1", 1.0, str(p_nc), inference_kind=kind, uses_surrogate=uses_surr)
        viols = audit_posterior_artifact(p_nc, spec=h_ref, manifest=_make_two_param_manifest(h_ref), policy=policy)
        assert not viols, (fname, viols)


class _ToyAuditModel:
    def __init__(self, *, defect: str = "none") -> None:
        self.defect = defect

    def forecast_batch(
        self,
        draws: pd.DataFrame,
        data: HostData,
        *,
        origin: Any,
        horizon: int,
        scenarios: tuple[str, ...],
        seeds: tuple[int, ...],
        overrides: ProbeOverrides | None = None,
    ) -> pd.DataFrame:
        ls = float((overrides.lever_scale or {}).get("vax", 1.0)) if overrides else 1.0
        es = float((overrides.effect_scale or {}).get("vax", 1.0)) if overrides else 1.0
        upm = float((overrides.unit_price_mult or {}).get("vax", 1.0)) if overrides else 1.0
        rows = []
        for d_idx, row in draws.reset_index(drop=True).iterrows():
            beta = float(row["beta"])
            for sc in scenarios:
                act = 1.0 if sc == "Vax" else 0.0
                for s in seeds:
                    for h in range(1, int(horizon) + 1):
                        p = int(origin) + h
                        active_now = act if p > 5 else 0.0
                        if self.defect == "half_switch":
                            cov = active_now * (1.0 if ls > 0.0 else 0.0)
                        else:
                            cov = active_now * ls
                        billed = 100.0 * cov * (es if self.defect == "billed_uses_es" else 1.0)
                        eff_red = 0.4 * cov * es
                        pre_leak = 5.0 if (self.defect == "pre_origin_leak" and sc == "Vax" and p <= 5) else 0.0
                        cases = max(0.0, beta * 50.0 * (1.0 - eff_red) + pre_leak)
                        rows.append({
                            "scenario": sc,
                            "draw_id": int(d_idx),
                            "seed": int(s),
                            "period": p,
                            "cases": cases,
                            "doses": billed,
                            "cost": billed * 10.0 * upm,
                            "min_state": 0.0,
                            "ledger_residual": 0.0,
                        })
        return pd.DataFrame(rows)


def _toy_manifest() -> ManifestV2:
    return ManifestV2(
        schema_version=2,
        active_hypotheses=(HypothesisRef("h1", 1.0, "output/posterior_h1.nc"),),
        rejected_hypotheses=(),
        engine=EngineSpec(kind="deterministic_ode", discretization="adaptive_ode", probe_replicates=2),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("doses", "resource_flow", lever_id="vax", flow_role="billed"),
            TargetSpec("cost", "cost_flow", lever_id="vax", perspective="health_system", cost_basis="gross_undiscounted"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
            TargetSpec("ledger_residual", "conservation", conservation_role="ledger_residual"),
        ),
        parameters=(ParameterSpec("beta", "calibrated", 0.1, 5.0),),
        contract_levers=("vax",),
        invariants=("CONSERVATION_VIOLATION",),
    )


def test_self_audit_model_passes_clean_and_catches_real_defect_classes() -> None:
    man = _toy_manifest()
    draws = pd.DataFrame({"beta": [1.0, 1.2]})
    obs = pd.DataFrame({"period": [1, 2, 3, 4, 5], "cases": [50.0, 50.0, 50.0, 50.0, 50.0]})
    data = HostData(observations=obs)
    cfg = ProbeConfig(
        origin=5, horizon=3, baseline_scenario="StatusQuo", active_scenario="Vax",
        lever_id="vax", unit_cost=10.0, seeds=(101, 102),
    )

    clean = self_audit_model(_ToyAuditModel(defect="none"), man, draws, data, config=cfg, leadin_origin=0, leadin_horizon=8)
    assert clean["ok"], clean
    assert clean["extra_checks"]["billed_invariance_zero_efficacy"] == "PASS"
    assert clean["extra_checks"]["intermediate_lever_scale"] == "PASS"
    assert clean["extra_checks"]["pre_origin_history_invariance"] == "PASS"

    # Defect 1 (polio-09 class): effect_scale=0 alters billed quantities
    bad_es = self_audit_model(_ToyAuditModel(defect="billed_uses_es"), man, draws, data, config=cfg)
    assert not bad_es["ok"]
    assert bad_es["extra_checks"]["billed_invariance_zero_efficacy"] == "FAIL"

    # Defect 2 (S2-08 class): lever_scale=0.5 ignored (all-or-nothing switch)
    bad_half = self_audit_model(_ToyAuditModel(defect="half_switch"), man, draws, data, config=cfg)
    assert not bad_half["ok"]
    assert bad_half["extra_checks"]["intermediate_lever_scale"] == "FAIL"

    # Defect 3 (MEASLES-10 / S2-10 class): active scenario alters pre-origin history
    bad_pre = self_audit_model(_ToyAuditModel(defect="pre_origin_leak"), man, draws, data, config=cfg, leadin_origin=0, leadin_horizon=8)
    assert not bad_pre["ok"]
    assert bad_pre["extra_checks"]["pre_origin_history_invariance"] == "FAIL"


def test_codex_adversarial_regressions_v52a(tmp_path: Path) -> None:
    """Regressions for every numerical, statistical, and contract finding from Codex review."""
    from v3.lib import make_pf_loglik_1d
    from v3.lib.bakeoff import _cross_expected_abs_diff

    # 1. Centered E|U - V| eliminates large-offset catastrophic cancellation
    big = np.full(2000, 1e12 + 0.2, dtype=float)
    assert _cross_expected_abs_diff(big, big) == 0.0

    # 2. Incomplete forecast cannot win rolling_bakeoff; all-invalid returns winner=None
    obs2 = pd.DataFrame({"period": [1, 2], "cases": [10.0, 20.0]})
    partial = pd.DataFrame({"scenario": "b", "draw_id": 0, "seed": 0, "period": [1], "cases": [10.0]})
    complete = pd.DataFrame({"scenario": "b", "draw_id": 0, "seed": 0, "period": [1, 2], "cases": [11.0, 19.0]})
    bo_mix = rolling_bakeoff({"partial": partial, "complete": complete}, obs2, target_cols=["cases"])
    assert bo_mix["winner"] == "complete"
    assert not bo_mix["candidates"]["partial"]["valid"]
    assert any(f.startswith("INVALID_FORECAST") for f in bo_mix["candidates"]["partial"]["flags"])
    bo_bad = rolling_bakeoff({"partial": partial}, obs2, target_cols=["cases"])
    assert bo_bad["winner"] is None

    # 3. Stacking: all-zero target exact 1/3 vs 2/3, unmatched obs invariance, strict duplicate/stratum errors
    obs_z = pd.DataFrame({"period": [1, 2, 3], "cases": [0.0, 0.0, 0.0]})
    c_a = pd.DataFrame({"period": [1, 2, 3], "cases": [0.0, 2.0, 2.0]})
    c_b = pd.DataFrame({"period": [1, 2, 3], "cases": [2.0, 0.0, 0.0]})
    stk_z = stacking_weights({"A": c_a, "B": c_b}, obs_z, target_cols=["cases"])
    assert abs(stk_z["weights"]["A"] - (1.0 / 3.0)) < 1e-3
    assert abs(stk_z["weights"]["B"] - (2.0 / 3.0)) < 1e-3
    assert abs(sum(stk_z["weights"].values()) - 1.0) < 1e-9

    # Adding an unmatched observation must NOT change weights on scored intersection
    obs_extra = pd.DataFrame({"period": [1, 2, 3, 99], "cases": [0.0, 0.0, 0.0, 1e6]})
    stk_z2 = stacking_weights({"A": c_a, "B": c_b}, obs_extra, target_cols=["cases"])
    assert abs(stk_z2["weights"]["A"] - stk_z["weights"]["A"]) < 1e-6

    # Duplicate observations rejected loudly
    obs_dup = pd.DataFrame({"period": [1, 1, 2], "cases": [1.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="duplicate"):
        stacking_weights({"A": c_a, "B": c_b}, obs_dup, target_cols=["cases"])

    # 4. PF missing observation accounts for survival mass + avoids 0*NaN + independent one-step draws
    def init_nan(n_p, rng):
        return np.zeros((n_p, 1))

    def step_half_nan(p, t, rng):
        out = p.copy()
        if t == 0:
            out[: p.shape[0] // 2, 0] = np.nan
        return out

    pf_miss = bootstrap_particle_filter(
        init_nan, step_half_nan, lambda p, y, t: np.zeros(p.shape[0]), [np.nan],
        n_particles=100, seed=0,
        return_one_step_pred=True,
        obs_pred_fn=lambda p, t, g: p[:, 0] + g.normal(0.0, 1.0, size=p.shape[0]),
    )
    assert abs(pf_miss["loglik"] - math.log(0.5)) < 1e-12
    assert np.isfinite(pf_miss["filtered_mean"][0, 0])
    assert len(np.unique(pf_miss["one_step_pred"][0])) == 100

    # Invalid n_particles fails upfront; make_pf_loglik_1d works with 1D array
    with pytest.raises(ValueError, match="n_particles"):
        make_pf_loglik_batch(_make_ar1_builders(), [0.1, 0.2], n_particles=1)
    ll_1d = make_pf_loglik_1d(_make_ar1_builders(), ["phi"], [0.1, 0.2, 0.3], n_particles=64, seed=3)
    assert math.isfinite(ll_1d(np.array([0.5])))

    # 5. save_sampler_result_netcdf rejects mismatched shapes and single-replicate metadata
    with pytest.raises(ValueError, match="shape"):
        save_sampler_result_netcdf(
            tmp_path / "mismatch.nc",
            {"posterior": {"a": np.zeros((4, 10)), "b": np.zeros((2, 10))}},
        )
    with pytest.raises(ValueError, match="unique replicate"):
        save_sampler_result_netcdf(
            tmp_path / "one_rep.nc",
            {"posterior": {"a": np.zeros((4, 10))}, "replicate_id": np.zeros(4, dtype=int)},
        )

    # 6. Quickstart audit snippet has zero runtime assert statements (-O safe)
    assert "assert " not in render_quickstart("audit")
