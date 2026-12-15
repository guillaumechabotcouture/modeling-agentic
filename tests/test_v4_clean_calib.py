#!/usr/bin/env python3
"""Lean v4 calibration tests: 2-stage prior propagation, pre-lock sanity suite, and bootstrap SMC likelihood."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.lib import calib


def test_propagate_stage1_priors_summaries_draws_and_boundary_guard() -> None:
    """Verify 2-stage micro-to-macro prior propagation from summaries, weighted draws, and boundary-collapse guard."""
    # 1. From Stage-1 posterior summaries (mean/sd, ci_low/ci_high, post_95ci)
    res_sum = calib.propagate_stage1_priors(
        {
            "rate_a": {"mean": 0.35, "sd": 0.04, "prior_sd": 0.20},
            "rate_b": {"median": 0.60, "ci_low": 0.502, "ci_high": 0.698},
            "rate_c": {"post_mean": 0.45, "post_95ci": [0.35, 0.55]},
            "nuisance_d": {"post_mean": 0.50, "post_sd": 0.27},
        },
        variance_inflation=1.44,  # sd_scale = 1.2
        bounds={"rate_a": (0.0, 1.0), "rate_b": (0.0, 1.0), "rate_c": (0.0, 1.0), "nuisance_d": (0.0, 1.0)},
        stage1_prior_sd={"rate_b": 0.25},
        min_contraction=0.20,
    )
    assert "rate_a" in res_sum["contracted_params"]
    assert "rate_b" in res_sum["contracted_params"]
    assert "rate_c" in res_sum["contracted_params"]
    assert "nuisance_d" in res_sum["uncontracted_params"]
    assert res_sum["all_contracted"] is False

    p_a = res_sum["priors_by_name"]["rate_a"]
    assert abs(p_a.a - 0.35) < 1e-9
    assert abs(p_a.b - 0.04 * 1.2) < 1e-9
    assert abs(res_sum["parameters"]["rate_a"]["contraction"] - (1.0 - 0.04**2 / 0.20**2)) < 1e-3

    # Returned PriorSpec must integrate cleanly to 1.0 over bounds
    lo, hi = p_a._bounds()
    area, _ = integrate.quad(lambda z: float(np.exp(p_a.logpdf(np.array([z]))[0])), lo, hi, limit=100)
    assert abs(area - 1.0) < 1e-4

    # 2. Boundary collapse on out-of-bounds draws MUST NOT fabricate contraction=1.0
    rng = np.random.default_rng(17)
    s1_priors = [
        calib.PriorSpec("well_id", "uniform", 0.0, 10.0),
        calib.PriorSpec("oob_wall", "uniform", 0.0, 1.0),
    ]
    res_draw = calib.propagate_stage1_priors(
        {
            "well_id": rng.normal(4.0, 0.3, size=400),
            "oob_wall": np.full(400, -0.5) + rng.normal(0.0, 0.02, size=400),
        },
        stage1_priors=s1_priors,
        variance_inflation=1.25,
    )
    assert res_draw["parameters"]["well_id"]["contracted"] is True
    assert res_draw["parameters"]["oob_wall"]["boundary_collapsed"] is True
    assert res_draw["parameters"]["oob_wall"]["contraction"] == 0.0
    assert res_draw["parameters"]["oob_wall"]["contracted"] is False

    # 3. End-to-end 2-stage AMIS -> propagate_stage1_priors -> Stage-2 AMIS
    s1_res = calib.amis_imis(
        lambda d: -0.5 * ((d["theta"] - 2.0) / 0.3) ** 2,
        [calib.PriorSpec("theta", "normal", 0.0, 2.0, lo=-5.0, hi=5.0)],
        n_init=1500, n_steps=2, n_batch=500, n_post=300, ess_target=400, seed=5,
    )
    prop = calib.propagate_stage1_priors(
        s1_res["all_draws"],
        weights=s1_res["weights"],
        stage1_priors=[calib.PriorSpec("theta", "normal", 0.0, 2.0, lo=-5.0, hi=5.0)],
        variance_inflation=1.25,
    )
    assert prop["all_contracted"] is True
    s2_res = calib.amis_imis(
        lambda d: -0.5 * ((d["theta"] - 2.2) / 0.25) ** 2,
        prop["priors"],
        n_init=1200, n_steps=2, n_batch=400, n_post=300, ess_target=400, seed=9,
    )
    assert 1.95 < float(np.mean(s2_res["posterior_draws"]["theta"])) < 2.25


def test_pre_lock_sanity_check_all_four_gates() -> None:
    """Verify all 4 pre-lock sanity gates catch supercritical blowup, leaks, bad skill, and baseline drift."""
    rng = np.random.default_rng(42)
    t = np.arange(10, dtype=float)

    # Clean passing inputs across all 4 checks
    good_draws = rng.normal(100.0, 12.0, size=(300, 5))
    good_compartments = np.column_stack([700.0 - 10.0 * t, 200.0 + 6.0 * t, 100.0 + 4.0 * t])  # exact sum=1000
    obs_map = {"active_s": np.array([100.0, 90.0, 82.0, 74.0, 68.0]), "inactive_zero": np.zeros(5)}
    mod_map = {"active_s": np.array([99.0, 91.0, 81.0, 75.0, 67.0]), "inactive_zero": np.zeros(5)}
    good_base = 50.0 + 0.3 * np.sin(np.linspace(0.0, 4.0 * np.pi, 10))

    res_ok = calib.pre_lock_sanity_check(
        predictive_draws={"horizon": good_draws},
        state_totals=good_compartments,
        observed=obs_map,
        modeled=mod_map,
        baseline_trajectory=good_base,
    )
    assert res_ok["passed"] is True, res_ok
    assert res_ok["flags"] == []
    assert res_ok["checks"]["active_stratum_skill"]["strata"]["inactive_zero"]["active"] is False
    assert res_ok["checks"]["active_stratum_skill"]["strata"]["active_s"]["r2_ev"] > 0.95
    assert res_ok["checks"]["active_stratum_skill"]["strata"]["active_s"]["change_skill"] > 0.85

    # (i) Predictive tail explosion (supercritical right-tail blowup)
    exploding = np.concatenate([np.full(90, 10.0), np.full(10, 5000.0)])
    r_tail = calib.pre_lock_sanity_check(predictive_draws=exploding)
    assert r_tail["passed"] is False
    assert "predictive_tail_explosion" in r_tail["flags"]
    assert r_tail["checks"]["tail_explosion"]["max_mean_over_median"] > 5.0
    assert r_tail["checks"]["tail_explosion"]["max_p95_over_median"] > 20.0

    # (ii) Solver mass conservation leak (>1% error)
    leaky = np.array([1000.0, 995.0, 985.0, 960.0])
    r_cons = calib.pre_lock_sanity_check(state_totals=leaky)
    assert r_cons["passed"] is False and "conservation_violation" in r_cons["flags"]
    assert r_cons["checks"]["conservation"]["max_rel_conservation_err"] > 0.03

    # (iii) Negative R2 and reversed trend sign vs naive persistence
    obs_dec = np.array([100.0, 88.0, 76.0, 64.0, 52.0])
    mod_inc = np.array([100.0, 108.0, 116.0, 124.0, 132.0])
    r_skill = calib.pre_lock_sanity_check(observed=obs_dec, modeled=mod_inc)
    assert r_skill["passed"] is False
    assert "negative_active_r2" in r_skill["flags"]
    assert "change_skill_below_persistence" in r_skill["flags"]
    assert r_skill["checks"]["active_stratum_skill"]["strata"]["all"]["trend_sign_reversed"] is True

    # (iv) Stationary baseline: drifting fails, periodic limit cycle (period=12) passes
    r_drift = calib.pre_lock_sanity_check(baseline_trajectory=np.array([100.0, 106.0, 113.0, 121.0, 130.0]))
    assert r_drift["passed"] is False and "non_stationary_baseline" in r_drift["flags"]

    t_cyc = np.arange(36, dtype=float)
    pure_cycle = 100.0 + 40.0 * np.sin(2.0 * np.pi * t_cyc / 12.0)
    r_cyc = calib.pre_lock_sanity_check(baseline_trajectory=pure_cycle, period=12)
    assert r_cyc["passed"] is True, r_cyc


def _exact_kalman_loglik(y: np.ndarray, phi: float, q: float, r: float, m0: float, p0: float) -> float:
    m, p, ll = m0, p0, 0.0
    for yt in y:
        m_pred = phi * m
        p_pred = phi * phi * p + q
        s = p_pred + r
        ll += float(stats.norm.logpdf(yt, loc=m_pred, scale=math.sqrt(s)))
        k = p_pred / s
        m = m_pred + k * (yt - m_pred)
        p = (1.0 - k) * p_pred
    return ll


def test_run_smc_likelihood_kalman_accuracy_oscillatory_and_edges() -> None:
    """Verify SMC bootstrap marginal log-likelihood matches exact Kalman truth, tracks oscillations, and handles edge cases."""
    rng = np.random.default_rng(123)
    phi, sigma_proc, sigma_obs = 0.85, 0.6, 0.8
    T = 20
    x_true = np.zeros(T)
    y_obs = np.zeros(T)
    x_cur = 0.0
    for t in range(T):
        x_cur = phi * x_cur + rng.normal(0.0, sigma_proc)
        x_true[t] = x_cur
        y_obs[t] = x_cur + rng.normal(0.0, sigma_obs)

    exact_ll = _exact_kalman_loglik(y_obs, phi, sigma_proc**2, sigma_obs**2, 0.0, 0.25)
    smc = calib.run_smc_likelihood(
        init_particles_fn=lambda n, g: g.normal(0.0, 0.5, size=n),
        transition_fn=lambda p, t, g: phi * p + g.normal(0.0, sigma_proc, size=p.shape),
        obs_loglik_fn=lambda p, y: stats.norm.logpdf(y, loc=p, scale=sigma_obs),
        observations=y_obs,
        n_particles=1024,
        ess_resample_frac=0.5,
        seed=7,
    )
    assert smc["collapsed"] is False
    assert abs(smc["loglik"] - exact_ll) < 1.2, (smc["loglik"], exact_ll)
    assert smc["resample_count"] >= 1
    assert smc["ess_history"].shape == (T,) and smc["min_ess"] > 10.0
    assert np.all(smc["filtered_q05"] <= smc["filtered_q95"] + 1e-12)
    assert float(np.corrcoef(x_true, smc["filtered_mean"])[0, 1]) > 0.75

    # Oscillatory/stochastic process: SMC prefers true oscillatory forcing over flat-mean collapse
    t_osc = np.arange(24, dtype=float)
    y_osc = 100.0 + 45.0 * np.sin(2.0 * np.pi * t_osc / 12.0) + rng.normal(0.0, 5.0, size=24)

    def _smc_for_amp(amp: float) -> float:
        return calib.run_smc_likelihood(
            init_particles_fn=lambda n, g: g.normal(100.0, 5.0, size=n),
            transition_fn=lambda p, t, g: 0.3 * p + 0.7 * (100.0 + amp * math.sin(2.0 * math.pi * t / 12.0)) + g.normal(0.0, 6.0, size=p.shape),
            obs_loglik_fn=lambda p, y: stats.norm.logpdf(y, loc=p, scale=6.0),
            observations=y_osc,
            n_particles=256,
            seed=11,
        )["loglik"]

    assert _smc_for_amp(45.0) > _smc_for_amp(0.0) + 25.0

    # Edge cases: empty observations, dead NaN particles, and total collapse
    empty = calib.run_smc_likelihood(
        init_particles_fn=lambda n: np.zeros((n, 2)),
        transition_fn=lambda p, g: p,
        obs_loglik_fn=lambda p, y, t: np.zeros(p.shape[0]),
        observations=[],
        n_particles=16,
    )
    assert empty["loglik"] == 0.0 and empty["n_steps"] == 0 and empty["filtered_mean"].shape == (0, 2)

    def _tr_with_nan(p: np.ndarray, t: int, g: np.random.Generator) -> np.ndarray:
        nxt = p + g.normal(0.0, 0.2, size=p.shape)
        nxt[:4] = np.nan  # poisoned dead particles must never taint filtered_mean
        return nxt

    nan_safe = calib.run_smc_likelihood(
        init_particles_fn=lambda n, g: g.normal(0.0, 0.5, size=n),
        transition_fn=_tr_with_nan,
        obs_loglik_fn=lambda p, y: stats.norm.logpdf(y, loc=p, scale=1.0),
        observations=[0.1, 0.2, -0.1],
        n_particles=64,
        seed=3,
    )
    assert nan_safe["collapsed"] is False and np.all(np.isfinite(nan_safe["filtered_mean"]))

    coll = calib.run_smc_likelihood(
        init_particles_fn=lambda n, g: np.zeros(n),
        transition_fn=lambda p, g: p,
        obs_loglik_fn=lambda p, y: np.full(p.shape[0], -np.inf),
        observations=[1.0, 2.0],
        n_particles=16,
    )
    assert coll["collapsed"] is True and math.isinf(coll["loglik"]) and coll["loglik"] < 0


def test_prior_ref_var_lazy_dispatch_tail_floor_exports_and_preview_csv() -> None:
    """Verify lazy _prior_ref_var avoids OverflowError/ZeroDivisionError, tail floor avoids rare-event FP, and v3.lib exports/preview_csv work."""
    import tempfile
    import v3.lib as v3_lib
    from v3.lib import acquire, plots

    # 1. Lazy _prior_ref_var: uniform(0, 100) must NOT overflow math.exp(2*100); normal(-1, 1) must NOT ZeroDivisionError
    rng = np.random.default_rng(99)
    res_wide = calib.propagate_stage1_priors(
        {"wide_u": rng.normal(50.0, 2.0, size=200), "neg_n": rng.normal(-0.8, 0.2, size=200)},
        stage1_priors=[calib.PriorSpec("wide_u", "uniform", 0.0, 100.0), calib.PriorSpec("neg_n", "normal", -1.0, 1.0)],
    )
    assert res_wide["parameters"]["wide_u"]["contracted"] is True
    assert res_wide["parameters"]["neg_n"]["contracted"] is True

    # 2. pre_lock_sanity_check tail floor: benign rare-event / signed / near-zero draws pass; supercritical tails fail
    benign = calib.pre_lock_sanity_check(
        predictive_draws={
            "rare_binary": np.array([0.0, 0.0, 0.0, 0.0, 1.0]),
            "rare_zero_med": np.concatenate([np.zeros(90), np.full(10, 160.0)]),
            "signed_inc": np.array([-25.0, -5.0, 1.0, 5.0, 27.0]),
            "near_elim": np.concatenate([np.full(90, 0.2), np.full(10, 6.0)]),
            "small_diff": np.concatenate([np.full(90, 1.0), np.full(10, 22.0)]),
        }
    )
    assert benign["passed"] is True and benign["flags"] == [], benign

    supercrit = calib.pre_lock_sanity_check(
        predictive_draws={
            "mean_blowup": np.concatenate([np.full(90, 353.0), np.full(10, 73833.0)]),
            "p95_blowup": np.concatenate([np.full(94, 350.0), np.full(6, 8000.0)]),
        }
    )
    assert supercrit["passed"] is False and "predictive_tail_explosion" in supercrit["flags"], supercrit
    assert set(supercrit["checks"]["tail_explosion"]["offending_streams"]) == {"mean_blowup", "p95_blowup"}

    # 3. v3.lib top-level re-exports
    for name, mod in (
        ("propagate_stage1_priors", calib),
        ("pre_lock_sanity_check", calib),
        ("run_smc_likelihood", calib),
        ("tempered_smc_amis", calib),
        ("parallel_pool", calib),
        ("shutdown_parallel_pool", calib),
        ("draw_compartment_schematic", plots),
    ):
        assert getattr(v3_lib, name) is getattr(mod, name)
        assert name in v3_lib.__all__

    # 4. EvidenceStore.preview_csv accepts both holdout_cutoff_year= and cutoff_year=
    with tempfile.TemporaryDirectory() as td:
        st = acquire.EvidenceStore(Path(td) / "data_collected")
        st.save_bytes("surv.csv", b"year,cases\n2019,10\n2020,12\n2022,99\n", source="test", url="https://example.org", description="test")
        p1 = st.preview_csv("surv.csv", holdout_cutoff_year=2022)
        p2 = st.preview_csv("surv.csv", cutoff_year=2022)
        assert p1["n_rows_visible"] == 2 and p1["n_rows_withheld_post_cutoff"] == 1
        assert p2 == p1


def _worker_pid_echo(x: int) -> tuple[int, int]:
    import os
    return (os.getpid(), x * x)


def test_probit_prior_transform_exact_jacobian_all_five_dists() -> None:
    """Verify exact probit-prior bijection round-trip & Jacobian identity across all 5 PriorSpec distributions."""
    priors = [
        calib.PriorSpec("p_unif", "uniform", -2.5, 4.5),
        calib.PriorSpec("p_norm", "normal", 1.2, 0.8, lo=-0.2, hi=3.5),
        calib.PriorSpec("p_norm_open", "normal", -0.5, 1.5),
        calib.PriorSpec("p_logn", "lognormal", 2.0, 0.5, lo=0.4, hi=10.0),
        calib.PriorSpec("p_logn_open", "lognormal", 1.5, 0.4),
        calib.PriorSpec("p_beta", "beta", 2.5, 5.0, lo=0.05, hi=0.85),
        calib.PriorSpec("p_gamma", "gamma", 3.0, 0.4, lo=0.5, hi=9.0),
    ]
    xf = calib._ProbitPriorTransform(priors)
    rng = np.random.default_rng(123)
    Z = rng.normal(0.0, 1.5, size=(64, len(priors)))
    X = xf.to_theta(Z)
    Z_rt = xf.to_z(X)
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(Z_rt))
    assert float(np.max(np.abs(Z_rt - Z))) < 1e-6

    # Check exact pushforward Jacobian identity: log pi_0(T(z)) + log |dT/dz| == log N(z; 0, 1)
    eps = 1e-6
    z_grid = np.array([-2.2, -0.7, 0.0, 0.9, 2.3])
    for j, p in enumerate(priors):
        lo, hi = p._bounds()
        Z_plus = np.zeros((len(z_grid), len(priors)))
        Z_minus = np.zeros((len(z_grid), len(priors)))
        Z_mid = np.zeros((len(z_grid), len(priors)))
        Z_plus[:, j] = z_grid + eps
        Z_minus[:, j] = z_grid - eps
        Z_mid[:, j] = z_grid
        x_mid = xf.to_theta(Z_mid)[:, j]
        assert np.all(x_mid >= lo) and np.all(x_mid <= hi)
        dT_dz = (xf.to_theta(Z_plus)[:, j] - xf.to_theta(Z_minus)[:, j]) / (2.0 * eps)
        lhs = p.logpdf(x_mid) + np.log(np.abs(dT_dz))
        rhs = stats.norm.logpdf(z_grid)
        max_err = float(np.max(np.abs(lhs - rhs)))
        assert max_err < 1e-5, f"Jacobian mismatch for {p.name}: max_err={max_err}"

    # Verify exact vectorized multivariate Student-t logpdf against scipy.stats.multivariate_t
    mu_t = np.array([0.3, -0.7, 1.1, 0.2])
    A_t = rng.normal(0.0, 0.4, size=(4, 4))
    S_t = A_t @ A_t.T + 0.3 * np.eye(4)
    Z_t = calib._mvt_sample(rng, mu_t, S_t, df=6.0, size=32)
    lp_ours = calib._mvt_logpdf(Z_t, mu_t, S_t, df=6.0)
    lp_ref = stats.multivariate_t.logpdf(Z_t, loc=mu_t, shape=S_t, df=6.0)
    assert float(np.max(np.abs(lp_ours - lp_ref))) < 1e-11


def test_tempered_smc_amis_sharp_correlated_banana_and_edges() -> None:
    """Verify tempered_smc_amis recovers sharp correlated 10D posteriors and curved 8D ridges with exact schema parity."""
    # 1. Exact analytical 10D narrow correlated Gaussian posterior (conjugate Normal prior + Normal likelihood)
    d = 10
    mu_true = np.linspace(-1.2, 1.4, d)
    sigma = 0.06
    rho = 0.80
    cov_lik = (sigma ** 2) * ((1.0 - rho) * np.eye(d) + rho * np.ones((d, d)))
    prec_lik = np.linalg.inv(cov_lik)
    # Prior: N(0, 2^2 I_d) -> exact posterior precision = prec_lik + 0.25 I_d
    prec_post = prec_lik + 0.25 * np.eye(d)
    cov_post_exact = np.linalg.inv(prec_post)
    mu_post_exact = cov_post_exact @ (prec_lik @ mu_true)
    sd_post_exact = np.sqrt(np.diag(cov_post_exact))

    priors = [calib.PriorSpec(f"p{j}", "normal", 0.0, 2.0) for j in range(d)]

    def ll_gauss(params: dict[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([params[f"p{j}"] for j in range(d)])
        diff = X - mu_true[None, :]
        return -0.5 * np.sum((diff @ prec_lik) * diff, axis=1)

    res = calib.tempered_smc_amis(
        ll_gauss, priors,
        n_particles=96, n_mh_steps=3, smc_max_evals=6000,
        n_init=1500, n_steps=4, n_batch=800, n_post=500, ess_target=500.0, seed=11,
    )
    assert res["degenerate"] is False
    assert res["smc_telemetry"]["reached_beta1"] is True
    assert res["ess"] >= 450.0, res["ess"]
    assert res["rhat_max"] <= 1.05, res["rhat_max"]
    assert math.isnan(res["pareto_k"]) or res["pareto_k"] <= 0.7, res["pareto_k"]
    assert res["n_lik_evals"] <= res["n_total_evals"]
    assert len(res["posterior_draws"]["p0"]) == 500
    # Check exact posterior mean & sd recovery (zero approximation bias!)
    est_mu = np.array([float(np.mean(res["posterior_draws"][f"p{j}"])) for j in range(d)])
    est_sd = np.array([float(np.std(res["posterior_draws"][f"p{j}"])) for j in range(d)])
    assert float(np.max(np.abs(est_mu - mu_post_exact) / sd_post_exact)) < 0.35, (est_mu, mu_post_exact)
    assert float(np.max(np.abs(est_sd - sd_post_exact) / sd_post_exact)) < 0.25, (est_sd, sd_post_exact)
    # Identifiability report compatibility
    ident = calib.identifiability_report(priors, res["prior_draws"], res["all_draws"], res["weights"], n_train_obs=100)
    assert ident["n_free_params"] == d and ident["n_data_constrained"] == d and ident["prior_dominated_params"] == []

    # 2. Curved 8D banana target where untempered amis_imis collapses while tempered_smc_amis converges
    priors_b = [calib.PriorSpec(f"b{j}", "uniform", -4.0, 4.0) for j in range(8)]

    def ll_banana(params: dict[str, np.ndarray]) -> np.ndarray:
        x0 = params["b0"]
        x1 = params["b1"]
        rest = np.column_stack([params[f"b{j}"] for j in range(2, 8)])
        return (
            -0.5 * ((x0 - 1.5) / 0.5) ** 2
            - 0.5 * ((x1 - 0.4 * (x0 ** 2 - 2.25)) / 0.12) ** 2
            - 0.5 * np.sum(((rest - 0.5) / 0.15) ** 2, axis=1)
        )

    res_raw = calib.amis_imis(ll_banana, priors_b, n_init=1500, n_steps=3, n_batch=500, ess_target=500.0, seed=19)
    res_smc = calib.tempered_smc_amis(
        ll_banana, priors_b,
        n_particles=96, n_mh_steps=3, smc_max_evals=5000,
        n_init=1500, n_steps=4, n_batch=800, ess_target=400.0, seed=19,
    )
    assert res_smc["ess"] >= 250.0 and res_smc["ess"] > max(res_raw["ess"] * 5.0, 50.0), (res_raw["ess"], res_smc["ess"])
    assert res_smc["rhat_max"] <= 1.08, res_smc["rhat_max"]

    # 3. Graceful degenerate & max_wall_s=0.0 handling
    priors_s = [calib.PriorSpec("theta", "normal", 0.0, 1.0)]
    res_deg = calib.tempered_smc_amis(lambda p: np.full(len(p["theta"]), -np.inf), priors_s, n_particles=24, n_init=64, n_steps=1, seed=3)
    assert res_deg["degenerate"] is True and res_deg["ess"] == 0.0 and res_deg["n_post"] == 0
    res_wall = calib.tempered_smc_amis(
        lambda p: -0.5 * (p["theta"] - 0.5) ** 2, priors_s,
        n_particles=24, smc_max_evals=2000, n_init=200, n_steps=10, n_batch=100, ess_target=999999.0, max_wall_s=0.0, seed=3,
    )
    assert res_wall["stopped_reason"] == "max_wall_s" and res_wall["degenerate"] is False and len(res_wall["posterior_draws"]["theta"]) == 500


def test_parallel_pool_reuse_and_lifecycle() -> None:
    """Verify scope-managed persistent worker pool reuses PIDs, cleans up on exit, and supports non-picklable fallback."""
    items = list(range(12))
    with calib.parallel_pool(max_workers=2):
        r1 = calib.run_parallel(_worker_pid_echo, items, max_workers=2)
        r2 = calib.run_parallel(_worker_pid_echo, items, max_workers=2)
    assert [v for _, v in r1] == [x * x for x in items]
    assert [v for _, v in r2] == [x * x for x in items]
    pids1 = {pid for pid, _ in r1}
    pids2 = {pid for pid, _ in r2}
    # Inside one parallel_pool scope, the exact same <=2 worker processes handle both batches (zero fresh fork/spawn)
    assert (pids1 & pids2) and len(pids1 | pids2) <= 2, (pids1, pids2)
    # Scope pool map cleaned up after context exit
    assert calib._pool_scope_stack() == []

    # Process-wide opt-in reuse_pool + explicit shutdown
    r3 = calib.run_parallel(_worker_pid_echo, items, max_workers=2, reuse_pool=True)
    r4 = calib.run_parallel(_worker_pid_echo, items, max_workers=2, reuse_pool=True)
    pids3, pids4 = {pid for pid, _ in r3}, {pid for pid, _ in r4}
    assert (pids3 & pids4) and len(pids3 | pids4) <= 2, (pids3, pids4)
    calib.shutdown_parallel_pool()
    assert len(calib._REUSE_POOLS) == 0

    # Non-picklable closure safely falls back to sequential execution without raising
    out_local = calib.run_parallel(lambda v: v + 3, [1, 2, 3, 4], max_workers=2)
    assert out_local == [4, 5, 6, 7]


_SPAWN_GLOBAL_STATE: dict[str, int] = {}


def _worker_reads_fork_only_global(x: int) -> int:
    return x + _SPAWN_GLOBAL_STATE["parent_only"]


def _worker_stateless_item(item: tuple[int, int]) -> int:
    return item[0] + item[1]


def test_run_parallel_spawn_env_override_and_cleanroom_env() -> None:
    """Verify V3_PARALLEL_START_METHOD=spawn enforces spawn on Linux and repro cleanroom sets it."""
    import os
    import tempfile
    from unittest import mock
    from v3._verifier import repro as _repro

    # 1. Cleanroom repro env always forces V3_PARALLEL_START_METHOD=spawn so Linux catches fork-only globals
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        env = _repro._build_cleanroom_env(root / "app", root / "tmp", root / "tmp" / "model", root / "tmp" / "data", root / "tmp" / "out")
        assert env.get("V3_PARALLEL_START_METHOD") == "spawn", env

    # 2. V3_PARALLEL_START_METHOD=spawn overrides Linux fork default in run_parallel()
    seen_methods: list[str] = []
    real_get_context = calib.multiprocessing.get_context

    def _spy_get_context(method: str | None = None):
        if method is not None:
            seen_methods.append(method)
        return real_get_context(method)

    prev = os.environ.get("V3_PARALLEL_START_METHOD")
    try:
        os.environ["V3_PARALLEL_START_METHOD"] = "spawn"
        with mock.patch.object(calib.sys, "platform", "linux"), mock.patch.object(calib.multiprocessing, "get_context", side_effect=_spy_get_context):
            res = calib.run_parallel(_worker_stateless_item, [(i, 10) for i in range(6)], max_workers=2)
        assert res == [10, 11, 12, 13, 14, 15], res
        if __name__ != "__main__":
            assert seen_methods and all(m == "spawn" for m in seen_methods), seen_methods
            # Parent-mutated module global is NOT inherited by spawned workers -> raises KeyError!
            _SPAWN_GLOBAL_STATE["parent_only"] = 42
            try:
                raised_key_err = False
                try:
                    calib.run_parallel(_worker_reads_fork_only_global, [1, 2, 3, 4], max_workers=2)
                except KeyError:
                    raised_key_err = True
                assert raised_key_err, "Expected KeyError from fork-only module global under V3_PARALLEL_START_METHOD=spawn"
            finally:
                _SPAWN_GLOBAL_STATE.clear()
    finally:
        if prev is None:
            os.environ.pop("V3_PARALLEL_START_METHOD", None)
        else:
            os.environ["V3_PARALLEL_START_METHOD"] = prev


def test_scoring_rule_loglik_and_stochastic_outbreak_recovery() -> None:
    """Verify exact O(M log M) Fair CRPS, Energy Score, Shrinkage BSL, and CRN tempered_smc_amis parameter recovery on a stochastic crash-and-fadeout simulator."""
    rng = np.random.default_rng(1234)
    sims = rng.gamma(shape=3.0, scale=4.0, size=(16, 5))
    obs = np.array([10.0, 25.0, 1.0, 0.0, 15.0])

    # 1. Exact O(M log M) Fair CRPS matches explicit O(M^2) pairwise definition to < 1e-12
    res_crps = calib.scoring_rule_loglik(sims, obs, method="crps", transform="sqrt")
    assert res_crps["valid"] is True and res_crps["raw_score"] >= 0.0
    sx, oy = np.sqrt(sims), np.sqrt(obs)
    manual_crps = 0.0
    for k in range(obs.size):
        t1 = float(np.mean(np.abs(sx[:, k] - oy[k])))
        pair = np.abs(sx[:, k:k + 1] - sx[:, k:k + 1].T)
        t2 = float(np.sum(pair) / (2.0 * sims.shape[0] * (sims.shape[0] - 1)))
        manual_crps += max(0.0, t1 - t2)
    assert abs(res_crps["raw_score"] - manual_crps) < 1e-12, (res_crps["raw_score"], manual_crps)
    assert abs(res_crps["loglik"] + manual_crps) < 1e-12

    # 2. Composite scaling (n_effective_units) & Energy Score & Shrinkage BSL & arcsine_sqrt transform
    res_scaled = calib.scoring_rule_loglik(sims, obs, method="crps", transform="sqrt", n_effective_units=2.5)
    assert abs(res_scaled["scale_weight"] - 0.5) < 1e-12
    assert abs(res_scaled["loglik"] - 0.5 * res_crps["loglik"]) < 1e-12

    res_es = calib.scoring_rule_loglik(sims, obs, method="energy", transform="log1p", obs_sd=0.5)
    assert res_es["valid"] is True and res_es["loglik"] <= 0.0

    res_bsl = calib.scoring_rule_loglik(sims, obs, method="bsl", transform="sqrt", shrinkage=0.2)
    assert res_bsl["valid"] is True and math.isfinite(res_bsl["loglik"])

    p_sims = np.clip(rng.beta(2.0, 8.0, size=(12, 4)), 0.0, 1.0)
    res_prop = calib.scoring_rule_loglik(p_sims, np.array([0.1, 0.25, 0.0, 0.4]), method="crps", transform="arcsine_sqrt")
    assert res_prop["valid"] is True and math.isfinite(res_prop["loglik"])

    # Non-finite replicate degrades gracefully to -inf (never crashes sampler)
    bad_sims = sims.copy()
    bad_sims[0, 0] = np.nan
    assert calib.scoring_rule_loglik(bad_sims, obs)["loglik"] == -float("inf")

    # 3. End-to-end synthetic stochastic outbreak + 35x crash + fade-out recovery with CRN tempered_smc_amis
    # Model: 8-period discrete-time stochastic susceptible-depletion outbreak with documented driver drop at t=5..7
    drivers = np.array([1.0, 1.0, 1.1, 1.35, 1.25, 0.25, 0.35, 0.45])
    true_beta, true_disp = 1.65, 0.35

    def _sim_replicates(beta: float, disp: float, n_rep: int, seed: int) -> np.ndarray:
        r_loc = np.random.default_rng(seed)
        s = np.full(n_rep, 1.0)
        x = np.full(n_rep, 40.0)
        out = np.zeros((n_rep, drivers.size))
        for t in range(drivers.size):
            # Multiplicative process shock + finite susceptible depletion + fade-out floor
            shock = np.exp(r_loc.normal(-0.5 * disp * disp, disp, size=n_rep))
            lam = np.maximum(0.2, x * beta * drivers[t] * s * shock)
            y_t = r_loc.poisson(np.minimum(lam, 5000.0)).astype(float)
            out[:, t] = y_t
            s = np.clip(s * np.exp(-0.0012 * y_t) + 0.14 * (1.0 - s), 0.15, 1.0)
            x = np.maximum(1.5, 0.45 * x + 0.55 * y_t)
        return out

    obs_synth = np.median(_sim_replicates(true_beta, true_disp, 200, seed=9001), axis=0)
    assert float(np.max(obs_synth)) / max(float(np.min(obs_synth)), 1.0) >= 3.0

    priors = [
        calib.PriorSpec("beta", "uniform", 0.6, 3.0),
        calib.PriorSpec("disp", "uniform", 0.05, 0.90),
    ]

    def _crn_loglik(params: dict[str, np.ndarray]) -> np.ndarray:
        b_arr, d_arr = params["beta"], params["disp"]
        lls = np.empty(b_arr.size, dtype=float)
        for i in range(b_arr.size):
            reps = _sim_replicates(float(b_arr[i]), float(d_arr[i]), 16, seed=4242)
            lls[i] = calib.scoring_rule_loglik(
                reps, obs_synth, method="crps", transform="sqrt", obs_sd=0.5, temperature=1.5
            )["loglik"]
        return lls

    fit = calib.tempered_smc_amis(
        _crn_loglik, priors,
        n_particles=64, n_mh_steps=2, smc_max_evals=1500,
        n_init=300, n_steps=2, n_batch=200, ess_target=250.0, seed=77,
    )
    assert fit["ess"] >= 200.0 and fit["rhat_max"] <= 1.08, (fit["ess"], fit["rhat_max"])
    beta_hat = float(np.median(fit["posterior_draws"]["beta"]))
    assert abs(beta_hat - true_beta) < 0.35, (beta_hat, true_beta)


def test_run_smc_likelihood_guided_crash_tempering_and_origin_particles() -> None:
    """Verify guided proposal_fn, adaptive crash-step bridge tempering, and return_final_particles for prefix-only forecasting."""
    # 1. Guided proposal matches exact linear-Gaussian Kalman marginal log-likelihood with higher min_ess than bootstrap
    phi, q_sd, r_sd = 0.85, 0.8, 0.4
    obs = np.array([0.4, 1.2, 2.5, -1.8, -0.5, 0.9])

    # Exact Kalman filter log-likelihood
    m, P = 0.0, 1.0
    exact_ll = 0.0
    for y in obs:
        m_p = phi * m
        P_p = phi * phi * P + q_sd * q_sd
        S = P_p + r_sd * r_sd
        exact_ll += -0.5 * (math.log(2.0 * math.pi * S) + ((y - m_p) ** 2) / S)
        K = P_p / S
        m, P = m_p + K * (y - m_p), (1.0 - K) * P_p

    def init_fn(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(n, 1))

    def trans_fn(p: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        return phi * p + rng.normal(0.0, q_sd, size=p.shape)

    def obs_ll_fn(p: np.ndarray, y: float, t: int) -> np.ndarray:
        return -0.5 * (math.log(2.0 * math.pi * r_sd * r_sd) + ((y - p[:, 0]) / r_sd) ** 2)

    # Optimal locally-guided Gaussian proposal q(x_t | x_{t-1}, y_t)
    post_var = 1.0 / (1.0 / (q_sd * q_sd) + 1.0 / (r_sd * r_sd))
    post_sd = math.sqrt(post_var)

    def guided_prop(p: np.ndarray, y: float, t: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        mu_prior = phi * p[:, 0]
        mu_q = post_var * (mu_prior / (q_sd * q_sd) + y / (r_sd * r_sd))
        x_new = mu_q + rng.normal(0.0, post_sd, size=p.shape[0])
        log_p = -0.5 * (math.log(2.0 * math.pi * q_sd * q_sd) + ((x_new - mu_prior) / q_sd) ** 2)
        log_q = -0.5 * (math.log(2.0 * math.pi * post_var) + ((x_new - mu_q) / post_sd) ** 2)
        return x_new[:, None], log_p - log_q

    res_boot = calib.run_smc_likelihood(init_fn, trans_fn, obs_ll_fn, obs, n_particles=512, seed=11)
    res_guided = calib.run_smc_likelihood(
        init_fn, trans_fn, obs_ll_fn, obs, n_particles=512, seed=11,
        proposal_fn=guided_prop, return_final_particles=True,
    )
    assert abs(res_guided["loglik"] - exact_ll) < 0.15, (res_guided["loglik"], exact_ll)
    assert res_guided["min_ess"] > res_boot["min_ess"], (res_guided["min_ess"], res_boot["min_ess"])
    assert res_guided["final_particles"].shape == (512, 1)
    assert abs(float(np.sum(res_guided["final_weights"])) - 1.0) < 1e-9
    w_mean = float(np.sum(res_guided["final_weights"] * res_guided["final_particles"][:, 0]))
    assert abs(w_mean - m) < 0.25, (w_mean, m)

    # 2. Adaptive crash-step bridge tempering prevents collapse on an abrupt shock observation
    obs_crash = np.array([0.2, 0.3, 6.5, 6.2])

    def rejuv_fn(p: np.ndarray, y: float, t: int, gamma: float, rng: np.random.Generator) -> np.ndarray:
        # Simple Metropolis-Hastings random-walk rejuvenation targeting exp(gamma * obs_ll)
        prop = p + rng.normal(0.0, 0.35, size=p.shape)
        acc_log = gamma * (obs_ll_fn(prop, y, t) - obs_ll_fn(p, y, t))
        keep = np.log(rng.random(p.shape[0])) < acc_log
        out = p.copy()
        out[keep] = prop[keep]
        return out

    res_temp = calib.run_smc_likelihood(
        init_fn, trans_fn, obs_ll_fn, obs_crash, n_particles=128, seed=19,
        rejuvenate_fn=rejuv_fn, adaptive_temper_ess_frac=0.25,
    )
    assert not res_temp["collapsed"] and res_temp["temper_substeps"] >= 1, res_temp
    assert math.isfinite(res_temp["loglik"]) and res_temp["min_ess"] >= 15.0, res_temp


def test_zero_domain_literals_in_v4_clean_owned_modules() -> None:
    """Guardrail: zero disease, pathogen, country, or task-specific literals in Worker 5 v3 modules."""
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    for rel in ("v3/lib/calib.py", "v3/lib/ensemble.py", "v3/consortium.py", "v3/lib/acquire.py", "v3/snapshots.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden literal {m.group(0)!r} found in {rel}"


if __name__ == "__main__":
    test_propagate_stage1_priors_summaries_draws_and_boundary_guard()
    test_pre_lock_sanity_check_all_four_gates()
    test_run_smc_likelihood_kalman_accuracy_oscillatory_and_edges()
    test_probit_prior_transform_exact_jacobian_all_five_dists()
    test_tempered_smc_amis_sharp_correlated_banana_and_edges()
    test_parallel_pool_reuse_and_lifecycle()
    test_run_parallel_spawn_env_override_and_cleanroom_env()
    test_scoring_rule_loglik_and_stochastic_outbreak_recovery()
    test_run_smc_likelihood_guided_crash_tempering_and_origin_particles()
    test_zero_domain_literals_in_v4_clean_owned_modules()
    print("test_v4_clean_calib: 10/10 PASS")
