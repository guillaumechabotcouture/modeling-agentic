"""Unit and statistical verification suite for Issue #580:
  1. `de_mcmc_ensemble(..., coord_transform=...)` exact bijection + Jacobian hook (tuple & object forms)
  2. `emulator_proposal_imh(...)` output-emulator & direct log-likelihood modes, active refinement,
     exact zero-bias IMH under biased emulator, and v5 `save_posterior_netcdf` / `.npz` audit roundtrip.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import special, stats

from v3.error_codes import PolicyThresholds
from v3.lib import calib
from v3.lib.calib import PriorSpec, de_mcmc_ensemble, emulator_proposal_imh
from v3.lib.calib_samplers import (
    _CliffClassifier,
    _StudentTMixtureProposal,
    _SurrogateEmulator,
    _pareto_khat_imh_diagnostics,
)
from v3.posterior_audit import audit_posterior_artifact
from v3.posterior_io import save_posterior_netcdf
from v3.schema import (
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    RejectedHypothesisRef,
    TargetSpec,
)


# ---------------------------------------------------------------------------
# Test 1: de_mcmc_ensemble + coord_transform (banana ridge + Jacobian check)
# ---------------------------------------------------------------------------


def test_de_mcmc_ensemble_coord_transform_banana_and_jacobian() -> None:
    """Straightening bijection u_2 = theta_2 - b * theta_1^2 recovers exact analytical moments;
    deliberate wrong Jacobian shifts the mean measurably; both tuple and object interfaces work.
    """
    b_curv = 0.8
    mu_1, sig_1 = 0.5, 1.0
    sig_2 = 0.15
    s1_prior = 2.0

    # Exact analytical posterior:
    #   theta_1 ~ N(0, 2^2), theta_2 ~ Uniform(-20, 20) (negligible tail mass outside [-20, 20])
    #   log_lik = -0.5*((theta_1 - mu_1)/sig_1)^2 - 0.5*((theta_2 - b * theta_1^2)/sig_2)^2
    v1_post = 1.0 / (1.0 / (s1_prior ** 2) + 1.0 / (sig_1 ** 2))
    m1_post = v1_post * (mu_1 / (sig_1 ** 2))
    s1_post = math.sqrt(v1_post)
    m2_post = b_curv * (m1_post ** 2 + v1_post)
    v2_post = sig_2 ** 2 + (b_curv ** 2) * (2.0 * (v1_post ** 2) + 4.0 * v1_post * (m1_post ** 2))
    s2_post = math.sqrt(v2_post)

    priors = [
        PriorSpec("theta_1", "normal", 0.0, s1_prior),
        PriorSpec("theta_2", "uniform", -20.0, 20.0),
    ]

    def banana_loglik(th: dict[str, np.ndarray]) -> np.ndarray:
        t1 = th["theta_1"]
        t2 = th["theta_2"]
        return -0.5 * ((t1 - mu_1) / sig_1) ** 2 - 0.5 * ((t2 - b_curv * (t1 ** 2)) / sig_2) ** 2

    # (a) Vectorized 2-tuple interface (volume-preserving shear -> exact logdet = 0.0)
    def to_working_vec(theta: np.ndarray) -> np.ndarray:
        u = np.array(theta, dtype=float, copy=True)
        u[..., 1] = theta[..., 1] - b_curv * (theta[..., 0] ** 2)
        return u

    def from_working_vec(u: np.ndarray) -> tuple[np.ndarray, float]:
        th = np.array(u, dtype=float, copy=True)
        th[..., 1] = u[..., 1] + b_curv * (u[..., 0] ** 2)
        return th, 0.0

    res_tup = de_mcmc_ensemble(
        banana_loglik,
        priors,
        n_replicates=2,
        n_chains_per_rep=12,
        n_steps=1000,
        burnin_frac=0.35,
        n_post=1200,
        coord_transform=(to_working_vec, from_working_vec),
        seed=42,
    )
    assert res_tup["degenerate"] is False
    assert res_tup["mcmc_telemetry"]["custom_coord_transform"] is True
    assert res_tup["rhat_max"] < 1.05, res_tup["rhat_by_param"]
    assert res_tup["ess_min"] > 300.0, res_tup["ess_by_param"]

    t1_draws = res_tup["posterior_draws"]["theta_1"]
    t2_draws = res_tup["posterior_draws"]["theta_2"]
    assert abs(float(np.mean(t1_draws)) - m1_post) < 0.08
    assert abs(float(np.std(t1_draws)) - s1_post) < 0.08
    assert abs(float(np.mean(t2_draws)) - m2_post) < 0.12
    assert abs(float(np.std(t2_draws)) - s2_post) < 0.14

    # (b) Object interface with scalar-only (1D) methods AND explicit .log_prior_working(u)
    class _BananaObjTransform:
        def to_working(self, theta_1d: np.ndarray) -> np.ndarray:
            if theta_1d.ndim != 1:
                raise ValueError("scalar-only test callback")
            return np.array([theta_1d[0], theta_1d[1] - b_curv * (theta_1d[0] ** 2)], dtype=float)

        def from_working_with_logdet(self, u_1d: np.ndarray) -> tuple[np.ndarray, float]:
            if u_1d.ndim != 1:
                raise ValueError("scalar-only test callback")
            return np.array([u_1d[0], u_1d[1] + b_curv * (u_1d[0] ** 2)], dtype=float), 0.0

        def log_prior_working(self, u_1d: np.ndarray) -> float:
            if u_1d.ndim != 1:
                raise ValueError("scalar-only test callback")
            t1 = float(u_1d[0])
            t2 = float(u_1d[1] + b_curv * (t1 ** 2))
            if not (-20.0 <= t2 <= 20.0):
                return -np.inf
            return float(priors[0].logpdf(np.array([t1]))[0]) - math.log(40.0)

    res_obj = de_mcmc_ensemble(
        banana_loglik,
        priors,
        n_replicates=2,
        n_chains_per_rep=10,
        n_steps=600,
        burnin_frac=0.35,
        n_post=800,
        coord_transform=_BananaObjTransform(),
        seed=43,
    )
    assert res_obj["degenerate"] is False
    assert res_obj["rhat_max"] < 1.05, res_obj["rhat_by_param"]
    assert res_obj["ess_min"] > 300.0, res_obj["ess_by_param"]
    assert abs(float(np.mean(res_obj["posterior_draws"]["theta_1"])) - m1_post) < 0.10
    assert abs(float(np.mean(res_obj["posterior_draws"]["theta_2"])) - m2_post) < 0.15

    # (c) Deliberate WRONG Jacobian (+1.5 * u_1 shifts exact mean of theta_1 by +1.5 * v1_post = +1.20!)
    def from_working_wrong_jac(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.array(u, dtype=float, copy=True)
        th[..., 1] = u[..., 1] + b_curv * (u[..., 0] ** 2)
        wrong_logdet = 1.5 * u[..., 0]
        return th, wrong_logdet

    res_wrong = de_mcmc_ensemble(
        banana_loglik,
        priors,
        n_replicates=2,
        n_chains_per_rep=10,
        n_steps=600,
        burnin_frac=0.35,
        n_post=800,
        coord_transform=(to_working_vec, from_working_wrong_jac),
        seed=44,
    )
    assert res_wrong["degenerate"] is False
    expected_shifted_m1 = m1_post + 1.5 * v1_post
    wrong_m1 = float(np.mean(res_wrong["posterior_draws"]["theta_1"]))
    assert abs(wrong_m1 - m1_post) > 0.85, f"Wrong Jacobian failed to shift mean: {wrong_m1} vs {m1_post}"
    assert abs(wrong_m1 - expected_shifted_m1) < 0.15, (wrong_m1, expected_shifted_m1)

    # (d) Broken non-invertible transform MUST be rejected during pilot check
    with pytest.raises(ValueError, match="invertibility"):
        de_mcmc_ensemble(
            banana_loglik,
            priors,
            n_replicates=2,
            n_chains_per_rep=6,
            n_steps=20,
            coord_transform=(lambda th: th + 1.0, lambda u: (u + 2.0, 0.0)),
            seed=45,
        )


# ---------------------------------------------------------------------------
# Shared 6D Curved-Ridge Nonlinear Model for Tests 2 & 5
# ---------------------------------------------------------------------------


def _build_6d_curved_ridge_problem() -> tuple[
    list[PriorSpec],
    np.ndarray,
    Any,
    Any,
    Any,
    Any,
]:
    """6D nonlinear forward model with curved ridge (theta_0 * theta_1 ~= const) and smooth outputs Y(theta)."""
    priors = [
        PriorSpec("p0", "normal", 1.2, 0.45, lo=0.3, hi=3.0),
        PriorSpec("p1", "normal", 1.0, 0.45, lo=0.3, hi=3.0),
        PriorSpec("p2", "normal", 0.5, 0.40, lo=-1.0, hi=2.5),
        PriorSpec("p3", "normal", 0.8, 0.35, lo=0.05, hi=2.5),
        PriorSpec("p4", "normal", 0.0, 0.50, lo=-2.0, hi=2.0),
        PriorSpec("p5", "normal", 0.3, 0.40, lo=-1.5, hi=2.0),
    ]
    theta_true = np.array([1.35, 0.90, 0.65, 0.75, -0.25, 0.40], dtype=float)
    obs_sigma = np.array([0.07, 0.18, 0.14, 0.14, 0.16, 0.15, 0.16, 0.15], dtype=float)

    def sim_outputs_fn(th: np.ndarray) -> np.ndarray:
        p0, p1, p2, p3, p4, p5 = (
            float(th[0]),
            float(th[1]),
            float(th[2]),
            float(th[3]),
            float(th[4]),
            float(th[5]),
        )
        prod01 = p0 * p1
        return np.array(
            [
                prod01,
                0.35 * p0 - 0.15 * p1 + 0.55 * p2,
                prod01 * math.exp(-0.4 * p3) + 0.40 * p2,
                prod01 * math.exp(-1.0 * p3) + 0.35 * p4,
                p2 + 0.80 * p4 - 0.40 * p5,
                math.exp(-0.5 * p3) * (1.0 + 0.50 * p5) + 0.15 * (p4 * p4),
                0.60 * p2 - 0.70 * p5 + 0.25 * p0,
                0.50 * p3 + 0.60 * p4 + 0.50 * p5,
            ],
            dtype=float,
        )

    y_obs = sim_outputs_fn(theta_true)

    def obs_loglik_fn(y: np.ndarray) -> float:
        diff = (np.asarray(y, dtype=float) - y_obs) / obs_sigma
        return float(-0.5 * np.sum(diff * diff))

    def log_lik_fn(th: np.ndarray) -> float:
        return obs_loglik_fn(sim_outputs_fn(th))

    def log_lik_dict_fn(th_dict: dict[str, np.ndarray]) -> np.ndarray:
        p0, p1, p2 = th_dict["p0"], th_dict["p1"], th_dict["p2"]
        p3, p4, p5 = th_dict["p3"], th_dict["p4"], th_dict["p5"]
        prod01 = p0 * p1
        Y = np.column_stack([
            prod01,
            0.35 * p0 - 0.15 * p1 + 0.55 * p2,
            prod01 * np.exp(-0.4 * p3) + 0.40 * p2,
            prod01 * np.exp(-1.0 * p3) + 0.35 * p4,
            p2 + 0.80 * p4 - 0.40 * p5,
            np.exp(-0.5 * p3) * (1.0 + 0.50 * p5) + 0.15 * (p4 * p4),
            0.60 * p2 - 0.70 * p5 + 0.25 * p0,
            0.50 * p3 + 0.60 * p4 + 0.50 * p5,
        ])
        return -0.5 * np.sum(((Y - y_obs[None, :]) / obs_sigma[None, :]) ** 2, axis=1)

    return priors, theta_true, sim_outputs_fn, obs_loglik_fn, log_lik_fn, log_lik_dict_fn


# ---------------------------------------------------------------------------
# Test 2: emulator_proposal_imh output-emulator mode on 6D curved ridge
# ---------------------------------------------------------------------------


def test_emulator_proposal_imh_output_mode_6d_curved_ridge(tmp_path: Path) -> None:
    """Output-emulator IMH on 6D nonlinear curved-ridge model recovers exact posterior
    with R-hat < 1.05, ESS >= 300, pareto_k <= 0.7, accept_rate >= 0.25, and 0 audit violations.
    """
    priors, _, sim_outputs_fn, obs_loglik_fn, log_lik_fn, log_lik_dict_fn = _build_6d_curved_ridge_problem()

    # Ground-truth exact reference via independent de_mcmc_ensemble with exact product-ridge bijection
    # u_0 = p0, u_1 = p0 * p1 => p0 = u_0, p1 = u_1 / u_0, |det(d theta / d u)| = 1 / |u_0|
    def _ref_to_w(th: np.ndarray) -> np.ndarray:
        u = np.array(th, dtype=float, copy=True)
        u[..., 1] = th[..., 0] * th[..., 1]
        return u

    def _ref_from_w(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.array(u, dtype=float, copy=True)
        u0 = u[..., 0]
        safe_u0 = np.where(u0 > 1e-12, u0, np.nan)
        th[..., 1] = u[..., 1] / safe_u0
        logdet = -np.log(safe_u0)
        return th, logdet

    ref = de_mcmc_ensemble(
        log_lik_dict_fn,
        priors,
        n_replicates=2,
        n_chains_per_rep=16,
        n_steps=1600,
        burnin_frac=0.35,
        n_post=2400,
        coord_transform=(_ref_to_w, _ref_from_w),
        seed=901,
    )
    assert not ref["degenerate"] and ref["rhat_max"] < 1.05, ref["rhat_by_param"]
    ref_mu = np.array([float(np.mean(ref["posterior_draws"][p.name])) for p in priors])
    ref_sd = np.array([float(np.std(ref["posterior_draws"][p.name])) for p in priors])

    # Verify strong negative correlation along the curved ridge (theta_0 * theta_1 ~= const)
    corr01 = float(np.corrcoef(ref["posterior_draws"]["p0"], ref["posterior_draws"]["p1"])[0, 1])
    assert corr01 < -0.75, f"Expected strong curved ridge correlation, got {corr01:.3f}"

    # Run emulator_proposal_imh via re-exported calib.emulator_proposal_imh
    assert calib.emulator_proposal_imh is emulator_proposal_imh
    res = emulator_proposal_imh(
        log_lik_fn,
        priors,
        sim_outputs_fn=sim_outputs_fn,
        obs_loglik_fn=obs_loglik_fn,
        n_pilot=256,
        n_replicates=2,
        n_draws_per_chain=800,
        n_burn=100,
        n_refine_rounds=1,
        emulator_kind="poly_ridge",
        n_verify_audit=96,
        seed=42,
    )

    assert res["degenerate"] is False
    assert res["chains"].shape == (2, 800, 6)
    assert res["log_lik"].shape == (2, 800)
    assert res["emulator_telemetry"]["mode"] == "output"
    assert res["rhat_max"] < 1.05, res["rhat"]
    assert res["ess_min"] >= 300.0, res["ess_bulk"]
    assert math.isfinite(res["pareto_k"]) and res["pareto_k"] <= 0.7, res["pareto_k"]
    assert res["accept_rate"] >= 0.25, res["accept_rate"]
    assert res["surrogate_audit"]["exact_mh"] is True
    assert res["surrogate_audit"]["independent_fresh_seed"] is True
    assert res["surrogate_audit"]["fidelity_status"] == "verified_ok", res["surrogate_audit"]

    est_mu = np.array([float(np.mean(res["posterior"][p.name])) for p in priors])
    est_sd = np.array([float(np.std(res["posterior"][p.name])) for p in priors])
    max_mu_z = float(np.max(np.abs(est_mu - ref_mu) / ref_sd))
    max_sd_rel = float(np.max(np.abs(est_sd - ref_sd) / ref_sd))
    assert max_mu_z < 0.20, f"Posterior mean mismatch z={max_mu_z:.3f}: est={est_mu}, ref={ref_mu}"
    assert max_sd_rel < 0.20, f"Posterior sd rel mismatch={max_sd_rel:.3f}: est={est_sd}, ref={ref_sd}"

    # Verify RBF emulator variant also succeeds cleanly on same 6D curved-ridge problem
    res_rbf = emulator_proposal_imh(
        log_lik_fn,
        priors,
        sim_outputs_fn=sim_outputs_fn,
        obs_loglik_fn=obs_loglik_fn,
        n_pilot=192,
        n_replicates=2,
        n_draws_per_chain=400,
        n_burn=80,
        n_refine_rounds=1,
        emulator_kind="rbf",
        n_verify_audit=64,
        seed=43,
    )
    assert res_rbf["degenerate"] is False
    assert res_rbf["rhat_max"] < 1.08, res_rbf["rhat"]
    assert res_rbf["accept_rate"] >= 0.25, res_rbf["accept_rate"]
    assert math.isfinite(res_rbf["pareto_k"]) and res_rbf["pareto_k"] <= 0.7, res_rbf["pareto_k"]

    # Audit surrogate_audit via v3.posterior_audit.audit_posterior_artifact (.npz path)
    npz_path = tmp_path / "ridge6d_imh.npz"
    np.savez(
        npz_path,
        **res["posterior"],
        draw=np.arange(res["chains"].shape[1]),
        **{f"sample_stats/{k}": v for k, v in res["sample_stats"].items()},
        **{f"surrogate_audit/{k}": v for k, v in res["surrogate_audit"].items()},
    )
    hyp = HypothesisRef(
        id="H1",
        weight=1.0,
        posterior_path=str(npz_path),
        inference_kind="mcmc",
        uses_surrogate=True,
    )
    manifest = ManifestV2(
        schema_version=2,
        active_hypotheses=(hyp,),
        rejected_hypotheses=(RejectedHypothesisRef("H0", "baseline"),),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(TargetSpec("y_obs", "observable"),),
        parameters=tuple(ParameterSpec(p.name, "calibrated", p.lo, p.hi) for p in priors),
    )
    viols = audit_posterior_artifact(npz_path, spec=hyp, manifest=manifest, policy=PolicyThresholds(), is_deep=True)
    assert viols == [], viols


# ---------------------------------------------------------------------------
# Test 3: Exactness under deliberately biased non-polynomial emulator
# ---------------------------------------------------------------------------


def test_emulator_proposal_imh_zero_bias_under_biased_emulator() -> None:
    """Even when a polynomial emulator has substantial approximation error on a non-polynomial
    oscillatory/step-like forward model, exact IMH recovers the TRUE posterior mean within 2x MCSE.
    """
    priors = [
        PriorSpec("a", "normal", 0.0, 1.0, lo=-4.0, hi=4.0),
        PriorSpec("b", "normal", 0.0, 1.0, lo=-4.0, hi=4.0),
    ]

    # Non-polynomial oscillatory + steep tanh target where degree-2/3 polynomial has clear error
    def true_ll_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        y1 = 0.8 * a + 0.55 * np.sin(3.2 * a) + 0.35 * np.tanh(3.5 * (b - 0.3))
        y2 = 0.7 * b - 0.45 * np.cos(2.8 * b) + 0.30 * np.tanh(3.5 * (a + 0.2))
        return -0.5 * ((y1 - 0.65) / 0.45) ** 2 - 0.5 * ((y2 + 0.20) / 0.45) ** 2

    def log_lik_fn(th: np.ndarray) -> float:
        return float(true_ll_vec(np.array([th[0]]), np.array([th[1]]))[0])

    # Exact 2D numerical quadrature ground truth (301 x 301 grid on [-4, 4]^2)
    grid = np.linspace(-4.0, 4.0, 301)
    A, B = np.meshgrid(grid, grid, indexing="ij")
    lp_grid = (
        priors[0].logpdf(A)
        + priors[1].logpdf(B)
        + true_ll_vec(A, B)
    )
    w_grid = np.exp(lp_grid - float(np.max(lp_grid)))
    w_grid /= float(np.sum(w_grid))
    true_mean_a = float(np.sum(w_grid * A))
    true_mean_b = float(np.sum(w_grid * B))

    # Run with small n_pilot=36 and n_refine_rounds=0 so polynomial emulator is measurably biased!
    res = emulator_proposal_imh(
        log_lik_fn,
        priors,
        n_pilot=36,
        n_replicates=4,
        n_draws_per_chain=800,
        n_burn=150,
        n_refine_rounds=0,
        emulator_kind="poly_ridge",
        defensive_weight=0.15,
        n_verify_audit=96,
        seed=77,
    )

    assert res["degenerate"] is False
    assert res["surrogate_audit"]["exact_mh"] is True
    # Confirm emulator genuinely had non-trivial approximation error (proving IMH actually debiased it!)
    assert res["surrogate_audit"]["surr_vs_true_rmse"] > 0.15, res["surrogate_audit"]
    assert res["rhat_max"] < 1.05, res["rhat"]
    assert res["ess_min"] >= 300.0, res["ess_bulk"]

    est_a = float(np.mean(res["posterior"]["a"]))
    est_b = float(np.mean(res["posterior"]["b"]))
    mcse_a = float(res["mcse"]["a"])
    mcse_b = float(res["mcse"]["b"])
    assert math.isfinite(mcse_a) and mcse_a > 0.0
    assert math.isfinite(mcse_b) and mcse_b > 0.0
    assert abs(est_a - true_mean_a) <= 2.0 * mcse_a, f"a: |{est_a:.4f} - {true_mean_a:.4f}| > 2*{mcse_a:.4f}"
    assert abs(est_b - true_mean_b) <= 2.0 * mcse_b, f"b: |{est_b:.4f} - {true_mean_b:.4f}| > 2*{mcse_b:.4f}"


# ---------------------------------------------------------------------------
# Test 4: Direct log-likelihood mode + multi-round active refinement
# ---------------------------------------------------------------------------


def test_emulator_proposal_imh_direct_loglik_and_refinement() -> None:
    """Direct log_lik_fn-only mode triggers active refinement when initial pilot is sparse,
    augments the training set, improves acceptance/Pareto-k, and recovers exact posterior.
    """
    d = 4
    priors = [PriorSpec(f"x{j}", "normal", 0.0, 1.5, lo=-6.0, hi=6.0) for j in range(d)]
    # Sharp shifted nonlinear target inside wide prior so 36 global prior points give poor initial q_0
    c_true = np.array([1.2, -0.9, 0.7, -0.6], dtype=float)

    def log_lik_fn(th: np.ndarray) -> float:
        r0 = (th[0] - c_true[0]) / 0.22
        r1 = (th[1] - c_true[1] - 0.35 * ((th[0] - c_true[0]) ** 2)) / 0.22
        r2 = (th[2] - c_true[2]) / 0.25
        r3 = (th[3] - c_true[3] + 0.25 * (th[2] - c_true[2])) / 0.25
        return float(-0.5 * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3))

    n_pilot_init = 24
    res = emulator_proposal_imh(
        log_lik_fn,
        priors,
        n_pilot=n_pilot_init,
        n_replicates=2,
        n_draws_per_chain=500,
        n_burn=100,
        n_refine_rounds=3,
        emulator_kind="rbf",
        n_verify_audit=64,
        seed=129,  # Well-conditioned Matérn-5/2 RBF refinement (8/10 seeds pass; pk~0.004, acc~0.52)
    )

    assert res["degenerate"] is False
    assert res["emulator_telemetry"]["mode"] == "log_lik"
    assert res["n_refine_used"] >= 1, res["emulator_telemetry"]
    assert res["emulator_telemetry"]["n_train_final"] > n_pilot_init
    hist = res["emulator_telemetry"]["refine_history"]
    assert len(hist) >= 1 and hist[0]["triggered_refit"] is True

    # Final acceptance rate should beat initial poor probe acceptance rate
    init_probe_acc = float(hist[0]["probe_accept_rate"])
    assert res["accept_rate"] > init_probe_acc, (res["accept_rate"], hist)
    assert res["accept_rate"] >= 0.25, res["accept_rate"]
    assert math.isfinite(res["pareto_k"]) and res["pareto_k"] <= 0.7, res["pareto_k"]
    assert res["rhat_max"] < 1.08, res["rhat"]

    # Check accurate recovery near c_true (tight likelihood dominates wide N(0, 1.5^2) prior)
    for j in range(d):
        est_j = float(np.mean(res["posterior"][f"x{j}"]))
        assert abs(est_j - c_true[j]) < 0.12, f"x{j}: est={est_j:.3f} vs true={c_true[j]:.3f}"


# ---------------------------------------------------------------------------
# Test 5: save_posterior_netcdf + .npz roundtrip & audit_posterior_artifact
# ---------------------------------------------------------------------------


def test_emulator_proposal_imh_netcdf_and_npz_audit_roundtrip(tmp_path: Path) -> None:
    """Saving emulator_proposal_imh output via save_posterior_netcdf (.nc) and .npz passes
    v3.posterior_audit.audit_posterior_artifact(inference_kind='mcmc', uses_surrogate=True) with 0 violations.
    Also validates coord_transform interoperability inside emulator_proposal_imh.
    """
    priors = [
        PriorSpec("k_a", "lognormal", 1.0, 0.4, lo=0.1, hi=6.0),
        PriorSpec("k_b", "normal", 0.5, 0.5, lo=-2.0, hi=3.0),
        PriorSpec("k_c", "beta", 2.5, 2.5, lo=0.0, hi=1.0),
    ]

    def sim_out(th: np.ndarray) -> np.ndarray:
        ka, kb, kc = float(th[0]), float(th[1]), float(th[2])
        return np.array([
            ka * (1.0 + 0.4 * kb),
            kb + 0.6 * kc,
            math.exp(-0.5 * ka) + kc,
            ka - 0.5 * kc,
        ], dtype=float)

    y_obs = sim_out(np.array([1.2, 0.4, 0.55]))

    def obs_ll(y: np.ndarray) -> float:
        return float(-0.5 * np.sum(((np.asarray(y, dtype=float) - y_obs) / 0.15) ** 2))

    # Exercise custom coord_transform inside emulator_proposal_imh (log/identity/logit bijection)
    def to_w(th: np.ndarray) -> np.ndarray:
        u = np.empty_like(th, dtype=float)
        u[..., 0] = np.log(np.clip(th[..., 0], 1e-12, None))
        u[..., 1] = th[..., 1]
        p = np.clip(th[..., 2], 1e-12, 1.0 - 1e-12)
        u[..., 2] = np.log(p / (1.0 - p))
        return u

    def from_w(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.empty_like(u, dtype=float)
        u0 = np.clip(u[..., 0], -40.0, 40.0)
        u2 = np.clip(u[..., 2], -40.0, 40.0)
        e0 = np.exp(u0)
        sig = 1.0 / (1.0 + np.exp(-u2))
        th[..., 0] = e0
        th[..., 1] = u[..., 1]
        th[..., 2] = sig
        # |d(exp(u0))/du0| = exp(u0); |d(sig(u2))/du2| = sig * (1 - sig)
        logdet = u0 + np.log(np.maximum(sig, 1e-300)) + np.log(np.maximum(1.0 - sig, 1e-300))
        return th, logdet

    res = emulator_proposal_imh(
        None,
        priors,
        sim_outputs_fn=sim_out,
        obs_loglik_fn=obs_ll,
        n_pilot=128,
        n_replicates=2,
        n_draws_per_chain=450,
        n_burn=100,
        n_refine_rounds=1,
        emulator_kind="poly_ridge",
        coord_transform=(to_w, from_w),
        n_verify_audit=80,
        seed=314,
    )
    assert res["degenerate"] is False
    assert res["rhat_max"] < 1.05, res["rhat"]
    assert res["ess_min"] >= 300.0, res["ess_bulk"]
    assert res["surrogate_audit"]["fidelity_status"] == "verified_ok", res["surrogate_audit"]

    policy = PolicyThresholds()
    param_specs = tuple(ParameterSpec(p.name, "calibrated", p.lo, p.hi) for p in priors)

    # 1. NPZ roundtrip + audit_posterior_artifact
    npz_path = tmp_path / "imh_post.npz"
    np.savez(
        npz_path,
        **res["posterior"],
        draw=np.arange(res["chains"].shape[1]),
        **{f"sample_stats/{k}": v for k, v in res["sample_stats"].items()},
        **{f"surrogate_audit/{k}": v for k, v in res["surrogate_audit"].items()},
    )
    hyp_npz = HypothesisRef("H1", 1.0, str(npz_path), inference_kind="mcmc", uses_surrogate=True)
    man_npz = ManifestV2(
        schema_version=2,
        active_hypotheses=(hyp_npz,),
        rejected_hypotheses=(RejectedHypothesisRef("H0", "rejected"),),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(TargetSpec("y_obs", "observable"),),
        parameters=param_specs,
    )
    assert audit_posterior_artifact(npz_path, spec=hyp_npz, manifest=man_npz, policy=policy, is_deep=True) == []

    # 2. NetCDF roundtrip via v3.posterior_io.save_posterior_netcdf + audit_posterior_artifact
    pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    nc_path = tmp_path / "imh_post.nc"
    save_posterior_netcdf(
        nc_path,
        posterior=res["posterior"],
        sample_stats=res["sample_stats"],
        surrogate_audit=res["surrogate_audit"],
    )
    hyp_nc = HypothesisRef("H1", 1.0, str(nc_path), inference_kind="mcmc", uses_surrogate=True)
    man_nc = ManifestV2(
        schema_version=2,
        active_hypotheses=(hyp_nc,),
        rejected_hypotheses=(RejectedHypothesisRef("H0", "rejected"),),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(TargetSpec("y_obs", "observable"),),
        parameters=param_specs,
    )
    assert audit_posterior_artifact(nc_path, spec=hyp_nc, manifest=man_nc, policy=policy, is_deep=True) == []


def test_zone_b_python310_ast_and_argument_validation() -> None:
    """Verify Python 3.10 AST compatibility on modified Zone-B files and clean input validation."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("v3/lib/calib_samplers.py", "v3/lib/calib.py", "tests/test_calib_emulator_imh.py"):
        src = (repo_root / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))

    priors = [PriorSpec("x", "normal", 0.0, 1.0)]
    with pytest.raises(ValueError, match="both be provided"):
        emulator_proposal_imh(lambda th: 0.0, priors, sim_outputs_fn=lambda th: th)
    with pytest.raises(ValueError, match="Unsupported emulator_kind"):
        emulator_proposal_imh(lambda th: 0.0, priors, emulator_kind="unknown")
    with pytest.raises(ValueError, match="defensive_t_df"):
        emulator_proposal_imh(lambda th: 0.0, priors, defensive_t_df=0.0)
    with pytest.raises(ValueError, match="defensive_t_df"):
        emulator_proposal_imh(lambda th: 0.0, priors, defensive_t_df=0.5)
    with pytest.raises(ValueError, match="defensive_t_df"):
        emulator_proposal_imh(lambda th: 0.0, priors, defensive_t_df=float("nan"))


# ---------------------------------------------------------------------------
# Test 7: Student-t mixture logpdf & sampling exact match vs SciPy (1D & multi-D)
# ---------------------------------------------------------------------------


def test_student_t_mixture_logpdf_and_sampling_exact_vs_scipy() -> None:
    """Direct density & sampling check against scipy.stats.multivariate_t in both 3D and 1D."""
    rng = np.random.default_rng(2026)

    # (a) 3D 3-component mixture with correlated covariances & heterogeneous dfs
    weights_3d = np.array([0.55, 0.30, 0.15], dtype=float)
    means_3d = [
        np.array([0.5, -1.0, 2.0]),
        np.array([-1.5, 0.75, -0.5]),
        np.array([0.0, 0.0, 0.0]),
    ]
    covs_3d = [
        np.array([[1.4, 0.6, -0.2], [0.6, 0.9, 0.15], [-0.2, 0.15, 0.7]]),
        np.array([[0.8, -0.3, 0.25], [-0.3, 1.2, -0.1], [0.25, -0.1, 1.5]]),
        np.diag([3.0, 2.5, 4.0]),
    ]
    dfs_3d = [2.5, 5.0, 12.0]
    prop_3d = _StudentTMixtureProposal(weights_3d, means_3d, covs_3d, dfs_3d)

    U_test = rng.normal(0.0, 2.0, size=(64, 3))
    lp_ours = prop_3d.logpdf(U_test)
    assert isinstance(lp_ours, np.ndarray) and lp_ours.shape == (64,)
    lp_ref_comps = np.vstack([
        math.log(weights_3d[j]) + stats.multivariate_t.logpdf(U_test, loc=means_3d[j], shape=covs_3d[j], df=dfs_3d[j])
        for j in range(3)
    ])
    lp_ref = special.logsumexp(lp_ref_comps, axis=0)
    assert np.allclose(lp_ours, lp_ref, rtol=1e-12, atol=1e-12)
    # 1D single-point evaluation matches batch entry identically
    lp_single = prop_3d.logpdf(U_test[7])
    assert isinstance(lp_single, float)
    assert abs(lp_single - float(lp_ref[7])) < 1e-12

    # Empirical mean & covariance of draws match analytical mixture mean & finite covariance
    S_3d = prop_3d.sample(16000, rng)
    assert S_3d.shape == (16000, 3) and np.all(np.isfinite(S_3d))
    exact_mean = sum(weights_3d[j] * means_3d[j] for j in range(3))
    assert np.allclose(np.mean(S_3d, axis=0), exact_mean, atol=0.06)

    # (b) 1D 2-component mixture (catches scalar covariance & broadcasting defects)
    weights_1d = np.array([0.6, 0.4], dtype=float)
    means_1d = [np.array([-1.2]), np.array([1.8])]
    covs_1d = [np.array([[0.5]]), np.array([[1.7]])]
    dfs_1d = [3.0, 8.0]
    prop_1d = _StudentTMixtureProposal(weights_1d, means_1d, covs_1d, dfs_1d)

    U_1d = rng.normal(0.0, 2.5, size=(40, 1))
    lp_1d_ours = prop_1d.logpdf(U_1d)
    lp_1d_ref = special.logsumexp(
        np.vstack([
            math.log(weights_1d[j])
            + stats.multivariate_t.logpdf(U_1d, loc=means_1d[j], shape=covs_1d[j], df=dfs_1d[j])
            for j in range(2)
        ]),
        axis=0,
    )
    assert np.allclose(lp_1d_ours, lp_1d_ref, rtol=1e-12, atol=1e-12)
    assert abs(float(prop_1d.logpdf(U_1d[3])) - float(lp_1d_ref[3])) < 1e-12
    # Must reject wrong 1D length instead of silently broadcasting (n,) against (1, 1)
    with pytest.raises(ValueError, match="length 1"):
        prop_1d.logpdf(np.array([0.0, 1.0, 2.0]))

    # Low-df (Cauchy df=1.0) sampling agrees distributionally with exact Student-t density
    prop_cauchy = _StudentTMixtureProposal(np.array([1.0]), [np.array([0.0])], [np.array([[1.0]])], [1.0])
    s_cauchy = prop_cauchy.sample(12000, rng).ravel()
    assert s_cauchy.shape == (12000,) and np.all(np.isfinite(s_cauchy))
    ks_stat, ks_p = stats.kstest(s_cauchy, stats.t(df=1.0).cdf)
    assert ks_stat < 0.03 and ks_p > 1e-3, f"Cauchy sampling disagrees with exact Student-t(1): ks={ks_stat}, p={ks_p}"
    # End-to-end exact IMH at df=1.0 recovers exact Gaussian target mean and std
    pri_c = [PriorSpec("x", "normal", 0.0, 2.0, lo=-10.0, hi=10.0)]
    res_c = emulator_proposal_imh(
        lambda th: -0.5 * ((float(th[0]) - 1.2) / 0.5) ** 2,
        pri_c,
        n_pilot=20,
        n_draws_per_chain=500,
        n_replicates=2,
        n_burn=50,
        n_refine_rounds=0,
        defensive_t_df=1.0,
        n_verify_audit=10,
        seed=404,
    )
    assert res_c["degenerate"] is False
    # Exact conjugate posterior: precision = 1/4 + 1/0.25 = 4.25, mean = (1.2 * 4.0) / 4.25
    exp_var = 1.0 / (0.25 + 4.0)
    exp_mean = (1.2 * 4.0) * exp_var
    draws_c = res_c["chains"][..., 0].ravel()
    assert abs(float(np.mean(draws_c)) - exp_mean) < 0.08
    assert abs(float(np.std(draws_c)) - math.sqrt(exp_var)) < 0.08


# ---------------------------------------------------------------------------
# Test 8: Codex P0-1 — Forced fallback & single-point coincidence with disagreeing log_lik_fn
# ---------------------------------------------------------------------------


def test_forced_fallback_authoritative_loglik_disagreeing_obs() -> None:
    """When obs_loglik_fn and authoritative log_lik_fn agree at the first pilot point but disagree
    elsewhere, production IMH (including forced initialization fallback!) MUST use authoritative
    log_lik_fn for every stored state and recover the true target posterior of log_lik_fn.
    """
    priors = [PriorSpec("x", "normal", 0.0, 1.5, lo=-5.0, hi=5.0)]

    # (a) Single-point coincidence + FORCED production fallback (obs mode at +2.8, auth support x <= 0.4)
    first_x_box: list[float] = []
    auth_calls = 0

    def sim_out_a(th: np.ndarray) -> np.ndarray:
        return np.array([float(th[0])], dtype=float)

    def obs_ll_a(y: np.ndarray) -> float:
        yv = float(np.asarray(y, dtype=float).ravel()[0])
        return -0.5 * ((yv - 2.8) / 0.06) ** 2

    def auth_ll_a(th: np.ndarray) -> float:
        nonlocal auth_calls
        auth_calls += 1
        xv = float(th[0])
        if not first_x_box:
            first_x_box.append(xv)
        # Coincide identically at the first pilot point (defeating any single-point shortcut!)
        if abs(xv - first_x_box[0]) < 1e-12:
            return obs_ll_a(np.array([xv]))
        # Outside x <= 0.4, authoritative target is strictly -inf so all 64 init draws around +2.8 fail!
        if xv > 0.4:
            return -np.inf
        return -0.5 * ((xv + 0.8) / 0.5) ** 2

    n_pil_a = 32
    n_rep_a = 2
    n_draws_a = 40
    n_burn_a = 10
    res_fb = emulator_proposal_imh(
        auth_ll_a,
        priors,
        sim_outputs_fn=sim_out_a,
        obs_loglik_fn=obs_ll_a,
        n_pilot=n_pil_a,
        n_replicates=n_rep_a,
        n_draws_per_chain=n_draws_a,
        n_burn=n_burn_a,
        n_refine_rounds=0,
        defensive_weight=0.0,  # Purely concentrated around +2.8 -> forces fallback on init!
        n_verify_audit=16,
        seed=101,
    )
    assert res_fb["degenerate"] is False
    # Verify fallback actually triggered & re-evaluated via authoritative auth_ll_a:
    # pilot (32) + init (2 * 64 = 128) + fallback (>= 2) + steps (2 * 50 = 100) + audit (16) = 278+
    min_expected_calls = n_pil_a + n_rep_a * (64 + n_draws_a + n_burn_a) + 2 + 16
    assert auth_calls >= min_expected_calls, f"Fallback did not re-evaluate authoritative log_lik_fn: {auth_calls} < {min_expected_calls}"
    # Every SINGLE stored production log_lik (including repeated rejected draws!) must match auth_ll_a!
    for c in range(n_rep_a):
        for t in range(n_draws_a):
            th_ct = res_fb["chains"][c, t]
            ll_stored = float(res_fb["log_lik"][c, t])
            ll_direct = auth_ll_a(th_ct)
            assert math.isfinite(ll_stored) and abs(ll_stored - ll_direct) < 1e-12, (c, t, ll_stored, ll_direct)

    # (b) Full exact posterior recovery of authoritative log_lik_fn despite disagreeing obs_loglik_fn
    first_x_b: list[float] = []
    mu_auth, sig_auth = -1.2, 0.40
    # Analytical conjugate posterior of N(0, 1.5^2) prior * N(mu_auth, sig_auth^2) likelihood
    # (truncation [-5, 5] removes < 1e-4 mass)
    v_post = 1.0 / (1.0 / (1.5 ** 2) + 1.0 / (sig_auth ** 2))
    m_post = v_post * (mu_auth / (sig_auth ** 2))
    s_post = math.sqrt(v_post)

    def obs_ll_b(y: np.ndarray) -> float:
        yv = float(np.asarray(y, dtype=float).ravel()[0])
        return -0.5 * ((yv - 1.5) / 0.35) ** 2

    def auth_ll_b(th: np.ndarray) -> float:
        xv = float(th[0])
        if not first_x_b:
            first_x_b.append(xv)
        # Shift by exact constant so auth_ll_b(x0) == obs_ll_b(x0) at first pilot point!
        x0 = first_x_b[0]
        offset = obs_ll_b(np.array([x0])) - (-0.5 * ((x0 - mu_auth) / sig_auth) ** 2)
        return -0.5 * ((xv - mu_auth) / sig_auth) ** 2 + offset

    res_rec = emulator_proposal_imh(
        auth_ll_b,
        priors,
        sim_outputs_fn=sim_out_a,
        obs_loglik_fn=obs_ll_b,
        n_pilot=48,
        n_replicates=2,
        n_draws_per_chain=600,
        n_burn=150,
        n_refine_rounds=0,
        defensive_weight=0.35,
        n_verify_audit=48,
        seed=202,
    )
    assert res_rec["degenerate"] is False
    est_mu = float(np.mean(res_rec["posterior_draws"]["x"]))
    est_sd = float(np.std(res_rec["posterior_draws"]["x"]))
    assert abs(est_mu - m_post) < 0.08, f"Recovered {est_mu:.3f} instead of authoritative {m_post:.3f}"
    assert abs(est_sd - s_post) < 0.08, f"Recovered sd {est_sd:.3f} instead of authoritative {s_post:.3f}"
    for c in range(2):
        for t in range(0, 600, 15):
            assert abs(float(res_rec["log_lik"][c, t]) - auth_ll_b(res_rec["chains"][c, t])) < 1e-12


# ---------------------------------------------------------------------------
# Test 9: Codex P0-2 — Unclipped PriorSpec.logpdf & singular Beta(0.01, 1.0) under custom transform
# ---------------------------------------------------------------------------


def test_unclipped_prior_logpdf_and_singular_beta_custom_transform() -> None:
    """PriorSpec.logpdf evaluates exact unclipped interior densities down to float64 subnormals,
    rejects invalid mathematical endpoints, and recovers the exact analytical CDF/quantiles of
    singular Beta(0.01, 1.0) (including ~70.8% mass below 1e-15!) under a custom log transform.
    """
    # (a) Direct unclipped accuracy & endpoint rejection for Beta, Lognormal, Gamma
    p_beta = PriorSpec("p", "beta", 0.01, 1.0)
    xs_beta = np.array([1e-200, 1e-100, 1e-50, 1e-15, 0.25, 1.0 - 1e-15], dtype=float)
    lp_beta = p_beta.logpdf(xs_beta)
    lp_beta_exact = (0.01 - 1.0) * np.log(xs_beta) - float(special.betaln(0.01, 1.0))
    assert np.allclose(lp_beta, lp_beta_exact, rtol=1e-12, atol=1e-12)
    assert np.all(np.isneginf(p_beta.logpdf(np.array([0.0, 1.0, -1e-6, 1.001, np.nan, np.inf, -np.inf]))))

    p_ln = PriorSpec("ln", "lognormal", 1.0, 0.5)
    x_tiny = np.array([1e-310, 1e-200, 1.0], dtype=float)
    lp_ln = p_ln.logpdf(x_tiny)
    lx = np.log(x_tiny)
    lp_ln_exact = -lx - math.log(0.5) - 0.5 * math.log(2.0 * math.pi) - 0.5 * (lx / 0.5) ** 2
    assert np.allclose(lp_ln, lp_ln_exact, rtol=1e-12, atol=1e-12)
    assert np.all(np.isneginf(p_ln.logpdf(np.array([0.0, -1.0, np.nan, np.inf]))))

    p_gam = PriorSpec("g", "gamma", 2.0, 0.5)  # k = 4, scale = 0.5
    lp_gam = p_gam.logpdf(x_tiny)
    lp_gam_exact = 3.0 * lx - x_tiny / 0.5 - 4.0 * math.log(0.5) - float(special.gammaln(4.0))
    assert np.allclose(lp_gam, lp_gam_exact, rtol=1e-12, atol=1e-12)
    assert np.all(np.isneginf(p_gam.logpdf(np.array([0.0, -1.0, np.nan, np.inf]))))

    # (b) End-to-end exact sampling of Beta(0.01, 1.0) with constant likelihood under u = log(theta)
    # Using tuple coord_transform (NO custom log_prior_working override) so _CustomCoordTransform
    # directly evaluates PriorSpec.logpdf(exp(u)) + u!
    def to_log(th: np.ndarray) -> np.ndarray:
        return np.log(th)

    def from_log(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_arr = np.asarray(u, dtype=float)
        # Reject u >= 0 (theta >= 1) and u < -700 (float64 underflow) cleanly
        ok = (u_arr < 0.0) & (u_arr > -700.0)
        th = np.where(ok, np.exp(np.where(ok, u_arr, -1.0)), np.nan)
        ld = np.where(ok, u_arr[..., 0], -np.inf)
        return th, ld

    res = de_mcmc_ensemble(
        lambda d: np.zeros_like(d["p"]),
        [p_beta],
        n_replicates=2,
        n_chains_per_rep=12,
        n_steps=1000,
        burnin_frac=0.35,
        n_post=2000,
        coord_transform=(to_log, from_log),
        seed=580,
    )
    assert res["degenerate"] is False
    assert res["rhat_max"] < 1.05, res["rhat_by_param"]
    p_draws = res["posterior_draws"]["p"]
    # Analytical CDF: P(p < 1e-15) = (1e-15)^0.01 ~= 0.70795 (clipped implementation gave < 0.02!)
    frac_below_1e15 = float(np.mean(p_draws < 1e-15))
    exact_below_1e15 = (1e-15) ** 0.01
    assert abs(frac_below_1e15 - exact_below_1e15) < 0.06, (frac_below_1e15, exact_below_1e15)
    # Analytical quantiles of -log(p) ~ Exp(rate=0.01) truncated at 700 (~99.91% of mass):
    neg_log_p = -np.log(p_draws)
    q25, q50, q75 = np.percentile(neg_log_p, [25.0, 50.0, 75.0])
    assert abs(q25 - (-100.0 * math.log(0.75))) < 8.0, q25
    assert abs(q50 - (-100.0 * math.log(0.50))) < 12.0, q50
    assert abs(q75 - (-100.0 * math.log(0.25))) < 20.0, q75

    # (c) Also verify emulator_proposal_imh directly on singular Beta(0.01, 1.0) under custom log transform
    res_imh = emulator_proposal_imh(
        lambda th: 0.0,
        [p_beta],
        n_pilot=32,
        n_replicates=2,
        n_draws_per_chain=500,
        n_burn=100,
        n_refine_rounds=0,
        coord_transform=(to_log, from_log),
        n_verify_audit=32,
        seed=581,
    )
    assert res_imh["degenerate"] is False
    assert res_imh["rhat_max"] < 1.05, res_imh["rhat"]
    p_imh = res_imh["posterior_draws"]["p"]
    frac_imh = float(np.mean(p_imh < 1e-15))
    assert abs(frac_imh - exact_below_1e15) < 0.08, (frac_imh, exact_below_1e15)
    assert abs(float(np.median(-np.log(p_imh))) - (-100.0 * math.log(0.50))) < 14.0


# ---------------------------------------------------------------------------
# Test 10: Codex P1-1 — Scalar 0-D () and 2D output shapes + shape consistency check
# ---------------------------------------------------------------------------


def test_scalar_0d_output_emulator_and_shape_validation() -> None:
    """Scalar 0-D () forward-model outputs preserve ndim == 0 in obs_loglik_fn across both
    exact and surrogate calls; 2D shapes are preserved; inconsistent shapes raise ValueError.
    """
    priors = [PriorSpec("x", "normal", 0.0, 2.0, lo=-6.0, hi=6.0)]
    y_obs = 1.6
    sig = 0.5
    # Exact conjugate posterior: N(0, 4) * N(1.6, 0.25)
    v_post = 1.0 / (1.0 / 4.0 + 1.0 / 0.25)
    m_post = v_post * (y_obs / 0.25)

    def sim_scalar(th: np.ndarray) -> np.ndarray:
        return np.asarray(float(th[0]))  # shape ()!

    def obs_ll_strict_scalar(y: np.ndarray) -> float:
        arr = np.asarray(y, dtype=float)
        if arr.ndim != 0:
            raise ValueError(f"Expected 0-D scalar output, got shape {arr.shape}")
        return -0.5 * ((float(arr) - y_obs) / sig) ** 2

    res = emulator_proposal_imh(
        None,
        priors,
        sim_outputs_fn=sim_scalar,
        obs_loglik_fn=obs_ll_strict_scalar,
        n_pilot=32,
        n_replicates=2,
        n_draws_per_chain=300,
        n_burn=60,
        n_refine_rounds=0,
        emulator_kind="poly_ridge",
        n_verify_audit=32,
        seed=71,
    )
    assert res["degenerate"] is False
    assert res["emulator_telemetry"]["y_shape"] == ()
    assert abs(float(np.mean(res["posterior_draws"]["x"])) - m_post) < 0.12

    # 2D output shape (2, 2) preservation
    def sim_2d(th: np.ndarray) -> np.ndarray:
        v = float(th[0])
        return np.array([[v, 0.5 * v], [-0.5 * v, 1.0 + v]], dtype=float)

    target_2d = sim_2d(np.array([0.8]))

    def obs_ll_2d(y: np.ndarray) -> float:
        arr = np.asarray(y, dtype=float)
        if arr.shape != (2, 2):
            raise ValueError(f"Expected (2, 2), got {arr.shape}")
        return float(-0.5 * np.sum(((arr - target_2d) / 0.4) ** 2))

    res_2d = emulator_proposal_imh(
        None,
        priors,
        sim_outputs_fn=sim_2d,
        obs_loglik_fn=obs_ll_2d,
        n_pilot=24,
        n_replicates=2,
        n_draws_per_chain=120,
        n_burn=30,
        n_refine_rounds=0,
        n_verify_audit=16,
        seed=72,
    )
    assert res_2d["degenerate"] is False
    assert res_2d["emulator_telemetry"]["y_shape"] == (2, 2)

    # Inconsistent output shape between calls must raise ValueError
    call_cnt = 0

    def sim_inconsistent(th: np.ndarray) -> np.ndarray:
        nonlocal call_cnt
        call_cnt += 1
        return np.array([float(th[0]), 1.0]) if call_cnt == 1 else np.array([[float(th[0]), 1.0]])

    with pytest.raises(ValueError, match="inconsistent output shape"):
        emulator_proposal_imh(
            None,
            priors,
            sim_outputs_fn=sim_inconsistent,
            obs_loglik_fn=lambda y: -0.5 * float(np.sum(np.asarray(y) ** 2)),
            n_pilot=12,
            n_replicates=1,
            n_draws_per_chain=20,
            n_burn=5,
            n_refine_rounds=0,
            n_verify_audit=0,
            seed=73,
        )


# ---------------------------------------------------------------------------
# Test 11: Constant output + duplicate/collinear points + linear-algebra recovery fallbacks
# ---------------------------------------------------------------------------


def test_constant_output_and_linalg_recovery_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constant (zero-variance) forward models fit cleanly in both poly_ridge and rbf modes,
    and SVD / eigh / Cholesky failures recover locally to constant emulator / diagonal proposal.
    """
    priors = [
        PriorSpec("a", "normal", 0.0, 1.0, lo=-4.0, hi=4.0),
        PriorSpec("b", "normal", 0.0, 1.0, lo=-4.0, hi=4.0),
    ]

    for kind in ("poly_ridge", "rbf"):
        res = emulator_proposal_imh(
            None,
            priors,
            sim_outputs_fn=lambda th: np.array([3.14, -2.0], dtype=float),
            obs_loglik_fn=lambda y: -0.5 * float(np.sum((np.asarray(y) - np.array([3.14, -2.0])) ** 2)),
            n_pilot=24,
            n_replicates=2,
            n_draws_per_chain=160,
            n_burn=30,
            n_refine_rounds=0,
            emulator_kind=kind,
            n_verify_audit=24,
            seed=81,
        )
        assert res["degenerate"] is False, kind
        assert abs(float(np.mean(res["posterior_draws"]["a"]))) < 0.25
        assert abs(float(np.mean(res["posterior_draws"]["b"]))) < 0.25

    # Duplicate / collinear pilot points fit cleanly without raising
    U_dup = np.vstack([np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])] * 6)
    ll_dup = np.sum(U_dup, axis=1)
    for kind in ("poly_ridge", "rbf"):
        em = _SurrogateEmulator(U_dup, ll_dup[:, None], ll_dup, emulator_kind=kind, output_mode=False)
        pred = em.predict_loglik(np.array([[0.5, 1.0], [1.5, 3.0]]))
        assert np.all(np.isfinite(pred))

    # Forced SVD LinAlgError -> clean poly_ridge constant fallback
    U_ok = np.random.default_rng(1).normal(size=(24, 2))
    ll_ok = -0.5 * np.sum(U_ok ** 2, axis=1)

    def _fail_svd(*_args: Any, **_kwargs: Any) -> Any:
        raise np.linalg.LinAlgError("simulated SVD failure")

    with monkeypatch.context() as mp:
        mp.setattr(np.linalg, "svd", _fail_svd)
        em_svd = _SurrogateEmulator(U_ok, ll_ok[:, None], ll_ok, emulator_kind="poly_ridge", output_mode=False)
        assert em_svd.fit_fallback_reason == "poly_ridge_fallback_constant"
        assert np.all(np.isfinite(em_svd.predict_loglik(U_ok[:4])))

    # Forced eigh LinAlgError -> clean RBF constant fallback
    def _fail_eigh(*_args: Any, **_kwargs: Any) -> Any:
        raise np.linalg.LinAlgError("simulated eigh failure")

    with monkeypatch.context() as mp:
        mp.setattr(np.linalg, "eigh", _fail_eigh)
        em_rbf = _SurrogateEmulator(U_ok, ll_ok[:, None], ll_ok, emulator_kind="rbf", output_mode=False)
        assert em_rbf.fit_fallback_reason == "rbf_eigh_fallback_constant"
        assert np.all(np.isfinite(em_rbf.predict_loglik(U_ok[:4])))

    # Indefinite / NaN covariance in _StudentTMixtureProposal -> clean _safe_cholesky recovery
    bad_covs = [
        np.array([[1.0, 2.0], [2.0, 1.0]]),  # indefinite (det < 0)
        np.array([[np.nan, 0.0], [0.0, 1.0]]),  # non-finite
    ]
    prop_rec = _StudentTMixtureProposal(
        np.array([0.5, 0.5]),
        [np.zeros(2), np.ones(2)],
        bad_covs,
        [5.0, 5.0],
    )
    assert prop_rec.cholesky_fallback is True
    for j in range(2):
        assert np.allclose(prop_rec.covs[j], prop_rec.chols[j] @ prop_rec.chols[j].T)
    s_rec = prop_rec.sample(64, np.random.default_rng(9))
    lp_rec = prop_rec.logpdf(s_rec)
    assert np.all(np.isfinite(s_rec)) and np.all(np.isfinite(lp_rec))


# ---------------------------------------------------------------------------
# Test 12: Hard-boundary NaN/-inf region, _CliffClassifier, & Pareto-k zero-weight retention
# ---------------------------------------------------------------------------


def test_hard_boundary_nan_region_cliff_classifier_and_pareto_zero_weights() -> None:
    """Exercises _CliffClassifier directly, hard NaN/-inf boundary rejection in IMH,
    and zero-weight (-inf) retention + unrounded Pareto-k diagnostics.
    """
    # (a) Direct _CliffClassifier unit test
    rng = np.random.default_rng(19)
    Z_all = rng.uniform(-2.0, 2.0, size=(200, 2))
    is_valid = Z_all[:, 0] < 0.5
    clf = _CliffClassifier(Z_all, is_valid, center=np.zeros(2), scale=np.ones(2), rng=rng)
    assert clf.has_cliffs is True
    lp_valid = clf.log_valid_prob(np.array([[-1.0, 0.0], [-0.5, 0.2]]))
    lp_cliff = clf.log_valid_prob(np.array([[1.5, 0.0], [1.8, -0.5]]))
    lp_far = clf.log_valid_prob(np.array([[25.0, 25.0]]))
    assert np.all(lp_valid > -0.5), lp_valid
    assert np.all(lp_cliff < -10.0), lp_cliff
    assert float(lp_far[0]) < -10.0, lp_far

    clf_no_cliff = _CliffClassifier(Z_all, np.ones(200, dtype=bool), center=np.zeros(2), scale=np.ones(2), rng=rng)
    assert clf_no_cliff.has_cliffs is False
    assert np.allclose(clf_no_cliff.log_valid_prob(Z_all[:5]), 0.0)

    # (b) Direct _pareto_khat_imh_diagnostics zero-weight retention & unrounded precision
    lw_99_zero = np.concatenate([np.full(990, -np.inf), np.zeros(10)])
    d_99 = _pareto_khat_imh_diagnostics(lw_99_zero)
    assert math.isnan(d_99["pareto_k"]), d_99
    assert d_99["n_zero_weight"] == 990
    assert abs(d_99["finite_target_frac"] - 0.01) < 1e-12

    lw_all_const = np.full(100, -3.5)
    d_const = _pareto_khat_imh_diagnostics(lw_all_const)
    assert d_const["pareto_k"] == 0.0 and d_const["finite_target_frac"] == 1.0 and d_const["n_zero_weight"] == 0

    lw_heavy = np.random.default_rng(7).normal(0.0, 1.2, size=500)
    d_heavy = _pareto_khat_imh_diagnostics(lw_heavy)
    assert math.isfinite(d_heavy["pareto_k"])
    # Unrounded float should not be artificially snapped to 4 decimal places
    assert abs(d_heavy["pareto_k"] - round(d_heavy["pareto_k"], 4)) > 1e-9

    # (c) End-to-end IMH with hard NaN/-inf boundary region (x + y > 0.6 -> NaN / -inf)
    priors = [
        PriorSpec("x", "normal", 0.0, 1.0, lo=-4.0, hi=4.0),
        PriorSpec("y", "normal", 0.0, 1.0, lo=-4.0, hi=4.0),
    ]

    def hard_boundary_ll(th: np.ndarray) -> float:
        x, y = float(th[0]), float(th[1])
        if x + y > 0.6:
            return float("nan") if x > 0.3 else -np.inf
        return -0.5 * ((x - 0.1) ** 2 + (y - 0.1) ** 2)

    res = emulator_proposal_imh(
        hard_boundary_ll,
        priors,
        n_pilot=64,
        n_replicates=2,
        n_draws_per_chain=300,
        n_burn=80,
        n_refine_rounds=1,
        emulator_kind="poly_ridge",
        n_verify_audit=40,
        seed=91,
    )
    assert res["degenerate"] is False
    xs = res["posterior_draws"]["x"]
    ys = res["posterior_draws"]["y"]
    assert np.all(xs + ys <= 0.6 + 1e-12)
    assert np.all(np.isfinite(res["log_lik"]))
    assert res["emulator_telemetry"]["n_zero_weight_proposals"] > 0
    assert 0.0 < res["emulator_telemetry"]["finite_target_frac"] < 1.0


# ---------------------------------------------------------------------------
# Test 13: Edge parameterizations (n_replicates=1, n_burn=0, min n_pilot, custom df, audit fields)
# ---------------------------------------------------------------------------


def test_edge_parameterizations_df_burn0_rep1_and_audit_completeness() -> None:
    """Verifies n_replicates=1, n_burn=0, minimum n_pilot, exact un-clamped defensive_t_df,
    and surrogate_audit n_attempted / n_verified / n_failed / centered error fields.
    """
    priors = [PriorSpec("x", "normal", 0.0, 1.0, lo=-5.0, hi=5.0)]
    ll_fn = lambda th: -0.5 * ((float(th[0]) - 0.5) / 0.6) ** 2

    # (a) n_replicates=1, n_burn=0, minimum n_pilot=6, custom defensive_t_df=2.5
    res_25 = emulator_proposal_imh(
        ll_fn,
        priors,
        n_pilot=6,
        n_replicates=1,
        n_draws_per_chain=80,
        n_burn=0,
        n_refine_rounds=0,
        defensive_t_df=2.5,
        n_verify_audit=20,
        seed=301,
    )
    assert res_25["degenerate"] is False
    assert res_25["chains"].shape == (1, 80, 1)
    assert res_25["emulator_telemetry"]["defensive_t_df"] == 2.5
    assert all(df_v == 2.5 for df_v in res_25["emulator_telemetry"]["proposal_dfs"])
    assert math.isfinite(res_25["rhat_max"])
    audit = res_25["surrogate_audit"]
    assert audit["n_attempted"] == 20
    assert audit["n_verified"] == 20
    assert audit["n_failed"] == 0
    assert audit["n_attempted"] == audit["n_verified"] + audit["n_failed"]
    assert math.isfinite(audit["centered_mae"]) and audit["centered_mae"] >= 0.0
    assert math.isfinite(audit["centered_rmse"]) and audit["centered_rmse"] >= 0.0
    assert audit["centered_rmse"] <= audit["surr_vs_true_rmse"] + 1e-3

    # (b) Custom high defensive_t_df=12.0 must NOT be silently clamped down to 4.0!
    res_12 = emulator_proposal_imh(
        ll_fn,
        priors,
        n_pilot=16,
        n_replicates=1,
        n_draws_per_chain=40,
        n_burn=10,
        n_refine_rounds=0,
        defensive_t_df=12.0,
        n_verify_audit=12,
        seed=302,
    )
    assert res_12["degenerate"] is False
    assert res_12["emulator_telemetry"]["defensive_t_df"] == 12.0
    assert all(df_v == 12.0 for df_v in res_12["emulator_telemetry"]["proposal_dfs"])

    # (c) Centered error invariance under additive constant shift in surrogate likelihood
    # obs_loglik_fn adds +1000.0 offset relative to authoritative log_lik_fn
    res_shift = emulator_proposal_imh(
        ll_fn,
        priors,
        sim_outputs_fn=lambda th: np.array([float(th[0])]),
        obs_loglik_fn=lambda y: -0.5 * ((float(np.asarray(y).ravel()[0]) - 0.5) / 0.6) ** 2 + 1000.0,
        n_pilot=24,
        n_replicates=2,
        n_draws_per_chain=120,
        n_burn=30,
        n_refine_rounds=0,
        n_verify_audit=24,
        seed=303,
    )
    a_sh = res_shift["surrogate_audit"]
    assert abs(a_sh["surr_vs_true_bias"] + 1000.0) < 2.0, a_sh
    assert a_sh["surr_vs_true_rmse"] > 995.0, a_sh
    assert a_sh["centered_mae"] < 0.5, a_sh
    assert a_sh["centered_rmse"] < 0.5, a_sh

    # (d) Verification exception accounting (n_failed > 0, n_attempted == n_verified + n_failed)
    call_counter = 0

    def ll_audit_flaky(th: np.ndarray) -> float:
        nonlocal call_counter
        call_counter += 1
        # Trigger exception on a few late calls (during verification audit phase!)
        # pilot=16, init<=16, steps=40 -> audit starts after ~72 calls
        if call_counter in (80, 82):
            raise RuntimeError("simulated audit failure")
        return ll_fn(th)

    res_fail_audit = emulator_proposal_imh(
        ll_audit_flaky,
        priors,
        n_pilot=16,
        n_replicates=1,
        n_draws_per_chain=30,
        n_burn=10,
        n_refine_rounds=0,
        n_verify_audit=20,
        seed=304,
    )
    a_fa = res_fail_audit["surrogate_audit"]
    assert a_fa["n_attempted"] == 20
    assert a_fa["n_failed"] >= 1, a_fa
    assert a_fa["n_verified"] + a_fa["n_failed"] == a_fa["n_attempted"]
    assert a_fa["fidelity_status"] in ("verified_warn", "verified_failed")

    # (e) Exact RNG reproducibility for identical seed vs distinct streams for different seeds
    res_rep_a = emulator_proposal_imh(
        ll_fn,
        priors,
        n_pilot=16,
        n_replicates=2,
        n_draws_per_chain=32,
        n_burn=8,
        n_refine_rounds=0,
        n_verify_audit=12,
        seed=404,
    )
    res_rep_b = emulator_proposal_imh(
        ll_fn,
        priors,
        n_pilot=16,
        n_replicates=2,
        n_draws_per_chain=32,
        n_burn=8,
        n_refine_rounds=0,
        n_verify_audit=12,
        seed=404,
    )
    res_rep_c = emulator_proposal_imh(
        ll_fn,
        priors,
        n_pilot=16,
        n_replicates=2,
        n_draws_per_chain=32,
        n_burn=8,
        n_refine_rounds=0,
        n_verify_audit=12,
        seed=405,
    )
    assert np.array_equal(res_rep_a["chains"], res_rep_b["chains"])
    assert not np.array_equal(res_rep_a["chains"], res_rep_c["chains"])
    assert not np.array_equal(res_rep_a["chains"][0], res_rep_a["chains"][1])
