#!/usr/bin/env python3
"""Unit, statistical, and adversarial regression tests for v3.lib.calib_samplers."""
from __future__ import annotations

import ast
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import v3.lib as v3_lib  # noqa: E402
from v3.lib import calib, calib_samplers  # noqa: E402


def test_import_order_and_public_exports() -> None:
    """Importing calib_samplers before calib in a clean interpreter must not trigger circular imports."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "import v3.lib.calib_samplers as cs; "
                "import v3.lib.calib as c; "
                "import v3.lib as vl; "
                "assert cs.waste_free_smc_mcmc is c.waste_free_smc_mcmc is vl.waste_free_smc_mcmc; "
                "assert cs.surrogate_smc_calib is c.surrogate_smc_calib is vl.surrogate_smc_calib"
            ),
            str(REPO_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert v3_lib.waste_free_smc_mcmc is calib.waste_free_smc_mcmc is calib_samplers.waste_free_smc_mcmc
    assert v3_lib.surrogate_smc_calib is calib.surrogate_smc_calib is calib_samplers.surrogate_smc_calib


def test_vehtari_rhat_and_ess_catch_frozen_drifting_and_short_chains() -> None:
    """P0 regression: Vehtari split rank-normalized R-hat & FFT bulk ESS must never certify broken chains."""
    # 1. Identical constant/pinned chains -> R-hat = inf, ESS = 0.0 (never 1.0 / M*S!)
    const = np.ones((4, 100, 2), dtype=float)
    assert np.all(np.isposinf(calib_samplers._vehtari_split_rhat_per_param(const)))
    _, ess_min_c, _ = calib_samplers._vehtari_bulk_ess_chains(const)
    assert ess_min_c == 0.0

    # 2. Frozen walkers stuck at alternating +/-1 -> R-hat = inf, ESS = 0.0
    alt = np.broadcast_to(np.array([-1.0, 1.0, -1.0, 1.0])[:, None, None], (4, 64, 1)).copy()
    assert np.all(np.isposinf(calib_samplers._vehtari_split_rhat_per_param(alt)))
    _, ess_min_a, _ = calib_samplers._vehtari_bulk_ess_chains(alt)
    assert ess_min_a == 0.0

    # 3. Synchronized monotonic drift (0 -> 10 across all chains) -> split R-hat >> 1.2, tiny ESS
    t_lin = np.linspace(0.0, 10.0, 80)[None, :, None]
    rng = np.random.default_rng(7)
    drift = np.repeat(t_lin, 4, axis=0) + 0.05 * rng.standard_normal((4, 80, 1))
    rh_d = calib_samplers._vehtari_split_rhat_per_param(drift)
    _, ess_d, _ = calib_samplers._vehtari_bulk_ess_chains(drift)
    assert float(rh_d[0]) > 1.50, rh_d
    assert ess_d < 12.0, ess_d

    # 4. Short trace (S < 8) -> R-hat = nan, ESS = 0.0 (never faked from 1 sweep!)
    short = rng.standard_normal((8, 4, 2))
    assert np.all(np.isnan(calib_samplers._vehtari_split_rhat_per_param(short)))
    _, ess_s, _ = calib_samplers._vehtari_bulk_ess_chains(short)
    assert ess_s == 0.0

    # 5. Clean i.i.d. N(0, 1) draws -> R-hat ~ 1.00, ESS ~ M*S
    iid = rng.standard_normal((4, 400, 2))
    rh_iid = calib_samplers._vehtari_split_rhat_per_param(iid)
    _, ess_iid, _ = calib_samplers._vehtari_bulk_ess_chains(iid)
    assert np.all(rh_iid < 1.03), rh_iid
    assert ess_iid > 1000.0, ess_iid


def test_1d_exact_gaussian_recovery_and_identifiability_dropin() -> None:
    """Both samplers handle d=1 cleanly, match exact analytic posterior, and plug into identifiability_report."""
    priors = [calib.PriorSpec("theta", "normal", 0.0, 2.0, lo=-8.0, hi=8.0)]
    true_mean = 24.0 / 17.0
    true_sd = math.sqrt(4.0 / 17.0)

    def ll_fn(p: dict[str, np.ndarray]) -> np.ndarray:
        x = np.asarray(p["theta"], dtype=float)
        return -0.5 * ((x - 1.5) / 0.5) ** 2

    def fresh_ll_fn(p: dict[str, np.ndarray]) -> np.ndarray:
        return ll_fn(p)

    r_wf = calib.waste_free_smc_mcmc(
        ll_fn,
        priors,
        n_clouds=2,
        n_smc_anc=8,
        p_smc_steps=4,
        n_chains_per_cloud=8,
        total_eval_budget=1600,
        warmup_sweeps=8,
        n_post=400,
        seed=17,
    )
    assert r_wf["degenerate"] is False
    assert r_wf["pareto_k"] is None
    assert r_wf["ess"] >= 80.0
    assert math.isfinite(r_wf["rhat_max"]) and r_wf["rhat_max"] <= 1.08
    wf_draws = r_wf["posterior_draws"]["theta"]
    assert wf_draws.shape == (400,)
    assert abs(float(np.mean(wf_draws)) - true_mean) < 0.08
    assert abs(float(np.std(wf_draws)) - true_sd) < 0.08
    id_wf = calib.identifiability_report(priors, r_wf["prior_draws"], r_wf["all_draws"], r_wf["weights"], n_train_obs=20)
    assert "theta" in id_wf["data_constrained_params"]

    r_surr = calib.surrogate_smc_calib(
        ll_fn,
        priors,
        fresh_loglik_fn=fresh_ll_fn,
        n_smc_anc=12,
        p_smc_steps=4,
        smc_max_evals=300,
        n_active_waves=2,
        active_batch=32,
        n_groups=4,
        chains_per_group=8,
        ram_sweeps=800,
        ram_burn=200,
        n_verify=32,
        n_post=400,
        seed=17,
    )
    assert r_surr["degenerate"] is False
    assert r_surr["surrogate_approximation"] is True
    assert r_surr["pareto_k"] is None
    assert r_surr["ess"] >= 200.0
    assert r_surr["rhat_max"] <= 1.05
    s_draws = r_surr["posterior_draws"]["theta"]
    assert s_draws.shape == (400,)
    assert abs(float(np.mean(s_draws)) - true_mean) < 0.08
    assert abs(float(np.std(s_draws)) - true_sd) < 0.08
    assert r_surr["surrogate_audit"]["independent_fresh_seed"] is True
    assert r_surr["surrogate_audit"]["fidelity_status"] == "verified_ok"
    assert r_surr["surrogate_audit"]["true_blowup_pct"] == 0.0
    id_s = calib.identifiability_report(priors, r_surr["prior_draws"], r_surr["all_draws"], r_surr["weights"], n_train_obs=20)
    assert "theta" in id_s["data_constrained_params"]


def test_8d_curved_cliff_noisy_surface_both_samplers() -> None:
    """Both samplers converge cleanly with honest Vehtari R-hat on an 8D curved + cliff + 2-nat jagged-noise target."""
    d = 8
    priors = [calib.PriorSpec(f"p{i}", "normal", 0.0, 2.0) for i in range(d)]

    def smooth_ll(params: dict[str, np.ndarray]) -> np.ndarray:
        mat = np.column_stack([np.asarray(params[f"p{i}"], dtype=float) for i in range(d)])
        x0, x1 = mat[:, 0], mat[:, 1]
        sm = (
            -0.5 * ((x0 - 0.8) / 0.5) ** 2
            -0.5 * ((x1 - 0.6 * (x0 ** 2 - 0.64)) / 0.25) ** 2
            -0.5 * np.sum(((mat[:, 2:] - 0.3) / 0.45) ** 2, axis=1)
        )
        cliff = np.where(x0 + 0.5 * mat[:, 2] > 2.2, -1e4, 0.0)
        return sm + cliff

    def noisy_ll(params: dict[str, np.ndarray]) -> np.ndarray:
        mat = np.column_stack([np.asarray(params[f"p{i}"], dtype=float) for i in range(d)])
        phase = np.sum(mat * np.linspace(31.7, 97.3, d)[None, :], axis=1)
        return smooth_ll(params) + 2.0 * np.sin(phase * 17.3) * np.cos(phase * 7.1 + mat[:, 0] * 43.0)

    r_wf = calib.waste_free_smc_mcmc(
        noisy_ll,
        priors,
        n_clouds=2,
        n_smc_anc=16,
        p_smc_steps=6,
        n_chains_per_cloud=12,
        total_eval_budget=22000,
        warmup_sweeps=14,
        n_post=400,
        seed=42,
    )
    assert r_wf["degenerate"] is False
    assert r_wf["pareto_k"] is None
    assert r_wf["smc_telemetry"]["reached_beta1"] is True
    assert r_wf["ess"] >= 80.0
    assert r_wf["rhat_max"] <= 1.18, r_wf["mcmc_telemetry"]
    assert 0.45 < float(np.median(r_wf["posterior_draws"]["p0"])) < 1.15
    assert 0.0 < float(np.median(r_wf["posterior_draws"]["p2"])) < 0.60
    wf_true = smooth_ll(r_wf["posterior_draws"])
    assert float(np.mean(wf_true <= -5000.0)) < 0.02

    r_surr = calib.surrogate_smc_calib(
        noisy_ll,
        priors,
        fresh_loglik_fn=smooth_ll,
        n_smc_anc=24,
        p_smc_steps=4,
        smc_max_evals=1000,
        n_active_waves=2,
        active_batch=64,
        n_groups=4,
        chains_per_group=8,
        ram_sweeps=1600,
        ram_burn=400,
        n_verify=48,
        n_post=400,
        seed=42,
    )
    assert r_surr["degenerate"] is False
    assert r_surr["surrogate_approximation"] is True
    assert r_surr["ess"] >= 150.0
    assert r_surr["rhat_max"] <= 1.06, r_surr["mcmc_telemetry"]
    assert 0.45 < float(np.median(r_surr["posterior_draws"]["p0"])) < 1.15
    assert 0.0 < float(np.median(r_surr["posterior_draws"]["p2"])) < 0.60
    aud = r_surr["surrogate_audit"]
    assert aud["independent_fresh_seed"] is True
    assert aud["cliff_classifier_active"] is True
    assert aud["true_blowup_pct"] <= 5.0
    assert aud["fidelity_status"] in ("verified_ok", "verified_warn")


def test_adversarial_step_walls_dead_zone_and_hard_cutoff() -> None:
    """P0/P1 regressions: eliminate GP dead-zone wall leakage (-50 / -80 walls) and hard-cutoff support collapse."""
    # 1. Gemini P0-3 repro: 2D Gaussian with -80 wall at x0 > 1.0 (previously leaked 33.5% mass into wall!)
    p2 = [calib.PriorSpec("x0", "normal", 0.0, 1.5), calib.PriorSpec("x1", "normal", 0.0, 1.5)]

    def wall80_ll(p: dict[str, np.ndarray]) -> np.ndarray:
        x0, x1 = np.asarray(p["x0"], float), np.asarray(p["x1"], float)
        return -0.5 * ((x0 - 0.4) ** 2 + x1 ** 2) + np.where(x0 > 1.0, -80.0, 0.0)

    r_wall = calib.surrogate_smc_calib(
        wall80_ll,
        p2,
        fresh_loglik_fn=lambda p: wall80_ll(p),
        n_smc_anc=16,
        p_smc_steps=4,
        smc_max_evals=400,
        n_active_waves=3,
        active_batch=48,
        n_groups=4,
        chains_per_group=8,
        ram_sweeps=800,
        ram_burn=200,
        n_verify=48,
        n_post=400,
        seed=11,
    )
    frac_in_wall = float(np.mean(r_wall["posterior_draws"]["x0"] > 1.0))
    assert frac_in_wall < 0.05, f"Dead-zone wall leakage remained too high: {frac_in_wall:.3f}"

    # 2. Codex P1 #3 repro: 4D flat valid region with -50 step wall at x0 <= 1.5 (previously leaked 94.6%!)
    p4 = [calib.PriorSpec(f"x{i}", "normal", 0.0, 1.0) for i in range(4)]

    def step50_ll(p: dict[str, np.ndarray]) -> np.ndarray:
        x0 = np.asarray(p["x0"], float)
        return np.where(x0 > 1.5, 0.0, -50.0)

    r_step50 = calib.surrogate_smc_calib(
        step50_ll,
        p4,
        fresh_loglik_fn=lambda p: step50_ll(p),
        n_smc_anc=16,
        p_smc_steps=4,
        smc_max_evals=500,
        n_active_waves=3,
        active_batch=64,
        n_groups=4,
        chains_per_group=8,
        ram_sweeps=800,
        ram_burn=200,
        n_verify=48,
        n_post=400,
        seed=23,
    )
    frac_excluded_50 = float(np.mean(r_step50["posterior_draws"]["x0"] <= 1.5))
    assert frac_excluded_50 < 0.08, f"Step -50 wall leakage remained too high: {frac_excluded_50:.3f}"

    # 3. Codex P0 #1 repro: 4D hard -inf cutoff x0 > 1.5 (basin-scaled NW cliff classifier + verifier safety)
    def cutoff_inf_ll(p: dict[str, np.ndarray]) -> np.ndarray:
        x0 = np.asarray(p["x0"], float)
        return np.where(x0 > 1.5, 0.0, -np.inf)

    r_cut = calib.surrogate_smc_calib(
        cutoff_inf_ll,
        p4,
        fresh_loglik_fn=lambda p: cutoff_inf_ll(p),
        n_smc_anc=24,
        p_smc_steps=4,
        smc_max_evals=600,
        n_active_waves=3,
        active_batch=64,
        n_groups=4,
        chains_per_group=8,
        ram_sweeps=800,
        ram_burn=200,
        n_verify=48,
        n_post=400,
        seed=29,
    )
    frac_oob = float(np.mean(r_cut["posterior_draws"]["x0"] <= 1.5))
    # Either the basin-scaled cliff classifier shuts down leakage OR verifier-visible fidelity_status flags it!
    assert frac_oob < 0.15 or r_cut["surrogate_audit"]["fidelity_status"] in ("verified_warn", "verified_failed"), (
        frac_oob,
        r_cut["surrogate_audit"],
    )


def test_unbiased_gp_subsampling_eliminates_winners_curse() -> None:
    """P1 regression: _Matern52GP subsampling must not condition on noisy y (zero Winner's Curse upward bias)."""
    rng = np.random.default_rng(101)
    n, d = 2000, 6
    Z = rng.normal(0.0, 0.8, size=(n, d))
    y_true = -0.5 * np.sum(Z * Z, axis=1)
    y_noisy = y_true + rng.normal(0.0, 3.0, size=n)
    gp = calib_samplers._Matern52GP(Z, y_noisy, max_fit_n=800, rng=rng)
    pred = gp.predict(Z[:400])
    bias = float(np.mean(pred - y_true[:400]))
    assert abs(bias) < 0.6, f"GP subsampling upward bias too large: {bias:+.3f}"


def test_edge_cases_sparse_errstate_budgets_deadlines_and_validation() -> None:
    """Verify errstate(invalid=raise), zero-sweep fallback, burn-in purity, deadlines, JSON safety, and validation."""
    from v3._verifier.common import _validate_json_safe_tree

    priors = [calib.PriorSpec("a", "uniform", 0.0, 1.0), calib.PriorSpec("b", "normal", 0.0, 1.0)]

    # 1. Sparse support under strict np.errstate(invalid='raise') must emit zero NaN/Inf arithmetic exceptions
    sparse_fn = lambda p: np.where((p["a"] > 0.72) & (p["b"] > 0.5), -2.0 * (p["a"] - 0.85) ** 2 - (p["b"] - 1.0) ** 2, -np.inf)
    with np.errstate(invalid="raise"):
        r_sp = calib.waste_free_smc_mcmc(
            sparse_fn,
            priors,
            n_clouds=2,
            n_smc_anc=8,
            p_smc_steps=4,
            n_chains_per_cloud=6,
            total_eval_budget=600,
            warmup_sweeps=6,
            n_post=60,
            seed=19,
        )
    assert r_sp["degenerate"] is False and r_sp["n_post"] == 60

    # 2. All -inf -> clean degenerate result for both samplers
    inf_fn = lambda p: np.full(len(p["a"]), -np.inf, dtype=float)
    d_wf = calib.waste_free_smc_mcmc(inf_fn, priors, n_clouds=2, n_smc_anc=6, p_smc_steps=2, total_eval_budget=120, seed=5)
    assert d_wf["degenerate"] is True and d_wf["ess"] == 0.0 and d_wf["n_post"] == 0
    d_s = calib.surrogate_smc_calib(inf_fn, priors, n_smc_anc=8, p_smc_steps=2, smc_max_evals=80, n_active_waves=1, active_batch=16, seed=5)
    assert d_s["degenerate"] is True and d_s["surrogate_approximation"] is True and d_s["ess"] == 0.0

    # 3. Exact 0-sweep Phase-1 SMC fallback (total_eval_budget == nc_clouds * N_cloud = 24)
    quad_fn = lambda p: -2.0 * (p["a"] - 0.6) ** 2 - 0.5 * (p["b"] + 0.5) ** 2
    r_fb = calib.waste_free_smc_mcmc(
        quad_fn, priors, n_clouds=2, n_smc_anc=6, p_smc_steps=2, n_chains_per_cloud=6,
        total_eval_budget=24, smc_max_eval_frac=0.95, n_post=30, seed=7,
    )
    assert r_fb["degenerate"] is False
    assert r_fb["n_lik_evals"] == 24
    assert r_fb["mcmc_telemetry"]["p2_sweeps"] == 0
    assert r_fb["stopped_reason"] == "smc_incomplete"

    # 4. Short Phase-2 run must NEVER retain adaptive warmup sweeps (burn_sweeps == eff_w_sw)
    r_short = calib.waste_free_smc_mcmc(
        quad_fn, priors, n_clouds=2, n_smc_anc=6, p_smc_steps=2, n_chains_per_cloud=6,
        total_eval_budget=320, warmup_sweeps=12, n_post=40, seed=13,
    )
    assert r_short["mcmc_telemetry"]["burn_sweeps"] <= r_short["mcmc_telemetry"]["p2_sweeps"] // 3

    # 5. Passing identical callable for fresh_loglik_fn MUST report independent_fresh_seed=False
    flat_fn = lambda p: np.full(len(p["a"]), -3.0, dtype=float)
    r_same = calib.surrogate_smc_calib(
        flat_fn, priors, fresh_loglik_fn=flat_fn,
        n_smc_anc=8, p_smc_steps=2, smc_max_evals=64, n_active_waves=0,
        n_groups=2, chains_per_group=6, ram_sweeps=120, ram_burn=40, n_verify=16, n_post=50, seed=9,
    )
    assert r_same["surrogate_audit"]["independent_fresh_seed"] is False
    # Strict JSON safety check on surrogate_audit and active_waves_history
    assert _validate_json_safe_tree(r_same["surrogate_audit"]) == []

    # 6. All-inf fresh verifier -> degenerate=True + verified_failed
    r_dead_ver = calib.surrogate_smc_calib(
        flat_fn, priors, fresh_loglik_fn=inf_fn,
        n_smc_anc=8, p_smc_steps=2, smc_max_evals=64, n_active_waves=0,
        n_groups=2, chains_per_group=6, ram_sweeps=120, ram_burn=40, n_verify=16, n_post=50, seed=9,
    )
    assert r_dead_ver["degenerate"] is True
    assert r_dead_ver["surrogate_audit"]["fidelity_status"] == "verified_failed"
    assert r_dead_ver["surrogate_audit"]["debias_ess_frac"] == 0.0
    assert _validate_json_safe_tree(r_dead_ver["surrogate_audit"]) == []

    # 7. Tiny max_wall_s must trigger deadline handling cleanly (not silent "completed")
    r_wall_to = calib.surrogate_smc_calib(
        flat_fn, priors, n_smc_anc=8, p_smc_steps=2, smc_max_evals=64, n_active_waves=0,
        n_groups=2, chains_per_group=6, ram_sweeps=120, ram_burn=40, n_verify=16, n_post=50, max_wall_s=1e-7, seed=9,
    )
    assert r_wall_to["stopped_reason"] != "completed"

    # 8. Determinism on identical seed
    r1 = calib.waste_free_smc_mcmc(quad_fn, priors, n_clouds=2, n_smc_anc=6, p_smc_steps=2, n_chains_per_cloud=6, total_eval_budget=360, n_post=50, seed=123)
    r2 = calib.waste_free_smc_mcmc(quad_fn, priors, n_clouds=2, n_smc_anc=6, p_smc_steps=2, n_chains_per_cloud=6, total_eval_budget=360, n_post=50, seed=123)
    assert np.allclose(r1["posterior_draws"]["a"], r2["posterior_draws"]["a"])
    assert r1["ess"] == r2["ess"] and r1["rhat_max"] == r2["rhat_max"]

    # 9. Duplicate points in _Matern52GP and _CliffClassifier must not raise LinAlgError
    Z_dup = np.vstack([np.zeros((15, 2)), np.ones((15, 2))])
    y_dup = np.concatenate([np.zeros(15), np.full(15, -5.0)])
    gp = calib_samplers._Matern52GP(Z_dup, y_dup, rng=np.random.default_rng(1))
    m_p, sd_p = gp.predict(np.array([[0.0, 0.0], [1.0, 1.0]]), return_sd=True)
    assert np.all(np.isfinite(m_p)) and np.all(np.isfinite(sd_p))
    clf = calib_samplers._CliffClassifier(Z_dup, y_dup > -2.0, center=np.zeros(2), scale=np.ones(2), rng=np.random.default_rng(1))
    assert np.all(np.isfinite(clf.log_valid_prob(np.array([[0.0, 0.0], [1.0, 1.0]]))))

    # 10. Validation errors
    with pytest.raises(ValueError):
        calib.waste_free_smc_mcmc(quad_fn, [])
    with pytest.raises(ValueError):
        calib.surrogate_smc_calib(quad_fn, [])
    with pytest.raises(ValueError):
        calib.waste_free_smc_mcmc(quad_fn, priors, n_clouds=1)
    with pytest.raises(ValueError):
        calib.waste_free_smc_mcmc(quad_fn, priors, n_clouds=2, n_smc_anc=8, p_smc_steps=4, total_eval_budget=10)
    with pytest.raises(ValueError):
        calib.surrogate_smc_calib(quad_fn, priors, max_gp_fit_n=0)
    with pytest.raises(ValueError):
        calib.surrogate_smc_calib(quad_fn, priors, fresh_loglik_fn_spec="m::f", run_dir=None)
    with pytest.raises(ValueError):
        calib.surrogate_smc_calib(quad_fn, priors, max_wall_s=0.0)


def test_verifier_enforces_surrogate_fidelity_and_clean_convergence() -> None:
    """P0 regression: verifier must pass verified_ok surrogates and HARD-BLOCK unverified or failed surrogates."""
    from v3._verifier.calibration import _audit_convergence_and_prelock

    priors = [calib.PriorSpec("x", "normal", 0.0, 2.0)]
    ll_fn = lambda p: -0.5 * ((p["x"] - 1.0) / 0.4) ** 2
    fresh_fn = lambda p: -0.5 * ((p["x"] - 1.0) / 0.4) ** 2

    # 1. Clean verified_ok surrogate + exact WF-SMC pass with zero hard failures and zero warnings
    r_wf = calib.waste_free_smc_mcmc(
        ll_fn, priors, n_clouds=2, n_smc_anc=8, p_smc_steps=4, n_chains_per_cloud=8,
        total_eval_budget=1400, warmup_sweeps=8, n_post=100, seed=42,
    )
    r_surr = calib.surrogate_smc_calib(
        ll_fn, priors, fresh_loglik_fn=fresh_fn, n_smc_anc=8, p_smc_steps=2, smc_max_evals=80,
        n_active_waves=1, active_batch=16, n_groups=4, chains_per_group=8,
        ram_sweeps=800, ram_burn=200, n_verify=32, n_post=100, seed=42,
    )
    for meth_name, res in (("waste_free_smc_mcmc", r_wf), ("surrogate_smc_calib", r_surr)):
        cal_payload = {
            "method": meth_name,
            "sampler": {k: v for k, v in res.items() if k not in ("posterior_draws", "prior_draws", "all_draws", "weights")},
        }
        hard: list[str] = []
        warn: list[str] = []
        metrics: dict = {}
        _audit_convergence_and_prelock(cal_payload, hard, warn, metrics, stage="cal", is_deep=False)
        assert hard == [], f"{meth_name} unexpected hard failures: {hard}"
        assert metrics["posterior_ess"] == res["ess"]
        assert metrics["posterior_rhat"] == res["rhat_max"]

    # 2. Unverified surrogate (n_verify=0) MUST HARD-FAIL with SURROGATE_FIDELITY
    r_unver = calib.surrogate_smc_calib(
        ll_fn, priors, n_smc_anc=8, p_smc_steps=2, smc_max_evals=80, n_active_waves=0,
        n_groups=4, chains_per_group=8, ram_sweeps=400, ram_burn=100, n_verify=0, n_post=100, seed=42,
    )
    assert r_unver["surrogate_audit"]["fidelity_status"] == "unverified"
    hard_u, warn_u, met_u = [], [], {}
    _audit_convergence_and_prelock(
        {"method": "surrogate_smc_calib", "sampler": {k: v for k, v in r_unver.items() if k not in ("posterior_draws", "prior_draws", "all_draws", "weights")}},
        hard_u, warn_u, met_u, stage="cal", is_deep=True,
    )
    assert any("SURROGATE_FIDELITY" in h for h in hard_u), hard_u
    assert met_u["surrogate_fidelity_status"] == "unverified"

    # 3. High-blowup surrogate (67% blowup like Codex P0) MUST HARD-FAIL even if ESS=1200, R-hat=1.005
    bad_payload = {
        "method": "surrogate_smc_calib",
        "sampler": {
            "surrogate_approximation": True,
            "ess": 1200.0,
            "rhat_max": 1.005,
            "surrogate_audit": {
                "n_verified": 64,
                "independent_fresh_seed": True,
                "true_blowup_pct": 67.19,
                "fidelity_status": "verified_failed",
                "surrogate_warning": "severe verification blowup rate (67.2% > 20%)",
            },
        },
    }
    hard_b, warn_b, met_b = [], [], {}
    _audit_convergence_and_prelock(bad_payload, hard_b, warn_b, met_b, stage="cal", is_deep=True)
    assert any("SURROGATE_FIDELITY" in h for h in hard_b), hard_b
    assert met_b["surrogate_fidelity_status"] == "verified_failed"

    # 4. Missing surrogate_audit when surrogate_approximation=True MUST HARD-FAIL
    hard_m, warn_m, met_m = [], [], {}
    _audit_convergence_and_prelock(
        {"method": "surrogate_smc_calib", "sampler": {"surrogate_approximation": True, "ess": 900.0, "rhat_max": 1.01}},
        hard_m, warn_m, met_m, stage="cal", is_deep=False,
    )
    assert any("SURROGATE_FIDELITY" in h for h in hard_m), hard_m


def test_ast310_zero_domain_literals_and_cowork_bundling(tmp_path: Path) -> None:
    """Verify Python 3.10 AST compatibility, zero domain literals, and automatic Cowork bundling."""
    for rel in (
        "v3/lib/calib_samplers.py",
        "v3/lib/calib.py",
        "v3/lib/__init__.py",
        "v3/prompts/templates.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/common.py",
        "v3/orchestrator.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))

    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    src_cs = (REPO_ROOT / "v3/lib/calib_samplers.py").read_text(encoding="utf-8")
    m = forbidden.search(src_cs)
    assert m is None, f"Forbidden domain literal {m.group(0)!r} in v3/lib/calib_samplers.py"

    from scripts import build_cowork_plugin

    info = build_cowork_plugin.build_plugin(tmp_path / "dist", include_mcp_bridge=False)
    with zipfile.ZipFile(info["plugin_file"]) as zf:
        names = set(zf.namelist())
    assert "skills/policy-modeling/scripts/v3/lib/calib_samplers.py" in names


def test_burst_compute_dispatches_and_aggregates_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked burst_map backend verifies auto-sized chunking triggers burst dispatch and aggregates telemetry."""
    mod_dir = tmp_path / "model"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "sim.py").write_text(
        "import numpy as np\n"
        "def eval_train(ch):\n"
        "    xs = np.asarray(ch['x'], dtype=float)\n"
        "    return (-0.5 * ((xs - 0.5) / 0.5) ** 2).tolist()\n"
        "def eval_fresh(ch):\n"
        "    xs = np.asarray(ch['x'], dtype=float)\n"
        "    return (-0.5 * ((xs - 0.5) / 0.5) ** 2).tolist()\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MA_COMPUTE_SCHEDULER", "tcp://127.0.0.1:8786")
    dispatches: list[tuple[str, int, str]] = []

    class _FakeCompute:
        @staticmethod
        def map_fn(run_path: str, fn_spec: str, items: list[dict], **kwargs: object) -> tuple[list[dict], dict]:
            dispatches.append((fn_spec, len(items) + 1, str(kwargs.get("purpose") or "")))
            rows = []
            for i, ch in enumerate(items):
                xs = np.asarray(ch["x"], dtype=float)
                rows.append({"i": i, "ok": True, "result": (-0.5 * ((xs - 0.5) / 0.5) ** 2).tolist()})
            return rows, {"backend": "mock_dask", "n_chunks": len(items) + 1}

    priors = [calib.PriorSpec("x", "normal", 0.0, 2.0)]
    r_wf = calib.waste_free_smc_mcmc(
        None,
        priors,
        n_clouds=2,
        n_smc_anc=8,
        p_smc_steps=2,
        n_chains_per_cloud=8,
        total_eval_budget=160,
        warmup_sweeps=4,
        n_post=50,
        seed=5,
        loglik_fn_spec="model/sim.py::eval_train",
        run_dir=tmp_path,
        compute_mode="auto",
        cpu_seconds_threshold=0.0,
        _compute_module=_FakeCompute,
    )
    assert r_wf["degenerate"] is False
    assert isinstance(r_wf["compute_telemetry"], dict)
    assert r_wf["compute_telemetry"]["n_dispatches"] >= 3
    assert len(dispatches) >= 3 and all(n_ch >= 4 for _, n_ch, _ in dispatches), dispatches

    dispatches.clear()
    r_surr = calib.surrogate_smc_calib(
        None,
        priors,
        n_smc_anc=8,
        p_smc_steps=2,
        smc_max_evals=64,
        n_active_waves=1,
        active_batch=16,
        n_groups=2,
        chains_per_group=6,
        ram_sweeps=150,
        ram_burn=40,
        n_verify=16,
        n_post=50,
        seed=5,
        loglik_fn_spec="model/sim.py::eval_train",
        fresh_loglik_fn_spec="model/sim.py::eval_fresh",
        run_dir=tmp_path,
        compute_mode="auto",
        cpu_seconds_threshold=0.0,
        _compute_module=_FakeCompute,
    )
    assert r_surr["degenerate"] is False
    assert r_surr["surrogate_audit"]["independent_fresh_seed"] is True
    assert any(spec == "model/sim.py::eval_fresh" for spec, _, _ in dispatches), dispatches
    assert all(n_ch >= 4 for _, n_ch, _ in dispatches), dispatches

