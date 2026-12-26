"""Zone-B domain-free State-Space Particle Filter and Pseudo-Marginal calibration bridge.

Complements `v3.lib.calib.run_smc_likelihood` with:
  - `bootstrap_particle_filter`: fast vectorized bootstrap particle filter supporting
    multi-origin filtered state extraction (e.g., rolling + holdout origins in one pass),
    missing-observation pass-through with exact survival-mass accounting, pre-permuted
    systematic resampling, and independent one-step-ahead predictive sampling.
  - `make_pf_loglik_batch`: drop-in batched `loglik_fn(theta_dict) -> np.ndarray` ready for
    `de_mcmc_ensemble` and `waste_free_smc_mcmc`, with thread-safe full-entropy SeedSequence
    streams for shared-CRN or unbiased per-eval pseudo-marginal log-mean-exp variance reduction.
  - `make_pf_loglik_1d`: drop-in scalar `log_lik_fn(theta_1d) -> float` directly compatible
    with `emulator_proposal_imh`.
  - `pf_loglik_variance_diagnostic`: measures log-likelihood Monte Carlo SD across a grid of
    particle counts so builders pick the cheapest particle count with `sd(ll) <= 1.2`.

Imports only stdlib + numpy + scipy (Layer 1, zero Zone-A imports, zero domain literals).
"""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp

__all__ = [
    "bootstrap_particle_filter",
    "make_pf_loglik_1d",
    "make_pf_loglik_batch",
    "pf_loglik_variance_diagnostic",
]


def _is_missing_obs(obs: Any) -> bool:
    if obs is None:
        return True
    if isinstance(obs, (float, np.floating)):
        return bool(math.isnan(float(obs)))
    arr = np.asarray(obs)
    if arr.size == 0:
        return True
    if np.issubdtype(arr.dtype, np.floating):
        return bool(np.all(np.isnan(arr)))
    return False


def _log_normalize(log_w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    fin = np.isfinite(log_w)
    if not np.any(fin):
        n = log_w.size
        return -float("inf"), np.full(n, -np.inf, dtype=float), np.zeros(n, dtype=float), 0.0
    m = float(np.max(log_w[fin]))
    shifted = np.where(fin, np.exp(log_w - m), 0.0)
    s = float(np.sum(shifted))
    if not (math.isfinite(s) and s > 0.0):
        n = log_w.size
        return -float("inf"), np.full(n, -np.inf, dtype=float), np.zeros(n, dtype=float), 0.0
    lse = m + math.log(s)
    w = shifted / s
    ess = 1.0 / max(float(np.sum(w * w)), 1e-300)
    return lse, log_w - lse, w, ess


def _systematic_resample_indices(w: np.ndarray, n_out: int, rng: np.random.Generator) -> np.ndarray:
    n_in = w.size
    perm = rng.permutation(n_in)
    w_ord = w[perm]
    w_sum = float(np.sum(w_ord))
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        return rng.integers(0, n_in, size=n_out)
    cdf = np.cumsum(w_ord / w_sum)
    cdf[-1] = 1.0
    u = (rng.random() + np.arange(n_out, dtype=float)) / float(n_out)
    pick = np.minimum(np.searchsorted(cdf, u, side="right"), n_in - 1)
    return perm[pick]


def _make_rng(seed: int | np.random.SeedSequence | np.random.Generator) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def bootstrap_particle_filter(
    init_fn: Callable[[int, np.random.Generator], np.ndarray],
    step_fn: Callable[[np.ndarray, int, np.random.Generator], np.ndarray],
    obs_loglik_fn: Callable[[np.ndarray, Any, int], np.ndarray],
    observations: Sequence[Any] | np.ndarray,
    *,
    n_particles: int = 256,
    ess_resample_frac: float = 0.5,
    seed: int | np.random.SeedSequence | np.random.Generator = 0,
    extract_origins: Sequence[int] = (),
    return_one_step_pred: bool = False,
    obs_pred_fn: Callable[[np.ndarray, int, np.random.Generator], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Vectorized bootstrap particle filter with multi-origin state capture.

    Parameters
    ----------
    init_fn(n_particles, rng) -> ndarray of shape (n_particles, *state_shape)
    step_fn(particles, t, rng) -> ndarray of shape (n_particles, *state_shape)
        Advances latent particles from step t-1 to step t (t in 0..T-1).
    obs_loglik_fn(particles, obs_t, t) -> ndarray of shape (n_particles,)
        Log observation density log p(obs_t | particles_t) for each particle.
    observations : sequence of length T (None or all-NaN entries skip obs weighting while
        still accounting for survival mass if any particle diverges to non-finite).
    extract_origins : 0-based step indices t where post-conditioning (particles, weights)
        are captured for exact forecast initialization.
    obs_pred_fn(particles, t, rng) -> ndarray of shape (n_particles,)
        Optional one-step-ahead observation sampler evaluated on freshly resampled
        pre-update particles (ensuring independent observation draws even at low ESS).
    """
    n_p = int(n_particles)
    ess_frac = float(ess_resample_frac)
    if n_p < 2:
        raise ValueError(f"bootstrap_particle_filter requires n_particles >= 2, got {n_p}")
    if not (math.isfinite(ess_frac) and 0.0 <= ess_frac <= 1.0):
        raise ValueError(f"ess_resample_frac must lie in [0, 1], got {ess_frac}")
    if return_one_step_pred and obs_pred_fn is None:
        raise ValueError("return_one_step_pred=True requires obs_pred_fn")

    rng = _make_rng(seed)
    n_steps = len(observations)
    origin_set = {int(idx) for idx in extract_origins}

    particles = np.asarray(init_fn(n_p, rng), dtype=float).copy()
    if particles.ndim == 0 or particles.shape[0] != n_p:
        raise ValueError(f"init_fn must return shape ({n_p}, ...), got {particles.shape}")
    s_shape = particles.shape[1:]

    if n_steps == 0:
        return {
            "loglik": 0.0,
            "n_steps": 0,
            "n_particles": n_p,
            "min_ess": float(n_p),
            "mean_ess": float(n_p),
            "ess_history": np.empty(0, dtype=float),
            "resample_count": 0,
            "collapsed": False,
            "filtered_mean": np.empty((0, *s_shape), dtype=float),
            "origin_states": {},
            "one_step_pred": np.empty((0, n_p), dtype=float) if return_one_step_pred else None,
        }

    log_w = np.full(n_p, -math.log(n_p), dtype=float)
    w = np.full(n_p, 1.0 / n_p, dtype=float)
    ess_hist = np.full(n_steps, float(n_p), dtype=float)
    f_mean = np.full((n_steps, *s_shape), np.nan, dtype=float)
    pred_hist = np.full((n_steps, n_p), np.nan, dtype=float) if return_one_step_pred else None
    origin_states: dict[int, dict[str, np.ndarray]] = {}

    total_ll = 0.0
    resamples = 0
    collapsed = False
    thresh = ess_frac * float(n_p)

    for t in range(n_steps):
        particles = np.asarray(step_fn(particles, t, rng), dtype=float)
        if particles.shape != (n_p, *s_shape):
            raise ValueError(f"step_fn returned shape {particles.shape}, expected {(n_p, *s_shape)}")
        fin_p = np.all(np.isfinite(particles.reshape(n_p, -1)), axis=1)

        if return_one_step_pred and obs_pred_fn is not None and pred_hist is not None:
            # Resample pre-update finite particles FIRST, then draw fresh observation noise per sample
            w_pre = np.where(fin_p & (w > 0.0), w, 0.0)
            if float(np.sum(w_pre)) > 0.0:
                pred_idx = _systematic_resample_indices(w_pre, n_p, rng)
                pred_vals = np.asarray(obs_pred_fn(particles[pred_idx], t, rng), dtype=float).ravel()
                if pred_vals.shape != (n_p,):
                    raise ValueError(f"obs_pred_fn returned shape {pred_vals.shape}, expected ({n_p},)")
                pred_hist[t] = pred_vals

        obs_t = observations[t]
        if not _is_missing_obs(obs_t):
            inc_ll = np.asarray(obs_loglik_fn(particles, obs_t, t), dtype=float).ravel()
            if inc_ll.shape != (n_p,):
                raise ValueError(f"obs_loglik_fn returned shape {inc_ll.shape}, expected ({n_p},)")
            safe_ll = np.where(fin_p & np.isfinite(inc_ll), inc_ll, -np.inf)
            step_lse, log_w, w, ess_t = _log_normalize(log_w + safe_ll)
            if not math.isfinite(step_lse):
                total_ll = -float("inf")
                collapsed = True
                ess_hist[t:] = 0.0
                break
            total_ll += step_lse
            ess_hist[t] = ess_t
        else:
            if not np.any(fin_p):
                total_ll = -float("inf")
                collapsed = True
                ess_hist[t:] = 0.0
                break
            if not np.all(fin_p):
                # Account for lost probability mass of diverged/non-finite particles
                step_lse, log_w, w, ess_t = _log_normalize(np.where(fin_p, log_w, -np.inf))
                if not math.isfinite(step_lse):
                    total_ll = -float("inf")
                    collapsed = True
                    ess_hist[t:] = 0.0
                    break
                total_ll += step_lse
                ess_hist[t] = ess_t
            else:
                ess_t = 1.0 / max(float(np.sum(w * w)), 1e-300)
                ess_hist[t] = ess_t

        alive = (w > 0.0) & fin_p
        if not np.any(alive):
            total_ll = -float("inf")
            collapsed = True
            ess_hist[t:] = 0.0
            break

        w_norm = np.where(alive, w, 0.0)
        w_norm /= float(np.sum(w_norm))
        # Slice strictly over surviving finite particles to prevent 0.0 * NaN contamination
        f_mean[t] = np.tensordot(w_norm[alive], particles[alive], axes=(0, 0))

        if t in origin_set:
            origin_states[t] = {
                "particles": particles.copy(),
                "weights": w_norm.copy(),
            }

        if ess_t < thresh and t < n_steps - 1:
            idx = _systematic_resample_indices(w_norm, n_p, rng)
            particles = particles[idx].copy()
            log_w.fill(-math.log(n_p))
            w.fill(1.0 / n_p)
            resamples += 1

    return {
        "loglik": float(total_ll),
        "n_steps": int(n_steps),
        "n_particles": n_p,
        "min_ess": float(np.min(ess_hist)),
        "mean_ess": float(np.mean(ess_hist)),
        "ess_history": ess_hist,
        "resample_count": int(resamples),
        "collapsed": collapsed,
        "filtered_mean": f_mean,
        "origin_states": origin_states,
        "one_step_pred": pred_hist,
    }


def _validate_pf_params(n_particles: int, n_pf_reps: int, ess_resample_frac: float, crn_mode: str) -> tuple[int, int, float, str]:
    n_p = int(n_particles)
    reps = int(n_pf_reps)
    ess_f = float(ess_resample_frac)
    mode = str(crn_mode).strip().lower()
    if n_p < 2:
        raise ValueError(f"n_particles must be >= 2, got {n_p}")
    if reps < 1:
        raise ValueError(f"n_pf_reps must be >= 1, got {reps}")
    if not (math.isfinite(ess_f) and 0.0 <= ess_f <= 1.0):
        raise ValueError(f"ess_resample_frac must lie in [0, 1], got {ess_f}")
    if mode not in ("shared", "per_eval"):
        raise ValueError(f"crn_mode must be 'shared' or 'per_eval', got {crn_mode!r}")
    return n_p, reps, ess_f, mode


def _eval_single_theta_pf(
    theta_single: dict[str, float],
    build_fns_for_theta: Callable[[dict[str, float]], tuple[Callable, Callable, Callable]],
    observations: Sequence[Any] | np.ndarray,
    *,
    n_particles: int,
    n_pf_reps: int,
    ess_resample_frac: float,
    seed_seqs: Sequence[np.random.SeedSequence],
) -> float:
    init_fn, step_fn, obs_loglik_fn = build_fns_for_theta(theta_single)
    lls = np.empty(n_pf_reps, dtype=float)
    for k in range(n_pf_reps):
        res = bootstrap_particle_filter(
            init_fn,
            step_fn,
            obs_loglik_fn,
            observations,
            n_particles=n_particles,
            ess_resample_frac=ess_resample_frac,
            seed=seed_seqs[k],
        )
        lls[k] = float(res["loglik"])
    fin = lls[np.isfinite(lls)]
    if fin.size == 0:
        return -float("inf")
    # Average likelihood in probability space (unbiased exp(loglik) estimator; collapsed reps contribute 0)
    return float(logsumexp(fin) - math.log(float(n_pf_reps)))


def make_pf_loglik_batch(
    build_fns_for_theta: Callable[[dict[str, float]], tuple[Callable, Callable, Callable]],
    observations: Sequence[Any] | np.ndarray,
    *,
    n_particles: int = 256,
    n_pf_reps: int = 1,
    crn_mode: str = "shared",
    ess_resample_frac: float = 0.5,
    seed: int = 0,
    workers: int = 1,
) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    """Build a vectorized batch loglik_fn(theta_dict) -> (B,) ndarray for Zone-B samplers.

    Compatible with `de_mcmc_ensemble`, `waste_free_smc_mcmc`, and `surrogate_smc_calib`.
    For `emulator_proposal_imh` (which expects a 1D vector callable), use `make_pf_loglik_1d`.
    """
    n_p, reps, ess_f, mode = _validate_pf_params(n_particles, n_pf_reps, ess_resample_frac, crn_mode)
    n_w = max(1, int(workers))
    base_ss = np.random.SeedSequence(int(seed))
    shared_seqs = tuple(base_ss.spawn(reps))
    counter_lock = threading.Lock()
    call_counter = [0]

    def _batch_loglik(theta_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        if not isinstance(theta_dict, Mapping) or not theta_dict:
            raise ValueError("theta_dict must be a non-empty mapping of {param: 1D ndarray}")
        keys = list(theta_dict.keys())
        cols = {k: np.asarray(theta_dict[k], dtype=float).ravel() for k in keys}
        n_batch = int(next(iter(cols.values())).size)
        if any(arr.size != n_batch for arr in cols.values()):
            raise ValueError("All arrays in theta_dict must have identical batch length")
        if n_batch == 0:
            return np.empty(0, dtype=float)

        theta_rows = [{k: float(cols[k][i]) for k in keys} for i in range(n_batch)]
        if mode == "shared":
            seqs_per_row: list[Sequence[np.random.SeedSequence]] = [shared_seqs for _ in range(n_batch)]
        else:
            with counter_lock:
                call_idx = call_counter[0]
                call_counter[0] += 1
            call_ss = np.random.SeedSequence([int(seed), call_idx])
            seqs_per_row = [tuple(rc.spawn(reps)) for rc in call_ss.spawn(n_batch)]

        def _run_one(idx: int) -> float:
            return _eval_single_theta_pf(
                theta_rows[idx],
                build_fns_for_theta,
                observations,
                n_particles=n_p,
                n_pf_reps=reps,
                ess_resample_frac=ess_f,
                seed_seqs=seqs_per_row[idx],
            )

        if n_w > 1 and n_batch > 1:
            with ThreadPoolExecutor(max_workers=min(n_w, n_batch)) as pool:
                vals = list(pool.map(_run_one, range(n_batch)))
            return np.asarray(vals, dtype=float)
        return np.asarray([_run_one(i) for i in range(n_batch)], dtype=float)

    return _batch_loglik


def make_pf_loglik_1d(
    build_fns_for_theta: Callable[[dict[str, float]], tuple[Callable, Callable, Callable]],
    param_names: Sequence[str],
    observations: Sequence[Any] | np.ndarray,
    *,
    n_particles: int = 256,
    n_pf_reps: int = 1,
    crn_mode: str = "shared",
    ess_resample_frac: float = 0.5,
    seed: int = 0,
) -> Callable[[np.ndarray], float]:
    """Build a 1D-vector scalar `log_lik_fn(theta_1d) -> float` compatible with `emulator_proposal_imh`."""
    names = tuple(str(n) for n in param_names)
    if not names:
        raise ValueError("param_names must be non-empty")
    batch_fn = make_pf_loglik_batch(
        build_fns_for_theta,
        observations,
        n_particles=n_particles,
        n_pf_reps=n_pf_reps,
        crn_mode=crn_mode,
        ess_resample_frac=ess_resample_frac,
        seed=seed,
        workers=1,
    )

    def _scalar_loglik(theta_vec: np.ndarray) -> float:
        arr = np.asarray(theta_vec, dtype=float).ravel()
        if arr.size != len(names):
            raise ValueError(f"Expected parameter vector of length {len(names)}, got {arr.size}")
        th_dict = {names[i]: np.array([arr[i]], dtype=float) for i in range(len(names))}
        return float(batch_fn(th_dict)[0])

    return _scalar_loglik


def pf_loglik_variance_diagnostic(
    build_fns_for_theta: Callable[[dict[str, float]], tuple[Callable, Callable, Callable]],
    theta_point: Mapping[str, float],
    observations: Sequence[Any] | np.ndarray,
    *,
    n_particles_grid: Sequence[int] = (64, 128, 256),
    n_reps: int = 16,
    ess_resample_frac: float = 0.5,
    seed: int = 0,
    target_sd: float = 1.2,
) -> dict[str, Any]:
    """Measure particle-filter log-likelihood Monte Carlo SD across particle counts.

    Helps builders choose the smallest particle count meeting the Pitt et al. (2012) /
    Doucet et al. (2015) pseudo-marginal efficiency guideline (`sd(loglik) <= target_sd`).
    """
    reps = max(2, int(n_reps))
    theta_f = {str(k): float(v) for k, v in theta_point.items()}
    init_fn, step_fn, obs_loglik_fn = build_fns_for_theta(theta_f)
    base_ss = np.random.SeedSequence(int(seed))
    grid_rows: list[dict[str, Any]] = []
    recommended: int | None = None

    for n_p_raw in n_particles_grid:
        n_p = max(2, int(n_p_raw))
        rep_seqs = base_ss.spawn(reps)
        lls: list[float] = []
        min_esses: list[float] = []
        mean_esses: list[float] = []
        n_collapsed = 0
        t0 = time.monotonic()
        for rs in rep_seqs:
            r = bootstrap_particle_filter(
                init_fn,
                step_fn,
                obs_loglik_fn,
                observations,
                n_particles=n_p,
                ess_resample_frac=ess_resample_frac,
                seed=rs,
            )
            if r["collapsed"] or not math.isfinite(r["loglik"]):
                n_collapsed += 1
            else:
                lls.append(float(r["loglik"]))
            min_esses.append(float(r["min_ess"]))
            mean_esses.append(float(r["mean_ess"]))
        wall_ms = 1000.0 * (time.monotonic() - t0) / float(reps)
        sd_ll = float(np.std(lls, ddof=1)) if len(lls) >= 2 else float("inf")
        mean_ll = float(np.mean(lls)) if lls else -float("inf")
        ok = (n_collapsed == 0) and math.isfinite(sd_ll) and (sd_ll <= float(target_sd))
        if ok and recommended is None:
            recommended = n_p
        grid_rows.append({
            "n_particles": n_p,
            "n_reps": reps,
            "n_collapsed": int(n_collapsed),
            "mean_loglik": round(mean_ll, 4) if math.isfinite(mean_ll) else None,
            "sd_loglik": round(sd_ll, 4) if math.isfinite(sd_ll) else None,
            "min_ess_median": round(float(np.median(min_esses)), 2),
            "mean_ess_median": round(float(np.median(mean_esses)), 2),
            "wall_ms_per_eval": round(wall_ms, 2),
            "meets_target_sd": bool(ok),
        })

    return {
        "target_sd": float(target_sd),
        "recommended_n_particles": recommended,
        "grid": grid_rows,
    }
