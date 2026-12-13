"""Disease-agnostic vectorized Bayesian calibration, identifiability diagnostics, and holdout scoring.

Reusable NumPy/SciPy primitives for modeling-agentic v3:
  - PriorSpec: exact truncated inverse-CDF sampling & normalized logpdf (zero boundary point masses)
  - amis_imis: vectorized Adaptive Mixture Importance Sampling (ESS, Pareto k-hat, split-batch R-hat)
  - laplace_map_init: optional multi-start MAP optimizer for harder posteriors
  - identifiability_report: prior-to-posterior variance contraction (1 - Var_post/Var_prior),
    boundary-mass checks, obs-per-parameter parsimony ratio, and explicit prior_dominated flagging
  - score_holdout: zero-leakage pooled & per-stream WAPE/MAPE/RMSE/bias/coverage/trend vs naive baselines
  - ratio_persistence_baseline: conditional ratio-persistence comparator for index-forced time series
"""
from __future__ import annotations

import concurrent.futures
import csv
import math
import multiprocessing
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class PriorSpec:
    """Truncated prior specification with exact inverse-CDF sampling and matching normalized logpdf.

    Parameterization:
      - uniform:   a=lo, b=hi
      - normal:    a=mean, b=sd, optional truncation [lo, hi]
      - lognormal: a=median (exp(mu)), b=sigma_log, optional truncation [lo, hi]
      - beta:      a=alpha, b=beta, optional truncation [lo, hi] within [0, 1]
      - gamma:     a=mean, b=cv (sd / mean), optional truncation [lo, hi] within [0, inf)
    """

    name: str
    dist: str  # "uniform", "normal", "lognormal", "beta", "gamma"
    a: float
    b: float
    lo: float | None = None
    hi: float | None = None
    source: str = ""

    def _bounds(self) -> tuple[float, float]:
        if self.dist == "uniform":
            lo = self.a if self.lo is None else max(self.a, self.lo)
            hi = self.b if self.hi is None else min(self.b, self.hi)
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError(f"Uniform prior {self.name} requires finite lo < hi, got [{lo}, {hi}]")
            return (lo, hi)
        if self.dist == "beta":
            lo = 0.0 if self.lo is None else max(0.0, self.lo)
            hi = 1.0 if self.hi is None else min(1.0, self.hi)
            if not (self.a > 0 and self.b > 0 and hi > lo):
                raise ValueError(f"Beta prior {self.name} requires a>0, b>0, lo<hi")
            return (lo, hi)
        if self.dist in ("lognormal", "gamma"):
            lo = 0.0 if self.lo is None else max(0.0, self.lo)
            hi = float("inf") if self.hi is None else self.hi
            if not (self.a > 0 and self.b > 0 and hi > lo):
                raise ValueError(f"{self.dist} prior {self.name} requires a>0, b>0, lo<hi")
            return (lo, hi)
        if self.dist == "normal":
            lo = float("-inf") if self.lo is None else self.lo
            hi = float("inf") if self.hi is None else self.hi
            if not (self.b > 0 and hi > lo):
                raise ValueError(f"Normal prior {self.name} requires sd>0 and lo<hi")
            return (lo, hi)
        raise ValueError(f"Unsupported prior dist: {self.dist}")

    def _log_trunc_mass(self) -> float:
        lo, hi = self._bounds()
        if self.dist == "uniform":
            return 0.0
        if self.dist == "normal":
            a_z = (lo - self.a) / self.b if math.isfinite(lo) else -np.inf
            b_z = (hi - self.a) / self.b if math.isfinite(hi) else np.inf
            # Compute log(Phi(b_z) - Phi(a_z)) stably in either tail
            if a_z > 0:
                ls_lo = float(stats.norm.logsf(a_z))
                ls_hi = float(stats.norm.logsf(b_z)) if math.isfinite(b_z) else -np.inf
                return ls_lo + float(np.log1p(-math.exp(ls_hi - ls_lo))) if ls_hi > -np.inf else ls_lo
            lc_hi = float(stats.norm.logcdf(b_z)) if math.isfinite(b_z) else 0.0
            lc_lo = float(stats.norm.logcdf(a_z)) if math.isfinite(a_z) else -np.inf
            return lc_hi + float(np.log1p(-math.exp(lc_lo - lc_hi))) if lc_lo > -np.inf else lc_hi
        if self.dist == "lognormal":
            mu = math.log(self.a)
            a_z = (math.log(lo) - mu) / self.b if (lo > 0 and math.isfinite(lo)) else -np.inf
            b_z = (math.log(hi) - mu) / self.b if math.isfinite(hi) else np.inf
            if a_z > 0:
                ls_lo = float(stats.norm.logsf(a_z))
                ls_hi = float(stats.norm.logsf(b_z)) if math.isfinite(b_z) else -np.inf
                return ls_lo + float(np.log1p(-math.exp(ls_hi - ls_lo))) if ls_hi > -np.inf else ls_lo
            lc_hi = float(stats.norm.logcdf(b_z)) if math.isfinite(b_z) else 0.0
            lc_lo = float(stats.norm.logcdf(a_z)) if math.isfinite(a_z) else -np.inf
            return lc_hi + float(np.log1p(-math.exp(lc_lo - lc_hi))) if lc_lo > -np.inf else lc_hi
        if self.dist == "beta":
            if lo > 0.5:
                ls_lo = float(stats.beta.logsf(lo, self.a, self.b))
                ls_hi = float(stats.beta.logsf(hi, self.a, self.b)) if hi < 1.0 else -np.inf
                return ls_lo + float(np.log1p(-math.exp(ls_hi - ls_lo))) if ls_hi > -np.inf else ls_lo
            lc_hi = float(stats.beta.logcdf(hi, self.a, self.b)) if hi < 1.0 else 0.0
            lc_lo = float(stats.beta.logcdf(lo, self.a, self.b)) if lo > 0.0 else -np.inf
            return lc_hi + float(np.log1p(-math.exp(lc_lo - lc_hi))) if lc_lo > -np.inf else lc_hi
        if self.dist == "gamma":
            k = 1.0 / (self.b ** 2)
            sc = self.a / k
            if lo > self.a:
                ls_lo = float(stats.gamma.logsf(lo, a=k, scale=sc))
                ls_hi = float(stats.gamma.logsf(hi, a=k, scale=sc)) if math.isfinite(hi) else -np.inf
                return ls_lo + float(np.log1p(-math.exp(ls_hi - ls_lo))) if ls_hi > -np.inf else ls_lo
            lc_hi = float(stats.gamma.logcdf(hi, a=k, scale=sc)) if math.isfinite(hi) else 0.0
            lc_lo = float(stats.gamma.logcdf(lo, a=k, scale=sc)) if lo > 0.0 else -np.inf
            return lc_hi + float(np.log1p(-math.exp(lc_lo - lc_hi))) if lc_lo > -np.inf else lc_hi
        raise ValueError(f"Unsupported prior dist: {self.dist}")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Exact truncated inverse-CDF sampling (stable even in extreme tails, zero boundary point masses)."""
        lo, hi = self._bounds()
        if self.dist == "uniform":
            return rng.uniform(lo, hi, n)
        if self.dist == "normal":
            a_z = (lo - self.a) / self.b if math.isfinite(lo) else -np.inf
            b_z = (hi - self.a) / self.b if math.isfinite(hi) else np.inf
            return np.asarray(stats.truncnorm.rvs(a_z, b_z, loc=self.a, scale=self.b, size=n, random_state=rng), dtype=float)
        if self.dist == "lognormal":
            mu = math.log(self.a)
            a_z = (math.log(lo) - mu) / self.b if (lo > 0 and math.isfinite(lo)) else -np.inf
            b_z = (math.log(hi) - mu) / self.b if math.isfinite(hi) else np.inf
            z = stats.truncnorm.rvs(a_z, b_z, loc=mu, scale=self.b, size=n, random_state=rng)
            return np.asarray(np.exp(z), dtype=float)
        u = rng.uniform(0.0, 1.0, n)
        if self.dist == "beta":
            if lo > 0.5:
                s_lo = float(stats.beta.sf(lo, self.a, self.b))
                s_hi = float(stats.beta.sf(hi, self.a, self.b)) if hi < 1.0 else 0.0
                if s_lo - s_hi > 1e-15:
                    s_draw = np.clip(s_hi + u * (s_lo - s_hi), 1e-300, 1.0)
                    return np.asarray(stats.beta.isf(s_draw, self.a, self.b), dtype=float)
            c_lo = float(stats.beta.cdf(lo, self.a, self.b)) if lo > 0.0 else 0.0
            c_hi = float(stats.beta.cdf(hi, self.a, self.b)) if hi < 1.0 else 1.0
            if c_hi - c_lo <= 1e-15:
                raise ValueError(f"Beta prior {self.name} truncation [{lo}, {hi}] has negligible probability mass")
            return np.asarray(stats.beta.ppf(np.clip(c_lo + u * (c_hi - c_lo), 1e-15, 1.0 - 1e-15), self.a, self.b), dtype=float)
        if self.dist == "gamma":
            k = 1.0 / (self.b ** 2)
            sc = self.a / k
            if lo > self.a:
                s_lo = float(stats.gamma.sf(lo, a=k, scale=sc))
                s_hi = float(stats.gamma.sf(hi, a=k, scale=sc)) if math.isfinite(hi) else 0.0
                if s_lo - s_hi > 1e-15:
                    s_draw = np.clip(s_hi + u * (s_lo - s_hi), 1e-300, 1.0)
                    return np.asarray(stats.gamma.isf(s_draw, a=k, scale=sc), dtype=float)
            c_lo = float(stats.gamma.cdf(lo, a=k, scale=sc)) if lo > 0.0 else 0.0
            c_hi = float(stats.gamma.cdf(hi, a=k, scale=sc)) if math.isfinite(hi) else 1.0
            if c_hi - c_lo <= 1e-15:
                raise ValueError(f"Gamma prior {self.name} truncation [{lo}, {hi}] has negligible probability mass")
            return np.asarray(stats.gamma.ppf(np.clip(c_lo + u * (c_hi - c_lo), 1e-15, 1.0 - 1e-15), a=k, scale=sc), dtype=float)
        raise ValueError(f"Unsupported prior dist: {self.dist}")

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Exact normalized truncated log-density matching `sample()` with zero point masses."""
        x = np.asarray(x, dtype=float)
        lo, hi = self._bounds()
        inb = np.isfinite(x) & (x >= lo) & (x <= hi)
        lp = np.full(x.shape, -np.inf, dtype=float)
        xv = x[inb]
        if xv.size == 0:
            return lp
        if self.dist == "uniform":
            lp[inb] = -math.log(max(hi - lo, 1e-300))
            return lp
        log_z = self._log_trunc_mass()
        if not math.isfinite(log_z):
            raise ValueError(f"Prior {self.name} truncation [{lo}, {hi}] has zero normalizing mass")
        if self.dist == "normal":
            lp[inb] = stats.norm.logpdf(xv, loc=self.a, scale=self.b) - log_z
        elif self.dist == "lognormal":
            lp[inb] = stats.lognorm.logpdf(np.maximum(xv, 1e-300), s=self.b, scale=self.a) - log_z
        elif self.dist == "beta":
            lp[inb] = stats.beta.logpdf(np.clip(xv, 1e-15, 1.0 - 1e-15), self.a, self.b) - log_z
        elif self.dist == "gamma":
            k = 1.0 / (self.b ** 2)
            lp[inb] = stats.gamma.logpdf(np.maximum(xv, 1e-300), a=k, scale=self.a / k) - log_z
        return lp


def _pareto_khat(log_w: np.ndarray) -> float:
    """Vehtari-style generalized Pareto tail-shape diagnostic (k-hat) on top 20% weights."""
    lw = np.asarray(log_w, dtype=float)
    lw = lw[np.isfinite(lw)]
    if lw.size < 50:
        return float("nan")
    w = np.exp(lw - np.max(lw))
    m = max(20, min(int(0.2 * w.size), int(3 * math.sqrt(w.size))))
    tail = np.sort(w)[-m:]
    thresh = tail[0]
    excess = tail[tail > thresh] - thresh
    # Degenerate tails (fewer than 10 distinct exceedances or single dominating weight) are unavailable, not 0.0
    if excess.size < 10 or np.unique(excess).size < 5:
        return float("nan")
    try:
        c, _, _ = stats.genpareto.fit(excess, floc=0.0)
        return round(float(c), 3) if math.isfinite(float(c)) else float("nan")
    except Exception:
        return float("nan")


def _split_batch_rhat(
    X: np.ndarray,
    w: np.ndarray,
    n_batches: int = 4,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Split importance sample into exchangeable random batches and compute Gelman-Rubin-style R-hat."""
    n, d = X.shape
    if n < n_batches or not np.any(w > 0):
        return np.full(d, float("nan"), dtype=float)
    perm = rng.permutation(n) if rng is not None else np.random.default_rng(0).permutation(n)
    splits = np.array_split(perm, n_batches)
    rhats = np.full(d, float("nan"), dtype=float)
    for j in range(d):
        bm, bv = [], []
        for idx in splits:
            wi = w[idx]
            s = float(wi.sum())
            if s <= 0:
                continue
            wi = wi / s
            xj = X[idx, j]
            m = float(np.sum(wi * xj))
            v = float(np.sum(wi * (xj - m) ** 2))
            bm.append(m)
            bv.append(v)
        if len(bm) >= 2:
            W = float(np.mean(bv))
            B = float(np.var(bm, ddof=1))
            if W > 1e-24:
                rhats[j] = math.sqrt((W + B) / W)
            elif B > 1e-24:
                rhats[j] = float("inf")
            else:
                rhats[j] = 1.0
    return rhats


def laplace_map_init(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray],
    priors: list[PriorSpec],
    *,
    n_starts: int = 6,
    maxiter: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Multi-start derivative-free MAP finder over truncated priors.

    Useful to locate a tight posterior mode before seeding AMIS/IMIS or checking multi-modality.
    """
    rng = np.random.default_rng(seed)
    names = [p.name for p in priors]
    d = len(priors)
    starts = np.column_stack([p.sample(max(n_starts * 4, 32), rng) for p in priors])
    ll0 = np.asarray(loglik_fn({names[j]: starts[:, j] for j in range(d)}), dtype=float)
    lp0 = sum(priors[j].logpdf(starts[:, j]) for j in range(d))
    lpost0 = np.where(np.isfinite(ll0) & np.isfinite(lp0), ll0 + lp0, -np.inf)
    top_idx = np.argsort(lpost0)[::-1][:n_starts]

    def _neg_lpost(theta: np.ndarray) -> float:
        lp = 0.0
        for j, p in enumerate(priors):
            v = float(p.logpdf(np.array([theta[j]]))[0])
            if not math.isfinite(v):
                return 1e30
            lp += v
        ll = float(np.asarray(loglik_fn({names[j]: np.array([theta[j]]) for j in range(d)})).ravel()[0])
        if not math.isfinite(ll):
            return 1e30
        return -(lp + ll)

    best_x = starts[top_idx[0]].copy()
    best_val = float(-lpost0[top_idx[0]]) if math.isfinite(lpost0[top_idx[0]]) else 1e30
    modes: list[dict[str, Any]] = []
    for idx in top_idx:
        x0 = starts[idx]
        res = optimize.minimize(
            _neg_lpost,
            x0,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-4},
        )
        modes.append({"log_post": round(float(-res.fun), 4), "success": bool(res.success)})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = np.asarray(res.x, dtype=float)

    return {
        "map_params": {names[j]: float(best_x[j]) for j in range(d)},
        "map_vector": best_x,
        "map_log_post": float(-best_val),
        "starts_summary": modes,
    }


def amis_imis(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None,
    priors: list[PriorSpec],
    *,
    n_init: int = 8000,
    n_steps: int = 5,
    n_batch: int = 2000,
    n_post: int = 500,
    ess_target: float = 600.0,
    max_wall_s: float | None = None,
    early_stop_flat_ess: bool = False,
    verbose: bool = False,
    seed: int = 42,
    loglik_fn_spec: str | None = None,
    run_dir: str | Path | None = None,
    compute_mode: str = "env",
    chunk_size: int = 256,
    cpu_seconds_threshold: float = 120.0,
    max_core_hours: float | None = None,
    _compute_module: Any | None = None,
) -> dict[str, Any]:
    """Vectorized Adaptive Mixture Importance Sampling (IMIS) with full convergence diagnostics.

    `loglik_fn(params_dict)` accepts `{name: np.ndarray(N,)}` and returns `loglik: np.ndarray(N,)`.
    For heavy simulators (ABMs/microsimulations), supply a worker-importable `loglik_fn_spec`
    (e.g. `"model/sim.py::eval_loglik_chunk"`) and `run_dir` to automatically fan out parameter
    chunks across Coiled/Dask workers via `v3.lib.compute.burst_map` when configured.
    """
    if loglik_fn is None and not (loglik_fn_spec and run_dir is not None):
        raise ValueError("amis_imis requires either loglik_fn or (loglik_fn_spec + run_dir)")
    rng = np.random.default_rng(seed)
    t_start = time.monotonic()
    d = len(priors)
    names = [p.name for p in priors]
    compute_batches: list[dict[str, Any]] = []

    def _eval_loglik(params_dict: dict[str, np.ndarray], tag: str) -> np.ndarray:
        n_pts = len(next(iter(params_dict.values())))
        if loglik_fn_spec and run_dir is not None:
            from v3.lib.compute import burst_map

            cs = max(1, int(chunk_size))
            # Use a tiny pilot chunk (<=4 points) evaluated via loglik_fn_spec itself so workers
            # and pilot always execute identical code and heavy simulators never run 256 points locally.
            pilot_n = min(4, cs, n_pts)
            chunks: list[dict[str, list[float]]] = [
                {k: np.asarray(v[:pilot_n], dtype=float).tolist() for k, v in params_dict.items()}
            ]
            expected_lens = [pilot_n]
            for i in range(pilot_n, n_pts, cs):
                end = min(i + cs, n_pts)
                chunks.append({k: np.asarray(v[i:end], dtype=float).tolist() for k, v in params_dict.items()})
                expected_lens.append(end - i)
            res_chunks, cmeta = burst_map(
                loglik_fn_spec,
                chunks,
                run_dir=run_dir,
                mode=compute_mode,
                pilot_fn=None,
                cpu_seconds_threshold=cpu_seconds_threshold,
                min_burst_items=4,
                max_core_hours=max_core_hours,
                purpose=f"amis_imis:{tag}",
                _compute_module=_compute_module,
            )
            compute_batches.append({"stage": tag, **cmeta})
            parsed: list[np.ndarray] = []
            for idx_c, (raw_r, exp_len) in enumerate(zip(res_chunks, expected_lens)):
                arr = np.asarray(raw_r, dtype=float)
                if arr.ndim != 1 or arr.shape[0] != exp_len:
                    raise ValueError(
                        f"amis_imis chunk {idx_c} returned shape {arr.shape}, expected ({exp_len},)"
                    )
                parsed.append(arr)
            return np.concatenate(parsed)
        assert loglik_fn is not None
        arr = np.asarray(loglik_fn(params_dict), dtype=float)
        if arr.ndim != 1 or arr.shape[0] != n_pts:
            raise ValueError(f"loglik_fn returned shape {arr.shape}, expected ({n_pts},)")
        return arr

    # Step 0: draw from exact truncated prior
    X0 = np.column_stack([p.sample(n_init, rng) for p in priors])
    prior_draws = {names[j]: X0[:, j].copy() for j in range(d)}
    ll0 = _eval_loglik(prior_draws, "init")
    n_lik_evals = int(n_init)
    lp0 = sum(priors[j].logpdf(X0[:, j]) for j in range(d))

    # Standardize coordinates by prior mean/SD for stable mixture proposals
    scale_mu = X0.mean(axis=0)
    scale_sd = np.maximum(X0.std(axis=0), 1e-9)

    X_all = X0
    ll_all = ll0
    lp_all = lp0

    # Mixture components: component 0 is prior (weight n_init / N_tot); added components are MVN in standardized space
    comps: list[tuple[np.ndarray, np.ndarray, int]] = []
    n_total = n_init

    def _compute_weights() -> tuple[np.ndarray, np.ndarray, float]:
        Z = (X_all - scale_mu) / scale_sd
        log_q_prior = lp_all + math.log(n_init / n_total)
        log_terms = [log_q_prior]
        log_jac = -float(np.sum(np.log(scale_sd)))
        for mu_z, cov_z, nk in comps:
            lq = stats.multivariate_normal.logpdf(Z, mean=mu_z, cov=cov_z, allow_singular=True) + log_jac
            log_terms.append(lq + math.log(nk / n_total))
        stacked = np.vstack(log_terms)
        m = np.max(stacked, axis=0)
        log_q = m + np.log(np.sum(np.exp(stacked - m), axis=0))
        log_w = np.where(np.isfinite(ll_all) & np.isfinite(lp_all), lp_all + ll_all - log_q, -np.inf)
        lw_max = float(np.max(log_w))
        if not math.isfinite(lw_max):
            # Never assign positive weight to rejected/out-of-support draws!
            w = np.zeros(len(log_w), dtype=float)
            return w, log_w, 0.0
        w = np.exp(log_w - lw_max)
        w_sum = float(w.sum())
        if not (math.isfinite(w_sum) and w_sum > 0.0):
            return np.zeros(len(log_w), dtype=float), log_w, 0.0
        w = w / w_sum
        ess = float(1.0 / np.sum(w ** 2))
        return w, log_w, ess

    w, log_w, ess = _compute_weights()
    ess_history: list[float] = [round(ess, 2)]
    stopped_reason = "max_steps"
    if float(w.sum()) <= 0.0:
        stopped_reason = "zero_mass"
    elif ess >= ess_target:
        stopped_reason = "ess_target"

    for _step in range(n_steps):
        if ess >= ess_target:
            stopped_reason = "ess_target"
            break
        if float(w.sum()) <= 0.0:
            stopped_reason = "zero_mass"
            break
        if max_wall_s is not None and (time.monotonic() - t_start) >= float(max_wall_s):
            stopped_reason = "max_wall_s"
            break
        Z = (X_all - scale_mu) / scale_sd
        top_idx = int(np.argmax(w))
        center = Z[top_idx]
        w_mean = np.sum(w[:, None] * Z, axis=0)
        diff = Z - w_mean
        mu_new = 0.5 * center + 0.5 * w_mean
        diff = Z - mu_new
        cov_new = (diff.T * w) @ diff + 0.05 * np.eye(d)
        cov_new = 0.5 * (cov_new + cov_new.T)

        Z_new = rng.multivariate_normal(mu_new, cov_new, size=n_batch)
        X_new = scale_mu + Z_new * scale_sd
        lp_new = sum(priors[j].logpdf(X_new[:, j]) for j in range(d))
        valid = np.isfinite(lp_new)
        ll_new = np.full(n_batch, -np.inf, dtype=float)
        if np.any(valid):
            p_valid = {names[j]: X_new[valid, j] for j in range(d)}
            ll_new[valid] = _eval_loglik(p_valid, f"step_{_step + 1}")
            n_lik_evals += int(np.sum(valid))

        comps.append((mu_new, cov_new, n_batch))
        n_total += n_batch
        X_all = np.vstack([X_all, X_new])
        ll_all = np.concatenate([ll_all, ll_new])
        lp_all = np.concatenate([lp_all, lp_new])
        w, log_w, ess = _compute_weights()
        ess_history.append(round(ess, 2))
        elapsed = time.monotonic() - t_start
        sec_per_1k_now = 1000.0 * elapsed / max(n_lik_evals, 1)
        if verbose or elapsed >= 5.0:
            print(
                f"[calib] step {_step + 1}/{n_steps}: ess={ess:.1f} lik_evals={n_lik_evals} "
                f"sec_per_1k={sec_per_1k_now:.2f} elapsed={elapsed:.1f}s",
                flush=True,
            )
        # Primitive 1 (opt-in deterministic probe guard): stop early on persistently flat collapsed ESS
        # using strictly deterministic ESS-window progress (zero wall-clock dependence for seed reproducibility).
        if (
            early_stop_flat_ess
            and _step >= 3
            and len(ess_history) >= 4
            and ess < 10.0
            and max(ess_history[-3:]) <= max(ess_history[-4] * 1.10, 2.0)
        ):
            stopped_reason = "flat_ess_stalled"
            break
    if ess >= ess_target:
        stopped_reason = "ess_target"
    elif float(w.sum()) <= 0.0:
        stopped_reason = "zero_mass"

    degenerate = float(w.sum()) <= 0.0 or ess <= 0.0
    if degenerate:
        post_draws = {names[j]: np.array([], dtype=float) for j in range(d)}
        rhats = np.full(d, float("nan"), dtype=float)
        n_unique_post = 0
    else:
        # Systematic resampling of n_post posterior draws strictly from positive-weight support
        u = (rng.random() + np.arange(n_post)) / n_post
        idx = np.searchsorted(np.cumsum(w), u)
        idx = np.minimum(idx, len(w) - 1)
        post_draws = {names[j]: X_all[idx, j].copy() for j in range(d)}
        rhats = _split_batch_rhat(X_all, w, rng=rng)
        n_unique_post = int(len(np.unique(idx)))

    rhat_max_val = float(np.nanmax(rhats)) if np.any(np.isfinite(rhats)) else (
        float("inf") if np.any(np.isposinf(rhats)) else float("nan")
    )
    out = {
        "degenerate": degenerate,
        "posterior_draws": post_draws,
        "prior_draws": prior_draws,
        "all_draws": {names[j]: X_all[:, j] for j in range(d)},
        "weights": w,
        "ess": round(ess, 2),
        "n_total_evals": int(n_total),
        "n_lik_evals": int(n_lik_evals),
        "n_post": int(0 if degenerate else n_post),
        "n_unique_post": n_unique_post,
        "pareto_k": _pareto_khat(log_w),
        "rhat_max": round(rhat_max_val, 4) if math.isfinite(rhat_max_val) else rhat_max_val,
        "rhat_by_param": {
            names[j]: (round(float(rhats[j]), 4) if math.isfinite(float(rhats[j])) else float(rhats[j]))
            for j in range(d)
        },
        "stopped_reason": stopped_reason,
        "ess_history": ess_history,
        "wall_seconds": round(time.monotonic() - t_start, 3),
        "sec_per_1k_evals": round(1000.0 * (time.monotonic() - t_start) / max(n_lik_evals, 1), 3),
    }
    if compute_batches:
        out["compute_telemetry"] = compute_batches
    return out


def identifiability_report(
    priors: list[PriorSpec],
    prior_draws: dict[str, np.ndarray],
    all_draws: dict[str, np.ndarray],
    weights: np.ndarray,
    *,
    n_train_obs: int,
    n_effective_streams: int | None = None,
) -> dict[str, Any]:
    """Audit parameter parsimony and prior-to-posterior variance contraction (1 - Var_post/Var_prior).

    Classifies every parameter as:
      - data_constrained:     contraction >= 0.50
      - partially_identified: 0.20 <= contraction < 0.50
      - prior_dominated:      contraction < 0.20
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
        raise ValueError("identifiability_report requires finite, non-negative weights with positive total mass")
    w = w / float(np.sum(w))
    per_param: dict[str, dict[str, Any]] = {}
    constrained: list[str] = []
    partial: list[str] = []
    prior_dom: list[str] = []
    bound_hits: list[str] = []

    for p in priors:
        xp = np.asarray(prior_draws[p.name], dtype=float)
        xa = np.asarray(all_draws[p.name], dtype=float)
        pr_mean = float(np.mean(xp))
        pr_var = float(np.var(xp))
        po_mean = float(np.sum(w * xa))
        po_var = float(np.sum(w * (xa - po_mean) ** 2))
        contraction = max(0.0, 1.0 - (po_var / pr_var)) if pr_var > 1e-24 else 0.0

        order = np.argsort(xa)
        cdf = np.cumsum(w[order])
        last = len(xa) - 1
        q025 = float(xa[order[min(int(np.searchsorted(cdf, 0.025)), last)]])
        q50 = float(xa[order[min(int(np.searchsorted(cdf, 0.50)), last)]])
        q975 = float(xa[order[min(int(np.searchsorted(cdf, 0.975)), last)]])

        lo, hi = p._bounds()
        b_mass = 0.0
        if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
            span = hi - lo
            near_lo = float(np.sum(w[xa <= lo + 0.02 * span]))
            near_hi = float(np.sum(w[xa >= hi - 0.02 * span]))
            b_mass = max(near_lo, near_hi)
            if b_mass >= 0.25:
                bound_hits.append(f"{p.name} ({b_mass:.0%} near bound)")

        if contraction >= 0.50:
            status = "data_constrained"
            constrained.append(p.name)
        elif contraction >= 0.20:
            status = "partially_identified"
            partial.append(p.name)
        else:
            status = "prior_dominated"
            prior_dom.append(p.name)

        per_param[p.name] = {
            "prior_mean": round(pr_mean, 6),
            "prior_sd": round(math.sqrt(max(pr_var, 0.0)), 6),
            "post_mean": round(po_mean, 6),
            "post_median": round(q50, 6),
            "post_sd": round(math.sqrt(max(po_var, 0.0)), 6),
            "post_95ci": [round(q025, 6), round(q975, 6)],
            "variance_contraction": round(contraction, 3),
            "boundary_mass": round(b_mass, 3),
            "identifiability": status,
            "source": p.source,
        }

    n_free = len(priors)
    return {
        "n_free_params": n_free,
        "n_train_obs": int(n_train_obs),
        "n_effective_streams": int(n_effective_streams) if n_effective_streams is not None else None,
        "obs_per_param": round(n_train_obs / max(n_free, 1), 2),
        "n_data_constrained": len(constrained),
        "n_partially_identified": len(partial),
        "n_prior_dominated": len(prior_dom),
        "fraction_prior_dominated": round(len(prior_dom) / max(n_free, 1), 3),
        "data_constrained_params": constrained,
        "partially_identified_params": partial,
        "prior_dominated_params": prior_dom,
        "boundary_hits": bound_hits,
        "parameters": per_param,
    }


def weighted_interval_score(
    observed: np.ndarray | list[float],
    median: np.ndarray | list[float],
    ci95_low: np.ndarray | list[float],
    ci95_high: np.ndarray | list[float],
    *,
    ci50_low: np.ndarray | list[float] | None = None,
    ci50_high: np.ndarray | list[float] | None = None,
    log_scale: bool = False,
) -> dict[str, float]:
    """Proper Weighted Interval Score (Bracher et al., PLoS Comp Bio 2021) with exact decomposition.

    Decomposes WIS = dispersion (sharpness) + underprediction + overprediction.
    Set `log_scale=True` for `log(1 + max(x, 0))` scoring on multi-order-of-magnitude epidemic counts.
    """
    y = np.asarray(observed, dtype=float)
    m = np.asarray(median, dtype=float)
    l95 = np.asarray(ci95_low, dtype=float)
    u95 = np.asarray(ci95_high, dtype=float)
    if log_scale:
        y = np.log1p(np.maximum(y, 0.0))
        m = np.log1p(np.maximum(m, 0.0))
        l95 = np.log1p(np.maximum(l95, 0.0))
        u95 = np.log1p(np.maximum(u95, 0.0))
    l95, u95 = np.minimum(l95, u95), np.maximum(l95, u95)

    intervals: list[tuple[float, np.ndarray, np.ndarray]] = [(0.05, l95, u95)]
    if ci50_low is not None and ci50_high is not None:
        l50 = np.asarray(ci50_low, dtype=float)
        u50 = np.asarray(ci50_high, dtype=float)
        if log_scale:
            l50 = np.log1p(np.maximum(l50, 0.0))
            u50 = np.log1p(np.maximum(u50, 0.0))
        l50, u50 = np.minimum(l50, u50), np.maximum(l50, u50)
        intervals.append((0.50, l50, u50))

    K = len(intervals)
    denom = K + 0.5
    disp = np.zeros_like(y, dtype=float)
    under = 0.5 * np.maximum(y - m, 0.0)
    over = 0.5 * np.maximum(m - y, 0.0)
    for alpha, lo, hi in intervals:
        disp = disp + (alpha / 2.0) * (hi - lo)
        under = under + np.maximum(y - hi, 0.0)
        over = over + np.maximum(lo - y, 0.0)

    disp_m = float(np.mean(disp / denom)) if y.size else 0.0
    under_m = float(np.mean(under / denom)) if y.size else 0.0
    over_m = float(np.mean(over / denom)) if y.size else 0.0
    return {
        "wis": round(disp_m + under_m + over_m, 6),
        "dispersion": round(disp_m, 6),
        "underprediction": round(under_m, 6),
        "overprediction": round(over_m, 6),
    }


def residual_autocorr_lag1(observed: np.ndarray | list[float], modeled: np.ndarray | list[float]) -> float | None:
    """Lag-1 autocorrelation of ordered residuals (modeled - observed); flags systematic trend/phase misspecification."""
    y = np.asarray(observed, dtype=float)
    m = np.asarray(modeled, dtype=float)
    if y.size < 4:
        return None
    res = m - y
    r0, r1 = res[:-1], res[1:]
    sd0, sd1 = float(np.std(r0)), float(np.std(r1))
    if sd0 <= 1e-12 or sd1 <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(r0, r1)[0, 1])
    return round(corr, 4) if math.isfinite(corr) else None


def prior_predictive_check(
    sim_fn: Callable[[dict[str, np.ndarray]], np.ndarray | dict[str, np.ndarray]],
    priors: list[PriorSpec],
    observed_targets: np.ndarray | dict[str, float | np.ndarray],
    *,
    n_draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """PRE-CISE / Betancourt prior pushforward check: verify priors bracket observed targets BEFORE running AMIS.

    `sim_fn(prior_draws)` returns either:
      - 2D ndarray `(n_draws, M)` matching 1D `observed_targets` of length `M`, OR
      - `dict[str, ndarray(n_draws, ...)]` matching `dict[str, float | ndarray]`.
    """
    rng = np.random.default_rng(seed)
    draws = {p.name: p.sample(n_draws, rng) for p in priors}
    sim_out = sim_fn(draws)

    per_target: dict[str, dict[str, Any]] = {}
    unreached: list[str] = []
    n_tot = 0
    n_cov = 0
    finite_fracs: list[float] = []

    def _eval_vec(name: str, sim_col: np.ndarray, obs_val: float) -> None:
        nonlocal n_tot, n_cov
        arr = np.asarray(sim_col, dtype=float).ravel()
        fin = arr[np.isfinite(arr)]
        ff = float(fin.size / max(arr.size, 1))
        finite_fracs.append(ff)
        n_tot += 1
        if fin.size < 5:
            unreached.append(name)
            per_target[name] = {"observed": float(obs_val), "finite_frac": round(ff, 3), "covered": False}
            return
        q025, q50, q975 = [float(x) for x in np.quantile(fin, [0.025, 0.5, 0.975])]
        cov = bool(q025 - 1e-9 <= obs_val <= q975 + 1e-9)
        if cov:
            n_cov += 1
        else:
            unreached.append(name)
        per_target[name] = {
            "observed": round(float(obs_val), 6),
            "prior_q025": round(q025, 6),
            "prior_median": round(q50, 6),
            "prior_q975": round(q975, 6),
            "finite_frac": round(ff, 3),
            "covered": cov,
        }

    if isinstance(sim_out, dict) and isinstance(observed_targets, dict):
        for k, obs_v in observed_targets.items():
            if k not in sim_out:
                continue
            sv = np.asarray(sim_out[k], dtype=float)
            ov = np.asarray(obs_v, dtype=float)
            if ov.ndim == 0:
                _eval_vec(str(k), sv, float(ov))
            else:
                for idx in range(ov.size):
                    _eval_vec(f"{k}[{idx}]", sv[:, idx], float(ov.ravel()[idx]))
    else:
        sv = np.asarray(sim_out, dtype=float)
        ov = np.asarray(observed_targets, dtype=float).ravel()
        if sv.ndim == 1:
            sv = sv[:, None]
        for idx in range(ov.size):
            _eval_vec(f"target_{idx}", sv[:, idx], float(ov[idx]))

    cov_frac = (n_cov / n_tot) if n_tot > 0 else 0.0
    min_fin = min(finite_fracs) if finite_fracs else 1.0
    status = "ok" if (cov_frac >= 0.70 and min_fin >= 0.90) else "prior_mismatch"
    return {
        "status": status,
        "n_draws": int(n_draws),
        "n_targets": n_tot,
        "n_covered": n_cov,
        "coverage_frac": round(cov_frac, 3),
        "min_finite_frac": round(min_fin, 3),
        "unreached_targets": unreached[:20],
        "targets": per_target,
    }


def synthetic_recovery_check(
    sim_single_fn: Callable[[dict[str, float], np.random.Generator], Any],
    make_loglik_fn: Callable[[Any], Callable[[dict[str, np.ndarray]], np.ndarray]],
    priors: list[PriorSpec],
    *,
    n_reps: int = 2,
    n_init: int = 1500,
    n_steps: int = 2,
    n_batch: int = 500,
    seed: int = 101,
) -> dict[str, Any]:
    """Fast synthetic-data parameter recovery (Grinsztajn et al. 2021 / Betancourt Shrinkage vs. Z-Score).

    Draws known synthetic truth from the interior [15%, 85%] of `priors`, generates synthetic observations via
    `sim_single_fn(theta_true, rng)`, runs lightweight `amis_imis`, and computes posterior shrinkage & z-score.
    Catches broken likelihood scaling, sign errors, and severe non-identifiability BEFORE fitting real data.
    """
    rng = np.random.default_rng(seed)
    names = [p.name for p in priors]
    prior_ref = {p.name: p.sample(4000, rng) for p in priors}
    prior_var = {nm: max(float(np.var(prior_ref[nm])), 1e-12) for nm in names}
    q_lo = {nm: float(np.quantile(prior_ref[nm], 0.15)) for nm in names}
    q_hi = {nm: float(np.quantile(prior_ref[nm], 0.85)) for nm in names}

    per_param_reps: dict[str, list[dict[str, float]]] = {nm: [] for nm in names}
    rep_ess: list[float] = []
    for rep in range(max(1, int(n_reps))):
        theta_true = {nm: float(rng.uniform(q_lo[nm], q_hi[nm])) for nm in names}
        y_syn = sim_single_fn(theta_true, rng)
        ll_fn = make_loglik_fn(y_syn)
        res = amis_imis(
            ll_fn, priors,
            n_init=n_init, n_steps=n_steps, n_batch=n_batch, n_post=300, ess_target=300.0,
            seed=seed + 17 * (rep + 1),
        )
        rep_ess.append(float(res["ess"]))
        w = res["weights"]
        for nm in names:
            vals = res["all_draws"][nm]
            mu = float(np.sum(w * vals))
            var = max(float(np.sum(w * (vals - mu) ** 2)), 1e-12)
            shrink = max(0.0, min(1.0, 1.0 - var / prior_var[nm]))
            z = (mu - theta_true[nm]) / math.sqrt(var)
            per_param_reps[nm].append({
                "truth": round(theta_true[nm], 6),
                "post_mean": round(mu, 6),
                "shrinkage": round(shrink, 3),
                "z_score": round(z, 3),
            })

    summary: dict[str, dict[str, Any]] = {}
    flagged_bias: list[str] = []
    poorly_id: list[str] = []
    for nm in names:
        rs = per_param_reps[nm]
        mean_s = float(np.mean([r["shrinkage"] for r in rs]))
        max_abs_z = float(np.max([abs(r["z_score"]) for r in rs]))
        if mean_s >= 0.35 and max_abs_z > 3.0:
            cls = "overfit_or_biased"
            flagged_bias.append(nm)
        elif mean_s < 0.25 and max_abs_z > 3.0:
            cls = "prior_likelihood_conflict"
            flagged_bias.append(nm)
        elif mean_s < 0.25:
            cls = "poorly_identified"
            poorly_id.append(nm)
        else:
            cls = "well_recovered"
        summary[nm] = {
            "mean_shrinkage": round(mean_s, 3),
            "max_abs_z": round(max_abs_z, 3),
            "status": cls,
            "replicates": rs,
        }

    return {
        "recovery_ok": len(flagged_bias) == 0,
        "n_reps": int(max(1, n_reps)),
        "min_rep_ess": round(min(rep_ess), 1) if rep_ess else 0.0,
        "flagged_biased_params": flagged_bias,
        "poorly_identified_params": poorly_id,
        "parameters": summary,
    }


def ratio_persistence_baseline(
    train_target: np.ndarray,
    train_index: np.ndarray,
    holdout_index: np.ndarray,
) -> np.ndarray:
    """Conditional ratio-persistence baseline: predicts holdout_target = median(train_target/train_index) * holdout_index.

    Provides an honest same-information comparator whenever a model conditions on an exogenous contemporaneous index.
    """
    t_y = np.asarray(train_target, dtype=float)
    t_x = np.asarray(train_index, dtype=float)
    h_x = np.asarray(holdout_index, dtype=float)
    valid = np.isfinite(t_y) & np.isfinite(t_x) & (np.abs(t_x) > 1e-12)
    if not np.any(valid):
        return np.zeros_like(h_x, dtype=float)
    ratio = float(np.median(t_y[valid] / t_x[valid]))
    return ratio * h_x


def score_holdout(
    rows: list[dict[str, Any]],
    *,
    naive_by_key: dict[tuple[Any, str, str], float] | None = None,
    write_csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score pooled & per-stream holdout accuracy vs naive persistence, flagging trend reversals & bias.

    Each row in `rows` should contain: period, stratum, metric, split, observed, modeled, ci_low, ci_high.
    """
    if write_csv_path is not None:
        p = Path(write_csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cols = ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"]
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    ho = [r for r in rows if str(r.get("split", "")).lower() in ("holdout", "test", "validation", "oos")]
    by_stream: dict[str, list[dict[str, Any]]] = {}
    for r in ho:
        met = str(r["metric"])
        st = str(r.get("stratum") or "national")
        sk = f"{met}[{st}]" if st.lower() not in ("national", "all", "total") else met
        by_stream.setdefault(sk, []).append(r)

    streams_out: dict[str, dict[str, Any]] = {}
    tot_abs_err = tot_obs = tot_naive_err = tot_naive_obs = tot_matched_mod_err = 0.0
    n_in_ci = n_tot = n_naive_rows = 0
    n_beats_naive = n_with_naive = 0
    norm_naive: dict[tuple[str, str, str], float] = {}
    if naive_by_key:
        for (kp, ks, km), val in naive_by_key.items():
            norm_naive[(str(kp), str(ks or "national"), str(km))] = float(val)

    for sk, rlist in sorted(by_stream.items()):
        obs = np.array([float(r["observed"]) for r in rlist], float)
        mod = np.array([float(r["modeled"]) for r in rlist], float)
        lo = np.array([float(r["ci_low"]) for r in rlist], float)
        hi = np.array([float(r["ci_high"]) for r in rlist], float)
        obs_sum = float(np.sum(np.abs(obs)))
        wape = float(np.sum(np.abs(mod - obs)) / obs_sum) if obs_sum > 1e-12 else None
        mape = float(np.mean(np.abs(mod - obs) / np.maximum(np.abs(obs), 1e-12))) if obs.size > 0 else None
        rmse = float(np.sqrt(np.mean((mod - obs) ** 2))) if obs.size > 0 else None
        bias = float(np.mean((mod - obs) / np.maximum(np.abs(obs), 1e-12))) if obs.size > 0 else None
        cov = int(np.sum((obs >= lo - 1e-9) & (obs <= hi + 1e-9)))
        n_in_ci += cov
        n_tot += len(obs)
        tot_abs_err += float(np.sum(np.abs(mod - obs)))
        tot_obs += obs_sum

        wis_lin = weighted_interval_score(obs, mod, lo, hi, log_scale=False)
        wis_log = weighted_interval_score(obs, mod, lo, hi, log_scale=True)
        rec: dict[str, Any] = {
            "n": len(obs),
            "wape": round(wape, 4) if wape is not None else None,
            "mape": round(mape, 4) if mape is not None else None,
            "rmse": round(rmse, 4) if rmse is not None else None,
            "bias": round(bias, 4) if bias is not None else None,
            "ci_coverage": f"{cov}/{len(obs)}",
            "wis": wis_lin["wis"],
            "wis_dispersion": wis_lin["dispersion"],
            "wis_underprediction": wis_lin["underprediction"],
            "wis_overprediction": wis_lin["overprediction"],
            "log_wis": wis_log["wis"],
        }
        if len(rlist) >= 3:
            try:
                ord_idx = np.argsort([float(r["period"]) for r in rlist])
            except (ValueError, TypeError):
                ord_idx = np.argsort([str(r["period"]) for r in rlist])
            if abs(obs[ord_idx[0]]) > 1e-12 and abs(mod[ord_idx[0]]) > 1e-12:
                oc = float((obs[ord_idx[-1]] - obs[ord_idx[0]]) / abs(obs[ord_idx[0]]))
                mc = float((mod[ord_idx[-1]] - mod[ord_idx[0]]) / abs(mod[ord_idx[0]]))
                rec["obs_trend_pct"] = round(100.0 * oc, 1)
                rec["mod_trend_pct"] = round(100.0 * mc, 1)
                rec["trend_reversed"] = bool((oc > 0.05 and mc < -0.05) or (oc < -0.05 and mc > 0.05))
            if len(rlist) >= 4:
                ac1 = residual_autocorr_lag1(obs[ord_idx], mod[ord_idx])
                if ac1 is not None:
                    rec["lag1_resid_autocorr"] = ac1

        if norm_naive:
            nvs = []
            for r in rlist:
                k = (str(r["period"]), str(r.get("stratum") or "national"), str(r["metric"]))
                if k in norm_naive:
                    nvs.append(norm_naive[k])
            if len(nvs) == len(obs) and obs_sum > 1e-12:
                nv = np.array(nvs, float)
                nwape = float(np.sum(np.abs(nv - obs)) / obs_sum)
                nwis = weighted_interval_score(obs, nv, nv, nv, log_scale=False)["wis"]
                tot_naive_err += float(np.sum(np.abs(nv - obs)))
                tot_matched_mod_err += float(np.sum(np.abs(mod - obs)))
                tot_naive_obs += obs_sum
                n_naive_rows += len(obs)
                rec["naive_wape"] = round(nwape, 4)
                rec["beats_naive"] = bool(wape is not None and wape < nwape)
                if nwis > 1e-12:
                    rec["relative_wis_vs_naive"] = round(wis_lin["wis"] / nwis, 4)
                n_with_naive += 1
                if wape is not None and wape < nwape:
                    n_beats_naive += 1
        streams_out[sk] = rec

    summary: dict[str, Any] = {
        "n_holdout_rows": n_tot,
        "pooled_wape": round(tot_abs_err / tot_obs, 4) if (n_tot > 0 and tot_obs > 1e-12) else None,
        "ci_coverage": f"{n_in_ci}/{n_tot}",
        "ci_coverage_pct": round(100.0 * n_in_ci / n_tot, 1) if n_tot > 0 else None,
        "streams": streams_out,
    }
    if n_with_naive > 0 and tot_naive_obs > 1e-12:
        summary["naive_pooled_wape"] = round(tot_naive_err / tot_naive_obs, 4)
        summary["matched_model_pooled_wape"] = round(tot_matched_mod_err / tot_naive_obs, 4)
        summary["naive_matched_rows"] = f"{n_naive_rows}/{n_tot}"
        summary["streams_beating_naive"] = f"{n_beats_naive}/{n_with_naive}"
    return summary


def free_run_vs_filtered_audit(
    observed: np.ndarray | list[float],
    free_run_draws: np.ndarray,
    filtered_draws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit unconditioned free-run trajectory skill separately from one-step-ahead filtered fits.

    One-step-ahead state rescaling can yield high filtered training R^2 even when the underlying
    dynamical model is over-damped and collapses in unconditioned free-run or multi-step holdout.
    Always evaluate and report unconditioned free-run R^2, WAPE, and WIS alongside any filtered fit.
    """
    obs = np.asarray(observed, dtype=float)
    fr = np.asarray(free_run_draws, dtype=float)
    if fr.ndim == 1:
        fr = fr[None, :]
    if obs.ndim != 1 or fr.shape[1] != obs.shape[0] or obs.size < 2:
        raise ValueError("observed must be 1D (T>=2) and free_run_draws must have shape (D, T)")
    if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(fr))):
        raise ValueError("observed and free_run_draws must contain only finite numeric values")

    def _score(draws: np.ndarray) -> dict[str, float]:
        med = np.median(draws, axis=0)
        q025, q25, q75, q975 = np.percentile(draws, [2.5, 25.0, 75.0, 97.5], axis=0)
        ss_res = float(np.sum((obs - med) ** 2))
        ss_tot = float(np.sum((obs - float(np.mean(obs))) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        wape = float(np.sum(np.abs(obs - med)) / max(float(np.sum(np.abs(obs))), 1e-12))
        wis = weighted_interval_score(obs, med, q025, q975, ci50_low=q25, ci50_high=q75)["wis"]
        wis_log = weighted_interval_score(obs, med, q025, q975, ci50_low=q25, ci50_high=q75, log_scale=True)["wis"]
        return {"r2": round(r2, 4), "wape": round(wape, 4), "wis": round(wis, 4), "wis_log": round(wis_log, 4)}

    fr_m = _score(fr)
    out: dict[str, Any] = {
        "n_periods": int(obs.size),
        "free_run": fr_m,
        "damping_masked": False,
    }
    if filtered_draws is not None:
        fl = np.asarray(filtered_draws, dtype=float)
        if fl.ndim == 1:
            fl = fl[None, :]
        if fl.shape[1] != obs.shape[0]:
            raise ValueError("filtered_draws must match observed length")
        if not np.all(np.isfinite(fl)):
            raise ValueError("filtered_draws must contain only finite numeric values")
        fl_m = _score(fl)
        gap_r2 = round(fl_m["r2"] - fr_m["r2"], 4)
        out["filtered"] = fl_m
        out["filtering_r2_inflation"] = gap_r2
        out["damping_masked"] = bool(gap_r2 >= 0.30 and fr_m["r2"] < 0.25)
    return out


def check_step_halving_convergence(
    eval_fn: Callable[[float], dict[str, float]] | None = None,
    dt_base: float | None = None,
    *,
    time_discretization: str = "fixed_dt",
    rtol: float = 0.10,
    atol: float = 1e-6,
    margin_tol: float = 0.20,
    decision_margin: float | None = None,
    mcse_by_metric: dict[str, float] | None = None,
    mcse_z: float = 3.0,
    note: str = "",
) -> dict[str, Any]:
    """Host-verifiable numerical discretization / solver-tolerance convergence check.

    Emits the exact `calibration.json['numerical_integrity']` structure verified by `v3.verifier`:
      - `time_discretization='fixed_dt'`: invokes `eval_fn(dt_base)` and `eval_fn(dt_base / 2.0)`
        and records both raw metric vectors so the host can recompute every relative/absolute diff.
      - `time_discretization='adaptive'`: compares `eval_fn(rtol_base)` vs `eval_fn(rtol_base * 0.1)`
        when `eval_fn` and `dt_base` (tolerance) are supplied, or records adaptive solver metadata.
      - `time_discretization='structural'` / `'exact_discrete'`: records that the time step is
        structurally fixed by the domain process (e.g., annual cohort transition matrix) and exempt
        from `dt/2` subdivision.
    """
    td_mode = str(time_discretization or "fixed_dt").strip().lower()
    if td_mode in ("structural", "exact_discrete"):
        return {
            "time_discretization": td_mode,
            "applicable": False,
            "passed": True,
            "note": note or f"Time discretization '{td_mode}' is structurally defined; dt/2 halving not applicable.",
        }
    if eval_fn is None or dt_base is None:
        if td_mode == "adaptive":
            return {
                "time_discretization": "adaptive",
                "applicable": False,
                "passed": True,
                "note": note or "Adaptive ODE error-controlled solver used.",
            }
        raise ValueError("eval_fn and dt_base are required for fixed_dt convergence checking")

    dt_b = float(dt_base)
    if not (math.isfinite(dt_b) and dt_b > 0.0):
        raise ValueError(f"dt_base must be finite and > 0, got {dt_base!r}")
    dt_h = dt_b * (0.1 if td_mode == "adaptive" else 0.5)
    vals_b = {str(k): float(v) for k, v in eval_fn(dt_b).items()}
    vals_h = {str(k): float(v) for k, v in eval_fn(dt_h).items()}
    common = sorted(set(vals_b) & set(vals_h))
    if not common:
        raise ValueError("eval_fn(dt_base) and eval_fn(dt_half) returned no overlapping metric keys")

    per_metric: dict[str, dict[str, Any]] = {}
    max_rel = 0.0
    max_margin_frac: float | None = None
    all_ok = True
    for k in common:
        vb = vals_b[k]
        vh = vals_h[k]
        if not (math.isfinite(vb) and math.isfinite(vh)):
            all_ok = False
            per_metric[k] = {"base": vb, "half": vh, "abs_diff": float("inf"), "rel_diff": float("inf"), "passed": False}
            max_rel = float("inf")
            continue
        adiff = abs(vh - vb)
        scale = max(abs(vb), abs(vh))
        rdiff = (adiff / scale) if scale > atol else 0.0
        max_rel = max(max_rel, rdiff)
        mcse = float((mcse_by_metric or {}).get(k, 0.0))
        tol_bound = float(atol) + float(rtol) * scale + max(0.0, float(mcse_z) * mcse)
        passed_k = adiff <= tol_bound
        if not passed_k and decision_margin is not None and math.isfinite(float(decision_margin)) and abs(float(decision_margin)) > atol:
            mfrac = adiff / abs(float(decision_margin))
            max_margin_frac = mfrac if max_margin_frac is None else max(max_margin_frac, mfrac)
            if mfrac <= float(margin_tol):
                passed_k = True
        if not passed_k:
            all_ok = False
        per_metric[k] = {
            "base": round(vb, 8),
            "half": round(vh, 8),
            "abs_diff": round(adiff, 8),
            "rel_diff": round(rdiff, 6),
            "passed": passed_k,
        }

    out: dict[str, Any] = {
        "time_discretization": td_mode,
        "applicable": True,
        "dt_base": dt_b,
        "dt_half": dt_h,
        "rtol": float(rtol),
        "atol": float(atol),
        "compared_metrics": common,
        "values_base": {k: per_metric[k]["base"] for k in common},
        "values_half": {k: per_metric[k]["half"] for k in common},
        "per_metric": per_metric,
        "max_rel_diff": round(max_rel, 6) if math.isfinite(max_rel) else float("inf"),
        "passed": bool(all_ok),
    }
    if decision_margin is not None and math.isfinite(float(decision_margin)):
        out["decision_margin"] = float(decision_margin)
        if max_margin_frac is not None:
            out["max_decision_margin_frac"] = round(max_margin_frac, 4)
    if mcse_by_metric:
        out["mcse_by_metric"] = {str(k): float(v) for k, v in mcse_by_metric.items() if math.isfinite(float(v))}
        out["mcse_z"] = float(mcse_z)
    if note:
        out["note"] = note
    return out


def project_sweep_seconds(
    sec_per_1k_evals: float,
    n_evals: int,
    *,
    n_jobs: int = 1,
    n_workers: int = 1,
) -> float:
    """Project wall-clock seconds for a multi-fold/multi-hypothesis calibration sweep from a timing pilot."""
    rate = max(0.0, float(sec_per_1k_evals))
    evals = max(0, int(n_evals))
    jobs = max(1, int(n_jobs))
    workers = max(1, min(jobs, int(n_workers)))
    batches = math.ceil(jobs / workers)
    return round(rate * (evals / 1000.0) * batches, 2)


def _available_cpus() -> int:
    try:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except OSError:
        pass
    return max(1, int(os.cpu_count() or 2))


def _parallel_worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import threadpoolctl  # type: ignore

        threadpoolctl.threadpool_limits(limits=1)
    except Exception:
        pass


def _is_spawn_importable(fn: Callable[..., Any]) -> bool:
    mod_name = getattr(fn, "__module__", None)
    if mod_name == "__main__":
        main_mod = sys.modules.get("__main__")
        main_file = getattr(main_mod, "__file__", None)
        if not main_file or not Path(str(main_file)).is_file():
            return False
    return True


def run_parallel(
    fn: Callable[[Any], Any],
    items: list[Any],
    *,
    max_workers: int | None = None,
) -> list[Any]:
    """Run independent compute items (e.g., rolling folds or hypotheses) across available CPU cores.

    Preflights pickling and spawn-importability BEFORE dispatch (falling back to sequential execution cleanly
    for single items, lambdas, or `python -c` callables). Real task exceptions after dispatch always propagate
    without replaying already-completed jobs.
    """
    seq = list(items)
    if len(seq) <= 1:
        return [fn(x) for x in seq]
    avail = _available_cpus()
    workers = min(len(seq), avail if max_workers is None else max(1, int(max_workers)))
    if workers <= 1:
        return [fn(x) for x in seq]
    start_method = multiprocessing.get_start_method(allow_none=True) or ("fork" if sys.platform.startswith("linux") else "spawn")
    if start_method != "fork" and not _is_spawn_importable(fn):
        return [fn(x) for x in seq]
    try:
        pickle.dumps(fn)
        for it in seq:
            pickle.dumps(it)
    except Exception:
        return [fn(x) for x in seq]
    try:
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_parallel_worker_init,
        )
    except (OSError, PermissionError):
        return [fn(x) for x in seq]
    with ex:
        return list(ex.map(fn, seq))
