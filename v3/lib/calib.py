"""Domain-agnostic vectorized Bayesian calibration, diagnostics, pre-lock sanity checks, and SMC likelihood."""
from __future__ import annotations

import concurrent.futures, csv, inspect, math, multiprocessing, os, pickle, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import optimize, stats


def _wmean_var(x: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    if w is None:
        m = float(np.mean(x))
        return m, float(np.var(x))
    m = float(np.sum(w * x))
    return m, float(np.sum(w * (x - m) ** 2))


def _log_prob_interval(rv: Any, lo: float, hi: float, use_sf: bool, has_lo: bool, has_hi: bool) -> float:
    if use_sf:
        ls_lo, ls_hi = float(rv.logsf(lo)), (float(rv.logsf(hi)) if has_hi else -np.inf)
        return ls_lo + float(np.log1p(-math.exp(ls_hi - ls_lo))) if ls_hi > -np.inf else ls_lo
    lc_hi, lc_lo = (float(rv.logcdf(hi)) if has_hi else 0.0), (float(rv.logcdf(lo)) if has_lo else -np.inf)
    return lc_hi + float(np.log1p(-math.exp(lc_lo - lc_hi))) if lc_lo > -np.inf else lc_hi


@dataclass(frozen=True)
class PriorSpec:
    """Truncated prior with exact inverse-CDF sampling and matching normalized logpdf.

    Parameterization: uniform(lo, hi), normal(mean, sd), lognormal(median, sigma_log), beta(alpha, beta), gamma(mean, cv).
    """

    name: str
    dist: str
    a: float
    b: float
    lo: float | None = None
    hi: float | None = None
    source: str = ""

    def _bounds(self) -> tuple[float, float]:
        defaults = {
            "uniform": (self.a, self.b, True), "beta": (0.0, 1.0, self.a > 0 and self.b > 0),
            "lognormal": (0.0, float("inf"), self.a > 0 and self.b > 0),
            "gamma": (0.0, float("inf"), self.a > 0 and self.b > 0),
            "normal": (float("-inf"), float("inf"), self.b > 0),
        }
        if self.dist not in defaults:
            raise ValueError(f"Unsupported prior dist: {self.dist}")
        d_lo, d_hi, ok_p = defaults[self.dist]
        lo = d_lo if self.lo is None else max(d_lo, self.lo)
        hi = d_hi if self.hi is None else min(d_hi, self.hi)
        if not ok_p or hi <= lo or (self.dist == "uniform" and not (math.isfinite(lo) and math.isfinite(hi))):
            raise ValueError(f"Invalid {self.dist} prior {self.name}: a={self.a}, b={self.b}, bounds=[{lo}, {hi}]")
        return (lo, hi)

    def _trunc_rv(self) -> tuple[Any, float, float, bool, bool, bool]:
        lo, hi = self._bounds()
        if self.dist == "normal":
            az = (lo - self.a) / self.b if math.isfinite(lo) else -np.inf
            bz = (hi - self.a) / self.b if math.isfinite(hi) else np.inf
            return stats.norm, az, bz, az > 0, math.isfinite(az), math.isfinite(bz)
        if self.dist == "lognormal":
            mu = math.log(self.a)
            az = (math.log(lo) - mu) / self.b if (lo > 0 and math.isfinite(lo)) else -np.inf
            bz = (math.log(hi) - mu) / self.b if math.isfinite(hi) else np.inf
            return stats.norm, az, bz, az > 0, math.isfinite(az), math.isfinite(bz)
        if self.dist == "beta":
            return stats.beta(self.a, self.b), lo, hi, lo > 0.5, lo > 0.0, hi < 1.0
        if self.dist == "gamma":
            k = 1.0 / (self.b ** 2)
            return stats.gamma(a=k, scale=self.a / k), lo, hi, lo > self.a, lo > 0.0, math.isfinite(hi)
        raise ValueError(f"Unsupported prior dist: {self.dist}")

    def _log_trunc_mass(self) -> float:
        return 0.0 if self.dist == "uniform" else _log_prob_interval(*self._trunc_rv())

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Exact truncated inverse-CDF sampling (stable in extreme tails, zero boundary pileup)."""
        lo, hi = self._bounds()
        if self.dist == "uniform":
            return rng.uniform(lo, hi, n)
        rv, a_p, b_p, use_sf, has_lo, has_hi = self._trunc_rv()
        if self.dist == "normal":
            return np.asarray(stats.truncnorm.rvs(a_p, b_p, loc=self.a, scale=self.b, size=n, random_state=rng), dtype=float)
        if self.dist == "lognormal":
            return np.asarray(np.exp(stats.truncnorm.rvs(a_p, b_p, loc=math.log(self.a), scale=self.b, size=n, random_state=rng)), dtype=float)
        u = rng.uniform(0.0, 1.0, n)
        if use_sf:
            s_lo, s_hi = float(rv.sf(a_p)), (float(rv.sf(b_p)) if has_hi else 0.0)
            if s_lo - s_hi > 1e-15:
                return np.asarray(rv.isf(np.clip(s_hi + u * (s_lo - s_hi), 1e-300, 1.0)), dtype=float)
        c_lo, c_hi = (float(rv.cdf(a_p)) if has_lo else 0.0), (float(rv.cdf(b_p)) if has_hi else 1.0)
        if c_hi - c_lo <= 1e-15:
            raise ValueError(f"Prior {self.name} truncation [{lo}, {hi}] has negligible probability mass")
        return np.asarray(rv.ppf(np.clip(c_lo + u * (c_hi - c_lo), 1e-15, 1.0 - 1e-15)), dtype=float)

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Exact normalized truncated log-density matching `sample()`."""
        x = np.asarray(x, dtype=float)
        lo, hi = self._bounds()
        inb = np.isfinite(x) & (x >= lo) & (x <= hi)
        lp = np.full(x.shape, -np.inf, dtype=float)
        if not np.any(inb):
            return lp
        if self.dist == "uniform":
            lp[inb] = -math.log(max(hi - lo, 1e-300))
            return lp
        if not math.isfinite(log_z := self._log_trunc_mass()):
            raise ValueError(f"Prior {self.name} truncation [{lo}, {hi}] has zero normalizing mass")
        xv = x[inb]
        if self.dist == "normal":
            raw_lp = stats.norm.logpdf(xv, loc=self.a, scale=self.b)
        elif self.dist == "lognormal":
            raw_lp = stats.lognorm.logpdf(np.maximum(xv, 1e-300), s=self.b, scale=self.a)
        elif self.dist == "beta":
            raw_lp = stats.beta.logpdf(np.clip(xv, 1e-15, 1.0 - 1e-15), self.a, self.b)
        else:
            k = 1.0 / (self.b ** 2)
            raw_lp = stats.gamma.logpdf(np.maximum(xv, 1e-300), a=k, scale=self.a / k)
        lp[inb] = raw_lp - log_z
        return lp


def _pareto_khat(log_w: np.ndarray) -> float:
    """Vehtari-style generalized Pareto tail-shape diagnostic (k-hat) on top 20% weights."""
    lw = np.asarray(log_w, dtype=float)
    lw = lw[np.isfinite(lw)]
    if lw.size < 50:
        return float("nan")
    w = np.exp(lw - np.max(lw))
    tail = np.sort(w)[-max(20, min(int(0.2 * w.size), int(3 * math.sqrt(w.size)))):]
    excess = tail[tail > tail[0]] - tail[0]
    if excess.size < 10 or np.unique(excess).size < 5:
        return float("nan")
    try:
        c = float(stats.genpareto.fit(excess, floc=0.0)[0])
        return round(c, 3) if math.isfinite(c) else float("nan")
    except Exception:
        return float("nan")


def _split_batch_rhat(X: np.ndarray, w: np.ndarray, n_batches: int = 4, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Split importance sample into exchangeable random batches and compute Gelman-Rubin R-hat."""
    n, d = X.shape
    if n < n_batches or not np.any(w > 0):
        return np.full(d, float("nan"), dtype=float)
    splits = np.array_split((rng if rng is not None else np.random.default_rng(0)).permutation(n), n_batches)
    rhats = np.full(d, float("nan"), dtype=float)
    for j in range(d):
        bm, bv = [], []
        for idx in splits:
            if (s := float(w[idx].sum())) <= 0:
                continue
            m, v = _wmean_var(X[idx, j], w[idx] / s)
            bm.append(m)
            bv.append(v)
        if len(bm) >= 2:
            W, B = float(np.mean(bv)), float(np.var(bm, ddof=1))
            rhats[j] = math.sqrt((W + B) / W) if W > 1e-24 else (float("inf") if B > 1e-24 else 1.0)
    return rhats


def laplace_map_init(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray], priors: list[PriorSpec],
    *, n_starts: int = 6, maxiter: int = 300, seed: int = 42,
) -> dict[str, Any]:
    """Multi-start derivative-free MAP finder over truncated priors."""
    rng, names, d = np.random.default_rng(seed), [p.name for p in priors], len(priors)
    starts = np.column_stack([p.sample(max(n_starts * 4, 32), rng) for p in priors])
    ll0 = np.asarray(loglik_fn({names[j]: starts[:, j] for j in range(d)}), dtype=float)
    lp0 = sum(priors[j].logpdf(starts[:, j]) for j in range(d))
    lpost0 = np.where(np.isfinite(ll0) & np.isfinite(lp0), ll0 + lp0, -np.inf)
    top_idx = np.argsort(lpost0)[::-1][:n_starts]

    def _neg_lpost(theta: np.ndarray) -> float:
        lp = 0.0
        for j, p in enumerate(priors):
            if not math.isfinite(v := float(p.logpdf(np.array([theta[j]]))[0])):
                return 1e30
            lp += v
        ll = float(np.asarray(loglik_fn({names[j]: np.array([theta[j]]) for j in range(d)})).ravel()[0])
        return -(lp + ll) if math.isfinite(ll) else 1e30

    best_x = starts[top_idx[0]].copy()
    best_val = float(-lpost0[top_idx[0]]) if math.isfinite(lpost0[top_idx[0]]) else 1e30
    modes: list[dict[str, Any]] = []
    for idx in top_idx:
        res = optimize.minimize(_neg_lpost, starts[idx], method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-4})
        modes.append({"log_post": round(float(-res.fun), 4), "success": bool(res.success)})
        if float(res.fun) < best_val:
            best_val, best_x = float(res.fun), np.asarray(res.x, dtype=float)
    return {"map_params": {names[j]: float(best_x[j]) for j in range(d)}, "map_vector": best_x, "map_log_post": float(-best_val), "starts_summary": modes}


def amis_imis(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None, priors: list[PriorSpec], *,
    n_init: int = 8000, n_steps: int = 5, n_batch: int = 2000, n_post: int = 500, ess_target: float = 600.0,
    max_wall_s: float | None = None, early_stop_flat_ess: bool = False, verbose: bool = False, seed: int = 42,
    loglik_fn_spec: str | None = None, run_dir: str | Path | None = None, compute_mode: str = "env",
    chunk_size: int = 256, cpu_seconds_threshold: float = 120.0, max_core_hours: float | None = None, _compute_module: Any | None = None,
) -> dict[str, Any]:
    """Vectorized Adaptive Mixture Importance Sampling (IMIS) with full convergence diagnostics."""
    if loglik_fn is None and not (loglik_fn_spec and run_dir is not None):
        raise ValueError("amis_imis requires either loglik_fn or (loglik_fn_spec + run_dir)")
    rng, t_start, d, names = np.random.default_rng(seed), time.monotonic(), len(priors), [p.name for p in priors]
    compute_batches: list[dict[str, Any]] = []

    def _eval_loglik(params_dict: dict[str, np.ndarray], tag: str) -> np.ndarray:
        n_pts = len(next(iter(params_dict.values())))
        if loglik_fn_spec and run_dir is not None:
            from v3.lib.compute import burst_map
            cs, pilot_n = max(1, int(chunk_size)), min(4, max(1, int(chunk_size)), n_pts)
            spans = [(0, pilot_n), *((i, min(i + cs, n_pts)) for i in range(pilot_n, n_pts, cs))]
            chunks = [{k: np.asarray(v[a:b], dtype=float).tolist() for k, v in params_dict.items()} for a, b in spans]
            res_chunks, cmeta = burst_map(
                loglik_fn_spec, chunks, run_dir=run_dir, mode=compute_mode, pilot_fn=None,
                cpu_seconds_threshold=cpu_seconds_threshold, min_burst_items=4,
                max_core_hours=max_core_hours, purpose=f"amis_imis:{tag}", _compute_module=_compute_module,
            )
            compute_batches.append({"stage": tag, **cmeta})
            parsed = [np.asarray(raw_r, dtype=float) for raw_r in res_chunks]
            for idx_c, (arr, (a, b)) in enumerate(zip(parsed, spans)):
                if arr.ndim != 1 or arr.shape[0] != (b - a):
                    raise ValueError(f"amis_imis chunk {idx_c} returned shape {arr.shape}, expected ({b - a},)")
            return np.concatenate(parsed)
        assert loglik_fn is not None
        arr = np.asarray(loglik_fn(params_dict), dtype=float)
        if arr.ndim != 1 or arr.shape[0] != n_pts:
            raise ValueError(f"loglik_fn returned shape {arr.shape}, expected ({n_pts},)")
        return arr

    X0 = np.column_stack([p.sample(n_init, rng) for p in priors])
    prior_draws = {names[j]: X0[:, j].copy() for j in range(d)}
    ll0, n_lik_evals = _eval_loglik(prior_draws, "init"), int(n_init)
    lp0 = sum(priors[j].logpdf(X0[:, j]) for j in range(d))
    scale_mu, scale_sd = X0.mean(axis=0), np.maximum(X0.std(axis=0), 1e-9)
    X_all, ll_all, lp_all, comps, n_total = X0, ll0, lp0, [], n_init

    def _compute_weights() -> tuple[np.ndarray, np.ndarray, float]:
        Z = (X_all - scale_mu) / scale_sd
        log_jac = -float(np.sum(np.log(scale_sd)))
        stacked = np.vstack([
            lp_all + math.log(n_init / n_total),
            *(stats.multivariate_normal.logpdf(Z, mean=mz, cov=cz, allow_singular=True) + log_jac + math.log(nk / n_total) for mz, cz, nk in comps),
        ])
        m = np.max(stacked, axis=0)
        log_w = np.where(np.isfinite(ll_all) & np.isfinite(lp_all), lp_all + ll_all - (m + np.log(np.sum(np.exp(stacked - m), axis=0))), -np.inf)
        lw_max = float(np.max(log_w))
        if not math.isfinite(lw_max):
            return np.zeros(len(log_w), dtype=float), log_w, 0.0
        w = np.exp(log_w - lw_max)
        if not (math.isfinite(w_sum := float(w.sum())) and w_sum > 0.0):
            return np.zeros(len(log_w), dtype=float), log_w, 0.0
        w /= w_sum
        return w, log_w, float(1.0 / np.sum(w ** 2))

    w, log_w, ess = _compute_weights()
    ess_history = [round(ess, 2)]
    stopped_reason = "zero_mass" if float(w.sum()) <= 0.0 else ("ess_target" if ess >= ess_target else "max_steps")
    for step in range(n_steps):
        if ess >= ess_target or float(w.sum()) <= 0.0:
            stopped_reason = "ess_target" if ess >= ess_target else "zero_mass"
            break
        if max_wall_s is not None and (time.monotonic() - t_start) >= float(max_wall_s):
            stopped_reason = "max_wall_s"
            break
        Z = (X_all - scale_mu) / scale_sd
        mu_new = 0.5 * Z[int(np.argmax(w))] + 0.5 * np.sum(w[:, None] * Z, axis=0)
        diff = Z - mu_new
        cov_new = (diff.T * w) @ diff + 0.05 * np.eye(d)
        cov_new = 0.5 * (cov_new + cov_new.T)
        X_new = scale_mu + rng.multivariate_normal(mu_new, cov_new, size=n_batch) * scale_sd
        lp_new = sum(priors[j].logpdf(X_new[:, j]) for j in range(d))
        valid, ll_new = np.isfinite(lp_new), np.full(n_batch, -np.inf, dtype=float)
        if np.any(valid):
            ll_new[valid] = _eval_loglik({names[j]: X_new[valid, j] for j in range(d)}, f"step_{step + 1}")
            n_lik_evals += int(np.sum(valid))
        comps.append((mu_new, cov_new, n_batch))
        n_total += n_batch
        X_all, ll_all, lp_all = np.vstack([X_all, X_new]), np.concatenate([ll_all, ll_new]), np.concatenate([lp_all, lp_new])
        w, log_w, ess = _compute_weights()
        ess_history.append(round(ess, 2))
        elapsed = time.monotonic() - t_start
        if verbose or elapsed >= 5.0:
            print(f"[calib] step {step + 1}/{n_steps}: ess={ess:.1f} lik_evals={n_lik_evals} sec_per_1k={1000.0 * elapsed / max(n_lik_evals, 1):.2f} elapsed={elapsed:.1f}s", flush=True)
        if early_stop_flat_ess and step >= 3 and len(ess_history) >= 4 and ess < 10.0 and max(ess_history[-3:]) <= max(ess_history[-4] * 1.10, 2.0):
            stopped_reason = "flat_ess_stalled"
            break
    stopped_reason = "ess_target" if ess >= ess_target else ("zero_mass" if float(w.sum()) <= 0.0 else stopped_reason)

    degenerate = float(w.sum()) <= 0.0 or ess <= 0.0
    if degenerate:
        post_draws, rhats, n_unique_post = {names[j]: np.array([], dtype=float) for j in range(d)}, np.full(d, float("nan"), dtype=float), 0
    else:
        idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n_post)) / n_post), len(w) - 1)
        post_draws, rhats, n_unique_post = {names[j]: X_all[idx, j].copy() for j in range(d)}, _split_batch_rhat(X_all, w, rng=rng), int(len(np.unique(idx)))
    rhat_max_val = float(np.nanmax(rhats)) if np.any(np.isfinite(rhats)) else (float("inf") if np.any(np.isposinf(rhats)) else float("nan"))
    elapsed_tot = time.monotonic() - t_start
    out: dict[str, Any] = {
        "degenerate": degenerate, "posterior_draws": post_draws, "prior_draws": prior_draws,
        "all_draws": {names[j]: X_all[:, j] for j in range(d)}, "weights": w,
        "ess": round(ess, 2), "n_total_evals": int(n_total), "n_lik_evals": int(n_lik_evals),
        "n_post": int(0 if degenerate else n_post), "n_unique_post": n_unique_post, "pareto_k": _pareto_khat(log_w),
        "rhat_max": round(rhat_max_val, 4) if math.isfinite(rhat_max_val) else rhat_max_val,
        "rhat_by_param": {names[j]: (round(float(rhats[j]), 4) if math.isfinite(float(rhats[j])) else float(rhats[j])) for j in range(d)},
        "stopped_reason": stopped_reason, "ess_history": ess_history,
        "wall_seconds": round(elapsed_tot, 3), "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(n_lik_evals, 1), 3),
    }
    if compute_batches:
        out["compute_telemetry"] = compute_batches
    return out


def identifiability_report(
    priors: list[PriorSpec], prior_draws: dict[str, np.ndarray], all_draws: dict[str, np.ndarray],
    weights: np.ndarray, *, n_train_obs: int, n_effective_streams: int | None = None,
) -> dict[str, Any]:
    """Audit parameter parsimony and prior-to-posterior variance contraction (1 - Var_post/Var_prior)."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
        raise ValueError("identifiability_report requires finite, non-negative weights with positive total mass")
    w = w / float(np.sum(w))
    per_param, constrained, partial, prior_dom, bound_hits = {}, [], [], [], []
    for p in priors:
        xp, xa = np.asarray(prior_draws[p.name], dtype=float), np.asarray(all_draws[p.name], dtype=float)
        pr_mean, pr_var = _wmean_var(xp)
        po_mean, po_var = _wmean_var(xa, w)
        contraction = max(0.0, 1.0 - (po_var / pr_var)) if pr_var > 1e-24 else 0.0
        order = np.argsort(xa)
        cdf, last = np.cumsum(w[order]), len(xa) - 1
        q025, q50, q975 = (float(xa[order[min(int(np.searchsorted(cdf, q)), last)]]) for q in (0.025, 0.50, 0.975))
        lo, hi = p._bounds()
        b_mass = 0.0
        if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
            span = hi - lo
            b_mass = max(float(np.sum(w[xa <= lo + 0.02 * span])), float(np.sum(w[xa >= hi - 0.02 * span])))
            if b_mass >= 0.25:
                bound_hits.append(f"{p.name} ({b_mass:.0%} near bound)")
        status, bucket = ("data_constrained", constrained) if contraction >= 0.50 else (("partially_identified", partial) if contraction >= 0.20 else ("prior_dominated", prior_dom))
        bucket.append(p.name)
        per_param[p.name] = {
            "prior_mean": round(pr_mean, 6), "prior_sd": round(math.sqrt(max(pr_var, 0.0)), 6),
            "post_mean": round(po_mean, 6), "post_median": round(q50, 6),
            "post_sd": round(math.sqrt(max(po_var, 0.0)), 6), "post_95ci": [round(q025, 6), round(q975, 6)],
            "variance_contraction": round(contraction, 3), "boundary_mass": round(b_mass, 3),
            "identifiability": status, "source": p.source,
        }
    n_free = len(priors)
    return {
        "n_free_params": n_free, "n_train_obs": int(n_train_obs),
        "n_effective_streams": int(n_effective_streams) if n_effective_streams is not None else None,
        "obs_per_param": round(n_train_obs / max(n_free, 1), 2),
        "n_data_constrained": len(constrained), "n_partially_identified": len(partial),
        "n_prior_dominated": len(prior_dom), "fraction_prior_dominated": round(len(prior_dom) / max(n_free, 1), 3),
        "data_constrained_params": constrained, "partially_identified_params": partial,
        "prior_dominated_params": prior_dom, "boundary_hits": bound_hits, "parameters": per_param,
    }


def weighted_interval_score(
    observed: np.ndarray | list[float], median: np.ndarray | list[float],
    ci95_low: np.ndarray | list[float], ci95_high: np.ndarray | list[float], *,
    ci50_low: np.ndarray | list[float] | None = None, ci50_high: np.ndarray | list[float] | None = None, log_scale: bool = False,
) -> dict[str, float]:
    """Proper Weighted Interval Score (Bracher et al. 2021): WIS = dispersion + underprediction + overprediction."""
    tx = (lambda a: np.log1p(np.maximum(np.asarray(a, dtype=float), 0.0))) if log_scale else (lambda a: np.asarray(a, dtype=float))
    y, m, l95, u95 = tx(observed), tx(median), tx(ci95_low), tx(ci95_high)
    intervals = [(0.05, np.minimum(l95, u95), np.maximum(l95, u95))]
    if ci50_low is not None and ci50_high is not None:
        l50, u50 = tx(ci50_low), tx(ci50_high)
        intervals.append((0.50, np.minimum(l50, u50), np.maximum(l50, u50)))
    denom = len(intervals) + 0.5
    disp = np.zeros_like(y, dtype=float)
    under, over = 0.5 * np.maximum(y - m, 0.0), 0.5 * np.maximum(m - y, 0.0)
    for alpha, lo, hi in intervals:
        disp, under, over = disp + (alpha / 2.0) * (hi - lo), under + np.maximum(y - hi, 0.0), over + np.maximum(lo - y, 0.0)
    d_m, u_m, o_m = (float(np.mean(arr / denom)) if y.size else 0.0 for arr in (disp, under, over))
    return {"wis": round(d_m + u_m + o_m, 6), "dispersion": round(d_m, 6), "underprediction": round(u_m, 6), "overprediction": round(o_m, 6)}


def residual_autocorr_lag1(observed: np.ndarray | list[float], modeled: np.ndarray | list[float]) -> float | None:
    """Lag-1 autocorrelation of ordered residuals (modeled - observed)."""
    y, m = np.asarray(observed, dtype=float), np.asarray(modeled, dtype=float)
    if y.size < 4:
        return None
    res = m - y
    if float(np.std(res[:-1])) <= 1e-12 or float(np.std(res[1:])) <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    return round(corr, 4) if math.isfinite(corr) else None


def prior_predictive_check(
    sim_fn: Callable[[dict[str, np.ndarray]], np.ndarray | dict[str, np.ndarray]], priors: list[PriorSpec],
    observed_targets: np.ndarray | dict[str, float | np.ndarray], *, n_draws: int = 250, seed: int = 42,
) -> dict[str, Any]:
    """Prior pushforward check: verify priors bracket observed targets before full sampling."""
    rng = np.random.default_rng(seed)
    sim_out = sim_fn({p.name: p.sample(n_draws, rng) for p in priors})
    pairs: list[tuple[str, np.ndarray, float]] = []
    if isinstance(sim_out, dict) and isinstance(observed_targets, dict):
        for k, obs_v in observed_targets.items():
            if k not in sim_out:
                continue
            sv, ov = np.asarray(sim_out[k], dtype=float), np.asarray(obs_v, dtype=float)
            pairs.extend([(str(k), sv, float(ov))] if ov.ndim == 0 else [(f"{k}[{i}]", sv[:, i], float(ov.ravel()[i])) for i in range(ov.size)])
    else:
        sv = np.asarray(sim_out, dtype=float)
        sv = sv[:, None] if sv.ndim == 1 else sv
        ov = np.asarray(observed_targets, dtype=float).ravel()
        pairs = [(f"target_{i}", sv[:, i], float(ov[i])) for i in range(ov.size)]

    per_target, unreached, finite_fracs, n_cov = {}, [], [], 0
    for name, sim_col, obs_val in pairs:
        arr = np.asarray(sim_col, dtype=float).ravel()
        fin = arr[np.isfinite(arr)]
        ff = float(fin.size / max(arr.size, 1))
        finite_fracs.append(ff)
        if fin.size < 5:
            unreached.append(name)
            per_target[name] = {"observed": float(obs_val), "finite_frac": round(ff, 3), "covered": False}
            continue
        q025, q50, q975 = (float(x) for x in np.quantile(fin, [0.025, 0.5, 0.975]))
        cov = bool(q025 - 1e-9 <= obs_val <= q975 + 1e-9)
        n_cov += int(cov)
        if not cov:
            unreached.append(name)
        per_target[name] = {"observed": round(float(obs_val), 6), "prior_q025": round(q025, 6), "prior_median": round(q50, 6), "prior_q975": round(q975, 6), "finite_frac": round(ff, 3), "covered": cov}

    n_tot = len(pairs)
    cov_frac, min_fin = ((n_cov / n_tot) if n_tot > 0 else 0.0), (min(finite_fracs) if finite_fracs else 1.0)
    return {"status": "ok" if (cov_frac >= 0.70 and min_fin >= 0.90) else "prior_mismatch", "n_draws": int(n_draws), "n_targets": n_tot, "n_covered": n_cov, "coverage_frac": round(cov_frac, 3), "min_finite_frac": round(min_fin, 3), "unreached_targets": unreached[:20], "targets": per_target}


def synthetic_recovery_check(
    sim_single_fn: Callable[[dict[str, float], np.random.Generator], Any],
    make_loglik_fn: Callable[[Any], Callable[[dict[str, np.ndarray]], np.ndarray]],
    priors: list[PriorSpec], *, n_reps: int = 2, n_init: int = 1500, n_steps: int = 2, n_batch: int = 500, seed: int = 101,
) -> dict[str, Any]:
    """Synthetic-data parameter recovery (shrinkage & z-score) to catch likelihood bugs before fitting real data."""
    rng, names = np.random.default_rng(seed), [p.name for p in priors]
    prior_ref = {p.name: p.sample(4000, rng) for p in priors}
    prior_var = {nm: max(float(np.var(prior_ref[nm])), 1e-12) for nm in names}
    q_lo, q_hi = {nm: float(np.quantile(prior_ref[nm], 0.15)) for nm in names}, {nm: float(np.quantile(prior_ref[nm], 0.85)) for nm in names}
    per_param_reps: dict[str, list[dict[str, float]]] = {nm: [] for nm in names}
    rep_ess: list[float] = []
    for rep in range(max(1, int(n_reps))):
        theta_true = {nm: float(rng.uniform(q_lo[nm], q_hi[nm])) for nm in names}
        res = amis_imis(make_loglik_fn(sim_single_fn(theta_true, rng)), priors, n_init=n_init, n_steps=n_steps, n_batch=n_batch, n_post=300, ess_target=300.0, seed=seed + 17 * (rep + 1))
        rep_ess.append(float(res["ess"]))
        for nm in names:
            mu, var = _wmean_var(res["all_draws"][nm], res["weights"])
            var = max(var, 1e-12)
            per_param_reps[nm].append({
                "truth": round(theta_true[nm], 6), "post_mean": round(mu, 6),
                "shrinkage": round(max(0.0, min(1.0, 1.0 - var / prior_var[nm])), 3),
                "z_score": round((mu - theta_true[nm]) / math.sqrt(var), 3),
            })
    summary, flagged_bias, poorly_id = {}, [], []
    for nm, rs in per_param_reps.items():
        mean_s, max_z = float(np.mean([r["shrinkage"] for r in rs])), float(np.max([abs(r["z_score"]) for r in rs]))
        cls = "overfit_or_biased" if (mean_s >= 0.35 and max_z > 3.0) else ("prior_likelihood_conflict" if (mean_s < 0.25 and max_z > 3.0) else ("poorly_identified" if mean_s < 0.25 else "well_recovered"))
        if cls in ("overfit_or_biased", "prior_likelihood_conflict"):
            flagged_bias.append(nm)
        elif cls == "poorly_identified":
            poorly_id.append(nm)
        summary[nm] = {"mean_shrinkage": round(mean_s, 3), "max_abs_z": round(max_z, 3), "status": cls, "replicates": rs}
    return {
        "recovery_ok": not flagged_bias, "n_reps": int(max(1, n_reps)),
        "min_rep_ess": round(min(rep_ess), 1) if rep_ess else 0.0,
        "flagged_biased_params": flagged_bias, "poorly_identified_params": poorly_id, "parameters": summary,
    }


def ratio_persistence_baseline(train_target: np.ndarray, train_index: np.ndarray, holdout_index: np.ndarray) -> np.ndarray:
    """Conditional ratio-persistence baseline: median(train_target/train_index) * holdout_index."""
    t_y, t_x, h_x = np.asarray(train_target, dtype=float), np.asarray(train_index, dtype=float), np.asarray(holdout_index, dtype=float)
    valid = np.isfinite(t_y) & np.isfinite(t_x) & (np.abs(t_x) > 1e-12)
    return (float(np.median(t_y[valid] / t_x[valid])) * h_x) if np.any(valid) else np.zeros_like(h_x, dtype=float)


def score_holdout(
    rows: list[dict[str, Any]], *, naive_by_key: dict[tuple[Any, str, str], float] | None = None, write_csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score pooled & per-stream holdout accuracy vs naive persistence, flagging trend reversals & bias."""
    if write_csv_path is not None:
        p = Path(write_csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    by_stream: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if str(r.get("split", "")).lower() in ("holdout", "test", "validation", "oos"):
            met, st = str(r["metric"]), str(r.get("stratum") or "national")
            by_stream.setdefault(f"{met}[{st}]" if st.lower() not in ("national", "all", "total") else met, []).append(r)

    norm_naive = {(str(kp), str(ks or "national"), str(km)): float(val) for (kp, ks, km), val in (naive_by_key or {}).items()}
    streams_out: dict[str, dict[str, Any]] = {}
    tot_abs_err = tot_obs = tot_naive_err = tot_naive_obs = tot_matched_mod_err = 0.0
    n_in_ci = n_tot = n_naive_rows = n_beats_naive = n_with_naive = 0
    for sk, rlist in sorted(by_stream.items()):
        obs, mod, lo, hi = (np.array([float(r[k]) for r in rlist], float) for k in ("observed", "modeled", "ci_low", "ci_high"))
        obs_sum = float(np.sum(np.abs(obs)))
        wape = float(np.sum(np.abs(mod - obs)) / obs_sum) if obs_sum > 1e-12 else None
        cov = int(np.sum((obs >= lo - 1e-9) & (obs <= hi + 1e-9)))
        n_in_ci, n_tot, tot_abs_err, tot_obs = n_in_ci + cov, n_tot + len(obs), tot_abs_err + float(np.sum(np.abs(mod - obs))), tot_obs + obs_sum
        wis_lin, wis_log = weighted_interval_score(obs, mod, lo, hi, log_scale=False), weighted_interval_score(obs, mod, lo, hi, log_scale=True)
        rec: dict[str, Any] = {
            "n": len(obs), "wape": round(wape, 4) if wape is not None else None,
            "mape": round(float(np.mean(np.abs(mod - obs) / np.maximum(np.abs(obs), 1e-12))), 4) if obs.size else None,
            "rmse": round(float(np.sqrt(np.mean((mod - obs) ** 2))), 4) if obs.size else None,
            "bias": round(float(np.mean((mod - obs) / np.maximum(np.abs(obs), 1e-12))), 4) if obs.size else None,
            "ci_coverage": f"{cov}/{len(obs)}", "wis": wis_lin["wis"], "wis_dispersion": wis_lin["dispersion"],
            "wis_underprediction": wis_lin["underprediction"], "wis_overprediction": wis_lin["overprediction"], "log_wis": wis_log["wis"],
        }
        if len(rlist) >= 3:
            try:
                ord_idx = np.argsort([float(r["period"]) for r in rlist])
            except (ValueError, TypeError):
                ord_idx = np.argsort([str(r["period"]) for r in rlist])
            if abs(obs[ord_idx[0]]) > 1e-12 and abs(mod[ord_idx[0]]) > 1e-12:
                oc = float((obs[ord_idx[-1]] - obs[ord_idx[0]]) / abs(obs[ord_idx[0]]))
                mc = float((mod[ord_idx[-1]] - mod[ord_idx[0]]) / abs(mod[ord_idx[0]]))
                rec.update({"obs_trend_pct": round(100.0 * oc, 1), "mod_trend_pct": round(100.0 * mc, 1), "trend_reversed": bool((oc > 0.05 and mc < -0.05) or (oc < -0.05 and mc > 0.05))})
            if len(rlist) >= 4 and (ac1 := residual_autocorr_lag1(obs[ord_idx], mod[ord_idx])) is not None:
                rec["lag1_resid_autocorr"] = ac1
        if norm_naive:
            nvs = [norm_naive[k] for r in rlist if (k := (str(r["period"]), str(r.get("stratum") or "national"), str(r["metric"]))) in norm_naive]
            if len(nvs) == len(obs) and obs_sum > 1e-12:
                nv = np.array(nvs, float)
                nwape, nwis = float(np.sum(np.abs(nv - obs)) / obs_sum), weighted_interval_score(obs, nv, nv, nv, log_scale=False)["wis"]
                tot_naive_err, tot_matched_mod_err, tot_naive_obs, n_naive_rows = tot_naive_err + float(np.sum(np.abs(nv - obs))), tot_matched_mod_err + float(np.sum(np.abs(mod - obs))), tot_naive_obs + obs_sum, n_naive_rows + len(obs)
                beats = bool(wape is not None and wape < nwape)
                rec.update({"naive_wape": round(nwape, 4), "beats_naive": beats, **({"relative_wis_vs_naive": round(wis_lin["wis"] / nwis, 4)} if nwis > 1e-12 else {})})
                n_with_naive, n_beats_naive = n_with_naive + 1, n_beats_naive + int(beats)
        streams_out[sk] = rec

    summary: dict[str, Any] = {"n_holdout_rows": n_tot, "pooled_wape": round(tot_abs_err / tot_obs, 4) if (n_tot > 0 and tot_obs > 1e-12) else None, "ci_coverage": f"{n_in_ci}/{n_tot}", "ci_coverage_pct": round(100.0 * n_in_ci / n_tot, 1) if n_tot > 0 else None, "streams": streams_out}
    if n_with_naive > 0 and tot_naive_obs > 1e-12:
        summary.update({"naive_pooled_wape": round(tot_naive_err / tot_naive_obs, 4), "matched_model_pooled_wape": round(tot_matched_mod_err / tot_naive_obs, 4), "naive_matched_rows": f"{n_naive_rows}/{n_tot}", "streams_beating_naive": f"{n_beats_naive}/{n_with_naive}"})
    return summary


def free_run_vs_filtered_audit(
    observed: np.ndarray | list[float], free_run_draws: np.ndarray, filtered_draws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit unconditioned free-run trajectory skill separately from one-step-ahead filtered fits."""
    obs, fr = np.asarray(observed, dtype=float), np.atleast_2d(np.asarray(free_run_draws, dtype=float))
    if obs.ndim != 1 or fr.shape[1] != obs.shape[0] or obs.size < 2:
        raise ValueError("observed must be 1D (T>=2) and free_run_draws must have shape (D, T)")
    if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(fr))):
        raise ValueError("observed and free_run_draws must contain only finite numeric values")

    def _score(draws: np.ndarray) -> dict[str, float]:
        med = np.median(draws, axis=0)
        q025, q25, q75, q975 = np.percentile(draws, [2.5, 25.0, 75.0, 97.5], axis=0)
        r2 = 1.0 - float(np.sum((obs - med) ** 2)) / max(float(np.sum((obs - float(np.mean(obs))) ** 2)), 1e-12)
        wape = float(np.sum(np.abs(obs - med)) / max(float(np.sum(np.abs(obs))), 1e-12))
        return {
            "r2": round(r2, 4), "wape": round(wape, 4),
            "wis": round(weighted_interval_score(obs, med, q025, q975, ci50_low=q25, ci50_high=q75)["wis"], 4),
            "wis_log": round(weighted_interval_score(obs, med, q025, q975, ci50_low=q25, ci50_high=q75, log_scale=True)["wis"], 4),
        }

    fr_m = _score(fr)
    out: dict[str, Any] = {"n_periods": int(obs.size), "free_run": fr_m, "damping_masked": False}
    if filtered_draws is not None:
        fl = np.atleast_2d(np.asarray(filtered_draws, dtype=float))
        if fl.shape[1] != obs.shape[0] or not np.all(np.isfinite(fl)):
            raise ValueError("filtered_draws must be finite and match observed length")
        fl_m = _score(fl)
        gap_r2 = round(fl_m["r2"] - fr_m["r2"], 4)
        out.update({"filtered": fl_m, "filtering_r2_inflation": gap_r2, "damping_masked": bool(gap_r2 >= 0.30 and fr_m["r2"] < 0.25)})
    return out


def check_step_halving_convergence(
    eval_fn: Callable[[float], dict[str, float]] | None = None, dt_base: float | None = None, *,
    time_discretization: str = "fixed_dt", rtol: float = 0.10, atol: float = 1e-6, margin_tol: float = 0.20,
    decision_margin: float | None = None, mcse_by_metric: dict[str, float] | None = None, mcse_z: float = 3.0, note: str = "",
) -> dict[str, Any]:
    """Host-verifiable numerical discretization / solver-tolerance convergence check."""
    td_mode = str(time_discretization or "fixed_dt").strip().lower()
    if td_mode in ("structural", "exact_discrete"):
        return {"time_discretization": td_mode, "applicable": False, "passed": True, "note": note or f"Time discretization '{td_mode}' is structurally defined; dt/2 halving not applicable."}
    if eval_fn is None or dt_base is None:
        if td_mode == "adaptive":
            return {"time_discretization": "adaptive", "applicable": False, "passed": True, "note": note or "Adaptive ODE error-controlled solver used."}
        raise ValueError("eval_fn and dt_base are required for fixed_dt convergence checking")

    dt_b = float(dt_base)
    if not (math.isfinite(dt_b) and dt_b > 0.0):
        raise ValueError(f"dt_base must be finite and > 0, got {dt_base!r}")
    dt_h = dt_b * (0.1 if td_mode == "adaptive" else 0.5)
    vals_b, vals_h = {str(k): float(v) for k, v in eval_fn(dt_b).items()}, {str(k): float(v) for k, v in eval_fn(dt_h).items()}
    common = sorted(set(vals_b) & set(vals_h))
    if not common:
        raise ValueError("eval_fn(dt_base) and eval_fn(dt_half) returned no overlapping metric keys")

    per_metric, max_rel, max_margin_frac, all_ok = {}, 0.0, None, True
    for k in common:
        vb, vh = vals_b[k], vals_h[k]
        if not (math.isfinite(vb) and math.isfinite(vh)):
            all_ok, max_rel = False, float("inf")
            per_metric[k] = {"base": vb, "half": vh, "abs_diff": float("inf"), "rel_diff": float("inf"), "passed": False}
            continue
        adiff, scale = abs(vh - vb), max(abs(vb), abs(vh))
        rdiff = (adiff / scale) if scale > atol else 0.0
        max_rel = max(max_rel, rdiff)
        passed_k = adiff <= (float(atol) + float(rtol) * scale + max(0.0, float(mcse_z) * float((mcse_by_metric or {}).get(k, 0.0))))
        if not passed_k and decision_margin is not None and math.isfinite(float(decision_margin)) and abs(float(decision_margin)) > atol:
            mfrac = adiff / abs(float(decision_margin))
            max_margin_frac = mfrac if max_margin_frac is None else max(max_margin_frac, mfrac)
            passed_k = mfrac <= float(margin_tol)
        all_ok = all_ok and passed_k
        per_metric[k] = {"base": round(vb, 8), "half": round(vh, 8), "abs_diff": round(adiff, 8), "rel_diff": round(rdiff, 6), "passed": passed_k}

    out: dict[str, Any] = {
        "time_discretization": td_mode, "applicable": True, "dt_base": dt_b, "dt_half": dt_h,
        "rtol": float(rtol), "atol": float(atol), "compared_metrics": common,
        "values_base": {k: per_metric[k]["base"] for k in common}, "values_half": {k: per_metric[k]["half"] for k in common},
        "per_metric": per_metric, "max_rel_diff": round(max_rel, 6) if math.isfinite(max_rel) else float("inf"), "passed": bool(all_ok),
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


def project_sweep_seconds(sec_per_1k_evals: float, n_evals: int, *, n_jobs: int = 1, n_workers: int = 1) -> float:
    """Project wall-clock seconds for a multi-fold/multi-hypothesis calibration sweep."""
    jobs = max(1, int(n_jobs))
    return round(max(0.0, float(sec_per_1k_evals)) * (max(0, int(n_evals)) / 1000.0) * math.ceil(jobs / max(1, min(jobs, int(n_workers)))), 2)


def _available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else max(1, int(os.cpu_count() or 2))
    except OSError:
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
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    return getattr(fn, "__module__", None) != "__main__" or bool(main_file and Path(str(main_file)).is_file())


def run_parallel(fn: Callable[[Any], Any], items: list[Any], *, max_workers: int | None = None) -> list[Any]:
    """Run independent compute items across CPU cores with safe sequential fallback."""
    seq = list(items)
    workers = min(len(seq), _available_cpus() if max_workers is None else max(1, int(max_workers)))
    sm = multiprocessing.get_start_method(allow_none=True) or ("fork" if sys.platform.startswith("linux") else "spawn")
    if len(seq) <= 1 or workers <= 1 or (sm != "fork" and not _is_spawn_importable(fn)):
        return [fn(x) for x in seq]
    try:
        pickle.dumps((fn, seq))
        ex = concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_parallel_worker_init)
    except Exception:
        return [fn(x) for x in seq]
    with ex:
        return list(ex.map(fn, seq))


# --- v4 Lean Primitives: 2-Stage Prior Propagation, Pre-Lock Sanity Suite, & SMC ---

def _prior_ref_var(spec: PriorSpec) -> float | None:
    if spec.dist == "uniform":
        lo, hi = spec._bounds()
        return ((hi - lo) ** 2) / 12.0 if (math.isfinite(lo) and math.isfinite(hi)) else None
    if spec.dist == "normal":
        return spec.b ** 2
    if spec.dist == "gamma":
        return (spec.a * spec.b) ** 2
    if spec.dist == "beta":
        ab = spec.a + spec.b
        return (spec.a * spec.b) / ((ab ** 2) * (ab + 1.0)) if ab > 0.0 else None
    if spec.dist == "lognormal":
        s2 = spec.b ** 2
        return (math.exp(s2) - 1.0) * (spec.a ** 2) * math.exp(s2) if s2 < 350.0 else None
    return None


def propagate_stage1_priors(
    stage1_posteriors: Mapping[str, Any], *, variance_inflation: float = 1.25,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    stage1_prior_sd: Mapping[str, float] | None = None, stage1_priors: Sequence[PriorSpec] | None = None,
    min_contraction: float = 0.15, weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert Stage-1 micro/trial posterior draws or summaries into variance-inflated macro priors."""
    vi, mc_min = float(variance_inflation), float(min_contraction)
    if not (math.isfinite(vi) and vi > 0.0 and math.isfinite(mc_min) and 0.0 <= mc_min <= 1.0 and stage1_posteriors):
        raise ValueError("propagate_stage1_priors requires non-empty posteriors, variance_inflation>0, min_contraction in [0,1]")
    w_norm = None
    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be finite, non-negative, and sum to > 0")
        w_norm = w / float(np.sum(w))

    s1_map, sd_scale = {p.name: p for p in (stage1_priors or ())}, math.sqrt(vi)
    priors_list, priors_by_name, per_param, contracted_p, uncontracted_p = [], {}, {}, [], []
    for nm_raw, raw in stage1_posteriors.items():
        nm = str(nm_raw)
        lo, hi = (bounds or {}).get(nm, (None, None))
        if lo is None and hi is None and nm in s1_map:
            lo, hi = s1_map[nm]._bounds()
        lo = float(lo) if (lo is not None and math.isfinite(float(lo))) else None
        hi = float(hi) if (hi is not None and math.isfinite(float(hi))) else None
        if lo is not None and hi is not None and hi <= lo:
            raise ValueError(f"Invalid bounds for {nm!r}: [{lo}, {hi}]")

        oob_frac, clipped_var, summary_prior_sd = 0.0, None, None
        if isinstance(raw, Mapping):
            mu_v = next((raw[k] for k in ("mean", "post_mean", "median", "post_median") if raw.get(k) is not None), None)
            sd_v = next((raw[k] for k in ("sd", "post_sd") if raw.get(k) is not None), None)
            ci = (raw.get("ci_low"), raw.get("ci_high")) if (raw.get("ci_low") is not None and raw.get("ci_high") is not None) else (raw.get("post_95ci") if isinstance(raw.get("post_95ci"), (list, tuple)) and len(raw["post_95ci"]) == 2 else None)
            sd_v = ((float(ci[1]) - float(ci[0])) / (2.0 * 1.959963984540054)) if (sd_v is None and ci is not None) else sd_v
            if mu_v is None or sd_v is None or not (math.isfinite(float(mu_v)) and math.isfinite(float(sd_v)) and float(sd_v) >= 0.0):
                raise ValueError(f"Stage-1 summary for {nm!r} requires finite mean/median and non-negative sd or 95% CI")
            micro_mean, micro_sd, micro_var = float(mu_v), float(sd_v), float(sd_v) ** 2
            summary_prior_sd = float(raw["prior_sd"]) if raw.get("prior_sd") is not None else None
        else:
            arr = np.asarray(raw, dtype=float).ravel()
            fin = np.isfinite(arr)
            if int(np.sum(fin)) < 2:
                raise ValueError(f"At least 2 finite Stage-1 draws required for {nm!r}")
            vals, wv = arr[fin], None
            if w_norm is not None:
                if w_norm.size != arr.size or float(np.sum(w_norm[fin])) <= 0.0:
                    raise ValueError(f"Invalid weights for {nm!r}")
                wv = w_norm[fin] / float(np.sum(w_norm[fin]))
            oob = ((vals < lo) if lo is not None else False) | ((vals > hi) if hi is not None else False)
            oob_frac = float(np.sum(wv[oob])) if wv is not None else float(np.mean(oob))
            _, raw_var = _wmean_var(vals, wv)
            micro_mean, clipped_var = _wmean_var(np.clip(vals, lo if lo is not None else -np.inf, hi if hi is not None else np.inf), wv)
            micro_var = max(clipped_var, raw_var) if oob_frac > 0.0 else clipped_var
            micro_sd = math.sqrt(max(micro_var, 0.0))

        s2_mean = float(np.clip(micro_mean, lo if lo is not None else -np.inf, hi if hi is not None else np.inf))
        s2_sd = max(micro_sd * sd_scale, 1e-6 * max(abs(s2_mean), (hi - lo) if (lo is not None and hi is not None) else 1.0, 1.0))
        ref_cands = [
            (float(stage1_prior_sd[nm]) ** 2, "stage1_prior_sd") if (stage1_prior_sd and nm in stage1_prior_sd and math.isfinite(float(stage1_prior_sd[nm])) and float(stage1_prior_sd[nm]) > 0.0) else None,
            (summary_prior_sd ** 2, "summary_prior_sd") if (summary_prior_sd is not None and math.isfinite(summary_prior_sd) and summary_prior_sd > 0.0) else None,
            (_prior_ref_var(s1_map[nm]), "stage1_priors") if nm in s1_map else None,
            (((hi - lo) ** 2) / 12.0, "bounds_uniform_ref") if (lo is not None and hi is not None) else None,
        ]
        ref_var, basis = next(((rv, bs) for item in ref_cands if item and item[0] is not None and item[0] > 1e-24 for rv, bs in (item,)), (None, "unbounded"))
        b_coll = bool(oob_frac > 0.5 and clipped_var is not None and clipped_var <= 1e-12 * max(ref_var or 1.0, 1.0))
        contraction = 0.0 if b_coll else (max(0.0, min(1.0, 1.0 - (micro_var / ref_var))) if ref_var else None)
        contracted = bool(not b_coll and contraction is not None and contraction >= mc_min)
        (contracted_p if contracted else uncontracted_p).append(nm)
        spec = PriorSpec(name=nm, dist="normal", a=s2_mean, b=s2_sd, lo=lo, hi=hi, source=f"stage1_posterior(vi={vi:.2f},contraction={f'{contraction:.3f}' if contraction is not None else 'na'})")
        priors_list.append(spec)
        priors_by_name[nm] = spec
        per_param[nm] = {"stage1_mean": round(micro_mean, 6), "stage1_sd": round(micro_sd, 6), "stage2_mean": round(s2_mean, 6), "stage2_sd": round(s2_sd, 6), "lo": lo, "hi": hi, "oob_fraction": round(oob_frac, 4), "boundary_collapsed": b_coll, "contraction": round(contraction, 4) if contraction is not None else None, "contracted": contracted, "contraction_basis": basis}
    return {"priors": priors_list, "priors_by_name": priors_by_name, "variance_inflation": vi, "min_contraction": mc_min, "contracted_params": contracted_p, "uncontracted_params": uncontracted_p, "all_contracted": not uncontracted_p, "parameters": per_param}


def pre_lock_sanity_check(
    *, predictive_draws: np.ndarray | Mapping[str, np.ndarray] | None = None,
    state_totals: np.ndarray | Sequence[float] | None = None, expected_total: float | np.ndarray | Sequence[float] | None = None,
    observed: np.ndarray | Sequence[float] | Mapping[str, Sequence[float] | np.ndarray] | None = None,
    modeled: np.ndarray | Sequence[float] | Mapping[str, Sequence[float] | np.ndarray] | None = None,
    baseline_trajectory: np.ndarray | Sequence[float] | None = None, period: int = 1,
    tail_mean_ratio_max: float = 5.0, tail_p95_ratio_max: float = 20.0, max_conservation_err: float = 0.01,
    min_r2_ev: float = 0.0, stationary_rel_tol: float = 0.05, eps: float = 1e-9,
) -> dict[str, Any]:
    """Pre-lock sanity suite: predictive tail explosion, mass conservation, active-stratum skill, & baseline stationarity."""
    flags, checks = [], {}
    if predictive_draws is not None:
        streams = {str(k): np.asarray(v, dtype=float) for k, v in predictive_draws.items()} if isinstance(predictive_draws, Mapping) else {"draws": np.asarray(predictive_draws, dtype=float)}
        max_mr, max_pr, bad = 0.0, 0.0, []
        for nm, arr in streams.items():
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                max_mr = max_pr = float("inf")
                bad.append(nm)
                continue
            med = np.atleast_1d(np.median(arr, axis=0))
            mean = np.atleast_1d(np.mean(arr, axis=0))
            p95 = np.atleast_1d(np.percentile(arr, 95.0, axis=0))
            arr_min = np.atleast_1d(np.min(arr, axis=0))
            base_ok = (arr_min >= 0.0) & (med >= 1.0)
            mr_ok = base_ok & (mean > 0.0) & (np.abs(mean - med) > 10.0)
            pr_ok = base_ok & (p95 > 0.0) & (np.abs(p95 - med) > 25.0)
            mr = float(np.max(mean[mr_ok] / med[mr_ok])) if np.any(mr_ok) else 0.0
            pr = float(np.max(p95[pr_ok] / med[pr_ok])) if np.any(pr_ok) else 0.0
            max_mr, max_pr = max(max_mr, mr), max(max_pr, pr)
            if mr > float(tail_mean_ratio_max) or pr > float(tail_p95_ratio_max):
                bad.append(nm)
        if bad:
            flags.append("predictive_tail_explosion")
        checks["tail_explosion"] = {"passed": not bad, "max_mean_over_median": round(max_mr, 4) if math.isfinite(max_mr) else max_mr, "max_p95_over_median": round(max_pr, 4) if math.isfinite(max_pr) else max_pr, "offending_streams": bad}

    if state_totals is not None:
        st = np.asarray(state_totals, dtype=float)
        totals = np.sum(st, axis=-1) if st.ndim >= 2 else st.ravel()
        ref = totals[0] if (expected_total is None and totals.size) else np.asarray(expected_total, dtype=float)
        max_err = float(np.max(np.abs(totals - ref) / np.maximum(np.abs(ref), float(eps)))) if (totals.size and np.all(np.isfinite(totals)) and np.all(np.isfinite(ref))) else float("inf")
        ok_c = math.isfinite(max_err) and max_err <= float(max_conservation_err)
        if not ok_c:
            flags.append("conservation_violation")
        checks["conservation"] = {"passed": ok_c, "max_rel_conservation_err": round(max_err, 6) if math.isfinite(max_err) else max_err, "threshold": float(max_conservation_err)}

    if (observed is None) != (modeled is None):
        raise ValueError("observed and modeled must both be provided or both be None")
    if observed is not None and modeled is not None:
        if isinstance(observed, Mapping) and isinstance(modeled, Mapping):
            spairs = {str(k): (np.asarray(observed[k], dtype=float).ravel(), np.asarray(modeled[k], dtype=float).ravel()) for k in observed if k in modeled}
        else:
            oa, ma = np.asarray(observed, dtype=float), np.asarray(modeled, dtype=float)
            spairs = {"all": (oa.ravel(), ma.ravel())} if oa.ndim == 1 else {f"stratum_{i}": (oa[i].ravel(), ma[i].ravel()) for i in range(oa.shape[0])}
        per_s, neg_r2, bad_chg = {}, [], []
        for sname, (yo, ym) in spairs.items():
            if yo.shape != ym.shape or yo.size < 2 or not (np.all(np.isfinite(yo)) and np.all(np.isfinite(ym))):
                neg_r2.append(sname)
                per_s[sname] = {"active": True, "r2_ev": float("nan"), "change_skill": float("nan"), "trend_sign_reversed": True}
                continue
            ss_tot = float(np.sum((yo - float(np.mean(yo))) ** 2))
            if float(np.max(np.abs(yo))) <= float(eps) or ss_tot <= float(eps):
                per_s[sname] = {"active": False, "r2_ev": None, "change_skill": None, "trend_sign_reversed": False}
                continue
            r2_ev = 1.0 - float(np.sum((yo - ym) ** 2)) / ss_tot
            d_obs, d_mod = yo[1:] - yo[0], ym[1:] - ym[0]
            chg_skill = (1.0 - float(np.sum(np.abs(d_mod - d_obs))) / float(np.sum(np.abs(d_obs)))) if float(np.sum(np.abs(d_obs))) > float(eps) else 0.0
            net_o, net_m = float(yo[-1] - yo[0]), float(ym[-1] - ym[0])
            rev = bool(abs(net_o) / max(abs(float(yo[0])), float(np.mean(np.abs(yo))), float(eps)) > 0.05 and (net_o * net_m < 0.0))
            if r2_ev < float(min_r2_ev):
                neg_r2.append(sname)
            if chg_skill < 0.0 or rev:
                bad_chg.append(sname)
            per_s[sname] = {"active": True, "r2_ev": round(r2_ev, 4), "change_skill": round(chg_skill, 4), "trend_sign_reversed": rev}
        flags.extend([f for cond, f in ((neg_r2, "negative_active_r2"), (bad_chg, "change_skill_below_persistence")) if cond])
        checks["active_stratum_skill"] = {"passed": not neg_r2 and not bad_chg, "negative_r2_strata": neg_r2, "failed_change_skill_strata": bad_chg, "strata": per_s}

    if baseline_trajectory is not None:
        p, bt = max(1, int(period)), np.asarray(baseline_trajectory, dtype=float)
        bt = bt[:, None] if bt.ndim == 1 else bt
        scale = np.maximum(np.mean(np.abs(bt), axis=0), float(eps)) if (bt.shape[0] > p and np.all(np.isfinite(bt))) else None
        eff_drift = max(float(np.max(np.abs(bt[p:] - bt[:-p]) / scale)), float(np.max(np.abs(np.mean(bt[-p:], axis=0) - np.mean(bt[:p], axis=0)) / scale))) if scale is not None else float("inf")
        ok_s = math.isfinite(eff_drift) and eff_drift <= float(stationary_rel_tol)
        if not ok_s:
            flags.append("non_stationary_baseline")
        checks["stationary_baseline"] = {"passed": ok_s, "period": p, "threshold": float(stationary_rel_tol), "max_rel_drift": round(eff_drift, 6) if math.isfinite(eff_drift) else eff_drift}
    return {"passed": not flags, "flags": flags, "checks": checks}


def _weighted_quantiles(particles: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]) -> list[np.ndarray]:
    flat = particles.reshape(particles.shape[0], -1)
    order = np.argsort(flat, axis=0)
    cdf = np.cumsum(weights[order], axis=0)
    cdf[-1, :] = 1.0
    svals, cols = np.take_along_axis(flat, order, axis=0), np.arange(flat.shape[1])
    return [svals[np.argmax(cdf >= q, axis=0), cols].reshape(particles.shape[1:]) for q in qs]


def _positional_arity(fn: Callable[..., Any]) -> tuple[int, int, bool, list[str]]:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return (0, 0, True, [])
    pos = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return (sum(p.default is inspect.Parameter.empty for p in pos), len(pos), any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params), [p.name for p in pos])


def run_smc_likelihood(
    init_particles_fn: Callable[..., np.ndarray], transition_fn: Callable[..., np.ndarray],
    obs_loglik_fn: Callable[..., np.ndarray], observations: Sequence[Any] | np.ndarray, *,
    n_particles: int = 256, ess_resample_frac: float = 0.5, seed: int = 0,
) -> dict[str, Any]:
    """Vectorized bootstrap SMC / particle-filter marginal log-likelihood with systematic resampling & ESS tracking."""
    n_p, ess_frac = int(n_particles), float(ess_resample_frac)
    if n_p < 2 or not (math.isfinite(ess_frac) and 0.0 <= ess_frac <= 1.0):
        raise ValueError("run_smc_likelihood requires n_particles >= 2 and ess_resample_frac in [0, 1]")
    rng, T = np.random.default_rng(seed), len(observations)
    _, init_tot, init_var, _ = _positional_arity(init_particles_fn)
    tr_req, tr_tot, tr_var, tr_nm = _positional_arity(transition_fn)
    ob_req, ob_tot, ob_var, ob_nm = _positional_arity(obs_loglik_fn)
    tr_two = (not tr_var) and (tr_tot <= 2 or (tr_req < 3 and len(tr_nm) >= 2 and tr_nm[1].lower() in {"rng", "gen", "generator", "rand", "random"}))
    ob_three = (not ob_var) and (ob_req >= 3 or (ob_tot >= 3 and len(ob_nm) >= 3 and ob_nm[2].lower() in {"t", "step", "time", "k", "idx"}))
    particles = np.asarray(init_particles_fn(n_p) if (init_tot == 1 and not init_var) else init_particles_fn(n_p, rng), dtype=float).copy()
    if particles.ndim == 0 or particles.shape[0] != n_p:
        raise ValueError(f"init_particles_fn must return shape ({n_p}, ...), got {particles.shape}")
    sshape = particles.shape[1:]
    if T == 0:
        empty = np.empty((0, *sshape), dtype=float)
        return {"loglik": 0.0, "n_steps": 0, "n_particles": n_p, "min_ess": float(n_p), "mean_ess": float(n_p), "ess_history": np.empty(0, dtype=float), "resample_count": 0, "collapsed": False, "filtered_mean": empty, "filtered_q05": empty.copy(), "filtered_q95": empty.copy()}

    f_mean, f_q05, f_q95 = np.full((T, *sshape), np.nan), np.full((T, *sshape), np.nan), np.full((T, *sshape), np.nan)
    ess_hist, log_w, total_ll, resamples, collapsed, thresh = np.zeros(T), np.full(n_p, -math.log(n_p)), 0.0, 0, False, ess_frac * n_p
    for t in range(T):
        particles = np.asarray(transition_fn(particles, rng) if tr_two else transition_fn(particles, t, rng), dtype=float)
        if particles.shape != (n_p, *sshape):
            raise ValueError(f"transition_fn returned shape {particles.shape}, expected {(n_p, *sshape)}")
        fin = np.all(np.isfinite(particles.reshape(n_p, -1)), axis=1)
        inc_ll = np.asarray(obs_loglik_fn(particles, observations[t], t) if ob_three else obs_loglik_fn(particles, observations[t]), dtype=float).ravel()
        if inc_ll.shape != (n_p,):
            raise ValueError(f"obs_loglik_fn returned shape {inc_ll.shape}, expected ({n_p},)")
        lw_u = log_w + np.where(fin & np.isfinite(inc_ll), inc_ll, -np.inf)
        lw_max = float(np.max(lw_u))
        shifted = np.exp(lw_u - lw_max) if math.isfinite(lw_max) else np.zeros(n_p)
        s_sum = float(np.sum(shifted))
        if not (math.isfinite(lw_max) and math.isfinite(s_sum) and s_sum > 0.0):
            total_ll, collapsed = -float("inf"), True
            break
        step_lse = lw_max + math.log(s_sum)
        total_ll, log_w, w = total_ll + step_lse, lw_u - step_lse, shifted / s_sum
        ess_hist[t] = ess_t = float(1.0 / np.sum(w * w))
        alive = np.flatnonzero((w > 0.0) & fin)
        if alive.size == 0:
            total_ll, collapsed = -float("inf"), True
            break
        w_a, p_a = w[alive] / float(np.sum(w[alive])), particles[alive]
        f_mean[t] = np.tensordot(w_a, p_a, axes=(0, 0))
        f_q05[t], f_q95[t] = _weighted_quantiles(p_a, w_a, (0.05, 0.95))
        if ess_t < thresh:
            cdf = np.cumsum(w_a)
            cdf /= cdf[-1]
            particles = particles[alive[np.minimum(np.searchsorted(cdf, (rng.random() + np.arange(n_p)) / n_p, side="right"), alive.size - 1)]].copy()
            log_w.fill(-math.log(n_p))
            resamples += 1
    return {"loglik": float(total_ll), "n_steps": int(T), "n_particles": n_p, "min_ess": float(np.min(ess_hist)), "mean_ess": float(np.mean(ess_hist)), "ess_history": ess_hist, "resample_count": int(resamples), "collapsed": collapsed, "filtered_mean": f_mean, "filtered_q05": f_q05, "filtered_q95": f_q95}
