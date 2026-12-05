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

import csv
import math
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
            return (self.a, self.b)
        if self.dist == "beta":
            return (
                0.0 if self.lo is None else max(0.0, self.lo),
                1.0 if self.hi is None else min(1.0, self.hi),
            )
        if self.dist in ("lognormal", "gamma"):
            return (
                0.0 if self.lo is None else max(0.0, self.lo),
                float("inf") if self.hi is None else self.hi,
            )
        return (
            float("-inf") if self.lo is None else self.lo,
            float("inf") if self.hi is None else self.hi,
        )

    def _cdf(self, x: float) -> float:
        if not math.isfinite(x):
            return 0.0 if x < 0 else 1.0
        if self.dist == "uniform":
            return float(np.clip((x - self.a) / max(self.b - self.a, 1e-30), 0.0, 1.0))
        if self.dist == "normal":
            return float(stats.norm.cdf(x, loc=self.a, scale=self.b))
        if self.dist == "lognormal":
            return 0.0 if x <= 0 else float(stats.lognorm.cdf(x, s=self.b, scale=self.a))
        if self.dist == "beta":
            return float(stats.beta.cdf(np.clip(x, 0.0, 1.0), self.a, self.b))
        if self.dist == "gamma":
            if x <= 0:
                return 0.0
            k = 1.0 / (self.b ** 2)
            return float(stats.gamma.cdf(x, a=k, scale=self.a / k))
        raise ValueError(f"Unsupported prior dist: {self.dist}")

    def _ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 1e-12, 1.0 - 1e-12)
        if self.dist == "uniform":
            return self.a + u * (self.b - self.a)
        if self.dist == "normal":
            return stats.norm.ppf(u, loc=self.a, scale=self.b)
        if self.dist == "lognormal":
            return stats.lognorm.ppf(u, s=self.b, scale=self.a)
        if self.dist == "beta":
            return stats.beta.ppf(u, self.a, self.b)
        if self.dist == "gamma":
            k = 1.0 / (self.b ** 2)
            return stats.gamma.ppf(u, a=k, scale=self.a / k)
        raise ValueError(f"Unsupported prior dist: {self.dist}")

    def _trunc_mass(self) -> tuple[float, float, float]:
        lo, hi = self._bounds()
        c_lo = self._cdf(lo)
        c_hi = self._cdf(hi)
        mass = max(c_hi - c_lo, 1e-15)
        return c_lo, c_hi, mass

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Exact truncated inverse-CDF sampling (zero boundary point masses)."""
        c_lo, c_hi, mass = self._trunc_mass()
        if mass <= 1e-12:
            lo, hi = self._bounds()
            return rng.uniform(lo, hi, n)
        u = rng.uniform(c_lo, c_hi, n)
        return np.asarray(self._ppf(u), dtype=float)

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Exact normalized truncated log-density matching `sample()` with zero point masses."""
        x = np.asarray(x, dtype=float)
        lo, hi = self._bounds()
        inb = (x >= lo) & (x <= hi)
        lp = np.full(x.shape, -np.inf, dtype=float)
        xv = x[inb]
        if xv.size == 0:
            return lp
        _, _, mass = self._trunc_mass()
        if mass <= 1e-12 and math.isfinite(lo) and math.isfinite(hi):
            lp[inb] = -math.log(max(hi - lo, 1e-30))
            return lp
        log_z = math.log(mass)
        if self.dist == "uniform":
            lp[inb] = -math.log(max(self.b - self.a, 1e-30))
        elif self.dist == "normal":
            lp[inb] = stats.norm.logpdf(xv, loc=self.a, scale=self.b) - log_z
        elif self.dist == "lognormal":
            lp[inb] = stats.lognorm.logpdf(np.maximum(xv, 1e-300), s=self.b, scale=self.a) - log_z
        elif self.dist == "beta":
            lp[inb] = stats.beta.logpdf(np.clip(xv, 1e-12, 1.0 - 1e-12), self.a, self.b) - log_z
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
    if excess.size < 10:
        return 0.0
    try:
        c, _, _ = stats.genpareto.fit(excess, floc=0.0)
        return round(float(c), 3)
    except Exception:
        return float("nan")


def _split_batch_rhat(X: np.ndarray, w: np.ndarray, n_batches: int = 4) -> np.ndarray:
    """Split importance sample into independent batches and compute Gelman-Rubin-style R-hat."""
    n, d = X.shape
    splits = np.array_split(np.arange(n), n_batches)
    rhats = np.ones(d, dtype=float)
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
            rhats[j] = math.sqrt((W + B) / W) if W > 1e-24 else 1.0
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
    d = len(priors)
    names = [p.name for p in priors]
    compute_batches: list[dict[str, Any]] = []

    def _eval_loglik(params_dict: dict[str, np.ndarray], tag: str) -> np.ndarray:
        if loglik_fn_spec and run_dir is not None:
            from v3.lib.compute import burst_map

            n_pts = len(next(iter(params_dict.values())))
            cs = max(1, int(chunk_size))
            chunks = [
                {k: np.asarray(v[i : i + cs], dtype=float).tolist() for k, v in params_dict.items()}
                for i in range(0, n_pts, cs)
            ]
            pilot_adapter = (
                (lambda ch: np.asarray(loglik_fn({k: np.asarray(val, dtype=float) for k, val in ch.items()}), dtype=float).tolist())
                if loglik_fn is not None
                else None
            )
            res_chunks, cmeta = burst_map(
                loglik_fn_spec,
                chunks,
                run_dir=run_dir,
                mode=compute_mode,
                pilot_fn=pilot_adapter,
                cpu_seconds_threshold=cpu_seconds_threshold,
                min_burst_items=4,
                max_core_hours=max_core_hours,
                purpose=f"amis_imis:{tag}",
                _compute_module=_compute_module,
            )
            compute_batches.append({"stage": tag, **cmeta})
            return np.concatenate([np.asarray(r, dtype=float).ravel() for r in res_chunks])
        assert loglik_fn is not None
        return np.asarray(loglik_fn(params_dict), dtype=float)

    # Step 0: draw from exact truncated prior
    X0 = np.column_stack([p.sample(n_init, rng) for p in priors])
    prior_draws = {names[j]: X0[:, j].copy() for j in range(d)}
    ll0 = _eval_loglik(prior_draws, "init")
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
            w = np.full(len(log_w), 1.0 / max(len(log_w), 1))
            return w, log_w, 0.0
        w = np.exp(log_w - lw_max)
        w_sum = float(w.sum())
        w = w / w_sum if w_sum > 0 else np.full(len(w), 1.0 / len(w))
        ess = float(1.0 / np.sum(w ** 2))
        return w, log_w, ess

    w, log_w, ess = _compute_weights()

    for _step in range(n_steps):
        if ess >= ess_target:
            break
        Z = (X_all - scale_mu) / scale_sd
        top_idx = int(np.argmax(w))
        center = Z[top_idx]
        w_mean = np.sum(w[:, None] * Z, axis=0)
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

        comps.append((mu_new, cov_new, n_batch))
        n_total += n_batch
        X_all = np.vstack([X_all, X_new])
        ll_all = np.concatenate([ll_all, ll_new])
        lp_all = np.concatenate([lp_all, lp_new])
        w, log_w, ess = _compute_weights()

    # Systematic resampling of n_post posterior draws
    u = (rng.random() + np.arange(n_post)) / n_post
    idx = np.searchsorted(np.cumsum(w), u)
    idx = np.minimum(idx, len(w) - 1)
    post_draws = {names[j]: X_all[idx, j].copy() for j in range(d)}
    rhats = _split_batch_rhat(X_all, w)

    out = {
        "posterior_draws": post_draws,
        "prior_draws": prior_draws,
        "all_draws": {names[j]: X_all[:, j] for j in range(d)},
        "weights": w,
        "ess": round(ess, 2),
        "n_total_evals": int(n_total),
        "n_post": int(n_post),
        "n_unique_post": int(len(np.unique(idx))),
        "pareto_k": _pareto_khat(log_w),
        "rhat_max": round(float(np.max(rhats)), 4),
        "rhat_by_param": {names[j]: round(float(rhats[j]), 4) for j in range(d)},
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
    w = w / np.sum(w)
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
    tot_abs_err = tot_obs = tot_naive_err = 0.0
    n_in_ci = n_tot = 0
    n_beats_naive = n_with_naive = 0

    for sk, rlist in sorted(by_stream.items()):
        obs = np.array([float(r["observed"]) for r in rlist], float)
        mod = np.array([float(r["modeled"]) for r in rlist], float)
        lo = np.array([float(r["ci_low"]) for r in rlist], float)
        hi = np.array([float(r["ci_high"]) for r in rlist], float)
        wape = float(np.sum(np.abs(mod - obs)) / max(np.sum(np.abs(obs)), 1e-12))
        mape = float(np.mean(np.abs(mod - obs) / np.maximum(np.abs(obs), 1e-12)))
        rmse = float(np.sqrt(np.mean((mod - obs) ** 2)))
        bias = float(np.mean((mod - obs) / np.maximum(np.abs(obs), 1e-12)))
        cov = int(np.sum((obs >= lo - 1e-9) & (obs <= hi + 1e-9)))
        n_in_ci += cov
        n_tot += len(obs)
        tot_abs_err += float(np.sum(np.abs(mod - obs)))
        tot_obs += float(np.sum(np.abs(obs)))

        rec: dict[str, Any] = {
            "n": len(obs),
            "wape": round(wape, 4),
            "mape": round(mape, 4),
            "rmse": round(rmse, 4),
            "bias": round(bias, 4),
            "ci_coverage": f"{cov}/{len(obs)}",
        }
        try:
            ord_idx = np.argsort([float(r["period"]) for r in rlist])
            if len(ord_idx) >= 3 and abs(obs[ord_idx[0]]) > 1e-12 and abs(mod[ord_idx[0]]) > 1e-12:
                oc = float((obs[ord_idx[-1]] - obs[ord_idx[0]]) / abs(obs[ord_idx[0]]))
                mc = float((mod[ord_idx[-1]] - mod[ord_idx[0]]) / abs(mod[ord_idx[0]]))
                rec["obs_trend_pct"] = round(100.0 * oc, 1)
                rec["mod_trend_pct"] = round(100.0 * mc, 1)
                rec["trend_reversed"] = bool((oc > 0.05 and mc < -0.05) or (oc < -0.05 and mc > 0.05))
        except (ValueError, TypeError):
            pass

        if naive_by_key:
            nvs = []
            for r in rlist:
                k = (r["period"], str(r.get("stratum") or "national"), str(r["metric"]))
                if k in naive_by_key:
                    nvs.append(float(naive_by_key[k]))
            if len(nvs) == len(obs):
                nv = np.array(nvs, float)
                nwape = float(np.sum(np.abs(nv - obs)) / max(np.sum(np.abs(obs)), 1e-12))
                tot_naive_err += float(np.sum(np.abs(nv - obs)))
                rec["naive_wape"] = round(nwape, 4)
                rec["beats_naive"] = bool(wape < nwape)
                n_with_naive += 1
                if wape < nwape:
                    n_beats_naive += 1
        streams_out[sk] = rec

    summary: dict[str, Any] = {
        "n_holdout_rows": n_tot,
        "pooled_wape": round(tot_abs_err / max(tot_obs, 1e-12), 4),
        "ci_coverage": f"{n_in_ci}/{n_tot}",
        "ci_coverage_pct": round(100.0 * n_in_ci / max(n_tot, 1), 1),
        "streams": streams_out,
    }
    if n_with_naive > 0:
        summary["naive_pooled_wape"] = round(tot_naive_err / max(tot_obs, 1e-12), 4)
        summary["streams_beating_naive"] = f"{n_beats_naive}/{n_with_naive}"
    return summary
