"""Domain-agnostic vectorized Bayesian calibration, diagnostics, pre-lock sanity checks, and SMC likelihood."""
from __future__ import annotations

import atexit, concurrent.futures, contextlib, csv, hashlib, inspect, json, math, multiprocessing, os, pickle, sys, tempfile, threading, time, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from scipy import linalg, optimize, special, stats


def _prior_mode_at_lower_bound(p: PriorSpec, lo: float) -> bool:
    """Return True when the prior's mode lies at its finite lower bound `lo` (e.g. HalfNormal, Exponential, Gamma k<=1)."""
    if not math.isfinite(lo):
        return False
    dl = str(p.dist or "").strip().lower()
    if dl in ("halfnormal", "half_normal", "exponential", "exp"):
        return True
    if dl == "normal":
        return float(p.a) <= lo + 1e-12
    if dl == "gamma":
        # PriorSpec('gamma', mean, cv): shape k = 1 / cv^2; mode is at 0 when k <= 1 (cv >= 1)
        return lo <= 1e-12 and (1.0 / max(float(p.b) ** 2, 1e-12)) <= 1.0 + 1e-9
    if dl == "beta":
        return lo <= 1e-12 and float(p.a) <= 1.0 + 1e-9 and float(p.b) > 1.0
    return False


def _prior_mode_at_upper_bound(p: PriorSpec, hi: float) -> bool:
    """Return True when the prior's mode lies at its finite upper bound `hi`."""
    if not math.isfinite(hi):
        return False
    dl = str(p.dist or "").strip().lower()
    if dl == "normal":
        return float(p.a) >= hi - 1e-12
    if dl == "beta":
        return abs(hi - 1.0) <= 1e-12 and float(p.b) <= 1.0 + 1e-9 and float(p.a) > 1.0
    return False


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
        """Exact normalized truncated log-density matching `sample()` without artificial interior clipping."""
        x = np.asarray(x, dtype=float)
        lo, hi = self._bounds()
        inb = np.isfinite(x) & (x >= lo) & (x <= hi)
        if self.dist == "beta":
            inb = inb & (x > 0.0) & (x < 1.0)
        elif self.dist in ("lognormal", "gamma"):
            inb = inb & (x > 0.0)
        lp = np.full(x.shape, -np.inf, dtype=float)
        if not np.any(inb):
            return lp
        if self.dist == "uniform":
            lp[inb] = -math.log(hi - lo)
            return lp
        if not math.isfinite(log_z := self._log_trunc_mass()):
            raise ValueError(f"Prior {self.name} truncation [{lo}, {hi}] has zero normalizing mass")
        xv = x[inb]
        with np.errstate(all="ignore"):
            if self.dist == "normal":
                raw_lp = stats.norm.logpdf(xv, loc=self.a, scale=self.b)
            elif self.dist == "lognormal":
                log_x = np.log(xv)
                z = (log_x - math.log(self.a)) / self.b
                raw_lp = -log_x - math.log(self.b) - 0.5 * math.log(2.0 * math.pi) - 0.5 * (z * z)
            elif self.dist == "beta":
                raw_lp = (
                    (self.a - 1.0) * np.log(xv)
                    + (self.b - 1.0) * np.log1p(-xv)
                    - float(special.betaln(self.a, self.b))
                )
            else:
                k = 1.0 / (self.b ** 2)
                scale = self.a / k
                raw_lp = (k - 1.0) * np.log(xv) - (xv / scale) - k * math.log(scale) - float(special.gammaln(k))
            vals = raw_lp - log_z
            lp[inb] = np.where(np.isfinite(vals), vals, -np.inf)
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


def _make_loglik_evaluator(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None, *,
    loglik_fn_spec: str | None = None, run_dir: str | Path | None = None, compute_mode: str = "env",
    chunk_size: int = 256, cpu_seconds_threshold: float = 120.0, max_core_hours: float | None = None,
    purpose_prefix: str = "amis_imis", _compute_module: Any | None = None,
) -> tuple[Callable[[dict[str, np.ndarray], str], np.ndarray], list[dict[str, Any]]]:
    if loglik_fn is None and not (loglik_fn_spec and run_dir is not None):
        raise ValueError(f"{purpose_prefix} requires either loglik_fn or (loglik_fn_spec + run_dir)")
    compute_batches: list[dict[str, Any]] = []

    def _eval_loglik(params_dict: dict[str, np.ndarray], tag: str) -> np.ndarray:
        n_pts = len(next(iter(params_dict.values())))
        if n_pts == 0:
            return np.empty(0, dtype=float)
        if loglik_fn_spec and run_dir is not None:
            from v3.lib.compute import burst_map
            cs, pilot_n = max(1, int(chunk_size)), min(4, max(1, int(chunk_size)), n_pts)
            spans = [(0, pilot_n), *((i, min(i + cs, n_pts)) for i in range(pilot_n, n_pts, cs))]
            chunks = [{k: np.asarray(v[a:b], dtype=float).tolist() for k, v in params_dict.items()} for a, b in spans]
            res_chunks, cmeta = burst_map(
                loglik_fn_spec, chunks, run_dir=run_dir, mode=compute_mode, pilot_fn=None,
                cpu_seconds_threshold=cpu_seconds_threshold, min_burst_items=4,
                max_core_hours=max_core_hours, purpose=f"{purpose_prefix}:{tag}", _compute_module=_compute_module,
            )
            compute_batches.append({"stage": tag, **cmeta})
            parsed = [np.asarray(raw_r, dtype=float) for raw_r in res_chunks]
            for idx_c, (arr, (a, b)) in enumerate(zip(parsed, spans)):
                if arr.ndim != 1 or arr.shape[0] != (b - a):
                    raise ValueError(f"{purpose_prefix} chunk {idx_c} returned shape {arr.shape}, expected ({b - a},)")
            return np.concatenate(parsed)
        assert loglik_fn is not None
        arr = np.asarray(loglik_fn(params_dict), dtype=float)
        if arr.ndim != 1 or arr.shape[0] != n_pts:
            raise ValueError(f"loglik_fn returned shape {arr.shape}, expected ({n_pts},)")
        return arr

    return _eval_loglik, compute_batches


def _clean_diag_float(val: Any, ndigits: int | None = 6) -> float | None:
    """Convert numeric value to finite Python float (or None for NaN/Inf/invalid)."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


def _round_sig(val: float, sig: int = 5) -> float | None:
    """Round a finite float to `sig` significant digits for compact JSON draw arrays."""
    if not math.isfinite(val):
        return None
    if val == 0.0:
        return 0.0
    return float(f"{val:.{sig}g}")


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively replace non-finite floats with None and NumPy scalars/arrays with JSON types."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_obj(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(x) for x in obj]
    return str(obj)


def _is_ess_and_mcse_by_param(
    X_all: np.ndarray, w: np.ndarray, names: Sequence[str], global_ess: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Collapse-safe parameter-specific importance-sampling ESS and leave-one-out jackknife SNIS MCSE.

    Prevents finite-sample leverage blow-up under weight collapse (w_0 -> 1) by computing
    unbiased weighted variance + jackknife SNIS variance and capping per-param ESS at global Kish ESS.
    """
    n, d = X_all.shape
    w_arr = np.asarray(w, dtype=float)
    w_sum = float(np.sum(w_arr))
    if n == 0 or w_sum <= 0.0 or not math.isfinite(w_sum):
        return (
            {str(names[j]): 0.0 for j in range(d)},
            {str(names[j]): float("nan") for j in range(d)},
        )
    wn = w_arr / w_sum
    w2 = wn * wn
    denom = 1.0 - float(np.sum(w2))
    g_ess = max(0.0, float(global_ess)) if math.isfinite(float(global_ess)) else 0.0
    if denom <= 1e-9 or g_ess <= 1.05:
        return (
            {str(names[j]): round(min(g_ess, 1.0), 2) for j in range(d)},
            {str(names[j]): float("nan") for j in range(d)},
        )
    inv_one_minus_w = 1.0 / np.maximum(1.0 - wn, 1e-12)
    not_single = wn < (1.0 - 1e-9)
    ess_map: dict[str, float] = {}
    mcse_map: dict[str, float] = {}
    for j in range(d):
        xj = X_all[:, j]
        mu, var = _wmean_var(xj, wn)
        var_unb = max(var / denom, 0.0)
        if np.any(not_single):
            resid = (wn[not_single] * (xj[not_single] - mu)) * inv_one_minus_w[not_single]
            mcse2_jk = float(np.sum(resid * resid))
        else:
            mcse2_jk = float("nan")
        if var_unb > 1e-24 and math.isfinite(mcse2_jk) and mcse2_jk > 1e-30:
            ess_raw = float(np.clip(var_unb / mcse2_jk, 0.0, float(n)))
            ess_j = min(ess_raw, g_ess)
        else:
            ess_j = g_ess
        mcse_jk = math.sqrt(max(mcse2_jk, 0.0)) if math.isfinite(mcse2_jk) else 0.0
        mcse_floor = math.sqrt(var_unb / max(ess_j, 1e-12)) if var_unb > 0.0 else 0.0
        mcse_j = max(mcse_jk, mcse_floor)
        ess_map[str(names[j])] = round(ess_j, 2)
        mcse_sig = _round_sig(mcse_j, 6)
        mcse_map[str(names[j])] = float(mcse_sig) if mcse_sig is not None else float("nan")
    return ess_map, mcse_map


def _top_correlated_pairs(
    cols: Sequence[str], mat: np.ndarray, *, min_abs_r: float = 0.70, max_pairs: int = 12,
) -> list[dict[str, Any]]:
    """Identify strongly collinear parameter pairs (|r| >= min_abs_r) from posterior draws."""
    if mat.ndim != 2 or mat.shape[0] < 8 or mat.shape[1] < 2:
        return []
    d = mat.shape[1]
    sds = np.std(mat, axis=0)
    valid = np.isfinite(sds) & (sds > 1e-12)
    pairs: list[dict[str, Any]] = []
    for i in range(d):
        if not valid[i]:
            continue
        xi = mat[:, i] - float(np.mean(mat[:, i]))
        for j in range(i + 1, d):
            if not valid[j]:
                continue
            xj = mat[:, j] - float(np.mean(mat[:, j]))
            denom = float(np.sqrt(np.sum(xi * xi) * np.sum(xj * xj)))
            if denom <= 1e-18:
                continue
            r = float(np.sum(xi * xj) / denom)
            if math.isfinite(r) and abs(r) >= float(min_abs_r):
                pairs.append({"p1": str(cols[i]), "p2": str(cols[j]), "r": round(r, 3)})
    pairs.sort(key=lambda item: -abs(float(item["r"])))
    return pairs[:max_pairs]


def build_posterior_diagnostics(
    res: Mapping[str, Any],
    priors: Sequence[PriorSpec],
    *,
    label: str = "H1",
    max_draws: int = 300,
    max_draw_params: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a compact (~50-100 KB), JSON-safe posterior diagnostics sidecar for dashboards & audits.

    Combines prior/posterior intervals, variance contraction, boundary mass, per-parameter
    R-hat / bulk ESS / tail ESS / MCSE, chain log-likelihood agreement, high-|r| collinear pairs,
    and a thinned draw sample (<= max_draws) for interactive pair/corner plots.
    """
    rng = np.random.default_rng(seed)
    sampler_name = str(res.get("sampler") or "")
    if not sampler_name:
        if res.get("surrogate_approximation"):
            sampler_name = "surrogate_smc_calib"
        elif "mcmc_telemetry" in res:
            sampler_name = "waste_free_smc_mcmc"
        elif "smc_telemetry" in res:
            sampler_name = "tempered_smc_amis"
        else:
            sampler_name = "amis_imis"

    prior_draws = res.get("prior_draws") if isinstance(res.get("prior_draws"), Mapping) else {}
    all_draws = res.get("all_draws") if isinstance(res.get("all_draws"), Mapping) else {}
    post_draws = res.get("posterior_draws") if isinstance(res.get("posterior_draws"), Mapping) else {}
    raw_w = res.get("weights")
    w_norm: np.ndarray | None = None
    if raw_w is not None:
        w_arr = np.asarray(raw_w, dtype=float).ravel()
        if w_arr.size > 0 and np.all(np.isfinite(w_arr)) and np.all(w_arr >= 0.0) and float(np.sum(w_arr)) > 0.0:
            w_norm = w_arr / float(np.sum(w_arr))

    rhat_map = res.get("rhat_by_param") if isinstance(res.get("rhat_by_param"), Mapping) else {}
    ess_map = res.get("ess_by_param") if isinstance(res.get("ess_by_param"), Mapping) else {}
    tail_ess_map = res.get("tail_ess_by_param") if isinstance(res.get("tail_ess_by_param"), Mapping) else {}
    mcse_map = res.get("mcse_by_param") if isinstance(res.get("mcse_by_param"), Mapping) else {}

    per_param: dict[str, dict[str, Any]] = {}
    for p in priors:
        lo, hi = p._bounds()
        xp_raw = prior_draws.get(p.name)
        xp = np.asarray(xp_raw, dtype=float).ravel() if xp_raw is not None else p.sample(2000, rng)
        xp = xp[np.isfinite(xp)]
        if xp.size < 2:
            xp = p.sample(2000, rng)
        pr_mean, pr_var = _wmean_var(xp)
        pr_q025, pr_q50, pr_q975 = (float(x) for x in np.quantile(xp, [0.025, 0.50, 0.975]))

        xa_raw = all_draws.get(p.name)
        xo_raw = post_draws.get(p.name)
        xa = np.asarray(xa_raw, dtype=float).ravel() if xa_raw is not None else np.array([], dtype=float)
        xo = np.asarray(xo_raw, dtype=float).ravel() if xo_raw is not None else np.array([], dtype=float)

        use_weighted = (w_norm is not None and xa.size == w_norm.size and xa.size > 0 and np.all(np.isfinite(xa)))
        if use_weighted:
            assert w_norm is not None
            po_mean, po_var = _wmean_var(xa, w_norm)
            order = np.argsort(xa)
            cdf, last = np.cumsum(w_norm[order]), len(xa) - 1
            q025, q25, q50, q75, q975 = (
                float(xa[order[min(int(np.searchsorted(cdf, q)), last)]])
                for q in (0.025, 0.25, 0.50, 0.75, 0.975)
            )
            b_mass = 0.0
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                span = hi - lo
                lo_mass = 0.0 if _prior_mode_at_lower_bound(p, lo) else float(np.sum(w_norm[xa <= lo + 0.02 * span]))
                hi_mass = 0.0 if _prior_mode_at_upper_bound(p, hi) else float(np.sum(w_norm[xa >= hi - 0.02 * span]))
                b_mass = max(lo_mass, hi_mass)
        elif xo.size > 0 and np.any(np.isfinite(xo)):
            xof = xo[np.isfinite(xo)]
            po_mean, po_var = _wmean_var(xof)
            q025, q25, q50, q75, q975 = (float(x) for x in np.quantile(xof, [0.025, 0.25, 0.50, 0.75, 0.975]))
            b_mass = 0.0
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                span = hi - lo
                lo_mass = 0.0 if _prior_mode_at_lower_bound(p, lo) else float(np.mean(xof <= lo + 0.02 * span))
                hi_mass = 0.0 if _prior_mode_at_upper_bound(p, hi) else float(np.mean(xof >= hi - 0.02 * span))
                b_mass = max(lo_mass, hi_mass)
        else:
            po_mean = po_var = float("nan")
            q025 = q25 = q50 = q75 = q975 = float("nan")
            b_mass = 0.0

        po_sd = math.sqrt(max(po_var, 0.0)) if math.isfinite(po_var) else float("nan")
        contraction = max(0.0, 1.0 - (po_var / pr_var)) if (math.isfinite(po_var) and pr_var > 1e-24) else None
        raw_rhat = rhat_map.get(p.name)
        rhat_inf = False
        try:
            rf = float(raw_rhat) if raw_rhat is not None else float("nan")
            if math.isinf(rf) and rf > 0.0:
                rhat_inf = True
                rhat_v: float | None = 999.0
            else:
                rhat_v = _clean_diag_float(rf, 4)
        except (TypeError, ValueError):
            rhat_v = None
        ess_v = _clean_diag_float(ess_map.get(p.name), 2)
        tail_ess_v = _clean_diag_float(tail_ess_map.get(p.name), 2)
        raw_mcse = mcse_map.get(p.name)
        mcse_v = _round_sig(float(raw_mcse), 6) if (raw_mcse is not None and isinstance(raw_mcse, (int, float, np.floating)) and math.isfinite(float(raw_mcse))) else None
        if mcse_v is None and ess_v is not None and ess_v > 0.0 and math.isfinite(po_sd):
            mcse_v = _round_sig(po_sd / math.sqrt(ess_v), 6)

        q025_s, q25_s, q50_s, q75_s, q975_s = (
            (_round_sig(v, 6) if math.isfinite(v) else None)
            for v in (q025, q25, q50, q75, q975)
        )
        per_param[p.name] = {
            "dist": p.dist,
            "lo": _round_sig(lo, 6) if math.isfinite(lo) else None,
            "hi": _round_sig(hi, 6) if math.isfinite(hi) else None,
            "source": str(p.source or "")[:160],
            "prior_mean": _round_sig(pr_mean, 6),
            "prior_sd": _round_sig(math.sqrt(max(pr_var, 0.0)), 6),
            "prior_q025": _round_sig(pr_q025, 6),
            "prior_median": _round_sig(pr_q50, 6),
            "prior_q975": _round_sig(pr_q975, 6),
            "post_mean": _round_sig(po_mean, 6) if math.isfinite(po_mean) else None,
            "post_median": q50_s,
            "post_sd": _round_sig(po_sd, 6) if math.isfinite(po_sd) else None,
            "post_q025": q025_s,
            "post_q25": q25_s,
            "post_q75": q75_s,
            "post_q975": q975_s,
            "post_95ci": [q025_s, q975_s],
            "variance_contraction": _clean_diag_float(contraction, 3) if contraction is not None else None,
            "boundary_mass": _clean_diag_float(b_mass, 3),
            "rhat": rhat_v,
            "rhat_inf": rhat_inf,
            "ess": ess_v,
            "tail_ess": tail_ess_v,
            "mcse": mcse_v,
        }

    # Build compact thinned draw table + collinearity alerts
    p_names = [p.name for p in priors if p.name in post_draws]
    n_avail = min((len(np.asarray(post_draws[nm]).ravel()) for nm in p_names), default=0)
    draws_block: dict[str, Any] = {"n": 0, "columns": [], "values": {}}
    collinear_pairs: list[dict[str, Any]] = []
    if p_names and n_avail > 0:
        if len(p_names) > max_draw_params:
            def _param_rank(nm: str) -> tuple[float, float, str]:
                meta = per_param.get(nm, {})
                r_pen = float(meta.get("rhat") or 1.0)
                b_pen = float(meta.get("boundary_mass") or 0.0)
                c_val = float(meta.get("variance_contraction") or 0.0)
                return (-(1.0 if r_pen > 1.05 or b_pen >= 0.10 else 0.0), -c_val, nm)
            keep_names = sorted(p_names, key=_param_rank)[:max_draw_params]
        else:
            keep_names = list(p_names)
        full_mat = np.column_stack([np.asarray(post_draws[nm], dtype=float).ravel()[:n_avail] for nm in keep_names])
        fin_rows = np.all(np.isfinite(full_mat), axis=1)
        fin_idx = np.flatnonzero(fin_rows)
        if fin_idx.size > 0:
            collinear_pairs = _top_correlated_pairs(keep_names, full_mat[fin_idx], min_abs_r=0.70, max_pairs=12)
            n_take = min(int(max(1, max_draws)), int(fin_idx.size))
            if n_take < fin_idx.size:
                sel = np.sort(rng.choice(fin_idx, size=n_take, replace=False))
            else:
                sel = fin_idx
            vals_out: dict[str, list[float | None]] = {}
            for j, nm in enumerate(keep_names):
                vals_out[nm] = [_round_sig(float(v), 5) for v in full_mat[sel, j]]
            draws_block = {"n": int(sel.size), "columns": keep_names, "values": vals_out}
            raw_cids = res.get("posterior_group_ids") if res.get("posterior_group_ids") is not None else res.get("posterior_chain_ids")
            if raw_cids is not None:
                cids = np.asarray(raw_cids).ravel()
                if cids.size >= n_avail:
                    draws_block["chain"] = [int(cids[i]) for i in sel]
                    draws_block["group"] = [int(cids[i]) for i in sel]
            raw_wids = res.get("posterior_walker_ids")
            if raw_wids is not None:
                wids = np.asarray(raw_wids).ravel()
                if wids.size >= n_avail:
                    draws_block["walker"] = [int(wids[i]) for i in sel]

    chain_agree_raw = res.get("chain_loglik_agreement")
    chain_agree = _sanitize_json_obj(chain_agree_raw[:64]) if isinstance(chain_agree_raw, list) else []

    raw_rmax = res.get("rhat_max")
    rhat_max_inf = False
    try:
        rmf = float(raw_rmax) if raw_rmax is not None else float("nan")
        if math.isinf(rmf) and rmf > 0.0:
            rhat_max_inf = True
            rhat_max_out: float | None = 999.0
        else:
            rhat_max_out = _clean_diag_float(rmf, 4)
    except (TypeError, ValueError):
        rhat_max_out = None

    return _sanitize_json_obj({
        "schema": 1,
        "label": str(label),
        "sampler": sampler_name,
        "degenerate": bool(res.get("degenerate", False)),
        "ess": _clean_diag_float(res.get("ess"), 2),
        "rhat_max": rhat_max_out,
        "rhat_max_inf": rhat_max_inf,
        "pareto_k": _clean_diag_float(res.get("pareto_k"), 3),
        "n_lik_evals": int(res.get("n_lik_evals") or 0),
        "stopped_reason": str(res.get("stopped_reason") or ""),
        "parameters": per_param,
        "collinear_pairs": collinear_pairs,
        "chain_loglik_agreement": chain_agree,
        "draws": draws_block,
    })


_DRAW_AUTO_EXCL_TOKENS = ("holdout", "trial_replay", "rct_replay", "psa", "sensitivity", "calibration_fit")


def _has_symlink_between(path: Path, root: Path) -> bool:
    cur = path
    while cur != root and cur != cur.parent:
        if cur.is_symlink():
            return True
        cur = cur.parent
    return root.is_symlink()


def compute_posterior_draws_sha256(
    out_dir: str | Path,
    *,
    paths: Sequence[str | Path] | None = None,
) -> dict[str, str]:
    """Compute `{rel_path: sha256}` bindings for posterior draw files under `out_dir` (recursive, symlink-safe, Issue #536)."""
    raw_dir = Path(out_dir)
    if raw_dir.is_symlink():
        if paths is not None:
            raise ValueError(f"Refusing to hash posterior draws under symlinked directory: {raw_dir}")
        return {}
    base = raw_dir.resolve()
    if not base.is_dir():
        if paths is not None:
            raise FileNotFoundError(f"Posterior draws output directory does not exist: {raw_dir}")
        return {}
    cands: list[Path] = []
    if paths is not None:
        for raw in paths:
            p = Path(raw)
            if p.is_absolute():
                cand = p
            else:
                cand = base / p
                if not cand.exists() and not cand.is_symlink() and p.parts and p.parts[0] == base.name and len(p.parts) > 1:
                    alt = base / Path(*p.parts[1:])
                    if alt.exists() or alt.is_symlink():
                        cand = alt
            if _has_symlink_between(cand, base):
                raise ValueError(f"Refusing to hash symlinked posterior draws path: {raw}")
            if not cand.is_file():
                raise FileNotFoundError(f"Posterior draws file not found: {raw}")
            res = cand.resolve()
            if base not in res.parents:
                raise ValueError(f"Posterior draws path escapes output directory: {raw}")
            cands.append(cand)
    else:
        seen_p: set[Path] = set()
        for pat in ("posterior_draws*.npz", "posterior_draws*.csv", "posterior_samples*.npz", "posterior_samples*.csv"):
            for cand in sorted(base.rglob(pat)):
                if cand in seen_p or not cand.is_file() or _has_symlink_between(cand, base):
                    continue
                rel_l = cand.relative_to(base).as_posix().lower()
                if any(tok in rel_l for tok in _DRAW_AUTO_EXCL_TOKENS):
                    continue
                seen_p.add(cand)
                cands.append(cand)
    out: dict[str, str] = {}
    for cand in cands:
        if not cand.is_file() or _has_symlink_between(cand, base):
            continue
        try:
            res = cand.resolve()
            if base not in res.parents:
                continue
            rel = res.relative_to(base).as_posix()
            h = hashlib.sha256()
            with res.open("rb") as fh:
                while chunk := fh.read(65536):
                    h.update(chunk)
            out[rel] = h.hexdigest()
        except OSError:
            if paths is not None:
                raise
            continue
    return dict(sorted(out.items()))


def write_posterior_diagnostics(
    out_path: str | Path,
    diag: Mapping[str, Any],
    *,
    label: str | None = None,
    draws_path: str | Path | Sequence[str | Path] | None = None,
) -> Path:
    """Atomically write or merge a hypothesis entry into `output/posterior_diagnostics.json`.

    Refuses writing through a symlink or symlinked parent directory, serializes concurrent writers
    via an interprocess lock file, and strips non-finite floats so JSON is strictly RFC-8259 valid.
    """
    p = Path(out_path)
    _mac_sys = frozenset({"/tmp", "/var", "/etc"})
    if p.is_symlink():
        raise ValueError(f"Refusing to write posterior diagnostics through symlink: {p}")
    parent = p.parent
    # Check immediate parent and non-system ancestors for symlink traversal
    for anc in (parent, *parent.parents):
        if str(anc) in _mac_sys or anc == anc.parent:
            break
        if anc.is_symlink():
            raise ValueError(f"Refusing to write posterior diagnostics through symlinked directory: {anc}")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink() and str(parent) not in _mac_sys:
        raise ValueError(f"Refusing to write posterior diagnostics through symlinked directory: {parent}")

    clean_diag = _sanitize_json_obj(dict(diag))
    eff_label = str(label or clean_diag.get("label") or "H1")
    clean_diag["label"] = eff_label
    if draws_path is not None:
        d_list = [draws_path] if isinstance(draws_path, (str, Path)) else list(draws_path)
        bound = compute_posterior_draws_sha256(parent, paths=d_list)
        clean_diag["posterior_draws_sha256"] = bound

    lock_path = parent / f".{p.name}.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Refusing to lock symlinked lockfile: {lock_path}")

    @contextlib.contextmanager
    def _file_lock() -> Iterator[None]:
        try:
            import fcntl  # type: ignore[import-not-found]
        except ImportError:
            yield
            return
        lf = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            fcntl.flock(lf, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(lf, fcntl.LOCK_UN)
            finally:
                os.close(lf)

    with _file_lock():
        if p.is_symlink():
            raise ValueError(f"Refusing to write posterior diagnostics through symlink: {p}")
        payload: dict[str, Any] = {"schema": 1, "hypotheses": {}}
        if p.exists() and not p.is_symlink():
            try:
                existing = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and isinstance(existing.get("hypotheses"), dict):
                    payload["hypotheses"].update(existing["hypotheses"])
                elif isinstance(existing, dict) and isinstance(existing.get("parameters"), dict):
                    old_lbl = str(existing.get("label") or "H1")
                    payload["hypotheses"][old_lbl] = existing
            except Exception:
                pass
        payload["hypotheses"][eff_label] = clean_diag
        raw_txt = json.dumps(_sanitize_json_obj(payload), indent=2, allow_nan=False)

        fd, tmp_name = tempfile.mkstemp(prefix=".posterior_diag_", suffix=".tmp", dir=str(parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(raw_txt)
            if p.is_symlink():
                raise ValueError(f"Refusing to replace symlinked posterior diagnostics path: {p}")
            os.replace(tmp_name, p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return p


def _emit_posterior_sidecar(
    out: dict[str, Any],
    priors: Sequence[PriorSpec],
    *,
    diagnostics_out_path: str | Path | None,
    diagnostics_label: str = "H1",
    seed: int = 0,
) -> dict[str, Any]:
    """Best-effort sidecar emission so a filesystem or symlink error NEVER discards a finished posterior."""
    if diagnostics_out_path is None:
        return out
    try:
        write_posterior_diagnostics(
            diagnostics_out_path,
            build_posterior_diagnostics(out, priors, label=diagnostics_label, seed=seed),
            label=diagnostics_label,
        )
    except Exception as exc:
        out["diagnostics_sidecar_error"] = repr(exc)[:240]
        warnings.warn(
            f"posterior_diagnostics sidecar write skipped ({diagnostics_out_path}): {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    return out


def amis_imis(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None, priors: list[PriorSpec], *,
    n_init: int = 8000, n_steps: int = 5, n_batch: int = 2000, n_post: int = 500, ess_target: float = 600.0,
    max_wall_s: float | None = None, early_stop_flat_ess: bool = False, verbose: bool = False, seed: int = 42,
    loglik_fn_spec: str | None = None, run_dir: str | Path | None = None, compute_mode: str = "env",
    chunk_size: int = 256, cpu_seconds_threshold: float = 120.0, max_core_hours: float | None = None,
    diagnostics_out_path: str | Path | None = None, diagnostics_label: str = "H1",
    _compute_module: Any | None = None,
) -> dict[str, Any]:
    """Vectorized Adaptive Mixture Importance Sampling (IMIS) with full convergence diagnostics."""
    _eval_loglik, compute_batches = _make_loglik_evaluator(
        loglik_fn, loglik_fn_spec=loglik_fn_spec, run_dir=run_dir, compute_mode=compute_mode,
        chunk_size=chunk_size, cpu_seconds_threshold=cpu_seconds_threshold, max_core_hours=max_core_hours,
        purpose_prefix="amis_imis", _compute_module=_compute_module,
    )
    rng, t_start, d, names = np.random.default_rng(seed), time.monotonic(), len(priors), [p.name for p in priors]

    with parallel_pool():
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
        ess_by_param = {names[j]: 0.0 for j in range(d)}
        mcse_by_param = {names[j]: float("nan") for j in range(d)}
    else:
        idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n_post)) / n_post), len(w) - 1)
        post_draws, rhats, n_unique_post = {names[j]: X_all[idx, j].copy() for j in range(d)}, _split_batch_rhat(X_all, w, rng=rng), int(len(np.unique(idx)))
        ess_by_param, mcse_by_param = _is_ess_and_mcse_by_param(X_all, w, names, ess)
    rhat_max_val = float(np.nanmax(rhats)) if np.any(np.isfinite(rhats)) else (float("inf") if np.any(np.isposinf(rhats)) else float("nan"))
    elapsed_tot = time.monotonic() - t_start
    out: dict[str, Any] = {
        "sampler": "amis_imis",
        "degenerate": degenerate, "posterior_draws": post_draws, "prior_draws": prior_draws,
        "all_draws": {names[j]: X_all[:, j] for j in range(d)}, "weights": w,
        "ess": round(ess, 2), "ess_by_param": ess_by_param, "mcse_by_param": mcse_by_param,
        "n_total_evals": int(n_total), "n_lik_evals": int(n_lik_evals),
        "n_post": int(0 if degenerate else n_post), "n_unique_post": n_unique_post, "pareto_k": _pareto_khat(log_w),
        "rhat_max": round(rhat_max_val, 4) if math.isfinite(rhat_max_val) else rhat_max_val,
        "rhat_by_param": {names[j]: (round(float(rhats[j]), 4) if math.isfinite(float(rhats[j])) else float(rhats[j])) for j in range(d)},
        "stopped_reason": stopped_reason, "ess_history": ess_history,
        "wall_seconds": round(elapsed_tot, 3), "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(n_lik_evals, 1), 3),
    }
    if compute_batches:
        out["compute_telemetry"] = compute_batches
    return _emit_posterior_sidecar(
        out, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
    )


class _ProbitPriorTransform:
    """Exact truncated inverse-CDF bijection between z ~ N(0, I_d) and theta ~ prod_j PriorSpec_j."""

    def __init__(self, priors: Sequence[PriorSpec]) -> None:
        self.priors = list(priors)
        self.names = [p.name for p in self.priors]
        self.d = len(self.priors)
        self._meta: list[tuple[Any, ...]] = []
        for p in self.priors:
            lo, hi = p._bounds()
            if p.dist == "uniform":
                self._meta.append(("uniform", lo, hi))
            elif p.dist in ("normal", "lognormal"):
                mu = p.a if p.dist == "normal" else math.log(p.a)
                sd = p.b
                a_p = ((lo - mu) / sd) if (p.dist == "normal" and math.isfinite(lo)) else (
                    ((math.log(lo) - mu) / sd) if (p.dist == "lognormal" and lo > 0.0 and math.isfinite(lo)) else -np.inf
                )
                b_p = ((hi - mu) / sd) if (p.dist == "normal" and math.isfinite(hi)) else (
                    ((math.log(hi) - mu) / sd) if (p.dist == "lognormal" and math.isfinite(hi)) else np.inf
                )
                self._meta.append((p.dist, lo, hi, mu, sd, a_p, b_p, math.isfinite(a_p) or math.isfinite(b_p)))
            else:
                rv, a_p, b_p, use_sf, has_lo, has_hi = p._trunc_rv()
                s_lo = float(rv.sf(a_p)) if has_lo else 1.0
                s_hi = float(rv.sf(b_p)) if has_hi else 0.0
                c_lo = float(rv.cdf(a_p)) if has_lo else 0.0
                c_hi = float(rv.cdf(b_p)) if has_hi else 1.0
                if not use_sf and (c_hi - c_lo) <= 1e-15:
                    raise ValueError(f"Prior {p.name} truncation [{lo}, {hi}] has negligible probability mass")
                if use_sf and (s_lo - s_hi) <= 1e-15 and (c_hi - c_lo) <= 1e-15:
                    raise ValueError(f"Prior {p.name} truncation [{lo}, {hi}] has negligible probability mass")
                self._meta.append((p.dist, lo, hi, rv, use_sf and (s_lo - s_hi > 1e-15), s_lo, s_hi, c_lo, c_hi))

    def to_theta(self, Z: np.ndarray) -> np.ndarray:
        """Map unconstrained Z (n, d) ~ N(0, I) to exact natural-scale truncated prior coordinates."""
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr[None, :]
        n = Z_arr.shape[0]
        X = np.empty((n, self.d), dtype=float)
        for j, meta in enumerate(self._meta):
            zj = np.clip(Z_arr[:, j], -8.2, 8.2)
            kind = meta[0]
            if kind == "uniform":
                _, lo, hi = meta
                u = special.ndtr(zj)
                X[:, j] = lo + u * (hi - lo)
            elif kind in ("normal", "lognormal"):
                _, lo, hi, mu, sd, a_p, b_p, is_trunc = meta
                if not is_trunc:
                    y = mu + sd * Z_arr[:, j]
                else:
                    y = np.empty(n, dtype=float)
                    low_m = zj <= 0.0
                    if np.any(low_m):
                        y[low_m] = stats.truncnorm.ppf(np.clip(special.ndtr(zj[low_m]), 1e-16, 1.0 - 1e-16), a_p, b_p, loc=mu, scale=sd)
                    if np.any(~low_m):
                        y[~low_m] = stats.truncnorm.isf(np.clip(special.ndtr(-zj[~low_m]), 1e-16, 1.0 - 1e-16), a_p, b_p, loc=mu, scale=sd)
                val = y if kind == "normal" else np.exp(np.clip(y, -700.0, 700.0))
                if math.isfinite(lo):
                    val = np.maximum(val, lo)
                if math.isfinite(hi):
                    val = np.minimum(val, hi)
                X[:, j] = val
            else:
                _, lo, hi, rv, use_sf, s_lo, s_hi, c_lo, c_hi = meta
                if use_sf:
                    sv = np.clip(s_hi + special.ndtr(-zj) * (s_lo - s_hi), 1e-300, 1.0 - 1e-16)
                    val = np.asarray(rv.isf(sv), dtype=float)
                else:
                    cv = np.clip(c_lo + special.ndtr(zj) * (c_hi - c_lo), 1e-16, 1.0 - 1e-16)
                    val = np.asarray(rv.ppf(cv), dtype=float)
                if math.isfinite(lo):
                    val = np.maximum(val, lo)
                if math.isfinite(hi):
                    val = np.minimum(val, hi)
                X[:, j] = val
        return X

    def to_z(self, X: np.ndarray) -> np.ndarray:
        """Inverse map from natural-scale theta (n, d) to unconstrained Z ~ N(0, I)."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        n = X_arr.shape[0]
        Z = np.empty((n, self.d), dtype=float)
        for j, meta in enumerate(self._meta):
            xj = X_arr[:, j]
            kind = meta[0]
            if kind == "uniform":
                _, lo, hi = meta
                u = np.clip((xj - lo) / max(hi - lo, 1e-300), 1e-15, 1.0 - 1e-15)
                Z[:, j] = special.ndtri(u)
            elif kind in ("normal", "lognormal"):
                _, lo, hi, mu, sd, a_p, b_p, is_trunc = meta
                y = xj if kind == "normal" else np.log(np.maximum(xj, 1e-300))
                if not is_trunc:
                    Z[:, j] = (y - mu) / sd
                else:
                    u = np.clip(stats.truncnorm.cdf(y, a_p, b_p, loc=mu, scale=sd), 1e-15, 1.0 - 1e-15)
                    Z[:, j] = special.ndtri(u)
            else:
                _, lo, hi, rv, use_sf, s_lo, s_hi, c_lo, c_hi = meta
                if use_sf:
                    s_val = np.asarray(rv.sf(xj), dtype=float)
                    u = np.clip(1.0 - (s_val - s_hi) / max(s_lo - s_hi, 1e-300), 1e-15, 1.0 - 1e-15)
                else:
                    c_val = np.asarray(rv.cdf(xj), dtype=float)
                    u = np.clip((c_val - c_lo) / max(c_hi - c_lo, 1e-300), 1e-15, 1.0 - 1e-15)
                Z[:, j] = special.ndtri(u)
        return Z

    def to_dict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {self.names[j]: X[:, j] for j in range(self.d)}


def _regularize_cov(cov: np.ndarray, *, min_eig_floor: float = 1e-7, rel_eig_floor: float = 0.005) -> np.ndarray:
    """Symmetrize and eigenvalue-floor a covariance matrix for stable Cholesky / MVN density."""
    c_arr = np.atleast_2d(np.asarray(cov, dtype=float))
    c = 0.5 * (c_arr + c_arr.T)
    if not np.all(np.isfinite(c)):
        return np.eye(c.shape[0], dtype=float)
    try:
        evals, evecs = np.linalg.eigh(c)
    except np.linalg.LinAlgError:
        diag = np.diag(c)
        diag_safe = np.where(np.isfinite(diag) & (diag > float(min_eig_floor)), diag, max(float(min_eig_floor), 1.0))
        return np.diag(diag_safe)
    if not (np.all(np.isfinite(evals)) and np.all(np.isfinite(evecs))):
        diag = np.diag(c)
        diag_safe = np.where(np.isfinite(diag) & (diag > float(min_eig_floor)), diag, max(float(min_eig_floor), 1.0))
        return np.diag(diag_safe)
    pos = evals[evals > 0.0]
    floor = max(float(min_eig_floor), float(rel_eig_floor) * (float(np.median(pos)) if pos.size else 1.0))
    evals = np.maximum(evals, floor)
    c_reg = (evecs * evals) @ evecs.T
    c_reg = 0.5 * (c_reg + c_reg.T)
    if not np.all(np.isfinite(c_reg)):
        return np.eye(c.shape[0], dtype=float)
    return c_reg


def _shrink_cov(cov: np.ndarray, n_eff: float) -> np.ndarray:
    """Light diagonal shrinkage countering Marchenko-Pastur eigenvalue distortion when d / n_eff is non-trivial."""
    c = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    d = c.shape[0]
    if d <= 1 or not np.all(np.isfinite(c)):
        return c
    lam = min(0.25, float(d) / max(2.0 * float(n_eff), 1.0))
    return (1.0 - lam) * c + lam * np.diag(np.maximum(np.diag(c), 0.0))


def _mvt_sample(rng: np.random.Generator, mean: np.ndarray, scale_cov: np.ndarray, df: float, size: int) -> np.ndarray:
    """Exact vectorized multivariate Student-t draws: mean + sqrt(df / chi2(df)) * N(0, scale_cov)."""
    d = mean.shape[0]
    L = np.linalg.cholesky(scale_cov)
    chi2 = rng.chisquare(df, size=size)
    scales = np.sqrt(df / np.maximum(chi2, 1e-30))
    return mean[None, :] + scales[:, None] * (rng.standard_normal((size, d)) @ L.T)


def _mvt_logpdf(Z: np.ndarray, mean: np.ndarray, scale_cov: np.ndarray, df: float) -> np.ndarray:
    """Exact vectorized multivariate Student-t log-density via Cholesky triangular solve."""
    d = Z.shape[1]
    L = np.linalg.cholesky(scale_cov)
    diff = Z - mean[None, :]
    sol = linalg.solve_triangular(L, diff.T, lower=True, check_finite=False)
    maha2 = np.sum(sol * sol, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
    const = (
        math.lgamma(0.5 * (df + d))
        - math.lgamma(0.5 * df)
        - 0.5 * d * math.log(df * math.pi)
        - 0.5 * log_det
    )
    return const - 0.5 * (df + d) * np.log1p(maha2 / df)


def _std_norm_logpdf_sum(Z: np.ndarray) -> np.ndarray:
    d = Z.shape[1]
    return -0.5 * d * math.log(2.0 * math.pi) - 0.5 * np.sum(Z * Z, axis=1)


def _tempered_ess(ll: np.ndarray, delta: float) -> tuple[float, np.ndarray]:
    lw = np.where(np.isfinite(ll), delta * ll, -np.inf)
    m = float(np.max(lw))
    if not math.isfinite(m):
        return 0.0, np.zeros_like(ll, dtype=float)
    w = np.exp(lw - m)
    s = float(np.sum(w))
    if not (math.isfinite(s) and s > 0.0):
        return 0.0, np.zeros_like(ll, dtype=float)
    w /= s
    return float(1.0 / np.sum(w * w)), w


def _independent_replicate_rhat(rep_chains: Sequence[np.ndarray]) -> np.ndarray:
    """Compute Vehtari/Gelman-Rubin split-R-hat across >=2 genuinely independent replicate draw matrices `(n_r, d)`."""
    if len(rep_chains) < 2:
        return np.array([], dtype=float)
    d = int(rep_chains[0].shape[1])
    half_chains: list[np.ndarray] = []
    for mat in rep_chains:
        m = np.asarray(mat, dtype=float)
        if m.ndim != 2 or m.shape[1] != d or m.shape[0] < 4:
            continue
        h = m.shape[0] // 2
        half_chains.append(m[:h])
        half_chains.append(m[h : 2 * h])
    if len(half_chains) < 4:
        return np.full(d, float("nan"), dtype=float)
    n_min = min(c.shape[0] for c in half_chains)
    if n_min < 2:
        return np.full(d, float("nan"), dtype=float)
    trimmed = [c[:n_min] for c in half_chains]
    rhats = np.full(d, float("nan"), dtype=float)
    for j in range(d):
        col_halves = [c[:, j] for c in trimmed]
        if not all(bool(np.all(np.isfinite(ch))) for ch in col_halves):
            continue
        pooled = np.concatenate(col_halves)
        v_min = float(np.min(pooled))
        v_max = float(np.max(pooled))
        mu_all = float(np.mean(pooled))
        span = v_max - v_min
        if span <= 0.0 or span <= 1e-15 * abs(mu_all):
            rhats[j] = 1.0
            continue
        scale = float(np.std(pooled))
        if not math.isfinite(scale) or scale <= 0.0:
            scale = span
        z_halves = [(ch - mu_all) / scale for ch in col_halves]
        means = [float(np.mean(zh)) for zh in z_halves]
        vars_ = [float(np.var(zh, ddof=1)) for zh in z_halves]
        if not (all(math.isfinite(x) for x in means) and all(math.isfinite(x) for x in vars_)):
            continue
        W = float(np.mean(vars_))
        B_over_n = float(np.var(means, ddof=1))
        if W <= 1e-12:
            rhats[j] = float("inf") if B_over_n > 1e-12 else 1.0
        else:
            var_hat = ((n_min - 1.0) / float(n_min)) * W + B_over_n
            rhats[j] = math.sqrt(max(var_hat / W, 1.0))
    return rhats


def tempered_smc_amis(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None, priors: list[PriorSpec], *,
    n_particles: int = 128, n_mh_steps: int = 3, ess_resample_frac: float = 0.55, smc_max_evals: int = 10000,
    q_scale: float = 1.15, n_init: int = 2000, n_steps: int = 5, n_batch: int = 1000, n_post: int = 500,
    ess_target: float = 600.0, max_wall_s: float | None = None, early_stop_flat_ess: bool = False,
    verbose: bool = False, seed: int = 42, n_replicates: int = 1,
    loglik_fn_spec: str | None = None, run_dir: str | Path | None = None, compute_mode: str = "env",
    chunk_size: int = 256, cpu_seconds_threshold: float = 120.0, max_core_hours: float | None = None,
    diagnostics_out_path: str | Path | None = None, diagnostics_label: str = "H1",
    _compute_module: Any | None = None,
) -> dict[str, Any]:
    """Adaptive Tempered Resample-Move SMC warm-start followed by exact importance-corrected AMIS in probit-prior space.

    When `n_replicates >= 2`, runs `n_replicates` genuinely independent random seeds, pools balanced draws
    with explicit `chain_id`, and computes true between-seed Gelman-Rubin split-R-hat (`rhat_method="independent_replicates"`).
    """
    n_rep = int(n_replicates)
    if n_rep < 1:
        raise ValueError(f"tempered_smc_amis requires n_replicates >= 1, got {n_replicates!r}")
    if n_rep >= 2:
        t_multi_start = time.monotonic()
        names = [p.name for p in priors]
        d = len(names)
        rep_seeds = [int(seed) + 10007 * r for r in range(n_rep)]
        rep_ess_target = max(float(ess_target) / float(n_rep), min(float(ess_target), 150.0))
        rep_n_init = max(32, int(math.ceil(int(n_init) / float(n_rep))))
        rep_n_batch = max(16, int(math.ceil(int(n_batch) / float(n_rep))))
        rep_smc_max = max(2 * max(16, int(n_particles)), int(math.ceil(int(smc_max_evals) / float(n_rep))))
        rep_max_wall = (float(max_wall_s) / float(n_rep)) if max_wall_s is not None else None
        per_rep_post = max(10, int(math.ceil(int(n_post) / float(n_rep))))
        reps: list[dict[str, Any]] = []
        with parallel_pool():
            for r_idx, r_seed in enumerate(rep_seeds):
                reps.append(
                    tempered_smc_amis(
                        loglik_fn, priors,
                        n_particles=n_particles, n_mh_steps=n_mh_steps, ess_resample_frac=ess_resample_frac,
                        smc_max_evals=rep_smc_max, q_scale=q_scale, n_init=rep_n_init, n_steps=n_steps,
                        n_batch=rep_n_batch, n_post=per_rep_post, ess_target=rep_ess_target,
                        max_wall_s=rep_max_wall, early_stop_flat_ess=early_stop_flat_ess,
                        verbose=verbose, seed=r_seed, n_replicates=1,
                        loglik_fn_spec=loglik_fn_spec, run_dir=run_dir, compute_mode=compute_mode,
                        chunk_size=chunk_size, cpu_seconds_threshold=cpu_seconds_threshold,
                        max_core_hours=max_core_hours, diagnostics_out_path=None,
                        diagnostics_label=f"{diagnostics_label}_r{r_idx}",
                        _compute_module=_compute_module,
                    )
                )
        non_deg = [(r_idx, rep) for r_idx, rep in enumerate(reps) if not rep.get("degenerate")]
        any_deg = len(non_deg) < n_rep
        all_deg = len(non_deg) == 0
        prior_draws = reps[0]["prior_draws"]
        n_total_evals = sum(int(r.get("n_total_evals", 0)) for r in reps)
        n_lik_evals = sum(int(r.get("n_lik_evals", 0)) for r in reps)
        if any_deg:
            # Fail closed on ANY replicate collapse under n_replicates >= 2 so downstream callers
            # never receive a partial surviving subset with degenerate=False / ess_target.
            post_draws = {nm: np.array([], dtype=float) for nm in names}
            all_draws = {nm: np.concatenate([r["all_draws"][nm] for r in reps]) for nm in names}
            w_pool = np.zeros(len(all_draws[names[0]]) if names else 0, dtype=float)
            chain_ids = np.array([], dtype=int)
            rhats = np.full(d, float("nan") if all_deg else float("inf"), dtype=float)
            ess_pool, n_unique_post = 0.0, 0
            ess_by_param = {nm: 0.0 for nm in names}
            mcse_by_param = {nm: float("nan") for nm in names}
            pareto_k = float("nan")
        else:
            # Equal-mass pooling across all non-degenerate independent replicates
            w_parts = [np.asarray(rep["weights"], dtype=float) / float(len(non_deg)) for _, rep in non_deg]
            w_pool = np.concatenate(w_parts)
            w_sum = float(w_pool.sum())
            if w_sum > 0.0:
                w_pool /= w_sum
            ess_pool = float(1.0 / np.sum(w_pool ** 2)) if w_sum > 0.0 else 0.0
            X_pool = np.column_stack([np.concatenate([rep["all_draws"][nm] for _, rep in non_deg]) for nm in names])
            all_draws = {names[j]: X_pool[:, j] for j in range(d)}
            ess_by_param, mcse_by_param = _is_ess_and_mcse_by_param(X_pool, w_pool, names, ess_pool)

            rep_post_mats: list[np.ndarray] = []
            chain_id_parts: list[np.ndarray] = []
            for r_idx, rep in non_deg:
                mat_r = np.column_stack([np.asarray(rep["posterior_draws"][nm], dtype=float)[:per_rep_post] for nm in names])
                rep_post_mats.append(mat_r)
                chain_id_parts.append(np.full(mat_r.shape[0], r_idx, dtype=int))
            post_mat = np.vstack(rep_post_mats)
            chain_ids = np.concatenate(chain_id_parts)
            post_draws = {names[j]: post_mat[:, j].copy() for j in range(d)}
            n_unique_post = sum(int(rep.get("n_unique_post", 0)) for _, rep in non_deg)
            rhats = _independent_replicate_rhat(rep_post_mats)
            pk_vals = [float(rep.get("pareto_k", float("nan"))) for _, rep in non_deg if math.isfinite(float(rep.get("pareto_k", float("nan"))))]
            pareto_k = round(max(pk_vals), 3) if pk_vals else float("nan")

        rhat_max_val = float(np.nanmax(rhats)) if np.any(np.isfinite(rhats)) else (float("inf") if np.any(np.isposinf(rhats)) else float("nan"))
        elapsed_tot = time.monotonic() - t_multi_start
        out_multi: dict[str, Any] = {
            "sampler": "tempered_smc_amis",
            "rhat_method": "independent_replicates",
            "n_replicates": n_rep,
            "replicate_seeds": rep_seeds,
            "chain_id": chain_ids,
            "degenerate": any_deg,
            "posterior_draws": post_draws,
            "prior_draws": prior_draws,
            "all_draws": all_draws,
            "weights": w_pool,
            "ess": round(ess_pool, 2),
            "ess_by_param": ess_by_param,
            "mcse_by_param": mcse_by_param,
            "n_total_evals": int(n_total_evals),
            "n_lik_evals": int(n_lik_evals),
            "n_post": int(chain_ids.size),
            "n_unique_post": int(n_unique_post),
            "pareto_k": pareto_k,
            "rhat_max": round(rhat_max_val, 4) if math.isfinite(rhat_max_val) else rhat_max_val,
            "rhat_by_param": {names[j]: (round(float(rhats[j]), 4) if math.isfinite(float(rhats[j])) else float(rhats[j])) for j in range(d)},
            "stopped_reason": "zero_mass" if all_deg else ("partial_replicate_collapse" if any_deg else ("ess_target" if ess_pool >= float(ess_target) else reps[-1].get("stopped_reason", "max_steps"))),
            "ess_history": [round(ess_pool, 2)],
            "wall_seconds": round(elapsed_tot, 3),
            "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(n_lik_evals, 1), 3),
            "replicate_summaries": [
                {
                    "replicate": r_idx, "seed": rep_seeds[r_idx], "degenerate": bool(rep.get("degenerate")),
                    "ess": rep.get("ess"), "pareto_k": rep.get("pareto_k"), "stopped_reason": rep.get("stopped_reason"),
                }
                for r_idx, rep in enumerate(reps)
            ],
            "smc_telemetry": {
                "beta_final": round(min(float((r.get("smc_telemetry") or {}).get("beta_final", 0.0)) for r in reps), 6),
                "reached_beta1": all(bool((r.get("smc_telemetry") or {}).get("reached_beta1")) for r in reps),
                "n_temps": sum(int((r.get("smc_telemetry") or {}).get("n_temps", 0)) for r in reps),
                "smc_evals": sum(int((r.get("smc_telemetry") or {}).get("smc_evals", 0)) for r in reps),
                "n_is_draws": sum(int((r.get("smc_telemetry") or {}).get("n_is_draws", 0)) for r in reps),
                "smc_wall_s": round(sum(float((r.get("smc_telemetry") or {}).get("smc_wall_s", 0.0)) for r in reps), 3),
                "mean_acc_rate": round(float(np.mean([float((r.get("smc_telemetry") or {}).get("mean_acc_rate", 0.0)) for r in reps])), 4),
            },
        }
        return _emit_posterior_sidecar(
            out_multi, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )
    n_p = max(16, int(n_particles))
    n_mh = max(1, int(n_mh_steps))
    ess_frac = float(ess_resample_frac)
    if not (0.1 <= ess_frac <= 0.99):
        raise ValueError("tempered_smc_amis requires ess_resample_frac in [0.1, 0.99]")
    _eval_loglik, compute_batches = _make_loglik_evaluator(
        loglik_fn, loglik_fn_spec=loglik_fn_spec, run_dir=run_dir, compute_mode=compute_mode,
        chunk_size=chunk_size, cpu_seconds_threshold=cpu_seconds_threshold, max_core_hours=max_core_hours,
        purpose_prefix="tempered_smc_amis", _compute_module=_compute_module,
    )
    rng, t_start = np.random.default_rng(seed), time.monotonic()
    xf = _ProbitPriorTransform(priors)
    d, names = xf.d, xf.names
    prior_draws = {names[j]: priors[j].sample(min(max(int(n_init), 500), 2000), rng) for j in range(d)}

    def _eval_z(Z_pts: np.ndarray, tag: str) -> tuple[np.ndarray, np.ndarray]:
        X_pts = xf.to_theta(Z_pts)
        ll_pts = _eval_loglik(xf.to_dict(X_pts), tag)
        return X_pts, ll_pts

    with parallel_pool():
        # --- Phase 1: Adaptive Tempered Resample-Move SMC in probit-prior z-space ---
        t_smc_start = time.monotonic()
        Z_p = rng.standard_normal((n_p, d))
        _, ll_p = _eval_z(Z_p, "smc_init")
        smc_evals = int(n_p)
        fin_mask = np.isfinite(ll_p)
        if int(np.sum(fin_mask)) < max(8, n_p // 4) and smc_evals + n_p <= max(int(smc_max_evals), 2 * n_p):
            Z_extra = rng.standard_normal((n_p, d))
            _, ll_extra = _eval_z(Z_extra, "smc_init_refill")
            smc_evals += int(n_p)
            Z_comb, ll_comb = np.vstack([Z_p, Z_extra]), np.concatenate([ll_p, ll_extra])
            fin_idx = np.flatnonzero(np.isfinite(ll_comb))
            if fin_idx.size > 0:
                pick = fin_idx[rng.integers(0, fin_idx.size, size=n_p)] if fin_idx.size < n_p else fin_idx[:n_p]
                Z_p, ll_p = Z_comb[pick].copy(), ll_comb[pick].copy()

        beta = 0.0
        n_temps = 0
        acc_rates: list[float] = []
        mh_scale = 2.38 / math.sqrt(max(d, 1))
        smc_wall_limit = (0.55 * float(max_wall_s)) if max_wall_s is not None else None
        smc_target_ess = ess_frac * n_p

        if np.any(np.isfinite(ll_p)) and int(smc_max_evals) > smc_evals:
            while beta < 1.0 - 1e-12:
                if smc_evals + n_p > int(smc_max_evals):
                    break
                if smc_wall_limit is not None and (time.monotonic() - t_start) >= smc_wall_limit:
                    break
                rem = 1.0 - beta
                ess_full, w_step = _tempered_ess(ll_p, rem)
                if ess_full >= smc_target_ess:
                    delta = rem
                else:
                    lo_d, hi_d = 0.0, rem
                    for _ in range(40):
                        mid = 0.5 * (lo_d + hi_d)
                        ess_m, _ = _tempered_ess(ll_p, mid)
                        if ess_m >= smc_target_ess:
                            lo_d = mid
                        else:
                            hi_d = mid
                    delta = max(lo_d, 1e-12)
                    _, w_step = _tempered_ess(ll_p, delta)
                if float(np.sum(w_step)) <= 0.0:
                    break
                beta = min(1.0, beta + delta)
                n_temps += 1

                # Systematic resampling
                cdf = np.cumsum(w_step)
                cdf[-1] = 1.0
                anc = np.minimum(np.searchsorted(cdf, (rng.random() + np.arange(n_p)) / n_p, side="right"), n_p - 1)
                Z_p, ll_p = Z_p[anc].copy(), ll_p[anc].copy()

                # Empirical covariance in z-space (shrunk for high-d stability) for correlated RW-MH rejuvenation
                z_cov = np.cov(Z_p, rowvar=False) if n_p > d + 2 else np.diag(np.maximum(np.var(Z_p, axis=0), 1e-4))
                z_cov = _regularize_cov(_shrink_cov(np.atleast_2d(z_cov), float(n_p)), min_eig_floor=1e-7, rel_eig_floor=0.005)
                L_chol = np.linalg.cholesky(z_cov)

                # On the final beta=1.0 step, take extra settling moves so particles finish converging to the exact mode
                is_final_beta = beta >= 1.0 - 1e-12
                steps_here = (2 * n_mh) if is_final_beta else n_mh
                k_step = 0
                while k_step < steps_here:
                    if smc_evals + n_p > int(smc_max_evals):
                        break
                    if smc_wall_limit is not None and (time.monotonic() - t_start) >= smc_wall_limit:
                        break
                    # Refresh Cholesky halfway through final beta=1.0 settling
                    if is_final_beta and k_step == n_mh and n_p > d + 2:
                        z_cov = _regularize_cov(_shrink_cov(np.atleast_2d(np.cov(Z_p, rowvar=False)), float(n_p)), min_eig_floor=1e-7, rel_eig_floor=0.005)
                        L_chol = np.linalg.cholesky(z_cov)
                    Z_prop = Z_p + mh_scale * (rng.standard_normal((n_p, d)) @ L_chol.T)
                    _, ll_prop = _eval_z(Z_prop, f"smc_t{n_temps}_mh{k_step + 1}")
                    smc_evals += int(n_p)
                    lp_cur = -0.5 * np.sum(Z_p * Z_p, axis=1) + beta * ll_p
                    lp_new = -0.5 * np.sum(Z_prop * Z_prop, axis=1) + beta * ll_prop
                    log_acc = np.where(np.isfinite(ll_prop), lp_new - lp_cur, -np.inf)
                    accept = np.log(rng.random(n_p)) < log_acc
                    if np.any(accept):
                        Z_p[accept] = Z_prop[accept]
                        ll_p[accept] = ll_prop[accept]
                    acc_rate = float(np.mean(accept))
                    acc_rates.append(acc_rate)
                    mh_scale = float(np.clip(mh_scale * math.exp(0.5 * (acc_rate - 0.25)), 0.05 / math.sqrt(max(d, 1)), 4.0 / math.sqrt(max(d, 1))))
                    k_step += 1
                    # If acceptance collapsed on the last planned non-final step, allow 1 adaptive recovery step
                    if (not is_final_beta) and k_step == steps_here and steps_here == n_mh and acc_rate < 0.08:
                        steps_here += 1

                if verbose:
                    el = time.monotonic() - t_start
                    print(f"[calib:smc] temp {n_temps}: beta={beta:.5f} max_ll={float(np.nanmax(ll_p)):.2f} acc={acc_rates[-1] if acc_rates else 0.0:.2f} evals={smc_evals} elapsed={el:.1f}s", flush=True)

        smc_wall_s = time.monotonic() - t_smc_start

        # --- Phase 2: Exact Importance-Corrected Student-t Defensive AMIS in z-space (beta = 1.0 exact) ---
        df_focus, df_wide = 8.0, 4.0
        t_cov_to_scale_focus = (df_focus - 2.0) / df_focus
        t_cov_to_scale_wide = (df_wide - 2.0) / df_wide
        fin_p = np.isfinite(ll_p)
        if int(np.sum(fin_p)) >= max(4, d + 2):
            Zf = Z_p[fin_p]
            llf = ll_p[fin_p]
            n_cloud = float(Zf.shape[0])
            if beta < 1.0 - 1e-6:
                rem_w_ess, w_cloud = _tempered_ess(llf, min(1.0 - beta, 0.25))
                if rem_w_ess >= max(4.0, 0.1 * n_cloud):
                    mu_0 = np.sum(w_cloud[:, None] * Zf, axis=0)
                    diff0 = Zf - mu_0
                    cov_base = (diff0.T * w_cloud) @ diff0
                    n_cloud = rem_w_ess
                else:
                    mu_0 = np.mean(Zf, axis=0)
                    cov_base = np.cov(Zf, rowvar=False)
            else:
                mu_0 = np.mean(Zf, axis=0)
                cov_base = np.cov(Zf, rowvar=False)
            cov_base = _regularize_cov(_shrink_cov(np.atleast_2d(cov_base), n_cloud), min_eig_floor=1e-7, rel_eig_floor=0.005)
            scale_focus = t_cov_to_scale_focus * (float(q_scale) ** 2) * cov_base
            scale_wide = t_cov_to_scale_wide * ((2.0 * float(q_scale)) ** 2) * cov_base + 0.05 * np.eye(d)
        elif np.any(fin_p):
            mu_0 = np.mean(Z_p[fin_p], axis=0)
            cov_base = np.eye(d, dtype=float)
            scale_focus = t_cov_to_scale_focus * cov_base
            scale_wide = t_cov_to_scale_wide * 4.0 * cov_base
        else:
            mu_0 = np.zeros(d, dtype=float)
            cov_base = np.eye(d, dtype=float)
            scale_focus = t_cov_to_scale_focus * cov_base
            scale_wide = t_cov_to_scale_wide * 4.0 * cov_base

        scale_focus = _regularize_cov(scale_focus, min_eig_floor=1e-7, rel_eig_floor=0.005)
        scale_wide = _regularize_cov(scale_wide, min_eig_floor=1e-5, rel_eig_floor=0.005)

        n0 = max(32, int(n_init))
        n0_wide = max(1, int(round(0.10 * n0)))
        n0_focus = n0 - n0_wide
        Z0 = np.vstack([
            _mvt_sample(rng, mu_0, scale_focus, df_focus, n0_focus),
            _mvt_sample(rng, mu_0, scale_wide, df_wide, n0_wide),
        ])
        X0, ll0 = _eval_z(Z0, "amis_init")
        Z_all, X_all, ll_all = Z0, X0, ll0
        comps_z: list[tuple[np.ndarray, np.ndarray, float, int]] = [
            (mu_0, scale_focus, df_focus, n0_focus),
            (mu_0, scale_wide, df_wide, n0_wide),
        ]
        n_is_total = int(n0)
        n_lik_evals = int(smc_evals + n0)

        def _compute_weights_z() -> tuple[np.ndarray, np.ndarray, float]:
            lp_z = _std_norm_logpdf_sum(Z_all)
            stacked = np.vstack([
                _mvt_logpdf(Z_all, mz, sz, dfz) + math.log(nk / n_is_total)
                for mz, sz, dfz, nk in comps_z
            ])
            m = np.max(stacked, axis=0)
            log_q = m + np.log(np.sum(np.exp(stacked - m), axis=0))
            log_w = np.where(np.isfinite(ll_all), lp_z + ll_all - log_q, -np.inf)
            lw_max = float(np.max(log_w))
            if not math.isfinite(lw_max):
                return np.zeros(len(log_w), dtype=float), log_w, 0.0
            w = np.exp(log_w - lw_max)
            if not (math.isfinite(w_sum := float(w.sum())) and w_sum > 0.0):
                return np.zeros(len(log_w), dtype=float), log_w, 0.0
            w /= w_sum
            return w, log_w, float(1.0 / np.sum(w ** 2))

        w, log_w, ess = _compute_weights_z()
        ess_history = [round(ess, 2)]
        stopped_reason = "zero_mass" if float(w.sum()) <= 0.0 else ("ess_target" if ess >= ess_target else "max_steps")
        for step in range(int(n_steps)):
            if ess >= ess_target or float(w.sum()) <= 0.0:
                stopped_reason = "ess_target" if ess >= ess_target else "zero_mass"
                break
            if max_wall_s is not None and (time.monotonic() - t_start) >= float(max_wall_s):
                stopped_reason = "max_wall_s"
                break
            mu_w = np.sum(w[:, None] * Z_all, axis=0)
            z_best = Z_all[int(np.argmax(w))]
            mu_new = (0.25 * z_best + 0.75 * mu_w) if ess >= 10.0 else (0.65 * z_best + 0.35 * mu_w)
            diff = Z_all - mu_w
            w_cov = (diff.T * w) @ diff
            # Shrink low-ESS weighted covariance smoothly toward the well-conditioned SMC covariance
            alpha_cov = float(ess) / (float(ess) + 2.0 * float(d))
            cov_blend = alpha_cov * w_cov + (1.0 - alpha_cov) * cov_base
            cov_blend = _regularize_cov(_shrink_cov(cov_blend, max(ess, float(n_p))), min_eig_floor=1e-7, rel_eig_floor=0.005)
            zoom = 0.65 if ess < 5.0 else (0.85 if ess < 16.0 else 1.0)
            scale_new = _regularize_cov(t_cov_to_scale_focus * ((zoom * float(q_scale)) ** 2) * cov_blend, min_eig_floor=1e-7, rel_eig_floor=0.005)
            nb = max(16, int(n_batch))
            Z_new = _mvt_sample(rng, mu_new, scale_new, df_focus, nb)
            X_new, ll_new = _eval_z(Z_new, f"amis_step_{step + 1}")
            n_lik_evals += nb
            n_is_total += nb
            comps_z.append((mu_new, scale_new, df_focus, nb))
            Z_all = np.vstack([Z_all, Z_new])
            X_all = np.vstack([X_all, X_new])
            ll_all = np.concatenate([ll_all, ll_new])
            w, log_w, ess = _compute_weights_z()
            ess_history.append(round(ess, 2))
            elapsed = time.monotonic() - t_start
            if verbose or elapsed >= 5.0:
                print(f"[calib:smc-amis] step {step + 1}/{n_steps}: ess={ess:.1f} lik_evals={n_lik_evals} sec_per_1k={1000.0 * elapsed / max(n_lik_evals, 1):.2f} elapsed={elapsed:.1f}s", flush=True)
            if early_stop_flat_ess and step >= 3 and len(ess_history) >= 4 and ess < 10.0 and max(ess_history[-3:]) <= max(ess_history[-4] * 1.10, 2.0):
                stopped_reason = "flat_ess_stalled"
                break
        stopped_reason = "ess_target" if ess >= ess_target else ("zero_mass" if float(w.sum()) <= 0.0 else stopped_reason)

    degenerate = float(w.sum()) <= 0.0 or ess <= 0.0
    if degenerate:
        post_draws, rhats, n_unique_post = {names[j]: np.array([], dtype=float) for j in range(d)}, np.full(d, float("nan"), dtype=float), 0
        ess_by_param = {names[j]: 0.0 for j in range(d)}
        mcse_by_param = {names[j]: float("nan") for j in range(d)}
    else:
        idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n_post)) / n_post), len(w) - 1)
        post_draws, rhats, n_unique_post = {names[j]: X_all[idx, j].copy() for j in range(d)}, _split_batch_rhat(X_all, w, rng=rng), int(len(np.unique(idx)))
        ess_by_param, mcse_by_param = _is_ess_and_mcse_by_param(X_all, w, names, ess)
    rhat_max_val = float(np.nanmax(rhats)) if np.any(np.isfinite(rhats)) else (float("inf") if np.any(np.isposinf(rhats)) else float("nan"))
    elapsed_tot = time.monotonic() - t_start
    out = {
        "sampler": "tempered_smc_amis",
        "rhat_method": "single_seed_random_split",
        "n_replicates": 1,
        "replicate_seeds": [int(seed)],
        "chain_id": np.zeros(0 if degenerate else int(n_post), dtype=int),
        "degenerate": degenerate, "posterior_draws": post_draws, "prior_draws": prior_draws,
        "all_draws": {names[j]: X_all[:, j] for j in range(d)}, "weights": w,
        "ess": round(ess, 2), "ess_by_param": ess_by_param, "mcse_by_param": mcse_by_param,
        "n_total_evals": int(smc_evals + n_is_total), "n_lik_evals": int(n_lik_evals),
        "n_post": int(0 if degenerate else n_post), "n_unique_post": n_unique_post, "pareto_k": _pareto_khat(log_w),
        "rhat_max": round(rhat_max_val, 4) if math.isfinite(rhat_max_val) else rhat_max_val,
        "rhat_by_param": {names[j]: (round(float(rhats[j]), 4) if math.isfinite(float(rhats[j])) else float(rhats[j])) for j in range(d)},
        "stopped_reason": stopped_reason, "ess_history": ess_history,
        "wall_seconds": round(elapsed_tot, 3), "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(n_lik_evals, 1), 3),
        "smc_telemetry": {
            "beta_final": round(float(beta), 6),
            "reached_beta1": bool(beta >= 1.0 - 1e-6),
            "n_temps": int(n_temps),
            "smc_evals": int(smc_evals),
            "n_is_draws": int(n_is_total),
            "smc_wall_s": round(float(smc_wall_s), 3),
            "mean_acc_rate": round(float(np.mean(acc_rates)), 4) if acc_rates else 0.0,
        },
    }
    if compute_batches:
        out["compute_telemetry"] = compute_batches
    return _emit_posterior_sidecar(
        out, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
    )


def _round_sig(val: float, decimals: int = 6) -> float:
    """Round ordinary magnitudes cleanly while retaining 8 significant figures for tiny non-zero numbers."""
    f = float(val)
    if not math.isfinite(f) or f == 0.0:
        return f
    if abs(f) >= 1e-3:
        return round(f, decimals)
    return float(f"{f:.8g}")


def identifiability_report(
    priors: list[PriorSpec], prior_draws: dict[str, np.ndarray], all_draws: dict[str, np.ndarray],
    weights: np.ndarray, *, n_train_obs: int, n_effective_streams: int | None = None,
) -> dict[str, Any]:
    """Audit parameter parsimony, prior-to-posterior variance contraction, and location-shift prior tension."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
        raise ValueError("identifiability_report requires finite, non-negative weights with positive total mass")
    w = w / float(np.sum(w))
    pos_w = w > 0.0
    w_pos = w[pos_w]
    per_param, constrained, partial, prior_dom, bound_hits, tension_params = {}, [], [], [], [], []
    for p in priors:
        xp_raw = np.asarray(prior_draws[p.name], dtype=float)
        xa_raw = np.asarray(all_draws[p.name], dtype=float)
        xp = xp_raw.reshape(-1)
        xa = xa_raw.reshape(-1)
        if xp.size == 0 or not np.all(np.isfinite(xp)):
            raise ValueError(f"identifiability_report requires finite non-empty prior_draws for '{p.name}'")
        if xa.size != w.size:
            raise ValueError(f"identifiability_report draw length mismatch for '{p.name}': {xa.size} vs weights {w.size}")
        xa_pos = xa[pos_w]
        if xa_pos.size == 0 or not np.all(np.isfinite(xa_pos)):
            raise ValueError(f"identifiability_report requires finite posterior draws on all positive-weight samples for '{p.name}'")
        pr_mean, pr_var = _wmean_var(xp)
        po_mean, po_var = _wmean_var(xa_pos, w_pos)
        pr_sd = math.sqrt(max(pr_var, 0.0))
        po_sd = math.sqrt(max(po_var, 0.0))
        contraction = max(0.0, 1.0 - (po_var / pr_var)) if pr_var > 1e-24 else 0.0
        sd_contraction = max(0.0, 1.0 - (po_sd / pr_sd)) if pr_sd > 1e-12 else 0.0
        if pr_sd > 1e-12:
            z_shift = abs(po_mean - pr_mean) / pr_sd
        elif abs(po_mean - pr_mean) > 1e-12:
            z_shift = 999.0
        else:
            z_shift = 0.0
        if xp.size >= 2:
            pr_q025, pr_q975 = (float(x) for x in np.quantile(xp, [0.025, 0.975]))
        else:
            pr_q025 = pr_q975 = pr_mean
        outside_pr95 = float(np.sum(w_pos[(xa_pos < pr_q025) | (xa_pos > pr_q975)]))
        order = np.argsort(xa_pos)
        cdf, last = np.cumsum(w_pos[order]), len(xa_pos) - 1
        q025, q50, q975 = (float(xa_pos[order[min(int(np.searchsorted(cdf, q)), last)]]) for q in (0.025, 0.50, 0.975))
        lo, hi = p._bounds()
        b_mass = 0.0
        if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
            span = hi - lo
            lo_mass = 0.0 if _prior_mode_at_lower_bound(p, lo) else float(np.sum(w_pos[xa_pos <= lo + 0.02 * span]))
            hi_mass = 0.0 if _prior_mode_at_upper_bound(p, hi) else float(np.sum(w_pos[xa_pos >= hi - 0.02 * span]))
            b_mass = max(lo_mass, hi_mass)
            if b_mass >= 0.25:
                bound_hits.append(f"{p.name} ({b_mass:.0%} near bound)")
        prior_tension = bool(z_shift > 2.5 or outside_pr95 > 0.50)
        location_shifted = bool(z_shift > 1.5 or outside_pr95 > 0.25)
        if prior_tension:
            tension_params.append(p.name)
        if contraction >= 0.50 or prior_tension:
            status, bucket = "data_constrained", constrained
        elif contraction >= 0.20 or location_shifted:
            status, bucket = "partially_identified", partial
        else:
            status, bucket = "prior_dominated", prior_dom
        bucket.append(p.name)
        per_param[p.name] = {
            "prior_mean": _round_sig(pr_mean, 6), "prior_sd": _round_sig(pr_sd, 6),
            "prior_95ci": [_round_sig(pr_q025, 6), _round_sig(pr_q975, 6)],
            "post_mean": _round_sig(po_mean, 6), "post_median": _round_sig(q50, 6),
            "post_sd": _round_sig(po_sd, 6), "post_95ci": [_round_sig(q025, 6), _round_sig(q975, 6)],
            "variance_contraction": round(contraction, 3), "sd_contraction": round(sd_contraction, 3),
            "z_shift": round(z_shift, 3), "outside_prior_95_frac": round(outside_pr95, 3),
            "prior_posterior_tension": prior_tension, "boundary_mass": round(b_mass, 3),
            "identifiability": status, "source": p.source,
        }
    n_free = len(priors)
    return {
        "n_free_params": n_free, "n_train_obs": int(n_train_obs),
        "n_effective_streams": int(n_effective_streams) if n_effective_streams is not None else None,
        "obs_per_param": round(n_train_obs / max(n_free, 1), 2),
        "n_data_constrained": len(constrained), "n_partially_identified": len(partial),
        "n_prior_dominated": len(prior_dom), "fraction_prior_dominated": round(len(prior_dom) / max(n_free, 1), 3),
        "n_prior_tension": len(tension_params), "prior_tension_params": tension_params,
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
    priors: list[PriorSpec],
    *,
    n_reps: int = 2,
    n_init: int = 1500,
    n_steps: int = 2,
    n_batch: int = 500,
    seed: int = 101,
    sampler: str = "auto",
    de_steps: int = 2400,
    workers: int = 1,
) -> dict[str, Any]:
    """Synthetic-data parameter recovery (shrinkage & z-score) to catch likelihood bugs before fitting real data.

    For high-dimensional models (`len(priors) >= 16`) or whenever importance sampling collapses
    (`ess < 50` or `pareto_k > 0.7`), `sampler="auto"` automatically uses `de_mcmc_ensemble` (#573).
    """
    rng, names = np.random.default_rng(seed), [p.name for p in priors]
    prior_ref = {p.name: p.sample(4000, rng) for p in priors}
    prior_var = {nm: max(float(np.var(prior_ref[nm])), 1e-12) for nm in names}
    q_lo, q_hi = {nm: float(np.quantile(prior_ref[nm], 0.15)) for nm in names}, {nm: float(np.quantile(prior_ref[nm], 0.85)) for nm in names}
    per_param_reps: dict[str, list[dict[str, float]]] = {nm: [] for nm in names}
    rep_ess: list[float] = []
    rep_rhats: list[float] = []
    unconverged_reps: list[dict[str, Any]] = []
    samplers_used: list[str] = []
    mode = str(sampler or "auto").strip().lower()
    for rep in range(max(1, int(n_reps))):
        theta_true = {nm: float(rng.uniform(q_lo[nm], q_hi[nm])) for nm in names}
        ll_fn = make_loglik_fn(sim_single_fn(theta_true, rng))
        rep_seed = seed + 17 * (rep + 1)
        use_de = (mode == "de_mcmc_ensemble") or (mode == "auto" and len(priors) >= 16)
        used_de_rep = False
        if use_de:
            res = de_mcmc_ensemble(
                ll_fn, priors, n_replicates=2, n_steps=max(60, int(de_steps)),
                burnin_frac=0.40, n_post=400, seed=rep_seed, workers=workers,
            )
            samplers_used.append("de_mcmc_ensemble")
            used_de_rep = True
        else:
            res = amis_imis(
                ll_fn, priors, n_init=n_init, n_steps=n_steps, n_batch=n_batch,
                n_post=300, ess_target=300.0, seed=rep_seed,
            )
            pk = res.get("pareto_k")
            is_collapse = (
                mode == "auto"
                and (
                    res.get("degenerate")
                    or float(res.get("ess", 0.0)) < 50.0
                    or (isinstance(pk, (int, float)) and math.isfinite(float(pk)) and float(pk) > 0.7)
                )
            )
            if is_collapse:
                res_de = de_mcmc_ensemble(
                    ll_fn, priors, n_replicates=2, n_steps=max(60, int(de_steps)),
                    burnin_frac=0.40, n_post=400, seed=rep_seed + 1000, workers=workers,
                )
                rh_de = res_de.get("rhat_max")
                de_ok = (
                    not res_de.get("degenerate")
                    and isinstance(rh_de, (int, float))
                    and math.isfinite(float(rh_de))
                    and float(rh_de) <= 1.20
                    and float(res_de.get("ess", 0.0)) > float(res.get("ess", 0.0))
                )
                if de_ok:
                    res = res_de
                    samplers_used.append("de_mcmc_ensemble_fallback")
                    used_de_rep = True
                else:
                    # Keep fallback diagnostics visible and fail recovery rather than certifying a collapsed AMIS fit
                    res = res_de
                    samplers_used.append("de_mcmc_ensemble_fallback_failed")
                    used_de_rep = True
            else:
                samplers_used.append("amis_imis")
        r_ess = float(res.get("ess", 0.0))
        rep_ess.append(r_ess)
        rh_val = res.get("rhat_max")
        rh_num = float(rh_val) if isinstance(rh_val, (int, float)) else None
        if rh_num is not None:
            rep_rhats.append(rh_num)
        pdraws = res.get("posterior_draws") if isinstance(res.get("posterior_draws"), dict) else {}
        draws_ok = bool(pdraws) and all(
            (arr := np.asarray(pdraws.get(nm, ()), dtype=float)).size > 0 and bool(np.all(np.isfinite(arr)))
            for nm in names
        )
        is_deg = bool(res.get("degenerate")) or (not draws_ok) or (not math.isfinite(r_ess)) or r_ess <= 0.0
        bad_rhat = used_de_rep and (rh_num is None or not math.isfinite(rh_num) or rh_num > 1.20)
        if is_deg or bad_rhat:
            unconverged_reps.append({
                "rep": rep,
                "sampler": samplers_used[-1],
                "degenerate": bool(res.get("degenerate")) or (not draws_ok),
                "ess": round(r_ess, 2) if math.isfinite(r_ess) else None,
                "rhat_max": round(rh_num, 4) if (rh_num is not None and math.isfinite(rh_num)) else None,
                "reason": "degenerate_or_nonfinite" if is_deg else "rhat_above_ceiling",
            })
            continue
        for nm in names:
            if res.get("all_draws") and res.get("weights") is not None and len(res["all_draws"].get(nm, ())) == len(res["weights"]) and len(res["weights"]) > 0:
                mu, var = _wmean_var(res["all_draws"][nm], res["weights"])
            else:
                mu, var = _wmean_var(res["posterior_draws"][nm])
            var = max(var, 1e-12)
            per_param_reps[nm].append({
                "truth": round(theta_true[nm], 6), "post_mean": round(mu, 6),
                "shrinkage": round(max(0.0, min(1.0, 1.0 - var / prior_var[nm])), 3),
                "z_score": round((mu - theta_true[nm]) / math.sqrt(var), 3),
            })
    summary, flagged_bias, poorly_id = {}, [], []
    for nm, rs in per_param_reps.items():
        if not rs:
            summary[nm] = {"mean_shrinkage": None, "max_abs_z": None, "status": "unconverged", "replicates": []}
            continue
        mean_s, max_z = float(np.mean([r["shrinkage"] for r in rs])), float(np.max([abs(r["z_score"]) for r in rs]))
        cls = "overfit_or_biased" if (mean_s >= 0.35 and max_z > 3.0) else ("prior_likelihood_conflict" if (mean_s < 0.25 and max_z > 3.0) else ("poorly_identified" if mean_s < 0.25 else "well_recovered"))
        if cls in ("overfit_or_biased", "prior_likelihood_conflict"):
            flagged_bias.append(nm)
        elif cls == "poorly_identified":
            poorly_id.append(nm)
        summary[nm] = {"mean_shrinkage": round(mean_s, 3), "max_abs_z": round(max_z, 3), "status": cls, "replicates": rs}
    fin_rh = [x for x in rep_rhats if math.isfinite(x)]
    max_rh = (float("inf") if any(math.isinf(x) for x in rep_rhats) else (round(max(fin_rh), 4) if fin_rh else None))
    return {
        "recovery_ok": bool((not flagged_bias) and (not unconverged_reps)),
        "n_reps": int(max(1, n_reps)),
        "min_rep_ess": round(min(rep_ess), 1) if rep_ess else 0.0,
        "max_rep_rhat": max_rh,
        "unconverged_reps": unconverged_reps,
        "sampler_used": samplers_used[0] if len(set(samplers_used)) == 1 else samplers_used,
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
        "per_metric": per_metric,
        "max_rel_diff": round(max_rel, 6) if math.isfinite(max_rel) else float("inf"),
        "dt_halving_max_rel_diff": round(max_rel, 6) if math.isfinite(max_rel) else float("inf"),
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


def check_burnin_equilibrium(
    trajectory_or_fn: Callable[[float], Mapping[str, Sequence[float] | np.ndarray]] | Mapping[str, Sequence[float] | np.ndarray],
    dt_prod: float | None = None,
    *,
    dt_burnin: float | None = None,
    dt_halving_max_rel_diff: float | None = None,
    stability_window_years: float = 20.0,
    cycle_period_years: float = 1.0,
    max_rel_drift_tol: float = 0.05,
    max_rel_drift: float | None = None,
    atol: float = 1e-6,
    non_stationary_justified: bool = False,
    non_stationary_justification: str = "",
    note: str = "",
) -> dict[str, Any]:
    """Verify end-of-burn-in stationarity at production timestep `dt_prod` with initial-year drivers held fixed.

    Accepts either a callable `fn(dt_prod) -> {metric: 1D trajectory}` or a pre-computed trajectory dict.
    For sub-annual stepping with >= 2 complete cycles inside `stability_window_years`, evaluates cycle-averaged
    mean & peak drift across complete periods (`cycle_period_years`) so seasonal limit cycles pass cleanly.
    Persists `burnin_stationarity_max_rel_drift` and `burnin_dt_matches_prod_dt` for Stage 2a / 2a.5 auditing.
    """
    import re as _re

    raw_tol = max_rel_drift if max_rel_drift is not None else max_rel_drift_tol
    if isinstance(raw_tol, bool) or not (math.isfinite(float(raw_tol)) and 0.0 <= float(raw_tol) <= 0.05):
        raise ValueError(f"max_rel_drift_tol must be a finite float in [0.0, 0.05] (got {raw_tol!r})")
    tol = float(raw_tol)
    if isinstance(atol, bool) or not (math.isfinite(float(atol)) and 0.0 <= float(atol) <= 1.0):
        raise ValueError(f"atol must be a finite float in [0.0, 1.0] (got {atol!r})")
    atol_f = float(atol)
    if isinstance(stability_window_years, bool) or not (math.isfinite(float(stability_window_years)) and float(stability_window_years) > 0.0):
        raise ValueError(f"stability_window_years must be finite and > 0 (got {stability_window_years!r})")
    win_yrs = float(stability_window_years)
    if isinstance(cycle_period_years, bool) or not (math.isfinite(float(cycle_period_years)) and float(cycle_period_years) > 0.0):
        raise ValueError(f"cycle_period_years must be finite and > 0 (got {cycle_period_years!r})")
    cyc_yrs = float(cycle_period_years)
    if dt_prod is not None and (isinstance(dt_prod, bool) or not (math.isfinite(float(dt_prod)) and float(dt_prod) > 0.0)):
        raise ValueError(f"dt_prod must be finite and > 0 (got {dt_prod!r})")
    if dt_burnin is not None and (isinstance(dt_burnin, bool) or not (math.isfinite(float(dt_burnin)) and float(dt_burnin) > 0.0)):
        raise ValueError(f"dt_burnin must be finite and > 0 (got {dt_burnin!r})")
    if dt_halving_max_rel_diff is not None:
        if isinstance(dt_halving_max_rel_diff, bool):
            raise ValueError(f"dt_halving_max_rel_diff must be a finite float >= 0 (got {dt_halving_max_rel_diff!r})")
        try:
            dt_halv_val = float(dt_halving_max_rel_diff)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dt_halving_max_rel_diff must be a finite float >= 0 (got {dt_halving_max_rel_diff!r})") from exc
        if not (math.isfinite(dt_halv_val) and dt_halv_val >= 0.0):
            raise ValueError(f"dt_halving_max_rel_diff must be finite and >= 0 (got {dt_halving_max_rel_diff!r})")
    else:
        dt_halv_val = None

    was_callable = callable(trajectory_or_fn)
    if was_callable:
        if dt_prod is None:
            raise ValueError("dt_prod is required when passing a callable to check_burnin_equilibrium")
        trajs = trajectory_or_fn(float(dt_prod))
    else:
        trajs = trajectory_or_fn
    if not isinstance(trajs, Mapping) or not trajs:
        raise ValueError("check_burnin_equilibrium requires a non-empty mapping of {metric: 1D trajectory}")

    dt_p = float(dt_prod) if dt_prod is not None else None
    dt_b = float(dt_burnin) if dt_burnin is not None else None
    dt_matches: bool | None
    if dt_p is not None and dt_b is not None:
        dt_matches = abs(dt_b - dt_p) <= 1e-3 * max(dt_b, dt_p)
    elif dt_p is not None and was_callable:
        dt_matches = True
    else:
        dt_matches = None

    per_metric: dict[str, dict[str, Any]] = {}
    max_drift = 0.0
    all_finite = True
    n_win_limit = max(2, int(round(win_yrs / dt_p)) + 1) if (dt_p is not None and dt_p > 0.0) else None
    steps_per_cycle = int(round(cyc_yrs / dt_p)) if (dt_p is not None and dt_p > 0.0 and cyc_yrs > dt_p * 1.5) else 0
    for mk, raw_seq in sorted((str(k), v) for k, v in trajs.items()):
        arr = np.asarray(raw_seq, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"burn-in trajectory for '{mk}' must be 1D (got shape {arr.shape})")
        if arr.size < 2:
            raise ValueError(f"burn-in trajectory for '{mk}' must contain at least 2 time points (got {arr.size})")
        win = arr[-n_win_limit:] if (n_win_limit is not None and arr.size > n_win_limit) else arr
        if not np.all(np.isfinite(win)):
            all_finite = False
            max_drift = float("inf")
            per_metric[mk] = {
                "n_points": int(win.size),
                "total_points": int(arr.size),
                "finite": False,
                "rel_drift": None,
                "passed": False,
            }
            continue
        start_v, end_v = float(win[0]), float(win[-1])
        lo_v, hi_v = float(np.min(win)), float(np.max(win))
        scale = max(abs(start_v), abs(end_v), float(np.max(np.abs(win))))
        raw_rel_drift = ((hi_v - lo_v) / scale) if scale > atol_f else 0.0
        end_rel = ((end_v - start_v) / scale) if scale > atol_f else 0.0

        cycle_averaged = False
        cycle_meta: dict[str, Any] = {}
        rel_drift = raw_rel_drift
        if steps_per_cycle >= 2 and (win.size // steps_per_cycle) >= 2:
            n_cyc = int(win.size // steps_per_cycle)
            blocks = win[-(n_cyc * steps_per_cycle) :].reshape(n_cyc, steps_per_cycle)
            c_means = np.mean(blocks, axis=1)
            c_peaks = np.max(blocks, axis=1)
            cm_lo, cm_hi = float(np.min(c_means)), float(np.max(c_means))
            cp_lo, cp_hi = float(np.min(c_peaks)), float(np.max(c_peaks))
            cm_sc = max(abs(cm_lo), abs(cm_hi), float(np.max(np.abs(c_means))))
            cp_sc = max(abs(cp_lo), abs(cp_hi), float(np.max(np.abs(c_peaks))))
            cm_drift = ((cm_hi - cm_lo) / cm_sc) if cm_sc > atol_f else 0.0
            cp_drift = ((cp_hi - cp_lo) / cp_sc) if cp_sc > atol_f else 0.0
            rel_drift = max(cm_drift, cp_drift)
            cycle_averaged = True
            cycle_meta = {
                "cycle_averaged": True,
                "n_cycles": n_cyc,
                "cycle_period_years": cyc_yrs,
                "cycle_mean_min": _round_sig(cm_lo, 8),
                "cycle_mean_max": _round_sig(cm_hi, 8),
                "cycle_peak_min": _round_sig(cp_lo, 8),
                "cycle_peak_max": _round_sig(cp_hi, 8),
                "raw_rel_drift": _round_sig(raw_rel_drift, 6),
            }

        max_drift = max(max_drift, rel_drift)
        rec_m: dict[str, Any] = {
            "n_points": int(win.size),
            "total_points": int(arr.size),
            "start": _round_sig(start_v, 8),
            "end": _round_sig(end_v, 8),
            "min": _round_sig(lo_v, 8),
            "max": _round_sig(hi_v, 8),
            "rel_drift": _round_sig(rel_drift, 6),
            "end_rel_change": _round_sig(end_rel, 6),
            "passed": bool(rel_drift <= tol),
        }
        if cycle_averaged:
            rec_m.update(cycle_meta)
        per_metric[mk] = rec_m

    just_clean = non_stationary_justification.strip() if isinstance(non_stationary_justification, str) else ""
    valid_nonstat = bool(
        non_stationary_justified is True
        and len(just_clean) >= 15
        and len(_re.findall(r"[A-Za-z]{2,}", just_clean)) >= 3
    )
    dt_ok = (dt_matches is not False) or (dt_halv_val is not None and 0.0 <= dt_halv_val <= 0.02)
    passed = bool(all_finite and (max_drift <= tol or valid_nonstat) and dt_ok)
    out: dict[str, Any] = {
        "burnin_stationarity_max_rel_drift": _round_sig(max_drift, 6) if math.isfinite(max_drift) else None,
        "burnin_dt_matches_prod_dt": dt_matches,
        "dt_prod": dt_p,
        "dt_burnin": dt_b,
        "stability_window_years": win_yrs,
        "max_rel_drift_tol": tol,
        "atol": atol_f,
        "non_stationary_justified": bool(non_stationary_justified is True),
        "non_stationary_justification": just_clean,
        "per_metric": per_metric,
        "passed": passed,
    }
    if dt_halv_val is not None:
        out["dt_halving_max_rel_diff"] = _round_sig(dt_halv_val, 6)
    if note:
        out["note"] = str(note)
    return out


def check_parameter_ordering(
    draws: Mapping[str, Sequence[float] | np.ndarray],
    constraints: Sequence[str | Mapping[str, Any]],
    *,
    weights: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate declarative physical/biological ordering inequalities (e.g. `'a < b'`) across posterior draws."""
    import re as _re

    if not isinstance(draws, Mapping) or not draws:
        raise ValueError("check_parameter_ordering requires a non-empty mapping of parameter draws")
    order_re = _re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|<|>)\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=float).ravel()
        if w_arr.size == 0 or not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0) or float(np.sum(w_arr)) <= 0.0:
            raise ValueError("weights must be finite, non-negative, and sum to > 0")
        w_arr = w_arr / float(np.sum(w_arr))

    results: list[dict[str, Any]] = []
    missing_params: list[str] = []
    n_violated = 0
    for item in constraints:
        if isinstance(item, str):
            m = order_re.match(item)
            if not m:
                raise ValueError(f"invalid ordering constraint expression {item!r}; expected '<param_a> <op> <param_b>'")
            lhs, op, rhs = m.group(1), m.group(2), m.group(3)
            expr = f"{lhs} {op} {rhs}"
            rationale = ""
        elif isinstance(item, Mapping):
            c_str = item.get("constraint")
            if isinstance(c_str, str) and c_str.strip() and not (item.get("lhs") and item.get("rhs")):
                m = order_re.match(c_str)
                if not m:
                    raise ValueError(f"invalid ordering constraint expression {c_str!r}")
                lhs, op, rhs = m.group(1), m.group(2), m.group(3)
            else:
                lhs = str(item.get("lhs") or "").strip()
                op = str(item.get("op") or "").strip()
                rhs = str(item.get("rhs") or "").strip()
            if not lhs or not rhs or op not in ("<", "<=", ">", ">="):
                raise ValueError(f"invalid ordering constraint mapping {dict(item)!r}")
            expr = f"{lhs} {op} {rhs}"
            rationale = str(item.get("rationale") or "").strip()
        else:
            raise ValueError(f"unsupported ordering constraint type: {type(item).__name__}")

        if lhs not in draws or rhs not in draws:
            for nm in (lhs, rhs):
                if nm not in draws and nm not in missing_params:
                    missing_params.append(nm)
            n_violated += 1
            results.append({"constraint": expr, "lhs": lhs, "op": op, "rhs": rhs, "passed": False, "error": "missing_parameter"})
            continue

        a = np.asarray(draws[lhs], dtype=float).ravel()
        b = np.asarray(draws[rhs], dtype=float).ravel()
        if a.size == 0 or a.size != b.size:
            raise ValueError(f"draw length mismatch for '{expr}': {a.size} vs {b.size}")
        if w_arr is not None and w_arr.size != a.size:
            raise ValueError(f"weights length ({w_arr.size}) != draw length ({a.size}) for '{expr}'")
        if w_arr is not None:
            active = w_arr > 0.0
            a_ev, b_ev, w_ev = a[active], b[active], w_arr[active]
        else:
            a_ev, b_ev, w_ev = a, b, None
        fin = np.isfinite(a_ev) & np.isfinite(b_ev)
        if op == "<":
            ok_mask = fin & (a_ev < b_ev)
            margin = b_ev - a_ev
        elif op == "<=":
            ok_mask = fin & (a_ev <= b_ev)
            margin = b_ev - a_ev
        elif op == ">":
            ok_mask = fin & (a_ev > b_ev)
            margin = a_ev - b_ev
        else:
            ok_mask = fin & (a_ev >= b_ev)
            margin = a_ev - b_ev
        viol_mask = ~ok_mask
        v_cnt = int(np.sum(viol_mask))
        v_frac = float(np.sum(w_ev[viol_mask])) if w_ev is not None else float(v_cnt / a_ev.size)
        fin_m = margin[fin]
        min_m = float(np.min(fin_m)) if fin_m.size else None
        passed_c = (v_cnt == 0)
        if not passed_c:
            n_violated += 1
        rec: dict[str, Any] = {
            "constraint": expr,
            "lhs": lhs,
            "op": op,
            "rhs": rhs,
            "n_draws": int(a_ev.size),
            "violation_count": v_cnt,
            "violation_frac": round(v_frac, 6),
            "min_margin": _round_sig(min_m, 6) if (min_m is not None and math.isfinite(min_m)) else None,
            "passed": passed_c,
        }
        if rationale:
            rec["rationale"] = rationale
        results.append(rec)

    return {
        "n_constraints": len(results),
        "n_violated": n_violated,
        "missing_parameters": missing_params,
        "constraints": results,
        "passed": bool(n_violated == 0 and not missing_params),
    }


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


_POOL_LOCK = threading.Lock()
_REUSE_POOLS: dict[tuple[int, str, int], concurrent.futures.ProcessPoolExecutor] = {}
_POOL_SCOPE_LOCAL = threading.local()


def _pool_scope_stack() -> list[dict[str, Any]]:
    stack = getattr(_POOL_SCOPE_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _POOL_SCOPE_LOCAL.stack = stack
    return stack


def _shutdown_executor_quiet(ex: concurrent.futures.ProcessPoolExecutor) -> None:
    try:
        ex.shutdown(wait=True, cancel_futures=False)
    except Exception:
        try:
            ex.shutdown(wait=False)
        except Exception:
            pass


def shutdown_parallel_pool() -> None:
    """Cleanly shut down any process-wide cached `run_parallel(..., reuse_pool=True)` worker pools."""
    pid = os.getpid()
    with _POOL_LOCK:
        stale = [k for k in _REUSE_POOLS if k[0] == pid]
        pools = [_REUSE_POOLS.pop(k) for k in stale]
    for ex in pools:
        _shutdown_executor_quiet(ex)


atexit.register(shutdown_parallel_pool)


@contextlib.contextmanager
def parallel_pool(max_workers: int | None = None) -> Iterator[None]:
    """Scope-managed persistent worker pool for repeated `run_parallel()` batches (e.g., inside `amis_imis` / `tempered_smc_amis`).

    Workers are forked/spawned lazily on the first `run_parallel()` call inside the scope, reused for all
    subsequent batches in that scope (avoiding repeated fork/teardown overhead), and shut down cleanly on exit
    so parent globals mutated between separate calibration folds are never stale across scopes.
    Nested `parallel_pool()` scopes reuse the outermost active scope.
    """
    stack = _pool_scope_stack()
    if stack:
        yield
        return
    scope: dict[str, Any] = {
        "pid": os.getpid(),
        "default_max_workers": None if max_workers is None else max(1, int(max_workers)),
        "pools": {},
    }
    stack.append(scope)
    try:
        yield
    finally:
        stack.pop()
        if scope["pid"] == os.getpid():
            for ex in scope["pools"].values():
                _shutdown_executor_quiet(ex)
        scope["pools"].clear()


def _get_or_create_pool(
    cache: dict[tuple[int, str, int], concurrent.futures.ProcessPoolExecutor],
    key: tuple[int, str, int],
    *,
    locked: bool = False,
) -> concurrent.futures.ProcessPoolExecutor:
    _, sm, workers = key
    if locked:
        with _POOL_LOCK:
            ex = cache.get(key)
            if ex is None:
                ex = concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context(sm),
                    initializer=_parallel_worker_init,
                )
                cache[key] = ex
            return ex
    ex = cache.get(key)
    if ex is None:
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context(sm),
            initializer=_parallel_worker_init,
        )
        cache[key] = ex
    return ex


def run_parallel(
    fn: Callable[[Any], Any],
    items: list[Any],
    *,
    max_workers: int | None = None,
    chunksize: int | None = None,
    reuse_pool: bool = False,
) -> list[Any]:
    """Run independent compute items across CPU cores with persistent-pool reuse and safe sequential fallback."""
    seq = list(items)
    stack = _pool_scope_stack()
    active_scope = stack[-1] if (stack and stack[-1]["pid"] == os.getpid()) else None
    eff_max = max_workers if max_workers is not None else (active_scope["default_max_workers"] if active_scope else None)
    workers = min(len(seq), _available_cpus() if eff_max is None else max(1, int(eff_max)))
    env_sm = os.environ.get("V3_PARALLEL_START_METHOD", "").strip().lower()
    if env_sm in ("spawn", "fork", "forkserver"):
        sm = env_sm
    else:
        sm = multiprocessing.get_start_method(allow_none=True) or ("fork" if sys.platform.startswith("linux") else "spawn")
    if len(seq) <= 1 or workers <= 1 or (sm != "fork" and not _is_spawn_importable(fn)):
        return [fn(x) for x in seq]
    try:
        # O(1) picklability check on fn + representative item instead of serializing the whole batch twice
        pickle.dumps((fn, seq[0]))
    except Exception:
        return [fn(x) for x in seq]

    cs = max(1, int(chunksize)) if chunksize is not None else max(1, min(32, len(seq) // max(workers * 4, 1)))
    key = (os.getpid(), sm, workers)

    if active_scope is not None:
        # Reuse a larger already-warm pool in the same scope if available to avoid spawning extra pools for smaller batches
        ex = None
        for (k_pid, k_sm, k_w), cand in active_scope["pools"].items():
            if k_pid == key[0] and k_sm == key[1] and k_w >= workers:
                ex = cand
                key = (k_pid, k_sm, k_w)
                break
        if ex is None:
            try:
                ex = _get_or_create_pool(active_scope["pools"], key, locked=False)
            except Exception:
                return [fn(x) for x in seq]
        try:
            return list(ex.map(fn, seq, chunksize=cs))
        except (concurrent.futures.process.BrokenProcessPool, OSError):
            broken = active_scope["pools"].pop(key, None)
            if broken is not None:
                _shutdown_executor_quiet(broken)
            return [fn(x) for x in seq]
        except (pickle.PicklingError, TypeError, AttributeError):
            return [fn(x) for x in seq]

    if reuse_pool:
        try:
            ex = _get_or_create_pool(_REUSE_POOLS, key, locked=True)
        except Exception:
            return [fn(x) for x in seq]
        try:
            return list(ex.map(fn, seq, chunksize=cs))
        except (concurrent.futures.process.BrokenProcessPool, OSError):
            with _POOL_LOCK:
                broken = _REUSE_POOLS.pop(key, None)
            if broken is not None:
                _shutdown_executor_quiet(broken)
            return [fn(x) for x in seq]
        except (pickle.PicklingError, TypeError, AttributeError):
            return [fn(x) for x in seq]

    try:
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context(sm),
            initializer=_parallel_worker_init,
        )
    except Exception:
        return [fn(x) for x in seq]
    with ex:
        try:
            return list(ex.map(fn, seq, chunksize=cs))
        except (pickle.PicklingError, TypeError, AttributeError):
            return [fn(x) for x in seq]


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


def _apply_score_transform(arr: np.ndarray, transform: str) -> np.ndarray | None:
    t = str(transform or "identity").strip().lower()
    if t in ("identity", "none", "linear"):
        return arr
    if t == "sqrt":
        if np.any(arr < -1e-9):
            return None
        return np.sqrt(np.maximum(arr, 0.0))
    if t == "log1p":
        if np.any(arr < -1e-9):
            return None
        return np.log1p(np.maximum(arr, 0.0))
    if t in ("arcsine_sqrt", "asin_sqrt"):
        if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
            return None
        return np.arcsin(np.sqrt(np.clip(arr, 0.0, 1.0)))
    raise ValueError(f"Unsupported transform={transform!r}; expected one of identity, sqrt, log1p, arcsine_sqrt")


def scoring_rule_loglik(
    sim_replicates: np.ndarray,
    observed: np.ndarray,
    *,
    method: str = "crps",
    transform: str = "sqrt",
    obs_sd: np.ndarray | float | None = None,
    n_effective_units: float | None = None,
    temperature: float | None = None,
    shrinkage: float = 0.10,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Generalized-Bayes scoring-rule or shrinkage synthetic log-likelihood for stochastic free-run simulators.

    Scores `M >= 2` stochastic free-run replicates `(M, K)` against observed vector `(K,)` without particle collapse:
      - `method="crps"` (default): unbiased finite-ensemble Fair CRPS summed across `K` cells in O(M log M) time.
      - `method="energy"`: multivariate Fair Energy Score preserving cross-cell correlation.
      - `method="bsl"`: Wood shrinkage Bayesian Synthetic Likelihood (requires `M >= 4`).
    Use Common Random Numbers (fixed RNG seed per evaluation batch) for smooth surfaces inside `tempered_smc_amis()`.
    """
    meth = str(method or "crps").strip().lower()
    if meth not in ("crps", "energy", "bsl"):
        raise ValueError(f"Unsupported method={method!r}; expected one of crps, energy, bsl")
    sims = np.asarray(sim_replicates, dtype=float)
    obs = np.asarray(observed, dtype=float).ravel()
    if sims.ndim == 1:
        sims = sims[:, None]
    if sims.ndim != 2 or obs.size == 0 or sims.shape[1] != obs.size:
        raise ValueError(f"sim_replicates shape {sims.shape} incompatible with observed shape {obs.shape}")
    m_rep, k_obs = int(sims.shape[0]), int(obs.size)
    min_rep = 4 if meth == "bsl" else 2
    if m_rep < min_rep:
        raise ValueError(f"scoring_rule_loglik(method={meth!r}) requires at least {min_rep} replicates, got {m_rep}")
    if temperature is not None and (not math.isfinite(float(temperature)) or float(temperature) <= 0.0):
        raise ValueError("temperature must be finite and > 0")
    if n_effective_units is not None and (not math.isfinite(float(n_effective_units)) or float(n_effective_units) <= 0.0):
        raise ValueError("n_effective_units must be finite and > 0")
    if not math.isfinite(float(shrinkage)) or not (0.0 <= float(shrinkage) <= 1.0):
        raise ValueError("shrinkage must be finite and in [0, 1]")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("eps must be finite and > 0")

    invalid_out = {
        "loglik": -float("inf"), "raw_score": float("inf"), "per_obs_score": np.full(k_obs, np.nan),
        "scale_weight": 0.0, "n_replicates": m_rep, "n_obs": k_obs, "method": meth, "transform": str(transform), "valid": False,
    }
    if not (np.all(np.isfinite(sims)) and np.all(np.isfinite(obs))):
        return invalid_out

    sx = _apply_score_transform(sims, transform)
    oy = _apply_score_transform(obs, transform)
    if oy is None:
        raise ValueError(f"observed contains out-of-domain values for transform={transform!r}")
    if sx is None:
        return invalid_out
    if obs_sd is not None:
        sd_arr = np.asarray(obs_sd, dtype=float)
        if sd_arr.ndim == 0:
            sd_vec = np.full(k_obs, float(sd_arr))
        else:
            sd_vec = sd_arr.ravel()
            if sd_vec.size != k_obs:
                raise ValueError(f"obs_sd length {sd_vec.size} != observed length {k_obs}")
        if not np.all(np.isfinite(sd_vec)) or np.any(sd_vec <= 0.0):
            raise ValueError("obs_sd must be finite and strictly positive")
        sx = sx / sd_vec[None, :]
        oy = oy / sd_vec
        if not (np.all(np.isfinite(sx)) and np.all(np.isfinite(oy))):
            return invalid_out

    weight = float(temperature) if temperature is not None else 1.0
    if n_effective_units is not None:
        weight *= min(1.0, float(n_effective_units) / float(k_obs))

    if meth == "crps":
        # Exact O(M log M) fair CRPS per coordinate: mean(|X - y|) - (1 / (M*(M-1))) * sum_r (2r - M + 1) * X_(r)
        scale_c = float(max(np.max(np.abs(sx)), np.max(np.abs(oy)), 1.0))
        sxs, oys = sx / scale_c, oy / scale_c
        term1 = np.mean(np.abs(sxs - oys[None, :]), axis=0)
        sx_sorted = np.sort(sxs, axis=0)
        coeff = (2.0 * np.arange(m_rep, dtype=float) - float(m_rep) + 1.0)[:, None]
        term2 = np.sum(coeff * sx_sorted, axis=0) / float(m_rep * (m_rep - 1))
        diff_c = (term1 - term2) * scale_c
        if not np.all(np.isfinite(diff_c)):
            return invalid_out
        per_obs = np.maximum(0.0, diff_c)
        raw_score = float(np.sum(per_obs))
        ll = -weight * raw_score
    elif meth == "energy":
        scale_e = float(max(np.max(np.abs(sx)), np.max(np.abs(oy)), 1.0))
        sxs, oys = sx / scale_e, oy / scale_e
        d_obs = np.linalg.norm(sxs - oys[None, :], axis=1)
        diffs = sxs[:, None, :] - sxs[None, :, :]
        d_pair = np.linalg.norm(diffs, axis=2)
        if not (np.all(np.isfinite(d_obs)) and np.all(np.isfinite(d_pair))):
            return invalid_out
        raw_unclamped = (float(np.mean(d_obs)) - 0.5 * float(np.sum(d_pair)) / float(m_rep * (m_rep - 1))) * scale_e
        if not math.isfinite(raw_unclamped):
            return invalid_out
        raw_score = max(0.0, raw_unclamped)
        per_obs = np.full(k_obs, raw_score / float(k_obs))
        ll = -weight * raw_score
    else:
        lam = float(np.clip(shrinkage, 0.0, 1.0))
        mu = np.mean(sx, axis=0)
        xc = sx - mu[None, :]
        cov = (xc.T @ xc) / float(m_rep - 1)
        diag_cov = np.diag(np.diag(cov))
        reg_cov = (1.0 - lam) * cov + lam * diag_cov + float(max(eps, 1e-12)) * np.eye(k_obs)
        try:
            chol = np.linalg.cholesky(reg_cov)
        except np.linalg.LinAlgError:
            return invalid_out
        diff = oy - mu
        sol = np.linalg.solve(chol, diff)
        quad = float(np.dot(sol, sol))
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        raw_ll = -0.5 * (float(k_obs) * math.log(2.0 * math.pi) + logdet + quad)
        raw_score = -raw_ll
        per_obs = 0.5 * (sol * sol)
        ll = weight * raw_ll

    if not math.isfinite(ll):
        return invalid_out
    return {
        "loglik": float(ll), "raw_score": float(raw_score), "per_obs_score": per_obs,
        "scale_weight": float(weight), "n_replicates": m_rep, "n_obs": k_obs,
        "method": meth, "transform": str(transform), "valid": True,
    }


def _smc_log_normalize(lw_u: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    lw_max = float(np.max(lw_u))
    shifted = np.exp(lw_u - lw_max) if math.isfinite(lw_max) else np.zeros_like(lw_u)
    s_sum = float(np.sum(shifted))
    if not (math.isfinite(lw_max) and math.isfinite(s_sum) and s_sum > 0.0):
        return -float("inf"), np.full_like(lw_u, -float("inf")), np.zeros_like(lw_u), 0.0
    lse = lw_max + math.log(s_sum)
    w = shifted / s_sum
    ess = float(1.0 / np.sum(w * w))
    return lse, lw_u - lse, w, ess


def _smc_systematic_resample(particles: np.ndarray, w_alive: np.ndarray, alive: np.ndarray, n_p: int, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(w_alive)
    cdf /= cdf[-1]
    idx = alive[np.minimum(np.searchsorted(cdf, (rng.random() + np.arange(n_p)) / n_p, side="right"), alive.size - 1)]
    return particles[idx].copy()


def run_smc_likelihood(
    init_particles_fn: Callable[..., np.ndarray], transition_fn: Callable[..., np.ndarray],
    obs_loglik_fn: Callable[..., np.ndarray], observations: Sequence[Any] | np.ndarray, *,
    n_particles: int = 256, ess_resample_frac: float = 0.5, seed: int = 0,
    proposal_fn: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
    rejuvenate_fn: Callable[..., np.ndarray] | None = None,
    adaptive_temper_ess_frac: float | None = None,
    max_temper_substeps: int = 12,
    return_final_particles: bool = False,
) -> dict[str, Any]:
    """Vectorized SMC / particle-filter marginal log-likelihood with optional guided proposals, crash-step tempering & origin-state export."""
    n_p, ess_frac = int(n_particles), float(ess_resample_frac)
    if n_p < 2 or not (math.isfinite(ess_frac) and 0.0 <= ess_frac <= 1.0):
        raise ValueError("run_smc_likelihood requires n_particles >= 2 and ess_resample_frac in [0, 1]")
    if adaptive_temper_ess_frac is not None:
        if not (math.isfinite(float(adaptive_temper_ess_frac)) and 0.0 < float(adaptive_temper_ess_frac) <= 1.0):
            raise ValueError("adaptive_temper_ess_frac must be in (0, 1]")
        if rejuvenate_fn is None:
            raise ValueError("adaptive_temper_ess_frac requires rejuvenate_fn")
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
        res0: dict[str, Any] = {"loglik": 0.0, "n_steps": 0, "n_particles": n_p, "min_ess": float(n_p), "mean_ess": float(n_p), "ess_history": np.empty(0, dtype=float), "resample_count": 0, "temper_substeps": 0, "collapsed": False, "filtered_mean": empty, "filtered_q05": empty.copy(), "filtered_q95": empty.copy()}
        if return_final_particles:
            res0["final_particles"] = particles.copy()
            res0["final_weights"] = np.full(n_p, 1.0 / n_p)
        return res0

    f_mean, f_q05, f_q95 = np.full((T, *sshape), np.nan), np.full((T, *sshape), np.nan), np.full((T, *sshape), np.nan)
    ess_hist, log_w, total_ll, resamples, temper_substeps, collapsed, thresh = np.zeros(T), np.full(n_p, -math.log(n_p)), 0.0, 0, 0, False, ess_frac * n_p
    temper_trig = (float(adaptive_temper_ess_frac) * n_p) if (adaptive_temper_ess_frac is not None and rejuvenate_fn is not None) else None
    for t in range(T):
        if proposal_fn is not None:
            p_next, log_corr = proposal_fn(particles, observations[t], t, rng)
            particles = np.asarray(p_next, dtype=float)
            corr = np.asarray(log_corr, dtype=float).ravel()
            if corr.shape != (n_p,):
                raise ValueError(f"proposal_fn log_corr returned shape {corr.shape}, expected ({n_p},)")
        else:
            particles = np.asarray(transition_fn(particles, rng) if tr_two else transition_fn(particles, t, rng), dtype=float)
            corr = None
        if particles.shape != (n_p, *sshape):
            raise ValueError(f"transition_fn returned shape {particles.shape}, expected {(n_p, *sshape)}")
        fin = np.all(np.isfinite(particles.reshape(n_p, -1)), axis=1)
        inc_ll = np.asarray(obs_loglik_fn(particles, observations[t], t) if ob_three else obs_loglik_fn(particles, observations[t]), dtype=float).ravel()
        if inc_ll.shape != (n_p,):
            raise ValueError(f"obs_loglik_fn returned shape {inc_ll.shape}, expected ({n_p},)")
        eff_ll = inc_ll if corr is None else (inc_ll + corr)
        safe_ll = np.where(fin & np.isfinite(eff_ll), eff_ll, -np.inf)
        step_lse, lw_full, w_full, ess_full = _smc_log_normalize(log_w + safe_ll)

        if temper_trig is not None and ess_full < temper_trig and np.any(np.isfinite(safe_ll)):
            # Apply complete proposal correction ONCE before tempering ONLY the observation likelihood
            if corr is not None:
                safe_corr = np.where(fin & np.isfinite(corr), corr, -np.inf)
                lse_corr, cur_lw, _, _ = _smc_log_normalize(log_w + safe_corr)
                if not math.isfinite(lse_corr):
                    total_ll, collapsed = -float("inf"), True
                    break
                step_acc = lse_corr
            else:
                cur_lw = log_w.copy()
                step_acc = 0.0
            gamma, cur_p = 0.0, particles
            cur_ll = np.where(fin & np.isfinite(inc_ll), inc_ll, -np.inf)
            ess_bridge = max(2.0, min(max(thresh, temper_trig), 0.5 * n_p))
            max_sub = max(2, int(max_temper_substeps))
            for sub_i in range(max_sub):
                rem = 1.0 - gamma
                lse_r, lw_r, w_r, ess_r = _smc_log_normalize(cur_lw + rem * cur_ll)
                if ess_r >= ess_bridge or sub_i == max_sub - 1:
                    dg, lse_s, lw_s, w_s, ess_s = rem, lse_r, lw_r, w_r, ess_r
                else:
                    lo_g, hi_g = 0.0, rem
                    for _ in range(20):
                        mid = 0.5 * (lo_g + hi_g)
                        _, _, _, e_m = _smc_log_normalize(cur_lw + mid * cur_ll)
                        if e_m >= ess_bridge:
                            lo_g = mid
                        else:
                            hi_g = mid
                    dg = max(lo_g, min(rem, 1e-3))
                    lse_s, lw_s, w_s, ess_s = _smc_log_normalize(cur_lw + dg * cur_ll)
                if not math.isfinite(lse_s):
                    step_acc, collapsed = -float("inf"), True
                    break
                step_acc += lse_s
                gamma = min(1.0, gamma + dg)
                cur_lw = lw_s
                if gamma < 1.0 - 1e-9:
                    fin_s = np.all(np.isfinite(cur_p.reshape(n_p, -1)), axis=1)
                    alive_s = np.flatnonzero((w_s > 0.0) & fin_s)
                    if alive_s.size == 0:
                        step_acc, collapsed = -float("inf"), True
                        break
                    w_as = w_s[alive_s] / float(np.sum(w_s[alive_s]))
                    cur_p = _smc_systematic_resample(cur_p, w_as, alive_s, n_p, rng)
                    cur_lw.fill(-math.log(n_p))
                    resamples += 1
                    temper_substeps += 1
                    cur_p = np.asarray(rejuvenate_fn(cur_p, observations[t], t, gamma, rng), dtype=float)
                    if cur_p.shape != (n_p, *sshape):
                        raise ValueError(f"rejuvenate_fn returned shape {cur_p.shape}, expected {(n_p, *sshape)}")
                    fin_s = np.all(np.isfinite(cur_p.reshape(n_p, -1)), axis=1)
                    inc_new = np.asarray(obs_loglik_fn(cur_p, observations[t], t) if ob_three else obs_loglik_fn(cur_p, observations[t]), dtype=float).ravel()
                    if inc_new.shape != (n_p,):
                        raise ValueError(f"obs_loglik_fn returned shape {inc_new.shape}, expected ({n_p},)")
                    cur_ll = np.where(fin_s & np.isfinite(inc_new), inc_new, -np.inf)
                else:
                    particles, log_w, w, ess_t = cur_p, cur_lw, w_s, ess_s
                    fin = np.all(np.isfinite(particles.reshape(n_p, -1)), axis=1)
                    break
            if collapsed or not math.isfinite(step_acc):
                total_ll, collapsed = -float("inf"), True
                break
            total_ll += step_acc
            ess_hist[t] = ess_t
        else:
            if not math.isfinite(step_lse):
                total_ll, collapsed = -float("inf"), True
                break
            total_ll, log_w, w, ess_t = total_ll + step_lse, lw_full, w_full, ess_full
            ess_hist[t] = ess_t

        alive = np.flatnonzero((w > 0.0) & fin)
        if alive.size == 0:
            total_ll, collapsed = -float("inf"), True
            break
        w_a, p_a = w[alive] / float(np.sum(w[alive])), particles[alive]
        f_mean[t] = np.tensordot(w_a, p_a, axes=(0, 0))
        f_q05[t], f_q95[t] = _weighted_quantiles(p_a, w_a, (0.05, 0.95))
        if ess_t < thresh:
            particles = _smc_systematic_resample(particles, w_a, alive, n_p, rng)
            log_w.fill(-math.log(n_p))
            resamples += 1
    out: dict[str, Any] = {
        "loglik": float(total_ll), "n_steps": int(T), "n_particles": n_p,
        "min_ess": float(np.min(ess_hist)), "mean_ess": float(np.mean(ess_hist)),
        "ess_history": ess_hist, "resample_count": int(resamples), "temper_substeps": int(temper_substeps),
        "collapsed": collapsed, "filtered_mean": f_mean, "filtered_q05": f_q05, "filtered_q95": f_q95,
    }
    if return_final_particles:
        out["final_particles"] = particles.copy()
        w_fin = np.zeros(n_p, dtype=float)
        if not collapsed:
            alive_fin = np.isfinite(log_w) & np.all(np.isfinite(particles.reshape(n_p, -1)), axis=1)
            if np.any(alive_fin):
                lw_a = log_w[alive_fin]
                w_alive = np.exp(lw_a - float(np.max(lw_a)))
                s_fin = float(np.sum(w_alive))
                if math.isfinite(s_fin) and s_fin > 0.0:
                    w_fin[alive_fin] = w_alive / s_fin
        out["final_weights"] = w_fin
    return out


def thin_replicates_balanced(
    draws: dict[str, np.ndarray] | np.ndarray,
    replicate_ids: Sequence[Any] | np.ndarray,
    n_target: int,
) -> tuple[dict[str, np.ndarray] | np.ndarray, np.ndarray, dict[str, int]]:
    """Deterministically thin multi-replicate posterior draws while preserving balanced replicate representation.

    Selects evenly spaced draws within each active replicate using water-filling balanced allocation
    and round-robin interleaves replicates so downstream slicing or PSA subsampling never drops a replicate.
    Returns `(thinned_draws, thinned_replicate_ids, replicate_counts)`.
    """
    if isinstance(n_target, bool) or not isinstance(n_target, (int, np.integer)) or int(n_target) < 1:
        raise ValueError(f"n_target must be a positive integer (got {n_target!r})")
    n_tgt = int(n_target)
    rep_arr = np.asarray(replicate_ids)
    if rep_arr.ndim != 1 or rep_arr.size == 0:
        raise ValueError(f"replicate_ids must be a non-empty 1D sequence (got shape {rep_arr.shape})")
    n_total = int(rep_arr.size)
    if rep_arr.dtype.kind == "f" and not np.all(np.isfinite(rep_arr)):
        raise ValueError("replicate_ids must not contain NaN or Inf values")
    if rep_arr.dtype == object:
        for idx_r, rv in enumerate(rep_arr.tolist()):
            if rv is None or (isinstance(rv, float) and not math.isfinite(rv)) or (isinstance(rv, str) and not rv.strip()):
                raise ValueError(f"replicate_ids[{idx_r}] is missing/non-finite ({rv!r})")

    if isinstance(draws, dict):
        if not draws:
            raise ValueError("draws dict must be non-empty")
        draw_map = {str(k): np.asarray(v) for k, v in draws.items()}
        for k, arr in draw_map.items():
            if arr.ndim < 1 or arr.shape[0] != n_total:
                raise ValueError(f"draws[{k!r}] has leading length {arr.shape[0] if arr.ndim >= 1 else 0}, expected {n_total}")
        is_dict = True
        draw_arr: np.ndarray | None = None
    else:
        draw_arr = np.asarray(draws)
        if draw_arr.ndim < 1 or draw_arr.shape[0] != n_total:
            raise ValueError(f"draws has leading length {draw_arr.shape[0] if draw_arr.ndim >= 1 else 0}, expected {n_total}")
        is_dict = False
        draw_map = {}

    def _fmt_rep_key(rv: Any) -> str:
        raw = rv.item() if isinstance(rv, np.generic) else rv
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
            return str(int(raw))
        return str(raw)

    unique_reps = list(np.unique(rep_arr))
    n_reps = len(unique_reps)
    if n_tgt < n_reps:
        raise ValueError(f"n_target={n_tgt} must be >= number of active replicates ({n_reps}) to avoid dropping replicates")

    rep_indices = [np.flatnonzero(rep_arr == r) for r in unique_reps]
    avail = [int(idx.size) for idx in rep_indices]
    eff_target = min(n_tgt, n_total)
    alloc = [0] * n_reps
    while sum(alloc) < eff_target:
        elig = [i for i in range(n_reps) if alloc[i] < avail[i]]
        if not elig:
            break
        rem = eff_target - sum(alloc)
        if rem >= len(elig):
            step = rem // len(elig)
            for i in elig:
                alloc[i] += min(step, avail[i] - alloc[i])
        else:
            for i in elig[:rem]:
                alloc[i] += 1

    per_rep_sel: list[np.ndarray] = []
    for idx_r, k_r in zip(rep_indices, alloc):
        m_r = int(idx_r.size)
        if k_r >= m_r:
            local = np.arange(m_r, dtype=int)
        else:
            local = np.floor((np.arange(k_r, dtype=float) + 0.5) * (float(m_r) / float(k_r))).astype(int)
            local = np.clip(local, 0, m_r - 1)
        per_rep_sel.append(idx_r[local])

    max_k = max((int(a.size) for a in per_rep_sel), default=0)
    interleaved: list[int] = []
    for pos in range(max_k):
        for sel in per_rep_sel:
            if pos < sel.size:
                interleaved.append(int(sel[pos]))
    sel_idx = np.asarray(interleaved, dtype=int)
    out_reps = rep_arr[sel_idx]
    rep_counts = {_fmt_rep_key(r): int(k) for r, k in zip(unique_reps, alloc)}
    if is_dict:
        out_draws: dict[str, np.ndarray] | np.ndarray = {k: arr[sel_idx] for k, arr in draw_map.items()}
    else:
        assert draw_arr is not None
        out_draws = draw_arr[sel_idx]
    return out_draws, out_reps, rep_counts


def read_holdout_seal_audit(app_dir: str | Path = ".") -> dict[str, Any]:
    """Read canonical `output/holdout_seal_audit.json` safely without ever defaulting missing ledgers to `holdout_looks=1`."""
    p = Path(app_dir)
    if p.suffix.lower() == ".json":
        audit_p = p if (p.is_file() and not p.is_symlink()) else None
        ws_root = p.parent.parent if p.parent.name == "output" else p.parent
    elif p.name == "output":
        cand = p / "holdout_seal_audit.json"
        audit_p = cand if (cand.is_file() and not cand.is_symlink()) else None
        ws_root = p.parent
    else:
        cand = p / "output" / "holdout_seal_audit.json"
        audit_p = cand if (cand.is_file() and not cand.is_symlink()) else None
        ws_root = p
    unverified: dict[str, Any] = {
        "holdout_looks": None,
        "seal_status": "unverified",
        "pre_unlock_seal_status": None,
        "frozen_integrity_ok": None,
        "core_frozen_integrity_ok": None,
        "changed_scope": None,
        "audit_present": False,
        "audit_path": None,
    }
    if audit_p is None:
        return unverified
    try:
        doc = json.loads(audit_p.read_text(encoding="utf-8"))
    except Exception:
        return unverified
    if not isinstance(doc, dict):
        return unverified
    raw_hl = doc.get("holdout_looks")
    hl: int | None = None
    if isinstance(raw_hl, int) and not isinstance(raw_hl, bool) and raw_hl >= 0:
        hl = int(raw_hl)
    elif isinstance(raw_hl, float) and math.isfinite(raw_hl) and raw_hl >= 0.0 and raw_hl.is_integer():
        hl = int(raw_hl)
    # Cross-check holdout evaluation logs when present so reported looks never undercut the verifier
    for lp in (ws_root / "model" / "holdout_evaluations_log.json", ws_root / "output" / "holdout_evaluations_log.json"):
        if lp.is_file() and not lp.is_symlink():
            try:
                lobj = json.loads(lp.read_text(encoding="utf-8"))
            except Exception:
                continue
            log_n: int | None = None
            if isinstance(lobj, list):
                log_n = len(lobj)
            elif isinstance(lobj, dict):
                lens = [len(lobj[k]) for k in ("evaluations", "entries", "looks", "history") if isinstance(lobj.get(k), list)]
                if lens:
                    log_n = max(lens)
                raw_ln = lobj.get("n_looks") if "n_looks" in lobj else (lobj.get("count") if "count" in lobj else lobj.get("holdout_looks"))
                if isinstance(raw_ln, int) and not isinstance(raw_ln, bool) and raw_ln >= 0:
                    log_n = max(log_n or 0, int(raw_ln))
                elif isinstance(raw_ln, float) and math.isfinite(raw_ln) and raw_ln >= 0.0 and raw_ln.is_integer():
                    log_n = max(log_n or 0, int(raw_ln))
            if log_n is not None and hl is not None:
                hl = max(hl, log_n)
    raw_st = doc.get("seal_status")
    st_clean = raw_st.strip() if isinstance(raw_st, str) and raw_st.strip() else "unverified"
    raw_pre = doc.get("pre_unlock_seal_status")
    pre_clean = raw_pre.strip() if isinstance(raw_pre, str) and raw_pre.strip() else None
    raw_scope = doc.get("changed_scope")
    scope_clean = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    fio = doc.get("frozen_integrity_ok") if isinstance(doc.get("frozen_integrity_ok"), bool) else None
    core_fio = doc.get("core_frozen_integrity_ok") if isinstance(doc.get("core_frozen_integrity_ok"), bool) else None
    return {
        "holdout_looks": hl,
        "seal_status": st_clean,
        "pre_unlock_seal_status": pre_clean,
        "frozen_integrity_ok": fio,
        "core_frozen_integrity_ok": core_fio,
        "changed_scope": scope_clean,
        "audit_present": True,
        "audit_path": str(audit_p),
    }


def _sha256_inputs_for_suite(
    code_files: Sequence[str | Path] | None = None,
    data_files: Sequence[str | Path] | None = None,
    extra_sig: Any = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over code files, data files, and prior/config specs."""
    h = hashlib.sha256()
    for grp, flist in (("code", code_files or ()), ("data", data_files or ())):
        for fp in sorted(str(Path(x)) for x in flist):
            p = Path(fp)
            if p.is_file() and not p.is_symlink():
                h.update(f"{grp}:{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode("utf-8"))
            else:
                h.update(f"{grp}:{fp}:MISSING\n".encode("utf-8"))
    if extra_sig is not None:
        h.update(json.dumps(extra_sig, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _callable_fingerprint(fn: Any) -> str:
    """Best-effort content fingerprint of a fitting callable so editing `fn` always invalidates suite cache."""
    import functools as _ft
    import inspect as _ins

    h = hashlib.sha256()
    target = fn
    if isinstance(fn, _ft.partial):
        h.update(f"partial_args:{repr(fn.args)}|kw:{repr(sorted(fn.keywords.items()))}\n".encode("utf-8"))
        target = fn.func
    h.update(f"qual:{getattr(target, '__module__', '')}.{getattr(target, '__qualname__', type(target).__name__)}\n".encode("utf-8"))
    code = getattr(target, "__code__", None)
    if code is not None:
        h.update(code.co_code)
        h.update(repr(code.co_consts).encode("utf-8"))
        h.update(repr(code.co_varnames).encode("utf-8"))
        h.update(repr(code.co_names).encode("utf-8"))
    closure = getattr(target, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, (int, float, str, bytes, bool, type(None))):
                h.update(f"cell:{val!r}\n".encode("utf-8"))
            elif isinstance(val, tuple) and all(isinstance(x, (int, float, str, bytes, bool, type(None))) for x in val):
                h.update(f"cell_tuple:{val!r}\n".encode("utf-8"))
    try:
        h.update(_ins.getsource(target).encode("utf-8"))
    except (OSError, TypeError):
        pass
    return h.hexdigest()[:24]


def run_calibration_suite(
    hypotheses: Mapping[str, Any],
    *,
    folds: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    code_files: Sequence[str | Path] | None = None,
    data_files: Sequence[str | Path] | None = None,
    prior_specs: Mapping[str, Any] | None = None,
    pre_fold_gate: Any | None = None,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Run full-train hypotheses first, gate before rolling folds, and cache `(hyp, fold)` fits by content SHA-256.

    Parameters
    ----------
    hypotheses : mapping of `hyp_id -> callable(fold_id: str | None) -> dict`
        Each callable executes a full-train fit when `fold_id is None` or a rolling fold fit when `fold_id` is a string.
        Return dicts must be JSON-serializable (or numpy scalars/arrays converted to lists) for caching.
    folds : sequence of fold identifiers (e.g. `("fold_1", "fold_2")`)
        Deferred until after all full-train fits finish AND `pre_fold_gate(full_results)` returns truthy.
    cache_dir : optional directory for exact content-hashed `(code, data, callable, prior, hyp_id, fold_id)` JSON fit cache.
    pre_fold_gate : optional `callable(full_results: dict[str, Any]) -> bool | tuple[bool, str]`
        When it returns False (or `(False, reason)`), rolling folds are skipped immediately (fast-fail!).
    """
    croot = Path(cache_dir) if cache_dir is not None else None
    if croot is not None:
        croot.mkdir(parents=True, exist_ok=True)
    base_sig = _sha256_inputs_for_suite(code_files=code_files, data_files=data_files)
    fn_sigs = {str(hid): _callable_fingerprint(hfn) for hid, hfn in hypotheses.items()}
    cache_hits: list[str] = []
    cache_misses: list[str] = []

    def _fit_key(hyp_id: str, fold_id: str | None) -> str:
        ps = (prior_specs or {}).get(hyp_id) if isinstance(prior_specs, Mapping) else None
        fn_sig = fn_sigs.get(str(hyp_id), "")
        raw = f"base:{base_sig}|fn:{fn_sig}|hyp:{hyp_id}|fold:{fold_id or 'full_train'}|prior:{json.dumps(ps, sort_keys=True, default=str)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _run_one(hyp_id: str, fn: Any, fold_id: str | None) -> tuple[str, str | None, Any, bool]:
        tag = f"{hyp_id}:{fold_id or 'full_train'}"
        if croot is not None:
            cp = croot / f"fit_{_fit_key(hyp_id, fold_id)}.json"
            if cp.is_file() and not cp.is_symlink():
                try:
                    cached = json.loads(cp.read_text(encoding="utf-8"))
                    if isinstance(cached, dict) and cached.get("_suite_tag") == tag:
                        return hyp_id, fold_id, cached.get("result"), True
                except Exception:
                    pass
        res = fn(fold_id)
        if croot is not None:
            cp = croot / f"fit_{_fit_key(hyp_id, fold_id)}.json"
            try:
                tmp = croot / f".tmp_{cp.name}.{os.getpid()}"
                tmp.write_text(json.dumps({"_suite_tag": tag, "result": res}, default=str), encoding="utf-8")
                os.replace(str(tmp), str(cp))
            except Exception:
                pass
        return hyp_id, fold_id, res, False

    full_results: dict[str, Any] = {}
    eff_workers = max(1, int(max_workers))
    if eff_workers > 1 and len(hypotheses) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, len(hypotheses))) as ex:
            futs = [ex.submit(_run_one, hid, hfn, None) for hid, hfn in hypotheses.items()]
            for fut in futs:
                hid, _fid, res, hit = fut.result()
                full_results[hid] = res
                (cache_hits if hit else cache_misses).append(f"{hid}:full_train")
    else:
        for hid, hfn in hypotheses.items():
            _, _, res, hit = _run_one(hid, hfn, None)
            full_results[hid] = res
            (cache_hits if hit else cache_misses).append(f"{hid}:full_train")

    gate_passed = True
    gate_reason = "ok"
    if pre_fold_gate is not None:
        g_out = pre_fold_gate(full_results)
        if isinstance(g_out, tuple) and len(g_out) >= 1:
            gate_passed = bool(g_out[0])
            gate_reason = str(g_out[1]) if len(g_out) > 1 else ("ok" if gate_passed else "pre_fold_gate_failed")
        else:
            gate_passed = bool(g_out)
            gate_reason = "ok" if gate_passed else "pre_fold_gate_failed"

    fold_results: dict[str, dict[str, Any]] = {}
    if gate_passed and folds:
        jobs = [(hid, hfn, str(fid)) for hid, hfn in hypotheses.items() for fid in folds]
        if eff_workers > 1 and len(jobs) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, len(jobs))) as ex:
                futs = [ex.submit(_run_one, hid, hfn, fid) for hid, hfn, fid in jobs]
                for fut in futs:
                    hid, fid, res, hit = fut.result()
                    assert fid is not None
                    fold_results.setdefault(hid, {})[fid] = res
                    (cache_hits if hit else cache_misses).append(f"{hid}:{fid}")
        else:
            for hid, hfn, fid in jobs:
                _, _, res, hit = _run_one(hid, hfn, fid)
                fold_results.setdefault(hid, {})[fid] = res
                (cache_hits if hit else cache_misses).append(f"{hid}:{fid}")

    return {
        "full_train": full_results,
        "folds": fold_results,
        "folds_executed": bool(gate_passed and folds),
        "pre_fold_gate_passed": gate_passed,
        "pre_fold_gate_reason": gate_reason,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
    }


from v3.lib.calib_samplers import (  # noqa: E402, F401
    de_mcmc_ensemble,
    emulator_proposal_imh,
    surrogate_smc_calib,
    waste_free_smc_mcmc,
)

