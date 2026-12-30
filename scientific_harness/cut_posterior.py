"""Domain-agnostic Block-Triangular Cut-Posterior Engine & Convergence Diagnostics.

Implements Carmona & Nicholls (2020) equal-weight cut propagation, exact piecewise-linear 1D
quadrature with analytic quadratic CDF inversion, strict conditional rank-normalized split
R-hat / Vehtari et al. (2021) bulk & quantile-indicator tail ESS (never pooling across upstream
conditional targets!), and Single-Path Feedback Ablation accounting.

Zero domain literals.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def _invert_piecewise_linear_cdf(q: float, g: np.ndarray, p: np.ndarray, cdf: np.ndarray, z: float) -> float:
    """Exact analytic quantile inversion for a continuous piecewise-linear density on grid g."""
    if q <= 0.0:
        return float(g[0])
    if q >= 1.0:
        return float(g[-1])
    i = int(np.searchsorted(cdf, q, side="right")) - 1
    i = max(0, min(i, len(g) - 2))
    rem_area = (q - float(cdf[i])) * z
    dg = float(g[i + 1] - g[i])
    p0 = float(p[i])
    p1 = float(p[i + 1])
    dp = p1 - p0
    # Solve dg * (p0 * u + 0.5 * dp * u^2) = rem_area for u in [0, 1]
    if abs(dp) <= 1e-14 * max(p0 + p1, 1.0):
        u = rem_area / max(dg * p0, 1e-300)
    else:
        disc = max(p0 * p0 + 2.0 * dp * (rem_area / max(dg, 1e-300)), 0.0)
        u = (-p0 + math.sqrt(disc)) / dp
    u = max(0.0, min(1.0, u))
    return float(g[i] + u * dg)


def quadrature_1d_posterior(
    log_post_fn: Callable[[float], float],
    grid: np.ndarray,
    n_stratified: int = 8,
) -> dict[str, Any]:
    """Exact 1D numerical quadrature posterior + equal-weight stratified quantile draws."""
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or len(g) < 2:
        raise ValueError("grid must be a 1D array with at least 2 points")
    if not np.all(np.isfinite(g)) or not np.all(np.diff(g) > 0.0):
        raise ValueError("grid must be finite and strictly increasing")
    if n_stratified < 1:
        raise ValueError("n_stratified must be >= 1")

    lps = np.array([float(log_post_fn(float(x))) for x in g], dtype=np.float64)
    if not np.all(np.isfinite(lps)):
        raise ValueError("log_post_fn returned non-finite values on grid")
    lp_max = float(np.max(lps))
    p = np.exp(np.clip(lps - lp_max, -700.0, 0.0))

    dg = np.diff(g)
    seg = 0.5 * (p[:-1] + p[1:]) * dg
    z = float(np.sum(seg))
    if z <= 0.0 or not math.isfinite(z):
        raise ValueError("Degenerate zero-mass 1D posterior on grid")
    cdf = np.concatenate(([0.0], np.cumsum(seg) / z))
    cdf[-1] = 1.0

    # Exact first and second moments of the continuous piecewise-linear density on each segment
    # Int_{g0}^{g1} x * p(x) dx = dg * (g0*(2*p0 + p1) + g1*(p0 + 2*p1)) / 6
    g0, g1 = g[:-1], g[1:]
    p0, p1 = p[:-1], p[1:]
    mean = float(np.sum(dg * (g0 * (2.0 * p0 + p1) + g1 * (p0 + 2.0 * p1)) / 6.0)) / z
    # Int_{0}^{1} (g0 + dg*u - mean)^2 * (p0 + (p1-p0)*u) dg du via exact 3-point Gauss-Legendre
    gl_u = np.array([0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)], dtype=np.float64)
    gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=np.float64)
    x_gl = g0[:, None] + dg[:, None] * gl_u[None, :]
    p_gl = p0[:, None] + (p1 - p0)[:, None] * gl_u[None, :]
    var = float(np.sum(dg[:, None] * gl_w[None, :] * p_gl * ((x_gl - mean) ** 2))) / z
    sd = math.sqrt(max(var, 0.0))

    q_probs = (np.arange(n_stratified, dtype=np.float64) + 0.5) / float(n_stratified)
    strat_draws = [_invert_piecewise_linear_cdf(float(qp), g, p, cdf, z) for qp in q_probs]
    qs = [round(_invert_piecewise_linear_cdf(q, g, p, cdf, z), 6) for q in (0.05, 0.50, 0.95)]
    return {
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "q05_50_95": qs,
        "map_x": round(float(g[int(np.argmax(lps))]), 6),
        "map_lp": round(lp_max, 4),
        "log_z": round(lp_max + math.log(max(z, 1e-300)), 4),
        "stratified_draws": strat_draws,
        "equal_weights": [1.0 / float(n_stratified)] * n_stratified,
    }


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Vehtari et al. (2021) rank-normal transformation with exact average-rank tie handling."""
    flat = np.asarray(x, dtype=np.float64).ravel()
    n = len(flat)
    ranks = rankdata(flat, method="average")
    u = (ranks - 0.375) / (n + 0.25)
    return ndtri(np.clip(u, 1e-7, 1.0 - 1e-7)).reshape(x.shape)


def _split_rhat_and_ess_1d(chains_2d: np.ndarray) -> tuple[float, float]:
    """Compute split R-hat and Geyer monotone initial-positive-sequence ESS on shape (C, N)."""
    arr = np.asarray(chains_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("chains_2d must have shape (C, N)")
    if not np.all(np.isfinite(arr)):
        return float("inf"), 0.0
    c_raw, n_raw = arr.shape
    half = n_raw // 2
    if half < 4 or c_raw < 2:
        return float("nan"), 0.0

    split = np.concatenate([arr[:, :half], arr[:, half:2 * half]], axis=0)
    m, n = split.shape
    ch_means = np.mean(split, axis=1)
    ch_vars = np.var(split, axis=1, ddof=1)
    w_var = float(np.mean(ch_vars))
    b_var = float(n * np.var(ch_means, ddof=1))
    if w_var <= 1e-18:
        return (1.0 if b_var <= 1e-18 else float("inf")), 0.0

    var_hat = ((n - 1.0) / n) * w_var + (1.0 / n) * b_var
    rhat = math.sqrt(max(var_hat / w_var, 1.0))

    acov_mean = np.zeros(n, dtype=np.float64)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    for i in range(m):
        y = split[i] - ch_means[i]
        f = np.fft.rfft(y, n=nfft)
        ac = np.fft.irfft(f * np.conj(f), n=nfft)[:n] / n
        acov_mean += ac
    acov_mean /= m

    rho = 1.0 - (w_var - acov_mean) / max(var_hat, 1e-18)
    rho[0] = 1.0
    # Geyer (1992) monotone initial positive sequence (allows super-efficient antithetic ESS > M*N)
    tau = -1.0
    prev_pk = float("inf")
    for k in range(0, n - 1, 2):
        pk = float(rho[k] + rho[k + 1])
        if pk <= 0.0:
            break
        pk = min(pk, prev_pk)
        prev_pk = pk
        tau += 2.0 * pk
    # Stan/Vehtari stability floor: cap super-efficiency at 1 / (M*N) >= 1 / (log10(M*N) * M*N) -> tau >= 1/(4)
    ess = float(m * n) / max(tau, 1.0 / max(math.log10(float(m * n)), 1.0))
    return float(rhat), float(ess)


def conditional_chain_diagnostics(chains_3d: np.ndarray, param_names: list[str] | None = None) -> dict[str, Any]:
    """Audit convergence on ONE conditional target (C chains x N draws x D params).

    Uses Vehtari et al. (2021) rank-normalized split R-hat (bulk & folded), rank-normalized
    bulk ESS, and quantile-indicator (5%/95%) tail ESS. NEVER pool chains across distinct
    upstream cut draws into this function!
    """
    arr = np.asarray(chains_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("chains_3d must have shape (C, N, D)")
    c, n, d = arr.shape
    if c < 2 or n < 8 or d < 1:
        raise ValueError(f"Invalid chains_3d shape {arr.shape}; require C>=2, N>=8, D>=1")
    names = param_names or [f"p{i}" for i in range(d)]
    if len(names) != d:
        raise ValueError(f"param_names length {len(names)} != D={d}")

    rhat_bulk = np.empty(d, dtype=np.float64)
    rhat_tail = np.empty(d, dtype=np.float64)
    ess_bulk = np.empty(d, dtype=np.float64)
    ess_tail = np.empty(d, dtype=np.float64)
    has_nonfinite = False

    for j in range(d):
        x = arr[:, :, j]
        if not np.all(np.isfinite(x)):
            has_nonfinite = True
            rhat_bulk[j], ess_bulk[j] = float("inf"), 0.0
            rhat_tail[j], ess_tail[j] = float("inf"), 0.0
            continue
        rb, eb = _split_rhat_and_ess_1d(_rank_normalize(x))
        med = float(np.median(x))
        rt, _ = _split_rhat_and_ess_1d(_rank_normalize(np.abs(x - med)))
        q05 = float(np.quantile(x, 0.05))
        q95 = float(np.quantile(x, 0.95))
        _, e_lo = _split_rhat_and_ess_1d((x <= q05).astype(np.float64))
        _, e_hi = _split_rhat_and_ess_1d((x <= q95).astype(np.float64))
        rhat_bulk[j], ess_bulk[j] = rb, eb
        rhat_tail[j], ess_tail[j] = rt, min(e_lo, e_hi)

    rhat_max = np.maximum(rhat_bulk, rhat_tail)
    finite_all = (not has_nonfinite) and bool(np.all(np.isfinite(rhat_max)))
    worst_i = int(np.argmax(np.where(np.isnan(rhat_max), float("inf"), rhat_max)))
    max_rh_val = float(rhat_max[worst_i])
    min_eb_val = float(np.min(ess_bulk))
    min_et_val = float(np.min(ess_tail))
    med_eb_val = float(np.median(ess_bulk))
    return {
        "n_chains": int(c),
        "n_draws_per_chain": int(n),
        "n_params": int(d),
        "max_rhat": round(max_rh_val, 4) if math.isfinite(max_rh_val) else max_rh_val,
        "worst_param": names[worst_i],
        "n_params_gt_102": int(np.sum(~np.isfinite(rhat_max) | (rhat_max > 1.02))),
        "n_params_gt_105": int(np.sum(~np.isfinite(rhat_max) | (rhat_max > 1.05))),
        "min_ess_bulk": round(min_eb_val, 1),
        "min_ess_tail": round(min_et_val, 1),
        "med_ess_bulk": round(med_eb_val, 1),
        "pass_strict_102_400": bool(
            finite_all
            and max_rh_val <= 1.02
            and min_eb_val >= 400.0
            and min_et_val >= 400.0
        ),
    }


def combine_equal_weight_cut_summaries(per_upstream_draws: list[np.ndarray]) -> dict[str, Any]:
    """Combine downstream quantities across K upstream cut draws with STRICT equal 1/K weight.

    Even if upstream draw k1 returned 200 conditional draws and k2 returned 100 conditional draws,
    each upstream draw contributes exact weight 1/K so downstream likelihoods NEVER reweight upstream!
    """
    k = len(per_upstream_draws)
    if k <= 0:
        raise ValueError("No upstream draws provided")
    vals_list = []
    w_list = []
    per_k_means = []
    for arr in per_upstream_draws:
        a = np.asarray(arr, dtype=np.float64).ravel()
        if len(a) <= 0:
            raise ValueError("Empty conditional draw array")
        if not np.all(np.isfinite(a)):
            raise ValueError("Non-finite value in conditional draw array")
        per_k_means.append(float(np.mean(a)))
        vals_list.append(a)
        w_list.append(np.full(len(a), (1.0 / k) / len(a), dtype=np.float64))
    all_v = np.concatenate(vals_list)
    all_w = np.concatenate(w_list)
    mean = float(np.mean(per_k_means))
    var_tot = float(np.sum(all_w * (all_v - mean) ** 2))

    # Consolidate equal support values BEFORE midpoint CDF interpolation so uneven replication
    # (e.g. [[0]*10, [10]]) never distorts weighted quantiles!
    uniq_v, inv = np.unique(all_v, return_inverse=True)
    uniq_w = np.bincount(inv, weights=all_w).astype(np.float64)
    uniq_w /= max(float(np.sum(uniq_w)), 1e-12)
    sw_mid = np.cumsum(uniq_w) - 0.5 * uniq_w
    qs = [round(float(np.interp(q, sw_mid, uniq_v)), 6) for q in (0.05, 0.50, 0.95)]
    return {
        "n_upstream_cuts": k,
        "mean": round(mean, 6),
        "sd": round(math.sqrt(max(var_tot, 0.0)), 6),
        "q05_50_95": qs,
        "upstream_weight_check_sum": round(float(np.sum(all_w)), 12),
    }


def summarize_feedback_shift(
    cut_stats: dict[str, dict[str, float]],
    alt_stats: dict[str, dict[str, float]],
    flag_sd_thresh: float = 0.5,
) -> dict[str, Any]:
    """Quantify parameter shifts (in cut-posterior SD units) when opening a feedback path."""
    rows = []
    flagged = []
    for pname, cs in cut_stats.items():
        if pname not in alt_stats:
            continue
        a_s = alt_stats[pname]
        c_m, c_sd = float(cs["mean"]), float(cs["sd"])
        a_m, a_sd = float(a_s["mean"]), float(a_s["sd"])
        if not (math.isfinite(c_m) and math.isfinite(c_sd) and math.isfinite(a_m) and math.isfinite(a_sd)):
            rows.append({
                "param": pname,
                "cut_mean": c_m,
                "alt_mean": a_m,
                "shift_in_cut_sds": float("nan"),
                "sd_ratio_alt_over_cut": float("nan"),
                "flagged_gt_thresh": True,
            })
            flagged.append(pname)
            continue
        cut_sd = max(c_sd, 1e-9)
        shift_sd = (a_m - c_m) / cut_sd
        width_ratio = a_sd / cut_sd
        row = {
            "param": pname,
            "cut_mean": round(c_m, 5),
            "alt_mean": round(a_m, 5),
            "shift_in_cut_sds": round(shift_sd, 3),
            "sd_ratio_alt_over_cut": round(width_ratio, 3),
            "flagged_gt_thresh": abs(shift_sd) > flag_sd_thresh,
        }
        rows.append(row)
        if row["flagged_gt_thresh"]:
            flagged.append(pname)
    return {"flag_threshold_sd": flag_sd_thresh, "n_flagged": len(flagged), "flagged_params": flagged, "rows": rows}
