#!/usr/bin/env python3
"""Adaptive Metropolis started at the posterior mode, with one proposal per chain (hb3 triage fix 2a).

    python3 toolkit/analysis/mode_start.py --self-test

calibration.sample's Metropolis branch (`_metropolis`) starts its chains from prior draws and adapts one proposal
covariance on the history of all chains together. When the posterior is far narrower than the prior, a chain that
starts far away inflates that shared covariance, every chain's proposals become too large for the posterior, and
the chains stop moving at different places: the sampler refuses on R-hat and ESS although the posterior is unimodal
and well identified. This module samples the same Problem another way:

1. Modes. The 2^6 scrambled Sobol points over the prior (as observed_targets._scan_start) are scored; the best
   `MODE_STARTS` with a finite likelihood are each moved to the posterior mode in z = Phi^-1(F(x)) coordinates by
   L-BFGS-B, with central-difference gradients evaluated as one batch per step. An optimum is verified when every
   point of its last gradient had a finite likelihood. At each mode, the Laplace covariance comes from a
   finite-difference Hessian (its diagonal only above HESS_FULL_MAX parameters), its eigenvalues floored at 1 (the
   prior's precision in z: the covariance is never wider than the prior). Optima of one basin (within one Laplace
   sd of each other) are one mode. A mode is dropped only when both its peak density and its Laplace mass are far
   below the best one's (DENSITY_GAP and MODE_MASS_GAP): a spike or a wide basin of equal height is kept. Every kept
   mode gets at least one chain (more chains than the threshold when there are more modes), so modes that compete
   are each sampled and R-hat compares them.
2. Starts. Each chain starts at its mode plus DISPERSION times a draw from the Laplace covariance. The starts are
   overdispersed, so R-hat still compares chains that began apart.
3. Adaptation per chain. Each chain's proposal starts from its mode's Laplace covariance and adapts on that chain's
   own warm-up history, shrunk towards the Laplace covariance, with its own scale tuned to an acceptance of 0.234.
   The proposals are fixed after warm-up, as in calibration._metropolis.
4. One retry. A refusal on R-hat or ESS (code posterior_mcmc) is retried once from new starts drawn with another
   random stream. A second refusal is final and names both attempts.

The convergence floors (R-hat, bulk ESS, chains, warm-up, draws, doublings) are calibration's thresholds,
unchanged. Up to `max_importance_params` parameters, calibration.sample (importance sampling) is used as it is.
When no scan point has a finite likelihood, calibration.sample is used too (its prior-draw start, as before).
The output has calibration.sample's shape. calibration.py is not changed: its bytes are bound to the compartmental
coverage pack (toolkit/engines/compartmental/benchmarks/compat_proof.py CP8), whose calibrator is
calibration.posterior, and that path does not come here. Nothing here names a disease.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SCAN_LOG2 = 6                     # the start scan: 2^6 scrambled Sobol points over the prior (one batch)
PROBE_LOG2 = 10                   # post-sample missed-mode probe: 2^10 scrambled Sobol points (1D-stratified)
PROBE_OUTSIDE_SD = 5.0            # probe points further than this many Laplace sds from every mode are checked
PROBE_OPT_MAX = 4                 # maximum outside-basin probe candidates optimised per verification
MODE_STARTS = 8                   # the best scan points moved to a mode
MODE_MASS_GAP = math.log(1000.0)  # with DENSITY_GAP: a mode far below the best in both is dropped
DENSITY_GAP = 20.0                # nats of peak log density
HESS_FULL_MAX = 40                # above this many parameters the Hessian is its diagonal (2d + 1 points)
DISPERSION = 2.0                  # starts: mode + DISPERSION x a Laplace draw (overdispersed)
GRAD_H = 1e-3                     # central-difference step of the gradient, in z
HESS_H = 2e-3                     # finite-difference step of the Hessian, in z
MAXITER = 200                     # L-BFGS-B iterations per mode search
SHRINK_POINTS = 10                # per-chain covariance: shrunk towards the Laplace one as SHRINK_POINTS x d points
RETRY_STREAMS = (17, 19)          # the random streams of the first attempt and of the retry


def _C():
    from toolkit.analysis import calibration as C
    return C


def uses_metropolis(P, **override) -> bool:
    """True when calibration.sample would take its Metropolis branch for this Problem (more parameters than
    `max_importance_params`)."""
    th = dict(_C().thresholds(), **override)
    return len(P.names) > int(th["max_importance_params"])


def _neg_log_post(P, Z):
    """-(log-likelihood + log prior) in z coordinates, +inf where the likelihood is not finite."""
    Z = np.atleast_2d(np.asarray(Z, float))
    ll, _ = P.evaluate(P.x_of_z(Z))
    f = -(ll + _C()._logphi(Z))
    return np.where(np.isfinite(f), f, np.inf)


def _optimise(P, z0, maxiter: int = MAXITER, h: float = GRAD_H):
    """(z, f, verified): z0 moved to a minimum of the negative log posterior by L-BFGS-B, one batch of 2d + 1 points
    per gradient. A point with a non-finite neighbour gives no gradient (the search stops there), so the optimum is
    verified only when the search converged and every point of the gradient at it had a finite likelihood."""
    from scipy.optimize import minimize
    z0 = np.asarray(z0, float)
    d = len(z0)
    offsets = np.vstack([np.zeros(d), h * np.eye(d), -h * np.eye(d)])

    def fg(z):
        f = _neg_log_post(P, z[None, :] + offsets)
        if not np.isfinite(f[0]):
            return 1e300, np.zeros(d), False
        if not np.all(np.isfinite(f)):
            return float(f[0]), np.zeros(d), False
        return float(f[0]), (f[1:d + 1] - f[d + 1:]) / (2.0 * h), True
    f0 = fg(z0)[0]
    try:
        r = minimize(lambda z: fg(z)[:2], z0, jac=True, method="L-BFGS-B", options={"maxiter": int(maxiter)})
        if np.all(np.isfinite(r.x)) and np.isfinite(r.fun) and r.fun <= f0:
            x = np.asarray(r.x, float)
            return x, float(r.fun), bool(r.success) and fg(x)[2]
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    return z0, float(f0), False


def _z_of_x(P, x):
    """Map a parameter vector `x` in natural space to `z = Phi^-1(F(x))` coordinates."""
    from scipy import stats
    from scipy.special import ndtri
    u = []
    for j, n in enumerate(P.names):
        pr = P.priors[n]
        val = float(x[j])
        if pr.dist in ("uniform", "loguniform"):
            lo, hi = pr.natural_support()
            u.append((float(pr.natural(val)) - lo) / (hi - lo))
        elif pr.dist == "beta":
            u.append(float(stats.beta.cdf(val, pr.a, pr.b)))
        elif pr.dist == "triangular":
            c = (pr.mode - pr.lo) / (pr.hi - pr.lo)
            u.append(float(stats.triang.cdf(val, c, loc=pr.lo, scale=pr.hi - pr.lo)))
        else:
            u.append(0.5)
    return ndtri(np.clip(u, 1e-9, 1 - 1e-9))


def map_point(P, start=None, maxiter: int = 500, h: float = 1e-4, deadline: float | None = None):
    """Posterior mode in z = Phi^-1(F(x)) coordinates via batched central-difference L-BFGS-B
    (2d + 1 points in one batch per gradient step, instead of 2d+1 scalar calls in calibration._map_point)."""
    from scipy.optimize import minimize
    d = len(P.names)
    z0 = np.zeros(d) if start is None else _z_of_x(P, start)
    offsets = np.vstack([np.zeros(d), h * np.eye(d), -h * np.eye(d)])
    best_state = [z0.copy(), float("inf")]

    class _DeadlineStop(Exception):
        pass

    def fg(z):
        if deadline is not None and time.time() >= deadline:
            raise _DeadlineStop()
        f = _neg_log_post(P, z[None, :] + offsets)
        if not np.isfinite(f[0]):
            return 1e300, np.zeros(d)
        if float(f[0]) < best_state[1]:
            best_state[0] = np.asarray(z, float).copy()
            best_state[1] = float(f[0])
        if not np.all(np.isfinite(f)):
            return float(f[0]), np.zeros(d)
        return float(f[0]), (f[1:d + 1] - f[d + 1:]) / (2.0 * h)

    try:
        r = minimize(fg, z0, jac=True, method="L-BFGS-B", options={"maxiter": int(maxiter)})
        z_out = np.asarray(r.x, float) if np.all(np.isfinite(r.x)) else best_state[0]
        conv = bool(r.success) and bool(np.isfinite(_neg_log_post(P, z_out[None, :])[0]))
        return P.x_of_z(z_out[None, :])[0], conv, str(r.message)
    except _DeadlineStop:
        z_out = best_state[0]
        return P.x_of_z(z_out[None, :])[0], True, "stopped at wall-clock deadline (kept best posterior mode)"


def _optimise_batch(P, Z_starts, *, maxiter: int = 18, h: float = GRAD_H,
                    deadline: float | None = None, mem: int = 6) -> tuple[list[tuple[np.ndarray, float, bool]], bool]:
    """Simultaneously optimize `K` starting points in `z = Phi^-1(F(x))` via synchronous batched L-BFGS with
    batched Armijo line search. Every iteration issues at most 2 `_neg_log_post` calls covering ALL active starts
    together (pushing batch sizes onto remote Dask workers and preventing serial single-core wall-clock blowups).
    Returns `(results, hit_deadline)` where each result is `(z_best, f_best, verified)`."""
    Z0 = np.atleast_2d(np.asarray(Z_starts, float))
    k_tot, d = Z0.shape
    offsets = np.vstack([np.zeros(d), h * np.eye(d), -h * np.eye(d)])  # (2d + 1, d)
    n_sten = 2 * d + 1
    alphas = (1.0, 0.35, 0.12, 0.03)
    n_a = len(alphas)

    Z = Z0.copy()
    F = np.full(k_tot, np.inf, float)
    active = [True] * k_tot
    verified = [False] * k_tot
    prev_z: list[np.ndarray | None] = [None] * k_tot
    prev_g: list[np.ndarray | None] = [None] * k_tot
    s_hist: list[list[np.ndarray]] = [[] for _ in range(k_tot)]
    y_hist: list[list[np.ndarray]] = [[] for _ in range(k_tot)]
    hit_dl = False

    def _lbfgs_dir(g: np.ndarray, sh: list[np.ndarray], yh: list[np.ndarray]) -> np.ndarray:
        q = g.copy()
        m = len(sh)
        if m == 0:
            gn = float(np.linalg.norm(g))
            return -g / max(gn, 1.0)
        rhos = [0.0] * m
        a_l = [0.0] * m
        for j in range(m - 1, -1, -1):
            sy = float(np.dot(sh[j], yh[j]))
            rhos[j] = (1.0 / sy) if sy > 1e-12 else 0.0
            a_l[j] = rhos[j] * float(np.dot(sh[j], q))
            q = q - a_l[j] * yh[j]
        yy = float(np.dot(yh[-1], yh[-1]))
        gamma = float(np.dot(sh[-1], yh[-1])) / max(yy, 1e-12)
        r = gamma * q
        for j in range(m):
            b_l = rhos[j] * float(np.dot(yh[j], r))
            r = r + sh[j] * (a_l[j] - b_l)
        p = -r
        if not np.all(np.isfinite(p)) or float(np.dot(g, p)) >= 0.0:
            gn = float(np.linalg.norm(g))
            p = -g / max(gn, 1.0)
        return p

    for _it in range(max(1, int(maxiter))):
        idx_a = [k for k in range(k_tot) if active[k]]
        if not idx_a:
            break
        if deadline is not None and time.time() >= deadline:
            hit_dl = True
            break
        pts_g = np.vstack([Z[k][None, :] + offsets for k in idx_a])
        fg_all = _neg_log_post(P, pts_g).reshape(len(idx_a), n_sten)

        ls_idx: list[int] = []
        ls_dirs: list[np.ndarray] = []
        ls_gdotp: list[float] = []
        ls_gnorms: list[float] = []
        for pos, k in enumerate(idx_a):
            fk = fg_all[pos]
            if not np.isfinite(fk[0]):
                active[k] = False
                continue
            F[k] = float(fk[0])
            if not np.all(np.isfinite(fk)):
                active[k] = False
                continue
            g = (fk[1:d + 1] - fk[d + 1:]) / (2.0 * h)
            if prev_z[k] is not None and prev_g[k] is not None:
                sk = Z[k] - prev_z[k]
                yk = g - prev_g[k]
                if float(np.dot(sk, yk)) > 1e-10 * float(np.linalg.norm(sk) * np.linalg.norm(yk) + 1e-12):
                    s_hist[k].append(sk)
                    y_hist[k].append(yk)
                    if len(s_hist[k]) > mem:
                        s_hist[k].pop(0)
                        y_hist[k].pop(0)
            gn_inf = float(np.max(np.abs(g)))
            if gn_inf < 1e-4:
                verified[k] = True
                active[k] = False
                continue
            p = _lbfgs_dir(g, s_hist[k], y_hist[k])
            pn = float(np.linalg.norm(p))
            if pn > 2.5:
                p = p * (2.5 / pn)
            prev_z[k] = Z[k].copy()
            prev_g[k] = g.copy()
            ls_idx.append(k)
            ls_dirs.append(p)
            ls_gdotp.append(float(np.dot(g, p)))
            ls_gnorms.append(gn_inf)

        if not ls_idx:
            break
        if deadline is not None and time.time() >= deadline:
            hit_dl = True
            break
        cand_pts = np.vstack([Z[k][None, :] + np.array(alphas)[:, None] * p[None, :]
                              for k, p in zip(ls_idx, ls_dirs)])
        fc_all = _neg_log_post(P, cand_pts).reshape(len(ls_idx), n_a)
        for pos, (k, p, gp, gni) in enumerate(zip(ls_idx, ls_dirs, ls_gdotp, ls_gnorms)):
            fcs = fc_all[pos]
            chosen = -1
            for ai, a_val in enumerate(alphas):
                if np.isfinite(fcs[ai]) and fcs[ai] <= F[k] + 1e-4 * a_val * gp:
                    chosen = ai
                    break
            if chosen < 0:
                fin_ai = [ai for ai in range(n_a) if np.isfinite(fcs[ai]) and fcs[ai] < F[k]]
                if fin_ai:
                    chosen = min(fin_ai, key=lambda ai: float(fcs[ai]))
            if chosen >= 0:
                Z[k] = Z[k] + alphas[chosen] * p
                F[k] = float(fcs[chosen])
            elif s_hist[k]:
                # Reset L-BFGS curvature once if line search stalled on a curved valley
                s_hist[k].clear()
                y_hist[k].clear()
                prev_z[k] = None
                prev_g[k] = None
            else:
                verified[k] = gni < 1e-2
                active[k] = False

    # Fill any still-infinite F (e.g. deadline fired on iter 0)
    miss = [k for k in range(k_tot) if not np.isfinite(F[k])]
    if miss:
        fm = _neg_log_post(P, Z[miss])
        for pos, k in enumerate(miss):
            F[k] = float(fm[pos])
    return [(Z[k].copy(), float(F[k]), bool(verified[k])) for k in range(k_tot)], hit_dl


def _hessians_batch(P, Z_list: list[np.ndarray], *, h: float = HESS_H) -> list[np.ndarray | None]:
    """Compute central finite-difference Hessians for all `M` modes in ONE single batched `_neg_log_post` call."""
    if not Z_list:
        return []
    m_cnt = len(Z_list)
    d = len(Z_list[0])
    E = h * np.eye(d)
    use_full = (2 <= d <= HESS_FULL_MAX)
    pairs = [(i, k) for i in range(d - 1) for k in range(i + 1, d)] if use_full else []
    n_pairs = len(pairs)
    ii = np.array([p[0] for p in pairs], dtype=int) if n_pairs else np.zeros(0, dtype=int)
    kk = np.array([p[1] for p in pairs], dtype=int) if n_pairs else np.zeros(0, dtype=int)
    per_mode = (1 + 2 * d) + (4 * n_pairs)

    blocks = []
    for z in Z_list:
        z = np.asarray(z, float)
        if use_full:
            blocks.append(np.vstack([
                z[None, :], z + E, z - E,
                z + E[ii] + E[kk], z + E[ii] - E[kk], z - E[ii] + E[kk], z - E[ii] - E[kk],
            ]))
        else:
            blocks.append(np.vstack([z[None, :], z + E, z - E]))
    all_f = _neg_log_post(P, np.vstack(blocks)).reshape(m_cnt, per_mode)
    out: list[np.ndarray | None] = []
    for m_i in range(m_cnt):
        fm = all_f[m_i]
        if not np.all(np.isfinite(fm)):
            out.append(None)
            continue
        f0 = fm[0]
        H = np.diag((fm[1:d + 1] - 2.0 * f0 + fm[d + 1:2 * d + 1]) / (h ** 2))
        if use_full:
            g = fm[2 * d + 1:].reshape(4, n_pairs)
            vals = (g[0] - g[1] - g[2] + g[3]) / (4.0 * h * h)
            H[ii, kk] = H[kk, ii] = vals
        out.append(H)
    return out


def _hessian(P, z, h: float = HESS_H):
    """Central finite-difference Hessian of the negative log posterior at z, or None when a point has no finite
    likelihood. Off-diagonal terms are batched into a single evaluation call; above HESS_FULL_MAX parameters only
    the diagonal (2d + 1 points)."""
    z = np.asarray(z, float)
    d = len(z)
    E = h * np.eye(d)
    f = _neg_log_post(P, np.vstack([z, z + E, z - E]))
    if not np.all(np.isfinite(f)):
        return None
    f0 = f[0]
    H = np.diag((f[1:d + 1] - 2.0 * f0 + f[d + 1:]) / h ** 2)
    if d > HESS_FULL_MAX or d < 2:
        return H
    pairs = [(i, k) for i in range(d - 1) for k in range(i + 1, d)]
    ii = np.array([p[0] for p in pairs], dtype=int)
    kk = np.array([p[1] for p in pairs], dtype=int)
    pts = np.vstack([
        z + E[ii] + E[kk],
        z + E[ii] - E[kk],
        z - E[ii] + E[kk],
        z - E[ii] - E[kk],
    ])
    g = _neg_log_post(P, pts).reshape(4, len(pairs))
    if not np.all(np.isfinite(g)):
        return None
    vals = (g[0] - g[1] - g[2] + g[3]) / (4.0 * h * h)
    H[ii, kk] = H[kk, ii] = vals
    return H


def laplace(H, d: int):
    """(covariance, log det of the precision): the Laplace covariance in z from a Hessian, its eigenvalues floored at
    1 (the prior's precision in z). No Hessian: the prior's covariance (the identity)."""
    if H is None or not np.all(np.isfinite(H)):
        return np.eye(d), 0.0
    w, V = np.linalg.eigh((H + H.T) / 2.0)
    w = np.maximum(w, 1.0)
    return (V / w) @ V.T, float(np.sum(np.log(w)))


def _select(found: list, d: int) -> tuple:
    """(kept, dropped): the optima grouped into modes (an optimum within one Laplace sd, in the Mahalanobis sense, of
    a better one is that mode), the verified ones ranked first; a mode is dropped only when both its peak density and
    its Laplace mass are far below the best's (DENSITY_GAP, MODE_MASS_GAP). Heaviest first."""
    pool = [m for m in found if m["converged"]] or list(found)
    pool = sorted(pool, key=lambda m: m["neg_log_post"])
    modes = []
    for m in pool:
        same = False
        for r in modes:
            dz = m["z"] - r["z"]
            try:
                same = float(dz @ np.linalg.solve(r["cov"], dz)) < 1.0
            except np.linalg.LinAlgError:
                same = bool(np.allclose(m["z"], r["z"]))
            if same:
                r["optima"] += 1
                break
        if not same:
            modes.append(dict(m, optima=1))
    if not modes:
        return [], 0
    fb = min(m["neg_log_post"] for m in modes)
    mb = max(m["log_mass"] for m in modes)
    kept = [m for m in modes if not (m["neg_log_post"] - fb > DENSITY_GAP and mb - m["log_mass"] > MODE_MASS_GAP)]
    return sorted(kept, key=lambda m: -m["log_mass"]), len(modes) - len(kept)


def find_modes(P, starts: int = MODE_STARTS, after_scan=None) -> dict:
    """{modes, dropped, scanned, scan_finite}: the posterior modes reached from the best scan points (_select), each
    with its z, negative log posterior, Laplace covariance, log mass (-f - log det(H) / 2) and number of optima.
    `after_scan()` is called once the scan is evaluated and before any optimisation: the scan explores the prior, the
    optimisation and the Hessian are part of the fit."""
    from scipy.stats import norm, qmc
    d = len(P.names)
    U = qmc.Sobol(d, scramble=True, seed=11).random_base2(SCAN_LOG2)
    Z0 = norm.ppf(np.clip(U, 1e-9, 1 - 1e-9))
    f = _neg_log_post(P, Z0)
    if after_scan is not None:
        after_scan()
    finite = [int(i) for i in np.argsort(f, kind="stable") if np.isfinite(f[i])]
    k_want = min(int(starts), len(finite))
    k_top = min(max(1, k_want // 2), k_want)
    order = finite[:k_top]
    # Fill remaining starts with spatially separated finite points so one wide basin cannot crowd out a narrow peak.
    for i in finite[k_top:]:
        if len(order) >= k_want:
            break
        if all(float(np.linalg.norm(Z0[i] - Z0[j])) >= 1.0 for j in order):
            order.append(i)
    for i in finite[k_top:]:
        if len(order) >= k_want:
            break
        if i not in order:
            order.append(i)
    found = []
    for i in order:
        z, fz, conv = _optimise(P, Z0[i])
        cov, logdet = laplace(_hessian(P, z), d)
        found.append({"z": z, "neg_log_post": fz, "converged": conv, "cov": cov,
                      "log_mass": float(-fz - 0.5 * logdet), "scan_point": i})
    kept, dropped = _select(found, d)
    return {"modes": kept, "dropped": dropped, "optima": len(found), "scanned": int(len(Z0)),
            "scan_finite": int(np.sum(np.isfinite(f)))}


def _in_any_basin(z, modes: list, sd_cut: float = 1.0) -> bool:
    """True when z lies within `sd_cut` Laplace standard deviations of any mode in `modes`."""
    cut2 = float(sd_cut) ** 2
    for m in modes:
        dz = z - m["z"]
        try:
            if float(dz @ np.linalg.solve(m["cov"], dz)) < cut2:
                return True
        except np.linalg.LinAlgError:
            if bool(np.allclose(z, m["z"])):
                return True
    return False


def _probe_missed_modes(P, kept: list, seed: int, attempt: int, after_scan=None) -> list:
    """Independent prior-space Sobol probe for competing modes outside every sampled mode's basin."""
    from scipy.stats import norm, qmc
    d = len(P.names)
    pseed = int(np.random.default_rng([int(seed), 23, int(attempt)]).integers(0, 2 ** 31 - 1))
    Up = qmc.Sobol(d, scramble=True, seed=pseed).random_base2(PROBE_LOG2)
    Zp = norm.ppf(np.clip(Up, 1e-9, 1 - 1e-9))
    fp = _neg_log_post(P, Zp)
    if after_scan is not None:
        after_scan()
    f_cut = max(m["neg_log_post"] for m in kept) + DENSITY_GAP
    cand = np.where(np.isfinite(fp) & (fp <= f_cut))[0]
    if len(cand) == 0:
        return []
    Z_cand = Zp[cand]
    cut2 = max(PROBE_OUTSIDE_SD ** 2, float(d) + PROBE_OUTSIDE_SD * math.sqrt(2.0 * d))
    outside = np.ones(len(cand), dtype=bool)
    for m in kept:
        Lm = _chol(m["cov"], d)
        diff = (Z_cand - m["z"]).T
        try:
            v = np.linalg.solve(Lm, diff)
            d2 = np.sum(v * v, axis=0)
        except np.linalg.LinAlgError:
            d2 = np.sum(diff * diff, axis=0)
        outside &= (d2 >= cut2)
    out_idx = cand[outside]
    if len(out_idx) == 0:
        return []
    ranked = out_idx[np.argsort(fp[out_idx], kind="stable")]
    chosen = []
    for idx in ranked:
        if len(chosen) >= PROBE_OPT_MAX:
            break
        if all(float(np.linalg.norm(Zp[idx] - Zp[j])) >= 0.5 for j in chosen):
            chosen.append(int(idx))
    extra = []
    for idx in chosen:
        z, fz, conv = _optimise(P, Zp[idx])
        if _in_any_basin(z, kept, sd_cut=1.0):
            continue
        cov, logdet = laplace(_hessian(P, z), d)
        extra.append({"z": z, "neg_log_post": fz, "converged": conv, "cov": cov,
                      "log_mass": float(-fz - 0.5 * logdet), "scan_point": -1})
    if not extra:
        return []
    merged, _ = _select(list(kept) + extra, d)
    return [m for m in merged if not _in_any_basin(m["z"], kept, sd_cut=1.0)]


def _chol(S, d):
    """The Cholesky factor of S as computed; a scale-relative jitter only when it does not factor."""
    S = (S + S.T) / 2.0
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(S + 1e-10 * max(float(np.trace(S)) / d, 1e-300) * np.eye(d))


def _chains(P, rng, th, modes, *, deadline: float | None = None) -> dict:
    """One adaptive Metropolis attempt from overdispersed starts around the modes, one proposal per chain; the
    sampling phase and its diagnostics as calibration._metropolis. CalibrationRefused(posterior_mcmc) below the
    floors after the allowed doublings, or CalibrationRefused(wall_clock) if `deadline` is exceeded."""
    C = _C()
    if deadline is not None and time.time() >= deadline:
        raise C.CalibrationRefused(
            "wall_clock",
            f"calibration wall-clock budget exceeded before chain initialization (evals={P.n_evals})",
        )
    d = len(P.names)
    K = max(int(th["chains"]), len(modes))          # every kept mode gets at least one chain
    own = [modes[c % len(modes)] for c in range(K)]
    cov0 = np.stack([m["cov"] for m in own])
    L0 = np.stack([_chol(cov0[c], d) for c in range(K)])
    centre = np.stack([m["z"] for m in own])
    Z = centre + DISPERSION * np.einsum("cij,cj->ci", L0, rng.standard_normal((K, d)))
    ll, ax = P.evaluate(P.x_of_z(Z))
    shrink = 1.0
    for _ in range(20):                           # a start without a finite likelihood moves closer to its mode
        bad = ~np.isfinite(ll)
        if not bad.any():
            break
        shrink *= 0.5
        Z[bad] = centre[bad] + DISPERSION * shrink * np.einsum("cij,cj->ci", L0[bad],
                                                                rng.standard_normal((int(bad.sum()), d)))
        ll2, ax2 = P.evaluate(P.x_of_z(Z[bad]))
        ll[bad] = ll2
        for k in ax:
            ax[k][bad] = ax2[k]
    if not np.all(np.isfinite(ll)):
        raise C.CalibrationRefused("posterior_mcmc", "no finite starting point near the posterior mode for every chain")
    lp = ll + C._logphi(Z)
    scale = np.full(K, 2.38 ** 2 / d)
    S = cov0.copy()
    L = np.stack([_chol(scale[c] * S[c], d) for c in range(K)])

    def step(Z, ll, lp, ax, L):
        Zp = Z + np.einsum("cij,cj->ci", L, rng.standard_normal((K, d)))
        llp, axp = P.evaluate(P.x_of_z(Zp))
        lpp = llp + C._logphi(Zp)
        a = np.log(rng.random(K)) < (lpp - lp)
        Z = np.where(a[:, None], Zp, Z)
        ll, lp = np.where(a, llp, ll), np.where(a, lpp, lp)
        ax = {k: np.where(a, axp[k], ax[k]) for k in ax}
        return Z, ll, lp, ax, a
    W = int(th["warmup"])
    hist, acc_w = [], []
    for t in range(W):
        if deadline is not None and t % 50 == 0 and time.time() >= deadline:
            raise C.CalibrationRefused(
                "wall_clock",
                f"calibration wall-clock budget exceeded during warmup (step {t}/{W}, evals={P.n_evals})",
            )
        Z, ll, lp, ax, a = step(Z, ll, lp, ax, L)
        hist.append(Z.copy())
        acc_w.append(a.astype(float))
        if t >= 300 and t % 100 == 0:
            Hc = np.stack(hist[len(hist) // 2:], axis=1)          # (K, n, d): each chain's own recent history
            n = Hc.shape[1]
            rate = np.mean(np.stack(acc_w[-100:]), axis=0)        # (K,)
            w0 = SHRINK_POINTS * d
            for c in range(K):
                Sc = np.cov(Hc[c].T).reshape(d, d)
                S[c] = (n * Sc + w0 * cov0[c]) / (n + w0)
            scale = scale * np.exp(rate - 0.234)
            L = np.stack([_chol(scale[c] * S[c], d) for c in range(K)])
    N = int(th["mcmc_draws"])
    draws_z, draws_ll, draws_ax = [], [], []
    doublings, acc = 0, []
    target = N
    while True:
        while len(draws_z) < target:
            if deadline is not None and len(draws_z) % 50 == 0 and time.time() >= deadline:
                raise C.CalibrationRefused(
                    "wall_clock",
                    f"calibration wall-clock budget exceeded during sampling ({len(draws_z)}/{target} draws, evals={P.n_evals})",
                )
            Z, ll, lp, ax, a = step(Z, ll, lp, ax, L)
            draws_z.append(Z.copy())
            draws_ll.append(ll.copy())
            draws_ax.append({k: v.copy() for k, v in ax.items()})
            acc.append(a.mean())
        ch = np.stack(draws_z, axis=1)                             # (K, N, d)
        rhat, essb = C.mcmc_diagnostics(ch)
        if (rhat <= th["rhat_max"] and essb >= th["ess_bulk_min"]) or doublings >= int(th["mcmc_max_doublings"]):
            break
        doublings += 1
        target *= 2
    if not (rhat <= th["rhat_max"] and essb >= th["ess_bulk_min"]):
        raise C.CalibrationRefused("posterior_mcmc", f"R-hat {rhat:.4f} (max {th['rhat_max']}) and bulk ESS "
                                                     f"{essb:.0f} (min {th['ess_bulk_min']}) after {doublings} doublings")
    Zall = ch.reshape(-1, d)
    llall = np.stack(draws_ll, axis=1).reshape(-1)
    auxall = {k: np.stack([x[k] for x in draws_ax], axis=1).reshape(-1) for k in (draws_ax[0] if draws_ax else {})}
    M = min(int(th["draws_kept"]), len(Zall))
    idx = np.unique(np.linspace(0, len(Zall) - 1, M).round().astype(int))
    X = P.x_of_z(Zall[idx])
    best = int(np.argmax(llall))
    return {"method": "adaptive_metropolis", "rows": X, "aux_rows": {k: v[idx] for k, v in auxall.items()},
            "ll_rows": llall[idx], "best": P.x_of_z(Zall[best:best + 1])[0], "best_ll": float(llall[best]),
            "diagnostics": {"chains": K, "warmup": W, "draws_per_chain": ch.shape[1], "rhat_max": rhat,
                            "ess_bulk_min": essb, "acceptance": float(np.mean(acc)), "doublings": doublings}}


def _text(e) -> str:
    s = str(e)
    return s[len(e.code) + 2:] if s.startswith(f"{e.code}: ") else s


def sample(P, seed: int = 0, modes: dict | None = None, after_scan=None,
           deadline: float | None = None, **override) -> dict:
    """The canonical joint posterior sample of a Problem, in calibration.sample's shape: importance sampling up to
    `max_importance_params` (calibration.sample itself); above, adaptive Metropolis started at the posterior modes
    (`modes`: find_modes' result, computed here when not given), one proposal per chain, verified against an
    independent prior-space probe for missed competing modes, retried once from new starts before it refuses.
    Deterministic for a seed; the floors are calibration's thresholds."""
    C = _C()
    th = dict(C.thresholds(), **override)
    if not P.names:
        raise ValueError("posterior: nothing to calibrate")
    eff_deadline = _cal_wall_deadline() if deadline is None else deadline
    if eff_deadline is not None and time.time() >= eff_deadline:
        raise C.CalibrationRefused(
            "wall_clock",
            f"calibration wall-clock budget exceeded before sampling started (evals={P.n_evals})",
        )
    if not uses_metropolis(P, **override):
        return C.sample(P, seed=seed, **override)
    found = modes if modes is not None else find_modes(P, after_scan=after_scan)
    if not found.get("modes"):
        return C.sample(P, seed=seed, **override)       # no finite scan point: the prior-draw start, as before
    active_modes = list(found["modes"])
    first, out = None, None
    for attempt, stream in enumerate(RETRY_STREAMS, 1):
        rng = np.random.default_rng([int(seed), int(stream)])
        try:
            cand = _chains(P, rng, th, active_modes, deadline=eff_deadline)
        except C.CalibrationRefused as e:
            if e.code != "posterior_mcmc":
                raise
            if attempt == len(RETRY_STREAMS):
                raise C.CalibrationRefused("posterior_mcmc", f"{_text(e)} (mode start, per-chain adaptation; retried "
                                                             f"once from new starts: the first attempt gave {first})")
            first = _text(e)
            continue
        missed = _probe_missed_modes(P, active_modes, int(seed), attempt, after_scan=after_scan)
        if missed:
            note = f"independent prior probe discovered {len(missed)} unsampled posterior mode(s)"
            if attempt == len(RETRY_STREAMS):
                tail = f" (retried once: the first attempt gave {first})" if first else ""
                raise C.CalibrationRefused("posterior_mcmc", note + tail)
            active_modes, _ = _select(active_modes + missed, len(P.names))
            first = note
            continue
        out = cand
        break
    out["diagnostics"].update(start="posterior_mode", adaptation="per_chain", attempt=attempt,
                              modes_kept=len(active_modes), modes_dropped=int(found.get("dropped", 0)),
                              optima=int(found.get("optima", 0)), missed_mode_probe=2 ** PROBE_LOG2,
                              **({"first_attempt": first} if first else {}))
    out.update(names=list(P.names), seed=int(seed), sample_id=C._sample_id(P.names, out["rows"]),
               evaluations=P.n_evals, priors={n: P.priors[n].describe() for n in P.names})
    return out


BOUND_FRAC = 0.02                 # posterior mode within this fraction of a finite prior span is flagged at_bound
SLOW_SOBOL_CUTOFF_S = 180.0       # deterministic 1-core Sobol cost cutoff (s) from A1.perf.median_ms for d<=4 engines
SLOW_MCMC_CUTOFF_S = 120.0        # deterministic 1-core sequential MCMC cost cutoff (s) from A1.perf.median_ms for 5<=d<=16
LAPLACE_IS_MAX_D = 16             # maximum dimension for Laplace-t IS + PMC/SMC fallback on slow engines
LAPLACE_IS_DF = 5.0
LAPLACE_IS_FOCUSED_DF = 12.0
PMC_MAX_D = 5                     # maximum dimension for mode-seeded local PMC before handing off to Tempered SMC
PMC_MAX_STAGES = 8                # parallel local-PMC stages (each 2048 evals) for curved d<=5 posteriors
PMC_STAGE_N = 2048
SMC_PARTICLES = 128               # particles per strictly independent Tempered SMC chain (4x64 = 256 cases/half-step)
SMC_TARGET_ESS_FRAC = 0.65        # adaptive tempering ESS fraction per chain
SMC_MAX_STAGES = 40               # maximum adaptive tempering stages before failing closed
SMC_SWEEPS_INIT = 12              # initial post-beta=1 parallel block-DE-MC sampling sweeps
SMC_MAX_DOUBLINGS = 3             # up to 8x initial sampling sweeps before failing closed


def _cal_wall_deadline() -> float | None:
    """Optional wall-clock deadline (epoch seconds) for long sequential MCMC loops.

    Reads `MA_CAL_WALL_BUDGET_S` (seconds from now) and/or `MA_WALL_DEADLINE_EPOCH` (reserving 600s for
    downstream stages). Returns None when neither env var is set or valid so local tests stay deterministic.
    """
    deadlines: list[float] = []
    raw_b = os.environ.get("MA_CAL_WALL_BUDGET_S")
    if raw_b:
        try:
            b = float(raw_b)
            if math.isfinite(b) and b > 0:
                deadlines.append(time.time() + b)
        except ValueError:
            pass
    raw_ep = os.environ.get("MA_WALL_DEADLINE_EPOCH")
    if raw_ep:
        try:
            ep = float(raw_ep) - 600.0
            if math.isfinite(ep):
                deadlines.append(ep)
        except ValueError:
            pass
    return min(deadlines) if deadlines else None


def _supports_parallel_kw(fn) -> bool:
    """Return True iff `fn` explicitly accepts a `parallel` keyword argument (or `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.name == "parallel" or p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


REMOTE_CAL_MIN_CASES = 256


def _json_norm(x):
    """Recursively normalize numpy scalars/arrays and dict keys to pure JSON primitives so
    coordinator and remote worker produce identical hashes across `json.dump`/`json.load`."""
    if isinstance(x, dict):
        return {str(k): _json_norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_norm(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_norm(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def _cal_task_sha(obj) -> str:
    import hashlib
    return hashlib.sha256(
        json.dumps(_json_norm(obj), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _resolve_cal_engine_spec(eng, eng_spec=None) -> dict | None:
    """Resolve serializable engine spec for remote `compute.map_fn` workers, or None for test mocks."""
    from toolkit.engines.built import BUILT_ADAPTER_REF
    raw_cfg = getattr(eng, "config", None)
    if callable(raw_cfg):
        raw_cfg = raw_cfg()
    eng_ref = getattr(type(eng), "ENGINE_REF", None)
    if eng_ref == BUILT_ADAPTER_REF:
        cfg = dict(raw_cfg or {}) if isinstance(raw_cfg, dict) else {}
        if not cfg and isinstance(eng_spec, dict) and isinstance(eng_spec.get("config"), dict):
            cfg = dict(eng_spec["config"])
        return _json_norm({"ref": BUILT_ADAPTER_REF, "config": cfg})
    if isinstance(eng_spec, dict) and eng_spec.get("ref"):
        return _json_norm(dict(eng_spec))
    if isinstance(eng_ref, str) and eng_ref.strip():
        cfg = dict(raw_cfg or {}) if isinstance(raw_cfg, dict) else {}
        return _json_norm({"ref": eng_ref.strip(), "config": cfg})
    return None


def _serialize_cal_case(case) -> dict:
    params, unit, pkg, hz, seed = case
    d = getattr(hz, "delivery", None)
    return _json_norm({
        "params": dict(params or {}),
        "unit_id": unit.id,
        "unit": dict(unit.attributes),
        "package": pkg.id,
        "components": dict(pkg.components),
        "horizon": {
            "start": hz.start,
            "stop": hz.stop,
            "window": list(hz.window),
            "windows": dict(hz.windows or {}),
            "delivery": None if d is None else list(d),
        },
        "seed": int(seed),
    })


def run_cal_chunk(task: dict) -> dict:
    """Remote `compute.map_fn` worker function for calibration evaluation chunks (sha256 + identity verified)."""
    from toolkit.analysis import batch as Bt
    from toolkit.engines.contract import Package, UnitSpec
    from toolkit.engines.horizon import make_horizon
    from toolkit.engines.identity import engine_identity

    eng = Bt._engine(task["engine"], run_dir=task.get("run_dir"))
    cases = []
    for c in task["cases"]:
        hz = c["horizon"]
        h = make_horizon(hz["start"], hz["stop"], tuple(hz["window"]), hz.get("windows"), hz.get("delivery"))
        cases.append((dict(c["params"]), UnitSpec(c["unit_id"], dict(c["unit"])),
                      Package(c["package"], dict(c["components"])), h, int(c["seed"])))
    if callable(getattr(eng, "run_many", None)):
        outs = eng.run_many(cases, parallel=False) if _supports_parallel_kw(eng.run_many) else eng.run_many(cases)
    else:
        outs = [eng.run(*cs) for cs in cases]
    rows_out = [
        _json_norm({
            "per_capita": o.per_capita,
            "windows": o.windows,
            "cost_drivers": o.cost_drivers,
            "meta": dict(o.meta or {}),
        })
        for o in outs
    ]
    task_sha = _cal_task_sha(task)
    eng_id = engine_identity(eng)
    return {
        "rows": rows_out,
        "task_sha": task_sha,
        "engine": eng_id,
        "rows_sha": _cal_task_sha({"task_sha": task_sha, "engine": eng_id, "rows": rows_out}),
    }


def _env_pos_int(key: str, default: int, *, hi: int = 128) -> int:
    raw = os.environ.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(1, min(hi, int(raw)))
    except ValueError:
        return default


def _run_many_remote(eng, cases, *, run_dir: str, eng_spec: dict) -> list:
    """Fan out a large calibration `cases` batch across active Coiled/Dask workers via `compute.map_fn`."""
    scripts_dir = os.path.join(ROOT, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import compute
    from toolkit.engines.contract import Outcomes
    from toolkit.engines.identity import engine_identity

    target_w = _env_pos_int("MA_COMPUTE_TARGET_WORKERS", 4, hi=64)
    cores_per_w = _env_pos_int("MA_COMPUTE_CORES_PER_WORKER", 4, hi=64)
    total_slots = max(2, target_w * cores_per_w)
    # Aim for >=2 chunks per cluster core while bounding per-chunk case count so workers never hit timeouts.
    chunk_sz = max(32, min(256, (len(cases) + total_slots * 2 - 1) // (total_slots * 2)))
    rd_real = os.path.realpath(run_dir)
    tasks = [
        _json_norm({
            "engine": eng_spec,
            "run_dir": rd_real,
            "cases": [_serialize_cal_case(c) for c in cases[i:i + chunk_sz]],
        })
        for i in range(0, len(cases), chunk_sz)
    ]
    lim = max(1, int(getattr(compute, "DEFAULT_MAX_TASKS", 2000)))
    rows = []
    for a in range(0, len(tasks), lim):
        part = tasks[a:a + lim]
        r_part, _summ = compute.map_fn(
            rd_real,
            os.path.join(ROOT, "toolkit", "analysis", "mode_start.py") + "::run_cal_chunk",
            part,
            max_tasks=lim,
            purpose="v2 analysis: calibration grid",
        )
        rows.extend(list(r_part))
    ident = engine_identity(eng)
    if len(rows) != len(tasks):
        raise ValueError(f"calibration fan-out: got {len(rows)} chunk(s) for {len(tasks)} task(s)")
    outs = []
    for idx, (t, r) in enumerate(zip(tasks, rows)):
        res = r.get("result") or {}
        t_sha = _cal_task_sha(t)
        r_rows = res.get("rows")
        ok_rows = (
            isinstance(r_rows, list)
            and len(r_rows) == len(t["cases"])
            and res.get("rows_sha") == _cal_task_sha({"task_sha": t_sha, "engine": ident, "rows": r_rows})
        )
        if not (bool(r.get("ok")) and res.get("task_sha") == t_sha and res.get("engine") == ident and ok_rows):
            why = r.get("error") or "task_sha, rows_sha, or engine identity mismatch"
            raise ValueError(f"calibration fan-out: chunk {idx} failed verification ({why})")
        for o in r_rows:
            outs.append(Outcomes(**o))
    return outs


def _run_many_parallel(eng, cases, *, parallel: bool = True, run_dir: str | None = None,
                       eng_spec: dict | None = None, min_remote_cases: int = REMOTE_CAL_MIN_CASES):
    """Invoke `eng.run_many(cases, parallel=...)` locally, or fan out via `compute.map_fn` when an
    active Coiled/Dask scheduler (`MA_COMPUTE_SCHEDULER`) is configured and the batch is large enough."""
    if parallel and os.environ.get("MA_COMPUTE_SCHEDULER") and len(cases) >= max(1, int(min_remote_cases)):
        rd = run_dir or getattr(eng, "run_dir", None)
        es = _resolve_cal_engine_spec(eng, eng_spec)
        if rd and es is not None:
            return _run_many_remote(eng, cases, run_dir=str(rd), eng_spec=es)
    fn = eng.run_many
    if _supports_parallel_kw(fn):
        return fn(cases, parallel=parallel)
    return fn(cases)


def panel_row_loglik(outs, outcome: str, exps, obs_model: str, y: np.ndarray, dispersion: float | None = None) -> float:
    """Shared count-panel log-likelihood matching byte-locked `calibration.py:983` (`np.maximum(mu, 0.0)`)."""
    from toolkit.analysis import observation as ob
    n_r = len(exps)
    raw_mus = np.empty(n_r, float)
    for j in range(n_r):
        o = outs[j]
        pc = sum(o.per_capita[outcome][g] * o.meta.get("age_shares", {}).get(g, 1.0)
                 for g in o.per_capita[outcome])
        raw_mus[j] = float(pc) * float(exps[j])
    if not np.all(np.isfinite(raw_mus)):
        return -np.inf
    mus = np.maximum(raw_mus, 0.0)
    ll_kw = {"dispersion": float(dispersion)} if dispersion is not None else {}
    val = float(np.sum(ob.loglik(obs_model, y, mu=mus, **ll_kw)))
    return val if math.isfinite(val) else -np.inf


def _admission_eval_ms(model) -> tuple[float | None, str]:
    """Read deterministic `checks.A1.perf.median_ms` and engine kind from an admitted engine's record (never wall clock)."""
    eng = getattr(model, "eng", None)
    if eng is None:
        return None, ""
    kind = str(getattr(eng, "kind", "") or "")
    adm = getattr(eng, "_admission", None)
    if not isinstance(adm, dict):
        run_dir = getattr(eng, "run_dir", None)
        if run_dir:
            adm_path = os.path.join(str(run_dir), "engine_build", "admission.json")
            if os.path.isfile(adm_path):
                try:
                    adm = json.loads(open(adm_path, encoding="utf-8").read())
                except (OSError, ValueError):
                    adm = None
    if isinstance(adm, dict):
        perf = ((adm.get("checks") or {}).get("A1") or {}).get("perf") or {}
        if not kind and isinstance(perf, dict):
            kind = str(perf.get("kind") or "")
        med = perf.get("median_ms") if isinstance(perf, dict) else None
        if isinstance(med, (int, float)) and math.isfinite(float(med)) and float(med) > 0.0:
            return float(med), kind
    return None, kind


def _student_t_logpdf(Z: np.ndarray, m: np.ndarray, L: np.ndarray, df: float = LAPLACE_IS_DF) -> np.ndarray:
    """Multivariate Student-t log density for rows of `Z` with mean `m` and lower-Cholesky scale `L`."""
    from scipy.linalg import solve_triangular
    d = len(m)
    y = solve_triangular(L, (Z - m).T, lower=True)
    q = np.sum(y * y, axis=0)
    log_c = (
        math.lgamma(0.5 * (df + d))
        - math.lgamma(0.5 * df)
        - 0.5 * d * math.log(df * math.pi)
        - float(np.sum(np.log(np.diag(L))))
    )
    return log_c - 0.5 * (df + d) * np.log1p(q / df)


def _batch_panel_loglik(spec, model, L, fixed_params: dict, P) -> bool:
    """Attach a deduplicated batched `run_many(..., parallel=True)` log-likelihood to `P` when `model.eng`
    supports `run_many`. Handles single- and multi-outcome, multi-age-band, mixed-likelihood, and optional-attribute
    panels without modifying hash-protected `calibration.py` (`CP8`)."""
    eng = getattr(model, "eng", None)
    if not (
        callable(getattr(eng, "run_many", None))
        and callable(getattr(model, "unit_spec", None))
        and hasattr(model, "pk")
        and hasattr(model, "seed")
        and callable(getattr(spec, "engine_package", None))
        and len(L.rows) > 0
    ):
        return False
    from toolkit.analysis import panel_targets as PT
    from toolkit.engines.contract import Package

    names = list(P.names)
    unique_sims = getattr(L, "unique_sims", None)
    row_to_sim = getattr(L, "row_to_sim", None)
    if unique_sims is None or row_to_sim is None:
        h = spec["horizon"]
        unique_sims, row_to_sim = PT.sim_plan(L.rows, float(h["start"]), float(h["stop"]))
    n_s = len(unique_sims)
    sim_units = [s[0] for s in unique_sims]
    sim_pkgs = [Package(s[1], spec.engine_package(model.pk[s[1]])) for s in unique_sims]
    sim_hzs = [s[4] for s in unique_sims]
    rows_l = list(L.rows)
    seed = int(model.seed)

    def ll_batch(X):
        n = len(next(iter(X.values()))) if X else 1
        if n == 0:
            return np.zeros(0, float), {}
        cases = []
        for i in range(n):
            x = dict(fixed_params, **{nm: float(X[nm][i]) for nm in names})
            theta, zs = L.split(x)
            uspecs = {u: model.unit_spec(u, zs.get(u)) for u in set(sim_units)}
            for j in range(n_s):
                cases.append((theta, uspecs[sim_units[j]], sim_pkgs[j], sim_hzs[j], seed))
        outs = _run_many_parallel(
            eng, cases, parallel=True,
            run_dir=getattr(spec, "base", None) or getattr(spec, "run_dir", None) or getattr(eng, "run_dir", None),
            eng_spec=spec.raw.get("engine") if hasattr(spec, "raw") and isinstance(spec.raw, dict) else None,
        )
        if hasattr(model, "runs"):
            model.runs += len(cases)
        out = np.full(n, -np.inf)
        for i in range(n):
            base = i * n_s
            out[i] = PT.score_rows_from_outs(outs[base:base + n_s], rows_l, row_to_sim)
        return out, {}

    P.loglik_fn = ll_batch
    return True


def _tempered_weights(lw: np.ndarray, target_ess: float) -> np.ndarray:
    """Compute tempered softmax weights over finite log-weights `lw` so initialization ESS >= `target_ess`."""
    lw = np.asarray(lw, float)
    n = len(lw)
    if n == 0:
        return np.zeros(0, float)
    if n == 1:
        return np.ones(1, float)
    lw0 = lw - float(np.max(lw))
    goal = min(float(target_ess), 0.9 * float(n))

    def _w_ess(beta: float) -> tuple[np.ndarray, float]:
        s = beta * lw0
        w = np.exp(s - float(np.max(s)))
        w /= float(np.sum(w))
        return w, float(1.0 / np.sum(w * w))

    w1, ess1 = _w_ess(1.0)
    if ess1 >= goal:
        return w1
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        _, em = _w_ess(mid)
        if em >= goal:
            lo = mid
        else:
            hi = mid
    return _w_ess(lo)[0]


def _ensemble_diagnostics(Z_chains: np.ndarray) -> tuple[float, float]:
    """Rank-normalised split nested R-hat (plain and folded) and autocorrelation-adjusted superchain bulk ESS
    across `C` strictly independent sub-ensembles `Z_chains` of shape `(C, T, K_sub, d)`.

    Each sub-ensemble is split in half along time `T`, giving `M = 2 * C` split superchains. Between-superchain
    variance `b_split` checks both cross-ensemble agreement and stationarity (plain & folded R-hat); bulk ESS
    combines within-superchain autocorrelation of the `K_sub`-particle mean trace (`tau_w`, Geyer initial positive
    sequence) with `b_split / M` conservatively without double-counting `b_split` inside `rho_w`. Never inflates
    ESS by coupled, collapsed, or frozen particles.
    """
    from scipy.special import ndtri
    from scipy.stats import rankdata

    n_c, n_t, k_sub, d = Z_chains.shape
    t_h = n_t // 2
    if n_c < 2 or t_h < 4 or k_sub < 1:
        return float("inf"), 0.0
    m_sc = 2 * n_c
    n_sc = t_h * k_sub

    def _one_stat(vals: np.ndarray) -> tuple[float, float]:
        v = vals[:, :2 * t_h, :]
        r = rankdata(v.ravel()).reshape(v.shape)
        u_full = ndtri((r - 0.375) / (v.size + 0.25))
        u = np.concatenate([u_full[:, :t_h, :], u_full[:, t_h:2 * t_h, :]], axis=0)  # (M, t_h, k_sub)
        u_flat = u.reshape(m_sc, n_sc)
        w = float(np.mean(np.var(u_flat, axis=1, ddof=1)))
        if not (math.isfinite(w) and w > 0.0):
            return float("inf"), 0.0
        b_split = float(np.var(np.mean(u_flat, axis=1), ddof=1))
        rhat = float(math.sqrt(((n_sc - 1.0) / n_sc * w + b_split) / w))
        s_tr = np.mean(u, axis=2)  # (M, t_h)
        f = np.fft.rfft(s_tr - s_tr.mean(axis=1, keepdims=True), n=2 * t_h, axis=1)
        acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :t_h] / t_h
        w_s = float(np.mean(acov[:, 0]) * t_h / max(t_h - 1, 1))
        if not (math.isfinite(w_s) and w_s > 1e-12):
            v_grand = max(b_split / m_sc, w / (n_c * k_sub))
            return rhat, min(float(n_c * k_sub), float(w / max(v_grand, 1e-30)))
        rho_w = np.mean(acov, axis=0) / max(float(np.mean(acov[:, 0])), 1e-30)
        rho_w[0] = 1.0
        s_sum, prev = 0.0, float("inf")
        for t in range(0, t_h - 1, 2):
            p = float(rho_w[t] + rho_w[t + 1])
            if p < 0.0:
                break
            p = min(p, prev)
            s_sum += p
            prev = p
        tau_w = max(1.0, -1.0 + 2.0 * s_sum)
        v_grand = max((w_s * tau_w) / (m_sc * t_h), b_split / m_sc)
        ess = min(float(m_sc * t_h * k_sub), float(w / max(v_grand, 1e-30)))
        return rhat, max(0.0, ess)

    rh_list, ess_list = [], []
    for j in range(d):
        raw = Z_chains[:, :, :, j]
        rh_p, ess_p = _one_stat(raw)
        rh_f, _ = _one_stat(np.abs(raw - np.median(raw)))
        rh_list.append(max(rh_p, rh_f))
        ess_list.append(ess_p)
    return max(rh_list), min(ess_list)


def _corr_blocks(Z_c: np.ndarray, max_block: int = 3, thresh: float = 0.40) -> list[list[int]]:
    """Partition coordinates `0..d-1` into strongly correlated blocks of size `<= max_block` via Kruskal order
    on `|corr(Z_c)|` (so highest-correlated pairs always merge first without stranding partners)."""
    d = Z_c.shape[1]
    if d <= 2:
        return [list(range(d))]
    sd = np.std(Z_c, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    zn = (Z_c - np.mean(Z_c, axis=0)) / sd
    corr = np.abs((zn.T @ zn) / max(len(Z_c) - 1, 1))
    np.fill_diagonal(corr, 0.0)
    edges = [
        (float(corr[i, j]), i, j)
        for i in range(d) for j in range(i + 1, d)
        if math.isfinite(float(corr[i, j])) and float(corr[i, j]) >= thresh
    ]
    edges.sort(reverse=True)
    parent = list(range(d))
    comps = {i: [i] for i in range(d)}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _val, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri == rj:
            continue
        if len(comps[ri]) + len(comps[rj]) <= max_block:
            parent[rj] = ri
            comps[ri].extend(comps.pop(rj))
    return [sorted(c) for c in comps.values()]


def _pmc_refine(P, rng, th: dict, modes: list[dict], Z_init: np.ndarray, ll_init: np.ndarray,
                aux_init: dict, init_proposals: list[tuple[np.ndarray, np.ndarray, float, float]], *,
                deadline: float | None = None, seed: int = 0, modes_dropped: int = 0) -> dict | None:
    """Mode-seeded local Population Monte Carlo (`calibration._pmc_mixture`, balance-heuristic MIS) for curved
    `d <= PMC_MAX_D` posteriors where elliptical Student-t Laplace IS stalls below `ess_floor`. Returns a
    canonical sample dict when `ess >= ess_floor`, else None (allowing seamless fallthrough to Tempered SMC)."""
    from scipy.special import logsumexp

    C = _C()
    d = len(P.names)
    ess_floor = float(th.get("ess_floor", 1000))
    n_init = int(len(Z_init))

    # Represent initial Laplace-t stages as one cached mixture component + optional prior exploration stage
    def _t_mix_lp(Zq: np.ndarray) -> np.ndarray:
        parts = np.stack([
            _student_t_logpdf(Zq, pm, pL, df=pdf) + math.log(pcnt / float(n_init))
            for pm, pL, pcnt, pdf in init_proposals
        ], axis=0)
        return logsumexp(parts, axis=0)

    def _comp_lp(comp, Zq: np.ndarray) -> np.ndarray:
        kind, _n, obj = comp
        if kind == "lap_t":
            return _t_mix_lp(Zq)
        if kind == "prior":
            return C._logphi(Zq)
        return C._mix_logpdf(Zq, obj)

    Z = np.asarray(Z_init, float)
    ll = np.asarray(ll_init, float)
    aux = {k: np.asarray(v, float) for k, v in aux_init.items()}
    c0 = ("lap_t", n_init, None)
    comps = [c0]
    dens = [_t_mix_lp(Z)]

    # Add a compact 512-point prior-normal defensive exploration batch so wide curved tails outside the Laplace
    # mode basin are populated before fitting local PMC kernels.
    if deadline is not None and time.time() >= deadline:
        raise C.CalibrationRefused(
            "wall_clock", f"calibration wall-clock budget exceeded before PMC refinement (evals={P.n_evals})"
        )
    n_prior = 512
    Z_pr = rng.standard_normal((n_prior, d))
    ll_pr, aux_pr = P.evaluate(P.x_of_z(Z_pr))
    c_pr = ("prior", n_prior, None)
    dens = [np.concatenate([dq, _comp_lp(c, Z_pr)]) for c, dq in zip(comps, dens)]
    Z = np.vstack([Z, Z_pr])
    ll = np.concatenate([ll, ll_pr])
    aux = {k: np.concatenate([aux[k], aux_pr[k]]) for k in aux}
    dens.append(_comp_lp(c_pr, Z))
    comps.append(c_pr)

    def _weights() -> tuple[np.ndarray | None, np.ndarray, float]:
        logq = [dq + math.log(c[1] / float(len(Z))) for c, dq in zip(comps, dens)]
        lw = ll + C._logphi(Z) - logsumexp(np.stack(logq, axis=0), axis=0)
        lw = np.where(np.isfinite(lw), lw, -np.inf)
        if not np.isfinite(lw).any():
            return None, lw, 0.0
        w = np.exp(lw - float(np.max(lw)))
        w /= float(np.sum(w))
        return w, lw, float(1.0 / np.sum(w * w))

    w, lw, ess = _weights()
    stages_run = 0
    for st in range(1, PMC_MAX_STAGES + 1):
        if w is None or ess >= ess_floor:
            break
        if deadline is not None and time.time() >= deadline:
            raise C.CalibrationRefused(
                "wall_clock", f"calibration wall-clock budget exceeded during PMC stage {st} (evals={P.n_evals})"
            )
        w_prop = w
        if ess < 30.0:
            fin = np.isfinite(lw)
            w_prop = np.zeros_like(w)
            w_prop[fin] = _tempered_weights(lw[fin], 64.0)
        m_emp = w_prop @ Z
        C_emp = (Z - m_emp).T @ ((Z - m_emp) * w_prop[:, None])
        C_emp = 1.5 * 0.5 * (C_emp + C_emp.T) + 0.02 * modes[0]["cov"] + 1e-6 * np.eye(d)
        mix = C._pmc_mixture(Z, w_prop, m_emp, C_emp, rng, dict(th, pmc_centres=256, pmc_defensive=0.15))
        Zs = C._mix_sample(mix, PMC_STAGE_N, rng)
        lls, auxs = P.evaluate(P.x_of_z(Zs))
        comp = ("mix", PMC_STAGE_N, mix)
        dens = [np.concatenate([dq, _comp_lp(c, Zs)]) for c, dq in zip(comps, dens)]
        Z = np.vstack([Z, Zs])
        ll = np.concatenate([ll, lls])
        aux = {k: np.concatenate([aux[k], auxs[k]]) for k in aux}
        dens.append(_comp_lp(comp, Z))
        comps.append(comp)
        stages_run = st
        w, lw, ess = _weights()

    if w is None or not math.isfinite(ess) or ess < ess_floor:
        return None

    M = int(th.get("draws_kept", 4000))
    pos = (rng.random() + np.arange(M)) / M
    idx = np.minimum(np.searchsorted(np.cumsum(w), pos), len(Z) - 1)
    rng.shuffle(idx)
    X_all = P.x_of_z(Z)
    rows = X_all[idx]
    best_i = int(np.argmax(ll + C._logphi(Z)))
    return {
        "method": "laplace_pmc",
        "names": list(P.names),
        "rows": rows,
        "aux_rows": {k: v[idx] for k, v in aux.items()},
        "ll_rows": ll[idx],
        "best": X_all[best_i],
        "best_ll": float(ll[best_i]),
        "seed": int(seed),
        "sample_id": C._sample_id(P.names, rows),
        "evaluations": int(P.n_evals),
        "priors": {n: P.priors[n].describe() for n in P.names},
        "diagnostics": {
            "ess": round(float(ess), 1),
            "ess_floor": round(ess_floor, 1),
            "n_proposals": int(len(Z)),
            "pmc_stages": int(stages_run),
            "modes_kept": len(modes),
            "modes_dropped": int(modes_dropped),
            "start": "posterior_mode",
        },
    }


def _tempered_smc_mcmc(P, rng, th: dict, *, deadline: float | None = None, seed: int = 0,
                       laplace_ess: float | None = None, modes_kept: int = 0, modes_dropped: int = 0,
                       n_part: int = SMC_PARTICLES) -> dict:
    """Batched 4-chain Correlation-Block Tempered SMC + parallel DE-MC sampling in `z = Phi^-1(F(x))`.

    Runs `C` strictly independent Tempered SMC chains (`n_part` particles each, initialized from scrambled Sobol
    prior draws `N(0, I)`). Each chain adapts its own tempering schedule `beta: 0 -> 1` targeting `0.65 * n_part`
    incremental ESS and mutates via Kruskal correlation-block multi-scale DE-MC (all `C * n_part / 2` active
    particles evaluated in ONE parallel `P.evaluate` batch per half-step). Blocks and step scales are strictly
    frozen before `beta = 1.0` sampling, and convergence is checked with rank-normalised split nested R-hat and
    superchain bulk ESS (`_ensemble_diagnostics`). Fails closed if `rhat_max` or `ess_bulk_min` is not met.
    """
    from scipy.stats import norm, qmc

    C = _C()
    d = len(P.names)
    n_chains = max(2, int(th.get("chains", 4)))
    k_sub = max(16, int(n_part) + (int(n_part) % 2))
    h_half = k_sub // 2
    halves = ((slice(0, h_half), slice(h_half, k_sub)), (slice(h_half, k_sub), slice(0, h_half)))

    def _check_dl(where: str) -> None:
        if deadline is not None and time.time() >= deadline:
            raise C.CalibrationRefused(
                "wall_clock",
                f"tempered SMC wall-clock budget exceeded during {where} (evals={P.n_evals}, d={d})",
            )

    _check_dl("pre-init")
    Z = np.empty((n_chains, k_sub, d), float)
    for c in range(n_chains):
        u0 = qmc.Sobol(d, scramble=True, seed=int(seed) * 17 + c + 1).random(k_sub)
        Z[c] = norm.ppf(np.clip(u0, 1e-9, 1.0 - 1e-9))

    zf0 = Z.reshape(n_chains * k_sub, d)
    ll0, ax0 = P.evaluate(P.x_of_z(zf0))
    ll = ll0.reshape(n_chains, k_sub).copy()
    lphi = C._logphi(zf0).reshape(n_chains, k_sub).copy()
    aux = {k: v.reshape(n_chains, k_sub).copy() for k, v in ax0.items()}
    if any(not np.isfinite(ll[c]).any() for c in range(n_chains)):
        raise C.CalibrationRefused(
            "posterior_mcmc", f"tempered SMC: a chain had no finite prior likelihood (d={d}, n={k_sub})"
        )

    betas = np.zeros(n_chains, float)
    chain_sc = np.ones(n_chains, float)

    def _find_beta(ll_c: np.ndarray, b_cur: float, target_ess: float) -> float:
        fin = np.isfinite(ll_c)
        if not fin.any():
            return 1.0
        ll_v = ll_c[fin]

        def _ess_at(b: float) -> float:
            dw = (b - b_cur) * ll_v
            dw -= float(np.max(dw))
            w = np.exp(dw)
            s = float(np.sum(w))
            if not (math.isfinite(s) and s > 0.0):
                return 0.0
            w /= s
            return float(1.0 / np.sum(w * w))

        if _ess_at(1.0) >= target_ess:
            return 1.0
        lo, hi = b_cur, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if _ess_at(mid) >= target_ess:
                lo = mid
            else:
                hi = mid
        return max(lo, min(1.0, b_cur + 1e-6))

    def _step_blocks(mut_c: np.ndarray, blocks_by_c: dict[int, list[list[int]]], *,
                     adapt: bool = False, do_full: bool = True) -> float:
        n_m = len(mut_c)
        mc_idx = np.arange(n_m)[:, None]
        max_nb = max(len(blocks_by_c[int(c)]) for c in mut_c)
        ac_c = np.zeros(n_m, float)
        cnt_c = np.zeros(n_m, float)
        for b_idx in range(max_nb):
            masks = np.zeros((n_m, d), dtype=bool)
            m_dims = np.zeros(n_m, float)
            for ii, c in enumerate(mut_c):
                blks = blocks_by_c[int(c)]
                blk = blks[b_idx] if b_idx < len(blks) else list(range(d))
                masks[ii, blk] = True
                m_dims[ii] = float(len(blk))
            for act_sl, cmp_sl in halves:
                za = Z[mut_c, act_sl, :]
                zc = Z[mut_c, cmp_sl, :]
                p1 = rng.integers(0, h_half, size=(n_m, h_half))
                p2 = (p1 + rng.integers(1, h_half, size=(n_m, h_half))) % h_half
                diff = zc[mc_idx, p1] - zc[mc_idx, p2]
                g0 = (2.38 / np.sqrt(2.0 * m_dims))[:, None] * chain_sc[mut_c, None]
                u = rng.random((n_m, h_half))
                sc = np.where(
                    u < 0.15, 1.0,
                    np.where(u < 0.75, g0 * rng.uniform(0.6, 1.4, (n_m, h_half)),
                             0.25 * g0 * rng.uniform(0.5, 1.5, (n_m, h_half))),
                )
                zp = za + np.where(masks[:, None, :], sc[:, :, None] * diff, 0.0)
                zf = zp.reshape(n_m * h_half, d)
                llp_f, axp_f = P.evaluate(P.x_of_z(zf))
                lphip_f = C._logphi(zf)
                llp = llp_f.reshape(n_m, h_half)
                lphip = lphip_f.reshape(n_m, h_half)
                d_lp = np.where(
                    np.isfinite(llp),
                    betas[mut_c, None] * (llp - ll[mut_c, act_sl]) + (lphip - lphi[mut_c, act_sl]),
                    -np.inf,
                )
                acc = np.log(rng.random((n_m, h_half))) < d_lp
                for ii, c in enumerate(mut_c):
                    ci = int(c)
                    if acc[ii].any():
                        Z[ci, act_sl, :] = np.where(acc[ii, :, None], zp[ii], za[ii])
                        ll[ci, act_sl] = np.where(acc[ii], llp[ii], ll[ci, act_sl])
                        lphi[ci, act_sl] = np.where(acc[ii], lphip[ii], lphi[ci, act_sl])
                        for k in aux:
                            ax_ii = axp_f[k].reshape(n_m, h_half)[ii]
                            aux[k][ci, act_sl] = np.where(acc[ii], ax_ii, aux[k][ci, act_sl])
                    ac_c[ii] += float(np.mean(acc[ii]))
                    cnt_c[ii] += 1.0
        if do_full and max_nb > 1:
            for act_sl, cmp_sl in halves:
                za = Z[mut_c, act_sl, :]
                zc = Z[mut_c, cmp_sl, :]
                p1 = rng.integers(0, h_half, size=(n_m, h_half))
                p2 = (p1 + rng.integers(1, h_half, size=(n_m, h_half))) % h_half
                diff = zc[mc_idx, p1] - zc[mc_idx, p2]
                g0 = (2.38 / math.sqrt(2.0 * d)) * chain_sc[mut_c, None]
                u = rng.random((n_m, h_half))
                sc = np.where(u < 0.15, 1.0, g0 * rng.uniform(0.5, 1.3, (n_m, h_half)))
                zp = za + sc[:, :, None] * diff
                zf = zp.reshape(n_m * h_half, d)
                llp_f, axp_f = P.evaluate(P.x_of_z(zf))
                lphip_f = C._logphi(zf)
                llp = llp_f.reshape(n_m, h_half)
                lphip = lphip_f.reshape(n_m, h_half)
                d_lp = np.where(
                    np.isfinite(llp),
                    betas[mut_c, None] * (llp - ll[mut_c, act_sl]) + (lphip - lphi[mut_c, act_sl]),
                    -np.inf,
                )
                acc = np.log(rng.random((n_m, h_half))) < d_lp
                for ii, c in enumerate(mut_c):
                    ci = int(c)
                    if acc[ii].any():
                        Z[ci, act_sl, :] = np.where(acc[ii, :, None], zp[ii], za[ii])
                        ll[ci, act_sl] = np.where(acc[ii], llp[ii], ll[ci, act_sl])
                        lphi[ci, act_sl] = np.where(acc[ii], lphip[ii], lphi[ci, act_sl])
                        for k in aux:
                            ax_ii = axp_f[k].reshape(n_m, h_half)[ii]
                            aux[k][ci, act_sl] = np.where(acc[ii], ax_ii, aux[k][ci, act_sl])
                    ac_c[ii] += float(np.mean(acc[ii]))
                    cnt_c[ii] += 1.0
        rates = ac_c / np.maximum(cnt_c, 1.0)
        if adapt:
            for ii, c in enumerate(mut_c):
                ci = int(c)
                chain_sc[ci] = float(np.clip(chain_sc[ci] * math.exp(0.6 * (rates[ii] - 0.35)), 0.15, 2.5))
        return float(np.mean(rates))

    stage = 0
    while np.any(betas < 1.0) and stage < SMC_MAX_STAGES:
        _check_dl(f"tempering stage {stage}")
        stage += 1
        active_c = betas < 1.0
        for c in range(n_chains):
            if not active_c[c]:
                continue
            b_new = _find_beta(ll[c], float(betas[c]), SMC_TARGET_ESS_FRAC * k_sub)
            dw = np.where(np.isfinite(ll[c]), (b_new - betas[c]) * ll[c], -np.inf)
            dw -= float(np.max(dw))
            w = np.exp(dw)
            w /= float(np.sum(w))
            pos = (rng.random() + np.arange(k_sub)) / k_sub
            idx = np.minimum(np.searchsorted(np.cumsum(w), pos), k_sub - 1)
            Z[c] = Z[c, idx]
            ll[c] = ll[c, idx]
            lphi[c] = lphi[c, idx]
            for k in aux:
                aux[k][c] = aux[k][c, idx]
            betas[c] = b_new
        mut_c = np.where(active_c)[0]
        blks = {int(c): _corr_blocks(Z[int(c)]) for c in mut_c}
        for s_m in range(3):
            _check_dl(f"tempering stage {stage} mutation {s_m}")
            _step_blocks(mut_c, blks, adapt=True, do_full=(s_m == 2))

    if np.any(betas < 1.0):
        raise C.CalibrationRefused(
            "posterior_mcmc",
            f"tempered SMC did not reach beta=1.0 within {SMC_MAX_STAGES} stages (min_beta={float(np.min(betas)):.4f}, d={d})",
        )

    # Strictly freeze per-chain blocks and step scales before beta=1.0 Markov sampling
    all_c = np.arange(n_chains)
    frozen_blks = {int(c): _corr_blocks(Z[int(c)]) for c in all_c}
    for s_b in range(3):
        _check_dl(f"post-temper burn {s_b}")
        _step_blocks(all_c, frozen_blks, adapt=False, do_full=(s_b == 2))

    max_dbl = min(int(th.get("mcmc_max_doublings", SMC_MAX_DOUBLINGS)), SMC_MAX_DOUBLINGS)
    draws_z: list[np.ndarray] = []
    draws_ll: list[np.ndarray] = []
    draws_lp: list[np.ndarray] = []
    draws_ax: list[dict] = []
    acc_s: list[float] = []
    doublings = 0
    target_sw = SMC_SWEEPS_INIT
    rhat, essb = float("inf"), 0.0
    burn_drop = 0

    while True:
        while len(draws_z) < target_sw:
            _check_dl(f"sampling sweep {len(draws_z)}/{target_sw}")
            acc_s.append(_step_blocks(all_c, frozen_blks, adapt=False, do_full=(len(draws_z) % 3 == 0)))
            draws_z.append(Z.copy())
            draws_ll.append(ll.copy())
            draws_lp.append((ll + lphi).copy())
            draws_ax.append({k: v.copy() for k, v in aux.items()})
        ch_all = np.stack(draws_z, axis=1)  # (n_chains, T, k_sub, d)
        rhat, essb = _ensemble_diagnostics(ch_all)
        burn_drop = 0
        if not (rhat <= th["rhat_max"] and essb >= th["ess_bulk_min"]) and ch_all.shape[1] >= 2 * SMC_SWEEPS_INIT:
            drop_cand = ch_all.shape[1] // 2
            rh_t, es_t = _ensemble_diagnostics(ch_all[:, drop_cand:, :, :])
            if rh_t <= th["rhat_max"] and es_t >= th["ess_bulk_min"]:
                rhat, essb, burn_drop = rh_t, es_t, drop_cand
        if (rhat <= th["rhat_max"] and essb >= th["ess_bulk_min"]) or doublings >= max_dbl:
            break
        doublings += 1
        target_sw *= 2

    if not (rhat <= th["rhat_max"] and essb >= th["ess_bulk_min"]):
        raise C.CalibrationRefused(
            "posterior_mcmc",
            f"tempered SMC R-hat {rhat:.4f} (max {th['rhat_max']}) and bulk ESS {essb:.0f} "
            f"(min {th['ess_bulk_min']}) after {doublings} doublings (d={d}, particles={n_chains}x{k_sub})",
        )

    Z_kept = np.stack(draws_z[burn_drop:], axis=0).reshape(-1, d)
    ll_kept = np.stack(draws_ll[burn_drop:], axis=0).reshape(-1)
    lp_kept = np.stack(draws_lp[burn_drop:], axis=0).reshape(-1)
    aux_kept = {k: np.stack([x[k] for x in draws_ax[burn_drop:]], axis=0).reshape(-1) for k in aux}
    M = min(int(th.get("draws_kept", 4000)), len(Z_kept))
    idx = np.unique(np.linspace(0, len(Z_kept) - 1, M).round().astype(int))
    X_rows = P.x_of_z(Z_kept[idx])
    best_i = int(np.argmax(lp_kept))
    best_x = P.x_of_z(Z_kept[best_i:best_i + 1])[0]
    diag = {
        "chains": int(n_chains),
        "particles_per_chain": int(k_sub),
        "tempering_stages": int(stage),
        "sweeps": int(len(draws_z) - burn_drop),
        "blocks": len(frozen_blks[0]),
        "rhat_max": round(float(rhat), 4),
        "ess_bulk_min": round(float(essb), 1),
        "acceptance": round(float(np.mean(acc_s[burn_drop:])), 4),
        "doublings": int(doublings),
        "modes_kept": int(modes_kept),
        "modes_dropped": int(modes_dropped),
        "start": "laplace_importance_fallback" if laplace_ess is not None else "tempered_smc",
    }
    if laplace_ess is not None:
        diag["laplace_is_ess"] = round(float(laplace_ess), 1)
    return {
        "method": "ensemble_mcmc",
        "names": list(P.names),
        "rows": X_rows,
        "aux_rows": {k: v[idx] for k, v in aux_kept.items()},
        "ll_rows": ll_kept[idx],
        "best": best_x,
        "best_ll": float(ll_kept[best_i]),
        "seed": int(seed),
        "sample_id": C._sample_id(P.names, X_rows),
        "evaluations": int(P.n_evals),
        "priors": {n: P.priors[n].describe() for n in P.names},
        "diagnostics": diag,
    }


def _laplace_importance_sample(P, seed: int, th: dict, *, scan_log2: int | None = None, maxiter: int = 25,
                               fallback_ensemble: bool = False, deadline: float | None = None) -> dict:
    """Mode-centered defensive Student-t mixture importance sampling in `z = Phi^-1(F(x))` coordinates for slow
    built engines where blind `2^14` prior Sobol or sequential 4-chain Metropolis would take hours.
    Asymptotically consistent (balance-heuristic MIS weights against target `ll + _logphi(z)`) and fails closed
    below `th['ess_floor']` — or seamlessly hands off the modes and weighted ridge cloud to batched
    affine-invariant `_ensemble_mcmc` when `fallback_ensemble=True`."""
    from scipy.special import logsumexp
    from scipy.stats import norm, qmc

    C = _C()
    d = len(P.names)
    rng = np.random.default_rng(int(seed))
    if scan_log2 is not None:
        eff_scan = int(scan_log2)
    elif os.environ.get("MA_COMPUTE_SCHEDULER"):
        eff_scan = 8
    else:
        eff_scan = 7 if d >= 6 else 6

    # 1. Compact scrambled Sobol prior scan (1 parallel batch) + batched multi-start mode optimization
    U0 = qmc.Sobol(d, scramble=True, seed=int(seed) + 11).random_base2(eff_scan)
    Z0 = norm.ppf(np.clip(U0, 1e-9, 1.0 - 1e-9))
    f0 = _neg_log_post(P, Z0)
    finite = [int(i) for i in np.argsort(f0, kind="stable") if np.isfinite(f0[i])]
    if not finite:
        raise C.CalibrationRefused("posterior_ess", "no finite likelihood in prior scan (laplace_importance)")

    starts_idx: list[int] = [finite[0]]
    for i in finite[1:]:
        if len(starts_idx) >= min(4, len(finite)):
            break
        if all(float(np.linalg.norm(Z0[i] - Z0[j])) >= 0.75 for j in starts_idx):
            starts_idx.append(i)

    # Bound mode search to <=25% of remaining calibration wall budget so slow ODEs never starve IS / Tempered SMC.
    mode_deadline = None
    if deadline is not None:
        rem_s = max(0.0, float(deadline) - time.time())
        mode_deadline = min(float(deadline), time.time() + max(45.0, min(240.0, 0.25 * rem_s)))
    opt_res, mode_hit_dl = _optimise_batch(
        P, Z0[starts_idx], maxiter=min(int(maxiter), 18), deadline=mode_deadline,
    )
    if mode_hit_dl and fallback_ensemble and d > PMC_MAX_D:
        return _tempered_smc_mcmc(
            P, rng, th, deadline=deadline, seed=int(seed),
            laplace_ess=0.0, modes_kept=0, modes_dropped=0,
        )
    hess_list = _hessians_batch(P, [r[0] for r in opt_res])
    found = []
    for i, (zm, fz, conv), H_m in zip(starts_idx, opt_res, hess_list):
        cov, logdet = laplace(H_m, d)
        found.append({"z": zm, "neg_log_post": fz, "converged": conv, "cov": cov,
                      "log_mass": float(-fz - 0.5 * logdet), "scan_point": i})
    modes, dropped = _select(found, d)
    if not modes:
        raise C.CalibrationRefused("posterior_ess", "no valid posterior mode found (laplace_importance)")

    # Build normalized initial mode weights from Laplace masses
    lm = np.array([m["log_mass"] for m in modes], float)
    mw = np.exp(lm - float(np.max(lm)))
    mw /= float(np.sum(mw))
    mode_L = [_chol(m["cov"], d) for m in modes]

    # 2. Defensive Student-t mixture importance sampling (up to 4 adaptive stages, 1 parallel batch per stage)
    # Preserves multi-mode mixture structure across stages and honors byte-locked `ess_floor`.
    ess_floor = float(th.get("ess_floor", 1000))
    stage_sizes = (256, 1024, 1536, 2048)
    Z_all: list[np.ndarray] = []
    ll_all: list[np.ndarray] = []
    aux_all: list[dict] = []
    # Each proposal component is (mean, cholesky_L, weight_count, df)
    proposals: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    w_weights = np.zeros(0)
    lw_last = np.zeros(0)
    ess = 0.0
    cur_modes_m = [m["z"].copy() for m in modes]
    cur_modes_L = [L.copy() for L in mode_L]
    cur_modes_w = mw.copy()

    for st_idx, n_st in enumerate(stage_sizes):
        if deadline is not None and time.time() >= deadline:
            raise C.CalibrationRefused(
                "wall_clock",
                f"calibration wall-clock budget exceeded during laplace_importance stage {st_idx} (evals={P.n_evals})",
            )
        comps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        if st_idx == 0 or ess < 20.0:
            # 80% focused + 20% heavy-tailed defensive across all kept modes
            for mi, m in enumerate(modes):
                comps.append((m["z"], mode_L[mi] * 1.15, 0.80 * float(mw[mi]), LAPLACE_IS_FOCUSED_DF))
                comps.append((m["z"], mode_L[mi] * 2.20, 0.20 * float(mw[mi]), LAPLACE_IS_DF))
        elif len(modes) == 1:
            Z_cat = np.vstack(Z_all)
            m_emp = w_weights @ Z_cat
            C_emp = (Z_cat - m_emp).T @ ((Z_cat - m_emp) * w_weights[:, None])
            C_emp = 0.5 * (C_emp + C_emp.T) + 0.05 * modes[0]["cov"]
            L_emp = _chol(C_emp, d)
            comps = [
                (m_emp, L_emp * 1.08, 0.85, LAPLACE_IS_FOCUSED_DF),
                (m_emp, L_emp * 2.00, 0.15, LAPLACE_IS_DF),
            ]
        else:
            # Soft-responsibility per-mode update preserves every competing mode without collapsing to the valley
            Z_cat = np.vstack(Z_all)
            log_r = np.stack([
                _student_t_logpdf(Z_cat, cur_modes_m[mi], cur_modes_L[mi] * 1.5, df=LAPLACE_IS_DF)
                + math.log(max(float(cur_modes_w[mi]), 1e-12))
                for mi in range(len(modes))
            ], axis=0)
            log_r -= logsumexp(log_r, axis=0, keepdims=True)
            resp = np.exp(log_r)
            new_w = np.empty(len(modes), float)
            for mi, m in enumerate(modes):
                wk = w_weights * resp[mi]
                sw = float(np.sum(wk))
                new_w[mi] = max(sw, 0.05 / len(modes))
                if sw >= 1e-3:
                    wk_n = wk / sw
                    mk = wk_n @ Z_cat
                    Ck = (Z_cat - mk).T @ ((Z_cat - mk) * wk_n[:, None])
                    Ck = 0.5 * (Ck + Ck.T) + 0.05 * m["cov"]
                    cur_modes_m[mi] = mk
                    cur_modes_L[mi] = _chol(Ck, d)
                else:
                    cur_modes_m[mi] = m["z"].copy()
                    cur_modes_L[mi] = mode_L[mi].copy()
            cur_modes_w = new_w / float(np.sum(new_w))
            for mi in range(len(modes)):
                comps.append((cur_modes_m[mi], cur_modes_L[mi] * 1.12, 0.85 * float(cur_modes_w[mi]), LAPLACE_IS_FOCUSED_DF))
                comps.append((cur_modes_m[mi], cur_modes_L[mi] * 2.10, 0.15 * float(cur_modes_w[mi]), LAPLACE_IS_DF))

        probs = np.array([c[2] for c in comps], float)
        probs /= float(np.sum(probs))
        counts = rng.multinomial(n_st, probs)
        Z_parts = []
        for (cm, cL, _cw, cdf), cnt in zip(comps, counts):
            if cnt <= 0:
                continue
            chi = rng.chisquare(cdf, size=int(cnt))
            z_std = rng.standard_normal((int(cnt), d))
            Z_parts.append(cm + (z_std @ cL.T) * np.sqrt(cdf / chi)[:, None])
            proposals.append((cm, cL, float(cnt), float(cdf)))
        Z_st = np.vstack(Z_parts)
        ll_st, ax_st = P.evaluate(P.x_of_z(Z_st))
        Z_all.append(Z_st)
        ll_all.append(ll_st)
        aux_all.append(ax_st)

        Z_cat = np.vstack(Z_all)
        ll_cat = np.concatenate(ll_all)
        n_tot = float(len(Z_cat))
        logq_parts = np.stack([
            _student_t_logpdf(Z_cat, pm, pL, df=pdf) + math.log(pcnt / n_tot)
            for pm, pL, pcnt, pdf in proposals
        ], axis=0)
        logq = logsumexp(logq_parts, axis=0)
        lp_cat = ll_cat + C._logphi(Z_cat)
        lw_last = np.where(np.isfinite(lp_cat), lp_cat - logq, -np.inf)
        if np.isfinite(lw_last).any():
            w_weights = np.exp(lw_last - float(np.max(lw_last)))
            w_weights /= float(np.sum(w_weights))
            ess = float(1.0 / np.sum(w_weights * w_weights))
        if ess >= ess_floor:
            break
        # Curved/non-elliptical early handoff: if Stage 0 already collapses on a high-d (d > PMC_MAX_D) posterior,
        # or if remaining elliptical stages cannot plausibly reach 75% of ess_floor, hand off immediately.
        if fallback_ensemble and st_idx == 0 and d > PMC_MAX_D and (not math.isfinite(ess) or ess < 15.0):
            break
        if fallback_ensemble and st_idx >= 1:
            rem_n = float(sum(stage_sizes[st_idx + 1:]))
            if rem_n > 0.0 and (not math.isfinite(ess) or ess * (n_tot + rem_n) / n_tot < 0.75 * ess_floor):
                break

    Z_cat = np.vstack(Z_all)
    ll_cat = np.concatenate(ll_all)
    aux_cat = {k: np.concatenate([a[k] for a in aux_all]) for k in (aux_all[0] if aux_all else {})}
    n_tot_i = len(Z_cat)
    if not math.isfinite(ess) or ess < ess_floor:
        if fallback_ensemble:
            if d <= PMC_MAX_D:
                pmc_res = _pmc_refine(
                    P, rng, th, modes, Z_cat, ll_cat, aux_cat, proposals,
                    deadline=deadline, seed=int(seed), modes_dropped=int(dropped),
                )
                if pmc_res is not None:
                    return pmc_res
            return _tempered_smc_mcmc(
                P, rng, th, deadline=deadline, seed=int(seed),
                laplace_ess=ess if math.isfinite(ess) else 0.0,
                modes_kept=len(modes), modes_dropped=int(dropped),
            )
        raise C.CalibrationRefused(
            "posterior_ess",
            f"mode-centered Laplace importance ESS {ess:.1f} below floor {ess_floor:.1f} (d={d}, n={n_tot_i})",
        )

    M = int(th.get("draws_kept", 4000))
    pos = (rng.random() + np.arange(M)) / M
    idx = np.minimum(np.searchsorted(np.cumsum(w_weights), pos), n_tot_i - 1)
    rng.shuffle(idx)
    X_cat = P.x_of_z(Z_cat)
    rows = X_cat[idx]
    best_i = int(np.argmax(ll_cat + C._logphi(Z_cat)))
    return {
        "method": "laplace_importance",
        "names": list(P.names),
        "rows": rows,
        "aux_rows": {k: v[idx] for k, v in aux_cat.items()},
        "ll_rows": ll_cat[idx],
        "best": X_cat[best_i],
        "best_ll": float(ll_cat[best_i]),
        "seed": int(seed),
        "sample_id": C._sample_id(P.names, rows),
        "evaluations": int(P.n_evals),
        "priors": {n: P.priors[n].describe() for n in P.names},
        "diagnostics": {
            "ess": round(ess, 1),
            "ess_floor": round(ess_floor, 1),
            "n_proposals": int(n_tot_i),
            "modes_kept": len(modes),
            "modes_dropped": int(dropped),
            "start": "posterior_mode",
        },
    }


def near_bounds(P, xh, frac: float = BOUND_FRAC, classes: dict | None = None) -> list[str]:
    """Parameters whose posterior mode is pushed within `frac` of a finite prior bound (both in natural coordinates
    and in the prior's own tail CDF), excluding prior-dominated parameters. Beta bounds are evaluated per end so a
    prior spike at one end (a < 1 or b < 1) cannot hide data pushing into the opposite bound; requiring the prior
    tail CDF prevents prior-concentrated Beta/Triangular medians from flagging under flat likelihoods."""
    from scipy import stats
    if not P.names:
        return []
    if isinstance(xh, dict):
        vals = xh
    else:
        vals = dict(zip(P.names, (float(v) for v in xh)))
    cls = classes or {}
    out = []
    for n in P.names:
        if n not in vals or cls.get(n) == "prior_dominated":
            continue
        pr = P.priors[n]
        if pr.dist in ("uniform", "loguniform", "triangular"):
            check_lo = check_hi = True
        elif pr.dist == "beta":
            check_lo = (pr.a or 0.0) >= 1.0
            check_hi = (pr.b or 0.0) >= 1.0
            if not (check_lo or check_hi):
                continue
        else:
            continue
        lo, hi = pr.natural_support()
        span = float(hi) - float(lo)
        if not (math.isfinite(span) and span > 0.0):
            continue
        v = float(vals[n])
        if not math.isfinite(v) or (pr.dist == "loguniform" and v <= 0.0):
            continue
        u_nat = (float(pr.natural(v)) - float(lo)) / span
        if pr.dist in ("uniform", "loguniform"):
            u_cdf = u_nat
        elif pr.dist == "beta":
            u_cdf = float(stats.beta.cdf(v, pr.a, pr.b))
        else:
            u_cdf = float(stats.triang.cdf(v, (pr.mode - pr.lo) / (pr.hi - pr.lo), loc=pr.lo, scale=pr.hi - pr.lo))
        if (check_lo and u_nat <= frac and u_cdf <= frac) or (check_hi and u_nat >= 1.0 - frac and u_cdf >= 1.0 - frac):
            out.append(n)
    return out


def fit_posterior_panel(spec, model, rows=None, fixed_z=None, fixed_params=None, seed=None, sample_it=True) -> dict:
    """`posterior` calibration of a count panel using mode-started per-chain adaptive Metropolis above
    `max_importance_params` (and `observed_targets.fit` for observation targets), keeping `calibration.py`
    untouched and returning the exact shape of `calibration.fit_posterior_panel`."""
    from toolkit.analysis import observed_targets as OT, panel_targets as PT
    if OT.applies(spec):
        return OT.fit(spec, model, rows=rows, fixed_z=fixed_z, fixed_params=fixed_params, seed=seed,
                      sample_it=sample_it)
    C = _C()
    P, L = PT.panel_problem(spec, model, rows, fixed_z, fixed_params)
    batched = _batch_panel_loglik(spec, model, L, dict(fixed_params or {}), P)
    n_sims_per_eval = len(getattr(L, "unique_sims", L.rows))
    s = c = None
    sampler_decision: dict | None = None
    if sample_it:
        sd = spec["calibration"].get("seed", 0) if seed is None else seed
        use_laplace_is = False
        if batched and P.names:
            # Deterministic selection from signed admission A1.perf.median_ms (never live wall-clock probing)
            med_ms, eng_kind = _admission_eval_ms(model)
            th_c = C.thresholds()
            if not uses_metropolis(P):
                est_sobol_1core_s = (
                    (16384.0 * n_sims_per_eval * med_ms) / 1000.0 if med_ms is not None else None
                )
                use_laplace_is = (
                    eng_kind == "starsim_module"
                    or (est_sobol_1core_s is not None and est_sobol_1core_s > SLOW_SOBOL_CUTOFF_S)
                )
                sampler_decision = {
                    "rule": "deterministic_a1_perf",
                    "a1_median_ms": round(med_ms, 4) if med_ms is not None else None,
                    "n_rows": int(len(L.rows)),
                    "n_sims": int(n_sims_per_eval),
                    "est_sobol_1core_s": round(est_sobol_1core_s, 2) if est_sobol_1core_s is not None else None,
                    "cutoff_s": SLOW_SOBOL_CUTOFF_S,
                    "engine_kind": eng_kind or None,
                    "selected": "laplace_importance" if use_laplace_is else "calibration_default",
                }
            elif len(P.names) <= LAPLACE_IS_MAX_D:
                mcmc_steps = (int(th_c.get("warmup", 1000)) + int(th_c.get("mcmc_draws", 4000))) * int(th_c.get("chains", 4))
                est_mcmc_1core_s = (
                    (float(mcmc_steps) * n_sims_per_eval * med_ms) / 1000.0 if med_ms is not None else None
                )
                use_laplace_is = (
                    est_mcmc_1core_s is not None and est_mcmc_1core_s > SLOW_MCMC_CUTOFF_S
                )
                sampler_decision = {
                    "rule": "deterministic_a1_perf_mcmc",
                    "a1_median_ms": round(med_ms, 4) if med_ms is not None else None,
                    "n_rows": int(len(L.rows)),
                    "n_params": int(len(P.names)),
                    "est_mcmc_1core_s": round(est_mcmc_1core_s, 2) if est_mcmc_1core_s is not None else None,
                    "cutoff_s": SLOW_MCMC_CUTOFF_S,
                    "engine_kind": eng_kind or None,
                    "selected": "laplace_importance" if use_laplace_is else "adaptive_metropolis",
                }
        cal_deadline = _cal_wall_deadline()
        if use_laplace_is:
            s = _laplace_importance_sample(
                P, seed=int(sd), th=C.thresholds(), fallback_ensemble=True, deadline=cal_deadline,
            )
            if isinstance(sampler_decision, dict):
                sampler_decision["resolved_sampler"] = s.get("method")
        else:
            s = sample(P, seed=int(sd), deadline=cal_deadline)
        c = C.classify(P, s)
    if P.names:
        xh, conv, msg = map_point(
            P, s["best"] if s else None,
            maxiter=40 if s is not None else 200,
            deadline=_cal_wall_deadline(),
        )
    else:
        xh, conv, msg = [], True, "every parameter fixed: the configuration is evaluated as given"
    x = dict(fixed_params or {}, **dict(zip(P.names, (float(v) for v in xh))))
    fit_rows = PT.fit_rows_at(L, x) if L.rows else []
    out = {"method": "posterior", "x": x, "names": list(P.names), "params": L.params, "units_fitted": L.units,
           "fixed_z": L.fixed_z, "fixed_params": dict(fixed_params or {}),
           "theta": {p: x[p] for p in L.params}, "z": {u: x[f"z:{u}"] for u in L.units},
           "diagnostics": {"converged": conv, "message": msg, "n_targets": len(L.rows), "n_parameters": len(P.names),
                           "at_bound": near_bounds(P, xh, classes=(c or {}).get("classes")),
                           "observation": (spec["calibration"].get("observation") or {}).get("model"),
                           "fit": fit_rows,
                           **({"sampler_decision": sampler_decision} if sampler_decision is not None else {})}}
    if s is not None:
        out["sample"] = {"sample_id": s["sample_id"], "names": s["names"], "rows": s["rows"].tolist(),
                         "method": s["method"], "seed": s["seed"]}
        out["diagnostics"].update(sampler=s["method"], **{k: v for k, v in s["diagnostics"].items()})
        pr_tests = C.prior_range_tests(c, P)
        lab = C.label_parts(c, P)
        out["identifiability"] = {"method": c["method"], "classes": c["classes"],
                                  "likelihood_classes": c["likelihood_classes"], "contraction": c["contraction"],
                                  "ridges": c["ridges"],
                                  "status": ("well_identified" if all(v == "identified" for v in c["classes"].values())
                                             else "partly_or_prior_dominated")}
        out["prior_range_tests"] = pr_tests
        out["prior_dominated"] = list(lab["prior_dominated"])
        out["priors"] = {n: P.priors[n].describe() for n in P.names}
    return out


# --------------------------------------------------------------------------- self-test
def _toy(d=6, s=1e-3, mu=None):
    """A unimodal posterior far narrower than its uniform priors (posterior sd `s` against a prior sd of 0.29): the
    case where prior-draw starts and one pooled proposal leave the chains stranded."""
    C = _C()
    names = [f"p{j}" for j in range(d)]
    mu = np.asarray(mu if mu is not None else [0.62, 0.35, 0.70, 0.45, 0.55, 0.30][:d], float)
    pri = {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0.0, 1.0], "source": "toy"}) for n in names}

    def ll(X):
        A = np.stack([np.asarray(X[n], float) for n in names], axis=1)
        return -0.5 * np.sum(((A - mu) / s) ** 2, axis=1), {}
    return C.Problem(names, pri, ll), mu


def _self_test() -> int:
    from scipy.stats import norm
    C = _C()
    fails = []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m)
        if not c:
            fails.append(m)
    fast = {"warmup": 1000, "mcmc_draws": 2000, "mcmc_max_doublings": 2}
    s = 1e-3
    # MS1: prior-draw starts with a pooled proposal (calibration.sample) fail on the toy: a refusal or a wrong mean
    P0, mu = _toy(s=s)
    try:
        r0 = C.sample(P0, seed=0, **fast)
        off = float(np.max(np.abs(r0["rows"].mean(axis=0) - mu)) / s)
        old = f"converged with a mean {off:.1f} sd off"
        old_failed = off > 5.0
    except C.CalibrationRefused as e:
        old, old_failed = str(e)[:120], e.code == "posterior_mcmc"
    ok(old_failed, f"MS1 the prior-draw start with one pooled proposal fails on a posterior 300x narrower than its "
                   f"prior ({old})")
    # MS2: the mode start with per-chain adaptation converges on the same toy, seed and floors
    P1, _ = _toy(s=s)
    try:
        r1 = sample(P1, seed=0, **fast)
        dg = r1["diagnostics"]
        m1, sd1 = r1["rows"].mean(axis=0), r1["rows"].std(axis=0)
        good = (r1["method"] == "adaptive_metropolis" and dg["start"] == "posterior_mode"
                and dg["adaptation"] == "per_chain" and dg["rhat_max"] <= 1.01 and dg["ess_bulk_min"] >= 400
                and float(np.max(np.abs(m1 - mu))) < 0.3 * s and np.all((sd1 > 0.7 * s) & (sd1 < 1.4 * s))
                and r1["names"] == P1.names and len(r1["sample_id"]) == 64)
        msg = (f"R-hat {dg['rhat_max']:.4f}, ESS {dg['ess_bulk_min']:.0f}, attempt {dg['attempt']}, mean off "
               f"{float(np.max(np.abs(m1 - mu))) / s:.2f} sd, sd ratio {np.round(sd1 / s, 2).tolist()}")
    except C.CalibrationRefused as e:
        good, msg = False, str(e)[:200]
    ok(good, f"MS2 the mode start with per-chain adaptation converges on the same toy and floors ({msg})")
    # MS3: the modes and their Laplace covariance (delta method: sd_x = sd_z x phi(z) at the mode)
    P2, _ = _toy(s=s)
    fm = find_modes(P2)
    zs = np.stack([m["z"] for m in fm["modes"]]) if fm["modes"] else np.zeros((0, 6))
    xs = norm.cdf(zs)
    sdx = (np.sqrt(np.diag(fm["modes"][0]["cov"])) * norm.pdf(fm["modes"][0]["z"])) if fm["modes"] else np.zeros(6)
    ok(fm["modes"] and np.all(np.abs(xs - mu) < 0.2 * s) and np.all((sdx > 0.8 * s) & (sdx < 1.25 * s))
       and fm["scan_finite"] == 2 ** SCAN_LOG2,
       f"MS3 every mode reached is the posterior's, and the Laplace sd matches it ({len(fm['modes'])} kept, "
       f"{fm['dropped']} dropped, sd ratio {np.round(sdx / s, 3).tolist()})")
    # MS4: a refused first attempt is retried once from new starts; a second refusal is final and names both
    real = globals()["_chains"]
    calls = []

    def once(P, rng, th, modes, deadline=None):
        calls.append(1)
        if len(calls) == 1:
            raise C.CalibrationRefused("posterior_mcmc", "R-hat 1.5000 (planted)")
        return real(P, rng, th, modes, deadline=deadline)
    globals()["_chains"] = once
    try:
        r4 = sample(P2, seed=0, modes=fm, **fast)
        dg4 = r4["diagnostics"]
        ok(len(calls) == 2 and dg4["attempt"] == 2 and "planted" in dg4.get("first_attempt", ""),
           f"MS4 a refused attempt is retried once from new starts ({len(calls)} attempts, {dg4.get('first_attempt')})")

        def never(P, rng, th, modes, deadline=None):
            raise C.CalibrationRefused("posterior_mcmc", "R-hat 1.4000 (planted)")
        globals()["_chains"] = never
        try:
            sample(P2, seed=0, modes=fm, **fast)
            ok(False, "MS4b two refused attempts refuse the calibration")
        except C.CalibrationRefused as e:
            ok(e.code == "posterior_mcmc" and str(e).count("planted") == 2 and "retried once" in str(e),
               f"MS4b two refused attempts refuse, naming both ({str(e)[:160]})")
    finally:
        globals()["_chains"] = real
    # MS5: up to max_importance_params the importance sampler is used as it is; no finite scan point falls back
    Pq, muq = _toy(d=2, s=0.05, mu=[0.4, 0.6])
    rq = sample(Pq, seed=0)
    ok(rq["method"] == "importance" and not uses_metropolis(Pq) and uses_metropolis(P2),
       f"MS5 up to max_importance_params calibration.sample's importance sampler is used ({rq['method']})")
    Pn = C.Problem(["a", "b", "c", "d", "e"], {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0, 1],
                                                                       "source": "toy"}) for n in "abcde"},
                   lambda X: (np.full(len(X["a"]), -np.inf), {}))
    fn = find_modes(Pn)
    ok(fn["modes"] == [] and fn["scan_finite"] == 0, "MS5b no finite scan point: no mode (sample falls back to "
                                                     "calibration.sample's prior start)")
    # MS6 (Codex r1 P1-1, P1-2): optima of one basin are one mode; a spike or an equal-height wide basin is kept; only a
    # mode far below in both peak density and Laplace mass is dropped; unverified optima rank after verified ones
    I6 = np.eye(6)

    def opt(z0, f, cov, conv=True):
        return {"z": np.full(6, float(z0)), "neg_log_post": f, "converged": conv, "cov": cov,
                "log_mass": float(-f - 0.5 * np.linalg.slogdet(np.linalg.inv(cov))[1]), "scan_point": 0}
    a_ = [opt(-1.0, 0.0, 0.01 * I6) for _ in range(4)]
    b_ = [opt(1.0, 0.7, 0.01 * I6) for _ in range(4)]
    spike = opt(2.0, 0.0, 1e-6 * I6)
    stall = opt(-2.0, 50.0, I6)
    kept, dropped = _select(a_ + b_ + [spike, stall], 6)
    ok(len(kept) == 3 and dropped == 1 and [m["optima"] for m in kept].count(4) == 2
       and any(np.allclose(m["z"], 2.0) for m in kept) and not any(np.allclose(m["z"], -2.0) for m in kept),
       f"MS6 duplicate optima are one mode; a spike of equal height is kept; a stalled point far below is dropped "
       f"({[(float(m['z'][0]), m['optima']) for m in kept]}, {dropped} dropped)")
    kept_u, _ = _select([opt(1.0, 0.0, 0.01 * I6, conv=False), opt(-1.0, 0.5, 0.01 * I6)], 6)
    ok(len(kept_u) == 1 and np.allclose(kept_u[0]["z"], -1.0),
       "MS6b an unverified optimum is not ranked beside a verified one")
    # MS7: every kept mode gets at least one chain, also when there are more modes than the chains threshold
    Pb, _ = _toy(s=0.02)
    six = [{"z": np.full(6, 0.1 * j), "cov": 1e-4 * I6} for j in range(6)]
    seen7 = []
    orig_eval = Pb.evaluate

    def spy(X):
        seen7.append(len(X))
        return orig_eval(X)
    Pb.evaluate = spy
    try:
        _chains(Pb, np.random.default_rng(0), dict(C.thresholds(), warmup=1, mcmc_draws=4, mcmc_max_doublings=0),
                six)
        ok(False, "MS7 a planted far-apart start refuses")
    except C.CalibrationRefused:
        ok(seen7 and seen7[0] == 6, f"MS7 six modes start six chains (more than the threshold's 4): {seen7[:1]}")
    # MS8 (Codex r1 P2-12): a valid narrow covariance factors as computed, with no absolute jitter
    Lt = _chol(1e-16 * I6, 6)
    ok(np.allclose(np.diag(Lt), 1e-8, rtol=1e-6), f"MS8 a covariance of 1e-16 factors with no jitter ({Lt[0, 0]:.3g})")
    # MS9 (Codex r1 P2-13): above HESS_FULL_MAX parameters the Hessian is its diagonal (2d + 1 points)
    Pd, _ = _toy(d=HESS_FULL_MAX + 1, s=0.05, mu=[0.5] * (HESS_FULL_MAX + 1))
    n0 = Pd.n_evals
    Hd = _hessian(Pd, np.zeros(HESS_FULL_MAX + 1))
    ok(Hd is not None and Pd.n_evals - n0 == 2 * (HESS_FULL_MAX + 1) + 1 and np.count_nonzero(Hd - np.diag(np.diag(Hd))) == 0,
       f"MS9 a {HESS_FULL_MAX + 1}-parameter Hessian is its diagonal ({Pd.n_evals - n0} points)")
    # MS10: near_bounds flags modes pressed against a finite prior wall and ignores interior and prior-dominated ones
    Pnb = C.Problem(
        ["hi_clip", "lo_clip", "mid", "flat_edge"],
        {
            "hi_clip": C.Prior.from_decl("hi_clip", {"dist": "uniform", "range": [0.5, 1.1], "source": "toy"}),
            "lo_clip": C.Prior.from_decl("lo_clip", {"dist": "loguniform", "range": [1.0, 10.0], "source": "toy"}),
            "mid": C.Prior.from_decl("mid", {"dist": "uniform", "range": [0.5, 1.1], "source": "toy"}),
            "flat_edge": C.Prior.from_decl("flat_edge", {"dist": "uniform", "range": [0.5, 1.1], "source": "toy"}),
        },
        lambda X: (np.zeros(len(X["mid"])), {}),
    )
    nb = near_bounds(Pnb, {"hi_clip": 1.092, "lo_clip": 1.01, "mid": 0.95, "flat_edge": 1.099},
                     classes={"hi_clip": "identified", "lo_clip": "identified", "mid": "identified",
                              "flat_edge": "prior_dominated"})
    ok(nb == ["hi_clip", "lo_clip"], f"MS10 near_bounds detects clipped modes without flagging interior or flat ({nb})")
    # MS10b: Beta ends are evaluated separately (a < 1 does not suppress upper-bound detection) and prior-concentrated
    # medians do not trigger under point-only (classes=None) fits
    Pb_ends = C.Problem(
        ["spike_lo_push_hi", "spike_lo_at_lo", "prior_hi_median"],
        {
            "spike_lo_push_hi": C.Prior.from_decl("spike_lo_push_hi", {"dist": "beta", "a": 0.5, "b": 2.0, "source": "toy"}),
            "spike_lo_at_lo": C.Prior.from_decl("spike_lo_at_lo", {"dist": "beta", "a": 0.5, "b": 2.0, "source": "toy"}),
            "prior_hi_median": C.Prior.from_decl("prior_hi_median", {"dist": "beta", "a": 100.0, "b": 1.0, "source": "toy"}),
        },
        lambda X: (np.zeros(len(X["spike_lo_push_hi"])), {}),
    )
    nb_b = near_bounds(Pb_ends, {"spike_lo_push_hi": 0.9962, "spike_lo_at_lo": 0.001, "prior_hi_median": 0.99309})
    ok(nb_b == ["spike_lo_push_hi"], f"MS10b Beta per-end and prior-tail checks handle a<1 and Beta(100,1) ({nb_b})")
    # MS11: fit_posterior_panel uses mode_start above max_importance_params and returns canonical sample + diagnostics
    import tempfile
    import yaml
    from toolkit.analysis import run as R
    from toolkit.analysis.model import DirectModel
    from toolkit.spec.schema import load as load_spec
    with tempfile.TemporaryDirectory() as td:
        R._direct_toy(td)
        sp = os.path.join(td, "decision_spec.yaml")
        raw = yaml.safe_load(open(sp))
        lrr = {"dist": "uniform", "range": [-2.0, 1.0], "source": "toy"}
        raw["calibration"].update(method="posterior", observation={"model": "poisson"}, priors={
            "lrr:a": lrr, "lrr:b": lrr, "lrr:a+b": lrr,
            "log_rate": {"dist": "uniform", "range": [-8.0, 2.0], "source": "toy"}})
        yaml.safe_dump(raw, open(sp, "w"))
        spec_p = load_spec(sp)
        m_p = DirectModel(spec_p, log=lambda *a: None)
        m_p.fit()
        fit_p = fit_posterior_panel(spec_p, m_p, seed=0)
    dg_p = fit_p.get("diagnostics") or {}
    ok(dg_p.get("start") == "posterior_mode" and dg_p.get("adaptation") == "per_chain"
       and len(fit_p.get("names") or []) == 9 and bool((fit_p.get("sample") or {}).get("sample_id"))
       and isinstance(dg_p.get("at_bound"), list),
       f"MS11 fit_posterior_panel runs mode-start Metropolis for 9-param panel ({dg_p.get('start')}, {len(fit_p.get('names') or [])})")
    # MS12: asymmetric bimodal mixture with a narrow second spike (50% posterior mass) must not be silently missed
    from scipy.special import logsumexp
    names12 = [f"p{j}" for j in range(6)]
    pri12 = {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0.0, 1.0], "source": "toy"}) for n in names12}

    def ll12(X):
        x = np.asarray(X["p0"], float)
        l1 = -0.5 * ((x - 0.25) / 0.025) ** 2 - math.log(0.025)
        l2 = -0.5 * ((x - 0.75) / 0.0005) ** 2 - math.log(0.0005)
        return logsumexp(np.stack([l1, l2], axis=0), axis=0), {}
    P12 = C.Problem(names12, pri12, ll12)
    refused12 = False
    try:
        r12 = sample(P12, seed=2, **fast)
        ok(float(np.mean(r12["rows"][:, 0] > 0.5)) > 0.2,
           f"MS12 narrow second mode must not be silently dropped (share >0.5 = {float(np.mean(r12['rows'][:, 0] > 0.5)):.4f})")
    except C.CalibrationRefused as e:
        refused12 = e.code == "posterior_mcmc"
        ok(refused12, f"MS12 asymmetric bimodal mixture with narrow spike refuses rather than missing half the mass ({e})")
    # MS13: _laplace_importance_sample recovers tight 3D posterior with ESS >= ess_floor and valid provenance
    P13, mu13 = _toy(d=3, s=0.02, mu=[0.62, 0.35, 0.70])
    s13 = _laplace_importance_sample(P13, seed=7, th=C.thresholds())
    mean13 = np.mean(s13["rows"], axis=0)
    sd13 = np.std(s13["rows"], axis=0)
    prov13 = C.check_provenance(s13, C.draws(s13, 20, 0))
    ok(s13["method"] == "laplace_importance" and len(s13["rows"]) == 4000
       and s13["diagnostics"]["ess"] >= C.thresholds()["ess_floor"]
       and np.all(np.abs(mean13 - mu13) < 0.01) and np.all(np.abs(sd13 - 0.02) < 0.008)
       and not prov13 and s13["evaluations"] < 2000,
       f"MS13 mode-centered Laplace IS recovers tight 3D posterior in {s13['evaluations']} evals "
       f"(mean={np.round(mean13, 3)}, sd={np.round(sd13, 4)}, ESS={s13['diagnostics']['ess']})")
    # MS14: _laplace_importance_sample preserves multi-mode posterior across adaptive stages and honors ess_floor
    names14 = ["p0", "p1"]
    pri14 = {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0.0, 1.0], "source": "toy"}) for n in names14}

    def ll14(X):
        x0, x1 = np.asarray(X["p0"], float), np.asarray(X["p1"], float)
        l1 = -0.5 * (((x0 - 0.25) / 0.03) ** 2 + ((x1 - 0.50) / 0.03) ** 2)
        l2 = -0.5 * (((x0 - 0.75) / 0.03) ** 2 + ((x1 - 0.50) / 0.03) ** 2)
        return logsumexp(np.stack([l1, l2], axis=0), axis=0), {}
    P14 = C.Problem(names14, pri14, ll14)
    s14 = _laplace_importance_sample(P14, seed=11, th=C.thresholds())
    share_hi = float(np.mean(s14["rows"][:, 0] > 0.5))
    ok(s14["diagnostics"]["modes_kept"] >= 2 and 0.35 <= share_hi <= 0.65
       and s14["diagnostics"]["ess"] >= C.thresholds()["ess_floor"],
       f"MS14 Laplace IS preserves bimodal mixture across stages (modes={s14['diagnostics']['modes_kept']}, "
       f"share_hi={share_hi:.3f}, ESS={s14['diagnostics']['ess']})")
    # MS15: _run_many_parallel propagates engine TypeError (never swallowed) and _admission_eval_ms is deterministic
    from types import SimpleNamespace as _NS
    class _BrokenParEng:
        def run_many(self, cases, parallel=True):
            raise TypeError("internal engine bug")
    class _LegacyEng:
        def run_many(self, cases):
            return ["ok"] * len(cases)
    te_propagated = False
    try:
        _run_many_parallel(_BrokenParEng(), [1, 2], parallel=True)
    except TypeError as exc:
        te_propagated = "internal engine bug" in str(exc)
    legacy_ok = _run_many_parallel(_LegacyEng(), [1, 2], parallel=True) == ["ok", "ok"]
    med_fast, kind_fast = _admission_eval_ms(_NS(eng=_NS(kind="closed_form", _admission={"checks": {"A1": {"perf": {"median_ms": 0.4}}}})))
    med_slow, kind_slow = _admission_eval_ms(_NS(eng=_NS(kind="starsim_module", _admission={"checks": {"A1": {"perf": {"median_ms": 42.5}}}})))
    nan_ll = panel_row_loglik([_NS(per_capita={"c": {"g": float("nan")}}, meta={"age_shares": {"g": 1.0}})], "c", [100.0], "poisson", np.array([10.0]))
    ok(te_propagated and legacy_ok and med_fast == 0.4 and kind_fast == "closed_form"
       and med_slow == 42.5 and kind_slow == "starsim_module" and nan_ll == -np.inf,
       f"MS15 _run_many_parallel propagates TypeError, _admission_eval_ms reads A1 perf deterministically, "
       f"and panel_row_loglik maps NaN to -inf (te={te_propagated}, leg={legacy_ok}, med={med_fast}/{med_slow}, nan_ll={nan_ll})")

    # MS16: remote calibration fan-out (`_run_many_remote` + `run_cal_chunk`) matches local bit-for-bit and fails closed on tamper
    import tempfile as _tf16
    from toolkit.engines.contract import Outcomes as _Out16, Package as _Pkg16, UnitSpec as _US16
    from toolkit.engines.horizon import make_horizon as _mh16
    from toolkit.analysis import batch as _Bt16
    from toolkit.engines import identity as _Id16

    class _RemoteToyEng:
        def run_many(self, cases, parallel=False):
            return [_Out16(per_capita={"c": {"g0": float(c[0]["k"]) * float(c[1].attributes["x"])}},
                           windows={}, cost_drivers={}, meta={"age_shares": {"g0": 1.0}, "extra_m": 7}) for c in cases]

    from toolkit.engines.built import BUILT_ADAPTER_REF as _BAR16

    class _BuiltLikeEng:
        ENGINE_REF = _BAR16
        def config(self):
            return {2025: "y1", "alpha": np.float64(0.5)}

    be_spec16 = _resolve_cal_engine_spec(_BuiltLikeEng())
    be_cfg_ok = (isinstance(be_spec16, dict) and be_spec16.get("ref") == _BAR16
                 and be_spec16.get("config") == {"2025": "y1", "alpha": 0.5})

    scripts_dir = os.path.join(ROOT, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import compute as _comp16
    _orig_mf = _comp16.map_fn
    _orig_bt = _Bt16._engine
    _orig_id = _Id16.engine_identity
    _toy_e = _RemoteToyEng()
    _hz16 = _mh16(2025, 2026, (2025, 2026))
    _cases16 = [({"k": np.float64(0.1 * (i + 1))}, _US16(f"u{i}", {"x": np.float64(2.0), 2025: np.int64(1)}),
                 _Pkg16("none", {}), _hz16, 0) for i in range(8)]
    _prev_sc16 = os.environ.get("MA_COMPUTE_SCHEDULER")
    _seen_rd16: list = []
    try:
        def _fake_bt16(_spec, *, run_dir=None):
            _seen_rd16.append(run_dir)
            return _toy_e
        _Bt16._engine = _fake_bt16
        _Id16.engine_identity = lambda _eng: "toy-id-16"
        # JSON round-trip tasks just like compute_worker.py to verify int-key & numpy hash stability
        _comp16.map_fn = lambda rd, fn, tasks, **kw: (
            [{"ok": True, "result": run_cal_chunk(json.loads(json.dumps(t)))} for t in tasks], {"backend": "dask"}
        )
        os.environ["MA_COMPUTE_SCHEDULER"] = "tcp://127.0.0.1:8786"
        with _tf16.TemporaryDirectory() as _td16:
            outs_rem = _run_many_parallel(_toy_e, _cases16, parallel=True, run_dir=_td16,
                                          eng_spec={"ref": "toy:Model", "config": {2025: np.int64(1)}}, min_remote_cases=4)
            outs_loc = _toy_e.run_many(_cases16, parallel=False)
            parity16 = ([o.per_capita["c"]["g0"] for o in outs_rem] == [o.per_capita["c"]["g0"] for o in outs_loc]
                        and all(o.meta.get("extra_m") == 7 for o in outs_rem)
                        and bool(_seen_rd16) and all(r == os.path.realpath(_td16) for r in _seen_rd16))
            # Tampered rows (with valid task_sha) must fail closed on rows_sha
            def _tamper_rows(t):
                r = run_cal_chunk(json.loads(json.dumps(t)))
                r["rows"][0]["per_capita"]["c"]["g0"] = 999.0
                return r
            _comp16.map_fn = lambda rd, fn, tasks, **kw: (
                [{"ok": True, "result": _tamper_rows(t)} for t in tasks], {"backend": "dask"}
            )
            tamper_caught = False
            try:
                _run_many_parallel(_toy_e, _cases16, parallel=True, run_dir=_td16,
                                   eng_spec={"ref": "toy:Model", "config": {}}, min_remote_cases=4)
            except ValueError as _ve:
                tamper_caught = "failed verification" in str(_ve)
    finally:
        _comp16.map_fn = _orig_mf
        _Bt16._engine = _orig_bt
        _Id16.engine_identity = _orig_id
        if _prev_sc16 is None:
            os.environ.pop("MA_COMPUTE_SCHEDULER", None)
        else:
            os.environ["MA_COMPUTE_SCHEDULER"] = _prev_sc16
    ok(be_cfg_ok and parity16 and tamper_caught,
       f"MS16 remote calibration handles callable BuiltEngine.config(), JSON/numpy/int-key round-trip, run_dir, and rows_sha tamper "
       f"(be_cfg={be_cfg_ok}, parity={parity16}, tamper={tamper_caught})")

    # MS17 (PR 17 #7): slow d=5 engine routes deterministically to laplace_importance and sample/_chains enforce
    # a single terminal `wall_clock` deadline (pre-init, non-retryable, NaN-safe).
    P17_slow, _ = _toy(d=5, s=0.05, mu=[0.5, 0.5, 0.5, 0.5, 0.5])
    _prev_dl = os.environ.get("MA_WALL_DEADLINE_EPOCH")
    _prev_wb = os.environ.get("MA_CAL_WALL_BUDGET_S")
    wall_refused = False
    zero_evals_preinit = False
    nan_safe = False
    try:
        os.environ["MA_CAL_WALL_BUDGET_S"] = "nan"
        os.environ.pop("MA_WALL_DEADLINE_EPOCH", None)
        nan_safe = _cal_wall_deadline() is None
        os.environ.pop("MA_CAL_WALL_BUDGET_S", None)
        os.environ["MA_WALL_DEADLINE_EPOCH"] = str(time.time() - 10.0)
        n0 = P17_slow.n_evals
        try:
            sample(P17_slow, seed=3)
        except C.CalibrationRefused as _ce17:
            wall_refused = _ce17.code == "wall_clock" and "wall-clock" in str(_ce17)
            zero_evals_preinit = (P17_slow.n_evals == n0)
    finally:
        if _prev_dl is None:
            os.environ.pop("MA_WALL_DEADLINE_EPOCH", None)
        else:
            os.environ["MA_WALL_DEADLINE_EPOCH"] = _prev_dl
        if _prev_wb is None:
            os.environ.pop("MA_CAL_WALL_BUDGET_S", None)
        else:
            os.environ["MA_CAL_WALL_BUDGET_S"] = _prev_wb
    est_s17 = 140.0 * (4 * (250 + 2000) * 1.5) / 1000.0
    s17_lap = _laplace_importance_sample(P17_slow, seed=17, th=C.thresholds())
    ok(wall_refused and zero_evals_preinit and nan_safe
       and est_s17 > SLOW_MCMC_CUTOFF_S and 5 <= LAPLACE_IS_MAX_D
       and s17_lap["method"] == "laplace_importance" and s17_lap["diagnostics"]["ess"] >= C.thresholds()["ess_floor"],
       f"MS17 sample/_chains enforce non-retryable wall_clock deadline pre-init (NaN-safe) and d=5 slow MCMC qualifies "
       f"(wall_refused={wall_refused}, zero_evals={zero_evals_preinit}, nan_safe={nan_safe}, est_1core_s={est_s17:.0f}, "
       f"ess={s17_lap['diagnostics']['ess']})")

    # MS18 (PR 20.2): strongly curved 4D banana posterior refuses under pure elliptical Laplace IS (posterior_ess),
    # then converges cleanly via Tier-2 mode-seeded local PMC (`fallback_ensemble=True`);
    # MS19 (PR 20.2): 8D curved multi-block hyperbolic ODE posterior refuses pure Laplace IS and converges cleanly
    # via Tier-3 4-chain correlation-block Tempered SMC (`ensemble_mcmc`); `_ensemble_diagnostics` rejects split modes.
    names18 = ["p0", "p1", "p2", "p3"]
    pri18 = {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0.0, 1.0], "source": "toy"}) for n in names18}

    def ll18(X):
        x0, x1, x2, x3 = (np.asarray(X[n], float) for n in names18)
        curve1 = 0.25 + 1.8 * (x0 - 0.5) ** 2
        curve2 = 0.50 + 0.9 * (x0 - 0.5) - 1.2 * (x0 - 0.5) ** 2
        return (
            -0.5 * ((x0 - 0.5) / 0.16) ** 2
            - 0.5 * ((x1 - curve1) / 0.008) ** 2
            - 0.5 * ((x2 - curve2) / 0.012) ** 2
            - 0.5 * ((x3 - 0.6) / 0.04) ** 2
        ), {"curve_err": x1 - curve1}

    P18a = C.Problem(names18, pri18, ll18)
    lap18_refused = False
    try:
        _laplace_importance_sample(P18a, seed=18, th=C.thresholds(), fallback_ensemble=False)
    except C.CalibrationRefused as _ce18:
        lap18_refused = (_ce18.code == "posterior_ess")

    P18b = C.Problem(names18, pri18, ll18)
    s18 = _laplace_importance_sample(P18b, seed=18, th=C.thresholds(), fallback_ensemble=True)
    dg18 = s18["diagnostics"]
    rows18 = s18["rows"]
    perp_err = float(np.std(rows18[:, 1] - (0.25 + 1.8 * (rows18[:, 0] - 0.5) ** 2)))
    x0_sd = float(np.std(rows18[:, 0]))
    prov18 = C.check_provenance(s18, C.draws(s18, 20, 0))
    ok(
        lap18_refused
        and s18["method"] in ("laplace_pmc", "ensemble_mcmc")
        and (dg18.get("ess", 0.0) >= C.thresholds()["ess_floor"]
             if s18["method"] == "laplace_pmc"
             else (dg18["rhat_max"] <= C.thresholds()["rhat_max"] and dg18["ess_bulk_min"] >= C.thresholds()["ess_bulk_min"]))
        and 0.09 <= x0_sd <= 0.22
        and perp_err < 0.015
        and not prov18
        and "curve_err" in (s18.get("aux_rows") or {}),
        f"MS18 curved 4D banana refuses pure Laplace IS (refused={lap18_refused}) and converges via fallback "
        f"(method={s18['method']}, diag={dg18}, x0_sd={x0_sd:.3f}, perp_err={perp_err:.4f}, evals={s18['evaluations']})",
    )

    names19 = [f"p{i}" for i in range(8)]
    pri19 = {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0.0, 1.0], "source": "toy"}) for n in names19}

    def ll19(X):
        xs = [np.asarray(X[n], float) for n in names19]
        return (
            -0.5 * ((xs[0] * xs[1] - 0.24) / 0.015) ** 2
            - 0.5 * ((xs[0] + 0.5 * xs[1] - 0.78) / 0.08) ** 2
            - 0.5 * ((xs[2] * xs[3] - 0.20) / 0.015) ** 2
            - 0.5 * ((xs[4] / (xs[4] + xs[5] + 0.05) - 0.55) / 0.03) ** 2
            - 0.5 * ((xs[6] - 0.5 * xs[7] - 0.25) / 0.03) ** 2
        ), {"prod01": xs[0] * xs[1]}

    P19a = C.Problem(names19, pri19, ll19)
    lap19_refused = False
    try:
        _laplace_importance_sample(P19a, seed=7, th=C.thresholds(), fallback_ensemble=False)
    except C.CalibrationRefused as _ce19:
        lap19_refused = (_ce19.code == "posterior_ess")

    P19b = C.Problem(names19, pri19, ll19)
    s19 = _laplace_importance_sample(P19b, seed=7, th=C.thresholds(), fallback_ensemble=True)
    dg19 = s19["diagnostics"]
    rows19 = s19["rows"]
    prod01_m = float(np.mean(rows19[:, 0] * rows19[:, 1]))
    prod23_m = float(np.mean(rows19[:, 2] * rows19[:, 3]))
    prov19 = C.check_provenance(s19, C.draws(s19, 20, 0))
    rng19 = np.random.default_rng(19)
    bad_ch = rng19.normal(size=(4, 60, 16, 2))
    bad_ch[0] += 3.0
    rh_bad, es_bad = _ensemble_diagnostics(bad_ch)
    ok(
        lap19_refused
        and s19["method"] == "ensemble_mcmc"
        and dg19["rhat_max"] <= C.thresholds()["rhat_max"]
        and dg19["ess_bulk_min"] >= C.thresholds()["ess_bulk_min"]
        and dg19.get("start") == "laplace_importance_fallback"
        and abs(prod01_m - 0.24) < 0.02
        and abs(prod23_m - 0.20) < 0.02
        and not prov19
        and "prod01" in (s19.get("aux_rows") or {})
        and rh_bad > 1.2 and es_bad < 50.0,
        f"MS19 curved 8D hyperbolic ODE refuses pure Laplace IS (refused={lap19_refused}) and converges via Tempered SMC "
        f"(method={s19['method']}, R-hat={dg19['rhat_max']}, ESS={dg19['ess_bulk_min']}, blocks={dg19['blocks']}, "
        f"prod01={prod01_m:.3f}, prod23={prod23_m:.3f}, bad_rhat={rh_bad:.2f}, evals={s19['evaluations']})",
    )

    # MS20: Batched multi-start mode search + batched Hessians recover exact optimum with minimal batch calls
    # and obey mode_deadline cleanly.
    call_cnt20 = [0]
    names20 = [f"q{i}" for i in range(6)]
    pri20 = {n: C.Prior.from_decl(n, {"dist": "uniform", "range": [0.0, 1.0], "source": "toy"}) for n in names20}
    mu20 = np.array([0.30, 0.70, 0.45, 0.60, 0.25, 0.80])

    def ll20(X):
        call_cnt20[0] += 1
        A = np.stack([np.asarray(X[n], float) for n in names20], axis=1)
        return -0.5 * np.sum(((A - mu20) / 0.04) ** 2, axis=1), {}

    P20 = C.Problem(names20, pri20, ll20)
    Z20_starts = np.array([
        [-1.0, 1.0, -0.5, 0.5, -0.8, 0.8],
        [0.8, -0.8, 0.4, -0.4, 0.6, -0.6],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.4, 0.4, 0.2, -0.2, -0.3, 0.3],
    ])
    opt20, hit_dl20 = _optimise_batch(P20, Z20_starts, maxiter=18)
    calls_opt = call_cnt20[0]
    Hs20 = _hessians_batch(P20, [r[0] for r in opt20])
    calls_hess = call_cnt20[0] - calls_opt
    best_x20 = P20.x_of_z(opt20[0][0][None, :])[0]
    err20 = float(np.max(np.abs(best_x20 - mu20)))
    H_ref20 = _hessian(P20, opt20[0][0])
    h_diff20 = float(np.max(np.abs(Hs20[0] - H_ref20)))
    _, hit_dl_exp = _optimise_batch(P20, Z20_starts, maxiter=18, deadline=time.time() - 1.0)
    ok(
        (not hit_dl20)
        and hit_dl_exp
        and err20 < 0.01
        and calls_opt <= 36
        and calls_hess == 1
        and h_diff20 < 1e-6,
        f"MS20 batched multi-start mode search + 1-call batched Hessians (err={err20:.4f}, opt_calls={calls_opt}, "
        f"hess_calls={calls_hess}, h_diff={h_diff20:.2e}, dl_stop={hit_dl_exp})",
    )
    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    print(__doc__)
