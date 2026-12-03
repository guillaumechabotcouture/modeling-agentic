#!/usr/bin/env python3
"""Factorized collapsed hierarchical posterior calibration for multi-unit count panels (PR 4).

    python3 toolkit/analysis/factorized_calibration.py --self-test

Exploits exact conditional independence of unit-level calibration targets given shared parameters `theta`:
    p(y | theta, z_1, ..., z_N) = prod_u p(y_u | theta, z_u)

For panels with N units and p shared parameters (where dense (p + N)-dimensional Metropolis or dense
(p + N)^2 Hessians scale poorly and fail on saturating/low-count strata), this module:
1. Evaluates each unit `u` ONLY on its own target rows (`O(1)` per unit instead of `O(N)` full-panel runs).
2. Integrates out each `z_u | theta, y_u` independently in 1D standard-normal prior coordinates `w_u = Phi^-1(F_u(z_u))`
   via mode-centered adaptive quadrature (`log Z_u(theta)`), collapsing sampling dimension from `p + N` to `p`.
3. Samples `theta` in `p` dimensions via Student-t defensive Laplace importance sampling around the collapsed
   posterior mode (or exact independent 1D sampling per unit when `p == 0`), then draws every `z_u^(s)` from its
   exact 1D conditional posterior `p(z_u | theta^(s), y_u)`.
4. Computes the exact block-arrow likelihood Fisher matrix (`F_tt`, `F_tu`, diagonal `F_uu`) in `O(p^2 + pN + N)`
   unit evaluations instead of `O((p + N)^2)` full-panel evaluations.

Returns the exact dict contract of `calibration.fit_posterior_panel` / `mode_start.fit_posterior_panel` without
modifying hash-protected `toolkit/analysis/calibration.py` (`CP8`). Nothing here names a disease or place.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MIN_UNITS_FACTORIZED = 2
MAX_SHARED_PARAMS = 8
COARSE_GRID_N = 17
FINE_GRID_N = 25
W_COARSE_LO = -3.8
W_COARSE_HI = 3.8
W_HALF_SPAN_SD = 4.5
GRAD_H = 1e-2
HESS_H = 4e-2
STUDENT_DF = 5.0


def _C():
    from toolkit.analysis import calibration as C
    return C


def _OB():
    from toolkit.analysis import observation as ob
    return ob


def _cal_workers() -> int:
    """Parallel worker count for independent factorized calibration evaluations (cgroup/cpuset-aware)."""
    for env_k in ("MA_CAL_WORKERS", "MA_ENGINE_WORKERS"):
        raw = os.environ.get(env_k)
        if raw is not None and str(raw).strip():
            try:
                return max(1, min(16, int(raw)))
            except ValueError:
                pass
    try:
        scripts_dir = os.path.join(ROOT, "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from lib import sys_limits as SL
        return max(1, min(4, SL.effective_cpu_count()))
    except Exception:  # noqa: BLE001
        return max(1, min(4, int(os.cpu_count() or 1)))


def applies(spec, model, rows=None, fixed_z=None, fixed_params=None) -> bool:
    """True when `spec` is a multi-unit count-panel `posterior` calibration that benefits from exact
    conditional factorization (`p + N > max_importance_params`, `N >= 2`, `p <= MAX_SHARED_PARAMS`)."""
    cal = spec.raw.get("calibration") if hasattr(spec, "raw") else spec.get("calibration")
    if not isinstance(cal, dict) or cal.get("method") != "posterior":
        return False
    from toolkit.analysis import observed_targets as OT
    if OT.applies(spec):
        return False
    C = _C()
    L = C.Likelihood(spec, model, rows, fixed_z)
    fp = set(fixed_params or ())
    p = len([k for k in L.params if k not in fp])
    n_u = len(L.units)
    th = C.thresholds()
    return n_u >= MIN_UNITS_FACTORIZED and p <= MAX_SHARED_PARAMS and (p + n_u) > int(th["max_importance_params"])


def _w_to_x_single(prior, w: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    u = np.clip(ndtr(np.asarray(w, float)), 1e-12, 1.0 - 1e-12)
    return np.asarray(prior.ppf(u), float)


def _logsumexp_1d(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    m = float(np.max(a))
    if not math.isfinite(m):
        return -math.inf
    return m + math.log(float(np.sum(np.exp(a - m))))


class _UnitPanel:
    """Fast per-unit target evaluator: evaluates unit `u` ONLY on its own target rows."""

    def __init__(self, spec, model, L, obs_model: str, dispersion: float | None, fixed_params: dict):
        from toolkit.spec import engine_parameters as PV
        self.spec = spec
        self.model = model
        self.L = L
        self.obs_model = obs_model
        self.dispersion = float(dispersion) if dispersion is not None else None
        self.fixed_params = dict(fixed_params)
        self.pv = PV
        self.rows_by_u: dict[str, list[dict]] = {u: [] for u in L.units}
        self.y_by_u: dict[str, np.ndarray] = {}
        for r in L.rows:
            u = r["unit"]
            if u in self.rows_by_u:
                self.rows_by_u[u].append(r)
        for u, rs in self.rows_by_u.items():
            self.y_by_u[u] = np.array([r["observed"] for r in rs], float)
        self.fixed_rows = [r for r in L.rows if r["unit"] not in self.rows_by_u]
        self.fixed_y = np.array([r["observed"] for r in self.fixed_rows], float) if self.fixed_rows else np.zeros(0)
        self.n_unit_evals = 0
        self._eval_lock = threading.Lock()
        eng = getattr(model, "eng", None)
        self.run_dir = (
            getattr(spec, "base", None)
            or getattr(spec, "run_dir", None)
            or getattr(eng, "run_dir", None)
        )
        self.eng_spec = spec.raw.get("engine") if hasattr(spec, "raw") and isinstance(spec.raw, dict) else None
        self._has_run_many = bool(
            callable(getattr(eng, "run_many", None))
            and callable(getattr(model, "unit_spec", None))
            and hasattr(model, "pk")
            and hasattr(model, "seed")
            and callable(getattr(spec, "engine_package", None))
        )

    def theta_full(self, theta_free: dict[str, float]) -> dict:
        merged = dict(self.fixed_params, **theta_free)
        return self.pv.params(self.spec, {p: merged[p] for p in self.L.params})

    def unit_ll(self, theta_full: dict, u: str, z_val: float) -> float:
        from toolkit.analysis import mode_start as MS
        rs = self.rows_by_u[u]
        outs = [
            self.model.run(theta_full, u, float(z_val), r["package"], self.L.hz[(r["t0"], r["t1"])])
            for r in rs
        ]
        with self._eval_lock:
            self.n_unit_evals += 1
        exps = [float(r["exposure"]) for r in rs]
        return MS.panel_row_loglik(outs, self.L.outcome, exps, self.obs_model, self.y_by_u[u], dispersion=self.dispersion)

    def unit_ll_batch(self, theta_full: dict, u: str, z_vals: np.ndarray, *, parallel: bool = True) -> np.ndarray:
        """Evaluate `unit_ll(theta_full, u, z)` across all `z` in `z_vals` using one batched `run_many()` call
        whenever the engine supports it (eliminating per-point IPC round-trips and enabling worker parallelism)."""
        from toolkit.analysis import mode_start as MS
        z_arr = np.asarray(z_vals, float)
        n_z = len(z_arr)
        if n_z == 0:
            return np.zeros(0, float)
        rs = self.rows_by_u[u]
        n_r = len(rs)
        if not self._has_run_many or n_r == 0:
            return np.array([self.unit_ll(theta_full, u, float(z_arr[i])) for i in range(n_z)], float)
        from toolkit.engines.contract import Package
        pkg_objs = [Package(r["package"], self.spec.engine_package(self.model.pk[r["package"]])) for r in rs]
        hz_objs = [self.L.hz[(r["t0"], r["t1"])] for r in rs]
        exps = [float(r["exposure"]) for r in rs]
        seed = int(self.model.seed)
        cases = []
        for i in range(n_z):
            uspec = self.model.unit_spec(u, float(z_arr[i]))
            for j in range(n_r):
                cases.append((theta_full, uspec, pkg_objs[j], hz_objs[j], seed))
        outs = MS._run_many_parallel(self.model.eng, cases, parallel=parallel)
        with self._eval_lock:
            self.n_unit_evals += n_z
            if hasattr(self.model, "runs"):
                self.model.runs += len(cases)
        ll_out = np.empty(n_z, float)
        y_u = self.y_by_u[u]
        outcome = self.L.outcome
        for i in range(n_z):
            base = i * n_r
            ll_out[i] = MS.panel_row_loglik(
                outs[base:base + n_r], outcome, exps, self.obs_model, y_u, dispersion=self.dispersion,
            )
        return ll_out

    def fixed_ll(self, theta_full: dict) -> float:
        if not self.fixed_rows:
            return 0.0
        from toolkit.analysis import mode_start as MS
        outs = [
            self.model.run(theta_full, r["unit"], self.L.fixed_z[r["unit"]], r["package"],
                           self.L.hz[(r["t0"], r["t1"])])
            for r in self.fixed_rows
        ]
        exps = [float(r["exposure"]) for r in self.fixed_rows]
        return MS.panel_row_loglik(outs, self.L.outcome, exps, self.obs_model, self.fixed_y, dispersion=self.dispersion)


def _fine_grid_from_coarse(w_coarse: np.ndarray, lp_c: np.ndarray) -> np.ndarray | None:
    """Compute the adaptive fine 1D grid around the coarse peak, or None if no coarse point is finite."""
    best_c = int(np.argmax(lp_c))
    if not math.isfinite(lp_c[best_c]):
        return None
    wc = float(w_coarse[best_c])
    step_c = float(w_coarse[1] - w_coarse[0])
    # Local curvature around coarse peak
    if 0 < best_c < len(w_coarse) - 1 and math.isfinite(lp_c[best_c - 1]) and math.isfinite(lp_c[best_c + 1]):
        curv = -(lp_c[best_c + 1] - 2.0 * lp_c[best_c] + lp_c[best_c - 1]) / (step_c ** 2)
        # Parabolic peak refinement (3-point Newton step: dx = 0.5 * step * (y_l - y_r) / (y_l - 2*y_c + y_r))
        num = lp_c[best_c - 1] - lp_c[best_c + 1]
        den = lp_c[best_c - 1] - 2.0 * lp_c[best_c] + lp_c[best_c + 1]
        if den < -1e-12:
            wc = float(np.clip(wc + 0.5 * step_c * (num / den), wc - step_c, wc + step_c))
        sd_est = 1.0 / math.sqrt(max(curv, 1.0))
    else:
        sd_est = min(1.0, step_c)
    half = max(W_HALF_SPAN_SD * sd_est, 1.5 * step_c)
    return np.linspace(max(-5.5, wc - half), min(5.5, wc + half), FINE_GRID_N)


def _hint_needs_fallback(lp0: np.ndarray) -> bool:
    best_i = int(np.argmax(lp0))
    edge_lp = max(float(lp0[0]), float(lp0[-1]))
    edge_ratio = (
        math.exp(edge_lp - float(lp0[best_i]))
        if math.isfinite(lp0[best_i]) and math.isfinite(edge_lp)
        else 0.0
    )
    return (not math.isfinite(lp0[best_i])) or best_i <= 2 or best_i >= len(lp0) - 3 or edge_ratio > 1e-3


def _merge_coarse_fine(w_coarse: np.ndarray, lp_c: np.ndarray, w0_grid: np.ndarray, lp0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w_all = np.concatenate([w_coarse, w0_grid])
    lp_all = np.concatenate([lp_c, lp0])
    order = np.argsort(w_all)
    w_all, lp_all = w_all[order], lp_all[order]
    keep = np.concatenate([[True], np.diff(w_all) > 1e-9])
    return w_all[keep], lp_all[keep]


def _quadratic_peak_try(w_grid: np.ndarray, lp_grid: np.ndarray) -> float | None:
    bi = int(np.argmax(lp_grid))
    w_mode = float(w_grid[bi])
    if 0 < bi < len(w_grid) - 1 and math.isfinite(lp_grid[bi - 1]) and math.isfinite(lp_grid[bi + 1]):
        x1, x2, x3 = float(w_grid[bi - 1]), float(w_grid[bi]), float(w_grid[bi + 1])
        y1, y2, y3 = float(lp_grid[bi - 1]), float(lp_grid[bi]), float(lp_grid[bi + 1])
        denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
        if abs(denom) > 1e-18:
            A_q = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
            B_q = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denom
            if A_q < -1e-12:
                w_try = float(np.clip(-B_q / (2.0 * A_q), x1, x3))
                if abs(w_try - w_mode) > 1e-5:
                    return w_try
    return None


def _unit_1d_posterior(
    panel: _UnitPanel,
    theta_full: dict,
    u: str,
    prior_u,
    *,
    w_hint: float | None = None,
    sd_hint: float | None = None,
    parallel_inner: bool = True,
    precomputed_hint_lls: np.ndarray | None = None,
    precomputed_coarse_lls: np.ndarray | None = None,
    precomputed_fine_lls: np.ndarray | None = None,
    precomputed_try_ll: float | None = None,
) -> dict:
    """Exact 1D conditional posterior p(w_u | theta, y_u) via adaptive mode-centered quadrature in w-space.
    Returns {log_Z, w_mode, z_mode, w_sd, w_grid, cdf, log_post_grid}."""
    log_norm_c = -0.5 * math.log(2.0 * math.pi)

    def _lp_at(w_arr: np.ndarray) -> np.ndarray:
        z_arr = _w_to_x_single(prior_u, w_arr)
        lls = panel.unit_ll_batch(theta_full, u, z_arr, parallel=parallel_inner)
        return lls - 0.5 * (np.asarray(w_arr, float) ** 2) + log_norm_c

    if w_hint is not None and sd_hint is not None and math.isfinite(w_hint) and math.isfinite(sd_hint):
        half = max(W_HALF_SPAN_SD * sd_hint, 0.25)
        w0_grid = np.linspace(max(-5.5, w_hint - half), min(5.5, w_hint + half), FINE_GRID_N)
        if precomputed_hint_lls is not None and len(precomputed_hint_lls) == len(w0_grid):
            lp0 = np.asarray(precomputed_hint_lls, float) - 0.5 * (w0_grid ** 2) + log_norm_c
        else:
            lp0 = _lp_at(w0_grid)
        if _hint_needs_fallback(lp0):
            w_hint = None  # fall back to full coarse-to-fine scan

    if w_hint is None:
        w_coarse = np.linspace(W_COARSE_LO, W_COARSE_HI, COARSE_GRID_N)
        if precomputed_coarse_lls is not None and len(precomputed_coarse_lls) == len(w_coarse):
            lp_c = np.asarray(precomputed_coarse_lls, float) - 0.5 * (w_coarse ** 2) + log_norm_c
        else:
            lp_c = _lp_at(w_coarse)
        w0_grid = _fine_grid_from_coarse(w_coarse, lp_c)
        if w0_grid is None:
            return {
                "log_Z": -math.inf, "w_mode": 0.0, "z_mode": float(_w_to_x_single(prior_u, np.array([0.0]))[0]),
                "w_sd": 1.0, "w_grid": w_coarse, "cdf": np.linspace(0.0, 1.0, len(w_coarse)),
            }
        if precomputed_fine_lls is not None and len(precomputed_fine_lls) == len(w0_grid):
            lp0 = np.asarray(precomputed_fine_lls, float) - 0.5 * (w0_grid ** 2) + log_norm_c
        else:
            lp0 = _lp_at(w0_grid)
        # Merge coarse & fine so wide tails are never missed
        w_grid, lp_grid = _merge_coarse_fine(w_coarse, lp_c, w0_grid, lp0)
    else:
        w_grid, lp_grid = w0_grid, lp0

    # Refine 1D mode with 3-point local quadratic step if interior
    bi = int(np.argmax(lp_grid))
    w_mode = float(w_grid[bi])
    w_try = _quadratic_peak_try(w_grid, lp_grid)
    if w_try is not None:
        if precomputed_try_ll is not None:
            lp_try = float(precomputed_try_ll) - 0.5 * (w_try ** 2) + log_norm_c
        else:
            lp_try = float(_lp_at(np.array([w_try]))[0])
        if lp_try > lp_grid[bi]:
            w_mode = w_try
            ins = int(np.searchsorted(w_grid, w_try))
            w_grid = np.insert(w_grid, ins, w_try)
            lp_grid = np.insert(lp_grid, ins, lp_try)

    # Trapezoidal integration of exp(lp_grid) over w_grid
    lp_max = float(np.max(lp_grid))
    if not math.isfinite(lp_max):
        return {
            "log_Z": -math.inf, "w_mode": 0.0, "z_mode": float(_w_to_x_single(prior_u, np.array([0.0]))[0]),
            "w_sd": 1.0, "w_grid": w_grid, "cdf": np.linspace(0.0, 1.0, len(w_grid)),
        }
    f_rel = np.where(np.isfinite(lp_grid), np.exp(np.clip(lp_grid - lp_max, -700.0, 0.0)), 0.0)
    dw = np.diff(w_grid)
    seg_area = 0.5 * (f_rel[:-1] + f_rel[1:]) * dw
    tot_area = float(np.sum(seg_area))
    if tot_area <= 0.0 or not math.isfinite(tot_area):
        log_z = -math.inf
        cdf = np.linspace(0.0, 1.0, len(w_grid))
        w_sd = 1.0
    else:
        log_z = lp_max + math.log(tot_area)
        cdf = np.concatenate([[0.0], np.cumsum(seg_area) / tot_area])
        cdf[-1] = 1.0
        w_mid = 0.5 * (w_grid[:-1] + w_grid[1:])
        w_wt = seg_area / tot_area
        w_mean = float(np.sum(w_mid * w_wt))
        w_var = float(np.sum(((w_mid - w_mean) ** 2) * w_wt))
        w_sd = max(math.sqrt(max(w_var, 1e-10)), 1e-3)
    z_mode = float(_w_to_x_single(prior_u, np.array([w_mode]))[0])
    return {
        "log_Z": float(log_z), "w_mode": w_mode, "z_mode": z_mode, "w_sd": float(w_sd),
        "w_grid": w_grid, "cdf": cdf,
    }


def _draw_from_1d_cdf(post1d: dict, prior_u, u_draws: np.ndarray) -> np.ndarray:
    w_s = np.interp(np.clip(u_draws, 1e-9, 1.0 - 1e-9), post1d["cdf"], post1d["w_grid"])
    return _w_to_x_single(prior_u, w_s)


def _block_arrow_fisher(
    panel: _UnitPanel,
    P,
    free_params: list[str],
    theta_hat: dict[str, float],
    z_hat: dict[str, float],
    h_rel: float = 1e-2,
) -> np.ndarray:
    """Exact block-arrow Fisher information of the LIKELIHOOD in prior-scale units (`x_i / prior_sd_i`) in
    `O(p^2 + pN + N)` unit evaluations (off-diagonal `z:u1, z:u2` blocks are identically zero)."""
    p = len(free_params)
    units = list(panel.L.units)
    n_u = len(units)
    d = p + n_u
    F = np.zeros((d, d), float)

    # Prior scale (sd in natural coordinates) + safe finite-difference steps
    sds = {}
    steps = {}
    for nm in P.names:
        pr = P.priors[nm]
        lo, hi = pr.natural_support()
        sd = math.sqrt(max(float(pr.natural_var()), 1e-24))
        sds[nm] = max(sd, 1e-12)
        cur = theta_hat[nm] if nm in theta_hat else z_hat[nm[2:]]
        # Step in natural space bounded inside prior support
        cur_nat = float(pr.natural(cur))
        h = min(h_rel * sds[nm], 0.25 * max(cur_nat - lo, 1e-6), 0.25 * max(hi - cur_nat, 1e-6))
        steps[nm] = max(h, 1e-6 * sds[nm])

    def _x_nat(nm: str, delta_nat: float) -> float:
        pr = P.priors[nm]
        lo, hi = pr.natural_support()
        cur = theta_hat[nm] if nm in theta_hat else z_hat[nm[2:]]
        val_nat = float(np.clip(float(pr.natural(cur)) + delta_nat, lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo)))
        return float(pr.from_natural(val_nat))

    tf0 = panel.theta_full(theta_hat)
    ll0_u = {u: panel.unit_ll(tf0, u, z_hat[u]) for u in units}
    ll0_all = sum(ll0_u.values()) + panel.fixed_ll(tf0)

    # 1. Diagonal F_uu for each unit u (1 batched call of 2 points per unit!)
    for ui, u in enumerate(units):
        nm = f"z:{u}"
        h = steps[nm]
        l_pm = panel.unit_ll_batch(tf0, u, np.array([_x_nat(nm, +h), _x_nat(nm, -h)], float), parallel=False)
        lp, lm = float(l_pm[0]), float(l_pm[1])
        if math.isfinite(lp) and math.isfinite(lm) and math.isfinite(ll0_u[u]):
            d2 = -(lp - 2.0 * ll0_u[u] + lm) / (h * h)
            F[p + ui, p + ui] = max(0.0, d2 * (sds[nm] ** 2))

    # 2. Shared F_tt block (p x p) and cross F_tu block (p x N)
    if p > 0:
        def _full_ll_theta(th_map: dict[str, float]) -> tuple[float, dict[str, float]]:
            tf = panel.theta_full(th_map)
            per_u = {u: panel.unit_ll(tf, u, z_hat[u]) for u in units}
            return sum(per_u.values()) + panel.fixed_ll(tf), per_u

        for i, pi in enumerate(free_params):
            hi = steps[pi]
            tp = dict(theta_hat, **{pi: _x_nat(pi, +hi)})
            tm = dict(theta_hat, **{pi: _x_nat(pi, -hi)})
            llp, _ = _full_ll_theta(tp)
            llm, _ = _full_ll_theta(tm)
            if math.isfinite(llp) and math.isfinite(llm) and math.isfinite(ll0_all):
                d2 = -(llp - 2.0 * ll0_all + llm) / (hi * hi)
                F[i, i] = max(0.0, d2 * (sds[pi] ** 2))
            # Cross derivatives (theta_i, z_u): 2 batched 2-point calls per unit
            tf_p = panel.theta_full(tp)
            tf_m = panel.theta_full(tm)
            for ui, u in enumerate(units):
                nm_u = f"z:{u}"
                hu = steps[nm_u]
                z_pair = np.array([_x_nat(nm_u, +hu), _x_nat(nm_u, -hu)], float)
                fp_pair = panel.unit_ll_batch(tf_p, u, z_pair, parallel=False)
                fm_pair = panel.unit_ll_batch(tf_m, u, z_pair, parallel=False)
                fpp, fpm = float(fp_pair[0]), float(fp_pair[1])
                fmp, fmm = float(fm_pair[0]), float(fm_pair[1])
                if all(math.isfinite(v) for v in (fpp, fpm, fmp, fmm)):
                    c_iu = -((fpp - fpm - fmp + fmm) / (4.0 * hi * hu)) * sds[pi] * sds[nm_u]
                    F[i, p + ui] = F[p + ui, i] = c_iu

        for i in range(p):
            for j in range(i + 1, p):
                pi, pj = free_params[i], free_params[j]
                hi, hj = steps[pi], steps[pj]
                fpp, _ = _full_ll_theta(dict(theta_hat, **{pi: _x_nat(pi, +hi), pj: _x_nat(pj, +hj)}))
                fpm, _ = _full_ll_theta(dict(theta_hat, **{pi: _x_nat(pi, +hi), pj: _x_nat(pj, -hj)}))
                fmp, _ = _full_ll_theta(dict(theta_hat, **{pi: _x_nat(pi, -hi), pj: _x_nat(pj, +hj)}))
                fmm, _ = _full_ll_theta(dict(theta_hat, **{pi: _x_nat(pi, -hi), pj: _x_nat(pj, -hj)}))
                if all(math.isfinite(v) for v in (fpp, fpm, fmp, fmm)):
                    c_ij = -((fpp - fpm - fmp + fmm) / (4.0 * hi * hj)) * sds[pi] * sds[pj]
                    F[i, j] = F[j, i] = c_ij

    return 0.5 * (F + F.T)


def _classify_from_fisher(P, rows: np.ndarray, F_lik: np.ndarray, x_hat: dict | None = None) -> dict:
    """Identifiability classification matching byte-locked `calibration.classify` contract using the exact
    block-arrow likelihood Fisher matrix in prior-scale units (zero dense `(p+N)^2` full-panel evaluations)."""
    C = _C()
    th = C.thresholds()
    names = list(P.names)
    d = len(names)
    # Contraction = 1 - var_post / var_prior on each parameter's natural scale (via Prior.natural_var())
    contraction: dict[str, float] = {}
    sd_nat = np.empty(d, float)
    for j, nm in enumerate(names):
        pr = P.priors[nm]
        var_prior = max(float(pr.natural_var()), 1e-300)
        sd_nat[j] = math.sqrt(var_prior)
        nat_draws = np.asarray(pr.natural(rows[:, j]), float)
        contraction[nm] = float(1.0 - float(np.var(nat_draws)) / var_prior)

    F_sym = 0.5 * (F_lik + F_lik.T)
    evals, evecs = np.linalg.eigh(F_sym)
    flat_cut = float(th["flat_eigenvalue"])
    load_cut = float(th["ridge_loading_min"])
    c_pd = float(th["contraction_prior_dominated"])
    c_id = float(th["contraction_identified"])
    flat = evals < flat_cut

    # Log-scale loadings matching calibration.classify() (falls back to 1.0 if x_hat unavailable)
    Jd = np.ones(d, float)
    if x_hat is not None and hasattr(C, "_log_jacobian"):
        for j, nm in enumerate(names):
            if nm in x_hat:
                Jd[j] = float(C._log_jacobian(P.priors[nm], float(x_hat[nm]), sd_nat[j]))
    Vf = np.zeros((d, 0), float)
    if np.any(flat):
        W = Jd[:, None] * evecs[:, flat]
        Vf, _ = np.linalg.qr(W)

    ridges = []
    on_flat: set[str] = set()
    for idx in np.nonzero(flat)[0]:
        lam = float(evals[idx])
        w = Jd * evecs[:, idx]
        w = w / max(float(np.linalg.norm(w)), 1e-300)
        cut = min(load_cut, 0.5 * float(np.max(np.abs(w))))
        loaded = [names[k] for k in range(d) if abs(w[k]) >= cut]
        if len(loaded) >= 2:
            on_flat.update(loaded)
            ridges.append({
                "eigenvalue": round(lam, 5),
                "params": loaded,
                "loadings": {names[k]: round(float(w[k]), 3) for k in range(d) if abs(w[k]) >= cut},
            })
    sub = [names[i] for i in range(d) if Vf.size and float(np.sum(Vf[i, :] ** 2)) >= load_cut ** 2]
    if len(sub) >= 2 and Vf.shape[1] > 1:
        ridges.append({"params": sub, "kind": "flat_subspace", "dimension": int(Vf.shape[1])})

    classes: dict[str, str] = {}
    lik_classes: dict[str, str] = {}
    for i, nm in enumerate(names):
        sh = float(np.sum(Vf[i, :] ** 2)) if Vf.size else 0.0
        if F_sym[i, i] < flat_cut:
            lik_classes[nm] = "unidentified"
        elif sh >= load_cut ** 2 or nm in on_flat:
            lik_classes[nm] = "on_ridge"
        else:
            lik_classes[nm] = "identified"
        cval = contraction[nm]
        if lik_classes[nm] in ("on_ridge", "unidentified") or cval < c_pd:
            classes[nm] = "prior_dominated"
        elif lik_classes[nm] == "identified" and cval >= c_id:
            classes[nm] = "identified"
        else:
            classes[nm] = "partly_identified"

    return {
        "method": "factorized_block_arrow_fisher",
        "classes": classes,
        "likelihood_classes": lik_classes,
        "contraction": {k: round(v, 4) for k, v in contraction.items()},
        "ridges": ridges[:20],
    }


def fit_posterior_panel(spec, model, rows=None, fixed_z=None, fixed_params=None, seed=None, sample_it=True) -> dict:
    """Factorized collapsed `posterior` calibration for multi-unit count panels (`p + N > max_importance_params`),
    returning the exact schema of `calibration.fit_posterior_panel` / `mode_start.fit_posterior_panel`."""
    from scipy.optimize import minimize
    from scipy.stats import qmc
    from scipy.special import ndtri
    from toolkit.analysis import mode_start as MS

    t0 = time.monotonic()
    C = _C()
    th = C.thresholds()
    cal = spec["calibration"]
    obs = cal.get("observation") or {}
    obs_model = str(obs.get("model") or "")
    dispersion = obs.get("dispersion") if obs_model == "negbin" else None
    fixed_params = dict(fixed_params or {})

    P, L = C.panel_problem(spec, model, rows, fixed_z, fixed_params)
    free_params = [p for p in L.params if p not in fixed_params]
    p = len(free_params)
    units = list(L.units)
    n_u = len(units)
    expected_names = free_params + [f"z:{u}" for u in units]
    if list(P.names) != expected_names:
        raise ValueError(f"factorized_calibration: P.names order mismatch {list(P.names)[:6]} != {expected_names[:6]}")
    sd = int(cal.get("seed", 0) if seed is None else seed)
    rng = np.random.default_rng(sd)
    draws_kept = int(th.get("draws_kept", 4000))
    panel = _UnitPanel(spec, model, L, obs_model, dispersion, fixed_params)

    # Stateless marginal evaluator (NEVER mutates hints across calls so gradient/Hessian/IS are 100% deterministic)
    def _eval_marginal(
        w_theta: np.ndarray,
        *,
        fixed_hints: dict[str, tuple[float, float]] | None = None,
        parallel_inner: bool = True,
    ) -> tuple[float, dict[str, dict]]:
        th_dict = {
            nm: float(_w_to_x_single(P.priors[nm], np.array([w_theta[j]]))[0])
            for j, nm in enumerate(free_params)
        }
        tf = panel.theta_full(th_dict)
        log_z_sum = panel.fixed_ll(tf)
        per_u: dict[str, dict] = {}
        for u in units:
            wh, sh = fixed_hints.get(u, (None, None)) if fixed_hints else (None, None)
            pu = _unit_1d_posterior(panel, tf, u, P.priors[f"z:{u}"], w_hint=wh, sd_hint=sh,
                                    parallel_inner=parallel_inner)
            per_u[u] = pu
            if not math.isfinite(pu["log_Z"]):
                return -math.inf, per_u
            log_z_sum += pu["log_Z"]
        log_prior_th = -0.5 * float(np.sum(w_theta * w_theta)) - 0.5 * p * math.log(2.0 * math.pi)
        return float(log_z_sum + log_prior_th), per_u

    def _remote_eval_grid(
        tfs: list[dict],
        grid_by_key: dict[tuple[int, str], np.ndarray],
        unit_meta: dict[str, tuple[list, list, list, list]],
    ) -> dict[tuple[int, str], np.ndarray]:
        """Super-batch `(theta_idx, unit, z_grid)` simulations into one `MS._run_many_parallel` call."""
        cases = []
        spans: list[tuple[int, str, int, int, int]] = []
        seed_i = int(panel.model.seed)
        for (wi, u), w_arr in grid_by_key.items():
            rs, pkg_objs, hz_objs, _exps = unit_meta[u]
            n_r = len(rs)
            if n_r == 0 or len(w_arr) == 0:
                continue
            z_arr = _w_to_x_single(P.priors[f"z:{u}"], w_arr)
            tf = tfs[wi]
            start_c = len(cases)
            for zv in z_arr:
                uspec = panel.model.unit_spec(u, float(zv))
                for j in range(n_r):
                    cases.append((tf, uspec, pkg_objs[j], hz_objs[j], seed_i))
            spans.append((wi, u, start_c, len(z_arr), n_r))
        pre_lls: dict[tuple[int, str], np.ndarray] = {}
        if not cases:
            return pre_lls
        outs_all = MS._run_many_parallel(
            panel.model.eng, cases, parallel=True,
            run_dir=panel.run_dir, eng_spec=panel.eng_spec,
        )
        with panel._eval_lock:
            panel.n_unit_evals += sum(nz for _, _, _, nz, _ in spans)
        if hasattr(panel.model, "runs"):
            panel.model.runs += len(cases)
        for wi, u, start_c, n_z, n_r in spans:
            _rs, _pkgs, _hzs, exps = unit_meta[u]
            lls_u = np.empty(n_z, float)
            for zi in range(n_z):
                base = start_c + zi * n_r
                lls_u[zi] = MS.panel_row_loglik(
                    outs_all[base:base + n_r], panel.L.outcome, exps,
                    panel.obs_model, panel.y_by_u[u], dispersion=panel.dispersion,
                )
            pre_lls[(wi, u)] = lls_u
        return pre_lls

    def _unit_meta_cache() -> dict[str, tuple[list, list, list, list]]:
        from toolkit.engines.contract import Package
        meta: dict[str, tuple[list, list, list, list]] = {}
        for u in units:
            rs = panel.rows_by_u[u]
            pkg_objs = [Package(r["package"], panel.spec.engine_package(panel.model.pk[r["package"]])) for r in rs]
            hz_objs = [panel.L.hz[(r["t0"], r["t1"])] for r in rs]
            exps = [float(r["exposure"]) for r in rs]
            meta[u] = (rs, pkg_objs, hz_objs, exps)
        return meta

    def _remote_solve_units(
        tfs: list[dict],
        unit_meta: dict[str, tuple[list, list, list, list]],
        *,
        fixed_hints: dict[str, tuple[float, float]] | None = None,
        stop_on_nonfinite: bool = True,
    ) -> list[dict[str, dict]]:
        """Unified remote super-batch evaluator for all `(wi, u)` pairs: handles per-unit hints,
        batched edge fallbacks, two-pass coarse->fine grids, and batched quadratic `w_try` refinements
        so zero serial coordinator evals are needed when bursting to Coiled."""
        log_norm_c = -0.5 * math.log(2.0 * math.pi)
        w_coarse = np.linspace(W_COARSE_LO, W_COARSE_HI, COARSE_GRID_N)
        n_w = len(tfs)

        # 1. Split per-unit valid hints vs unhinted units (preserving exact parity with _eval_marginal)
        hint_spec: dict[str, tuple[float, float, np.ndarray]] = {}
        if fixed_hints:
            for u in units:
                hv = fixed_hints.get(u)
                if hv is not None and len(hv) == 2 and all(v is not None and math.isfinite(v) for v in hv):
                    wh, sh = float(hv[0]), float(hv[1])
                    half = max(W_HALF_SPAN_SD * sh, 0.25)
                    w0_g = np.linspace(max(-5.5, wh - half), min(5.5, wh + half), FINE_GRID_N)
                    hint_spec[u] = (wh, sh, w0_g)

        pre_hint: dict[tuple[int, str], np.ndarray] = {}
        fallback_keys: list[tuple[int, str]] = []
        active_grid: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        if hint_spec:
            hint_grids = {(wi, u): hint_spec[u][2] for wi in range(n_w) for u in hint_spec}
            pre_hint = _remote_eval_grid(tfs, hint_grids, unit_meta)
            for (wi, u), h_lls in pre_hint.items():
                w0_g = hint_spec[u][2]
                lp0 = h_lls - 0.5 * (w0_g ** 2) + log_norm_c
                if _hint_needs_fallback(lp0):
                    fallback_keys.append((wi, u))
                else:
                    active_grid[(wi, u)] = (w0_g, lp0)

        # 2. Two-pass coarse -> fine super-batch for all unhinted + edge-fallback keys
        cf_keys = [(wi, u) for wi in range(n_w) for u in units if u not in hint_spec] + fallback_keys
        pre_coarse: dict[tuple[int, str], np.ndarray] = {}
        pre_fine: dict[tuple[int, str], np.ndarray] = {}
        if cf_keys:
            pre_coarse = _remote_eval_grid(tfs, {k: w_coarse for k in cf_keys}, unit_meta)
            fine_grids: dict[tuple[int, str], np.ndarray] = {}
            lp_c_map: dict[tuple[int, str], np.ndarray] = {}
            for k, c_lls in pre_coarse.items():
                lp_c = c_lls - 0.5 * (w_coarse ** 2) + log_norm_c
                lp_c_map[k] = lp_c
                fg = _fine_grid_from_coarse(w_coarse, lp_c)
                if fg is not None:
                    fine_grids[k] = fg
            if fine_grids:
                pre_fine = _remote_eval_grid(tfs, fine_grids, unit_meta)
                for k, f_lls in pre_fine.items():
                    fg = fine_grids[k]
                    lp0 = f_lls - 0.5 * (fg ** 2) + log_norm_c
                    active_grid[k] = _merge_coarse_fine(w_coarse, lp_c_map[k], fg, lp0)

        # 3. Single batched remote pass for all interior 3-point quadratic peak refinements (`w_try`)
        try_grids: dict[tuple[int, str], np.ndarray] = {}
        for k, (wg, lpg) in active_grid.items():
            wt = _quadratic_peak_try(wg, lpg)
            if wt is not None:
                try_grids[k] = np.array([wt], float)
        pre_try_raw = _remote_eval_grid(tfs, try_grids, unit_meta) if try_grids else {}

        per_w_out: list[dict[str, dict]] = []
        for wi in range(n_w):
            tf = tfs[wi]
            per_u: dict[str, dict] = {}
            for u in units:
                wh, sh = (hint_spec[u][0], hint_spec[u][1]) if u in hint_spec else (None, None)
                t_arr = pre_try_raw.get((wi, u))
                pu = _unit_1d_posterior(
                    panel, tf, u, P.priors[f"z:{u}"], w_hint=wh, sd_hint=sh, parallel_inner=False,
                    precomputed_hint_lls=pre_hint.get((wi, u)),
                    precomputed_coarse_lls=pre_coarse.get((wi, u)),
                    precomputed_fine_lls=pre_fine.get((wi, u)),
                    precomputed_try_ll=(float(t_arr[0]) if t_arr is not None and len(t_arr) == 1 else None),
                )
                per_u[u] = pu
                if stop_on_nonfinite and not math.isfinite(pu["log_Z"]):
                    break
            per_w_out.append(per_u)
        return per_w_out

    def _eval_marginals_batch(
        w_batch: list[np.ndarray],
        *,
        fixed_hints: dict[str, tuple[float, float]] | None = None,
    ) -> list[tuple[float, dict[str, dict]]]:
        """Evaluate independent `w_theta` points deterministically, bursting across remote Coiled/Dask
        workers when `MA_COMPUTE_SCHEDULER` is active or local worker threads otherwise."""
        if not w_batch:
            return []
        if (
            os.environ.get("MA_COMPUTE_SCHEDULER")
            and len(w_batch) >= 2
            and panel._has_run_many
            and (panel.run_dir or getattr(panel.model.eng, "run_dir", None))
        ):
            unit_meta = _unit_meta_cache()
            tfs = [
                panel.theta_full({
                    nm: float(_w_to_x_single(P.priors[nm], np.array([float(np.asarray(w_theta, float)[j])]))[0])
                    for j, nm in enumerate(free_params)
                })
                for w_theta in w_batch
            ]
            per_w = _remote_solve_units(tfs, unit_meta, fixed_hints=fixed_hints)
            results: list[tuple[float, dict[str, dict]]] = []
            for wi, w_theta in enumerate(w_batch):
                w_arr = np.asarray(w_theta, float)
                per_u = per_w[wi]
                if len(per_u) < len(units) or any(not math.isfinite(per_u[u]["log_Z"]) for u in units):
                    results.append((-math.inf, per_u))
                else:
                    log_z_sum = panel.fixed_ll(tfs[wi])
                    for u in units:
                        log_z_sum += per_u[u]["log_Z"]
                    log_prior_th = -0.5 * float(np.sum(w_arr * w_arr)) - 0.5 * p * math.log(2.0 * math.pi)
                    results.append((float(log_z_sum + log_prior_th), per_u))
            return results
        nw = _cal_workers()
        if len(w_batch) >= 2 and nw > 1 and panel._has_run_many:
            with ThreadPoolExecutor(max_workers=min(nw, len(w_batch))) as ex:
                return list(ex.map(
                    lambda w_: _eval_marginal(np.asarray(w_, float), fixed_hints=fixed_hints, parallel_inner=False),
                    w_batch,
                ))
        return [_eval_marginal(np.asarray(w_, float), fixed_hints=fixed_hints, parallel_inner=True) for w_ in w_batch]

    s_out = None
    c_out = None
    sampler_diag: dict = {}

    if p == 0:
        # Pure per-unit independent 1D posteriors: exact quadrature + stratified inverse-CDF draws!
        tf0 = panel.theta_full({})
        nw = _cal_workers()
        if (
            os.environ.get("MA_COMPUTE_SCHEDULER")
            and n_u >= 2
            and panel._has_run_many
            and (panel.run_dir or getattr(panel.model.eng, "run_dir", None))
        ):
            per_u0 = _remote_solve_units([tf0], _unit_meta_cache(), stop_on_nonfinite=False)[0]
        elif n_u >= 2 and nw > 1 and panel._has_run_many:
            with ThreadPoolExecutor(max_workers=min(nw, n_u)) as ex:
                pu_list = list(ex.map(
                    lambda u_: _unit_1d_posterior(panel, tf0, u_, P.priors[f"z:{u_}"], parallel_inner=False),
                    units,
                ))
            per_u0 = dict(zip(units, pu_list))
        else:
            per_u0 = {u: _unit_1d_posterior(panel, tf0, u, P.priors[f"z:{u}"]) for u in units}
        conv = len(per_u0) == len(units) and all(u in per_u0 and math.isfinite(per_u0[u]["log_Z"]) for u in units)
        xh = [per_u0[u]["z_mode"] if u in per_u0 else float(P.priors[f"z:{u}"].point) for u in units]
        msg = f"factorized independent 1D quadrature converged across {n_u} unit(s)" if conv else "one or more units had non-finite likelihood"
        if sample_it:
            if not conv:
                raise C.CalibrationRefused("posterior_factorized", msg)
            rows_mat = np.empty((draws_kept, n_u), float)
            for ui, u in enumerate(units):
                u_strat = (np.arange(draws_kept) + rng.random(draws_kept)) / draws_kept
                rng.shuffle(u_strat)
                rows_mat[:, ui] = _draw_from_1d_cdf(per_u0[u], P.priors[f"z:{u}"], u_strat)
            s_out = {
                "sample_id": C._sample_id(P.names, rows_mat),
                "names": list(P.names),
                "rows": rows_mat,
                "method": "factorized_independent_1d",
                "seed": sd,
                "diagnostics": {
                    "ess": float(draws_kept),
                    "quadrature_exact": True,
                    "n_unit_evals": int(panel.n_unit_evals),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                },
            }
            sampler_diag = dict(s_out["diagnostics"])
    elif p == 1:
        # Exact 1D collapsed quadrature in w_theta space with adaptive zoom + continuous inverse-CDF sampling!
        w_coarse = np.linspace(W_COARSE_LO, W_COARSE_HI, COARSE_GRID_N)
        coarse_res = _eval_marginals_batch([np.array([wv]) for wv in w_coarse])
        lp_c = np.array([r[0] for r in coarse_res], float)
        pu_c: list[dict[str, dict]] = [r[1] for r in coarse_res]
        best_c = int(np.argmax(lp_c))
        if not math.isfinite(lp_c[best_c]):
            raise C.CalibrationRefused("posterior_factorized", "collapsed 1D marginal likelihood non-finite")
        wc = float(w_coarse[best_c])
        step_c = float(w_coarse[1] - w_coarse[0])
        if 0 < best_c < len(w_coarse) - 1 and math.isfinite(lp_c[best_c - 1]) and math.isfinite(lp_c[best_c + 1]):
            curv = -(lp_c[best_c + 1] - 2.0 * lp_c[best_c] + lp_c[best_c - 1]) / (step_c ** 2)
            sd_est = 1.0 / math.sqrt(max(curv, 1.0))
        else:
            sd_est = min(1.0, step_c)
        half = max(W_HALF_SPAN_SD * sd_est, 1.5 * step_c)
        w_fine = np.linspace(max(-5.5, wc - half), min(5.5, wc + half), FINE_GRID_N)
        fine_res = _eval_marginals_batch([np.array([wv]) for wv in w_fine])
        lp_f = np.array([r[0] for r in fine_res], float)
        pu_f: list[dict[str, dict]] = [r[1] for r in fine_res]

        def _merge_1d(w_a, lp_a, pu_a, w_b, lp_b, pu_b):
            w_all = np.concatenate([w_a, w_b])
            lp_all = np.concatenate([lp_a, lp_b])
            pu_all = list(pu_a) + list(pu_b)
            order = np.argsort(w_all)
            wg, lpg, pug = [], [], []
            for idx in order:
                wv = float(w_all[idx])
                if not wg or (wv - wg[-1]) > 1e-9:
                    wg.append(wv)
                    lpg.append(float(lp_all[idx]))
                    pug.append(pu_all[int(idx)])
            return np.asarray(wg, float), np.asarray(lpg, float), pug

        def _quad_1d_stats(wg: np.ndarray, lpg: np.ndarray, pug: list[dict[str, dict]]):
            valid_mask = np.array(
                [math.isfinite(lpg[i]) and len(pug[i]) == n_u for i in range(len(wg))],
                dtype=bool,
            )
            if not np.any(valid_mask):
                return valid_mask, np.zeros(len(wg)), 0.0, np.linspace(0.0, 1.0, len(wg)), 0.0, 1.0
            lp_max = float(np.max(lpg[valid_mask]))
            f_rel = np.where(valid_mask, np.exp(np.clip(lpg - lp_max, -700.0, 0.0)), 0.0)
            dw = np.diff(wg)
            node_dx = np.zeros(len(wg), float)
            if len(wg) == 1:
                node_dx[0] = 1.0
            else:
                node_dx[0] = 0.5 * dw[0]
                node_dx[-1] = 0.5 * dw[-1]
                node_dx[1:-1] = 0.5 * (dw[:-1] + dw[1:])
            node_w = np.where(valid_mask, f_rel * node_dx, 0.0)
            tot_w = float(np.sum(node_w))
            if tot_w <= 0.0 or not math.isfinite(tot_w):
                return valid_mask, np.zeros(len(wg)), 0.0, np.linspace(0.0, 1.0, len(wg)), 0.0, 1.0
            node_w /= tot_w
            eff_n = float(1.0 / np.sum(node_w * node_w))
            w_mean = float(np.sum(wg * node_w))
            w_var = float(np.sum(((wg - w_mean) ** 2) * node_w))
            w_sd = math.sqrt(max(w_var, 1e-12))
            # Continuous trapezoidal CDF strictly over segments with valid endpoints
            seg_valid = valid_mask[:-1] & valid_mask[1:] if len(wg) > 1 else np.zeros(0, bool)
            seg_area = np.where(seg_valid, 0.5 * (f_rel[:-1] + f_rel[1:]) * dw, 0.0) if len(wg) > 1 else np.zeros(0, float)
            tot_seg = float(np.sum(seg_area))
            if tot_seg > 0.0 and math.isfinite(tot_seg):
                cdf = np.concatenate([[0.0], np.cumsum(seg_area) / tot_seg])
                cdf[-1] = 1.0
            else:
                cdf = np.cumsum(node_w)
                cdf[-1] = 1.0
            return valid_mask, node_w, eff_n, cdf, w_mean, w_sd

        w_grid, lp_grid, pu_grid_list = _merge_1d(w_coarse, lp_c, pu_c, w_fine, lp_f, pu_f)
        valid_mask, node_w, eff_n_1d, cdf_theta, w_mean_1d, w_sd_1d = _quad_1d_stats(w_grid, lp_grid, pu_grid_list)

        # Adaptive local zoom around the collapsed mode until grid resolves the posterior (eff_n_1d >= 20)
        zoom_rounds = 0
        if sample_it:
            for _zr in range(3):
                if not np.any(valid_mask) or eff_n_1d >= 20.0:
                    break
                zoom_rounds += 1
                bi_z = int(np.argmax(np.where(valid_mask, lp_grid, -math.inf)))
                wm_z = float(w_grid[bi_z])
                dx_l = float(wm_z - w_grid[bi_z - 1]) if bi_z > 0 else half
                dx_r = float(w_grid[bi_z + 1] - wm_z) if bi_z < len(w_grid) - 1 else half
                local_dx = max(min(dx_l, dx_r), 1e-4)
                z_half = max(min(W_HALF_SPAN_SD * max(w_sd_1d, 0.25 * local_dx), 3.0 * max(dx_l, dx_r)), 1e-3)
                w_zoom = np.linspace(max(-5.5, wm_z - z_half), min(5.5, wm_z + z_half), FINE_GRID_N)
                z_res = _eval_marginals_batch([np.array([wv]) for wv in w_zoom])
                w_grid, lp_grid, pu_grid_list = _merge_1d(
                    w_grid, lp_grid, pu_grid_list,
                    w_zoom, np.array([r[0] for r in z_res], float), [r[1] for r in z_res],
                )
                valid_mask, node_w, eff_n_1d, cdf_theta, w_mean_1d, w_sd_1d = _quad_1d_stats(w_grid, lp_grid, pu_grid_list)

        bi = int(np.argmax(np.where(valid_mask, lp_grid, -math.inf))) if np.any(valid_mask) else int(np.argmax(lp_grid))
        w_mode = float(w_grid[bi])
        per_u_mode = pu_grid_list[bi]
        th_mode = {free_params[0]: float(_w_to_x_single(P.priors[free_params[0]], np.array([w_mode]))[0])}
        xh = [th_mode[free_params[0]]] + [per_u_mode[u]["z_mode"] for u in units]
        conv = bool(np.any(valid_mask))
        msg = f"factorized 1D collapsed quadrature converged across {n_u} unit(s)"
        if sample_it:
            if not np.any(valid_mask):
                raise C.CalibrationRefused("posterior_factorized", "collapsed 1D quadrature has no finite complete anchor")
            if float(np.sum(node_w)) <= 0.0:
                raise C.CalibrationRefused("posterior_factorized", "collapsed 1D quadrature integral collapsed to zero")
            if not math.isfinite(eff_n_1d) or eff_n_1d < 15.0:
                raise C.CalibrationRefused(
                    "posterior_factorized",
                    f"collapsed 1D quadrature grid ESS {eff_n_1d:.1f} below minimum 15.0 after {zoom_rounds} zoom(s)",
                )
            # Continuous stratified inverse-CDF sampling of theta + interpolated conditional z_u | theta
            u_theta = (rng.random() + np.arange(draws_kept)) / draws_kept
            rng.shuffle(u_theta)
            w_draws = np.interp(np.clip(u_theta, 1e-9, 1.0 - 1e-9), cdf_theta, w_grid)
            rows_mat = np.empty((draws_kept, 1 + n_u), float)
            rows_mat[:, 0] = _w_to_x_single(P.priors[free_params[0]], w_draws)
            valid_idx = np.nonzero(valid_mask)[0]
            w_valid = w_grid[valid_idx]
            hi_pos = np.clip(np.searchsorted(w_valid, w_draws, side="right"), 0, len(valid_idx) - 1)
            lo_pos = np.maximum(hi_pos - 1, 0)
            u_rand = rng.random((draws_kept, n_u))
            for s_i in range(draws_kept):
                k_lo = int(valid_idx[lo_pos[s_i]])
                k_hi = int(valid_idx[hi_pos[s_i]])
                if k_lo == k_hi or (w_grid[k_hi] - w_grid[k_lo]) <= 1e-12:
                    pu_lo = pu_grid_list[k_lo]
                    for ui, u in enumerate(units):
                        rows_mat[s_i, 1 + ui] = float(_draw_from_1d_cdf(pu_lo[u], P.priors[f"z:{u}"], np.array([u_rand[s_i, ui]]))[0])
                else:
                    alpha = float(np.clip((w_draws[s_i] - w_grid[k_lo]) / (w_grid[k_hi] - w_grid[k_lo]), 0.0, 1.0))
                    pu_lo, pu_hi = pu_grid_list[k_lo], pu_grid_list[k_hi]
                    for ui, u in enumerate(units):
                        uu = np.array([u_rand[s_i, ui]])
                        pr_u = P.priors[f"z:{u}"]
                        w_u_lo = float(np.interp(np.clip(uu[0], 1e-9, 1.0 - 1e-9), pu_lo[u]["cdf"], pu_lo[u]["w_grid"]))
                        w_u_hi = float(np.interp(np.clip(uu[0], 1e-9, 1.0 - 1e-9), pu_hi[u]["cdf"], pu_hi[u]["w_grid"]))
                        w_u_interp = (1.0 - alpha) * w_u_lo + alpha * w_u_hi
                        rows_mat[s_i, 1 + ui] = float(_w_to_x_single(pr_u, np.array([w_u_interp]))[0])
            s_out = {
                "sample_id": C._sample_id(P.names, rows_mat),
                "names": list(P.names),
                "rows": rows_mat,
                "method": "factorized_collapsed_1d",
                "seed": sd,
                "diagnostics": {
                    "ess": float(draws_kept),
                    "theta_quadrature_ess": round(eff_n_1d, 1),
                    "theta_zoom_rounds": int(zoom_rounds),
                    "theta_sampling": "continuous_inverse_cdf",
                    "n_theta_grid": int(len(w_grid)),
                    "quadrature_exact": True,
                    "n_unit_evals": int(panel.n_unit_evals),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                },
            }
            sampler_diag = dict(s_out["diagnostics"])
    else:
        # Collapsed p-dimensional (2 <= p <= 8) marginal optimization in w_theta space
        n_scan = max(16, min(32, 2 ** (p + 2)))
        U_scan = np.clip(qmc.Sobol(p, scramble=True, seed=sd + 11).random(n_scan), 1e-6, 1.0 - 1e-6)
        W_scan = ndtri(U_scan)
        scan_res = _eval_marginals_batch([W_scan[i] for i in range(len(W_scan))])
        scan_vals = [r[0] for r in scan_res]
        best_idx = int(np.argmax(scan_vals))
        w_start = W_scan[best_idx].copy() if math.isfinite(scan_vals[best_idx]) else np.zeros(p)
        lp_start = float(scan_vals[best_idx]) if math.isfinite(scan_vals[best_idx]) else _eval_marginal(w_start)[0]

        def _neg_marg_fg(w):
            w = np.asarray(w, float)
            pts = [w]
            for j in range(p):
                ej = np.zeros(p)
                ej[j] = GRAD_H
                pts.append(w + ej)
                pts.append(w - ej)
            vals = [(-v if math.isfinite(v) else 1e300) for v, _ in _eval_marginals_batch(pts)]
            f0 = vals[0]
            if not math.isfinite(f0) or f0 >= 1e299:
                return 1e300, np.zeros(p)
            g = np.zeros(p)
            for j in range(p):
                fp, fm = vals[1 + 2 * j], vals[2 + 2 * j]
                g[j] = (fp - fm) / (2.0 * GRAD_H) if (fp < 1e299 and fm < 1e299) else 0.0
            return f0, g

        res_opt = minimize(_neg_marg_fg, w_start, jac=True, method="L-BFGS-B", options={"maxiter": 40, "ftol": 1e-7})
        w_mode = np.asarray(res_opt.x, float) if (np.all(np.isfinite(res_opt.x)) and res_opt.fun <= -lp_start + 1e-6) else w_start
        lp_mode, per_u_mode = _eval_marginal(w_mode)
        conv = math.isfinite(lp_mode)
        msg = f"factorized collapsed mode converged ({res_opt.message})" if conv else "collapsed marginal likelihood non-finite"
        th_mode = {
            nm: float(_w_to_x_single(P.priors[nm], np.array([w_mode[j]]))[0])
            for j, nm in enumerate(free_params)
        }
        xh = [th_mode[nm] for nm in free_params] + [per_u_mode[u]["z_mode"] for u in units]

        if sample_it:
            if not conv:
                raise C.CalibrationRefused("posterior_factorized", msg)
            mode_hints = {
                u: (float(per_u_mode[u]["w_mode"]), float(per_u_mode[u]["w_sd"]))
                for u in units if u in per_u_mode
            }

            H = np.zeros((p, p), float)
            f0 = -lp_mode
            hess_pts: list[np.ndarray] = []
            for j in range(p):
                ej = np.zeros(p)
                ej[j] = HESS_H
                hess_pts.append(w_mode + ej)
                hess_pts.append(w_mode - ej)
            for j in range(p):
                for k in range(j + 1, p):
                    ej, ek = np.zeros(p), np.zeros(p)
                    ej[j], ek[k] = HESS_H, HESS_H
                    hess_pts.extend([w_mode + ej + ek, w_mode + ej - ek, w_mode - ej + ek, w_mode - ej - ek])
            # Evaluate Hessian stencil with fixed_hints=None (full deterministic coarse+fine grid) so adaptive
            # hint-grid switching can never distort finite-difference curvature estimates.
            h_vals = [(-v if math.isfinite(v) else 1e300) for v, _ in _eval_marginals_batch(hess_pts, fixed_hints=None)]
            h_pos = 0
            for j in range(p):
                fp, fm = h_vals[h_pos], h_vals[h_pos + 1]
                h_pos += 2
                H[j, j] = (fp - 2.0 * f0 + fm) / (HESS_H ** 2) if (fp < 1e299 and fm < 1e299) else 1.0
            for j in range(p):
                for k in range(j + 1, p):
                    fpp, fpm, fmp, fmm = h_vals[h_pos:h_pos + 4]
                    h_pos += 4
                    if all(v < 1e299 for v in (fpp, fpm, fmp, fmm)):
                        H[j, k] = H[k, j] = (fpp - fpm - fmp + fmm) / (4.0 * HESS_H * HESS_H)
            cov_w, _ = MS.laplace(H, p)
            L_w = MS._chol(cov_w, p)

            ess_floor = float(th.get("ess_floor", 1000))
            stage_sizes = (256, 1024, 1024, 1536)
            W_all: list[np.ndarray] = []
            lp_all_list: list[float] = []
            per_u_all: list[dict[str, dict]] = []
            proposals: list[tuple[np.ndarray, np.ndarray, int, float]] = []
            ess = 0.0
            w_weights = np.zeros(0)

            for stage_idx, n_st in enumerate(stage_sizes):
                if stage_idx == 0 or ess < 15.0:
                    m_cur, L_cur = w_mode, L_w
                    comps = [
                        (m_cur, L_cur * 1.15, 0.80, MS.LAPLACE_IS_FOCUSED_DF),
                        (m_cur, L_cur * 2.20, 0.20, STUDENT_DF),
                    ]
                else:
                    W_cat = np.vstack(W_all)
                    m_cur = w_weights @ W_cat
                    C_emp = (W_cat - m_cur).T @ ((W_cat - m_cur) * w_weights[:, None])
                    C_emp = 0.5 * (C_emp + C_emp.T) + 0.05 * cov_w
                    L_cur = MS._chol(C_emp, p)
                    comps = [
                        (m_cur, L_cur * 1.08, 0.85, MS.LAPLACE_IS_FOCUSED_DF),
                        (m_cur, L_cur * 2.00, 0.15, STUDENT_DF),
                    ]
                probs = np.array([c[2] for c in comps], float)
                probs /= float(np.sum(probs))
                counts = rng.multinomial(int(n_st), probs)
                W_parts = []
                for (cm, cL, _cw, cdf), cnt in zip(comps, counts):
                    if cnt <= 0:
                        continue
                    chi = rng.chisquare(cdf, size=int(cnt))
                    Z_std = rng.standard_normal((int(cnt), p))
                    W_parts.append(cm + (Z_std @ cL.T) * np.sqrt(cdf / chi)[:, None])
                    proposals.append((cm, cL, int(cnt), float(cdf)))
                W_st = np.vstack(W_parts)
                W_all.append(W_st)
                st_res = _eval_marginals_batch([W_st[r_i] for r_i in range(len(W_st))], fixed_hints=mode_hints)
                for v_lp, pu_map in st_res:
                    lp_all_list.append(v_lp)
                    per_u_all.append(pu_map)
                W_cat = np.vstack(W_all)
                n_tot = len(W_cat)
                lp_vec = np.asarray(lp_all_list, float)
                logq_parts = np.stack([
                    MS._student_t_logpdf(W_cat, pm, pL, df=pdf) + math.log(pn / n_tot)
                    for pm, pL, pn, pdf in proposals
                ], axis=0)
                q_max = np.max(logq_parts, axis=0)
                logq = q_max + np.log(np.sum(np.exp(logq_parts - q_max), axis=0))
                lw = np.where(np.isfinite(lp_vec), lp_vec - logq, -np.inf)
                if np.isfinite(lw).any():
                    w_weights = np.exp(lw - float(np.max(lw)))
                    w_weights /= float(np.sum(w_weights))
                    ess = float(1.0 / np.sum(w_weights * w_weights))
                if ess >= ess_floor:
                    break

            if not np.isfinite(ess) or ess < ess_floor:
                raise C.CalibrationRefused(
                    "posterior_factorized",
                    f"collapsed marginal importance ESS {ess:.1f} below floor {ess_floor:.1f} (p={p}, n_units={n_u})",
                )
            W_cat = np.vstack(W_all)
            pos = (rng.random() + np.arange(draws_kept)) / draws_kept
            anc_idx = np.minimum(np.searchsorted(np.cumsum(w_weights), pos), len(w_weights) - 1)
            rng.shuffle(anc_idx)
            rows_mat = np.empty((draws_kept, p + n_u), float)
            for j, nm in enumerate(free_params):
                rows_mat[:, j] = _w_to_x_single(P.priors[nm], W_cat[anc_idx, j])
            u_rand = rng.random((draws_kept, n_u))
            for s_i, a_i in enumerate(anc_idx):
                pu_map = per_u_all[int(a_i)]
                for ui, u in enumerate(units):
                    rows_mat[s_i, p + ui] = float(_draw_from_1d_cdf(pu_map[u], P.priors[f"z:{u}"], np.array([u_rand[s_i, ui]]))[0])
            s_out = {
                "sample_id": C._sample_id(P.names, rows_mat),
                "names": list(P.names),
                "rows": rows_mat,
                "method": "factorized_collapsed_importance",
                "seed": sd,
                "diagnostics": {
                    "ess": round(ess, 1),
                    "ess_floor": round(ess_floor, 1),
                    "n_theta_proposals": int(len(W_cat)),
                    "n_unit_evals": int(panel.n_unit_evals),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                },
            }
            sampler_diag = dict(s_out["diagnostics"])

    x = dict(fixed_params, **dict(zip(P.names, (float(v) for v in xh))))
    theta_hat = {nm: x[nm] for nm in free_params}
    z_hat = {u: x[f"z:{u}"] for u in units}
    if s_out is not None:
        F_lik = _block_arrow_fisher(panel, P, free_params, theta_hat, z_hat)
        c_out = _classify_from_fisher(P, s_out["rows"], F_lik, x_hat=x)

    out = {
        "method": "posterior",
        "x": x,
        "names": list(P.names),
        "params": L.params,
        "units_fitted": L.units,
        "fixed_z": L.fixed_z,
        "fixed_params": dict(fixed_params),
        "theta": {nm: x[nm] for nm in L.params},
        "z": z_hat,
        "diagnostics": {
            "converged": conv,
            "message": msg,
            "n_targets": len(L.rows),
            "n_parameters": len(P.names),
            "at_bound": MS.near_bounds(P, xh, classes=(c_out or {}).get("classes")),
            "observation": obs_model,
            **({"sampler": s_out["method"], **sampler_diag} if s_out is not None else {}),
        },
    }
    if s_out is not None and c_out is not None:
        out["sample"] = {
            "sample_id": s_out["sample_id"],
            "names": s_out["names"],
            "rows": s_out["rows"].tolist(),
            "method": s_out["method"],
            "seed": s_out["seed"],
        }
        pr_tests = C.prior_range_tests(c_out, P)
        lab = C.label_parts(c_out, P)
        out["identifiability"] = {
            "method": c_out["method"],
            "classes": c_out["classes"],
            "likelihood_classes": c_out["likelihood_classes"],
            "contraction": c_out["contraction"],
            "ridges": c_out["ridges"],
            "status": ("well_identified" if all(v == "identified" for v in c_out["classes"].values())
                       else "partly_or_prior_dominated"),
        }
        out["prior_range_tests"] = pr_tests
        out["prior_dominated"] = list(lab["prior_dominated"])
        out["priors"] = {n: P.priors[n].describe() for n in P.names}
    return out


# --------------------------------------------------------------------------- self-test
def _self_test() -> int:
    import csv
    import tempfile
    from dataclasses import dataclass
    from types import SimpleNamespace

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    C = _C()

    @dataclass
    class _ToySatEngine:
        """Synthetic saturating-curve engine (Michaelis-Menten rate in z_u, scaled by shared beta)."""
        def parameters(self):
            return [SimpleNamespace(name="beta", kind="calibrated", value=1.0, lo=0.2, hi=3.0)]

    class _ToyModel:
        def __init__(self):
            self.eng = _ToySatEngine()
            self.calls = 0

        def run(self, theta, unit, z, package, horizon):
            self.calls += 1
            beta = float(theta["beta"])
            # Saturating curve: rate = beta * 0.05 * z / (1 + 0.5 * z)
            zv = max(float(z), 1e-9)
            rate = beta * 0.05 * (zv / (1.0 + 0.5 * zv))
            return SimpleNamespace(per_capita={"cases": {"all": rate}}, meta={"age_shares": {"all": 1.0}})

    class _ToySpec:
        def __init__(self, raw, base_dir):
            self.raw = raw
            self.base = base_dir
            self._base = base_dir

        def __getitem__(self, k):
            return self.raw[k]

        def resolve(self, rel):
            return os.path.join(self._base, rel)

    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(42)
        n_units = 37
        true_beta = 1.25
        # Include low-count/near-zero units AND saturating high-z units!
        true_zs = {f"U{u:02d}": (0.04 if u == 0 else (7.5 if u == 1 else float(0.2 + 0.12 * u))) for u in range(n_units)}
        csv_p = os.path.join(td, "targets.csv")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["unit", "start", "stop", "package", "observed", "exposure"])
            for u in range(n_units):
                uid = f"U{u:02d}"
                zv = true_zs[uid]
                rate = true_beta * 0.05 * (zv / (1.0 + 0.5 * zv))
                for yr in range(3):
                    exp = 200.0 if u == 0 else 5000.0
                    obs = int(rng.poisson(max(rate * exp, 0.1)))
                    w.writerow([uid, 2020 + yr, 2021 + yr, "base", obs, exp])

        raw_spec = {
            "horizon": {"start": 2020, "stop": 2025},
            "objective": {"outcome": "cases"},
            "engine_parameters": {},
            "calibration": {
                "method": "posterior",
                "attribute": "intensity",
                "range": [0.01, 10.0],
                "scale": "linear",
                "parameters": ["beta"],
                "targets": {"csv": "targets.csv", "unit": "unit", "start": "start", "stop": "stop",
                            "package": "package", "observed": "observed", "exposure": "exposure"},
                "priors": {
                    "beta": {"dist": "uniform", "range": [0.4, 2.5], "source": "test"},
                    "intensity": {"dist": "loguniform", "range": [0.01, 10.0], "source": "test"},
                },
                "observation": {"model": "negbin", "dispersion": 20.0},
                "seed": 7,
            },
        }
        sp = _ToySpec(raw_spec, td)
        mdl = _ToyModel()
        ok(applies(sp, mdl), "FC1 applies() activates for 37-unit + 1-shared-param posterior panel")

        t0 = time.monotonic()
        fit1 = fit_posterior_panel(sp, mdl, seed=7)
        dt1 = time.monotonic() - t0
        draws_chk = C.draws(C.sample_of(fit1), 20, 0)
        prov_errs = C.check_provenance(C.sample_of(fit1), draws_chk)
        beta_hat = fit1["theta"]["beta"]
        ok(fit1["diagnostics"]["converged"] and dt1 < 60.0 and len(fit1["z"]) == 37
           and not prov_errs and 0.6 <= beta_hat <= 2.2,
           f"FC2 37-unit saturating+sparse panel (p=1, N=37) converged in {dt1:.2f}s (beta={beta_hat:.3f}, "
           f"ESS={fit1['diagnostics'].get('ess')}, evals={fit1['diagnostics'].get('n_unit_evals')}, prov_errs={len(prov_errs)})")

        # FC3: pure per-unit p=0 panel (37 units, 0 shared params) solves in <2s with exact ESS=4000
        raw_p0 = dict(raw_spec, calibration=dict(raw_spec["calibration"], parameters=[]))
        raw_p0["engine_parameters"] = {"beta": {"value": true_beta, "source": "fixed"}}
        sp0 = _ToySpec(raw_p0, td)
        mdl0 = _ToyModel()
        t0 = time.monotonic()
        fit0 = fit_posterior_panel(sp0, mdl0, seed=7)
        dt0 = time.monotonic() - t0
        mid_errs = [abs(fit0["z"][f"U{u:02d}"] - true_zs[f"U{u:02d}"]) / true_zs[f"U{u:02d}"] for u in range(2, 20)]
        ok(fit0["diagnostics"]["converged"] and dt0 < 5.0 and fit0["diagnostics"].get("ess") == 4000.0
           and float(np.median(mid_errs)) < 0.25,
           f"FC3 37-unit p=0 panel solved in {dt0:.2f}s with median rel error {np.median(mid_errs):.3f}")

        # FC4: small 2-unit panel (d=3 <= max_importance_params=4) does NOT hijack standard importance sampling
        csv_small = os.path.join(td, "small.csv")
        with open(csv_small, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["unit", "start", "stop", "package", "observed", "exposure"])
            for u in ("U00", "U01"):
                w.writerow([u, 2020, 2021, "base", 50, 1000.0])
        raw_sm = dict(raw_spec, calibration=dict(raw_spec["calibration"],
                                                 targets=dict(raw_spec["calibration"]["targets"], csv="small.csv")))
        ok(not applies(_ToySpec(raw_sm, td), _ToyModel()),
           "FC4 small panel (d<=4) leaves standard importance sampling untouched")

        # FC5 (PR 4): Pre-PSA calibration fit gate in toolkit/analysis/run.py refuses severe misfit before PSA
        from toolkit.analysis import run as ARUN
        from toolkit.spec import cea as CEASPEC
        with tempfile.TemporaryDirectory() as d_cg:
            raw_cg = CEASPEC.toy_cea_spec(d_cg, standalone=True)
            # Clean training targets give a well-identified MLE (x≈0), while holdout targets are 20x higher -> holdout WAPE > 0.90!
            with open(os.path.join(d_cg, "train_targets.csv"), "w", encoding="utf-8") as f:
                f.write("unit,start,stop,package,observed,exposure\n")
                f.write("u1,2026,2027,none,2400,10000\n")
                f.write("u1,2027,2028,none,2500,10000\n")
            with open(os.path.join(d_cg, "holdout_targets.csv"), "w", encoding="utf-8") as f:
                f.write("unit,start,stop,package,observed,exposure\n")
                f.write("u1,2028,2029,none,50000,10000\n")
                f.write("u1,2029,2030,none,52000,10000\n")
            raw_cg["horizon"] = {"start": 2026, "stop": 2030}
            raw_cg["calibration"] = {
                "method": "likelihood", "attribute": "x", "range": [-4.0, 4.0], "scale": "linear", "parameters": [],
                "targets": {"csv": "train_targets.csv", "holdout_csv": "holdout_targets.csv",
                            "unit": "unit", "start": "start", "stop": "stop",
                            "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases"},
            }
            raw_cg["uncertainty"] = {
                "draws": 200, "seed": 5, "sources": [{"kind": "calibration"}],
                "excluded": [
                    {"kind": "engine_parameters", "reason": "gate test"},
                    {"kind": "costs", "reason": "gate test"},
                    {"kind": "emulator", "reason": "direct"},
                    {"kind": "health_weights", "reason": "gate test"},
                    {"parameter": "synergy", "reason": "gate test"},
                ],
            }
            with open(os.path.join(d_cg, "decision_spec.yaml"), "w", encoding="utf-8") as f:
                import yaml as _yaml
                _yaml.safe_dump(raw_cg, f, sort_keys=False)
            cg_caught = ""
            try:
                ARUN.run(d_cg, "decision_spec.yaml", draws=200, unsigned=True, log=lambda *_: None)
            except C.CalibrationRefused as exc:
                cg_caught = str(exc)
            ok("calibration_poor_fit_pre_psa" in cg_caught
               and not os.path.exists(os.path.join(d_cg, "analysis", "uncertainty.yaml")),
               f"FC5 pre-PSA calibration fit gate fails fast before 200-draw PSA ({cg_caught[:120]})")

        # FC5b (PR 19 specificity): accurate 4-point low-slope holdout (WAPE ~0.10, pearson_r < -0.50) must NOT refuse
        with tempfile.TemporaryDirectory() as d_cgb:
            raw_cgb = CEASPEC.toy_cea_spec(d_cgb, standalone=True)
            with open(os.path.join(d_cgb, "train_targets.csv"), "w", encoding="utf-8") as f:
                f.write("unit,start,stop,package,observed,exposure\n")
                f.write("u1,2026,2027,none,2400,10000\n")
                f.write("u1,2027,2028,none,2450,10000\n")
            # Gently varying 4-point holdout within ~8% of constant prediction (~2425) -> WAPE ~0.08, negative r if pred drifts
            with open(os.path.join(d_cgb, "holdout_targets.csv"), "w", encoding="utf-8") as f:
                f.write("unit,start,stop,package,observed,exposure\n")
                f.write("u1,2028,2029,none,2600,10000\n")
                f.write("u1,2029,2030,none,2500,10000\n")
                f.write("u1,2030,2031,none,2350,10000\n")
                f.write("u1,2031,2032,none,2250,10000\n")
            raw_cgb["horizon"] = {"start": 2026, "stop": 2032}
            raw_cgb["calibration"] = {
                "method": "likelihood", "attribute": "x", "range": [-4.0, 4.0], "scale": "linear", "parameters": [],
                "targets": {"csv": "train_targets.csv", "holdout_csv": "holdout_targets.csv",
                            "unit": "unit", "start": "start", "stop": "stop",
                            "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases"},
            }
            raw_cgb["uncertainty"] = {
                "draws": 6, "seed": 5, "sources": [{"kind": "calibration"}],
                "excluded": [
                    {"kind": "engine_parameters", "reason": "gate test"},
                    {"kind": "costs", "reason": "gate test"},
                    {"kind": "emulator", "reason": "direct"},
                    {"kind": "health_weights", "reason": "gate test"},
                    {"parameter": "synergy", "reason": "gate test"},
                ],
            }
            with open(os.path.join(d_cgb, "decision_spec.yaml"), "w", encoding="utf-8") as f:
                import yaml as _yaml
                _yaml.safe_dump(raw_cgb, f, sort_keys=False)
            r_cgb = ARUN.run(d_cgb, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
            ok("uncertainty" in r_cgb and os.path.exists(os.path.join(d_cgb, "analysis", "uncertainty.yaml")),
               "FC5b pre-PSA gate specificity: accurate low-slope 4-point holdout (WAPE < 0.25) is not falsely refused")

        # FC6: batched run_many + parallel worker dispatch produces bit-for-bit identical posterior (p=2, N=6)
        from toolkit.engines.contract import UnitSpec

        class _BatchSatEngine:
            def parameters(self):
                return [
                    SimpleNamespace(name="beta", kind="calibrated", value=1.0, lo=0.3, hi=2.5),
                    SimpleNamespace(name="slope", kind="calibrated", value=0.05, lo=-0.2, hi=0.3),
                ]

            def run_many(self, cases, *, parallel: bool = True):
                out = []
                for th, u, _pk, hz, _sd in cases:
                    zv = max(float(u.attributes["intensity"]), 1e-9)
                    dt_y = float(hz.window[0]) - 2020.0
                    rate = float(th["beta"]) * math.exp(float(th["slope"]) * dt_y) * 0.04 * (zv / (1.0 + 0.5 * zv))
                    out.append(SimpleNamespace(per_capita={"cases": {"all": rate}}, meta={"age_shares": {"all": 1.0}}))
                return out

        class _BatchModel:
            def __init__(self):
                self.eng = _BatchSatEngine()
                self.pk = {"base": []}
                self.seed = 1
                self.runs = 0

            def unit_spec(self, u, z):
                return UnitSpec(u, {"intensity": float(z)})

            def run(self, theta, unit, z, package, horizon):
                return self.eng.run_many([(theta, self.unit_spec(unit, z), None, horizon, self.seed)])[0]

        class _BatchSpec(_ToySpec):
            def engine_package(self, _cs):
                return {}

        csv_p2 = os.path.join(td, "targets_p2.csv")
        rng_p2 = np.random.default_rng(19)
        with open(csv_p2, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["unit", "start", "stop", "package", "observed", "exposure"])
            for ui in range(6):
                uid = f"B{ui:02d}"
                zv = 0.4 + 0.5 * ui
                for yr in range(4):
                    rate = 1.2 * math.exp(0.08 * yr) * 0.04 * (zv / (1.0 + 0.5 * zv))
                    w.writerow([uid, 2020 + yr, 2021 + yr, "base", int(rng_p2.poisson(rate * 4000.0)), 4000.0])
        raw_p2 = {
            "horizon": {"start": 2020, "stop": 2025},
            "objective": {"outcome": "cases"},
            "engine_parameters": {},
            "calibration": {
                "method": "posterior", "attribute": "intensity", "range": [0.05, 8.0], "scale": "linear",
                "parameters": ["beta", "slope"],
                "targets": {"csv": "targets_p2.csv", "unit": "unit", "start": "start", "stop": "stop",
                            "package": "package", "observed": "observed", "exposure": "exposure"},
                "priors": {
                    "beta": {"dist": "uniform", "range": [0.4, 2.2], "source": "test"},
                    "slope": {"dist": "uniform", "range": [-0.15, 0.25], "source": "test"},
                    "intensity": {"dist": "loguniform", "range": [0.05, 8.0], "source": "test"},
                },
                "observation": {"model": "negbin", "dispersion": 25.0},
                "seed": 13,
            },
        }
        sp_p2 = _BatchSpec(raw_p2, td)
        prev_cw = os.environ.get("MA_CAL_WORKERS")
        try:
            os.environ["MA_CAL_WORKERS"] = "1"
            f_ser = fit_posterior_panel(sp_p2, _BatchModel(), seed=13)
            os.environ["MA_CAL_WORKERS"] = "4"
            f_par = fit_posterior_panel(sp_p2, _BatchModel(), seed=13)
        finally:
            if prev_cw is None:
                os.environ.pop("MA_CAL_WORKERS", None)
            else:
                os.environ["MA_CAL_WORKERS"] = prev_cw
        ok(f_ser["sample"]["sample_id"] == f_par["sample"]["sample_id"]
           and f_ser["theta"] == f_par["theta"] and f_ser["z"] == f_par["z"]
           and f_par["diagnostics"]["converged"]
           and float(f_par["diagnostics"].get("ess", 0.0)) >= float(C.thresholds()["ess_floor"]),
           f"FC6 batched run_many + parallel worker dispatch (p=2, N=6) is bit-for-bit deterministic and honors ess_floor "
           f"(id={f_par['sample']['sample_id'][:12]}, ESS={f_par['diagnostics'].get('ess')})")

        # FC7: p=1 continuous inverse-CDF draws + adaptive zoom yield >1000 distinct theta draws and theta_quadrature_ess >= 15
        n_uniq_th = len(set(round(float(r[0]), 9) for r in fit1["sample"]["rows"]))
        ok(n_uniq_th > 1000 and float(fit1["diagnostics"].get("theta_quadrature_ess", 0.0)) >= 15.0
           and fit1["diagnostics"].get("theta_sampling") == "continuous_inverse_cdf",
           f"FC7 p=1 draws theta continuously via inverse-CDF with adequate grid resolution "
           f"(unique={n_uniq_th}, q_ess={fit1['diagnostics'].get('theta_quadrature_ess')}, zooms={fit1['diagnostics'].get('theta_zoom_rounds')})")

        # FC8: _classify_from_fisher enforces calibration.classify() contract (on_ridge/unidentified -> prior_dominated)
        P8 = C.Problem(
            ["a", "b", "c"],
            {nm: C.Prior.from_decl(nm, {"dist": "uniform", "range": [0.0, 1.0], "source": "t"}) for nm in ("a", "b", "c")},
            lambda X: (np.zeros(len(X["a"])), {}),
        )
        # a & b on exact sum ridge (rank-1 Fisher [[100,100],[100,100]]), c unidentified (0)
        F8 = np.array([[100.0, 100.0, 0.0], [100.0, 100.0, 0.0], [0.0, 0.0, 0.0]], float)
        rows8 = np.column_stack([
            np.linspace(0.45, 0.55, 400),
            np.linspace(0.55, 0.45, 400),
            np.linspace(0.05, 0.95, 400),
        ])
        cls8 = _classify_from_fisher(P8, rows8, F8, x_hat={"a": 0.5, "b": 0.5, "c": 0.5})
        ok(cls8["likelihood_classes"]["a"] == "on_ridge" and cls8["likelihood_classes"]["b"] == "on_ridge"
           and cls8["likelihood_classes"]["c"] == "unidentified"
           and all(cls8["classes"][k] == "prior_dominated" for k in ("a", "b", "c")),
           f"FC8 _classify_from_fisher maps on_ridge and unidentified to prior_dominated ({cls8['likelihood_classes']} -> {cls8['classes']})")

        # FC9: remote Coiled super-batch path (when MA_COMPUTE_SCHEDULER is set) matches local fit bit-for-bit
        # across both p=2 (hinted IS + unhinted scan/L-BFGS/Hessian) and p=1 (two-pass coarse+fine quadrature)
        from toolkit.analysis import mode_start as _MS
        raw_p1 = dict(raw_p2, engine_parameters={"slope": {"value": 0.08, "source": "fixed"}},
                      calibration=dict(raw_p2["calibration"], parameters=["beta"]))
        sp_p1 = _BatchSpec(raw_p1, td)
        f_p1_ser = fit_posterior_panel(sp_p1, _BatchModel(), seed=13)
        rem_calls: list[int] = []
        rem_p1_calls: list[int] = []
        orig_rmp = _MS._run_many_parallel

        def _make_fake_rmp(sink: list[int]):
            def _fake_remote_rmp(eng, cases, *, parallel=True, run_dir=None, eng_spec=None, min_remote_cases=256):
                if parallel and run_dir and os.environ.get("MA_COMPUTE_SCHEDULER") and len(cases) >= min_remote_cases:
                    sink.append(len(cases))
                return eng.run_many(cases, parallel=False)
            return _fake_remote_rmp

        prev_sched = os.environ.get("MA_COMPUTE_SCHEDULER")
        try:
            os.environ["MA_COMPUTE_SCHEDULER"] = "tcp://127.0.0.1:8786"
            _MS._run_many_parallel = _make_fake_rmp(rem_calls)
            f_rem = fit_posterior_panel(sp_p2, _BatchModel(), seed=13)
            _MS._run_many_parallel = _make_fake_rmp(rem_p1_calls)
            f_p1_rem = fit_posterior_panel(sp_p1, _BatchModel(), seed=13)
        finally:
            _MS._run_many_parallel = orig_rmp
            if prev_sched is None:
                os.environ.pop("MA_COMPUTE_SCHEDULER", None)
            else:
                os.environ["MA_COMPUTE_SCHEDULER"] = prev_sched
        ok(bool(rem_calls) and max(rem_calls) >= 200 and bool(rem_p1_calls) and max(rem_p1_calls) >= 200
           and f_rem["sample"]["sample_id"] == f_ser["sample"]["sample_id"]
           and f_rem["theta"] == f_ser["theta"] and f_rem["z"] == f_ser["z"]
           and f_p1_rem["sample"]["sample_id"] == f_p1_ser["sample"]["sample_id"]
           and f_p1_rem["theta"] == f_p1_ser["theta"] and f_p1_rem["z"] == f_p1_ser["z"],
           f"FC9 super-batched remote calibration dispatch matches local fit bit-for-bit "
           f"(p2={rem_calls[:4]}, p1={rem_p1_calls[:4]})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    print(__doc__)
