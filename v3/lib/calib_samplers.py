"""Noisy-likelihood & cliff-tolerant Bayesian calibration samplers (pure NumPy/SciPy).

Provides two domain-agnostic calibration primitives that avoid global importance-weight collapse
(`ESS -> 1`, `pareto_k > 1`) on higher-dimensional, noisy stochastic, or hard-cliff posteriors:
  - `waste_free_smc_mcmc`: Multi-cloud Waste-Free Tempered SMC (Dau & Chopin, JRSS-B 2022)
    followed by strictly independent multi-cloud local MCMC (complementary-half DE-MC + shrunk Cov-RW).
    Targets the exact posterior for deterministic, fixed-CRN, or unbiased non-negative likelihood
    estimators (pseudo-marginal MH; Andrieu & Roberts 2009). Note: arbitrary unbiased log-likelihood
    noise (e.g., fresh-seed CRPS/BSL without fixed CRN) induces a variance-shifted pseudo-marginal target.
  - `surrogate_smc_calib`: Waste-Free Tempered SMC basin mapping + active-refined noise-aware
    Matérn-5/2 GP surrogate (pessimistic constant mean + basin-scaled Nadaraya-Watson cliff classifier)
    + independent-ensemble in-RAM MCMC + simulator fidelity audit (`surrogate_audit`).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy import special, stats
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

if TYPE_CHECKING:
    from v3.lib.calib import PriorSpec


def _solve_next_beta(ll: np.ndarray, beta_cur: float, target_ess: float) -> float:
    """Bisect d_beta in [0, 1 - beta_cur] so incremental Kish ESS meets reachable target_ess."""
    from v3.lib.calib import _tempered_ess

    rem = 1.0 - float(beta_cur)
    if rem <= 1e-12:
        return 1.0
    n_fin = int(np.sum(np.isfinite(ll)))
    if n_fin < 2:
        return min(1.0, float(beta_cur) + rem)
    eff_target = min(float(target_ess), 0.90 * float(n_fin))
    ess_full, _ = _tempered_ess(ll, rem)
    if ess_full >= eff_target:
        return 1.0
    lo, hi = 0.0, rem
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        ess_m, _ = _tempered_ess(ll, mid)
        if ess_m >= eff_target:
            lo = mid
        else:
            hi = mid
    return min(1.0, float(beta_cur) + max(lo, min(rem, 1e-12)))


def _systematic_resample(
    w: np.ndarray,
    n_out: int,
    rng: np.random.Generator,
    *,
    permute: bool = True,
) -> np.ndarray:
    """Low-variance systematic resampling with random pre-permutation to prevent trajectory aliasing."""
    n_in = len(w)
    if n_in == 0:
        raise ValueError("Cannot resample from empty weight array")
    w_arr = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        return rng.integers(0, n_in, size=n_out)
    if permute and n_in > 1:
        perm = rng.permutation(n_in)
        w_ord = w_arr[perm]
    else:
        perm = None
        w_ord = w_arr
    cdf = np.cumsum(w_ord / w_sum)
    cdf[-1] = 1.0
    u = (rng.random() + np.arange(n_out, dtype=float)) / float(n_out)
    pick = np.minimum(np.searchsorted(cdf, u, side="right"), n_in - 1)
    return perm[pick] if perm is not None else pick


def _cloud_chol(Zc: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shrunk, regularized empirical covariance and lower Cholesky factor in unconstrained z-space."""
    from v3.lib.calib import _regularize_cov, _shrink_cov

    n, d = Zc.shape
    if n == 0:
        eye = np.eye(d, dtype=float)
        return np.zeros(d, dtype=float), eye, eye
    if w is not None:
        w_clean = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        w_sum = float(np.sum(w_clean))
    else:
        w_clean, w_sum = None, 0.0
    if w_clean is not None and w_sum > 0.0:
        wn = w_clean / w_sum
        mu = np.sum(Zc * wn[:, None], axis=0)
        diff = Zc - mu
        neff = 1.0 / max(float(np.sum(wn * wn)), 1e-12)
        cov = (diff.T * wn) @ diff
        cov = _shrink_cov(np.atleast_2d(cov), max(neff, 2.0))
    else:
        mu = np.mean(Zc, axis=0)
        cov = np.cov(Zc, rowvar=False) if n > 2 else np.eye(d, dtype=float)
        cov = _shrink_cov(np.atleast_2d(cov), float(max(n, 2)))
    cov = _regularize_cov(cov, min_eig_floor=1e-6, rel_eig_floor=0.005)
    return mu, cov, np.linalg.cholesky(cov)


def _eval_logpost_tempered(Z: np.ndarray, ll: np.ndarray, beta: float) -> np.ndarray:
    """Compute tempered log-posterior strictly without 0 * -inf or NaN arithmetic warnings."""
    from v3.lib.calib import _std_norm_logpdf_sum

    out = np.full(len(ll), -np.inf, dtype=float)
    fin_z = np.all(np.isfinite(Z), axis=1)
    fin = fin_z & np.isfinite(ll)
    if np.any(fin):
        lp_z = _std_norm_logpdf_sum(Z[fin])
        val = lp_z + (float(beta) * ll[fin] if beta != 0.0 else 0.0)
        out[fin] = np.where(np.isfinite(val), val, -np.inf)
    return out


def _mh_accept(lp_old: np.ndarray, lp_new: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indexed Metropolis-Hastings acceptance check free of -inf - (-inf) invalid warnings."""
    n = len(lp_new)
    ok = np.zeros(n, dtype=bool)
    fin_new = np.isfinite(lp_new)
    if not np.any(fin_new):
        return ok
    fin_old = np.isfinite(lp_old)
    # Any finite proposal from a -inf/non-finite state is accepted unconditionally
    from_bad = fin_new & (~fin_old)
    if np.any(from_bad):
        ok[from_bad] = True
    both_fin = fin_new & fin_old
    if np.any(both_fin):
        diff = lp_new[both_fin] - lp_old[both_fin]
        u = rng.random(int(np.sum(both_fin)))
        ok[both_fin] = (diff >= 0.0) | (np.log(np.maximum(u, 1e-300)) < diff)
    return ok


def _rank_normalize_2d(x_2d: np.ndarray) -> np.ndarray:
    """Blom rank-normalization (Vehtari et al. 2021 Eq. 14) on a (M, N) chain matrix."""
    flat = x_2d.ravel()
    n_tot = flat.size
    ranks = stats.rankdata(flat, method="average")
    u = np.clip((ranks - 0.375) / (float(n_tot) + 0.25), 1e-12, 1.0 - 1e-12)
    return special.ndtri(u).reshape(x_2d.shape)


def _classical_split_rhat_1d(split_2d: np.ndarray) -> float:
    """Classical split-Rhat on an already-split (2M, n) matrix."""
    m, n = split_2d.shape
    if m < 2 or n < 4:
        return float("nan")
    c_means = np.mean(split_2d, axis=1)
    c_vars = np.var(split_2d, axis=1, ddof=1)
    W = float(np.mean(c_vars))
    B = float(n) * float(np.var(c_means, ddof=1))
    if W <= 1e-24:
        return float("inf")
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return math.sqrt(max(var_hat, 0.0) / W)


def _vehtari_split_rhat_per_param(chains: np.ndarray) -> np.ndarray:
    """Vehtari et al. (2021) rank-normalized & folded split-Rhat on (M, S, D) chain array.

    Requires S >= 8 (at least 4 sweeps per split half). Frozen/constant chains return +inf.
    """
    M, S, D = chains.shape
    half = S // 2
    if M < 1 or half < 4:
        return np.full(D, float("nan"), dtype=float)
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    rhat = np.empty(D, dtype=float)
    for j in range(D):
        x = split[:, :, j]
        if not np.all(np.isfinite(x)):
            rhat[j] = float("nan")
            continue
        # Detect pinned or frozen chains BEFORE rank-normalization
        raw_w = float(np.mean(np.var(x, axis=1, ddof=1)))
        if raw_w <= 1e-24:
            rhat[j] = float("inf")
            continue
        r_bulk = _classical_split_rhat_1d(_rank_normalize_2d(x))
        folded = np.abs(x - float(np.median(x)))
        r_fold = _classical_split_rhat_1d(_rank_normalize_2d(folded))
        rhat[j] = max(r_bulk, r_fold)
    return rhat


def _split_chain_ess_raw_1d(z: np.ndarray, n_fft: int) -> float:
    """Split-chain FFT biased autocovariance + Geyer IPS/IMS ESS on a (2M, n_sp) finite matrix."""
    m_sp, n_sp = z.shape
    c_means = np.mean(z, axis=1, keepdims=True)
    W = float(np.mean(np.var(z, axis=1, ddof=1)))
    if W <= 1e-24 or not math.isfinite(W):
        return 0.0
    B = float(n_sp) * float(np.var(c_means[:, 0], ddof=1)) if m_sp > 1 else 0.0
    var_hat = ((n_sp - 1.0) / n_sp) * W + (B / n_sp if m_sp > 1 else 0.0)
    if var_hat <= 1e-24 or not math.isfinite(var_hat):
        return 0.0
    # Biased 1/n_sp FFT autocovariance (positive semi-definite; Vehtari et al. 2021 Section 3.2)
    zc = z - c_means
    f = np.fft.rfft(zc, n=n_fft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :n_sp] / float(n_sp)
    mean_acov = np.mean(acov, axis=0)  # shape (n_sp,)
    # Combine within/between chain variance: rho_t = 1 - (W - mean_acov[t]) / var_hat
    rho = 1.0 - (W - mean_acov) / var_hat
    rho[0] = 1.0
    # Geyer initial positive + initial monotone sequence starting at P_0 = rho_0 + rho_1
    max_pairs = n_sp // 2
    p_sum = 0.0
    prev_p = float("inf")
    for k in range(max_pairs):
        t0 = 2 * k
        t1 = t0 + 1
        if t1 >= n_sp:
            break
        pk = float(rho[t0] + rho[t1])
        if pk <= 0.0:
            break
        pk = min(pk, prev_p)
        prev_p = pk
        p_sum += pk
    tau = max(1.0 / float(m_sp), -1.0 + 2.0 * p_sum)
    return float(np.clip((float(m_sp * n_sp)) / max(tau, 1e-12), 0.0, float(m_sp * n_sp)))


def _vehtari_bulk_ess_chains(chains: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Vehtari et al. (2021) split rank-normalized bulk ESS via FFT biased autocovariance + Geyer IPS/IMS.

    Requires S >= 8 (at least 4 sweeps per split half). Frozen/constant chains return 0.0.
    """
    M, S, D = chains.shape
    half = S // 2
    if M < 1 or half < 4:
        vals = np.zeros(D, dtype=float)
        return vals, 0.0, 0.0
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    n_sp = split.shape[1]
    n_fft = 1 << (2 * n_sp - 1).bit_length()
    ess_d = np.empty(D, dtype=float)
    for j in range(D):
        x_raw = split[:, :, j]
        if not np.all(np.isfinite(x_raw)):
            ess_d[j] = 0.0
            continue
        if float(np.mean(np.var(x_raw, axis=1, ddof=1))) <= 1e-24:
            ess_d[j] = 0.0
            continue
        ess_d[j] = _split_chain_ess_raw_1d(_rank_normalize_2d(x_raw), n_fft)
    return ess_d, (float(np.min(ess_d)) if D else 0.0), (float(np.median(ess_d)) if D else 0.0)


def _vehtari_raw_ess_chains(chains: np.ndarray) -> np.ndarray:
    """Split-chain FFT raw-scale ESS on parameter-scale trajectories for accurate mean MCSE."""
    M, S, D = chains.shape
    half = S // 2
    if M < 1 or half < 4:
        return np.zeros(D, dtype=float)
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    n_sp = split.shape[1]
    n_fft = 1 << (2 * n_sp - 1).bit_length()
    ess_d = np.empty(D, dtype=float)
    for j in range(D):
        x_raw = split[:, :, j]
        if not np.all(np.isfinite(x_raw)) or float(np.mean(np.var(x_raw, axis=1, ddof=1))) <= 1e-24:
            ess_d[j] = 0.0
            continue
        ess_d[j] = _split_chain_ess_raw_1d(x_raw, n_fft)
    return ess_d


def _vehtari_tail_ess_chains(chains: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Vehtari et al. (2021 Eq. 15) split tail ESS: min(ESS(I(x <= q05)), ESS(I(x >= q95))).

    Symmetric under sign reflection (X -> -X) even with boundary ties. Requires S >= 8.
    """
    M, S, D = chains.shape
    half = S // 2
    if M < 1 or half < 4:
        vals = np.zeros(D, dtype=float)
        return vals, 0.0, 0.0
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    n_sp = split.shape[1]
    n_fft = 1 << (2 * n_sp - 1).bit_length()
    tess_d = np.empty(D, dtype=float)
    for j in range(D):
        x_raw = split[:, :, j]
        if not np.all(np.isfinite(x_raw)):
            tess_d[j] = 0.0
            continue
        if float(np.mean(np.var(x_raw, axis=1, ddof=1))) <= 1e-24:
            tess_d[j] = 0.0
            continue
        q05 = float(np.quantile(x_raw, 0.05))
        q95 = float(np.quantile(x_raw, 0.95))
        e_lo = _split_chain_ess_raw_1d((x_raw <= q05).astype(float), n_fft)
        e_hi = _split_chain_ess_raw_1d((x_raw >= q95).astype(float), n_fft)
        tess_d[j] = min(e_lo, e_hi)
    return tess_d, (float(np.min(tess_d)) if D else 0.0), (float(np.median(tess_d)) if D else 0.0)


def _compute_chain_loglik_agreement(
    ll_chains: np.ndarray,
    chains_all: np.ndarray | None = None,
    *,
    group_size: int | None = None,
    max_rows: int = 64,
    density_kind: str = "exact_loglik",
) -> list[dict[str, Any]]:
    """Per-chain mean log-likelihood agreement and frozen/non-finite chain detector (camdl-scope diagnostic).

    Flags any chain whose parameter trajectory is frozen (zero range across sweeps), contains any
    non-finite stationary likelihood draw, or deviates from other chains by |z| > 3.0.
    """
    ll_arr = np.asarray(ll_chains, dtype=float)
    if ll_arr.ndim != 2 or ll_arr.shape[0] == 0 or ll_arr.shape[1] == 0:
        return []
    M, S = ll_arr.shape
    means: list[float | None] = []
    sds: list[float | None] = []
    n_fins: list[int] = []
    n_invs: list[int] = []
    frozens: list[bool] = []
    for i in range(M):
        row = ll_arr[i]
        fin = row[np.isfinite(row)]
        n_f = int(fin.size)
        n_fins.append(n_f)
        n_invs.append(int(S - n_f))
        if n_f == 0:
            means.append(None)
            sds.append(None)
            frozens.append(True)
            continue
        means.append(float(np.mean(fin)))
        sds.append(float(np.std(fin, ddof=1)) if n_f > 1 else 0.0)
        is_frz = False
        if chains_all is not None and i < chains_all.shape[0] and chains_all.shape[1] >= 4:
            ch_i = chains_all[i]
            if (not np.all(np.isfinite(ch_i))) or bool(np.all(np.ptp(ch_i, axis=0) <= 1e-12)):
                is_frz = True
        elif n_f >= 4 and float(np.ptp(fin)) <= 1e-12:
            is_frz = True
        frozens.append(is_frz)

    pos_sds = [s for s in sds if s is not None and math.isfinite(s) and s > 0.0]
    pool_within_sd = float(np.median(pos_sds)) if pos_sds else 1.0
    rows: list[dict[str, Any]] = []
    for i in range(M):
        grp = int(i // group_size) if (group_size is not None and group_size > 0) else 0
        mi = means[i]
        sdi = sds[i]
        frz = frozens[i]
        n_inv = n_invs[i]
        if mi is None:
            rows.append({
                "chain": i,
                "group": grp,
                "n_draws": 0,
                "n_invalid": n_inv,
                "density_kind": density_kind,
                "mean_ll": None,
                "sd_ll": None,
                "delta_ll": None,
                "z_score": None,
                "frozen": True,
                "flagged": True,
            })
            continue
        others = [means[k] for k in range(M) if k != i and means[k] is not None]
        if others:
            ref_med = float(np.median(others))
            delta = mi - ref_med
            other_mad = (
                1.4826 * float(np.median(np.abs(np.asarray(others, dtype=float) - ref_med)))
                if len(others) >= 2
                else 0.0
            )
            se_floor = pool_within_sd / math.sqrt(max(1.0, min(float(n_fins[i]), 64.0) / 4.0))
            scale = max(other_mad, se_floor, 1e-6)
            z_val = delta / scale
        else:
            delta = 0.0
            z_val = 0.0
        flagged = bool(frz or n_inv > 0 or (math.isfinite(z_val) and abs(z_val) > 3.0))
        rows.append({
            "chain": i,
            "group": grp,
            "n_draws": n_fins[i],
            "n_invalid": n_inv,
            "density_kind": density_kind,
            "mean_ll": round(mi, 3),
            "sd_ll": round(sdi, 3) if sdi is not None else None,
            "delta_ll": round(delta, 3),
            "z_score": round(z_val, 2) if math.isfinite(z_val) else None,
            "frozen": frz,
            "flagged": flagged,
        })
    if len(rows) > max_rows:
        flagged_rows = [r for r in rows if r["flagged"]]
        ok_rows = [r for r in rows if not r["flagged"]]
        keep_f = flagged_rows[:max_rows]
        rem = max_rows - len(keep_f)
        if rem > 0 and ok_rows:
            step = max(1, len(ok_rows) // rem)
            keep_ok = ok_rows[::step][:rem]
        else:
            keep_ok = []
        rows = sorted(keep_f + keep_ok, key=lambda r: int(r["chain"]))
    return rows


def _conservative_rhat_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise conservative max of two R-hat vectors preserving +inf and NaN."""
    out = np.empty_like(a, dtype=float)
    for j in range(len(a)):
        va, vb = float(a[j]), float(b[j])
        if math.isinf(va) and va > 0.0 or (math.isinf(vb) and vb > 0.0):
            out[j] = float("inf")
        elif math.isnan(va) or math.isnan(vb):
            out[j] = float("nan")
        else:
            out[j] = max(va, vb)
    return out


def _reduce_rhat_max(vec: np.ndarray) -> float:
    """Scalar max of per-parameter R-hat vector preserving +inf before falling back to NaN."""
    if np.any(np.isposinf(vec)):
        return float("inf")
    if np.any(np.isnan(vec)):
        return float("nan")
    fin = vec[np.isfinite(vec)]
    return round(float(np.max(fin)), 4) if fin.size else float("nan")


def _cho_factor_safe(K: np.ndarray, *, base_jitter: float = 1e-5) -> tuple[tuple[np.ndarray, bool], bool]:
    """Cholesky factorization with escalating diagonal jitter; returns ((factor, lower), degraded)."""
    n = K.shape[0]
    diag_idx = np.diag_indices(n)
    jitter = float(base_jitter)
    for _ in range(7):
        K_try = K.copy()
        K_try[diag_idx] += jitter
        try:
            return cho_factor(K_try, lower=True, check_finite=False), False
        except np.linalg.LinAlgError:
            jitter *= 10.0
    diag_vals = np.diag(K)
    fin_d = diag_vals[np.isfinite(diag_vals) & (diag_vals > 0.0)]
    scale = float(np.mean(fin_d)) if fin_d.size else 1.0
    if not (math.isfinite(scale) and scale > 0.0):
        scale = 1.0
    K_fb = np.eye(n, dtype=float) * scale
    return cho_factor(K_fb, lower=True, check_finite=False), True


class _Matern52GP:
    """Pure-NumPy/SciPy Matérn-5/2 GP with pessimistic constant mean and fitted noise nugget."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        y_floor: float | None = None,
        noise_sd_init: float = 1.5,
        max_fit_n: int = 950,
        priority_mask: np.ndarray | None = None,
        basin_mask: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        g = rng if rng is not None else np.random.default_rng(0)
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        n_in = len(X_arr)
        if n_in > max_fit_n:
            # Unbiased subsampling independent of noisy y (avoids Winner's Curse upward bias):
            # retain priority (active-wave) points first, then stratified uniform basin + ring points.
            chosen: list[np.ndarray] = []
            used = np.zeros(n_in, dtype=bool)
            rem_slots = int(max_fit_n)
            if priority_mask is not None:
                p_idx = np.flatnonzero(np.asarray(priority_mask, dtype=bool))
                cap_p = min(len(p_idx), max_fit_n // 2)
                if cap_p > 0:
                    pick_p = g.choice(p_idx, size=cap_p, replace=False) if cap_p < len(p_idx) else p_idx
                    chosen.append(pick_p)
                    used[pick_p] = True
                    rem_slots -= len(pick_p)
            if rem_slots > 0 and basin_mask is not None:
                b_m = np.asarray(basin_mask, dtype=bool)
                b_idx = np.flatnonzero(b_m & (~used))
                r_idx = np.flatnonzero((~b_m) & (~used))
                n_ring = min(len(r_idx), max(rem_slots // 4, 0))
                n_bas = min(len(b_idx), rem_slots - n_ring)
                n_ring = min(len(r_idx), rem_slots - n_bas)
                if n_bas > 0:
                    chosen.append(g.choice(b_idx, size=n_bas, replace=False) if n_bas < len(b_idx) else b_idx)
                if n_ring > 0:
                    chosen.append(g.choice(r_idx, size=n_ring, replace=False) if n_ring < len(r_idx) else r_idx)
            elif rem_slots > 0:
                rest = np.flatnonzero(~used)
                n_take = min(len(rest), rem_slots)
                if n_take > 0:
                    chosen.append(g.choice(rest, size=n_take, replace=False) if n_take < len(rest) else rest)
            keep = np.concatenate(chosen) if chosen else g.choice(n_in, size=max_fit_n, replace=False)
            X_arr, y_arr = X_arr[keep], y_arr[keep]

        self.X = X_arr
        self.y = y_arr
        self.n, self.d = self.X.shape
        self.x_mu = np.mean(self.X, axis=0)
        self.x_sd = np.maximum(np.std(self.X, axis=0), 1e-3)
        self.Xs = (self.X - self.x_mu) / self.x_sd
        # Pessimistic constant mean ensures GP never extrapolates optimistically outside observed support
        p05 = float(np.percentile(self.y, 5))
        self.y_shift = min(p05, float(y_floor)) if y_floor is not None else p05
        raw_std = float(np.std(self.y))
        self._is_constant = (self.n < 3) or (raw_std < 1e-7)
        self.y_scale = max(raw_std, 1.0)
        self.resid = (self.y - self.y_shift) / self.y_scale
        self.chol_degraded = False

        if self._is_constant:
            self.ls = max(math.sqrt(self.d), 1.0)
            self.sf = 0.0
            self.sn = 0.0
            self.chol = cho_factor(np.eye(max(self.n, 1), dtype=float), lower=True, check_finite=False)
            self.alpha = np.zeros(self.n, dtype=float)
            self.train_sd_ref = 0.0
            return

        r_sd = max(float(np.std(self.resid)), 0.1)
        n_init = float(np.clip(noise_sd_init / self.y_scale, 0.03, 2.0 * r_sd))
        sq = np.sum(self.Xs * self.Xs, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (self.Xs @ self.Xs.T), 0.0)
        D = np.sqrt(D2)
        s5_base = math.sqrt(5.0) * D
        d2_53 = (5.0 / 3.0) * D2
        diag_idx = np.diag_indices(self.n)

        def _nll(hp: np.ndarray) -> float:
            ls, sf, sn = math.exp(float(hp[0])), math.exp(float(hp[1])), math.exp(float(hp[2]))
            inv_ls = 1.0 / ls
            s5 = s5_base * inv_ls
            K = (sf * sf) * (1.0 + s5 + d2_53 * (inv_ls * inv_ls)) * np.exp(-s5)
            K[diag_idx] += sn * sn + 1e-5
            try:
                c, low = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve((c, low), self.resid, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
            val = 0.5 * (float(self.resid @ alpha) + logdet)
            return val if math.isfinite(val) else 1e12

        opt = minimize(
            _nll,
            np.array([math.log(max(math.sqrt(self.d) * 0.7, 1.0)), math.log(r_sd), math.log(n_init)]),
            bounds=[(math.log(0.25), math.log(30.0)), (math.log(0.02), math.log(10.0)), (math.log(0.02), math.log(5.0))],
            method="L-BFGS-B",
            options={"maxiter": 25},
        )
        self.ls = math.exp(float(opt.x[0]))
        self.sf = math.exp(float(opt.x[1]))
        self.sn = math.exp(float(opt.x[2]))
        inv_ls = 1.0 / self.ls
        s5 = s5_base * inv_ls
        K = (self.sf * self.sf) * (1.0 + s5 + d2_53 * (inv_ls * inv_ls)) * np.exp(-s5)
        K[diag_idx] += self.sn * self.sn
        self.chol, self.chol_degraded = _cho_factor_safe(K, base_jitter=1e-5)
        self.alpha = cho_solve(self.chol, self.resid, check_finite=False)
        # Reference interior GP predictive SD so hinged variance penalties do not shrink interior CIs
        _, sd_tr = self.predict(self.X, return_sd=True)
        self.train_sd_ref = float(np.percentile(sd_tr, 75)) if sd_tr.size else 0.0

    def loo_rmse(self) -> float:
        """Exact closed-form Leave-One-Out GP predictive RMSE (Rasmussen & Williams Eq. 5.12)."""
        if self._is_constant or self.n < 2:
            return 0.0
        K_inv = cho_solve(self.chol, np.eye(self.n, dtype=float), check_finite=False)
        loo_err_n = self.alpha / np.maximum(np.diag(K_inv), 1e-12)
        return float(self.y_scale * np.sqrt(np.mean(loo_err_n * loo_err_n)))

    def predict(self, Z: np.ndarray, *, return_sd: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr[None, :]
        if self._is_constant:
            mean = np.full(Z_arr.shape[0], self.y_shift, dtype=float)
            return (mean, np.zeros(Z_arr.shape[0], dtype=float)) if return_sd else mean
        Zs = (Z_arr - self.x_mu) / self.x_sd
        sq_z = np.sum(Zs * Zs, axis=1)
        sq_x = np.sum(self.Xs * self.Xs, axis=1)
        D2 = np.maximum(sq_z[:, None] + sq_x[None, :] - 2.0 * (Zs @ self.Xs.T), 0.0)
        r = np.sqrt(D2) / self.ls
        s5 = math.sqrt(5.0) * r
        Ks = (self.sf * self.sf) * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
        mean = self.y_shift + self.y_scale * (Ks @ self.alpha)
        if not return_sd:
            return mean
        # Single lower-triangular solve: v = L^{-1} Ks^T -> var = sf^2 - ||v||^2 (2x faster, exact >= 0)
        V = solve_triangular(self.chol[0], Ks.T, lower=True, check_finite=False)
        var_n = np.maximum((self.sf * self.sf) - np.sum(V * V, axis=0), 0.0)
        return mean, self.y_scale * np.sqrt(var_n)


class _CliffClassifier:
    """Basin-scaled, base-rate-corrected Nadaraya-Watson admissibility classifier P(valid | z).

    Bounded strictly in [p_far, 1.0] (zero Gibbs overshoot), reverts pessimistically to p_far
    outside observed valid support, and uses local kNN adaptive bandwidth in basin coordinates.
    """

    def __init__(
        self,
        Z_all: np.ndarray,
        is_valid: np.ndarray,
        *,
        center: np.ndarray,
        scale: np.ndarray,
        max_n: int = 1200,
        p_far: float = 1e-6,
        rng: np.random.Generator | None = None,
    ) -> None:
        val_mask = np.asarray(is_valid, dtype=bool)
        self.has_cliffs = bool(np.any(~val_mask) and np.any(val_mask))
        self.p_far = float(p_far)
        if not self.has_cliffs:
            return
        g = rng if rng is not None else np.random.default_rng(0)
        Z_arr = np.asarray(Z_all, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr[:, None]
        bad_idx = np.flatnonzero(~val_mask)
        good_idx = np.flatnonzero(val_mask)
        n_bad_tot, n_good_tot = len(bad_idx), len(good_idx)

        if len(Z_arr) > max_n:
            n_bad_keep = min(n_bad_tot, max_n // 2)
            n_good_keep = min(n_good_tot, max_n - n_bad_keep)
            pick_bad = g.choice(bad_idx, size=n_bad_keep, replace=False) if n_bad_keep < n_bad_tot else bad_idx
            pick_good = g.choice(good_idx, size=n_good_keep, replace=False) if n_good_keep < n_good_tot else good_idx
            keep = np.concatenate([pick_bad, pick_good])
            Z_arr, val_mask = Z_arr[keep], val_mask[keep]
            # Base-rate correction weights so stratified subsampling does not distort class odds
            w_bad = float(n_bad_tot) / float(max(n_bad_keep, 1))
            w_good = float(n_good_tot) / float(max(n_good_keep, 1))
        else:
            w_bad = 1.0
            w_good = 1.0

        self.mu = np.asarray(center, dtype=float)
        self.sd = np.maximum(np.asarray(scale, dtype=float), 1e-3)
        self.Zs = (Z_arr - self.mu) / self.sd
        self.w_valid = np.where(val_mask, w_good, 0.0)
        self.w_total = np.where(val_mask, w_good, w_bad)

        # Adaptive local bandwidth from median k-nearest-neighbor distance in basin coordinates
        n_s = len(self.Zs)
        sub_n = min(n_s, 300)
        sub_idx = g.choice(n_s, size=sub_n, replace=False) if sub_n < n_s else np.arange(n_s)
        Z_sub = self.Zs[sub_idx]
        sq_sub = np.sum(Z_sub * Z_sub, axis=1)
        D2_sub = np.maximum(sq_sub[:, None] + sq_sub[None, :] - 2.0 * (Z_sub @ Z_sub.T), 0.0)
        k_nn = min(max(3, int(round(math.sqrt(sub_n) * 0.5))), max(sub_n - 1, 1))
        kth_d2 = np.partition(D2_sub, k_nn, axis=1)[:, k_nn]
        med_d = float(np.median(np.sqrt(np.maximum(kth_d2, 1e-8))))
        self.ls = float(np.clip(0.55 * med_d, 0.12, 3.0))
        self.prior_mass = 1e-3 * float(np.mean(self.w_total))

    def log_valid_prob(self, Z: np.ndarray) -> np.ndarray:
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr[None, :]
        if not self.has_cliffs:
            return np.zeros(Z_arr.shape[0], dtype=float)
        Zs = (Z_arr - self.mu) / self.sd
        sq_z = np.sum(Zs * Zs, axis=1)
        sq_x = np.sum(self.Zs * self.Zs, axis=1)
        D2 = np.maximum(sq_z[:, None] + sq_x[None, :] - 2.0 * (Zs @ self.Zs.T), 0.0)
        # Shifted log-domain evaluation avoids underflow while letting far-field points revert to p_far
        inv_2ls2 = 0.5 / (self.ls * self.ls)
        log_k = -inv_2ls2 * D2
        m = np.max(log_k, axis=1)
        # Keep true scale relative to exp(0) so points very far from all training data decay to prior_mass
        scale_shift = np.maximum(m, -40.0)
        K_s = np.exp(log_k - scale_shift[:, None])
        prior_s = self.prior_mass * np.exp(-scale_shift)
        num = K_s @ self.w_valid + prior_s * self.p_far
        den = K_s @ self.w_total + prior_s
        p = np.clip(num / np.maximum(den, 1e-300), self.p_far, 1.0)
        # Smooth strong barrier below p = 0.5 shuts down cliff/support leakage cleanly
        return np.log(p) - 25.0 * np.maximum(0.0, 0.5 - p)


def _sample_surrogate_mcmc(
    log_target_fn: Callable[[np.ndarray], np.ndarray],
    Z_init_pool: np.ndarray,
    *,
    n_groups: int = 4,
    chains_per_group: int = 12,
    n_sweeps: int = 3200,
    burn: int = 800,
    deadline: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Vectorized in-RAM MCMC with `n_groups` strictly independent multi-chain ensembles.

    Initializes each group from disjoint overdispersed slices of `Z_init_pool` with basin-scaled
    jitter. Adaptation occurs strictly during `sw < burn` and is frozen thereafter.
    """
    rng = np.random.default_rng(seed)
    ng = max(2, int(n_groups))
    nc = max(4, int(chains_per_group) + (int(chains_per_group) % 2))
    half = nc // 2
    n_tot_chains = ng * nc
    d = Z_init_pool.shape[1]

    _, _, L_base = _cloud_chol(Z_init_pool)
    # Disjoint overdispersed group initialization from permuted pool + basin-scaled jitter
    perm_init = rng.permutation(len(Z_init_pool))
    chunks = np.array_split(perm_init, ng)
    Z = np.empty((ng, nc, d), dtype=float)
    for g in range(ng):
        pool_g = chunks[g] if chunks[g].size > 0 else perm_init
        idx = rng.choice(pool_g, size=nc, replace=(nc > pool_g.size))
        Z[g] = Z_init_pool[idx].copy() + 0.15 * (rng.standard_normal((nc, d)) @ L_base.T)

    lp_raw = log_target_fn(Z.reshape(n_tot_chains, d)).reshape(ng, nc)
    lp = np.where(np.isfinite(lp_raw), lp_raw, -np.inf)

    chols = [L_base.copy() for _ in range(ng)]
    inv_sqrt_d = 1.0 / math.sqrt(max(d, 1))
    rw_lo, rw_hi = 0.03 * inv_sqrt_d, 4.0 * inv_sqrt_d
    rw_scales = [2.38 * inv_sqrt_d for _ in range(ng)]
    gamma_de = 2.38 / math.sqrt(max(2 * d, 1))

    n_sw = max(20, int(n_sweeps))
    n_burn = min(max(4, int(burn)), max(4, n_sw // 2))
    trace = np.empty((n_sw, ng, nc, d), dtype=float)
    trace_lp = np.empty((n_sw, ng, nc), dtype=float)
    post_accs: list[float] = []
    sw_done = 0

    for sw in range(n_sw):
        if deadline is not None and sw >= n_burn + 12 and (sw % 25 == 0) and time.monotonic() >= deadline:
            break
        if sw == n_burn // 2 and sw >= 12:
            for g in range(ng):
                _, _, chols[g] = _cloud_chol(trace[max(0, sw - 25) : sw, g].reshape(-1, d))
        if sw % 2 == 0:
            for a0, a1, b0, b1 in ((0, half, half, nc), (half, nc, 0, half)):
                na, nb = a1 - a0, b1 - b0
                Zp = np.empty((ng, na, d), dtype=float)
                for g in range(ng):
                    i1 = b0 + rng.integers(0, nb, size=na)
                    i2 = b0 + ((i1 - b0 + rng.integers(1, nb, size=na)) % nb)
                    gam = np.where(rng.random(na) < 0.10, 1.0, gamma_de)[:, None]
                    Zp[g] = Z[g, a0:a1] + gam * (Z[g, i1] - Z[g, i2]) + 1e-3 * rng.standard_normal((na, d))
                lp_p = log_target_fn(Zp.reshape(ng * na, d)).reshape(ng, na)
                ok = _mh_accept(lp[:, a0:a1].ravel(), lp_p.ravel(), rng).reshape(ng, na)
                if np.any(ok):
                    Z_sub, lp_sub = Z[:, a0:a1], lp[:, a0:a1]
                    Z_sub[ok], lp_sub[ok] = Zp[ok], lp_p[ok]
                    Z[:, a0:a1], lp[:, a0:a1] = Z_sub, lp_sub
                if sw >= n_burn:
                    post_accs.append(float(np.mean(ok)))
        else:
            Zp = np.empty_like(Z)
            for g in range(ng):
                Zp[g] = Z[g] + rw_scales[g] * (rng.standard_normal((nc, d)) @ chols[g].T)
            lp_p = log_target_fn(Zp.reshape(n_tot_chains, d)).reshape(ng, nc)
            ok = _mh_accept(lp.ravel(), lp_p.ravel(), rng).reshape(ng, nc)
            if np.any(ok):
                Z[ok], lp[ok] = Zp[ok], lp_p[ok]
            if sw < n_burn:
                for g in range(ng):
                    acc_g = float(np.mean(ok[g]))
                    rw_scales[g] = float(np.clip(rw_scales[g] * math.exp(0.25 * (acc_g - 0.25)), rw_lo, rw_hi))
            else:
                post_accs.append(float(np.mean(ok)))
        trace[sw] = Z
        trace_lp[sw] = lp
        sw_done = sw + 1

    post = trace[n_burn:sw_done]  # (S_kept, ng, nc, d)
    post_lp = trace_lp[n_burn:sw_done]  # (S_kept, ng, nc)
    if post.shape[0] < 8:
        return {
            "Z_flat": np.empty((0, d), dtype=float),
            "post_Z": np.empty((0, ng, nc, d), dtype=float),
            "chains_t": np.empty((0, 0, d), dtype=float),
            "ess_vec": np.zeros(d, dtype=float),
            "ess_min": 0.0,
            "ess_med": 0.0,
            "tail_ess_vec": np.zeros(d, dtype=float),
            "tail_ess_min": 0.0,
            "tail_ess_med": 0.0,
            "rhat_chains": float("nan"),
            "rhat_groups": float("nan"),
            "rhat_vec": np.full(d, float("nan"), dtype=float),
            "rhat_max": float("nan"),
            "chain_ll_agreement": [],
            "mean_acc": 0.0,
            "sweeps_completed": sw_done,
            "burn_applied": n_burn,
        }

    from v3.lib.calib import _std_norm_logpdf_sum

    chains_t = np.transpose(post, (1, 2, 0, 3)).reshape(n_tot_chains, -1, d)
    lp_chains_t = np.transpose(post_lp, (1, 2, 0)).reshape(n_tot_chains, -1)
    # Subtract probit standard-normal log-prior so chain agreement reflects surrogate log-likelihood only
    prior_lp_t = _std_norm_logpdf_sum(chains_t.reshape(-1, d)).reshape(n_tot_chains, -1)
    ll_surr_chains_t = np.where(np.isfinite(lp_chains_t), lp_chains_t - prior_lp_t, lp_chains_t)
    ess_vec, ess_min, ess_med = _vehtari_bulk_ess_chains(chains_t)
    tail_ess_vec, tail_ess_min, tail_ess_med = _vehtari_tail_ess_chains(chains_t)
    rhat_ch_vec = _vehtari_split_rhat_per_param(chains_t)
    grp_means = np.transpose(np.mean(post, axis=2), (1, 0, 2))
    rhat_grp_vec = _vehtari_split_rhat_per_param(grp_means)
    chain_ll_agreement = _compute_chain_loglik_agreement(
        ll_surr_chains_t, chains_t, group_size=nc, density_kind="surrogate_loglik",
    )
    flat = post.reshape(-1, d)
    return {
        "Z_flat": flat,
        "post_Z": post,
        "chains_t": chains_t,
        "ess_vec": ess_vec,
        "ess_min": round(ess_min, 2),
        "ess_med": round(ess_med, 2),
        "tail_ess_vec": tail_ess_vec,
        "tail_ess_min": round(tail_ess_min, 2),
        "tail_ess_med": round(tail_ess_med, 2),
        "rhat_chains": _reduce_rhat_max(rhat_ch_vec),
        "rhat_groups": _reduce_rhat_max(rhat_grp_vec),
        "rhat_vec": rhat_ch_vec,
        "rhat_max": _reduce_rhat_max(rhat_ch_vec),
        "chain_ll_agreement": chain_ll_agreement,
        "mean_acc": round(float(np.mean(post_accs)) if post_accs else 0.0, 3),
        "sweeps_completed": sw_done,
        "burn_applied": n_burn,
    }


def _distribute_quotas(capacities: list[int], total: int) -> list[int]:
    """Allocate `total` draws across buckets, capping at finite capacity and redistributing before any replacement."""
    n = len(capacities)
    sum_cap = sum(capacities)
    if n == 0 or total <= 0 or sum_cap <= 0:
        return [0] * n
    if total > sum_cap:
        quotas = list(capacities)
        pos = [i for i, c in enumerate(capacities) if c > 0]
        base_s, rem_s = divmod(int(total) - sum_cap, len(pos))
        for rank, i in enumerate(pos):
            quotas[i] += base_s + int(rank < rem_s)
        return quotas
    quotas, rem = [0] * n, int(total)
    avail = [i for i, c in enumerate(capacities) if c > 0]
    while rem > 0 and avail:
        base, extra = divmod(rem, len(avail))
        if base == 0:
            for i in avail[:extra]:
                quotas[i] += 1
            break
        for i in avail:
            take = min(base, capacities[i] - quotas[i])
            quotas[i] += take
            rem -= take
        avail = [i for i in avail if quotas[i] < capacities[i]]
    return quotas


def _select_ordered_chain_draws(
    post_Z: np.ndarray,
    n_out: int,
    rng: np.random.Generator,
    *,
    fin_mask: np.ndarray | None = None,
    return_mask: bool = False,
) -> tuple[Any, ...]:
    """Select `n_out` balanced draws (random within walker, then chronologically sorted by `(sweep, walker)`)."""
    S_kept, n_groups, n_ch, d = post_Z.shape
    mask = np.ones((S_kept, n_groups, n_ch), dtype=bool) if fin_mask is None else np.asarray(fin_mask, dtype=bool)
    n_target = max(0, int(n_out))
    valid_groups = [g for g in range(n_groups) if bool(np.any(mask[:, g, :]))]
    sel_mask = np.zeros((S_kept, n_groups, n_ch), dtype=bool) if return_mask else None
    if n_target == 0 or not valid_groups:
        empty = (np.empty((0, d), dtype=float), np.empty(0, dtype=int), np.empty(0, dtype=int))
        return (*empty, sel_mask) if return_mask else empty

    group_quotas = _distribute_quotas([int(np.sum(mask[:, g, :])) for g in valid_groups], n_target)
    sel_z, sel_g, sel_w = [], [], []
    for g, k_g in zip(valid_groups, group_quotas):
        if k_g <= 0:
            continue
        valid_w = [w for w in range(n_ch) if bool(np.any(mask[:, g, w]))]
        w_quotas = _distribute_quotas([int(np.sum(mask[:, g, w])) for w in valid_w], k_g)
        sw_parts, wk_parts = [], []
        for w, k_w in zip(valid_w, w_quotas):
            if k_w <= 0:
                continue
            sw_valid = np.flatnonzero(mask[:, g, w])
            m = int(sw_valid.size)
            sw_w = rng.choice(sw_valid, size=k_w, replace=False) if k_w <= m else np.concatenate([sw_valid, rng.choice(sw_valid, size=k_w - m, replace=True)])
            sw_parts.append(sw_w)
            wk_parts.append(np.full(k_w, w, dtype=int))
        sw_all, wk_all = np.concatenate(sw_parts), np.concatenate(wk_parts)
        chron = np.lexsort((wk_all, sw_all))
        sw_all, wk_all = sw_all[chron], wk_all[chron]
        if sel_mask is not None:
            sel_mask[sw_all, g, wk_all] = True
        sel_z.append(post_Z[sw_all, g, wk_all, :])
        sel_g.append(np.full(len(sw_all), g, dtype=int))
        sel_w.append(g * n_ch + wk_all)

    out = (np.vstack(sel_z).copy(), np.concatenate(sel_g).copy(), np.concatenate(sel_w).copy())
    return (*out, sel_mask) if return_mask else out


def _aggregate_compute_telemetry(batches: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact burst_map telemetry summary so long MCMC loops don't bloat calibration.json."""
    modes: dict[str, int] = {}
    tot_items = 0
    for b in batches:
        m = str(b.get("backend") or b.get("mode") or "local")
        modes[m] = modes.get(m, 0) + 1
        tot_items += int(b.get("n_items") or b.get("n_chunks") or 0)
    return {
        "n_dispatches": len(batches),
        "backend_counts": modes,
        "total_chunks": tot_items,
        "sample_dispatches": batches[:4] + (batches[-2:] if len(batches) > 6 else batches[4:]),
    }


def _degenerate_result(
    names: list[str],
    prior_draws: dict[str, np.ndarray],
    *,
    n_total_evals: int,
    n_lik_evals: int,
    elapsed_tot: float,
    stopped_reason: str = "zero_mass",
    compute_batches: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d = len(names)
    out: dict[str, Any] = {
        "degenerate": True,
        "posterior_draws": {names[j]: np.array([], dtype=float) for j in range(d)},
        "prior_draws": prior_draws,
        "all_draws": {names[j]: np.array([], dtype=float) for j in range(d)},
        "weights": np.array([], dtype=float),
        "ess": 0.0,
        "n_total_evals": int(n_total_evals),
        "n_lik_evals": int(n_lik_evals),
        "n_post": 0,
        "n_unique_post": 0,
        "pareto_k": None,
        "rhat_max": float("nan"),
        "rhat_by_param": {names[j]: float("nan") for j in range(d)},
        "stopped_reason": stopped_reason,
        "wall_seconds": round(elapsed_tot, 3),
        "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(n_lik_evals, 1), 3),
    }
    if compute_batches:
        out["compute_telemetry"] = _aggregate_compute_telemetry(compute_batches)
    if extra:
        out.update(extra)
    return out


def waste_free_smc_mcmc(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None,
    priors: list[PriorSpec],
    *,
    n_clouds: int = 2,
    n_smc_anc: int = 16,
    p_smc_steps: int = 6,
    ess_resample_frac: float = 0.50,
    n_chains_per_cloud: int = 12,
    total_eval_budget: int = 4800,
    smc_max_eval_frac: float = 0.50,
    warmup_sweeps: int = 12,
    n_post: int = 500,
    max_wall_s: float | None = None,
    verbose: bool = False,
    seed: int = 42,
    loglik_fn_spec: str | None = None,
    run_dir: str | Path | None = None,
    compute_mode: str = "env",
    chunk_size: int | None = None,
    cpu_seconds_threshold: float = 120.0,
    max_core_hours: float | None = None,
    diagnostics_out_path: str | Path | None = None,
    diagnostics_label: str = "H1",
    _compute_module: Any | None = None,
) -> dict[str, Any]:
    """Multi-Cloud Waste-Free Tempered SMC + Strictly Independent Local DE-MC / Cov-RW.

    Designed for higher-dimensional, noisy stochastic, or hard-cliff posteriors where global
    importance weighting (`amis_imis` / `tempered_smc_amis`) collapses (`ESS -> 1`, `pareto_k > 1`).

    Stochastic-likelihood contract: targets the exact posterior for deterministic, fixed-CRN, or
    unbiased non-negative likelihood estimators (pseudo-marginal MH; Andrieu & Roberts 2009).
    Unbiased *log*-likelihood noise (e.g., fresh-seed CRPS/BSL) induces a variance-shifted target.

    Phase 1 tempers `n_clouds` strictly independent particle clouds from `beta = 0 -> 1` in
    exact probit-prior space using Waste-Free SMC (Dau & Chopin 2022; `rw_scales` updated only
    between SMC generations for exact conditional invariance). Phase 2 runs stationary `beta = 1.0`
    parallel chains strictly within each independent cloud alternating complementary-half DE-MC
    and shrunk Cov-RW, strictly discarding all adaptive warmup sweeps before computing Vehtari
    rank-normalized folded split-Rhat and FFT bulk-ESS.
    """
    if not priors:
        raise ValueError("waste_free_smc_mcmc requires at least one PriorSpec")
    if int(n_clouds) < 2:
        raise ValueError("waste_free_smc_mcmc requires n_clouds >= 2 for independent multi-cloud R-hat")
    nc_clouds = int(n_clouds)
    m_anc = max(4, int(n_smc_anc))
    p_steps = max(2, int(p_smc_steps))
    n_ch = max(4, int(n_chains_per_cloud) + (int(n_chains_per_cloud) % 2))
    ess_frac = float(ess_resample_frac)
    if not (0.1 <= ess_frac <= 0.99):
        raise ValueError("waste_free_smc_mcmc requires ess_resample_frac in [0.1, 0.99]")
    if not (0.1 <= float(smc_max_eval_frac) <= 0.95):
        raise ValueError("waste_free_smc_mcmc requires smc_max_eval_frac in [0.1, 0.95]")
    if int(n_post) < 1:
        raise ValueError("waste_free_smc_mcmc requires n_post >= 1")
    if max_wall_s is not None and (not math.isfinite(float(max_wall_s)) or float(max_wall_s) <= 0.0):
        raise ValueError("waste_free_smc_mcmc requires finite max_wall_s > 0 when set")

    N_cloud = m_anc * p_steps
    M_smc = nc_clouds * m_anc
    M_p2 = nc_clouds * n_ch
    min_budget = nc_clouds * N_cloud
    budget = int(total_eval_budget)
    if budget < min_budget:
        raise ValueError(
            f"waste_free_smc_mcmc total_eval_budget={budget} < minimum initial cloud evals "
            f"{min_budget} (n_clouds={nc_clouds} * n_smc_anc={m_anc} * p_smc_steps={p_steps})"
        )

    from v3.lib.calib import (
        _ProbitPriorTransform,
        _make_loglik_evaluator,
        _tempered_ess,
        parallel_pool,
    )

    eff_chunk = int(chunk_size) if chunk_size is not None else max(1, min(256, max(M_p2 // 4, 1)))
    _eval_loglik, compute_batches = _make_loglik_evaluator(
        loglik_fn,
        loglik_fn_spec=loglik_fn_spec,
        run_dir=run_dir,
        compute_mode=compute_mode,
        chunk_size=eff_chunk,
        cpu_seconds_threshold=cpu_seconds_threshold,
        max_core_hours=max_core_hours,
        purpose_prefix="waste_free_smc_mcmc",
        _compute_module=_compute_module,
    )
    rng, t_start = np.random.default_rng(seed), time.monotonic()
    deadline = (t_start + float(max_wall_s)) if max_wall_s is not None else None
    smc_wall_limit = (t_start + 0.55 * float(max_wall_s)) if max_wall_s is not None else None
    xf = _ProbitPriorTransform(priors)
    d, names = xf.d, xf.names
    prior_draws = {names[j]: priors[j].sample(min(max(int(n_post), 500), 2000), rng) for j in range(d)}

    smc_cap = max(min_budget, min(budget, int(round(float(smc_max_eval_frac) * budget))))
    evals = 0

    def _eval_z(Z_pts: np.ndarray, tag: str) -> np.ndarray:
        nonlocal evals
        X_pts = xf.to_theta(Z_pts)
        ll_pts = _eval_loglik(xf.to_dict(X_pts), tag)
        evals += len(Z_pts)
        return ll_pts

    with parallel_pool():
        t_smc_start = time.monotonic()
        Z_clouds = rng.standard_normal((nc_clouds, N_cloud, d))
        ll_clouds = _eval_z(Z_clouds.reshape(-1, d), "wfsmc_init").reshape(nc_clouds, N_cloud)

        # Single prior refill pass strictly within smc_cap & total budget
        need_refill = [c for c in range(nc_clouds) if int(np.sum(np.isfinite(ll_clouds[c]))) < max(4, N_cloud // 4)]
        if need_refill and (evals + len(need_refill) * N_cloud <= smc_cap) and (deadline is None or time.monotonic() < deadline):
            Z_ex = rng.standard_normal((len(need_refill), N_cloud, d))
            ll_ex = _eval_z(Z_ex.reshape(-1, d), "wfsmc_init_refill").reshape(len(need_refill), N_cloud)
            for idx_r, c in enumerate(need_refill):
                Zc_comb = np.vstack([Z_clouds[c], Z_ex[idx_r]])
                lc_comb = np.concatenate([ll_clouds[c], ll_ex[idx_r]])
                fin_i = np.flatnonzero(np.isfinite(lc_comb))
                if fin_i.size > 0:
                    pick = fin_i[rng.integers(0, fin_i.size, size=N_cloud)] if fin_i.size < N_cloud else fin_i[:N_cloud]
                    Z_clouds[c], ll_clouds[c] = Zc_comb[pick].copy(), lc_comb[pick].copy()

        if not np.any(np.isfinite(ll_clouds)):
            out_deg = _degenerate_result(
                names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
                elapsed_tot=time.monotonic() - t_start, stopped_reason="zero_mass",
                compute_batches=compute_batches,
                extra={"sampler": "waste_free_smc_mcmc"},
            )
            if diagnostics_out_path is not None:
                from v3.lib.calib import build_posterior_diagnostics, write_posterior_diagnostics
                write_posterior_diagnostics(
                    diagnostics_out_path,
                    build_posterior_diagnostics(out_deg, priors, label=diagnostics_label, seed=seed),
                    label=diagnostics_label,
                )
            return out_deg

        inv_sqrt_d = 1.0 / math.sqrt(max(d, 1))
        rw_lo, rw_hi = 0.03 * inv_sqrt_d, 4.0 * inv_sqrt_d
        betas = [0.0 for _ in range(nc_clouds)]
        rw_scales = [2.38 * inv_sqrt_d for _ in range(nc_clouds)]
        gamma_de = 2.38 / math.sqrt(max(2 * d, 1))
        n_temps = 0
        smc_accs: list[float] = []
        dead_retries = 0
        hit_smc_wall = False

        def _active_unfinished() -> bool:
            # Stop tempering once all clouds with finite mass reach beta=1.0 (allow <=2 prior retries for dead clouds)
            alive_c = [c for c in range(nc_clouds) if np.any(np.isfinite(ll_clouds[c]))]
            if any(betas[c] < 1.0 - 1e-7 for c in alive_c):
                return True
            return (len(alive_c) < nc_clouds) and (dead_retries < 2)

        while _active_unfinished() and (evals + M_smc * p_steps <= smc_cap):
            if smc_wall_limit is not None and time.monotonic() >= smc_wall_limit:
                hit_smc_wall = True
                break
            n_temps += 1
            if any(not np.any(np.isfinite(ll_clouds[c])) for c in range(nc_clouds)):
                dead_retries += 1
            w_pool = np.empty((nc_clouds, N_cloud), dtype=float)
            cloud_alive = [bool(np.any(np.isfinite(ll_clouds[c]))) for c in range(nc_clouds)]
            for c in range(nc_clouds):
                if not cloud_alive[c] or betas[c] >= 1.0 - 1e-7:
                    w_pool[c] = np.full(N_cloud, 1.0 / N_cloud, dtype=float)
                else:
                    b_next = _solve_next_beta(ll_clouds[c], betas[c], ess_frac * N_cloud)
                    db = b_next - betas[c]
                    _, wc = _tempered_ess(ll_clouds[c], db)
                    w_pool[c] = wc
                    betas[c] = b_next

            Z_cur = np.empty((nc_clouds, m_anc, d), dtype=float)
            ll_cur = np.empty((nc_clouds, m_anc), dtype=float)
            chols: list[np.ndarray] = []
            ref_pools: list[np.ndarray] = []
            for c in range(nc_clouds):
                if cloud_alive[c]:
                    anc = _systematic_resample(w_pool[c], m_anc, rng, permute=True)
                    Z_cur[c], ll_cur[c] = Z_clouds[c, anc].copy(), ll_clouds[c, anc].copy()
                    _, _, Lc = _cloud_chol(Z_clouds[c], w_pool[c])
                    chols.append(Lc)
                    ref_pools.append(Z_clouds[c, _systematic_resample(w_pool[c], N_cloud, rng, permute=True)].copy())
                else:
                    Z_cur[c] = rng.standard_normal((m_anc, d))
                    ll_cur[c] = np.full(m_anc, -np.inf, dtype=float)
                    chols.append(np.eye(d, dtype=float))
                    ref_pools.append(rng.standard_normal((N_cloud, d)))

            traj_Z = np.empty((nc_clouds, p_steps, m_anc, d), dtype=float)
            traj_ll = np.empty((nc_clouds, p_steps, m_anc), dtype=float)
            rw_acc_by_cloud: list[list[float]] = [[] for _ in range(nc_clouds)]
            step_accs: list[float] = []
            s_done = 0
            for s in range(p_steps):
                if deadline is not None and time.monotonic() >= deadline:
                    hit_smc_wall = True
                    break
                use_demc = (s % 2 == 1)
                Z_prop = np.empty_like(Z_cur)
                for c in range(nc_clouds):
                    if not cloud_alive[c] and not np.any(np.isfinite(ll_cur[c])):
                        # Dead cloud proposes fresh prior draws instead of RW around -inf
                        Z_prop[c] = rng.standard_normal((m_anc, d))
                    elif use_demc:
                        rp = ref_pools[c]
                        i1 = rng.integers(0, len(rp), size=m_anc)
                        i2 = (i1 + rng.integers(1, len(rp), size=m_anc)) % len(rp)
                        gam = np.where(rng.random(m_anc) < 0.12, 1.0, gamma_de)[:, None]
                        Z_prop[c] = Z_cur[c] + gam * (rp[i1] - rp[i2]) + 1e-3 * rng.standard_normal((m_anc, d))
                    else:
                        Z_prop[c] = Z_cur[c] + rw_scales[c] * (rng.standard_normal((m_anc, d)) @ chols[c].T)
                ll_prop = _eval_z(Z_prop.reshape(-1, d), f"wfsmc_t{n_temps}_s{s + 1}").reshape(nc_clouds, m_anc)
                for c in range(nc_clouds):
                    b = betas[c]
                    lp_old = _eval_logpost_tempered(Z_cur[c], ll_cur[c], b)
                    lp_new = _eval_logpost_tempered(Z_prop[c], ll_prop[c], b)
                    ok = _mh_accept(lp_old, lp_new, rng)
                    if np.any(ok):
                        Z_cur[c, ok], ll_cur[c, ok] = Z_prop[c, ok], ll_prop[c, ok]
                        if not cloud_alive[c] and np.any(np.isfinite(ll_cur[c])):
                            cloud_alive[c] = True
                    acc_c = float(np.mean(ok))
                    step_accs.append(acc_c)
                    if not use_demc:
                        rw_acc_by_cloud[c].append(acc_c)
                traj_Z[:, s], traj_ll[:, s] = Z_cur, ll_cur
                s_done = s + 1
            # Update rw_scales strictly BETWEEN SMC generations (preserves conditional trajectory invariance)
            for c in range(nc_clouds):
                if rw_acc_by_cloud[c]:
                    mean_rw_c = float(np.mean(rw_acc_by_cloud[c]))
                    rw_scales[c] = float(np.clip(rw_scales[c] * math.exp(0.35 * (mean_rw_c - 0.25)), rw_lo, rw_hi))
            if s_done == p_steps:
                Z_clouds = traj_Z.reshape(nc_clouds, N_cloud, d)
                ll_clouds = traj_ll.reshape(nc_clouds, N_cloud)
            elif s_done > 0:
                part_Z = traj_Z[:, :s_done].reshape(nc_clouds, s_done * m_anc, d)
                part_ll = traj_ll[:, :s_done].reshape(nc_clouds, s_done * m_anc)
                for c in range(nc_clouds):
                    idx_pad = rng.integers(0, part_Z.shape[1], size=N_cloud)
                    Z_clouds[c], ll_clouds[c] = part_Z[c, idx_pad], part_ll[c, idx_pad]
            mean_acc_t = float(np.mean(step_accs)) if step_accs else 0.0
            smc_accs.append(mean_acc_t)
            if verbose:
                el = time.monotonic() - t_start
                print(
                    f"[calib:wf-smc] t={n_temps} betas={[round(b, 3) for b in betas]} "
                    f"acc={mean_acc_t:.2f} med_ll={float(np.nanmedian(ll_clouds)):.2f} evals={evals} elapsed={el:.1f}s",
                    flush=True,
                )
            if hit_smc_wall:
                break

        smc_wall_s = time.monotonic() - t_smc_start
        smc_evals = int(evals)
        beta_final_min = float(min(betas))
        reached_beta1 = all(b >= 1.0 - 1e-6 for b in betas) and all(np.any(np.isfinite(ll_clouds[c])) for c in range(nc_clouds))

        # Bridge any unfinished cloud cleanly to beta = 1.0 before Phase 2
        w_fin = np.full((nc_clouds, N_cloud), 1.0 / N_cloud, dtype=float)
        for c in range(nc_clouds):
            rem = max(0.0, 1.0 - betas[c])
            if rem > 1e-6 and np.any(np.isfinite(ll_clouds[c])):
                _, wc = _tempered_ess(ll_clouds[c], rem)
                w_fin[c] = wc
            elif not np.any(np.isfinite(ll_clouds[c])):
                w_fin[c] = np.zeros(N_cloud, dtype=float)

        # Phase 2: Strictly independent multi-cloud local MCMC at beta = 1.0
        est_p2_sweeps = max(0, (budget - evals) // M_p2)
        Z_p2 = np.empty((nc_clouds, n_ch, d), dtype=float)
        ll_p2 = np.empty((nc_clouds, n_ch), dtype=float)
        chols_p2: list[np.ndarray] = []
        reseed_clouds: list[int] = []
        for c in range(nc_clouds):
            if float(np.sum(w_fin[c])) > 0.0:
                idx_c = _systematic_resample(w_fin[c], n_ch, rng, permute=True)
                Z_p2[c], ll_p2[c] = Z_clouds[c, idx_c].copy(), ll_clouds[c, idx_c].copy()
                _, _, Lc = _cloud_chol(Z_clouds[c], w_fin[c])
            else:
                Z_p2[c] = rng.standard_normal((n_ch, d))
                ll_p2[c] = np.full(n_ch, -np.inf, dtype=float)
                Lc = np.eye(d, dtype=float)
                reseed_clouds.append(c)
            chols_p2.append(Lc)
        # Evaluate any re-seeded failed cloud cleanly if budget allows
        if reseed_clouds and (evals + len(reseed_clouds) * n_ch <= budget) and (deadline is None or time.monotonic() < deadline):
            Z_rs = np.vstack([Z_p2[c] for c in reseed_clouds])
            ll_rs = _eval_z(Z_rs, "mcmc_reseed_failed_clouds").reshape(len(reseed_clouds), n_ch)
            for idx_r, c in enumerate(reseed_clouds):
                ll_p2[c] = ll_rs[idx_r]
            est_p2_sweeps = max(0, (budget - evals) // M_p2)

        # Fix adaptation window BEFORE Phase 2 starts so adapted sweeps are NEVER retained as stationary draws
        eff_w_sw = min(max(0, int(warmup_sweeps)), est_p2_sweeps // 3) if est_p2_sweeps >= 6 else 0
        chol_refresh_sw = max(2, eff_w_sw // 2) if eff_w_sw >= 4 else -1

        trace_Z_list: list[np.ndarray] = []
        trace_ll_list: list[np.ndarray] = []
        accs_de: list[float] = []
        accs_rw: list[float] = []
        half = n_ch // 2
        sw = 0
        stopped_reason = "eval_budget" if reached_beta1 else "smc_incomplete"

        while evals + M_p2 <= budget:
            if deadline is not None and time.monotonic() >= deadline:
                stopped_reason = "max_wall_s"
                break
            sw += 1
            if sw == chol_refresh_sw and len(trace_Z_list) >= 2:
                win = min(8, len(trace_Z_list))
                for c in range(nc_clouds):
                    warm_z = np.concatenate([x[c] for x in trace_Z_list[-win:]], axis=0)
                    warm_l = np.concatenate([y[c] for y in trace_ll_list[-win:]], axis=0)
                    fin_w = np.isfinite(warm_l)
                    if int(np.sum(fin_w)) >= max(3, d + 1):
                        _, _, chols_p2[c] = _cloud_chol(warm_z[fin_w])

            if sw % 2 == 1:
                acc_h: list[float] = []
                for h_idx, (a0, a1, b0, b1) in enumerate(((0, half, half, n_ch), (half, n_ch, 0, half))):
                    na, nb = a1 - a0, b1 - b0
                    Zp = np.empty((nc_clouds, na, d), dtype=float)
                    for c in range(nc_clouds):
                        i1 = b0 + rng.integers(0, nb, size=na)
                        i2 = b0 + ((i1 - b0 + rng.integers(1, nb, size=na)) % nb)
                        gam = np.where(rng.random(na) < 0.10, 1.0, gamma_de)[:, None]
                        Zp[c] = Z_p2[c, a0:a1] + gam * (Z_p2[c, i1] - Z_p2[c, i2]) + 1e-3 * rng.standard_normal((na, d))
                    llp = _eval_z(Zp.reshape(-1, d), f"mcmc_sw{sw}_de{h_idx + 1}").reshape(nc_clouds, na)
                    for c in range(nc_clouds):
                        lp_old = _eval_logpost_tempered(Z_p2[c, a0:a1], ll_p2[c, a0:a1], 1.0)
                        lp_new = _eval_logpost_tempered(Zp[c], llp[c], 1.0)
                        ok = _mh_accept(lp_old, lp_new, rng)
                        if np.any(ok):
                            Z_sub, ll_sub = Z_p2[c, a0:a1], ll_p2[c, a0:a1]
                            Z_sub[ok], ll_sub[ok] = Zp[c, ok], llp[c, ok]
                            Z_p2[c, a0:a1], ll_p2[c, a0:a1] = Z_sub, ll_sub
                        acc_h.append(float(np.mean(ok)))
                accs_de.append(float(np.mean(acc_h)))
                kind, acc_show = "de", accs_de[-1]
            else:
                Zp = np.empty_like(Z_p2)
                for c in range(nc_clouds):
                    Zp[c] = Z_p2[c] + rw_scales[c] * (rng.standard_normal((n_ch, d)) @ chols_p2[c].T)
                llp = _eval_z(Zp.reshape(-1, d), f"mcmc_sw{sw}_rw").reshape(nc_clouds, n_ch)
                acc_r: list[float] = []
                for c in range(nc_clouds):
                    lp_old = _eval_logpost_tempered(Z_p2[c], ll_p2[c], 1.0)
                    lp_new = _eval_logpost_tempered(Zp[c], llp[c], 1.0)
                    ok = _mh_accept(lp_old, lp_new, rng)
                    if np.any(ok):
                        Z_p2[c, ok], ll_p2[c, ok] = Zp[c, ok], llp[c, ok]
                    acc_c = float(np.mean(ok))
                    acc_r.append(acc_c)
                    if sw <= eff_w_sw:
                        rw_scales[c] = float(np.clip(rw_scales[c] * math.exp(0.30 * (acc_c - 0.25)), rw_lo, rw_hi))
                accs_rw.append(float(np.mean(acc_r)))
                kind, acc_show = "rw", accs_rw[-1]

            trace_Z_list.append(Z_p2.copy())
            trace_ll_list.append(ll_p2.copy())
            if verbose and (sw % 20 == 0 or evals + M_p2 > budget):
                el = time.monotonic() - t_start
                print(
                    f"[calib:wf-mcmc] sw={sw} ({kind}) acc={acc_show:.2f} "
                    f"med_ll={float(np.nanmedian(ll_p2)):.2f} evals={evals} elapsed={el:.1f}s",
                    flush=True,
                )

    elapsed_tot = time.monotonic() - t_start
    # Strictly discard ALL adapted sweeps (burn = eff_w_sw). If no stationary draws remain, fall back cleanly to Phase 1.
    if len(trace_Z_list) <= eff_w_sw:
        Z_fb = Z_clouds.reshape(-1, d)
        ll_fb = ll_clouds.reshape(-1)
        w_fb = w_fin.reshape(-1)
        w_fb = np.where(np.isfinite(ll_fb) & np.isfinite(w_fb) & (w_fb > 0.0), w_fb, 0.0)
        ws = float(np.sum(w_fb))
        if ws <= 0.0:
            out_deg_fb = _degenerate_result(
                names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
                elapsed_tot=elapsed_tot, stopped_reason=stopped_reason, compute_batches=compute_batches,
                extra={"sampler": "waste_free_smc_mcmc"},
            )
            from v3.lib.calib import _emit_posterior_sidecar
            return _emit_posterior_sidecar(
                out_deg_fb, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
            )
        w_fb /= ws
        X_fb = xf.to_theta(Z_fb)
        idx_p = _systematic_resample(w_fb, int(n_post), rng, permute=True)
        X_post_fb = X_fb[idx_p].copy()
        ess_fb = float(1.0 / np.sum(w_fb * w_fb))
        fb_reason = stopped_reason if stopped_reason == "max_wall_s" else ("smc_only_fallback" if reached_beta1 else "smc_incomplete")
        out_fb: dict[str, Any] = {
            "sampler": "waste_free_smc_mcmc",
            "degenerate": False,
            "posterior_draws": {names[j]: X_post_fb[:, j] for j in range(d)},
            "prior_draws": prior_draws,
            "all_draws": {names[j]: X_fb[:, j] for j in range(d)},
            "weights": w_fb,
            "ess": round(ess_fb, 2),
            "n_total_evals": int(evals),
            "n_lik_evals": int(evals),
            "n_post": int(n_post),
            "n_unique_post": int(np.unique(X_post_fb, axis=0).shape[0]),
            "pareto_k": None,
            "rhat_max": float("nan"),
            "rhat_by_param": {names[j]: float("nan") for j in range(d)},
            "stopped_reason": fb_reason,
            "wall_seconds": round(elapsed_tot, 3),
            "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(evals, 1), 3),
            "smc_telemetry": {
                "beta_final_min": round(beta_final_min, 6),
                "betas_final": [round(b, 6) for b in betas],
                "reached_beta1": reached_beta1,
                "n_clouds": nc_clouds,
                "n_temps": n_temps,
                "smc_evals": smc_evals,
                "smc_wall_s": round(smc_wall_s, 3),
                "mean_smc_acc": round(float(np.mean(smc_accs)) if smc_accs else 0.0, 4),
            },
            "mcmc_telemetry": {"p2_sweeps": int(len(trace_Z_list)), "p2_kept": 0, "burn_sweeps": int(eff_w_sw)},
        }
        if compute_batches:
            out_fb["compute_telemetry"] = _aggregate_compute_telemetry(compute_batches)
        from v3.lib.calib import _emit_posterior_sidecar
        return _emit_posterior_sidecar(
            out_fb, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )

    trace_Z = np.stack(trace_Z_list, axis=0)  # (S, nc_clouds, n_ch, d)
    trace_ll = np.stack(trace_ll_list, axis=0)
    burn = eff_w_sw
    post_Z = trace_Z[burn:]
    post_ll = trace_ll[burn:]
    fin_post = np.isfinite(post_ll)
    if not np.any(fin_post):
        out_deg_p2 = _degenerate_result(
            names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
            elapsed_tot=elapsed_tot, stopped_reason="zero_mass", compute_batches=compute_batches,
            extra={"sampler": "waste_free_smc_mcmc"},
        )
        from v3.lib.calib import _emit_posterior_sidecar
        return _emit_posterior_sidecar(
            out_deg_p2, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )

    # Compute diagnostics strictly on valid stationary trajectories; fail R-hat if any cloud has 0 finite draws
    all_clouds_valid = all(bool(np.any(fin_post[:, c, :])) for c in range(nc_clouds))
    chains_all = np.transpose(post_Z, (1, 2, 0, 3)).reshape(M_p2, -1, d)
    ll_chains = np.transpose(post_ll, (1, 2, 0)).reshape(M_p2, -1)
    valid_chain_mask = np.all(np.isfinite(ll_chains), axis=1)
    if np.any(valid_chain_mask):
        chains_diag = chains_all[valid_chain_mask]
        ess_vec, ess_min, ess_med = _vehtari_bulk_ess_chains(chains_diag)
        tail_ess_vec, tail_ess_min, tail_ess_med = _vehtari_tail_ess_chains(chains_diag)
        theta_chains_diag = xf.to_theta(chains_diag.reshape(-1, d)).reshape(chains_diag.shape)
        raw_ess_vec = _vehtari_raw_ess_chains(theta_chains_diag)
        rhat_ch_vec = _vehtari_split_rhat_per_param(chains_diag)
    else:
        ess_vec = np.zeros(d, dtype=float)
        tail_ess_vec = np.zeros(d, dtype=float)
        raw_ess_vec = np.zeros(d, dtype=float)
        ess_min, ess_med = 0.0, 0.0
        tail_ess_min, tail_ess_med = 0.0, 0.0
        rhat_ch_vec = np.full(d, float("inf"), dtype=float)
    chain_ll_agreement = _compute_chain_loglik_agreement(
        ll_chains, chains_all, group_size=n_ch, density_kind="exact_loglik",
    )

    if all_clouds_valid:
        # Preserve sweep axis strictly: per-sweep mean of finite walkers in each independent cloud (nc_clouds, S_kept, d)
        cloud_means_seq = np.empty((nc_clouds, post_Z.shape[0], d), dtype=float)
        for c in range(nc_clouds):
            for t_i in range(post_Z.shape[0]):
                fm = fin_post[t_i, c]
                cloud_means_seq[c, t_i] = np.mean(post_Z[t_i, c, fm], axis=0) if np.any(fm) else np.nan
        rhat_cloud_vec = _vehtari_split_rhat_per_param(cloud_means_seq)
        c_means = np.nanmean(cloud_means_seq, axis=1)
        pooled_sd = np.maximum(np.std(post_Z[fin_post], axis=0), 1e-12)
        max_cloud_zdiff = float(np.max(np.ptp(c_means, axis=0) / pooled_sd))
    else:
        rhat_cloud_vec = np.full(d, float("inf"), dtype=float)
        max_cloud_zdiff = float("inf")

    rhats_vec = rhat_ch_vec.copy()
    if not all_clouds_valid:
        rhats_vec = np.full(d, float("inf"), dtype=float)
    rhat_max_val = _reduce_rhat_max(rhats_vec)
    rhat_ch_max = _reduce_rhat_max(rhat_ch_vec)
    rhat_cl_max = _reduce_rhat_max(rhat_cloud_vec)

    flat_Z = post_Z[fin_post]
    flat_ll = post_ll[fin_post]
    flat_X = xf.to_theta(flat_Z)
    n_flat = len(flat_X)
    n_p_out = int(n_post)
    Z_post_out, post_group_ids, post_walker_ids = _select_ordered_chain_draws(
        post_Z, n_p_out, rng, fin_mask=fin_post,
    )
    X_post_out = xf.to_theta(Z_post_out)
    w_unif = np.full(n_flat, 1.0 / float(n_flat), dtype=float)
    ess_by_param = {names[j]: round(float(ess_vec[j]), 2) for j in range(d)}
    tail_ess_by_param = {names[j]: round(float(tail_ess_vec[j]), 2) for j in range(d)}
    from v3.lib.calib import _round_sig
    mcse_by_param = {
        names[j]: (
            float(_round_sig(float(np.std(flat_X[:, j])) / math.sqrt(float(raw_ess_vec[j])), 6) or 0.0)
            if float(raw_ess_vec[j]) > 0.0
            else float("nan")
        )
        for j in range(d)
    }

    de_kept = accs_de[(burn + 1) // 2 :]
    rw_kept = accs_rw[burn // 2 :]
    out: dict[str, Any] = {
        "sampler": "waste_free_smc_mcmc",
        "degenerate": False,
        "posterior_draws": {names[j]: X_post_out[:, j] for j in range(d)},
        "posterior_chain_ids": post_group_ids,
        "posterior_group_ids": post_group_ids,
        "posterior_walker_ids": post_walker_ids,
        "prior_draws": prior_draws,
        "all_draws": {names[j]: flat_X[:, j] for j in range(d)},
        "weights": w_unif,
        "ess": round(ess_min, 2),
        "ess_by_param": ess_by_param,
        "tail_ess_by_param": tail_ess_by_param,
        "mcse_by_param": mcse_by_param,
        "chain_loglik_agreement": chain_ll_agreement,
        "n_total_evals": int(evals),
        "n_lik_evals": int(evals),
        "n_post": n_p_out,
        "n_unique_post": int(np.unique(X_post_out, axis=0).shape[0]),
        "pareto_k": None,
        "rhat_max": rhat_max_val,
        "rhat_by_param": {
            names[j]: (round(float(rhats_vec[j]), 4) if math.isfinite(float(rhats_vec[j])) else float(rhats_vec[j]))
            for j in range(d)
        },
        "stopped_reason": stopped_reason,
        "wall_seconds": round(elapsed_tot, 3),
        "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(evals, 1), 3),
        "smc_telemetry": {
            "beta_final_min": round(beta_final_min, 6),
            "betas_final": [round(b, 6) for b in betas],
            "reached_beta1": reached_beta1,
            "n_clouds": nc_clouds,
            "n_temps": n_temps,
            "smc_evals": smc_evals,
            "smc_wall_s": round(smc_wall_s, 3),
            "mean_smc_acc": round(float(np.mean(smc_accs)) if smc_accs else 0.0, 4),
        },
        "mcmc_telemetry": {
            "n_clouds": nc_clouds,
            "n_chains_total": M_p2,
            "n_valid_chains": int(np.sum(valid_chain_mask)),
            "p2_sweeps": int(trace_Z.shape[0]),
            "p2_kept": int(post_Z.shape[0]),
            "burn_sweeps": int(burn),
            "ess_min": round(ess_min, 2),
            "ess_med": round(ess_med, 2),
            "tail_ess_min": round(tail_ess_min, 2),
            "tail_ess_med": round(tail_ess_med, 2),
            "cloud_split_rhat_max": rhat_cl_max,
            "chain_split_rhat_max": rhat_ch_max,
            "max_cloud_zdiff": round(max_cloud_zdiff, 4) if math.isfinite(max_cloud_zdiff) else None,
            "acc_de": round(float(np.mean(de_kept)) if de_kept else (float(np.mean(accs_de)) if accs_de else 0.0), 3),
            "acc_rw": round(float(np.mean(rw_kept)) if rw_kept else (float(np.mean(accs_rw)) if accs_rw else 0.0), 3),
            "med_loglik": round(float(np.nanmedian(flat_ll)), 3),
        },
    }
    if compute_batches:
        out["compute_telemetry"] = _aggregate_compute_telemetry(compute_batches)
    from v3.lib.calib import _emit_posterior_sidecar
    return _emit_posterior_sidecar(
        out, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
    )


def surrogate_smc_calib(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None,
    priors: list[PriorSpec],
    *,
    fresh_loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None,
    n_smc_anc: int = 48,
    p_smc_steps: int = 6,
    ess_resample_frac: float = 0.50,
    smc_max_evals: int = 3000,
    n_active_waves: int = 3,
    active_batch: int = 128,
    basin_nats: float = 35.0,
    cliff_gap: float = 500.0,
    max_gp_fit_n: int = 950,
    var_penalty_active: float = 0.20,
    var_penalty_final: float = 0.20,
    n_groups: int = 4,
    chains_per_group: int = 12,
    ram_sweeps: int = 4000,
    ram_burn: int = 800,
    n_verify: int = 64,
    n_post: int = 500,
    max_wall_s: float | None = None,
    verbose: bool = False,
    seed: int = 42,
    loglik_fn_spec: str | None = None,
    fresh_loglik_fn_spec: str | None = None,
    run_dir: str | Path | None = None,
    compute_mode: str = "env",
    chunk_size: int | None = None,
    cpu_seconds_threshold: float = 120.0,
    max_core_hours: float | None = None,
    diagnostics_out_path: str | Path | None = None,
    diagnostics_label: str = "H1",
    _compute_module: Any | None = None,
) -> dict[str, Any]:
    """Waste-Free Tempered SMC + Active-Refined Noise-Aware Matérn-5/2 GP Surrogate Calibration.

    Built for expensive, noisy stochastic, cliff-bounded posteriors where discrete-count jitter
    causes importance sampling to collapse and direct exact MCMC is budget-limited:
      1. Phase 1 maps the high-posterior basin via Waste-Free Tempered SMC (`beta: 0 -> 1`).
      2. Phase 2 fits a noise-aware Matérn-5/2 GP over ALL finite admissible evaluations (clamping
         off-basin wall points smoothly below `ll_max - basin_nats` so zero active evidence is
         discarded, using unbiased subsampling free of Winner's Curse) + a basin-scaled, base-rate
         corrected Nadaraya-Watson cliff classifier, then runs `n_active_waves` refinement waves
         evaluating the true simulator directly on unique surrogate posterior & high-SD draws.
      3. Phase 3 runs vectorized MCMC in RAM across `n_groups` strictly independent ensembles with
         a hinged excess-variance penalty (zero distortion inside observed basin support) and
         reports Vehtari rank-normalized folded split-Rhat and FFT bulk-ESS.
      4. Phase 4 runs a simulator fidelity audit on `n_verify` posterior draws (using an
         independent `fresh_loglik_fn` when provided) emitting `surrogate_approximation: True` and
         `surrogate_audit` (checked by the host verifier; `n_verify=0` marks `unverified`).
    """
    if not priors:
        raise ValueError("surrogate_smc_calib requires at least one PriorSpec")
    m_anc = max(8, int(n_smc_anc))
    p_steps = max(2, int(p_smc_steps))
    ess_frac = float(ess_resample_frac)
    if not (0.1 <= ess_frac <= 0.99):
        raise ValueError("surrogate_smc_calib requires ess_resample_frac in [0.1, 0.99]")
    if not (math.isfinite(float(basin_nats)) and float(basin_nats) > 0.0 and math.isfinite(float(cliff_gap)) and float(cliff_gap) > 0.0):
        raise ValueError("surrogate_smc_calib requires finite basin_nats > 0 and cliff_gap > 0")
    if int(n_active_waves) < 0 or int(active_batch) < 8:
        raise ValueError("surrogate_smc_calib requires n_active_waves >= 0 and active_batch >= 8")
    if int(max_gp_fit_n) < 8:
        raise ValueError("surrogate_smc_calib requires max_gp_fit_n >= 8")
    if not (math.isfinite(float(var_penalty_active)) and float(var_penalty_active) >= 0.0):
        raise ValueError("surrogate_smc_calib requires finite var_penalty_active >= 0")
    if not (math.isfinite(float(var_penalty_final)) and float(var_penalty_final) >= 0.0):
        raise ValueError("surrogate_smc_calib requires finite var_penalty_final >= 0")
    if int(n_groups) < 2 or int(chains_per_group) < 4:
        raise ValueError("surrogate_smc_calib requires n_groups >= 2 and chains_per_group >= 4")
    if int(n_verify) < 0 or int(n_post) < 1:
        raise ValueError("surrogate_smc_calib requires n_verify >= 0 and n_post >= 1")
    if max_wall_s is not None and (not math.isfinite(float(max_wall_s)) or float(max_wall_s) <= 0.0):
        raise ValueError("surrogate_smc_calib requires finite max_wall_s > 0 when set")
    if fresh_loglik_fn_spec is not None and run_dir is None:
        raise ValueError("surrogate_smc_calib fresh_loglik_fn_spec requires run_dir")

    from v3.lib.calib import (
        _ProbitPriorTransform,
        _make_loglik_evaluator,
        _pareto_khat,
        _std_norm_logpdf_sum,
        _tempered_ess,
        parallel_pool,
    )

    N_smc = m_anc * p_steps
    eff_chunk = int(chunk_size) if chunk_size is not None else max(1, min(256, max(m_anc // 4, 1)))
    _eval_loglik, compute_batches = _make_loglik_evaluator(
        loglik_fn,
        loglik_fn_spec=loglik_fn_spec,
        run_dir=run_dir,
        compute_mode=compute_mode,
        chunk_size=eff_chunk,
        cpu_seconds_threshold=cpu_seconds_threshold,
        max_core_hours=max_core_hours,
        purpose_prefix="surrogate_smc_calib",
        _compute_module=_compute_module,
    )
    has_fresh_arg = (fresh_loglik_fn is not None) or (fresh_loglik_fn_spec is not None)
    independent_fresh_eval = bool(
        (fresh_loglik_fn is not None and fresh_loglik_fn is not loglik_fn)
        or (fresh_loglik_fn_spec is not None and fresh_loglik_fn_spec != loglik_fn_spec)
    )
    if has_fresh_arg:
        _eval_fresh, fresh_batches = _make_loglik_evaluator(
            fresh_loglik_fn,
            loglik_fn_spec=fresh_loglik_fn_spec,
            run_dir=run_dir,
            compute_mode=compute_mode,
            chunk_size=eff_chunk,
            cpu_seconds_threshold=cpu_seconds_threshold,
            max_core_hours=max_core_hours,
            purpose_prefix="surrogate_smc_verify",
            _compute_module=_compute_module,
        )
    else:
        _eval_fresh, fresh_batches = _eval_loglik, []

    rng, t_start = np.random.default_rng(seed), time.monotonic()
    deadline = (t_start + float(max_wall_s)) if max_wall_s is not None else None
    smc_wall_limit = (t_start + 0.55 * float(max_wall_s)) if max_wall_s is not None else None
    active_wall_limit = (t_start + 0.80 * float(max_wall_s)) if max_wall_s is not None else None
    ram_wall_limit = (t_start + 0.92 * float(max_wall_s)) if max_wall_s is not None else None

    xf = _ProbitPriorTransform(priors)
    d, names = xf.d, xf.names
    prior_draws = {names[j]: priors[j].sample(min(max(int(n_post), 500), 2000), rng) for j in range(d)}

    Z_log: list[np.ndarray] = []
    ll_log: list[np.ndarray] = []
    is_active_log: list[np.ndarray] = []
    evals = 0

    def _eval_z_log(Z_pts: np.ndarray, tag: str, *, active_wave: bool = False) -> np.ndarray:
        nonlocal evals
        X_pts = xf.to_theta(Z_pts)
        ll_pts = _eval_loglik(xf.to_dict(X_pts), tag)
        evals += len(Z_pts)
        Z_log.append(Z_pts.copy())
        ll_log.append(ll_pts.copy())
        is_active_log.append(np.full(len(Z_pts), bool(active_wave), dtype=bool))
        return ll_pts

    def _finish_surr(res_dict: dict[str, Any]) -> dict[str, Any]:
        from v3.lib.calib import _emit_posterior_sidecar
        return _emit_posterior_sidecar(
            res_dict, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )

    smc_cap = max(int(smc_max_evals), N_smc)
    stopped_reason = "completed"

    with parallel_pool():
        # --- Phase 1: Rich Pooled Waste-Free Tempered SMC to beta = 1.0 ---
        t_smc_start = time.monotonic()
        Z_pool = rng.standard_normal((N_smc, d))
        ll_pool = _eval_z_log(Z_pool, "surr_smc_init")
        if int(np.sum(np.isfinite(ll_pool))) < max(8, N_smc // 4) and (evals + N_smc <= smc_cap) and (deadline is None or time.monotonic() < deadline):
            Z_ex = rng.standard_normal((N_smc, d))
            ll_ex = _eval_z_log(Z_ex, "surr_smc_init_refill")
            Zc, lc = np.vstack([Z_pool, Z_ex]), np.concatenate([ll_pool, ll_ex])
            fin_i = np.flatnonzero(np.isfinite(lc))
            if fin_i.size > 0:
                pick = fin_i[rng.integers(0, fin_i.size, size=N_smc)] if fin_i.size < N_smc else fin_i[:N_smc]
                Z_pool, ll_pool = Zc[pick].copy(), lc[pick].copy()

        if not np.any(np.isfinite(ll_pool)):
            return _finish_surr(_degenerate_result(
                names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
                elapsed_tot=time.monotonic() - t_start, stopped_reason="zero_mass",
                compute_batches=compute_batches,
                extra={
                    "sampler": "surrogate_smc_calib",
                    "surrogate_approximation": True,
                    "surrogate_audit": {"n_verified": 0, "fidelity_status": "verified_failed", "surrogate_warning": "zero finite likelihood support in prior"},
                },
            ))

        inv_sqrt_d = 1.0 / math.sqrt(max(d, 1))
        rw_lo, rw_hi = 0.03 * inv_sqrt_d, 4.0 * inv_sqrt_d
        beta = 0.0
        n_temps = 0
        rw_scale = 2.38 * inv_sqrt_d
        gamma_de = 2.38 / math.sqrt(max(2 * d, 1))
        smc_accs: list[float] = []
        hit_smc_wall = False

        while beta < 1.0 - 1e-7 and evals + N_smc <= smc_cap:
            if smc_wall_limit is not None and time.monotonic() >= smc_wall_limit:
                stopped_reason = "max_wall_s_smc"
                hit_smc_wall = True
                break
            n_temps += 1
            b_next = _solve_next_beta(ll_pool, beta, ess_frac * N_smc)
            db = b_next - beta
            _, w = _tempered_ess(ll_pool, db)
            beta = b_next

            _, _, L_cov = _cloud_chol(Z_pool, w)
            ref_pool = Z_pool[_systematic_resample(w, N_smc, rng, permute=True)].copy()
            anc = _systematic_resample(w, m_anc, rng, permute=True)
            Zc, llc = Z_pool[anc].copy(), ll_pool[anc].copy()

            traj_Z = np.empty((p_steps, m_anc, d), dtype=float)
            traj_ll = np.empty((p_steps, m_anc), dtype=float)
            step_accs: list[float] = []
            rw_step_accs: list[float] = []
            s_done = 0
            for s in range(p_steps):
                if deadline is not None and time.monotonic() >= deadline:
                    stopped_reason = "max_wall_s_smc"
                    hit_smc_wall = True
                    break
                if s % 2 == 1:
                    i1 = rng.integers(0, N_smc, size=m_anc)
                    i2 = (i1 + rng.integers(1, N_smc, size=m_anc)) % N_smc
                    gam = np.where(rng.random(m_anc) < 0.12, 1.0, gamma_de)[:, None]
                    Zp = Zc + gam * (ref_pool[i1] - ref_pool[i2]) + 1e-3 * rng.standard_normal((m_anc, d))
                else:
                    Zp = Zc + rw_scale * (rng.standard_normal((m_anc, d)) @ L_cov.T)
                llp = _eval_z_log(Zp, f"surr_smc_t{n_temps}_s{s + 1}")
                lp_old = _eval_logpost_tempered(Zc, llc, beta)
                lp_new = _eval_logpost_tempered(Zp, llp, beta)
                ok = _mh_accept(lp_old, lp_new, rng)
                if np.any(ok):
                    Zc[ok], llc[ok] = Zp[ok], llp[ok]
                acc_s = float(np.mean(ok))
                step_accs.append(acc_s)
                if s % 2 == 0:
                    rw_step_accs.append(acc_s)
                traj_Z[s], traj_ll[s] = Zc, llc
                s_done = s + 1
            if rw_step_accs:
                rw_scale = float(np.clip(rw_scale * math.exp(0.35 * (float(np.mean(rw_step_accs)) - 0.25)), rw_lo, rw_hi))
            if s_done == p_steps:
                Z_pool = traj_Z.reshape(N_smc, d)
                ll_pool = traj_ll.reshape(N_smc)
            elif s_done > 0:
                part_Z = traj_Z[:s_done].reshape(s_done * m_anc, d)
                part_ll = traj_ll[:s_done].reshape(s_done * m_anc)
                idx_pad = rng.integers(0, len(part_Z), size=N_smc)
                Z_pool, ll_pool = part_Z[idx_pad], part_ll[idx_pad]
            smc_accs.append(float(np.mean(step_accs)) if step_accs else 0.0)
            if verbose:
                el = time.monotonic() - t_start
                print(
                    f"[calib:surr-smc] t={n_temps} beta={beta:.3f} acc={smc_accs[-1]:.2f} "
                    f"med_ll={float(np.nanmedian(ll_pool)):.2f} evals={evals} elapsed={el:.1f}s",
                    flush=True,
                )
            if hit_smc_wall:
                break

        smc_wall_s = time.monotonic() - t_smc_start
        smc_evals = int(evals)
        reached_beta1 = bool(beta >= 1.0 - 1e-6)
        if not reached_beta1 and stopped_reason == "completed":
            stopped_reason = "smc_incomplete"

        # --- Phase 2: Noise-Aware Matérn-5/2 GP (Zero Dead Zone!) + Basin-Scaled Cliff Classifier ---
        def _fit_basin() -> tuple[_Matern52GP, _CliffClassifier, np.ndarray, np.ndarray, float, float, int]:
            Z_all = np.vstack(Z_log)
            ll_all = np.concatenate(ll_log)
            act_all = np.concatenate(is_active_log)
            fin = np.isfinite(ll_all)
            ll_max = float(np.max(ll_all[fin]))
            is_valid = fin & (ll_all >= ll_max - float(cliff_gap))
            in_basin = is_valid & (ll_all >= ll_max - float(basin_nats))
            # Include ALL finite admissible evaluations (clamping off-basin ring/walls smoothly below basin floor)
            # so active waves that discover a -50/-80 wall ALWAYS update the GP instead of getting dropped!
            Z_val = Z_all[is_valid]
            ll_val_raw = ll_all[is_valid]
            basin_sub = in_basin[is_valid]
            act_sub = act_all[is_valid]
            has_ring = bool(np.any(~basin_sub))
            ll_clamp_floor = ll_max - float(basin_nats) - 5.0
            y_val_clamped = np.maximum(ll_val_raw, ll_clamp_floor)
            gp_obj = _Matern52GP(
                Z_val,
                y_val_clamped,
                y_floor=(ll_clamp_floor if has_ring else None),
                noise_sd_init=1.5,
                max_fit_n=int(max_gp_fit_n),
                priority_mask=act_sub,
                basin_mask=basin_sub,
                rng=rng,
            )
            # Standardize cliff classifier in basin coordinates (not wide prior SD)
            Z_b_only = Z_all[in_basin] if int(np.sum(in_basin)) >= max(4, d + 1) else Z_val
            b_mu = np.mean(Z_b_only, axis=0)
            b_sd = np.maximum(np.std(Z_b_only, axis=0), 1e-3)
            clf_obj = _CliffClassifier(Z_all, is_valid, center=b_mu, scale=b_sd, max_n=1200, rng=rng)
            return gp_obj, clf_obj, Z_b_only, ll_all[in_basin] if np.any(in_basin) else ll_val_raw, ll_max, float(np.mean(is_valid)), int(np.sum(in_basin))

        gp, clf, Z_init_basin, y_init_basin, ll_max_all, valid_frac, n_basin_pts = _fit_basin()
        if len(Z_init_basin) < max(4, d + 1):
            return _finish_surr(_degenerate_result(
                names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
                elapsed_tot=time.monotonic() - t_start, stopped_reason="insufficient_valid_points",
                compute_batches=compute_batches,
                extra={
                    "sampler": "surrogate_smc_calib",
                    "surrogate_approximation": True,
                    "surrogate_audit": {"n_verified": 0, "fidelity_status": "verified_failed", "surrogate_warning": "insufficient finite valid points for GP surrogate"},
                },
            ))

        def _make_surr_ll(g_obj: _Matern52GP, c_obj: _CliffClassifier, v_pen: float) -> Callable[[np.ndarray], np.ndarray]:
            def _fn(Z_q: np.ndarray) -> np.ndarray:
                m, sd = g_obj.predict(Z_q, return_sd=True)
                # Hinged excess-variance penalty: zero distortion inside interior basin, pinches off extrapolation lobes
                excess_sd = np.maximum(0.0, sd - g_obj.train_sd_ref)
                return m - float(v_pen) * (excess_sd * excess_sd) + c_obj.log_valid_prob(Z_q)
            return _fn

        active_history: list[dict[str, Any]] = []
        n_aw = int(n_active_waves)
        ab = int(active_batch)
        for aw in range(n_aw):
            if active_wall_limit is not None and time.monotonic() >= active_wall_limit:
                stopped_reason = "max_wall_s_active"
                break
            surr_ll_w = _make_surr_ll(gp, clf, float(var_penalty_active))
            # Overdispersed init pool from basin (NOT sorted top-k noisy y)
            init_pool = Z_init_basin if len(Z_init_basin) <= 256 else Z_init_basin[rng.choice(len(Z_init_basin), size=256, replace=False)]
            mc_w = _sample_surrogate_mcmc(
                lambda z, fn_s=surr_ll_w: _std_norm_logpdf_sum(z) + fn_s(z),
                init_pool,
                n_groups=int(n_groups),
                chains_per_group=8,
                n_sweeps=420,
                burn=140,
                deadline=active_wall_limit,
                seed=seed + 41 * (aw + 1),
            )
            Z_cand = mc_w["Z_flat"]
            if len(Z_cand) == 0:
                break
            # Deduplicate rejected-move copies before selecting highest-SD active batch points
            _, uniq_idx = np.unique(np.round(Z_cand, 6), axis=0, return_index=True)
            Z_cand = Z_cand[uniq_idx]
            if len(Z_cand) > 1200:
                Z_cand = Z_cand[rng.choice(len(Z_cand), size=1200, replace=False)]
            _, sd_c = gp.predict(Z_cand, return_sd=True)
            n_hi_sd = max(1, min(ab // 4, len(Z_cand) // 2))
            n_post_pick = max(1, ab - n_hi_sd)
            hi_idx = np.argsort(sd_c)[::-1][:n_hi_sd]
            rem_idx = np.setdiff1d(np.arange(len(Z_cand)), hi_idx)
            if rem_idx.size > 0:
                p_idx = rng.choice(rem_idx, size=n_post_pick, replace=(n_post_pick > rem_idx.size))
                Z_batch = np.vstack([Z_cand[p_idx], Z_cand[hi_idx]])
            else:
                Z_batch = Z_cand[rng.choice(len(Z_cand), size=ab, replace=(ab > len(Z_cand)))]

            pred_batch = surr_ll_w(Z_batch)
            ll_batch = _eval_z_log(Z_batch, f"surr_active_w{aw + 1}", active_wave=True)
            cliff_cut_w = ll_max_all - float(cliff_gap)
            ok_b = np.isfinite(ll_batch) & (ll_batch >= cliff_cut_w)
            b_bias = float(np.mean(ll_batch[ok_b] - pred_batch[ok_b])) if np.any(ok_b) else None
            b_rmse = float(np.sqrt(np.mean((ll_batch[ok_b] - pred_batch[ok_b]) ** 2))) if np.any(ok_b) else None
            gp, clf, Z_init_basin, y_init_basin, ll_max_all, valid_frac, n_basin_pts = _fit_basin()
            loo_w = gp.loo_rmse()
            w_rec: dict[str, Any] = {
                "wave": aw + 1,
                "evals_cum": int(evals),
                "batch_size": int(len(Z_batch)),
                "admissible_frac": round(float(np.mean(ok_b)), 3),
                "pre_refit_bias": round(b_bias, 3) if (b_bias is not None and math.isfinite(b_bias)) else None,
                "pre_refit_rmse": round(b_rmse, 3) if (b_rmse is not None and math.isfinite(b_rmse)) else None,
                "post_refit_loo_rmse": round(loo_w, 3),
            }
            active_history.append(w_rec)
            if verbose:
                b_str = f"{b_bias:+.2f}" if b_bias is not None else "n/a"
                r_str = f"{b_rmse:.2f}" if b_rmse is not None else "n/a"
                print(
                    f"[calib:surr-act {aw + 1}/{n_aw}] evals={evals} pre_refit_bias={b_str} "
                    f"pre_refit_rmse={r_str} loo_rmse={loo_w:.2f}",
                    flush=True,
                )

        # --- Phase 3: Final Independent-Ensemble In-RAM Surrogate MCMC ---
        t_ram = time.monotonic()
        final_surr_ll = _make_surr_ll(gp, clf, float(var_penalty_final))
        init_pool_fin = Z_init_basin if len(Z_init_basin) <= 256 else Z_init_basin[rng.choice(len(Z_init_basin), size=256, replace=False)]
        fin_mc = _sample_surrogate_mcmc(
            lambda z: _std_norm_logpdf_sum(z) + final_surr_ll(z),
            init_pool_fin,
            n_groups=int(n_groups),
            chains_per_group=int(chains_per_group),
            n_sweeps=int(ram_sweeps),
            burn=int(ram_burn),
            deadline=ram_wall_limit,
            seed=seed + 999,
        )
        ram_wall_s = time.monotonic() - t_ram
        Z_flat = fin_mc["Z_flat"]
        if len(Z_flat) == 0:
            return _finish_surr(_degenerate_result(
                names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
                elapsed_tot=time.monotonic() - t_start, stopped_reason="max_wall_s_ram",
                compute_batches=compute_batches,
                extra={
                    "sampler": "surrogate_smc_calib",
                    "surrogate_approximation": True,
                    "surrogate_audit": {"n_verified": 0, "fidelity_status": "verified_failed", "surrogate_warning": "surrogate MCMC terminated before completing stationary sweeps"},
                },
            ))

        n_flat = len(Z_flat)
        post_Z_fin = fin_mc["post_Z"]
        pool_n = min(n_flat, max(int(n_post), 2000))
        if pool_n < n_flat:
            Z_pool_out, _, _, pool_mask = _select_ordered_chain_draws(post_Z_fin, pool_n, rng, return_mask=True)
        else:
            Z_pool_out, pool_mask = Z_flat, None
        X_pool_out = xf.to_theta(Z_pool_out)
        n_p_out = int(n_post)
        Z_post_out, post_group_ids, post_walker_ids = _select_ordered_chain_draws(
            post_Z_fin, n_p_out, rng, fin_mask=pool_mask,
        )
        X_post_out = xf.to_theta(Z_post_out)

        # --- Phase 4: Simulator Fidelity Verification Audit ---
        gp_noise_sd = float(gp.sn * gp.y_scale)
        n_ver = min(int(n_verify), len(Z_pool_out))
        if deadline is not None and time.monotonic() >= deadline and n_ver > 0:
            n_ver = 0
            stopped_reason = "max_wall_s_verify"
        surr_audit: dict[str, Any] = {
            "n_verified": int(n_ver),
            "independent_fresh_seed": bool(independent_fresh_eval and n_ver > 0),
            "n_basin_pts": int(n_basin_pts),
            "valid_frac": round(valid_frac, 4),
            "gp_fitted_noise_sd": round(gp_noise_sd, 3),
            "gp_lengthscale": round(float(gp.ls), 3),
            "gp_loo_rmse": round(gp.loo_rmse(), 3),
            "gp_chol_degraded": bool(gp.chol_degraded),
            "cliff_classifier_active": bool(clf.has_cliffs),
            "surr_vs_true_rmse": None,
            "surr_vs_true_sd": None,
            "surr_vs_true_bias": None,
            "true_med_ll": None,
            "true_q10_ll": None,
            "true_blowup_pct": None,
            "debias_ess_frac": None,
            "debias_pareto_k": None,
            "fidelity_status": "unverified",
            "surrogate_warning": "simulator verification skipped (n_verify=0 or wall limit reached)" if n_ver == 0 else None,
        }
        verify_evals = 0
        audit_degenerate = False
        if n_ver > 0:
            v_idx = rng.choice(len(Z_pool_out), size=n_ver, replace=False)
            Z_ver = Z_pool_out[v_idx]
            X_ver = X_pool_out[v_idx]
            pred_ver = final_surr_ll(Z_ver)
            ll_ver = _eval_fresh(xf.to_dict(X_ver), "surr_verify")
            verify_evals = int(n_ver)
            cliff_cut = ll_max_all - float(cliff_gap)
            fin_v = np.isfinite(ll_ver)
            ok_v = fin_v & (ll_ver >= cliff_cut)
            blowup_pct = round(100.0 * float(np.mean(~ok_v)), 2)
            hard_warns: list[str] = []
            soft_warns: list[str] = []
            if not np.any(ok_v):
                audit_degenerate = True
                s_rmse = s_sd = s_bias = t_med = t_q10 = db_pk = None
                db_ess_frac = 0.0
                hard_warns.append("all verification draws hit cliff/non-finite region")
            else:
                diff_v = ll_ver[ok_v] - pred_ver[ok_v]
                s_rmse = round(float(np.sqrt(np.mean(diff_v * diff_v))), 3)
                s_sd = round(float(np.std(diff_v)), 3)
                s_bias = round(float(np.mean(diff_v)), 3)
                t_med = round(float(np.median(ll_ver[ok_v])), 3)
                t_q10 = round(float(np.percentile(ll_ver[ok_v], 10)), 3)
                w_db = np.exp(diff_v - float(np.max(diff_v)))
                # Divide Kish ESS by ALL n_ver draws (invalid/cliff draws carry weight 0)
                db_ess_frac = round(float((np.sum(w_db) ** 2) / max(float(np.sum(w_db * w_db)), 1e-12)) / float(n_ver), 4)
                pk_raw = _pareto_khat(diff_v) if int(np.sum(ok_v)) >= 50 else float("nan")
                db_pk = round(float(pk_raw), 3) if math.isfinite(pk_raw) else None

                noise_ref = max(gp_noise_sd, 1.0)
                if blowup_pct > 20.0:
                    hard_warns.append(f"severe verification blowup rate ({blowup_pct:.1f}% > 20%)")
                elif blowup_pct > 5.0:
                    soft_warns.append(f"elevated verification blowup rate ({blowup_pct:.1f}% > 5%)")
                if s_sd > max(12.0, 4.0 * noise_ref) and db_ess_frac < 0.02:
                    hard_warns.append(f"severe surrogate shape mismatch (sd={s_sd:.2f}, debias_ess_frac={db_ess_frac:.3f})")
                elif s_sd > max(8.0, 3.0 * noise_ref):
                    soft_warns.append(f"elevated surrogate-vs-true error SD ({s_sd:.2f} nats)")
                if abs(s_bias) > max(5.0, 2.0 * noise_ref):
                    soft_warns.append(f"large surrogate-vs-true mean offset ({s_bias:+.2f} nats)")
            if gp.chol_degraded:
                soft_warns.append("GP Cholesky required fallback regularization")
            all_warns = hard_warns + soft_warns
            f_status = "verified_failed" if hard_warns else ("verified_warn" if soft_warns else "verified_ok")
            surr_audit.update({
                "surr_vs_true_rmse": s_rmse,
                "surr_vs_true_sd": s_sd,
                "surr_vs_true_bias": s_bias,
                "true_med_ll": t_med,
                "true_q10_ll": t_q10,
                "true_blowup_pct": blowup_pct,
                "debias_ess_frac": db_ess_frac,
                "debias_pareto_k": db_pk,
                "fidelity_status": f_status,
                "surrogate_warning": "; ".join(all_warns) if all_warns else None,
            })

    all_batches = compute_batches + fresh_batches
    elapsed_tot = time.monotonic() - t_start
    total_lik_evals = int(evals + verify_evals)
    if audit_degenerate:
        return _finish_surr(_degenerate_result(
            names, prior_draws, n_total_evals=total_lik_evals, n_lik_evals=total_lik_evals,
            elapsed_tot=elapsed_tot, stopped_reason="surrogate_verify_failed",
            compute_batches=all_batches,
            extra={"sampler": "surrogate_smc_calib", "surrogate_approximation": True, "surrogate_audit": surr_audit, "active_waves_history": active_history},
        ))

    rhats_vec = fin_mc["rhat_vec"]
    rhat_max_val = fin_mc["rhat_max"]
    ess_vec_s = fin_mc["ess_vec"]
    tail_ess_vec_s = fin_mc["tail_ess_vec"]
    ch_t = fin_mc["chains_t"]
    theta_ch_t = xf.to_theta(ch_t.reshape(-1, d)).reshape(ch_t.shape) if ch_t.size else np.empty((0, 0, d), dtype=float)
    raw_ess_vec_s = _vehtari_raw_ess_chains(theta_ch_t) if theta_ch_t.size else np.zeros(d, dtype=float)
    w_unif = np.full(len(X_pool_out), 1.0 / float(len(X_pool_out)), dtype=float)
    ess_by_param = {names[j]: round(float(ess_vec_s[j]), 2) for j in range(d)}
    tail_ess_by_param = {names[j]: round(float(tail_ess_vec_s[j]), 2) for j in range(d)}
    from v3.lib.calib import _round_sig
    mcse_by_param = {
        names[j]: (
            float(_round_sig(float(np.std(X_pool_out[:, j])) / math.sqrt(float(raw_ess_vec_s[j])), 6) or 0.0)
            if float(raw_ess_vec_s[j]) > 0.0
            else float("nan")
        )
        for j in range(d)
    }

    out: dict[str, Any] = {
        "sampler": "surrogate_smc_calib",
        "degenerate": False,
        "surrogate_approximation": True,
        "posterior_draws": {names[j]: X_post_out[:, j] for j in range(d)},
        "posterior_chain_ids": post_group_ids,
        "posterior_group_ids": post_group_ids,
        "posterior_walker_ids": post_walker_ids,
        "prior_draws": prior_draws,
        "all_draws": {names[j]: X_pool_out[:, j] for j in range(d)},
        "weights": w_unif,
        "ess": round(float(fin_mc["ess_min"]), 2),
        "ess_by_param": ess_by_param,
        "tail_ess_by_param": tail_ess_by_param,
        "mcse_by_param": mcse_by_param,
        "chain_loglik_agreement": fin_mc["chain_ll_agreement"],
        "n_total_evals": total_lik_evals,
        "n_lik_evals": total_lik_evals,
        "n_post": n_p_out,
        "n_unique_post": int(np.unique(X_post_out, axis=0).shape[0]),
        "pareto_k": None,
        "rhat_max": rhat_max_val,
        "rhat_by_param": {
            names[j]: (round(float(rhats_vec[j]), 4) if math.isfinite(float(rhats_vec[j])) else float(rhats_vec[j]))
            for j in range(d)
        },
        "stopped_reason": stopped_reason,
        "wall_seconds": round(elapsed_tot, 3),
        "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(total_lik_evals, 1), 3),
        "smc_telemetry": {
            "beta_final": round(float(beta), 6),
            "reached_beta1": reached_beta1,
            "n_temps": n_temps,
            "smc_evals": smc_evals,
            "smc_wall_s": round(smc_wall_s, 3),
            "mean_smc_acc": round(float(np.mean(smc_accs)) if smc_accs else 0.0, 4),
        },
        "mcmc_telemetry": {
            "n_groups": int(n_groups),
            "chains_per_group": max(4, int(chains_per_group) + (int(chains_per_group) % 2)),
            "ram_sweeps": int(fin_mc["sweeps_completed"]),
            "ram_burn": int(fin_mc["burn_applied"]),
            "ram_wall_s": round(ram_wall_s, 3),
            "ess_min": fin_mc["ess_min"],
            "ess_med": fin_mc["ess_med"],
            "tail_ess_min": fin_mc["tail_ess_min"],
            "tail_ess_med": fin_mc["tail_ess_med"],
            "group_split_rhat_max": fin_mc["rhat_groups"],
            "chain_split_rhat_max": fin_mc["rhat_chains"],
            "mean_acc": fin_mc["mean_acc"],
        },
        "surrogate_audit": surr_audit,
        "active_waves_history": active_history,
    }
    if all_batches:
        out["compute_telemetry"] = _aggregate_compute_telemetry(all_batches)
    return _finish_surr(out)


def _mh_accept_with_offset(
    lp_old: np.ndarray,
    lp_new: np.ndarray,
    log_q_ratio: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Metropolis-Hastings acceptance with optional non-symmetric Jacobian log_q_ratio (e.g. Snooker DE-MCz)."""
    n = len(lp_new)
    ok = np.zeros(n, dtype=bool)
    fin_new = np.isfinite(lp_new) & np.isfinite(log_q_ratio)
    if not np.any(fin_new):
        return ok
    fin_old = np.isfinite(lp_old)
    from_bad = fin_new & (~fin_old)
    if np.any(from_bad):
        ok[from_bad] = True
    both_fin = fin_new & fin_old
    if np.any(both_fin):
        diff = (lp_new[both_fin] - lp_old[both_fin]) + log_q_ratio[both_fin]
        u = rng.random(int(np.sum(both_fin)))
        ok[both_fin] = (diff >= 0.0) | (np.log(np.maximum(u, 1e-300)) < diff)
    return ok


def _parse_init_centers_to_z(
    init_centers: Any,
    xf: Any,
    names: list[str],
    d: int,
) -> np.ndarray | None:
    """Convert optional natural-scale `init_centers` (dict, list[dict], 1D/2D array) into (K, d) z-space."""
    if init_centers is None:
        return None
    rows: list[np.ndarray] = []
    if isinstance(init_centers, dict):
        rows.append(np.array([float(init_centers[nm]) for nm in names], dtype=float))
    elif isinstance(init_centers, (list, tuple)) and init_centers and isinstance(init_centers[0], dict):
        for item in init_centers:
            if isinstance(item, dict):
                rows.append(np.array([float(item[nm]) for nm in names], dtype=float))
    else:
        arr = np.asarray(init_centers, dtype=float)
        if arr.ndim == 1:
            if arr.size != d:
                raise ValueError(f"init_centers 1D length {arr.size} != prior dimension {d}")
            rows.append(arr)
        elif arr.ndim == 2:
            if arr.shape[1] != d:
                raise ValueError(f"init_centers shape {arr.shape} incompatible with prior dimension {d}")
            for i in range(arr.shape[0]):
                rows.append(arr[i])
        else:
            raise ValueError(f"Unsupported init_centers shape {arr.shape}")
    if not rows:
        return None
    X_c = np.vstack(rows)
    Z_c = xf.to_z(X_c)
    return np.clip(np.where(np.isfinite(Z_c), Z_c, 0.0), -5.5, 5.5)


def de_mcmc_ensemble(
    loglik_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None,
    priors: list[PriorSpec],
    *,
    n_replicates: int = 2,
    n_chains_per_rep: int | None = None,
    n_steps: int = 3600,
    burnin_frac: float = 0.30,
    thin: int = 1,
    n_post: int = 1000,
    snooker_prob: float = 0.10,
    subspace_prob: float = 0.50,
    mode_jump_prob: float = 0.10,
    jitter_scale: float = 1e-4,
    gamma: float | None = None,
    init_centers: Any = None,
    init_scale: float = 0.25,
    init_pilot_draws: int = 256,
    warmup_adapt_frac: float = 0.25,
    max_wall_s: float | None = None,
    eval_budget: int | None = None,
    seed: int = 42,
    workers: int = 1,
    verbose: bool = False,
    loglik_fn_spec: str | None = None,
    run_dir: str | Path | None = None,
    compute_mode: str = "env",
    chunk_size: int | None = None,
    cpu_seconds_threshold: float = 120.0,
    max_core_hours: float | None = None,
    diagnostics_out_path: str | Path | None = None,
    diagnostics_label: str = "H1",
    _compute_module: Any | None = None,
) -> dict[str, Any]:
    """High-dimensional Independent-Replicate Differential Evolution MCMC with Snooker DE-MCz moves.

    Designed for sharp, correlated 12-40D mechanistic ODE/SDE posteriors where global importance
    sampling (`amis_imis` / `tempered_smc_amis`) collapses (`ESS -> 1`, `pareto_k > 1`).

    Key properties (Issue #573):
      - Runs `n_replicates` strictly independent ensembles (distinct `SeedSequence` child streams,
        zero cross-replicate communication during initialization, burn-in, or stationary sampling).
      - Complementary-half vectorized DE-MC (ter Braak 2006) + exact-Jacobian Snooker DE-MCz
        (ter Braak & Vrugt 2008 Eq. 4) in exact probit-prior unconstrained space (`z ~ N(0, I)`).
      - Computes honest, non-flattened diagnostics: conservative max of per-walker split-R-hat and
        independent-replicate split-R-hat (`rhat_method="independent_replicates"` when `n_replicates>=2`),
        and dependence-aware bulk ESS (`min(walker_ess, W * replicate_mean_ess)`), plus tail ESS and MCSE.
      - Exports chronologically ordered, replicate-balanced posterior draws (`posterior_replicate_ids`,
        `posterior_chain_ids`, `posterior_walker_ids`, `replicate_counts`) ready for frozen `.npz` audits
        and emits `posterior_diagnostics.json` when `diagnostics_out_path` is provided.
    """
    if not priors:
        raise ValueError("de_mcmc_ensemble requires at least one PriorSpec")
    n_rep = int(n_replicates)
    if n_rep < 1:
        raise ValueError("de_mcmc_ensemble requires n_replicates >= 1")
    d = len(priors)
    if n_chains_per_rep is None:
        # DE-MCz archive + frozen preconditioning achieves high ESS and low R-hat with 16 chains/rep
        # (32 independent chains at n_replicates=2), balancing covariance estimation and sweep length.
        n_ch = 16
    else:
        n_ch = max(6, int(n_chains_per_rep))
    if n_ch % 2 == 1:
        n_ch += 1
    half = n_ch // 2  # >= 3 guarantees 3 distinct complementary walkers for Snooker DE-MCz
    n_sw = int(n_steps)
    if n_sw < 4:
        raise ValueError("de_mcmc_ensemble requires n_steps >= 4")
    bf = float(burnin_frac)
    if not (0.0 <= bf < 0.95):
        raise ValueError("de_mcmc_ensemble requires burnin_frac in [0.0, 0.95)")
    thin_step = max(1, int(thin))
    n_p_out = int(n_post)
    if n_p_out < 1:
        raise ValueError("de_mcmc_ensemble requires n_post >= 1")
    sp = float(snooker_prob)
    if not (0.0 <= sp <= 1.0):
        raise ValueError("de_mcmc_ensemble requires snooker_prob in [0.0, 1.0]")
    sub_p = float(subspace_prob)
    if not (0.0 <= sub_p <= 1.0):
        raise ValueError("de_mcmc_ensemble requires subspace_prob in [0.0, 1.0]")
    mjp = float(mode_jump_prob)
    if not (0.0 <= mjp <= 1.0):
        raise ValueError("de_mcmc_ensemble requires mode_jump_prob in [0.0, 1.0]")
    jit = max(0.0, float(jitter_scale))
    i_scale = max(1e-4, float(init_scale))
    pilot_n = max(0, int(init_pilot_draws))
    waf = float(np.clip(float(warmup_adapt_frac), 0.0, 0.5))
    if max_wall_s is not None and (not math.isfinite(float(max_wall_s)) or float(max_wall_s) <= 0.0):
        raise ValueError("de_mcmc_ensemble requires finite max_wall_s > 0 when set")
    if eval_budget is not None and int(eval_budget) < n_rep * n_ch:
        raise ValueError(f"de_mcmc_ensemble eval_budget={eval_budget} < initial walkers {n_rep * n_ch}")

    from v3.lib.calib import (
        _ProbitPriorTransform,
        _emit_posterior_sidecar,
        _make_loglik_evaluator,
        _round_sig,
        _tempered_ess,
        parallel_pool,
    )

    M_tot = n_rep * n_ch
    eff_chunk = int(chunk_size) if chunk_size is not None else max(1, min(256, max(M_tot // 4, 1)))
    _eval_loglik, compute_batches = _make_loglik_evaluator(
        loglik_fn,
        loglik_fn_spec=loglik_fn_spec,
        run_dir=run_dir,
        compute_mode=compute_mode,
        chunk_size=eff_chunk,
        cpu_seconds_threshold=cpu_seconds_threshold,
        max_core_hours=max_core_hours,
        purpose_prefix="de_mcmc_ensemble",
        _compute_module=_compute_module,
    )

    t_start = time.monotonic()
    deadline = (t_start + float(max_wall_s)) if max_wall_s is not None else None
    ss = np.random.SeedSequence(int(seed))
    child_seeds = ss.spawn(n_rep + 1)
    master_rng = np.random.default_rng(child_seeds[0])
    rep_rngs = [np.random.default_rng(cs) for cs in child_seeds[1:]]

    xf = _ProbitPriorTransform(priors)
    names = xf.names
    prior_draws = {p.name: p.sample(max(2000, n_p_out), master_rng) for p in priors}
    parsed_centers = _parse_init_centers_to_z(init_centers, xf, names, d)

    evals = 0

    def _eval_z(Z_in: np.ndarray, purpose: str) -> np.ndarray:
        nonlocal evals
        Z_2d = np.atleast_2d(np.asarray(Z_in, dtype=float))
        X_2d = xf.to_theta(Z_2d)
        th_dict = {names[j]: X_2d[:, j] for j in range(d)}
        vals = np.asarray(_eval_loglik(th_dict, purpose), dtype=float).ravel()
        if vals.size != len(Z_2d):
            raise ValueError(f"loglik_fn returned {vals.size} values for {len(Z_2d)} draws")
        evals += len(Z_2d)
        return np.where(np.isfinite(vals), vals, -np.inf)

    # Independent per-replicate initialization
    Z_cur = np.empty((n_rep, n_ch, d), dtype=float)
    ll_cur = np.full((n_rep, n_ch), -np.inf, dtype=float)
    init_evals = 0

    with parallel_pool(max_workers=(int(workers) if workers and int(workers) > 1 else None)):
        if parsed_centers is not None:
            n_c = len(parsed_centers)
            for r in range(n_rep):
                rg = rep_rngs[r]
                c_idx = np.arange(n_ch) % n_c if n_c >= n_rep else np.full(n_ch, r % n_c, dtype=int)
                if n_c >= n_rep:
                    # Distinct center offset per replicate when multiple centers provided
                    base_c = parsed_centers[(c_idx + r) % n_c]
                else:
                    base_c = parsed_centers[c_idx]
                scales = np.where(np.arange(n_ch) < (n_ch * 3) // 4, i_scale, 2.5 * i_scale)[:, None]
                Z_cur[r] = np.clip(base_c + scales * rg.standard_normal((n_ch, d)), -5.5, 5.5)
            ll_cur = _eval_z(Z_cur.reshape(-1, d), "demcmc_init_centers").reshape(n_rep, n_ch)
            init_evals = evals
        elif pilot_n > 0 and (eval_budget is None or eval_budget >= n_rep * (pilot_n + n_ch * 6)):
            Z_pil = np.stack([rep_rngs[r].standard_normal((pilot_n, d)) for r in range(n_rep)], axis=0)
            ll_pil = _eval_z(Z_pil.reshape(-1, d), "demcmc_init_pilot").reshape(n_rep, pilot_n)
            for r in range(n_rep):
                rg = rep_rngs[r]
                fin_r = np.isfinite(ll_pil[r])
                if int(np.sum(fin_r)) >= 2:
                    b_init = _solve_next_beta(ll_pil[r], 0.0, float(max(n_ch // 2, 4)))
                    _, w_init = _tempered_ess(ll_pil[r], b_init)
                    anc = _systematic_resample(w_init, n_ch, rg, permute=True)
                    scales = np.where(np.arange(n_ch) < (n_ch * 3) // 4, i_scale, 2.0 * i_scale)[:, None]
                    Z_cur[r] = np.clip(Z_pil[r, anc] + scales * rg.standard_normal((n_ch, d)), -5.5, 5.5)
                elif int(np.sum(fin_r)) == 1:
                    only_z = Z_pil[r, fin_r][0]
                    Z_cur[r] = np.clip(only_z[None, :] + i_scale * rg.standard_normal((n_ch, d)), -5.5, 5.5)
                else:
                    Z_cur[r] = rg.standard_normal((n_ch, d))
            ll_cur = _eval_z(Z_cur.reshape(-1, d), "demcmc_init_walkers").reshape(n_rep, n_ch)
            init_evals = evals
        else:
            for r in range(n_rep):
                Z_cur[r] = rep_rngs[r].standard_normal((n_ch, d))
            ll_cur = _eval_z(Z_cur.reshape(-1, d), "demcmc_init_prior").reshape(n_rep, n_ch)
            init_evals = evals

        # Repair any non-finite initial walkers strictly within their own replicate (<= 3 vectorized retries)
        for retry in range(3):
            bad_mask = ~np.isfinite(ll_cur)
            if not np.any(bad_mask):
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            if eval_budget is not None and evals + int(np.sum(bad_mask)) > int(eval_budget):
                break
            Z_fix_list: list[np.ndarray] = []
            fix_coords: list[tuple[int, int]] = []
            for r in range(n_rep):
                rg = rep_rngs[r]
                fin_idx = np.flatnonzero(np.isfinite(ll_cur[r]))
                bad_idx = np.flatnonzero(bad_mask[r])
                if bad_idx.size == 0:
                    continue
                if fin_idx.size > 0:
                    picks = rg.choice(fin_idx, size=bad_idx.size, replace=True)
                    cand = np.clip(
                        Z_cur[r, picks] + (0.15 * (0.5**retry)) * rg.standard_normal((bad_idx.size, d)),
                        -5.5, 5.5,
                    )
                else:
                    cand = rg.standard_normal((bad_idx.size, d))
                for k_i, w_i in enumerate(bad_idx):
                    Z_fix_list.append(cand[k_i])
                    fix_coords.append((r, int(w_i)))
            if not Z_fix_list:
                break
            ll_fix = _eval_z(np.vstack(Z_fix_list), f"demcmc_init_repair_{retry + 1}")
            for k_i, (r, w_i) in enumerate(fix_coords):
                if np.isfinite(ll_fix[k_i]):
                    Z_cur[r, w_i] = Z_fix_list[k_i]
                    ll_cur[r, w_i] = ll_fix[k_i]

        if not np.any(np.isfinite(ll_cur)):
            elapsed_tot = time.monotonic() - t_start
            out_deg = _degenerate_result(
                names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
                elapsed_tot=elapsed_tot, stopped_reason="zero_mass", compute_batches=compute_batches,
                extra={"sampler": "de_mcmc_ensemble", "rhat_method": "independent_replicates" if n_rep >= 2 else "split_chains"},
            )
            return _emit_posterior_sidecar(
                out_deg, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
            )

        gamma0 = float(gamma) if (gamma is not None and math.isfinite(float(gamma)) and float(gamma) > 0.0) else (2.38 / math.sqrt(max(2 * d, 1)))
        # Keep scale factor close to ter Braak's theoretical optimum (prevent cold-start descent from crushing gamma)
        gam_lo, gam_hi = 0.65 * gamma0, 1.60 * gamma0
        gammas = [gamma0 for _ in range(n_rep)]

        burn_target = int(round(bf * n_sw))
        # Burn-in phases strictly precede stationary draws:
        #   - outlier walker repair only in first 35% of burn-in (Vrugt et al. 2009 DREAM outlier handler)
        #   - mid-burnin eigenbasis refreshes at 40% & 70% of burn-in (speeds cold 20-35D contraction!)
        #   - gentle gamma + rw_scale adaptation during [35%, 90%] of burn-in (AFTER initial descent!)
        #   - at sw == burn_target, freeze each replicate's independent DE-MCz state archive `Z_arch[r]`,
        #     orthogonal eigenbasis `precond_chols[r]`, `gammas[r]`, and `rw_scales[r]` — NEVER updated
        #     again during stationary sampling -> 100% exact time-homogeneous detailed balance!
        outlier_end_sw = int(round(0.35 * burn_target)) if burn_target >= 10 else 0
        adapt_start_sw = int(round(0.35 * burn_target)) if burn_target >= 12 else (burn_target + 1)
        adapt_end_sw = int(round(0.92 * burn_target)) if burn_target >= 12 else 0
        mid_chol_sws = (
            {int(round(0.40 * burn_target)), int(round(0.70 * burn_target))}
            if (d >= 4 and burn_target >= 20)
            else set()
        )
        freeze_sw = burn_target if burn_target >= 8 else 0
        adapt_steps = max(outlier_end_sw, adapt_end_sw, freeze_sw)
        precond_chols: list[np.ndarray] | None = None
        frozen_archives: list[np.ndarray] | None = None
        full_rw_scale0 = 2.38 / math.sqrt(max(d, 1))
        rw_scales = [full_rw_scale0 for _ in range(n_rep)]
        rw_lo, rw_hi = 0.25 * full_rw_scale0, 2.50 * full_rw_scale0

        def _fit_rep_basis(win_sweeps: int) -> list[np.ndarray]:
            """Fit orthogonal principal-axis square root E_r = V_r * sqrt(lam_r) strictly per replicate.

            Accounts for burn-in autocorrelation via conservative shrinkage (`n_eff_est`) so high-D
            sample covariances never suffer Marchenko-Pastur eigenvalue distortion.
            """
            from v3.lib.calib import _regularize_cov, _shrink_cov

            basis_list: list[np.ndarray] = []
            for r_i in range(n_rep):
                wz = np.concatenate([x[r_i] for x in trace_Z_list[-win_sweeps:]], axis=0)
                wl = np.concatenate([y[r_i] for y in trace_ll_list[-win_sweeps:]], axis=0)
                fw = np.isfinite(wl)
                pts = wz[fw]
                if len(pts) >= max(d + 2, 12):
                    raw_cov = np.atleast_2d(np.cov(pts, rowvar=False))
                    # Burn-in states are correlated across sweeps (~10-40x), so shrink using realistic n_eff
                    n_eff_est = max(float(n_ch), float(len(pts)) / float(max(d, 10)))
                    cov_r = _regularize_cov(_shrink_cov(raw_cov, n_eff_est), min_eig_floor=1e-6, rel_eig_floor=0.005)
                    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_r + cov_r.T))
                    eigvals = np.maximum(eigvals, 1e-8)
                    Er = eigvecs * np.sqrt(eigvals)[None, :]
                else:
                    Er = np.eye(d, dtype=float)
                basis_list.append(Er)
            return basis_list

        trace_Z_list: list[np.ndarray] = []
        trace_ll_list: list[np.ndarray] = []
        de_accs: list[float] = []
        snooker_accs: list[float] = []
        stopped_reason = "n_steps"
        steps_done = 0

        for sw in range(1, n_sw + 1):
            if deadline is not None and time.monotonic() >= deadline:
                stopped_reason = "max_wall_s"
                break
            if eval_budget is not None and evals + M_tot > int(eval_budget):
                stopped_reason = "eval_budget"
                break

            rep_de_acc = [0.0 for _ in range(n_rep)]
            rep_de_cnt = [0 for _ in range(n_rep)]
            rep_rw_acc = [0.0 for _ in range(n_rep)]
            rep_rw_cnt = [0 for _ in range(n_rep)]
            sw_de_ok = 0
            sw_de_n = 0
            sw_sn_ok = 0
            sw_sn_n = 0

            # Stationary phase (sw > freeze_sw, frozen_archives & precond_chols strictly fixed):
            # 100% vectorized single-batch updates alternating 60% full-D preconditioned RW + 40% frozen-archive DE-MCz / Snooker!
            if frozen_archives is not None and sw > freeze_sw:
                if precond_chols is not None and (sw % 5 in (1, 2, 4)):
                    # Optimal Roberts-Rosenthal full-D whitened RW along frozen per-replicate eigenbasis
                    Z_prop_all = np.empty((n_rep, n_ch, d), dtype=float)
                    for r in range(n_rep):
                        rg = rep_rngs[r]
                        Lr = precond_chols[r]
                        eps = rg.standard_normal((n_ch, d))
                        Z_prop_all[r] = Z_cur[r] + rw_scales[r] * (eps @ Lr.T)
                    ll_prop_all = _eval_z(Z_prop_all.reshape(-1, d), f"demcmc_sw{sw}_rw").reshape(n_rep, n_ch)
                    for r in range(n_rep):
                        lp_old = _eval_logpost_tempered(Z_cur[r], ll_cur[r], 1.0)
                        lp_new = _eval_logpost_tempered(Z_prop_all[r], ll_prop_all[r], 1.0)
                        ok = _mh_accept(lp_old, lp_new, rep_rngs[r])
                        if np.any(ok):
                            Z_cur[r, ok], ll_cur[r, ok] = Z_prop_all[r, ok], ll_prop_all[r, ok]
                        sw_de_ok += int(np.sum(ok))
                        sw_de_n += n_ch
                else:
                    # Frozen-archive DE-MCz + exact-Jacobian Snooker DE-MCz (single vectorized batch!)
                    Z_prop_all = np.empty((n_rep, n_ch, d), dtype=float)
                    log_q_all = np.zeros((n_rep, n_ch), dtype=float)
                    is_sn_all = np.zeros((n_rep, n_ch), dtype=bool)
                    for r in range(n_rep):
                        rg = rep_rngs[r]
                        Z_ar = frozen_archives[r]
                        n_ar = len(Z_ar)
                        use_sn = (sp > 0.0) and (n_ar >= 3)
                        sn_flags = (rg.random(n_ch) < sp) if use_sn else np.zeros(n_ch, dtype=bool)
                        is_sn_all[r] = sn_flags
                        de_idx = np.flatnonzero(~sn_flags)
                        if de_idx.size > 0:
                            i1 = rg.integers(0, n_ar, size=de_idx.size)
                            i2 = (i1 + rg.integers(1, max(n_ar, 2), size=de_idx.size)) % n_ar
                            g_vec = np.where(rg.random(de_idx.size) < mjp, 1.0, gammas[r])[:, None]
                            noise = (jit * rg.standard_normal((de_idx.size, d))) if jit > 0.0 else 0.0
                            Z_prop_all[r, de_idx] = Z_cur[r, de_idx] + g_vec * (Z_ar[i1] - Z_ar[i2]) + noise
                        sn_idx = np.flatnonzero(sn_flags)
                        if sn_idx.size > 0:
                            for idx_w in sn_idx:
                                picks = rg.choice(n_ar, size=3, replace=False)
                                zs, zr1, zr2 = Z_ar[picks[0]], Z_ar[picks[1]], Z_ar[picks[2]]
                                u_vec = Z_cur[r, idx_w] - zs
                                norm_u = float(np.linalg.norm(u_vec))
                                if norm_u <= 1e-12 or not math.isfinite(norm_u):
                                    # Reject degenerate zero-norm Snooker proposals to preserve exact detailed balance
                                    Z_prop_all[r, idx_w] = Z_cur[r, idx_w]
                                    log_q_all[r, idx_w] = -np.inf
                                    continue
                                e_dir = u_vec / norm_u
                                zp1 = float(np.dot(zr1, e_dir))
                                zp2 = float(np.dot(zr2, e_dir))
                                gam_s = float(rg.uniform(1.2, 2.2))
                                zp = Z_cur[r, idx_w] + gam_s * (zp1 - zp2) * e_dir
                                norm_p = float(np.linalg.norm(zp - zs))
                                Z_prop_all[r, idx_w] = zp
                                if norm_p <= 1e-12 or not math.isfinite(norm_p):
                                    log_q_all[r, idx_w] = -np.inf
                                else:
                                    log_q_all[r, idx_w] = float(d - 1) * (math.log(norm_p) - math.log(norm_u))
                    ll_prop_all = _eval_z(Z_prop_all.reshape(-1, d), f"demcmc_sw{sw}_demcz").reshape(n_rep, n_ch)
                    for r in range(n_rep):
                        lp_old = _eval_logpost_tempered(Z_cur[r], ll_cur[r], 1.0)
                        lp_new = _eval_logpost_tempered(Z_prop_all[r], ll_prop_all[r], 1.0)
                        ok = _mh_accept_with_offset(lp_old, lp_new, log_q_all[r], rep_rngs[r])
                        if np.any(ok):
                            Z_cur[r, ok], ll_cur[r, ok] = Z_prop_all[r, ok], ll_prop_all[r, ok]
                        sn_m = is_sn_all[r]
                        de_m = ~sn_m
                        sw_de_ok += int(np.sum(ok[de_m]))
                        sw_de_n += int(np.sum(de_m))
                        sw_sn_ok += int(np.sum(ok[sn_m]))
                        sw_sn_n += int(np.sum(sn_m))
            elif precond_chols is not None and (sw % 2 == 0):
                # Mid-burnin eigenbasis-preconditioned sweep to accelerate high-D basin contraction
                Z_prop_all = np.empty((n_rep, n_ch, d), dtype=float)
                for r in range(n_rep):
                    rg = rep_rngs[r]
                    Lr = precond_chols[r]
                    eps = rg.standard_normal((n_ch, d))
                    Z_prop_all[r] = Z_cur[r] + rw_scales[r] * (eps @ Lr.T)
                ll_prop_all = _eval_z(Z_prop_all.reshape(-1, d), f"demcmc_sw{sw}_burn_rw").reshape(n_rep, n_ch)
                for r in range(n_rep):
                    lp_old = _eval_logpost_tempered(Z_cur[r], ll_cur[r], 1.0)
                    lp_new = _eval_logpost_tempered(Z_prop_all[r], ll_prop_all[r], 1.0)
                    ok = _mh_accept(lp_old, lp_new, rep_rngs[r])
                    if np.any(ok):
                        Z_cur[r, ok], ll_cur[r, ok] = Z_prop_all[r, ok], ll_prop_all[r, ok]
                    ok_r = int(np.sum(ok))
                    rep_rw_acc[r] += ok_r
                    rep_rw_cnt[r] += n_ch
                    sw_de_ok += ok_r
                    sw_de_n += n_ch
            else:
                for h_idx, (a0, a1, b0, b1) in enumerate(((0, half, half, n_ch), (half, n_ch, 0, half))):
                    na, nb = a1 - a0, b1 - b0
                    Z_prop = np.empty((n_rep, na, d), dtype=float)
                    log_q = np.zeros((n_rep, na), dtype=float)
                    is_sn_mask = np.zeros((n_rep, na), dtype=bool)

                    for r in range(n_rep):
                        rg = rep_rngs[r]
                        Za = Z_cur[r, a0:a1]
                        Zb = Z_cur[r, b0:b1]
                        use_sn = (sp > 0.0) and (nb >= 3)
                        sn_flags = (rg.random(na) < sp) if use_sn else np.zeros(na, dtype=bool)
                        is_sn_mask[r] = sn_flags

                        de_idx = np.flatnonzero(~sn_flags)
                        if de_idx.size > 0:
                            i1 = rg.integers(0, nb, size=de_idx.size)
                            i2 = (i1 + rg.integers(1, nb, size=de_idx.size)) % nb
                            diff_mat = Zb[i1] - Zb[i2]
                            use_sub = (d >= 4) and (sub_p > 0.0) and (rg.random() < sub_p)
                            if use_sub:
                                max_k = max(2, min(d - 1, max(3, d // 3)))
                                k_sub = int(rg.integers(1, max_k + 1))
                                sub_dims = rg.choice(d, size=k_sub, replace=False)
                                g_sub = 2.38 / math.sqrt(max(2 * k_sub, 1))
                                scale_rel = gammas[r] / max(gamma0, 1e-12)
                                g_vec = np.where(rg.random(de_idx.size) < mjp, 1.0, g_sub * scale_rel)[:, None]
                                prop_sub = Za[de_idx].copy()
                                step_sub = g_vec * diff_mat[:, sub_dims]
                                if jit > 0.0:
                                    step_sub = step_sub + jit * rg.standard_normal((de_idx.size, k_sub))
                                prop_sub[:, sub_dims] += step_sub
                                Z_prop[r, de_idx] = prop_sub
                            else:
                                g_vec = np.where(rg.random(de_idx.size) < mjp, 1.0, gammas[r])[:, None]
                                noise = (jit * rg.standard_normal((de_idx.size, d))) if jit > 0.0 else 0.0
                                Z_prop[r, de_idx] = Za[de_idx] + g_vec * diff_mat + noise

                        sn_idx = np.flatnonzero(sn_flags)
                        if sn_idx.size > 0:
                            for idx_a in sn_idx:
                                picks = rg.choice(nb, size=3, replace=False)
                                zs, zr1, zr2 = Zb[picks[0]], Zb[picks[1]], Zb[picks[2]]
                                u_vec = Za[idx_a] - zs
                                norm_u = float(np.linalg.norm(u_vec))
                                if norm_u <= 1e-12 or not math.isfinite(norm_u):
                                    # Reject degenerate zero-norm Snooker proposals to preserve exact detailed balance
                                    Z_prop[r, idx_a] = Za[idx_a]
                                    log_q[r, idx_a] = -np.inf
                                    continue
                                e_dir = u_vec / norm_u
                                zp1 = float(np.dot(zr1, e_dir))
                                zp2 = float(np.dot(zr2, e_dir))
                                gam_s = float(rg.uniform(1.2, 2.2))
                                zp = Za[idx_a] + gam_s * (zp1 - zp2) * e_dir
                                norm_p = float(np.linalg.norm(zp - zs))
                                Z_prop[r, idx_a] = zp
                                if norm_p <= 1e-12 or not math.isfinite(norm_p):
                                    log_q[r, idx_a] = -np.inf
                                else:
                                    log_q[r, idx_a] = float(d - 1) * (math.log(norm_p) - math.log(norm_u))

                    ll_prop = _eval_z(Z_prop.reshape(-1, d), f"demcmc_sw{sw}_h{h_idx + 1}").reshape(n_rep, na)

                    for r in range(n_rep):
                        lp_old = _eval_logpost_tempered(Z_cur[r, a0:a1], ll_cur[r, a0:a1], 1.0)
                        lp_new = _eval_logpost_tempered(Z_prop[r], ll_prop[r], 1.0)
                        ok = _mh_accept_with_offset(lp_old, lp_new, log_q[r], rep_rngs[r])
                        if np.any(ok):
                            Z_sub, ll_sub = Z_cur[r, a0:a1], ll_cur[r, a0:a1]
                            Z_sub[ok], ll_sub[ok] = Z_prop[r, ok], ll_prop[r, ok]
                            Z_cur[r, a0:a1], ll_cur[r, a0:a1] = Z_sub, ll_sub
                        sn_m = is_sn_mask[r]
                        de_m = ~sn_m
                        n_de_r = int(np.sum(de_m))
                        n_sn_r = int(np.sum(sn_m))
                        if n_de_r > 0:
                            ok_de_r = int(np.sum(ok[de_m]))
                            rep_de_acc[r] += ok_de_r
                            rep_de_cnt[r] += n_de_r
                            sw_de_ok += ok_de_r
                            sw_de_n += n_de_r
                        if n_sn_r > 0:
                            sw_sn_ok += int(np.sum(ok[sn_m]))
                            sw_sn_n += n_sn_r

            # Strictly burn-in-only outlier walker replacement (within each independent replicate!)
            if outlier_end_sw > 0 and sw <= outlier_end_sw and sw % 10 == 0:
                for r in range(n_rep):
                    lp_r = _eval_logpost_tempered(Z_cur[r], ll_cur[r], 1.0)
                    fin_r = np.isfinite(lp_r)
                    if int(np.sum(fin_r)) < max(4, n_ch // 2):
                        continue
                    q25, q50, q75 = np.quantile(lp_r[fin_r], [0.25, 0.50, 0.75])
                    iqr = max(float(q75 - q25), 1.0)
                    out_idx = np.flatnonzero((~fin_r) | (lp_r < q25 - 2.0 * iqr))
                    good_idx = np.flatnonzero(fin_r & (lp_r >= q50))
                    if out_idx.size > 0 and good_idx.size > 0:
                        donors = rep_rngs[r].choice(good_idx, size=out_idx.size, replace=True)
                        Z_cur[r, out_idx] = Z_cur[r, donors].copy()
                        ll_cur[r, out_idx] = ll_cur[r, donors].copy()

            # Strictly bounded mid-burnin scale adaptation (frozen BEFORE stationary draws begin)
            if adapt_start_sw <= sw <= adapt_end_sw:
                for r in range(n_rep):
                    if gamma is None and rep_de_cnt[r] > 0:
                        acc_r = rep_de_acc[r] / float(rep_de_cnt[r])
                        gammas[r] = float(np.clip(gammas[r] * math.exp(0.15 * (acc_r - 0.25)), gam_lo, gam_hi))
                    if rep_rw_cnt[r] > 0:
                        acc_rw_r = rep_rw_acc[r] / float(rep_rw_cnt[r])
                        rw_scales[r] = float(np.clip(rw_scales[r] * math.exp(0.15 * (acc_rw_r - 0.24)), rw_lo, rw_hi))

            steps_done = sw
            if sw_de_n > 0:
                de_accs.append(sw_de_ok / float(sw_de_n))
            if sw_sn_n > 0:
                snooker_accs.append(sw_sn_ok / float(sw_sn_n))
            trace_Z_list.append(Z_cur.copy())
            trace_ll_list.append(ll_cur.copy())

            if sw in mid_chol_sws and len(trace_Z_list) >= 8:
                precond_chols = _fit_rep_basis(max(8, len(trace_Z_list) // 3))

            # At end of burn-in (sw == freeze_sw), freeze each replicate's independent archive & eigenbasis
            # using strictly the converged tail third of burn-in (never polluted by cold initial tail draws!)
            if freeze_sw > 0 and sw == freeze_sw and len(trace_Z_list) >= 6:
                win_f = max(6, len(trace_Z_list) // 3)
                if d >= 2:
                    precond_chols = _fit_rep_basis(win_f)
                arch_list: list[np.ndarray] = []
                for r_i in range(n_rep):
                    wz = np.concatenate([x[r_i] for x in trace_Z_list[-win_f:]], axis=0)
                    wl = np.concatenate([y[r_i] for y in trace_ll_list[-win_f:]], axis=0)
                    fw = np.isfinite(wl)
                    pts = wz[fw] if int(np.sum(fw)) >= 4 else Z_cur[r_i].copy()
                    if len(pts) > 1024:
                        pick_a = np.linspace(0, len(pts) - 1, num=1024, dtype=int)
                        pts = pts[pick_a]
                    arch_list.append(pts.copy())
                frozen_archives = arch_list

            if verbose and (sw % max(1, n_sw // 8) == 0 or sw == n_sw):
                el = time.monotonic() - t_start
                a_de = de_accs[-1] if de_accs else 0.0
                print(
                    f"[calib:de-mcmc] sw={sw}/{n_sw} acc_de={a_de:.2f} "
                    f"med_ll={float(np.nanmedian(ll_cur)):.2f} evals={evals} elapsed={el:.1f}s",
                    flush=True,
                )

    elapsed_tot = time.monotonic() - t_start
    # Strictly discard ALL adapted sweeps AND burn-in sweeps
    burn_applied = max(adapt_steps, int(round(bf * steps_done)))
    if steps_done <= burn_applied:
        out_deg_b = _degenerate_result(
            names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
            elapsed_tot=elapsed_tot, stopped_reason=stopped_reason, compute_batches=compute_batches,
            extra={"sampler": "de_mcmc_ensemble", "rhat_method": "independent_replicates" if n_rep >= 2 else "split_chains"},
        )
        return _emit_posterior_sidecar(
            out_deg_b, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )

    trace_Z = np.stack(trace_Z_list, axis=0)   # (S_done, R, W, d)
    trace_ll = np.stack(trace_ll_list, axis=0)  # (S_done, R, W)
    post_Z = trace_Z[burn_applied::thin_step]
    post_ll = trace_ll[burn_applied::thin_step]
    fin_post = np.isfinite(post_ll)
    if not np.any(fin_post):
        out_deg_p = _degenerate_result(
            names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
            elapsed_tot=elapsed_tot, stopped_reason="zero_mass", compute_batches=compute_batches,
            extra={"sampler": "de_mcmc_ensemble", "rhat_method": "independent_replicates" if n_rep >= 2 else "split_chains"},
        )
        return _emit_posterior_sidecar(
            out_deg_p, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )

    # Honest walker-level + independent-replicate diagnostics strictly over complete stationary walkers
    S_kept = post_Z.shape[0]
    chains_all = np.transpose(post_Z, (1, 2, 0, 3)).reshape(M_tot, S_kept, d)
    ll_chains = np.transpose(post_ll, (1, 2, 0)).reshape(M_tot, S_kept)
    valid_chain_mask = np.all(np.isfinite(ll_chains), axis=1)
    valid_rep_mask = valid_chain_mask.reshape(n_rep, n_ch)
    valid_walkers_per_rep = [int(np.sum(valid_rep_mask[r])) for r in range(n_rep)]
    all_reps_valid = all(cnt > 0 for cnt in valid_walkers_per_rep)

    if not all_reps_valid:
        out_deg_rep = _degenerate_result(
            names, prior_draws, n_total_evals=evals, n_lik_evals=evals,
            elapsed_tot=elapsed_tot, stopped_reason="replicate_collapsed", compute_batches=compute_batches,
            extra={
                "sampler": "de_mcmc_ensemble",
                "rhat_method": "independent_replicates" if n_rep >= 2 else "split_chains",
                "valid_walkers_per_rep": valid_walkers_per_rep,
            },
        )
        return _emit_posterior_sidecar(
            out_deg_rep, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
        )

    chains_diag = chains_all[valid_chain_mask]
    ess_walker_vec, _, _ = _vehtari_bulk_ess_chains(chains_diag)
    tail_ess_vec, tail_ess_min, tail_ess_med = _vehtari_tail_ess_chains(chains_diag)
    theta_chains_diag = xf.to_theta(chains_diag.reshape(-1, d)).reshape(chains_diag.shape)
    raw_ess_vec = _vehtari_raw_ess_chains(theta_chains_diag)
    rhat_walker_vec = _vehtari_split_rhat_per_param(chains_diag)

    chain_ll_agreement = _compute_chain_loglik_agreement(
        ll_chains, chains_all, group_size=n_ch, density_kind="exact_loglik",
    )

    if n_rep >= 2:
        rep_means_seq = np.empty((n_rep, S_kept, d), dtype=float)
        for r in range(n_rep):
            vw_r = np.flatnonzero(valid_rep_mask[r])
            rep_means_seq[r] = np.mean(post_Z[:, r, vw_r, :], axis=1)
        rhat_rep_vec = _vehtari_split_rhat_per_param(rep_means_seq)
        ess_rep_mean_vec, _, _ = _vehtari_bulk_ess_chains(rep_means_seq)
        min_valid_w = min(valid_walkers_per_rep)
        rhats_vec = _conservative_rhat_max(rhat_walker_vec, rhat_rep_vec)
        ess_vec = np.minimum(ess_walker_vec, float(min_valid_w) * ess_rep_mean_vec)
        rep_means = np.mean(rep_means_seq, axis=1)
        pooled_sd = np.maximum(np.std(chains_diag.reshape(-1, d), axis=0), 1e-12)
        max_rep_zdiff = float(np.max(np.ptp(rep_means, axis=0) / pooled_sd))
        rhat_method = "independent_replicates"
    else:
        rhat_rep_vec = rhat_walker_vec.copy()
        ess_vec = ess_walker_vec.copy()
        rhats_vec = rhat_walker_vec.copy()
        max_rep_zdiff = 0.0
        rhat_method = "split_chains"

    ess_min = float(np.min(ess_vec)) if d else 0.0
    ess_med = float(np.median(ess_vec)) if d else 0.0
    rhat_max_val = _reduce_rhat_max(rhats_vec)
    rhat_walker_max = _reduce_rhat_max(rhat_walker_vec)
    rhat_rep_max = _reduce_rhat_max(rhat_rep_vec)

    # Walker-stratified, chronologically ordered, replicate-balanced export strictly from complete valid walkers.
    # Stratifying across valid walkers prevents deterministic linspace aliasing onto a single walker while
    # sorting selected (sweep, walker) pairs chronologically preserves first-half vs second-half stationarity.
    base_q, rem_q = divmod(n_p_out, n_rep)
    sel_X_parts: list[np.ndarray] = []
    sel_rep_parts: list[np.ndarray] = []
    sel_wk_parts: list[np.ndarray] = []
    flat_X_parts: list[np.ndarray] = []
    flat_ll_parts: list[np.ndarray] = []
    replicate_counts: dict[str, int] = {str(r): 0 for r in range(n_rep)}
    for r in range(n_rep):
        vw_r = np.flatnonzero(valid_rep_mask[r])
        Z_valid_r = post_Z[:, r, vw_r, :].reshape(-1, d)
        ll_valid_r = post_ll[:, r, vw_r].reshape(-1)
        flat_X_parts.append(xf.to_theta(Z_valid_r))
        flat_ll_parts.append(ll_valid_r)

        k_take = base_q + (1 if r < rem_q else 0)
        if k_take <= 0:
            continue
        rg_r = rep_rngs[r]
        n_vw = int(vw_r.size)
        q_w, rem_w = divmod(k_take, n_vw)
        w_perm = rg_r.permutation(n_vw)
        sw_picks_list: list[np.ndarray] = []
        wk_picks_list: list[np.ndarray] = []
        for rank_i, pos_w in enumerate(w_perm):
            k_w = q_w + (1 if rank_i < rem_w else 0)
            if k_w <= 0:
                continue
            w_orig = int(vw_r[pos_w])
            if k_w <= S_kept:
                sw_w = rg_r.choice(S_kept, size=k_w, replace=False)
            else:
                extra_w = rg_r.integers(0, S_kept, size=k_w - S_kept)
                sw_w = np.concatenate([np.arange(S_kept, dtype=int), extra_w])
            sw_picks_list.append(sw_w)
            wk_picks_list.append(np.full(k_w, w_orig, dtype=int))
        sw_all = np.concatenate(sw_picks_list)
        wk_all = np.concatenate(wk_picks_list)
        chron_ord = np.lexsort((wk_all, sw_all))
        sw_all = sw_all[chron_ord]
        wk_all = wk_all[chron_ord]
        sel_X_parts.append(xf.to_theta(post_Z[sw_all, r, wk_all, :]))
        sel_rep_parts.append(np.full(k_take, r, dtype=int))
        sel_wk_parts.append(r * n_ch + wk_all)
        replicate_counts[str(r)] = int(k_take)

    X_post_out = np.vstack(sel_X_parts)
    post_rep_ids = np.concatenate(sel_rep_parts)
    post_walker_ids = np.concatenate(sel_wk_parts)

    flat_X = np.vstack(flat_X_parts)
    flat_ll = np.concatenate(flat_ll_parts)
    n_flat = len(flat_X)
    w_unif = np.full(n_flat, 1.0 / float(n_flat), dtype=float)

    ess_by_param = {names[j]: round(float(ess_vec[j]), 2) for j in range(d)}
    tail_ess_by_param = {names[j]: round(float(tail_ess_vec[j]), 2) for j in range(d)}
    eff_raw_ess = np.minimum(raw_ess_vec, ess_vec) if (n_rep >= 2 and all_reps_valid) else raw_ess_vec
    mcse_by_param = {
        names[j]: (
            float(_round_sig(float(np.std(flat_X[:, j])) / math.sqrt(float(eff_raw_ess[j])), 6) or 0.0)
            if float(eff_raw_ess[j]) > 0.0
            else float("nan")
        )
        for j in range(d)
    }

    de_kept = de_accs[burn_applied:] if len(de_accs) > burn_applied else de_accs
    sn_kept = snooker_accs[burn_applied:] if len(snooker_accs) > burn_applied else snooker_accs
    out: dict[str, Any] = {
        "sampler": "de_mcmc_ensemble",
        "rhat_method": rhat_method,
        "degenerate": False,
        "posterior_draws": {names[j]: X_post_out[:, j] for j in range(d)},
        "posterior_replicate_ids": post_rep_ids,
        "posterior_chain_ids": post_rep_ids if n_rep >= 2 else post_walker_ids,
        "posterior_group_ids": post_rep_ids,
        "posterior_walker_ids": post_walker_ids,
        "replicate_counts": replicate_counts,
        "prior_draws": prior_draws,
        "all_draws": {names[j]: flat_X[:, j] for j in range(d)},
        "weights": w_unif,
        "ess": round(ess_min, 2),
        "ess_min": round(ess_min, 2),
        "ess_median": round(ess_med, 2),
        "ess_by_param": ess_by_param,
        "tail_ess_min": round(tail_ess_min, 2),
        "tail_ess_median": round(tail_ess_med, 2),
        "tail_ess_by_param": tail_ess_by_param,
        "mcse_by_param": mcse_by_param,
        "chain_loglik_agreement": chain_ll_agreement,
        "n_total_evals": int(evals),
        "n_lik_evals": int(evals),
        "n_post": int(len(X_post_out)),
        "n_unique_post": int(np.unique(X_post_out, axis=0).shape[0]),
        "pareto_k": None,
        "rhat_max": rhat_max_val,
        "rhat_by_param": {
            names[j]: (round(float(rhats_vec[j]), 4) if math.isfinite(float(rhats_vec[j])) else float(rhats_vec[j]))
            for j in range(d)
        },
        "stopped_reason": stopped_reason,
        "wall_seconds": round(elapsed_tot, 3),
        "sec_per_1k_evals": round(1000.0 * elapsed_tot / max(evals, 1), 3),
        "mcmc_telemetry": {
            "n_replicates": n_rep,
            "n_chains_per_rep": n_ch,
            "n_chains_total": M_tot,
            "n_valid_chains": int(np.sum(valid_chain_mask)),
            "init_evals": int(init_evals),
            "steps_completed": int(steps_done),
            "burnin_steps": int(burn_applied),
            "adapt_steps": int(adapt_steps),
            "thin": int(thin_step),
            "kept_sweeps": int(S_kept),
            "gamma_final": [round(float(g), 4) for g in gammas],
            "ess_min": round(ess_min, 2),
            "ess_med": round(ess_med, 2),
            "tail_ess_min": round(tail_ess_min, 2),
            "tail_ess_med": round(tail_ess_med, 2),
            "walker_split_rhat_max": rhat_walker_max,
            "replicate_split_rhat_max": rhat_rep_max,
            "max_replicate_zdiff": round(max_rep_zdiff, 4) if math.isfinite(max_rep_zdiff) else None,
            "acc_de": round(float(np.mean(de_kept)) if de_kept else 0.0, 3),
            "acc_snooker": round(float(np.mean(sn_kept)) if sn_kept else 0.0, 3),
            "med_loglik": round(float(np.nanmedian(flat_ll)), 3),
        },
    }
    if compute_batches:
        out["compute_telemetry"] = _aggregate_compute_telemetry(compute_batches)
    return _emit_posterior_sidecar(
        out, priors, diagnostics_out_path=diagnostics_out_path, diagnostics_label=diagnostics_label, seed=seed
    )
