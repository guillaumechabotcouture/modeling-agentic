"""Competing-hypothesis Bayesian stacking, structural-ensemble PSA, and structural EVPI.

Domain-agnostic primitives for Deep Research Mode (`--mode deep`) in modeling-agentic v3:
  - log_pred_from_intervals: proper Gaussian / log-Gaussian predictive log-density from (obs, median, ci_low, ci_high)
  - bayesian_stacking_weights: Yao-Vehtari-Simpson-Gelman (2018) convex stacking over the simplex
  - structural_variance_decomposition: Law of Total Variance separating within-model (parametric)
    from between-model (structural) uncertainty
  - combine_ensemble_psa: mixes paired cost/effectiveness draws across K structural hypotheses,
    computing ensemble frontier/CEAC/CEAF/EVPI, Value of Resolving Structural Uncertainty
    (EVPI_structure), per-hypothesis decision concordance, and minimax-regret strategy
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, special

from v3.lib import cea


def log_pred_from_intervals(
    observed: Sequence[float] | np.ndarray,
    modeled_median: Sequence[float] | np.ndarray,
    ci_low: Sequence[float] | np.ndarray,
    ci_high: Sequence[float] | np.ndarray,
    *,
    log_scale: bool = False,
    min_sd: float = 1e-6,
) -> np.ndarray:
    """Compute per-observation proper predictive log-density from 95% predictive intervals.

    Uses Gaussian approximation `sd = (hi - lo) / (2 * 1.959964)` (on natural or log scale for positive
    epidemiological counts/rates) — strictly proper scoring rule that penalizes both bias AND
    over-inflated noise-sponge predictive intervals.
    """
    obs = np.asarray(observed, dtype=float)
    med = np.asarray(modeled_median, dtype=float)
    lo = np.asarray(ci_low, dtype=float)
    hi = np.asarray(ci_high, dtype=float)
    if not (obs.shape == med.shape == lo.shape == hi.shape):
        raise ValueError("observed, modeled_median, ci_low, ci_high must have identical shapes")

    z95 = 2.0 * 1.959963984540054
    if log_scale:
        eps = 1e-9
        y = np.log(np.maximum(obs, eps))
        mu = np.log(np.maximum(med, eps))
        sd = np.maximum((np.log(np.maximum(hi, eps)) - np.log(np.maximum(lo, eps))) / z95, min_sd)
        # Include Jacobian -log(obs) so log-scale scores are comparable on observation scale
        lp = -0.5 * math.log(2.0 * math.pi) - np.log(sd) - 0.5 * ((y - mu) / sd) ** 2 - y
    else:
        sd = np.maximum((hi - lo) / z95, min_sd)
        lp = -0.5 * math.log(2.0 * math.pi) - np.log(sd) - 0.5 * ((obs - med) / sd) ** 2
    return lp


def bayesian_stacking_weights(
    log_pred_matrix: np.ndarray,
    *,
    model_names: Sequence[str] | None = None,
    dirichlet_reg: float = 0.0,
) -> dict[str, Any]:
    """Compute Yao-Vehtari-Simpson-Gelman (2018) Bayesian stacking weights over the K-simplex.

    Parameters
    ----------
    log_pred_matrix : ndarray of shape (N, K)
        Out-of-sample (strictly pre-holdout rolling-origin / CV!) predictive log-densities
        `log p(y_i | y_{-i}, M_k)` for N validation points across K competing hypotheses.
    model_names : optional sequence of str, length K
    dirichlet_reg : float >= 0
        Optional weak symmetric Dirichlet log-prior regularization (`alpha = 1 + dirichlet_reg`)
        for numerical smoothing when N is small (0.0 = exact unregularized stacking).
    """
    L = np.asarray(log_pred_matrix, dtype=float)
    if L.ndim != 2 or L.shape[0] < 1 or L.shape[1] < 1:
        raise ValueError(f"log_pred_matrix must be 2D (N, K) with N>=1, K>=1, got {L.shape}")
    N, K = L.shape
    names = [str(m) for m in model_names] if model_names is not None else [f"H{k + 1}" for k in range(K)]
    if len(names) != K:
        raise ValueError("len(model_names) must match K")

    if K == 1:
        return {
            "weights": {names[0]: 1.0},
            "weight_vector": [1.0],
            "stacked_lpd": float(np.sum(L[:, 0])),
            "member_lpd": {names[0]: float(np.sum(L[:, 0]))},
            "effective_n_models": 1.0,
            "converged": True,
        }

    # Shift each row by its max for numerical stability without changing the maximizer
    row_max = np.max(L, axis=1, keepdims=True)
    P = np.exp(np.clip(L - row_max, -700.0, 0.0))  # (N, K), entries in (0, 1]

    def _neg_obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        w_safe = np.clip(w, 1e-12, 1.0)
        mix = P @ w_safe  # (N,)
        val = -float(np.sum(np.log(np.maximum(mix, 1e-300))))
        grad = -(P.T @ (1.0 / np.maximum(mix, 1e-300)))
        if dirichlet_reg > 0.0:
            val -= dirichlet_reg * float(np.sum(np.log(w_safe)))
            grad -= dirichlet_reg / w_safe
        return val, grad

    w0 = np.full(K, 1.0 / K, dtype=float)
    bounds = [(0.0, 1.0)] * K
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(K)}]
    res = optimize.minimize(
        lambda w: _neg_obj_and_grad(w)[0],
        w0,
        jac=lambda w: _neg_obj_and_grad(w)[1],
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    w_sum = float(np.sum(w_opt))
    w_opt = (w_opt / w_sum) if w_sum > 0 else w0

    # Exact stacked log predictive density on original scale
    stacked_row_lpd = row_max[:, 0] + np.log(np.maximum(P @ w_opt, 1e-300))
    stacked_lpd = float(np.sum(stacked_row_lpd))
    eff_k = float(1.0 / max(np.sum(w_opt ** 2), 1e-12))

    # Also compute pseudo-BMA weights for diagnostic transparency
    col_sums = np.sum(L, axis=0)
    pbma = np.exp(col_sums - special.logsumexp(col_sums))

    return {
        "weights": {names[k]: round(float(w_opt[k]), 4) for k in range(K)},
        "weight_vector": [float(x) for x in w_opt],
        "pseudo_bma_weights": {names[k]: round(float(pbma[k]), 4) for k in range(K)},
        "stacked_lpd": round(stacked_lpd, 4),
        "member_lpd": {names[k]: round(float(col_sums[k]), 4) for k in range(K)},
        "effective_n_models": round(eff_k, 3),
        "converged": bool(res.success),
    }


def structural_variance_decomposition(
    member_draws: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
) -> dict[str, float]:
    """Exact Law-of-Total-Variance decomposition into within-model (parametric) vs between-model (structural)."""
    keys = [k for k in weights if float(weights[k]) > 0 and k in member_draws]
    if not keys:
        raise ValueError("weights and member_draws share no positive-weight models")
    w = np.array([float(weights[k]) for k in keys], dtype=float)
    w = w / np.sum(w)

    means = np.array([float(np.mean(member_draws[k])) for k in keys], dtype=float)
    variances = np.array([float(np.var(member_draws[k], ddof=0)) for k in keys], dtype=float)

    grand_mean = float(np.sum(w * means))
    within_var = float(np.sum(w * variances))
    between_var = float(np.sum(w * (means - grand_mean) ** 2))
    total_var = within_var + between_var
    struct_share = (between_var / total_var) if total_var > 1e-24 else 0.0

    return {
        "ensemble_mean": grand_mean,
        "within_model_parametric_var": within_var,
        "between_model_structural_var": between_var,
        "total_var": total_var,
        "structural_variance_share": round(struct_share, 4),
        "parametric_variance_share": round(1.0 - struct_share, 4),
    }


def combine_ensemble_psa(
    strategy_names: Sequence[str],
    member_costs: Mapping[str, np.ndarray],
    member_effects: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    wtp_grid: Sequence[float] | np.ndarray,
    *,
    reference_index: int = 0,
    n_ensemble_draws: int = 2000,
    headline_wtp: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Combine paired PSA cost/effectiveness matrices across K structural hypotheses.

    Computes:
      1. Stacked-ensemble paired PSA summary (frontier, CEAC, CEAF, total EVPI)
      2. Exact Value of Resolving Structural Uncertainty (EVPI_structure = E_M[max_s E[NMB_s|M]] - max_s E[NMB_s])
      3. Per-hypothesis optimal strategy concordance & Minimax-Regret strategy across hypotheses
      4. Structural vs parametric variance share on incremental NMB at `headline_wtp`
    """
    keys = [k for k in weights if float(weights[k]) > 1e-9 and k in member_costs and k in member_effects]
    if not keys:
        raise ValueError("No matching positive-weight models in member_costs/member_effects")
    w = np.array([float(weights[k]) for k in keys], dtype=float)
    w = w / np.sum(w)
    wtps = np.asarray(wtp_grid, dtype=float)
    n_strat = len(strategy_names)

    rng = np.random.default_rng(seed)
    # Stratified exact-count draw allocation across models to eliminate multinomial weight jitter
    raw_counts = w * n_ensemble_draws
    counts = np.floor(raw_counts).astype(int)
    rem = int(n_ensemble_draws - np.sum(counts))
    if rem > 0:
        frac = raw_counts - counts
        top_rem = np.argsort(frac)[::-1][:rem]
        counts[top_rem] += 1

    ens_c_parts: list[np.ndarray] = []
    ens_e_parts: list[np.ndarray] = []
    per_model_mean_c: dict[str, np.ndarray] = {}
    per_model_mean_e: dict[str, np.ndarray] = {}
    for idx_m, mname in enumerate(keys):
        Cm = np.asarray(member_costs[mname], dtype=float)
        Em = np.asarray(member_effects[mname], dtype=float)
        if Cm.ndim != 2 or Em.shape != Cm.shape or Cm.shape[1] != n_strat:
            raise ValueError(f"Model {mname} shape mismatch: {Cm.shape} vs {Em.shape} (expected (*, {n_strat}))")
        cnt = int(counts[idx_m])
        if cnt > 0:
            take = rng.integers(0, Cm.shape[0], size=cnt)
            c_sub = Cm[take]
            e_sub = Em[take]
            ens_c_parts.append(c_sub)
            ens_e_parts.append(e_sub)
            per_model_mean_c[mname] = np.mean(c_sub, axis=0)
            per_model_mean_e[mname] = np.mean(e_sub, axis=0)
        else:
            per_model_mean_c[mname] = np.mean(Cm, axis=0)
            per_model_mean_e[mname] = np.mean(Em, axis=0)
    w_eff = counts / max(float(np.sum(counts)), 1.0)

    C_ens = np.vstack(ens_c_parts)
    E_ens = np.vstack(ens_e_parts)
    ens_psa = cea.paired_psa_summary(
        strategy_names, C_ens, E_ens, wtps, reference_index=reference_index
    )

    # Value of Resolving Structural Uncertainty (EVPI_structure) across WTP grid:
    # EVPI_structure(lam) = sum_k w_k * max_s E[NMB_s | M_k] - max_s (sum_k w_k * E[NMB_s | M_k])
    evpi_structure: list[dict[str, Any]] = []
    for row_evpi, lam in zip(ens_psa["evpi"], wtps):
        lam_f = float(lam)
        mean_nmb_by_m = np.vstack([lam_f * per_model_mean_e[m] - per_model_mean_c[m] for m in keys])  # (K, S)
        e_max_given_m = float(np.sum(w_eff * np.max(mean_nmb_by_m, axis=1)))
        max_ens_mean = float(np.max(w_eff @ mean_nmb_by_m))
        evpi_struct = max(0.0, e_max_given_m - max_ens_mean)
        tot_evpi = float(row_evpi["evpi"])
        evpi_structure.append({
            "wtp": lam_f,
            "evpi_total": tot_evpi,
            "evpi_structure": evpi_struct,
            "structural_evpi_share": round(min(1.0, evpi_struct / tot_evpi), 4) if tot_evpi > 1e-12 else 0.0,
        })

    # Per-hypothesis concordance, Minimax-Regret, & variance decomposition at headline WTP
    h_wtp = float(headline_wtp if headline_wtp is not None else wtps[len(wtps) // 2])
    mean_nmb_h = np.vstack([h_wtp * per_model_mean_e[m] - per_model_mean_c[m] for m in keys])  # (K, S)
    opt_per_model = {keys[k]: str(strategy_names[int(np.argmax(mean_nmb_h[k]))]) for k in range(len(keys))}
    ens_opt_idx = int(np.argmax(w @ mean_nmb_h))
    ens_opt_name = str(strategy_names[ens_opt_idx])
    unanimous_concordance = len(set(opt_per_model.values())) == 1

    # Regret matrix R[k, s] = max_s' E[NMB_{s'} | M_k] - E[NMB_s | M_k] >= 0
    regret = np.max(mean_nmb_h, axis=1, keepdims=True) - mean_nmb_h
    max_regret_per_strat = np.max(regret, axis=0)
    minimax_idx = int(np.argmin(max_regret_per_strat))

    # Structural vs parametric variance decomposition on incremental NMB of ensemble-optimal strategy vs reference
    inc_nmb_by_m = {}
    for m in keys:
        Cm = np.asarray(member_costs[m], dtype=float)
        Em = np.asarray(member_effects[m], dtype=float)
        inc_nmb_by_m[m] = h_wtp * (Em[:, ens_opt_idx] - Em[:, reference_index]) - (Cm[:, ens_opt_idx] - Cm[:, reference_index])
    var_decomp = structural_variance_decomposition(inc_nmb_by_m, {k: float(w[i]) for i, k in enumerate(keys)})

    return {
        "models": keys,
        "weights": {keys[i]: round(float(w[i]), 4) for i in range(len(keys))},
        "headline_wtp": h_wtp,
        "ensemble_optimal_strategy": ens_opt_name,
        "per_hypothesis_optimal": opt_per_model,
        "unanimous_structural_concordance": unanimous_concordance,
        "minimax_regret_strategy": str(strategy_names[minimax_idx]),
        "max_regret_by_strategy": {str(strategy_names[j]): round(float(max_regret_per_strat[j]), 2) for j in range(n_strat)},
        "evpi_structure": evpi_structure,
        "headline_inmb_variance_decomposition": var_decomp,
        "ensemble_psa": ens_psa,
    }
