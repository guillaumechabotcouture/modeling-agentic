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
from scipy import optimize, special, stats

from v3.lib import cea


def log_pred_from_intervals(
    observed: Sequence[float] | np.ndarray,
    modeled_median: Sequence[float] | np.ndarray,
    ci_low: Sequence[float] | np.ndarray,
    ci_high: Sequence[float] | np.ndarray,
    *,
    log_scale: bool = False,
    min_sd: float = 1e-6,
    df: float | None = None,
) -> np.ndarray:
    """Compute per-observation proper predictive log-density from 95% predictive intervals.

    When `df=None` (default), uses Gaussian approximation `sd = (hi - lo) / (2 * 1.959964)`.
    When `df` is a positive float (e.g., `df=5.0`), uses a heavy-tailed Student-t predictive
    density matched to the same central 95% interval (`scale = (hi - lo) / (2 * t_{0.975, df})`),
    which remains a strictly proper scoring rule that penalizes noise-sponge intervals while
    preventing 1-2 extreme outlier strata from collapsing Bayesian stacking weights to 1.0/0.0.
    """
    obs = np.asarray(observed, dtype=float)
    med = np.asarray(modeled_median, dtype=float)
    lo = np.asarray(ci_low, dtype=float)
    hi = np.asarray(ci_high, dtype=float)
    if not (obs.shape == med.shape == lo.shape == hi.shape):
        raise ValueError("observed, modeled_median, ci_low, ci_high must have identical shapes")
    if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(med)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("log_pred_from_intervals requires finite inputs")
    if np.any(hi < lo - 1e-12):
        raise ValueError("ci_high must be >= ci_low for every observation")
    if df is not None:
        df_f = float(df)
        if not (math.isfinite(df_f) and df_f > 0.0):
            raise ValueError(f"df must be finite and > 0 when provided, got {df!r}")
        z95 = 2.0 * float(stats.t.ppf(0.975, df_f))
    else:
        df_f = None
        z95 = 2.0 * 1.959963984540054

    if log_scale:
        if np.any(obs <= 0) or np.any(med <= 0) or np.any(lo <= 0) or np.any(hi <= 0):
            raise ValueError(
                "log_scale=True requires strictly positive observed, modeled_median, ci_low, and ci_high "
                "(use log_scale=False or a count-scale predictive density when zeros occur)"
            )
        y = np.log(obs)
        mu = np.log(med)
        sd = np.maximum((np.log(hi) - np.log(lo)) / z95, min_sd)
        # Include Jacobian -log(obs) so log-scale scores are comparable on observation scale
        if df_f is not None:
            lp = np.asarray(stats.t.logpdf(y, df=df_f, loc=mu, scale=sd), dtype=float) - y
        else:
            lp = -0.5 * math.log(2.0 * math.pi) - np.log(sd) - 0.5 * ((y - mu) / sd) ** 2 - y
    else:
        sd = np.maximum((hi - lo) / z95, min_sd)
        if df_f is not None:
            lp = np.asarray(stats.t.logpdf(obs, df=df_f, loc=med, scale=sd), dtype=float)
        else:
            lp = -0.5 * math.log(2.0 * math.pi) - np.log(sd) - 0.5 * ((obs - med) / sd) ** 2
    return lp


def _solve_stacking_simplex(
    P: np.ndarray,
    *,
    dirichlet_reg: float = 0.0,
    min_weight_floor: float = 0.0,
) -> tuple[np.ndarray, bool]:
    _, K = P.shape
    floor = max(0.0, float(min_weight_floor))
    if floor * K >= 1.0 - 1e-9:
        return np.full(K, 1.0 / K, dtype=float), True

    def _neg_obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        w_safe = np.clip(w, floor, 1.0)
        mix = P @ w_safe  # (N,)
        mix_safe = np.maximum(mix, 1e-300)
        val = -float(np.sum(np.log(mix_safe)))
        grad = -(P.T @ (1.0 / mix_safe))
        if dirichlet_reg > 0.0:
            w_reg = np.maximum(w_safe, 1e-12)
            val -= dirichlet_reg * float(np.sum(np.log(w_reg)))
            grad -= dirichlet_reg / w_reg
        return val, grad

    w0 = np.full(K, 1.0 / K, dtype=float)
    init_obj = _neg_obj_and_grad(w0)[0]
    bounds = [(floor, 1.0 - floor * (K - 1))] * K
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
    w_opt = np.clip(res.x, floor, 1.0)
    w_sum = float(np.sum(w_opt))
    if w_sum > 0:
        w_cand = w_opt / w_sum
        if floor > 0.0:
            # Project onto simplex with exact lower bound `floor`
            rem = 1.0 - floor * K
            excess = np.maximum(w_cand - floor, 0.0)
            esum = float(np.sum(excess))
            w_cand = floor + (rem * excess / esum if esum > 0 else np.full(K, rem / K))
        if _neg_obj_and_grad(w_cand)[0] <= init_obj + 1e-9:
            return w_cand, bool(res.success)
    return w0, bool(res.success)


def bayesian_stacking_weights(
    log_pred_matrix: np.ndarray,
    *,
    model_names: Sequence[str] | None = None,
    dirichlet_reg: float = 0.0,
    fold_ess: np.ndarray | Sequence[Any] | None = None,
    min_fold_ess: float = 50.0,
    min_weight_floor: float = 0.0,
    benchmark_pass_rates: Mapping[str, float] | None = None,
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
    fold_ess : optional ndarray of shape (N,) or (N, K)
        Posterior ESS of the rolling-origin fold producing each row/model. Rows where any
        model has `ESS < min_fold_ess` are excluded from unregularized stacking so degenerate
        folds (e.g., ESS=2) cannot collapse stacking weights to 1.0/0.0 on noise.
    min_fold_ess : float
        Minimum rolling-origin fold ESS required to trust a fold row (default 50.0).
    min_weight_floor : float
        Optional lower bound per mechanistically admissible hypothesis (`0 <= floor < 1/K`).
    benchmark_pass_rates : optional mapping `{model_name: pass_fraction}`
        External mechanistic trial/benchmark replay pass rates (`0..1`). Used to flag when
        small-N stacking collapses weight away from a more mechanistically plausible model.
    """
    L_full = np.asarray(log_pred_matrix, dtype=float)
    if L_full.ndim != 2 or L_full.shape[0] < 1 or L_full.shape[1] < 1:
        raise ValueError(f"log_pred_matrix must be 2D (N, K) with N>=1, K>=1, got {L_full.shape}")
    if np.any(np.isnan(L_full)) or np.any(np.isposinf(L_full)):
        raise ValueError("log_pred_matrix must not contain NaN or +inf")
    if np.any(np.all(np.isneginf(L_full), axis=1)):
        raise ValueError("log_pred_matrix has row(s) where every model has -inf predictive density")
    N_total, K = L_full.shape
    names = [str(m) for m in model_names] if model_names is not None else [f"H{k + 1}" for k in range(K)]
    if len(names) != K or len(set(names)) != K:
        raise ValueError("model_names must be unique and match K")
    if min_weight_floor < 0.0 or (K > 1 and min_weight_floor >= 1.0 / K):
        raise ValueError(f"min_weight_floor must be in [0, 1/K), got {min_weight_floor!r} for K={K}")

    if K == 1:
        n_valid_1 = N_total
        n_excl_1 = 0
        min_ess_1: float | None = None
        rel_1 = "ok"
        if fold_ess is not None:
            fe1 = np.asarray(fold_ess, dtype=float).reshape(-1)
            if fe1.size != N_total:
                raise ValueError(f"fold_ess must have length {N_total} for K=1, got shape {np.asarray(fold_ess).shape}")
            if np.any(np.isfinite(fe1)):
                min_ess_1 = float(np.nanmin(fe1))
            valid_1 = np.isfinite(fe1) & (fe1 >= float(min_fold_ess))
            n_valid_1 = int(np.sum(valid_1))
            n_excl_1 = int(N_total - n_valid_1)
            if n_valid_1 == 0 or (n_excl_1 > 0 and (n_valid_1 / N_total) < 0.5):
                rel_1 = "degraded_low_fold_ess"
        out_1: dict[str, Any] = {
            "weights": {names[0]: 1.0},
            "weight_vector": [1.0],
            "stacked_lpd": float(np.sum(L_full[:, 0])),
            "member_lpd": {names[0]: float(np.sum(L_full[:, 0]))},
            "effective_n_models": 1.0,
            "ensemble_mode": "single_survivor_k1",
            "converged": True,
            "n_rows_total": N_total,
            "n_rows_used": n_valid_1 if n_valid_1 > 0 else N_total,
            "n_degenerate_rows_excluded": n_excl_1,
            "stacking_reliability": rel_1,
        }
        if min_ess_1 is not None:
            out_1["min_fold_ess_observed"] = round(min_ess_1, 2)
        return out_1

    # Optional rolling-origin fold ESS quality filter: prevent degenerate (e.g. ESS=2) folds
    # from forcing a 1.0/0.0 collapse onto one model on pure Monte Carlo noise!
    valid_mask = np.ones(N_total, dtype=bool)
    min_ess_obs: float | None = None
    if fold_ess is not None:
        fe = np.asarray(fold_ess, dtype=float)
        if fe.ndim == 1 and fe.shape[0] == N_total:
            row_min_ess = fe
        elif fe.ndim == 2 and fe.shape == (N_total, K):
            row_min_ess = np.min(fe, axis=1)
        else:
            raise ValueError(f"fold_ess must have shape ({N_total},) or ({N_total}, {K}), got {fe.shape}")
        if np.any(np.isfinite(row_min_ess)):
            min_ess_obs = float(np.nanmin(row_min_ess))
        valid_mask = np.isfinite(row_min_ess) & (row_min_ess >= float(min_fold_ess))

    n_valid = int(np.sum(valid_mask))
    n_excl = int(N_total - n_valid)
    eff_reg = float(dirichlet_reg)
    reliability = "ok"

    if n_valid == 0:
        # Every rolling-origin fold was degenerate -> never trust 1.0/0.0 fold collapse;
        # fall back to benchmark-plausibility weights (if provided) or uniform weights!
        reliability = "degraded_low_fold_ess"
        L = L_full
        row_max = np.max(L, axis=1, keepdims=True)
        diff = L - row_max
        P = np.where(np.isneginf(L), 0.0, np.exp(np.clip(diff, -700.0, 0.0)))
        if benchmark_pass_rates and any(float(benchmark_pass_rates.get(nm, 0.0)) > 0 for nm in names):
            raw_b = np.array([max(0.05, float(benchmark_pass_rates.get(nm, 0.0))) for nm in names], dtype=float)
            w_opt = raw_b / float(np.sum(raw_b))
        else:
            w_opt = np.full(K, 1.0 / K, dtype=float)
        converged = True
    else:
        L = L_full[valid_mask]
        if n_excl > 0 and (n_valid < 2 or (n_valid / N_total) < 0.5):
            # Majority of rolling-origin folds failed ESS -> apply stabilizing Dirichlet prior
            reliability = "degraded_low_fold_ess"
            eff_reg = max(eff_reg, 1.0)
        row_max = np.max(L, axis=1, keepdims=True)
        diff = L - row_max
        P = np.where(np.isneginf(L), 0.0, np.exp(np.clip(diff, -700.0, 0.0)))  # (N_used, K)
        w_opt, converged = _solve_stacking_simplex(P, dirichlet_reg=eff_reg, min_weight_floor=min_weight_floor)

    # Exact stacked log predictive density on original scale
    mix_opt = P @ w_opt
    stacked_row_lpd = np.where(mix_opt > 0.0, row_max[:, 0] + np.log(np.maximum(mix_opt, 1e-300)), -np.inf)
    stacked_lpd = float(np.sum(stacked_row_lpd))
    eff_k = float(1.0 / max(np.sum(w_opt ** 2), 1e-12))

    # Also compute pseudo-BMA weights safely even if some column sums are -inf
    col_sums = np.sum(L, axis=0)
    if np.any(np.isfinite(col_sums)):
        finite_lse = float(special.logsumexp(col_sums[np.isfinite(col_sums)]))
        pbma = np.where(np.isfinite(col_sums), np.exp(col_sums - finite_lse), 0.0)
    else:
        pbma = np.full(K, 1.0 / K, dtype=float)

    # Regularized sensitivity weights & mechanistic-collapse warning when one model absorbs >=95% weight
    w_reg, _ = _solve_stacking_simplex(P, dirichlet_reg=max(eff_reg, 1.0), min_weight_floor=max(min_weight_floor, 0.05 if K <= 4 else 0.0))
    collapse_warning: str | None = None
    if eff_k <= 1.05 and n_valid > 0:
        dom_idx = int(np.argmax(w_opt))
        dom_name = names[dom_idx]
        if benchmark_pass_rates and dom_name in benchmark_pass_rates:
            dom_bp = float(benchmark_pass_rates[dom_name])
            better = [
                nm for k, nm in enumerate(names)
                if k != dom_idx and w_opt[k] < 0.05 and float(benchmark_pass_rates.get(nm, -1.0)) > dom_bp + 1e-9
            ]
            if better:
                collapse_warning = (
                    f"stacking assigned {w_opt[dom_idx]:.2f} weight to '{dom_name}' (benchmark_pass={dom_bp:.2f}) "
                    f"and <0.05 to mechanistically stronger model(s) {better}; report regularized_weights and per-hypothesis decisions"
                )
                if reliability == "ok":
                    reliability = "small_n_collapsed"
        elif L.shape[0] <= 16 and reliability == "ok":
            reliability = "small_n_collapsed"

    out: dict[str, Any] = {
        "weights": {names[k]: round(float(w_opt[k]), 4) for k in range(K)},
        "weight_vector": [float(x) for x in w_opt],
        "regularized_weights": {names[k]: round(float(w_reg[k]), 4) for k in range(K)},
        "pseudo_bma_weights": {names[k]: round(float(pbma[k]), 4) for k in range(K)},
        "stacked_lpd": round(stacked_lpd, 4),
        "member_lpd": {names[k]: round(float(col_sums[k]), 4) for k in range(K)},
        "effective_n_models": round(eff_k, 3),
        "converged": bool(converged),
        "n_rows_total": N_total,
        "n_rows_used": int(L.shape[0]) if n_valid > 0 else 0,
        "n_degenerate_rows_excluded": n_excl,
        "stacking_reliability": reliability,
    }
    if min_ess_obs is not None:
        out["min_fold_ess_observed"] = round(min_ess_obs, 2)
    if collapse_warning:
        out["stacking_collapse_warning"] = collapse_warning
    n_nonzero = int(np.sum(w_opt > 1e-6))
    if n_nonzero <= 1:
        out["ensemble_mode"] = "single_survivor_k1"
    elif eff_k <= 1.05:
        out["ensemble_mode"] = "dominant_single_member"
    else:
        out["ensemble_mode"] = "multi_model_ensemble"
    return out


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
    pos_weight_keys = [k for k in weights if float(weights[k]) > 1e-9]
    missing_models = [k for k in pos_weight_keys if k not in member_costs or k not in member_effects]
    if missing_models:
        raise ValueError(f"Positive-weight models missing from member_costs/member_effects: {missing_models}")
    keys = pos_weight_keys
    if not keys:
        raise ValueError("No positive-weight models supplied")
    w = np.array([float(weights[k]) for k in keys], dtype=float)
    if not np.all(np.isfinite(w)) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite and non-negative with positive sum")
    w = w / float(np.sum(w))
    wtps = np.asarray(wtp_grid, dtype=float)
    if wtps.ndim != 1 or wtps.size == 0 or not np.all(np.isfinite(wtps)):
        raise ValueError("wtp_grid must be non-empty finite 1D")
    n_strat = len(strategy_names)

    # Exact weighted mixture over all member draws: zero resampling noise, exact identity between
    # headline optimal strategy, CEAF optimal strategy, EVPI_total, EVPI_structure, and variance decomposition!
    ens_c_parts: list[np.ndarray] = []
    ens_e_parts: list[np.ndarray] = []
    ens_w_parts: list[np.ndarray] = []
    per_model_mean_c: dict[str, np.ndarray] = {}
    per_model_mean_e: dict[str, np.ndarray] = {}
    for idx_m, mname in enumerate(keys):
        Cm = np.asarray(member_costs[mname], dtype=float)
        Em = np.asarray(member_effects[mname], dtype=float)
        if Cm.ndim != 2 or Em.shape != Cm.shape or Cm.shape[0] == 0 or Cm.shape[1] != n_strat:
            raise ValueError(f"Model {mname} shape mismatch: {Cm.shape} vs {Em.shape} (expected (D>0, {n_strat}))")
        if not (np.all(np.isfinite(Cm)) and np.all(np.isfinite(Em))):
            raise ValueError(f"Model {mname} contains non-finite cost or effect draws")
        ens_c_parts.append(Cm)
        ens_e_parts.append(Em)
        ens_w_parts.append(np.full(Cm.shape[0], float(w[idx_m]) / Cm.shape[0], dtype=float))
        per_model_mean_c[mname] = np.mean(Cm, axis=0)
        per_model_mean_e[mname] = np.mean(Em, axis=0)

    C_ens = np.vstack(ens_c_parts)
    E_ens = np.vstack(ens_e_parts)
    W_ens = np.concatenate(ens_w_parts)
    ens_psa = cea.paired_psa_summary(
        strategy_names, C_ens, E_ens, wtps, reference_index=reference_index, draw_weights=W_ens
    )

    # Exact Value of Resolving Structural Uncertainty (EVPI_structure) across WTP grid:
    # EVPI_structure(lam) = sum_k w_k * max_s E[NMB_s | M_k] - max_s (sum_k w_k * E[NMB_s | M_k])
    evpi_structure: list[dict[str, Any]] = []
    for row_evpi, lam in zip(ens_psa["evpi"], wtps):
        lam_f = float(lam)
        mean_nmb_by_m = np.vstack([lam_f * per_model_mean_e[m] - per_model_mean_c[m] for m in keys])  # (K, S)
        e_max_given_m = float(np.sum(w * np.max(mean_nmb_by_m, axis=1)))
        max_ens_mean = float(np.max(w @ mean_nmb_by_m))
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

    # Equal-weight Linear Opinion Pool (LOP) decision concordance (US Scenario Modeling Hub / VIMC standard)
    all_member_keys = [k for k in member_costs if k in member_effects]
    if all_member_keys:
        lop_nmb = np.vstack([h_wtp * np.mean(np.asarray(member_effects[m], dtype=float), axis=0) - np.mean(np.asarray(member_costs[m], dtype=float), axis=0) for m in all_member_keys])
        lop_mean_nmb = np.mean(lop_nmb, axis=0)
        lop_opt_idx = int(np.argmax(lop_mean_nmb))
        lop_opt_name = str(strategy_names[lop_opt_idx])
        lop_regret_vs_stacked = max(0.0, float(lop_mean_nmb[lop_opt_idx] - lop_mean_nmb[ens_opt_idx]))
    else:
        lop_opt_name = ens_opt_name
        lop_regret_vs_stacked = 0.0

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
        "equal_weight_lop_optimal_strategy": lop_opt_name,
        "lop_agrees_with_stacked": bool(lop_opt_name == ens_opt_name),
        "lop_regret_of_stacked_opt": round(lop_regret_vs_stacked, 2),
        "per_hypothesis_optimal": opt_per_model,
        "unanimous_structural_concordance": unanimous_concordance,
        "minimax_regret_strategy": str(strategy_names[minimax_idx]),
        "max_regret_by_strategy": {str(strategy_names[j]): round(float(max_regret_per_strat[j]), 2) for j in range(n_strat)},
        "evpi_structure": evpi_structure,
        "headline_inmb_variance_decomposition": var_decomp,
        "ensemble_psa": ens_psa,
    }


def decoupled_mechanism_fork_summary(
    strategy_names: Sequence[str],
    fork_costs: Mapping[str, np.ndarray],
    fork_effects: Mapping[str, np.ndarray],
    *,
    headline_wtp: float,
    reference_index: int = 0,
) -> dict[str, Any]:
    """Evaluate unobserved intervention-mechanism or clinical-evidence forks orthogonally.

    Historical pre-introduction surveillance stacking weights carry no information about
    unobserved post-introduction intervention mechanisms (e.g., infection-blocking vs disease-
    modifying action, or unresolved clinical trial disputes). This helper scores each fork
    independently and summarizes equal-weight expected NMB and minimax regret strictly across
    the unobserved mechanism axis without transferring surveillance stacking weights.
    """
    keys = [str(k) for k in fork_costs if k in fork_effects]
    if len(keys) < 2:
        raise ValueError("decoupled_mechanism_fork_summary requires >= 2 matching forks")
    n_strat = len(strategy_names)
    if not (0 <= reference_index < n_strat):
        raise ValueError(f"reference_index {reference_index} out of range for {n_strat} strategies")
    wtp = float(headline_wtp)
    if not (math.isfinite(wtp) and wtp >= 0.0):
        raise ValueError(f"headline_wtp must be finite and >= 0, got {headline_wtp!r}")

    mean_inmb_rows = []
    per_fork_opt: dict[str, str] = {}
    per_fork_inmb: dict[str, dict[str, float]] = {}
    for fk in keys:
        Cf = np.asarray(fork_costs[fk], dtype=float)
        Ef = np.asarray(fork_effects[fk], dtype=float)
        if Cf.ndim != 2 or Ef.shape != Cf.shape or Cf.shape[1] != n_strat or Cf.shape[0] == 0:
            raise ValueError(f"Fork {fk} shape mismatch: {Cf.shape} vs {Ef.shape}")
        if not (np.all(np.isfinite(Cf)) and np.all(np.isfinite(Ef))):
            raise ValueError(f"Fork {fk} contains non-finite cost or effect draws")
        inmb = wtp * (Ef - Ef[:, [reference_index]]) - (Cf - Cf[:, [reference_index]])
        mean_inmb = np.mean(inmb, axis=0)
        mean_inmb_rows.append(mean_inmb)
        per_fork_opt[fk] = str(strategy_names[int(np.argmax(mean_inmb))])
        per_fork_inmb[fk] = {str(strategy_names[j]): round(float(mean_inmb[j]), 2) for j in range(n_strat)}

    M = np.vstack(mean_inmb_rows)  # (F, S)
    eq_mean = np.mean(M, axis=0)
    eq_opt_idx = int(np.argmax(eq_mean))
    regret = np.max(M, axis=1, keepdims=True) - M
    max_regret = np.max(regret, axis=0)
    minimax_idx = int(np.argmin(max_regret))

    return {
        "forks": keys,
        "weighting_policy": "orthogonal_equal_weight_no_surveillance_transfer",
        "headline_wtp": wtp,
        "per_fork_optimal": per_fork_opt,
        "per_fork_mean_inmb": per_fork_inmb,
        "unanimous_fork_concordance": len(set(per_fork_opt.values())) == 1,
        "equal_weight_optimal_strategy": str(strategy_names[eq_opt_idx]),
        "minimax_regret_strategy": str(strategy_names[minimax_idx]),
        "max_regret_by_strategy": {str(strategy_names[j]): round(float(max_regret[j]), 2) for j in range(n_strat)},
    }


def residual_alignment_summary(
    member_residuals: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, Any]:
    """Advisory pre-holdout residual correlation & effective-diversity diagnostic across ensemble members.

    Aligns strictly on common finite entries across all members; returns `status='insufficient_information'`
    when fewer than 4 common finite rows or constant residuals prevent stable correlation estimation.
    """
    names = sorted(str(k) for k in member_residuals)
    if len(names) < 2:
        return {"status": "single_member", "member_names": names, "effective_diverse_k": float(len(names))}
    arrs = [np.asarray(member_residuals[k], dtype=float).reshape(-1) for k in names]
    n_min = min(a.size for a in arrs)
    if any(a.size != n_min for a in arrs) or n_min < 4:
        return {"status": "insufficient_information", "member_names": names, "n_common_rows": int(n_min)}
    M = np.vstack(arrs)
    mask = np.all(np.isfinite(M), axis=0)
    M = M[:, mask]
    if M.shape[1] < 4:
        return {"status": "insufficient_information", "member_names": names, "n_common_rows": int(M.shape[1])}
    sds = np.std(M, axis=1)
    if np.any(sds <= 1e-12):
        return {"status": "insufficient_information", "member_names": names, "n_common_rows": int(M.shape[1]), "note": "constant residual vector"}
    corr = np.clip(np.corrcoef(M), -1.0, 1.0)
    eigvals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    denom = float(np.sum(eigvals ** 2))
    k_eff = float((np.sum(eigvals) ** 2) / denom) if denom > 1e-12 else 1.0
    pairs: dict[str, float] = {}
    max_pair = -1.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = float(corr[i, j])
            pairs[f"{names[i]}__{names[j]}"] = round(r, 4)
            max_pair = max(max_pair, r)
    return {
        "status": "ok",
        "member_names": names,
        "n_common_rows": int(M.shape[1]),
        "pairwise_corr": pairs,
        "max_pairwise_corr": round(max_pair, 4),
        "effective_diverse_k": round(k_eff, 3),
    }


def scale_concordance_summary(
    member_draws: Mapping[str, Sequence[float] | np.ndarray],
    weights: Mapping[str, float],
    *,
    ratio_flag: float = 1.8,
) -> dict[str, Any]:
    """Advisory between-member scale concordance diagnostic (never a hard failure gate)."""
    names = [str(k) for k in member_draws if k in weights]
    if not names:
        raise ValueError("member_draws and weights share no common model keys")
    per_member: dict[str, dict[str, float]] = {}
    pos_meds: list[float] = []
    for k in names:
        arr = np.asarray(member_draws[k], dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError(f"member '{k}' has 0 finite draws")
        med = float(np.median(arr))
        lo, hi = (float(x) for x in np.percentile(arr, [2.5, 97.5]))
        per_member[k] = {"weight": round(float(weights[k]), 4), "median": round(med, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
        if med > 0.0:
            pos_meds.append(med)
    ratio: float | None = None
    divergent = False
    if len(pos_meds) == len(names) and len(pos_meds) >= 2 and min(pos_meds) > 1e-12:
        ratio = round(max(pos_meds) / min(pos_meds), 3)
        divergent = bool(ratio >= float(ratio_flag))
    return {
        "per_member": per_member,
        "max_over_min_positive_median_ratio": ratio,
        "scale_divergence_flagged": divergent,
        "note": (
            "Members differ markedly on absolute scale; lead with scale-invariant relative contrasts and "
            "report stacked alongside equal-weight LOP as a sensitivity envelope."
            if divergent
            else "Member scale medians are broadly concordant."
        ),
    }
