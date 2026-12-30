"""Domain-agnostic One-Factor Comparator Enforcement & Typed Pure-Observable EVSI.

Prevents:
  1. Bundled multi-mechanism comparators masquerading as clean one-factor tests (incl. nested dicts);
  2. Silent posterior drift or missing/non-finite medians outside pre-screening grids;
  3. Fitted parameters or latent states leaking into VOI observables (enforced by object boundary);
  4. Self-matching posterior collapse in small-N EVSI (eliminated via Leave-One-Out Bayesian weights
     evaluated on held-out replicate utilities of the true generating draw, plus Kish posterior ESS!).

Zero domain literals.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

import numpy as np

_MISSING = object()


def _flatten_cfg(cfg: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Recursively flatten nested dicts so multi-factor changes inside nested dicts are counted."""
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        fk = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            if not v:
                out[fk] = {}
            else:
                out.update(_flatten_cfg(v, fk))
        else:
            out[fk] = v
    return out


def verify_one_factor_comparators(
    reference_cfg: dict[str, Any],
    comparators: dict[str, dict[str, Any]],
    ignored_keys: tuple[str, ...] = ("model_id", "description", "forecast_eligible"),
) -> dict[str, Any]:
    """Assert every non-reference comparator differs from reference_cfg in EXACTLY 1 leaf field."""
    ref_flat = {k: v for k, v in _flatten_cfg(reference_cfg).items() if k.split(".")[0] not in ignored_keys}
    diffs: dict[str, list[str]] = {}
    violations: list[str] = []
    for cid, cfg in comparators.items():
        c_flat = {k: v for k, v in _flatten_cfg(cfg).items() if k.split(".")[0] not in ignored_keys}
        changed = [
            k for k in set(ref_flat) | set(c_flat)
            if ref_flat.get(k, _MISSING) != c_flat.get(k, _MISSING)
        ]
        diffs[cid] = sorted(changed)
        if len(changed) != 1:
            violations.append(f"{cid}: expected exactly 1 changed field vs reference, got {len(changed)} ({changed})")
    return {"pass": len(violations) == 0, "diffs": diffs, "violations": violations}


def check_posterior_screen_drift(
    posterior_medians: dict[str, float],
    screen_bounds: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Flag any missing, non-finite, or out-of-bounds posterior median vs pre-screening grid."""
    drifted = []
    for pname, (lo, hi) in screen_bounds.items():
        if pname not in posterior_medians:
            drifted.append({"param": pname, "posterior_median": None, "screen_grid": [lo, hi], "reason": "missing"})
            continue
        val = float(posterior_medians[pname])
        if not math.isfinite(val):
            drifted.append({"param": pname, "posterior_median": val, "screen_grid": [lo, hi], "reason": "non_finite"})
        elif val < lo or val > hi:
            drifted.append({"param": pname, "posterior_median": round(val, 4), "screen_grid": [lo, hi]})
    return {"pass": len(drifted) == 0, "drifted": drifted}


@dataclass(frozen=True)
class PureObservableBundle:
    """Immutable, picklable container holding ONLY forward-simulated observable study records.

    By construction, VOI study scoring accepts ONLY `PureObservableBundle` instances—never raw
    parameter dicts or latent states. All observable values must be finite floats.
    """

    draw_index: int
    model_id: str
    observables: Mapping[str, float]

    def __post_init__(self) -> None:
        clean: dict[str, float] = {}
        for k, v in self.observables.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite observable value for key `{k}`: {v}")
            clean[str(k)] = fv
        object.__setattr__(self, "draw_index", int(self.draw_index))
        object.__setattr__(self, "model_id", str(self.model_id))
        object.__setattr__(self, "observables", MappingProxyType(clean))

    def __getstate__(self) -> tuple[int, str, dict[str, float]]:
        return (self.draw_index, self.model_id, dict(self.observables))

    def __setstate__(self, state: tuple[int, str, dict[str, float]]) -> None:
        idx, mid, obs = state
        object.__setattr__(self, "draw_index", int(idx))
        object.__setattr__(self, "model_id", str(mid))
        object.__setattr__(self, "observables", MappingProxyType(dict(obs)))


def build_pure_observable_bundle(
    draw_index: int,
    model_id: str,
    simulated_records: dict[str, Any],
    extractor: Callable[[dict[str, Any]], dict[str, float]],
    allowed_observable_keys: frozenset[str],
) -> PureObservableBundle:
    """Construct a verified PureObservableBundle with zero access to fitted params or latent states."""
    obs = extractor(simulated_records)
    bad = [k for k in obs if k not in allowed_observable_keys]
    if bad:
        raise ValueError(f"Unregistered/potentially latent VOI observable keys rejected: {bad}")
    return PureObservableBundle(draw_index=int(draw_index), model_id=str(model_id), observables=obs)


def find_pareto_undominated_arms(
    arm_costs: dict[str, float],
    arm_outcomes: dict[str, float],
    exclude_arms: frozenset[str] = frozenset(),
) -> list[str]:
    """Return all non-dominated arms (preserving exact cost/outcome ties cleanly)."""
    cands = [(a, float(arm_costs[a]), float(arm_outcomes[a])) for a in arm_costs if a not in exclude_arms]
    cands.sort(key=lambda z: (z[1], -z[2], z[0]))
    hull: list[str] = []
    best_y = float("-inf")
    last_c = float("-inf")
    for a, c, y in cands:
        if y > best_y or (y == best_y and c == last_c):
            hull.append(a)
            best_y = y
            last_c = c
    return hull


def _study_seed(base_seed: int, study_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{study_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def compute_crossfit_evpi_evsi(
    bundles: list[PureObservableBundle],
    arm_names: list[str],
    outcome_draws: np.ndarray,   # shape (N_draws, N_arms, M_reps) in [0, 1]
    cost_draws: np.ndarray,      # shape (N_draws, N_arms, M_reps) in $M
    morbidity_draws: np.ndarray, # shape (N_draws, N_arms, M_reps) cumulative adverse events
    studies: list[dict[str, Any]],
    *,
    lambda_outcome_musd: float,
    v_morbidity_musd: float = 0.0,
    delay_horizon_mo: float = 108.0,
    n_splits: int = 20,
    seed: int = 2026,
) -> dict[str, Any]:
    """Repeated split-half cross-fitted EVPI & Leave-One-Out per-dataset Bayesian EVSI.

    For each simulated study dataset y_{i,m} = mu_i + eps_{i,m} (8 antithetic pairs = 16 simulated
    datasets per draw, with study-order-independent RNG), computes exact Leave-One-Out
    row-normalized Bayesian posterior weights w_loo(j | y_{i,m}) over j != i (preventing
    self-matching posterior collapse!), selects a*(y_{i,m}) = argmax_a (w_loo @ u_sel), and
    evaluates on the true generating draw i's held-out utility u_ev[i, a*(y_{i,m})] - u_ev[i, a0].
    Guarantees deterministic evsi_raw <= evpi_raw, consistent prior no-info baseline, Kish
    posterior ESS reporting, and exact float-consistent EVSI - Cost == ENBS.
    """
    out_arr = np.asarray(outcome_draws, dtype=np.float64)
    cost_arr = np.asarray(cost_draws, dtype=np.float64)
    morb_arr = np.asarray(morbidity_draws, dtype=np.float64)
    if out_arr.ndim != 3:
        raise ValueError(f"outcome_draws must be 3D (N_draws, N_arms, M_reps), got shape {out_arr.shape}")
    if cost_arr.shape != out_arr.shape or morb_arr.shape != out_arr.shape:
        raise ValueError("cost_draws and morbidity_draws must match outcome_draws shape")
    n_d, n_a, m_r = out_arr.shape
    if n_d < 1 or n_a < 1 or m_r < 2:
        raise ValueError(f"Invalid dimensions N_draws={n_d}, N_arms={n_a}, M_reps={m_r}; require >=1, >=1, >=2")
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if delay_horizon_mo <= 0.0 or not math.isfinite(delay_horizon_mo):
        raise ValueError("delay_horizon_mo must be finite and > 0")
    if not (math.isfinite(lambda_outcome_musd) and math.isfinite(v_morbidity_musd)):
        raise ValueError("lambda_outcome_musd and v_morbidity_musd must be finite")
    if not (np.all(np.isfinite(out_arr)) and np.all(np.isfinite(cost_arr)) and np.all(np.isfinite(morb_arr))):
        raise ValueError("outcome_draws, cost_draws, and morbidity_draws must be finite")
    if len(bundles) != n_d or len(arm_names) != n_a:
        raise ValueError(f"Shape mismatch: bundles={len(bundles)} vs n_d={n_d}, arms={len(arm_names)} vs n_a={n_a}")
    for i, b in enumerate(bundles):
        if not isinstance(b, PureObservableBundle):
            raise TypeError(f"Expected PureObservableBundle at index {i}, got {type(b).__name__}")
        if b.draw_index != i:
            raise ValueError(f"Bundle draw_index misalignment at position {i}: got draw_index={b.draw_index}")

    seen_sids: set[str] = set()
    for st in studies:
        sid = str(st["study_id"])
        if sid in seen_sids:
            raise ValueError(f"Duplicate study_id: `{sid}`")
        seen_sids.add(sid)
        delay_mo = float(st.get("delay_mo", 0.0))
        cost_st = float(st["cost_musd"])
        if not math.isfinite(delay_mo) or delay_mo < 0.0:
            raise ValueError(f"Study `{sid}` requires finite delay_mo >= 0, got {delay_mo}")
        if not math.isfinite(cost_st) or cost_st < 0.0:
            raise ValueError(f"Study `{sid}` requires finite cost_musd >= 0, got {cost_st}")
        for k, sd in st["obs_specs"]:
            sd_f = float(sd)
            if sd_f <= 0.0 or not math.isfinite(sd_f):
                raise ValueError(f"Study `{sid}` obs `{k}` requires finite meas_sd > 0, got {sd}")

    # Net monetary benefit per path: lambda * P(success) - cost - v_morbidity * morbidity
    u_full = float(lambda_outcome_musd) * out_arr - cost_arr - float(v_morbidity_musd) * morb_arr
    u_bar = np.mean(u_full, axis=2)  # (N_draws, N_arms)

    no_info_arm_idx = int(np.argmax(np.mean(u_bar, axis=0)))
    evpi_raw = float(np.mean(np.max(u_bar, axis=1) - u_bar[:, no_info_arm_idx]))

    rng_splits = np.random.default_rng(seed)
    half = m_r // 2
    splits = [rng_splits.permutation(m_r) for _ in range(n_splits)]
    ua_list = [np.mean(u_full[:, :, p[:half]], axis=2) for p in splits]
    ub_list = [np.mean(u_full[:, :, p[half:2 * half]], axis=2) for p in splits]

    evpi_splits = np.empty(n_splits, dtype=np.float64)
    for sp_i in range(n_splits):
        ua, ub = ua_list[sp_i], ub_list[sp_i]

        def _half_evpi(u_sel: np.ndarray, u_ev: np.ndarray) -> float:
            a0 = int(np.argmax(np.mean(u_sel, axis=0)))
            a_star = np.argmax(u_sel, axis=1)
            return float(np.mean(u_ev[np.arange(n_d), a_star] - u_ev[:, a0]))

        evpi_splits[sp_i] = 0.5 * (_half_evpi(ua, ub) + _half_evpi(ub, ua))

    m_pairs = 8
    m_noise = 2 * m_pairs
    draw_idx_grid = np.broadcast_to(np.arange(n_d)[None, :], (m_noise, n_d))
    studies_out: dict[str, dict[str, Any]] = {}
    for st in studies:
        sid = str(st["study_id"])
        specs = st["obs_specs"]
        delay_mo = float(st.get("delay_mo", 0.0))
        delay_mult = max(0.0, 1.0 - delay_mo / float(delay_horizon_mo))
        cost_st = float(st["cost_musd"])

        if len(specs) == 0 or n_d < 2:
            evsi_r = 0.0
            p_switch = 0.0
            med_ess = float(n_d)
            ev_arr = np.zeros(n_splits, dtype=np.float64)
        else:
            st_rng = np.random.default_rng(_study_seed(seed, sid))
            mat = np.zeros((n_d, len(specs)), dtype=np.float64)
            for j, (k, sd) in enumerate(specs):
                mat[:, j] = np.array([b.observables[k] for b in bundles], dtype=np.float64) / float(sd)
            w_loo = np.empty((m_noise, n_d, n_d), dtype=np.float64)
            ess_mat = np.empty((m_noise, n_d), dtype=np.float64)
            for p_idx in range(m_pairs):
                eps = st_rng.standard_normal(mat.shape)
                for sgn_i, sgn in enumerate((1.0, -1.0)):
                    y_sim = mat + sgn * eps
                    diff = y_sim[:, None, :] - mat[None, :, :]
                    ll = -0.5 * np.sum(diff * diff, axis=2)
                    np.fill_diagonal(ll, -np.inf)
                    ll -= np.max(ll, axis=1, keepdims=True)
                    w_m = np.exp(ll)
                    w_m /= np.maximum(np.sum(w_m, axis=1, keepdims=True), 1e-15)
                    row_i = 2 * p_idx + sgn_i
                    w_loo[row_i] = w_m
                    ess_mat[row_i] = 1.0 / np.maximum(np.sum(w_m * w_m, axis=1), 1e-15)

            med_ess = float(np.median(ess_mat))
            eu_post = w_loo @ u_bar  # (M, n_d, n_a)
            best_post = np.argmax(eu_post, axis=2)  # (M, n_d)
            evsi_r = max(0.0, float(np.mean(u_bar[draw_idx_grid, best_post] - u_bar[:, no_info_arm_idx][None, :])))
            p_switch = float(np.mean(best_post != no_info_arm_idx))

            ev_arr = np.empty(n_splits, dtype=np.float64)
            for sp_i in range(n_splits):
                ua, ub = ua_list[sp_i], ub_list[sp_i]

                def _half_evsi(u_sel: np.ndarray, u_ev: np.ndarray) -> float:
                    a0 = int(np.argmax(np.mean(u_sel, axis=0)))
                    a_star = np.argmax(w_loo @ u_sel, axis=2)
                    return float(np.mean(u_ev[draw_idx_grid, a_star] - u_ev[:, a0][None, :]))

                ev_arr[sp_i] = 0.5 * (_half_evsi(ua, ub) + _half_evsi(ub, ua)) * delay_mult

        en_arr = ev_arr - cost_st
        ev_mean = float(np.mean(ev_arr))
        en_mean = ev_mean - cost_st
        sd_val = float(np.std(en_arr, ddof=1)) if n_splits > 1 else 0.0
        studies_out[sid] = {
            "cost_musd": cost_st,
            "delay_mo": delay_mo,
            "evsi_raw_delay_adj_musd": float(evsi_r * delay_mult),
            "p_switch_decision": round(p_switch, 4),
            "evsi_cf_signed_delay_adj_mean_musd": ev_mean,
            "enbs_cf_signed_mean_musd": en_mean,
            "split_sd_musd": sd_val,
            "median_posterior_ess": round(med_ess, 2),
            "low_ess_warning": bool(len(specs) > 0 and med_ess < 10.0),
        }

    return {
        "lambda_outcome_musd": float(lambda_outcome_musd),
        "v_morbidity_musd": float(v_morbidity_musd),
        "delay_horizon_mo": float(delay_horizon_mo),
        "arms_evaluated": list(arm_names),
        "no_info_optimal_arm": arm_names[no_info_arm_idx],
        "evpi_raw_musd": evpi_raw,
        "evpi_cf_signed_mean_musd": float(np.mean(evpi_splits)),
        "evpi_cf_signed_split_sd_musd": float(np.std(evpi_splits, ddof=1)) if n_splits > 1 else 0.0,
        "studies": studies_out,
    }
