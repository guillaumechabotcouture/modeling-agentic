"""Domain-agnostic simulation-based calibration (SBC) for validating posterior computation.

SBC checks the sampler and likelihood code, not the model: draw a truth from the prior, simulate data
from it, fit, and record where the truth ranks within the posterior. A correct posterior gives uniform
ranks; a wrong location or width, among other defects, breaks that uniformity. A pass means no
departure was detected at the number of replicates run. It is not proof of calibration, and for
importance-weighted samples the reference distribution is itself approximate (see `sbc_pit`).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats

from v3._contract_utils import atomic_write_text
from v3.lib.calib import PriorSpec, _sanitize_json_obj, tempered_smc_amis

LOGLIK_QUANTITY = "log_lik"
MIN_SIMS_FOR_VERDICT = 20
MIN_DRAWS_PER_FIT = 20  # a single draw at the posterior median has uniform ranks and no width at all
LOW_ESS = 100.0  # below this, Monte Carlo coarseness alone can read as an over-confident posterior
_TAIL_PROB = 0.2  # null probability that a uniform PIT falls in the outer deciles
_MAX_ERRORS_KEPT = 5
_ESS_DEFICIT_RTOL = 1e-4  # a reported ESS this close to the Kish ESS or draw count is rounding (float32 included), not a shortfall
# Where the ranks of discarded replicates might have fallen: both ends, the middle, and split between ends.
_IMPUTATIONS: tuple[tuple[float, ...], ...] = ((0.0,), (1.0,), (0.5,), (0.0, 1.0))  # enough to bound a pass

FitFn = Callable[[Callable[[dict[str, np.ndarray]], np.ndarray], Sequence[PriorSpec], int], Mapping[str, Any]]


def _normalized_weights(weights: Any, n: int) -> np.ndarray:
    """Validate importance weights and return them summing to one, without overflowing on large values."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,):
        raise ValueError(f"expected {n} weights, got shape {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0) or not float(np.max(w, initial=0.0)) > 0.0:
        raise ValueError("weights must be finite and non-negative with a positive maximum")
    w = w / float(np.max(w))
    return w / float(np.sum(w))


def _json_ready(obj: Any) -> Any:
    """`_sanitize_json_obj`, with NumPy arrays of any rank or dtype unpacked first so that they cannot break it."""
    if isinstance(obj, np.ndarray):
        return _json_ready(obj.tolist())  # a 0-D array yields its scalar, or whatever object it wraps, for another pass
    if isinstance(obj, Mapping):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(x) for x in obj]
    return _sanitize_json_obj(obj)


def _reported_ess(res: Mapping[str, Any]) -> float | None:
    """The sampler's own ESS when it is a finite, non-negative number, else None."""
    val = res.get("ess")
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    val = float(val)
    return val if math.isfinite(val) and val >= 0.0 else None


def sbc_pit(
    values: np.ndarray | Sequence[float], weights: np.ndarray | Sequence[float] | None, truth: float,
    rng: np.random.Generator,
) -> float:
    """Randomized probability integral transform of `truth` within a posterior sample.

    `weights=None` treats `values` as N independent posterior draws and returns the randomized tied
    rank (L + U * (T + 1)) / (N + 1), with L draws below the truth and T equal to it. That is exactly
    Uniform(0, 1) when the truth is exchangeable with the draws, ties included.

    With weights, it returns the randomized weighted CDF B + U * E (mass below, mass tied). That is
    exactly uniform only when the weighted sample is the posterior itself, such as an exact discrete
    posterior. For a finite importance sample it is an approximate diagnostic with no exact reference
    distribution: self-normalization error over-disperses the values by an amount of order 1 / ESS in
    well-behaved cases, which enough replicates will eventually flag as an over-confident posterior,
    and heavy-tailed weights can distort it in other ways that a scalar ESS does not capture.

    Returns NaN when the truth is NaN or a draw carrying weight is NaN. Raises ValueError on weights
    that are misshapen, non-finite, negative, or all zero.
    """
    q = np.asarray(values, dtype=float).ravel()
    t = float(truth)
    if q.size == 0 or math.isnan(t):
        return float("nan")
    u = float(rng.random())
    if weights is None:
        if np.any(np.isnan(q)):
            return float("nan")
        return (float(np.sum(q < t)) + u * (float(np.sum(q == t)) + 1.0)) / (q.size + 1.0)
    w = _normalized_weights(np.asarray(weights, dtype=float).ravel(), q.size)
    if np.any(np.isnan(q[w > 0.0])):
        return float("nan")
    return min(1.0, float(np.sum(w[q < t])) + u * float(np.sum(w[q == t])))


def sbc_uniformity_report(
    pit_by_quantity: Mapping[str, Sequence[float | None]], *, alpha: float = 0.05, n_bins: int = 10,
) -> dict[str, Any]:
    """Test PIT values for uniformity and name the shape of any departure.

    Each quantity with at least `MIN_SIMS_FOR_VERDICT` values gets three tests: Kolmogorov-Smirnov, a
    mean shift (normal approximation), and the outer-decile mass (exact binomial). They are Bonferroni
    corrected across all tested quantities, so `alpha` bounds the family-wise false-alarm rate without
    assuming the quantities are independent, provided the PIT values are uniform under the null.

    Verdicts describe the draws relative to the truth. A significant mean shift is reported first,
    because a shifted posterior also overfills one tail. For a parameter, `posterior_biased_high`
    means the draws sit above the truth. For the log-likelihood quantity it means the draws fit the
    simulated data better than the truth does (an over-concentrated posterior), and
    `posterior_biased_low` means they fit worse (too diffuse, off the mode, or never updated from the
    prior). The status is `pass` only when every quantity was tested and none departed.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("sbc_uniformity_report requires 0 < alpha < 1")
    bins = max(2, int(n_bins))
    clean = {str(k): np.asarray(v, dtype=float).ravel() for k, v in pit_by_quantity.items()}
    clean = {k: v[np.isfinite(v)] for k, v in clean.items()}
    if (bad := sorted(k for k, v in clean.items() if v.size and (float(v.min()) < 0.0 or float(v.max()) > 1.0))):
        raise ValueError(f"PIT values must lie in [0, 1]; out of range for {bad}")
    testable = [k for k, v in clean.items() if v.size >= MIN_SIMS_FOR_VERDICT]
    alpha_per_test = alpha / (3.0 * len(testable)) if testable else alpha
    quantities: dict[str, dict[str, Any]] = {}
    flagged: list[str] = []
    for name, u in clean.items():
        n = int(u.size)
        rec: dict[str, Any] = {"n": n, "hist": np.histogram(u, bins=bins, range=(0.0, 1.0))[0].tolist()}
        if n < MIN_SIMS_FOR_VERDICT:
            quantities[name] = {**rec, "verdict": "insufficient_sims"}
            continue
        mean_u = float(np.mean(u))
        z_bias = (mean_u - 0.5) * math.sqrt(12.0 * n)
        p_bias = float(2.0 * stats.norm.sf(abs(z_bias)))
        n_tail = int(np.sum((u < 0.1) | (u > 0.9)))
        p_tail = float(stats.binomtest(n_tail, n, _TAIL_PROB).pvalue)
        tail_frac = n_tail / n
        p_ks = float(stats.kstest(u, "uniform").pvalue)
        biased, tail_off = p_bias < alpha_per_test, p_tail < alpha_per_test
        if biased:
            # Truth ranking high among the draws means the draws sit below it.
            verdict = "posterior_biased_low" if mean_u > 0.5 else "posterior_biased_high"
        elif tail_off:
            verdict = "posterior_too_narrow" if tail_frac > _TAIL_PROB else "posterior_too_wide"
        else:
            verdict = "non_uniform" if p_ks < alpha_per_test else "uniform"
        if verdict != "uniform":
            flagged.append(name)
        quantities[name] = {
            **rec, "verdict": verdict, "mean_shift_significant": biased, "tail_mass_significant": tail_off,
            "mean_pit": round(mean_u, 4), "z_bias": round(z_bias, 3), "tail_frac": round(tail_frac, 4),
            "p_bias": p_bias, "p_tail": p_tail, "p_ks": p_ks,
        }
    if flagged:
        status = "miscalibrated"
    else:
        status = "pass" if testable and len(testable) == len(clean) else "inconclusive"
    return {
        "status": status, "sbc_ok": status == "pass", "alpha": alpha, "alpha_per_test": alpha_per_test,
        "n_quantities_tested": len(testable), "flagged": flagged, "quantities": quantities,
    }


def _rejection_is_unavoidable(u: np.ndarray, n_missing: int, alpha_per_test: float) -> bool:
    """True when some test rejects however `n_missing` further ranks in [0, 1] are filled in.

    Tail mass and mean shift are monotone in the completion: the tail count is smallest when every
    missing rank is interior and largest when every one is in a tail; the mean is smallest when all
    are 0 and largest when all are 1. Rejecting on the same side at both extremes therefore covers
    every completion.

    For Kolmogorov-Smirnov, the j-th smallest observed rank sits between positions j and
    j + n_missing of the completed sample, so the completed empirical CDF there is at least j / n and,
    just below it, at most (j - 1 + n_missing) / n. The largest gap those bounds leave from the
    diagonal is a lower bound on the statistic of every completion, and the exact p-value at that
    bound is an upper bound on every completion's p-value.
    """
    n = int(u.size) + int(n_missing)
    if u.size:
        u_sorted = np.sort(u)
        j = np.arange(1, u_sorted.size + 1, dtype=float)
        d_lb = max(0.0, float(np.max(j / n - u_sorted)), float(np.max(u_sorted - (j - 1.0 + int(n_missing)) / n)))
        if float(stats.kstwo.sf(d_lb, n)) < alpha_per_test:
            return True
    n_tail = int(np.sum((u < 0.1) | (u > 0.9)))
    tails = [(k, float(stats.binomtest(k, n, _TAIL_PROB).pvalue)) for k in (n_tail, n_tail + int(n_missing))]
    if all(p < alpha_per_test for _, p in tails) and (tails[0][0] > _TAIL_PROB * n or tails[1][0] < _TAIL_PROB * n):
        return True
    zs = [(m / n - 0.5) * math.sqrt(12.0 * n) for m in (float(np.sum(u)), float(np.sum(u)) + int(n_missing))]
    return all(2.0 * float(stats.norm.sf(abs(z))) < alpha_per_test for z in zs) and (zs[0] > 0.0 or zs[1] < 0.0)


def sbc_evaluate_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the verdict of an SBC record from its raw PIT values and replicate statuses.

    This is the single source of the verdict: `simulation_based_calibration` calls it, and a verifier
    can call it on the stored JSON.

    Which replicates fail can depend on the truth and the data, so the surviving ranks are a selected
    set and no tolerated share of failures makes that selection ignorable. When ranks are missing (a
    failed simulation or fit, or a quantity that could not be computed), the per-quantity verdicts
    describe the surviving ranks only, and the overall status is settled conservatively in both
    directions. A `pass` stands only if it is still a pass with every missing rank imputed at 0, at 1,
    at 0.5, and split between the ends, which bounds all three tests. A `miscalibrated` stands only if
    some quantity's rejection is unavoidable under every completion (see `rejection_unavoidable`).
    Anything else is `inconclusive`: the run can neither clear the sampler nor convict it.
    """
    alpha, n_bins = float(record["alpha"]), int(record.get("n_bins", 10))
    pit = {str(q): [float(x) for x in v if x is not None and math.isfinite(float(x))] for q, v in record["pit"].items()}
    report = sbc_uniformity_report(pit, alpha=alpha, n_bins=n_bins)
    statuses = [str(r.get("status")) for r in record.get("replicates", [])]
    n_attempted, n_ok = len(statuses), sum(1 for s in statuses if s == "ok")
    if (over := sorted(q for q, v in pit.items() if len(v) > n_ok)):
        raise ValueError(f"record has more ranks than successful replicates ({n_ok}) for {over}")
    missing = {q: max(0, n_attempted - len(v)) for q, v in pit.items()}
    reasons: list[str] = []
    unavoidable: list[str] = []
    if n_ok < MIN_SIMS_FOR_VERDICT:
        reasons.append("too_few_successful_replicates")
    elif any(missing.values()):
        if report["status"] == "pass":
            completed = {
                sbc_uniformity_report(
                    {q: [*v, *(fill[i % len(fill)] for i in range(missing[q]))] for q, v in pit.items()}, alpha=alpha, n_bins=n_bins,
                )["status"]
                for fill in _IMPUTATIONS
            }
            if completed != {"pass"}:
                reasons.append("pass_depends_on_missing_ranks")
        elif report["status"] == "miscalibrated":
            alpha_per_test = alpha / (3.0 * len(pit))  # every quantity is testable once its ranks are completed
            unavoidable = [q for q in report["flagged"] if _rejection_is_unavoidable(np.asarray(pit[q]), missing[q], alpha_per_test)]
            if not unavoidable:
                reasons.append("rejection_depends_on_missing_ranks")
    caveats: list[str] = []
    if record.get("rank_mode") in ("weighted", "mixed"):
        caveats.append("weighted_ranks_have_an_approximate_null")
    if record.get("n_low_ess"):
        caveats.append("low_ess_replicates")
    if record.get("n_autocorrelated_fits"):
        caveats.append("autocorrelated_mcmc_ranks")
    if record.get("n_surrogate_fits"):
        caveats.append("surrogate_approximation")
    if any(missing.values()):
        caveats.append("quantity_verdicts_describe_surviving_ranks_only")
    if not reasons and report["status"] == "inconclusive":
        reasons.append("quantity_not_tested")
    status = "inconclusive" if reasons else report["status"]
    return {
        **report, "status": status, "sbc_ok": status == "pass", "inconclusive_reasons": reasons, "caveats": caveats,
        "rejection_unavoidable": unavoidable,
        "n_sims_attempted": n_attempted, "n_sims_ok": n_ok,
        "failure_frac": round((n_attempted - n_ok) / n_attempted, 4) if n_attempted else 1.0,
        "n_missing_by_quantity": {q: m for q, m in missing.items() if m},
    }


def _validated_fit(res: Mapping[str, Any], names: Sequence[str]) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Return (draws, normalized weights or None) from a sampler result, or raise ValueError.

    `all_draws` pairs with `weights`. A result without `all_draws` may supply unweighted
    `posterior_draws` instead; weights without `all_draws` have nothing to attach to.
    """
    raw_w = res.get("weights")
    source = res.get("all_draws")
    if source is None:
        if raw_w is not None:
            raise ValueError("sampler returned weights without the all_draws they belong to")
        source = res["posterior_draws"]
    draws = {nm: np.asarray(source[nm], dtype=float) for nm in names}
    sizes = {int(a.size) for a in draws.values()}
    if any(a.ndim != 1 for a in draws.values()) or len(sizes) != 1:
        raise ValueError(f"sampler returned parameter draws of unequal length or shape: {sorted(sizes)}")
    n = sizes.pop()
    if n < MIN_DRAWS_PER_FIT:
        raise ValueError(f"sampler returned {n} draws; at least {MIN_DRAWS_PER_FIT} are needed to rank a truth")
    w = None if raw_w is None else _normalized_weights(raw_w, n)
    carried = np.ones(n, dtype=bool) if w is None else w > 0.0
    if any(not np.all(np.isfinite(a[carried])) for a in draws.values()):
        raise ValueError("sampler returned non-finite parameter draws")
    return draws, w


def simulation_based_calibration(
    sim_single_fn: Callable[[dict[str, float], np.random.Generator], Any],
    make_loglik_fn: Callable[[Any], Callable[[dict[str, np.ndarray]], np.ndarray]],
    priors: Sequence[PriorSpec], *,
    fit_fn: FitFn | None = None, n_sims: int = 100,
    quantity_fns: Mapping[str, Callable[[dict[str, np.ndarray]], np.ndarray]] | None = None,
    n_loglik_draws: int = 200, alpha: float = 0.05, n_bins: int = 10, max_wall_s: float | None = None,
    scope: str = "", fit_settings: Mapping[str, Any] | None = None, seed: int = 2024,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Simulation-based calibration of a posterior sampler against its own generative model.

    `sim_single_fn(theta, rng)` must simulate one dataset including observation noise, and
    `make_loglik_fn(data)` must return the vectorized log-likelihood for that dataset (the same pair
    `synthetic_recovery_check` takes). `fit_fn(loglik_fn, priors, seed)` must be the production sampler
    call with its production settings and return `all_draws` plus optional `weights`, or unweighted
    `posterior_draws` alone; an under-budget sampler fails SBC for its own reasons. It defaults to
    `tempered_smc_amis` with library defaults.
    Equivalence to production is the caller's obligation: record the settings in `fit_settings` so a
    reviewer can compare them.

    Ranks are computed for every parameter, for each `quantity_fns` entry (vectorized functions of the
    parameter draws, returning one value per draw), and for the joint log-likelihood of the simulated
    data on `n_loglik_draws` resamples, which catches a posterior that never left the prior. Weighted
    draws are ranked by their weighted CDF and resampled by weight for the log-likelihood; both are
    approximate for importance samples (see `sbc_pit`), and the record says which mode was used.

    Each replicate's ESS is the smaller of the Kish ESS of its weights and the sampler's own `ess`,
    because equal-weight MCMC output has a Kish ESS equal to its draw count however autocorrelated it
    is. For equal-weight draws that is an upper bound: when the returned pool of m draws is a random
    subsample of the chain the sampler measured, with ESS e, the pool's own ESS lies between
    1 / (1/m + 1/e) and min(m, e). The record reports the upper end as `ess` and counts a fit as
    low-ESS on the lower end, so that the subsampling cannot hide the warning.

    What is tested is the sample as delivered. Draws carrying less information than their count,
    whether autocorrelated or importance-weighted, under-represent the tails, so their ranks are
    over-dispersed by an amount of order 1 / ESS and a low-ESS fit reads as `posterior_too_narrow`
    even when it targets the right distribution. Neither the ESS nor a caveat corrects for that; they
    tell the reader that the Monte Carlo budget is a possible cause. To test the target distribution
    alone, have `fit_fn` return draws thinned to independence. A fit is counted as autocorrelated when
    it reports `mcmc_telemetry`, or returns equal-weight draws with a reported ESS below their count;
    the lower bound above applies to both. It is counted as a surrogate fit when it reports
    `surrogate_approximation`. Either adds a caveat to the record. Unweighted draws with no such
    report are taken to be independent, which is the caller's obligation when they were resampled
    from a weighted pool.

    Replicate i draws its truth, data, fit seed and diagnostics from its own child of
    `SeedSequence(seed)`, so it is the same replicate whatever `n_sims` is and in whatever order or
    process the replicates run.

    Uses no observed data. Truths come from the full prior and are never redrawn. A simulation or fit
    that fails is recorded as a missing rank, and with ranks missing the run passes only if it would
    have passed wherever they fell, and is called miscalibrated only if no placement could rescue it
    (see `sbc_evaluate_record`). A truth whose own log-likelihood is non-finite, and a derived quantity
    that is non-finite, also count as missing ranks, as does a NaN or +inf log-likelihood at a posterior
    draw (-inf is a valid zero likelihood). In the record, every `pit` list has one entry per attempted
    replicate, in order, with null where there is no rank.
    `max_wall_s` is checked between replicates, not during a fit. Pass `scope` to label a
    parameter-subset run; the verdict covers only that scope.
    """
    if int(n_sims) < 1:
        raise ValueError("simulation_based_calibration requires n_sims >= 1")
    names = [p.name for p in priors]
    extra = dict(quantity_fns or {})
    use_loglik = int(n_loglik_draws) > 0
    if not names or len(set(names)) != len(names):
        raise ValueError("simulation_based_calibration requires at least one prior and unique prior names")
    if use_loglik and LOGLIK_QUANTITY in names:
        raise ValueError(f"a parameter may not be named {LOGLIK_QUANTITY!r} while the log-likelihood quantity is on")
    if (clash := sorted((set(names) | ({LOGLIK_QUANTITY} if use_loglik else set())) & set(extra))):
        raise ValueError(f"quantity_fns names collide with parameters or {LOGLIK_QUANTITY!r}: {clash}")
    fit = fit_fn if fit_fn is not None else (lambda ll, pri, s: tempered_smc_amis(ll, list(pri), seed=s))
    settings = _json_ready(dict(fit_settings)) if fit_settings is not None else None  # before any fit runs
    t0 = time.monotonic()
    pits: dict[str, list[float]] = {q: [] for q in [*names, *extra, *([LOGLIK_QUANTITY] if use_loglik else [])]}
    replicates: list[dict[str, Any]] = []
    errors: list[str] = []
    ess_ok: list[float] = []
    ess_floor_ok: list[float] = []
    draws_ok: list[int] = []
    modes: set[str] = set()
    n_truth_ll_nonfinite = n_draw_ll_invalid = n_autocorrelated = n_surrogate = 0
    sampler_label, stopped_reason = "", "n_sims"

    def _note(stage: str, exc: BaseException | str) -> None:
        if len(errors) < _MAX_ERRORS_KEPT:
            errors.append(f"{stage}: {exc!r}"[:300])

    def _no_ranks(rec: dict[str, Any], status: str) -> None:
        rec["status"] = status
        for v in pits.values():  # keeps every pit list aligned with `replicates`
            v.append(float("nan"))

    for i in range(int(n_sims)):
        if max_wall_s is not None and (time.monotonic() - t0) >= float(max_wall_s):
            stopped_reason = "max_wall_s"
            break
        # Child i of SeedSequence(seed), i.e. SeedSequence(seed).spawn(n)[i] for any n > i, split so that
        # truths, data and fit seeds do not change when diagnostics are added or removed.
        sim_rng, diag_rng = (np.random.default_rng(c) for c in np.random.SeedSequence(int(seed), spawn_key=(i,)).spawn(2))
        theta = {p.name: float(p.sample(1, sim_rng)[0]) for p in priors}
        fit_seed = int(sim_rng.integers(1, 2**31 - 1))
        rec: dict[str, Any] = {"index": i, "status": "ok", "theta_true": theta, "fit_seed": fit_seed}
        replicates.append(rec)
        try:
            data = sim_single_fn(theta, sim_rng)
        except Exception as exc:  # a simulator that cannot run at this truth is an outcome to count
            _no_ranks(rec, "sim_failed")
            _note("simulate", exc)
            continue
        try:
            ll_fn = make_loglik_fn(data)
            res = fit(ll_fn, priors, fit_seed)
        except Exception as exc:
            _no_ranks(rec, "fit_error")
            _note("fit", exc)
            continue
        try:
            degenerate = bool(res.get("degenerate"))
            draws, w = ({}, None) if degenerate else _validated_fit(res, names)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            _no_ranks(rec, "fit_invalid")
            _note("fit result", exc)
            continue
        if degenerate:
            _no_ranks(rec, "fit_degenerate")
            continue
        n_draws = int(draws[names[0]].size)
        kish = float(n_draws) if w is None else 1.0 / float(np.sum(w * w))
        reported = _reported_ess(res)
        # A report within rounding of the Kish ESS is the Kish ESS; only a real shortfall replaces it.
        ess = kish if reported is None or reported >= kish * (1.0 - _ESS_DEFICIT_RTOL) else reported
        rec["ess"] = round(ess, 2)
        if ess < kish:
            rec["ess_kish"] = round(kish, 2)
        # Equal-weight draws are dependent when the sampler says they are MCMC output, or reports fewer
        # effective draws than draws (beyond rounding: a Kish ESS computed from equal weights, in single
        # precision especially, can fall a hair short of the count). They may then be a subsample of the
        # chain the sampler measured, and 1 / (1/m + 1/e) is the least their own ESS can be.
        equal_w = w is None or float(np.ptp(w)) <= 1e-12 * float(np.max(w))
        is_mcmc = res.get("mcmc_telemetry") is not None
        dependent = is_mcmc or (equal_w and reported is not None and reported < n_draws * (1.0 - _ESS_DEFICIT_RTOL))
        ess_floor = ess
        if dependent and equal_w and reported is not None:
            ess_floor = 0.0 if reported <= 0.0 else 1.0 / (1.0 / n_draws + 1.0 / reported)
            rec["ess_floor"] = round(ess_floor, 2)
        ess_floor_ok.append(ess_floor)
        if dependent:
            rec["autocorrelated"] = True
            n_autocorrelated += 1
        if res.get("surrogate_approximation"):
            rec["surrogate"] = True
            n_surrogate += 1
        ess_ok.append(ess)
        draws_ok.append(n_draws)
        modes.add("iid" if w is None else "weighted")
        sampler_label = sampler_label or str(res.get("sampler") or "")
        for nm in names:
            pits[nm].append(sbc_pit(draws[nm], w, theta[nm], diag_rng))
        for qn, qf in extra.items():
            try:
                q_draws = np.asarray(qf(draws), dtype=float)
                q_true = np.asarray(qf({k: np.array([v]) for k, v in theta.items()}), dtype=float)
                if q_draws.shape != (n_draws,) or q_true.shape != (1,):
                    raise ValueError(f"expected shapes ({n_draws},) and (1,), got {q_draws.shape} and {q_true.shape}")
                if not (np.isfinite(q_true[0]) and np.all(np.isfinite(q_draws if w is None else q_draws[w > 0.0]))):
                    raise ValueError("non-finite value; overflowed quantities would tie and rank as uniform noise")
                pits[qn].append(sbc_pit(q_draws, w, float(q_true[0]), diag_rng))
            except Exception as exc:
                pits[qn].append(float("nan"))
                _note(f"quantity {qn}", exc)
        if use_loglik:
            m = min(int(n_loglik_draws), n_draws)
            # I.i.d. draws are subsampled without replacement and stay i.i.d. Weighted draws are resampled
            # by weight: independent given the weighted sample, which is itself an approximation.
            idx = diag_rng.choice(n_draws, size=m, replace=False) if w is None else diag_rng.choice(n_draws, size=m, replace=True, p=w)
            try:
                ll = np.asarray(ll_fn({k: np.append(draws[k][idx], theta[k]) for k in names}), dtype=float)
                if ll.shape != (m + 1,):
                    raise ValueError(f"loglik_fn returned shape {ll.shape} for {m + 1} points")
                if not math.isfinite(float(ll[-1])):  # a likelihood that cannot score its own truth has nothing to rank
                    n_truth_ll_nonfinite += 1
                    pits[LOGLIK_QUANTITY].append(float("nan"))
                    _note(LOGLIK_QUANTITY, f"non-finite log-likelihood at the truth ({float(ll[-1])})")
                elif np.any(np.isnan(ll[:-1])) or np.any(np.isposinf(ll[:-1])):  # -inf is a valid zero likelihood
                    n_draw_ll_invalid += 1
                    pits[LOGLIK_QUANTITY].append(float("nan"))
                    _note(LOGLIK_QUANTITY, "NaN or +inf log-likelihood at a posterior draw")
                else:
                    pits[LOGLIK_QUANTITY].append(sbc_pit(ll[:-1], None, float(ll[-1]), diag_rng))
            except Exception as exc:
                pits[LOGLIK_QUANTITY].append(float("nan"))
                _note(LOGLIK_QUANTITY, exc)

    record: dict[str, Any] = {
        "scope": str(scope), "parameters": names, "sampler": sampler_label or "custom",
        "fit_fn_is_library_default": fit_fn is None,
        "fit_settings": settings,
        "rank_mode": "mixed" if len(modes) > 1 else (modes.pop() if modes else None),
        "n_sims_requested": int(n_sims), "stopped_reason": stopped_reason,
        "alpha": float(alpha), "n_bins": int(n_bins), "min_sims_for_verdict": MIN_SIMS_FOR_VERDICT,
        "n_sim_failures": sum(1 for r in replicates if r["status"] == "sim_failed"),
        "n_fit_failures": sum(1 for r in replicates if r["status"].startswith("fit_")),
        "n_truth_loglik_nonfinite": n_truth_ll_nonfinite, "n_draw_loglik_invalid": n_draw_ll_invalid,
        "ess_min": round(min(ess_ok), 2) if ess_ok else None,
        "ess_median": round(float(np.median(ess_ok)), 2) if ess_ok else None,
        "n_low_ess": sum(1 for e in ess_floor_ok if e < LOW_ESS),
        "n_autocorrelated_fits": n_autocorrelated, "n_surrogate_fits": n_surrogate,
        "n_draws_min": min(draws_ok) if draws_ok else None,
        "seed": int(seed), "wall_seconds": round(time.monotonic() - t0, 3),
        "pit": {q: [float(x) if math.isfinite(x) else None for x in v] for q, v in pits.items()},
        "replicates": replicates, "errors": errors,
    }
    out = {**sbc_evaluate_record(record), **record}
    if out_path is not None:
        atomic_write_text(Path(out_path), json.dumps(_json_ready(out), indent=2, allow_nan=False))
    return out
