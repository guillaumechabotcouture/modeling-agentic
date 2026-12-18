#!/usr/bin/env python3
"""Self-tests for v3/lib/sbc.py (simulation-based calibration of posterior samplers).

A conjugate Normal model supplies exact posteriors, so every verdict below has a known right answer.
Run directly with `--self-test` or via pytest. Zero LLM calls.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.lib import calib, calib_samplers, sbc

N_OBS, OBS_SD = 6, 0.8
PRIORS = [calib.PriorSpec("mu", "normal", 0.0, 2.0), calib.PriorSpec("nu", "normal", 1.0, 1.0)]
_CONJUGATE = (("mu", "y", 0.0, 2.0), ("nu", "z", 1.0, 1.0))


def _simulate(theta: dict[str, float], rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {"y": theta["mu"] + rng.normal(0.0, OBS_SD, N_OBS), "z": theta["nu"] + rng.normal(0.0, OBS_SD, N_OBS)}


def _make_loglik(data: dict[str, np.ndarray], obs_sd: float = OBS_SD) -> Callable[[dict[str, np.ndarray]], np.ndarray]:
    def _ll(p: dict[str, np.ndarray]) -> np.ndarray:
        return sum(-0.5 * np.sum(((data[key][None, :] - p[nm][:, None]) / obs_sd) ** 2, axis=1) for nm, key, _, _ in _CONJUGATE)
    _ll.data = data  # lets the exact-posterior fit below read the simulated dataset
    return _ll


def _posterior_moments(ll_fn: Any, ignore_data: bool = False) -> dict[str, tuple[float, float]]:
    """Exact conjugate posterior (mean, sd) of each parameter for the dataset behind `ll_fn`."""
    out = {}
    for nm, key, m0, s0 in _CONJUGATE:
        prec = 1.0 / s0 ** 2 + (0.0 if ignore_data else N_OBS / OBS_SD ** 2)
        out[nm] = ((m0 / s0 ** 2 + (0.0 if ignore_data else float(np.sum(ll_fn.data[key])) / OBS_SD ** 2)) / prec, prec ** -0.5)
    return out


def _exact_fit(scale: float = 1.0, shift: float = 0.0, ignore_data: bool = False, n_draws: int = 400, rho: float = 0.0):
    """Exact conjugate posterior draws, optionally distorted: sd x `scale`, mean + `shift` posterior sds.

    `rho` makes them a stationary AR(1) chain with the exact posterior as its marginal.
    """
    def _fit(ll_fn: Any, priors: Any, seed: int) -> dict[str, Any]:
        rng, draws = np.random.default_rng(seed), {}
        for nm, (mean, sd) in _posterior_moments(ll_fn, ignore_data).items():
            z = rng.standard_normal(n_draws)
            for k in range(1, n_draws if rho else 0):
                z[k] = rho * z[k - 1] + math.sqrt(1.0 - rho * rho) * z[k]
            draws[nm] = mean + shift * sd + scale * sd * z
        return {"all_draws": draws, "weights": None, "sampler": "exact_conjugate"}
    return _fit


def _run(fit_fn: Any = None, **kw: Any) -> dict[str, Any]:
    kw.setdefault("n_sims", 200)
    kw.setdefault("seed", 3)
    return sbc.simulation_based_calibration(_simulate, _make_loglik, PRIORS, fit_fn=fit_fn or _exact_fit(), **kw)


def _verdicts(res: dict[str, Any]) -> dict[str, str]:
    return {q: v["verdict"] for q, v in res["quantities"].items()}


def _ks_p(u: list[float]) -> float:
    return float(stats.kstest(u, "uniform").pvalue)


def test_sbc_pit_null_is_uniform_for_iid_ties_and_exact_weights() -> None:
    rng = np.random.default_rng(0)
    draws = np.arange(10.0)  # truth 3.5 has rank 4 of n=10, so the PIT lies in (4/11, 5/11)
    for _ in range(50):
        assert 4.0 / 11.0 <= sbc.sbc_pit(draws, None, 3.5, rng) <= 5.0 / 11.0
        assert sbc.sbc_pit(draws, None, -1.0, rng) <= 1.0 / 11.0
        assert sbc.sbc_pit(draws, None, 99.0, rng) >= 10.0 / 11.0
        assert 0.4 <= sbc.sbc_pit(draws, np.full(10, 7.0), 3.5, rng) <= 0.4 + 1e-12  # weighted CDF, any weight scale
    # Tied i.i.d. draws: a discrete posterior with one, two and fifty draws stays exactly uniform.
    for n in (1, 2, 50):
        u = [sbc.sbc_pit((rng.random(n) < 0.3).astype(float), None, float(rng.random() < 0.3), rng) for _ in range(4000)]
        assert _ks_p(u) > 1e-3, (n, _ks_p(u))
    # A weighted sample that is the posterior, however lopsided its weights, is uniform too.
    u = [sbc.sbc_pit([0.0, 1.0], [0.9, 0.1], float(rng.random() < 0.1), rng) for _ in range(4000)]
    assert _ks_p(u) > 1e-3 and abs(float(np.mean((np.array(u) < 0.1) | (np.array(u) > 0.9))) - 0.2) < 0.03
    # A one-point weighted "posterior" sitting on the true median has zero width and must look like it.
    u = [sbc.sbc_pit([0.0], [1.0], float(rng.standard_normal()), rng) for _ in range(200)]
    assert set(u) == {0.0, 1.0}
    assert sbc.sbc_uniformity_report({"q": u})["quantities"]["q"]["verdict"] == "posterior_too_narrow"
    # Infinite truths rank at the ends; NaN anywhere it matters gives no rank.
    assert sbc.sbc_pit(draws, None, float("-inf"), rng) <= 1.0 / 11.0 and sbc.sbc_pit(draws, None, float("inf"), rng) >= 10.0 / 11.0
    assert math.isnan(sbc.sbc_pit(draws, None, float("nan"), rng))
    assert math.isnan(sbc.sbc_pit([0.0, float("nan")], None, 0.5, rng))
    assert math.isnan(sbc.sbc_pit([0.0, float("nan")], [0.5, 0.5], 0.5, rng))
    assert sbc.sbc_pit([0.0, float("nan")], [1.0, 0.0], 0.5, rng) == 1.0  # a zero-weight NaN carries no mass
    assert math.isnan(sbc.sbc_pit([], None, 0.0, rng))
    for bad in (np.ones(3), np.r_[-1.0, np.full(9, 1.0)], np.r_[np.nan, np.full(9, 1.0)], np.r_[np.inf, np.full(9, 1.0)], np.zeros(10)):
        with pytest.raises(ValueError):
            sbc.sbc_pit(draws, bad, 0.0, rng)
    # Huge finite weights must not overflow into a zero-mass sample.
    assert sbc.sbc_pit([0.0, 1.0], [1e308, 1e308], 0.5, rng) == 0.5


def test_sbc_importance_weighted_null_and_low_ess_direction() -> None:
    """Importance sampling of N(0,1) from N(0,2^2): uniform at healthy ESS, over-dispersed at tiny ESS."""
    rng = np.random.default_rng(1)

    def pits(n_raw: int, n_rep: int) -> np.ndarray:
        out = []
        for _ in range(n_rep):
            x = 2.0 * rng.standard_normal(n_raw)
            lw = -0.5 * x * x + 0.5 * (x / 2.0) ** 2
            out.append(sbc.sbc_pit(x, np.exp(lw - lw.max()), float(rng.standard_normal()), rng))
        return np.array(out)

    healthy = pits(600, 3000)  # ESS near 400
    assert abs(float(healthy.var()) * 12.0 - 1.0) < 0.08 and _ks_p(list(healthy)) > 1e-3
    coarse = pits(4, 3000)  # ESS near 3: the missing tails show up as excess mass at the extremes
    assert float(coarse.var()) * 12.0 - 1.0 > 0.25
    assert sbc.sbc_uniformity_report({"q": coarse})["quantities"]["q"]["verdict"] == "posterior_too_narrow"


def test_sbc_passes_exact_posterior_and_names_each_planted_defect() -> None:
    ok = _run()
    assert ok["status"] == "pass" and ok["sbc_ok"] is True and ok["flagged"] == [] and ok["inconclusive_reasons"] == [], ok["quantities"]
    assert ok["n_sims_ok"] == ok["n_sims_attempted"] == 200 and ok["n_fit_failures"] == 0 and ok["n_truth_loglik_nonfinite"] == 0
    assert set(ok["quantities"]) == {"mu", "nu", sbc.LOGLIK_QUANTITY} and set(_verdicts(ok).values()) == {"uniform"}
    assert ok["fit_fn_is_library_default"] is False and ok["sampler"] == "exact_conjugate" and ok["n_low_ess"] == 0
    assert ok["rank_mode"] == "iid" and ok["caveats"] == [] and ok["n_draws_min"] == 400 and ok["fit_settings"] is None

    narrow = _run(_exact_fit(scale=0.6))
    assert narrow["status"] == "miscalibrated"
    assert _verdicts(narrow)["mu"] == _verdicts(narrow)["nu"] == "posterior_too_narrow", narrow["quantities"]
    # Over-concentrated draws fit the simulated data better than the truth does.
    assert _verdicts(narrow)[sbc.LOGLIK_QUANTITY] == "posterior_biased_high"

    wide = _run(_exact_fit(scale=1.8))
    assert _verdicts(wide)["mu"] == _verdicts(wide)["nu"] == "posterior_too_wide", wide["quantities"]

    for shift in (0.6, 10.0):  # a gross shift also overfills one tail; it must still be called a shift
        high, low = _run(_exact_fit(shift=shift)), _run(_exact_fit(shift=-shift))
        assert _verdicts(high)["mu"] == _verdicts(high)["nu"] == "posterior_biased_high", (shift, high["quantities"])
        assert _verdicts(low)["mu"] == _verdicts(low)["nu"] == "posterior_biased_low", (shift, low["quantities"])
    gross = _run(_exact_fit(shift=10.0))["quantities"]["mu"]
    assert gross["mean_shift_significant"] and gross["tail_mass_significant"]

    # A "posterior" that never left the prior has uniform parameter ranks; only the log-likelihood sees it.
    stuck = _run(_exact_fit(ignore_data=True))
    assert _verdicts(stuck)["mu"] == _verdicts(stuck)["nu"] == "uniform", stuck["quantities"]
    assert stuck["status"] == "miscalibrated" and stuck["flagged"] == [sbc.LOGLIK_QUANTITY]
    assert _verdicts(stuck)[sbc.LOGLIK_QUANTITY] == "posterior_biased_low"


def test_sbc_library_samplers_pass_and_noise_mismatch_is_caught() -> None:
    def amis(ll: Any, pri: Any, seed: int) -> dict[str, Any]:
        return calib.amis_imis(ll, list(pri), n_init=2000, n_steps=3, n_batch=800, ess_target=800, seed=seed)

    def tempered(ll: Any, pri: Any, seed: int) -> dict[str, Any]:
        return calib.tempered_smc_amis(ll, list(pri), seed=seed)

    for label, fit in (("amis_imis", amis), ("tempered_smc_amis", tempered)):
        res = _run(fit, n_sims=80, seed=12, fit_settings={"sampler": label})
        assert res["status"] == "pass", (label, res["quantities"])
        assert res["sampler"] == label and res["ess_min"] > 200.0 and res["fit_settings"] == {"sampler": label}
        assert res["rank_mode"] == "weighted" and res["caveats"] == ["weighted_ranks_have_an_approximate_null"]

    # The likelihood assumes half the simulator's observation noise, so every posterior is too narrow.
    bad = sbc.simulation_based_calibration(
        _simulate, lambda d: _make_loglik(d, obs_sd=OBS_SD / 2.0), PRIORS, fit_fn=amis, n_sims=80, seed=12,
    )
    assert bad["status"] == "miscalibrated", bad["quantities"]
    assert _verdicts(bad)["mu"] == _verdicts(bad)["nu"] == "posterior_too_narrow", bad["quantities"]

    # Derived quantities are ranked too, and the default fit_fn is recorded as such.
    derived = sbc.simulation_based_calibration(
        _simulate, _make_loglik, PRIORS, n_sims=25, seed=12, n_loglik_draws=0,
        quantity_fns={"mu_plus_nu": lambda p: p["mu"] + p["nu"]},
    )
    assert derived["fit_fn_is_library_default"] is True and derived["sampler"] == "tempered_smc_amis"
    assert _run(n_sims=1, fit_settings={})["fit_settings"] == {}
    assert set(derived["quantities"]) == {"mu", "nu", "mu_plus_nu"} and derived["quantities"]["mu_plus_nu"]["n"] == 25


def test_sbc_loglik_rank_survives_sorted_draws_and_tiny_resamples() -> None:
    """A Bernoulli model with sorted exact Beta draws: dependent resampling would break the rank null."""
    priors = [calib.PriorSpec("theta", "uniform", 0.0, 1.0)]

    def make_ll(y: int) -> Any:
        fn = lambda p: np.log(np.where(y, p["theta"], 1.0 - p["theta"]))  # noqa: E731
        fn.y = y
        return fn

    def fit_sorted(ll_fn: Any, pri: Any, seed: int) -> dict[str, Any]:
        return {"all_draws": {"theta": np.sort(np.random.default_rng(seed).beta(1 + ll_fn.y, 2 - ll_fn.y, 500))}, "weights": None}

    res = sbc.simulation_based_calibration(
        lambda th, rng: int(rng.random() < th["theta"]), make_ll, priors, fit_fn=fit_sorted, n_sims=1500, n_loglik_draws=2, seed=5,
    )
    assert res["status"] == "pass" and _verdicts(res) == {"theta": "uniform", sbc.LOGLIK_QUANTITY: "uniform"}, res["quantities"]


def _crashing(fit_fn: Any, every: int) -> Any:
    """Wrap a fit so that every `every`-th call raises."""
    calls = {"n": 0}

    def _fit(ll_fn: Any, priors: Any, seed: int) -> Any:
        calls["n"] += 1
        if calls["n"] % every == 0:
            raise RuntimeError("sampler crashed")
        return fit_fn(ll_fn, priors, seed)
    return _fit


def test_sbc_verdict_must_survive_wherever_discarded_replicates_would_have_fallen() -> None:
    # A simulator that rejects part of the prior, paired with a sampler that is wrong in exactly that part.
    priors = [calib.PriorSpec("theta", "uniform", 0.0, 1.0)]

    def selected(cut: float, n_sims: int) -> dict[str, Any]:
        def sim(theta: dict[str, float], rng: np.random.Generator) -> int:
            if theta["theta"] > cut:
                raise FloatingPointError("simulator cannot run at this truth")
            return 0

        def truncated_fit(ll_fn: Any, pri: Any, seed: int) -> dict[str, Any]:
            return {"all_draws": {"theta": np.random.default_rng(seed).uniform(0.0, cut, 400)}, "weights": None}

        return sbc.simulation_based_calibration(sim, lambda y: (lambda p: np.zeros_like(p["theta"])), priors, fit_fn=truncated_fit, n_sims=n_sims, seed=2)

    for cut in (0.5, 0.9):  # half the prior, then only its top tenth
        sel = selected(cut, 500)
        assert set(_verdicts(sel).values()) == {"uniform"}, sel["quantities"]  # the survivors alone look fine
        assert sel["status"] == "inconclusive" and sel["sbc_ok"] is False, (cut, sel["failure_frac"])
        assert sel["inconclusive_reasons"] == ["pass_depends_on_missing_ranks"]
        assert sel["caveats"] == ["quantity_verdicts_describe_surviving_ranks_only"]
        assert sel["n_sim_failures"] == sum(1 for r in sel["replicates"] if r["theta_true"]["theta"] > cut) > 20
        assert sel["n_sims_attempted"] == 500 and sel["failure_frac"] == pytest.approx(sel["n_sim_failures"] / 500, abs=1e-4)
        assert any("FloatingPointError" in e for e in sel["errors"]) and len(sel["errors"]) <= 5

    # The converse: a correct sampler whose simulator fails for mid-prior truths loses its middle ranks. The
    # survivors look over-dispersed, but restoring the lost ranks would restore uniformity, so no conviction.
    def sim_hollow(theta: dict[str, float], rng: np.random.Generator) -> int:
        if 0.4 < theta["theta"] < 0.6:
            raise FloatingPointError("simulator cannot run at this truth")
        return 0

    exact_uniform = lambda ll_fn, pri, seed: {"all_draws": {"theta": np.random.default_rng(seed).uniform(0.0, 1.0, 400)}, "weights": None}  # noqa: E731
    hollow = sbc.simulation_based_calibration(sim_hollow, lambda y: (lambda p: np.zeros_like(p["theta"])), priors, fit_fn=exact_uniform, n_sims=1000, seed=2)
    assert _verdicts(hollow)["theta"] == "posterior_too_narrow" and hollow["flagged"] == ["theta"]  # what the survivors alone say
    assert hollow["status"] == "inconclusive" and hollow["inconclusive_reasons"] == ["rejection_depends_on_missing_ranks"]
    assert hollow["rejection_unavoidable"] == [] and 150 < hollow["n_sim_failures"] < 250

    # Every way a sampler result can be unusable is a recorded failure, never a crash and never a rank.
    def flaky_fit(ll_fn: Any, priors_: Any, seed: int) -> Any:
        flaky_fit.calls += 1
        kind = flaky_fit.calls % 10
        if kind == 1:
            raise RuntimeError("sampler crashed")
        if kind == 2:
            return {"degenerate": True, "all_draws": {"mu": np.array([]), "nu": np.array([])}, "weights": np.array([])}
        good = _exact_fit()(ll_fn, priors_, seed)
        if kind == 3:
            return {**good, "all_draws": {**good["all_draws"], "nu": good["all_draws"]["nu"][:2]}}  # unequal lengths
        if kind == 4:
            return {**good, "weights": np.r_[-1.0, np.full(399, 1.0)]}  # signed weights
        if kind == 5:
            return {**good, "all_draws": {**good["all_draws"], "nu": np.full(400, np.nan)}}  # unusable parameter
        if kind == 6:
            return None  # not a result at all
        if kind == 7:
            return {"all_draws": {"mu": np.array([0.0]), "nu": np.array([1.0])}, "weights": None}  # one draw has no width
        if kind == 8:
            return {**good, "weights": np.full(400, 1e308)}  # finite weights whose sum overflows are still usable
        return good

    flaky_fit.calls = 0
    flaky = _run(flaky_fit, n_sims=100, seed=4)
    assert {r["status"] for r in flaky["replicates"]} == {"ok", "fit_error", "fit_degenerate", "fit_invalid"}
    assert flaky["n_sims_ok"] == 30 and flaky["n_fit_failures"] == 70 and flaky["failure_frac"] == 0.7
    assert flaky["rank_mode"] == "mixed" and flaky["status"] == "inconclusive"
    assert flaky["inconclusive_reasons"] == ["pass_depends_on_missing_ranks"]
    assert flaky["caveats"] == ["weighted_ranks_have_an_approximate_null", "quantity_verdicts_describe_surviving_ranks_only"]
    assert flaky["n_missing_by_quantity"] == {"mu": 70, "nu": 70, sbc.LOGLIK_QUANTITY: 70}
    # Every pit list has one entry per attempted replicate, null exactly where the replicate has no rank.
    for q, v in flaky["pit"].items():
        assert [x is None for x in v] == [r["status"] != "ok" for r in flaky["replicates"]], q

    # A rare crash cannot hide anything, so a clean run still passes and a defective one is still convicted.
    rare_ok = _run(_crashing(_exact_fit(), 100), n_sims=200)
    assert rare_ok["n_fit_failures"] == 2 and rare_ok["status"] == "pass" and rare_ok["inconclusive_reasons"] == []
    rare_bad = _run(_crashing(_exact_fit(scale=0.6), 100), n_sims=200)
    assert rare_bad["n_fit_failures"] == 2 and rare_bad["status"] == "miscalibrated" and rare_bad["inconclusive_reasons"] == []
    assert {"mu", "nu"} <= set(rare_bad["rejection_unavoidable"])  # no placement of two lost ranks could rescue it

    # A derived quantity that raises, or returns the wrong shape, is missing rather than silently ranked.
    def broken_quantity(p: dict[str, np.ndarray]) -> np.ndarray:
        raise ZeroDivisionError("no such quantity")

    unusable = (
        ("derived", broken_quantity),
        ("collapsed", lambda p: np.array([float(np.mean(p["mu"] + p["nu"]))])),
        ("overflowed", lambda p: np.full(p["mu"].shape, np.inf)),  # ties everywhere would rank as uniform noise
    )
    for name, fn in unusable:
        partial = _run(quantity_fns={name: fn})
        assert partial["n_sims_ok"] == 200 and partial["quantities"][name] == {"n": 0, "hist": [0] * 10, "verdict": "insufficient_sims"}
        assert partial["status"] == "inconclusive" and partial["n_missing_by_quantity"] == {name: 200}, name
        assert partial["inconclusive_reasons"] == ["quantity_not_tested"], name

    # A likelihood that scores every point, the truth included, as impossible has nothing to rank.
    stuck_prior = lambda ll_fn, pri, seed: {"all_draws": {"theta": np.random.default_rng(seed).uniform(0.0, 1.0, 400)}, "weights": None}  # noqa: E731
    dead = sbc.simulation_based_calibration(
        lambda th, rng: 0, lambda y: (lambda p: np.full(p["theta"].shape, -np.inf)), priors, fit_fn=stuck_prior, n_sims=200, seed=3,
    )
    assert dead["n_truth_loglik_nonfinite"] == 200 and dead["n_missing_by_quantity"] == {sbc.LOGLIK_QUANTITY: 200}
    assert dead["status"] == "inconclusive" and _verdicts(dead)["theta"] == "uniform" and dead["inconclusive_reasons"] == ["quantity_not_tested"]

    timed_out = _run(n_sims=50, max_wall_s=0.0)
    assert timed_out["stopped_reason"] == "max_wall_s" and timed_out["n_sims_attempted"] == 0 and timed_out["status"] == "inconclusive"
    assert _run(n_sims=10)["inconclusive_reasons"] == ["too_few_successful_replicates"]


def test_sbc_rejects_ambiguous_names_and_bad_arguments() -> None:
    for kw in ({"quantity_fns": {"mu": lambda p: p["mu"]}}, {"quantity_fns": {sbc.LOGLIK_QUANTITY: lambda p: p["mu"]}}, {"n_sims": 0}):
        with pytest.raises(ValueError):
            _run(**kw)
    clash = [calib.PriorSpec(sbc.LOGLIK_QUANTITY, "normal", 0.0, 1.0)]
    with pytest.raises(ValueError):
        sbc.simulation_based_calibration(_simulate, _make_loglik, clash)
    with pytest.raises(ValueError):
        sbc.simulation_based_calibration(_simulate, _make_loglik, [PRIORS[0], PRIORS[0]])
    with pytest.raises(ValueError):
        sbc.simulation_based_calibration(_simulate, _make_loglik, [])


def test_sbc_truths_do_not_depend_on_which_diagnostics_run() -> None:
    base = _run(n_sims=30, seed=8)
    more = _run(n_sims=30, seed=8, n_loglik_draws=0, quantity_fns={"mu_plus_nu": lambda p: p["mu"] + p["nu"]})
    assert [r["theta_true"] for r in base["replicates"]] == [r["theta_true"] for r in more["replicates"]]
    assert [r["fit_seed"] for r in base["replicates"]] == [r["fit_seed"] for r in more["replicates"]]
    assert _run(n_sims=30, seed=8)["pit"] == base["pit"]  # and a rerun reproduces every rank
    # Replicate i depends on (seed, i) alone: a shorter run is a prefix of a longer one, rank for rank.
    short = _run(n_sims=10, seed=8)
    assert short["replicates"] == base["replicates"][:10]
    assert all(short["pit"][q] == base["pit"][q][:10] for q in base["pit"])
    sim_rng = np.random.default_rng(np.random.SeedSequence(8).spawn(30)[7].spawn(2)[0])
    assert base["replicates"][7]["theta_true"] == {pr.name: float(pr.sample(1, sim_rng)[0]) for pr in PRIORS}
    assert base["replicates"][7]["fit_seed"] == int(sim_rng.integers(1, 2**31 - 1))
    assert _run(n_sims=10, seed=9)["replicates"][0]["theta_true"] != base["replicates"][0]["theta_true"]


def test_sbc_stored_record_reproduces_its_own_verdict() -> None:
    def roundtrip(**kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "nested" / "sbc.json"
            res = _run(out_path=out_p, **kw)
            doc = json.loads(out_p.read_text(encoding="utf-8"), parse_constant=lambda tok: pytest.fail(f"non-strict JSON token {tok}"))
        return res, doc

    res, doc = roundtrip(fit_fn=_exact_fit(scale=0.6), n_sims=120, seed=9, scope="two-parameter conjugate check")
    assert doc["scope"] == "two-parameter conjugate check" and doc["parameters"] == ["mu", "nu"] and doc["seed"] == 9
    assert doc["pit"] == res["pit"]  # full precision survives serialization
    again = sbc.sbc_evaluate_record(doc)
    assert again["status"] == res["status"] == doc["status"] == "miscalibrated" and again["flagged"] == res["flagged"]
    assert {q: v["verdict"] for q, v in again["quantities"].items()} == _verdicts(res)
    assert all(again["quantities"][q]["p_tail"] == res["quantities"][q]["p_tail"] for q in res["quantities"])

    # Missing ranks are part of the record, so an inconclusive run stays inconclusive on recomputation.
    res2, doc2 = roundtrip(fit_fn=_crashing(_exact_fit(), 2), n_sims=100, seed=9)
    assert res2["status"] == doc2["status"] == sbc.sbc_evaluate_record(doc2)["status"] == "inconclusive"
    assert sbc.sbc_uniformity_report(doc2["pit"])["status"] == "pass"  # the surviving ranks alone would have said otherwise

    # Evaluating stored ranks: the reviewer's deterministic case, and the caveat attached to weighted ranks.
    grid = [float(x) for x in (np.arange(1000) + 0.5) / 1000]
    hollow = [x for x in grid if not 0.4 < x < 0.6]
    lost = {"alpha": 0.05, "pit": {"q": hollow}, "replicates": [{"status": "ok"}] * 800 + [{"status": "sim_failed"}] * 200}
    assert sbc.sbc_uniformity_report({"q": hollow})["status"] == "miscalibrated" and sbc.sbc_uniformity_report({"q": grid})["status"] == "pass"
    assert sbc.sbc_evaluate_record(lost)["status"] == "inconclusive"
    full = {"alpha": 0.05, "pit": {"q": grid}, "replicates": [{"status": "ok"}] * 1000}
    assert sbc.sbc_evaluate_record(full)["caveats"] == [] and sbc.sbc_evaluate_record({**full, "rank_mode": "iid"})["caveats"] == []
    for mode in ("weighted", "mixed"):
        assert sbc.sbc_evaluate_record({**full, "rank_mode": mode})["caveats"] == ["weighted_ranks_have_an_approximate_null"]

    # Values a hair inside the outer deciles count as tail mass; rounding them to 5 places would erase it.
    edge = [0.099999] * 10 + [0.900001] * 10 + list(np.linspace(0.105, 0.895, 80))
    assert sbc.sbc_uniformity_report({"q": edge})["quantities"]["q"]["tail_frac"] == 0.2
    assert sbc.sbc_uniformity_report({"q": json.loads(json.dumps(edge))})["quantities"]["q"]["tail_frac"] == 0.2
    assert sbc.sbc_uniformity_report({"q": [round(x, 5) for x in edge]})["quantities"]["q"]["tail_frac"] == 0.0
    # Missing values are stored as null and leave their quantity untested, which is not a pass.
    sparse = sbc.sbc_uniformity_report({"q": [0.5, None, float("nan")], "r": list(np.linspace(0.01, 0.99, 50))})
    assert sparse["quantities"]["q"] == {"n": 1, "hist": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0], "verdict": "insufficient_sims"}
    assert sparse["quantities"]["r"]["verdict"] == "uniform" and sparse["status"] == "inconclusive" and sparse["sbc_ok"] is False


def test_sbc_ess_is_the_smaller_of_kish_and_sampler_reported() -> None:
    def with_fields(**fields: Any) -> Any:
        def _fit(ll_fn: Any, priors: Any, seed: int) -> dict[str, Any]:
            return {**_exact_fit()(ll_fn, priors, seed), **fields}
        return _fit

    # Equal-weight MCMC output: Kish ESS is the draw count, the chain ESS is what the sampler says it is.
    mcmc = _run(with_fields(weights=np.full(400, 0.25), ess=60.0, mcmc_telemetry={}), n_sims=30)
    assert mcmc["ess_min"] == mcmc["ess_median"] == 60.0 and mcmc["n_low_ess"] == 30 and mcmc["n_autocorrelated_fits"] == 30
    assert all(r["ess"] == 60.0 and r["ess_kish"] == 400.0 and r["autocorrelated"] is True for r in mcmc["replicates"])
    assert all(r["ess_floor"] == round(1.0 / (1.0 / 400 + 1.0 / 60), 2) for r in mcmc["replicates"])
    assert mcmc["caveats"] == ["weighted_ranks_have_an_approximate_null", "low_ess_replicates", "autocorrelated_mcmc_ranks"]
    # A report above the Kish ESS, or one that is not a usable number, leaves the Kish ESS in place.
    for junk in (5000.0, float("nan"), float("inf"), -1.0, True, "600", None, [60.0]):
        res = _run(with_fields(weights=np.full(400, 0.25), ess=junk), n_sims=25)
        assert res["ess_min"] == 400.0 and res["n_low_ess"] == 0 and res["n_autocorrelated_fits"] == 0, junk
        assert all("ess_kish" not in r and "autocorrelated" not in r and "ess_floor" not in r for r in res["replicates"]), junk
    # Unweighted draws that the sampler itself reports as dependent are not an exact-null sample.
    dep = _run(with_fields(ess=np.float64(150.0)), n_sims=25)
    assert dep["rank_mode"] == "iid" and dep["ess_min"] == 150.0 and dep["caveats"] == ["autocorrelated_mcmc_ranks"]
    assert _run(with_fields(ess=400), n_sims=25)["caveats"] == []  # as many effective draws as draws
    # A pool that may be a subsample of the measured chain has an ESS between 1/(1/m + 1/e) and min(m, e).
    # The record reports the upper end and warns on the lower: 2,000 draws at a chain ESS of 101 can hold
    # as few as 96 effective draws, and at 120 at least 113.
    for chain_ess, low in ((101.0, 25), (120.0, 0)):
        pool = _run(lambda ll, pri, sd, e=chain_ess: {**_exact_fit(n_draws=2000)(ll, pri, sd), "weights": np.ones(2000), "ess": e}, n_sims=25)
        assert pool["ess_min"] == chain_ess and pool["n_low_ess"] == low and pool["n_autocorrelated_fits"] == 25, chain_ess
        assert ("low_ess_replicates" in pool["caveats"]) is bool(low)
    # Known MCMC output gets the floor even when the chain ESS exceeds the pool size: 150 draws kept from
    # a chain with ESS 200 can hold as few as 86 effective draws.
    kept = _run(lambda ll, pri, sd: {**_exact_fit(n_draws=150)(ll, pri, sd), "weights": np.ones(150), "ess": 200.0, "mcmc_telemetry": {}}, n_sims=25)
    assert kept["ess_min"] == 150.0 and kept["n_low_ess"] == 25 and all(r["ess_floor"] == round(1.0 / (1.0 / 150 + 1.0 / 200), 2) for r in kept["replicates"])
    # Independent equal-weight draws whose reported ESS is their own Kish ESS, rounding error included, are
    # not dependent, in double or single precision. A real shortfall of one part in a thousand still is.
    # At exactly LOW_ESS draws the rounding must not tip the fit under the threshold either.
    for n_w, dtype in ((150, np.float64), (120, np.float32), (int(sbc.LOW_ESS), np.float32)):
        w_eq = np.full(n_w, 1.0 / n_w, dtype=dtype)
        kish_eq = np.sum(w_eq) ** 2 / np.sum(w_eq * w_eq)
        assert float(kish_eq) != n_w  # the rounding error this guards against, in either direction
        indep = _run(lambda ll, pri, sd, n=n_w, w=w_eq, e=kish_eq: {**_exact_fit(n_draws=n)(ll, pri, sd), "weights": w, "ess": e}, n_sims=25)
        assert indep["ess_min"] == float(n_w) and indep["n_low_ess"] == 0 and indep["n_autocorrelated_fits"] == 0, (n_w, dtype)
        assert indep["caveats"] == ["weighted_ranks_have_an_approximate_null"], (n_w, dtype)
        assert all("ess_floor" not in r and "autocorrelated" not in r for r in indep["replicates"]), dtype
    assert _run(with_fields(ess=399.6), n_sims=25)["n_autocorrelated_fits"] == 25
    # Unequal weights are an importance sample, not a subsampled chain: no floor, and no autocorrelation flag.
    lopsided = _run(with_fields(weights=np.r_[np.full(200, 3.0), np.full(200, 1.0)], ess=150.0), n_sims=25)
    assert lopsided["ess_min"] == 150.0 and lopsided["n_autocorrelated_fits"] == 0 and all("ess_floor" not in r for r in lopsided["replicates"])
    surrogate = _run(with_fields(surrogate_approximation=True), n_sims=25)
    assert surrogate["n_surrogate_fits"] == 25 and surrogate["caveats"] == ["surrogate_approximation"]
    assert all(r["surrogate"] is True for r in surrogate["replicates"])
    # The counts are part of the record, so the caveats survive a recomputation from stored JSON.
    assert sbc.sbc_evaluate_record(json.loads(json.dumps(sbc._json_ready(mcmc))))["caveats"] == mcmc["caveats"]

    # What is tested is the sample as delivered. A chain on the exact posterior that holds about two
    # independent draws' worth of information under-represents the tails, and that is what the verdict
    # says; the caveats point at the budget as the cause, and the same chain without the dependence passes.
    def sticky(ll_fn: Any, priors: Any, seed: int) -> dict[str, Any]:
        return {**_exact_fit(rho=0.99)(ll_fn, priors, seed), "ess": 400.0 * 0.01 / 1.99, "mcmc_telemetry": {"sweeps": 400}}

    chain = _run(sticky, n_loglik_draws=0)
    assert chain["status"] == "miscalibrated" and _verdicts(chain) == {"mu": "posterior_too_narrow", "nu": "posterior_too_narrow"}
    assert chain["caveats"] == ["low_ess_replicates", "autocorrelated_mcmc_ranks"] and chain["ess_median"] < 3.0
    assert _run(_exact_fit(rho=0.0), n_loglik_draws=0)["status"] == "pass"

    # A sampler may return unweighted posterior_draws alone; weights need the all_draws they belong to.
    def posterior_only(ll_fn: Any, priors: Any, seed: int) -> dict[str, Any]:
        return {"posterior_draws": _exact_fit()(ll_fn, priors, seed)["all_draws"]}

    only = _run(posterior_only)
    assert only["status"] == "pass" and only["rank_mode"] == "iid" and only["caveats"] == [] and only["n_draws_min"] == 400
    assert only["pit"] == _run()["pit"]  # the same draws rank the same from either field

    def orphan_weights(ll_fn: Any, priors: Any, seed: int) -> dict[str, Any]:
        return {**posterior_only(ll_fn, priors, seed), "weights": np.full(400, 1.0)}

    orphan = _run(orphan_weights, n_sims=25)
    assert {r["status"] for r in orphan["replicates"]} == {"fit_invalid"} and any("without the all_draws" in e for e in orphan["errors"])

    # The library's MCMC sampler: its chain ESS, far below its draw count, is what the record carries.
    def waste_free(ll_fn: Any, priors: Any, seed: int) -> dict[str, Any]:
        return calib_samplers.waste_free_smc_mcmc(ll_fn, list(priors), seed=seed)

    lib = _run(waste_free, n_sims=25, seed=1)
    assert lib["sampler"] == "waste_free_smc_mcmc" and lib["n_sims_ok"] == 25 and lib["n_autocorrelated_fits"] == 25
    assert lib["ess_median"] < 0.5 * lib["n_draws_min"] and "autocorrelated_mcmc_ranks" in lib["caveats"]
    assert all(r["ess"] < r["ess_kish"] and r["ess_kish"] >= lib["n_draws_min"] for r in lib["replicates"])


def test_sbc_ks_rejection_survives_missing_ranks_when_no_completion_can_rescue_it() -> None:
    # Mean 0.5 and outer-decile mass 0.2 exactly, so only Kolmogorov-Smirnov sees the two interior clumps.
    clumped = [*np.linspace(0.001, 0.099, 20), *np.linspace(0.26, 0.30, 80), *np.linspace(0.70, 0.74, 80), *np.linspace(0.901, 0.999, 20)]
    grid = [float(x) for x in (np.arange(200) + 0.5) / 200]
    shape = sbc.sbc_uniformity_report({"q": clumped})["quantities"]["q"]
    assert shape["verdict"] == "non_uniform" and not shape["mean_shift_significant"] and not shape["tail_mass_significant"]
    assert shape["tail_frac"] == 0.2 and shape["p_ks"] < 1e-6

    ok200 = [{"status": "ok"}] * 200
    # One rank lost elsewhere (here, one log-likelihood) must not downgrade a complete quantity's rejection.
    one_lost = sbc.sbc_evaluate_record({"alpha": 0.05, "pit": {"q": clumped, sbc.LOGLIK_QUANTITY: [*grid[:199], None]}, "replicates": ok200})
    assert one_lost["status"] == "miscalibrated" and one_lost["rejection_unavoidable"] == ["q"] and one_lost["inconclusive_reasons"] == []
    assert one_lost["n_missing_by_quantity"] == {sbc.LOGLIK_QUANTITY: 1}
    # Nor do a few lost ranks of its own: ten more ranks cannot fill two clumps of eighty.
    few = sbc.sbc_evaluate_record({"alpha": 0.05, "pit": {"q": clumped}, "replicates": ok200 + [{"status": "fit_error"}] * 10})
    assert few["status"] == "miscalibrated" and few["rejection_unavoidable"] == ["q"]
    # Enough lost ranks could level the clumps, so the rejection no longer stands.
    many = sbc.sbc_evaluate_record({"alpha": 0.05, "pit": {"q": clumped}, "replicates": ok200 + [{"status": "fit_error"}] * 400})
    assert many["status"] == "inconclusive" and many["inconclusive_reasons"] == ["rejection_depends_on_missing_ranks"]

    # The bound itself: no completion, random or adversarial, has a smaller statistic or a larger p-value.
    rng = np.random.default_rng(11)
    for _ in range(300):
        n_obs, n_miss = int(rng.integers(1, 40)), int(rng.integers(0, 15))
        u = rng.beta(*rng.uniform(0.3, 3.0, 2), n_obs)
        n = n_obs + n_miss
        srt, j = np.sort(u), np.arange(1, n_obs + 1)
        d_lb = max(0.0, float(np.max(j / n - srt)), float(np.max(srt - (j - 1 + n_miss) / n)))
        fills = [rng.random(n_miss), np.zeros(n_miss), np.ones(n_miss), np.full(n_miss, 0.5), np.linspace(0.0, 1.0, n_miss), rng.choice(u, n_miss)]
        for fill in fills:
            ks = stats.kstest(np.r_[u, fill], "uniform", method="exact")
            assert ks.statistic >= d_lb - 1e-12 and ks.pvalue <= float(stats.kstwo.sf(d_lb, n)) + 1e-12
        # A bound that rejects means every completion rejects, which is what "unavoidable" claims.
        if float(stats.kstwo.sf(d_lb, n)) < 0.01:
            assert sbc._rejection_is_unavoidable(u, n_miss, 0.01)


def test_sbc_invalid_draw_loglik_is_a_missing_rank_and_stored_ranks_are_validated() -> None:
    def make_ll(bad: float) -> Any:
        def factory(data: Any) -> Any:
            good = _make_loglik(data)

            def _ll(p: dict[str, np.ndarray]) -> np.ndarray:
                out = np.array(good(p), dtype=float)
                out[0] = bad  # a posterior draw; the truth is scored last
                return out
            _ll.data = data
            return _ll
        return factory

    for bad in (float("nan"), float("inf")):
        res = sbc.simulation_based_calibration(_simulate, make_ll(bad), PRIORS, fit_fn=_exact_fit(), n_sims=40, seed=3)
        assert res["n_draw_loglik_invalid"] == 40 and res["n_truth_loglik_nonfinite"] == 0, bad
        assert res["n_missing_by_quantity"] == {sbc.LOGLIK_QUANTITY: 40} and res["status"] == "inconclusive", bad
        assert res["pit"][sbc.LOGLIK_QUANTITY] == [None] * 40 and any("posterior draw" in e for e in res["errors"]), bad
        assert _verdicts(res)["mu"] == _verdicts(res)["nu"] == "uniform"  # the parameter ranks are untouched
    zero = sbc.simulation_based_calibration(_simulate, make_ll(float("-inf")), PRIORS, fit_fn=_exact_fit(), n_sims=40, seed=3)
    assert zero["n_draw_loglik_invalid"] == 0 and zero["quantities"][sbc.LOGLIK_QUANTITY]["n"] == 40  # zero likelihood is a value

    # ... and it ranks as one: when every draw is impossible and the truth is not, the truth ranks above all 50 of them.
    def only_truth_possible(data: Any) -> Any:
        good = _make_loglik(data)

        def _ll(p: dict[str, np.ndarray]) -> np.ndarray:
            out = np.array(good(p), dtype=float)
            out[:-1] = -np.inf
            return out
        _ll.data = data
        return _ll

    top = sbc.simulation_based_calibration(_simulate, only_truth_possible, PRIORS, fit_fn=_exact_fit(), n_sims=40, seed=3, n_loglik_draws=50)
    assert top["n_draw_loglik_invalid"] == 0 and all(50.0 / 51.0 <= x <= 1.0 for x in top["pit"][sbc.LOGLIK_QUANTITY])
    assert _verdicts(top)[sbc.LOGLIK_QUANTITY] == "posterior_biased_low"  # the draws fit the data worse than the truth does

    # Stored ranks outside [0, 1], or more of them than successful replicates, are a malformed record.
    for bad_pit in ([1.2] * 30, [-0.01, *([0.5] * 29)]):
        with pytest.raises(ValueError, match="must lie in"):
            sbc.sbc_uniformity_report({"q": bad_pit})
    assert sbc.sbc_uniformity_report({"q": [0.0, 1.0] * 15})["quantities"]["q"]["n"] == 30  # the ends are valid ranks
    with pytest.raises(ValueError, match="more ranks than successful replicates"):
        sbc.sbc_evaluate_record({"alpha": 0.05, "pit": {"q": [0.5] * 30}, "replicates": [{"status": "ok"}] * 29 + [{"status": "fit_error"}]})
    with pytest.raises(ValueError, match="more ranks than successful replicates"):
        sbc.sbc_evaluate_record({"alpha": 0.05, "pit": {"q": [0.5] * 30}})

    # The written record is strict JSON whatever NumPy types the caller's settings carry, and is never
    # written through a symlink.
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "deep" / "sbc.json"
        boxed = np.empty((), dtype=object)
        boxed[()] = np.array(3)  # a 0-D object array wrapping another array
        settings = {
            "n": np.array(3), "x": np.float64(0.5), "grid": np.arange(2), "bad": np.array(np.nan), "nest": {"k": (np.int64(1), np.array(2.5))},
            "stages": np.array([{"n": np.array(3)}, None], dtype=object), "empty": np.array([]), "tag": {1, 2}, "boxed": boxed,
        }
        res = _run(n_sims=25, out_path=out_p, fit_settings=settings)
        plain = {"n": 3, "x": 0.5, "grid": [0, 1], "bad": None, "nest": {"k": [1, 2.5]}, "stages": [{"n": 3}, None], "empty": [], "tag": "{1, 2}", "boxed": 3}
        assert res["fit_settings"] == plain and type(res["fit_settings"]["n"]) is int
        doc = json.loads(out_p.read_text(encoding="utf-8"), parse_constant=lambda tok: pytest.fail(f"non-strict JSON token {tok}"))
        assert doc["fit_settings"] == plain and doc["pit"] == res["pit"] and sorted(pp.name for pp in out_p.parent.iterdir()) == ["sbc.json"]
        link = Path(td) / "link.json"
        link.symlink_to(out_p)
        with pytest.raises(ValueError, match="symlink"):
            _run(n_sims=1, out_path=link)


def test_sbc_is_exported_from_v3_lib() -> None:
    import v3.lib as vlib

    assert vlib.simulation_based_calibration is sbc.simulation_based_calibration
    assert vlib.sbc_uniformity_report is sbc.sbc_uniformity_report
    assert vlib.sbc_evaluate_record is sbc.sbc_evaluate_record
    assert vlib.sbc is sbc and {"sbc", "simulation_based_calibration", "sbc_uniformity_report", "sbc_evaluate_record"} <= set(vlib.__all__)


def run_self_tests() -> None:
    tests = [
        test_sbc_pit_null_is_uniform_for_iid_ties_and_exact_weights,
        test_sbc_importance_weighted_null_and_low_ess_direction,
        test_sbc_passes_exact_posterior_and_names_each_planted_defect,
        test_sbc_library_samplers_pass_and_noise_mismatch_is_caught,
        test_sbc_loglik_rank_survives_sorted_draws_and_tiny_resamples,
        test_sbc_verdict_must_survive_wherever_discarded_replicates_would_have_fallen,
        test_sbc_rejects_ambiguous_names_and_bad_arguments,
        test_sbc_truths_do_not_depend_on_which_diagnostics_run,
        test_sbc_stored_record_reproduces_its_own_verdict,
        test_sbc_ess_is_the_smaller_of_kish_and_sampler_reported,
        test_sbc_ks_rejection_survives_missing_ranks_when_no_completion_can_rescue_it,
        test_sbc_invalid_draw_loglik_is_a_missing_rank_and_stored_ranks_are_validated,
        test_sbc_is_exported_from_v3_lib,
    ]
    for fn in tests:
        fn()
    print(f"test_sbc_calibration: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    run_self_tests()
