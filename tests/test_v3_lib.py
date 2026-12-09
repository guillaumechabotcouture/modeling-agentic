#!/usr/bin/env python3
"""Self-tests for v3/lib/ (calib, cea, acquire, plots) + zero-domain-literal guard.

Run directly with `--self-test` (CI discovery via scripts/self_tests.py) or via pytest.
"""
from __future__ import annotations

import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import integrate

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.lib import acquire, calib, cea, plots


def test_truncated_prior_exact_normalization() -> None:
    """Verify exact inverse-CDF sample() and normalized logpdf() integrate to 1.0000 with zero pileup."""
    rng = np.random.default_rng(123)
    specs = [
        calib.PriorSpec("u", "uniform", 2.0, 5.0),
        calib.PriorSpec("n_trunc", "normal", 0.0, 1.0, lo=-0.5, hi=1.5),
        calib.PriorSpec("ln_trunc", "lognormal", 1.0, 0.8, lo=0.4, hi=2.5),
        calib.PriorSpec("b_trunc", "beta", 2.0, 5.0, lo=0.1, hi=0.6),
        calib.PriorSpec("g_trunc", "gamma", 10.0, 0.5, lo=4.0, hi=16.0),
    ]
    for p in specs:
        lo, hi = p._bounds()
        integral, _ = integrate.quad(lambda z: float(np.exp(p.logpdf(np.array([z]))[0])), lo, hi, limit=100)
        assert abs(integral - 1.0) < 1e-4, f"{p.name} integral={integral}"
        s = p.sample(5000, rng)
        assert np.all((s >= lo) & (s <= hi)), f"{p.name} sample outside bounds"
        # Zero boundary point-mass pileup: no duplicate values pinned at exact lo/hi
        assert float(np.mean(np.isclose(s, lo, atol=1e-12))) < 0.002, f"{p.name} pinned at lo"
        assert float(np.mean(np.isclose(s, hi, atol=1e-12))) < 0.002, f"{p.name} pinned at hi"
        # Out-of-bounds logpdf must be -inf
        assert math.isinf(float(p.logpdf(np.array([lo - 1.0]))[0]))
        assert math.isinf(float(p.logpdf(np.array([hi + 1.0]))[0]))


def test_amis_imis_and_identifiability() -> None:
    """Verify AMIS/IMIS recovers conjugate Normal posterior + identifiability flags prior-dominated params."""
    priors = [
        calib.PriorSpec("theta_informed", "normal", 0.0, 2.0, lo=-5.0, hi=5.0, source="synthetic"),
        calib.PriorSpec("theta_nuisance", "uniform", 0.0, 1.0, source="synthetic"),
    ]
    # Exact conjugate target: data mean=1.8, obs_sd=0.4 -> posterior mean ~1.731, sd ~0.392
    y_obs, s_obs = 1.8, 0.4

    def loglik(d: dict[str, np.ndarray]) -> np.ndarray:
        return -0.5 * ((d["theta_informed"] - y_obs) / s_obs) ** 2

    res = calib.amis_imis(loglik, priors, n_init=4000, n_steps=4, n_batch=1500, n_post=500, ess_target=1000, seed=7)
    assert res["ess"] >= 800, f"Low ESS: {res['ess']}"
    assert res["rhat_max"] < 1.05, f"High R-hat: {res['rhat_max']}"
    post_mean = float(np.mean(res["posterior_draws"]["theta_informed"]))
    post_sd = float(np.std(res["posterior_draws"]["theta_informed"]))
    exact_var = 1.0 / (1.0 / 4.0 + 1.0 / (s_obs ** 2))
    exact_mean = exact_var * (y_obs / (s_obs ** 2))
    assert abs(post_mean - exact_mean) < 0.05, f"mean {post_mean} vs {exact_mean}"
    assert abs(post_sd - math.sqrt(exact_var)) < 0.05, f"sd {post_sd} vs {math.sqrt(exact_var)}"

    # MAP init sanity check
    mp = calib.laplace_map_init(loglik, priors, n_starts=4, maxiter=200, seed=7)
    assert abs(mp["map_params"]["theta_informed"] - exact_mean) < 0.08

    ident = calib.identifiability_report(
        priors, res["prior_draws"], res["all_draws"], res["weights"], n_train_obs=10, n_effective_streams=1
    )
    assert "theta_informed" in ident["data_constrained_params"]
    assert "theta_nuisance" in ident["prior_dominated_params"]
    assert ident["obs_per_param"] == 5.0


def test_score_holdout_and_ratio_persistence() -> None:
    """Verify holdout trend-reversal detection, naive comparison, and ratio persistence baseline."""
    rows = [
        {"period": 2021, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 100, "modeled": 95, "ci_low": 80, "ci_high": 120},
        {"period": 2022, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 150, "modeled": 80, "ci_low": 60, "ci_high": 110},
        {"period": 2023, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 200, "modeled": 65, "ci_low": 50, "ci_high": 90},
    ]
    naive = {(2021, "national", "cases"): 100.0, (2022, "national", "cases"): 100.0, (2023, "national", "cases"): 100.0}
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "cal.csv"
        out = calib.score_holdout(rows, naive_by_key=naive, write_csv_path=csv_p)
        assert csv_p.is_file()
    assert out["streams"]["cases"]["trend_reversed"] is True
    assert out["streams"]["cases"]["beats_naive"] is False
    assert out["ci_coverage"] == "1/3"

    pred = calib.ratio_persistence_baseline(np.array([10.0, 20.0, 30.0]), np.array([5.0, 10.0, 15.0]), np.array([4.0, 8.0]))
    assert np.allclose(pred, np.array([8.0, 16.0]))


def test_cea_frontier_psa_budget_and_prices() -> None:
    """Verify strict + extended dominance, non-negative EVPI, chance-constrained caps, and 1D/2D price surfaces."""
    # Classic extended dominance example:
    # A=(0, 0), B=(100, 1) [strictly dominated by C=(90, 2)], D=(250, 3) [extendedly dominated by A & E], E=(300, 4)
    # Wait: slope A->C = 45, slope C->D = (250-90)/(3-2)=160, slope D->E = (300-250)/(4-3)=50 -> D extendedly dominated!
    rows = cea.efficiency_frontier(
        ["A", "B", "C", "D", "E"],
        [0.0, 100.0, 90.0, 250.0, 300.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
    )
    by_name = {r["strategy"]: r for r in rows}
    assert by_name["A"]["status"] == "frontier"
    assert by_name["B"]["status"] == "strictly_dominated"
    assert by_name["C"]["status"] == "frontier" and abs(by_name["C"]["icer"] - 45.0) < 1e-9
    assert by_name["D"]["status"] == "extendedly_dominated"
    assert by_name["E"]["status"] == "frontier" and by_name["E"]["comparator"] == "C"
    assert abs(by_name["E"]["icer"] - 105.0) < 1e-9

    # Paired PSA: EVPI >= 0, CEAC rows sum to 1, quadrants sum to 1
    rng = np.random.default_rng(99)
    D = 400
    c_ref = np.zeros(D)
    e_ref = np.zeros(D)
    c_mid = rng.normal(1000.0, 150.0, D)
    e_mid = rng.normal(2.0, 0.4, D)
    c_hi = rng.normal(2200.0, 250.0, D)
    e_hi = rng.normal(3.5, 0.8, D)
    psa = cea.paired_psa_summary(
        ["SOC", "Mid", "High"],
        np.column_stack([c_ref, c_mid, c_hi]),
        np.column_stack([e_ref, e_mid, e_hi]),
        wtp_grid=[0.0, 500.0, 1000.0, 2000.0],
        reference_index=0,
    )
    for row in psa["ceac"]:
        assert abs(sum(row["p_optimal"].values()) - 1.0) < 1e-9
    for row in psa["evpi"]:
        assert row["evpi"] >= 0.0
    for nm, rec in psa["increments_vs_ref"].items():
        if nm != "SOC":
            assert abs(sum(rec["quadrants"].values()) - 1.0) < 1e-3

    # Chance-constrained budget caps: strategy High fits median cap ($500) in 50% of draws but fails 95% joint cap
    spend = np.zeros((200, 2, 3))
    spend[:, 0, :] = 200.0  # Low: always <= 500
    spend[:120, 1, :] = 450.0  # High: 60% draws <= 500, 40% exceed 500
    spend[120:, 1, :] = 650.0
    nmb = np.column_stack([np.full(200, 100.0), np.full(200, 500.0)])
    caps = cea.budget_feasible_strategies(["Low", "High"], spend, nmb, [500.0], prob_threshold=0.95)
    assert caps[0]["best_median_feasible"] == "High"
    assert caps[0]["best_chance_constrained"] == "Low"

    # 1D price ceiling & 2D surface
    pt = cea.price_threshold_1d(
        inc_non_product_cost=100.0, inc_effect=10.0, inc_doses=20.0, wtp=50.0,
        peak_non_product_spend=50.0, peak_doses=10.0, annual_budget_cap=200.0,
    )
    assert abs(pt["ce_price_ceiling"] - 20.0) < 1e-9
    assert abs(pt["budget_price_ceiling"] - 15.0) < 1e-9
    assert abs(pt["joint_price_ceiling"] - 15.0) < 1e-9

    # Each draw is bounded by its tightest year, followed by the lower-tail cutoff.
    draws = np.array([[15, 20], [25, 20], [35, 40], [0, 50]], dtype=float)
    units = np.array([[1, 2], [1, 2], [1, 2], [0, 0]], dtype=float)
    chance = cea.annual_budget_price_ceiling(draws, units, 50, probability=0.75)
    assert chance == {"feasible": True, "unbounded": False, "price_ceiling": 15.0}
    assert np.mean(np.all(draws + chance["price_ceiling"] * units <= 50, axis=1)) == 0.75
    assert np.mean(np.all(draws + 15.001 * units <= 50, axis=1)) < 0.75
    assert cea.annual_budget_price_ceiling([[51]], [[0]], 50)["feasible"] is False
    assert cea.annual_budget_price_ceiling([[50]], [[0]], 50)["unbounded"] is True
    assert cea.annual_budget_price_ceiling([[50]], [[1]], 50)["price_ceiling"] == 0

    grid = cea.optimal_strategy_grid_2d(
        ["SOC", "ProdA", "ProdB"],
        base_non_product_cost=[0.0, 0.0, 0.0],
        effect=[0.0, 1.0, 1.0],
        doses_product_a=[0.0, 1.0, 0.0],
        doses_product_b=[0.0, 0.0, 1.0],
        price_a_grid=[10.0, 100.0],
        price_b_grid=[10.0, 100.0],
        wtp=50.0,
    )
    assert grid["winner_index"][0, 1] == 1  # ProdA cheap, ProdB expensive
    assert grid["winner_index"][1, 0] == 2  # ProdB cheap, ProdA expensive
    assert grid["winner_index"][1, 1] == 0  # Both above WTP -> SOC


def test_acquire_jats_blinding_manifest_and_bib() -> None:
    """Verify JATS table colspan/rowspan parsing, blinding filter, SHA-256 manifest, and bibliography."""
    xml = """<article><front><article-meta><abstract><p>Rate &lt; 0.05 in group A.</p></abstract></article-meta></front>
    <body><sec sec-type="results"><title>Results</title><p>Primary endpoint met.</p>
    <table-wrap id="t1"><label>Table 1</label><caption><p>Outcomes</p></caption>
    <table><thead><tr><th rowspan="2">Arm</th><th colspan="2">Events</th></tr><tr><th>N</th><th>Pct</th></tr></thead>
    <tbody><tr><td>A</td><td>10</td><td>5.0</td></tr></tbody></table></table-wrap></sec></body></article>"""
    tbls = acquire.parse_jats_tables(xml)
    assert len(tbls) == 1 and tbls[0]["n_cols"] == 3 and tbls[0]["rows"][0] == ["A", "10", "5.0"]
    secs = acquire.parse_jats_sections(xml)
    assert "< 0.05" in secs["abstract"] and "Primary endpoint met." in secs["Results"]

    with tempfile.TemporaryDirectory() as td:
        store = acquire.EvidenceStore(td, exclude_title_regex=r"secret_excluded_study")
        assert store._is_blocked("A SECRET_EXCLUDED_STUDY paper") is True
        assert store._is_blocked("Primary surveillance report") is False
        fp = store.save_bytes("data.csv", b"a,b\n1,2\n", source="Test", url="https://example.org/data.csv", description="x")
        assert fp.is_file()
        man = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
        assert man["n_files"] == 1 and man["files"][0]["source_url"] == "https://example.org/data.csv"

        bib_p = acquire.write_bibliography(
            Path(td) / "bibliography.json",
            papers=[{"id": "p1", "title": "Trial"}],
            parameters=[{"name": "eff", "median": 0.75}],
        )
        bib = json.loads(bib_p.read_text(encoding="utf-8"))
        assert bib["parameters"][0]["value"] == 0.75


def test_plots_renders_clean_png() -> None:
    """Verify plotting helpers (CE plane/CEAC, benchmark forest, contraction bars, humanize_label) render cleanly."""
    assert plots.humanize_label("vaccine_efficacy_pct") == "Vaccine efficacy (%)"
    assert plots.humanize_label("incremental_cost_usd") == "Incremental cost (US$)"
    assert plots.humanize_label("rct_daly_rate") == "RCT DALY rate"

    rng = np.random.default_rng(1)
    psa = cea.paired_psa_summary(
        ["SOC", "IntA"],
        np.column_stack([np.zeros(50), rng.normal(500, 50, 50)]),
        np.column_stack([np.zeros(50), rng.normal(2.0, 0.3, 50)]),
        wtp_grid=[0.0, 250.0, 500.0],
    )
    benchmarks = [
        {"name": "seroconversion_rate_pct", "engine": 0.48, "target": 0.50, "ci": [0.42, 0.58], "passed": True, "role": "anchored"},
        {"name": "duration_shedding_days", "engine": 21.0, "target": 19.5, "ci": [15.0, 24.0], "passed": True, "role": "independent"},
        {"name": "household_attack_ratio", "engine": 0.80, "target": 0.45, "ci": [0.35, 0.55], "passed": False, "role": "independent"},
    ]
    ident_params = {
        "transmission_rate": {"contraction_pct": 82.0, "classification": "data_constrained"},
        "reporting_fraction": {"contraction_pct": 44.0, "classification": "weakly_identified"},
        "waning_rate": {"contraction_pct": 8.0, "classification": "prior_dominated"},
    }
    with tempfile.TemporaryDirectory() as td:
        out = plots.plot_ce_plane_and_ceac(psa, out_path=Path(td) / "ce.png")
        assert out.is_file() and out.stat().st_size > 5000
        out_b = plots.plot_benchmark_forest(benchmarks, out_path=Path(td) / "bench.png")
        assert out_b.is_file() and out_b.stat().st_size > 5000
        out_c = plots.plot_prior_posterior_contraction(ident_params, out_path=Path(td) / "contraction.png")
        assert out_c.is_file() and out_c.stat().st_size > 5000


def test_amis_imis_max_wall_s_and_html_table_extractor() -> None:
    """v3.2 regression: amis_imis honors max_wall_s cleanly & parse_html_tables extracts colspan grids."""
    priors = [calib.PriorSpec("mu", "uniform", -5.0, 5.0)]

    def ll(th: dict[str, np.ndarray]) -> np.ndarray:
        return -0.5 * ((th["mu"] - 1.5) / 0.4) ** 2

    res = calib.amis_imis(ll, priors, n_init=800, n_steps=50, n_batch=200, ess_target=999999.0, max_wall_s=0.0, seed=7)
    assert res["stopped_reason"] == "max_wall_s", res["stopped_reason"]
    assert res["n_total_evals"] == 800 and res["ess"] > 20.0 and len(res["posterior_draws"]["mu"]) == 500

    sample_html = """<!doctype html><html><head><title>Annual Surveillance Bulletin 2025</title>
    <style>body{color:#000}</style><script>var x=1;</script></head><body>
    <h1>Summary</h1><p>Key surveillance counts updated.</p>
    <table><caption>Table 1. Regional counts by period</caption>
    <thead><tr><th>Region</th><th colspan="2">2024–2025</th></tr>
    <tr><th>Region</th><th>2024</th><th>2025</th></tr></thead>
    <tbody><tr><td>North</td><td>18</td><td>9</td></tr><tr><td>South</td><td>44</td><td>21</td></tr></tbody>
    </table></body></html>"""
    title, tables, body = acquire.parse_html_tables(sample_html)
    assert title == "Annual Surveillance Bulletin 2025"
    assert "var x=1" not in body and "Key surveillance counts" in body
    assert len(tables) == 1
    assert tables[0]["caption"] == "Table 1. Regional counts by period"
    assert tables[0]["headers"] == ["Region", "2024–2025 / 2024", "2024–2025 / 2025"]
    assert tables[0]["rows"] == [["North", "18", "9"], ["South", "44", "21"]]


def test_wis_decomposition_and_residual_autocorr() -> None:
    """v3.2.2: exact WIS decomposition, noise-sponge penalty, log-scale WIS, and lag-1 residual autocorrelation."""
    obs = np.array([100.0, 120.0, 80.0, 150.0, 90.0])
    med = np.array([102.0, 115.0, 85.0, 140.0, 95.0])
    w_sharp = calib.weighted_interval_score(obs, med, med - 15.0, med + 15.0, ci50_low=med - 6.0, ci50_high=med + 6.0)
    w_sponge = calib.weighted_interval_score(obs, med, med - 300.0, med + 300.0, ci50_low=med - 120.0, ci50_high=med + 120.0)
    assert abs(w_sharp["wis"] - (w_sharp["dispersion"] + w_sharp["underprediction"] + w_sharp["overprediction"])) < 1e-5
    assert w_sponge["wis"] > w_sharp["wis"] * 2.5, (w_sharp, w_sponge)
    assert w_sponge["dispersion"] > w_sharp["dispersion"] * 10.0

    # Underprediction vs overprediction decomposition
    w_low = calib.weighted_interval_score([200.0], [100.0], [90.0], [110.0])
    assert w_low["underprediction"] > 0.0 and w_low["overprediction"] == 0.0
    w_hi = calib.weighted_interval_score([50.0], [100.0], [90.0], [110.0])
    assert w_hi["overprediction"] > 0.0 and w_hi["underprediction"] == 0.0

    # Log-scale WIS handles multi-order-of-magnitude counts cleanly
    w_log = calib.weighted_interval_score([0.0, 10.0, 10000.0], [1.0, 12.0, 9500.0], [0.0, 6.0, 7000.0], [4.0, 20.0, 12000.0], log_scale=True)
    assert 0.0 < w_log["wis"] < 1.0, w_log

    # Lag-1 autocorrelation: monotonic systematic drift (>0.8) vs alternating residuals (<0)
    ac_drift = calib.residual_autocorr_lag1([10, 20, 30, 40, 50, 60], [10, 15, 20, 25, 30, 35])
    ac_alt = calib.residual_autocorr_lag1([10, 10, 10, 10, 10, 10], [12, 8, 12, 8, 12, 8])
    assert ac_drift is not None and ac_drift > 0.80, ac_drift
    assert ac_alt is not None and ac_alt < -0.80, ac_alt

    # score_holdout integrates WIS, log_wis, relative_wis_vs_naive, and lag1_resid_autocorr
    rows = [
        {"period": 2020, "stratum": "ALL", "metric": "cases", "split": "holdout", "observed": 100, "modeled": 96, "ci_low": 80, "ci_high": 115},
        {"period": 2021, "stratum": "ALL", "metric": "cases", "split": "holdout", "observed": 120, "modeled": 118, "ci_low": 98, "ci_high": 138},
        {"period": 2022, "stratum": "ALL", "metric": "cases", "split": "holdout", "observed": 140, "modeled": 135, "ci_low": 115, "ci_high": 158},
        {"period": 2023, "stratum": "ALL", "metric": "cases", "split": "holdout", "observed": 160, "modeled": 154, "ci_low": 130, "ci_high": 180},
    ]
    naive = {(2020, "ALL", "cases"): 100.0, (2021, "ALL", "cases"): 100.0, (2022, "ALL", "cases"): 100.0, (2023, "ALL", "cases"): 100.0}
    sc = calib.score_holdout(rows, naive_by_key=naive)["streams"]["cases"]
    assert sc["wis"] > 0 and sc["log_wis"] > 0 and sc["relative_wis_vs_naive"] < 0.5
    assert "lag1_resid_autocorr" in sc


def test_prior_predictive_and_synthetic_recovery_gates() -> None:
    """v3.2.2: PRE-CISE prior predictive coverage check + Grinsztajn/Betancourt synthetic parameter recovery."""
    priors_good = [
        calib.PriorSpec("alpha", "normal", 2.0, 0.8, lo=0.2, hi=5.0),
        calib.PriorSpec("beta", "uniform", 0.5, 2.5),
    ]
    t_grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    obs_y = 2.2 + 1.4 * t_grid

    def sim_batch(d: dict[str, np.ndarray]) -> np.ndarray:
        return d["alpha"][:, None] + d["beta"][:, None] * t_grid[None, :]

    ppc_ok = calib.prior_predictive_check(sim_batch, priors_good, obs_y, n_draws=300, seed=11)
    assert ppc_ok["status"] == "ok" and ppc_ok["coverage_frac"] == 1.0, ppc_ok

    priors_bad = [
        calib.PriorSpec("alpha", "uniform", 50.0, 60.0),
        calib.PriorSpec("beta", "uniform", 10.0, 12.0),
    ]
    ppc_bad = calib.prior_predictive_check(sim_batch, priors_bad, obs_y, n_draws=200, seed=11)
    assert ppc_bad["status"] == "prior_mismatch" and ppc_bad["coverage_frac"] == 0.0, ppc_bad

    # Clean synthetic recovery passes with strong shrinkage
    def sim_single(th: dict[str, float], rng: np.random.Generator) -> np.ndarray:
        return th["alpha"] + th["beta"] * t_grid + rng.normal(0.0, 0.25, size=t_grid.size)

    def make_ll_clean(y_syn: np.ndarray):
        def _ll(d: dict[str, np.ndarray]) -> np.ndarray:
            pred = d["alpha"][:, None] + d["beta"][:, None] * t_grid[None, :]
            return -0.5 * np.sum(((pred - y_syn[None, :]) / 0.25) ** 2, axis=1)
        return _ll

    rec_ok = calib.synthetic_recovery_check(sim_single, make_ll_clean, priors_good, n_reps=2, n_init=1200, n_steps=2, n_batch=400, seed=21)
    assert rec_ok["recovery_ok"] is True, rec_ok
    assert rec_ok["parameters"]["beta"]["mean_shrinkage"] > 0.70, rec_ok

    # Planted unit/scale bug (likelihood uses 2.5*beta instead of beta) MUST be caught by synthetic_recovery_check!
    def make_ll_buggy(y_syn: np.ndarray):
        def _ll(d: dict[str, np.ndarray]) -> np.ndarray:
            pred = d["alpha"][:, None] + (2.5 * d["beta"])[:, None] * t_grid[None, :]
            return -0.5 * np.sum(((pred - y_syn[None, :]) / 0.25) ** 2, axis=1)
        return _ll

    rec_bad = calib.synthetic_recovery_check(sim_single, make_ll_buggy, priors_good, n_reps=2, n_init=1200, n_steps=2, n_batch=400, seed=21)
    assert rec_bad["recovery_ok"] is False and "beta" in rec_bad["flagged_biased_params"], rec_bad


def test_acquire_exclude_ids_and_epmc_abstract_filtering() -> None:
    """v3.2.2: EvidenceStore exclude_ids + journal/abstract screening strips blocked hits BEFORE touching disk."""
    with tempfile.TemporaryDirectory() as td:
        store = acquire.EvidenceStore(
            td,
            exclude_title_regex=r"blocked_model_journal",
            exclude_ids=["32762991", "10.1016/j.blocked.2020"],
        )
        assert store._is_blocked("Neutral title", "PMID 32762991") is True
        assert store._is_blocked("Neutral title", "https://doi.org/10.1016/j.blocked.2020") is True
        assert store._is_blocked("Neutral title", "Published in Blocked_Model_Journal") is True
        assert store._is_blocked("Primary surveillance data", "PMID 99999999") is False

        # Mock EPMC response with 2 blocked studies (one by PMID only, one by abstract/journal only) + 1 clean study
        fake_payload = {
            "resultList": {
                "result": [
                    {"pmid": "32762991", "pmcid": "PMC111", "title": "Clean looking title", "authorString": "Smith J", "journalTitle": "Lancet", "pubYear": "2020", "doi": "10.1/a", "abstractText": "Normal abstract."},
                    {"pmid": "44444444", "pmcid": "PMC222", "title": "Another title", "authorString": "Lee K", "journalTitle": "Blocked_Model_Journal", "pubYear": "2021", "doi": "10.1/b", "abstractText": "Model analysis."},
                    {"pmid": "55555555", "pmcid": "PMC333", "title": "Primary clinical trial", "authorString": "Patel R", "journalTitle": "NEJM", "pubYear": "2023", "doi": "10.1/c", "abstractText": "Randomized trial."},
                ]
            }
        }

        class _FakeResp:
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=test"
            def json(self):
                return fake_payload

        orig_get = acquire._http_get
        acquire._http_get = lambda url, params=None, **kw: _FakeResp()
        try:
            hits = store.epmc_search("test", save_filename="epmc_hits.json")
            # v3.5.1: default save_filename writes outside data_dir into search_cache_dir
            assert not (Path(td) / "epmc_hits.json").exists(), "raw search dump must not land in data_dir by default"
            cache_disk = (store.search_cache_dir / "epmc_hits.json").read_text(encoding="utf-8")
            assert "32762991" not in cache_disk and "Blocked_Model_Journal" not in cache_disk
            hits_explicit = store.epmc_search("test", save_filename="epmc_hits_explicit.json", allow_data_dir_save=True)
        finally:
            acquire._http_get = orig_get

        assert len(hits) == 1 and hits[0]["pmid"] == "55555555", hits
        assert len(hits_explicit) == 1 and hits_explicit[0]["pmid"] == "55555555", hits_explicit
        raw_disk = (Path(td) / "epmc_hits_explicit.json").read_text(encoding="utf-8")
        assert "32762991" not in raw_disk and "Blocked_Model_Journal" not in raw_disk


def test_controlled_synthetic_granularity_ground_truth_ab() -> None:
    """Empirical A/B proof: fitting fine (patch x half-year) incidence strictly beats coarse (national annual) aggregation."""
    # Ground-truth 2-patch x 2-season (half-year) synthetic epidemic:
    # Patch A (hotspot): high baseline rate beta_A=120, strong seasonality alpha=0.55
    # Patch B (sink):    low baseline rate  beta_B=25,  strong seasonality alpha=0.55
    # Exogenous trend g(t) = exp(0.08 * year_idx) across 6 train years + 2 holdout years
    rng = np.random.default_rng(2026)
    true_bA, true_bB, true_alpha = 120.0, 25.0, 0.55
    years_all = np.arange(8)  # 0..5 train (6 yrs = 24 fine obs), 6..7 holdout (2 yrs = 8 fine obs)
    seasons = np.array([+1.0, -1.0])  # H1 peak, H2 trough

    def forward_fine(bA: np.ndarray, bB: np.ndarray, alpha: np.ndarray, yrs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Returns (N_draws, len(yrs), 2_seasons) for Patch A and Patch B
        trend = np.exp(0.08 * yrs)[None, :, None]
        seas = (1.0 + alpha[:, None, None] * seasons[None, None, :])
        muA = bA[:, None, None] * trend * seas
        muB = bB[:, None, None] * trend * seas
        return muA, muB

    tA, tB = forward_fine(np.array([true_bA]), np.array([true_bB]), np.array([true_alpha]), years_all)
    # Generate noisy observed counts (CV ~ 8%)
    obsA = np.maximum(1.0, rng.normal(tA[0], 0.08 * tA[0]))
    obsB = np.maximum(1.0, rng.normal(tB[0], 0.08 * tB[0]))
    trA, trB = obsA[:6], obsB[:6]  # (6, 2)
    hoA, hoB = obsA[6:], obsB[6:]  # (2, 2)
    # Coarse national annual totals (summing both patches and both half-years -> 6 annual obs)
    tr_nat_ann = np.sum(trA + trB, axis=1)

    priors = [
        calib.PriorSpec("bA", "uniform", 10.0, 220.0),
        calib.PriorSpec("bB", "uniform", 10.0, 220.0),
        calib.PriorSpec("alpha", "uniform", 0.0, 0.9),
    ]

    def ll_fine(d: dict[str, np.ndarray]) -> np.ndarray:
        mA, mB = forward_fine(d["bA"], d["bB"], d["alpha"], years_all[:6])
        sdA = np.maximum(0.08 * mA, 1.0)
        sdB = np.maximum(0.08 * mB, 1.0)
        return -0.5 * np.sum(((mA - trA[None, :, :]) / sdA) ** 2 + ((mB - trB[None, :, :]) / sdB) ** 2, axis=(1, 2))

    def ll_coarse(d: dict[str, np.ndarray]) -> np.ndarray:
        mA, mB = forward_fine(d["bA"], d["bB"], d["alpha"], years_all[:6])
        m_nat = np.sum(mA + mB, axis=2)  # (N, 6)
        sd_nat = np.maximum(0.08 * m_nat, 2.0)
        return -0.5 * np.sum(((m_nat - tr_nat_ann[None, :]) / sd_nat) ** 2, axis=1)

    res_fine = calib.amis_imis(ll_fine, priors, n_init=2500, n_steps=3, n_batch=800, n_post=400, ess_target=500, seed=31)
    res_coarse = calib.amis_imis(ll_coarse, priors, n_init=2500, n_steps=3, n_batch=800, n_post=400, ess_target=500, seed=31)

    # 1. True parameter recovery & variance contraction
    id_fine = calib.identifiability_report(priors, res_fine["prior_draws"], res_fine["all_draws"], res_fine["weights"], n_train_obs=24)
    id_coarse = calib.identifiability_report(priors, res_coarse["prior_draws"], res_coarse["all_draws"], res_coarse["weights"], n_train_obs=6)
    assert id_fine["n_data_constrained"] == 3, id_fine
    assert "alpha" in id_coarse["prior_dominated_params"], id_coarse
    assert id_fine["parameters"]["bA"]["post_sd"] < id_coarse["parameters"]["bA"]["post_sd"] * 0.25, (id_fine, id_coarse)
    err_bA_fine = abs(id_fine["parameters"]["bA"]["post_median"] - true_bA)
    err_bA_coarse = abs(id_coarse["parameters"]["bA"]["post_median"] - true_bA)
    assert err_bA_fine < 12.0 and err_bA_fine < err_bA_coarse * 0.4, (err_bA_fine, err_bA_coarse)

    # 2. Out-of-sample fine holdout WIS strictly better for fine calibration
    ho_true_vec = np.concatenate([hoA.ravel(), hoB.ravel()])
    def _eval_ho_wis(res: dict) -> float:
        pd = res["posterior_draws"]
        pA, pB = forward_fine(pd["bA"], pd["bB"], pd["alpha"], years_all[6:])
        comb = np.concatenate([pA.reshape(pA.shape[0], -1), pB.reshape(pB.shape[0], -1)], axis=1)
        med = np.median(comb, axis=0)
        lo = np.quantile(comb, 0.025, axis=0)
        hi = np.quantile(comb, 0.975, axis=0)
        return calib.weighted_interval_score(ho_true_vec, med, lo, hi)["wis"]

    wis_fine = _eval_ho_wis(res_fine)
    wis_coarse = _eval_ho_wis(res_coarse)
    assert wis_fine < wis_coarse * 0.35, (wis_fine, wis_coarse)

    # 3. Counterfactual Policy Accuracy: Targeted Patch-A intervention (-40% beta_A over 5 future years)
    fut_yrs = np.arange(8, 13)
    true_averted = float(np.sum(0.40 * forward_fine(np.array([true_bA]), np.array([true_bB]), np.array([true_alpha]), fut_yrs)[0]))
    fine_averted = float(np.median(np.sum(0.40 * forward_fine(res_fine["posterior_draws"]["bA"], res_fine["posterior_draws"]["bB"], res_fine["posterior_draws"]["alpha"], fut_yrs)[0], axis=(1, 2))))
    coarse_averted = float(np.median(np.sum(0.40 * forward_fine(res_coarse["posterior_draws"]["bA"], res_coarse["posterior_draws"]["bB"], res_coarse["posterior_draws"]["alpha"], fut_yrs)[0], axis=(1, 2))))
    rel_err_fine = abs(fine_averted - true_averted) / true_averted
    rel_err_coarse = abs(coarse_averted - true_averted) / true_averted
    assert rel_err_fine < 0.12 and rel_err_coarse > 0.25, (rel_err_fine, rel_err_coarse)


def test_zero_domain_literals_in_v3_lib() -> None:
    """Guardrail: v3/lib/ must contain zero disease, pathogen, country, or product literals."""
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    lib_dir = REPO_ROOT / "v3" / "lib"
    for py in sorted(lib_dir.glob("*.py")):
        txt = py.read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {py.name}"


def test_free_run_vs_filtered_audit() -> None:
    """v3.3.0 Lesson 1: Free-run audit flags masked damping when one-step filtering inflates R^2."""
    t = np.arange(36, dtype=float)
    obs = 100.0 + 70.0 * np.sin(2.0 * np.pi * t / 12.0)
    rng = np.random.default_rng(7)
    # True cyclical free-run draws track waves closely
    fr_good = obs[None, :] + rng.normal(0.0, 8.0, size=(40, obs.size))
    res_good = calib.free_run_vs_filtered_audit(obs, fr_good)
    assert res_good["free_run"]["r2"] > 0.90 and res_good["damping_masked"] is False

    # Over-damped free-run (flat near mean) masked by one-step-ahead filtering
    fr_damped = np.full((40, obs.size), 100.0) + rng.normal(0.0, 12.0, size=(40, obs.size))
    fl_masked = (0.85 * obs + 0.15 * 100.0)[None, :] + rng.normal(0.0, 8.0, size=(40, obs.size))
    res_bad = calib.free_run_vs_filtered_audit(obs, fr_damped, filtered_draws=fl_masked)
    assert res_bad["filtered"]["r2"] > 0.80
    assert res_bad["free_run"]["r2"] < 0.10
    assert res_bad["filtering_r2_inflation"] > 0.70
    assert res_bad["damping_masked"] is True


def test_hdx_and_zenodo_search_blinding_and_cache_isolation() -> None:
    """Verify hdx_search and zenodo_search filter blocked hits and write search caches outside data_collected/."""
    from unittest import mock

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir = root / "data_collected"
        cache_dir = root / "search_cache"
        store = acquire.EvidenceStore(
            data_dir,
            exclude_title_regex=r"blocked\s+modeling\s+study",
            exclude_ids=["10.1234/blocked-doi"],
            search_cache_dir=cache_dir,
        )

        hdx_payload = {
            "result": {
                "results": [
                    {
                        "id": "pkg-good",
                        "name": "subnational-weekly-counts",
                        "title": "Subnational Weekly Surveillance Counts 2015-2023",
                        "organization": {"title": "Regional Health Office"},
                        "dataset_date": "2015-01-01/2023-12-31",
                        "notes": "Weekly admin-1 incidence counts.",
                        "resources": [
                            {"name": "weekly.csv", "format": "csv", "url": "https://data.humdata.org/dataset/x/weekly.csv"},
                            {"name": "blocked modeling study appendix", "format": "pdf", "url": "https://example.org/b.pdf"},
                        ],
                    },
                    {
                        "id": "pkg-bad",
                        "name": "blocked-study-mirror",
                        "title": "Blocked Modeling Study Replication Dataset",
                        "organization": {"title": "External"},
                        "resources": [{"name": "out.csv", "format": "CSV", "url": "https://example.org/out.csv"}],
                    },
                ]
            }
        }
        zenodo_payload = {
            "hits": {
                "hits": [
                    {
                        "id": 999001,
                        "doi": "10.5281/zenodo.999001",
                        "metadata": {
                            "title": "Open Subnational Surveillance Archive v1",
                            "description": "Public CSV archive of monthly notifications.",
                            "publication_date": "2024-05-01",
                            "creators": [{"name": "Open Surveillance Team"}],
                            "license": {"id": "cc-by-4.0"},
                        },
                        "links": {"self_html": "https://zenodo.org/records/999001"},
                        "files": [
                            {"key": "monthly_counts.csv", "size": 12345, "checksum": "md5:abc", "links": {"self": "https://zenodo.org/api/records/999001/files/monthly_counts.csv/content"}},
                        ],
                    },
                    {
                        "id": 999002,
                        "doi": "10.1234/blocked-doi",
                        "metadata": {"title": "Excluded Paper Archive", "creators": []},
                        "files": [],
                    },
                ]
            }
        }

        with mock.patch.object(acquire, "_http_get", return_value=_FakeResp(hdx_payload)):
            hdx_res = store.hdx_search("weekly surveillance", save_filename="hdx_hits.json")
        assert len(hdx_res) == 1 and hdx_res[0]["id"] == "pkg-good"
        assert len(hdx_res[0]["resources"]) == 1 and hdx_res[0]["resources"][0]["format"] == "CSV"
        assert (cache_dir / "hdx_hits.json").is_file()
        assert not (data_dir / "hdx_hits.json").exists()

        with mock.patch.object(acquire, "_http_get", return_value=_FakeResp(zenodo_payload)):
            zen_res = store.zenodo_search("surveillance archive", save_filename="zenodo_hits.json")
        assert len(zen_res) == 1 and zen_res[0]["doi"] == "10.5281/zenodo.999001"
        assert len(zen_res[0]["files"]) == 1 and zen_res[0]["files"][0]["filename"] == "monthly_counts.csv"
        assert (cache_dir / "zenodo_hits.json").is_file()
        assert not (data_dir / "zenodo_hits.json").exists()


def run_self_tests() -> None:
    tests = [
        test_truncated_prior_exact_normalization,
        test_amis_imis_and_identifiability,
        test_score_holdout_and_ratio_persistence,
        test_cea_frontier_psa_budget_and_prices,
        test_acquire_jats_blinding_manifest_and_bib,
        test_amis_imis_max_wall_s_and_html_table_extractor,
        test_wis_decomposition_and_residual_autocorr,
        test_prior_predictive_and_synthetic_recovery_gates,
        test_acquire_exclude_ids_and_epmc_abstract_filtering,
        test_controlled_synthetic_granularity_ground_truth_ab,
        test_free_run_vs_filtered_audit,
        test_hdx_and_zenodo_search_blinding_and_cache_isolation,
        test_plots_renders_clean_png,
        test_zero_domain_literals_in_v3_lib,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_lib: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
