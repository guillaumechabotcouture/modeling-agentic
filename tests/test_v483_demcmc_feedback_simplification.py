"""Regression suite for PR 2 (v4.8.3): de_mcmc_ensemble (#573), A4 batching/prioritization (#574),
G1 default retirement, extreme-crash persistence-relative FIT_ROLLING_WAPE, dt_fit==dt_prod parity,
and domain-general endogenous feedback / 2-phase pre-flight prompts.
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from v3 import claim_review, verifier
from v3._verifier import calibration as cal_v
from v3.lib import calib
from v3.orchestrator import V3Config, V3Orchestrator
from v3.prompts import templates


def test_v483_de_mcmc_ensemble_high_d_accuracy_sidecar_and_frozen_rhat() -> None:
    d = 18
    priors = [calib.PriorSpec(f"p{j:02d}", "normal", 0.0, 1.0) for j in range(d)]
    rng = np.random.default_rng(7)
    mu_lik = rng.uniform(-0.6, 0.6, size=d)
    sig_lik = np.full(d, 0.22)
    cov_lik = np.diag(sig_lik ** 2)
    for k in range(0, d - 1, 2):
        cov_lik[k, k + 1] = cov_lik[k + 1, k] = 0.70 * sig_lik[k] * sig_lik[k + 1]
    prec_lik = np.linalg.inv(cov_lik)
    cov_post = np.linalg.inv(np.eye(d) + prec_lik)
    mu_post = cov_post @ (prec_lik @ mu_lik)
    sd_post = np.sqrt(np.diag(cov_post))

    def loglik(th: dict[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([th[f"p{j:02d}"] for j in range(d)])
        diff = X - mu_lik[None, :]
        return -0.5 * np.einsum("ni,ij,nj->n", diff, prec_lik, diff)

    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        out = app / "output"
        out.mkdir(parents=True)
        diag_p = out / "posterior_diagnostics.json"
        res = calib.de_mcmc_ensemble(
            loglik, priors, n_replicates=2, n_chains_per_rep=16, n_steps=3600,
            burnin_frac=0.30, n_post=600, seed=42,
            diagnostics_out_path=diag_p, diagnostics_label="H1",
        )
        assert res["sampler"] == "de_mcmc_ensemble"
        assert res["rhat_method"] == "independent_replicates"
        assert res["degenerate"] is False
        assert res["mcmc_telemetry"]["walker_split_rhat_max"] <= 1.05, res["mcmc_telemetry"]
        assert res["rhat_max"] <= 1.15, res["rhat_max"]
        assert res["rhat_max"] >= res["mcmc_telemetry"]["replicate_split_rhat_max"] - 1e-4
        assert res["ess"] >= 200.0, res["ess"]
        assert res["replicate_counts"] == {"0": 300, "1": 300}
        assert diag_p.is_file()

        est_mu = np.array([float(np.mean(res["posterior_draws"][f"p{j:02d}"])) for j in range(d)])
        est_sd = np.array([float(np.std(res["posterior_draws"][f"p{j:02d}"])) for j in range(d)])
        assert float(np.max(np.abs(est_mu - mu_post) / sd_post)) < 0.25
        assert float(np.max(np.abs(est_sd - sd_post) / sd_post)) < 0.20

        # Verify frozen .npz split-R-hat audit passes cleanly against real verifier
        (out / "calibration_fit.csv").write_text(
            "split,metric,stratum,period,observed,modeled,ci_low,ci_high\n"
            "train,cases,all,2018,100,101,90,110\n"
            "train,cases,all,2019,110,109,98,120\n"
            "rolling_origin,cases,all,2020,120,118,105,130\n",
            encoding="utf-8",
        )
        np.savez(
            out / "posterior_draws_H1.npz",
            chain_id=res["posterior_chain_ids"],
            replicate_id=res["posterior_replicate_ids"],
            **res["posterior_draws"],
        )
        (out / "calibration.json").write_text(json.dumps({
            "ensemble_weights": {"H1": 1.0},
            "convergence": {"full_train": {"H1": {"rhat_max": res["rhat_max"], "ess": res["ess"], "rhat_method": res["rhat_method"]}}},
            "identifiability": {"parameters": {"p00": {"variance_contraction": 0.90}}},
            "stage2a_status": {"ready_for_policy_runs": True},
        }), encoding="utf-8")
        hard, warn, metrics = [], [], {}
        verifier.check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
        assert not hard, (hard, warn, metrics)
        assert metrics["frozen_draws_split_rhat_max"] <= 1.08, metrics


def test_v483_de_mcmc_trapped_mode_rhat_edge_cases_and_synthetic_recovery() -> None:
    d = 16
    priors = [calib.PriorSpec(f"x{j:02d}", "normal", 0.0, 1.0) for j in range(d)]

    # 1. Trapped opposite modes MUST produce R-hat >> 1.5 (never fake 1.004!)
    m1 = np.zeros(d); m1[0] = -3.5
    m2 = np.zeros(d); m2[0] = +3.5
    inv_v = 1.0 / (0.12 ** 2)

    def ll_far(th: dict[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([th[f"x{j:02d}"] for j in range(d)])
        lp1 = -0.5 * inv_v * np.sum((X - m1[None, :]) ** 2, axis=1)
        lp2 = -0.5 * inv_v * np.sum((X - m2[None, :]) ** 2, axis=1)
        return np.logaddexp(lp1, lp2)

    res_trap = calib.de_mcmc_ensemble(
        ll_far, priors, n_replicates=2, n_chains_per_rep=8, n_steps=80, burnin_frac=0.4,
        n_post=200, init_centers=np.vstack([m1, m2]), init_scale=0.05,
        mode_jump_prob=0.0, snooker_prob=0.0, seed=19,
    )
    assert res_trap["rhat_max"] > 1.5, res_trap["rhat_max"]

    # 2. All -inf likelihood returns degenerate=True gracefully without crashing
    res_deg = calib.de_mcmc_ensemble(
        lambda th: np.full(len(th["x00"]), -np.inf),
        priors[:4], n_replicates=2, n_chains_per_rep=6, n_steps=20, init_pilot_draws=16, seed=3,
    )
    assert res_deg["degenerate"] is True and res_deg["stopped_reason"] == "zero_mass"

    # 3. Single replicate uses rhat_method="split_chains" and dict init_centers cleanly
    res_1r = calib.de_mcmc_ensemble(
        lambda th: -0.5 * (th["x00"] ** 2 + th["x01"] ** 2) / 0.16,
        priors[:2], n_replicates=1, n_chains_per_rep=8, n_steps=120, burnin_frac=0.4,
        init_centers={"x00": 0.0, "x01": 0.0}, n_post=100, seed=5,
    )
    assert res_1r["rhat_method"] == "split_chains" and not res_1r["degenerate"]

    # 4. 16D synthetic_recovery_check auto-dispatches to de_mcmc_ensemble (#573)
    def sim_fn(theta: dict[str, float], rng: np.random.Generator) -> np.ndarray:
        return np.array([theta[f"x{j:02d}"] + rng.normal(0.0, 0.25) for j in range(d)])

    def make_ll(y_obs: np.ndarray):
        def _ll(th: dict[str, np.ndarray]) -> np.ndarray:
            X = np.column_stack([th[f"x{j:02d}"] for j in range(d)])
            return -0.5 * np.sum(((X - y_obs[None, :]) / 0.25) ** 2, axis=1)
        return _ll

    rec = calib.synthetic_recovery_check(sim_fn, make_ll, priors, n_reps=1, de_steps=2400, seed=77)
    assert rec["sampler_used"] == "de_mcmc_ensemble"
    assert rec["min_rep_ess"] >= 80.0, rec["min_rep_ess"]
    assert rec["max_rep_rhat"] is not None and rec["max_rep_rhat"] <= 1.20, rec
    assert rec["recovery_ok"] is True, rec


def test_v483_extreme_crash_rolling_wape_and_dt_fit_prod_parity() -> None:
    # 1. Extreme small-denominator crash: train=200 -> rolling drops to 10 (persistence WAPE=19.0!).
    #    Model predicts 25 with calibrated [5, 50] intervals -> WAPE=1.50 (92% better than persistence, beats WIS, 100% cov!)
    tr_rows = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": str(y), "observed": "200", "modeled": "200", "ci_low": "170", "ci_high": "230"}
        for y in (2016, 2017, 2018, 2019, 2020)
    ]
    ro_skilled = [
        {"split": "rolling_fold1", "metric": "cases", "stratum": "all", "period": str(y), "observed": "10", "modeled": "25", "ci_low": "5", "ci_high": "50"}
        for y in (2021, 2022, 2023, 2024)
    ]
    hard_s, warn_s, met_s = [], [], {}
    cal_v._audit_rolling_origin(ro_skilled, 1.50, hard_s, warn_s, met_s, tr_primary=tr_rows)
    assert not hard_s, (hard_s, warn_s)
    assert met_s.get("rolling_origin_extreme_crash_skilled") is True
    assert any("regime-crash caveat" in w for w in warn_s), warn_s

    # 2. Polio-style blowout (predicts 500 vs obs 10 -> WAPE=49.0, loses to persistence 19.0!) MUST hard-fail!
    ro_blowout = [
        {"split": "rolling_fold1", "metric": "cases", "stratum": "all", "period": str(y), "observed": "10", "modeled": "500", "ci_low": "200", "ci_high": "900"}
        for y in (2021, 2022, 2023, 2024)
    ]
    hard_b, warn_b, met_b = [], [], {}
    cal_v._audit_rolling_origin(ro_blowout, 49.0, hard_b, warn_b, met_b, tr_primary=tr_rows)
    assert any(verifier.classify_hard_failure_code(h) == "FIT_ROLLING_WAPE" for h in hard_b), hard_b

    # 3. Pre-unlock dt_fit != dt_prod without step-halving proof covering max(dt_fit, dt_prod) MUST hard-fail!
    hard_dt, warn_dt, met_dt = [], [], {}
    cal_v._audit_single_step_halving(
        {"dt_fit": 0.25, "dt_prod": 0.05}, "numerical_integrity", hard_dt, warn_dt, met_dt
    )
    assert any("dt_fit=0.25" in h and "dt_prod=0.05" in h for h in hard_dt), hard_dt

    # 4. dt_fit != dt_prod WITH verified step-halving proof covering dt_base >= max(dt_fit, dt_prod) -> warn only
    hard_dt2, warn_dt2, met_dt2 = [], [], {}
    cal_v._audit_single_step_halving(
        {
            "dt_fit": 0.25, "dt_prod": 0.05, "dt_base": 0.25, "dt_half": 0.125,
            "values_base": {"cases": 100.0}, "values_half": {"cases": 100.5},
        },
        "numerical_integrity", hard_dt2, warn_dt2, met_dt2,
    )
    assert not hard_dt2, hard_dt2
    assert any("dt_fit=0.25" in w for w in warn_dt2), warn_dt2


def test_v483_g1_default_off_batched_recheck_and_scoped_override(tmp_path: Path) -> None:
    # 1. G1 retired by default
    cfg = V3Config(app_dir=tmp_path / "a", log_dir=tmp_path / "l", state_dir=tmp_path / "s")
    assert cfg.enable_g1_structural_autopsy is False

    # 2. Batched _recheck_findings splits >35 unique findings into <=30-item chunks and merges cleanly (#574)
    app, logs, state = tmp_path / "app_b", tmp_path / "logs_b", tmp_path / "state_b"
    (app / "output").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    (app / "model" / "policy.py").write_text("x = 1\n", encoding="utf-8")
    (app / "decision_contract.yaml").write_text("question: T\nprimary_claims:\n  - id: c1\n    statement: C1\n", encoding="utf-8")
    critic_calls: list[str] = []

    def _critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        critic_calls.append(tag)
        # Parse supplied finding IDs from JSON block at end of prompt and resolve all of them
        m = re.search(r"(\{\s*\"primary_claims\".*\})\s*$", prompt, re.S)
        pkt = json.loads(m.group(1))
        assert len(pkt["findings"]) <= 30, len(pkt["findings"])
        return {
            "rc": 0, "cost_usd": 0.05,
            "final_text": json.dumps({
                "verdict": "PASS",
                "summary": f"checked {len(pkt['findings'])}",
                "assessments": [
                    {"review_id": f["review_id"], "status": "resolved", "evidence": "verified fixed", "artifact": "model/policy.py"}
                    for f in pkt["findings"]
                ],
                "critical_issues": [],
            }),
        }

    orch = V3Orchestrator(
        V3Config(app_dir=app, log_dir=logs, state_dir=state, enable_holdout_seal=False),
        critic_runner=_critic,
    )
    # Create 40 completely distinct findings (different unique tokens so dedup keeps all 40!)
    unique_findings = [
        {
            "review_id": f"math:{i}", "review_source": "math", "severity": "HIGH",
            "decision_impact": "pivotal_magnitude", "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data", "affected_claims": ["c1"], "scope_known": True,
            "claim": f"Distinct mechanism bug alpha_{i} beta_{i} gamma_{i} delta_{i}.",
            "evidence": f"unique_module_{i}.py line {i} error_code_{i}.",
        }
        for i in range(40)
    ]
    assessed, _ = orch._recheck_findings(
        "stage4b_finding_recheck", "final", {"c1": "C1"}, unique_findings,
        {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {}}, stage="full",
    )
    assert len(critic_calls) == 2 and critic_calls == ["stage4b_finding_recheck_b1", "stage4b_finding_recheck_b2"], critic_calls
    assert assessed["open_pivotal_fixable"] == [], assessed["open_pivotal_fixable"]
    assert assessed["claim_tiers"]["c1"] == "high_confidence"

    # 3. _write_host_policy_gate_artifact emits scoped_exploratory_override=True for advisory-only stage2a_status
    (app / "output" / "calibration.json").write_text(
        json.dumps({"stage2a_status": {"ready_for_policy_runs": False, "blockers": ["fold ESS 850 < 1000"]}}),
        encoding="utf-8",
    )
    orch._write_host_policy_gate_artifact(
        policy_admitted=True,
        gate_reason="admitted_stage2a_caveat",
        cal_rep={"ok": False, "hard_failures": ["stage2a_status"], "hard_codes": ["STAGE2A_STATUS_NOT_READY"], "metrics": {}},
    )
    pg = json.loads((app / "output" / "policy_gate.json").read_text(encoding="utf-8"))
    assert pg["policy_admitted"] is True and pg["scoped_exploratory_override"] is True, pg


def test_v483_codex_p1_mcmc_correctness_and_synthetic_recovery() -> None:
    # P1 #1: Independent-replicate R-hat and ESS are conservatively enforced (Codex 12D short-chain repro)
    d12 = 12
    p12 = [calib.PriorSpec(f"z{j:02d}", "normal", 0.0, 1.0) for j in range(d12)]

    def ll12(th: dict[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([th[f"z{j:02d}"] for j in range(d12)])
        return -0.5 * np.sum((X / 0.2) ** 2, axis=1)

    res12 = calib.de_mcmc_ensemble(
        ll12, p12, n_replicates=2, n_chains_per_rep=32, n_steps=600, burnin_frac=0.30, n_post=400, seed=42,
    )
    tel12 = res12["mcmc_telemetry"]
    assert res12["rhat_max"] >= tel12["replicate_split_rhat_max"] - 1e-4, tel12
    assert res12["rhat_max"] >= tel12["walker_split_rhat_max"] - 1e-4, tel12

    # P1 #2: Collapsed replicate (0 complete finite stationary walkers) MUST return degenerate=True (never leak partial draws)
    p1 = [calib.PriorSpec("x", "normal", 0.0, 1.0)]
    res_col = calib.de_mcmc_ensemble(
        lambda th: np.where(np.abs(th["x"]) < 0.003, 0.0, -np.inf),
        p1, n_replicates=2, n_chains_per_rep=8, n_steps=400, burnin_frac=0.30, n_post=1000, seed=2,
    )
    assert res_col["degenerate"] is True, res_col
    assert res_col["stopped_reason"] in ("replicate_collapsed", "zero_mass"), res_col

    # P1 #3: Degenerate Snooker coincidence (Z_cur == zs) rejects cleanly with exact detailed balance
    p2 = [calib.PriorSpec("a", "normal", 0.0, 1.0), calib.PriorSpec("b", "normal", 0.0, 1.0)]
    res_sn = calib.de_mcmc_ensemble(
        lambda th: -0.5 * (th["a"] ** 2 + th["b"] ** 2) / 0.25,
        p2, n_replicates=2, n_chains_per_rep=8, n_steps=300, burnin_frac=0.30, n_post=400,
        init_centers={"a": 0.0, "b": 0.0}, init_scale=1e-4, snooker_prob=1.0, jitter_scale=0.0, seed=11,
    )
    assert not res_sn["degenerate"] and abs(float(np.mean(res_sn["posterior_draws"]["a"]))) < 0.15

    # P1 #4: Walker-stratified thinning prevents linspace walker aliasing (Codex 713-step, 16-walker, 1000-draw repro)
    res_thin = calib.de_mcmc_ensemble(
        lambda th: -0.5 * (th["a"] ** 2 + th["b"] ** 2),
        p2, n_replicates=2, n_chains_per_rep=16, n_steps=713, burnin_frac=0.30, n_post=1000, seed=7,
    )
    wk_ids = res_thin["posterior_walker_ids"]
    uniq_wk, wk_cnts = np.unique(wk_ids, return_counts=True)
    assert len(uniq_wk) == 32, len(uniq_wk)
    assert int(np.min(wk_cnts)) >= 31 and int(np.max(wk_cnts)) <= 32, (int(np.min(wk_cnts)), int(np.max(wk_cnts)))
    assert res_thin["n_unique_post"] >= 800, res_thin["n_unique_post"]

    # P1 #5: Unconverged synthetic_recovery_check fails closed and exposes worst replicate R-hat
    d16 = 16
    p16 = [calib.PriorSpec(f"u{j:02d}", "normal", 0.0, 1.0) for j in range(d16)]
    rec_bad = calib.synthetic_recovery_check(
        lambda th, rg: np.array([th[f"u{j:02d}"] + rg.normal(0.0, 0.001) for j in range(d16)]),
        lambda y: (lambda th: -0.5 * np.sum(((np.column_stack([th[f"u{j:02d}"] for j in range(d16)]) - y[None, :]) / 0.001) ** 2, axis=1)),
        p16, n_reps=1, de_steps=120, seed=42,
    )
    assert rec_bad["recovery_ok"] is False, rec_bad
    assert len(rec_bad["unconverged_reps"]) == 1, rec_bad
    assert rec_bad["max_rep_rhat"] is None or rec_bad["max_rep_rhat"] > 1.20 or rec_bad["unconverged_reps"][0]["degenerate"]


def test_v483_codex_p1_verifier_and_policy_bypasses(tmp_path: Path) -> None:
    # P1 #6: Post-unlock refitting via de_mcmc_ensemble triggers POST_FREEZE_BOLTON
    app_refit = tmp_path / "refit"
    (app_refit / "model").mkdir(parents=True)
    (app_refit / "output").mkdir(parents=True)
    (app_refit / "model" / "engine.py").write_text(
        "def step_ode(state, params, dt):\n    return state\n\ndef simulate(params):\n    return {'cases': 10.0}\n",
        encoding="utf-8",
    )
    (app_refit / "model" / "reproduce.py").write_text(
        "from v3.lib import calib\n\ndef main():\n    calib.de_mcmc_ensemble(None, [])\n",
        encoding="utf-8",
    )
    (app_refit / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({
            "configured": True, "seal_status": "unlocked", "holdout_looks": 1,
            "pre_holdout_freeze_files": {"model/engine.py": "abc"},
        }),
        encoding="utf-8",
    )
    hard_rf, warn_rf, met_rf = [], [], {}
    verifier.check_post_freeze_boltons(
        app_refit, hard_rf, warn_rf, met_rf,
        host_seal_audit={"configured": True, "seal_status": "unlocked", "holdout_looks": 1, "pre_holdout_freeze_files": {"model/engine.py": "abc"}},
    )
    assert any(verifier.classify_hard_failure_code(h) == "POST_FREEZE_BOLTON" for h in hard_rf), hard_rf

    # P1 #7: Selective interval omission on missed rows MUST NOT bypass catastrophic rolling WAPE
    tr_10 = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": str(y), "observed": "200", "modeled": "200", "ci_low": "170", "ci_high": "230"}
        for y in range(2010, 2020)
    ]
    ro_omit = [
        {"split": "rolling_fold1", "metric": "cases", "stratum": "all", "period": str(2020 + i), "observed": "10", "modeled": "25", "ci_low": "5", "ci_high": "50"}
        for i in range(4)
    ] + [
        {"split": "rolling_fold1", "metric": "cases", "stratum": "all", "period": str(2024 + i), "observed": "10", "modeled": "25", "ci_low": "", "ci_high": ""}
        for i in range(6)
    ]
    hard_om, warn_om, met_om = [], [], {}
    cal_v._audit_rolling_origin(ro_omit, 1.50, hard_om, warn_om, met_om, tr_primary=tr_10)
    assert any(verifier.classify_hard_failure_code(h) == "FIT_ROLLING_WAPE" for h in hard_om), (hard_om, warn_om, met_om)

    # P1 #8: Mixed cost ($ vs $1,000) + count panel WIS exception is strictly unit-scale invariant
    def _build_mixed(cost_scale: float) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        unit_lbl = "usd" if cost_scale == 1.0 else "kusd"
        tr_m = (
            [{"split": "train", "metric": "cases", "stratum": "all", "period": str(y), "units": "cases", "observed": "200", "modeled": "200"} for y in (2018, 2019, 2020)]
            + [{"split": "train", "metric": "cost", "stratum": "all", "period": str(y), "units": unit_lbl, "observed": str(20000.0 * cost_scale), "modeled": str(20000.0 * cost_scale)} for y in (2018, 2019, 2020)]
        )
        ro_m = (
            [{"split": "rolling_f1", "metric": "cases", "stratum": "all", "period": str(y), "units": "cases", "observed": "10", "modeled": "25", "ci_low": "5", "ci_high": "50"} for y in (2021, 2022)]
            + [{"split": "rolling_f1", "metric": "cost", "stratum": "all", "period": str(y), "units": unit_lbl, "observed": str(1000.0 * cost_scale), "modeled": str(2500.0 * cost_scale), "ci_low": str(500.0 * cost_scale), "ci_high": str(5000.0 * cost_scale)} for y in (2021, 2022)]
        )
        return tr_m, ro_m

    tr_usd, ro_usd = _build_mixed(1.0)
    tr_kusd, ro_kusd = _build_mixed(0.001)
    h_u, w_u, m_u = [], [], {}
    h_k, w_k, m_k = [], [], {}
    cal_v._audit_rolling_origin(ro_usd, 1.50, h_u, w_u, m_u, tr_primary=tr_usd)
    cal_v._audit_rolling_origin(ro_kusd, 1.50, h_k, w_k, m_k, tr_primary=tr_kusd)
    assert bool(h_u) == bool(h_k) and not h_u, (h_u, h_k)
    assert m_u["rolling_origin_wis_persistence_ratio"] == m_k["rolling_origin_wis_persistence_ratio"], (m_u, m_k)
    assert m_u.get("rolling_origin_extreme_crash_skilled") == m_k.get("rolling_origin_extreme_crash_skilled") is True

    # P1 #9: Vacuous atol=1.0, all-zero metrics, and one-sided/malformed dt_fit/dt_prod ALL hard-fail
    for bad_nb in (
        {"dt_fit": 0.25, "dt_prod": 0.05, "dt_base": 0.25, "dt_half": 0.125, "atol": 1.0, "values_base": {"risk": 0.90}, "values_half": {"risk": 0.03}},
        {"dt_fit": 0.25, "dt_prod": 0.05, "dt_base": 0.25, "dt_half": 0.125, "values_base": {"risk": 0.0}, "values_half": {"risk": 0.0}},
        {"dt_fit": 0.25},
        {"dt_fit": 0.25, "dt_prod": -0.05},
        {"dt_fit": True, "dt_prod": 0.05},
    ):
        hd_v, wn_v, mt_v = [], [], {}
        cal_v._audit_single_step_halving(bad_nb, "numerical_integrity", hd_v, wn_v, mt_v)
        assert hd_v, f"Expected hard failure for {bad_nb}, got warn={wn_v}"

    # P1 #10: Explicit structural abstention blocks policy admission & scoped_exploratory_override
    app_abs = tmp_path / "abs"
    (app_abs / "output").mkdir(parents=True)
    (app_abs / "output" / "calibration_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled,ci_low,ci_high\n"
        "train,cases,all,2018,100,101,90,110\n"
        "train,cases,all,2019,110,109,98,120\n"
        "rolling_origin,cases,all,2020,120,118,105,130\n",
        encoding="utf-8",
    )
    (app_abs / "output" / "calibration.json").write_text(
        json.dumps({
            "ensemble_weights": {"H1": 1.0},
            "convergence": {"full_train": {"H1": {"rhat_max": 1.02, "ess": 500}}},
            "identifiability": {"parameters": {"p00": {"variance_contraction": 0.90}}},
            "stage2a_status": {"ready_for_policy_runs": False, "status": "abstain_not_ready", "structural_abstention": True},
        }),
        encoding="utf-8",
    )
    h_abs, w_abs, m_abs = [], [], {}
    verifier.check_calibration_and_holdout(app_abs, h_abs, w_abs, m_abs, sealed_preholdout=True, stage="cal")
    assert m_abs.get("stage2a_status_advisory_only") is False, m_abs
    cal_rep_abs = {"ok": False, "hard_failures": h_abs, "hard_codes": [verifier.classify_hard_failure_code(h) for h in h_abs], "metrics": m_abs}
    assert set(cal_rep_abs["hard_codes"]) == {"STAGE2A_STATUS_NOT_READY"}, (h_abs, cal_rep_abs["hard_codes"])
    admitted_abs, reason_abs = V3Orchestrator._policy_gate_decision(cal_rep_abs, {}, {"c1": "C1"})
    assert admitted_abs is False and reason_abs == "stage2a_explicit_abstention_or_incomplete", (admitted_abs, reason_abs)
    orch_abs = V3Orchestrator(V3Config(app_dir=app_abs, log_dir=tmp_path / "l_abs", state_dir=tmp_path / "s_abs", enable_holdout_seal=False))
    orch_abs._write_host_policy_gate_artifact(policy_admitted=admitted_abs, gate_reason=reason_abs, cal_rep=cal_rep_abs)
    pg_abs = json.loads((app_abs / "output" / "policy_gate.json").read_text(encoding="utf-8"))
    assert pg_abs["policy_admitted"] is False and pg_abs["scoped_exploratory_override"] is False, pg_abs


def test_v483_codex_p1_review_batch_isolation_dedup_fixes_and_cli_g1(tmp_path: Path, monkeypatch: Any) -> None:
    # P1 #11: Distinct merged defects preserve member claims/fixes and forbid canonical-only auto-resolution
    f_distinct = [
        {
            "review_id": "math:0", "review_source": "math", "severity": "HIGH",
            "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data", "affected_claims": ["c1"], "scope_known": True,
            "claim": "Missing recurring maintenance cost in model/cea.py budget total.",
            "evidence": "model/cea.py omits recurring maintenance line item in cost ledger.",
            "fix": "Add annual recurring maintenance cost to model/cea.py",
        },
        {
            "review_id": "policy_prose:0", "review_source": "policy_prose", "severity": "HIGH",
            "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data", "affected_claims": ["c1"], "scope_known": True,
            "claim": "Missing upfront hardware cost in model/cea.py budget total.",
            "evidence": "model/cea.py omits upfront hardware line item in cost ledger.",
            "fix": "Add upfront capital hardware cost to model/cea.py",
        },
    ]
    dedup_d = claim_review.deduplicate_findings(f_distinct)
    if len(dedup_d) == 1:
        head = dedup_d[0]
        assert head.get("has_distinct_merged_defects") is True, head
        assert any("hardware" in str(mc.get("claim", "")).lower() for mc in (head.get("merged_claims") or [])), head
        assert any("hardware" in str(mf).lower() for mf in (head.get("merged_fixes") or [])), head
        # Verifying ONLY the canonical maintenance ID must NOT resolve the cluster or restore high_confidence!
        ass_partial = claim_review.assess_claims(
            {"c1": "C1"}, dedup_d,
            {"verdict": "PASS", "assessments": [{"review_id": head["review_id"], "status": "resolved", "evidence": "maintenance added", "artifact": "model/cea.py"}]},
            artifact_hashes={"model/cea.py": "sha_cea"}, deterministic_calibration_ok=True,
        )
        assert ass_partial["claim_tiers"]["c1"] != "high_confidence", ass_partial
        assert ass_partial["open_pivotal_fixable"], ass_partial
        # Verifying BOTH canonical and merged member IDs resolves the cluster cleanly!
        ass_both = claim_review.assess_claims(
            {"c1": "C1"}, dedup_d,
            {"verdict": "PASS", "assessments": [
                {"review_id": "math:0", "status": "resolved", "evidence": "maintenance added", "artifact": "model/cea.py"},
                {"review_id": "policy_prose:0", "status": "resolved", "evidence": "hardware added", "artifact": "model/cea.py"},
            ]},
            artifact_hashes={"model/cea.py": "sha_cea"}, deterministic_calibration_ok=True,
        )
        assert ass_both["claim_tiers"]["c1"] == "high_confidence" and not ass_both["open_pivotal_fixable"], ass_both

    # P1 #12: Batched _recheck_findings ignores out-of-batch assessments (unseen math:39 stays open)
    app_bi, logs_bi, state_bi = tmp_path / "app_bi", tmp_path / "logs_bi", tmp_path / "state_bi"
    (app_bi / "output").mkdir(parents=True)
    (app_bi / "model").mkdir(parents=True)
    (app_bi / "model" / "policy.py").write_text("x = 1\n", encoding="utf-8")
    (app_bi / "decision_contract.yaml").write_text("question: T\nprimary_claims:\n  - id: c1\n    statement: C1\n", encoding="utf-8")
    batch_calls = 0

    def _malicious_batch_critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        nonlocal batch_calls
        batch_calls += 1
        m = re.search(r"(\{\s*\"primary_claims\".*\})\s*$", prompt, re.S)
        pkt = json.loads(m.group(1))
        # Resolve batch 1 items PLUS maliciously resolve unseen math:39 from batch 2!
        rows = [
            {"review_id": f["review_id"], "status": "resolved", "evidence": "verified fixed", "artifact": "model/policy.py"}
            for f in pkt["findings"]
        ] + [{"review_id": "math:39", "status": "resolved", "evidence": "forged unseen", "artifact": "model/policy.py"}]
        return {"rc": 0, "cost_usd": 0.05, "final_text": json.dumps({"verdict": "PASS", "summary": "b1", "assessments": rows, "critical_issues": []})}

    orch_bi = V3Orchestrator(
        V3Config(app_dir=app_bi, log_dir=logs_bi, state_dir=state_bi, enable_holdout_seal=False),
        critic_runner=_malicious_batch_critic,
    )
    # Simulate deadline expiring right after batch 1 so batch 2 is skipped
    monkeypatch.setattr(orch_bi, "_remaining_run_s", lambda: 500.0 if batch_calls == 0 else 10.0)
    unique_40 = [
        {
            "review_id": f"math:{i:02d}", "review_source": "math", "severity": "HIGH",
            "decision_impact": "pivotal_direction", "defect_scope": "model_or_policy",
            "root_cause": "fixable_formulation_or_data", "affected_claims": ["c1"], "scope_known": True,
            "claim": f"Distinct mechanism bug alpha_{i} beta_{i} gamma_{i} delta_{i}.",
            "evidence": f"unique_module_{i}.py line {i} error_code_{i}.",
        }
        for i in range(40)
    ]
    ass_bi, _ = orch_bi._recheck_findings(
        "stage4b_finding_recheck", "final", {"c1": "C1"}, unique_40,
        {"ok": True, "hard_failures": [], "hard_codes": [], "metrics": {}}, stage="full",
    )
    assert batch_calls == 1
    assert "math:39" in ass_bi["open_pivotal_fixable"], ass_bi["open_pivotal_fixable"]
    assert ass_bi["claim_tiers"]["c1"] != "high_confidence", ass_bi["claim_tiers"]

    # P1 #13: CLI defaults G1 autopsy to False, supports opt-in --enable-g1-autopsy, and honors --disable-g1-autopsy
    from v3 import cli as v3_cli

    instr_p = tmp_path / "instr.md"
    instr_p.write_text("Test instruction\n", encoding="utf-8")
    seen_cfgs: list[V3Config] = []

    class _DummyOrch:
        def __init__(self, cfg: V3Config) -> None:
            seen_cfgs.append(cfg)

        def run(self, _instr: str) -> dict[str, Any]:
            return {"status": "ok", "total_cost_usd": 0.0, "builder_cost_usd": 0.0, "critic_cost_usd": 0.0, "total_seconds": 1.0, "verify_ok": True}

    monkeypatch.setattr(v3_cli, "V3Orchestrator", _DummyOrch)
    base_argv = ["--instruction-file", str(instr_p), "--app-dir", str(tmp_path / "cli_app"), "--log-dir", str(tmp_path / "cli_log")]
    assert v3_cli.main(base_argv) == 0
    assert seen_cfgs[-1].enable_g1_structural_autopsy is False
    assert v3_cli.main([*base_argv, "--enable-g1-autopsy"]) == 0
    assert seen_cfgs[-1].enable_g1_structural_autopsy is True
    assert v3_cli.main([*base_argv, "--enable-g1-autopsy", "--disable-g1-autopsy"]) == 0
    assert seen_cfgs[-1].enable_g1_structural_autopsy is False


def test_v483_prompts_contain_demcmc_preflight_endogenous_feedback_and_zero_domain_literals() -> None:
    assert "endogenous behavioral or programmatic feedback" in templates.STAGE15_PHYSICS_MEMO_PROMPT.lower()
    assert "endogenous causal behavioral/programmatic feedback" in templates.STAGE15_PHYSICS_CRITIQUE_PROMPT.lower()
    assert "de_mcmc_ensemble" in templates.STAGE2A_PROMPT
    assert "Phase 2a-1 Fast Structural Pre-Flight" in templates.STAGE2A_PROMPT
    assert "dt_fit == dt_prod" in templates.STAGE2A_PROMPT
    assert "sustained baseline commitment" in templates.STAGE2B_PROMPT
    assert "de_mcmc_ensemble" in templates.DEEP_STAGE2A_ADDENDUM
    domain_re = re.compile(r"\b(polio|measles|covid|tuberculosis|malaria|hiv|nigeria|pakistan|afghanistan|india|south africa|england|wales|wpv1|bpalm|igra)\b", re.I)
    for name in ("STAGE15_PHYSICS_MEMO_PROMPT", "STAGE15_PHYSICS_CRITIQUE_PROMPT", "STAGE2A_PROMPT", "STAGE2A_REPAIR_PROMPT", "STAGE2B_PROMPT", "DEEP_STAGE2A_ADDENDUM"):
        txt = getattr(templates, name)
        assert not domain_re.search(txt), f"Domain literal found in {name}: {domain_re.search(txt)}"
