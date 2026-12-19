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
            loglik, priors, n_replicates=2, n_chains_per_rep=14, n_steps=2600,
            burnin_frac=0.30, n_post=600, seed=42,
            diagnostics_out_path=diag_p, diagnostics_label="H1",
        )
        assert res["sampler"] == "de_mcmc_ensemble"
        assert res["rhat_method"] == "independent_replicates"
        assert res["degenerate"] is False
        assert res["rhat_max"] <= 1.08, res["rhat_max"]
        assert res["ess"] >= 250.0, res["ess"]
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

    rec = calib.synthetic_recovery_check(sim_fn, make_ll, priors, n_reps=1, de_steps=1200, seed=77)
    assert rec["sampler_used"] == "de_mcmc_ensemble"
    assert rec["min_rep_ess"] >= 80.0, rec["min_rep_ess"]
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

    # 3. _write_host_policy_gate_artifact emits scoped_exploratory_override=True when admitted with stage2a_status_not_ready
    orch._write_host_policy_gate_artifact(
        policy_admitted=True,
        gate_reason="admitted_stage2a_caveat",
        cal_rep={"ok": False, "hard_failures": ["stage2a_status"], "hard_codes": ["STAGE2A_STATUS_NOT_READY"], "metrics": {}},
    )
    pg = json.loads((app / "output" / "policy_gate.json").read_text(encoding="utf-8"))
    assert pg["policy_admitted"] is True and pg["scoped_exploratory_override"] is True, pg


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
