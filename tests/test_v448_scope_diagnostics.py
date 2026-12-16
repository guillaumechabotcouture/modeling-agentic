"""Tests for v4.4.8 camdl-scope diagnostics, residual handoff, Data/Fit upgrades, and holdout isolation."""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from v3 import calibration_dashboard as cd
from v3.lib.calib import (
    PriorSpec,
    amis_imis,
    build_posterior_diagnostics,
    tempered_smc_amis,
    write_posterior_diagnostics,
)
from v3.lib.calib_samplers import (
    _compute_chain_loglik_agreement,
    _vehtari_bulk_ess_chains,
    _vehtari_tail_ess_chains,
    surrogate_smc_calib,
    waste_free_smc_mcmc,
)
from v3.orchestrator import V3Orchestrator


# ---------------------------------------------------------------------------
# Phase 2: Sampler Diagnostics & Optional Sidecar
# ---------------------------------------------------------------------------

def test_vehtari_tail_ess_and_chain_loglik_agreement() -> None:
    rng = np.random.default_rng(123)
    # 4 well-mixing chains of 80 sweeps x 2 params
    chains = rng.standard_normal((4, 80, 2))
    bulk_vec, bulk_min, _ = _vehtari_bulk_ess_chains(chains)
    tail_vec, tail_min, _ = _vehtari_tail_ess_chains(chains)
    assert bulk_vec.shape == (2,) and tail_vec.shape == (2,)
    assert bulk_min > 120.0
    assert tail_min > 80.0

    # Frozen / constant chains must return 0.0 tail ESS
    frozen = np.ones((4, 40, 2), dtype=float)
    _, t_min_f, _ = _vehtari_tail_ess_chains(frozen)
    assert t_min_f == 0.0

    # Chain log-likelihood agreement: 7 healthy chains + 1 frozen stuck chain in worse mode
    ll = rng.normal(-20.0, 1.0, size=(8, 40))
    ch = rng.standard_normal((8, 40, 2))
    ll[7, :] = -42.0  # stuck 22 nats worse AND constant
    ch[7, :, :] = 0.5  # frozen parameter trajectory
    agree = _compute_chain_loglik_agreement(ll, ch, group_size=4)
    assert len(agree) == 8
    by_c = {r["chain"]: r for r in agree}
    assert by_c[7]["frozen"] is True
    assert by_c[7]["flagged"] is True
    assert by_c[7]["delta_ll"] < -15.0
    assert abs(by_c[7]["z_score"]) > 3.0
    for c_ok in range(7):
        assert by_c[c_ok]["frozen"] is False
        assert by_c[c_ok]["flagged"] is False


def test_posterior_diagnostics_sidecar_multi_hypothesis_and_symlink_refusal(tmp_path: Path) -> None:
    priors = [
        PriorSpec("alpha", "normal", 0.0, 2.0, lo=-6.0, hi=6.0, source="synthetic_prior_a"),
        PriorSpec("beta", "normal", 0.0, 2.0, lo=-6.0, hi=6.0, source="synthetic_prior_b"),
    ]

    def _corr_ll(theta: dict[str, np.ndarray]) -> np.ndarray:
        a = np.asarray(theta["alpha"], dtype=float)
        b = np.asarray(theta["beta"], dtype=float)
        # Strong positive correlation between alpha and beta + tight precision
        return -0.5 * (((a - 1.2) / 0.4) ** 2 + ((b - (0.9 * a)) / 0.12) ** 2)

    diag_p = tmp_path / "output" / "posterior_diagnostics.json"
    res_wf = waste_free_smc_mcmc(
        _corr_ll,
        priors,
        n_clouds=2,
        n_smc_anc=8,
        p_smc_steps=4,
        n_chains_per_cloud=6,
        total_eval_budget=900,
        warmup_sweeps=4,
        n_post=180,
        seed=7,
        diagnostics_out_path=diag_p,
        diagnostics_label="H1",
    )
    assert not res_wf["degenerate"]
    assert res_wf["sampler"] == "waste_free_smc_mcmc"
    assert set(res_wf["ess_by_param"]) == {"alpha", "beta"}
    assert set(res_wf["tail_ess_by_param"]) == {"alpha", "beta"}
    assert set(res_wf["mcse_by_param"]) == {"alpha", "beta"}
    assert len(res_wf["chain_loglik_agreement"]) == 12
    assert len(res_wf["posterior_chain_ids"]) == 180

    # Merge H2 from tempered_smc_amis into the same sidecar file
    res_ta = tempered_smc_amis(
        _corr_ll,
        priors,
        n_particles=32,
        n_mh_steps=2,
        smc_max_evals=500,
        n_init=120,
        n_steps=2,
        n_batch=80,
        n_post=150,
        seed=11,
        diagnostics_out_path=diag_p,
        diagnostics_label="H2",
    )
    assert res_ta["sampler"] == "tempered_smc_amis"
    assert set(res_ta["ess_by_param"]) == {"alpha", "beta"}
    assert set(res_ta["mcse_by_param"]) == {"alpha", "beta"}

    # Merge H3 from amis_imis
    res_am = amis_imis(
        _corr_ll,
        priors,
        n_init=200,
        n_steps=2,
        n_batch=100,
        n_post=120,
        seed=13,
        diagnostics_out_path=diag_p,
        diagnostics_label="H3",
    )
    assert res_am["sampler"] == "amis_imis"
    assert set(res_am["ess_by_param"]) == {"alpha", "beta"}

    # Verify RFC-8259 JSON merge (all 3 hypotheses preserved, collinear alpha~beta detected!)
    raw_txt = diag_p.read_text(encoding="utf-8")
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt
    doc = json.loads(raw_txt)
    assert doc["schema"] == 1
    assert set(doc["hypotheses"].keys()) == {"H1", "H2", "H3"}
    h1 = doc["hypotheses"]["H1"]
    assert h1["draws"]["n"] == 180
    assert len(h1["draws"]["chain"]) == 180
    assert any({c["p1"], c["p2"]} == {"alpha", "beta"} and c["r"] > 0.70 for c in h1["collinear_pairs"])
    assert h1["parameters"]["alpha"]["tail_ess"] is not None
    assert h1["parameters"]["alpha"]["mcse"] is not None

    # Surrogate SMC also emits per-param diagnostics & sidecar cleanly
    res_surr = surrogate_smc_calib(
        _corr_ll,
        priors,
        n_smc_anc=8,
        p_smc_steps=3,
        smc_max_evals=160,
        n_active_waves=1,
        active_batch=16,
        n_groups=2,
        chains_per_group=4,
        ram_sweeps=60,
        ram_burn=20,
        n_verify=12,
        n_post=80,
        seed=19,
        diagnostics_out_path=diag_p,
        diagnostics_label="H4_surr",
    )
    assert not res_surr["degenerate"]
    assert res_surr["sampler"] == "surrogate_smc_calib"
    assert set(res_surr["tail_ess_by_param"]) == {"alpha", "beta"}
    assert len(res_surr["chain_loglik_agreement"]) == 8
    doc2 = json.loads(diag_p.read_text(encoding="utf-8"))
    assert "H4_surr" in doc2["hypotheses"]

    # Symlink refusal
    sym_p = tmp_path / "output" / "sym_diag.json"
    sym_p.symlink_to(diag_p)
    with pytest.raises(ValueError, match="symlink"):
        write_posterior_diagnostics(sym_p, build_posterior_diagnostics(res_wf, priors, label="H1"))


# ---------------------------------------------------------------------------
# Phase 1: Dashboard Extractors, Calibration Panel, Data/Fit/Model/Policy & Seal Isolation
# ---------------------------------------------------------------------------

def test_binomial_expected_coverage_95_exactness() -> None:
    lo8, hi8 = cd._binomial_expected_coverage_95(8, 0.95)
    assert lo8 == pytest.approx(0.75, abs=1e-4) and hi8 == pytest.approx(1.0, abs=1e-4)
    lo96, hi96 = cd._binomial_expected_coverage_95(96, 0.95)
    assert 0.89 <= lo96 <= 0.92 and 0.98 <= hi96 <= 1.0
    # Short stream width > long stream width ("wide blue bars are short streams")
    assert (hi8 - lo8) > (hi96 - lo96)
    lo_big, hi_big = cd._binomial_expected_coverage_95(6000, 0.95)
    assert 0.94 <= lo_big < 0.95 < hi_big <= 0.96


def _build_rich_workspace(tmp_path: Path, *, sealed: bool) -> tuple[Path, Path, Path]:
    job_dir = tmp_path / "job_scope"
    app_dir = job_dir / "out" / "app"
    log_dir = job_dir / "out" / "v3_logs"
    (app_dir / "output").mkdir(parents=True)
    (app_dir / "data_collected").mkdir(parents=True)
    (app_dir / "model").mkdir(parents=True)
    log_dir.mkdir(parents=True)

    seal_doc = {
        "configured": True,
        "currently_sealed": sealed,
        "seal_status": "sealed" if sealed else "unlocked",
        "holdout_looks": 0 if sealed else 1,
    }
    (app_dir / "output" / "holdout_seal_audit.json").write_text(json.dumps(seal_doc), encoding="utf-8")
    (log_dir / "holdout_seal_ledger.json").write_text(json.dumps(seal_doc), encoding="utf-8")

    # Contracts & model scripts (including Stage-2b policy/holdout script that MUST be excluded while sealed!)
    (app_dir / "decision_contract.yaml").write_text(
        "question: Test policy question\nprimary_claims:\n  c1: Primary claim statement\n",
        encoding="utf-8",
    )
    (app_dir / "model" / "engine.py").write_text(
        "def simulate(params):\n    # api_key = 'sk-ant-api03-SECRETTOKEN1234567890abcdef'\n    return params\n",
        encoding="utf-8",
    )
    (app_dir / "model" / "score_holdout.py").write_text(
        "HOLDOUT_SCRIPT_SENTINEL = 'SEALED_SCRIPT_LEAK_777'\n",
        encoding="utf-8",
    )
    (app_dir / "model" / "policy.py").write_text(
        "POLICY_SCRIPT_SENTINEL = 'SEALED_POLICY_SCRIPT_888'\n",
        encoding="utf-8",
    )

    # Data manifest with explicit _train.csv + generic CSV (with holdout sentinel!) + forensics
    (app_dir / "data_collected" / "manifest.json").write_text(
        json.dumps({
            "files": [
                {
                    "filename": "incidence_unit_train.csv",
                    "source": "Surveillance registry",
                    "source_url": "https://example.org/surv_train.csv",
                    "description": "Pre-split training incidence panel",
                },
                {
                    "filename": "raw_combined.csv",
                    "source": "Combined archive",
                    "source_url": "https://example.org/raw.csv",
                    "description": "Unfiltered archive",
                },
            ]
        }),
        encoding="utf-8",
    )
    (app_dir / "data_collected" / "incidence_unit_train.csv").write_text(
        "year,region,cases,split\n"
        "2018,reg_a,12,train\n"
        "2019,reg_a,25,train\n"
        "2020,reg_a,8,train\n"
        "2024,reg_a,999,holdout\n",
        encoding="utf-8",
    )
    (app_dir / "data_collected" / "raw_combined.csv").write_text(
        "year,cases\n2024,RAW_CSV_HOLDOUT_SENTINEL_111\n",
        encoding="utf-8",
    )
    (app_dir / "data_collected" / "data_forensics.md").write_text(
        "# Forensics\nFORENSICS_SENTINEL_222\n",
        encoding="utf-8",
    )

    # Calibration fit CSV with ci50_low/ci50_high, pit, out-of-band obs, train_unit_cell, pivotal_target, holdout
    (app_dir / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high,ci50_low,ci50_high,pit\n"
        "2018:01-06,reg_a,cases_unit,train_unit_cell,10,11,8,15,9.5,12.5,0.35\n"
        "2018:07-12,reg_a,cases_unit,train_unit_cell,40,12,8,16,10,14,0.99\n"
        "2019:01-06,reg_a,cases_unit,train_unit_cell,14,13,9,18,11,15,0.60\n"
        "2018:01-06,reg_a,cases_unit__h1,train_unit_cell,10,10.5,8,14,,,\n"
        "2018:01-06,reg_a,cases_unit__h2,train_unit_cell,10,13.0,9,17,,,\n"
        "2018-2020,reg_a,shift_target,pivotal_target,0.35,0.06,-0.1,0.24,,,\n"
        "2018-2020,reg_a,shift_target__h1,pivotal_target,0.35,0.24,0.1,0.38,,,\n"
        "2018-2020,reg_a,shift_target__h2,pivotal_target,0.35,0.06,-0.1,0.24,,,\n"
        "2024,reg_a,cases_unit,holdout,777777,15,10,20,12,18,0.99\n",
        encoding="utf-8",
    )

    # Calibration JSON with identifiability, hypotheses, stream_accounting, stage1_micro_calibration
    (app_dir / "output" / "calibration.json").write_text(
        json.dumps({
            "ess": 640.0,
            "rhat_max": 1.02,
            "stream_accounting": [
                {"stream": "incidence_unit_train.csv", "role": "LIKELIHOOD", "treatment": "Unit-level counts"},
                {"stream": "raw_combined.csv", "role": "NOT USED IN STAGE 2a", "treatment": "Archive only"},
            ],
            "stage1_micro_calibration": {
                "theta": {"stage1_mean": 0.40, "stage1_sd": 0.10, "arms": ["Trial A", "Trial B"]},
            },
            "hypotheses": {
                "hyp_1": {"ess": 910.0, "rhat_max": 1.01, "stacking_weight": 0.6, "rhat_by_param": {"p_a": 1.01, "p_b": 1.09}},
                "hyp_2": {"ess": 640.0, "rhat_max": 1.02, "stacking_weight": 0.4, "rhat_by_param": {"p_a": 1.02, "p_b": 1.01}},
            },
            "identifiability": {
                "hypothesis": "hyp_2",
                "parameters": {
                    "p_a": {"prior_mean": 1.0, "prior_sd": 0.5, "post_mean": 1.2, "post_median": 1.19, "post_sd": 0.1, "post_95ci": [1.0, 1.4], "variance_contraction": 0.96, "boundary_mass": 0.02},
                    "p_b": {"prior_mean": 2.0, "prior_sd": 1.0, "post_mean": 0.5, "post_median": 0.48, "post_sd": 0.2, "post_95ci": [0.1, 0.9], "variance_contraction": 0.96, "boundary_mass": 0.28},
                },
                "by_hypothesis": {
                    "hyp_1": {
                        "parameters": {
                            "p_a": {"prior_mean": 1.0, "prior_sd": 0.5, "post_mean": 1.15, "post_median": 1.15, "post_sd": 0.1, "post_95ci": [0.95, 1.35], "variance_contraction": 0.96, "boundary_mass": 0.01},
                            "p_b": {"prior_mean": 2.0, "prior_sd": 1.0, "post_mean": 1.8, "post_median": 1.8, "post_sd": 0.2, "post_95ci": [1.4, 2.2], "variance_contraction": 0.96, "boundary_mass": 0.03},
                        }
                    }
                },
            },
            "ensemble_stacking": {"weights": {"hyp_1": 0.6, "hyp_2": 0.4}},
        }),
        encoding="utf-8",
    )

    # Non-holdout draws CSV + holdout draws CSV (holdout CSV MUST be skipped when sealed!)
    rng = np.random.default_rng(5)
    a_draws = rng.normal(1.15, 0.1, size=60)
    b_draws = 0.85 * a_draws + rng.normal(0.0, 0.02, size=60)
    lines_h1 = ["p_a,p_b,chain"] + [f"{a_draws[i]:.5f},{b_draws[i]:.5f},{i % 2}" for i in range(60)]
    (app_dir / "output" / "posterior_draws_hyp_1.csv").write_text("\n".join(lines_h1) + "\n", encoding="utf-8")
    (app_dir / "output" / "posterior_draws_holdout.csv").write_text("p_a,p_b\n888888,999999\n", encoding="utf-8")

    # Stage-2b policy artifacts (MUST be strictly redacted while sealed!)
    (app_dir / "output" / "answer.json").write_text(
        json.dumps({
            "recommended_strategy": "POLICY_SENTINEL_STRAT_XYZ",
            "decision_readiness": "ready",
            "stacking_weights": {"hyp_1": 0.6, "hyp_2": 0.4},
            "caveats": ["POLICY_CAVEAT_SENTINEL_999"],
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "S0_baseline,cases_averted,health_system,0,0,0\n"
        "POLICY_SENTINEL_SCEN,cases_averted,health_system,1250,900,1600\n",
        encoding="utf-8",
    )
    (app_dir / "output" / "sensitivity.json").write_text(
        json.dumps({"psa_design": {"n_draws": 400}, "evpi": 12345.0}),
        encoding="utf-8",
    )
    (app_dir / "output" / "publication_brief.md").write_text(
        "# Executive Brief\nBRIEF_SENTINEL_SECRET_555\n",
        encoding="utf-8",
    )
    return job_dir, app_dir, log_dir


def test_v448_sealed_isolation_and_fallback_extractors(tmp_path: Path) -> None:
    job_dir, app_dir, log_dir = _build_rich_workspace(tmp_path, sealed=True)
    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    html = cd.render_html_string({"sweep_name": "test", "generated_at": "now", "runs": [pl]}, live_mode=False)
    ser = json.dumps(pl)

    # STRICT holdout, policy, Stage-2b script, raw CSV, forensics, and secret isolation while sealed!
    for forbidden in (
        "777777",
        "888888",
        "999999",
        "RAW_CSV_HOLDOUT_SENTINEL_111",
        "FORENSICS_SENTINEL_222",
        "SEALED_SCRIPT_LEAK_777",
        "SEALED_POLICY_SCRIPT_888",
        "POLICY_SENTINEL_STRAT_XYZ",
        "POLICY_CAVEAT_SENTINEL_999",
        "POLICY_SENTINEL_SCEN",
        "BRIEF_SENTINEL_SECRET_555",
        "SECRETTOKEN1234567890abcdef",
    ):
        assert forbidden not in ser, f"Leaked into sealed payload: {forbidden}"
        assert forbidden not in html, f"Leaked into sealed HTML: {forbidden}"

    # Policy strictly redacted while sealed
    assert pl["policy"] == {"present": False, "redacted_while_sealed": True}

    # Model sources show engine.py (with secret redacted) & decision_contract.yaml, exclude Stage-2b scripts
    ms = pl["model_sources"]
    assert ms["present"] is True
    assert ms["excluded_while_sealed"] == 2
    m_paths = {f["path"] for f in ms["files"]}
    assert "decision_contract.yaml" in m_paths and "model/engine.py" in m_paths
    assert "model/score_holdout.py" not in m_paths and "model/policy.py" not in m_paths

    # Fit series: train_unit_cell & pivotal_target present, holdout blocked, ci50/pit/out_of_band/binomial computed
    s_by_id = {r["id"]: r for r in pl["fit_summary"]}
    assert "train_unit_cell|cases_unit|reg_a" in s_by_id
    assert "pivotal_target|shift_target|reg_a" in s_by_id
    assert not any("holdout" in sid for sid in s_by_id)
    unit_row = s_by_id["train_unit_cell|cases_unit|reg_a"]
    assert unit_row["role_group"] == "likelihood_cell"
    assert unit_row["n_out_of_band"] == 1
    assert unit_row["has_ci50"] is True and unit_row["has_pit"] is True
    assert unit_row["exp_cov_low"] is not None and unit_row["exp_cov_high"] is not None

    # Benchmarks surface Stage-1 anchor & hypothesis-level pivotal target (H1 vs H2)
    bm_ids = {b["id"]: b for b in pl["benchmarks"]}
    assert "stage1_theta" in bm_ids
    assert "pivotal_shift_target_reg_a" in bm_ids
    assert bm_ids["pivotal_shift_target_reg_a"]["h1_modeled"] == pytest.approx(0.24)
    assert bm_ids["pivotal_shift_target_reg_a"]["h2_modeled"] == pytest.approx(0.06)

    # Data View: stream_accounting roles mapped, explicit _train.csv preview skips holdout row (2024), raw CSV stays blanked
    dv = pl["data_inventory"]
    assert len(dv["stream_accounting"]) == 2
    files_by_n = {f["filename"]: f for f in dv["files"]}
    assert files_by_n["incidence_unit_train.csv"]["model_role"] == "LIKELIHOOD"
    assert len(files_by_n["incidence_unit_train.csv"]["preview_rows"]) == 3  # 2024 holdout row filtered out!
    assert files_by_n["incidence_unit_train.csv"]["plot_data"] is not None
    assert files_by_n["raw_combined.csv"]["preview_rows"] == []
    assert dv["forensics_md"] == ""

    # Posterior fallback: BOTH hyp_1 & hyp_2 lit up from calibration.json + posterior_draws_hyp_1.csv
    post = pl["posterior"]
    assert post["present"] is True
    assert set(post["hypotheses"].keys()) == {"hyp_1", "hyp_2"}
    h1 = post["hypotheses"]["hyp_1"]
    assert h1["draws"]["n"] == 60 and len(h1["draws"]["chain"]) == 60
    assert any({c["p1"], c["p2"]} == {"p_a", "p_b"} and c["r"] > 0.70 for c in h1["collinear_pairs"])
    assert h1["flags_summary"]["n_bad_rhat"] == 1  # p_b R-hat=1.09 > 1.05
    h2 = post["hypotheses"]["hyp_2"]
    assert h2["flags_summary"]["n_boundary"] == 1  # p_b boundary_mass=0.28 >= 0.10

    # HTML preserves `const DATA = ...;` contract and includes all new microscope tabs/controls
    m = re.search(r"const DATA = (\{.*?\});\n", html, re.S)
    assert m is not None
    assert "Posterior &amp; Corner" in html
    assert "Model Source" in html
    assert "Policy &amp; Brief" in html
    assert "resolveInitialDeepLink" in html
    assert "makeCoverageCalibrationSVG" in html
    assert "makeCornerPlotSVG" in html


def test_v448_unlocked_policy_and_bundle_redaction(tmp_path: Path) -> None:
    # Unlocked workspace exposes Policy & Brief + all CSV previews + forensics + Stage-2b model scripts
    job_dir, app_dir, log_dir = _build_rich_workspace(tmp_path / "u", sealed=False)
    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    pol = pl["policy"]
    assert pol["present"] is True and pol["redacted_while_sealed"] is False
    assert pol["answer"]["recommended_strategy"] == "POLICY_SENTINEL_STRAT_XYZ"
    assert len(pol["scenarios"]["rows"]) == 2
    assert pol["sensitivity"]["evpi"] == 12345.0
    assert "BRIEF_SENTINEL_SECRET_555" in pol["brief_md"]
    assert pl["model_sources"]["excluded_while_sealed"] == 0
    assert any(f["path"] == "model/policy.py" for f in pl["model_sources"]["files"])
    assert "FORENSICS_SENTINEL_222" in pl["data_inventory"]["forensics_md"]

    # Sealed bundle packer MUST exclude policy files, holdout draws, and Stage-2b scripts!
    job_s, app_s, log_s = _build_rich_workspace(tmp_path / "s", sealed=True)
    zip_p, summary = cd.pack_run_bundle(tmp_path / "sealed_bundle.zip", app_dir=app_s, log_dir=log_s, title="sealed_test")
    import zipfile
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = zf.namelist()
        assert not any(n.endswith(("answer.json", "scenarios.csv", "sensitivity.json", "publication_brief.md", "posterior_draws_holdout.csv", "score_holdout.py", "policy.py")) for n in names)
        html_in_zip = zf.read(next(n for n in names if n.endswith("calibration_dashboard.html"))).decode("utf-8")
        assert "POLICY_SENTINEL_STRAT_XYZ" not in html_in_zip
        assert "777777" not in html_in_zip


def test_orchestrator_calibration_residual_brief(tmp_path: Path) -> None:
    _, app_dir, log_dir = _build_rich_workspace(tmp_path, sealed=True)
    orch = object.__new__(V3Orchestrator)
    orch.app_dir = app_dir
    orch.log_dir = log_dir
    orch._repair_progress_log = [
        {"loop": "stage2a_cal", "iter": 1, "action": "continue_improved", "reason": "cleared_hard:6->4", "score": {"n_hard": 4, "primary_wape": 0.42}},
        {"loop": "stage2a_g1_structural", "iter": 1, "action": "rollback_stop", "reason": "regressed:4->5", "score": {"n_hard": 5, "primary_wape": 0.55}},
    ]
    brief = orch._calibration_residual_brief()
    assert "posterior_flags_by_hypothesis" in brief
    assert "hyp_1" in brief["posterior_flags_by_hypothesis"]
    assert brief["posterior_flags_by_hypothesis"]["hyp_1"]["collinear_pairs_ge_0p70"]
    assert "hardest_pre_holdout_streams" in brief
    assert not any("holdout" in s["stream"] for s in brief["hardest_pre_holdout_streams"])
    assert brief["pivotal_targets_by_hypothesis"]["shift_target[reg_a]"]["h1"] == pytest.approx(0.24)
    assert brief["pivotal_targets_by_hypothesis"]["shift_target[reg_a]"]["h2"] == pytest.approx(0.06)
    assert len(brief["prior_repair_rounds"]) == 2
    assert brief["prior_repair_rounds"][1]["action"] == "rollback_stop"
    # Confirm zero holdout leakage in residual brief
    assert "777777" not in json.dumps(brief) and "888888" not in json.dumps(brief)


def test_v448_python310_ast_and_domain_agnosticism() -> None:
    root = Path(__file__).resolve().parent.parent
    touched = [
        root / "v3" / "calibration_dashboard.py",
        root / "v3" / "lib" / "calib.py",
        root / "v3" / "lib" / "calib_samplers.py",
        root / "v3" / "lib" / "__init__.py",
        root / "v3" / "orchestrator.py",
        root / "v3" / "prompts" / "templates.py",
    ]
    domain_re = re.compile(r"\b(polio|measles|tuberculosis|malaria|hiv|hpv|pakistan|afghanistan|ethiopia|vietnam|colombia|nigeria|india)\b", re.I)
    for fp in touched:
        src = fp.read_text(encoding="utf-8")
        ast.parse(src, filename=str(fp), feature_version=(3, 10))
        hits = domain_re.findall(src)
        assert not hits, f"Domain literal(s) {hits[:5]} found in {fp.name}"
