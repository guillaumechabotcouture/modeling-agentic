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
        root / "v3" / "holdout_seal.py",
    ]
    domain_re = re.compile(r"\b(polio|measles|tuberculosis|malaria|hiv|hpv|pakistan|afghanistan|ethiopia|vietnam|colombia|nigeria|india)\b", re.I)
    for fp in touched:
        src = fp.read_text(encoding="utf-8")
        ast.parse(src, filename=str(fp), feature_version=(3, 10))
        hits = domain_re.findall(src)
        assert not hits, f"Domain literal(s) {hits[:5]} found in {fp.name}"


def test_v448_review_hardening_sealed_security_and_bundles(tmp_path: Path) -> None:
    import zipfile

    job_dir, app_dir, log_dir = _build_rich_workspace(tmp_path, sealed=True)

    # 1. Wide 16-column *_train.csv with `split` in column 16 containing holdout + empty + unknown rows
    hdr_cols = [f"c{i}" for i in range(1, 16)] + ["split"]
    wide_rows = [
        ",".join(hdr_cols),
        ",".join([str(i) for i in range(1, 16)] + ["train"]),
        ",".join([str(i + 1) for i in range(1, 16)] + ["train"]),
        ",".join(["WIDE_HOLDOUT_LEAK_901"] + ["1"] * 14 + ["holdout"]),
        ",".join(["WIDE_EMPTY_SPLIT_902"] + ["1"] * 14 + [""]),
        ",".join(["WIDE_UNKNOWN_SPLIT_903"] + ["1"] * 14 + ["mystery_split"]),
    ]
    (app_dir / "data_collected" / "wide_panel_train.csv").write_text("\n".join(wide_rows) + "\n", encoding="utf-8")
    man = json.loads((app_dir / "data_collected" / "manifest.json").read_text(encoding="utf-8"))
    man["files"].append({"filename": "wide_panel_train.csv", "source": "Wide table", "description": "16 cols"})
    (app_dir / "data_collected" / "manifest.json").write_text(json.dumps(man), encoding="utf-8")

    # 2. Nested Stage-2b / holdout / secret model scripts + pre-holdout reproduce.py (must stay visible!)
    (app_dir / "model" / "holdout").mkdir(parents=True)
    (app_dir / "model" / "holdout" / "score.py").write_text("NESTED_HOLDOUT_904 = 1\n", encoding="utf-8")
    (app_dir / "model" / "stage2b").mkdir(parents=True)
    (app_dir / "model" / "stage2b" / "run.py").write_text("NESTED_STAGE2B_905 = 1\n", encoding="utf-8")
    (app_dir / "model" / "credentials.py").write_text("CRED_FILE_SECRET_906 = 'topsecret'\n", encoding="utf-8")
    (app_dir / "model" / "reproduce.py").write_text("# pre-holdout reproduce script\n", encoding="utf-8")

    # 3. Extra post-unlock / downstream artifacts in output/ + pre_holdout fit CSV
    (app_dir / "output" / "cea_frontier.csv").write_text("arm,icer\nA,CEA_SENTINEL_907\n", encoding="utf-8")
    (app_dir / "output" / "report.md").write_text("# Report\nREPORT_SENTINEL_908\n", encoding="utf-8")
    (app_dir / "output" / "governance_appendix.md").write_text("GOV_SENTINEL_909\n", encoding="utf-8")
    (app_dir / "output" / "publication_brief.docx").write_bytes(b"DOCX_SENTINEL_910")
    (app_dir / "output" / "calibration_dashboard.html").write_text("<html>STALE_HTML_SENTINEL_911</html>", encoding="utf-8")
    (app_dir / "output" / "calibration_fit_pre_holdout.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
        "2020,reg_a,pre_m,pre_holdout,10,11,8,14\n",
        encoding="utf-8",
    )

    # 4. Mixed posterior_draws.csv with split=holdout + stream_accounting with holdout disclosure & secret & negation
    (app_dir / "output" / "posterior_draws_hyp_2.csv").write_text(
        "p_a,p_b,split\n1.0,2.0,train\n1.1,2.1,train\n1.2,2.2,train\n1.3,2.3,train\n999991,999992,holdout\n",
        encoding="utf-8",
    )
    cal = json.loads((app_dir / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal["stream_accounting"].extend([
        {"stream": "excluded_tbl.csv", "role": "NOT USED IN LIKELIHOOD", "treatment": "Excluded; api_key=sk-ant-api03-STREAMSECRET999999"},
        {"stream": "holdout_2024.csv", "role": "HOLDOUT", "treatment": "Holdout WAPE=0.11 STREAM_HOLDOUT_LEAK_912"},
    ])
    (app_dir / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")

    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    ser = json.dumps(pl)
    for forbidden in (
        "WIDE_HOLDOUT_LEAK_901",
        "WIDE_EMPTY_SPLIT_902",
        "WIDE_UNKNOWN_SPLIT_903",
        "NESTED_HOLDOUT_904",
        "NESTED_STAGE2B_905",
        "CRED_FILE_SECRET_906",
        "STREAMSECRET999999",
        "STREAM_HOLDOUT_LEAK_912",
        "999991",
        "999992",
    ):
        assert forbidden not in ser, f"Leaked into sealed payload: {forbidden}"

    # Verify model/reproduce.py and pre_holdout fit CSV stay visible!
    m_paths = {f["path"] for f in pl["model_sources"]["files"]}
    assert "model/reproduce.py" in m_paths
    assert "model/holdout/score.py" not in m_paths
    assert "model/stage2b/run.py" not in m_paths
    assert "model/credentials.py" not in m_paths
    assert any("pre_holdout" in r["id"] for r in pl["fit_summary"])

    # Verify negated stream_accounting role & exact-basename matching
    acct_by_s = {a["stream"]: a for a in pl["data_inventory"]["stream_accounting"]}
    assert acct_by_s["excluded_tbl.csv"]["role"] == "NOT USED"
    assert "[REDACTED]" in acct_by_s["excluded_tbl.csv"]["treatment"]
    assert "holdout_2024.csv" not in acct_by_s
    role_c, _ = cd._match_file_to_accounting(
        "cases.csv", [{"stream": "subnational_cases.csv", "role": "LIKELIHOOD", "treatment": "sub"}]
    )
    assert role_c == "UNMAPPED"

    # Full-ZIP scan of sealed bundle
    zip_p, _ = cd.pack_run_bundle(tmp_path / "sealed_hardened.zip", app_dir=app_dir, log_dir=log_dir, title="hardened")
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert any(n.endswith("out/app/output/holdout_seal_audit.json") for n in names)
        assert any(n.endswith("out/app/model/reproduce.py") for n in names)
        assert not any(
            n.endswith((
                "cea_frontier.csv", "report.md", "governance_appendix.md", "publication_brief.docx",
                "model/holdout/score.py", "model/stage2b/run.py", "model/credentials.py",
                "out/app/output/calibration_dashboard.html",
            ))
            for n in names
        )
        # Pivotal target row MUST survive in bundled calibration_fit.csv!
        fit_csv_member = next(n for n in names if n.endswith("out/app/output/calibration_fit.csv"))
        assert "pivotal_target" in zf.read(fit_csv_member).decode("utf-8")
        # Scan EVERY member in the ZIP for any forbidden holdout or secret sentinel!
        all_zip_txt = "\n".join(zf.read(n).decode("utf-8", errors="ignore") for n in names)
        for forbidden in (
            "WIDE_HOLDOUT_LEAK_901",
            "WIDE_EMPTY_SPLIT_902",
            "WIDE_UNKNOWN_SPLIT_903",
            "NESTED_HOLDOUT_904",
            "NESTED_STAGE2B_905",
            "CRED_FILE_SECRET_906",
            "CEA_SENTINEL_907",
            "REPORT_SENTINEL_908",
            "GOV_SENTINEL_909",
            "DOCX_SENTINEL_910",
            "STALE_HTML_SENTINEL_911",
            "STREAM_HOLDOUT_LEAK_912",
            "STREAMSECRET999999",
            "SECRETTOKEN1234567890abcdef",
            "RAW_CSV_HOLDOUT_SENTINEL_111",
            "999991",
            "999992",
            "777777",
        ):
            assert forbidden not in all_zip_txt, f"Sentinel leaked into sealed ZIP: {forbidden}"


def test_v448_review_hardening_statistical_and_parser_resilience(tmp_path: Path) -> None:
    # 1. Exact Binomial integer endpoints (n=7, k=5 MUST NOT be flagged!) & n>5000 exact=False
    lo_k, hi_k, _, _, is_ex = cd._binomial_expected_coverage_95_bounds(7, 0.95)
    assert lo_k == 5 and hi_k == 7 and is_ex is True
    _, _, _, _, is_ex_big = cd._binomial_expected_coverage_95_bounds(6000, 0.95)
    assert is_ex_big is False

    app_stat = tmp_path / "stat_app"
    (app_stat / "output").mkdir(parents=True)
    # 7 rows where 5 are in-band + skewed interval [2, 30] around median 6
    fit_lines = [
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
        "2010,s,m_bin,train,10,10,8,12",
        "2011,s,m_bin,train,10,10,8,12",
        "2012,s,m_bin,train,10,10,8,12",
        "2013,s,m_bin,train,10,10,8,12",
        "2014,s,m_bin,train,10,10,8,12",
        "2015,s,m_bin,train,20,10,8,12",
        "2016,s,m_bin,train,20,10,8,12",
        "2010,s,m_skew,train,25,6,2,30",  # inside skewed 95% CI -> |z| < 1.96
        "2011,s,m_skew,train,1,6,2,30",   # outside skewed 95% CI -> |z| > 1.96
        "2018,s,piv_m,pivotal_target,2,15,10,20",
        "2019,s,piv_m,pivotal_target,4,12,8,16",
    ]
    (app_stat / "output" / "calibration_fit.csv").write_text("\n".join(fit_lines) + "\n", encoding="utf-8")
    smap, fsum = cd._load_fit_series(app_stat, allow_holdout=False)
    by_m = {r["metric"]: r for r in fsum}
    assert by_m["m_bin"]["n_in_band"] == 5 and by_m["m_bin"]["n_cov_eval"] == 7
    assert by_m["m_bin"]["cov_flagged"] is False  # exact endpoint!
    skew_pts = smap["train|m_skew|s"]["points"]
    assert abs(skew_pts[0]["z_resid"]) < 1.96 and skew_pts[0]["out_of_band"] is False
    assert abs(skew_pts[1]["z_resid"]) > 1.96 and skew_pts[1]["out_of_band"] is True

    # Multi-period pivotal targets preserved AND unknown pass status never claims "Within reported benchmark interval."
    cal_bm = {"benchmark_replay": [{"name": "bm_nopass", "observed": 2.0, "modeled": 15.0}]}
    (app_stat / "output" / "calibration.json").write_text(json.dumps(cal_bm), encoding="utf-8")
    bms = cd._extract_benchmarks(cal_bm, series_map=smap)
    assert sum(1 for b in bms if b["role"] == "pivotal_target") == 2
    pl_stat = cd.extract_workspace_payload(app_stat)
    bm_tens = [t for t in pl_stat["tensions"] if t["item"] == "bm_nopass"]
    assert bm_tens and "Within reported benchmark interval" not in bm_tens[0]["note"]

    # 2. Weighted posterior CSV ([0, 10, 20, 30] with weights [0.99, 0.005, 0.003, 0.002]) -> median 0.0
    w_csv = app_stat / "output" / "posterior_draws_w.csv"
    w_csv.write_text("p_w,weight\n0,0.99\n10,0.005\n20,0.003\n30,0.002\n", encoding="utf-8")
    w_samp = cd._load_draws_csv_sample(w_csv, allow_holdout=False)
    assert w_samp is not None and w_samp["weighted"] is True
    assert w_samp["column_stats"]["p_w"]["post_median"] == pytest.approx(0.0, abs=1e-9)

    # 3. 10,000-row 2-chain CSV: BOTH chains represented, n_total == 10000, positive SD
    big_csv = app_stat / "output" / "posterior_draws_big.csv"
    lines_big = ["theta,chain"] + [f"1.0,0" for _ in range(5000)] + [f"3.0,1" for _ in range(5000)]
    big_csv.write_text("\n".join(lines_big) + "\n", encoding="utf-8")
    b_samp = cd._load_draws_csv_sample(big_csv, allow_holdout=False)
    assert b_samp is not None and b_samp["n_total"] == 10000
    assert set(b_samp["chain"]) == {0, 1}
    assert b_samp["column_stats"]["theta"]["post_sd"] > 0.5

    # 4. Small-scale parameter draws [1e-8, 2e-8, 3e-8, 4e-8] preserve significant digits
    tiny_csv = app_stat / "output" / "posterior_draws_tiny.csv"
    tiny_csv.write_text("eps\n1e-8\n2e-8\n3e-8\n4e-8\n", encoding="utf-8")
    t_samp = cd._load_draws_csv_sample(tiny_csv, allow_holdout=False)
    assert t_samp is not None and t_samp["column_stats"]["eps"]["post_median"] > 0.0

    # 5. Partial H1-only sidecar + calibration.json (hyp_1, hyp_2): merges H1 + hyp_2 without H1/hyp_1 dup
    app_merge = tmp_path / "merge_app"
    (app_merge / "output").mkdir(parents=True)
    (app_merge / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({
            "schema": 1,
            "hypotheses": {
                "H1": {
                    "sampler": "waste_free_smc_mcmc",
                    "degenerate": True,
                    "stopped_reason": "zero_mass",
                    "rhat_max": 999.0,
                    "rhat_max_inf": True,
                    "parameters": {"a": {"post_median": 1e-8, "rhat": 999.0, "rhat_inf": True}},
                },
                "holdout_leak": {
                    "sampler": "amis_imis",
                    "parameters": {"secret_p": {"post_median": 42.0}},
                },
            },
        }),
        encoding="utf-8",
    )
    (app_merge / "output" / "calibration.json").write_text(
        json.dumps({
            "hypotheses": {"hyp_1": {"ess": 500}, "hyp_2": {"ess": 300}},
            "fitted_parameters": {"hyp_1": {"a": 1.0}, "hyp_2": {"a": 2.0}},
            "ensemble_stacking": {"weights": {"hyp_1": 0.7, "hyp_2": 0.3}},
        }),
        encoding="utf-8",
    )
    p_m = cd._extract_posterior_diagnostics(app_merge, json.loads((app_merge / "output" / "calibration.json").read_text()), allow_holdout=False)
    assert set(p_m["hypotheses"].keys()) == {"H1", "hyp_2"}  # merged, no hyp_1 dup, holdout_leak excluded!
    assert p_m["hypotheses"]["H1"]["stacking_weight"] == pytest.approx(0.7)
    assert p_m["hypotheses"]["H1"]["degenerate"] is True
    assert p_m["hypotheses"]["H1"]["rhat_max_inf"] is True
    assert p_m["hypotheses"]["H1"]["parameters"][0]["post_median"] == pytest.approx(1e-8)
    assert p_m["total_flags"] >= 2  # degenerate + inf R-hat

    # 6. Malformed sidecar & calibration.json NEVER crash dashboard or suppress residual brief
    app_bad = tmp_path / "bad_app"
    (app_bad / "output").mkdir(parents=True)
    (app_bad / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2020,all,cases,train,100,40,30,50\n",
        encoding="utf-8",
    )
    (app_bad / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"hypotheses": {"H1": {"parameters": {"x": {"post_median": 1.0}}, "draws": {"n": "300", "columns": ["x"]}}}}),
        encoding="utf-8",
    )
    (app_bad / "output" / "calibration.json").write_text(
        json.dumps({"hypotheses": {"H1": "string_meta"}, "ensemble_stacking": {"weights": [0.5, 0.5]}}),
        encoding="utf-8",
    )
    pl_bad = cd.extract_workspace_payload(app_bad)
    assert pl_bad["posterior"]["present"] is True
    orch = object.__new__(V3Orchestrator)
    orch.app_dir = app_bad
    orch.log_dir = None
    orch._repair_progress_log = [{"loop": "stage2a_cal", "iter": 1, "action": "continue", "reason": "ok", "score": {"n_hard": 1}}]
    brief_bad = orch._calibration_residual_brief()
    assert "hardest_pre_holdout_streams" in brief_bad and "prior_repair_rounds" in brief_bad


def test_v448_review_hardening_samplers_locks_and_digest(tmp_path: Path) -> None:
    import concurrent.futures
    import warnings
    from v3.holdout_seal import calibration_state_digest
    from v3.lib.calib import _is_ess_and_mcse_by_param
    from v3.lib.calib_samplers import _vehtari_raw_ess_chains

    # 1. Tail-ESS sign symmetry & raw-scale mean ESS
    rng = np.random.default_rng(77)
    skew_ch = np.exp(rng.normal(0.0, 0.8, size=(4, 100, 1)))
    t_pos, _, _ = _vehtari_tail_ess_chains(skew_ch)
    t_neg, _, _ = _vehtari_tail_ess_chains(-skew_ch)
    assert float(t_pos[0]) == pytest.approx(float(t_neg[0]), rel=1e-6)
    raw_ess = _vehtari_raw_ess_chains(skew_ch)
    assert float(raw_ess[0]) > 10.0

    # 2. Collapse-safe IS ESS & MCSE (complete 1-particle collapse -> ess<=1.05, nan MCSE; partial collapse -> bounded ESS & finite MCSE)
    X_col1 = np.array([[0.0], [10.0]])
    w_col1 = np.array([0.999, 0.001])
    g_ess1 = float(1.0 / np.sum(w_col1 ** 2))
    ess_d1, mcse_d1 = _is_ess_and_mcse_by_param(X_col1, w_col1, ["theta"], g_ess1)
    assert ess_d1["theta"] <= g_ess1 + 1e-6 and math.isnan(mcse_d1["theta"])

    X_col2 = np.array([[0.0], [5.0], [10.0]])
    w_col2 = np.array([0.85, 0.10, 0.05])
    g_ess2 = float(1.0 / np.sum(w_col2 ** 2))
    ess_d2, mcse_d2 = _is_ess_and_mcse_by_param(X_col2, w_col2, ["theta"], g_ess2)
    assert ess_d2["theta"] <= g_ess2 + 1e-6
    assert math.isfinite(mcse_d2["theta"]) and mcse_d2["theta"] > 0.0

    # 3. Partially non-finite chain flagged in _compute_chain_loglik_agreement
    ll_nf = rng.normal(-10.0, 1.0, size=(4, 20))
    ch_nf = rng.standard_normal((4, 20, 2))
    ll_nf[2, 5] = -np.inf
    ag_nf = _compute_chain_loglik_agreement(ll_nf, ch_nf, group_size=2, density_kind="surrogate_loglik")
    by_c = {r["chain"]: r for r in ag_nf}
    assert by_c[2]["n_invalid"] == 1 and by_c[2]["flagged"] is True
    assert by_c[0]["density_kind"] == "surrogate_loglik"

    # 4. Failed surrogate rerun overwrites stale healthy sidecar AND non-fatal symlink handling preserves posterior
    priors = [PriorSpec("a", "normal", 0.0, 1.0, lo=-4.0, hi=4.0)]
    diag_p = tmp_path / "out" / "posterior_diagnostics.json"
    write_posterior_diagnostics(diag_p, {"schema": 1, "label": "H1", "ess": 999.0, "degenerate": False, "parameters": {"a": {"post_median": 0.0}}}, label="H1")
    res_fail = surrogate_smc_calib(
        lambda th: np.full(len(th["a"]), -np.inf, dtype=float),
        priors,
        n_smc_anc=4,
        p_smc_steps=2,
        smc_max_evals=20,
        n_post=20,
        seed=1,
        diagnostics_out_path=diag_p,
        diagnostics_label="H1",
    )
    assert res_fail["degenerate"] is True
    overwritten = json.loads(diag_p.read_text(encoding="utf-8"))
    assert overwritten["hypotheses"]["H1"]["degenerate"] is True

    # Non-fatal sidecar failure inside sampler: returns valid posterior + records diagnostics_sidecar_error
    sym_parent = tmp_path / "sym_dir"
    sym_parent.symlink_to(tmp_path / "out")
    with pytest.raises(ValueError, match="symlink"):
        write_posterior_diagnostics(sym_parent / "x.json", {"label": "H1", "parameters": {}})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        res_ok = amis_imis(
            lambda th: -0.5 * np.asarray(th["a"]) ** 2,
            priors,
            n_init=80,
            n_steps=1,
            n_batch=40,
            n_post=40,
            seed=2,
            diagnostics_out_path=sym_parent / "blocked.json",
            diagnostics_label="H1",
        )
    assert not res_ok["degenerate"]
    assert "diagnostics_sidecar_error" in res_ok

    # 5. Concurrent sidecar writers preserve ALL hypotheses via fcntl.flock
    conc_p = tmp_path / "conc" / "posterior_diagnostics.json"
    def _w(lbl: str) -> None:
        write_posterior_diagnostics(conc_p, {"schema": 1, "label": lbl, "ess": 400.0, "parameters": {"a": {"post_median": 0.5}}}, label=lbl)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_w, ["H1", "H2", "H3", "H4"]))
    conc_doc = json.loads(conc_p.read_text(encoding="utf-8"))
    assert set(conc_doc["hypotheses"].keys()) == {"H1", "H2", "H3", "H4"}

    # 6. holdout_seal.calibration_state_digest includes ci50_low, ci50_high, and pit
    seal_app = tmp_path / "seal_dig"
    (seal_app / "output").mkdir(parents=True)
    (seal_app / "output" / "calibration.json").write_text(json.dumps({"ess": 500.0}), encoding="utf-8")
    fit_p = seal_app / "output" / "calibration_fit.csv"
    fit_p.write_text("period,stratum,metric,split,observed,modeled,ci_low,ci_high,ci50_low,ci50_high,pit\n2020,all,m,train,10,10,8,12,9,11,0.5\n", encoding="utf-8")
    d1 = calibration_state_digest(seal_app)
    fit_p.write_text("period,stratum,metric,split,observed,modeled,ci_low,ci_high,ci50_low,ci50_high,pit\n2020,all,m,train,10,10,8,12,9,11,0.9\n", encoding="utf-8")
    d2 = calibration_state_digest(seal_app)
    assert d1 and d2 and d1 != d2


def test_v448_js_syntax_and_large_stream_no_stack_overflow(tmp_path: Path) -> None:
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")
    _, app_dir, log_dir = _build_rich_workspace(tmp_path, sealed=True)
    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir)
    html = cd.render_html_string({"sweep_name": "js_test", "generated_at": "now", "runs": [pl]}, live_mode=False)
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    assert m is not None
    js_path = tmp_path / "dash.js"
    js_path.write_text(m.group(1), encoding="utf-8")
    chk = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    # Extract chart helpers and run them on 40,000 points to verify ZERO call-stack overflow!
    harness = (
        "const document={addEventListener:()=>{},getElementById:()=>({style:{}}),querySelectorAll:()=>[]};\n"
        "const window={innerWidth:1200,innerHeight:800,location:{search:'',href:'http://127.0.0.1/'}};\n"
        + re.sub(r"\bresolveInitialDeepLink\(\);[\s\S]*$", "", m.group(1))
        + "\nconst bigPts = [];\n"
        "for(let i=0;i<40000;i++) bigPts.push({period:String(i),obs:i%50,stacked:(i%50)+1,ci_low:0,ci_high:60,out_of_band:(i%997===0)});\n"
        "const s1 = makeFitExplorerSVG({points:bigPts}, {showObs:true,showStacked:true,showH1:false,showH2:false,sqrtY:false,logY:false});\n"
        "const s2 = makePredVsObsSVG({points:bigPts}, {logY:false});\n"
        "const s3 = makeMiniChartSVG({points:bigPts});\n"
        "if(!s1.includes('<svg')||!s2.includes('<svg')||!s3.includes('<svg')) throw new Error('missing svg');\n"
        "console.log('OK40K', s1.length, s2.length, s3.length);\n"
    )
    h_path = tmp_path / "harness_40k.js"
    h_path.write_text(harness, encoding="utf-8")
    run40 = subprocess.run([node_bin, str(h_path)], capture_output=True, text=True, timeout=15)
    assert run40.returncode == 0 and "OK40K" in run40.stdout, run40.stderr
