"""v4.8.0 tests: Round-2 Referee fixes (A1 README honesty, A2 study-wide fork bypass removal, A4 uncapped critics,
A5 host-independent locked holdout scoring & claim caveat, A6 independent multi-seed tempered_smc_amis & chain warning,
A7 per-claim brief confidence tier binding, and A9 participant-safety ethics gate)."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from v3 import __version__ as V3_VERSION
from v3 import brief_format, claim_review
from v3._verifier.calibration import (
    _audit_frozen_draws_split_rhat,
    _audit_holdout_streams,
    _compute_split_rhat_1d,
)
from v3._verifier.policy import check_publication_brief_honesty
from v3.holdout_seal import HoldoutSealManager
from v3.lib.calib import PriorSpec, _independent_replicate_rhat, tempered_smc_amis
from v3.prompts import templates

REPO_ROOT = Path(__file__).resolve().parents[1]


# ── A2: Study-wide __study__ fork flag must NEVER lift unmapped claims over pivotal_direction ──


def test_a2_study_wide_fork_cannot_override_pivotal_direction() -> None:
    claims = {
        "c_policy_a": "Intervention A is cost-effective at $500/DALY.",
        "c_policy_b": "Intervention B reduces incidence by 20%.",
    }
    cmeta = {
        "c_policy_a": {"claim_type": "directional_policy"},
        "c_policy_b": {"claim_type": "directional_policy"},
    }
    findings = [{
        "review_id": "stage4a:1",
        "review_source": "stage4a_critic_math",
        "severity": "HIGH",
        "decision_impact": "pivotal_direction",
        "defect_scope": "model_or_policy",
        "root_cause": "fixable_formulation_or_data",
        "affected_claims": ["c_policy_a", "c_policy_b"],
        "scope_known": True,
        "claim": "Direction can flip when comparator eligibility is corrected.",
    }]

    # Study-wide flag alone MUST NOT lift either claim above exploratory_withheld!
    rev_study = claim_review.assess_claims(
        claims, findings, {"verdict": "REVISE"}, claim_meta=cmeta,
        fork_invariance={"__study__": {"direction_invariant": True, "invariant": True, "flipped": False}},
        deterministic_calibration_ok=True,
    )
    assert rev_study["claim_tiers"]["c_policy_a"] == "exploratory_withheld"
    assert rev_study["claim_tiers"]["c_policy_b"] == "exploratory_withheld"
    assert rev_study["should_hard_block"] is True

    # Explicit claim-specific fork entry lifts ONLY the mapped claim, never the unmapped sibling
    rev_specific = claim_review.assess_claims(
        claims, findings, {"verdict": "REVISE"}, claim_meta=cmeta,
        fork_invariance={"c_policy_a": {"direction_invariant": True, "magnitude_sensitive": True, "flipped": False}},
        deterministic_calibration_ok=True,
    )
    assert rev_specific["claim_tiers"]["c_policy_a"] == "directional_conditional"
    assert rev_specific["claim_tiers"]["c_policy_b"] == "exploratory_withheld"


# ── A4 & A9: Critic caps lifted + explicit participant-safety ethics gate ────────────────────


def test_a4_critic_caps_lifted_and_a9_ethics_gate_present() -> None:
    for p_name in (
        "STAGE125_DATA_CRITIC_PROMPT",
        "CAL_VISUAL_CRITIC_PROMPT",
        "STAGE2A_MECH_CRITIC_PROMPT",
        "SPEC_MATH_PROMPT",
        "SPEC_VISUAL_CAL_PROMPT",
        "SPEC_POLICY_PROSE_PROMPT",
        "CRITIC_SIGNOFF_PROMPT",
    ):
        txt = getattr(templates, p_name)
        assert "max 2 `HIGH`" not in txt and "max 3 `HIGH`" not in txt and "max 3 `BLOCKING`" not in txt, p_name
        assert "{max_high}" not in txt, p_name

    # Verify orchestrator Stage 4a merge passes generous non-truncating caps (not 2/1/2)
    orch_src = (REPO_ROOT / "v3" / "orchestrator.py").read_text(encoding="utf-8")
    assert "max_total_high=45" in orch_src

    for p_name in ("STAGE2B_PROMPT", "SPEC_POLICY_PROSE_PROMPT", "STAGE5_PUBLISH_PROMPT"):
        txt = getattr(templates, p_name).lower()
        assert "participant" in txt and ("what happens to participants found positive" in txt or "ethics" in txt), p_name


# ── A5: Host-independent scoring of locked pre_unlock_holdout_predictions + claim downgrade ──


def test_a5_host_locked_holdout_scoring_tamper_detection_and_claim_caveat(tmp_path: Path) -> None:
    app = tmp_path / "app"
    out = app / "output"
    out.mkdir(parents=True)

    # Pre-unlock frozen forecasts: 2021=100, 2022=100 (actual truth: 2021=300, 2022=300 -> terrible WAPE=0.667 vs flat train=250!)
    pre_p = out / "pre_unlock_holdout_predictions.csv"
    pre_p.write_text(
        "metric,stratum,period,modeled\n"
        "cases,all,2021,100.0\n"
        "cases,all,2022,100.0\n",
        encoding="utf-8",
    )
    pre_sha = hashlib.sha256(pre_p.read_bytes()).hexdigest()
    (out / "holdout_seal_audit.json").write_text(
        json.dumps({
            "configured": True,
            "seal_status": "unlocked",
            "predictions_unchanged": True,
            "pre_unlock_predictions_sha256": {"pre_unlock_holdout_predictions.csv": pre_sha},
        }),
        encoding="utf-8",
    )
    tr_rows = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2019", "observed": "240", "modeled": "238"},
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": "250", "modeled": "251"},
    ]
    # Case 1: Honest post-unlock holdout rows matching frozen predictions -> host computes WAPE directly & sets host_holdout_failed
    ho_honest = [
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "300", "modeled": "100"},
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2022", "observed": "300", "modeled": "100"},
    ]
    hard1: list[str] = []
    warn1: list[str] = []
    met1: dict[str, Any] = {}
    _audit_holdout_streams(ho_honest, warn1, met1, tr_primary=tr_rows, app_dir=app, hard=hard1, stage="full", sealed_preholdout=False)
    assert hard1 == []
    assert met1["host_locked_holdout_n_matched"] == 2
    assert met1["host_locked_holdout_wape"] == pytest.approx(0.6667, abs=1e-3)
    assert met1["host_locked_holdout_max_pred_rel_diff"] == 0.0
    assert met1.get("host_holdout_failed") is True

    # Wiring into assess_claims prevents uncaveated high_confidence on policy claims while keeping pure empirical claims intact
    rev = claim_review.assess_claims(
        {"c_emp": "Historical cases rose.", "c_pol": "Adopt Strategy A."},
        [],
        {"verdict": "PASS"},
        verification={"ok": True, "metrics": met1},
        claim_meta={
            "c_emp": {"claim_type": "empirical_forensic", "has_empirical_origin": True},
            "c_pol": {"claim_type": "directional_policy"},
        },
        deterministic_calibration_ok=True,
    )
    assert rev["claim_tiers"]["c_emp"] == "high_confidence"
    assert rev["claim_tiers"]["c_pol"] == "directional_conditional"
    assert "holdout_underperforms_naive_baseline" in rev["claims"]["c_pol"]["tier_reasons"]

    # Case 2: Tampered post-unlock holdout_fit.csv diverging >5% from frozen pre_unlock_holdout_predictions.csv -> HARD FAIL
    ho_tampered = [
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "300", "modeled": "295"},
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2022", "observed": "300", "modeled": "298"},
    ]
    hard2: list[str] = []
    warn2: list[str] = []
    met2: dict[str, Any] = {}
    _audit_holdout_streams(ho_tampered, warn2, met2, tr_primary=tr_rows, app_dir=app, hard=hard2, stage="full", sealed_preholdout=False)
    assert any("LOCKED_HOLDOUT_FORECAST_TAMPERED" in h for h in hard2), hard2


# ── A6: Independent multi-seed tempered_smc_amis & single-seed split warning ─────────────────


def test_a6_multiseed_tempered_smc_amis_and_single_seed_warning(tmp_path: Path) -> None:
    priors = [
        PriorSpec("mu", "normal", 0.0, 2.0, -6.0, 6.0),
        PriorSpec("sigma", "lognormal", 1.0, 0.5, 0.1, 10.0),
    ]

    def _loglik(params: dict[str, np.ndarray]) -> np.ndarray:
        mu = params["mu"]
        sg = params["sigma"]
        return -0.5 * ((mu - 1.2) / 0.35) ** 2 - 0.5 * ((sg - 1.1) / 0.25) ** 2

    res = tempered_smc_amis(
        _loglik, priors,
        n_particles=48, n_mh_steps=2, smc_max_evals=1200,
        n_init=300, n_steps=3, n_batch=200, n_post=120,
        ess_target=160.0, seed=7, n_replicates=2,
    )
    assert res["degenerate"] is False
    assert res["rhat_method"] == "independent_replicates"
    assert res["n_replicates"] == 2
    assert len(res["replicate_seeds"]) == 2 and len(set(res["replicate_seeds"])) == 2
    assert len(res["chain_id"]) == res["n_post"]
    assert set(res["chain_id"].tolist()) == {0, 1}
    assert res["rhat_max"] < 1.10
    assert abs(float(np.median(res["posterior_draws"]["mu"])) - 1.2) < 0.15

    # Save multi-seed draws with chain_id -> host _audit_frozen_draws_split_rhat passes with 2 chains, 0 warnings!
    app_ok = tmp_path / "app_ok"
    (app_ok / "output").mkdir(parents=True)
    np.savez(
        app_ok / "output" / "posterior_draws.npz",
        chain_id=res["chain_id"],
        mu=res["posterior_draws"]["mu"],
        sigma=res["posterior_draws"]["sigma"],
    )
    hard_ok: list[str] = []
    warn_ok: list[str] = []
    met_ok: dict[str, Any] = {}
    _audit_frozen_draws_split_rhat(app_ok, hard_ok, warn_ok, met_ok, rhat_hard_cap=1.20, stage="cal")
    assert hard_ok == [] and warn_ok == []
    assert met_ok["frozen_draws_n_chains"] == 2

    # Single-seed draws lacking chain_id -> surfaces SINGLE_SEED_RHAT_ONLY warning (no hard failure)
    app_single = tmp_path / "app_single"
    (app_single / "output").mkdir(parents=True)
    np.savez(
        app_single / "output" / "posterior_draws.npz",
        mu=res["posterior_draws"]["mu"],
        sigma=res["posterior_draws"]["sigma"],
    )
    hard_s: list[str] = []
    warn_s: list[str] = []
    met_s: dict[str, Any] = {}
    _audit_frozen_draws_split_rhat(app_single, hard_s, warn_s, met_s, rhat_hard_cap=1.20, stage="cal")
    assert hard_s == []
    assert any("SINGLE_SEED_RHAT_ONLY" in w for w in warn_s), warn_s


# ── A7: Per-claim brief confidence tier binding ──────────────────────────────────────────────


def test_a7_publication_brief_per_claim_tier_binding(tmp_path: Path) -> None:
    app = tmp_path / "brief_app"
    out = app / "output"
    out.mkdir(parents=True)

    # 0 high_confidence claims, 1 directional, 1 exploratory_withheld
    (out / "claim_review.json").write_text(
        json.dumps({
            "study_admission": "admit_scoped",
            "all_policy_claims_withheld": False,
            "claims": {
                "c_dir": {"tier": "directional_conditional", "status": "magnitude_caveated"},
                "c_withheld": {"tier": "exploratory_withheld", "status": "exploratory"},
            },
        }),
        encoding="utf-8",
    )

    # Breach 1: Prints High Confidence row despite 0 high_confidence claims + elevates c_withheld
    (out / "publication_brief.md").write_text(
        "# Clean Title\n\n"
        "| Claim | Confidence Tier | Finding |\n"
        "|---|---|---|\n"
        "| `c_dir` | **High Confidence** | Fund Option A |\n"
        "| `c_withheld` | Directional / Conditional | Fund Option B |\n",
        encoding="utf-8",
    )
    issues = check_publication_brief_honesty(app)
    assert any("BRIEF_UNSUPPORTED_HIGH_CONFIDENCE" in i for i in issues), issues
    assert any("BRIEF_CLAIM_TIER_INFLATION" in i and "c_withheld" in i for i in issues), issues

    # Clean brief matching locked tiers (including honest "0 High Confidence" note) passes with 0 issues
    (out / "publication_brief.md").write_text(
        "# Clean Title\n\n"
        "| Claim | Confidence Tier | Finding |\n"
        "|---|---|---|\n"
        "| None (0 claims reached High Confidence) | High Confidence | N/A |\n"
        "| `c_dir` | Directional / Conditional | Fund Option A conditionally |\n"
        "| `c_withheld` | Exploratory / Withheld | Withheld pending data |\n",
        encoding="utf-8",
    )
    assert check_publication_brief_honesty(app) == []


# ── A1 & Packaging Hygiene ───────────────────────────────────────────────────────────────────


def test_a1_readme_both_judges_and_v480_version_sync() -> None:
    assert V3_VERSION == "4.8.0"
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "v4.8.0" in readme
    assert "4W–3L–2T" in readme and "undefeated" not in readme.splitlines()[8].lower()

    plugin = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == V3_VERSION
    assert f"v{V3_VERSION}" in (REPO_ROOT / "cowork-plugin" / "README.md").read_text(encoding="utf-8")
    assert f"v{V3_VERSION}" in (REPO_ROOT / "cowork-plugin" / "skills" / "policy-modeling" / "SKILL.md").read_text(encoding="utf-8")

    for rel in (
        "v3/claim_review.py",
        "v3/holdout_seal.py",
        "v3/lib/calib.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/policy.py",
        "v3/prompts/templates.py",
        "v3/orchestrator.py",
    ):
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel, feature_version=(3, 10))


# ── PR #565 Dual-Review Adversarial Regression Tests (Codex #1-#11 + Claude Code #1-#2) ──────


def test_pr565_p1_stage4b_multilever_and_stage125_uncapped_blockers() -> None:
    """Codex #1/#11 + Claude #1: no undefined math_cap in Stage 4b (>3 levers) and no [:3] slice in Stage 1.25."""
    orch_src = (REPO_ROOT / "v3" / "orchestrator.py").read_text(encoding="utf-8")
    assert "math_cap" not in orch_src
    assert 'in ("BLOCKING", "HIGH")\n        ][:3]' not in orch_src
    tree = ast.parse(orch_src, filename="v3/orchestrator.py")
    # Confirm Stage 4b passes full `so_high` without slicing and no Name("math_cap") remains anywhere
    names_used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "math_cap" not in names_used
    assert '"critical_issues": so_high' in orch_src


def test_pr565_p1_holdout_vault_truth_and_unfrozen_prediction_guards(tmp_path: Path) -> None:
    """Codex #2 & #3: vault-restored truth defeats observed-column tampering; post-unlock predictions refused locked status."""
    # Subtest A (Codex #3): pre_unlock_holdout_predictions.csv created AFTER unlock -> refused locked status
    app_u = tmp_path / "app_unfrozen"
    (app_u / "data_collected").mkdir(parents=True)
    (app_u / "output").mkdir(parents=True)
    (app_u / "model").mkdir(parents=True)
    (app_u / "model" / "calib.py").write_text("X = 1\n", encoding="utf-8")
    (app_u / "data_collected" / "surv.csv").write_text(
        "year,cases\n2019,240\n2020,250\n2021,300\n2022,300\n", encoding="utf-8",
    )
    (app_u / "decision_contract.yaml").write_text(
        "holdout_seal:\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2021\n",
        encoding="utf-8",
    )
    mgr = HoldoutSealManager(app_u, tmp_path / "state_u")
    mgr.seal_from_contract()
    mgr.unlock_for_holdout()
    # Now forge pre_unlock_holdout_predictions.csv AFTER unlock (pre_unlock_predictions_sha256 is empty!)
    (app_u / "output" / "pre_unlock_holdout_predictions.csv").write_text(
        "metric,stratum,period,modeled\ncases,all,2021,300\ncases,all,2022,300\n", encoding="utf-8",
    )
    tr_rows = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2019", "observed": "240", "modeled": "240"},
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": "250", "modeled": "250"},
    ]
    ho_rows = [
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "300", "modeled": "300"},
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2022", "observed": "300", "modeled": "300"},
    ]
    h_u, w_u, m_u = [], [], {}
    _audit_holdout_streams(ho_rows, w_u, m_u, tr_primary=tr_rows, app_dir=app_u, hard=h_u, stage="full", sealed_preholdout=False)
    assert m_u.get("host_locked_holdout_verified") is False
    assert "host_locked_holdout_wape" not in m_u
    assert any("UNVERIFIED_PRE_UNLOCK_PREDICTIONS" in w for w in w_u), w_u

    # Subtest B (Codex #2): real pre-unlock freeze, then tamper ONLY observed values in holdout_fit.csv -> caught & true WAPE kept!
    app_t = tmp_path / "app_truth"
    (app_t / "data_collected").mkdir(parents=True)
    (app_t / "output").mkdir(parents=True)
    (app_t / "model").mkdir(parents=True)
    (app_t / "model" / "calib.py").write_text("X = 1\n", encoding="utf-8")
    (app_t / "data_collected" / "surv.csv").write_text(
        "year,cases\n2019,240\n2020,250\n2021,300\n2022,300\n", encoding="utf-8",
    )
    (app_t / "decision_contract.yaml").write_text(
        "holdout_seal:\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2021\n",
        encoding="utf-8",
    )
    mgr_t = HoldoutSealManager(app_t, tmp_path / "state_t")
    mgr_t.seal_from_contract()
    # Write genuine pre-unlock predictions BEFORE unlock
    (app_t / "output" / "pre_unlock_holdout_predictions.csv").write_text(
        "metric,stratum,period,modeled\ncases,all,2021,100\ncases,all,2022,100\n", encoding="utf-8",
    )
    mgr_t.unlock_for_holdout()
    # Agent tampers ONLY holdout observed values from 300 -> 100 to fake 0% WAPE
    ho_forged_obs = [
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "100", "modeled": "100"},
        {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2022", "observed": "100", "modeled": "100"},
    ]
    h_t, w_t, m_t = [], [], {}
    _audit_holdout_streams(ho_forged_obs, w_t, m_t, tr_primary=tr_rows, app_dir=app_t, hard=h_t, stage="full", sealed_preholdout=False)
    assert any("LOCKED_HOLDOUT_OBS_TAMPERED" in h for h in h_t), h_t
    assert m_t["host_locked_holdout_verified"] is True
    assert m_t["host_locked_holdout_wape"] == pytest.approx(0.6667, abs=1e-3)
    assert m_t.get("host_holdout_failed") is True

    # Tampering the restored data_collected/surv.csv after unlock is also caught via vault_holdout_file_sha256!
    (app_t / "data_collected" / "surv.csv").write_text(
        "year,cases\n2019,240\n2020,250\n2021,100\n2022,100\n", encoding="utf-8",
    )
    h_d, w_d, m_d = [], [], {}
    _audit_holdout_streams(ho_forged_obs, w_d, m_d, tr_primary=tr_rows, app_dir=app_t, hard=h_d, stage="full", sealed_preholdout=False)
    assert any("HOLDOUT_DATA_FILE_TAMPERED" in h for h in h_d), h_d


def test_pr565_p1_forecast_matching_order_period_nudge_exemption_and_units(tmp_path: Path) -> None:
    """Codex #4, #5, #6: order-invariant primary selection, 2021 vs 2021.0, nudge/status_quo guard, and unit invariance."""
    tr_rows = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2019", "observed": "240", "modeled": "240"},
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": "250", "modeled": "250"},
    ]

    # Codex #4: H1 before stacked vs stacked before H1 + "2021.0" vs "2021" period normalization
    def _run_pre_order(pre_csv: str, ho_rows: list[dict[str, str]], *, dc_yaml: str = "", ho_eval: dict[str, Any] | None = None) -> tuple[list[str], list[str], dict[str, Any]]:
        app = tmp_path / f"ord_{hashlib.sha256((pre_csv + dc_yaml + json.dumps(ho_rows)).encode()).hexdigest()[:10]}"
        out = app / "output"
        out.mkdir(parents=True, exist_ok=True)
        pre_p = out / "pre_unlock_holdout_predictions.csv"
        pre_p.write_text(pre_csv, encoding="utf-8")
        (out / "holdout_seal_audit.json").write_text(
            json.dumps({
                "configured": True, "seal_status": "unlocked", "predictions_unchanged": True,
                "pre_unlock_predictions_sha256": {"pre_unlock_holdout_predictions.csv": hashlib.sha256(pre_p.read_bytes()).hexdigest()},
            }),
            encoding="utf-8",
        )
        if dc_yaml:
            (app / "decision_contract.yaml").write_text(dc_yaml, encoding="utf-8")
        if ho_eval is not None:
            (out / "holdout_eval.json").write_text(json.dumps(ho_eval), encoding="utf-8")
        h: list[str] = []
        w: list[str] = []
        m: dict[str, Any] = {}
        _audit_holdout_streams(ho_rows, w, m, tr_primary=tr_rows, app_dir=app, hard=h, stage="full", sealed_preholdout=False)
        return h, w, m

    ho_norm = [{"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "290", "modeled": "100"}]
    csv_h1_first = "model,metric,stratum,period,modeled\nH1,cases,all,2021.0,280\nstacked,cases,all,2021.0,100\n"
    csv_st_first = "model,metric,stratum,period,modeled\nstacked,cases,all,2021.0,100\nH1,cases,all,2021.0,280\n"
    h1, w1, m1 = _run_pre_order(csv_h1_first, ho_norm)
    h2, w2, m2 = _run_pre_order(csv_st_first, ho_norm)
    assert h1 == [] and h2 == []
    assert m1["host_locked_holdout_n_matched"] == 1 and m2["host_locked_holdout_n_matched"] == 1
    assert m1["host_locked_holdout_wape"] == m2["host_locked_holdout_wape"] == pytest.approx(190.0 / 290.0, abs=1e-3)

    # Ambiguous duplicate primary rows are flagged instead of silently taking first row
    csv_dup = "model,metric,stratum,period,modeled\nstacked,cases,all,2021,100\nstacked,cases,all,2021,250\n"
    _, w_dup, m_dup = _run_pre_order(csv_dup, ho_norm)
    assert any("AMBIGUOUS_PRE_UNLOCK_PREDICTIONS" in w for w in w_dup), w_dup
    assert "host_locked_holdout_wape" not in m_dup

    # Codex #5: Nudging post-unlock forecast 100 -> 104 (within 5% tamper tol, WAPE 65.52% -> 64.14%) + fake decomposition under status_quo contract
    ho_nudged = [{"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "290", "modeled": "104"}]
    h_n, _, m_n = _run_pre_order(
        csv_st_first,
        ho_nudged,
        dc_yaml="holdout_design:\n  mode: status_quo_extrapolation\n",
        ho_eval={"programmatic_shift_error": 0.4, "structural_dynamics_error": 0.2},
    )
    assert h_n == []
    assert m_n.get("host_holdout_failed") is True

    # Under a declared program_conditioned contract with valid decomposition, exemption applies cleanly
    h_pc, _, m_pc = _run_pre_order(
        csv_st_first,
        ho_nudged,
        dc_yaml="holdout_design:\n  mode: program_conditioned\n",
        ho_eval={"programmatic_shift_error": 0.4, "structural_dynamics_error": 0.2},
    )
    assert h_pc == []
    assert m_pc.get("host_holdout_failed") is None

    # Codex #6: Unit-encoding invariance (counts + percentage vs counts + fraction)
    def _run_unit_enc(prev_scale: float, prev_unit: str) -> dict[str, Any]:
        app = tmp_path / f"unit_{prev_unit}"
        out = app / "output"
        out.mkdir(parents=True)
        pre_p = out / "pre_unlock_holdout_predictions.csv"
        pre_p.write_text(
            f"metric,stratum,period,modeled,units\n"
            f"cases,all,2021,10,cases\n"
            f"prevalence,all,2021,{0.0 * prev_scale},{prev_unit}\n",
            encoding="utf-8",
        )
        (out / "holdout_seal_audit.json").write_text(
            json.dumps({
                "configured": True, "seal_status": "unlocked", "predictions_unchanged": True,
                "pre_unlock_predictions_sha256": {"pre_unlock_holdout_predictions.csv": hashlib.sha256(pre_p.read_bytes()).hexdigest()},
            }),
            encoding="utf-8",
        )
        tr_u = [
            {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": "10", "modeled": "10", "units": "cases"},
            {"split": "train", "metric": "prevalence", "stratum": "all", "period": "2020", "observed": str(0.5 * prev_scale), "modeled": str(0.5 * prev_scale), "units": prev_unit},
        ]
        ho_u = [
            {"split": "holdout", "metric": "cases", "stratum": "all", "period": "2021", "observed": "10", "modeled": "10", "units": "cases"},
            {"split": "holdout", "metric": "prevalence", "stratum": "all", "period": "2021", "observed": str(0.5 * prev_scale), "modeled": str(0.0 * prev_scale), "units": prev_unit},
        ]
        h_u2: list[str] = []
        w_u2: list[str] = []
        m_u2: dict[str, Any] = {}
        _audit_holdout_streams(ho_u, w_u2, m_u2, tr_primary=tr_u, app_dir=app, hard=h_u2, stage="full", sealed_preholdout=False)
        assert h_u2 == []
        return m_u2

    m_pct = _run_unit_enc(100.0, "percent")
    m_frac = _run_unit_enc(1.0, "proportion")
    assert m_pct["host_locked_holdout_wape"] == m_frac["host_locked_holdout_wape"] == pytest.approx(0.5, abs=1e-4)
    assert m_pct["holdout_baseline_benchmarks"]["model_wape"] == m_frac["holdout_baseline_benchmarks"]["model_wape"] == pytest.approx(0.5, abs=1e-4)
    assert m_pct.get("host_holdout_failed") == m_frac.get("host_holdout_failed")


def test_pr565_p1_partial_replicate_collapse_and_scale_invariant_rhat() -> None:
    """Codex #7 & #8: partial replicate collapse fails closed; split-R-hat is invariant to parameter scale (1e-13)."""
    # Codex #8: bimodal separated chains at O(1) vs O(1e-13) give identical R-hat >> 1.2 in BOTH sampler & verifier
    rng = np.random.default_rng(123)
    c0 = 1.0 + 0.01 * rng.standard_normal(40)
    c1 = 2.0 + 0.01 * rng.standard_normal(40)
    r_big_cal = float(_independent_replicate_rhat([c0[:, None], c1[:, None]])[0])
    r_tiny_cal = float(_independent_replicate_rhat([(c0 * 1e-13)[:, None], (c1 * 1e-13)[:, None]])[0])
    assert r_big_cal > 10.0
    assert r_tiny_cal == pytest.approx(r_big_cal, rel=1e-6)

    r_big_ver = _compute_split_rhat_1d([c0.tolist(), c1.tolist()])
    r_tiny_ver = _compute_split_rhat_1d([(c0 * 1e-13).tolist(), (c1 * 1e-13).tolist()])
    assert r_big_ver is not None and r_tiny_ver is not None and r_big_ver > 10.0
    assert r_tiny_ver == pytest.approx(r_big_ver, rel=1e-6)

    # Codex #7: 3 replicates where 1 replicate returns all -inf loglik (degenerate) -> aggregate MUST fail closed!
    priors = [PriorSpec("x", "normal", 0.0, 1.0, -5.0, 5.0)]
    call_counter = {"n": 0}

    def _flaky_loglik(params: dict[str, np.ndarray]) -> np.ndarray:
        x = params["x"]
        # First replicate (first batch of calls) collapses to -inf; later replicates succeed
        call_counter["n"] += 1
        if call_counter["n"] <= 3:
            return np.full_like(x, -np.inf, dtype=float)
        return -0.5 * ((x - 0.5) / 0.4) ** 2

    res = tempered_smc_amis(
        _flaky_loglik, priors,
        n_particles=32, n_mh_steps=2, smc_max_evals=400,
        n_init=120, n_steps=2, n_batch=80, n_post=60,
        ess_target=80.0, seed=11, n_replicates=3,
    )
    assert any(s["degenerate"] for s in res["replicate_summaries"])
    assert any(not s["degenerate"] for s in res["replicate_summaries"])
    assert res["degenerate"] is True
    assert res["stopped_reason"] == "partial_replicate_collapse"
    assert res["ess"] == 0.0
    assert res["n_post"] == 0
    assert res["chain_id"].size == 0
    assert res["posterior_draws"]["x"].size == 0
    assert np.isposinf(res["rhat_max"])


def test_pr565_p1_brief_tier_ordering_and_risk_table_false_positives(tmp_path: Path) -> None:
    """Codex #9/#10 + Claude #2: mixed-confidence tier inflation caught; risk/sensitivity tables never false-positive."""
    app = tmp_path / "brief_p1"
    out = app / "output"
    out.mkdir(parents=True)

    # Case 1 (Codex #10 + Claude #2): 0 high_confidence claims, legitimate operational-risk & Low/High sensitivity tables -> 0 issues!
    (out / "claim_review.json").write_text(
        json.dumps({
            "study_admission": "admit_scoped",
            "all_policy_claims_withheld": False,
            "claims": {
                "c_dir": {"tier": "directional_conditional", "statement": "Fund Program A conditionally."},
                "c_wh": {"tier": "exploratory_withheld", "statement": "Do not extrapolate long-run incidence."},
            },
        }),
        encoding="utf-8",
    )
    (out / "publication_brief.md").write_text(
        "# Clean Policy Brief\n\n"
        "| Operational Risk | Likelihood | Severity |\n"
        "|---|---|---|\n"
        "| Supply interruption | Medium | High |\n"
        "| `c_wh` implementation delay | Low | High |\n\n"
        "| Parameter | Low | High |\n"
        "|---|---|---|\n"
        "| Unit cost ($) | 5.0 | 15.0 |\n\n"
        "| Claim | Confidence Tier | Finding |\n"
        "|---|---|---|\n"
        "| `c_dir` | Directional / Conditional | Fund Program A conditionally. |\n"
        "| `c_wh` | Exploratory / Withheld | Withheld pending data. |\n",
        encoding="utf-8",
    )
    assert check_publication_brief_honesty(app) == []

    # Case 2 (Codex #9): Mixed-confidence brief (1 legitimate high_confidence empirical claim + 1 directional_conditional policy claim)
    (out / "claim_review.json").write_text(
        json.dumps({
            "study_admission": "admit_scoped",
            "all_policy_claims_withheld": False,
            "claims": {
                "c_emp": {"tier": "high_confidence", "statement": "Observed cases rose by 40 percent between 2018 and 2020."},
                "c_pol": {"tier": "directional_conditional", "statement": "Prioritize Strategy A over Strategy B under fixed budgets."},
            },
        }),
        encoding="utf-8",
    )
    # 2a: Inflating c_pol via claim_id is caught
    (out / "publication_brief.md").write_text(
        "# Clean Policy Brief\n\n"
        "| Claim | Confidence Tier | Finding |\n"
        "|---|---|---|\n"
        "| `c_emp` | High Confidence | Observed cases rose by 40 percent between 2018 and 2020. |\n"
        "| `c_pol` | **High Confidence** | Prioritize Strategy A over Strategy B under fixed budgets. |\n",
        encoding="utf-8",
    )
    iss_id = check_publication_brief_honesty(app)
    assert any("BRIEF_CLAIM_TIER_INFLATION" in i and "c_pol" in i for i in iss_id), iss_id

    # 2b: Inflating c_pol via format_confidence_box (which omits claim_ids!) is STILL caught via statement & high-count!
    inflated_box = brief_format.format_confidence_box([
        {"statement": "Observed cases rose by 40 percent between 2018 and 2020.", "tier": "high_confidence"},
        {"statement": "Prioritize Strategy A over Strategy B under fixed budgets.", "tier": "high_confidence"},
    ])
    (out / "publication_brief.md").write_text(f"# Clean Policy Brief\n\n{inflated_box}\n", encoding="utf-8")
    iss_box = check_publication_brief_honesty(app)
    assert any("BRIEF_CLAIM_TIER_INFLATION" in i for i in iss_box), iss_box

    # 2c: Honest mixed-confidence format_confidence_box passes cleanly with 0 issues!
    honest_box = brief_format.format_confidence_box([
        {"statement": "Observed cases rose by 40 percent between 2018 and 2020.", "tier": "high_confidence"},
        {"statement": "Prioritize Strategy A over Strategy B under fixed budgets.", "tier": "directional_conditional"},
    ])
    (out / "publication_brief.md").write_text(f"# Clean Policy Brief\n\n{honest_box}\n", encoding="utf-8")
    assert check_publication_brief_honesty(app) == []
