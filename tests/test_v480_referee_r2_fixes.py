"""v4.8.0 tests: Round-2 Referee fixes (A1 README honesty, A2 study-wide fork bypass removal, A4 uncapped critics,
A5 host-independent locked holdout scoring & claim caveat, A6 independent multi-seed tempered_smc_amis & chain warning,
A7 per-claim brief confidence tier binding, and A9 participant-safety ethics gate)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from v3 import __version__ as V3_VERSION
from v3 import claim_review
from v3._verifier.calibration import _audit_frozen_draws_split_rhat, _audit_holdout_streams
from v3._verifier.policy import check_publication_brief_honesty
from v3.lib.calib import PriorSpec, tempered_smc_amis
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
    (out / "pre_unlock_holdout_predictions.csv").write_text(
        "metric,stratum,period,modeled\n"
        "cases,all,2021,100.0\n"
        "cases,all,2022,100.0\n",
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
        "v3/lib/calib.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/policy.py",
        "v3/prompts/templates.py",
        "v3/orchestrator.py",
    ):
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel, feature_version=(3, 10))
