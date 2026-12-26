"""Regression suite for v5.1b persistence-skill gating across train, rolling, and holdout splits.

100% synthetic and domain-free (no private fixtures or domain names). Covers:
1. PolicyThresholds persistence_skill_min_wape / persistence_skill_tol validation, round-trip, & monotonic CLI parsing
2. Worse-than-persistence on non-flat train -> blocking TRAIN_FIT_FAIL ('train:persistence_skill') + Stage-2a repair trigger
3. Flat-series guard (persistence_wape < persistence_skill_min_wape) -> skipped cleanly unless threshold tightened
4. Honest independent OOS rolling worse than persistence -> unlocks with restricting OOS_ROLLING_FIT_RESTRICT -> EXPLORATORY
5. Retrospective / duplicate rolling worse than persistence -> blocks with ROLLING_FIT_FAIL ('rolling:persistence_skill')
6. Model beating persistence, tolerance margin boundary, multi-target scale-envelope, and holdout record-only behavior
7. Single-period (unstratified and stratified), zero-obs, and None/non-finite persistence_wape edge cases
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v5_phase2_host_runner import _build_valid_bundle
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict
from v3.host_runner import (
    HoldoutEvalConfig,
    Stage2aEvalConfig,
    evaluate_sealed_holdout_and_scenarios,
    evaluate_stage2a_bundle,
)
from v3.host_scoring import _gate_viols, score_predictions
from v3.schema import SchemaError
from v3.v5_cli import parse_policy_thresholds
from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState, _compute_rank_key


def _make_scaled_pred(obs_df: pd.DataFrame, *, scale: float, target: str = "y") -> pd.DataFrame:
    rows = []
    for _, row in obs_df.iterrows():
        base = float(row[target]) * scale
        for d in range(3):
            rec: dict[str, Any] = {"period": row["period"], "draw_id": d, "seed": 0, target: base}
            if "stratum" in obs_df.columns:
                rec["stratum"] = row["stratum"]
            rows.append(rec)
    return pd.DataFrame(rows)


def _add_distinct_rolling_fold(app_dir: Path) -> None:
    full_npz = dict(np.load(app_dir / "output" / "posterior_H1.npz"))
    rng = np.random.default_rng(31415)
    roll_npz = {
        k: (np.clip(v + rng.normal(0.0, 0.02, v.shape), 0.55, 1.45) if k == "rate" else v)
        for k, v in full_npz.items()
    }
    np.savez(app_dir / "output" / "posterior_H1_rolling.npz", **roll_npz)
    man_p = app_dir / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_rolling.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. PolicyThresholds Validation, Round-Trip & Monotonic CLI Tightening
# ---------------------------------------------------------------------------


def test_policy_thresholds_persistence_skill_validation_and_roundtrip() -> None:
    """PolicyThresholds validates persistence_skill_* (finite, >= 0, no bools), round-trips, and tightens via CLI."""
    defaults = PolicyThresholds()
    assert defaults.persistence_skill_min_wape == pytest.approx(0.05)
    assert defaults.persistence_skill_tol == pytest.approx(0.05)
    assert PolicyThresholds.from_dict(defaults.to_dict()) == defaults
    assert PolicyThresholds.from_dict({}) == defaults

    custom = PolicyThresholds.from_dict({"persistence_skill_min_wape": 0, "persistence_skill_tol": 0.02})
    assert custom.persistence_skill_min_wape == 0.0 and isinstance(custom.persistence_skill_min_wape, float)
    assert custom.persistence_skill_tol == pytest.approx(0.02)
    assert PolicyThresholds.from_dict(custom.to_dict()) == custom

    for field_name in ("persistence_skill_min_wape", "persistence_skill_tol"):
        for bad_val in (True, False, -0.01, float("nan"), float("inf"), float("-inf"), "0.05", None):
            with pytest.raises(ValueError):
                PolicyThresholds(**{field_name: bad_val})  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                PolicyThresholds.from_dict({field_name: bad_val})

    with pytest.raises(ValueError, match="Unknown"):
        PolicyThresholds.from_dict({"unknown_threshold": 0.1})
    with pytest.raises(ValueError, match="mapping"):
        PolicyThresholds.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    # Monotonic tightening-only bounds in v5_cli.parse_policy_thresholds
    tight = parse_policy_thresholds({"persistence_skill_min_wape": 0.02, "persistence_skill_tol": 0.0})
    assert tight.persistence_skill_min_wape == pytest.approx(0.02)
    assert tight.persistence_skill_tol == pytest.approx(0.0)
    for bad_cli in (
        {"persistence_skill_min_wape": 0.10},
        {"persistence_skill_tol": 0.20},
        {"persistence_skill_min_wape": -0.01},
        {"persistence_skill_tol": True},
        {"persistence_skill_tol": float("nan")},
    ):
        with pytest.raises(SchemaError):
            parse_policy_thresholds(bad_cli)


# ---------------------------------------------------------------------------
# 2. Worse-Than-Persistence on Non-Flat Train -> Blocks & Triggers Repair
# ---------------------------------------------------------------------------


def test_train_worse_than_persistence_blocks_and_triggers_stage2a_repair(tmp_path: Path) -> None:
    """Non-flat train worse than persistence (wape=0.22 <= 0.35, pers=0.12) blocks with TRAIN_FIT_FAIL and repairs."""
    pol = PolicyThresholds(train_wape_max=0.35)
    obs_df = pd.DataFrame({"period": [1, 2], "y": [88.0, 100.0]})  # exact persistence_wape = 12/100 = 0.12
    pred_df = _make_scaled_pred(obs_df, scale=1.22)  # exact wape = 0.22 <= 0.35

    rep = score_predictions(pred_df, obs_df, split="train", target_cols=["y"], policy=pol)
    assert rep.pooled_wape == pytest.approx(0.22, rel=1e-9)
    assert rep.persistence_wape == pytest.approx(0.12, rel=1e-9)
    assert rep.beats_persistence is False
    assert rep.to_dict()["beats_persistence"] is False
    assert rep.to_dict()["persistence_wape"] == pytest.approx(0.12, rel=1e-9)

    skill_viols = [v for v in rep.violations if v.subject == "train:persistence_skill"]
    assert len(skill_viols) == 1
    assert skill_viols[0].code == FailureCode.TRAIN_FIT_FAIL
    assert skill_viols[0].state == CheckState.FAIL
    assert skill_viols[0].observed == pytest.approx(0.22, rel=1e-9)
    assert skill_viols[0].limit == pytest.approx(0.12 * 1.05, rel=1e-9)
    assert not any(v.subject == "train:wape" for v in rep.violations)

    # End-to-end V5Workflow: initial biased train fit blocks on train:persistence_skill and triggers repair_1 -> PUBLISHED!
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    vault_dir.mkdir()
    _, obs_rolling, obs_holdout = _build_valid_bundle(app_dir)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)
    clean_model_src = (app_dir / "model" / "interface.py").read_text(encoding="utf-8")
    # Non-flat training observations with persistence_wape ~ 0.121 (exact 45/370 = 0.12162)
    obs_train_nonflat = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [110.0, 125.0, 110.0, 125.0]})
    # Initial model predicts ~22% above training obs (wape ~ 0.22 <= 0.35, worse than persistence 0.1216)
    biased_src = clean_model_src.replace("cases = float(state)", "cases = float(state) * 1.18 if t_period <= 4 else float(state)")
    fixed_src = clean_model_src.replace(
        "cases = float(state)",
        "cases = (110.0 if t_period in (1, 3) else 125.0) * (rate / 1.0) if t_period <= 4 else float(state)",
    )

    seen_tags: list[str] = []
    repair_prompts: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        seen_tags.append(tag)
        if "repair_" in tag:
            repair_prompts.append(prompt)
            (work_dir / "model" / "interface.py").write_text(fixed_src, encoding="utf-8")
        else:
            (work_dir / "model" / "interface.py").write_text(biased_src, encoding="utf-8")
        return {"tag": tag}

    s2a_cfg = Stage2aEvalConfig(
        origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
        obs_train_df=obs_train_nonflat, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
        claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60, max_ppc_draws=8,
    )
    ho_cfg = HoldoutEvalConfig(
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        obs_train_df=obs_train_nonflat, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
        timeout_s=60, max_eval_draws=8,
    )
    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=s2a_cfg, holdout_config=ho_cfg, max_repair_rounds=1, parallel_branches=1,
    )
    res = V5Workflow(wf_cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], policy=pol).run()

    assert seen_tags == ["branch_0", "branch_0:repair_1"]
    assert len(repair_prompts) == 1
    assert "train:persistence_skill" in repair_prompts[0]
    assert "TRAIN_FIT_FAIL" in repair_prompts[0]
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.stage2a_receipt is not None
    assert res.stage2a_receipt.decision.stage2a_unlock_allowed is True
    assert res.stage2a_receipt.train_report["beats_persistence"] is True


# ---------------------------------------------------------------------------
# 3. Flat-Series Guard (persistence_wape < persistence_skill_min_wape)
# ---------------------------------------------------------------------------


def test_flat_series_guard_skips_persistence_skill_gate() -> None:
    """Flat series (persistence_wape=0.02 < 0.05) with wape=0.04 skips gating cleanly; tightening min_wape activates it."""
    pol = PolicyThresholds()
    obs_df = pd.DataFrame({"period": [1, 2], "y": [98.0, 100.0]})  # exact persistence_wape = 2/100 = 0.02
    pred_df = _make_scaled_pred(obs_df, scale=1.04)  # exact wape = 0.04

    for split, oos in (("train", False), ("rolling", False), ("rolling", True)):
        rep = score_predictions(pred_df, obs_df, split=split, target_cols=["y"], policy=pol, independent_oos=oos)
        assert rep.persistence_wape == pytest.approx(0.02, rel=1e-9)
        assert rep.pooled_wape == pytest.approx(0.04, rel=1e-9)
        assert rep.beats_persistence is None
        assert rep.to_dict()["beats_persistence"] is None
        assert rep.violations == ()

    # Tightening persistence_skill_min_wape below 0.02 enables gating on the same series
    tight_pol = PolicyThresholds(persistence_skill_min_wape=0.01)
    rep_tight = score_predictions(pred_df, obs_df, split="train", target_cols=["y"], policy=tight_pol)
    assert rep_tight.beats_persistence is False
    assert len(rep_tight.violations) == 1
    assert rep_tight.violations[0].code == FailureCode.TRAIN_FIT_FAIL
    assert rep_tight.violations[0].subject == "train:persistence_skill"


# ---------------------------------------------------------------------------
# 4. Honest Independent OOS Rolling -> Restricts (EXPLORATORY), Never Blocks
# ---------------------------------------------------------------------------


def test_oos_rolling_worse_than_persistence_restricts_without_blocking(tmp_path: Path) -> None:
    """Honest OOS rolling worse than persistence unlocks with OOS_ROLLING_FIT_RESTRICT and downgrades policy to EXPLORATORY."""
    pol = PolicyThresholds()
    obs_df = pd.DataFrame({"period": [5, 6], "y": [65.0, 100.0]})  # exact persistence_wape = 35/100 = 0.35
    pred_df = _make_scaled_pred(obs_df, scale=1.55)  # exact wape = 0.55 <= 0.75

    rep = score_predictions(pred_df, obs_df, split="rolling", target_cols=["y"], policy=pol, independent_oos=True)
    assert rep.pooled_wape == pytest.approx(0.55, rel=1e-9)
    assert rep.persistence_wape == pytest.approx(0.35, rel=1e-9)
    assert rep.beats_persistence is False
    assert len(rep.violations) == 1
    assert rep.violations[0].code == FailureCode.OOS_ROLLING_FIT_RESTRICT
    assert rep.violations[0].subject == "rolling:persistence_skill"
    assert rep.violations[0].observed == pytest.approx(0.55, rel=1e-9)
    assert rep.violations[0].limit == pytest.approx(0.35 * 1.05, rel=1e-9)

    # End-to-end Stage-2a + sealed holdout carryover with audited independent OOS 'rolling' fold
    app_dir, vault_dir = tmp_path / "oos_app", tmp_path / "oos_vault"
    vault_dir.mkdir()
    obs_train, obs_rolling_clean, obs_holdout = _build_valid_bundle(app_dir)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)
    _add_distinct_rolling_fold(app_dir)

    # Origin obs y[4] = 140.0 carried forward over rolling [145, 180, 195]:
    # origin carry-forward pers = (5 + 40 + 55) / 520 = 0.1923;
    # model predicts ~[110, 120, 130] -> err = (35 + 60 + 65) = 160, WAPE ~ 0.308 <= 0.75 and > 0.1923 * 1.05 = 0.2019!
    obs_rolling_miss = pd.DataFrame({"period": [5, 6, 7], "cases": [145.0, 180.0, 195.0]})

    s2a_oos = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling_miss, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60, max_ppc_draws=8,
        ),
    )
    assert s2a_oos.rolling_report["independent_out_of_sample"] is True
    assert s2a_oos.rolling_report["beats_persistence"] is False
    assert 0.25 < s2a_oos.rolling_report["pooled_wape"] < 0.75
    assert s2a_oos.decision.stage2a_unlock_allowed is True
    assert s2a_oos.decision.blocking_violations == ()
    assert any(
        v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "rolling:persistence_skill"
        for v in s2a_oos.decision.restricting_violations
    )
    assert s2a_oos.decision.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY
    assert s2a_oos.decision.verdict == StudyVerdict.SCOPED

    # Carryover into sealed holdout preserves EXPLORATORY downgrade (never CERTIFIED)
    ho_rcpt = evaluate_sealed_holdout_and_scenarios(
        app_dir, vault_dir, tmp_path / "oos_state" / "ledger.json",
        HoldoutEvalConfig(
            origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
            obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            stage2a_receipt=s2a_oos, has_cross_family_review=True, timeout_s=60, max_eval_draws=8,
        ),
    )
    assert ho_rcpt.decision.verdict == StudyVerdict.SCOPED
    assert ho_rcpt.decision.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY
    assert ho_rcpt.holdout_report["beats_persistence"] is True
    assert ho_rcpt.holdout_report["persistence_wape"] is not None

    # Clean OOS branch beating persistence strictly outranks restricted OOS branch in V5Workflow rank_key
    s2a_clean = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling_clean, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            fold_key=None, require_fold_posterior=False, timeout_s=60, max_ppc_draws=8,
        ),
    )
    assert s2a_clean.rolling_report["beats_persistence"] is True
    assert _compute_rank_key(s2a_clean) < _compute_rank_key(s2a_oos)


# ---------------------------------------------------------------------------
# 5. Retrospective & Duplicate Rolling Worse Than Persistence -> Blocks
# ---------------------------------------------------------------------------


def test_retrospective_and_duplicate_rolling_worse_than_persistence_blocks(tmp_path: Path) -> None:
    """Retrospective replay or duplicate rolling fold worse than persistence blocks with ROLLING_FIT_FAIL."""
    pol = PolicyThresholds()
    obs_df = pd.DataFrame({"period": [5, 6], "y": [65.0, 100.0]})  # exact persistence_wape = 0.35
    pred_df = _make_scaled_pred(obs_df, scale=1.55)  # exact wape = 0.55 <= 0.75

    rep = score_predictions(pred_df, obs_df, split="rolling", target_cols=["y"], policy=pol, independent_oos=False)
    assert len(rep.violations) == 1
    assert rep.violations[0].code == FailureCode.ROLLING_FIT_FAIL
    assert rep.violations[0].subject == "rolling:persistence_skill"
    assert rep.violations[0].observed == pytest.approx(0.55, rel=1e-9)
    assert rep.violations[0].limit == pytest.approx(0.35 * 1.05, rel=1e-9)

    obs_rolling_miss = pd.DataFrame({"period": [5, 6, 7], "cases": [145.0, 180.0, 195.0]})

    # 5a. Retrospective replay (no rolling fold) -> blocked!
    app_retro = tmp_path / "retro_app"
    obs_train, _, _ = _build_valid_bundle(app_retro)
    s2a_retro = evaluate_stage2a_bundle(
        app_retro,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling_miss, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60, max_ppc_draws=8,
        ),
    )
    assert s2a_retro.rolling_report["independent_out_of_sample"] is False
    assert s2a_retro.decision.stage2a_unlock_allowed is False
    assert any(
        v.code == FailureCode.ROLLING_FIT_FAIL and v.subject == "rolling:persistence_skill"
        for v in s2a_retro.decision.blocking_violations
    )

    # 5b. Duplicate rolling fold pointing to full posterior -> blocked!
    app_dup = tmp_path / "dup_app"
    obs_train_d, _, _ = _build_valid_bundle(app_dup)
    man_p = app_dup / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    s2a_dup = evaluate_stage2a_bundle(
        app_dup,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train_d, obs_rolling_df=obs_rolling_miss, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60, max_ppc_draws=8,
        ),
    )
    assert s2a_dup.rolling_report["independent_out_of_sample"] is False
    assert s2a_dup.decision.stage2a_unlock_allowed is False
    assert any(
        v.code == FailureCode.ROLLING_FIT_FAIL and v.subject == "rolling:persistence_skill"
        for v in s2a_dup.decision.blocking_violations
    )


# ---------------------------------------------------------------------------
# 6. Beating Persistence, Tolerance Boundary, Multi-Target & Holdout Record
# ---------------------------------------------------------------------------


def test_beating_persistence_tolerance_multitarget_and_holdout_record() -> None:
    """Verifies beats_persistence=True, tolerance boundary, multi-target scale safety, and holdout record-only."""
    pol = PolicyThresholds()
    obs_df = pd.DataFrame({"period": [1, 2], "y": [70.0, 100.0]})  # exact persistence_wape = 0.30
    pred_good = _make_scaled_pred(obs_df, scale=1.10)  # exact wape = 0.10 < 0.30

    for split in ("train", "rolling", "holdout"):
        rep = score_predictions(pred_good, obs_df, split=split, target_cols=["y"], policy=pol)
        assert rep.persistence_wape == pytest.approx(0.30, rel=1e-9)
        assert rep.beats_persistence is True
        assert rep.to_dict()["beats_persistence"] is True
        assert rep.violations == ()

    # Tolerance margin: persistence_wape=0.20, tol=0.05 -> limit=0.21
    obs_tol = pd.DataFrame({"period": [1, 2], "y": [80.0, 100.0]})  # exact pers = 0.20
    rep_within = score_predictions(_make_scaled_pred(obs_tol, scale=1.208), obs_tol, split="train", target_cols=["y"], policy=pol)
    assert rep_within.beats_persistence is False
    assert rep_within.violations == ()
    rep_over = score_predictions(_make_scaled_pred(obs_tol, scale=1.212), obs_tol, split="train", target_cols=["y"], policy=pol)
    assert rep_over.beats_persistence is False
    assert any(v.code == FailureCode.TRAIN_FIT_FAIL and v.subject == "train:persistence_skill" for v in rep_over.violations)

    # Issue #602 (Option B): holdout worse than 1.10 * persistence_wape emits RESTRICT_CLAIMS capping at SCOPED
    rep_ho_bad = score_predictions(_make_scaled_pred(obs_tol, scale=1.40), obs_tol, split="holdout", target_cols=["y"], policy=pol)
    assert rep_ho_bad.persistence_wape == pytest.approx(0.20, rel=1e-9)
    assert rep_ho_bad.beats_persistence is False
    assert any(
        v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "holdout:persistence_skill"
        for v in rep_ho_bad.violations
    )
    assert rep_ho_bad.to_dict()["beats_persistence"] is False

    # Multi-target with differing scales/volatilities where model beats carry-forward persistence on BOTH targets!
    # big: carry-forward from 1000 over [1500, 1000] -> pers = 500/2500 = 0.20; small: 10 over [11, 10] -> pers = 1/21 = 0.0476
    obs_mt = pd.DataFrame({"period": [1, 2, 3], "big": [1000.0, 1500.0, 1000.0], "small": [10.0, 11.0, 10.0]})
    pred_mt = pd.DataFrame([
        {"period": p, "draw_id": 0, "seed": 0, "big": b * 1.15, "small": s * 1.03}
        for p, b, s in zip(obs_mt["period"], obs_mt["big"], obs_mt["small"])
    ])
    rep_mt = score_predictions(pred_mt, obs_mt, split="train", target_cols=["big", "small"], policy=pol)
    mt_dict = rep_mt.to_dict()
    assert mt_dict["pooled_persistence_wape"] is not None
    assert mt_dict["equal_group_persistence_wape"] is not None
    assert rep_mt.persistence_wape == pytest.approx(max(mt_dict["pooled_persistence_wape"], mt_dict["equal_group_persistence_wape"]))
    assert rep_mt.beats_persistence is True
    assert rep_mt.violations == ()


# ---------------------------------------------------------------------------
# 7. Single-Period, Zero-Obs & None/Non-Finite Persistence Edge Cases
# ---------------------------------------------------------------------------


def test_single_period_and_none_persistence_wape_cleanly_skipped() -> None:
    """Single-period (unstratified or per-stratum), zero-obs, and None/non-finite persistence_wape skip skill gating."""
    pol = PolicyThresholds()

    # Single-period unstratified
    obs_1 = pd.DataFrame({"period": [1], "y": [100.0]})
    pred_1 = _make_scaled_pred(obs_1, scale=1.25)
    for split in ("train", "rolling", "holdout"):
        rep1 = score_predictions(pred_1, obs_1, split=split, target_cols=["y"], policy=pol)
        assert rep1.persistence_wape is None
        assert rep1.beats_persistence is None
        assert rep1.to_dict()["persistence_wape"] is None
        assert rep1.to_dict()["beats_persistence"] is None
        assert rep1.violations == ()

    # Two strata each with only 1 period -> n_rows == 2, yet lag-1 persistence is undefined -> None & skipped!
    obs_2s = pd.DataFrame({"period": [1, 1], "stratum": ["A", "B"], "y": [100.0, 200.0]})
    pred_2s = _make_scaled_pred(obs_2s, scale=1.25)
    rep_2s = score_predictions(pred_2s, obs_2s, split="train", target_cols=["y"], policy=pol)
    assert rep_2s.n_rows == 2
    assert rep_2s.persistence_wape is None
    assert rep_2s.beats_persistence is None
    assert rep_2s.violations == ()

    # All-zero observations -> persistence denominator is 0 -> None
    obs_0 = pd.DataFrame({"period": [1, 2], "y": [0.0, 0.0]})
    pred_0 = pd.DataFrame({"period": [1, 2], "draw_id": [0, 0], "seed": [0, 0], "y": [0.0, 0.0]})
    rep_0 = score_predictions(pred_0, obs_0, split="train", target_cols=["y"], policy=pol)
    assert rep_0.persistence_wape is None
    assert rep_0.beats_persistence is None
    assert rep_0.violations == ()

    # Direct _gate_viols guards: None/NaN/Inf persistence_wape skipped; non-finite eff_wape still blocks (never OOS restrict!)
    for bad_p in (None, float("nan"), float("inf"), float("-inf")):
        assert _gate_viols("train", 0.25, 0.25, 4, pol, [], persistence_wape=bad_p) == []
    v_direct = _gate_viols("train", 0.22, 0.22, 4, pol, [], persistence_wape=0.12)
    assert len(v_direct) == 1 and v_direct[0].code == FailureCode.TRAIN_FIT_FAIL and v_direct[0].subject == "train:persistence_skill"
    v_nf = _gate_viols("rolling", float("nan"), 0.2, 4, pol, [], independent_oos=True, persistence_wape=0.10)
    assert len(v_nf) == 1 and v_nf[0].code == FailureCode.ROLLING_FIT_FAIL and v_nf[0].subject == "rolling:wape"
    with pytest.raises(TypeError, match="unexpected keyword"):
        _gate_viols("train", 0.1, 0.1, 4, pol, [], bogus_flag=True)


# ---------------------------------------------------------------------------
# 8. P1 Regressions: Comparable Periods (t>=1) & Pairwise Aggregation Checks
# ---------------------------------------------------------------------------


def test_p1_comparable_periods_avoid_period0_distortion_false_positive_and_false_negative() -> None:
    """Persistence skill compares exact t>=1 persistence-defined cells while preserving full-split WAPE."""
    pol = PolicyThresholds()

    # P1 #1 exact counterexample: model beats persistence on BOTH targets on t>=1 (0.42 < 0.45),
    # while full pooled WAPE is 227/470 = 0.4830 > 0.45 * 1.05 = 0.4725 due to period-0 scale weights!
    obs_fp = pd.DataFrame({"period": [1, 2], "a": [180.0, 100.0], "b": [90.0, 100.0]})
    pred_fp = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "a": 315.0, "b": 98.0},
        {"period": 2, "draw_id": 0, "seed": 0, "a": 175.0, "b": 109.0},
    ])
    rep_fp = score_predictions(pred_fp, obs_fp, split="train", target_cols=["a", "b"], policy=pol)
    # Full-split WAPEs stay unchanged for train_wape_max / rolling_wape_max
    assert rep_fp.pooled_wape == pytest.approx(227.0 / 470.0, rel=1e-9)
    assert rep_fp.equal_group_wape == pytest.approx((210.0 / 280.0 + 17.0 / 190.0) / 2.0, rel=1e-9)
    assert rep_fp.pooled_persistence_wape == pytest.approx(0.45, rel=1e-9)
    assert rep_fp.equal_group_persistence_wape == pytest.approx(0.45, rel=1e-9)
    assert rep_fp.beats_persistence is True
    assert rep_fp.violations == ()

    # Converse (false-negative prevention): zero error on period 1 dilutes full WAPE (0.1364 < 0.1667),
    # yet on comparable period 2 model error is 30/120 = 0.25 > persistence 20/120 = 0.1667 * 1.05 = 0.175!
    obs_fn = pd.DataFrame({"period": [1, 2], "y": [100.0, 120.0]})
    pred_fn = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "y": 100.0},
        {"period": 2, "draw_id": 0, "seed": 0, "y": 150.0},
    ])
    rep_fn = score_predictions(pred_fn, obs_fn, split="train", target_cols=["y"], policy=pol)
    assert rep_fn.pooled_wape == pytest.approx(30.0 / 220.0, rel=1e-9)
    assert rep_fn.persistence_wape == pytest.approx(20.0 / 120.0, rel=1e-9)
    assert rep_fn.beats_persistence is False
    assert len(rep_fn.violations) == 1
    assert rep_fn.violations[0].code == FailureCode.TRAIN_FIT_FAIL
    assert rep_fn.violations[0].subject == "train:persistence_skill"
    assert rep_fn.violations[0].observed == pytest.approx(30.0 / 120.0, rel=1e-9)
    assert rep_fn.violations[0].limit == pytest.approx((20.0 / 120.0) * 1.05, rel=1e-9)


def test_p1_pairwise_aggregation_prevents_equal_group_masking_pooled_and_vice_versa() -> None:
    """Pooled and equal_group are each checked against their own persistence baseline (never masked by max)."""
    pol = PolicyThresholds()

    # P1 #2 exact scenario: large equal_group_persistence_wape (~0.35) MUST NOT mask pooled failure (0.20 > 0.105)!
    obs_pm = pd.DataFrame({"period": [1, 2], "big": [900.0, 1000.0], "small": [4.0, 10.0]})
    pred_pm = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "big": 1080.0, "small": 4.0},
        {"period": 2, "draw_id": 0, "seed": 0, "big": 1200.0, "small": 12.0},
    ])
    rep_pm = score_predictions(pred_pm, obs_pm, split="train", target_cols=["big", "small"], policy=pol)
    expected_pooled_pers = 106.0 / 1010.0
    expected_pooled_mod = 202.0 / 1010.0
    assert rep_pm.pooled_persistence_wape == pytest.approx(expected_pooled_pers, rel=1e-9)
    assert rep_pm.equal_group_persistence_wape == pytest.approx(0.35, rel=1e-9)
    assert rep_pm.beats_persistence is False
    assert len(rep_pm.violations) == 1
    assert rep_pm.violations[0].code == FailureCode.TRAIN_FIT_FAIL
    assert rep_pm.violations[0].subject == "train:persistence_skill"
    assert "pooled" in rep_pm.violations[0].detail
    assert rep_pm.violations[0].observed == pytest.approx(expected_pooled_mod, rel=1e-9)
    assert rep_pm.violations[0].limit == pytest.approx(expected_pooled_pers * 1.05, rel=1e-9)

    # Symmetric case: large pooled_persistence_wape (~0.595) MUST NOT mask equal_group failure (0.40 > 0.35 * 1.05)!
    obs_em = pd.DataFrame({"period": [1, 2], "big": [400.0, 1000.0], "small": [9.0, 10.0]})
    pred_em = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "big": 400.0, "small": 9.0},
        {"period": 2, "draw_id": 0, "seed": 0, "big": 1200.0, "small": 16.0},
    ])
    rep_em = score_predictions(pred_em, obs_em, split="rolling", target_cols=["big", "small"], policy=pol, independent_oos=True)
    assert rep_em.pooled_persistence_wape == pytest.approx(601.0 / 1010.0, rel=1e-9)
    assert rep_em.equal_group_persistence_wape == pytest.approx(0.35, rel=1e-9)
    assert rep_em.beats_persistence is False
    assert len(rep_em.violations) == 1
    assert rep_em.violations[0].code == FailureCode.OOS_ROLLING_FIT_RESTRICT
    assert rep_em.violations[0].subject == "rolling:persistence_skill"
    assert "equal_group" in rep_em.violations[0].detail
    assert rep_em.violations[0].observed == pytest.approx(0.40, rel=1e-9)
    assert rep_em.violations[0].limit == pytest.approx(0.35 * 1.05, rel=1e-9)

    # When BOTH pooled and equal_group fail, emits single violation citing the strictly worse relative ratio!
    obs_both = pd.DataFrame({"period": [1, 2], "big": [900.0, 1000.0], "small": [6.0, 10.0]})
    # big: pers=0.10, mod=0.30 (ratio 3x); small: pers=0.40, mod=0.45 (ratio 1.125x)
    # pooled: pers=104/1010=0.1030, mod=304.5/1010=0.3015 (~2.93x); eq: pers=0.25, mod=0.375 (1.5x) -> pooled worse!
    pred_both = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "big": 900.0, "small": 6.0},
        {"period": 2, "draw_id": 0, "seed": 0, "big": 1300.0, "small": 14.5},
    ])
    rep_both = score_predictions(pred_both, obs_both, split="train", target_cols=["big", "small"], policy=pol)
    assert rep_both.beats_persistence is False
    assert len(rep_both.violations) == 1
    assert "pooled" in rep_both.violations[0].detail
    assert rep_both.violations[0].observed == pytest.approx(304.5 / 1010.0, rel=1e-9)

    # Flat pooled baseline (< 0.05) skipped while non-flat equal_group baseline (>= 0.05) IS evaluated!
    obs_mix = pd.DataFrame({"period": [1, 2], "big": [990.0, 1000.0], "small": [6.0, 10.0]})
    # big: pers=0.01; small: pers=0.40 -> pooled_pers=14/1010=0.01386 (<0.05, skipped!), eq_pers=0.205 (>=0.05, active!)
    pred_mix_ok = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "big": 990.0, "small": 6.0},
        {"period": 2, "draw_id": 0, "seed": 0, "big": 1030.0, "small": 11.0},  # big mod=0.03, small mod=0.10 -> eq_mod=0.065 <= 0.205
    ])
    rep_mix_ok = score_predictions(pred_mix_ok, obs_mix, split="train", target_cols=["big", "small"], policy=pol)
    assert rep_mix_ok.pooled_persistence_wape is not None and rep_mix_ok.pooled_persistence_wape < 0.05
    assert rep_mix_ok.equal_group_persistence_wape == pytest.approx(0.205, rel=1e-9)
    assert rep_mix_ok.beats_persistence is True
    assert rep_mix_ok.violations == ()

