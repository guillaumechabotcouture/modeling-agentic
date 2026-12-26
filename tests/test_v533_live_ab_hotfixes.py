"""Regression tests for v5.3.3 live Coiled A/B hotfixes & real-artifact preflight gate.

Covers the 3 P0/P1 production bugs uncovered by the 13-run v5.3.1 live Coiled sweep:
  1. `untokenized_numbers` demoted from fatal publication kill-switch to advisory-only warning
     (verified against `tests/fixtures/real_brief_v531_excerpt.md`), while unresolved/malformed
     `{{R:...}}` placeholders strictly fail closed.
  2. Posterior audit `min_ess` & `ess_passed` surfaced unmocked through `audit_all_posteriors` ->
     `evaluate_stage2a_bundle` -> `Stage2aEvalReceipt` -> `sprint_coordinator` -> Fresh-Context
     Evaluator packet (for both MCMC bulk ESS and weighted SMC/IS Kish ESS, plus fail-closed
     handling on missing/non-finite/under-floor/zero ESS).
  3. Unseen future-only strata in holdout/rolling scoring skipped with audit metadata instead of
     raising false `SCHEMA_VALIDATION_ERROR`, while strictly failing closed when any visible
     stratum is missing, all holdout strata are unseen, or on the train split.
  4. `scripts/v5_smoke_suite.py --tier preflight` runs offline end-to-end (real brief fixture,
     unmocked Stage-2a -> evaluator seam, and built-in unseen-stratum payload -> DMB export).

100% synthetic, domain-free, deterministic, and fast. Runs under normal Python and `python -O`.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v5_smoke_suite import _PREFLIGHT_BRIEF_NUMBERS, run_tier_preflight
from v3.error_codes import FailureCode, PolicyThresholds
from v3.host_brief import render_brief_checked, render_publication_brief
from v3.host_cleanroom import audit_all_posteriors
from v3.host_scoring import score_predictions
from v3.lib.sprint_coordinator import _extract_receipt_summary
from v3.lib.sprint_evaluator import build_evaluator_packet, deterministic_sprint_decision
from v3.posterior_audit import audit_posterior_with_stats
from v3.schema import EngineSpec, HypothesisRef, ManifestV2, ParameterSpec, SCHEMA_VERSION, TargetSpec


def test_v533_real_brief_fixture_advisory_only_and_broken_tokens_fail_closed(tmp_path: Path) -> None:
    fixture_p = REPO_ROOT / "tests" / "fixtures" / "real_brief_v531_excerpt.md"
    assert fixture_p.is_file(), f"Missing real-prose fixture: {fixture_p}"

    out_ok = tmp_path / "brief_ok"
    out_ok.mkdir()
    nums_p = tmp_path / "host_numbers.json"
    nums_p.write_text(json.dumps(_PREFLIGHT_BRIEF_NUMBERS, indent=2), encoding="utf-8")
    shutil.copy2(fixture_p, out_ok / "publication_brief.md")

    # 1. Real anonymized brief prose (95% intervals, 10-year, 40-49 y, 0.5x GDP, 0.05) MUST NOT BLOCK!
    br_ok, err_ok = render_brief_checked(out_ok, nums_p)
    assert err_ok is None, f"Advisory untokenized numbers unexpectedly blocked brief: {err_ok}"
    assert br_ok is not None and br_ok["render_ok"] is True
    assert br_ok["primary_replaced"] is True
    assert br_ok["n_replaced"] == 8
    assert isinstance(br_ok["untokenized_numbers"], list) and len(br_ok["untokenized_numbers"]) > 0
    rendered_text = (out_ok / "publication_brief.md").read_text(encoding="utf-8")
    assert "{{R:" not in rendered_text and "SCOPED" in rendered_text and "1450" in rendered_text

    # 2. Unmatched or malformed {{R:...}} tokens MUST STILL FAIL CLOSED!
    out_unm = tmp_path / "brief_unmatched"
    out_unm.mkdir()
    (out_unm / "publication_brief.md").write_text("# Brief\nResult {{R:does_not_exist}}.\n", encoding="utf-8")
    br_unm, err_unm = render_brief_checked(out_unm, nums_p)
    assert br_unm is not None and br_unm["render_ok"] is False and br_unm["primary_replaced"] is False
    assert err_unm is not None and "unmatched" in err_unm

    out_malf = tmp_path / "brief_malformed"
    out_malf.mkdir()
    malf_p = out_malf / "publication_brief.md"
    malf_p.write_text("# Brief\nBroken {{R:unclosed_token.\n", encoding="utf-8")
    br_malf = render_publication_brief(malf_p, nums_p)
    assert br_malf["render_ok"] is False and br_malf["malformed_tokens"]


def test_v533_posterior_min_ess_and_ess_passed_flow_mcmc_and_weighted(tmp_path: Path) -> None:
    app = tmp_path / "ess_app"
    (app / "output").mkdir(parents=True)
    rng = np.random.default_rng(123)

    # 1. Converged MCMC posterior (4 chains x 300 draws -> high bulk ESS > 300, R-hat ~ 1.0)
    theta_ok = rng.normal(1.0, 0.05, size=(4, 300))
    p_ok = app / "output" / "post_ok.npz"
    np.savez(p_ok, theta=theta_ok, draw=np.arange(300, dtype=np.int64), **{"sample_stats/draws_ordered": np.array(True)})
    man_ok = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/post_ok.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("y", "observable"),),
        parameters=(ParameterSpec("theta", "calibrated", 0.0, 5.0),),
    )
    _, (rhat, r_nf, ess, e_nf) = audit_posterior_with_stats(
        p_ok, spec=man_ok.active_hypotheses[0], manifest=man_ok, policy=PolicyThresholds()
    )
    assert not r_nf and rhat is not None and rhat <= 1.05
    assert not e_nf and ess is not None and ess >= 300.0

    viols, psum = audit_all_posteriors(app, man_ok, PolicyThresholds(), is_deep=True)
    assert viols == []
    assert psum["all_passed"] is True
    assert psum["ess_passed"] is True
    assert psum["min_ess"] is not None and psum["min_ess"] >= 300.0
    assert psum["hypotheses"]["H1"]["min_ess"] == pytest.approx(psum["min_ess"])

    # Flow into sprint_coordinator -> evaluator packet -> deterministic decision
    fake_rcpt = SimpleNamespace(
        manifest_ok=True,
        committed_digest="sha256:ok",
        decision=SimpleNamespace(blocking_violations=(), restricting_violations=()),
        posterior_summary=psum,
        train_report={"n_rows": 10, "pooled_wape": 0.05, "equal_group_scaled_crps": 0.04, "coverage_95": 0.95},
        rolling_report={},
    )
    ev = _extract_receipt_summary(2, fake_rcpt)
    assert ev["min_ess"] is not None and ev["min_ess"] >= 300.0
    assert ev["ess_passed"] is True
    pkt = build_evaluator_packet(
        [{"sprint_id": 1, "proper_score": 0.041}, {"sprint_id": 2, "proper_score": 0.040}],
        budget={"sprints_used": 2, "max_sprints": 3, "stagnation_streak": 0, "pivots_used": 0},
        current_eval=ev,
        best_sprint_id=2,
    )
    assert pkt["current"]["min_ess"] is not None and pkt["current"]["min_ess"] >= 300.0
    assert pkt["current"]["ess_passed"] is True
    dec_ok = deterministic_sprint_decision(pkt, has_best_valid=True)
    assert dec_ok.action == "STOP"

    # 2. Low-ESS MCMC posterior (heavily autocorrelated -> fails ESS floor, surfaces exact min_ess & ess_passed=False)
    rw = np.cumsum(rng.normal(0.0, 0.002, size=(4, 40)), axis=1) + 1.0
    p_low = app / "output" / "post_low.npz"
    np.savez(p_low, theta=rw, draw=np.arange(40, dtype=np.int64), **{"sample_stats/draws_ordered": np.array(True)})
    man_low = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/post_low.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("y", "observable"),),
        parameters=(ParameterSpec("theta", "calibrated", 0.0, 5.0),),
    )
    v_low, ps_low = audit_all_posteriors(app, man_low, PolicyThresholds(), is_deep=True)
    assert any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in v_low)
    assert ps_low["ess_passed"] is False
    assert ps_low["min_ess"] is not None and ps_low["min_ess"] < 300.0

    # Deterministic evaluator does NOT STOP when ess_passed is False
    pkt_bad = build_evaluator_packet(
        [{"sprint_id": 1, "proper_score": 0.05}],
        budget={"sprints_used": 2, "max_sprints": 3, "stagnation_streak": 0, "pivots_used": 0},
        current_eval={**ev, "min_ess": 12.0, "ess_passed": False},
        best_sprint_id=1,
    )
    dec_low = deterministic_sprint_decision(pkt_bad, has_best_valid=False)
    assert dec_low.action != "STOP"

    # 3. Weighted SMC posterior computes Kish ESS cleanly
    n_p = 400
    p_smc = app / "output" / "post_smc.npz"
    np.savez(
        p_smc,
        theta=rng.normal(1.0, 0.05, size=(1, n_p)),
        **{"sample_stats/log_weight": np.zeros(n_p, dtype=float)},
    )
    man_smc = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/post_smc.npz", inference_kind="smc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("y", "observable"),),
        parameters=(ParameterSpec("theta", "calibrated", 0.0, 5.0),),
    )
    _, (_, _, kish_ess, kish_nf) = audit_posterior_with_stats(
        p_smc, spec=man_smc.active_hypotheses[0], manifest=man_smc, policy=PolicyThresholds()
    )
    assert not kish_nf and kish_ess == pytest.approx(float(n_p), rel=1e-6)

    # 4. Zero ESS truthiness check: min_ess=0.0 is NOT coerced to None
    ev_zero = _extract_receipt_summary(
        1,
        SimpleNamespace(
            manifest_ok=True,
            committed_digest="sha256:z",
            decision=SimpleNamespace(blocking_violations=(), restricting_violations=()),
            posterior_summary={"max_rhat": 1.01, "min_ess": 0.0, "ess_passed": False},
            train_report={},
            rolling_report={},
        ),
    )
    assert ev_zero["min_ess"] == 0.0 and ev_zero["ess_passed"] is False


def test_v533_unseen_holdout_strata_skipped_while_visible_missing_fails_closed() -> None:
    # Visible pre-origin training data contains ONLY strata A and B (never NEW_S!)
    orig_obs = pd.DataFrame({
        "period": [2020, 2020, 2021, 2021, 2022],
        "stratum": ["A", "B", "A", "B", "NEW_S"],  # NEW_S at 2022 > origin=2021 MUST NOT count as visible!
        "y": [100.0, 200.0, 110.0, 210.0, 50.0],
    })
    # Holdout contains A, B, and unseen stratum NEW_S
    ho_obs = pd.DataFrame({
        "period": [2022, 2022, 2022],
        "stratum": ["A", "B", "NEW_S"],
        "y": [120.0, 220.0, 50.0],
    })
    # Uncontaminated model predicts A and B accurately across 4 draws, has never heard of NEW_S
    pred_ab = pd.DataFrame([
        {"scenario": "baseline", "draw_id": d, "seed": 0, "period": 2022, "stratum": st, "y": base + (d - 1.5)}
        for d in range(4)
        for st, base in (("A", 120.0), ("B", 220.0))
    ])

    # 1. Holdout scoring skips unseen NEW_S cleanly (2/2 visible matched, zero SCHEMA_VALIDATION_ERROR!)
    rep = score_predictions(
        pred_ab, ho_obs, split="holdout", target_cols=["y"], policy=PolicyThresholds(),
        origin_obs_df=orig_obs, origin=2021,
    )
    assert not any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in rep.violations), rep.violations
    assert rep.n_rows == 2
    assert rep.per_target["y"]["unseen_strata_skipped"] == ["NEW_S"]
    assert rep.to_dict()["per_target"]["y"]["unseen_strata_skipped"] == ["NEW_S"]

    # 2. Missing a VISIBLE stratum (B) MUST STILL fail closed with SCHEMA_VALIDATION_ERROR!
    pred_only_a = pred_ab.loc[pred_ab["stratum"] == "A"].copy()
    rep_miss = score_predictions(
        pred_only_a, ho_obs, split="holdout", target_cols=["y"], policy=PolicyThresholds(),
        origin_obs_df=orig_obs, origin=2021,
    )
    assert any(
        v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "matched 1/2" in v.detail
        for v in rep_miss.violations
    ), rep_miss.violations

    # 3. Train split NEVER skips missing strata
    rep_tr = score_predictions(
        pred_ab, ho_obs, split="train", target_cols=["y"], policy=PolicyThresholds(),
        origin_obs_df=orig_obs, origin=2021,
    )
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "matched 2/3" in v.detail for v in rep_tr.violations)

    # 4. If ALL holdout strata are unseen, fail closed (never vacuously pass 0/0!)
    ho_only_unseen = pd.DataFrame({"period": [2022], "stratum": ["NEW_S"], "y": [50.0]})
    rep_all_unseen = score_predictions(
        pred_ab, ho_only_unseen, split="holdout", target_cols=["y"], policy=PolicyThresholds(),
        origin_obs_df=orig_obs, origin=2021,
    )
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in rep_all_unseen.violations)


def test_v533_preflight_smoke_tier_offline_end_to_end(tmp_path: Path) -> None:
    res = run_tier_preflight(payload_dirs=(), live_eval_smoke=False)
    assert res["status"] == "PASS", json.dumps(res, indent=2)
    by_name = {c["check"]: c for c in res["checks"]}
    assert by_name["real_brief_fixture"]["status"] == "PASS"
    assert by_name["stage2a_to_evaluator_seam"]["status"] == "PASS"
    assert by_name["stage2a_to_evaluator_seam"]["min_ess"] is not None
    assert by_name["stage2a_to_evaluator_seam"]["ess_passed"] is True
    assert by_name["payload:builtin_unseen_stratum"]["status"] == "PASS"
    assert by_name["payload:builtin_unseen_stratum"]["unseen_strata_skipped"] == ["S_UNSEEN"]

    # Missing explicit --payload-dir MUST FAIL (never silently pass!)
    res_miss = run_tier_preflight(payload_dirs=(tmp_path / "does_not_exist",), live_eval_smoke=False)
    assert res_miss["status"] == "FAIL"
    assert any(c["check"] == "payload_dir_discovery" and c["status"] == "FAIL" for c in res_miss["checks"])


def test_v533_codex_hardening_edge_cases(tmp_path: Path) -> None:
    from v3.lib.v5_audit_helpers import audit_untokenized_brief_numbers

    # 1. Huge 4,500-digit literal in prose does NOT raise ValueError (int_max_str_digits)
    huge_num = "9" * 4500
    flagged = audit_untokenized_brief_numbers(f"Corrupted token {huge_num} in text.")
    assert huge_num in flagged

    # 2. Single-chain MCMC and missing calibrated params MUST fail closed (ess_passed=False, min_ess=None)
    app = tmp_path / "edge_app"
    (app / "output").mkdir(parents=True)
    rng = np.random.default_rng(99)
    p_1ch = app / "output" / "post_1ch.npz"
    np.savez(p_1ch, theta=rng.normal(1.0, 0.05, size=(1, 300)), draw=np.arange(300, dtype=np.int64), **{"sample_stats/draws_ordered": np.array(True)})
    man_1ch = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "output/post_1ch.npz", inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        (TargetSpec("y", "observable"),), (ParameterSpec("theta", "calibrated", 0.0, 5.0),),
    )
    _, ps_1ch = audit_all_posteriors(app, man_1ch, PolicyThresholds(), is_deep=True)
    assert ps_1ch["ess_passed"] is False and ps_1ch["min_ess"] is None

    man_nocal = ManifestV2(
        SCHEMA_VERSION, (HypothesisRef("H1", 1.0, "output/post_1ch.npz", inference_kind="mcmc"),), (),
        EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        (TargetSpec("y", "observable"),), (),
    )
    _, ps_nocal = audit_all_posteriors(app, man_nocal, PolicyThresholds(), is_deep=True)
    assert ps_nocal["ess_passed"] is False and ps_nocal["min_ess"] is None

    # 3. Missing/zero legacy ESS does NOT allow deterministic STOP; valid single-pop SMC (max_rhat=None, ess_passed=True) DOES STOP!
    pkt_no_ess = build_evaluator_packet(
        [{"sprint_id": 1, "proper_score": 0.05}, {"sprint_id": 2, "proper_score": 0.049}],
        budget={"sprints_used": 2, "max_sprints": 4, "stagnation_streak": 0, "pivots_used": 0},
        current_eval={"sprint_id": 2, "manifest_ok": True, "invariants_ok": True, "max_rhat": 1.01, "proper_score": 0.049},
        best_sprint_id=2,
    )
    assert deterministic_sprint_decision(pkt_no_ess, has_best_valid=True).action != "STOP"

    pkt_smc_ok = build_evaluator_packet(
        [{"sprint_id": 1, "proper_score": 0.05}, {"sprint_id": 2, "proper_score": 0.049}],
        budget={"sprints_used": 2, "max_sprints": 4, "stagnation_streak": 0, "pivots_used": 0},
        current_eval={"sprint_id": 2, "manifest_ok": True, "invariants_ok": True, "max_rhat": None, "min_ess": 400.0, "ess_passed": True, "proper_score": 0.049},
        best_sprint_id=2,
    )
    assert deterministic_sprint_decision(pkt_smc_ok, has_best_valid=True).action == "STOP"

    # 4. Prediction-independent holdout denominator: visible {A}, holdout {B, C}, predictions only {B} MUST FAIL CLOSED!
    orig_a = pd.DataFrame({"period": [2021], "stratum": ["A"], "y": [100.0]})
    ho_bc = pd.DataFrame({"period": [2022, 2022], "stratum": ["B", "C"], "y": [100.0, 200.0]})
    pred_b = pd.DataFrame([{"scenario": "baseline", "draw_id": d, "seed": 0, "period": 2022, "stratum": "B", "y": 100.0} for d in range(4)])
    rep_bc = score_predictions(pred_b, ho_bc, split="holdout", target_cols=["y"], policy=PolicyThresholds(), origin_obs_df=orig_a, origin=2021)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "matched 1/2" in v.detail for v in rep_bc.violations)

