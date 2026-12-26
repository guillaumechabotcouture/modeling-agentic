"""Regression tests for v5.2d: Stage-2a -> holdout invariant carry-over & Stage-1 sealing hardening.

100% synthetic, domain-free, deterministic, and safe under both normal Python and `python -O`.
"""
from __future__ import annotations

import dataclasses
import json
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
from tests.test_v5_stage1_and_dmb_export import _write_stage1_staging
from v3.error_codes import CheckState, FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.host_ledger import hash_bytes, load_sealed_snapshot_bundle, merge_stage2a_into
from v3.host_runner import (
    HoldoutEvalConfig,
    Stage2aEvalConfig,
    evaluate_sealed_holdout_and_scenarios,
    evaluate_stage2a_bundle,
)
from v3.schema import SchemaError
from v3.v5_spec import load_v5_study_bundle
from v3.v5_stage1 import build_stage1_acquisition_prompt, seal_stage1_acquisition

_ALL_S2A_INVARIANTS = (
    "CONSERVATION_VIOLATION",
    "TIMESTEP_CONVERGENCE_FAIL",
    "SEED_DETERMINISM_OR_VARIATION_FAIL",
    "ZERO_COVERAGE_INVARIANCE_FAIL",
    "ZERO_EFFICACY_INVARIANCE_FAIL",
    "PRICE_SCALING_INVARIANCE_FAIL",
    "TREATED_BILLED_MISMATCH",
    "TRAIN_FIT_FAIL",
    "ROLLING_FIT_FAIL",
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _patch_manifest_invariants(app_dir: Path, invariants: tuple[str, ...]) -> None:
    mp = app_dir / "output" / "manifest.yaml"
    doc = yaml.safe_load(mp.read_text(encoding="utf-8"))
    doc["invariants"] = list(invariants)
    mp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Stage-2a -> Stage-2b Holdout Invariant Carry-Over (v3/host_ledger.py)
# ---------------------------------------------------------------------------


def test_holdout_inherits_passed_stage2a_required_invariants_and_replays_cleanly(tmp_path: Path) -> None:
    app_dir, vault_dir = tmp_path / "app", tmp_path / "vault"
    ledger_path = tmp_path / "state" / "holdout_ledger.json"
    vault_dir.mkdir(parents=True)
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_dir)
    _patch_manifest_invariants(app_dir, _ALL_S2A_INVARIANTS)
    holdout_csv = vault_dir / "holdout.csv"
    obs_holdout.to_csv(holdout_csv, index=False)

    pol = PolicyThresholds(train_wape_max=0.30, rolling_wape_max=0.30)
    s2a_cfg = Stage2aEvalConfig(
        origin=4,
        horizon=3,
        baseline_scenario="baseline",
        active_scenario="arm_a",
        obs_train_df=obs_train,
        obs_rolling_df=obs_rolling,
        probe_levers=(("L1", "unit_cost"),),
        claim_ids=("c_epi",),
        policy_claim_ids=("c_epi",),
        forbidden_roots=(str(vault_dir),),
        max_ppc_draws=8,
    )
    s2a = evaluate_stage2a_bundle(app_dir, s2a_cfg, policy=pol)
    _check(s2a.decision.stage2a_unlock_allowed, f"Stage-2a should unlock, got {s2a.decision}")
    for name in _ALL_S2A_INVARIANTS:
        _check(s2a.invariant_states[FailureCode(name)] == CheckState.PASS, f"Stage-2a {name} not PASS")

    ho_cfg = HoldoutEvalConfig(
        origin=4,
        horizon=3,
        scenarios=("baseline", "arm_a"),
        baseline_scenario="baseline",
        obs_train_df=obs_train,
        holdout_csv_path=holdout_csv,
        claim_ids=("c_epi",),
        policy_claim_ids=("c_epi",),
        expected_digest=s2a.committed_digest,
        stage2a_receipt=s2a,
        has_cross_family_review=True,
        forbidden_roots=(str(vault_dir),),
        max_eval_draws=8,
    )
    ho = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, ho_cfg, policy=pol)
    _check(ho.decision.verdict != StudyVerdict.INVALID, f"Holdout falsely INVALID: {ho.decision.blocking_violations}")
    _check(not ho.decision.blocking_violations, f"Unexpected blocking violations: {ho.decision.blocking_violations}")
    _check(ho.holdout_looks == 1 and not ho.cached_receipt, "Expected single first look")

    # Cached replay stays idempotent, preserves canonical CSV column order, and matches on-disk digest
    scen_path = app_dir / "output" / "scenarios.csv"
    first_csv_bytes = scen_path.read_bytes()
    ho2 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, ho_cfg, policy=pol)
    _check(ho2.cached_receipt and ho2.holdout_looks == 1, "Expected cached single-look replay")
    _check(ho2.decision.verdict == ho.decision.verdict and not ho2.decision.blocking_violations, "Cached verdict drifted")
    _check(ho2.scenarios_sha256 == ho.scenarios_sha256, f"Cached scenario SHA drifted: {ho2.scenarios_sha256} != {ho.scenarios_sha256}")
    _check(scen_path.read_bytes() == first_csv_bytes, "Cached replay altered scenarios.csv bytes/column order")
    _check(hash_bytes(scen_path.read_bytes()) == ho2.scenarios_sha256, "Returned scenario SHA != on-disk CSV hash")

    # P1 regression: tightening train_wape_max on replay MUST invalidate cache (never replay stale CERTIFIED)
    strict_pol = dataclasses.replace(pol, train_wape_max=0.0)
    ho3 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, ho_cfg, policy=strict_pol)
    _check(not ho3.cached_receipt, "Policy tightening must NOT hit cached CERTIFIED receipt")
    _check(ho3.decision.verdict == StudyVerdict.INVALID, f"Expected INVALID on policy change replay, got {ho3.decision.verdict}")


def test_holdout_still_blocks_unverified_custom_or_holdout_invariants(tmp_path: Path) -> None:
    app_dir, vault_dir = tmp_path / "app", tmp_path / "vault"
    ledger_path = tmp_path / "state" / "holdout_ledger.json"
    vault_dir.mkdir(parents=True)
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_dir)
    _patch_manifest_invariants(app_dir, (*_ALL_S2A_INVARIANTS, "custom_unverified_check"))
    holdout_csv = vault_dir / "holdout.csv"
    obs_holdout.to_csv(holdout_csv, index=False)

    pol = PolicyThresholds(train_wape_max=0.30, rolling_wape_max=0.30)
    s2a = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4,
            horizon=3,
            baseline_scenario="baseline",
            active_scenario="arm_a",
            obs_train_df=obs_train,
            obs_rolling_df=obs_rolling,
            probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi",),
            forbidden_roots=(str(vault_dir),),
            max_ppc_draws=8,
        ),
        policy=pol,
    )
    _check(not s2a.decision.stage2a_unlock_allowed, "Custom unverified invariant must block Stage-2a unlock")

    # Direct unit checks on merge_stage2a_into fail-closed boundaries
    class _FakeS2A:
        violations = ()
        decision = type("D", (), {"blocking_violations": (), "restricting_violations": ()})()
        invariant_states = {
            FailureCode.CONSERVATION_VIOLATION: CheckState.PASS,
            FailureCode.TRAIN_FIT_FAIL: CheckState.PASS,
            FailureCode.HOLDOUT_EXPOSURE_BREACH: CheckState.PASS,
            FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL: CheckState.PASS,
            FailureCode.UNVERIFIED_REQUIRED_INVARIANT: CheckState.PASS,
        }

    # 1) Non-Stage-2a invariants MUST NEVER be promoted from UNVERIFIED to PASS
    ho_ist = {
        FailureCode.CONSERVATION_VIOLATION: CheckState.UNVERIFIED,
        FailureCode.TRAIN_FIT_FAIL: CheckState.UNVERIFIED,
        FailureCode.HOLDOUT_EXPOSURE_BREACH: CheckState.UNVERIFIED,
        FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL: CheckState.UNVERIFIED,
        FailureCode.UNVERIFIED_REQUIRED_INVARIANT: CheckState.UNVERIFIED,
    }
    explicit_unver = Violation(FailureCode.TRAIN_FIT_FAIL, CheckState.UNVERIFIED, "holdout:explicit_unver")
    _, merged = merge_stage2a_into([explicit_unver], ho_ist, _FakeS2A())
    _check(merged[FailureCode.CONSERVATION_VIOLATION] == CheckState.PASS, "Stage-2a-only PASS should inherit")
    _check(merged[FailureCode.TRAIN_FIT_FAIL] == CheckState.UNVERIFIED, "Explicit holdout UNVERIFIED must not be overwritten")
    _check(merged[FailureCode.HOLDOUT_EXPOSURE_BREACH] == CheckState.UNVERIFIED, "Holdout breach state must stay UNVERIFIED")
    _check(merged[FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL] == CheckState.UNVERIFIED, "Seal state must stay UNVERIFIED")
    _check(merged[FailureCode.UNVERIFIED_REQUIRED_INVARIANT] == CheckState.UNVERIFIED, "Custom invariant must stay UNVERIFIED")

    # 2) Stage-2a FAIL or UNVERIFIED always dominates
    class _FailS2A(_FakeS2A):
        invariant_states = {
            FailureCode.CONSERVATION_VIOLATION: CheckState.UNVERIFIED,
            FailureCode.ROLLING_FIT_FAIL: CheckState.FAIL,
        }

    _, merged2 = merge_stage2a_into(
        [],
        {FailureCode.CONSERVATION_VIOLATION: CheckState.UNVERIFIED, FailureCode.ROLLING_FIT_FAIL: CheckState.UNVERIFIED},
        _FailS2A(),
    )
    _check(merged2[FailureCode.CONSERVATION_VIOLATION] == CheckState.UNVERIFIED, "Stage-2a UNVERIFIED must stay UNVERIFIED")
    _check(merged2[FailureCode.ROLLING_FIT_FAIL] == CheckState.FAIL, "Stage-2a FAIL must stay FAIL")


# ---------------------------------------------------------------------------
# 2. Stage-1 Sealing Hardening (v3/v5_stage1.py)
# ---------------------------------------------------------------------------


def test_stage1_drops_holdout_only_unseen_strata_and_records_in_receipt(tmp_path: Path) -> None:
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    rows: list[dict[str, Any]] = []
    for yr in range(2015, 2025):
        for st in ("S_A", "S_B"):
            rows.append({"period": yr, "stratum": st, "cases": 100.0 + yr - 2015})
    # Unseen stratum S_ONLY_HO appears strictly in holdout years (2023-2024), never in 2015-2022
    rows.append({"period": 2024, "stratum": "S_ONLY_HO", "cases": 999.0})
    _write_stage1_staging(stg, obs_df=pd.DataFrame(rows))

    spec_p = seal_stage1_acquisition(stg, app, state, vault)
    hold_df = pd.read_csv(vault / "holdout.csv")
    vis_df = pd.read_csv(app / "data_collected" / "observations.csv")
    _check(set(hold_df["stratum"].unique()) == {"S_A", "S_B"}, f"Unseen stratum leaked into holdout: {hold_df}")
    _check("S_ONLY_HO" not in set(vis_df["stratum"].unique()), "Holdout stratum must not appear in visible data")
    receipt = json.loads((state / "stage1_seal_receipt.json").read_text(encoding="utf-8"))
    _check(receipt["dropped_holdout_only_strata"] == ["S_ONLY_HO"], f"Receipt missing dropped strata: {receipt}")
    _check(receipt["dropped_holdout_only_rows"] == 1, f"Receipt row count wrong: {receipt}")
    bundle = load_v5_study_bundle(spec_p, app_dir=app, state_dir=state)
    _check(bundle.holdout_config.obs_holdout_df is None, "Bundle must keep holdout truth lazy in vault")
    _check(Path(bundle.holdout_config.holdout_csv_path).resolve() == (vault / "holdout.csv").resolve(), "Holdout vault path mismatch")


def test_stage1_fails_closed_when_all_holdout_strata_are_unseen(tmp_path: Path) -> None:
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    rows = [{"period": yr, "stratum": "S_TRAIN", "cases": 100.0} for yr in range(2015, 2023)] + [
        {"period": yr, "stratum": "S_NEW_ONLY", "cases": 200.0} for yr in (2023, 2024)
    ]
    _write_stage1_staging(stg, obs_df=pd.DataFrame(rows))
    with pytest.raises(SchemaError, match="no strata present in pre-holdout"):
        seal_stage1_acquisition(stg, app, state, vault)
    _check(not (vault / "holdout.csv").exists(), "Failed seal must not leave vault/holdout.csv")


def test_stage1_policy_horizon_and_probe_horizon_separate_from_empirical_splits(tmp_path: Path) -> None:
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    obs_df = pd.DataFrame({"period": list(range(2015, 2025)), "cases": [100.0 + 5.0 * i for i in range(10)]})
    prop = {
        "targets": ["cases"],
        "scenarios": ["baseline", "arm_a"],
        "baseline_scenario": "baseline",
        "active_scenario": "arm_a",
        "claim_ids": ["c1"],
        "policy_claim_ids": ["c1"],
        "probe_levers": [["L1", None]],
        "periods_per_year": 1.0,
        "discount_rate": 0.03,
        "holdout_periods": 2,
        "rolling_periods": 2,
        "probe_horizon": 6,
        "policy_horizon": 12,
        "driver_mode": "frozen_at_origin",
    }
    _write_stage1_staging(stg, obs_df=obs_df, proposal=prop)
    spec_p = seal_stage1_acquisition(stg, app, state, vault)
    bundle = load_v5_study_bundle(spec_p, app_dir=app, state_dir=state)
    _check(bundle.stage2a_config.origin == 2020 and bundle.stage2a_config.horizon == 6, "probe_horizon not applied")
    _check(bundle.holdout_config.origin == 2022 and bundle.holdout_config.horizon == 12, "policy_horizon not applied")
    _check(len(pd.read_csv(state / "host_spec" / "obs_rolling.csv")) == 2, "rolling split periods altered")
    _check(len(pd.read_csv(vault / "holdout.csv")) == 2, "holdout split periods altered")

    # Reject policy_horizon < holdout_periods or probe_horizon < rolling_periods
    for bad_key, bad_val in (("policy_horizon", 1), ("probe_horizon", 1)):
        stg2 = tmp_path / f"stg_{bad_key}"
        _write_stage1_staging(stg2, obs_df=obs_df, proposal={**prop, bad_key: bad_val})
        with pytest.raises(SchemaError, match=bad_key):
            seal_stage1_acquisition(stg2, tmp_path / f"a_{bad_key}", tmp_path / f"s_{bad_key}", tmp_path / f"v_{bad_key}")


def test_stage1_prompt_includes_horizon_baseline_and_probe_lever_guidance(tmp_path: Path) -> None:
    prompt = build_stage1_acquisition_prompt("Evaluate intervention.", tmp_path / "stage")
    _check(len(prompt.encode("utf-8")) <= 2500, f"Stage-1 prompt exceeded 2500B: {len(prompt.encode('utf-8'))}")
    for tok in ("policy_horizon", "probe_horizon", "factual/historical", "active_scenario", "probe_levers"):
        _check(tok in prompt, f"Missing prompt guidance token: {tok}")


def test_stage1_canonicalizes_whitespace_and_leading_zero_strata_consistently(tmp_path: Path) -> None:
    """P2-1 regression: whitespace & numeric-looking leading-zero strata stay consistent across visible/vault/load."""
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    rows: list[dict[str, Any]] = []
    for yr in range(2015, 2023):
        rows.append({"period": yr, "stratum": " 001 ", "cases": 100.0 + yr - 2015})
        rows.append({"period": yr, "stratum": " ALPHA ", "cases": 50.0 + yr - 2015})
    # Holdout years only contain " 001 " (would coerce to int 1 without dtype=str!) + unseen " 999 "
    rows.append({"period": 2023, "stratum": " 001 ", "cases": 120.0})
    rows.append({"period": 2024, "stratum": " 001 ", "cases": 130.0})
    rows.append({"period": 2024, "stratum": " 999 ", "cases": 777.0})
    _write_stage1_staging(stg, obs_df=pd.DataFrame(rows))

    spec_p = seal_stage1_acquisition(stg, app, state, vault)
    bundle = load_v5_study_bundle(spec_p, app_dir=app, state_dir=state)
    _check(set(bundle.stage2a_config.obs_train_df["stratum"].tolist()) == {"001", "ALPHA"}, "Train strata not normalized")
    ho_df, _, _ = load_sealed_snapshot_bundle(vault, holdout_csv_path=bundle.holdout_config.holdout_csv_path)
    _check(ho_df is not None and ho_df["stratum"].tolist() == ["001", "001"], f"Holdout strata coerced/corrupted: {ho_df}")


def test_stage1_rejects_filtering_that_erases_an_entire_holdout_period(tmp_path: Path) -> None:
    """P2-2 regression: dropping unseen strata that eliminates a whole holdout period fails closed."""
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    rows = [{"period": yr, "stratum": "S_A", "cases": 100.0} for yr in range(2015, 2024)] + [
        {"period": 2024, "stratum": "S_UNSEEN_ONLY", "cases": 250.0},
    ]
    _write_stage1_staging(stg, obs_df=pd.DataFrame(rows))
    with pytest.raises(SchemaError, match="dropped entire holdout period"):
        seal_stage1_acquisition(stg, app, state, vault)


def test_stage1_gapped_integer_periods_validate_against_actual_span(tmp_path: Path) -> None:
    """P2-3 regression: gapped integer periods require horizon >= elapsed span, not just period count."""
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    # Train: 1..6 (6 periods); Rolling: 7, 10 (origin=6 -> span=4); Holdout: 11, 14 (holdout_origin=10 -> span=4)
    obs_df = pd.DataFrame({"period": [1, 2, 3, 4, 5, 6, 7, 10, 11, 14], "cases": [100.0 + i for i in range(10)]})
    _write_stage1_staging(stg, obs_df=obs_df)
    spec_p = seal_stage1_acquisition(stg, app, state, vault)
    bundle = load_v5_study_bundle(spec_p, app_dir=app, state_dir=state)
    _check(bundle.stage2a_config.origin == 6 and bundle.stage2a_config.horizon == 4, f"Bad rolling span: {bundle.stage2a_config}")
    _check(bundle.holdout_config.origin == 10 and bundle.holdout_config.horizon == 4, f"Bad holdout span: {bundle.holdout_config}")

    # Explicit horizon < span MUST fail closed even when >= period count (2)
    base_prop = {
        "targets": ["cases"], "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
        "active_scenario": "arm_a", "claim_ids": ["c1"], "policy_claim_ids": ["c1"],
        "probe_levers": [["L1", None]], "periods_per_year": 1.0, "discount_rate": 0.03,
        "holdout_periods": 2, "rolling_periods": 2, "driver_mode": "frozen_at_origin",
    }
    for bad_k in ("probe_horizon", "policy_horizon"):
        stg_b = tmp_path / f"stg_gap_{bad_k}"
        _write_stage1_staging(stg_b, obs_df=obs_df, proposal={**base_prop, bad_k: 2})
        with pytest.raises(SchemaError, match=bad_k):
            seal_stage1_acquisition(stg_b, tmp_path / f"ag_{bad_k}", tmp_path / f"sg_{bad_k}", tmp_path / f"vg_{bad_k}")
