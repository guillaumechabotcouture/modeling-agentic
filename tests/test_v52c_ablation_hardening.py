"""Regression tests for v5.2c Tier-1 empirical hardening & Codex P1/P2 audit fixes (100% synthetic).

Covers:
1. Multi-step carry-forward persistence on oscillating open-loop train (no lag-1 oracle trap)
2. Origin carry-forward persistence (`origin_obs_df` + explicit `origin`): global cutoff,
   zero forecast-window fallback, int/float column-native dtypes, duplicate/all-NaN/bool/non-finite
   origin history validation, and invalid/mixed period structured schema violations
3. Pre-holdout observation merging (`obs_train + obs_rolling`) in `load_v5_study_bundle`:
   schema validation, conflict rejection, NaN-fill, deterministic typed sort, and strict
   `<= holdout_origin` slicing preserving holdout fingerprint invariance
4. Stage-5 1-shot brief-render retry: exact diagnostic prompt, corrected template archive,
   unchanged brief, deleted/empty brief, empty `RuntimeError()`, attempt-2 tamper restoration,
   and immediate non-retry blocking on symlink refusal
5. Zone-B `rolling_bakeoff` persistence-ratio parity (numeric strata, zero-denominator targets,
   invalid origin history) and `check_train_fit_local` parity (extra obs cols, configured origin,
   `roll_pred` reuse, DataFrame-valued exogenous drivers, non-DataFrame input validation)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v5_phase2_host_runner import _build_valid_bundle
from v3.error_codes import FailureCode, PolicyThresholds
from v3.host_data import HostData
from v3.host_ledger import compute_holdout_cfg_fingerprint
from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig
from v3.host_scoring import score_predictions
from v3.lib.bakeoff import rolling_bakeoff
from v3.lib.quickstart import check_train_fit_local, render_quickstart
from v3.lib.research_builder import build_harness_addendum
from v3.schema import ManifestV2, SchemaError
from v3.v5_spec import load_v5_study_bundle
from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState


def test_oscillating_open_loop_train_uses_carry_forward_not_lag1_oracle() -> None:
    """Honest open-loop model (WAPE 0.35) on smooth 52-step cyclic train passes carry-forward persistence."""
    pol = PolicyThresholds(train_wape_max=0.65)
    t = np.arange(1, 53)
    y = 100.0 + 90.0 * np.sin(2.0 * np.pi * (t - 1) / 26.0 - np.pi / 2.0)
    obs_df = pd.DataFrame({"period": t, "cases": y})
    pred_rows = [
        {"period": int(p), "draw_id": d, "seed": 0, "cases": float(val) * (1.35 if d == 0 else 0.65 if d == 1 else 1.35)}
        for p, val in zip(t, y)
        for d in range(3)
    ]
    pred_df = pd.DataFrame(pred_rows)

    rep = score_predictions(pred_df, obs_df, split="train", target_cols=["cases"], policy=pol)
    assert rep.pooled_wape == pytest.approx(0.35, rel=1e-6)
    assert rep.persistence_wape is not None and rep.persistence_wape > 0.70
    assert rep.beats_persistence is True
    assert rep.violations == ()


def test_origin_carry_forward_persistence_scores_first_step_and_blocks_future_anchor_leak() -> None:
    """`origin_obs_df` carries forward strictly pre-origin y[origin] across ALL forecast steps."""
    pol = PolicyThresholds()
    origin_obs = pd.DataFrame({
        "period": [2019, 2020, 2021, 2022],
        "stratum": ["A", "A", "A", "A"],
        "cases": [80.0, 100.0, 2.0, 20.0],
    })
    obs_roll = pd.DataFrame({"period": [2021, 2022], "stratum": ["A", "A"], "cases": [2.0, 20.0]})
    pred_roll = pd.DataFrame([
        {"period": 2021, "stratum": "A", "draw_id": 0, "seed": 0, "cases": 25.0},
        {"period": 2022, "stratum": "A", "draw_id": 0, "seed": 0, "cases": 25.0},
    ])
    rep = score_predictions(
        pred_roll, obs_roll, split="rolling", target_cols=["cases"], policy=pol,
        independent_oos=True, origin_obs_df=origin_obs, origin=2020,
    )
    assert rep.pooled_persistence_wape == pytest.approx(178.0 / 22.0, rel=1e-9)
    assert rep.beats_persistence is True
    assert not any(v.subject == "rolling:persistence_skill" for v in rep.violations)

    obs_one = pd.DataFrame({"period": [2021], "stratum": ["A"], "cases": [50.0]})
    pred_one = pd.DataFrame([{"period": 2021, "stratum": "A", "draw_id": 0, "seed": 0, "cases": 60.0}])
    rep_one = score_predictions(
        pred_one, obs_one, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=origin_obs, origin=2020
    )
    assert rep_one.pooled_persistence_wape == pytest.approx(50.0 / 50.0, rel=1e-9)
    assert rep_one.beats_persistence is True


def test_p1_origin_persistence_global_cutoff_no_fallback_int_dtypes_and_invalid_history() -> None:
    """Covers Codex P1-1, P1-2, P1-3, and P2-7 edge cases in `v3/host_scoring.py`."""
    pol = PolicyThresholds()

    # P1-1: Global cutoff & no forecast-window fallback when stratum B lacks an <= origin anchor
    obs_split = pd.DataFrame({
        "period": [2, 3, 3, 4],
        "stratum": ["A", "A", "B", "B"],
        "cases": [100.0, 100.0, 100.0, 200.0],
    })
    pred_split = pd.DataFrame([
        {"period": 2, "stratum": "A", "draw_id": 0, "seed": 0, "cases": 115.0},
        {"period": 3, "stratum": "A", "draw_id": 0, "seed": 0, "cases": 115.0},
        {"period": 3, "stratum": "B", "draw_id": 0, "seed": 0, "cases": 115.0},
        {"period": 4, "stratum": "B", "draw_id": 0, "seed": 0, "cases": 185.0},
    ])
    orig_base = pd.DataFrame({"period": [1], "stratum": ["A"], "cases": [90.0]})
    orig_with_b_p2 = pd.DataFrame({"period": [1, 2], "stratum": ["A", "B"], "cases": [90.0, 5.0]})
    rep_a = score_predictions(
        pred_split, obs_split, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=orig_base, origin=1
    )
    rep_b = score_predictions(
        pred_split, obs_split, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=orig_with_b_p2, origin=1
    )
    # Only stratum A (anchor 90 over [100, 100] -> 20/200 = 0.10) is anchored; B's period-2 truth MUST NOT leak
    # and missing B anchor MUST NOT fall back to B's forecast-window truth!
    assert rep_a.pooled_persistence_wape == pytest.approx(0.10, rel=1e-9)
    assert rep_b.pooled_persistence_wape == pytest.approx(0.10, rel=1e-9)
    assert rep_a.beats_persistence is False
    assert rep_b.beats_persistence is False

    # P1-1b: Leading NaN on second target MUST NOT shift inferred global split cutoff into forecast window
    obs_lead_nan = pd.DataFrame({"period": [2, 3], "t1": [100.0, 100.0], "t2": [np.nan, 100.0]})
    pred_lead_nan = pd.DataFrame([
        {"period": 2, "draw_id": 0, "seed": 0, "t1": 115.0, "t2": 115.0},
        {"period": 3, "draw_id": 0, "seed": 0, "t1": 115.0, "t2": 115.0},
    ])
    orig_lead_nan = pd.DataFrame({"period": [1, 2], "t1": [90.0, 100.0], "t2": [90.0, 5.0]})
    rep_ln = score_predictions(
        pred_lead_nan, obs_lead_nan, split="holdout", target_cols=["t1", "t2"], policy=pol, origin_obs_df=orig_lead_nan
    )
    assert rep_ln.per_target["t2"]["persistence_wape"] == pytest.approx(0.10, rel=1e-9)

    # P1-1c: Explicit origin without origin_obs_df MUST NOT fall back to forecast-window truth!
    rep_no_hist = score_predictions(
        pred_lead_nan, obs_lead_nan, split="holdout", target_cols=["t1"], policy=pol, origin=1
    )
    assert rep_no_hist.pooled_persistence_wape is None

    # P1-2: Column-native int periods with float origin history & int rolling obs (no iterrows int->float coercion!)
    orig_float = pd.DataFrame({"period": [1], "cases": [90.0]})
    obs_int = pd.DataFrame({"period": [2, 3], "cases": [100, 100]})
    pred_int = pd.DataFrame([
        {"period": 2, "draw_id": 0, "seed": 0, "cases": 115.0},
        {"period": 3, "draw_id": 0, "seed": 0, "cases": 115.0},
    ])
    rep_native = score_predictions(
        pred_int, obs_int, split="rolling", target_cols=["cases"], policy=pol,
        independent_oos=True, origin_obs_df=orig_float, origin=1,
    )
    assert rep_native.pooled_persistence_wape == pytest.approx(0.10, rel=1e-9)
    assert rep_native.beats_persistence is False

    # P1-3a: Duplicate AFTER origin ignored cleanly; duplicate AT/BEFORE origin fails validation without fallback!
    orig_dup_after = pd.DataFrame({"period": [1, 2, 2], "cases": [90.0, 100.0, 105.0]})
    rep_dup_after = score_predictions(
        pred_int, obs_int, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=orig_dup_after, origin=1
    )
    assert rep_dup_after.violations == ()
    assert rep_dup_after.pooled_persistence_wape == pytest.approx(0.10, rel=1e-9)

    orig_dup_before = pd.DataFrame({"period": [1, 1], "cases": [90.0, 95.0]})
    rep_dup_before = score_predictions(
        pred_int, obs_int, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=orig_dup_before, origin=1
    )
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and v.subject == "origin:cases" for v in rep_dup_before.violations)
    assert rep_dup_before.pooled_persistence_wape is None

    # P1-3b: All-NaN origin group across strata does NOT collapse to 0.0 (uses prior valid period instead)
    orig_all_nan = pd.DataFrame({
        "period": [0, 0, 1, 1],
        "stratum": ["A", "B", "A", "B"],
        "cases": [40.0, 50.0, np.nan, np.nan],
    })
    rep_nan_anc = score_predictions(
        pred_int, obs_int, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=orig_all_nan, origin=1
    )
    assert rep_nan_anc.violations == ()
    assert rep_nan_anc.pooled_persistence_wape == pytest.approx(0.10, rel=1e-9)

    # P1-3c: Bool origin observations rejected cleanly (never summed as ints!)
    orig_bool = pd.DataFrame({"period": [1, 1], "stratum": ["A", "B"], "cases": [True, False]})
    rep_bool = score_predictions(
        pred_int, obs_int, split="holdout", target_cols=["cases"], policy=pol, origin_obs_df=orig_bool, origin=1
    )
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and v.subject == "origin:cases" for v in rep_bool.violations)

    # P2-7: Invalid/malformed/bool/NaN/overflow periods in obs OR pred produce structured SCHEMA_VALIDATION_ERROR
    for bad_p in (True, float("nan"), float("inf"), "not-a-period"):
        obs_bad = pd.DataFrame({"period": [bad_p], "cases": [10.0]})
        pred_bad = pd.DataFrame([{"period": bad_p, "draw_id": 0, "seed": 0, "cases": 10.0}])
        rep_bad = score_predictions(pred_bad, obs_bad, split="holdout", target_cols=["cases"], policy=pol)
        assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in rep_bad.violations)
    obs_ok_p = pd.DataFrame({"period": [1], "cases": [10.0]})
    pred_bad_p = pd.DataFrame([{"period": "bad", "draw_id": 0, "seed": 0, "cases": 10.0}])
    rep_bp = score_predictions(pred_bad_p, obs_ok_p, split="holdout", target_cols=["cases"], policy=pol)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in rep_bp.violations)
    obs_mix = pd.DataFrame({"period": [1, "2020"], "t1": [10.0, np.nan], "t2": [np.nan, 20.0]})
    pred_mix = pd.DataFrame([
        {"period": 1, "draw_id": 0, "seed": 0, "t1": 10.0, "t2": 20.0},
        {"period": "2020", "draw_id": 0, "seed": 0, "t1": 10.0, "t2": 20.0},
    ])
    rep_mix = score_predictions(pred_mix, obs_mix, split="holdout", target_cols=["t1", "t2"], policy=pol)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in rep_mix.violations)


def test_p2_merge_pre_holdout_schema_conflict_nan_fill_sort_and_origin_slice(tmp_path: Path) -> None:
    """HoldoutEvalConfig pre-holdout merge validates schema/conflicts, fills NaNs, sorts, and slices <= h_origin."""
    spec_dir, vault_dir = tmp_path / "spec", tmp_path / "vault"
    spec_dir.mkdir()
    vault_dir.mkdir()
    pd.DataFrame({"period": [5, 6], "cases": [50.0, 60.0]}).to_csv(vault_dir / "holdout.csv", index=False)

    def _write_and_load(train_df: pd.DataFrame, roll_df: pd.DataFrame, name: str):
        tr_p, ro_p, sp_p = spec_dir / f"tr_{name}.csv", spec_dir / f"ro_{name}.csv", spec_dir / f"sp_{name}.yaml"
        train_df.to_csv(tr_p, index=False)
        roll_df.to_csv(ro_p, index=False)
        sp_p.write_text(
            yaml.safe_dump({
                "origin": 2, "horizon": 2, "holdout_origin": 4, "holdout_horizon": 2,
                "baseline_scenario": "baseline", "scenarios": ["baseline"],
                "obs_train_csv": tr_p.name, "obs_rolling_csv": ro_p.name,
                "obs_holdout_csv": str(vault_dir / "holdout.csv"), "claim_ids": ["c1"],
            }),
            encoding="utf-8",
        )
        return load_v5_study_bundle(sp_p, app_dir=tmp_path / f"app_{name}", state_dir=tmp_path / f"st_{name}")

    # 1. Clean merge with NaN-fill, unsorted input, AND future period 5 (> h_origin=4) int vs float excluded before fingerprint!
    b1 = _write_and_load(
        pd.DataFrame({"period": [2, 1], "cases": [np.nan, 10]}),
        pd.DataFrame({"period": [5, 4, 3, 2], "cases": [100, 40, 30, 20]}),
        "clean_a",
    )
    b2 = _write_and_load(
        pd.DataFrame({"period": [1, 2], "cases": [10.0, np.nan]}),
        pd.DataFrame({"period": [2, 3, 4, 5], "cases": [20.0, 30.0, 40.0, 100.5]}),
        "clean_b",
    )
    assert list(b1.holdout_config.obs_train_df["period"]) == [1, 2, 3, 4]
    assert list(b1.holdout_config.obs_train_df["cases"]) == [10.0, 20.0, 30.0, 40.0]
    assert compute_holdout_cfg_fingerprint(b1.holdout_config, b1.policy) == compute_holdout_cfg_fingerprint(
        b2.holdout_config, b2.policy
    )

    # 2. Column mismatch rejected (never silently discards rolling!)
    with pytest.raises(SchemaError, match="columns differ"):
        _write_and_load(
            pd.DataFrame({"period": [1, 2], "cases": [10.0, 20.0]}),
            pd.DataFrame({"period": [3, 4], "cases": [30.0, 40.0], "extra": [1.0, 2.0]}),
            "col_mismatch",
        )

    # 3. Conflicting duplicate value rejected!
    with pytest.raises(SchemaError, match="Conflicting"):
        _write_and_load(
            pd.DataFrame({"period": [1, 2], "cases": [10.0, 20.0]}),
            pd.DataFrame({"period": [2, 3], "cases": [25.0, 30.0]}),
            "conflict",
        )


def _run_pub_workflow(tmp_path: Path, name: str, publisher_fn) -> tuple[Any, Path]:
    app_dir, state_dir, vault_dir = tmp_path / f"app_{name}", tmp_path / f"st_{name}", tmp_path / f"v_{name}"
    vault_dir.mkdir()
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_dir)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)
    s2a_cfg = Stage2aEvalConfig(
        origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
        obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
        claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60, max_ppc_draws=8,
    )
    ho_cfg = HoldoutEvalConfig(
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
        timeout_s=60, max_eval_draws=8,
    )
    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=s2a_cfg, holdout_config=ho_cfg, max_repair_rounds=0, parallel_branches=1,
    )
    res = V5Workflow(
        wf_cfg,
        builder_fn=lambda p, d, t: {"tag": t},
        critic_fn=lambda p, d, dg: [],
        publisher_fn=publisher_fn,
    ).run()
    return res, app_dir


def test_stage5_publisher_retry_diagnostics_archive_and_fail_closed_edges(tmp_path: Path) -> None:
    """Covers Codex P1-4, P2-6, and P3-2 Stage-5 brief-render retry cases."""
    # 1. Happy 1-shot retry: exact diagnostic prompt + updated archive + PUBLISHED
    prompts: list[str] = []

    def pub_recover(prompt: str, work_dir: Path) -> dict[str, Any]:
        prompts.append(prompt)
        bp = work_dir / "output" / "publication_brief.md"
        if len(prompts) == 1:
            bp.write_text("Verdict: {{R:decision:verdict}}.\n*Footnote: `{{R:bogus_key}}`.*\n", encoding="utf-8")
        else:
            bp.write_text("Verdict: {{R:decision:verdict}}.\n*Footnote: see host_numbers.json.*\n", encoding="utf-8")
        return {"ok": True}

    res_ok, app_ok = _run_pub_workflow(tmp_path, "recover", pub_recover)
    assert len(prompts) == 2
    assert "Fix ONLY these brief token errors" in prompts[1] and "R:bogus_key" in prompts[1]
    assert res_ok.final_state == WorkflowState.PUBLISHED
    assert "{{R:" not in (app_ok / "output" / "publication_brief.md").read_text(encoding="utf-8")
    tpl_txt = (app_ok / "output" / "publication_brief.template.md").read_text(encoding="utf-8")
    assert "R:bogus_key" not in tpl_txt and "{{R:decision:verdict}}" in tpl_txt

    # 2. Unchanged brief on attempt 2 -> BLOCKED
    calls_unchanged: list[int] = []

    def pub_unchanged(prompt: str, work_dir: Path) -> dict[str, Any]:
        calls_unchanged.append(1)
        if len(calls_unchanged) == 1:
            (work_dir / "output" / "publication_brief.md").write_text("Bad: {{R:bogus_key}}\n", encoding="utf-8")
        return {"ok": True}

    res_u, _ = _run_pub_workflow(tmp_path, "unchanged", pub_unchanged)
    assert len(calls_unchanged) == 2 and res_u.final_state == WorkflowState.BLOCKED

    # 3. P1-4a: Deleting OR truncating brief on attempt 2 -> BLOCKED (never PUBLISHED!)
    for mode in ("delete", "empty"):
        calls_m: list[int] = []

        def pub_wipe(prompt: str, work_dir: Path, _m: str = mode, _c: list[int] = calls_m) -> dict[str, Any]:
            _c.append(1)
            bp = work_dir / "output" / "publication_brief.md"
            if len(_c) == 1:
                bp.write_text("Bad: {{R:bogus_key}}\n", encoding="utf-8")
            elif _m == "delete":
                bp.unlink()
            else:
                bp.write_text("   \n", encoding="utf-8")
            return {"ok": True}

        res_m, _ = _run_pub_workflow(tmp_path, f"wipe_{mode}", pub_wipe)
        assert len(calls_m) == 2 and res_m.final_state == WorkflowState.BLOCKED

    # 4. P1-4b: Empty RuntimeError() raised after writing valid brief -> BLOCKED!
    def pub_empty_exc(prompt: str, work_dir: Path) -> dict[str, Any]:
        (work_dir / "output" / "publication_brief.md").write_text("Verdict: {{R:decision:verdict}}\n", encoding="utf-8")
        raise RuntimeError()

    res_exc, _ = _run_pub_workflow(tmp_path, "empty_exc", pub_empty_exc)
    assert res_exc.final_state == WorkflowState.BLOCKED

    # 5. Tampering with locked host_numbers.json on attempt 2 -> restored & BLOCKED
    calls_tamper: list[int] = []
    orig_nums: list[str] = []

    def pub_tamper(prompt: str, work_dir: Path) -> dict[str, Any]:
        calls_tamper.append(1)
        bp = work_dir / "output" / "publication_brief.md"
        np_path = work_dir / "output" / "host_numbers.json"
        if len(calls_tamper) == 1:
            orig_nums.append(np_path.read_text(encoding="utf-8"))
            bp.write_text("Bad: {{R:bogus_key}}\n", encoding="utf-8")
        else:
            bp.write_text("Verdict: {{R:decision:verdict}}\n", encoding="utf-8")
            np_path.write_text('{"tampered": true}\n', encoding="utf-8")
        return {"ok": True}

    res_t, app_t = _run_pub_workflow(tmp_path, "tamper", pub_tamper)
    assert len(calls_tamper) == 2 and res_t.final_state == WorkflowState.BLOCKED
    assert (app_t / "output" / "host_numbers.json").read_text(encoding="utf-8") == orig_nums[0]

    # 6. P2-6: Symlink refusal on attempt 1 -> immediate BLOCKED with ZERO retry!
    calls_sym: list[int] = []
    ext_file = tmp_path / "ext_brief.md"
    ext_file.write_text("Verdict: {{R:decision:verdict}}\n", encoding="utf-8")

    def pub_symlink(prompt: str, work_dir: Path) -> dict[str, Any]:
        calls_sym.append(1)
        (work_dir / "output" / "publication_brief.md").symlink_to(ext_file)
        return {"ok": True}

    res_sym, _ = _run_pub_workflow(tmp_path, "symlink", pub_symlink)
    assert len(calls_sym) == 1 and res_sym.final_state == WorkflowState.BLOCKED

    # 7. First-attempt whitespace-only brief from configured publisher -> BLOCKED (no silent empty brief!)
    def pub_blank(prompt: str, work_dir: Path) -> dict[str, Any]:
        (work_dir / "output" / "publication_brief.md").write_text("  \n\t ", encoding="utf-8")
        return {"ok": True}

    res_blank, _ = _run_pub_workflow(tmp_path, "blank_brief", pub_blank)
    assert res_blank.final_state == WorkflowState.BLOCKED


def test_p2_bakeoff_persistence_ratio_and_check_train_fit_local_parity(tmp_path: Path) -> None:
    """Covers Codex P2-3 (bakeoff ratio parity) and P2-4/P2-5 (`check_train_fit_local` parity)."""
    # P2-3: Numeric strata + zero-denominator second target -> exact host-comparable ratio (not distorted!)
    orig_df = pd.DataFrame({
        "period": [2020, 2020],
        "stratum": [1, 2],
        "cases": [100.0, 200.0],
        "zero_t": [5.0, 5.0],
    })
    roll_obs = pd.DataFrame({
        "period": [2021, 2021],
        "stratum": [1, 2],
        "cases": [110.0, 190.0],
        "zero_t": [0.0, 0.0],  # denominator == 0 -> excluded from persistence ratio just like host_scoring!
    })
    # On `cases`: persistence error = |100-110| + |200-190| = 20; model error = |130-110| + |170-190| = 40 -> ratio = 2.0!
    # On `zero_t`: model error = 0, persistence error = 10, denom = 0 -> MUST NOT dilute cases ratio!
    cand = pd.DataFrame([
        {"period": 2021, "stratum": 1, "draw_id": 0, "seed": 0, "cases": 130.0, "zero_t": 0.0},
        {"period": 2021, "stratum": 2, "draw_id": 0, "seed": 0, "cases": 170.0, "zero_t": 0.0},
    ])
    bo = rolling_bakeoff(
        {"h1": cand}, roll_obs, target_cols=["cases", "zero_t"], origin_obs_df=orig_df, origin=2020
    )
    assert bo["winner"] == "h1"
    assert bo["candidates"]["h1"]["persistence_ratio"] == pytest.approx(2.0, rel=1e-4)
    assert bo["candidates"]["h1"]["beats_persistence"] is False

    # P2-3b: Malformed period in candidate returns valid=False cleanly without raising SchemaError!
    bad_cand = pd.DataFrame([{"period": "bad-period", "stratum": 1, "draw_id": 0, "seed": 0, "cases": 100.0, "zero_t": 0.0}])
    bo_bad = rolling_bakeoff({"bad": bad_cand}, roll_obs, target_cols=["cases", "zero_t"])
    assert bo_bad["winner"] is None and bo_bad["candidates"]["bad"]["valid"] is False

    # Package-level re-export & dmb_format authoritative beats_persistence
    import v3.lib
    from v3.lib.dmb_format import cal_fit_row

    assert v3.lib.check_train_fit_local is check_train_fit_local
    row_auth = cal_fit_row("rolling", "overall", {"pooled_wape": 0.15, "persistence_wape": 0.25, "beats_persistence": False})
    assert row_auth["beats_persistence"] == "false"

    # P2-4 & P2-5: check_train_fit_local parity
    app_dir = tmp_path / "app"
    obs_train, _, _ = _build_valid_bundle(app_dir)
    manifest = ManifestV2.from_yaml_file(app_dir / "output" / "manifest.yaml")
    draws_df = pd.DataFrame({"rate": [1.0, 1.01, 0.99, 1.0]})

    class _DummyModel:
        def forecast_batch(self, draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
            rows = []
            for d_i in range(len(draws)):
                for s in seeds:
                    for step in range(1, int(horizon) + 1):
                        p = int(origin) + step
                        sub = obs_train.loc[obs_train["period"] == p, "cases"]
                        val = float(sub.iloc[0]) if not sub.empty else 100.0
                        rows.append({
                            "scenario": scenarios[0], "draw_id": d_i, "seed": s, "period": p,
                            "cases": val * 1.02, "dalys": 1.0, "doses": 0.0, "gross_cost": 0.0,
                            "net_cost": 0.0, "min_state": 1.0, "ledger_residual": 0.0,
                        })
            return pd.DataFrame(rows)

    # Normal pass
    chk = check_train_fit_local(_DummyModel(), manifest, draws_df, HostData(obs_train), obs_train, baseline_scenario="baseline")
    assert chk["ok"] is True and chk["origin"] == 0 and chk["horizon"] == 4
    assert chk["pooled_wape"] == pytest.approx(0.02, rel=1e-6)

    # P2-4a: Extra obs column omitted by model -> local check FAILS (matching host_runner._run_train_ppc!)
    obs_extra = obs_train.assign(extra_stream=obs_train["cases"] * 0.5)
    chk_extra = check_train_fit_local(_DummyModel(), manifest, draws_df, HostData(obs_extra), obs_extra, baseline_scenario="baseline")
    assert chk_extra["ok"] is False
    assert any(v["code"] == FailureCode.SCHEMA_VALIDATION_ERROR.value for v in chk_extra["violations"])

    # P2-4b: Explicit configured origin < min(obs_train.period) honored; float kind mismatch fails cleanly!
    chk_cfg = check_train_fit_local(
        _DummyModel(), manifest, draws_df, HostData(obs_train), obs_train,
        baseline_scenario="baseline", origin=-1, horizon=5,
    )
    assert chk_cfg["ok"] is True and chk_cfg["origin"] == -1 and chk_cfg["horizon"] == 5
    chk_bad_orig = check_train_fit_local(
        _DummyModel(), manifest, draws_df, HostData(obs_train), obs_train,
        baseline_scenario="baseline", origin=0.0, horizon=4,
    )
    assert chk_bad_orig["ok"] is False
    assert chk_bad_orig["violations"][0]["code"] == FailureCode.SCHEMA_VALIDATION_ERROR.value

    # P2-4c: roll_pred reuse branch honored
    roll_covering = pd.DataFrame([
        {"scenario": "baseline", "draw_id": 0, "seed": 0, "period": int(p), "cases": float(v) * 1.01}
        for p, v in zip(obs_train["period"], obs_train["cases"])
    ])
    chk_reuse = check_train_fit_local(
        _DummyModel(), manifest, draws_df, HostData(obs_train), obs_train,
        baseline_scenario="baseline", roll_pred=roll_covering,
    )
    assert chk_reuse["ok"] is True and chk_reuse["reused_roll_pred"] is True
    assert chk_reuse["pooled_wape"] == pytest.approx(0.01, rel=1e-6)

    # P2-5a: Empty obs + DataFrame-valued exogenous_drivers works without pandas ambiguous-truth ValueError
    drv_df = pd.DataFrame({"period": [0, 1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    hd_df_drv = HostData(pd.DataFrame({"period": []}), exogenous_drivers=drv_df)
    chk_drv = check_train_fit_local(_DummyModel(), manifest, draws_df, hd_df_drv, obs_train, baseline_scenario="baseline")
    assert chk_drv["ok"] is True

    # P2-5b: Non-DataFrame obs_train_df raises clean ValueError (not AttributeError)
    with pytest.raises(ValueError, match="non-empty DataFrame"):
        check_train_fit_local(_DummyModel(), manifest, draws_df, HostData(obs_train), {"period": [1]}, baseline_scenario="baseline")  # type: ignore[arg-type]

    # Quickstart and harness addenda expose calibration speed guard + check_train_fit_local
    qs = render_quickstart("all")
    assert "ms/eval" in qs and "check_train_fit_local" in qs and "origin_obs_df" in qs
    for mode in ("quickstart", "research_loop", "research_loop_check"):
        phase = "calibrate" if mode == "research_loop_check" else "full"
        add = build_harness_addendum(mode, tag="branch_0", parallel_branches=2, phase=phase)
        assert "ms/eval" in add and "check_train_fit_local" in add
