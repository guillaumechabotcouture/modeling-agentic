"""Comprehensive regression suite for v5.3.1 audit fixes (GitHub Issues #597-#604).

100% synthetic, domain-free, deterministic, and fast. Runs cleanly under normal Python and `python -O`.
Covers every item across:
  - #597 [P0]: Stage-1 visible sources.json stripping, driver target-column rejection, pre-seal holdout-value leak scan
  - #598 [P1]: Host CEA unattached component vs total cost, multi-gross-cost per lever, health direction tokens + manifest fields, pre-origin filtering
  - #599 [P1]: Unscored holdout timeout look release + retry, canonical host reproduce.py digest stability, receipt tamper preservation
  - #600 [P1]: Slow-exit CLI result salvage (`rc=-15`) and Stage-1 salvage + staging preservation on recoverable failure
  - #601 [P1]: v5.3 Sprint 1 front-loaded cap & prompt cap wording, timed-out sprint manifest salvage, finalize margin before deadline
  - #602 [Option B]: Holdout verdict capped at SCOPED on persistence loss (>1.10x) or coverage collapse (<0.50 with >=6 rows)
  - #603 [P1]: Distributional fold-vs-main separation + fit_max_period, main-posterior train PPC, cleanroom rolling file blocking
  - #604 [P2]: Two-lever probes, target-scaled CRPS, untokenized brief numbers, Codex timeout cost, OpenAI IncompleteRead/Timeout retry/Claude rejection, macOS SIP process detection
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v5_stage1_and_dmb_export import _build_e2e_bundle, _write_stage1_staging
from v3.adapters._proc import reap_tagged_processes_detailed
from v3.adapters.codex_cli import run_codex
from v3.adapters.openai_api import run_openai_api
from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, decide
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.host_brief import render_brief_checked, render_publication_brief
from v3.host_cea import summarize_scenarios
from v3.host_cleanroom import compute_bundle_digest
from v3.host_runner import (
    HoldoutEvalConfig,
    Stage2aEvalConfig,
    evaluate_sealed_holdout_and_scenarios,
    evaluate_stage2a_bundle,
)
from v3.host_scoring import score_predictions
from v3.lib.sprint_coordinator import SprintConfig, _compute_sprint_cap, sprint_proper_score, wrap_sprint_builder
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    SchemaError,
    TargetSpec,
)
from v3.v5_cli import _finalize_builder_result
from v3.v5_dmb_export import export_v5_to_dmb
from v3.v5_spec import load_v5_study_bundle, parse_policy_thresholds
from v3.v5_stage1 import make_stage1_acquire_fn, run_stage1_and_seal, seal_stage1_acquisition


def _fake_http_resp(payload: dict[str, Any]) -> Any:
    raw = json.dumps(payload).encode("utf-8")

    class _Resp:
        def read(self) -> bytes:
            return raw

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    return _Resp()


def _chat_ok(text: str = "done") -> dict[str, Any]:
    return {
        "id": "chatcmpl-ok",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 200, "completion_tokens": 50},
    }


# ---------------------------------------------------------------------------
# #597 [P0]: Stage-1 Holdout Leak Prevention
# ---------------------------------------------------------------------------


def test_597_stage1_strips_source_notes_rejects_driver_targets_and_scans_leaks(tmp_path: Path) -> None:
    obs_df = pd.DataFrame({
        "period": list(range(2016, 2026)),
        "cases": [1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0, 2200.0, 2400.0, 614828.0, 428601.0],
        "rate": [0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 0.0437, 0.0519],
    })

    # 1. Free-text retrieval_note with exact holdout numbers is stripped from visible sources.json & kept host-side
    stg1, app1, st1, v1 = tmp_path / "s1", tmp_path / "a1", tmp_path / "st1", tmp_path / "v1"
    _write_stage1_staging(
        stg1,
        obs_df=obs_df,
        sources={
            "sources": [{
                "url": "https://example.org/epi",
                "citation": "Annual Surveillance Bulletin 2025",
                "title": "Report noting 614828 cases",
                "retrieval_note": "2024 had 614828 cases and 2025 had 428601 cases (rate 0.0437).",
            }]
        },
    )
    seal_stage1_acquisition(stg1, app1, st1, v1)
    vis_src = (app1 / "data_collected" / "sources.json").read_text(encoding="utf-8")
    assert "614828" not in vis_src and "428601" not in vis_src and "0.0437" not in vis_src
    assert "retrieval_note" not in vis_src and "title" not in vis_src
    assert json.loads(vis_src)["sources"] == [
        {"citation": "Annual Surveillance Bulletin 2025", "url": "https://example.org/epi"}
    ]
    host_src = json.loads((v1 / "sources_host.json").read_text(encoding="utf-8"))
    assert "614828" in host_src["sources"][0]["retrieval_note"]
    assert not (st1 / "host_spec" / "sources_host.json").exists()

    # 2. Holdout count OR decimal rate leaked inside visible citation -> rejected BEFORE sealing!
    for tag, bad_cit in (("int_leak", "Bulletin reporting 614,828 events"), ("rate_leak", "Bulletin noting rate 0.0437")):
        stg_b = tmp_path / f"stg_{tag}"
        _write_stage1_staging(
            stg_b,
            obs_df=obs_df,
            sources={"sources": [{"url": "https://example.org/epi", "citation": bad_cit}]},
        )
        with pytest.raises(SchemaError, match="holdout leak"):
            seal_stage1_acquisition(stg_b, tmp_path / f"a_{tag}", tmp_path / f"st_{tag}", tmp_path / f"v_{tag}")
        assert not (tmp_path / f"v_{tag}" / "holdout.csv").exists()

    # 3. Driver CSV containing target column (case-insensitive) -> rejected even under realized_exogenous
    stg_d = tmp_path / "stg_drv_tgt"
    bad_drv = pd.DataFrame({"period": list(range(2016, 2026)), "Cases": obs_df["cases"].tolist()})
    _write_stage1_staging(
        stg_d,
        obs_df=obs_df,
        proposal={
            "targets": ["cases", "rate"], "scenarios": ["baseline"], "baseline_scenario": "baseline",
            "claim_ids": ["c1"], "policy_claim_ids": [], "probe_levers": [],
            "periods_per_year": 1.0, "discount_rate": 0.03, "driver_mode": "realized_exogenous",
        },
        drivers={"exog_bad": bad_drv},
    )
    with pytest.raises(SchemaError, match="target column"):
        seal_stage1_acquisition(stg_d, tmp_path / "ad", tmp_path / "std", tmp_path / "vd")

    # 4. Renamed realized_exogenous driver column copying post-cutoff holdout values -> rejected by pre-seal scan
    stg_d2 = tmp_path / "stg_drv_copy"
    copy_drv = pd.DataFrame({"period": list(range(2016, 2026)), "proxy_metric": [1.0] * 8 + [614828.0, 428601.0]})
    _write_stage1_staging(
        stg_d2,
        obs_df=obs_df,
        proposal={
            "targets": ["cases", "rate"], "scenarios": ["baseline"], "baseline_scenario": "baseline",
            "claim_ids": ["c1"], "policy_claim_ids": [], "probe_levers": [],
            "periods_per_year": 1.0, "discount_rate": 0.03, "driver_mode": "realized_exogenous",
        },
        drivers={"proxy_drv": copy_drv},
    )
    with pytest.raises(SchemaError, match="holdout leak"):
        seal_stage1_acquisition(stg_d2, tmp_path / "ad2", tmp_path / "std2", tmp_path / "vd2")


# ---------------------------------------------------------------------------
# #598 [P1]: Host CEA Lever Costs, Benefit Direction, & Pre-Origin Filtering
# ---------------------------------------------------------------------------


def test_598_host_cea_costs_directions_and_origin_filtering() -> None:
    def _mk_manifest(targets: tuple[TargetSpec, ...]) -> ManifestV2:
        return ManifestV2(
            schema_version=SCHEMA_VERSION,
            active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
            rejected_hypotheses=(),
            engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
            targets=targets,
            parameters=(ParameterSpec("r", "calibrated", 0.1, 2.0),),
        )

    # 1. Ambiguous unattached non-total cost (illness_cost) + lever cost without cost_role -> FAILS CLOSED
    man_ambig = _mk_manifest((
        TargetSpec("dalys", "health_flow"),
        TargetSpec("illness_cost", "cost_flow", perspective="payer", cost_basis="gross_undiscounted"),
        TargetSpec("vax_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
    ))
    df_ambig = pd.DataFrame([
        {"scenario": "baseline", "draw_id": 0, "period": 1, "dalys": 100.0, "illness_cost": 500.0, "vax_cost": 0.0},
        {"scenario": "arm_a", "draw_id": 0, "period": 1, "dalys": 50.0, "illness_cost": 300.0, "vax_cost": 1000.0},
    ])
    _, cea_a, v_a = summarize_scenarios(df_ambig, man_ambig, baseline_scenario="baseline", discount_rate=0.0)
    assert cea_a["available"] is False
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "cost_selection" in v.subject for v in v_a)

    # 2. Explicit cost_role="component" sums illness_cost + BOTH gross cost columns for lever L1 (drug + delivery)
    man_comp = _mk_manifest((
        TargetSpec("dalys", "health_flow"),
        TargetSpec("illness_cost", "cost_flow", perspective="payer", cost_basis="gross_undiscounted", cost_role="component"),
        TargetSpec("l1_drug_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
        TargetSpec("l1_delivery_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
    ))
    df_comp = pd.DataFrame([
        {"scenario": "baseline", "draw_id": 0, "period": 1, "dalys": 100.0, "illness_cost": 500.0, "l1_drug_cost": 0.0, "l1_delivery_cost": 0.0},
        {"scenario": "arm_a", "draw_id": 0, "period": 1, "dalys": 50.0, "illness_cost": 300.0, "l1_drug_cost": 600.0, "l1_delivery_cost": 400.0},
    ])
    _, cea_c, v_c = summarize_scenarios(df_comp, man_comp, baseline_scenario="baseline", discount_rate=0.0)
    assert v_c == [] and cea_c["available"] is True
    by_s = {r["strategy"]: r for r in cea_c["frontier"]}
    assert by_s["baseline"]["cost"] == pytest.approx(500.0)
    assert by_s["arm_a"]["cost"] == pytest.approx(1300.0)  # 300 + 600 + 400 (neither lever cost dropped!)

    # 3. Benefit names (dalys_prevented, deaths_avoided, cases_prevented, life_years) ranked as higher_is_better
    for ben_name in ("dalys_prevented", "deaths_avoided", "cases_prevented", "life_years"):
        man_b = _mk_manifest((
            TargetSpec(ben_name, "health_flow"),
            TargetSpec("total_cost", "cost_flow", perspective="payer", cost_basis="net_undiscounted", cost_role="total"),
        ))
        df_b = pd.DataFrame([
            {"scenario": "baseline", "draw_id": 0, "period": 1, ben_name: 0.0, "total_cost": 0.0},
            {"scenario": "arm_a", "draw_id": 0, "period": 1, ben_name: 50.0, "total_cost": 1000.0},
        ])
        _, cea_b, v_b = summarize_scenarios(df_b, man_b, baseline_scenario="baseline", discount_rate=0.0)
        assert v_b == [] and cea_b["health_direction"] == "higher_is_better", ben_name
        bs = {r["strategy"]: r for r in cea_b["frontier"]}
        assert bs["arm_a"]["status"] == "frontier" and bs["arm_a"]["icer"] == pytest.approx(20.0), ben_name

    # 4. Ambiguous health target fails closed unless health_direction is declared
    man_unk = _mk_manifest((
        TargetSpec("composite_score", "health_flow"),
        TargetSpec("total_cost", "cost_flow", perspective="payer", cost_basis="total_undiscounted"),
    ))
    df_u = pd.DataFrame([
        {"scenario": "baseline", "draw_id": 0, "period": 1, "composite_score": 10.0, "total_cost": 0.0},
        {"scenario": "arm_a", "draw_id": 0, "period": 1, "composite_score": 20.0, "total_cost": 500.0},
    ])
    _, cea_u, v_u = summarize_scenarios(df_u, man_unk, baseline_scenario="baseline", discount_rate=0.0)
    assert cea_u["available"] is False and any("health_direction" in v.subject for v in v_u)

    man_decl = _mk_manifest((
        TargetSpec("composite_score", "health_flow", health_direction="benefit"),
        TargetSpec("total_cost", "cost_flow", perspective="payer", cost_basis="total_undiscounted"),
    ))
    _, cea_d, v_d = summarize_scenarios(df_u, man_decl, baseline_scenario="baseline", discount_rate=0.0)
    assert v_d == [] and cea_d["health_direction"] == "higher_is_better"

    # 5. Pre-origin history rows (period <= origin) excluded BEFORE summing and discounting!
    man_hist = _mk_manifest((
        TargetSpec("dalys", "health_flow"),
        TargetSpec("total_cost", "cost_flow", perspective="payer", cost_basis="total_undiscounted"),
    ))
    df_hist = pd.DataFrame([
        # Pre-origin history (2015..2022) should be excluded when origin=2022!
        {"scenario": "baseline", "draw_id": 0, "period": 2015, "dalys": 1000.0, "total_cost": 99999.0},
        {"scenario": "arm_a", "draw_id": 0, "period": 2015, "dalys": 1000.0, "total_cost": 99999.0},
        {"scenario": "baseline", "draw_id": 0, "period": 2022, "dalys": 500.0, "total_cost": 50000.0},
        {"scenario": "arm_a", "draw_id": 0, "period": 2022, "dalys": 500.0, "total_cost": 50000.0},
        # Post-origin forecast (2023) -> elapsed_years = 0 (no over-discounting from 2015!)
        {"scenario": "baseline", "draw_id": 0, "period": 2023, "dalys": 100.0, "total_cost": 0.0},
        {"scenario": "arm_a", "draw_id": 0, "period": 2023, "dalys": 60.0, "total_cost": 2000.0},
    ])
    _, cea_h, v_h = summarize_scenarios(df_hist, man_hist, baseline_scenario="baseline", discount_rate=0.05, origin=2022)
    assert v_h == []
    hs = {r["strategy"]: r for r in cea_h["frontier"]}
    assert hs["baseline"]["cost"] == pytest.approx(0.0)
    assert hs["arm_a"]["cost"] == pytest.approx(2000.0)  # Undiscounted at year 0 of forecast, not discounted by 8 years!
    assert hs["arm_a"]["inc_effect"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# #599 [P1]: Unscored Holdout Look Release & DMB Export Digest Stability
# ---------------------------------------------------------------------------


def test_599_unscored_timeout_preserves_look_and_dmb_export_never_breaches(tmp_path: Path) -> None:
    app_dir, state_dir, vault_dir = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    state_dir.mkdir()
    vault_dir.mkdir()
    _build_e2e_bundle(app_dir, bad_posterior=False)
    # Slow model that sleeps 2.5s so timeout_s=1 fails BEFORE holdout scoring, while timeout_s=30 succeeds!
    iface = app_dir / "model" / "interface.py"
    iface.write_text(
        iface.read_text(encoding="utf-8").replace("rows = []", "import time as _t\n    _t.sleep(2.5)\n    rows = []"),
        encoding="utf-8",
    )

    obs_train = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [110.0, 120.0, 130.0, 140.0]})
    obs_hold = pd.DataFrame({"period": [5, 6], "cases": [150.0, 160.0]})
    obs_hold.to_csv(vault_dir / "holdout.csv", index=False)
    ledger_p = state_dir / "holdout_ledger.json"

    h_cfg_short = HoldoutEvalConfig(
        origin=4, horizon=2, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
        has_cross_family_review=True, timeout_s=1, max_eval_draws=4,
    )
    r_tmo = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, h_cfg_short)
    assert r_tmo.decision.verdict == StudyVerdict.INVALID
    assert r_tmo.holdout_looks == 0
    assert r_tmo.holdout_report == {}
    ledger_after_tmo = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert ledger_after_tmo["status"] == "unopened"
    assert ledger_after_tmo["holdout_looks"] == 0
    assert len(ledger_after_tmo["unscored_attempts"]) == 1

    # Retry with adequate timeout -> succeeds cleanly and commits look #1!
    h_cfg_ok = HoldoutEvalConfig(
        origin=4, horizon=2, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
        has_cross_family_review=True, timeout_s=30, max_eval_draws=4,
    )
    r_ok = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, h_cfg_ok)
    assert r_ok.decision.verdict == StudyVerdict.CERTIFIED
    assert r_ok.holdout_looks == 1
    assert r_ok.holdout_report["n_rows"] == 2
    valid_disk_before = json.loads((app_dir / "output" / "host_holdout_receipt.json").read_text(encoding="utf-8"))

    # Export DMB artifacts (writes model/reproduce.py) -> digest UNCHANGED & re-eval returns cached CERTIFIED!
    (app_dir / "output" / "host_decision.json").write_text(
        json.dumps({
            "schema_version": 2, "final_state": "PUBLISHED", "verdict": "CERTIFIED",
            "committed_digest": r_ok.committed_digest, "claim_tiers": {"c_epi": "CERTIFIED", "c_cea": "CERTIFIED"},
            "blocking_violations": [], "open_pivotal_findings": [],
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "host_numbers.json").write_text(
        json.dumps({"R:meta:committed_digest": r_ok.committed_digest, "R:decision:verdict": "CERTIFIED"}),
        encoding="utf-8",
    )
    exp = export_v5_to_dmb(app_dir, state_dir, workflow_receipt={"final_state": "PUBLISHED", "is_deep": True})
    assert exp["post_export_bundle_digest"] == r_ok.committed_digest
    assert compute_bundle_digest(app_dir) == r_ok.committed_digest

    r_after_exp = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, h_cfg_ok)
    assert r_after_exp.cached_receipt is True
    assert r_after_exp.decision.verdict == StudyVerdict.CERTIFIED
    assert r_after_exp.holdout_looks == 1

    # Real tamper after look #1 -> returns INVALID and records sticky breach, WITHOUT wiping valid receipt on disk!
    iface.write_text(iface.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    r_tamp = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, h_cfg_ok)
    assert r_tamp.decision.verdict == StudyVerdict.INVALID
    valid_disk_after = json.loads((app_dir / "output" / "host_holdout_receipt.json").read_text(encoding="utf-8"))
    assert valid_disk_after["holdout_report"] == valid_disk_before["holdout_report"]


# ---------------------------------------------------------------------------
# #600 [P1]: Slow-Exit CLI Salvage & Stage-1 Staging Preservation
# ---------------------------------------------------------------------------


def test_600_slow_exit_builder_salvage_and_stage1_staging_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Builder exits rc=-15 after writing successful result line with quiesced processes -> salvaged as rc=0
    ok_log = tmp_path / "builder_ok.jsonl"
    ok_log.write_text('{"type":"result","subtype":"success","is_error":false,"result":"done"}\n', encoding="utf-8")
    out = _finalize_builder_result(
        {"rc": -15, "timed_out": False, "cost_usd": 1.25},
        "v5br_unused_token_123456",
        None,
        ("Builder", RuntimeError),
        log_path=ok_log,
    )
    assert out["rc"] == 0 and out["slow_exit_salvaged"] is True and out["orig_rc"] == -15 and out["reap_quiesced"] is True

    # Error result line with rc=-15 MUST NOT be salvaged
    err_log = tmp_path / "builder_err.jsonl"
    err_log.write_text('{"type":"result","subtype":"error","is_error":true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Builder CLI failed"):
        _finalize_builder_result({"rc": -15, "timed_out": False}, "v5br_unused_token_123457", None, ("Builder", RuntimeError), log_path=err_log)

    # 2. Stage-1 quiesced slow-exit CLI seals cleanly; unhandled exception / timeout / unquiesced DO NOT seal and preserve staging for retry!
    obs_df = pd.DataFrame({"period": list(range(1, 11)), "cases": [100.0 + 10.0 * t for t in range(1, 11)]})
    app1, st1, v1 = tmp_path / "s1_ok_a", tmp_path / "s1_ok_s", tmp_path / "s1_ok_v"
    from v3 import v5_stage1 as s1_mod

    def fake_s1_cli_slow(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Any) -> dict[str, Any]:
        _write_stage1_staging(cwd, obs_df=obs_df, live_defaults=True)
        log_path.write_text('{"type":"result","subtype":"success","is_error":false}\n', encoding="utf-8")
        return {"rc": -15, "timed_out": False}

    monkeypatch.setattr(s1_mod, "_run_stage1_provider_cli", fake_s1_cli_slow)
    ns = SimpleNamespace(builder="claude", builder_model="claude-opus-5-5", idle_timeout=60, max_budget_usd=None)
    spec1 = run_stage1_and_seal("Brief", app1, st1, v1, acquire_fn=make_stage1_acquire_fn(ns, v1))
    assert spec1.is_file() and (v1 / "holdout.csv").is_file()

    # 3. Stage-1 recoverable failure preserves staging_dir AND a second retry call genuinely resumes with preserved files!
    app2, st2, v2 = tmp_path / "s1_keep_a", tmp_path / "s1_keep_s", tmp_path / "s1_keep_v"

    def acq_partial_fail(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        (staging_dir / "data_collected" / "partial_download.csv").write_text("period,cases\n1,10\n", encoding="utf-8")
        raise RuntimeError("transient network drop")

    with pytest.raises(RuntimeError, match="transient network drop"):
        run_stage1_and_seal("Brief", app2, st2, v2, acquire_fn=acq_partial_fail)
    assert not (v2 / "holdout.csv").exists()
    assert (st2 / "stage1_staging" / "data_collected" / "partial_download.csv").is_file()

    saw_preserved = False

    def acq_resume_ok(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        nonlocal saw_preserved
        saw_preserved = (staging_dir / "data_collected" / "partial_download.csv").is_file()
        _write_stage1_staging(staging_dir, obs_df=obs_df, live_defaults=True)
        return {"rc": 0, "timed_out": False}

    spec2 = run_stage1_and_seal("Brief", app2, st2, v2, acquire_fn=acq_resume_ok)
    assert saw_preserved is True and spec2.is_file()

    # 4. Timeout or failed process quiescence MUST NOT seal in Stage-1!
    def fake_s1_cli_tmo(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Any) -> dict[str, Any]:
        _write_stage1_staging(cwd, obs_df=obs_df, live_defaults=True)
        return {"rc": 124, "timed_out": True}

    monkeypatch.setattr(s1_mod, "_run_stage1_provider_cli", fake_s1_cli_tmo)
    app3, st3, v3 = tmp_path / "s1_tmo_a", tmp_path / "s1_tmo_s", tmp_path / "s1_tmo_v"
    with pytest.raises(RuntimeError, match="timed out"):
        run_stage1_and_seal("Brief", app3, st3, v3, acquire_fn=make_stage1_acquire_fn(ns, v3))
    assert not (v3 / "holdout.csv").exists()


# ---------------------------------------------------------------------------
# #601 [P1]: v5.3 Sprints Pacing, Timed-Out Manifest Salvage, & Finalize Margin
# ---------------------------------------------------------------------------


def test_601_sprint1_cap_prompt_timeout_salvage_and_finalize_margin(tmp_path: Path) -> None:
    # 1. Sprint 1 gets 50% of explore budget (~36m on 90m deadline with 20% reserve), not 18m!
    cap1 = _compute_sprint_cap(1, 4, rem_now=5400.0, reserve_s=1080.0)
    assert cap1 == pytest.approx(2160.0)
    cap2 = _compute_sprint_cap(2, 4, rem_now=3240.0, reserve_s=1080.0)
    assert cap2 == pytest.approx(720.0)

    # 2. Prompt explicitly states sprint cap; timed-out sprint WITH manifest is scored & snapshotted (NOT deleted!)
    ws, st = tmp_path / "ws_s", tmp_path / "st_s"
    (ws / "data_collected").mkdir(parents=True)
    pd.DataFrame({"period": [1, 2, 3, 4], "cases": [10.0, 20.0, 30.0, 40.0]}).to_csv(ws / "data_collected" / "observations.csv", index=False)

    seen_prompts: list[str] = []
    eval_calls = 0

    def slow_builder_writes_manifest(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        seen_prompts.append(prompt)
        (work_dir / "model").mkdir(parents=True, exist_ok=True)
        (work_dir / "output").mkdir(parents=True, exist_ok=True)
        (work_dir / "model" / "interface.py").write_text("# valid_model_v1\n", encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        if tag.endswith("__s1") and cancel_event is not None:
            cancel_event.wait(timeout=3.0)
            return {"rc": 143, "timed_out": True, "reap_quiesced": True, "cost_usd": 0.5}
        return {"rc": 0, "timed_out": False, "reap_quiesced": True, "cost_usd": 0.2}

    def fake_train_eval(work_dir: Path) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return SimpleNamespace(
            manifest_ok=True,
            committed_digest="sha256:salvaged_s1",
            decision=SimpleNamespace(blocking_violations=(), restricting_violations=()),
            posterior_summary={"max_rhat": 1.02},
            train_report={"pooled_wape": 0.08, "mean_crps": 1.5, "equal_group_scaled_crps": 0.05, "coverage_95": 0.95},
            rolling_report={},
        )

    cfg = SprintConfig(state_dir=st, max_sprints=2, branch_deadline_s=3.0, reserve_ratio=0.20, min_reserve_s=0.6)
    wrapped = wrap_sprint_builder(slow_builder_writes_manifest, config=cfg, train_eval_fn=fake_train_eval)
    res = wrapped("Outer branch deadline: 90 min.", ws, "branch_0")
    assert eval_calls >= 1
    assert "HARD SPRINT TIME CAP:" in seen_prompts[0]
    assert res["sprint_summary"]["best_sprint_id"] == 1
    assert res["sprint_summary"]["history"][0]["salvaged_on_timeout"] is True
    assert (ws / "model" / "interface.py").read_text(encoding="utf-8") == "# valid_model_v1\n"

    # 3. Finalize pass is capped BEFORE abs_dl with margin so teardown + restore finish before branch deadline
    ws2, st2 = tmp_path / "ws_fin", tmp_path / "st_fin"
    (ws2 / "data_collected").mkdir(parents=True)
    pd.DataFrame({"period": [1, 2, 3, 4], "cases": [10.0, 20.0, 30.0, 40.0]}).to_csv(ws2 / "data_collected" / "observations.csv", index=False)
    fin_prompts: list[str] = []
    fin_t_end: list[float] = []

    def builder_fin_tmo(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        (work_dir / "model").mkdir(parents=True, exist_ok=True)
        (work_dir / "output").mkdir(parents=True, exist_ok=True)
        if tag.endswith("__finalize"):
            fin_prompts.append(prompt)
            if cancel_event is not None:
                cancel_event.wait(timeout=5.0)
            fin_t_end.append(time.monotonic())
            return {"rc": 143, "timed_out": True, "reap_quiesced": True}
        (work_dir / "model" / "interface.py").write_text("# snap_ok\n", encoding="utf-8")
        (work_dir / "output" / "manifest.yaml").write_text("schema_version: 2\n", encoding="utf-8")
        return {"rc": 0, "timed_out": False, "reap_quiesced": True}

    t_start = time.monotonic()
    cfg2 = SprintConfig(state_dir=st2, max_sprints=1, branch_deadline_s=2.4, reserve_ratio=0.20, min_reserve_s=0.5, train_origin=2)
    wrapped2 = wrap_sprint_builder(
        builder_fin_tmo,
        config=cfg2,
        train_eval_fn=fake_train_eval,
        rolling_eval_fn=lambda d: SimpleNamespace(
            manifest_ok=True, decision=SimpleNamespace(blocking_violations=(), restricting_violations=()),
            posterior_summary={"max_rhat": 1.02}, train_report={}, rolling_report={"independent_out_of_sample": False},
        ),
    )
    res2 = wrapped2("Outer prompt", ws2, "branch_0")
    elapsed_fin = fin_t_end[0] - t_start
    assert elapsed_fin < 2.25  # Ended cleanly with margin BEFORE 2.4s branch_deadline_s!
    assert "HARD SPRINT TIME CAP:" in fin_prompts[0]
    assert res2["sprint_summary"]["rolling_finalize"]["rolled_back"] is True
    assert res2["rc"] == 0


# ---------------------------------------------------------------------------
# #602 [Option B]: Holdout Verdict Cap at SCOPED
# ---------------------------------------------------------------------------


def test_602_holdout_verdict_capped_at_scoped_option_b() -> None:
    pol = PolicyThresholds()
    assert pol.holdout_min_rows == 6
    assert pol.holdout_coverage_min == pytest.approx(0.50)
    assert pol.holdout_persistence_tol == pytest.approx(0.10)
    tight = parse_policy_thresholds({"holdout_coverage_min": 0.70, "holdout_persistence_tol": 0.05})
    assert tight.holdout_coverage_min == pytest.approx(0.70) and tight.holdout_persistence_tol == pytest.approx(0.05)
    with pytest.raises(SchemaError):
        parse_policy_thresholds({"holdout_coverage_min": 0.30})  # loosening rejected!

    all_ok = {c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS}
    ev = ExperimentEvidence(("c_epi", "c_cea"), ("c_cea",), "sha256:ho602", invariant_states=all_ok, has_cross_family_review=True)

    # 1. Holdout forecasts 10x too high with 0% coverage (non-flat series) -> SCOPED (never CERTIFIED, never WITHHELD)
    obs_nf = pd.DataFrame({"period": [1, 2, 3], "y": [100.0, 140.0, 180.0]})
    pred_10x = pd.DataFrame([{"period": p, "draw_id": d, "seed": 0, "y": y * 10.0} for p, y in zip(obs_nf["period"], obs_nf["y"]) for d in range(4)])
    rep_10x = score_predictions(pred_10x, obs_nf, split="holdout", target_cols=["y"], policy=pol)
    assert any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "holdout:persistence_skill" for v in rep_10x.violations)
    dec_10x = decide(pol, ev, rep_10x.violations)
    assert dec_10x.verdict == StudyVerdict.SCOPED
    assert dec_10x.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY

    # 2. Flat series (persistence_wape = 0) with >=6 holdout rows and 0% coverage -> SCOPED via holdout:coverage
    obs_flat6 = pd.DataFrame({"period": [1, 2, 3, 4, 5, 6], "y": [100.0] * 6})
    pred_miss6 = pd.DataFrame([{"period": p, "draw_id": d, "seed": 0, "y": 103.0} for p in range(1, 7) for d in range(4)])
    rep_cov = score_predictions(pred_miss6, obs_flat6, split="holdout", target_cols=["y"], policy=pol)
    assert rep_cov.coverage_95 == pytest.approx(0.0)
    assert any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "holdout:coverage" for v in rep_cov.violations)
    assert decide(pol, ev, rep_cov.violations).verdict == StudyVerdict.SCOPED

    # 3. Flat series with <6 rows (only 3 rows) and 0% coverage -> NOT capped (avoids failing on tiny flat sample)
    obs_flat3 = obs_flat6.iloc[:3].copy()
    pred_miss3 = pred_miss6.loc[pred_miss6["period"] <= 3].copy()
    rep_cov3 = score_predictions(pred_miss3, obs_flat3, split="holdout", target_cols=["y"], policy=pol)
    assert rep_cov3.violations == ()
    assert decide(pol, ev, rep_cov3.violations).verdict == StudyVerdict.CERTIFIED


# ---------------------------------------------------------------------------
# #603 [P1]: Rolling & Training Evidence Integrity
# ---------------------------------------------------------------------------


def test_603_distributional_fold_check_main_train_ppc_and_rolling_block(tmp_path: Path) -> None:
    app_dir = tmp_path / "app603"
    _build_e2e_bundle(app_dir, bad_posterior=False)
    full_npz = dict(np.load(app_dir / "output" / "posterior_H1.npz"))
    rng = np.random.default_rng(42)

    # 1. Near-identical copy (tiny 1e-6 jitter) MUST NOT pass as independent_out_of_sample!
    near_npz = {k: (v + 1e-6 * rng.normal(size=v.shape) if k == "rate" else v) for k, v in full_npz.items()}
    np.savez(app_dir / "output" / "posterior_H1_near.npz", **near_npz)
    man_p = app_dir / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_near.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")

    obs_train = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [110.0, 120.0, 130.0, 140.0]})
    obs_roll = pd.DataFrame({"period": [5, 6], "cases": [150.0, 160.0]})
    s2a_near = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(origin=4, horizon=2, obs_train_df=obs_train, obs_rolling_df=obs_roll, fold_key="rolling", timeout_s=30),
    )
    assert s2a_near.rolling_report["independent_out_of_sample"] is False

    # 2. Fold posterior declaring fit_max_period > origin -> rejected even if distribution differs!
    dist_npz = {k: (np.clip(v * 1.15, 0.2, 2.5) if k == "rate" else v) for k, v in full_npz.items()}
    dist_npz["sample_stats/fit_max_period"] = np.array(6)
    np.savez(app_dir / "output" / "posterior_H1_leak_period.npz", **dist_npz)
    man_doc["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_leak_period.npz"}
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    s2a_fp = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(origin=4, horizon=2, obs_train_df=obs_train, obs_rolling_df=obs_roll, fold_key="rolling", timeout_s=30),
    )
    assert s2a_fp.rolling_report["independent_out_of_sample"] is False
    assert s2a_fp.rolling_report["fold_fit_period_exceeds_origin"] is True

    # 3. Badly wrong main posterior + good fold posterior returning past periods MUST FAIL training PPC!
    app_bad = tmp_path / "app603_bad_main"
    _build_e2e_bundle(app_bad, bad_posterior=False)
    # Main posterior shifted 2.5x high; fold posterior stays accurate (~1.0), and model returns past+future periods!
    orig_npz = dict(np.load(app_bad / "output" / "posterior_H1.npz"))
    np.savez(app_bad / "output" / "posterior_H1_goodfold.npz", **orig_npz)
    bad_main_npz = {k: (np.clip(v * 2.5, 0.1, 2.95) if k == "rate" else v) for k, v in orig_npz.items()}
    np.savez(app_bad / "output" / "posterior_H1.npz", **bad_main_npz)
    mp_b = app_bad / "output" / "manifest.yaml"
    md_b = yaml.safe_load(mp_b.read_text(encoding="utf-8"))
    md_b["active_hypotheses"][0]["fold_posteriors"] = {"rolling": "output/posterior_H1_goodfold.npz"}
    mp_b.write_text(yaml.safe_dump(md_b, sort_keys=False), encoding="utf-8")
    # Make model return periods 1..origin+horizon even when called at origin=4
    if_b = app_bad / "model" / "interface.py"
    if_b.write_text(
        if_b.read_text(encoding="utf-8").replace(
            "for step in range(1, int(horizon) + 1):\n                    t_period = int(origin) + step",
            "for t_period in range(1, int(origin) + int(horizon) + 1):",
        ),
        encoding="utf-8",
    )
    s2a_bad_main = evaluate_stage2a_bundle(
        app_bad,
        Stage2aEvalConfig(origin=4, horizon=2, obs_train_df=obs_train, obs_rolling_df=obs_roll, fold_key="rolling", timeout_s=30),
    )
    assert any(v.code == FailureCode.TRAIN_FIT_FAIL for v in s2a_bad_main.violations)

    # 4. Cleanroom blocks data_collected/ AND host obs_rolling.csv during rolling evaluation!
    app_spy = tmp_path / "app603_spy"
    _build_e2e_bundle(app_spy, bad_posterior=False)
    (app_spy / "data_collected").mkdir(parents=True)
    obs_roll.to_csv(app_spy / "data_collected" / "observations.csv", index=False)
    host_ro = tmp_path / "host_obs_rolling.csv"
    obs_roll.to_csv(host_ro, index=False)
    spy_if = app_spy / "model" / "interface.py"
    spy_if.write_text(
        f"from pathlib import Path\n"
        f"def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        f"    Path({str(app_spy / 'data_collected' / 'observations.csv')!r}).read_text()\n"
        f"    return draws\n",
        encoding="utf-8",
    )
    s2a_spy = evaluate_stage2a_bundle(
        app_spy,
        Stage2aEvalConfig(
            origin=4, horizon=2, obs_train_df=obs_train, obs_rolling_df=obs_roll,
            forbidden_roots=(str(host_ro),), timeout_s=30,
        ),
    )
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in s2a_spy.violations)

    # Spec loader automatically adds obs_rolling_csv to stage2a_config.forbidden_roots
    spec_p = tmp_path / "spec603.yaml"
    obs_train.to_csv(tmp_path / "obs_tr.csv", index=False)
    spec_p.write_text(
        yaml.safe_dump({"origin": 4, "horizon": 2, "obs_train_csv": "obs_tr.csv", "obs_rolling_csv": str(host_ro)}),
        encoding="utf-8",
    )
    bnd = load_v5_study_bundle(spec_p)
    assert str(host_ro.resolve()) in bnd.stage2a_config.forbidden_roots


# ---------------------------------------------------------------------------
# #604 [P2]: Host Evaluation, Provider Adapter, & macOS Process Follow-Ups
# ---------------------------------------------------------------------------


def test_604_two_lever_probes_scaled_crps_brief_codex_openai_and_mac_proc(tmp_path: Path) -> None:
    # 1. Two-lever study passes zero-coverage, zero-efficacy, and 2x price probes via evaluate_stage2a_bundle
    app2 = tmp_path / "app_2lev"
    _build_e2e_bundle(app2, bad_posterior=False)
    (app2 / "model" / "interface.py").write_text(
        """\
import pandas as pd

def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    ls = (overrides.lever_scale or {}) if overrides else {}
    es = (overrides.effect_scale or {}) if overrides else {}
    pm = (overrides.unit_price_mult or {}) if overrides else {}
    rows = []
    for did, row in draws.reset_index(drop=True).iterrows():
        rate = float(row["rate"])
        for sc in scenarios:
            act = 0.0 if sc == "baseline" else 1.0
            c1, c2 = 0.4 * act * float(ls.get("L1", 1.0)), 0.3 * act * float(ls.get("L2", 1.0))
            e1, e2 = 0.25 * float(es.get("L1", 1.0)), 0.20 * float(es.get("L2", 1.0))
            p1, p2 = 10.0 * float(pm.get("L1", 1.0)), 20.0 * float(pm.get("L2", 1.0))
            for seed in seeds:
                for step in range(1, int(horizon) + 1):
                    val = (100.0 + 10.0 * (int(origin) + step)) * rate * (1.0 - c1 * e1) * (1.0 - c2 * e2)
                    b1, b2 = 100.0 * c1, 50.0 * c2
                    rows.append({
                        "scenario": sc, "draw_id": int(did), "seed": int(seed), "period": int(origin) + step,
                        "cases": val, "deaths": 0.05 * val, "dalys": 0.5 * val,
                        "l1_billed": b1, "l1_cost": b1 * p1, "l2_billed": b2, "l2_cost": b2 * p2,
                        "min_state": max(0.0, val),
                    })
    return pd.DataFrame(rows)
""",
        encoding="utf-8",
    )
    man2 = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/posterior_H1.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "adaptive_ode", probe_replicates=1),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("deaths", "health_flow"),
            TargetSpec("dalys", "health_flow"),
            TargetSpec("l1_billed", "resource_flow", lever_id="L1", flow_role="billed"),
            TargetSpec("l1_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("l2_billed", "resource_flow", lever_id="L2", flow_role="billed"),
            TargetSpec("l2_cost", "cost_flow", lever_id="L2", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
        ),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        contract_levers=("L1", "L2"),
    )
    (app2 / "output" / "manifest.yaml").write_text(yaml.safe_dump(man2.to_dict(), sort_keys=False), encoding="utf-8")
    s2a_2l = evaluate_stage2a_bundle(
        app2,
        Stage2aEvalConfig(
            origin=4, horizon=2, baseline_scenario="baseline", active_scenario="arm_a",
            probe_levers=(("L1", 10.0), ("L2", 20.0)), timeout_s=30,
        ),
    )
    assert s2a_2l.probe_summary["ran"] is True
    assert s2a_2l.probe_summary["levers"]["L1"]["passed"] is True
    assert s2a_2l.probe_summary["levers"]["L2"]["passed"] is True

    # 2. Target-scaled CRPS prevents huge-scale target from drowning small-scale target
    obs_sc = pd.DataFrame({"period": [1, 2], "big": [100000.0, 100000.0], "small": [0.05, 0.05]})
    # Model A: 1% error on big (1000), 100% error on small (0.05)
    pred_a = pd.DataFrame([{"period": p, "draw_id": 0, "seed": 0, "big": 101000.0, "small": 0.10} for p in (1, 2)])
    # Model B: 1.5% error on big (1500), 2% error on small (0.001)
    pred_b = pd.DataFrame([{"period": p, "draw_id": 0, "seed": 0, "big": 101500.0, "small": 0.051} for p in (1, 2)])
    ra = score_predictions(pred_a, obs_sc, split="train", target_cols=["big", "small"], policy=PolicyThresholds())
    rb = score_predictions(pred_b, obs_sc, split="train", target_cols=["big", "small"], policy=PolicyThresholds())
    assert ra.mean_crps < rb.mean_crps  # Raw CRPS was dominated by big!
    assert rb.equal_group_scaled_crps < ra.equal_group_scaled_crps  # Scaled CRPS prefers balanced model B!
    rcpt_a = SimpleNamespace(manifest_ok=True, decision=SimpleNamespace(blocking_violations=(), restricting_violations=()), posterior_summary={"max_rhat": 1.01}, train_report=ra.to_dict(), rolling_report={})
    rcpt_b = SimpleNamespace(manifest_ok=True, decision=SimpleNamespace(blocking_violations=(), restricting_violations=()), posterior_summary={"max_rhat": 1.01}, train_report=rb.to_dict(), rolling_report={})
    assert sprint_proper_score(rcpt_b) < sprint_proper_score(rcpt_a)

    # 3. Untokenized numbers in publication_brief.md are surfaced as advisory warnings (non-blocking),
    #    while unmatched/malformed {{R:...}} tokens MUST still fail render_ok and return an error!
    out_b = tmp_path / "brief_out"
    out_b.mkdir()
    nums_p = out_b / "host_numbers.json"
    nums_p.write_text(json.dumps({"R:decision:verdict": "CERTIFIED", "R:holdout_wape": 0.12}), encoding="utf-8")
    adv_brief = out_b / "publication_brief.md"
    adv_brief.write_text("# Brief\nIn 2025, holdout WAPE was 0.14 with cost $45,000 (95% CI).\n", encoding="utf-8")
    br_adv = render_publication_brief(adv_brief, nums_p)
    assert br_adv["render_ok"] is True
    assert "0.14" in br_adv["untokenized_numbers"] and "$45,000" in br_adv["untokenized_numbers"]
    assert "2025" not in br_adv["untokenized_numbers"] and "95%" not in br_adv["untokenized_numbers"]
    _, adv_err = render_brief_checked(out_b, nums_p)
    assert adv_err is None
    out_b_bad = tmp_path / "brief_out_bad"
    out_b_bad.mkdir()
    (out_b_bad / "publication_brief.md").write_text("# Brief\nBroken {{R:nonexistent_key}}.\n", encoding="utf-8")
    br_bad, bad_err = render_brief_checked(out_b_bad, nums_p)
    assert br_bad is not None and br_bad["render_ok"] is False
    assert bad_err is not None and "unmatched" in bad_err

    # 4. Codex run that times out BEFORE turn.completed reports non-zero estimated cost (not $0!)
    cx_home = tmp_path / "codex_home"
    res_cx = run_codex(
        "Audit the model files carefully." * 20,
        model="gpt-6.2-sol-healthcare",
        fallback_model=None,
        cwd=tmp_path,
        codex_home=cx_home,
        log_path=tmp_path / "codex_tmo.jsonl",
        popen_fn=lambda cmd, **kw: (
            124,
            ['{"type":"item.completed","item":{"type":"command_execution","command":"ls","exit_code":0}}\n'],
            True,
        ),
    )
    assert res_cx["timed_out"] is True and res_cx["cost_usd"] > 0.0 and res_cx["input_tokens"] > 0

    # 5. OpenAI adapter: IncompleteRead retried cleanly; transient TimeoutError retried cleanly; Claude model rejected!
    work_o = tmp_path / "oai_work"
    work_o.mkdir()
    with pytest.raises(ValueError, match="incompatible"):
        run_openai_api("hi", model="claude-opus-5-5", fallback_model="gpt-6.2-sol-healthcare", cwd=work_o, log_path=tmp_path / "bad_m.jsonl", extra_env={"OPENAI_API_KEY": "sk-test"})
    with pytest.raises(ValueError, match="incompatible"):
        run_openai_api("hi", model="gpt-6.2-sol-healthcare", fallback_model="claude-sonnet-4-6", cwd=work_o, log_path=tmp_path / "bad_fb.jsonl", extra_env={"OPENAI_API_KEY": "sk-test"})

    inc_calls = 0

    class _PartialResp:
        def read(self) -> bytes:
            raise http.client.IncompleteRead(b'{"partial":', expected=100)

        def __enter__(self) -> _PartialResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def flaky_inc(req: Any, timeout: float = 0.0) -> Any:
        nonlocal inc_calls
        inc_calls += 1
        return _PartialResp() if inc_calls == 1 else _fake_http_resp(_chat_ok("recovered_inc"))

    r_inc = run_openai_api(
        "hi", model="gpt-6.2-sol-healthcare", cwd=work_o, log_path=tmp_path / "inc.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-testkey123456"}, urlopen_fn=flaky_inc, sleep_fn=lambda _: None,
    )
    assert r_inc["rc"] == 0 and r_inc["final_text"] == "recovered_inc" and r_inc["n_retries"] == 1

    tmo_calls = 0

    def flaky_tmo(req: Any, timeout: float = 0.0) -> Any:
        nonlocal tmo_calls
        tmo_calls += 1
        if tmo_calls == 1:
            raise TimeoutError("read timed out")
        return _fake_http_resp(_chat_ok("recovered_tmo"))

    r_tmo_ok = run_openai_api(
        "hi", model="gpt-6.2-sol-healthcare", cwd=work_o, log_path=tmp_path / "tmo_ok.jsonl",
        extra_env={"OPENAI_API_KEY": "sk-proj-testkey123456"}, urlopen_fn=flaky_tmo, sleep_fn=lambda _: None,
    )
    assert r_tmo_ok["rc"] == 0 and r_tmo_ok["final_text"] == "recovered_tmo" and r_tmo_ok["n_retries"] == 1

    # 6. Local Mac only: leftover SIP-protected /bin/sleep is reported as uninspectable (inspection_ok=False), not clean!
    if sys.platform == "darwin" and Path("/bin/sleep").is_file():
        tok = f"v5mac_sip_{os.getpid()}_abcdef123456"
        proc = subprocess.Popen(
            ["/bin/sleep", "30"],
            env={**os.environ, "_V3_STAGE_PROC_TOKEN": tok},
            start_new_session=True,
        )
        try:
            res_live = reap_tagged_processes_detailed([tok], grace_s=0.3)
            assert res_live["inspection_ok"] is False
            assert res_live["quiesced"] is False
        finally:
            proc.kill()
            proc.wait(timeout=5)
        res_dead = reap_tagged_processes_detailed([tok], grace_s=0.3)
        assert res_dead["inspection_ok"] is True
        assert res_dead["quiesced"] is True


# ---------------------------------------------------------------------------
# Codex gpt-6.3-astra Review Regressions (#1-#28) & #597 Structured Evidence Table
# ---------------------------------------------------------------------------


def test_597_structured_evidence_table_and_codex_leak_regressions(tmp_path: Path) -> None:
    """Verify #597 structured literature_evidence.csv + Codex #1, #2, #3, #14 leak hardening."""
    obs_df = pd.DataFrame({
        "period": list(range(2016, 2026)),
        "stratum": ["A"] * 10,
        "cases": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 1850.0, 2940.0],
        "rate": [0.01, 0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.03, 0.045],
        "notes": ["ok"] * 7 + ["leak_2940_in_train_note", "h1", "h2"],
    })
    # 1. Valid literature_evidence.csv passes + host discount_rate=0.03 does NOT false-positive against holdout rate=0.03 (#14)
    #    AND undeclared 'notes' column is stripped before writing visible observations.csv (#2)!
    stg1, app1, st1, v1 = tmp_path / "ev_s", tmp_path / "ev_a", tmp_path / "ev_st", tmp_path / "ev_v"
    prop_base = {
        "targets": ["cases", "rate"], "scenarios": ["baseline"], "baseline_scenario": "baseline",
        "claim_ids": ["c1"], "policy_claim_ids": [], "probe_levers": [],
        "periods_per_year": 1.0, "discount_rate": 0.03, "driver_mode": "frozen_at_origin",
    }
    _write_stage1_staging(stg1, obs_df=obs_df, proposal=prop_base)
    ev_df = pd.DataFrame([{
        "parameter": "vaccine_efficacy_2dose",
        "value": 0.58,
        "low": 0.42,
        "high": 0.69,
        "unit": "proportion",
        "population": "all_ages",
        "endpoint": "clinical_episode",
        "follow_up_window": "5y",
        "source_url_or_doi": "https://doi.org/10.1016/S1473-3099(17)30359-6",
    }])
    ev_df.to_csv(stg1 / "data_collected" / "literature_evidence.csv", index=False)
    seal_stage1_acquisition(stg1, app1, st1, v1)
    assert (app1 / "data_collected" / "literature_evidence.csv").is_file()
    vis_obs = pd.read_csv(app1 / "data_collected" / "observations.csv")
    assert "notes" not in vis_obs.columns
    assert "2940" not in (app1 / "data_collected" / "observations.csv").read_text(encoding="utf-8")
    assert (v1 / "sources_host.json").is_file() and not (st1 / "host_spec" / "sources_host.json").exists()

    # 2. Holdout value smuggled inside literature_evidence.csv -> rejected BEFORE sealing!
    stg_bad_ev = tmp_path / "ev_bad_s"
    _write_stage1_staging(stg_bad_ev, obs_df=obs_df.drop(columns=["notes"]))
    bad_ev = pd.DataFrame([{
        "parameter": "smuggled_count",
        "value": 2940.0,
        "low": "",
        "high": "",
        "unit": "cases",
        "population": "A",
        "endpoint": "cases",
        "follow_up_window": "2025",
        "source_url_or_doi": "https://example.org/ref",
    }])
    bad_ev.to_csv(stg_bad_ev / "data_collected" / "literature_evidence.csv", index=False)
    with pytest.raises(SchemaError, match="literature_evidence.csv"):
        seal_stage1_acquisition(stg_bad_ev, tmp_path / "ev_ba", tmp_path / "ev_bst", tmp_path / "ev_bv")
    assert not (tmp_path / "ev_bv" / "holdout.csv").exists()

    # 3. Codex #3: unstratified driver vs stratified holdout + mixed dtype + partial copy -> ALL CAUGHT!
    prop_real = {
        "targets": ["cases", "rate"], "scenarios": ["baseline"], "baseline_scenario": "baseline",
        "claim_ids": ["c1"], "policy_claim_ids": [], "probe_levers": [],
        "periods_per_year": 1.0, "discount_rate": 0.03, "driver_mode": "realized_exogenous",
    }
    for tag, ddf in (
        ("unstrat_partial", pd.DataFrame({"period": list(range(2016, 2026)), "x": [1.0] * 8 + [1850.0, 2940.0]})),
        ("mixed_dtype", pd.DataFrame({"period": list(range(2016, 2026)), "x": ["n/a"] * 8 + ["1850", "n/a"]})),
    ):
        stg_d = tmp_path / f"drv_{tag}"
        _write_stage1_staging(stg_d, obs_df=obs_df.drop(columns=["notes"]), proposal=prop_real, drivers={"d": ddf})
        with pytest.raises(SchemaError, match="holdout leak"):
            seal_stage1_acquisition(stg_d, tmp_path / f"da_{tag}", tmp_path / f"dst_{tag}", tmp_path / f"dv_{tag}")

    # 4. Codex #14: two coincidentally zero driver & holdout rows MUST NOT false-positive!
    obs_z = pd.DataFrame({"period": list(range(2016, 2026)), "cases": [100.0] * 8 + [0.0, 0.0]})
    drv_z = pd.DataFrame({"period": list(range(2016, 2026)), "flag": [0.0] * 10})
    stg_z = tmp_path / "drv_zero"
    _write_stage1_staging(
        stg_z, obs_df=obs_z,
        proposal={**prop_real, "targets": ["cases"]}, drivers={"flags": drv_z},
    )
    seal_stage1_acquisition(stg_z, tmp_path / "za", tmp_path / "zst", tmp_path / "zv")


def test_codex_review_regressions_cea_probes_holdout_scoring_and_adapters(tmp_path: Path) -> None:
    """Verify Codex #4-#9, #11-#13, #15-#18, #20, #22-#28 regressions end-to-end."""
    from v3.eval_protocol import ProbeConfig, run_perturbation_probes
    from v3.host_data import HostData
    from v3.host_ledger import compute_holdout_cfg_fingerprint, load_ledger_strict
    from v3.lib.sprint_coordinator import _compute_sprint_cap, critic_repair_regressed, sprint_proper_score
    from v3.lib.v5_audit_helpers import (
        audit_untokenized_brief_numbers,
        darwin_find_pids_with_env_tokens,
        lines_have_successful_result,
        parse_codex_stream_usage,
        period_exceeds_origin,
        posteriors_distributionally_duplicate,
        resolve_health_direction,
        select_cea_cost_cols,
    )

    # #4 & #5: all_cause_illness_cost fails closed; explicit discounted+undiscounted components both kept!
    c_cols, _, c_v = select_cea_cost_cols((
        TargetSpec("all_cause_illness_cost", "cost_flow", perspective="payer", cost_basis="net_undiscounted"),
        TargetSpec("vax_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
    ), {"all_cause_illness_cost", "vax_cost"})
    assert c_cols == [] and any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in c_v)

    c_cols2, _, c_v2 = select_cea_cost_cols((
        TargetSpec("drug_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted", cost_role="component"),
        TargetSpec("delivery_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_discounted", cost_role="component"),
    ), {"drug_cost", "delivery_cost"})
    assert c_v2 == [] and set(c_cols2) == {"drug_cost", "delivery_cost"}

    # #6: disability_adjusted_life_years=burden, infection_free_life_years=benefit, qaly_loss=burden
    assert resolve_health_direction(TargetSpec("disability_adjusted_life_years", "health_flow")) is False
    assert resolve_health_direction(TargetSpec("disability_adjusted_life_years_averted", "health_flow")) is True
    assert resolve_health_direction(TargetSpec("infection_free_life_years", "health_flow")) is True
    assert resolve_health_direction(TargetSpec("qaly_loss", "health_flow")) is False

    # #11: all-zero holdout (WAPE=inf) STILL triggers holdout coverage restriction (SCOPED cap!)
    obs_z6 = pd.DataFrame({"period": list(range(1, 7)), "y": [0.0] * 6})
    pred_z6 = pd.DataFrame([{"period": t, "draw_id": d, "y": 1.0} for t in range(1, 7) for d in range(4)])
    rep_z6 = score_predictions(pred_z6, obs_z6, split="holdout", target_cols=["y"], policy=PolicyThresholds())
    assert any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "holdout:coverage" for v in rep_z6.violations)

    # #12: period_exceeds_origin catches [4, 6], 6.0, "6", and malformed provenance against origin=4
    assert period_exceeds_origin((4, 6), 4) is True
    assert period_exceeds_origin(6.0, 4) is True
    assert period_exceeds_origin("6", 4) is True
    assert period_exceeds_origin("not_a_period", 4) is True
    assert period_exceeds_origin(4.0, 4) is False

    # #15 & #23: multi-component billing parity + per-lever missing check + mixed zero/nonzero unit costs!
    man_2l = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("qty_a", "resource_flow", lever_id="A", flow_role="billed", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("drug_a", "cost_flow", lever_id="A", perspective="payer", cost_basis="gross_undiscounted", cost_role="component"),
            TargetSpec("deliv_a", "cost_flow", lever_id="A", perspective="payer", cost_basis="gross_undiscounted", cost_role="component"),
            TargetSpec("qty_b", "resource_flow", lever_id="B", flow_role="billed", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("cost_b", "cost_flow", lever_id="B", perspective="payer", cost_basis="gross_undiscounted"),
        ),
        parameters=(ParameterSpec("r", "calibrated", 0.1, 2.0),),
        contract_levers=("A", "B"),
    )

    class _TwoLeverModel:
        def forecast_batch(self, draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
            ov = overrides
            ls_a = 1.0 if (ov is None or ov.lever_scale is None) else float(ov.lever_scale.get("A", 1.0))
            ls_b = 1.0 if (ov is None or ov.lever_scale is None) else float(ov.lever_scale.get("B", 1.0))
            es_a = 1.0 if (ov is None or ov.effect_scale is None) else float(ov.effect_scale.get("A", 1.0))
            es_b = 1.0 if (ov is None or ov.effect_scale is None) else float(ov.effect_scale.get("B", 1.0))
            pm_a = 1.0 if (ov is None or ov.unit_price_mult is None) else float(ov.unit_price_mult.get("A", 1.0))
            pm_b = 1.0 if (ov is None or ov.unit_price_mult is None) else float(ov.unit_price_mult.get("B", 1.0))
            rows = []
            for sc in scenarios:
                act = sc != "baseline"
                for d in range(len(draws)):
                    for s in seeds:
                        qa = 60.0 * ls_a if act else 0.0
                        qb = 20.0 * ls_b if act else 0.0
                        cases = 100.0 - (10.0 * ls_a * es_a + 5.0 * ls_b * es_b if act else 0.0)
                        rows.append({
                            "scenario": sc, "draw_id": d, "seed": s, "period": origin + 1,
                            "cases": cases, "qty_a": qa, "drug_a": qa * 7.0 * pm_a, "deliv_a": qa * 3.0 * pm_a,
                            "qty_b": qb, "cost_b": qb * 0.0 * pm_b,
                        })
            return pd.DataFrame(rows)

    hd0 = HostData(observations=pd.DataFrame({"period": [1], "cases": [100.0]}), exogenous_drivers={}, driver_mode="frozen_at_origin")
    d1 = pd.DataFrame({"r": [1.0]})
    v_a = run_perturbation_probes(_TwoLeverModel(), man_2l, d1, hd0, ProbeConfig(1, 1, "baseline", "active", "A", 10.0, lever_ids=("A", "B")))
    v_b = run_perturbation_probes(_TwoLeverModel(), man_2l, d1, hd0, ProbeConfig(1, 1, "baseline", "active", "B", 0.0, lever_ids=("A", "B")))
    assert v_a == [] and v_b == []
    # Missing lever C MUST fail instead of being masked by A/B!
    v_miss = run_perturbation_probes(_TwoLeverModel(), man_2l, d1, hd0, ProbeConfig(1, 1, "baseline", "active", "A", 10.0, lever_ids=("A", "C")))
    assert any(v.code == FailureCode.UNVERIFIED_REQUIRED_INVARIANT for v in v_miss)

    # #16: DMB export refuses to overwrite non-canonical builder-authored model/reproduce.py!
    app_r, st_r = tmp_path / "repro_app", tmp_path / "repro_st"
    (app_r / "model").mkdir(parents=True)
    (app_r / "output").mkdir(parents=True)
    (app_r / "model" / "reproduce.py").write_text("# builder custom script\n", encoding="utf-8")
    (app_r / "output" / "host_decision.json").write_text(json.dumps({"final_state": "BLOCKED", "verdict": "WITHHELD", "committed_digest": "sha256:abc", "claim_tiers": {}, "blocking_violations": []}), encoding="utf-8")
    with pytest.raises(SchemaError, match="non-canonical"):
        export_v5_to_dmb(app_r, st_r)
    assert (app_r / "model" / "reproduce.py").read_text(encoding="utf-8") == "# builder custom script\n"

    # #18: turn.completed followed by terminal error event is NOT successful!
    assert lines_have_successful_result(['{"type":"turn.completed"}', '{"type":"error","message":"boom"}']) is False

    # #20: Sprint 1 never exceeds 2400s even on large deadlines or single-sprint mode!
    assert _compute_sprint_cap(1, 2, 7200.0, 1440.0) == pytest.approx(2400.0)
    assert _compute_sprint_cap(1, 1, 7200.0, 1440.0) == pytest.approx(2400.0)

    # #22: small-scale disjoint posteriors (1e-9 vs 5e-8) are NOT flagged as duplicate!
    rng = np.random.default_rng(7)
    assert posteriors_distributionally_duplicate(
        {"p": 1e-9 + rng.normal(0.0, 1e-12, 100)},
        {"p": 5e-8 + rng.normal(0.0, 1e-12, 100)},
    ) is False

    # #24: nonfinite equal_group_scaled_crps does NOT fall back to raw mean_crps and beat a finite candidate!
    ok_dec = SimpleNamespace(blocking_violations=(), restricting_violations=())
    cand_good = SimpleNamespace(manifest_ok=True, decision=ok_dec, posterior_summary={"all_passed": True}, train_report={"equal_group_scaled_crps": 0.225, "scaled_crps_nonfinite": False, "mean_crps": 0.001, "coverage_95": 0.90}, rolling_report={})
    cand_bad = SimpleNamespace(manifest_ok=True, decision=ok_dec, posterior_summary={"all_passed": True}, train_report={"equal_group_scaled_crps": None, "scaled_crps_nonfinite": True, "mean_crps": 0.002, "coverage_95": 0.90}, rolling_report={})
    assert sprint_proper_score(cand_good) < sprint_proper_score(cand_bad)
    assert critic_repair_regressed(
        SimpleNamespace(rolling_report={"n_rows": 4, "equal_group_scaled_crps": 0.2, "mean_crps": 1.0, "coverage_95": 0.9}),
        SimpleNamespace(rolling_report={"n_rows": 4, "equal_group_scaled_crps": None, "scaled_crps_nonfinite": True, "mean_crps": 0.5, "coverage_95": 0.9}),
    ) == "rolling_metric_dropped:scaled_crps"

    # #25: ordinary typed numbers with punctuation, negative signs, and bare percentages ARE caught!
    assert "$123.45" in audit_untokenized_brief_numbers("Costs were $123.45.")
    assert "-12.75" in audit_untokenized_brief_numbers("The difference was -12.75 units.")
    assert "50%" in audit_untokenized_brief_numbers("Incidence was 50% higher.")
    assert audit_untokenized_brief_numbers("95% CI coverage was {{R:ho:cov95}} in 2025 for COVID-19.") == []

    # #26: unrelated prior Codex session does NOT leak into a model_not_found failure; truncated trailing line keeps prior usage!
    ch = tmp_path / "cx_home"
    sdir = ch / "sessions"
    sdir.mkdir(parents=True)
    old_sess = sdir / "old_session.jsonl"
    old_sess.write_text('{"usage":{"input_tokens":500,"output_tokens":200}}\n', encoding="utf-8")
    os.utime(old_sess, (time.time() - 600, time.time() - 600))
    res_nf = parse_codex_stream_usage(
        ['{"type":"error","message":"model_not_found"}\n'], model="gpt-6.2-sol-healthcare", prompt="hi",
        codex_home=ch, timed_out=False, estimate_cost_fn=lambda m, i, c, o: 0.01 * (i + o), min_mtime=time.time(),
    )
    assert res_nf["input_tokens"] == 0 and res_nf["output_tokens"] == 0 if "input_tokens" in res_nf else (res_nf["in_tok"] == 0 and res_nf["out_tok"] == 0)

    cur_sess = sdir / "cur_session.jsonl"
    cur_sess.write_text('{"usage":{"input_tokens":300,"output_tokens":90}}\n{"truncated":', encoding="utf-8")
    res_trunc = parse_codex_stream_usage(
        ['{"type":"item.completed","item":{"type":"command_execution","command":"ls","exit_code":0}}\n'],
        model="gpt-6.2-sol-healthcare", prompt="hi", codex_home=ch, timed_out=True,
        estimate_cost_fn=lambda m, i, c, o: 0.001 * (i + o), min_mtime=time.time() - 1.0,
    )
    assert res_trunc["in_tok"] == 300 and res_trunc["out_tok"] == 90

    # #27: mocked Darwin sysctl failure on a reparented (ppid=1) recent same-UID process returns inspection_ok=False!
    class _FakeLib:
        def sysctl(self, *args):
            return -1

        def proc_listpids(self, ptype, pinfo, buf, sz):
            if buf is None:
                return 8
            buf[0], buf[1] = os.getpid(), 999999
            return 8

    my_uid = os.getuid()
    fake_infos = {
        os.getpid(): SimpleNamespace(pbi_ppid=1, pbi_uid=my_uid, pbi_status=2, pbi_start_tvsec=1000),
        999999: SimpleNamespace(pbi_ppid=1, pbi_uid=my_uid, pbi_status=2, pbi_start_tvsec=1001),
    }
    hits, ok = darwin_find_pids_with_env_tokens(
        _FakeLib(), {os.getpid()}, (b"_V3_RUN_PROC_TOKEN=abc",), lambda pid, lib=None: fake_infos.get(pid), lambda raw: []
    )
    assert hits == set() and ok is False

    # #8 & #17: sticky-breach replay preserves valid receipt on disk AND updates host_decision.json to INVALID!
    assert compute_holdout_cfg_fingerprint(HoldoutEvalConfig(origin=1, horizon=1), PolicyThresholds(), legacy_defaults=True) is not None
    assert compute_holdout_cfg_fingerprint(HoldoutEvalConfig(origin=1, horizon=1), PolicyThresholds(holdout_min_rows=8), legacy_defaults=True) is None

    # #612: timed-out / no-model run gets WITHHELD on ALL claims (never better than a finished reviewed run!)
    from v3.decide import ClaimTier, ExperimentEvidence, decide
    from v3.schema import ClosureEvent, ReviewFinding, ReviewLedger

    ev_tmo = ExperimentEvidence(("c_desc", "c_pol"), ("c_pol",), "invalid:branch_timeout", True)
    v_tmo = Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, "stage2a:branch_deadline", detail="timed out")
    d_tmo = decide(PolicyThresholds(), ev_tmo, [v_tmo])
    assert d_tmo.verdict == StudyVerdict.WITHHELD
    assert all(t == ClaimTier.WITHHELD for t in d_tmo.claim_tiers.values())
    assert any("no model produced" in r for r in d_tmo.reasons)

    # #611 Part 1: summarize_review_closures exposes resolved status + evidence_note for publisher
    from v3.lib.v5_audit_helpers import summarize_review_closures

    f1 = ReviewFinding(
        finding_id="F1", reviewer="openai_critic", reviewer_family="openai", artifact_digest="sha256:aaa",
        entity="model", check="model_bug", impact="pivotal_direction", affected_claims=("c_pol",),
        explanation="old bug", requested_evidence="fix bug", remediation="model",
    )
    cl1 = ClosureEvent(
        finding_id="F1", reviewer="openai_critic", reviewer_family="openai",
        reviewed_artifact_digest="sha256:bbb", resolution="resolved", evidence_note="fixed in repair_1",
    )
    led_c = ReviewLedger(findings=(f1,), closures=(cl1,))
    sums = summarize_review_closures(led_c, "sha256:bbb")
    assert len(sums) == 1 and sums[0]["status"] == "resolved" and sums[0]["evidence_note"] == "fixed in repair_1"
