"""Milestone 3a/3b synthetic unit and real-seam acceptance tests.

100% synthetic, zero domain literals, Python 3.10+ AST compatible, `python -O` safe,
all lines <= 140 characters. Exercises real seams across host_cea, host_scoring,
host_runner, sprint_coordinator, v5_workflow, host_brief, v5_dmb_export,
dmb_format, and standalone HOST_REPRODUCE_TEMPLATE without v3 on PYTHONPATH.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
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

from tests.test_v5_phase2_host_runner import _build_valid_bundle
from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ClaimTier, ExperimentEvidence, StudyDecision, StudyVerdict, decide
from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.host_brief import render_host_numbers
from v3.host_cea import estimand_horizon, summarize_scenarios
from v3.host_ledger import load_ledger_strict, release_unscored_holdout_look, reserve_holdout_look
from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig, evaluate_stage2a_bundle
from v3.host_scoring import score_predictions
from v3.lib.dmb_format import (
    augment_report_with_traceability,
    build_calibration_json,
    build_dmb_decisions,
    build_dmb_sensitivity_json,
    normalize_scenarios_csv_text,
    run_dmb_repro_offline,
)
from v3.lib.sprint_coordinator import critic_repair_regressed
from v3.lib.v5_audit_helpers import (
    _CANONICAL_REPRODUCE_SHA256S,
    holdout_coverage_viol,
    render_host_reproduce_source,
)
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    EstimandSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    ReviewFinding,
    ReviewLedger,
    TargetSpec,
)
from v3.v5_dmb_export import build_holdout_seal_audit, build_next_evidence, export_v5_to_dmb
from v3.v5_workflow import V5Workflow, V5WorkflowConfig


def _run_standalone_repro_no_v3(repro_py: Path, out_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Execute model/reproduce.py in a subprocess with `v3` blocked from import."""
    code = (
        "import sys, runpy\n"
        "class _BlockV3:\n"
        "    def find_spec(self, n, p, t=None):\n"
        "        if n == 'v3' or n.startswith('v3.'):\n"
        "            raise ModuleNotFoundError(n)\n"
        "sys.meta_path.insert(0, _BlockV3())\n"
        f"runpy.run_path({str(repro_py)!r}, run_name='__main__')\n"
    )
    env = {**os.environ, "DMB_OUT_DIR": str(out_dir), "DMB_DATA_DIR": str(data_dir)}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"standalone reproduce.py failed: {proc.stderr}\n{proc.stdout}"
    return json.loads((out_dir / "answer.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. M3a CEA Preview & Truncated Period Window Guard
# ---------------------------------------------------------------------------


_TRUNC_MODEL_SRC = '''\
from __future__ import annotations
import pandas as pd

def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    rows = []
    for did in range(len(draws)):
        for sc in scenarios:
            scale = 1.0 if sc == "baseline" else 0.5
            for step in range(1, int(horizon) + 1):
                p = int(origin) + step
                rows.append({
                    "scenario": sc, "draw_id": did, "seed": 0, "period": p,
                    "cases": 100.0 * scale, "deaths": 10.0 * scale * (1 + did),
                    "cost": 50.0 * (1.0 - scale),
                })
    return pd.DataFrame(rows)
'''


def test_m3a_truncated_period_window_and_preview_horizon(tmp_path: Path) -> None:
    """Truncated estimand windows emit truncated_period_window; Stage-2a preview uses max horizon."""
    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("deaths", "health_flow"),
            TargetSpec("cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
        ),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        contract_levers=("L1",),
        estimands=(
            EstimandSpec("est_trunc_hi", "deaths", "arm_a", reducer="sum", contrast="difference", period_start=2024, period_end=2033),
            EstimandSpec("est_trunc_lo", "deaths", "arm_a", reducer="sum", contrast="level", period_start=2022, period_end=2025),
            EstimandSpec("est_full", "deaths", "arm_a", reducer="sum", contrast="difference", period_start=2024, period_end=2025),
        ),
    )
    rows = []
    for did in (0, 1):
        for sc, scale in (("baseline", 1.0), ("arm_a", 0.5)):
            for p in (2024, 2025):
                rows.append({
                    "scenario": sc, "draw_id": did, "seed": 0, "period": p,
                    "cases": 100.0 * scale, "deaths": 10.0 * scale * (1 + did), "cost": 50.0 * (1.0 - scale),
                })
    _, cea, viols = summarize_scenarios(
        pd.DataFrame(rows), manifest, baseline_scenario="baseline",
        discount_rate=0.0, expected_scenarios=("baseline", "arm_a"), origin=2023,
    )
    assert not viols
    by_id = {r["estimand_id"]: r for r in cea["estimands"]}
    assert by_id["est_trunc_hi"]["status"] == "not_produced"
    assert by_id["est_trunc_hi"]["reason"] == "truncated_period_window"
    assert by_id["est_trunc_lo"]["status"] == "not_produced"
    assert by_id["est_trunc_lo"]["reason"] == "truncated_period_window"
    assert by_id["est_full"]["status"] == "produced"
    assert by_id["est_full"]["point"] == pytest.approx(15.0)

    # estimand_horizon handles mixed int/float and ISO calendars
    m_mix = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("deaths", "health_flow"),),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        estimands=(EstimandSpec("e_mix", "deaths", "arm_a", period_start=1, period_end=2.0),),
    )
    assert estimand_horizon(m_mix, 1) == 1
    m_iso_y = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("deaths", "health_flow"),),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        estimands=(EstimandSpec("e_y", "deaths", "arm_a", period_start="2024", period_end="2033"),),
    )
    assert estimand_horizon(m_iso_y, "2023") == 10
    m_iso_m = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("deaths", "health_flow"),),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        estimands=(EstimandSpec("e_m", "deaths", "arm_a", period_start="2024-01", period_end="2024-09"),),
    )
    assert estimand_horizon(m_iso_m, "2023-06") == 15

    # Standalone HOST_REPRODUCE_TEMPLATE parity for truncated_period_window without v3
    app_rep = tmp_path / "repro_trunc"
    (app_rep / "model" / "_dmb_repro").mkdir(parents=True)
    (app_rep / "data_collected").mkdir(parents=True)
    (app_rep / "output").mkdir(parents=True)
    (app_rep / "data_collected" / "observations.csv").write_text("period,cases\n2023,100\n", encoding="utf-8")
    (app_rep / "model" / "__init__.py").write_text("", encoding="utf-8")
    (app_rep / "model" / "interface.py").write_text(_TRUNC_MODEL_SRC, encoding="utf-8")
    (app_rep / "model" / "_dmb_repro" / "manifest.yaml").write_text(yaml.safe_dump(manifest.to_dict()), encoding="utf-8")
    (app_rep / "model" / "_dmb_repro" / "draws.csv").write_text("hypothesis_id,rate\nH1,1.0\nH1,1.0\n", encoding="utf-8")
    rcfg = {
        "schema_version": 2, "published": True, "is_deep": True,
        "holdout_origin": 2023, "holdout_horizon": 2,
        "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
        "discount_rate": 0.0, "periods_per_year": 1.0, "driver_mode": "frozen_at_origin",
        "answer_meta": {
            "schema_version": 2, "pipeline": "v5", "final_state": "PUBLISHED",
            "verdict": "SCOPED", "study_verdict": "SCOPED", "committed_digest": "sha256:t1",
            "post_export_bundle_digest": "sha256:t1", "claim_tiers": {}, "holdout_metrics": {},
            "decisions": {}, "scope_declarations": [], "blocking_violations": [], "open_pivotal_count": 0,
            "host_numbers": {"R:decision:verdict": "SCOPED"}, "host_decision_meta": {"verdict": "SCOPED"},
        },
    }
    (app_rep / "model" / "_dmb_repro" / "repro_config.json").write_text(json.dumps(rcfg), encoding="utf-8")
    repro_py = app_rep / "model" / "reproduce.py"
    repro_py.write_text(render_host_reproduce_source(True), encoding="utf-8")
    ans_sa = _run_standalone_repro_no_v3(repro_py, tmp_path / "out_sa", app_rep / "data_collected")
    sa_est = {r["estimand_id"]: r for r in ans_sa["estimands"]}
    assert sa_est["est_trunc_hi"]["status"] == "not_produced"
    assert sa_est["est_trunc_hi"]["reason"] == "truncated_period_window"
    assert sa_est["est_trunc_lo"]["status"] == "not_produced"
    assert sa_est["est_trunc_lo"]["reason"] == "truncated_period_window"
    assert sa_est["est_full"]["status"] == "produced"

    # Regression #1: Per-draw truncated window (draw 0 has [1,2,3], draw 1 has [1,2] for window [1,3])
    per_draw_man = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("deaths", "health_flow"),),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        estimands=(EstimandSpec("est_per_draw", "deaths", "arm_a", reducer="sum", period_start=1, period_end=3),),
    )
    pd_rows = []
    for did, periods in ((0, (1, 2, 3)), (1, (1, 2))):
        for sc in ("baseline", "arm_a"):
            for p in periods:
                pd_rows.append({"scenario": sc, "draw_id": did, "seed": 0, "period": p, "deaths": 5.0 * (did + 1)})
    _, cea_pd, viols_pd = summarize_scenarios(
        pd.DataFrame(pd_rows), per_draw_man, baseline_scenario="baseline",
        discount_rate=0.0, expected_scenarios=("baseline", "arm_a"), origin=0,
    )
    assert not viols_pd
    assert cea_pd["estimands"][0]["status"] == "not_produced"
    assert cea_pd["estimands"][0]["reason"] == "truncated_period_window"

    app_pd = tmp_path / "repro_per_draw"
    (app_pd / "model" / "_dmb_repro").mkdir(parents=True)
    (app_pd / "data_collected").mkdir(parents=True)
    (app_pd / "output").mkdir(parents=True)
    (app_pd / "data_collected" / "observations.csv").write_text("period,deaths\n0,10\n", encoding="utf-8")
    (app_pd / "model" / "__init__.py").write_text("", encoding="utf-8")
    (app_pd / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    rows = []\n"
        "    for did in range(len(draws)):\n"
        "        ps = (1, 2, 3) if did == 0 else (1, 2)\n"
        "        for sc in scenarios:\n"
        "            for p in ps:\n"
        "                rows.append({'scenario': sc, 'draw_id': did, 'seed': 0, 'period': p, 'deaths': 5.0})\n"
        "    return pd.DataFrame(rows)\n",
        encoding="utf-8",
    )
    (app_pd / "model" / "_dmb_repro" / "manifest.yaml").write_text(yaml.safe_dump(per_draw_man.to_dict()), encoding="utf-8")
    (app_pd / "model" / "_dmb_repro" / "draws.csv").write_text("hypothesis_id,rate\nH1,1.0\nH1,1.5\n", encoding="utf-8")
    rcfg_pd = {
        "schema_version": 2, "published": True, "is_deep": True,
        "holdout_origin": 0, "holdout_horizon": 3,
        "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
        "discount_rate": 0.0, "periods_per_year": 1.0, "driver_mode": "frozen_at_origin",
        "answer_meta": {
            "schema_version": 2, "pipeline": "v5", "final_state": "PUBLISHED",
            "verdict": "SCOPED", "study_verdict": "SCOPED", "committed_digest": "sha256:pd1",
            "post_export_bundle_digest": "sha256:pd1", "claim_tiers": {}, "holdout_metrics": {},
            "decisions": {}, "scope_declarations": [], "blocking_violations": [], "open_pivotal_count": 0,
            "host_numbers": {"R:decision:verdict": "SCOPED"}, "host_decision_meta": {"verdict": "SCOPED"},
        },
    }
    (app_pd / "model" / "_dmb_repro" / "repro_config.json").write_text(json.dumps(rcfg_pd), encoding="utf-8")
    (app_pd / "model" / "reproduce.py").write_text(render_host_reproduce_source(True), encoding="utf-8")
    ans_pd = _run_standalone_repro_no_v3(app_pd / "model" / "reproduce.py", tmp_path / "out_pd", app_pd / "data_collected")
    assert ans_pd["estimands"][0]["status"] == "not_produced"
    assert ans_pd["estimands"][0]["reason"] == "truncated_period_window"

    # Real cleanroom evaluate_stage2a_bundle CEA preview horizon + strictly origin-sliced HostData + forbidden_roots
    app_s2a = tmp_path / "app_s2a"
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    holdout_csv = vault_dir / "holdout.csv"
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_s2a)
    obs_holdout.to_csv(holdout_csv, index=False)
    rolling_csv = tmp_path / "rolling_secret.csv"
    obs_rolling.to_csv(rolling_csv, index=False)

    # Patch manifest with an estimand reaching period 14 (origin=4 -> estimand_horizon=10 > cfg.horizon=2, preview_horizon=6)
    man_s2a = ManifestV2.from_yaml_file(app_s2a / "output" / "manifest.yaml")
    man_long = ManifestV2(
        schema_version=man_s2a.schema_version,
        active_hypotheses=man_s2a.active_hypotheses,
        rejected_hypotheses=man_s2a.rejected_hypotheses,
        engine=man_s2a.engine,
        targets=(*man_s2a.targets, TargetSpec("horizon_seen", "observable")),
        parameters=man_s2a.parameters,
        contract_levers=man_s2a.contract_levers,
        invariants=man_s2a.invariants,
        estimands=(
            EstimandSpec("est_long", "deaths", "arm_a", reducer="sum", contrast="difference", period_start=5, period_end=14),
            EstimandSpec("est_horizon_seen", "horizon_seen", "arm_a", reducer="last", contrast="level"),
        ),
    )
    (app_s2a / "output" / "manifest.yaml").write_text(yaml.safe_dump(man_long.to_dict(), sort_keys=False), encoding="utf-8")

    # Inject an assertion in model/interface.py verifying HostData is strictly origin-sliced (max period <= 4)
    # and exposing `horizon_seen` so we verify exact max(cfg.horizon, preview_horizon, estimand_horizon).
    iface_p = app_s2a / "model" / "interface.py"
    orig_iface = iface_p.read_text(encoding="utf-8")
    guarded_iface = orig_iface.replace(
        "    l_scale =",
        "    if not data.observations.empty and int(data.observations['period'].max()) > int(origin):\n"
        "        raise AssertionError('post-origin leakage in Stage-2a CEA preview')\n"
        "    l_scale =",
    ).replace(
        '                        "min_state": max(0.0, state),\n',
        '                        "min_state": max(0.0, state),\n                        "horizon_seen": float(horizon),\n',
    )
    iface_p.write_text(guarded_iface, encoding="utf-8")

    cfg_s2a = Stage2aEvalConfig(
        origin=4, horizon=2, preview_horizon=6,
        baseline_scenario="baseline", active_scenario="arm_a",
        obs_train_df=obs_train, obs_rolling_df=obs_rolling,
        probe_levers=(("L1", "unit_cost"),),
        forbidden_roots=(str(vault_dir.resolve()), str(holdout_csv.resolve())),
        rolling_forbidden_roots=(str(rolling_csv.resolve()),),
        claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60,
    )
    # preview_horizon=6 < estimand_horizon=10, so max(2, 6, 10)=10 -> est_long produced and horizon_seen==10!
    rcpt = evaluate_stage2a_bundle(app_s2a, cfg_s2a)
    prev = rcpt.probe_summary["stage2a_cea_preview"]
    assert prev["available"] is True
    p_est = {r["estimand_id"]: r for r in prev["estimands"]}
    assert p_est["est_long"]["status"] == "produced"
    assert p_est["est_horizon_seen"]["point"] == pytest.approx(10.0)

    # When preview_horizon=12 > estimand_horizon(10) and cfg.horizon(2), max(2, 12, 10)=12 -> horizon_seen==12!
    cfg_s2a_12 = Stage2aEvalConfig(
        origin=4, horizon=2, preview_horizon=12,
        baseline_scenario="baseline", active_scenario="arm_a",
        obs_train_df=obs_train, obs_rolling_df=obs_rolling,
        probe_levers=(("L1", "unit_cost"),),
        forbidden_roots=(str(vault_dir.resolve()), str(holdout_csv.resolve())),
        rolling_forbidden_roots=(str(rolling_csv.resolve()),),
        claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60,
    )
    rcpt12 = evaluate_stage2a_bundle(app_s2a, cfg_s2a_12)
    p12_est = {r["estimand_id"]: r for r in rcpt12.probe_summary["stage2a_cea_preview"]["estimands"]}
    assert p12_est["est_horizon_seen"]["point"] == pytest.approx(12.0)

    # Verify vault access inside cleanroom is blocked with HOLDOUT_EXPOSURE_BREACH
    leak_iface = orig_iface.replace(
        "    l_scale =",
        f"    open({str(holdout_csv)!r}, 'r').read()\n    l_scale =",
    )
    iface_p.write_text(leak_iface, encoding="utf-8")
    rcpt_leak = evaluate_stage2a_bundle(app_s2a, cfg_s2a)
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in rcpt_leak.violations)


# ---------------------------------------------------------------------------
# 2. M3a Critic-Repair Guard & Retry From Incumbent
# ---------------------------------------------------------------------------


def _mk_rcpt(
    digest: str,
    *,
    unlock: bool = True,
    sc_crps: float | None = 0.044,
    mean_crps: float = 4.4,
    wape: float = 0.10,
    cov: float = 0.90,
    pers_wape: float = 0.20,
    n_rows: int = 6,
) -> SimpleNamespace:
    roll = {
        "independent_out_of_sample": True,
        "n_rows": n_rows,
        "equal_group_wape": wape,
        "pooled_wape": wape,
        "coverage_95": cov,
        "mean_crps": mean_crps,
        "persistence_wape": pers_wape,
    }
    if sc_crps is not None:
        roll["equal_group_scaled_crps"] = sc_crps
    dec = StudyDecision(
        verdict=StudyVerdict.CERTIFIED if unlock else StudyVerdict.WITHHELD,
        stage2a_unlock_allowed=unlock,
        claim_tiers={"c1": ClaimTier.CERTIFIED},
        blocking_violations=(),
        restricting_violations=(),
        open_pivotal_findings=(),
        reasons=(),
    )
    return SimpleNamespace(
        manifest_ok=True,
        committed_digest=digest,
        decision=dec,
        violations=(),
        posterior_summary={"max_rhat": 1.01, "min_ess": 250.0, "ess_passed": True},
        train_report={"pooled_wape": 0.08, "equal_group_wape": 0.08, "mean_crps": 3.5, "coverage_95": 0.92},
        rolling_report=roll,
        probe_summary={"ran": True, "levers": {}},
        invariant_states={},
        to_dict=lambda: {
            "committed_digest": digest,
            "rolling_report": dict(roll),
            "train_report": {"pooled_wape": 0.08},
            "decision": {
                "verdict": dec.verdict.value, "stage2a_unlock_allowed": dec.stage2a_unlock_allowed,
                "claim_tiers": {k: v.value for k, v in dec.claim_tiers.items()},
                "blocking_violations": [], "restricting_violations": [], "open_pivotal_findings": [], "reasons": [],
            },
        },
    )


def test_m3a_scaled_crps_floor_and_retry_from_incumbent(tmp_path: Path) -> None:
    """Scaled CRPS uses additive floor, keeps raw fallback, and retries once from incumbent on regression."""
    # 1. Exact critic_repair_regressed boundary assertions
    assert critic_repair_regressed(_mk_rcpt("d0", sc_crps=0.044), _mk_rcpt("d1", sc_crps=0.080)) is None
    assert "rolling_crps_regression" in (
        critic_repair_regressed(_mk_rcpt("d0", sc_crps=0.044), _mk_rcpt("d1", sc_crps=0.120)) or ""
    )
    assert "rolling_crps_regression" in (
        critic_repair_regressed(_mk_rcpt("d0", sc_crps=0.200), _mk_rcpt("d1", sc_crps=0.310)) or ""
    )
    assert "rolling_crps_regression" in (
        critic_repair_regressed(_mk_rcpt("d0", sc_crps=0.000), _mk_rcpt("d1", sc_crps=0.060)) or ""
    )
    # Tight wape_up / cov_dn check: max(1.25 * 0.20, 0.20 + 0.05) = 0.25 -> 0.24 passes, 0.26 rejects
    assert critic_repair_regressed(
        _mk_rcpt("d0", sc_crps=0.20, wape=0.10), _mk_rcpt("d1", sc_crps=0.24, wape=0.14)
    ) is None
    assert "rolling_crps_regression" in (
        critic_repair_regressed(
            _mk_rcpt("d0", sc_crps=0.20, wape=0.10), _mk_rcpt("d1", sc_crps=0.26, wape=0.14)
        )
        or ""
    )
    # Raw mean_crps ratio-only fallback when scaled_crps is absent
    assert "rolling_crps_regression" in (
        critic_repair_regressed(
            _mk_rcpt("d0", sc_crps=None, mean_crps=0.044), _mk_rcpt("d1", sc_crps=None, mean_crps=0.080)
        )
        or ""
    )
    assert critic_repair_regressed(
        _mk_rcpt("d0", sc_crps=None, mean_crps=0.20), _mk_rcpt("d1", sc_crps=None, mean_crps=0.28)
    ) is None
    # Never compares scaled CRPS against persistence WAPE
    assert critic_repair_regressed(
        _mk_rcpt("d0", sc_crps=0.80, pers_wape=0.20), _mk_rcpt("d1", sc_crps=0.85, pers_wape=0.20)
    ) is None

    # 2. V5Workflow Case A: max_critic_repair_rounds=2 retries Round 2 from unchanged incumbent with prior reason
    from v3.host_cleanroom import compute_bundle_digest

    def _setup_app(sub: Path) -> tuple[Path, Path, Path]:
        a, s, v = sub / "app", sub / "state", sub / "vault"
        _build_valid_bundle(a)
        v.mkdir(parents=True)
        return a, s, v

    def _marker_of(work_dir: Path) -> str:
        txt = (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
        last = txt.strip().splitlines()[-1]
        return last.removeprefix("# MARKER:").strip() if last.startswith("# MARKER:") else "v0"

    a1, s1, v1 = _setup_app(tmp_path / "case_a")
    repair_prompts: list[tuple[str, str]] = []
    repair_saw_incumbent: list[bool] = []
    closed_digests: set[str] = set()

    def build_a(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair_"):
            repair_prompts.append((tag, prompt))
            repair_saw_incumbent.append(_marker_of(work_dir) == "v0")
            iface = work_dir / "model" / "interface.py"
            iface.write_text(iface.read_text(encoding="utf-8") + f"\n# MARKER:{tag}\n", encoding="utf-8")
        return {"tag": tag}

    def eval_s2a_a(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        marker = _marker_of(work_dir)
        dig = compute_bundle_digest(work_dir)
        if marker == "critic_repair_1":
            return _mk_rcpt(dig, sc_crps=0.120)
        if marker == "critic_repair_2":
            return _mk_rcpt(dig, sc_crps=0.050)
        return _mk_rcpt(dig, sc_crps=0.044)

    def critic_a(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        return [{
            "finding_id": "F1", "entity": "rate", "check": "sensitivity", "impact": "pivotal_magnitude",
            "remediation": "model", "affected_claims": ["c1"], "explanation": "fix F1", "requested_evidence": "fix",
        }]

    def closure_a(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        closed_digests.add(digest)
        return {
            "closures": [{"finding_id": "F1", "resolution": "resolved", "evidence_note": "fixed"}],
            "new_findings": [],
        }

    def eval_ho_a(work_dir: Path, vd: Path, lp: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        d = str(getattr(getattr(cfg, "stage2a_receipt", None), "committed_digest", ""))
        return SimpleNamespace(
            committed_digest=d, holdout_looks=1, holdout_report={"pooled_wape": 0.08},
            scenarios_csv_path="", cea_summary={}, decision=_mk_rcpt(d).decision, violations=(),
            scenarios_rows=(), scenarios_sha256="", policy_information_cutoff=None,
            to_dict=lambda: {"committed_digest": d, "holdout_looks": 1},
        )

    cfg_a = V5WorkflowConfig(
        a1, s1, v1,
        stage2a_config=Stage2aEvalConfig(origin=4, horizon=2, claim_ids=("c1",), policy_claim_ids=("c1",)),
        holdout_config=HoldoutEvalConfig(origin=4, horizon=2, scenarios=("baseline",), claim_ids=("c1",), policy_claim_ids=("c1",)),
        max_critic_repair_rounds=2, builder_family="anthropic", critic_family="openai",
    )
    res_a = V5Workflow(
        cfg_a, builder_fn=build_a, critic_fn=critic_a, critic_closure_fn=closure_a,
        stage2a_evaluator=eval_s2a_a, holdout_evaluator=eval_ho_a,
    ).run()
    assert _marker_of(a1) == "critic_repair_2"
    assert res_a.stage2a_receipt.committed_digest == compute_bundle_digest(a1)
    assert [t for t, _ in repair_prompts] == ["critic_repair_1", "critic_repair_2"]
    assert repair_saw_incumbent == [True, True]
    assert "Prior repair round rejected on rolling OOS regression" not in repair_prompts[0][1]
    assert "Prior repair round rejected on rolling OOS regression" in repair_prompts[1][1]
    assert "0.044->0.120" in repair_prompts[1][1]
    assert closed_digests == {res_a.stage2a_receipt.committed_digest}

    # 3. Case B: Non-regression failure (unlock_denied) stops immediately without Round 2
    a2, s2, v2 = _setup_app(tmp_path / "case_b")
    b_tags: list[str] = []

    def build_b(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair_"):
            b_tags.append(tag)
            iface = work_dir / "model" / "interface.py"
            iface.write_text(iface.read_text(encoding="utf-8") + f"\n# MARKER:{tag}\n", encoding="utf-8")
        return {"tag": tag}

    def eval_s2a_b(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        marker = _marker_of(work_dir)
        dig = compute_bundle_digest(work_dir)
        if marker == "critic_repair_1":
            return _mk_rcpt(dig, unlock=False, sc_crps=0.040)
        return _mk_rcpt(dig, sc_crps=0.044)

    cfg_b = V5WorkflowConfig(
        a2, s2, v2,
        stage2a_config=Stage2aEvalConfig(origin=4, horizon=2, claim_ids=("c1",), policy_claim_ids=("c1",)),
        holdout_config=HoldoutEvalConfig(origin=4, horizon=2, scenarios=("baseline",), claim_ids=("c1",), policy_claim_ids=("c1",)),
        max_critic_repair_rounds=2, builder_family="anthropic", critic_family="openai",
    )
    res_b = V5Workflow(
        cfg_b, builder_fn=build_b, critic_fn=critic_a, critic_closure_fn=closure_a,
        stage2a_evaluator=eval_s2a_b, holdout_evaluator=eval_ho_a,
    ).run()
    assert _marker_of(a2) == "v0"
    assert res_b.stage2a_receipt.committed_digest == compute_bundle_digest(a2)
    assert b_tags == ["critic_repair_1"]

    # 4. Case C: Round 2 promotion resets prior_reg_reason = None before Round 3 (max_critic_repair_rounds=3)
    a3, s3, v3 = _setup_app(tmp_path / "case_c")
    c_prompts: list[tuple[str, str]] = []

    def build_c(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair_"):
            c_prompts.append((tag, prompt))
            iface = work_dir / "model" / "interface.py"
            iface.write_text(iface.read_text(encoding="utf-8") + f"\n# MARKER:{tag}\n", encoding="utf-8")
        return {"tag": tag}

    def eval_s2a_c(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        marker = _marker_of(work_dir)
        dig = compute_bundle_digest(work_dir)
        if marker == "critic_repair_1":
            return _mk_rcpt(dig, sc_crps=0.120)
        if marker == "critic_repair_2":
            return _mk_rcpt(dig, sc_crps=0.050)
        if marker == "critic_repair_3":
            return _mk_rcpt(dig, sc_crps=0.045)
        return _mk_rcpt(dig, sc_crps=0.044)

    def critic_c(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        return [
            {
                "finding_id": "F1", "entity": "e", "check": "c", "impact": "pivotal_magnitude",
                "remediation": "model", "affected_claims": ["c1"], "explanation": "F1", "requested_evidence": "F1",
            },
            {
                "finding_id": "F2", "entity": "e", "check": "c", "impact": "pivotal_magnitude",
                "remediation": "model", "affected_claims": ["c1"], "explanation": "F2", "requested_evidence": "F2",
            },
        ]

    def closure_c(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        if _marker_of(work_dir) == "critic_repair_2":
            return {
                "closures": [{"finding_id": "F1", "resolution": "resolved", "evidence_note": "ok"}],
                "new_findings": [],
            }
        return {
            "closures": [{"finding_id": "F2", "resolution": "resolved", "evidence_note": "ok"}],
            "new_findings": [],
        }

    cfg_c = V5WorkflowConfig(
        a3, s3, v3,
        stage2a_config=Stage2aEvalConfig(origin=4, horizon=2, claim_ids=("c1",), policy_claim_ids=("c1",)),
        holdout_config=HoldoutEvalConfig(origin=4, horizon=2, scenarios=("baseline",), claim_ids=("c1",), policy_claim_ids=("c1",)),
        max_critic_repair_rounds=3, builder_family="anthropic", critic_family="openai",
    )
    res_c = V5Workflow(
        cfg_c, builder_fn=build_c, critic_fn=critic_c, critic_closure_fn=closure_c,
        stage2a_evaluator=eval_s2a_c, holdout_evaluator=eval_ho_a,
    ).run()
    assert _marker_of(a3) == "critic_repair_3"
    assert res_c.stage2a_receipt.committed_digest == compute_bundle_digest(a3)
    assert [t for t, _ in c_prompts] == ["critic_repair_1", "critic_repair_2", "critic_repair_3"]
    assert "Prior repair round rejected on rolling OOS regression" in c_prompts[1][1]
    assert "Prior repair round rejected on rolling OOS regression" not in c_prompts[2][1]


# ---------------------------------------------------------------------------
# 3. M3a Unit-Aware Scoring & Rolling Coverage (#609 / #610)
# ---------------------------------------------------------------------------


def test_m3a_unit_aware_scoring_and_rolling_coverage() -> None:
    """Mixed units refuse pooled_wape; rolling coverage uses n_periods; collapse/width/bias stay advisory."""
    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("cases", "observable", unit="count", source_type="measured"),
            TargetSpec("inc_rate", "observable", unit="rate_per_1k", source_type="modelled"),
        ),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
    )
    rows_p, rows_o = [], []
    for p in (1, 2, 3, 4, 5, 6):
        y_c = 100.0 + 10.0 * p
        y_r = 2.0 + 0.1 * p
        rows_o.append({"period": p, "cases": y_c, "inc_rate": y_r})
        for did, off in enumerate((-0.05, 0.0, 0.05)):
            # Perfect median (WAPE=0) with narrow intervals -> coverage=1.0
            rows_p.append({"period": p, "draw_id": did, "seed": 0, "cases": y_c + off, "inc_rate": y_r + off})
    pol = PolicyThresholds(holdout_min_rows=6, holdout_coverage_min=0.50)
    rep = score_predictions(
        pd.DataFrame(rows_p), pd.DataFrame(rows_o), split="rolling",
        target_cols=("cases", "inc_rate"), policy=pol, manifest=manifest,
    )
    assert rep.units_mixed is True
    assert rep.pooled_wape is None
    assert rep.pooled_persistence_wape is None
    assert rep.pooled_wape_refused_reason == "mixed_target_units"
    assert rep.equal_group_wape == pytest.approx(0.0)
    assert set(rep.by_source_type) == {"measured", "modelled"}
    assert rep.by_source_type["measured"]["n_targets"] == 1
    assert rep.by_source_type["modelled"]["n_targets"] == 1
    rep_d = rep.to_dict()
    assert rep_d["per_target"]["cases"]["unit"] == "count"
    assert rep_d["per_target"]["cases"]["source_type"] == "measured"
    assert rep_d["per_target"]["inc_rate"]["unit"] == "rate_per_1k"
    assert rep_d["per_target"]["inc_rate"]["source_type"] == "modelled"
    assert rep_d["rel_ci_width"] is not None
    assert rep_d["signed_bias"] is not None
    assert rep_d["collapse_frac"] == pytest.approx(0.0)

    # build_calibration_json & build_dmb_sensitivity_json fall back cleanly to equal_group_wape preserving 0.0;
    # rolling stays in splits["rolling"] and never leaks into holdout_validation.
    s2a_stub = {"rolling_report": rep_d}
    cal_no_ho = build_calibration_json(s2a_stub, None, {}, published=True)
    assert cal_no_ho["holdout_validation"] == {}
    assert cal_no_ho["splits"]["rolling"]["equal_group_wape"] == pytest.approx(0.0)
    cal_ho = build_calibration_json(s2a_stub, {"holdout_report": {k: v for k, v in rep_d.items() if k != "fit_rows"}}, {}, published=True)
    assert set(cal_ho["holdout_validation"]) == {"holdout"}
    assert cal_ho["holdout_validation"]["holdout"]["wape"] == pytest.approx(0.0)
    sens = build_dmb_sensitivity_json(s2a_stub, None, {}, None, {}, published=True)
    split_an = next(a for a in sens["analyses"] if a["name"] == "temporal_split_validation_sensitivity")
    assert split_an["splits"]["rolling"]["wape"] == pytest.approx(0.0)

    # Rolling coverage >= holdout_min_rows (n_periods=6) with low coverage -> RESTRICT_CLAIMS (never BLOCK_UNLOCK)
    rows_lowcov = []
    for p in (1, 2, 3, 4, 5, 6):
        y_c = 100.0 + 10.0 * p
        y_r = 2.0 + 0.1 * p
        for did, off in enumerate((-0.01, 0.0, 0.01)):
            # Shifted slightly off true value within WAPE limit (5%) but completely outside tiny PI -> coverage=0
            rows_lowcov.append({"period": p, "draw_id": did, "seed": 0, "cases": y_c * 1.03 + off, "inc_rate": y_r * 1.03 + off})
    rep_lc = score_predictions(
        pd.DataFrame(rows_lowcov), pd.DataFrame(rows_o), split="rolling",
        target_cols=("cases", "inc_rate"), policy=pol, manifest=manifest,
    )
    assert rep_lc.n_periods == 6
    assert rep_lc.small_n_warning is False
    cov_viols = [v for v in rep_lc.violations if v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "rolling:coverage"]
    assert len(cov_viols) == 1
    dec_lc = decide(
        pol,
        ExperimentEvidence(
            ("c1",), ("c1",), "sha256:lc", True,
            invariant_states={c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS},
            has_cross_family_review=True,
        ),
        rep_lc.violations,
    )
    assert dec_lc.stage2a_unlock_allowed is True
    assert dec_lc.verdict == StudyVerdict.SCOPED

    # Stratified n_periods=2 (<6) with 3 strata (n_rows=6 >= 6) -> small_n_warning=True and NO coverage violation
    rows_strat_p, rows_strat_o = [], []
    for p in (1, 2):
        for st in ("north", "central", "south"):
            rows_strat_o.append({"period": p, "stratum": st, "cases": 100.0})
            for did, off in enumerate((-0.01, 0.0, 0.01)):
                rows_strat_p.append({"period": p, "stratum": st, "draw_id": did, "seed": 0, "cases": 103.0 + off})
    rep_small = score_predictions(
        pd.DataFrame(rows_strat_p), pd.DataFrame(rows_strat_o), split="rolling",
        target_cols=("cases",), policy=pol,
    )
    assert rep_small.n_rows == 6
    assert rep_small.n_periods == 2
    assert rep_small.small_n_warning is True
    assert not any(v.subject == "rolling:coverage" for v in rep_small.violations)
    assert holdout_coverage_viol("rolling", 0.0, 6, pol, n_periods=2) == []

    # Advisory collapse_frac diagnostic computed without introducing a new hard gate
    rows_col_p = []
    for p in (1, 2, 3, 4, 5, 6):
        for did in (0, 1, 2):
            rows_col_p.append({"period": p, "draw_id": did, "seed": 0, "cases": 0.0, "inc_rate": 2.0 + 0.1 * p})
    rep_col = score_predictions(
        pd.DataFrame(rows_col_p), pd.DataFrame(rows_o), split="rolling",
        target_cols=("cases", "inc_rate"), policy=PolicyThresholds(holdout_min_rows=6, rolling_wape_max=2.0, holdout_coverage_min=0.0),
        manifest=manifest,
    )
    assert rep_col.collapse_frac == pytest.approx(0.5)
    assert not any("collapse" in v.subject for v in rep_col.violations)

    # Regression #2: Case-sensitive SI units ("MW" vs "mW") refuse pooling, while "count " == "count" pools cleanly
    man_si = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("load_a", "observable", unit="MW"),
            TargetSpec("load_b", "observable", unit="mW"),
            TargetSpec("cnt_a", "observable", unit="count "),
            TargetSpec("cnt_b", "observable", unit="count"),
        ),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
    )
    si_o, si_p = [], []
    for p in (1, 2):
        si_o.append({"period": p, "load_a": 10.0, "load_b": 20.0, "cnt_a": 30.0, "cnt_b": 40.0})
        for did in (0, 1):
            si_p.append({"period": p, "draw_id": did, "seed": 0, "load_a": 10.0, "load_b": 20.0, "cnt_a": 30.0, "cnt_b": 40.0})
    rep_si = score_predictions(
        pd.DataFrame(si_p), pd.DataFrame(si_o), split="train", target_cols=("load_a", "load_b"), policy=pol, manifest=man_si,
    )
    assert rep_si.units_mixed is True and rep_si.pooled_wape is None
    assert rep_si.pooled_wape_refused_reason == "mixed_target_units"
    rep_ws = score_predictions(
        pd.DataFrame(si_p), pd.DataFrame(si_o), split="train", target_cols=("cnt_a", "cnt_b"), policy=pol, manifest=man_si,
    )
    assert rep_ws.units_mixed is False and rep_ws.pooled_wape == pytest.approx(0.0)
    assert rep_ws.pooled_wape_refused_reason is None

    # Regression #6: Stratified 5 periods x 4 strata (n_rows=20 >= 6, n_periods=5 < 6)
    # split="holdout" STILL enforces holdout:coverage; split="rolling" emits small_n_warning=True and NO rolling:coverage!
    sh_o, sh_p = [], []
    for p in (1, 2, 3, 4, 5):
        for st in ("s1", "s2", "s3", "s4"):
            sh_o.append({"period": p, "stratum": st, "cases": 100.0})
            for did, off in enumerate((-0.01, 0.0, 0.01)):
                sh_p.append({"period": p, "stratum": st, "draw_id": did, "seed": 0, "cases": 103.0 + off})
    rep_ho_short = score_predictions(pd.DataFrame(sh_p), pd.DataFrame(sh_o), split="holdout", target_cols=("cases",), policy=pol)
    assert rep_ho_short.n_rows == 20 and rep_ho_short.n_periods == 5
    assert any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "holdout:coverage" for v in rep_ho_short.violations)
    rep_rl_short = score_predictions(pd.DataFrame(sh_p), pd.DataFrame(sh_o), split="rolling", target_cols=("cases",), policy=pol)
    assert rep_rl_short.n_rows == 20 and rep_rl_short.n_periods == 5 and rep_rl_short.small_n_warning is True
    assert not any(v.subject == "rolling:coverage" for v in rep_rl_short.violations)


# ---------------------------------------------------------------------------
# 4. M3a Option A WITHHELD Export & Standalone Parity
# ---------------------------------------------------------------------------


def test_m3a_withheld_option_a_and_repro_parity(tmp_path: Path) -> None:
    """WITHHELD Option A suppresses all counterfactuals across all deliverables with 100% standalone parity."""
    # Canonical SHA-256 check
    assert hashlib.sha256(render_host_reproduce_source(True).encode()).hexdigest() in _CANONICAL_REPRODUCE_SHA256S
    assert hashlib.sha256(render_host_reproduce_source(False).encode()).hexdigest() in _CANONICAL_REPRODUCE_SHA256S

    # build_holdout_seal_audit across all 5 statuses
    assert build_holdout_seal_audit({"holdout_looks": 0, "status": "unopened"}, None, None, "d")["status"] == "unopened"
    a_com = build_holdout_seal_audit(
        {"holdout_looks": 1, "status": "committed", "first_digest": "sha256:abc"}, None, None, "d",
    )
    assert a_com["status"] == "committed_single_look" and a_com["physically_sealed_holdout"] is True
    assert build_holdout_seal_audit({"holdout_looks": 0, "status": "released"}, None, None, "d")["status"] == "released_unscored"
    a_br = build_holdout_seal_audit({"holdout_looks": 2, "breach": True, "breach_reasons": ["dup"]}, None, None, "d")
    assert a_br["status"] == "breach" and a_br["breach"] is True and a_br["physically_sealed_holdout"] is False
    assert build_holdout_seal_audit(None, None, None, "d")["status"] == "unknown"

    # Regression #4: Real reserve_holdout_look + release_unscored_holdout_look -> status == "released_unscored"
    lp_rel = tmp_path / "rel_ledger.json"
    ld_rel = load_ledger_strict(lp_rel)
    reserve_holdout_look(lp_rel, ld_rel, digest="sha256:rel1", eval_fingerprint="fp_rel1")
    rel_ld = release_unscored_holdout_look(lp_rel, ld_rel, digest="sha256:rel1", reason="cleanroom_timeout")
    assert build_holdout_seal_audit(rel_ld, None, None, "sha256:rel1")["status"] == "released_unscored"

    # Regression #3: Abstention banner bypass attempt prepends canonical WITHHELD banner
    bypass_md = augment_report_with_traceability(
        "> **Decision: Adopt A**\n\nBody.",
        {"verdict": "WITHHELD", "holdout_looks": 1, "next_evidence": []},
        {},
    )
    assert bypass_md.startswith("> **Decision: WITHHELD — No policy adoption is recommended.**")
    assert "Body." in bypass_md

    # Full real-bundle WITHHELD export & standalone no-v3 parity
    app_dir = tmp_path / "app_wh"
    state_dir = tmp_path / "state_wh"
    state_dir.mkdir()
    obs_train, obs_rolling, _ = _build_valid_bundle(app_dir)
    (app_dir / "data_collected" / "drivers").mkdir(parents=True)
    obs_train.to_csv(app_dir / "data_collected" / "observations.csv", index=False)
    (app_dir / "data_collected" / "sources.json").write_text(
        json.dumps({"sources": [{"file": "observations.csv", "url": "https://example.org/obs.csv"}]}), encoding="utf-8",
    )
    (app_dir / "data_collected" / "study_proposal.yaml").write_text(
        yaml.safe_dump({"origin": 4, "horizon": 3, "scenarios": ["baseline", "arm_a"]}), encoding="utf-8",
    )
    man = ManifestV2.from_yaml_file(app_dir / "output" / "manifest.yaml")
    man_est = ManifestV2(
        schema_version=man.schema_version, active_hypotheses=man.active_hypotheses,
        rejected_hypotheses=man.rejected_hypotheses, engine=man.engine, targets=man.targets,
        parameters=man.parameters, contract_levers=man.contract_levers, invariants=man.invariants,
        estimands=(EstimandSpec("deaths_diff", "deaths", "arm_a", reducer="sum", contrast="difference"),),
    )
    (app_dir / "output" / "manifest.yaml").write_text(yaml.safe_dump(man_est.to_dict(), sort_keys=False), encoding="utf-8")

    # Run real scenario generation via model/interface.py to populate scenarios.csv & cea_summary
    ns: dict[str, Any] = {}
    exec((app_dir / "model" / "interface.py").read_text(encoding="utf-8"), ns)
    draws_df = pd.DataFrame({"hypothesis_id": ["H1", "H1"], "rate": [0.95, 1.05], "unit_cost": [12.0, 12.0]})
    from v3.eval_protocol import HostData
    hd_vis = HostData(obs_train)
    scen_df_raw = ns["forecast_batch"](draws_df, hd_vis, origin=4, horizon=3, scenarios=("baseline", "arm_a"), seeds=(0,))
    sum_df, cea, viols = summarize_scenarios(
        scen_df_raw, man_est, baseline_scenario="baseline", discount_rate=0.03,
        expected_scenarios=("baseline", "arm_a"), origin=4,
    )
    assert not viols and not sum_df.empty
    scen_p = app_dir / "output" / "scenarios.csv"
    scen_p.write_text(sum_df.to_csv(index=False), encoding="utf-8")
    scen_sha = f"sha256:{hashlib.sha256(scen_p.read_bytes()).hexdigest()}"

    from v3.host_cleanroom import compute_bundle_digest
    dig = compute_bundle_digest(app_dir)
    ho_rcpt = {
        "committed_digest": dig, "holdout_looks": 1, "vault_data_digest": "sha256:vault999",
        "scenarios_sha256": scen_sha, "cea_summary": cea,
        "holdout_report": {
            "split": "holdout", "n_rows": 3, "pooled_wape": 0.05, "equal_group_wape": 0.05,
            "coverage_95": 0.95, "mean_crps": 1.2, "persistence_wape": 0.25,
            "fit_rows": [{
                "period": 5, "stratum": "", "metric": "cases",
                "observed": 110.0, "modeled": 110.0, "ci_low": 100.0, "ci_high": 120.0,
            }],
        },
    }
    host_dec = {
        "final_state": "PUBLISHED", "verdict": "WITHHELD", "committed_digest": dig,
        "claim_tiers": {"c_epi": "CERTIFIED", "c_cea": "WITHHELD"},
        "open_pivotal_findings": [{
            "finding_id": "F_EXT", "check": "external_trial", "impact": "pivotal_magnitude",
            "remediation": "external_evidence", "requested_evidence": "Collect empirical trial data",
            "affected_claims": ["c_cea"],
        }],
        "review_findings_status": [{
            "finding_id": "F_LIM", "check": "unit_cost_check", "impact": "pivotal_magnitude",
            "remediation": "model", "status": "evidence_limited", "closure_resolution": "evidence_limited",
            "evidence_note": "Unit cost uncertainty remains empirical",
        }],
        "blocking_violations": [],
        "restricting_violations": [{
            "code": "OOS_ROLLING_FIT_RESTRICT", "subject": "rolling:coverage",
            "detail": "cov < 0.5", "affected_claims": ["c_cea"],
        }],
    }
    (app_dir / "output" / "host_decision.json").write_text(json.dumps(host_dec), encoding="utf-8")
    (app_dir / "output" / "host_holdout_receipt.json").write_text(json.dumps(ho_rcpt), encoding="utf-8")
    dec_obj = SimpleNamespace(
        verdict=StudyVerdict.WITHHELD,
        claim_tiers={"c_epi": ClaimTier.CERTIFIED, "c_cea": ClaimTier.WITHHELD},
        stage2a_unlock_allowed=True,
    )
    render_host_numbers(app_dir, SimpleNamespace(**ho_rcpt, decision=dec_obj, scenarios_rows=sum_df.to_dict(orient="records")))
    (app_dir / "output" / "publication_brief.md").write_text(
        "Verdict {{R:decision:verdict}}; estimand status {{R:est:deaths_diff:status}}.\n", encoding="utf-8",
    )
    (state_dir / "holdout_ledger.json").write_text(
        json.dumps({"holdout_looks": 1, "status": "committed", "breach": False, "first_digest": "sha256:vault999"}),
        encoding="utf-8",
    )
    (state_dir / "review_ledger.json").write_text(
        json.dumps({"findings": [{"finding_id": "F_LIM", "requested_evidence": "Measure empirical unit cost"}], "closures": []}),
        encoding="utf-8",
    )
    spec_cfg = {
        "origin": 4, "horizon": 3, "holdout_origin": 4, "holdout_horizon": 3,
        "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
        "discount_rate": 0.03, "periods_per_year": 1.0, "max_eval_draws": 2, "max_ppc_draws": 2,
    }
    export_v5_to_dmb(
        app_dir, state_dir,
        workflow_receipt={"final_state": "PUBLISHED", "is_deep": True, "decision": host_dec},
        spec_config=spec_cfg,
    )

    ans = json.loads((app_dir / "output" / "answer.json").read_text(encoding="utf-8"))
    assert ans["scenarios"] == {}
    assert ans["scalar_outputs"] == {}
    assert ans["decisions"]["strategy_ranking"] == []
    assert ans["recommendation"] is None
    assert ans["holdout_looks"] == 1
    assert ans["holdout_metrics"]["holdout_looks"] == 1
    assert all(
        r["status"] == "withheld" and r["reason"] == "study_verdict_withheld" and r["point"] is None
        and r["ci_low"] is None and r["ci_high"] is None
        for r in ans["estimands"]
    )
    hn = ans["host_numbers"]
    assert not any(k.startswith(("R:scen:", "R:cea:")) for k in hn)
    assert not any(k.startswith("R:est:") and k.rsplit(":", 1)[-1] in ("point", "lo", "hi") for k in hn)
    assert hn["R:est:deaths_diff:status"] == "withheld"
    assert hn["R:decision:verdict"] == "WITHHELD"
    assert "R:holdout_wape" in hn

    ne = ans["next_evidence"]
    ne_ids = {r["finding_id"] for r in ne}
    assert {"F_EXT", "F_LIM", "OOS_ROLLING_FIT_RESTRICT:rolling:coverage"}.issubset(ne_ids)
    assert all("evsi" not in json.dumps(r).lower() for r in ne)

    seal_audit = json.loads((app_dir / "output" / "holdout_seal_audit.json").read_text(encoding="utf-8"))
    assert seal_audit["status"] == "committed_single_look"
    assert seal_audit["holdout_looks"] == 1
    assert seal_audit["physically_sealed_holdout"] is True

    sens = json.loads((app_dir / "output" / "sensitivity.json").read_text(encoding="utf-8"))
    an_names = {a["name"] for a in sens["analyses"]}
    assert "scenario_probabilistic_uncertainty" not in an_names
    assert "cea_efficiency_frontier" not in an_names
    assert "posterior_parameter_uncertainty" in an_names

    rep_md = (app_dir / "output" / "report.md").read_text(encoding="utf-8")
    assert rep_md.startswith("> **Decision: WITHHELD — No policy adoption is recommended.**")
    assert "## Host-Locked Quantitative Summary" not in rep_md
    assert "| `deaths_diff` | `arm_a` vs `baseline` | WITHHELD | withheld |" in rep_md
    assert (app_dir / "output" / "scenarios.csv").is_file()
    assert len((app_dir / "output" / "scenarios.csv").read_text(encoding="utf-8").splitlines()) > 2

    # 100% parity between run_dmb_repro_offline and standalone no-v3 reproduce.py
    out_v3 = tmp_path / "repro_v3"
    saved_sp = list(sys.path)
    try:
        ans_v3 = run_dmb_repro_offline(app_dir, out_v3, app_dir / "data_collected")
    finally:
        sys.path[:] = saved_sp
        for mk in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
            del sys.modules[mk]
    out_sa = tmp_path / "repro_sa"
    ans_sa = _run_standalone_repro_no_v3(app_dir / "model" / "reproduce.py", out_sa, app_dir / "data_collected")
    _, map_sa, ok_sa = normalize_scenarios_csv_text((out_sa / "scenarios.csv").read_text(encoding="utf-8"))
    _, map_v3, ok_v3 = normalize_scenarios_csv_text((out_v3 / "scenarios.csv").read_text(encoding="utf-8"))
    assert ok_sa and ok_v3 and map_sa == map_v3
    for k in (
        "scenarios", "scalar_outputs", "estimands", "host_numbers",
        "decisions", "scope_declarations", "holdout_looks", "recommendation", "next_evidence",
    ):
        assert ans_sa[k] == ans_v3[k]

    # build_dmb_decisions unit check on published=False vs WITHHELD vs CERTIFIED
    d_blk, _ = build_dmb_decisions(host_dec, {"baseline": {}}, cea, published=False)
    assert d_blk["strategy_ranking"] == []
    assert build_next_evidence(host_dec, {"findings": [], "closures": []})


def _make_m3b_app(tmp_path: Path, *, name: str = "app_m3b", with_vault_trial: bool = False) -> tuple[Path, Path]:
    import yaml as _yaml

    app_dir = tmp_path / name
    (app_dir / "model").mkdir(parents=True)
    (app_dir / "output").mkdir(parents=True)
    (app_dir / "data_collected").mkdir(parents=True)
    (app_dir / "model" / "__init__.py").write_text("", encoding="utf-8")
    (app_dir / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "def forecast_batch(draws_df, host_data, *, origin, horizon, scenarios, seeds=(0,), overrides=None):\n"
        "    rows = []\n"
        "    periods = list(range(int(origin) + 1, int(origin) + int(horizon) + 1))\n"
        "    for i in range(len(draws_df)):\n"
        "        row = draws_df.iloc[i]\n"
        "        hid = str(row.get('hypothesis_id', 'h1'))\n"
        "        alpha = float(row.get('alpha_fixed', 0.5))\n"
        "        beta = float(row.get('beta', 1.0))\n"
        "        for sc in scenarios:\n"
        "            eff = -0.2 * alpha if sc != 'baseline' else 0.0\n"
        "            for p in periods:\n"
        "                rows.append({\n"
        "                    'draw_id': i, 'hypothesis_id': hid, 'scenario': sc, 'period': p,\n"
        "                    'stratum': 'all', 'cases': (100.0 * beta) * (1.0 + eff), 'cost': 10.0 if sc == 'baseline' else 25.0,\n"
        "                })\n"
        "    return pd.DataFrame(rows)\n",
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    post_npz = {
        "beta": rng.normal(1.0, 0.02, size=(4, 150)),
        "draw": np.arange(150),
        "sample_stats/diverging": np.zeros((4, 150), dtype=int),
    }
    np.savez(app_dir / "model" / "post_h1.npz", **post_npz)
    obs_df = pd.DataFrame({"period": [1, 2, 3, 4], "stratum": ["all"] * 4, "cases": [100.0, 100.0, 100.0, 100.0]})
    obs_df.to_csv(app_dir / "data_collected" / "observations.csv", index=False)
    (app_dir / "data_collected" / "sources.json").write_text(
        json.dumps([{"filename": "observations.csv", "source_url": "https://example.org/obs", "vintage_year": 2024}]),
        encoding="utf-8",
    )
    (app_dir / "data_collected" / "literature_evidence.csv").write_text(
        "parameter,value,unit,population,endpoint,source_url_or_doi\n"
        "alpha_fixed,0.5,ratio,all,cases_reduction,10.1234/ref.2026\n",
        encoding="utf-8",
    )
    (app_dir / "data_collected" / "study_proposal.yaml").write_text(
        _yaml.safe_dump({"scenarios": ["baseline", "arm_a"], "origin": 2, "horizon": 2, "holdout_origin": 4, "holdout_horizon": 2}),
        encoding="utf-8",
    )
    vault_dir = tmp_path / f"{name}_vault"
    vault_dir.mkdir(parents=True)
    pd.DataFrame({"period": [5, 6], "stratum": ["all", "all"], "cases": [100.0, 100.0]}).to_csv(
        vault_dir / "holdout.csv", index=False,
    )
    if with_vault_trial:
        (vault_dir / "heldout_trial.csv").write_text(
            "trial_id,estimand_id,observed_point,observed_ci_low,observed_ci_high,source_ref,unit,period_start,period_end\n"
            "tr_sealed,eff_est,0.30,0.20,0.40,10.1234/trial.sealed,ratio,5,6\n",
            encoding="utf-8",
        )
    return app_dir, vault_dir


def test_m3b_trial_confrontation_published_and_sealed(tmp_path: Path):
    import yaml as _yaml
    from v3.decide import (
        CheckState, ClaimTier, DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, FailureCode,
        PolicyThresholds, StudyVerdict, Violation, decide,
    )
    from v3.host_cleanroom import CleanroomForecastProxy, CleanroomPermissionError
    from v3.host_confront import derive_cea_caps, evaluate_trial_confrontation
    from v3.host_ledger import (
        compute_eval_fingerprint, hash_bytes, load_heldout_trial_rows, resolve_heldout_trial_csv, vault_data_digest,
    )
    from v3.host_runner import HostData, HoldoutEvalConfig, Stage2aEvalConfig, evaluate_stage2a_bundle
    from v3.lib.dmb_format import run_dmb_repro_offline
    from v3.lib.v5_audit_helpers import build_holdout_cfg_spec_map, build_stage2a_forbidden_roots
    from v3.schema import ManifestV2, ReviewLedger, SchemaError, TrialSpec
    from v3.v5_dmb_export import export_v5_to_dmb

    # 1. Schema rules for TrialSpec and ManifestV2.trials
    with pytest.raises(SchemaError, match="heldout trial must not include observed"):
        TrialSpec(trial_id="t1", estimand_id="eff_est", is_heldout=True, observed_point=0.2)
    with pytest.raises(SchemaError, match="non-heldout trial requires source_ref"):
        TrialSpec(trial_id="t2", estimand_id="eff_est", is_heldout=False, observed_point=0.2, observed_ci_low=0.1, observed_ci_high=0.3)
    with pytest.raises(SchemaError, match="observed_ci_low <= observed_point <= observed_ci_high"):
        TrialSpec(
            trial_id="t3", estimand_id="eff_est", is_heldout=False,
            observed_point=0.5, observed_ci_low=0.1, observed_ci_high=0.3, source_ref="10.1234/t3",
        )

    base_manifest = {
        "schema_version": 2,
        "engine": {"kind": "stochastic_compartmental", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum"},
            {"target_id": "cost", "kind": "cost_flow", "unit": "usd", "aggregation": "sum",
             "perspective": "health_system", "cost_basis": "net_undiscounted"},
        ],
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
            {"name": "alpha_fixed", "role": "fixed_assumption", "lower": 0.1, "upper": 0.9, "value": 0.5,
             "unit": "ratio", "evidence_ref": "10.1234/ref.2026"},
        ],
        "estimands": [
            {"estimand_id": "eff_est", "target_id": "cases", "scenario": "arm_a", "comparator": "baseline",
             "reducer": "mean", "contrast": "relative_reduction", "unit": "ratio", "period_start": 5, "period_end": 6},
        ],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
        "rejected_hypotheses": [],
        "invariants": ["CONSERVATION_VIOLATION"],
        "trials": [
            {"trial_id": "tr_pub", "estimand_id": "eff_est", "is_heldout": False,
             "observed_point": 0.10, "observed_ci_low": 0.05, "observed_ci_high": 0.15,
             "source_ref": "10.1234/pub", "unit": "ratio", "period_start": 5, "period_end": 6, "affected_claims": ["c_main"]},
            {"trial_id": "tr_sealed", "estimand_id": "eff_est", "is_heldout": True,
             "unit": "ratio", "period_start": 5, "period_end": 6, "affected_claims": ["c_main"]},
        ],
    }
    manifest = ManifestV2.from_dict(base_manifest)
    with pytest.raises(SchemaError, match="unknown estimand_id"):
        ManifestV2.from_dict({**base_manifest, "trials": [
            {"trial_id": "t_bad", "estimand_id": "nope", "is_heldout": True},
        ]})
    with pytest.raises(SchemaError, match="duplicate identifier"):
        ManifestV2.from_dict({**base_manifest, "trials": [
            {"trial_id": "t_dup", "estimand_id": "eff_est", "is_heldout": True},
            {"trial_id": "t_dup", "estimand_id": "eff_est", "is_heldout": True},
        ]})

    # 2. Pre-freeze Stage-2a preview seals heldout trial without vault access & cleanroom blocks heldout_trial_csv
    app_dir, vault_dir = _make_m3b_app(tmp_path, name="m3b_s2a", with_vault_trial=True)
    man_p = app_dir / "output" / "manifest.yaml"
    man_p.write_text(_yaml.safe_dump(base_manifest, sort_keys=False), encoding="utf-8")
    t_csv = resolve_heldout_trial_csv(vault_dir)
    assert t_csv is not None and t_csv.name == "heldout_trial.csv"

    forb_roots, roll_forb = build_stage2a_forbidden_roots((), (), vault_dir=vault_dir, heldout_trial_csv=t_csv)
    obs_tr = pd.read_csv(app_dir / "data_collected" / "observations.csv", dtype={"stratum": str})
    s2a_rcpt = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(origin=4, horizon=2, obs_train_df=obs_tr, baseline_scenario="baseline",
                          active_scenario="arm_a", preview_horizon=2,
                          forbidden_roots=forb_roots, rolling_forbidden_roots=roll_forb),
    )
    tc_s2a = s2a_rcpt.probe_summary["stage2a_cea_preview"]["trial_confrontation"]
    by_tid_s2a = {r["trial_id"]: r for r in tc_s2a["trials"]}
    assert by_tid_s2a["tr_sealed"]["status"] == "sealed_unopened"
    assert by_tid_s2a["tr_sealed"]["reason"] == "sealed_unopened"
    assert by_tid_s2a["tr_pub"]["status"] == "consistent"

    (app_dir / "model" / "interface_leak.py").write_text(
        (app_dir / "model" / "interface.py").read_text(encoding="utf-8"), encoding="utf-8",
    )
    (app_dir / "model" / "interface.py").write_text(
        f"def forecast_batch(draws_df, host_data, **kw):\n    return open({str(t_csv)!r}).read()\n",
        encoding="utf-8",
    )
    forb_t, _ = build_stage2a_forbidden_roots((), (), heldout_trial_csv=t_csv)
    proxy = CleanroomForecastProxy(app_dir, forbidden_roots=forb_t)
    with pytest.raises(CleanroomPermissionError):
        proxy.forecast_batch(pd.DataFrame({"hypothesis_id": ["h1"], "beta": [1.0]}), HostData(obs_tr),
                             origin=4, horizon=2, scenarios=("baseline", "arm_a"), seeds=(0,))
    (app_dir / "model" / "interface.py").write_text(
        (app_dir / "model" / "interface_leak.py").read_text(encoding="utf-8"), encoding="utf-8",
    )
    (app_dir / "model" / "interface_leak.py").unlink()

    # 3. Vault multi-row endpoint CSV schema + canonical schema + joint vault_data_digest tamper checks
    rows_canon = load_heldout_trial_rows(t_csv)
    assert len(rows_canon) == 1 and rows_canon[0]["trial_id"] == "tr_sealed" and rows_canon[0]["observed_point"] == 0.30
    multi_csv = tmp_path / "vault_multi_trial.csv"
    multi_csv.write_text(
        "year,trial_id,n_clusters,n_enrolled,endpoint,estimate,ci_low,ci_high,p_value,source_label\n"
        "2026,tr_multi,12,2400,ep_other,0.50,0.40,0.60,0.01,RefMulti\n"
        "2026,tr_multi,12,2400,ep_eff,0.30,0.20,0.40,0.002,RefMulti\n",
        encoding="utf-8",
    )
    rows_multi = load_heldout_trial_rows(multi_csv)
    assert len(rows_multi) == 2 and {r["endpoint"] for r in rows_multi} == {"ep_other", "ep_eff"}
    assert rows_multi[1]["n_clusters"] == 12 and rows_multi[1]["n_enrolled"] == 2400

    spec_a = TrialSpec(trial_id="tr_sealed", estimand_id="eff_est", is_heldout=True, affected_claims=("c_main",))
    spec_b = TrialSpec(trial_id="tr_sealed", estimand_id="eff_est", is_heldout=True, unit="ratio", affected_claims=("c_main",))
    dig_plain = vault_data_digest(vault_dir)
    dig_0 = vault_data_digest(vault_dir, heldout_trial_csv=t_csv, trial_specs=(spec_a,))
    assert dig_0 != dig_plain
    fp_a = compute_eval_fingerprint(
        build_holdout_cfg_spec_map(HoldoutEvalConfig(origin=4, horizon=2, trial_specs=(spec_a,)), {}, hash_fn=hash_bytes),
        dig_0,
    )
    fp_b = compute_eval_fingerprint(
        build_holdout_cfg_spec_map(HoldoutEvalConfig(origin=4, horizon=2, trial_specs=(spec_b,)), {}, hash_fn=hash_bytes),
        dig_0,
    )
    assert fp_a != fp_b
    t_csv.write_text(t_csv.read_text(encoding="utf-8").replace("0.30", "0.31"), encoding="utf-8")
    assert dig_0 != vault_data_digest(vault_dir, heldout_trial_csv=t_csv, trial_specs=(spec_a,))

    # 4. Confrontation logic: host trial_specs precedence, endpoint matching, incomparable, contradicted, sign_inverted
    scen_df = pd.DataFrame([
        {"draw_id": i, "hypothesis_id": "h1", "scenario": sc, "period": p, "stratum": "all",
         "cases": (100.0 if sc == "baseline" else (112.0 + 1.5 * i)), "cost": 10.0}
        for i in range(4) for sc in ("baseline", "arm_a") for p in (5, 6)
    ])
    host_override = TrialSpec(
        trial_id="tr_multi", estimand_id="eff_est", is_heldout=True,
        endpoint="ep_eff", unit="ratio", period_start=5, period_end=6, affected_claims=("c_main",),
    )
    bad_unit = TrialSpec(trial_id="tr_unit", estimand_id="eff_est", is_heldout=False,
                         observed_point=0.1, observed_ci_low=0.05, observed_ci_high=0.15, source_ref="10.1/u", unit="count")
    bad_strat = TrialSpec(trial_id="tr_strat", estimand_id="eff_est_s", is_heldout=False,
                          observed_point=0.1, observed_ci_low=0.05, observed_ci_high=0.15, source_ref="10.1/s", stratum="stratum_b")
    man_with_s = ManifestV2.from_dict({
        **base_manifest,
        "estimands": [
            *base_manifest["estimands"],
            {"estimand_id": "eff_est_s", "target_id": "cases", "scenario": "arm_a", "comparator": "baseline",
             "reducer": "mean", "contrast": "relative_reduction", "unit": "ratio",
             "stratum": "stratum_a", "period_start": 5, "period_end": 6},
        ],
    })
    bad_win = TrialSpec(trial_id="tr_win", estimand_id="eff_est", is_heldout=False,
                        observed_point=0.1, observed_ci_low=0.05, observed_ci_high=0.15,
                        source_ref="10.1/w", period_start=5, period_end=8)
    redef_host = TrialSpec(
        trial_id="tr_pub", estimand_id="eff_est", is_heldout=False,
        observed_point=0.20, observed_ci_low=0.10, observed_ci_high=0.30, source_ref="10.1234/host_override",
        unit="ratio", period_start=5, period_end=6, affected_claims=("c_main",),
    )
    tc_ho, tc_viols = evaluate_trial_confrontation(
        scen_df, man_with_s, baseline_scenario="baseline",
        trial_specs=(redef_host, host_override, bad_unit, bad_strat, bad_win),
        trial_rows=[*rows_canon, *rows_multi], is_holdout=True,
    )
    codes = {v.code for v in tc_viols}
    assert FailureCode.SCHEMA_VALIDATION_ERROR in codes
    assert FailureCode.OOS_ROLLING_FIT_RESTRICT in codes
    by_tid = {r["trial_id"]: r for r in tc_ho["trials"]}
    assert by_tid["tr_pub"]["observed_point"] == 0.20
    assert by_tid["tr_unit"]["status"] == "incomparable" and "unit_mismatch" in by_tid["tr_unit"]["reason"]
    assert by_tid["tr_strat"]["status"] == "incomparable" and "stratum_mismatch" in by_tid["tr_strat"]["reason"]
    assert by_tid["tr_win"]["status"] == "incomparable" and by_tid["tr_win"]["reason"] == "truncated_period_window"
    assert by_tid["tr_multi"]["status"] == "contradicted"
    assert by_tid["tr_multi"]["sign_inverted"] is True
    assert by_tid["tr_multi"]["endpoint"] == "ep_eff"
    assert by_tid["tr_multi"]["n_clusters"] == 12
    assert 0.0 <= by_tid["tr_multi"]["post_hoc_achievability"] <= 1.0
    assert tc_ho["sign_inverted_any"] is True
    assert "c_main" in tc_ho["sign_inverted_claims"]

    # Non-sign-inverted contradiction restricts without blocking Stage-2a unlock
    con_only = evaluate_trial_confrontation(
        scen_df, ManifestV2.from_dict({**base_manifest, "trials": []}), baseline_scenario="baseline",
        trial_specs=(TrialSpec(
            trial_id="tr_con", estimand_id="eff_est", is_heldout=False,
            observed_point=-0.80, observed_ci_low=-0.90, observed_ci_high=-0.70,
            source_ref="10.1/con", unit="ratio", period_start=5, period_end=6, affected_claims=("c_main",),
        ),),
        is_holdout=True,
    )
    assert con_only[0]["trials"][0]["status"] == "contradicted" and con_only[0]["trials"][0]["sign_inverted"] is False
    inv_ok = {c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS}
    dec_res = decide(
        PolicyThresholds(),
        ExperimentEvidence(claim_ids=("c_main",), policy_claim_ids=("c_main",),
                           current_artifact_digest="d1", has_cross_family_review=True,
                           required_invariants=(), invariant_states=inv_ok),
        con_only[1],
    )
    assert dec_res.stage2a_unlock_allowed is True and dec_res.verdict == StudyVerdict.SCOPED

    # Sign inversion -> ClaimTier.WITHHELD cap -> StudyVerdict.WITHHELD
    caps, _ = derive_cea_caps(
        SimpleNamespace(claim_ids=("c_main",), policy_claim_ids=("c_main",), claim_tier_caps={}),
        {"trial_confrontation": tc_ho},
    )
    assert caps == {"c_main": ClaimTier.WITHHELD}
    dec_wh = decide(
        PolicyThresholds(),
        ExperimentEvidence(
            claim_ids=("c_main",), policy_claim_ids=("c_main",),
            current_artifact_digest="d1", has_cross_family_review=True,
            required_invariants=(), invariant_states=inv_ok, claim_tier_caps=caps,
        ),
        [v for v in tc_viols if v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT],
    )
    assert dec_wh.verdict == StudyVerdict.WITHHELD
    assert dec_wh.claim_tiers["c_main"] == ClaimTier.WITHHELD

    # 5. DMB export + Option A WITHHELD redaction + standalone no-v3 reproduce.py parity
    for mode_wh in (False, True):
        exp_app, _ = _make_m3b_app(tmp_path, name=f"m3b_exp_{mode_wh}", with_vault_trial=False)
        (exp_app / "output" / "manifest.yaml").write_text(_yaml.safe_dump(base_manifest, sort_keys=False), encoding="utf-8")
        sc_rows = [
            {"scenario": sc, "target": tgt, "period": p, "stratum": "all",
             "point": 100.0 if tgt == "cases" else 10.0, "ci_low": 90.0 if tgt == "cases" else 9.0,
             "ci_high": 110.0 if tgt == "cases" else 11.0, "units_or_kind": "count" if tgt == "cases" else "usd"}
            for sc in ("baseline", "arm_a") for tgt in ("cases", "cost") for p in (5, 6)
        ]
        pd.DataFrame(sc_rows).to_csv(exp_app / "output" / "scenarios.csv", index=False)
        tc_proj = {
            "n_trials": 1, "n_consistent": 0 if mode_wh else 1, "n_contradicted": 1 if mode_wh else 0,
            "n_incomparable": 0, "sign_inverted_any": mode_wh,
            "sign_inverted_claims": ["c_main"] if mode_wh else [],
            "trials": [{
                "trial_id": "tr_multi", "estimand_id": "eff_est", "is_heldout": True,
                "status": "contradicted" if mode_wh else "consistent",
                "reason": None if not mode_wh else "sign_inverted",
                "source_ref": "10.1234/multi",
                "observed_point": 0.30, "observed_ci_low": 0.20, "observed_ci_high": 0.40,
                "modeled_point": -0.15 if mode_wh else 0.28,
                "modeled_ci_low": -0.25 if mode_wh else 0.20,
                "modeled_ci_high": -0.05 if mode_wh else 0.36,
                "ci_overlap": not mode_wh, "standardized_gap": 4.2 if mode_wh else 0.2,
                "post_hoc_achievability": 0.0 if mode_wh else 0.85,
                "sign_inverted": mode_wh, "affected_claims": ["c_main"],
            }],
        }
        cea_sum = {
            "available": True, "baseline_scenario": "baseline", "discount_rate": 0.03,
            "cost_target": "cost", "health_target": "cases", "health_direction": "lower_is_better",
            "frontier": [{"strategy": "arm_a", "icer": 100.0, "inc_cost": 15.0, "inc_effect": 0.15}],
            "frontier_strategies": ["arm_a"], "estimands": [], "trial_confrontation": tc_proj,
        }
        from v3.host_cleanroom import compute_bundle_digest
        dig = compute_bundle_digest(exp_app)
        st_dir = tmp_path / f"st_{mode_wh}"
        st_dir.mkdir(parents=True)
        (st_dir / "holdout_ledger.json").write_text(
            json.dumps({"schema_version": 2, "status": "committed", "holdout_looks": 1, "breach": False}), encoding="utf-8",
        )
        (st_dir / "review_ledger.json").write_text(json.dumps({"findings": [], "closures": []}), encoding="utf-8")
        verdict_s = "WITHHELD" if mode_wh else "CERTIFIED"
        h_dec = {
            "verdict": verdict_s, "committed_digest": dig,
            "claim_tiers": {"c_main": "WITHHELD" if mode_wh else "CERTIFIED"},
            "blocking_violations": [],
            "restricting_violations": [{"code": "OOS_ROLLING_FIT_RESTRICT", "subject": "trial:tr_multi",
                                        "detail": "contradicted"}] if mode_wh else [],
            "open_pivotal_findings": [],
        }
        (exp_app / "output" / "host_decision.json").write_text(json.dumps(h_dec), encoding="utf-8")
        (exp_app / "output" / "host_holdout_receipt.json").write_text(
            json.dumps({"committed_digest": dig, "cea_summary": cea_sum, "holdout_wape": 0.05, "holdout_looks": 1}),
            encoding="utf-8",
        )
        (exp_app / "output" / "host_numbers.json").write_text(
            json.dumps({"R:decision:verdict": verdict_s, "R:meta:committed_digest": dig}), encoding="utf-8",
        )
        export_v5_to_dmb(
            exp_app, st_dir,
            workflow_receipt={"final_state": "PUBLISHED", "is_deep": True, "decision": h_dec},
            spec_config={"origin": 2, "horizon": 2, "holdout_origin": 4, "holdout_horizon": 2,
                         "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
                         "discount_rate": 0.03, "periods_per_year": 1.0, "max_eval_draws": 2, "max_ppc_draws": 2},
        )
        ans = json.loads((exp_app / "output" / "answer.json").read_text(encoding="utf-8"))
        sens = json.loads((exp_app / "output" / "sensitivity.json").read_text(encoding="utf-8"))
        rep = (exp_app / "output" / "report.md").read_text(encoding="utf-8")
        tr_row = ans["trial_confrontation"]["trials"][0]
        if mode_wh:
            for k in ("modeled_point", "modeled_ci_low", "modeled_ci_high", "standardized_gap", "post_hoc_achievability"):
                assert k not in tr_row
        else:
            assert tr_row["modeled_point"] == 0.28 and tr_row["standardized_gap"] == 0.2
        tc_sens = next(a for a in sens["analyses"] if a["name"] == "external_trial_confrontation")
        if mode_wh:
            assert "modeled_point" not in tc_sens["trials"][0] and "standardized_gap" not in tc_sens["trials"][0]
        else:
            assert tc_sens["trials"][0]["modeled_point"] == 0.28
        assert "## External Trial Confrontation" in rep
        if mode_wh:
            assert "| WITHHELD | WITHHELD | WITHHELD |" in rep
            assert any("trial:tr_multi contradicted" in x for x in ans["decisions"]["conditions_that_flip_decision"])
        out_v3 = tmp_path / f"v3_repro_{mode_wh}"
        saved_sp = list(sys.path)
        try:
            ans_v3 = run_dmb_repro_offline(exp_app, out_v3, exp_app / "data_collected")
        finally:
            sys.path[:] = saved_sp
            for mk in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
                del sys.modules[mk]
        ans_sa = _run_standalone_repro_no_v3(exp_app / "model" / "reproduce.py", tmp_path / f"sa_repro_{mode_wh}",
                                             exp_app / "data_collected")
        assert ans_sa["trial_confrontation"] == ans_v3["trial_confrontation"]
        assert ans_sa["decisions"] == ans_v3["decisions"]


def test_m3b_fixed_assumptions_batched_sweep_and_downgrade(tmp_path: Path):
    import yaml as _yaml
    from v3.decide import (
        CheckState, ClaimTier, DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence,
        PolicyThresholds, StudyVerdict, decide,
    )
    from v3.host_cleanroom import audit_all_posteriors, load_ensemble_draws
    from v3.host_confront import derive_cea_caps, sweep_fixed_assumptions
    from v3.host_runner import HostData
    from v3.lib.dmb_format import run_dmb_repro_offline
    from v3.schema import ManifestV2, ParameterSpec, SchemaError
    from v3.v5_dmb_export import export_v5_to_dmb

    # 1. ParameterRole="fixed_assumption" schema rules
    with pytest.raises(SchemaError, match="fixed_assumption requires finite"):
        ParameterSpec(name="fa", role="fixed_assumption", lower=0.1, upper=0.9, value=None, evidence_ref="assumption")
    with pytest.raises(SchemaError, match="fixed_assumption requires finite"):
        ParameterSpec(name="fa", role="fixed_assumption", lower=0.1, upper=0.9, value=1.2, evidence_ref="assumption")
    with pytest.raises(SchemaError, match="fixed_assumption requires finite"):
        ParameterSpec(name="fa", role="fixed_assumption", lower=0.1, upper=0.9, value=0.5, evidence_ref=None)
    p_ok = ParameterSpec(name="alpha_fixed", role="fixed_assumption", lower=0.1, upper=0.9, value=0.5, evidence_ref="assumption")
    assert p_ok.role == "fixed_assumption"

    # 2. _extract_hyp_draws injection outside R-hat/ESS audit + NaN for non-matching hypothesis_ids + conflict fail-closed
    app_dir, _ = _make_m3b_app(tmp_path, name="m3b_fa")
    rng = np.random.default_rng(11)
    np.savez(
        app_dir / "model" / "post_h2.npz",
        beta=rng.normal(1.1, 0.02, size=(4, 150)),
        draw=np.arange(150),
        **{"sample_stats/diverging": np.zeros((4, 150), dtype=int)},
    )
    man_fa_dict = {
        "schema_version": 2,
        "engine": {"kind": "stochastic_compartmental", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum"},
            {"target_id": "cost", "kind": "cost_flow", "unit": "usd", "aggregation": "sum",
             "perspective": "health_system", "cost_basis": "net_undiscounted"},
        ],
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
            {"name": "alpha_fixed", "role": "fixed_assumption", "lower": 0.1, "upper": 0.9, "value": 0.5,
             "evidence_ref": "assumption"},
            {"name": "scoped_fixed", "role": "fixed_assumption", "lower": 0.0, "upper": 1.0, "value": 0.2,
             "hypothesis_ids": ["h1"], "evidence_ref": "10.1234/scoped.2026"},
        ],
        "estimands": [
            {"estimand_id": "eff_est", "target_id": "cases", "scenario": "arm_a", "comparator": "baseline",
             "reducer": "mean", "contrast": "relative_reduction", "unit": "ratio", "period_start": 5, "period_end": 6},
        ],
        "active_hypotheses": [
            {"id": "h1", "weight": 0.5, "posterior_path": "model/post_h1.npz"},
            {"id": "h2", "weight": 0.5, "posterior_path": "model/post_h2.npz"},
        ],
        "rejected_hypotheses": [],
        "invariants": ["CONSERVATION_VIOLATION"],
    }
    man_fa = ManifestV2.from_dict(man_fa_dict)
    post_v, post_sum = audit_all_posteriors(app_dir, man_fa, PolicyThresholds(), True)
    assert post_v == [] and post_sum["all_passed"] is True
    ens = load_ensemble_draws(app_dir, man_fa, 6)
    assert np.allclose(ens["alpha_fixed"].to_numpy(), 0.5)
    assert np.allclose(ens.loc[ens["hypothesis_id"] == "h1", "scoped_fixed"].to_numpy(), 0.2)
    assert ens.loc[ens["hypothesis_id"] == "h2", "scoped_fixed"].isna().all()

    np.savez(
        app_dir / "model" / "post_h1_bad.npz",
        beta=rng.normal(1.0, 0.02, size=(2, 8)),
        alpha_fixed=np.full((2, 8), 0.77),
        log_likelihood=np.zeros((2, 8)),
        divergences=np.zeros((2, 8), dtype=int),
    )
    man_bad = ManifestV2.from_dict({
        **man_fa_dict,
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1_bad.npz"}],
        "parameters": man_fa_dict["parameters"][:2],
    })
    with pytest.raises(SchemaError, match="conflicts with fixed_assumption value"):
        load_ensemble_draws(app_dir, man_bad, 4)

    # 3. sweep_fixed_assumptions executes ONE batched paired (lo, hi) call capped <= 8 (truncated_at_8=True for 10)
    params_10 = [
        {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
        *[
            {"name": f"fa_{i:02d}", "role": "fixed_assumption", "lower": -1.0, "upper": 1.0, "value": 0.2,
             "evidence_ref": "assumption" if i == 1 else "10.1234/ref"}
            for i in range(1, 11)
        ],
    ]
    man_10 = ManifestV2.from_dict({
        **man_fa_dict,
        "parameters": params_10,
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
    })
    draws_10 = load_ensemble_draws(app_dir, man_10, 4)
    seen_calls = []

    class _FakeBatchProxy:
        def forecast_batch(self, draws_df, sliced, *, origin, horizon, scenarios, seeds=(0,), overrides=None):
            seen_calls.append(len(draws_df))
            rows = []
            for idx in range(len(draws_df)):
                r = draws_df.iloc[idx]
                fa01 = float(r["fa_01"])
                for sc in scenarios:
                    for p in range(int(origin) + 1, int(origin) + int(horizon) + 1):
                        if sc == "baseline":
                            cases, cost = 100.0, 50.0
                        else:
                            cases = 100.0 - 20.0 * fa01
                            cost = 80.0 if fa01 >= 0.0 else 30.0
                        rows.append({
                            "draw_id": int(r.get("draw_id", idx)), "hypothesis_id": str(r.get("hypothesis_id", "h1")),
                            "scenario": sc, "period": p, "stratum": "all", "cases": cases, "cost": cost,
                        })
            return pd.DataFrame(rows)

    fa_sweep = sweep_fixed_assumptions(
        _FakeBatchProxy(), man_10, draws_10, HostData(pd.DataFrame({"period": [1, 2]})),
        origin=4, horizon=2, baseline_scenario="baseline", discount_rate=0.03,
        periods_per_year=1.0, scenarios=("baseline", "arm_a"),
    )
    assert len(seen_calls) == 1
    assert seen_calls[0] == (1 + 2 * 8) * len(draws_10)
    assert fa_sweep["n_assumptions"] == 10 and fa_sweep["swept"] == 8 and fa_sweep["truncated_at_8"] is True
    assert len(fa_sweep["assumptions"]) == 10
    assert sum(1 for a in fa_sweep["assumptions"] if a.get("swept")) == 8
    assert [a["reason"] for a in fa_sweep["assumptions"][8:]] == ["truncated_at_8", "truncated_at_8"]
    by_name = {a["name"]: a for a in fa_sweep["assumptions"]}
    assert by_name["fa_01"]["grounded"] is False and by_name["fa_01"]["contrast_sign_flipped"] is True
    assert by_name["fa_02"]["grounded"] is True

    # 4. Grounded vs Ungrounded downgrade & Option A export
    cfg_stub = SimpleNamespace(claim_ids=("c_main",), policy_claim_ids=("c_main",), claim_tier_caps={})
    _, u_expl = derive_cea_caps(cfg_stub, {"fixed_assumption_sensitivity": {"assumptions": [
        {"name": "fa_u", "grounded": False, "frontier_flipped": True, "contrast_sign_flipped": False},
    ]}})
    assert u_expl == {"c_main": ClaimTier.EXPLORATORY}
    inv_ok = {c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS}
    d_expl = decide(PolicyThresholds(), ExperimentEvidence(
        claim_ids=("c_main",), policy_claim_ids=("c_main",),
        current_artifact_digest="d1", has_cross_family_review=True,
        required_invariants=(), invariant_states=inv_ok, ungrounded_assumption_caps=u_expl,
    ), ())
    assert d_expl.verdict == StudyVerdict.SCOPED and d_expl.claim_tiers["c_main"] == ClaimTier.EXPLORATORY

    _, u_grd = derive_cea_caps(cfg_stub, {"fixed_assumption_sensitivity": {"assumptions": [
        {"name": "fa_g", "grounded": True, "frontier_flipped": True, "contrast_sign_flipped": True},
    ]}})
    assert u_grd == {}
    d_grd = decide(PolicyThresholds(), ExperimentEvidence(
        claim_ids=("c_main",), policy_claim_ids=("c_main",),
        current_artifact_digest="d1", has_cross_family_review=True,
        required_invariants=(), invariant_states=inv_ok, ungrounded_assumption_caps=u_grd,
    ), ())
    assert d_grd.verdict == StudyVerdict.CERTIFIED and d_grd.claim_tiers["c_main"] == ClaimTier.CERTIFIED

    _, u_wh = derive_cea_caps(cfg_stub, {"fixed_assumption_sensitivity": fa_sweep})
    assert u_wh == {"c_main": ClaimTier.WITHHELD}
    d_wh = decide(PolicyThresholds(), ExperimentEvidence(
        claim_ids=("c_main",), policy_claim_ids=("c_main",),
        current_artifact_digest="d1", has_cross_family_review=True,
        required_invariants=(), invariant_states=inv_ok, ungrounded_assumption_caps=u_wh,
    ), ())
    assert d_wh.verdict == StudyVerdict.WITHHELD and d_wh.claim_tiers["c_main"] == ClaimTier.WITHHELD

    # Export ungrounded WITHHELD run to DMB & verify sensitivity.json, decisions, report.md, Option A, and repro parity
    (app_dir / "output" / "manifest.yaml").write_text(_yaml.safe_dump({
        **man_fa_dict,
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
        "parameters": man_fa_dict["parameters"][:2],
    }, sort_keys=False), encoding="utf-8")
    pd.DataFrame([
        {"scenario": sc, "target": tgt, "period": p, "stratum": "all",
         "point": 100.0 if tgt == "cases" else 10.0, "ci_low": 90.0 if tgt == "cases" else 9.0,
         "ci_high": 110.0 if tgt == "cases" else 11.0, "units_or_kind": "count" if tgt == "cases" else "usd"}
        for sc in ("baseline", "arm_a") for tgt in ("cases", "cost") for p in (5, 6)
    ]).to_csv(app_dir / "output" / "scenarios.csv", index=False)
    from v3.host_cleanroom import compute_bundle_digest
    dig = compute_bundle_digest(app_dir)
    st_dir = tmp_path / "st_fa"
    st_dir.mkdir(parents=True)
    (st_dir / "holdout_ledger.json").write_text(
        json.dumps({"schema_version": 2, "status": "committed", "holdout_looks": 1, "breach": False}), encoding="utf-8",
    )
    (st_dir / "review_ledger.json").write_text(json.dumps({"findings": [], "closures": []}), encoding="utf-8")
    h_dec = {"verdict": "WITHHELD", "committed_digest": dig, "claim_tiers": {"c_main": "WITHHELD"},
             "blocking_violations": [], "restricting_violations": [], "open_pivotal_findings": []}
    cea_fa = {
        "available": True, "baseline_scenario": "baseline", "discount_rate": 0.03,
        "cost_target": "cost", "health_target": "cases", "health_direction": "lower_is_better",
        "frontier": [{"strategy": "arm_a", "icer": 100.0, "inc_cost": 15.0, "inc_effect": 0.15}],
        "frontier_strategies": ["arm_a"], "estimands": [],
        "fixed_assumption_sensitivity": {
            "n_assumptions": 1, "swept": True, "truncated_at_8": False,
            "assumptions": [{
                "name": "alpha_fixed", "value": 0.5, "lower": 0.1, "upper": 0.9, "evidence_ref": "assumption",
                "grounded": False, "frontier_flipped": True, "contrast_sign_flipped": True,
                "nominal_frontier": ["arm_a"], "low_frontier": ["baseline"], "high_frontier": ["arm_a"],
            }],
        },
    }
    (exp_hdec := app_dir / "output" / "host_decision.json").write_text(json.dumps(h_dec), encoding="utf-8")
    assert exp_hdec.is_file()
    (app_dir / "output" / "host_holdout_receipt.json").write_text(
        json.dumps({"committed_digest": dig, "cea_summary": cea_fa, "holdout_wape": 0.05, "holdout_looks": 1}),
        encoding="utf-8",
    )
    (app_dir / "output" / "host_numbers.json").write_text(
        json.dumps({"R:decision:verdict": "WITHHELD", "R:meta:committed_digest": dig}), encoding="utf-8",
    )
    export_v5_to_dmb(
        app_dir, st_dir,
        workflow_receipt={"final_state": "PUBLISHED", "is_deep": True, "decision": h_dec},
        spec_config={"origin": 2, "horizon": 2, "holdout_origin": 4, "holdout_horizon": 2,
                     "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
                     "discount_rate": 0.03, "periods_per_year": 1.0, "max_eval_draws": 2, "max_ppc_draws": 2},
    )
    ans = json.loads((app_dir / "output" / "answer.json").read_text(encoding="utf-8"))
    sens = json.loads((app_dir / "output" / "sensitivity.json").read_text(encoding="utf-8"))
    rep = (app_dir / "output" / "report.md").read_text(encoding="utf-8")
    an_names = {a["name"] for a in sens["analyses"]}
    assert "fixed_assumption_boundary_sweep" in an_names
    assert "scenario_probabilistic_uncertainty" not in an_names and "cea_efficiency_frontier" not in an_names
    fa_entry = next(a for a in sens["analyses"] if a["name"] == "fixed_assumption_boundary_sweep")
    assert "nominal_frontier" not in fa_entry["assumptions"][0]
    assert any("fixed_assumption:alpha_fixed (ungrounded): frontier_flipped, contrast_sign_flipped" in s
               for s in ans["decisions"]["conditions_that_flip_decision"])
    assert "## Fixed-Assumption Sensitivity" in rep and "`alpha_fixed`" in rep
    saved_sp = list(sys.path)
    try:
        ans_v3 = run_dmb_repro_offline(app_dir, tmp_path / "fa_v3", app_dir / "data_collected")
    finally:
        sys.path[:] = saved_sp
        for mk in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
            del sys.modules[mk]
    ans_sa = _run_standalone_repro_no_v3(app_dir / "model" / "reproduce.py", tmp_path / "fa_sa", app_dir / "data_collected")
    assert ans_sa["decisions"] == ans_v3["decisions"]

    # 5. Template prompt size <= 5,000 B & key anchors preserved
    tpl_bytes = Path("v3/prompts/v5_templates.py").read_bytes()
    assert len(tpl_bytes) <= 5000
    tpl_txt = tpl_bytes.decode("utf-8")
    for anchor in ("TrialSpec", "fixed_assumption", "evidence_ref", "{{R:"):
        assert anchor in tpl_txt


def test_m3b_challenger_holdout_e2e_and_boundary_probes(tmp_path: Path) -> None:
    """E2E Stage-2a->holdout->replay->tamper seam plus #608/#607 boundary probes."""
    from v3.host_cleanroom import _extract_hyp_draws, compute_bundle_digest, load_ensemble_draws
    from v3.host_confront import derive_cea_caps, evaluate_trial_confrontation, run_holdout_m3b, sweep_fixed_assumptions
    from v3.host_data import HostData
    from v3.host_ledger import load_heldout_trial_rows, load_ledger_strict, resolve_heldout_trial_csv
    from v3.host_runner import evaluate_sealed_holdout_and_scenarios
    from v3.lib.v5_audit_helpers import build_stage2a_forbidden_roots
    from v3.schema import SchemaError, TrialSpec

    # 1. Real cleanroom Stage-2a -> single-look holdout -> cached replay -> tamper breach
    app_dir = tmp_path / "e2e_m3b"
    vault_dir = tmp_path / "e2e_vault"
    vault_dir.mkdir(parents=True)
    obs_tr, obs_ro, obs_ho = _build_valid_bundle(app_dir, use_netcdf=False)
    obs_ho.to_csv(vault_dir / "holdout.csv", index=False)
    t_csv = vault_dir / "heldout_trial.csv"
    t_csv.write_text(
        "trial_id,estimand_id,observed_point,observed_ci_low,observed_ci_high,source_ref,unit,period_start,period_end\n"
        "tr_sealed,eff_est,0.22,0.10,0.35,10.1234/trial.sealed,ratio,5,7\n",
        encoding="utf-8",
    )
    man = yaml.safe_load((app_dir / "output" / "manifest.yaml").read_text(encoding="utf-8"))
    man["parameters"].append({
        "name": "alpha_fixed", "role": "fixed_assumption", "lower": -0.5, "upper": 1.0,
        "value": 0.45, "unit": "ratio", "evidence_ref": "10.1234/ref.2026",
    })
    man["estimands"] = [{
        "estimand_id": "eff_est", "target_id": "deaths", "scenario": "arm_a", "comparator": "baseline",
        "reducer": "sum", "contrast": "relative_reduction", "unit": "ratio", "period_start": 5, "period_end": 7,
    }]
    man["trials"] = [{
        "trial_id": "tr_sealed", "estimand_id": "eff_est", "is_heldout": True,
        "unit": "ratio", "period_start": 5, "period_end": 7, "affected_claims": ["c_cea"],
    }]
    (app_dir / "output" / "manifest.yaml").write_text(yaml.safe_dump(man, sort_keys=False), encoding="utf-8")
    iface_p = app_dir / "model" / "interface.py"
    iface_p.write_text(
        iface_p.read_text(encoding="utf-8").replace(
            'eff = 0.45 * float(e_scale.get("L1", 1.0))',
            'alpha = float(row.get("alpha_fixed", 0.45))\n            eff = alpha * float(e_scale.get("L1", 1.0))',
        ),
        encoding="utf-8",
    )
    assert resolve_heldout_trial_csv(vault_dir) == t_csv.resolve()
    s2a_forb, roll_forb = build_stage2a_forbidden_roots((), (), vault_dir=vault_dir, heldout_trial_csv=t_csv)
    s2a_rcpt = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, obs_train_df=obs_tr, obs_rolling_df=obs_ro,
            baseline_scenario="baseline", active_scenario="arm_a", is_deep=True,
            probe_levers=(("L1", "unit_cost"),), preview_scenarios=("arm_a",),
            forbidden_roots=s2a_forb, rolling_forbidden_roots=roll_forb,
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60, max_ppc_draws=8,
        ),
    )
    assert s2a_rcpt.decision.stage2a_unlock_allowed is True
    assert s2a_rcpt.probe_summary["stage2a_cea_preview"]["trial_confrontation"]["trials"][0]["status"] == "sealed_unopened"

    digest = compute_bundle_digest(app_dir)
    ledger_p = tmp_path / "holdout_ledger.json"
    tr_spec = TrialSpec(
        trial_id="tr_sealed", estimand_id="eff_est", is_heldout=True,
        unit="ratio", period_start=5, period_end=7, affected_claims=("c_cea",),
    )
    h_forb, _ = build_stage2a_forbidden_roots((), (), vault_dir=vault_dir, heldout_trial_csv=t_csv)
    ho_cfg = HoldoutEvalConfig(
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        is_deep=True, obs_train_df=obs_tr, holdout_csv_path=vault_dir / "holdout.csv",
        heldout_trial_csv=t_csv, trial_specs=(tr_spec,), forbidden_roots=h_forb,
        stage2a_receipt=s2a_rcpt, expected_digest=digest, claim_ids=("c_epi", "c_cea"),
        policy_claim_ids=("c_cea",), has_cross_family_review=True, timeout_s=60, max_eval_draws=8,
    )
    r1 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, ho_cfg)
    assert r1.holdout_looks == 1 and r1.cached_receipt is False
    assert r1.cea_summary["fixed_assumption_sensitivity"]["swept"] == 1
    assert "trial_confrontation" in load_ledger_strict(ledger_p)["facts"][digest]["cea_summary"]

    # Replay with different review_ledger & claim_tier_caps -> cached without reopening holdout
    f_rep = ReviewFinding(
        finding_id="F_R2", reviewer="codex_c", reviewer_family="codex", artifact_digest=digest,
        entity="alpha_fixed", check="chk", impact="pivotal_magnitude", affected_claims=("c_cea",),
        explanation="open blocker", requested_evidence="more data", remediation="model",
    )
    ho_cfg_rep = HoldoutEvalConfig(
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        is_deep=True, obs_train_df=obs_tr, holdout_csv_path=vault_dir / "holdout.csv",
        heldout_trial_csv=t_csv, trial_specs=(tr_spec,), forbidden_roots=h_forb,
        stage2a_receipt=s2a_rcpt, expected_digest=digest, claim_ids=("c_epi", "c_cea"),
        policy_claim_ids=("c_cea",), has_cross_family_review=True,
        review_ledger=ReviewLedger(findings=(f_rep,)), claim_tier_caps={"c_cea": ClaimTier.EXPLORATORY},
        timeout_s=60, max_eval_draws=8,
    )
    r2 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, ho_cfg_rep)
    assert r2.holdout_looks == 1 and r2.cached_receipt is True
    # Sealed trial tr_sealed is empirically contradicted -> caps affected policy claim to WITHHELD!
    assert r2.decision.claim_tiers["c_cea"] == ClaimTier.WITHHELD

    # Tampering heldout_trial.csv on replay triggers HOLDOUT_EXPOSURE_BREACH
    t_csv.write_text(t_csv.read_text(encoding="utf-8").replace("0.22", "0.23"), encoding="utf-8")
    r3 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_p, ho_cfg)
    assert r3.holdout_looks == 2 and r3.decision.verdict == StudyVerdict.INVALID
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in r3.violations)
    assert load_ledger_strict(ledger_p)["breach"] is True

    # 2. #608 boundary probes: zero-width CI, ambiguous rows, malformed/empty/missing CSV
    man_zw = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count"}],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "estimands": [{
            "estimand_id": "eff_est", "target_id": "cases", "scenario": "arm_a", "comparator": "baseline",
            "reducer": "mean", "contrast": "relative_reduction", "unit": "ratio", "period_start": 5, "period_end": 6,
        }],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "p.npz"}],
    })
    scen_zw = pd.DataFrame([
        {"draw_id": i, "scenario": sc, "period": p, "stratum": "all", "cases": (100.0 if sc == "baseline" else 70.0)}
        for i in range(4) for sc in ("baseline", "arm_a") for p in (5, 6)
    ])
    tc_zw, _ = evaluate_trial_confrontation(
        scen_zw, man_zw, baseline_scenario="baseline",
        trial_specs=(
            TrialSpec("tr_eq", "eff_est", 0.30, 0.30, 0.30, "10.1/eq", unit="ratio"),
            TrialSpec("tr_neq", "eff_est", 0.31, 0.31, 0.31, "10.1/neq", unit="ratio"),
        ),
        is_holdout=True,
    )
    by_zw = {r["trial_id"]: r for r in tc_zw["trials"]}
    assert by_zw["tr_eq"]["status"] == "consistent" and by_zw["tr_eq"]["standardized_gap"] == 0.0
    assert by_zw["tr_eq"]["post_hoc_achievability"] == pytest.approx(1.0)
    assert by_zw["tr_neq"]["status"] == "contradicted" and by_zw["tr_neq"]["post_hoc_achievability"] == pytest.approx(0.0)

    ambig_rows = [
        {"trial_id": "tr_m", "estimand_id": "eff_est", "endpoint": "ep1",
         "observed_point": 0.3, "observed_ci_low": 0.2, "observed_ci_high": 0.4, "source_ref": "10.1/1"},
        {"trial_id": "tr_m", "estimand_id": "eff_est", "endpoint": "ep2",
         "observed_point": 0.5, "observed_ci_low": 0.4, "observed_ci_high": 0.6, "source_ref": "10.1/2"},
    ]
    with pytest.raises(SchemaError, match="Ambiguous sealed trial row"):
        evaluate_trial_confrontation(
            scen_zw, man_zw, baseline_scenario="baseline",
            trial_specs=(TrialSpec("tr_m", "eff_est", is_heldout=True),), trial_rows=ambig_rows, is_holdout=True,
        )
    bad_csv = tmp_path / "bad_bounds.csv"
    bad_csv.write_text("trial_id,estimand_id,observed_point,observed_ci_low,observed_ci_high,source_ref\nt1,eff_est,0.1,0.2,0.4,10.1/b\n")
    with pytest.raises(SchemaError, match="invalid or incomplete"):
        load_heldout_trial_rows(bad_csv)
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(SchemaError, match="Empty heldout_trial_csv"):
        load_heldout_trial_rows(empty_csv)
    ctx_miss = SimpleNamespace(
        manifest=ManifestV2.from_dict({**man_zw.to_dict(), "trials": [{"trial_id": "tr_h", "estimand_id": "eff_est", "is_heldout": True}]}),
        cfg=SimpleNamespace(
            baseline_scenario="baseline", scenarios=("baseline", "arm_a"), discount_rate=0.03,
            periods_per_year=1.0, origin=4, horizon=2, heldout_trial_csv=None, trial_specs=(),
        ),
        vault_root=tmp_path,
    )
    _, _, miss_v = run_holdout_m3b(
        ctx_miss, None, scen_zw, pd.DataFrame(), HostData(pd.DataFrame({"period": [1]})),
        (None, None, False),
    )
    assert any(v.code == FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL for v in miss_v)

    # 3. #607 boundary probes: partial hypothesis_ids NaN preservation, >8 sort order, monotonic caps
    rng = np.random.default_rng(19)
    np.savez(
        app_dir / "model" / "post_h2.npz",
        rate=rng.normal(0.15, 0.01, size=(4, 150)), unit_cost=rng.normal(12.0, 0.1, size=(4, 150)),
        draw=np.arange(150), **{"sample_stats/diverging": np.zeros((4, 150), dtype=int)},
    )
    fa_params = [
        {"name": "rate", "role": "calibrated", "lower": 0.01, "upper": 1.0},
        {"name": "unit_cost", "role": "calibrated", "lower": 1.0, "upper": 50.0},
        {"name": "fa_z_scoped", "role": "fixed_assumption", "lower": 0.0, "upper": 1.0, "value": 0.4,
         "hypothesis_ids": ["H1"], "evidence_ref": "assumption"},
        *[
            {"name": f"fa_{c}", "role": "fixed_assumption", "lower": -1.0, "upper": 1.0, "value": 0.2,
             "evidence_ref": "assumption" if c == "a" else "10.1234/ref"}
            for c in ("b", "c", "d", "e", "f", "g", "h", "i", "a")
        ],
    ]
    man_fa = ManifestV2.from_dict({
        **man, "trials": [], "parameters": fa_params,
        "active_hypotheses": [
            {**man["active_hypotheses"][0], "weight": 0.5},
            {"id": "h2", "weight": 0.5, "posterior_path": "model/post_h2.npz"},
        ],
    })
    draws_ens = load_ensemble_draws(app_dir.resolve(), man_fa, 6)
    seen_blocks: list[pd.DataFrame] = []

    class _SweepProxy:
        def forecast_batch(self, d_df, sliced, *, origin, horizon, scenarios, seeds=(0,), overrides=None):
            seen_blocks.append(d_df.copy())
            rows = []
            for idx in range(len(d_df)):
                r = d_df.iloc[idx]
                fa_a = float(r["fa_a"])
                for sc in scenarios:
                    for p in range(int(origin) + 1, int(origin) + int(horizon) + 1):
                        cases = 100.0 if sc == "baseline" else (100.0 - 20.0 * fa_a)
                        rows.append({
                            "draw_id": int(r.get("draw_id", idx)), "hypothesis_id": str(r["hypothesis_id"]),
                            "scenario": sc, "period": p, "stratum": "all", "cases": cases,
                            "deaths": 0.05 * cases, "dalys": 0.6 * cases, "min_state": 10.0,
                            "l1_treated": 10.0, "l1_wasted": 1.0, "l1_billed": 11.0,
                            "l1_gross_cost": 10.0 if sc == "baseline" else (20.0 if fa_a >= 0.0 else 5.0),
                        })
            return pd.DataFrame(rows)

    sw_10 = sweep_fixed_assumptions(
        _SweepProxy(), man_fa, draws_ens, HostData(pd.DataFrame({"period": [1]})),
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
    )
    assert sw_10["truncated_at_8"] is True
    assert [a["name"] for a in sw_10["assumptions"] if a.get("swept")] == ["fa_a", "fa_z_scoped", *(f"fa_{c}" for c in "bcdefg")]
    assert [a["name"] for a in sw_10["assumptions"] if not a.get("swept")] == ["fa_h", "fa_i"]

    man_part = ManifestV2.from_dict({
        **man_fa.to_dict(), "parameters": [p for p in fa_params if p["name"] in ("rate", "unit_cost", "fa_z_scoped", "fa_a")],
    })
    draws_p = load_ensemble_draws(app_dir.resolve(), man_part, 6)
    seen_blocks.clear()
    sweep_fixed_assumptions(
        _SweepProxy(), man_part, draws_p, HostData(pd.DataFrame({"period": [1]})),
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
    )
    blk_all, n_sub = seen_blocks[0], len(draws_p)
    assert np.allclose(blk_all.iloc[:n_sub]["rate"], draws_p["rate"])
    blk_z_lo = blk_all.iloc[3 * n_sub : 4 * n_sub]
    assert blk_z_lo.loc[blk_z_lo["hypothesis_id"] == "h2", "fa_z_scoped"].isna().all()
    assert (blk_z_lo.loc[blk_z_lo["hypothesis_id"] == "H1", "fa_z_scoped"] == 0.0).all()

    caps_m, u_caps_m = derive_cea_caps(
        SimpleNamespace(claim_ids=("c_pol",), policy_claim_ids=("c_pol",), claim_tier_caps={}),
        {
            "trial_confrontation": {"sign_inverted_any": True, "sign_inverted_claims": ["c_pol"]},
            "fixed_assumption_sensitivity": {"assumptions": [
                {"name": "fa", "grounded": False, "frontier_flipped": True, "contrast_sign_flipped": False},
            ]},
        },
    )
    inv_ok = {c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS}
    dec_m = decide(
        PolicyThresholds(),
        ExperimentEvidence(
            claim_ids=("c_pol",), policy_claim_ids=("c_pol",), current_artifact_digest="sha256:d",
            has_cross_family_review=True, required_invariants=(), invariant_states=inv_ok,
            claim_tier_caps=caps_m, ungrounded_assumption_caps=u_caps_m,
        ),
        (), review_ledger=ReviewLedger(findings=(f_rep,)),
    )
    assert dec_m.verdict == StudyVerdict.WITHHELD and dec_m.claim_tiers["c_pol"] == ClaimTier.WITHHELD


def test_m3b_audit_fixes_1_to_12(tmp_path: Path) -> None:
    import yaml as _yaml
    from v3.decide import (
        CheckState, ClaimTier, DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence,
        FailureCode, PolicyThresholds, StudyVerdict, decide,
    )
    from v3.eval_protocol import make_batch_adapter
    from v3.host_cleanroom import _extract_hyp_draws, compute_bundle_digest, load_ensemble_draws
    from v3.host_confront import (
        derive_cea_caps, evaluate_trial_confrontation, run_holdout_m3b,
        run_stage2a_preview_cea, sweep_fixed_assumptions,
    )
    from v3.host_ledger import (
        load_heldout_trial_rows, load_ledger_strict, load_sealed_snapshot_bundle, vault_data_digest,
    )
    from v3.host_runner import (
        HostData, HoldoutEvalConfig, Stage2aEvalConfig, evaluate_sealed_holdout_and_scenarios,
    )
    from v3.schema import ManifestV2, ParameterSpec, SchemaError, TrialSpec
    from v3.v5_cli import _make_sprint_evals
    from v3.v5_dmb_export import export_v5_to_dmb

    # Fix 1 & 2: single-read snapshot bundle symlink refusal, same-buffer hash/parse, manifest-only replay tamper
    v1 = tmp_path / "v_fix1"
    v1.mkdir()
    (v1 / "holdout.csv").write_text("period,stratum,cases\n5,all,100.0\n", encoding="utf-8")
    real_t = tmp_path / "real_trial.csv"
    real_t.write_text(
        "trial_id,estimand_id,observed_point,observed_ci_low,observed_ci_high,source_ref\n"
        "t_s,eff_est,0.2,0.1,0.3,10.1/s\n",
        encoding="utf-8",
    )
    link_t = v1 / "heldout_trial.csv"
    link_t.symlink_to(real_t)
    with pytest.raises(SchemaError, match="Refusing symlink"):
        load_heldout_trial_rows(link_t)
    _, _, (rows_lk, err_lk, pres_lk) = load_sealed_snapshot_bundle(
        v1, heldout_trial_csv=link_t, trial_specs=(TrialSpec("t_s", "eff_est", is_heldout=True),),
    )
    assert rows_lk is None and err_lk is None and pres_lk is False
    link_t.unlink()
    real_t.replace(v1 / "heldout_trial.csv")
    df1, dig1, (rows1, err1, pres1) = load_sealed_snapshot_bundle(
        v1, trial_specs=(TrialSpec("t_s", "eff_est", is_heldout=True),),
    )
    assert df1 is not None and err1 is None and pres1 is True and len(rows1) == 1
    assert dig1 == vault_data_digest(v1, trial_specs=(TrialSpec("t_s", "eff_est", is_heldout=True),))

    # Manifest-only is_heldout=True replay tamper breach when trial CSV appears or changes
    v_only = tmp_path / "v_only"
    v_only.mkdir()
    (v_only / "holdout.csv").write_text("period,stratum,cases\n5,all,100.0\n", encoding="utf-8")
    dig_absent = vault_data_digest(v_only, trial_specs=(TrialSpec("t_s", "eff_est", is_heldout=True),))
    (v_only / "heldout_trial.csv").write_text((v1 / "heldout_trial.csv").read_text(encoding="utf-8"), encoding="utf-8")
    assert dig_absent != vault_data_digest(v_only, trial_specs=(TrialSpec("t_s", "eff_est", is_heldout=True),))

    # Fix 3: relative_reduction scale normalization + dual-empty / incompatible unit -> incomparable
    man_fix = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "cases", "kind": "health_flow", "unit": "count"},
            {"target_id": "bare", "kind": "health_flow"},
        ],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "estimands": [
            {"estimand_id": "rr_ratio", "target_id": "cases", "scenario": "arm_a", "comparator": "baseline",
             "reducer": "mean", "contrast": "relative_reduction", "unit": "proportion", "period_start": 5, "period_end": 6},
            {"estimand_id": "rr_bare", "target_id": "bare", "scenario": "arm_a", "comparator": "baseline",
             "reducer": "mean", "contrast": "relative_reduction", "period_start": 5, "period_end": 6},
        ],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "p.npz"}],
    })
    scen_fix = pd.DataFrame([
        {"draw_id": i, "scenario": sc, "period": p, "stratum": "all",
         "cases": (100.0 if sc == "baseline" else 80.0), "bare": (100.0 if sc == "baseline" else 80.0)}
        for i in range(4) for sc in ("baseline", "arm_a") for p in (5, 6)
    ])
    tc3, _ = evaluate_trial_confrontation(
        scen_fix, man_fix, baseline_scenario="baseline",
        trial_specs=(
            TrialSpec("t_prop", "rr_ratio", 0.20, 0.10, 0.30, "10.1/p", unit="proportion"),
            TrialSpec("t_ambig", "rr_bare", 0.20, 0.10, 0.30, "10.1/a"),
            TrialSpec("t_badu", "rr_ratio", 0.20, 0.10, 0.30, "10.1/u", unit="count"),
        ),
        is_holdout=True,
    )
    by3 = {r["trial_id"]: r for r in tc3["trials"]}
    assert by3["t_prop"]["status"] == "consistent" and by3["t_prop"]["post_hoc_achievability"] == pytest.approx(1.0)
    assert by3["t_ambig"]["status"] == "incomparable" and by3["t_ambig"]["reason"] == "ambiguous_relative_reduction_unit"
    assert by3["t_badu"]["status"] == "incomparable" and "unit_mismatch" in by3["t_badu"]["reason"]

    # Fix 4: pre-origin rows (period <= origin=4) excluded before confrontation
    scen_pre = pd.concat([
        scen_fix,
        pd.DataFrame([
            {"draw_id": i, "scenario": sc, "period": p, "stratum": "all",
             "cases": (100.0 if sc == "baseline" else 9999.0), "bare": 100.0}
            for i in range(4) for sc in ("baseline", "arm_a") for p in (3, 4)
        ]),
    ], ignore_index=True)
    tc4, _ = evaluate_trial_confrontation(
        scen_pre, man_fix, baseline_scenario="baseline",
        trial_specs=(TrialSpec("t_post", "rr_ratio", 0.20, 0.10, 0.30, "10.1/p", unit="proportion"),),
        is_holdout=True, origin=4,
    )
    assert tc4["trials"][0]["status"] == "consistent" and tc4["trials"][0]["modeled_point"] == pytest.approx(0.20)

    # Fix 5: explicit estimand_id vs endpoint agreement & missing required endpoint rejection
    with pytest.raises(SchemaError, match="Missing sealed trial row"):
        evaluate_trial_confrontation(
            scen_fix, man_fix, baseline_scenario="baseline",
            trial_specs=(TrialSpec("t_m", "rr_ratio", is_heldout=True, endpoint="ep_req"),),
            trial_rows=[{
                "trial_id": "t_m", "estimand_id": "other_est", "endpoint": "ep_req",
                "observed_point": 0.2, "observed_ci_low": 0.1, "observed_ci_high": 0.3,
                "source_ref": "10.1/m", "has_explicit_estimand_id": True,
            }],
            is_holdout=True,
        )
    with pytest.raises(SchemaError, match="Missing sealed trial row"):
        evaluate_trial_confrontation(
            scen_fix, man_fix, baseline_scenario="baseline",
            trial_specs=(TrialSpec("t_m2", "rr_ratio", is_heldout=True, endpoint="ep_req"),),
            trial_rows=[{
                "trial_id": "t_m2", "estimand_id": "rr_ratio",
                "observed_point": 0.2, "observed_ci_low": 0.1, "observed_ci_high": 0.3,
                "source_ref": "10.1/m2", "has_explicit_estimand_id": True,
            }],
            is_holdout=True,
        )

    # Fix 6: sign_inverted cap on unknown affected_claims or mixed unscoped + scoped -> all policy claims WITHHELD
    caps_unk, _ = derive_cea_caps(
        SimpleNamespace(claim_ids=("c_a", "c_b"), policy_claim_ids=("c_a", "c_b"), claim_tier_caps={}),
        {"trial_confrontation": {"sign_inverted_any": True, "trials": [
            {"trial_id": "t1", "sign_inverted": True, "affected_claims": ["c_unknown"]},
            {"trial_id": "t2", "sign_inverted": True, "affected_claims": ["c_a"]},
        ]}},
    )
    assert caps_unk == {"c_a": ClaimTier.WITHHELD, "c_b": ClaimTier.WITHHELD}

    # Fix 7: structural scenario error short-circuits confrontation; exception in first look releases ledger unscored
    cea7, _ = run_stage2a_preview_cea(
        pd.DataFrame([{"draw_id": 0, "scenario": "baseline", "period": 5, "cases": float("nan")}]),
        man_fix, SimpleNamespace(baseline_scenario="baseline", discount_rate=0.0, periods_per_year=1.0, origin=4),
        ("baseline", "arm_a"),
    )
    assert cea7["trial_confrontation"].get("skipped") is True
    app_rel, vault_rel = _make_m3b_app(tmp_path, name="rel_unscored", with_vault_trial=False)
    (app_rel / "output" / "manifest.yaml").write_text(_yaml.safe_dump({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum"}],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
        "rejected_hypotheses": [],
    }, sort_keys=False), encoding="utf-8")
    (app_rel / "model" / "interface.py").write_text(
        "def forecast_batch(*a, **kw):\n    raise RuntimeError('boom')\n", encoding="utf-8",
    )
    led_rel = tmp_path / "ledger_rel.json"
    obs_rel = pd.read_csv(app_rel / "data_collected" / "observations.csv", dtype={"stratum": str})
    dig_rel = compute_bundle_digest(app_rel)
    r_rel = evaluate_sealed_holdout_and_scenarios(
        app_rel, vault_rel, led_rel,
        HoldoutEvalConfig(
            origin=4, horizon=2, scenarios=("baseline",), baseline_scenario="baseline",
            obs_train_df=obs_rel, holdout_csv_path=vault_rel / "holdout.csv", expected_digest=dig_rel,
        ),
    )
    assert r_rel.holdout_looks == 0 and load_ledger_strict(led_rel)["status"] == "unopened"

    # Fix 8: out-of-scope fixed_assumption gets NaN in _extract_hyp_draws; conflicting non-NaN raises SchemaError
    app_f8, _ = _make_m3b_app(tmp_path, name="app_f8")
    rng = np.random.default_rng(21)
    np.savez(
        app_f8 / "model" / "post_h2.npz",
        beta=rng.normal(1.0, 0.02, size=(4, 100)),
        fa_h1=np.full((4, 100), 0.33),
        draw=np.arange(100), **{"sample_stats/diverging": np.zeros((4, 100), dtype=int)},
    )
    np.savez(
        app_f8 / "model" / "post_h2_clean.npz",
        beta=rng.normal(1.0, 0.02, size=(4, 100)),
        draw=np.arange(100), **{"sample_stats/diverging": np.zeros((4, 100), dtype=int)},
    )
    man_f8_two = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count"}],
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
            {"name": "fa_h1", "role": "fixed_assumption", "lower": 0.0, "upper": 1.0, "value": 0.5,
             "hypothesis_ids": ["h2"], "evidence_ref": "assumption"},
        ],
        "active_hypotheses": [
            {"id": "h1", "weight": 0.5, "posterior_path": "model/post_h1.npz"},
            {"id": "h2", "weight": 0.5, "posterior_path": "model/post_h2_clean.npz"},
        ],
        "rejected_hypotheses": [],
    })
    d_f8 = _extract_hyp_draws(app_f8, man_f8_two.active_hypotheses[0], man_f8_two, 4)
    assert "fa_h1" in d_f8.columns and d_f8["fa_h1"].isna().all()
    man_f8_conf = ManifestV2.from_dict({
        **man_f8_two.to_dict(),
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
            {"name": "fa_h1", "role": "fixed_assumption", "lower": 0.0, "upper": 1.0, "value": 0.5,
             "hypothesis_ids": ["h1"], "evidence_ref": "assumption"},
        ],
        "active_hypotheses": [
            {"id": "h1", "weight": 0.5, "posterior_path": "model/post_h1.npz"},
            {"id": "h2", "weight": 0.5, "posterior_path": "model/post_h2.npz"},
        ],
    })
    with pytest.raises(SchemaError, match="conflicts with hypothesis_ids"):
        load_ensemble_draws(app_f8, man_f8_conf, 4)

    # Fix 9: empty draws / missing block fail closed -> EXPLORATORY + violation; >8 ungrounded -> EXPLORATORY
    fa_empty = sweep_fixed_assumptions(
        None, man_f8_two, pd.DataFrame(), HostData(pd.DataFrame({"period": [1]})), origin=4, horizon=2,
    )
    assert fa_empty["failed"] is True and fa_empty["reason"] == "empty_draws"
    _, u9_e = derive_cea_caps(
        SimpleNamespace(claim_ids=("c1",), policy_claim_ids=("c1",), claim_tier_caps={}),
        {"fixed_assumption_sensitivity": fa_empty},
    )
    assert u9_e == {"c1": ClaimTier.EXPLORATORY}

    class _DropBlkProxy:
        def forecast_batch(self, draws_df, sliced, *, origin, horizon, scenarios, seeds=(0,), overrides=None):
            return pd.DataFrame([
                {"draw_id": 0, "scenario": "baseline", "period": 5, "cases": 100.0},
                {"draw_id": 0, "scenario": "arm_a", "period": 5, "cases": 90.0},
            ])

    ctx9 = SimpleNamespace(
        manifest=ManifestV2.from_dict({
            "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
            "targets": [
                {"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum"},
                {"target_id": "cost", "kind": "cost_flow", "unit": "usd", "aggregation": "sum",
                 "perspective": "health_system", "cost_basis": "net_undiscounted"},
            ],
            "parameters": [
                {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
                {"name": "fa_1", "role": "fixed_assumption", "lower": 0.0, "upper": 1.0, "value": 0.5, "evidence_ref": "assumption"},
            ],
            "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
        }),
        cfg=SimpleNamespace(
            baseline_scenario="baseline", scenarios=("baseline", "arm_a"), discount_rate=0.03,
            periods_per_year=1.0, origin=4, horizon=2, heldout_trial_csv=None, trial_specs=(),
        ),
        vault_root=tmp_path,
    )
    _, cea9, v9 = run_holdout_m3b(
        ctx9, _DropBlkProxy(),
        pd.DataFrame([
            {"draw_id": 0, "scenario": sc, "period": p, "cases": 100.0, "cost": 10.0}
            for sc in ("baseline", "arm_a") for p in (5, 6)
        ]),
        pd.DataFrame({"beta": [1.0], "fa_1": [0.5]}),
        HostData(pd.DataFrame({"period": [1]})), (None, None, False),
    )
    assert cea9["fixed_assumption_sensitivity"]["failed"] is True
    assert not any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in v9)
    _, u9_fail = derive_cea_caps(
        SimpleNamespace(claim_ids=("c1",), policy_claim_ids=("c1",), claim_tier_caps={}), cea9,
    )
    assert u9_fail == {"c1": ClaimTier.EXPLORATORY}
    _, u9_tr = derive_cea_caps(
        SimpleNamespace(claim_ids=("c1",), policy_claim_ids=("c1",), claim_tier_caps={}),
        {"fixed_assumption_sensitivity": {"assumptions": [
            {"name": "fa_9", "grounded": False, "swept": False, "reason": "truncated_at_8",
             "frontier_flipped": False, "contrast_sign_flipped": False},
        ]}},
    )
    assert u9_tr == {"c1": ClaimTier.EXPLORATORY}

    # Fix 10: CRN pairing (no synthetic draw_id on input draws; null fixed assumption does not false-flip under seed-RNG)
    seen_in_cols: list[list[str]] = []

    def _null_stoch_forecast(draw, data, *, origin, horizon, scenario, seed, overrides=None):
        rng_s = np.random.default_rng(int(seed) + 99)
        noise = float(rng_s.normal(0.0, 2.0))
        rows = []
        for p in range(int(origin) + 1, int(origin) + int(horizon) + 1):
            rows.append({
                "scenario": scenario, "period": p, "stratum": "all",
                "cases": (100.0 if scenario == "baseline" else 75.0) + noise,
                "cost": 10.0 if scenario == "baseline" else 20.0,
            })
        return pd.DataFrame(rows)

    adapter_proxy = make_batch_adapter(_null_stoch_forecast)

    class _CrnWrap:
        def forecast_batch(self, draws_df, sliced, *, origin, horizon, scenarios, seeds=(0,), overrides=None):
            seen_in_cols.append(list(draws_df.columns))
            return adapter_proxy.forecast_batch(
                draws_df, sliced, origin=origin, horizon=horizon, scenarios=scenarios, seeds=seeds, overrides=overrides,
            )

    fa10 = sweep_fixed_assumptions(
        _CrnWrap(), ctx9.manifest, pd.DataFrame({"beta": [1.0, 1.1], "fa_1": [0.5, 0.5]}),
        HostData(pd.DataFrame({"period": [1]})),
        origin=4, horizon=2, baseline_scenario="baseline", scenarios=("baseline", "arm_a"),
    )
    assert "draw_id" not in seen_in_cols[0]
    assert fa10["assumptions"][0]["frontier_flipped"] is False
    assert fa10["assumptions"][0]["contrast_sign_flipped"] is False

    # Fix 11: Option A WITHHELD hides gap & achievability in answer/sensitivity/report while host_holdout_receipt keeps them
    exp11, _ = _make_m3b_app(tmp_path, name="exp11")
    (exp11 / "output" / "manifest.yaml").write_text(_yaml.safe_dump({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum"},
            {"target_id": "cost", "kind": "cost_flow", "unit": "usd", "aggregation": "sum",
             "perspective": "health_system", "cost_basis": "net_undiscounted"},
        ],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
    }, sort_keys=False), encoding="utf-8")
    pd.DataFrame([
        {"scenario": sc, "target": tgt, "period": p, "stratum": "all",
         "point": 100.0 if tgt == "cases" else 10.0, "ci_low": 90.0 if tgt == "cases" else 9.0,
         "ci_high": 110.0 if tgt == "cases" else 11.0, "units_or_kind": "count" if tgt == "cases" else "usd"}
        for sc in ("baseline", "arm_a") for tgt in ("cases", "cost") for p in (5, 6)
    ]).to_csv(exp11 / "output" / "scenarios.csv", index=False)
    dig11 = compute_bundle_digest(exp11)
    st11 = tmp_path / "st11"
    st11.mkdir()
    (st11 / "holdout_ledger.json").write_text(
        json.dumps({"schema_version": 2, "status": "committed", "holdout_looks": 1, "breach": False}), encoding="utf-8",
    )
    (st11 / "review_ledger.json").write_text(json.dumps({"findings": [], "closures": []}), encoding="utf-8")
    hd11 = {"verdict": "WITHHELD", "committed_digest": dig11, "claim_tiers": {"c1": "WITHHELD"},
            "blocking_violations": [], "restricting_violations": [], "open_pivotal_findings": []}
    cea11 = {
        "available": True, "baseline_scenario": "baseline", "discount_rate": 0.03,
        "cost_target": "cost", "health_target": "cases", "health_direction": "lower_is_better",
        "frontier": [{"strategy": "arm_a", "icer": 100.0, "inc_cost": 10.0, "inc_effect": 0.1}],
        "frontier_strategies": ["arm_a"], "estimands": [],
        "trial_confrontation": {"n_trials": 1, "trials": [{
            "trial_id": "t1", "estimand_id": "e1", "is_heldout": True, "status": "contradicted",
            "reason": "sign_inverted", "source_ref": "10.1/t1", "observed_point": 0.2, "observed_ci_low": 0.1,
            "observed_ci_high": 0.3, "modeled_point": -0.1, "modeled_ci_low": -0.2, "modeled_ci_high": 0.0,
            "ci_overlap": False, "standardized_gap": 3.5, "post_hoc_achievability": 0.0,
            "sign_inverted": True, "affected_claims": ["c1"],
        }]},
    }
    (exp11 / "output" / "host_decision.json").write_text(json.dumps(hd11), encoding="utf-8")
    (exp11 / "output" / "host_holdout_receipt.json").write_text(
        json.dumps({"committed_digest": dig11, "cea_summary": cea11, "holdout_wape": 0.05, "holdout_looks": 1}),
        encoding="utf-8",
    )
    (exp11 / "output" / "host_numbers.json").write_text(
        json.dumps({"R:decision:verdict": "WITHHELD", "R:meta:committed_digest": dig11}), encoding="utf-8",
    )
    export_v5_to_dmb(
        exp11, st11,
        workflow_receipt={"final_state": "PUBLISHED", "is_deep": True, "decision": hd11},
        spec_config={"origin": 2, "horizon": 2, "holdout_origin": 4, "holdout_horizon": 2,
                     "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
                     "discount_rate": 0.03, "periods_per_year": 1.0, "max_eval_draws": 2, "max_ppc_draws": 2},
    )
    ans11 = json.loads((exp11 / "output" / "answer.json").read_text(encoding="utf-8"))
    rcpt11 = json.loads((exp11 / "output" / "host_holdout_receipt.json").read_text(encoding="utf-8"))
    assert "standardized_gap" not in ans11["trial_confrontation"]["trials"][0]
    assert "post_hoc_achievability" not in ans11["trial_confrontation"]["trials"][0]
    assert rcpt11["cea_summary"]["trial_confrontation"]["trials"][0]["standardized_gap"] == 3.5

    # Fix 12: trial CSV metadata validation, ParameterSpec reserved names, v5_cli._make_sprint_evals forwarding
    bad_hdr = "year,trial_id,n_clusters,n_enrolled,endpoint,estimate,ci_low,ci_high,p_value,source_label\n"
    for bad_name, bad_body in (
        ("hdr_only.csv", bad_hdr),
        ("neg_clust.csv", bad_hdr + "2024,t1,-1,100,ep,0.2,0.1,0.3,0.05,src\n"),
        ("frac_enr.csv", bad_hdr + "2024,t1,4,10.5,ep,0.2,0.1,0.3,0.05,src\n"),
        ("bad_pval.csv", bad_hdr + "2024,t1,4,100,ep,0.2,0.1,0.3,1.5,src\n"),
        ("bad_year.csv", bad_hdr + "abc,t1,4,100,ep,0.2,0.1,0.3,0.05,src\n"),
    ):
        bp = tmp_path / bad_name
        bp.write_text(bad_body, encoding="utf-8")
        with pytest.raises(SchemaError):
            load_heldout_trial_rows(bp)
    for res_nm in ("draw_id", "hypothesis_id", "period", "scenario"):
        with pytest.raises(SchemaError, match="reserved forecast metadata column name"):
            ParameterSpec(name=res_nm, role="calibrated", lower=0.0, upper=1.0)

    cli_app, cli_v = _make_m3b_app(tmp_path, name="cli_forb", with_vault_trial=True)
    cli_t = cli_v / "heldout_trial.csv"
    (cli_app / "output" / "manifest.yaml").write_text(_yaml.safe_dump({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count"}],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
    }, sort_keys=False), encoding="utf-8")
    (cli_app / "model" / "interface.py").write_text(
        f"def forecast_batch(*a, **kw):\n    return open({str(cli_t)!r}).read()\n", encoding="utf-8",
    )
    obs_cli = pd.read_csv(cli_app / "data_collected" / "observations.csv", dtype={"stratum": str})
    spec_stub = SimpleNamespace(
        stage2a_config=Stage2aEvalConfig(origin=4, horizon=2, obs_train_df=obs_cli, obs_rolling_df=obs_cli),
        holdout_config=SimpleNamespace(holdout_csv_path=cli_v / "holdout.csv", heldout_trial_csv=cli_t),
        policy=PolicyThresholds(),
    )
    t_ev, r_ev = _make_sprint_evals(spec_stub, tmp_path / "cli_st", cli_v, app_dir=cli_app)
    assert t_ev is not None and r_ev is not None
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in r_ev(cli_app).violations)


def test_m3b_opus56_audit_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for Opus 5.6 + Codex post-fix blockers (P0 rollback, health-only sweep, H1/H2 overlap, S2a heldout flag, z leak)."""
    import yaml as _yaml
    from v3.decide import ExperimentEvidence, decide
    from v3.host_cleanroom import compute_bundle_digest, load_ensemble_draws
    from v3.host_confront import derive_cea_caps, evaluate_trial_confrontation, run_holdout_m3b, sweep_fixed_assumptions
    from v3.host_data import HostData
    from v3.host_ledger import load_ledger_strict
    from v3.host_runner import evaluate_sealed_holdout_and_scenarios
    from v3.schema import ManifestV2, TrialSpec
    import v3.host_runner as _hr

    # 1. P0: post-commit output-write failure must NOT roll back committed holdout look
    app1 = tmp_path / "p0_commit"
    v1 = tmp_path / "p0_vault"
    v1.mkdir()
    obs_tr, _, obs_ho = _build_valid_bundle(app1, use_netcdf=False)
    obs_ho.to_csv(v1 / "holdout.csv", index=False)
    lp1 = tmp_path / "p0_ledger.json"

    def _boom_write(*a, **kw):
        raise OSError("simulated disk full after commit")

    monkeypatch.setattr(_hr, "_write_receipt_final", _boom_write)
    with pytest.raises(OSError, match="simulated disk full"):
        evaluate_sealed_holdout_and_scenarios(
            app1, v1, lp1,
            HoldoutEvalConfig(
                origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
                obs_train_df=obs_tr, holdout_csv_path=v1 / "holdout.csv",
                claim_ids=("c1",), policy_claim_ids=("c1",), timeout_s=60, max_eval_draws=4,
            ),
        )
    led1 = load_ledger_strict(lp1)
    assert led1["status"] == "committed" and led1["holdout_looks"] == 1
    assert led1["first_digest"] == compute_bundle_digest(app1)
    monkeypatch.undo()

    # 2. P1: health-only study (no cost_flow) with fixed_assumption stays VALID through decide()
    man_h = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum"}],
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
            {"name": "fa_h", "role": "fixed_assumption", "lower": 0.1, "upper": 0.9, "value": 0.5, "evidence_ref": "10.1/h"},
        ],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
    })

    class _HealthOnlyProxy:
        def forecast_batch(self, draws_df, sliced, *, origin, horizon, scenarios, seeds=(0,), overrides=None):
            rows = []
            for i, row in draws_df.reset_index(drop=True).iterrows():
                for sc in scenarios:
                    for p in range(int(origin) + 1, int(origin) + int(horizon) + 1):
                        val = 100.0 if sc == "baseline" else max(1.0, 100.0 * (1.0 - 0.5 * float(row.get("fa_h", 0.5))))
                        rows.append({"draw_id": i, "scenario": sc, "period": p, "stratum": "all", "cases": val})
            return pd.DataFrame(rows)

    ctx_h = SimpleNamespace(
        manifest=man_h,
        cfg=SimpleNamespace(
            baseline_scenario="baseline", scenarios=("baseline", "arm_a"), discount_rate=0.03,
            periods_per_year=1.0, origin=4, horizon=2, heldout_trial_csv=None, trial_specs=(),
            claim_ids=("c1",), policy_claim_ids=("c1",), claim_tier_caps={},
        ),
        vault_root=tmp_path,
    )
    scen_h = pd.DataFrame([
        {"draw_id": 0, "scenario": sc, "period": p, "stratum": "all", "cases": 100.0 if sc == "baseline" else 75.0}
        for sc in ("baseline", "arm_a") for p in (5, 6)
    ])
    _, cea_h, v_h = run_holdout_m3b(
        ctx_h, _HealthOnlyProxy(), scen_h, pd.DataFrame({"beta": [1.0], "fa_h": [0.5]}),
        HostData(pd.DataFrame({"period": [1]})), (None, None, False),
    )
    assert cea_h["fixed_assumption_sensitivity"]["swept"] == 1
    assert not cea_h["fixed_assumption_sensitivity"].get("failed")
    assert not v_h
    caps_h, ucaps_h = derive_cea_caps(ctx_h.cfg, cea_h)
    dec_h = decide(
        PolicyThresholds(),
        ExperimentEvidence(("c1",), ("c1",), "d_h", True, claim_tier_caps=caps_h, ungrounded_assumption_caps=ucaps_h),
        v_h,
    )
    assert dec_h.verdict.value != "INVALID"

    # 3. P1: same-named parameter calibrated in H1 and fixed_assumption in H2 loads & sweeps cleanly
    app_ov, _ = _make_m3b_app(tmp_path, name="h1h2_ov")
    np.savez(app_ov / "model" / "post_h1.npz", beta=np.array([[1.0, 1.1], [1.2, 1.3]]), x=np.array([[2.0, 2.2], [2.4, 2.6]]))
    np.savez(app_ov / "model" / "post_h2.npz", beta=np.array([[0.8, 0.9], [1.0, 1.1]]))
    man_ov = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count"}],
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.1, "upper": 2.0},
            {"name": "x", "role": "calibrated", "lower": 1.0, "upper": 4.0, "hypothesis_ids": ["h1"]},
            {"name": "x", "role": "fixed_assumption", "lower": 0.1, "upper": 0.9, "value": 0.5,
             "evidence_ref": "assumption", "hypothesis_ids": ["h2"]},
        ],
        "active_hypotheses": [
            {"id": "h1", "weight": 0.5, "posterior_path": "model/post_h1.npz"},
            {"id": "h2", "weight": 0.5, "posterior_path": "model/post_h2.npz"},
        ],
    })
    d_ov = load_ensemble_draws(app_ov, man_ov, 4)
    assert np.allclose(d_ov.loc[d_ov["hypothesis_id"] == "h1", "x"], [2.0, 2.6]) or len(d_ov.loc[d_ov["hypothesis_id"] == "h1", "x"]) == 2
    assert np.all(d_ov.loc[d_ov["hypothesis_id"] == "h1", "x"] >= 2.0)
    assert np.allclose(d_ov.loc[d_ov["hypothesis_id"] == "h2", "x"], 0.5)
    # Non-applicable hypothesis subset marks swept=False instead of falsely swept=True
    fa_na = sweep_fixed_assumptions(
        _HealthOnlyProxy(), man_ov, d_ov.loc[d_ov["hypothesis_id"] == "h1"].reset_index(drop=True),
        HostData(pd.DataFrame({"period": [1]})), origin=4, horizon=2, baseline_scenario="baseline", scenarios=("baseline", "arm_a"),
    )
    assert fa_na["assumptions"][0]["swept"] is False and fa_na["assumptions"][0]["reason"] == "no_applicable_draws"

    # 4. P1: manifest-only is_heldout=True rejected at Stage 2a when host supplies no trial CSV
    app_s2a = tmp_path / "s2a_no_ho_trial"
    obs_tr2, obs_ro2, _ = _build_valid_bundle(app_s2a, use_netcdf=False)
    man_s2a = _yaml.safe_load((app_s2a / "output" / "manifest.yaml").read_text(encoding="utf-8"))
    man_s2a["estimands"] = [{
        "estimand_id": "e1", "target_id": "deaths", "scenario": "arm_a", "comparator": "baseline",
        "reducer": "sum", "contrast": "relative_reduction", "unit": "ratio", "period_start": 5, "period_end": 7,
    }]
    man_s2a["trials"] = [{"trial_id": "t_fake", "estimand_id": "e1", "is_heldout": True}]
    (app_s2a / "output" / "manifest.yaml").write_text(_yaml.safe_dump(man_s2a, sort_keys=False), encoding="utf-8")
    r_s2a = evaluate_stage2a_bundle(
        app_s2a,
        Stage2aEvalConfig(
            origin=4, horizon=3, obs_train_df=obs_tr2, obs_rolling_df=obs_ro2,
            baseline_scenario="baseline", active_scenario="arm_a", is_deep=True,
            claim_ids=("c1",), policy_claim_ids=("c1",), timeout_s=60, max_ppc_draws=4,
            has_host_heldout_trial=False,
        ),
    )
    assert r_s2a.decision.stage2a_unlock_allowed is False
    assert any(v.subject == "stage2a:trials" and v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in r_s2a.violations)

    # 5. P2: no z= numeric gap leak in trial contradiction violation detail
    man_z = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [{"target_id": "cases", "kind": "health_flow", "unit": "count"}],
        "estimands": [{"estimand_id": "e_rr", "target_id": "cases", "scenario": "arm_a", "comparator": "baseline",
                       "reducer": "mean", "contrast": "relative_reduction", "unit": "ratio", "period_start": 5, "period_end": 6}],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
    })
    _, vz = evaluate_trial_confrontation(
        scen_h, man_z, baseline_scenario="baseline", origin=4,
        trial_specs=(TrialSpec("t_z", "e_rr", 0.80, 0.75, 0.85, "10.1/z", is_heldout=False, unit="ratio"),),
    )
    assert vz and all("z=" not in v.detail for v in vz)


def test_m31_unblock_verdict_horizon_stage1_and_ood_scoring(tmp_path: Path) -> None:
    """M3.1 regressions: Stage-1 multi-URL & origin-frozen driver, Stage-2b horizon+repro parity, 1A/1B verdict calibration, OOD scoring."""
    import yaml as _yaml
    from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, decide
    from v3.host_cleanroom import compute_bundle_digest
    from v3.host_confront import derive_cea_caps, sweep_fixed_assumptions
    from v3.host_data import HostData
    from v3.host_ledger import merge_critic_closure
    from v3.host_runner import evaluate_sealed_holdout_and_scenarios
    from v3.host_scoring import score_predictions
    from v3.schema import ClosureEvent, ManifestV2, ReviewFinding, ReviewLedger, SchemaError, TrialSpec
    from v3.v5_dmb_export import export_v5_to_dmb
    from v3.v5_stage1 import _load_and_scrub_drivers

    # 1. Stage-1: origin-frozen driver may carry target-named historical column (rows after holdout_origin scrubbed);
    #    realized_exogenous future driver with target-named column is still rejected.
    drv_dir = tmp_path / "drivers"
    drv_dir.mkdir()
    (drv_dir / "subband.csv").write_text("period,rate\n2018,1.0\n2019,2.0\n2022,9.9\n", encoding="utf-8")
    scrubbed_frozen = _load_and_scrub_drivers(drv_dir, ("int", 2020), "frozen_at_origin", None, targets=("rate",))
    assert list(scrubbed_frozen["subband"]["period"]) == [2018, 2019]
    with pytest.raises(SchemaError, match="target column"):
        _load_and_scrub_drivers(drv_dir, ("int", 2020), "realized_exogenous", None, targets=("rate",))

    # 2. 1A middle ground + Round-1 -> Round-2 closure carry-forward + contradicted trial -> WITHHELD
    inv_ok = {c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS}
    f_mod = ReviewFinding("F_MOD", "c", "openai", "d0", "e", "chk", "pivotal_direction", ("c_pol",), "bug", "fix", "model")
    f_ext = ReviewFinding("F_EXT", "c", "openai", "d0", "e", "chk", "pivotal_direction", ("c_pol",), "ext", "data", "external_evidence")
    # Unfixed model bug -> WITHHELD
    d_bug = decide(
        PolicyThresholds(),
        ExperimentEvidence(("c_pol",), ("c_pol",), "d0", True, required_invariants=(), invariant_states=inv_ok, has_cross_family_review=True),
        (), review_ledger=ReviewLedger((f_mod,)),
    )
    assert d_bug.verdict == StudyVerdict.WITHHELD and d_bug.claim_tiers["c_pol"] == ClaimTier.WITHHELD
    # External-evidence pivotal_direction -> EXPLORATORY (SCOPED)
    d_ext = decide(
        PolicyThresholds(),
        ExperimentEvidence(("c_pol",), ("c_pol",), "d0", True, required_invariants=(), invariant_states=inv_ok, has_cross_family_review=True),
        (), review_ledger=ReviewLedger((f_ext,)),
    )
    assert d_ext.verdict == StudyVerdict.SCOPED and d_ext.claim_tiers["c_pol"] == ClaimTier.EXPLORATORY
    # Model finding explicitly closed as evidence_limited at current digest -> EXPLORATORY (SCOPED)
    l_ev = ReviewLedger((f_mod,), (ClosureEvent("F_MOD", "c", "openai", "d1", "evidence_limited", "code fixed; data limited"),))
    d_ev = decide(
        PolicyThresholds(),
        ExperimentEvidence(("c_pol",), ("c_pol",), "d1", True, required_invariants=(), invariant_states=inv_ok, has_cross_family_review=True),
        (), review_ledger=l_ev,
    )
    assert d_ev.verdict == StudyVerdict.SCOPED and d_ev.claim_tiers["c_pol"] == ClaimTier.EXPLORATORY
    # Round-2 closure prompt includes previously-resolved findings; merge_critic_closure never forges silent carry-forward
    from v3.host_brief import compose_critic_closure_prompt
    l_r1 = ReviewLedger(
        (f_mod, f_ext),
        (ClosureEvent("F_MOD", "c", "openai", "d1", "resolved", "fixed in R1"),),
    )
    cl_txt = compose_critic_closure_prompt(tmp_path, ("d1", "d2"), tmp_path / "s2a.json", (f_ext,), ("c_pol",), prior_resolved=(f_mod,))
    assert "Previously resolved findings to re-verify" in cl_txt and "F_MOD" in cl_txt
    l_r2_silent = merge_critic_closure(
        {"closures": [{"finding_id": "F_EXT", "resolution": "evidence_limited", "evidence_note": "ext"}], "new_findings": []},
        ledger_a=l_r1, committed_digest="d2", critic_family="openai",
    )
    assert [f.finding_id for f in l_r2_silent.open_findings("d2")] == ["F_MOD", "F_EXT"]
    l_r2_conf = merge_critic_closure(
        {"closures": [{"finding_id": "F_MOD", "resolution": "resolved", "evidence_note": "still fixed"}], "new_findings": []},
        ledger_a=l_r1, committed_digest="d2", critic_family="openai",
    )
    assert [f.finding_id for f in l_r2_conf.open_findings("d2")] == ["F_EXT"]
    assert [f.finding_id for f in l_r2_conf.open_findings("d_tampered")] == ["F_MOD", "F_EXT"]
    # Contradicted external trial (retains valid affected claims + unions policy fallback on unknown ID) + incomparable heldout cap
    tc_caps, _ = derive_cea_caps(
        SimpleNamespace(claim_ids=("c_fit", "c_pol"), policy_claim_ids=("c_pol",), claim_tier_caps={}),
        {"trial_confrontation": {"n_contradicted": 1, "trials": [
            {"trial_id": "t1", "status": "contradicted", "sign_inverted": False, "affected_claims": ["c_fit", "c_unknown"]},
            {"trial_id": "t2", "is_heldout": True, "status": "incomparable", "affected_claims": ["c_fit"]},
        ]}},
    )
    assert tc_caps == {"c_fit": ClaimTier.WITHHELD, "c_pol": ClaimTier.WITHHELD}
    tc_inc, _ = derive_cea_caps(
        SimpleNamespace(claim_ids=("c_fit", "c_pol"), policy_claim_ids=("c_pol",), claim_tier_caps={}),
        {"trial_confrontation": {"n_incomparable": 1, "trials": [
            {"trial_id": "t2", "is_heldout": True, "status": "incomparable", "affected_claims": ["c_pol"]},
        ]}},
    )
    assert tc_inc == {"c_pol": ClaimTier.EXPLORATORY}

    # 3. 1B middle ground: cost break-even crossing & dominated non-frontier arm flip do NOT set contrast_sign_flipped
    man_1b = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "cases", "kind": "health_flow", "unit": "count", "aggregation": "sum", "health_direction": "burden"},
            {"target_id": "net_cost", "kind": "cost_flow", "unit": "usd", "aggregation": "sum", "perspective": "payer"},
        ],
        "estimands": [
            {"estimand_id": "cases_averted_front", "target_id": "cases", "scenario": "front_arm", "comparator": "baseline",
             "reducer": "sum", "contrast": "difference", "direction": "burden", "period_start": 5, "period_end": 6},
            {"estimand_id": "cases_averted_dom", "target_id": "cases", "scenario": "dom_arm", "comparator": "baseline",
             "reducer": "sum", "contrast": "difference", "direction": "burden", "period_start": 5, "period_end": 6},
            {"estimand_id": "net_cost_front", "target_id": "net_cost", "scenario": "front_arm", "comparator": "baseline",
             "reducer": "sum", "contrast": "difference", "period_start": 5, "period_end": 6},
        ],
        "parameters": [
            {"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5},
            {"name": "cost_knob", "role": "fixed_assumption", "lower": -1.0, "upper": 1.0, "value": 0.5, "evidence_ref": "assumption"},
            {"name": "dom_stress", "role": "fixed_assumption", "lower": 0.0, "upper": 1.0, "value": 0.0, "evidence_ref": "assumption"},
        ],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/post_h1.npz"}],
    })

    class _MixProxy:
        def forecast_batch(self, draws_df, sliced, *, origin, horizon, scenarios, seeds=(0,), overrides=None):
            rows = []
            for i, row in draws_df.reset_index(drop=True).iterrows():
                ck, ds = float(row["cost_knob"]), float(row["dom_stress"])
                for sc in scenarios:
                    for p in range(int(origin) + 1, int(origin) + int(horizon) + 1):
                        if sc == "baseline":
                            cases, cost = 100.0, 50.0
                        elif sc == "front_arm":
                            cases, cost = 60.0, 50.0 + 10.0 * ck  # cost crosses $0 break-even; health always +40 averted
                        else:
                            cases, cost = 95.0 + 15.0 * ds, 120.0  # dominated arm flips health sign under dom_stress=1
                        rows.append({"draw_id": i, "scenario": sc, "period": p, "stratum": "all", "cases": cases, "net_cost": cost})
            return pd.DataFrame(rows)

    fa_1b = sweep_fixed_assumptions(
        _MixProxy(), man_1b, pd.DataFrame({"beta": [1.0, 1.1], "cost_knob": [0.5, 0.5], "dom_stress": [0.0, 0.0]}),
        HostData(pd.DataFrame({"period": [1]})), origin=4, horizon=2,
        baseline_scenario="baseline", scenarios=("baseline", "front_arm", "dom_arm"),
    )
    by_n = {a["name"]: a for a in fa_1b["assumptions"]}
    assert by_n["cost_knob"]["contrast_sign_flipped"] is False
    assert by_n["dom_stress"]["contrast_sign_flipped"] is False

    # 4. OOD rolling WAPE cap is persistence-relative (>0.75 but beating persistence passes), and all-zero holdout target stays finite
    import math as _math
    obs_ood = pd.DataFrame({"period": [2020, 2021, 2022, 2023], "y_pos": [100.0, 10.0, 200.0, 5.0], "y_zero": [0.0, 0.0, 0.0, 0.0]})
    orig_ood = pd.DataFrame({"period": [2019], "y_pos": [10.0], "y_zero": [0.0]})
    pred_ood = pd.DataFrame([
        {"draw_id": d, "period": p, "y_pos": v + 0.5 * d, "y_zero": 0.0 if d < 2 else 0.2 * d}
        for d in range(8)
        for p, v in ((2020, 18.0), (2021, 8.0), (2022, 28.0), (2023, 3.0))
    ])
    rep_ood = score_predictions(
        pred_ood, obs_ood, split="rolling", target_cols=("y_pos", "y_zero"),
        policy=PolicyThresholds(), independent_oos=True, origin_obs_df=orig_ood, origin=2019,
    )
    assert rep_ood.equal_group_wape is not None and _math.isfinite(rep_ood.equal_group_wape)
    assert rep_ood.equal_group_wape > 0.75
    assert rep_ood.to_dict()["scaled_crps_nonfinite"] is False
    assert not any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "rolling:wape" for v in rep_ood.violations)
    # Worse than persistence still triggers OOS_ROLLING_FIT_RESTRICT
    pred_bad = pd.DataFrame([
        {"draw_id": d, "period": p, "y_pos": 2.0 + 0.1 * d, "y_zero": 0.0 if d < 2 else 0.2 * d}
        for d in range(8) for p in (2020, 2021, 2022, 2023)
    ])
    rep_bad = score_predictions(
        pred_bad, obs_ood, split="rolling", target_cols=("y_pos", "y_zero"),
        policy=PolicyThresholds(), independent_oos=True, origin_obs_df=orig_ood, origin=2019,
    )
    assert any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT and v.subject == "rolling:wape" for v in rep_bad.violations)

    # 5. Stage-2b holdout + DMB export auto-extends holdout_horizon via estimand_horizon + emits policy_recommendation & post_hoc_achievability_status
    app_h = tmp_path / "app_ext_hor"
    vault_h = tmp_path / "vault_ext_hor"
    vault_h.mkdir()
    obs_tr_h, _, obs_ho_h = _build_valid_bundle(app_h, use_netcdf=False)
    obs_ho_h.to_csv(vault_h / "holdout.csv", index=False)
    t_csv_h = vault_h / "heldout_trial.csv"
    t_csv_h.write_text(
        "trial_id,estimand_id,observed_point,observed_ci_low,observed_ci_high,source_ref,unit,period_start,period_end\n"
        "tr_ext,est_far,0.005,-0.01,0.02,10.1/ext,ratio,9,10\n",
        encoding="utf-8",
    )
    man_h = _yaml.safe_load((app_h / "output" / "manifest.yaml").read_text(encoding="utf-8"))
    man_h["estimands"] = [{
        "estimand_id": "est_far", "target_id": "deaths", "scenario": "arm_a", "comparator": "baseline",
        "reducer": "sum", "contrast": "relative_reduction", "unit": "ratio", "period_start": 9, "period_end": 10,
    }]
    man_h["trials"] = [{"trial_id": "tr_ext", "estimand_id": "est_far", "is_heldout": True, "unit": "ratio", "period_start": 9, "period_end": 10, "affected_claims": ["c_pol"]}]
    (app_h / "output" / "manifest.yaml").write_text(_yaml.safe_dump(man_h, sort_keys=False), encoding="utf-8")
    dig_h = compute_bundle_digest(app_h)
    ho_r = evaluate_sealed_holdout_and_scenarios(
        app_h, vault_h, tmp_path / "ho_led.json",
        HoldoutEvalConfig(
            origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
            obs_train_df=obs_tr_h, holdout_csv_path=vault_h / "holdout.csv", heldout_trial_csv=t_csv_h,
            trial_specs=(TrialSpec("tr_ext", "est_far", is_heldout=True, unit="ratio", period_start=9, period_end=10, affected_claims=("c_pol",)),),
            claim_ids=("c_pol",), policy_claim_ids=("c_pol",), has_cross_family_review=True,
            expected_digest=dig_h, timeout_s=60, max_eval_draws=4,
        ),
    )
    assert ho_r.cea_summary["estimands"][0]["status"] == "produced"
    assert ho_r.decision.verdict == StudyVerdict.WITHHELD
    assert ho_r.cea_summary["trial_confrontation"]["trials"][0]["post_hoc_achievability_status"] == "structurally_unachievable"
    st_h = tmp_path / "st_ext_hor"
    st_h.mkdir()
    (app_h / "output" / "host_decision.json").write_text(
        json.dumps({"schema_version": 2, "committed_digest": dig_h, "final_state": "PUBLISHED", **ho_r.to_dict()["decision"]}),
        encoding="utf-8",
    )
    (app_h / "output" / "host_numbers.json").write_text(json.dumps({"R:meta:committed_digest": dig_h}), encoding="utf-8")
    (app_h / "data_collected").mkdir(exist_ok=True)
    obs_tr_h.to_csv(app_h / "data_collected" / "observations.csv", index=False)
    export_v5_to_dmb(app_h, st_h, workflow_receipt={"final_state": "PUBLISHED", "decision": ho_r.to_dict()["decision"], "holdout_receipt": ho_r.to_dict()}, spec_config={"origin": 4, "horizon": 3, "holdout_origin": 4, "holdout_horizon": 3, "baseline_scenario": "baseline", "scenarios": ["baseline", "arm_a"]})
    ans_h = json.loads((app_h / "output" / "answer.json").read_text(encoding="utf-8"))
    rcfg_h = json.loads((app_h / "model" / "_dmb_repro" / "repro_config.json").read_text(encoding="utf-8"))
    assert rcfg_h["holdout_horizon"] == 6  # auto-extended from 3 to cover period_end=10 from origin=4!
    assert "withheld" in str(ans_h.get("policy_recommendation") or "").lower()
    assert ans_h["trial_confrontation"]["trials"][0]["post_hoc_achievability_status"] == "structurally_unachievable"
    assert "post_hoc_achievability" not in ans_h["trial_confrontation"]["trials"][0]
    assert all(v.get("observed") is None for v in ans_h.get("blocking_violations") or () if str(v.get("subject", "")).startswith("trial:"))


def test_m31_audit_p0_p1_regressions_and_standalone_repro_parity(tmp_path: Path) -> None:
    """Codex + Opus-5.6 audit regressions: mixed-unit zero error, frontier/CI guards, driver backdating, standalone repro parity."""
    from v3.host_cleanroom import compute_bundle_digest
    from v3.host_confront import _compare_trial, _contrast_sign_flipped, _has_definite_sign
    from v3.host_runner import evaluate_sealed_holdout_and_scenarios
    from v3.lib.v5_audit_helpers import scan_visible_for_holdout_leak
    from v3.schema import SchemaError, TrialSpec

    # 1. Mixed-unit all-zero target with huge error MUST NOT pass silently (cov95=0 -> inf -> TRAIN_FIT_FAIL)
    man_mix = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "y_pos", "kind": "observable", "unit": "count", "aggregation": "sum"},
            {"target_id": "y_zero", "kind": "observable", "unit": "rate", "aggregation": "mean"},
        ],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/p.npz"}],
    })
    obs_m = pd.DataFrame({"period": [2020, 2021], "y_pos": [100.0, 120.0], "y_zero": [0.0, 0.0]})
    pred_m = pd.DataFrame([
        {"draw_id": d, "period": p, "y_pos": y, "y_zero": 1e6 + d}
        for d in range(6) for p, y in ((2020, 100.0), (2021, 120.0))
    ])
    rep_m = score_predictions(pred_m, obs_m, split="train", target_cols=("y_pos", "y_zero"), policy=PolicyThresholds(), manifest=man_mix)
    assert any(v.code == FailureCode.TRAIN_FIT_FAIL for v in rep_m.violations)

    # 2. Baseline-only frontier does not wildcard dominated arms; missing CI -> definite_sign False
    assert _has_definite_sign((10.0, None, 20.0)) is False
    assert _has_definite_sign((10.0, 2.0, 20.0)) is True
    bc = {("e", "dom_arm", "e1"): (10.0, 5.0, 15.0)}
    lc = {("e", "dom_arm", "e1"): (-5.0, -8.0, -2.0)}
    assert _contrast_sign_flipped(bc, lc, bc, set(bc), set(), has_cea=True) is False
    assert _contrast_sign_flipped(bc, lc, bc, set(bc), set(), has_cea=False) is True

    # 3. Draws straddling narrow observed CI ([0, 2] vs [0.9, 1.1]) are consistent + within_posterior_support
    tr = TrialSpec("tr_strad", "est_1", is_heldout=False, observed_point=1.0, observed_ci_low=0.9, observed_ci_high=1.1, source_ref="10.1/s", unit="ratio")
    rec = {"observed_point": 1.0, "observed_ci_low": 0.9, "observed_ci_high": 1.1}
    tv = _compare_trial(tr, rec, np.array([0.0, 2.0]))
    assert tv == [] and rec["status"] == "consistent" and rec["post_hoc_achievability_status"] == "within_posterior_support"

    # 4. Backdated holdout values smuggled into pre-origin frozen driver column are caught
    ho_df = pd.DataFrame({"period": [2022, 2023], "cases": [74123.5, 89234.5]})
    tr_df = pd.DataFrame({"period": [2018, 2019], "cases": [10111.0, 12222.0]})
    smug_drv = {"sub": pd.DataFrame({"period": [2018, 2019], "cases": [74123.5, 89234.5]})}
    with pytest.raises(SchemaError, match="holdout leak"):
        scan_visible_for_holdout_leak(ho_df, tr_df, ("cases",), {}, smug_drv, ("int", 2020))

    # 5. Non-withheld far-horizon bundle executes real standalone reproduce.py (no v3) with full parity!
    app_p, vault_p, st_p = tmp_path / "app_par", tmp_path / "vault_par", tmp_path / "st_par"
    vault_p.mkdir()
    st_p.mkdir()
    obs_tr, _, obs_ho = _build_valid_bundle(app_p, use_netcdf=False)
    obs_ho.to_csv(vault_p / "holdout.csv", index=False)
    man_p = yaml.safe_load((app_p / "output" / "manifest.yaml").read_text(encoding="utf-8"))
    man_p["estimands"] = [{
        "estimand_id": "est_far_pub", "target_id": "deaths", "scenario": "arm_a", "comparator": "baseline",
        "reducer": "sum", "contrast": "difference", "direction": "burden", "unit": "count", "period_start": 9, "period_end": 10,
    }]
    (app_p / "output" / "manifest.yaml").write_text(yaml.safe_dump(man_p, sort_keys=False), encoding="utf-8")
    dig_p = compute_bundle_digest(app_p)
    ho_p = evaluate_sealed_holdout_and_scenarios(
        app_p, vault_p, tmp_path / "ho_par_led.json",
        HoldoutEvalConfig(
            origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
            obs_train_df=obs_tr, holdout_csv_path=vault_p / "holdout.csv",
            claim_ids=("c_pol",), policy_claim_ids=("c_pol",), has_cross_family_review=True,
            expected_digest=dig_p, timeout_s=60, max_eval_draws=4,
        ),
    )
    assert ho_p.decision.verdict != StudyVerdict.WITHHELD
    assert ho_p.cea_summary["estimands"][0]["status"] == "produced"
    (app_p / "output" / "host_decision.json").write_text(
        json.dumps({"schema_version": 2, "committed_digest": dig_p, "final_state": "PUBLISHED", **ho_p.to_dict()["decision"]}),
        encoding="utf-8",
    )
    (app_p / "output" / "host_numbers.json").write_text(json.dumps({"R:meta:committed_digest": dig_p}), encoding="utf-8")
    (app_p / "data_collected").mkdir(exist_ok=True)
    obs_tr.to_csv(app_p / "data_collected" / "observations.csv", index=False)
    export_v5_to_dmb(
        app_p, st_p,
        workflow_receipt={"final_state": "PUBLISHED", "decision": ho_p.to_dict()["decision"], "holdout_receipt": ho_p.to_dict()},
        spec_config={
            "origin": 4, "horizon": 3, "holdout_origin": None, "holdout_horizon": 3,
            "baseline_scenario": "baseline", "scenarios": ["baseline", "arm_a"], "max_eval_draws": 4,
        },
    )
    ans_host = json.loads((app_p / "output" / "answer.json").read_text(encoding="utf-8"))
    repro_out = tmp_path / "repro_out"
    repro_out.mkdir()
    ans_repro = _run_standalone_repro_no_v3(app_p / "model" / "reproduce.py", repro_out, app_p / "data_collected")
    assert ans_repro["verdict"] == ans_host["verdict"]
    assert ans_repro["policy_recommendation"] == ans_host["policy_recommendation"]
    est_r = {e["estimand_id"]: e for e in ans_repro["estimands"]}
    est_h = {e["estimand_id"]: e for e in ans_host["estimands"]}
    assert est_r["est_far_pub"]["point"] == pytest.approx(est_h["est_far_pub"]["point"], rel=1e-9)
    assert ans_repro["scenarios"]["arm_a"]["deaths"]["point"] == pytest.approx(ans_host["scenarios"]["arm_a"]["deaths"]["point"], rel=1e-9)


def test_m32_probe_reuse_concurrency_and_isolation_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """M3.2 speedups + Codex/Opus-5.6 audit regressions: 9-call reuse, config validation, per-lever isolation, serial=parallel."""
    from v3 import host_runner as _hr
    from v3.eval_protocol import ProbeConfig, run_multi_lever_probes
    from v3.host_cleanroom import CleanroomPermissionError, _build_clean_env
    from v3.host_data import HostData
    from v3.host_runner import _probe_err_to_viol, evaluate_stage2a_bundle
    from v3.schema import SchemaError

    # 1. 3-lever probe reuse: 9 calls total (1 ref + 5 shared + 3 price2), catches per-lever price bug on L3
    man3 = ManifestV2.from_dict({
        "schema_version": 2, "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt"},
        "targets": [
            {"target_id": "cases", "kind": "observable", "unit": "count", "aggregation": "sum"},
            *[
                t for lid in ("L1", "L2", "L3") for t in (
                    {"target_id": f"{lid}_billed", "kind": "resource_flow", "lever_id": lid, "flow_role": "billed"},
                    {"target_id": f"{lid}_cost", "kind": "cost_flow", "lever_id": lid, "perspective": "payer",
                     "cost_basis": "gross_undiscounted"},
                )
            ],
        ],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.5, "upper": 1.5}],
        "contract_levers": ["L1", "L2", "L3"],
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "model/p.npz"}],
    })

    class _ThreeLeverModel:
        def __init__(self, break_l3_price: bool = False, raise_l3_perm: bool = False, break_l2_price: bool = False):
            self.calls = 0
            self.break_l3_price = break_l3_price
            self.raise_l3_perm = raise_l3_perm
            self.break_l2_price = break_l2_price

        def forecast_batch(self, draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
            self.calls += 1
            ls = (overrides.lever_scale or {}) if overrides else {}
            es = (overrides.effect_scale or {}) if overrides else {}
            pm = (overrides.unit_price_mult or {}) if overrides else {}
            if self.raise_l3_perm and pm.get("L3") == 2.0:
                raise CleanroomPermissionError(FailureCode.HOLDOUT_EXPOSURE_BREACH, "cleanroom_blocked:open:forbidden_root")
            rows = []
            for did in range(len(draws)):
                for sc in scenarios:
                    for seed in seeds:
                        for step in range(1, int(horizon) + 1):
                            is_act = sc != "baseline"
                            eff_sum = sum(0.1 * ls.get(l, 1.0) * es.get(l, 1.0) for l in ("L1", "L2", "L3")) if is_act else 0.0
                            rec = {"scenario": sc, "draw_id": did, "seed": int(seed), "period": int(origin) + step,
                                   "cases": 100.0 * (1.0 - eff_sum)}
                            for i, lid in enumerate(("L1", "L2", "L3"), start=1):
                                q = (10.0 * i * ls.get(lid, 1.0)) if is_act else 0.0
                                bad_p = (self.break_l3_price and lid == "L3") or (self.break_l2_price and lid == "L2")
                                mult = 1.0 if bad_p else pm.get(lid, 1.0)
                                rec[f"{lid}_billed"] = q
                                rec[f"{lid}_cost"] = q * (5.0 * i) * mult
                            rows.append(rec)
            return pd.DataFrame(rows)

    cfgs3 = [
        ProbeConfig(4, 2, "baseline", "arm_a", lid, 5.0 * i, lever_ids=("L1", "L2", "L3"))
        for i, lid in enumerate(("L1", "L2", "L3"), start=1)
    ]
    draws3 = pd.DataFrame({"beta": [1.0, 1.1]})
    hd3 = HostData(pd.DataFrame({"period": [1]}))
    m_ok = _ThreeLeverModel(break_l3_price=False)
    res_ok, v_ok = run_multi_lever_probes(m_ok, man3, draws3, hd3, cfgs3, PolicyThresholds(), max_workers=2)
    assert m_ok.calls == 9
    assert v_ok == [] and all(res_ok[l]["passed"] for l in ("L1", "L2", "L3"))

    m_bad = _ThreeLeverModel(break_l3_price=True)
    res_bad, v_bad = run_multi_lever_probes(m_bad, man3, draws3, hd3, cfgs3, PolicyThresholds(), max_workers=2)
    assert m_bad.calls == 9
    assert res_bad["L1"]["passed"] is True and res_bad["L2"]["passed"] is True and res_bad["L3"]["passed"] is False
    assert any(v.code == FailureCode.PRICE_SCALING_INVARIANCE_FAIL and v.subject == "L3_cost" for v in v_bad)

    # 2. Heterogeneous configs & duplicate lever_ids rejected cleanly with SchemaError
    with pytest.raises(SchemaError, match="identical shared probe"):
        run_multi_lever_probes(m_ok, man3, draws3, hd3, [cfgs3[0], ProbeConfig(9, 2, "baseline", "arm_a", "L2", 10.0, lever_ids=("L1", "L2", "L3"))])
    with pytest.raises(SchemaError, match="unique lever_ids"):
        run_multi_lever_probes(m_ok, man3, draws3, hd3, [cfgs3[0], cfgs3[0]])

    # 3. L3 CleanroomPermissionError isolates to probe:L3 while preserving L1 pass & L2 real price failure!
    m_iso = _ThreeLeverModel(break_l2_price=True, raise_l3_perm=True)
    res_iso, v_iso = run_multi_lever_probes(
        m_iso, man3, draws3, hd3, cfgs3, PolicyThresholds(), max_workers=2, error_mapper=_probe_err_to_viol,
    )
    assert res_iso["L1"]["passed"] is True and res_iso["L2"]["passed"] is False and res_iso["L3"]["passed"] is False
    assert any(v.code == FailureCode.PRICE_SCALING_INVARIANCE_FAIL and v.subject == "L2_cost" for v in v_iso)
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH and v.subject == "probe:L3" for v in v_iso)

    # 4. Cleanroom env bounds NUMBA_NUM_THREADS=1 and keeps NUMBA_CACHE_DIR per-call inside tmp_root
    t_env = tmp_path / "env_iso"
    env_d = _build_clean_env(t_env, t_env / "h", t_env / "w", t_env / "g.json", ())
    assert env_d["NUMBA_NUM_THREADS"] == "1" and env_d["NUMBA_CACHE_DIR"] == str(t_env / "numba_cache")

    # 5. Serial (max_workers=1) vs concurrent (max_workers>1) Stage-2a cleanroom execution emits identical receipts!
    app_c = tmp_path / "app_conc"
    obs_tr, obs_ro, _ = _build_valid_bundle(app_c, use_netcdf=False)
    s2_cfg = Stage2aEvalConfig(
        origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
        obs_train_df=obs_tr, obs_rolling_df=obs_ro, probe_levers=(("L1", "unit_cost"),),
        claim_ids=("c_pol",), policy_claim_ids=("c_pol",), timeout_s=60, max_ppc_draws=4,
    )
    rcpt_par = evaluate_stage2a_bundle(app_c, s2_cfg)
    monkeypatch.setattr(_hr, "_cr_workers", lambda proxy, cap=4: 1)
    rcpt_ser = evaluate_stage2a_bundle(app_c, s2_cfg)
    assert rcpt_par.to_dict() == rcpt_ser.to_dict()
    assert rcpt_par.decision.stage2a_unlock_allowed is True and rcpt_par.probe_summary["levers"]["L1"]["passed"] is True


def test_m33a_critic_repair_unlock_denied_salvage_and_terminal_guards(tmp_path: Path) -> None:
    """M3.3a: persist denied repair receipts; retry fixable unlock_denied safely; halt on integrity/symlink breaches."""
    from v3.error_codes import fail_v
    from v3.host_cleanroom import compute_bundle_digest
    from v3.v5_workflow import V5Workflow, V5WorkflowConfig

    def _setup(base: Path) -> tuple[Path, Path, Path]:
        app_d, st_d, v_d = base / "app", base / "state", base / "vault"
        _build_valid_bundle(app_d)
        (app_d / "data_collected").mkdir(parents=True, exist_ok=True)
        (app_d / "data_collected" / "observations.csv").write_text("period,cases\n1,10\n", encoding="utf-8")
        v_d.mkdir(parents=True)
        return app_d, st_d, v_d

    def _mk_rcpt(dig: str, *, unlock: bool = True, viols: tuple[Violation, ...] = ()) -> SimpleNamespace:
        dec = SimpleNamespace(
            stage2a_unlock_allowed=unlock, verdict=StudyVerdict.SCOPED if unlock else StudyVerdict.WITHHELD,
            claim_tiers={"c1": ClaimTier.DIRECTIONAL}, blocking_violations=viols, restricting_violations=(),
            open_pivotal_findings=(), reasons=(),
        )
        return SimpleNamespace(
            manifest_ok=True, committed_digest=dig, decision=dec, violations=viols,
            posterior_summary={"all_passed": unlock, "hypotheses": {}},
            train_report={"pooled_wape": 0.08},
            rolling_report={"independent_out_of_sample": True, "n_rows": 20, "equal_group_wape": 0.12,
                            "equal_group_scaled_crps": 0.044, "coverage_95": 0.92},
            probe_summary={"ran": True, "levers": {}}, invariant_states={},
            to_dict=lambda: {"committed_digest": dig, "unlock": unlock, "n_viols": len(viols)},
        )

    def _critic(p: str, d: Path, dig: str) -> list[dict[str, Any]]:
        return [{"finding_id": "F1", "entity": "m", "check": "chk", "impact": "pivotal_magnitude",
                 "remediation": "model", "affected_claims": ["c1"], "explanation": "fix", "requested_evidence": "fix"}]

    def _closure(p: str, d: Path, dig: str) -> dict[str, Any]:
        return {"closures": [{"finding_id": "F1", "resolution": "resolved", "evidence_note": "ok"}], "new_findings": []}

    def _ho(d: Path, vd: Path, lp: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        dig = str(getattr(getattr(cfg, "stage2a_receipt", None), "committed_digest", ""))
        return SimpleNamespace(
            committed_digest=dig, holdout_looks=1, holdout_report={"pooled_wape": 0.08},
            scenarios_csv_path="", cea_summary={}, decision=_mk_rcpt(dig).decision, violations=(),
            scenarios_rows=(), scenarios_sha256="", policy_information_cutoff=None,
            to_dict=lambda: {"committed_digest": dig, "holdout_looks": 1},
        )

    def _wf_cfg(app_d: Path, st_d: Path, v_d: Path) -> V5WorkflowConfig:
        return V5WorkflowConfig(
            app_d, st_d, v_d,
            stage2a_config=Stage2aEvalConfig(origin=4, horizon=2, claim_ids=("c1",), policy_claim_ids=("c1",)),
            holdout_config=HoldoutEvalConfig(origin=4, horizon=2, scenarios=("baseline",), claim_ids=("c1",), policy_claim_ids=("c1",)),
            max_critic_repair_rounds=2, builder_family="anthropic", critic_family="openai",
        )

    # 1. Fixable unlock_denied -> persists R1 receipt, retries R2 from R1 workspace with clean data_collected
    a1, s1, v1 = _setup(tmp_path / "fixable")
    seen_r2_r1_edit: list[bool] = []
    seen_r2_clean_obs: list[bool] = []
    r_prompts: list[str] = []

    def build_fix(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag == "critic_repair_1":
            r_prompts.append(prompt)
            (work_dir / "model" / "interface.py").write_text("# v0\n# R1_FIX\n", encoding="utf-8")
            (work_dir / "data_collected" / "observations.csv").write_text("TAMPERED\n", encoding="utf-8")
        elif tag == "critic_repair_2":
            r_prompts.append(prompt)
            txt = (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
            seen_r2_r1_edit.append("# R1_FIX" in txt)
            obs_txt = (work_dir / "data_collected" / "observations.csv").read_text(encoding="utf-8")
            seen_r2_clean_obs.append(obs_txt == "period,cases\n1,10\n")
            (work_dir / "model" / "interface.py").write_text(txt + "# R2_ESS_FIX\n", encoding="utf-8")
        return {"tag": tag}

    def eval_fix(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        txt = (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
        dig = compute_bundle_digest(work_dir)
        if "# R1_FIX" in txt and "# R2_ESS_FIX" not in txt:
            return _mk_rcpt(dig, unlock=False, viols=(fail_v(FailureCode.POSTERIOR_ESS_FAIL, "h1:beta", "min_ess=120 < 300"),))
        return _mk_rcpt(dig, unlock=True)

    res1 = V5Workflow(_wf_cfg(a1, s1, v1), builder_fn=build_fix, critic_fn=_critic, critic_closure_fn=_closure,
                      stage2a_evaluator=eval_fix, holdout_evaluator=_ho).run()
    assert (s1 / "stage2a_receipt_repair_1.json").is_file()
    assert seen_r2_r1_edit == [True] and seen_r2_clean_obs == [True]
    assert "POSTERIOR_ESS_FAIL(h1:beta): min_ess=120 < 300" in r_prompts[1]
    assert "workspace starts from the rejected round" in r_prompts[1]
    assert "# R1_FIX" in (a1 / "model" / "interface.py").read_text(encoding="utf-8")
    assert "# R2_ESS_FIX" in (a1 / "model" / "interface.py").read_text(encoding="utf-8")
    assert res1.stage2a_receipt.committed_digest == compute_bundle_digest(a1)

    # 2. Integrity/seal breach (HOLDOUT_EXPOSURE_BREACH) persists receipt and terminates without Round 2
    a2, s2, v2 = _setup(tmp_path / "seal_breach")
    tags2: list[str] = []

    def build_breach(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair_"):
            tags2.append(tag)
            (work_dir / "model" / "interface.py").write_text("# v0\n# BAD\n", encoding="utf-8")
        return {"tag": tag}

    def eval_breach(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        txt = (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
        dig = compute_bundle_digest(work_dir)
        if "# BAD" in txt:
            return _mk_rcpt(dig, unlock=False, viols=(fail_v(FailureCode.HOLDOUT_EXPOSURE_BREACH, "vault", "touched vault"),))
        return _mk_rcpt(dig, unlock=True)

    V5Workflow(_wf_cfg(a2, s2, v2), builder_fn=build_breach, critic_fn=_critic, critic_closure_fn=_closure,
               stage2a_evaluator=eval_breach, holdout_evaluator=_ho).run()
    assert tags2 == ["critic_repair_1"]
    assert (s2 / "stage2a_receipt_repair_1.json").is_file()
    assert "# BAD" not in (a2 / "model" / "interface.py").read_text(encoding="utf-8")

    # 3. Symlinked critic_repair_1 root is rejected fail-closed without cloning vault files
    a3, s3, v3 = _setup(tmp_path / "symlink_r1")
    (v3 / "holdout.csv").write_text("period,cases\n2025,999999\n", encoding="utf-8")
    tags3: list[str] = []

    def build_sym(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair_"):
            tags3.append(tag)
            (work_dir / "model" / "interface.py").write_text("# v0\n# R1_SYM\n", encoding="utf-8")
        return {"tag": tag}

    def eval_sym(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        txt = (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
        dig = compute_bundle_digest(work_dir)
        if "# R1_SYM" in txt:
            shutil.rmtree(work_dir)
            work_dir.symlink_to(v3)
            return _mk_rcpt(dig, unlock=False, viols=(fail_v(FailureCode.POSTERIOR_ESS_FAIL, "h1", "ess low"),))
        return _mk_rcpt(dig, unlock=True)

    V5Workflow(_wf_cfg(a3, s3, v3), builder_fn=build_sym, critic_fn=_critic, critic_closure_fn=_closure,
               stage2a_evaluator=eval_sym, holdout_evaluator=_ho).run()
    assert tags3 == ["critic_repair_1"]
    assert not (s3 / "critic_repair_2").exists()
    wf_rcpt3 = json.loads((s3 / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_rcpt3["critic_repair"]["rounds"][1]["reason"] == "symlink_rejected_repair_workspace"

    # 4. Deleted critic_repair_1 falls back to incumbent with truthful prompt; reap_quiesced=False terminates
    a4, s4, v4 = _setup(tmp_path / "deleted_r1")
    prompts4: list[str] = []

    def build_del(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair_"):
            prompts4.append(prompt)
            (work_dir / "model" / "interface.py").write_text("# v0\n# R1_DEL\n", encoding="utf-8")
            if tag == "critic_repair_2":
                return {"tag": tag, "reap_quiesced": False}
        return {"tag": tag}

    def eval_del(work_dir: Path, cfg: Any, *, policy: Any = None) -> SimpleNamespace:
        txt = (work_dir / "model" / "interface.py").read_text(encoding="utf-8")
        dig = compute_bundle_digest(work_dir)
        if "# R1_DEL" in txt:
            shutil.rmtree(work_dir)
            return _mk_rcpt(dig, unlock=False, viols=(fail_v(FailureCode.POSTERIOR_ESS_FAIL, "h1", "ess low"),))
        return _mk_rcpt(dig, unlock=True)

    V5Workflow(_wf_cfg(a4, s4, v4), builder_fn=build_del, critic_fn=_critic, critic_closure_fn=_closure,
               stage2a_evaluator=eval_del, holdout_evaluator=_ho).run()
    assert len(prompts4) == 2 and "workspace starts from the incumbent" in prompts4[1]
    wf_rcpt4 = json.loads((s4 / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_rcpt4["critic_repair"]["unterminated"] is True

    # 5. Direct unlock_denial_info check on real decide() receipts: all terminal codes, mixed blockers, truncation
    from v3.lib.sprint_coordinator import unlock_denial_info

    ev = ExperimentEvidence(
        ("c1",), ("c1",), "sha256:test", True,
        invariant_states={c: CheckState.PASS for c in DEFAULT_REQUIRED_INVARIANTS},
    )
    for code in (
        FailureCode.HOLDOUT_EXPOSURE_BREACH, FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL,
        FailureCode.FROZEN_INTEGRITY_VIOLATION, FailureCode.PERMUTED_OR_SHUFFLED_DRAWS,
        FailureCode.SELF_DECLARED_NOT_READY,
    ):
        dec_m = decide(PolicyThresholds(), ev, [fail_v(FailureCode.POSTERIOR_ESS_FAIL, "h1", "x"), fail_v(code, "s", "d" * 300)])
        reason_m, retryable_m = unlock_denial_info(SimpleNamespace(decision=dec_m))
        assert retryable_m is False and code.value in reason_m and len(reason_m) < 400
    dec_ok_retry = decide(PolicyThresholds(), ev, [fail_v(FailureCode.POSTERIOR_ESS_FAIL, "h1", "ess=" + "9" * 300)])
    reason_r, retryable_r = unlock_denial_info(SimpleNamespace(decision=dec_ok_retry))
    assert retryable_r is True and "POSTERIOR_ESS_FAIL(h1):" in reason_r and len(reason_r) < 260


def test_m33a_self_audit_multi_lever_distinct_prices() -> None:
    """M3.3a: self_audit_model scopes half_lever_cost_parity to config.lever_id and matches host split-cost parity."""
    from v3.eval_protocol import ProbeConfig
    from v3.host_data import HostData
    from v3.lib.quickstart import self_audit_model

    man = ManifestV2.from_dict({
        "schema_version": 2,
        "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "output/h1.nc", "inference_kind": "mcmc"}],
        "engine": {"kind": "deterministic_ode", "discretization": "adaptive_ode", "probe_replicates": 2},
        "targets": [
            {"target_id": "cases", "kind": "observable", "health_direction": "burden", "unit": "cases"},
            {"target_id": "L1_billed", "kind": "resource_flow", "lever_id": "L1", "flow_role": "billed"},
            {"target_id": "L1_cost_a", "kind": "cost_flow", "lever_id": "L1", "perspective": "health_system",
             "cost_basis": "gross_undiscounted"},
            {"target_id": "L1_cost_b", "kind": "cost_flow", "lever_id": "L1", "perspective": "health_system",
             "cost_basis": "gross_undiscounted"},
            {"target_id": "L2_billed", "kind": "resource_flow", "lever_id": "L2", "flow_role": "billed"},
            {"target_id": "L2_cost", "kind": "cost_flow", "lever_id": "L2", "perspective": "health_system",
             "cost_basis": "gross_undiscounted"},
        ],
        "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.1, "upper": 5.0}],
        "contract_levers": ["L1", "L2"],
    })

    class _TwoLeverModel:
        def __init__(self, *, corrupt_l1: bool = False):
            self.corrupt_l1 = corrupt_l1

        def forecast_batch(self, draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
            ls = (overrides.lever_scale or {}) if overrides else {}
            es = (overrides.effect_scale or {}) if overrides else {}
            pm = (overrides.unit_price_mult or {}) if overrides else {}
            rows = []
            for did in range(len(draws)):
                for sc in scenarios:
                    for seed in seeds:
                        for step in range(1, int(horizon) + 1):
                            act = sc != "baseline"
                            eff = (
                                0.15 * ls.get("L1", 1.0) * es.get("L1", 1.0)
                                + 0.10 * ls.get("L2", 1.0) * es.get("L2", 1.0)
                            ) if act else 0.0
                            q1 = 10.0 * ls.get("L1", 1.0) if act else 0.0
                            q2 = 20.0 * ls.get("L2", 1.0) if act else 0.0
                            c1_mult = 1.5 if (self.corrupt_l1 and ls.get("L1") == 0.5) else 1.0
                            c1_tot = q1 * 5.0 * pm.get("L1", 1.0) * c1_mult
                            rows.append({
                                "scenario": sc, "draw_id": did, "seed": int(seed), "period": int(origin) + step,
                                "cases": 100.0 * (1.0 - eff),
                                "L1_billed": q1, "L1_cost_a": 0.6 * c1_tot, "L1_cost_b": 0.4 * c1_tot,
                                "L2_billed": q2, "L2_cost": q2 * 17.0 * pm.get("L2", 1.0),
                            })
            return pd.DataFrame(rows)

    cfg = ProbeConfig(4, 2, "baseline", "arm_a", "L1", 5.0, lever_ids=("L1", "L2"))
    draws = pd.DataFrame({"beta": [1.0, 1.2]})
    hd = HostData(pd.DataFrame({"period": [1]}))
    ok = self_audit_model(_TwoLeverModel(corrupt_l1=False), man, draws, hd, config=cfg)
    assert ok["ok"] is True and ok["extra_checks"]["intermediate_lever_scale"] == "PASS"
    bad = self_audit_model(_TwoLeverModel(corrupt_l1=True), man, draws, hd, config=cfg)
    assert bad["ok"] is False and bad["extra_checks"]["intermediate_lever_scale"] == "FAIL"
    assert any(v["subject"] == "self_audit:half_lever_cost_parity:L1_cost_a+L1_cost_b" for v in bad["violations"])


def test_m33a_stage1_host_only_auxiliary_provenance_and_calibration_keys(tmp_path: Path) -> None:
    """M3.3a: Stage-1 auxiliary stays host-only with receipt hash & #597 scan; calibration keys survive JSON export."""
    from v3.host_ledger import hash_bytes
    from v3.lib.dmb_format import build_calibration_json, dump_json_strict
    from v3.schema import SchemaError
    from v3.v5_stage1 import seal_stage1_acquisition

    def _stage_base(root: Path, *, aux_citation: str = "Aux survey ref", aux_file_ref: str = "auxiliary/u5_prev.csv",
                    create_aux: bool = True, symlink_aux: bool = False) -> Path:
        dc = root / "data_collected"
        (dc / "drivers").mkdir(parents=True)
        (dc / "auxiliary").mkdir(parents=True)
        obs = pd.DataFrame({
            "period": list(range(2016, 2026)),
            "cases": [100 + i * 7 if i < 9 else 918273 for i in range(10)],
        })
        obs.to_csv(dc / "observations.csv", index=False)
        drv = pd.DataFrame({"period": list(range(2016, 2026)), "cov": [0.5 + 0.01 * i for i in range(10)]})
        drv.to_csv(dc / "drivers" / "cov.csv", index=False)
        (dc / "literature_evidence.csv").write_text(
            "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
            "eff,0.5,0.3,0.7,ratio,all,cases,1y,https://example.org/p1\n", encoding="utf-8",
        )
        if create_aux:
            aux_p = dc / "auxiliary" / "u5_prev.csv"
            if symlink_aux:
                ext = root / "ext.csv"
                ext.write_text("period,v\n2025,918273\n", encoding="utf-8")
                aux_p.symlink_to(ext)
            else:
                aux_p.write_text("period,v\n2025,918273\n", encoding="utf-8")
        (dc / "sources.json").write_text(json.dumps({"sources": [
            {"url": "https://example.org/obs", "citation": "Obs", "file": "observations.csv", "vintage_year": 2025},
            {"url": "https://example.org/drv", "citation": "Drv", "file": "drivers/cov.csv", "vintage_year": 2025},
            {"url": "https://example.org/aux", "citation": aux_citation, "file": aux_file_ref, "vintage_year": 2025},
        ]}), encoding="utf-8")
        (dc / "study_proposal.yaml").write_text(
            "targets: [cases]\nscenarios: [baseline, arm_a]\nbaseline_scenario: baseline\n"
            "claim_ids: [c1]\npolicy_claim_ids: [c1]\nholdout_periods: 2\nrolling_periods: 1\n", encoding="utf-8",
        )
        return root

    # 1. Valid flat auxiliary CSV: seals cleanly, bytes never enter app/data_collected, hash+index logged in receipt
    stg1 = _stage_base(tmp_path / "ok_stg")
    app1, st1, v1 = tmp_path / "ok_app", tmp_path / "ok_st", tmp_path / "ok_v"
    seal_stage1_acquisition(stg1, app1, st1, v1, require_evidence=True)
    assert not (app1 / "data_collected" / "auxiliary").exists()
    assert "918273" not in (app1 / "data_collected" / "sources.json").read_text(encoding="utf-8")
    rcpt = json.loads((st1 / "stage1_seal_receipt.json").read_text(encoding="utf-8"))
    assert rcpt["host_only_auxiliary_files"] == [{
        "file": "auxiliary/u5_prev.csv",
        "sha256": hash_bytes(b"period,v\n2025,918273\n"),
        "source_index": 2,
    }]

    # 2. Sentinel holdout value in auxiliary citation still fails #597 leak scan
    stg2 = _stage_base(tmp_path / "leak_stg", aux_citation="Peak value was 918273 in 2025")
    with pytest.raises(SchemaError, match="leak|holdout"):
        seal_stage1_acquisition(stg2, tmp_path / "leak_app", tmp_path / "leak_st", tmp_path / "leak_v", require_evidence=True)

    # 3. Missing, traversal, nested, or symlinked auxiliary file fails closed
    for tag, kw in (
        ("missing", {"create_aux": False}),
        ("nested", {"aux_file_ref": "auxiliary/sub/u5_prev.csv"}),
        ("trav", {"aux_file_ref": "auxiliary/../observations.csv"}),
        ("symlink", {"symlink_aux": True}),
    ):
        stg_b = _stage_base(tmp_path / f"bad_{tag}", **kw)
        with pytest.raises(SchemaError):
            seal_stage1_acquisition(stg_b, tmp_path / f"app_{tag}", tmp_path / f"st_{tag}", tmp_path / f"v_{tag}", require_evidence=True)

    # 4. Calibration JSON after dump_json_strict round-trip: exact {metric}_{period} keys, no mean_*
    cal = json.loads(dump_json_strict(build_calibration_json(
        {"train_report": {"fit_rows": [
            {"period": 2000, "stratum": "national", "metric": "cov_pct", "observed": 0.0, "modeled": 0.006},
            {"period": 2018, "stratum": "national", "metric": "cov_pct", "observed": 72.0, "modeled": 71.0},
        ]}},
        {"holdout_report": {"fit_rows": [
            {"period": 2024, "stratum": "national", "metric": "cov_pct", "observed": 81.0, "modeled": 83.4},
        ]}},
        {}, published=True,
    )))
    eb = cal["empirical_benchmarks"]
    assert set(eb.keys()) == {"cov_pct_2000", "cov_pct_2018", "cov_pct_2024"}
    assert eb["cov_pct_2024"]["modeled"] == pytest.approx(83.4)
    assert "mean_cov_pct" not in eb

    # 5. Mixed blank + named stratum stays collision-free multi-stratum format
    cal_mix = json.loads(dump_json_strict(build_calibration_json(
        {"train_report": {"fit_rows": [
            {"period": 2024, "stratum": "", "metric": "cov_pct", "observed": 80.0, "modeled": 79.0},
            {"period": 2024, "stratum": "north", "metric": "cov_pct", "observed": 85.0, "modeled": 84.0},
        ]}},
        None, {}, published=False,
    )))
    assert set(cal_mix["empirical_benchmarks"].keys()) == {"2024|cov_pct", "2024|north|cov_pct"}


def test_m33b_estimand_window_validation_and_real_seams(tmp_path: Path) -> None:
    """M3.3b: v5_spec -> Stage2aEvalConfig -> evaluate_stage2a_bundle window gate, step_period, and prompt budget."""
    from v3.host_cea import validate_estimand_windows
    from v3.host_data import infer_pre_period, parse_iso_calendar_span, step_period
    from v3.prompts.v5_templates import V5_STAGE2A_BUILD_PROMPT
    from v3.schema import EstimandSpec, ManifestV2, SchemaError
    from v3.v5_spec import load_v5_study_bundle

    # 1. Unified step_period / infer_pre_period / parse_iso_calendar_span across all granularities & boundaries
    assert step_period(2023, 1) == 2024 and step_period(2023, -1) == 2022 and step_period(-2, 1) == -1
    assert step_period("2022", 1) == "2023" and step_period("1000", -1) == "0999" and step_period("0099", 1) == "0100"
    assert step_period("2022-12", 1) == "2023-01" and step_period("0099-01", 1) == "0099-02"
    assert step_period("2024-02-28", 1) == "2024-02-29" and step_period("0099-01-01", 1) == "0099-01-02"
    assert step_period("2020-W53", 1) == "2021-W01" and step_period("2021-W01", -1) == "2020-W53"
    assert step_period(pd.Period("2022Q4", "Q"), 1) == pd.Period("2023Q1", "Q")
    assert step_period(2022.5, 1) is None and infer_pre_period([2022.5, 2023.0]) == pytest.approx(2022.0)
    assert infer_pre_period([pd.Timestamp("2022-01-02"), pd.Timestamp("2022-01-04")]) == pd.Timestamp("2021-12-31")
    for bad_iso in ("2024-02-30", "2023-W53", "2022-1"):
        with pytest.raises(SchemaError):
            parse_iso_calendar_span(bad_iso)
    with pytest.raises(SchemaError):
        step_period("0001-01-01", -1)
    with pytest.raises(SchemaError, match="EstimandSpec\\(bad_ctx\\)\\.period_start"):
        EstimandSpec("bad_ctx", "cases", "arm_a", period_start="2022-1")

    # 2. Direct validate_estimand_windows & estimand_horizon matrix
    def _mk_man(ests: tuple[EstimandSpec, ...], trials: tuple[dict[str, Any], ...] = ()) -> ManifestV2:
        return ManifestV2.from_dict({
            "schema_version": 2,
            "active_hypotheses": [{"id": "h1", "weight": 1.0, "posterior_path": "output/h1.nc", "inference_kind": "mcmc"}],
            "engine": {"kind": "deterministic_ode", "discretization": "adaptive_ode", "probe_replicates": 2},
            "targets": [{"target_id": "cases", "kind": "observable", "health_direction": "burden", "aggregation": "sum"}],
            "parameters": [{"name": "beta", "role": "calibrated", "lower": 0.1, "upper": 5.0}],
            "estimands": [e.to_dict() for e in ests],
            "trials": list(trials),
        })

    man_mix = _mk_man(
        (
            EstimandSpec("e_straddle", "cases", "arm_a", period_start="2022-01", period_end="2024-12"),
            EstimandSpec("e_open_end_bad", "cases", "arm_a", period_start="2022-12", period_end=None),
            EstimandSpec("e_kind_bad", "cases", "arm_a", period_start=2023, period_end=2025),
            EstimandSpec("e_retro", "cases", "arm_a", period_start="2022-01", period_end="2022-12"),
            EstimandSpec("e_prosp_ok", "cases", "arm_a", period_start="2023-01", period_end="2026-12"),
            EstimandSpec("e_open_start_ok", "cases", "arm_a", period_start=None, period_end="2026-12"),
            EstimandSpec("e_open_both_ok", "cases", "arm_a", period_start=None, period_end=None),
        ),
        trials=({
            "trial_id": "t_vis", "estimand_id": "e_straddle", "is_heldout": False,
            "observed_ci_low": 0.5, "observed_point": 1.0, "observed_ci_high": 1.5, "source_ref": "https://example.org/t",
        },),
    )
    viols_m, retro_m = validate_estimand_windows(man_mix, "2022-12")
    by_subj = {v.subject: v for v in viols_m}
    assert set(by_subj) == {"estimand:e_straddle", "estimand:e_open_end_bad", "estimand:e_kind_bad"}
    assert "'2023-01'" in by_subj["estimand:e_straddle"].detail and "TrialSpec" in by_subj["estimand:e_straddle"].detail
    assert "'2023-01'" in by_subj["estimand:e_kind_bad"].detail
    assert retro_m == ("e_retro",)

    # Fractional bounds on integer origin block; open-ended late start extends estimand_horizon; bad origin fails closed
    man_int = _mk_man((
        EstimandSpec("e_frac_start", "cases", "arm_a", period_start=6.5, period_end=8),
        EstimandSpec("e_frac_end", "cases", "arm_a", period_start=7, period_end=8.5),
        EstimandSpec("e_late_open", "cases", "arm_a", period_start=10, period_end=None),
    ))
    viols_i, _ = validate_estimand_windows(man_int, 6)
    assert {v.subject for v in viols_i} == {"estimand:e_frac_start", "estimand:e_frac_end"}
    assert estimand_horizon(man_int, 6, min_horizon=2) == 4
    viols_bad_o, _ = validate_estimand_windows(man_int, "not-a-period")
    assert len(viols_bad_o) == 1 and viols_bad_o[0].subject == "stage2a:holdout_origin"

    # Float holdout_origin uses "> 2022.5" hint cleanly
    viols_f, retro_f = validate_estimand_windows(
        _mk_man((
            EstimandSpec("ef_bad", "cases", "arm_a", period_start=2022.5, period_end=2024.0),
            EstimandSpec("ef_retro", "cases", "arm_a", period_start=2020.0, period_end=2022.5),
        )),
        2022.5,
    )
    assert len(viols_f) == 1 and "> 2022.5" in viols_f[0].detail and retro_f == ("ef_retro",)

    # 3. Real seam: load_v5_study_bundle -> Stage2aEvalConfig.holdout_origin -> evaluate_stage2a_bundle
    app_d, st_d, v_d = tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    v_d.mkdir(parents=True)
    obs_tr, obs_ro, obs_ho = _build_valid_bundle(app_d, use_netcdf=False)
    tr_p, ro_p, ho_p = st_d / "obs_train.csv", st_d / "obs_roll.csv", v_d / "holdout.csv"
    st_d.mkdir(parents=True)
    obs_tr.to_csv(tr_p, index=False)
    obs_ro.to_csv(ro_p, index=False)
    obs_ho.to_csv(ho_p, index=False)
    spec_p = st_d / "v5_spec.yaml"
    spec_p.write_text(yaml.safe_dump({
        "origin": 4, "horizon": 3, "holdout_origin": 6, "holdout_horizon": 2,
        "obs_train_csv": str(tr_p), "obs_rolling_csv": str(ro_p), "obs_holdout_csv": str(ho_p),
        "baseline_scenario": "baseline", "active_scenario": "arm_a", "scenarios": ["baseline", "arm_a"],
        "probe_levers": [["L1", "unit_cost"]], "claim_ids": ["c_pol"], "policy_claim_ids": ["c_pol"],
        "max_ppc_draws": 4,
    }), encoding="utf-8")
    bundle = load_v5_study_bundle(spec_p, app_dir=app_d, state_dir=st_d)
    assert bundle.stage2a_config.holdout_origin == 6

    man_p = app_d / "output" / "manifest.yaml"
    man_doc = yaml.safe_load(man_p.read_text(encoding="utf-8"))
    obs_tid = next(t["target_id"] for t in man_doc["targets"] if t["kind"] == "observable")
    # 3a. Straddling window (period_start=5 <= holdout_origin=6 < period_end=8) blocks Stage-2a unlock
    man_doc["estimands"] = [
        {"estimand_id": "est_strad", "target_id": obs_tid, "scenario": "arm_a", "reducer": "mean", "period_start": 5, "period_end": 8}
    ]
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    rcpt_blk = evaluate_stage2a_bundle(app_d, bundle.stage2a_config)
    assert rcpt_blk.decision.stage2a_unlock_allowed is False
    assert any(
        v.code == FailureCode.SCHEMA_VALIDATION_ERROR and v.subject == "estimand:est_strad" and "7" in v.detail
        for v in rcpt_blk.decision.blocking_violations
    )

    # 3b. Strictly retrospective (5..6) + valid prospective (7..8) unlocks Stage-2a & tags retro non-blocking
    man_doc["estimands"] = [
        {"estimand_id": "est_retro", "target_id": obs_tid, "scenario": "arm_a", "reducer": "mean", "period_start": 5, "period_end": 6},
        {"estimand_id": "est_ok", "target_id": obs_tid, "scenario": "arm_a", "reducer": "mean", "period_start": 7, "period_end": 8},
    ]
    man_p.write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    rcpt_ok = evaluate_stage2a_bundle(app_d, bundle.stage2a_config)
    assert rcpt_ok.decision.stage2a_unlock_allowed is True
    assert rcpt_ok.probe_summary.get("retrospective_window_unsupported") == ["est_retro"]

    # 4. Prompt wording & <= 5,000 B file budget
    assert "health_direction: burden|benefit" in V5_STAGE2A_BUILD_PROMPT
    assert "aggregation: sum" in V5_STAGE2A_BUILD_PROMPT
    assert len((REPO_ROOT / "v3" / "prompts" / "v5_templates.py").read_bytes()) <= 5000
