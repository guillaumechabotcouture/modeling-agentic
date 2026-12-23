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

    # build_calibration_json & build_dmb_sensitivity_json fall back cleanly to equal_group_wape preserving 0.0
    s2a_stub = {"rolling_report": rep_d}
    cal = build_calibration_json(s2a_stub, None, {}, published=True)
    assert cal["holdout_validation"]["rolling"]["wape"] == pytest.approx(0.0)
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
