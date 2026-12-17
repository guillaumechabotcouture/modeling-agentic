#!/usr/bin/env python3
"""Unit and adversarial tests for v4.5.3 Wave-4 TB review fixes (Issues #536-#540):
- #536 [P0]: Stale calibration.json vs posterior_diagnostics.json convergence cross-check,
             stopped_reason=max_wall_s fail-closed below floors, and posterior_draws_sha256 binding.
- #537 [P0]: Benign holdout_eval.json metadata (zero_refit, holdout_looks, seal_status, single_look,
             parameters_frozen, refit_count=0) + idempotent verify_full + exact offending-key attribution.
- #538 [P0]: Detached/setsid child process reaping on stage timeout & pre-unlock quiesce.
- #539 [P1]: Clean-room & coupling-probe sandbox stages frozen sibling JSON/YAML configs (blocking .pkl/.npz)
             and warns when reproduce.py duplicates frozen engine.py::v3_coupling_probe().
- #540 [P1]: superseded_fits skip (fail-closed if zero active ESS), post-stage4b_sync_fix claim_review
             reconciliation, quarantine governance_appendix.md on blocked Stage 5, nested H1/H2
             identifiability aggregation + burnin_ok boolean, and Stage-2a macOS sched_getaffinity guard.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import v3  # noqa: E402
from tests.test_v3_verifier import _write_valid_workspace  # noqa: E402
from tests.test_v443_freeze_lever_audit import _make_sealed_workspace  # noqa: E402
from v3 import holdout_seal, verifier  # noqa: E402
from v3._verifier.common import classify_hard_failure_code  # noqa: E402
from v3.adapters._proc import (  # noqa: E402
    _collect_descendant_pids,
    _find_pids_with_env_tokens,
    reap_tagged_processes,
    reap_tagged_processes_detailed,
    stream_popen,
)
from v3.lib.calib import compute_posterior_draws_sha256, write_posterior_diagnostics  # noqa: E402
from v3.orchestrator import V3Config, V3Orchestrator, _RunContext  # noqa: E402


# ---------------------------------------------------------------------------
# Issue #536 [P0]: Stale calibration.json vs posterior_diagnostics.json & SHA-256 binding
# ---------------------------------------------------------------------------

def test_issue_536_stale_calibration_bypass_caught_in_cal_and_full(tmp_path: Path) -> None:
    ws = tmp_path / "ws_536_stale"
    _write_valid_workspace(ws)
    # Stale v2.5 calibration.json reports passing convergence (Rhat=1.13, ESS=709)
    cal = json.loads((ws / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal["ess"] = 709.1
    cal["rhat_max"] = 1.1319
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    # Actual v2.6 posterior_diagnostics.json holds unconverged draws with stopped_reason=max_wall_s
    pd_doc = {
        "schema": 1,
        "hypotheses": {
            "H1b": {"label": "H1b", "ess": 392.33, "rhat_max": 1.7436, "stopped_reason": "max_wall_s", "degenerate": False},
            "H1a": {"label": "H1a", "ess": 283.98, "rhat_max": 1.7836, "stopped_reason": "max_wall_s", "degenerate": False},
            "H2": {"label": "H2", "ess": 251.16, "rhat_max": 1.5814, "stopped_reason": "max_wall_s", "degenerate": False},
            "Fold_2019": {"label": "Fold_2019", "ess": 12.0, "rhat_max": 3.94, "stopped_reason": "max_wall_s", "degenerate": False},
        },
    }
    (ws / "output" / "posterior_diagnostics.json").write_text(json.dumps(pd_doc, indent=2), encoding="utf-8")

    for stg in ("cal", "full"):
        hard, warn, met = [], [], {}
        verifier.check_calibration_and_holdout(ws, hard, warn, met, stage=stg, is_deep=True)
        codes = {classify_hard_failure_code(h) for h in hard}
        assert "STALE_CALIBRATION_MISMATCH" in codes, (stg, hard)
        assert "CONV_RHAT" in codes, (stg, hard)
        assert "CONV_WALL_STOP" in codes, (stg, hard)
        assert met.get("posterior_rhat", 0.0) >= 1.78
        assert met.get("posterior_ess", 9999.0) <= 252.0


def test_issue_536_posterior_draws_sha256_binding_and_rhat_inf(tmp_path: Path) -> None:
    ws = tmp_path / "ws_536_hash"
    _write_valid_workspace(ws)
    draws_p = ws / "output" / "posterior_draws_H1.csv"
    draws_p.write_text("draw,beta\n0,0.41\n1,0.43\n", encoding="utf-8")

    hashes = compute_posterior_draws_sha256(ws / "output")
    assert "posterior_draws_H1.csv" in hashes

    cal = json.loads((ws / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal["posterior_draws_sha256"] = hashes
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    write_posterior_diagnostics(
        ws / "output" / "posterior_diagnostics.json",
        {"label": "H1", "ess": 820.0, "rhat_max": 1.012, "stopped_reason": "converged", "degenerate": False},
        label="H1",
        draws_path=draws_p,
    )

    # Matching hashes + converged sidecar -> PASSES
    hard_ok, warn_ok, met_ok = [], [], {}
    verifier.check_calibration_and_holdout(ws, hard_ok, warn_ok, met_ok, stage="full", is_deep=True)
    assert not hard_ok, hard_ok
    assert met_ok.get("posterior_draws_sha256_verified") is True

    # Mutate posterior_draws_H1.csv without updating calibration.json -> STALE_CALIBRATION_MISMATCH
    draws_p.write_text("draw,beta\n0,0.99\n1,1.01\n", encoding="utf-8")
    hard_bad, _, _ = [], [], {}
    verifier.check_calibration_and_holdout(ws, hard_bad, [], {}, stage="full", is_deep=True)
    assert "STALE_CALIBRATION_MISMATCH" in {classify_hard_failure_code(h) for h in hard_bad}, hard_bad

    # Restore matching draws, test rhat_max_inf=True catches frozen chains even if rhat_max is 999.0 or None
    draws_p.write_text("draw,beta\n0,0.41\n1,0.43\n", encoding="utf-8")
    write_posterior_diagnostics(
        ws / "output" / "posterior_diagnostics.json",
        {"label": "H1", "ess": 820.0, "rhat_max": None, "rhat_max_inf": True, "stopped_reason": "converged", "degenerate": False},
        label="H1",
        draws_path=draws_p,
    )
    hard_inf: list[str] = []
    verifier.check_calibration_and_holdout(ws, hard_inf, [], {}, stage="full", is_deep=True)
    codes_inf = {classify_hard_failure_code(h) for h in hard_inf}
    assert "STALE_CALIBRATION_MISMATCH" in codes_inf and "CONV_RHAT" in codes_inf, hard_inf


# ---------------------------------------------------------------------------
# Issue #537 [P0]: holdout_eval.json zero_refit / seal metadata & idempotence
# ---------------------------------------------------------------------------

def test_issue_537_holdout_eval_zero_refit_and_seal_metadata_idempotent(tmp_path: Path) -> None:
    mgr = _make_sealed_workspace(tmp_path / "ws_537_benign")
    ho_p = tmp_path / "ws_537_benign" / "output" / "holdout_eval.json"
    ho_payload = {
        "zero_refit": True,
        "stage2b_no_refit": True,
        "refit_free": True,
        "parameters_frozen": True,
        "parameters_unchanged": True,
        "refit_count": 0,
        "n_refits": 0,
        "holdout_looks": 1,
        "seal_status": "unlocked",
        "single_look": True,
        "single_look_enforced": True,
        "wape": 0.082,
    }
    ho_p.write_text(json.dumps(ho_payload, indent=2), encoding="utf-8")

    hard_hits, schema_hits = holdout_seal._scan_post_unlock_payload(ho_payload)
    assert hard_hits == [] and schema_hits == []

    # Repeated verify_full / record_post_unlock_evaluation calls MUST remain idempotent at holdout_looks==1
    for i in range(3):
        integ = mgr.verify_frozen_integrity()
        assert integ["ok"] is True and integ["core_ok"] is True, (i, integ)
        led = mgr.record_post_unlock_evaluation(label=f"verify_full_{i}")
        assert led["holdout_looks"] == 1, (i, led)


def test_issue_537_adversarial_zero_refit_false_and_key_attribution(tmp_path: Path) -> None:
    bad_cases = [
        ({"zero_refit": False}, "zero_refit"),
        ({"single_look": False}, "single_look"),
        ({"parameters_frozen": False}, "parameters_frozen"),
        ({"refit_count": 1}, "refit_count"),
        ({"refit_count": True}, "refit_count"),
        ({"seal_status": {"refit": True}}, "seal_status"),
    ]
    for idx, (payload, expected_key) in enumerate(bad_cases):
        mgr = _make_sealed_workspace(tmp_path / f"ws_537_adv_{idx}")
        (tmp_path / f"ws_537_adv_{idx}" / "output" / "holdout_eval.json").write_text(
            json.dumps(payload), encoding="utf-8",
        )
        integ = mgr.verify_frozen_integrity()
        assert integ["ok"] is False and integ["core_ok"] is False, (idx, payload, integ)
        assert any(expected_key in d for d in integ["changed_details"]), (expected_key, integ["changed_details"])
        led = mgr.record_post_unlock_evaluation(label=f"adv_{idx}")
        assert led["holdout_looks"] == 2, (idx, led)


# ---------------------------------------------------------------------------
# Issue #538 [P0]: Detached/setsid orphan child reaped on timeout & pre-unlock
# ---------------------------------------------------------------------------

def test_issue_538_timed_out_stage_kills_detached_setsid_grandchild(tmp_path: Path) -> None:
    marker_pkl = tmp_path / "output" / "_work" / "orphan_fold_2019.pkl"
    marker_pkl.parent.mkdir(parents=True, exist_ok=True)
    pid_file = tmp_path / "grandchild.pid"

    # Parent spawns a detached setsid() grandchild (different PGID!) that sleeps 1.5s then writes a pickle
    gc_code = f"import pathlib, time; time.sleep(1.5); pathlib.Path({str(marker_pkl)!r}).write_bytes(b'orphan')"
    parent_script = (
        "import os, pathlib, subprocess, sys, time\n"
        f"gc_code = {gc_code!r}\n"
        "p = subprocess.Popen([sys.executable, '-c', gc_code], start_new_session=True)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "time.sleep(10)\n"
    )
    rc, _, timed_out = stream_popen(
        [sys.executable, "-c", parent_script],
        cwd=str(tmp_path),
        env=dict(os.environ),
        log_path=tmp_path / "stage.log",
        timeout_s=0.6,
    )
    assert timed_out is True and rc != 0
    assert pid_file.is_file(), "grandchild did not launch before parent timeout"
    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Wait past the 1.5s sleep to prove the detached grandchild was killed and NEVER wrote the pickle
    time.sleep(1.7)
    assert not marker_pkl.exists(), f"Detached grandchild pid={gc_pid} survived timeout and wrote {marker_pkl}!"


def test_issue_538_reap_tagged_processes_kills_straggler(tmp_path: Path) -> None:
    tok = f"v3run_test_{os.getpid()}_{time.time_ns()}"
    env = dict(os.environ)
    env["_V3_RUN_PROC_TOKEN"] = tok
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=str(tmp_path),
        env=env,
        start_new_session=True,
    )
    try:
        time.sleep(0.15)
        assert proc.poll() is None
        reaped = reap_tagged_processes((tok,), grace_s=1.0)
        assert proc.pid in reaped, (proc.pid, reaped)
        proc.wait(timeout=3.0)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# Issue #539 [P1]: Coupling-probe sandbox stages frozen sibling JSON/YAML
# ---------------------------------------------------------------------------

def test_issue_539_frozen_sibling_json_staged_in_cal_and_full_probe(tmp_path: Path) -> None:
    ws = tmp_path / "ws_539_sibling"
    _write_valid_workspace(ws)
    # Write a frozen sibling JSON payload AND a forbidden .pkl cache inside model/
    (ws / "model" / "central_theta_frozen.json").write_text(
        json.dumps({
            "train": {
                "cases|national|2015": 102.0,
                "cases|national|2016": 118.0,
                "cases|national|2017": 148.0,
                "cases|national|2018": 142.0,
                "cases|national|2019": 158.0,
            }
        }),
        encoding="utf-8",
    )
    (ws / "model" / "sneaky_cache.pkl").write_bytes(b"not-allowed-in-cleanroom")

    # Frozen engine.py loads sibling JSON fail-closed (raises FileNotFoundError if omitted!)
    # and asserts sneaky_cache.pkl was NOT copied into the cleanroom sandbox.
    (ws / "model" / "engine.py").write_text(
        "import json, pathlib\n"
        "def v3_coupling_probe(data_dir=None):\n"
        "    here = pathlib.Path(__file__).resolve().parent\n"
        "    assert not (here / 'sneaky_cache.pkl').exists(), 'forbidden .pkl leaked into sandbox'\n"
        "    cfg_p = here / 'central_theta_frozen.json'\n"
        "    if not cfg_p.is_file():\n"
        "        raise FileNotFoundError(f'missing frozen sibling: {cfg_p}')\n"
        "    cfg = json.loads(cfg_p.read_text(encoding='utf-8'))\n"
        "    return {\n"
        "        'same_engine_verified': True,\n"
        "        'historical_intervention_present': False,\n"
        "        'expected_effect_within_window': False,\n"
        "        'max_rel_diff_zero_vs_observed': 0.0,\n"
        "        'counterfactual_direction_ok': True,\n"
        "        'zero_ve_max_rel_diff': 0.0,\n"
        "        'status_quo_train_modeled': cfg['train'],\n"
        "    }\n",
        encoding="utf-8",
    )
    # Also add a duplicate v3_coupling_probe in reproduce.py to verify precedence warning
    repro_src = (ws / "model" / "reproduce.py").read_text(encoding="utf-8")
    (ws / "model" / "reproduce.py").write_text(
        repro_src + "\ndef v3_coupling_probe(data_dir=None):\n    return {'same_engine_verified': False}\n",
        encoding="utf-8",
    )

    # Pre-unlock Stage 2a frozen probe MUST stage central_theta_frozen.json and PASS
    hard_cal, warn_cal, met_cal = [], [], {}
    verifier.check_pre_unlock_frozen_probe(ws, hard_cal, warn_cal, met_cal)
    assert not hard_cal, hard_cal

    # Stage 3 full clean-room repro + coupling probe MUST stage central_theta_frozen.json, PASS, and warn on duplicate probe
    hard_full, warn_full, met_full = [], [], {}
    verifier.check_offline_reproduction(ws, hard_full, warn_full, met_full)
    assert not hard_full, hard_full
    assert met_full.get("repro_cleanroom_frozen_siblings", 0) >= 1
    assert met_full.get("host_coupling_probe_file") == "engine.py"
    assert any("duplicate v3_coupling_probe()" in w for w in warn_full), warn_full


# ---------------------------------------------------------------------------
# Issue #540 [P1]: 5 verification & reporting hygiene fixes
# ---------------------------------------------------------------------------

def test_issue_540_superseded_fits_skipped_but_empty_active_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws_540_sup"
    _write_valid_workspace(ws)
    cal = json.loads((ws / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal["ess"] = 2144.0
    cal["rhat_max"] = 1.019
    cal["repair_round4"] = {
        "superseded_fits": {
            "fits_round2_superseded": {
                "H1_2019": {"ess": 107.92, "rhat_max": 3.1059},
            }
        }
    }
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    hard, warn, met = [], [], {}
    verifier.check_calibration_and_holdout(ws, hard, warn, met, stage="cal", is_deep=True)
    assert not hard, hard
    assert met.get("posterior_ess") == 2144.0

    # Fail-closed check: hiding ALL ESS under superseded_fits with zero active ESS MUST still hard-fail!
    cal_bad = {
        "identifiability": cal["identifiability"],
        "superseded_fits": {"H1": {"ess": 1200.0, "rhat_max": 1.01}},
    }
    (ws / "output" / "calibration.json").write_text(json.dumps(cal_bad, indent=2), encoding="utf-8")
    hard_bad: list[str] = []
    verifier.check_calibration_and_holdout(ws, hard_bad, [], {}, stage="cal", is_deep=True)
    assert "CONV_ESS" in {classify_hard_failure_code(h) for h in hard_bad}, hard_bad


def test_issue_540_nested_identifiability_burnin_ok_and_macos_affinity(tmp_path: Path) -> None:
    ws = tmp_path / "ws_540_hygiene"
    _write_valid_workspace(ws)
    cal = json.loads((ws / "output" / "calibration.json").read_text(encoding="utf-8"))
    # Nested H1/H2 identifiability with NO top-level scalars (exact tb-w4-02 shape)
    cal["identifiability"] = {
        "H1": {
            "n_free_params": 6,
            "n_train_obs": 24,
            "obs_per_param": 4.0,
            "n_data_constrained": 5,
            "n_prior_dominated": 1,
            "fraction_prior_dominated": 0.1667,
            "prior_dominated_params": ["p6"],
            "parameters": {
                "beta": {"prior_mean": 0.3, "prior_sd": 0.02, "post_median": 0.42, "identifiability": "data_constrained"},
            },
        },
        "H2": {
            "n_free_params": 8,
            "n_train_obs": 24,
            "obs_per_param": 3.0,
            "n_data_constrained": 6,
            "n_prior_dominated": 2,
            "fraction_prior_dominated": 0.25,
            "prior_dominated_params": ["p7", "p8"],
            "parameters": {
                "beta": {"prior_mean": 0.3, "prior_sd": 0.05, "post_median": 0.31, "identifiability": "data_constrained"},
            },
        },
    }
    cal["burnin_equilibrium"] = {
        "burnin_stationarity_max_rel_drift": 0.008,
        "burnin_dt_matches_prod_dt": True,
        "passed": True,
        "per_metric": {"cases": {"min": 99.6, "max": 100.4, "start": 99.8, "end": 100.2, "passed": True}},
    }
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    # Unguarded os.sched_getaffinity(0) in model/calib_lib.py caught in Stage 2a!
    (ws / "model" / "calib_lib.py").write_text("import os\nN = len(os.sched_getaffinity(0))\n", encoding="utf-8")

    hard, warn, met = [], [], {}
    verifier.check_calibration_and_holdout(ws, hard, warn, met, stage="cal")
    assert not hard, hard
    assert met.get("burnin_ok") is True
    id_m = met.get("identifiability") or {}
    assert id_m.get("n_free_params") == 8
    assert id_m.get("n_train_obs") == 24
    assert id_m.get("obs_per_param") == 3.0
    assert id_m.get("n_data_constrained") == 5
    assert id_m.get("n_prior_dominated") == 2
    assert id_m.get("fraction_prior_dominated") == 0.25
    assert "H1" in (id_m.get("by_hypothesis") or {}) and "H2" in (id_m.get("by_hypothesis") or {})
    # Direct nested H1 beta tension (z=6.0 > 2.5) MUST also be surfaced!
    assert any(t["name"] == "beta" for t in (met.get("prior_posterior_tension_params") or [])), met

    # Failing burn-in sets burnin_ok=False
    cal["burnin_equilibrium"]["burnin_stationarity_max_rel_drift"] = 0.25
    cal["burnin_equilibrium"]["passed"] = False
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    hard_b, _, met_b = [], [], {}
    verifier.check_calibration_and_holdout(ws, hard_b, [], met_b, stage="cal")
    assert met_b.get("burnin_ok") is False and hard_b

    # Stage 2a check_pre_unlock_frozen_probe emits macOS portability warning BEFORE files freeze
    warn_aff: list[str] = []
    verifier.check_pre_unlock_frozen_probe(ws, [], warn_aff, {})
    assert any("sched_getaffinity" in w for w in warn_aff), warn_aff

    # Guarded version produces zero warning
    (ws / "model" / "calib_lib.py").write_text(
        "import os\nN = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)\n",
        encoding="utf-8",
    )
    warn_aff_ok: list[str] = []
    verifier.check_pre_unlock_frozen_probe(ws, [], warn_aff_ok, {})
    assert not any("sched_getaffinity" in w for w in warn_aff_ok), warn_aff_ok


def test_issue_540_post_sync_recheck_and_quarantine_governance_appendix(tmp_path: Path) -> None:
    ws = tmp_path / "ws_540_orch"
    _write_valid_workspace(ws)
    (ws / "output" / "report.md").write_text("# Report\nFixed report table.\n", encoding="utf-8")
    (ws / "output" / "governance_appendix.md").unlink(missing_ok=True)
    recheck_calls: list[str] = []
    verdict_mode = ["PASS"]

    def _mock_critic(*, tag: str, **kwargs: Any) -> dict[str, Any]:
        recheck_calls.append(tag)
        if verdict_mode[0] == "ERROR":
            return {"rc": 1, "final_text": json.dumps({"verdict": "APPROVE"}), "cost_usd": 0.01}
        return {
            "rc": 0,
            "final_text": json.dumps({
                "verdict": "PASS",
                "summary": "All synced items verified.",
                "assessments": [{
                    "review_id": "signoff:0",
                    "status": "resolved",
                    "evidence": "Verified updated table in output/report.md matches calibration outputs.",
                    "artifact": "output/report.md",
                }],
            }),
            "cost_usd": 0.05,
        }

    cfg = V3Config(app_dir=ws, log_dir=tmp_path / "logs", state_dir=tmp_path / "state", enable_holdout_seal=False)
    orch = V3Orchestrator(cfg, critic_runner=_mock_critic)

    # 1. Post-stage4b_sync_fix recheck runs with valid PASS assessment -> finding resolved, yet COUPLING_FAIL still blocks study_admission!
    failing_vrep = {"ok": False, "hard_failures": ["COUPLING_FAIL: probe mismatch"], "warnings": [], "metrics": {}}
    claims = {"c1": "StrategyA is cost-effective."}
    findings = [{"review_id": "signoff:0", "review_source": "signoff", "severity": "HIGH", "claim": "Fix report table", "claim_ids": ["c1"], "decision_impact": "pivotal"}]
    review, _ = orch._recheck_findings(
        "stage4b_finding_recheck", "final model and policy", claims, findings, failing_vrep,
        stage="full", post_sync_fix=True,
    )
    assert "stage4b_finding_recheck" in recheck_calls
    assert review.get("recheck_verdict") == "PASS"
    assert review.get("post_sync_reconciled") is True
    assert review.get("post_sync_all_resolved") is False
    assert review["findings"][0]["status"] == "resolved"
    assert review.get("study_admission") == "block"
    assert review.get("claim_tiers", {}).get("c1") == "exploratory_withheld"

    # Unparseable/ERROR critic response MUST NOT set post_sync_reconciled=True
    verdict_mode[0] = "ERROR"
    review_err, _ = orch._recheck_findings(
        "stage4b_finding_recheck_err", "final model and policy", claims, findings, failing_vrep,
        stage="full", post_sync_fix=True,
    )
    assert review_err.get("recheck_verdict") == "ERROR"
    assert not review_err.get("post_sync_reconciled")

    # 2. Pre-existing optimistic governance_appendix.md MUST be overwritten with authoritative quarantine appendix when Stage 5 is blocked
    gov_p = ws / "output" / "governance_appendix.md"
    gov_p.write_text("# Optimistic Draft\nstudy_admission: admit\n", encoding="utf-8")
    ctx = _RunContext(instruction="Synthetic commission", is_deep=False, budget_scale=1.0, t_start=0.0, comp_st={}, cloud_addendum="")
    _, pub = orch._publish(ctx, "sess_1", failing_vrep, "Unresolved technical hold.", critic_review_complete=True, review=review)
    assert gov_p.is_file(), "Quarantine governance_appendix.md must be emitted even when Stage 5 is blocked"
    gov_txt = gov_p.read_text(encoding="utf-8")
    assert "COUPLING_FAIL" in gov_txt
    assert "block" in gov_txt.lower()
    assert "Optimistic Draft" not in gov_txt
    assert (tmp_path / "logs" / "pre_quarantine_governance_appendix.md").is_file()
    assert pub["stage5_governance_appendix_path"] == str(gov_p)
    assert pub["stage5_pub_brief_ok"] is False


# ---------------------------------------------------------------------------
# Hardening regression tests from 3-model adversarial review (Codex + Gemini + Claude)
# ---------------------------------------------------------------------------

def test_v453_review_issue_536_adversarial_bypasses_and_false_positives(tmp_path: Path) -> None:
    # 1. Weighted active `fold_H1` MUST NOT bypass full-train convergence/wall-stop checks
    ws = tmp_path / "ws_536_adv_fold"
    _write_valid_workspace(ws)
    cal = json.loads((ws / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal["ess"] = 800.0
    cal["rhat_max"] = 1.01
    cal["ensemble_stacking"] = {"weights": {"fold_H1": 1.0}, "n_folds_used": 3, "n_folds_excluded": 0, "effective_n_models": 1.0}
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    (ws / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"schema": 1, "hypotheses": {"fold_H1": {"ess": 30.0, "rhat_max": 1.04, "stopped_reason": "max_wall_s"}}}),
        encoding="utf-8",
    )
    for stg in ("cal", "full"):
        hard: list[str] = []
        verifier.check_calibration_and_holdout(ws, hard, [], {}, stage=stg, is_deep=True)
        codes = {classify_hard_failure_code(h) for h in hard}
        assert "CONV_WALL_STOP" in codes and "STALE_CALIBRATION_MISMATCH" in codes, (stg, hard)

    # 2. CONV_WALL_STOP at ESS=220 + WAPE=0.10 MUST NOT be downgraded to admitted_conv_ess_caveat
    cal_rep_ws = {
        "ok": False,
        "hard_failures": [
            "CONV_WALL_STOP: active hypothesis at posterior_diagnostics.json:H1 stopped early (stopped_reason='max_wall_s') below hard convergence floors (ess=220.0 vs floor 500, rhat_max=1.01 vs ceiling 1.20)",
        ],
        "metrics": {"primary_wape": 0.10, "posterior_ess": 220.0, "posterior_rhat": 1.01},
    }
    assert V3Orchestrator._conv_ess_soft_eligible(cal_rep_ws) is False
    det_ok, codes_ws, _ = V3Orchestrator._deterministic_cal_ok(cal_rep_ws, {"c1": "Claim"})
    assert det_ok is False and "CONV_WALL_STOP" in codes_ws

    # 3. sampler.stopped_reason='max_wall_s' on a converged run + negated 'no_timeout_converged' MUST NOT false-positive
    ws_fp = tmp_path / "ws_536_fp"
    _write_valid_workspace(ws_fp)
    cal_fp = json.loads((ws_fp / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal_fp["ess"] = 850.0
    cal_fp["rhat_max"] = 1.01
    cal_fp["sampler"] = {"method": "mcmc", "stopped_reason": "max_wall_s"}
    (ws_fp / "output" / "calibration.json").write_text(json.dumps(cal_fp, indent=2), encoding="utf-8")
    hard_fp: list[str] = []
    verifier.check_calibration_and_holdout(ws_fp, hard_fp, [], {}, stage="cal", is_deep=True)
    assert not hard_fp, hard_fp

    cal_fp["sampler"]["stopped_reason"] = "completed_before_max_wall_s"
    cal_fp["ess"] = 250.0
    (ws_fp / "output" / "calibration.json").write_text(json.dumps(cal_fp, indent=2), encoding="utf-8")
    hard_neg: list[str] = []
    verifier.check_calibration_and_holdout(ws_fp, hard_neg, [], {}, stage="full", is_deep=False)
    assert "CONV_WALL_STOP" not in {classify_hard_failure_code(h) for h in hard_neg}, hard_neg

    # 4. Corrupt / empty / shadow `{"hypotheses":{},"ess":1,"rhat_max":2}` sidecar fails closed
    ws_sc = tmp_path / "ws_536_bad_sc"
    _write_valid_workspace(ws_sc)
    for bad_txt in ("{invalid json", json.dumps({"hypotheses": {}}), json.dumps({"hypotheses": {}, "ess": 1, "rhat_max": 2.1})):
        (ws_sc / "output" / "posterior_diagnostics.json").write_text(bad_txt, encoding="utf-8")
        h_sc: list[str] = []
        verifier.check_calibration_and_holdout(ws_sc, h_sc, [], {}, stage="cal", is_deep=True)
        assert "STALE_CALIBRATION_MISMATCH" in {classify_hard_failure_code(h) for h in h_sc}, (bad_txt, h_sc)

    # 5. Superseded-only calibration.json CANNOT borrow ESS 800 from posterior_diagnostics.json
    ws_empty = tmp_path / "ws_536_empty_cal"
    _write_valid_workspace(ws_empty)
    cal_orig = json.loads((ws_empty / "output" / "calibration.json").read_text(encoding="utf-8"))
    (ws_empty / "output" / "calibration.json").write_text(
        json.dumps({"identifiability": cal_orig["identifiability"], "superseded_fits": {"H1": {"ess": 1000, "rhat_max": 1.01}}}),
        encoding="utf-8",
    )
    (ws_empty / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"schema": 1, "hypotheses": {"H1": {"ess": 800, "rhat_max": 1.01, "stopped_reason": "converged"}}}),
        encoding="utf-8",
    )
    h_em: list[str] = []
    verifier.check_calibration_and_holdout(ws_empty, h_em, [], {}, stage="cal", is_deep=True)
    assert "CONV_ESS" in {classify_hard_failure_code(h) for h in h_em}, h_em

    # 6. Discarded H2 pilot in merged sidecar does NOT block healthy H1 when w_map is absent
    ws_disc = tmp_path / "ws_536_disc"
    _write_valid_workspace(ws_disc)
    cal_d = json.loads((ws_disc / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal_d["hypotheses"] = {
        "H1": {"ess": 800, "rhat_max": 1.01},
        "H2": {"ess": 15, "rhat_max": 2.9, "discarded": True, "status": "discarded"},
    }
    (ws_disc / "output" / "calibration.json").write_text(json.dumps(cal_d, indent=2), encoding="utf-8")
    (ws_disc / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"schema": 1, "hypotheses": {
            "H1": {"ess": 800, "rhat_max": 1.01, "stopped_reason": "converged"},
            "H2": {"ess": 15, "rhat_max": 2.9, "stopped_reason": "max_wall_s"},
        }}),
        encoding="utf-8",
    )
    h_disc: list[str] = []
    verifier.check_calibration_and_holdout(ws_disc, h_disc, [], {}, stage="cal", is_deep=True)
    assert not h_disc, h_disc

    # 7. Draw hash helper resolves output/ prefix cleanly, discovers nested subdirs, raises on missing explicit path, and catches unbound/conflicting hashes
    ws_dh = tmp_path / "ws_536_dh"
    _write_valid_workspace(ws_dh)
    d1 = ws_dh / "output" / "posterior_draws_H1.csv"
    d1.write_text("draw,beta\n0,0.5\n", encoding="utf-8")
    d2 = ws_dh / "output" / "sub" / "posterior_draws_H2.csv"
    d2.parent.mkdir(parents=True, exist_ok=True)
    d2.write_text("draw,beta\n0,0.6\n", encoding="utf-8")
    all_h = compute_posterior_draws_sha256(ws_dh / "output")
    assert "posterior_draws_H1.csv" in all_h and "sub/posterior_draws_H2.csv" in all_h
    with pytest.raises(FileNotFoundError):
        compute_posterior_draws_sha256(ws_dh / "output", paths=["does_not_exist.npz"])
    # Passing "output/posterior_draws_H1.csv" relative to out_dir="output" works without doubling output/output/
    write_posterior_diagnostics(
        ws_dh / "output" / "posterior_diagnostics.json",
        {"label": "H1", "ess": 800.0, "rhat_max": 1.01, "stopped_reason": "converged"},
        label="H1",
        draws_path="output/posterior_draws_H1.csv",
    )
    pd_written = json.loads((ws_dh / "output" / "posterior_diagnostics.json").read_text(encoding="utf-8"))
    assert "posterior_draws_H1.csv" in pd_written["hypotheses"]["H1"]["posterior_draws_sha256"]
    # Leaving sub/posterior_draws_H2.csv unbound while binding H1 MUST fail closed
    h_unb: list[str] = []
    verifier.check_calibration_and_holdout(ws_dh, h_unb, [], {}, stage="full", is_deep=True)
    assert "STALE_CALIBRATION_MISMATCH" in {classify_hard_failure_code(h) for h in h_unb}, h_unb


def test_v453_review_issue_537_adversarial_seal_enum_and_aliases(tmp_path: Path) -> None:
    bad_hard, _ = holdout_seal._scan_post_unlock_payload({
        "holdout_looks": 2,
        "single_look": True,
        "seal_status": "no change refit=True",
    })
    assert "holdout_looks" in bad_hard and "seal_status" in bad_hard, bad_hard

    good_hard, good_schema = holdout_seal._scan_post_unlock_payload({
        "refits": 0,
        "seal_status": "unlocked_no_refit",
        "holdout_looks": 1,
        "zero_refit": True,
    })
    assert good_hard == [] and good_schema == []

    # Top-level zero_refit=True stripped consistently with nested equivalent (whereas zero_refit=False is preserved)
    stripped_ok = holdout_seal.strip_post_unlock_metadata({"ess": 800, "zero_refit": True, "refits": 0})
    assert "zero_refit" not in stripped_ok and "refits" not in stripped_ok
    stripped_bad = holdout_seal.strip_post_unlock_metadata({"ess": 800, "zero_refit": False})
    assert stripped_bad.get("zero_refit") is False

    # Non-dict JSON in holdout_eval.json gets explicit non_dict_json attribution
    mgr = _make_sealed_workspace(tmp_path / "ws_537_nondict")
    (tmp_path / "ws_537_nondict" / "output" / "holdout_eval.json").write_text("[1, 2, 3]", encoding="utf-8")
    integ = mgr.verify_frozen_integrity()
    assert integ["core_ok"] is False
    assert any("non_dict_json" in d for d in integ["changed_details"]), integ["changed_details"]


def test_v453_review_issue_538_child_count_argv_spoof_and_perm_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Two direct children MUST both be found (catches Darwin proc_listchildpids nbytes // 4 bug)
    p1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        time.sleep(0.1)
        desc = _collect_descendant_pids(os.getpid())
        assert p1.pid in desc and p2.pid in desc, (p1.pid, p2.pid, desc)
    finally:
        for p in (p1, p2):
            p.kill()
            p.wait(timeout=2.0)

    # 2. Argv-only token MUST NOT match _find_pids_with_env_tokens (only true environ counts)
    fake_tok = f"v3run_argv_only_{os.getpid()}_{time.time_ns()}"
    p_argv = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)", f"_V3_RUN_PROC_TOKEN={fake_tok}"])
    try:
        time.sleep(0.1)
        found = _find_pids_with_env_tokens((fake_tok,))
        assert p_argv.pid not in found, (p_argv.pid, found)
    finally:
        p_argv.kill()
        p_argv.wait(timeout=2.0)

    # 3. PermissionError on every signal MUST report survivor and quiesced=False (never falsely claim reaped)
    import v3.adapters._proc as _pm
    fake_pid = 999_991
    monkeypatch.setattr(_pm, "_find_pids_with_env_tokens_checked", lambda toks: ({fake_pid}, True))
    monkeypatch.setattr(_pm, "_pid_identity_and_state", lambda pid: ("12345", False))
    monkeypatch.setattr(_pm, "_pid_alive", lambda pid, expected_id=None: pid == fake_pid)
    monkeypatch.setattr(_pm.os, "kill", lambda pid, sig: (_ for _ in ()).throw(PermissionError("denied")))
    monkeypatch.setattr(_pm.os, "killpg", lambda pg, sig: (_ for _ in ()).throw(PermissionError("denied")))
    det = reap_tagged_processes_detailed((fake_tok,), grace_s=0.2)
    assert det["reaped_pids"] == []
    assert fake_pid in det["surviving_pids"]
    assert det["quiesced"] is False


def test_v453_review_issue_539_cache_smuggling_and_tampered_seal(tmp_path: Path) -> None:
    ws = tmp_path / "ws_539_adv"
    _write_valid_workspace(ws)
    (ws / "model" / "central_theta_frozen.json").write_text(json.dumps({"beta": 0.4}), encoding="utf-8")
    (ws / "model" / "posterior_draws.csv").write_text("draw,beta\n0,0.4\n", encoding="utf-8")
    (ws / "model" / "answer.json").write_text(json.dumps({"best": "S1"}), encoding="utf-8")
    (ws / "model" / "credentials.yaml").write_text("api_key: secret\n", encoding="utf-8")
    (ws / "model" / ".hidden.json").write_text("{}", encoding="utf-8")
    (ws / "model" / "cache").mkdir(exist_ok=True)
    (ws / "model" / "cache" / "scenarios.csv").write_text("scenario,value\nS1,1\n", encoding="utf-8")
    (ws / "model" / "cache" / "answer.json").write_text("{}", encoding="utf-8")

    dst = tmp_path / "clean_model"
    dst.mkdir()
    from v3._verifier.repro import _copy_frozen_model_siblings
    n = _copy_frozen_model_siblings(ws, dst)
    assert n == 1
    assert (dst / "central_theta_frozen.json").is_file()
    for bad_rel in ("posterior_draws.csv", "answer.json", "credentials.yaml", ".hidden.json", "cache/scenarios.csv", "cache/answer.json"):
        assert not (dst / bad_rel).exists(), f"Blocked sibling leaked: {bad_rel}"

    # Tampered holdout_seal_audit.json MUST fail closed (0 siblings copied)
    (ws / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"configured": True, "frozen_integrity_ok": False, "pre_holdout_freeze_digest": "deadbeef" * 8, "pre_holdout_freeze_files": ["central_theta_frozen.json"]}),
        encoding="utf-8",
    )
    dst2 = tmp_path / "clean_model_tampered"
    dst2.mkdir()
    assert _copy_frozen_model_siblings(ws, dst2) == 0


def test_v453_review_issue_540_superseded_nested_ident_and_ast_affinity(tmp_path: Path) -> None:
    # 1. H1.sampler_superseded inside active H1 + positively weighted H1_superseded tail explosion + missing active h1 in sidecar
    ws = tmp_path / "ws_540_adv"
    _write_valid_workspace(ws)
    cal = json.loads((ws / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal["ensemble_stacking"] = {"weights": {"H1": 0.5, "H1_superseded": 0.5}, "n_folds_used": 3, "n_folds_excluded": 0, "effective_n_models": 2.0}
    cal["hypotheses"] = {
        "H1": {"ess": 800, "rhat_max": 1.01, "sampler_superseded": {"ess": 2, "rhat_max": 2.3}},
        "H1_superseded": {"ess": 800, "rhat_max": 1.01, "posterior_predictive": {"cases": {"mean": 6000.0, "median": 100.0}}},
    }
    (ws / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    hard_s: list[str] = []
    verifier.check_calibration_and_holdout(ws, hard_s, [], {}, stage="cal", is_deep=True)
    codes_s = {classify_hard_failure_code(h) for h in hard_s}
    assert "CONV_RHAT" in codes_s and "CONV_ESS" in codes_s and "TAIL_EXPLOSION" in codes_s, hard_s

    # 2. Empty by_hypothesis.H1 MUST NOT suppress hypotheses.H1.identifiability tension; direct ident.H2 ordering violation caught; 1e309 safe
    ws_id = tmp_path / "ws_540_ident_adv"
    _write_valid_workspace(ws_id)
    (ws_id / "decision_contract.yaml").write_text(
        (ws_id / "decision_contract.yaml").read_text(encoding="utf-8")
        + "\nparameter_ordering_constraints:\n  - 'a < b'\n",
        encoding="utf-8",
    )
    cal_id = json.loads((ws_id / "output" / "calibration.json").read_text(encoding="utf-8"))
    cal_id["identifiability"] = {
        "by_hypothesis": {"H1": {}},
        "H2": {
            "n_free_params": float("inf"),
            "parameters": {
                "a": {"post_median": 0.9, "prior_mean": 0.5, "prior_sd": 0.2},
                "b": {"post_median": 0.2, "prior_mean": 0.5, "prior_sd": 0.2},
            },
        },
    }
    cal_id["hypotheses"] = {
        "H1": {
            "ess": 800,
            "rhat_max": 1.01,
            "identifiability": {
                "parameters": {
                    "beta": {"prior_mean": 0.2, "prior_sd": 0.01, "post_median": 0.27},
                }
            },
        }
    }
    (ws_id / "output" / "calibration.json").write_text(json.dumps(cal_id, indent=2), encoding="utf-8")
    hard_id, _, met_id = [], [], {}
    verifier.check_calibration_and_holdout(ws_id, hard_id, [], met_id, stage="cal")
    codes_id = {classify_hard_failure_code(h) for h in hard_id}
    assert "PHYSICAL_ORDERING_VIOLATION" in codes_id, hard_id
    assert any("invalid/non-finite numeric count" in h for h in hard_id), hard_id
    assert any(t["name"] == "beta" for t in (met_id.get("prior_posterior_tension_params") or [])), met_id

    # 3. AST-based cross-OS portability: comment or another guarded site MUST NOT silence an unguarded os.sched_getaffinity(0)
    ws_ast = tmp_path / "ws_540_ast"
    (ws_ast / "model").mkdir(parents=True)
    (ws_ast / "model" / "bad_comment.py").write_text(
        "import os\n# hasattr(os, 'sched_getaffinity')\nN = len(os.sched_getaffinity(0))\n",
        encoding="utf-8",
    )
    w_ast: list[str] = []
    verifier.check_cross_os_portability(ws_ast, w_ast)
    assert any("bad_comment.py" in w for w in w_ast), w_ast

    (ws_ast / "model" / "bad_comment.py").write_text(
        "import os\nA = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 1\nB = len(os.sched_getaffinity(0))\n",
        encoding="utf-8",
    )
    w_ast2: list[str] = []
    verifier.check_cross_os_portability(ws_ast, w_ast2)
    assert any("bad_comment.py" in w for w in w_ast2), w_ast2

    (ws_ast / "model" / "bad_comment.py").write_text(
        "import os\ntry:\n    N = len(os.sched_getaffinity(0))\nexcept AttributeError:\n    N = os.cpu_count() or 1\n",
        encoding="utf-8",
    )
    w_ast3: list[str] = []
    verifier.check_cross_os_portability(ws_ast, w_ast3)
    assert not w_ast3, w_ast3


def test_v453_version_sync_and_python310_ast() -> None:
    ver_t = tuple(int(x) for x in v3.__version__.split(".")[:3])
    assert ver_t >= (4, 5, 3)
    plugin = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__
    for p in sorted((REPO_ROOT / "v3").rglob("*.py")):
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p), feature_version=(3, 10))
