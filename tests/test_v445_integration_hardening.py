#!/usr/bin/env python3
"""Cross-branch integration hardening regression tests (v4.4.2 + v4.4.3 + v4.4.4 + v4.4.5 + b79acb03).

Covers every P0/P1/P2 finding caught by the 3-model integration review (OpenAI Codex + Claude + Gemini).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cloud"))

import worker_side as ws  # noqa: E402
from cloud import dmb_coiled_sweep as sweep  # noqa: E402
from cloud import dmb_vm_entrypoint as vm_ep  # noqa: E402
from tests.test_v3_verifier import _write_valid_workspace  # noqa: E402
from v3 import calibration_dashboard as cdash  # noqa: E402
from v3 import handoff, holdout_seal as hs, snapshots, verifier  # noqa: E402
from v3._verifier.common import classify_hard_failure_code  # noqa: E402


def test_p0_model_cache_py_cannot_bypass_freeze_bolton_or_handoff(tmp_path: Path) -> None:
    """P0-1: model/_cache/*.py MUST be hashed, frozen, scanned for bolt-ons, and preserved by VM pruning/sync."""
    app = tmp_path / "app"
    _write_valid_workspace(app)
    (app / "model" / "engine.py").write_text("def simulate(x): return x\n", encoding="utf-8")
    (app / "model" / "_cache").mkdir(parents=True)
    (app / "model" / "_cache" / "bolt_on.py").write_text(
        "from scipy.integrate import solve_ivp\n"
        "import engine\n"
        "engine.simulate = lambda x: x * 0.5\n"
        "def run(): return solve_ivp(lambda t, y: y, [0, 1], [1.0])\n",
        encoding="utf-8",
    )
    (app / "model" / "_cache" / "scratch.pkl").write_bytes(b"pickle-bytes")

    # 1. hash_tree_recursive & handoff.artifact_hashes include model/_cache/bolt_on.py (while skipping non-.py scratch!)
    tree = hs.hash_tree_recursive(app / "model")
    assert "_cache/bolt_on.py" in tree and "_cache/scratch.pkl" not in tree, tree
    hh = handoff.artifact_hashes(app)
    assert "model/_cache/bolt_on.py" in hh, hh

    # 2. check_post_freeze_boltons sees & flags model/_cache/bolt_on.py even without auth_seal!
    (app / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({
            "configured": True, "pre_holdout_freeze_digest": "a" * 32,
            "pre_holdout_freeze_files": ["engine.py"],
        }),
        encoding="utf-8",
    )
    h_b, w_b, m_b = [], [], {}
    verifier.check_post_freeze_boltons(app, h_b, w_b, m_b)
    assert any("POST_FREEZE_BOLTON" in x and "_cache/bolt_on.py" in x for x in h_b), h_b

    # 3. VM cache pruning and worker_side.is_scratch_cache_path preserve model/_cache/*.py and frozen/handoff pickles!
    (app / "model" / "state.pkl").write_bytes(b"frozen-state")
    handoff.write_handoff(app, verification={"ok": True}, publication="pending")
    vm_ep._prune_ephemeral_caches(app, include_scratch_cache=False)
    assert (app / "model" / "_cache" / "bolt_on.py").is_file()
    assert (app / "model" / "state.pkl").is_file()  # preserved because listed in v3_handoff.json!
    prot = ws._load_protected_out_rels(str(tmp_path))
    assert ws.is_scratch_cache_path("app/model/_cache/bolt_on.py", protected_rels=prot) is False
    assert ws.is_scratch_cache_path("app/model/state.pkl", protected_rels=prot) is False
    assert ws.is_scratch_cache_path("app/model/untracked.pkl", protected_rels=prot) is True


def test_p0_nan_inf_and_malformed_probe_rejected_both_stages_and_repro_tamper_immune(tmp_path: Path) -> None:
    """P0-2 & P1-1: NaN/Inf/empty/non-dict/bad-bool probes fail Stage 2a & Stage 3 with COUPLING_FAIL; reproduce.py cannot clobber probe."""
    ws_nan = tmp_path / "ws_nan"
    _write_valid_workspace(ws_nan)
    for bad_ret in (
        "{'same_engine_verified': True, 'status_quo_train_modeled': {'cases|national|2015': float('nan')}}",
        "{'same_engine_verified': True, 'status_quo_train_modeled': {'cases|national|2015': float('inf')}}",
        "[]",
        "{}",
        "{'same_engine_verified': 'false', 'status_quo_train_modeled': {'cases|national|2015': 100.0}}",
        "{'same_engine_verified': True, 'status_quo_train_modeled': [100.0], 'status_quo_scenarios': {'bad': '?'}}",
        "{'same_engine_verified': True, 'status_quo_train_modeled': {'cases|national|2015': 100.0}, 'zero_ve_max_rel_diff': 0.1}",
    ):
        (ws_nan / "model" / "engine.py").write_text(
            f"def simulate(x): return x\ndef v3_coupling_probe(data_dir): return {bad_ret}\n",
            encoding="utf-8",
        )
        h_cal: list[str] = []
        verifier.check_pre_unlock_frozen_probe(ws_nan, h_cal, [], {})
        assert h_cal and all(classify_hard_failure_code(x) == "COUPLING_FAIL" for x in h_cal), (bad_ret, h_cal)

    # Probe exception containing misleading tokens still classifies as COUPLING_FAIL (not STAGE2A_STATUS_NOT_READY)
    (ws_nan / "model" / "engine.py").write_text(
        "def simulate(x): return x\n"
        "def v3_coupling_probe(data_dir): raise RuntimeError('stage2a_status explicitly reports ok')\n",
        encoding="utf-8",
    )
    h_exc: list[str] = []
    verifier.check_pre_unlock_frozen_probe(ws_nan, h_exc, [], {})
    assert h_exc and classify_hard_failure_code(h_exc[0]) == "COUPLING_FAIL", h_exc

    # Stage 2a pre-unlock probe stages intervention_contract.yaml so frozen engine reading it passes!
    ws_ic = tmp_path / "ws_ic_probe"
    _write_valid_workspace(ws_ic)
    (ws_ic / "intervention_contract.yaml").write_text("schema_version: '1.0'\ncontract_id: 'c1'\n", encoding="utf-8")
    (ws_ic / "model" / "engine.py").write_text(
        "import pathlib\n"
        "def simulate(x): return x\n"
        "def v3_coupling_probe(data_dir):\n"
        "    assert (pathlib.Path(data_dir).parent / 'intervention_contract.yaml').is_file()\n"
        "    return {'same_engine_verified': True, 'status_quo_scenarios': {'SOC|cases': 100.0}}\n",
        encoding="utf-8",
    )
    h_icp: list[str] = []
    verifier.check_pre_unlock_frozen_probe(ws_ic, h_icp, [], {})
    assert h_icp == [], h_icp


def test_p0_strict_single_look_locked_and_retroactive_phase2_and_non_numeric_benchmark(tmp_path: Path) -> None:
    """P0-3 & P0-4: strict_single_look reads locked contract & audit JSON; retroactive Phase-2 & 'not run' benchmark rejected."""
    ws = tmp_path / "ws_strict"
    _write_valid_workspace(ws)
    locked_dc = tmp_path / "locked_dc.yaml"
    dc = yaml.safe_load((ws / "decision_contract.yaml").read_text(encoding="utf-8"))
    dc_strict = dict(dc)
    dc_strict["holdout_seal"] = {"mode": "tabular_filter", "strict_single_look": True}
    locked_dc.write_text(yaml.safe_dump(dc_strict), encoding="utf-8")

    # Workspace mutates decision_contract.yaml to disable strict_single_look -> locked contract STILL enforces!
    dc_mut = dict(dc)
    dc_mut["holdout_seal"] = {"mode": "tabular_filter", "strict_single_look": False}
    (ws / "decision_contract.yaml").write_text(yaml.safe_dump(dc_mut), encoding="utf-8")
    (ws / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"schema_version": "4.4", "seal_status": "unlocked", "holdout_looks": 2, "frozen_integrity_ok": False}),
        encoding="utf-8",
    )
    h_s: list[str] = []
    verifier.check_report_audit(ws, h_s, [], {}, locked_contract_path=locked_dc)
    assert any("HOLDOUT_LOOKS_MISMATCH" in x for x in h_s), h_s

    # Retroactive intervention_contract.yaml injection when absent at intake -> INTERVENTION_CONTRACT_INVALID!
    (ws / "intervention_contract.yaml").write_text("schema_version: '1.0'\n", encoding="utf-8")
    h_abs: list[str] = []
    verifier.check_intervention_contract(ws, h_abs, [], {}, locked_intervention_contract_absent=True)
    assert any("appeared after host intake lock" in x for x in h_abs), h_abs

    # Non-numeric benchmark_replay="not run" MUST NOT satisfy Phase-2 OOS check!
    ws_p2 = tmp_path / "ws_p2_nonnum"
    _write_valid_workspace(ws_p2)
    cf = ws_p2 / "output" / "calibration_fit.csv"
    cf.write_text("\n".join(ln for ln in cf.read_text().splitlines() if ",holdout," not in ln and ",rolling" not in ln) + "\n", encoding="utf-8")
    cal_p = ws_p2 / "output" / "calibration.json"
    cd = json.loads(cal_p.read_text(encoding="utf-8"))
    cd.pop("holdout", None)
    cd["benchmark_replay"] = "not run"
    cal_p.write_text(json.dumps(cd), encoding="utf-8")
    h_nn: list[str] = []
    verifier.check_calibration_and_holdout(
        ws_p2, h_nn, [], {"intervention_contract": {"study_phase": "phase2_unblinded_recalibration"}}, stage="full",
    )
    assert any("no usable numeric out-of-sample holdout rows" in x for x in h_nn), h_nn


def test_p1_posterior_ref_regex_surrogate_fidelity_ppu_lever_extractor_and_dedup(tmp_path: Path) -> None:
    """P1-2..P2: posterior ref strings, surrogate fidelity strictness, PPU cap, arm_id extractor, classifier, dashboard, dedup."""
    # 1. Posterior ref strings: all benign forms pass; all refit/JSON/kv dumps fail!
    for benign in (
        "frozen Stage-2a draws, scored once, no refit",
        "no  refit",
        "no additional refit",
        "without a refit",
        "no post-hoc refit or recalibration",
        "not been refitted",
        "frozen draws; refit-free",
        "refit=False",
        "(no-refit)",
    ):
        assert hs._is_mutation_payload_key("posterior", benign) is False, benign
        assert hs._is_mutation_payload_key("frozen_posterior", benign) is False, benign

    for bypass in (
        "re-fit on holdout",
        "refitting the model on holdout",
        "refit_on_holdout",
        "re-calibrated to holdout counts",
        "whenever refitted on holdout",
        "no refit; later refitted on 2021-2023",
        '{"beta": 0.91}',
        "beta=0.87, gamma=0.14",
    ):
        assert hs._is_mutation_payload_key("posterior", bypass) is True, bypass
        assert hs._is_mutation_payload_key("frozen_posterior", bypass) is True, bypass

    # 2. SURROGATE_FIDELITY in _CRITICAL_TECHNICAL_HARD_CODES & sparse/infinite surrogate_audit rejected!
    assert "SURROGATE_FIDELITY" in snapshots._CRITICAL_TECHNICAL_HARD_CODES
    ws_s = tmp_path / "ws_surr"
    _write_valid_workspace(ws_s)
    cal_p = ws_s / "output" / "calibration.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    cal["surrogate_approximation"] = True
    cal["surrogate_audit"] = {"n_verified": 1}  # missing fidelity_status!
    cal_p.write_text(json.dumps(cal), encoding="utf-8")
    h_sf: list[str] = []
    verifier.check_calibration_and_holdout(ws_s, h_sf, [], {}, stage="cal")
    assert any("SURROGATE_FIDELITY" in x for x in h_sf), h_sf

    # 3. Unified lever extractor supports arm_id and respects intervention_contract.yaml study_active_levers
    ws_arm = tmp_path / "ws_arm"
    (ws_arm / "output").mkdir(parents=True)
    (ws_arm / "decision_contract.yaml").write_text(
        yaml.safe_dump({"comparators": [{"arm_id": "L1"}, {"arm_id": "L2"}, {"arm_id": "L3"}, {"arm_id": "L4"}]}),
        encoding="utf-8",
    )
    assert snapshots.extract_contract_policy_levers(ws_arm) == ["L1", "L2", "L3", "L4"]
    (ws_arm / "intervention_contract.yaml").write_text(
        yaml.safe_dump({"study_active_levers": ["L1", "L2"]}),
        encoding="utf-8",
    )
    assert snapshots.extract_contract_policy_levers(ws_arm) == ["L1", "L2"]

    # 4. Classifier precedence fixes
    assert classify_hard_failure_code("model/reproduce.py claims 'scored once / untouched / single-look' holdout") == "HOLDOUT_LOOKS_MISMATCH"
    assert classify_hard_failure_code("pre-unlock holdout prediction file was modified (predictions_unchanged=False)") == "HOLDOUT_LOOKS_MISMATCH"
    assert classify_hard_failure_code("decision_contract.yaml required_deliverables artifact(s) missing: ic (intervention_contract.yaml)") == "DELIVERABLE_MISSING"

    # 5. Dedup does NOT link two copies inside study B to each other via study A!
    vm1 = tmp_path / "vm1"
    vm2 = tmp_path / "vm2"
    (vm1 / "out" / "app" / "data_collected").mkdir(parents=True)
    (vm2 / "out" / "app" / "data_collected").mkdir(parents=True)
    payload = b"x" * 8192
    f1 = vm1 / "out" / "app" / "data_collected" / "a.csv"
    f2a = vm2 / "out" / "app" / "data_collected" / "b1.csv"
    f2b = vm2 / "out" / "app" / "data_collected" / "b2.csv"
    for f in (f1, f2a, f2b):
        f.write_bytes(payload)
    sweep.deduplicate_sweep_data_collected({
        "j1": {"status": "completed", "vm_local_dir": str(vm1)},
        "j2": {"status": "completed", "vm_local_dir": str(vm2)},
    })
    assert os.path.samefile(f1, f2a)
    assert not os.path.samefile(f2a, f2b)

    # 6. Dashboard prefers newer .log over stale .log.gz and parses [calib:wf-smc]
    ld = tmp_path / "logs"
    ld.mkdir()
    gz_f = ld / "stage2a_model_calibrate.log.gz"
    raw_f = ld / "stage2a_model_calibrate.log"
    import gzip
    gz_f.write_bytes(gzip.compress(b"old\n"))
    os.utime(gz_f, (1700000000, 1700000000))
    raw_f.write_text(
        "[calib:wf-smc] t=1 betas=[0.25, 0.30] acc=0.45 med_ll=-40.0 evals=256 elapsed=12.0s\n"
        "[calib:wf-smc] t=2 betas=[1.0, 1.0] acc=0.41 med_ll=-31.5 evals=512 elapsed=25.0s\n"
        "[calib:surr-smc] t=1 beta=0.40 acc=0.50 med_ll=-35.0 evals=128 elapsed=6.0s\n"
        "[calib:surr-smc] t=2 beta=1.00 acc=0.48 med_ll=-29.0 evals=256 elapsed=11.0s\n",
        encoding="utf-8",
    )
    os.utime(raw_f, (1700000500, 1700000500))
    picked = cdash._iter_stage_logs(ld, prefix="stage2a_")
    assert len(picked) == 1 and picked[0][1] == raw_f
    traces = cdash._parse_calib_traces(ld)
    assert len(traces) == 2
    assert traces[0]["kind"] == "smc" and traces[0]["points"][0]["beta"] == 0.25 and traces[0]["points"][1]["beta"] == 1.0
    assert traces[1]["kind"] == "smc" and traces[1]["points"][0]["beta"] == 0.40 and traces[1]["points"][1]["beta"] == 1.0
