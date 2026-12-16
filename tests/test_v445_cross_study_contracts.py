#!/usr/bin/env python3
"""Unit and integration tests for Issue #524: study-scoping guidance, optional shared
intervention_contract.yaml validation, CLI/Coiled passthrough, and Phase-1/Phase-2 RCT handoff."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cloud"))

from cloud import dmb_coiled_sweep as sweep  # noqa: E402
from cloud import dmb_vm_entrypoint as vm_ep  # noqa: E402
from tests.test_v3_verifier import _write_valid_workspace  # noqa: E402
from v3 import verifier  # noqa: E402
from v3._verifier.common import classify_hard_failure_code  # noqa: E402
from v3.orchestrator import V3Config, V3Orchestrator  # noqa: E402


def _sample_contract(*, study_phase: str = "standard", n_levers: int = 2, strict_align: bool = False) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "contract_id": "shared-test-v1",
        "study_phase": study_phase,
        "strict_contract_alignment": strict_align,
        "economic_basis": {
            "perspectives": ["health_system", "societal"],
            "horizon_years": 10,
            "discount_rates": [0.0, 0.03, 0.05],
            "currency": "USD",
            "price_year": 2025,
        },
        "interventions": [
            {
                "lever_id": f"L{i}",
                "name": f"Intervention {i}",
                "target_eligibility_denominator": f"diagnosed cohort {i}",
                "unit_cost_basis": "per_person_treated",
                "unit_cost": 40.0 * i,
                "delivery_duration_years": 1.0,
                "coverage_target": 0.75,
                "persons_per_billed_unit": 1.0,
            }
            for i in range(1, n_levers + 1)
        ],
    }
    if study_phase == "phase2_unblinded_recalibration":
        doc["phase2_recalibration_handoff"] = {
            "parent_phase1_study_id": "study-a-phase1",
            "falsification_summary": "Phase-1 blinded posterior missed trial control incidence by 1.8x.",
            "unblinded_anchors": ["trial_control_incidence", "trial_arm_a_rr"],
        }
    return doc


def test_intervention_contract_schema_validation_and_optional_absence(tmp_path: Path) -> None:
    """Optional when absent; strictly validated when present; advisory warning when >4 levers; Phase-2 handoff enforced."""
    # 1. Absent intervention_contract.yaml -> 0 hard failures, 0 warnings
    ws_none = tmp_path / "ws_none"
    _write_valid_workspace(ws_none)
    rep_none = verifier.verify_workspace(ws_none, stage="full", run_repro=False, write_report=False)
    assert rep_none["ok"] and "intervention_contract" not in rep_none["metrics"], rep_none

    # 2. Valid 2-lever contract + valid Phase-2 handoff contract -> 0 hard failures, 0 scope warnings
    h_ok, w_ok, s_ok = verifier.validate_intervention_contract_doc(_sample_contract(n_levers=2))
    assert h_ok == [] and w_ok == [] and s_ok["lever_ids"] == ["L1", "L2"], (h_ok, w_ok, s_ok)

    h_p2, w_p2, s_p2 = verifier.validate_intervention_contract_doc(
        _sample_contract(study_phase="phase2_unblinded_recalibration", n_levers=2)
    )
    assert h_p2 == [] and w_p2 == [] and s_p2["study_phase"] == "phase2_unblinded_recalibration"

    # 3. 5-lever contract -> passes hard checks with advisory scoping warning (>4 levers)
    h_5, w_5, _ = verifier.validate_intervention_contract_doc(_sample_contract(n_levers=5))
    assert h_5 == [] and len(w_5) == 1 and ">4 recommended cap" in w_5[0], (h_5, w_5)

    # 4. Invalid Phase-2 without handoff, invalid discount rate, missing denominator, duplicate lever_id, bad coverage
    bad_p2 = _sample_contract(study_phase="phase2_unblinded_recalibration")
    bad_p2.pop("phase2_recalibration_handoff")
    h_bp2, _, _ = verifier.validate_intervention_contract_doc(bad_p2)
    assert h_bp2 and all(classify_hard_failure_code(m) == "INTERVENTION_CONTRACT_INVALID" for m in h_bp2), h_bp2

    bad_fields = _sample_contract(n_levers=2)
    bad_fields["economic_basis"]["discount_rates"] = [-0.02, 0.50]
    bad_fields["interventions"][0]["target_eligibility_denominator"] = ""
    bad_fields["interventions"][1]["coverage_target"] = 1.4
    bad_fields["interventions"].append(dict(bad_fields["interventions"][0]))  # duplicate L1
    h_bf, _, _ = verifier.validate_intervention_contract_doc(bad_fields)
    assert len(h_bf) >= 4, h_bf


def test_intervention_contract_lock_immutability_and_alignment_check(tmp_path: Path) -> None:
    """Locked intervention_contract.yaml cannot be altered post-intake; alignment warns or hard-fails when strict."""
    ws = tmp_path / "ws_ic"
    _write_valid_workspace(ws)
    ic_doc = _sample_contract(n_levers=2, strict_align=False)
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(ic_doc), encoding="utf-8")
    locked_ic = tmp_path / "locked_ic.yaml"
    locked_ic.write_text(yaml.safe_dump(ic_doc), encoding="utf-8")

    # 1. Missing L1/L2 from decision_contract.yaml emits warning when strict_contract_alignment=False
    h1, w1, m1 = [], [], {}
    verifier.check_intervention_contract(ws, h1, w1, m1, locked_intervention_contract_path=locked_ic)
    assert h1 == [] and any("not reflected in decision_contract.yaml" in x for x in w1), (h1, w1)

    # 2. Strict alignment mode hard-fails when decision_contract omits L1/L2
    strict_doc = _sample_contract(n_levers=2, strict_align=True)
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(strict_doc), encoding="utf-8")
    locked_ic.write_text(yaml.safe_dump(strict_doc), encoding="utf-8")
    h2, w2, m2 = [], [], {}
    verifier.check_intervention_contract(ws, h2, w2, m2, locked_intervention_contract_path=locked_ic)
    assert len(h2) == 1 and classify_hard_failure_code(h2[0]) == "INTERVENTION_CONTRACT_INVALID", h2

    # 3. Mutating workspace intervention_contract.yaml relative to locked copy hard-fails!
    tampered = _sample_contract(n_levers=2, strict_align=True)
    tampered["interventions"][0]["unit_cost"] = 1.0
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(tampered), encoding="utf-8")
    h3, w3, m3 = [], [], {}
    verifier.check_intervention_contract(ws, h3, w3, m3, locked_intervention_contract_path=locked_ic)
    assert any("altered after host intake lock" in x for x in h3), h3

    # 4. Single-char exploit: strict_contract_alignment: true -> 1 MUST fail both schema & lock immutability!
    exploit = _sample_contract(n_levers=2, strict_align=True)
    exploit["strict_contract_alignment"] = 1
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(exploit), encoding="utf-8")
    h4, _, _ = [], [], {}
    verifier.check_intervention_contract(ws, h4, [], {}, locked_intervention_contract_path=locked_ic)
    assert any("strict_contract_alignment must be a boolean" in x for x in h4), h4
    assert any("altered after host intake lock" in x for x in h4), h4
    assert any("not reflected in decision_contract.yaml" in x for x in h4), h4

    # 5. Fail-closed when expected lock is missing, symlinked, or corrupt
    missing_lock = tmp_path / "does_not_exist.yaml"
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(strict_doc), encoding="utf-8")
    h5: list[str] = []
    verifier.check_intervention_contract(ws, h5, [], {}, locked_intervention_contract_path=missing_lock)
    assert any("missing or symlinked" in x for x in h5), h5

    sym_lock = tmp_path / "sym_lock.yaml"
    sym_lock.symlink_to(locked_ic)
    h5b: list[str] = []
    verifier.check_intervention_contract(ws, h5b, [], {}, locked_intervention_contract_path=sym_lock)
    assert any("missing or symlinked" in x for x in h5b), h5b

    corrupt_lock = tmp_path / "corrupt_lock.yaml"
    corrupt_lock.write_text("interventions: [::bad yaml\n", encoding="utf-8")
    h5c: list[str] = []
    verifier.check_intervention_contract(ws, h5c, [], {}, locked_intervention_contract_path=corrupt_lock)
    assert any("unreadable or corrupt" in x for x in h5c), h5c


def test_schema_edge_cases_alignment_and_study_active_levers(tmp_path: Path) -> None:
    """Reject duplicate YAML keys, cyclic aliases, oversized ints, bool/punct IDs, L1_variant/prose false matches; honor Unicode & study_active_levers."""
    # Duplicate YAML keys rejected
    dup_yaml = "schema_version: '1.0'\nstudy_phase: standard\nstudy_phase: phase2_unblinded_recalibration\n"
    try:
        verifier._load_yaml_strict_unique(dup_yaml)
        assert False, "Expected duplicate YAML key ValueError"
    except ValueError as exc:
        assert "duplicate YAML key" in str(exc)

    # Cyclic YAML aliases rejected cleanly without RecursionError
    cyc: dict[str, Any] = _sample_contract(n_levers=1)
    cyc["self_ref"] = cyc
    h_cyc, _, _ = verifier.validate_intervention_contract_doc(cyc)
    assert any("cyclic" in x for x in h_cyc), h_cyc

    # Oversized int, bool lever_id, punctuation-only lever_id, stringified numeric, handoff on standard, bool price_year, false study_phase
    bad = _sample_contract(n_levers=2)
    bad["study_phase"] = False
    bad["economic_basis"]["price_year"] = True
    bad["economic_basis"]["horizon_years"] = 10**400
    bad["interventions"][0]["lever_id"] = "---"
    bad["interventions"][1]["unit_cost"] = "45.0"
    bad["phase2_recalibration_handoff"] = {"parent_phase1_study_id": "p1", "unblinded_anchors": ["a1"]}
    h_bad, _, _ = verifier.validate_intervention_contract_doc(bad)
    assert len(h_bad) >= 5, h_bad

    # study_active_levers suppresses >4 advisory on shared 6-lever catalog
    shared_6 = _sample_contract(n_levers=6)
    shared_6["study_active_levers"] = ["L1", "L2", "L3"]
    h_s6, w_s6, s_s6 = verifier.validate_intervention_contract_doc(shared_6)
    assert h_s6 == [] and w_s6 == [] and s_s6["active_lever_ids"] == ["L1", "L2", "L3"], (h_s6, w_s6, s_s6)

    # Strict alignment: reject wrapper-key match ("arms"), L1_variant, L10, prose mention; accept Unicode café_1
    ws = tmp_path / "ws_align"
    _write_valid_workspace(ws)
    dc = yaml.safe_load((ws / "decision_contract.yaml").read_text(encoding="utf-8"))
    dc["arms"] = [
        {"id": "L1_variant", "description": "Compare against L1 and L10 in background notes"},
        {"id": "café-1", "name": "Unicode arm"},
    ]
    (ws / "decision_contract.yaml").write_text(yaml.safe_dump(dc, allow_unicode=True), encoding="utf-8")

    ic_u = _sample_contract(n_levers=3, strict_align=True)
    ic_u["interventions"][0]["lever_id"] = "L1"
    ic_u["interventions"][1]["lever_id"] = "arms"
    ic_u["interventions"][2]["lever_id"] = "café_1"
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(ic_u, allow_unicode=True), encoding="utf-8")
    h_al: list[str] = []
    verifier.check_intervention_contract(ws, h_al, [], {})
    assert len(h_al) == 1 and "L1" in h_al[0] and "arms" in h_al[0] and "café_1" not in h_al[0], h_al


def test_phase2_honesty_audit_and_rolling_origin_oos(tmp_path: Path) -> None:
    """Phase-2 unblinded runs must disclose unblinded recalibration, cannot claim untouched holdout on anchors, and accept rolling-origin OOS."""
    ws = tmp_path / "ws_p2"
    _write_valid_workspace(ws)
    p2_doc = _sample_contract(study_phase="phase2_unblinded_recalibration", n_levers=2)
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(p2_doc), encoding="utf-8")

    # 1. Missing unblinded disclosure + claiming untouched single-look holdout -> hard fail on report & brief & answer.json
    rep_p = ws / "output" / "report.md"
    orig_rep = rep_p.read_text(encoding="utf-8")
    rep_p.write_text(
        orig_rep + "\n\nThe trial_control_incidence holdout was untouched and scored once under single-look validation.\n",
        encoding="utf-8",
    )
    pub_p = ws / "output" / "publication_brief.md"
    pub_p.write_text(
        "# Executive Policy Brief\n\nRecommended strategy: Adopt L1.\n"
        "Validation used a strictly untouched single-look holdout on trial_control_incidence.\n",
        encoding="utf-8",
    )
    ans_p = ws / "output" / "answer.json"
    ans = json.loads(ans_p.read_text(encoding="utf-8"))
    ans.setdefault("scope_declarations", {})["physically_sealed_holdout"] = True
    ans_p.write_text(json.dumps(ans, indent=2), encoding="utf-8")

    h_rep, w_rep, m_rep = [], [], {}
    verifier.check_report_audit(ws, h_rep, w_rep, m_rep)
    assert any("must explicitly disclose" in x for x in h_rep), h_rep
    assert any("untouched/single-look" in x for x in h_rep), h_rep
    assert any("physically_sealed_holdout=True" in x for x in h_rep), h_rep

    brief_issues = verifier.check_publication_brief_honesty(ws)
    assert any("must explicitly disclose" in x for x in brief_issues), brief_issues
    assert any("scored once / untouched / single-look" in x for x in brief_issues), brief_issues

    # 2. Honest Phase-2 report/brief with rolling-origin OOS (no fabricated split='holdout') passes
    rep_p.write_text(orig_rep + "\n\nThis study is an unblinded post-falsification recalibration conditioned on trial_control_incidence.\n", encoding="utf-8")
    pub_p.write_text("# Executive Policy Brief\n\nThis Phase-2 unblinded recalibration updates forecasts.\n", encoding="utf-8")
    ans["scope_declarations"]["physically_sealed_holdout"] = False
    ans_p.write_text(json.dumps(ans, indent=2), encoding="utf-8")

    h_rep2: list[str] = []
    verifier.check_report_audit(ws, h_rep2, [], {})
    assert not any("INTERVENTION_CONTRACT_INVALID" in x or "physically_sealed_holdout" in x for x in h_rep2), h_rep2
    assert verifier.check_publication_brief_honesty(ws) == []

    # Replace holdout rows with rolling_origin rows in calibration_fit.csv + remove cal['holdout'] -> Phase-2 accepts rolling_origin!
    cf_p = ws / "output" / "calibration_fit.csv"
    cf_txt = cf_p.read_text(encoding="utf-8").replace(",holdout,", ",rolling_origin,").replace("holdout,", "rolling_origin,")
    cf_p.write_text(cf_txt, encoding="utf-8")
    cal_p = ws / "output" / "calibration.json"
    cal_doc = json.loads(cal_p.read_text(encoding="utf-8"))
    cal_doc.pop("holdout", None)
    cal_p.write_text(json.dumps(cal_doc, indent=2), encoding="utf-8")

    h_cal, w_cal, m_cal = [], [], {"intervention_contract": {"study_phase": "phase2_unblinded_recalibration"}}
    verifier.check_calibration_and_holdout(ws, h_cal, w_cal, m_cal, stage="full")
    assert not any("no usable numeric out-of-sample holdout rows" in x for x in h_cal), h_cal
    assert m_cal.get("phase2_unblinded_recalibration_oos_via_rolling_or_benchmark") is True


def test_blinding_deferral_local_ingest_cleanroom_snapshots_handoff_and_resume(tmp_path: Path) -> None:
    """Cover blinding deferral, acquire skip, cleanroom repro, snapshots, consortium, handoff hashes, symlinks, and resume tamper detection."""
    from v3 import consortium, handoff, snapshots
    from v3.lib.acquire import EvidenceStore

    # 1. EvidenceStore.ingest_local_data skips intervention_contract.yaml
    local_dir = tmp_path / "local_data"
    local_dir.mkdir()
    (local_dir / "intervention_contract.yaml").write_text(yaml.safe_dump(_sample_contract(n_levers=2)), encoding="utf-8")
    (local_dir / "obs.csv").write_text("year,val\n2020,10\n", encoding="utf-8")
    ing = EvidenceStore(tmp_path / "dc_out").ingest_local_data(local_dir)
    assert [x["filename"] for x in ing] == ["local_inputs/obs.csv"], ing

    # 2. Blinding deferral prevents auto-staging local_data_dir/intervention_contract.yaml
    app_def = tmp_path / "app_def"
    _write_valid_workspace(app_def)
    prompts_def: dict[str, str] = {}

    def _fb(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        prompts_def[tag] = prompt
        return {"rc": 0, "cost_usd": 0.01, "final_text": "ok", "session_id": "s1"}

    orch_def = V3Orchestrator(
        V3Config(
            app_dir=app_def, log_dir=tmp_path / "l_def", state_dir=tmp_path / "s_def",
            local_data_dir=local_dir, enable_holdout_seal=False, consortium_boxloop=False,
            enable_upfront_lab=False, enable_stage125_gate=False, stop_after="intake",
        ),
        builder_runner=_fb,
    )
    orch_def.run("Strict blinding requirement: exclude all post-2023 trial observations.")
    assert not (app_def / "intervention_contract.yaml").exists()
    assert "Shared Intervention Contract Active" not in prompts_def["stage1_acquire_eda"]

    # 3. Clean-room repro, handoff.artifact_hashes, snapshots, consortium & Stage-2a prompt note
    ws = tmp_path / "ws_life"
    _write_valid_workspace(ws)
    ic_doc = _sample_contract(study_phase="phase2_unblinded_recalibration", n_levers=2)
    (ws / "intervention_contract.yaml").write_text(yaml.safe_dump(ic_doc), encoding="utf-8")
    # Make reproduce.py explicitly read intervention_contract.yaml in clean-room!
    repro_p = ws / "model" / "reproduce.py"
    orig_repro = repro_p.read_text(encoding="utf-8")
    repro_p.write_text(
        "import pathlib, yaml\n"
        "_ic = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / 'intervention_contract.yaml').read_text())\n"
        "assert _ic['contract_id'] == 'shared-test-v1'\n" + orig_repro,
        encoding="utf-8",
    )
    h_rep: list[str] = []
    verifier.check_offline_reproduction(ws, h_rep, [], {})
    assert h_rep == [], h_rep

    # Handoff hash includes intervention_contract.yaml & detects mutation
    h_before = handoff.artifact_hashes(ws)
    assert "intervention_contract.yaml" in h_before
    # Snapshots save/restore + ledger + critical code
    snap_dir = tmp_path / "snap1"
    snapshots.save_workspace_snapshot(ws, snap_dir)
    assert (snap_dir / "intervention_contract.yaml").is_file()
    ledger_p = snapshots.write_study_ledger(ws, tmp_path / "ledger.json")
    assert "intervention_contract_yaml" in json.loads(ledger_p.read_text(encoding="utf-8"))
    assert "INTERVENTION_CONTRACT_INVALID" in snapshots._CRITICAL_TECHNICAL_HARD_CODES
    (ws / "intervention_contract.yaml").unlink()
    snapshots.restore_workspace_snapshot(ws, snap_dir, exact=True)
    assert (ws / "intervention_contract.yaml").is_file()

    # Consortium sandbox copies intervention_contract.yaml
    cons_dir = tmp_path / "cons_a"
    consortium.prepare_consortium_workspace(ws, cons_dir)
    assert (cons_dir / "intervention_contract.yaml").is_file()

    # Stage 2a receives Phase-2 contract note & writes calibration_review checkpoint!
    ws_p2 = tmp_path / "ws_p2_run"
    _write_valid_workspace(ws_p2)
    (ws_p2 / "intervention_contract.yaml").write_text(yaml.safe_dump(ic_doc), encoding="utf-8")
    p2_prompts: dict[str, str] = {}

    def _fb2(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        p2_prompts[tag] = prompt
        if tag == "stage5_publication_brief":
            (ws_p2 / "output" / "publication_brief.md").write_text(
                "# Executive Policy Brief\n\nThis Phase-2 unblinded recalibration updates forecasts.\n",
                encoding="utf-8",
            )
            (ws_p2 / "output" / "governance_appendix.md").write_text("# Governance\n", encoding="utf-8")
        return {"rc": 0, "cost_usd": 0.01, "final_text": "ok", "session_id": "s2"}

    orch_p2 = V3Orchestrator(
        V3Config(
            app_dir=ws_p2, log_dir=tmp_path / "l_p2", state_dir=tmp_path / "s_p2",
            enable_holdout_seal=False, consortium_boxloop=False, enable_upfront_lab=False,
            enable_stage125_gate=False, max_cal_repairs=0, max_verify_repairs=0,
        ),
        builder_runner=_fb2,
        verify_runner=lambda app_dir, stage="full": {"ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {}},
        critic_runner=lambda **_: {"rc": 0, "cost_usd": 0.0, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})},
    )
    orch_p2.run("Run Phase-2 recalibration")
    assert "Phase-2 Unblinded Recalibration Handoff" in p2_prompts["stage2a_model_calibrate"]
    assert "trial_control_incidence" in p2_prompts["stage2a_model_calibrate"]

    # 4. Resume rejects tampered lock or swapped --intervention-contract
    lock_p = tmp_path / "s_p2" / "sealed_vault" / "intervention_contract_locked.yaml"
    assert lock_p.is_file()
    swapped_ic = tmp_path / "swapped.yaml"
    swapped_ic.write_text(yaml.safe_dump(_sample_contract(study_phase="standard", n_levers=2)), encoding="utf-8")
    orch_res = V3Orchestrator(
        V3Config(
            app_dir=ws_p2, log_dir=tmp_path / "l_p2", state_dir=tmp_path / "s_p2",
            resume_from="calibration_review", enable_holdout_seal=False,
            intervention_contract=swapped_ic,
        ),
        builder_runner=_fb2,
    )
    try:
        orch_res.run("Run Phase-2 recalibration")
        assert False, "Expected checkpoint provenance mismatch on swapped intervention_contract"
    except ValueError as exc:
        assert "Checkpoint provenance mismatch" in str(exc)

    # 5. Symlinked parent dir & forbidden filename rejected in Coiled staging + prepared intake preserves contract
    real_dir = tmp_path / "real_ic_dir"
    real_dir.mkdir()
    (real_dir / "ic.yaml").write_text(yaml.safe_dump(ic_doc), encoding="utf-8")
    link_dir = tmp_path / "link_ic_dir"
    link_dir.symlink_to(real_dir)
    fake_repo = tmp_path / "repo2"
    (fake_repo / "v3").mkdir(parents=True)
    (fake_repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
    instr = tmp_path / "instr2.md"
    instr.write_text("# Commission\nCompare L1 and L2 interventions cleanly.\n", encoding="utf-8")
    try:
        sweep.stage_blinded_payload(repo_tree=fake_repo, instruction_path=instr, dest_dir=tmp_path / "st_sym", intervention_contract_src=link_dir / "ic.yaml")
        assert False, "Expected symlink parent rejection"
    except ValueError as exc:
        assert "symlink" in str(exc).lower()

    forb = tmp_path / "problem_anatomy.yaml"
    forb.write_text(yaml.safe_dump(ic_doc), encoding="utf-8")
    try:
        sweep.stage_blinded_payload(repo_tree=fake_repo, instruction_path=instr, dest_dir=tmp_path / "st_forb", intervention_contract_src=forb)
        assert False, "Expected forbidden filename rejection"
    except ValueError as exc:
        assert "BLINDING VIOLATION" in str(exc)

    # Prepared intake copies intervention_contract.yaml in both Coiled staging and VM entrypoint
    prep_src = tmp_path / "prep_src"
    (prep_src / "data_collected").mkdir(parents=True)
    (prep_src / "data_collected" / "manifest.json").write_text('{"files": []}\n', encoding="utf-8")
    (prep_src / "decision_contract.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (prep_src / "intervention_contract.yaml").write_text(yaml.safe_dump(ic_doc), encoding="utf-8")
    st_prep = sweep.stage_blinded_payload(repo_tree=fake_repo, instruction_path=instr, dest_dir=tmp_path / "st_prep", prepared_intake_src=prep_src)
    assert (st_prep / ".dmb_payload" / "prepared_intake" / "intervention_contract.yaml").is_file()
    vm_app = tmp_path / "vm_app"
    vm_app.mkdir()
    vm_ep.stage_prepared_intake_into_app(st_prep / ".dmb_payload" / "prepared_intake", vm_app)
    assert (vm_app / "intervention_contract.yaml").is_file()


def test_orchestrator_and_coiled_intervention_contract_passthrough(tmp_path: Path) -> None:
    """--intervention-contract stages & locks in orchestrator, injects prompt note, and forwards through Coiled."""
    ic_src = tmp_path / "shared_ic.yaml"
    ic_src.write_text(
        yaml.safe_dump(_sample_contract(study_phase="phase2_unblinded_recalibration", n_levers=2)),
        encoding="utf-8",
    )
    app = tmp_path / "app"
    _write_valid_workspace(app)
    seen_prompts: dict[str, str] = {}

    def fake_builder(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        seen_prompts[tag] = prompt
        return {"rc": 0, "cost_usd": 0.05, "final_text": "ok", "session_id": "s1"}

    def fake_critic(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
        return {"rc": 0, "cost_usd": 0.01, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

    cfg = V3Config(
        app_dir=app,
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        enable_holdout_seal=False,
        consortium_boxloop=False,
        enable_upfront_lab=False,
        enable_stage125_gate=False,
        stop_after="intake",
        intervention_contract=ic_src,
    )
    orch = V3Orchestrator(cfg, builder_runner=fake_builder, critic_runner=fake_critic)
    meta = orch.run("Evaluate shared levers")
    assert meta["status"] == "stopped_after_intake"
    assert (app / "intervention_contract.yaml").is_file()
    assert (tmp_path / "state" / "sealed_vault" / "intervention_contract_locked.yaml").is_file()
    assert "Shared Intervention Contract Active" in seen_prompts["stage1_acquire_eda"]
    assert "Phase-2 Unblinded Recalibration Handoff" in seen_prompts["stage1_acquire_eda"]

    # Coiled staging & CLI passthrough
    fake_repo = tmp_path / "repo"
    (fake_repo / "v3").mkdir(parents=True)
    (fake_repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
    instr = tmp_path / "instruction.md"
    instr.write_text("# Commission\nCompare L1 and L2.\n", encoding="utf-8")
    staged = sweep.stage_blinded_payload(
        repo_tree=fake_repo,
        instruction_path=instr,
        dest_dir=tmp_path / "staged",
        intervention_contract_src=ic_src,
    )
    assert (staged / ".dmb_payload" / "intervention_contract.yaml").is_file()

    vm_cmd = sweep.build_vm_job_command(
        cluster_prefix="ev-dmb-ic",
        job_id="ic-1234",
        task_id="tier3-demo",
        staged_dir=staged,
        vm_job_out=tmp_path / "vm",
        store_prefix="outputs/dmb/sw/ic-1234",
        cpu=8,
        memory="32 GiB",
        pin_vm_type=None,
        cap_usd=20.0,
        budget_scope="ev",
        max_hours=4.0,
        mode="deep",
        builder_model="claude-fable-5-2",
        critic_model="gpt-rosalind-astra",
        critic_fallback_model="gpt-6.2-sol-healthcare",
        run_deadline_s=3600,
        secret_env_names=["OPENAI_API_KEY"],
        intervention_contract_rel_path=".dmb_payload/intervention_contract.yaml",
    )
    assert "--intervention-contract" in vm_cmd
    ep_args = vm_ep.parse_args([
        "--instruction-file", str(instr),
        "--task-id", "tier3-demo",
        "--intervention-contract", str(ic_src),
    ])
    v3_cmd = vm_ep.build_v3_command(ep_args, app_dir=app, log_dir=tmp_path / "l", state_dir=tmp_path / "s")
    assert "--intervention-contract" in v3_cmd


def test_docs_and_ast310_zero_domain_literals_for_issue_524() -> None:
    guide = (REPO_ROOT / "docs" / "study_scoping_and_contracts.md").read_text(encoding="utf-8")
    assert "<= 3–4" in guide and "intervention_contract.yaml" in guide and "phase2_unblinded_recalibration" in guide
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    for rel in (
        "v3/_verifier/common.py",
        "v3/_verifier/contract.py",
        "v3/_verifier/policy.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/repro.py",
        "v3/verifier.py",
        "v3/handoff.py",
        "v3/snapshots.py",
        "v3/consortium.py",
        "v3/lib/acquire.py",
        "v3/orchestrator.py",
        "v3/cli.py",
        "cloud/dmb_vm_entrypoint.py",
        "cloud/dmb_coiled_sweep.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                for val in node.values:
                    if isinstance(val, ast.FormattedValue):
                        eseg = ast.get_source_segment(src, val) or ""
                        assert "\\" not in eseg, f"Python 3.10/3.11 f-string backslash syntax error in {rel}:{val.lineno}: {eseg}"
        if rel.startswith("v3/"):
            m = forbidden.search(src)
            assert m is None, f"Forbidden domain literal {m.group(0)!r} in {rel}"
