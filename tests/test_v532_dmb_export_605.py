"""Contract integration tests for Issue #605 (v5.3.2): DMB e2e/stress grader contract compliance.

Verifies all 6 contract requirements of Issue #605:
  1. Cleanroom-compatible model/reproduce.py (isolated model/ + data_collected/ with empty DMB_OUT_DIR).
  2. Per-observation output/calibration_fit.csv (train/val/holdout) + aggregate output/calibration.json.
  3. output/scenarios.csv emitting both `metric` and `target_id` (plus idempotent digest verification).
  4. output/answer.json populating `scalar_outputs`, `decisions`, and `scope_declarations`.
  5. Track B deliverables: data_collected/manifest.json, output/bibliography.json,
     output/model_spec.yaml, output/sensitivity.json, and traceable output/report.md.
  6. harbor_agent.py default builder_model='claude-opus-5-5' and v5.2/v5.3 flag forwarding.

100% synthetic, domain-free, deterministic, and fast. Runs under normal Python and `python -O`.
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import hashlib
import json
import math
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

from tests.test_v5_stage1_and_dmb_export import _build_e2e_bundle, _write_stage1_staging
from v3 import harbor_agent
from v3.error_codes import StudyVerdict
from v3.host_cea import summarize_scenarios
from v3.host_cleanroom import compute_bundle_digest
from v3.lib.dmb_format import (
    DMB_RAW_SCENARIO_HEADER,
    augment_report_with_traceability,
    build_calibration_fit_rows,
    build_calibration_json,
    build_dmb_bibliography,
    build_dmb_scalar_outputs,
    build_stage1_data_manifest,
    extract_export_spec_config,
    normalize_scenarios_csv_text,
    run_dmb_repro_offline,
    scenarios_sha_matches,
    summarize_draws_quantiles,
)
from v3.lib.v5_audit_helpers import (
    _PREV_HOST_REPRODUCE_TEMPLATE,
    is_host_authored_reproduce_py,
    make_fit_row,
    render_host_reproduce_source,
)
from v3.schema import ManifestV2, SchemaError
from v3.v5_dmb_export import export_v5_to_dmb
from v3.v5_spec import load_v5_study_bundle
from v3.v5_stage1 import run_stage1_and_seal
from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState


def _run_certified_v5_e2e(tmp_path: Path) -> tuple[Path, Path, Path]:
    app_dir, state_dir, vault_dir = tmp_path / "dmb_app", tmp_path / "dmb_state", tmp_path / "dmb_vault"
    obs_df = pd.DataFrame({
        "period": list(range(2015, 2025)),
        "cases": [100.0 + 10.0 * yr for yr in range(2015, 2023)] + [20330.1234, 20340.5678],
    })
    drv_df = pd.DataFrame({"period": list(range(2015, 2025)), "exposure_idx": [1.0 + 0.1 * i for i in range(10)]})
    ev_csv = (
        "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
        "intervention_eff,0.40,0.30,0.50,proportion,general_cohort,primary_event,2_years,https://doi.org/10.1000/test.eff.01\n"
        "unit_price_usd,12.0,9.0,15.0,USD,general_cohort,unit_cost,annual,https://doi.org/10.1000/test.cost.02\n"
    )
    sources = {
        "sources": [
            {
                "url": "https://data.registry.org/series/v1",
                "file": "observations.csv",
                "citation": "Smith et al. 2024 Surveillance Series (DOI: 10.1000/test.surv.01)",
                "retrieval_note": "Downloaded surveillance table",
            },
            {
                "url": "https://doi.org/10.1000/test.eff.01",
                "citation": "Jones et al. 2023 Randomized Trial",
                "retrieval_note": "Extracted efficacy",
            },
            {
                "file": "drivers/exposure.csv",
                "citation": "Synthetic exposure series",
                "retrieval_note": "Derived",
            },
        ]
    }

    def acquire_fn(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        _write_stage1_staging(
            staging_dir,
            obs_df=obs_df,
            sources=sources,
            drivers={"exposure": drv_df},
            extra_files={"literature_evidence.csv": ev_csv},
        )
        return {"rc": 0}

    spec_path = run_stage1_and_seal("Synthetic policy study brief.", app_dir, state_dir, vault_dir, acquire_fn=acquire_fn)
    bundle = load_v5_study_bundle(spec_path, app_dir=app_dir, state_dir=state_dir, is_deep=True, timeout_s=60)

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        _build_e2e_bundle(work_dir, bad_posterior=False)
        return {"ok": True}

    def publisher_fn(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        (work_dir / "output" / "publication_brief.md").write_text(
            "# Study Brief\n\nVerdict: {{R:decision:verdict}} | Holdout WAPE: {{R:holdout_wape}}\n",
            encoding="utf-8",
        )
        return {"ok": True}

    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=bundle.stage2a_config,
        holdout_config=bundle.holdout_config,
        max_repair_rounds=0,
        parallel_branches=1,
        builder_family="anthropic",
        critic_family="openai",
        is_deep=True,
    )
    res = V5Workflow(
        wf_cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], publisher_fn=publisher_fn, policy=bundle.policy
    ).run()
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.decision.verdict == StudyVerdict.CERTIFIED
    return app_dir, state_dir, vault_dir


def test_issue_605_full_dmb_contract_and_isolated_cleanroom_reproduction(tmp_path: Path) -> None:
    app_dir, state_dir, vault_dir = _run_certified_v5_e2e(tmp_path)

    # Item 5a: Stage-1 emitted data_collected/manifest.json with post-scrub raw hex SHA-256 & URLs
    data_dir = app_dir / "data_collected"
    man_p = data_dir / "manifest.json"
    assert man_p.is_file()
    man = json.loads(man_p.read_text(encoding="utf-8"))
    ds_map = {d["filename"]: d for d in man["datasets"]}
    assert {"observations.csv", "drivers/exposure.csv", "literature_evidence.csv"} <= set(ds_map)
    for fn, rec in ds_map.items():
        actual_hex = hashlib.sha256((data_dir / fn).read_bytes()).hexdigest()
        assert rec["sha256"] == actual_hex
    assert ds_map["observations.csv"]["source_url"] == "https://data.registry.org/series/v1"
    assert ds_map["literature_evidence.csv"]["source_url"] == "https://doi.org/10.1000/test.eff.01"
    assert "source_url" not in ds_map["drivers/exposure.csv"]
    assert "20340.5678" not in man_p.read_text(encoding="utf-8")

    pre_digest = compute_bundle_digest(app_dir)
    exported = export_v5_to_dmb(app_dir, state_dir)
    post_digest = compute_bundle_digest(app_dir)
    assert post_digest == pre_digest == exported["committed_digest"] == exported["post_export_bundle_digest"]

    # Idempotent re-export verifies scenarios_sha256 cleanly and keeps digest identical
    exported_2 = export_v5_to_dmb(app_dir, state_dir)
    assert exported_2["post_export_bundle_digest"] == pre_digest

    out_dir = app_dir / "output"

    # Item 3: scenarios.csv has both `metric` and `target_id`
    with (out_dir / "scenarios.csv").open("r", encoding="utf-8", newline="") as fh:
        scen_reader = csv.DictReader(fh)
        assert "metric" in (scen_reader.fieldnames or ())
        assert "target_id" in (scen_reader.fieldnames or ())
        scen_rows = list(scen_reader)
    assert len(scen_rows) >= 4
    assert all(r["metric"] == r["target_id"] and r["metric"] for r in scen_rows)

    # Item 2: calibration_fit.csv has per-observation train/rolling/holdout rows + calibration.json has aggregates
    with (out_dir / "calibration_fit.csv").open("r", encoding="utf-8", newline="") as fh:
        cal_reader = csv.DictReader(fh)
        assert list(cal_reader.fieldnames or ()) == [
            "split", "period", "stratum", "metric", "observed", "modeled", "ci_low", "ci_high"
        ]
        cal_rows = list(cal_reader)
    splits = {r["split"] for r in cal_rows}
    assert {"train", "rolling", "holdout"} <= splits
    assert "val" not in splits
    train_periods = {r["period"] for r in cal_rows if r["split"] == "train"}
    rolling_periods = {r["period"] for r in cal_rows if r["split"] == "rolling"}
    hold_periods = {r["period"] for r in cal_rows if r["split"] == "holdout"}
    assert train_periods.isdisjoint(rolling_periods) and train_periods.isdisjoint(hold_periods)
    for r in cal_rows:
        assert float(r["observed"]) > 0 and float(r["modeled"]) > 0
        assert float(r["ci_low"]) <= float(r["modeled"]) <= float(r["ci_high"])

    cal_json = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    assert {"train", "rolling", "holdout"} <= set(cal_json["splits"])
    assert cal_json["empirical_benchmarks"] and cal_json["holdout_validation"]

    # Item 4: answer.json populates scalar_outputs, decisions, and scope_declarations
    ans = json.loads((out_dir / "answer.json").read_text(encoding="utf-8"))
    assert isinstance(ans["scalar_outputs"], dict) and len(ans["scalar_outputs"]) >= 4
    assert "baseline_cases" in ans["scalar_outputs"] and "arm_a_cases" in ans["scalar_outputs"]
    assert isinstance(ans["decisions"], dict) and ans["decisions"]["primary_recommendation"]
    assert isinstance(ans["decisions"]["strategy_ranking"], list) and len(ans["decisions"]["strategy_ranking"]) >= 2
    assert isinstance(ans["decisions"]["conditions_that_flip_decision"], list) and ans["decisions"]["conditions_that_flip_decision"]
    assert isinstance(ans["scope_declarations"], list) and ans["scope_declarations"]

    # Item 5b-d: bibliography.json, model_spec.yaml, sensitivity.json, and traceable report.md
    bib = json.loads((out_dir / "bibliography.json").read_text(encoding="utf-8"))
    assert len(bib["papers"]) >= 2 and len(bib["parameters"]) >= 2
    assert any(p.get("doi") == "10.1000/test.eff.01" for p in bib["papers"])

    mspec = yaml.safe_load((out_dir / "model_spec.yaml").read_text(encoding="utf-8"))
    for req_k in ("geography", "target_population", "time_horizon", "paradigm", "comparators", "primary_outcomes", "assumptions", "limitations"):
        assert mspec.get(req_k) not in (None, "", [], {}), f"model_spec.yaml missing {req_k}"

    sens = json.loads((out_dir / "sensitivity.json").read_text(encoding="utf-8"))
    assert isinstance(sens.get("analyses"), list) and len(sens["analyses"]) >= 2

    report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "CERTIFIED" in report_txt and "{{R:" not in report_txt
    assert "10.1000/test.eff.01" in report_txt

    # Item 1: Isolated cleanroom reproduction mirroring dmb/e2e_grader.py (ONLY model/ + data_collected/, empty DMB_OUT_DIR, vault deleted!)
    shutil.rmtree(vault_dir)
    iso_ws = tmp_path / "iso_cleanroom_ws"
    iso_model = iso_ws / "model"
    iso_data = iso_ws / "data_collected"
    iso_out = iso_ws / "output"
    iso_out.mkdir(parents=True)
    shutil.copytree(app_dir / "model", iso_model)
    shutil.copytree(app_dir / "data_collected", iso_data)
    # Confirm ZERO vault data in model/ or data_collected/
    for fp in (*iso_model.rglob("*"), *iso_data.rglob("*")):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert "20340.5678" not in txt and "20330.1234" not in txt

    # Test BOTH with v3 on PYTHONPATH and completely standalone WITHOUT v3 on PYTHONPATH!
    for py_path in (f"{REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", ""):
        sub_out = iso_out / ("with_v3" if py_path else "standalone_no_v3")
        sub_out.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "PYTHONPATH": py_path,
            "DMB_OUT_DIR": str(sub_out),
            "DMB_DATA_DIR": str(iso_data),
            "DMB_OFFLINE": "1",
            "http_proxy": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9",
        }
        proc = subprocess.run(
            [sys.executable, str(iso_model / "reproduce.py")],
            cwd=str(iso_ws), env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert proc.returncode == 0, f"Isolated reproduce.py (py_path={py_path!r}) failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        assert "[reproduce] ok" in proc.stdout

        assert (sub_out / "scenarios.csv").is_file()
        assert (sub_out / "calibration_fit.csv").is_file()
        assert (sub_out / "answer.json").is_file()
        with (sub_out / "scenarios.csv").open("r", encoding="utf-8", newline="") as fh:
            rep_scen = {(r["scenario"], r["metric"]): float(r["point"]) for r in csv.DictReader(fh)}
        sub_scen = {(r["scenario"], r["metric"]): float(r["point"]) for r in scen_rows}
        assert set(rep_scen) == set(sub_scen)
        for k, sub_v in sub_scen.items():
            assert abs(rep_scen[k] - sub_v) <= max(1e-3, 0.01 * abs(sub_v))

        rep_ans = json.loads((sub_out / "answer.json").read_text(encoding="utf-8"))
        for sk, sv in ans["scalar_outputs"].items():
            assert sk in rep_ans["scalar_outputs"], f"Missing scalar {sk} in standalone={not py_path}"
            sp, rp = float(sv["point"]), float(rep_ans["scalar_outputs"][sk]["point"])
            assert abs(rp - sp) <= max(1e-3, 0.01 * abs(sp))

        with (sub_out / "calibration_fit.csv").open("r", encoding="utf-8", newline="") as fh:
            rep_cal = list(csv.DictReader(fh))
        rep_splits = {r["split"] for r in rep_cal}
        assert "rolling" in rep_splits
        assert "val" not in rep_splits and "holdout" not in rep_splits


def test_issue_605_harbor_agent_default_model_and_v53_flags() -> None:
    src = (REPO_ROOT / "v3" / "harbor_agent.py").read_text(encoding="utf-8")
    tree = ast.parse(src, feature_version=(3, 10))
    opt_fields: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "V3AgentOptions":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.value, ast.Constant):
                    opt_fields[stmt.target.id] = stmt.value.value
    assert opt_fields["builder_model"] == "claude-opus-5-5"
    assert opt_fields["v5_builder_harness"] == "plain"
    assert opt_fields["v5_max_sprints"] == 4
    assert opt_fields["v5_sprint_evaluator"] == "none"

    opts = SimpleNamespace(
        builder="claude", builder_model="claude-opus-5-5", critic="openai_api", critic_model="gpt-6.2-sol-healthcare",
        critic_fallback_model="", mode="deep", pipeline="v5", v5_spec="/tmp/s.yaml", v5_parallel_branches=2,
        v5_dmb_export=True, v5_builder_harness="sprint", v5_max_sprints=3, v5_sprint_budget_usd=25.0,
        v5_sprint_evaluator="llm", v5_branch_deadline=5400.0, v5_post_unlock_grace=900.0,
        v5_max_critic_repairs=2, v5_critic_repair_deadline=2700.0,
        consortium_boxloop=None, idle_timeout_s=900, exec_timeout_sec=14400,
        max_cal_repairs=2, max_verify_repairs=1, enable_stage2a5_mech_gate=True, export_docx=False,
        state_dir="/tmp/st", resume_from=None, prepared_intake=False,
    )
    cmd = harbor_agent.build_cli_command(opts, "/logs/v3_logs", "/logs/v3_run.log")
    for expected in (
        "--pipeline v5",
        "--v5-builder-harness sprint",
        "--v5-max-sprints 3",
        "--v5-sprint-budget-usd 25.0",
        "--v5-sprint-evaluator llm",
        "--v5-branch-deadline 5400.0",
        "--v5-post-unlock-grace 900.0",
        "--v5-max-critic-repairs 2",
        "--v5-critic-repair-deadline 2700.0",
        "--v5-dmb-export",
    ):
        assert expected in cmd, f"Missing {expected!r} in {cmd}"


# ---------------------------------------------------------------------------
# Codex Review Hardening Regressions (#1-#23)
# ---------------------------------------------------------------------------


def _run_repro_subproc(ws: Path, out_dir: Path, data_dir: Path, *, standalone: bool) -> subprocess.CompletedProcess[str]:
    py_path = "" if standalone else f"{REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    env = {
        **os.environ,
        "PYTHONPATH": py_path,
        "DMB_OUT_DIR": str(out_dir),
        "DMB_DATA_DIR": str(data_dir),
        "DMB_OFFLINE": "1",
    }
    return subprocess.run(
        [sys.executable, str(ws / "model" / "reproduce.py")],
        cwd=str(ws), env=env, capture_output=True, text=True, timeout=60, check=False,
    )


def test_codex_p0_1_holdout_fit_rows_never_in_workspace_before_publish_and_12_inplace_preserves(tmp_path: Path) -> None:
    """#1 (P0): Blocked publisher leaves ZERO raw holdout fit_rows in workspace; #12: explicit DMB_OUT_DIR=APP/output preserves them."""
    app_b, state_b, vault_b = tmp_path / "blk_app", tmp_path / "blk_state", tmp_path / "blk_vault"
    obs_df = pd.DataFrame({
        "period": list(range(2015, 2025)),
        "cases": [100.0 + 10.0 * yr for yr in range(2015, 2023)] + [20330.1234, 20340.5678],
    })
    spec_p = run_stage1_and_seal(
        "Blocked publisher test.", app_b, state_b, vault_b,
        acquire_fn=lambda p, d: (_write_stage1_staging(d, obs_df=obs_df, live_defaults=True), {"rc": 0})[1],
    )
    bundle = load_v5_study_bundle(spec_p, app_dir=app_b, state_dir=state_b, is_deep=True, timeout_s=60)
    wf_cfg = V5WorkflowConfig(
        app_dir=app_b, state_dir=state_b, vault_dir=vault_b,
        stage2a_config=bundle.stage2a_config, holdout_config=bundle.holdout_config,
        max_repair_rounds=0, parallel_branches=1, builder_family="anthropic", critic_family="openai", is_deep=True,
    )

    def failing_pub(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        raise RuntimeError("simulated publisher failure")

    res = V5Workflow(
        wf_cfg,
        builder_fn=lambda p, d, t: (_build_e2e_bundle(d, bad_posterior=False), {"ok": True})[1],
        critic_fn=lambda p, d, dg: [],
        publisher_fn=failing_pub,
        policy=bundle.policy,
    ).run()
    assert res.final_state == WorkflowState.BLOCKED

    # Workspace host_holdout_receipt.json MUST NOT contain raw holdout fit_rows or holdout values!
    ho_txt = (app_b / "output" / "host_holdout_receipt.json").read_text(encoding="utf-8")
    ho_obj = json.loads(ho_txt)
    assert "fit_rows" not in (ho_obj.get("holdout_report") or {})
    assert "20340.5678" not in ho_txt and "20330.1234" not in ho_txt

    # BLOCKED DMB export also keeps zero holdout rows in calibration_fit.csv and includes decisions/scope_declarations (#15)
    export_v5_to_dmb(app_b, state_b)
    cal_txt = (app_b / "output" / "calibration_fit.csv").read_text(encoding="utf-8")
    assert "holdout," not in cal_txt and "20340.5678" not in cal_txt
    blk_ans = json.loads((app_b / "output" / "answer.json").read_text(encoding="utf-8"))
    assert isinstance(blk_ans.get("decisions"), dict) and isinstance(blk_ans.get("scope_declarations"), list)

    # Blocked offline replay preserves decisions and scope_declarations (#15)
    blk_iso_out = tmp_path / "blk_iso_out"
    proc_blk = _run_repro_subproc(app_b, blk_iso_out, app_b / "data_collected", standalone=True)
    assert proc_blk.returncode == 0, proc_blk.stderr
    blk_rep_ans = json.loads((blk_iso_out / "answer.json").read_text(encoding="utf-8"))
    assert blk_rep_ans["decisions"] == blk_ans["decisions"]
    assert blk_rep_ans["scope_declarations"] == blk_ans["scope_declarations"]

    # Published run: workspace host_holdout_receipt.json STILL omits fit_rows, while calibration_fit.csv gets them from host-private state
    app_p, state_p, _ = _run_certified_v5_e2e(tmp_path / "pub")
    pub_ho = json.loads((app_p / "output" / "host_holdout_receipt.json").read_text(encoding="utf-8"))
    assert "fit_rows" not in (pub_ho.get("holdout_report") or {})
    export_v5_to_dmb(app_p, state_p)
    cal_before = (app_p / "output" / "calibration_fit.csv").read_text(encoding="utf-8")
    assert "holdout," in cal_before

    # #12: Explicit in-place DMB_OUT_DIR == APP_DIR/output (even non-normalized) MUST NOT wipe published holdout rows!
    non_norm_out = app_p / "model" / ".." / "output"
    for standalone in (False, True):
        proc = _run_repro_subproc(app_p, non_norm_out, app_p / "data_collected", standalone=standalone)
        assert proc.returncode == 0, f"In-place repro standalone={standalone} failed: {proc.stdout}\n{proc.stderr}"
        assert (app_p / "output" / "calibration_fit.csv").read_text(encoding="utf-8") == cal_before


def test_codex_2_3_4_14_canonical_compat_scenarios_fail_closed_and_malformed_blocked(tmp_path: Path) -> None:
    """#2 previous reproduce.py recognized; #3 metric==target_id & CRLF; #4 fail-closed + atomic _dmb_repro; #14 malformed BLOCKED."""
    app_dir, state_dir, _ = _run_certified_v5_e2e(tmp_path / "compat")
    model_dir = app_dir / "model"
    repro_p = model_dir / "reproduce.py"

    # #2: Previous v5.3.1 canonical reproduce.py templates are recognized and keep digest unchanged!
    pre_digest = compute_bundle_digest(app_dir)
    for flags in ([], ["--standard"]):
        repro_p.write_text(_PREV_HOST_REPRODUCE_TEMPLATE.format(preflight_flags=flags), encoding="utf-8")
        assert is_host_authored_reproduce_py(repro_p, model_dir) is True
        assert compute_bundle_digest(app_dir) == pre_digest
    exp = export_v5_to_dmb(app_dir, state_dir)
    assert exp["post_export_bundle_digest"] == pre_digest

    # #3: CRLF original digest matches normalized metric+target_id CSV; mismatched metric != target_id is rejected
    raw_crlf = "scenario,target_id,point,ci_low,ci_high,units_or_kind\r\nbaseline,cases,100,90,110,observable\r\n".encode("utf-8")
    raw_sha = f"sha256:{hashlib.sha256(raw_crlf).hexdigest()}"
    norm_txt, parsed, has_rows = normalize_scenarios_csv_text(raw_crlf.decode("utf-8"))
    assert has_rows and parsed["baseline"]["cases"]["point"] == 100.0
    assert scenarios_sha_matches(norm_txt.encode("utf-8"), raw_sha) is True
    bad_mismatch = "scenario,metric,target_id,point,ci_low,ci_high,units_or_kind\nbaseline,deaths,cases,100,90,110,observable\n"
    assert scenarios_sha_matches(bad_mismatch.encode("utf-8"), raw_sha) is False
    with pytest.raises(SchemaError, match="metric.*!=.*target_id"):
        normalize_scenarios_csv_text(bad_mismatch)

    # #4a: Missing output/scenarios.csv on PUBLISHED fails closed
    scen_p = app_dir / "output" / "scenarios.csv"
    scen_bak = scen_p.read_bytes()
    scen_p.unlink()
    with pytest.raises(SchemaError, match="Missing required output/scenarios.csv"):
        export_v5_to_dmb(app_dir, state_dir)
    scen_p.write_bytes(scen_bak)

    # #4b: Symlink inside model/_dmb_repro is refused
    decoy = tmp_path / "repro_decoy.txt"
    decoy.write_text("x", encoding="utf-8")
    (model_dir / "_dmb_repro" / "sneaky_link").symlink_to(decoy)
    with pytest.raises(SchemaError, match="symlink"):
        export_v5_to_dmb(app_dir, state_dir)
    (model_dir / "_dmb_repro" / "sneaky_link").unlink()

    # #4c: Stale files inside model/_dmb_repro are purged on BLOCKED export
    (model_dir / "_dmb_repro" / "stale_junk.txt").write_text("stale", encoding="utf-8")
    export_v5_to_dmb(
        app_dir, state_dir,
        workflow_receipt={"final_state": "BLOCKED", "decision": {"verdict": "WITHHELD", "committed_digest": "sha256:blk"}},
    )
    repro_files = sorted(p.name for p in (model_dir / "_dmb_repro").iterdir())
    assert repro_files == ["repro_config.json"]

    # #4d: Corrupt posterior on PUBLISHED fails closed instead of swallowing SchemaError
    app_c, state_c, _ = _run_certified_v5_e2e(tmp_path / "corrupt")
    (app_c / "output" / "posterior_H1.npz").write_bytes(b"not_an_npz")
    with pytest.raises(SchemaError):
        export_v5_to_dmb(app_c, state_c)

    # #14: Malformed manifest.yaml on BLOCKED run does not raise ParserError during export
    app_m, state_m = tmp_path / "mal_app", tmp_path / "mal_state"
    (app_m / "output").mkdir(parents=True)
    state_m.mkdir(parents=True)
    (app_m / "output" / "manifest.yaml").write_text("hypotheses: [unclosed\n", encoding="utf-8")
    (app_m / "output" / "host_decision.json").write_text(
        json.dumps({"final_state": "BLOCKED", "verdict": "WITHHELD", "committed_digest": "invalid:unsealed", "blocking_violations": []}),
        encoding="utf-8",
    )
    out_m = export_v5_to_dmb(app_m, state_m)
    assert out_m["verdict"] == "BLOCKED"


def test_codex_5_6_17_external_spec_split_draws_and_string_hypothesis_ids(tmp_path: Path) -> None:
    """#5 explicit --v5-spec config preserved; #6 exact 2-hypothesis + rolling fold draws; #17 string hypothesis_id '01'/'02'."""
    app_dir, state_dir = tmp_path / "ext_app", tmp_path / "ext_state"
    (app_dir / "model").mkdir(parents=True)
    (app_dir / "output").mkdir(parents=True)
    (app_dir / "data_collected").mkdir(parents=True)
    state_dir.mkdir(parents=True)

    obs_vis = pd.DataFrame({"period": [2018, 2019, 2020, 2021], "cases": [15.0, 15.0, 15.0, 150.0]})
    obs_vis.to_csv(app_dir / "data_collected" / "observations.csv", index=False)

    # Model verifies string hypothesis_id ('01', '02') and outputs exact parameter value as cases
    (app_dir / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "def forecast_batch(draws, data, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    if 'hypothesis_id' in draws.columns:\n"
        "        hids = set(draws['hypothesis_id'].tolist())\n"
        "        assert hids == {'01', '02'}, f'Expected string ids 01/02, got {hids!r}'\n"
        "    rows = []\n"
        "    for sc in scenarios:\n"
        "        mult = 1.0 if sc == 'status_quo' else 0.8\n"
        "        for d_idx, d_row in draws.reset_index(drop=True).iterrows():\n"
        "            val = float(d_row['rate']) * mult\n"
        "            for h in range(1, int(horizon) + 1):\n"
        "                rows.append({'scenario': sc, 'draw_id': d_idx, 'seed': 0, 'period': int(origin) + h, 'cases': val})\n"
        "    return pd.DataFrame(rows)\n",
        encoding="utf-8",
    )
    # Two equally-weighted hypotheses: main 10.0 vs 20.0 (median 15.0), rolling fold 100.0 vs 200.0 (median 150.0)
    for hid, main_v, fold_v in (("01", 10.0, 100.0), ("02", 20.0, 200.0)):
        arr_m = np.full((2, 10), main_v)
        arr_f = np.full((2, 10), fold_v)
        np.savez(
            app_dir / "output" / f"post_{hid}.npz",
            rate=arr_m, draw=np.arange(10, dtype=np.int64), **{"sample_stats/draws_ordered": np.array(True)},
        )
        np.savez(
            app_dir / "output" / f"fold_{hid}.npz",
            rate=arr_f, draw=np.arange(10, dtype=np.int64), **{"sample_stats/draws_ordered": np.array(True)},
        )
    man_doc = {
        "schema_version": 2,
        "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt", "probe_replicates": 1},
        "targets": [{"target_id": "cases", "kind": "observable"}],
        "parameters": [{"name": "rate", "role": "calibrated", "lower": 0.0, "upper": 500.0}],
        "active_hypotheses": [
            {"id": "01", "weight": 0.5, "posterior_path": "output/post_01.npz", "inference_kind": "mcmc", "fold_posteriors": {"rolling": "output/fold_01.npz"}},
            {"id": "02", "weight": 0.5, "posterior_path": "output/post_02.npz", "inference_kind": "mcmc", "fold_posteriors": {"rolling": "output/fold_02.npz"}},
        ],
        "rejected_hypotheses": [],
    }
    (app_dir / "output" / "manifest.yaml").write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    digest = compute_bundle_digest(app_dir)
    (app_dir / "output" / "host_decision.json").write_text(
        json.dumps({"schema_version": 2, "final_state": "PUBLISHED", "verdict": "CERTIFIED", "committed_digest": digest}),
        encoding="utf-8",
    )
    (app_dir / "output" / "host_holdout_receipt.json").write_text(
        json.dumps({"committed_digest": digest, "holdout_looks": 1, "holdout_report": {"pooled_wape": 0.01}}),
        encoding="utf-8",
    )
    (app_dir / "output" / "host_numbers.json").write_text(
        json.dumps({"R:meta:committed_digest": digest, "R:decision:verdict": "CERTIFIED"}),
        encoding="utf-8",
    )
    (app_dir / "output" / "scenarios.csv").write_text(
        "scenario,target_id,point,ci_low,ci_high,units_or_kind\n"
        "status_quo,cases,30.0,20.0,40.0,count\n"
        "arm_a,cases,24.0,16.0,32.0,count\n",
        encoding="utf-8",
    )

    fake_spec = SimpleNamespace(
        stage2a_config=SimpleNamespace(origin=2020, horizon=1, max_ppc_draws=4, fold_key="rolling"),
        holdout_config=SimpleNamespace(
            origin=2021, horizon=2, scenarios=("arm_a", "status_quo"), baseline_scenario="status_quo",
            discount_rate=0.0, periods_per_year=1.0, driver_mode="frozen_at_origin",
            allowed_realized_drivers=None, scored_targets=("cases",), max_eval_draws=8, policy_information_cutoff=2021,
        ),
    )
    spec_cfg = extract_export_spec_config(fake_spec)
    export_v5_to_dmb(app_dir, state_dir, spec_config=spec_cfg)

    # Verify #5 persisted config survives standalone re-export without passing spec_config again
    rcfg = json.loads((app_dir / "model" / "_dmb_repro" / "repro_config.json").read_text(encoding="utf-8"))
    assert rcfg["baseline_scenario"] == "status_quo"
    assert rcfg["holdout_origin"] == 2021 and rcfg["holdout_horizon"] == 2
    assert rcfg["discount_rate"] == 0.0
    export_v5_to_dmb(app_dir, state_dir)
    rcfg2 = json.loads((app_dir / "model" / "_dmb_repro" / "repro_config.json").read_text(encoding="utf-8"))
    assert rcfg2["baseline_scenario"] == "status_quo" and rcfg2["holdout_origin"] == 2021

    # Verify #6 exact split draws counts and median values
    d_eval = pd.read_csv(app_dir / "model" / "_dmb_repro" / "draws.csv", dtype={"hypothesis_id": str})
    d_tr = pd.read_csv(app_dir / "model" / "_dmb_repro" / "train_draws.csv", dtype={"hypothesis_id": str})
    d_rl = pd.read_csv(app_dir / "model" / "_dmb_repro" / "rolling_draws.csv", dtype={"hypothesis_id": str})
    assert len(d_eval) == 8 and float(d_eval["rate"].median()) == pytest.approx(15.0)
    assert len(d_tr) == 4 and float(d_tr["rate"].median()) == pytest.approx(15.0)
    assert len(d_rl) == 4 and float(d_rl["rate"].median()) == pytest.approx(150.0)
    assert set(d_eval["hypothesis_id"]) == {"01", "02"}

    # Verify BOTH library & standalone isolated replay succeed with string hypothesis_id + rolling fold median=150!
    for standalone in (False, True):
        out_iso = tmp_path / f"iso_ext_{standalone}"
        proc = _run_repro_subproc(app_dir, out_iso, app_dir / "data_collected", standalone=standalone)
        assert proc.returncode == 0, f"standalone={standalone}: {proc.stdout}\n{proc.stderr}"
        cal_rows = list(csv.DictReader((out_iso / "calibration_fit.csv").open(encoding="utf-8")))
        tr_vals = [float(r["modeled"]) for r in cal_rows if r["split"] == "train"]
        rl_vals = [float(r["modeled"]) for r in cal_rows if r["split"] == "rolling"]
        assert tr_vals and all(v == pytest.approx(15.0) for v in tr_vals)
        assert rl_vals == [pytest.approx(150.0)]


def test_codex_7_8_9_10_11_16_standalone_and_library_parity(tmp_path: Path) -> None:
    """#7 relative imports + single-draw forecast; #8 train+stratified collapse; #9 ISO discount; #10 extended dominance; #11 NaN fail; #16 ISO driver span."""
    ws = tmp_path / "parity_ws"
    (ws / "model" / "_dmb_repro").mkdir(parents=True)
    (ws / "data_collected" / "drivers").mkdir(parents=True)

    # Monthly ISO observations (unstratified aggregate) + driver dated 2024-02-26 (#16)
    pd.DataFrame({
        "period": ["2024-01", "2024-02", "2024-03"],
        "cases": [30.0, 30.0, 30.0],
    }).to_csv(ws / "data_collected" / "observations.csv", index=False)
    pd.DataFrame({
        "period": ["2024-01-15", "2024-02-26", "2024-03-01"],
        "cov": [1.0, 1.0, 999.0],
    }).to_csv(ws / "data_collected" / "drivers" / "cov.csv", index=False)

    # #7: Package-relative import + single-draw forecast() returning stratified predictions (10 + 20 = 30)
    # and extended-dominance CEA points: baseline (0,0), mid (100,1), best (110,2) -> ICER(best) = 55!
    (ws / "model" / "helpers.py").write_text(
        "def split_strata(base):\n"
        "    return [('s1', base * 10.0), ('s2', base * 20.0)]\n",
        encoding="utf-8",
    )
    (ws / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "from .helpers import split_strata\n"
        "def _next_ym(ym, step):\n"
        "    y, m = int(ym[:4]), int(ym[5:7])\n"
        "    tot = (y * 12 + (m - 1)) + int(step)\n"
        "    return f'{tot // 12:04d}-{(tot % 12) + 1:02d}'\n"
        "def forecast(params, data, origin, horizon, scenario, seed, overrides=None):\n"
        "    drv = data.exogenous_drivers['cov']\n"
        "    # #16: At origin 2024-02, 2024-02-26 MUST be present and 2024-03-01 MUST be absent!\n"
        "    if str(origin) == '2024-02':\n"
        "        assert '2024-02-26' in set(drv['period'].astype(str)), f'Missing 2024-02-26 in {list(drv[\"period\"])}'\n"
        "        assert '2024-03-01' not in set(drv['period'].astype(str))\n"
        "    cea_pts = {'baseline': (0.0, 0.0), 'mid': (100.0, 1.0), 'best': (110.0, 2.0)}\n"
        "    c_tot, e_tot = cea_pts[scenario]\n"
        "    rows = []\n"
        "    for h in range(1, int(horizon) + 1):\n"
        "        p = _next_ym(str(origin), h)\n"
        "        for st, cv in split_strata(float(params['mult'])):\n"
        "            rows.append({\n"
        "                'period': p, 'stratum': st, 'cases': cv,\n"
        "                'cost': (c_tot / float(horizon)) * 0.5, 'qaly': (e_tot / float(horizon)) * 0.5,\n"
        "            })\n"
        "    return pd.DataFrame(rows)\n",
        encoding="utf-8",
    )
    (ws / "model" / "reproduce.py").write_text(render_host_reproduce_source(True), encoding="utf-8")
    man_doc = {
        "schema_version": 2,
        "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt", "probe_replicates": 1},
        "targets": [
            {"target_id": "cases", "kind": "observable"},
            {"target_id": "cost", "kind": "cost_flow", "perspective": "payer", "cost_basis": "gross_undiscounted"},
            {"target_id": "qaly", "kind": "health_flow", "health_direction": "benefit"},
        ],
        "parameters": [{"name": "mult", "role": "calibrated", "lower": 0.5, "upper": 2.0}],
        "active_hypotheses": [{"id": "H1", "weight": 1.0, "posterior_path": "output/p.npz", "inference_kind": "mcmc"}],
        "rejected_hypotheses": [],
    }
    (ws / "model" / "_dmb_repro" / "manifest.yaml").write_text(yaml.safe_dump(man_doc, sort_keys=False), encoding="utf-8")
    draws_df = pd.DataFrame({"mult": [1.0, 1.0, 1.0, 1.0]})
    for fn in ("draws.csv", "train_draws.csv", "rolling_draws.csv"):
        draws_df.to_csv(ws / "model" / "_dmb_repro" / fn, index=False)

    for disc_rate in (0.0, 0.03):
        repro_cfg = {
            "schema_version": 2, "published": True, "is_deep": True,
            "train_origin": "2024-02", "train_horizon": 1,
            "holdout_origin": "2024-02", "holdout_horizon": 12,
            "scenarios": ["baseline", "mid", "best"], "baseline_scenario": "baseline",
            "discount_rate": disc_rate, "periods_per_year": 12.0,
            "driver_mode": "frozen_at_origin", "allowed_realized_drivers": None,
            "scored_targets": ["cases"], "policy_information_cutoff": "2024-02",
            "cea_spec": {"cost_targets": ["cost"], "health_target": "qaly", "higher_is_better": True},
            "answer_meta": {
                "schema_version": 2, "pipeline": "v5", "final_state": "PUBLISHED", "verdict": "CERTIFIED",
                "study_verdict": "CERTIFIED", "committed_digest": "sha256:test", "claim_tiers": {},
                "holdout_metrics": {}, "decisions": {"primary_recommendation": "best"},
                "scope_declarations": ["ok"], "blocking_violations": [], "open_pivotal_count": 0, "host_numbers": {},
            },
        }
        (ws / "model" / "_dmb_repro" / "repro_config.json").write_text(json.dumps(repro_cfg), encoding="utf-8")
        out_lib, out_std = tmp_path / f"out_lib_{disc_rate}", tmp_path / f"out_std_{disc_rate}"
        p_lib = _run_repro_subproc(ws, out_lib, ws / "data_collected", standalone=False)
        p_std = _run_repro_subproc(ws, out_std, ws / "data_collected", standalone=True)
        assert p_lib.returncode == 0, f"lib dr={disc_rate}: {p_lib.stderr}"
        assert p_std.returncode == 0, f"std dr={disc_rate}: {p_std.stderr}"

        ans_lib = json.loads((out_lib / "answer.json").read_text(encoding="utf-8"))
        ans_std = json.loads((out_std / "answer.json").read_text(encoding="utf-8"))
        # #9 & #10: Exact parity on monthly ISO discounting + extended dominance (ICER=55, NOT 10!)
        assert ans_lib["scalar_outputs"]["best_icer"]["point"] == pytest.approx(55.0, rel=1e-6)
        assert ans_std["scalar_outputs"]["best_icer"]["point"] == pytest.approx(55.0, rel=1e-6)
        assert set(ans_std["scalar_outputs"]) == set(ans_lib["scalar_outputs"])
        for sk in ans_lib["scalar_outputs"]:
            assert ans_std["scalar_outputs"][sk]["point"] == pytest.approx(ans_lib["scalar_outputs"][sk]["point"], rel=1e-6)
        if disc_rate == 0.0:
            assert ans_std["scalar_outputs"]["best_inc_cost"]["point"] == pytest.approx(110.0, rel=1e-6)
        # #8: Standalone calibration includes BOTH train & rolling and sums strata (10 + 20 = 30, NOT 15!)
        cal_std = list(csv.DictReader((out_std / "calibration_fit.csv").open(encoding="utf-8")))
        assert {"train", "rolling"} == {r["split"] for r in cal_std}
        assert all(float(r["modeled"]) == pytest.approx(30.0) for r in cal_std)

    # #11: Invalid NaN forecasts MUST fail in BOTH library and standalone (never succeed as CERTIFIED or emit NaN JSON!)
    (ws / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "def forecast_batch(draws, data, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    return pd.DataFrame([{'scenario': sc, 'draw_id': 0, 'seed': 0, 'period': '2024-03', 'cases': float('nan'), 'cost': 0.0, 'qaly': 0.0} for sc in scenarios])\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="validation failed"):
        run_dmb_repro_offline(ws, tmp_path / "nan_lib", ws / "data_collected")
    p_nan = _run_repro_subproc(ws, tmp_path / "nan_std", ws / "data_collected", standalone=True)
    assert p_nan.returncode != 0


def test_codex_11_13_18_19_20_21_22_23_unit_regressions() -> None:
    """Unit regressions for #11 SD overflow, #13 provenance, #18 dates, #19 cal keys, #20 scalar collisions, #21 decimal prose, #22 bib, #23 harbor bounds."""
    # #11: Overflow-safe SD on 1e200 draws
    q = summarize_draws_quantiles(pd.DataFrame({"big": [1e200, 1.0001e200, 0.9999e200]}))
    assert math.isfinite(q["big"]["median"])
    assert q["big"]["sd"] is None or math.isfinite(q["big"]["sd"])
    json.dumps(q, allow_nan=False)

    # #13: Explicit dataset provenance + zero fabricated first-source fallback on unrelated calibrated params
    m = build_stage1_data_manifest(
        [("observations.csv", "sha256:aa", "obs"), ("drivers/x.csv", "sha256:bb", "drv"), ("literature_evidence.csv", "sha256:cc", "ev")],
        {"sources": [{"url": "https://surv.example.org/d1"}, {"url": "https://drv.example.org/x", "filename": "drivers/x.csv"}]},
        ev_df=pd.DataFrame({"source_url_or_doi": ["10.1016/S0140-6736(20)30183-5"]}),
    )
    dmap = {r["filename"]: r for r in m["datasets"]}
    assert dmap["observations.csv"]["source_url"] == "https://surv.example.org/d1"
    assert dmap["drivers/x.csv"]["source_url"] == "https://drv.example.org/x"
    assert dmap["literature_evidence.csv"]["source_url"] == "https://doi.org/10.1016/S0140-6736(20)30183-5"

    # #22: Lancet parenthesized DOI, PMID normalization, evidence dedup, lower/upper manifest bounds, no fabricated source (#13)
    bib = build_dmb_bibliography(
        {"sources": [
            {"citation": "Lancet 2020 doi:10.1016/S0140-6736(20)30183-5"},
            {"citation": "PubMed note PMID: 12345678"},
        ]},
        [
            {"parameter": "eff", "value": "0.5", "population": "all", "endpoint": "inf", "source_url_or_doi": "doi:10.1016/S0140-6736(20)30183-5"},
            {"parameter": "eff", "value": "0.5", "population": "all", "endpoint": "inf", "source_url_or_doi": "doi:10.1016/S0140-6736(20)30183-5"},
            {"parameter": "dur", "value": "5.0", "population": "all", "endpoint": "days", "source_url_or_doi": "PMID: 12345678"},
        ],
        {"parameters": [{"name": "beta", "role": "calibrated", "lower": 0.1, "upper": 0.9}]},
        {"beta": {"median": 0.42, "ci_low": 0.3, "ci_high": 0.6}},
    )
    assert any(p.get("doi") == "10.1016/S0140-6736(20)30183-5" for p in bib["papers"])
    pmid_papers = [p for p in bib["papers"] if p.get("pmid") == "12345678"]
    assert len(pmid_papers) == 1 and "doi.org" not in pmid_papers[0]["url"] and "pubmed.ncbi.nlm.nih.gov/12345678" in pmid_papers[0]["url"]
    assert sum(1 for p in bib["parameters"] if p["name"] == "eff") == 1
    beta_p = next(p for p in bib["parameters"] if p["name"] == "beta")
    assert beta_p["lower"] == 0.1 and beta_p["upper"] == 0.9
    assert "source_url" not in beta_p and "source_doi" not in beta_p

    # #18: make_fit_row canonicalizes date, Timestamp, Period for strict JSON
    for p_val in (dt.date(2024, 2, 1), pd.Timestamp("2024-02-01"), pd.Period("2024-02", freq="M")):
        row = make_fit_row("train", (p_val,), False, "cases", 10.0, (1.0, 1.0, 0.5, 11.0, 9.0, 13.0))
        json.dumps(row, allow_nan=False)

    # #19: Overlapping splits rejected; calibration.json benchmark keys do not collide
    s2a_ov = {"train_report": {"fit_rows": [{"period": 2020, "stratum": "", "metric": "cases", "observed": 10, "modeled": 10, "ci_low": 9, "ci_high": 11}]}}
    ho_ov = {"holdout_report": {"fit_rows": [{"period": 2020, "stratum": "", "metric": "cases", "observed": 10, "modeled": 10, "ci_low": 9, "ci_high": 11}]}}
    with pytest.raises(SchemaError, match="Overlapping"):
        build_calibration_fit_rows(s2a_ov, ho_ov, published=True)
    cal_col = build_calibration_json(
        {"train_report": {"fit_rows": [
            {"period": 2020, "stratum": "a_b", "metric": "c", "observed": 10, "modeled": 10, "ci_low": 9, "ci_high": 11},
            {"period": 2020, "stratum": "a", "metric": "b_c", "observed": 20, "modeled": 20, "ci_low": 19, "ci_high": 21},
        ]}},
        None, {}, published=False,
    )
    assert {"2020|a_b|c", "2020|a|b_c"} <= set(cal_col["empirical_benchmarks"])
    assert cal_col["empirical_benchmarks"]["2020|a_b|c"]["observed"] == 10.0
    assert cal_col["empirical_benchmarks"]["2020|a|b_c"]["observed"] == 20.0

    # #20: Distinct scenarios arm-a vs arm_a produce collision-free scalar keys
    sc_out = build_dmb_scalar_outputs(
        {"arm-a": {"cases": {"point": 100.0, "ci_low": 90.0, "ci_high": 110.0}},
         "arm_a": {"cases": {"point": 200.0, "ci_low": 180.0, "ci_high": 220.0}}},
        None,
    )
    assert len(sc_out) == 2 and {v["point"] for v in sc_out.values()} == {100.0, 200.0}

    # #21: Fixed-point comma-grouped decimal prose (no scientific notation) for large and tiny numbers
    rep = augment_report_with_traceability(
        "# Report\n",
        {"scalar_outputs": {
            "big": {"point": 1234567.0, "ci_low": 1200000.0, "ci_high": 1300000.0},
            "tiny": {"point": 0.00001234, "ci_low": 0.00001, "ci_high": 0.00002},
            "neg": {"point": -98765432.0, "ci_low": -99000000.0, "ci_high": -98000000.0},
        }},
        {"papers": []},
    )
    assert "1,234,567" in rep and "0.00001234" in rep and "-98,765,432" in rep
    assert "e+" not in rep.lower() and "e-" not in rep.lower()

    # #23: Harbor rejects invalid sprint limits and nonfinite budgets
    base_opts = dict(
        builder="claude", builder_model="claude-opus-5-5", critic="openai_api", critic_model="gpt-6.2-sol-healthcare",
        critic_fallback_model="", mode="deep", pipeline="v5", v5_spec=None, v5_parallel_branches=2,
        v5_dmb_export=True, v5_builder_harness="sprint", v5_max_sprints=3, v5_sprint_budget_usd=25.0,
        v5_sprint_evaluator="llm", v5_branch_deadline=5400.0, v5_post_unlock_grace=900.0,
        v5_max_critic_repairs=2, v5_critic_repair_deadline=2700.0,
        consortium_boxloop=None, idle_timeout_s=900, exec_timeout_sec=14400,
        max_cal_repairs=2, max_verify_repairs=1, enable_stage2a5_mech_gate=True, export_docx=False,
        state_dir="/tmp/st", resume_from=None, prepared_intake=False,
    )
    for bad_kw in (
        {"v5_max_sprints": 0},
        {"v5_max_sprints": -1},
        {"v5_max_sprints": True},
        {"v5_sprint_budget_usd": float("nan")},
        {"v5_sprint_budget_usd": float("inf")},
        {"v5_sprint_budget_usd": -1.0},
        {"v5_branch_deadline": 0.0},
    ):
        with pytest.raises(ValueError):
            harbor_agent.build_cli_command(SimpleNamespace(**{**base_opts, **bad_kw}), "/logs/v3_logs", "/logs/v3_run.log")

