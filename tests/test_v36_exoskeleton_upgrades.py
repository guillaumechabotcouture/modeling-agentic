"""Unit tests for v3.6 exoskeleton upgrades (P0-1, P0-2, P1-1, P1-2, P2-1).

Zero domain literals — uses synthetic generic fixtures throughout.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import verifier
from v3.consortium import score_consortium_prototypes
from v3.holdout_seal import HoldoutSealManager, select_calibration_freeze_files
from v3.lib.acquire import EvidenceStore, strip_holdout_csv_text
from v3.orchestrator import V3Config, V3Orchestrator
from v3.snapshots import evaluate_repair_progress


def _write_prototype(work: Path, rows: list[str], diag: dict[str, Any]) -> None:
    (work / "model").mkdir(parents=True, exist_ok=True)
    (work / "output").mkdir(parents=True, exist_ok=True)
    (work / "model" / "prototype_engine.py").write_text("def run():\n    return 1\n" * 15, encoding="utf-8")
    (work / "output" / "prototype_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    (work / "output" / "prototype_diagnostics.json").write_text(json.dumps(diag), encoding="utf-8")


def test_p01_consortium_disqualifies_shock_noise_sponge_and_persistence_loser() -> None:
    """P0-1: Shock-conditioned Charter A collapsing on rolling/free-run loses to clean unconditioned Charter B."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wa, wb = root / "work_A", root / "work_B"
        # Charter A: tight conditioned train (WAPE~0.08) but catastrophic rolling (WAPE=0.95) worse than persistence (~0.25)
        rows_a = [
            "2010,all,cases,train,100,98,80,120",
            "2011,all,cases,train,120,115,90,140",
            "2012,all,cases,train,140,132,110,160",
            "2013,all,cases,train,160,150,120,180",
            "2014,all,cases,rolling_fold1,180,15,5,40",
            "2015,all,cases,rolling_fold1,200,10,5,40",
        ]
        # Charter B: modest train (WAPE~0.14) and strong rolling (WAPE~0.11) beating naive persistence
        rows_b = [
            "2010,all,cases,train,100,112,80,140",
            "2011,all,cases,train,120,105,85,145",
            "2012,all,cases,train,140,155,110,190",
            "2013,all,cases,train,160,142,115,195",
            "2014,all,cases,rolling_fold1,180,165,130,210",
            "2015,all,cases,rolling_fold1,200,178,140,225",
        ]
        _write_prototype(wa, rows_a, {"charter": "A", "free_run_train_wape": 0.92, "conditioned_train_wape": 0.08})
        _write_prototype(wb, rows_b, {"charter": "B", "free_run_train_wape": 0.14})

        bo = score_consortium_prototypes(wa, wb)
        assert bo["A"]["noise_sponge_collapse"] is True
        assert bo["A"]["eligible_winner"] is False
        assert bo["B"]["noise_sponge_collapse"] is False
        assert bo["B"]["eligible_winner"] is True
        assert bo["B"]["pre_holdout_metrics"]["rolling_beats_persistence"] is True
        rec = bo["bakeoff_recommendation"]
        assert rec["recommended_charter"] == "B"
        assert rec["both_failed_free_run"] is False

        # When BOTH fail free-run / persistence, recommend discarding both skeletons
        _write_prototype(wb, rows_a, {"charter": "B", "free_run_train_wape": 1.10, "conditioned_train_wape": 0.10})
        bo2 = score_consortium_prototypes(wa, wb)
        assert bo2["bakeoff_recommendation"]["recommended_charter"] == "NEITHER_REPLACE_SKELETON"
        assert bo2["bakeoff_recommendation"]["both_failed_free_run"] is True


def test_p02_deterministic_stage2a_ess_fold_rhat_and_status_gates() -> None:
    """P0-2: Stage 2a calibration verifier hard-fails low deep-mode ESS, unconverged fold R-hat, heavy degenerate drop, and ready=False."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "output").mkdir(parents=True)
        (app / "output" / "fig1_data_and_fit.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        rows = [
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
            "2014,all,cases,train,100,95,70,130",
            "2015,all,cases,train,110,105,75,140",
            "2016,all,cases,train,120,118,85,155",
            "2017,all,cases,train,130,126,95,165",
            "2018,all,cases,train,140,135,100,175",
            "2019,all,cases,rolling_origin,150,140,100,185",
            "2020,all,cases,rolling_origin,160,152,110,195",
            "2021,all,cases,rolling_origin,170,160,115,210",
            "2022,all,cases,rolling_origin,180,172,125,220",
        ]
        (app / "output" / "calibration_fit.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        cal_doc = {
            "sampler": {
                "method": "adaptive_is",
                "ess": 330.9,
                "rhat_max": 1.019,
                "pareto_k": 0.38,
                "deep_mode_ess_target": 1000,
                "deep_mode_ess_target_met": False,
            },
            "stage2a_status": {
                "acceptance_gates_cleared": False,
                "ready_for_policy_runs": False,
            },
            "rolling_origin": {
                "fold_rhat_max": {"h1": [1.03, 1.02], "h2": [1.02, 1.65]},
            },
            "ensemble_stacking": {
                "weights": {"h1": 1.0, "h2": 0.0},
                "effective_n_models": 1.0,
                "n_rows_total": 6,
                "n_degenerate_rows_excluded": 2,
                "min_fold_ess_observed": 15.1,
            },
            "identifiability": {"n_free_params": 4, "n_train_obs": 12, "obs_per_param": 3.0},
        }
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")

        hard: list[str] = []
        warn: list[str] = []
        metrics: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
        joined = " | ".join(hard)
        assert "low deep-mode posterior ESS=330.9" in joined, hard
        assert "ready_for_policy_runs=False" in joined, hard
        assert "max fold R-hat=1.650" in joined, hard
        assert "degenerate rolling-origin stacking collapse" in joined, hard

        # Fix all four -> Stage 2a passes cleanly!
        cal_doc["sampler"]["ess"] = 1050.0
        cal_doc["sampler"]["deep_mode_ess_target_met"] = True
        cal_doc["stage2a_status"] = {"acceptance_gates_cleared": True, "ready_for_policy_runs": True}
        cal_doc["rolling_origin"]["fold_rhat_max"] = {"h1": [1.02, 1.01], "h2": [1.02, 1.04]}
        cal_doc["ensemble_stacking"].update({"weights": {"h1": 0.65, "h2": 0.35}, "effective_n_models": 1.83, "min_fold_ess_observed": 120.0, "n_degenerate_rows_excluded": 0})
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
        hard2: list[str] = []
        warn2: list[str] = []
        verifier.check_calibration_and_holdout(app, hard2, warn2, {}, sealed_preholdout=True, stage="cal")
        assert hard2 == [], hard2


def test_p11_holdout_looks_stays_one_across_driver_edits_but_increments_on_calibration_edits() -> None:
    """P1-1: Editing reproduce.py / figures.py / docs post-unlock keeps holdout_looks==1; editing calibrate.py bumps -> 2."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, state = root / "app", root / "state"
        (app / "data_collected").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "data_collected" / "series.csv").write_text(
            "year,value\n2015,10\n2016,12\n2017,15\n2018,20\n2019,22\n", encoding="utf-8"
        )
        (app / "decision_contract.yaml").write_text(
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2018\n",
            encoding="utf-8",
        )
        # Core calibration files + non-calibration driver/doc files in model/
        (app / "model" / "calibrate.py").write_text("PARAMS = {'a': 1.0}\n", encoding="utf-8")
        (app / "model" / "engine.py").write_text("def step(x): return x\n", encoding="utf-8")
        (app / "model" / "reproduce.py").write_text("# stage 2a draft\n", encoding="utf-8")
        (app / "model" / "figures.py").write_text("# stage 2a plots\n", encoding="utf-8")
        (app / "model" / "physics_memo.md").write_text("# memo\n", encoding="utf-8")

        cal_f, drv_f = select_calibration_freeze_files(app / "model")
        assert set(cal_f) == {"calibrate.py", "engine.py"}
        assert set(drv_f) == {"reproduce.py", "figures.py", "physics_memo.md"}

        mgr = HoldoutSealManager(app, state)
        assert mgr.seal_from_contract()["seal_status"] == "sealed"
        ul = mgr.unlock_for_holdout()
        assert ul["holdout_looks"] == 1

        # Stage 2b, Stage 4a, Stage 4b edit reproduce.py + figures.py + add policy.py -> holdout_looks MUST stay 1!
        for idx in range(3):
            (app / "model" / "reproduce.py").write_text(f"# stage 4 repair {idx}\n", encoding="utf-8")
            (app / "model" / "figures.py").write_text(f"# updated plot {idx}\n", encoding="utf-8")
            (app / "model" / "policy.py").write_text(f"# scenario {idx}\n", encoding="utf-8")
            led = mgr.record_post_unlock_evaluation(label=f"verify_{idx}")
            assert led["holdout_looks"] == 1, led
            assert led["post_unlock_driver_edits"] == idx + 1

        # OS chmod 0444 blocks accidental overwrites; even if bypassed (e.g. chmod 0644 / root), hash audit bumps holdout_looks -> 2!
        cal_py = app / "model" / "calibrate.py"
        if os.geteuid() != 0:
            try:
                cal_py.write_text("PARAMS = {'a': 2.5}\n", encoding="utf-8")
                raise AssertionError("Expected PermissionError writing 0444 frozen calibrate.py")
            except PermissionError:
                pass
        os.chmod(cal_py, 0o644)
        cal_py.write_text("PARAMS = {'a': 2.5}\n", encoding="utf-8")
        led_tamper = mgr.record_post_unlock_evaluation(label="verify_recal")
        assert led_tamper["holdout_looks"] == 2
        audit = json.loads((app / "output" / "holdout_seal_audit.json").read_text(encoding="utf-8"))
        assert audit["holdout_looks"] == 2
        assert audit["post_unlock_driver_edits"] == 3


def test_p12_and_p21_blocked_diagnostic_allows_missing_model_spec_and_consolidates_2a5() -> None:
    """P1-2 + P2-1: Blocked report can create missing output/model_spec.yaml without mutation rollback, and deep consolidation skips redundant middle repair."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, logs, state = root / "app", root / "logs", root / "state"
        events: list[str] = []

        def builder(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            events.append(tag)
            (app / "data_collected").mkdir(parents=True, exist_ok=True)
            (app / "model").mkdir(parents=True, exist_ok=True)
            (app / "output").mkdir(parents=True, exist_ok=True)
            if tag == "stage1_acquire_eda":
                raw_bytes = b"year,val\n2015,10\n2018,20\n"
                (app / "data_collected" / "raw.csv").write_bytes(raw_bytes)
                raw_sha = hashlib.sha256(raw_bytes).hexdigest()
                (app / "data_collected" / "manifest.json").write_text(
                    json.dumps({"files": [{"filename": "raw.csv", "source_url": "https://example.org/raw.csv", "sha256": raw_sha}]}),
                    encoding="utf-8",
                )
                (app / "decision_contract.yaml").write_text(
                    "primary_claims:\n  trend:\n    statement: Empirical baseline\n    claim_type: empirical_forensic\n"
                    "  policy_rank:\n    statement: Intervention rank\n    claim_type: policy_ranking\n",
                    encoding="utf-8",
                )
            elif tag == "stage2a_model_calibrate":
                (app / "model" / "calibrate.py").write_text("x = 1\n", encoding="utf-8")
                (app / "model" / "reproduce.py").write_text("import calibrate\n", encoding="utf-8")
                (app / "output" / "calibration.json").write_text('{"ok": false}', encoding="utf-8")
            elif tag == "stage5_blocked_diagnostic_report":
                (app / "output" / "report.md").write_text("# STATUS: BLOCKED\n" + "Detail " * 120, encoding="utf-8")
                (app / "output" / "publication_brief.md").write_text("# STATUS: BLOCKED\n" + "Summary " * 120, encoding="utf-8")
                (app / "output" / "answer.json").write_text('{"decision_readiness": "blocked_calibration"}', encoding="utf-8")
                (app / "output" / "model_spec.yaml").write_text("model_name: attempted_v1\ncompartments: [S, I, R]\n", encoding="utf-8")
                (app / "output" / "bibliography.json").write_text('{"papers": [], "parameters": []}', encoding="utf-8")
                (app / "output" / "claim_provenance.json").write_text(
                    json.dumps({
                        "claims": {
                            "trend": {"data_refs": ["raw.csv"], "bib_refs": [], "assumptions": []},
                            "policy_rank": {"data_refs": ["raw.csv"], "bib_refs": [], "assumptions": ["withheld"]},
                        }
                    }),
                    encoding="utf-8",
                )
            return {"rc": 0, "cost_usd": 1.0, "final_text": "ok"}

        def critic(*, tag: str, **_: Any) -> dict[str, Any]:
            events.append(tag)
            if tag == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE", "summary": "broken dynamics",
                        "critical_issues": [{
                            "id": "MECH-01", "severity": "HIGH",
                            "decision_impact": "pivotal_direction",
                            "root_cause": "fixable_formulation_or_data",
                            "affected_claims": ["policy_rank"],
                            "claim": "Free run collapses", "evidence": "e", "fix": "replace skeleton",
                        }],
                    }),
                }
            if tag in ("stage2a5_finding_recheck", "stage2a5_pivotal_backtrack_recheck"):
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": json.dumps({
                        "verdict": "REVISE",
                        "assessments": [{
                            "review_id": "pre_policy_mechanistic:1",
                            "status": "open",
                            "decision_impact": "pivotal_direction",
                            "root_cause": "fixable_formulation_or_data",
                            "affected_claims": ["policy_rank"],
                            "repair": "Replace dynamic engine skeleton",
                        }],
                    }),
                }
            return {"rc": 0, "cost_usd": 0.1, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

        def verify(*, stage: str, **_: Any) -> dict[str, Any]:
            return {"ok": False, "hard_failures": ["rolling collapse"], "warnings": [], "metrics": {}}

        cfg = V3Config(
            app_dir=app, log_dir=logs, state_dir=state, builder="claude", critic="codex",
            mode="deep", consortium_boxloop=False, enable_g1_structural_autopsy=False,
            enable_stage125_gate=False, max_cal_repairs=0, consolidate_stage2a5_repairs=True,
        )
        meta = V3Orchestrator(cfg, builder_runner=builder, critic_runner=critic, verify_runner=verify).run("Test")
        assert meta["status"] == "blocked_calibration"
        # P2-1: Redundant middle stage2a5_finding_repair skipped straight into stage2a5_pivotal_backtrack!
        assert "stage2a5_pre_policy_repair" in events
        assert "stage2a5_finding_repair" not in events
        assert "stage2a5_pivotal_backtrack" in events
        # P1-2: Missing output/model_spec.yaml was allowed & audited cleanly without triggering mutation rollback!
        assert meta["stage5_blocked_diagnostic_ok"] is True
        assert meta["stage5_blocked_diagnostic_mutated_files"] == []
        da = meta["blocked_diagnostic_audit"]
        assert da["model_spec_present"] is True
        assert da["model_spec_valid"] is True
        assert da["claim_provenance_present"] is True
        assert da["claim_provenance_verified"] is True, da
        assert da["reproduce_py_thin_wrapper"] is True


def test_p21_evidence_store_preprint_holdout_strip() -> None:
    """P2-1: EvidenceStore.preview_csv with holdout_cutoff_year hides post-cutoff rows while archiving full file on disk."""
    with tempfile.TemporaryDirectory() as td:
        store = EvidenceStore(Path(td) / "data_collected", holdout_cutoff_year=2018)
        raw_csv = "year,age_group,cases\n2016,0-4,50\n2017,0-4,60\n2018,0-4,110\n2019-06-01,0-4,130\n"
        store.save_bytes("surv.csv", raw_csv.encode("utf-8"), source="Registry", url="https://example.org/surv.csv", description="counts")

        filtered, n_drop, cols = strip_holdout_csv_text(raw_csv, 2018)
        assert n_drop == 2 and cols == ["year"]
        assert "2018" not in filtered and "2019" not in filtered and "2017" in filtered

        prev = store.preview_csv("surv.csv", max_rows=20)
        assert prev["n_rows_total"] == 4
        assert prev["n_rows_visible"] == 2
        assert prev["n_rows_withheld_post_cutoff"] == 2
        assert all(int(str(r["year"])[:4]) < 2018 for r in prev["sample_rows"])
        # Raw file on disk remains intact for later HoldoutSealManager vaulting & post-unlock evaluation!
        assert "2019-06-01" in (Path(td) / "data_collected" / "surv.csv").read_text(encoding="utf-8")


def test_adversarial_consortium_loopholes_and_origin_persistence() -> None:
    """Codex P0-2 / P1-1 / P2-3: Header-only CSV rejected, nested audit parsed, origin-fixed persistence, near-zero baseline enforced."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Header-only CSVs cannot win -> INSUFFICIENT_EVIDENCE (NOT both_failed_free_run!)
        wa, wb = root / "empty_A", root / "empty_B"
        _write_prototype(wa, [], {"charter": "A"})
        _write_prototype(wb, [], {"charter": "B"})
        bo_empty = score_consortium_prototypes(wa, wb)
        assert bo_empty["A"]["eligible_winner"] is False and bo_empty["A"]["evidence_available"] is False
        assert bo_empty["bakeoff_recommendation"]["recommended_charter"] == "INSUFFICIENT_EVIDENCE"
        assert bo_empty["bakeoff_recommendation"]["both_unavailable"] is True
        assert bo_empty["bakeoff_recommendation"]["both_failed_free_run"] is False

        # 2. Nested v3.lib.calib.free_run_vs_filtered_audit schema with 0.40 vs 0.10 MUST disqualify noise-sponge!
        rows_ok = [
            "2010,all,cases,train,100,98,80,120",
            "2011,all,cases,train,110,105,85,130",
            "2012,all,cases,rolling_fold1,120,115,90,145",
        ]
        _write_prototype(wa, rows_ok, {"charter": "A", "free_run": {"wape": 0.40}, "filtered": {"wape": 0.10}})
        _write_prototype(wb, rows_ok, {"charter": "B", "free_run": {"wape": 0.12}})
        bo_nest = score_consortium_prototypes(wa, wb)
        assert bo_nest["A"]["noise_sponge_collapse"] is True and bo_nest["A"]["eligible_winner"] is False
        assert bo_nest["bakeoff_recommendation"]["recommended_charter"] == "B"

        # 3. Origin-fixed multi-step persistence (no within-fold leakage!):
        # Train ends at 2010=100. Multi-step fold1 predicts 2011=150 (mod=120), 2012=200 (mod=110) ->
        # Origin-fixed persistence predicts 100 for BOTH steps -> pers error = |150-100|+|200-100| = 150 / 350 = 0.4286.
        # Leaked lag-1 persistence would predict 150 for 2012 -> error = 100 / 350 = 0.2857!
        # Model predicts 120, 110 -> error = 30+90 = 120 / 350 = 0.3429 (beats origin-fixed 0.4286, would lose to leaked 0.2857!).
        rows_ms = [
            "2009,all,cases,train,90,92,70,110",
            "2010,all,cases,train,100,101,80,120",
            "2011,all,cases,rolling_fold1,150,120,90,170",
            "2012,all,cases,rolling_fold1,200,110,80,220",
        ]
        _write_prototype(wa, rows_ms, {"charter": "A"})
        # Near-zero persistence baseline (constant series 100->100, pers_wape=0.0) vs model error 0.30 MUST fail!
        rows_zero_pers = [
            "2009,all,cases,train,100,100,90,110",
            "2010,all,cases,train,100,100,90,110",
            "2011,all,cases,rolling_fold1,100,70,50,120",
        ]
        _write_prototype(wb, rows_zero_pers, {"charter": "B"})
        bo_ms = score_consortium_prototypes(wa, wb)
        assert bo_ms["A"]["pre_holdout_metrics"]["rolling_beats_persistence"] is True, bo_ms["A"]
        assert bo_ms["A"]["eligible_winner"] is True
        assert bo_ms["B"]["pre_holdout_metrics"]["rolling_beats_persistence"] is False, bo_ms["B"]
        assert bo_ms["B"]["eligible_winner"] is False


def test_adversarial_stage2a_deep_ess_stacking_and_scoped_status() -> None:
    """Codex P0-3 / P0-4 / P1-2 / P2-2: Host is_deep ESS floor, 0/6 usable fold hard fail, Infinity safe, scoped status."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        (app / "output").mkdir(parents=True)
        (app / "output" / "fig1_data_and_fit.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        rows = [
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high",
            "2014,all,cases,train,100,98,80,120",
            "2015,all,cases,train,110,108,85,130",
            "2016,all,cases,train,120,118,95,145",
            "2017,all,cases,rolling_origin,130,125,100,155",
            "2018,all,cases,rolling_origin,140,136,110,165",
        ]
        (app / "output" / "calibration_fit.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

        # 1. Host is_deep=True MUST fail ESS=330 even when builder omits deep_mode_ess_target metadata!
        #    AND all-degenerate 0/6 usable rows with uniform 0.5/0.5 weights MUST hard-fail!
        #    AND quoted "false" on stage2a_status MUST be caught!
        cal_doc = {
            "sampler": {"method": "adaptive_is", "ess": 330.0, "rhat_max": 1.02},
            "stage2a_status": {"acceptance_gates_cleared": "false"},
            "ensemble_stacking": {
                "weights": {"h1": 0.5, "h2": 0.5},
                "n_rows_total": 6,
                "n_rows_used": 0,
                "n_degenerate_rows_excluded": 6,
            },
            "identifiability": {"n_free_params": 2, "n_train_obs": 10},
        }
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
        hard, warn, metrics = [], [], {}
        verifier.check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal", is_deep=True)
        joined = " | ".join(hard)
        assert "low deep-mode posterior ESS=330.0" in joined, hard
        assert "0/6 rows survived" in joined, hard
        assert "ready_for_policy_runs=False" in joined, hard

        # 2. Malformed n_rows_total="Infinity" MUST NOT crash (structured hard failure instead of OverflowError!)
        cal_doc["sampler"]["ess"] = 700.0
        cal_doc["sampler"]["deep_mode_ess_target"] = 1000
        cal_doc["stage2a_status"] = {"acceptance_gates_cleared": True}
        cal_doc["ensemble_stacking"] = {"weights": {"h1": 0.5, "h2": 0.5}, "n_rows_total": "Infinity", "n_degenerate_rows_excluded": 1.5}
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
        hard_inf, warn_inf, met_inf = [], [], {}
        verifier.check_calibration_and_holdout(app, hard_inf, warn_inf, met_inf, sealed_preholdout=True, stage="cal", is_deep=True)
        assert any("invalid ensemble_stacking count 'n_rows_total'" in h for h in hard_inf), hard_inf
        assert any("invalid ensemble_stacking count 'n_degenerate_rows_excluded'" in h for h in hard_inf), hard_inf
        assert met_inf.get("deep_ess_status") == "above_floor_below_target"
        assert any("missed target (1000)" in w for w in warn_inf), warn_inf

        # 3. Fold R-hat checked even WITHOUT ensemble_stacking, while honoring excluded_folds!
        cal_doc.pop("ensemble_stacking")
        cal_doc["rolling_origin"] = {"fold_rhat_max": {"h1": [1.02, 1.85]}, "excluded_folds": [1]}
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
        hard_ex, warn_ex = [], []
        verifier.check_calibration_and_holdout(app, hard_ex, warn_ex, {}, sealed_preholdout=True, stage="cal", is_deep=True)
        assert hard_ex == [], hard_ex  # fold 1 was legitimately excluded

        cal_doc["rolling_origin"]["excluded_folds"] = []
        (app / "output" / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
        hard_rh = []
        verifier.check_calibration_and_holdout(app, hard_rh, [], {}, sealed_preholdout=True, stage="cal", is_deep=True)
        assert any("max fold R-hat=1.850" in h for h in hard_rh), hard_rh

        # 4. Codex P1-2: Single scoped PIVOTAL_TARGET_MISS + STAGE2A_STATUS_NOT_READY still admits independent passing claim!
        admitted, reason = V3Orchestrator._policy_gate_decision(
            {
                "ok": False,
                "hard_failures": [
                    "pivotal target 't1' missed observed anchor",
                    "calibration.json stage2a_status explicitly reports ready_for_policy_runs=False / acceptance_gates_cleared=False",
                ],
                "metrics": {"pivotal_target_results": [{"target_id": "t1", "claims": ["c1"], "passed": False, "identifiable_from_data": True}]},
            },
            {"all_claims_pivotal_blocked": False, "all_policy_claims_pivotal_blocked": False, "pivotal_blocked_claims": ["c1"]},
            {"c1": "Claim 1", "c2": "Independent Claim 2"},
        )
        assert admitted is True and reason == "scoped_partial_claims", (admitted, reason)


def test_adversarial_holdout_seal_smuggling_and_driver_add_delete() -> None:
    """Codex P0-1 / P2-1: Config YAML frozen, new driver add/delete tracked, calibration smuggling via policy.py caught."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, state = root / "app", root / "state"
        (app / "data_collected").mkdir(parents=True)
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "data_collected" / "series.csv").write_text("year,value\n2016,10\n2017,12\n2018,20\n", encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2018\n",
            encoding="utf-8",
        )
        (app / "model" / "engine.py").write_text("def step(x): return x\n", encoding="utf-8")
        (app / "model" / "settings.yaml").write_text("beta: 1.2\n", encoding="utf-8")
        (app / "output" / "calibration.json").write_text(
            json.dumps({
                "stage": "stage2a",
                "wall_seconds": 12.1,
                "timing_seconds": {"pre_calibration": 1.82, "total": 8.18},
                "sampler": {"ess": 900.0, "sec_per_1k_evals": 0.044},
                "fitted_params": {"beta": 1.2},
                "fit_statistics": {"train_wape": 0.08},
            }),
            encoding="utf-8",
        )
        (app / "output" / "calibration_fit.csv").write_text("period,split,observed,modeled\n2016,train,10,10.1\n2017,train,12,11.9\n", encoding="utf-8")
        (app / "output" / "posterior_draws.json").write_text('{"beta": [1.1, 1.2, 1.3]}', encoding="utf-8")

        cal_f, drv_f = select_calibration_freeze_files(app / "model")
        assert "settings.yaml" in cal_f and "engine.py" in cal_f and drv_f == {}

        mgr = HoldoutSealManager(app, state)
        assert mgr.seal_from_contract()["seal_status"] == "sealed"
        assert mgr.unlock_for_holdout()["holdout_looks"] == 1

        # Adding a brand-new policy.py + engine_probe.py, updating stage/wall_seconds/timing_seconds/sec_per_1k_evals,
        # adding nested fit_statistics.holdout + Stage-3 empirical_benchmarks, re-serializing CSV floats with an extra
        # metadata column, appending holdout rows, and creating downstream policy_posterior_draws.csv MUST ALL keep
        # holdout_looks==1 while bumping post_unlock_driver_edits -> 1!
        (app / "model" / "policy.py").write_text("# pure policy script\n", encoding="utf-8")
        (app / "model" / "engine_probe.py").write_text("# downstream coupling probe\n", encoding="utf-8")
        (app / "output" / "calibration.json").write_text(
            json.dumps({
                "stage": "stage2b",
                "wall_seconds": 48.7,
                "timing_seconds": {"pre_calibration": 1.9, "total": 9.4},
                "sampler": {"ess": 900.0, "sec_per_1k_evals": 0.045},
                "empirical_benchmarks": {"mean_cases": 1030.0},
                "fitted_params": {"beta": 1.2},
                "fit_statistics": {"train_wape": 0.08, "holdout": {"wape": 0.12}},
                "holdout": {"wape": 0.12},
            }),
            encoding="utf-8",
        )
        (app / "output" / "calibration_fit.csv").write_text(
            "period,split,observed,modeled,note\n2016.0,train,10.0,10.100,ok\n2017.0,train,12.0,11.90,ok\n2018,holdout,20,19.0,ok\n",
            encoding="utf-8",
        )
        (app / "output" / "policy_posterior_draws.csv").write_text("arm,draw,val\nA,0,1.0\n", encoding="utf-8")
        l1 = mgr.record_post_unlock_evaluation(label="add_policy")
        assert l1["holdout_looks"] == 1 and l1["post_unlock_driver_edits"] == 1, l1

        # Deleting policy.py increments post_unlock_driver_edits -> 2 while keeping holdout_looks==1
        (app / "model" / "policy.py").unlink()
        l2 = mgr.record_post_unlock_evaluation(label="del_policy")
        assert l2["holdout_looks"] == 1 and l2["post_unlock_driver_edits"] == 2, l2

        # Smuggling calibration refit via policy.py (mutating fitted_params in output/calibration.json) MUST bump holdout_looks -> 2!
        (app / "model" / "policy.py").write_text("# smuggled refit\n", encoding="utf-8")
        (app / "output" / "calibration.json").write_text(
            json.dumps({"fitted_params": {"beta": 2.9}, "holdout": {"wape": 0.02}}), encoding="utf-8"
        )
        l3 = mgr.record_post_unlock_evaluation(label="smuggled_refit")
        assert l3["holdout_looks"] == 2, l3

        # Adding a new core file model/refit_helper.py MUST bump holdout_looks -> 3!
        (app / "model" / "refit_helper.py").write_text("def refit(): pass\n", encoding="utf-8")
        l4 = mgr.record_post_unlock_evaluation(label="new_core_file")
        assert l4["holdout_looks"] == 3, l4


def test_adversarial_preprint_csv_strip_quarters_metadata_and_env() -> None:
    """Codex P1-4: Quarter labels stripped, unparseable observation dates omitted (fail-closed), publication_year kept, env cutoff honored."""
    raw_csv = (
        "obs_period,publication_year,year_of_birth,cases\n"
        "2017-Q4,2025,2020,50\n"
        "2022-Q1,2023,2019,80\n"
        "TBD_DATE,2021,2015,90\n"
    )
    filtered, n_drop, cols = strip_holdout_csv_text(raw_csv, 2018)
    assert cols == ["obs_period"], cols
    assert n_drop == 2  # 2022-Q1 stripped + TBD_DATE fail-closed omitted
    assert "2017-Q4" in filtered and "2022-Q1" not in filtered and "TBD_DATE" not in filtered

    prev_env = os.environ.get("V3_HOLDOUT_CUTOFF_YEAR")
    try:
        os.environ["V3_HOLDOUT_CUTOFF_YEAR"] = "2018"
        with tempfile.TemporaryDirectory() as td:
            st = EvidenceStore(Path(td) / "data_collected")
            assert st.holdout_cutoff_year == 2018
    finally:
        if prev_env is None:
            os.environ.pop("V3_HOLDOUT_CUTOFF_YEAR", None)
        else:
            os.environ["V3_HOLDOUT_CUTOFF_YEAR"] = prev_env


def test_g1_wape_breakthrough_and_bg_interrupted_auto_resume() -> None:
    """G1 structural breakthrough retains -38% WAPE drop; rc=143 stale-calibration triggers foreground resume."""
    # Bug A: G1 structural breakthrough (-38% WAPE, clears FIT_ROLLING_WAPE, no new technical/convergence failures) -> KEEP!
    act_keep, rsn_keep = evaluate_repair_progress(
        {"ok": False, "n_hard": 4, "primary_wape": 0.9498},
        {"ok": False, "n_hard": 5, "primary_wape": 0.5888},
        prev_hard_codes=["FIT_ROLLING_WAPE", "FIT_AMPLITUDE_COLLAPSE", "FIT_POOLED_TRAIN_WAPE", "PIVOTAL_TARGET_MISS"],
        curr_hard_codes=["FIT_AMPLITUDE_COLLAPSE", "FIT_POOLED_TRAIN_WAPE", "PIVOTAL_TARGET_MISS", "PIVOTAL_TARGET_MISS", "PIVOTAL_TARGET_MISS"],
        allow_structural_wape_tradeoff=True,
    )
    assert act_keep == "continue_improved" and "structural_wape_breakthrough" in rsn_keep, (act_keep, rsn_keep)

    # Adding a convergence regression MUST STILL roll back even with -38% WAPE!
    act_rb, _ = evaluate_repair_progress(
        {"ok": False, "n_hard": 4, "primary_wape": 0.9498},
        {"ok": False, "n_hard": 5, "primary_wape": 0.5888},
        prev_hard_codes=["FIT_ROLLING_WAPE", "FIT_AMPLITUDE_COLLAPSE", "FIT_POOLED_TRAIN_WAPE", "PIVOTAL_TARGET_MISS"],
        curr_hard_codes=["CONV_RHAT", "FIT_AMPLITUDE_COLLAPSE", "FIT_POOLED_TRAIN_WAPE", "PIVOTAL_TARGET_MISS", "PIVOTAL_TARGET_MISS"],
        allow_structural_wape_tradeoff=True,
    )
    assert act_rb == "rollback_stop", act_rb

    # Bug B: rc=143 after model/ edit with unchanged output/calibration.json triggers 1 foreground resumption turn!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app, logs, state = root / "app", root / "logs", root / "state"
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "model" / "calibrate.py").write_text("v = 1\n", encoding="utf-8")
        (app / "output" / "calibration.json").write_text('{"v": 1}', encoding="utf-8")
        seen_tags: list[str] = []

        def fake_builder(*, tag: str, **_: Any) -> dict[str, Any]:
            seen_tags.append(tag)
            (app / "output" / "calibration.json").write_text('{"v": 2}', encoding="utf-8")
            return {"rc": 0, "turns": 5, "cost_usd": 1.0, "final_text": "done"}

        orch = V3Orchestrator(
            V3Config(app_dir=app, log_dir=logs, state_dir=state, builder="claude", critic="codex"),
            builder_runner=fake_builder,
        )
        pre_m, pre_c = orch._snapshot_cal_inputs()
        # Simulate builder editing model/ then dying with rc=143 before updating calibration.json
        (app / "model" / "calibrate.py").write_text("v = 2\n", encoding="utf-8")
        res = orch._resume_if_background_interrupted(
            "stage2a5_pivotal_backtrack",
            {"rc": 143, "turns": 69, "timed_out": False, "final_text": "still running in the background"},
            pre_m,
            pre_c,
            session_id="s_bt",
            budget=20.0,
        )
        assert seen_tags == ["stage2a5_pivotal_backtrack_fg_resume"], seen_tags
        assert res["rc"] == 0
        assert json.loads((app / "output" / "calibration.json").read_text(encoding="utf-8"))["v"] == 2


def test_shared_grid_consortium_cal_wallclock_reserve_and_backtrack_progress() -> None:
    """Shared-grid consortium prevents row-dropping Goodhart; Stage 2a/2a.5 reserves downstream wall-clock; backtrack keeps net closure."""
    # 1. Consortium shared-grid & coverage-asymmetry check:
    # Charter A drops hard strata (only 6 rows, raw rolling WAPE = 0.10); Charter B covers 14 rows including a hard stratum
    # (raw rolling WAPE = 0.22), yet beats A on the shared rows (0.04 vs 0.10)! Shared-grid scoring MUST pick B & flag asymmetry!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wa, wb = root / "asym_A", root / "asym_B"
        shared_tr = [
            "2010,nat,cases,train,100,101,80,120",
            "2011,nat,cases,train,110,111,85,135",
            "2012,nat,cases,train,120,121,95,145",
        ]
        shared_ro_a = [
            "2013,nat,cases,rolling_fold1,150,135,110,175",
            "2014,nat,cases,rolling_fold2,180,162,130,210",
        ]
        shared_ro_b = [
            "2013,nat,cases,rolling_fold1,150,144,120,175",
            "2014,nat,cases,rolling_fold2,180,173,145,210",
        ]
        extra_hard_b = [
            "2010,reg1,cases,train,50,55,30,80",
            "2011,reg1,cases,train,60,65,35,90",
            "2012,reg1,cases,train,70,74,45,100",
            "2013,reg1,cases,rolling_fold1,100,75,50,120",
            "2014,reg1,cases,rolling_fold2,120,92,60,140",
            "2010,reg2,cases,train,40,42,20,65",
            "2011,reg2,cases,train,45,48,25,70",
        ]
        _write_prototype(wa, shared_tr + shared_ro_a, {"charter": "A"})
        _write_prototype(wb, shared_tr + shared_ro_b + extra_hard_b, {"charter": "B"})
        bo = score_consortium_prototypes(wa, wb)
        sc = bo["shared_grid_comparison"]
        assert sc["coverage_asymmetry_warning"] is True, sc
        assert sc["n_shared_rolling"] == 2 and sc["shared_observation_mismatches"] == 0, sc
        assert sc["shared_rolling_wape_B"] < sc["shared_rolling_wape_A"], sc
        assert bo["bakeoff_recommendation"]["recommended_charter"] == "B", bo["bakeoff_recommendation"]

    # 1b. Single-stratum alias + multi-step rolling fold alignment (no overwrite across folds, e.g. fold1 vs fold_2017):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wa, wb = root / "norm_A", root / "norm_B"
        _write_prototype(
            wa,
            [
                "2016,all,cases,train,100,101,80,120",
                "2017,all,cases,train,110,111,85,135",
                "2018,all,cases,rolling_fold1,120,115,90,145",
                "2019,all,cases,rolling_fold1,130,125,95,160",
                "2019,all,cases,rolling_fold2,130,128,100,160",
            ],
            {"charter": "A"},
        )
        _write_prototype(
            wb,
            [
                "2016,total_pop,cases,train,100,102,80,120",
                "2017,total_pop,cases,train,110,108,85,135",
                "2018,total_pop,cases,rolling_fold_2017,120,118,90,145",
                "2019,total_pop,cases,rolling_fold_2017,130,129,95,160",
                "2019,total_pop,cases,rolling_fold_2018,130,129,100,160",
            ],
            {"charter": "B"},
        )
        bo_n = score_consortium_prototypes(wa, wb)
        sc_n = bo_n["shared_grid_comparison"]
        assert sc_n["stratum_normalized_fallback"] is True, sc_n
        assert sc_n["n_shared_train"] == 2 and sc_n["n_shared_rolling"] == 3, sc_n
        assert sc_n["shared_observation_mismatches"] == 0, sc_n
        assert sc_n["shared_rolling_wape_B"] < sc_n["shared_rolling_wape_A"], sc_n

    # 2. Per-stage calibration wall-clock reserve on long runs (>=3600s) vs short runs (<3600s)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        orch_short = V3Orchestrator(V3Config(app_dir=root / "a", log_dir=root / "l", state_dir=root / "s", run_deadline_s=1800))
        orch_short._run_deadline_mono = 10_000.0
        assert orch_short._cal_stage_timeout() is None

        import time
        orch_long = V3Orchestrator(V3Config(app_dir=root / "a2", log_dir=root / "l2", state_dir=root / "s2", run_deadline_s=35400))
        orch_long._run_deadline_mono = time.monotonic() + 30000.0
        t_cal = orch_long._cal_stage_timeout(max_share_of_run=0.25, downstream_reserve_share=0.35)
        assert t_cal is not None and t_cal <= 8850, t_cal
        # When remaining approaches the 30% reserve (10620s), repair pass caps strictly to protect downstream Stage 2b-5
        orch_long._run_deadline_mono = time.monotonic() + 12500.0
        t_rep = orch_long._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.30)
        assert t_rep is not None and 1700 <= t_rep <= 2000, t_rep


def _top_level_square(x: int) -> int:
    return x * x


def _top_level_raise_type_error(x: int) -> int:
    if x == 2:
        raise TypeError("deliberate task bug")
    return x


def test_v37_physical_telemetry_and_three_state_epistemic_contract() -> None:
    """Primitive 1 (live telemetry, opt-in deterministic flat-ESS early stop, safe run_parallel) + Primitive 2 (strict 3-state contract)."""
    import time
    import numpy as np
    from v3 import claim_review
    from v3.lib.calib import PriorSpec, amis_imis, project_sweep_seconds, run_parallel

    # 1a. project_sweep_seconds + run_parallel (picklable top-level, unpicklable lambda fallback, AND real worker errors propagate!)
    assert project_sweep_seconds(18.5, 14000, n_jobs=8, n_workers=1) == round(18.5 * 14.0 * 8, 2)
    assert project_sweep_seconds(18.5, 14000, n_jobs=8, n_workers=4) == round(18.5 * 14.0 * 2, 2)
    assert run_parallel(_top_level_square, [1, 2, 3, 4], max_workers=2) == [1, 4, 9, 16]
    assert run_parallel(lambda v: v + 10, [1, 2, 3], max_workers=2) == [11, 12, 13]
    try:
        run_parallel(_top_level_raise_type_error, [1, 2, 3], max_workers=2)
        raise AssertionError("Expected TypeError from worker task to propagate without serial replay")
    except TypeError as exc:
        assert "deliberate task bug" in str(exc)

    # 1b. amis_imis returns ess_history + n_lik_evals + sec_per_1k_evals; opt-in deterministic flat-ESS stops collapsed needles
    priors = [PriorSpec("x", "uniform", 0.0, 100.0)]

    def true_needle_loglik(p: dict[str, np.ndarray]) -> np.ndarray:
        # Sharp isolated spike: 1 draw hits near peak while proposal floor 0.05*I keeps ESS ~ 1.0 across steps
        x = p["x"]
        return -1e6 * (x - 50.4548259) ** 2

    # Default (early_stop_flat_ess=False) runs full n_steps cleanly (never prematurely aborts bimodal production fits)
    res_def = amis_imis(
        true_needle_loglik, priors, n_init=80, n_steps=6, n_batch=20, n_post=20, ess_target=50.0, seed=7,
    )
    assert res_def["stopped_reason"] == "max_steps", res_def
    assert res_def["n_lik_evals"] <= res_def["n_total_evals"] and res_def["sec_per_1k_evals"] >= 0.0

    # Opt-in probe mode (early_stop_flat_ess=True) stops deterministically at step 4 (before step 6) on flat ESS ~ 1
    res_flat = amis_imis(
        true_needle_loglik, priors, n_init=80, n_steps=8, n_batch=20, n_post=20,
        ess_target=50.0, early_stop_flat_ess=True, seed=7,
    )
    assert res_flat["stopped_reason"] == "flat_ess_stalled", res_flat
    assert len(res_flat["ess_history"]) == 5, res_flat["ess_history"]

    # Healthy smooth likelihood NEVER triggers flat_ess_stalled even when opt-in is enabled
    res_ok = amis_imis(
        lambda p: -0.5 * ((p["x"] - 50.0) / 10.0) ** 2,
        priors, n_init=200, n_steps=4, n_batch=100, n_post=50,
        ess_target=80.0, early_stop_flat_ess=True, seed=7,
    )
    assert res_ok["stopped_reason"] in ("ess_target", "max_steps") and res_ok["ess"] >= 80.0, res_ok

    # 1c. Orchestrator _call_builder injects [COMPUTE TELEMETRY:] on stage2a/2b, NOT on stage1/stage5
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        seen_prompts: dict[str, str] = {}

        def fake_b(*, tag: str, prompt: str, **_: Any) -> dict[str, Any]:
            seen_prompts[tag] = prompt
            return {"rc": 0, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        orch = V3Orchestrator(
            V3Config(app_dir=root / "a", log_dir=root / "l", state_dir=root / "s", run_deadline_s=7200),
            builder_runner=fake_b,
        )
        orch._run_deadline_mono = time.monotonic() + 3600.0
        orch._call_builder("stage1_acquire_eda", "S1", resume=False)
        orch._call_builder("stage2a_model_calibrate", "S2A", resume=False, timeout_s=900)
        orch._call_builder("stage2b_policy_report", "S2B", resume=False)
        orch._call_builder("stage5_pub_brief", "S5", resume=False)
        assert "[COMPUTE TELEMETRY:" not in seen_prompts["stage1_acquire_eda"]
        assert "[COMPUTE TELEMETRY:" not in seen_prompts["stage5_pub_brief"]
        assert "[COMPUTE TELEMETRY:" in seen_prompts["stage2a_model_calibrate"]
        assert "stage cap ~15m" in seen_prompts["stage2a_model_calibrate"]
        assert "[COMPUTE TELEMETRY:" in seen_prompts["stage2b_policy_report"]

    # 2. Universal 3-State Epistemic Contract (strict anti-gaming + explicit evidence_limited promotion)
    claims = {"c_rank": "Primary policy ranking", "c_mag": "Exact 10-year burden"}
    findings = [{
        "review_id": "pre_policy_mech:1",
        "review_source": "pre_policy_mechanistic",
        "severity": "HIGH",
        "claim": "Unidentifiable ascertainment ratio across historical periods",
        "affected_claims": ["c_rank"],
        "scope_known": True,
        "decision_impact": "pivotal_direction",
        "root_cause": "fixable_formulation_or_data",
    }]
    pr_txt = claim_review.recheck_prompt(claims, findings, "pre-policy calibration", post_repair_round=True)
    assert "POST-REPAIR RECHECK" in pr_txt and "evidence_limited" in pr_txt

    # Anti-gaming (Codex P1-1): status='open' with root_cause='data_non_identifiable' & weak evidence='x' MUST stay open!
    rev_game = claim_review.assess_claims(claims, findings, {
        "verdict": "REVISE",
        "assessments": [{
            "review_id": "pre_policy_mech:1",
            "status": "open",
            "root_cause": "data_non_identifiable",
            "evidence": "x",
            "repair": "Fix the likelihood",
        }],
    })
    assert rev_game["evidence_limited_ids"] == [], rev_game
    assert rev_game["findings"][0]["status"] == "open", rev_game

    # Contradictory repair string alongside status='evidence_limited' MUST stay open!
    rev_contra = claim_review.assess_claims(claims, findings, {
        "verdict": "REVISE",
        "assessments": [{
            "review_id": "pre_policy_mech:1",
            "status": "evidence_limited",
            "root_cause": "data_non_identifiable",
            "evidence": "Likelihood profile flat across [0.02, 0.80] in calibration.json",
            "repair": "Actually fix the denominator bug",
        }],
    })
    assert rev_contra["evidence_limited_ids"] == [], rev_contra

    # Explicit status='evidence_limited' with substantive evidence and no repair cleanly settles into evidence_limited!
    rev_ev = claim_review.assess_claims(claims, findings, {
        "verdict": "REVISE",
        "assessments": [{
            "review_id": "pre_policy_mech:1",
            "status": "evidence_limited",
            "decision_impact": "pivotal_direction",
            "defect_scope": "model_or_policy",
            "root_cause": "data_non_identifiable",
            "evidence": "Likelihood profile in output/calibration.json is flat across [0.02, 0.80] after 2 structural tests.",
        }],
    })
    assert rev_ev["evidence_limited_ids"] == ["pre_policy_mech:1"], rev_ev
    assert rev_ev["open_pivotal_fixable"] == [], rev_ev
    assert rev_ev["pivotal_blocked_claims"] == [], rev_ev
    assert rev_ev["claims"]["c_rank"]["status"] == "evidence_limited", rev_ev["claims"]
    assert "evidence_limited:pre_policy_mech:1" in claim_review.publication_notice(rev_ev)

    # Host-verified identifiable pivotal_target:* failure STILL cannot be relabeled evidence_limited!
    ver_fail = {
        "metrics": {
            "pivotal_target_results": [{
                "target_id": "core_anchor",
                "claims": ["c_mag"],
                "passed": False,
                "identifiable_from_data": True,
                "observed_anchor": 100.0,
                "modeled_point": 20.0,
                "rel_error": 0.80,
            }]
        }
    }
    rev_host = claim_review.assess_claims(
        claims,
        [],
        {
            "verdict": "REVISE",
            "assessments": [{
                "review_id": "pivotal_target:core_anchor",
                "status": "evidence_limited",
                "root_cause": "data_non_identifiable",
                "evidence": "Attempted to waive host-verified target without closing it.",
            }],
        },
        verification=ver_fail,
    )
    assert "pivotal_target:core_anchor" in rev_host["open_pivotal_fixable"], rev_host
    assert "c_mag" in rev_host["pivotal_blocked_claims"], rev_host


def test_v37_process_name_shield_cal_repair_timeout_and_seal_hygiene() -> None:
    """Regression tests for Pertussis pkill shield, Measles cal_repair timeout cap, and AMR seal hygiene."""
    import ctypes
    import inspect
    import time
    from unittest import mock

    from v3 import cli
    from v3.holdout_seal import calibration_state_digest, select_calibration_freeze_files
    from v3.prompts.templates import (
        STAGE2A5_PIVOTAL_BACKTRACK_PROMPT,
        STAGE2A_PROMPT,
        STAGE2A_REPAIR_PROMPT,
    )

    # 1. Process-name shield: clean no-op off Linux; invokes Linux prctl(PR_SET_NAME=15, b"v3-orch") on Linux
    with mock.patch.object(cli.sys, "platform", "darwin"):
        assert cli._set_orchestrator_process_name("v3-orch") is False

    calls: list[tuple[Any, ...]] = []

    class _FakeLibC:
        def prctl(self, option: int, arg2: Any, a3: int, a4: int, a5: int) -> int:
            calls.append((option, arg2.value if hasattr(arg2, "value") else arg2, a3, a4, a5))
            return 0

    with mock.patch.object(cli.sys, "platform", "linux"), mock.patch.object(
        ctypes, "CDLL", return_value=_FakeLibC()
    ):
        assert cli._set_orchestrator_process_name("v3-orch") is True
    assert calls == [(15, b"v3-orch", 0, 0, 0)], calls

    # Prompt guards present across all calibration builder stages
    for ptxt in (STAGE2A_PROMPT, STAGE2A_REPAIR_PROMPT, STAGE2A5_PIVOTAL_BACKTRACK_PROMPT):
        assert "pkill -x python3" in ptxt and "killall python3" in ptxt

    # 2. stage2a_cal_repair_* & _resume_if_background_interrupted pass bounded timeout_s + reserve guard
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app = root / "app"
        (app / "model").mkdir(parents=True)
        (app / "output").mkdir(parents=True)
        (app / "model" / "engine.py").write_text("x = 1\n", encoding="utf-8")
        (app / "output" / "calibration.json").write_text('{"generated_utc": "2026-12-11T00:00:00Z", "fitted_parameters": {"a": 1.0}}\n', encoding="utf-8")

        seen_timeouts: dict[str, int | None] = {}

        def fake_builder(*, tag: str, timeout_s: int | None = None, **_: Any) -> dict[str, Any]:
            seen_timeouts[tag] = timeout_s
            return {"rc": 0, "turns": 1, "cost_usd": 0.1, "final_text": "ok"}

        orch = V3Orchestrator(
            V3Config(app_dir=app, log_dir=root / "logs", state_dir=root / "state", run_deadline_s=36000),
            builder_runner=fake_builder,
        )
        orch._run_deadline_mono = time.monotonic() + 30000.0
        # Verify _resume_if_background_interrupted passes bounded timeout_s (~14% of 36000s = 5040s)
        pre_m, pre_c = orch._snapshot_cal_inputs()
        (app / "model" / "engine.py").write_text("x = 2\n", encoding="utf-8")
        orch._resume_if_background_interrupted(
            "stage2a_g1_structural_repair",
            {"rc": 143, "turns": 2, "final_text": "interrupted", "timed_out": False},
            pre_m,
            pre_c,
            session_id="s1",
            budget=10.0,
        )
        t_fg = seen_timeouts.get("stage2a_g1_structural_repair_fg_resume")
        assert t_fg is not None and 4500 <= t_fg <= 5400, seen_timeouts

        # Verify stage2a_cal_repair timeout cap formula matches <= 16% of 36000s = 5760s
        t_rep = orch._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.32)
        assert t_rep is not None and 5400 <= t_rep <= 5800, t_rep
        # Verify orchestrator source passes timeout_s to stage2a_cal_repair_{cal_i}
        src = inspect.getsource(V3Orchestrator)
        cal_idx = src.index('f"stage2a_cal_repair_{cal_i}"')
        cal_block = src[cal_idx : cal_idx + 350]
        assert "timeout_s=self._cal_stage_timeout(" in cal_block, cal_block

        # 3. holdout_seal ephemeral hygiene: .log ignored in model/, generated_utc ignored in calibration_state_digest
        (app / "model" / "_fit_run.log").write_text("line 1\n", encoding="utf-8")
        cal_map, drv_map = select_calibration_freeze_files(app / "model")
        assert "_fit_run.log" not in cal_map and "_fit_run.log" in drv_map, (cal_map, drv_map)

        d1 = calibration_state_digest(app)
        (app / "output" / "calibration.json").write_text(
            '{"generated_utc": "2026-12-11T12:34:56Z", "fitted_parameters": {"a": 1.0}}\n',
            encoding="utf-8",
        )
        d2 = calibration_state_digest(app)
        assert d1 == d2, "generated_utc timestamp drift must not mutate calibration_state_digest"


def test_v371_simplify_first_gates_readonly_lock_coupling_and_cea() -> None:
    """v3.7.1: Borderline R-hat (1.05..1.20) warns, standalone STAGE2A_STATUS_NOT_READY admits & syncs,
    chmod 0444 locks frozen files cleanly with snapshot restore, coupling probe checks intervention+zero-VE,
    CEA dominance contradiction fails, and answer.json auxiliary_outputs are excluded from numeric consistency."""
    import stat
    from v3 import snapshots
    try:
        from tests.test_v3_verifier import _write_valid_workspace
    except ModuleNotFoundError:
        from test_v3_verifier import _write_valid_workspace

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Borderline R-hat=1.081 (<=1.20) warns (0 hard fails); R-hat=1.24 (>1.20) hard-fails CONV_RHAT
        app1 = root / "app1"
        (app1 / "output").mkdir(parents=True)
        (app1 / "output" / "calibration_fit.csv").write_text(
            "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
            "2018,all,cases,train,100,101,85,115\n2019,all,cases,train,110,109,90,125\n"
            "2020,all,cases,train,120,121,100,140\n",
            encoding="utf-8",
        )
        cal_base = {
            "sampler": {"method": "mcmc", "ess": 850.0, "rhat_max": 1.081},
            "identifiability": {"n_free_params": 2, "n_train_obs": 10},
            "external_benchmarks": [{"name": "bench_1", "passed": True}],
        }
        (app1 / "output" / "calibration.json").write_text(json.dumps(cal_base), encoding="utf-8")
        h1, w1, m1 = [], [], {}
        verifier.check_calibration_and_holdout(app1, h1, w1, m1, sealed_preholdout=True, stage="cal")
        assert h1 == [], h1
        assert m1.get("posterior_rhat_borderline") is True and any("borderline posterior chain R-hat=1.0810" in w for w in w1), (m1, w1)

        cal_base["sampler"]["rhat_max"] = 1.24
        (app1 / "output" / "calibration.json").write_text(json.dumps(cal_base), encoding="utf-8")
        h2, w2, m2 = [], [], {}
        verifier.check_calibration_and_holdout(app1, h2, w2, m2, sealed_preholdout=True, stage="cal")
        assert any("R-hat=1.2400 (>1.20)" in h for h in h2), h2

        # 2. Standalone STAGE2A_STATUS_NOT_READY admits cleanly, ok=False with empty failures FAILS CLOSED,
        #    and host gate writes output/policy_gate.json WITHOUT mutating output/calibration.json!
        admitted, reason = V3Orchestrator._policy_gate_decision(
            {
                "ok": False,
                "hard_failures": [
                    "calibration.json stage2a_status explicitly reports ready_for_policy_runs=False / acceptance_gates_cleared=False",
                ],
                "metrics": {},
            },
            {"all_claims_pivotal_blocked": False, "all_policy_claims_pivotal_blocked": False, "pivotal_blocked_claims": []},
            {"c1": "Primary Claim 1"},
        )
        assert admitted is True and reason == "admitted_stage2a_caveat", (admitted, reason)
        adm_empty, rsn_empty = V3Orchestrator._policy_gate_decision({"ok": False, "hard_failures": []}, {}, {})
        assert adm_empty is False and rsn_empty == "generic_calibration_failed", (adm_empty, rsn_empty)

        app2 = root / "app2"
        (app2 / "output").mkdir(parents=True)
        raw_cal = json.dumps({"stage2a_status": {"ready_for_policy_runs": False, "acceptance_gates_cleared": False}})
        (app2 / "output" / "calibration.json").write_text(raw_cal, encoding="utf-8")
        orch = V3Orchestrator(V3Config(app_dir=app2, log_dir=root / "logs2", state_dir=root / "state2"))
        orch._write_host_policy_gate_artifact(
            policy_admitted=True, gate_reason="admitted_stage2a_caveat", cal_rep={"ok": False, "hard_codes": ["STAGE2A_STATUS_NOT_READY"], "metrics": {"posterior_rhat": 1.081, "posterior_rhat_borderline": True}},
        )
        assert (app2 / "output" / "calibration.json").read_text(encoding="utf-8") == raw_cal
        pg_doc = json.loads((app2 / "output" / "policy_gate.json").read_text(encoding="utf-8"))
        assert pg_doc["policy_admitted"] is True and pg_doc["posterior_rhat_borderline"] is True

        # 2b. Linux bwrap absence disables Codex --sandbox read-only so host SHA-256 ro_guard activates!
        from unittest import mock as _mock
        from v3.adapters import codex_cli as _ccli
        prev_cache = _ccli._RO_SANDBOX_CACHE
        try:
            _ccli._RO_SANDBOX_CACHE = None
            with _mock.patch.object(_ccli.sys, "platform", "linux"), _mock.patch.object(_ccli.shutil, "which", return_value=None):
                assert _ccli._read_only_sandbox_supported() is False
        finally:
            _ccli._RO_SANDBOX_CACHE = prev_cache

        # 2c. Full-stage rolling fold R-hat=1.30 warns with (>1.20), never (<=1.20)
        cal_base["sampler"]["rhat_max"] = 1.02
        cal_base["rolling_origin"] = {"fold_rhat_max": {"h1": [1.02, 1.30]}}
        (app1 / "output" / "calibration.json").write_text(json.dumps(cal_base), encoding="utf-8")
        h_rf, w_rf, _ = [], [], {}
        verifier.check_calibration_and_holdout(app1, h_rf, w_rf, {}, sealed_preholdout=True, stage="full")
        assert any("R-hat=1.300 (>1.20)" in w for w in w_rf), w_rf

        # 3. Write-bit clearing preserves exec/privacy bits (0755->0555, 0600->0400) and leaves PNG figures writable!
        app3, state3 = root / "app3", root / "state3"
        (app3 / "data_collected").mkdir(parents=True)
        (app3 / "model").mkdir(parents=True)
        (app3 / "output").mkdir(parents=True)
        (app3 / "data_collected" / "series.csv").write_text("year,value\n2017,10\n2018,20\n", encoding="utf-8")
        (app3 / "decision_contract.yaml").write_text(
            "holdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: '*.csv'\n      column: year\n      op: '>='\n      value: 2018\n",
            encoding="utf-8",
        )
        eng3 = app3 / "model" / "engine.py"
        eng3.write_text("def step(x): return x\n", encoding="utf-8")
        os.chmod(eng3, 0o755)
        post3 = app3 / "output" / "posterior_draws.npz"
        post3.write_bytes(b"frozen_bytes")
        os.chmod(post3, 0o600)
        fig3 = app3 / "output" / "posterior_predictive.png"
        fig3.write_bytes(b"\x89PNG\r\n\x1a\n")
        (app3 / "output" / "calibration.json").write_text(json.dumps({"fitted": {"a": 1.0}}), encoding="utf-8")
        mgr3 = HoldoutSealManager(app3, state3)
        assert mgr3.seal_from_contract()["seal_status"] == "sealed"
        assert mgr3.unlock_for_holdout()["holdout_looks"] == 1
        assert stat.S_IMODE(eng3.stat().st_mode) == 0o555
        assert stat.S_IMODE(post3.stat().st_mode) == 0o400
        assert bool(stat.S_IMODE(fig3.stat().st_mode) & 0o200), "PNG figures must remain writable"
        assert bool(stat.S_IMODE((app3 / "output" / "calibration.json").stat().st_mode) & 0o200)
        # Snapshot save + restore + second save MUST succeed cleanly and re-apply write-bit lock!
        snap3 = state3 / "snap_test"
        snapshots.save_workspace_snapshot(app3, snap3)
        (app3 / "model" / "stage2b_helper.py").write_text("# stage2b driver\n", encoding="utf-8")
        assert mgr3.record_post_unlock_evaluation(label="s2b")["holdout_looks"] == 1
        assert snapshots.restore_workspace_snapshot(app3, snap3, exact=True, seal_mgr=mgr3) is True
        assert stat.S_IMODE(eng3.stat().st_mode) == 0o555
        snapshots.save_workspace_snapshot(app3, snap3)

        # 4. Coupling probe: reject literal stub, negative zero_ve, SOC-only intervention_scenarios, unmatched keys; pass honest full probe!
        app4 = root / "app4"
        _write_valid_workspace(app4)
        (app4 / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n    return {'same_engine_verified': True}\n",
            encoding="utf-8",
        )
        r_stub = verifier.verify_workspace(app4, stage="full", run_repro=True, write_report=False)
        assert not r_stub["ok"] and any("literal stub probe rejected" in h for h in r_stub["hard_failures"]), r_stub

        (app4 / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'status_quo_train_modeled': {'missing|row|2015': 102.0},\n"
            "        'status_quo_scenarios': {'SOC|total_cases': 50000.0},\n"
            "        'intervention_scenarios': {'SOC|total_cases': 50000.0},\n"
            "        'zero_ve_max_rel_diff': -0.1,\n"
            "    }\n",
            encoding="utf-8",
        )
        r_neg = verifier.verify_workspace(app4, stage="full", run_repro=True, write_report=False)
        assert not r_neg["ok"]
        assert any("invalid/negative zero_ve_max_rel_diff" in h for h in r_neg["hard_failures"]), r_neg["hard_failures"]
        assert any("contains only status-quo arm" in h for h in r_neg["hard_failures"]), r_neg["hard_failures"]

        (app4 / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'status_quo_train_modeled': {'cases|national|2015': 102.0},\n"
            "        'status_quo_scenarios': {'SOC|total_cases': 50000.0},\n"
            "        'intervention_scenarios': {'StrategyA|total_cases': 99999.0},\n"
            "        'zero_ve_max_rel_diff': 0.005,\n"
            "    }\n",
            encoding="utf-8",
        )
        r_bad = verifier.verify_workspace(app4, stage="full", run_repro=True, write_report=False)
        assert not r_bad["ok"]
        assert any("intervention_scenarios output diverged" in h for h in r_bad["hard_failures"]), r_bad["hard_failures"]
        assert any("zero-efficacy invariance" in h for h in r_bad["hard_failures"]), r_bad["hard_failures"]

        (app4 / "model" / "engine.py").write_text(
            "def v3_coupling_probe(data_dir):\n"
            "    return {\n"
            "        'same_engine_verified': True,\n"
            "        'status_quo_train_modeled': {'cases|national|2015': 102.0},\n"
            "        'status_quo_scenarios': {'SOC|total_cases': 50000.0},\n"
            "        'intervention_scenarios': {'StrategyA|total_cases': 35000.0},\n"
            "        'zero_ve_max_rel_diff': 0.0,\n"
            "    }\n",
            encoding="utf-8",
        )
        r_good_probe = verifier.verify_workspace(app4, stage="full", run_repro=True, write_report=False)
        assert r_good_probe["ok"], r_good_probe["hard_failures"]
        assert r_good_probe["metrics"].get("host_coupling_intervention_checked") == 1

        # 5. CEA ties (A=(0,0), B=C=(5,1) both frontier!), multi-horizon grouping, unlabeled dominator, and classification priority!
        from v3.lib.cea import efficiency_frontier
        ef_tie = {r["strategy"]: r["status"] for r in efficiency_frontier(["A", "B", "C"], [0.0, 5.0, 5.0], [0.0, 1.0, 1.0])}
        assert ef_tie == {"A": "frontier", "B": "frontier", "C": "frontier"}, ef_tie

        ans4 = json.loads((app4 / "output" / "answer.json").read_text(encoding="utf-8"))
        ans4["auxiliary_outputs"] = {"unmentioned_stratum_debug": 987654.321, "extra_diag": 54321.9}
        ans4["frontier_table"] = [
            {"strategy": "A", "horizon": "10y", "cost": 0.0, "effect": 0.0, "status": "frontier"},
            {"strategy": "coupling_B", "horizon": "10y", "cost": 100.0, "effect": 1.0, "status": "frontier"},
            {"strategy": "C", "horizon": "10y", "cost": 90.0, "effect": 2.0},  # unlabeled dominator!
            {"strategy": "A", "horizon": "1y", "cost": 0.0, "effect": 0.0, "status": "reference"},
            {"strategy": "B", "horizon": "1y", "cost": 5.0, "effect": 1.0, "status": "frontier"},
            {"strategy": "C", "horizon": "1y", "cost": 5.0, "effect": 1.0, "status": "frontier"},
        ]
        (app4 / "output" / "answer.json").write_text(json.dumps(ans4), encoding="utf-8")
        h_cea, w_cea, m_cea = [], [], {}
        verifier.check_cea_dominance_consistency(app4, h_cea, w_cea, m_cea)
        assert len(h_cea) == 1 and "strictly dominated by 'C'" in h_cea[0], h_cea
        assert verifier.classify_hard_failure_code(h_cea[0]) == "CEA_DOMINANCE_CONTRADICTION"

        # Fix 10y B label -> 0 CEA errors across both horizons; auxiliary_outputs excluded from report audit but NOT PPP/USD audit!
        ans4["frontier_table"][1]["status"] = "strictly_dominated"
        (app4 / "output" / "answer.json").write_text(json.dumps(ans4), encoding="utf-8")
        h_cea2, w_cea2, m_cea2 = [], [], {}
        verifier.check_cea_dominance_consistency(app4, h_cea2, w_cea2, m_cea2)
        assert h_cea2 == [] and m_cea2.get("cea_dominance_tables_checked", 0) == 2, (h_cea2, m_cea2)
        ans4.pop("frontier_table", None)
        ans4["auxiliary_outputs"]["program_cost_usd"] = 100.0
        ans4["auxiliary_outputs"]["program_cost_ppp"] = 10000.0
        (app4 / "output" / "answer.json").write_text(json.dumps(ans4), encoding="utf-8")
        h_econ, w_econ, m_econ = [], [], {}
        verifier.check_invariants_and_policy(app4, h_econ, w_econ, m_econ)
        assert any("PPP/USD" in h for h in h_econ), h_econ
        ans4["auxiliary_outputs"].pop("program_cost_ppp")
        (app4 / "output" / "answer.json").write_text(json.dumps(ans4), encoding="utf-8")
        h_rep, w_rep, m_rep = [], [], {}
        verifier.check_report_audit(app4, h_rep, w_rep, m_rep)
        assert not any("numeric traceability gap" in h for h in h_rep), h_rep


if __name__ == "__main__":
    for fn in (
        test_p01_consortium_disqualifies_shock_noise_sponge_and_persistence_loser,
        test_p02_deterministic_stage2a_ess_fold_rhat_and_status_gates,
        test_p11_holdout_looks_stays_one_across_driver_edits_but_increments_on_calibration_edits,
        test_p12_and_p21_blocked_diagnostic_allows_missing_model_spec_and_consolidates_2a5,
        test_p21_evidence_store_preprint_holdout_strip,
        test_adversarial_consortium_loopholes_and_origin_persistence,
        test_adversarial_stage2a_deep_ess_stacking_and_scoped_status,
        test_adversarial_holdout_seal_smuggling_and_driver_add_delete,
        test_adversarial_preprint_csv_strip_quarters_metadata_and_env,
        test_g1_wape_breakthrough_and_bg_interrupted_auto_resume,
        test_shared_grid_consortium_cal_wallclock_reserve_and_backtrack_progress,
        test_v37_physical_telemetry_and_three_state_epistemic_contract,
        test_v37_process_name_shield_cal_repair_timeout_and_seal_hygiene,
        test_v371_simplify_first_gates_readonly_lock_coupling_and_cea,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL 14 v3.6/v3.7/v3.7.1 upgrade & adversarial self-tests passed.")

