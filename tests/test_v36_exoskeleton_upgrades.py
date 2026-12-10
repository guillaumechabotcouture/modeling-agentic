"""Unit tests for v3.6 exoskeleton upgrades (P0-1, P0-2, P1-1, P1-2, P2-1).

Zero domain literals — uses synthetic generic fixtures throughout.
"""
from __future__ import annotations

import json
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

        # Actually editing frozen calibrate.py post-unlock MUST immediately increment holdout_looks -> 2!
        (app / "model" / "calibrate.py").write_text("PARAMS = {'a': 2.5}\n", encoding="utf-8")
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
                (app / "data_collected" / "raw.csv").write_text("year,val\n2015,10\n2018,20\n", encoding="utf-8")
                (app / "data_collected" / "manifest.json").write_text(
                    json.dumps({"files": [{"filename": "raw.csv", "source_url": "https://example.org/raw.csv", "sha256": "a" * 64}]}),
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
        assert da["claim_provenance_present"] is True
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


if __name__ == "__main__":
    for fn in (
        test_p01_consortium_disqualifies_shock_noise_sponge_and_persistence_loser,
        test_p02_deterministic_stage2a_ess_fold_rhat_and_status_gates,
        test_p11_holdout_looks_stays_one_across_driver_edits_but_increments_on_calibration_edits,
        test_p12_and_p21_blocked_diagnostic_allows_missing_model_spec_and_consolidates_2a5,
        test_p21_evidence_store_preprint_holdout_strip,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL 5 v3.6 upgrade self-tests passed.")

