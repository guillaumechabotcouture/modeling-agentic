#!/usr/bin/env python3
"""Fast pre-flight smoke runner for modeling-agentic v3 (replay $0/5s + live-micro ~$1-2/4m).

Modes:
  - `replay` ($0, ~2-5s): Verifies all v3 package imports, Harbor file discovery, Cowork plugin build,
    and replays `v3.verifier` + `v3.claim_review` + `HoldoutSealManager.dry_run_seal_check` read-only
    across supplied workspaces (or a built-in synthetic prepared-intake fixture).
  - `live-micro` (~$1-2, ~3-6m, zero Docker): Stages a tiny synthetic prepared-intake workspace with
    physical holdout sealing, typed PR #506 `claim_evidence`, and `pivotal_targets`, then runs real
    `V3Orchestrator` (live Claude + live Codex) end-to-end through Stage 2a -> 2a.5 -> 2b -> 3 -> 4a/4b -> 5
    to catch CLI, prompt-schema, auth, seal, provenance, or packaging regressions before expensive runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dotenv_candidates() -> list[Path]:
    """Repo `.env`, plus parent-repo `.env` files when invoked from a git worktree."""
    return [p / ".env" for p in (REPO_ROOT, *list(REPO_ROOT.parents)[:3]) if (p / ".env").is_file()]


def _load_repo_dotenv() -> list[str]:
    """Load `.env` with the same loader as `main.py`, before CLI defaults read `V3_*` model variables.

    Every KEY=VALUE is loaded (e.g. ANTHROPIC_AUTH_TOKEN for gateways, V3_BUILDER_MODEL), and
    shell-exported variables are never overwritten.
    """
    from v3.cli import load_dotenv_files

    return load_dotenv_files(_dotenv_candidates())


def stage_synthetic_micro_workspace(app_dir: Path) -> tuple[str, Path]:
    """Populate a minimal, 100% synthetic disease-agnostic prepared-intake workspace for fast E2E smoke tests."""
    data_dir = app_dir / "data_collected"
    (app_dir / "model").mkdir(parents=True, exist_ok=True)
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic 10-year annual surveillance series (train 2014-2020, holdout 2021-2023)
    # Deterministic oscillating epidemic wave around ~1,000 cases/yr, CFR ~2%, pop 1,000,000.
    surv_rows = [
        ("year", "population", "cases", "deaths"),
        (2014, 1000000, 920, 18),
        (2015, 1005000, 1180, 24),
        (2016, 1010000, 1040, 21),
        (2017, 1015000, 860, 17),
        (2018, 1020000, 1210, 25),
        (2019, 1025000, 1090, 22),
        (2020, 1030000, 910, 18),
        (2021, 1035000, 1160, 23),
        (2022, 1040000, 1020, 20),
        (2023, 1045000, 890, 18),
    ]
    surv_p = data_dir / "surveillance_annual.csv"
    with surv_p.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(surv_rows)

    # 2. Synthetic trial efficacy table (external benchmark anchor)
    trial_rows = [
        ("endpoint", "efficacy", "ci_low", "ci_high", "horizon_years", "source_label"),
        ("symptomatic_case_reduction", 0.65, 0.55, 0.74, 3, "SyntheticTrial2022"),
        ("mortality_reduction", 0.75, 0.60, 0.86, 3, "SyntheticTrial2022"),
    ]
    trial_p = data_dir / "trial_efficacy.csv"
    with trial_p.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(trial_rows)

    # 3. Synthetic unit costing table
    cost_rows = [
        ("item", "unit_cost_usd", "ci_low", "ci_high", "units", "source_label"),
        ("program_a_course", 18.0, 14.0, 22.0, "USD_per_person_covered", "SyntheticCosting2023"),
        ("acute_case_treatment", 480.0, 360.0, 620.0, "USD_per_case", "SyntheticCosting2023"),
        ("daly_per_case", 0.08, 0.05, 0.12, "DALY_per_case", "SyntheticCosting2023"),
        ("daly_per_death", 28.0, 24.0, 32.0, "DALY_per_death", "SyntheticCosting2023"),
    ]
    cost_p = data_dir / "unit_costs.csv"
    with cost_p.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(cost_rows)

    manifest = {
        "datasets": [
            {
                "filename": "surveillance_annual.csv",
                "source": "Synthetic Registry 2024",
                "source_url": "https://example.org/synthetic-smoke/surveillance",
                "url": "https://example.org/synthetic-smoke/surveillance",
                "sha256": _sha256_bytes(surv_p.read_bytes()),
                "description": "Synthetic 10-year RegionA annual surveillance counts (2014-2023).",
            },
            {
                "filename": "trial_efficacy.csv",
                "source": "SyntheticTrial 2022",
                "source_url": "https://example.org/synthetic-smoke/trial",
                "url": "https://example.org/synthetic-smoke/trial",
                "sha256": _sha256_bytes(trial_p.read_bytes()),
                "description": "Synthetic Phase 3 intervention efficacy endpoints.",
            },
            {
                "filename": "unit_costs.csv",
                "source": "SyntheticCosting 2023",
                "source_url": "https://example.org/synthetic-smoke/costing",
                "url": "https://example.org/synthetic-smoke/costing",
                "sha256": _sha256_bytes(cost_p.read_bytes()),
                "description": "Synthetic health-system program and acute-case unit costs.",
            },
        ]
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    train_cases = [r[2] for r in surv_rows[1:8]]
    train_mean = round(sum(train_cases) / len(train_cases), 2)

    (data_dir / "data_forensics.md").write_text(
        "# Synthetic Micro-Smoke Data Forensics\n\n"
        f"- Primary series (`surveillance_annual.csv`): 2014-2020 training split mean = {train_mean} cases/yr "
        "(range 860-1,210), ~2.0% case fatality, population ~1.00M-1.03M.\n"
        "- Holdout split: 2021-2023 physically sealed during Stage 2a and unlocked once at Stage 2b.\n"
        "- External trial (`trial_efficacy.csv`): ProgramA symptomatic VE = 0.65 (95% CI 0.55-0.74), mortality VE = 0.75 (0.60-0.86).\n"
        "- Unit costs (`unit_costs.csv`): ProgramA course = $18 ($14-$22), case treatment = $480 ($360-$620), "
        "0.08 DALY/case, 28 DALY/death.\n",
        encoding="utf-8",
    )

    contract = f"""question: "Evaluate ProgramA (20% annual target-cohort uptake at $18/course) vs Status Quo (SOC) over 10 years in RegionA."
comparators:
  - id: SOC
    description: "Status quo with no preventive intervention; standard acute case management."
  - id: ProgramA
    description: "Preventive intervention covering 20% of target cohort annually (VE=65% cases, 75% deaths) on identical acute clinical backbone."
required_deliverables:
  - id: primary_cea
    artifact: output/scenarios.csv
  - id: claim_provenance
    artifact: output/claim_provenance.json
primary_datasets:
  - surveillance_annual.csv
  - trial_efficacy.csv
  - unit_costs.csv
train_holdout_split:
  train: "2014-2020"
  holdout: "2021-2023"
holdout_seal:
  mode: tabular_filter
  rules:
    - glob: surveillance_annual.csv
      column: year
      op: ">="
      value: 2021
  withhold_files: []
  exempt_files:
    - trial_efficacy.csv
    - unit_costs.csv
heldout_benchmarks:
  - id: trial_symptomatic_ve
    metric: symptomatic_case_reduction
    point: 0.65
    ci_low: 0.55
    ci_high: 0.74
perspectives:
  - health_system
horizons:
  - "10y"
budget_caps:
  - annual_usd: 5000000
blinding_rules: "Synthetic micro-smoke test; no external web fetch required."
primary_claims:
  empirical_burden_trend: "Historical RegionA incidence oscillated around ~1,030 annual cases with ~2% CFR during 2014-2020."
  program_a_reduces_burden: "ProgramA reduces 10-year cumulative cases and deaths relative to SOC."
  program_a_icer_threshold: "ProgramA health-system ICER (USD per DALY averted) relative to a $5,000/DALY WTP threshold."
claim_evidence:
  empirical_burden_trend:
    claim_type: empirical_forensic
    source: "surveillance_annual.csv (2014-2020 annual registry counts)"
    population: "RegionA total population (~1.0M, 2014-2020)"
    denominator: "Annual mid-year population"
    estimand: "Mean annual notified cases and case-fatality proportion"
    validation: "Direct manifest SHA-256 verification and training summary"
    data_files:
      - surveillance_annual.csv
    bib_refs:
      - "https://example.org/synthetic-smoke/surveillance"
    assumptions: []
  program_a_reduces_burden:
    claim_type: directional_policy
    source: "surveillance_annual.csv + trial_efficacy.csv"
    population: "RegionA 10-year projection cohort"
    denominator: "Total RegionA population"
    estimand: "Direction of 10-year cases_averted and deaths_averted (ProgramA vs SOC)"
    validation: "Same-engine counterfactual replay and sensitivity sweep over VE and waning"
    data_files:
      - surveillance_annual.csv
      - trial_efficacy.csv
    bib_refs:
      - "https://example.org/synthetic-smoke/trial"
    assumptions:
      - "Constant 20% annual target-cohort uptake across 10 years"
  program_a_icer_threshold:
    claim_type: quantitative_policy
    source: "surveillance_annual.csv + trial_efficacy.csv + unit_costs.csv"
    population: "RegionA 10-year health-system perspective (3% discounting)"
    denominator: "Discounted DALYs averted"
    estimand: "Incremental cost-effectiveness ratio (USD/DALY) of ProgramA vs SOC"
    validation: "100-draw paired PSA via v3.lib.cea and clean-room offline reproduction"
    data_files:
      - surveillance_annual.csv
      - trial_efficacy.csv
      - unit_costs.csv
    bib_refs:
      - "https://example.org/synthetic-smoke/trial"
      - "https://example.org/synthetic-smoke/costing"
    assumptions:
      - "3% annual discount rate for costs and DALYs (0%/5% sensitivity)"
pivotal_targets:
  - target_id: mean_train_annual_cases
    claims:
      - program_a_reduces_burden
      - program_a_icer_threshold
    stream: "surveillance_annual.csv::cases (2014-2020)"
    observed_anchor: {train_mean}
    units: "cases_per_year"
    max_rel_error: 0.15
    identifiable_from_data: true
    why_pivotal: "Baseline transmission scale directly governs cases averted and ProgramA ICER."
"""
    (app_dir / "decision_contract.yaml").write_text(contract, encoding="utf-8")

    instruction = (
        "FAST SYNTHETIC SMOKE COMMISSION (RegionA PathogenX — keep model lightweight and fast!):\n"
        "Using ONLY the pre-staged datasets in `data_collected/` (`surveillance_annual.csv`, `trial_efficacy.csv`, "
        "`unit_costs.csv`) and `decision_contract.yaml`, build a clean, fast vectorized mechanistic compartmental "
        "model (`model/engine.py` + `model/reproduce.py`) for PathogenX in RegionA (population ~1M, periodic ~3y "
        "oscillation around ~1,030 annual cases, ~2% CFR) comparing `SOC` vs `ProgramA` (20% annual uptake, "
        "trial-anchored VE=65% cases / 75% deaths) over a 10-year horizon from the health-system perspective "
        "(3% discounting + 0%/5% sensitivity, WTP = $5,000/DALY, $5M/yr budget cap).\n"
        "SPEED BUDGET FOR THIS SMOKE TEST: Keep calibration (`amis_imis`, ~300 draws, ESS>=250, R-hat<=1.05), "
        "rolling-origin folds, step-halving check, 100-draw paired PSA (`v3.lib.cea`), and clean-room `reproduce.py` "
        "super fast (total `reproduce.py` runtime <= 15 seconds!). Emit ALL required deliverables including "
        "`output/pivotal_target_checks.json`, `output/claim_provenance.json`, `output/bibliography.json` "
        "(citing all 3 synthetic manifest URLs as papers + >=4 numeric parameters), `output/report.md` (~10-15 KB), "
        "and `output/answer.json`."
    )
    inst_p = app_dir.parent / "instruction.txt"
    inst_p.write_text(instruction + "\n", encoding="utf-8")
    return instruction, inst_p


def run_replay_smoke(workspaces: list[str]) -> int:
    """Zero-dollar (~2-5s) replay & packaging verification of current v3 codebase."""
    t0 = time.monotonic()
    from scripts import build_cowork_plugin
    from v3 import claim_review, cli, consortium, handoff, harbor_agent, holdout_seal, orchestrator, publish, snapshots, verifier

    assert callable(verifier.verify_workspace)
    assert callable(orchestrator.V3Orchestrator)
    assert callable(consortium.run_consortium_and_autopsy)
    assert callable(snapshots.save_workspace_snapshot)
    assert callable(cli.main)
    assert callable(publish.convert_md_to_docx)
    assert callable(handoff.write_handoff)

    pkg_files = harbor_agent.collect_v3_package_files()
    rels = {rel for _, rel in pkg_files}
    required_rels = (
        "v3/verifier.py",
        "v3/_verifier/common.py",
        "v3/_verifier/contract.py",
        "v3/_verifier/calibration.py",
        "v3/_verifier/repro.py",
        "v3/_verifier/policy.py",
        "v3/orchestrator.py",
        "v3/consortium.py",
        "v3/snapshots.py",
        "v3/claim_review.py",
    )
    missing_pkg = [r for r in required_rels if r not in rels]
    if missing_pkg:
        print(f"[FAIL] Missing package files in collect_v3_package_files(): {missing_pkg}")
        return 1

    # Verify Cowork plugin build + import of bundled v3.verifier from unpacked plugin
    with tempfile.TemporaryDirectory(prefix="v3_smoke_cw_") as td:
        dist = Path(td) / "dist"
        build_cowork_plugin.build_plugin(out_dir=dist, include_mcp_bridge=False)
        bundled_scripts = dist / "plugins" / "modeling-agentic" / "skills" / "policy-modeling" / "scripts"
        if not (bundled_scripts / "v3" / "verifier.py").is_file() or not (bundled_scripts / "v3" / "_verifier" / "common.py").is_file():
            print("[FAIL] Cowork plugin build missing v3/verifier.py or v3/_verifier/common.py")
            return 1

    # Always verify built-in synthetic prepared-intake contract + dry-run holdout seal
    with tempfile.TemporaryDirectory(prefix="v3_smoke_syn_") as td:
        td_p = Path(td)
        app_p = td_p / "app"
        state_p = td_p / "state"
        stage_synthetic_micro_workspace(app_p)
        h_s: list[str] = []
        w_s: list[str] = []
        m_s: dict[str, Any] = {}
        verifier.check_data_and_contract(app_p, h_s, w_s, m_s)
        seal_dry = holdout_seal.HoldoutSealManager(app_p, state_p).dry_run_seal_check()
        cmeta = claim_review.read_claim_metadata(app_p / "decision_contract.yaml")
        if h_s or not seal_dry.get("ok"):
            print(f"[FAIL] Synthetic intake failed: hard={h_s}, seal_dry={seal_dry}")
            return 1
        print(
            f"[OK] Synthetic intake + dry-run seal: datasets={m_s.get('n_datasets_verified')}, "
            f"typed_claims={len(cmeta)}, seal={seal_dry.get('predicted_seal_status')}"
        )

    # Replay any user-specified real workspaces (read-only: write_report=False)
    for spec in workspaces:
        parts = spec.split(":")
        ws_path = Path(parts[0]).resolve()
        stage = parts[1] if len(parts) > 1 and parts[1] else "cal"
        sealed = (parts[2].lower() == "sealed") if len(parts) > 2 else (stage == "cal")
        if not ws_path.is_dir():
            print(f"[SKIP] Workspace not found: {ws_path}")
            continue
        rep = verifier.verify_workspace(
            ws_path, stage=stage, run_repro=False, write_report=False, sealed_preholdout=sealed,
        )
        claims = claim_review.read_primary_claims(ws_path / "decision_contract.yaml")
        piv = [
            (x.get("target_id"), x.get("passed"))
            for x in (rep.get("metrics") or {}).get("pivotal_target_results") or []
        ]
        print(
            f"[REPLAY] {ws_path.name} (stage={stage}, sealed={sealed}): "
            f"ok={rep['ok']} hard={len(rep['hard_failures'])} codes={rep['hard_codes']} "
            f"claims={len(claims)} piv={piv}"
        )

    elapsed = round(time.monotonic() - t0, 2)
    print(f"[PASS] Replay smoke complete in {elapsed}s ($0.00; {len(pkg_files)} v3 files + Cowork bundle verified).")
    return 0


def run_live_micro_smoke(
    *,
    work_dir: Path | None,
    consortium: bool,
    keep_workdir: bool,
    run_deadline_s: int,
    resume_from: str | None = None,
    builder_model: str = "claude-fable-5-2",
    critic_model: str = "gpt-rosalind-astra",
    critic_fallback_model: str = "gpt-6.2-sol-healthcare",
) -> int:
    """Live synthetic micro-E2E smoke (~$1-2, ~3-6m, zero Docker) exercising real Claude + Codex + seal + verifier."""
    from v3.orchestrator import V3Config, V3Orchestrator

    # Ensure ~/.local/bin and /opt/homebrew/bin are on PATH for local claude/codex binaries
    extra_bins = [str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    cur_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join([b for b in extra_bins if b not in cur_path.split(os.pathsep)] + [cur_path])

    # Load repo .env (and parent repo .env when invoked from a git worktree); idempotent with main().
    _load_repo_dotenv()

    for req_bin in ("claude", "codex"):
        if not shutil.which(req_bin):
            print(f"[FAIL] Required CLI binary not found on PATH: {req_bin}")
            return 2

    tmp_obj = None
    if work_dir is None:
        tmp_obj = tempfile.TemporaryDirectory(prefix="v3_live_micro_smoke_")
        root = Path(tmp_obj.name)
    else:
        root = work_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)

    try:
        app_dir = root / "app"
        state_dir = root / "state"
        log_dir = root / "logs"
        inst_p = root / "instruction.txt"
        if resume_from and inst_p.is_file():
            instruction = inst_p.read_text(encoding="utf-8").strip()
        else:
            instruction, _ = stage_synthetic_micro_workspace(app_dir)

        cfg = V3Config(
            app_dir=app_dir,
            log_dir=log_dir,
            state_dir=state_dir,
            mode="fast",
            builder="claude",
            builder_model=builder_model,
            critic="codex",
            critic_model=critic_model,
            critic_fallback_model=critic_fallback_model,
            consortium_boxloop=consortium,
            prepared_intake=(not bool(resume_from)),
            resume_from=resume_from,
            enable_holdout_seal=True,
            enable_stage125_gate=False,
            max_cal_repairs=1,
            max_verify_repairs=1,
            idle_timeout_s=300,
            run_deadline_s=run_deadline_s,
            extra_pythonpath=str(REPO_ROOT),
        )
        t0 = time.monotonic()
        print(
            f"[LIVE-MICRO] Starting real v3 smoke in {root} "
            f"(consortium={consortium}, deadline={run_deadline_s}s)...",
            flush=True,
        )
        meta = V3Orchestrator(cfg).run(instruction)
        wall_s = round(time.monotonic() - t0, 1)

        vmet = meta.get("verify_metrics") or {}
        cr = meta.get("claim_review") or {}
        pre_cr = meta.get("pre_policy_claim_review") or {}
        findings = list(cr.get("findings") or []) + list(pre_cr.get("findings") or [])
        impacts_seen = sorted({str(f.get("decision_impact") or "") for f in findings if isinstance(f, dict)})
        scopes_seen = sorted({str(f.get("defect_scope") or "") for f in findings if isinstance(f, dict)})

        summary = {
            "work_dir": str(root),
            "wall_seconds": wall_s,
            "total_cost_usd": meta.get("total_cost_usd"),
            "builder_cost_usd": meta.get("builder_cost_usd"),
            "critic_cost_usd": meta.get("critic_cost_usd"),
            "status": meta.get("status"),
            "publication_status": meta.get("publication_status"),
            "policy_gate_reason": meta.get("policy_gate_reason"),
            "seal_status": meta.get("seal_status"),
            "holdout_looks": meta.get("holdout_looks"),
            "cal_verify_ok": meta.get("cal_verify_ok"),
            "verify_ok": meta.get("verify_ok"),
            "verify_hard_failures": meta.get("verify_hard_failures"),
            "claim_provenance_verified": vmet.get("claim_provenance_verified"),
            "claim_provenance_data_refs": vmet.get("claim_provenance_data_refs"),
            "claim_provenance_bib_refs": vmet.get("claim_provenance_bib_refs"),
            "repro_seconds": vmet.get("repro_seconds"),
            "stage5_pub_brief_ok": meta.get("stage5_pub_brief_ok"),
            "stage5_pub_brief_bytes": meta.get("stage5_pub_brief_bytes"),
            "stage5_mutated_files": meta.get("stage5_mutated_files"),
            "stage5_pub_honesty_issues": meta.get("stage5_pub_honesty_issues"),
            "critic_verdict": meta.get("critic_verdict"),
            "critic_mutations": meta.get("critic_mutations"),
            "critic_impacts_seen": impacts_seen,
            "critic_defect_scopes_seen": scopes_seen,
            "n_stages": len(meta.get("stages") or []),
            "stages": [
                {"stage": s.get("stage"), "sec": s.get("seconds"), "cost": s.get("cost_usd"), "rc": s.get("rc")}
                for s in (meta.get("stages") or [])
            ],
        }
        (root / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== LIVE-MICRO SMOKE SUMMARY ===")
        print(json.dumps(summary, indent=2), flush=True)

        ok = bool(
            meta.get("status") == "completed"
            and meta.get("verify_ok") is True
            and not meta.get("critic_mutations")
            and not meta.get("stage5_mutated_files")
            and not meta.get("stage5_pub_honesty_issues")
            and meta.get("stage5_pub_brief_ok") is True
            and vmet.get("claim_provenance_verified") == "3/3"
        )
        print(f"\n[{'PASS' if ok else 'WARN/FAIL'}] live-micro smoke finished in {wall_s}s (${meta.get('total_cost_usd')})")
        return 0 if ok else 1
    finally:
        if tmp_obj is not None and not keep_workdir:
            tmp_obj.cleanup()


def main() -> int:
    # Load .env before argparse so `--builder-model` etc. default to V3_* values from .env.
    _load_repo_dotenv()
    ap = argparse.ArgumentParser(description="Fast pre-flight smoke runner for modeling-agentic v3")
    ap.add_argument("--mode", choices=["replay", "live-micro"], default="replay")
    ap.add_argument(
        "--workspace",
        action="append",
        default=[],
        help="Replay workspace spec '<app_dir>[:stage[:sealed|unsealed]]' (repeatable)",
    )
    ap.add_argument("--work-dir", type=Path, default=None, help="Directory for live-micro smoke outputs")
    ap.add_argument("--consortium", action="store_true", help="Enable Stage 1.5 + Consortium bake-off in live-micro")
    ap.add_argument("--keep-workdir", action="store_true", help="Keep temporary work_dir after live-micro")
    ap.add_argument("--deadline", type=int, default=2700, help="Outer run deadline seconds for live-micro (default 2700)")
    ap.add_argument("--resume-from", choices=["calibration_review", "policy"], default=None, help="Resume an existing live-micro work_dir from checkpoint")
    ap.add_argument("--builder-model", default=os.environ.get("V3_BUILDER_MODEL", "claude-fable-5-2"))
    ap.add_argument("--critic-model", default=os.environ.get("V3_CRITIC_MODEL", "gpt-rosalind-astra"))
    ap.add_argument("--critic-fallback-model", default=os.environ.get("V3_CRITIC_FALLBACK_MODEL", "gpt-6.2-sol-healthcare"))
    args = ap.parse_args()

    if args.mode == "replay":
        return run_replay_smoke(args.workspace)
    return run_live_micro_smoke(
        work_dir=args.work_dir,
        consortium=args.consortium,
        keep_workdir=args.keep_workdir,
        run_deadline_s=args.deadline,
        resume_from=args.resume_from,
        builder_model=args.builder_model,
        critic_model=args.critic_model,
        critic_fallback_model=args.critic_fallback_model,
    )


if __name__ == "__main__":
    raise SystemExit(main())
