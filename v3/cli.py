#!/usr/bin/env python3
"""CLI entrypoint for modeling-agentic v3 (`python -m v3.cli`)."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.orchestrator import CHECKPOINTS, V3Config, V3Orchestrator


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run modeling-agentic v3 interactive scientist pipeline")
    ap.add_argument("--instruction-file", required=True, help="Path to commission / task instruction markdown file")
    ap.add_argument("--app-dir", default=os.environ.get("V3_APP_DIR", "/app"), help="Workspace root directory")
    ap.add_argument("--log-dir", default="", help="Directory for stage logs and run metadata (default: <app-dir>/v3_logs)")
    ap.add_argument("--state-dir", type=Path, help="Private directory outside workspace and logs for resume checkpoints")
    ap.add_argument("--resume-from", choices=CHECKPOINTS)
    ap.add_argument("--prepared-intake", action="store_true", help="Use staged inputs and seal them before any agent access")
    ap.add_argument("--builder", choices=["claude", "codex"], default="claude")
    ap.add_argument("--builder-model", default="claude-fable-5-2")
    ap.add_argument("--critic", choices=["codex", "claude"], default="codex")
    ap.add_argument("--critic-model", default=DEFAULT_CODEX_MODEL)
    ap.add_argument(
        "--critic-fallback-model",
        default=os.environ.get("V3_CRITIC_FALLBACK_MODEL", DEFAULT_CODEX_FALLBACK_MODEL),
        help=f"Automatic fallback critic/peer model when primary model is unavailable for current auth (default: {DEFAULT_CODEX_FALLBACK_MODEL})",
    )
    ap.add_argument("--mode", choices=["standard", "deep"], default="standard")
    cons_grp = ap.add_mutually_exclusive_group()
    cons_grp.add_argument(
        "--consortium-boxloop",
        dest="consortium_boxloop",
        action="store_true",
        default=None,
        help="Enable v3.4 Stage 1.5 Physics Memo + Parallel Cross-Family Consortium + Fresh-Context Box's Loop (auto-on in --mode deep)",
    )
    cons_grp.add_argument(
        "--no-consortium-boxloop",
        dest="consortium_boxloop",
        action="store_false",
        help="Disable v3.4 Consortium + Box's Loop even in --mode deep (for A/B ablation)",
    )
    ap.add_argument(
        "--consortium-timeout",
        type=int,
        default=int(os.environ["V3_CONSORTIUM_TIMEOUT_S"]) if os.environ.get("V3_CONSORTIUM_TIMEOUT_S") else None,
        help="Optional per-thread wall-clock cap for consortium prototypes (default: None = unlimited while active)",
    )
    ap.add_argument(
        "--compute",
        choices=["local", "auto", "coiled"],
        default="auto",
        help="Compute routing: local ($0 cloud), auto (burst heavy batches if Coiled cluster active), or coiled (require cluster)",
    )
    ap.add_argument(
        "--compute-cap-core-hours",
        type=float,
        default=None,
        help="Optional finite positive core-hour cap override (sets MA_COMPUTE_MAX_CORE_HOURS)",
    )
    ap.add_argument("--max-cal-repairs", type=int, default=4)
    ap.add_argument("--max-verify-repairs", type=int, default=3)
    ap.add_argument(
        "--idle-timeout",
        type=int,
        default=int(os.environ.get("V3_IDLE_TIMEOUT_S", "480")),
        help="True stall/freeze watchdog in seconds of zero output (default: 480)",
    )
    ap.add_argument(
        "--run-deadline",
        type=int,
        default=int(os.environ["V3_RUN_DEADLINE_S"]) if os.environ.get("V3_RUN_DEADLINE_S") else None,
        help="Optional overall run wall-clock deadline in seconds (clamps per-stage ceilings cleanly)",
    )
    ap.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Optional explicit per-call USD budget cap for Claude CLI (default: None = uncapped; stall/run-deadline guards remain active)",
    )
    ap.add_argument("--disable-holdout-seal", action="store_true", help="Disable host-managed pre-holdout tabular seal")
    ap.add_argument("--disable-g1-autopsy", action="store_true", help="Disable automatic G0->G1 cross-model structural repair pass")
    ap.add_argument("--disable-stage2a5-mech-gate", action="store_true")
    ap.add_argument("--export-docx", action="store_true", help="Also render publication_brief.docx if python-docx is installed")
    ap.add_argument("--repro-timeout", type=int, default=int(os.environ.get("V3_REPRO_TIMEOUT_S", "420")))
    ap.add_argument("--v3", action="store_true", help="Explicit pipeline declaration alias for cloud launchers")
    ap.add_argument("--launcher", default=os.environ.get("MA_LAUNCHER", ""), help="Optional launcher identifier for run metadata")
    ap.add_argument(
        "--allow-unverified-exit0",
        action="store_true",
        help="Exit 0 even if final verification fails (default: exit 1 on failed verification)",
    )
    args = ap.parse_args(argv)

    if (args.resume_from or args.prepared_intake) and args.state_dir is None:
        ap.error("--resume-from and --prepared-intake require --state-dir")

    if args.compute_cap_core_hours is not None and not (
        math.isfinite(args.compute_cap_core_hours) and args.compute_cap_core_hours > 0
    ):
        ap.error("--compute-cap-core-hours must be a finite positive number")
    if args.max_budget_usd is not None and not (
        math.isfinite(args.max_budget_usd) and args.max_budget_usd > 0
    ):
        ap.error("--max-budget-usd must be a finite positive number")

    app_dir = Path(args.app_dir)
    log_dir = Path(args.log_dir) if args.log_dir else (app_dir / "v3_logs")
    instruction = Path(args.instruction_file).read_text(encoding="utf-8").strip()
    cfg = V3Config(
        app_dir=app_dir,
        log_dir=log_dir,
        state_dir=args.state_dir,
        resume_from=args.resume_from,
        prepared_intake=args.prepared_intake,
        builder=args.builder,
        builder_model=args.builder_model,
        critic=args.critic,
        critic_model=args.critic_model,
        critic_fallback_model=args.critic_fallback_model or None,
        mode=args.mode,
        consortium_boxloop=args.consortium_boxloop,
        consortium_timeout_s=args.consortium_timeout,
        compute_mode=args.compute,
        compute_cap_core_hours=args.compute_cap_core_hours,
        max_cal_repairs=args.max_cal_repairs,
        max_verify_repairs=args.max_verify_repairs,
        idle_timeout_s=args.idle_timeout,
        run_deadline_s=args.run_deadline,
        max_budget_usd=args.max_budget_usd,
        enable_holdout_seal=not args.disable_holdout_seal,
        enable_g1_structural_autopsy=not args.disable_g1_autopsy,
        enable_stage2a5_mech_gate=not args.disable_stage2a5_mech_gate,
        export_docx=args.export_docx,
        repro_timeout_s=args.repro_timeout,
        extra_pythonpath=str(Path(__file__).resolve().parents[1]),
        launcher=args.launcher or None,
    )
    meta = V3Orchestrator(cfg).run(instruction)
    print(
        f"[v3] status={meta['status']} total=${meta['total_cost_usd']:.2f} "
        f"(builder=${meta['builder_cost_usd']:.2f}, critic=${meta['critic_cost_usd']:.2f}) "
        f"wall={meta['total_seconds']}s verify_ok={meta['verify_ok']} "
        f"pub_brief_ok={meta['stage5_pub_brief_ok']} ({meta['stage5_pub_brief_bytes']}B)",
        flush=True,
    )
    if not meta.get("verify_ok") and not args.allow_unverified_exit0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
