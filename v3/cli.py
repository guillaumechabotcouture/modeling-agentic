#!/usr/bin/env python3
"""CLI entrypoint for modeling-agentic v3 (`python -m v3.cli`)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from v3.orchestrator import V3Config, V3Orchestrator


def main() -> int:
    ap = argparse.ArgumentParser(description="Run modeling-agentic v3 interactive scientist pipeline")
    ap.add_argument("--instruction-file", required=True, help="Path to commission / task instruction markdown file")
    ap.add_argument("--app-dir", default=os.environ.get("V3_APP_DIR", "/app"), help="Workspace root directory")
    ap.add_argument("--log-dir", default="/tmp/v3_logs", help="Directory for stage logs and run metadata")
    ap.add_argument("--builder", choices=["claude", "codex"], default="claude")
    ap.add_argument("--builder-model", default="claude-fable-5-2")
    ap.add_argument("--critic", choices=["codex", "claude"], default="codex")
    ap.add_argument("--critic-model", default="gpt-6.2-sol")
    ap.add_argument("--mode", choices=["standard", "deep"], default="standard")
    ap.add_argument("--compute", choices=["local", "auto", "coiled"], default="auto",
                    help="Compute routing: local ($0 cloud), auto (burst heavy batches if Coiled cluster active), or coiled (require cluster)")
    ap.add_argument("--compute-cap-core-hours", type=float, default=None,
                    help="Optional core-hour cap override (sets MA_COMPUTE_MAX_CORE_HOURS)")
    ap.add_argument("--max-verify-repairs", type=int, default=2)
    ap.add_argument("--disable-stage2a5-mech-gate", action="store_true")
    ap.add_argument("--export-docx", action="store_true", help="Also render publication_brief.docx if python-docx is installed")
    ap.add_argument("--repro-timeout", type=int, default=int(os.environ.get("V3_REPRO_TIMEOUT_S", "420")))
    args = ap.parse_args()

    instruction = Path(args.instruction_file).read_text(encoding="utf-8").strip()
    cfg = V3Config(
        app_dir=Path(args.app_dir),
        log_dir=Path(args.log_dir),
        builder=args.builder,
        builder_model=args.builder_model,
        critic=args.critic,
        critic_model=args.critic_model,
        mode=args.mode,
        compute_mode=args.compute,
        compute_cap_core_hours=args.compute_cap_core_hours,
        max_verify_repairs=args.max_verify_repairs,
        enable_stage2a5_mech_gate=not args.disable_stage2a5_mech_gate,
        export_docx=args.export_docx,
        repro_timeout_s=args.repro_timeout,
        extra_pythonpath=str(Path(__file__).resolve().parents[1]),
    )
    meta = V3Orchestrator(cfg).run(instruction)
    print(
        f"[v3] DONE total=${meta['total_cost_usd']:.2f} "
        f"(builder=${meta['builder_cost_usd']:.2f}, critic=${meta['critic_cost_usd']:.2f}) "
        f"wall={meta['total_seconds']}s verify_ok={meta['verify_ok']} "
        f"pub_brief_ok={meta['stage5_pub_brief_ok']} ({meta['stage5_pub_brief_bytes']}B)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
