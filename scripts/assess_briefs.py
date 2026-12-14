#!/usr/bin/env python3
"""CLI for the supplementary 3-axis brief assessment layer (side-by-side with core 5-axis DMB scores)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.brief_assessment import assess_workspace_brief


def _discover_trials(job_dir: Path) -> list[Path]:
    trials: list[Path] = []
    for child in sorted(job_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "verifier" / "submission_snapshot" / "app" / "output").is_dir() or (
            child / "verifier" / "submission_snapshot" / "output"
        ).is_dir() or (child / "output").is_dir():
            trials.append(child)
    return trials


def _fmt_dim(d: dict) -> str:
    sc = d.get("score")
    tier = d.get("tier", "?")
    if sc is None:
        return f"n/a ({tier})"
    return f"{sc:.3f} ({tier})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score workspaces or DMB job trials on the 3 supplementary brief dimensions")
    ap.add_argument("--trial-dir", action="append", default=[], help="Single workspace or Harbor trial directory (repeatable)")
    ap.add_argument("--job-dir", default=None, help="Harbor job directory containing multiple trial subdirectories")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON assessment report")
    args = ap.parse_args(argv)

    targets: list[Path] = [Path(p) for p in args.trial_dir]
    if args.job_dir:
        targets.extend(_discover_trials(Path(args.job_dir)))
    if not targets:
        raise SystemExit("Provide at least one --trial-dir or --job-dir")

    results = [assess_workspace_brief(t) for t in targets]

    print("| Trial / Workspace | Status | Brief Clarity & Visual | Holdout & Epistemic | Decision Cartography | Composite |")
    print("|---|---|---:|---:|---:|---:|")
    for r in results:
        name = Path(r["path"]).name
        st = "blocked" if r["blocked_calibration"] else "completed"
        dims = r["dimensions"]
        print(
            f"| {name} | {st} | {_fmt_dim(dims['brief_clarity_visual'])} | "
            f"{_fmt_dim(dims['holdout_epistemic_discipline'])} | {_fmt_dim(dims['decision_cartography'])} | "
            f"{r['composite_score']:.3f} ({r['composite_tier']}) |"
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
