#!/usr/bin/env python3
"""Run bundled v3 deterministic exit verifier and print a concise Green/Red Scorecard."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
# Allow importing either bundled `scripts/v3` (inside packaged plugin) or repo root `v3`
for cand in (SCRIPT_DIR, SCRIPT_DIR.parents[3]):
    if (cand / "v3" / "verifier.py").is_file() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from v3 import verifier  # noqa: E402


def format_scorecard(rep: dict[str, Any]) -> str:
    ok = bool(rep.get("ok"))
    hard = rep.get("hard_failures") or []
    warn = rep.get("warnings") or []
    m = rep.get("metrics") or {}
    badge = "PASS" if ok else "FAIL"
    lines = [
        f"## v3 Deterministic Verifier Scorecard — **{badge}** (`stage={rep.get('stage', 'full')}`)",
        "",
        "| Check | Status / Metric |",
        "|---|---|",
        f"| **Overall Gate** | **{'PASS' if ok else f'FAIL ({len(hard)} hard failure(s))'}** |",
        f"| **Datasets Verified** | `{m.get('n_datasets_verified', '?')}` (`{m.get('n_datasets_with_url', '?')}` with http(s) URL) |",
        f"| **Model Spec Slots** | `{m.get('model_spec_slots_valid', m.get('model_spec_slots_present', '?'))}` |",
        f"| **Clean-Room `reproduce.py`** | `rc={m.get('repro_rc', 'skipped')}` · `{m.get('repro_matched_rows', '?')}` matched rows · `{m.get('repro_seconds', '?')}s` |",
        f"| **Holdout / Train WAPE** | Holdout `{m.get('holdout_wape', '?')}` · Train `{m.get('train_wape', '?')}` · Coverage `{m.get('holdout_ci_coverage', '?')}` |",
        f"| **Sampler Diagnostics** | `ESS={m.get('cal_ess', '?')}` · `R-hat={m.get('cal_rhat_max', '?')}` |",
        f"| **Scalar Traceability (`answer`↔`report`)** | `{m.get('answer_report_numeric_match', '?')}` (`{m.get('answer_report_numeric_match_pct', '?')}%`) |",
        f"| **Bibliography & Figures** | `{m.get('n_bib_refs', '?')}` papers · `{m.get('n_bib_numeric_params', '?')}` params · `{m.get('n_figures_png', '?')}` PNGs |",
    ]
    if hard:
        lines.append("\n### Hard Failures (Must Fix)")
        for h in hard:
            lines.append(f"- [FAIL] {h}")
    if warn:
        lines.append("\n### Warnings")
        for w in warn[:10]:
            lines.append(f"- [WARN] {w}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run bundled v3 deterministic verifier")
    ap.add_argument("--workspace", default=".", help="Workspace directory containing model/, output/, data_collected/")
    ap.add_argument("--stage", choices=("cal", "full"), default="full")
    ap.add_argument("--no-repro", action="store_true", help="Skip offline reproduce.py execution (fast check)")
    ap.add_argument("--timeout", type=int, default=360, help="Offline reproduce.py timeout in seconds")
    ap.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = ap.parse_args(argv)

    ws = Path(args.workspace).resolve()
    extra_pp = str(SCRIPT_DIR) if (SCRIPT_DIR / "v3").is_dir() else str(SCRIPT_DIR.parents[3])
    rep = verifier.verify_workspace(
        ws,
        stage=args.stage,
        run_repro=(args.stage == "full" and not args.no_repro),
        repro_timeout_s=args.timeout,
        extra_pythonpath=extra_pp,
        write_report=True,
    )
    out_rep = ws / "output" / "v3_verify_report.json"
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_scorecard(rep))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
