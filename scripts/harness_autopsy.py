#!/usr/bin/env python3
"""Tier-1 Read-Only Post-Run Autopsy, Verifier-Friction Miner & AST Skill Harvester.

Scans completed or in-flight Split-A `modeling-agentic` run directories (`v3_run_meta.json`,
`decision_trace.jsonl`, `v3_verify_{cal,full}_report.json`, `model/*.py`) with ZERO mutation
of source workspaces and produces:
  1. Failure-code & repair-churn ROI ledger (fire count, mean extra USD & minutes, rollback rate).
  2. Verifier friction / prune-candidate table (high-rollback, zero-improvement, or false holdout_looks>1 hits).
  3. AST skill-harvester inventory (recurring numerical/ODE/likelihood boilerplate across `model/*.py`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.snapshots import compute_exact_total_cost


_SKILL_PATTERNS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("rk4_integrator", "Hand-coded RK4 / Euler ODE stepper", ("rk4", "rk4_step", "euler_step", "ode_step")),
    ("negbin_likelihood", "Negative-binomial / overdispersed log-likelihood", ("negbin", "nbinom", "log_negbin", "nb_loglik", "overdispers")),
    ("seasonal_forcing", "Cosine / spline / term-time seasonal transmission forcing", ("seasonal", "seasonality", "term_time", "cosine_forcing", "beta_t")),
    ("contact_matrix", "Age-structured contact matrix loader/normalizer", ("contact_matrix", "mixing_matrix", "polymod", "age_mixing")),
    ("burnin_equilibration", "Pre-observation burn-in / equilibrium initializer", ("burnin", "burn_in", "equilibrat", "steady_state")),
    ("psa_paired_runner", "Paired probabilistic sensitivity analysis runner", ("run_psa", "paired_psa", "psa_draws", "monte_carlo_psa")),
    ("smc_particle_filter", "Custom stochastic particle filter / SMC likelihood", ("particle_filter", "pfilter", "smc_loglik", "bootstrap_pf")),
)


def _safe_json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def discover_run_dirs(roots: Sequence[str | Path]) -> list[Path]:
    """Discover unique run directories containing `v3_run_meta.json` under `roots` (deduplicating mirror copies)."""
    raw_dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in roots:
        root = Path(raw).resolve()
        if not root.exists():
            continue
        if (root / "v3_run_meta.json").is_file():
            if root not in seen:
                seen.add(root)
                raw_dirs.append(root)
            continue
        for mp in sorted(root.rglob("v3_run_meta.json")):
            if mp.is_symlink():
                continue
            rdir = mp.parent.resolve()
            if rdir not in seen:
                seen.add(rdir)
                raw_dirs.append(rdir)

    # Prefer log directories (`decision_trace.jsonl` present, non-`app`/non-`output` parents) over mirrored
    # `app_dir/v3_run_meta.json` written verbatim by `V3Orchestrator._write_meta_atomic()`.
    ordered = sorted(
        raw_dirs,
        key=lambda d: (
            0 if (d / "decision_trace.jsonl").is_file() else 1,
            1 if (d / "model").is_dir() or d.name in ("app", "output") else 0,
            str(d),
        ),
    )
    deduped: list[Path] = []
    seen_hashes: set[str] = set()
    seen_identities: set[tuple[str, str]] = set()
    for rdir in ordered:
        mp = rdir / "v3_run_meta.json"
        try:
            raw_bytes = mp.read_bytes()
        except OSError:
            continue
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in seen_hashes:
            continue
        try:
            meta = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        seen_hashes.add(sha)
        app_c = _locate_app_dir(rdir)
        app_key = str(app_c.resolve()) if app_c is not None else str(meta.get("app_dir") or "")
        ts_key = str(meta.get("finished_at") or meta.get("updated_at") or meta.get("started_at") or "")
        st_sig = f"{len(meta.get('stages') or [])}:{meta.get('status') or ''}:{ts_key}"
        if app_key and ts_key:
            ident = (app_key, st_sig)
            if ident in seen_identities:
                continue
            seen_identities.add(ident)
        deduped.append(rdir)
    return deduped


def _locate_app_dir(run_dir: Path) -> Path | None:
    cands = [
        run_dir / "app",
        run_dir.parent / "app",
        run_dir.parent.parent / "verifier" / "submission_snapshot" / "app",
    ]
    if run_dir.name == "output":
        cands.append(run_dir.parent)
    cands.append(run_dir)
    for cand in cands:
        if (cand / "model").is_dir() or (cand / "output").is_dir():
            return cand
    return None


def _scan_model_ast_skills(app_dir: Path | None) -> list[dict[str, Any]]:
    if app_dir is None:
        return []
    model_dir = app_dir / "model"
    if not model_dir.is_dir() or model_dir.is_symlink():
        return []
    hits: list[dict[str, Any]] = []
    seen_skills: set[str] = set()
    for pyf in sorted(model_dir.rglob("*.py")):
        if "__pycache__" in pyf.parts or pyf.is_symlink() or not pyf.is_file():
            continue
        try:
            src = pyf.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=pyf.name)
        except (OSError, SyntaxError):
            continue
        func_names = [
            n.name.lower()
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        joined = " ".join(func_names)
        for skill_id, desc, tokens in _SKILL_PATTERNS:
            if skill_id in seen_skills:
                continue
            matched = [fn for fn in func_names if any(tok in fn for tok in tokens)]
            if matched or any(tok in joined for tok in tokens):
                seen_skills.add(skill_id)
                hits.append({
                    "skill_id": skill_id,
                    "description": desc,
                    "file": pyf.relative_to(model_dir).as_posix(),
                    "functions": sorted(set(matched))[:4],
                })
    return hits


def analyze_run_dir(run_dir: Path) -> dict[str, Any]:
    """Extract read-only cost, latency, failure-code, rollback, holdout-looks, and AST skill metrics from one run."""
    meta = _safe_json(run_dir / "v3_run_meta.json")
    if not isinstance(meta, dict):
        return {"run_id": run_dir.name, "valid": False}

    stages = [s for s in (meta.get("stages") or []) if isinstance(s, dict)]
    builder_prov = str(meta.get("builder") or "claude")
    b_usd, c_usd, true_usd = compute_exact_total_cost(stages, builder_prov)
    wall_s = sum(float(s.get("seconds") or 0.0) for s in stages)

    repair_stages = [
        s for s in stages
        if any(tok in str(s.get("stage") or "").lower() for tok in ("repair", "verify_fix", "backtrack", "sync_fix", "topup"))
    ]
    repair_wall_s = sum(float(s.get("seconds") or 0.0) for s in repair_stages)
    repair_turns = sum(int(s.get("turns") or 0) for s in repair_stages)

    # Parse decision_trace.jsonl for rollback & failure-code attribution
    rollbacks: list[dict[str, Any]] = []
    code_events: list[dict[str, Any]] = []
    trace_p = run_dir / "decision_trace.jsonl"
    if trace_p.is_file() and not trace_p.is_symlink():
        for raw_ln in trace_p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            try:
                ev = json.loads(s)
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            act = str(ev.get("decision") or ev.get("action") or "")
            if "rollback" in act.lower():
                rollbacks.append({
                    "gate": str(ev.get("gate") or ""),
                    "action": act,
                    "reason": str(ev.get("reason") or ""),
                })
            inp = ev.get("inputs") if isinstance(ev.get("inputs"), dict) else {}
            cand = ev.get("candidate") if isinstance(ev.get("candidate"), dict) else {}
            codes = list(inp.get("hard_codes") or inp.get("prev_hard_codes") or cand.get("curr_hard_codes") or [])
            if codes:
                code_events.append({
                    "gate": str(ev.get("gate") or ""),
                    "action": act,
                    "codes": [str(c) for c in codes if c],
                })

    app_dir = _locate_app_dir(run_dir)
    cal_codes: list[str] = []
    full_codes: list[str] = []
    holdout_looks = 0
    frozen_int_ok: bool | None = None
    if app_dir is not None:
        cal_rep = _safe_json(app_dir / "v3_verify_cal_report.json")
        if isinstance(cal_rep, dict):
            cal_codes = [str(c) for c in (cal_rep.get("hard_codes") or []) if c]
        full_rep = _safe_json(app_dir / "v3_verify_report.json")
        if isinstance(full_rep, dict):
            full_codes = [str(c) for c in (full_rep.get("hard_codes") or []) if c]
        sa = _safe_json(app_dir / "output" / "holdout_seal_audit.json")
        if isinstance(sa, dict):
            holdout_looks = int(sa.get("holdout_looks") or 0)
            if isinstance(sa.get("frozen_integrity_ok"), bool):
                frozen_int_ok = sa["frozen_integrity_ok"]

    false_looks_poison = bool(holdout_looks >= 2 and frozen_int_ok is True)
    skills = _scan_model_ast_skills(app_dir)

    return {
        "run_id": str(meta.get("launcher") or run_dir.parent.name or run_dir.name),
        "run_dir": str(run_dir),
        "valid": True,
        "status": str(meta.get("status") or "unknown"),
        "mode": str(meta.get("mode") or "standard"),
        "version": str(meta.get("v3_version") or meta.get("version") or "unknown"),
        "builder_usd": round(b_usd, 3),
        "critic_usd": round(c_usd, 3),
        "total_usd": round(true_usd, 3),
        "wall_min": round(wall_s / 60.0, 2),
        "repair_stage_count": len(repair_stages),
        "repair_wall_min": round(repair_wall_s / 60.0, 2),
        "repair_turns": repair_turns,
        "rollback_count": len(rollbacks),
        "rollbacks": rollbacks,
        "cal_hard_codes": sorted(set(cal_codes)),
        "full_hard_codes": sorted(set(full_codes)),
        "trace_code_events": code_events,
        "holdout_looks": holdout_looks,
        "frozen_integrity_ok": frozen_int_ok,
        "false_looks_poison": false_looks_poison,
        "ast_skills": skills,
    }


def build_autopsy_report(roots: Sequence[str | Path]) -> dict[str, Any]:
    """Aggregate read-only telemetry across all discovered Split-A run directories."""
    run_dirs = discover_run_dirs(roots)
    runs = [r for d in run_dirs if (r := analyze_run_dir(d)).get("valid")]

    code_runs: dict[str, set[str]] = defaultdict(set)
    code_repair_mins: dict[str, list[float]] = defaultdict(list)
    code_rollbacks: Counter[str] = Counter()
    code_total_events: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    skill_desc: dict[str, str] = {}
    skill_examples: dict[str, list[str]] = defaultdict(list)

    for r in runs:
        rid = r["run_id"]
        all_codes = set(r["cal_hard_codes"]) | set(r["full_hard_codes"])
        for ev in r["trace_code_events"]:
            for c in ev["codes"]:
                all_codes.add(c)
                code_total_events[c] += 1
                if "rollback" in ev["action"]:
                    code_rollbacks[c] += 1
        for c in all_codes:
            code_runs[c].add(rid)
            code_repair_mins[c].append(float(r["repair_wall_min"]))
        seen_run_skills: set[str] = set()
        for sk in r["ast_skills"]:
            sid = sk["skill_id"]
            if sid not in seen_run_skills:
                seen_run_skills.add(sid)
                skill_counts[sid] += 1
            skill_desc[sid] = sk["description"]
            ex_tag = f"{rid}:{sk['file']}"
            if len(skill_examples[sid]) < 4 and ex_tag not in skill_examples[sid]:
                skill_examples[sid].append(ex_tag)

    failure_code_ledger: list[dict[str, Any]] = []
    for code, rids in sorted(code_runs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n_ev = max(code_total_events[code], len(rids))
        rb_rate = round(code_rollbacks[code] / n_ev, 3) if n_ev else 0.0
        mean_rep_m = round(statistics.fmean(code_repair_mins[code]), 2) if code_repair_mins[code] else 0.0
        failure_code_ledger.append({
            "code": code,
            "runs_hit": len(rids),
            "trace_events": code_total_events[code],
            "rollback_events": code_rollbacks[code],
            "rollback_rate": rb_rate,
            "mean_run_repair_min": mean_rep_m,
        })

    prune_candidates = [
        row for row in failure_code_ledger
        if row["rollback_rate"] >= 0.40 or (row["runs_hit"] >= 2 and row["mean_run_repair_min"] >= 15.0)
    ]

    skill_harvest = [
        {
            "skill_id": sid,
            "description": skill_desc.get(sid, ""),
            "runs_seen": cnt,
            "examples": skill_examples[sid],
        }
        for sid, cnt in skill_counts.most_common()
    ]

    statuses = Counter(r["status"] for r in runs)
    completed = [r for r in runs if r["status"] == "completed"]
    return {
        "n_runs": len(runs),
        "status_counts": dict(statuses),
        "summary": {
            "mean_total_usd": round(statistics.fmean(r["total_usd"] for r in runs), 2) if runs else 0.0,
            "mean_wall_min": round(statistics.fmean(r["wall_min"] for r in runs), 2) if runs else 0.0,
            "mean_repair_wall_min": round(statistics.fmean(r["repair_wall_min"] for r in runs), 2) if runs else 0.0,
            "completed_mean_total_usd": round(statistics.fmean(r["total_usd"] for r in completed), 2) if completed else None,
            "completed_mean_wall_min": round(statistics.fmean(r["wall_min"] for r in completed), 2) if completed else None,
            "false_holdout_looks_poison_runs": sum(1 for r in runs if r["false_looks_poison"]),
            "total_rollbacks": sum(r["rollback_count"] for r in runs),
        },
        "failure_code_ledger": failure_code_ledger,
        "verifier_prune_candidates": prune_candidates,
        "ast_skill_candidates": skill_harvest,
        "runs": runs,
    }


def format_autopsy_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of the Tier-1 autopsy report."""
    s = report.get("summary") or {}
    lines = [
        "# Modeling-Agentic Harness Autopsy Report (Tier-1 Read-Only)",
        "",
        f"- **Runs scanned:** {report.get('n_runs', 0)} (`{report.get('status_counts', {})}`)",
        f"- **Mean spend / wall-clock:** `${s.get('mean_total_usd', 0.0):.2f}` / `{s.get('mean_wall_min', 0.0):.1f} min` (repair stages: `{s.get('mean_repair_wall_min', 0.0):.1f} min`)",
        f"- **Total rollbacks:** `{s.get('total_rollbacks', 0)}` | **False `holdout_looks >= 2` poisonings:** `{s.get('false_holdout_looks_poison_runs', 0)}`",
        "",
        "## Failure-Code & Repair-Churn Ledger",
        "| Code | Runs Hit | Trace Events | Rollbacks | Rollback Rate | Mean Run Repair (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in (report.get("failure_code_ledger") or [])[:25]:
        lines.append(
            f"| `{row['code']}` | {row['runs_hit']} | {row['trace_events']} | "
            f"{row['rollback_events']} | {row['rollback_rate']:.0%} | {row['mean_run_repair_min']:.1f} |"
        )
    if not report.get("failure_code_ledger"):
        lines.append("| *(none)* | 0 | 0 | 0 | 0% | 0.0 |")

    lines += [
        "",
        "## Verifier Friction / Prune Candidates",
    ]
    if report.get("verifier_prune_candidates"):
        for row in report["verifier_prune_candidates"][:10]:
            lines.append(
                f"- `{row['code']}`: hit `{row['runs_hit']}` run(s), rollback rate `{row['rollback_rate']:.0%}`, "
                f"mean run repair `{row['mean_run_repair_min']:.1f}m`"
            )
    else:
        lines.append("- None flagged in this batch.")

    lines += [
        "",
        "## AST Skill Harvester Candidates (`model/*.py` -> `v3/lib/`)",
        "| Skill Pattern | Description | Runs Seen | Examples |",
        "|---|---|---:|---|",
    ]
    for sk in report.get("ast_skill_candidates") or []:
        lines.append(f"| `{sk['skill_id']}` | {sk['description']} | {sk['runs_seen']} | {', '.join(sk['examples'][:3])} |")
    if not report.get("ast_skill_candidates"):
        lines.append("| *(none)* | — | 0 | — |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier-1 read-only post-run autopsy, failure-code ROI ledger & AST skill harvester.")
    ap.add_argument("roots", nargs="+", help="One or more Split-A sweep or run directories to scan (read-only)")
    ap.add_argument("--out-json", default=None, help="Optional path to write full JSON report")
    ap.add_argument("--out-md", default=None, help="Optional path to write Markdown summary")
    args = ap.parse_args(list(argv) if argv is not None else None)

    report = build_autopsy_report(args.roots)
    md = format_autopsy_markdown(report)
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
