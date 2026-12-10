"""Core 5-stage (+ Stage 1.5/2a Consortium Box's Loop + Stage 2a.5 pre-policy gate) orchestrator for modeling-agentic v3.

Stages:
  - Stage 1: Primary data acquisition, interactive Python forensics, and 50-line scope contract
  - Stage 1.5 (v3.4.0 Consortium): Pre-code Physics & Formulation Memo + cross-family pre-code physics critique
  - Stage 2a-Parallel (v3.4.0 Consortium): Isolated cross-family prototype exploration (Charter A || Charter B)
      -> deterministic pre-holdout free-run bake-off -> multimodal cross-family Mechanism Autopsy
  - Stage 2a: Mechanistic model (fresh-context Adversarial Box's Loop Model v2 when consortium active),
      Bayesian calibration, identifiability, trial replay & calibration plots
  - Stage 2a.5 (Dual Pre-Policy Gate): Parallel multimodal visual-cal critic + mechanistic/benchmark critic
  - Stage 2b: Policy counterfactuals, paired PSA, fiscal caps, clean-room reproduce.py & working report
  - Stage 3: Deterministic exit verifier (v3.verifier) + up to N fast repairs + monotonic snapshot
  - Stage 4a: 3-Way parallel cross-family specialist critics (S1 math prose-free + S2 multimodal visual/cal
              prose-free + S3 policy/prose), priority-capped at <=4 HIGH + <=2 MEDIUM -> surgical repair
  - Stage 4b: Fast cross-family sign-off -> sync fix -> mandatory post-sync verifier re-gate + rollback safety
  - Stage 5: Strictly read-only post-sign-off IMRaD publication_brief.md (SHA-256 locked working files)
             + optional styled .docx export via v3.publish
"""
from __future__ import annotations

import concurrent.futures
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from v3 import __version__, claim_review, handoff, verifier
from v3.adapters import run_claude, run_codex
from v3.adapters._proc import accepts_kwarg
from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.holdout_seal import HoldoutSealManager, hash_tree_recursive
from v3.lib.compute import compute_status
from v3.prompts import (
    CAL_VISUAL_CRITIC_PROMPT,
    CLOUD_BURST_ADDENDUM,
    CRITIC_SIGNOFF_PROMPT,
    DEEP_STAGE1_ADDENDUM,
    DEEP_STAGE2A5_ADDENDUM,
    DEEP_STAGE2A_ADDENDUM,
    DEEP_STAGE2B_ADDENDUM,
    DEEP_STAGE5_ADDENDUM,
    SPEC_MATH_PROMPT,
    SPEC_POLICY_PROSE_PROMPT,
    SPEC_VISUAL_CAL_PROMPT,
    STAGE125_DATA_CRITIC_PROMPT,
    STAGE125_TOPUP_PROMPT,
    STAGE15_PHYSICS_CRITIQUE_PROMPT,
    STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE1_PROMPT,
    STAGE2A5_PIVOTAL_BACKTRACK_PROMPT,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_BOXLOOP_V2_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
    STAGE2A_G1_AUTOPSY_PROMPT,
    STAGE2A_G1_REPAIR_PROMPT,
    STAGE2A_MECH_CRITIC_PROMPT,
    STAGE2A_PROMPT,
    STAGE2A_REPAIR_PROMPT,
    STAGE2B_PROMPT,
    STAGE3_REPAIR_PROMPT,
    STAGE4B_SYNC_PROMPT,
    STAGE4_REPAIR_PROMPT,
    STAGE5_BLOCKED_DIAGNOSTIC_PROMPT,
    STAGE5_PUBLISH_PROMPT,
)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the best matching verdict JSON object from raw LLM text (never fooled by quoted snippets)."""
    if not text:
        return None
    text = text.strip()
    # 1. Inspect fenced JSON blocks, requiring a verdict/critical_issues key and preferring the LAST match
    fenced_hits: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj):
                fenced_hits.append(obj)
        except ValueError:
            pass
    if fenced_hits:
        return fenced_hits[-1]
    # 2. Linear raw_decode scan over the trailing 16 KB (avoids O(n^2) rescans on long text)
    tail = text[-16384:]
    dec = json.JSONDecoder()
    hits: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = tail.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(tail, idx)
            if isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj):
                hits.append(obj)
            pos = max(idx + 1, end)
        except ValueError:
            pos = idx + 1
    if hits:
        return hits[-1]
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj):
            return obj
    except ValueError:
        pass
    return None


def _parse_critic_verdict(res: dict[str, Any], label: str) -> dict[str, Any]:
    """Fail-closed critic verdict parser: crashed, timed-out, or unparseable output returns ERROR (never PASS)."""
    if res.get("timed_out") or int(res.get("rc") or 0) != 0:
        return {
            "verdict": "ERROR",
            "summary": f"{label} critic failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})",
            "critical_issues": [],
        }
    obj = extract_json_object(res.get("final_text") or "")
    if obj is None or str(obj.get("verdict") or "").upper() not in ("PASS", "REVISE"):
        return {
            "verdict": "ERROR",
            "summary": f"{label} critic returned non-JSON or missing PASS/REVISE verdict",
            "critical_issues": [],
        }
    return obj


def _to_float_safe(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def write_study_ledger(app_dir: Path, out_path: Path) -> Path:
    """Deterministically compile a prose-free structured audit ledger for Stage 4a specialists."""
    out = app_dir / "output"
    ledger: dict[str, Any] = {
        "files_model": sorted(p.name for p in (app_dir / "model").glob("*.py")) if (app_dir / "model").is_dir() else [],
        "files_figures": sorted(p.name for p in out.glob("*.png")) if out.is_dir() else [],
    }
    if (app_dir / "decision_contract.yaml").is_file():
        ledger["decision_contract_yaml"] = (app_dir / "decision_contract.yaml").read_text(encoding="utf-8")[:6000]
    for fn, key, cap in (
        ("answer.json", "answer", 8000),
        ("calibration.json", "calibration", 10000),
        ("sensitivity.json", "sensitivity", 8000),
    ):
        p = out / fn
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="replace")
            try:
                obj = json.loads(raw)
                s = json.dumps(obj, indent=1)
                ledger[key] = obj if len(s) <= cap else s[:cap] + "... [truncated]"
            except Exception:
                ledger[key] = raw[:cap]

    cfp = out / "calibration_fit.csv"
    if cfp.is_file():
        by_ss: dict[str, list[dict[str, Any]]] = {}
        with cfp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sp = (row.get("split") or "unknown").strip().lower()
                mt = (row.get("metric") or "").strip()
                st = (row.get("stratum") or "").strip()
                k = f"{sp}:{mt}[{st}]" if st and st.lower() not in ("national", "all", "") else f"{sp}:{mt}"
                by_ss.setdefault(k, []).append(row)
        cal_sum: dict[str, Any] = {}
        for k, rows in by_ss.items():
            obs = [_to_float_safe(r.get("observed")) for r in rows]
            mod = [_to_float_safe(r.get("modeled")) for r in rows]
            lo = [_to_float_safe(r.get("ci_low") or r.get("modeled_low")) for r in rows]
            hi = [_to_float_safe(r.get("ci_high") or r.get("modeled_high")) for r in rows]
            pairs = [(o, m) for o, m in zip(obs, mod) if o is not None and m is not None]
            if not pairs:
                continue
            s_obs = sum(abs(o) for o, _ in pairs)
            wape = sum(abs(m - o) for o, m in pairs) / s_obs if s_obs > 0 else None
            rel = [(m - o) / abs(o) for o, m in pairs if abs(o) > 1e-12]
            bias = sum(rel) / len(rel) if rel else None
            ratios = [h / l for l, h in zip(lo, hi) if l is not None and h is not None and l > 0]
            in_ci = [1 for o, l, h in zip(obs, lo, hi) if o is not None and l is not None and h is not None and l <= o <= h]
            tot_ci = sum(1 for o, l, h in zip(obs, lo, hi) if o is not None and l is not None and h is not None)
            entry: dict[str, Any] = {
                "n": len(pairs),
                "wape": round(wape, 4) if wape is not None else None,
                "bias": round(bias, 4) if bias is not None else None,
                "ci_cov": f"{sum(in_ci)}/{tot_ci}" if tot_ci else None,
                "median_pi_ratio": round(statistics.median(ratios), 2) if ratios else None,
            }
            if len(pairs) >= 3:
                ov = [o for o, _ in pairs]
                mv = [m for _, m in pairs]
                if statistics.mean(ov) > 0:
                    entry["obs_cv"] = round(statistics.stdev(ov) / statistics.mean(ov), 3)
                if statistics.mean(mv) > 0:
                    entry["mod_cv"] = round(statistics.stdev(mv) / statistics.mean(mv), 3)
                if max(ov) > 0:
                    entry["peak_ratio"] = round(max(mv) / max(ov), 3)
                if abs(ov[0]) > 1e-12 and abs(mv[0]) > 1e-12:
                    entry["obs_chg"] = round((ov[-1] - ov[0]) / abs(ov[0]), 3)
                    entry["mod_chg"] = round((mv[-1] - mv[0]) / abs(mv[0]), 3)
            cal_sum[k] = entry
        ledger["calibration_fit_summary"] = cal_sum
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return out_path


def merge_specialist_issues(
    spec_objs: dict[str, dict[str, Any]],
    *,
    caps_high: tuple[tuple[str, int], ...] = (("math", 2), ("visual_cal", 1), ("policy_prose", 2)),
    max_total_high: int = 4,
    max_total_med: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate and priority-cap 3-way specialist findings to <=4 HIGH + <=2 MEDIUM."""
    high_issues: list[dict[str, Any]] = []
    med_chart_issues: list[dict[str, Any]] = []
    seen_claims: set[str] = set()
    for skey, cap_h in caps_high:
        added_h = 0
        for it in (spec_objs.get(skey, {}).get("critical_issues") or []):
            if not isinstance(it, dict):
                continue
            raw_claim = (
                it.get("claim")
                or it.get("issue")
                or it.get("description")
                or it.get("summary")
                or it.get("title")
                or json.dumps(it, sort_keys=True)
            )
            sig = re.sub(r"\W+", " ", str(raw_claim).lower()).strip()[:60]
            if not sig or sig in seen_claims:
                continue
            sev = str(it.get("severity") or "HIGH").upper()
            entry = {**it, "specialist": skey}
            if not entry.get("claim"):
                entry["claim"] = str(raw_claim)[:240]
            if sev == "HIGH" and added_h < cap_h and len(high_issues) < max_total_high:
                seen_claims.add(sig)
                high_issues.append(entry)
                added_h += 1
            elif sev == "MEDIUM" and len(med_chart_issues) < max_total_med:
                seen_claims.add(sig)
                med_chart_issues.append(entry)
    return high_issues, med_chart_issues


def _score_single_prototype(work_dir: Path, label: str) -> dict[str, Any]:
    """Deterministically score a single isolated consortium prototype strictly on pre-holdout rows (zero holdout access)."""
    out_d = work_dir / "output"
    model_d = work_dir / "model"
    entry: dict[str, Any] = {
        "charter": label,
        "work_dir": str(work_dir),
        "model_py_files": sorted(p.name for p in model_d.glob("*.py")) if model_d.is_dir() else [],
        "diagnostics_present": False,
        "fit_csv_present": False,
        "diagnostic_png": None,
        "pre_holdout_metrics": {},
        "reported_diagnostics": {},
    }
    diag_p = out_d / "prototype_diagnostics.json"
    if diag_p.is_file():
        try:
            entry["reported_diagnostics"] = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            entry["diagnostics_present"] = True
        except Exception:
            pass
    png_p = out_d / "fit_diagnostic.png"
    if not png_p.is_file() and out_d.is_dir():
        cands = sorted(out_d.glob("*.png"))
        png_p = cands[0] if cands else png_p
    if png_p.is_file():
        entry["diagnostic_png"] = str(png_p)

    fit_p = out_d / "prototype_fit.csv"
    if fit_p.is_file():
        entry["fit_csv_present"] = True
        train_pairs: list[tuple[float, float]] = []
        roll_pairs: list[tuple[float, float]] = []
        in_ci = 0
        tot_ci = 0
        skipped_holdout = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sp = (row.get("split") or "").strip().lower()
                    # P1-8 Fix: Hard structural zero-leakage guard using canonical verifier holdout aliases/tokens
                    if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                        skipped_holdout += 1
                        continue
                    obs = _to_float_safe(row.get("observed"))
                    mod = _to_float_safe(row.get("modeled"))
                    if obs is None or mod is None:
                        continue
                    lo = _to_float_safe(row.get("ci_low") or row.get("modeled_low"))
                    hi = _to_float_safe(row.get("ci_high") or row.get("modeled_high"))
                    if "roll" in sp or "fold" in sp or "backtest" in sp or sp == "cv" or sp.startswith("cv_"):
                        roll_pairs.append((obs, mod))
                    else:
                        train_pairs.append((obs, mod))
                        if lo is not None and hi is not None:
                            tot_ci += 1
                            if lo <= obs <= hi:
                                in_ci += 1
        except Exception:
            pass

        pm: dict[str, Any] = {
            "n_train_rows": len(train_pairs),
            "n_rolling_rows": len(roll_pairs),
            "skipped_holdout_rows": skipped_holdout,
        }
        if train_pairs:
            ov = [o for o, _ in train_pairs]
            mv = [m for _, m in train_pairs]
            s_obs = sum(abs(o) for o in ov)
            pm["train_wape"] = round(sum(abs(m - o) for o, m in train_pairs) / s_obs, 4) if s_obs > 0 else None
            mean_o = statistics.mean(ov)
            ss_tot = sum((o - mean_o) ** 2 for o in ov)
            ss_res = sum((o - m) ** 2 for o, m in train_pairs)
            pm["train_r2"] = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else None
            if max(ov) > 0:
                pm["train_peak_ratio"] = round(max(mv) / max(ov), 3)
            pos_o = [o for o in ov if o > 0]
            pos_m = [m for m in mv if m > 0]
            if pos_o:
                pm["obs_amplitude_ratio"] = round(max(pos_o) / max(min(pos_o), 1e-9), 2)
            if pos_m:
                pm["mod_amplitude_ratio"] = round(max(pos_m) / max(min(pos_m), 1e-9), 2)
            if tot_ci > 0:
                pm["train_ci_cov"] = round(in_ci / tot_ci, 3)
        if roll_pairs:
            s_ro = sum(abs(o) for o, _ in roll_pairs)
            pm["rolling_wape"] = round(sum(abs(m - o) for o, m in roll_pairs) / s_ro, 4) if s_ro > 0 else None
        entry["pre_holdout_metrics"] = pm
    return entry


def score_consortium_prototypes(work_a: Path, work_b: Path) -> dict[str, Any]:
    """Compile a deterministic, strictly pre-holdout free-run bake-off scoreboard for Team A vs Team B."""
    sa = _score_single_prototype(work_a, "A")
    sb = _score_single_prototype(work_b, "B")
    imgs = [p for p in (sa.get("diagnostic_png"), sb.get("diagnostic_png")) if p]
    return {"A": sa, "B": sb, "diagnostic_images": imgs}


def compute_exact_total_cost(stages: list[dict[str, Any]], builder_provider: str) -> tuple[float, float, float]:
    """Non-double-counted, multi-session-aware cost accounting:
    - Claude `--continue` reports cumulative cost per session_id -> take max(cost_usd) per distinct
      cumulative session_id and sum across distinct sessions (e.g. Stage 1, Thread A, Box's Loop v2).
    - Standalone critics and incremental/Codex calls report per-call cost -> sum directly.
    - Fully backward-compatible when legacy stage dicts omit `session_id`/`role`."""
    has_session_meta = any("session_id" in s or "role" in s for s in stages)
    if not has_session_meta:
        builder_stages = [
            s for s in stages
            if ("critic" not in str(s.get("stage", "")) and "autopsy" not in str(s.get("stage", "")))
            or "repair" in str(s.get("stage", ""))
        ]
        critic_stages = [s for s in stages if s not in builder_stages]
        if builder_provider == "claude":
            builder_cost = max((float(s.get("cost_usd") or 0.0) for s in builder_stages), default=0.0)
        else:
            builder_cost = sum(float(s.get("cost_usd") or 0.0) for s in builder_stages)
        critic_cost = sum(float(s.get("cost_usd") or 0.0) for s in critic_stages)
        return round(builder_cost, 4), round(critic_cost, 4), round(builder_cost + critic_cost, 4)

    # P1-1 Fix: Reconcile incremental timeout cost estimates (cost_estimated=True) with cumulative session totals.
    # For each cumulative session, a reported (non-estimated) total supersedes prior estimates in that session,
    # while any trailing estimated calls after the last reported total are added cleanly instead of dropped by max().
    reported_max: dict[tuple[str, str], float] = {}
    est_tail: dict[tuple[str, str], float] = {}
    inc_sum: dict[str, float] = {"builder": 0.0, "critic": 0.0}
    for s in stages:
        st_name = str(s.get("stage", ""))
        role = str(s.get("role") or (
            "critic" if (("critic" in st_name or "autopsy" in st_name) and "repair" not in st_name) else "builder"
        ))
        if role not in ("builder", "critic"):
            role = "builder"
        cost = float(s.get("cost_usd") or 0.0)
        if s.get("cumulative_session") and s.get("session_id"):
            key = (role, str(s["session_id"]))
            if s.get("cost_estimated"):
                est_tail[key] = est_tail.get(key, 0.0) + cost
            else:
                reported_max[key] = max(reported_max.get(key, 0.0), cost)
                est_tail[key] = 0.0
        else:
            inc_sum[role] += cost
    all_keys = set(reported_max) | set(est_tail)
    builder_cost = inc_sum["builder"] + sum(
        reported_max.get(k, 0.0) + est_tail.get(k, 0.0) for k in all_keys if k[0] == "builder"
    )
    critic_cost = inc_sum["critic"] + sum(
        reported_max.get(k, 0.0) + est_tail.get(k, 0.0) for k in all_keys if k[0] == "critic"
    )
    return round(builder_cost, 4), round(critic_cost, 4), round(builder_cost + critic_cost, 4)


def evaluate_repair_progress(
    prev_best: dict[str, Any],
    curr: dict[str, Any],
    *,
    rel_tol: float = 0.05,
) -> tuple[str, str]:
    """Progress-based stopping & diminishing-returns decision rule for repair loops.

    Returns `(action, reason)` where `action` is one of:
      - `"stop_done"`        : logically complete (`ok=True` and `n_high==0`)
      - `"continue_improved"`: meaningful progress (cleared hard failure / HIGH critique, improved
                               benchmarks >=5%, cut primary WAPE >= rel_tol, or shifted policy ranking)
      - `"rollback_stop"`    : regressed on hard failures, benchmarks, or WAPE -> restore best snapshot & stop
      - `"stop_diminishing"` : marginal or zero improvement (< rel_tol) -> stop instead of churning
    """
    if curr.get("ok") and int(curr.get("n_high") or 0) == 0:
        return "stop_done", "verified_ok"

    p_hard = int(prev_best.get("n_hard") or 0)
    c_hard = int(curr.get("n_hard") or 0)
    if c_hard > p_hard:
        return "rollback_stop", f"regressed_hard_failures:{p_hard}->{c_hard}"
    if c_hard < p_hard:
        return "continue_improved", f"cleared_hard_failures:{p_hard}->{c_hard}"

    p_high = int(prev_best.get("n_high") or 0)
    c_high = int(curr.get("n_high") or 0)
    if c_high > p_high:
        return "rollback_stop", f"regressed_high_critiques:{p_high}->{c_high}"
    if c_high < p_high:
        return "continue_improved", f"resolved_high_critiques:{p_high}->{c_high}"

    p_b = _to_float_safe(prev_best.get("bench_pass_frac"))
    c_b = _to_float_safe(curr.get("bench_pass_frac"))
    if p_b is not None and c_b is not None:
        if c_b - p_b >= 0.05:
            return "continue_improved", f"benchmarks_improved:{p_b:.2f}->{c_b:.2f}"
        if p_b - c_b >= 0.05:
            return "rollback_stop", f"benchmarks_regressed:{p_b:.2f}->{c_b:.2f}"

    p_w = _to_float_safe(prev_best.get("primary_wape"))
    c_w = _to_float_safe(curr.get("primary_wape"))
    if p_w is not None and c_w is not None and p_w > 1e-6:
        rel_gain = (p_w - c_w) / p_w
        if rel_gain >= float(rel_tol):
            return "continue_improved", f"wape_improved:{rel_gain:.1%}"
        if rel_gain <= -float(rel_tol):
            return "rollback_stop", f"wape_regressed:{-rel_gain:.1%}"

    p_strat = str(prev_best.get("headline_strategy") or "").strip()
    c_strat = str(curr.get("headline_strategy") or "").strip()
    if p_strat and c_strat and p_strat != c_strat:
        return "continue_improved", "policy_ranking_changed"

    return "stop_diminishing", "marginal_gain_below_threshold"


def _ignore_symlinks(src: str, names: list[str]) -> list[str]:
    """shutil.copytree ignore filter that skips symlinks (including dangling ones) cleanly."""
    return [n for n in names if os.path.islink(os.path.join(src, n))]


def _prototype_has_usable_artifacts(work_dir: Path) -> bool:
    """Return True only when a consortium thread emitted usable prototype fit/diagnostic data (not an empty stub)."""
    fit_p = work_dir / "output" / "prototype_fit.csv"
    if fit_p.is_file() and fit_p.stat().st_size > 20:
        n_valid = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    if _to_float_safe(row.get("observed")) is not None and _to_float_safe(row.get("modeled")) is not None:
                        n_valid += 1
                        if n_valid >= 2:
                            return True
        except OSError:
            pass
    diag_p = work_dir / "output" / "prototype_diagnostics.json"
    model_d = work_dir / "model"
    has_nonempty_py = model_d.is_dir() and any(
        p.is_file() and not p.is_symlink() and p.stat().st_size >= 200 for p in model_d.glob("*.py")
    )
    if has_nonempty_py and diag_p.is_file() and diag_p.stat().st_size > 10:
        try:
            obj = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and obj:
                return True
        except Exception:
            pass
    return False


@dataclass
class V3Config:
    app_dir: Path
    log_dir: Path
    builder: str = "claude"
    builder_model: str = "claude-fable-5-2"
    critic: str = "codex"
    critic_model: str = DEFAULT_CODEX_MODEL
    critic_fallback_model: str | None = DEFAULT_CODEX_FALLBACK_MODEL
    mode: str = "standard"  # "standard" or "deep" (competing-hypothesis structural ensembles)
    consortium_boxloop: bool | None = None  # None -> auto-enabled in mode="deep", off in "standard"
    consortium_timeout_s: int | None = None  # Optional per-thread cap; None = unlimited while streaming output
    enable_consortium_b_fallback: bool = True
    compute_mode: str = "auto"  # "local", "auto", or "coiled"
    compute_cap_core_hours: float | None = None
    max_cal_repairs: int = 4
    max_verify_repairs: int = 3
    idle_timeout_s: int = 480  # True stall/freeze watchdog (seconds without output)
    run_deadline_s: int | None = None  # Optional outer run deadline (Harbor passes exec_timeout_sec - 600)
    max_budget_usd: float | None = None  # Default None = uncapped Claude CLI calls (no tight dollar cutoffs!)
    enforce_budget_caps: bool = False  # Opt-in legacy per-stage CLI dollar caps (telemetry budgets always tracked)
    enable_holdout_seal: bool = True  # Host-managed transactional pre-holdout seal when declared in contract
    enable_g1_structural_autopsy: bool = True  # One pre-holdout G0->G1 cross-model repair on structural failures
    diminishing_returns_rel_tol: float = 0.05  # Stop repair loops when relative gain < 5% & no hard fail cleared
    allow_unreviewed_publish: bool = False  # Block Stage 5 if all mandatory Stage 4a/4b critics returned ERROR
    enable_stage125_gate: bool = True
    enable_stage2a5_mech_gate: bool = True
    export_docx: bool = False
    repro_timeout_s: int = 420
    extra_pythonpath: str | None = None
    snapshot_dir: Path | None = None
    state_dir: Path | None = None
    launcher: str | None = None
    resume_from: str | None = None
    prepared_intake: bool = False


CHECKPOINTS = ("calibration_review", "policy")


@dataclass
class _RunContext:
    instruction: str
    t_start: float
    is_deep: bool
    budget_scale: float
    comp_st: dict[str, Any]
    cloud_addendum: str


@dataclass
class _CalibrationState:
    verification: dict[str, Any]
    stop_reason: str
    timed_out: bool
    session: str
    claims: dict[str, str]
    consortium: dict[str, Any]
    review: dict[str, Any] = field(default_factory=dict)
    visual_verdict: str | None = None
    mechanistic_verdict: str | None = None
    n_high: int = 0
    review_cost_usd: float = 0.0


class V3Orchestrator:
    """Executes the full 5-stage (+ Stage 1.5/2a Consortium Box's Loop + Stage 2a.5) v3 pipeline."""

    def __init__(
        self,
        config: V3Config,
        *,
        builder_runner: Callable[..., dict[str, Any]] | None = None,
        critic_runner: Callable[..., dict[str, Any]] | None = None,
        peer_runner: Callable[..., dict[str, Any]] | None = None,
        verify_runner: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = config
        self.app_dir = config.app_dir.resolve()
        self.log_dir = config.log_dir.resolve()
        # P0-1 Fix: Default state_dir lives in an ephemeral 0700 temp dir OUTSIDE log_dir so
        # credential files (e.g. Codex auth.json) never land in collected log trees or leak across runs!
        self._ephemeral_state = config.state_dir is None
        if config.state_dir is not None:
            self.state_dir = config.state_dir.resolve()
        else:
            self.state_dir = Path(tempfile.mkdtemp(prefix="v3_state_")).resolve()
            os.chmod(self.state_dir, 0o700)
        self.snap_dir = (config.snapshot_dir or (self.state_dir / "verified_snapshot")).resolve()
        self._builder_runner = builder_runner
        self._critic_runner = critic_runner
        self._peer_runner = peer_runner
        self._verify_runner = verify_runner
        self._stage_extra_env: dict[str, str] = {}
        self._builder_cum_cost_usd: float = 0.0
        self._builder_reported_cum_usd: float = 0.0
        self._builder_last_cap_usd: float = 0.0
        self._run_t0: float = 0.0
        self._run_deadline_mono: float | None = None
        self._final_meta_written: bool = False
        self._critic_mutations: list[dict[str, Any]] = []
        self._repair_progress_log: list[dict[str, Any]] = []
        self._seal_mgr = HoldoutSealManager(self.app_dir, self.state_dir)
        self._seal_active: bool = False
        self._g1_repair_status: str = "not_needed"
        self._publication_status: str = "pending"
        self._last_checkpoint: str | None = None
        self._stage125_summary: dict[str, Any] = {}
        self._prior_attempt_stages: list[dict[str, Any]] = []
        self._prior_attempt_cost_usd: float = 0.0
        self._stages_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self.stages: list[dict[str, Any]] = []

    def _remaining_run_s(self) -> float | None:
        if self._run_deadline_mono is None:
            return None
        return max(0.0, self._run_deadline_mono - time.monotonic())

    def _clamp_stage_timeout(
        self, requested_s: int | None = None, *, reserve_s: int = 120, min_s: int = 60,
    ) -> int | None:
        rem = self._remaining_run_s()
        if rem is None:
            return int(requested_s) if (requested_s is not None and int(requested_s) > 0) else None
        # Never grant extra runway past an expired outer deadline.
        avail = max(1, int(rem - reserve_s)) if rem > reserve_s else max(1, int(rem))
        if requested_s is None or int(requested_s) <= 0:
            return avail
        return max(1, min(int(requested_s), avail))

    def _locked_contract_path(self) -> Path:
        return self.state_dir / "sealed_vault" / "decision_contract_locked.yaml"

    def _lock_intake_contract(self) -> None:
        """Freeze Stage-1/1.25 decision_contract.yaml into private host state once before Stage 2a begins."""
        dst = self._locked_contract_path()
        if dst.is_file():
            return
        src = self.app_dir / "decision_contract.yaml"
        if src.is_file() and not src.is_symlink():
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            except OSError:
                pass

    def _active_claim_metadata(self) -> dict[str, dict[str, Any]]:
        """Read claim types and manifest-verified citable origins from the intake-locked contract."""
        locked = self._locked_contract_path()
        src = locked if (locked.is_file() and not locked.is_symlink()) else (self.app_dir / "decision_contract.yaml")
        meta = claim_review.read_claim_metadata(src)
        if not meta:
            return {}
        # When manifest.json is present, confirm empirical_forensic data_files actually exist in the verified manifest
        # (allowing holdout-seal quarantined files while the pre-holdout seal is active).
        man_p = self.app_dir / "data_collected" / "manifest.json"
        if man_p.is_file() and not man_p.is_symlink():
            verified_files, _, _ = verifier._collect_verified_manifest_files(self.app_dir)
            doc: dict[str, Any] = {}
            if self._seal_active and src.is_file() and not src.is_symlink():
                try:
                    import yaml as _yaml
                    loaded = _yaml.safe_load(src.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        doc = loaded
                except Exception:
                    doc = {}
            for entry in meta.values():
                verified_dfs: list[str] = []
                for df in entry.get("data_files") or []:
                    norm = verifier._normalize_rel_data_path(df)
                    if norm and (
                        norm in verified_files
                        or (self._seal_active and verifier._matches_seal_quarantine(norm, doc))
                    ):
                        verified_dfs.append(norm)
                entry["verified_data_files"] = verified_dfs
                entry["has_empirical_origin"] = bool(verified_dfs or (entry.get("bib_refs") or []))
        return meta

    def _write_meta_atomic(self, meta: dict[str, Any]) -> None:
        """Atomically write v3_run_meta.json to app_dir and log_dir so external kills never corrupt telemetry."""
        payload = json.dumps(meta, indent=2)
        with self._meta_lock:
            for dst_dir in (self.app_dir, self.log_dir):
                try:
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    fd, tmp_name = tempfile.mkstemp(prefix=".v3_meta_", suffix=".tmp", dir=str(dst_dir))
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as fh:
                            fh.write(payload)
                        os.replace(tmp_name, dst_dir / "v3_run_meta.json")
                    except Exception:
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
                except OSError:
                    pass

    def _flush_partial_meta(self, *, status: str = "in_progress", **details: Any) -> dict[str, Any]:
        """Flush incremental cost, token, and stage metadata after every stage or unexpected abort."""
        with self._stages_lock:
            stages_copy = list(self.stages)
        b_cost, c_cost, t_cost = compute_exact_total_cost(stages_copy, self.cfg.builder)
        seal_led = self._seal_mgr.load_ledger()
        partial = {
            "version": __version__,
            "status": status,
            "resumed_from": self.cfg.resume_from,
            "last_checkpoint": self._last_checkpoint,
            "mode": self.cfg.mode,
            "launcher": self.cfg.launcher,
            "seal_status": seal_led.get("seal_status", "not_configured"),
            "holdout_looks": int(seal_led.get("holdout_looks", 0)),
            "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": dict(self._stage125_summary),
            "publication_status": self._publication_status,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "critic_fallback_model": self.cfg.critic_fallback_model,
            "total_seconds": round(time.monotonic() - self._run_t0, 1) if self._run_t0 > 0 else 0.0,
            "builder_cost_usd": b_cost,
            "critic_cost_usd": c_cost,
            "total_cost_usd": t_cost,
            "prior_attempt_cost_usd": round(self._prior_attempt_cost_usd, 4),
            "prior_attempt_stages": list(self._prior_attempt_stages),
            "cumulative_cost_including_prior_attempts_usd": round(t_cost + self._prior_attempt_cost_usd, 4),
            "total_input_tokens": sum(int(s.get("input_tokens") or 0) for s in stages_copy),
            "total_cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in stages_copy),
            "total_output_tokens": sum(int(s.get("output_tokens") or 0) for s in stages_copy),
            "critic_mutations": list(self._critic_mutations),
            "repair_progress_log": list(self._repair_progress_log),
            "stages": stages_copy,
            **details,
        }
        self._write_meta_atomic(partial)
        return partial

    def _score_workspace_state(self, vrep: dict[str, Any], *, n_high_critiques: int = 0) -> dict[str, Any]:
        """Compute deterministic lexicographic progress score for diminishing-returns stopping & rollback."""
        met = vrep.get("metrics") if isinstance(vrep.get("metrics"), dict) else {}
        primary_wape: float | None = None
        for k in ("rolling_origin_wape", "free_run_wape", "train_wape"):
            v = _to_float_safe(met.get(k))
            if v is not None:
                primary_wape = v
                break
        if primary_wape is None:
            fit_p = self.app_dir / "output" / "calibration_fit.csv"
            if fit_p.is_file():
                pairs: list[tuple[float, float]] = []
                try:
                    with fit_p.open(encoding="utf-8", errors="replace") as fh:
                        for r in csv.DictReader(fh):
                            sp = (r.get("split") or "").strip().lower()
                            if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                                continue
                            obs = _to_float_safe(r.get("observed"))
                            mod = _to_float_safe(r.get("modeled") if "modeled" in r else r.get("predicted"))
                            if obs is not None and mod is not None:
                                pairs.append((obs, mod))
                except OSError:
                    pass
                if pairs:
                    den = sum(abs(o) for o, _ in pairs)
                    if den > 1e-12:
                        primary_wape = round(sum(abs(m - o) for o, m in pairs) / den, 4)

        bench_frac: float | None = None
        cal_p = self.app_dir / "output" / "calibration.json"
        if cal_p.is_file():
            try:
                cdoc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
                brep = cdoc.get("benchmark_replay") if isinstance(cdoc, dict) else None
                items: list[dict[str, Any]] = []
                if isinstance(brep, list):
                    items = [x for x in brep if isinstance(x, dict)]
                elif isinstance(brep, dict):
                    for v in brep.values():
                        if isinstance(v, list):
                            items.extend(x for x in v if isinstance(x, dict))
                if items:
                    n_pass = sum(1 for x in items if x.get("passed") is True)
                    bench_frac = round(n_pass / len(items), 4)
            except Exception:
                pass

        headline_strategy = ""
        ans_p = self.app_dir / "output" / "answer.json"
        if ans_p.is_file():
            try:
                adoc = json.loads(ans_p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(adoc, dict):
                    dec = adoc.get("decisions") if isinstance(adoc.get("decisions"), dict) else {}
                    headline_strategy = str(
                        adoc.get("recommended_strategy")
                        or dec.get("primary_recommendation")
                        or adoc.get("optimal_strategy")
                        or ""
                    ).strip()[:120]
            except Exception:
                pass

        return {
            "ok": bool(vrep.get("ok")),
            "n_hard": len(vrep.get("hard_failures") or []),
            "n_high": int(n_high_critiques),
            "bench_pass_frac": bench_frac,
            "primary_wape": primary_wape,
            "headline_strategy": headline_strategy,
        }

    def _handle_critic_mutations(
        self,
        critic_results: list[tuple[str, dict[str, Any]]],
        *,
        stage_label: str,
        restore_from_snapshot: bool,
    ) -> list[str]:
        """P0-2 Fix: Detect, log, and roll back any files mutated by a read-only critic."""
        mutated: list[str] = []
        for cname, res in critic_results:
            files = [str(f) for f in (res.get("read_only_mutations") or []) if f]
            if files:
                mutated.extend(files)
                self._critic_mutations.append({"stage": stage_label, "critic": cname, "files": files})
        if not mutated:
            return []
        uniq = sorted(set(mutated))
        print(
            f"[v3] SECURITY/INTEGRITY: read-only critic mutated {len(uniq)} file(s) during {stage_label}: "
            f"{uniq[:5]}; restoring verified state & re-verifying...",
            flush=True,
        )
        if restore_from_snapshot:
            self._restore_snapshot()
        return uniq

    def _builder_cap(self, base_usd: float, budget_scale: float, *, min_headroom: float = 4.0) -> float:
        """Return a monotonic, cumulative-spend-aware builder cap so repair stages never stall at 0 turns."""
        scaled = round(base_usd * budget_scale, 2)
        floor_cap = round(max(self._builder_cum_cost_usd + min_headroom, self._builder_last_cap_usd), 2)
        cap = max(scaled, floor_cap)
        self._builder_last_cap_usd = cap
        return cap

    def _find_output_pngs(self, cal_only: bool = False) -> list[str]:
        out_d = self.app_dir / "output"
        if not out_d.is_dir():
            return []
        pngs = sorted(out_d.glob("*.png"))
        if cal_only:
            cals = [p for p in pngs if re.search(r"cal|fit|holdout|credib|bench|fig1|fig2", p.name, re.I)]
            pngs = cals or pngs[:2]
        return [str(p) for p in pngs[:6]]

    def _hash_locked_files(self, root: Path | None = None, *, include_publication: bool = False) -> dict[str, str]:
        return handoff.artifact_hashes(root or self.app_dir, include_brief=include_publication)

    def _can_publish_with_caveats(self, vrep: dict[str, Any]) -> bool:
        """Allow Stage 5 read-only brief (with explicit caveats) when core deliverables, clean-room repro,
        numeric invariants, and posterior convergence are intact and ONLY residual fit warnings remain."""
        if vrep.get("ok"):
            return True
        req = (
            self.app_dir / "model" / "reproduce.py",
            self.app_dir / "output" / "model_spec.yaml",
            self.app_dir / "output" / "bibliography.json",
            self.app_dir / "output" / "calibration.json",
            self.app_dir / "output" / "calibration_fit.csv",
            self.app_dir / "output" / "scenarios.csv",
            self.app_dir / "output" / "sensitivity.json",
            self.app_dir / "output" / "answer.json",
            self.app_dir / "output" / "report.md",
        )
        if not all(p.is_file() and not p.is_symlink() and p.stat().st_size > 0 for p in req):
            return False
        hfs = [str(x) for x in (vrep.get("hard_failures") or [])]
        if not hfs:
            return True
        # v3.5.2 Typed-Code Whitelist: ONLY allow caveat-disclosed publication when EVERY remaining
        # hard failure is a soft calibration-fit code (NEVER convergence, dt, coupling, baseline, or schema bugs!)
        raw_codes = vrep.get("hard_codes")
        if isinstance(raw_codes, list) and len(raw_codes) == len(hfs):
            codes = [str(c) for c in raw_codes]
        else:
            codes = [verifier.classify_hard_failure_code(hf) for hf in hfs]
        return all(c in verifier.CAVEAT_PUBLISHABLE_CODES for c in codes)

    def _save_snapshot(
        self, target_dir: Path | None = None, *, checkpoint: dict[str, Any] | None = None,
    ) -> None:
        """Atomically snapshot model/, output/, data_collected/, and decision_contract.yaml (symlink-safe)."""
        dst_snap = (target_dir or self.snap_dir).resolve()
        dst_snap.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="v3_snap_tmp_", dir=str(dst_snap.parent)))
        try:
            for sub in ("model", "output", "data_collected"):
                src = self.app_dir / sub
                if src.is_dir() and not src.is_symlink():
                    shutil.copytree(
                        src,
                        staging / sub,
                        symlinks=False,
                        ignore_dangling_symlinks=True,
                        ignore=_ignore_symlinks,
                    )
            dc = self.app_dir / "decision_contract.yaml"
            if dc.is_file() and not dc.is_symlink():
                shutil.copy2(dc, staging / "decision_contract.yaml")
            if checkpoint is not None:
                checkpoint["files"] = self._hash_locked_files(staging, include_publication=True)
                (staging / "checkpoint.json").write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
            old_snap = dst_snap.with_name(dst_snap.name + ".old")
            if old_snap.exists():
                shutil.rmtree(old_snap, ignore_errors=True)
            if dst_snap.exists():
                dst_snap.rename(old_snap)
            staging.rename(dst_snap)
            if old_snap.exists():
                shutil.rmtree(old_snap, ignore_errors=True)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def _restore_snapshot(self, source_dir: Path | None = None, *, exact: bool = False) -> bool:
        src_snap = (source_dir or self.snap_dir).resolve()
        if not src_snap.is_dir():
            return False
        for sub in ("model", "output", "data_collected"):
            src = src_snap / sub
            dst = self.app_dir / sub
            if src.is_dir() or exact:
                if dst.is_symlink():
                    dst.unlink()
                elif dst.exists():
                    shutil.rmtree(dst, ignore_errors=True)
                if src.is_dir():
                    shutil.copytree(
                        src,
                        dst,
                        symlinks=False,
                        ignore_dangling_symlinks=True,
                        ignore=_ignore_symlinks,
                        dirs_exist_ok=True,
                    )
                else:
                    dst.mkdir(exist_ok=True)
        dc = src_snap / "decision_contract.yaml"
        if dc.is_file() and not dc.is_symlink():
            dst_dc = self.app_dir / "decision_contract.yaml"
            if dst_dc.is_symlink():
                dst_dc.unlink()
            shutil.copy2(dc, dst_dc)
        elif exact:
            (self.app_dir / "decision_contract.yaml").unlink(missing_ok=True)
        # v3.5.2 Snapshot-Safe Seal Invariant: never let a rollback re-strip unlocked holdout data or erase audit history!
        if self.cfg.enable_holdout_seal:
            self._seal_mgr.enforce_seal_state()
        return True

    def _record_stage(
        self,
        tag: str,
        res: dict[str, Any],
        *,
        role: str,
        session_id: str | None = None,
        cumulative_session: bool = False,
    ) -> None:
        rec = {
            "stage": tag,
            "role": role,
            "session_id": session_id,
            "cumulative_session": cumulative_session,
            **{k: v for k, v in res.items() if k != "final_text"},
        }
        with self._stages_lock:
            self.stages.append(rec)
        if self._run_t0 > 0:
            self._flush_partial_meta(status="in_progress")

    def _call_builder(
        self,
        tag: str,
        prompt: str,
        *,
        resume: bool,
        budget: float = 12.0,
        timeout_s: int | None = None,
        cwd: Path | None = None,
        cfg_dir_override: Path | None = None,
        session_id: str = "builder_main",
        track_main_cap: bool = True,
        effort: str | None = None,
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        run_cwd = (cwd or self.app_dir).resolve()
        eff_timeout_s = self._clamp_stage_timeout(timeout_s)
        stage_env = dict(self._stage_extra_env)
        stage_env["V3_STAGE_TAG"] = tag
        if self._builder_runner is not None:
            kw: dict[str, Any] = {
                "tag": tag,
                "prompt": prompt,
                "resume": resume,
                "budget": budget,
                "timeout_s": eff_timeout_s,
            }
            if cwd is not None and accepts_kwarg(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._builder_runner, "extra_env"):
                kw["extra_env"] = stage_env
            if effort is not None and accepts_kwarg(self._builder_runner, "effort"):
                kw["effort"] = effort
            res = self._builder_runner(**kw)
        elif self.cfg.builder == "claude":
            cli_cap = self._resolve_cli_budget(budget)
            dis_tools = ("WebFetch", "WebSearch") if self._seal_active else None
            res = run_claude(
                prompt,
                model=self.cfg.builder_model,
                cwd=run_cwd,
                cfg_dir=cfg_dir_override or (self.state_dir / "claude_builder"),
                log_path=lp,
                resume=resume,
                read_only=False,
                max_budget_usd=cli_cap,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                effort=effort,
                disallowed_tools=dis_tools,
                extra_env=stage_env,
            )
        else:
            res = run_codex(
                prompt,
                model=self.cfg.builder_model,
                fallback_model=self.cfg.critic_fallback_model if self.cfg.builder == "codex" else None,
                cwd=run_cwd,
                codex_home=cfg_dir_override or (self.state_dir / "codex_builder"),
                log_path=lp,
                resume=resume,
                read_only=False,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                extra_env=stage_env,
            )
        self._record_stage(
            tag,
            res,
            role="builder",
            session_id=session_id,
            cumulative_session=(self.cfg.builder == "claude"),
        )
        if track_main_cap:
            c_val = _to_float_safe(res.get("cost_usd"))
            if c_val is not None and c_val > 0.0:
                if self.cfg.builder == "claude":
                    if res.get("cost_estimated"):
                        # P1-1 Fix: Timeout estimate is an incremental delta for this invocation; add to cumulative cap tracker
                        self._builder_cum_cost_usd = round(self._builder_cum_cost_usd + c_val, 4)
                    else:
                        self._builder_reported_cum_usd = max(self._builder_reported_cum_usd, c_val)
                        self._builder_cum_cost_usd = max(self._builder_reported_cum_usd, c_val)
                else:
                    self._builder_cum_cost_usd = round(self._builder_cum_cost_usd + c_val, 4)
        return res

    def _call_peer_builder(
        self,
        tag: str,
        prompt: str,
        *,
        cwd: Path,
        budget: float = 8.0,
        timeout_s: int | None = None,
        session_id: str = "consortium_B",
    ) -> dict[str, Any]:
        """Run an isolated opposite-family (critic-provider) builder thread with write access in `cwd`."""
        lp = self.log_dir / f"{tag}.log"
        run_cwd = cwd.resolve()
        peer_provider = self.cfg.critic
        eff_timeout_s = self._clamp_stage_timeout(timeout_s)
        stage_env = dict(self._stage_extra_env)
        stage_env["V3_STAGE_TAG"] = tag
        if self._peer_runner is not None:
            kw: dict[str, Any] = {"tag": tag, "prompt": prompt, "budget": budget, "timeout_s": eff_timeout_s}
            if accepts_kwarg(self._peer_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._peer_runner, "extra_env"):
                kw["extra_env"] = stage_env
            res = self._peer_runner(**kw)
        elif self._builder_runner is not None:
            # Test safety: when only builder_runner is mocked, never shell out to live external CLIs
            kw = {"tag": tag, "prompt": prompt, "resume": False, "budget": budget, "timeout_s": eff_timeout_s}
            if accepts_kwarg(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            res = self._builder_runner(**kw)
        elif peer_provider == "codex":
            res = run_codex(
                prompt,
                model=self.cfg.critic_model,
                fallback_model=self.cfg.critic_fallback_model,
                cwd=run_cwd,
                codex_home=self.state_dir / f"codex_{session_id}",
                log_path=lp,
                resume=False,
                read_only=False,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                extra_env=stage_env,
            )
        else:
            cli_cap = self._resolve_cli_budget(budget)
            dis_tools = ("WebFetch", "WebSearch") if self._seal_active else None
            res = run_claude(
                prompt,
                model=self.cfg.critic_model,
                cwd=run_cwd,
                cfg_dir=self.state_dir / f"claude_{session_id}",
                log_path=lp,
                resume=False,
                read_only=False,
                max_budget_usd=cli_cap,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                disallowed_tools=dis_tools,
                extra_env=stage_env,
            )
        self._record_stage(
            tag,
            res,
            role="builder",
            session_id=session_id,
            cumulative_session=(peer_provider == "claude" and self._peer_runner is None and self._builder_runner is None),
        )
        return res

    def _call_critic(
        self,
        tag: str,
        prompt: str,
        *,
        images: list[str] | None = None,
        timeout_s: int | None = None,
        budget: float = 4.0,
        home_suffix: str = "",
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        eff_timeout_s = self._clamp_stage_timeout(timeout_s, reserve_s=60, min_s=45)
        critic_idle = int(self.cfg.idle_timeout_s) if self.cfg.idle_timeout_s else None
        if self._critic_runner is not None:
            res = self._critic_runner(tag=tag, prompt=prompt, images=images or [], timeout_s=eff_timeout_s, budget=budget)
        elif self.cfg.critic == "codex":
            res = run_codex(
                prompt,
                model=self.cfg.critic_model,
                fallback_model=self.cfg.critic_fallback_model,
                cwd=self.app_dir,
                codex_home=self.state_dir / f"codex_critic{home_suffix}",
                log_path=lp,
                resume=False,
                read_only=True,
                images=images,
                timeout_s=eff_timeout_s,
                idle_timeout_s=critic_idle,
            )
        else:
            cli_cap = self._resolve_cli_budget(budget)
            res = run_claude(
                prompt,
                model=self.cfg.critic_model,
                cwd=self.app_dir,
                cfg_dir=self.state_dir / f"claude_critic{home_suffix}",
                log_path=lp,
                resume=False,
                read_only=True,
                max_budget_usd=cli_cap,
                timeout_s=eff_timeout_s,
                idle_timeout_s=critic_idle,
            )
        self._record_stage(
            tag,
            res,
            role="critic",
            session_id=f"critic_{tag}",
            cumulative_session=False,
        )
        return res

    def _run_guarded_critic(
        self,
        tag: str,
        prompt: str,
        *,
        stage_label: str,
        images: list[str] | None = None,
        budget: float = 4.0,
        home_suffix: str = "",
    ) -> tuple[dict[str, Any], bool, dict[str, str]]:
        """Run a read-only critic against a dedicated guard snapshot (never clobbering `self.snap_dir`)."""
        guard_snap = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap)
        before = self._hash_locked_files(include_publication=True)
        response = self._call_critic(tag, prompt, images=images, budget=budget, home_suffix=home_suffix)
        after = self._hash_locked_files(include_publication=True)
        changed = [k for k in before.keys() | after.keys() if before.get(k) != after.get(k)]
        if changed:
            response["read_only_mutations"] = sorted(set(response.get("read_only_mutations") or []) | set(changed))
        mutated = bool(self._handle_critic_mutations([(tag, response)], stage_label=stage_label, restore_from_snapshot=False))
        if mutated:
            self._restore_snapshot(source_dir=guard_snap, exact=True)
            after = self._hash_locked_files(include_publication=True)
        return response, mutated, after

    def _prepare_consortium_workspace(self, work_dir: Path) -> None:
        """Create an isolated prototype sandbox copying frozen Stage 1 inputs (zero cross-thread visibility)."""
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        (work_dir / "model").mkdir(parents=True, exist_ok=True)
        (work_dir / "output").mkdir(parents=True, exist_ok=True)
        src_data = self.app_dir / "data_collected"
        if src_data.is_dir() and not src_data.is_symlink():
            shutil.copytree(
                src_data,
                work_dir / "data_collected",
                symlinks=False,
                ignore_dangling_symlinks=True,
                ignore=_ignore_symlinks,
            )
        else:
            (work_dir / "data_collected").mkdir(parents=True, exist_ok=True)
        dc = self.app_dir / "decision_contract.yaml"
        if dc.is_file() and not dc.is_symlink():
            shutil.copy2(dc, work_dir / "decision_contract.yaml")
        memo_c = self.app_dir / "model" / "physics_memo_critiqued.md"
        if memo_c.is_file() and not memo_c.is_symlink():
            shutil.copy2(memo_c, work_dir / "model" / "physics_memo_critiqued.md")

    def _run_consortium_and_autopsy(
        self,
        instruction: str,
        *,
        is_deep: bool,
        budget_scale: float,
    ) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
        """Execute Stage 1.5 (Physics Memo + Cross-Family Critique) -> Stage 2a-Parallel (Charter A || Charter B)
        -> Pre-Holdout Free-Run Bake-Off -> Multimodal Cross-Family Mechanism Autopsy."""
        # Stage 1.5a: Pre-Code Physics & Formulation Memo (fresh post-seal session so Stage-1 holdout memory never leaks!)
        self._call_builder(
            "stage15_physics_memo",
            instruction + "\n\n" + STAGE15_PHYSICS_MEMO_PROMPT,
            resume=False,
            budget=self._builder_cap(9.0, budget_scale, min_headroom=3.5),
            session_id="builder_s15_sealed",
            track_main_cap=True,
        )

        # Stage 1.5b: Read-Only Cross-Family Pre-Code Physics Critique (guarded against workspace mutations!)
        phys_res, phys_mut, _ = self._run_guarded_critic(
            "stage15_physics_critic",
            STAGE15_PHYSICS_CRITIQUE_PROMPT.format(instruction=instruction),
            stage_label="stage15_physics",
            images=[],
            budget=2.0,
            home_suffix="_phys",
        )
        phys_obj = (
            {"verdict": "ERROR", "summary": "Stage 1.5 physics critic mutated protected workspace artifacts.", "critical_issues": []}
            if phys_mut
            else _parse_critic_verdict(phys_res, "physics_memo")
        )
        (self.app_dir / "model" / "physics_critique.json").write_text(
            json.dumps(phys_obj, indent=2), encoding="utf-8"
        )
        raw_memo_p = self.app_dir / "model" / "physics_memo.md"
        raw_memo_txt = (
            raw_memo_p.read_text(encoding="utf-8", errors="replace")
            if raw_memo_p.is_file()
            else "# Pre-Code Physics Memo\n(No physics_memo.md emitted; follow decision_contract.yaml and data_forensics.md.)\n"
        )
        critiqued_memo = (
            raw_memo_txt.rstrip()
            + "\n\n---\n\n## Independent Cross-Family Pre-Code Physics Critique\n"
            + f"**Verdict:** `{phys_obj.get('verdict', 'UNKNOWN')}`\n\n"
            + f"**Summary:** {phys_obj.get('summary', '')}\n\n"
            + "```json\n"
            + json.dumps(phys_obj, indent=2)
            + "\n```\n"
        )
        (self.app_dir / "model" / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")

        # Stage 2a-Parallel: Isolated Cross-Family Prototype Exploration (Team A || Team B)
        cons_root = self.state_dir / "consortium"
        work_a = cons_root / "work_A"
        work_b = cons_root / "work_B"
        self._prepare_consortium_workspace(work_a)
        self._prepare_consortium_workspace(work_b)

        prompt_a = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(
            charter_label="A",
            charter_name="Charter A",
            work_dir=str(work_a),
            instruction=instruction,
        )
        prompt_b = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(
            charter_label="B",
            charter_name="Charter B",
            work_dir=str(work_b),
            instruction=instruction,
        )
        cons_tmo = max(300, int(self.cfg.consortium_timeout_s)) if self.cfg.consortium_timeout_s else None
        proto_budget = round(6.5 * budget_scale, 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_a = ex.submit(
                self._call_builder,
                "stage2a_consortium_A",
                prompt_a,
                resume=False,
                budget=proto_budget,
                timeout_s=cons_tmo,
                cwd=work_a,
                cfg_dir_override=self.state_dir / f"{self.cfg.builder}_consortium_A",
                session_id="consortium_A",
                track_main_cap=False,
                effort="medium",
            )
            f_b = ex.submit(
                self._call_peer_builder,
                "stage2a_consortium_B",
                prompt_b,
                cwd=work_b,
                budget=proto_budget,
                timeout_s=cons_tmo,
                session_id="consortium_B",
            )
            for tag_w, fut, sid_w in (("stage2a_consortium_A", f_a, "consortium_A"), ("stage2a_consortium_B", f_b, "consortium_B")):
                try:
                    fut.result()
                except Exception as exc:
                    print(f"[v3] WARNING: consortium worker {tag_w} raised {type(exc).__name__}: {exc}", flush=True)
                    self._record_stage(
                        tag_w,
                        {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                        role="builder",
                        session_id=sid_w,
                        cumulative_session=False,
                    )

        # P2-2 Fix: Require usable prototype artifacts (not an empty stub .py) before skipping Charter-B fallback
        b_has_artifacts = _prototype_has_usable_artifacts(work_b)
        consortium_b_fallback_used = False
        if not b_has_artifacts and self.cfg.enable_consortium_b_fallback:
            print(
                "[v3] consortium Team B emitted no usable prototype artifacts; running isolated fresh-context "
                f"{self.cfg.builder} Charter B fallback...",
                flush=True,
            )
            consortium_b_fallback_used = True
            self._call_builder(
                "stage2a_consortium_B_fallback",
                prompt_b
                + "\n\nIMPORTANT: Build Charter B cleanly from scratch as a genuinely distinct mechanistic "
                "alternative to Charter A (isolated workspace; zero shared state with Charter A).",
                resume=False,
                budget=proto_budget,
                timeout_s=cons_tmo,
                cwd=work_b,
                cfg_dir_override=self.state_dir / f"{self.cfg.builder}_consortium_B_fallback",
                session_id="consortium_B_fallback",
                track_main_cap=False,
                effort="medium",
            )

        # Deterministic Pre-Holdout Free-Run Bake-Off
        bakeoff = score_consortium_prototypes(work_a, work_b)
        bakeoff_txt = json.dumps(bakeoff, indent=2)
        (self.app_dir / "model" / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")

        # Archive bake-off diagnostics & images into log_dir/consortium/ (never auth files!)
        arch_dir = self.log_dir / "consortium"
        arch_dir.mkdir(parents=True, exist_ok=True)
        (arch_dir / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")
        (arch_dir / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")
        for lbl, wd in (("A", work_a), ("B", work_b)):
            png_s = bakeoff.get(lbl, {}).get("diagnostic_png")
            if png_s and Path(png_s).is_file():
                try:
                    shutil.copy2(png_s, arch_dir / f"prototype_{lbl}_fit_diagnostic.png")
                except OSError:
                    pass

        # Multimodal Cross-Family Mechanism Autopsy (guarded against workspace mutations!)
        autopsy_imgs = [p for p in (bakeoff.get("diagnostic_images") or []) if Path(p).is_file()][:4]
        autopsy_res, _, _ = self._run_guarded_critic(
            "stage2a_mechanism_autopsy",
            STAGE2A_AUTOPSY_PROMPT.format(
                instruction=instruction,
                bakeoff_json=bakeoff_txt,
                work_a_dir=str(work_a),
                work_b_dir=str(work_b),
            ),
            stage_label="stage2a_mechanism_autopsy",
            images=autopsy_imgs,
            budget=2.5,
            home_suffix="_autopsy",
        )
        autopsy_md = (autopsy_res.get("final_text") or "").strip()
        if not autopsy_md:
            autopsy_md = (
                "# Mechanism Autopsy (Fallback)\n"
                "Cross-family autopsy returned empty output; synthesize the strongest pre-holdout free-run "
                "physics from Team A and Team B while honoring `model/physics_memo_critiqued.md`.\n"
            )
        (self.app_dir / "model" / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
        (arch_dir / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
        return work_a, work_b, phys_obj, bakeoff, len(autopsy_md.encode("utf-8")), consortium_b_fallback_used

    def _resolve_cli_budget(self, stage_budget: float) -> float | None:
        """Return None (uncapped) by default so live Claude runs never abort on cumulative cap drift."""
        if self.cfg.max_budget_usd is not None:
            return float(self.cfg.max_budget_usd)
        if self.cfg.enforce_budget_caps:
            return float(stage_budget)
        return None

    def _run_verify(self, stage: str = "full") -> dict[str, Any]:
        if stage == "full" and self.cfg.enable_holdout_seal and not self._seal_active:
            self._seal_mgr.record_post_unlock_evaluation(label="verify_full")
        if self._verify_runner is not None:
            return self._verify_runner(app_dir=self.app_dir, stage=stage)
        eff_repro_tmo = int(self.cfg.repro_timeout_s)
        rem = self._remaining_run_s()
        if rem is not None:
            eff_repro_tmo = max(15, min(eff_repro_tmo, int(rem)))
        locked_dc = self._locked_contract_path()
        return verifier.verify_workspace(
            self.app_dir,
            stage=stage,
            run_repro=(stage == "full"),
            repro_timeout_s=eff_repro_tmo,
            extra_pythonpath=self.cfg.extra_pythonpath,
            sealed_preholdout=self._seal_active,
            forbidden_roots=[self.state_dir],
            locked_contract_path=locked_dc if locked_dc.is_file() else None,
        )

    def _recheck_findings(
        self, tag: str, phase: str, claims: dict[str, str], findings: list[dict[str, Any]],
        verification: dict[str, Any], *, stage: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        recheck: dict[str, Any] = {"verdict": "SKIPPED"}
        checked_files: dict[str, str] = {}
        remaining = self._remaining_run_s()
        ready = stage == "cal" or self._can_publish_with_caveats(verification)
        # Merge host-verified pivotal target failures into findings sent to recheck too (both Stage 2a.5 and Stage 4b!).
        merged_findings = list(findings)
        seen_rids = {f.get("review_id") for f in merged_findings if isinstance(f, dict)}
        for pf in claim_review.pivotal_target_findings(verification):
            if pf["review_id"] not in seen_rids:
                merged_findings.append(pf)
                seen_rids.add(pf["review_id"])
        claim_meta = self._active_claim_metadata()
        if merged_findings and ready and (remaining is None or remaining > 120):
            response, mutated, after = self._run_guarded_critic(
                tag,
                claim_review.recheck_prompt(
                    claims,
                    merged_findings,
                    phase,
                    verification=verification if (stage == "cal" or claim_review.pivotal_target_findings(verification)) else None,
                    claim_meta=claim_meta,
                ),
                stage_label=tag,
                images=self._find_output_pngs(cal_only=stage == "cal")[:4],
                budget=2.0,
                home_suffix=f"_{tag}",
            )
            if mutated:
                verification = self._run_verify(stage=stage)
                recheck = {"verdict": "ERROR", "summary": "The reviewer modified protected artifacts."}
            else:
                recheck = _parse_critic_verdict(response, tag)
                checked_files = after
        return claim_review.assess_claims(
            claims, merged_findings, recheck, source=tag, artifact_hashes=checked_files,
            verification=verification, claim_meta=claim_meta,
        ), verification

    def _checkpoint_identity(self, name: str, instruction: str) -> dict[str, Any]:
        ledger = self._seal_mgr.load_ledger()
        return {
            "schema": 1,
            "version": __version__,
            "name": name,
            "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "app_dir": str(self.app_dir),
            "mode": self.cfg.mode,
            "builder_provider": self.cfg.builder,
            "holdout_seal_enabled": self.cfg.enable_holdout_seal,
            "holdout_configured": bool(ledger.get("configured")),
            "vault_files": hash_tree_recursive(self._seal_mgr.vault_dir),
            "stripped_files": hash_tree_recursive(self._seal_mgr.stripped_cache_dir),
        }

    def _checkpoint(self, name: str, context: _RunContext, calibration: _CalibrationState) -> None:
        if self._ephemeral_state:
            return
        self._save_snapshot(self.state_dir / "checkpoints" / name, checkpoint={
            **self._checkpoint_identity(name, context.instruction),
            "calibration": asdict(calibration),
            "stages": self.stages,
            "critic_mutations": self._critic_mutations,
            "repair_progress": self._repair_progress_log,
            "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": self._stage125_summary,
        })
        self._last_checkpoint = name
        self._flush_partial_meta()

    def _resume(self, context: _RunContext, name: str) -> dict[str, Any]:
        snapshot = self.state_dir / "checkpoints" / name
        if not snapshot.is_dir():
            snapshot = snapshot.with_name(snapshot.name + ".old")
        record = json.loads((snapshot / "checkpoint.json").read_text(encoding="utf-8"))
        ledger = self._seal_mgr.load_ledger()
        expected = self._checkpoint_identity(name, context.instruction)
        differences = [key for key, value in expected.items() if record.get(key) != value]
        if differences:
            raise ValueError(f"Checkpoint provenance mismatch: {', '.join(differences)}")
        if name == "calibration_review" and ledger.get("ever_unlocked"):
            raise ValueError("Calibration review cannot be resumed after holdout unlock")
        if record.get("files") != self._hash_locked_files(snapshot, include_publication=True):
            raise ValueError("Checkpoint artifact hashes do not match")
        # Preserve interrupted post-checkpoint spend from any prior attempt before overwriting v3_run_meta.json.
        self._prior_attempt_stages = []
        self._prior_attempt_cost_usd = 0.0
        for meta_cand in (self.log_dir / "v3_run_meta.json", self.app_dir / "v3_run_meta.json"):
            if meta_cand.is_file() and not meta_cand.is_symlink():
                try:
                    prev_meta = json.loads(meta_cand.read_text(encoding="utf-8"))
                    if isinstance(prev_meta, dict):
                        prev_prior = prev_meta.get("prior_attempt_stages")
                        if isinstance(prev_prior, list):
                            self._prior_attempt_stages.extend(prev_prior)
                        prev_stages = prev_meta.get("stages")
                        ckpt_len = len(record.get("stages") or [])
                        if isinstance(prev_stages, list) and len(prev_stages) > ckpt_len:
                            self._prior_attempt_stages.extend(prev_stages[ckpt_len:])
                        if self._prior_attempt_stages:
                            self._prior_attempt_cost_usd = compute_exact_total_cost(
                                self._prior_attempt_stages, self.cfg.builder
                            )[2]
                        elif isinstance(prev_meta.get("prior_attempt_cost_usd"), (int, float)):
                            self._prior_attempt_cost_usd = float(prev_meta["prior_attempt_cost_usd"])
                        break
                except Exception:
                    pass
        calibration = _CalibrationState(**record["calibration"])
        # A resumed builder reconstructs context from disk and starts a separate billing session.
        calibration.session = f"builder_checkpoint_{name}_{time.time_ns()}"
        self._restore_snapshot(snapshot, exact=True)
        self._seal_active = bool(ledger.get("currently_sealed"))
        self.stages = record["stages"]
        self._critic_mutations = record["critic_mutations"]
        self._repair_progress_log = record["repair_progress"]
        self._g1_repair_status = record["g1_repair_status"]
        self._stage125_summary = dict(record.get("stage125_data_gate") or {})
        self._last_checkpoint = name
        self._flush_partial_meta()
        if name == "calibration_review":
            return self._review_calibration(context, calibration, fresh_session=True)
        return self._run_policy(context, calibration, fresh_session=True)

    @staticmethod
    def _checkpoint_prompt(context: _RunContext, verification: dict[str, Any], prompt: str) -> str:
        return (
            "Continue from the restored workspace. Use the files on disk as the current state. "
            "The original commission and calibration verification are included below.\n\n"
            f"{context.instruction}\n\nCalibration verification:\n{json.dumps(verification, indent=2)}\n\n"
            + prompt
        )

    def run(self, instruction: str) -> dict[str, Any]:
        """Run complete Stage 1 -> 2a -> 2a.5 -> 2b -> 3 -> 4a -> 4b -> 5 pipeline."""
        if self.cfg.resume_from and (self._ephemeral_state or self.cfg.resume_from not in CHECKPOINTS):
            raise ValueError("Resume requires a persistent state directory and a known checkpoint")
        if self.cfg.prepared_intake and (self._ephemeral_state or not self.cfg.enable_holdout_seal):
            raise ValueError("Prepared intake requires a persistent state directory and holdout sealing")
        self.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not self._ephemeral_state and (
            self.state_dir == self.app_dir or self.app_dir in self.state_dir.parents
            or self.state_dir in self.app_dir.parents
            or self.state_dir == self.log_dir or self.log_dir in self.state_dir.parents
            or self.state_dir in self.log_dir.parents
        ):
            raise ValueError("Persistent state must be outside the workspace and separate from collected logs")
        self.app_dir.mkdir(parents=True, exist_ok=True)
        with (
            (self.state_dir / "v3_run.lock").open("a") as state_lock,
            (self.app_dir / ".v3_run.lock").open("a") as workspace_lock,
        ):
            try:
                for lock in (state_lock, workspace_lock):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("The v3 state directory or workspace is already in use") from exc
            if not self.cfg.resume_from and (
                (self.state_dir / "checkpoints").exists() or self._seal_mgr.ledger_path.exists()
            ):
                raise ValueError("Use a fresh state directory or explicitly resume an existing checkpoint")
            return self._run_locked(instruction)

    def _run_locked(self, instruction: str) -> dict[str, Any]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("data_collected", "model", "output"):
            path = self.app_dir / sub
            if path.is_symlink():
                raise ValueError(f"Workspace directory {sub} must not be a symlink")
            path.mkdir(parents=True, exist_ok=True)

        t_start = time.monotonic()
        is_deep = str(self.cfg.mode).lower() == "deep"
        budget_scale = 1.6 if is_deep else 1.0
        comp_mode = str(self.cfg.compute_mode or "auto").strip().lower()
        if self.cfg.compute_cap_core_hours is not None:
            cap_v = self.cfg.compute_cap_core_hours
            if isinstance(cap_v, bool) or not (math.isfinite(float(cap_v)) and float(cap_v) > 0.0):
                raise ValueError(f"compute_cap_core_hours must be finite and > 0, got {cap_v!r}")
        stage_env = dict(os.environ)
        stage_env["V3_COMPUTE_MODE"] = comp_mode
        if self.cfg.compute_cap_core_hours is not None:
            stage_env["MA_COMPUTE_MAX_CORE_HOURS"] = str(self.cfg.compute_cap_core_hours)
        comp_st = compute_status(mode=comp_mode, environ=stage_env)
        if comp_mode in ("coiled", "dask") and not comp_st["cloud_available"]:
            raise RuntimeError(
                f"compute_mode='{comp_mode}' requested, but MA_COMPUTE_SCHEDULER is not configured. "
                "Start/attach a cluster via cloud/run_cluster.py or cloud/vm_job.py, or run with --compute auto/local."
            )
        self._stage_extra_env = {"V3_COMPUTE_MODE": comp_mode}
        if self.cfg.compute_cap_core_hours is not None:
            self._stage_extra_env["MA_COMPUTE_MAX_CORE_HOURS"] = str(self.cfg.compute_cap_core_hours)
        cloud_addendum = CLOUD_BURST_ADDENDUM if comp_st["cloud_active"] else ""

        self._run_t0 = t_start
        self._run_deadline_mono = (
            t_start + float(self.cfg.run_deadline_s)
            if (self.cfg.run_deadline_s is not None and float(self.cfg.run_deadline_s) > 0)
            else None
        )
        self._final_meta_written = False
        self._critic_mutations = []
        self._repair_progress_log = []
        self._builder_cum_cost_usd = 0.0
        self._builder_reported_cum_usd = 0.0
        self._builder_last_cap_usd = 0.0
        self._publication_status = "pending"
        self._last_checkpoint = None
        self._stage125_summary = {}
        self._prior_attempt_stages = []
        self._prior_attempt_cost_usd = 0.0
        self.stages = []
        try:
            context = _RunContext(instruction, t_start, is_deep, budget_scale, comp_st, cloud_addendum)
            if self.cfg.resume_from:
                return self._resume(context, self.cfg.resume_from)
            return self._run_stages(context)
        finally:
            if not self._final_meta_written and (not self.cfg.resume_from or self._last_checkpoint):
                self._flush_partial_meta(status="interrupted")
            self._stage_extra_env = {}
            if self._ephemeral_state and self.state_dir.exists():
                shutil.rmtree(self.state_dir, ignore_errors=True)

    def _run_stage125_data_gate(
        self, instruction: str, *, is_deep: bool, budget_scale: float, s1_session: str,
    ) -> dict[str, Any]:
        """Stage 1.25: Pre-seal deterministic intake + dry-run holdout-seal check + cross-family data-sufficiency audit."""
        def _deterministic_intake() -> tuple[list[str], list[str], dict[str, Any], dict[str, Any]]:
            hard: list[str] = []
            warn: list[str] = []
            met: dict[str, Any] = {}
            has_manifest = (self.app_dir / "data_collected" / "manifest.json").is_file()
            contract_p = self.app_dir / "decision_contract.yaml"
            # In real runs always run full check_data_and_contract; in mocked unit tests run when manifest exists.
            if self._verify_runner is None or has_manifest:
                verifier.check_data_and_contract(self.app_dir, hard, warn, met)
            elif contract_p.is_file() and not contract_p.is_symlink():
                try:
                    import yaml as _yaml
                    cdoc = _yaml.safe_load(contract_p.read_text(encoding="utf-8"))
                    if isinstance(cdoc, dict):
                        hard.extend(verifier._evidence_contract_issues(cdoc))
                        hard.extend(verifier._pivotal_targets_contract_issues(cdoc))
                except Exception as exc:
                    hard.append(f"decision_contract.yaml parse error: {exc}")
            seal_dry = (
                self._seal_mgr.dry_run_seal_check()
                if self.cfg.enable_holdout_seal
                else {"configured": False, "predicted_seal_status": "disabled", "ok": True}
            )
            return hard, warn, met, seal_dry

        intake_hard, intake_warn, intake_met, seal_dry = _deterministic_intake()
        intake_payload = {
            "contract_and_data_hard_failures": intake_hard,
            "contract_and_data_warnings": intake_warn[:12],
            "metrics": intake_met,
            "seal_dry_run": seal_dry,
        }
        crit_obj: dict[str, Any] = {"verdict": "SKIPPED", "critical_issues": []}
        rem = self._remaining_run_s()
        if rem is None or rem > 300:
            crit_res, s125_mut, _ = self._run_guarded_critic(
                "stage125_data_sufficiency_critic",
                STAGE125_DATA_CRITIC_PROMPT.format(
                    instruction=instruction,
                    intake_json=json.dumps(intake_payload, indent=2),
                ),
                stage_label="stage125",
                budget=1.5,
                home_suffix="_s125_data",
            )
            if s125_mut:
                crit_obj = {"verdict": "ERROR", "summary": "Stage 1.25 critic mutated protected Stage-1 artifacts.", "critical_issues": []}
            else:
                crit_obj = _parse_critic_verdict(crit_res, "Stage 1.25 data sufficiency")

        high_issues = [
            it for it in (crit_obj.get("critical_issues") or [])
            if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"
        ][:3]
        needs_topup = bool(
            intake_hard
            or not seal_dry.get("ok", True)
            or (str(crit_obj.get("verdict") or "").upper() == "REVISE" and high_issues)
        )
        topup_ran = False
        rem_top = self._remaining_run_s()
        if needs_topup and (rem_top is None or rem_top > 360):
            topup_ran = True
            gate_packet = {
                "contract_and_data_hard_failures": intake_hard,
                "seal_dry_run": seal_dry,
                "critic_summary": crit_obj.get("summary") or "",
                "critical_issues": high_issues,
            }
            self._call_builder(
                "stage125_data_topup",
                STAGE125_TOPUP_PROMPT.format(gate_json=json.dumps(gate_packet, indent=2)),
                resume=True,
                budget=self._builder_cap(9.0, budget_scale, min_headroom=3.5),
                session_id=s1_session,
                effort="medium",
            )
            intake_hard, intake_warn, intake_met, seal_dry = _deterministic_intake()

        summary = {
            "critic_verdict": crit_obj.get("verdict"),
            "n_high_issues": len(high_issues),
            "topup_ran": topup_ran,
            "post_gate_hard_failures": intake_hard,
            "post_gate_seal_dry_run": seal_dry,
        }
        try:
            (self.log_dir / "stage125_data_gate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except OSError:
            pass
        return summary

    def _run_stages(self, context: _RunContext) -> dict[str, Any]:
        instruction = context.instruction
        is_deep = context.is_deep
        budget_scale = context.budget_scale
        cloud_addendum = context.cloud_addendum
        self._builder_cum_cost_usd = 0.0
        self._builder_last_cap_usd = 0.0
        use_consortium = (
            bool(self.cfg.consortium_boxloop)
            if self.cfg.consortium_boxloop is not None
            else is_deep
        )
        s1_session = "builder_s1" if use_consortium else "builder_main"
        s2_session = "builder_s2" if use_consortium else "builder_main"

        # Prepared intake accepts a host-staged contract and inputs before any agent runs.
        if self.cfg.prepared_intake:
            if any(any((self.app_dir / sub).iterdir()) for sub in ("model", "output")):
                raise ValueError("Prepared intake requires empty model and output directories")
            hard: list[str] = []
            verifier.check_data_and_contract(self.app_dir, hard, [], {})
            if hard:
                raise ValueError("Prepared intake validation failed: " + "; ".join(hard))
        else:
            s1_prompt = STAGE1_PROMPT.format(instruction=instruction, app_dir=str(self.app_dir))
            if is_deep:
                s1_prompt += DEEP_STAGE1_ADDENDUM
            self._call_builder(
                "stage1_acquire_eda",
                s1_prompt,
                resume=False,
                budget=self._builder_cap(6.0, budget_scale, min_headroom=4.0),
                session_id=s1_session,
            )
            if self.cfg.enable_stage125_gate:
                self._stage125_summary = self._run_stage125_data_gate(
                    instruction, is_deep=is_deep, budget_scale=budget_scale, s1_session=s1_session,
                )

        # Freeze Stage-1/1.25 intake contract in host state before Stage 2a begins (prevents post-intake tolerance weakening).
        self._lock_intake_contract()
        # v3.5.2 Transactional Host-Managed Pre-Holdout Seal (if declared in decision_contract.yaml)
        primary_claims = claim_review.read_primary_claims(self.app_dir / "decision_contract.yaml")
        self._seal_active = False
        self._g1_repair_status = "not_needed"
        self._publication_status = "pending"
        if self.cfg.enable_holdout_seal:
            seal_led = self._seal_mgr.seal_from_contract(before_agent_access=self.cfg.prepared_intake)
            if self.cfg.prepared_intake and seal_led.get("seal_status") != "sealed":
                raise ValueError(f"Prepared intake requires a complete holdout seal, got {seal_led.get('seal_status')}")
            self._seal_active = bool(seal_led.get("currently_sealed"))
            if self._seal_active and not use_consortium:
                # Fresh builder session so Stage 2a never carries Stage 1 EDA holdout values in memory!
                s2_session = "builder_s2_sealed"
                self._builder_cum_cost_usd = 0.0
                self._builder_reported_cum_usd = 0.0
                self._builder_last_cap_usd = 0.0

        # Optional Stage 1.5 + Stage 2a-Parallel Consortium & Multimodal Mechanism Autopsy (v3.4)
        phys_crit_obj: dict[str, Any] = {"verdict": "SKIPPED"}
        consortium_bakeoff: dict[str, Any] | None = None
        autopsy_bytes = 0
        consortium_b_fallback_used = False
        s2a_core = STAGE2A_PROMPT + (DEEP_STAGE2A_ADDENDUM if is_deep else "") + cloud_addendum
        if use_consortium:
            (
                work_a,
                work_b,
                phys_crit_obj,
                consortium_bakeoff,
                autopsy_bytes,
                consortium_b_fallback_used,
            ) = self._run_consortium_and_autopsy(
                instruction,
                is_deep=is_deep,
                budget_scale=budget_scale,
            )
            # Start a FRESH context session (resume=False) for Adversarial Box's Loop Model v2
            # so Model v2 has zero sunk-cost anchoring to Stage 1 chatter or Team A's prototype!
            self._builder_cum_cost_usd = 0.0
            self._builder_reported_cum_usd = 0.0
            self._builder_last_cap_usd = 0.0
            s2a_prompt = STAGE2A_BOXLOOP_V2_PROMPT.format(
                app_dir=str(self.app_dir),
                instruction=instruction,
                work_a_dir=str(work_a),
                work_b_dir=str(work_b),
                stage2a_core_requirements=s2a_core,
            )
            s2a_resume = False
        else:
            s2a_prompt = s2a_core
            s2a_resume = not self._seal_active
            if self._seal_active:
                s2a_prompt = (
                    "[HOST PRE-HOLDOUT SEAL ACTIVE: Holdout rows/columns have been stripped from `data_collected/` "
                    "for Stage 2a. Fit and validate strictly on pre-holdout data (rolling-origin / external benchmarks). "
                    "Holdout will be unlocked once at Stage 2b after your model is frozen.]\n\n"
                    + s2a_prompt
                )
            if self.cfg.prepared_intake:
                s2a_prompt = instruction + "\n\n" + s2a_prompt

        # Stage 2a: Mechanistic Model(s) (or Box's Loop Model v2) + Calibration + Identifiability + Trial Replay + Plot
        s2a_res = self._call_builder(
            "stage2a_model_calibrate",
            s2a_prompt,
            resume=s2a_resume,
            budget=self._builder_cap(13.0, budget_scale, min_headroom=6.0),
            session_id=s2_session,
        )
        cal_rep = self._run_verify(stage="cal")
        prev_cal_timed_out = bool(s2a_res.get("timed_out"))
        cal_best_snap = self.state_dir / "cal_best_snapshot"
        cal_best_score = self._score_workspace_state(cal_rep)
        cal_stop_reason = "verified_ok" if cal_rep.get("ok") else "not_run"
        if not cal_rep.get("ok"):
            self._save_snapshot(target_dir=cal_best_snap)
        max_cal = max(0, int(self.cfg.max_cal_repairs))
        for cal_i in range(1, max_cal + 1):
            if cal_rep.get("ok"):
                cal_stop_reason = "verified_ok"
                break
            rem_run = self._remaining_run_s()
            if rem_run is not None and rem_run < 600:
                cal_stop_reason = "run_deadline_reserve"
                break
            cal_fix_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(cal_rep, indent=2))
            if prev_cal_timed_out:
                cal_fix_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: Your previous Stage-2a pass stopped mid-flight after editing "
                    "files on disk. Inspect the edits you ALREADY made in `model/` first and run the calibration "
                    "script cleanly rather than starting a fresh redesign!\n\n"
                    + cal_fix_prompt
                )
            cal_res = self._call_builder(
                f"stage2a_cal_repair_{cal_i}",
                cal_fix_prompt,
                resume=True,
                budget=self._builder_cap(15.0 + 2.5 * cal_i, budget_scale, min_headroom=4.0),
                session_id=s2_session,
            )
            prev_cal_timed_out = bool(cal_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")
            curr_cal_score = self._score_workspace_state(cal_rep)
            if cal_rep.get("ok"):
                cal_best_score = curr_cal_score
                self._save_snapshot(target_dir=cal_best_snap)
                cal_stop_reason = "verified_ok"
                self._repair_progress_log.append(
                    {"loop": "stage2a_cal", "iter": cal_i, "action": "stop_done", "reason": "verified_ok", "score": curr_cal_score}
                )
                break
            if prev_cal_timed_out:
                # Allow continuation handoff pass when interrupted mid-edit rather than triggering diminishing-returns early
                self._repair_progress_log.append(
                    {"loop": "stage2a_cal", "iter": cal_i, "action": "continue_handoff", "reason": cal_res.get("timeout_reason") or "timed_out", "score": curr_cal_score}
                )
                cal_stop_reason = "max_repairs_after_timeout"
                continue
            action, reason = evaluate_repair_progress(
                cal_best_score, curr_cal_score, rel_tol=self.cfg.diminishing_returns_rel_tol
            )
            self._repair_progress_log.append(
                {"loop": "stage2a_cal", "iter": cal_i, "action": action, "reason": reason, "score": curr_cal_score}
            )
            if action == "continue_improved":
                cal_best_score = curr_cal_score
                self._save_snapshot(target_dir=cal_best_snap)
                cal_stop_reason = "max_repairs_reached"
            elif action == "rollback_stop":
                self._restore_snapshot(source_dir=cal_best_snap)
                cal_rep = self._run_verify(stage="cal")
                cal_stop_reason = f"regressed_rolled_back:{reason}"
                break
            else:
                cal_stop_reason = f"diminishing_returns:{reason}"
                break

        # v3.5.2 Targeted Cross-Family Pre-Holdout Structural Autopsy -> G1 Fresh-Session Repair
        cal_hfs = list(cal_rep.get("hard_failures") or [])
        cal_codes = set(
            cal_rep.get("hard_codes")
            if isinstance(cal_rep.get("hard_codes"), list) and len(cal_rep.get("hard_codes") or []) == len(cal_hfs)
            else [verifier.classify_hard_failure_code(h) for h in cal_hfs]
        )
        rem_for_g1 = self._remaining_run_s()
        if (
            self.cfg.enable_g1_structural_autopsy
            and not cal_rep.get("ok")
            and bool(cal_codes & verifier.STRUCTURAL_REPAIR_CODES)
            and (rem_for_g1 is None or rem_for_g1 >= 2400)
        ):
            # Ensure pre-G1 snapshot exists so a regressive G1 attempt can roll back cleanly!
            if not cal_best_snap.is_dir():
                self._save_snapshot(target_dir=cal_best_snap)
            g1_autopsy_res, _, _ = self._run_guarded_critic(
                "stage2a_g1_structural_autopsy",
                STAGE2A_G1_AUTOPSY_PROMPT.format(
                    instruction=instruction,
                    verify_json=json.dumps(cal_rep, indent=2),
                ),
                stage_label="stage2a_g1_autopsy",
                images=self._find_output_pngs(cal_only=True),
                budget=2.5,
                home_suffix="_g1_autopsy",
            )
            g1_md = (g1_autopsy_res.get("final_text") or "").strip() or (
                "Resolve every structural, convergence, discretization, or coupling hard failure in model/."
            )
            (self.log_dir / "stage2a_g1_structural_autopsy.md").write_text(g1_md + "\n", encoding="utf-8")
            # Fresh session for G1 repair, and advance s2_session so Stage 2b resumes the repaired context!
            s2_session = f"{s2_session}_g1"
            self._builder_cum_cost_usd = 0.0
            self._builder_reported_cum_usd = 0.0
            self._builder_last_cap_usd = 0.0
            g1_res = self._call_builder(
                "stage2a_g1_structural_repair",
                STAGE2A_G1_REPAIR_PROMPT.format(
                    app_dir=str(self.app_dir),
                    verify_json=json.dumps(cal_rep, indent=2),
                    autopsy_md=g1_md,
                ),
                resume=False,
                budget=self._builder_cap(16.0, budget_scale, min_headroom=6.0),
                session_id=s2_session,
            )
            prev_cal_timed_out = bool(g1_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")
            curr_g1_score = self._score_workspace_state(cal_rep)
            if cal_rep.get("ok"):
                cal_best_score = curr_g1_score
                cal_stop_reason = "g1_structural_resolved"
                self._g1_repair_status = "resolved"
                self._save_snapshot(target_dir=cal_best_snap)
            else:
                g1_action, g1_reason = evaluate_repair_progress(
                    cal_best_score, curr_g1_score, rel_tol=self.cfg.diminishing_returns_rel_tol
                )
                self._repair_progress_log.append(
                    {"loop": "stage2a_g1_structural", "iter": 1, "action": g1_action, "reason": g1_reason, "score": curr_g1_score}
                )
                if g1_action == "rollback_stop":
                    self._restore_snapshot(source_dir=cal_best_snap)
                    cal_rep = self._run_verify(stage="cal")
                    self._g1_repair_status = f"regressed_rolled_back:{g1_reason}"
                else:
                    if g1_action == "continue_improved":
                        cal_best_score = curr_g1_score
                        self._save_snapshot(target_dir=cal_best_snap)
                    self._g1_repair_status = "residual_failures"

        calibration = _CalibrationState(
            verification=cal_rep, stop_reason=cal_stop_reason, timed_out=prev_cal_timed_out,
            session=s2_session, claims=primary_claims,
            consortium={
                "consortium_enabled": use_consortium,
                "consortium_b_fallback_used": consortium_b_fallback_used,
                "physics_critic_verdict": phys_crit_obj.get("verdict"),
                "consortium_autopsy_bytes": autopsy_bytes,
                "consortium_bakeoff": consortium_bakeoff,
            },
        )
        self._checkpoint("calibration_review", context, calibration)
        return self._review_calibration(context, calibration, fresh_session=False)

    def _review_calibration(
        self, context: _RunContext, calibration: _CalibrationState, *, fresh_session: bool,
    ) -> dict[str, Any]:
        instruction = context.instruction
        is_deep = context.is_deep
        budget_scale = context.budget_scale
        cal_rep = calibration.verification
        claim_scope_prompt = claim_review.scope_prompt(calibration.claims, claim_meta=self._active_claim_metadata())
        review_start_cost = compute_exact_total_cost(self.stages, self.cfg.builder)[2]

        # Stage 2a.5 (P1 Fix #5): Parallel Dual Pre-Policy Gate (Visual-Cal + Mechanistic/Benchmark)
        guard_snap_2a5 = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap_2a5)
        cal_imgs = self._find_output_pngs(cal_only=True)
        cal_vjson = json.dumps(cal_rep, indent=2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_vis = ex.submit(
                self._call_critic,
                "stage2a_visual_cal_critic",
                CAL_VISUAL_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson) + claim_scope_prompt,
                images=cal_imgs,
                budget=2.0,
                home_suffix="_cal_vis",
            )
            f_mech = (
                ex.submit(
                    self._call_critic,
                    "stage2a5_mech_benchmark_critic",
                    STAGE2A_MECH_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson)
                    + (DEEP_STAGE2A5_ADDENDUM if is_deep else "") + claim_scope_prompt,
                    images=[],
                    budget=2.5 if is_deep else 2.0,
                    home_suffix="_cal_mech",
                )
                if self.cfg.enable_stage2a5_mech_gate
                else None
            )
            cal_vis_res = f_vis.result()
            cal_mech_res = f_mech.result() if f_mech is not None else {"final_text": ""}

        if self._handle_critic_mutations(
            [("stage2a_visual_cal_critic", cal_vis_res), ("stage2a5_mech_benchmark_critic", cal_mech_res)],
            stage_label="stage2a5",
            restore_from_snapshot=False,
        ):
            self._restore_snapshot(source_dir=guard_snap_2a5, exact=True)
            cal_rep = self._run_verify(stage="cal")

        cal_vis_obj = _parse_critic_verdict(cal_vis_res, "cal_visual")
        cal_mech_obj = (
            _parse_critic_verdict(cal_mech_res, "cal_mech")
            if self.cfg.enable_stage2a5_mech_gate
            else {"verdict": "SKIPPED", "summary": "Stage 2a.5 mech gate disabled", "critical_issues": []}
        )
        pre_policy_high: list[dict[str, Any]] = []
        for src_tag, obj, cap in (("visual", cal_vis_obj, 2), ("mech", cal_mech_obj, 2)):
            added = 0
            for it in (obj.get("critical_issues") or []):
                if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH" and added < cap:
                    pre_policy_high.append({**it, "pre_policy_gate": src_tag})
                    added += 1

        (self.app_dir / "cal_pre_policy_critique.json").write_text(
            json.dumps({"visual": cal_vis_obj, "mechanistic": cal_mech_obj, "merged_high": pre_policy_high}, indent=2),
            encoding="utf-8",
        )
        need_pre_repair = bool(
            pre_policy_high
            and (
                str(cal_vis_obj.get("verdict") or "").upper() == "REVISE"
                or str(cal_mech_obj.get("verdict") or "").upper() == "REVISE"
            )
        )
        if need_pre_repair:
            pre_prompt = STAGE2A_REPAIR_PROMPT.format(
                verify_json=json.dumps({
                    "visual_summary": cal_vis_obj.get("summary"),
                    "mechanistic_summary": cal_mech_obj.get("summary"),
                    "critical_issues": pre_policy_high[:4],
                }, indent=2)
            )
            if calibration.timed_out:
                pre_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: An earlier calibration pass stopped mid-flight. "
                    "Inspect existing `model/` edits first and cap this repair at <= 2 focused edit-run cycles.\n\n"
                    + pre_prompt
                )
            pre_res = self._call_builder(
                "stage2a5_pre_policy_repair",
                self._checkpoint_prompt(context, cal_rep, pre_prompt) if fresh_session else pre_prompt,
                resume=not fresh_session,
                budget=self._builder_cap(22.0, budget_scale, min_headroom=5.0),
                session_id=calibration.session,
            )
            fresh_session = False
            calibration.timed_out = bool(pre_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")

        pre_findings = [
            issue
            for source, critique in (("pre_policy_visual", cal_vis_obj), ("pre_policy_mechanistic", cal_mech_obj))
            for issue in claim_review.high_findings(source, critique)
        ]
        # Fail closed when a pre-policy specialist critic errored out so claims are never certified unreviewed.
        for source, critique in (("pre_policy_visual", cal_vis_obj), ("pre_policy_mechanistic", cal_mech_obj)):
            if str(critique.get("verdict") or "").upper() == "ERROR":
                pre_findings.append({
                    "review_id": f"{source}:error",
                    "review_source": source,
                    "severity": "HIGH",
                    "claim": f"Pre-policy specialist critic '{source}' unavailable (ERROR); calibration review incomplete.",
                    "scope_known": False,
                    "decision_impact": "non_pivotal",
                    "root_cause": "review_unavailable",
                })
        # Merge host-verified deterministic pivotal calibration target failures directly into pre-policy review.
        existing_rids = {f["review_id"] for f in pre_findings}
        for pf in claim_review.pivotal_target_findings(cal_rep):
            if pf["review_id"] not in existing_rids:
                pre_findings.append(pf)
                existing_rids.add(pf["review_id"])
        if not pre_findings and not cal_rep.get("ok"):
            pre_findings = claim_review.high_findings("calibration_verifier", {
                "verdict": "REVISE",
                "summary": "Calibration verification failed and needs a finding-specific diagnosis.",
            })
        pre_review, cal_rep = self._recheck_findings(
            "stage2a5_finding_recheck", "pre-policy calibration", calibration.claims, pre_findings, cal_rep, stage="cal",
        )
        actionable = [item for item in pre_review["findings"] if item.get("recheck_repair")][:2]
        remaining = self._remaining_run_s()
        if actionable and (remaining is None or remaining > 480):
            self._save_snapshot(self.state_dir / "pre_policy_retry_base")
            retry_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(actionable, indent=2))
            self._call_builder(
                "stage2a5_finding_repair",
                self._checkpoint_prompt(context, cal_rep, retry_prompt) if fresh_session else retry_prompt,
                resume=not fresh_session,
                budget=self._builder_cap(24.0, budget_scale, min_headroom=5.0),
                session_id=calibration.session,
            )
            fresh_session = False
            retry_cal = self._run_verify(stage="cal")
            retry_review, retry_rep = self._recheck_findings(
                "stage2a5_finding_recheck_retry", "pre-policy calibration", calibration.claims,
                pre_review["findings"], retry_cal, stage="cal",
            )
            previous = {item["review_id"] for item in pre_review["findings"] if item["status"] == "resolved"}
            current = {item["review_id"] for item in retry_review["findings"] if item["status"] == "resolved"}
            targeted = {item["review_id"] for item in actionable}
            # Allow acceptance when generic calibration is ok (or strictly fewer hard failures) and at least one targeted finding closed.
            prev_hards = len(cal_rep.get("hard_failures") or [])
            retry_hards = len(retry_rep.get("hard_failures") or [])
            accepted = bool((retry_rep.get("ok") or retry_hards < prev_hards) and previous <= current and targeted & current)
            self._repair_progress_log.append({
                "loop": "stage2a5_finding_repair", "iter": 1,
                "action": "keep" if accepted else "rollback_stop",
                "reason": "finding_resolved" if accepted else "no_verified_target_closure",
                "findings": sorted(targeted),
            })
            if accepted:
                pre_review, cal_rep = retry_review, retry_rep
            else:
                self._restore_snapshot(self.state_dir / "pre_policy_retry_base", exact=True)
                cal_rep = self._run_verify(stage="cal")
                # Force fresh builder context on next stage so the builder does not assume rolled-back edits remain on disk.
                fresh_session = True

        # Dedicated pre-holdout structural / observation-operator / anchoring backtrack when pivotal fixable issues stay open.
        open_pivotal_items = [
            item for item in (pre_review.get("findings") or [])
            if item.get("status") == "open"
            and claim_review.is_pivotal_impact(item.get("decision_impact"))
            and item.get("root_cause") == "fixable_formulation_or_data"
        ]
        remaining_bt = self._remaining_run_s()
        if open_pivotal_items and (remaining_bt is None or remaining_bt > 600):
            self._save_snapshot(self.state_dir / "pre_policy_backtrack_base")
            bt_packet = {
                "open_pivotal_findings": open_pivotal_items[:3],
                "pivotal_target_results": (cal_rep.get("metrics") or {}).get("pivotal_target_results") or [],
                "calibration_hard_failures": cal_rep.get("hard_failures") or [],
            }
            bt_prompt = STAGE2A5_PIVOTAL_BACKTRACK_PROMPT.format(pivotal_json=json.dumps(bt_packet, indent=2))
            self._call_builder(
                "stage2a5_pivotal_backtrack",
                self._checkpoint_prompt(context, cal_rep, bt_prompt),
                resume=False,
                budget=self._builder_cap(26.0, budget_scale, min_headroom=5.0),
                session_id=f"{calibration.session}_bt",
            )
            bt_cal = self._run_verify(stage="cal")
            bt_review, bt_rep = self._recheck_findings(
                "stage2a5_pivotal_backtrack_recheck", "pre-policy calibration", calibration.claims,
                pre_review["findings"], bt_cal, stage="cal",
            )
            prev_open_piv = set(pre_review.get("open_pivotal_fixable") or [])
            new_open_piv = set(bt_review.get("open_pivotal_fixable") or [])
            prev_blocked_claims = set(pre_review.get("pivotal_blocked_claims") or [])
            new_blocked_claims = set(bt_review.get("pivotal_blocked_claims") or [])
            prev_res_ids = {item["review_id"] for item in pre_review["findings"] if item["status"] == "resolved"}
            new_res_ids = {item["review_id"] for item in bt_review["findings"] if item["status"] == "resolved"}
            prev_hards_bt = len(cal_rep.get("hard_failures") or [])
            new_hards_bt = len(bt_rep.get("hard_failures") or [])
            bt_accepted = bool(
                (bt_rep.get("ok") or new_hards_bt <= prev_hards_bt)
                and prev_res_ids <= new_res_ids
                and (
                    new_open_piv < prev_open_piv
                    or (new_open_piv <= prev_open_piv and new_blocked_claims < prev_blocked_claims)
                )
            )
            self._repair_progress_log.append({
                "loop": "stage2a5_pivotal_backtrack", "iter": 1,
                "action": "keep" if bt_accepted else "rollback_stop",
                "reason": "pivotal_issue_resolved_or_bounded" if bt_accepted else "pivotal_issue_remained_open",
                "before_open_pivotal": sorted(prev_open_piv),
                "after_open_pivotal": sorted(new_open_piv),
            })
            if bt_accepted:
                pre_review, cal_rep = bt_review, bt_rep
                fresh_session = True
            else:
                self._restore_snapshot(self.state_dir / "pre_policy_backtrack_base", exact=True)
                cal_rep = self._run_verify(stage="cal")
                fresh_session = True

        (self.log_dir / "pre_policy_claim_review.json").write_text(json.dumps(pre_review, indent=2), encoding="utf-8")
        calibration.verification = cal_rep
        calibration.review = pre_review
        calibration.visual_verdict = cal_vis_obj.get("verdict")
        calibration.mechanistic_verdict = cal_mech_obj.get("verdict")
        calibration.n_high = len(pre_policy_high)
        calibration.review_cost_usd = round(compute_exact_total_cost(self.stages, self.cfg.builder)[2] - review_start_cost, 4)
        claim_meta = self._active_claim_metadata()
        policy_admitted, _ = self._policy_gate_decision(
            cal_rep, pre_review, calibration.claims, claim_meta=claim_meta,
        )
        if policy_admitted:
            self._checkpoint("policy", context, calibration)
        return self._run_policy(context, calibration, fresh_session=fresh_session)

    @staticmethod
    def _policy_gate_decision(
        cal_rep: dict[str, Any],
        pre_review: dict[str, Any],
        primary_claims: dict[str, str],
        *,
        claim_meta: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        """Three-way pre-policy gate: block on broken calibration or all-(policy-)claims pivotal failure; scope partial claims."""
        hard_msgs = list(cal_rep.get("hard_failures") or [])
        hard_codes = list(cal_rep.get("hard_codes") or [verifier.classify_hard_failure_code(m) for m in hard_msgs])
        non_pivotal_hards = [c for c in hard_codes if c != "PIVOTAL_TARGET_MISS"]
        if not cal_rep.get("ok") and (non_pivotal_hards or not primary_claims):
            return False, "generic_calibration_failed"
        if primary_claims:
            if pre_review.get("all_claims_pivotal_blocked"):
                return False, "all_claims_pivotal_blocked"
            if pre_review.get("all_policy_claims_pivotal_blocked"):
                return False, "all_policy_claims_pivotal_blocked"
            # Also block if failed identifiable pivotal targets cover all policy/model claims even without specialist recheck.
            piv_results = (cal_rep.get("metrics") or {}).get("pivotal_target_results") or []
            failed_claims: set[str] = set()
            for r in piv_results:
                if isinstance(r, dict) and r.get("identifiable_from_data", True) and not r.get("passed", True):
                    failed_claims.update(c for c in (r.get("claims") or []) if c in primary_claims)
            policy_claims = {
                c for c in primary_claims
                if str(((claim_meta or {}).get(c) or {}).get("claim_type") or "").strip().lower() != "empirical_forensic"
            }
            target_scope = policy_claims or set(primary_claims)
            if failed_claims and failed_claims >= target_scope:
                return False, "all_claims_pivotal_target_missed"
            if pre_review.get("pivotal_blocked_claims") or failed_claims:
                return True, "scoped_partial_claims"
            if pre_review.get("magnitude_caveated_claims"):
                return True, "admitted_magnitude_caveated"
            return True, "admitted"
        # Legacy workspaces without declared primary_claims: block only if an explicit pivotal fixable defect remained open.
        if pre_review.get("open_pivotal_fixable"):
            return False, "pivotal_issue_unresolved"
        return True, "admitted"

    def _run_policy(
        self, context: _RunContext, calibration: _CalibrationState, *, fresh_session: bool,
    ) -> dict[str, Any]:
        claim_meta = self._active_claim_metadata()
        policy_admitted, gate_reason = self._policy_gate_decision(
            calibration.verification, calibration.review, calibration.claims, claim_meta=claim_meta,
        )
        if not policy_admitted:
            self._publication_status = "blocked_calibration"
            seal_led_blk = self._seal_mgr.load_ledger()
            if self.cfg.enable_holdout_seal and seal_led_blk.get("configured"):
                try:
                    self._seal_mgr.export_audit_json()
                    (self.log_dir / "holdout_seal_ledger.json").write_text(
                        json.dumps(seal_led_blk, indent=2), encoding="utf-8"
                    )
                except OSError:
                    pass
            # Persist pre-policy claim review so downstream readers/auditors see the exact blocking findings.
            pre_rev_json = json.dumps(calibration.review, indent=2)
            try:
                (self.log_dir / "claim_review.json").write_text(pre_rev_json, encoding="utf-8")
                cr_out = self.app_dir / "output" / "claim_review.json"
                cr_out.parent.mkdir(parents=True, exist_ok=True)
                if not cr_out.parent.is_symlink():
                    if cr_out.is_symlink():
                        cr_out.unlink()
                    cr_out.write_text(pre_rev_json, encoding="utf-8")
            except OSError:
                pass
            diag_ok, diag_bytes, diag_mut = self._write_blocked_diagnostic_report(
                context, calibration, gate_reason
            )
            handoff.write_handoff(self.app_dir, verification=calibration.verification, publication="blocked_calibration")
            meta = self._flush_partial_meta(
                status="blocked_calibration",
                policy_gate_reason=gate_reason,
                cal_verify_ok=bool(calibration.verification.get("ok")),
                cal_stop_reason=calibration.stop_reason,
                cal_visual_verdict=calibration.visual_verdict,
                cal_mech_verdict=calibration.mechanistic_verdict,
                cal_pre_policy_n_high=calibration.n_high,
                verify_ok=False,
                verify_hard_failures=calibration.verification.get("hard_failures") or [],
                verify_metrics=calibration.verification.get("metrics") or {},
                pre_policy_claim_review=calibration.review,
                pre_policy_review_cost_usd=calibration.review_cost_usd,
                stage5_pub_brief_ok=False,
                stage5_pub_brief_bytes=diag_bytes,
                stage5_blocked_diagnostic_ok=diag_ok,
                stage5_blocked_diagnostic_mutated_files=diag_mut,
                modeling_handoff=handoff.HANDOFF,
            )
            self._final_meta_written = True
            return meta
        instruction = context.instruction
        is_deep = context.is_deep
        budget_scale = context.budget_scale
        s2_session = calibration.session
        primary_claims = calibration.claims
        pre_review = calibration.review
        pre_notice = claim_review.publication_notice(pre_review)
        claim_scope_prompt = claim_review.scope_prompt(primary_claims, claim_meta=claim_meta)

        # v3.5.2 Atomic Pre-Holdout Unlock at Stage 2a -> Stage 2b boundary (freezes model/ hashes & restores raw vault)
        unlock_header = ""
        holdout_notice = ""
        if self.cfg.enable_holdout_seal and self._seal_mgr.load_ledger().get("configured"):
            ul_led = self._seal_mgr.unlock_for_holdout()
            self._seal_active = False
            holdout_notice = self._seal_mgr.validation_notice(ul_led)
            unlock_header = (
                f"[HOST HOLDOUT UNLOCKED: Pre-holdout `model/` SHA-256 frozen "
                f"(`{str(ul_led.get('pre_holdout_freeze_digest') or '')[:16]}`), raw `data_collected/` restored, "
                f"`output/holdout_seal_audit.json` initialized (`holdout_looks={ul_led.get('holdout_looks', 1)}`, "
                f"`seal_status={ul_led.get('seal_status')}`). Score the frozen pre-holdout model cleanly on the "
                f"unlocked holdout WITHOUT re-tuning calibration parameters on holdout rows.]\n\n"
            )

        # Stage 2b: Policy Counterfactuals, Paired PSA, Clean-Room reproduce.py & Working Report
        s2b_prompt = unlock_header + STAGE2B_PROMPT + (DEEP_STAGE2B_ADDENDUM if is_deep else "") + context.cloud_addendum
        if holdout_notice:
            s2b_prompt += "\n\n" + holdout_notice
        if pre_notice:
            s2b_prompt += (
                "\nThe harness triaged these claims before policy analysis:\n"
                "- Any claim marked **Insufficient fit** failed decision-critical calibration after backtrack: "
                "quarantine its numbers strictly as exploratory and do NOT recommend a policy from it.\n"
                "- Any claim marked **Directional finding only (magnitude caveated)** has a robust directional sign "
                "across sensitivity bounds despite an open magnitude/precision defect: issue the directional policy "
                "conclusion clearly while explicitly caveating exact point-estimate/ICER precision.\n"
                "- Any claim marked **Evidence-limited** rests on a data-non-identifiable quantity: run a mandatory "
                "sensitivity/mechanism-fork envelope across its plausible range and state whether the ranking is invariant or where it flips.\n"
                "- Deliver full policy analysis for all independent passing claims.\n\n" + pre_notice
            )
        if calibration.timed_out:
            s2b_prompt = (
                "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your Stage-2a.5 pre-policy calibration repair "
                "TIMED OUT mid-flight. Inspect existing edits in `model/` first and verify `output/calibration.json` "
                "before running policy counterfactuals and `model/reproduce.py`.\n\n"
                + s2b_prompt
            )
        s2b_res = self._call_builder(
            "stage2b_policy_report",
            self._checkpoint_prompt(context, calibration.verification, s2b_prompt) if fresh_session else s2b_prompt,
            resume=not fresh_session,
            budget=self._builder_cap(28.0, budget_scale, min_headroom=8.0),
            session_id=s2_session,
        )

        # Stage 3: Full Deterministic Exit Verifier + Diminishing-Returns Ratchet Repairs + Monotonic Snapshot
        vrep = self._run_verify(stage="full")
        prev_v3_timed_out = bool(s2b_res.get("timed_out"))
        v3_best_snap = self.state_dir / "v3_best_snapshot"
        v3_best_score = self._score_workspace_state(vrep)
        verify_stop_reason = "verified_ok" if vrep.get("ok") else "not_run"
        if not vrep.get("ok"):
            self._save_snapshot(target_dir=v3_best_snap)
        for rep_i in range(1, max(0, int(self.cfg.max_verify_repairs)) + 1):
            if vrep.get("ok"):
                verify_stop_reason = "verified_ok"
                break
            rem_run = self._remaining_run_s()
            if rem_run is not None and rem_run < 480:
                verify_stop_reason = "run_deadline_reserve"
                break
            v3_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
            if prev_v3_timed_out:
                v3_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: Your previous Stage-2b/Stage-3 pass stopped mid-flight "
                    "after editing files on disk. Inspect the edits you ALREADY made first and run "
                    "`model/reproduce.py` cleanly rather than restarting a fresh redesign.\n\n"
                    + v3_prompt
                )
            v3_res = self._call_builder(
                f"stage3_verify_repair_{rep_i}",
                v3_prompt,
                resume=True,
                budget=self._builder_cap(30.0 + 3.0 * rep_i, budget_scale, min_headroom=5.0),
                session_id=s2_session,
            )
            prev_v3_timed_out = bool(v3_res.get("timed_out"))
            vrep = self._run_verify(stage="full")
            curr_v3_score = self._score_workspace_state(vrep)
            if vrep.get("ok"):
                verify_stop_reason = "verified_ok"
                self._repair_progress_log.append(
                    {"loop": "stage3_verify", "iter": rep_i, "action": "stop_done", "reason": "verified_ok", "score": curr_v3_score}
                )
                break
            if prev_v3_timed_out:
                self._repair_progress_log.append(
                    {"loop": "stage3_verify", "iter": rep_i, "action": "continue_handoff", "reason": v3_res.get("timeout_reason") or "timed_out", "score": curr_v3_score}
                )
                verify_stop_reason = "max_repairs_after_timeout"
                continue
            action, reason = evaluate_repair_progress(
                v3_best_score, curr_v3_score, rel_tol=self.cfg.diminishing_returns_rel_tol
            )
            self._repair_progress_log.append(
                {"loop": "stage3_verify", "iter": rep_i, "action": action, "reason": reason, "score": curr_v3_score}
            )
            if action == "continue_improved":
                v3_best_score = curr_v3_score
                self._save_snapshot(target_dir=v3_best_snap)
                verify_stop_reason = "max_repairs_reached"
            elif action == "rollback_stop":
                self._restore_snapshot(source_dir=v3_best_snap)
                vrep = self._run_verify(stage="full")
                verify_stop_reason = f"regressed_rolled_back:{reason}"
                break
            else:
                verify_stop_reason = f"diminishing_returns:{reason}"
                break

        if vrep.get("ok") or self._can_publish_with_caveats(vrep):
            self._save_snapshot()

        # Stage 4a: 3-Way Parallel Cross-Family Specialist Auditors
        ledger_p = self.state_dir / "v3_study_ledger.json"
        write_study_ledger(self.app_dir, ledger_p)
        all_imgs = self._find_output_pngs(cal_only=False)
        vjson = json.dumps(vrep, indent=2)
        s4a_specs = (
            ("math", "stage4a_critic_math", SPEC_MATH_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)), [], "_math"),
            ("visual_cal", "stage4a_critic_visual_cal", SPEC_VISUAL_CAL_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)), all_imgs, "_vis"),
            ("policy_prose", "stage4a_critic_policy_prose", SPEC_POLICY_PROSE_PROMPT.format(instruction=instruction, verify_json=vjson), [], "_pol"),
        )
        guard_snap_4a = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap_4a)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = {
                skey: ex.submit(self._call_critic, stag, sprompt + claim_scope_prompt, images=simgs, home_suffix=ssuf)
                for skey, stag, sprompt, simgs, ssuf in s4a_specs
            }
            s4a_res_map = {skey: fut.result() for skey, fut in futs.items()}

        # P0-2 Fix: Roll back strictly from dedicated guard snapshot if any Stage 4a critic mutated workspace files
        if self._handle_critic_mutations(
            [(f"stage4a_critic_{k}", r) for k, r in s4a_res_map.items()],
            stage_label="stage4a",
            restore_from_snapshot=False,
        ):
            self._restore_snapshot(source_dir=guard_snap_4a, exact=True)
            vrep = self._run_verify(stage="full")

        spec_objs: dict[str, dict[str, Any]] = {
            skey: _parse_critic_verdict(s4a_res_map[skey], skey) for skey in ("math", "visual_cal", "policy_prose")
        }
        # P1-3 Fix: Retry any errored mandatory Stage 4a specialist critic once (if run deadline allows)
        rem_for_retry = self._remaining_run_s()
        if rem_for_retry is None or rem_for_retry > 360:
            for skey, stag, sprompt, simgs, ssuf in s4a_specs:
                if str(spec_objs[skey].get("verdict") or "").upper() == "ERROR":
                    retry_res, retry_mut, _ = self._run_guarded_critic(
                        f"{stag}_retry",
                        sprompt + claim_scope_prompt,
                        stage_label="stage4a_retry",
                        images=simgs,
                        home_suffix=f"{ssuf}_r",
                    )
                    if retry_mut:
                        vrep = self._run_verify(stage="full")
                    retry_obj = _parse_critic_verdict(retry_res, skey)
                    if str(retry_obj.get("verdict") or "").upper() != "ERROR":
                        spec_objs[skey] = retry_obj

        high_issues, med_chart_issues = merge_specialist_issues(spec_objs)
        merged_issues = high_issues + med_chart_issues
        any_revise = any(str(spec_objs[k].get("verdict") or "").upper() == "REVISE" for k in spec_objs)
        any_error = any(str(spec_objs[k].get("verdict") or "").upper() == "ERROR" for k in spec_objs)
        # P1-3 Fix: Never collapse a REVISE verdict with missing/empty issue entries into PASS
        if any_revise and not merged_issues:
            for skey in ("math", "visual_cal", "policy_prose"):
                if str(spec_objs[skey].get("verdict") or "").upper() == "REVISE":
                    synthesized = {
                        "id": f"{skey.upper()}-01",
                        "severity": "HIGH",
                        "specialist": skey,
                        "claim": str(spec_objs[skey].get("summary") or f"{skey} specialist requested revision")[:240],
                        "evidence": f"stage4a_critic_{skey}",
                        "fix": "Address specialist revision summary and re-run model/reproduce.py",
                    }
                    high_issues.append(synthesized)
                    merged_issues.append(synthesized)
        overall_crit_verdict = (
            "REVISE" if any_revise else ("ERROR" if any_error else "PASS")
        )
        crit_obj = {
            "verdict": overall_crit_verdict,
            "summary": " | ".join(f"{k}: {spec_objs[k].get('summary', '')}" for k in ("math", "visual_cal", "policy_prose")),
            "specialist_verdicts": {k: spec_objs[k].get("verdict") for k in spec_objs},
            "critical_issues": merged_issues,
            "raw_specialists": spec_objs,
        }
        (self.app_dir / "cross_model_critique.json").write_text(json.dumps(crit_obj, indent=2), encoding="utf-8")

        signoff_obj: dict[str, Any] = {"verdict": "SKIPPED", "critical_issues": []}
        if crit_obj["verdict"] == "REVISE" and merged_issues:
            s4a_res = self._call_builder(
                "stage4a_critic_repair",
                STAGE4_REPAIR_PROMPT.format(
                    critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2)
                ),
                resume=True,
                budget=self._builder_cap(38.0, budget_scale, min_headroom=6.0),
                session_id=s2_session,
            )
            vrep = self._run_verify(stage="full")
            if not vrep.get("ok") and not self._can_publish_with_caveats(vrep):
                s4a_fix_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
                if s4a_res.get("timed_out"):
                    s4a_fix_prompt = (
                        "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your Stage-4a critic repair TIMED OUT "
                        "mid-flight after editing files on disk. Inspect the edits you ALREADY made first, finish "
                        "running `model/reproduce.py` cleanly, and do NOT restart a fresh redesign.\n\n"
                        + s4a_fix_prompt
                    )
                self._call_builder(
                    "stage4a_post_repair_verify_fix",
                    s4a_fix_prompt,
                    resume=True,
                    budget=self._builder_cap(41.0, budget_scale, min_headroom=4.0),
                    session_id=s2_session,
                )
                vrep = self._run_verify(stage="full")
            if vrep.get("ok") or self._can_publish_with_caveats(vrep):
                self._save_snapshot()
            elif self._restore_snapshot():
                vrep = self._run_verify(stage="full")

            # Stage 4b: Fast Post-Repair Sign-Off + Mandatory Post-Sync Verifier Re-Gate (P0 Fix #3)
            so_res, so_mut, _ = self._run_guarded_critic(
                "stage4b_critic_signoff",
                CRITIC_SIGNOFF_PROMPT.format(
                    prior_critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2),
                    verify_json=json.dumps(vrep, indent=2),
                ) + claim_scope_prompt,
                stage_label="stage4b",
                images=self._find_output_pngs(cal_only=False)[:4],
                budget=2.0,
                home_suffix="_signoff",
            )
            if so_mut:
                vrep = self._run_verify(stage="full")
            signoff_obj = (
                {"verdict": "ERROR", "summary": "Stage 4b sign-off critic mutated protected workspace artifacts.", "critical_issues": []}
                if so_mut
                else _parse_critic_verdict(so_res, "signoff")
            )
            (self.app_dir / "cross_model_signoff.json").write_text(json.dumps(signoff_obj, indent=2), encoding="utf-8")
            so_high = [
                it for it in (signoff_obj.get("critical_issues") or [])
                if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"
            ]
            if str(signoff_obj.get("verdict") or "").upper() == "REVISE" and so_high:
                self._call_builder(
                    "stage4b_sync_fix",
                    STAGE4B_SYNC_PROMPT.format(
                        signoff_json=json.dumps({"summary": signoff_obj.get("summary"), "critical_issues": so_high[:3]}, indent=2)
                    ),
                    resume=True,
                    budget=self._builder_cap(44.0, budget_scale, min_headroom=4.0),
                    session_id=s2_session,
                    effort="medium",
                )
                vrep = self._run_verify(stage="full")
                if not vrep.get("ok") and not self._can_publish_with_caveats(vrep):
                    self._call_builder(
                        "stage4b_post_sync_verify_fix",
                        STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2)),
                        resume=True,
                        budget=self._builder_cap(46.0, budget_scale, min_headroom=3.0),
                        session_id=s2_session,
                    )
                    vrep = self._run_verify(stage="full")
                if vrep.get("ok") or self._can_publish_with_caveats(vrep):
                    self._save_snapshot()
                elif self._restore_snapshot():
                    vrep = self._run_verify(stage="full")

        # Recheck every unresolved pre-policy HIGH, any resolved pre-policy HIGH whose cited artifact changed
        # post-unlock, plus all Stage 4a/4b HIGHs on the final artifacts.
        current_hashes = self._hash_locked_files(include_publication=True)
        pre_all = list(pre_review.get("findings") or [])
        resolved_pre: list[dict[str, Any]] = []
        unresolved_pre: list[dict[str, Any]] = []
        for item in pre_all:
            art = item.get("recheck_artifact") if isinstance(item.get("recheck_artifact"), dict) else None
            art_unchanged = bool(
                art
                and isinstance(art.get("path"), str)
                and isinstance(art.get("sha256"), str)
                and current_hashes.get(art["path"]) == art["sha256"]
            )
            if item.get("status") == "resolved" and art_unchanged:
                resolved_pre.append(item)
            else:
                unresolved_pre.append(item)
        findings = unresolved_pre + [
            finding
            for source, review in (*spec_objs.items(), ("signoff", signoff_obj))
            for finding in claim_review.high_findings(source, review)
        ]
        # Never hide an errored mandatory Stage 4a specialist behind another specialist's REVISE verdict.
        for skey, sobj in spec_objs.items():
            if str(sobj.get("verdict") or "").upper() == "ERROR":
                findings.append({
                    "review_id": f"stage4a_critic_{skey}:error",
                    "review_source": f"stage4a_critic_{skey}",
                    "severity": "HIGH",
                    "claim": f"Mandatory Stage 4a specialist critic '{skey}' unavailable (ERROR); final audit incomplete.",
                    "scope_known": False,
                    "decision_impact": "non_pivotal",
                    "root_cause": "review_unavailable",
                })
        review, vrep = self._recheck_findings(
            "stage4b_finding_recheck", "final model and policy", primary_claims, findings, vrep, stage="full",
        )
        if resolved_pre:
            review["findings"] = resolved_pre + list(review.get("findings") or [])
        review_json = json.dumps(review, indent=2)
        (self.log_dir / "claim_review.json").write_text(review_json, encoding="utf-8")
        review_output = self.app_dir / "output" / "claim_review.json"
        if not review_output.parent.is_symlink():
            if review_output.is_symlink():
                review_output.unlink()
            review_output.write_text(review_json, encoding="utf-8")
        review_notice = claim_review.publication_notice(review) + self._seal_mgr.validation_notice(
            self._seal_mgr.load_ledger(),
        )

        critic_review_complete = bool(
            not any_error
            and str(crit_obj.get("verdict") or "").upper() != "ERROR"
            and str(signoff_obj.get("verdict") or "").upper() != "ERROR"
        )
        vrep, publication = self._publish(context, s2_session, vrep, review_notice, critic_review_complete)

        seal_led_final = self._seal_mgr.load_ledger()
        if self.cfg.enable_holdout_seal and seal_led_final.get("configured"):
            try:
                (self.log_dir / "holdout_seal_ledger.json").write_text(
                    json.dumps(seal_led_final, indent=2), encoding="utf-8"
                )
            except OSError:
                pass

        builder_cost, critic_cost, total_cost = compute_exact_total_cost(self.stages, self.cfg.builder)
        meta = {
            "version": __version__,
            "status": "completed",
            "resumed_from": self.cfg.resume_from,
            "last_checkpoint": self._last_checkpoint,
            "mode": self.cfg.mode,
            "seal_status": seal_led_final.get("seal_status", "not_configured"),
            "holdout_looks": int(seal_led_final.get("holdout_looks", 0)),
            "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": dict(self._stage125_summary),
            "publication_status": self._publication_status,
            **calibration.consortium,
            "launcher": self.cfg.launcher,
            "compute": context.comp_st,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "critic_fallback_model": self.cfg.critic_fallback_model,
            "idle_timeout_s": self.cfg.idle_timeout_s,
            "run_deadline_s": self.cfg.run_deadline_s,
            "total_seconds": round(time.monotonic() - context.t_start, 1),
            "builder_cost_usd": builder_cost,
            "critic_cost_usd": critic_cost,
            "total_cost_usd": total_cost,
            "prior_attempt_cost_usd": round(self._prior_attempt_cost_usd, 4),
            "prior_attempt_stages": list(self._prior_attempt_stages),
            "cumulative_cost_including_prior_attempts_usd": round(total_cost + self._prior_attempt_cost_usd, 4),
            "policy_gate_reason": gate_reason,
            "total_input_tokens": sum(int(s.get("input_tokens") or 0) for s in self.stages),
            "total_cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in self.stages),
            "total_output_tokens": sum(int(s.get("output_tokens") or 0) for s in self.stages),
            "cal_verify_ok": bool(calibration.verification.get("ok")),
            "cal_stop_reason": calibration.stop_reason,
            "cal_visual_verdict": calibration.visual_verdict,
            "cal_mech_verdict": calibration.mechanistic_verdict,
            "cal_pre_policy_n_high": calibration.n_high,
            "pre_policy_claim_review": pre_review,
            "pre_policy_review_cost_usd": calibration.review_cost_usd,
            "verify_ok": bool(vrep.get("ok")),
            "verify_stop_reason": verify_stop_reason,
            "verify_hard_failures": vrep.get("hard_failures") or [],
            "verify_metrics": vrep.get("metrics") or {},
            "critic_verdict": crit_obj.get("verdict"),
            "critic_review_complete": critic_review_complete,
            "critic_mutations": list(self._critic_mutations),
            "critic_n_high": len(high_issues),
            "critic_n_med_chart": len(med_chart_issues),
            "critic_specialists": crit_obj.get("specialist_verdicts"),
            "signoff_verdict": signoff_obj.get("verdict"),
            "signoff_n_high": len(signoff_obj.get("critical_issues") or []),
            "claim_review": review,
            "repair_progress_log": list(self._repair_progress_log),
            **publication,
            "stages": self.stages,
        }
        self._write_meta_atomic(meta)
        self._final_meta_written = True
        return meta


    def _write_blocked_diagnostic_report(
        self, context: _RunContext, calibration: _CalibrationState, gate_reason: str,
    ) -> tuple[bool, int, list[str]]:
        """Write a strictly read-only Blocked Diagnostic & Abstention Report when pre-policy calibration fails.

        Keeps the holdout physically sealed (`holdout_looks=0`) and SHA-256 locks all model/calibration/contract
        artifacts so the diagnostic writer can ONLY produce abstention deliverables in `output/`.
        """
        rem = self._remaining_run_s()
        if rem is not None and rem < 120:
            return False, 0, []
        allowed_outputs = {
            "output/report.md",
            "output/publication_brief.md",
            "output/bibliography.json",
            "output/answer.json",
            "output/claim_provenance.json",
        }
        diag_snap = self.state_dir / "blocked_diag_snapshot"
        self._save_snapshot(target_dir=diag_snap)
        pre_hashes = {
            k: v for k, v in self._hash_locked_files().items() if k not in allowed_outputs
        }
        seal_led = self._seal_mgr.load_ledger()
        seal_status = str(seal_led.get("seal_status") or "not_configured")
        holdout_looks = int(seal_led.get("holdout_looks") or 0)
        review_notice = claim_review.publication_notice(calibration.review) + self._seal_mgr.validation_notice(
            seal_led,
        )
        v_summary = {
            "ok": bool(calibration.verification.get("ok")),
            "hard_failures": (calibration.verification.get("hard_failures") or [])[:20],
            "warnings": (calibration.verification.get("warnings") or [])[:20],
            "pivotal_target_results": (calibration.verification.get("metrics") or {}).get("pivotal_target_results") or [],
        }
        prompt = STAGE5_BLOCKED_DIAGNOSTIC_PROMPT.format(
            gate_reason=gate_reason,
            seal_status=seal_status,
            holdout_looks=holdout_looks,
            verify_json=json.dumps(v_summary, indent=2),
            review_notice=review_notice or "(No additional specialist notice.)",
        )
        self._call_builder(
            "stage5_blocked_diagnostic_report",
            prompt,
            resume=True,
            budget=self._builder_cap(32.0, context.budget_scale, min_headroom=3.0),
            session_id=calibration.session,
            effort="medium",
        )
        post_hashes = {
            k: v for k, v in self._hash_locked_files().items() if k not in allowed_outputs
        }
        mutated = sorted(
            k for k in set(pre_hashes) | set(post_hashes) if pre_hashes.get(k) != post_hashes.get(k)
        )
        pub_p = self.app_dir / "output" / "publication_brief.md"
        rep_p = self.app_dir / "output" / "report.md"
        ans_p = self.app_dir / "output" / "answer.json"
        if mutated:
            self._restore_snapshot(source_dir=diag_snap, exact=True)
            for p in (pub_p, rep_p):
                if p.is_file() and not p.is_symlink():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            return False, 0, mutated

        seal_note = (
            "the holdout remains physically sealed (`seal_status=sealed`, `holdout_looks=0`)"
            if seal_status == "sealed" and holdout_looks == 0
            else f"authoritative holdout ledger state is `seal_status={seal_status}`, `holdout_looks={holdout_looks}`"
        )
        banner = (
            f"# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)\n\n"
            f"> **Host Gate Verdict:** `status=blocked_calibration` (`policy_gate_reason={gate_reason}`). "
            f"Stage 2b policy counterfactuals were withheld; {seal_note}.\n\n"
        )
        for doc_p in (pub_p, rep_p):
            if doc_p.is_file() and not doc_p.is_symlink() and not doc_p.parent.is_symlink():
                try:
                    body = doc_p.read_text(encoding="utf-8", errors="replace")
                    prefix = ""
                    if "STATUS: BLOCKED" not in body[:300].upper():
                        prefix += banner
                    if review_notice and review_notice.strip() not in body:
                        prefix += review_notice
                    if prefix:
                        doc_p.write_text(prefix + body, encoding="utf-8")
                except OSError:
                    pass
        if ans_p.is_file() and not ans_p.is_symlink() and not ans_p.parent.is_symlink():
            try:
                ans_obj = json.loads(ans_p.read_text(encoding="utf-8"))
                if isinstance(ans_obj, dict):
                    ans_obj["decision_readiness"] = "blocked_calibration"
                    ans_obj["policy_gate_reason"] = gate_reason
                    ans_obj["policy_recommendation"] = None
                    ans_obj["seal_status"] = seal_status
                    ans_obj["holdout_looks"] = holdout_looks
                    ans_p.write_text(json.dumps(ans_obj, indent=2), encoding="utf-8")
            except Exception:
                pass
        pub_bytes = int(pub_p.stat().st_size) if pub_p.is_file() and not pub_p.is_symlink() else 0
        diag_ok = pub_bytes > 500 or (rep_p.is_file() and not rep_p.is_symlink() and rep_p.stat().st_size > 500)
        return diag_ok, pub_bytes, []

    def _publish(
        self, context: _RunContext, s2_session: str, vrep: dict[str, Any],
        review_notice: str, critic_review_complete: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Stage 5: Strictly Read-Only Human Publication Layer (IMRaD brief + full SHA-256 lock).
        pub_brief_ok = False
        pub_brief_bytes = 0
        mutated_files: list[str] = []
        pub_honesty_issues: list[str] = []
        stage5_rejected_mutated = False
        docx_info: dict[str, int] | None = None
        can_publish = bool(vrep.get("ok") or self._can_publish_with_caveats(vrep))
        handoff.write_handoff(self.app_dir, verification=vrep, publication="pending")
        if can_publish and (critic_review_complete or self.cfg.allow_unreviewed_publish):
            # Export authoritative holdout_seal_audit.json strictly BEFORE Stage 5 SHA-256 lock!
            if self.cfg.enable_holdout_seal and self._seal_mgr.load_ledger().get("configured"):
                self._seal_mgr.export_audit_json()
            self._save_snapshot()
            pre_hashes = self._hash_locked_files()
            s5_prompt = STAGE5_PUBLISH_PROMPT + (DEEP_STAGE5_ADDENDUM if context.is_deep else "")
            if review_notice:
                s5_prompt += (
                    "\nThe following findings remain unresolved. Carry them into the credibility scope and "
                    "qualify affected conclusions throughout. Keep other conclusions that have their own evidence.\n\n"
                    + review_notice
                )
            if not vrep.get("ok"):
                caveats_txt = "\n".join(f"- {hf}" for hf in (vrep.get("hard_failures") or [])[:10])
                s5_prompt += (
                    "\n\n## Mandatory Unresolved Verification Caveats (Disclose Prominently in Credibility Scope)\n"
                    "The locked model passed clean-room reproduction, numeric invariants, and convergence checks, "
                    "but retained the following unresolved calibration/fit warnings that MUST be disclosed transparently "
                    "in your Credibility Scope and Section 3 Credibility Gate Box:\n"
                    f"{caveats_txt}\n"
                )
            self._call_builder(
                "stage5_publish_imrad",
                s5_prompt,
                resume=True,
                budget=self._builder_cap(49.0, context.budget_scale, min_headroom=4.0),
                session_id=s2_session,
            )
            post_hashes = self._hash_locked_files()
            mutated_files = sorted(k for k in set(pre_hashes) | set(post_hashes) if pre_hashes.get(k) != post_hashes.get(k))
            pub_p = self.app_dir / "output" / "publication_brief.md"
            if mutated_files:
                # P0-4 Fix: Restore full verified snapshot, reject tainted brief, and re-verify integrity!
                self._restore_snapshot()
                if pub_p.is_file():
                    try:
                        pub_p.unlink()
                    except OSError:
                        pass
                stage5_rejected_mutated = True
                vrep = self._run_verify(stage="full")
            elif pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                pub_honesty_issues = verifier.check_publication_brief_honesty(self.app_dir)
                if pub_honesty_issues and (self._remaining_run_s() is None or self._remaining_run_s() > 120):
                    # One SHA-256-locked prose-only correction pass if newly generated brief contradicts holdout audit.
                    self._call_builder(
                        "stage5_publish_honesty_fix",
                        "Edit ONLY `output/publication_brief.md` (do NOT touch any model/ or other output/ files!) to fix "
                        "the following holdout-audit contradiction(s) so the brief accurately reflects `output/holdout_seal_audit.json`:\n"
                        + "\n".join(f"- {iss}" for iss in pub_honesty_issues),
                        resume=True,
                        budget=self._builder_cap(50.0, context.budget_scale, min_headroom=2.0),
                        session_id=s2_session,
                        effort="medium",
                    )
                    post_fix_hashes = self._hash_locked_files()
                    fix_mut = sorted(k for k in set(pre_hashes) | set(post_fix_hashes) if pre_hashes.get(k) != post_fix_hashes.get(k))
                    if fix_mut:
                        mutated_files = fix_mut
                        self._restore_snapshot()
                        try:
                            pub_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        stage5_rejected_mutated = True
                        vrep = self._run_verify(stage="full")
                        pub_honesty_issues = []
                    else:
                        if pub_p.is_symlink() or pub_p.parent.is_symlink():
                            pub_honesty_issues = ["output/publication_brief.md became a symlink after honesty fix"]
                        else:
                            pub_honesty_issues = verifier.check_publication_brief_honesty(self.app_dir)
                if not stage5_rejected_mutated and pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                    pub_brief_bytes = int(pub_p.stat().st_size)
                    pub_brief_ok = pub_brief_bytes > 4000 and not pub_honesty_issues
                    if pub_brief_ok and review_notice:
                        brief = pub_p.read_text(encoding="utf-8")
                        if not brief.startswith(review_notice):
                            pub_brief_bytes = pub_p.write_bytes((review_notice + brief).encode("utf-8"))
        if pub_brief_ok:
            self._publication_status = "published_with_caveats" if review_notice or not vrep.get("ok") else "published"
        elif stage5_rejected_mutated:
            self._publication_status = "rejected_mutated_files"
        else:
            self._publication_status = "skipped_or_blocked"

        handoff.write_handoff(self.app_dir, verification=vrep, publication=self._publication_status)
        export_status = "not_requested"
        if self.cfg.export_docx:
            export_status = "no_accepted_brief"
            if pub_brief_ok:
                try:
                    docx_info = handoff.export_docx(self.app_dir)
                    export_status = "exported"
                except Exception as exc:
                    export_status = "retryable_error"
                    print(f"[v3] Word export failed: {exc}", flush=True)

        return vrep, {
            "stage5_pub_brief_ok": pub_brief_ok,
            "stage5_pub_brief_bytes": pub_brief_bytes,
            "stage5_mutated_files": mutated_files,
            "stage5_pub_honesty_issues": pub_honesty_issues,
            "stage5_rejected_mutated": stage5_rejected_mutated,
            "stage5_docx": docx_info,
            "docx_export_status": export_status,
            "benchmark_grade": "external",
            "modeling_handoff": handoff.HANDOFF,
        }
