"""Workspace snapshots, SHA-256 locks, study ledger, cost/progress scoring, and JSON critique helpers for v3."""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import statistics
import tempfile
from pathlib import Path
from typing import Any

from v3 import handoff, verifier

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


_CRITICAL_TECHNICAL_HARD_CODES = frozenset({
    "CONV_RHAT",
    "CONV_ESS",
    "CONV_PARETO_K",
    "NUM_STEP_HALVING",
    "COUPLING_FAIL",
    "REPRO_FAIL",
    "DELIVERABLE_MISSING",
    "HOLDOUT_LOOKS_MISMATCH",
    "CALIBRATION_STATUS_FAILED",
    "INVALID_STACKING_METADATA",
    "STACKING_COLLAPSE",
})


def evaluate_repair_progress(
    prev_best: dict[str, Any],
    curr: dict[str, Any],
    *,
    rel_tol: float = 0.05,
    prev_hard_codes: list[str] | tuple[str, ...] | None = None,
    curr_hard_codes: list[str] | tuple[str, ...] | None = None,
    allow_structural_wape_tradeoff: bool = False,
) -> tuple[str, str]:
    """Progress-based stopping & diminishing-returns decision rule for repair loops.

    Returns `(action, reason)` where `action` is one of:
      - `"stop_done"`        : logically complete (`ok=True` and `n_high==0`)
      - `"continue_improved"`: meaningful progress (cleared hard failure / HIGH critique, improved
                               benchmarks >=5%, cut primary WAPE >= rel_tol, shifted policy ranking,
                               or during a structural rebuild cleared rolling-fit failure with >=30% WAPE
                               reduction and zero new technical/convergence regressions)
      - `"rollback_stop"`    : regressed on hard failures, benchmarks, or WAPE -> restore best snapshot & stop
      - `"stop_diminishing"` : marginal or zero improvement (< rel_tol) -> stop instead of churning
    """
    if curr.get("ok") and int(curr.get("n_high") or 0) == 0:
        return "stop_done", "verified_ok"

    p_hard = int(prev_best.get("n_hard") or 0)
    c_hard = int(curr.get("n_hard") or 0)
    p_w = _to_float_safe(prev_best.get("primary_wape"))
    c_w = _to_float_safe(curr.get("primary_wape"))
    if c_hard > p_hard:
        if (
            allow_structural_wape_tradeoff
            and c_hard == p_hard + 1
            and p_w is not None
            and c_w is not None
            and p_w > 1e-6
            and ((p_w - c_w) / p_w) >= 0.30
            and prev_hard_codes is not None
            and curr_hard_codes is not None
        ):
            prev_set = set(prev_hard_codes)
            curr_set = set(curr_hard_codes)
            new_codes = curr_set - prev_set
            cleared_rolling = bool({"FIT_ROLLING_WAPE", "FIT_ROLLING_COLLAPSE"} & (prev_set - curr_set))
            if cleared_rolling and not (new_codes & _CRITICAL_TECHNICAL_HARD_CODES):
                rel_gain = (p_w - c_w) / p_w
                return "continue_improved", f"structural_wape_breakthrough:{rel_gain:.1%}"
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


def _make_tree_writable(root: Path) -> None:
    """Restore owner write bits on regular files under `root` before snapshot deletion or replacement."""
    if not root.exists() or root.is_symlink():
        return
    if root.is_file():
        try:
            os.chmod(root, 0o644)
        except OSError:
            pass
        return
    for p in root.rglob("*"):
        if p.is_symlink():
            continue
        try:
            if p.is_dir():
                os.chmod(p, p.stat().st_mode | 0o700)
            elif p.is_file():
                os.chmod(p, p.stat().st_mode | 0o200)
        except OSError:
            pass


def score_workspace_state(
    app_dir: Path, vrep: dict[str, Any], *, n_high_critiques: int = 0,
) -> dict[str, Any]:
    """Compute deterministic lexicographic progress score for diminishing-returns stopping & rollback."""
    met = vrep.get("metrics") if isinstance(vrep.get("metrics"), dict) else {}
    primary_wape: float | None = None
    for k in ("rolling_origin_wape", "free_run_wape", "train_wape"):
        v = _to_float_safe(met.get(k))
        if v is not None:
            primary_wape = v
            break
    if primary_wape is None:
        fit_p = app_dir / "output" / "calibration_fit.csv"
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
    cal_p = app_dir / "output" / "calibration.json"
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
    ans_p = app_dir / "output" / "answer.json"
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


def save_workspace_snapshot(
    app_dir: Path, target_dir: Path, *, checkpoint: dict[str, Any] | None = None,
) -> None:
    """Atomically snapshot model/, output/, data_collected/, and decision_contract.yaml (symlink-safe)."""
    dst_snap = target_dir.resolve()
    dst_snap.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="v3_snap_tmp_", dir=str(dst_snap.parent)))
    try:
        for sub in ("model", "output", "data_collected"):
            src = app_dir / sub
            if src.is_dir() and not src.is_symlink():
                shutil.copytree(
                    src,
                    staging / sub,
                    symlinks=False,
                    ignore_dangling_symlinks=True,
                    ignore=_ignore_symlinks,
                )
        dc = app_dir / "decision_contract.yaml"
        if dc.is_file() and not dc.is_symlink():
            shutil.copy2(dc, staging / "decision_contract.yaml")
        if checkpoint is not None:
            checkpoint["files"] = handoff.artifact_hashes(staging, include_brief=True)
            (staging / "checkpoint.json").write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
        old_snap = dst_snap.with_name(dst_snap.name + ".old")
        if old_snap.exists():
            _make_tree_writable(old_snap)
            shutil.rmtree(old_snap, ignore_errors=True)
        if dst_snap.exists():
            dst_snap.rename(old_snap)
        staging.rename(dst_snap)
        if old_snap.exists():
            _make_tree_writable(old_snap)
            shutil.rmtree(old_snap, ignore_errors=True)
    except Exception:
        _make_tree_writable(staging)
        shutil.rmtree(staging, ignore_errors=True)
        raise


def restore_workspace_snapshot(
    app_dir: Path, source_dir: Path, *, exact: bool = False, seal_mgr: Any = None,
) -> bool:
    src_snap = source_dir.resolve()
    if not src_snap.is_dir():
        return False
    for sub in ("model", "output", "data_collected"):
        src = src_snap / sub
        dst = app_dir / sub
        if src.is_dir() or exact:
            if dst.is_symlink():
                dst.unlink()
            elif dst.exists():
                _make_tree_writable(dst)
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
        dst_dc = app_dir / "decision_contract.yaml"
        if dst_dc.is_symlink():
            dst_dc.unlink()
        shutil.copy2(dc, dst_dc)
    elif exact:
        (app_dir / "decision_contract.yaml").unlink(missing_ok=True)
    # v3.5.2 Snapshot-Safe Seal Invariant: never let a rollback re-strip unlocked holdout data or erase audit history!
    if seal_mgr is not None:
        seal_mgr.enforce_seal_state()
    return True
