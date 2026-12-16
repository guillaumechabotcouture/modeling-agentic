"""Workspace snapshots, SHA-256 locks, study ledger, cost/progress scoring, and JSON critique helpers."""
from __future__ import annotations

import csv, json, math, os, re, shutil, statistics, tempfile
from pathlib import Path
from typing import Any

from v3 import handoff, verifier

_CRITICAL_TECHNICAL_HARD_CODES = frozenset({
    "CONV_RHAT", "CONV_ESS", "CONV_PARETO_K", "NUM_STEP_HALVING",
    "COUPLING_FAIL", "REPRO_FAIL", "DELIVERABLE_MISSING", "HOLDOUT_LOOKS_MISMATCH",
    "CALIBRATION_STATUS_FAILED", "INVALID_STACKING_METADATA", "STACKING_COLLAPSE",
    "TAIL_EXPLOSION", "SOLVER_NON_CONSERVATION", "NEGATIVE_TRAIN_R2",
    "INTERVENTION_CONTRACT_INVALID",
})


def _is_verdict_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj)


def _copy_tree_safe(src: Path, dst: Path, *, dirs_exist_ok: bool = False) -> None:
    shutil.copytree(src, dst, symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks, dirs_exist_ok=dirs_exist_ok)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the best matching verdict JSON object from raw LLM text."""
    if not text:
        return None
    text = text.strip()
    fenced: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if _is_verdict_dict(obj):
                fenced.append(obj)
        except ValueError:
            pass
    if fenced:
        return fenced[-1]
    tail, dec, hits, pos = text[-16384:], json.JSONDecoder(), [], 0
    while (idx := tail.find("{", pos)) != -1:
        try:
            obj, end = dec.raw_decode(tail, idx)
            if _is_verdict_dict(obj):
                hits.append(obj)
            pos = max(idx + 1, end)
        except ValueError:
            pos = idx + 1
    if hits:
        return hits[-1]
    try:
        obj = json.loads(text)
        return obj if _is_verdict_dict(obj) else None
    except ValueError:
        return None


def _parse_critic_verdict(res: dict[str, Any], label: str) -> dict[str, Any]:
    """Fail-closed critic verdict parser: crashed, timed-out, or unparseable output returns ERROR."""
    if res.get("timed_out") or int(res.get("rc") or 0) != 0:
        return {"verdict": "ERROR", "summary": f"{label} critic failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})", "critical_issues": []}
    obj = extract_json_object(res.get("final_text") or "")
    if obj is None or str(obj.get("verdict") or "").upper() not in ("PASS", "REVISE"):
        return {"verdict": "ERROR", "summary": f"{label} critic returned non-JSON or missing PASS/REVISE verdict", "critical_issues": []}
    return obj


def _to_float_safe(x: Any) -> float | None:
    if isinstance(x, bool) or type(x).__name__ == "bool_":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _read_json_safe(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def write_study_ledger(app_dir: Path, out_path: Path) -> Path:
    """Deterministically compile a prose-free structured audit ledger for Stage 4a specialists."""
    out = app_dir / "output"
    ledger: dict[str, Any] = {
        "files_model": sorted(p.name for p in (app_dir / "model").glob("*.py")) if (app_dir / "model").is_dir() else [],
        "files_figures": sorted(p.name for p in out.glob("*.png")) if out.is_dir() else [],
    }
    dc = app_dir / "decision_contract.yaml"
    if dc.is_file() and not dc.is_symlink():
        ledger["decision_contract_yaml"] = dc.read_text(encoding="utf-8")[:6000]
    ic = app_dir / "intervention_contract.yaml"
    if ic.is_file() and not ic.is_symlink():
        ledger["intervention_contract_yaml"] = ic.read_text(encoding="utf-8")[:6000]
    for fn, key, cap in (("answer.json", "answer", 8000), ("calibration.json", "calibration", 10000), ("sensitivity.json", "sensitivity", 8000)):
        if (p := out / fn).is_file():
            raw = p.read_text(encoding="utf-8", errors="replace")
            try:
                obj = json.loads(raw)
                s = json.dumps(obj, indent=1)
                ledger[key] = obj if len(s) <= cap else s[:cap] + "... [truncated]"
            except Exception:
                ledger[key] = raw[:cap]

    if (cfp := out / "calibration_fit.csv").is_file():
        by_ss: dict[str, list[dict[str, Any]]] = {}
        with cfp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sp, mt, st = (row.get("split") or "unknown").strip().lower(), (row.get("metric") or "").strip(), (row.get("stratum") or "").strip()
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
            ov, mv = [o for o, _ in pairs], [m for _, m in pairs]
            s_obs = sum(abs(o) for o in ov)
            rel = [(m - o) / abs(o) for o, m in pairs if abs(o) > 1e-12]
            ratios = [h / l for l, h in zip(lo, hi) if l is not None and h is not None and l > 0]
            ci_t = [(o, l, h) for o, l, h in zip(obs, lo, hi) if o is not None and l is not None and h is not None]
            entry: dict[str, Any] = {
                "n": len(pairs),
                "wape": round(sum(abs(m - o) for o, m in pairs) / s_obs, 4) if s_obs > 0 else None,
                "bias": round(sum(rel) / len(rel), 4) if rel else None,
                "ci_cov": f"{sum(1 for o, l, h in ci_t if l <= o <= h)}/{len(ci_t)}" if ci_t else None,
                "median_pi_ratio": round(statistics.median(ratios), 2) if ratios else None,
            }
            if len(pairs) >= 3:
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
    high_issues, med_issues, seen = [], [], set()
    for skey, cap_h in caps_high:
        added_h = 0
        for it in (spec_objs.get(skey, {}).get("critical_issues") or []):
            if not isinstance(it, dict):
                continue
            raw_claim = next((it.get(k) for k in ("claim", "issue", "description", "summary", "title") if it.get(k)), None) or json.dumps(it, sort_keys=True)
            sig = re.sub(r"\W+", " ", str(raw_claim).lower()).strip()[:60]
            if not sig or sig in seen:
                continue
            sev = str(it.get("severity") or "HIGH").upper()
            entry = {**it, "specialist": skey, "claim": it.get("claim") or str(raw_claim)[:240]}
            if sev == "HIGH" and added_h < cap_h and len(high_issues) < max_total_high:
                seen.add(sig)
                high_issues.append(entry)
                added_h += 1
            elif sev == "MEDIUM" and len(med_issues) < max_total_med:
                seen.add(sig)
                med_issues.append(entry)
    return high_issues, med_issues


def _infer_stage_role(stage: dict[str, Any]) -> str:
    st_name = str(stage.get("stage", ""))
    inferred = "critic" if (("critic" in st_name or "autopsy" in st_name) and "repair" not in st_name) else "builder"
    role = str(stage.get("role") or inferred)
    return role if role in ("builder", "critic") else "builder"


def compute_exact_total_cost(stages: list[dict[str, Any]], builder_provider: str) -> tuple[float, float, float]:
    """Non-double-counted, multi-session-aware cost accounting (legacy and session-tagged)."""
    if not any("session_id" in s or "role" in s for s in stages):
        b_costs = [float(s.get("cost_usd") or 0.0) for s in stages if _infer_stage_role(s) == "builder"]
        b_cost = max(b_costs, default=0.0) if builder_provider == "claude" else sum(b_costs)
        c_cost = sum(float(s.get("cost_usd") or 0.0) for s in stages if _infer_stage_role(s) == "critic")
        return round(b_cost, 4), round(c_cost, 4), round(b_cost + c_cost, 4)

    reported_max: dict[tuple[str, str], float] = {}
    est_tail: dict[tuple[str, str], float] = {}
    inc_sum = {"builder": 0.0, "critic": 0.0}
    for s in stages:
        role, cost = _infer_stage_role(s), float(s.get("cost_usd") or 0.0)
        if s.get("cumulative_session") and s.get("session_id"):
            key = (role, str(s["session_id"]))
            if s.get("cost_estimated"):
                est_tail[key] = est_tail.get(key, 0.0) + cost
            else:
                reported_max[key], est_tail[key] = max(reported_max.get(key, 0.0), cost), 0.0
        else:
            inc_sum[role] += cost
    keys = set(reported_max) | set(est_tail)
    b_cost = inc_sum["builder"] + sum(reported_max.get(k, 0.0) + est_tail.get(k, 0.0) for k in keys if k[0] == "builder")
    c_cost = inc_sum["critic"] + sum(reported_max.get(k, 0.0) + est_tail.get(k, 0.0) for k in keys if k[0] == "critic")
    return round(b_cost, 4), round(c_cost, 4), round(b_cost + c_cost, 4)


def evaluate_repair_progress(
    prev_best: dict[str, Any],
    curr: dict[str, Any],
    *,
    rel_tol: float = 0.05,
    prev_hard_codes: list[str] | tuple[str, ...] | None = None,
    curr_hard_codes: list[str] | tuple[str, ...] | None = None,
    allow_structural_wape_tradeoff: bool = False,
) -> tuple[str, str]:
    """Progress-based stopping & diminishing-returns decision rule (`stop_done`, `continue_improved`, `rollback_stop`, `stop_diminishing`)."""
    if curr.get("ok") and int(curr.get("n_high") or 0) == 0:
        return "stop_done", "verified_ok"

    p_hard, c_hard = int(prev_best.get("n_hard") or 0), int(curr.get("n_hard") or 0)
    p_w, c_w = _to_float_safe(prev_best.get("primary_wape")), _to_float_safe(curr.get("primary_wape"))
    if c_hard > p_hard:
        if (
            allow_structural_wape_tradeoff and c_hard == p_hard + 1
            and p_w is not None and c_w is not None and p_w > 1e-6 and ((p_w - c_w) / p_w) >= 0.30
            and prev_hard_codes is not None and curr_hard_codes is not None
        ):
            prev_set, curr_set = set(prev_hard_codes), set(curr_hard_codes)
            cleared_rolling = bool({"FIT_ROLLING_WAPE", "FIT_ROLLING_COLLAPSE"} & (prev_set - curr_set))
            if cleared_rolling and not ((curr_set - prev_set) & _CRITICAL_TECHNICAL_HARD_CODES):
                return "continue_improved", f"structural_wape_breakthrough:{(p_w - c_w) / p_w:.1%}"
        return "rollback_stop", f"regressed_hard_failures:{p_hard}->{c_hard}"
    if c_hard < p_hard:
        return "continue_improved", f"cleared_hard_failures:{p_hard}->{c_hard}"

    p_high, c_high = int(prev_best.get("n_high") or 0), int(curr.get("n_high") or 0)
    if c_high > p_high:
        return "rollback_stop", f"regressed_high_critiques:{p_high}->{c_high}"
    if c_high < p_high:
        return "continue_improved", f"resolved_high_critiques:{p_high}->{c_high}"

    p_b, c_b = _to_float_safe(prev_best.get("bench_pass_frac")), _to_float_safe(curr.get("bench_pass_frac"))
    if p_b is not None and c_b is not None:
        if c_b - p_b >= 0.05:
            return "continue_improved", f"benchmarks_improved:{p_b:.2f}->{c_b:.2f}"
        if p_b - c_b >= 0.05:
            return "rollback_stop", f"benchmarks_regressed:{p_b:.2f}->{c_b:.2f}"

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
    """shutil.copytree ignore filter skipping symlinks (including dangling ones)."""
    return [n for n in names if os.path.islink(os.path.join(src, n))]


def _rmtree_safe(path: Path) -> None:
    """Remove `path`, restoring owner write bits on PermissionError for read-only directories."""
    def _on_err(func: Any, p: str, _exc: Any) -> None:
        try:
            os.chmod(os.path.dirname(p), 0o700)
            os.chmod(p, 0o700 if os.path.isdir(p) else 0o600)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_on_err)


def score_workspace_state(app_dir: Path, vrep: dict[str, Any], *, n_high_critiques: int = 0) -> dict[str, Any]:
    """Compute deterministic lexicographic progress score for diminishing-returns stopping & rollback."""
    met = vrep.get("metrics") if isinstance(vrep.get("metrics"), dict) else {}
    primary_wape = next((v for k in ("rolling_origin_wape", "free_run_wape", "train_wape") if (v := _to_float_safe(met.get(k))) is not None), None)
    if primary_wape is None and (fit_p := app_dir / "output" / "calibration_fit.csv").is_file():
        pairs: list[tuple[float, float]] = []
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    sp = (r.get("split") or "").strip().lower()
                    if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                        continue
                    obs, mod = _to_float_safe(r.get("observed")), _to_float_safe(r.get("modeled") if "modeled" in r else r.get("predicted"))
                    if obs is not None and mod is not None:
                        pairs.append((obs, mod))
        except OSError:
            pass
        if pairs and (den := sum(abs(o) for o, _ in pairs)) > 1e-12:
            primary_wape = round(sum(abs(m - o) for o, m in pairs) / den, 4)

    cdoc = _read_json_safe(app_dir / "output" / "calibration.json")
    brep = cdoc.get("benchmark_replay") if isinstance(cdoc, dict) else None
    items = (
        [x for x in brep if isinstance(x, dict)] if isinstance(brep, list)
        else [x for v in brep.values() if isinstance(v, list) for x in v if isinstance(x, dict)] if isinstance(brep, dict)
        else []
    )
    bench_frac = round(sum(1 for x in items if x.get("passed") is True) / len(items), 4) if items else None

    headline_strategy = ""
    if isinstance(adoc := _read_json_safe(app_dir / "output" / "answer.json"), dict):
        dec = adoc.get("decisions") if isinstance(adoc.get("decisions"), dict) else {}
        headline_strategy = str(adoc.get("recommended_strategy") or dec.get("primary_recommendation") or adoc.get("optimal_strategy") or "").strip()[:120]

    return {
        "ok": bool(vrep.get("ok")), "n_hard": len(vrep.get("hard_failures") or []),
        "n_high": int(n_high_critiques), "bench_pass_frac": bench_frac,
        "primary_wape": primary_wape, "headline_strategy": headline_strategy,
    }


def save_workspace_snapshot(app_dir: Path, target_dir: Path, *, checkpoint: dict[str, Any] | None = None) -> None:
    """Atomically snapshot model/, output/, data_collected/, decision_contract.yaml, and intervention_contract.yaml (symlink-safe)."""
    dst_snap = target_dir.resolve()
    dst_snap.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="v3_snap_tmp_", dir=str(dst_snap.parent)))
    try:
        for sub in ("model", "output", "data_collected"):
            if (src := app_dir / sub).is_dir() and not src.is_symlink():
                _copy_tree_safe(src, staging / sub)
        for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
            if (cf := app_dir / c_name).is_file() and not cf.is_symlink():
                shutil.copy2(cf, staging / c_name)
        if checkpoint is not None:
            checkpoint["files"] = handoff.artifact_hashes(staging, include_brief=True)
            (staging / "checkpoint.json").write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
        old_snap = dst_snap.with_name(dst_snap.name + ".old")
        if old_snap.exists():
            _rmtree_safe(old_snap)
        if dst_snap.exists():
            dst_snap.rename(old_snap)
        staging.rename(dst_snap)
        if old_snap.exists():
            _rmtree_safe(old_snap)
    except Exception:
        _rmtree_safe(staging)
        raise


def restore_workspace_snapshot(app_dir: Path, source_dir: Path, *, exact: bool = False, seal_mgr: Any = None) -> bool:
    """Restore a workspace snapshot cleanly while preserving HoldoutSealManager invariants."""
    src_snap = source_dir.resolve()
    if not src_snap.is_dir():
        return False
    for sub in ("model", "output", "data_collected"):
        src, dst = src_snap / sub, app_dir / sub
        if src.is_dir() or exact:
            if dst.is_symlink():
                dst.unlink()
            elif dst.exists():
                _rmtree_safe(dst)
            if src.is_dir():
                _copy_tree_safe(src, dst, dirs_exist_ok=True)
            else:
                dst.mkdir(exist_ok=True)
    for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
        if (cf := src_snap / c_name).is_file() and not cf.is_symlink():
            dst_cf = app_dir / c_name
            if dst_cf.is_symlink():
                dst_cf.unlink()
            shutil.copy2(cf, dst_cf)
        elif exact:
            (app_dir / c_name).unlink(missing_ok=True)
    if seal_mgr is not None:
        seal_mgr.enforce_seal_state()
    return True
