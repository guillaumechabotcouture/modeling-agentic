"""Stage 1.5 Pre-Code Physics Memo, Parallel Cross-Family Consortium Bake-Off, Upfront Lab, and Mechanism Autopsy."""
from __future__ import annotations

import ast
import atexit
import concurrent.futures
import csv
import datetime
import inspect
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from v3 import verifier
from v3.holdout_seal import hash_tree_recursive
from v3.prompts import (
    STAGE15_PHYSICS_CRITIQUE_PROMPT,
    STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE2A_AUTOPSY_LAB_PLAN_INSTRUCTION,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
    STAGE2A_LAB_SYNTHESIS_AUTOPSY_PROMPT,
    STAGE2A_LAB_WAVE1_AUTOPSY_PROMPT,
    STAGE2A_UPFRONT_LAB_PROMPT,
)
from v3.snapshots import _ignore_symlinks, _parse_critic_verdict, _rmtree_safe, _to_float_safe, compute_exact_total_cost

_ISO_DATE_RANGE_RE = re.compile(
    r"^\s*(\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?)\s*(?:\.\.|__|/|to|--|[–—]|_(?=\d{4}))\s*(\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?)\s*$",
    re.I,
)
_ISO_YMD_RE = re.compile(r"^\s*(\d{4})[-/](\d{1,2})[-/](\d{1,2})\s*$")
_ISO_YM_RE = re.compile(r"^\s*(\d{4})[-/](\d{1,2})\s*$")
_YEAR_MONTH_RANGE_RE = re.compile(r"^\s*(\d{4})[-_ ]?M?(\d{1,2})(?:\.\.|[-_/]M?)(\d{1,2})\s*$", re.I)
_YEAR_HALF_RE = re.compile(r"^\s*(\d{4})[-_ ]?H([12])\s*$", re.I)
_YEAR_QUARTER_RE = re.compile(r"^\s*(\d{4})[-_ ]?Q([1-4])\s*$", re.I)
_YEAR_WEEK_RE = re.compile(r"^\s*(\d{4})[-_ ]?W(\d{1,2})\s*$", re.I)
_YEAR_RANGE_4_RE = re.compile(r"^\s*(\d{4})\s*(?:\.\.|[-_/–—]+|\s+to\s+)\s*(\d{4})\s*$", re.I)
_YEAR_RANGE_SHORT_RE = re.compile(r"^\s*(\d{4})[-_/–—](\d{2})\s*$")

_TIME_VAR_RE = re.compile(r"^(?:year|years|yr|yrs|t|time|period|cal_year|sim_year|cur_year|current_year|y)$", re.I)
_RATE_TARGET_RE = re.compile(
    r"(?:beta|foi|rate|mult|scale|factor|shock|adj|reach|trans|contact|eff|kappa|rho|gamma|lambda|mod|haz|force)",
    re.I,
)
_DATA_STRONG_TOKENS = frozenset({
    "data", "table", "series", "forcing", "csv", "input",
    "schedule", "coverage", "campaign", "survey", "dictreader",
})
_DATA_SEGMENT_TOKENS = frozenset({"df"})
_DATA_STANDALONE_TOKENS = frozenset({"obs"})
_SEVERE_FAILURE_PREFIXES = (
    "step_halving_nonconvergence",
    "conservation_failure",
    "damping_masked",
    "probe_scoring_error",
)
_LAB_WALL_CAP_S = 1800.0
_LAB_SPEND_CAP_USD = 22.0
_LAB_PROBE_TIMEOUT_S = 720
_LAB_PROBE_BUDGET_USD = 5.50
_CONSORTIUM_TEAM_A_TIMEOUT_S = 720


def _safe_round(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, ndigits)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def _runner_failed(res: Any) -> bool:
    if not isinstance(res, dict):
        return True
    try:
        return int(res.get("rc") or 0) != 0
    except (TypeError, ValueError):
        return True


def _create_isolated_consortium_root(prefix: str = "v3_consortium_") -> Path:
    root = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
    os.chmod(root, 0o700)
    atexit.register(_rmtree_safe, root)
    return root


def _is_within_dir(path: Path, parent: Path) -> bool:
    try:
        p_res, par_res = path.resolve(), parent.resolve()
    except OSError:
        return False
    return p_res == par_res or par_res in p_res.parents


def _iter_model_py_files(model_d: Path) -> list[Path]:
    """Return sorted regular non-symlink `.py` files under `model_d` (recursively, skipping `__pycache__`)."""
    if not model_d.is_dir() or model_d.is_symlink():
        return []
    root_res = model_d.resolve()
    found: list[Path] = []
    for py_f in sorted(model_d.rglob("*.py")):
        if "__pycache__" in py_f.parts or py_f.is_symlink() or not py_f.is_file():
            continue
        try:
            rel = py_f.relative_to(model_d)
        except ValueError:
            continue
        cur = model_d
        has_sym_parent = False
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                has_sym_parent = True
                break
        if has_sym_parent:
            continue
        try:
            if root_res not in py_f.resolve().parents:
                continue
        except OSError:
            continue
        found.append(py_f)
    return found


def _copy_py_tree(src_model: Path, dst_model: Path) -> list[str]:
    copied: list[str] = []
    for py_f in _iter_model_py_files(src_model):
        rel = py_f.relative_to(src_model)
        dst = dst_model / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(py_f, dst)
        copied.append(rel.as_posix())
    return copied


def _archive_prototype_artifacts(work_dir: Path, arch_dst: Path, *, summary: dict[str, Any] | None = None) -> Path:
    """Archive `model/**/*.py`, prototype CSV/JSON/PNG outputs, and optional `summary.json` into `arch_dst`."""
    arch_dst.mkdir(parents=True, exist_ok=True)
    _copy_py_tree(work_dir / "model", arch_dst / "model")
    out_src = work_dir / "output"
    out_dst = arch_dst / "output"
    if out_src.is_dir() and not out_src.is_symlink():
        out_dst.mkdir(parents=True, exist_ok=True)
        for fn in ("prototype_fit.csv", "prototype_diagnostics.json", "fit_diagnostic.png"):
            src_f = out_src / fn
            if src_f.is_file() and not src_f.is_symlink():
                shutil.copy2(src_f, out_dst / fn)
        if summary and (png_s := summary.get("diagnostic_png")):
            png_p = Path(str(png_s))
            if png_p.is_file() and not png_p.is_symlink():
                if not (out_dst / png_p.name).exists():
                    shutil.copy2(png_p, out_dst / png_p.name)
                if not (out_dst / "fit_diagnostic.png").exists():
                    shutil.copy2(png_p, out_dst / "fit_diagnostic.png")
    if summary is not None:
        (arch_dst / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return arch_dst


def _verify_seal_integrity(
    orch: Any,
    baseline_data_hashes: dict[str, str] | None,
    *,
    phase: str,
) -> None:
    """Enforce pre-holdout seal state and assert `app_dir/data_collected/` was not mutated."""
    if not getattr(orch, "_seal_active", False):
        return
    data_dir = orch.app_dir / "data_collected"
    pre_hashes = hash_tree_recursive(data_dir)
    pre_mutated = baseline_data_hashes is not None and pre_hashes != baseline_data_hashes
    seal_mgr = getattr(orch, "_seal_mgr", None)
    led: dict[str, Any] = {}
    if seal_mgr is not None and hasattr(seal_mgr, "enforce_seal_state"):
        led = seal_mgr.enforce_seal_state() or {}
    elif seal_mgr is not None and hasattr(seal_mgr, "load_ledger"):
        led = seal_mgr.load_ledger() or {}
    post_hashes = hash_tree_recursive(data_dir)
    post_mutated = baseline_data_hashes is not None and post_hashes != baseline_data_hashes
    ledger_breach = bool(
        led
        and led.get("configured")
        and (not led.get("currently_sealed") or int(led.get("holdout_looks", 0)) > 0)
    )
    if pre_mutated or post_mutated or ledger_breach:
        changed = sorted(
            {
                k
                for k in (set(baseline_data_hashes or ()) | set(pre_hashes) | set(post_hashes))
                if (baseline_data_hashes or {}).get(k) != pre_hashes.get(k)
                or (baseline_data_hashes or {}).get(k) != post_hashes.get(k)
            }
        )
        msg = (
            f"Holdout seal integrity violation after {phase}: "
            f"data_collected_mutated={pre_mutated or post_mutated}, "
            f"ledger_breach={ledger_breach}, changed_files={changed[:10]}"
        )
        print(f"[v3] SECURITY/SEAL ALERT: {msg}", flush=True)
        if hasattr(orch, "_record_decision"):
            orch._record_decision(
                "seal_integrity",
                "ALERT_BREACH",
                reason=msg,
                inputs={"phase": phase},
                candidate={
                    "pre_mutated": pre_mutated,
                    "post_mutated": post_mutated,
                    "ledger_breach": ledger_breach,
                    "changed_files": changed[:20],
                },
            )
        raise RuntimeError(msg)


def _first_float(doc: dict[str, Any], *keys: str, nested_subkey: str | None = None) -> float | None:
    for k in keys:
        v = _to_float_safe(doc.get(k))
        if v is not None:
            return v
    if nested_subkey:
        sub = doc.get(nested_subkey)
        if isinstance(sub, dict):
            return _to_float_safe(sub.get("wape"))
    return None


def _first_float_or_dict_mean(doc: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        raw = doc.get(k)
        v = _to_float_safe(raw)
        if v is not None:
            return v
        if isinstance(raw, dict):
            vals = [fv for val in raw.values() if (fv := _to_float_safe(val)) is not None]
            if vals:
                return statistics.fmean(vals)
    return None


def _parse_single_iso_token(tok: str) -> float | None:
    m_ymd = _ISO_YMD_RE.match(tok)
    if m_ymd:
        y, mo, dy = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        if not (1800 <= y <= 2200):
            return None
        try:
            d = datetime.date(y, mo, dy)
        except ValueError:
            return None
        doy = d.timetuple().tm_yday
        days_in_yr = 366.0 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 365.0
        return round(y + (doy - 0.5) / days_in_yr, 6)
    m_ym = _ISO_YM_RE.match(tok)
    if m_ym:
        y, mo = int(m_ym.group(1)), int(m_ym.group(2))
        if 1800 <= y <= 2200 and 1 <= mo <= 12:
            return round(y + (mo - 0.5) / 12.0, 6)
    return None


def _parse_period_float(raw: Any) -> float | None:
    """Parse numeric periods, ISO dates (YYYY-MM / YYYY-MM-DD), sub-annual tokens, and sortable year ranges to float year."""
    if raw is None or isinstance(raw, bool):
        return None
    if not (isinstance(raw, str) and "_" in raw):
        direct = _to_float_safe(raw)
        if direct is not None:
            return direct
    s = str(raw).strip()
    if not s:
        return None

    m_dr = _ISO_DATE_RANGE_RE.match(s)
    if m_dr:
        p1, p2 = _parse_single_iso_token(m_dr.group(1)), _parse_single_iso_token(m_dr.group(2))
        if p1 is not None and p2 is not None:
            return round(0.5 * (p1 + p2), 6)

    single_iso = _parse_single_iso_token(s)
    if single_iso is not None:
        return single_iso

    m_yr4 = _YEAR_RANGE_4_RE.match(s)
    if m_yr4:
        y1, y2 = int(m_yr4.group(1)), int(m_yr4.group(2))
        if 1800 <= y1 <= y2 <= 2200:
            return round(0.5 * (y1 + y2), 6)

    m_mr = _YEAR_MONTH_RANGE_RE.match(s)
    if m_mr:
        y, m1, m2 = int(m_mr.group(1)), int(m_mr.group(2)), int(m_mr.group(3))
        if 1800 <= y <= 2200 and 1 <= m1 <= m2 <= 12:
            return round(y + (0.5 * (m1 + m2) - 0.5) / 12.0, 6)

    m_h = _YEAR_HALF_RE.match(s)
    if m_h:
        y, half = int(m_h.group(1)), int(m_h.group(2))
        if 1800 <= y <= 2200:
            return float(y) + (0.25 if half == 1 else 0.75)

    m_q = _YEAR_QUARTER_RE.match(s)
    if m_q:
        y, q = int(m_q.group(1)), int(m_q.group(2))
        if 1800 <= y <= 2200:
            return float(y) + (q - 0.5) / 4.0

    m_w = _YEAR_WEEK_RE.match(s)
    if m_w:
        y, wk = int(m_w.group(1)), int(m_w.group(2))
        if 1800 <= y <= 2200 and 1 <= wk <= 53:
            return round(y + (wk - 0.5) / 52.0, 6)

    m_sh = _YEAR_RANGE_SHORT_RE.match(s)
    if m_sh:
        y1, short2 = int(m_sh.group(1)), int(m_sh.group(2))
        if 1800 <= y1 <= 2199 and short2 > 12:
            y2 = (y1 // 100) * 100 + short2
            if y2 >= y1:
                return round(0.5 * (y1 + y2), 6)

    return None


def _extract_free_run_audit(rep: dict[str, Any]) -> dict[str, Any]:
    for cand in (
        rep.get("free_run_vs_filtered_audit"),
        rep.get("free_run_audit"),
        (rep.get("fit") or {}).get("free_run_audit") if isinstance(rep.get("fit"), dict) else None,
        (rep.get("library_checks") or {}).get("free_run_vs_filtered_audit") if isinstance(rep.get("library_checks"), dict) else None,
    ):
        if isinstance(cand, dict):
            return cand
    return {}


def _extract_filtering_used(rep: dict[str, Any]) -> bool | None:
    for cand in (
        rep.get("filtering_used"),
        rep.get("filtering"),
        (rep.get("model_fit") or {}).get("filtering") if isinstance(rep.get("model_fit"), dict) else None,
    ):
        if isinstance(cand, bool):
            return cand
    return None


def _extract_benchmark_summary(rep: dict[str, Any]) -> tuple[float | None, int, bool]:
    """Return `(benchmark_pass_rate, n_benchmarks_scored, count_known)` across reported_diagnostics schemas."""
    rate = _first_float(rep, "benchmark_pass_rate", "external_benchmark_pass_rate")
    if rate is not None and 1.0 < rate <= 100.0:
        rate = rate / 100.0
    explicit_n: int | None = None
    for nk in ("external_benchmark_n_scored", "n_benchmarks_scored", "benchmarks_total", "n_benchmarks"):
        v = _to_float_safe(rep.get(nk))
        if v is not None and v >= 0:
            explicit_n = int(round(v))
            break

    passed_v = _to_float_safe(rep.get("benchmarks_passed"))
    total_v = _to_float_safe(rep.get("benchmarks_total"))
    if rate is None and passed_v is not None and total_v is not None and total_v > 0:
        rate = passed_v / total_v
        if explicit_n is None:
            explicit_n = int(round(total_v))

    n_counted = 0
    n_passed = 0
    for coll_key in ("external_benchmarks", "benchmarks", "benchmark_replay"):
        coll = rep.get(coll_key)
        items: list[dict[str, Any]] = []
        if isinstance(coll, list):
            items = [it for it in coll if isinstance(it, dict)]
        elif isinstance(coll, dict):
            for val in coll.values():
                if isinstance(val, dict):
                    items.append(val)
                elif isinstance(val, list):
                    items.extend(it for it in val if isinstance(it, dict))
        cur_tot = cur_pass = 0
        for it in items:
            if it.get("counted") is False:
                continue
            status_s = str(it.get("status") or "").strip().lower()
            if status_s in ("not_scored", "anchored_not_scored", "skipped"):
                continue
            if isinstance(it.get("passed"), bool):
                cur_tot += 1
                cur_pass += int(it["passed"])
            elif isinstance(it.get("pass"), bool):
                cur_tot += 1
                cur_pass += int(it["pass"])
            elif status_s in ("pass", "passed", "fail", "failed"):
                cur_tot += 1
                cur_pass += int(status_s in ("pass", "passed"))
        if cur_tot > 0:
            n_counted, n_passed = cur_tot, cur_pass
            break
        if isinstance(coll, dict):
            sub_rate = _first_float(coll, "pass_rate", "benchmark_pass_rate", "external_benchmark_pass_rate")
            sub_n = _first_float(coll, "n_scored", "n_benchmarks_scored", "n_total", "total")
            sub_pass = _first_float(coll, "n_passed", "passed")
            if sub_rate is None and sub_pass is not None and sub_n is not None and sub_n > 0:
                sub_rate = sub_pass / sub_n
            if sub_rate is not None and 1.0 < sub_rate <= 100.0:
                sub_rate = sub_rate / 100.0
            if rate is None and sub_rate is not None:
                rate = sub_rate
            if explicit_n is None and sub_n is not None and sub_n >= 0:
                explicit_n = int(round(sub_n))

    count_known = bool(explicit_n is not None or n_counted > 0)
    final_n = explicit_n if explicit_n is not None else n_counted
    if rate is None and n_counted > 0:
        rate = n_passed / n_counted
    if rate is not None and 1.0 < rate <= 100.0:
        rate = rate / 100.0
    return rate, final_n, count_known


def _extract_step_halving_failure(rep: dict[str, Any]) -> str | None:
    """Return failure code if step-halving reported max_rel_diff > 0.10 or failed without max_rel_diff."""
    cands = [
        rep.get("step_halving"),
        rep.get("numerical_integrity"),
        (rep.get("numerical_integrity") or {}).get("step_halving") if isinstance(rep.get("numerical_integrity"), dict) else None,
        (rep.get("numerics") or {}).get("step_halving") if isinstance(rep.get("numerics"), dict) else None,
        (rep.get("library_checks") or {}).get("check_step_halving_convergence") if isinstance(rep.get("library_checks"), dict) else None,
    ]
    for sh in cands:
        if not isinstance(sh, dict):
            continue
        failed_flag = (
            sh.get("passed") is False
            or sh.get("pass_lt_1pct") is False
            or str(sh.get("status") or "").strip().lower() in ("fail", "failed")
        )
        max_rd = _first_float(sh, "max_rel_diff", "rel_diff", "max_diff")
        if max_rd is not None and abs(max_rd) > 0.10:
            return f"step_halving_nonconvergence:max_rel_diff={abs(max_rd):.3f}"
        if failed_flag and max_rd is None:
            return "step_halving_nonconvergence:failed"
    return None


def _has_conservation_failure(rep: dict[str, Any]) -> str | None:
    """Detect explicit mass/population conservation failures in reported diagnostics."""
    containers: list[dict[str, Any]] = [rep]
    for subk in ("numerics", "numerical_integrity", "conservation", "pre_lock_sanity", "process_ensemble", "free_run_ensemble", "gate_summary"):
        sub = rep.get(subk)
        if isinstance(sub, dict):
            containers.append(sub)
            for nestk in ("conservation", "conservation_calibration", "checks"):
                nsub = sub.get(nestk)
                if isinstance(nsub, dict):
                    containers.append(nsub)
                    if isinstance(nsub.get("conservation"), dict):
                        containers.append(nsub["conservation"])

    for obj in containers:
        for bk in ("conservation_ok", "mass_conservation_ok", "population_conservation_ok", "compartment_conservation_ok", "state_conservation_ok"):
            if obj.get(bk) is False:
                return f"conservation_failure:{bk}=false"
        if isinstance(fl := obj.get("flags"), list):
            if any(str(x).strip().lower() == "conservation_violation" for x in fl):
                return "conservation_failure:conservation_violation"
        for ck in ("mass_or_nonnegativity_failed_steps", "ledger_violations"):
            cv = _to_float_safe(obj.get(ck))
            if cv is not None and cv > 0:
                return f"conservation_failure:{ck}={int(cv)}"
        for ek in ("conservation_rel_error", "max_rel_conservation_err", "mass_conservation_rel_error", "population_conservation_rel_error"):
            ev = _to_float_safe(obj.get(ek))
            if ev is not None and abs(ev) > 0.01:
                return f"conservation_failure:{ek}={ev:.4g}"
    if isinstance(gs := rep.get("gate_summary"), dict) and str(gs.get("conservation") or "").strip().lower() in ("fail", "failed"):
        return "conservation_failure:gate_summary=fail"
    if isinstance(cons := rep.get("conservation"), dict) and cons.get("passed") is False:
        return "conservation_failure:conservation.passed=false"
    return None


def _scaled_wape(pairs: list[tuple[float, float]]) -> float | None:
    """Overflow-safe WAPE computed by scaling `(obs, mod)` by `max(|obs|, |mod|, 1.0)`."""
    if not pairs:
        return None
    scale = max(max((max(abs(o), abs(m)) for o, m in pairs), default=1.0), 1.0)
    if not math.isfinite(scale) or scale <= 0.0:
        return None
    den_s = sum(abs(o / scale) for o, _ in pairs)
    num_s = sum(abs((m / scale) - (o / scale)) for o, m in pairs)
    if not math.isfinite(num_s):
        return 1e9
    if den_s <= 0.0:
        raw_den = sum(abs(o) for o, _ in pairs)
        if (raw_den > 0.0 or not math.isfinite(raw_den)) and num_s > 0.0:
            return 1e9
        return None
    ratio = num_s / den_s
    return ratio if math.isfinite(ratio) else 1e9


def evaluate_lab_readiness(entry: dict[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate strictly pre-holdout structural readiness of a prototype/probe.

    Returns `(ready_for_calibration, readiness_failures)`. Does NOT trigger solely on
    `regime_contrast_collapsed=True` when free-run R2, persistence, amplitude, benchmarks,
    and numerical checks are clean.
    """
    pm = entry.get("pre_holdout_metrics") if isinstance(entry.get("pre_holdout_metrics"), dict) else {}
    rep = entry.get("reported_diagnostics") if isinstance(entry.get("reported_diagnostics"), dict) else {}
    audit = _extract_free_run_audit(rep)
    failures: list[str] = []

    # 0. Affirmative artifact evidence, rolling-origin coverage, hygiene, and damping-masking checks
    if len(entry.get("model_py_files") or []) < 1:
        failures.append("missing_model_code")
    if not bool(entry.get("diagnostics_present")):
        failures.append("missing_prototype_diagnostics")
    n_train_rows = int(pm.get("n_train_rows") or 0)
    n_train_periods = int(pm.get("n_train_periods") or 0)
    n_rolling_rows = int(pm.get("n_rolling_rows") or 0)
    by_fold_has_wape = isinstance(rep.get("rolling_origin_by_fold"), dict) and any(
        isinstance(fv, dict) and _to_float_safe(fv.get("wape")) is not None
        for fv in rep["rolling_origin_by_fold"].values()
    )
    has_reported_rolling = (
        _first_float_or_dict_mean(rep, "rolling_origin_wape", "rolling_wape") is not None
        or _to_float_safe(pm.get("rolling_wape")) is not None
        or by_fold_has_wape
    )
    if ("n_train_rows" in pm or entry.get("fit_csv_present") is False) and n_train_rows < 2:
        failures.append(f"insufficient_train_fit_rows:{n_train_rows}")
    if n_train_rows >= 4 and n_train_periods >= 3 and n_rolling_rows == 0 and not has_reported_rolling:
        failures.append("missing_rolling_origin_evaluation")
    # Hygiene warnings (check_lab_probe_hygiene) are advisory metadata for the independent Autopsy critic,
    # never a hard AST disqualification (avoids false positives on empirical survey/campaign calendar dates).
    if rep.get("damping_masked") is True or audit.get("damping_masked") is True:
        failures.append("damping_masked")

    # 1. Negative free-run training R2 (wrong trend sign / worse than mean)
    free_r2 = _first_float(rep, "free_run_train_r2", "unconditioned_free_run_r2")
    if free_r2 is None and isinstance(audit.get("free_run"), dict):
        free_r2 = _to_float_safe(audit["free_run"].get("r2"))
    if free_r2 is None:
        free_r2 = _to_float_safe(pm.get("train_r2"))
    if (
        "n_train_rows" not in pm
        and entry.get("fit_csv_present") is not False
        and free_r2 is None
        and not has_reported_rolling
        and pm.get("rolling_beats_persistence") is None
    ):
        failures.append("missing_fit_evaluation")
    if free_r2 is not None and free_r2 < 0.0:
        failures.append(f"negative_free_run_train_r2:{free_r2:.3f}")

    # 2. Rolling-origin forecast fails to beat naive persistence
    beats_pers = pm.get("rolling_beats_persistence")
    if beats_pers is False:
        failures.append("rolling_loses_to_persistence")
    elif beats_pers is None:
        rep_roll = _first_float_or_dict_mean(rep, "rolling_origin_wape", "rolling_wape")
        if rep_roll is None:
            rep_roll = _to_float_safe(pm.get("rolling_wape"))
        rep_pers = _first_float_or_dict_mean(
            rep, "naive_persistence_wape", "rolling_naive_persistence_wape", "rolling_origin_persistence_wape",
        )
        if rep_pers is None:
            rep_pers = _to_float_safe(pm.get("naive_persistence_wape"))
        if rep_roll is not None and rep_pers is not None:
            pers_lim = max(rep_pers, 0.05) if rep_pers <= 0.05 else rep_pers
            if rep_roll > pers_lim + 1e-9:
                failures.append(f"rolling_loses_to_persistence:{rep_roll:.3f}>{rep_pers:.3f}")
        elif isinstance(by_fold := rep.get("rolling_origin_by_fold"), dict):
            fold_pairs = [
                (fw, fp)
                for fv in by_fold.values()
                if isinstance(fv, dict)
                and (fw := _to_float_safe(fv.get("wape"))) is not None
                and (fp := _first_float(fv, "persistence_wape", "naive_persistence_wape")) is not None
            ]
            if fold_pairs:
                mw = statistics.fmean(w for w, _ in fold_pairs)
                mp = statistics.fmean(p for _, p in fold_pairs)
                if mw > (max(mp, 0.05) if mp <= 0.05 else mp) + 1e-9:
                    failures.append(f"rolling_loses_to_persistence:{mw:.3f}>{mp:.3f}")

    # 3. Severe amplitude / trough collapse
    if rep.get("amplitude_collapse") is True or rep.get("amplitude_collapsed") is True or pm.get("amplitude_collapse") is True:
        failures.append("amplitude_collapse:flagged")
    else:
        raw_obs_amp = rep.get("obs_amplitude_ratio")
        raw_mod_amp = rep.get("free_run_amplitude_ratio") if "free_run_amplitude_ratio" in rep else rep.get("mod_amplitude_ratio")
        obs_amp_f, mod_amp_f = _to_float_safe(raw_obs_amp), _to_float_safe(raw_mod_amp)
        if obs_amp_f is not None and mod_amp_f is not None:
            if obs_amp_f >= 3.0 and (mod_amp_f / obs_amp_f) < 0.35:
                failures.append(f"amplitude_collapse:mod={mod_amp_f:.2f}/obs={obs_amp_f:.2f}")
        elif isinstance(raw_obs_amp, dict) and isinstance(raw_mod_amp, dict):
            ratios = [
                mv / ov
                for k in sorted(set(raw_obs_amp) & set(raw_mod_amp))
                if (ov := _to_float_safe(raw_obs_amp[k])) is not None
                and (mv := _to_float_safe(raw_mod_amp[k])) is not None
                and ov >= 3.0
            ]
            if ratios and statistics.median(ratios) < 0.35:
                failures.append(f"amplitude_collapse:median_ratio={statistics.median(ratios):.2f}")
        else:
            # Fall back to CSV amplitude only when single-metric (avoid multi-unit pooled spread)
            p_obs = _to_float_safe(pm.get("primary_series_obs_amplitude_ratio"))
            p_mod = _to_float_safe(pm.get("primary_series_mod_amplitude_ratio"))
            if p_obs is not None and p_mod is not None:
                if p_obs >= 3.0 and (p_mod / p_obs) < 0.35:
                    failures.append(f"amplitude_collapse:mod={p_mod:.2f}/obs={p_obs:.2f}")
            else:
                multi_stream = any(
                    isinstance(rep.get(sk), dict) and len(rep[sk]) >= 2
                    for sk in ("wape_by_stream", "train_by_stream", "wape_r2_by_block")
                ) or (int(pm.get("n_train_metrics") or 1) > 1)
                if not multi_stream:
                    c_obs = _to_float_safe(pm.get("obs_amplitude_ratio"))
                    c_mod = _to_float_safe(pm.get("mod_amplitude_ratio"))
                    if c_obs is not None and c_mod is not None and c_obs >= 3.0 and (c_mod / c_obs) < 0.35:
                        failures.append(f"amplitude_collapse:mod={c_mod:.2f}/obs={c_obs:.2f}")

    # 4. Severe external benchmark failure (<50% pass rate unless explicitly <4 benchmarks scored)
    bench_rate, n_bench, bench_count_known = _extract_benchmark_summary(rep)
    if bench_rate is not None and bench_rate < 0.50:
        if not (bench_count_known and n_bench < 4):
            n_tag = f"n={n_bench}" if bench_count_known else "n=unknown"
            failures.append(f"low_benchmark_pass_rate:{bench_rate:.3f}({n_tag})")

    # 5. Unrepaired numerical / conservation defect
    if (sh_fail := _extract_step_halving_failure(rep)) is not None:
        failures.append(sh_fail)
    if (cons_fail := _has_conservation_failure(rep)) is not None:
        failures.append(cons_fail)

    return (len(failures) == 0), failures


def _score_single_prototype(work_dir: Path, label: str) -> dict[str, Any]:
    """Deterministically score an isolated consortium prototype strictly on pre-holdout rows."""
    out_d, model_d = work_dir / "output", work_dir / "model"
    model_py_files = [p.relative_to(model_d).as_posix() for p in _iter_model_py_files(model_d)]
    entry: dict[str, Any] = {
        "charter": label, "work_dir": str(work_dir),
        "model_py_files": model_py_files,
        "diagnostics_present": False, "fit_csv_present": False,
        "diagnostic_png": None, "pre_holdout_metrics": {}, "reported_diagnostics": {},
    }
    if (diag_p := out_d / "prototype_diagnostics.json").is_file() and not diag_p.is_symlink():
        try:
            loaded_diag = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded_diag, dict):
                entry["reported_diagnostics"] = loaded_diag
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
    train_wape_exact = rolling_wape_exact = pers_wape_exact = matched_roll_wape_exact = None
    grid_rows: dict[tuple[str, str, str, str, str], tuple[float, float]] = {}
    if fit_p.is_file() and not fit_p.is_symlink():
        entry["fit_csv_present"] = True
        train_pairs: list[tuple[float, float]] = []
        roll_pairs: list[tuple[float, float]] = []
        series_train: dict[tuple[str, str], list[tuple[float, float]]] = {}
        series_train_mod: dict[tuple[str, str], list[tuple[float, float]]] = {}
        train_metrics_seen: set[str] = set()
        train_periods_seen: set[str] = set()
        raw_grid_rows: list[tuple[str, str, str, str, str, float, float]] = []
        roll_fold_periods: dict[str, set[str]] = {}
        fold_series_roll: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
        in_ci = tot_ci = skipped_holdout = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sp = (row.get("split") or "").strip().lower()
                    if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                        skipped_holdout += 1
                        continue
                    obs, mod = _to_float_safe(row.get("observed")), _to_float_safe(row.get("modeled"))
                    if obs is None or mod is None:
                        continue
                    lo_raw = row.get("ci_low") if row.get("ci_low") not in (None, "") else row.get("modeled_low")
                    hi_raw = row.get("ci_high") if row.get("ci_high") not in (None, "") else row.get("modeled_high")
                    lo, hi = _to_float_safe(lo_raw), _to_float_safe(hi_raw)
                    raw_per_val = row.get("period") if row.get("period") not in (None, "") else row.get("year")
                    per = _parse_period_float(raw_per_val)
                    raw_per = str(raw_per_val or "").strip().lower()
                    if per is not None:
                        per_s = str(int(round(per))) if abs(per - round(per)) < 1e-9 else f"{per:.4f}"
                    else:
                        per_s = raw_per
                    skey = (str(row.get("metric") or "").strip(), str(row.get("stratum") or "").strip())
                    is_roll = bool("roll" in sp or "fold" in sp or "backtest" in sp or sp == "cv" or sp.startswith("cv_"))
                    if per_s:
                        raw_grid_rows.append(("rolling" if is_roll else "train", sp, per_s, skey[0].lower(), skey[1].lower(), obs, mod))
                        if is_roll:
                            roll_fold_periods.setdefault(sp, set()).add(per_s)
                    if is_roll:
                        roll_pairs.append((obs, mod))
                        if per is not None:
                            fold_series_roll.setdefault((sp, skey[0], skey[1]), []).append((per, obs, mod))
                    else:
                        train_pairs.append((obs, mod))
                        train_metrics_seen.add(skey[0].lower())
                        series_train_mod.setdefault(skey, []).append((obs, mod))
                        if per is not None:
                            train_periods_seen.add(per_s)
                            series_train.setdefault(skey, []).append((per, obs))
                        if lo is not None and hi is not None:
                            tot_ci += 1
                            in_ci += int(lo <= obs <= hi)
        except Exception:
            pass

        for kind, sp, per_s, met_l, strat_l, obs, mod in raw_grid_rows:
            fold_sig = ",".join(sorted(roll_fold_periods.get(sp, ()))) if kind == "rolling" else ""
            grid_rows[(kind, fold_sig, per_s, met_l, strat_l)] = (obs, mod)

        pm: dict[str, Any] = {
            "n_train_rows": len(train_pairs),
            "n_train_periods": len(train_periods_seen),
            "n_rolling_rows": len(roll_pairs),
            "skipped_holdout_rows": skipped_holdout,
            "n_train_metrics": len(train_metrics_seen),
        }
        if train_pairs:
            ov, mv = [o for o, _ in train_pairs], [m for _, m in train_pairs]
            train_wape_exact = _scaled_wape(train_pairs)
            pm["train_wape"] = _safe_round(train_wape_exact, 4)

            # Overflow-safe train_r2: scale by max(|o|, |m|, 1.0) so diverging probes (e.g. 1e160) never raise OverflowError
            r2_scale = max(max((max(abs(o), abs(m)) for o, m in train_pairs), default=1.0), 1.0)
            obs_scale = max(max((abs(o) for o in ov), default=1.0), 1.0)
            mean_o_obs = statistics.fmean(o / obs_scale for o in ov)
            ss_tot_obs = sum(((o / obs_scale) - mean_o_obs) ** 2 for o in ov)
            has_obs_var = (ss_tot_obs > 0.0) and (obs_scale > 1.0 or (ss_tot_obs * obs_scale * obs_scale) > 1e-12)
            train_r2_val: float | None = None
            if has_obs_var and math.isfinite(r2_scale) and r2_scale > 0.0:
                mean_o_s = statistics.fmean(o / r2_scale for o in ov)
                ss_tot_s = sum(((o / r2_scale) - mean_o_s) ** 2 for o in ov)
                ss_res_s = sum(((o / r2_scale) - (m / r2_scale)) ** 2 for o, m in train_pairs)
                if math.isfinite(ss_res_s):
                    if ss_tot_s > 0.0 and math.isfinite(ss_tot_s):
                        ratio_s = ss_res_s / ss_tot_s
                        train_r2_val = _safe_round(1.0 - ratio_s, 4) if math.isfinite(ratio_s) else -1e9
                    elif ss_res_s > 0.0:
                        train_r2_val = -1e9
                else:
                    train_r2_val = -1e9
            pm["train_r2"] = train_r2_val

            if max(ov) > 0:
                pk_ratio = max(mv) / max(ov)
                if math.isfinite(pk_ratio):
                    pm["train_peak_ratio"] = round(pk_ratio, 3)
            if (pos_o := [o for o in ov if o > 0]):
                obs_amp = max(pos_o) / max(min(pos_o), 1e-9)
                if math.isfinite(obs_amp):
                    pm["obs_amplitude_ratio"] = round(obs_amp, 2)
            if (pos_m := [m for m in mv if m > 0]):
                mod_amp = max(pos_m) / max(min(pos_m), 1e-9)
                if math.isfinite(mod_amp):
                    pm["mod_amplitude_ratio"] = round(mod_amp, 2)
            # Compute single-series amplitude on the longest single (metric, stratum) series when >=4 positive points
            long_series = sorted(
                (pairs for pairs in series_train_mod.values() if sum(1 for o, _ in pairs if o > 0) >= 4),
                key=len, reverse=True,
            )
            if long_series:
                po = [o for o, _ in long_series[0] if o > 0]
                pm_vals = [m for _, m in long_series[0] if m > 0]
                if po and pm_vals:
                    p_obs_amp = max(po) / max(min(po), 1e-9)
                    p_mod_amp = max(pm_vals) / max(min(pm_vals), 1e-9)
                    if math.isfinite(p_obs_amp) and math.isfinite(p_mod_amp):
                        pm["primary_series_obs_amplitude_ratio"] = round(p_obs_amp, 2)
                        pm["primary_series_mod_amplitude_ratio"] = round(p_mod_amp, 2)
            if tot_ci > 0:
                pm["train_ci_cov"] = round(in_ci / tot_ci, 3)

        if roll_pairs:
            rolling_wape_exact = _scaled_wape(roll_pairs)
            pm["rolling_wape"] = _safe_round(rolling_wape_exact, 4)
            pers_pairs: list[tuple[float, float]] = []
            matched_mod_pairs: list[tuple[float, float]] = []
            for (sp_f, met, strat), rpts in fold_series_roll.items():
                skey, fold_start = (met, strat), min(p for p, _, _ in rpts)
                # Combine training observations AND observations from earlier rolling folds strictly before fold_start
                pre_pts = [
                    (p, o) for p, o in dict(series_train.get(skey, [])).items() if p < fold_start
                ] + [
                    (op, oo)
                    for (osp, om, os_), orpts in fold_series_roll.items()
                    if (om, os_) == skey and osp != sp_f
                    for op, oo, _ in orpts
                    if op < fold_start
                ]
                if not pre_pts:
                    continue
                origin_val = max(pre_pts, key=lambda x: x[0])[1]
                for _, ro, rm in rpts:
                    pers_pairs.append((ro, origin_val))
                    matched_mod_pairs.append((ro, rm))
            n_pers_rows = len(pers_pairs)
            raw_pers_den = sum(abs(ro) for ro, _ in pers_pairs)
            if n_pers_rows > 0 and (raw_pers_den > 1e-12 or not math.isfinite(raw_pers_den)):
                pers_wape_exact = _scaled_wape(pers_pairs)
                matched_roll_wape_exact = _scaled_wape(matched_mod_pairs)
                if pers_wape_exact is not None and matched_roll_wape_exact is not None:
                    pm.update({
                        "naive_persistence_wape": _safe_round(pers_wape_exact, 4),
                        "rolling_wape_matched_persistence_rows": _safe_round(matched_roll_wape_exact, 4),
                        "n_persistence_matched_rows": n_pers_rows,
                    })
        entry["pre_holdout_metrics"] = pm

    pm = entry.get("pre_holdout_metrics") or {}
    rep = entry.get("reported_diagnostics") if isinstance(entry.get("reported_diagnostics"), dict) else {}
    audit = _extract_free_run_audit(rep)
    rep_free_wape = _first_float(rep, "free_run_train_wape", "unconditioned_free_run_wape", nested_subkey="free_run")
    if rep_free_wape is None and isinstance(audit.get("free_run"), dict):
        rep_free_wape = _to_float_safe(audit["free_run"].get("wape"))
    rep_cond_wape = _first_float(rep, "conditioned_train_wape", "filtered_train_wape", nested_subkey="filtered")
    if rep_cond_wape is None and isinstance(audit.get("filtered"), dict):
        rep_cond_wape = _to_float_safe(audit["filtered"].get("wape"))
    rep_pers_wape = _first_float_or_dict_mean(
        rep, "naive_persistence_wape", "rolling_naive_persistence_wape", "rolling_origin_persistence_wape",
    )

    train_wape = train_wape_exact if (entry["fit_csv_present"] and train_wape_exact is not None) else _to_float_safe(pm.get("train_wape"))
    rolling_wape = (
        rolling_wape_exact if (entry["fit_csv_present"] and rolling_wape_exact is not None)
        else (
            _to_float_safe(pm.get("rolling_wape"))
            if _to_float_safe(pm.get("rolling_wape")) is not None
            else _first_float_or_dict_mean(rep, "rolling_origin_wape", "rolling_wape")
        )
    )
    pers_wape = pers_wape_exact if (entry["fit_csv_present"] and pers_wape_exact is not None) else rep_pers_wape
    if rep_free_wape is not None:
        pm["reported_free_run_wape"] = _safe_round(rep_free_wape, 4)
    if pers_wape is not None and "naive_persistence_wape" not in pm:
        pm["naive_persistence_wape"] = _safe_round(pers_wape, 4)

    n_paired_total = int(pm.get("n_train_rows") or 0) + int(pm.get("n_rolling_rows") or 0)
    evidence_available = bool(entry["fit_csv_present"] and n_paired_total >= 2 and (train_wape is not None or rolling_wape is not None))
    entry["evidence_available"] = evidence_available

    disq: list[str] = [] if evidence_available else ["no_usable_paired_predictions_in_prototype_fit_csv"]
    noise_sponge = False
    damping_masked = bool(rep.get("damping_masked") is True or audit.get("damping_masked") is True)
    filtering_used = _extract_filtering_used(rep)
    if damping_masked:
        noise_sponge = True
        disq.append("free_run_vs_filtered_audit flagged damping_masked=True (filtering masks free-run collapse)")

    # Bug #1 fix: NEVER fall back to pooled CSV train_wape as a proxy for conditioned_wape on unfiltered prototypes!
    cond_ref: float | None = None
    if rep_cond_wape is not None and filtering_used is not False:
        cond_ref = rep_cond_wape
    elif filtering_used is True or damping_masked:
        cond_ref = train_wape
    if (
        rep_free_wape is not None and cond_ref is not None
        and cond_ref < 0.50 and rep_free_wape > 1.5 * max(cond_ref, 0.05)
        and (rep_free_wape - cond_ref) >= 0.15 and rep_free_wape > 0.25
    ):
        noise_sponge = True
        fr_ratio = rep_free_wape / max(cond_ref, 1e-6)
        if math.isfinite(fr_ratio):
            pm["free_run_vs_conditioned_ratio"] = round(fr_ratio, 2)
        disq.append(f"unconditioned free_run_wape={rep_free_wape:.3f} exceeds 1.5x conditioned_wape={cond_ref:.3f} (shock/filter noise-sponge)")

    if rolling_wape is not None and train_wape is not None and rolling_wape > max(2.0 * max(train_wape, 0.05), 0.75):
        noise_sponge = True
        rt_ratio = rolling_wape / max(train_wape, 1e-6)
        if math.isfinite(rt_ratio):
            pm["rolling_vs_train_ratio"] = round(rt_ratio, 2)
        disq.append(f"rolling_wape={rolling_wape:.3f} exceeds 2.0x train_wape={train_wape:.3f} and >0.75 (in-sample shock overfitting / free-run collapse)")

    roll_cmp = matched_roll_wape_exact if (entry["fit_csv_present"] and matched_roll_wape_exact is not None and pers_wape_exact is not None) else rolling_wape
    if roll_cmp is not None and pers_wape is not None:
        pers_limit = max(pers_wape, 0.05) if pers_wape <= 0.05 else pers_wape
        beats_pers = roll_cmp <= (pers_limit + 1e-9)
        pm["rolling_beats_persistence"] = beats_pers
        if not beats_pers:
            disq.append(f"rolling_wape={roll_cmp:.3f} fails to beat naive_persistence_wape={pers_wape:.3f}")

    hyg_warnings = check_lab_probe_hygiene(work_dir)
    entry["hygiene_warnings"] = hyg_warnings
    entry["overfit_hack_flags"] = hyg_warnings
    entry["pre_holdout_metrics"] = pm
    ready_ok, readiness_failures = evaluate_lab_readiness(entry)
    for rf in readiness_failures:
        if rf.startswith("rolling_loses_to_persistence") and any("naive_persistence_wape" in d for d in disq):
            continue
        if rf == "damping_masked" and any("damping_masked" in d for d in disq):
            continue
        disq.append(f"readiness:{rf}")

    entry.update({
        "noise_sponge_collapse": noise_sponge,
        "readiness_failures": readiness_failures,
        "ready_for_calibration": bool(evidence_available and ready_ok and not disq),
        "disqualification_reasons": disq,
        "eligible_winner": bool(evidence_available and not disq),
        "pre_holdout_metrics": pm,
        "_grid_rows": grid_rows,
    })
    return entry


def evaluate_bakeoff_readiness(bakeoff: dict[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate bake-off level `needs_upfront_lab` and aggregated `readiness_failures` across charters A and B."""
    agg_failures: list[str] = []
    any_ready = False
    for lbl in ("A", "B"):
        ent = bakeoff.get(lbl)
        if not isinstance(ent, dict):
            agg_failures.append(f"{lbl}:missing_charter")
            continue
        ready_ok, rfails = evaluate_lab_readiness(ent)
        avail = bool(ent.get("evidence_available", True))
        # Re-check whether eligible_winner holds (ignoring stale v4.0 false noise_sponge on unfiltered fixtures)
        rep = ent.get("reported_diagnostics") if isinstance(ent.get("reported_diagnostics"), dict) else {}
        audit = _extract_free_run_audit(rep)
        rep_cond = _first_float(rep, "conditioned_train_wape", "filtered_train_wape", nested_subkey="filtered")
        if rep_cond is None and isinstance(audit.get("filtered"), dict):
            rep_cond = _to_float_safe(audit["filtered"].get("wape"))
        unfiltered = _extract_filtering_used(rep) is not True and rep_cond is None and rep.get("damping_masked") is not True and audit.get("damping_masked") is not True
        raw_disq = list(ent.get("disqualification_reasons") or [])
        eff_disq = [
            d for d in raw_disq
            if not (unfiltered and "shock/filter noise-sponge" in str(d))
        ]
        elig = bool(avail and not eff_disq)
        if avail and elig and ready_ok:
            any_ready = True
        else:
            if not avail:
                agg_failures.append(f"{lbl}:no_usable_evidence")
            for rf in rfails:
                agg_failures.append(f"{lbl}:{rf}")
            if not rfails and avail and eff_disq:
                agg_failures.append(f"{lbl}:{eff_disq[0]}")
    return (not any_ready), agg_failures


def _shared_grid_comparison(
    grid_a: dict[tuple[str, str, str, str, str], tuple[float, float]],
    grid_b: dict[tuple[str, str, str, str, str], tuple[float, float]],
    n_tot_a: int,
    n_tot_b: int,
) -> dict[str, Any]:
    """Compare Charter A and B on their shared `(split_kind, fold_sig, period, metric, stratum)` rows."""
    stratum_norm_fallback = False

    def _align_split(kind: str):
        nonlocal stratum_norm_fallback
        ga = {k: v for k, v in grid_a.items() if k[0] == kind}
        gb = {k: v for k, v in grid_b.items() if k[0] == kind}
        shared = sorted(set(ga) & set(gb))
        if not shared and ga and gb and len({k[4] for k in ga}) <= 1 and len({k[4] for k in gb}) <= 1:
            ga_n = {(k[0], k[1], k[2], k[3], "<single>"): v for k, v in ga.items()}
            gb_n = {(k[0], k[1], k[2], k[3], "<single>"): v for k, v in gb.items()}
            shared_n = sorted(set(ga_n) & set(gb_n))
            if shared_n:
                stratum_norm_fallback = True
                return ga_n, gb_n, shared_n
        return ga, gb, shared

    ga_tr, gb_tr, shared_train = _align_split("train")
    ga_ro, gb_ro, shared_roll = _align_split("rolling")
    obs_mismatches = sum(
        1
        for ga_s, gb_s, keys in ((ga_tr, gb_tr, shared_train), (ga_ro, gb_ro, shared_roll))
        for k in keys
        if abs(ga_s[k][0] - gb_s[k][0]) > max(1e-6, 0.01 * max(abs(ga_s[k][0]), abs(gb_s[k][0]), 1.0))
    )

    def _wape_on(g: dict[tuple[str, str, str, str, str], tuple[float, float]], keys: list[tuple[str, str, str, str, str]]) -> float | None:
        if not keys:
            return None
        pairs = [(g[k][0], g[k][1]) for k in keys]
        raw_den = sum(abs(o) for o, _ in pairs)
        if not (raw_den > 1e-12 or not math.isfinite(raw_den)):
            return None
        return _safe_round(_scaled_wape(pairs), 4)

    ratio_ab = round(n_tot_a / n_tot_b, 2) if (n_tot_a > 0 and n_tot_b > 0) else None
    cov_asym = bool(n_tot_a > 0 and n_tot_b > 0 and max(n_tot_a, n_tot_b) >= 2 * min(n_tot_a, n_tot_b))
    return {
        "n_rows_A": n_tot_a, "n_rows_B": n_tot_b,
        "row_coverage_ratio_A_to_B": ratio_ab, "coverage_asymmetry_warning": cov_asym,
        "stratum_normalized_fallback": stratum_norm_fallback,
        "n_shared_train": len(shared_train), "n_shared_rolling": len(shared_roll),
        "shared_observation_mismatches": obs_mismatches,
        "shared_train_wape_A": _wape_on(ga_tr, shared_train), "shared_train_wape_B": _wape_on(gb_tr, shared_train),
        "shared_rolling_wape_A": _wape_on(ga_ro, shared_roll), "shared_rolling_wape_B": _wape_on(gb_ro, shared_roll),
    }


def _prototype_rank_key(entry: dict[str, Any]) -> tuple[int, int, int, int, int, float, float]:
    pm = entry.get("pre_holdout_metrics") or {}
    rw = _to_float_safe(pm.get("rolling_wape"))
    fw = _to_float_safe(pm.get("reported_free_run_wape"))
    tw = _to_float_safe(pm.get("train_wape"))
    is_ready = bool(entry.get("eligible_winner") and entry.get("ready_for_calibration", True))
    has_ev = bool(entry.get("evidence_available"))
    is_noop = bool(entry.get("is_noop_probe"))
    n_hacks = len(entry.get("overfit_hack_flags") or [])
    n_rfails = len(entry.get("readiness_failures") or [])
    return (
        0 if is_ready else 1,
        0 if has_ev else 1,
        1 if is_noop else 0,
        n_rfails,
        n_hacks,
        rw if rw is not None else (fw if fw is not None else 999.0),
        tw if tw is not None else 999.0,
    )


def score_consortium_prototypes(work_a: Path, work_b: Path) -> dict[str, Any]:
    """Compile a deterministic, strictly pre-holdout free-run bake-off scoreboard for Team A vs Team B."""
    sa, sb = _score_single_prototype(work_a, "A"), _score_single_prototype(work_b, "B")
    grid_a, grid_b = sa.pop("_grid_rows", {}), sb.pop("_grid_rows", {})
    n_tot_a = int((sa.get("pre_holdout_metrics") or {}).get("n_train_rows") or 0) + int((sa.get("pre_holdout_metrics") or {}).get("n_rolling_rows") or 0)
    n_tot_b = int((sb.get("pre_holdout_metrics") or {}).get("n_train_rows") or 0) + int((sb.get("pre_holdout_metrics") or {}).get("n_rolling_rows") or 0)
    shared_cmp = _shared_grid_comparison(grid_a, grid_b, n_tot_a, n_tot_b)
    imgs = [p for p in (sa.get("diagnostic_png"), sb.get("diagnostic_png")) if p]

    elig_a = bool(sa.get("eligible_winner") and sa.get("ready_for_calibration"))
    elig_b = bool(sb.get("eligible_winner") and sb.get("ready_for_calibration"))
    avail_a, avail_b = bool(sa.get("evidence_available")), bool(sb.get("evidence_available"))
    needs_upfront_lab = not (elig_a or elig_b)
    readiness_failures: list[str] = []
    for lbl, sc in (("A", sa), ("B", sb)):
        sc_rfails = list(sc.get("readiness_failures") or [])
        if not sc.get("evidence_available"):
            readiness_failures.append(f"{lbl}:no_usable_evidence")
        for rf in sc_rfails:
            readiness_failures.append(f"{lbl}:{rf}")
        if sc.get("evidence_available") and not sc.get("ready_for_calibration") and not sc_rfails:
            sc_disq = list(sc.get("disqualification_reasons") or [])
            readiness_failures.append(f"{lbl}:{sc_disq[0] if sc_disq else 'disqualified'}")

    both_failed = False
    if elig_a and elig_b:
        sr_a, sr_b = shared_cmp["shared_rolling_wape_A"], shared_cmp["shared_rolling_wape_B"]
        st_a, st_b = shared_cmp["shared_train_wape_A"], shared_cmp["shared_train_wape_B"]
        if shared_cmp["n_shared_rolling"] >= 2 and shared_cmp["shared_observation_mismatches"] == 0 and sr_a is not None and sr_b is not None:
            rec_ch = "A" if (sr_a, st_a if st_a is not None else 999.0) <= (sr_b, st_b if st_b is not None else 999.0) else "B"
            basis = f"shared-grid rolling WAPE ({sr_a:.4f} vs {sr_b:.4f} on {shared_cmp['n_shared_rolling']} shared rows)"
        elif shared_cmp["n_shared_train"] >= 3 and shared_cmp["shared_observation_mismatches"] == 0 and st_a is not None and st_b is not None:
            rec_ch = "A" if st_a <= st_b else "B"
            basis = f"shared-grid train WAPE ({st_a:.4f} vs {st_b:.4f} on {shared_cmp['n_shared_train']} shared rows)"
        else:
            rec_ch = "A" if _prototype_rank_key(sa) <= _prototype_rank_key(sb) else "B"
            basis = "rolling/free-run WAPE"
        asym = f" [NOTE: row-coverage asymmetry A={n_tot_a} vs B={n_tot_b} — inspect dropped strata in Autopsy!]" if shared_cmp["coverage_asymmetry_warning"] else ""
        reason = f"Both charters passed pre-holdout free-run & persistence checks; Charter {rec_ch} leads on {basis}.{asym}"
    elif elig_a or elig_b:
        rec_ch, loser, loser_lbl = ("A", sb, "B") if elig_a else ("B", sa, "A")
        reason = f"Charter {rec_ch} passed free-run & persistence checks while Charter {loser_lbl} was disqualified ({'; '.join(loser.get('disqualification_reasons') or ['missing fit'])})."
    elif not avail_a and not avail_b:
        rec_ch = "INSUFFICIENT_EVIDENCE"
        reason = "Neither prototype produced usable paired pre-holdout predictions — inspect prototype logs/code and synthesize Model v2 directly from the locked decision contract and audited physics memo."
    else:
        rec_ch, both_failed = "NEITHER_REPLACE_SKELETON", True
        reason = "Available prototype(s) failed pre-holdout free-run / persistence / structural readiness checks — discard shock-reset or failing prototype skeletons and run conditional Upfront Experimentation Lab before full calibration."

    return {
        "A": sa, "B": sb, "shared_grid_comparison": shared_cmp, "diagnostic_images": imgs,
        "needs_upfront_lab": needs_upfront_lab,
        "readiness_failures": readiness_failures,
        "execution_failed": False,
        "bakeoff_recommendation": {
            "recommended_charter": rec_ch, "both_failed_free_run": both_failed,
            "both_unavailable": bool(not avail_a and not avail_b),
            "needs_upfront_lab": needs_upfront_lab,
            "readiness_failures": readiness_failures,
            "reason": reason,
        },
    }


def _node_is_time_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return bool(_TIME_VAR_RE.match(node.id))
    if isinstance(node, ast.Attribute):
        return bool(_TIME_VAR_RE.match(node.attr))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("int", "floor", "round"):
        return bool(node.args) and _node_is_time_expr(node.args[0])
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return bool(_TIME_VAR_RE.match(node.slice.value))
        return _node_is_time_expr(node.value)
    return False


def _const_year(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        fv = float(node.value)
        if math.isfinite(fv) and 1980.0 <= fv <= 2035.0 and abs(fv - round(fv)) < 1e-6:
            return int(round(fv))
    return None


def _extract_hardcoded_years(test: ast.AST) -> list[int]:
    """Return 1-2 literal years if `test` compares a time variable with Eq/In (or narrow 1-2yr bracket) to hardcoded years."""
    years: list[int] = []
    if isinstance(test, ast.Compare):
        left, ops, comps = test.left, test.ops, test.comparators
        if len(ops) == 1:
            op, right = ops[0], comps[0]
            if isinstance(op, ast.Eq):
                if _node_is_time_expr(left) and (y := _const_year(right)) is not None:
                    years.append(y)
                elif _node_is_time_expr(right) and (y := _const_year(left)) is not None:
                    years.append(y)
            elif isinstance(op, ast.In) and _node_is_time_expr(left) and isinstance(right, (ast.Tuple, ast.List, ast.Set)):
                ys = [y for elt in right.elts if (y := _const_year(elt)) is not None]
                if 1 <= len(ys) <= 2 and len(ys) == len(right.elts):
                    years.extend(ys)
        elif len(ops) == 2 and all(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in ops):
            # e.g., 2020 <= year <= 2021
            if _node_is_time_expr(comps[0]):
                y1, y2 = _const_year(left), _const_year(comps[1])
                if y1 is not None and y2 is not None and 0 <= (y2 - y1) <= 2:
                    years.extend(sorted({y1, y2}))
    elif isinstance(test, ast.BoolOp):
        for val in test.values:
            years.extend(_extract_hardcoded_years(val))
    return sorted(set(years))


def _is_nonunity_multiplier_const(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        fv = float(node.value)
        return math.isfinite(fv) and 0.0 <= fv <= 10.0 and abs(fv - 1.0) > 1e-6
    return False


def _ident_tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [tok.lower() for tok in re.split(r"[^A-Za-z0-9]+", spaced) if tok]


def _is_data_table_ident(name: str) -> bool:
    """Return True only when identifier matches word-bounded data-table tokens (never substring 'df' in 'pdf' or 'obs' in 'p_obs')."""
    low = name.strip().lower()
    if not low:
        return False
    if low in _DATA_STRONG_TOKENS or low in _DATA_SEGMENT_TOKENS or low in _DATA_STANDALONE_TOKENS:
        return True
    toks = _ident_tokens(name)
    return any(t in _DATA_STRONG_TOKENS or t in _DATA_SEGMENT_TOKENS for t in toks)


def _expr_base_idents(node: ast.AST) -> list[str]:
    idents: list[str] = []
    cur: ast.AST | None = node
    while cur is not None:
        if isinstance(cur, ast.Name):
            idents.append(cur.id)
            break
        if isinstance(cur, ast.Attribute):
            idents.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        elif isinstance(cur, ast.Call):
            cur = cur.func
        else:
            break
    return idents


def _expr_uses_data_lookup(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            if any(_is_data_table_ident(nm) for nm in _expr_base_idents(sub.value)):
                return True
        elif isinstance(sub, ast.Name):
            if _is_data_table_ident(sub.id):
                return True
        elif isinstance(sub, ast.Attribute):
            if _is_data_table_ident(sub.attr):
                return True
    return False


def _expr_is_hardcoded_multiplier(node: ast.AST) -> bool:
    if _expr_uses_data_lookup(node):
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        if _is_nonunity_multiplier_const(node.left) or _is_nonunity_multiplier_const(node.right):
            return True
        return _expr_is_hardcoded_multiplier(node.left) or _expr_is_hardcoded_multiplier(node.right)
    return False


def _target_is_rate(tgt: ast.AST) -> bool:
    if isinstance(tgt, ast.Name):
        return bool(_RATE_TARGET_RE.search(tgt.id))
    if isinstance(tgt, ast.Attribute):
        return bool(_RATE_TARGET_RE.search(tgt.attr))
    if isinstance(tgt, ast.Subscript):
        if isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str) and _RATE_TARGET_RE.search(tgt.slice.value):
            return True
        return _target_is_rate(tgt.value)
    return False


def _body_has_hardcoded_multiplier(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, (ast.Mult, ast.Div)):
            if _is_nonunity_multiplier_const(stmt.value) and not _expr_uses_data_lookup(stmt.value):
                return True
        elif isinstance(stmt, ast.Assign):
            if _expr_is_hardcoded_multiplier(stmt.value):
                return True
            if _is_nonunity_multiplier_const(stmt.value):
                for tgt in stmt.targets:
                    if _target_is_rate(tgt):
                        return True
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            if _expr_is_hardcoded_multiplier(stmt.value):
                return True
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.If)):
            if _body_has_hardcoded_multiplier(stmt.body) or _body_has_hardcoded_multiplier(stmt.orelse):
                return True
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            if _body_has_hardcoded_multiplier(stmt.body):
                return True
        elif isinstance(stmt, ast.Try):
            if (
                _body_has_hardcoded_multiplier(stmt.body)
                or _body_has_hardcoded_multiplier(stmt.orelse)
                or _body_has_hardcoded_multiplier(stmt.finalbody)
                or any(_body_has_hardcoded_multiplier(h.body) for h in stmt.handlers)
            ):
                return True
    return False


def check_lab_probe_hygiene(work_dir: Path) -> list[str]:
    """Static AST scan over `work_dir/model/**/*.py` flagging hardcoded single-year conditional multipliers."""
    model_d = work_dir / "model"
    if not model_d.is_dir() or model_d.is_symlink():
        return []
    warnings: list[str] = []
    for py_p in _iter_model_py_files(model_d):
        rel_name = py_p.relative_to(model_d).as_posix()
        try:
            src = py_p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=str(py_p))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                yrs = _extract_hardcoded_years(node.test)
                if yrs and _body_has_hardcoded_multiplier(node.body):
                    warnings.append(
                        f"{rel_name}:L{node.lineno}: hardcoded calendar-year multiplier for year(s) {yrs} "
                        "(verify time-varying forcing is read from data_collected/ rather than an ad-hoc year dummy)"
                    )
            elif isinstance(node, ast.IfExp):
                yrs = _extract_hardcoded_years(node.test)
                if yrs and (_expr_is_hardcoded_multiplier(node.body) or _is_nonunity_multiplier_const(node.body)):
                    if not _expr_uses_data_lookup(node.body):
                        warnings.append(
                            f"{rel_name}:L{node.lineno}: hardcoded calendar-year ternary multiplier for year(s) {yrs} "
                            "(verify time-varying forcing is read from data_collected/ rather than an ad-hoc year dummy)"
                        )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "where":
                if len(node.args) >= 3:
                    yrs = _extract_hardcoded_years(node.args[0])
                    if yrs and (_expr_is_hardcoded_multiplier(node.args[1]) or _is_nonunity_multiplier_const(node.args[1])):
                        if not _expr_uses_data_lookup(node.args[1]):
                            warnings.append(
                                f"{rel_name}:L{node.lineno}: hardcoded vectorized calendar-year multiplier for year(s) {yrs} "
                                "(verify time-varying forcing is read from data_collected/ rather than an ad-hoc year dummy)"
                            )
    return list(dict.fromkeys(warnings))


def _default_lab_hypotheses(bakeoff: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic domain-agnostic fallback generating 2 orthogonal structural lab hypotheses."""
    sa = bakeoff.get("A") if isinstance(bakeoff.get("A"), dict) else {}
    sb = bakeoff.get("B") if isinstance(bakeoff.get("B"), dict) else {}
    has_a = bool(sa.get("model_py_files"))
    has_b = bool(sb.get("model_py_files"))
    if has_a and has_b:
        best_ch = "A" if _prototype_rank_key(sa) <= _prototype_rank_key(sb) else "B"
        alt_ch = "B" if best_ch == "A" else "A"
    elif has_b:
        best_ch, alt_ch = "B", "scratch"
    elif has_a:
        best_ch, alt_ch = "A", "scratch"
    else:
        best_ch, alt_ch = "scratch", "scratch"

    rfails = [str(x) for x in (bakeoff.get("readiness_failures") or []) if x]
    fail1 = rfails[0] if rfails else "negative_free_run_train_r2"
    fail2 = rfails[1] if len(rfails) > 1 else "rolling_loses_to_persistence"
    shortcuts = [
        "no hardcoded single-year multiplier dummies",
        "no widening observation dispersion to hide trajectory bias",
        "no holdout access",
    ]
    return [
        {
            "id": "Lab_1",
            "base_charter": best_ch,
            "target_failure_code": fail1,
            "single_mechanism_change": (
                "Audit and repair empirical forcing crosswalks, denominator alignment, and event-order / "
                "numerical conservation equations directly against data_collected/ while retaining the base state skeleton."
            ),
            "expected_observable_signature": (
                "Positive free_run_train_r2, rolling-origin WAPE below naive persistence, and step-halving max_rel_diff <= 0.10."
            ),
            "forbidden_shortcuts": list(shortcuts),
        },
        {
            "id": "Lab_2",
            "base_charter": alt_ch,
            "target_failure_code": fail2,
            "single_mechanism_change": (
                "Replace the failing transmission coupling, heterogeneity, or process-noise mechanism with an "
                "orthogonal mechanistic structure grounded in model/physics_memo_critiqued.md."
            ),
            "expected_observable_signature": (
                "Restored temporal amplitude ratio (>= 0.35x observed), rolling-origin WAPE beating persistence, "
                "and external benchmark pass rate >= 0.50."
            ),
            "forbidden_shortcuts": list(shortcuts),
        },
    ]


def _parse_lab_hypotheses(
    autopsy_text: str,
    bakeoff: dict[str, Any],
    *,
    fallback: bool = True,
    known_bases: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse strict `lab_hypotheses` JSON block (2-3 items) from autopsy text, with optional deterministic fallback."""
    candidates: list[Any] = []
    txt = (autopsy_text or "").strip()
    if txt:
        for m in re.finditer(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", txt, re.DOTALL):
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and isinstance(obj.get("lab_hypotheses"), list):
                    candidates.append(obj["lab_hypotheses"])
                elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
                    candidates.append(obj)
            except ValueError:
                pass
        if not candidates:
            dec = json.JSONDecoder()
            pos = 0
            while (idx := txt.find("{", pos)) != -1:
                try:
                    obj, end = dec.raw_decode(txt, idx)
                    if isinstance(obj, dict) and isinstance(obj.get("lab_hypotheses"), list):
                        candidates.append(obj["lab_hypotheses"])
                    pos = max(idx + 1, end)
                except ValueError:
                    pos = idx + 1

    sa = bakeoff.get("A") if isinstance(bakeoff.get("A"), dict) else {}
    sb = bakeoff.get("B") if isinstance(bakeoff.get("B"), dict) else {}
    has_a, has_b = bool(sa.get("model_py_files")), bool(sb.get("model_py_files"))
    rfails = [str(x) for x in (bakeoff.get("readiness_failures") or []) if x]
    default_fail = rfails[0] if rfails else "structural_free_run_failure"
    known_lower = {str(k).strip().lower(): str(k).strip() for k in (known_bases or ()) if str(k).strip()}

    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    raw_list = candidates[-1] if candidates else []
    for idx, item in enumerate(raw_list[:3], start=1):
        if not isinstance(item, dict):
            continue
        change = str(item.get("single_mechanism_change") or item.get("mechanism_change") or "").strip()
        if not change:
            continue
        raw_id = str(item.get("id") or f"Lab_{idx}").strip()
        pid = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_id).strip("_")[:24] or f"Lab_{idx}"
        if pid in seen_ids:
            pid = f"{pid}_{idx}"
        seen_ids.add(pid)
        raw_base = str(item.get("base_charter") or "scratch").strip()
        base_u = raw_base.upper()
        if base_u == "A" and has_a:
            base = "A"
        elif base_u == "B" and has_b:
            base = "B"
        elif raw_base.lower() in known_lower:
            base = known_lower[raw_base.lower()]
        elif raw_base and raw_base.lower() != "scratch" and (raw_base.startswith("w") or raw_base.lower().startswith("lab")):
            base = raw_base
        else:
            base = "scratch"
        raw_sc = item.get("forbidden_shortcuts")
        if isinstance(raw_sc, list):
            shortcuts = [str(x).strip() for x in raw_sc if str(x).strip()]
        elif isinstance(raw_sc, str) and raw_sc.strip():
            shortcuts = [raw_sc.strip()]
        else:
            shortcuts = ["no hardcoded single-year multiplier dummies", "no holdout access"]
        parsed.append({
            "id": pid,
            "base_charter": base,
            "target_failure_code": str(item.get("target_failure_code") or default_fail).strip(),
            "single_mechanism_change": change,
            "expected_observable_signature": str(
                item.get("expected_observable_signature")
                or "Positive free_run_train_r2 and rolling-origin WAPE strictly below naive persistence."
            ).strip(),
            "forbidden_shortcuts": shortcuts,
        })

    if not fallback or len(parsed) >= 2:
        return parsed[:3]
    fallbacks = _default_lab_hypotheses(bakeoff)
    for fb in fallbacks:
        if len(parsed) >= 2:
            break
        if fb["id"] in seen_ids:
            fb = {**fb, "id": f"{fb['id']}_alt"}
        seen_ids.add(fb["id"])
        parsed.append(fb)
    return parsed[:3]


def _prototype_has_usable_artifacts(work_dir: Path) -> bool:
    """Return True only when a consortium thread emitted usable prototype fit/diagnostic data."""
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
    diag_p, model_d = work_dir / "output" / "prototype_diagnostics.json", work_dir / "model"
    has_py = any(p.stat().st_size >= 200 for p in _iter_model_py_files(model_d))
    if has_py and diag_p.is_file() and diag_p.stat().st_size > 10:
        try:
            obj = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and obj:
                return True
        except Exception:
            pass
    return False


def prepare_consortium_workspace(app_dir: Path, work_dir: Path) -> None:
    """Create an isolated prototype sandbox copying frozen Stage 1 inputs (strictly post-seal)."""
    if work_dir.exists() or work_dir.is_symlink():
        _rmtree_safe(work_dir)
    (work_dir / "model").mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(parents=True, exist_ok=True)
    src_data = app_dir / "data_collected"
    if src_data.is_dir() and not src_data.is_symlink():
        shutil.copytree(src_data, work_dir / "data_collected", symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks)
    else:
        (work_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    for rel in (Path("decision_contract.yaml"), Path("intervention_contract.yaml"), Path("model/physics_memo_critiqued.md")):
        src = app_dir / rel
        if src.is_file() and not src.is_symlink():
            shutil.copy2(src, work_dir / rel)


def prepare_lab_probe_workspace(app_dir: Path, probe_dir: Path, base_work_dir: Path | None = None) -> None:
    """Prepare an isolated post-seal Lab sandbox optionally copying base charter/probe `model/**/*.py`."""
    prepare_consortium_workspace(app_dir, probe_dir)
    if base_work_dir is not None:
        _copy_py_tree(base_work_dir / "model", probe_dir / "model")


def _entry_strict_rolling_wape(entry: dict[str, Any]) -> float | None:
    """Return strictly rolling-origin WAPE ONLY (never falling back to train_wape or free_run_train_wape)."""
    pm = entry.get("pre_holdout_metrics") if isinstance(entry.get("pre_holdout_metrics"), dict) else {}
    rep = entry.get("reported_diagnostics") if isinstance(entry.get("reported_diagnostics"), dict) else {}
    for cand in (
        _to_float_safe(pm.get("rolling_wape_matched_persistence_rows")),
        _to_float_safe(pm.get("rolling_wape")),
        _first_float_or_dict_mean(rep, "rolling_origin_wape", "rolling_wape"),
    ):
        if cand is not None:
            return cand
    if isinstance(by_fold := rep.get("rolling_origin_by_fold"), dict):
        vals = [fw for fv in by_fold.values() if isinstance(fv, dict) and (fw := _to_float_safe(fv.get("wape"))) is not None]
        if vals:
            return statistics.fmean(vals)
    return None


def _entry_primary_rolling(entry: dict[str, Any]) -> float | None:
    strict_rw = _entry_strict_rolling_wape(entry)
    if strict_rw is not None:
        return strict_rw
    pm = entry.get("pre_holdout_metrics") if isinstance(entry.get("pre_holdout_metrics"), dict) else {}
    for cand in (
        _to_float_safe(pm.get("reported_free_run_wape")),
        _to_float_safe(pm.get("train_wape")),
    ):
        if cand is not None:
            return cand
    return None


def _comparable_free_run_wape(ref_entry: dict[str, Any], probe_entry: dict[str, Any]) -> tuple[float, float] | None:
    """Return strictly comparable non-negative `(ref_wape, probe_wape)` on the same unconditioned metric."""
    r_pm = ref_entry.get("pre_holdout_metrics") if isinstance(ref_entry.get("pre_holdout_metrics"), dict) else {}
    p_pm = probe_entry.get("pre_holdout_metrics") if isinstance(probe_entry.get("pre_holdout_metrics"), dict) else {}
    r_rep = ref_entry.get("reported_diagnostics") if isinstance(ref_entry.get("reported_diagnostics"), dict) else {}
    p_rep = probe_entry.get("reported_diagnostics") if isinstance(probe_entry.get("reported_diagnostics"), dict) else {}
    if r_rep.get("filtering_used") is True or p_rep.get("filtering_used") is True:
        rw = _to_float_safe(r_pm.get("reported_free_run_wape"))
        pw = _to_float_safe(p_pm.get("reported_free_run_wape"))
    else:
        rw = _to_float_safe(r_pm.get("train_wape"))
        pw = _to_float_safe(p_pm.get("train_wape"))
    if rw is None or pw is None or rw <= 1e-6 or pw < 0.0:
        return None
    return rw, pw


def _entry_primary_r2(entry: dict[str, Any]) -> float | None:
    pm = entry.get("pre_holdout_metrics") if isinstance(entry.get("pre_holdout_metrics"), dict) else {}
    rep = entry.get("reported_diagnostics") if isinstance(entry.get("reported_diagnostics"), dict) else {}
    r2 = _first_float(rep, "free_run_train_r2", "unconditioned_free_run_r2")
    if r2 is not None:
        return r2
    return _to_float_safe(pm.get("train_r2"))


def _severe_failure_codes(entry: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for rf in (entry.get("readiness_failures") or []):
        s = str(rf)
        for pref in _SEVERE_FAILURE_PREFIXES:
            if s == pref or s.startswith(pref + ":"):
                out.add(pref)
    return out


def _is_noop_probe_vs_parent(probe: dict[str, Any], parent: dict[str, Any] | None) -> bool:
    """Return True when a Lab probe leaves all present core metrics byte-identical (<=1e-6) to its base charter (#562 #1)."""
    if not isinstance(parent, dict) or not probe.get("evidence_available") or not parent.get("evidence_available"):
        return False
    p_pm = probe.get("pre_holdout_metrics") if isinstance(probe.get("pre_holdout_metrics"), dict) else {}
    b_pm = parent.get("pre_holdout_metrics") if isinstance(parent.get("pre_holdout_metrics"), dict) else {}
    p_rep = probe.get("reported_diagnostics") if isinstance(probe.get("reported_diagnostics"), dict) else {}
    b_rep = parent.get("reported_diagnostics") if isinstance(parent.get("reported_diagnostics"), dict) else {}
    pairs = [
        (_to_float_safe(p_pm.get("train_wape")), _to_float_safe(b_pm.get("train_wape"))),
        (_entry_strict_rolling_wape(probe), _entry_strict_rolling_wape(parent)),
        (_entry_primary_r2(probe), _entry_primary_r2(parent)),
        (_to_float_safe(p_rep.get("benchmark_pass_rate")), _to_float_safe(b_rep.get("benchmark_pass_rate"))),
    ]
    compared = [(pv, bv) for pv, bv in pairs if pv is not None and bv is not None]
    if len(compared) < 2:
        return False
    return all(abs(pv - bv) <= 1e-6 for pv, bv in compared)


def _probe_improved_enough(
    baseline_entries: list[dict[str, Any]],
    wave_entries: list[dict[str, Any]],
    *,
    parent_entries: list[dict[str, Any]] | None = None,
    min_rel_gain: float = 0.15,
    min_abs_r2_gain: float = 0.05,
) -> tuple[bool, str]:
    """Return `(improved, reason)` when a non-regressing active Wave probe improves rolling WAPE, SSE, benchmarks, or readiness failures."""
    valid_wave = [e for e in wave_entries if e.get("evidence_available")]
    if not valid_wave:
        return False, "no_usable_wave_probes"
    valid_base = [e for e in baseline_entries if e.get("evidence_available")]
    if not valid_base:
        return True, "produced_usable_evidence"

    base_min_fail = min(len(e.get("readiness_failures") or []) for e in valid_base)
    base_severe_union = set().union(*(_severe_failure_codes(e) for e in valid_base))
    base_rolls = [v for e in valid_base if (v := _entry_strict_rolling_wape(e)) is not None]
    base_r2s = [v for e in valid_base if (v := _entry_primary_r2(e)) is not None]
    base_by_id: dict[str, tuple[dict[str, Any], bool]] = {}
    for e in valid_base:
        for bk in (e.get("charter"), e.get("probe_key"), e.get("hypothesis_id")):
            if bk:
                base_by_id[str(bk).strip().lower()] = (e, True)
    for e in (parent_entries or ()):
        if isinstance(e, dict) and e.get("evidence_available"):
            for bk in (e.get("charter"), e.get("probe_key"), e.get("hypothesis_id")):
                if bk and str(bk).strip().lower() not in base_by_id:
                    base_by_id[str(bk).strip().lower()] = (e, False)
    non_regressing_wave: list[tuple[dict[str, Any], dict[str, Any] | None, bool]] = []
    n_noop = 0
    for p in valid_wave:
        hyp = p.get("hypothesis") if isinstance(p.get("hypothesis"), dict) else {}
        rep = p.get("reported_diagnostics") if isinstance(p.get("reported_diagnostics"), dict) else {}
        parent_key = str(hyp.get("base_charter") or rep.get("parent_charter") or "").strip().lower()
        hit = base_by_id.get(parent_key)
        parent_e, is_base_parent = hit if hit is not None else (None, False)
        if p.get("is_noop_probe") or _is_noop_probe_vs_parent(p, parent_e):
            p["is_noop_probe"] = True
            n_noop += 1
            continue
        if parent_e is not None:
            p_f = len(parent_e.get("readiness_failures") or [])
            max_allowed_fails = p_f if is_base_parent else min(p_f, base_min_fail)
            allowed_severe = _severe_failure_codes(parent_e) if is_base_parent else (_severe_failure_codes(parent_e) & base_severe_union)
        else:
            max_allowed_fails, allowed_severe = base_min_fail, base_severe_union
        if len(p.get("readiness_failures") or []) > max_allowed_fails:
            continue
        p_sev = _severe_failure_codes(p)
        if p_sev - allowed_severe:
            continue
        non_regressing_wave.append((p, parent_e, is_base_parent))
    if not non_regressing_wave:
        if n_noop == len(valid_wave):
            return False, "all_wave_probes_noop"
        return False, "regressed_or_severe_new_failure"

    for p, parent_e, is_base_parent in non_regressing_wave:
        if parent_e is not None:
            p_f = len(parent_e.get("readiness_failures") or [])
            ref_fails = p_f if is_base_parent else min(p_f, base_min_fail)
        else:
            ref_fails = base_min_fail
        cur_fails = len(p.get("readiness_failures") or [])
        if cur_fails < ref_fails:
            return True, f"resolved_readiness_failures:{ref_fails}->{cur_fails}"

    for p, parent_e, is_base_parent in non_regressing_wave:
        if parent_e is not None:
            p_roll = _entry_strict_rolling_wape(p)
            ref_roll = _entry_strict_rolling_wape(parent_e)
            if not is_base_parent and ref_roll is not None and base_rolls:
                ref_roll = min(ref_roll, min(base_rolls))
            if p_roll is not None and ref_roll is not None and ref_roll > 1e-6 and ((ref_roll - p_roll) / ref_roll) >= min_rel_gain:
                return True, f"rolling_wape_improved:{ref_roll:.3f}->{p_roll:.3f}"

    non_reg_list = [p for p, _, _ in non_regressing_wave]
    wave_rolls = [v for e in non_reg_list if (v := _entry_strict_rolling_wape(e)) is not None]
    if base_rolls and wave_rolls:
        b_roll, w_roll = min(base_rolls), min(wave_rolls)
        if b_roll > 1e-6 and ((b_roll - w_roll) / b_roll) >= min_rel_gain:
            return True, f"rolling_wape_improved:{b_roll:.3f}->{w_roll:.3f}"

    for p, parent_e, is_base_parent in non_regressing_wave:
        if parent_e is not None:
            p_r2 = _entry_primary_r2(p)
            ref_r2 = _entry_primary_r2(parent_e)
            if not is_base_parent and ref_r2 is not None and base_r2s:
                ref_r2 = max(ref_r2, max(base_r2s))
            if p_r2 is not None and ref_r2 is not None:
                abs_gain = p_r2 - ref_r2
                rel_sse_reduction = abs_gain / max(1.0 - ref_r2, 1e-6)
                if abs_gain >= min_abs_r2_gain and rel_sse_reduction >= min_rel_gain:
                    return True, f"free_run_r2_improved:{ref_r2:.3f}->{p_r2:.3f}"

    wave_r2s = [v for e in non_reg_list if (v := _entry_primary_r2(e)) is not None]
    if base_r2s and wave_r2s:
        b_r2, w_r2 = max(base_r2s), max(wave_r2s)
        abs_gain = w_r2 - b_r2
        rel_sse_reduction = abs_gain / max(1.0 - b_r2, 1e-6)
        if abs_gain >= min_abs_r2_gain and rel_sse_reduction >= min_rel_gain:
            return True, f"free_run_r2_improved:{b_r2:.3f}->{w_r2:.3f}"

    # Also recognize substantial (>=20%) apples-to-apples non-negative free-run WAPE reduction
    # strictly when rolling WAPE exists on both sides and did not regress by >10% (clamped to baseline).
    for p, parent_e, is_base_parent in non_regressing_wave:
        p_roll = _entry_strict_rolling_wape(p)
        ref_roll = _entry_strict_rolling_wape(parent_e) if parent_e is not None else None
        if ref_roll is None and base_rolls:
            ref_roll = min(base_rolls)
        elif not is_base_parent and ref_roll is not None and base_rolls:
            ref_roll = min(ref_roll, min(base_rolls))
        if ref_roll is None or p_roll is None or p_roll > max(1.10 * ref_roll, ref_roll + 1e-6):
            continue
        ref_candidates = [parent_e] if (parent_e is not None and is_base_parent) else ([parent_e] + valid_base if parent_e is not None else valid_base)
        pairs = [pair for ref_e in ref_candidates if (pair := _comparable_free_run_wape(ref_e, p)) is not None]
        if not pairs:
            continue
        ref_wape = min(rw for rw, _ in pairs)
        p_wape = pairs[0][1]
        if ((ref_wape - p_wape) / ref_wape) >= max(0.20, min_rel_gain):
            return True, f"free_run_wape_improved:{ref_wape:.3f}->{p_wape:.3f}"

    # Also recognize substantial target-mode benchmark improvement when the probe did not collapse (#562 #1)
    for p, parent_e, _ in non_regressing_wave:
        hyp = p.get("hypothesis") if isinstance(p.get("hypothesis"), dict) else {}
        tfc = str(hyp.get("target_failure_code") or "").strip().lower()
        if "benchmark" not in tfc or parent_e is None:
            continue
        p_rep = p.get("reported_diagnostics") if isinstance(p.get("reported_diagnostics"), dict) else {}
        b_rep = parent_e.get("reported_diagnostics") if isinstance(parent_e.get("reported_diagnostics"), dict) else {}
        pb = _to_float_safe(p_rep.get("benchmark_pass_rate"))
        bb = _to_float_safe(b_rep.get("benchmark_pass_rate"))
        p_tw = _to_float_safe((p.get("pre_holdout_metrics") or {}).get("train_wape"))
        p_r2 = _entry_primary_r2(p)
        if (
            pb is not None and bb is not None and pb - bb >= 0.15
            and (bb <= 1e-6 or ((pb - bb) / bb) >= 0.30)
            and (p_tw is None or p_tw <= 0.50)
            and (p_r2 is None or p_r2 >= -1.0)
        ):
            return True, f"benchmark_pass_rate_improved:{bb:.3f}->{pb:.3f}"

    return False, "plateau_below_15pct_gain"


def _plan_wave2_with_autopsy(
    orch: Any,
    instruction: str,
    bakeoff: dict[str, Any],
    wave1_probes: list[dict[str, Any]],
    *,
    timeout_s: int,
) -> list[dict[str, Any]]:
    """Ask the independent read-only critic to synthesize 2 Wave-2 probes from Wave-1 evidence (fallback to deterministic)."""
    compact = {
        "round1_readiness_failures": list(bakeoff.get("readiness_failures") or []),
        "wave1_probes": [
            {
                "probe_key": p.get("probe_key"),
                "hypothesis_id": p.get("hypothesis_id"),
                "work_dir": p.get("work_dir"),
                "evidence_available": p.get("evidence_available"),
                "single_mechanism_change": (p.get("hypothesis") or {}).get("single_mechanism_change"),
                "train_wape": (p.get("pre_holdout_metrics") or {}).get("train_wape"),
                "train_r2": (p.get("pre_holdout_metrics") or {}).get("train_r2"),
                "free_run_train_r2": (p.get("reported_diagnostics") or {}).get("free_run_train_r2"),
                "rolling_wape": (p.get("pre_holdout_metrics") or {}).get("rolling_wape"),
                "rolling_to_train_ratio": (
                    round(float((p.get("pre_holdout_metrics") or {})["rolling_wape"]) / max(float((p.get("pre_holdout_metrics") or {})["train_wape"]), 1e-6), 2)
                    if (_to_float_safe((p.get("pre_holdout_metrics") or {}).get("rolling_wape")) is not None and _to_float_safe((p.get("pre_holdout_metrics") or {}).get("train_wape")) is not None)
                    else None
                ),
                "hindsight_overfit_warning": bool(
                    _to_float_safe((p.get("pre_holdout_metrics") or {}).get("rolling_wape")) is not None
                    and _to_float_safe((p.get("pre_holdout_metrics") or {}).get("train_wape")) is not None
                    and float((p.get("pre_holdout_metrics") or {})["rolling_wape"]) > 2.5 * max(float((p.get("pre_holdout_metrics") or {})["train_wape"]), 0.05)
                ),
                "naive_persistence_wape": (p.get("pre_holdout_metrics") or {}).get("naive_persistence_wape"),
                "rolling_beats_persistence": (p.get("pre_holdout_metrics") or {}).get("rolling_beats_persistence"),
                "benchmark_pass_rate": (p.get("reported_diagnostics") or {}).get("benchmark_pass_rate"),
                "readiness_failures": p.get("readiness_failures"),
                "advisory_hygiene_warnings": p.get("hygiene_warnings"),
            }
            for p in wave1_probes
        ],
    }
    imgs = [str(p["diagnostic_png"]) for p in wave1_probes if p.get("diagnostic_png") and Path(str(p["diagnostic_png"])).is_file()]
    known_bases = {
        str(k)
        for p in wave1_probes
        for k in (p.get("probe_key"), p.get("hypothesis_id"), p.get("charter"))
        if k
    }
    w1_kw: dict[str, Any] = {
        "stage_label": "stage2a_lab_wave1_autopsy",
        "images": imgs,
        "budget": 1.5,
        "home_suffix": "_lab_w1_autopsy",
    }
    if _accepts_kwarg(orch._run_guarded_critic, "timeout_s"):
        w1_kw["timeout_s"] = min(180, max(45, int(timeout_s)))
    try:
        res, _, _ = orch._run_guarded_critic(
            "stage2a_lab_wave1_autopsy",
            STAGE2A_LAB_WAVE1_AUTOPSY_PROMPT.format(
                instruction=instruction,
                wave1_summary_json=json.dumps(compact, indent=2),
            ),
            **w1_kw,
        )
        raw_txt = str(res.get("final_text") or "").strip()
        if raw_txt:
            try:
                arch_dir = getattr(orch, "log_dir", None)
                if arch_dir is not None:
                    (Path(arch_dir) / "consortium" / "lab" / "wave1_autopsy.txt").write_text(raw_txt + "\n", encoding="utf-8")
            except OSError:
                pass
            parsed = _parse_lab_hypotheses(raw_txt, bakeoff, fallback=False, known_bases=known_bases)[:2]
            if len(parsed) >= 2:
                return parsed
    except Exception:
        pass
    return _build_wave2_hypotheses(wave1_probes)


def _build_wave2_hypotheses(wave1_probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize 2 targeted Wave-2 probes combining the strongest Wave-1 mechanisms to close remaining failures."""
    ranked = sorted(
        [p for p in wave1_probes if p.get("evidence_available")] or wave1_probes,
        key=_prototype_rank_key,
    )
    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else None
    rem1 = list(top1.get("readiness_failures") or ["remaining_structural_failure"])
    h1_change = str((top1.get("hypothesis") or {}).get("single_mechanism_change") or "Wave-1 top mechanism")
    h2_change = str((top2.get("hypothesis") or {}).get("single_mechanism_change") or "") if top2 else ""
    hyg1 = list(top1.get("overfit_hack_flags") or [])
    hyg_note = " Remove any hardcoded calendar-year multiplier flagged in Wave 1 and source forcing strictly from data_collected/." if hyg1 else ""

    hyps = [
        {
            "id": "Lab_W2_1",
            "base_charter": str(top1.get("charter") or "scratch"),
            "base_work_dir": str(top1.get("work_dir") or ""),
            "target_failure_code": rem1[0],
            "single_mechanism_change": (
                f"Start from Wave-1 lead `{top1.get('charter')}` (retained fix: {h1_change}) and resolve its remaining "
                f"readiness failure(s) ({', '.join(rem1[:3])})"
                + (f", integrating the complementary insight from `{top2.get('charter')}` ({h2_change})." if h2_change else ".")
                + hyg_note
            ),
            "expected_observable_signature": "Clear all remaining pre-holdout readiness failures (positive R2, rolling WAPE < persistence, amplitude and benchmarks passing).",
            "forbidden_shortcuts": ["no hardcoded single-year multiplier dummies", "no observation-noise inflation", "no holdout access"],
        },
        {
            "id": "Lab_W2_2",
            "base_charter": str(top2.get("charter") if (top2 and top2.get("model_py_files")) else top1.get("charter") or "scratch"),
            "base_work_dir": str(top2.get("work_dir") if (top2 and top2.get("model_py_files")) else top1.get("work_dir") or ""),
            "target_failure_code": rem1[-1],
            "single_mechanism_change": (
                f"Test an orthogonal synthesis repairing `{rem1[-1]}` (e.g. process-noise / heterogeneity / step-size refinement) "
                f"while preserving the empirical forcing improvements from Wave-1 lead `{top1.get('charter')}`." + hyg_note
            ),
            "expected_observable_signature": "Improve rolling-origin WAPE and external benchmark pass rate >= 0.50 without calendar hacks.",
            "forbidden_shortcuts": ["no hardcoded single-year multiplier dummies", "no observation-noise inflation", "no holdout access"],
        },
    ]
    return hyps


def _format_negative_result_ledger(scoreboard: dict[str, Any]) -> str:
    """Format a concise Markdown negative-result ledger when Upfront Lab plateaus or reaches wave cap."""
    lines = [
        "",
        "---",
        "",
        "## Upfront Experimentation Lab — Negative-Result Ledger (`lab_unresolved_mechanisms = true`)",
        f"- **Status:** `{scoreboard.get('status')}` (`{scoreboard.get('stop_reason')}`), "
        f"waves={scoreboard.get('waves_executed')}, probes={scoreboard.get('n_probes_run')}, "
        f"wall={scoreboard.get('lab_wall_seconds')}s, cost=${scoreboard.get('lab_cost_usd', 0.0):.2f}, "
        f"holdout_looks={scoreboard.get('holdout_looks', 0)}.",
        "- **Directive for Stage 2a:** Do NOT re-try already-falsified dead ends below. Address unresolved structural failures directly or abstain honestly if data cannot identify the mechanism.",
        "",
        "| Probe | Wave | Base | Train R2 | Rolling WAPE | Beats Pers. | Readiness Failures | Hygiene Warnings |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pid, p in (scoreboard.get("probes") or {}).items():
        pm = p.get("pre_holdout_metrics") or {}
        r2 = _entry_primary_r2(p)
        rw = _entry_strict_rolling_wape(p)
        bp = pm.get("rolling_beats_persistence")
        rf = ", ".join((p.get("readiness_failures") or [])[:3]) or "none"
        hw = str(len(p.get("overfit_hack_flags") or []))
        r2_s = f"{r2:.3f}" if r2 is not None else "n/a"
        rw_s = f"{rw:.3f}" if rw is not None else "n/a"
        bp_s = "yes" if bp is True else ("no" if bp is False else "n/a")
        base_s = str((p.get("hypothesis") or {}).get("base_charter") or "?")
        lines.append(f"| `{pid}` | {p.get('lab_wave', 1)} | `{base_s}` | {r2_s} | {rw_s} | {bp_s} | {rf} | {hw} |")
    return "\n".join(lines) + "\n"


def _call_builder_lab(orch: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    if _accepts_kwarg(orch._call_builder, "force_budget"):
        kwargs["force_budget"] = True
    if _accepts_kwarg(orch._call_builder, "disallowed_tools") and "disallowed_tools" not in kwargs:
        kwargs["disallowed_tools"] = ("Agent",)
    return orch._call_builder(*args, **kwargs)


def _call_peer_lab(orch: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    if _accepts_kwarg(orch._call_peer_builder, "force_budget"):
        kwargs["force_budget"] = True
    return orch._call_peer_builder(*args, **kwargs)


def _provider_budget_enforcement_note(orch: Any, probe_budget: float) -> dict[str, Any]:
    builder_prov = str(getattr(orch.cfg, "builder", "claude") or "claude").lower()
    peer_prov = str(getattr(orch.cfg, "critic", "codex") or "codex").lower()
    builder_force = _accepts_kwarg(orch._call_builder, "force_budget")
    peer_force = _accepts_kwarg(orch._call_peer_builder, "force_budget")
    return {
        "probe_budget_usd": probe_budget,
        "lab_spend_cap_usd": _LAB_SPEND_CAP_USD,
        "builder_provider": builder_prov,
        "peer_provider": peer_prov,
        "builder_cli_budget_enforced": bool(builder_prov == "claude" and builder_force),
        "peer_cli_budget_enforced": bool(peer_prov == "claude" and peer_force),
        "host_pre_wave_spend_reservation": True,
        "note": (
            f"Host reserves probe budgets (${probe_budget:.2f}/probe) against the ${_LAB_SPEND_CAP_USD:.2f} Lab cap before each wave; "
            "Claude CLI enforces per-probe --max-budget-usd via force_budget=True, while Codex CLI lacks a native USD budget flag "
            "and is bounded by wall-clock timeout plus host pre-wave spend reservation."
        ),
    }


def run_upfront_lab(
    orch: Any,
    instruction: str,
    *,
    work_a: Path,
    work_b: Path,
    bakeoff: dict[str, Any],
    autopsy_md: str,
    budget_scale: float = 1.0,
    sandbox_root: Path | None = None,
    baseline_data_hashes: dict[str, str] | None = None,
    _runner_failures_out: list[bool] | None = None,
) -> dict[str, Any]:
    """Run conditional fast-probe Upfront Experimentation Lab (<= 2 waves, <= 1500s wall, holdout_looks = 0)."""
    max_rounds = min(2, max(0, int(getattr(orch.cfg, "max_upfront_lab_rounds", 1))))
    probe_budget = round(_LAB_PROBE_BUDGET_USD, 2)
    budget_note = _provider_budget_enforcement_note(orch, probe_budget)
    if not getattr(orch.cfg, "enable_upfront_lab", True) or max_rounds < 1 or not bakeoff.get("needs_upfront_lab"):
        return {
            "triggered": False, "status": "skipped",
            "stop_reason": "round1_ready" if not bakeoff.get("needs_upfront_lab") else "disabled",
            "waves_executed": 0, "n_probes_run": 0,
            "winning_probe_id": None, "winning_hypothesis_id": None,
            "winning_work_dir": None, "winning_archive_dir": None, "winning_model_dir": None,
            "best_probe_id": None,
            "lab_unresolved_mechanisms": False, "lab_wall_seconds": 0.0, "lab_cost_usd": 0.0,
            "holdout_looks": int(orch._seal_mgr.load_ledger().get("holdout_looks", 0)) if hasattr(orch, "_seal_mgr") else 0,
            "provider_budget_enforcement": budget_note,
            "hygiene_warnings": {}, "waves": [], "probes": {},
        }

    if baseline_data_hashes is None and getattr(orch, "_seal_active", False):
        baseline_data_hashes = hash_tree_recursive(orch.app_dir / "data_collected")

    lab_t0 = time.monotonic()
    lab_deadline = lab_t0 + _LAB_WALL_CAP_S
    run_rem_init = orch._remaining_run_s() if hasattr(orch, "_remaining_run_s") else None
    if run_rem_init is not None:
        lab_deadline = min(lab_deadline, lab_t0 + max(0.0, float(run_rem_init) - 180.0))

    def _lab_remaining_s() -> float:
        rem = lab_deadline - time.monotonic()
        if hasattr(orch, "_remaining_run_s"):
            rr = orch._remaining_run_s()
            if rr is not None:
                rem = min(rem, max(0.0, float(rr) - 180.0))
        return max(0.0, rem)

    def _probe_timeout_s() -> int:
        rem = _lab_remaining_s()
        tmo = min(_LAB_PROBE_TIMEOUT_S, max(1, int(rem)))
        if getattr(orch.cfg, "consortium_timeout_s", None):
            tmo = min(tmo, max(1, int(orch.cfg.consortium_timeout_s)))
        return max(1, tmo)

    cost_before = compute_exact_total_cost(orch.stages, orch.cfg.builder)[2]
    state_dir = getattr(orch, "state_dir", None)
    if sandbox_root is not None and (state_dir is None or not _is_within_dir(sandbox_root, state_dir)):
        cons_root = sandbox_root
    else:
        cons_root = _create_isolated_consortium_root("v3_upfront_lab_")
    cfg_base = state_dir if state_dir is not None else cons_root
    arch_lab_dir = orch.log_dir / "consortium" / "lab"
    arch_lab_dir.mkdir(parents=True, exist_ok=True)

    baseline_entries = [e for e in (bakeoff.get("A"), bakeoff.get("B")) if isinstance(e, dict)]
    all_probes: dict[str, dict[str, Any]] = {}
    waves_log: list[dict[str, Any]] = []
    hygiene_map: dict[str, list[str]] = {}
    lab_runner_failures: list[bool] = []
    runner_lock = threading.Lock()
    spend_lock = threading.Lock()
    status = "plateau_or_cap"
    stop_reason = "max_waves_reached"
    winning_probe: dict[str, Any] | None = None

    wave_hyps = _parse_lab_hypotheses(autopsy_md, bakeoff)
    for wave in range(1, max_rounds + 1):
        lab_rem = _lab_remaining_s()
        if lab_rem < 120.0:
            stop_reason = "lab_wall_cap"
            break
        cost_so_far = max(0.0, round(compute_exact_total_cost(orch.stages, orch.cfg.builder)[2] - cost_before, 4))
        rem_spend = round(_LAB_SPEND_CAP_USD - cost_so_far, 4)
        max_affordable = int(math.floor((rem_spend + 1e-9) / probe_budget))
        if max_affordable < 1:
            stop_reason = "lab_spend_cap"
            break

        raw_batch = wave_hyps[:3] if wave == 1 else wave_hyps[:2]
        batch = raw_batch[:max_affordable]
        wave_committed = {"usd": cost_so_far + len(batch) * probe_budget}
        probe_specs: list[tuple[int, str, str, dict[str, Any], Path, Path | None, str]] = []
        prior_note = ""
        if wave > 1:
            prior_summaries = [
                f"- `{pid}`: R2={_entry_primary_r2(p)}, roll_wape={_entry_strict_rolling_wape(p)}, failures={p.get('readiness_failures')}"
                for pid, p in all_probes.items()
            ]
            prior_note = "\n## Wave-1 Probe Findings\n" + "\n".join(prior_summaries) + "\n"

        for idx, hyp in enumerate(batch, start=1):
            raw_hyp_id = str(hyp.get("id") or f"Lab_{idx}").strip()
            safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_hyp_id).strip("_")[:24] or f"probe_{idx}"
            host_key = f"w{wave}_p{idx}_{safe_slug}"
            probe_dir = cons_root / f"lab_{host_key}"
            base_dir: Path | None = None
            raw_bc = str(hyp.get("base_charter") or "").strip()
            if hyp.get("base_work_dir") and Path(str(hyp["base_work_dir"])).is_dir():
                base_dir = Path(str(hyp["base_work_dir"]))
            elif raw_bc in all_probes and Path(str(all_probes[raw_bc].get("work_dir") or "")).is_dir():
                base_dir = Path(str(all_probes[raw_bc]["work_dir"]))
            elif raw_bc == "A":
                base_dir = work_a
            elif raw_bc == "B":
                base_dir = work_b
            else:
                for p_entry in all_probes.values():
                    if str(p_entry.get("hypothesis_id") or "").lower() == raw_bc.lower() and Path(str(p_entry.get("work_dir") or "")).is_dir():
                        base_dir = Path(str(p_entry["work_dir"]))
                        break
            prepare_lab_probe_workspace(orch.app_dir, probe_dir, base_dir)
            prompt = STAGE2A_UPFRONT_LAB_PROMPT.format(
                probe_id=host_key,
                wave=wave,
                work_dir=str(probe_dir),
                instruction=instruction,
                base_charter=str(hyp.get("base_charter") or "scratch"),
                target_failure_code=str(hyp.get("target_failure_code") or "structural_failure"),
                single_mechanism_change=str(hyp.get("single_mechanism_change") or ""),
                expected_observable_signature=str(hyp.get("expected_observable_signature") or ""),
                forbidden_shortcuts="; ".join(hyp.get("forbidden_shortcuts") or []),
                prior_findings_note=prior_note,
            )
            probe_specs.append((idx, host_key, raw_hyp_id, hyp, probe_dir, base_dir, prompt))

        def _exec_probe(
            idx: int, host_key: str, probe_dir: Path, base_dir: Path | None, prompt: str,
        ) -> None:
            tag = f"stage2a_upfront_lab_{host_key}"
            sid = f"lab_{host_key}"
            # Route 1 builder + 2 peer probes per 3-probe wave (v4.8.2): peer/Codex finishes short
            # prototypes reliably in ~5m while Claude builder uses 720s timeout + disallowed Agent tool.
            use_peer = (idx in (2, 3))
            cur_tmo = _probe_timeout_s()
            if use_peer:
                try:
                    res = _call_peer_lab(
                        orch, tag, prompt, cwd=probe_dir, budget=probe_budget, timeout_s=cur_tmo, session_id=sid,
                    )
                    with runner_lock:
                        lab_runner_failures.append(_runner_failed(res))
                except Exception as exc:
                    print(f"[v3] WARNING: upfront lab probe {tag} raised {type(exc).__name__}: {exc}", flush=True)
                    with runner_lock:
                        lab_runner_failures.append(True)
                    orch._record_stage(
                        tag, {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                        role="builder", session_id=sid, cumulative_session=False,
                    )
                if (
                    not _prototype_has_usable_artifacts(probe_dir)
                    and getattr(orch.cfg, "enable_consortium_b_fallback", True)
                    and _lab_remaining_s() >= 120.0
                ):
                    can_afford_fb = False
                    with spend_lock:
                        cur_spent = max(0.0, compute_exact_total_cost(orch.stages, orch.cfg.builder)[2] - cost_before)
                        if (
                            cur_spent + probe_budget <= _LAB_SPEND_CAP_USD + 1e-9
                            and wave_committed["usd"] + probe_budget <= _LAB_SPEND_CAP_USD + 1e-9
                        ):
                            wave_committed["usd"] += probe_budget
                            can_afford_fb = True
                    if can_afford_fb:
                        fb_tag = f"{tag}_fallback"
                        fb_sid = f"{sid}_fallback"
                        prepare_lab_probe_workspace(orch.app_dir, probe_dir, base_dir)
                        fb_tmo = _probe_timeout_s()
                        try:
                            fb_res = _call_builder_lab(
                                orch, fb_tag, prompt, resume=False, budget=probe_budget, timeout_s=fb_tmo,
                                cwd=probe_dir, cfg_dir_override=cfg_base / f"{orch.cfg.builder}_{fb_sid}",
                                session_id=fb_sid, track_main_cap=False, effort="low",
                            )
                            with runner_lock:
                                lab_runner_failures.append(_runner_failed(fb_res))
                        except Exception as exc:
                            print(f"[v3] WARNING: upfront lab probe {fb_tag} raised {type(exc).__name__}: {exc}", flush=True)
                            with runner_lock:
                                lab_runner_failures.append(True)
                            orch._record_stage(
                                fb_tag, {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                                role="builder", session_id=fb_sid, cumulative_session=False,
                            )
            else:
                try:
                    res = _call_builder_lab(
                        orch, tag, prompt, resume=False, budget=probe_budget, timeout_s=cur_tmo,
                        cwd=probe_dir, cfg_dir_override=cfg_base / f"{orch.cfg.builder}_{sid}",
                        session_id=sid, track_main_cap=False, effort="low",
                    )
                    with runner_lock:
                        lab_runner_failures.append(_runner_failed(res))
                except Exception as exc:
                    print(f"[v3] WARNING: upfront lab probe {tag} raised {type(exc).__name__}: {exc}", flush=True)
                    with runner_lock:
                        lab_runner_failures.append(True)
                    orch._record_stage(
                        tag, {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                        role="builder", session_id=sid, cumulative_session=False,
                    )

        max_workers = max(1, min(3, len(probe_specs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_exec_probe, idx, hkey, pdir, bdir, pr) for idx, hkey, _, _, pdir, bdir, pr in probe_specs]
            for fut in futs:
                fut.result()

        _verify_seal_integrity(orch, baseline_data_hashes, phase=f"upfront_lab_wave{wave}")

        wave_entries: list[dict[str, Any]] = []
        for _, host_key, raw_hyp_id, hyp, pdir, _, _ in probe_specs:
            try:
                sc = _score_single_prototype(pdir, host_key)
                sc.pop("_grid_rows", None)
            except Exception as exc:
                print(f"[v3] WARNING: scoring upfront lab probe {host_key} raised {type(exc).__name__}: {exc}", flush=True)
                sc = {
                    "charter": host_key,
                    "work_dir": str(pdir),
                    "model_py_files": [],
                    "diagnostics_present": False,
                    "fit_csv_present": False,
                    "diagnostic_png": None,
                    "pre_holdout_metrics": {},
                    "reported_diagnostics": {},
                    "evidence_available": False,
                    "noise_sponge_collapse": False,
                    "hygiene_warnings": [],
                    "overfit_hack_flags": [],
                    "readiness_failures": [f"probe_scoring_error:{type(exc).__name__}"],
                    "ready_for_calibration": False,
                    "disqualification_reasons": [f"probe_scoring_error:{type(exc).__name__}: {exc}"],
                    "eligible_winner": False,
                }
            hyg = list(sc.get("hygiene_warnings") or sc.get("overfit_hack_flags") or [])
            sc["probe_key"] = host_key
            sc["hypothesis_id"] = raw_hyp_id
            sc["overfit_hack_flags"] = hyg
            sc["hygiene_warnings"] = hyg
            sc["lab_wave"] = wave
            sc["hypothesis"] = hyp
            if hyg:
                hygiene_map[host_key] = hyg
            probe_arch_dir = arch_lab_dir / host_key
            sc["archive_dir"] = str(probe_arch_dir)
            try:
                _archive_prototype_artifacts(pdir, probe_arch_dir, summary=sc)
            except OSError:
                pass
            all_probes[host_key] = sc
            wave_entries.append(sc)

        ready_list = [p for p in wave_entries if p.get("eligible_winner") and p.get("ready_for_calibration")]
        prior_probes = [v for k, v in all_probes.items() if k not in {hkey for _, hkey, _, _, _, _, _ in probe_specs}]
        # Annotate zero-effect no-op probes before scoring & best_probe_id ranking (#562 #1)
        _ref_lookup: dict[str, dict[str, Any]] = {}
        for _re in [*baseline_entries, *prior_probes]:
            for _rk in (_re.get("charter"), _re.get("probe_key"), _re.get("hypothesis_id")):
                if _rk:
                    _ref_lookup[str(_rk).strip().lower()] = _re
        for _wp in wave_entries:
            _whyp = _wp.get("hypothesis") if isinstance(_wp.get("hypothesis"), dict) else {}
            _wpar = _ref_lookup.get(str(_whyp.get("base_charter") or "").strip().lower())
            if _is_noop_probe_vs_parent(_wp, _wpar):
                _wp["is_noop_probe"] = True
                _whyg = list(_wp.get("hygiene_warnings") or [])
                if "no_op_identical_to_base" not in _whyg:
                    _whyg.append("no_op_identical_to_base")
                    _wp["hygiene_warnings"] = _whyg
                    hygiene_map[str(_wp.get("probe_key") or "")] = _whyg
        improved, imp_reason = _probe_improved_enough(baseline_entries, wave_entries, parent_entries=prior_probes)
        waves_log.append({
            "wave": wave,
            "probe_ids": [hkey for _, hkey, _, _, _, _, _ in probe_specs],
            "hypothesis_ids": [rhid for _, _, rhid, _, _, _, _ in probe_specs],
            "hypotheses": batch,
            "n_ready": len(ready_list),
            "improved_over_baseline": improved,
            "improvement_reason": imp_reason,
        })

        if ready_list:
            winning_probe = min(ready_list, key=_prototype_rank_key)
            status = "ready"
            stop_reason = f"wave{wave}_probe_ready:{winning_probe['probe_key']}"
            break

        if wave >= max_rounds:
            status = "plateau_or_cap"
            stop_reason = "max_waves_reached"
            break

        if not improved:
            status = "plateau_or_cap"
            stop_reason = imp_reason
            break

        w1_autopsy_rem = _lab_remaining_s()
        if w1_autopsy_rem >= 180.0:
            wave_hyps = _plan_wave2_with_autopsy(
                orch, instruction, bakeoff, wave_entries, timeout_s=int(min(180.0, w1_autopsy_rem - 120.0)),
            )
        else:
            wave_hyps = _build_wave2_hypotheses(wave_entries)

    ranked_all = sorted(all_probes.values(), key=_prototype_rank_key) if all_probes else []
    best_probe = winning_probe or (ranked_all[0] if ranked_all else None)
    win_archive_dir: str | None = None
    win_model_dir: str | None = None
    if winning_probe is not None:
        win_archive_dir = str(winning_probe.get("archive_dir") or (arch_lab_dir / str(winning_probe["probe_key"])))
        win_model_dst = orch.app_dir / "model" / "lab_winning_probe"
        try:
            if win_model_dst.exists() or win_model_dst.is_symlink():
                _rmtree_safe(win_model_dst)
            _copy_py_tree(Path(str(winning_probe["work_dir"])) / "model", win_model_dst)
            if win_model_dst.is_dir():
                win_model_dir = str(win_model_dst)
        except OSError:
            pass

    lab_wall_s = round(time.monotonic() - lab_t0, 1)
    lab_cost_usd = round(compute_exact_total_cost(orch.stages, orch.cfg.builder)[2] - cost_before, 4)
    holdout_looks = int(orch._seal_mgr.load_ledger().get("holdout_looks", 0)) if hasattr(orch, "_seal_mgr") else 0

    scoreboard: dict[str, Any] = {
        "triggered": True,
        "status": status,
        "stop_reason": stop_reason,
        "waves_executed": len(waves_log),
        "n_probes_run": len(all_probes),
        "winning_probe_id": str(winning_probe["probe_key"]) if winning_probe else None,
        "winning_hypothesis_id": str(winning_probe["hypothesis_id"]) if winning_probe else None,
        "winning_work_dir": str(winning_probe["work_dir"]) if winning_probe else None,
        "winning_archive_dir": win_archive_dir,
        "winning_model_dir": win_model_dir,
        "best_probe_id": str(best_probe["probe_key"]) if best_probe else None,
        "lab_unresolved_mechanisms": bool(winning_probe is None),
        "lab_wall_seconds": lab_wall_s,
        "lab_cost_usd": lab_cost_usd,
        "holdout_looks": holdout_looks,
        "provider_budget_enforcement": budget_note,
        "hygiene_warnings": hygiene_map,
        "waves": waves_log,
        "probes": all_probes,
    }

    sb_txt = json.dumps(scoreboard, indent=2)
    try:
        (arch_lab_dir / "lab_scoreboard.json").write_text(sb_txt, encoding="utf-8")
        (orch.app_dir / "model" / "lab_scoreboard.json").write_text(sb_txt, encoding="utf-8")
        if winning_probe is not None:
            (orch.app_dir / "model" / "lab_winning_probe.json").write_text(json.dumps(winning_probe, indent=2), encoding="utf-8")
    except OSError:
        pass

    # Concise synthesis autopsy when a Lab probe won; otherwise append deterministic negative-result ledger
    autopsy_p = orch.app_dir / "model" / "mechanism_autopsy.md"
    arch_autopsy_p = orch.log_dir / "consortium" / "mechanism_autopsy.md"
    if winning_probe is not None:
        win_imgs = [str(winning_probe["diagnostic_png"])] if (winning_probe.get("diagnostic_png") and Path(str(winning_probe["diagnostic_png"])).is_file()) else []
        syn_rem = _lab_remaining_s()
        syn_res: dict[str, Any] = {}
        if syn_rem >= 30.0:
            syn_tmo = max(30, min(300, int(syn_rem)))
            syn_kw: dict[str, Any] = {
                "stage_label": "stage2a_lab_synthesis_autopsy",
                "images": win_imgs,
                "budget": 1.5,
                "home_suffix": "_lab_syn",
            }
            if _accepts_kwarg(orch._run_guarded_critic, "timeout_s"):
                syn_kw["timeout_s"] = syn_tmo
            syn_res, _, _ = orch._run_guarded_critic(
                "stage2a_lab_synthesis_autopsy",
                STAGE2A_LAB_SYNTHESIS_AUTOPSY_PROMPT.format(
                    instruction=instruction,
                    lab_scoreboard_json=sb_txt[:24000],
                    winning_probe_id=str(winning_probe["probe_key"]),
                    winning_work_dir=str(winning_probe["work_dir"]),
                ),
                **syn_kw,
            )
        syn_md = (syn_res.get("final_text") or "").strip() or (
            f"## Upfront Lab Winning Synthesis\nProbe `{winning_probe['probe_key']}` ({winning_probe['work_dir']}) cleared all pre-holdout structural readiness gates. Carry its equations into Stage 2a production calibration.\n"
        )
        try:
            (arch_lab_dir / "synthesis_autopsy.md").write_text(syn_md + "\n", encoding="utf-8")
            combined = (autopsy_p.read_text(encoding="utf-8", errors="replace").rstrip() + "\n\n---\n\n" + syn_md + "\n") if autopsy_p.is_file() else (syn_md + "\n")
            autopsy_p.write_text(combined, encoding="utf-8")
            arch_autopsy_p.write_text(combined, encoding="utf-8")
        except OSError:
            pass
    else:
        ledger_md = _format_negative_result_ledger(scoreboard)
        try:
            (arch_lab_dir / "negative_result_ledger.md").write_text(ledger_md, encoding="utf-8")
            combined = (autopsy_p.read_text(encoding="utf-8", errors="replace").rstrip() + "\n" + ledger_md) if autopsy_p.is_file() else ledger_md
            autopsy_p.write_text(combined, encoding="utf-8")
            arch_autopsy_p.write_text(combined, encoding="utf-8")
        except OSError:
            pass

    # Finalize Lab wall-clock & cost AFTER synthesis autopsy (charging synthesis to Lab total) and re-write scoreboard
    lab_wall_s = round(time.monotonic() - lab_t0, 1)
    lab_cost_usd = round(compute_exact_total_cost(orch.stages, orch.cfg.builder)[2] - cost_before, 4)
    holdout_looks = int(orch._seal_mgr.load_ledger().get("holdout_looks", 0)) if hasattr(orch, "_seal_mgr") else 0
    scoreboard["lab_wall_seconds"] = lab_wall_s
    scoreboard["lab_cost_usd"] = lab_cost_usd
    scoreboard["holdout_looks"] = holdout_looks
    final_sb_txt = json.dumps(scoreboard, indent=2)
    try:
        (arch_lab_dir / "lab_scoreboard.json").write_text(final_sb_txt, encoding="utf-8")
        (orch.app_dir / "model" / "lab_scoreboard.json").write_text(final_sb_txt, encoding="utf-8")
    except OSError:
        pass

    if hasattr(orch, "_record_decision"):
        orch._record_decision(
            "upfront_lab", status, reason=stop_reason,
            inputs={"round1_readiness_failures": list(bakeoff.get("readiness_failures") or [])[:8], "max_rounds": max_rounds},
            candidate={
                "waves_executed": len(waves_log), "n_probes_run": len(all_probes),
                "winning_probe_id": scoreboard["winning_probe_id"],
                "winning_archive_dir": win_archive_dir,
                "lab_unresolved_mechanisms": scoreboard["lab_unresolved_mechanisms"],
                "lab_wall_seconds": lab_wall_s, "lab_cost_usd": lab_cost_usd,
                "holdout_looks": holdout_looks,
            },
        )
    if _runner_failures_out is not None:
        _runner_failures_out.extend(lab_runner_failures)
    return scoreboard


def run_consortium_and_autopsy(
    orch: Any,
    instruction: str,
    *,
    is_deep: bool,
    budget_scale: float,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
    """Execute Stage 1.5 (Physics Memo + Critique) -> Parallel Charter A || B -> Bake-Off -> Autopsy -> Conditional Lab."""
    baseline_data_hashes: dict[str, str] | None = (
        hash_tree_recursive(orch.app_dir / "data_collected") if getattr(orch, "_seal_active", False) else None
    )

    orch._call_builder(
        "stage15_physics_memo", instruction + "\n\n" + STAGE15_PHYSICS_MEMO_PROMPT,
        resume=False, budget=orch._builder_cap(9.0, budget_scale, min_headroom=3.5),
        session_id="builder_s15_sealed", track_main_cap=True, effort="medium",
    )
    phys_res, phys_mut, _ = orch._run_guarded_critic(
        "stage15_physics_critic", STAGE15_PHYSICS_CRITIQUE_PROMPT.format(instruction=instruction),
        stage_label="stage15_physics", images=[], budget=2.0, home_suffix="_phys",
    )
    phys_obj = (
        {"verdict": "ERROR", "summary": "Stage 1.5 physics critic mutated protected workspace artifacts.", "critical_issues": []}
        if phys_mut else _parse_critic_verdict(phys_res, "physics_memo")
    )
    (orch.app_dir / "model" / "physics_critique.json").write_text(json.dumps(phys_obj, indent=2), encoding="utf-8")
    raw_memo_p = orch.app_dir / "model" / "physics_memo.md"
    raw_memo = (
        raw_memo_p.read_text(encoding="utf-8", errors="replace") if raw_memo_p.is_file()
        else "# Pre-Code Physics Memo\n(No physics_memo.md emitted; follow decision_contract.yaml and data_forensics.md.)\n"
    )
    critiqued_memo = (
        f"{raw_memo.rstrip()}\n\n---\n\n## Independent Cross-Family Pre-Code Physics Critique\n"
        f"**Verdict:** `{phys_obj.get('verdict', 'UNKNOWN')}`\n\n**Summary:** {phys_obj.get('summary', '')}\n\n"
        f"```json\n{json.dumps(phys_obj, indent=2)}\n```\n"
    )
    (orch.app_dir / "model" / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")

    cons_root = _create_isolated_consortium_root("v3_consortium_")
    work_a, work_b = cons_root / "work_A", cons_root / "work_B"
    prepare_consortium_workspace(orch.app_dir, work_a)
    prepare_consortium_workspace(orch.app_dir, work_b)
    prompt_a = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(charter_label="A", charter_name="Charter A", work_dir=str(work_a), instruction=instruction)
    prompt_b = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(charter_label="B", charter_name="Charter B", work_dir=str(work_b), instruction=instruction)
    cons_tmo = max(300, int(orch.cfg.consortium_timeout_s)) if orch.cfg.consortium_timeout_s else None
    team_a_tmo = min(cons_tmo, _CONSORTIUM_TEAM_A_TIMEOUT_S) if cons_tmo else _CONSORTIUM_TEAM_A_TIMEOUT_S
    proto_budget = round(6.5 * budget_scale, 2)

    charter_runs_failed: list[bool] = []
    team_a_disallowed = {"disallowed_tools": ("Agent",)} if _accepts_kwarg(orch._call_builder, "disallowed_tools") else {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_a = ex.submit(
            orch._call_builder, "stage2a_consortium_A", prompt_a, resume=False, budget=proto_budget,
            timeout_s=team_a_tmo, cwd=work_a, cfg_dir_override=orch.state_dir / f"{orch.cfg.builder}_consortium_A",
            session_id="consortium_A", track_main_cap=False, effort="low", **team_a_disallowed,
        )
        f_b = ex.submit(
            orch._call_peer_builder, "stage2a_consortium_B", prompt_b, cwd=work_b,
            budget=proto_budget, timeout_s=cons_tmo, session_id="consortium_B",
        )
        for tag_w, fut, sid_w in (("stage2a_consortium_A", f_a, "consortium_A"), ("stage2a_consortium_B", f_b, "consortium_B")):
            try:
                res_w = fut.result()
                charter_runs_failed.append(_runner_failed(res_w))
            except Exception as exc:
                print(f"[v3] WARNING: consortium worker {tag_w} raised {type(exc).__name__}: {exc}", flush=True)
                charter_runs_failed.append(True)
                orch._record_stage(
                    tag_w, {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                    role="builder", session_id=sid_w, cumulative_session=False,
                )

    consortium_b_fallback_used = False
    if not _prototype_has_usable_artifacts(work_b) and orch.cfg.enable_consortium_b_fallback:
        print(f"[v3] consortium Team B emitted no usable prototype artifacts; running isolated fresh-context {orch.cfg.builder} Charter B fallback...", flush=True)
        consortium_b_fallback_used = True
        work_b = work_b.parent / "work_B_fallback"
        prepare_consortium_workspace(orch.app_dir, work_b)
        try:
            res_fb = orch._call_builder(
                "stage2a_consortium_B_fallback",
                prompt_b + "\n\nIMPORTANT: Build Charter B cleanly from scratch as a genuinely distinct mechanistic alternative to Charter A (isolated workspace; zero shared state with Charter A).",
                resume=False, budget=proto_budget, timeout_s=team_a_tmo, cwd=work_b,
                cfg_dir_override=orch.state_dir / f"{orch.cfg.builder}_consortium_B_fallback",
                session_id="consortium_B_fallback", track_main_cap=False, effort="low", **team_a_disallowed,
            )
            charter_runs_failed.append(_runner_failed(res_fb))
        except Exception as exc:
            print(f"[v3] WARNING: consortium worker stage2a_consortium_B_fallback raised {type(exc).__name__}: {exc}", flush=True)
            charter_runs_failed.append(True)
            orch._record_stage(
                "stage2a_consortium_B_fallback",
                {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                role="builder", session_id="consortium_B_fallback", cumulative_session=False,
            )

    _verify_seal_integrity(orch, baseline_data_hashes, phase="consortium_round1")

    bakeoff = score_consortium_prototypes(work_a, work_b)
    bakeoff_txt = json.dumps(bakeoff, indent=2)
    (orch.app_dir / "model" / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")

    arch_dir = orch.log_dir / "consortium"
    arch_dir.mkdir(parents=True, exist_ok=True)
    (arch_dir / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")
    (arch_dir / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")
    for lbl, wdir in (("A", work_a), ("B", work_b)):
        try:
            _archive_prototype_artifacts(wdir, arch_dir / f"charter_{lbl}", summary=bakeoff.get(lbl))
        except OSError:
            pass
        png_s = bakeoff.get(lbl, {}).get("diagnostic_png")
        if png_s and Path(png_s).is_file():
            try:
                shutil.copy2(png_s, arch_dir / f"prototype_{lbl}_fit_diagnostic.png")
            except OSError:
                pass

    will_run_lab = bool(
        bakeoff.get("needs_upfront_lab")
        and getattr(orch.cfg, "enable_upfront_lab", True)
        and int(getattr(orch.cfg, "max_upfront_lab_rounds", 1)) >= 1
    )
    lab_plan_inst = STAGE2A_AUTOPSY_LAB_PLAN_INSTRUCTION if will_run_lab else ""
    autopsy_imgs = [p for p in (bakeoff.get("diagnostic_images") or []) if Path(p).is_file()][:4]
    autopsy_res, _, _ = orch._run_guarded_critic(
        "stage2a_mechanism_autopsy",
        STAGE2A_AUTOPSY_PROMPT.format(
            instruction=instruction,
            bakeoff_json=bakeoff_txt,
            work_a_dir=str(work_a),
            work_b_dir=str(work_b),
            lab_plan_instruction=lab_plan_inst,
        ),
        stage_label="stage2a_mechanism_autopsy", images=autopsy_imgs, budget=2.5, home_suffix="_autopsy",
    )
    autopsy_md = (autopsy_res.get("final_text") or "").strip() or (
        "# Mechanism Autopsy (Fallback)\nCross-family autopsy returned empty output; synthesize the strongest pre-holdout free-run physics from Team A and Team B while honoring `model/physics_memo_critiqued.md`.\n"
    )
    (orch.app_dir / "model" / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
    (arch_dir / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")

    lab_runner_failures: list[bool] = []
    lab_result = run_upfront_lab(
        orch, instruction, work_a=work_a, work_b=work_b, bakeoff=bakeoff, autopsy_md=autopsy_md,
        budget_scale=budget_scale, sandbox_root=cons_root, baseline_data_hashes=baseline_data_hashes,
        _runner_failures_out=lab_runner_failures,
    )
    all_runner_failures = charter_runs_failed + lab_runner_failures
    avail_a = bool((bakeoff.get("A") or {}).get("evidence_available"))
    avail_b = bool((bakeoff.get("B") or {}).get("evidence_available"))
    n_usable_lab = sum(
        1 for p in (lab_result.get("probes") or {}).values()
        if isinstance(p, dict) and p.get("evidence_available")
    )
    bakeoff["execution_failed"] = bool(
        all_runner_failures
        and all(all_runner_failures)
        and not avail_a
        and not avail_b
        and n_usable_lab == 0
    )
    bakeoff["upfront_lab"] = {
        k: lab_result[k]
        for k in (
            "triggered", "status", "stop_reason", "waves_executed", "n_probes_run",
            "winning_probe_id", "winning_hypothesis_id", "winning_work_dir",
            "winning_archive_dir", "winning_model_dir", "best_probe_id",
            "lab_unresolved_mechanisms", "lab_wall_seconds", "lab_cost_usd", "holdout_looks",
            "provider_budget_enforcement", "hygiene_warnings",
        )
    }
    updated_bakeoff_txt = json.dumps(bakeoff, indent=2)
    (orch.app_dir / "model" / "consortium_bakeoff.json").write_text(updated_bakeoff_txt, encoding="utf-8")
    (arch_dir / "consortium_bakeoff.json").write_text(updated_bakeoff_txt, encoding="utf-8")

    final_autopsy_bytes = int((orch.app_dir / "model" / "mechanism_autopsy.md").stat().st_size) if (orch.app_dir / "model" / "mechanism_autopsy.md").is_file() else len(autopsy_md.encode("utf-8"))
    return work_a, work_b, phys_obj, bakeoff, final_autopsy_bytes, consortium_b_fallback_used
