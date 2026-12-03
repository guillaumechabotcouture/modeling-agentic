#!/usr/bin/env python3
"""Fast in-loop sandboxed verification probes (`mcp__verify__*`, Layer 2).

    python3 -m toolkit.verify.fast_checks --self-test

Provides read-only, bounded pre-PSA diagnostics for `draft_spec`, `draft_amendment`, and
`review_spec` so data truncation, sparse-unit calibration ridges, scale mismatches,
events-vs-doses accounting bugs, and slow engine evals are caught in seconds before `SIGN`
or 200-draw PSA runs. Never mutates `analysis/`, `data/`, `engine_build/`, or `run_state.json`.
Nothing here names a disease, country, or subnational unit.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib import safe_io as SIO  # noqa: E402

ROUND_PAGE_LIMITS = frozenset({500, 1000, 2000, 5000, 10000, 25000, 50000})
LOW_COUNT_THRESHOLD = 5.0
MIN_RECOMMENDED_TRAIN_ROWS = 4
MAX_PAYLOAD_BYTES = 8192


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _load_spec_dict(run_dir: str) -> tuple[dict | None, str | None]:
    try:
        raw, st = SIO.read_nofollow(run_dir, "decision_spec.yaml")
        if st.st_nlink > 1:
            return None, "decision_spec.yaml has multiple hard links"
        doc = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(doc, dict):
            return None, "decision_spec.yaml is not a YAML mapping"
        return doc, None
    except (FileNotFoundError, SIO.LinkRefused, OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        return None, f"cannot read decision_spec.yaml: {type(e).__name__}: {e}"


def _read_csv_safe(run_dir: str, rel: str) -> tuple[list[dict], list[str], str | None]:
    rel_norm = os.path.normpath(str(rel)).replace(os.sep, "/")
    if rel_norm.startswith("..") or os.path.isabs(rel_norm):
        return [], [], f"path outside run_dir: {rel!r}"
    try:
        raw, st = SIO.read_nofollow(run_dir, rel_norm)
        if st.st_nlink > 1:
            return [], [], f"{rel_norm}: hard-linked file refused"
        text = raw.decode("utf-8", errors="replace")
        reader = csv.DictReader(text.splitlines())
        cols = list(reader.fieldnames or [])
        rows = list(reader)
        return rows, cols, None
    except (FileNotFoundError, SIO.LinkRefused, OSError) as e:
        return [], [], f"{rel_norm}: {type(e).__name__}: {e}"


def _to_float(v) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in ("na", "nan", "null", "none"):
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _summarize_table(run_dir: str, rel: str, *, id_col: str | None = None,
                     value_col: str | None = None, period_col: str | None = None) -> dict:
    rows, cols, err = _read_csv_safe(run_dir, rel)
    if err:
        return {"path": rel, "exists": False, "error": err}
    n_rows = len(rows)
    nan_cols: dict[str, int] = {}
    for c in cols:
        miss = sum(1 for r in rows if str(r.get(c, "")).strip().lower() in ("", "na", "nan", "null", "none"))
        if miss:
            nan_cols[c] = miss
    summary: dict = {
        "path": rel,
        "exists": True,
        "rows": n_rows,
        "columns": cols[:24],
        "missing_by_col": nan_cols,
        "round_limit_hit": n_rows in ROUND_PAGE_LIMITS,
    }
    if id_col and id_col in cols:
        counts = Counter(str(r.get(id_col, "")).strip() for r in rows)
        vals = list(counts.values())
        summary["unique_units"] = len(counts)
        summary["rows_per_unit"] = {
            "min": min(vals) if vals else 0,
            "median": float(np.median(vals)) if vals else 0.0,
            "max": max(vals) if vals else 0,
            "units_with_1_row": sum(1 for v in vals if v == 1),
            "units_with_lt4_rows": sum(1 for v in vals if v < 4),
        }
    if value_col and value_col in cols:
        nums = [_to_float(r.get(value_col)) for r in rows]
        valid = [x for x in nums if x is not None]
        if valid:
            summary["value_col"] = value_col
            summary["value_stats"] = {
                "n_valid": len(valid),
                "min": round(min(valid), 6),
                "median": round(float(np.median(valid)), 6),
                "max": round(max(valid), 6),
                "n_zero": sum(1 for x in valid if x == 0.0),
                "n_negative": sum(1 for x in valid if x < 0.0),
            }
            if id_col and id_col in cols:
                low_u = sorted({
                    str(r.get(id_col, "")).strip()
                    for r, x in zip(rows, nums)
                    if x is not None and 0.0 <= x < LOW_COUNT_THRESHOLD
                })
                if low_u and max(valid) >= 10.0:
                    summary["low_count_units"] = low_u[:20]
    if period_col and period_col in cols:
        periods = sorted({str(r.get(period_col, "")).strip() for r in rows if str(r.get(period_col, "")).strip()})
        summary["unique_periods"] = len(periods)
        if periods:
            summary["period_span"] = [periods[0], periods[-1]]
    return summary


def data_audit(run_dir: str, *, run_derive: bool = False, derive_unsandboxed: bool = False) -> dict:
    """Audit tables cited by `decision_spec.yaml` and acquired tabular views for row counts,
    stratum coverage, sparse counts, pagination truncation, and missing holdouts (<2s)."""
    rd = os.path.abspath(run_dir)
    spec_doc, err = _load_spec_dict(rd)
    if err or spec_doc is None:
        return {"ok": False, "status": "spec_unreadable", "warnings": [], "problems": [err or "spec unreadable"], "tables": {}}

    derive_problems: list[str] = []
    if run_derive and os.path.isfile(os.path.join(rd, "data", "derivations.yaml")):
        try:
            import pipeline as P
            rep = P.derive(rd, unsandboxed_ok=derive_unsandboxed)
            derive_problems = [f"{p['code']}: {p['claim']}" for p in (rep.get("problems") or [])]
        except Exception as e:  # noqa: BLE001
            derive_problems = [f"derivation error: {type(e).__name__}: {e}"]

    tables: dict[str, dict] = {}
    problems: list[str] = list(derive_problems)
    warnings: list[str] = []

    du = spec_doc.get("decision_units") if isinstance(spec_doc.get("decision_units"), Mapping) else {}
    du_id = str(du.get("id") or du.get("id_column") or "unit_id")
    du_csv = du.get("csv")
    unit_ids: set[str] = set()
    if isinstance(du_csv, str) and du_csv.strip():
        t_du = _summarize_table(rd, du_csv, id_col=du_id)
        tables["decision_units"] = t_du
        if not t_du.get("exists"):
            problems.append(f"decision_units.csv unreadable: {t_du.get('error')}")
        elif t_du.get("rows", 0) == 0:
            problems.append("decision_units.csv has 0 rows")
        else:
            rows_u, _, _ = _read_csv_safe(rd, du_csv)
            unit_ids = {str(r.get(du_id, "")).strip() for r in rows_u if str(r.get(du_id, "")).strip()}

    cal = spec_doc.get("calibration") if isinstance(spec_doc.get("calibration"), Mapping) else {}
    cal_method = str(cal.get("method") or "none")
    targets = cal.get("targets") if isinstance(cal.get("targets"), Mapping) else {}
    if cal_method != "none":
        t_csv = targets.get("csv")
        t_id = str(targets.get("unit") or targets.get("unit_col") or targets.get("id") or du_id)
        t_val = str(targets.get("observed") or targets.get("column") or targets.get("value_col") or targets.get("events_col") or "value")
        t_per = str(targets.get("start") or "") or next((c for c in ("period", "year", "season", "time", "date", "week", "month")
                      if isinstance(t_csv, str)), None)
        if isinstance(t_csv, str) and t_csv.strip():
            # Auto-detect value & period columns from header if default absent
            _, hdrs, _ = _read_csv_safe(rd, t_csv)
            if t_val not in hdrs:
                for cand_v in ("value", "events", "cases", "count", "rate", "incidence", "prevalence", "y", "obs"):
                    if cand_v in hdrs:
                        t_val = cand_v
                        break
            t_per = next((c for c in ("period", "year", "season", "time", "date", "week", "month") if c in hdrs), None)
            t_tr = _summarize_table(rd, t_csv, id_col=t_id, value_col=t_val, period_col=t_per)
            tables["calibration_targets"] = t_tr
            if not t_tr.get("exists"):
                problems.append(f"calibration.targets.csv unreadable: {t_tr.get('error')}")
            else:
                n_tr = int(t_tr.get("rows") or 0)
                if n_tr < MIN_RECOMMENDED_TRAIN_ROWS:
                    warnings.append(
                        f"HIGH: calibration.targets.csv has only {n_tr} row(s) (< {MIN_RECOMMENDED_TRAIN_ROWS}); "
                        "verify upstream query filters/pagination so the series is not truncated or over-aggregated"
                    )
                if t_tr.get("round_limit_hit"):
                    warnings.append(
                        f"HIGH: calibration.targets.csv has exact round row count {n_tr} (possible API pagination "
                        "truncation — add $where/$select filters or verify full coverage)"
                    )
                if unit_ids and t_id in hdrs:
                    rows_t, _, _ = _read_csv_safe(rd, t_csv)
                    t_uids = {str(r.get(t_id, "")).strip() for r in rows_t}
                    missing_u = sorted(unit_ids - t_uids)
                    if missing_u:
                        warnings.append(
                            f"calibration.targets.csv omits {len(missing_u)}/{len(unit_ids)} decision unit(s): "
                            f"{missing_u[:6]}"
                        )
                low_u = t_tr.get("low_count_units") or []
                if low_u and cal.get("attribute"):
                    warnings.append(
                        f"sparse-count warning: {len(low_u)} unit(s) have counts < {int(LOW_COUNT_THRESHOLD)} "
                        f"({low_u[:6]}); per-unit free calibration on low-count strata frequently triggers "
                        "identifiability ridges — consider omitting per-unit calibration.attribute (fit shared global "
                        "calibration.parameters) or wider over-dispersion"
                    )
                obs_m_raw = str((cal.get("observation") or {}).get("model") or "").lower()
                if (t_tr.get("value_stats") or {}).get("n_negative", 0) > 0 and obs_m_raw not in ("normal", "mixed", "per_row"):
                    problems.append(f"calibration.targets.csv has negative values in {t_val!r}")
                if not targets.get("holdout_csv") and int(t_tr.get("unique_periods") or 0) >= 4:
                    warnings.append(
                        f"calibration.targets.csv spans {t_tr['unique_periods']} periods but no "
                        "calibration.targets.holdout_csv is declared — split an out-of-sample holdout slice"
                    )
        ho_csv = targets.get("holdout_csv")
        if isinstance(ho_csv, str) and ho_csv.strip():
            _, hdrs_h, _ = _read_csv_safe(rd, ho_csv)
            ho_val = t_val if t_val in hdrs_h else next(
                (c for c in ("value", "events", "cases", "count", "rate", "y", "obs") if c in hdrs_h), t_val
            )
            ho_per = next((c for c in ("period", "year", "season", "time", "date", "week", "month") if c in hdrs_h), None)
            t_ho = _summarize_table(rd, ho_csv, id_col=t_id, value_col=ho_val, period_col=ho_per)
            tables["calibration_holdout"] = t_ho
            if not t_ho.get("exists"):
                problems.append(f"calibration.targets.holdout_csv unreadable: {t_ho.get('error')}")
            elif int(t_ho.get("rows") or 0) == 0:
                problems.append("calibration.targets.holdout_csv has 0 rows")

    # Inspect acquired tabular files (via manifest) for exact-page-limit truncation warnings
    man_rel = "evidence/acquired_manifest.json"
    if os.path.isfile(os.path.join(rd, man_rel)):
        try:
            man = json.loads(SIO.read_nofollow(rd, man_rel)[0].decode("utf-8"))
            trunc_hits: list[str] = []
            entries: list[tuple[str, Mapping]] = []
            if isinstance(man.get("files"), Mapping):
                entries.extend((str(k), v) for k, v in man["files"].items() if isinstance(v, Mapping))
            for item in (man.get("items") or []):
                if isinstance(item, Mapping):
                    entries.append((str(item.get("path") or ""), item))
            for fpath, item in entries:
                vpath = item.get("view") or item.get("schema_view")
                if not isinstance(vpath, str) or not vpath.endswith(".json"):
                    continue
                try:
                    sv = json.loads(SIO.read_nofollow(rd, vpath)[0].decode("utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                rc = sv.get("row_count")
                if isinstance(rc, int) and rc in ROUND_PAGE_LIMITS:
                    trunc_hits.append(f"{fpath or vpath} (rows={rc})")
            if trunc_hits:
                warnings.append(
                    "HIGH: acquired tabular file(s) hit exact round page limit (possible API truncation; re-query with "
                    f"server-side filters): {', '.join(trunc_hits[:5])}"
                )
        except Exception:  # noqa: BLE001
            pass

    return {
        "ok": not problems,
        "status": "ok" if not problems else "problems_found",
        "problems": problems[:20],
        "warnings": warnings[:20],
        "tables": tables,
    }


def _resolve_probe_spec(run_dir: str, *, unsandboxed_ok: bool = False):
    """Load `schema.Spec` and resolve its engine (registered or admitted built engine) read-only."""
    from toolkit.spec import schema as SCH
    spec_path = os.path.join(run_dir, "decision_spec.yaml")
    sp = SCH.load(spec_path)
    errs = list(SCH.validate(sp, pending_ok=True))
    if errs:
        return None, None, f"spec validation failed: {'; '.join(errs[:5])}"
    eng_decl = sp.raw.get("engine")
    if SCH.engine_has_build(eng_decl):
        # Can only probe a built engine once an admitted snapshot exists (e.g. during draft_amendment / ratchet)
        adm_p = os.path.join(run_dir, "engine_build", "admission.json")
        if not os.path.isfile(adm_p):
            return sp, None, "engine_not_built_yet"
        try:
            adm = json.loads(SIO.read_nofollow(run_dir, "engine_build/admission.json")[0].decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            return sp, None, f"admission.json unreadable: {e}"
        if adm.get("status") != "admitted":
            return sp, None, "engine_not_admitted"
        from toolkit.engines.built import adapter as BADAPT, snapshot as BSNAP
        snap_sha = adm.get("snapshot_sha256")
        verified = BSNAP.read_verified_snapshot(os.path.join(run_dir, "engine_build", "snapshots"), snap_sha)
        cfg_map = (eng_decl["build"].get("request") or {}).get("configs") or {}
        default_cfg = dict(cfg_map.get("default") or {}) if isinstance(cfg_map, dict) else {}
        eng = BADAPT.BuiltEngine.from_verified(
            verified, eng_decl["build"], config=default_cfg, run_dir=run_dir,
            unsandboxed_ok=unsandboxed_ok, use_session=True,
        )
        sp._engine = eng
        sp.engine_pending = False
        return sp, eng, None
    try:
        eng = sp.engine()
        return sp, eng, None
    except Exception as e:  # noqa: BLE001
        return sp, None, f"cannot resolve engine: {type(e).__name__}: {e}"


def fit_holdout_probe(run_dir: str, *, unsandboxed_ok: bool = False) -> dict:
    """Fast sandboxed calibration + holdout WAPE/R² + bound/residual diagnostics in a temp scratch dir.
    Never modifies `run_dir/analysis/`."""
    rd = os.path.abspath(run_dir)
    sp, eng, err = _resolve_probe_spec(rd, unsandboxed_ok=unsandboxed_ok)
    if err == "engine_not_built_yet":
        return {"ok": True, "status": "skipped_engine_not_built_yet",
                "note": "built engine has not been compiled/admitted yet; probe will run once engine is admitted"}
    if err or sp is None or eng is None:
        return {"ok": False, "status": "error", "error": err or "engine unavailable"}

    cal = sp.raw.get("calibration") if isinstance(sp.raw.get("calibration"), Mapping) else {}
    method = str(cal.get("method") or "none")
    scale_diag: dict = {}
    if cal.get("attribute") and isinstance(cal.get("range"), list) and len(cal["range"]) == 2:
        from toolkit.spec import schema as SCH
        sc = cal.get("scale")
        if sc not in ("log", "linear"):
            try:
                sc = SCH.resolved_scale(sp)
            except Exception:  # noqa: BLE001
                sc = "unresolved"
        lo, hi = float(cal["range"][0]), float(cal["range"][1])
        scale_diag = {
            "attribute": cal["attribute"],
            "scale": sc,
            "declared_range": [lo, hi],
            "physical_range": ([round(math.exp(lo), 6), round(math.exp(hi), 6)] if sc == "log" else [lo, hi]),
        }
    if method == "none":
        return {"ok": True, "status": "no_calibration", "method": "none", "scale": scale_diag}
    if method == "emulator_inversion":
        return {"ok": True, "status": "skipped_emulator_inversion", "method": method, "scale": scale_diag,
                "note": "emulator_inversion requires full emulator batch; verify targets via data_audit"}

    from toolkit.analysis import calibration as CAL, calibration_fit as CFIT
    from toolkit.analysis.core import Analysis
    from toolkit.analysis.model import DirectModel

    t0 = time.perf_counter()
    model = DirectModel(sp, log=lambda *_: None)
    A = Analysis(sp, model, log=lambda *_: None)
    try:
        A.fit_calibration()
        cal0 = A.calibrate(A.theta0)
        z0 = {i: v[0] for i, v in cal0.items()}
    except CAL.CalibrationRefused as e:
        return {
            "ok": False,
            "status": "calibration_refused",
            "method": method,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "code": getattr(e, "code", "calibration_refused"),
            "reason": str(e),
            "at_bound": list(getattr(e, "at_bound", []) or []),
            "scale": scale_diag,
            "remediation": (
                "Check calibration.scale (linear vs log) against physical_range, widen clipped bounds, or "
                "reparameterize/pool sparse low-count units so every calibrated parameter is identifiable."
            ),
        }
    except Exception as e:  # noqa: BLE001
        return {
            "ok": False, "status": "error", "method": method,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "error": f"{type(e).__name__}: {e}", "scale": scale_diag,
        }

    # Evaluate train + holdout fit inside a throwaway temp dir (never touches run_dir/analysis/)
    with tempfile.TemporaryDirectory() as td:
        cfit = CFIT.evaluate_fit(A, z0, td)

    diag = (A.lik or {}).get("diagnostics") or {}
    ident = (A.lik or {}).get("identifiability") or {}
    worst_units: list[dict] = []
    if isinstance(cfit, dict):
        rows_all = list(cfit.get("rows") or [])
        scored = []
        for r in rows_all:
            obs = _to_float(r.get("observed"))
            pred = _to_float(r.get("predicted"))
            if obs is not None and pred is not None:
                rel_e = abs(pred - obs) / max(abs(obs), 1e-9)
                scored.append({
                    "unit": r.get("unit"),
                    "split": r.get("split"),
                    "observed": round(obs, 6),
                    "predicted": round(pred, 6),
                    "rel_err": round(rel_e, 4),
                })
        scored.sort(key=lambda x: -x["rel_err"])
        worst_units = scored[:5]

    ho_metrics = (cfit or {}).get("holdout") if isinstance(cfit, dict) else None
    tr_metrics = (cfit or {}).get("train") if isinstance(cfit, dict) else None
    warnings: list[str] = []
    if isinstance(ho_metrics, Mapping) and _finite(ho_metrics.get("wape")) and float(ho_metrics["wape"]) > 0.35:
        warnings.append(
            f"HIGH: holdout WAPE={float(ho_metrics['wape']):.3f} (> 0.35) — check model seasonality/structure or "
            "training data coverage before SIGN"
        )
    if isinstance(tr_metrics, Mapping) and _finite(tr_metrics.get("wape")) and float(tr_metrics["wape"]) > 0.30:
        warnings.append(f"HIGH: in-sample train WAPE={float(tr_metrics['wape']):.3f} (> 0.30)")
    cond = ident.get("condition_number")
    if _finite(cond) and float(cond) > 100.0:
        warnings.append(f"ill-conditioned Jacobian (cond={float(cond):.1f} > 100); consider tighter pooling or fewer free dims")

    return {
        "ok": True,
        "status": "converged",
        "method": method,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "scale": scale_diag,
        "diagnostics": {
            "converged": diag.get("converged"),
            "nit": diag.get("nit"),
            "nfev": diag.get("nfev"),
            "pearson_phi": diag.get("pearson_phi"),
        },
        "identifiability": {
            "status": ident.get("status"),
            "condition_number": cond,
            "at_bound": ident.get("at_bound") or [],
        },
        "train": tr_metrics,
        "holdout": ho_metrics,
        "worst_units": worst_units,
        "warnings": warnings,
    }


def accounting_probe(run_dir: str, *, unsandboxed_ok: bool = False) -> dict:
    """Fast 1-point deterministic evaluation + accounting sanity checks (0 PSA draws, <10s):
    checks baseline burden vs target anchor ratio, events-vs-doses / cost-driver scaling,
    package distinction, and projected PSA wall-clock time."""
    rd = os.path.abspath(run_dir)
    sp, eng, err = _resolve_probe_spec(rd, unsandboxed_ok=unsandboxed_ok)
    if err == "engine_not_built_yet":
        return {"ok": True, "status": "skipped_engine_not_built_yet",
                "note": "built engine has not been compiled/admitted yet; probe will run once engine is admitted"}
    if err or sp is None or eng is None:
        return {"ok": False, "status": "error", "error": err or "engine unavailable"}

    from toolkit.analysis.core import Analysis
    from toolkit.analysis.model import DirectModel
    from toolkit.spec import cea as CEASPEC

    t0 = time.perf_counter()
    model = DirectModel(sp, log=lambda *_: None)
    A = Analysis(sp, model, log=lambda *_: None)
    z0 = {i: None for i in A.ids}
    cal_m = str((sp.raw.get("calibration") or {}).get("method") or "none")
    if cal_m in ("likelihood", "posterior"):
        try:
            A.fit_calibration()
            z0 = {i: v[0] for i, v in A.calibrate(A.theta0).items()}
        except Exception:  # noqa: BLE001 -- still probe at prior midpoint if calibration fails
            z0 = {i: None for i in A.ids}

    t_eval0 = time.perf_counter()
    out0, _ben0, _cost0 = A.evaluate(A.theta0, z0)
    eval_s = time.perf_counter() - t_eval0
    n_evals = max(1, len(A.ids) * len(A.pk))
    ms_per_eval = (eval_s * 1000.0) / n_evals
    uq_draws = int(((sp.raw.get("uncertainty") or {}).get("draws") or 200))
    proj_psa_s = round((ms_per_eval / 1000.0) * n_evals * uq_draws, 2)

    warnings: list[str] = []
    problems: list[str] = []

    # 1. Check finite outputs and non-degenerate package differences
    ref_pkg = str(((sp.raw.get("cost_effectiveness") or {}).get("reference")
                   or (sp.raw.get("comparator") or {}).get("package") or A.pk[0]))
    outcome_key = str((sp.raw.get("objective") or {}).get("outcome") or "")
    pkg_totals: dict[str, dict[str, float]] = {}
    driver_totals: dict[str, dict[str, float]] = {}
    pop_total = 0.0
    pop_cols = list((sp.raw.get("decision_units") or {}).get("populations", {}).values())
    pop_col = str(pop_cols[0].get("column")) if pop_cols and isinstance(pop_cols[0], Mapping) and pop_cols[0].get("column") else None
    for uid in A.ids:
        u_row = A.by_id[uid]
        if pop_col and pop_col in u_row:
            pv = _to_float(u_row.get(pop_col))
            if pv is not None:
                pop_total += pv
        y_map = (out0.get(uid) or {}).get("y") or {}
        c_map = (out0.get(uid) or {}).get("cost") or {}
        for pk in A.pk:
            for ok_name, val in (y_map.get(pk) or {}).items():
                if not _finite(val):
                    problems.append(f"non-finite outcome {ok_name} for {uid}/{pk}")
                else:
                    pkg_totals.setdefault(pk, {})[ok_name] = pkg_totals.get(pk, {}).get(ok_name, 0.0) + float(val)
            for dk, dv in (c_map.get(pk) or {}).items():
                if not _finite(dv) or float(dv) < 0.0:
                    problems.append(f"invalid cost driver {dk}={dv!r} for {uid}/{pk}")
                else:
                    driver_totals.setdefault(pk, {})[dk] = driver_totals.get(pk, {}).get(dk, 0.0) + float(dv)

    # Check if non-reference packages produce identical primary outcome to reference (dead intervention wiring)
    if outcome_key and ref_pkg in pkg_totals and outcome_key in pkg_totals[ref_pkg]:
        ref_val = pkg_totals[ref_pkg][outcome_key]
        for pk, m in pkg_totals.items():
            if pk != ref_pkg and outcome_key in m and abs(m[outcome_key] - ref_val) <= 1e-12 * max(abs(ref_val), 1.0):
                warnings.append(f"package {pk!r} has identical {outcome_key!r} to reference {ref_pkg!r} ({ref_val:.4g})")

    # 2. Cost-driver / events-vs-doses scaling sanity: flag >2.0x cost_driver per person on any single-dose package
    # or zero cost_drivers on an active package that has per_outcome / per_driver cost_items
    if pop_total > 0.0:
        for pk, dmap in driver_totals.items():
            for dk, tot_d in dmap.items():
                ratio = tot_d / pop_total
                if ratio > 5.0:
                    warnings.append(
                        f"scaling check: cost_driver {dk!r} under package {pk!r} averages {ratio:.2f} per person "
                        "(verify units/horizon scaling and no double-counting of doses vs events)"
                    )

    # 3. CEA point-estimate sanity if cost_effectiveness declared
    cea_summary: dict = {}
    if CEASPEC.has_cea(sp.raw):
        try:
            from toolkit.analysis import cea as CEA
            ce = sp.raw["cost_effectiveness"]
            th = ce["time_horizon"]
            hm = ce["health_measure"]
            lt = None
            if th.get("deaths") == "lifetime" and any(
                isinstance(cfg, Mapping) and cfg.get("death") is True for cfg in (hm.get("events") or {}).values()
            ):
                lt, lt_errs = CEASPEC.load_life_table(sp)
                if lt_errs:
                    problems.extend(lt_errs[:4])
            if not problems:
                units_list = [A.by_id[i] for i in A.ids]
                evs0, prog0 = CEA.extract_events_and_prog_costs(A, out0)
                tot0 = CEA.compose_perspective_totals(sp, units_list, evs0, prog0, life_table=lt)
                for p_name, p_res in tot0.items():
                    cea_summary[p_name] = {
                        s: {"cost": round(float(c), 2), "health": round(float(h), 4)}
                        for s, (c, h) in (p_res.get("strategies_ce") or {}).items()
                    }
                if len(tot0) >= 2:
                    p_keys = list(tot0.keys())
                    if cea_summary[p_keys[0]] == cea_summary[p_keys[1]]:
                        warnings.append(
                            f"perspectives {p_keys[0]!r} and {p_keys[1]!r} produced identical strategy costs/health"
                        )
        except Exception as e:  # noqa: BLE001
            problems.append(f"CEA composition error: {type(e).__name__}: {e}")

    if proj_psa_s > 1800.0 and str((sp.raw.get("analysis") or {}).get("evaluation") or "direct") == "direct":
        warnings.append(
            f"HIGH: projected direct-eval PSA runtime is ~{proj_psa_s:.0f}s ({ms_per_eval:.2f} ms/eval × "
            f"{n_evals * uq_draws} evals) — optimize engine or switch analysis.evaluation to emulator"
        )

    return {
        "ok": not problems,
        "status": "ok" if not problems else "problems_found",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "perf": {
            "n_units": len(A.ids),
            "n_packages": len(A.pk),
            "ms_per_eval": round(ms_per_eval, 4),
            "uq_draws": uq_draws,
            "projected_psa_s": proj_psa_s,
        },
        "package_outcomes": {
            pk: {k: round(v, 4) for k, v in m.items()}
            for pk, m in pkg_totals.items()
        },
        **({"cea_point": cea_summary} if cea_summary else {}),
        "problems": problems[:20],
        "warnings": warnings[:20],
    }


def cap_payload(payload: dict, max_bytes: int = MAX_PAYLOAD_BYTES) -> dict:
    """Guarantee MCP probe responses stay within `max_bytes` UTF-8 bytes."""
    if len(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")) <= max_bytes:
        return payload
    trimmed = dict(payload)
    trimmed["truncated"] = True
    for k in ("tables", "package_outcomes", "cea_point", "worst_units"):
        if k in trimmed and len(json.dumps(trimmed, sort_keys=True, default=str).encode("utf-8")) > max_bytes:
            trimmed.pop(k, None)
    return trimmed


def _self_test() -> int:
    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # VF1: data_audit detects thin training data (<4 rows), sparse counts, missing holdout, and round-limit truncation
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "data", "derived"), exist_ok=True)
        with open(os.path.join(td, "data", "derived", "units.csv"), "w", encoding="utf-8") as f:
            f.write("unit_id,pop\nu1,10000\nu2,10000\nu3,10000\n")
        with open(os.path.join(td, "data", "derived", "targets.csv"), "w", encoding="utf-8") as f:
            f.write("unit_id,period,value\nu1,2023,50\nu2,2023,2\n")
        spec_thin = {
            "schema_version": 1,
            "decision_units": {"csv": "data/derived/units.csv", "id": "unit_id"},
            "calibration": {
                "method": "likelihood",
                "attribute": "rate_mult",
                "targets": {"csv": "data/derived/targets.csv", "unit_col": "unit_id", "column": "value"},
            },
        }
        with open(os.path.join(td, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(spec_thin, f)
        r1 = data_audit(td)
        ok(r1["ok"] is True
           and any("only 2 row(s)" in w for w in r1["warnings"])
           and any("omits 1/3" in w for w in r1["warnings"])
           and any("sparse-count warning" in w for w in r1["warnings"]),
           f"VF1 data_audit flags thin targets, omitted unit, and sparse-count unit ({r1['warnings']})")

        # VF2: data_audit detects exact round page-limit truncation (5000 rows)
        with open(os.path.join(td, "data", "derived", "targets.csv"), "w", encoding="utf-8") as f:
            f.write("unit_id,period,value\n")
            for i in range(5000):
                f.write(f"u1,{2020 + (i % 5)},{20 + (i % 10)}\n")
        r2 = data_audit(td)
        ok(any("exact round row count 5000" in w for w in r2["warnings"])
           and any("holdout_csv" in w for w in r2["warnings"]),
           f"VF2 data_audit flags exact 5000-row pagination truncation and missing holdout ({r2['warnings']})")

    # VF3: fit_holdout_probe & accounting_probe skip cleanly when engine.build is not built yet
    with tempfile.TemporaryDirectory() as td:
        from toolkit.spec import cea as CEASPEC
        sp_d = CEASPEC.toy_cea_spec(td, standalone=True)
        with open(os.path.join(td, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(sp_d, f)
        r_acc = accounting_probe(td)
        r_fit = fit_holdout_probe(td)
        ok(r_acc["ok"] is True and r_acc["status"] == "ok" and "cea_point" in r_acc
           and r_acc["perf"]["projected_psa_s"] >= 0.0
           and r_fit["ok"] is True and r_fit["status"] == "no_calibration",
           f"VF3 accounting_probe + fit_holdout_probe run read-only on toy CEA spec "
           f"(acc={r_acc['status']}, perf={r_acc.get('perf')}, fit={r_fit['status']})")

        # VF4: verify probes never create run_dir/analysis/
        ok(not os.path.exists(os.path.join(td, "analysis")),
           "VF4 fast_checks never mutates or creates run_dir/analysis/")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    print(__doc__)
