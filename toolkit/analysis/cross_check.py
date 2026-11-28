#!/usr/bin/env python3
"""Shared-contract two-branch engine cross-check and $0 structural reconciliation gate.

    python3 toolkit/analysis/cross_check.py --self-test

Evaluates a secondary comparison branch against the exact same signed Decision Contract
(`decision_units`, `options`, `cost_items`, `comparator`, `horizon`, `deliverable`) via:
  1. Dual-engine comparison (`run_engine_pair`): runs primary and secondary engines over matched
     units and packages when `len(eligible) >= 2` at `ENGINE_CHOICE` or when the signed spec
     declares `engine.compare`.
  2. Post-analysis trial-anchor check (`run_trial_anchor_check`): $0 independent multiplicative
     arithmetic anchor constructed from signed `engine_build/request.json` trial estimands and
     `options.cost_items`, reconciled against `analysis/point.yaml` or
     `analysis/cost_effectiveness.yaml`.

Reconciliation policy (thresholds in `toolkit/analysis/thresholds.yaml` under `cross_check`):
  - `accounting_discrepancy`: unexplained baseline or cost accounting gap > 25% (HIGH above 50%),
    averted burden exceeding untreated baseline, or single-component sign inversion relative to a
    signed trial estimand -> emits a structured `cross_check_discrepancy` gate finding.
  - `structural_divergence`: baselines and cost accounting reconcile (<= 25%) and direction agrees,
    while mechanistic dynamics or structural assumptions shift effect magnitudes (> 25%) or change
    optimal strategy rankings -> 0 error findings; rendered in `## Multi-Model Structural Comparison`.
  - `reconciled`: baselines, costs, effect magnitudes, and optimal rankings agree within tolerance.

Strictly disease-agnostic: nothing here names a disease, place, or specific intervention.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
import os
import sys
from collections.abc import Mapping

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REL_PATH = "analysis/cross_check.yaml"
PRODUCER = "toolkit/analysis/cross_check.py"
THRESHOLDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thresholds.yaml")


def _safe_io():
    scripts = os.path.join(ROOT, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from lib import safe_io as SIO
    return SIO


def thresholds() -> dict:
    """Read cross_check thresholds from `toolkit/analysis/thresholds.yaml`."""
    doc = yaml.safe_load(open(THRESHOLDS_FILE, encoding="utf-8")) or {}
    sec = doc.get("cross_check")
    if not isinstance(sec, Mapping):
        raise ValueError(f"cross_check section missing from {THRESHOLDS_FILE}")
    return {
        "baseline_gap_max_rel": float(sec["baseline_gap_max_rel"]),
        "severe_gap_rel": float(sec["severe_gap_rel"]),
        "cost_gap_max_rel": float(sec["cost_gap_max_rel"]),
        "effect_divergence_rel": float(sec["effect_divergence_rel"]),
        "default_n_units": int(sec["default_n_units"]),
        "sign_inversion_tol": float(sec["sign_inversion_tol"]),
    }


def _file_sha256(run_dir: str, rel: str) -> str | None:
    try:
        raw, _ = _safe_io().read_nofollow(run_dir, rel)
        return hashlib.sha256(raw).hexdigest()
    except (FileNotFoundError, OSError):
        return None


def _rel_gap(a: float, b: float) -> float:
    denom = max(abs(float(a)), abs(float(b)), 1e-12)
    return abs(float(a) - float(b)) / denom


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-12:
                j += 1
            r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                out[order[k]] = r
            i = j + 1
        return out

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return round(num / (dx * dy), 4)


def _sample_unit_ids(ids: list[str], n_units: int) -> list[str]:
    if len(ids) <= n_units:
        return list(ids)
    idx = sorted({int(round(k * (len(ids) - 1) / max(n_units - 1, 1))) for k in range(n_units)})
    return [ids[i] for i in idx]


def _evaluate_engine_on_units(spec, eng, unit_ids: list[str]) -> dict:
    """Evaluate one engine at default parameters over `unit_ids` and all allowed spec packages."""
    from toolkit.alloc import costs as acosts
    from toolkit.engines.contract import Package, UnitSpec

    card = eng.describe()
    params = {p.name: p.value for p in eng.parameters()}
    by_id = {str(u[spec.uid]): u for u in spec.units()}
    pops_cfg = (spec.raw.get("decision_units") or {}).get("populations") or {}
    pkgs = spec.packages()
    emap = (spec.raw.get("options") or {}).get("engine_map") or {}
    comp_pkg = (spec.raw.get("comparator") or {}).get("package") or next(iter(pkgs))
    primary_out = (spec.raw.get("objective") or {}).get("outcome") or next(
        iter((card.outputs or {}).get("per_capita") or ["cases"])
    )
    hz = spec.horizon()

    # Package component dicts mapped onto engine components
    pkg_objs: dict[str, Package] = {}
    for pname, comps in pkgs.items():
        ec: dict = {}
        for c in comps:
            for k, v in (emap.get(c) or {}).items():
                ec[k] = v
        pkg_objs[pname] = Package(pname, ec)

    # Evaluate unit x package totals
    y_totals: dict[str, dict[str, float]] = {}
    cost_drivers_by_up: dict[str, dict[str, dict[str, float]]] = {}
    for uid in unit_ids:
        row = by_id[uid]
        attrs = spec.unit_attributes(row)
        us = UnitSpec(uid, attrs)
        y_totals[uid] = {}
        cost_drivers_by_up[uid] = {}
        for pname, po in pkg_objs.items():
            oc = eng.run(params, us, po, hz, 1)
            pc = (oc.per_capita or {}).get(primary_out) or {}
            tot = 0.0
            for _pk, pm in pops_cfg.items():
                col = pm.get("column")
                ags = pm.get("age_groups") or list(pc.keys())
                pop_n = float(row.get(col) or 0.0) if col else 0.0
                if not ags:
                    continue
                vals = [float(pc[g]) for g in ags if g in pc]
                if vals:
                    tot += pop_n * (sum(vals) / len(vals))
            if not pops_cfg and pc:
                tot = sum(float(v) for v in pc.values())
            y_totals[uid][pname] = float(tot)
            cost_drivers_by_up[uid][pname] = {
                str(k): float(v) for k, v in (oc.cost_drivers or {}).items()
            }

    # Compute signed costs using toolkit/alloc/costs.py
    opts = spec.raw.get("options") or {}
    cost_outputs_cfg = (spec.raw.get("analysis") or {}).get("cost_outputs") or {}
    unit_rows = [by_id[uid] for uid in unit_ids]
    unit_pops = {
        uid: {k: float(by_id[uid].get(col) or 0.0) for k, col in (opts.get("populations") or {}).items()}
        for uid in unit_ids
    }
    costs: dict[str, dict[str, float]] = {uid: {p: 0.0 for p in pkgs} for uid in unit_ids}
    try:
        items = opts.get("cost_items") or []
        prices = opts.get("prices") or {}
        if items:
            for uid in unit_ids:
                for pname, comps in pkgs.items():
                    ev_map = {}
                    for oname, m in cost_outputs_cfg.items():
                        drv = (m or {}).get("cost_driver")
                        if drv and drv in cost_drivers_by_up[uid][pname]:
                            ev_map[oname] = cost_drivers_by_up[uid][pname][drv]
                    c_tot = 0.0
                    for it in items:
                        if it.get("component") not in comps:
                            continue
                        val = acosts.unit_price(it, prices)
                        basis = it.get("basis")
                        if basis == "per_person":
                            pcol = it.get("population") or next(iter(unit_pops[uid]), None)
                            n_p = float(unit_pops[uid].get(pcol) or 0.0) if pcol else 0.0
                            c_tot += val * n_p
                        elif basis == "per_outcome":
                            oname = it.get("outcome")
                            c_tot += val * float(ev_map.get(oname, 0.0))
                        elif basis == "fixed":
                            c_tot += val
                    costs[uid][pname] = float(c_tot)
    except Exception:  # noqa: BLE001 -- keep 0.0 fallback only if cost items unavailable
        pass

    return {
        "engine_name": card.name,
        "engine_version": card.version,
        "primary_outcome": primary_out,
        "comparator": comp_pkg,
        "packages": sorted(pkgs.keys()),
        "units": unit_ids,
        "y": y_totals,
        "costs": costs,
    }


def _reconcile_pair(primary: dict, secondary: dict, th: dict) -> dict:
    """Compare two engine evaluations on matched units, packages, baselines, costs, and rankings."""
    units = [u for u in primary["units"] if u in secondary["y"]]
    pkgs = [p for p in primary["packages"] if p in secondary["packages"]]
    comp = primary["comparator"] if primary["comparator"] in pkgs else pkgs[0]
    treated = [p for p in pkgs if p != comp]

    base_1 = sum(float(primary["y"][u][comp]) for u in units)
    base_2 = sum(float(secondary["y"][u][comp]) for u in units)
    base_gap = _rel_gap(base_1, base_2)

    cost_gaps: dict[str, float] = {}
    pkg_rows: list[dict] = []
    p1_averted_vec: list[float] = []
    p2_averted_vec: list[float] = []
    max_effect_gap = 0.0
    sign_inversions: list[dict] = []

    for p in treated:
        y1 = sum(float(primary["y"][u][p]) for u in units)
        y2 = sum(float(secondary["y"][u][p]) for u in units)
        av1, av2 = base_1 - y1, base_2 - y2
        rr1 = (y1 / base_1) if base_1 > 1e-12 else 1.0
        rr2 = (y2 / base_2) if base_2 > 1e-12 else 1.0
        eff1, eff2 = 1.0 - rr1, 1.0 - rr2
        eff_gap = _rel_gap(eff1, eff2) if max(abs(eff1), abs(eff2)) > th["sign_inversion_tol"] else 0.0
        max_effect_gap = max(max_effect_gap, eff_gap)
        c1 = sum(float((primary["costs"].get(u) or {}).get(p, 0.0)) for u in units)
        c2 = sum(float((secondary["costs"].get(u) or {}).get(p, 0.0)) for u in units)
        c_gap = _rel_gap(c1, c2) if max(abs(c1), abs(c2)) > 1e-12 else 0.0
        cost_gaps[p] = round(c_gap, 4)
        p1_averted_vec.append(av1)
        p2_averted_vec.append(av2)
        if ((eff1 > th["sign_inversion_tol"] and eff2 < -th["sign_inversion_tol"])
                or (eff2 > th["sign_inversion_tol"] and eff1 < -th["sign_inversion_tol"])):
            sign_inversions.append({"package": p, "primary_rr": round(rr1, 4), "secondary_rr": round(rr2, 4)})
        pkg_rows.append({
            "package": p,
            "primary_total": round(y1, 4),
            "secondary_total": round(y2, 4),
            "primary_rr": round(rr1, 4),
            "secondary_rr": round(rr2, 4),
            "effect_rel_gap": round(eff_gap, 4),
            "primary_cost": round(c1, 2),
            "secondary_cost": round(c2, 2),
            "cost_rel_gap": round(c_gap, 4),
        })

    # Per-unit best-package ranking agreement (benefit per unit cost, or max averted when zero-cost)
    agree_units = 0
    best_by_unit: dict[str, dict] = {}
    for u in units:
        def _best(ev: dict) -> str:
            b0 = float(ev["y"][u][comp])
            best_p, best_score = comp, 0.0
            for p in treated:
                av = b0 - float(ev["y"][u][p])
                cst = float((ev["costs"].get(u) or {}).get(p, 0.0))
                score = (av / cst) if cst > 1e-12 else av
                if score > best_score + 1e-12:
                    best_score = score
                    best_p = p
            return best_p

        b1, b2 = _best(primary), _best(secondary)
        if b1 == b2:
            agree_units += 1
        best_by_unit[u] = {"primary": b1, "secondary": b2, "agree": b1 == b2}

    # Aggregate best strategy ranking
    top_1 = max(treated, key=lambda p: base_1 - sum(float(primary["y"][u][p]) for u in units)) if treated else comp
    top_2 = max(treated, key=lambda p: base_2 - sum(float(secondary["y"][u][p]) for u in units)) if treated else comp
    max_cost_gap = max(cost_gaps.values()) if cost_gaps else 0.0
    concordance = round(agree_units / len(units), 4) if units else 1.0
    rank_corr = _spearman(p1_averted_vec, p2_averted_vec)

    discrepancies: list[dict] = []
    if base_gap > th["baseline_gap_max_rel"]:
        sev = "HIGH" if base_gap > th["severe_gap_rel"] else "MEDIUM"
        discrepancies.append({
            "kind": "baseline_gap",
            "severity": sev,
            "rel_gap": round(base_gap, 4),
            "detail": (f"untreated comparator ({comp}) baseline differs by {100.0 * base_gap:.1f}% "
                       f"({primary['engine_name']}={base_1:.4g} vs {secondary['engine_name']}={base_2:.4g})"),
        })
    if max_cost_gap > th["cost_gap_max_rel"]:
        sev = "HIGH" if max_cost_gap > th["severe_gap_rel"] else "MEDIUM"
        worst_p = max(cost_gaps, key=cost_gaps.get)
        discrepancies.append({
            "kind": "cost_accounting_gap",
            "severity": sev,
            "rel_gap": round(max_cost_gap, 4),
            "package": worst_p,
            "detail": (f"intervention cost for package {worst_p!r} differs by {100.0 * max_cost_gap:.1f}% "
                       "across engines on the same signed cost_items"),
        })
    for inv in sign_inversions:
        discrepancies.append({
            "kind": "effect_sign_inversion",
            "severity": "HIGH",
            "package": inv["package"],
            "detail": (f"package {inv['package']!r} moves outcome in opposite directions "
                       f"(primary RR={inv['primary_rr']}, secondary RR={inv['secondary_rr']})"),
        })

    if discrepancies:
        status = "accounting_discrepancy"
    elif top_1 != top_2 or concordance < 0.8 or max_effect_gap > th["effect_divergence_rel"]:
        status = "structural_divergence"
    else:
        status = "reconciled"

    return {
        "status": status,
        "n_units": len(units),
        "primary_outcome": primary["primary_outcome"],
        "comparator": comp,
        "baseline": {
            "primary": round(base_1, 4),
            "secondary": round(base_2, 4),
            "rel_gap": round(base_gap, 4),
        },
        "max_cost_rel_gap": round(max_cost_gap, 4),
        "max_effect_rel_gap": round(max_effect_gap, 4),
        "ranking": {
            "primary_top_package": top_1,
            "secondary_top_package": top_2,
            "top_package_agrees": top_1 == top_2,
            "unit_concordance": concordance,
            "package_spearman": rank_corr,
        },
        "packages": pkg_rows,
        "discrepancies": discrepancies,
    }


def _write_record(run_dir: str, doc: dict) -> dict:
    payload = yaml.safe_dump(doc, sort_keys=False, width=120).encode("utf-8")
    _safe_io().write_nofollow(run_dir, REL_PATH, payload, atomic=True)
    return doc


def run_engine_pair(
    run_dir: str,
    primary_ref: str,
    primary_cfg: dict | None,
    secondary_ref: str,
    secondary_cfg: dict | None,
    *,
    n_units: int | None = None,
    spec_rel: str = "decision_spec.yaml",
) -> dict:
    """Evaluate two engines on the exact same signed Decision Contract and persist `analysis/cross_check.yaml`."""
    from toolkit.spec import estimates as ES, schema

    run_dir = os.path.abspath(run_dir)
    th = thresholds()
    sp_path = os.path.join(run_dir, spec_rel)
    spec = schema.load(sp_path)
    if ES.is_estimates(spec.raw):
        return {"skipped": "cross_check dual-engine comparison applies to unit/package decision specs"}

    # Instantiate both engines through schema's allowlisted loader
    allow_b = spec.engine_build is not None
    eng1 = schema.load_engine({"ref": primary_ref, "config": dict(primary_cfg or {})},
                              allow_built=allow_b, run_dir=run_dir)
    eng2 = schema.load_engine({"ref": secondary_ref, "config": dict(secondary_cfg or {})},
                              allow_built=False, run_dir=run_dir)

    ids = _sample_unit_ids(spec.unit_ids(), int(n_units or th["default_n_units"]))
    ev1 = _evaluate_engine_on_units(spec, eng1, ids)
    ev2 = _evaluate_engine_on_units(spec, eng2, ids)
    rec = _reconcile_pair(ev1, ev2, th)
    doc = {
        "schema": "analysis.cross_check/1",
        "mode": "dual_engine",
        "produced_by": "harness",
        "producer": PRODUCER,
        "recorded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "spec_sha256": _file_sha256(run_dir, spec_rel),
        "primary": {"ref": primary_ref, "name": ev1["engine_name"], "version": ev1["engine_version"]},
        "secondary": {"ref": secondary_ref, "name": ev2["engine_name"], "version": ev2["engine_version"]},
        "thresholds": th,
        **rec,
    }
    return _write_record(run_dir, doc)


def run_trial_anchor_check(run_dir: str, *, spec_rel: str = "decision_spec.yaml") -> dict | None:
    """$0 post-analyze arithmetic trial-anchor cross-check for built engines with signed `request.trials`.

    Reconciles primary outcomes against an independent multiplicative trial-efficacy anchor over the
    signed units and packages without calling any LLM. Returns None when not applicable.
    """
    from toolkit.spec import schema

    run_dir = os.path.abspath(run_dir)
    req_p = os.path.join(run_dir, "engine_build", "request.json")
    if not os.path.isfile(req_p):
        return None
    try:
        req_doc = json.loads(_safe_io().read_nofollow(run_dir, "engine_build/request.json")[0].decode("utf-8"))
        build = req_doc.get("build") if isinstance(req_doc, dict) else None
        trials = ((build or {}).get("request") or {}).get("trials") or []
    except Exception:  # noqa: BLE001
        return None
    if not trials:
        return None

    # Extract per-component target RR from signed published trial bands (midpoint of [lo, hi] for ratio trials)
    comp_rr: dict[str, list[float]] = {}
    for tr in trials:
        if not isinstance(tr, dict):
            continue
        comp = str(tr.get("component") or "").strip()
        pub = tr.get("published") if isinstance(tr.get("published"), dict) else {}
        lo, hi = pub.get("lower"), pub.get("upper")
        et = str(tr.get("estimand_type") or "ratio")
        if comp and isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            mid = 0.5 * (float(lo) + float(hi))
            if et == "ratio" and mid >= 0.0:
                comp_rr.setdefault(comp, []).append(mid)
            elif et in ("ve", "efficacy", "reduction") and -1.0 <= mid <= 1.0:
                comp_rr.setdefault(comp, []).append(max(0.0, 1.0 - mid))
    if not comp_rr:
        return None
    anchor_comp_rr = {c: sum(vs) / len(vs) for c, vs in comp_rr.items()}

    # Load primary results from analysis/point.yaml or analysis/cost_effectiveness.yaml
    th = thresholds()
    spec = schema.load(os.path.join(run_dir, spec_rel))
    pkgs = spec.packages()
    emap = (spec.raw.get("options") or {}).get("engine_map") or {}
    comp_pkg = (spec.raw.get("comparator") or {}).get("package") or next(iter(pkgs))

    pt_rel = "analysis/point.yaml"
    cea_rel = "analysis/cost_effectiveness.yaml"
    pkg_primary_rr: dict[str, float] = {}
    discrepancies: list[dict] = []
    primary_top = comp_pkg
    anchor_top = comp_pkg

    if os.path.isfile(os.path.join(run_dir, pt_rel)):
        pt = (yaml.safe_load(_safe_io().read_nofollow(run_dir, pt_rel)[0].decode("utf-8")) or {}).get("data") or {}
        primary_out = (spec.raw.get("objective") or {}).get("outcome") or next(iter(pt.get("averted") or ["cases"]))
        # Evaluate primary engine on sampled units to get full per-package outcomes for anchor comparison
        eng = spec.engine()
        ids = _sample_unit_ids(spec.unit_ids(), th["default_n_units"])
        ev1 = _evaluate_engine_on_units(spec, eng, ids)
        base_1 = sum(float(ev1["y"][u][comp_pkg]) for u in ids)
        for p in ev1["packages"]:
            if p == comp_pkg:
                continue
            yp = sum(float(ev1["y"][u][p]) for u in ids)
            pkg_primary_rr[p] = (yp / base_1) if base_1 > 1e-12 else 1.0
            if base_1 > 1e-12 and (base_1 - yp) > 1.01 * base_1:
                discrepancies.append({
                    "kind": "averted_exceeds_baseline",
                    "severity": "HIGH",
                    "package": p,
                    "detail": f"package {p!r} averted burden exceeds comparator baseline ({base_1:.4g})",
                })
        # Compare single-component & compound packages against multiplicative trial anchor
        pkg_rows = []
        max_eff_gap = 0.0
        best_p1, best_s1 = comp_pkg, -1e18
        best_p2, best_s2 = comp_pkg, -1e18
        for p, comps in sorted(pkgs.items()):
            if p == comp_pkg or p not in pkg_primary_rr:
                continue
            # Anchor RR = product of covered component trial RRs
            a_rr = 1.0
            covered_any = False
            for c in comps:
                for ec_k, ec_v in (emap.get(c) or {}).items():
                    if ec_k in anchor_comp_rr and ec_v not in (0, False, "none", "absent"):
                        a_rr *= anchor_comp_rr[ec_k]
                        covered_any = True
            if not covered_any:
                continue
            p_rr = pkg_primary_rr[p]
            eff_p, eff_a = 1.0 - p_rr, 1.0 - a_rr
            eff_gap = _rel_gap(eff_p, eff_a) if max(abs(eff_p), abs(eff_a)) > th["sign_inversion_tol"] else 0.0
            max_eff_gap = max(max_eff_gap, eff_gap)
            if ((eff_a > th["sign_inversion_tol"] and eff_p < -th["sign_inversion_tol"])
                    or (eff_a < -th["sign_inversion_tol"] and eff_p > th["sign_inversion_tol"])):
                discrepancies.append({
                    "kind": "trial_anchor_sign_inversion",
                    "severity": "HIGH",
                    "package": p,
                    "detail": (f"package {p!r} has primary RR={p_rr:.3f} (effect {eff_p:+.3f}) opposite in sign "
                               f"to signed trial anchor RR={a_rr:.3f} (effect {eff_a:+.3f})"),
                })
            cst = sum(float((ev1["costs"].get(u) or {}).get(p, 0.0)) for u in ids)
            s1 = (eff_p * base_1) / cst if cst > 1e-12 else (eff_p * base_1)
            s2 = (eff_a * base_1) / cst if cst > 1e-12 else (eff_a * base_1)
            if s1 > best_s1:
                best_s1, best_p1 = s1, p
            if s2 > best_s2:
                best_s2, best_p2 = s2, p
            pkg_rows.append({
                "package": p,
                "primary_rr": round(p_rr, 4),
                "secondary_rr": round(a_rr, 4),
                "effect_rel_gap": round(eff_gap, 4),
                "primary_cost": round(cst, 2),
                "secondary_cost": round(cst, 2),
                "cost_rel_gap": 0.0,
            })
        primary_top, anchor_top = best_p1, best_p2
        if not pkg_rows:
            return None
        status = (
            "accounting_discrepancy" if discrepancies
            else ("structural_divergence" if (primary_top != anchor_top or max_eff_gap > th["effect_divergence_rel"])
                  else "reconciled")
        )
        doc = {
            "schema": "analysis.cross_check/1",
            "mode": "trial_anchor",
            "produced_by": "harness",
            "producer": PRODUCER,
            "recorded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "spec_sha256": _file_sha256(run_dir, spec_rel),
            "primary": {"ref": "toolkit.engines.built:BuiltEngine", "name": ev1["engine_name"], "version": ev1["engine_version"]},
            "secondary": {"ref": "harness:multiplicative_trial_anchor", "name": "trial_anchor", "version": "1"},
            "thresholds": th,
            "status": status,
            "n_units": len(ids),
            "primary_outcome": primary_out,
            "comparator": comp_pkg,
            "baseline": {"primary": round(base_1, 4), "secondary": round(base_1, 4), "rel_gap": 0.0},
            "max_cost_rel_gap": 0.0,
            "max_effect_rel_gap": round(max_eff_gap, 4),
            "ranking": {
                "primary_top_package": primary_top,
                "secondary_top_package": anchor_top,
                "top_package_agrees": primary_top == anchor_top,
                "unit_concordance": 1.0 if primary_top == anchor_top else 0.0,
                "package_spearman": _spearman(
                    [1.0 - r["primary_rr"] for r in pkg_rows],
                    [1.0 - r["secondary_rr"] for r in pkg_rows],
                ),
            },
            "packages": pkg_rows,
            "discrepancies": discrepancies,
        }
        return _write_record(run_dir, doc)

    if os.path.isfile(os.path.join(run_dir, cea_rel)):
        # Standalone CEA: compare primary strategy health losses vs multiplicative trial anchor
        cea = (yaml.safe_load(_safe_io().read_nofollow(run_dir, cea_rel)[0].decode("utf-8")) or {}).get("data") or {}
        persps = cea.get("perspectives") or {}
        p0_key = next(iter(persps), None)
        if not p0_key:
            return None
        inc = ((persps[p0_key] or {}).get("incremental") or {}).get("strategies") or {}
        if comp_pkg not in inc:
            return None
        base_health = float((inc[comp_pkg] or {}).get("health") or 0.0)
        # In CEA, health is typically negative DALYs or positive QALYs; use delta_health_vs_ref relative to ref loss
        ref_loss = abs(base_health)
        if ref_loss <= 1e-12:
            return None
        pkg_rows = []
        max_eff_gap = 0.0
        for p, comps in sorted(pkgs.items()):
            if p == comp_pkg or p not in inc:
                continue
            a_rr = 1.0
            covered_any = False
            for c in comps:
                for ec_k, ec_v in (emap.get(c) or {}).items():
                    if ec_k in anchor_comp_rr and ec_v not in (0, False, "none", "absent"):
                        a_rr *= anchor_comp_rr[ec_k]
                        covered_any = True
            if not covered_any:
                continue
            dh = float((inc[p] or {}).get("delta_health_vs_ref") or 0.0)
            eff_p = dh / ref_loss
            p_rr = 1.0 - eff_p
            eff_a = 1.0 - a_rr
            eff_gap = _rel_gap(eff_p, eff_a) if max(abs(eff_p), abs(eff_a)) > th["sign_inversion_tol"] else 0.0
            max_eff_gap = max(max_eff_gap, eff_gap)
            if ((eff_a > th["sign_inversion_tol"] and eff_p < -th["sign_inversion_tol"])
                    or (eff_a < -th["sign_inversion_tol"] and eff_p > th["sign_inversion_tol"])):
                discrepancies.append({
                    "kind": "trial_anchor_sign_inversion",
                    "severity": "HIGH",
                    "package": p,
                    "detail": (f"CEA strategy {p!r} health gain ({eff_p:+.3f} of ref loss) is opposite in sign "
                               f"to signed trial anchor ({eff_a:+.3f})"),
                })
            cst = float((inc[p] or {}).get("cost") or 0.0)
            pkg_rows.append({
                "package": p,
                "primary_rr": round(p_rr, 4),
                "secondary_rr": round(a_rr, 4),
                "effect_rel_gap": round(eff_gap, 4),
                "primary_cost": round(cst, 2),
                "secondary_cost": round(cst, 2),
                "cost_rel_gap": 0.0,
            })
        if not pkg_rows:
            return None
        primary_top = max(pkg_rows, key=lambda r: 1.0 - r["primary_rr"])["package"]
        anchor_top = max(pkg_rows, key=lambda r: 1.0 - r["secondary_rr"])["package"]
        status = (
            "accounting_discrepancy" if discrepancies
            else ("structural_divergence" if (primary_top != anchor_top or max_eff_gap > th["effect_divergence_rel"])
                  else "reconciled")
        )
        doc = {
            "schema": "analysis.cross_check/1",
            "mode": "trial_anchor",
            "produced_by": "harness",
            "producer": PRODUCER,
            "recorded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "spec_sha256": _file_sha256(run_dir, spec_rel),
            "primary": {"ref": "toolkit.engines.built:BuiltEngine", "name": f"built:{(build or {}).get('id', 'engine')}", "version": "0.1"},
            "secondary": {"ref": "harness:multiplicative_trial_anchor", "name": "trial_anchor", "version": "1"},
            "thresholds": th,
            "status": status,
            "n_units": len(spec.unit_ids()),
            "primary_outcome": "health_measure",
            "comparator": comp_pkg,
            "baseline": {"primary": round(ref_loss, 4), "secondary": round(ref_loss, 4), "rel_gap": 0.0},
            "max_cost_rel_gap": 0.0,
            "max_effect_rel_gap": round(max_eff_gap, 4),
            "ranking": {
                "primary_top_package": primary_top,
                "secondary_top_package": anchor_top,
                "top_package_agrees": primary_top == anchor_top,
                "unit_concordance": 1.0 if primary_top == anchor_top else 0.0,
                "package_spearman": _spearman(
                    [1.0 - r["primary_rr"] for r in pkg_rows],
                    [1.0 - r["secondary_rr"] for r in pkg_rows],
                ),
            },
            "packages": pkg_rows,
            "discrepancies": discrepancies,
        }
        return _write_record(run_dir, doc)

    return None


def run_post_analyze(run_dir: str, *, spec_rel: str = "decision_spec.yaml") -> dict | None:
    """Post-ANALYZE dispatcher:
      1. If signed spec declares `engine.compare`, run dual-engine comparison against it.
      2. Else if a fresh `analysis/cross_check.yaml` matching current spec already exists, keep it.
      3. Else run `$0` trial-anchor check when applicable (built engine with signed trials).
    """
    from toolkit.spec import schema

    run_dir = os.path.abspath(run_dir)
    sp_path = os.path.join(run_dir, spec_rel)
    if not os.path.isfile(sp_path):
        return None
    spec = schema.load(sp_path)
    comp = getattr(spec, "engine_compare", None)
    if isinstance(comp, Mapping) and isinstance(comp.get("ref"), str):
        eng_cur = spec.raw.get("engine")
        p_ref = eng_cur.get("ref") if isinstance(eng_cur, Mapping) else (eng_cur if isinstance(eng_cur, str) else None)
        p_cfg = dict(eng_cur.get("config") or {}) if isinstance(eng_cur, Mapping) else {}
        if p_ref:
            return run_engine_pair(run_dir, p_ref, p_cfg, str(comp["ref"]), dict(comp.get("config") or {}),
                                   spec_rel=spec_rel)

    # Keep a fresh dual-engine cross_check written during ENGINE_CHOICE
    cur_sha = _file_sha256(run_dir, spec_rel)
    if os.path.isfile(os.path.join(run_dir, REL_PATH)):
        try:
            prev = yaml.safe_load(_safe_io().read_nofollow(run_dir, REL_PATH)[0].decode("utf-8"))
            if isinstance(prev, dict) and prev.get("spec_sha256") == cur_sha and prev.get("mode") == "dual_engine":
                return prev
        except Exception:  # noqa: BLE001
            pass

    return run_trial_anchor_check(run_dir, spec_rel=spec_rel)


def _load_current(run_dir: str) -> tuple[dict | None, str | None]:
    """Load `analysis/cross_check.yaml` if present and bound to current `decision_spec.yaml`."""
    full = os.path.join(run_dir, REL_PATH)
    if not os.path.lexists(full):
        return None, None
    try:
        raw, st = _safe_io().read_nofollow(run_dir, REL_PATH)
        if st.st_nlink > 1:
            return None, f"{REL_PATH} has multiple hard links"
        doc = yaml.safe_load(raw.decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return None, f"{REL_PATH} unreadable: {type(e).__name__}: {e}"
    if not isinstance(doc, dict) or doc.get("schema") != "analysis.cross_check/1":
        return None, f"{REL_PATH} has invalid schema"
    cur_sha = _file_sha256(run_dir, "decision_spec.yaml")
    if cur_sha and doc.get("spec_sha256") and doc.get("spec_sha256") != cur_sha:
        return None, None  # stale from prior spec draft
    return doc, None


def gate_findings(run_dir: str) -> list[dict]:
    """Emit structured `cross_check_discrepancy` findings when baselines/costs fail reconciliation."""
    doc, err = _load_current(run_dir)
    if err:
        return [{
            "kind": "cross_check_discrepancy",
            "severity": "HIGH",
            "stage": "ANALYZE",
            "target_stage": "ANALYZE",
            "key": "cross_check_file",
            "scope_declarable": False,
            "source": PRODUCER,
            "claim": err,
        }]
    if not doc or doc.get("status") != "accounting_discrepancy":
        return []
    out: list[dict] = []
    for idx, d in enumerate(doc.get("discrepancies") or []):
        if not isinstance(d, Mapping):
            continue
        sev = str(d.get("severity") or "MEDIUM").upper()
        if sev not in ("HIGH", "MEDIUM"):
            sev = "MEDIUM"
        dkind = str(d.get("kind") or f"disc_{idx}")
        pkg = d.get("package")
        key = f"{dkind}:{pkg}" if pkg else dkind
        out.append({
            "kind": "cross_check_discrepancy",
            "severity": sev,
            "stage": "ANALYZE",
            "target_stage": "ANALYZE",
            "key": key,
            "scope_declarable": sev == "MEDIUM",
            "source": PRODUCER,
            "claim": f"Cross-model accounting discrepancy ({doc.get('mode')}): {d.get('detail')}",
            "fix_requires": "Reconcile unit conversions, baseline scaling, or effect sign between primary engine and anchor.",
        })
    return out


def report_lines(run_dir: str) -> list[str]:
    """Render `## Multi-Model Structural Comparison` markdown lines for `report.md` when present."""
    doc, err = _load_current(run_dir)
    if err:
        return ["## Multi-Model Structural Comparison", "", f"Could not read {REL_PATH}: {err}", ""]
    if not doc:
        return []
    p_name = (doc.get("primary") or {}).get("name") or "primary"
    s_name = (doc.get("secondary") or {}).get("name") or "anchor"
    base = doc.get("baseline") or {}
    rk = doc.get("ranking") or {}
    lines = [
        "## Multi-Model Structural Comparison (harness-rendered)",
        "",
        f"- **Mode**: `{doc.get('mode')}` (`{p_name}` vs `{s_name}` over {doc.get('n_units')} matched unit(s))",
        f"- **Verdict**: `{doc.get('status')}`",
        f"- **Comparator (`{doc.get('comparator')}`) baseline**: primary `{base.get('primary')}`, "
        f"anchor `{base.get('secondary')}` (relative gap `{100.0 * float(base.get('rel_gap') or 0.0):.1f}%`)",
        f"- **Top strategy**: primary `{rk.get('primary_top_package')}` vs anchor `{rk.get('secondary_top_package')}` "
        f"({'agrees' if rk.get('top_package_agrees') else 'diverges'}; unit concordance "
        f"`{100.0 * float(rk.get('unit_concordance') or 0.0):.1f}%`)",
        "",
        "| package | primary RR | anchor RR | effect rel gap | primary cost | anchor cost |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in doc.get("packages") or []:
        lines.append(
            f"| `{r.get('package')}` | {r.get('primary_rr')} | {r.get('secondary_rr')} | "
            f"{100.0 * float(r.get('effect_rel_gap') or 0.0):.1f}% | "
            f"{r.get('primary_cost')} | {r.get('secondary_cost')} |"
        )
    discs = doc.get("discrepancies") or []
    if discs:
        lines += ["", "### Accounting Discrepancies", ""]
        for d in discs:
            lines.append(f"- **[{d.get('severity')}] {d.get('kind')}**: {d.get('detail')}")
    elif doc.get("status") == "structural_divergence":
        lines += [
            "",
            "Baselines and cost accounting reconcile within tolerance; divergence reflects structural or dynamic "
            "model differences between branches rather than an accounting error.",
        ]
    lines.append("")
    return lines


def _self_test() -> int:
    import tempfile

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    th = thresholds()
    ok(0.0 < th["baseline_gap_max_rel"] < th["severe_gap_rel"],
       f"XC0 thresholds loaded cleanly ({th})")

    # XC1: two agreeing evaluations -> reconciled, 0 gate findings
    ev_base = {
        "engine_name": "eng_a", "engine_version": "1", "primary_outcome": "cases",
        "comparator": "none", "packages": ["none", "p1", "p2"], "units": ["u1", "u2"],
        "y": {"u1": {"none": 100.0, "p1": 60.0, "p2": 40.0}, "u2": {"none": 200.0, "p1": 120.0, "p2": 80.0}},
        "costs": {"u1": {"none": 0.0, "p1": 50.0, "p2": 120.0}, "u2": {"none": 0.0, "p1": 100.0, "p2": 240.0}},
    }
    ev_agree = copy.deepcopy(ev_base)
    ev_agree["engine_name"] = "eng_b"
    ev_agree["y"]["u1"]["none"] = 105.0  # 5% baseline diff
    r1 = _reconcile_pair(ev_base, ev_agree, th)
    ok(r1["status"] == "reconciled" and not r1["discrepancies"] and r1["ranking"]["top_package_agrees"],
       f"XC1 agreeing pair reconciles cleanly ({r1['status']}, base_gap={r1['baseline']['rel_gap']})")

    # XC2: baseline gap 35% -> MEDIUM accounting_discrepancy; 60% -> HIGH accounting_discrepancy
    ev_med = copy.deepcopy(ev_base)
    ev_med["engine_name"] = "eng_med"
    ev_med["y"]["u1"]["none"] = 160.0
    ev_med["y"]["u2"]["none"] = 320.0  # total 480 vs 300 -> rel_gap = 180/480 = 0.375 (>0.25, <=0.50)
    r2_med = _reconcile_pair(ev_base, ev_med, th)
    ev_hi = copy.deepcopy(ev_base)
    ev_hi["engine_name"] = "eng_hi"
    ev_hi["y"]["u1"]["none"] = 300.0
    ev_hi["y"]["u2"]["none"] = 600.0  # total 900 vs 300 -> rel_gap = 0.667 (>0.50)
    r2_hi = _reconcile_pair(ev_base, ev_hi, th)
    ok(r2_med["status"] == "accounting_discrepancy"
       and r2_med["discrepancies"][0]["severity"] == "MEDIUM"
       and r2_hi["status"] == "accounting_discrepancy"
       and r2_hi["discrepancies"][0]["severity"] == "HIGH",
       f"XC2 unexplained baseline gaps emit MEDIUM (>25%) and HIGH (>50%) discrepancies ({r2_med['discrepancies']}, {r2_hi['discrepancies']})")

    # XC3: matched baselines (0% gap), divergent policy ranking -> structural_divergence, 0 gate findings
    ev_div = copy.deepcopy(ev_base)
    ev_div["engine_name"] = "eng_div"
    ev_div["y"]["u1"]["p1"], ev_div["y"]["u1"]["p2"] = 25.0, 75.0
    ev_div["y"]["u2"]["p1"], ev_div["y"]["u2"]["p2"] = 50.0, 150.0
    r3 = _reconcile_pair(ev_base, ev_div, th)
    ok(r3["status"] == "structural_divergence" and not r3["discrepancies"]
       and not r3["ranking"]["top_package_agrees"],
       f"XC3 matched baselines with flipped policy ranking -> structural_divergence, 0 errors ({r3['ranking']})")

    # XC4: end-to-end persistence, gate_findings, report_lines, stale spec handling, and sign inversion
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "decision_spec.yaml"), "w", encoding="utf-8").write("schema_version: 1\n")
        spec_sha = _file_sha256(td, "decision_spec.yaml")
        doc_div = {
            "schema": "analysis.cross_check/1", "mode": "dual_engine", "produced_by": "harness",
            "producer": PRODUCER, "recorded_at": "2026-01-01T00:00:00Z", "spec_sha256": spec_sha,
            "primary": {"ref": "e1", "name": "eng_a", "version": "1"},
            "secondary": {"ref": "e2", "name": "eng_div", "version": "1"},
            "thresholds": th, **r3,
        }
        _write_record(td, doc_div)
        gf_div = gate_findings(td)
        rl_div = "\n".join(report_lines(td))
        ok(gf_div == [] and "Multi-Model Structural Comparison" in rl_div and "diverges" in rl_div,
           f"XC4a structural_divergence emits 0 gate findings and renders report block (gf={gf_div})")

        doc_bad = dict(doc_div, **r2_hi)
        _write_record(td, doc_bad)
        gf_bad = gate_findings(td)
        ok(len(gf_bad) == 1 and gf_bad[0]["kind"] == "cross_check_discrepancy" and gf_bad[0]["severity"] == "HIGH"
           and gf_bad[0]["scope_declarable"] is False,
           f"XC4b severe accounting_discrepancy emits non-declarable HIGH gate finding ({gf_bad})")

        # Stale spec sha returns []
        open(os.path.join(td, "decision_spec.yaml"), "w", encoding="utf-8").write("schema_version: 1\n# changed\n")
        ok(gate_findings(td) == [] and report_lines(td) == [],
           "XC4c stale cross_check.yaml (spec changed) ignored cleanly")

        # Dual-engine real run on ToyEngine vs ToyEngine
        from toolkit.spec import schema as SCH
        d_pair = os.path.join(td, "pair")
        os.makedirs(d_pair)
        SCH.toy_spec(d_pair, n=6)
        res_pair = run_engine_pair(
            d_pair,
            "toolkit.engines.contract:ToyEngine", {},
            "toolkit.engines.contract:ToyEngine", {},
            n_units=4,
        )
        ok(res_pair.get("status") == "reconciled" and res_pair.get("n_units") == 4
           and res_pair["baseline"]["rel_gap"] == 0.0 and gate_findings(d_pair) == [],
           f"XC5 real dual-engine run_engine_pair writes cross_check.yaml and reconciles ({res_pair.get('status')})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    sys.exit(_self_test() if sys.argv[1:2] == ["--self-test"] else 2)
