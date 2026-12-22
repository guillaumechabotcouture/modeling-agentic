"""Layer-1 pure data/table formatting & offline DMB reproduction helpers for v5 -> DMB export.

Zero domain literals. Layer-1 module importing only stdlib, numpy, pandas, yaml, and Layer-0/1 `v3`.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib
import io
import json
import math
import os
import re
import secrets
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from v3.error_codes import PolicyThresholds
from v3.eval_protocol import make_batch_adapter
from v3.host_cea import summarize_scenarios
from v3.host_data import HostData
from v3.schema import ManifestV2, SchemaError

_POINT_COLS = ("point", "median", "mean", "value", "p50")
_LO_COLS = ("ci_low", "lo", "p05", "ci_lo", "q05", "low")
_HI_COLS = ("ci_high", "hi", "p95", "ci_hi", "q95", "high")
_WIDE_SKIP = frozenset({"scenario", "period", "seed", "draw_id", "stratum"})

DMB_SCENARIO_HEADER: tuple[str, ...] = (
    "scenario", "metric", "target_id", "point", "ci_low", "ci_high", "units_or_kind",
)
DMB_RAW_SCENARIO_HEADER: tuple[str, ...] = (
    "scenario", "target_id", "point", "ci_low", "ci_high", "units_or_kind",
)
DMB_CAL_FIT_HEADER: tuple[str, ...] = (
    "split", "period", "stratum", "metric", "observed", "modeled", "ci_low", "ci_high",
)

# Balanced-parenthesis-aware DOI regex (handles Lancet/Elsevier DOIs like 10.1016/S0140-6736(20)30183-5)
_DOI_RE = re.compile(r"(10\.\d{4,9}/(?:[^\s\"'<>\]\[,;()]+|\([^\s\"'<>\]\[,;()]+\))+)", re.I)
_PMID_RE = re.compile(r"(?:\bpmid[:\s#]*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{5,10})\b", re.I)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_URL_RE = re.compile(r"^https?://[a-z0-9.-]+\.[a-z]{2,}", re.I)


def fin_or_none(val: Any) -> float | None:
    """Return finite float or None (rejecting bools and non-finite numbers)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def int_or_none(val: Any) -> int | None:
    """Return int or None (rejecting bools)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _first_fin(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        if (fv := fin_or_none(row.get(k))) is not None:
            return fv
    return None


def _json_safe_period(val: Any) -> Any:
    if isinstance(val, (pd.Timestamp, dt.datetime, dt.date)):
        return val.isoformat()
    if isinstance(val, pd.Period):
        return str(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    return val


def parse_long_scenarios(rows: Sequence[Mapping[str, Any]], tgt_col: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse long-format scenarios CSV rows into nested {scenario: {target: summary}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        scen, tgt = str(row.get("scenario") or "").strip(), str(row.get(tgt_col) or "").strip()
        if not scen or not tgt:
            continue
        rec: dict[str, Any] = {
            "point": _first_fin(row, _POINT_COLS),
            "ci_low": _first_fin(row, _LO_COLS),
            "ci_high": _first_fin(row, _HI_COLS),
        }
        if row.get("units_or_kind"):
            rec["units_or_kind"] = str(row["units_or_kind"]).strip()
        out.setdefault(scen, {})[tgt] = rec
    return out


def parse_wide_scenarios(rows: Sequence[Mapping[str, Any]], fnames: Sequence[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse wide-format scenarios CSV rows into nested {scenario: {target: summary}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    t_cols = [c for c in fnames if c and c not in _WIDE_SKIP]
    for row in rows:
        scen = str(row.get("scenario") or "").strip()
        if not scen:
            continue
        for col in t_cols:
            if (val := fin_or_none(row.get(col))) is not None:
                out.setdefault(scen, {})[col] = {"point": val, "ci_low": None, "ci_high": None}
    return out


def _assert_metric_target_consistent(rows: Sequence[Mapping[str, Any]], fnames: Sequence[str]) -> None:
    if "metric" in fnames and "target_id" in fnames:
        for idx, r in enumerate(rows):
            m_val = str(r.get("metric") or "").strip()
            t_val = str(r.get("target_id") or "").strip()
            if m_val != t_val:
                raise SchemaError(f"scenarios.csv row {idx}: metric {m_val!r} != target_id {t_val!r}")


def normalize_scenarios_csv_text(raw_text: str) -> tuple[str, dict[str, dict[str, dict[str, Any]]], bool]:
    """Parse scenarios.csv text, enforce metric==target_id, and emit both `metric` and `target_id`."""
    reader = csv.DictReader(io.StringIO(raw_text))
    fnames, rows = list(reader.fieldnames or ()), list(reader)
    if not rows or "scenario" not in fnames:
        return ",".join(DMB_SCENARIO_HEADER) + "\n", {}, False
    _assert_metric_target_consistent(rows, fnames)
    tgt_col = (
        "metric" if "metric" in fnames
        else ("target_id" if "target_id" in fnames else ("target" if "target" in fnames else ""))
    )
    parsed = parse_long_scenarios(rows, tgt_col) if tgt_col else parse_wide_scenarios(rows, fnames)
    if "metric" in fnames and "target_id" in fnames:
        return raw_text, parsed, True
    lt = "\r\n" if "\r\n" in raw_text else "\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(DMB_SCENARIO_HEADER), lineterminator=lt)
    writer.writeheader()
    if tgt_col:
        for r in rows:
            tgt = str(r.get("metric") or r.get("target_id") or r.get("target") or "").strip()
            writer.writerow({
                "scenario": str(r.get("scenario") or "").strip(),
                "metric": tgt,
                "target_id": str(r.get("target_id") or tgt).strip(),
                "point": r.get("point", r.get("value", "")),
                "ci_low": r.get("ci_low", ""),
                "ci_high": r.get("ci_high", ""),
                "units_or_kind": r.get("units_or_kind", ""),
            })
        return buf.getvalue(), parsed, True
    for scen, tmap in parsed.items():
        for tgt, rec in tmap.items():
            writer.writerow({
                "scenario": scen, "metric": tgt, "target_id": tgt,
                "point": "" if rec["point"] is None else rec["point"],
                "ci_low": "" if rec["ci_low"] is None else rec["ci_low"],
                "ci_high": "" if rec["ci_high"] is None else rec["ci_high"],
                "units_or_kind": rec.get("units_or_kind", ""),
            })
    return buf.getvalue(), parsed, True


def scenarios_sha_matches(raw_bytes: bytes, expected_sha: str) -> bool:
    """Verify scenarios.csv SHA-256 directly or after stripping `metric` (requiring metric==target_id & preserving CRLF/LF)."""
    if not expected_sha:
        return True
    if f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}" == expected_sha:
        return True
    try:
        text = raw_bytes.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        fnames = list(reader.fieldnames or ())
        if fnames != list(DMB_SCENARIO_HEADER):
            return False
        rows = list(reader)
        _assert_metric_target_consistent(rows, fnames)
        for lt in ("\r\n", "\n") if "\r\n" in text else ("\n", "\r\n"):
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(DMB_RAW_SCENARIO_HEADER), lineterminator=lt)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in DMB_RAW_SCENARIO_HEADER})
            if f"sha256:{hashlib.sha256(buf.getvalue().encode('utf-8')).hexdigest()}" == expected_sha:
                return True
    except Exception:
        return False
    return False


def extract_holdout_metrics(holdout_rcpt: Mapping[str, Any] | None, host_nums: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized holdout predictive metrics from holdout receipt and host_numbers."""
    rep = holdout_rcpt.get("holdout_report") if isinstance(holdout_rcpt, Mapping) else None
    rep_m = rep if isinstance(rep, Mapping) else {}
    looks = int_or_none(holdout_rcpt.get("holdout_looks")) if isinstance(holdout_rcpt, Mapping) else None
    if looks is None:
        looks = int_or_none(host_nums.get("R:meta:holdout_looks"))
    wape = fin_or_none(rep_m.get("pooled_wape"))
    cov = fin_or_none(rep_m.get("coverage_95"))
    crps = fin_or_none(rep_m.get("mean_crps"))
    return {
        "wape": wape if wape is not None else fin_or_none(host_nums.get("R:holdout_wape")),
        "equal_group_wape": fin_or_none(rep_m.get("equal_group_wape")),
        "coverage_95": cov if cov is not None else fin_or_none(host_nums.get("R:holdout_coverage")),
        "mean_crps": crps if crps is not None else fin_or_none(host_nums.get("R:holdout_crps")),
        "persistence_wape": fin_or_none(rep_m.get("persistence_wape")),
        "holdout_looks": int(looks) if looks is not None else 0,
    }


def extract_export_spec_config(spec: Any) -> dict[str, Any]:
    """Extract sanitized non-vault evaluation configuration from a V5StudySpec for DMB export."""
    if spec is None:
        return {}
    s2a = getattr(spec, "stage2a_config", None)
    ho = getattr(spec, "holdout_config", None)
    cfg: dict[str, Any] = {}
    if s2a is not None:
        cfg["origin"] = _json_safe_period(getattr(s2a, "origin", None))
        cfg["horizon"] = int_or_none(getattr(s2a, "horizon", None))
        cfg["max_ppc_draws"] = int_or_none(getattr(s2a, "max_ppc_draws", None))
        cfg["fold_key"] = getattr(s2a, "fold_key", None)
    if ho is not None:
        cfg["holdout_origin"] = _json_safe_period(getattr(ho, "origin", None))
        cfg["holdout_horizon"] = int_or_none(getattr(ho, "horizon", None))
        cfg["scenarios"] = list(getattr(ho, "scenarios", ()) or ())
        cfg["baseline_scenario"] = getattr(ho, "baseline_scenario", None)
        cfg["discount_rate"] = fin_or_none(getattr(ho, "discount_rate", None))
        cfg["periods_per_year"] = fin_or_none(getattr(ho, "periods_per_year", None))
        cfg["driver_mode"] = getattr(ho, "driver_mode", None)
        allow = getattr(ho, "allowed_realized_drivers", None)
        cfg["allowed_realized_drivers"] = sorted(str(x) for x in allow) if allow is not None else None
        cfg["scored_targets"] = list(getattr(ho, "scored_targets", ()) or ())
        cfg["max_eval_draws"] = int_or_none(getattr(ho, "max_eval_draws", None))
        pic = getattr(ho, "policy_information_cutoff", None)
        cfg["policy_information_cutoff"] = _json_safe_period(pic) if pic is not None else None
    return {k: v for k, v in cfg.items() if v is not None}


def cal_fit_row(split: str, target: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Format one aggregate calibration summary record from a split/target score mapping."""
    wape = _first_fin(metrics, ("wape", "pooled_wape", "equal_group_wape"))
    pers = fin_or_none(metrics.get("persistence_wape"))
    host_bp = metrics.get("beats_persistence")
    if isinstance(host_bp, bool):
        beats = "true" if host_bp else "false"
    else:
        beats = "" if (wape is None or pers is None) else ("true" if wape <= pers else "false")
    cov, crps = fin_or_none(metrics.get("coverage_95")), fin_or_none(metrics.get("mean_crps"))
    n_rows = int_or_none(metrics.get("n_rows"))
    return {
        "split": split, "target": target,
        "n_rows": "" if n_rows is None else str(n_rows),
        "wape": "" if wape is None else f"{wape:.6g}",
        "coverage_95": "" if cov is None else f"{cov:.6g}",
        "mean_crps": "" if crps is None else f"{crps:.6g}",
        "persistence_wape": "" if pers is None else f"{pers:.6g}",
        "beats_persistence": beats,
    }


def rows_for_split(split: str, report: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Expand one split score report into per-target plus overall aggregate summary records."""
    if not isinstance(report, Mapping) or not report:
        return []
    rows: list[dict[str, Any]] = []
    per_t = report.get("per_target")
    if isinstance(per_t, Mapping):
        for tid, sub in sorted(per_t.items()):
            if isinstance(sub, Mapping):
                rows.append(cal_fit_row(split, str(tid), sub))
    has_ov = any(report.get(k) is not None for k in ("n_rows", "pooled_wape", "equal_group_wape", "coverage_95", "mean_crps"))
    if has_ov or rows:
        rows.append(cal_fit_row(split, "overall", report))
    return rows


def _fmt_num(val: Any) -> str:
    fv = fin_or_none(val)
    return "" if fv is None else f"{fv:.8g}"


def _fmt_report_decimal(val: float) -> str:
    """Format a finite float as non-scientific decimal prose so regex numeric extractors match 100%."""
    if not math.isfinite(val):
        return ""
    if val == 0.0:
        return "0"
    d = Decimal(f"{val:.8g}")
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _extract_obs_fit_rows(report: Mapping[str, Any] | None, out_split: str) -> list[dict[str, str]]:
    if not isinstance(report, Mapping):
        return []
    raw_rows = report.get("fit_rows")
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
        return []
    out: list[dict[str, str]] = []
    for r in raw_rows:
        if not isinstance(r, Mapping):
            continue
        obs, mod = fin_or_none(r.get("observed")), fin_or_none(r.get("modeled"))
        if obs is None or mod is None:
            continue
        out.append({
            "split": out_split,
            "period": str(r.get("period", "")),
            "stratum": str(r.get("stratum", "")),
            "metric": str(r.get("metric") or r.get("target") or ""),
            "observed": _fmt_num(obs),
            "modeled": _fmt_num(mod),
            "ci_low": _fmt_num(r.get("ci_low")),
            "ci_high": _fmt_num(r.get("ci_high")),
        })
    return out


def build_calibration_fit_rows(
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    *,
    published: bool,
) -> list[dict[str, str]]:
    """Build disjoint per-observation calibration_fit.csv rows for train, val (rolling), and unlocked holdout."""
    rows: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _extend_disjoint(items: Sequence[dict[str, str]], sp_label: str) -> None:
        for r in items:
            key = (r["period"].strip(), r["stratum"].strip(), r["metric"].strip())
            if key in seen_keys:
                raise SchemaError(f"Overlapping calibration split key {key} in split {sp_label!r}")
            seen_keys.add(key)
            rows.append(r)

    if isinstance(s2a_rcpt, Mapping):
        _extend_disjoint(_extract_obs_fit_rows(s2a_rcpt.get("train_report"), "train"), "train")
        _extend_disjoint(_extract_obs_fit_rows(s2a_rcpt.get("rolling_report"), "val"), "val")
    if published and isinstance(ho_rcpt, Mapping):
        _extend_disjoint(_extract_obs_fit_rows(ho_rcpt.get("holdout_report"), "holdout"), "holdout")
    return rows


def render_calibration_fit_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Serialize per-observation calibration_fit rows to CSV."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(DMB_CAL_FIT_HEADER), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in DMB_CAL_FIT_HEADER})
    return buf.getvalue()


def _put_unique_key(target: dict[str, Any], raw_map: dict[str, str], base_key: str, raw_id: str, val: Any) -> None:
    key = base_key
    if key in raw_map and raw_map[key] != raw_id:
        key = f"{key}_h{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()[:6]}"
    raw_map[key] = raw_id
    target[key] = val


def build_calibration_json(
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    host_nums: Mapping[str, Any],
    *,
    published: bool,
) -> dict[str, Any]:
    """Build aggregate output/calibration.json containing split summaries and collision-free benchmarks."""
    splits: dict[str, Any] = {}
    if isinstance(s2a_rcpt, Mapping):
        for sname, rkey in (("train", "train_report"), ("rolling", "rolling_report")):
            rep = s2a_rcpt.get(rkey)
            if isinstance(rep, Mapping) and rep:
                splits[sname] = {k: v for k, v in rep.items() if k != "fit_rows"}
                splits[sname]["summary_rows"] = rows_for_split(sname, rep)
    ho_rep = ho_rcpt.get("holdout_report") if (published and isinstance(ho_rcpt, Mapping)) else None
    if isinstance(ho_rep, Mapping) and ho_rep:
        splits["holdout"] = {k: v for k, v in ho_rep.items() if k != "fit_rows"}
        splits["holdout"]["summary_rows"] = rows_for_split("holdout", ho_rep)
    elif published and any(k in host_nums for k in ("R:holdout_wape", "R:holdout_coverage", "R:holdout_crps")):
        splits["holdout"] = {
            "pooled_wape": fin_or_none(host_nums.get("R:holdout_wape")),
            "coverage_95": fin_or_none(host_nums.get("R:holdout_coverage")),
            "mean_crps": fin_or_none(host_nums.get("R:holdout_crps")),
        }

    fit_rows = build_calibration_fit_rows(s2a_rcpt, ho_rcpt, published=published)
    emp_bench: dict[str, dict[str, float]] = {}
    bench_raw: dict[str, str] = {}
    by_metric: dict[str, list[tuple[float, float]]] = {}
    for r in fit_rows:
        obs, mod = fin_or_none(r.get("observed")), fin_or_none(r.get("modeled"))
        if obs is None or mod is None:
            continue
        mt, per, st = str(r.get("metric") or ""), str(r.get("period") or ""), str(r.get("stratum") or "")
        if mt:
            by_metric.setdefault(mt, []).append((obs, mod))
            base_k = "|".join(p for p in (per, st, mt) if p)
            raw_id = f"{per}\x00{st}\x00{mt}"
            _put_unique_key(emp_bench, bench_raw, base_k, raw_id, {"observed": obs, "modeled": mod})
    for mt, pairs in sorted(by_metric.items()):
        _put_unique_key(
            emp_bench, bench_raw, f"mean_{mt}", f"mean\x00{mt}",
            {"observed": float(np.mean([o for o, _ in pairs])), "modeled": float(np.mean([m for _, m in pairs]))},
        )

    holdout_val: dict[str, Any] = {}
    for sk in ("holdout", "rolling"):
        if sk in splits:
            holdout_val[sk] = {
                "wape": splits[sk].get("pooled_wape"),
                "coverage_95": splits[sk].get("coverage_95"),
                "mean_crps": splits[sk].get("mean_crps"),
                "persistence_wape": splits[sk].get("persistence_wape"),
            }
    return {
        "schema_version": 2,
        "splits": splits,
        "empirical_benchmarks": emp_bench,
        "holdout_validation": holdout_val,
    }


def _slug_key(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_")


def build_dmb_scalar_outputs(
    scenarios_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cea_summary: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Deterministically build collision-free DMB answer.json `scalar_outputs` from scenario & CEA summaries."""
    scalars: dict[str, dict[str, Any]] = {}
    used_raw: dict[str, str] = {}
    for scen in sorted(scenarios_map):
        tmap = scenarios_map[scen]
        if not isinstance(tmap, Mapping):
            continue
        for tgt in sorted(tmap):
            rec = tmap[tgt]
            if not isinstance(rec, Mapping):
                continue
            pt = fin_or_none(rec.get("point"))
            if pt is None:
                continue
            _put_unique_key(
                scalars, used_raw, _slug_key(f"{scen}_{tgt}"), f"scen:{scen}\x00{tgt}",
                {
                    "point": pt,
                    "ci_low": fin_or_none(rec.get("ci_low")),
                    "ci_high": fin_or_none(rec.get("ci_high")),
                    "unit": str(rec.get("units_or_kind") or "count"),
                },
            )
    if isinstance(cea_summary, Mapping) and cea_summary.get("available"):
        frontier = cea_summary.get("frontier")
        if isinstance(frontier, Sequence) and not isinstance(frontier, (str, bytes)):
            for row in frontier:
                if not isinstance(row, Mapping):
                    continue
                strat = str(row.get("strategy") or "").strip()
                if not strat:
                    continue
                for fk, unit in (("icer", "cost_per_health_unit"), ("inc_cost", "cost"), ("inc_effect", "health_unit")):
                    val = fin_or_none(row.get(fk))
                    if val is not None:
                        _put_unique_key(
                            scalars, used_raw, _slug_key(f"{strat}_{fk}"), f"cea:{strat}\x00{fk}",
                            {"point": val, "ci_low": None, "ci_high": None, "unit": unit},
                        )
    return scalars


def build_dmb_decisions(
    host_dec: Mapping[str, Any],
    scenarios_map: Mapping[str, Mapping[str, Any]],
    cea_summary: Mapping[str, Any] | None,
    *,
    published: bool,
    spec_doc: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build deterministic DMB `decisions` and `scope_declarations` from locked host outputs."""
    verdict = str(host_dec.get("verdict") or "WITHHELD") if published else "BLOCKED"
    tiers = dict(host_dec.get("claim_tiers") or {})
    frontier_strats: list[str] = []
    if isinstance(cea_summary, Mapping) and cea_summary.get("available"):
        fs = cea_summary.get("frontier_strategies")
        if isinstance(fs, Sequence) and not isinstance(fs, (str, bytes)):
            frontier_strats = [str(s) for s in fs if str(s).strip()]
        if not frontier_strats:
            fr = cea_summary.get("frontier")
            if isinstance(fr, Sequence) and not isinstance(fr, (str, bytes)):
                frontier_strats = [str(r["strategy"]) for r in fr if isinstance(r, Mapping) and r.get("strategy")]
    all_scens = sorted(scenarios_map.keys())
    ranking = list(dict.fromkeys([*frontier_strats, *all_scens]))

    if not published:
        primary = f"Decision withheld ({verdict}): study blocked prior to sealed holdout evaluation."
    elif verdict == "WITHHELD":
        primary = "Policy decision withheld pending resolution of open pivotal or verification blockers."
    elif frontier_strats:
        primary = f"Host-verified ({verdict}) frontier strategy set: {', '.join(frontier_strats)}."
    elif ranking:
        primary = f"Host-verified ({verdict}) scenario comparison completed across: {', '.join(ranking)}."
    else:
        primary = f"Study completed with host verdict {verdict}."

    flips: list[str] = []
    open_piv = host_dec.get("open_pivotal_findings") or []
    if isinstance(open_piv, Sequence) and not isinstance(open_piv, (str, bytes)):
        for f in open_piv:
            if isinstance(f, Mapping):
                fid = str(f.get("finding_id") or "")
                exp = str(f.get("explanation") or f.get("check") or "").strip()
                if exp or fid:
                    flips.append(f"{fid}: {exp}".strip(": "))
    bvs = host_dec.get("blocking_violations") or []
    if isinstance(bvs, Sequence) and not isinstance(bvs, (str, bytes)):
        for v in bvs:
            if isinstance(v, Mapping):
                flips.append(f"{v.get('code', 'VIOLATION')}: {v.get('detail', '')}".strip(": "))
    if not flips:
        flips.append("Material shifts in key calibrated parameters, intervention unit costs, or willingness-to-pay thresholds.")

    scope_decls: list[str] = [f"Host study verdict: {verdict}."]
    if tiers:
        scope_decls.append("Claim evidence tiers: " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())) + ".")
    if isinstance(spec_doc, Mapping):
        if spec_doc.get("policy_information_cutoff") is not None:
            scope_decls.append(f"Policy information cutoff: {spec_doc['policy_information_cutoff']}.")
        if spec_doc.get("driver_mode"):
            scope_decls.append(f"Exogenous driver mode: {spec_doc['driver_mode']}.")
    for f_txt in flips[:5]:
        if f_txt not in scope_decls:
            scope_decls.append(f"Limitation / decision-flip condition: {f_txt}")

    decisions = {
        "primary_recommendation": primary,
        "strategy_ranking": ranking,
        "conditions_that_flip_decision": flips,
        "verdict": verdict,
        "claim_tiers": tiers,
    }
    return decisions, scope_decls


def _clean_doi(raw: str) -> str:
    txt = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(raw or "").strip(), flags=re.I)
    if m := _DOI_RE.search(txt):
        return m.group(1).rstrip(".,;:")
    return ""


def _classify_ref_str(raw: str) -> dict[str, str]:
    s = str(raw or "").strip()
    if not s:
        return {}
    out: dict[str, str] = {}
    if _URL_RE.match(s):
        out["url"] = s
    if doi := _clean_doi(s):
        out["doi"] = doi
    if m := _PMID_RE.search(s):
        out["pmid"] = m.group(1)
    if not out:
        out["citation"] = s
    return out


def _parse_paper_entry(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    url = str(raw.get("url") or "").strip()
    cit = str(raw.get("citation") or "").strip()
    title = str(raw.get("title") or "").strip()
    doi = _clean_doi(str(raw.get("doi") or ""))
    pmid_raw = str(raw.get("pmid") or "").strip()
    pmid = re.sub(r"^pmid[:\s#]*", "", pmid_raw, flags=re.I) if pmid_raw else ""
    if pmid and not re.fullmatch(r"\d{5,10}", pmid):
        pmid = ""
    blob = f"{url} {cit} {title}"
    if not doi:
        doi = _clean_doi(blob)
    if not pmid and (m := _PMID_RE.search(blob)):
        pmid = m.group(1)
    if not url and doi:
        url = f"https://doi.org/{doi}"
    elif not url and pmid:
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if not (doi or pmid or _URL_RE.match(url)):
        return None
    entry: dict[str, Any] = {}
    if title:
        entry["title"] = title
    if cit:
        entry["citation"] = cit
    if doi:
        entry["doi"] = doi
    if pmid:
        entry["pmid"] = pmid
    if _URL_RE.match(url):
        entry["url"] = url
    if m_yr := _YEAR_RE.search(cit or title):
        entry["year"] = int(m_yr.group(1))
    return entry


def summarize_draws_quantiles(draws_df: pd.DataFrame | None) -> dict[str, dict[str, float | None]]:
    """Compute finite median, 95% credible intervals, and overflow-safe SD per numeric column."""
    if not isinstance(draws_df, pd.DataFrame) or draws_df.empty:
        return {}
    out: dict[str, dict[str, float | None]] = {}
    for col in sorted(draws_df.columns):
        if col == "hypothesis_id" or pd.api.types.is_bool_dtype(draws_df[col]):
            continue
        if not pd.api.types.is_numeric_dtype(draws_df[col]):
            continue
        arr = draws_df[col].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        med, lo, hi = fin_or_none(np.median(arr)), fin_or_none(np.quantile(arr, 0.025)), fin_or_none(np.quantile(arr, 0.975))
        if med is None or lo is None or hi is None:
            continue
        centered = arr - med
        scale = float(np.max(np.abs(centered)))
        sd = 0.0 if scale == 0.0 else fin_or_none(scale * float(np.std(centered / scale)))
        out[str(col)] = {"median": med, "ci_low": lo, "ci_high": hi, "sd": sd}
    return out


def build_dmb_bibliography(
    sources_doc: Mapping[str, Any] | Sequence[Any] | None,
    evidence_rows: Sequence[Mapping[str, Any]],
    manifest_dict: Mapping[str, Any] | None,
    draws_summary: Mapping[str, Mapping[str, float | None]],
) -> dict[str, Any]:
    """Deterministically build output/bibliography.json (`papers` + `parameters`) without fabricating provenance."""
    raw_sources: list[Mapping[str, Any]] = []
    if isinstance(sources_doc, Mapping) and isinstance(sources_doc.get("sources"), list):
        raw_sources = [x for x in sources_doc["sources"] if isinstance(x, Mapping)]
    elif isinstance(sources_doc, Sequence) and not isinstance(sources_doc, (str, bytes)):
        raw_sources = [x for x in sources_doc if isinstance(x, Mapping)]

    papers: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_paper(rec: dict[str, Any] | None) -> None:
        if not rec:
            return
        key = (
            f"doi:{rec['doi'].lower()}" if rec.get("doi")
            else (f"pmid:{rec['pmid']}" if rec.get("pmid") else f"url:{rec.get('url', '').lower().rstrip('/')}")
        )
        if not key or key.endswith(":") or key in seen:
            return
        seen.add(key)
        papers.append(rec)

    for item in raw_sources:
        _add_paper(_parse_paper_entry(item))

    params: list[dict[str, Any]] = []
    seen_ev_sig: set[tuple[str, str, str, float]] = set()
    seen_param_names: set[str] = set()
    for row in evidence_rows:
        pname = str(row.get("parameter") or "").strip()
        val = fin_or_none(row.get("value"))
        src = str(row.get("source_url_or_doi") or "").strip()
        ref_info = _classify_ref_str(src) if src else {}
        if ref_info:
            _add_paper(_parse_paper_entry(ref_info))
        if not pname or val is None:
            continue
        pop = str(row.get("population") or "").strip()
        endp = str(row.get("endpoint") or "").strip()
        sig = (pname.lower(), pop.lower(), endp.lower(), round(val, 12))
        if sig in seen_ev_sig:
            continue
        seen_ev_sig.add(sig)
        p_rec: dict[str, Any] = {
            "name": pname, "value": val, "unit": str(row.get("unit") or ""),
            "population": pop, "endpoint": endp,
        }
        if (lo := fin_or_none(row.get("low"))) is not None:
            p_rec["low"] = lo
        if (hi := fin_or_none(row.get("high"))) is not None:
            p_rec["high"] = hi
        if ref_info.get("doi"):
            p_rec["source_doi"] = ref_info["doi"]
        if ref_info.get("pmid"):
            p_rec["source_pmid"] = ref_info["pmid"]
        if ref_info.get("url"):
            p_rec["source_url"] = ref_info["url"]
        elif ref_info.get("citation"):
            p_rec["source"] = ref_info["citation"]
        params.append(p_rec)
        seen_param_names.add(pname.lower())

    m_params = manifest_dict.get("parameters") if isinstance(manifest_dict, Mapping) else None
    if isinstance(m_params, Sequence) and not isinstance(m_params, (str, bytes)):
        for mp in m_params:
            if not isinstance(mp, Mapping):
                continue
            pname = str(mp.get("name") or "").strip()
            if not pname or pname.lower() in seen_param_names:
                continue
            dstat = draws_summary.get(pname) or {}
            lo_b = fin_or_none(mp.get("lower", mp.get("lower_bound")))
            hi_b = fin_or_none(mp.get("upper", mp.get("upper_bound")))
            val = fin_or_none(dstat.get("median"))
            if val is None and lo_b is not None and hi_b is not None:
                val = 0.5 * (lo_b + hi_b)
            if val is None:
                continue
            p_rec = {
                "name": pname, "value": val, "role": str(mp.get("role") or ""),
                "lower": lo_b, "upper": hi_b,
            }
            if dstat:
                p_rec["ci_low"] = dstat.get("ci_low")
                p_rec["ci_high"] = dstat.get("ci_high")
            params.append(p_rec)
            seen_param_names.add(pname.lower())

    return {"schema_version": 2, "papers": papers, "parameters": params}


def build_dmb_model_spec(
    manifest_dict: Mapping[str, Any] | None,
    proposal_doc: Mapping[str, Any] | None,
    spec_doc: Mapping[str, Any] | None,
    host_dec: Mapping[str, Any],
    scenarios_map: Mapping[str, Mapping[str, Any]],
    evidence_rows: Sequence[Mapping[str, Any]],
    strata: Sequence[str] = (),
) -> dict[str, Any]:
    """Deterministically translate manifest.yaml + proposal/spec into DMB output/model_spec.yaml."""
    m = manifest_dict if isinstance(manifest_dict, Mapping) else {}
    p = proposal_doc if isinstance(proposal_doc, Mapping) else {}
    s = spec_doc if isinstance(spec_doc, Mapping) else {}
    eng = m.get("engine") if isinstance(m.get("engine"), Mapping) else {}
    paradigm = str(eng.get("paradigm") or "mechanistic_model")
    integrator = str(eng.get("integrator") or "fixed_dt")

    comps = list(s.get("scenarios") or p.get("scenarios") or sorted(scenarios_map.keys()) or ["baseline"])
    m_targets = [
        str(t.get("target_id")) for t in (m.get("targets") or [])
        if isinstance(t, Mapping) and t.get("target_id")
    ]
    outcomes = m_targets or list(s.get("scored_targets") or p.get("targets") or ["primary_outcome"])

    pops = sorted({str(r.get("population")).strip() for r in evidence_rows if str(r.get("population") or "").strip()})
    geo = str(p.get("geography") or s.get("geography") or (", ".join(sorted(strata)) if strata else "study_defined"))
    target_pop = str(p.get("target_population") or s.get("target_population") or (", ".join(pops[:6]) if pops else "study_population"))

    dr = fin_or_none(s.get("discount_rate"))
    if dr is None:
        dr = fin_or_none(p.get("discount_rate"))
    ppy = fin_or_none(s.get("periods_per_year"))
    if ppy is None:
        ppy = fin_or_none(p.get("periods_per_year"))
    time_horizon = {
        "train_origin": s.get("origin", p.get("origin")),
        "rolling_horizon": s.get("horizon", p.get("horizon")),
        "holdout_origin": s.get("holdout_origin", p.get("holdout_origin")),
        "policy_horizon": s.get("holdout_horizon", p.get("policy_horizon", p.get("holdout_periods"))),
        "periods_per_year": 1.0 if ppy is None else ppy,
        "discount_rate": 0.03 if dr is None else dr,
    }

    assumptions: list[str] = [
        f"Model engine paradigm={paradigm}, integrator={integrator}.",
        f"Baseline scenario={s.get('baseline_scenario', p.get('baseline_scenario', comps[0]))}; "
        f"driver_mode={s.get('driver_mode', p.get('driver_mode', 'frozen_at_origin'))}.",
    ]
    hyps = m.get("active_hypotheses") or []
    if isinstance(hyps, Sequence) and not isinstance(hyps, (str, bytes)) and hyps:
        h_desc = ", ".join(f"{h.get('id')} (w={h.get('weight')})" for h in hyps if isinstance(h, Mapping))
        assumptions.append(f"Active hypothesis ensemble: {h_desc}.")
    if m.get("contract_levers"):
        assumptions.append(f"Billable contract levers: {list(m['contract_levers'])}.")

    limitations: list[str] = [f"Host-assigned study verdict: {host_dec.get('verdict', 'WITHHELD')}."]
    for f in (host_dec.get("open_pivotal_findings") or []):
        if isinstance(f, Mapping):
            limitations.append(f"Open finding {f.get('finding_id', '')}: {f.get('explanation', '')}".strip())
    for v in (host_dec.get("blocking_violations") or []):
        if isinstance(v, Mapping):
            limitations.append(f"Blocking violation {v.get('code', '')}: {v.get('detail', '')}".strip())
    if s.get("policy_information_cutoff") is not None:
        limitations.append(f"Information cutoff frozen at period {s['policy_information_cutoff']}.")

    return {
        "schema_version": 2, "geography": geo, "target_population": target_pop,
        "time_horizon": time_horizon, "paradigm": paradigm, "integrator": integrator,
        "comparators": comps, "primary_outcomes": outcomes, "assumptions": assumptions, "limitations": limitations,
    }


def build_dmb_sensitivity_json(
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    scenarios_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cea_summary: Mapping[str, Any] | None,
    draws_summary: Mapping[str, Mapping[str, float | None]],
    *,
    published: bool,
) -> dict[str, Any]:
    """Build structured output/sensitivity.json from real host posterior, probe, scenario, and CEA outputs."""
    analyses: list[dict[str, Any]] = []
    if draws_summary:
        analyses.append({
            "name": "posterior_parameter_uncertainty",
            "type": "probabilistic_posterior_quantiles",
            "n_parameters": len(draws_summary),
            "parameters": dict(draws_summary),
        })
    if scenarios_map:
        scen_uq: dict[str, dict[str, Any]] = {}
        for scen, tmap in sorted(scenarios_map.items()):
            for tgt, rec in sorted(tmap.items()):
                pt, lo, hi = fin_or_none(rec.get("point")), fin_or_none(rec.get("ci_low")), fin_or_none(rec.get("ci_high"))
                if pt is not None:
                    rel_w = fin_or_none((hi - lo) / max(abs(pt), 1e-9)) if (lo is not None and hi is not None) else None
                    scen_uq[f"{scen}:{tgt}"] = {"point": pt, "ci_low": lo, "ci_high": hi, "relative_width": rel_w}
        if scen_uq:
            analyses.append({
                "name": "scenario_probabilistic_uncertainty",
                "type": "ensemble_credible_intervals",
                "n_metrics": len(scen_uq),
                "metrics": scen_uq,
            })
    probes = s2a_rcpt.get("probe_summary") if isinstance(s2a_rcpt, Mapping) else None
    if isinstance(probes, Mapping) and probes.get("levers"):
        analyses.append({
            "name": "host_perturbation_probes",
            "type": "structural_lever_sensitivity",
            "ran": bool(probes.get("ran")),
            "levers": dict(probes["levers"]),
        })
    if published and isinstance(cea_summary, Mapping) and cea_summary.get("available"):
        analyses.append({
            "name": "cea_efficiency_frontier",
            "type": "economic_dominance_and_icer",
            "baseline_scenario": cea_summary.get("baseline_scenario"),
            "discount_rate": cea_summary.get("discount_rate"),
            "frontier": list(cea_summary.get("frontier") or []),
        })
    split_val: dict[str, Any] = {}
    if isinstance(s2a_rcpt, Mapping):
        for sk, rk in (("train", "train_report"), ("rolling", "rolling_report")):
            rep = s2a_rcpt.get(rk)
            if isinstance(rep, Mapping) and rep:
                split_val[sk] = {"wape": fin_or_none(rep.get("pooled_wape")), "coverage_95": fin_or_none(rep.get("coverage_95"))}
    if published and isinstance(ho_rcpt, Mapping) and isinstance(ho_rcpt.get("holdout_report"), Mapping):
        hr = ho_rcpt["holdout_report"]
        split_val["holdout"] = {"wape": fin_or_none(hr.get("pooled_wape")), "coverage_95": fin_or_none(hr.get("coverage_95"))}
    if split_val:
        analyses.append({
            "name": "temporal_split_validation_sensitivity",
            "type": "out_of_sample_predictive_stability",
            "splits": split_val,
        })
    return {"schema_version": 2, "analyses": analyses}


def build_stage1_data_manifest(
    file_records: Sequence[tuple[str, str, str]],
    visible_sources: Mapping[str, Any],
    *,
    ev_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build scrubbed DMB data_collected/manifest.json using only explicit dataset provenance (never positional)."""
    raw_srcs = visible_sources.get("sources") if isinstance(visible_sources, Mapping) else None
    src_entries = [x for x in raw_srcs if isinstance(x, Mapping)] if isinstance(raw_srcs, list) else []
    explicit_by_file: dict[str, str] = {}
    non_doi_urls: list[str] = []
    all_urls: list[str] = []
    for item in src_entries:
        u = str(item.get("url") or "").strip()
        if not _URL_RE.match(u):
            continue
        all_urls.append(u)
        if not _clean_doi(u):
            non_doi_urls.append(u)
        for fk in ("filename", "file", "dataset", "path"):
            if fname := str(item.get(fk) or "").strip():
                explicit_by_file[fname] = u
                explicit_by_file[Path(fname).name] = u

    ev_url = ""
    if isinstance(ev_df, pd.DataFrame) and not ev_df.empty and "source_url_or_doi" in ev_df.columns:
        for raw_s in ev_df["source_url_or_doi"].dropna().tolist():
            ref = _classify_ref_str(str(raw_s))
            if ref.get("url"):
                ev_url = ref["url"]
                break
            if ref.get("doi"):
                ev_url = f"https://doi.org/{ref['doi']}"
                break

    datasets: list[dict[str, Any]] = []
    for rel_name, hex_sha, desc in file_records:
        clean_hex = hex_sha[7:] if hex_sha.startswith("sha256:") else hex_sha
        rec: dict[str, Any] = {"filename": rel_name, "sha256": clean_hex.lower(), "description": desc}
        matched_u = explicit_by_file.get(rel_name) or explicit_by_file.get(Path(rel_name).name) or ""
        if not matched_u and rel_name == "literature_evidence.csv":
            matched_u = ev_url
        elif not matched_u and rel_name == "observations.csv":
            matched_u = non_doi_urls[0] if non_doi_urls else (all_urls[0] if len(all_urls) == 1 else "")
        if matched_u:
            rec["source_url"] = matched_u
        datasets.append(rec)
    out: dict[str, Any] = {"schema_version": 2, "datasets": datasets}
    if non_doi_urls:
        out["source_url"] = non_doi_urls[0]
    elif len(all_urls) == 1:
        out["source_url"] = all_urls[0]
    return out


def augment_report_with_traceability(
    brief_text: str,
    answer: Mapping[str, Any],
    bibliography: Mapping[str, Any] | None,
) -> str:
    """Preserve Stage-5 rendered brief verbatim and append fixed-point decimal scalar & reference tables."""
    base = str(brief_text or "").rstrip()
    additions: list[str] = []
    scalars = answer.get("scalar_outputs") if isinstance(answer, Mapping) else None
    if isinstance(scalars, Mapping) and scalars:
        rows = ["## Host-Locked Quantitative Summary", "", "| Metric | Point | 95% CI | Unit |", "| --- | ---: | --- | --- |"]
        for k, rec in sorted(scalars.items()):
            if not isinstance(rec, Mapping):
                continue
            pt = fin_or_none(rec.get("point"))
            if pt is None:
                continue
            lo, hi = fin_or_none(rec.get("ci_low")), fin_or_none(rec.get("ci_high"))
            ci_s = f"[{_fmt_report_decimal(lo)}, {_fmt_report_decimal(hi)}]" if (lo is not None and hi is not None) else "—"
            rows.append(f"| `{k}` | {_fmt_report_decimal(pt)} | {ci_s} | {rec.get('unit', '')} |")
        if len(rows) > 4:
            additions.append("\n".join(rows))

    papers = bibliography.get("papers") if isinstance(bibliography, Mapping) else None
    if isinstance(papers, Sequence) and not isinstance(papers, (str, bytes)) and papers:
        ref_lines = ["## Verified References", ""]
        for idx, p in enumerate(papers, 1):
            if not isinstance(p, Mapping):
                continue
            parts = [str(p.get(k)).strip() for k in ("citation", "title", "doi", "pmid", "url") if str(p.get(k) or "").strip()]
            if parts:
                ref_lines.append(f"{idx}. " + " — ".join(dict.fromkeys(parts)))
        if len(ref_lines) > 2:
            additions.append("\n".join(ref_lines))

    if not additions:
        return base + "\n"
    return (base + "\n\n" + "\n\n".join(additions) + "\n") if base else ("\n\n".join(additions) + "\n")


def generate_fallback_report(answer: Mapping[str, Any]) -> str:
    """Generate a deterministic Markdown verification summary when no rendered brief exists."""
    lines = [
        "# Study Verification Summary", "",
        f"- **Final State:** `{answer['final_state']}`",
        f"- **Verdict:** `{answer['verdict']}`",
        f"- **Study Decision Verdict:** `{answer.get('study_verdict', answer['verdict'])}`",
        f"- **Committed Digest:** `{answer['committed_digest'] or 'none'}`",
        f"- **Open Pivotal Findings:** `{answer['open_pivotal_count']}`",
        "", "## Claim Tiers", "",
    ]
    tiers = answer.get("claim_tiers") or {}
    lines.extend([f"- `{cid}`: `{tier}`" for cid, tier in sorted(tiers.items())] if tiers else ["- None declared."])
    lines.extend(["", "## Blocking Violations", ""])
    bvs = answer.get("blocking_violations") or []
    if bvs:
        for v in bvs:
            rec = v if isinstance(v, Mapping) else {"code": str(v)}
            lines.append(f"- `{rec.get('code', 'UNKNOWN')}` ({rec.get('subject', '')}): {rec.get('detail', '')}")
    else:
        lines.append("- None.")
    nums = answer.get("host_numbers") or {}
    if isinstance(nums, Mapping) and nums:
        lines.extend(["", "## Key Host Numbers", ""])
        lines.extend(f"- `{k}`: `{v}`" for k, v in sorted(nums.items()))
    return "\n".join(lines) + "\n"


def _load_interface_runner(model_dir: Path) -> Any:
    iface_path = model_dir / "interface.py"
    if not iface_path.is_file():
        raise SchemaError(f"Missing model/interface.py: {iface_path}")
    app_root_s = str(model_dir.parent.resolve())
    if sys.path[:1] != [app_root_s]:
        sys.path.insert(0, app_root_s)
    for k in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
        del sys.modules[k]
    mod = importlib.import_module("model.interface")
    fb = getattr(mod, "forecast_batch", None)
    if callable(fb):
        return fb
    f1 = getattr(mod, "forecast", None)
    if callable(f1):
        return make_batch_adapter(f1).forecast_batch
    raise SchemaError("model/interface.py missing callable forecast_batch or forecast")


def _load_repro_host_data(data_dir: Path, cfg: Mapping[str, Any]) -> tuple[HostData, pd.DataFrame | None]:
    obs_p = data_dir / "observations.csv"
    obs_df = pd.read_csv(obs_p, dtype={"stratum": str}) if obs_p.is_file() else pd.DataFrame({"period": []})
    drv_dfs: dict[str, pd.DataFrame] = {}
    drv_dir = data_dir / "drivers"
    if drv_dir.is_dir():
        for csv_p in sorted(drv_dir.glob("*.csv")):
            if csv_p.is_file() and not csv_p.is_symlink():
                drv_dfs[csv_p.stem] = pd.read_csv(csv_p, dtype={"stratum": str})
    d_mode = str(cfg.get("driver_mode") or "frozen_at_origin")
    raw_allow = cfg.get("allowed_realized_drivers")
    allow = frozenset(str(x) for x in raw_allow) if isinstance(raw_allow, list) else None
    hd = HostData(obs_df.copy(), drv_dfs or None, d_mode, allow)
    return hd, (obs_df if not obs_df.empty else None)


def _write_repro_cal_fit(
    runner: Any,
    manifest: ManifestV2,
    split_draws: tuple[pd.DataFrame, pd.DataFrame],
    hd: HostData,
    obs_df: pd.DataFrame | None,
    cfg: Mapping[str, Any],
    out_dir: Path,
) -> None:
    from v3.host_scoring import resolve_obs_target_cols, resolve_train_ppc_window, score_predictions

    tr_draws, rl_draws = split_draws
    rows: list[dict[str, str]] = []
    if obs_df is not None and not obs_df.empty and cfg.get("train_origin") is not None:
        t_orig = cfg["train_origin"]
        t_hor = int(cfg.get("train_horizon") or 1)
        base_sc = str(cfg.get("baseline_scenario") or "baseline")
        scored_t = tuple(str(x) for x in (cfg.get("scored_targets") or ()))
        t_cols = resolve_obs_target_cols(manifest, obs_df, scored_t)
        pol = PolicyThresholds()
        train_hd = hd.slice_for_origin(t_orig)
        train_obs = train_hd.observations
        if not train_obs.empty and t_cols:
            ppc_o, ppc_h = resolve_train_ppc_window(train_obs, t_orig, t_hor)
            ppc_data = hd.slice_for_origin(ppc_o)
            pred_tr = runner(tr_draws, ppc_data, origin=ppc_o, horizon=int(ppc_h), scenarios=(base_sc,), seeds=(0,), overrides=None)
            if "scenario" in pred_tr.columns:
                pred_tr = pred_tr.loc[pred_tr["scenario"] == base_sc].copy()
            rep_tr = score_predictions(pred_tr, train_obs, split="train", target_cols=t_cols, policy=pol)
            rows.extend(_extract_obs_fit_rows(rep_tr.to_dict(), "train"))
        val_obs = obs_df.loc[~obs_df.index.isin(train_obs.index)].copy() if not train_obs.empty else pd.DataFrame()
        if not val_obs.empty and t_cols:
            pred_v = runner(rl_draws, train_hd, origin=t_orig, horizon=t_hor, scenarios=(base_sc,), seeds=(0,), overrides=None)
            if "scenario" in pred_v.columns:
                pred_v = pred_v.loc[pred_v["scenario"] == base_sc].copy()
            rep_v = score_predictions(pred_v, val_obs, split="rolling", target_cols=t_cols, policy=pol)
            rows.extend(_extract_obs_fit_rows(rep_v.to_dict(), "val"))
    (out_dir / "calibration_fit.csv").write_text(render_calibration_fit_csv(rows), encoding="utf-8")


def run_dmb_repro_offline(app_dir: Path, out_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Regenerate scenarios.csv, calibration_fit.csv, and answer.json offline into an isolated DMB_OUT_DIR."""
    model_dir = Path(app_dir) / "model"
    repro_dir = model_dir / "_dmb_repro"
    cfg_path = repro_dir / "repro_config.json"
    if not cfg_path.is_file():
        raise SchemaError(f"Missing host reproduction config: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    meta = dict(cfg.get("answer_meta") or {})
    base_ans = {k: v for k, v in meta.items() if k != "host_decision_meta"}
    if not cfg.get("published", False):
        (out_p / "scenarios.csv").write_text(",".join(DMB_SCENARIO_HEADER) + "\n", encoding="utf-8")
        (out_p / "calibration_fit.csv").write_text(render_calibration_fit_csv([]), encoding="utf-8")
        ans = {**base_ans, "scenarios": {}, "scalar_outputs": {}}
        (out_p / "answer.json").write_text(json.dumps(ans, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return ans

    manifest = ManifestV2.from_yaml_file(repro_dir / "manifest.yaml")
    draws = pd.read_csv(repro_dir / "draws.csv", dtype={"hypothesis_id": str})
    tr_p, rl_p = repro_dir / "train_draws.csv", repro_dir / "rolling_draws.csv"
    tr_draws = pd.read_csv(tr_p, dtype={"hypothesis_id": str}) if tr_p.is_file() else draws
    rl_draws = pd.read_csv(rl_p, dtype={"hypothesis_id": str}) if rl_p.is_file() else tr_draws
    hd, obs_df = _load_repro_host_data(Path(data_dir), cfg)
    h_origin = cfg.get("holdout_origin")
    h_horizon = int(cfg.get("holdout_horizon") or 1)
    base_sc = str(cfg.get("baseline_scenario") or "baseline")
    scens = tuple(dict.fromkeys([base_sc, *(str(s) for s in (cfg.get("scenarios") or ()))]))
    sliced = hd if (hd.observations.empty and not hd.exogenous_drivers) else hd.slice_for_origin(h_origin)
    runner = _load_interface_runner(model_dir)
    raw_df = runner(draws, sliced, origin=h_origin, horizon=h_horizon, scenarios=scens, seeds=(0,), overrides=None)
    dr = fin_or_none(cfg.get("discount_rate"))
    ppy = fin_or_none(cfg.get("periods_per_year"))
    s_df, cea, viols = summarize_scenarios(
        raw_df, manifest, baseline_scenario=base_sc,
        discount_rate=0.03 if dr is None else dr,
        periods_per_year=1.0 if (ppy is None or ppy <= 0.0) else ppy,
        expected_scenarios=scens, origin=h_origin,
    )
    if viols or s_df.empty:
        detail = "; ".join(f"{v.code.value}:{v.detail}" for v in viols[:3]) or "empty summarized scenarios"
        raise SchemaError(f"Offline reproduction forecast validation failed: {detail}")
    scen_txt, scen_map, has_rows = normalize_scenarios_csv_text(s_df.to_csv(index=False))
    if not has_rows or not scen_map:
        raise SchemaError("Offline reproduction produced no valid scenario rows")
    (out_p / "scenarios.csv").write_text(scen_txt, encoding="utf-8")
    _write_repro_cal_fit(runner, manifest, (tr_draws, rl_draws), hd, obs_df, cfg, out_p)
    scalars = build_dmb_scalar_outputs(scen_map, cea)
    decisions, scope_decls = build_dmb_decisions(
        meta.get("host_decision_meta") or meta, scen_map, cea, published=True, spec_doc=cfg,
    )
    ans = {
        **base_ans,
        "scenarios": scen_map,
        "scalar_outputs": scalars,
        "decisions": decisions,
        "scope_declarations": scope_decls,
    }
    (out_p / "answer.json").write_text(json.dumps(ans, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return ans


def _pick_baseline_scenario(src_cfg: Mapping[str, Any], cea_summary: Any, scens_list: Sequence[str]) -> str:
    if raw := str(src_cfg.get("baseline_scenario") or "").strip():
        return raw
    if isinstance(cea_summary, Mapping) and (cb := str(cea_summary.get("baseline_scenario") or "").strip()):
        return cb
    return "baseline" if "baseline" in scens_list else scens_list[0]


def assemble_dmb_export_bundle(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble all DMB deliverable payloads deterministically from host-verified receipts and visible inputs."""
    host_dec = ctx["host_dec"]
    final_state = str(ctx["final_state"])
    published = final_state == "PUBLISHED"
    ho_rcpt = ctx.get("ho_rcpt")
    s2a_rcpt = ctx.get("s2a_rcpt")
    host_nums = ctx.get("host_nums") or {}
    scenarios_map, scen_existed = ctx["scen_info"]
    cea_summary = ho_rcpt.get("cea_summary") if (published and isinstance(ho_rcpt, Mapping)) else None
    spec_doc = ctx.get("spec_doc") or {}
    prop_doc = ctx.get("prop_doc") or {}
    manifest_dict = ctx.get("manifest_dict")
    sources_doc = ctx.get("sources_doc")
    evidence_rows = ctx.get("evidence_rows") or []
    draws_summary = ctx.get("draws_summary") or {}
    strata = ctx.get("strata") or ()

    study_verdict = str(host_dec.get("verdict") or "WITHHELD")
    verdict = study_verdict if published else "BLOCKED"
    ho_dig = ho_rcpt.get("committed_digest") if (published and isinstance(ho_rcpt, Mapping)) else ""
    digest = str(host_dec.get("committed_digest") or ho_dig or host_nums.get("R:meta:committed_digest") or "")
    open_piv = host_dec.get("open_pivotal_findings") or []
    piv_n = len(open_piv) if isinstance(open_piv, Sequence) and not isinstance(open_piv, (str, bytes)) else 0

    scalars = build_dmb_scalar_outputs(scenarios_map, cea_summary) if published else {}
    decisions, scope_decls = build_dmb_decisions(
        host_dec, scenarios_map, cea_summary, published=published, spec_doc=spec_doc or prop_doc,
    )
    answer: dict[str, Any] = {
        "schema_version": 2, "pipeline": "v5", "final_state": final_state, "verdict": verdict,
        "study_verdict": study_verdict, "committed_digest": digest,
        "post_export_bundle_digest": ctx.get("post_digest"),
        "claim_tiers": dict(host_dec.get("claim_tiers") or {}),
        "holdout_metrics": extract_holdout_metrics(ho_rcpt if published else None, host_nums if published else {}),
        "scenarios": dict(scenarios_map),
        "scalar_outputs": scalars,
        "decisions": decisions,
        "scope_declarations": scope_decls,
        "blocking_violations": list(host_dec.get("blocking_violations") or []),
        "open_pivotal_count": piv_n,
        "host_numbers": dict(host_nums) if published else {},
    }
    if not scen_existed:
        answer["scenarios_note"] = "No scenario projections generated (study blocked prior to holdout/scenario evaluation)."

    cal_fit_rows = build_calibration_fit_rows(s2a_rcpt, ho_rcpt, published=published)
    cal_fit_csv = render_calibration_fit_csv(cal_fit_rows)
    cal_json = build_calibration_json(s2a_rcpt, ho_rcpt, host_nums, published=published)
    bib_json = build_dmb_bibliography(sources_doc, evidence_rows, manifest_dict, draws_summary)
    model_spec = build_dmb_model_spec(manifest_dict, prop_doc, spec_doc, host_dec, scenarios_map, evidence_rows, strata)
    sens_json = build_dmb_sensitivity_json(s2a_rcpt, ho_rcpt, scenarios_map, cea_summary, draws_summary, published=published)

    base_brief = str(ctx.get("brief_text") or "")
    report_md = (
        augment_report_with_traceability(base_brief or generate_fallback_report(answer), answer, bib_json)
        if published
        else generate_fallback_report(answer)
    )
    src_cfg = {**prop_doc, **spec_doc} if (prop_doc or spec_doc) else {}
    scens_list = list(src_cfg.get("scenarios") or sorted(scenarios_map.keys()) or ["baseline"])
    base_sc = _pick_baseline_scenario(src_cfg, cea_summary, scens_list)
    dr = fin_or_none(src_cfg.get("discount_rate"))
    ppy = fin_or_none(src_cfg.get("periods_per_year"))
    h_orig_raw = src_cfg.get("holdout_origin")
    if h_orig_raw is None:
        h_orig_raw = src_cfg.get("origin", 0)
    h_hor_val = int_or_none(src_cfg.get("holdout_horizon"))
    if h_hor_val is None:
        h_hor_val = int_or_none(src_cfg.get("horizon"))
    repro_cfg = {
        "schema_version": 2,
        "published": published,
        "is_deep": bool(ctx.get("is_deep", True)),
        "train_origin": _json_safe_period(src_cfg.get("origin")),
        "train_horizon": int_or_none(src_cfg.get("horizon")) or 1,
        "holdout_origin": _json_safe_period(h_orig_raw),
        "holdout_horizon": h_hor_val or 1,
        "scenarios": scens_list,
        "baseline_scenario": base_sc,
        "discount_rate": 0.03 if dr is None else dr,
        "periods_per_year": 1.0 if (ppy is None or ppy <= 0.0) else ppy,
        "driver_mode": str(src_cfg.get("driver_mode") or "frozen_at_origin"),
        "allowed_realized_drivers": (
            list(src_cfg["allowed_realized_drivers"])
            if isinstance(src_cfg.get("allowed_realized_drivers"), list)
            else None
        ),
        "scored_targets": list(src_cfg.get("scored_targets") or src_cfg.get("targets") or ()),
        "policy_information_cutoff": _json_safe_period(src_cfg.get("policy_information_cutoff")),
        "cea_spec": (
            {
                "cost_targets": [c for c in str(cea_summary.get("cost_target") or "").split("+") if c],
                "health_target": str(cea_summary.get("health_target") or ""),
                "higher_is_better": cea_summary.get("health_direction") == "higher_is_better",
            }
            if (isinstance(cea_summary, Mapping) and cea_summary.get("available"))
            else None
        ),
        "answer_meta": {
            "schema_version": 2, "pipeline": "v5", "final_state": final_state, "verdict": verdict,
            "study_verdict": study_verdict, "committed_digest": digest,
            "post_export_bundle_digest": ctx.get("post_digest"),
            "claim_tiers": dict(host_dec.get("claim_tiers") or {}),
            "holdout_metrics": answer["holdout_metrics"],
            "decisions": decisions,
            "scope_declarations": scope_decls,
            "blocking_violations": answer["blocking_violations"],
            "open_pivotal_count": piv_n,
            "host_numbers": answer["host_numbers"],
            "host_decision_meta": dict(host_dec),
        },
    }
    return {
        "answer": answer,
        "calibration_fit_csv": cal_fit_csv,
        "calibration_json": cal_json,
        "bibliography_json": bib_json,
        "model_spec_yaml": yaml.safe_dump(model_spec, sort_keys=False),
        "sensitivity_json": sens_json,
        "report_md": report_md,
        "repro_config": repro_cfg,
    }


def read_visible_dmb_inputs(app: Path, manifest_p: Path, read_text_fn: Any, *, published: bool = True) -> dict[str, Any]:
    """Read visible non-symlink data_collected files and manifest dict for DMB export."""
    def _no_link(p: Path, lbl: str) -> None:
        if p.is_symlink():
            raise SchemaError(f"Refusing symlink {lbl}: {p}")

    def _opt_json(p: Path, lbl: str) -> Any:
        _no_link(p, lbl)
        if not p.exists():
            return None
        if not p.is_file():
            raise SchemaError(f"Expected regular file for {lbl}: {p}")
        try:
            raw = json.loads(read_text_fn(p))
        except Exception as exc:
            if not published:
                return None
            raise SchemaError(f"Invalid JSON in {lbl}: {exc}") from exc
        if not isinstance(raw, (dict, list)):
            if not published:
                return None
            raise SchemaError(f"{lbl} must contain JSON object/list")
        return raw

    def _opt_yaml(p: Path, lbl: str) -> dict[str, Any] | None:
        _no_link(p, lbl)
        if not p.exists():
            return None
        if not p.is_file():
            raise SchemaError(f"Expected regular file for {lbl}: {p}")
        try:
            raw = yaml.safe_load(read_text_fn(p))
        except Exception as exc:
            if not published:
                return None
            raise SchemaError(f"Invalid YAML in {lbl}: {exc}") from exc
        return dict(raw) if isinstance(raw, Mapping) else None

    def _opt_csv(p: Path, lbl: str) -> list[dict[str, str]]:
        _no_link(p, lbl)
        if not p.exists() or not p.is_file():
            return []
        try:
            return list(csv.DictReader(io.StringIO(read_text_fn(p))))
        except Exception:
            return []

    data_dir = app / "data_collected"
    _no_link(data_dir, "data_collected")
    obs_rows = _opt_csv(data_dir / "observations.csv", "data_collected/observations.csv")
    return {
        "sources_doc": _opt_json(data_dir / "sources.json", "data_collected/sources.json"),
        "prop_doc": _opt_yaml(data_dir / "study_proposal.yaml", "data_collected/study_proposal.yaml"),
        "evidence_rows": _opt_csv(data_dir / "literature_evidence.csv", "data_collected/literature_evidence.csv"),
        "strata": sorted({str(r["stratum"]).strip() for r in obs_rows if str(r.get("stratum") or "").strip()}),
        "manifest_dict": _opt_yaml(manifest_p, "output/manifest.yaml"),
    }


def format_validated_v5_harbor_flag(attr: str, kind: str, val: Any, quote_fn: Any) -> str | None:
    """Validate and format one Harbor v5 CLI option, rejecting bool/non-finite/nonpositive bounds."""
    if val is None:
        return None
    if kind == "str":
        s = str(val).strip()
        return quote_fn(s) if s else None
    if isinstance(val, bool):
        raise ValueError(f"V3AgentOptions.{attr} must be numeric, not bool")
    if kind == "int":
        iv = int(val)
        if attr == "v5_max_sprints" and iv < 1:
            raise ValueError(f"V3AgentOptions.{attr} must be >= 1, got {val!r}")
        if iv < 0:
            raise ValueError(f"V3AgentOptions.{attr} must be >= 0, got {val!r}")
        return str(iv)
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"V3AgentOptions.{attr} must be finite, got {val!r}")
    if attr in ("v5_branch_deadline", "v5_critic_repair_deadline") and fv <= 0.0:
        raise ValueError(f"V3AgentOptions.{attr} must be > 0, got {val!r}")
    if fv < 0.0:
        raise ValueError(f"V3AgentOptions.{attr} must be >= 0, got {val!r}")
    return str(fv)


def dump_json_strict(payload: Any) -> str:
    """Serialize payload to deterministic strict JSON rejecting NaN and Infinity."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def persist_export_spec_config(state_dir: Path, spec: Any, write_text_fn: Any) -> Path | None:
    """Persist sanitized non-vault evaluation config from a resolved V5StudySpec into state_dir."""
    cfg = extract_export_spec_config(spec)
    if not cfg:
        return None
    st = Path(state_dir)
    if st.is_symlink():
        raise SchemaError(f"Refusing symlink state_dir: {st}")
    st.mkdir(parents=True, exist_ok=True)
    dst = st / "export_spec_config.json"
    if dst.is_symlink():
        raise SchemaError(f"Refusing symlink state_dir/export_spec_config.json: {dst}")
    write_text_fn(dst, dump_json_strict(cfg))
    return dst


def enrich_holdout_receipt_private(
    ho_rcpt: Mapping[str, Any] | None,
    wf: Mapping[str, Any] | None,
    state_dir: Path | None,
    expected_digest: str,
    read_json_fn: Any,
) -> Mapping[str, Any] | None:
    """Enrich published holdout_receipt with host-private fit_rows without writing them to workspace receipts."""
    if not isinstance(ho_rcpt, Mapping):
        return ho_rcpt
    hr = ho_rcpt.get("holdout_report")
    if isinstance(hr, Mapping) and hr.get("fit_rows"):
        return dict(ho_rcpt)
    dig = expected_digest or str(ho_rcpt.get("committed_digest") or "").strip()
    fit_rows: Any = None
    wf_ho = wf.get("holdout_receipt") if isinstance(wf, Mapping) else None
    if isinstance(wf_ho, Mapping):
        wf_dig = str(wf_ho.get("committed_digest") or "").strip()
        if not dig or wf_dig == dig:
            wf_hr = wf_ho.get("holdout_report")
            if isinstance(wf_hr, Mapping) and wf_hr.get("fit_rows"):
                fit_rows = wf_hr["fit_rows"]
    if fit_rows is None and state_dir is not None and dig:
        ledger = read_json_fn(Path(state_dir) / "holdout_ledger.json", "state_dir/holdout_ledger.json")
        facts = ledger.get("facts") if isinstance(ledger, Mapping) else None
        f_rec = facts.get(dig) if isinstance(facts, Mapping) else None
        l_hr = f_rec.get("holdout_report") if isinstance(f_rec, Mapping) else None
        if isinstance(l_hr, Mapping) and l_hr.get("fit_rows"):
            fit_rows = l_hr["fit_rows"]
    if not isinstance(fit_rows, Sequence) or isinstance(fit_rows, (str, bytes)) or not fit_rows:
        return dict(ho_rcpt)
    base_hr = dict(hr) if isinstance(hr, Mapping) else {}
    return {**dict(ho_rcpt), "holdout_report": {**base_hr, "fit_rows": list(fit_rows)}}


def _even_pick_df(df: pd.DataFrame, max_n: int) -> pd.DataFrame:
    reset = df.reset_index(drop=True)
    if len(reset) <= max_n:
        return reset
    return reset.iloc[np.linspace(0, len(reset) - 1, max(1, int(max_n)), dtype=int)].reset_index(drop=True)


def load_split_repro_draws(
    app_root: Path,
    manifest_p: Path,
    spec_doc: Mapping[str, Any] | None,
    s2a_rcpt: Mapping[str, Any] | None,
    load_draws_fn: Any,
) -> dict[str, pd.DataFrame]:
    """Fail-closed loader for exact per-split representative draws (eval, train, rolling) matching host scoring."""
    if manifest_p.is_symlink():
        raise SchemaError(f"Refusing symlink output/manifest.yaml: {manifest_p}")
    if not manifest_p.is_file():
        raise SchemaError(f"Missing required output/manifest.yaml for published DMB export: {manifest_p}")
    manifest = ManifestV2.from_yaml_file(manifest_p)
    spec_m = spec_doc if isinstance(spec_doc, Mapping) else {}
    max_eval = max(1, int_or_none(spec_m.get("max_eval_draws")) or 64)
    max_ppc = max(1, int_or_none(spec_m.get("max_ppc_draws")) or 32)
    root = app_root.resolve()
    def _load_checked(n_draws: int, *, fold_key: str | None = None) -> pd.DataFrame:
        try:
            df = load_draws_fn(root, manifest, n_draws, fold_key=fold_key) if fold_key else load_draws_fn(root, manifest, n_draws)
        except SchemaError:
            raise
        except Exception as exc:
            lbl = f"fold {fold_key!r} " if fold_key else ""
            raise SchemaError(f"Failed to load {lbl}posterior draws for published DMB export: {exc}") from exc
        if df is None or df.empty:
            lbl = f"fold {fold_key!r} " if fold_key else ""
            raise SchemaError(f"Loaded empty {lbl}posterior draws for published DMB export")
        return df

    eval_draws = _load_checked(max_eval)
    s2a_draws = _load_checked(max(max_ppc, 8))
    train_draws = _even_pick_df(s2a_draws, max_ppc)
    eff_fold = str(spec_m.get("fold_key") or "").strip()
    if not eff_fold and isinstance(s2a_rcpt, Mapping) and isinstance(s2a_rcpt.get("rolling_report"), Mapping):
        eff_fold = str(s2a_rcpt["rolling_report"].get("fold_key") or "").strip()
    hyps = manifest.active_hypotheses
    if not eff_fold and hyps and all("rolling" in h.fold_posteriors for h in hyps):
        eff_fold = "rolling"
    if eff_fold and hyps and all(eff_fold in h.fold_posteriors for h in hyps):
        roll_draws = _even_pick_df(_load_checked(max(max_ppc, 8), fold_key=eff_fold), max_ppc)
    else:
        roll_draws = train_draws
    return {"eval": eval_draws, "train": train_draws, "rolling": roll_draws}


def _check_no_symlinks_under(root: Path, label: str) -> None:
    if root.is_symlink():
        raise SchemaError(f"Refusing symlink {label}: {root}")
    if not root.is_dir():
        return
    for dp, dns, fns in os.walk(root, followlinks=False):
        for name in (*dns, *fns):
            p = Path(dp) / name
            if p.is_symlink():
                raise SchemaError(f"Refusing symlink under {label}: {p}")


def _rm_repro_tmp(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def stage_repro_dir_atomic(
    app: Path,
    repro_cfg: Mapping[str, Any],
    manifest_p: Path,
    split_draws: Mapping[str, pd.DataFrame],
    *,
    published: bool,
    read_text_fn: Any,
    write_text_fn: Any,
) -> Path:
    """Atomically replace model/_dmb_repro/ with fresh, symlink-free split reproduction artifacts."""
    model_dir = app / "model"
    if model_dir.is_symlink():
        raise SchemaError(f"Refusing symlink model directory: {model_dir}")
    model_dir.mkdir(parents=True, exist_ok=True)
    repro_dir = model_dir / "_dmb_repro"
    _check_no_symlinks_under(repro_dir, "model/_dmb_repro")
    tok = secrets.token_hex(4)
    stage, bak = model_dir / f".dmb_repro_stage_{tok}", model_dir / f".dmb_repro_bak_{tok}"
    stage.mkdir(parents=True, exist_ok=True)
    try:
        write_text_fn(stage / "repro_config.json", dump_json_strict(dict(repro_cfg)))
        if published:
            if manifest_p.is_symlink() or not manifest_p.is_file():
                raise SchemaError(f"Missing or symlinked manifest for reproduction staging: {manifest_p}")
            write_text_fn(stage / "manifest.yaml", read_text_fn(manifest_p))
            for key, fname in (("eval", "draws.csv"), ("train", "train_draws.csv"), ("rolling", "rolling_draws.csv")):
                df = split_draws.get(key)
                if df is None or df.empty:
                    raise SchemaError(f"Missing required {fname} split draws for published reproduction staging")
                write_text_fn(stage / fname, df.to_csv(index=False))
        if repro_dir.exists():
            repro_dir.rename(bak)
        try:
            stage.rename(repro_dir)
        except Exception:
            if bak.exists() and not repro_dir.exists():
                bak.rename(repro_dir)
            raise
    finally:
        for tmp in (stage, bak):
            _rm_repro_tmp(tmp)
    return repro_dir
