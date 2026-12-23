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
_URL_RE = re.compile(r"^https?://[a-z0-9.-]+\.[a-z]{2,}(?::(\d{1,5}))?(?:[/?#]\S*)?$", re.I | re.A)
_STRICT_DOI_RE = re.compile(rf"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?{_DOI_RE.pattern}$", re.I | re.A)
_STRICT_PMID_RE = re.compile(r"^(?:pmid[:\s#]*|https?://pubmed\.ncbi\.nlm\.nih\.gov/)(\d{5,10})/?$", re.I | re.A)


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


def _s(row: Mapping[str, Any], key: str) -> str:
    return str(row.get(key) or "").strip()


def _map(obj):
    return obj if isinstance(obj, Mapping) else {}


def _seq(obj):
    return obj if (isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))) else ()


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
    out = {}
    for row in rows:
        scen, tgt = _s(row, "scenario"), _s(row, tgt_col)
        if not scen or not tgt:
            continue
        rec = {"point": _first_fin(row, _POINT_COLS), "ci_low": _first_fin(row, _LO_COLS), "ci_high": _first_fin(row, _HI_COLS)}
        if uok := _s(row, "units_or_kind"):
            rec["units_or_kind"] = uok
        out.setdefault(scen, {})[tgt] = rec
    return out


def parse_wide_scenarios(rows: Sequence[Mapping[str, Any]], fnames: Sequence[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse wide-format scenarios CSV rows into nested {scenario: {target: summary}}."""
    out = {}
    t_cols = [c for c in fnames if c and c not in _WIDE_SKIP]
    for row in rows:
        if not (scen := _s(row, "scenario")):
            continue
        for col in t_cols:
            if (val := fin_or_none(row.get(col))) is not None:
                out.setdefault(scen, {})[col] = {"point": val, "ci_low": None, "ci_high": None}
    return out


def _assert_metric_target_consistent(rows: Sequence[Mapping[str, Any]], fnames: Sequence[str]) -> None:
    if "metric" in fnames and "target_id" in fnames:
        for idx, r in enumerate(rows):
            if (m_val := _s(r, "metric")) != (t_val := _s(r, "target_id")):
                raise SchemaError(f"scenarios.csv row {idx}: metric {m_val!r} != target_id {t_val!r}")


def normalize_scenarios_csv_text(raw_text: str) -> tuple[str, dict[str, dict[str, dict[str, Any]]], bool]:
    """Parse scenarios.csv text, enforce metric==target_id, and emit both `metric` and `target_id`."""
    reader = csv.DictReader(io.StringIO(raw_text))
    fnames, rows = list(reader.fieldnames or ()), list(reader)
    if not rows or "scenario" not in fnames:
        return ",".join(DMB_SCENARIO_HEADER) + "\n", {}, False
    _assert_metric_target_consistent(rows, fnames)
    tgt_col = next((c for c in ("metric", "target_id", "target") if c in fnames), "")
    parsed = parse_long_scenarios(rows, tgt_col) if tgt_col else parse_wide_scenarios(rows, fnames)
    if "metric" in fnames and "target_id" in fnames:
        return raw_text, parsed, True
    lt = "\r\n" if "\r\n" in raw_text else "\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(DMB_SCENARIO_HEADER), lineterminator=lt)
    writer.writeheader()
    if tgt_col:
        out_rows = (
            {
                "scenario": _s(r, "scenario"), "metric": _s(r, tgt_col),
                "target_id": _s(r, "target_id") or _s(r, tgt_col),
                "point": r.get("point", r.get("value", "")), "ci_low": r.get("ci_low", ""),
                "ci_high": r.get("ci_high", ""), "units_or_kind": r.get("units_or_kind", ""),
            }
            for r in rows
        )
    else:
        out_rows = (
            {
                "scenario": scen, "metric": tgt, "target_id": tgt,
                **{k: "" if rec[k] is None else rec[k] for k in ("point", "ci_low", "ci_high")},
                "units_or_kind": rec.get("units_or_kind", ""),
            }
            for scen, tmap in parsed.items() for tgt, rec in tmap.items()
        )
    writer.writerows(out_rows)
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
            writer.writerows({k: r.get(k, "") for k in DMB_RAW_SCENARIO_HEADER} for r in rows)
            if f"sha256:{hashlib.sha256(buf.getvalue().encode('utf-8')).hexdigest()}" == expected_sha:
                return True
    except Exception:
        return False
    return False


def _collect_split_reports(
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    published: bool,
) -> list[tuple[str, Mapping[str, Any]]]:
    s2a, ho = _map(s2a_rcpt), _map(ho_rcpt)
    cands: list[tuple[str, Any]] = [("train", s2a.get("train_report")), ("rolling", s2a.get("rolling_report"))]
    if published:
        cands.append(("holdout", ho.get("holdout_report")))
    return [(k, r) for k, r in cands if isinstance(r, Mapping) and r]


def extract_holdout_metrics(holdout_rcpt: Mapping[str, Any] | None, host_nums: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized holdout predictive metrics from holdout receipt and host_numbers."""
    ho = _map(holdout_rcpt)
    rm = _map(ho.get("holdout_report"))
    looks = int_or_none(ho.get("holdout_looks"))
    if looks is None:
        looks = int_or_none(host_nums.get("R:meta:holdout_looks"))
    def _pick(rk: str, hk: str = "") -> float | None:
        v = fin_or_none(rm.get(rk))
        return v if v is not None else (fin_or_none(host_nums.get(hk)) if hk else None)
    return {
        "wape": _pick("pooled_wape", "R:holdout_wape"),
        "equal_group_wape": _pick("equal_group_wape"),
        "coverage_95": _pick("coverage_95", "R:holdout_coverage"),
        "mean_crps": _pick("mean_crps", "R:holdout_crps"),
        "persistence_wape": _pick("persistence_wape"),
        "holdout_looks": looks if looks is not None else 0,
    }


def _no_link(path: Path, label: str) -> None:
    if path.is_symlink():
        raise SchemaError(f"Refusing symlink {label}: {path}")


def extract_export_spec_config(spec: Any) -> dict[str, Any]:
    """Extract sanitized non-vault evaluation configuration from a V5StudySpec for DMB export."""
    if spec is None:
        return {}
    g = getattr
    s2a, ho = g(spec, "stage2a_config", None), g(spec, "holdout_config", None)
    cfg = {}
    if s2a is not None:
        cfg.update({
            "origin": _json_safe_period(g(s2a, "origin", None)), "fold_key": g(s2a, "fold_key", None),
            "horizon": int_or_none(g(s2a, "horizon", None)), "max_ppc_draws": int_or_none(g(s2a, "max_ppc_draws", None)),
        })
    if ho is not None:
        allow = g(ho, "allowed_realized_drivers", None)
        cfg.update({
            "holdout_origin": _json_safe_period(g(ho, "origin", None)), "holdout_horizon": int_or_none(g(ho, "horizon", None)),
            "baseline_scenario": g(ho, "baseline_scenario", None), "driver_mode": g(ho, "driver_mode", None),
            "max_eval_draws": int_or_none(g(ho, "max_eval_draws", None)),
            "policy_information_cutoff": _json_safe_period(g(ho, "policy_information_cutoff", None)),
            "allowed_realized_drivers": sorted(str(x) for x in allow) if allow is not None else None,
            "discount_rate": fin_or_none(g(ho, "discount_rate", None)),
            "periods_per_year": fin_or_none(g(ho, "periods_per_year", None)),
            "scenarios": list(g(ho, "scenarios", ()) or ()), "scored_targets": list(g(ho, "scored_targets", ()) or ()),
        })
    return {k: v for k, v in cfg.items() if v is not None}


def cal_fit_row(split: str, target: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Format one aggregate calibration summary record from a split/target score mapping."""
    wape = _first_fin(metrics, ("wape", "pooled_wape", "equal_group_wape"))
    pers = fin_or_none(metrics.get("persistence_wape"))
    host_bp = metrics.get("beats_persistence")
    bp_b = host_bp if isinstance(host_bp, bool) else (None if (wape is None or pers is None) else wape <= pers)
    beats = "" if bp_b is None else ("true" if bp_b else "false")
    cov, crps = fin_or_none(metrics.get("coverage_95")), fin_or_none(metrics.get("mean_crps"))
    n_rows = int_or_none(metrics.get("n_rows"))
    vals = {"wape": wape, "coverage_95": cov, "mean_crps": crps, "persistence_wape": pers}
    return {
        "split": split, "target": target,
        "n_rows": "" if n_rows is None else str(n_rows),
        **{k: "" if vals[k] is None else f"{vals[k]:.6g}" for k in vals},
        "beats_persistence": beats,
    }


def rows_for_split(split: str, report: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Expand one split score report into per-target plus overall aggregate summary records."""
    if not (rep_m := _map(report)):
        return []
    rows = [cal_fit_row(split, str(tid), sub) for tid, sub in sorted(_map(rep_m.get("per_target")).items()) if isinstance(sub, Mapping)]
    if rows or any(rep_m.get(k) is not None for k in ("n_rows", "pooled_wape", "equal_group_wape", "coverage_95", "mean_crps")):
        rows.append(cal_fit_row(split, "overall", rep_m))
    return rows


def _fmt_num(val: Any) -> str:
    fv = fin_or_none(val)
    return "" if fv is None else f"{fv:.8g}"


_SCALAR_SKIP_KINDS = frozenset({"conservation", "resource_flow"})
_SCALAR_SKIP_TARGETS = frozenset({"min_state", "ledger_residual"})


def _fmt_report_decimal(val: float) -> str:
    """Format a finite float as non-scientific comma-grouped decimal prose."""
    if not math.isfinite(val):
        return ""
    if val == 0.0:
        return "0"
    s = format(Decimal(f"{val:.8g}"), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        return "0"
    sign = "-" if s.startswith("-") else ""
    body = s[1:] if sign else s
    ip, dot, fp = body.partition(".")
    if len(ip) >= 4:
        ip = f"{int(ip):,}"
    return f"{sign}{ip}{dot}{fp}"


def _extract_obs_fit_rows(report: Mapping[str, Any] | None, out_split: str) -> list[dict[str, str]]:
    out = []
    for r in _seq_maps(_map(report).get("fit_rows")):
        obs, mod = fin_or_none(r.get("observed")), fin_or_none(r.get("modeled"))
        if obs is None or mod is None:
            continue
        out.append({
            "split": out_split, "period": str(r.get("period", "")), "stratum": str(r.get("stratum", "")),
            "metric": str(r.get("metric") or r.get("target") or ""),
            "observed": _fmt_num(obs), "modeled": _fmt_num(mod),
            "ci_low": _fmt_num(r.get("ci_low")), "ci_high": _fmt_num(r.get("ci_high")),
        })
    return out


def build_calibration_fit_rows(
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    *,
    published: bool,
) -> list[dict[str, str]]:
    """Build disjoint per-observation calibration_fit.csv rows for train, val (rolling), and unlocked holdout."""
    rows, seen_keys = [], set()
    for sname, rep in _collect_split_reports(s2a_rcpt, ho_rcpt, published):
        sp_lbl = "val" if sname == "rolling" else sname
        for r in _extract_obs_fit_rows(rep, sp_lbl):
            key = (r["period"].strip(), r["stratum"].strip(), r["metric"].strip())
            if key in seen_keys:
                raise SchemaError(f"Overlapping calibration split key {key} in split {sp_lbl!r}")
            seen_keys.add(key)
            rows.append(r)
    return rows


def render_calibration_fit_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Serialize per-observation calibration_fit rows to CSV."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(DMB_CAL_FIT_HEADER), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: r.get(k, "") for k in DMB_CAL_FIT_HEADER} for r in rows)
    return buf.getvalue()


def _put_unique_key(target: dict[str, Any], raw_map: dict[str, str], base_key: str, raw_id: str, val: Any) -> None:
    key, salt = base_key, 0
    while key in raw_map and raw_map[key] != raw_id:
        tag = f"{raw_id}\x00{salt}" if salt else raw_id
        key = f"{base_key}_h{hashlib.sha256(tag.encode()).hexdigest()[:6]}"
        salt += 1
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
    splits = {
        sname: {**{k: v for k, v in rep.items() if k != "fit_rows"}, "summary_rows": rows_for_split(sname, rep)}
        for sname, rep in _collect_split_reports(s2a_rcpt, ho_rcpt, published)
    }
    if "holdout" not in splits and published and (
        "R:holdout_wape" in host_nums or "R:holdout_coverage" in host_nums or "R:holdout_crps" in host_nums
    ):
        splits["holdout"] = {
            "pooled_wape": fin_or_none(host_nums.get("R:holdout_wape")),
            "coverage_95": fin_or_none(host_nums.get("R:holdout_coverage")),
            "mean_crps": fin_or_none(host_nums.get("R:holdout_crps")),
        }
    emp_bench, bench_raw, by_metric = {}, {}, {}
    for r in build_calibration_fit_rows(s2a_rcpt, ho_rcpt, published=published):
        obs, mod = fin_or_none(r.get("observed")), fin_or_none(r.get("modeled"))
        mt = str(r.get("metric") or "")
        if obs is not None and mod is not None and mt:
            per, st = str(r.get("period") or ""), str(r.get("stratum") or "")
            pair = by_metric.setdefault(mt, ([], []))
            pair[0].append(obs)
            pair[1].append(mod)
            bkey = "|".join(p for p in (per, st, mt) if p)
            _put_unique_key(emp_bench, bench_raw, bkey, f"{per}\x00{st}\x00{mt}", {"observed": obs, "modeled": mod})
    for mt, (ob_l, md_l) in sorted(by_metric.items()):
        _put_unique_key(
            emp_bench, bench_raw, f"mean_{mt}", f"mean\x00{mt}",
            {"observed": float(np.mean(ob_l)), "modeled": float(np.mean(md_l))},
        )
    holdout_val = {
        sk: {k: splits[sk].get(src_k) for k, src_k in (
            ("wape", "pooled_wape"), ("coverage_95", "coverage_95"), ("mean_crps", "mean_crps"), ("persistence_wape", "persistence_wape"),
        )}
        for sk in ("holdout", "rolling") if sk in splits
    }
    return {"schema_version": 2, "splits": splits, "empirical_benchmarks": emp_bench, "holdout_validation": holdout_val}


def _slug_key(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_")


def _seq_maps(obj: Any) -> list[Mapping[str, Any]]:
    return [x for x in _seq(obj) if isinstance(x, Mapping)]


def _estimand_sets(cea_summary: Mapping[str, Any] | None) -> tuple[frozenset[str], frozenset[str]]:
    all_ids, diag_ids = set(), set()
    for r in _seq_maps(_map(cea_summary).get("estimands")):
        if eid := _s(r, "estimand_id"):
            all_ids.add(eid)
            if str(r.get("source_kind") or "") in _SCALAR_SKIP_KINDS or str(r.get("target_id") or "") in _SCALAR_SKIP_TARGETS:
                diag_ids.add(eid)
    return frozenset(all_ids), frozenset(diag_ids)


def _is_hidden_est_token(k: str, all_eids: frozenset[str]) -> bool:
    if k.startswith("R:est:") and k.rsplit(":", 1)[-1] in ("point", "lo", "hi"):
        return True
    parts = k.split(":")
    return k.startswith("R:scen:") and len(parts) >= 4 and parts[3] in all_eids


def _project_answer_estimands(
    scenarios_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cea_summary: Mapping[str, Any] | None,
    host_nums: Mapping[str, Any],
    *,
    published: bool,
    withheld: bool,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = _seq_maps(_map(cea_summary).get("estimands")) if published else []
    hide = (not published) or withheld
    all_eids, _ = _estimand_sets(cea_summary if published else None)
    proj_scen = {
        sc: {t: v for t, v in _map(tm).items() if not (hide and t in all_eids)}
        for sc, tm in scenarios_map.items()
    }
    wh_patch = {"point": None, "ci_low": None, "ci_high": None, "status": "withheld", "reason": "study_verdict_withheld"}
    proj_est = [({**r, **wh_patch} if hide else dict(r)) for r in rows]
    proj_nums = (
        {k: v for k, v in host_nums.items() if not (hide and _is_hidden_est_token(k, all_eids))}
        if published
        else {}
    )
    return proj_scen, proj_est, proj_nums


def build_dmb_scalar_outputs(
    scenarios_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cea_summary: Mapping[str, Any] | None = None,
    *,
    withheld: bool = False,
) -> dict[str, dict[str, Any]]:
    """Deterministically build collision-free DMB answer.json `scalar_outputs` from policy outcomes & CEA."""
    scalars, used_raw = {}, {}
    all_eids, diag_eids = _estimand_sets(cea_summary)
    skip_eids = all_eids if withheld else diag_eids

    def _emit(base: str, raw_id: str, pt: Any, lo: Any, hi: Any, unit: str) -> None:
        if (fv := fin_or_none(pt)) is not None:
            _put_unique_key(
                scalars, used_raw, _slug_key(base), raw_id,
                {"point": fv, "ci_low": fin_or_none(lo), "ci_high": fin_or_none(hi), "unit": unit},
            )

    for scen, tmap in sorted(scenarios_map.items()):
        for tgt, rec in sorted(_map(tmap).items()):
            if (
                isinstance(rec, Mapping)
                and (kind := str(rec.get("units_or_kind") or "count")) not in _SCALAR_SKIP_KINDS
                and tgt not in _SCALAR_SKIP_TARGETS
                and tgt not in skip_eids
            ):
                _emit(f"{scen}_{tgt}", f"scen:{scen}\x00{tgt}", rec.get("point"), rec.get("ci_low"), rec.get("ci_high"), kind)
    cea_m = _map(cea_summary)
    if not withheld:
        for row in _seq_maps(cea_m.get("estimands")):
            eid = _s(row, "estimand_id")
            if row.get("status") == "produced" and eid and eid not in diag_eids:
                _emit(eid, f"est:{eid}", row.get("point"), row.get("ci_low"), row.get("ci_high"), str(row.get("unit") or "count"))
    if cea_m.get("available"):
        for row in _seq_maps(cea_m.get("frontier")):
            if strat := _s(row, "strategy"):
                for fk, unit in (("icer", "cost_per_health_unit"), ("inc_cost", "cost"), ("inc_effect", "health_unit")):
                    _emit(f"{strat}_{fk}", f"cea:{strat}\x00{fk}", row.get(fk), None, None, unit)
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
    cea_m = _map(cea_summary)
    f_strats = []
    if cea_m.get("available"):
        f_strats = [str(s) for s in _seq(cea_m.get("frontier_strategies")) if str(s).strip()] or [
            str(r["strategy"]) for r in _seq_maps(cea_m.get("frontier")) if r.get("strategy")
        ]
    ranking = list(dict.fromkeys([*f_strats, *sorted(scenarios_map)]))
    if not published:
        primary = f"Decision withheld ({verdict}): study blocked prior to sealed holdout evaluation."
    elif verdict == "WITHHELD":
        primary = "Policy decision withheld pending resolution of open pivotal or verification blockers."
    elif f_strats:
        primary = f"Host-verified ({verdict}) frontier strategy set: {', '.join(f_strats)}."
    elif ranking:
        primary = f"Host-verified ({verdict}) scenario comparison completed across: {', '.join(ranking)}."
    else:
        primary = f"Study completed with host verdict {verdict}."

    flips = [
        txt for f in _seq_maps(host_dec.get("open_pivotal_findings"))
        if (txt := f"{f.get('finding_id') or ''}: {_s(f, 'explanation') or _s(f, 'check')}".strip(": "))
    ] + [
        f"{v.get('code', 'VIOLATION')}: {v.get('detail', '')}".strip(": ")
        for v in _seq_maps(host_dec.get("blocking_violations"))
    ]
    if not flips:
        flips = ["Material shifts in key calibrated parameters, intervention unit costs, or willingness-to-pay thresholds."]
    scope_decls = [f"Host study verdict: {verdict}."]
    if tiers:
        scope_decls.append("Claim evidence tiers: " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())) + ".")
    spec_m = _map(spec_doc)
    for k, lbl in (("policy_information_cutoff", "Policy information cutoff"), ("driver_mode", "Exogenous driver mode")):
        if spec_m.get(k) not in (None, ""):
            scope_decls.append(f"{lbl}: {spec_m[k]}.")
    scope_decls.extend(f"Limitation / decision-flip condition: {t}" for t in flips[:5] if t not in scope_decls)
    return {
        "primary_recommendation": primary, "strategy_ranking": ranking,
        "conditions_that_flip_decision": flips, "verdict": verdict, "claim_tiers": tiers,
    }, scope_decls


def _clean_doi(raw: str) -> str:
    txt = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(raw or "").strip(), flags=re.I)
    if m := _DOI_RE.search(txt):
        return m.group(1).rstrip(".,;:")
    return ""


def _valid_url(s: str) -> bool:
    m = _URL_RE.match(s)
    return bool(m) and (m.group(1) is None or 1 <= int(m.group(1)) <= 65535)


def _classify_ref_str(raw: str, *, strict: bool = False) -> dict[str, str]:
    if not (s := str(raw or "").strip()):
        return {}
    out = {}
    if _valid_url(s):
        out["url"] = s
    if strict:
        if m := _STRICT_DOI_RE.fullmatch(s):
            out["doi"] = m.group(1).rstrip(".,;:")
        if m := _STRICT_PMID_RE.fullmatch(s):
            out["pmid"] = m.group(1)
        return out
    if doi := _clean_doi(s):
        out["doi"] = doi
    if m := _PMID_RE.search(s):
        out["pmid"] = m.group(1)
    return out or {"citation": s}


def _parse_paper_entry(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    url, cit, title, pmid_raw = _s(raw, "url"), _s(raw, "citation"), _s(raw, "title"), _s(raw, "pmid")
    pm_m = re.fullmatch(r"(?:pmid[:\s#]*)?(\d{5,10})", pmid_raw, re.I)
    blob = f"{url} {cit} {title}"
    doi = _clean_doi(_s(raw, "doi")) or _clean_doi(blob)
    pmid = pm_m.group(1) if pm_m else (m.group(1) if (m := _PMID_RE.search(blob)) else "")
    if not url:
        url = f"https://doi.org/{doi}" if doi else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "")
    has_u = _valid_url(url)
    if not (doi or pmid or has_u):
        return None
    entry = {k: v for k, v in (("title", title), ("citation", cit), ("doi", doi), ("pmid", pmid)) if v}
    if has_u:
        entry["url"] = url
    if m_yr := _YEAR_RE.search(cit or title):
        entry["year"] = int(m_yr.group(1))
    return entry


def summarize_draws_quantiles(draws_df: pd.DataFrame | None) -> dict[str, dict[str, float | None]]:
    """Compute finite median, 95% credible intervals, and overflow-safe SD per numeric column."""
    if not isinstance(draws_df, pd.DataFrame) or draws_df.empty:
        return {}
    out = {}
    for col in sorted(draws_df.columns):
        if col == "hypothesis_id" or pd.api.types.is_bool_dtype(draws_df[col]) or not pd.api.types.is_numeric_dtype(draws_df[col]):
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


def _add_paper(rec, papers, seen):
    if not rec:
        return
    key = next((f"{p}:{rec[p].lower().rstrip('/')}" for p in ("doi", "pmid", "url") if rec.get(p)), "")
    if key and key not in seen:
        seen.add(key)
        papers.append(rec)


def _attach_verified_ref(rec, raw_ref, add_fn, *, allow_citation=False, strict=False):
    info = _classify_ref_str(raw_ref, strict=strict)
    if ver := {f"source_{k}": info[k] for k in ("doi", "pmid", "url") if info.get(k)}:
        rec.update(ver)
        add_fn(_parse_paper_entry(info))
        return True
    if allow_citation and info.get("citation"):
        rec["source"] = info["citation"]
    return False


def _ref_keys(raw_ref, *, strict=False):
    if not (s := raw_ref.strip()):
        return []
    info = _classify_ref_str(s, strict=strict)
    norm = [f"{k}:{info[k].lower().rstrip('/')}" for k in ("doi", "pmid", "url") if info.get(k)]
    return norm or [s.lower()]


def _manifest_param_bib_rec(mp, draws_summary, ev_src, ev_unit, seen_m_names, add_fn):
    pname = _s(mp, "name")
    if not pname or (pl := pname.lower()) in seen_m_names:
        return None
    dstat = draws_summary.get(pname) or {}
    lo_b, hi_b = fin_or_none(mp.get("lower", mp.get("lower_bound"))), fin_or_none(mp.get("upper", mp.get("upper_bound")))
    val = fin_or_none(dstat.get("median"))
    if val is None:
        if lo_b is None or hi_b is None:
            return None
        val = 0.5 * (lo_b + hi_b)
    seen_m_names.add(pl)
    ev_ref = _s(mp, "evidence_ref")
    is_a = (not ev_ref) or (ev_ref.lower() == "assumption")
    m_k = "" if is_a else next((k for k in _ref_keys(ev_ref, strict=True) if k in ev_src or k in ev_unit), "")
    p_rec = {"name": pname, "value": val, "role": str(mp.get("role") or ""), "lower": lo_b, "upper": hi_b}
    if unit_s := (_s(mp, "unit") or ev_unit.get(m_k, "")):
        p_rec["unit"] = unit_s
    if dstat:
        p_rec.update(ci_low=dstat.get("ci_low"), ci_high=dstat.get("ci_high"))
    if is_a or not _attach_verified_ref(p_rec, ev_src.get(m_k, "") if m_k else ev_ref, add_fn, strict=True):
        p_rec["assumption"] = True
    return p_rec


def build_dmb_bibliography(
    sources_doc: Mapping[str, Any] | Sequence[Any] | None,
    evidence_rows: Sequence[Mapping[str, Any]],
    manifest_dict: Mapping[str, Any] | None,
    draws_summary: Mapping[str, Mapping[str, float | None]],
) -> dict[str, Any]:
    """Deterministically build output/bibliography.json (`papers` + `parameters`) without fabricating provenance."""
    papers, seen = [], set()
    add_fn = lambda r: _add_paper(r, papers, seen)
    for item in _seq_maps(sources_doc.get("sources") if isinstance(sources_doc, Mapping) else sources_doc):
        add_fn(_parse_paper_entry(item))

    params, seen_ev_sig, ev_src, ev_unit = [], set(), {}, {}
    for row in evidence_rows:
        pname, val, src = _s(row, "parameter"), fin_or_none(row.get("value")), _s(row, "source_url_or_doi")
        if not pname or val is None:
            _attach_verified_ref({}, src, add_fn)
            continue
        pop, endp, unit_s, fuw = _s(row, "population"), _s(row, "endpoint"), _s(row, "unit"), _s(row, "follow_up_window")
        for rk in (pname.lower(), *_ref_keys(src)):
            if src:
                ev_src.setdefault(rk, src)
            if unit_s:
                ev_unit[rk] = unit_s if (rk not in ev_unit or ev_unit[rk] == unit_s) else ""
        sig = (pname.lower(), pop.lower(), endp.lower(), unit_s.lower(), fuw.lower(), src.lower())
        if sig in seen_ev_sig:
            continue
        seen_ev_sig.add(sig)
        p_rec = {"name": pname, "value": val, "unit": unit_s, "population": pop, "endpoint": endp}
        if fuw:
            p_rec["follow_up_window"] = fuw
        for k in ("low", "high"):
            if (fv := fin_or_none(row.get(k))) is not None:
                p_rec[k] = fv
        _attach_verified_ref(p_rec, src, add_fn, allow_citation=True)
        params.append(p_rec)

    m_params, seen_m_names = [], set()
    for mp in _seq_maps(_map(manifest_dict).get("parameters")):
        if p_rec := _manifest_param_bib_rec(mp, draws_summary, ev_src, ev_unit, seen_m_names, add_fn):
            m_params.append(p_rec)
    params = [p for p in params if p["name"].lower() not in seen_m_names] + m_params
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
    m, p, s = _map(manifest_dict), _map(proposal_doc), _map(spec_doc)
    eng = _map(m.get("engine"))
    paradigm = str(eng.get("paradigm") or "mechanistic_model")
    integrator = str(eng.get("integrator") or "fixed_dt")

    comps = list(s.get("scenarios") or p.get("scenarios") or sorted(scenarios_map) or ["baseline"])
    outcomes = [str(t["target_id"]) for t in _seq_maps(m.get("targets")) if t.get("target_id")] or list(
        s.get("scored_targets") or p.get("targets") or ["primary_outcome"]
    )
    pops = sorted({v for r in evidence_rows if (v := _s(r, "population"))})
    geo = str(p.get("geography") or s.get("geography") or (", ".join(sorted(strata)) if strata else "study_defined"))
    target_pop = str(p.get("target_population") or s.get("target_population") or (", ".join(pops[:6]) if pops else "study_population"))
    cfg = {**p, **s}
    dr, ppy = fin_or_none(cfg.get("discount_rate")), fin_or_none(cfg.get("periods_per_year"))
    time_horizon = {
        "train_origin": cfg.get("origin"), "rolling_horizon": cfg.get("horizon"),
        "holdout_origin": cfg.get("holdout_origin"),
        "policy_horizon": s.get("holdout_horizon", p.get("policy_horizon", p.get("holdout_periods"))),
        "periods_per_year": 1.0 if ppy is None else ppy, "discount_rate": 0.03 if dr is None else dr,
    }
    assumptions = [
        f"Model engine paradigm={paradigm}, integrator={integrator}.",
        f"Baseline scenario={cfg.get('baseline_scenario', comps[0])}; driver_mode={cfg.get('driver_mode', 'frozen_at_origin')}.",
    ]
    if hyps := _seq_maps(m.get("active_hypotheses")):
        assumptions.append("Active hypothesis ensemble: " + ", ".join(f"{h.get('id')} (w={h.get('weight')})" for h in hyps) + ".")
    if m.get("contract_levers"):
        assumptions.append(f"Billable contract levers: {list(m['contract_levers'])}.")
    limitations = [
        f"Host-assigned study verdict: {host_dec.get('verdict', 'WITHHELD')}.",
        *(
            f"Open finding {f.get('finding_id', '')}: {f.get('explanation', '')}".strip()
            for f in _seq_maps(host_dec.get("open_pivotal_findings"))
        ),
        *(f"Blocking violation {v.get('code', '')}: {v.get('detail', '')}".strip() for v in _seq_maps(host_dec.get("blocking_violations"))),
    ]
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
    analyses = []
    if draws_summary:
        analyses.append({
            "name": "posterior_parameter_uncertainty", "type": "probabilistic_posterior_quantiles",
            "n_parameters": len(draws_summary), "parameters": dict(draws_summary),
        })
    scen_uq = {
        f"{sc}:{tgt}": {
            "point": pt, "ci_low": lo, "ci_high": hi,
            "relative_width": fin_or_none((hi - lo) / max(abs(pt), 1e-9)) if (lo is not None and hi is not None) else None,
        }
        for sc, tmap in sorted(scenarios_map.items())
        for tgt, rec in sorted(tmap.items())
        if (pt := fin_or_none(rec.get("point"))) is not None
        for lo, hi in ((fin_or_none(rec.get("ci_low")), fin_or_none(rec.get("ci_high"))),)
    }
    if scen_uq:
        analyses.append({
            "name": "scenario_probabilistic_uncertainty", "type": "ensemble_credible_intervals",
            "n_metrics": len(scen_uq), "metrics": scen_uq,
        })
    probes = _map(_map(s2a_rcpt).get("probe_summary"))
    if probes.get("levers"):
        analyses.append({
            "name": "host_perturbation_probes", "type": "structural_lever_sensitivity",
            "ran": bool(probes.get("ran")), "levers": dict(probes["levers"]),
        })
    cea_m = _map(cea_summary)
    if published and cea_m.get("available"):
        analyses.append({
            "name": "cea_efficiency_frontier", "type": "economic_dominance_and_icer",
            "baseline_scenario": cea_m.get("baseline_scenario"),
            "discount_rate": cea_m.get("discount_rate"), "frontier": list(cea_m.get("frontier") or []),
        })
    split_val = {
        sk: {"wape": fin_or_none(rep.get("pooled_wape")), "coverage_95": fin_or_none(rep.get("coverage_95"))}
        for sk, rep in _collect_split_reports(s2a_rcpt, ho_rcpt, published)
    }
    if split_val:
        analyses.append({
            "name": "temporal_split_validation_sensitivity", "type": "out_of_sample_predictive_stability", "splits": split_val,
        })
    return {"schema_version": 2, "analyses": analyses}


def _parse_vintage_year(raw: Any) -> int | None:
    s = raw.strip() if isinstance(raw, str) else (str(raw) if isinstance(raw, int) and not isinstance(raw, bool) else "")
    return int(s) if re.fullmatch(r"(?:19[0-9]{2}|20[0-9]{2}|2100)", s) else None


def build_stage1_data_manifest(
    file_records: Sequence[tuple[str, str, str]],
    visible_sources: Mapping[str, Any] | Sequence[Any],
    *,
    ev_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build scrubbed DMB data_collected/manifest.json using canonical 'file' (or legacy 'filename') provenance."""
    src_entries = _seq_maps(visible_sources.get("sources")) if isinstance(visible_sources, Mapping) else _seq_maps(visible_sources)
    has_file = any("file" in item for item in src_entries)
    by_file_url, by_file_yr, non_doi_urls, all_urls = {}, {}, [], []
    for item in src_entries:
        u = _s(item, "url")
        if fk := _s(item, "file" if has_file else "filename"):
            if u and by_file_url.setdefault(fk, u) != u:
                raise SchemaError(f"Conflicting URLs for dataset {fk!r}: {by_file_url[fk]!r} vs {u!r}")
            if (vyr := _parse_vintage_year(item.get("vintage_year"))) is not None:
                by_file_yr.setdefault(fk, vyr)
        if not has_file and _valid_url(u):
            (non_doi_urls if not _clean_doi(u) else all_urls).append(u)
    ev_url = ""
    if isinstance(ev_df, pd.DataFrame) and not ev_df.empty and "source_url_or_doi" in ev_df.columns:
        for raw_s in ev_df["source_url_or_doi"].dropna():
            ref = _classify_ref_str(str(raw_s))
            if ev_url := (ref.get("url") or (f"https://doi.org/{ref['doi']}" if ref.get("doi") else "")):
                break
    default_url = "" if has_file else (non_doi_urls[0] if non_doi_urls else (all_urls[0] if len(all_urls) == 1 else ""))
    fallback_u = {"literature_evidence.csv": ev_url, "observations.csv": default_url}
    datasets = []
    for rel_name, hex_sha, desc in file_records:
        raw_u = by_file_url.get(rel_name, "")
        matched_u = (raw_u if _valid_url(raw_u) else "") or fallback_u.get(rel_name, "")
        datasets.append({
            "filename": rel_name,
            "sha256": hex_sha.removeprefix("sha256:").lower(),
            "description": desc,
            **({"source_url": matched_u} if matched_u else {}),
            **({"vintage_year": by_file_yr[rel_name]} if rel_name in by_file_yr else {}),
        })
    return {"schema_version": 2, "datasets": datasets, **({"source_url": default_url} if default_url else {})}


def _fmt_ci(lo_raw: Any, hi_raw: Any, empty: str = "") -> str:
    lo, hi = fin_or_none(lo_raw), fin_or_none(hi_raw)
    return f"[{_fmt_report_decimal(lo)}, {_fmt_report_decimal(hi)}]" if (lo is not None and hi is not None) else empty


def _render_estimands_section(answer: Mapping[str, Any]) -> str:
    ests = _seq_maps(answer.get("estimands"))
    if not ests:
        return ""
    withheld = str(answer.get("verdict") or "") == "WITHHELD"
    rows = [
        "## Host-Verified Policy Estimands", "",
        "| Estimand | Scenario vs Comparator | Point (95% CI) | Status |", "| --- | --- | --- | --- |",
    ]
    for r in ests:
        eid, sc, comp = str(r.get("estimand_id") or ""), str(r.get("scenario") or ""), str(r.get("comparator") or "—")
        if withheld:
            rows.append(f"| `{eid}` | `{sc}` vs `{comp}` | WITHHELD | withheld |")
        elif r.get("status") != "produced" or (pt := fin_or_none(r.get("point"))) is None:
            rows.append(f"| `{eid}` | `{sc}` vs `{comp}` | NOT_PRODUCED | {r.get('reason') or 'unavailable'} |")
        else:
            ci = _fmt_ci(r.get("ci_low"), r.get("ci_high"))
            rows.append(f"| `{eid}` | `{sc}` vs `{comp}` | {_fmt_report_decimal(pt)}{(' ' + ci) if ci else ''} | produced |")
    return "\n".join(rows)


def augment_report_with_traceability(
    brief_text: str,
    answer: Mapping[str, Any],
    bibliography: Mapping[str, Any] | None,
) -> str:
    """Preserve Stage-5 rendered brief verbatim and append host-locked estimand, scalar & reference tables."""
    base, additions = str(brief_text or "").rstrip(), []
    ans_m = _map(answer)
    if est_md := _render_estimands_section(ans_m):
        additions.append(est_md)
    if scalars := _map(ans_m.get("scalar_outputs")):
        rows = ["## Host-Locked Quantitative Summary", "", "| Metric | Point | 95% CI | Unit |", "| --- | ---: | --- | --- |"]
        for k, rec in sorted(scalars.items()):
            if isinstance(rec, Mapping) and (pt := fin_or_none(rec.get("point"))) is not None:
                ci_s = _fmt_ci(rec.get("ci_low"), rec.get("ci_high"), "—")
                rows.append(f"| `{k}` | {_fmt_report_decimal(pt)} | {ci_s} | {rec.get('unit', '')} |")
        if len(rows) > 4:
            additions.append("\n".join(rows))
    if papers := _seq_maps(_map(bibliography).get("papers")):
        ref_lines = [
            "## Verified References", "",
            *(
                f"{i}. " + " — ".join(dict.fromkeys(ps))
                for i, p in enumerate(papers, 1)
                if (ps := [v for k in ("citation", "title", "doi", "pmid", "url") if (v := _s(p, k))])
            ),
        ]
        if len(ref_lines) > 2:
            additions.append("\n".join(ref_lines))
    parts = [base, *additions] if base else additions
    return "\n\n".join(parts) + "\n"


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
    lines.extend(
        [
            f"- `{rec.get('code', 'UNKNOWN')}` ({rec.get('subject', '')}): {rec.get('detail', '')}"
            for v in bvs for rec in (v if isinstance(v, Mapping) else {"code": str(v)},)
        ] if bvs else ["- None."]
    )
    if nums := _map(answer.get("host_numbers")):
        lines.extend(["", "## Key Host Numbers", "", *(f"- `{k}`: `{v}`" for k, v in sorted(nums.items()))])
    return "\n".join(lines) + "\n"


def _load_interface_runner(model_dir: Path) -> Any:
    iface_path = model_dir / "interface.py"
    if not iface_path.is_file():
        raise SchemaError(f"Missing model/interface.py: {iface_path}")
    app_root_s = str(model_dir.parent.resolve())
    if sys.path[:1] != [app_root_s]:
        sys.path.insert(0, app_root_s)
    for k in [m for m in sys.modules if m == "model" or m.startswith("model.")]:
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
    drv_dfs = {}
    drv_dir = data_dir / "drivers"
    if drv_dir.is_dir():
        for csv_p in sorted(drv_dir.glob("*.csv")):
            if csv_p.is_file() and not csv_p.is_symlink():
                drv_dfs[csv_p.stem] = pd.read_csv(csv_p, dtype={"stratum": str})
    raw_allow = cfg.get("allowed_realized_drivers")
    allow = frozenset(str(x) for x in raw_allow) if isinstance(raw_allow, list) else None
    hd = HostData(obs_df.copy(), drv_dfs or None, _s(cfg, "driver_mode") or "frozen_at_origin", allow)
    return hd, (obs_df if not obs_df.empty else None)


def _wr(path, text):
    path.write_text(text, encoding="utf-8")


def _rd_draws(path):
    return pd.read_csv(path, dtype={"hypothesis_id": str})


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
    rows = []
    if obs_df is not None and not obs_df.empty and cfg.get("train_origin") is not None:
        t_orig, t_hor = cfg["train_origin"], int(cfg.get("train_horizon") or 1)
        base_sc = _s(cfg, "baseline_scenario") or "baseline"
        t_cols = resolve_obs_target_cols(manifest, obs_df, tuple(str(x) for x in (cfg.get("scored_targets") or ())))
        pol, train_hd = PolicyThresholds(), hd.slice_for_origin(t_orig)
        train_obs = train_hd.observations

        def _score_one(dr_df, data_hd, orig, hor, obs_sub, sp_in, sp_out):
            if obs_sub.empty:
                return
            pred = runner(dr_df, data_hd, origin=orig, horizon=int(hor), scenarios=(base_sc,), seeds=(0,), overrides=None)
            if "scenario" in pred.columns:
                pred = pred.loc[pred["scenario"] == base_sc].copy()
            rep_d = score_predictions(pred, obs_sub, split=sp_in, target_cols=t_cols, policy=pol).to_dict()
            rows.extend(_extract_obs_fit_rows(rep_d, sp_out))

        if not train_obs.empty and t_cols:
            ppc_o, ppc_h = resolve_train_ppc_window(train_obs, t_orig, t_hor)
            _score_one(tr_draws, hd.slice_for_origin(ppc_o), ppc_o, ppc_h, train_obs, "train", "train")
            _score_one(rl_draws, train_hd, t_orig, t_hor, obs_df.loc[~obs_df.index.isin(train_obs.index)].copy(), "rolling", "val")
    _wr(out_dir / "calibration_fit.csv", render_calibration_fit_csv(rows))


def _answer_projection_fields(scen_map, cea, host_dec, host_nums, spec_doc, *, published, is_wh):
    proj_scen, proj_est, proj_nums = _project_answer_estimands(scen_map, cea, host_nums, published=published, withheld=is_wh)
    decisions, scope_decls = build_dmb_decisions(host_dec, proj_scen, cea, published=published, spec_doc=spec_doc)
    return {
        "scenarios": proj_scen,
        "scalar_outputs": build_dmb_scalar_outputs(proj_scen, cea, withheld=is_wh) if published else {},
        "decisions": decisions, "scope_declarations": scope_decls, "host_numbers": proj_nums,
        **({"estimands": proj_est} if proj_est else {}),
    }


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
        _wr(out_p / "scenarios.csv", ",".join(DMB_SCENARIO_HEADER) + "\n")
        _wr(out_p / "calibration_fit.csv", render_calibration_fit_csv([]))
        ans = {**base_ans, "scenarios": {}, "scalar_outputs": {}}
        _wr(out_p / "answer.json", dump_json_strict(ans))
        return ans

    manifest = ManifestV2.from_yaml_file(repro_dir / "manifest.yaml")
    draws = _rd_draws(repro_dir / "draws.csv")
    tr_p, rl_p = repro_dir / "train_draws.csv", repro_dir / "rolling_draws.csv"
    tr_draws = _rd_draws(tr_p) if tr_p.is_file() else draws
    rl_draws = _rd_draws(rl_p) if rl_p.is_file() else tr_draws
    hd, obs_df = _load_repro_host_data(Path(data_dir), cfg)
    h_origin, h_horizon = cfg.get("holdout_origin"), int(cfg.get("holdout_horizon") or 1)
    base_sc = str(cfg.get("baseline_scenario") or "baseline")
    scens = tuple(dict.fromkeys([base_sc, *(str(s) for s in (cfg.get("scenarios") or ()))]))
    sliced = hd if (hd.observations.empty and not hd.exogenous_drivers) else hd.slice_for_origin(h_origin)
    saved_sp = list(sys.path)
    try:
        runner = _load_interface_runner(model_dir)
        raw_df = runner(draws, sliced, origin=h_origin, horizon=h_horizon, scenarios=scens, seeds=(0,), overrides=None)
        dr, ppy = fin_or_none(cfg.get("discount_rate")), fin_or_none(cfg.get("periods_per_year"))
        s_df, cea, viols = summarize_scenarios(
            raw_df, manifest, baseline_scenario=base_sc, discount_rate=0.03 if dr is None else dr,
            periods_per_year=1.0 if (ppy is None or ppy <= 0.0) else ppy, expected_scenarios=scens, origin=h_origin,
        )
        if viols or s_df.empty:
            detail = "; ".join(f"{v.code.value}:{v.detail}" for v in viols[:3]) or "empty summarized scenarios"
            raise SchemaError(f"Offline reproduction forecast validation failed: {detail}")
        scen_txt, scen_map, has_rows = normalize_scenarios_csv_text(s_df.to_csv(index=False))
        if not has_rows or not scen_map:
            raise SchemaError("Offline reproduction produced no valid scenario rows")
        _wr(out_p / "scenarios.csv", scen_txt)
        _write_repro_cal_fit(runner, manifest, (tr_draws, rl_draws), hd, obs_df, cfg, out_p)
    finally:
        sys.path[:] = saved_sp
    ans = {
        **base_ans,
        **_answer_projection_fields(
            scen_map, cea, meta.get("host_decision_meta") or meta,
            base_ans.get("host_numbers") or {}, cfg, published=True, is_wh=(str(base_ans.get("verdict") or "") == "WITHHELD"),
        ),
    }
    _wr(out_p / "answer.json", dump_json_strict(ans))
    return ans


def _pick_baseline_scenario(src_cfg: Mapping[str, Any], cea_summary: Any, scens_list: Sequence[str]) -> str:
    return (
        _s(src_cfg, "baseline_scenario")
        or _s(_map(cea_summary), "baseline_scenario")
        or ("baseline" if "baseline" in scens_list else scens_list[0])
    )


def _build_repro_cfg(
    src_cfg: Mapping[str, Any], answer: Mapping[str, Any], cea_summary: Any,
    host_dec: Mapping[str, Any], scens_list: list[str], *, published: bool, is_deep: bool,
) -> dict[str, Any]:
    dr, ppy = fin_or_none(src_cfg.get("discount_rate")), fin_or_none(src_cfg.get("periods_per_year"))
    h_orig, h_hor = src_cfg.get("holdout_origin"), int_or_none(src_cfg.get("holdout_horizon"))
    allow = src_cfg.get("allowed_realized_drivers")
    cea_m = _map(cea_summary)
    meta_keys = (
        "schema_version", "pipeline", "final_state", "verdict", "study_verdict", "committed_digest",
        "post_export_bundle_digest", "claim_tiers", "holdout_metrics", "decisions", "scope_declarations",
        "blocking_violations", "open_pivotal_count", "host_numbers",
    )
    return {
        "schema_version": 2, "published": published, "is_deep": is_deep,
        "train_origin": _json_safe_period(src_cfg.get("origin")),
        "train_horizon": int_or_none(src_cfg.get("horizon")) or 1,
        "holdout_origin": _json_safe_period(src_cfg.get("origin", 0) if h_orig is None else h_orig),
        "holdout_horizon": (int_or_none(src_cfg.get("horizon")) if h_hor is None else h_hor) or 1,
        "scenarios": scens_list, "baseline_scenario": _pick_baseline_scenario(src_cfg, cea_summary, scens_list),
        "discount_rate": 0.03 if dr is None else dr, "periods_per_year": 1.0 if (ppy is None or ppy <= 0.0) else ppy,
        "driver_mode": _s(src_cfg, "driver_mode") or "frozen_at_origin",
        "allowed_realized_drivers": list(allow) if isinstance(allow, list) else None,
        "scored_targets": list(src_cfg.get("scored_targets") or src_cfg.get("targets") or ()),
        "policy_information_cutoff": _json_safe_period(src_cfg.get("policy_information_cutoff")),
        "cea_spec": (
            {
                "cost_targets": [c for c in _s(cea_m, "cost_target").split("+") if c],
                "health_target": _s(cea_m, "health_target"),
                "higher_is_better": cea_m.get("health_direction") == "higher_is_better",
            }
            if cea_m.get("available") else None
        ),
        "answer_meta": {**{k: answer[k] for k in meta_keys}, "host_decision_meta": dict(host_dec)},
    }


def assemble_dmb_export_bundle(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble all DMB deliverable payloads deterministically from host-verified receipts and visible inputs."""
    host_dec, final_state = ctx["host_dec"], str(ctx["final_state"])
    published = final_state == "PUBLISHED"
    ho_rcpt, s2a_rcpt, host_nums = ctx.get("ho_rcpt"), ctx.get("s2a_rcpt"), ctx.get("host_nums") or {}
    scenarios_map, scen_existed = ctx["scen_info"]
    ho_m = _map(ho_rcpt) if published else {}
    cea_summary = ho_m.get("cea_summary")
    spec_doc, prop_doc = ctx.get("spec_doc") or {}, ctx.get("prop_doc") or {}
    study_verdict = str(host_dec.get("verdict") or "WITHHELD")
    verdict = study_verdict if published else "BLOCKED"
    digest = str(host_dec.get("committed_digest") or ho_m.get("committed_digest") or host_nums.get("R:meta:committed_digest") or "")
    answer = {
        "schema_version": 2, "pipeline": "v5", "final_state": final_state, "verdict": verdict,
        "study_verdict": study_verdict, "committed_digest": digest,
        "post_export_bundle_digest": ctx.get("post_digest"), "claim_tiers": dict(host_dec.get("claim_tiers") or {}),
        "holdout_metrics": extract_holdout_metrics(ho_rcpt if published else None, host_nums if published else {}),
        "blocking_violations": list(host_dec.get("blocking_violations") or []),
        "open_pivotal_count": len(_seq(host_dec.get("open_pivotal_findings"))),
        **_answer_projection_fields(
            scenarios_map, cea_summary, host_dec, host_nums, spec_doc or prop_doc,
            published=published, is_wh=(verdict == "WITHHELD"),
        ),
    }
    if not scen_existed:
        answer["scenarios_note"] = "No scenario projections generated (study blocked prior to holdout/scenario evaluation)."

    ev_rows, draws_sum = ctx.get("evidence_rows") or [], ctx.get("draws_summary") or {}
    cal_fit_csv = render_calibration_fit_csv(build_calibration_fit_rows(s2a_rcpt, ho_rcpt, published=published))
    cal_json = build_calibration_json(s2a_rcpt, ho_rcpt, host_nums, published=published)
    bib_json = build_dmb_bibliography(ctx.get("sources_doc"), ev_rows, ctx.get("manifest_dict"), draws_sum)
    model_spec = build_dmb_model_spec(
        ctx.get("manifest_dict"), prop_doc, spec_doc, host_dec, scenarios_map, ev_rows, ctx.get("strata") or (),
    )
    sens_json = build_dmb_sensitivity_json(s2a_rcpt, ho_rcpt, scenarios_map, cea_summary, draws_sum, published=published)
    base_brief = str(ctx.get("brief_text") or "")
    report_md = (
        augment_report_with_traceability(base_brief or generate_fallback_report(answer), answer, bib_json)
        if published
        else generate_fallback_report(answer)
    )
    src_cfg = {**prop_doc, **spec_doc}
    scens_list = list(src_cfg.get("scenarios") or sorted(scenarios_map) or ["baseline"])
    repro_cfg = _build_repro_cfg(
        src_cfg, answer, cea_summary, host_dec, scens_list, published=published, is_deep=bool(ctx.get("is_deep", True)),
    )
    return {
        "answer": answer, "calibration_fit_csv": cal_fit_csv, "calibration_json": cal_json,
        "bibliography_json": bib_json, "model_spec_yaml": yaml.safe_dump(model_spec, sort_keys=False),
        "sensitivity_json": sens_json, "report_md": report_md, "repro_config": repro_cfg,
    }


def _check_reg(path, label):
    _no_link(path, label)
    if not path.exists():
        return False
    if not path.is_file():
        raise SchemaError(f"Expected regular file for {label}: {path}")
    return True


def _opt_load(path, label, loader, want_types, read_text_fn, *, published):
    if not _check_reg(path, label):
        return None
    try:
        raw = loader(read_text_fn(path))
    except RuntimeError:
        raise
    except Exception as exc:
        if not published:
            return None
        raise SchemaError(f"Invalid {label}: {exc}") from exc
    if not isinstance(raw, want_types):
        if not published or want_types == (Mapping,):
            return None
        raise SchemaError(f"{label} has unexpected structure")
    return dict(raw) if want_types == (Mapping,) else raw


def backfill_stage1_data_manifest(
    app: Path, read_text_fn: Any, write_text_fn: Any, *, published: bool = True,
) -> Path | None:
    """Backfill data_collected/manifest.json when absent on visible Stage-1 artifacts (symlink-safe, no vault)."""
    data_dir = Path(app) / "data_collected"
    _no_link(data_dir, "data_collected")
    if not data_dir.exists():
        return None
    if not data_dir.is_dir():
        raise SchemaError(f"Expected directory for data_collected: {data_dir}")
    man_p = data_dir / "manifest.json"
    if _check_reg(man_p, "data_collected/manifest.json"):
        return None

    cands = [(data_dir / "observations.csv", "observations.csv", "Visible empirical observations series")]
    drv_dir = data_dir / "drivers"
    _no_link(drv_dir, "data_collected/drivers")
    if drv_dir.exists():
        if not drv_dir.is_dir():
            raise SchemaError(f"Expected directory for data_collected/drivers: {drv_dir}")
        cands.extend((dp, f"drivers/{dp.name}", f"Exogenous driver series ({dp.stem})") for dp in sorted(drv_dir.glob("*.csv")))
    ev_p, src_p = data_dir / "literature_evidence.csv", data_dir / "sources.json"
    cands.append((ev_p, "literature_evidence.csv", "Structured literature evidence"))
    file_records = [
        (rel, hashlib.sha256(p.read_bytes()).hexdigest(), desc)
        for p, rel, desc in cands if _check_reg(p, f"data_collected/{rel}")
    ]
    has_src, has_ev = _check_reg(src_p, "data_collected/sources.json"), ev_p.is_file()
    if not file_records or not (has_src or has_ev):
        return None

    sources_doc = _opt_load(src_p, "data_collected/sources.json", json.loads, (dict, list), read_text_fn, published=published) or {}
    ev_df = _opt_load(
        ev_p, "data_collected/literature_evidence.csv",
        lambda t: pd.read_csv(io.StringIO(t), dtype=str, keep_default_na=False), (pd.DataFrame,), read_text_fn, published=published,
    )
    try:
        payload = build_stage1_data_manifest(file_records, sources_doc, ev_df=ev_df)
    except SchemaError:
        if published:
            raise
        return None
    write_text_fn(man_p, dump_json_strict(payload))
    return man_p


def read_visible_dmb_inputs(app: Path, manifest_p: Path, read_text_fn: Any, *, published: bool = True) -> dict[str, Any]:
    """Read visible non-symlink data_collected files and manifest dict for DMB export."""
    data_dir = app / "data_collected"
    _no_link(data_dir, "data_collected")
    csv_load = lambda t: list(csv.DictReader(io.StringIO(t)))
    obs_rows = _opt_load(
        data_dir / "observations.csv", "data_collected/observations.csv", csv_load, (list,), read_text_fn, published=False,
    ) or []
    return {
        "sources_doc": _opt_load(
            data_dir / "sources.json", "data_collected/sources.json", json.loads, (dict, list), read_text_fn, published=published,
        ),
        "prop_doc": _opt_load(
            data_dir / "study_proposal.yaml", "data_collected/study_proposal.yaml",
            yaml.safe_load, (Mapping,), read_text_fn, published=published,
        ),
        "evidence_rows": _opt_load(
            data_dir / "literature_evidence.csv", "data_collected/literature_evidence.csv",
            csv_load, (list,), read_text_fn, published=False,
        ) or [],
        "strata": sorted({st for r in obs_rows if (st := _s(r, "stratum"))}),
        "manifest_dict": _opt_load(manifest_p, "output/manifest.yaml", yaml.safe_load, (Mapping,), read_text_fn, published=published),
    }


def format_validated_v5_harbor_flag(attr: str, kind: str, val: Any, quote_fn: Any) -> str | None:
    """Validate and format one Harbor v5 CLI option, rejecting bool/non-finite/nonpositive bounds."""
    if val is None:
        return None
    if kind == "str":
        return quote_fn(s) if (s := str(val).strip()) else None
    if isinstance(val, bool):
        raise ValueError(f"V3AgentOptions.{attr} must be numeric, not bool")
    if kind == "int":
        iv, lo = int(val), (1 if attr == "v5_max_sprints" else 0)
        if iv < lo:
            raise ValueError(f"V3AgentOptions.{attr} must be >= {lo}, got {val!r}")
        return str(iv)
    fv = float(val)
    pos_only = attr in ("v5_branch_deadline", "v5_critic_repair_deadline")
    if not math.isfinite(fv) or (fv <= 0.0 if pos_only else fv < 0.0):
        raise ValueError(f"V3AgentOptions.{attr} out of valid range, got {val!r}")
    return str(fv)


def dump_json_strict(payload: Any) -> str:
    """Serialize payload to deterministic strict JSON rejecting NaN and Infinity."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def persist_export_spec_config(state_dir: Path, spec: Any, write_text_fn: Any) -> Path | None:
    """Persist sanitized non-vault evaluation config from a resolved V5StudySpec into state_dir."""
    if not (cfg := extract_export_spec_config(spec)):
        return None
    st = Path(state_dir)
    _no_link(st, "state_dir")
    st.mkdir(parents=True, exist_ok=True)
    dst = st / "export_spec_config.json"
    _no_link(dst, "state_dir/export_spec_config.json")
    write_text_fn(dst, dump_json_strict(cfg))
    return dst


def _fit_rows_of(obj: Any) -> list[Any]:
    return list(_seq(_map(_map(obj).get("holdout_report")).get("fit_rows")))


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
    if _fit_rows_of(ho_rcpt):
        return dict(ho_rcpt)
    dig = expected_digest or _s(ho_rcpt, "committed_digest")
    wf_ho = _map(_map(wf).get("holdout_receipt"))
    wf_match = bool(wf_ho) and (not dig or _s(wf_ho, "committed_digest") == dig)
    fit_rows = _fit_rows_of(wf_ho) if wf_match else []
    if not fit_rows and state_dir is not None and dig:
        ledger = read_json_fn(Path(state_dir) / "holdout_ledger.json", "state_dir/holdout_ledger.json")
        fit_rows = _fit_rows_of(_map(_map(ledger).get("facts")).get(dig))
    if not fit_rows:
        return dict(ho_rcpt)
    return {**dict(ho_rcpt), "holdout_report": {**dict(_map(ho_rcpt.get("holdout_report"))), "fit_rows": fit_rows}}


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
    _no_link(manifest_p, "output/manifest.yaml")
    if not manifest_p.is_file():
        raise SchemaError(f"Missing required output/manifest.yaml for published DMB export: {manifest_p}")
    manifest = ManifestV2.from_yaml_file(manifest_p)
    spec_m = _map(spec_doc)
    max_eval = max(1, int_or_none(spec_m.get("max_eval_draws")) or 64)
    max_ppc = max(1, int_or_none(spec_m.get("max_ppc_draws")) or 32)
    root = app_root.resolve()
    def _load_checked(n_draws: int, *, fold_key: str | None = None) -> pd.DataFrame:
        lbl = f"fold {fold_key!r} " if fold_key else ""
        try:
            df = load_draws_fn(root, manifest, n_draws, **({"fold_key": fold_key} if fold_key else {}))
        except SchemaError:
            raise
        except Exception as exc:
            raise SchemaError(f"Failed to load {lbl}posterior draws for published DMB export: {exc}") from exc
        if df is None or df.empty:
            raise SchemaError(f"Loaded empty {lbl}posterior draws for published DMB export")
        return df

    eval_draws = _load_checked(max_eval)
    train_draws = _even_pick_df(_load_checked(max(max_ppc, 8)), max_ppc)
    roll_rep = _map(_map(s2a_rcpt).get("rolling_report"))
    eff_fold = _s(spec_m, "fold_key") or _s(roll_rep, "fold_key") or "rolling"
    hyps = manifest.active_hypotheses
    if eff_fold and hyps and all(eff_fold in h.fold_posteriors for h in hyps):
        roll_draws = _even_pick_df(_load_checked(max(max_ppc, 8), fold_key=eff_fold), max_ppc)
    else:
        roll_draws = train_draws
    return {"eval": eval_draws, "train": train_draws, "rolling": roll_draws}


def _check_no_symlinks_under(root: Path, label: str) -> None:
    _no_link(root, label)
    if not root.is_dir():
        return
    for dp, dns, fns in os.walk(root, followlinks=False):
        for name in (*dns, *fns):
            _no_link(Path(dp) / name, f"under {label}")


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
    _no_link(model_dir, "model directory")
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
