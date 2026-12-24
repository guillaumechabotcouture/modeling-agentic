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

from v3._contract_utils import sha256_file
from v3.error_codes import PolicyThresholds, fin_float
from v3.eval_protocol import make_batch_adapter
from v3.host_cea import summarize_scenarios
from v3.host_data import HostData, pick_evenly_spaced_draws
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


fin_or_none = fin_float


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


def _first_fin(row, keys):
    for k in keys:
        if (fv := fin_or_none(row.get(k))) is not None:
            return fv
    return None


def _json_safe_period(val):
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


def _assert_metric_target_consistent(rows, fnames):
    if "metric" in fnames and "target_id" in fnames:
        for idx, r in enumerate(rows):
            if (m_val := _s(r, "metric")) != (t_val := _s(r, "target_id")):
                raise SchemaError(f"scenarios.csv row {idx}: metric {m_val!r} != target_id {t_val!r}")


def _write_csv_str(cols, rows, lt="\n", *, proj=False):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(cols), lineterminator=lt)
    writer.writeheader()
    writer.writerows(({k: r.get(k, "") for k in cols} for r in rows) if proj else rows)
    return buf.getvalue()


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
    if not tgt_col:
        rows = [
            {"scenario": sc, "target_id": tg, "units_or_kind": rec.get("units_or_kind", ""),
             **{k: "" if rec[k] is None else rec[k] for k in ("point", "ci_low", "ci_high")}}
            for sc, tm in parsed.items() for tg, rec in tm.items()
        ]
        tgt_col = "target_id"
    out_rows = (
        {
            "scenario": _s(r, "scenario"), "metric": _s(r, tgt_col),
            "target_id": _s(r, "target_id") or _s(r, tgt_col),
            "point": r.get("point", r.get("value", "")), "ci_low": r.get("ci_low", ""),
            "ci_high": r.get("ci_high", ""), "units_or_kind": r.get("units_or_kind", ""),
        }
        for r in rows
    )
    return _write_csv_str(DMB_SCENARIO_HEADER, out_rows, lt), parsed, True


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
            cand_b = _write_csv_str(DMB_RAW_SCENARIO_HEADER, rows, lt, proj=True).encode("utf-8")
            if f"sha256:{hashlib.sha256(cand_b).hexdigest()}" == expected_sha:
                return True
    except Exception:
        return False
    return False


def _collect_split_reports(s2a_rcpt, ho_rcpt, published):
    s2a, ho = _map(s2a_rcpt), _map(ho_rcpt)
    cands: list[tuple[str, Any]] = [("train", s2a.get("train_report")), ("rolling", s2a.get("rolling_report"))]
    if published:
        cands.append(("holdout", ho.get("holdout_report")))
    return [(k, r) for k, r in cands if isinstance(r, Mapping) and r]


def _first_int(*vals):
    return next(filter(lambda x: x is not None, map(int_or_none, vals)), 0)


def extract_holdout_metrics(
    holdout_rcpt: Mapping[str, Any] | None,
    host_nums: Mapping[str, Any],
    holdout_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract normalized holdout predictive metrics from holdout ledger, receipt, and host_numbers."""
    hl, ho = _map(holdout_ledger), _map(holdout_rcpt)
    rm = _map(ho.get("holdout_report"))
    looks = _first_int(hl.get("holdout_looks"), ho.get("holdout_looks"), host_nums.get("R:meta:holdout_looks"))
    def _pick(rk: str, hk: str = "") -> float | None:
        v = fin_or_none(rm.get(rk))
        return v if v is not None else (fin_or_none(host_nums.get(hk)) if hk else None)
    return {
        "wape": _pick("pooled_wape", "R:holdout_wape"),
        "equal_group_wape": _pick("equal_group_wape"),
        "coverage_95": _pick("coverage_95", "R:holdout_coverage"),
        "mean_crps": _pick("mean_crps", "R:holdout_crps"),
        "persistence_wape": _pick("persistence_wape"),
        "holdout_looks": looks,
    }


def _no_link(path, label):
    if path.is_symlink():
        raise SchemaError(f"Refusing symlink {label}: {path}")


def extract_export_spec_config(spec: Any) -> dict[str, Any]:
    """Extract sanitized non-vault evaluation configuration from a V5StudySpec for DMB export."""
    if spec is None:
        return {}
    s2a, ho = getattr(spec, "stage2a_config", None), getattr(spec, "holdout_config", None)
    cfg: dict[str, Any] = {}
    _to_list = lambda x: list(x or ())
    pairs = (
        (s2a, (("origin", "origin", _json_safe_period), ("fold_key", "fold_key", None),
               ("horizon", "horizon", int_or_none), ("max_ppc_draws", "max_ppc_draws", int_or_none))),
        (ho, (("holdout_origin", "origin", _json_safe_period), ("holdout_horizon", "horizon", int_or_none),
              ("baseline_scenario", "baseline_scenario", None), ("driver_mode", "driver_mode", None),
              ("max_eval_draws", "max_eval_draws", int_or_none),
              ("policy_information_cutoff", "policy_information_cutoff", _json_safe_period),
              ("discount_rate", "discount_rate", fin_or_none), ("periods_per_year", "periods_per_year", fin_or_none),
              ("allowed_realized_drivers", "allowed_realized_drivers", lambda a: None if a is None else sorted(map(str, a))),
              ("scenarios", "scenarios", _to_list), ("scored_targets", "scored_targets", _to_list))),
    )
    for src, items in pairs:
        if src is not None:
            for out_k, attr, fn in items:
                v = getattr(src, attr, None)
                if (out_v := fn(v) if fn else v) is not None:
                    cfg[out_k] = out_v
    return cfg


def cal_fit_row(split: str, target: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Format one aggregate calibration summary record from a split/target score mapping."""
    wape, pers = _first_fin(metrics, ("wape", "pooled_wape", "equal_group_wape")), fin_or_none(metrics.get("persistence_wape"))
    host_bp = metrics.get("beats_persistence")
    bp_b = host_bp if isinstance(host_bp, bool) else (None if (wape is None or pers is None) else wape <= pers)
    n_rows = int_or_none(metrics.get("n_rows"))
    vals = {
        "wape": wape, "coverage_95": fin_or_none(metrics.get("coverage_95")),
        "mean_crps": fin_or_none(metrics.get("mean_crps")), "persistence_wape": pers,
    }
    return {
        "split": split, "target": target, "n_rows": "" if n_rows is None else str(n_rows),
        **{k: "" if v is None else f"{v:.6g}" for k, v in vals.items()},
        "beats_persistence": "" if bp_b is None else str(bp_b).lower(),
    }


def rows_for_split(split: str, report: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Expand one split score report into per-target plus overall aggregate summary records."""
    rep_m = _map(report)
    rows = [cal_fit_row(split, str(tid), sub) for tid, sub in sorted(_map(rep_m.get("per_target")).items()) if isinstance(sub, Mapping)]
    if rows or any(rep_m.get(k) is not None for k in ("n_rows", "pooled_wape", "equal_group_wape", "coverage_95", "mean_crps")):
        rows.append(cal_fit_row(split, "overall", rep_m))
    return rows


def _fmt_num(val):
    fv = fin_or_none(val)
    return "" if fv is None else f"{fv:.8g}"


_SCALAR_SKIP_KINDS = frozenset({"conservation", "resource_flow"})
_SCALAR_SKIP_TARGETS = frozenset({"min_state", "ledger_residual"})
_ABSTAIN_VERDICTS = frozenset({"WITHHELD", "BLOCKED", "INVALID"})


def _fmt_report_decimal(val):
    """Format a finite float as non-scientific comma-grouped decimal prose."""
    if not math.isfinite(val):
        return ""
    s = format(Decimal(f"{val:.8g}"), "f")
    s = s.rstrip("0").rstrip(".") if "." in s else s
    if s in ("-0", "", "0"):
        return "0"
    sign, body = ("-", s[1:]) if s[0] == "-" else ("", s)
    ip, dot, fp = body.partition(".")
    return f"{sign}{f'{int(ip):,}' if len(ip) >= 4 else ip}{dot}{fp}"


def _extract_obs_fit_rows(report, out_split):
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
    return _write_csv_str(DMB_CAL_FIT_HEADER, rows, proj=True)


def _put_unique_key(target, raw_map, base_key, raw_id, val):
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
    if "holdout" not in splits and published and not {"R:holdout_wape", "R:holdout_coverage", "R:holdout_crps"}.isdisjoint(host_nums):
        splits["holdout"] = {
            dk: fin_or_none(host_nums.get(hk))
            for dk, hk in (("pooled_wape", "R:holdout_wape"), ("coverage_95", "R:holdout_coverage"), ("mean_crps", "R:holdout_crps"))
        }
    emp_bench, bench_raw, by_metric = {}, {}, {}
    for r in build_calibration_fit_rows(s2a_rcpt, ho_rcpt, published=published):
        obs, mod, mt = fin_or_none(r.get("observed")), fin_or_none(r.get("modeled")), str(r.get("metric") or "")
        if obs is not None and mod is not None and mt:
            per, st = str(r.get("period") or ""), str(r.get("stratum") or "")
            by_metric.setdefault(mt, []).append((obs, mod))
            _put_unique_key(
                emp_bench, bench_raw, "|".join(filter(None, (per, st, mt))),
                f"{per}\x00{st}\x00{mt}", {"observed": obs, "modeled": mod},
            )
    for mt, pairs in sorted(by_metric.items()):
        ob_l, md_l = zip(*pairs)
        _put_unique_key(
            emp_bench, bench_raw, f"mean_{mt}", f"mean\x00{mt}",
            {"observed": float(np.mean(ob_l)), "modeled": float(np.mean(md_l))},
        )
    holdout_val = {
        sk: {
            "wape": (
                splits[sk].get("equal_group_wape")
                if splits[sk].get("pooled_wape") is None
                else splits[sk].get("pooled_wape")
            ),
            **{k: splits[sk].get(k) for k in ("coverage_95", "mean_crps", "persistence_wape")},
        }
        for sk in ("holdout", "rolling") if sk in splits
    }
    return {"schema_version": 2, "splits": splits, "empirical_benchmarks": emp_bench, "holdout_validation": holdout_val}


def _slug_key(raw):
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_")


def _seq_maps(obj):
    return [x for x in _seq(obj) if isinstance(x, Mapping)]


def _estimand_sets(cea_summary):
    all_ids, diag_ids = set(), set()
    for r in _seq_maps(_map(cea_summary).get("estimands")):
        if eid := _s(r, "estimand_id"):
            all_ids.add(eid)
            if str(r.get("source_kind") or "") in _SCALAR_SKIP_KINDS or str(r.get("target_id") or "") in _SCALAR_SKIP_TARGETS:
                diag_ids.add(eid)
    return frozenset(all_ids), frozenset(diag_ids)


def _is_hidden_wh_token(k):
    return k.startswith(("R:scen:", "R:cea:")) or (k.startswith("R:est:") and k.rsplit(":", 1)[-1] in ("point", "lo", "hi"))


def _project_answer_estimands(scenarios_map, cea_summary, host_nums, *, published, withheld):
    rows = _seq_maps(_map(cea_summary).get("estimands")) if published else []
    hide = (not published) or withheld
    proj_scen = {} if hide else {sc: dict(_map(tm)) for sc, tm in scenarios_map.items()}
    wh_patch = {"point": None, "ci_low": None, "ci_high": None, "status": "withheld", "reason": "study_verdict_withheld"}
    proj_est = [({**r, **wh_patch} if hide else dict(r)) for r in rows]
    proj_nums = {k: v for k, v in host_nums.items() if not (hide and _is_hidden_wh_token(k))} if published else {}
    return proj_scen, proj_est, proj_nums


def build_dmb_scalar_outputs(
    scenarios_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cea_summary: Mapping[str, Any] | None = None,
    *,
    withheld: bool = False,
) -> dict[str, dict[str, Any]]:
    """Deterministically build collision-free DMB answer.json `scalar_outputs` from policy outcomes & CEA."""
    if withheld:
        return {}
    scalars, used_raw, (_, diag_eids) = {}, {}, _estimand_sets(cea_summary)

    def _emit(base: str, raw_id: str, pt: Any, lo: Any, hi: Any, unit: str) -> None:
        if (fv := fin_or_none(pt)) is not None:
            _put_unique_key(scalars, used_raw, _slug_key(base), raw_id, {
                "point": fv, "ci_low": fin_or_none(lo), "ci_high": fin_or_none(hi), "unit": unit,
            })

    for scen, tmap in sorted(scenarios_map.items()):
        for tgt, rec in sorted(_map(tmap).items()):
            if (
                isinstance(rec, Mapping)
                and (kind := _s(rec, "units_or_kind") or "count") not in _SCALAR_SKIP_KINDS
                and tgt not in (_SCALAR_SKIP_TARGETS | diag_eids)
            ):
                _emit(f"{scen}_{tgt}", f"scen:{scen}\x00{tgt}", rec.get("point"), rec.get("ci_low"), rec.get("ci_high"), kind)
    cea_m = _map(cea_summary)
    for row in _seq_maps(cea_m.get("estimands")):
        if row.get("status") == "produced" and (eid := _s(row, "estimand_id")) and eid not in diag_eids:
            _emit(eid, f"est:{eid}", row.get("point"), row.get("ci_low"), row.get("ci_high"), _s(row, "unit") or "count")
    for row in (_seq_maps(cea_m.get("frontier")) if cea_m.get("available") else ()):
        if strat := _s(row, "strategy"):
            for fk, unit in (("icer", "cost_per_health_unit"), ("inc_cost", "cost"), ("inc_effect", "health_unit")):
                _emit(f"{strat}_{fk}", f"cea:{strat}\x00{fk}", row.get(fk), None, None, unit)
    return scalars


_TRIAL_KEEP_KEYS = (
    "trial_id", "estimand_id", "endpoint", "is_heldout", "status", "reason", "source_ref",
    "observed_point", "observed_ci_low", "observed_ci_high", "ci_overlap", "sign_inverted",
    "post_hoc_achievability_status",
)
_TRIAL_MOD_KEYS = ("modeled_point", "modeled_ci_low", "modeled_ci_high", "standardized_gap", "post_hoc_achievability")
_FA_KEEP_KEYS = (
    "name", "value", "lower", "upper", "evidence_ref", "grounded",
    "swept", "reason", "frontier_flipped", "contrast_sign_flipped",
)


def _proj_rec(rec, keys):
    return dict(zip(keys, map(rec.get, keys)))


def _project_trial_confrontation(cea_summary, *, hide):
    raw = _map(cea_summary).get("trial_confrontation")
    rows = _seq_maps(raw.get("trials") if isinstance(raw, Mapping) else raw)
    if not rows:
        return None
    keys = _TRIAL_KEEP_KEYS if hide else (*_TRIAL_KEEP_KEYS, *_TRIAL_MOD_KEYS)
    proj = [
        {**_proj_rec(r, keys), "post_hoc_achievability_status": r.get("post_hoc_achievability_status") or "not_evaluated"}
        for r in rows
    ]
    base = {k: v for k, v in raw.items() if k != "trials"} if isinstance(raw, Mapping) else {"n_trials": len(proj)}
    return {**base, "trials": proj}


def _project_fixed_assumptions(cea_summary, *, hide):
    fa_m = _map(_map(cea_summary).get("fixed_assumption_sensitivity"))
    rows = _seq_maps(fa_m.get("assumptions"))
    if not rows:
        return None
    return {
        "name": "fixed_assumption_boundary_sweep", "type": "fixed_assumption_sensitivity",
        "n_assumptions": int_or_none(fa_m.get("n_assumptions")) or len(rows),
        "swept": int_or_none(fa_m.get("swept")) if not isinstance(fa_m.get("swept"), bool) else bool(fa_m.get("swept")),
        "truncated_at_8": bool(fa_m.get("truncated_at_8", False)),
        "assumptions": [_proj_rec(r, _FA_KEEP_KEYS) if hide else dict(r) for r in rows],
    }


def _decision_flips(host_dec, cea_m):
    m3b = []
    for a in _seq_maps(_map(cea_m.get("fixed_assumption_sensitivity")).get("assumptions")):
        if tags := [k for k in ("frontier_flipped", "contrast_sign_flipped") if a.get(k)]:
            lbl = "grounded" if a.get("grounded") else "ungrounded"
            m3b.append(f"fixed_assumption:{_s(a, 'name')} ({lbl}): {', '.join(tags)}")
    for tr in _seq_maps(_map(_project_trial_confrontation(cea_m, hide=True)).get("trials")):
        if tr.get("status") == "contradicted":
            inv = ", sign_inverted" if tr.get("sign_inverted") else ""
            m3b.append(f"trial:{tr['trial_id']} contradicted ({tr['estimand_id']}{inv})")
    flips = [
        *(f"{f.get('finding_id') or ''}: {_s(f, 'explanation') or _s(f, 'check')}".strip(": ")
          for f in _seq_maps(host_dec.get("open_pivotal_findings"))),
        *(f"{v.get('code', 'VIOLATION')}: {v.get('detail', '')}".strip(": ")
          for v in _seq_maps(host_dec.get("blocking_violations"))),
        *m3b,
    ]
    if not flips:
        flips = ["Material shifts in key calibrated parameters, intervention unit costs, or willingness-to-pay thresholds."]
    return flips, m3b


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
    tiers, cea_m = dict(host_dec.get("claim_tiers") or {}), _map(cea_summary)
    f_strats = (
        list(filter(str.strip, map(str, _seq(cea_m.get("frontier_strategies")))))
        or list(filter(None, (_s(r, "strategy") for r in _seq_maps(cea_m.get("frontier")))))
    ) if cea_m.get("available") else []
    wh_block = not published or verdict in _ABSTAIN_VERDICTS
    ranking = [] if wh_block else list(dict.fromkeys([*f_strats, *sorted(scenarios_map)]))
    primary = next(
        msg for cond, msg in (
            (not published, f"Decision withheld ({verdict}): study blocked prior to sealed holdout evaluation."),
            (verdict == "WITHHELD", "Policy decision withheld pending resolution of open pivotal or verification blockers."),
            (bool(f_strats), f"Host-verified ({verdict}) frontier strategy set: {', '.join(f_strats)}."),
            (bool(ranking), f"Host-verified ({verdict}) scenario comparison completed across: {', '.join(ranking)}."),
            (True, f"Study completed with host verdict {verdict}."),
        ) if cond
    )
    flips, m3b_flips = _decision_flips(host_dec, cea_m)
    spec_m = _map(spec_doc)
    scope_decls = [f"Host study verdict: {verdict}."]
    if tiers:
        scope_decls.append("Claim evidence tiers: " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())) + ".")
    for k, lbl in (("policy_information_cutoff", "Policy information cutoff"), ("driver_mode", "Exogenous driver mode")):
        if spec_m.get(k) not in (None, ""):
            scope_decls.append(f"{lbl}: {spec_m[k]}.")
    scope_decls.extend(
        f"Limitation / decision-flip condition: {t}" for t in dict.fromkeys((*flips[:5], *m3b_flips)) if t not in scope_decls
    )
    return {
        "primary_recommendation": primary, "strategy_ranking": ranking,
        "conditions_that_flip_decision": flips, "verdict": verdict, "claim_tiers": tiers,
    }, scope_decls


def _clean_doi(raw, *, strict=False):
    txt = str(raw or "").strip()
    if not strict:
        txt = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", txt, flags=re.I)
    if m := (_STRICT_DOI_RE.fullmatch(txt) if strict else _DOI_RE.search(txt)):
        return m.group(1).rstrip(".,;:")
    return ""


def _valid_url(s):
    m = _URL_RE.match(s)
    return bool(m) and (m.group(1) is None or 1 <= int(m.group(1)) <= 65535)


def _classify_ref_str(raw, *, strict=False):
    if not (s := str(raw or "").strip()):
        return {}
    out = {"url": s} if _valid_url(s) else {}
    if doi := _clean_doi(s, strict=strict):
        out["doi"] = doi
    p_rx = _STRICT_PMID_RE if strict else _PMID_RE
    if m := (p_rx.fullmatch(s) if strict else p_rx.search(s)):
        out["pmid"] = m.group(1)
    return out if (strict or out) else {"citation": s}


def _parse_paper_entry(raw):
    url, cit, title, pmid_raw = _s(raw, "url"), _s(raw, "citation"), _s(raw, "title"), _s(raw, "pmid")
    pm_m = re.fullmatch(r"(?:pmid[:\s#]*)?(\d{5,10})", pmid_raw, re.I)
    blob = f"{url} {cit} {title}"
    doi = _clean_doi(_s(raw, "doi")) or _clean_doi(blob)
    pmid = pm_m.group(1) if pm_m else (m.group(1) if (m := _PMID_RE.search(blob)) else "")
    url = url or (f"https://doi.org/{doi}" if doi else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""))
    has_u = _valid_url(url)
    if not any((doi, pmid, has_u)):
        return None
    entry: dict[str, Any] = {k: v for k, v in (("title", title), ("citation", cit), ("doi", doi), ("pmid", pmid)) if v}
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
    rec_m = rec or {}
    key = next((f"{p}:{rec_m[p].lower().rstrip('/')}" for p in ("doi", "pmid", "url") if rec_m.get(p)), "")
    if key and key not in seen:
        seen.add(key)
        papers.append(rec_m)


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
    lo_b, hi_b = _first_fin(mp, ("lower", "lower_bound")), _first_fin(mp, ("upper", "upper_bound"))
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


def _ev_bib_rec(row, ev_src, ev_unit, add_fn, seen_ev_sig):
    pname, val, src = _s(row, "parameter"), fin_or_none(row.get("value")), _s(row, "source_url_or_doi")
    if not pname or val is None:
        _attach_verified_ref({}, src, add_fn)
        return None
    pop, endp, unit_s, fuw = (_s(row, k) for k in ("population", "endpoint", "unit", "follow_up_window"))
    for rk in (pname.lower(), *_ref_keys(src)):
        if src:
            ev_src.setdefault(rk, src)
        if unit_s:
            ev_unit[rk] = unit_s if (rk not in ev_unit or ev_unit[rk] == unit_s) else ""
    sig = (pname.lower(), pop.lower(), endp.lower(), unit_s.lower(), fuw.lower(), src.lower())
    if sig in seen_ev_sig:
        return None
    seen_ev_sig.add(sig)
    p_rec = {
        "name": pname, "value": val, "unit": unit_s, "population": pop, "endpoint": endp,
        **({"follow_up_window": fuw} if fuw else {}),
        **{k: fv for k in ("low", "high") if (fv := fin_or_none(row.get(k))) is not None},
    }
    _attach_verified_ref(p_rec, src, add_fn, allow_citation=True)
    return p_rec


def build_dmb_bibliography(
    sources_doc: Mapping[str, Any] | Sequence[Any] | None,
    evidence_rows: Sequence[Mapping[str, Any]],
    manifest_dict: Mapping[str, Any] | None,
    draws_summary: Mapping[str, Mapping[str, float | None]],
) -> dict[str, Any]:
    """Deterministically build output/bibliography.json (`papers` + `parameters`) without fabricating provenance."""
    papers, seen, seen_ev, ev_src, ev_unit, seen_m = [], set(), set(), {}, {}, set()
    add_fn = lambda r: _add_paper(r, papers, seen)
    for item in _seq_maps(sources_doc.get("sources") if isinstance(sources_doc, Mapping) else sources_doc):
        add_fn(_parse_paper_entry(item))
    params = list(filter(None, (_ev_bib_rec(r, ev_src, ev_unit, add_fn, seen_ev) for r in evidence_rows)))
    m_params = list(filter(None, (
        _manifest_param_bib_rec(mp, draws_summary, ev_src, ev_unit, seen_m, add_fn)
        for mp in _seq_maps(_map(manifest_dict).get("parameters"))
    )))
    return {"schema_version": 2, "papers": papers, "parameters": [p for p in params if p["name"].lower() not in seen_m] + m_params}


def _dr_ppy(cfg, *, pos_ppy=True):
    dr, ppy = fin_or_none(cfg.get("discount_rate")), fin_or_none(cfg.get("periods_per_year"))
    return (0.03 if dr is None else dr), (1.0 if (ppy is None or (pos_ppy and ppy <= 0.0)) else ppy)


def _model_spec_notes(m, s, host_dec, cfg, base_sc, eng_lbl):
    hyps = _seq_maps(m.get("active_hypotheses"))
    assumptions = [
        f"Model engine {eng_lbl}.",
        f"Baseline scenario={cfg.get('baseline_scenario', base_sc)}; driver_mode={cfg.get('driver_mode', 'frozen_at_origin')}.",
        *(["Active hypothesis ensemble: " + ", ".join(f"{h.get('id')} (w={h.get('weight')})" for h in hyps) + "."] if hyps else []),
        *([f"Billable contract levers: {list(m['contract_levers'])}."] if m.get("contract_levers") else []),
    ]
    cutoff = s.get("policy_information_cutoff")
    limitations = [
        f"Host-assigned study verdict: {host_dec.get('verdict', 'WITHHELD')}.",
        *(
            f"Open finding {f.get('finding_id', '')}: {f.get('explanation', '')}".strip()
            for f in _seq_maps(host_dec.get("open_pivotal_findings"))
        ),
        *(f"Blocking violation {v.get('code', '')}: {v.get('detail', '')}".strip() for v in _seq_maps(host_dec.get("blocking_violations"))),
        *([f"Information cutoff frozen at period {cutoff}."] if cutoff is not None else []),
    ]
    return assumptions, limitations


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
    paradigm, integrator = _s(eng, "paradigm") or "mechanistic_model", _s(eng, "integrator") or "fixed_dt"
    comps = list(s.get("scenarios") or p.get("scenarios") or sorted(scenarios_map) or ["baseline"])
    outcomes = list(filter(None, (_s(t, "target_id") for t in _seq_maps(m.get("targets"))))) or list(
        s.get("scored_targets") or p.get("targets") or ["primary_outcome"]
    )
    pops = sorted({v for r in evidence_rows if (v := _s(r, "population"))})
    cfg = {**p, **s}
    dr, ppy = _dr_ppy(cfg, pos_ppy=False)
    assumptions, limitations = _model_spec_notes(m, s, host_dec, cfg, comps[0], f"paradigm={paradigm}, integrator={integrator}")
    return {
        "schema_version": 2,
        "geography": _s(p, "geography") or _s(s, "geography") or (", ".join(sorted(strata)) if strata else "study_defined"),
        "target_population": (
            _s(p, "target_population") or _s(s, "target_population") or (", ".join(pops[:6]) if pops else "study_population")
        ),
        "time_horizon": {
            "train_origin": cfg.get("origin"), "rolling_horizon": cfg.get("horizon"),
            "holdout_origin": cfg.get("holdout_origin"),
            "policy_horizon": s.get("holdout_horizon", p.get("policy_horizon", p.get("holdout_periods"))),
            "periods_per_year": ppy, "discount_rate": dr,
        },
        "paradigm": paradigm, "integrator": integrator, "comparators": comps,
        "primary_outcomes": outcomes, "assumptions": assumptions, "limitations": limitations,
    }


def build_dmb_sensitivity_json(
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    scenarios_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cea_summary: Mapping[str, Any] | None,
    draws_summary: Mapping[str, Mapping[str, float | None]],
    *,
    published: bool,
    withheld: bool = False,
) -> dict[str, Any]:
    """Build structured output/sensitivity.json from real host posterior, probe, scenario, and CEA outputs."""
    hide = (not published) or withheld
    scen_uq = {} if hide else {
        f"{sc}:{tgt}": {
            "point": pt, "ci_low": lo, "ci_high": hi,
            "relative_width": fin_or_none((hi - lo) / max(abs(pt), 1e-9)) if (lo is not None and hi is not None) else None,
        }
        for sc, tmap in sorted(scenarios_map.items()) for tgt, rec in sorted(tmap.items())
        if (pt := fin_or_none(rec.get("point"))) is not None
        for lo, hi in ((fin_or_none(rec.get("ci_low")), fin_or_none(rec.get("ci_high"))),)
    }
    probes, cea_m = _map(_map(s2a_rcpt).get("probe_summary")), _map(cea_summary)
    split_val = {
        sk: {
            "wape": fin_or_none(rep.get("equal_group_wape") if rep.get("pooled_wape") is None else rep.get("pooled_wape")),
            "coverage_95": fin_or_none(rep.get("coverage_95")),
        }
        for sk, rep in _collect_split_reports(s2a_rcpt, ho_rcpt, published)
    }
    tc_proj = _project_trial_confrontation(cea_m, hide=hide)
    trials_list = tc_proj["trials"] if tc_proj else []
    fa_entry = _project_fixed_assumptions(cea_m, hide=hide)
    cands = (
        (draws_summary, {"name": "posterior_parameter_uncertainty", "type": "probabilistic_posterior_quantiles",
                         "n_parameters": len(draws_summary), "parameters": dict(draws_summary)}),
        (scen_uq, {"name": "scenario_probabilistic_uncertainty", "type": "ensemble_credible_intervals",
                   "n_metrics": len(scen_uq), "metrics": scen_uq}),
        (probes.get("levers"), {"name": "host_perturbation_probes", "type": "structural_lever_sensitivity",
                                "ran": bool(probes.get("ran")), "levers": dict(probes.get("levers") or {})}),
        ((not hide and cea_m.get("available")), {
            "name": "cea_efficiency_frontier", "type": "economic_dominance_and_icer",
            "baseline_scenario": cea_m.get("baseline_scenario"),
            "discount_rate": cea_m.get("discount_rate"), "frontier": list(cea_m.get("frontier") or []),
        }),
        (trials_list, {
            "name": "external_trial_confrontation", "type": "external_trial_benchmark",
            "n_trials": len(trials_list), "trials": trials_list,
        }),
        (fa_entry, fa_entry),
        (split_val, {"name": "temporal_split_validation_sensitivity", "type": "out_of_sample_predictive_stability", "splits": split_val}),
    )
    return {"schema_version": 2, "analyses": [rec for cond, rec in cands if cond]}


def _parse_vintage_year(raw):
    s = raw.strip() if isinstance(raw, str) else (str(raw) if isinstance(raw, int) and not isinstance(raw, bool) else "")
    return int(s) if re.fullmatch(r"(?:19[0-9]{2}|20[0-9]{2}|2100)", s) else None


def build_stage1_data_manifest(
    file_records: Sequence[tuple[str, str, str]],
    visible_sources: Mapping[str, Any] | Sequence[Any],
    *,
    ev_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build scrubbed DMB data_collected/manifest.json using canonical 'file' (or legacy 'filename') provenance."""
    src_entries = _seq_maps(visible_sources.get("sources") if isinstance(visible_sources, Mapping) else visible_sources)
    has_file = any("file" in item for item in src_entries)
    by_file_urls, by_file_yr, non_doi_urls, all_urls = {}, {}, [], []
    for item in src_entries:
        u = _s(item, "url")
        is_u = _valid_url(u)
        if fk := _s(item, "file" if has_file else "filename"):
            if is_u:
                by_file_urls.setdefault(fk, {})[u] = None
            if (vyr := _parse_vintage_year(item.get("vintage_year"))) is not None:
                by_file_yr.setdefault(fk, vyr)
        if not has_file and is_u:
            (non_doi_urls if not _clean_doi(u) else all_urls).append(u)
    ev_col = ev_df["source_url_or_doi"].dropna() if (isinstance(ev_df, pd.DataFrame) and "source_url_or_doi" in ev_df.columns) else ()
    ev_url = next((
        u for raw_s in ev_col for ref in (_classify_ref_str(str(raw_s)),)
        if (u := ref.get("url") or (f"https://doi.org/{ref['doi']}" if ref.get("doi") else ""))
    ), "")
    default_url = "" if has_file else (non_doi_urls[0] if non_doi_urls else (all_urls[0] if len(all_urls) == 1 else ""))
    fallback_u = {"literature_evidence.csv": ev_url, "observations.csv": default_url}
    datasets = [
        {
            "filename": rel, "sha256": sha.removeprefix("sha256:").lower(), "description": desc,
            **({"source_url": mu} if (mu := (f_urls[0] if f_urls else fallback_u.get(rel, ""))) else {}),
            **({"source_urls": f_urls} if len(f_urls) > 1 else {}),
            **({"vintage_year": by_file_yr[rel]} if rel in by_file_yr else {}),
        }
        for rel, sha, desc in file_records
        for f_urls in (list(by_file_urls.get(rel, ())),)
    ]
    return {"schema_version": 2, "datasets": datasets, **({"source_url": default_url} if default_url else {})}


def _fmt_ci(lo_raw, hi_raw, empty=""):
    lo, hi = fin_or_none(lo_raw), fin_or_none(hi_raw)
    return f"[{_fmt_report_decimal(lo)}, {_fmt_report_decimal(hi)}]" if (lo is not None and hi is not None) else empty


def _abstention_banner(answer):
    verdict = str(answer.get("verdict") or "")
    if verdict not in _ABSTAIN_VERDICTS:
        return ""
    looks = _first_int(answer.get("holdout_looks"), _map(answer.get("holdout_metrics")).get("holdout_looks"))
    ne_txt = "; ".join(
        f"{_s(x, 'finding_id') or _s(x, 'check')}: {_s(x, 'requested_evidence') or _s(x, 'remediation')}"
        for x in _seq_maps(answer.get("next_evidence"))[:5]
    ) or "none recorded"
    return f"> **Decision: {verdict} — No policy adoption is recommended.**\n> Holdout looks: {looks} | Next evidence: {ne_txt}"


def _render_estimands_section(answer):
    ests = _seq_maps(answer.get("estimands"))
    if not ests:
        return ""
    withheld = str(answer.get("verdict") or "") in _ABSTAIN_VERDICTS
    rows = [
        "## Host-Verified Policy Estimands", "",
        "| Estimand | Scenario vs Comparator | Point (95% CI) | Status |", "| --- | --- | --- | --- |",
    ]
    for r in ests:
        eid, sc, comp = str(r.get("estimand_id") or ""), str(r.get("scenario") or ""), str(r.get("comparator") or "—")
        if withheld or r.get("status") == "withheld":
            val_s, st_s = "WITHHELD", "withheld"
        elif r.get("status") != "produced" or (pt := fin_or_none(r.get("point"))) is None:
            val_s, st_s = "NOT_PRODUCED", str(r.get("reason") or "unavailable")
        else:
            ci = _fmt_ci(r.get("ci_low"), r.get("ci_high"))
            val_s, st_s = f"{_fmt_report_decimal(pt)}{(' ' + ci) if ci else ''}", "produced"
        rows.append(f"| `{eid}` | `{sc}` vs `{comp}` | {val_s} | {st_s} |")
    return "\n".join(rows)


def augment_report_with_traceability(
    brief_text: str,
    answer: Mapping[str, Any],
    bibliography: Mapping[str, Any] | None,
) -> str:
    """Preserve Stage-5 rendered brief verbatim and append host-locked estimand, scalar & reference tables."""
    base, additions, ans_m = str(brief_text or "").rstrip(), [], _map(answer)
    if (banner := _abstention_banner(ans_m)) and not base.lstrip().startswith(banner):
        base = f"{banner}\n\n{base}" if base else banner
    if est_md := _render_estimands_section(ans_m):
        additions.append(est_md)
    s_rows = [
        f"| `{k}` | {_fmt_report_decimal(pt)} | {_fmt_ci(rec.get('ci_low'), rec.get('ci_high'), '—')} | {rec.get('unit', '')} |"
        for k, rec in sorted(_map(ans_m.get("scalar_outputs")).items())
        if isinstance(rec, Mapping) and (pt := fin_or_none(rec.get("point"))) is not None
    ]
    if s_rows:
        additions.append("\n".join([
            "## Host-Locked Quantitative Summary", "",
            "| Metric | Point | 95% CI | Unit |", "| --- | ---: | --- | --- |", *s_rows,
        ]))
    ref_rows = [
        f"{i}. " + " — ".join(dict.fromkeys(ps))
        for i, p in enumerate(_seq_maps(_map(bibliography).get("papers")), 1)
        if (ps := list(filter(None, (_s(p, k) for k in ("citation", "title", "doi", "pmid", "url")))))
    ]
    if ref_rows:
        additions.append("\n".join(["## Verified References", "", *ref_rows]))
    return "\n\n".join(filter(None, (base, *additions))) + "\n"


def generate_fallback_report(answer: Mapping[str, Any]) -> str:
    """Generate a deterministic Markdown verification summary when no rendered brief exists."""
    banner, tiers, bvs = _abstention_banner(answer), answer.get("claim_tiers") or {}, answer.get("blocking_violations") or []
    lines = ([banner, ""] if banner else []) + [
        "# Study Verification Summary", "",
        *(f"- **{lbl}:** `{val}`" for lbl, val in (
            ("Final State", answer["final_state"]), ("Verdict", answer["verdict"]),
            ("Study Decision Verdict", answer.get("study_verdict", answer["verdict"])),
            ("Committed Digest", answer["committed_digest"] or "none"),
            ("Open Pivotal Findings", answer["open_pivotal_count"]),
        )),
        "", "## Claim Tiers", "",
        *([f"- `{cid}`: `{tier}`" for cid, tier in sorted(tiers.items())] if tiers else ["- None declared."]),
        "", "## Blocking Violations", "",
        *([f"- `{rec.get('code', 'UNKNOWN')}` ({rec.get('subject', '')}): {rec.get('detail', '')}"
           for v in bvs for rec in (v if isinstance(v, Mapping) else {"code": str(v)},)] if bvs else ["- None."]),
    ]
    if nums := _map(answer.get("host_numbers")):
        lines.extend(["", "## Key Host Numbers", "", *(f"- `{k}`: `{v}`" for k, v in sorted(nums.items()))])
    return "\n".join(lines) + "\n"


def _load_interface_runner(model_dir):
    if not (model_dir / "interface.py").is_file():
        raise SchemaError(f"Missing model/interface.py: {model_dir / 'interface.py'}")
    app_root_s = str(model_dir.parent.resolve())
    if sys.path[:1] != [app_root_s]:
        sys.path.insert(0, app_root_s)
    for k in [m for m in sys.modules if m == "model" or m.startswith("model.")]:
        del sys.modules[k]
    mod = importlib.import_module("model.interface")
    if callable(fb := getattr(mod, "forecast_batch", None)):
        return fb
    if callable(f1 := getattr(mod, "forecast", None)):
        return make_batch_adapter(f1).forecast_batch
    raise SchemaError("model/interface.py missing callable forecast_batch or forecast")


def _load_repro_host_data(data_dir, cfg):
    obs_p, drv_dir = data_dir / "observations.csv", data_dir / "drivers"
    obs_df = pd.read_csv(obs_p, dtype={"stratum": str}) if obs_p.is_file() else pd.DataFrame({"period": []})
    drv_dfs = {
        p.stem: pd.read_csv(p, dtype={"stratum": str})
        for p in (sorted(drv_dir.glob("*.csv")) if drv_dir.is_dir() else ())
        if p.is_file() and not p.is_symlink()
    }
    raw_allow = cfg.get("allowed_realized_drivers")
    allow = frozenset(map(str, raw_allow)) if isinstance(raw_allow, list) else None
    return HostData(obs_df.copy(), drv_dfs or None, _s(cfg, "driver_mode") or "frozen_at_origin", allow), (
        obs_df if not obs_df.empty else None
    )


def _wr(path, text):
    path.write_text(text, encoding="utf-8")


def _rd_draws(path):
    return pd.read_csv(path, dtype={"hypothesis_id": str})


def _write_repro_cal_fit(runner, manifest, split_draws, hd, obs_df, cfg, out_dir):
    from v3.host_scoring import resolve_obs_target_cols, resolve_train_ppc_window, score_predictions

    tr_draws, rl_draws = split_draws
    rows = []
    if obs_df is not None and not obs_df.empty and cfg.get("train_origin") is not None:
        t_orig, t_hor = cfg["train_origin"], int(cfg.get("train_horizon") or 1)
        base_sc = _s(cfg, "baseline_scenario") or "baseline"
        t_cols = resolve_obs_target_cols(manifest, obs_df, tuple(str(x) for x in (cfg.get("scored_targets") or ())))
        pol, train_hd = PolicyThresholds(), hd.slice_for_origin(t_orig)
        train_obs = train_hd.observations
        if not train_obs.empty and t_cols:
            ppc_o, ppc_h = resolve_train_ppc_window(train_obs, t_orig, t_hor)
            val_obs = obs_df.loc[~obs_df.index.isin(train_obs.index)].copy()
            for dr_df, d_hd, orig, hor, sub, sp_in, sp_out in (
                (tr_draws, hd.slice_for_origin(ppc_o), ppc_o, ppc_h, train_obs, "train", "train"),
                (rl_draws, train_hd, t_orig, t_hor, val_obs, "rolling", "val"),
            ):
                if not sub.empty:
                    pred = runner(dr_df, d_hd, origin=orig, horizon=int(hor), scenarios=(base_sc,), seeds=(0,), overrides=None)
                    if "scenario" in pred.columns:
                        pred = pred.loc[pred["scenario"] == base_sc].copy()
                    rows.extend(_extract_obs_fit_rows(
                        score_predictions(pred, sub, split=sp_in, target_cols=t_cols, policy=pol).to_dict(), sp_out,
                    ))
    _wr(out_dir / "calibration_fit.csv", render_calibration_fit_csv(rows))


def _answer_projection_fields(scen_map, cea, host_dec, host_nums, spec_doc, *, published, is_wh):
    proj_scen, proj_est, proj_nums = _project_answer_estimands(scen_map, cea, host_nums, published=published, withheld=is_wh)
    proj_tc = _project_trial_confrontation(cea, hide=(not published) or is_wh)
    decisions, scope_decls = build_dmb_decisions(host_dec, proj_scen, cea, published=published, spec_doc=spec_doc)
    verdict = str(decisions.get("verdict") or ("WITHHELD" if is_wh else "BLOCKED"))
    prim_rec = decisions.get("primary_recommendation")
    rec = None if (not published or is_wh or verdict in _ABSTAIN_VERDICTS) else prim_rec
    return {
        "scenarios": proj_scen,
        "scalar_outputs": build_dmb_scalar_outputs(proj_scen, cea, withheld=is_wh) if (published and not is_wh) else {},
        "decisions": decisions, "scope_declarations": scope_decls, "host_numbers": proj_nums,
        "recommendation": rec, "policy_recommendation": prim_rec,
        **({"estimands": proj_est} if proj_est else {}),
        **({"trial_confrontation": proj_tc} if proj_tc else {}),
    }


def _run_repro_published_forecast(repro_dir, out_p, data_dir, cfg):
    manifest = ManifestV2.from_yaml_file(repro_dir / "manifest.yaml")
    draws = _rd_draws(repro_dir / "draws.csv")
    tr_p, rl_p = repro_dir / "train_draws.csv", repro_dir / "rolling_draws.csv"
    tr_draws = _rd_draws(tr_p) if tr_p.is_file() else draws
    rl_draws = _rd_draws(rl_p) if rl_p.is_file() else tr_draws
    hd, obs_df = _load_repro_host_data(Path(data_dir), cfg)
    dr, ppy = _dr_ppy(cfg)
    h_origin, h_horizon = cfg.get("holdout_origin"), int(cfg.get("holdout_horizon") or 1)
    base_sc = str(cfg.get("baseline_scenario") or "baseline")
    scens = tuple(dict.fromkeys([base_sc, *(str(s) for s in (cfg.get("scenarios") or ()))]))
    sliced = hd if (hd.observations.empty and not hd.exogenous_drivers) else hd.slice_for_origin(h_origin)
    saved_sp = list(sys.path)
    try:
        runner = _load_interface_runner(repro_dir.parent)
        raw_df = runner(draws, sliced, origin=h_origin, horizon=h_horizon, scenarios=scens, seeds=(0,), overrides=None)
        s_df, cea, viols = summarize_scenarios(
            raw_df, manifest, baseline_scenario=base_sc, discount_rate=dr,
            periods_per_year=ppy, expected_scenarios=scens, origin=h_origin,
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
    return scen_map, cea


def run_dmb_repro_offline(app_dir: Path, out_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Regenerate scenarios.csv, calibration_fit.csv, and answer.json offline into an isolated DMB_OUT_DIR."""
    repro_dir = Path(app_dir) / "model" / "_dmb_repro"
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

    scen_map, cea = _run_repro_published_forecast(repro_dir, out_p, data_dir, cfg)
    verdict_s = str(base_ans.get("verdict") or "")
    proj = _answer_projection_fields(
        scen_map, cea, meta.get("host_decision_meta") or meta,
        base_ans.get("host_numbers") or {}, cfg, published=True, is_wh=(verdict_s == "WITHHELD"),
    )
    if isinstance(base_ans.get("decisions"), Mapping):
        decs = dict(base_ans["decisions"])
        if verdict_s in _ABSTAIN_VERDICTS:
            decs["strategy_ranking"] = []
        prim_rec = decs.get("primary_recommendation")
        proj["decisions"] = decs
        proj["policy_recommendation"] = prim_rec
        if verdict_s not in _ABSTAIN_VERDICTS:
            proj["recommendation"] = base_ans.get("recommendation", prim_rec)
    if "scope_declarations" in base_ans:
        proj["scope_declarations"] = list(_seq(base_ans["scope_declarations"]))
    if "trial_confrontation" in base_ans:
        proj["trial_confrontation"] = base_ans["trial_confrontation"]
    ans = {**base_ans, **proj}
    _wr(out_p / "answer.json", dump_json_strict(ans))
    return ans


def _pick_baseline_scenario(src_cfg, cea_summary, scens_list):
    return (
        _s(src_cfg, "baseline_scenario")
        or _s(_map(cea_summary), "baseline_scenario")
        or ("baseline" if "baseline" in scens_list else scens_list[0])
    )


def _build_repro_cfg(src_cfg, answer, cea_summary, host_dec, scens_list, *, published, is_deep):
    dr, ppy = _dr_ppy(src_cfg)
    h_orig, h_hor = src_cfg.get("holdout_origin"), int_or_none(src_cfg.get("holdout_horizon"))
    allow = src_cfg.get("allowed_realized_drivers")
    cea_m = _map(cea_summary)
    meta_keys = (
        "schema_version", "pipeline", "final_state", "verdict", "study_verdict", "committed_digest",
        "post_export_bundle_digest", "claim_tiers", "holdout_metrics", "holdout_looks", "recommendation",
        "policy_recommendation", "next_evidence", "decisions", "scope_declarations", "blocking_violations",
        "open_pivotal_count", "host_numbers", "trial_confrontation",
    )
    return {
        "schema_version": 2, "published": published, "is_deep": is_deep,
        "train_origin": _json_safe_period(src_cfg.get("origin")),
        "train_horizon": int_or_none(src_cfg.get("horizon")) or 1,
        "holdout_origin": _json_safe_period(src_cfg.get("origin", 0) if h_orig is None else h_orig),
        "holdout_horizon": (int_or_none(src_cfg.get("horizon")) if h_hor is None else h_hor) or 1,
        "scenarios": scens_list, "baseline_scenario": _pick_baseline_scenario(src_cfg, cea_summary, scens_list),
        "discount_rate": dr, "periods_per_year": ppy,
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
        "answer_meta": {**{k: answer[k] for k in meta_keys if k in answer}, "host_decision_meta": dict(host_dec)},
    }


def _build_answer_bundle(ctx, cea_summary, *, published, verdict, digest, next_evidence=None, holdout_seal_audit=None):
    host_dec, host_nums = ctx["host_dec"], _map(ctx.get("host_nums"))
    scenarios_map, scen_existed = ctx["scen_info"]
    spec_doc, prop_doc = _map(ctx.get("spec_doc")), _map(ctx.get("prop_doc"))
    hm = extract_holdout_metrics(ctx.get("ho_rcpt") if published else None, host_nums if published else {}, ctx.get("holdout_ledger"))
    seal_audit = dict(
        _map(holdout_seal_audit) or _map(ctx.get("holdout_seal_audit")) or {"schema_version": 2, "holdout_looks": hm["holdout_looks"]},
    )
    hm["holdout_looks"] = _first_int(seal_audit.get("holdout_looks"), hm["holdout_looks"])
    ne = list(next_evidence if next_evidence is not None else _seq(ctx.get("next_evidence")))
    answer = {
        "schema_version": 2, "pipeline": "v5", "final_state": str(ctx["final_state"]), "verdict": verdict,
        "study_verdict": str(host_dec.get("verdict") or "WITHHELD"), "committed_digest": digest,
        "post_export_bundle_digest": ctx.get("post_digest"), "claim_tiers": dict(host_dec.get("claim_tiers") or {}),
        "holdout_looks": hm["holdout_looks"], "holdout_metrics": hm,
        "blocking_violations": list(host_dec.get("blocking_violations") or []),
        "open_pivotal_count": len(_seq(host_dec.get("open_pivotal_findings"))), "next_evidence": ne,
        **_answer_projection_fields(
            scenarios_map, cea_summary, host_dec, host_nums, spec_doc or prop_doc,
            published=published, is_wh=(verdict == "WITHHELD"),
        ),
    }
    if not scen_existed:
        answer["scenarios_note"] = "No scenario projections generated (study blocked prior to holdout/scenario evaluation)."
    return answer, seal_audit


def assemble_dmb_export_bundle(
    ctx: Mapping[str, Any],
    *,
    next_evidence: Sequence[Mapping[str, Any]] | None = None,
    holdout_seal_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble all DMB deliverable payloads deterministically from host-verified receipts and visible inputs."""
    host_dec, published = ctx["host_dec"], str(ctx["final_state"]) == "PUBLISHED"
    ho_rcpt, s2a_rcpt, host_nums = ctx.get("ho_rcpt"), ctx.get("s2a_rcpt"), _map(ctx.get("host_nums"))
    scenarios_map = ctx["scen_info"][0]
    cea_summary = _map(ho_rcpt).get("cea_summary") if published else None
    spec_doc, prop_doc = _map(ctx.get("spec_doc")), _map(ctx.get("prop_doc"))
    verdict = str(host_dec.get("verdict") or "WITHHELD") if published else "BLOCKED"
    digest = str(
        host_dec.get("committed_digest")
        or _map(ho_rcpt if published else None).get("committed_digest")
        or host_nums.get("R:meta:committed_digest")
        or ""
    )
    answer, seal_audit = _build_answer_bundle(
        ctx, cea_summary, published=published, verdict=verdict, digest=digest,
        next_evidence=next_evidence, holdout_seal_audit=holdout_seal_audit,
    )
    ev_rows, draws_sum = ctx.get("evidence_rows") or [], ctx.get("draws_summary") or {}
    bib_json = build_dmb_bibliography(ctx.get("sources_doc"), ev_rows, ctx.get("manifest_dict"), draws_sum)
    model_spec = build_dmb_model_spec(
        ctx.get("manifest_dict"), prop_doc, spec_doc, host_dec, scenarios_map, ev_rows, ctx.get("strata") or (),
    )
    src_cfg = {**prop_doc, **spec_doc}
    scens_list = list(src_cfg.get("scenarios") or sorted(scenarios_map) or ["baseline"])
    sens_json = build_dmb_sensitivity_json(
        s2a_rcpt, ho_rcpt, scenarios_map, cea_summary, draws_sum,
        published=published, withheld=(not published or verdict == "WITHHELD"),
    )
    return {
        "answer": answer, "holdout_seal_audit": seal_audit,
        "calibration_fit_csv": render_calibration_fit_csv(build_calibration_fit_rows(s2a_rcpt, ho_rcpt, published=published)),
        "calibration_json": build_calibration_json(s2a_rcpt, ho_rcpt, host_nums, published=published),
        "bibliography_json": bib_json, "model_spec_yaml": yaml.safe_dump(model_spec, sort_keys=False),
        "sensitivity_json": sens_json,
        "report_md": (
            augment_report_with_traceability(
                str(ctx.get("brief_text") or "") or generate_fallback_report(answer), answer, bib_json,
            )
            if published else generate_fallback_report(answer)
        ),
        "repro_config": _build_repro_cfg(
            src_cfg, answer, cea_summary, host_dec, scens_list, published=published, is_deep=bool(ctx.get("is_deep", True)),
        ),
    }


def _check_kind(path, label, *, is_dir=False):
    _no_link(path, label)
    if not path.exists():
        return False
    ok, kind = (path.is_dir(), "directory") if is_dir else (path.is_file(), "regular file")
    if not ok:
        raise SchemaError(f"Expected {kind} for {label}: {path}")
    return True


def _opt_load(path, label, loader, want_types, read_text_fn, *, published):
    if not _check_kind(path, label):
        return None
    try:
        raw = loader(read_text_fn(path))
    except RuntimeError:
        raise
    except Exception as exc:
        if not published:
            return None
        raise SchemaError(f"Invalid {label}: {exc}") from exc
    if isinstance(raw, want_types):
        return dict(raw) if want_types == (Mapping,) else raw
    if published and want_types != (Mapping,):
        raise SchemaError(f"{label} has unexpected structure")
    return None


def backfill_stage1_data_manifest(
    app: Path, read_text_fn: Any, write_text_fn: Any, *, published: bool = True,
) -> Path | None:
    """Backfill data_collected/manifest.json when absent on visible Stage-1 artifacts (symlink-safe, no vault)."""
    data_dir = Path(app) / "data_collected"
    man_p, drv_dir = data_dir / "manifest.json", data_dir / "drivers"
    ev_p, src_p = data_dir / "literature_evidence.csv", data_dir / "sources.json"
    if not _check_kind(data_dir, "data_collected", is_dir=True) or _check_kind(man_p, "data_collected/manifest.json"):
        return None
    cands = [
        (data_dir / "observations.csv", "observations.csv", "Visible empirical observations series"),
        *((dp, f"drivers/{dp.name}", f"Exogenous driver series ({dp.stem})")
          for dp in (sorted(drv_dir.glob("*.csv")) if _check_kind(drv_dir, "data_collected/drivers", is_dir=True) else ())),
        (ev_p, "literature_evidence.csv", "Structured literature evidence"),
    ]
    file_records = [(rel, sha256_file(p), desc) for p, rel, desc in cands if _check_kind(p, f"data_collected/{rel}")]
    if not file_records or not (_check_kind(src_p, "data_collected/sources.json") or ev_p.is_file()):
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
    specs = (
        ("obs_rows", data_dir / "observations.csv", "data_collected/observations.csv", csv_load, (list,), False),
        ("sources_doc", data_dir / "sources.json", "data_collected/sources.json", json.loads, (dict, list), published),
        ("prop_doc", data_dir / "study_proposal.yaml", "data_collected/study_proposal.yaml", yaml.safe_load, (Mapping,), published),
        ("evidence_rows", data_dir / "literature_evidence.csv", "data_collected/literature_evidence.csv", csv_load, (list,), False),
        ("manifest_dict", manifest_p, "output/manifest.yaml", yaml.safe_load, (Mapping,), published),
    )
    loaded = {k: _opt_load(p, lbl, fn, wt, read_text_fn, published=pub) for k, p, lbl, fn, wt, pub in specs}
    obs_rows = loaded.pop("obs_rows") or []
    loaded["evidence_rows"] = loaded["evidence_rows"] or []
    loaded["strata"] = sorted(set(filter(None, (_s(r, "stratum") for r in obs_rows))))
    return loaded


def format_validated_v5_harbor_flag(attr: str, kind: str, val: Any, quote_fn: Any) -> str | None:
    """Validate and format one Harbor v5 CLI option, rejecting bool/non-finite/nonpositive bounds."""
    if val is None:
        return None
    if kind == "str":
        return quote_fn(s) if (s := str(val).strip()) else None
    if isinstance(val, bool):
        raise ValueError(f"V3AgentOptions.{attr} must be numeric, not bool")
    if kind == "int":
        iv, lo = int(val), int(attr == "v5_max_sprints")
        if iv < lo:
            raise ValueError(f"V3AgentOptions.{attr} must be >= {lo}, got {val!r}")
        return str(iv)
    fv, pos_only = float(val), attr in ("v5_branch_deadline", "v5_critic_repair_deadline")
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


def load_split_repro_draws(
    app_root: Path,
    manifest_p: Path,
    spec_doc: Mapping[str, Any] | None,
    s2a_rcpt: Mapping[str, Any] | None,
    load_draws_fn: Any,
) -> dict[str, pd.DataFrame]:
    """Fail-closed loader for exact per-split representative draws (eval, train, rolling) matching host scoring."""
    if not _check_kind(manifest_p, "output/manifest.yaml"):
        raise SchemaError(f"Missing required output/manifest.yaml for published DMB export: {manifest_p}")
    manifest, spec_m, root = ManifestV2.from_yaml_file(manifest_p), _map(spec_doc), app_root.resolve()
    max_eval = max(1, int_or_none(spec_m.get("max_eval_draws")) or 64)
    max_ppc = max(1, int_or_none(spec_m.get("max_ppc_draws")) or 32)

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
    train_draws = pick_evenly_spaced_draws(_load_checked(max(max_ppc, 8)), max_ppc)
    eff_fold = _s(spec_m, "fold_key") or _s(_map(_map(s2a_rcpt).get("rolling_report")), "fold_key") or "rolling"
    hyps = manifest.active_hypotheses
    has_fold = bool(eff_fold and hyps and all(eff_fold in h.fold_posteriors for h in hyps))
    roll_draws = pick_evenly_spaced_draws(_load_checked(max(max_ppc, 8), fold_key=eff_fold), max_ppc) if has_fold else train_draws
    return {"eval": eval_draws, "train": train_draws, "rolling": roll_draws}


def _check_no_symlinks_under(root, label):
    _no_link(root, label)
    if root.is_dir():
        for dp, dns, fns in os.walk(root, followlinks=False):
            for name in (*dns, *fns):
                _no_link(Path(dp) / name, f"under {label}")


def _rm_repro_tmp(path):
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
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
            if not _check_kind(manifest_p, "output/manifest.yaml"):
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
