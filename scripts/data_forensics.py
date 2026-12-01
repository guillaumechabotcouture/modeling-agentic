#!/usr/bin/env python3
"""Deterministic, sandboxed, zero-prose data forensics profiler for v2 (`data_forensics.json`).

    python3 scripts/data_forensics.py --self-test
    python3 scripts/data_forensics.py <run_dir>

Profiles every staged (`data/inputs/`), acquired (`data/inputs/acquired/`), and derived (`data/derived/`)
tabular dataset inside the narrow sandbox (`scripts/pipeline.py:_bwrap_narrow_cmd` on Linux; isolated
subprocess on macOS), emitting strictly typed numeric and structural diagnostics into `data_forensics.json`:
row/column counts, API page-limit truncation alerts, missingness, quantiles, empirical overdispersion,
sparse low-count strata (<5), coded ISO date/year period spans and gaps, hash-based cross-table unit-ID
join coverage, panel/calibration readiness hints, and coded literature/trial view indexes.

NEVER emits raw untrusted cell prose (preserving `S_ACQ_NOPROSE` and `PathPolicy.acquired_read_denied`).
Nothing here names a disease, country, or subnational unit.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS)

FORENSICS_FILE = "data_forensics.json"
PRODUCER = "scripts/data_forensics.py"


def _sio():
    for _p in (REPO, SCRIPTS):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from lib import safe_io as SIO
    return SIO
MAX_SCAN_BYTES = 25 * 1024 * 1024
MAX_COLUMNS = 60
MAX_ROWS_SCAN = 200_000
MAX_KEY_CARDINALITY = 5_000
SANDBOX_TIMEOUT_S = 25.0

_SAFE_COL_RE = re.compile(r"[^A-Za-z0-9_ .\-]")
_ISO_DAY_RE = re.compile(r"^(19|20)\d{2}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_ISO_MON_RE = re.compile(r"^(19|20)\d{2}-(0[1-9]|1[0-2])$")
_ISO_WEEK_RE = re.compile(r"^(19|20)\d{2}-W(0[1-9]|[1-4]\d|5[0-3])$")
_YEAR_STR_RE = re.compile(r"^(19[5-9]\d|20[0-3]\d)$")
_TIME_COL_HINT_RE = re.compile(r"(?:^|_)(?:year|yr|date|period|month|week|season|time|t)(?:$|_)", re.I)
_UNIT_COL_HINT_RE = re.compile(r"(?:^|_)(?:unit|id|area|region|district|state|province|county|admin|spatial|location|geo|iso|code|stratum|site)(?:$|_)", re.I)


def _sanitize_col(name: str, idx: int) -> str:
    s = _SAFE_COL_RE.sub("", str(name or "")).strip()[:64]
    return s if s else f"col_{idx}"


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _round_num(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if abs(v) >= 1000.0:
        return round(v, 2)
    if abs(v) >= 1.0:
        return round(v, 4)
    return round(v, 6)


def _period_gap_count(periods: list[str]) -> int:
    """Count missing integer years or YYYY-MM months between min and max coded periods."""
    uniq = sorted(set(periods))
    if len(uniq) < 2:
        return 0
    if all(_YEAR_STR_RE.fullmatch(p) for p in uniq):
        ys = sorted(int(p) for p in uniq)
        return max(0, (ys[-1] - ys[0] + 1) - len(ys))
    if all(_ISO_MON_RE.fullmatch(p) for p in uniq):
        ms = sorted(int(p[:4]) * 12 + (int(p[5:7]) - 1) for p in uniq)
        return max(0, (ms[-1] - ms[0] + 1) - len(ms))
    if all(_ISO_WEEK_RE.fullmatch(p) for p in uniq):
        ws = sorted(int(p[:4]) * 52 + (int(p[6:8]) - 1) for p in uniq)
        span = ws[-1] - ws[0] + 1
        return max(0, span - len(ws)) if span <= 520 else 0
    return 0


def _load_tabular_rows(path: str, content_type: str) -> tuple[list[str], list[list[str]], str | None]:
    """Read a tabular CSV/TSV/JSON file into (header, rows, err)."""
    try:
        sz = os.path.getsize(path)
    except OSError as e:
        return [], [], f"unreadable: {e}"
    if sz == 0:
        return [], [], "empty file"
    if sz > MAX_SCAN_BYTES:
        return [], [], f"file exceeds {MAX_SCAN_BYTES} byte forensics cap"
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        return [], [], f"read failed: {e}"

    ct = (content_type or "").split(";")[0].strip().lower()
    ext = os.path.splitext(path)[1].lower()
    if not ct:
        ct = {".csv": "text/csv", ".tsv": "text/tab-separated-values", ".tab": "text/tab-separated-values",
              ".json": "application/json"}.get(ext, "")

    if ct in ("text/csv", "text/tab-separated-values"):
        delim = "\t" if ct == "text/tab-separated-values" else ","
        try:
            text = raw.decode("utf-8-sig")
            reader = csv.reader(io.StringIO(text), delimiter=delim)
            hdr = next(reader, None)
            if not hdr:
                return [], [], "empty header"
            rows: list[list[str]] = []
            for row in reader:
                if not row or all(c.strip() == "" for c in row):
                    continue
                rows.append(row)
                if len(rows) >= MAX_ROWS_SCAN:
                    break
            return [str(h) for h in hdr], rows, None
        except Exception as e:  # noqa: BLE001
            return [], [], f"delimited parse failed: {type(e).__name__}"

    if ct == "application/json":
        try:
            parsed = json.loads(raw.decode("utf-8-sig"))
        except Exception as e:  # noqa: BLE001
            return [], [], f"JSON parse failed: {type(e).__name__}"
        records: list[Mapping] = []
        if isinstance(parsed, list):
            if len(parsed) == 2 and isinstance(parsed[1], list):
                records = [r for r in parsed[1] if isinstance(r, Mapping)]
            else:
                records = [r for r in parsed if isinstance(r, Mapping)]
        elif isinstance(parsed, Mapping):
            res_in = parsed.get("result")
            if isinstance(res_in, Mapping):
                for rk in ("records", "results"):
                    if isinstance(res_in.get(rk), list):
                        records = [r for r in res_in[rk] if isinstance(r, Mapping)]
                        break
            if not records:
                hits_in = parsed.get("hits")
                if isinstance(hits_in, Mapping) and isinstance(hits_in.get("hits"), list):
                    records = [r for r in hits_in["hits"] if isinstance(r, Mapping)]
            if not records:
                for lk in ("value", "Data", "data", "results", "records", "items"):
                    if isinstance(parsed.get(lk), list):
                        records = [r for r in parsed[lk] if isinstance(r, Mapping)]
                        break
        if not records:
            return [], [], "no tabular JSON records"
        records = records[:MAX_ROWS_SCAN]
        hdr = sorted({str(k) for r in records[:500] for k in r.keys()})[:MAX_COLUMNS]
        rows_j: list[list[str]] = []
        for r in records:
            out_r = []
            for k in hdr:
                v = r.get(k)
                if v is None:
                    out_r.append("")
                elif isinstance(v, (dict, list)):
                    out_r.append(json.dumps(v, sort_keys=True, separators=(",", ":")))
                else:
                    out_r.append(str(v))
            rows_j.append(out_r)
        return hdr, rows_j, None
    return [], [], f"non-tabular type {ct!r}"


def _tok_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _profile_one_table(meta: Mapping) -> tuple[dict, dict[str, dict]]:
    """Profile one mounted tabular file; returns (public_summary, internal_key_hash_sets)."""
    mount_path = str(meta["mount_path"])
    rel = str(meta["path"])
    origin = str(meta["origin"])
    ct = str(meta.get("content_type") or "")
    hdr, rows, err = _load_tabular_rows(mount_path, ct)
    entry: dict = {
        "path": rel,
        "origin": origin,
        "content_type": ct,
        "bytes": int(meta.get("bytes") or 0),
    }
    if meta.get("source_id"):
        entry["source_id"] = str(meta["source_id"])
    if meta.get("endpoint"):
        entry["endpoint"] = str(meta["endpoint"])
    if err is not None:
        entry["status"] = "skipped"
        entry["note"] = err
        return entry, {}

    n_rows = len(rows)
    n_cols = len(hdr)
    entry["status"] = "ok"
    entry["row_count"] = n_rows
    entry["col_count"] = n_cols
    req_limit = meta.get("requested_limit")
    hit_limit = bool(
        origin == "acquired"
        and n_rows > 0
        and (
            bool(meta.get("truncated_hint"))
            or (isinstance(req_limit, int) and req_limit > 0 and n_rows == req_limit)
        )
    )
    entry["truncated_at_limit"] = hit_limit

    cols_out: list[dict] = []
    key_hashes: dict[str, dict] = {}
    col_vals_raw: dict[str, list[str]] = {}
    col_types: dict[str, str] = {}
    col_numeric: dict[str, list[float | None]] = {}

    for idx, raw_name in enumerate(hdr[:MAX_COLUMNS]):
        cname = _sanitize_col(raw_name, idx)
        raw_col = [r[idx].strip() if idx < len(r) else "" for r in rows]
        non_empty = [v for v in raw_col if v != ""]
        n_ne = len(non_empty)
        n_miss = n_rows - n_ne
        miss_pct = round(100.0 * n_miss / n_rows, 2) if n_rows > 0 else 0.0
        distinct_n = len(set(non_empty))

        # Classify strictly: coded ISO date -> integer year (when temporal column) -> numeric -> string
        is_iso_date = bool(non_empty) and all(
            _ISO_DAY_RE.fullmatch(v) or _ISO_MON_RE.fullmatch(v) or _ISO_WEEK_RE.fullmatch(v)
            for v in non_empty
        )
        is_year_col = (
            bool(non_empty)
            and all(_YEAR_STR_RE.fullmatch(v) for v in non_empty)
            and bool(_TIME_COL_HINT_RE.search(cname))
        )

        if is_iso_date or is_year_col:
            cinfo = {
                "name": cname,
                "type": "date",
                "non_empty": n_ne,
                "missing_n": n_miss,
                "missing_pct": miss_pct,
                "distinct_n": distinct_n,
                "min_period": min(non_empty),
                "max_period": max(non_empty),
                "n_periods": distinct_n,
                "missing_periods_n": _period_gap_count(non_empty),
            }
            cols_out.append(cinfo)
            col_types[cname] = "date"
            col_vals_raw[cname] = raw_col
            continue

        nums: list[float] = []
        num_aligned: list[float | None] = []
        all_num = bool(non_empty)
        if all_num:
            for v in raw_col:
                if v == "":
                    num_aligned.append(None)
                    continue
                try:
                    fv = float(v)
                    if not math.isfinite(fv):
                        all_num = False
                        break
                    nums.append(fv)
                    num_aligned.append(fv)
                except ValueError:
                    all_num = False
                    break

        if all_num and nums:
            s_nums = sorted(nums)
            mn, mx = s_nums[0], s_nums[-1]
            mean_v = sum(s_nums) / len(s_nums)
            var_v = sum((x - mean_v) ** 2 for x in s_nums) / max(1, len(s_nums) - 1) if len(s_nums) > 1 else 0.0
            is_int = all(abs(x - round(x)) < 1e-9 for x in s_nums)
            is_prop = bool(mn >= 0.0 and mx <= 1.0 and not is_int)
            zero_n = sum(1 for x in s_nums if x == 0.0)
            neg_n = sum(1 for x in s_nums if x < 0.0)
            lt5_n = sum(1 for x in s_nums if 0.0 <= x < 5.0) if is_int and mn >= 0.0 else 0
            pos_vals = [x for x in s_nums if x > 0.0]
            span_oom = round(math.log10(mx / pos_vals[0]), 2) if pos_vals and mx > pos_vals[0] else 0.0
            disp = round(var_v / mean_v, 3) if (mean_v > 0.0 and len(s_nums) >= 2 and mn >= 0.0) else None
            cinfo = {
                "name": cname,
                "type": "number",
                "non_empty": n_ne,
                "missing_n": n_miss,
                "missing_pct": miss_pct,
                "distinct_n": distinct_n,
                "min": _round_num(mn),
                "q05": _round_num(_quantile(s_nums, 0.05)),
                "median": _round_num(_quantile(s_nums, 0.50)),
                "mean": _round_num(mean_v),
                "q95": _round_num(_quantile(s_nums, 0.95)),
                "max": _round_num(mx),
                "zero_n": zero_n,
                "neg_n": neg_n,
                "low_count_lt5_n": lt5_n,
                "is_integer_like": is_int,
                "is_proportion_0_1": is_prop,
                "dispersion_ratio": disp,
                "span_orders_of_magnitude": span_oom,
            }
            cols_out.append(cinfo)
            col_types[cname] = "number"
            col_numeric[cname] = num_aligned
            if is_int and 2 <= distinct_n <= MAX_KEY_CARDINALITY and not _TIME_COL_HINT_RE.search(cname) and _UNIT_COL_HINT_RE.search(cname):
                key_hashes[cname] = {
                    "exact": {_tok_hash(v) for v in non_empty},
                    "ci": {_tok_hash(v.lower()) for v in non_empty},
                }
        else:
            cinfo = {
                "name": cname,
                "type": "string",
                "non_empty": n_ne,
                "missing_n": n_miss,
                "missing_pct": miss_pct,
                "distinct_n": distinct_n,
            }
            cols_out.append(cinfo)
            col_types[cname] = "string"
            col_vals_raw[cname] = raw_col
            if 2 <= distinct_n <= MAX_KEY_CARDINALITY:
                key_hashes[cname] = {
                    "exact": {_tok_hash(v) for v in non_empty},
                    "ci": {_tok_hash(v.lower()) for v in non_empty},
                }

    entry["columns"] = cols_out

    # Panel / calibration readiness detection (purely numeric/structural; zero cell strings emitted)
    date_cols = [c for c in cols_out if c["type"] == "date" and c["distinct_n"] >= 2]
    num_cols = [c for c in cols_out if c["type"] == "number" and c["distinct_n"] >= 2]
    str_key_cands = [
        c for c in cols_out
        if c["type"] == "string" and 2 <= c["distinct_n"] <= max(250, n_rows // 2 + 1)
    ]
    unit_col = next((c for c in str_key_cands if _UNIT_COL_HINT_RE.search(c["name"])), None)
    if unit_col is None and date_cols and str_key_cands:
        unit_col = min(str_key_cands, key=lambda c: abs(c["distinct_n"] * date_cols[0]["distinct_n"] - n_rows))
    val_col = next(
        (c for c in num_cols if c["min"] >= 0.0 and (c["is_integer_like"] or c["is_proportion_0_1"])),
        num_cols[0] if num_cols else None,
    )
    if val_col is not None and (date_cols or unit_col is not None) and n_rows >= 4:
        t_col = date_cols[0] if date_cols else None
        n_units = int(unit_col["distinct_n"]) if unit_col is not None else 1
        n_periods = int(t_col["distinct_n"]) if t_col is not None else 1
        expected_cells = max(1, n_units * n_periods)
        complete_pct = round(min(100.0, 100.0 * n_rows / expected_cells), 2)
        u_zeros = 0
        u_lt5 = 0
        if unit_col is not None and unit_col["name"] in col_vals_raw and val_col["name"] in col_numeric:
            by_u: dict[str, list[float]] = {}
            u_raw = col_vals_raw[unit_col["name"]]
            v_num = col_numeric[val_col["name"]]
            for uk, vv in zip(u_raw, v_num):
                if uk and vv is not None:
                    by_u.setdefault(uk, []).append(vv)
            for vs in by_u.values():
                if any(x == 0.0 for x in vs):
                    u_zeros += 1
                if val_col["is_integer_like"] and any(0.0 <= x < 5.0 for x in vs):
                    u_lt5 += 1
        disp = val_col.get("dispersion_ratio")
        if val_col["is_proportion_0_1"]:
            fam = "binomial"
        elif val_col["is_integer_like"] and val_col["min"] >= 0.0:
            fam = "negative_binomial" if (disp is not None and disp > 2.0) else "poisson"
        else:
            fam = "gaussian"
        scale = "log" if float(val_col.get("span_orders_of_magnitude") or 0.0) >= 2.0 else "linear"
        high_d = n_units >= 12
        cal_meth = "posterior" if (high_d or u_zeros > 0 or u_lt5 > 0) else "likelihood"
        holdout_p = max(1, n_periods // 5) if n_periods >= 5 else 0
        entry["panel"] = {
            "unit_column": unit_col["name"] if unit_col else None,
            "time_column": t_col["name"] if t_col else None,
            "value_column": val_col["name"],
            "n_units": n_units,
            "n_periods": n_periods,
            "expected_cells": expected_cells,
            "complete_panel_pct": complete_pct,
            "units_with_zero_counts": u_zeros,
            "units_with_lt5_events": u_lt5,
            "empirical_dispersion": disp,
            "suggested_family": fam,
            "suggested_scale": scale,
            "high_d_panel": high_d,
            "suggested_calibration_method": cal_meth,
            "candidate_holdout_periods": holdout_p,
        }
    return entry, key_hashes


def _compute_cross_table_joins(
    file_entries: list[dict],
    all_key_hashes: dict[str, dict[str, dict]],
) -> list[dict]:
    """Compare candidate key columns across pairs of tables using SHA-256 token hashes ONLY."""
    joins: list[dict] = []
    paths = [e["path"] for e in file_entries if e.get("status") == "ok" and e["path"] in all_key_hashes]
    for i in range(len(paths)):
        pa = paths[i]
        ka = all_key_hashes[pa]
        for j in range(i + 1, len(paths)):
            pb = paths[j]
            kb = all_key_hashes[pb]
            for ca, ha in ka.items():
                ea, cia = ha["exact"], ha["ci"]
                if not cia:
                    continue
                for cb, hb in kb.items():
                    eb, cib = hb["exact"], hb["ci"]
                    if not cib:
                        continue
                    same_name = ca.lower() == cb.lower()
                    inter_ci = len(cia & cib)
                    union_ci = len(cia | cib)
                    jac = (inter_ci / union_ci) if union_ci else 0.0
                    if not same_name and jac < 0.20:
                        continue
                    if same_name and inter_ci == 0 and not (_UNIT_COL_HINT_RE.search(ca) or len(cia) <= 250):
                        continue
                    inter_exact = len(ea & eb)
                    joins.append({
                        "left_file": pa,
                        "left_col": ca,
                        "right_file": pb,
                        "right_col": cb,
                        "left_n": len(cia),
                        "right_n": len(cib),
                        "matched_exact_n": inter_exact,
                        "matched_ci_n": inter_ci,
                        "left_only_n": len(cia - cib),
                        "right_only_n": len(cib - cia),
                        "case_mismatch_n": max(0, inter_ci - inter_exact),
                        "jaccard": round(jac, 4),
                    })
                    if len(joins) >= 40:
                        return joins
    return joins


def _build_warnings(file_entries: list[dict], joins: list[dict]) -> tuple[list[dict], list[dict]]:
    warnings: list[dict] = []
    trunc_alerts: list[dict] = []
    for e in file_entries:
        if e.get("status") != "ok":
            continue
        p = e["path"]
        if e.get("truncated_at_limit"):
            w = {
                "code": "truncated_at_page_limit",
                "severity": "HIGH",
                "file": p,
                "detail": f"acquired table has exactly {e['row_count']} rows (matches API page limit); filter or paginate to avoid silent truncation",
            }
            warnings.append(w)
            trunc_alerts.append({
                "file": p,
                "source_id": e.get("source_id"),
                "endpoint": e.get("endpoint"),
                "row_count": e["row_count"],
            })
        for c in e.get("columns") or ():
            cname = c["name"]
            if float(c.get("missing_pct") or 0.0) >= 20.0:
                warnings.append({
                    "code": "high_missingness",
                    "severity": "MEDIUM",
                    "file": p,
                    "column": cname,
                    "detail": f"{c['missing_pct']}% missing ({c['missing_n']}/{e['row_count']} rows)",
                })
            if c["type"] == "date" and int(c.get("missing_periods_n") or 0) > 0:
                warnings.append({
                    "code": "non_contiguous_periods",
                    "severity": "MEDIUM",
                    "file": p,
                    "column": cname,
                    "detail": f"{c['missing_periods_n']} missing period(s) between {c['min_period']} and {c['max_period']}",
                })
            if c["type"] == "number":
                if int(c.get("neg_n") or 0) > 0:
                    warnings.append({
                        "code": "negative_values",
                        "severity": "MEDIUM",
                        "file": p,
                        "column": cname,
                        "detail": f"{c['neg_n']} negative value(s) (min={c['min']})",
                    })
                if c.get("is_integer_like") and float(c.get("dispersion_ratio") or 0.0) >= 5.0:
                    warnings.append({
                        "code": "extreme_overdispersion",
                        "severity": "MEDIUM",
                        "file": p,
                        "column": cname,
                        "detail": f"var/mean={c['dispersion_ratio']} (>=5.0); use overdispersed/negative-binomial likelihood",
                    })
                if int(c.get("low_count_lt5_n") or 0) > 0:
                    warnings.append({
                        "code": "sparse_low_count_strata",
                        "severity": "MEDIUM",
                        "file": p,
                        "column": cname,
                        "detail": f"{c['low_count_lt5_n']} row(s) with integer count < 5; prefer regularised posterior over unregularised MLE",
                    })
                if float(c.get("span_orders_of_magnitude") or 0.0) >= 2.0:
                    warnings.append({
                        "code": "orders_of_magnitude_scale",
                        "severity": "INFO",
                        "file": p,
                        "column": cname,
                        "detail": f"positive values span {c['span_orders_of_magnitude']} orders of magnitude (min={c['min']}, max={c['max']})",
                    })
                if int(c.get("distinct_n") or 0) == 1 and int(c.get("non_empty") or 0) >= 2:
                    warnings.append({
                        "code": "zero_variance_column",
                        "severity": "INFO",
                        "file": p,
                        "column": cname,
                        "detail": f"constant value ({c['min']}) across all {c['non_empty']} non-empty rows",
                    })
    for j in joins:
        if j["matched_ci_n"] > 0 and (j["left_only_n"] > 0 or j["right_only_n"] > 0 or j["case_mismatch_n"] > 0):
            warnings.append({
                "code": "join_key_mismatch",
                "severity": "HIGH" if j["jaccard"] < 0.85 else "MEDIUM",
                "file": j["left_file"],
                "column": j["left_col"],
                "detail": (
                    f"join with {j['right_file']}.{j['right_col']}: {j['matched_ci_n']} matched, "
                    f"{j['left_only_n']} left-only, {j['right_only_n']} right-only, "
                    f"{j['case_mismatch_n']} case-mismatch (jaccard={j['jaccard']})"
                ),
            })
    return warnings[:80], trunc_alerts


def _profile_child_main() -> int:
    """Isolated worker entry point: reads job manifest JSON from stdin, writes strictly typed JSON to stdout."""
    try:
        job = json.loads(sys.stdin.read() or "{}")
    except ValueError as e:
        sys.stderr.write(f"invalid job JSON: {e}\n")
        return 2
    files_spec = job.get("files") if isinstance(job.get("files"), list) else []
    entries: list[dict] = []
    all_key_hashes: dict[str, dict[str, dict]] = {}
    for item in files_spec:
        if not isinstance(item, Mapping):
            continue
        ent, kh = _profile_one_table(item)
        entries.append(ent)
        if kh:
            all_key_hashes[ent["path"]] = kh
    joins = _compute_cross_table_joins(entries, all_key_hashes)
    warnings, trunc_alerts = _build_warnings(entries, joins)
    out = {
        "files": entries,
        "cross_table_joins": joins,
        "warnings": warnings,
        "truncation_alerts": trunc_alerts,
    }
    sys.stdout.write(json.dumps(out, sort_keys=True))
    return 0


def _collect_run_inputs(run_dir: str) -> tuple[list[dict], dict]:
    """Enumerate staged, acquired, and derived tabular inputs plus coded literature view metadata."""
    SIO = _sio()
    from agents import acquire as ACQ
    run_dir = os.path.abspath(run_dir)
    files: list[dict] = []
    seen_rel: set[str] = set()

    # 1. Acquire manifest + record (requested page limits & fetch-time truncated_hint)
    man = None
    try:
        man, _ = ACQ.read_manifest(run_dir)
    except ACQ.AcquireError:
        man = None
    req_limits_by_fid: dict[str, int] = {}
    trunc_hint_by_fid: dict[str, bool] = {}
    wanted_by_path: dict[str, list[str]] = {}
    try:
        raw_rec, _ = SIO.read_nofollow(run_dir, ACQ.RECORD_REL)
        rec_doc = json.loads(raw_rec.decode("utf-8"))
        for fid, frec in (rec_doc.get("fetches") or {}).items():
            if not isinstance(frec, Mapping):
                continue
            if frec.get("truncated_hint"):
                trunc_hint_by_fid[str(fid)] = True
            params = frec.get("params") if isinstance(frec.get("params"), Mapping) else {}
            for lk in ACQ.PAGE_LIMIT_KEYS:
                if lk in params and str(params[lk]).isdigit():
                    req_limits_by_fid[str(fid)] = int(params[lk])
                    break
    except (FileNotFoundError, OSError, ValueError, SIO.LinkRefused):
        pass

    if isinstance(man, Mapping):
        for rel, meta in sorted((man.get("files") or {}).items()):
            if not isinstance(meta, Mapping):
                continue
            ct = str(meta.get("content_type") or "").split(";")[0].strip().lower()
            if ct not in ACQ.TABULAR_TYPES:
                continue
            abs_p = os.path.join(run_dir, rel)
            if not os.path.isfile(abs_p) or os.path.islink(abs_p):
                continue
            fid = str(meta.get("request_digest") or meta.get("fetch_id") or "")
            base_fid = fid.split(":", 1)[0] if ":" in fid else fid
            files.append({
                "path": rel,
                "abs_path": os.path.realpath(abs_p),
                "origin": "acquired",
                "content_type": ct,
                "bytes": int(meta.get("bytes") or os.path.getsize(abs_p)),
                "source_id": meta.get("source_id"),
                "endpoint": meta.get("endpoint"),
                "requested_limit": req_limits_by_fid.get(fid) if fid in req_limits_by_fid else req_limits_by_fid.get(base_fid),
                "truncated_hint": bool(trunc_hint_by_fid.get(fid) or trunc_hint_by_fid.get(base_fid)),
            })
            wanted_by_path[rel] = list(meta.get("wanted") or [])
            seen_rel.add(rel)

    # 2. Staged repository inputs under data/inputs/ (excluding data/inputs/acquired/)
    inputs_dir = os.path.join(run_dir, "data", "inputs")
    if os.path.isdir(inputs_dir) and not os.path.islink(inputs_dir):
        for dp, dirs, fns in os.walk(inputs_dir):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(dp, d))
                             and not (dp == inputs_dir and d == "acquired"))
            for fn in sorted(fns):
                abs_p = os.path.join(dp, fn)
                if os.path.islink(abs_p) or not os.path.isfile(abs_p):
                    continue
                ext = os.path.splitext(fn)[1].lower()
                if ext not in (".csv", ".tsv", ".tab", ".json"):
                    continue
                rel = os.path.relpath(abs_p, run_dir).replace(os.sep, "/")
                if rel in seen_rel:
                    continue
                files.append({
                    "path": rel,
                    "abs_path": os.path.realpath(abs_p),
                    "origin": "staged",
                    "content_type": {".csv": "text/csv", ".tsv": "text/tab-separated-values",
                                     ".tab": "text/tab-separated-values", ".json": "application/json"}[ext],
                    "bytes": os.path.getsize(abs_p),
                })
                seen_rel.add(rel)

    # 3. Derived tabular files under data/derived/
    derived_dir = os.path.join(run_dir, "data", "derived")
    if os.path.isdir(derived_dir) and not os.path.islink(derived_dir):
        for dp, dirs, fns in os.walk(derived_dir):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(dp, d)))
            for fn in sorted(fns):
                abs_p = os.path.join(dp, fn)
                if os.path.islink(abs_p) or not os.path.isfile(abs_p):
                    continue
                ext = os.path.splitext(fn)[1].lower()
                if ext not in (".csv", ".tsv", ".tab", ".json"):
                    continue
                rel = os.path.relpath(abs_p, run_dir).replace(os.sep, "/")
                if rel in seen_rel:
                    continue
                files.append({
                    "path": rel,
                    "abs_path": os.path.realpath(abs_p),
                    "origin": "derived",
                    "content_type": {".csv": "text/csv", ".tsv": "text/tab-separated-values",
                                     ".tab": "text/tab-separated-values", ".json": "application/json"}[ext],
                    "bytes": os.path.getsize(abs_p),
                })
                seen_rel.add(rel)

    # 4. Coded literature/trial views index (reads only already-sanitized _views/*.schema.json; ZERO raw prose)
    lit_idx: dict = {
        "nct_ids": [],
        "pmids": [],
        "dois": [],
        "years": [],
        "studies_with_results": 0,
        "evidence_views": [],
    }
    try:
        v_files = sorted(SIO.listdir_nofollow(run_dir, ACQ.VIEWS_ROOT))
    except (FileNotFoundError, SIO.LinkRefused):
        v_files = []
    ncts: set[str] = set()
    pmids: set[str] = set()
    dois: set[str] = set()
    years: set[int] = set()
    for vf in v_files:
        if not vf.endswith(".schema.json"):
            continue
        try:
            vraw, _ = SIO.read_nofollow(run_dir, f"{ACQ.VIEWS_ROOT}/{vf}")
            vdoc = json.loads(vraw.decode("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError, SIO.LinkRefused):
            continue
        ts = vdoc.get("trial_summary") if isinstance(vdoc.get("trial_summary"), Mapping) else {}
        for x in (ts.get("nct_ids") or ()):
            if isinstance(x, str) and x:
                ncts.add(x)
        lit_idx["studies_with_results"] += int(ts.get("studies_with_results") or 0)
        li = vdoc.get("literature_index") if isinstance(vdoc.get("literature_index"), Mapping) else {}
        for x in (li.get("pmids") or ()):
            if isinstance(x, str) and x:
                pmids.add(x)
        for x in (li.get("dois") or ()):
            if isinstance(x, str) and x:
                dois.add(x)
        for y in (li.get("years") or ()):
            if isinstance(y, int) and not isinstance(y, bool):
                years.add(y)
    try:
        ev_files = sorted(SIO.listdir_nofollow(run_dir, ACQ.EVIDENCE_VIEWS_ROOT))
        lit_idx["evidence_views"] = [f"{ACQ.EVIDENCE_VIEWS_ROOT}/{fn}" for fn in ev_files if fn.endswith(".txt")]
    except (FileNotFoundError, SIO.LinkRefused):
        pass
    lit_idx["nct_ids"] = sorted(ncts)[:50]
    lit_idx["pmids"] = sorted(pmids)[:50]
    lit_idx["dois"] = sorted(dois)[:50]
    lit_idx["years"] = sorted(years)[:40]
    return files, {"literature_index": lit_idx, "wanted_by_path": wanted_by_path}


def profile_run(run_dir: str, *, unsandboxed: bool = False) -> dict:
    """Profile all tabular inputs in `run_dir` inside the narrow sandbox and write `data_forensics.json`."""
    SIO = _sio()
    import pipeline as _P
    run_dir = os.path.abspath(run_dir)
    t0 = time.monotonic()
    files, extra = _collect_run_inputs(run_dir)
    wanted_by_path = extra["wanted_by_path"]
    lit_idx = extra["literature_index"]

    # Fast input-fingerprint cache: skip spawning sandbox subprocess when no input file changed
    fp_items = []
    for f in files:
        try:
            st = os.stat(f["abs_path"])
            fp_items.append([f["path"], int(st.st_size), int(st.st_mtime_ns), f.get("requested_limit"), bool(f.get("truncated_hint"))])
        except OSError:
            fp_items.append([f["path"], f.get("bytes"), 0, f.get("requested_limit"), bool(f.get("truncated_hint"))])
    fp_payload = json.dumps({"files": fp_items, "lit": lit_idx, "wanted": wanted_by_path}, sort_keys=True)
    input_fp = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()
    try:
        prev_raw, _ = SIO.read_nofollow(run_dir, FORENSICS_FILE)
        prev_doc = json.loads(prev_raw.decode("utf-8"))
        if isinstance(prev_doc, dict) and prev_doc.get("input_fingerprint") == input_fp:
            return prev_doc
    except (FileNotFoundError, OSError, ValueError, SIO.LinkRefused):
        pass

    if not files:
        doc = {
            "producer": PRODUCER,
            "sandbox": "none",
            "input_fingerprint": input_fp,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "files": [],
            "cross_table_joins": [],
            "warnings": [],
            "truncation_alerts": [],
            "literature_index": lit_idx,
        }
        SIO.write_nofollow(run_dir, FORENSICS_FILE, json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"), atomic=True)
        return doc

    kind = None if unsandboxed else _P.sandbox_kind()
    self_path = os.path.realpath(__file__)
    job_files: list[dict] = []
    binds: list[str] = []
    for idx, f in enumerate(files):
        ext = os.path.splitext(f["path"])[1].lower() or ".dat"
        if kind:
            mount_p = f"/work/in_{idx:03d}{ext}"
            binds += ["--ro-bind", f["abs_path"], mount_p]
        else:
            mount_p = f["abs_path"]
        job_files.append({
            "path": f["path"],
            "mount_path": mount_p,
            "origin": f["origin"],
            "content_type": f["content_type"],
            "bytes": f["bytes"],
            **({"source_id": f["source_id"]} if f.get("source_id") else {}),
            **({"endpoint": f["endpoint"]} if f.get("endpoint") else {}),
            **({"requested_limit": f["requested_limit"]} if f.get("requested_limit") is not None else {}),
            **({"truncated_hint": True} if f.get("truncated_hint") else {}),
        })

    child = [sys.executable, "-I", self_path, "_profile_child"]
    env = _P._env("/work" if kind else tempfile.gettempdir())
    if kind:
        envargs = [a for k, v in env.items() for a in ("--setenv", k, v)]
        full_binds = ["--perms", "0755", "--tmpfs", "/work", "--ro-bind", self_path, self_path, *binds]
        cmd = _P._bwrap_narrow_cmd(kind, full_binds, envargs, "/work", child)
    else:
        cmd = child

    proc = subprocess.run(
        cmd,
        input=json.dumps({"files": job_files}).encode("utf-8"),
        capture_output=True,
        timeout=SANDBOX_TIMEOUT_S,
        env=None if kind else env,
        check=False,
    )
    if proc.returncode != 0:
        err_note = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[:240]
        raise RuntimeError(f"data_forensics worker failed (rc={proc.returncode}): {err_note}")
    parsed = json.loads(proc.stdout.decode("utf-8"))
    trunc_alerts = []
    for ta in (parsed.get("truncation_alerts") or ()):
        if isinstance(ta, Mapping):
            t_item = dict(ta)
            t_item["wanted"] = list(wanted_by_path.get(str(ta.get("file") or "")) or ["burden"])
            trunc_alerts.append(t_item)

    doc = {
        "producer": PRODUCER,
        "sandbox": kind or "subprocess_isolated",
        "input_fingerprint": input_fp,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "files": list(parsed.get("files") or []),
        "cross_table_joins": list(parsed.get("cross_table_joins") or []),
        "warnings": list(parsed.get("warnings") or []),
        "truncation_alerts": trunc_alerts,
        "literature_index": lit_idx,
    }
    SIO.write_nofollow(run_dir, FORENSICS_FILE, json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"), atomic=True)
    return doc


# --------------------------------------------------------------------------- self-test
def _self_test() -> int:
    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    SIO = _sio()
    from agents import acquire as ACQ

    with tempfile.TemporaryDirectory() as td:
        # DF6: empty run dir succeeds cleanly
        r_empty = os.path.join(td, "empty")
        os.makedirs(r_empty)
        d_empty = profile_run(r_empty)
        ok(d_empty["files"] == [] and d_empty["warnings"] == []
           and os.path.isfile(os.path.join(r_empty, FORENSICS_FILE)),
           "DF6 empty run dir writes valid empty data_forensics.json")

        # DF1, DF2, DF3, DF5: acquired + staged tables with 5000-row truncation, missing periods, overdispersion,
        # low counts, negative values, join mismatch, and canary prose that MUST NOT leak
        run1 = os.path.join(td, "run1")
        os.makedirs(run1)
        canary = "CANARY_PROSE_DO_NOT_LEAK_7741"
        # 5000-row acquired CSV (exact page limit!)
        rows_5k = ["unit_id,year,events,note"] + [
            f"U{i % 20},{2018 + (i % 5)},{(i * 17) % 1000},{canary}" for i in range(5000)
        ]
        acq_rel = f"{ACQ.ACQUIRED_ROOT}/svc_a/{'a' * 64}.csv"
        SIO.write_nofollow(run1, acq_rel, ("\n".join(rows_5k) + "\n").encode("utf-8"), atomic=True)
        # Staged CSV with missing years (2018, 2019, 2022 -> 2 missing), negative value, high missingness, case mismatch
        staged_rows = [
            "unit_id,year,count,aux",
            "U0,2018,2,",
            "U1,2019,120,",
            "u2,2022,-5,1.0",
            "U99,2022,300,",
        ]
        SIO.write_nofollow(run1, "data/inputs/staged_panel.csv", ("\n".join(staged_rows) + "\n").encode("utf-8"), atomic=True)
        # Manifest + coded literature view
        man = {
            "files": {
                acq_rel: {
                    "fetch_id": "a" * 64,
                    "sha256": "0" * 64,
                    "bytes": len("\n".join(rows_5k)),
                    "content_type": "text/csv",
                    "source_id": "svc_a",
                    "endpoint": "rows",
                    "wanted": ["burden"],
                }
            }
        }
        SIO.write_nofollow(run1, ACQ.MANIFEST_REL, json.dumps(man).encode("utf-8"), atomic=True)
        SIO.write_nofollow(run1, ACQ.RECORD_REL, json.dumps({
            "allowlist_version": 1, "allowlist_sha256": "0" * 64,
            "fetches": {"a" * 64: {"params": {"$limit": "5000"}, "truncated_hint": True}},
        }).encode("utf-8"), atomic=True)
        SIO.write_nofollow(run1, f"{ACQ.VIEWS_ROOT}/{'b' * 64}.schema.json", json.dumps({
            "trial_summary": {"nct_ids": ["NCT01234567"], "studies_with_results": 1},
            "literature_index": {"pmids": ["39001122"], "dois": ["10.1000/test"], "years": [2024]},
        }).encode("utf-8"), atomic=True)
        SIO.write_nofollow(run1, f"{ACQ.EVIDENCE_VIEWS_ROOT}/{'b' * 64}.txt", b"verbatim excerpt\n", atomic=True)

        t0 = time.monotonic()
        d1 = profile_run(run1)
        dt = time.monotonic() - t0
        raw_out, _ = SIO.read_nofollow(run1, FORENSICS_FILE)
        w_codes = {w["code"] for w in d1["warnings"]}
        ok(dt < 5.0 and {"truncated_at_page_limit", "high_missingness", "non_contiguous_periods",
                         "negative_values", "extreme_overdispersion", "sparse_low_count_strata"} <= w_codes
           and len(d1["truncation_alerts"]) == 1 and d1["truncation_alerts"][0]["wanted"] == ["burden"],
           f"DF1 detects 5000-row truncation, missing periods, negatives, overdispersion, low counts in {dt:.2f}s ({sorted(w_codes)})")
        ok("join_key_mismatch" in w_codes and any(j["case_mismatch_n"] >= 1 and j["right_only_n"] >= 1 for j in d1["cross_table_joins"]),
           f"DF2 detects cross-table unit-ID join mismatches & case differences ({d1['cross_table_joins']})")
        ok(canary.encode("utf-8") not in raw_out,
           "DF3 zero acquired cell prose leaks into data_forensics.json (S_ACQ_NOPROSE)")
        ok(d1["literature_index"]["nct_ids"] == ["NCT01234567"]
           and d1["literature_index"]["pmids"] == ["39001122"]
           and len(d1["literature_index"]["evidence_views"]) == 1,
           f"DF5 aggregates coded literature/trial view indexes ({d1['literature_index']})")

        # DF4: 37-unit x 6-period panel with sparse/overdispersed strata suggests high_d posterior + NB + holdout
        run2 = os.path.join(td, "run2")
        os.makedirs(run2)
        p37 = ["state_id,year,cases"] + [
            f"S{u:02d},{2019 + y},{0 if (u == 0 and y == 0) else (2 if u == 1 else (u + 1) * (y + 1) * 40)}"
            for u in range(37) for y in range(6)
        ]
        SIO.write_nofollow(run2, "data/derived/panel37.csv", ("\n".join(p37) + "\n").encode("utf-8"), atomic=True)
        d2 = profile_run(run2)
        pan = (d2["files"][0].get("panel") or {}) if d2["files"] else {}
        ok(pan.get("n_units") == 37 and pan.get("n_periods") == 6
           and pan.get("high_d_panel") is True and pan.get("suggested_family") == "negative_binomial"
           and pan.get("suggested_calibration_method") == "posterior"
           and pan.get("candidate_holdout_periods") == 1
           and pan.get("units_with_zero_counts") == 1 and pan.get("units_with_lt5_events") == 2,
           f"DF4 37-unit panel flags high_d_panel, NB, posterior, holdout, zeros & <5 strata ({pan})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_profile_child"]:
        sys.exit(_profile_child_main())
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    if len(sys.argv) == 2:
        doc = profile_run(sys.argv[1])
        print(json.dumps({"files": len(doc["files"]), "warnings": len(doc["warnings"]),
                          "truncation_alerts": len(doc["truncation_alerts"])}, indent=2))
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
