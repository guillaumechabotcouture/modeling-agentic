"""Data inventory, stream accounting, benchmark replay, and generic data-audit extractors."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from v3._dashboard.common import (
    _HOLDOUT_DATA_FILE_RE,
    _SPLIT_COL_NAMES,
    _confine_regular_file,
    _contains_holdout_disclosure,
    _first_not_none,
    _is_allowed_preholdout_split,
    _is_holdout_fit_split,
    _is_sealed_forbidden_key,
    _mask_secrets,
    _read_bounded_bytes,
    _round_sig,
    _safe_http_url,
    _safe_json,
    _safe_yaml,
    _scrub_sealed_json_tree,
    _to_float,
)

def _normalize_stream_role(raw_role: str) -> str:
    rl = str(raw_role or "").strip().upper()
    if not rl:
        return "UNMAPPED"
    # Evaluate explicit exclusions / negations BEFORE positive keywords (e.g. "NOT USED IN LIKELIHOOD").
    if any(
        tok in rl
        for tok in (
            "NOT USED",
            "UNUSED",
            "EXCLUD",
            "OMITTED",
            "DROP",
            "STAGE 2B",
            "STAGE-2B",
            "STAGE2B",
            "NOT FITTED",
            "UNFITTED",
            "ARCHIVE ONLY",
        )
    ):
        return "NOT USED"
    if "LIKELIHOOD" in rl or "FITTED" in rl:
        return "LIKELIHOOD"
    if "FORCING" in rl:
        return "FORCING"
    if "ANCHOR" in rl or "STAGE-1" in rl or "STAGE 1" in rl or "PRIOR" in rl:
        return "STAGE-1 ANCHOR"
    if "BENCHMARK" in rl or "HELD" in rl:
        return "BENCHMARK"
    if "DERIVED" in rl or "CHECK" in rl:
        return "DERIVED CHECK"
    return rl[:22]


def _extract_stream_accounting(cal: dict[str, Any], *, allow_holdout: bool = False) -> list[dict[str, str]]:
    """Extract normalized, secret-scrubbed, holdout-seal-safe stream_accounting entries from calibration.json."""
    raw = cal.get("stream_accounting")
    entries: list[dict[str, str]] = []

    def _emit(st_raw: str, role_raw: str, treat_raw: str) -> None:
        st_s = str(st_raw or "").strip()
        if not st_s:
            return
        rl_s = str(role_raw or "").strip()
        tr_s = str(treat_raw or "").strip()
        if not allow_holdout:
            if (
                _HOLDOUT_DATA_FILE_RE.search(st_s)
                or _contains_holdout_disclosure(st_s)
                or _contains_holdout_disclosure(rl_s)
                or _contains_holdout_disclosure(tr_s)
            ):
                return
        role_norm = _normalize_stream_role(rl_s or tr_s)
        entries.append({
            "stream": _mask_secrets(st_s)[:200],
            "role_raw": _mask_secrets(rl_s)[:60],
            "role": role_norm,
            "treatment": _mask_secrets(tr_s)[:320],
        })

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                _emit(
                    str(item.get("stream") or item.get("file") or item.get("name") or ""),
                    str(item.get("role") or item.get("status") or ""),
                    str(item.get("treatment") or item.get("note") or item.get("reason") or ""),
                )
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                _emit(
                    str(k),
                    str(v.get("role") or v.get("status") or ""),
                    str(v.get("treatment") or v.get("note") or v.get("reason") or ""),
                )
            elif isinstance(v, str):
                _emit(str(k), "", v)
    return entries


def _match_file_to_accounting(filename: str, accounting: list[dict[str, str]]) -> tuple[str, str]:
    """Match a manifest filename against calibration.json stream_accounting entries (exact token -> glob -> stem)."""
    fn_l = filename.lower()
    stem_l = Path(filename).stem.lower()
    # 1. Exact filename token match (avoids e.g. cases.csv matching subnational_cases.csv)
    for ent in accounting:
        tokens = [t.strip("`\"'()[]{}") for t in re.split(r"[\s,;/+]+", ent["stream"].lower()) if t]
        if fn_l in tokens:
            return ent["role"], ent["treatment"]
    # 2. Prefix wildcard match (e.g., surv_region_*)
    for ent in accounting:
        for pat in re.findall(r"([a-z0-9_]+)\*", ent["stream"].lower()):
            if len(pat) >= 4 and fn_l.startswith(pat):
                return ent["role"], ent["treatment"]
    # 3. Exact stem token match
    for ent in accounting:
        tokens = [Path(t.strip("`\"'()[]{}")).stem for t in re.split(r"[\s,;/+]+", ent["stream"].lower()) if t]
        if len(stem_l) >= 6 and stem_l in tokens:
            return ent["role"], ent["treatment"]
    return "UNMAPPED", ""


def _build_csv_plot_sample(
    path: Path,
    *,
    allow_holdout: bool,
    max_rows: int = 100,
    max_cols: int = 8,
) -> dict[str, Any] | None:
    """Build a compact columnar sample of a regular CSV for inline Data View empirical plotting."""
    try:
        if path.stat().st_size > 8 * 1024 * 1024:
            return None
        with path.open(encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh)
            hdr = [str(c).strip() for c in next(rd, [])]
            if not hdr:
                return None
            split_idx = next((i for i, h in enumerate(hdr) if h.lower() in _SPLIT_COL_NAMES), None)
            all_rows: list[list[str]] = []
            for idx_r, row in enumerate(rd):
                if idx_r >= 4000:
                    break
                if not allow_holdout and split_idx is not None:
                    sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                    if not _is_allowed_preholdout_split(sp_val):
                        continue
                all_rows.append(row)
    except (OSError, csv.Error):
        return None
    if not all_rows:
        return None

    # Thin evenly to at most max_rows
    n_tot = len(all_rows)
    if n_tot > max_rows:
        step = float(n_tot - 1) / float(max_rows - 1)
        sampled = [all_rows[int(round(i * step))] for i in range(max_rows)]
    else:
        sampled = all_rows

    # Classify columns (numeric vs text) and pick up to max_cols informative columns
    ncols = min(len(hdr), max_cols)
    cols = hdr[:ncols]
    num_cols: list[str] = []
    cat_cols: list[str] = []
    col_vals: dict[str, list[Any]] = {}
    for j, cname in enumerate(cols):
        raw_c = [str(r[j]).strip() if j < len(r) else "" for r in sampled]
        parsed_nums = [_to_float(v) for v in raw_c]
        n_nonempty = sum(1 for v in raw_c if v != "")
        n_num = sum(1 for v in parsed_nums if v is not None)
        if n_nonempty > 0 and n_num >= max(1, int(0.75 * n_nonempty)):
            num_cols.append(cname)
            col_vals[cname] = [_round_sig(v, 6) for v in parsed_nums]
        else:
            cat_cols.append(cname)
            col_vals[cname] = [_mask_secrets(v)[:36] for v in raw_c]
    if not num_cols:
        return None
    return {
        "n_sampled": len(sampled),
        "n_total": n_tot,
        "columns": cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "values": col_vals,
    }


def _extract_data_inventory(app_dir: Path, *, allow_holdout: bool, cal: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract gathered/extracted file catalog with source links, stream accounting roles, CSV schemas/plots, and forensics."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    raw_files = [f for f in (man.get("files") or man.get("datasets") or []) if isinstance(f, dict)]
    accounting = _extract_stream_accounting(cal or {}, allow_holdout=allow_holdout)
    role_counts: dict[str, int] = defaultdict(int)
    items: list[dict[str, Any]] = []
    plot_budget_files = 0
    max_plot_files = 18

    for f in raw_files:
        fn = str(f.get("filename") or "").strip()
        if not fn:
            continue
        fn_norm = fn.replace("\\", "/")
        p = _confine_regular_file(data_dir, fn_norm)
        ext = Path(fn_norm).suffix.lower().lstrip(".") or "file"
        size_kb: float | None = None
        rel_resolved = fn_norm
        if p is not None:
            try:
                size_kb = round(p.stat().st_size / 1024.0, 1)
                rel_resolved = p.resolve().relative_to(data_dir.resolve()).as_posix()
            except (OSError, ValueError):
                p = None
        model_role, model_treatment = _match_file_to_accounting(fn, accounting)
        role_counts[model_role] += 1

        # Holdout safety: when sealed, NEVER read arbitrary unblinded CSV rows (e.g., surveillance_subnational.csv);
        # classify against BOTH normalized manifest filename and confined POSIX relative path so backslash tricks
        # like `holdout\obs_train.csv` can never bypass sealed filtering.
        is_explicit_train_csv = (
            ext == "csv"
            and rel_resolved.lower().endswith("_train.csv")
            and not _HOLDOUT_DATA_FILE_RE.search(fn_norm)
            and not _HOLDOUT_DATA_FILE_RE.search(rel_resolved)
        )
        can_preview_csv = (ext == "csv" and p is not None) and (allow_holdout or is_explicit_train_csv)

        n_rows: int | None = None
        cols: list[str] = []
        preview_rows: list[list[str]] = []
        plot_data: dict[str, Any] | None = None
        if ext == "csv" and p is not None:
            try:
                with p.open(encoding="utf-8", errors="replace") as fh:
                    rd = csv.reader(fh)
                    hdr = next(rd, [])
                    # Locate split column across the COMPLETE header before slicing displayed column chips
                    full_hdr = [str(c).strip() for c in hdr]
                    cols = full_hdr[:14]
                    split_idx = next((i for i, h in enumerate(full_hdr) if h.lower() in _SPLIT_COL_NAMES), None)
                    cnt = 0
                    for row in rd:
                        if not allow_holdout and split_idx is not None:
                            sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                            if not _is_allowed_preholdout_split(sp_val):
                                continue
                        cnt += 1
                        if can_preview_csv and len(preview_rows) < 8:
                            preview_rows.append([_mask_secrets(str(c))[:48] for c in row[:10]])
                    n_rows = cnt
            except Exception:
                pass
            if can_preview_csv and plot_budget_files < max_plot_files and (n_rows or 0) >= 2:
                plot_data = _build_csv_plot_sample(p, allow_holdout=allow_holdout)
                if plot_data is not None:
                    plot_budget_files += 1

        src_url = _safe_http_url(f.get("source_url") or f.get("url"))
        items.append({
            "filename": fn,
            "ext": ext,
            "source": _mask_secrets(str(f.get("source") or "")),
            "url": src_url,
            "description": _mask_secrets(str(f.get("description") or ""))[:240],
            "sha256": str(f.get("sha256") or "")[:12],
            "size_kb": size_kb,
            "n_rows": n_rows,
            "cols": cols,
            "preview_rows": preview_rows,
            "plot_data": plot_data,
            "model_role": model_role,
            "model_treatment": model_treatment,
            "from_wayback": bool(f.get("from_wayback")),
            "cache_tier": str(f.get("cache_tier") or ""),
        })

    # Extract decision_contract.yaml claim -> data_files provenance if present
    claim_map: list[dict[str, Any]] = []
    dc_p = _confine_regular_file(app_dir, "decision_contract.yaml")
    if dc_p is not None:
        try:
            import yaml as _yaml
            dc = _yaml.safe_load(dc_p.read_text(encoding="utf-8", errors="replace")) or {}
            if isinstance(dc, dict):
                ce = dc.get("claim_evidence") if isinstance(dc.get("claim_evidence"), dict) else {}
                pc = dc.get("primary_claims") if isinstance(dc.get("primary_claims"), dict) else {}
                for cid, meta in ce.items():
                    if isinstance(meta, dict):
                        claim_map.append({
                            "claim_id": str(cid),
                            "claim_type": str(meta.get("claim_type") or ""),
                            "statement": _mask_secrets(str(pc.get(cid) or meta.get("statement") or ""))[:220],
                            "data_files": [str(x) for x in (meta.get("data_files") or [])],
                            "bib_refs": [str(x) for x in (meta.get("bib_refs") or [])],
                            "source": _mask_secrets(str(meta.get("source") or ""))[:160],
                        })
        except Exception:
            pass

    forensics_md = ""
    if allow_holdout:
        f_p = _confine_regular_file(data_dir, "data_forensics.md")
        if f_p is not None:
            try:
                raw_for, _, _ = _read_bounded_bytes(f_p, 18000)
                forensics_md = _mask_secrets(raw_for.decode("utf-8", errors="replace"))
            except OSError:
                forensics_md = ""

    return {
        "files": items,
        "claim_map": claim_map,
        "stream_accounting": accounting,
        "role_summary": dict(role_counts),
        "forensics_md": forensics_md,
        "sealed_redacted": not allow_holdout,
    }


def _extract_benchmarks(
    cal: dict[str, Any],
    *,
    series_map: dict[str, Any] | None = None,
    allow_holdout: bool = True,
) -> list[dict[str, Any]]:
    """Parse benchmark_replay, Stage-1 micro anchors, and cross-hypothesis pivotal checks."""
    raw_br = cal.get("benchmark_replay")
    h1_list: list[dict[str, Any]] = []
    h2_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_br, list):
        h1_list = [b for b in raw_br if isinstance(b, dict)]
    elif isinstance(raw_br, dict):
        safe_br = {
            k: v
            for k, v in raw_br.items()
            if allow_holdout or not _is_sealed_forbidden_key(k)
        }
        low_map = {str(k).lower(): v for k, v in safe_br.items()}
        raw_h1 = low_map.get("h1")
        raw_h2 = low_map.get("h2")
        if isinstance(raw_h1, list):
            h1_list = [b for b in raw_h1 if isinstance(b, dict)]
        elif not h1_list:
            for v in safe_br.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    h1_list = [b for b in v if isinstance(b, dict)]
                    break
        if isinstance(raw_h2, list):
            for b in raw_h2:
                if isinstance(b, dict):
                    key = str(b.get("benchmark_id") or b.get("name") or b.get("label") or "")
                    if key:
                        h2_map[key] = b

    def _pass_flag(d: dict[str, Any]) -> bool | None:
        v = _first_not_none(d.get("pass"), d.get("passed"))
        return bool(v) if isinstance(v, bool) else None

    out: list[dict[str, Any]] = []
    for b in h1_list:
        bid = str(b.get("benchmark_id") or b.get("name") or b.get("label") or "")
        b2 = h2_map.get(bid, {})
        role = str(b.get("role") or "")
        prov = str(b.get("provenance") or b.get("geography") or "").strip()
        out.append({
            "id": bid,
            "label": str(b.get("label") or b.get("name") or bid),
            "role": role,
            "provenance": prov or ("External / held-out" if role == "held_out" else "Unspecified"),
            "observed": _to_float(_first_not_none(b.get("observed"), b.get("target"))),
            "obs_low": _to_float(b.get("obs_low")),
            "obs_high": _to_float(b.get("obs_high")),
            "h1_modeled": _to_float(_first_not_none(b.get("modeled"), b.get("engine"))),
            "h1_pass": _pass_flag(b),
            "h2_modeled": _to_float(_first_not_none(b2.get("modeled"), b2.get("engine"))),
            "h2_pass": _pass_flag(b2),
        })

    # Also surface Stage-1 micro-calibration anchors when benchmark_replay is empty
    s1 = cal.get("stage1_micro_calibration")
    if not out and isinstance(s1, dict):
        for pname, meta in s1.items():
            if not isinstance(meta, dict):
                continue
            s1_mu = _to_float(_first_not_none(meta.get("stage1_mean"), meta.get("mean")))
            s1_sd = _to_float(_first_not_none(meta.get("stage1_sd"), meta.get("sd")))
            arms = meta.get("arms") if isinstance(meta.get("arms"), list) else []
            if s1_mu is None:
                continue
            out.append({
                "id": f"stage1_{pname}",
                "label": f"Stage-1 micro anchor: {pname}" + (f" ({len(arms)} trial arms)" if arms else ""),
                "role": "stage1_anchor",
                "provenance": ", ".join(str(a)[:48] for a in arms[:2]) or "Stage-1 micro-calibration",
                "observed": s1_mu,
                "obs_low": (s1_mu - 1.96 * s1_sd) if s1_sd is not None else None,
                "obs_high": (s1_mu + 1.96 * s1_sd) if s1_sd is not None else None,
                "h1_modeled": None,
                "h1_pass": None,
                "h2_modeled": None,
                "h2_pass": None,
            })

    # Include hypothesis-level pivotal target series from calibration_fit.csv when present
    if series_map:
        seen_ids = {b["id"] for b in out}
        for sid, ser in sorted(series_map.items()):
            if str(ser.get("split") or "").lower() != "pivotal_target":
                continue
            pts = ser.get("points") or []
            if not pts:
                continue
            multi_p = len(pts) > 1
            for pt_idx, pt in enumerate(pts):
                per = str(pt.get("period") or pt_idx)
                bid = (
                    f"pivotal_{ser.get('metric')}_{ser.get('stratum')}_{per}"
                    if multi_p
                    else f"pivotal_{ser.get('metric')}_{ser.get('stratum')}"
                )
                if bid in seen_ids:
                    continue
                seen_ids.add(bid)
                out.append({
                    "id": bid,
                    "label": f"{ser.get('metric')} [{ser.get('stratum')}] ({pt.get('period')})",
                    "role": "pivotal_target",
                    "provenance": "Target-geography pivotal check",
                    "observed": pt.get("obs"),
                    "obs_low": None,
                    "obs_high": None,
                    "stacked_modeled": pt.get("stacked"),
                    "h1_modeled": pt.get("h1"),
                    "h1_pass": None,
                    "h2_modeled": pt.get("h2"),
                    "h2_pass": None,
                })
    return out



def _build_generic_data_audit(app_dir: Path, cal: dict[str, Any], fit_summary: list[dict[str, Any]], benchmarks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Domain-agnostic inventory of collected manifest files alongside observed fitted-stream & benchmark counts."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    files = [f for f in (man.get("files") or man.get("datasets") or []) if isinstance(f, dict)]
    if not files:
        return [], 0

    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in files:
        fn = str(f.get("filename") or "").lower()
        src = str(f.get("source") or "").lower()
        desc = str(f.get("description") or "").lower()
        if fn.endswith(".csv"):
            if any(k in fn + " " + desc for k in ("sero", "age", "subgroup", "survey")):
                by_kind["Subgroup / serology / survey CSVs"].append(f)
            elif any(k in fn + " " + desc for k in ("subnational", "admin1", "adm1", "adm2", "province", "district", "region")):
                by_kind["Subnational tabular CSVs"].append(f)
            elif any(k in fn + " " + desc for k in ("weekly", "monthly", "snapshot", "this_week")):
                by_kind["Sub-annual / weekly / monthly CSVs"].append(f)
            else:
                by_kind["Surveillance, coverage & auxiliary CSVs"].append(f)
        elif fn.endswith(".pdf"):
            if any(k in fn + " " + src + " " + desc for k in ("budget", "price", "cost", "expenditure", "investment")):
                by_kind["Economic / budget / price PDFs"].append(f)
            else:
                by_kind["Institutional / advisory / bulletin PDFs"].append(f)
        elif fn.endswith(".xml"):
            by_kind["Scholarly full-text XML articles"].append(f)
        else:
            by_kind["API JSON & extracted text archives"].append(f)

    n_train_streams = sum(1 for r in fit_summary if r["split"].startswith("train"))
    n_non_agg_strata = len({r["stratum"] for r in fit_summary if r["split"].startswith("train") and r["stratum"].lower() not in ("all", "national", "total")})
    n_bm = sum(1 for b in benchmarks if b.get("role") not in ("pivotal_target", "stage1_anchor"))

    audit: list[dict[str, Any]] = []
    for cat in (
        "Subnational tabular CSVs",
        "Sub-annual / weekly / monthly CSVs",
        "Subgroup / serology / survey CSVs",
        "Surveillance, coverage & auxiliary CSVs",
        "Institutional / advisory / bulletin PDFs",
        "Scholarly full-text XML articles",
        "Economic / budget / price PDFs",
        "API JSON & extracted text archives",
    ):
        lst = by_kind.get(cat, [])
        sample = ", ".join(str(x.get("filename") or "") for x in lst[:3])
        if cat == "Institutional / advisory / bulletin PDFs" and not lst:
            status, note = "NONE_COLLECTED", "0 institutional/advisory/bulletin PDFs recorded in manifest."
        elif cat == "Subnational tabular CSVs":
            status = "COLLECTED" if lst else "NONE_COLLECTED"
            note = f"{len(lst)} file(s) collected; {n_non_agg_strata} non-aggregate strata in calibration_fit*.csv (verify explicit stream mapping). Sample: {sample}" if lst else "0 subnational CSVs in manifest."
        elif cat == "Subgroup / serology / survey CSVs":
            status = "COLLECTED" if lst else "NONE_COLLECTED"
            note = f"{len(lst)} file(s) collected; {n_bm} benchmark replays logged (verify likelihood vs benchmark role). Sample: {sample}" if lst else "0 subgroup/serology CSVs in manifest."
        elif not lst:
            continue
        else:
            status = "COLLECTED"
            extra = f" ({n_train_streams} train streams in calibration_fit*.csv)" if cat.startswith("Surveillance") else ""
            note = f"Sample: {sample}" + (f" (+{len(lst) - 3} more)" if len(lst) > 3 else "") + extra
        audit.append({"category": cat, "n_files": len(lst), "status": status, "detail": note})
    return audit, len(files)

