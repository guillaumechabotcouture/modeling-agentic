"""Separate native-cadence diagnostic time-series writer & holdout-safe loader (#543)."""
from __future__ import annotations

import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3._contract_utils import (
    HOLDOUT_PATH_RE as _HOLDOUT_PATH_RE,
    atomic_write_text as _atomic_write_text,
    confine_regular_file as _confine_file,
    is_allowed_preholdout_split as _is_allowed_preholdout_split,
    to_float_opt as _to_float_opt,
)
from v3.lib._fit.calendar import parse_calendar_bounds
from v3.lib._fit.wape import (
    _lookup_stream_meta,
    load_stream_metadata,
    normalize_model_tag,
    redact_stream_metadata_for_sealed,
)

# ---------------------------------------------------------------------------
# Issue #543: Separate diagnostic time-series writer & holdout-safe loader
# ---------------------------------------------------------------------------

DIAGNOSTIC_TS_COLUMNS = (
    "stream_id", "split", "metric", "stratum", "period", "date_start", "date_end",
    "cadence", "geography", "observed", "is_missing", "missing_reason",
    "modeled", "ci_low", "ci_high", "ci50_low", "ci50_high", "model",
    "entered_objective", "objective_target", "units", "obs_id",
)


def write_diagnostic_timeseries(
    out_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    stream_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Atomically write `output/calibration_diagnostics_timeseries.csv` (preserving missing gaps vs zeros)."""
    p = Path(out_path)
    extra_cols: list[str] = []
    seen = set(DIAGNOSTIC_TS_COLUMNS)
    for r in rows:
        for k in r:
            ks = str(k)
            if ks not in seen:
                seen.add(ks)
                extra_cols.append(ks)
    cols = [*DIAGNOSTIC_TS_COLUMNS, *sorted(extra_cols)]
    lines: list[str] = []
    import io
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    wr.writeheader()
    for r in rows:
        out_r: dict[str, Any] = {}
        for c in cols:
            v = r.get(c)
            if v is None:
                out_r[c] = ""
            elif isinstance(v, bool):
                out_r[c] = "true" if v else "false"
            else:
                out_r[c] = v
        wr.writerow(out_r)
    write_fn = getattr(sys.modules.get("v3.lib.fit_contract"), "_atomic_write_text", _atomic_write_text)
    write_fn(p, buf.getvalue())
    if stream_metadata is not None:
        write_fn(p.parent / "stream_metadata.json", json.dumps({"schema": 1, "streams": dict(stream_metadata)}, indent=2))
    return p



def load_diagnostic_timeseries(
    app_dir: Path,
    *,
    allow_holdout: bool,
    cal_doc: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load `output/calibration_diagnostics_timeseries.csv` cleanly without altering scored fit counts (#543)."""
    out_dir = app_dir / "output"
    load_meta_fn = getattr(sys.modules.get("v3.lib.fit_contract"), "load_stream_metadata", load_stream_metadata)
    raw_stream_meta = load_meta_fn(app_dir, cal_doc)
    stream_meta = redact_stream_metadata_for_sealed(raw_stream_meta, allow_holdout=allow_holdout)
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}, [], stream_meta

    diag_files: list[Path] = []
    for cand_name in ("calibration_diagnostics_timeseries.csv", "diagnostic_timeseries.csv"):
        fp = _confine_file(out_dir, cand_name)
        if fp is not None:
            diag_files.append(fp)
    for extra in sorted(out_dir.glob("calibration_diagnostics_*.csv")):
        if not allow_holdout and _HOLDOUT_PATH_RE.search(extra.name):
            continue
        fp = _confine_file(out_dir, extra.name)
        if fp is not None and fp not in diag_files:
            diag_files.append(fp)

    grouped: dict[tuple[str, str, str, str], dict[tuple[str, str, str, str], dict[str, Any]]] = defaultdict(dict)
    meta_by_sid: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for fp in diag_files:
        try:
            with fp.open(encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    continue
                for row in reader:
                    split = str(row.get("split") or "").strip()
                    if not allow_holdout:
                        if not _is_allowed_preholdout_split(split):
                            continue
                    elif not split:
                        split = "unspecified"
                    explicit_sid = str(row.get("stream_id") or "").strip()
                    metric = str(row.get("metric") or explicit_sid or "diagnostic").strip()
                    stratum = str(row.get("stratum") or row.get("geography") or "all").strip()
                    period = str(row.get("period") or row.get("date_start") or "").strip()
                    if not period:
                        continue
                    d_start = str(row.get("date_start") or "").strip()
                    d_end = str(row.get("date_end") or "").strip()
                    cad = str(row.get("cadence") or "").strip()
                    geo = str(row.get("geography") or stratum).strip()
                    # Keep distinct geographies / explicit stream_ids separate so North & South never merge!
                    eff_stratum = (
                        f"{stratum} ({geo})"
                        if (geo and stratum and geo.lower() != stratum.lower() and geo.lower() not in stratum.lower())
                        else (stratum or geo or "all")
                    )
                    stream_disc = explicit_sid if (explicit_sid and explicit_sid.lower() not in (metric.lower(), f"{split}|{metric}|{stratum}".lower())) else ""
                    cal_b = parse_calendar_bounds(period, date_start=d_start or None, date_end=d_end or None, cadence=cad or None)

                    raw_obs = row.get("observed")
                    raw_miss = str(row.get("is_missing") or "").strip().lower()
                    explicit_miss = raw_miss in ("true", "1", "yes")
                    if explicit_miss:
                        obs = None
                        is_missing = True
                    else:
                        obs = _to_float_opt(raw_obs)
                        is_missing = (obs is None)

                    mod = _to_float_opt(row.get("modeled") if row.get("modeled") not in (None, "") else row.get("predicted"))
                    lo = _to_float_opt(row.get("ci_low"))
                    hi = _to_float_opt(row.get("ci_high"))
                    lo50 = _to_float_opt(row.get("ci50_low"))
                    hi50 = _to_float_opt(row.get("ci50_high"))
                    mtag = normalize_model_tag(row.get("model") or row.get("hypothesis"))
                    obs_id = str(row.get("obs_id") or "").strip()
                    miss_reason = str(row.get("missing_reason") or "").strip()

                    gkey = (split, metric, eff_stratum, stream_disc)
                    pkey = (period, d_start, d_end, obs_id)
                    is_primary_m = (mtag == "stacked")
                    rec = grouped[gkey].get(pkey)
                    if rec is None:
                        rec = {
                            "period": period,
                            "obs": obs,
                            "is_missing": is_missing,
                            "_explicit_missing": bool(explicit_miss),
                            "_has_primary": is_primary_m,
                            **({"missing_reason": miss_reason} if miss_reason else {}),
                            **({"obs_id": obs_id} if obs_id else {}),
                            "date_start": cal_b["date_start"],
                            "date_end": cal_b["date_end"],
                            "t_start": cal_b["t_start"],
                            "t_end": cal_b["t_end"],
                            "t_mid": cal_b["t_mid"],
                            "span_years": cal_b["span_years"],
                            "is_calendar": cal_b["is_calendar"],
                        }
                        grouped[gkey][pkey] = rec
                    else:
                        if explicit_miss:
                            rec["obs"] = None
                            rec["is_missing"] = True
                            rec["_explicit_missing"] = True
                            if miss_reason:
                                rec["missing_reason"] = miss_reason
                        elif obs is not None and not rec.get("_explicit_missing"):
                            if rec["obs"] is None or (is_primary_m and not rec.get("_has_primary")):
                                rec["obs"] = obs
                                rec["is_missing"] = False
                        if is_primary_m:
                            rec["_has_primary"] = True
                    if mtag == "stacked":
                        if mod is not None:
                            rec["stacked"] = mod
                        if lo is not None and hi is not None:
                            rec["ci_low"], rec["ci_high"] = min(lo, hi), max(lo, hi)
                        if lo50 is not None and hi50 is not None:
                            rec["ci50_low"], rec["ci50_high"] = min(lo50, hi50), max(lo50, hi50)
                    else:
                        if mtag in ("h1", "h2", "h3"):
                            if mod is not None:
                                rec[mtag] = mod
                            if lo is not None and hi is not None:
                                rec[f"{mtag}_ci_low"], rec[f"{mtag}_ci_high"] = min(lo, hi), max(lo, hi)
                        rec.setdefault("hypotheses", {})[mtag] = {
                            "modeled": mod,
                            **({"ci_low": min(lo, hi), "ci_high": max(lo, hi)} if (lo is not None and hi is not None) else {}),
                        }
                    # Also support inline h1/h2 columns when present on stacked row
                    for hk in ("h1", "h2", "h3"):
                        hv = _to_float_opt(row.get(hk))
                        if hv is not None:
                            rec[hk] = hv
                            hlo = _to_float_opt(row.get(f"{hk}_ci_low"))
                            hhi = _to_float_opt(row.get(f"{hk}_ci_high"))
                            if hlo is not None and hhi is not None:
                                rec[f"{hk}_ci_low"], rec[f"{hk}_ci_high"] = min(hlo, hhi), max(hlo, hhi)
                                rec.setdefault("hypotheses", {})[hk] = {"modeled": hv, "ci_low": min(hlo, hhi), "ci_high": max(hlo, hhi)}

                    sm_row = meta_by_sid.setdefault(gkey, {})
                    if not sm_row.get("cadence") and cal_b.get("cadence"):
                        sm_row["cadence"] = cal_b["cadence"]
                    if not sm_row.get("geography") and geo:
                        sm_row["geography"] = geo
                    if not sm_row.get("raw_stratum") and stratum:
                        sm_row["raw_stratum"] = stratum
                    if not sm_row.get("stream_id") and explicit_sid:
                        sm_row["stream_id"] = explicit_sid
                    if not sm_row.get("objective_target") and row.get("objective_target"):
                        sm_row["objective_target"] = str(row.get("objective_target")).strip()
                    if "entered_objective" not in sm_row and str(row.get("entered_objective") or "").strip():
                        sm_row["entered_objective"] = str(row.get("entered_objective")).strip().lower() in ("true", "1", "yes")
                    if not sm_row.get("units") and row.get("units"):
                        sm_row["units"] = str(row.get("units")).strip()
        except (OSError, csv.Error):
            continue

    diag_series: dict[str, Any] = {}
    diag_summary: list[dict[str, Any]] = []
    for gkey, pmap in sorted(grouped.items()):
        split, metric, stratum, stream_disc = gkey
        pts = sorted(
            pmap.values(),
            key=lambda r: (0 if r.get("t_mid") is not None else 1, float(r["t_mid"]) if r.get("t_mid") is not None else 0.0, str(r.get("period") or "")),
        )
        sid = f"diag|{split}|{metric}|{stratum}" + (f"|{stream_disc}" if stream_disc else "")
        n_observed = sum(1 for r in pts if r.get("obs") is not None and not r.get("is_missing"))
        n_missing = sum(1 for r in pts if r.get("is_missing") or r.get("obs") is None)
        n_zeros = sum(1 for r in pts if r.get("obs") == 0.0 and not r.get("is_missing"))
        sm_loc = meta_by_sid.get(gkey, {})
        sm_ext = (
            _lookup_stream_meta(stream_meta, split=split, metric=stream_disc or metric, stratum=sm_loc.get("raw_stratum") or stratum)
            or _lookup_stream_meta(stream_meta, split=split, metric=metric, stratum=stratum)
        )
        entered_obj = sm_ext.get("entered_objective") if "entered_objective" in sm_ext else sm_loc.get("entered_objective", False)
        obj_target = str(sm_ext.get("likelihood_target") or sm_loc.get("objective_target") or ("diagnostic_only" if not entered_obj else "fitted_target"))
        src_cad = str(sm_ext.get("source_cadence") or sm_loc.get("cadence") or "unspecified")
        exp_res = str(sm_ext.get("exported_resolution") or sm_loc.get("cadence") or "unspecified")
        agg_note = str(sm_ext.get("aggregation_note") or sm_ext.get("transformations") or "")
        date_starts = [r["date_start"] for r in pts if r.get("date_start")]
        date_ends = [r["date_end"] for r in pts if r.get("date_end")]
        obs_window = f"{min(date_starts)} to {max(date_ends)}" if (date_starts and date_ends) else f"{pts[0]['period']} to {pts[-1]['period']}"

        def _dwape(field: str) -> float | None:
            pairs = [(r["obs"], r.get(field)) for r in pts if r.get("obs") is not None and not r.get("is_missing") and r.get(field) is not None]
            if not pairs:
                return None
            den = sum(abs(o) for o, _ in pairs)
            return round(sum(abs(m - o) for o, m in pairs) / den, 4) if den > 1e-12 else None

        n_cov_eval = n_in_band = n_out_of_band = 0
        for r in pts:
            r.pop("_explicit_missing", None)
            r.pop("_has_primary", None)
            o, lo, hi = r.get("obs"), r.get("ci_low"), r.get("ci_high")
            if o is not None and not r.get("is_missing") and lo is not None and hi is not None:
                n_cov_eval += 1
                in_b = (min(lo, hi) - 1e-9 <= o <= max(lo, hi) + 1e-9)
                r["out_of_band"] = not in_b
                if in_b:
                    n_in_band += 1
                else:
                    n_out_of_band += 1

        diag_series[sid] = {
            "id": sid,
            "is_diagnostic": True,
            "entered_objective": bool(entered_obj),
            "likelihood_target": obj_target,
            "source_cadence": src_cad,
            "exported_resolution": exp_res,
            "geography": str(sm_ext.get("geography") or sm_loc.get("geography") or stratum),
            "observation_window": obs_window,
            "aggregation_note": agg_note,
            "units": str(sm_ext.get("units") or sm_loc.get("units") or ""),
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "role_group": "diagnostic_timeseries",
            "n_total_periods": len(pts),
            "n_obs": n_observed,
            "n_missing_gaps": n_missing,
            "n_reported_zeros": n_zeros,
            "n_cov_eval": n_cov_eval,
            "n_out_of_band": n_out_of_band,
            "is_calendar_axis": any(r.get("is_calendar") for r in pts),
            "points": pts,
        }
        diag_summary.append({
            "id": sid,
            "is_diagnostic": True,
            "entered_objective": bool(entered_obj),
            "likelihood_target": obj_target,
            "source_cadence": src_cad,
            "exported_resolution": exp_res,
            "observation_window": obs_window,
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "role_group": "diagnostic_timeseries",
            "n_obs": n_observed,
            "n_total_periods": len(pts),
            "n_missing_gaps": n_missing,
            "n_reported_zeros": n_zeros,
            "wape_stacked": _dwape("stacked"),
            "wape_h1": _dwape("h1"),
            "wape_h2": _dwape("h2"),
            "ci_cov": round(n_in_band / n_cov_eval, 3) if n_cov_eval else None,
            "n_cov_eval": n_cov_eval,
            "n_in_band": n_in_band,
            "n_out_of_band": n_out_of_band,
        })
    return diag_series, diag_summary, stream_meta


