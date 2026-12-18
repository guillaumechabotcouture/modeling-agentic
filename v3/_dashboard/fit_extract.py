"""Calibration trace parsing, fit-series joining, model evolution, and unit-safe split WAPE extraction."""
from __future__ import annotations

import csv
import functools
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from v3._dashboard.common import (
    _HOLDOUT_DATA_FILE_RE,
    _MISSING_OBS_TOKENS,
    _MODEL_COL_CANDIDATES,
    _as_list,
    _binomial_expected_coverage_95_bounds,
    _first_not_none,
    _is_allowed_preholdout_split,
    _is_holdout_fit_split,
    _iter_stage_logs,
    _read_text_maybe_gz,
    _round_sig,
    _row_ci_get,
    _safe_json,
    _stage_name_from_log,
    _strip_hyp_suffix,
    _to_float,
)
from v3.lib.fit_contract import (
    _lookup_stream_meta,
    compute_group_aware_wape,
    load_stream_metadata,
    normalize_model_tag,
    parse_calendar_bounds,
    redact_stream_metadata_for_sealed,
)

_SMC_TRACE_RE = re.compile(
    r"\[calib:smc\]\s+temp\s+(\d+):\s+beta=([0-9.eE+-]+)\s+max_ll=([0-9.eE+-]+)\s+"
    r"acc=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
)
_WF_SMC_TRACE_RE = re.compile(
    r"\[calib:wf-smc\]\s+t=(\d+)\s+betas=\[([^\]]+)\]\s+acc=([0-9.eE+-]+)\s+"
    r"med_ll=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
)
_SURR_SMC_TRACE_RE = re.compile(
    r"\[calib:surr-smc\]\s+t=(\d+)\s+beta=([0-9.eE+-]+)\s+acc=([0-9.eE+-]+)\s+"
    r"med_ll=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
)
_AMIS_TRACE_RE = re.compile(
    r"\[calib:smc-amis\]\s+step\s+(\d+)/(\d+):\s+ess=([0-9.eE+-]+)\s+"
    r"lik_evals=(\d+)\s+sec_per_1k=([0-9.eE+-]+)\s+elapsed=([0-9.eE+-]+)s"
)


@functools.lru_cache(maxsize=256)
def _parse_single_log_traces_cached(path_str: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    """Stream-parse SMC/AMIS trajectories from one stage log (cached by path, mtime_ns, size)."""
    _ = (mtime_ns, size)
    lp = Path(path_str)
    if not lp.is_file() or lp.is_symlink() or lp.parent.is_symlink():
        return ()
    stage_name = _stage_name_from_log(lp)
    smc_matches: list[tuple[int, dict[str, Any]]] = []
    amis_segs: list[list[dict[str, Any]]] = []
    seen_amis: set[tuple[Any, ...]] = set()
    seq_idx = 0

    def _scan_line(raw_line: str) -> None:
        nonlocal seq_idx
        if "[calib:" not in raw_line:
            return
        clean = raw_line.replace("\\n", "\n")
        base_seq = seq_idx
        seq_idx += 100000
        for m in _SMC_TRACE_RE.finditer(clean):
            beta, max_ll, acc, el = _to_float(m.group(2)), _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and max_ll is not None and acc is not None and el is not None:
                smc_matches.append((base_seq + m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": max_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in _WF_SMC_TRACE_RE.finditer(clean):
            b_vals = [v for tok in m.group(2).split(",") if (v := _to_float(tok.strip())) is not None]
            beta = min(b_vals) if b_vals else None
            acc, med_ll, el = _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and med_ll is not None and acc is not None and el is not None:
                smc_matches.append((base_seq + m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": med_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in _SURR_SMC_TRACE_RE.finditer(clean):
            beta, acc, med_ll, el = _to_float(m.group(2)), _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and med_ll is not None and acc is not None and el is not None:
                smc_matches.append((base_seq + m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": med_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in _AMIS_TRACE_RE.finditer(clean):
            ess, sp1k, el = _to_float(m.group(3)), _to_float(m.group(5)), _to_float(m.group(6))
            if ess is None or sp1k is None or el is None:
                continue
            pt = {"step": int(m.group(1)), "n_steps": int(m.group(2)), "ess": ess, "evals": int(m.group(4)), "sec_per_1k": sp1k, "elapsed_s": el}
            sig = (pt["step"], pt["evals"], round(pt["ess"], 1), round(pt["elapsed_s"], 1))
            if sig in seen_amis:
                continue
            seen_amis.add(sig)
            if not amis_segs or pt["step"] <= amis_segs[-1][-1]["step"] or pt["evals"] < amis_segs[-1][-1]["evals"]:
                amis_segs.append([pt])
            else:
                amis_segs[-1].append(pt)

    try:
        if lp.name.lower().endswith(".gz"):
            with gzip.open(lp, "rt", encoding="utf-8", errors="replace") as fh:
                try:
                    for ln in fh:
                        _scan_line(ln)
                except (EOFError, OSError):
                    pass
        else:
            with lp.open("rt", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    _scan_line(ln)
    except Exception:
        return ()

    smc_matches.sort(key=lambda pair: pair[0])
    smc_segs: list[list[dict[str, Any]]] = []
    seen_smc: set[tuple[Any, ...]] = set()
    for _pos, pt in smc_matches:
        sig = (pt["temp"], pt["evals"], round(pt["beta"], 5), round(pt["elapsed_s"], 1))
        if sig in seen_smc:
            continue
        seen_smc.add(sig)
        if not smc_segs or pt["temp"] <= smc_segs[-1][-1]["temp"]:
            smc_segs.append([pt])
        else:
            smc_segs[-1].append(pt)

    out: list[dict[str, Any]] = []
    for i, seg in enumerate(smc_segs, 1):
        if len(seg) >= 2:
            out.append({"kind": "smc", "stage": stage_name, "label": f"{stage_name} · SMC #{i} (β→{seg[-1]['beta']:.2f})", "points": seg})
    for i, seg in enumerate(amis_segs, 1):
        if len(seg) >= 2:
            out.append({"kind": "amis", "stage": stage_name, "label": f"{stage_name} · AMIS #{i} (ESS={seg[-1]['ess']:.1f})", "points": seg})
    return tuple(out)


def _parse_calib_traces(log_dir: Path | None) -> list[dict[str, Any]]:
    """Extract chronological SMC tempering & AMIS ESS trajectories from stage2a*.log(.gz) files."""
    if log_dir is None or not log_dir.is_dir() or log_dir.is_symlink():
        return []
    runs: list[dict[str, Any]] = []
    stage_files = _iter_stage_logs(log_dir, prefix="stage2a")
    for _mt, lp in stage_files:
        try:
            st = lp.stat()
        except OSError:
            continue
        for item in _parse_single_log_traces_cached(str(lp), st.st_mtime_ns, st.st_size):
            runs.append(dict(item))
    return runs


def _extract_likelihood_weights(cal: dict[str, Any], fit_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generically extract data-stream likelihood weights from calibration.json or fitted training rows."""
    streams: list[dict[str, Any]] = []
    cal_m = cal.get("calibration_method") if isinstance(cal.get("calibration_method"), dict) else {}
    samp = cal.get("sampler") if isinstance(cal.get("sampler"), dict) else {}

    # 1. Explicit structured stream_weights / likelihood_weights if emitted by model
    for key in ("likelihood_weights", "stream_weights", "data_stream_weights"):
        raw = cal.get(key) or cal_m.get(key) or samp.get(key)
        if isinstance(raw, list) and raw:
            tot = sum(float(_to_float(x.get("n_eff_units") or x.get("weight") or 0.0) or 0.0) for x in raw if isinstance(x, dict))
            for item in raw:
                if not isinstance(item, dict):
                    continue
                w = float(_to_float(item.get("n_eff_units") or item.get("weight") or 0.0) or 0.0)
                n_obs_f = _to_float(item.get("n_obs"))
                n_obs = int(round(n_obs_f)) if n_obs_f is not None else 0
                streams.append({
                    "stream": str(item.get("stream") or item.get("name") or "stream"),
                    "n_obs": n_obs,
                    "transform": str(item.get("transform") or "identity"),
                    "obs_sd": _to_float(item.get("obs_sd")),
                    "n_eff_units": round(w, 2),
                    "weight_per_cell": round(w / max(n_obs, 1), 4) if n_obs else round(w, 4),
                    "share_pct": round(100.0 * w / tot, 1) if tot > 0 else 0.0,
                    "note": str(item.get("note") or ""),
                })
            if streams:
                return streams

    # 2. Structured sampler.likelihood dict (e.g. {"stream_a": "description with n_eff=... / sd=..."})
    lik_obj = samp.get("likelihood") if isinstance(samp.get("likelihood"), dict) else {}
    if lik_obj:
        parsed: list[dict[str, Any]] = []
        for k, v in lik_obj.items():
            s = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            m_neff = re.search(r"(?:n_effective_units|n_eff|effective_units)\s*[=:]?\s*(\d+(?:\.\d+)?)", s, re.I)
            m_sd = re.search(r"(?:obs_sd|sd)\s*[=:]?\s*(\d+(?:\.\d+)?)", s, re.I)
            m_n = re.search(r"\b(\d+)\s*(?:cells|obs|rows|points|months|years)", s, re.I)
            m_tr = re.search(r"\b(sqrt|log1p|arcsine_sqrt|asin_sqrt|identity|proportion)\b", s, re.I)
            w_val = _to_float(m_neff.group(1)) if m_neff else (_to_float(m_n.group(1)) if m_n else 1.0)
            w_val = float(w_val) if w_val is not None else 1.0
            n_val = int(m_n.group(1)) if m_n else 0
            parsed.append({
                "stream": str(k),
                "n_obs": n_val,
                "transform": m_tr.group(1) if m_tr else "unspecified",
                "obs_sd": _to_float(m_sd.group(1)) if m_sd else None,
                "n_eff_units": round(w_val, 2),
                "weight_per_cell": round(w_val / max(n_val, 1), 4) if n_val else round(w_val, 4),
                "note": s[:220],
            })
        tot = sum(p["n_eff_units"] for p in parsed) or 1.0
        for p in parsed:
            p["share_pct"] = round(100.0 * p["n_eff_units"] / tot, 1)
        if parsed:
            return parsed

    # 3. Fallback: group training streams from calibration_fit*.csv by metric
    lik_desc = str(cal_m.get("likelihood") or "")
    by_metric: dict[str, int] = defaultdict(int)
    for r in fit_summary:
        if r["split"].startswith("train"):
            by_metric[r["metric"]] += int(r["n_obs"])
    tot_n = sum(by_metric.values()) or 1
    for m_name, cnt in sorted(by_metric.items(), key=lambda kv: -kv[1]):
        streams.append({
            "stream": m_name,
            "n_obs": cnt,
            "transform": "sqrt" if "sqrt" in lik_desc.lower() else ("log1p" if "log1p" in lik_desc.lower() else "model-defined"),
            "obs_sd": None,
            "n_eff_units": float(cnt),
            "weight_per_cell": 1.0,
            "share_pct": round(100.0 * cnt / tot_n, 1),
            "note": lik_desc[:200] if lik_desc else "Inferred from training rows in calibration_fit.csv (observation-count share).",
        })
    return streams



_HYP_COMPANION_FILE_TAGS = frozenset({
    "by_hypothesis", "by_model", "hypotheses", "models", "members", "per_hypothesis", "per_model",
})
_MODEL_COL_CANDIDATES = ("model", "hypothesis", "model_id", "hypothesis_id", "member")


def _load_fit_series(
    app_dir: Path,
    *,
    allow_holdout: bool,
    cal_doc: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load calibration_fit.csv + companion hypothesis CSVs grouped by `(split, base_metric, stratum)` (#543, #545)."""
    grouped: dict[tuple[str, str, str], dict[tuple[str, str, str], dict[str, Any]]] = defaultdict(dict)
    series_warnings: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    series_units: dict[tuple[str, str, str], str] = {}
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}, []

    stream_meta = redact_stream_metadata_for_sealed(load_stream_metadata(app_dir, cal_doc), allow_holdout=allow_holdout)
    csv_files: list[tuple[Path, str, bool]] = []
    if (main_p := out_dir / "calibration_fit.csv").is_file() and not main_p.is_symlink():
        csv_files.append((main_p, "", True))
    if allow_holdout and (ho_fit_p := out_dir / "holdout_fit.csv").is_file() and not ho_fit_p.is_symlink():
        csv_files.append((ho_fit_p, "", True))
    for extra in sorted(out_dir.glob("calibration_fit_*.csv")):
        if not extra.is_file() or extra.is_symlink():
            continue
        if extra.name.lower().startswith("calibration_fit_diagnostic"):
            continue
        if not allow_holdout and _HOLDOUT_DATA_FILE_RE.search(extra.name):
            continue
        ftag = extra.stem.removeprefix("calibration_fit_")
        csv_files.append((extra, ftag, False))

    for fp, ftag, is_primary_file in csv_files:
        ftag_l = ftag.strip().lower()
        pref = f"{ftag}_" if ftag else ""
        try:
            with fp.open(encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                fnames_l = {str(c).strip().lower() for c in (reader.fieldnames or ()) if c}
                has_model_col = bool(fnames_l & set(_MODEL_COL_CANDIDATES))
                is_hyp_companion = (not is_primary_file) and (has_model_col or ftag_l in _HYP_COMPANION_FILE_TAGS)

                for row in reader:
                    split = str(_row_ci_get(row, ("split",)) or "").strip()
                    if fp.name.lower() == "holdout_fit.csv":
                        if not split:
                            split = "holdout"
                        elif not _is_holdout_fit_split(split):
                            continue
                    if not allow_holdout:
                        if not _is_allowed_preholdout_split(split):
                            continue
                    elif not split:
                        split = "unspecified"
                    raw_metric = str(_row_ci_get(row, ("metric",)) or "series").strip()
                    stratum = str(_row_ci_get(row, ("stratum",)) or "all").strip()
                    period = str(_row_ci_get(row, ("period", "year", "date")) or "").strip()
                    origin = str(_row_ci_get(row, ("origin_period", "forecast_origin", "origin", "fold")) or "").strip()
                    horizon = str(_row_ci_get(row, ("horizon", "lead_time", "horizon_steps")) or "").strip()
                    obs_id = str(_row_ci_get(row, ("obs_id", "observation_id")) or "").strip()
                    d_start = str(_row_ci_get(row, ("date_start", "start_date")) or "").strip()
                    d_end = str(_row_ci_get(row, ("date_end", "end_date")) or "").strip()
                    cad = str(_row_ci_get(row, ("cadence", "resolution")) or "").strip()
                    units_r = str(_row_ci_get(row, ("units", "unit")) or "").strip()

                    # Strip companion prefix (e.g. `by_hypothesis_cases` -> `cases`) when loading hypothesis companion files
                    clean_metric = raw_metric
                    if is_hyp_companion and pref and clean_metric.lower().startswith(pref.lower()):
                        clean_metric = clean_metric[len(pref) :] or clean_metric

                    raw_model = _row_ci_get(row, _MODEL_COL_CANDIDATES)
                    if has_model_col:
                        base_m, sfx_tag = _strip_hyp_suffix(clean_metric)
                        if raw_model is not None and str(raw_model).strip():
                            mtag = normalize_model_tag(raw_model)
                        elif sfx_tag != "stacked":
                            mtag = sfx_tag
                        else:
                            mtag = "__ambiguous__" if is_hyp_companion else "stacked"
                    else:
                        base_m, mtag = _strip_hyp_suffix(clean_metric)
                        if is_hyp_companion and mtag == "stacked":
                            mtag = "__ambiguous__"

                    if (not is_primary_file) and (not is_hyp_companion) and pref and not base_m.lower().startswith(pref.lower()):
                        base_m = pref + base_m

                    raw_obs = _row_ci_get(row, ("observed",))
                    raw_miss = str(_row_ci_get(row, ("is_missing",)) or "").strip().lower()
                    explicit_miss = raw_miss in ("true", "1", "yes")
                    if explicit_miss:
                        obs = None
                        is_missing = True
                    else:
                        obs = _to_float(raw_obs)
                        is_missing = (obs is None and str(raw_obs or "").strip().lower() in _MISSING_OBS_TOKENS)
                    mod = _to_float(_row_ci_get(row, ("modeled", "predicted")))
                    lo = _to_float(row.get("ci_low"))
                    hi = _to_float(row.get("ci_high"))
                    lo50 = _to_float(_first_not_none(row.get("ci50_low"), row.get("pi50_low"), row.get("q25")))
                    hi50 = _to_float(_first_not_none(row.get("ci50_high"), row.get("pi50_high"), row.get("q75")))
                    pit_v = _to_float(_first_not_none(row.get("pit"), row.get("pit_value")))
                    scoring_role_r = str(_row_ci_get(row, ("scoring_role", "likelihood_role")) or "").strip()
                    derived_from_r = str(_row_ci_get(row, ("derived_from", "aggregates_stream")) or "").strip()
                    unit_group_r = str(_row_ci_get(row, ("unit_group", "scoring_group", "scale_family")) or "").strip()
                    raw_ent_obj = _row_ci_get(row, ("entered_objective",))
                    entered_obj_r: bool | None = None
                    if raw_ent_obj is not None and str(raw_ent_obj).strip():
                        entered_obj_r = str(raw_ent_obj).strip().lower() not in ("false", "0", "no")
                    if obs is None and mod is None and not is_missing:
                        continue

                    cal_b = parse_calendar_bounds(period, date_start=d_start or None, date_end=d_end or None, cadence=cad or None)
                    key = (split, base_m, stratum)
                    if units_r and key not in series_units:
                        series_units[key] = units_r

                    # Full observation identity key prevents merging distinct sub-period/obs_id rows (#545, #546)
                    full_pt_key = (period, cal_b["date_start"] or d_start, cal_b["date_end"] or d_end, obs_id, origin, horizon)
                    is_primary_row = (mtag == "stacked") and (not is_hyp_companion)
                    rec = grouped[key].get(full_pt_key)
                    if rec is None and (not is_primary_row):
                        # Companion member rows may omit obs_id or date bounds; honor EVERY supplied identity field
                        # and only treat omitted companion fields as wildcards when matching a unique primary row.
                        eff_ds = cal_b["date_start"] or d_start
                        eff_de = cal_b["date_end"] or d_end
                        cands = [
                            (pk, rv) for pk, rv in grouped[key].items()
                            if pk[0] == period
                            and pk[4] == origin
                            and pk[5] == horizon
                            and (not d_start or pk[1] == eff_ds)
                            and (not d_end or pk[2] == eff_de)
                            and (not obs_id or pk[3] == obs_id)
                        ]
                        if len(cands) == 1:
                            rec = cands[0][1]
                        elif len(cands) > 1:
                            w_msg = f"ambiguous companion join at period={period} in {fp.name} ({len(cands)} distinct primary intervals share period)"
                            if w_msg not in series_warnings[key]:
                                series_warnings[key].append(w_msg)
                            continue
                    if rec is None:
                        rec = {
                            "period": period,
                            "obs": obs,
                            "is_missing": is_missing,
                            "_has_primary": is_primary_row,
                            "_primary_explicit_missing": bool(is_primary_row and explicit_miss),
                            **({"origin": origin} if origin else {}),
                            **({"horizon": horizon} if horizon else {}),
                            **({"obs_id": obs_id} if obs_id else {}),
                            **({"units": units_r} if (units_r and is_primary_row) else {}),
                            **({"unit_group": unit_group_r} if (unit_group_r and is_primary_row) else {}),
                            **({"scoring_role": scoring_role_r} if (scoring_role_r and is_primary_row) else {}),
                            **({"derived_from": derived_from_r} if (derived_from_r and is_primary_row) else {}),
                            **({"entered_objective": entered_obj_r} if (entered_obj_r is not None and is_primary_row) else {}),
                            **({"cadence": cad} if (cad and is_primary_row) else {}),
                            "date_start": cal_b["date_start"],
                            "date_end": cal_b["date_end"],
                            "t_start": cal_b["t_start"],
                            "t_end": cal_b["t_end"],
                            "t_mid": cal_b["t_mid"],
                            "span_years": cal_b["span_years"],
                            "is_calendar": cal_b["is_calendar"],
                        }
                        grouped[key][full_pt_key] = rec
                    else:
                        if is_primary_row:
                            had_primary = bool(rec.get("_has_primary"))
                            rec["_has_primary"] = True
                            if not had_primary:
                                # First primary row is authoritative for obs, missingness, and scoring metadata
                                if rec["obs"] is not None and obs is not None and abs(obs - rec["obs"]) > max(1e-9, 1e-6 * max(abs(obs), abs(rec["obs"]))):
                                    rec.setdefault("obs_conflicts", []).append({
                                        "model": "companion",
                                        "primary_obs": obs,
                                        "companion_obs": rec["obs"],
                                        "source_file": fp.name,
                                    })
                                    w_msg = f"conflicting observed value at period={period} ({obs} vs {rec['obs']} in {fp.name})"
                                    if w_msg not in series_warnings[key]:
                                        series_warnings[key].append(w_msg)
                                rec["obs"] = obs
                                rec["is_missing"] = is_missing
                                rec["_primary_explicit_missing"] = bool(explicit_miss)
                                for meta_k in ("units", "unit_group", "scoring_role", "derived_from", "entered_objective", "cadence"):
                                    rec.pop(meta_k, None)
                                if units_r:
                                    rec["units"] = units_r
                                if unit_group_r:
                                    rec["unit_group"] = unit_group_r
                                if scoring_role_r:
                                    rec["scoring_role"] = scoring_role_r
                                if derived_from_r:
                                    rec["derived_from"] = derived_from_r
                                if entered_obj_r is not None:
                                    rec["entered_objective"] = entered_obj_r
                                if cad:
                                    rec["cadence"] = cad
                            else:
                                if explicit_miss:
                                    rec["obs"] = None
                                    rec["is_missing"] = True
                                    rec["_primary_explicit_missing"] = True
                                elif obs is not None and rec["obs"] is None and not rec.get("_primary_explicit_missing"):
                                    rec["obs"] = obs
                                    rec["is_missing"] = False
                                if units_r and not rec.get("units"):
                                    rec["units"] = units_r
                                if unit_group_r and not rec.get("unit_group"):
                                    rec["unit_group"] = unit_group_r
                                if scoring_role_r and not rec.get("scoring_role"):
                                    rec["scoring_role"] = scoring_role_r
                                if derived_from_r and not rec.get("derived_from"):
                                    rec["derived_from"] = derived_from_r
                                if entered_obj_r is not None and "entered_objective" not in rec:
                                    rec["entered_objective"] = entered_obj_r
                                if cad and not rec.get("cadence"):
                                    rec["cadence"] = cad
                        elif rec["obs"] is not None and obs is not None and abs(obs - rec["obs"]) > max(1e-9, 1e-6 * max(abs(obs), abs(rec["obs"]))):
                            rec.setdefault("obs_conflicts", []).append({
                                "model": mtag,
                                "primary_obs": rec["obs"],
                                "companion_obs": obs,
                                "source_file": fp.name,
                            })
                            w_msg = f"conflicting observed value at period={period} ({rec['obs']} vs {obs} in {fp.name})"
                            if w_msg not in series_warnings[key]:
                                series_warnings[key].append(w_msg)
                        if obs_id and not rec.get("obs_id"):
                            rec["obs_id"] = obs_id

                    if mtag == "__ambiguous__":
                        w_msg = f"ambiguous model ID at period={period} in {fp.name} (missing/unrecognized model column; not overwriting ensemble)"
                        if w_msg not in series_warnings[key]:
                            series_warnings[key].append(w_msg)
                        rec["ambiguous_model_id"] = True
                        continue

                    if mtag == "stacked":
                        if is_hyp_companion and rec.get("stacked") is not None:
                            if mod is not None and abs(mod - rec["stacked"]) > max(1e-9, 1e-6 * max(abs(mod), abs(rec["stacked"]))):
                                w_msg = f"companion stacked conflict at period={period} in {fp.name} (kept primary ensemble)"
                                if w_msg not in series_warnings[key]:
                                    series_warnings[key].append(w_msg)
                            continue
                        rec["stacked"], rec["ci_low"], rec["ci_high"] = mod, lo, hi
                        if lo50 is not None and hi50 is not None:
                            rec["ci50_low"], rec["ci50_high"] = min(lo50, hi50), max(lo50, hi50)
                        if pit_v is not None and 0.0 <= pit_v <= 1.0:
                            rec["pit"] = round(pit_v, 4)
                    else:
                        hyps_d = rec.setdefault("hypotheses", {})
                        prev_entry = hyps_d.get(mtag)
                        prev_m = prev_entry.get("modeled") if isinstance(prev_entry, dict) else None
                        if prev_m is not None and mod is not None and abs(mod - prev_m) > max(1e-9, 1e-6 * max(abs(mod), abs(prev_m))):
                            w_msg = f"ambiguous duplicate model '{mtag}' at period={period} in {fp.name}"
                            if w_msg not in series_warnings[key]:
                                series_warnings[key].append(w_msg)
                            rec["ambiguous_model_id"] = True
                            # Deterministic, order-invariant resolution across conflicting duplicate predictions
                            canon_vals = sorted({float(prev_m), float(mod)})
                            chosen_m = canon_vals[0]
                            hyps_d[mtag] = {
                                **(prev_entry if isinstance(prev_entry, dict) else {}),
                                "modeled": chosen_m,
                                "ambiguous_values": canon_vals,
                            }
                            if mtag in ("h1", "h2", "h3"):
                                rec[mtag] = chosen_m
                        elif prev_m is not None and mod is None:
                            # Never overwrite a finite prediction with a blank duplicate regardless of row order
                            pass
                        else:
                            if mtag in ("h1", "h2", "h3"):
                                if mod is not None:
                                    rec[mtag] = mod
                                if lo is not None and hi is not None:
                                    rec[f"{mtag}_ci_low"], rec[f"{mtag}_ci_high"] = min(lo, hi), max(lo, hi)
                            hyps_d[mtag] = {
                                "modeled": mod,
                                **({"ci_low": min(lo, hi), "ci_high": max(lo, hi)} if (lo is not None and hi is not None) else {}),
                                **({"ci50_low": min(lo50, hi50), "ci50_high": max(lo50, hi50)} if (lo50 is not None and hi50 is not None) else {}),
                            }
        except (OSError, csv.Error):
            continue

    def _period_sort_key(r: dict[str, Any]) -> tuple[int, float, str, str, str]:
        tm = r.get("t_mid")
        if isinstance(tm, (int, float)) and math.isfinite(float(tm)):
            return (0, float(tm), str(r.get("period") or ""), str(r.get("origin") or ""), str(r.get("horizon") or ""))
        p = str(r.get("period") or "")
        f = _to_float(p)
        if f is not None:
            return (0, f, p, str(r.get("origin") or ""), str(r.get("horizon") or ""))
        return (1, 0.0, p, str(r.get("origin") or ""), str(r.get("horizon") or ""))

    def _role_group(split: str) -> str:
        sl = split.lower()
        if "pivotal" in sl:
            return "pivotal"
        if _is_holdout_fit_split(split):
            return "holdout"
        if sl.startswith("rolling"):
            return "rolling"
        if any(tok in sl for tok in ("unit", "cell", "native", "subnat", "monthly", "weekly")):
            return "likelihood_cell"
        if sl.startswith("train") or "pre_holdout" in sl:
            return "aggregate_train"
        return "other"

    series_map: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for (split, metric, stratum), pmap in sorted(grouped.items()):
        pts = sorted(pmap.values(), key=_period_sort_key)
        sid = f"{split}|{metric}|{stratum}"
        sm_ext = _lookup_stream_meta(stream_meta, split=split, metric=metric, stratum=stratum)

        n_cov_eval = 0
        n_in_band = 0
        n_out_of_band = 0
        has_ci50 = False
        has_pit = False
        n_observed = 0
        n_missing_gaps = 0
        n_reported_zeros = 0
        for r in pts:
            r.pop("_has_primary", None)
            r.pop("_primary_explicit_missing", None)
            o = r.get("obs")
            is_m = bool(r.get("is_missing")) or (o is None)
            if is_m:
                n_missing_gaps += 1
            else:
                n_observed += 1
                if o == 0.0:
                    n_reported_zeros += 1
            lo = r.get("ci_low")
            hi = r.get("ci_high")
            st = r.get("stacked")
            if r.get("ci50_low") is not None and r.get("ci50_high") is not None:
                has_ci50 = True
            if r.get("pit") is not None:
                has_pit = True
            if o is not None and not is_m and lo is not None and hi is not None:
                n_cov_eval += 1
                lo_c, hi_c = (lo, hi) if lo <= hi else (hi, lo)
                in_b = (lo_c - 1e-9 <= o <= hi_c + 1e-9)
                r["out_of_band"] = not in_b
                if in_b:
                    n_in_band += 1
                else:
                    n_out_of_band += 1
                if st is not None and (hi_c - lo_c) > 1e-12:
                    half_sd = ((hi_c - st) / 1.959964) if o >= st else ((st - lo_c) / 1.959964)
                    if half_sd <= 1e-12:
                        half_sd = (hi_c - lo_c) / 3.919928
                    z_val = (o - st) / half_sd
                    if math.isfinite(z_val):
                        r["z_resid"] = round(max(-12.0, min(12.0, z_val)), 3)

        def _wape(field: str) -> float | None:
            pairs = [(r["obs"], r.get(field)) for r in pts if r.get("obs") is not None and not r.get("is_missing") and r.get(field) is not None]
            if not pairs:
                return None
            denom = sum(abs(o) for o, _ in pairs)
            return round(sum(abs(m - o) for o, m in pairs) / denom, 4) if denom > 1e-12 else None

        ci_cov = round(n_in_band / n_cov_eval, 3) if n_cov_eval else None
        lo_k, hi_k, exp_lo, exp_hi, exp_exact = (
            _binomial_expected_coverage_95_bounds(n_cov_eval, 0.95)
            if n_cov_eval
            else (None, None, None, None, True)
        )
        cov_flagged = bool(
            n_cov_eval > 0
            and lo_k is not None
            and hi_k is not None
            and (n_in_band < lo_k or n_in_band > hi_k)
        )
        obs_vals = [r["obs"] for r in pts if r.get("obs") is not None and not r.get("is_missing")]
        st_pairs = [(r["obs"], r.get("stacked")) for r in pts if r.get("obs") is not None and not r.get("is_missing") and r.get("stacked") is not None]
        bias = _round_sig(sum(m - o for o, m in st_pairs) / len(st_pairs), 4) if st_pairs else None
        rgrp = _role_group(split)
        j_warns = series_warnings.get((split, metric, stratum), [])
        units_eff = str(sm_ext.get("units") or sm_ext.get("unit") or series_units.get((split, metric, stratum)) or "")
        src_cad = str(sm_ext.get("source_cadence") or "")
        exp_res = str(sm_ext.get("exported_resolution") or "")
        lik_tgt = str(sm_ext.get("likelihood_target") or "")
        agg_note = str(sm_ext.get("aggregation_note") or sm_ext.get("transformations") or "")
        entered_obj = sm_ext.get("entered_objective", True)
        is_cal_axis = any(r.get("is_calendar") for r in pts)
        legacy_res_only = not bool(sm_ext)

        series_map[sid] = {
            "id": sid, "split": split, "metric": metric, "stratum": stratum,
            "role_group": rgrp, "is_diagnostic": False, "entered_objective": bool(entered_obj),
            "likelihood_target": lik_tgt or "fitted_target",
            "source_cadence": src_cad or "recorded_only",
            "exported_resolution": exp_res or ("calendar" if is_cal_axis else "recorded_only"),
            "aggregation_note": agg_note,
            "units": units_eff,
            "legacy_recorded_resolution_only": legacy_res_only,
            "is_calendar_axis": is_cal_axis,
            "n_obs": n_observed, "n_total_periods": len(pts),
            "n_missing_gaps": n_missing_gaps, "n_reported_zeros": n_reported_zeros,
            "n_cov_eval": n_cov_eval,
            "n_out_of_band": n_out_of_band, "has_ci50": has_ci50, "has_pit": has_pit,
            **({"join_warnings": j_warns} if j_warns else {}),
            "points": pts,
        }
        summary_rows.append({
            "id": sid, "split": split, "metric": metric, "stratum": stratum,
            "role_group": rgrp, "is_diagnostic": False, "entered_objective": bool(entered_obj),
            "likelihood_target": lik_tgt or "fitted_target",
            "source_cadence": src_cad or "recorded_only",
            "exported_resolution": exp_res or ("calendar" if is_cal_axis else "recorded_only"),
            "units": units_eff,
            "legacy_recorded_resolution_only": legacy_res_only,
            "n_obs": n_observed, "n_total_periods": len(pts),
            "n_missing_gaps": n_missing_gaps, "n_reported_zeros": n_reported_zeros,
            "obs_mean": _round_sig(sum(obs_vals) / len(obs_vals), 5) if obs_vals else None,
            "wape_stacked": _wape("stacked"), "wape_h1": _wape("h1"), "wape_h2": _wape("h2"),
            "ci_cov": ci_cov, "n_cov_eval": n_cov_eval, "n_in_band": n_in_band,
            "n_out_of_band": n_out_of_band, "exp_cov_low": exp_lo, "exp_cov_high": exp_hi,
            "exp_cov_exact": exp_exact,
            "cov_flagged": cov_flagged, "has_ci50": has_ci50, "has_pit": has_pit,
            "bias": bias,
            **({"join_warnings": j_warns} if j_warns else {}),
        })
    return series_map, summary_rows


def _extract_models_evolution(log_dir: Path | None, cal: dict[str, Any], fit_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    if log_dir is not None:
        bo = _safe_json(log_dir / "consortium" / "consortium_bakeoff.json")
        for ch in ("A", "B"):
            entry = bo.get(ch)
            if isinstance(entry, dict) and entry.get("evidence_available"):
                pm = entry.get("pre_holdout_metrics") or {}
                rep = entry.get("reported_diagnostics") or {}
                models.append({
                    "id": f"Charter_{ch}", "phase": "Consortium R1",
                    "desc": str(rep.get("mechanism_summary") or rep.get("summary") or f"Round-1 Charter {ch}")[:140],
                    "train_wape": _to_float(pm.get("train_wape")), "rolling_wape": _to_float(pm.get("rolling_wape")),
                    "persistence_wape": _to_float(pm.get("naive_persistence_wape")),
                    "train_r2": _to_float(rep.get("free_run_train_r2") if rep.get("free_run_train_r2") is not None else pm.get("train_r2")),
                    "ess": None, "rhat": None, "member_lpd": None,
                    "failures": list(entry.get("readiness_failures") or []), "winner": False,
                })
        sb = _safe_json(log_dir / "consortium" / "lab" / "lab_scoreboard.json")
        win_id = sb.get("winning_probe_id") or sb.get("best_probe_id")
        for pid, entry in sorted((sb.get("probes") or {}).items()):
            if not isinstance(entry, dict):
                continue
            pm = entry.get("pre_holdout_metrics") or {}
            rep = entry.get("reported_diagnostics") or {}
            hyp = entry.get("hypothesis") if isinstance(entry.get("hypothesis"), dict) else {}
            wave = entry.get("lab_wave") or ("2" if "w2" in pid.lower() else "1")
            models.append({
                "id": pid, "phase": f"Upfront Lab W{wave}",
                "desc": str(hyp.get("single_mechanism_change") or hyp.get("title") or rep.get("charter") or pid)[:140],
                "train_wape": _to_float(pm.get("train_wape")), "rolling_wape": _to_float(pm.get("rolling_wape")),
                "persistence_wape": _to_float(pm.get("naive_persistence_wape")),
                "train_r2": _to_float(rep.get("free_run_train_r2") if rep.get("free_run_train_r2") is not None else pm.get("train_r2")),
                "ess": None, "rhat": None, "member_lpd": None,
                "failures": list(entry.get("readiness_failures") or []), "winner": (pid == win_id),
            })

    conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else (cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {})
    raw_sc = (cal.get("sampler") or {}).get("convergence") if isinstance(cal.get("sampler"), dict) else None
    samp_conv = raw_sc if isinstance(raw_sc, dict) else {}
    ens = cal.get("ensemble_stacking") if isinstance(cal.get("ensemble_stacking"), dict) else {}
    tr_fit = cal.get("train_fit") if isinstance(cal.get("train_fit"), dict) else {}
    ro_fit = cal.get("rolling_origin") if isinstance(cal.get("rolling_origin"), dict) else {}
    mlpd = ens.get("member_lpd") if isinstance(ens.get("member_lpd"), dict) else {}
    weights = ens.get("weights") if isinstance(ens.get("weights"), dict) else {}

    def _pooled_wape(split_pref: str, field: str) -> float | None:
        vals = [r[field] for r in fit_summary if r["split"].startswith(split_pref) and r.get(field) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    hyp_keys = [k for k in ("H1", "H2", "H3") if k in conv or k in weights or k in mlpd] or ["H1", "H2"]
    for h_key in [*hyp_keys, "stacked"]:
        ch = conv.get(h_key) if isinstance(conv.get(h_key), dict) else {}
        is_st = h_key == "stacked"
        label = "Stacked Ensemble" if is_st else f"Full {h_key}"
        ess_v = (_to_float(cal.get("ess")) or _to_float(samp_conv.get("ess_min"))) if is_st else _to_float(ch.get("ess"))
        rhat_v = (_to_float(cal.get("rhat_max")) or _to_float(samp_conv.get("rhat_max"))) if is_st else _to_float(ch.get("rhat_max"))
        sfx = "stacked" if is_st else f"_{h_key.lower()}"
        tf_h = tr_fit.get(sfx) if isinstance(tr_fit.get(sfx), dict) else (tr_fit.get(h_key) if isinstance(tr_fit.get(h_key), dict) else {})
        w_field = "wape_stacked" if is_st else f"wape_{h_key.lower()}"
        tr_w = _to_float(tf_h.get("monthly_wape") or tf_h.get("wape")) or _pooled_wape("train", w_field)
        tr_r2 = _to_float(tf_h.get("monthly_r2") or tf_h.get("r2") or tf_h.get("annual_r2"))
        ro_w, pers_w = None, None
        raw_pf = ro_fit.get("per_fold")
        pf = raw_pf.get(sfx if sfx in raw_pf else h_key) if isinstance(raw_pf, dict) else None
        if isinstance(pf, dict) and pf:
            ws = [v for x in pf.values() if isinstance(x, dict) and (v := _to_float(x.get("wape"))) is not None]
            ps = [v for x in pf.values() if isinstance(x, dict) and (v := _to_float(x.get("wape_persistence"))) is not None]
            if ws:
                ro_w = round(sum(ws) / len(ws), 4)
            if ps:
                pers_w = round(sum(ps) / len(ps), 4)
        if ro_w is None:
            ro_w = _pooled_wape("rolling", w_field)
        w_h = _to_float(weights.get(h_key)) if not is_st else None
        desc = (
            f"Ensemble mode: {ens.get('ensemble_mode', 'stacked')}"
            if is_st
            else (f"{ch.get('label') + ' · ' if ch.get('label') else ''}Stacking weight: {100.0 * w_h:.1f}%" if w_h is not None else str(ch.get("label") or "Full Bayesian fit"))
        )
        lpd_v = _to_float(ens.get("stacked_lpd")) if is_st else _to_float(mlpd.get(h_key))
        models.append({
            "id": label, "phase": "Stage 2a Full Calib", "desc": desc[:140],
            "train_wape": tr_w, "rolling_wape": ro_w, "persistence_wape": pers_w, "train_r2": tr_r2,
            "ess": round(ess_v, 1) if ess_v is not None else None,
            "rhat": round(rhat_v, 4) if rhat_v is not None else None,
            "member_lpd": round(lpd_v, 2) if lpd_v is not None else None,
            "failures": [], "winner": is_st,
        })
    return models



def _pooled_split_wape_info(
    series_map: dict[str, Any],
    fit_summary: list[dict[str, Any]],
    split_pred: Any,
    *,
    cal_doc: dict[str, Any] | None = None,
    app_dir: Path | None = None,
    allow_holdout: bool = True,
) -> dict[str, Any]:
    """Compute unit-safe, overlap-free WAPE matching verifier `compute_group_aware_wape` semantics (#546)."""
    rows: list[dict[str, Any]] = []
    for r in fit_summary:
        if r.get("is_diagnostic"):
            continue
        sp = str(r.get("split") or "")
        if not split_pred(sp):
            continue
        ser = series_map.get(r["id"]) or {}
        for pt in _as_list(ser.get("points")):
            if not isinstance(pt, dict) or pt.get("is_missing"):
                continue
            o, m = pt.get("obs"), pt.get("stacked")
            if isinstance(o, (int, float)) and isinstance(m, (int, float)) and math.isfinite(o) and math.isfinite(m):
                row_out: dict[str, Any] = {
                    "split": sp,
                    "metric": r.get("metric"),
                    "stratum": r.get("stratum"),
                    "period": pt.get("period"),
                    "date_start": pt.get("date_start"),
                    "date_end": pt.get("date_end"),
                    "observed": float(o),
                    "modeled": float(m),
                }
                if pt.get("units"):
                    row_out["units"] = pt["units"]
                if pt.get("unit_group"):
                    row_out["unit_group"] = pt["unit_group"]
                if pt.get("scoring_role"):
                    row_out["scoring_role"] = pt["scoring_role"]
                if pt.get("derived_from"):
                    row_out["derived_from"] = pt["derived_from"]
                if pt.get("cadence"):
                    row_out["cadence"] = pt["cadence"]
                if "entered_objective" in pt:
                    row_out["entered_objective"] = pt["entered_objective"]
                elif ser.get("entered_objective") is False:
                    row_out["entered_objective"] = False
                rows.append(row_out)
    stream_meta = redact_stream_metadata_for_sealed(load_stream_metadata(app_dir, cal_doc), allow_holdout=allow_holdout)
    scoring_contract = cal_doc.get("scoring_contract") if isinstance(cal_doc, dict) and isinstance(cal_doc.get("scoring_contract"), dict) else None
    wape_out = compute_group_aware_wape(rows, stream_meta=stream_meta, scoring_contract=scoring_contract)
    # Strip raw row list from JSON payload (keep compact scoring_population + groups + warnings)
    return {k: v for k, v in wape_out.items() if k != "scored_rows"}


def _pooled_split_wape(
    series_map: dict[str, Any],
    fit_summary: list[dict[str, Any]],
    split_pred: Any,
    *,
    cal_doc: dict[str, Any] | None = None,
    app_dir: Path | None = None,
) -> float | None:
    """Compute unit-safe, overlap-free split WAPE matching verifier semantics (#546)."""
    return _pooled_split_wape_info(series_map, fit_summary, split_pred, cal_doc=cal_doc, app_dir=app_dir)["overall_wape"]

