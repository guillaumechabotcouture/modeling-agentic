"""Domain-agnostic interactive HTML Calibration, Model Evolution & Weighting Dashboard.

Automatically rendered to ``output/calibration_dashboard.html`` after Stage 2a calibration
(including blocked runs) and refreshed at Stage 5 completion so human reviewers can inspect:
  1. Fitting progression over time (stage timeline, Tempered SMC beta(t), AMIS ESS curves)
  2. Data-stream likelihood weighting & final model ensemble weighting (Stacking / Reg / BMA)
  3. Model evolution across Consortium charters, Upfront Lab waves, and full hypotheses
  4. Collected-vs-fitted data audit, external benchmark replay, and cross-stream tension ranking
  5. Small-multiples grid + interactive plot explorer across all fitted streams and folds

Supports both single-workspace rendering (`render_calibration_dashboard`) and multi-run
sweep comparison (`render_sweep_calibration_dashboard` / `python3 -m v3.calibration_dashboard`).
Zero external CDN or third-party dependencies; strictly respects holdout-seal status.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from v3.holdout_seal import _PREHOLDOUT_SPLITS, _is_holdout_fit_split


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _confine_regular_file(root: Path, rel: str) -> Path | None:
    """Resolve `root / rel` strictly inside `root` without following any symlinks."""
    if not root.is_dir() or root.is_symlink():
        return None
    raw = str(rel or "").strip()
    if not raw or Path(raw).is_absolute():
        return None
    parts = Path(raw).parts
    if not parts or any(pt in ("..", "") for pt in parts):
        return None
    cur = root
    for pt in parts:
        cur = cur / pt
        if cur.is_symlink():
            return None
    try:
        if not cur.resolve().is_relative_to(root.resolve()):
            return None
    except Exception:
        return None
    return cur if cur.is_file() else None


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so json.dumps(..., allow_nan=False) never crashes."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_json(p: Path) -> dict[str, Any]:
    if not p.is_file() or p.is_symlink():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _to_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _strip_hyp_suffix(metric: str) -> tuple[str, str]:
    m = str(metric or "").strip()
    low = m.lower()
    for suf, tag in (("__h1", "h1"), ("__h2", "h2"), ("__h3", "h3"), ("_h1", "h1"), ("_h2", "h2"), ("_h3", "h3")):
        if low.endswith(suf):
            return m[: -len(suf)], tag
    return m, "stacked"


def _read_text_maybe_gz(path: Path) -> str:
    try:
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                return fh.read()
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _stage_name_from_log(path: Path) -> str:
    nm = path.name
    if nm.lower().endswith(".log.gz"):
        return nm[:-7]
    if nm.lower().endswith(".jsonl.gz"):
        return nm[:-9]
    return path.stem


def _iter_stage_logs(log_dir: Path, prefix: str = "") -> list[tuple[float, Path]]:
    """Select newest log per stage stem (preferring .log.gz on mtime ties); preserve chronological mtime order."""
    best_by_stem: dict[str, tuple[float, int, Path]] = {}
    for pref_rank, pat in ((1, f"{prefix}*.log.gz"), (0, f"{prefix}*.log")):
        for p in log_dir.glob(pat):
            if not p.is_file() or p.is_symlink():
                continue
            st = _stage_name_from_log(p)
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            prev = best_by_stem.get(st)
            if prev is None or (mt, pref_rank) > (prev[0], prev[1]):
                best_by_stem[st] = (mt, pref_rank, p)
    return sorted((mt, p) for mt, _r, p in best_by_stem.values())


def _parse_calib_traces(log_dir: Path | None) -> list[dict[str, Any]]:
    """Extract chronological SMC tempering & AMIS ESS trajectories from stage2a_*.log(.gz) files."""
    if log_dir is None or not log_dir.is_dir() or log_dir.is_symlink():
        return []
    smc_re = re.compile(
        r"\[calib:smc\]\s+temp\s+(\d+):\s+beta=([0-9.eE+-]+)\s+max_ll=([0-9.eE+-]+)\s+"
        r"acc=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
    )
    wf_smc_re = re.compile(
        r"\[calib:wf-smc\]\s+t=(\d+)\s+betas=\[([^\]]+)\]\s+acc=([0-9.eE+-]+)\s+"
        r"med_ll=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
    )
    surr_smc_re = re.compile(
        r"\[calib:surr-smc\]\s+t=(\d+)\s+beta=([0-9.eE+-]+)\s+acc=([0-9.eE+-]+)\s+"
        r"med_ll=([0-9.eE+-]+)\s+evals=(\d+)\s+elapsed=([0-9.eE+-]+)s"
    )
    amis_re = re.compile(
        r"\[calib:smc-amis\]\s+step\s+(\d+)/(\d+):\s+ess=([0-9.eE+-]+)\s+"
        r"lik_evals=(\d+)\s+sec_per_1k=([0-9.eE+-]+)\s+elapsed=([0-9.eE+-]+)s"
    )
    runs: list[dict[str, Any]] = []
    stage_files = _iter_stage_logs(log_dir, prefix="stage2a_")
    for _mt, lp in stage_files:
        clean = _read_text_maybe_gz(lp).replace("\\n", "\n")
        stage_name = _stage_name_from_log(lp)

        smc_matches: list[tuple[int, dict[str, Any]]] = []
        for m in smc_re.finditer(clean):
            beta, max_ll, acc, el = _to_float(m.group(2)), _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and max_ll is not None and acc is not None and el is not None:
                smc_matches.append((m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": max_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in wf_smc_re.finditer(clean):
            b_vals = [v for tok in m.group(2).split(",") if (v := _to_float(tok.strip())) is not None]
            beta = min(b_vals) if b_vals else None
            acc, med_ll, el = _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and med_ll is not None and acc is not None and el is not None:
                smc_matches.append((m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": med_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
        for m in surr_smc_re.finditer(clean):
            beta, acc, med_ll, el = _to_float(m.group(2)), _to_float(m.group(3)), _to_float(m.group(4)), _to_float(m.group(6))
            if beta is not None and med_ll is not None and acc is not None and el is not None:
                smc_matches.append((m.start(), {"temp": int(m.group(1)), "beta": beta, "max_ll": med_ll, "acc": acc, "evals": int(m.group(5)), "elapsed_s": el}))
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

        amis_segs: list[list[dict[str, Any]]] = []
        seen_amis: set[tuple[Any, ...]] = set()
        for m in amis_re.finditer(clean):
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

        for i, seg in enumerate(smc_segs, 1):
            if len(seg) >= 2:
                runs.append({"kind": "smc", "stage": stage_name, "label": f"{stage_name} · SMC #{i} (β→{seg[-1]['beta']:.2f})", "points": seg})
        for i, seg in enumerate(amis_segs, 1):
            if len(seg) >= 2:
                runs.append({"kind": "amis", "stage": stage_name, "label": f"{stage_name} · AMIS #{i} (ESS={seg[-1]['ess']:.1f})", "points": seg})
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


def _load_fit_series(app_dir: Path, *, allow_holdout: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load calibration_fit.csv and any sibling calibration_fit_*.csv grouped by (split, base_metric, stratum)."""
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}, []
    csv_files: list[tuple[Path, str]] = []
    if (main_p := out_dir / "calibration_fit.csv").is_file() and not main_p.is_symlink():
        csv_files.append((main_p, ""))
    for extra in sorted(out_dir.glob("calibration_fit_*.csv")):
        if extra.is_file() and not extra.is_symlink():
            tag = extra.stem.removeprefix("calibration_fit_") + "_"
            csv_files.append((extra, tag))

    for fp, pref in csv_files:
        with fp.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                split = str(row.get("split") or "").strip()
                if not allow_holdout:
                    low_sp = split.lower()
                    if not split or _is_holdout_fit_split(split) or not any(tok in low_sp for tok in _PREHOLDOUT_SPLITS):
                        continue
                elif not split:
                    split = "unspecified"
                raw_metric = str(row.get("metric") or "series").strip()
                stratum = str(row.get("stratum") or "all").strip()
                period = str(row.get("period") or "").strip()
                base_m, mtag = _strip_hyp_suffix(raw_metric)
                if pref and not base_m.startswith(pref):
                    base_m = pref + base_m
                obs = _to_float(row.get("observed"))
                mod = _to_float(row.get("modeled"))
                lo = _to_float(row.get("ci_low"))
                hi = _to_float(row.get("ci_high"))
                if obs is None and mod is None:
                    continue
                key = (split, base_m, stratum)
                rec = grouped[key].setdefault(period, {"period": period, "obs": obs})
                if rec["obs"] is None and obs is not None:
                    rec["obs"] = obs
                if mtag == "stacked":
                    rec["stacked"], rec["ci_low"], rec["ci_high"] = mod, lo, hi
                else:
                    rec[mtag] = mod

    def _period_sort_key(p: str) -> tuple[int, float, str]:
        f = _to_float(p)
        if f is not None:
            return (0, f, p)
        m = re.match(r"^(\d{4})[-/](\d{1,2})", p)
        if m:
            return (0, int(m.group(1)) + (int(m.group(2)) - 1) / 12.0, p)
        return (1, 0.0, p)

    series_map: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for (split, metric, stratum), pmap in sorted(grouped.items()):
        pts = sorted(pmap.values(), key=lambda r: _period_sort_key(r["period"]))
        sid = f"{split}|{metric}|{stratum}"

        def _wape(field: str) -> float | None:
            pairs = [(r["obs"], r.get(field)) for r in pts if r.get("obs") is not None and r.get(field) is not None]
            if not pairs:
                return None
            denom = sum(abs(o) for o, _ in pairs)
            return round(sum(abs(m - o) for o, m in pairs) / denom, 4) if denom > 1e-12 else None

        cov_pairs = [(r["obs"], r.get("ci_low"), r.get("ci_high")) for r in pts if r.get("obs") is not None and r.get("ci_low") is not None and r.get("ci_high") is not None]
        ci_cov = round(sum(1 for o, lo, hi in cov_pairs if lo <= o <= hi) / len(cov_pairs), 3) if cov_pairs else None
        obs_vals = [r["obs"] for r in pts if r.get("obs") is not None]
        st_pairs = [(r["obs"], r.get("stacked")) for r in pts if r.get("obs") is not None and r.get("stacked") is not None]
        bias = round(sum(m - o for o, m in st_pairs) / len(st_pairs), 3) if st_pairs else None

        series_map[sid] = {"id": sid, "split": split, "metric": metric, "stratum": stratum, "n_obs": len(pts), "points": pts}
        summary_rows.append({
            "id": sid, "split": split, "metric": metric, "stratum": stratum, "n_obs": len(pts),
            "obs_mean": round(sum(obs_vals) / len(obs_vals), 2) if obs_vals else None,
            "wape_stacked": _wape("stacked"), "wape_h1": _wape("h1"), "wape_h2": _wape("h2"),
            "ci_cov": ci_cov, "bias": bias,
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


def _safe_http_url(url: Any) -> str:
    s = str(url or "").strip()
    return s if (s.startswith("https://") or s.startswith("http://")) else ""


def _extract_data_inventory(app_dir: Path, *, allow_holdout: bool) -> dict[str, Any]:
    """Extract gathered/extracted file catalog with source links, CSV schemas, claim links, and forensics text."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    raw_files = [f for f in (man.get("files") or []) if isinstance(f, dict)]
    items: list[dict[str, Any]] = []
    for f in raw_files:
        fn = str(f.get("filename") or "").strip()
        if not fn:
            continue
        p = _confine_regular_file(data_dir, fn)
        ext = Path(fn).suffix.lower().lstrip(".") or "file"
        size_kb = round(p.stat().st_size / 1024.0, 1) if p is not None else None
        n_rows: int | None = None
        cols: list[str] = []
        preview_rows: list[list[str]] = []
        if ext == "csv" and p is not None:
            try:
                with p.open(encoding="utf-8", errors="replace") as fh:
                    rd = csv.reader(fh)
                    hdr = next(rd, [])
                    cols = [str(c).strip() for c in hdr[:14]]
                    cnt = 0
                    for row in rd:
                        cnt += 1
                        if allow_holdout and len(preview_rows) < 3:
                            preview_rows.append([str(c)[:48] for c in row[:10]])
                    n_rows = cnt
            except Exception:
                pass
        src_url = _safe_http_url(f.get("source_url") or f.get("url"))
        items.append({
            "filename": fn,
            "ext": ext,
            "source": str(f.get("source") or ""),
            "url": src_url,
            "description": str(f.get("description") or "")[:240],
            "sha256": str(f.get("sha256") or "")[:12],
            "size_kb": size_kb,
            "n_rows": n_rows,
            "cols": cols,
            "preview_rows": preview_rows,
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
                            "statement": str(pc.get(cid) or meta.get("statement") or "")[:220],
                            "data_files": [str(x) for x in (meta.get("data_files") or [])],
                            "bib_refs": [str(x) for x in (meta.get("bib_refs") or [])],
                            "source": str(meta.get("source") or "")[:160],
                        })
        except Exception:
            pass

    forensics_md = ""
    if allow_holdout:
        f_p = _confine_regular_file(data_dir, "data_forensics.md")
        if f_p is not None:
            forensics_md = f_p.read_text(encoding="utf-8", errors="replace")[:18000]

    return {"files": items, "claim_map": claim_map, "forensics_md": forensics_md, "sealed_redacted": not allow_holdout}


def _extract_benchmarks(cal: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse benchmark_replay across both dict ({H1/h1: [...], H2/h2: [...]}) and top-level list schemas."""
    raw_br = cal.get("benchmark_replay")
    h1_list: list[dict[str, Any]] = []
    h2_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_br, list):
        h1_list = [b for b in raw_br if isinstance(b, dict)]
    elif isinstance(raw_br, dict):
        low_map = {str(k).lower(): v for k, v in raw_br.items()}
        raw_h1 = low_map.get("h1")
        raw_h2 = low_map.get("h2")
        if isinstance(raw_h1, list):
            h1_list = [b for b in raw_h1 if isinstance(b, dict)]
        elif not h1_list:
            for v in raw_br.values():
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
    return out


def _build_generic_data_audit(app_dir: Path, cal: dict[str, Any], fit_summary: list[dict[str, Any]], benchmarks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Domain-agnostic inventory of collected manifest files alongside observed fitted-stream & benchmark counts."""
    data_dir = app_dir / "data_collected"
    man = _safe_json(data_dir / "manifest.json") if (data_dir.is_dir() and not data_dir.is_symlink()) else {}
    files = [f for f in (man.get("files") or []) if isinstance(f, dict)]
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
    n_bm = len(benchmarks)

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


def extract_workspace_payload(
    app_dir: Path,
    *,
    log_dir: Path | None = None,
    job_dir: Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract all calibration, weighting, model evolution, tension, and time-series data for one workspace."""
    cal = _safe_json(app_dir / "output" / "calibration.json")
    seal_aud = _safe_json(app_dir / "output" / "holdout_seal_audit.json")
    led = seal_ledger if isinstance(seal_ledger, dict) else {}
    meta = _safe_json((log_dir / "v3_run_meta.json") if log_dir is not None else Path("/nonexistent"))
    state = _safe_json((job_dir / "state.json") if job_dir is not None else Path("/nonexistent"))
    cap = _safe_json((job_dir / "cap_projection.json") if job_dir is not None else Path("/nonexistent"))

    # Authoritative host-only holdout seal resolution (fail-closed; NEVER consult agent-written calibration.json)
    raw_status = _first_not_none(led.get("seal_status"), seal_aud.get("seal_status"), meta.get("seal_status"))
    seal_status = str(raw_status or "").strip().lower() or "sealed"
    if "currently_sealed" in led and led.get("configured", True):
        currently_sealed = bool(led["currently_sealed"])
    elif "currently_sealed" in seal_aud:
        currently_sealed = bool(seal_aud["currently_sealed"])
    elif seal_status in ("unlocked", "not_configured", "literature_only"):
        currently_sealed = False
    else:
        currently_sealed = True
    if seal_status in ("sealed", "partially_sealed", "unknown"):
        currently_sealed = True
    raw_looks = _first_not_none(led.get("holdout_looks"), seal_aud.get("holdout_looks"), meta.get("holdout_looks"))
    looks_f = _to_float(raw_looks)
    holdout_looks = int(round(looks_f)) if looks_f is not None else 0
    allow_holdout = (not currently_sealed) and seal_status in ("unlocked", "not_configured", "literature_only")

    ens = cal.get("ensemble_stacking") if isinstance(cal.get("ensemble_stacking"), dict) else {}
    conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else (cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {})
    raw_sc = (cal.get("sampler") or {}).get("convergence") if isinstance(cal.get("sampler"), dict) else None
    samp_conv = raw_sc if isinstance(raw_sc, dict) else {}
    cal_m = cal.get("calibration_method") if isinstance(cal.get("calibration_method"), dict) else {}

    active_stage = str(meta.get("last_checkpoint") or cal.get("stage") or "stage2a")
    newest_mt = 0.0
    if log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink():
        logs = _iter_stage_logs(log_dir)
        if logs:
            newest_mt, newest_p = logs[-1]
            active_stage = _stage_name_from_log(newest_p)

    stages = [
        {
            "stage": str(s.get("stage") or ""),
            "seconds": round(float(_to_float(s.get("seconds")) or 0.0), 1),
            "cost_usd": round(float(_to_float(s.get("cost_usd")) or 0.0), 2),
            "rc": s.get("rc"),
            "timed_out": bool(s.get("timed_out")),
        }
        for s in (meta.get("stages") or [])
        if isinstance(s, dict)
    ]
    if active_stage and (not stages or stages[-1]["stage"] != active_stage) and active_stage.startswith("stage") and state.get("state") == "running":
        started_ts = _to_float(state.get("started")) or time.time()
        stages.append({
            "stage": active_stage + " (LIVE)",
            "seconds": round(max(0.0, time.time() - started_ts - sum(x["seconds"] for x in stages)), 0),
            "cost_usd": None, "rc": None, "timed_out": False, "active": True,
        })

    traces = _parse_calib_traces(log_dir)
    for hk in ("H1", "H2", "H3"):
        eh_raw = (conv.get(hk) or {}).get("ess_history") if isinstance(conv.get(hk), dict) else None
        eh = [v for x in eh_raw if (v := _to_float(x)) is not None] if isinstance(eh_raw, list) else []
        if len(eh) >= 2:
            traces.insert(0, {
                "kind": "amis", "stage": "calibration.json", "label": f"Final {hk} AMIS (ESS={eh[-1]:.1f})",
                "points": [{"step": i + 1, "n_steps": len(eh), "ess": v, "evals": (i + 1) * 1500, "sec_per_1k": 0.0, "elapsed_s": 0.0} for i, v in enumerate(eh)],
            })

    series_map, fit_summary = _load_fit_series(app_dir, allow_holdout=allow_holdout)
    models = _extract_models_evolution(log_dir, cal, fit_summary)
    lik_weights = _extract_likelihood_weights(cal, fit_summary)
    benchmarks = _extract_benchmarks(cal)
    data_audit, n_manifest = _build_generic_data_audit(app_dir, cal, fit_summary, benchmarks)
    data_inventory = _extract_data_inventory(app_dir, allow_holdout=allow_holdout)

    # Post-fitting Cross-Stream Tension Ranking (provenance reported only when explicitly tagged)
    tensions: list[dict[str, Any]] = []
    for r in fit_summary:
        if r["split"].startswith("rolling"):
            continue
        w_val, cov_val = r.get("wape_stacked"), r.get("ci_cov")
        if w_val is None:
            continue
        cov_miss = max(0.0, 0.80 - cov_val) if cov_val is not None else 0.0
        tensions.append({
            "kind": f"Fitted Stream ({r['split']})",
            "item": f"{r['metric']} [{r['stratum']}]",
            "provenance": "Unspecified (verify manifest)",
            "metric_str": f"WAPE={w_val:.2f}" + (f" · 95%CI={100*cov_val:.0f}%" if cov_val is not None else ""),
            "severity": "HIGH" if (w_val >= 0.70 or (cov_val is not None and cov_val < 0.60)) else ("MED" if w_val >= 0.45 else "LOW"),
            "score": round(w_val + 1.5 * cov_miss, 3),
            "note": f"n={r['n_obs']} · bias={r.get('bias')}",
        })
    for b in benchmarks:
        obs, mod = b.get("observed"), b.get("h1_modeled")
        if obs is None or mod is None:
            continue
        rel_err = abs(mod - obs) / max(abs(obs), 1e-6)
        failed = b.get("h1_pass") is False or b.get("h2_pass") is False
        tensions.append({
            "kind": f"Benchmark ({b['role'] or 'external'})",
            "item": b["label"],
            "provenance": b["provenance"],
            "metric_str": f"obs={obs:.3g} vs H1={mod:.3g}" + (f" (H2={b['h2_modeled']:.3g})" if b.get("h2_modeled") is not None else ""),
            "severity": "HIGH" if failed else ("MED" if rel_err > 0.25 else "LOW"),
            "score": round((1.5 if failed else 0.0) + min(rel_err, 3.0), 3),
            "note": "FAILED benchmark replay — examine model structure, data regularity, or geographic transferability." if failed else "Within reported benchmark interval.",
        })
    tensions.sort(key=lambda x: (-x["score"], x["item"]))

    fp = cal.get("fitted_parameters") if isinstance(cal.get("fitted_parameters"), dict) else {}
    param_counts = {str(k): len(v) for k, v in fp.items() if isinstance(v, dict)}
    c_h1 = conv.get("H1") if isinstance(conv.get("H1"), dict) else {}
    c_h2 = conv.get("H2") if isinstance(conv.get("H2"), dict) else {}
    ess_h1, ess_h2 = _to_float(c_h1.get("ess")), _to_float(c_h2.get("ess"))
    rhat_h1, rhat_h2 = _to_float(c_h1.get("rhat_max")), _to_float(c_h2.get("rhat_max"))
    ess_ov = _to_float(cal.get("ess")) or _to_float(samp_conv.get("ess_min")) or (min(v for v in (ess_h1, ess_h2) if v is not None) if any(v is not None for v in (ess_h1, ess_h2)) else None)
    rhat_ov = _to_float(cal.get("rhat_max")) or _to_float(samp_conv.get("rhat_max")) or (max(v for v in (rhat_h1, rhat_h2) if v is not None) if any(v is not None for v in (rhat_h1, rhat_h2)) else None)
    started, hb = _to_float(state.get("started")), _to_float(state.get("heartbeat"))
    tot_sec = _to_float(meta.get("total_seconds"))
    elapsed_h = round(((hb or time.time()) - started) / 3600.0, 2) if started else (round(tot_sec / 3600.0, 2) if tot_sec else None)

    run_id = job_dir.name if job_dir is not None else app_dir.parent.name
    return {
        "job_id": run_id,
        "title": title or run_id,
        "vm_state": state.get("state") or meta.get("status") or ("sealed" if currently_sealed else "completed"),
        "elapsed_hours": elapsed_h,
        "vm_cost_usd": _to_float(cap.get("usd")),
        "vm_cap_usd": _to_float(cap.get("cap_usd")),
        "llm_cost_usd": _to_float(meta.get("total_cost_usd")),
        "active_stage": active_stage,
        "last_sync_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(newest_mt)) if newest_mt else time.strftime("%Y-%m-%d %H:%M:%S"),
        "seal_status": seal_status,
        "holdout_looks": holdout_looks,
        "param_counts": param_counts,
        "ess_summary": {"H1": ess_h1, "H2": ess_h2, "overall": ess_ov},
        "rhat_summary": {"H1": rhat_h1, "H2": rhat_h2, "overall": rhat_ov},
        "calibration_method": {
            "sampler": cal_m.get("sampler") or ((cal.get("sampler") or {}).get("method") if isinstance(cal.get("sampler"), dict) else None) or "Bayesian calibration",
            "likelihood": cal_m.get("likelihood") or "",
            "n_train_obs": cal_m.get("n_train_obs") or cal.get("n_train_obs"),
        },
        "ensemble_stacking": {
            "weights": ens.get("weights") if isinstance(ens.get("weights"), dict) else {},
            "regularized_weights": ens.get("regularized_weights") if isinstance(ens.get("regularized_weights"), dict) else {},
            "pseudo_bma_weights": ens.get("pseudo_bma_weights") if isinstance(ens.get("pseudo_bma_weights"), dict) else {},
            "member_lpd": ens.get("member_lpd") if isinstance(ens.get("member_lpd"), dict) else {},
            "stacked_lpd": _to_float(ens.get("stacked_lpd")),
            "effective_n_models": _to_float(ens.get("effective_n_models")),
            "ensemble_mode": ens.get("ensemble_mode") or "unknown",
            "stacking_reliability": ens.get("stacking_reliability") or "unknown",
            "method": ens.get("method") or "",
            "benchmark_pass_rates": ens.get("benchmark_pass_rates") if isinstance(ens.get("benchmark_pass_rates"), dict) else {},
        },
        "stages": stages,
        "traces": traces,
        "models": models,
        "likelihood_weights": lik_weights,
        "data_audit": data_audit,
        "data_inventory": data_inventory,
        "benchmarks": benchmarks,
        "tensions": tensions[:25],
        "tensions_total": len(tensions),
        "manifest_file_count": n_manifest,
        "fit_summary": fit_summary,
        "fit_series": series_map,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Calibration, Model Evolution &amp; Weighting Dashboard</title>
<style>
  :root { --bg:#f6f8fb; --card:#fff; --ink:#0f172a; --muted:#64748b; --border:#e2e8f0; --accent:#2563eb; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; background:var(--bg); color:var(--ink); line-height:1.45; }
  header { background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%); color:#fff; padding:18px 28px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px; border-bottom:3px solid var(--accent); }
  header h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.02em; }
  header .sub { font-size:12.5px; color:#cbd5e1; margin-top:3px; }
  .run-tabs { display:flex; gap:8px; flex-wrap:wrap; }
  .run-tab { background:rgba(255,255,255,0.1); color:#e2e8f0; border:1px solid rgba(255,255,255,0.2); padding:8px 14px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }
  .run-tab.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  main { max-width:1400px; margin:0 auto; padding:20px 24px 48px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(185px,1fr)); gap:12px; margin-bottom:18px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:13px 15px; }
  .kpi .lbl { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); font-weight:600; }
  .kpi .val { font-size:19px; font-weight:700; margin-top:4px; }
  .kpi .meta { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:18px; }
  @media (max-width:980px) { .grid-2 { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:18px; }
  .card h2 { margin:0 0 4px; font-size:15.5px; font-weight:700; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  .card .desc { font-size:12.5px; color:var(--muted); margin:0 0 12px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap; }
  .pill-ok { background:#dcfce7; color:#166534; } .pill-warn { background:#fef3c7; color:#92400e; }
  .pill-bad { background:#fee2e2; color:#991b1b; } .pill-blue { background:#dbeafe; color:#1e40af; }
  .pill-gray { background:#f1f5f9; color:#475569; }
  .controls { display:flex; flex-wrap:wrap; gap:10px 14px; align-items:center; margin-bottom:12px; padding:10px 12px; background:#f8fafc; border:1px solid var(--border); border-radius:8px; font-size:12.5px; }
  .controls label { display:inline-flex; align-items:center; gap:5px; font-weight:600; color:#334155; }
  .controls select { padding:4px 8px; border-radius:6px; border:1px solid #cbd5e1; background:#fff; font-size:12.5px; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--border); vertical-align:top; }
  th { background:#f8fafc; font-weight:600; color:#334155; font-size:11px; text-transform:uppercase; letter-spacing:0.03em; }
  tr.clickable { cursor:pointer; } tr.selected td { background:#eff6ff !important; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .bar-stack { display:flex; height:25px; border-radius:7px; overflow:hidden; background:#e2e8f0; margin:6px 0 8px; }
  .bar-seg { display:flex; align-items:center; justify-content:center; color:#fff; font-size:11px; font-weight:700; white-space:nowrap; overflow:hidden; padding:0 6px; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:#334155; margin:6px 0 10px; }
  .legend-item { display:inline-flex; align-items:center; gap:5px; }
  .swatch { width:11px; height:11px; border-radius:3px; display:inline-block; }
  .svg-wrap { position:relative; width:100%; overflow-x:auto; }
  .tooltip { position:fixed; pointer-events:none; background:rgba(15,23,42,0.95); color:#fff; padding:8px 10px; border-radius:7px; font-size:12px; line-height:1.4; box-shadow:0 4px 12px rgba(0,0,0,0.25); z-index:9999; display:none; max-width:300px; }
  .note-box { background:#eff6ff; border-left:3px solid var(--accent); padding:9px 12px; border-radius:6px; font-size:12.5px; color:#1e3a8a; margin-top:10px; }
  .stage-bar-row { display:grid; grid-template-columns:230px 1fr 125px; gap:10px; align-items:center; margin-bottom:6px; font-size:12px; }
  .stage-track { background:#f1f5f9; height:18px; border-radius:4px; overflow:hidden; }
  .stage-fill { height:100%; border-radius:4px; }
  .scroll-tbl { max-height:360px; overflow-y:auto; border:1px solid var(--border); border-radius:8px; }
  .small-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(275px,1fr)); gap:12px; margin-bottom:14px; }
  .mini-card { border:1px solid var(--border); border-radius:9px; padding:10px 11px; background:#fcfdff; cursor:pointer; }
  .mini-card:hover { border-color:var(--accent); } .mini-card.selected { border-color:var(--accent); background:#eff6ff; }
  .mini-hdr { display:flex; justify-content:space-between; align-items:baseline; font-size:12px; font-weight:700; margin-bottom:4px; gap:6px; }
  .mini-sub { font-size:11px; color:var(--muted); font-weight:500; }
  .subtabs { display:flex; gap:8px; margin-bottom:16px; border-bottom:2px solid var(--border); padding-bottom:8px; }
  .subtab { background:#fff; border:1px solid var(--border); color:#334155; padding:7px 14px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .subtab.active { background:#0f172a; color:#fff; border-color:#0f172a; }
  .search-inp { padding:5px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:12.5px; min-width:230px; }
  .col-chip { display:inline-block; background:#f1f5f9; color:#334155; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.5px; padding:1px 5px; border-radius:4px; margin:1px 2px 1px 0; }
  a.src-link { color:var(--accent); text-decoration:none; word-break:break-all; font-size:11.5px; }
  a.src-link:hover { text-decoration:underline; }
  pre.forensics { background:#0f172a; color:#e2e8f0; padding:14px; border-radius:8px; font-size:11.5px; overflow-x:auto; max-height:420px; white-space:pre-wrap; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Calibration, Model Evolution &amp; Weighting Dashboard</h1>
    <div class="sub" id="header-sub">Loading...</div>
  </div>
  <div class="run-tabs" id="run-tabs"></div>
</header>
<main id="app"></main>
<div class="tooltip" id="tooltip"></div>
<script>
const DATA = __PAYLOAD_JSON__;
const COLORS = ["#2563eb","#0d9488","#ea580c","#7c3aed","#d97706","#db2777","#0891b2","#4f46e5"];
const tip = document.getElementById("tooltip");
let currentTab = DATA.runs.length ? DATA.runs[0].job_id : "compare";
let currentSubView = "calib";
function fmt(v,d=3){ return (v===null||v===undefined||Number.isNaN(v))?"—":Number(v).toFixed(d); }
function fmtPct(v){ return (v===null||v===undefined||Number.isNaN(v))?"—":(Number(v)*100).toFixed(1)+"%"; }
function esc(s){ return String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }
let _TIPS = [];
function addTip(lines){ _TIPS.push(lines); return _TIPS.length - 1; }
function showTip(e, idx){
  const lines = _TIPS[idx];
  if (!lines) { tip.style.display="none"; return; }
  tip.textContent = "";
  lines.forEach(item => {
    const row = document.createElement("div");
    if (typeof item === "string") { row.textContent = item; }
    else {
      if (item.label) {
        const sp = document.createElement("span");
        if (item.color) sp.style.color = item.color;
        if (item.bold) sp.style.fontWeight = "700";
        sp.textContent = item.label;
        row.appendChild(sp);
      }
      if (item.text) {
        const sp2 = document.createElement("span");
        if (item.bold && !item.label) sp2.style.fontWeight = "700";
        sp2.textContent = item.text;
        row.appendChild(sp2);
      }
    }
    tip.appendChild(row);
  });
  tip.style.display="block";
  tip.style.left=Math.min(e.clientX+14,window.innerWidth-315)+"px";
  tip.style.top=Math.min(e.clientY+14,window.innerHeight-160)+"px";
}
function hideTip(){ tip.style.display="none"; }
document.addEventListener("mousemove", e => {
  const el = e.target && e.target.closest ? e.target.closest("[data-tip-idx]") : null;
  if (el) showTip(e, Number(el.getAttribute("data-tip-idx")));
  else hideTip();
});
document.addEventListener("mouseleave", hideTip);

function renderTabs(){
  document.getElementById("header-sub").textContent=`Scope: ${DATA.sweep_name} · Generated: ${DATA.generated_at}`;
  const box=document.getElementById("run-tabs"); box.innerHTML="";
  DATA.runs.forEach(r=>{ const b=document.createElement("button"); b.className="run-tab"+(currentTab===r.job_id?" active":""); b.textContent=r.title; b.onclick=()=>{currentTab=r.job_id;render();}; box.appendChild(b); });
  if(DATA.runs.length>1){ const b=document.createElement("button"); b.className="run-tab"+(currentTab==="compare"?" active":""); b.textContent="Side-by-Side Comparison"; b.onclick=()=>{currentTab="compare";render();}; box.appendChild(b); }
}

function makeLineChartSVG(seriesList, opts){
  const W=opts.width||620, H=opts.height||250, pad={l:54,r:18,t:18,b:36}, iw=W-pad.l-pad.r, ih=H-pad.t-pad.b;
  let xs=[], ys=[];
  seriesList.forEach(s=>s.pts.forEach(p=>{ if(Number.isFinite(p.x)&&Number.isFinite(p.y)){xs.push(p.x);ys.push(p.y);} }));
  if(opts.yRefs) opts.yRefs.forEach(r=>ys.push(r.y));
  if(!xs.length||!ys.length) return `<div style="padding:24px;color:#64748b;font-size:13px;">No trajectory points logged yet.</div>`;
  let xmin=Math.min(...xs), xmax=Math.max(...xs); if(xmin===xmax){xmin-=1;xmax+=1;}
  let ymin=opts.ymin!==undefined?opts.ymin:Math.min(...ys), ymax=opts.ymax!==undefined?opts.ymax:Math.max(...ys);
  if(opts.logY){ ymin=Math.max(0.5,ymin); ymax=Math.max(ymax*1.15,ymin*2); } else { const sp=ymax-ymin||1; if(opts.ymin===undefined) ymin=Math.max(0,ymin-0.05*sp); ymax+=0.08*sp; }
  const sx=x=>pad.l+((x-xmin)/(xmax-xmin))*iw;
  const sy=y=>opts.logY ? pad.t+ih-((Math.log10(Math.max(y,ymin))-Math.log10(ymin))/(Math.log10(ymax)-Math.log10(ymin)))*ih : pad.t+ih-((y-ymin)/(ymax-ymin))*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){
    const f=i/4, v=opts.logY?Math.pow(10,Math.log10(ymin)+f*(Math.log10(ymax)-Math.log10(ymin))):ymin+f*(ymax-ymin), yy=sy(v);
    svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/>`;
    svg+=`<text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${v>=100?Math.round(v):v.toFixed(v<2?2:1)}</text>`;
  }
  for(let i=0;i<=4;i++){ const v=xmin+(i/4)*(xmax-xmin); svg+=`<text x="${sx(v)}" y="${H-12}" text-anchor="middle" font-size="10.5" fill="#64748b">${Math.round(v)}</text>`; }
  svg+=`<text x="${pad.l+iw/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#475569">${esc(opts.xLabel||"")}</text>`;
  (opts.yRefs||[]).forEach(ref=>{ if(ref.y>=ymin&&ref.y<=ymax){ const yy=sy(ref.y); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="${ref.color}" stroke-dasharray="5,4" stroke-width="1.4"/><text x="${W-pad.r-4}" y="${yy-4}" text-anchor="end" font-size="10" font-weight="600" fill="${ref.color}">${esc(ref.label)}</text>`; }});
  seriesList.forEach((s,idx)=>{
    const col=s.color||COLORS[idx%COLORS.length];
    svg+=`<path d="${s.pts.map((p,i)=>`${i===0?"M":"L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.1"/>`;
    s.pts.forEach(p=>{ const tid=addTip(p.tipLines||[`${s.name}: (${p.x}, ${fmt(p.y,2)})`]); svg+=`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.3" fill="${col}" stroke="#fff" data-tip-idx="${tid}" style="cursor:pointer"/>`; });
  });
  return svg+`</svg>`;
}

function makeModelEvolutionSVG(models){
  const valid=models.filter(m=>m.train_wape!==null||m.rolling_wape!==null);
  if(!valid.length) return `<div style="padding:18px;color:#64748b">No model metrics available yet.</div>`;
  const W=720,H=250,pad={l:50,r:20,t:20,b:66},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const vals=[]; valid.forEach(m=>{ if(m.train_wape!=null) vals.push(Math.min(m.train_wape,4)); if(m.rolling_wape!=null) vals.push(Math.min(m.rolling_wape,4)); if(m.persistence_wape!=null) vals.push(m.persistence_wape); });
  const ymax=Math.max(...vals,1)*1.12, sy=v=>pad.t+ih-(Math.min(v,ymax)/ymax)*ih, gw=iw/valid.length, bw=Math.min(22,Math.max(8,gw*0.34));
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const v=(i/4)*ymax, yy=sy(v); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-6}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${v.toFixed(2)}</text>`; }
  const pers=valid.find(m=>m.persistence_wape!=null)?.persistence_wape;
  if(pers!=null&&pers<=ymax){ const yy=sy(pers); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/><text x="${W-pad.r-4}" y="${yy-4}" text-anchor="end" font-size="10" font-weight="600" fill="#dc2626">Persistence WAPE = ${pers.toFixed(2)}</text>`; }
  valid.forEach((m,i)=>{
    const cx=pad.l+(i+0.5)*gw;
    if(m.train_wape!=null){ const y=sy(m.train_wape), tid=addTip([{text:String(m.id),bold:true},`Train WAPE: ${fmt(m.train_wape,3)}`]); svg+=`<rect x="${(cx-bw-1.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1,pad.t+ih-y).toFixed(1)}" rx="3" fill="#2563eb" data-tip-idx="${tid}" style="cursor:pointer"/>`; }
    if(m.rolling_wape!=null){ const y=sy(m.rolling_wape), tid=addTip([{text:String(m.id),bold:true},`Rolling WAPE: ${fmt(m.rolling_wape,3)}`]); svg+=`<rect x="${(cx+1.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1,pad.t+ih-y).toFixed(1)}" rx="3" fill="#0d9488" data-tip-idx="${tid}" style="cursor:pointer"/>`; }
    svg+=`<text x="${cx.toFixed(1)}" y="${H-46}" text-anchor="end" transform="rotate(-30 ${cx.toFixed(1)} ${H-46})" font-size="10.5" fill="${m.winner?'#0f172a':'#475569'}" font-weight="${m.winner?'700':'400'}">${esc(m.id.slice(0,18))}</text>`;
  });
  return svg+`</svg>`;
}

function makeMiniChartSVG(series){
  const pts=series?.points||[]; if(!pts.length) return "";
  const W=275,H=108,pad={l:32,r:8,t:8,b:20},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b,ys=[];
  pts.forEach(p=>{ if(p.obs!=null)ys.push(p.obs); if(p.stacked!=null)ys.push(p.stacked); if(p.ci_high!=null)ys.push(p.ci_high); });
  const ymax=Math.max(...ys,1e-6)*1.1, sx=i=>pad.l+(pts.length===1?iw/2:(i/(pts.length-1))*iw), sy=v=>pad.t+ih-(Math.max(0,v)/ymax)*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block"><line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t+ih}" stroke="#e2e8f0"/>`;
  svg+=`<text x="${pad.l-4}" y="${pad.t+9}" text-anchor="end" font-size="9" fill="#64748b">${ymax>=100?Math.round(ymax):ymax.toFixed(ymax<2?2:0)}</text><text x="${pad.l-4}" y="${pad.t+ih}" text-anchor="end" font-size="9" fill="#64748b">0</text>`;
  svg+=`<text x="${pad.l}" y="${H-4}" font-size="8.5" fill="#64748b">${esc(pts[0].period)}</text><text x="${W-pad.r}" y="${H-4}" text-anchor="end" font-size="8.5" fill="#64748b">${esc(pts[pts.length-1].period)}</text>`;
  const ci=pts.map((p,i)=>({i,lo:p.ci_low,hi:p.ci_high})).filter(r=>r.lo!=null&&r.hi!=null);
  if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${sx(r.i).toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.18)"/>`; }
  const st=pts.map((p,i)=>({i,v:p.stacked})).filter(r=>r.v!=null);
  if(st.length>=2) svg+=`<path d="${st.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.v).toFixed(1)}`).join(" ")}" fill="none" stroke="#2563eb" stroke-width="1.8"/>`;
  const ob=pts.map((p,i)=>({i,v:p.obs})).filter(r=>r.v!=null);
  if(ob.length>=2) svg+=`<path d="${ob.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.v).toFixed(1)}`).join(" ")}" fill="none" stroke="#0f172a" stroke-width="1.2"/>`;
  ob.forEach(r=>{ svg+=`<circle cx="${sx(r.i).toFixed(1)}" cy="${sy(r.v).toFixed(1)}" r="${ob.length>35?1.5:2.3}" fill="#0f172a"/>`; });
  return svg+`</svg>`;
}

function makeFitExplorerSVG(series, opts){
  const pts=series?.points||[]; if(!pts.length) return `<div style="padding:24px;color:#64748b">Select a stream to plot.</div>`;
  const W=940,H=300,pad={l:58,r:22,t:18,b:44},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b, ty=v=>opts.sqrtY?Math.sqrt(Math.max(0,v)):v, ys=[];
  pts.forEach(p=>{ if(opts.showObs&&p.obs!=null)ys.push(ty(p.obs)); if(opts.showStacked){if(p.stacked!=null)ys.push(ty(p.stacked));if(p.ci_low!=null)ys.push(ty(p.ci_low));if(p.ci_high!=null)ys.push(ty(p.ci_high));} if(opts.showH1&&p.h1!=null)ys.push(ty(p.h1)); if(opts.showH2&&p.h2!=null)ys.push(ty(p.h2)); });
  if(!ys.length) return `<div style="padding:24px;color:#64748b">No finite points.</div>`;
  const ymax=Math.max(...ys)*1.08||1, sx=i=>pad.l+(pts.length===1?iw/2:(i/(pts.length-1))*iw), sy=v=>pad.t+ih-(ty(v)/ymax)*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const v=(i/4)*ymax, rv=opts.sqrtY?v*v:v, yy=pad.t+ih-(i/4)*ih; svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${rv>=100?Math.round(rv):rv.toFixed(rv<1?2:1)}</text>`; }
  const step=Math.max(1,Math.ceil(pts.length/10));
  pts.forEach((p,i)=>{ if(i%step===0||i===pts.length-1) svg+=`<text x="${sx(i).toFixed(1)}" y="${H-14}" text-anchor="middle" font-size="10.5" fill="#64748b">${esc(p.period)}</text>`; });
  if(opts.showStacked){ const ci=pts.map((p,i)=>({i,lo:p.ci_low,hi:p.ci_high})).filter(r=>r.lo!=null&&r.hi!=null); if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${sx(r.i).toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.16)"/>`; } }
  const addL=(k,c,dash,w)=>{ const v=pts.map((p,i)=>({i,val:p[k]})).filter(r=>r.val!=null); if(v.length>=2) svg+=`<path d="${v.map((r,j)=>`${j===0?"M":"L"}${sx(r.i).toFixed(1)},${sy(r.val).toFixed(1)}`).join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" ${dash?`stroke-dasharray="${dash}"`:""}/>`; };
  if(opts.showH1) addL("h1","#0d9488","5,3",1.9); if(opts.showH2) addL("h2","#ea580c","3,3",1.9); if(opts.showStacked) addL("stacked","#2563eb","",2.4); if(opts.showObs) addL("obs","#0f172a","",1.5);
  pts.forEach((p,i)=>{
    const lines=[{text:`Period ${p.period}`,bold:true}];
    if(p.obs!=null) lines.push({label:"Observed: ",text:fmt(p.obs,2),bold:true});
    if(p.stacked!=null) lines.push({label:"Stacked: ",color:"#93c5fd",bold:true,text:fmt(p.stacked,2)+(p.ci_low!=null&&p.ci_high!=null?` [${fmt(p.ci_low,1)}, ${fmt(p.ci_high,1)}]`:``)});
    if(p.h1!=null) lines.push({label:"H1: ",color:"#5eead4",text:fmt(p.h1,2)});
    if(p.h2!=null) lines.push({label:"H2: ",color:"#fdba74",text:fmt(p.h2,2)});
    const tid=addTip(lines);
    const yv=(opts.showObs&&p.obs!=null)?p.obs:p.stacked;
    if(yv!=null) svg+=`<circle cx="${sx(i).toFixed(1)}" cy="${sy(yv).toFixed(1)}" r="${pts.length>40?2.8:4.2}" fill="${opts.showObs&&p.obs!=null?'#0f172a':'#2563eb'}" stroke="#fff" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  });
  return svg+`</svg>`;
}

function renderWeightBar(obj, title){
  const e=Object.entries(obj||{}).filter(([,v])=>v!=null); if(!e.length) return "";
  const pal={H1:"#0d9488",H2:"#ea580c",H3:"#7c3aed"};
  return `<div style="margin-bottom:10px"><div style="font-size:12px;font-weight:600;color:#334155">${esc(title)}</div><div class="bar-stack">`+
    e.map(([k,v],i)=>{ const p=Math.max(0,Number(v)*100); return p<0.2?"":`<div class="bar-seg" style="width:${p.toFixed(1)}%;background:${pal[k]||COLORS[i%COLORS.length]}">${esc(k)} ${p.toFixed(1)}%</div>`; }).join("")+`</div></div>`;
}

function renderDataView(run){
  const inv = run.data_inventory || { files: [], claim_map: [], forensics_md: "" };
  const files = inv.files || [];
  const exts = ["ALL", ...new Set(files.map(f => f.ext.toUpperCase()))];
  const nCsv = files.filter(f => f.ext === "csv").length;
  const nPdf = files.filter(f => f.ext === "pdf").length;
  const nXml = files.filter(f => f.ext === "xml").length;
  const nLinked = files.filter(f => f.url).length;
  const dvState = { ext: "ALL", q: "", previewFile: "" };

  const pane = document.getElementById("subview-pane");
  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Total Gathered Files</div><div class="val">${files.length}</div><div class="meta">${nLinked} with direct clickable source URLs</div></div>
      <div class="kpi"><div class="lbl">Extracted CSV Tables</div><div class="val">${nCsv}</div><div class="meta">Structured tabular datasets in data_collected/</div></div>
      <div class="kpi"><div class="lbl">PDF &amp; Institutional Reports</div><div class="val">${nPdf}</div><div class="meta">Primary reports, bulletins &amp; economic docs</div></div>
      <div class="kpi"><div class="lbl">Scholarly XML Full-Text</div><div class="val">${nXml}</div><div class="meta">Open-access journal full-text &amp; tables</div></div>
    </div>
    <div class="card">
      <h2>Gathered &amp; Extracted Evidence Catalog (with Source Links)</h2>
      <p class="desc">Every file recorded in <code>data_collected/manifest.json</code> with its upstream source URL, extracted schema/row count, and provenance.${inv.sealed_redacted ? " <b>Holdout seal active:</b> CSV row previews and forensics notes are withheld until unlock." : " Click any CSV row to preview extracted sample rows."}</p>
      <div class="controls">
        <label>Type: <select id="dv-ext">${exts.map(e => `<option value="${esc(e)}">${esc(e)}</option>`).join("")}</select></label>
        <label>Search: <input class="search-inp" id="dv-q" placeholder="Filter by filename, source, column, or URL..." /></label>
        <span id="dv-count" style="color:#64748b;font-size:12px"></span>
      </div>
      <div id="dv-preview"></div>
      <div class="scroll-tbl" style="max-height:520px" id="dv-table"></div>
    </div>
    ${(inv.claim_map||[]).length ? `<div class="card">
      <h2>Claim-to-Data Evidence Mapping (<code>decision_contract.yaml</code>)</h2>
      <div class="scroll-tbl"><table>
        <thead><tr><th>Claim ID</th><th>Type</th><th>Statement</th><th>Mapped Data Files</th><th>References</th></tr></thead>
        <tbody>${inv.claim_map.map(c => `<tr>
          <td><b>${esc(c.claim_id)}</b></td>
          <td><span class="pill pill-blue">${esc(c.claim_type)}</span></td>
          <td style="font-size:12px">${esc(c.statement)}</td>
          <td>${(c.data_files||[]).map(f => `<span class="col-chip">${esc(f)}</span>`).join("") || "—"}</td>
          <td style="font-size:11px;color:#475569">${(c.bib_refs||[]).map(esc).join(", ") || "—"}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    ${inv.forensics_md ? `<div class="card">
      <h2>Stage 1 Data Forensics Report (<code>data_collected/data_forensics.md</code>)</h2>
      <details open><summary style="cursor:pointer;font-weight:600;font-size:13px;margin-bottom:8px">Toggle full forensics notes</summary>
      <pre class="forensics">${esc(inv.forensics_md)}</pre></details>
    </div>` : ""}
  `;

  function drawTable(){
    const ql = dvState.q.trim().toLowerCase();
    const flt = files.filter(f => {
      if (dvState.ext !== "ALL" && f.ext.toUpperCase() !== dvState.ext) return false;
      if (!ql) return true;
      return (f.filename + " " + f.source + " " + f.description + " " + f.url + " " + (f.cols||[]).join(" ")).toLowerCase().includes(ql);
    });
    document.getElementById("dv-count").textContent = `Showing ${flt.length} of ${files.length} files`;
    const pv = files.find(f => f.filename === dvState.previewFile);
    document.getElementById("dv-preview").innerHTML = (pv && (pv.preview_rows||[]).length) ? `<div class="note-box" style="margin:0 0 12px">
      <b>CSV Preview: <code>${esc(pv.filename)}</code></b> (${pv.n_rows} rows) — <a href="#" id="dv-close-pv" style="color:#1e40af">close</a>
      <div style="overflow-x:auto;margin-top:6px"><table style="background:#fff">
        <thead><tr>${(pv.cols||[]).slice(0,10).map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>
        <tbody>${pv.preview_rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>
    </div>` : "";
    const closeBtn = document.getElementById("dv-close-pv");
    if (closeBtn) closeBtn.onclick = e => { e.preventDefault(); dvState.previewFile = ""; drawTable(); };

    document.getElementById("dv-table").innerHTML = `<table>
      <thead><tr><th>File</th><th>Type</th><th class="num">Size / Rows</th><th>Source &amp; Link</th><th>Description &amp; Extracted Columns</th></tr></thead>
      <tbody>` + flt.map(f => `<tr class="${(f.preview_rows||[]).length ? 'clickable' : ''} ${f.filename===dvState.previewFile?'selected':''}" data-fn="${esc(f.filename)}">
        <td><b><code>${esc(f.filename)}</code></b><div style="font-size:10.5px;color:#64748b">sha256: ${esc(f.sha256 || "—")}${f.from_wayback ? ' · <span class="pill pill-warn">Wayback</span>' : ''}</div></td>
        <td><span class="pill ${f.ext==='csv'?'pill-ok':(f.ext==='pdf'?'pill-blue':'pill-gray')}">${esc(f.ext.toUpperCase())}</span></td>
        <td class="num">${f.size_kb != null ? f.size_kb + " KB" : "—"}${f.n_rows != null ? `<div style="font-size:11px;color:#0f172a"><b>${f.n_rows}</b> rows</div>` : ""}</td>
        <td style="max-width:260px"><div style="font-weight:600;font-size:12px">${esc(f.source || "—")}</div>${f.url ? `<a class="src-link" href="${esc(f.url)}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()">${esc(f.url)}</a>` : `<span style="font-size:11px;color:#94a3b8">No URL recorded</span>`}</td>
        <td><div style="font-size:11.5px;color:#334155">${esc(f.description || "—")}</div>${(f.cols||[]).length ? `<div style="margin-top:3px">${f.cols.slice(0,8).map(c => `<span class="col-chip">${esc(c)}</span>`).join("")}${f.cols.length > 8 ? `<span class="col-chip">+${f.cols.length - 8}</span>` : ""}</div>` : ""}</td>
      </tr>`).join("") + `</tbody></table>`;
    document.querySelectorAll("#dv-table tr[data-fn]").forEach(tr => {
      tr.onclick = () => {
        const fn = tr.getAttribute("data-fn");
        const hit = files.find(x => x.filename === fn);
        if (hit && (hit.preview_rows||[]).length) { dvState.previewFile = (dvState.previewFile === fn ? "" : fn); drawTable(); }
      };
    });
  }
  document.getElementById("dv-ext").onchange = e => { dvState.ext = e.target.value; drawTable(); };
  document.getElementById("dv-q").oninput = e => { dvState.q = e.target.value; drawTable(); };
  drawTable();
}

function renderRun(run){
  _TIPS = [];
  const ens=run.ensemble_stacking||{}, essOv=run.ess_summary?.overall, rhatOv=run.rhat_summary?.overall;
  const ensTxt=Object.entries(ens.weights||{}).map(([k,v])=>`${k} ${(Number(v)*100).toFixed(0)}%`).join(" / ")||"Pending";
  document.getElementById("app").innerHTML=`
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Stage &amp; State</div><div class="val" style="font-size:15px">${esc(run.active_stage)}</div><div class="meta">${esc(run.vm_state)} · ${esc(run.last_sync_local)}</div></div>
      <div class="kpi"><div class="lbl">Elapsed &amp; Cost</div><div class="val">${run.elapsed_hours!=null?run.elapsed_hours+"h":"—"}</div><div class="meta">${run.vm_cost_usd!=null?`VM $${fmt(run.vm_cost_usd,2)} · `:""}LLM $${fmt(run.llm_cost_usd,2)}</div></div>
      <div class="kpi"><div class="lbl">Posterior ESS</div><div class="val">${fmt(essOv,1)} ${essOv!=null?(essOv>=200?'<span class="pill pill-ok">PASS</span>':'<span class="pill pill-warn">LOW</span>'):""}</div><div class="meta">H1: ${fmt(run.ess_summary?.H1,1)} · H2: ${fmt(run.ess_summary?.H2,1)}</div></div>
      <div class="kpi"><div class="lbl">Max R-hat &amp; Dim</div><div class="val">${fmt(rhatOv,4)}</div><div class="meta">${Object.entries(run.param_counts||{}).map(([k,v])=>esc(k)+":"+esc(v)+"D").join(" · ")||"—"}</div></div>
      <div class="kpi"><div class="lbl">Ensemble Split</div><div class="val" style="font-size:16px">${esc(ensTxt)}</div><div class="meta">${esc(ens.ensemble_mode)} · ${esc(ens.stacking_reliability)}</div></div>
      <div class="kpi"><div class="lbl">Holdout Seal</div><div class="val" style="font-size:16px">${esc(run.seal_status)} <span class="pill pill-blue">looks=${run.holdout_looks}</span></div><div class="meta">Holdout rows hidden while sealed</div></div>
    </div>
    <div class="subtabs">
      <button class="subtab ${currentSubView==='calib'?'active':''}" id="btn-sv-calib">Calibration, Models &amp; Weighting</button>
      <button class="subtab ${currentSubView==='data'?'active':''}" id="btn-sv-data">Data View (${run.manifest_file_count||0} Gathered &amp; Extracted Files)</button>
    </div>
    <div id="subview-pane"></div>`;
  document.getElementById("btn-sv-calib").onclick = () => { currentSubView = "calib"; renderRun(run); };
  document.getElementById("btn-sv-data").onclick = () => { currentSubView = "data"; renderRun(run); };
  if (currentSubView === "data") { renderDataView(run); return; }
  document.getElementById("subview-pane").innerHTML=`
    <div class="card">
      <h2>1. Fitting Progression Over Time <span class="pill pill-blue">${run.stages.length} stages · ${run.traces.length} SMC/AMIS trajectories</span></h2>
      <div id="stage-timeline"></div>
      <div class="grid-2" style="margin-top:12px;margin-bottom:0">
        <div><div style="font-size:13px;font-weight:700">Tempered SMC (β: 0 → 1 vs Evaluations)</div><div class="legend" id="smc-legend"></div><div class="svg-wrap" id="smc-chart"></div></div>
        <div><div style="font-size:13px;font-weight:700">AMIS ESS Trajectory (Log Scale)</div><div class="legend" id="amis-legend"></div><div class="svg-wrap" id="amis-chart"></div></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>2A. Data-Stream Likelihood Weighting</h2><div id="lik-weight-bar"></div><div id="lik-weight-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>2B. Final Model Ensemble Weighting</h2><div id="ens-weight-bars"></div><div id="ens-weight-meta"></div></div>
    </div>
    <div class="card">
      <h2>3. Model Evolution (Prototypes → Full Hypotheses → Stacked Ensemble)</h2>
      <div class="legend"><span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Train WAPE</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>Rolling WAPE</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Persistence Baseline</span></div>
      <div class="svg-wrap" id="model-evol-chart"></div><div class="scroll-tbl" style="margin-top:12px" id="model-evol-table"></div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>4A. Collected vs. Fitted Data Audit <span class="pill pill-gray">${run.manifest_file_count||0} manifest files</span></h2><div id="data-audit-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>4B. External Benchmark Replay</h2><div class="scroll-tbl" id="benchmark-table"></div></div>
    </div>
    <div class="card">
      <h2>4C. Hardest-to-Fit Data &amp; Cross-Stream Tension Ranking <span class="pill pill-warn">Data Regularity &amp; Transferability</span></h2>
      <p class="desc">Ranks fitted streams and external benchmarks from highest discrepancy / failed replay to lowest to highlight potential data-reliability issues, model misspecification, or geographic-transferability tensions.</p>
      <div class="scroll-tbl" id="tension-table"></div>
    </div>
    <div class="card">
      <h2>5. All Fitted Data Streams — Multi-Panel Overview &amp; Interactive Explorer</h2>
      <div class="small-grid" id="small-multiples"></div>
      <div class="controls" id="fit-controls"></div>
      <div class="legend"><span class="legend-item"><span class="swatch" style="background:#0f172a"></span>Observed</span><span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Stacked + 95% CI</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>H1</span><span class="legend-item"><span class="swatch" style="background:#ea580c"></span>H2</span></div>
      <div class="svg-wrap" id="fit-chart"></div><div class="scroll-tbl" style="margin-top:12px" id="fit-table"></div>
    </div>`;

  const maxSec=Math.max(...run.stages.map(s=>s.seconds||0),60);
  document.getElementById("stage-timeline").innerHTML=run.stages.map(s=>`<div class="stage-bar-row"><div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(s.stage)}">${esc(s.stage)}</div><div class="stage-track"><div class="stage-fill" style="width:${Math.max(2,Math.min(100,((s.seconds||0)/maxSec)*100)).toFixed(1)}%;background:${s.active?'#d97706':(s.stage.includes('lab')?'#7c3aed':'#2563eb')}"></div></div><div class="num" style="color:#475569">${((s.seconds||0)/60).toFixed(1)}m · ${s.cost_usd!=null?'$'+s.cost_usd.toFixed(2):'live'}</div></div>`).join("");

  const smcR=run.traces.filter(t=>t.kind==="smc").slice(-6), amisR=run.traces.filter(t=>t.kind==="amis").slice(-8);
  document.getElementById("smc-legend").innerHTML=smcR.map((t,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(t.label)}</span>`).join("");
  document.getElementById("smc-chart").innerHTML=makeLineChartSVG(smcR.map((t,i)=>({name:t.label,color:COLORS[i%COLORS.length],pts:t.points.map(p=>({x:p.evals,y:p.beta,tipLines:[{text:String(t.label),bold:true},`Temp ${p.temp}: β=${p.beta.toFixed(4)}`,`Acc=${(p.acc*100).toFixed(1)}% · evals=${p.evals}`]}))})),{xLabel:"SMC Evals",ymin:0,ymax:1.05,yRefs:[{y:1,label:"β=1.0",color:"#16a34a"}]});
  document.getElementById("amis-legend").innerHTML=amisR.map((t,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(t.label)}</span>`).join("");
  document.getElementById("amis-chart").innerHTML=makeLineChartSVG(amisR.map((t,i)=>({name:t.label,color:COLORS[i%COLORS.length],pts:t.points.map(p=>({x:p.step,y:Math.max(0.8,p.ess),tipLines:[{text:String(t.label),bold:true},`Step ${p.step}: ESS=${p.ess.toFixed(1)}`]}))})),{xLabel:"AMIS Step",logY:true,ymin:0.8,yRefs:[{y:200,label:"ESS=200 gate",color:"#dc2626"},{y:1000,label:"ESS=1000 target",color:"#16a34a"}]});

  const lw=run.likelihood_weights||[];
  if(lw.length){
    document.getElementById("lik-weight-bar").innerHTML=`<div class="bar-stack">`+lw.map((s,i)=>`<div class="bar-seg" style="width:${Math.max(4,s.share_pct)}%;background:${COLORS[i%COLORS.length]}">${s.share_pct>=10?s.share_pct+"%":""}</div>`).join("")+`</div>`;
    document.getElementById("lik-weight-table").innerHTML=`<table><thead><tr><th>Stream</th><th class="num">n_obs</th><th>Transform</th><th class="num">n_eff</th><th class="num">Share</th></tr></thead><tbody>`+lw.map((s,i)=>`<tr><td><span class="swatch" style="background:${COLORS[i%COLORS.length]};margin-right:6px"></span><b>${esc(s.stream)}</b><div style="font-size:11px;color:#64748b">${esc(s.note)}</div></td><td class="num">${s.n_obs}</td><td>${esc(s.transform)}${s.obs_sd!=null?`<div style="font-size:11px;color:#64748b">sd=${s.obs_sd}</div>`:""}</td><td class="num"><b>${s.n_eff_units}</b></td><td class="num"><b>${s.share_pct}%</b></td></tr>`).join("")+`</tbody></table>`;
  }
  document.getElementById("ens-weight-bars").innerHTML=renderWeightBar(ens.weights,"Final Stacking Weights")+renderWeightBar(ens.regularized_weights,"Regularized Weights")+renderWeightBar(ens.pseudo_bma_weights,"Pseudo-BMA Weights");
  const mlpd=ens.member_lpd||{}, bpr=ens.benchmark_pass_rates||{};
  document.getElementById("ens-weight-meta").innerHTML=`<table><thead><tr><th>Member</th><th class="num">Weight</th><th class="num">LPD</th><th class="num">Bench Pass</th></tr></thead><tbody>`+
    Object.keys(ens.weights||mlpd||{}).map(h=>`<tr><td><b>${esc(h)}</b></td><td class="num"><b>${fmtPct(ens.weights?.[h])}</b></td><td class="num">${fmt(mlpd[h],2)}</td><td class="num">${bpr[h]!=null?fmtPct(bpr[h]):"—"}</td></tr>`).join("")+
    `<tr style="background:#f8fafc"><td><b>Stacked</b></td><td class="num">eff_N=${fmt(ens.effective_n_models,2)}</td><td class="num"><b>${fmt(ens.stacked_lpd,2)}</b></td><td class="num">${esc(ens.stacking_reliability)}</td></tr></tbody></table>`+
    (ens.method?`<div class="note-box"><b>Method:</b> ${esc(ens.method)}</div>`:"");

  document.getElementById("model-evol-chart").innerHTML=makeModelEvolutionSVG(run.models);
  document.getElementById("model-evol-table").innerHTML=`<table><thead><tr><th>Model</th><th>Phase</th><th class="num">Train WAPE</th><th class="num">Roll WAPE</th><th class="num">R²</th><th class="num">ESS</th><th class="num">R-hat</th><th class="num">LPD</th><th>Notes</th></tr></thead><tbody>`+
    run.models.map(m=>`<tr style="${m.winner?'background:#eff6ff':''}"><td><b>${esc(m.id)}</b></td><td>${esc(m.phase)}</td><td class="num">${fmt(m.train_wape,3)}</td><td class="num">${fmt(m.rolling_wape,3)}</td><td class="num">${fmt(m.train_r2,3)}</td><td class="num">${fmt(m.ess,1)}</td><td class="num">${fmt(m.rhat,4)}</td><td class="num">${fmt(m.member_lpd,2)}</td><td style="font-size:11.5px">${esc(m.desc)}${(m.failures||[]).map(f=>` <span class="pill pill-warn">${esc(f)}</span>`).join("")}</td></tr>`).join("")+`</tbody></table>`;

  const sp=st=>st==="COLLECTED"?`<span class="pill pill-blue">COLLECTED</span>`:(st==="NONE_COLLECTED"?`<span class="pill pill-warn">NONE</span>`:`<span class="pill pill-gray">${esc(st)}</span>`);
  document.getElementById("data-audit-table").innerHTML=(run.data_audit||[]).length?`<table><thead><tr><th>Category</th><th class="num">Files</th><th>Status</th><th>Details</th></tr></thead><tbody>`+run.data_audit.map(a=>`<tr><td><b>${esc(a.category)}</b></td><td class="num">${a.n_files}</td><td>${sp(a.status)}</td><td style="font-size:11.5px;color:#334155">${esc(a.detail)}</td></tr>`).join("")+`</tbody></table>`:`<div style="color:#64748b">No manifest files found.</div>`;
  document.getElementById("benchmark-table").innerHTML=(run.benchmarks||[]).length?`<table><thead><tr><th>Benchmark</th><th>Role</th><th class="num">Obs</th><th class="num">H1</th><th class="num">H2</th></tr></thead><tbody>`+run.benchmarks.map(b=>`<tr><td><b>${esc(b.label)}</b></td><td><span class="pill pill-gray">${esc(b.role)}</span></td><td class="num"><b>${fmt(b.observed,3)}</b></td><td class="num">${fmt(b.h1_modeled,3)} ${b.h1_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h1_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td><td class="num">${fmt(b.h2_modeled,3)} ${b.h2_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h2_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No benchmark replays logged.</div>`;
  document.getElementById("tension-table").innerHTML=(run.tensions||[]).length?`<table><thead><tr><th>Tension</th><th>Item</th><th>Provenance</th><th>Discrepancy</th><th>Diagnostic</th></tr></thead><tbody>`+run.tensions.map(t=>`<tr><td><span class="pill ${t.severity==='HIGH'?'pill-bad':(t.severity==='MED'?'pill-warn':'pill-ok')}">${esc(t.severity)}</span></td><td><b>${esc(t.item)}</b><div style="font-size:10.5px;color:#64748b">${esc(t.kind)}</div></td><td><span class="pill pill-blue">${esc(t.provenance)}</span></td><td><b>${esc(t.metric_str)}</b></td><td style="font-size:11.5px;color:#334155">${esc(t.note)}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No tension diagnostics computed yet.</div>`;

  const summary=run.fit_summary||[], splits=["ALL",...new Set(summary.map(r=>r.split))], metrics=["ALL",...new Set(summary.map(r=>r.metric))];
  const pref=[...summary.filter(r=>r.split.includes("native")),...summary.filter(r=>r.split==="train"),...summary.filter(r=>r.split.includes("holdout")),...summary.filter(r=>r.split.startsWith("rolling"))];
  const seenP=new Set(), gridOrder=pref.filter(r=>{if(seenP.has(r.id))return false;seenP.add(r.id);return true;});
  const ui={split:"ALL",metric:"ALL",selectedId:gridOrder[0]?.id||summary[0]?.id||"",showObs:true,showStacked:true,showH1:true,showH2:true,sqrtY:false};
  function drawFit(){
    document.getElementById("small-multiples").innerHTML=gridOrder.slice(0,15).map(r=>`<div class="mini-card ${r.id===ui.selectedId?'selected':''}" data-mini="${esc(r.id)}"><div class="mini-hdr"><span>${esc(r.metric)} [${esc(r.stratum)}]</span><span class="mini-sub">${esc(r.split)} · n=${r.n_obs}</span></div>${makeMiniChartSVG(run.fit_series[r.id])}<div class="mini-sub" style="display:flex;justify-content:space-between"><span>WAPE: <b>${fmt(r.wape_stacked,2)}</b></span><span>95% CI: <b>${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}</b></span></div></div>`).join("");
    document.querySelectorAll("#small-multiples [data-mini]").forEach(el=>{el.onclick=()=>{ui.selectedId=el.getAttribute("data-mini");drawFit();};});
    const flt=summary.filter(r=>(ui.split==="ALL"||r.split===ui.split)&&(ui.metric==="ALL"||r.metric===ui.metric));
    if(flt.length&&!flt.some(r=>r.id===ui.selectedId)) ui.selectedId=flt[0].id;
    document.getElementById("fit-controls").innerHTML=`
      <label>Split: <select id="s-sp">${splits.map(s=>`<option value="${esc(s)}" ${s===ui.split?'selected':''}>${esc(s)}</option>`).join("")}</select></label>
      <label>Metric: <select id="s-me">${metrics.map(m=>`<option value="${esc(m)}" ${m===ui.metric?'selected':''}>${esc(m)}</option>`).join("")}</select></label>
      <label>Stream: <select id="s-st">${flt.map(r=>`<option value="${esc(r.id)}" ${r.id===ui.selectedId?'selected':''}>${esc(r.split)} · ${esc(r.metric)} [${esc(r.stratum)}] (n=${r.n_obs})</option>`).join("")}</select></label>
      <label><input type="checkbox" id="c-ob" ${ui.showObs?'checked':''}/> Obs</label>
      <label><input type="checkbox" id="c-st" ${ui.showStacked?'checked':''}/> Stacked+CI</label>
      <label><input type="checkbox" id="c-h1" ${ui.showH1?'checked':''}/> H1</label>
      <label><input type="checkbox" id="c-h2" ${ui.showH2?'checked':''}/> H2</label>
      <label><input type="checkbox" id="c-sq" ${ui.sqrtY?'checked':''}/> √Y</label>`;
    document.getElementById("s-sp").onchange=e=>{ui.split=e.target.value;drawFit();};
    document.getElementById("s-me").onchange=e=>{ui.metric=e.target.value;drawFit();};
    document.getElementById("s-st").onchange=e=>{ui.selectedId=e.target.value;drawFit();};
    document.getElementById("c-ob").onchange=e=>{ui.showObs=e.target.checked;drawFit();};
    document.getElementById("c-st").onchange=e=>{ui.showStacked=e.target.checked;drawFit();};
    document.getElementById("c-h1").onchange=e=>{ui.showH1=e.target.checked;drawFit();};
    document.getElementById("c-h2").onchange=e=>{ui.showH2=e.target.checked;drawFit();};
    document.getElementById("c-sq").onchange=e=>{ui.sqrtY=e.target.checked;drawFit();};
    document.getElementById("fit-chart").innerHTML=makeFitExplorerSVG(run.fit_series[ui.selectedId],ui);
    document.getElementById("fit-table").innerHTML=`<table><thead><tr><th>Split</th><th>Metric</th><th>Stratum</th><th class="num">n</th><th class="num">Obs Mean</th><th class="num">Stacked WAPE</th><th class="num">H1 WAPE</th><th class="num">H2 WAPE</th><th class="num">95% CI</th><th class="num">Bias</th></tr></thead><tbody>`+
      flt.map(r=>`<tr class="clickable ${r.id===ui.selectedId?'selected':''}" data-sid="${esc(r.id)}"><td><span class="pill pill-blue">${esc(r.split)}</span></td><td><b>${esc(r.metric)}</b></td><td>${esc(r.stratum)}</td><td class="num">${r.n_obs}</td><td class="num">${fmt(r.obs_mean,2)}</td><td class="num"><b>${fmt(r.wape_stacked,3)}</b></td><td class="num">${fmt(r.wape_h1,3)}</td><td class="num">${fmt(r.wape_h2,3)}</td><td class="num">${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}</td><td class="num">${fmt(r.bias,2)}</td></tr>`).join("")+`</tbody></table>`;
    document.querySelectorAll("#fit-table [data-sid]").forEach(tr=>{tr.onclick=()=>{ui.selectedId=tr.getAttribute("data-sid");drawFit();};});
  }
  drawFit();
}

function renderCompare(){
  document.getElementById("app").innerHTML=`<div class="card"><h2>Side-by-Side Run Comparison</h2><table><thead><tr><th>Run</th><th>Stage</th><th class="num">Elapsed</th><th class="num">Params</th><th class="num">ESS (H1/H2)</th><th class="num">Max R-hat</th><th>Ensemble Split</th></tr></thead><tbody>`+
    DATA.runs.map(r=>`<tr><td><b>${esc(r.title)}</b></td><td><span class="pill pill-blue">${esc(r.active_stage)}</span></td><td class="num">${r.elapsed_hours??"—"}h</td><td class="num">${Object.entries(r.param_counts||{}).map(([k,v])=>esc(k)+":"+esc(v)+"D").join(", ")||"—"}</td><td class="num"><b>${fmt(r.ess_summary?.H1,1)}</b> / ${fmt(r.ess_summary?.H2,1)}</td><td class="num">${fmt(r.rhat_summary?.overall,4)}</td><td><b>${Object.entries(r.ensemble_stacking?.weights||{}).map(([k,v])=>`${esc(k)}: ${(Number(v)*100).toFixed(1)}%`).join(" / ")||"—"}</b></td></tr>`).join("")+`</tbody></table></div>`;
}
function render(){ renderTabs(); if(currentTab==="compare") renderCompare(); else { const r=DATA.runs.find(x=>x.job_id===currentTab)||DATA.runs[0]; if(r) renderRun(r); } }
render();
</script>
</body>
</html>
"""


def _write_html(payload: dict[str, Any], out_path: Path) -> Path:
    parent = out_path.parent
    if parent.is_symlink():
        raise ValueError(f"Refusing to write calibration dashboard through symlinked directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise ValueError(f"Refusing to write calibration dashboard through symlinked directory: {parent}")
    if out_path.is_symlink():
        out_path.unlink()
    clean_json = (
        json.dumps(_sanitize_json(payload), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    html = _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", clean_json)
    fd, tmp_name = tempfile.mkstemp(prefix=".calib_dash_", suffix=".tmp", dir=str(parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(html)
        os.replace(str(tmp_p), str(out_path))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return out_path


def build_critic_diagnostic_digest(
    app_dir: str | Path,
    *,
    log_dir: str | Path | None = None,
    seal_ledger: dict[str, Any] | None = None,
    max_chars: int = 3800,
) -> str:
    """Build a compact (~2-3 KB), holdout-seal-safe orientation index for Stage-2a critics & G1 autopsy.

    Intentionally framed as a lightweight starting pointer — never a closed checklist — reporting total counts
    and explicit raw-file paths so the critic inspects workspace files directly for unexpected signals.
    """
    payload = extract_workspace_payload(
        Path(app_dir),
        log_dir=(Path(log_dir) if log_dir is not None else None),
        seal_ledger=seal_ledger,
    )
    all_traces = payload.get("traces") or []
    all_smc = [
        {
            "label": t["label"],
            "n_temps": len(t["points"]),
            "beta_end": round(float(t["points"][-1]["beta"]), 4),
            "acc_end": round(float(t["points"][-1]["acc"]), 3),
            "evals": int(t["points"][-1]["evals"]),
        }
        for t in all_traces
        if t.get("kind") == "smc" and t.get("points")
    ]
    all_amis = [
        {
            "label": t["label"],
            "ess_path": [round(float(p["ess"]), 1) for p in t["points"][-10:]],
        }
        for t in all_traces
        if t.get("kind") == "amis" and t.get("points")
    ]
    all_lik = payload.get("likelihood_weights") or []
    all_tens = payload.get("tensions") or []
    compact = {
        "seal_status": payload.get("seal_status"),
        "holdout_looks": payload.get("holdout_looks"),
        "raw_workspace_pointers": [
            "output/calibration.json",
            "output/calibration_fit.csv",
            "data_collected/manifest.json",
            "data_collected/data_forensics.md",
            "decision_contract.yaml",
            "model/",
        ],
        "counts": {
            "manifest_files": payload.get("manifest_file_count"),
            "fitted_streams_total": len(payload.get("fit_summary") or []),
            "likelihood_streams_total": len(all_lik),
            "benchmarks_total": len(payload.get("benchmarks") or []),
            "tensions_total": payload.get("tensions_total", len(all_tens)),
            "smc_traces_total": len(all_smc),
            "amis_traces_total": len(all_amis),
        },
        "data_inventory_summary": [
            {"category": a["category"], "n_files": a["n_files"], "status": a["status"]}
            for a in (payload.get("data_audit") or [])
        ],
        "likelihood_weights_preview": [
            {"stream": w["stream"], "n_obs": w["n_obs"], "n_eff": w["n_eff_units"], "share_pct": w["share_pct"]}
            for w in all_lik[:6]
        ],
        "ensemble_weights": (payload.get("ensemble_stacking") or {}).get("weights") or {},
        "cross_stream_tensions_preview": [
            {"severity": t["severity"], "item": t["item"], "provenance": t["provenance"], "discrepancy": t["metric_str"]}
            for t in all_tens[:8]
        ],
        "recent_smc_traces": all_smc[-4:],
        "recent_amis_traces": all_amis[-5:],
    }
    raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)
    if len(raw) > max_chars:
        compact["cross_stream_tensions_preview"] = compact["cross_stream_tensions_preview"][:5]
        compact["recent_amis_traces"] = compact["recent_amis_traces"][-3:]
        raw = json.dumps(_sanitize_json(compact), indent=2, allow_nan=False)[:max_chars]
    return (
        "\n\n## Host Workspace Orientation Index (Optional Starting Glance)\n"
        "This compact index summarizes selected counts and previews from the workspace — it is NOT a complete view "
        "or a closed checklist. Inspect the raw workspace files directly (`output/calibration.json`, "
        "`output/calibration_fit.csv`, `data_collected/manifest.json`, `data_collected/data_forensics.md`, `model/`) "
        "and pursue any unexpected structural, mechanistic, statistical, or data-quality signals you discover beyond what appears here:\n"
        f"```json\n{raw}\n```\n"
    )


def render_calibration_dashboard(
    app_dir: str | Path,
    *,
    log_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    title: str | None = None,
    seal_ledger: dict[str, Any] | None = None,
) -> Path:
    """Render a standalone human-facing calibration dashboard HTML for a single workspace."""
    app_p = Path(app_dir)
    log_p = Path(log_dir) if log_dir is not None else None
    run = extract_workspace_payload(app_p, log_dir=log_p, title=title, seal_ledger=seal_ledger)
    payload = {
        "sweep_name": title or app_p.parent.name or app_p.name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "runs": [run],
    }
    target = Path(out_path) if out_path is not None else (app_p / "output" / "calibration_dashboard.html")
    return _write_html(payload, target)


def render_sweep_calibration_dashboard(sweep_dir: str | Path, *, out_path: str | Path) -> Path:
    """Render a multi-run comparative calibration dashboard from a sweep directory (`vm_jobs/*/*`)."""
    sw_p = Path(sweep_dir)
    vm_jobs = sw_p / "vm_jobs"
    job_dirs = sorted(p for p in vm_jobs.glob("*/*") if p.is_dir() and (p / "out" / "app").is_dir())
    runs = [
        extract_workspace_payload(jd / "out" / "app", log_dir=jd / "out" / "v3_logs", job_dir=jd)
        for jd in job_dirs
    ]
    payload = {
        "sweep_name": sw_p.name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "runs": runs,
    }
    return _write_html(payload, Path(out_path))


def main() -> int:
    ap = argparse.ArgumentParser(description="Render standalone interactive calibration HTML dashboard.")
    ap.add_argument("--app-dir", type=Path, default=None, help="Single workspace app_dir")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional v3_logs directory for single workspace")
    ap.add_argument("--sweep-dir", type=Path, default=None, help="Multi-run sweep directory containing vm_jobs/")
    ap.add_argument("--out", type=Path, default=None, help="Output HTML path")
    args = ap.parse_args()
    if args.sweep_dir is not None:
        out = args.out or (args.sweep_dir / "calibration_dashboard.html")
        res = render_sweep_calibration_dashboard(args.sweep_dir, out_path=out)
    elif args.app_dir is not None:
        res = render_calibration_dashboard(args.app_dir, log_dir=args.log_dir, out_path=args.out)
    else:
        ap.error("Provide either --app-dir or --sweep-dir")
    print(f"WROTE {res} ({round(res.stat().st_size / 1024, 1)} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
