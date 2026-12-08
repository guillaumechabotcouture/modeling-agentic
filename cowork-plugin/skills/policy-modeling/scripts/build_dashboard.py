#!/usr/bin/env python3
"""Build a self-contained, zero-CDN Progressive 5-Step Confidence Modeling Workbench HTML5 file.

Guides reviewers progressively from reality to decision without overwhelming them with raw JSON/YAML:
  Step 1. Empirical Reality & Data Forensics (raw observed series, dataset provenance, forensics)
  Step 2. Model Mechanism & Biological Grounding (architecture, trial/benchmark forest plot, identifiability)
  Step 3. Calibration & Out-of-Sample Trust Gate (credibility verdict, multi-stream small multiples, rolling-origin, stacking)
  Step 4. Policy Impact & Decision Stress-Test (epidemiological impact BEFORE dollars, CE frontier, live WTP/budget/H1-H2 sliders)
  Step 5. Figures Gallery & Technical Audit (lightbox PNGs, critique steering triage, verifier gate, telemetry & raw contract)

Zero external CDN dependencies — renders offline in any browser and natively inside Claude Desktop
Cowork's interactive HTML Artifact side panel.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

_HYP_SUFFIX_RE = re.compile(r"(__?h\d+|__?hyp_?\d+)$", re.I)
_UNIT_SUFFIXES: tuple[tuple[str, str], ...] = (
    (r"_pct$", " (%)"),
    (r"_percent$", " (%)"),
    (r"_usd$", " (US$)"),
    (r"_days$", " (days)"),
    (r"_months$", " (months)"),
    (r"_years$", " (years)"),
    (r"_or$", " (OR)"),
    (r"_rr$", " (RR)"),
    (r"_rate$", " rate"),
    (r"_ratio$", " ratio"),
)
_ACRONYMS: set[str] = {
    "ci", "pi", "ui", "ceac", "ceaf", "evpi", "nmb", "icer", "daly", "dalys",
    "qaly", "qalys", "wtp", "who", "dhs", "rct", "psa", "ess", "od", "or",
    "rr", "ve", "wape", "mape", "rmse", "h1", "h2", "h3",
}


def _humanize(slug: str) -> str:
    s = str(slug or "").strip()
    if not s:
        return ""
    suffix = ""
    low = s.lower()
    for pat, repl in _UNIT_SUFFIXES:
        if re.search(pat, low):
            s = re.sub(pat, "", s, flags=re.I)
            suffix = repl
            break
    tokens = [t for t in re.split(r"[_\s]+", s) if t]
    out: list[str] = []
    for i, tok in enumerate(tokens):
        tl = tok.lower()
        if tl in _ACRONYMS:
            out.append(tl.upper())
        elif i == 0:
            out.append(tok.capitalize())
        else:
            out.append(tok.lower() if tok.islower() or tok.isupper() else tok)
    return (" ".join(out) + suffix).strip()


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(str(v).strip().replace(",", ""))
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_yaml(path: Path) -> Any:
    if not path.is_file() or yaml is None:
        return None
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_text(path: Path, max_chars: int = 12000) -> str:
    if not path.is_file():
        return ""
    txt = path.read_text(encoding="utf-8", errors="replace")
    return txt[:max_chars] + ("\n...[truncated]..." if len(txt) > max_chars else "")


def _load_calibration_fit(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "period": str(r.get("period") or r.get("year") or "").strip(),
                "stratum": str(r.get("stratum") or "All").strip() or "All",
                "metric": str(r.get("metric") or "outcome").strip() or "outcome",
                "split": str(r.get("split") or "train").strip().lower() or "train",
                "observed": _safe_float(r.get("observed")),
                "modeled": _safe_float(r.get("modeled") if "modeled" in r else r.get("predicted")),
                "ci_low": _safe_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower")),
                "ci_high": _safe_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper")),
            })
    return rows


def _load_scenarios(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    std_cols = {
        "scenario", "strategy", "metric", "outcome", "perspective",
        "point", "value", "median", "mean", "ci_low", "ci_high", "lower", "upper", "units",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            pt = _safe_float(r.get("point") if "point" in r else r.get("value"))
            if pt is None:
                continue
            extra_dims = {
                str(c).strip(): str(v).strip()
                for c, v in r.items()
                if c and str(c).strip().lower() not in std_cols and str(v or "").strip()
            }
            dim_slice = " | ".join(f"{k}={extra_dims[k]}" for k in sorted(extra_dims))
            rows.append({
                "scenario": str(r.get("scenario") or r.get("strategy") or "").strip(),
                "metric": str(r.get("metric") or r.get("outcome") or "").strip(),
                "perspective": str(r.get("perspective") or "health_system").strip() or "health_system",
                "dim_slice": dim_slice,
                "dims": extra_dims,
                "point": pt,
                "ci_low": _safe_float(r.get("ci_low")),
                "ci_high": _safe_float(r.get("ci_high")),
                "units": str(r.get("units") or "").strip(),
            })
    return rows


def _load_jsonl_tail(path: Path, max_rows: int = 80) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows[-max_rows:]


def _load_figures(out_dir: Path, max_figs: int = 12, max_bytes_each: int = 1_500_000) -> list[dict[str, str]]:
    if not out_dir.is_dir():
        return []
    figs: list[dict[str, str]] = []
    for p in sorted(out_dir.glob("*.png"))[:max_figs]:
        try:
            raw = p.read_bytes()
            if len(raw) > max_bytes_each:
                continue
            figs.append({
                "name": p.name,
                "title": _humanize(p.stem),
                "data_uri": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
            })
        except OSError:
            continue
    return figs


def _extract_identifiability(cal_doc: Any) -> dict[str, Any]:
    """Normalize both flat `identifiability.parameters` and Deep Mode `per_hypothesis` blocks."""
    out: dict[str, Any] = {"default_model": "primary", "by_model": {}, "summary": {}}
    if not isinstance(cal_doc, dict):
        return out
    ident = cal_doc.get("identifiability")
    if not isinstance(ident, dict):
        return out
    out["summary"] = {k: v for k, v in ident.items() if k not in ("parameters", "per_hypothesis")}

    def _norm_params(raw_p: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_p, dict):
            return []
        res: list[dict[str, Any]] = []
        for name, info in raw_p.items():
            if not isinstance(info, dict):
                continue
            c_pct = _safe_float(info.get("contraction_pct") or info.get("sd_contraction_pct"))
            if c_pct is None:
                c_frac = _safe_float(info.get("variance_contraction") or info.get("contraction"))
                if c_frac is not None:
                    c_pct = round(100.0 * c_frac, 1) if abs(c_frac) <= 1.05 else round(c_frac, 1)
            res.append({
                "name": str(name),
                "label": _humanize(str(name)),
                "post_median": _safe_float(info.get("post_median") or info.get("median")),
                "post_ci95": info.get("post_ci95") or info.get("cri95"),
                "contraction_pct": c_pct,
                "classification": str(info.get("classification") or info.get("status") or "unknown"),
                "boundary_hit": bool(info.get("boundary_hit") or info.get("wall_pinned") or False),
                "boundary_mass": _safe_float(info.get("boundary_mass") or info.get("mass_outer5pct_of_prior_range")),
            })
        return res

    per_h = ident.get("per_hypothesis")
    if isinstance(per_h, dict) and per_h:
        for hk, hval in per_h.items():
            if isinstance(hval, dict):
                plist = _norm_params(hval.get("parameters"))
                if plist:
                    out["by_model"][str(hk)] = plist
    top_p = _norm_params(ident.get("parameters"))
    if top_p:
        top_key = str(ident.get("model") or "primary")
        if top_key not in out["by_model"]:
            out["by_model"][top_key] = top_p
        out["default_model"] = top_key
    elif out["by_model"]:
        out["default_model"] = next(iter(out["by_model"]))
    return out


def _extract_benchmarks(cal_doc: Any) -> dict[str, list[dict[str, Any]]]:
    """Normalize trial / external biological benchmark replay records into `{model_key: [...]}`."""
    if not isinstance(cal_doc, dict):
        return {}
    raw: Any = None
    for k in ("benchmark_replay", "benchmarks", "trial_replay", "external_benchmarks"):
        if cal_doc.get(k):
            raw = cal_doc[k]
            break
    if raw is None:
        return {}

    def _norm_list(lst: Any) -> list[dict[str, Any]]:
        if not isinstance(lst, list):
            return []
        res: list[dict[str, Any]] = []
        for idx, b in enumerate(lst):
            if not isinstance(b, dict):
                continue
            target = _safe_float(b.get("target") if b.get("target") is not None else b.get("observed"))
            mod = _safe_float(b.get("engine") if b.get("engine") is not None else b.get("modeled"))
            if target is None or mod is None:
                continue
            ci = b.get("ci") or b.get("target_ci") or b.get("tolerance")
            ci_lo = _safe_float(ci[0]) if isinstance(ci, list) and len(ci) == 2 else None
            ci_hi = _safe_float(ci[1]) if isinstance(ci, list) and len(ci) == 2 else None
            nm = str(b.get("name") or b.get("label") or f"benchmark_{idx + 1}")
            res.append({
                "name": nm,
                "label": _humanize(nm),
                "modeled": mod,
                "target": target,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "passed": bool(b.get("passed", b.get("inside_ci", True))),
                "role": str(b.get("role") or b.get("kind") or "check").lower(),
                "note": str(b.get("note") or "")[:180],
            })
        return res

    out: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw, list):
        norm = _norm_list(raw)
        if norm:
            out["primary"] = norm
    elif isinstance(raw, dict):
        for k, v in raw.items():
            norm = _norm_list(v)
            if norm:
                out[str(k)] = norm
    return out


def _fmt_yaml_val(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return ", ".join(_fmt_yaml_val(x) for x in v[:10] if _fmt_yaml_val(x))
    if isinstance(v, dict):
        parts = []
        for k, val in list(v.items())[:8]:
            fv = _fmt_yaml_val(val)
            if fv:
                parts.append(f"{_humanize(str(k))}: {fv}")
        return " · ".join(parts)
    return str(v).strip()


def _extract_model_spec_summary(spec_doc: Any, dc_doc: Any, ans_doc: Any = None) -> dict[str, Any]:
    s = spec_doc if isinstance(spec_doc, dict) else {}
    dc = dc_doc if isinstance(dc_doc, dict) else {}
    ans = ans_doc if isinstance(ans_doc, dict) else {}

    def _str_list(v: Any) -> list[str]:
        if isinstance(v, list):
            out: list[str] = []
            for item in v[:16]:
                if isinstance(item, dict):
                    lbl = item.get("name") or item.get("id") or item.get("label") or _fmt_yaml_val(item)[:90]
                    desc = item.get("description") or item.get("summary") or ""
                    out.append(f"{_humanize(str(lbl))}: {desc}" if desc else str(lbl))
                else:
                    out.append(str(item))
            return out
        if isinstance(v, dict):
            return [f"{_humanize(str(k))}: {_fmt_yaml_val(val)}".rstrip(": ") for k, val in list(v.items())[:16]]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return []

    return {
        "question": _fmt_yaml_val(dc.get("question") or s.get("question") or ans.get("question") or ""),
        "geography": _fmt_yaml_val(s.get("geography") or dc.get("geography") or ""),
        "paradigm": _fmt_yaml_val(s.get("paradigm") or s.get("model_type") or ""),
        "target_population": _fmt_yaml_val(s.get("target_population") or s.get("population") or dc.get("target_population") or ""),
        "time_horizon": _fmt_yaml_val(s.get("time_horizon") or dc.get("horizons") or ""),
        "compartments": _str_list(s.get("compartments")),
        "comparators": _str_list(s.get("comparators") or s.get("interventions") or dc.get("comparators")),
        "primary_outcomes": _str_list(s.get("primary_outcomes") or s.get("outcomes")),
        "assumptions": _str_list(s.get("assumptions"))[:8],
        "limitations": _str_list(s.get("limitations"))[:8],
        "competing_hypotheses": _str_list(dc.get("competing_hypotheses")),
    }


def _compute_credibility_assessment(
    cal_rows: list[dict[str, Any]],
    cal_doc: Any,
    benchmarks: dict[str, list[dict[str, Any]]],
    vrep: Any,
) -> dict[str, Any]:
    """Compute an explicit, honest credibility verdict separating trustworthy vs indicative claims."""
    def _wape(rows: list[dict[str, Any]]) -> float | None:
        num = den = 0.0
        for r in rows:
            o, m = r.get("observed"), r.get("modeled")
            if o is not None and m is not None:
                num += abs(m - o)
                den += abs(o)
        return (num / den) if den > 1e-12 else None

    def _primary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        mets = {str(r["metric"]) for r in rows}
        kept = [r for r in rows if not (_HYP_SUFFIX_RE.sub("", str(r["metric"])) != str(r["metric"]) and _HYP_SUFFIX_RE.sub("", str(r["metric"])) in mets)]
        return kept if kept else rows

    tr_r = _primary([r for r in cal_rows if r["split"] in ("train", "fit", "calibration", "in_sample")])
    ho_r = _primary([r for r in cal_rows if r["split"] in ("holdout", "test", "validation", "oos")])
    ro_r = _primary([
        r for r in cal_rows
        if r["split"] in ("rolling_origin", "rolling", "cv", "backtest")
        or str(r["split"]).startswith(("rolling_", "ro_", "backtest_", "cv_"))
    ])

    tr_wape = _wape(tr_r)
    ho_wape = _wape(ho_r)
    ro_wape = _wape(ro_r)

    def _wis_rows(rows: list[dict[str, Any]], log_scale: bool = False) -> float | None:
        scores: list[float] = []
        alpha = 0.05
        for r in rows:
            o, m, lo, hi = r.get("observed"), r.get("modeled"), r.get("ci_low"), r.get("ci_high")
            if o is None or m is None or lo is None or hi is None:
                continue
            if log_scale:
                if o < 0 or m < 0 or lo < 0 or hi < 0:
                    continue
                o_t, m_t = math.log1p(o), math.log1p(m)
                lo_t, hi_t = math.log1p(min(lo, hi)), math.log1p(max(lo, hi))
            else:
                o_t, m_t = float(o), float(m)
                lo_t, hi_t = float(min(lo, hi)), float(max(lo, hi))
            is_a = (hi_t - lo_t) + (2.0 / alpha) * max(0.0, lo_t - o_t) + (2.0 / alpha) * max(0.0, o_t - hi_t)
            scores.append((0.5 * abs(o_t - m_t) + (alpha / 2.0) * is_a) / 1.5)
        return (sum(scores) / len(scores)) if scores else None

    hv = (cal_doc.get("holdout_validation") or {}) if isinstance(cal_doc, dict) else {}
    ho_wis = _safe_float(hv.get("wis")) if isinstance(hv, dict) else None
    if ho_wis is None:
        ho_wis = _wis_rows(ho_r, log_scale=False)
    ho_log_wis = _safe_float(hv.get("log_wis")) if isinstance(hv, dict) else None
    if ho_log_wis is None:
        ho_log_wis = _wis_rows(ho_r, log_scale=True)
    lag1_ac = _safe_float(hv.get("lag1_resid_autocorr")) if isinstance(hv, dict) else None
    if lag1_ac is None and isinstance(vrep, dict):
        lag1_ac = _safe_float((vrep.get("metrics") or {}).get("train_max_abs_lag1_autocorr"))

    pre_cal = (cal_doc.get("pre_calibration") or {}) if isinstance(cal_doc, dict) else {}

    ho_cov_tot = sum(1 for r in ho_r if r["observed"] is not None and r["ci_low"] is not None and r["ci_high"] is not None)
    ho_cov_in = sum(
        1 for r in ho_r
        if r["observed"] is not None and r["ci_low"] is not None and r["ci_high"] is not None
        and r["ci_low"] - 1e-9 <= r["observed"] <= r["ci_high"] + 1e-9
    )
    ho_cov_pct = round(100.0 * ho_cov_in / ho_cov_tot, 1) if ho_cov_tot else None

    nz_ro = [r for r in ro_r if r["observed"] is not None and r["modeled"] is not None and r["observed"] > 2.0]
    ro_zero_col = (sum(1 for r in nz_ro if r["modeled"] <= 0.10 * r["observed"]) / len(nz_ro)) if len(nz_ro) >= 3 else None

    # Benchmark pass summary across hypotheses
    bench_tot = sum(len(v) for v in benchmarks.values())
    bench_pass = sum(sum(1 for b in v if b.get("passed")) for v in benchmarks.values())
    bench_pct = round(100.0 * bench_pass / bench_tot, 1) if bench_tot else None

    est = (cal_doc.get("ensemble_stacking") or {}) if isinstance(cal_doc, dict) else {}
    eff_n = _safe_float(est.get("effective_n_models"))
    weights = est.get("weights") if isinstance(est.get("weights"), dict) else {}

    supports: list[str] = []
    cautions: list[str] = []

    if bench_tot:
        if bench_pass / bench_tot >= 0.80:
            supports.append(f"Biological/trial replay passes {bench_pass}/{bench_tot} ({bench_pct:.0f}%) external benchmarks through the live engine.")
        else:
            cautions.append(f"Only {bench_pass}/{bench_tot} ({bench_pct:.0f}%) external biological benchmarks passed.")
    if tr_wape is not None:
        if tr_wape <= 0.30:
            supports.append(f"In-sample historical trajectory tracks observations closely (Train WAPE = {100.0 * tr_wape:.1f}%).")
        elif tr_wape <= 0.45:
            supports.append(f"Moderate in-sample fit (Train WAPE = {100.0 * tr_wape:.1f}%).")
        else:
            cautions.append(f"Weak in-sample calibration fit (Train WAPE = {100.0 * tr_wape:.1f}% > 45%).")
    if ho_wape is not None:
        if ho_wape <= 0.25:
            supports.append(f"Strong out-of-sample predictive accuracy (Holdout WAPE = {100.0 * ho_wape:.1f}%).")
        elif ho_wape <= 0.50:
            supports.append(f"Acceptable out-of-sample accuracy (Holdout WAPE = {100.0 * ho_wape:.1f}%).")
        else:
            cautions.append(f"Weak out-of-sample holdout prediction (Holdout WAPE = {100.0 * ho_wape:.1f}%) — treat absolute projected probabilities/counts as indicative only.")
    if ro_wape is not None and (ro_wape > 0.60 or (ro_zero_col is not None and ro_zero_col >= 0.35)):
        cautions.append(
            f"Rolling-origin backtests struggle out of sample (Rolling WAPE = {100.0 * ro_wape:.1f}%"
            + (f", {100.0 * ro_zero_col:.0f}% near-zero collapse" if ro_zero_col is not None else "")
            + ") — check for over-reliance on dated historical shocks."
        )
    if len(weights) >= 2 and eff_n is not None and eff_n <= 1.05:
        cautions.append(f"Bayesian stacking collapsed onto a single hypothesis (effective N = {eff_n:.2f}); inspect both H1 and H2 via the structural weight slider.")
    if isinstance(pre_cal, dict):
        ppc = pre_cal.get("prior_predictive") or pre_cal.get("prior_predictive_check")
        src = pre_cal.get("synthetic_recovery") or pre_cal.get("synthetic_recovery_check")
        if isinstance(ppc, dict) and (ppc.get("ok") is False or ppc.get("status") == "prior_mismatch"):
            cautions.append("Pre-calibration prior predictive check flagged poor empirical envelope coverage — inspect priors in Step 2.")
        if isinstance(src, dict) and (src.get("ok") is False or src.get("recovery_ok") is False):
            cautions.append("Pre-calibration synthetic parameter recovery flagged bias/poor shrinkage — verify likelihood implementation.")
    if lag1_ac is not None and abs(lag1_ac) >= 0.80 and (tr_wape is not None and tr_wape > 0.25):
        cautions.append(f"High training residual autocorrelation (|lag-1 r| = {abs(lag1_ac):.2f}) with elevated train error — suggests structural misspecification.")
    if isinstance(vrep, dict) and vrep.get("ok"):
        supports.append("Clean-room offline reproduction, scenario invariants, and numeric traceability passed deterministic verification.")
    elif isinstance(vrep, dict) and (vrep.get("hard_failures") or []):
        cautions.append(f"Deterministic verifier flagged {len(vrep.get('hard_failures') or [])} hard failure(s) — review Step 5 Audit.")

    if not supports:
        supports.append("Comparative strategy ranking uses the same mechanistic engine and paired uncertainty draws across arms.")

    # Overall credibility tier
    if (tr_wape is not None and tr_wape > 0.45) or (ro_zero_col is not None and ro_zero_col >= 0.40) or (ho_wape is not None and ho_wape > 0.65):
        tier = "qualified"
        badge = "QUALIFIED — RANKING ONLY"
        headline = "Directional lever rankings are informative, but out-of-sample forecast errors limit confidence in absolute future case/probability levels."
    elif (ho_wape is not None and ho_wape <= 0.35) and (tr_wape is None or tr_wape <= 0.30) and not (isinstance(vrep, dict) and not vrep.get("ok")):
        tier = "high"
        badge = "HIGH CONFIDENCE"
        headline = "In-sample fit, out-of-sample holdout accuracy, and biological benchmarks align cleanly across streams."
    else:
        tier = "moderate"
        badge = "MODERATE CONFIDENCE"
        headline = "Core mechanisms and historical trends are well grounded; review noted holdout/structural caveats before locking point forecasts."

    return {
        "tier": tier,
        "badge": badge,
        "headline": headline,
        "train_wape": round(tr_wape, 4) if tr_wape is not None else None,
        "holdout_wape": round(ho_wape, 4) if ho_wape is not None else None,
        "holdout_wis": round(ho_wis, 4) if ho_wis is not None else None,
        "holdout_log_wis": round(ho_log_wis, 4) if ho_log_wis is not None else None,
        "lag1_resid_autocorr": round(lag1_ac, 3) if lag1_ac is not None else None,
        "rolling_origin_wape": round(ro_wape, 4) if ro_wape is not None else None,
        "rolling_origin_zero_collapse_frac": round(ro_zero_col, 3) if ro_zero_col is not None else None,
        "holdout_ci_coverage": f"{ho_cov_in}/{ho_cov_tot}" if ho_cov_tot else None,
        "holdout_ci_coverage_pct": ho_cov_pct,
        "benchmark_pass": f"{bench_pass}/{bench_tot}" if bench_tot else None,
        "supports": supports,
        "cautions": cautions,
    }


def _infer_stage_status(ws: Path, out: Path) -> dict[str, Any]:
    explicit = _load_json(out / "study_status.json")
    if isinstance(explicit, dict) and explicit.get("completed"):
        return explicit
    done: list[str] = []
    if (ws / "decision_contract.yaml").is_file() or (ws / "data_collected" / "manifest.json").is_file():
        done.append("stage1")
    if (out / "calibration.json").is_file() and (out / "calibration_fit.csv").is_file():
        done.append("stage2a")
    if (out / "scenarios.csv").is_file() and (out / "answer.json").is_file():
        done.append("stage2b")
    vrep = _load_json(out / "v3_verify_report.json") or _load_json(ws / "v3_verify_report.json")
    if isinstance(vrep, dict) and vrep.get("ok"):
        done.append("stage3")
    if (ws / "cross_model_critique.json").is_file() or (out / "cross_model_critique.json").is_file():
        done.append("stage4")
    if (out / "publication_brief.md").is_file():
        done.append("stage5")
    cal_doc = _load_json(out / "calibration.json")
    return {
        "current_stage": done[-1] if done else "initialized",
        "completed": done,
        "mode": "deep" if (isinstance(cal_doc, dict) and "ensemble_stacking" in cal_doc) else "standard",
    }


def collect_workspace_payload(ws: Path) -> dict[str, Any]:
    out = (ws / "output") if (ws / "output").is_dir() else ws
    cal_doc = _load_json(out / "calibration.json") or {}
    sens_doc = _load_json(out / "sensitivity.json") or {}
    ans_doc = _load_json(out / "answer.json") or {}
    bib_doc = _load_json(out / "bibliography.json") or {}
    manifest_doc = _load_json(ws / "data_collected" / "manifest.json") or {}
    spec_doc = _load_yaml(out / "model_spec.yaml") or {}
    dc_doc = _load_yaml(ws / "decision_contract.yaml") or {}
    vrep = _load_json(out / "v3_verify_report.json") or _load_json(ws / "v3_verify_report.json")
    crit = _load_json(ws / "cross_model_critique.json") or _load_json(out / "cross_model_critique.json")

    cal_rows = _load_calibration_fit(out / "calibration_fit.csv")
    ident_norm = _extract_identifiability(cal_doc)
    benchmarks = _extract_benchmarks(cal_doc)
    cred = _compute_credibility_assessment(cal_rows, cal_doc, benchmarks, vrep)

    # Data manifest summary
    m_files = manifest_doc.get("files") or manifest_doc.get("datasets") or manifest_doc.get("sources") or []
    n_datasets = len(m_files) if isinstance(m_files, list) else 0
    n_datasets_url = sum(1 for f in m_files if isinstance(f, dict) and (f.get("url") or f.get("source_url"))) if isinstance(m_files, list) else 0
    forensics_md = _load_text(ws / "data_collected" / "data_forensics.md", 6000)

    title = ws.name
    if isinstance(ans_doc, dict):
        dec = ans_doc.get("decisions") or {}
        if isinstance(dec, dict) and dec.get("title"):
            title = str(dec["title"])
        elif ans_doc.get("question"):
            title = str(ans_doc["question"])[:115]
    if title == ws.name and isinstance(dc_doc, dict) and dc_doc.get("question"):
        title = str(dc_doc["question"])[:115]

    return {
        "title": title,
        "workspace_name": ws.name,
        "status": _infer_stage_status(ws, out),
        "credibility": cred,
        "model_spec": _extract_model_spec_summary(spec_doc, dc_doc, ans_doc),
        "data_summary": {
            "n_datasets": n_datasets,
            "n_datasets_with_url": n_datasets_url,
            "forensics_md": forensics_md,
            "train_observations": str(cal_doc.get("train_observations") or "") if isinstance(cal_doc, dict) else "",
        },
        "answer": ans_doc if isinstance(ans_doc, dict) else {},
        "verifier": vrep if isinstance(vrep, dict) else None,
        "critique": crit if isinstance(crit, dict) else None,
        "benchmarks": benchmarks,
        "calibration_meta": {
            "method": cal_doc.get("method") if isinstance(cal_doc, dict) else None,
            "hypotheses": cal_doc.get("hypotheses") if isinstance(cal_doc, dict) else None,
            "pre_calibration": cal_doc.get("pre_calibration") if isinstance(cal_doc, dict) else None,
            "holdout_validation": cal_doc.get("holdout_validation") if isinstance(cal_doc, dict) else None,
            "ensemble_stacking": cal_doc.get("ensemble_stacking") if isinstance(cal_doc, dict) else None,
            "identifiability": ident_norm,
            "identifiability_summary": ident_norm["summary"],
            "identifiability_params": ident_norm["by_model"].get(ident_norm["default_model"], []),
        },
        "calibration_fit": cal_rows,
        "scenarios": _load_scenarios(out / "scenarios.csv"),
        "structural_ensemble": sens_doc.get("structural_ensemble") if isinstance(sens_doc, dict) else None,
        "figures": _load_figures(out),
        "bibliography": {
            "papers": (bib_doc.get("papers") or []) if isinstance(bib_doc, dict) else [],
            "parameters": (bib_doc.get("parameters") or []) if isinstance(bib_doc, dict) else [],
        },
        "decision_contract_yaml": _load_text(ws / "decision_contract.yaml", 8000),
        "steering_log_md": _load_text(ws / "steering_log.md", 8000),
        "telemetry_events": (
            _load_jsonl_tail(out / "mcp_telemetry.jsonl", 60)
            + _load_jsonl_tail(out / "workflow_events.jsonl", 60)
        )[-80:],
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>__PAGE_TITLE__ — Progressive Confidence Modeling Workbench</title>
<style>
  :root {
    --navy:#0f2342; --navy2:#1d3a68; --slate:#334155; --muted:#64748b;
    --bg:#f4f7fb; --card:#ffffff; --border:#dce4f0;
    --accent:#2563eb; --teal:#0d9488; --emerald:#15803d; --amber:#b45309; --red:#b91c1c;
    --ok-bg:#dcfce7; --warn-bg:#fef3c7; --err-bg:#fee2e2; --info-bg:#eff6ff;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:#1e293b; line-height:1.5; }
  header { background:linear-gradient(135deg,var(--navy),var(--navy2)); color:#fff; padding:18px 24px 14px; }
  header h1 { margin:0 0 6px; font-size:19px; font-weight:700; letter-spacing:-0.01em; }
  .sub { font-size:12.5px; opacity:.9; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  .pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:600; background:rgba(255,255,255,.16); color:#fff; }
  .pill.ok { background:var(--ok-bg); color:var(--emerald); }
  .pill.warn { background:var(--warn-bg); color:var(--amber); }
  .pill.err { background:var(--err-bg); color:var(--red); }
  .pill.info { background:var(--info-bg); color:#1d4ed8; }
  .pill.neutral { background:#e2e8f0; color:#334155; }
  .stepper { display:flex; gap:0; background:#fff; border-bottom:1px solid var(--border); padding:0 16px; overflow-x:auto; }
  .step-tab { display:flex; align-items:center; gap:8px; padding:12px 16px; border:none; border-bottom:3px solid transparent; background:none; cursor:pointer; font-size:13px; font-weight:600; color:var(--muted); white-space:nowrap; transition:all .15s; }
  .step-tab .num { width:21px; height:21px; border-radius:999px; display:inline-flex; align-items:center; justify-content:center; font-size:11px; font-weight:700; background:#e2e8f0; color:#475569; }
  .step-tab.active { color:var(--navy); border-bottom-color:var(--accent); }
  .step-tab.active .num { background:var(--accent); color:#fff; }
  .step-tab:hover { color:var(--navy); background:#f8fafc; }
  .dot { width:8px; height:8px; border-radius:999px; display:inline-block; }
  .dot.ok { background:#16a34a; } .dot.warn { background:#d97706; } .dot.err { background:#dc2626; } .dot.neutral { background:#94a3b8; }
  main { max-width:1300px; margin:18px auto 48px; padding:0 20px; }
  .panel { display:none; }
  .panel.active { display:block; }
  .step-intro { background:#fff; border:1px solid var(--border); border-left:4px solid var(--accent); border-radius:10px; padding:12px 16px; margin-bottom:16px; display:flex; justify-content:space-between; align-items:center; gap:14px; flex-wrap:wrap; }
  .step-intro h3 { margin:0 0 2px; font-size:14.5px; color:var(--navy); }
  .step-intro p { margin:0; font-size:12.5px; color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px 18px; margin-bottom:16px; box-shadow:0 1px 3px rgba(15,35,66,.04); }
  .card h2 { margin:0 0 12px; font-size:15px; color:var(--navy); display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .grid { display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); }
  .grid-2 { display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); }
  .kpi { background:#f8fafc; border:1px solid var(--border); border-radius:8px; padding:11px 13px; }
  .kpi-val { font-size:20px; font-weight:700; color:var(--navy); margin-top:2px; }
  .kpi-lbl { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; font-weight:600; }
  .kpi-sub { font-size:11.5px; color:var(--slate); margin-top:2px; }
  .verdict-box { border-radius:10px; padding:14px 16px; margin-bottom:16px; border:1px solid var(--border); }
  .verdict-box.high { background:#f0fdf4; border-color:#86efac; }
  .verdict-box.moderate { background:#eff6ff; border-color:#93c5fd; }
  .verdict-box.qualified { background:#fffbeb; border-color:#fcd34d; }
  .verdict-cols { display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); margin-top:10px; }
  .verdict-col { background:rgba(255,255,255,.78); border:1px solid rgba(15,35,66,.08); border-radius:8px; padding:10px 12px; font-size:12.5px; }
  .verdict-col ul { margin:6px 0 0; padding-left:18px; }
  .verdict-col li { margin-bottom:4px; }
  .controls { display:flex; gap:14px; flex-wrap:wrap; align-items:flex-end; margin-bottom:12px; padding:11px 13px; background:#f8fafc; border:1px solid var(--border); border-radius:8px; }
  .ctrl { display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--slate); min-width:145px; }
  .ctrl label { font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); }
  select, input[type="text"], input[type="range"] { font-size:13px; }
  select, input[type="text"] { padding:6px 9px; border:1px solid #cbd5e1; border-radius:6px; background:#fff; }
  .chip-row { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
  .chip { padding:5px 11px; border-radius:999px; border:1px solid #cbd5e1; background:#fff; cursor:pointer; font-size:12px; font-weight:600; color:var(--slate); }
  .chip.active { background:var(--navy); color:#fff; border-color:var(--navy); }
  .svg-wrap { width:100%; overflow-x:auto; }
  .sm-grid { display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(370px,1fr)); }
  .sm-card { background:#fff; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  .sm-head { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:12.5px; font-weight:700; color:var(--navy); margin-bottom:4px; }
  .sm-sub { font-size:11px; color:var(--muted); margin-bottom:6px; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { padding:7px 9px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }
  th { background:#f8fafc; color:var(--navy); font-weight:600; position:sticky; top:0; }
  tr.infeasible td { opacity:.45; text-decoration:line-through; }
  .bar-row { display:grid; grid-template-columns:210px 1fr 90px; gap:10px; align-items:center; margin:7px 0; font-size:12.5px; }
  .bar-track { height:12px; background:#e2e8f0; border-radius:6px; overflow:hidden; }
  .bar-fill { height:100%; border-radius:6px; }
  .gallery { display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); }
  .fig-card { border:1px solid var(--border); border-radius:8px; overflow:hidden; background:#fff; cursor:pointer; transition:transform .12s; }
  .fig-card:hover { transform:translateY(-2px); box-shadow:0 4px 12px rgba(15,35,66,.08); }
  .fig-card img { width:100%; height:220px; object-fit:contain; background:#fff; display:block; padding:6px; }
  .fig-cap { padding:8px 11px; font-size:12px; font-weight:600; color:var(--navy); border-top:1px solid var(--border); background:#f8fafc; }
  .lightbox { display:none; position:fixed; inset:0; background:rgba(15,23,42,.86); z-index:999; align-items:center; justify-content:center; flex-direction:column; padding:24px; }
  .lightbox.open { display:flex; }
  .lightbox img { max-width:95vw; max-height:84vh; background:#fff; border-radius:8px; padding:8px; }
  .lightbox .lb-title { color:#fff; margin-top:10px; font-size:14px; font-weight:600; }
  .btn { padding:7px 13px; border:none; border-radius:7px; background:var(--accent); color:#fff; font-weight:600; font-size:12.5px; cursor:pointer; }
  .btn.secondary { background:#e2e8f0; color:var(--navy); }
  .btn:hover { opacity:.92; }
  .step-footer { display:flex; justify-content:space-between; align-items:center; margin-top:18px; padding-top:14px; border-top:1px solid var(--border); }
  .issue-item { display:flex; gap:10px; align-items:flex-start; padding:9px 11px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px; background:#fafcff; }
  pre.codebox { background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; font-size:11.5px; max-height:280px; overflow:auto; white-space:pre-wrap; }
  details { border:1px solid var(--border); border-radius:8px; padding:10px 14px; background:#f8fafc; margin-bottom:10px; }
  details summary { cursor:pointer; font-weight:600; font-size:13px; color:var(--navy); }
  .tooltip { position:fixed; pointer-events:none; background:#0f172a; color:#fff; padding:7px 10px; border-radius:6px; font-size:11.5px; line-height:1.4; display:none; z-index:100; max-width:290px; box-shadow:0 4px 12px rgba(0,0,0,.22); }
  .muted { color:var(--muted); font-size:12.5px; }
  .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; }
  .legend-inline { display:flex; gap:14px; flex-wrap:wrap; font-size:11.5px; color:var(--slate); align-items:center; margin-bottom:8px; }
  .swatch { display:inline-block; width:12px; height:3px; vertical-align:middle; margin-right:4px; border-radius:2px; }
</style>
</head>
<body>
<header>
  <h1 id="hdr-title">Progressive Confidence Modeling Workbench</h1>
  <div class="sub">
    <span id="hdr-ws"></span>
    <span class="pill" id="hdr-mode"></span>
    <span class="pill" id="hdr-cred-pill"></span>
    <span class="pill" id="hdr-ver-pill"></span>
  </div>
</header>

<nav class="stepper" id="stepper">
  <button class="step-tab active" data-tab="data"><span class="num">1</span> Empirical Reality <span class="dot ok" id="dot-1"></span></button>
  <button class="step-tab" data-tab="biology"><span class="num">2</span> Model &amp; Biology <span class="dot neutral" id="dot-2"></span></button>
  <button class="step-tab" data-tab="calibration"><span class="num">3</span> Calibration &amp; Trust <span class="dot neutral" id="dot-3"></span></button>
  <button class="step-tab" data-tab="policy"><span class="num">4</span> Policy &amp; Stress-Test <span class="dot neutral" id="dot-4"></span></button>
  <button class="step-tab" data-tab="audit"><span class="num">5</span> Figures &amp; Audit <span class="dot neutral" id="dot-5"></span></button>
</nav>

<main>
  <!-- STEP 1: EMPIRICAL REALITY & DATA FORENSICS -->
  <section id="tab-data" class="panel active">
    <div class="step-intro">
      <div>
        <h3>Step 1 — Start With Empirical Reality (Before Any Model Curves)</h3>
        <p>Inspect the verified primary data, train/holdout boundary, and forensic anomalies resolved before evaluating any model fit.</p>
      </div>
      <button class="btn" onclick="goTab('biology')">Next: Model &amp; Biology &rarr;</button>
    </div>
    <div class="card">
      <h2>Policy Question &amp; Evidence Scope</h2>
      <div id="question-box" style="font-size:14px;font-weight:500;margin-bottom:12px;"></div>
      <div class="grid" id="data-kpis"></div>
    </div>
    <div class="card">
      <h2>Observed Historical Series (Training vs. Held-Out Test Window)</h2>
      <div class="muted" style="margin-bottom:10px;">Raw empirical observations across primary streams — shaded yellow marks the out-of-sample holdout window withheld from fitting.</div>
      <div class="sm-grid" id="obs-grid"></div>
    </div>
    <div class="card" id="forensics-card" style="display:none;">
      <h2>Data Forensics Highlights</h2>
      <pre class="codebox" style="background:#f8fafc;color:#1e293b;border:1px solid var(--border);" id="forensics-box"></pre>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Verified Literature (<span id="bib-cnt">0</span>) <input type="text" id="bib-filter" placeholder="Search papers..." style="width:190px;" /></h2>
        <div style="max-height:290px;overflow:auto;"><table id="bib-table"><thead><tr><th>Year</th><th>Citation / Title</th><th>ID</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card">
        <h2>Sourced Parameters (<span id="param-cnt">0</span>)</h2>
        <div style="max-height:290px;overflow:auto;"><table id="param-table"><thead><tr><th>Parameter</th><th>Value</th><th>Source</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
    <div class="step-footer">
      <span class="muted">Step 1 of 5 · Primary Evidence Grounding</span>
      <button class="btn" onclick="goTab('biology')">Next: Step 2 — Model &amp; Biology &rarr;</button>
    </div>
  </section>

  <!-- STEP 2: MODEL MECHANISM & BIOLOGICAL GROUNDING -->
  <section id="tab-biology" class="panel">
    <div class="step-intro">
      <div>
        <h3>Step 2 — Verify Mechanism &amp; Biological Grounding</h3>
        <p>Check how the model represents real-world mechanics, whether out-of-fit trial/biological benchmarks pass, and which parameters the data actually constrain.</p>
      </div>
      <button class="btn" onclick="goTab('calibration')">Next: Calibration &amp; Trust &rarr;</button>
    </div>
    <div class="card">
      <h2>Model Architecture &amp; Structural Design</h2>
      <div id="arch-box"></div>
    </div>
    <div class="card">
      <h2>External Trial &amp; Biological Benchmark Verification <select id="bench-model-sel" style="display:none;"></select></h2>
      <div class="muted" style="margin-bottom:8px;">Model replay vs. published target (ratio 1.0 = exact match; grey bar = published 95% CI). Green dots pass; red &times; miss.</div>
      <div class="svg-wrap" id="bench-svg-wrap"></div>
    </div>
    <div class="card">
      <h2>Parameter Identifiability (Prior &rarr; Posterior Variance Contraction) <select id="ident-model-sel" style="display:none;"></select></h2>
      <div class="muted" style="margin-bottom:8px;">Green (&ge;50%): Data-constrained &middot; Amber (20–50%): Partially identified &middot; Red (&lt;20%): Prior-dominated (must be swept in sensitivity).</div>
      <div id="ident-bars"></div>
    </div>
    <div class="step-footer">
      <button class="btn secondary" onclick="goTab('data')">&larr; Back: Empirical Reality</button>
      <button class="btn" onclick="goTab('calibration')">Next: Step 3 — Calibration &amp; Trust &rarr;</button>
    </div>
  </section>

  <!-- STEP 3: CALIBRATION & OUT-OF-SAMPLE TRUST GATE -->
  <section id="tab-calibration" class="panel">
    <div class="step-intro">
      <div>
        <h3>Step 3 — Calibration, Out-of-Sample Stress Test &amp; Trust Verdict</h3>
        <p>Judge the actual fit quality honestly across every primary stream, rolling-origin backtests, and competing hypotheses BEFORE viewing policy projections.</p>
      </div>
      <button class="btn" onclick="goTab('policy')">Next: Policy &amp; Stress-Test &rarr;</button>
    </div>
    <div class="verdict-box" id="cred-box"></div>
    <div class="card">
      <h2>Multi-Stream Calibration &amp; Holdout Explorer</h2>
      <div class="controls">
        <div class="ctrl"><label>Primary Metric</label><select id="cal-metric"></select></div>
        <div class="ctrl"><label>Validation View</label>
          <select id="cal-view">
            <option value="main">Train + Final Holdout</option>
            <option value="rolling">Rolling-Origin Backtests</option>
          </select>
        </div>
        <div class="ctrl"><label>Y-Axis Scale</label><select id="cal-scale"><option value="linear">Linear</option><option value="log">Log10</option></select></div>
        <div class="ctrl"><label>Competing Model Overlay</label>
          <select id="cal-overlay">
            <option value="all">Overlay Stacked + H1 + H2</option>
            <option value="primary">Primary / Stacked Only</option>
          </select>
        </div>
      </div>
      <div class="legend-inline">
        <span><span class="swatch" style="background:#111;height:8px;width:8px;border-radius:99px;"></span>Observed (inside 95% PI = teal, outside = red)</span>
        <span><span class="swatch" style="background:#0f2342;"></span>Stacked / Primary Median</span>
        <span><span class="swatch" style="background:#2563eb;"></span>H1 Companion (if present)</span>
        <span><span class="swatch" style="background:#d97706;"></span>H2 Companion (if present)</span>
      </div>
      <div class="sm-grid" id="cal-sm-grid"></div>
    </div>
    <div class="card" id="stack-card">
      <h2>Competing-Hypothesis Bayesian Stacking &amp; Structural Weights</h2>
      <div id="stack-box"></div>
    </div>
    <div class="step-footer">
      <button class="btn secondary" onclick="goTab('biology')">&larr; Back: Model &amp; Biology</button>
      <button class="btn" onclick="goTab('policy')">Next: Step 4 — Policy &amp; Stress-Test &rarr;</button>
    </div>
  </section>

  <!-- STEP 4: POLICY IMPACT & DECISION STRESS-TEST -->
  <section id="tab-policy" class="panel">
    <div class="step-intro">
      <div>
        <h3>Step 4 — Epidemiological Impact First, Then Economic Decision Stress-Test</h3>
        <p>First inspect how each intervention moves health/epidemiological outcomes; then test whether the economic recommendation survives WTP, budget caps, and structural weights.</p>
      </div>
      <button class="btn" onclick="goTab('audit')">Next: Figures &amp; Audit &rarr;</button>
    </div>
    <div class="card">
      <h2>Headline Recommendation &amp; Decision Summary</h2>
      <div id="rec-text" style="font-size:14px;margin-bottom:12px;"></div>
      <div class="grid" id="headline-kpis"></div>
    </div>
    <div class="card">
      <h2>4A. Epidemiological &amp; Health Impact Across Strategies (Before Dollars)</h2>
      <div class="chip-row" id="epi-metric-chips"></div>
      <div class="svg-wrap" id="epi-bars-wrap"></div>
    </div>
    <div class="card">
      <h2>4B. Interactive Cost-Effectiveness Frontier &amp; Live Decision-Flip Sliders</h2>
      <div class="controls">
        <div class="ctrl"><label>Perspective</label><select id="pol-persp"></select></div>
        <div class="ctrl"><label>Cost Metric</label><select id="pol-cost"></select></div>
        <div class="ctrl"><label>Health Effect Metric</label><select id="pol-eff"></select></div>
        <div class="ctrl" style="min-width:210px;"><label>WTP Threshold: <span id="wtp-val"></span></label><input type="range" id="wtp-slider" min="0" max="5000" step="25" value="500" /></div>
        <div class="ctrl" style="min-width:210px;"><label>Cost / Budget Cap: <span id="cap-val">No cap</span></label><input type="range" id="cap-slider" min="0" max="100" step="1" value="100" /></div>
        <div class="ctrl" id="hyp-ctrl" style="display:none;min-width:210px;"><label>Structural Weight H1 &harr; H2: <span id="hyp-val"></span></label><input type="range" id="hyp-slider" min="0" max="100" step="5" value="50" /></div>
      </div>
      <div class="grid" id="pol-kpis"></div>
      <div class="grid-2" style="margin-top:12px;">
        <div class="card" style="margin:0;"><h2>Cost-Effectiveness Plane &amp; Live WTP Ray</h2><div class="svg-wrap" id="ce-svg-wrap"></div></div>
        <div class="card" style="margin:0;"><h2>Net Monetary Benefit (NMB) Ranking</h2><div id="nmb-bars"></div></div>
      </div>
    </div>
    <div class="card">
      <h2>All Policy Scenarios (<span id="scen-cnt">0</span> rows) <input type="text" id="scen-filter" placeholder="Filter strategy or metric..." style="width:230px;" /></h2>
      <div style="max-height:360px;overflow:auto;"><table id="scen-table"><thead><tr><th>Strategy</th><th>Metric</th><th>Perspective</th><th>Point</th><th>95% UI</th><th>Units</th></tr></thead><tbody></tbody></table></div>
    </div>
    <div class="step-footer">
      <button class="btn secondary" onclick="goTab('calibration')">&larr; Back: Calibration &amp; Trust</button>
      <button class="btn" onclick="goTab('audit')">Next: Step 5 — Figures &amp; Audit &rarr;</button>
    </div>
  </section>

  <!-- STEP 5: FIGURES GALLERY & TECHNICAL AUDIT -->
  <section id="tab-audit" class="panel">
    <div class="step-intro">
      <div>
        <h3>Step 5 — High-DPI Publication Figures &amp; Full Technical Audit</h3>
        <p>Inspect publication PNG figures full-screen, triage cross-family critique items into a steering prompt, and inspect deterministic verifier &amp; MCP telemetry logs.</p>
      </div>
      <button class="btn secondary" onclick="goTab('data')">&larr; Back to Step 1</button>
    </div>
    <div class="card">
      <h2>High-DPI Figures Gallery (Click Any Figure to Zoom)</h2>
      <div class="gallery" id="fig-gallery"></div>
    </div>
    <div class="card" id="critique-card">
      <h2>Cross-Family Critique Triage <button class="btn" id="copy-steer-btn">Copy Selected Steering Prompt</button></h2>
      <div class="muted" style="margin-bottom:10px;">Select issues to fix in code, then copy and paste directly into Cowork or Codex chat.</div>
      <div id="critique-list"></div>
    </div>
    <div class="card">
      <h2>v3 Deterministic Exit Verifier Gate <span id="ver-badge"></span></h2>
      <div class="grid" id="ver-metrics"></div>
      <div id="ver-issues"></div>
    </div>
    <div class="card">
      <h2>MCP &amp; Workflow Telemetry Log</h2>
      <div id="tel-wrap"></div>
    </div>
    <details>
      <summary>Raw Decision Contract (<code>decision_contract.yaml</code>)</summary>
      <pre class="codebox" id="contract-box"></pre>
    </details>
    <details>
      <summary>Human Steering Log (<code>steering_log.md</code>)</summary>
      <pre class="codebox" id="steer-box"></pre>
    </details>
  </section>
</main>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt="" />
  <div class="lb-title" id="lb-title"></div>
</div>
<div class="tooltip" id="tooltip"></div>

<script>
const D = __DATA_JSON__;
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = (v, d=2) => (v === null || v === undefined || !isFinite(v)) ? "—" : (Math.abs(v) >= 1e9 ? (v/1e9).toFixed(2)+"B" : Math.abs(v) >= 1e6 ? (v/1e6).toFixed(2)+"M" : Math.abs(v) >= 1e4 ? Math.round(v).toLocaleString() : Number(v).toLocaleString(undefined,{maximumFractionDigits:d}));
const ACR = new Set(["ci","pi","ui","ceac","ceaf","evpi","nmb","icer","daly","dalys","qaly","qalys","wtp","who","dhs","rct","psa","ess","od","or","rr","ve","wape","mape","rmse","h1","h2","h3"]);
function humanize(slug) {
  let s = String(slug || "").trim();
  if (!s) return "";
  let suf = "";
  const rules = [[/_pct$/i," (%)"],[/_percent$/i," (%)"],[/_usd$/i," (US$)"],[/_days$/i," (days)"],[/_months$/i," (months)"],[/_years$/i," (years)"],[/_or$/i," (OR)"],[/_rr$/i," (RR)"]];
  for (const [re, r] of rules) { if (re.test(s)) { s = s.replace(re, ""); suf = r; break; } }
  return s.split(/[_\s]+/).filter(Boolean).map((t, i) => {
    const tl = t.toLowerCase();
    if (ACR.has(tl)) return tl.toUpperCase();
    return i === 0 ? (t[0].toUpperCase() + t.slice(1).toLowerCase()) : t.toLowerCase();
  }).join(" ") + suf;
}
function goTab(name) {
  document.querySelectorAll(".step-tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  window.scrollTo({top: 0, behavior: "smooth"});
}
document.querySelectorAll(".step-tab").forEach(b => b.addEventListener("click", () => goTab(b.dataset.tab)));

// Tooltip helper
const tip = $("#tooltip");
function showTip(ev, htmlTxt) {
  tip.innerHTML = htmlTxt;
  tip.style.display = "block";
  tip.style.left = Math.min(window.innerWidth - 300, ev.clientX + 14) + "px";
  tip.style.top = Math.min(window.innerHeight - 130, ev.clientY + 14) + "px";
}
function hideTip() { tip.style.display = "none"; }

// Header & stepper status dots
$("#hdr-title").textContent = D.title || "Progressive Confidence Modeling Workbench";
$("#hdr-ws").textContent = `Workspace: ${D.workspace_name || ""}`;
const mode = (D.status && D.status.mode) || "standard";
$("#hdr-mode").textContent = mode === "deep" ? "Deep Mode (H1 + H2 Ensemble)" : "Standard Mode";
const cred = D.credibility || {};
const credCls = cred.tier === "high" ? "ok" : (cred.tier === "moderate" ? "info" : "warn");
$("#hdr-cred-pill").className = "pill " + credCls;
$("#hdr-cred-pill").textContent = cred.badge || "CALIBRATION PENDING";
if (D.verifier) {
  $("#hdr-ver-pill").className = "pill " + (D.verifier.ok ? "ok" : "err");
  $("#hdr-ver-pill").textContent = D.verifier.ok ? "Verifier: PASS" : `Verifier: ${(D.verifier.hard_failures||[]).length} Fail`;
  $("#dot-5").className = "dot " + (D.verifier.ok ? "ok" : "err");
} else {
  $("#hdr-ver-pill").textContent = "Verifier: Not run";
}
$("#dot-3").className = "dot " + (cred.tier === "high" ? "ok" : (cred.tier === "moderate" ? "warn" : "err"));
const benchAll = Object.values(D.benchmarks || {}).flat();
if (benchAll.length) {
  const bp = benchAll.filter(b => b.passed).length / benchAll.length;
  $("#dot-2").className = "dot " + (bp >= 0.8 ? "ok" : (bp >= 0.5 ? "warn" : "err"));
}
if ((D.scenarios || []).length) $("#dot-4").className = "dot ok";

// ================= STEP 1: EMPIRICAL REALITY =================
const ms = D.model_spec || {};
$("#question-box").textContent = ms.question || D.title || "Quantitative policy modeling evaluation.";
const calRows = D.calibration_fit || [];
const hypSuffixRe = /(__?h\d+|__?hyp_?\d+)$/i;
const hypOrRoRe = /(__?h\d+|__?hyp_?\d+|_ro_.*)(?:_ro_.*)?$/i;
const allCalMetrics = [...new Set(calRows.map(r => r.metric))];
const primaryCalMetrics = allCalMetrics.filter(m => {
  const baseH = m.replace(hypSuffixRe, "");
  if (baseH !== m && allCalMetrics.includes(baseH)) return false;
  const baseRo = m.replace(hypOrRoRe, "");
  if (baseRo !== m && allCalMetrics.includes(baseRo)) return false;
  return true;
});
const trainSplits = new Set(["train", "fit", "calibration", "in_sample"]);
const holdSplits = new Set(["holdout", "test", "validation", "oos"]);
const rollSplits = new Set(["rolling_origin", "rolling", "cv", "backtest"]);
const isRollSplit = s => rollSplits.has(s) || /^(rolling_|ro_|backtest_|cv_)/i.test(String(s || ""));

const ds = D.data_summary || {};
const dataKpis = [
  ["Primary Datasets", ds.n_datasets ? `${ds.n_datasets} (${ds.n_datasets_with_url} URL-verified)` : String((D.verifier?.metrics?.n_datasets_verified) || "—")],
  ["Verified Papers", String((D.bibliography?.papers || []).length)],
  ["Sourced Parameters", String((D.bibliography?.parameters || []).length)],
  ["Calibration Observations", `${calRows.filter(r => trainSplits.has(r.split) && primaryCalMetrics.includes(r.metric)).length} train · ${calRows.filter(r => holdSplits.has(r.split) && primaryCalMetrics.includes(r.metric)).length} holdout`],
];
$("#data-kpis").innerHTML = dataKpis.map(([l,v]) => `<div class="kpi"><div class="kpi-lbl">${esc(l)}</div><div class="kpi-val" style="font-size:17px;">${esc(v)}</div></div>`).join("");
if (ds.forensics_md) {
  $("#forensics-card").style.display = "block";
  $("#forensics-box").textContent = ds.forensics_md;
}

function renderObservedPreview() {
  const m0 = primaryCalMetrics[0];
  if (!m0) { $("#obs-grid").innerHTML = `<div class="muted">No observed series loaded yet.</div>`; return; }
  const rowsM = calRows.filter(r => r.metric === m0 && (trainSplits.has(r.split) || holdSplits.has(r.split)) && r.observed !== null);
  const strata = [...new Set(rowsM.map(r => r.stratum))].slice(0, 6);
  $("#obs-grid").innerHTML = strata.map((st, idx) => {
    const pts = rowsM.filter(r => r.stratum === st).sort((a,b) => Number(a.period)-Number(b.period) || a.period.localeCompare(b.period));
    const W = 400, H = 190, P = {l:48, r:16, t:16, b:30};
    const vals = pts.map(p => p.observed);
    let ymin = Math.min(0, ...vals), ymax = Math.max(...vals) * 1.12;
    if (ymax <= ymin) ymax = ymin + 1;
    const sx = i => P.l + (pts.length === 1 ? (W-P.l-P.r)/2 : i*(W-P.l-P.r)/(pts.length-1));
    const sy = v => P.t + (ymax - v)*(H-P.t-P.b)/(ymax - ymin);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#fff;">`;
    const firstHo = pts.findIndex(p => holdSplits.has(p.split));
    if (firstHo >= 0) {
      const x0 = firstHo > 0 ? (sx(firstHo-1)+sx(firstHo))/2 : P.l;
      svg += `<rect x="${x0}" y="${P.t}" width="${W-P.r-x0}" height="${H-P.t-P.b}" fill="#fef3c7" opacity="0.55"/>`;
      svg += `<text x="${x0+4}" y="${P.t+12}" font-size="9.5" fill="#92400e" font-weight="700">Holdout</text>`;
    }
    for (let k=0;k<=3;k++){
      const yv = ymin + k*(ymax-ymin)/3, yp = sy(yv);
      svg += `<line x1="${P.l}" y1="${yp}" x2="${W-P.r}" y2="${yp}" stroke="#e2e8f0" stroke-dasharray="2,2"/>`;
      svg += `<text x="${P.l-6}" y="${yp+3}" font-size="9" fill="#64748b" text-anchor="end">${esc(fmt(yv,1))}</text>`;
    }
    if (pts.length >= 2) {
      svg += `<polyline fill="none" stroke="#334155" stroke-width="1.6" stroke-dasharray="3,2" points="${pts.map((p,i)=>`${sx(i)},${sy(p.observed)}`).join(" ")}"/>`;
    }
    const stepL = Math.max(1, Math.ceil(pts.length/6));
    pts.forEach((p,i) => {
      const x = sx(i), y = sy(p.observed), isHo = holdSplits.has(p.split);
      if (i % stepL === 0 || i === pts.length-1) svg += `<text x="${x}" y="${H-10}" font-size="9" fill="#475569" text-anchor="middle">${esc(p.period)}</text>`;
      svg += `<circle cx="${x}" cy="${y}" r="4" fill="${isHo?'#fff':'#0f2342'}" stroke="#0f2342" stroke-width="1.6"/>`;
    });
    svg += `</svg>`;
    return `<div class="sm-card"><div class="sm-head"><span>${esc(humanize(m0))} — ${esc(st)}</span><span class="pill neutral">${pts.length} pts</span></div>${svg}</div>`;
  }).join("");
}
renderObservedPreview();

const papers = (D.bibliography && D.bibliography.papers) || [];
const bibParams = (D.bibliography && D.bibliography.parameters) || [];
$("#bib-cnt").textContent = papers.length;
$("#param-cnt").textContent = bibParams.length;
function renderBib() {
  const q = ($("#bib-filter").value || "").toLowerCase();
  const rows = papers.filter(p => !q || JSON.stringify(p).toLowerCase().includes(q));
  $("#bib-table tbody").innerHTML = rows.slice(0, 120).map(p => `<tr>
    <td class="mono">${esc(p.year || "—")}</td>
    <td><b>${esc(p.title || p.citation || p.id || "—")}</b><div class="muted">${esc(p.authors || p.journal || "")}</div></td>
    <td class="mono">${esc(p.doi || p.pmid || p.id || "—")}</td>
  </tr>`).join("") || `<tr><td colspan="3" class="muted">No papers loaded.</td></tr>`;
}
$("#bib-filter").oninput = renderBib;
renderBib();
$("#param-table tbody").innerHTML = bibParams.slice(0, 150).map(p => `<tr>
  <td><b>${esc(humanize(p.name || p.id || "—"))}</b></td>
  <td class="mono">${fmt(Number(p.value ?? p.point))} ${esc(p.units || "")}</td>
  <td class="muted">${esc(p.source || p.citation || "—")}</td>
</tr>`).join("") || `<tr><td colspan="3" class="muted">No sourced parameters loaded.</td></tr>`;

// ================= STEP 2: MODEL & BIOLOGY =================
function renderArchitecture() {
  const items = [
    ["Geography", ms.geography],
    ["Model Paradigm", ms.paradigm],
    ["Target Population", ms.target_population],
    ["Time Horizon", ms.time_horizon],
  ].filter(x => x[1]);
  let h = `<div class="grid">` + items.map(([l,v]) => `<div class="kpi"><div class="kpi-lbl">${esc(l)}</div><div class="kpi-sub" style="font-weight:600;color:#0f2342;">${esc(v)}</div></div>`).join("") + `</div>`;
  if (ms.compartments && ms.compartments.length) {
    h += `<div style="margin-top:12px;"><div class="kpi-lbl">Model Compartments / States</div><div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:5px;">` +
      ms.compartments.map(c => `<span class="pill info">${esc(c)}</span>`).join("") + `</div></div>`;
  }
  if (ms.comparators && ms.comparators.length) {
    h += `<div style="margin-top:12px;"><div class="kpi-lbl">Evaluated Policy Portfolios / Comparators</div><ul style="margin:5px 0 0;padding-left:18px;font-size:12.5px;">` +
      ms.comparators.map(c => `<li>${esc(c)}</li>`).join("") + `</ul></div>`;
  }
  const hyps = (D.calibration_meta && D.calibration_meta.hypotheses) || null;
  if (hyps && typeof hyps === "object") {
    h += `<div style="margin-top:12px;"><div class="kpi-lbl">Competing Structural Hypotheses (Deep Mode)</div><div class="grid" style="margin-top:6px;">` +
      Object.entries(hyps).map(([k,v]) => {
        const txt = (v && typeof v === "object") ? (v.name || v.description || JSON.stringify(v)) : humanize(String(v));
        return `<div class="kpi"><div class="kpi-lbl">${esc(k.toUpperCase())}</div><div class="kpi-sub">${esc(txt)}</div></div>`;
      }).join("") + `</div></div>`;
  }
  const preCal = (D.calibration_meta && D.calibration_meta.pre_calibration) || null;
  if (preCal && typeof preCal === "object") {
    const ppc = preCal.prior_predictive || preCal.prior_predictive_check || null;
    const src = preCal.synthetic_recovery || preCal.synthetic_recovery_check || null;
    const pills = [];
    if (ppc && typeof ppc === "object") {
      const cov = ppc.coverage_frac ?? ppc.coverage_95 ?? ppc.coverage_rate ?? null;
      const ok = ppc.ok !== false && ppc.status !== "prior_mismatch";
      pills.push(`<span class="pill ${ok?'ok':'warn'}">Prior Predictive: ${ok?'PASS':'CHECK'}${cov!==null?' ('+(Number(cov)*100).toFixed(0)+'% cov)':''}</span>`);
    }
    if (src && typeof src === "object") {
      const ok = src.ok !== false && src.recovery_ok !== false;
      let sh = src.mean_shrinkage ?? null;
      if (sh === null && src.parameters && typeof src.parameters === "object") {
        const vals = Object.values(src.parameters).map(x => Number(x && x.mean_shrinkage)).filter(v => isFinite(v));
        if (vals.length) sh = vals.reduce((a,b) => a + b, 0) / vals.length;
      }
      pills.push(`<span class="pill ${ok?'ok':'warn'}">Synthetic Recovery: ${ok?'PASS':'CHECK'}${sh!==null?' (shrinkage '+(Number(sh)*100).toFixed(0)+'%)':''}</span>`);
    }
    if (pills.length) {
      h += `<div style="margin-top:12px;"><div class="kpi-lbl">Pre-Calibration Sanity Gate</div><div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:5px;">` + pills.join("") + `</div></div>`;
    }
  }
  $("#arch-box").innerHTML = h || `<div class="muted">Model architecture summary will appear once <code>model_spec.yaml</code> is generated.</div>`;
}
renderArchitecture();

// Benchmark Forest Plot SVG
const benchMap = D.benchmarks || {};
const benchKeys = Object.keys(benchMap);
if (benchKeys.length > 1) {
  $("#bench-model-sel").style.display = "inline-block";
  $("#bench-model-sel").innerHTML = benchKeys.map(k => `<option value="${esc(k)}">Hypothesis: ${esc(k.toUpperCase())}</option>`).join("");
  $("#bench-model-sel").onchange = renderBenchForest;
}
function renderBenchForest() {
  const key = benchKeys.length > 1 ? $("#bench-model-sel").value : benchKeys[0];
  const rows = (key && benchMap[key]) || [];
  if (!rows.length) { $("#bench-svg-wrap").innerHTML = `<div class="muted">No external biological/trial benchmark replays logged in <code>calibration.json</code>.</div>`; return; }
  const W = 820, rowH = 30, P = {l:320, r:36, t:22, b:38}, H = P.t + P.b + rows.length * rowH;
  const ratios = rows.flatMap(b => {
    const den = Math.abs(b.target) > 1e-12 ? Math.abs(b.target) : 1;
    const out = [b.modeled / den];
    if (b.ci_low !== null) out.push(b.ci_low / den);
    if (b.ci_high !== null) out.push(b.ci_high / den);
    return out;
  });
  const xmin = Math.max(0, Math.min(0.45, ...ratios) * 0.85), xmax = Math.max(1.45, ...ratios) * 1.08;
  const sx = v => P.l + (v - xmin) * (W - P.l - P.r) / (xmax - xmin);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#fff;border:1px solid var(--border);border-radius:8px;">`;
  for (let t = 0; t <= 4; t++) {
    const xv = xmin + t * (xmax - xmin) / 4, xp = sx(xv);
    svg += `<line x1="${xp}" y1="${P.t}" x2="${xp}" y2="${H-P.b}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${xp}" y="${H-16}" font-size="10" fill="#64748b" text-anchor="middle">${xv.toFixed(2)}</text>`;
  }
  svg += `<line x1="${sx(1.0)}" y1="${P.t}" x2="${sx(1.0)}" y2="${H-P.b}" stroke="#0f2342" stroke-width="1.3" stroke-dasharray="4,3"/>`;
  rows.forEach((b, i) => {
    const y = P.t + i * rowH + rowH / 2;
    const den = Math.abs(b.target) > 1e-12 ? Math.abs(b.target) : 1;
    const r = b.modeled / den;
    const tag = b.role.includes("indep") ? " [Independent]" : (b.role.includes("anchor") ? " [Anchored]" : "");
    svg += `<text x="${P.l-10}" y="${y+4}" font-size="11" fill="#1e293b" text-anchor="end">${esc((b.label + tag).slice(0,48))}</text>`;
    if (b.ci_low !== null && b.ci_high !== null) {
      svg += `<line x1="${sx(Math.min(b.ci_low/den, b.ci_high/den))}" y1="${y}" x2="${sx(Math.max(b.ci_low/den, b.ci_high/den))}" y2="${y}" stroke="#cbd5e1" stroke-width="8" stroke-linecap="round"/>`;
    }
    const col = b.passed ? "#15803d" : "#dc2626";
    svg += `<circle cx="${sx(r)}" cy="${y}" r="5.5" fill="${col}" stroke="#fff" stroke-width="1.4" class="bench-pt" data-i="${i}" style="cursor:pointer;"/>`;
  });
  svg += `<text x="${(P.l+W-P.r)/2}" y="${H-3}" font-size="10.5" fill="#475569" text-anchor="middle">Model / Published Target Ratio (1.0 = exact match)</text></svg>`;
  $("#bench-svg-wrap").innerHTML = svg;
  document.querySelectorAll(".bench-pt").forEach(el => {
    const b = rows[Number(el.dataset.i)];
    el.onmousemove = ev => showTip(ev, `<b>${esc(b.label)}</b><br>Modeled: <b>${fmt(b.modeled)}</b> vs Target: <b>${fmt(b.target)}</b><br>CI: [${fmt(b.ci_low)}, ${fmt(b.ci_high)}] &middot; <b>${b.passed?'PASS':'MISS'}</b><br>${esc(b.note)}`);
    el.onmouseleave = hideTip;
  });
}
renderBenchForest();

// Identifiability Bars (with per-hypothesis switcher!)
const identObj = (D.calibration_meta && D.calibration_meta.identifiability) || {by_model: {}};
const identModels = Object.keys(identObj.by_model || {});
if (identModels.length > 1) {
  $("#ident-model-sel").style.display = "inline-block";
  $("#ident-model-sel").innerHTML = identModels.map(k => `<option value="${esc(k)}">Hypothesis: ${esc(k.toUpperCase())}</option>`).join("");
  $("#ident-model-sel").onchange = renderIdent;
}
function renderIdent() {
  const key = identModels.length > 1 ? $("#ident-model-sel").value : identModels[0];
  const params = (key && identObj.by_model[key]) || [];
  if (!params.length) { $("#ident-bars").innerHTML = `<div class="muted">No identifiability contraction data in <code>calibration.json</code> yet.</div>`; return; }
  const sorted = params.slice().sort((a,b) => (b.contraction_pct||0) - (a.contraction_pct||0));
  $("#ident-bars").innerHTML = sorted.map(p => {
    const pct = Math.max(0, Math.min(100, Number(p.contraction_pct || 0)));
    const cls = String(p.classification || "").toLowerCase();
    const col = cls.includes("constrain") ? "#15803d" : (cls.includes("prior") ? "#dc2626" : "#d97706");
    const wall = (p.boundary_hit || (p.boundary_mass && p.boundary_mass >= 0.3)) ? `<span class="pill err">BOUND</span>` : "";
    return `<div class="bar-row">
      <div><b>${esc(p.label || humanize(p.name))}</b> ${wall}<div class="muted">med ${fmt(p.post_median, 3)}</div></div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div>
      <div class="mono" style="text-align:right;">${pct.toFixed(0)}%</div>
    </div>`;
  }).join("");
}
renderIdent();

// ================= STEP 3: CALIBRATION & TRUST GATE =================
function renderCredibilityBox() {
  const c = D.credibility || {};
  const box = $("#cred-box");
  box.className = "verdict-box " + (c.tier || "moderate");
  const kpiStr = [
    c.train_wape !== null ? `Train WAPE: <b>${(c.train_wape*100).toFixed(1)}%</b>` : null,
    c.holdout_wape !== null ? `Holdout WAPE: <b>${(c.holdout_wape*100).toFixed(1)}%</b>` : null,
    c.holdout_wis !== null && c.holdout_wis !== undefined ? `Holdout WIS: <b>${fmt(c.holdout_wis, 2)}</b>${c.holdout_log_wis!=null?' (log '+fmt(c.holdout_log_wis,2)+')':''}` : null,
    c.rolling_origin_wape !== null ? `Rolling-Origin WAPE: <b>${(c.rolling_origin_wape*100).toFixed(1)}%</b>` : null,
    c.holdout_ci_coverage ? `Holdout 95% PI Cov: <b>${esc(c.holdout_ci_coverage)}</b>` : null,
    c.lag1_resid_autocorr !== null && c.lag1_resid_autocorr !== undefined ? `Lag-1 Resid r: <b>${fmt(c.lag1_resid_autocorr, 2)}</b>` : null,
    c.benchmark_pass ? `Benchmarks: <b>${esc(c.benchmark_pass)}</b>` : null,
  ].filter(Boolean).join(" &middot; ");
  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
      <div><span class="pill ${credCls}" style="font-size:12px;">${esc(c.badge || "CALIBRATION AUDIT")}</span> <b style="margin-left:8px;color:var(--navy);">${esc(c.headline || "")}</b></div>
      <div style="font-size:12px;color:var(--slate);">${kpiStr}</div>
    </div>
    <div class="verdict-cols">
      <div class="verdict-col"><b style="color:var(--emerald);">What This Fit Supports</b><ul>${(c.supports||[]).map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>
      <div class="verdict-col"><b style="color:var(--amber);">Where Caution / Qualification Is Required</b><ul>${(c.cautions||[]).length ? c.cautions.map(x=>`<li>${esc(x)}</li>`).join("") : "<li>No major calibration caveats detected.</li>"}</ul></div>
    </div>`;
}
renderCredibilityBox();

$("#cal-metric").innerHTML = primaryCalMetrics.map(m => `<option value="${esc(m)}">${esc(humanize(m))}</option>`).join("") || `<option value="">(no data)</option>`;
function renderCalSmallMultiples() {
  const m = $("#cal-metric").value;
  const view = $("#cal-view").value;
  const isLog = $("#cal-scale").value === "log";
  const showOverlay = $("#cal-overlay").value === "all";
  const matchSplit = s => view === "rolling" ? isRollSplit(s) : (trainSplits.has(s) || holdSplits.has(s));
  let baseRows = calRows.filter(r => r.metric === m && matchSplit(r.split));
  let isFoldGrouped = false;
  if (view === "rolling" && !baseRows.length) {
    // Match rolling-origin fold metrics like `<base>_ro_fit2015_2018` (excluding companion _h1/_h2 streams)
    baseRows = calRows.filter(r => isRollSplit(r.split) && r.metric.startsWith(m + "_ro") && !/_h\d+_ro/i.test(r.metric));
    isFoldGrouped = baseRows.length > 0;
  }
  if (!baseRows.length) {
    $("#cal-sm-grid").innerHTML = `<div class="muted">No ${view === "rolling" ? "rolling-origin" : "train/holdout"} rows found for ${esc(humanize(m))}.</div>`;
    return;
  }
  const findHypMetric = (baseM, hTag) => {
    const low = baseM.toLowerCase();
    if (isFoldGrouped) {
      const roSuf = baseM.slice(m.length);
      return allCalMetrics.find(x => x.toLowerCase() === (m + "_" + hTag + roSuf).toLowerCase() || x.toLowerCase() === (baseM + "_" + hTag).toLowerCase());
    }
    return allCalMetrics.find(x => x.toLowerCase() === (low + "_" + hTag) || x.toLowerCase() === (low + "__" + hTag));
  };
  const cardKeys = isFoldGrouped
    ? [...new Set(baseRows.map(r => r.metric + "||" + r.stratum))].sort()
    : [...new Set(baseRows.map(r => m + "||" + r.stratum))].sort();
  const wapeOf = arr => {
    const us = arr.filter(p => p.observed !== null && p.modeled !== null);
    const den = us.reduce((s,p) => s + Math.abs(p.observed), 0);
    return den > 1e-12 ? us.reduce((s,p) => s + Math.abs(p.modeled - p.observed), 0) / den : null;
  };
  const cardRowsList = [];
  $("#cal-sm-grid").innerHTML = cardKeys.map((ck, sIdx) => {
    const [curM, st] = ck.split("||");
    const pts = baseRows.filter(r => r.metric === curM && r.stratum === st).sort((a,b) => Number(a.period)-Number(b.period) || a.period.localeCompare(b.period));
    cardRowsList.push(pts);
    const h1Met = findHypMetric(curM, "h1");
    const h2Met = findHypMetric(curM, "h2");
    const h1Map = new Map((showOverlay && h1Met ? calRows.filter(r => r.metric === h1Met && r.stratum === st && matchSplit(r.split)) : []).map(r => [r.period + "|" + r.split, r]));
    const h2Map = new Map((showOverlay && h2Met ? calRows.filter(r => r.metric === h2Met && r.stratum === st && matchSplit(r.split)) : []).map(r => [r.period + "|" + r.split, r]));
    const cardTitle = isFoldGrouped ? `${st} · ${humanize(curM.slice(m.length + 1))}` : st;
    const tr = pts.filter(p => trainSplits.has(p.split)), ho = pts.filter(p => holdSplits.has(p.split));
    const wTr = wapeOf(tr), wHo = wapeOf(view === "rolling" ? pts : ho);
    const W = 430, H = 235, P = {l:52, r:16, t:18, b:36};
    const vals = [];
    pts.forEach(p => {
      [p.observed, p.modeled, p.ci_low, p.ci_high].forEach(v => { if (v !== null && (!isLog || v > 0)) vals.push(v); });
      const k = p.period + "|" + p.split;
      if (h1Map.has(k) && h1Map.get(k).modeled !== null && (!isLog || h1Map.get(k).modeled > 0)) vals.push(h1Map.get(k).modeled);
      if (h2Map.has(k) && h2Map.get(k).modeled !== null && (!isLog || h2Map.get(k).modeled > 0)) vals.push(h2Map.get(k).modeled);
    });
    if (!vals.length) return `<div class="sm-card"><div class="sm-head">${esc(cardTitle)}</div><div class="muted">No positive values for Log10 scale.</div></div>`;
    const tf = v => isLog ? Math.log10(Math.max(v, 1e-6)) : v;
    let ymin = Math.min(...vals.map(tf)), ymax = Math.max(...vals.map(tf));
    if (Math.abs(ymax - ymin) < 1e-9) { ymin -= 1; ymax += 1; }
    const pad = (ymax - ymin) * 0.1; ymin -= pad; ymax += pad;
    const sx = i => P.l + (pts.length === 1 ? (W-P.l-P.r)/2 : i*(W-P.l-P.r)/(pts.length-1));
    const sy = v => P.t + (ymax - tf(v))*(H-P.t-P.b)/(ymax - ymin);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#fff;">`;
    const firstHo = pts.findIndex(p => holdSplits.has(p.split));
    if (firstHo >= 0) {
      const x0 = firstHo > 0 ? (sx(firstHo-1)+sx(firstHo))/2 : P.l;
      svg += `<rect x="${x0}" y="${P.t}" width="${W-P.r-x0}" height="${H-P.t-P.b}" fill="#fef3c7" opacity="0.5"/>`;
      svg += `<text x="${x0+4}" y="${P.t+12}" font-size="9.5" fill="#92400e" font-weight="700">Holdout</text>`;
    }
    for (let k=0;k<=3;k++) {
      const yv = ymin + k*(ymax-ymin)/3, yp = P.t + (ymax-yv)*(H-P.t-P.b)/(ymax-ymin);
      svg += `<line x1="${P.l}" y1="${yp}" x2="${W-P.r}" y2="${yp}" stroke="#e2e8f0" stroke-dasharray="2,2"/>`;
      svg += `<text x="${P.l-6}" y="${yp+3}" font-size="9.5" fill="#64748b" text-anchor="end">${esc(fmt(isLog ? Math.pow(10,yv) : yv, 1))}</text>`;
    }
    const band = pts.map((p,i)=>({i,lo:p.ci_low,hi:p.ci_high})).filter(b => b.lo!==null && b.hi!==null && (!isLog || (b.lo>0 && b.hi>0)));
    if (band.length >= 2) {
      const top = band.map(b => `${sx(b.i)},${sy(b.hi)}`).join(" ");
      const bot = band.slice().reverse().map(b => `${sx(b.i)},${sy(b.lo)}`).join(" ");
      svg += `<polygon points="${top} ${bot}" fill="#93c5fd" opacity="0.32"/>`;
    }
    if (h1Map.size) {
      const p1 = pts.map((p,i) => ({i, v: h1Map.get(p.period+"|"+p.split)?.modeled})).filter(b => b.v!=null && (!isLog || b.v>0));
      if (p1.length >= 2) svg += `<polyline fill="none" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="4,2" points="${p1.map(b=>`${sx(b.i)},${sy(b.v)}`).join(" ")}"/>`;
    }
    if (h2Map.size) {
      const p2 = pts.map((p,i) => ({i, v: h2Map.get(p.period+"|"+p.split)?.modeled})).filter(b => b.v!=null && (!isLog || b.v>0));
      if (p2.length >= 2) svg += `<polyline fill="none" stroke="#d97706" stroke-width="1.6" stroke-dasharray="2,2" points="${p2.map(b=>`${sx(b.i)},${sy(b.v)}`).join(" ")}"/>`;
    }
    const modPts = pts.map((p,i)=>({i,v:p.modeled})).filter(b => b.v!==null && (!isLog || b.v>0));
    if (modPts.length >= 2) svg += `<polyline fill="none" stroke="#0f2342" stroke-width="2.2" points="${modPts.map(b=>`${sx(b.i)},${sy(b.v)}`).join(" ")}"/>`;
    const stepL = Math.max(1, Math.ceil(pts.length/6));
    pts.forEach((p,i) => {
      const x = sx(i);
      if (i % stepL === 0 || i === pts.length-1) svg += `<text x="${x}" y="${H-10}" font-size="9" fill="#475569" text-anchor="middle">${esc(p.period)}</text>`;
      if (p.observed !== null && (!isLog || p.observed > 0)) {
        const inPi = (p.ci_low === null || p.ci_high === null) || (p.observed >= p.ci_low && p.observed <= p.ci_high);
        svg += `<circle cx="${x}" cy="${sy(p.observed)}" r="4" fill="${inPi?'#0f766e':'#dc2626'}" stroke="#fff" stroke-width="1.1" class="cal-pt" data-s="${sIdx}" data-i="${i}" style="cursor:pointer;"/>`;
      }
    });
    svg += `</svg>`;
    const subTxt = view === "rolling"
      ? `Rolling WAPE: <b>${wHo!==null?(wHo*100).toFixed(1)+'%':'—'}</b>`
      : `Train WAPE: <b>${wTr!==null?(wTr*100).toFixed(1)+'%':'—'}</b> &middot; Holdout WAPE: <b>${wHo!==null?(wHo*100).toFixed(1)+'%':'—'}</b>`;
    return `<div class="sm-card"><div class="sm-head"><span>${esc(cardTitle)}</span><span class="pill neutral">${pts.length} pts</span></div><div class="sm-sub">${subTxt}</div>${svg}</div>`;
  }).join("");

  // Attach hover tooltips cleanly
  document.querySelectorAll(".cal-pt").forEach(el => {
    const p = cardRowsList[Number(el.dataset.s)][Number(el.dataset.i)];
    el.onmousemove = ev => showTip(ev, `<b>${esc(p.stratum)} &middot; ${esc(p.period)} (${esc(p.split)})</b><br>Observed: <b>${fmt(p.observed)}</b><br>Modeled: <b>${fmt(p.modeled)}</b><br>95% PI: [${fmt(p.ci_low)}, ${fmt(p.ci_high)}]`);
    el.onmouseleave = hideTip;
  });
}
["#cal-metric","#cal-view","#cal-scale","#cal-overlay"].forEach(s => $(s).onchange = renderCalSmallMultiples);
renderCalSmallMultiples();

// Stacking card
const stk = D.calibration_meta && D.calibration_meta.ensemble_stacking;
if (stk && stk.weights) {
  const ws = Object.entries(stk.weights);
  const rel = stk.stacking_reliability || (stk.effective_n_models <= 1.05 ? "collapsed_single_model" : "ok");
  const relCls = rel === "ok" ? "ok" : "warn";
  $("#stack-box").innerHTML = ws.map(([k,w]) => `<div class="bar-row"><div><b>${esc(k.toUpperCase())}</b></div><div class="bar-track"><div class="bar-fill" style="width:${(Number(w)*100).toFixed(1)}%;background:#2563eb;"></div></div><div class="mono" style="text-align:right;">${(Number(w)*100).toFixed(1)}%</div></div>`).join("") +
    `<div style="margin-top:8px;font-size:12.5px;color:var(--slate);">Effective models: <b>${fmt(stk.effective_n_models, 2)}</b> &middot; Stacked LPD: <b>${fmt(stk.stacked_lpd, 2)}</b> &middot; Status: <span class="pill ${relCls}">${esc(rel)}</span>` +
    (stk.min_fold_ess_observed !== undefined ? ` &middot; Min Fold ESS: <b>${fmt(stk.min_fold_ess_observed, 1)}</b>` : "") + `</div>` +
    (stk.stacking_collapse_warning ? `<div style="margin-top:6px;font-size:12px;color:var(--amber);"><b>Note:</b> ${esc(stk.stacking_collapse_warning)}</div>` : "");
} else {
  $("#stack-card").style.display = "none";
}

// ================= STEP 4: POLICY IMPACT & STRESS-TEST =================
const ans = D.answer || {};
const rec = ans.recommendation || ans.recommended_strategy || ans.policy_recommendation || (ans.decisions && (ans.decisions.primary_recommendation || ans.decisions.recommendation || ans.decisions.headline)) || "Policy counterfactuals not yet generated.";
$("#rec-text").innerHTML = `<b>Recommended Strategy:</b> ${esc(typeof rec === "string" ? rec : JSON.stringify(rec))}`;
const scalars = ans.scalar_outputs || ans.headline_metrics || {};
const flatKpis = [];
for (const [k,v] of Object.entries(scalars)) {
  if (typeof v === "number" && isFinite(v)) flatKpis.push([humanize(k), fmt(v)]);
}
$("#headline-kpis").innerHTML = flatKpis.slice(0, 6).map(([l,v]) => `<div class="kpi"><div class="kpi-lbl">${esc(l)}</div><div class="kpi-val">${esc(v)}</div></div>`).join("") || `<div class="muted">Run policy analysis to populate headline metrics.</div>`;

const scens = D.scenarios || [];
const nonSubScens = scens.filter(r => !/(__H\d|__sens_|__tier_|__dr\d)/i.test(r.scenario) && !/^ensemble_decision$/i.test(r.scenario));
const activeScens = nonSubScens.length ? nonSubScens : scens;
const allScenMetrics = [...new Set(activeScens.map(r => r.metric))].sort();
const primaryScenMetrics = allScenMetrics.filter(m => !/_h\d+$/i.test(m));
const epiPriority = m => {
  if (/prob_interrupt|eradicat/i.test(m)) return 0;
  if (/avert/i.test(m)) return 1;
  if (/case|death|infect|hospital/i.test(m)) return 2;
  if (/daly|qaly|life/i.test(m)) return 3;
  return 4;
};
const epiMetrics = primaryScenMetrics
  .filter(m => !/cost|usd|budget|nmb|icer|spend|price|evpi|monetary|prob_annual|prob_cost|prob_incremental/i.test(m))
  .sort((a,b) => epiPriority(a) - epiPriority(b) || a.localeCompare(b));

// 4A: Epidemiological Impact BEFORE Dollars (with optional H1 / H2 structural markers!)
let selectedEpiMetric = epiMetrics[0] || "";
function renderEpiImpact() {
  if (!epiMetrics.length) { $("#epi-bars-wrap").innerHTML = `<div class="muted">No epidemiological outcome metrics found in scenarios.csv yet.</div>`; return; }
  $("#epi-metric-chips").innerHTML = epiMetrics.slice(0, 8).map(m => `<button class="chip ${m===selectedEpiMetric?'active':''}" data-m="${esc(m)}">${esc(humanize(m))}</button>`).join("");
  document.querySelectorAll("#epi-metric-chips .chip").forEach(btn => btn.onclick = () => { selectedEpiMetric = btn.dataset.m; renderEpiImpact(); });
  const persp0 = activeScens.find(r => r.metric === selectedEpiMetric)?.perspective || "health_system";
  const rows = activeScens.filter(r => r.metric === selectedEpiMetric && r.perspective === persp0);
  if (!rows.length) return;
  const h1Map = new Map(activeScens.filter(r => r.metric === selectedEpiMetric + "_h1" && r.perspective === persp0).map(r => [r.scenario, r.point]));
  const h2Map = new Map(activeScens.filter(r => r.metric === selectedEpiMetric + "_h2" && r.perspective === persp0).map(r => [r.scenario, r.point]));
  const allVals = rows.flatMap(r => [r.point, r.ci_low, r.ci_high, h1Map.get(r.scenario), h2Map.get(r.scenario)].filter(v => v != null && isFinite(v)));
  const minV = Math.min(0, ...allVals), maxV = Math.max(0, ...allVals, 1e-9);
  const span = Math.max(maxV - minV, 1e-9);
  const W = 820, rowH = 34, P = {l:255, r:105, t:18, b:24}, H = P.t + P.b + rows.length * rowH;
  const sx = v => P.l + ((v - minV) / span) * (W - P.l - P.r);
  const x0 = sx(0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#fff;border:1px solid var(--border);border-radius:8px;">`;
  if (minV < 0) svg += `<line x1="${x0}" y1="${P.t}" x2="${x0}" y2="${H-P.b}" stroke="#64748b" stroke-width="1"/>`;
  rows.forEach((r, i) => {
    const y = P.t + i * rowH + rowH / 2;
    const x1 = sx(r.point);
    const bx = Math.min(x0, x1), bw = Math.max(2, Math.abs(x1 - x0));
    svg += `<text x="${P.l-10}" y="${y+4}" font-size="11.5" fill="#0f2342" font-weight="600" text-anchor="end">${esc(humanize(r.scenario).slice(0,34))}</text>`;
    svg += `<rect x="${bx}" y="${y-9}" width="${bw}" height="18" rx="4" fill="${r.point < 0 ? '#dc2626' : '#0d9488'}" opacity="0.78"/>`;
    if (r.ci_low !== null && r.ci_high !== null) {
      svg += `<line x1="${sx(r.ci_low)}" y1="${y}" x2="${sx(r.ci_high)}" y2="${y}" stroke="#0f2342" stroke-width="1.6"/>`;
    }
    if (h1Map.has(r.scenario)) svg += `<circle cx="${sx(h1Map.get(r.scenario))}" cy="${y-4}" r="3.5" fill="#2563eb" stroke="#fff" stroke-width="1"><title>H1: ${fmt(h1Map.get(r.scenario))}</title></circle>`;
    if (h2Map.has(r.scenario)) svg += `<circle cx="${sx(h2Map.get(r.scenario))}" cy="${y+4}" r="3.5" fill="#d97706" stroke="#fff" stroke-width="1"><title>H2: ${fmt(h2Map.get(r.scenario))}</title></circle>`;
    const rightEnd = Math.max(x1, r.ci_high != null ? sx(r.ci_high) : x1, h1Map.has(r.scenario) ? sx(h1Map.get(r.scenario)) : x1, h2Map.has(r.scenario) ? sx(h2Map.get(r.scenario)) : x1);
    svg += `<text x="${rightEnd + 7}" y="${y+4}" font-size="11" fill="#334155" font-weight="600">${fmt(r.point)} ${esc(r.units||"")}</text>`;
  });
  if (h1Map.size || h2Map.size) {
    svg += `<text x="${W-P.r}" y="12" font-size="9.5" fill="#475569" text-anchor="end">Blue dot = H1 · Orange dot = H2 · Line = 95% UI</text>`;
  }
  svg += `</svg>`;
  $("#epi-bars-wrap").innerHTML = svg;
}
renderEpiImpact();

// 4B: Cost-Effectiveness & Live Sliders (smart perspective & metric pairing!)
const persps = [...new Set(activeScens.map(r => r.perspective))].sort((a,b) => {
  const rank = p => /health_system|payer/i.test(p) ? 0 : (/societal/i.test(p) ? 1 : 2);
  return rank(a) - rank(b) || a.localeCompare(b);
});
$("#pol-persp").innerHTML = persps.map(p => `<option value="${esc(p)}">${esc(humanize(p))}</option>`).join("") || `<option value="">(no data)</option>`;
const costCands = primaryScenMetrics.filter(m => /(^|_)cost|budget|spend/i.test(m) && !/prob_|evpi|nmb|icer|monetary/i.test(m))
  .sort((a,b) => ((/total_cost.*20y.*dr3|incremental_cost.*20y.*dr3|incremental_cost_usd$/i.test(b)?1:0) - (/total_cost.*20y.*dr3|incremental_cost.*20y.*dr3|incremental_cost_usd$/i.test(a)?1:0)) || a.localeCompare(b));
const effCands = primaryScenMetrics.filter(m => /daly|qaly|avert|death|case|life|interrupt/i.test(m) && !/icer|prob_cost/i.test(m))
  .sort((a,b) => ((/avert.*20y.*dr3|dalys_20y_dr3|dalys_averted$/i.test(b)?1:0) - (/avert.*20y.*dr3|dalys_20y_dr3|dalys_averted$/i.test(a)?1:0)) || a.localeCompare(b));
$("#pol-cost").innerHTML = (costCands.length ? costCands : primaryScenMetrics).map(m => `<option value="${esc(m)}">${esc(humanize(m))}</option>`).join("");
$("#pol-eff").innerHTML = (effCands.length ? effCands : primaryScenMetrics).map(m => `<option value="${esc(m)}">${esc(humanize(m))}</option>`).join("");

// Ensure initial perspective has both selected cost & effect metrics
const initPersp = persps.find(p => activeScens.some(r => r.perspective === p && r.metric === $("#pol-cost").value) && activeScens.some(r => r.perspective === p && r.metric === $("#pol-eff").value));
if (initPersp) $("#pol-persp").value = initPersp;

const hasH1H2 = (scens.some(r => /__H1\b/i.test(r.scenario)) && scens.some(r => /__H2\b/i.test(r.scenario))) ||
  (allScenMetrics.some(m => /_h1$/i.test(m)) && allScenMetrics.some(m => /_h2$/i.test(m)));
if (hasH1H2) {
  $("#hyp-ctrl").style.display = "flex";
  const w1Init = (stk && stk.weights) ? Math.round((stk.weights.H1 ?? stk.weights.h1 ?? 0.5) * 100) : 50;
  $("#hyp-slider").value = String(w1Init);
}
function renderPolicy() {
  const persp = $("#pol-persp").value, cMet = $("#pol-cost").value, eMet = $("#pol-eff").value;
  const wtp = Number($("#wtp-slider").value), capPct = Number($("#cap-slider").value), wH1 = Number($("#hyp-slider").value)/100;
  $("#wtp-val").textContent = `$${wtp.toLocaleString()}`;
  $("#hyp-val").textContent = `${Math.round(wH1*100)}% H1 / ${Math.round((1-wH1)*100)}% H2`;

  const wantedMets = new Set([cMet, eMet, cMet + "_h1", cMet + "_h2", eMet + "_h1", eMet + "_h2"]);
  const rawSub = scens.filter(r => r.perspective === persp && wantedMets.has(r.metric) && !/^ensemble_decision$/i.test(r.scenario));
  // P1-12b Fix: Never mix or overwrite rows across different horizon/year/stratum slices!
  const sliceCounts = {};
  rawSub.forEach(r => { const sl = r.dim_slice || ""; sliceCounts[sl] = (sliceCounts[sl] || 0) + 1; });
  const slices = Object.keys(sliceCounts);
  let activeSlice = "";
  if (slices.length > 1) {
    activeSlice = slices.includes("") ? "" : slices.sort((a, b) => (sliceCounts[b] - sliceCounts[a]) || a.localeCompare(b))[0];
  } else if (slices.length === 1) {
    activeSlice = slices[0];
  }
  const sub = rawSub.filter(r => (r.dim_slice || "") === activeSlice);
  const byBase = {};
  sub.forEach(r => {
    let base = r.scenario, hyp = "main", met = r.metric;
    if (/__H1\b/i.test(base)) { base = base.replace(/__H1\b/i, ""); hyp = "H1"; }
    else if (/__H2\b/i.test(base)) { base = base.replace(/__H2\b/i, ""); hyp = "H2"; }
    else if (/_h1$/i.test(met)) { met = met.replace(/_h1$/i, ""); hyp = "H1"; }
    else if (/_h2$/i.test(met)) { met = met.replace(/_h2$/i, ""); hyp = "H2"; }
    else if (/__sens_|__tier_|__dr\d/i.test(base)) return;
    byBase[base] = byBase[base] || {main:{}, H1:{}, H2:{}};
    if (byBase[base][hyp][met] === undefined) byBase[base][hyp][met] = r.point;
  });
  const arms = [];
  for (const [nm, g] of Object.entries(byBase)) {
    let c = null, e = null;
    if (hasH1H2 && g.H1[cMet]!=null && g.H2[cMet]!=null && g.H1[eMet]!=null && g.H2[eMet]!=null) {
      c = wH1 * g.H1[cMet] + (1 - wH1) * g.H2[cMet];
      e = wH1 * g.H1[eMet] + (1 - wH1) * g.H2[eMet];
    } else if (g.main[cMet]!=null && g.main[eMet]!=null) {
      c = g.main[cMet]; e = g.main[eMet];
    }
    if (c !== null && e !== null) arms.push({name: nm, label: humanize(nm), cost: c, eff: e});
  }
  if (!arms.length) { $("#ce-svg-wrap").innerHTML = `<div class="muted">Select matching Cost and Health Effect metrics to plot the frontier.</div>`; return; }

  const isBurden = !/avert|gain|qaly|life_year|saved|interrupt/i.test(eMet);
  const maxCost = Math.max(...arms.map(a => a.cost)), minCost = Math.min(...arms.map(a => a.cost));
  const capVal = capPct >= 100 ? Infinity : (minCost + (maxCost - minCost) * capPct / 100);
  $("#cap-val").textContent = capPct >= 100 ? "No cap" : `$${fmt(capVal)}`;
  const ref = arms.find(a => /status_quo|soc|baseline|current/i.test(a.name)) || arms[0];
  arms.forEach(a => {
    a.dc = a.cost - ref.cost;
    a.de = isBurden ? (ref.eff - a.eff) : (a.eff - ref.eff);
    a.nmb = wtp * a.de - a.dc;
    a.feasible = a.cost <= capVal + 1e-9;
  });
  const feas = arms.filter(a => a.feasible).sort((a,b) => b.nmb - a.nmb);
  const best = feas[0] || arms[0];
  const se = D.structural_ensemble || {};
  const lopHtml = se.lop_agrees_with_stacked !== undefined
    ? ` <span class="pill ${se.lop_agrees_with_stacked?'ok':'warn'}">${se.lop_agrees_with_stacked ? 'Equal-Wt LOP Agrees' : ('LOP Diverges: ' + esc(humanize(se.equal_weight_lop_optimal_strategy || '')))}</span>`
    : "";
  $("#pol-kpis").innerHTML = [
    ["Optimal Feasible Strategy", esc(best ? best.label : "None") + lopHtml],
    ["Incremental NMB vs Baseline", esc(best ? `$${fmt(best.nmb)}` : "—")],
    ["Feasible Arms", esc(`${feas.length} / ${arms.length}`)],
    ["Structural EVPI / Minimax", esc(se.evpi_structure !== undefined ? `$${fmt(se.evpi_structure)} · ${humanize(se.minimax_regret_strategy||"")}` : (mode==="deep"?"See sensitivity.json":"Standard mode"))],
  ].map(([l,vHtml]) => `<div class="kpi"><div class="kpi-lbl">${esc(l)}</div><div class="kpi-val" style="font-size:15.5px;">${vHtml}</div></div>`).join("");

  const W = 500, H = 300, P = {l:62, r:20, t:20, b:42};
  const xs = arms.map(a => a.de), ys = arms.map(a => a.dc);
  let xmin = Math.min(0,...xs), xmax = Math.max(0,...xs), ymin = Math.min(0,...ys), ymax = Math.max(0,...ys);
  if (xmax-xmin < 1e-9){xmin-=1;xmax+=1;} if (ymax-ymin < 1e-9){ymin-=1;ymax+=1;}
  const px = (xmax-xmin)*0.15, py = (ymax-ymin)*0.15; xmin-=px; xmax+=px; ymin-=py; ymax+=py;
  const sx = v => P.l + (v-xmin)*(W-P.l-P.r)/(xmax-xmin);
  const sy = v => P.t + (ymax-v)*(H-P.t-P.b)/(ymax-ymin);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#fff;border:1px solid var(--border);border-radius:8px;">`;
  svg += `<line x1="${P.l}" y1="${sy(0)}" x2="${W-P.r}" y2="${sy(0)}" stroke="#94a3b8" stroke-dasharray="4,3"/>`;
  svg += `<line x1="${sx(0)}" y1="${P.t}" x2="${sx(0)}" y2="${H-P.b}" stroke="#94a3b8" stroke-dasharray="4,3"/>`;
  const xRay = Math.min(xmax, wtp > 0 ? ymax / wtp : xmax);
  if (wtp > 0 && xRay > 0) svg += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(xRay)}" y2="${sy(wtp*xRay)}" stroke="#0d9488" stroke-width="1.8" stroke-dasharray="6,4"/>`;
  const pal = ["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#334155"];
  arms.forEach((a,i) => {
    const col = !a.feasible ? "#cbd5e1" : (a === best ? "#15803d" : pal[i%pal.length]);
    svg += `<circle cx="${sx(a.de)}" cy="${sy(a.dc)}" r="${a===best?7:5.5}" fill="${col}" stroke="#fff" stroke-width="1.5" class="ce-pt" data-i="${i}" style="cursor:pointer;"/>`;
    svg += `<text x="${sx(a.de)+8}" y="${sy(a.dc)+4}" font-size="10" fill="${a.feasible?'#1e293b':'#94a3b8'}" font-weight="${a===best?'700':'500'}">${esc(a.label.slice(0,22))}</text>`;
  });
  svg += `<text x="${W/2}" y="${H-10}" font-size="10.5" fill="#475569" text-anchor="middle">Incremental Health Effect (${isBurden?'Averted ':''}${esc(humanize(eMet))})</text>`;
  svg += `<text x="14" y="${H/2}" font-size="10.5" fill="#475569" text-anchor="middle" transform="rotate(-90,14,${H/2})">Incremental Cost</text></svg>`;
  $("#ce-svg-wrap").innerHTML = svg;
  document.querySelectorAll(".ce-pt").forEach(el => {
    const a = arms[Number(el.dataset.i)];
    el.onmousemove = ev => showTip(ev, `<b>${esc(a.label)}</b><br>Inc. Effect: <b>${fmt(a.de)}</b><br>Inc. Cost: <b>$${fmt(a.dc)}</b><br>Inc. NMB: <b>$${fmt(a.nmb)}</b><br>${a.feasible?'Within cap':'Exceeds cap'}`);
    el.onmouseleave = hideTip;
  });

  const maxAbs = Math.max(...arms.map(a => Math.abs(a.nmb)), 1);
  $("#nmb-bars").innerHTML = arms.slice().sort((a,b)=>b.nmb-a.nmb).map(a => {
    const pct = Math.min(100, Math.abs(a.nmb)/maxAbs*100);
    const col = !a.feasible ? "#94a3b8" : (a.nmb >= 0 ? "#15803d" : "#dc2626");
    return `<div class="bar-row" style="${a.feasible?'':'opacity:.5;'}"><div><b>${esc(a.label.slice(0,28))}</b>${a===best?' <span class="pill ok">OPT</span>':''}</div><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div><div class="mono" style="text-align:right;">$${fmt(a.nmb)}</div></div>`;
  }).join("");
}
["#pol-persp","#pol-cost","#pol-eff","#wtp-slider","#cap-slider","#hyp-slider"].forEach(s => $(s).oninput = renderPolicy);
renderPolicy();

$("#scen-cnt").textContent = scens.length;
function renderScenTable() {
  const q = ($("#scen-filter").value || "").toLowerCase();
  const rows = scens.filter(r => !q || r.scenario.toLowerCase().includes(q) || r.metric.toLowerCase().includes(q));
  $("#scen-table tbody").innerHTML = rows.slice(0, 200).map(r => `<tr>
    <td><b>${esc(humanize(r.scenario))}</b></td><td>${esc(humanize(r.metric))}</td><td>${esc(humanize(r.perspective))}</td>
    <td class="mono">${fmt(r.point)}</td><td class="mono">[${fmt(r.ci_low)}, ${fmt(r.ci_high)}]</td><td>${esc(r.units)}</td>
  </tr>`).join("") || `<tr><td colspan="6" class="muted">No matching rows.</td></tr>`;
}
$("#scen-filter").oninput = renderScenTable;
renderScenTable();

// ================= STEP 5: FIGURES & TECHNICAL AUDIT =================
const figs = D.figures || [];
$("#fig-gallery").innerHTML = figs.length ? figs.map((f,i) => `<div class="fig-card" data-i="${i}"><img src="${f.data_uri}" alt="${esc(f.title)}"/><div class="fig-cap">${esc(f.title)}</div></div>`).join("") : `<div class="muted">No PNG figures found in <code>output/</code> yet.</div>`;
document.querySelectorAll(".fig-card").forEach(el => el.onclick = () => {
  const f = figs[Number(el.dataset.i)];
  $("#lb-img").src = f.data_uri;
  $("#lb-title").textContent = `${f.title} (${f.name})`;
  $("#lightbox").classList.add("open");
});

const critIssues = (D.critique && D.critique.critical_issues) || [];
if (critIssues.length) {
  $("#critique-list").innerHTML = critIssues.map((it, idx) => {
    const sev = String(it.severity || "HIGH").toUpperCase();
    const provs = Array.isArray(it.providers) ? it.providers.join("+") : (it.specialist || "critic");
    return `<div class="issue-item">
      <input type="checkbox" class="crit-cb" data-idx="${idx}" ${sev==='HIGH'?'checked':''} style="margin-top:4px;" />
      <div>
        <div><span class="pill ${sev==='HIGH'?'err':'warn'}">${esc(sev)}</span> <span class="pill neutral">${esc(provs)}</span> ${it.consensus?'<span class="pill ok">CONSENSUS</span>':''} <b>${esc(it.id||'')} ${esc(it.claim||'')}</b></div>
        <div class="muted" style="margin-top:3px;"><b>Evidence:</b> ${esc(it.evidence||'—')}</div>
        <div style="font-size:12px;margin-top:3px;"><b>Proposed fix:</b> ${esc(it.fix||'—')}</div>
      </div>
    </div>`;
  }).join("");
} else {
  $("#critique-list").innerHTML = `<div class="muted">No open critique issues yet. Run <code>/modeling-agentic:critique</code> for 3-way cross-family review.</div>`;
}
$("#copy-steer-btn").onclick = () => {
  const fixIds = [], noteIds = [];
  document.querySelectorAll(".crit-cb").forEach(cb => {
    const it = critIssues[Number(cb.dataset.idx)];
    const label = `${it.id || ('#'+(Number(cb.dataset.idx)+1))} (${(it.claim||'').slice(0,60)})`;
    (cb.checked ? fixIds : noteIds).push(label);
  });
  const msg = `Steering decision from Interactive Workbench:\n- Fix in code & re-verify: ${fixIds.length ? fixIds.join('; ') : 'none'}\n- Document as scope limitation (do not rebuild): ${noteIds.length ? noteIds.join('; ') : 'none'}`;
  if (navigator.clipboard) navigator.clipboard.writeText(msg);
  $("#copy-steer-btn").textContent = "Copied Steering Prompt!";
  setTimeout(() => $("#copy-steer-btn").textContent = "Copy Selected Steering Prompt", 1800);
};

if (D.verifier) {
  $("#ver-badge").innerHTML = `<span class="pill ${D.verifier.ok?'ok':'err'}">${D.verifier.ok?'PASS':'FAIL'}</span>`;
  const m = D.verifier.metrics || {};
  const cards = [
    ["Clean-Room Repro", m.repro_rc === 0 ? `PASS (${m.repro_seconds ?? '?'}s)` : String(m.repro_rc ?? "Not run")],
    ["Model Spec Slots", m.model_spec_slots_valid || m.model_spec_slots_present || "—"],
    ["Scalar Traceability", m.answer_report_numeric_match ? `${m.answer_report_numeric_match} (${m.answer_report_numeric_match_pct}%)` : "—"],
    ["Train / Holdout WAPE", `${m.train_wape ?? '—'} / ${m.holdout_wape ?? '—'}`],
    ["ESS / R-hat", `${m.posterior_ess ?? m.cal_ess ?? '—'} / ${m.posterior_rhat ?? m.cal_rhat_max ?? '—'}`],
    ["Datasets / Refs", `${m.n_datasets_verified ?? '—'} / ${m.n_bib_refs ?? '—'}`],
  ];
  $("#ver-metrics").innerHTML = cards.map(([l,v]) => `<div class="kpi"><div class="kpi-lbl">${esc(l)}</div><div style="font-size:15px;font-weight:700;margin-top:3px;">${esc(v)}</div></div>`).join("");
  const hf = D.verifier.hard_failures || [], wn = D.verifier.warnings || [];
  let htmlI = "";
  if (hf.length) htmlI += `<div style="margin-top:10px;"><b style="color:var(--red);">Hard Failures (${hf.length}):</b><ul>${hf.map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>`;
  if (wn.length) htmlI += `<div style="margin-top:8px;"><b style="color:var(--amber);">Warnings (${wn.length}):</b><ul>${wn.slice(0,10).map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>`;
  $("#ver-issues").innerHTML = htmlI || `<div class="muted" style="margin-top:8px;">Zero hard failures or warnings.</div>`;
} else {
  $("#ver-badge").innerHTML = `<span class="pill warn">NOT YET RUN</span>`;
  $("#ver-metrics").innerHTML = `<div class="muted">Run <code>/modeling-agentic:verify</code> to execute clean-room verification.</div>`;
}

const telEvs = (D.telemetry_events || []).filter(e => e.event !== "tool_start");
if (telEvs.length) {
  $("#tel-wrap").innerHTML = `<div style="max-height:240px;overflow:auto;"><table><thead><tr><th>UTC Time</th><th>Event / Tool</th><th>Client</th><th>Status</th><th>Wall</th><th>Summary</th></tr></thead><tbody>` +
    telEvs.slice().reverse().map(e => {
      const st = String(e.status || "");
      const cls = st === "ok" ? "ok" : (st === "error" ? "err" : "warn");
      const summary = e.error ? e.error : (e.outcome ? JSON.stringify(e.outcome) : (e.summary || ""));
      return `<tr><td class="mono">${esc(e.ts_utc || "")}</td><td class="mono">${esc(e.tool || e.event || "")}</td><td>${esc(e.client_name || "")}</td><td><span class="pill ${cls}">${esc(st || "info")}</span></td><td class="mono">${e.wall_s !== undefined ? esc(e.wall_s + "s") : "—"}</td><td style="font-size:11.5px;">${esc(String(summary).slice(0, 140))}</td></tr>`;
    }).join("") + `</tbody></table></div>`;
} else {
  $("#tel-wrap").innerHTML = `<div class="muted">No MCP or workflow telemetry recorded for this workspace yet.</div>`;
}
$("#contract-box").textContent = D.decision_contract_yaml || "(decision_contract.yaml not yet created)";
$("#steer-box").textContent = D.steering_log_md || "(steering_log.md empty — steer anytime in chat)";
</script>
</body>
</html>
"""


def build_dashboard(workspace: str | Path, out_html: str | Path | None = None) -> dict[str, Any]:
    ws = Path(workspace).resolve()
    payload = collect_workspace_payload(ws)
    target = Path(out_html).resolve() if out_html else (ws / "output" / "interactive_dashboard.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Escape '</' inside JSON so embedded strings can never terminate the <script> block
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title_safe = str(payload["title"]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = HTML_TEMPLATE.replace("__PAGE_TITLE__", title_safe).replace("__DATA_JSON__", safe_json)
    target.write_text(html, encoding="utf-8")
    return {
        "out_html": str(target),
        "bytes": target.stat().st_size,
        "n_cal_rows": len(payload["calibration_fit"]),
        "n_scenario_rows": len(payload["scenarios"]),
        "n_figures": len(payload["figures"]),
        "n_papers": len(payload["bibliography"]["papers"]),
        "completed_stages": payload["status"].get("completed") or [],
        "credibility_tier": payload["credibility"].get("tier"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-CDN Progressive Confidence HTML5 Modeling Workbench")
    ap.add_argument("--workspace", default=".", help="Workspace root directory")
    ap.add_argument("--out", default=None, help="Output HTML file path (default: <workspace>/output/interactive_dashboard.html)")
    args = ap.parse_args(argv)
    stats = build_dashboard(args.workspace, args.out)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
