#!/usr/bin/env python3
"""Deterministic exit verifier for modeling-agentic v3.

Disease-agnostic hard verification gate executed before handoff (and after Stage 4b sync):
  1. Contract & primary data integrity (decision_contract.yaml + data_collected/manifest.json + URLs + SHA-256)
  2. Deliverable completeness & strict model_spec.yaml 8-slot key + field-type validation
  3. Clean-room offline reproducibility (copies ONLY .py source files + data_collected/ into an isolated
     temp dir with proxy-blocked network — physically preventing silent cached-posterior reloads!)
  4. Numerical invariants & policy-surface integrity (no NaN/Inf, non-negative burden/count metrics across
     point/ci_low/ci_high, strict ci_low <= point <= ci_high, no [0,0] binary CIs, no collapsed arms)
  5. Calibration, visual-metric fidelity & per-stream holdout/trend/ESS/identifiability gate
  6. Recursive answer.json <-> report.md headline scalar traceability (>=90%), cross-file posterior parity
     (calibration.json <-> model_spec.yaml), and bibliography citation integrity
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

SIGNED_METRIC_TOKENS = (
    "incremental", "delta", "net", "nmb", "averted", "diff", "change", "saving",
    "icer", "return", "roi", "margin", "gap", "surplus", "deficit", "reduction",
    "benefit", "loss", "excess", "growth", "trend", "slope", "log", "bias",
    "residual", "error", "avoided", "prevented", "shift", "gain", "balance",
)
BURDEN_COUNT_TOKENS = (
    "cases", "deaths", "dalys", "qalys", "hospitalizations", "admissions",
    "infections", "incidence", "prevalence", "burden", "doses", "visits", "episodes",
)
EXPLICIT_SIGNED_PREFIXES = (
    "net_", "incremental_", "inc_", "delta_", "diff_", "change_",
)
ANSWER_METADATA_KEYS = {
    "seed", "n_draws", "n_psa", "n_post", "n_init", "n_steps", "n_samples",
    "schema_version", "version", "year", "start_year", "end_year", "horizon_years",
    "horizon", "discount_rate", "ci_low", "ci_high", "lower", "upper", "q025", "q975",
    "p025", "p975", "sd", "std", "se", "n_obs", "n_rows", "n_params", "n_free_params",
    "n_train_obs", "ess", "rhat", "rhat_max", "pareto_k", "elapsed_sec", "runtime_s",
}
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
PMID_RE = re.compile(r"\bPMID[:\s#]*(\d{6,9})\b", re.IGNORECASE)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("na", "n/a", "nan", "none", "null", "—", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_signed_metric(metric: str) -> bool:
    low = metric.lower()
    return any(tok in low for tok in SIGNED_METRIC_TOKENS)


def _is_ambiguous_burden_metric(metric: str) -> bool:
    """True if metric contains burden/count words without an explicit signed prefix (net_/inc_/delta_)."""
    low = metric.lower()
    has_burden = any(tok in low for tok in BURDEN_COUNT_TOKENS)
    has_explicit_prefix = low.startswith(EXPLICIT_SIGNED_PREFIXES) or any(
        t in low for t in ("_delta", "_diff", "_change", "_net", "incremental_", "nmb", "icer")
    )
    return has_burden and not has_explicit_prefix


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _extract_report_numbers(txt: str) -> list[float]:
    rep_nums: list[float] = []
    for m in re.finditer(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB%]))?", txt, re.I):
        raw = m.group(0).replace(",", "").strip()
        low = raw.lower()
        mult = 1.0
        if low.endswith("thousand"):
            mult, raw = 1e3, raw[:-8].strip()
        elif low.endswith("million"):
            mult, raw = 1e6, raw[:-7].strip()
        elif low.endswith("billion"):
            mult, raw = 1e9, raw[:-7].strip()
        elif raw.endswith(("k", "K")):
            mult, raw = 1e3, raw[:-1].strip()
        elif raw.endswith(("m", "M")):
            mult, raw = 1e6, raw[:-1].strip()
        elif raw.endswith(("b", "B")):
            mult, raw = 1e9, raw[:-1].strip()
        elif raw.endswith("%"):
            raw = raw[:-1].strip()
        try:
            v = float(raw)
            rep_nums.append(v * mult)
            if mult != 1.0:
                rep_nums.append(v)
        except ValueError:
            pass
    return rep_nums


def _num_in_report(val: float, rep_nums: list[float]) -> bool:
    av = abs(val)
    cands = [val]
    if 0 < av <= 1.0:
        cands.append(val * 100.0)
    for target in cands:
        t_tol = max(0.02 * abs(target), 1e-3)
        for rn in rep_nums:
            if abs(rn - target) <= t_tol:
                return True
    return False


def _collect_answer_scalars(obj: Any, prefix: str = "") -> list[tuple[str, float]]:
    """Recursively collect substantive headline numeric scalars across answer.json."""
    found: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        # Structured scalar dict {"point": ..., "ci_low": ..., "ci_high": ...}
        if any(k in obj for k in ("point", "value", "median", "mean")) and not any(
            isinstance(v, (dict, list)) for k, v in obj.items() if k in ("point", "value", "median", "mean")
        ):
            for pk in ("point", "value", "median", "mean"):
                fv = _to_float(obj.get(pk))
                if fv is not None and math.isfinite(fv):
                    found.append((prefix or pk, fv))
                    return found
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ANSWER_METADATA_KEYS or kl.startswith(("meta", "provenance", "timestamp", "hash")):
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                found.extend(_collect_answer_scalars(v, path))
            else:
                fv = _to_float(v)
                if fv is not None and math.isfinite(fv):
                    found.append((path, fv))
    elif isinstance(obj, list):
        # Skip plain 2-element [lo, hi] CI lists
        if len(obj) == 2 and all(isinstance(x, (int, float)) for x in obj):
            return found
        for i, item in enumerate(obj):
            if isinstance(item, dict):
                label = str(item.get("strategy") or item.get("scenario") or item.get("name") or i)
                found.extend(_collect_answer_scalars(item, f"{prefix}[{label}]"))
    return found


def check_data_and_contract(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    contract_p = app_dir / "decision_contract.yaml"
    if not contract_p.is_file():
        hard.append("missing decision_contract.yaml (concise Stage-1 signed scope contract)")
    else:
        try:
            doc = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                hard.append("decision_contract.yaml is not a YAML mapping")
            else:
                missing_k = [k for k in ("comparators", "train_holdout_split", "perspectives", "horizons") if not doc.get(k)]
                if missing_k:
                    warn.append(f"decision_contract.yaml missing recommended keys: {missing_k}")
                metrics["contract_keys"] = sorted(doc.keys())
        except Exception as e:
            hard.append(f"decision_contract.yaml parse error: {e}")

    data_dir = app_dir / "data_collected"
    man_p = data_dir / "manifest.json"
    if not man_p.is_file():
        hard.append("missing data_collected/manifest.json")
        return
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception as e:
        hard.append(f"data_collected/manifest.json invalid JSON: {e}")
        return
    entries = man.get("datasets") or man.get("files") or (man if isinstance(man, list) else [])
    if isinstance(entries, dict):
        entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
    if not entries:
        hard.append("data_collected/manifest.json lists 0 primary datasets")
        return
    verified = 0
    with_url = 0
    for item in entries:
        if not isinstance(item, dict):
            continue
        fn = item.get("filename") or item.get("path") or item.get("file")
        if not fn:
            continue
        fp = Path(fn) if os.path.isabs(str(fn)) else (data_dir / str(fn))
        if not fp.is_file() and (app_dir / str(fn)).is_file():
            fp = app_dir / str(fn)
        if not fp.is_file():
            hard.append(f"manifest dataset missing on disk: {fn}")
            continue
        if fp.stat().st_size == 0:
            hard.append(f"manifest dataset is empty (0 bytes): {fn}")
            continue
        exp_sha = str(item.get("sha256") or "").strip().lower()
        if exp_sha and len(exp_sha) == 64:
            got_sha = _sha256(fp)
            if got_sha != exp_sha:
                hard.append(f"SHA-256 mismatch for {fn} (manifest={exp_sha[:12]}, disk={got_sha[:12]})")
                continue
        if str(item.get("source_url") or item.get("url") or "").strip().startswith(("http://", "https://")):
            with_url += 1
        verified += 1
    metrics["n_datasets_verified"] = verified
    metrics["n_datasets_with_url"] = with_url
    if verified == 0:
        hard.append("0 primary datasets verified in data_collected/")
    elif with_url == 0:
        hard.append("manifest.json has 0 entries with a valid http(s) source_url/url")


def check_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    req_files = [
        app_dir / "model" / "reproduce.py",
        app_dir / "output" / "model_spec.yaml",
        app_dir / "output" / "bibliography.json",
        app_dir / "output" / "calibration.json",
        app_dir / "output" / "calibration_fit.csv",
        app_dir / "output" / "scenarios.csv",
        app_dir / "output" / "sensitivity.json",
        app_dir / "output" / "answer.json",
        app_dir / "output" / "report.md",
    ]
    for fp in req_files:
        if not fp.is_file():
            hard.append(f"missing required deliverable: {fp.relative_to(app_dir)}")
        elif fp.stat().st_size == 0:
            hard.append(f"empty required deliverable: {fp.relative_to(app_dir)}")

    for jp in (
        app_dir / "output" / "bibliography.json",
        app_dir / "output" / "calibration.json",
        app_dir / "output" / "sensitivity.json",
        app_dir / "output" / "answer.json",
    ):
        if jp.is_file() and jp.stat().st_size > 0:
            try:
                json.loads(jp.read_text(encoding="utf-8"))
            except Exception as e:
                hard.append(f"invalid JSON in {jp.name}: {e}")

    # P0 Fix #4: Strict 8-slot model_spec.yaml key AND type validation
    ms_p = app_dir / "output" / "model_spec.yaml"
    if ms_p.is_file() and ms_p.stat().st_size > 0:
        try:
            ms = yaml.safe_load(ms_p.read_text(encoding="utf-8"))
            if not isinstance(ms, dict):
                hard.append("output/model_spec.yaml is not a YAML mapping")
            else:
                k_map = {str(k).lower(): v for k, v in ms.items()}
                spec_slots: list[tuple[str, tuple[str, ...], tuple[type, ...]]] = [
                    ("model_type", ("model_type", "paradigm", "type", "architecture"), (str,)),
                    ("population", ("population", "demographics", "cohort"), (dict, str)),
                    ("compartments", ("compartments", "states", "health_states"), (list,)),
                    ("parameters", ("parameters", "calibrated_parameters", "fixed_parameters"), (dict, list)),
                    ("interventions", ("interventions", "strategies", "comparators"), (list, dict)),
                    ("time_horizon", ("time_horizon", "horizon", "time_step", "simulation_period"), (dict, str, int, float)),
                    ("outcomes", ("outcomes", "endpoints", "metrics"), (list,)),
                    ("calibration", ("calibration", "calibration_targets", "inference"), (dict, str)),
                ]
                missing_slots: list[str] = []
                bad_type_slots: list[str] = []
                for slot_name, alts, allowed_types in spec_slots:
                    matched_val = None
                    found_slot = False
                    for alt in alts:
                        if alt in k_map and k_map[alt] not in (None, "", [], {}):
                            matched_val = k_map[alt]
                            found_slot = True
                            break
                    if not found_slot:
                        missing_slots.append(slot_name)
                    elif not isinstance(matched_val, allowed_types):
                        exp_t = "/".join(t.__name__ for t in allowed_types)
                        bad_type_slots.append(f"{slot_name} (got {type(matched_val).__name__}, expected {exp_t})")

                n_valid = 8 - len(missing_slots) - len(bad_type_slots)
                metrics["model_spec_slots_present"] = f"{8 - len(missing_slots)}/8"
                metrics["model_spec_slots_valid"] = f"{n_valid}/8"
                if missing_slots:
                    hard.append(
                        f"output/model_spec.yaml missing standard top-level slots ({8 - len(missing_slots)}/8): "
                        f"{', '.join(missing_slots)}"
                    )
                if bad_type_slots:
                    hard.append(
                        f"output/model_spec.yaml field-type mismatch: {'; '.join(bad_type_slots)} "
                        f"(e.g. 'compartments' and 'outcomes' must be non-empty YAML lists)"
                    )
        except Exception as e:
            hard.append(f"invalid YAML in output/model_spec.yaml: {e}")

    pngs = list((app_dir / "output").rglob("*.png")) + list((app_dir / "model").rglob("*.png"))
    metrics["n_figures_png"] = len(pngs)
    if len(pngs) < 2:
        warn.append(f"only {len(pngs)} PNG figure(s) found; include >=3 clear diagnostic and decision figures")


def check_offline_reproduction(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    timeout_s: int = 420,
    extra_pythonpath: str | None = None,
) -> None:
    """Clean-room offline reproduction check: copies ONLY .py source files + data_collected/ into an isolated
    temp directory with proxy-blocked network, physically preventing silent cached-posterior shortcuts."""
    repro = app_dir / "model" / "reproduce.py"
    orig_scen = app_dir / "output" / "scenarios.csv"
    if not repro.is_file() or not orig_scen.is_file():
        return

    # Static advisory scan for explicit default cache reloads
    try:
        repro_src = repro.read_text(encoding="utf-8", errors="replace")
        if re.search(r"use_cache\s*=\s*True|load_cached_posterior", repro_src):
            warn.append("reproduce.py appears to default to a cached posterior flag; ensure default run recomputes fresh")
    except Exception:
        pass

    with tempfile.TemporaryDirectory(prefix="v3_repro_") as td:
        tmp_root = Path(td)
        tmp_data = tmp_root / "data_collected"
        tmp_model = tmp_root / "model"
        tmp_out = tmp_root / "output"
        tmp_out.mkdir(parents=True, exist_ok=True)
        tmp_model.mkdir(parents=True, exist_ok=True)

        # P0 Fix #3: Copy ONLY Python source code (.py) into clean-room tmp_model (ZERO .pkl/.npz/.csv/.json caches!)
        src_model = app_dir / "model"
        copied_py = 0
        for src_p in src_model.rglob("*.py"):
            if "__pycache__" in src_p.parts:
                continue
            rel = src_p.relative_to(src_model)
            dst = tmp_model / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst)
            copied_py += 1
        metrics["repro_cleanroom_py_files"] = copied_py

        src_data = app_dir / "data_collected"
        if src_data.is_dir():
            shutil.copytree(src_data, tmp_data)
        else:
            tmp_data.mkdir(parents=True, exist_ok=True)

        # Also copy ma_lib or v3 if present directly inside app_dir
        for pkg_name in ("ma_lib", "v3"):
            pkg_src = app_dir / pkg_name
            if pkg_src.is_dir():
                shutil.copytree(pkg_src, tmp_root / pkg_name)

        env = dict(os.environ)
        pp_parts = [str(tmp_root), str(tmp_model)]
        if extra_pythonpath:
            pp_parts.append(extra_pythonpath)
        if env.get("PYTHONPATH"):
            pp_parts.append(env["PYTHONPATH"])
        env.update({
            "DMB_DATA_DIR": str(tmp_data),
            "DMB_OUT_DIR": str(tmp_out),
            "PYTHONPATH": os.pathsep.join(pp_parts),
            "http_proxy": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "",
            "PYTHONUNBUFFERED": "1",
        })
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, str(tmp_model / "reproduce.py")],
                cwd=str(tmp_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            elapsed = round(time.monotonic() - t0, 2)
        except subprocess.TimeoutExpired:
            hard.append(f"offline reproduce.py timed out after {timeout_s}s (must run fast offline <= {timeout_s}s)")
            metrics["repro_seconds"] = timeout_s
            return

        metrics["repro_seconds"] = elapsed
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-600:].strip()
            hard.append(
                f"clean-room offline reproduce.py failed (rc={proc.returncode} in {elapsed}s — "
                f"must run from .py sources + DMB_DATA_DIR with no pre-saved .pkl/.npz caches): {tail}"
            )
            return

        repro_scen = tmp_out / "scenarios.csv"
        if not repro_scen.is_file():
            hard.append("offline reproduce.py did not write scenarios.csv into DMB_OUT_DIR (must honor DMB_OUT_DIR env var)")
            return

        orig_rows = _load_csv_rows(orig_scen)
        repro_rows = _load_csv_rows(repro_scen)
        if not orig_rows or not repro_rows:
            hard.append(f"scenarios.csv empty (orig={len(orig_rows)}, repro={len(repro_rows)})")
            return

        def _row_key(r: dict[str, str]) -> tuple[str, ...]:
            if {"scenario", "metric", "perspective"}.issubset(r.keys()):
                return (str(r["scenario"]).strip(), str(r["metric"]).strip(), str(r["perspective"]).strip())
            ks = list(r.keys())[:3]
            return tuple(str(r.get(k, "")).strip() for k in ks)

        def _row_val(r: dict[str, str]) -> float | None:
            for col in ("point", "value", "median", "mean"):
                if col in r:
                    v = _to_float(r[col])
                    if v is not None:
                        return v
            return None

        orig_map = {_row_key(r): _row_val(r) for r in orig_rows}
        repro_map = {_row_key(r): _row_val(r) for r in repro_rows}
        matched = 0
        mismatches = []
        for k, v0 in orig_map.items():
            if v0 is None:
                continue
            if k not in repro_map or repro_map[k] is None:
                mismatches.append(f"missing key {k}")
                continue
            v1 = repro_map[k]
            matched += 1
            denom = max(abs(v0), abs(v1), 1e-9)
            if abs(v0 - v1) > max(1e-6, 0.05 * denom):
                mismatches.append(f"{k}: orig={v0:.6g} vs repro={v1:.6g}")
        metrics["repro_matched_rows"] = matched
        metrics["repro_mismatches"] = len(mismatches)
        if matched == 0:
            hard.append("offline reproduce.py produced 0 matched numeric scenario rows")
        elif mismatches and (len(mismatches) / max(matched, 1)) > 0.02:
            hard.append(
                f"offline reproduce.py diverged on {len(mismatches)}/{matched} scenario rows "
                f"(check fixed RNG seeds & deterministic pipeline): {'; '.join(mismatches[:4])}"
            )
        elif elapsed > 300:
            warn.append(f"offline reproduce.py took {elapsed}s (>300s); optimize if possible for headroom")


def check_invariants_and_policy(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    scen_p = app_dir / "output" / "scenarios.csv"
    if not scen_p.is_file():
        return
    rows = _load_csv_rows(scen_p)
    metrics["n_scenario_rows"] = len(rows)
    if len(rows) < 4:
        hard.append(f"scenarios.csv has only {len(rows)} row(s)")
        return

    n_nan = 0
    neg_counts: list[str] = []
    ambig_neg_burden: list[str] = []
    bad_ci_order: list[str] = []
    pt_outside_ci: list[str] = []
    zero_binary_ci: list[str] = []
    by_scen: dict[str, dict[tuple[str, str], float]] = {}

    for r in rows:
        scen = str(r.get("scenario") or r.get("strategy") or "").strip()
        met = str(r.get("metric") or "").strip()
        persp = str(r.get("perspective") or "all").strip()
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        lo = _to_float(r.get("ci_low"))
        hi = _to_float(r.get("ci_high"))
        for raw_c in ("point", "value", "ci_low", "ci_high"):
            if raw_c in r and str(r[raw_c]).strip().lower() in ("nan", "inf", "-inf", "infinity"):
                n_nan += 1
        if pt is not None:
            if not math.isfinite(pt):
                n_nan += 1
            else:
                if scen and met:
                    by_scen.setdefault(scen, {})[(met, persp)] = pt

        # P0 Fix #2: Check non-negativity on point, ci_low, AND ci_high for unsigned burden/count metrics
        vals_to_check = [(lbl, v) for lbl, v in (("point", pt), ("ci_low", lo), ("ci_high", hi)) if v is not None and math.isfinite(v)]
        if met and vals_to_check:
            min_lbl, min_val = min(vals_to_check, key=lambda t: t[1])
            if min_val < -1e-9:
                if not _is_signed_metric(met):
                    neg_counts.append(f"{scen}/{met}({min_lbl})={min_val:.4g}")
                elif _is_ambiguous_burden_metric(met):
                    ambig_neg_burden.append(f"{scen}/{met}({min_lbl})={min_val:.4g}")

        if lo is not None and hi is not None:
            if not (math.isfinite(lo) and math.isfinite(hi)):
                n_nan += 1
            elif lo > hi + 1e-6 * max(1.0, abs(lo), abs(hi)):
                bad_ci_order.append(f"{scen}/{met}: [{lo:.4g}, {hi:.4g}]")
            elif pt is not None and abs(lo) <= 1e-12 and abs(hi) <= 1e-12 and abs(pt) > 1e-6:
                zero_binary_ci.append(f"{scen}/{met}: point={pt:.4g} with [0, 0] CI")
            elif pt is not None and (pt < lo - 1e-4 * max(1.0, abs(lo)) or pt > hi + 1e-4 * max(1.0, abs(hi))):
                pt_outside_ci.append(f"{scen}/{met}: pt={pt:.4g} vs [{lo:.4g}, {hi:.4g}]")

    if n_nan > 0:
        hard.append(f"scenarios.csv contains {n_nan} NaN/Inf numeric value(s)")
    if neg_counts:
        hard.append(f"negative value(s) on non-negative metric(s) in scenarios.csv: {'; '.join(neg_counts[:5])}")
    if ambig_neg_burden:
        hard.append(
            f"negative value(s) in burden-named metric(s) without explicit signed prefix (net_/incremental_/delta_): "
            f"{'; '.join(ambig_neg_burden[:5])}; rename signed impact columns cleanly as net_<metric> or incremental_<metric>"
        )
    if bad_ci_order:
        hard.append(f"inverted CI bounds (ci_low > ci_high) in scenarios.csv: {'; '.join(bad_ci_order[:5])}")
    if pt_outside_ci:
        hard.append(
            f"point estimate outside [ci_low, ci_high] on {len(pt_outside_ci)} row(s) of scenarios.csv "
            f"(use median as point or ensure ci_low <= point <= ci_high): {'; '.join(pt_outside_ci[:5])}"
        )
    if zero_binary_ci:
        hard.append(
            f"degenerate [0, 0] CI on non-zero point estimate (avoid quantiles of binary 0/1 indicators): "
            f"{'; '.join(zero_binary_ci[:4])}"
        )

    snames = sorted(by_scen.keys())
    collapsed: list[str] = []
    for i in range(len(snames)):
        s1 = snames[i]
        m1 = by_scen[s1]
        for j in range(i + 1, len(snames)):
            s2 = snames[j]
            m2 = by_scen[s2]
            shared = [k for k in m1 if k in m2]
            if len(shared) >= 3:
                all_same = all(
                    abs(m1[k] - m2[k]) <= 1e-7 * max(1.0, abs(m1[k]), abs(m2[k]))
                    for k in shared
                )
                if all_same:
                    collapsed.append(f"{s1} == {s2} ({len(shared)} shared metrics)")
    if collapsed:
        hard.append(f"collapsed/duplicate policy strategy arm(s) in scenarios.csv: {'; '.join(collapsed[:4])}")
    metrics["n_scenarios"] = len(snames)


def check_calibration_and_holdout(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    fit_p = app_dir / "output" / "calibration_fit.csv"
    cal_p = app_dir / "output" / "calibration.json"
    if not fit_p.is_file():
        return
    rows = _load_csv_rows(fit_p)
    metrics["n_cal_fit_rows"] = len(rows)
    if len(rows) < 2:
        hard.append(f"calibration_fit.csv has only {len(rows)} row(s)")
        return

    splits = {str(r.get("split") or "").strip().lower() for r in rows if r.get("split")}
    ho_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in ("holdout", "test", "validation", "oos")]
    tr_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in ("train", "fit", "calibration", "in_sample")]
    metrics["cal_splits"] = sorted(splits)
    metrics["n_train_rows"] = len(tr_rows)
    metrics["n_holdout_rows"] = len(ho_rows)

    cal_doc: dict[str, Any] = {}
    if cal_p.is_file():
        try:
            cal_doc = json.loads(cal_p.read_text(encoding="utf-8"))
        except Exception:
            cal_doc = {}

    if not ho_rows and not (isinstance(cal_doc, dict) and cal_doc.get("holdout")):
        hard.append(
            "no out-of-sample holdout rows found in calibration_fit.csv (split='holdout') or calibration.json['holdout']; "
            "fit on an explicit training slice and evaluate strictly out-of-sample holdout predictions"
        )

    def _wape(rlist: list[dict[str, str]]) -> float | None:
        num = den = 0.0
        for r in rlist:
            obs = _to_float(r.get("observed"))
            mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
            if obs is not None and mod is not None and math.isfinite(obs) and math.isfinite(mod):
                num += abs(mod - obs)
                den += abs(obs)
        return (num / den) if den > 1e-12 else None

    ho_wape = _wape(ho_rows)
    tr_wape = _wape(tr_rows)
    if tr_wape is not None:
        metrics["train_wape"] = round(tr_wape, 4)
    if ho_wape is not None:
        metrics["holdout_wape"] = round(ho_wape, 4)
        if ho_wape > 0.50:
            warn.append(f"high holdout WAPE={ho_wape:.3f} (>0.50); check model structure, baseline scale, or era shifts")

    # In-sample calibration fidelity, amplitude-collapse & gated noise-sponge audit
    tr_by_stream: dict[str, list[tuple[float | None, float, float, float | None, float | None]]] = {}
    for r in tr_rows:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met = str(r.get("metric") or "metric").strip()
        strat = str(r.get("stratum") or "").strip()
        key = f"{met}[{strat}]" if strat and strat.lower() not in ("national", "all", "total") else met
        per = _to_float(r.get("period") or r.get("year"))
        lo = _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower"))
        hi = _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))
        tr_by_stream.setdefault(key, []).append((per, obs, mod, lo, hi))

    train_stream_summary: dict[str, dict[str, Any]] = {}
    for sk, pts in sorted(tr_by_stream.items()):
        ordered = sorted([(p, o, m, lo, hi) for p, o, m, lo, hi in pts if p is not None], key=lambda x: x[0])
        if len(ordered) < 5:
            if len(pts) < 5:
                continue
            ordered = pts
        obs_vals = [x[1] for x in ordered]
        mod_vals = [x[2] for x in ordered]
        den = sum(abs(o) for o in obs_vals)
        if den <= 1e-12:
            continue
        wape_tr = sum(abs(m - o) for o, m in zip(obs_vals, mod_vals)) / den
        mean_o = statistics.fmean(obs_vals)
        mean_m = statistics.fmean(mod_vals)
        obs_cv = (statistics.pstdev(obs_vals) / abs(mean_o)) if abs(mean_o) > 1e-12 else 0.0
        mod_cv = (statistics.pstdev(mod_vals) / abs(mean_m)) if abs(mean_m) > 1e-12 else 0.0
        max_o = max(obs_vals)
        max_m = max(mod_vals)
        peak_ratio = (max_m / max_o) if max_o > 1e-12 else 1.0
        pi_ratios = [hi / lo for _, _, _, lo, hi in ordered if lo is not None and hi is not None and lo > 0 and hi > lo]
        med_pi_ratio = statistics.median(pi_ratios) if pi_ratios else None

        rec: dict[str, Any] = {
            "n": len(ordered),
            "train_wape": round(wape_tr, 3),
            "obs_cv": round(obs_cv, 3),
            "mod_cv": round(mod_cv, 3),
            "peak_ratio": round(peak_ratio, 3),
        }
        if med_pi_ratio is not None:
            rec["median_pi_ratio"] = round(med_pi_ratio, 2)
        train_stream_summary[sk] = rec

        if wape_tr > 0.45:
            hard.append(
                f"poor in-sample training fit on '{sk}': train WAPE={wape_tr:.3f} (>0.45 across {len(ordered)} periods); "
                f"diagnose and fix model dynamics, observation scaling, or historical shocks before policy runs"
            )
        if obs_cv > 0.40 and (mod_cv / max(obs_cv, 1e-9) < 0.25 or peak_ratio < 0.35):
            hard.append(
                f"flat-line / amplitude-collapse fit on volatile training series '{sk}': "
                f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f} (ratio={mod_cv/max(obs_cv,1e-9):.2f}), "
                f"peak_ratio={peak_ratio:.2f} (max_mod={max_m:.4g} vs max_obs={max_o:.4g})"
            )
        if med_pi_ratio is not None and med_pi_ratio > 12.0:
            if wape_tr > 0.35 or obs_cv < 0.80:
                hard.append(
                    f"over-inflated predictive noise band on '{sk}': median 95% PI width ratio (ci_high/ci_low) = "
                    f"{med_pi_ratio:.1f}x (>12x, train WAPE={wape_tr:.3f})"
                )
            else:
                warn.append(
                    f"wide predictive noise band on high-volatility stream '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
    if train_stream_summary:
        metrics["train_stream_summary"] = train_stream_summary

    # Per-stream holdout bias & trend-reversal audit
    by_stream: dict[str, list[tuple[float | None, float, float]]] = {}
    for r in ho_rows:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met = str(r.get("metric") or "metric").strip()
        strat = str(r.get("stratum") or "").strip()
        key = f"{met}[{strat}]" if strat and strat.lower() not in ("national", "all", "total") else met
        per = _to_float(r.get("period") or r.get("year"))
        by_stream.setdefault(key, []).append((per, obs, mod))

    stream_summary: dict[str, dict[str, Any]] = {}
    severe_streams: list[str] = []
    trend_reversals: list[str] = []
    for sk, pts in sorted(by_stream.items()):
        den = sum(abs(o) for _, o, _ in pts)
        if den <= 1e-12:
            continue
        wape_s = sum(abs(m - o) for _, o, m in pts) / den
        rel_errs = [(m - o) / abs(o) for _, o, m in pts if abs(o) > 1e-12]
        bias_s = sum(rel_errs) / len(rel_errs) if rel_errs else 0.0
        entry: dict[str, Any] = {"n": len(pts), "wape": round(wape_s, 3), "bias": round(bias_s, 3)}
        ordered = sorted([(p, o, m) for p, o, m in pts if p is not None], key=lambda x: x[0])
        if len(ordered) >= 3 and abs(ordered[0][1]) > 1e-12 and abs(ordered[0][2]) > 1e-12:
            obs_chg = (ordered[-1][1] - ordered[0][1]) / abs(ordered[0][1])
            mod_chg = (ordered[-1][2] - ordered[0][2]) / abs(ordered[0][2])
            entry["obs_chg"] = round(obs_chg, 3)
            entry["mod_chg"] = round(mod_chg, 3)
            if (obs_chg > 0.05 and mod_chg < -0.05) or (obs_chg < -0.05 and mod_chg > 0.05):
                entry["trend_reversed"] = True
                trend_reversals.append(f"{sk} (obs {obs_chg:+.1%} vs mod {mod_chg:+.1%})")
        stream_summary[sk] = entry
        if abs(bias_s) > 0.35 and wape_s > 0.35:
            severe_streams.append(f"{sk} (bias={bias_s:+.1%}, WAPE={wape_s:.1%})")
        elif abs(bias_s) > 0.15:
            warn.append(f"holdout stream bias >15%: {sk} (bias={bias_s:+.1%}, WAPE={wape_s:.1%})")

    if stream_summary:
        metrics["holdout_stream_summary"] = stream_summary
    if trend_reversals:
        warn.append(f"holdout trend reversal on {len(trend_reversals)} stream(s): {'; '.join(trend_reversals[:4])}")
    if severe_streams:
        warn.append(f"severe holdout stream bias (>35%) on {len(severe_streams)} stream(s): {'; '.join(severe_streams[:4])}")

    ho_cov_tot = ho_cov_in = 0
    for r in ho_rows:
        obs = _to_float(r.get("observed"))
        lo = _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower"))
        hi = _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))
        if obs is not None and lo is not None and hi is not None:
            ho_cov_tot += 1
            if lo - 1e-9 <= obs <= hi + 1e-9:
                ho_cov_in += 1
    if ho_cov_tot > 0:
        metrics["holdout_ci_coverage"] = f"{ho_cov_in}/{ho_cov_tot}"
        metrics["holdout_ci_coverage_pct"] = round(100.0 * ho_cov_in / ho_cov_tot, 2)

    if isinstance(cal_doc, dict):
        flat = json.dumps(cal_doc)
        m_ess = re.search(r'"ess"\s*:\s*([0-9.]+)', flat, re.I)
        if m_ess:
            ess_v = float(m_ess.group(1))
            metrics["posterior_ess"] = ess_v
            if ess_v < 200:
                hard.append(f"low posterior ESS={ess_v:.1f} (<200); increase sampling budget or improve proposal")
        m_rh = re.search(r'"r_?hat(?:_max)?"\s*:\s*([0-9.]+)', flat, re.I)
        if m_rh:
            rh_v = float(m_rh.group(1))
            metrics["posterior_rhat"] = rh_v
            if rh_v > 1.05:
                warn.append(f"elevated R-hat={rh_v:.4f} (>1.05); check chain convergence")

        ident = cal_doc.get("identifiability")
        if isinstance(ident, dict):
            n_free = ident.get("n_free_params")
            n_obs = ident.get("n_train_obs")
            opp = ident.get("obs_per_param")
            frac_pd = ident.get("fraction_prior_dominated")
            pd_list = ident.get("prior_dominated_params") or []
            b_hits = ident.get("boundary_hits") or []
            metrics["identifiability"] = {
                "n_free_params": n_free,
                "n_train_obs": n_obs,
                "obs_per_param": opp,
                "n_data_constrained": ident.get("n_data_constrained"),
                "n_prior_dominated": ident.get("n_prior_dominated"),
                "fraction_prior_dominated": frac_pd,
                "prior_dominated_params": pd_list[:10],
                "boundary_hits": b_hits[:6],
            }
            if isinstance(opp, (int, float)) and opp < 1.5:
                warn.append(
                    f"under-determined calibration: only {n_obs} training obs for {n_free} free params (obs_per_param={opp:.2f} < 1.5)"
                )
            if isinstance(frac_pd, (int, float)) and frac_pd > 0.60 and pd_list:
                warn.append(
                    f"{100.0 * frac_pd:.0f}% of calibrated parameters are prior-dominated (<20% variance contraction): "
                    f"{', '.join(str(x) for x in pd_list[:6])}"
                )
            severe_b_hits: list[str] = []

            def _scan_b_hits(obj: Any) -> None:
                if isinstance(obj, dict):
                    bm = _to_float(obj.get("boundary_mass"))
                    if bm is not None and bm >= 0.80:
                        severe_b_hits.append(f"{obj.get('name', 'param')} ({bm:.0%} pinned)")
                    for k, v in obj.items():
                        if k == "boundary_hits" and isinstance(v, list):
                            for bh in v:
                                m_pct = re.search(r"(\d+(?:\.\d+)?)%", str(bh))
                                if m_pct and float(m_pct.group(1)) >= 80.0:
                                    severe_b_hits.append(str(bh))
                        elif isinstance(v, dict):
                            bm2 = _to_float(v.get("boundary_mass"))
                            if bm2 is not None and bm2 >= 0.80:
                                severe_b_hits.append(f"{k} ({bm2:.0%} pinned)")
                            else:
                                _scan_b_hits(v)

            _scan_b_hits(ident)
            severe_b_hits = list(dict.fromkeys(severe_b_hits))
            if severe_b_hits:
                hard.append(
                    f"severe posterior wall-pinning (>=80% mass at prior bound) on {', '.join(severe_b_hits[:4])}"
                )
            elif b_hits:
                warn.append(f"posterior boundary crowding on parameter(s): {', '.join(str(x) for x in b_hits[:5])}")
        else:
            hard.append(
                "calibration.json missing 'identifiability' block; use v3.lib.calib.identifiability_report(...) "
                "to audit data-constrained vs prior-dominated parameters"
            )


def check_cross_file_parity(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    """P0 Fix #4b: Verify calibrated posterior medians in model_spec.yaml agree with calibration.json."""
    cal_p = app_dir / "output" / "calibration.json"
    ms_p = app_dir / "output" / "model_spec.yaml"
    if not cal_p.is_file() or not ms_p.is_file():
        return
    try:
        cal_doc = json.loads(cal_p.read_text(encoding="utf-8"))
        ms_doc = yaml.safe_load(ms_p.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(cal_doc, dict) or not isinstance(ms_doc, dict):
        return
    cal_params = ((cal_doc.get("identifiability") or {}).get("parameters") or {})
    if not isinstance(cal_params, dict) or not cal_params:
        return

    # Flatten numeric parameter dicts inside model_spec.yaml
    ms_vals: dict[str, float] = {}

    def _walk_ms(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in cal_params:
                    if isinstance(v, (int, float)):
                        ms_vals[k] = float(v)
                    elif isinstance(v, dict):
                        for vk in ("post_median", "posterior_median", "median", "value", "point"):
                            fv = _to_float(v.get(vk))
                            if fv is not None:
                                ms_vals[k] = fv
                                break
                elif isinstance(v, (dict, list)):
                    _walk_ms(v)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    nm = str(item.get("name") or "")
                    if nm in cal_params:
                        for vk in ("post_median", "posterior_median", "median", "value", "point"):
                            fv = _to_float(item.get(vk))
                            if fv is not None:
                                ms_vals[nm] = fv
                                break
                    _walk_ms(item)

    _walk_ms(ms_doc)
    drifts: list[str] = []
    for pname, ms_v in ms_vals.items():
        cal_v = _to_float((cal_params.get(pname) or {}).get("post_median"))
        if cal_v is None or not math.isfinite(cal_v):
            continue
        denom = max(abs(cal_v), abs(ms_v), 1e-9)
        if abs(ms_v - cal_v) > max(1e-4, 0.05 * denom):
            drifts.append(f"{pname}: model_spec={ms_v:.4g} vs calibration.json={cal_v:.4g}")
    metrics["cross_file_param_checked"] = len(ms_vals)
    if drifts:
        hard.append(
            f"cross-file posterior mismatch between model_spec.yaml and calibration.json: {'; '.join(drifts[:5])}"
        )


def check_report_audit(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    rep_p = app_dir / "output" / "report.md"
    bib_p = app_dir / "output" / "bibliography.json"
    ans_p = app_dir / "output" / "answer.json"
    if not rep_p.is_file():
        return
    txt = rep_p.read_text(encoding="utf-8", errors="replace")
    kb = round(len(txt.encode("utf-8")) / 1024.0, 1)
    metrics["report_kb"] = kb
    if kb < 8.0:
        hard.append(f"report.md is too short ({kb} KB < 8 KB); write a thorough decision-ready report")
    elif kb > 75.0:
        warn.append(f"report.md is long ({kb} KB > 75 KB); keep working report crisp (25-55 KB)")

    cov_pct = metrics.get("holdout_ci_coverage_pct")
    if isinstance(cov_pct, (int, float)) and cov_pct < 99.9:
        if re.search(r"100(?:\.0)?%\s+(?:holdout|out[- ]of[- ]sample|empirical|predictive)\s+(?:interval\s+)?coverage", txt, re.I):
            hard.append(
                f"report.md claims 100% holdout coverage, contradicting calibration_fit.csv "
                f"({metrics.get('holdout_ci_coverage')}, {cov_pct:.1f}%)"
            )

    if bib_p.is_file():
        try:
            bib_raw = bib_p.read_text(encoding="utf-8")
            bib_doc = json.loads(bib_raw)
            bib_dois = {d.rstrip(".,);:]").lower() for d in DOI_RE.findall(bib_raw)}
            bib_pmids = set(PMID_RE.findall(bib_raw))
            rep_dois = {d.rstrip(".,);:]").lower() for d in DOI_RE.findall(txt)}
            rep_pmids = set(PMID_RE.findall(txt))
            missing_dois = sorted(rep_dois - bib_dois)
            if missing_dois:
                warn.append(f"DOI(s) cited in report.md missing from bibliography.json: {missing_dois[:5]}")
            missing_pmids = sorted(rep_pmids - bib_pmids)
            if missing_pmids:
                warn.append(f"PMID(s) cited in report.md missing from bibliography.json: {missing_pmids[:5]}")
            papers = bib_doc.get("papers") if isinstance(bib_doc, dict) else None
            if not isinstance(papers, list) or len(papers) < 3:
                hard.append(
                    f"bibliography.json must contain a 'papers' list with >=3 verifiable primary sources "
                    f"(found {len(papers) if isinstance(papers, list) else 0})"
                )
            metrics["n_bib_refs"] = len(papers) if isinstance(papers, list) else 0
            params_reg = bib_doc.get("parameters") if isinstance(bib_doc, dict) else None
            if isinstance(params_reg, list):
                n_num = sum(
                    1 for p in params_reg
                    if isinstance(p, dict)
                    and _to_float(p.get("value") if p.get("value") is not None else p.get("point")) is not None
                    and str(p.get("source") or p.get("citation") or p.get("paper_id") or "").strip()
                )
                metrics["n_bib_numeric_params"] = n_num
                if n_num < 4:
                    hard.append(
                        f"bibliography.json 'parameters' list has only {n_num} sourced numeric entries (need >=4)"
                    )
                fixed_p = [
                    p for p in params_reg
                    if isinstance(p, dict)
                    and "calibrat" not in str(p.get("name") or p.get("id") or "").lower()
                    and "posterior" not in str(p.get("source") or "").lower()
                ]
                assumed_p = [
                    p for p in fixed_p
                    if re.search(r"\bassum|\bindicative|\bdefault", str(p.get("source") or ""), re.I)
                ]
                if fixed_p:
                    frac_a = len(assumed_p) / len(fixed_p)
                    metrics["bib_fixed_assumption_frac"] = round(frac_a, 3)
                    if frac_a > 0.35 and len(assumed_p) >= 6:
                        warn.append(
                            f"{len(assumed_p)}/{len(fixed_p)} ({100.0*frac_a:.0f}%) fixed parameters in bibliography.json "
                            f"are labeled 'assumption'"
                        )
            else:
                hard.append("bibliography.json missing 'parameters' list with numeric 'value', 'units', and 'source'")
        except Exception:
            pass

    # P0 Fix #1: Recursive headline scalar traceability across ALL of answer.json <-> report.md
    if ans_p.is_file():
        try:
            ans = json.loads(ans_p.read_text(encoding="utf-8"))
            if not isinstance(ans, dict) or not ans:
                hard.append("answer.json is empty or not a JSON object")
                return
            all_scalars = _collect_answer_scalars(ans)
            if not all_scalars:
                warn.append("answer.json contains 0 numeric headline scalars")
                return
            rep_nums = _extract_report_numbers(txt)
            matched = 0
            missing_keys: list[str] = []
            for key_path, fv in all_scalars:
                if _num_in_report(fv, rep_nums):
                    matched += 1
                else:
                    missing_keys.append(f"{key_path}={fv:.4g}")
            frac = matched / len(all_scalars)
            metrics["answer_report_numeric_match"] = f"{matched}/{len(all_scalars)}"
            metrics["answer_report_numeric_match_pct"] = round(100.0 * frac, 1)
            if frac < 0.90:
                hard.append(
                    f"answer.json <-> report.md numeric traceability gap: only {matched}/{len(all_scalars)} "
                    f"({100.0*frac:.1f}% < 90%) headline scalars appear in report.md "
                    f"(missing e.g. {', '.join(missing_keys[:6])})"
                )
        except Exception as e:
            hard.append(f"answer.json audit failed: {e}")


def check_calibration_stage_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    for fp in (app_dir / "output" / "calibration.json", app_dir / "output" / "calibration_fit.csv"):
        if not fp.is_file() or fp.stat().st_size == 0:
            hard.append(f"missing or empty Stage-2a calibration deliverable: {fp.relative_to(app_dir)}")
    pngs = sorted((app_dir / "output").glob("*.png")) if (app_dir / "output").is_dir() else []
    cal_pngs = [p for p in pngs if re.search(r"cal|fit|holdout|fig1", p.name, re.I)]
    metrics["cal_pngs"] = [p.name for p in (cal_pngs or pngs)[:4]]
    if not pngs:
        hard.append("missing Stage-2a calibration/holdout diagnostic figure (output/fig1_calibration_holdout.png)")


def verify_workspace(
    app_dir: str | Path,
    *,
    stage: str = "full",
    run_repro: bool = True,
    repro_timeout_s: int = 420,
    extra_pythonpath: str | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Run deterministic v3 verification gate on `app_dir` and return structured report dict."""
    root = Path(app_dir).resolve()
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}

    check_data_and_contract(root, hard, warn, metrics)
    if stage == "cal":
        check_calibration_stage_deliverables(root, hard, warn, metrics)
        check_calibration_and_holdout(root, hard, warn, metrics)
        out_p = root / "v3_verify_cal_report.json"
    else:
        check_deliverables(root, hard, warn, metrics)
        check_invariants_and_policy(root, hard, warn, metrics)
        check_calibration_and_holdout(root, hard, warn, metrics)
        check_cross_file_parity(root, hard, warn, metrics)
        check_report_audit(root, hard, warn, metrics)
        if run_repro and (root / "model" / "reproduce.py").is_file() and (root / "output" / "scenarios.csv").is_file():
            check_offline_reproduction(
                root, hard, warn, metrics, timeout_s=repro_timeout_s, extra_pythonpath=extra_pythonpath
            )
        out_p = root / "v3_verify_report.json"

    report = {
        "stage": stage,
        "ok": len(hard) == 0,
        "hard_failures": hard,
        "warnings": warn,
        "metrics": metrics,
    }
    if write_report:
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="modeling-agentic v3 deterministic exit verifier")
    ap.add_argument("--app-dir", default=os.environ.get("V3_APP_DIR", "/app"))
    ap.add_argument("--stage", choices=["cal", "full"], default="full")
    ap.add_argument("--skip-repro", action="store_true")
    ap.add_argument("--repro-timeout", type=int, default=int(os.environ.get("V3_REPRO_TIMEOUT_S", "420")))
    args = ap.parse_args()

    rep = verify_workspace(
        args.app_dir,
        stage=args.stage,
        run_repro=not args.skip_repro,
        repro_timeout_s=args.repro_timeout,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
