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
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

SIGNED_METRIC_TOKENS = {
    "incremental", "inc", "delta", "net", "nmb", "inmb", "averted", "diff", "change", "saving",
    "savings", "saved", "icer", "return", "roi", "margin", "gap", "surplus", "deficit", "reduction",
    "benefit", "loss", "excess", "growth", "trend", "slope", "log", "log10", "log2", "bias",
    "residual", "error", "avoided", "prevented", "shift", "gain", "balance", "elasticity",
}
BURDEN_COUNT_TOKENS = {
    "cases", "deaths", "dalys", "qalys", "hospitalizations", "admissions",
    "infections", "incidence", "prevalence", "burden", "doses", "visits", "episodes",
}
EXPLICIT_SIGNED_TOKENS = {
    "net", "incremental", "inc", "delta", "diff", "change",
    "averted", "prevented", "avoided", "reduction", "saved", "savings",
    "nmb", "inmb", "icer", "roi", "gain", "excess", "shift", "bias", "residual", "error",
}
_SCEN_VALUE_COLS = {
    "point", "value", "median", "mean", "ci_low", "ci_high",
    "lower", "upper", "q025", "q975", "p025", "p975", "sd", "std", "se",
}
_FORBIDDEN_CACHE_EXTS = {".pkl", ".pickle", ".npz", ".npy", ".joblib", ".h5", ".hdf5", ".rds", ".rdata"}
ANSWER_METADATA_KEYS = {
    "seed", "n_draws", "n_psa", "n_post", "n_init", "n_steps", "n_samples",
    "schema_version", "version", "year", "start_year", "end_year", "horizon_years",
    "horizon", "discount_rate", "ci_low", "ci_high", "lower", "upper", "q025", "q975",
    "p025", "p975", "sd", "std", "se", "n_obs", "n_rows", "n_params", "n_free_params",
    "n_train_obs", "ess", "rhat", "rhat_max", "pareto_k", "elapsed_sec", "runtime_s",
}
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
PMID_RE = re.compile(r"\bPMID[:\s#]*(\d{6,9})\b", re.IGNORECASE)
HOLDOUT_SPLIT_ALIASES = frozenset({"holdout", "test", "validation", "oos"})
HOLDOUT_SPLIT_TOKENS = ("holdout", "test", "validation", "oos", "eval", "forecast")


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


def _metric_tokens(metric: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", metric.lower()) if t}


def _is_signed_metric(metric: str) -> bool:
    return bool(_metric_tokens(metric) & SIGNED_METRIC_TOKENS)


def _is_ambiguous_burden_metric(metric: str) -> bool:
    """True if metric contains burden/count words without an explicit signed/impact token."""
    toks = _metric_tokens(metric)
    return bool(toks & BURDEN_COUNT_TOKENS) and not bool(toks & EXPLICIT_SIGNED_TOKENS)


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


_LABEL_REF_RE = re.compile(
    r"\b(?:table|figure|fig\.?|section|sec\.?|stage|step|appendix|box|panel|eq\.?|equation)\s+\d+(?:\.\d+)*\b",
    re.I,
)


def _extract_report_numbers(txt: str) -> list[float]:
    cleaned = _LABEL_REF_RE.sub(" ", txt)
    rep_nums: list[float] = []
    for m in re.finditer(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB%]))?", cleaned, re.I):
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
        # Structured scalar dict {"point": ..., "ci_low": ..., "ci_high": ...}: capture primary scalar
        # AND continue traversing any non-metadata sibling dicts/lists!
        emitted_primary = False
        primary_keys = ("point", "value", "median", "mean")
        if any(k in obj for k in primary_keys) and not any(
            isinstance(obj.get(k), (dict, list)) for k in primary_keys if k in obj
        ):
            for pk in primary_keys:
                fv = _to_float(obj.get(pk))
                if fv is not None and math.isfinite(fv):
                    found.append((prefix or pk, fv))
                    emitted_primary = True
                    break
        for k, v in obj.items():
            kl = str(k).lower()
            if emitted_primary and kl in primary_keys:
                continue
            if kl in ANSWER_METADATA_KEYS or kl.startswith(("meta", "provenance", "timestamp", "hash")):
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                found.extend(_collect_answer_scalars(v, path))
            elif not emitted_primary:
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
    if isinstance(man, list):
        entries = man
    elif isinstance(man, dict):
        entries = man.get("datasets") or man.get("files") or []
    else:
        hard.append("data_collected/manifest.json must be a JSON object or list")
        return
    if isinstance(entries, dict):
        entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
    if not isinstance(entries, list) or not entries:
        hard.append("data_collected/manifest.json lists 0 primary datasets")
        return
    data_root = data_dir.resolve()
    verified = 0
    with_url = 0
    for item in entries:
        if not isinstance(item, dict):
            continue
        fn = item.get("filename") or item.get("path") or item.get("file")
        if not fn:
            continue
        fn_str = str(fn).strip()
        fn_p = Path(fn_str)
        if fn_p.is_absolute() or ".." in fn_p.parts:
            hard.append(f"manifest dataset path must be relative to data_collected/ without '..': {fn_str}")
            continue
        # Normalize optional leading 'data_collected/' prefix
        if fn_p.parts and fn_p.parts[0] == "data_collected":
            fn_p = Path(*fn_p.parts[1:])
        fp = data_root / fn_p
        if fp.is_symlink():
            hard.append(f"manifest dataset must not be a symlink: {fn_str}")
            continue
        try:
            fp_res = fp.resolve()
        except OSError:
            hard.append(f"manifest dataset unresolvable: {fn_str}")
            continue
        if fp_res != data_root and data_root not in fp_res.parents:
            hard.append(f"manifest dataset escapes data_collected/: {fn_str}")
            continue
        if not fp_res.is_file():
            hard.append(f"manifest dataset missing on disk: {fn_str}")
            continue
        if fp_res.stat().st_size == 0:
            hard.append(f"manifest dataset is empty (0 bytes): {fn_str}")
            continue
        exp_sha = str(item.get("sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
            hard.append(f"manifest entry missing valid 64-hex sha256 for {fn_str}")
            continue
        got_sha = _sha256(fp_res)
        if got_sha != exp_sha:
            hard.append(f"SHA-256 mismatch for {fn_str} (manifest={exp_sha[:12]}, disk={got_sha[:12]})")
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

    # v3.5.1 Fix: Reject raw literature search-result dumps saved inside data_collected/
    # (uninspected multi-hit search caches belong in /tmp, never inside data_collected/).
    _raw_search_re = re.compile(
        r"^(?:epmc|europepmc|pubmed|scholar|crossref|openalex|s2)_search.*\.(?:json|xml|csv|txt)$", re.I
    )
    raw_search_dumps = sorted(
        str(p.relative_to(data_root))
        for p in data_root.rglob("*")
        if p.is_file() and not p.is_symlink() and _raw_search_re.match(p.name)
    )
    if raw_search_dumps:
        metrics["raw_search_dumps"] = raw_search_dumps
        hard.append(
            f"raw literature search-result dump(s) found inside data_collected/: {', '.join(raw_search_dumps[:5])}; "
            "remove raw search caches from data_collected/ (and manifest.json) so uninspected search hits cannot contaminate the study"
        )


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
        if fp.is_symlink():
            hard.append(f"symlinked required deliverable rejected (Stage 5 lock integrity): {fp.relative_to(app_dir)}")
        elif not fp.is_file():
            hard.append(f"missing required deliverable: {fp.relative_to(app_dir)}")
        elif fp.stat().st_size == 0:
            hard.append(f"empty required deliverable: {fp.relative_to(app_dir)}")

    # P1-10 Fix: Reject symlinks anywhere in locked workspace trees so Stage 5 SHA-256 lock cannot be bypassed
    symlink_hits: list[str] = []
    dc_p = app_dir / "decision_contract.yaml"
    if dc_p.is_symlink():
        symlink_hits.append("decision_contract.yaml")
    for sub in ("model", "output", "data_collected"):
        base = app_dir / sub
        if base.is_symlink():
            symlink_hits.append(sub)
            continue
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            if p.is_symlink():
                symlink_hits.append(str(p.relative_to(app_dir)))
    if symlink_hits:
        hard.append(
            f"symlinked file/directory rejected inside locked workspace tree: {', '.join(symlink_hits[:5])}"
        )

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
                    ("population", ("population", "target_population", "demographics", "cohort"), (dict, str)),
                    ("compartments", ("compartments", "states", "health_states"), (list,)),
                    ("parameters", ("parameters", "calibrated_parameters", "fixed_parameters"), (dict, list)),
                    ("interventions", ("interventions", "strategies", "comparators"), (list, dict)),
                    ("time_horizon", ("time_horizon", "horizon", "time_step", "simulation_period"), (dict, str, int, float)),
                    ("outcomes", ("outcomes", "primary_outcomes", "endpoints", "metrics"), (list,)),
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
                    elif isinstance(matched_val, bool) or not isinstance(matched_val, allowed_types):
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
        tmp_root = Path(td).resolve()
        tmp_data = tmp_root / "data_collected"
        tmp_model = tmp_root / "model"
        tmp_out = tmp_root / "output"
        tmp_out.mkdir(parents=True, exist_ok=True)
        tmp_model.mkdir(parents=True, exist_ok=True)
        tmp_data.mkdir(parents=True, exist_ok=True)

        # P0 Fix #3 (hardened): Copy ONLY regular .py source files (no symlinks, no caches!)
        src_model = (app_dir / "model").resolve()
        copied_py = 0
        for src_p in src_model.rglob("*.py"):
            if "__pycache__" in src_p.parts or src_p.is_symlink():
                continue
            rel = src_p.relative_to(src_model)
            dst = tmp_model / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst)
            copied_py += 1
        metrics["repro_cleanroom_py_files"] = copied_py

        # Copy ONLY manifest.json + SHA-256 verified manifest-listed regular data files (ZERO cache blobs!)
        src_data = (app_dir / "data_collected").resolve()
        man_src = src_data / "manifest.json"
        copied_data = 0
        if man_src.is_file() and not man_src.is_symlink():
            shutil.copy2(man_src, tmp_data / "manifest.json")
            try:
                man = json.loads(man_src.read_text(encoding="utf-8"))
                entries = man if isinstance(man, list) else (
                    (man.get("datasets") or man.get("files") or []) if isinstance(man, dict) else []
                )
                if isinstance(entries, dict):
                    entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
                for item in (entries if isinstance(entries, list) else []):
                    if not isinstance(item, dict):
                        continue
                    fn = str(item.get("filename") or item.get("path") or item.get("file") or "").strip()
                    if not fn:
                        continue
                    fn_p = Path(fn)
                    if fn_p.is_absolute() or ".." in fn_p.parts:
                        continue
                    if fn_p.parts and fn_p.parts[0] == "data_collected":
                        fn_p = Path(*fn_p.parts[1:])
                    if fn_p.suffix.lower() in _FORBIDDEN_CACHE_EXTS:
                        continue
                    src_f = src_data / fn_p
                    if src_f.is_symlink() or not src_f.is_file():
                        continue
                    src_f_res = src_f.resolve()
                    if src_f_res != src_data and src_data not in src_f_res.parents:
                        continue
                    exp_sha = str(item.get("sha256") or "").strip().lower()
                    if re.fullmatch(r"[0-9a-f]{64}", exp_sha) and _sha256(src_f_res) != exp_sha:
                        continue
                    dst_f = tmp_data / fn_p
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_f_res, dst_f)
                    copied_data += 1
            except Exception:
                pass
        metrics["repro_cleanroom_data_files"] = copied_data

        # Copy decision_contract.yaml if present (read-only contract metadata, never caches)
        dc_src = app_dir / "decision_contract.yaml"
        if dc_src.is_file() and not dc_src.is_symlink():
            shutil.copy2(dc_src, tmp_root / "decision_contract.yaml")

        # Copy pure-.py local packages (ma_lib or v3) if present directly inside app_dir
        for pkg_name in ("ma_lib", "v3"):
            pkg_src = app_dir / pkg_name
            if pkg_src.is_dir() and not pkg_src.is_symlink():
                for pyf in pkg_src.rglob("*.py"):
                    if "__pycache__" in pyf.parts or pyf.is_symlink():
                        continue
                    dst_p = tmp_root / pkg_name / pyf.relative_to(pkg_src)
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(pyf, dst_p)

        # P0-1/P0-2 + P1-12c Fix: Strict allowlist env — ZERO API keys, ZERO MA_COMPUTE_SCHEDULER, forced local mode!
        # Install clean-room audit hook via sitecustomize.py prepended to PYTHONPATH so BOTH reproduce.py AND
        # any spawned child Python subprocess inherit offline network blocking + workspace confinement (including relative reads).
        src_root_str = str(app_dir.resolve())
        tmp_root_str = str(tmp_root)
        hook_dir = tmp_root / "_v3_cleanroom_hook"
        hook_dir.mkdir(parents=True, exist_ok=True)
        hook_code = (
            "import os, sys\n"
            f"_SRC = os.path.realpath({src_root_str!r})\n"
            f"_TMP = os.path.realpath({tmp_root_str!r})\n"
            "def _v3_cleanroom_audit(ev, args):\n"
            "    if ev in ('socket.connect', 'socket.create_connection', 'urllib.Request'):\n"
            "        raise PermissionError(f'clean-room offline violation: {ev} blocked')\n"
            "    if ev == 'os.chdir' and args:\n"
            "        p = args[0]\n"
            "        if isinstance(p, (str, bytes)):\n"
            "            ps = os.fsdecode(p)\n"
            "            if ps:\n"
            "                rp = os.path.realpath(ps)\n"
            "                if (rp == _SRC or rp.startswith(_SRC + os.sep)) and not (rp == _TMP or rp.startswith(_TMP + os.sep)):\n"
            "                    raise PermissionError(f'clean-room chdir escape blocked: {ps}')\n"
            "    if ev == 'open' and args:\n"
            "        p = args[0]\n"
            "        if isinstance(p, (str, bytes)):\n"
            "            ps = os.fsdecode(p)\n"
            "            if ps:\n"
            "                rp = os.path.realpath(ps)\n"
            "                if (rp == _SRC or rp.startswith(_SRC + os.sep)) and not (rp == _TMP or rp.startswith(_TMP + os.sep)):\n"
            "                    raise PermissionError(f'clean-room workspace escape blocked: {ps}')\n"
            "if not getattr(sys, '_v3_cleanroom_audit_installed', False):\n"
            "    sys._v3_cleanroom_audit_installed = True\n"
            "    sys.addaudithook(_v3_cleanroom_audit)\n"
        )
        (hook_dir / "sitecustomize.py").write_text(hook_code, encoding="utf-8")

        pp_parts = [str(hook_dir), str(tmp_root), str(tmp_model)]
        if extra_pythonpath:
            pp_parts.append(extra_pythonpath)
        env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_root),
            "TMPDIR": str(tmp_root),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "MPLCONFIGDIR": str(tmp_root / ".mpl"),
            "V3_COMPUTE_MODE": "local",
            "MA_COMPUTE_BACKEND": "local",
            "DMB_DATA_DIR": str(tmp_data),
            "DMB_OUT_DIR": str(tmp_out),
            "PYTHONPATH": os.pathsep.join(pp_parts),
            "http_proxy": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "",
            "PYTHONUNBUFFERED": "1",
        }
        launcher_code = (
            "import runpy, sys\n"
            "import sitecustomize  # noqa: F401\n"
            f"sys.argv = [{str(tmp_model / 'reproduce.py')!r}]\n"
            f"runpy.run_path({str(tmp_model / 'reproduce.py')!r}, run_name='__main__')\n"
        )
        t0 = time.monotonic()
        proc_obj = subprocess.Popen(
            [sys.executable, "-c", launcher_code],
            cwd=str(tmp_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out_s, err_s = proc_obj.communicate(timeout=timeout_s)
            rc = proc_obj.returncode
            elapsed = round(time.monotonic() - t0, 2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc_obj.pid, signal.SIGKILL)
            except OSError:
                proc_obj.kill()
            proc_obj.communicate()
            hard.append(f"offline reproduce.py timed out after {timeout_s}s (must run fast offline <= {timeout_s}s)")
            metrics["repro_seconds"] = timeout_s
            return
        finally:
            if proc_obj.poll() is None:
                try:
                    os.killpg(proc_obj.pid, signal.SIGKILL)
                except OSError:
                    proc_obj.kill()
                proc_obj.wait()

        metrics["repro_seconds"] = elapsed
        if rc != 0:
            tail = (err_s or out_s or "")[-600:].strip()
            hard.append(
                f"clean-room offline reproduce.py failed (rc={rc} in {elapsed}s — "
                f"must run from .py sources + DMB_DATA_DIR with no pre-saved caches or network): {tail}"
            )
            return

        repro_scen = tmp_out / "scenarios.csv"
        if not repro_scen.is_file():
            hard.append("offline reproduce.py did not write scenarios.csv into DMB_OUT_DIR (must honor DMB_OUT_DIR env var)")
            return

        # v3.3.0 Lesson 4a: Verify clean-room empty-dir regeneration of ALL core shipped analytic artifacts
        # (prevents reproduce.py from silently skipping calibration.json / calibration_fit.csv / sensitivity.json / answer.json).
        regen_missing: list[str] = []
        for req_name in ("calibration.json", "calibration_fit.csv", "sensitivity.json", "answer.json"):
            shipped_p = app_dir / "output" / req_name
            regen_p = tmp_out / req_name
            if shipped_p.is_file() and shipped_p.stat().st_size > 0:
                if not regen_p.is_file() or regen_p.stat().st_size == 0:
                    regen_missing.append(req_name)
        metrics["repro_missing_artifacts"] = regen_missing
        if regen_missing:
            hard.append(
                f"offline reproduce.py into an empty DMB_OUT_DIR failed to regenerate shipped artifact(s): "
                f"{', '.join(regen_missing)} (must regenerate calibration & policy outputs cleanly from .py + DMB_DATA_DIR)"
            )
        shipped_cal_csv = app_dir / "output" / "calibration_fit.csv"
        regen_cal_csv = tmp_out / "calibration_fit.csv"
        if shipped_cal_csv.is_file() and regen_cal_csv.is_file():
            n_ship_cal = len(_load_csv_rows(shipped_cal_csv))
            n_regen_cal = len(_load_csv_rows(regen_cal_csv))
            metrics["repro_cal_fit_rows"] = f"{n_regen_cal}/{n_ship_cal}"
            if n_ship_cal >= 5 and n_regen_cal < int(0.90 * n_ship_cal):
                hard.append(
                    f"offline reproduce.py regenerated only {n_regen_cal}/{n_ship_cal} rows of calibration_fit.csv "
                    f"in an empty DMB_OUT_DIR (do not rely on pre-existing output files or drop holdout/validation rows)"
                )

        orig_rows = _load_csv_rows(orig_scen)
        repro_rows = _load_csv_rows(repro_scen)
        if not orig_rows or not repro_rows:
            hard.append(f"scenarios.csv empty (orig={len(orig_rows)}, repro={len(repro_rows)})")
            return

        # P0-3 Fix: Key on ALL non-value columns (scenario, metric, perspective, year, horizon, stratum, age, ...)
        key_cols = [c for c in orig_rows[0].keys() if c and c.strip().lower() not in _SCEN_VALUE_COLS]
        if not key_cols:
            key_cols = list(orig_rows[0].keys())[:3]

        def _row_key(r: dict[str, str]) -> tuple[str, ...]:
            return tuple(str(r.get(c, "")).strip() for c in key_cols)

        def _row_vals(r: dict[str, str]) -> tuple[float | None, float | None, float | None]:
            pt = None
            for col in ("point", "value", "median", "mean"):
                if col in r:
                    v = _to_float(r[col])
                    if v is not None:
                        pt = v
                        break
            lo = _to_float(r.get("ci_low") if "ci_low" in r else r.get("lower"))
            hi = _to_float(r.get("ci_high") if "ci_high" in r else r.get("upper"))
            return pt, lo, hi

        orig_map: dict[tuple[str, ...], tuple[float | None, float | None, float | None]] = {}
        repro_map: dict[tuple[str, ...], tuple[float | None, float | None, float | None]] = {}
        dup_orig = 0
        for r in orig_rows:
            k = _row_key(r)
            if k in orig_map:
                dup_orig += 1
            orig_map[k] = _row_vals(r)
        for r in repro_rows:
            repro_map[_row_key(r)] = _row_vals(r)
        if dup_orig > 0:
            warn.append(f"scenarios.csv has {dup_orig} duplicate dimension key(s) across {key_cols}")

        matched = 0
        mismatches: list[str] = []
        for k, (v0, lo0, hi0) in orig_map.items():
            if v0 is None:
                continue
            if k not in repro_map or repro_map[k][0] is None:
                mismatches.append(f"missing key {k}")
                continue
            v1, lo1, hi1 = repro_map[k]
            assert v1 is not None
            matched += 1
            # P1-11 Fix: Reject non-finite values explicitly (inf > inf would otherwise evaluate False!)
            if not (math.isfinite(v0) and math.isfinite(v1)):
                mismatches.append(f"{k}(point): non-finite orig={v0!r} vs repro={v1!r}")
                continue
            denom = max(abs(v0), abs(v1), 1e-9)
            if abs(v0 - v1) > max(1e-6, 0.05 * denom):
                mismatches.append(f"{k}(point): orig={v0:.6g} vs repro={v1:.6g}")
                continue
            for lbl, b0, b1 in (("ci_low", lo0, lo1), ("ci_high", hi0, hi1)):
                if b0 is not None and b1 is not None:
                    if not (math.isfinite(b0) and math.isfinite(b1)):
                        mismatches.append(f"{k}({lbl}): non-finite orig={b0!r} vs repro={b1!r}")
                        break
                    bd = max(abs(b0), abs(b1), 1e-9)
                    if abs(b0 - b1) > max(1e-5, 0.08 * bd):
                        mismatches.append(f"{k}({lbl}): orig={b0:.6g} vs repro={b1:.6g}")
                        break
        extra_keys = [k for k in repro_map if k not in orig_map]
        if extra_keys:
            mismatches.append(f"{len(extra_keys)} unexpected extra key(s) in reproduced scenarios.csv")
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
    missing_points: list[str] = []
    unpaired_bounds: list[str] = []
    neg_counts: list[str] = []
    ambig_neg_burden: list[str] = []
    bad_ci_order: list[str] = []
    pt_outside_ci: list[str] = []
    zero_binary_ci: list[str] = []
    dim_cols = [
        c for c in rows[0].keys()
        if c and c.strip().lower() not in _SCEN_VALUE_COLS and c.strip().lower() not in ("scenario", "strategy")
    ]
    by_scen: dict[str, dict[tuple[str, ...], float]] = {}

    for r in rows:
        scen = str(r.get("scenario") or r.get("strategy") or "").strip()
        met = str(r.get("metric") or "").strip()
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        lo = _to_float(r.get("ci_low"))
        hi = _to_float(r.get("ci_high"))
        for raw_c in ("point", "value", "ci_low", "ci_high"):
            if raw_c in r and str(r[raw_c]).strip().lower() in ("nan", "inf", "-inf", "infinity"):
                n_nan += 1
        if pt is None:
            missing_points.append(f"{scen}/{met}")
        elif not math.isfinite(pt):
            n_nan += 1
        else:
            if scen and met:
                dim_k = tuple(str(r.get(c, "")).strip() for c in dim_cols) if dim_cols else (met,)
                by_scen.setdefault(scen, {})[dim_k] = pt
        if (lo is None) != (hi is None):
            unpaired_bounds.append(f"{scen}/{met}")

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
    if missing_points:
        hard.append(f"scenarios.csv has {len(missing_points)} missing/non-numeric point estimate(s): {'; '.join(missing_points[:5])}")
    if unpaired_bounds:
        hard.append(f"scenarios.csv has {len(unpaired_bounds)} row(s) with unpaired ci_low/ci_high: {'; '.join(unpaired_bounds[:5])}")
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

    _subvariant_re = re.compile(r"^(.+?)(?:__(?:h\d+|hyp\w*|sens_\w*|tier_\w*|base|ref))$", re.I)

    def _base_arm(name: str) -> str:
        cur = name
        while True:
            m = _subvariant_re.match(cur)
            if not m:
                return cur
            cur = m.group(1)

    snames = sorted(by_scen.keys())
    collapsed: list[str] = []
    for i in range(len(snames)):
        s1 = snames[i]
        m1 = by_scen[s1]
        for j in range(i + 1, len(snames)):
            s2 = snames[j]
            # Do not flag parent vs explicit hypothesis/sensitivity/tier sub-variants (e.g., S1 == S1__H1 when w_H1=1.0)
            if _base_arm(s1) == _base_arm(s2):
                continue
            m2 = by_scen[s2]
            if len(m1) >= 3 and set(m1.keys()) == set(m2.keys()):
                all_same = all(
                    abs(m1[k] - m2[k]) <= 1e-7 * max(1.0, abs(m1[k]), abs(m2[k]))
                    for k in m1
                )
                if all_same:
                    collapsed.append(f"{s1} == {s2} ({len(m1)} identical endpoints)")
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
    ho_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in HOLDOUT_SPLIT_ALIASES]
    tr_rows = [r for r in rows if str(r.get("split") or "").strip().lower() in ("train", "fit", "calibration", "in_sample")]
    ro_rows = [
        r for r in rows
        if (
            str(r.get("split") or "").strip().lower() in ("rolling_origin", "rolling", "cv", "backtest")
            or str(r.get("split") or "").strip().lower().startswith(("rolling_", "ro_", "backtest_", "cv_"))
        )
    ]
    metrics["cal_splits"] = sorted(splits)
    metrics["n_train_rows"] = len(tr_rows)
    metrics["n_holdout_rows"] = len(ho_rows)
    if ro_rows:
        metrics["n_rolling_origin_rows"] = len(ro_rows)

    cal_doc: dict[str, Any] = {}
    if cal_p.is_file():
        try:
            cal_doc = json.loads(cal_p.read_text(encoding="utf-8"))
        except Exception:
            cal_doc = {}

    def _usable_row(r: dict[str, str]) -> bool:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        return obs is not None and mod is not None and math.isfinite(obs) and math.isfinite(mod)

    ho_usable = [r for r in ho_rows if _usable_row(r)]
    tr_usable = [r for r in tr_rows if _usable_row(r)]
    metrics["n_train_usable_rows"] = len(tr_usable)
    metrics["n_holdout_usable_rows"] = len(ho_usable)

    has_struct_ho = isinstance(cal_doc, dict) and isinstance(cal_doc.get("holdout"), dict) and bool(cal_doc.get("holdout"))
    if not ho_usable and not has_struct_ho:
        hard.append(
            "no usable numeric out-of-sample holdout rows found in calibration_fit.csv (split='holdout') "
            "or structured calibration.json['holdout']; fit on an explicit training slice and evaluate strictly out-of-sample holdout predictions"
        )
    if not tr_usable:
        hard.append("calibration_fit.csv has 0 usable numeric training rows (split='train')")

    # De-duplicate companion per-hypothesis & diagnostic streams (e.g. metric_h1, metric_h1_only,
    # metric_unconditioned_free_run, metric_filtered) whenever a primary base stream exists in the same split.
    _hyp_metric_re = re.compile(
        r"(?:__?h\d+(?:_only)?|__?hyp_?\d+(?:_only)?|__?unconditioned(?:__?free_run)?|__?free_run|__?filtered|__?only)$",
        re.I,
    )

    def _base_stream_name(m_name: str, all_mets: set[str]) -> str:
        cur = m_name
        while True:
            nxt = _hyp_metric_re.sub("", cur)
            if nxt == cur or not nxt:
                return cur
            if nxt in all_mets:
                return nxt
            cur = nxt

    def _primary_rows(rlist: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
        all_mets = {str(r.get("metric") or "").strip() for r in rlist}
        kept: list[dict[str, str]] = []
        skipped_mets: set[str] = set()
        for r in rlist:
            m_name = str(r.get("metric") or "").strip()
            base_m = _base_stream_name(m_name, all_mets)
            if base_m != m_name and base_m in all_mets:
                skipped_mets.add(m_name)
                continue
            kept.append(r)
        return (kept if kept else rlist), len(skipped_mets)

    tr_primary, n_tr_comp = _primary_rows(tr_rows)
    ho_primary, n_ho_comp = _primary_rows(ho_rows)
    ro_primary, _ = _primary_rows(ro_rows)
    if n_tr_comp or n_ho_comp:
        metrics["n_companion_hypothesis_streams_deduped"] = max(n_tr_comp, n_ho_comp)

    def _wape(rlist: list[dict[str, str]]) -> float | None:
        num = den = 0.0
        for r in rlist:
            obs = _to_float(r.get("observed"))
            mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
            if obs is not None and mod is not None and math.isfinite(obs) and math.isfinite(mod):
                num += abs(mod - obs)
                den += abs(obs)
        return (num / den) if den > 1e-12 else None

    ho_wape = _wape(ho_primary)
    tr_wape = _wape(tr_primary)
    ro_wape = _wape(ro_primary)
    if tr_wape is not None:
        metrics["train_wape"] = round(tr_wape, 4)
    if ho_wape is not None:
        metrics["holdout_wape"] = round(ho_wape, 4)
        if ho_wape > 0.50:
            warn.append(f"high holdout WAPE={ho_wape:.3f} (>0.50); check model structure, baseline scale, or era shifts")

    # Rolling-origin out-of-sample collapse audit: prevent retroactive in-sample era-switch fits
    # whose rolling forecasts crash toward zero or fail catastrophically out of sample!
    ro_usable = [r for r in ro_primary if _usable_row(r)]
    if len(ro_usable) >= 4:
        if ro_wape is not None:
            metrics["rolling_origin_wape"] = round(ro_wape, 4)
        nz_ro = [
            (_to_float(r.get("observed")), _to_float(r.get("modeled") if "modeled" in r else r.get("predicted")))
            for r in ro_usable
        ]
        nz_ro_pos = [(o, m) for o, m in nz_ro if o is not None and m is not None and o > 2.0]
        if len(nz_ro_pos) >= 3:
            n_zero_col = sum(1 for o, m in nz_ro_pos if m <= 0.10 * o)
            col_frac = n_zero_col / len(nz_ro_pos)
            metrics["rolling_origin_zero_collapse_frac"] = round(col_frac, 3)
            if col_frac >= 0.40:
                hard.append(
                    f"rolling-origin forecast collapse: {n_zero_col}/{len(nz_ro_pos)} ({100.0*col_frac:.0f}%) "
                    f"non-zero out-of-sample rolling forecasts collapsed to <=10% of observed (rolling WAPE={ro_wape if ro_wape is not None else -1:.3f}); "
                    f"replace retroactive era-switch overfitting with genuine endogenous dynamics"
                )
            elif col_frac >= 0.25:
                warn.append(
                    f"rolling-origin under-prediction collapse on {n_zero_col}/{len(nz_ro_pos)} non-zero fold points"
                )
        if ro_wape is not None and ro_wape > 0.75:
            hard.append(
                f"poor rolling-origin out-of-sample calibration: rolling WAPE={ro_wape:.3f} (>0.75 across {len(ro_usable)} rows); "
                f"model overfits in-sample shocks without out-of-sample predictive skill"
            )
        elif ro_wape is not None and ro_wape > 0.50:
            warn.append(f"elevated rolling-origin WAPE={ro_wape:.3f} (>0.50 across {len(ro_usable)} rows)")

    # In-sample calibration fidelity, amplitude-collapse & gated noise-sponge audit (primary streams)
    tr_by_stream: dict[str, list[tuple[float | None, float, float, float | None, float | None]]] = {}
    for r in tr_primary:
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
        # v3.5.1 Fix: Floor ci_low relative to stream scale AND check relative interval width so near-zero
        # elimination/stochastic intervals (e.g. [0.001, 35] around mean 20) do not blow up hi/lo ratios,
        # while genuine over-inflated noise sponges (e.g. [2, 500] around mean 20) still hard-fail.
        lo_floor = max(1e-6, 0.15 * abs(mean_o))
        hi_min_abs = 3.0 if abs(mean_o) >= 5.0 else 0.1
        pi_ratios = [
            hi / max(lo, lo_floor)
            for _, obs_i, _, lo, hi in ordered
            if lo is not None and hi is not None and hi > lo and hi > max(2.0 * abs(obs_i), hi_min_abs)
        ]
        rel_widths = [
            (hi - lo) / max(abs(obs_i), abs(mean_o), 1e-6)
            for _, obs_i, _, lo, hi in ordered
            if lo is not None and hi is not None and hi > lo
        ]
        med_pi_ratio = statistics.median(pi_ratios) if pi_ratios else None
        med_rel_width = statistics.median(rel_widths) if rel_widths else None
        is_substratum = "[" in sk and sk.endswith("]")
        med_obs = statistics.median(obs_vals)

        rec: dict[str, Any] = {
            "n": len(ordered),
            "train_wape": round(wape_tr, 3),
            "obs_cv": round(obs_cv, 3),
            "mod_cv": round(mod_cv, 3),
            "peak_ratio": round(peak_ratio, 3),
        }
        if med_pi_ratio is not None:
            rec["median_pi_ratio"] = round(med_pi_ratio, 2)
        if len(ordered) >= 6:
            res_tr = [m - o for o, m in zip(obs_vals, mod_vals)]
            r0, r1 = res_tr[:-1], res_tr[1:]
            sd0 = statistics.pstdev(r0)
            sd1 = statistics.pstdev(r1)
            if sd0 > 1e-12 and sd1 > 1e-12:
                m0, m1 = statistics.fmean(r0), statistics.fmean(r1)
                ac1 = sum((a - m0) * (b - m1) for a, b in zip(r0, r1)) / (len(r0) * sd0 * sd1)
                rec["lag1_resid_autocorr"] = round(ac1, 3)
                if abs(ac1) >= 0.80 and wape_tr > 0.25:
                    warn.append(
                        f"strong systematic residual autocorrelation on '{sk}' (lag-1 r={ac1:.2f}, train WAPE={wape_tr:.3f}); "
                        f"check for missing seasonality, trend drift, or unmodeled feedback"
                    )
        train_stream_summary[sk] = rec

        # v3.5.1 Fix: Hard-fail severe non-sporadic training misfit (>0.75) while keeping moderate
        # stochastic free-run misfit (0.45..0.75) or sporadic small-count sub-strata as actionable warnings.
        if wape_tr > 0.75 and len(ordered) >= 8 and obs_cv < 1.20:
            hard.append(
                f"poor in-sample training fit on '{sk}': train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods); "
                f"diagnose and fix model dynamics, observation scaling, or historical shocks before policy runs"
            )
        elif wape_tr > 0.45:
            warn.append(
                f"elevated in-sample training WAPE on '{sk}': train WAPE={wape_tr:.3f} (>0.45 across {len(ordered)} periods, obs_cv={obs_cv:.2f})"
            )
        if obs_cv > 0.40 and (mod_cv / max(obs_cv, 1e-9) < 0.25 or peak_ratio < 0.35):
            if is_substratum and med_obs <= 1.0:
                warn.append(
                    f"low-amplitude fit on sporadic zero-median sub-stratum '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f}, peak_ratio={peak_ratio:.2f}"
                )
            else:
                hard.append(
                    f"flat-line / amplitude-collapse fit on volatile training series '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f} (ratio={mod_cv/max(obs_cv,1e-9):.2f}), "
                    f"peak_ratio={peak_ratio:.2f} (max_mod={max_m:.4g} vs max_obs={max_o:.4g})"
                )
        if med_pi_ratio is not None and med_pi_ratio > 12.0 and (med_rel_width is None or med_rel_width > 4.0):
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
    if tr_wape is not None and tr_wape > 0.65:
        hard.append(
            f"poor pooled primary training fit: pooled train WAPE={tr_wape:.3f} (>0.65); "
            f"diagnose and fix core model dynamics or observation scaling before policy runs"
        )
    if train_stream_summary:
        metrics["train_stream_summary"] = train_stream_summary
        ac_vals = [abs(v["lag1_resid_autocorr"]) for v in train_stream_summary.values() if "lag1_resid_autocorr" in v]
        if ac_vals:
            metrics["train_max_abs_lag1_autocorr"] = round(max(ac_vals), 3)

    # Per-stream holdout bias & trend-reversal audit (primary streams)
    by_stream: dict[str, list[tuple[float | None, float, float]]] = {}
    for r in ho_primary:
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
    for r in ho_primary:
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
        if cal_doc.get("degenerate") is True:
            hard.append("calibration.json reports degenerate=True (zero posterior mass)")

        def _find_cal_metric(obj: Any, target_keys: tuple[str, ...]) -> tuple[bool, float | None]:
            if isinstance(obj, dict):
                for tk in target_keys:
                    if tk in obj:
                        raw = obj[tk]
                        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                            fv = float(raw)
                            return True, (fv if math.isfinite(fv) else fv)
                        fv = _to_float(raw)
                        return True, fv
                for k, v in obj.items():
                    if str(k).lower() in ("compute_telemetry", "pilot", "stages", "parameters"):
                        continue
                    if isinstance(v, dict):
                        found_k, val_k = _find_cal_metric(v, target_keys)
                        if found_k:
                            return True, val_k
            return False, None

        found_ess, ess_v = _find_cal_metric(cal_doc, ("ess", "posterior_ess", "effective_sample_size"))
        if not found_ess or ess_v is None or not math.isfinite(ess_v):
            hard.append("calibration.json missing finite posterior ESS ('ess')")
        else:
            metrics["posterior_ess"] = ess_v
            if ess_v < 200:
                hard.append(f"low posterior ESS={ess_v:.1f} (<200); increase sampling budget or improve proposal")

        found_rh, rh_v = _find_cal_metric(cal_doc, ("rhat_max", "r_hat_max", "rhat", "r_hat"))
        if found_rh:
            if rh_v is None or not math.isfinite(rh_v):
                hard.append(f"calibration.json reports non-finite R-hat ({rh_v})")
            else:
                metrics["posterior_rhat"] = rh_v
                if rh_v > 1.20:
                    hard.append(
                        f"non-converged posterior chains: R-hat={rh_v:.4f} (>1.20); fix sampler convergence or proposal geometry"
                    )
                elif rh_v > 1.05:
                    warn.append(f"elevated R-hat={rh_v:.4f} (>1.05); check chain convergence")

        found_pk, pk_v = _find_cal_metric(cal_doc, ("pareto_k", "pareto_k_max"))
        if found_pk and pk_v is not None and math.isfinite(pk_v):
            metrics["posterior_pareto_k"] = pk_v
            if pk_v > 1.0:
                hard.append(f"unreliable importance sampling tail: pareto_k={pk_v:.3f} (>1.0)")
            elif pk_v > 0.7:
                warn.append(f"elevated importance-sampling pareto_k={pk_v:.3f} (>0.7)")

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

        # Deep-Mode rolling-origin fold ESS & stacking-collapse audit
        est = cal_doc.get("ensemble_stacking")
        if isinstance(est, dict):
            w_map = est.get("weights") if isinstance(est.get("weights"), dict) else {}
            eff_n = _to_float(est.get("effective_n_models"))
            min_f_ess = _to_float(est.get("min_fold_ess_observed"))
            if min_f_ess is None:
                # Also scan nested rolling_origin / folds diagnostics for per-fold ESS values
                fold_ess_vals: list[float] = []

                def _collect_fold_ess(obj: Any, in_fold: bool = False) -> None:
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            kl = str(k).lower()
                            if in_fold and kl in ("ess", "min_ess", "fold_ess", "posterior_ess"):
                                fv = _to_float(v)
                                if fv is not None and math.isfinite(fv):
                                    fold_ess_vals.append(fv)
                            elif isinstance(v, (dict, list)):
                                _collect_fold_ess(v, in_fold or ("fold" in kl or "rolling" in kl))
                    elif isinstance(obj, list):
                        for item in obj:
                            _collect_fold_ess(item, in_fold)

                _collect_fold_ess(cal_doc)
                if fold_ess_vals:
                    min_f_ess = min(fold_ess_vals)

            metrics["ensemble_stacking_audit"] = {
                "n_models": len(w_map),
                "effective_n_models": eff_n,
                "min_fold_ess": round(min_f_ess, 2) if min_f_ess is not None else None,
                "stacking_reliability": est.get("stacking_reliability"),
            }
            if len(w_map) >= 2:
                if min_f_ess is not None and min_f_ess < 25.0 and eff_n is not None and eff_n <= 1.05:
                    hard.append(
                        f"degenerate rolling-origin stacking collapse: min fold ESS={min_f_ess:.1f} (<25) "
                        f"produced 1.0/0.0 weights (effective_n_models={eff_n:.2f}); fix fold proposals or pass "
                        f"fold_ess to bayesian_stacking_weights(..., min_fold_ess=50.0)"
                    )
                elif min_f_ess is not None and min_f_ess < 50.0:
                    warn.append(
                        f"low rolling-origin fold ESS={min_f_ess:.1f} (<50) in ensemble_stacking; "
                        f"verify stacking weights are not driven by degenerate fold posteriors"
                    )
                if est.get("stacking_collapse_warning"):
                    warn.append(str(est["stacking_collapse_warning"]))
                elif eff_n is not None and eff_n <= 1.05:
                    warn.append(
                        f"ensemble_stacking collapsed to single model (effective_n_models={eff_n:.2f}, weights={w_map}); "
                        f"confirm regularized & per-hypothesis policy sensitivity are prominently reported"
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

    # Flatten numeric posterior parameter dicts inside model_spec.yaml (skipping prior* subtrees!).
    # Preserve ALL entries per parameter name so multi-hypothesis specs (H1 & H2 sharing parameter names)
    # do not overwrite each other; pass if calibration.json matches any listed entry at highest priority.
    ms_vals: dict[str, list[tuple[int, float]]] = {}  # name -> [(priority: 2=explicit post_median, 1=generic, value)]

    def _record_ms(name: str, prio: int, val: float) -> None:
        if not math.isfinite(val):
            return
        ms_vals.setdefault(name, []).append((prio, val))

    def _walk_ms(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if kl.startswith("prior"):
                    continue
                if k in cal_params:
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        _record_ms(k, 1, float(v))
                    elif isinstance(v, dict):
                        for prio, vk in (
                            (2, "post_median"), (2, "posterior_median"),
                            (1, "median"), (1, "value"), (1, "point"),
                        ):
                            fv = _to_float(v.get(vk))
                            if fv is not None:
                                _record_ms(k, prio, fv)
                                break
                elif isinstance(v, (dict, list)):
                    _walk_ms(v)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    nm = str(item.get("name") or "")
                    if nm in cal_params:
                        for prio, vk in (
                            (2, "post_median"), (2, "posterior_median"),
                            (1, "median"), (1, "value"), (1, "point"),
                        ):
                            fv = _to_float(item.get(vk))
                            if fv is not None:
                                _record_ms(nm, prio, fv)
                                break
                    _walk_ms(item)

    _walk_ms(ms_doc)
    drifts: list[str] = []
    for pname, entries in ms_vals.items():
        cal_v = _to_float((cal_params.get(pname) or {}).get("post_median"))
        if cal_v is None or not math.isfinite(cal_v):
            continue
        max_prio = max(p for p, _ in entries)
        cands = [v for p, v in entries if p == max_prio]
        matched_any = any(
            abs(ms_v - cal_v) <= max(1e-4, 0.05 * max(abs(cal_v), abs(ms_v), 1e-9))
            for ms_v in cands
        )
        if not matched_any:
            closest = min(cands, key=lambda v: abs(v - cal_v))
            drifts.append(f"{pname}: model_spec={closest:.4g} vs calibration.json={cal_v:.4g}")
    metrics["cross_file_param_checked"] = len(ms_vals)
    if len(ms_vals) == 0:
        warn.append(
            f"0/{len(cal_params)} calibrated parameter(s) from calibration.json matched by name in model_spec.yaml"
        )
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

    # Holdout-honesty audit: if holdout_evaluations_log records >=2 looks during development,
    # prose must NOT claim the holdout was "untouched" or "strictly unseen".
    n_ho_looks = 0
    for lp in (app_dir / "model" / "holdout_evaluations_log.json", app_dir / "output" / "holdout_evaluations_log.json"):
        if lp.is_file():
            try:
                log_obj = json.loads(lp.read_text(encoding="utf-8"))
                if isinstance(log_obj, list):
                    n_ho_looks = max(n_ho_looks, len(log_obj))
                elif isinstance(log_obj, dict):
                    for k in ("evaluations", "entries", "looks", "history"):
                        if isinstance(log_obj.get(k), list):
                            n_ho_looks = max(n_ho_looks, len(log_obj[k]))
                    nl = _to_float(log_obj.get("n_looks") or log_obj.get("count"))
                    if nl is not None:
                        n_ho_looks = max(n_ho_looks, int(nl))
            except Exception:
                pass
    if n_ho_looks:
        metrics["holdout_eval_looks_logged"] = n_ho_looks
    if n_ho_looks >= 2:
        if re.search(
            r"(?<!not\s)(?<!longer\s)\b(?:strictly\s+)?(?:untouched|never\s+inspected|strictly\s+unseen)\s+(?:\S+\s+){0,3}holdout\b"
            r"|\bholdout\b(?:\s+(?!not\b|no\s+longer\b)\S+){0,4}\s+(?:remained\s+|stayed\s+|kept\s+|strictly\s+)?(?:untouched|unseen|never\s+inspected)\b",
            txt,
            re.I,
        ):
            hard.append(
                f"report.md describes the holdout as 'untouched/unseen' despite holdout_evaluations_log.json "
                f"recording {n_ho_looks} development evaluations; disclose development looks honestly"
            )

    # Commissioned deliverable completeness audit (decision_contract.yaml::required_deliverables + explicit omission phrases)
    dc_p = app_dir / "decision_contract.yaml"
    if dc_p.is_file():
        try:
            dc_doc = yaml.safe_load(dc_p.read_text(encoding="utf-8")) or {}
            req_dels = dc_doc.get("required_deliverables") if isinstance(dc_doc, dict) else None
            if isinstance(req_dels, list):
                missing_del_files: list[str] = []
                for item in req_dels:
                    if isinstance(item, dict) and isinstance(item.get("artifact"), str):
                        art = item["artifact"].strip()
                        if art and not (app_dir / art).is_file():
                            missing_del_files.append(f"{item.get('id', art)} ({art})")
                if missing_del_files:
                    hard.append(
                        f"decision_contract.yaml required_deliverables artifact(s) missing: {', '.join(missing_del_files[:5])}"
                    )
        except Exception:
            pass
    if re.search(r"\b(?:not\s+implemented|left\s+unimplemented|omitted\s+from\s+(?:the\s+)?(?:code|model|reproduce\.py))\b", txt, re.I):
        warn.append(
            "report.md notes a requested mechanism or deliverable was 'not implemented / omitted from code'; "
            "verify no commissioned sensitivity fork or surveillance window was silently dropped"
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
