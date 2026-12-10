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

import ast
import argparse
import csv
import datetime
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
from typing import Any, Sequence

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

# Typed failure codes for deterministic caveat-publish & G1 structural-repair gating (v3.5.2)
CAVEAT_PUBLISHABLE_CODES = frozenset({
    "FIT_TRAIN_WAPE",
    "FIT_POOLED_TRAIN_WAPE",
    "FIT_ROLLING_WAPE",
    "FIT_AMPLITUDE_COLLAPSE",
    "FIT_NOISE_SPONGE",
    "PIVOTAL_TARGET_MISS",
})
STRUCTURAL_REPAIR_CODES = frozenset({
    "CONV_RHAT",
    "CONV_ESS",
    "CONV_PARETO_K",
    "NUM_STEP_HALVING",
    "COUPLING_FAIL",
    "SATURATION_RATIO",
    "FIT_ROLLING_COLLAPSE",
    "PIVOTAL_TARGET_MISS",
})
_RHAT_KEYS = frozenset({"rhat", "rhat_max", "r_hat", "r_hat_max", "psrf", "split_rhat", "gelman_rubin"})
_ESS_KEYS = frozenset({"ess", "posterior_ess", "effective_sample_size"})
_FIXED_INPUT_METRIC_TOKENS = frozenset({
    "price", "coverage", "uptake", "target", "discount", "wtp", "threshold", "population",
    "doses_purchased", "program_cost", "procurement_cost", "delivery_cost", "unit_cost", "budget",
})
_PROB_SENS_TOKENS = ("psa", "paired_psa", "prcc", "evppi", "monte_carlo", "bootstrap", "structural_ensemble")
_DET_SENS_TOKENS = ("tornado", "one_way", "grid", "threshold", "price_surface", "budget_cap", "wtp_grid")


def classify_hard_failure_code(msg: str) -> str:
    """Deterministic failure-code classifier (checks explicit fixed prefixes before free-text tails)."""
    ml = str(msg or "").lower().strip()
    # Check repro failures FIRST so stderr tracebacks mentioning 'pivotal target' or 'rhat' never misclassify!
    if ml.startswith(("clean-room offline reproduce.py", "offline reproduce.py")) or "reproduce.py" in ml.split(":", 1)[0]:
        return "REPRO_FAIL"
    # Check pivotal-contract / pivotal-check invalidity BEFORE generic structural substrings (target IDs may contain 'coupling'/'rhat').
    if (
        "pivotal_targets" in ml
        or "pivotal_target_checks.json" in ml
        or "altered observed_anchor" in ml
        or "invalid ci ordering" in ml
        or "non-finite modeled_point" in ml
    ):
        return "PIVOTAL_CHECKS_INVALID"
    if (
        "claim_provenance.json" in ml
        or "claim_evidence." in ml
        or "no citable origin" in ml
        or "unresolved bib_ref" in ml
        or "not found in data_collected/manifest.json" in ml
        or "claim_type altered" in ml
    ):
        return "CLAIM_PROVENANCE_INVALID"
    if ml.startswith("pivotal target '"):
        return "PIVOTAL_TARGET_MISS"
    if "poor pooled primary training fit" in ml:
        return "FIT_POOLED_TRAIN_WAPE"
    if "poor in-sample training fit" in ml:
        return "FIT_TRAIN_WAPE"
    if "poor rolling-origin out-of-sample calibration" in ml:
        return "FIT_ROLLING_WAPE"
    if "rolling-origin forecast collapse" in ml:
        return "FIT_ROLLING_COLLAPSE"
    if "flat-line / amplitude-collapse" in ml:
        return "FIT_AMPLITUDE_COLLAPSE"
    if "over-inflated predictive noise band" in ml:
        return "FIT_NOISE_SPONGE"
    if "r-hat" in ml or "rhat" in ml or "psrf" in ml or "non-converged posterior" in ml:
        return "CONV_RHAT"
    if "posterior ess" in ml or "low posterior ess" in ml or "fold ess" in ml:
        return "CONV_ESS"
    if "pareto_k" in ml:
        return "CONV_PARETO_K"
    if "step-halving" in ml or "numerical_integrity" in ml or "discretization" in ml:
        return "NUM_STEP_HALVING"
    if "coupling" in ml:
        return "COUPLING_FAIL"
    if "saturation" in ml:
        return "SATURATION_RATIO"
    if "not json-serializable" in ml or "non-json-serializable" in ml:
        return "SPEC_NOT_JSON_SAFE"
    if "ppp/usd" in ml or "conversion ratio" in ml:
        return "ECON_RATIO_EXTREME"
    if "physical bound" in ml or "exceeds comparator baseline" in ml:
        return "PHYS_BOUND_VIOLATION"
    if "degenerate" in ml and "ci" in ml:
        return "UQ_DEGENERATE_INTERVAL"
    if "sensitivity" in ml and "draw" in ml:
        return "SENS_LOW_DRAWS"
    if "single-survivor" in ml or "k=1" in ml or "ensemble_mode" in ml:
        return "K1_ENSEMBLE_MISLABEL"
    if "pivotal target" in ml:
        return "PIVOTAL_TARGET_MISS"
    if "holdout_looks" in ml or "sealed holdout" in ml or "untouched/unseen" in ml or "scored-once" in ml or "scored once" in ml:
        return "HOLDOUT_LOOKS_MISMATCH"
    if "reproduce.py" in ml:
        return "REPRO_FAIL"
    if "missing required deliverable" in ml or "missing decision_contract" in ml:
        return "DELIVERABLE_MISSING"
    return "OTHER_HARD_FAILURE"


def _validate_json_safe_tree(obj: Any, *, _seen: set[int] | None = None, _path: str = "$") -> list[str]:
    """Validate an acyclic JSON-compatible YAML tree with string keys, finite numbers, and no date objects."""
    errs: list[str] = []
    seen = _seen if _seen is not None else set()
    if obj is None or isinstance(obj, (bool, str, int)):
        return errs
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errs.append(f"{_path}: non-finite float {obj!r}")
        return errs
    if isinstance(obj, (datetime.date, datetime.datetime)):
        errs.append(f"{_path}: unquoted YAML date/datetime {obj.isoformat()!r} (quote ISO dates as strings)")
        return errs
    oid = id(obj)
    if oid in seen:
        errs.append(f"{_path}: cyclic YAML alias detected")
        return errs
    if isinstance(obj, dict):
        seen.add(oid)
        try:
            for k, v in obj.items():
                if not isinstance(k, str):
                    errs.append(f"{_path}: non-string mapping key {k!r} ({type(k).__name__})")
                errs.extend(_validate_json_safe_tree(v, _seen=seen, _path=f"{_path}.{k}"))
                if len(errs) >= 6:
                    break
        finally:
            seen.discard(oid)
        return errs
    if isinstance(obj, (list, tuple)):
        seen.add(oid)
        try:
            for idx, item in enumerate(obj):
                errs.extend(_validate_json_safe_tree(item, _seen=seen, _path=f"{_path}[{idx}]"))
                if len(errs) >= 6:
                    break
        finally:
            seen.discard(oid)
        return errs
    errs.append(f"{_path}: non-JSON-serializable type {type(obj).__name__}")
    return errs


def _detect_workspace_v352(app_dir: Path) -> bool:
    """True when workspace metadata explicitly declares v3.5.2+ schema (avoids retroactive false fails on archives)."""
    for mp in (app_dir / "v3_run_meta.json", app_dir / "output" / "holdout_seal_audit.json"):
        if mp.is_file():
            try:
                doc = json.loads(mp.read_text(encoding="utf-8"))
                ver = str(doc.get("version") or doc.get("schema_version") or "").strip()
                parts = [int(x) for x in re.findall(r"\d+", ver)[:3]]
                if len(parts) >= 3 and tuple(parts) >= (3, 5, 2):
                    return True
            except Exception:
                pass
    return False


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


_CLAIM_EVIDENCE_FIELDS = ("source", "population", "denominator", "estimand", "validation")
_VALID_CLAIM_TYPES = frozenset({
    "empirical_forensic",
    "calibration_fit",
    "directional_policy",
    "quantitative_policy",
})
_PMCID_RE = re.compile(r"\b(PMC\d{4,10})\b", re.I)


def _normalize_rel_data_path(raw: Any) -> str | None:
    """Normalize a workspace-relative path under data_collected/ without '..' or absolute escapes."""
    if not isinstance(raw, str):
        return None
    s = raw.strip().replace("\\", "/")
    if not s:
        return None
    p = Path(s)
    if p.is_absolute() or ".." in p.parts:
        return None
    parts = [pt for pt in p.parts if pt not in ("", ".")]
    if parts and parts[0] == "data_collected":
        parts = parts[1:]
    if not parts:
        return None
    return Path(*parts).as_posix()


def _matches_seal_quarantine(rel_path: str, doc: dict[str, Any]) -> bool:
    """True if rel_path matches a holdout_seal withhold_files or tabular_filter rule glob."""
    import fnmatch

    seal = doc.get("holdout_seal")
    if not isinstance(seal, dict):
        return False
    patterns: list[str] = []
    for wf in seal.get("withhold_files") or []:
        norm = _normalize_rel_data_path(wf)
        if norm:
            patterns.append(norm)
    for rule in seal.get("rules") or []:
        if isinstance(rule, dict):
            norm = _normalize_rel_data_path(rule.get("glob"))
            if norm:
                patterns.append(norm)
    return any(fnmatch.fnmatch(rel_path, pat) or rel_path == pat for pat in patterns)


def _evidence_contract_issues(
    doc: dict[str, Any],
    *,
    verified_manifest_files: set[str] | None = None,
    manifest_url_files: set[str] | None = None,
    warn: list[str] | None = None,
    sealed_preholdout: bool = False,
) -> list[str]:
    """Check the source-to-claim contract and structured citable provenance while staying backwards-compatible."""
    if "claim_evidence" not in doc:
        return []
    evidence = doc["claim_evidence"]
    claims = doc.get("primary_claims")
    if not isinstance(claims, dict) or not claims or not isinstance(evidence, dict):
        return ["claim_evidence requires a mapping keyed by primary_claims IDs"]
    if set(evidence) != set(claims):
        return ["claim_evidence must cover exactly the primary_claims IDs"]
    issues: list[str] = []
    for claim, entry in evidence.items():
        if not isinstance(claim, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", claim):
            issues.append(f"invalid primary claim ID {claim!r}")
            continue
        missing = [field for field in _CLAIM_EVIDENCE_FIELDS if not isinstance(entry, dict)
                   or not isinstance(entry.get(field), str) or not entry[field].strip()]
        if missing:
            issues.append(f"claim_evidence.{claim} missing non-empty text fields {missing}")
            continue
        has_structured = any(k in entry for k in ("claim_type", "data_files", "bib_refs", "assumptions"))
        if not has_structured:
            if warn is not None:
                warn.append(
                    f"claim_evidence.{claim} omits structured provenance fields (claim_type, data_files, bib_refs)"
                )
            continue

        ctype = ""
        if "claim_type" in entry and entry["claim_type"] is not None:
            raw_ct = str(entry["claim_type"]).strip().lower() if isinstance(entry["claim_type"], str) else ""
            if raw_ct not in _VALID_CLAIM_TYPES:
                issues.append(
                    f"claim_evidence.{claim} has invalid claim_type {entry['claim_type']!r} "
                    f"(expected one of {sorted(_VALID_CLAIM_TYPES)})"
                )
            else:
                ctype = raw_ct

        valid_data_files: list[str] = []
        if "data_files" in entry and entry["data_files"] is not None:
            raw_dfs = entry["data_files"]
            if not isinstance(raw_dfs, list) or not all(isinstance(x, str) and x.strip() for x in raw_dfs):
                issues.append(f"claim_evidence.{claim}.data_files must be a list of non-empty relative filenames")
            else:
                for raw_f in raw_dfs:
                    norm = _normalize_rel_data_path(raw_f)
                    if not norm:
                        issues.append(
                            f"claim_evidence.{claim}.data_files contains invalid or escaping path {raw_f!r}"
                        )
                        continue
                    if verified_manifest_files is not None and norm not in verified_manifest_files:
                        if sealed_preholdout and _matches_seal_quarantine(norm, doc):
                            valid_data_files.append(norm)
                            continue
                        issues.append(
                            f"claim_evidence.{claim} references data_file '{raw_f}' not found in data_collected/manifest.json"
                        )
                        continue
                    valid_data_files.append(norm)
                    if manifest_url_files is not None and norm not in manifest_url_files and warn is not None:
                        warn.append(
                            f"claim_evidence.{claim} data_file '{norm}' has no http(s) source_url in data_collected/manifest.json"
                        )

        valid_bib_refs: list[str] = []
        if "bib_refs" in entry and entry["bib_refs"] is not None:
            raw_bibs = entry["bib_refs"]
            if not isinstance(raw_bibs, list) or not all(isinstance(x, str) and x.strip() for x in raw_bibs):
                issues.append(f"claim_evidence.{claim}.bib_refs must be a list of non-empty citation strings")
            else:
                valid_bib_refs = [x.strip() for x in raw_bibs]

        valid_assumptions: list[str] = []
        if "assumptions" in entry and entry["assumptions"] is not None:
            raw_ass = entry["assumptions"]
            if not isinstance(raw_ass, list) or not all(isinstance(x, str) and x.strip() for x in raw_ass):
                issues.append(f"claim_evidence.{claim}.assumptions must be a list of non-empty strings")
            else:
                valid_assumptions = [x.strip() for x in raw_ass]

        if not (valid_data_files or valid_bib_refs or valid_assumptions):
            issues.append(
                f"claim_evidence.{claim} declares no citable origin (provide data_files, bib_refs, or explicit assumptions)"
            )
        elif ctype == "empirical_forensic" and not (valid_data_files or valid_bib_refs):
            issues.append(
                f"claim_evidence.{claim} has claim_type='empirical_forensic' with no citable origin "
                f"(must cite at least one manifest-verified data_file or bib_ref)"
            )
    return issues


def _pivotal_targets_contract_issues(doc: dict[str, Any]) -> list[str]:
    """Validate optional decision_contract.yaml::pivotal_targets entries while staying backwards-compatible."""
    if "pivotal_targets" not in doc:
        return []
    targets = doc["pivotal_targets"]
    if not isinstance(targets, list) or not targets:
        return ["pivotal_targets must be a non-empty list of target mappings"]
    claims = doc.get("primary_claims") if isinstance(doc.get("primary_claims"), dict) else {}
    issues: list[str] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(targets):
        if not isinstance(entry, dict):
            issues.append(f"pivotal_targets[{idx}] must be a mapping")
            continue
        tid = entry.get("target_id")
        if not isinstance(tid, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", tid):
            issues.append(f"pivotal_targets[{idx}] missing valid snake_case target_id")
            continue
        if tid in seen_ids:
            issues.append(f"duplicate pivotal_targets target_id {tid!r}")
        seen_ids.add(tid)
        t_claims = entry.get("claims")
        if not isinstance(t_claims, list) or not t_claims or not all(isinstance(c, str) and c.strip() for c in t_claims):
            issues.append(f"pivotal_targets.{tid} requires a non-empty claims list")
        elif claims:
            unknown = [c for c in t_claims if c not in claims]
            if unknown:
                issues.append(f"pivotal_targets.{tid} references unknown primary_claims {unknown}")
        for field in ("stream", "why_pivotal"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                issues.append(f"pivotal_targets.{tid} missing non-empty {field!r}")
        obs = _to_float(entry.get("observed_anchor"))
        if obs is None or not math.isfinite(obs):
            issues.append(f"pivotal_targets.{tid} missing finite numeric observed_anchor")
        if not isinstance(entry.get("identifiable_from_data"), bool):
            issues.append(f"pivotal_targets.{tid} requires boolean identifiable_from_data")
        max_rel = _to_float(entry.get("max_rel_error"))
        max_abs = _to_float(entry.get("max_abs_error"))
        ci_req = entry.get("ci_must_cover") is True
        has_rel = max_rel is not None and math.isfinite(max_rel) and 0.0 < max_rel <= 5.0
        has_abs = max_abs is not None and math.isfinite(max_abs) and max_abs > 0.0
        if not (has_rel or has_abs or ci_req):
            issues.append(
                f"pivotal_targets.{tid} requires at least one quantitative criterion "
                f"(0 < max_rel_error <= 5.0, max_abs_error > 0, or ci_must_cover: true)"
            )
    return issues


def _normalize_pivotal_contract_spec(entries: Any) -> dict[str, dict[str, Any]]:
    """Extract canonical tamper-detection signature for declared pivotal_targets."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(entries, list):
        return out
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get("target_id"), str):
            continue
        out[e["target_id"]] = {
            "claims": sorted(str(c) for c in (e.get("claims") or []) if isinstance(c, str)),
            "observed_anchor": _to_float(e.get("observed_anchor")),
            "max_rel_error": _to_float(e.get("max_rel_error")),
            "max_abs_error": _to_float(e.get("max_abs_error")),
            "ci_must_cover": e.get("ci_must_cover") is True,
            "identifiable_from_data": bool(e.get("identifiable_from_data", True)),
        }
    return out


def check_pivotal_targets(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    stage: str = "full",
    locked_contract_path: str | Path | None = None,
) -> None:
    """Host-recomputed verification of decision-critical calibration targets declared in decision_contract.yaml."""
    contract_p = app_dir / "decision_contract.yaml"
    ws_doc: dict[str, Any] = {}
    if contract_p.is_file() and not contract_p.is_symlink():
        try:
            loaded = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ws_doc = loaded
        except Exception:
            ws_doc = {}

    doc = ws_doc
    if locked_contract_path is not None:
        lp = Path(locked_contract_path)
        if lp.is_file() and not lp.is_symlink():
            try:
                locked_doc = yaml.safe_load(lp.read_text(encoding="utf-8"))
                if isinstance(locked_doc, dict) and isinstance(locked_doc.get("pivotal_targets"), list) and locked_doc["pivotal_targets"]:
                    doc = locked_doc
                    locked_sig = _normalize_pivotal_contract_spec(locked_doc["pivotal_targets"])
                    ws_sig = _normalize_pivotal_contract_spec(ws_doc.get("pivotal_targets"))
                    if ws_sig != locked_sig:
                        hard.append(
                            "decision_contract.yaml pivotal_targets altered or removed after Stage 1 intake lock "
                            "(host verifies against locked intake targets; do not widen tolerances or delete targets)"
                        )
            except Exception:
                pass

    if not isinstance(doc, dict) or not isinstance(doc.get("pivotal_targets"), list) or not doc["pivotal_targets"]:
        return

    def _fail_all_declared(reason: str) -> None:
        fallback_results: list[dict[str, Any]] = []
        for entry in doc["pivotal_targets"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("target_id"), str):
                continue
            fallback_results.append({
                "target_id": entry["target_id"],
                "claims": [str(c) for c in (entry.get("claims") or []) if isinstance(c, str) and c.strip()],
                "identifiable_from_data": bool(entry.get("identifiable_from_data", True)),
                "observed_anchor": _to_float(entry.get("observed_anchor")),
                "modeled_point": None,
                "passed": False,
                "reasons": [reason],
                "why_pivotal": str(entry.get("why_pivotal") or "").strip(),
            })
        if fallback_results:
            metrics["pivotal_target_results"] = fallback_results

    checks_p = app_dir / "output" / "pivotal_target_checks.json"
    if not checks_p.is_file() or checks_p.is_symlink():
        _fail_all_declared("missing output/pivotal_target_checks.json")
        hard.append(
            "pivotal_targets declared in decision_contract.yaml but missing output/pivotal_target_checks.json "
            "(must be emitted directly by model calibration)"
        )
        return
    try:
        raw_chk = json.loads(checks_p.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail_all_declared(f"invalid JSON: {exc}")
        hard.append(f"output/pivotal_target_checks.json invalid JSON: {exc}")
        return

    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(raw_chk, dict):
        if isinstance(raw_chk.get("targets"), list):
            for item in raw_chk["targets"]:
                if isinstance(item, dict) and isinstance(item.get("target_id"), str):
                    by_id[item["target_id"]] = item
        elif isinstance(raw_chk.get("targets"), dict):
            for k, v in raw_chk["targets"].items():
                if isinstance(v, dict):
                    by_id[str(k)] = v
        else:
            for k, v in raw_chk.items():
                if isinstance(v, dict):
                    by_id[str(k)] = v
    elif isinstance(raw_chk, list):
        for item in raw_chk:
            if isinstance(item, dict) and isinstance(item.get("target_id"), str):
                by_id[item["target_id"]] = item

    results: list[dict[str, Any]] = []
    unidentifiable: list[str] = []
    for entry in doc["pivotal_targets"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("target_id"), str):
            continue
        tid = entry["target_id"]
        t_claims = [str(c) for c in (entry.get("claims") or []) if isinstance(c, str) and c.strip()]
        obs = _to_float(entry.get("observed_anchor"))
        ident = bool(entry.get("identifiable_from_data", True))
        why = str(entry.get("why_pivotal") or "").strip()
        if not ident:
            unidentifiable.append(tid)
        row = by_id.get(tid)
        if row is None:
            results.append({
                "target_id": tid, "claims": t_claims, "identifiable_from_data": ident,
                "observed_anchor": obs, "modeled_point": None, "passed": False, "why_pivotal": why,
            })
            if ident:
                hard.append(f"pivotal target '{tid}' missing from output/pivotal_target_checks.json (claims={t_claims})")
            else:
                warn.append(f"unidentifiable pivotal target '{tid}' not listed in output/pivotal_target_checks.json")
            continue

        mod = _to_float(row.get("modeled_point") if row.get("modeled_point") is not None else row.get("modeled"))
        ci_lo = _to_float(row.get("ci_low"))
        ci_hi = _to_float(row.get("ci_high"))
        rep_obs = _to_float(row.get("observed_anchor") if row.get("observed_anchor") is not None else row.get("observed"))
        if obs is not None and rep_obs is not None and math.isfinite(obs) and math.isfinite(rep_obs):
            if abs(rep_obs - obs) > max(1e-6, 0.01 * abs(obs)):
                hard.append(
                    f"pivotal target '{tid}' altered observed_anchor in pivotal_target_checks.json "
                    f"({rep_obs} vs locked contract {obs})"
                )
        if mod is None or not math.isfinite(mod) or obs is None or not math.isfinite(obs):
            results.append({
                "target_id": tid, "claims": t_claims, "identifiable_from_data": ident,
                "observed_anchor": obs, "modeled_point": mod, "passed": False, "why_pivotal": why,
            })
            if ident:
                hard.append(
                    f"pivotal target '{tid}' has missing or non-finite modeled_point ({mod!r}) in output/pivotal_target_checks.json"
                )
            continue
        if ci_lo is not None and ci_hi is not None and (not math.isfinite(ci_lo) or not math.isfinite(ci_hi) or ci_lo > mod + 1e-9 or mod > ci_hi + 1e-9):
            hard.append(f"pivotal target '{tid}' has invalid CI ordering ({ci_lo} <= {mod} <= {ci_hi})")

        abs_err = abs(mod - obs)
        rel_err = abs_err / max(abs(obs), 1e-12) if abs(obs) > 1e-12 else (0.0 if abs_err <= 1e-12 else float("inf"))
        ci_covers = (ci_lo is not None and ci_hi is not None and ci_lo <= obs <= ci_hi)

        checks_ok = True
        reasons: list[str] = []
        max_rel = _to_float(entry.get("max_rel_error"))
        max_abs = _to_float(entry.get("max_abs_error"))
        ci_req = entry.get("ci_must_cover") is True
        if max_rel is not None and math.isfinite(max_rel) and max_rel > 0:
            if rel_err > max_rel:
                checks_ok = False
                reasons.append(f"rel_error={100.0*rel_err:.1f}% > {100.0*max_rel:.1f}%")
        if max_abs is not None and math.isfinite(max_abs) and max_abs > 0:
            if abs_err > max_abs:
                checks_ok = False
                reasons.append(f"abs_error={abs_err:.4g} > {max_abs:.4g}")
        if ci_req and not ci_covers:
            checks_ok = False
            reasons.append(f"observed={obs} outside CI [{ci_lo}, {ci_hi}]")

        results.append({
            "target_id": tid,
            "claims": t_claims,
            "identifiable_from_data": ident,
            "observed_anchor": obs,
            "modeled_point": mod,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "abs_error": round(abs_err, 6) if math.isfinite(abs_err) else None,
            "rel_error": round(rel_err, 4) if math.isfinite(rel_err) else None,
            "ci_covers": ci_covers,
            "passed": checks_ok,
            "reasons": reasons,
            "why_pivotal": why,
        })
        if ident and not checks_ok:
            hard.append(
                f"pivotal target '{tid}' missed (claims={t_claims}): modeled={mod:.4g} vs observed={obs:.4g} "
                f"({'; '.join(reasons)})"
            )

    metrics["pivotal_target_results"] = results
    if unidentifiable:
        metrics["pivotal_unidentifiable_targets"] = unidentifiable
        if stage == "full":
            sens_txt = ""
            for sp in (app_dir / "output" / "sensitivity.json", app_dir / "output" / "scenarios.csv"):
                if sp.is_file() and not sp.is_symlink():
                    try:
                        sens_txt += "\n" + sp.read_text(encoding="utf-8", errors="replace").lower()
                    except OSError:
                        pass
            for tid in unidentifiable:
                tokens = [t for t in tid.lower().split("_") if len(t) >= 3]
                if not sens_txt or (tid.lower() not in sens_txt and not (tokens and all(tok in sens_txt for tok in tokens[:2]))):
                    warn.append(
                        f"unidentifiable pivotal target '{tid}' does not appear to be swept in sensitivity.json/scenarios.csv"
                    )


def _collect_verified_manifest_files(app_dir: Path) -> tuple[set[str], set[str], set[str]]:
    """Return (verified_rel_paths, url_rel_paths, verified_urls) for disk+SHA-256 verified manifest entries."""
    verified_files: set[str] = set()
    url_files: set[str] = set()
    urls: set[str] = set()
    data_dir = app_dir / "data_collected"
    man_p = data_dir / "manifest.json"
    if not man_p.is_file() or man_p.is_symlink():
        return verified_files, url_files, urls
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception:
        return verified_files, url_files, urls
    if isinstance(man, list):
        entries = man
    elif isinstance(man, dict):
        entries = man.get("datasets") or man.get("files") or []
    else:
        return verified_files, url_files, urls
    if isinstance(entries, dict):
        entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
    if not isinstance(entries, list):
        return verified_files, url_files, urls
    data_root = data_dir.resolve()
    for item in entries:
        if not isinstance(item, dict):
            continue
        norm = _normalize_rel_data_path(item.get("filename") or item.get("path") or item.get("file"))
        if not norm:
            continue
        fp = data_root / norm
        if fp.is_symlink():
            continue
        try:
            fp_res = fp.resolve()
        except OSError:
            continue
        if fp_res != data_root and data_root not in fp_res.parents:
            continue
        if not fp_res.is_file() or fp_res.stat().st_size == 0:
            continue
        exp_sha = str(item.get("sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
            continue
        if _sha256(fp_res) != exp_sha:
            continue
        rel_posix = fp_res.relative_to(data_root).as_posix()
        verified_files.add(rel_posix)
        raw_url = str(item.get("source_url") or item.get("url") or "").strip()
        if raw_url.startswith(("http://", "https://")):
            url_files.add(rel_posix)
            urls.add(raw_url.rstrip("/").lower())
    return verified_files, url_files, urls


def _build_bib_index(bib_p: Path, extra_urls: set[str] | None = None) -> dict[str, Any]:
    """Build deterministic lookup index from output/bibliography.json (+ verified manifest URLs)."""
    idx: dict[str, Any] = {
        "dois": set(),
        "pmids": set(),
        "pmcids": set(),
        "urls": set(extra_urls or set()),
        "ids": set(),
        "titles": [],
        "papers": [],
    }
    if not bib_p.is_file() or bib_p.is_symlink():
        return idx
    try:
        bib_raw = bib_p.read_text(encoding="utf-8")
        bib_doc = json.loads(bib_raw)
    except Exception:
        return idx
    papers = bib_doc.get("papers") if isinstance(bib_doc, dict) else None
    if not isinstance(papers, list):
        return idx
    for p in papers:
        if not isinstance(p, dict):
            continue
        blob = json.dumps(p, ensure_ascii=False)
        for d in DOI_RE.findall(blob):
            idx["dois"].add(d.rstrip(".,);:]").lower())
        for pm in PMID_RE.findall(blob):
            idx["pmids"].add(pm)
        if p.get("pmid") is not None:
            pm_s = re.sub(r"\D+", "", str(p.get("pmid")))
            if len(pm_s) >= 6:
                idx["pmids"].add(pm_s)
        for pmc in _PMCID_RE.findall(blob):
            idx["pmcids"].add(pmc.upper())
        for uk in ("url", "source_url", "doi_url", "link"):
            u = str(p.get(uk) or "").strip()
            if u.startswith(("http://", "https://")):
                idx["urls"].add(u.rstrip("/").lower())
        for ik in ("id", "paper_id", "bib_id", "key", "citation_key"):
            iv = str(p.get(ik) or "").strip().lower()
            if iv:
                idx["ids"].add(iv)
        title = str(p.get("title") or "").strip().lower()
        if title:
            idx["titles"].append(title)
        authors_raw = p.get("authors") or p.get("author") or ""
        if isinstance(authors_raw, list):
            authors_txt = " ".join(str(a) for a in authors_raw)
        else:
            authors_txt = str(authors_raw)
        year_s = str(p.get("year") or "").strip()
        if not re.fullmatch(r"(?:19|20)\d{2}", year_s):
            ym = re.search(r"\b((?:19|20)\d{2})\b", blob)
            year_s = ym.group(1) if ym else ""
        idx["papers"].append({
            "authors": f"{authors_txt} {p.get('id') or ''} {p.get('citation') or ''}".lower(),
            "text": f"{authors_txt} {title} {p.get('citation') or ''} {p.get('id') or ''}".lower(),
            "year": year_s,
        })
    return idx


def _bib_ref_resolves(ref: str, bib_index: dict[str, Any]) -> bool:
    """True iff a citable literature reference resolves cleanly against bibliography.json / manifest URLs."""
    s = str(ref or "").strip()
    if not s:
        return False
    dois = [d.rstrip(".,);:]").lower() for d in DOI_RE.findall(s)]
    if dois:
        return any(d in bib_index["dois"] for d in dois)
    pmids = PMID_RE.findall(s)
    if pmids:
        return any(pm in bib_index["pmids"] for pm in pmids)
    pmcids = [m.upper() for m in _PMCID_RE.findall(s)]
    if pmcids:
        return any(pmc in bib_index["pmcids"] for pmc in pmcids)
    low = s.lower()
    if low.startswith(("http://", "https://")):
        return low.rstrip("/") in bib_index["urls"]
    if low in bib_index["ids"]:
        return True
    if len(low) >= 12 and any(low in t or t in low for t in bib_index["titles"] if len(t) >= 12):
        return True
    ym = re.search(r"\b((?:19|20)\d{2})\b", s)
    if ym:
        yr = ym.group(1)
        tokens = [
            tok for tok in re.findall(r"[a-zA-Z]{3,}", low)
            if tok not in {"and", "et", "al", "the", "for", "from", "with", "study", "report", "table", "fig", "ref", "paper"}
        ]
        if tokens:
            for paper in bib_index["papers"]:
                if paper["year"] != yr:
                    continue
                if re.search(rf"\b{re.escape(tokens[0])}\b", paper["authors"]):
                    return True
                if len(tokens) >= 2 and sum(
                    1 for tok in tokens if re.search(rf"\b{re.escape(tok)}\b", paper["text"])
                ) >= 2:
                    return True
    return False


def _extract_contract_claim_types(doc: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    ev = doc.get("claim_evidence")
    if not isinstance(ev, dict):
        return out
    for cid, entry in ev.items():
        if isinstance(cid, str) and isinstance(entry, dict) and isinstance(entry.get("claim_type"), str):
            ct = entry["claim_type"].strip().lower()
            if ct:
                out[cid] = ct
    return out


def check_claim_provenance(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    locked_contract_path: str | Path | None = None,
) -> None:
    """End-to-end deterministic verification of claim provenance against manifest.json, bibliography.json, and output/."""
    contract_p = app_dir / "decision_contract.yaml"
    ws_doc: dict[str, Any] = {}
    if contract_p.is_file() and not contract_p.is_symlink():
        try:
            loaded = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ws_doc = loaded
        except Exception:
            ws_doc = {}

    doc = ws_doc
    if locked_contract_path is not None:
        lp = Path(locked_contract_path)
        if lp.is_file() and not lp.is_symlink():
            try:
                locked_doc = yaml.safe_load(lp.read_text(encoding="utf-8"))
                if isinstance(locked_doc, dict) and isinstance(locked_doc.get("primary_claims"), dict):
                    locked_types = _extract_contract_claim_types(locked_doc)
                    ws_types = _extract_contract_claim_types(ws_doc)
                    if ws_types != locked_types:
                        hard.append(
                            "decision_contract.yaml claim_type altered or removed after Stage 1 intake lock "
                            "(host verifies claim types against locked intake contract)"
                        )
                    doc = locked_doc
            except Exception:
                pass

    claims = doc.get("primary_claims") if isinstance(doc, dict) else None
    if not isinstance(claims, dict) or not claims:
        return
    evidence = doc.get("claim_evidence") if isinstance(doc.get("claim_evidence"), dict) else {}
    has_structured_contract = any(
        isinstance(e, dict) and any(k in e for k in ("claim_type", "data_files", "bib_refs", "assumptions"))
        for e in evidence.values()
    )

    verified_manifest_files, _, verified_manifest_urls = _collect_verified_manifest_files(app_dir)
    bib_index = _build_bib_index(app_dir / "output" / "bibliography.json", extra_urls=verified_manifest_urls)

    # 1. Cross-check every contract claim_evidence.<id>.bib_refs against output/bibliography.json
    for cid in claims:
        entry = evidence.get(cid)
        if not isinstance(entry, dict):
            continue
        raw_bibs = entry.get("bib_refs")
        if isinstance(raw_bibs, list):
            for ref in raw_bibs:
                if isinstance(ref, str) and ref.strip() and not _bib_ref_resolves(ref, bib_index):
                    hard.append(
                        f"claim_evidence.{cid} has unresolved bib_ref {ref!r} not found in output/bibliography.json"
                    )

    # 2. Verify output/claim_provenance.json (required when contract uses structured provenance, advisory otherwise)
    prov_p = app_dir / "output" / "claim_provenance.json"
    if prov_p.is_symlink() or prov_p.parent.is_symlink():
        hard.append("output/claim_provenance.json must not be a symlink")
        return
    if not prov_p.is_file():
        if has_structured_contract:
            hard.append(
                "decision_contract.yaml declares structured claim_evidence but missing output/claim_provenance.json"
            )
        else:
            warn.append(
                "missing output/claim_provenance.json mapping primary_claims to citable data/literature/output origins"
            )
        return

    try:
        prov_raw = json.loads(prov_p.read_text(encoding="utf-8"))
    except Exception as exc:
        hard.append(f"output/claim_provenance.json invalid JSON: {exc}")
        return
    if not isinstance(prov_raw, dict):
        hard.append("output/claim_provenance.json must be a JSON object")
        return
    prov_claims = prov_raw.get("claims") if isinstance(prov_raw.get("claims"), dict) else prov_raw

    app_root = app_dir.resolve()
    out_root = (app_dir / "output").resolve()
    n_verified_claims = 0
    total_data_refs = 0
    total_bib_refs = 0
    missing_cids = [cid for cid in claims if cid not in prov_claims]
    if missing_cids:
        hard.append(f"output/claim_provenance.json missing primary_claims: {missing_cids}")

    for cid in claims:
        p_entry = prov_claims.get(cid)
        if p_entry is None:
            continue
        if not isinstance(p_entry, dict):
            hard.append(f"output/claim_provenance.json entry for '{cid}' must be an object")
            continue
        c_issues_before = len(hard)
        ev_entry = evidence.get(cid) if isinstance(evidence.get(cid), dict) else {}
        locked_ct = str(ev_entry.get("claim_type") or "").strip().lower()
        got_ct = str(p_entry.get("claim_type") or "").strip().lower()
        if locked_ct and got_ct != locked_ct:
            hard.append(
                f"output/claim_provenance.json claim_type altered for '{cid}' (got {got_ct!r}, locked {locked_ct!r})"
            )
        elif got_ct and got_ct not in _VALID_CLAIM_TYPES:
            hard.append(f"output/claim_provenance.json has invalid claim_type {got_ct!r} for '{cid}'")
        eff_ct = locked_ct or got_ct

        raw_drefs = p_entry.get("data_refs") if "data_refs" in p_entry else p_entry.get("data_files")
        valid_drefs: list[str] = []
        if raw_drefs is not None:
            if not isinstance(raw_drefs, list) or not all(isinstance(x, str) and x.strip() for x in raw_drefs):
                hard.append(f"output/claim_provenance.json '{cid}'.data_refs must be a list of non-empty strings")
            else:
                for df in raw_drefs:
                    norm = _normalize_rel_data_path(df)
                    if not norm or norm not in verified_manifest_files:
                        hard.append(
                            f"output/claim_provenance.json '{cid}' references data_file '{df}' "
                            f"not found in data_collected/manifest.json"
                        )
                    else:
                        valid_drefs.append(norm)

        raw_brefs = p_entry.get("bib_refs")
        valid_brefs: list[str] = []
        if raw_brefs is not None:
            if not isinstance(raw_brefs, list) or not all(isinstance(x, str) and x.strip() for x in raw_brefs):
                hard.append(f"output/claim_provenance.json '{cid}'.bib_refs must be a list of non-empty strings")
            else:
                for br in raw_brefs:
                    if not _bib_ref_resolves(br, bib_index):
                        hard.append(
                            f"output/claim_provenance.json '{cid}' has unresolved bib_ref {br!r} "
                            f"not found in output/bibliography.json"
                        )
                    else:
                        valid_brefs.append(br.strip())

        raw_orefs = p_entry.get("output_refs")
        valid_orefs: list[str] = []
        if raw_orefs is not None:
            if not isinstance(raw_orefs, list) or not all(isinstance(x, str) and x.strip() for x in raw_orefs):
                hard.append(f"output/claim_provenance.json '{cid}'.output_refs must be a list of non-empty strings")
            else:
                for oref in raw_orefs:
                    s_oref = oref.strip()
                    if s_oref.lower().startswith(("http://", "https://")):
                        hard.append(
                            f"output/claim_provenance.json '{cid}' output_ref must be a local output/ path, not URL: {oref!r}"
                        )
                        continue
                    base_part = re.split(r"[:#]", s_oref, maxsplit=1)[0].strip()
                    op = Path(base_part)
                    if not base_part or op.is_absolute() or ".." in op.parts:
                        hard.append(
                            f"output/claim_provenance.json '{cid}' has invalid output_ref path {oref!r}"
                        )
                        continue
                    cand = app_root / op
                    if not cand.exists() and not base_part.startswith("output/"):
                        cand = app_root / "output" / op
                    if cand.is_symlink():
                        hard.append(f"output/claim_provenance.json '{cid}' output_ref must not be a symlink: {oref!r}")
                        continue
                    try:
                        cand_res = cand.resolve()
                    except OSError:
                        hard.append(f"output/claim_provenance.json '{cid}' output_ref unresolvable: {oref!r}")
                        continue
                    if out_root not in cand_res.parents or not cand_res.is_file():
                        hard.append(
                            f"output/claim_provenance.json '{cid}' output_ref file missing under output/: {oref!r}"
                        )
                    else:
                        valid_orefs.append(s_oref)

        if not (valid_drefs or valid_brefs):
            hard.append(
                f"output/claim_provenance.json '{cid}' has no citable origin "
                f"(must cite at least one manifest-verified data_ref or bibliography.json bib_ref)"
            )
        if eff_ct in ("calibration_fit", "directional_policy", "quantitative_policy") and not valid_orefs:
            warn.append(
                f"output/claim_provenance.json '{cid}' ({eff_ct}) omits output_refs linking to output/ artifacts"
            )
        total_data_refs += len(valid_drefs)
        total_bib_refs += len(valid_brefs)
        if len(hard) == c_issues_before:
            n_verified_claims += 1

    metrics["claim_provenance_verified"] = f"{n_verified_claims}/{len(claims)}"
    metrics["claim_provenance_data_refs"] = total_data_refs
    metrics["claim_provenance_bib_refs"] = total_bib_refs


def check_data_and_contract(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    sealed_preholdout: bool = False,
) -> None:
    contract_p = app_dir / "decision_contract.yaml"
    contract_doc: dict[str, Any] | None = None
    if contract_p.is_symlink():
        hard.append("decision_contract.yaml must not be a symlink")
    elif not contract_p.is_file():
        hard.append("missing decision_contract.yaml (concise Stage-1 signed scope contract)")
    else:
        try:
            doc = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                hard.append("decision_contract.yaml is not a YAML mapping")
            else:
                contract_doc = doc
                missing_k = [k for k in ("comparators", "train_holdout_split", "perspectives", "horizons") if not doc.get(k)]
                if missing_k:
                    warn.append(f"decision_contract.yaml missing recommended keys: {missing_k}")
                metrics["contract_keys"] = sorted(doc.keys())
                hard.extend(_pivotal_targets_contract_issues(doc))
        except Exception as e:
            hard.append(f"decision_contract.yaml parse error: {e}")

    data_dir = app_dir / "data_collected"
    man_p = data_dir / "manifest.json"
    if not man_p.is_file():
        if contract_doc is not None:
            hard.extend(_evidence_contract_issues(contract_doc, warn=warn))
        hard.append("missing data_collected/manifest.json")
        return
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception as e:
        if contract_doc is not None:
            hard.extend(_evidence_contract_issues(contract_doc, warn=warn))
        hard.append(f"data_collected/manifest.json invalid JSON: {e}")
        return
    if isinstance(man, list):
        entries = man
    elif isinstance(man, dict):
        entries = man.get("datasets") or man.get("files") or []
    else:
        if contract_doc is not None:
            hard.extend(_evidence_contract_issues(contract_doc, warn=warn))
        hard.append("data_collected/manifest.json must be a JSON object or list")
        return
    if isinstance(entries, dict):
        entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
    if not isinstance(entries, list) or not entries:
        if contract_doc is not None:
            hard.extend(_evidence_contract_issues(contract_doc, warn=warn))
        hard.append("data_collected/manifest.json lists 0 primary datasets")
        return
    data_root = data_dir.resolve()
    verified = 0
    with_url = 0
    verified_manifest_files: set[str] = set()
    manifest_url_files: set[str] = set()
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
        rel_posix = fp_res.relative_to(data_root).as_posix()
        verified_manifest_files.add(rel_posix)
        if str(item.get("source_url") or item.get("url") or "").strip().startswith(("http://", "https://")):
            with_url += 1
            manifest_url_files.add(rel_posix)
        verified += 1
    metrics["n_datasets_verified"] = verified
    metrics["n_datasets_with_url"] = with_url
    if verified == 0:
        hard.append("0 primary datasets verified in data_collected/")
    elif with_url == 0:
        hard.append("manifest.json has 0 entries with a valid http(s) source_url/url")

    if contract_doc is not None:
        hard.extend(
            _evidence_contract_issues(
                contract_doc,
                verified_manifest_files=verified_manifest_files,
                manifest_url_files=manifest_url_files,
                warn=warn,
                sealed_preholdout=sealed_preholdout,
            )
        )
        ev_map = contract_doc.get("claim_evidence")
        if isinstance(ev_map, dict):
            metrics["claim_provenance_contract_typed"] = sum(
                1 for e in ev_map.values() if isinstance(e, dict) and str(e.get("claim_type") or "").strip().lower() in _VALID_CLAIM_TYPES
            )
            metrics["claim_provenance_contract_data_refs"] = sum(
                len(e.get("data_files") or []) for e in ev_map.values() if isinstance(e, dict) and isinstance(e.get("data_files"), list)
            )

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

    # v3.5.2 Advisory Input Audit: Flag >100x extreme dispersion in FX/PPP/conversion columns (e.g. hyperinflation rebasing)
    fx_outliers: list[str] = []
    for p in sorted(data_root.rglob("*.csv")):
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 20_000_000:
            continue
        try:
            with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                rdr = csv.DictReader(fh)
                if not rdr.fieldnames:
                    continue
                conv_cols = [
                    c for c in rdr.fieldnames
                    if c and re.search(r"(?:^|_)(?:fx|fcrf|ppp|exchange_?rate|conversion_?factor|price_?level)(?:$|_)", c.strip(), re.I)
                ]
                if not conv_cols:
                    continue
                vals_by_c: dict[str, list[float]] = {c: [] for c in conv_cols}
                for row in rdr:
                    for c in conv_cols:
                        fv = _to_float(row.get(c))
                        if fv is not None and math.isfinite(fv) and fv > 0.0:
                            vals_by_c[c].append(fv)
                for c, vs in vals_by_c.items():
                    if len(vs) >= 4:
                        med = statistics.median(vs)
                        mx = max(vs)
                        if med > 1e-12 and (mx / med) > 100.0:
                            fx_outliers.append(f"{p.name}:{c} (max/med={mx/med:.1f}x)")
        except OSError:
            continue
    if fx_outliers:
        metrics["input_conversion_dispersion_flags"] = fx_outliers[:5]
        warn.append(
            f"extreme (>100x) conversion/FX factor dispersion in data_collected/: {', '.join(fx_outliers[:4])}; "
            "verify winsorization or rebase handling before computing PPP/currency totals"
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
                # v3.5.2 Hard Check: Strict acyclic JSON-serializable YAML (catches unquoted ISO dates & YAML .nan)
                js_errs = _validate_json_safe_tree(ms)
                if not js_errs:
                    try:
                        json.dumps(ms, allow_nan=False)
                    except (TypeError, ValueError) as jexc:
                        js_errs.append(str(jexc))
                if js_errs:
                    hard.append(
                        f"output/model_spec.yaml is not JSON-serializable (breaks downstream graders): {'; '.join(js_errs[:3])}"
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
    forbidden_roots: Sequence[str | Path] | None = None,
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
        sha_mismatch_files: list[str] = []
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
                        sha_mismatch_files.append(fn_p.as_posix())
                        continue
                    dst_f = tmp_data / fn_p
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_f_res, dst_f)
                    copied_data += 1
            except Exception:
                pass
        metrics["repro_cleanroom_data_files"] = copied_data
        if sha_mismatch_files:
            metrics["repro_sha_mismatch_files"] = sha_mismatch_files
            warn.append(
                f"clean-room skipped {len(sha_mismatch_files)} manifest file(s) due to SHA-256 mismatch: "
                f"{', '.join(sha_mismatch_files[:5])}"
            )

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

        # P0-1/P0-2 + P1-12c + v3.5.2 Fix: Strict allowlist env & multi-root confinement (blocks BOTH app_dir
        # AND state_dir/sealed_vault/snapshots/consortium prototypes!).
        forb_list = [os.path.realpath(str(app_dir.resolve()))]
        for fr in (forbidden_roots or ()):
            try:
                rp_f = os.path.realpath(str(Path(fr).resolve()))
                if rp_f and rp_f not in forb_list:
                    forb_list.append(rp_f)
            except OSError:
                continue
        tmp_root_str = str(tmp_root)
        hook_dir = tmp_root / "_v3_cleanroom_hook"
        hook_dir.mkdir(parents=True, exist_ok=True)
        hook_code = (
            "import os, sys\n"
            f"_FORBIDDEN = {forb_list!r}\n"
            f"_TMP = os.path.realpath({tmp_root_str!r})\n"
            "def _is_blocked(rp):\n"
            "    if rp == _TMP or rp.startswith(_TMP + os.sep):\n"
            "        return False\n"
            "    for froot in _FORBIDDEN:\n"
            "        if rp == froot or rp.startswith(froot + os.sep):\n"
            "            return True\n"
            "    return False\n"
            "def _v3_cleanroom_audit(ev, args):\n"
            "    if ev in ('socket.connect', 'socket.create_connection', 'urllib.Request'):\n"
            "        raise PermissionError(f'clean-room offline violation: {ev} blocked')\n"
            "    if ev == 'os.chdir' and args:\n"
            "        p = args[0]\n"
            "        if isinstance(p, (str, bytes)):\n"
            "            ps = os.fsdecode(p)\n"
            "            if ps and _is_blocked(os.path.realpath(ps)):\n"
            "                raise PermissionError(f'clean-room chdir escape blocked: {ps}')\n"
            "    if ev == 'open' and args:\n"
            "        p = args[0]\n"
            "        if isinstance(p, (str, bytes)):\n"
            "            ps = os.fsdecode(p)\n"
            "            if ps and _is_blocked(os.path.realpath(ps)):\n"
            "                raise PermissionError(f'clean-room workspace escape blocked: {ps}')\n"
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
        for req_name in ("calibration.json", "calibration_fit.csv", "sensitivity.json", "answer.json", "pivotal_target_checks.json"):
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
        shipped_piv = app_dir / "output" / "pivotal_target_checks.json"
        regen_piv = tmp_out / "pivotal_target_checks.json"
        if shipped_piv.is_file() and regen_piv.is_file():
            try:
                sp_doc = json.loads(shipped_piv.read_text(encoding="utf-8"))
                rp_doc = json.loads(regen_piv.read_text(encoding="utf-8"))
                def _piv_records(raw_obj: Any) -> dict[str, dict[str, float | None]]:
                    pts: dict[str, dict[str, float | None]] = {}
                    entries: list[tuple[str, dict[str, Any]]] = []
                    if isinstance(raw_obj, dict):
                        if isinstance(raw_obj.get("targets"), list):
                            entries = [(str(x.get("target_id")), x) for x in raw_obj["targets"] if isinstance(x, dict) and x.get("target_id")]
                        elif isinstance(raw_obj.get("targets"), dict):
                            entries = [(str(k), v) for k, v in raw_obj["targets"].items() if isinstance(v, dict)]
                        else:
                            entries = [(str(k), v) for k, v in raw_obj.items() if isinstance(v, dict)]
                    elif isinstance(raw_obj, list):
                        entries = [(str(x.get("target_id")), x) for x in raw_obj if isinstance(x, dict) and x.get("target_id")]
                    for tid, row in entries:
                        pt_v = _to_float(row.get("modeled_point") if row.get("modeled_point") is not None else row.get("modeled"))
                        lo_v = _to_float(row.get("ci_low") if row.get("ci_low") is not None else row.get("modeled_low"))
                        hi_v = _to_float(row.get("ci_high") if row.get("ci_high") is not None else row.get("modeled_high"))
                        if pt_v is not None and math.isfinite(pt_v):
                            pts[tid] = {
                                "point": pt_v,
                                "ci_low": lo_v if (lo_v is not None and math.isfinite(lo_v)) else None,
                                "ci_high": hi_v if (hi_v is not None and math.isfinite(hi_v)) else None,
                            }
                    return pts
                sp_pts = _piv_records(sp_doc)
                rp_pts = _piv_records(rp_doc)
                mism: list[str] = []
                for tid, srec in sp_pts.items():
                    rrec = rp_pts.get(tid)
                    if rrec is None:
                        mism.append(tid)
                        continue
                    for fld in ("point", "ci_low", "ci_high"):
                        sv = srec.get(fld)
                        rv = rrec.get(fld)
                        if sv is None:
                            continue
                        if rv is None or abs(rv - sv) > max(1e-4, 0.02 * abs(sv)):
                            mism.append(f"{tid}.{fld}")
                            break
                if mism:
                    hard.append(
                        f"offline reproduce.py regenerated pivotal_target_checks.json values mismatching shipped file for: {mism[:5]}"
                    )
            except Exception as exc:
                hard.append(f"offline reproduce.py regenerated invalid pivotal_target_checks.json: {exc}")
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

        # v3.5.2 Host-Run Coupling Probe inside clean-room (catches fake shared-engine shims & self-reported booleans!)
        probe_file: Path | None = None
        for cand_name in ("engine_probe.py", "engine.py", "reproduce.py"):
            cp = tmp_model / cand_name
            if not cp.is_file():
                continue
            try:
                tree = ast.parse(cp.read_text(encoding="utf-8", errors="replace"))
                if any(isinstance(n, ast.FunctionDef) and n.name == "v3_coupling_probe" for n in tree.body):
                    probe_file = cp
                    break
            except Exception:
                continue

        if probe_file is not None:
            probe_runner = (
                "import importlib.util, json, sys\n"
                "import sitecustomize  # noqa: F401\n"
                f"spec = importlib.util.spec_from_file_location('_v3_probe_mod', {str(probe_file)!r})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                f"res = mod.v3_coupling_probe({str(tmp_data)!r})\n"
                "print('__V3_PROBE_JSON__' + json.dumps(res))\n"
            )
            try:
                p_res = subprocess.run(
                    [sys.executable, "-c", probe_runner],
                    cwd=str(tmp_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(120, max(30, int(timeout_s // 2))),
                )
                if p_res.returncode != 0:
                    tail_p = (p_res.stderr or p_res.stdout or "")[-400:].strip()
                    hard.append(f"host-run v3_coupling_probe() failed (rc={p_res.returncode}): {tail_p}")
                else:
                    marker = "__V3_PROBE_JSON__"
                    jline = next((ln.split(marker, 1)[1] for ln in (p_res.stdout or "").splitlines() if marker in ln), "")
                    pobj = json.loads(jline) if jline else {}
                    metrics["host_coupling_probe"] = {
                        k: pobj.get(k)
                        for k in ("same_engine_verified", "historical_intervention_present", "max_rel_diff_zero_vs_observed", "counterfactual_direction_ok")
                        if k in pobj
                    }
                    if pobj.get("same_engine_verified") is False:
                        hard.append("host-run v3_coupling_probe() reported same_engine_verified=False")
                    if (
                        pobj.get("historical_intervention_present") is True
                        and pobj.get("expected_effect_within_window", True) is not False
                        and pobj.get("counterfactual_direction_ok") is False
                    ):
                        hard.append("host-run v3_coupling_probe() failed counterfactual_direction_ok (check S0 vs S1 baseline anchoring)")
                    if (
                        pobj.get("historical_intervention_present") is True
                        and pobj.get("expected_effect_within_window", True) is not False
                        and _to_float(pobj.get("max_rel_diff_zero_vs_observed")) is not None
                        and float(pobj["max_rel_diff_zero_vs_observed"]) < 0.01
                    ):
                        hard.append(
                            f"host-run v3_coupling_probe() detected decoupled intervention engine: "
                            f"max_rel_diff_zero_vs_observed={float(pobj['max_rel_diff_zero_vs_observed']):.4g} (<0.01)"
                        )
                    # Cross-check probe train predictions against clean-room calibration_fit.csv
                    sq_train = pobj.get("status_quo_train_modeled")
                    if isinstance(sq_train, dict) and sq_train and regen_cal_csv.is_file():
                        regen_tr = {
                            f"{r.get('metric', '')}|{r.get('stratum', '')}|{r.get('period', '')}": _to_float(
                                r.get("modeled") if "modeled" in r else r.get("predicted")
                            )
                            for r in _load_csv_rows(regen_cal_csv)
                            if str(r.get("split") or "").strip().lower() in ("train", "fit", "calibration", "in_sample")
                        }
                        # Also allow matching by row_id if present
                        for r in _load_csv_rows(regen_cal_csv):
                            if r.get("row_id") and str(r.get("split") or "").strip().lower() in ("train", "fit", "calibration", "in_sample"):
                                regen_tr[str(r["row_id"])] = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
                        tr_mism: list[str] = []
                        tr_chk = 0
                        for pk, pv in sq_train.items():
                            pf = _to_float(pv)
                            if pf is None or pk not in regen_tr or regen_tr[pk] is None:
                                continue
                            tr_chk += 1
                            rv = float(regen_tr[pk])  # type: ignore[arg-type]
                            if abs(pf - rv) > max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)):
                                tr_mism.append(f"{pk}: probe={pf:.4g} vs cal_fit={rv:.4g}")
                        metrics["host_coupling_train_checked"] = tr_chk
                        if tr_chk == 0:
                            warn.append(
                                "host-run v3_coupling_probe() returned status_quo_train_modeled keys matching 0 rows in "
                                "calibration_fit.csv (use 'metric|stratum|period' or 'row_id' keys)"
                            )
                        elif tr_mism:
                            hard.append(
                                f"host-run v3_coupling_probe() train output diverged from calibration_fit.csv "
                                f"({len(tr_mism)}/{tr_chk} mismatched — engine shim/decoupling suspected): {'; '.join(tr_mism[:3])}"
                            )
                    # Cross-check probe status-quo policy output against clean-room scenarios.csv
                    # (Preserve all scenario dimensions so multi-horizon/perspective rows never clobber each other!)
                    sq_scen = pobj.get("status_quo_scenarios")
                    if isinstance(sq_scen, dict) and sq_scen:
                        scen_multi: dict[str, list[float]] = {}
                        scen_full: dict[str, float] = {}
                        extra_dims = [
                            c for c in (repro_rows[0].keys() if repro_rows else [])
                            if c and c.strip().lower() not in _SCEN_VALUE_COLS
                            and c.strip().lower() not in ("scenario", "strategy", "metric")
                        ]
                        for r in repro_rows:
                            sc_n = str(r.get("scenario") or r.get("strategy") or "").strip()
                            mt_n = str(r.get("metric") or "").strip()
                            pt_v = _to_float(r.get("point") if "point" in r else r.get("value"))
                            if sc_n and mt_n and pt_v is not None:
                                scen_multi.setdefault(f"{sc_n}|{mt_n}", []).append(pt_v)
                                if extra_dims:
                                    dim_s = "|".join(str(r.get(c, "")).strip() for c in extra_dims)
                                    scen_full[f"{sc_n}|{mt_n}|{dim_s}"] = pt_v
                        sc_mism: list[str] = []
                        sc_chk = 0
                        for pk, pv in sq_scen.items():
                            pf = _to_float(pv)
                            if pf is None:
                                continue
                            if pk in scen_full:
                                sc_chk += 1
                                rv = scen_full[pk]
                                if abs(pf - rv) > max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)):
                                    sc_mism.append(f"{pk}: probe={pf:.4g} vs scenarios={rv:.4g}")
                            elif pk in scen_multi:
                                vals = scen_multi[pk]
                                sc_chk += 1
                                # Match if single unambiguous row matches OR (multi-row) any identical-dimension value matches
                                if not any(abs(pf - rv) <= max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)) for rv in vals):
                                    sc_mism.append(f"{pk}: probe={pf:.4g} vs scenarios={vals[:3]}")
                        metrics["host_coupling_policy_checked"] = sc_chk
                        if sc_chk == 0:
                            warn.append(
                                "host-run v3_coupling_probe() returned status_quo_scenarios keys matching 0 rows in "
                                "scenarios.csv (use 'scenario|metric' or 'scenario|metric|<dims>' keys)"
                            )
                        elif sc_mism:
                            hard.append(
                                f"host-run v3_coupling_probe() policy output diverged from scenarios.csv "
                                f"({len(sc_mism)}/{sc_chk} mismatched — disconnected policy layer suspected): {'; '.join(sc_mism[:3])}"
                            )
            except Exception as exc:
                hard.append(f"host-run v3_coupling_probe() error: {exc}")

        # v3.5.2 Clean-room sensitivity.json n_draws parity check
        ship_sens = app_dir / "output" / "sensitivity.json"
        regen_sens = tmp_out / "sensitivity.json"
        if ship_sens.is_file() and regen_sens.is_file():
            try:
                s0 = json.loads(ship_sens.read_text(encoding="utf-8"))
                s1 = json.loads(regen_sens.read_text(encoding="utf-8"))
                d0 = _collect_prob_draw_counts(s0)
                d1 = _collect_prob_draw_counts(s1)
                if d0 and d1:
                    m0 = min(v for _, v in d0)
                    m1 = min(v for _, v in d1)
                    if abs(m0 - m1) > max(10, int(0.25 * max(m0, m1))):
                        hard.append(
                            f"sensitivity.json draw-count mismatch between shipped ({m0}) and clean-room reproduced ({m1})"
                        )
            except Exception:
                pass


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

    # v3.5.2 Policy Surface & Economic Invariants (zero false positives on fixed costs, parallel FX, or rare-event tails!)
    _curr_usd_re = re.compile(r"(?:^|_)(?:usd|us_?dollars?)(?:\d{4})?(?:_|$)", re.I)
    _curr_ppp_re = re.compile(r"(?:^|_)(?:ppp|intd|intl|int_?dollars?|international_?dollars?)(?:\d{4})?(?:_|$)", re.I)
    _per_unit_re = re.compile(r"(?:icer|per_daly|per_qaly|per_case|per_death|threshold|wtp|price|ratio)", re.I)

    def _strip_curr(m_name: str) -> str:
        s = re.sub(r"(?:usd|us_?dollars?|ppp|intd|intl|int_?dollars?|international_?dollars?)(?:\d{4})?", "", m_name.lower())
        return re.sub(r"_+", "_", s).strip("_")

    usd_rows: dict[tuple[str, str, tuple[str, ...]], float] = {}
    ppp_rows: dict[tuple[str, str, tuple[str, ...]], float] = {}
    degen_stoch_ci: list[str] = []
    heavy_tail_warns: list[str] = []
    baseline_burdens: dict[tuple[str, tuple[str, ...]], float] = {}
    averted_burdens: list[tuple[str, str, tuple[str, ...], float]] = []

    for r in rows:
        scen = str(r.get("scenario") or r.get("strategy") or "").strip()
        met = str(r.get("metric") or "").strip()
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        lo = _to_float(r.get("ci_low"))
        hi = _to_float(r.get("ci_high"))
        med_v = _to_float(r.get("median"))
        mean_v = _to_float(r.get("mean"))
        if not scen or not met or pt is None or not math.isfinite(pt):
            continue
        dim_rest = tuple(
            str(r.get(c, "")).strip() for c in dim_cols
            if c.strip().lower() not in ("metric", "unit", "units")
        )
        toks = _metric_tokens(met)

        # 1. Degenerate zero-width CI on non-zero stochastic primary outcomes (catches [-0.046,-0.046] & 1e-9 fakes!)
        if (
            lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)
            and abs(pt) > 1e-9
            and not (toks & _FIXED_INPUT_METRIC_TOKENS)
            and not (abs(pt) <= 5.0 and abs(pt - round(pt)) < 1e-9)  # allow small discrete integer concentration
            and (hi - lo) < 1e-6 * abs(pt)
        ):
            degen_stoch_ci.append(f"{scen}/{met}: pt={pt:.4g}, width={hi - lo:.2e}")

        # 2. Heavy-tail advisory warning (WARN only when median > 0; never HARD on rare-outbreak zero medians!)
        if mean_v is not None and med_v is not None and math.isfinite(mean_v) and math.isfinite(med_v) and med_v > 1e-9:
            if (mean_v / med_v) > 5.0:
                heavy_tail_warns.append(f"{scen}/{met} (mean/med={mean_v/med_v:.1f}x)")

        # 3. Exact-stem PPP vs USD pairing
        if not _per_unit_re.search(met) and pt > 0.0:
            stem = _strip_curr(met)
            if stem:
                if _curr_usd_re.search(met) and not _curr_ppp_re.search(met):
                    usd_rows[(scen, stem, dim_rest)] = pt
                elif _curr_ppp_re.search(met) and not _curr_usd_re.search(met):
                    ppp_rows[(scen, stem, dim_rest)] = pt

        # 4. Physical bound pairing: averted burden cannot exceed comparator baseline burden on same dimension
        scen_l = scen.lower()
        is_base_scen = bool(re.match(r"^(?:s0(?:_|$)|no_?vacc|no_?int|baseline$|counterfactual_none|unvaccinated)", scen_l))
        if is_base_scen and not _is_signed_metric(met) and (toks & BURDEN_COUNT_TOKENS) and pt > 0.0:
            b_stem = "_".join(sorted(toks & BURDEN_COUNT_TOKENS))
            baseline_burdens[(b_stem, dim_rest)] = max(baseline_burdens.get((b_stem, dim_rest), 0.0), pt)
        elif ("averted" in toks or "prevented" in toks) and (toks & BURDEN_COUNT_TOKENS) and pt > 0.0:
            if not (toks & {"incremental", "inc", "delta", "pct", "percent", "share", "rate", "per"}):
                b_stem = "_".join(sorted(toks & BURDEN_COUNT_TOKENS))
                averted_burdens.append((scen, met, (b_stem, dim_rest), pt))

    if degen_stoch_ci:
        warn.append(
            f"near-zero CI width (<1e-6*|point|) on {len(degen_stoch_ci)} row(s) of scenarios.csv "
            f"(verify whether anchored/censored baseline or collapsed UQ): {'; '.join(degen_stoch_ci[:4])}"
        )
    if heavy_tail_warns:
        warn.append(
            f"extreme heavy-tail skew (mean/median > 5x) on positive outcome(s): {'; '.join(heavy_tail_warns[:4])}; "
            "verify physical population/burden bounds and report medians alongside tail drivers"
        )

    econ_hard: list[str] = []
    econ_warn: list[str] = []
    for k_pair, u_val in usd_rows.items():
        if k_pair in ppp_rows:
            p_val = ppp_rows[k_pair]
            ratio = p_val / max(u_val, 1e-12)
            if ratio > 50.0 or ratio < 0.2:
                econ_hard.append(f"{k_pair[0]}/{k_pair[1]}: PPP/USD={ratio:.1f}x")
            elif ratio > 15.0 or ratio < 0.4:
                econ_warn.append(f"{k_pair[0]}/{k_pair[1]}: PPP/USD={ratio:.1f}x")
    # Also scan answer.json exact-stem USD vs PPP pairs
    ans_p = app_dir / "output" / "answer.json"
    if ans_p.is_file():
        try:
            ans_doc = json.loads(ans_p.read_text(encoding="utf-8"))
            ans_sc = _collect_answer_scalars(ans_doc)
            a_usd: dict[str, float] = {}
            a_ppp: dict[str, float] = {}
            for kp, fv in ans_sc:
                leaf = kp.split(".")[-1]
                if fv <= 0.0 or _per_unit_re.search(leaf):
                    continue
                st = _strip_curr(leaf)
                if not st:
                    continue
                if _curr_usd_re.search(leaf) and not _curr_ppp_re.search(leaf):
                    a_usd[st] = fv
                elif _curr_ppp_re.search(leaf) and not _curr_usd_re.search(leaf):
                    a_ppp[st] = fv
            for st, uv in a_usd.items():
                if st in a_ppp:
                    ratio = a_ppp[st] / max(uv, 1e-12)
                    if ratio > 50.0 or ratio < 0.2:
                        econ_hard.append(f"answer.{st}: PPP/USD={ratio:.1f}x")
                    elif ratio > 15.0 or ratio < 0.4:
                        econ_warn.append(f"answer.{st}: PPP/USD={ratio:.1f}x")
        except Exception:
            pass
    if econ_hard:
        hard.append(
            f"implausible PPP/USD economic conversion ratio (>50x or <0.2x — audit FX/PPP table for rebase outliers): "
            f"{'; '.join(econ_hard[:4])}"
        )
    if econ_warn:
        warn.append(f"elevated PPP/USD conversion ratio (outside [0.4x, 15x]): {'; '.join(econ_warn[:4])}")

    phys_viols: list[str] = []
    for scen, met, bk, av_v in averted_burdens:
        base_v = baseline_burdens.get(bk)
        if base_v is not None and base_v > 0.0 and av_v > 1.02 * base_v:
            phys_viols.append(f"{scen}/{met}={av_v:.4g} exceeds comparator baseline {base_v:.4g}")
    if phys_viols:
        hard.append(
            f"physical bound violation (averted burden exceeds comparator baseline): {'; '.join(phys_viols[:4])}"
        )


def _collect_prob_draw_counts(sens_doc: Any) -> list[tuple[str, int]]:
    """Collect (path, effective_unique_draws) strictly from probabilistic sensitivity blocks (never deterministic grids)."""
    found: list[tuple[str, int]] = []

    def _walk(obj: Any, path: str = "", in_prob: bool = False) -> None:
        if isinstance(obj, dict):
            meth = str(obj.get("method") or obj.get("type") or "").strip().lower()
            if any(dt in meth for dt in ("deterministic", "tornado", "grid", "analytic", "one_way")):
                return
            is_prob_here = in_prob or any(pt in meth for pt in _PROB_SENS_TOKENS)
            # Check explicit draw_ids / draw arrays for counterfeited repeats (e.g. 4 draws repeated 25x!)
            if is_prob_here:
                draw_ids = obj.get("draw_ids") or obj.get("posterior_draw_ids")
                if isinstance(draw_ids, list) and len(draw_ids) > 0:
                    n_uniq = len(set(draw_ids))
                    found.append((f"{path}.draw_ids(unique)", n_uniq))
                for dk in ("n_draws", "n_draws_per_hypothesis", "psa_draws", "psa_draws_per_hypothesis", "n_mc_draws"):
                    if dk in obj:
                        fv = _to_float(obj.get(dk))
                        if fv is not None and math.isfinite(fv) and fv > 0:
                            found.append((f"{path}.{dk}".lstrip("."), int(round(fv))))
            for k, v in obj.items():
                kl = str(k).lower()
                if any(dt in kl for dt in _DET_SENS_TOKENS) and not any(pt in kl for pt in _PROB_SENS_TOKENS):
                    continue
                child_prob = is_prob_here or any(pt in kl for pt in _PROB_SENS_TOKENS)
                if isinstance(v, dict):
                    _walk(v, f"{path}.{k}".lstrip("."), child_prob)
                elif isinstance(v, list):
                    for idx, it in enumerate(v[:20]):
                        if isinstance(it, dict):
                            _walk(it, f"{path}.{k}[{idx}]".lstrip("."), child_prob)

    _walk(sens_doc)
    return found


def check_sensitivity_audit(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    """v3.5.2 Monte Carlo draw floor (>=100 unique draws in probabilistic blocks) & baseline parity audit."""
    sens_p = app_dir / "output" / "sensitivity.json"
    if not sens_p.is_file() or sens_p.stat().st_size == 0:
        return
    try:
        sens_doc = json.loads(sens_p.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(sens_doc, dict):
        return
    draw_entries = _collect_prob_draw_counts(sens_doc)
    if draw_entries:
        min_path, min_draws = min(draw_entries, key=lambda x: x[1])
        metrics["sensitivity_min_prob_draws"] = min_draws
        metrics["sensitivity_prob_blocks_checked"] = len(draw_entries)
        low_hard = [(p, n) for p, n in draw_entries if n < 100 and "secondary" not in p.lower()]
        low_warn = [(p, n) for p, n in draw_entries if 50 <= n < 100 and "secondary" in p.lower()]
        if low_hard:
            hard.append(
                f"insufficient Monte Carlo sensitivity draws (<100 unique draws in probabilistic block): "
                f"{', '.join(f'{p}={n}' for p, n in low_hard[:4])}"
            )
        elif low_warn:
            warn.append(
                f"moderate draw count (50-99) in secondary sensitivity block(s): "
                f"{', '.join(f'{p}={n}' for p, n in low_warn[:4])}"
            )


def check_calibration_and_holdout(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    sealed_preholdout: bool = False,
    stage: str = "full",
) -> None:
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

    def _has_numeric_holdout_struct(ho_obj: Any) -> bool:
        if not isinstance(ho_obj, dict) or not ho_obj:
            return False
        if _to_float(ho_obj.get("observed")) is not None and _to_float(ho_obj.get("modeled") or ho_obj.get("predicted")) is not None:
            return True
        if any(_to_float(ho_obj.get(k)) is not None for k in ("wape", "rmse", "mape", "r2", "log_wis", "n_rows")):
            if _to_float(ho_obj.get("n_rows")) == 0.0:
                return False
            return True
        for v in ho_obj.values():
            if isinstance(v, dict) and _has_numeric_holdout_struct(v):
                return True
            if isinstance(v, list) and any(isinstance(it, dict) and _has_numeric_holdout_struct(it) for it in v[:5]):
                return True
        return False

    has_struct_ho = isinstance(cal_doc, dict) and _has_numeric_holdout_struct(cal_doc.get("holdout"))
    ro_usable_pre = [r for r in ro_rows if _usable_row(r)]
    has_non_temporal_pre = isinstance(cal_doc, dict) and any(
        bool(cal_doc.get(k)) for k in ("cross_sectional_validation", "external_benchmarks", "benchmark_replay", "empirical_benchmarks")
    )
    if sealed_preholdout and stage == "cal":
        # Pre-unlock Stage 2a: holdout is physically stripped! Require rolling-origin or external pre-holdout checks instead.
        if not ro_usable_pre and not has_non_temporal_pre:
            hard.append(
                "sealed pre-holdout Stage 2a missing pre-holdout out-of-sample checks (rolling_origin rows in "
                "calibration_fit.csv or external/benchmark validation in calibration.json)"
            )
        if ho_usable:
            warn.append(
                f"sealed pre-holdout Stage 2a unexpectedly emitted {len(ho_usable)} split='holdout' row(s) before unlock"
            )
    else:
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
        ro_strata = {
            str(r.get("stratum") or "").strip()
            for r in ro_usable
            if str(r.get("stratum") or "").strip().lower() not in ("", "national", "all", "total")
        }
        ro_obs_vals = [_to_float(r.get("observed")) for r in ro_usable]
        ro_obs_clean = [v for v in ro_obs_vals if v is not None and math.isfinite(v)]
        ro_obs_mean = statistics.fmean(ro_obs_clean) if ro_obs_clean else 0.0
        ro_obs_cv = (statistics.pstdev(ro_obs_clean) / abs(ro_obs_mean)) if (len(ro_obs_clean) >= 3 and abs(ro_obs_mean) > 1e-12) else 0.0
        is_volatile_ro_panel = (len(ro_strata) >= 4) or (ro_obs_cv >= 1.5)
        if ro_wape is not None:
            if not is_volatile_ro_panel and ro_wape > 0.75:
                hard.append(
                    f"poor rolling-origin out-of-sample calibration: rolling WAPE={ro_wape:.3f} (>0.75 across {len(ro_usable)} rows); "
                    f"model overfits in-sample shocks without out-of-sample predictive skill"
                )
            elif is_volatile_ro_panel and ro_wape > 1.25:
                hard.append(
                    f"catastrophic rolling-origin out-of-sample calibration on high-volatility panel: rolling WAPE={ro_wape:.3f} "
                    f"(>1.25 across {len(ro_usable)} rows, {len(ro_strata)} strata, obs_cv={ro_obs_cv:.2f})"
                )
            elif ro_wape > 0.50:
                warn.append(
                    f"elevated rolling-origin WAPE={ro_wape:.3f} (>0.50 across {len(ro_usable)} rows"
                    + (f", {len(ro_strata)} strata, obs_cv={ro_obs_cv:.2f}; compare against naive persistence baseline" if is_volatile_ro_panel else "")
                    + ")"
                )

    # In-sample calibration fidelity, amplitude-collapse & gated noise-sponge audit (primary streams)
    tr_by_stream: dict[str, list[tuple[float | None, float, float, float | None, float | None]]] = {}
    for r in tr_primary:
        obs = _to_float(r.get("observed"))
        mod = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
        if obs is None or mod is None or not (math.isfinite(obs) and math.isfinite(mod)):
            continue
        met = str(r.get("metric") or "metric").strip()
        strat = str(r.get("stratum") or "").strip()
        is_sub = bool(strat and strat.lower() not in ("national", "all", "total"))
        key = f"{met}[{strat}]" if is_sub else met
        per = _to_float(r.get("period") or r.get("year"))
        lo = _to_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower"))
        hi = _to_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper"))
        tr_by_stream.setdefault(key, []).append((per, obs, mod, lo, hi))

    # Pre-compute which sub-strata actually participate in aggregate panel gates so we NEVER downgrade
    # individual hard failures unless the stratum is genuinely covered by an aggregate panel gate (>=4 eligible strata).
    panel_eligible_strata: dict[str, set[str]] = {}
    for sk_pre, pts_pre in tr_by_stream.items():
        if not ("[" in sk_pre and sk_pre.endswith("]")):
            continue
        ord_pre = sorted([(p, o, m, lo, hi) for p, o, m, lo, hi in pts_pre if p is not None], key=lambda x: x[0])
        if len(ord_pre) < 5:
            if len(pts_pre) < 5:
                continue
            ord_pre = pts_pre
        obs_pre = [x[1] for x in ord_pre]
        if sum(abs(o) for o in obs_pre) <= 1e-12:
            continue
        med_pre = statistics.median(obs_pre)
        max_pre = max(obs_pre)
        # Exclude only sporadic zero-median integer-count sub-strata (med == 0 and spikes >= 2); continuous rates
        # (e.g., prevalence 0.05-0.20) remain fully eligible and gated!
        if med_pre == 0.0 and max_pre >= 2.0:
            continue
        base_m_pre = sk_pre.split("[", 1)[0]
        panel_eligible_strata.setdefault(base_m_pre, set()).add(sk_pre)

    train_stream_summary: dict[str, dict[str, Any]] = {}
    panel_tallies: dict[str, dict[str, int]] = {}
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
        base_met = sk.split("[", 1)[0] if is_substratum else sk
        eligible_set = panel_eligible_strata.get(base_met) or set()
        is_panel_stratum = is_substratum and (sk in eligible_set) and (len(eligible_set) >= 4)
        med_obs = statistics.median(obs_vals)
        is_sporadic_substratum = is_substratum and (med_obs == 0.0 and max_o >= 2.0)
        is_sporadic_panel_substratum = is_sporadic_substratum and (len(eligible_set) >= 4)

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

        if is_panel_stratum:
            pt = panel_tallies.setdefault(
                base_met, {"total": 0, "high_wape": 0, "amp_collapse": 0, "noise_sponge": 0}
            )
            pt["total"] += 1
        else:
            pt = None

        # Multi-stratum panels (>=4 sub-strata) emit per-stratum warnings + aggregate panel hard gates
        # (prevents individual exogenous shocks in multi-region/country panels from causing Goodhart loops).
        if wape_tr > 0.75 and len(ordered) >= 8 and obs_cv < 1.20:
            if is_panel_stratum:
                if pt is not None:
                    pt["high_wape"] += 1
                warn.append(
                    f"poor in-sample training fit on panel sub-stratum '{sk}': train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods)"
                )
            elif is_sporadic_panel_substratum:
                warn.append(
                    f"poor in-sample training fit on sporadic zero-median panel sub-stratum '{sk}': "
                    f"train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods)"
                )
            else:
                hard.append(
                    f"poor in-sample training fit on '{sk}': train WAPE={wape_tr:.3f} (>0.75 across {len(ordered)} periods); "
                    f"diagnose and fix model dynamics, observation scaling, or historical shocks before policy runs"
                )
        elif wape_tr > 0.45:
            warn.append(
                f"elevated in-sample training WAPE on '{sk}': train WAPE={wape_tr:.3f} (>0.45 across {len(ordered)} periods, obs_cv={obs_cv:.2f})"
            )
        if obs_cv > 0.40 and (mod_cv / max(obs_cv, 1e-9) < 0.25 or peak_ratio < 0.35):
            if is_sporadic_substratum:
                warn.append(
                    f"low-amplitude fit on sporadic zero-median sub-stratum '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f}, peak_ratio={peak_ratio:.2f}"
                )
            elif is_panel_stratum:
                if pt is not None:
                    pt["amp_collapse"] += 1
                warn.append(
                    f"low-amplitude fit on panel sub-stratum '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f} (ratio={mod_cv/max(obs_cv,1e-9):.2f}), "
                    f"peak_ratio={peak_ratio:.2f}"
                )
            else:
                hard.append(
                    f"flat-line / amplitude-collapse fit on volatile training series '{sk}': "
                    f"obs_cv={obs_cv:.2f} vs mod_cv={mod_cv:.2f} (ratio={mod_cv/max(obs_cv,1e-9):.2f}), "
                    f"peak_ratio={peak_ratio:.2f} (max_mod={max_m:.4g} vs max_obs={max_o:.4g})"
                )
        if med_pi_ratio is not None and med_pi_ratio > 12.0 and (med_rel_width is None or med_rel_width > 4.0):
            if is_panel_stratum:
                if pt is not None and wape_tr > 0.50:
                    pt["noise_sponge"] += 1
                warn.append(
                    f"wide predictive interval on panel sub-stratum '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
            elif is_sporadic_panel_substratum:
                warn.append(
                    f"wide predictive interval on sporadic zero-median panel sub-stratum '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
            elif (wape_tr > 0.35 or obs_cv < 0.80) and wape_tr > 0.25:
                hard.append(
                    f"over-inflated predictive noise band on '{sk}': median 95% PI width ratio (ci_high/ci_low) = "
                    f"{med_pi_ratio:.1f}x (>12x, train WAPE={wape_tr:.3f})"
                )
            else:
                warn.append(
                    f"wide predictive noise band on '{sk}': median 95% PI ratio = "
                    f"{med_pi_ratio:.1f}x (train WAPE={wape_tr:.3f}, obs_cv={obs_cv:.2f})"
                )
    for base_met, pt in sorted(panel_tallies.items()):
        n_tot = pt["total"]
        if n_tot < 4:
            continue
        if pt["amp_collapse"] / n_tot >= 0.60:
            hard.append(
                f"panel-wide amplitude collapse on '{base_met}': {pt['amp_collapse']}/{n_tot} "
                f"({100.0 * pt['amp_collapse'] / n_tot:.0f}% >= 60%) non-sporadic sub-strata collapsed flat; "
                f"diagnose core mechanistic variability rather than per-stratum mean smoothing"
            )
        if pt["noise_sponge"] / n_tot >= 0.60:
            hard.append(
                f"panel-wide over-inflated predictive noise sponge on '{base_met}': {pt['noise_sponge']}/{n_tot} "
                f"({100.0 * pt['noise_sponge'] / n_tot:.0f}% >= 60%) sub-strata have 95% PI ratio >12x with train WAPE >0.50"
            )
        if pt["high_wape"] / n_tot >= 0.60:
            hard.append(
                f"panel-wide poor training fit on '{base_met}': {pt['high_wape']}/{n_tot} "
                f"({100.0 * pt['high_wape'] / n_tot:.0f}% >= 60%) sub-strata exceed train WAPE 0.75"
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

        # v3.5.2 Complete Multi-Hypothesis Convergence Scanner (fixes v3.5.1 first-match bug that hid H2 R-hat!)
        est_early = cal_doc.get("ensemble_stacking") if isinstance(cal_doc.get("ensemble_stacking"), dict) else {}
        w_map_raw = est_early.get("weights") if isinstance(est_early.get("weights"), dict) else {}
        w_map_norm = {str(k).lower(): float(v) for k, v in w_map_raw.items() if _to_float(v) is not None}

        def _is_legit_disqualified(key_l: str, sub: dict[str, Any]) -> bool:
            # Always check active stacking weight FIRST so an active hypothesis cannot bypass convergence via status='excluded'!
            has_active_weight = bool(w_map_norm and key_l in w_map_norm and w_map_norm[key_l] > 1e-6)
            if has_active_weight:
                return False
            if sub.get("discarded") is True or str(sub.get("status") or "").strip().lower() in ("discarded", "warmup", "excluded"):
                return True
            if sub.get("disqualified") is True:
                if sub.get("disqualified_after_unlock") is True:
                    return False
                if w_map_norm and not any(wk != key_l and wv > 0.05 for wk, wv in w_map_norm.items()):
                    return False
                return True
            if w_map_norm and key_l in w_map_norm and w_map_norm[key_l] <= 1e-6:
                if any(wk != key_l and wv > 0.05 for wk, wv in w_map_norm.items()):
                    return True
            return False

        # Detect inference method (analytic/quadrature/deterministic exempt from chain R-hat)
        sampler_obj = cal_doc.get("sampler") if isinstance(cal_doc.get("sampler"), dict) else {}
        sampler_meth = str(
            sampler_obj.get("method") or cal_doc.get("inference_method") or cal_doc.get("method") or ""
        ).strip().lower()
        rhat_exempt = any(tok in sampler_meth for tok in ("analytic", "quadrature", "deterministic", "exact_grid"))
        is_mcmc = any(tok in sampler_meth for tok in ("mcmc", "nuts", "hmc", "metropolis", "gibbs", "emcee"))

        ess_entries: list[tuple[str, float | None, bool]] = []   # (path, val, is_minor_weight)
        rhat_entries: list[tuple[str, float | None, bool]] = []
        pk_entries: list[tuple[str, float | None]] = []

        def _scan_conv(obj: Any, path: str = "", in_fold: bool = False, minor_w: bool = False) -> None:
            if isinstance(obj, dict):
                leaf_l = path.split(".")[-1].lower() if path else ""
                active_here = bool(w_map_norm and leaf_l in w_map_norm and w_map_norm[leaf_l] > 1e-6)
                if not active_here:
                    if in_fold and (obj.get("excluded") is True or str(obj.get("status") or "").lower() == "excluded"):
                        return
                    if obj.get("discarded") is True or str(obj.get("status") or "").strip().lower() in ("discarded", "warmup"):
                        return
                lbl_sw = obj.get("label_switching_handled") is True
                id_rh = _to_float(obj.get("identified_rhat_max") or obj.get("summary_rhat_max"))
                if lbl_sw and id_rh is not None:
                    rhat_entries.append((f"{path}.identified_rhat_max".lstrip("."), id_rh, minor_w))
                for k, v in obj.items():
                    kl = str(k).lower()
                    cur_p = f"{path}.{k}".lstrip(".")
                    # Skip SMC tempering 'stages' (legitimately low intermediate ESS) & non-convergence metadata,
                    # AND skip 'pilot' UNLESS it holds a named hypothesis (e.g. H2) not explicitly discarded!
                    if kl in ("compute_telemetry", "stages", "priors", "fixed_parameters", "benchmark_replay", "external_benchmarks"):
                        continue
                    if kl == "pilot" and isinstance(v, dict):
                        has_named_hyp = any(
                            re.fullmatch(r"h\d+|hyp_?\d+", str(pk_k), re.I) or str(pk_k).lower() in w_map_norm
                            for pk_k in v.keys()
                        )
                        if not has_named_hyp:
                            continue
                    if isinstance(v, dict) and _is_legit_disqualified(kl, v):
                        continue
                    child_minor = minor_w or (kl in w_map_norm and 0.0 < w_map_norm[kl] <= 0.05)
                    child_fold = in_fold or ("fold" in kl or "rolling" in kl)
                    if not child_fold:
                        if kl in _ESS_KEYS:
                            raw_v = v
                            if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
                                ess_entries.append((cur_p, float(raw_v), child_minor))
                            else:
                                ess_entries.append((cur_p, _to_float(raw_v), child_minor))
                            continue
                        if kl in _RHAT_KEYS and not (lbl_sw and id_rh is not None):
                            if isinstance(v, (int, float)) and not isinstance(v, bool):
                                rhat_entries.append((cur_p, float(v), child_minor))
                            else:
                                rhat_entries.append((cur_p, _to_float(v), child_minor))
                            continue
                        if kl == "rhat_by_param" and isinstance(v, dict) and not (lbl_sw and id_rh is not None):
                            for pk_n, pv in v.items():
                                fv = float(pv) if isinstance(pv, (int, float)) and not isinstance(pv, bool) else _to_float(pv)
                                rhat_entries.append((f"{cur_p}.{pk_n}", fv, child_minor))
                            continue
                        if kl in ("pareto_k", "pareto_k_max"):
                            fv = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else _to_float(v)
                            pk_entries.append((cur_p, fv))
                            continue
                    if isinstance(v, dict):
                        if kl == "parameters" and not any(rk in v for rk in _RHAT_KEYS):
                            continue
                        _scan_conv(v, cur_p, child_fold, child_minor)
                    elif isinstance(v, list) and child_fold is False:
                        for idx, it in enumerate(v[:30]):
                            if isinstance(it, dict):
                                _scan_conv(it, f"{cur_p}[{idx}]", child_fold, child_minor)

        _scan_conv(cal_doc)

        # Evaluate active posterior ESS (take min across active hypotheses)
        active_ess = [(p, v) for p, v, mw in ess_entries if not mw]
        minor_ess = [(p, v) for p, v, mw in ess_entries if mw]
        if not ess_entries:
            hard.append("calibration.json missing finite posterior ESS ('ess')")
        else:
            bad_nan_ess = [p for p, v in active_ess if v is None or not math.isfinite(v)]
            finite_active_ess = [(p, float(v)) for p, v in active_ess if v is not None and math.isfinite(v)]
            if bad_nan_ess:
                hard.append(f"calibration.json reports non-finite/malformed posterior ESS at {', '.join(bad_nan_ess[:3])}")
            elif finite_active_ess:
                min_p, min_e = min(finite_active_ess, key=lambda x: x[1])
                metrics["posterior_ess"] = min_e
                metrics["posterior_ess_min_path"] = min_p
                if min_e < 200:
                    hard.append(f"low posterior ESS={min_e:.1f} (<200) at {min_p}; increase sampling budget or improve proposal")
            elif minor_ess:
                fin_m = [(p, float(v)) for p, v in minor_ess if v is not None and math.isfinite(v)]
                if fin_m:
                    metrics["posterior_ess"] = min(v for _, v in fin_m)
            for mp, mv in minor_ess:
                if mv is not None and math.isfinite(mv) and mv < 200:
                    warn.append(f"low posterior ESS={mv:.1f} (<200) on minor-weight hypothesis ({mp})")

        # Evaluate active posterior R-hat (take MAX across ALL active hypotheses — fixes v3.5.1 first-match bug!)
        if not rhat_exempt:
            active_rh = [(p, v) for p, v, mw in rhat_entries if not mw]
            if active_rh:
                bad_nan_rh = [p for p, v in active_rh if v is None or not math.isfinite(v)]
                fin_rh = [(p, float(v)) for p, v in active_rh if v is not None and math.isfinite(v)]
                if bad_nan_rh:
                    hard.append(f"calibration.json reports non-finite R-hat at {', '.join(bad_nan_rh[:3])}")
                if fin_rh:
                    max_p, max_r = max(fin_rh, key=lambda x: x[1])
                    metrics["posterior_rhat"] = max_r
                    metrics["posterior_rhat_max_path"] = max_p
                    rhat_hard_thr = 1.05 if stage == "cal" else 1.10
                    if max_r > rhat_hard_thr:
                        hard.append(
                            f"non-converged posterior chains: max R-hat={max_r:.4f} (>{rhat_hard_thr:.2f}) at {max_p}; "
                            f"fix sampler convergence or proposal geometry"
                        )
                    elif max_r > 1.05:
                        warn.append(f"elevated R-hat={max_r:.4f} (>1.05) at {max_p}; check chain convergence")
            elif is_mcmc:
                warn.append(f"MCMC sampler ('{sampler_meth}') reported no R-hat/PSRF diagnostic in calibration.json")

        fin_pk = [(p, float(v)) for p, v in pk_entries if v is not None and math.isfinite(v)]
        if fin_pk:
            pk_p, pk_v = max(fin_pk, key=lambda x: x[1])
            metrics["posterior_pareto_k"] = pk_v
            if pk_v > 1.0:
                hard.append(f"unreliable importance sampling tail: pareto_k={pk_v:.3f} (>1.0) at {pk_p}")
            elif pk_v > 0.7:
                warn.append(f"elevated importance-sampling pareto_k={pk_v:.3f} (>0.7) at {pk_p}")

        # v3.5.2 Host-Recomputed Numerical Discretization / Step-Halving Integrity Check
        num_block = (
            cal_doc.get("numerical_integrity")
            or cal_doc.get("step_halving")
            or cal_doc.get("numerics")
        )
        s2a_st = cal_doc.get("stage2a_status") if isinstance(cal_doc.get("stage2a_status"), dict) else {}
        for sk_n, sv_n in s2a_st.items():
            if "numerical_gate_pass" in str(sk_n).lower():
                if sv_n is False:
                    hard.append(f"calibration.json reports failed numerical step-halving gate ({sk_n}=False)")
                elif isinstance(sv_n, dict):
                    failed_hyps = [
                        hk for hk, hv in sv_n.items()
                        if hv is False and not (w_map_norm and w_map_norm.get(str(hk).lower(), 1.0) <= 1e-6)
                    ]
                    if failed_hyps:
                        hard.append(
                            f"calibration.json reports failed numerical step-halving gate ({sk_n}) on {', '.join(failed_hyps)}"
                        )
        if isinstance(num_block, dict):
            td_mode = str(num_block.get("time_discretization") or "fixed_dt").strip().lower()
            exempt_td = td_mode in ("structural", "exact_discrete") or (td_mode == "adaptive" and num_block.get("applicable") is False)
            if not exempt_td:
                if num_block.get("passed") is False:
                    hard.append("calibration.json numerical_integrity step-halving gate reported passed=False")
                vb_map = num_block.get("values_base")
                vh_map = num_block.get("values_half")
                if isinstance(vb_map, dict) and isinstance(vh_map, dict) and (vb_map or vh_map):
                    common_step_keys = sorted(set(vb_map) & set(vh_map))
                    if not common_step_keys:
                        hard.append(
                            "invalid step-halving numerical_integrity: values_base and values_half share 0 overlapping metric keys"
                        )
                    dt_b = _to_float(num_block.get("dt_base"))
                    dt_h = _to_float(num_block.get("dt_half"))
                    if dt_b is None or dt_h is None or not (math.isfinite(dt_b) and math.isfinite(dt_h) and dt_b > 0 and dt_h > 0):
                        if "dt_base" in num_block or "dt_half" in num_block:
                            hard.append(
                                f"invalid step-halving discretization: non-positive or non-finite dt_base={dt_b!r}, dt_half={dt_h!r}"
                            )
                    else:
                        ratio_dt = dt_h / dt_b
                        if td_mode == "fixed_dt" and not (0.45 <= ratio_dt <= 0.55):
                            hard.append(
                                f"invalid step-halving discretization: dt_half/dt_base={ratio_dt:.3f} (expected ~0.50)"
                            )
                        elif td_mode == "adaptive" and ratio_dt >= 0.90:
                            hard.append(
                                f"invalid adaptive solver tolerance check: dt_half/dt_base={ratio_dt:.3f} (expected strictly tighter tolerance)"
                            )
                    raw_rtol = _to_float(num_block.get("rtol"))
                    raw_atol = _to_float(num_block.get("atol"))
                    if (raw_rtol is not None and (not math.isfinite(raw_rtol) or raw_rtol < 0)) or (
                        raw_atol is not None and (not math.isfinite(raw_atol) or raw_atol < 0 or raw_atol > 1.0)
                    ):
                        hard.append(
                            f"invalid step-halving numerical_integrity tolerances: rtol={raw_rtol!r}, atol={raw_atol!r} (must be finite and bounded)"
                        )
                    rtol_n = min(raw_rtol, 0.10) if (raw_rtol is not None and math.isfinite(raw_rtol) and raw_rtol >= 0) else 0.10
                    atol_n = min(raw_atol, 1.0) if (raw_atol is not None and math.isfinite(raw_atol) and raw_atol >= 0) else 1e-6
                    d_margin = _to_float(num_block.get("decision_margin"))
                    mcse_map = num_block.get("mcse_by_metric") if isinstance(num_block.get("mcse_by_metric"), dict) else {}
                    bad_step: list[str] = []
                    recomp_max = 0.0
                    for mk in common_step_keys:
                        v0 = _to_float(vb_map[mk])
                        v1 = _to_float(vh_map[mk])
                        if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
                            bad_step.append(f"{mk}=non-finite")
                            continue
                        adiff = abs(v1 - v0)
                        scale = max(abs(v0), abs(v1))
                        rdiff = (adiff / scale) if scale > atol_n else 0.0
                        recomp_max = max(recomp_max, rdiff)
                        mcse_k = max(0.0, _to_float(mcse_map.get(mk)) or 0.0)
                        if not math.isfinite(mcse_k):
                            mcse_k = 0.0
                        ok_k = adiff <= (atol_n + rtol_n * scale + 3.0 * mcse_k)
                        if not ok_k and d_margin is not None and math.isfinite(d_margin) and abs(d_margin) > atol_n:
                            if (adiff / abs(d_margin)) <= 0.20:
                                ok_k = True
                        if not ok_k:
                            bad_step.append(f"{mk} (rel={rdiff:.1%})")
                    metrics["step_halving_recomputed_max_rel_diff"] = round(recomp_max, 4)
                    if bad_step:
                        hard.append(
                            f"step-halving numerical discretization non-convergence (host-recomputed): {'; '.join(bad_step[:4])}"
                        )
        elif _detect_workspace_v352(app_dir):
            warn.append("calibration.json missing 'numerical_integrity' step-halving/discretization record")

        # v3.5.2 Ratio-Based Anti-Saturation Gate (catches df~n memorizers & 2.1% smoothing dodgers cleanly!)
        ident = cal_doc.get("identifiability")
        if isinstance(ident, dict):
            params_dict = ident.get("parameters") if isinstance(ident.get("parameters"), dict) else {}
            n_free_host = len(params_dict) if params_dict else ident.get("n_free_params")
            n_free = ident.get("n_free_params")
            n_obs = ident.get("n_train_obs")
            opp = ident.get("obs_per_param")
            if isinstance(n_obs, (int, float)) and isinstance(n_free_host, int) and n_free_host > 0:
                opp = round(float(n_obs) / n_free_host, 2)
            frac_pd = ident.get("fraction_prior_dominated")
            pd_list = ident.get("prior_dominated_params") or []
            b_hits = ident.get("boundary_hits") or []
            metrics["identifiability"] = {
                "n_free_params": n_free,
                "n_free_params_host_counted": n_free_host,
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
                    f"under-determined calibration: only {n_obs} training obs for {n_free_host} free params (obs_per_param={opp:.2f} < 1.5)"
                )
            if isinstance(frac_pd, (int, float)) and frac_pd > 0.40 and pd_list:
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

        # Ratio-based anti-saturation check (only when >=10 train rows & rolling-origin present on non-tiny streams!)
        if (
            len(tr_usable) >= 10
            and len(ro_usable) >= 4
            and tr_wape is not None
            and ro_wape is not None
            and tr_wape < 0.05
            and ro_wape > 0.35
            and tr_wape < 0.25 * ro_wape
        ):
            tr_obs_vals = [_to_float(r.get("observed")) for r in tr_primary]
            tr_obs_fin = [abs(x) for x in tr_obs_vals if x is not None and math.isfinite(x)]
            if tr_obs_fin and statistics.fmean(tr_obs_fin) >= 1e-3:
                hard.append(
                    f"in-sample saturation detected: train WAPE={tr_wape:.4f} (<0.05 and <0.25x rolling WAPE={ro_wape:.3f}); "
                    f"replace saturated per-observation latent intensities with a jointly calibrated mechanistic engine"
                )

        # Advisory self-reported coupling_audit check (explicit False -> HARD; missing without host probe -> WARN)
        ca = cal_doc.get("coupling_audit")
        if isinstance(ca, dict):
            if ca.get("same_engine_verified") is False:
                hard.append("calibration.json coupling_audit reports same_engine_verified=False")
            if (
                ca.get("historical_intervention_present") is True
                and ca.get("expected_effect_within_window", True) is not False
                and ca.get("counterfactual_direction_ok") is False
            ):
                hard.append("calibration.json coupling_audit reports counterfactual_direction_ok=False")
        elif _detect_workspace_v352(app_dir) and "host_coupling_probe" not in metrics:
            warn.append(
                "no host-callable v3_coupling_probe() or coupling_audit block found; add v3_coupling_probe(data_dir) for verified engine coupling"
            )

        # Deep-Mode rolling-origin fold ESS & stacking-collapse audit (only on folds actually used in stacking!)
        est = cal_doc.get("ensemble_stacking")
        if isinstance(est, dict):
            w_map = est.get("weights") if isinstance(est.get("weights"), dict) else {}
            w_vals = [float(v) for v in w_map.values() if _to_float(v) is not None and float(v) > 0.0]
            host_eff_n = round(1.0 / max(sum(v * v for v in w_vals), 1e-12), 3) if w_vals else _to_float(est.get("effective_n_models"))
            eff_n = host_eff_n
            min_f_ess = _to_float(est.get("min_fold_ess_observed"))
            n_excl_rows = int(_to_float(est.get("n_degenerate_rows_excluded")) or 0)
            if min_f_ess is None and n_excl_rows == 0:
                fold_ess_vals: list[float] = []

                def _collect_fold_ess(obj: Any, in_fold: bool = False) -> None:
                    if isinstance(obj, dict):
                        if obj.get("excluded") is True or str(obj.get("status") or "").lower() == "excluded":
                            return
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
                "n_nonzero_weights": sum(1 for v in w_vals if v > 1e-6),
                "effective_n_models": eff_n,
                "min_fold_ess": round(min_f_ess, 2) if min_f_ess is not None else None,
                "stacking_reliability": est.get("stacking_reliability"),
            }
            if len(w_map) >= 2:
                if min_f_ess is not None and min_f_ess < 25.0 and eff_n is not None and eff_n <= 1.05 and n_excl_rows == 0:
                    hard.append(
                        f"degenerate rolling-origin stacking collapse: min fold ESS={min_f_ess:.1f} (<25) "
                        f"produced 1.0/0.0 weights (effective_n_models={eff_n:.2f}); fix fold proposals or pass "
                        f"fold_ess to bayesian_stacking_weights(..., min_fold_ess=50.0)"
                    )
                elif min_f_ess is not None and min_f_ess < 50.0 and n_excl_rows == 0:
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

    # Holdout-honesty audit: check BOTH holdout_seal_audit.json (host-authoritative) AND holdout_evaluations_log.json
    n_ho_looks, seal_status_aud, pre_unlock_seal_aud = _read_holdout_audit_state(app_dir)
    if seal_status_aud:
        metrics["holdout_seal_status"] = seal_status_aud
    if pre_unlock_seal_aud:
        metrics["holdout_pre_unlock_seal_status"] = pre_unlock_seal_aud
    if n_ho_looks:
        metrics["holdout_eval_looks_logged"] = n_ho_looks
    exposed_seal = seal_status_aud == "unsealed" or pre_unlock_seal_aud in ("unsealed", "partially_sealed")
    if exposed_seal and _UNTOUCHED_HOLDOUT_RE.search(txt):
        hard.append(
            f"report.md claims a 'sealed/untouched/unseen/scored-once' holdout despite holdout_seal_audit.json recording "
            f"seal_status={seal_status_aud!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud!r}); disclose holdout exposure honestly"
        )
    if n_ho_looks >= 2 and _UNTOUCHED_HOLDOUT_RE.search(txt):
        hard.append(
            f"report.md describes the holdout as 'untouched/unseen/scored-once/single-look' despite audit log "
            f"recording {n_ho_looks} holdout evaluations; disclose development looks honestly"
        )
    for aux_label, aux_p in (
        ("model/reproduce.py", app_dir / "model" / "reproduce.py"),
        ("output/publication_brief.md", app_dir / "output" / "publication_brief.md"),
    ):
        if aux_p.is_file() and not aux_p.is_symlink() and (n_ho_looks >= 2 or exposed_seal):
            try:
                aux_txt = aux_p.read_text(encoding="utf-8", errors="replace")
                if _UNTOUCHED_HOLDOUT_RE.search(aux_txt):
                    hard.append(
                        f"{aux_label} claims 'scored once / untouched / single-look' holdout despite audit recording "
                        f"seal_status={seal_status_aud or 'unknown'!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud or 'unknown'!r}) "
                        f"and {n_ho_looks} holdout evaluation(s); read audit JSON dynamically"
                    )
            except OSError:
                pass
    if ans_p.is_file():
        try:
            ans_aud = json.loads(ans_p.read_text(encoding="utf-8"))
            if isinstance(ans_aud, dict):
                scope_d = ans_aud.get("scope_declarations") if isinstance(ans_aud.get("scope_declarations"), dict) else {}
                ho_d = ans_aud.get("holdout") if isinstance(ans_aud.get("holdout"), dict) else {}
                for src_lbl, cand_v in (
                    ("answer.json", ans_aud.get("holdout_looks")),
                    ("answer.json.holdout", ho_d.get("holdout_looks")),
                    ("answer.json.scope_declarations", scope_d.get("holdout_looks")),
                ):
                    ans_looks = _to_float(cand_v)
                    if n_ho_looks >= 2 and ans_looks is not None and math.isfinite(ans_looks) and int(ans_looks) < n_ho_looks:
                        hard.append(
                            f"{src_lbl} reports holdout_looks={int(ans_looks)} contradicting authoritative audit count {n_ho_looks}"
                        )
                if exposed_seal and scope_d.get("physically_sealed_holdout") is True:
                    hard.append(
                        f"answer.json claims physically_sealed_holdout=True despite holdout_seal_audit.json "
                        f"seal_status={seal_status_aud!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud!r})"
                    )
        except Exception:
            pass

    # v3.5.2 Host-Computed K=1 Single-Survivor Honesty Check (guard against empty weights dicts!)
    est_aud = metrics.get("ensemble_stacking_audit")
    if isinstance(est_aud, dict):
        n_mod_w = int(est_aud.get("n_models") or 0)
        n_nz = est_aud.get("n_nonzero_weights")
        eff_n_aud = est_aud.get("effective_n_models")
        if n_mod_w >= 1 and n_nz is not None and int(n_nz) == 1:
            is_v352 = _detect_workspace_v352(app_dir)
            ans_mode = ""
            if ans_p.is_file():
                try:
                    ad = json.loads(ans_p.read_text(encoding="utf-8"))
                    ans_mode = str(ad.get("ensemble_mode") or (ad.get("scope_declarations") or {}).get("ensemble_mode") or "").strip().lower()
                except Exception:
                    pass
            claims_multi = bool(re.search(r"\bmulti[- ]model\s+ensemble\b", txt[:3500], re.I))
            discloses_single = bool(
                re.search(r"\b(?:single[- ]survivor|k\s*=\s*1|effective_n_models\s*[=:]\s*1|1\.00\s*effective|one\s+(?:surviving|qualified|active)\s+model|single\s+model\s+carries\s+100%|weight\s*=\s*1\.0)\b", txt, re.I)
            )
            if is_v352 and ans_mode != "single_survivor_k1":
                hard.append(
                    f"K=1 single-survivor model (n_nonzero_weights={n_nz}, eff_n={eff_n_aud}) must declare "
                    f"answer.json['ensemble_mode'] = 'single_survivor_k1' (got {ans_mode!r})"
                )
            elif claims_multi and not discloses_single:
                hard.append(
                    f"report.md title/summary claims a 'multi-model ensemble' despite only K=1 active model "
                    f"(n_nonzero_weights={n_nz}, eff_n={eff_n_aud}) without disclosing single-survivor downgrade"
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


def _read_holdout_audit_state(app_dir: Path) -> tuple[int, str, str]:
    """Read authoritative holdout evaluation count and seal status from audit JSON + evaluation logs."""
    n_ho_looks = 0
    seal_status_aud = ""
    pre_unlock_seal_aud = ""
    seal_aud_p = app_dir / "output" / "holdout_seal_audit.json"
    if seal_aud_p.is_file():
        try:
            sa = json.loads(seal_aud_p.read_text(encoding="utf-8"))
            if isinstance(sa, dict):
                hl_v = _to_float(sa.get("holdout_looks"))
                if hl_v is not None and math.isfinite(hl_v):
                    n_ho_looks = max(n_ho_looks, int(hl_v))
                seal_status_aud = str(sa.get("seal_status") or "").strip().lower()
                pre_unlock_seal_aud = str(sa.get("pre_unlock_seal_status") or "").strip().lower()
        except Exception:
            pass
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
                    nl = _to_float(log_obj.get("n_looks") or log_obj.get("count") or log_obj.get("holdout_looks"))
                    if nl is not None and math.isfinite(nl):
                        n_ho_looks = max(n_ho_looks, int(nl))
            except Exception:
                pass
    return n_ho_looks, seal_status_aud, pre_unlock_seal_aud


_HO_CTX_PAT = r"(?:holdout|held[- ]out|out[- ]of[- ]sample|validation|test[- ]set)"
_ONCE_VERB_PAT = r"(?<!not\s)(?<!no\s)(?<!longer\s)\b(?:scored|evaluated|assessed|checked)\s+once\b"
_UNTOUCHED_HOLDOUT_RE = re.compile(
    r"(?<!not\s)(?<!no\s)(?<!longer\s)\b(?:strictly\s+)?(?:untouched|never\s+inspected|strictly\s+unseen|physically\s+sealed|single[- ]look\s+sealed)\s+(?:\S+\s+){0,3}holdout\b"
    r"|\bholdout\b(?:\s+(?!not\b|no\s+longer\b)\S+){0,4}\s+(?:remained\s+|stayed\s+|kept\s+|strictly\s+)?(?:untouched|unseen|never\s+inspected)\b"
    rf"|{_HO_CTX_PAT}[^.\n]{{0,80}}{_ONCE_VERB_PAT}"
    rf"|#{{1,6}}[^\n]*{_HO_CTX_PAT}[^\n]*\n[^\n]{{0,60}}{_ONCE_VERB_PAT}"
    rf"|{_ONCE_VERB_PAT}[^.\n]{{0,80}}{_HO_CTX_PAT}"
    r"|(?<!not\s)(?<!no\s)(?<!longer\s)\b(?:single|one)[- ]look\s+(?:holdout|validation|evaluation|scoring|log|audit)\b",
    re.I,
)


def check_publication_brief_honesty(app_dir: str | Path) -> list[str]:
    """Post-Stage-5 honesty check ensuring newly written publication_brief.md matches holdout_seal_audit.json."""
    root = Path(app_dir)
    pub_p = root / "output" / "publication_brief.md"
    if not pub_p.is_file() or pub_p.is_symlink():
        return []
    n_ho_looks, seal_status_aud, pre_unlock_seal_aud = _read_holdout_audit_state(root)
    exposed_seal = seal_status_aud == "unsealed" or pre_unlock_seal_aud in ("unsealed", "partially_sealed")
    if not (n_ho_looks >= 2 or exposed_seal):
        return []
    try:
        aux_txt = pub_p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if _UNTOUCHED_HOLDOUT_RE.search(aux_txt):
        return [
            f"output/publication_brief.md claims 'scored once / untouched / single-look' holdout despite audit recording "
            f"seal_status={seal_status_aud or 'unknown'!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud or 'unknown'!r}) "
            f"and {n_ho_looks} holdout evaluation(s); disclose holdout looks and seal status accurately"
        ]
    return []


def verify_workspace(
    app_dir: str | Path,
    *,
    stage: str = "full",
    run_repro: bool = True,
    repro_timeout_s: int = 420,
    extra_pythonpath: str | None = None,
    write_report: bool = True,
    sealed_preholdout: bool = False,
    forbidden_roots: Sequence[str | Path] | None = None,
    locked_contract_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run deterministic v3 verification gate on `app_dir` and return structured report dict."""
    root = Path(app_dir).resolve()
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}

    check_data_and_contract(root, hard, warn, metrics, sealed_preholdout=sealed_preholdout)
    if stage == "cal":
        check_calibration_stage_deliverables(root, hard, warn, metrics)
        check_calibration_and_holdout(root, hard, warn, metrics, sealed_preholdout=sealed_preholdout, stage="cal")
        check_pivotal_targets(root, hard, warn, metrics, stage="cal", locked_contract_path=locked_contract_path)
        out_p = root / "v3_verify_cal_report.json"
    else:
        check_deliverables(root, hard, warn, metrics)
        check_invariants_and_policy(root, hard, warn, metrics)
        check_sensitivity_audit(root, hard, warn, metrics)
        if run_repro and (root / "model" / "reproduce.py").is_file() and (root / "output" / "scenarios.csv").is_file():
            check_offline_reproduction(
                root,
                hard,
                warn,
                metrics,
                timeout_s=repro_timeout_s,
                extra_pythonpath=extra_pythonpath,
                forbidden_roots=forbidden_roots,
            )
        check_calibration_and_holdout(root, hard, warn, metrics, sealed_preholdout=sealed_preholdout, stage="full")
        check_pivotal_targets(root, hard, warn, metrics, stage="full", locked_contract_path=locked_contract_path)
        check_claim_provenance(root, hard, warn, metrics, locked_contract_path=locked_contract_path)
        check_cross_file_parity(root, hard, warn, metrics)
        check_report_audit(root, hard, warn, metrics)
        out_p = root / "v3_verify_report.json"

    hard_codes = [classify_hard_failure_code(m) for m in hard]
    report = {
        "stage": stage,
        "ok": len(hard) == 0,
        "hard_failures": hard,
        "hard_codes": hard_codes,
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
