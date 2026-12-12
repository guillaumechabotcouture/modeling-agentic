"""Shared constants, failure-code taxonomy, safe path/manifest/holdout helpers for v3 verifier."""
from __future__ import annotations

import csv
import datetime
import fnmatch
import hashlib
import json
import math
import re
import statistics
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
    if "invalid ensemble_stacking count" in ml or "malformed ensemble_stacking" in ml:
        return "INVALID_STACKING_METADATA"
    if "degenerate rolling-origin stacking" in ml or "no usable rolling-origin folds" in ml:
        return "STACKING_COLLAPSE"
    if "posterior ess" in ml or "low posterior ess" in ml or "fold ess" in ml or "low deep-mode posterior ess" in ml:
        return "CONV_ESS"
    if "stage2a_status explicitly reports" in ml:
        return "STAGE2A_STATUS_NOT_READY"
    if "calibration_status explicitly reports" in ml or "reports degenerate=true" in ml:
        return "CALIBRATION_STATUS_FAILED"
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
    if "efficiency_frontier" in ml or "dominance contradiction" in ml:
        return "CEA_DOMINANCE_CONTRADICTION"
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


def _load_manifest_entries(man_p: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Parse data_collected/manifest.json into a normalized list of dataset dicts, or (None, error_msg)."""
    if not man_p.is_file():
        return None, "missing data_collected/manifest.json"
    if man_p.is_symlink():
        return None, "data_collected/manifest.json must not be a symlink"
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception as e:
        return None, f"data_collected/manifest.json invalid JSON: {e}"
    if isinstance(man, list):
        entries: Any = man
    elif isinstance(man, dict):
        entries = man.get("datasets") or man.get("files") or []
    else:
        return None, "data_collected/manifest.json must be a JSON object or list"
    if isinstance(entries, dict):
        entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
    if not isinstance(entries, list) or not entries:
        return None, "data_collected/manifest.json lists 0 primary datasets"
    return entries, None


def _collect_verified_manifest_files(app_dir: Path) -> tuple[set[str], set[str], set[str]]:
    """Return (verified_rel_paths, url_rel_paths, verified_urls) for disk+SHA-256 verified manifest entries."""
    verified_files: set[str] = set()
    url_files: set[str] = set()
    urls: set[str] = set()
    data_dir = app_dir / "data_collected"
    entries, err = _load_manifest_entries(data_dir / "manifest.json")
    if err or not entries:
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

