"""Shared constants, failure-code taxonomy, safe path/manifest/holdout helpers for v3 verifier."""
from __future__ import annotations

import csv
import datetime
import fnmatch
import hashlib
import json
import math
import re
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
    "net", "incremental", "inc", "delta", "diff", "change", "averted", "prevented", "avoided",
    "reduction", "saved", "savings", "nmb", "inmb", "icer", "roi", "gain", "excess", "shift",
    "bias", "residual", "error",
}
_SCEN_VALUE_COLS = {"point", "value", "median", "mean", "ci_low", "ci_high", "lower", "upper", "q025", "q975", "p025", "p975", "p50", "q50", "p95", "q95", "sd", "std", "se"}
_FORBIDDEN_CACHE_EXTS = {".pkl", ".pickle", ".npz", ".npy", ".joblib", ".h5", ".hdf5", ".rds", ".rdata"}
ANSWER_METADATA_KEYS = {
    "seed", "n_draws", "n_psa", "n_post", "n_init", "n_steps", "n_samples", "schema_version",
    "version", "year", "start_year", "end_year", "horizon_years", "horizon", "discount_rate",
    "ci_low", "ci_high", "lower", "upper", "q025", "q975", "p025", "p975", "p50", "q50", "p95", "q95",
    "sd", "std", "se", "n_obs", "n_rows", "n_params", "n_free_params", "n_train_obs",
    "ess", "rhat", "rhat_max", "pareto_k", "elapsed_sec", "runtime_s",
}
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
PMID_RE = re.compile(r"\bPMID[:\s#]*(\d{6,9})\b", re.IGNORECASE)
_PMCID_RE = re.compile(r"\b(PMC\d{4,10})\b", re.I)
HOLDOUT_SPLIT_ALIASES = frozenset({"holdout", "test", "validation", "oos"})
HOLDOUT_SPLIT_TOKENS = ("holdout", "test", "validation", "oos", "eval", "forecast")
CAVEAT_PUBLISHABLE_CODES = frozenset({"FIT_TRAIN_WAPE", "FIT_POOLED_TRAIN_WAPE", "FIT_ROLLING_WAPE", "FIT_AMPLITUDE_COLLAPSE", "FIT_NOISE_SPONGE", "PIVOTAL_TARGET_MISS"})
STRUCTURAL_REPAIR_CODES = frozenset({
    "CONV_RHAT", "CONV_ESS", "CONV_PARETO_K", "SURROGATE_FIDELITY", "NUM_STEP_HALVING", "COUPLING_FAIL", "SATURATION_RATIO",
    "POST_FREEZE_BOLTON", "TREATED_BILLED_MISMATCH",
    "FIT_ROLLING_COLLAPSE", "PIVOTAL_TARGET_MISS", "TAIL_EXPLOSION", "SOLVER_NON_CONSERVATION", "NEGATIVE_TRAIN_R2",
})
_RHAT_KEYS = frozenset({"rhat", "rhat_max", "r_hat", "r_hat_max", "psrf", "split_rhat", "gelman_rubin"})
_ESS_KEYS = frozenset({"ess", "posterior_ess", "effective_sample_size"})
_SYNTH_ESS_KEYS = frozenset({"min_rep_ess", "synthetic_recovery_ess", "recovery_min_ess"})
_FORK_STUDY_KEYS = frozenset({"invariant", "direction_invariant", "sign_holds", "flipped", "decision_flipped", "magnitude_sensitive"})
_FLIP_SUMMARY_KEYS = frozenset({"any_flip", "has_flip", "flipped", "decision_flipped", "n_flips", "count", "total", "flips", "claims"})
_FLIP_META_KEYS = frozenset({"forks", "strategies", "scenarios", "models", "hypotheses", "notes", "note", "details", "summary", "method", "wtp"})
_FIXED_INPUT_METRIC_TOKENS = frozenset({"price", "coverage", "uptake", "target", "discount", "wtp", "threshold", "population", "doses_purchased", "program_cost", "procurement_cost", "delivery_cost", "unit_cost", "budget"})
_PROB_SENS_TOKENS = ("psa", "paired_psa", "prcc", "evppi", "monte_carlo", "bootstrap", "structural_ensemble")
_DET_SENS_TOKENS = ("tornado", "one_way", "grid", "threshold", "price_surface", "budget_cap", "wtp_grid")
_LABEL_REF_RE = re.compile(r"\b(?:table|figure|fig\.?|section|sec\.?|stage|step|appendix|box|panel|eq\.?|equation)\s+\d+(?:\.\d+)*\b", re.I)
_CLAIM_EVIDENCE_FIELDS = ("source", "population", "denominator", "estimand", "validation")
_VALID_CLAIM_TYPES = frozenset({"empirical_forensic", "calibration_fit", "directional_policy", "quantitative_policy"})

_FAILURE_CODE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PIVOTAL_CHECKS_INVALID", ("pivotal_targets", "pivotal_target_checks.json", "altered observed_anchor", "invalid ci ordering", "non-finite modeled_point")),
    ("CLAIM_PROVENANCE_INVALID", ("claim_provenance.json", "claim_evidence.", "no citable origin", "unresolved bib_ref", "not found in data_collected/manifest.json", "claim_type altered")),
    ("DELIVERABLE_MISSING", ("missing required deliverable", "missing decision_contract", "required_deliverables artifact(s) missing")),
    ("INTERVENTION_CONTRACT_INVALID", ("intervention_contract_invalid", "intervention_contract.yaml")),
    ("TAIL_EXPLOSION", ("tail_explosion", "explosive predictive tail", "explosive tail")),
    ("SOLVER_NON_CONSERVATION", ("solver_non_conservation", "mass/population non-conservation", "conservation_ok", "conservation error")),
    ("NEGATIVE_TRAIN_R2", ("negative_train_r2", "negative training explained-variance", "negative train r2")),
    ("FIT_POOLED_TRAIN_WAPE", ("poor pooled primary training fit",)),
    ("FIT_TRAIN_WAPE", ("poor in-sample training fit", "panel-wide poor training fit")),
    ("FIT_ROLLING_WAPE", ("poor rolling-origin out-of-sample calibration", "catastrophic rolling-origin out-of-sample calibration")),
    ("FIT_ROLLING_COLLAPSE", ("rolling-origin forecast collapse",)),
    ("FIT_AMPLITUDE_COLLAPSE", ("flat-line / amplitude-collapse", "panel-wide amplitude collapse")),
    ("FIT_NOISE_SPONGE", ("over-inflated predictive noise band", "panel-wide over-inflated predictive noise")),
    ("CONV_RHAT", ("r-hat", "rhat", "psrf", "non-converged posterior")),
    ("INVALID_STACKING_METADATA", ("invalid ensemble_stacking count", "malformed ensemble_stacking")),
    ("STACKING_COLLAPSE", ("degenerate rolling-origin stacking", "no usable rolling-origin folds")),
    ("CONV_ESS", ("posterior ess", "low posterior ess", "fold ess", "low deep-mode posterior ess", "synthetic-recovery ess", "synthetic-recovery posterior")),
    ("STAGE2A_STATUS_NOT_READY", ("stage2a_status explicitly reports", "stage2a_verdict explicitly reports", "calibration_verdict explicitly reports")),
    ("CALIBRATION_STATUS_FAILED", ("calibration_status explicitly reports", "reports degenerate=true")),
    ("CONV_PARETO_K", ("pareto_k",)),
    ("SURROGATE_FIDELITY", ("surrogate_fidelity", "surrogate calibration", "surrogate fidelity")),
    ("NUM_STEP_HALVING", ("step-halving", "numerical_integrity", "discretization")),
    ("CEA_DOMINANCE_CONTRADICTION", ("efficiency_frontier", "dominance contradiction")),
    ("POLICY_RECOMMENDATION_WITHHELD_BREACH", ("policy_recommendation_withheld_breach",)),
    ("POST_FREEZE_BOLTON", ("post_freeze_bolton", "post-freeze epidemiological bolt-on", "post-freeze operator split", "monkey-patch", "in_frozen_engine=false")),
    ("TREATED_BILLED_MISMATCH", ("treated_billed_mismatch",)),
    ("COUPLING_FAIL", ("coupling",)),
    ("SATURATION_RATIO", ("saturation",)),
    ("SPEC_NOT_JSON_SAFE", ("not json-serializable", "non-json-serializable")),
    ("ECON_RATIO_EXTREME", ("ppp/usd", "conversion ratio")),
    ("PHYS_BOUND_VIOLATION", ("physical bound", "exceeds comparator baseline")),
    ("K1_ENSEMBLE_MISLABEL", ("single-survivor", "k=1", "ensemble_mode")),
    ("PIVOTAL_TARGET_MISS", ("pivotal target",)),
    ("HOLDOUT_LOOKS_MISMATCH", ("holdout_looks", "sealed holdout", "untouched/unseen", "scored-once", "scored once", "predictions_unchanged=false")),
    ("BIBLIOGRAPHY_POST_CUTOFF", ("post-cutoff entry", "post-cutoff entries")),
    ("REPRO_FAIL", ("reproduce.py",)),
)


_KNOWN_FAILURE_CODES = frozenset(
    {code for code, _ in _FAILURE_CODE_RULES}
    | set(STRUCTURAL_REPAIR_CODES)
    | set(CAVEAT_PUBLISHABLE_CODES)
    | {"POLICY_RECOMMENDATION_WITHHELD_BREACH", "SURROGATE_FIDELITY", "UQ_DEGENERATE_INTERVAL", "SENS_LOW_DRAWS"}
)
_EXPLICIT_CODE_PREFIX_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,}):")


def classify_hard_failure_code(msg: str) -> str:
    """Deterministic failure-code classifier (checks explicit CODE: prefixes before free-text tails)."""
    raw = str(msg or "").strip()
    if (m := _EXPLICIT_CODE_PREFIX_RE.match(raw)) and m.group(1) in _KNOWN_FAILURE_CODES:
        return m.group(1)
    ml = raw.lower()
    if any(t in ml for t in ("scored once", "scored-once", "untouched/unseen", "single-look", "holdout_looks", "predictions_unchanged=false")):
        return "HOLDOUT_LOOKS_MISMATCH"
    if ml.startswith(("clean-room offline reproduce.py", "offline reproduce.py")) or "reproduce.py" in ml.split(":", 1)[0]:
        return "REPRO_FAIL"
    for code, toks in _FAILURE_CODE_RULES[:3]:
        if any(t in ml for t in toks):
            return code
    if ml.startswith("pivotal target '"):
        return "PIVOTAL_TARGET_MISS"
    for code, toks in _FAILURE_CODE_RULES[3:]:
        if any(t in ml for t in toks):
            return code
    if "degenerate" in ml and "ci" in ml:
        return "UQ_DEGENERATE_INTERVAL"
    return "SENS_LOW_DRAWS" if ("sensitivity" in ml and "draw" in ml) else "OTHER_HARD_FAILURE"


def _validate_json_safe_tree(obj: Any, *, _seen: set[int] | None = None, _path: str = "$") -> list[str]:
    seen = _seen if _seen is not None else set()
    if obj is None or isinstance(obj, (bool, str, int)):
        return []
    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [f"{_path}: non-finite float {obj!r}"]
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return [f"{_path}: unquoted YAML date/datetime {obj.isoformat()!r} (quote ISO dates as strings)"]
    if id(obj) in seen:
        return [f"{_path}: cyclic YAML alias detected"]
    if not isinstance(obj, (dict, list, tuple)):
        return [f"{_path}: non-JSON-serializable type {type(obj).__name__}"]
    errs: list[str] = []
    seen.add(id(obj))
    try:
        for k, v in (obj.items() if isinstance(obj, dict) else enumerate(obj)):
            if isinstance(obj, dict) and not isinstance(k, str):
                errs.append(f"{_path}: non-string mapping key {k!r} ({type(k).__name__})")
            errs.extend(_validate_json_safe_tree(v, _seen=seen, _path=f"{_path}.{k}" if isinstance(obj, dict) else f"{_path}[{k}]"))
            if len(errs) >= 6:
                break
    finally:
        seen.discard(id(obj))
    return errs


def _safe_read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if (path.is_file() and not path.is_symlink() and path.stat().st_size > 0) else None
    except Exception:
        return None


def _safe_read_yaml(path: Path) -> Any | None:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) if (path.is_file() and not path.is_symlink() and path.stat().st_size > 0) else None
    except Exception:
        return None


def _detect_workspace_v352(app_dir: Path) -> bool:
    for mp in (app_dir / "v3_run_meta.json", app_dir / "output" / "holdout_seal_audit.json"):
        if isinstance(doc := _safe_read_json(mp), dict):
            parts = [int(x) for x in re.findall(r"\d+", str(doc.get("version") or doc.get("schema_version") or ""))[:3]]
            if len(parts) >= 3 and tuple(parts) >= (3, 5, 2):
                return True
    return False


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            return float(val)
        except OverflowError:
            return None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("na", "n/a", "nan", "none", "null", "—", "-"):
        return None
    try:
        return float(s)
    except (ValueError, OverflowError):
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
    toks = _metric_tokens(metric)
    return bool(toks & BURDEN_COUNT_TOKENS) and not bool(toks & EXPLICIT_SIGNED_TOKENS)


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _normalize_rel_data_path(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    p = Path(raw.strip().replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        return None
    parts = [pt for pt in p.parts if pt not in ("", ".")]
    if parts and parts[0] == "data_collected":
        parts = parts[1:]
    return Path(*parts).as_posix() if parts else None


def _matches_seal_quarantine(rel_path: str, doc: dict[str, Any]) -> bool:
    if not isinstance(seal := doc.get("holdout_seal"), dict):
        return False
    raws = list(seal.get("withhold_files") or []) + [r.get("glob") for r in (seal.get("rules") or []) if isinstance(r, dict)]
    return any(fnmatch.fnmatch(rel_path, p) or rel_path == p for p in (_normalize_rel_data_path(x) for x in raws) if p)


def _load_manifest_entries(man_p: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not man_p.is_file():
        return None, "missing data_collected/manifest.json"
    if man_p.is_symlink():
        return None, "data_collected/manifest.json must not be a symlink"
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception as e:
        return None, f"data_collected/manifest.json invalid JSON: {e}"
    entries = man if isinstance(man, list) else (man.get("datasets") or man.get("files") or []) if isinstance(man, dict) else None
    if entries is None:
        return None, "data_collected/manifest.json must be a JSON object or list"
    if isinstance(entries, dict):
        entries = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
    return (entries, None) if (isinstance(entries, list) and entries) else (None, "data_collected/manifest.json lists 0 primary datasets")


def _is_valid_local_source_url(raw_url: str) -> bool:
    if not raw_url.startswith("local://"):
        return False
    rest = raw_url[len("local://"):].strip()
    if not rest or rest.startswith("/") or "\\" in rest or "\x00" in rest:
        return False
    parts = [p for p in rest.split("/") if p]
    return bool(parts) and not any(p in (".", "..") for p in parts)


def _verify_manifest_files(app_dir: Path, hard: list[str] | None = None) -> tuple[set[str], set[str], set[str], str | None]:
    verified, url_files, urls = set(), set(), set()
    data_dir = app_dir / "data_collected"
    entries, err = _load_manifest_entries(data_dir / "manifest.json")
    if err or not entries:
        return verified, url_files, urls, err or "data_collected/manifest.json lists 0 primary datasets"
    data_root = data_dir.resolve()
    def _fail(msg: str) -> None:
        if hard is not None:
            hard.append(msg)
    for item in entries:
        if not isinstance(item, dict) or not (fn := item.get("filename") or item.get("path") or item.get("file")):
            continue
        fn_s = str(fn).strip()
        if not (norm := _normalize_rel_data_path(fn_s)):
            _fail(f"manifest dataset path must be relative to data_collected/ without '..': {fn_s}")
            continue
        fp = data_root / norm
        if fp.is_symlink():
            _fail(f"manifest dataset must not be a symlink: {fn_s}")
            continue
        try:
            fp_res = fp.resolve()
        except OSError:
            _fail(f"manifest dataset unresolvable: {fn_s}")
            continue
        if fp_res != data_root and data_root not in fp_res.parents:
            _fail(f"manifest dataset escapes data_collected/: {fn_s}")
            continue
        if not fp_res.is_file() or fp_res.stat().st_size == 0:
            _fail(f"manifest dataset {'is empty (0 bytes)' if fp_res.is_file() else 'missing on disk'}: {fn_s}")
            continue
        exp_sha = str(item.get("sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
            _fail(f"manifest entry missing valid 64-hex sha256 for {fn_s}")
            continue
        if (got_sha := _sha256(fp_res)) != exp_sha:
            _fail(f"SHA-256 mismatch for {fn_s} (manifest={exp_sha[:12]}, disk={got_sha[:12]})")
            continue
        rel = fp_res.relative_to(data_root).as_posix()
        verified.add(rel)
        raw_url = str(item.get("source_url") or item.get("url") or "").strip()
        if raw_url.startswith(("http://", "https://")) or _is_valid_local_source_url(raw_url):
            url_files.add(rel)
            urls.add(raw_url.rstrip("/").lower())
    return verified, url_files, urls, None


def _collect_verified_manifest_files(app_dir: Path) -> tuple[set[str], set[str], set[str]]:
    return _verify_manifest_files(app_dir)[:3]


def _merge_fork_entry(dst: dict[str, Any] | None, src: dict[str, Any]) -> dict[str, Any]:
    if not dst:
        return dict(src)
    flipped = bool(dst.get("flipped") or src.get("flipped"))
    mag = bool(dst.get("magnitude_sensitive") or src.get("magnitude_sensitive"))
    out: dict[str, Any] = {"flipped": flipped, "magnitude_sensitive": mag}
    for k in ("invariant", "direction_invariant"):
        if flipped:
            out[k] = False
        else:
            vals = [v for v in (dst.get(k), src.get(k)) if isinstance(v, bool)]
            if vals:
                out[k] = all(vals)
    return out


def _norm_fork_item(val: Any) -> dict[str, Any] | None:
    if isinstance(val, bool):
        return {"invariant": val, "direction_invariant": val, "flipped": not val, "magnitude_sensitive": False}
    if not isinstance(val, dict):
        return None
    inv = val["invariant"] if isinstance(val.get("invariant"), bool) else None
    dinv = val["direction_invariant"] if isinstance(val.get("direction_invariant"), bool) else (val["sign_holds"] if isinstance(val.get("sign_holds"), bool) else inv)
    flipped, mag = bool(val.get("flipped") or val.get("decision_flipped")), bool(val.get("magnitude_sensitive"))
    if inv is None and dinv is None and not flipped and not mag:
        return None
    out: dict[str, Any] = {"flipped": flipped, "magnitude_sensitive": mag}
    if inv is not None:
        out["invariant"] = inv
    if dinv is not None:
        out["direction_invariant"] = dinv
    return out


def _flip_to_entry(val: Any, *, allow_list: bool = True) -> dict[str, Any] | None:
    if isinstance(val, bool):
        return {"invariant": not val, "direction_invariant": not val, "flipped": val, "magnitude_sensitive": False}
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        fl = float(val) > 0.0
        return {"invariant": not fl, "direction_invariant": not fl, "flipped": fl, "magnitude_sensitive": False}
    if allow_list and isinstance(val, list):
        fl = len(val) > 0
        return {"invariant": not fl, "direction_invariant": not fl, "flipped": fl, "magnitude_sensitive": False}
    if isinstance(val, dict):
        if (ent := _norm_fork_item(val)):
            return ent
        for bk in ("any_flip", "has_flip"):
            if isinstance(val.get(bk), bool):
                fl = val[bk]
                return {"invariant": not fl, "direction_invariant": not fl, "flipped": fl, "magnitude_sensitive": False}
        for nk in ("n_flips", "count", "total"):
            if (fv := _to_float(val.get(nk))) is not None and math.isfinite(fv):
                fl = fv > 0.0
                return {"invariant": not fl, "direction_invariant": not fl, "flipped": fl, "magnitude_sensitive": False}
    return None


def _collect_fork_invariance(doc: Any, metrics: dict[str, Any]) -> None:
    """Extract fork_invariance / decision_flips / unanimous_fork_concordance into metrics['fork_invariance']."""
    if not isinstance(doc, dict):
        return
    existing = metrics.get("fork_invariance") if isinstance(metrics.get("fork_invariance"), dict) else {}
    study = _norm_fork_item(existing) if any(k in _FORK_STUDY_KEYS for k in existing) else None
    per_claim: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in existing.items() if k not in _FORK_STUDY_KEYS and isinstance(v, dict)
    }

    def _add_study(ent: dict[str, Any] | None) -> None:
        nonlocal study
        if ent:
            study = _merge_fork_entry(study, ent)

    def _add_claim(cid: str, ent: dict[str, Any] | None) -> None:
        if cid and ent:
            per_claim[cid] = _merge_fork_entry(per_claim.get(cid), ent)

    def _walk(obj: Any) -> None:
        if isinstance(obj, list):
            for it in obj[:30]:
                if isinstance(it, dict):
                    _walk(it)
            return
        if not isinstance(obj, dict):
            return
        if obj.get("discarded") is True or str(obj.get("status") or "").strip().lower() in ("discarded", "excluded", "warmup"):
            return
        if "fork_invariance" in obj:
            fi = obj["fork_invariance"]
            if isinstance(fi, bool):
                _add_study(_norm_fork_item(fi))
            elif isinstance(fi, dict):
                if any(k in _FORK_STUDY_KEYS for k in fi):
                    _add_study(_norm_fork_item(fi))
                for ck, cv in fi.items():
                    if ck not in _FORK_STUDY_KEYS:
                        _add_claim(str(ck), _norm_fork_item(cv))
        for dk in ("decision_flips", "decision_flip"):
            if dk not in obj:
                continue
            df = obj[dk]
            if isinstance(df, dict):
                if any(k in _FLIP_SUMMARY_KEYS or k in _FORK_STUDY_KEYS for k in df):
                    _add_study(_flip_to_entry(df, allow_list=False))
                    if isinstance(df.get("flips"), list):
                        for it in df["flips"]:
                            if isinstance(it, dict) and (cid := str(it.get("claim") or it.get("claim_id") or "").strip()):
                                _add_claim(cid, _flip_to_entry(True))
                    if isinstance(df.get("claims"), dict):
                        for ck, cv in df["claims"].items():
                            _add_claim(str(ck), _flip_to_entry(cv, allow_list=False))
                for ck, cv in df.items():
                    ckl = str(ck).strip().lower()
                    if ckl not in _FLIP_SUMMARY_KEYS and ckl not in _FORK_STUDY_KEYS and ckl not in _FLIP_META_KEYS:
                        _add_claim(str(ck), _flip_to_entry(cv, allow_list=False))
            elif isinstance(df, list):
                # Sensitivity flip registers list stress-test thresholds; only map items explicitly tagged to a claim_id.
                for it in df:
                    if isinstance(it, dict) and (cid := str(it.get("claim") or it.get("claim_id") or "").strip()):
                        _add_claim(cid, _flip_to_entry(True))
            else:
                _add_study(_flip_to_entry(df, allow_list=False))
        if isinstance(obj.get("unanimous_fork_concordance"), bool):
            _add_study(_norm_fork_item(obj["unanimous_fork_concordance"]))
        for k, v in obj.items():
            kl = str(k).lower()
            if kl not in (
                "fork_invariance", "decision_flips", "decision_flip", "compute_telemetry", "priors",
                "fixed_parameters", "stages", "holdout_eval", "holdout_evaluation", "trial_replay",
                "trial_replays", "rct_replay", "rct_replays", "rct_validation", "rct_evaluation",
                "prospective_eval", "prospective_replay", "unblinded_eval", "unblinded_replay",
                "empirical_benchmarks",
            ) and isinstance(v, (dict, list)):
                _walk(v)

    _walk(doc)
    merged: dict[str, Any] = {}
    if study:
        merged.update(study)
    merged.update(per_claim)
    if merged:
        metrics["fork_invariance"] = merged


def _read_holdout_audit_state(app_dir: Path) -> tuple[int, str, str]:
    n_ho, seal_st, pre_st = 0, "", ""
    if isinstance(sa := _safe_read_json(app_dir / "output" / "holdout_seal_audit.json"), dict):
        if (hl := _to_float(sa.get("holdout_looks"))) is not None and math.isfinite(hl):
            n_ho = max(n_ho, int(hl))
        seal_st, pre_st = str(sa.get("seal_status") or "").strip().lower(), str(sa.get("pre_unlock_seal_status") or "").strip().lower()
    for lp in (app_dir / "model" / "holdout_evaluations_log.json", app_dir / "output" / "holdout_evaluations_log.json"):
        obj = _safe_read_json(lp)
        if isinstance(obj, list):
            n_ho = max(n_ho, len(obj))
        elif isinstance(obj, dict):
            n_ho = max([n_ho] + [len(obj[k]) for k in ("evaluations", "entries", "looks", "history") if isinstance(obj.get(k), list)])
            if (nl := _to_float(obj.get("n_looks") or obj.get("count") or obj.get("holdout_looks"))) is not None and math.isfinite(nl):
                n_ho = max(n_ho, int(nl))
    return n_ho, seal_st, pre_st


_HO_CTX_PAT = r"(?:holdout|held[- ]out|out[- ]of[- ]sample|validation|test[- ]set)"
_ONCE_VERB_PAT = r"(?<!not\s)(?<!no\s)(?<!longer\s)\b(?:scored|evaluated|assessed|checked)\s+once\b"
_UNTOUCHED_HOLDOUT_RE = re.compile(
    r"(?<!not\s)(?<!no\s)(?<!longer\s)\b(?:strictly\s+)?(?:untouched|never\s+inspected|strictly\s+unseen|physically\s+sealed|single[- ]look\s+sealed)\s+(?:\S+\s+){0,3}holdout\b"
    r"|\bholdout\b(?:\s+(?!not\b|no\s+longer\b)\S+){0,4}\s+(?:remained\s+|stayed\s+|kept\s+|strictly\s+)?(?:untouched|unseen|never\s+inspected)\b"
    rf"|{_HO_CTX_PAT}[^.\n]{{0,80}}{_ONCE_VERB_PAT}|#{{1,6}}[^\n]*{_HO_CTX_PAT}[^\n]*\n[^\n]{{0,60}}{_ONCE_VERB_PAT}|{_ONCE_VERB_PAT}[^.\n]{{0,80}}{_HO_CTX_PAT}"
    r"|(?<!not\s)(?<!no\s)(?<!longer\s)\b(?:single|one)[- ]look\s+(?:holdout|validation|evaluation|scoring|log|audit)\b",
    re.I,
)
