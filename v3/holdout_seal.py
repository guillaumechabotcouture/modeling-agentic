"""Transactional, host-managed pre-holdout data seal, single-look freeze, and exposure ledger."""
from __future__ import annotations

import csv, datetime, errno, fnmatch, hashlib, io, json, os, re, shutil, tempfile, time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import yaml

from v3._contract_utils import (
    EXPLICIT_HOLDOUT_TOKENS as _EXPLICIT_HOLDOUT_TOKENS,
    FIT_CSV_ALIASES as _FIT_CSV_ALIASES,
    HOLDOUT_SPLITS as _HOLDOUT_SPLITS,
    PREHOLDOUT_SPLITS as _PREHOLDOUT_SPLITS,
    is_holdout_fit_split as _is_holdout_fit_split,
    row_ci_str_lower as _fit_row_ci,
    sha256_file as _sha256_file,
)

_YEAR_ONLY_RE = re.compile(r"^(19\d{2}|20\d{2}|21[0-4]\d|2150)$")
_YMD_RE = re.compile(r"^(19\d{2}|20\d{2}|21[0-4]\d|2150)[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$")
_YM_RE = re.compile(r"^(19\d{2}|20\d{2}|21[0-4]\d|2150)[-/](\d{1,2})$")
_DMY_MDY_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](19\d{2}|20\d{2}|21[0-4]\d|2150)$")
_LEADING_ZERO_INT_RE = re.compile(r"^[+-]?0\d+$")
_YAML_LEGACY_OCTAL_RE = re.compile(r"^[+-]?0[0-7_]+$")
_STRICT_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_NONFINITE_STR_RE = re.compile(r"^[+-]?(?:nan|snan|inf|infinity)$", re.I)
_TEMPORAL_COL_RE = re.compile(r"(?:^|_)(?:year|yr|date|period|epi_?year)(?:$|_)", re.I)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys and prevents lossy float/octal coercions."""


def _check_mapping_node_unique_keys(
    loader: _UniqueKeySafeLoader, node: yaml.MappingNode, *, deep: bool = False, _seen: set[int] | None = None
) -> None:
    checked = getattr(loader, "_checked_unique_nodes", None)
    if checked is None:
        checked = set()
        setattr(loader, "_checked_unique_nodes", checked)
    nid = id(node)
    if nid in checked:
        return
    seen = set() if _seen is None else _seen
    if nid in seen:
        return
    seen.add(nid)
    try:
        explicit_keys: set[Any] = set()
        seen_merge = False
        for key_node, val_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                if seen_merge:
                    raise ValueError("Duplicate YAML merge key '<<'")
                seen_merge = True
                if isinstance(val_node, yaml.MappingNode):
                    _check_mapping_node_unique_keys(loader, val_node, deep=deep, _seen=seen)
                elif isinstance(val_node, yaml.SequenceNode):
                    for sub in val_node.value:
                        if isinstance(sub, yaml.MappingNode):
                            _check_mapping_node_unique_keys(loader, sub, deep=deep, _seen=seen)
                continue
            ek = loader.construct_object(key_node, deep=deep)
            try:
                seen_ek = ek in explicit_keys
            except TypeError as exc:
                raise ValueError(f"Unhashable YAML mapping key {ek!r}") from exc
            if seen_ek:
                raise ValueError(f"Duplicate YAML mapping key {ek!r}")
            explicit_keys.add(ek)
        checked.add(nid)
    finally:
        seen.discard(nid)


def _construct_unique_mapping(loader: _UniqueKeySafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    _check_mapping_node_unique_keys(loader, node, deep=deep)
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


def _construct_exact_yaml_int(loader: _UniqueKeySafeLoader, node: yaml.ScalarNode) -> int | str:
    raw = str(node.value).strip()
    if _YAML_LEGACY_OCTAL_RE.match(raw):
        return raw
    if "_" in raw and not re.match(r"^[+-]?\d+(?:_\d+)*$", raw):
        return raw
    return loader.construct_yaml_int(node)


_VALID_FLOAT_UNDERSCORE_RE = re.compile(
    r"^[+-]?(?:\d+(?:_\d+)*(?:\.\d+(?:_\d+)*)?|\.\d+(?:_\d+)*)(?:[eE][+-]?\d+(?:_\d+)*)?$"
)


def _construct_exact_yaml_float(loader: _UniqueKeySafeLoader, node: yaml.ScalarNode) -> float | str:
    raw = str(node.value).strip()
    if "_" in raw and not _VALID_FLOAT_UNDERSCORE_RE.match(raw):
        return raw
    fv = loader.construct_yaml_float(node)
    raw_clean = raw.replace("_", "")
    if not _STRICT_DECIMAL_RE.match(raw_clean):
        return fv
    try:
        dv = Decimal(raw_clean)
    except (InvalidOperation, ValueError):
        return raw_clean
    if not dv.is_finite():
        return fv
    if not (isinstance(fv, float) and fv == fv and abs(fv) != float("inf")) or Decimal(str(fv)) != dv:
        return raw_clean
    return fv


_UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)
_UniqueKeySafeLoader.add_constructor("tag:yaml.org,2002:int", _construct_exact_yaml_int)
_UniqueKeySafeLoader.add_constructor("tag:yaml.org,2002:float", _construct_exact_yaml_float)


def _load_yaml_strict_unique(text: str) -> Any:
    return yaml.load(text, Loader=_UniqueKeySafeLoader)


def _validate_seal_cfg_tree(obj: Any, *, _seen: set[int] | None = None, _path: str = "holdout_seal") -> list[str]:
    """Ensure `holdout_seal` config is acyclic and contains only JSON/YAML-safe types."""
    if obj is None or isinstance(obj, (bool, str, int, datetime.date, datetime.datetime)):
        return []
    if isinstance(obj, float):
        return [] if (obj == obj and abs(obj) != float("inf")) else [f"{_path}: non-finite float {obj!r}"]
    if not isinstance(obj, (dict, list, tuple)):
        return [f"{_path}: unsupported config type {type(obj).__name__}"]
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return [f"{_path}: cyclic YAML alias detected"]
    errs: list[str] = []
    seen.add(oid)
    try:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if not isinstance(k, str):
                    errs.append(f"{_path}: non-string mapping key {k!r} ({type(k).__name__})")
                errs.extend(_validate_seal_cfg_tree(v, _seen=seen, _path=f"{_path}.{k}"))
                if len(errs) >= 8:
                    break
        else:
            for i, v in enumerate(obj):
                errs.extend(_validate_seal_cfg_tree(v, _seen=seen, _path=f"{_path}[{i}]"))
                if len(errs) >= 8:
                    break
    finally:
        seen.discard(oid)
    return errs

_NON_CAL_EXACT = frozenset("reproduce.py figures.py plots.py policy.py report.py scenarios.py score_holdout.py probe.py coupling_probe.py sensitivity.py economics.py cea.py bibliography.py make_brief.py brief.py build_brief.py schematic.py".split())
_NON_CAL_PREFIXES = ("acquisition/", "plot_", "report_", "policy_", "scenario_", "scenarios_", "score_holdout_", "stage1_", "stage2b_", "fig_", "figure_", "figures_", "sensitivity_", "cea_", "economics_", "brief_", "make_", "table_", "tables_", "dashboard_")
_NON_CAL_PY_SUFS = ("_probe.py", "_sensitivity.py", "_cea.py", "_economics.py", "_figures.py", "_plots.py", "_report.py")
_NON_CAL_SUFS = (".md", ".png", ".pdf", ".txt", ".log")
_NON_CAL_FIG_RE = re.compile(r"^fig\d+[_-]")
_NEW_CAL_MOD_RE = re.compile(r"(?:calibrat|engine|refit|(?:^|_)fit|posterior|sampler|likelihood|mcmc|(?<![a-z])smc(?![a-z])|(?<![a-z])amis(?![a-z]))", re.I)

_CAL_HOLDOUT_RE = re.compile(r"(?:^|_)(?:holdout|held_?out|post_?unlock|post_?freeze|sealed_?eval|oos_?final|stage2b)(?:$|_)")
_CAL_PREHOLDOUT_RE = re.compile(r"(?:^|_)(?:pre_?holdout|pre_?unlock)(?:$|_)")
_CAL_POST_META_RE = re.compile(r"(?:^|_)(?:oos|policy_gate|policy_admitted|verified_at|verified_utc|verifier|seal_status|holdout_looks)(?:$|_)")
_CAL_EPHEMERAL_RE = re.compile(r"(?:^|_)(?:wall_s|runtime|elapsed)(?:$|_)")
_CAL_PREHOLDOUT_CV_RE = re.compile(r"(?:^|_)(?:rolling|cross_?val|backtest\d*|pre_?holdout|pre_?unlock|train|training|in_?sample|cv\d*|fold\d*|folds)(?:$|_)")
_CAL_FAILURE_STATUS_RE = re.compile(r"(?:fail|error|diverg|reject|block|invalid|unconverg|broken|abort|not_ready|incomplete)", re.I)
_CAL_CORE_PHRASE_RE = re.compile(r"(?:^|_)(?:log_lik|log_likelihood|r_hat|pareto_k|calibration_status|effective_sample_size|loo_cv|psis_loo)(?:$|_)")
_CAL_PROTECTED_PHRASE_RE = re.compile(r"(?:^|_)(?:log_lik|log_likelihood|loo_cv|psis_loo)(?:$|_)")

_CAL_TOP_EPHEMERAL = frozenset(("stage", "phase"))
_CAL_TOP_META = frozenset(("status", "notes", "caveats", "warnings"))
_CAL_TEXT_META = frozenset("notes caveats warnings reason reasons blocking_reasons message".split())
_CAL_EPHEMERAL_KEYS = frozenset("timestamp generated_at generated_utc generated_unix updated_at updated_utc created_at created_utc wall_seconds runtime_seconds elapsed_seconds timing_seconds evaluation_timestamp".split())
_CAL_POST_META_KEYS = frozenset(
    "ready_for_policy_runs acceptance_gates_cleared gates_cleared policy_admitted admitted_for_policy policy_gate "
    "policy_gate_reason policy_ready policy_status stage2b_status stage2b_summary stage2b_metrics stage2b_exit stage2a_exit "
    "holdout_verified_at holdout_metrics holdout_summary holdout_looks seal_status pre_unlock_seal_status verification_status "
    "verification_summary verifier_status verifier_ok verified_at verified_utc audit_status audit_summary gate_status gate_reason stage_status exit_status run_status".split()
)
_CAL_EPHEMERAL_SUBSTRS = ("wall_sec", "wall_time", "runtime_s", "runtime_sec", "elapsed_s", "elapsed_sec", "elapsed_time", "timing_s", "timing_sec", "timing_ms", "run_timing", "stage_timing", "sec_per_", "timestamp", "generated_at", "generated_utc", "updated_at", "updated_utc", "created_at", "created_utc", "verified_at", "verified_utc", "_utc")
_CAL_PROTECTED_TOKENS = frozenset("fitted posterior posteriors param params parameter parameters prior priors likelihood likelihoods loglik elpd waic loo draws draw samples sample trace traces chain chains theta smc mcmc amis mle coef coefs coefficient coefficients hyperparam hyperparams hyperparameter hyperparameters".split())
_CAL_CORE_TOKENS = _CAL_PROTECTED_TOKENS | frozenset("sampler samplers ess rhat pareto train training rolling stacking hypothesis hypotheses weight weights refit".split())
_STATUS_PARENT_META = frozenset("status reason reasons blocking_reasons message notes caveats warnings admitted completed".split())
_POST_UNLOCK_ADDONS = frozenset((
    "empirical_benchmarks", "trial_replay", "trial_replays", "rct_replay", "rct_replays",
    "rct_validation", "rct_evaluation", "rct_confrontation", "holdout_eval", "holdout_evaluation",
    "prospective_eval", "prospective_evaluation", "prospective_replay",
    "unblinded_eval", "unblinded_replay",
))
# Canonical replay-only subtrees excluded by verifier convergence & fork-invariance scanners
_REPLAY_ECHO_SUBTREES = frozenset((
    "holdout", "holdout_eval", "holdout_evaluation", "holdout_summary", "holdout_metrics", "holdout_results",
    "trial_replay", "trial_replays", "rct_replay", "rct_replays",
    "rct_validation", "rct_evaluation", "rct_confrontation",
    "prospective_eval", "prospective_evaluation", "prospective_replay",
    "unblinded_eval", "unblinded_replay", "empirical_benchmarks", "external_validation",
))
_POST_UNLOCK_ADDON_RE = re.compile(
    r"^(?:empirical_benchmarks|"
    r"(?:holdout|held_?out|trial|rct|prospective|unblinded|external|out_of_sample|oos|post_?unlock)_"
    r"(?:eval|evaluation|replay|replays|validation|confrontation|benchmark|benchmarks|results|scoring|metrics|summary|check|checks)s?)$"
)
_STANDALONE_REPLAY_JSON_RE = re.compile(
    r"^(?:holdout_eval|trial_replay|rct_replay|prospective_eval|unblinded_eval)[a-z0-9_-]*\.json$"
)
_STATE_IMG_DOC_SUFS = (".png", ".pdf", ".svg", ".jpg", ".jpeg", ".md", ".txt", ".log", ".html", ".geojson", ".topojson", ".docx")
_STATE_BIN_SUFS = (".npz", ".npy", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".hdf5", ".nc", ".rds", ".rdata")
_STATE_TOKENS = frozenset("posterior posteriors param params parameter parameters draws trace traces samples fit_state frozen theta smc mcmc amis laplace mle chains loglik log_lik refit stacking".split())
_STATE_SUBSTRS = ("posterior", "mcmc", "draws", "chains", "trace", "stacking")
_STATE_COMPOUND = ("fit_state", "calibration_state", "cal_state", "model_state", "frozen_")
_BENIGN_HOLDOUT_COUNT_RE = re.compile(
    r"^(?:(?:holdout|trial|rct|replay|prospective|unblinded|eval|ppc|mc)_)*"
    r"(?:n|num)_[a-z0-9_]*?(?:draws|samples|sample_points)(?:_per_[a-z0-9_]+|_used|_evaluated|_scored)?$"
    r"|^(?:posterior_|ppc_|mc_|eval_|holdout_|trial_|rct_|replay_|prospective_|control_|intervention_|arm_)?(?:draw|draws|sample|samples)_(?:count|size|used|evaluated|scored|per_[a-z0-9_]+)$"
    r"|^(?:(?:holdout|trial|rct|replay|prospective|control|intervention|arm|eval|cohort|study|total|per_arm)_)?sample_size$"
)
_BENIGN_HOLDOUT_PPC_RE = re.compile(
    r"^(?:(?:holdout|held_?out|trial|rct|prospective|unblinded)_)?(?:posterior_predictive|ppc)"
    r"(?:_(?:coverage|ci_coverage|interval_coverage|wape|wis|log_wis|crps|rmse|mae|mape|bias|calibration|check|checks|summary|metrics|score|scores|sharpness|pit|n_rows|n_in_ci|n_total|width|interval_width|note|notes|median|mean|sd|std|ci|95_?ci|90_?ci|50_?ci|ci_low|ci_high|lower|upper|lo|hi|q025|q05|q25|q50|q75|q95|q975|p025|p05|p25|p50|p75|p95|p975|pred|preds|prediction|predictions|forecast|forecasts|point|value|rr|ve|irr|hr|or|cases|deaths|cfr|ifr|incidence|prevalence|positivity)(?:_(?:median|mean|sd|std|ci|95_?ci|90_?ci|low|high|lower|upper|lo|hi|q025|q05|q50|q95|q975|p025|p05|p50|p95|p975|\d+))?)?$"
)
_POSTERIOR_PARAM_STEM_BLOCK = frozenset({
    "beta", "gamma", "sigma", "rho", "alpha", "kappa", "theta", "delta", "mu", "nu", "tau", "phi", "psi", "omega",
    "r0", "rt", "reff", "updated", "revised", "adjusted", "new", "recalibrated", "reestimated", "retuned",
    "param", "params", "parameter", "parameters", "fitted", "loglik", "elpd", "waic",
})
_BENIGN_HOLDOUT_FORECAST_SCALAR_RE = re.compile(
    r"^(?:(?:[a-z0-9_]+_)?posterior_(?:(?:median|mean|sd|std|se|ci_low|ci_high|ci_lo|ci_hi|lower|upper|lo|hi|q\d+|p\d+)_[a-z0-9_]+"
    r"|(?:ci_low|ci_high|ci_lo|ci_hi|q025|q05|q25|q50|q75|q95|q975|p025|p05|p25|p50|p75|p95|p975))"
    r"|[a-z0-9_]+_posterior_(?:median|mean|sd|std|se|ci_low|ci_high|ci_lo|ci_hi|lower|upper|lo|hi|q\d+|p\d+))$"
)
_BENIGN_HOLDOUT_FORECAST_CI_RE = re.compile(
    r"^(?:(?:[a-z0-9_]+_)?posterior_(?:(?:ci|95_?ci|90_?ci|50_?ci|ci_?95|ci_?90|ci_?50|pi_?95|pi_?90|pi_?50)_[a-z0-9_]+"
    r"|(?:95_?ci|90_?ci|50_?ci|ci_?95|ci_?90|ci_?50|pi_?95|pi_?90|pi_?50))"
    r"|[a-z0-9_]+_posterior_(?:ci|interval|95_?ci|90_?ci|50_?ci|ci_?95|ci_?90|ci_?50|pi_?95|pi_?90|pi_?50))$"
)
_BENIGN_HOLDOUT_POSTERIOR_SUMMARY_RE = re.compile(
    r"^[a-z0-9_]+_posterior(?:_(?:summary|estimate|ci|interval|distribution|forecast|prediction|predictive))?$"
)
_POSTERIOR_SUMMARY_SCALAR_KEYS = frozenset({
    "median", "mean", "sd", "std", "se", "mad", "iqr",
    "lo", "hi", "low", "high", "lower", "upper",
    "ci_low", "ci_high", "ci_lo", "ci_hi", "pi_low", "pi_high",
    "q025", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q975",
    "p025", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p975",
    "point", "value", "estimate",
})
_POSTERIOR_SUMMARY_CI_KEYS = frozenset({
    "ci", "ci95", "ci90", "ci50", "ci_95", "ci_90", "ci_50", "95ci", "90ci", "50ci", "95_ci", "90_ci", "50_ci",
    "pi", "pi95", "pi90", "pi50", "pi_95", "pi_90", "pi_50", "interval",
})
_POSTERIOR_SUMMARY_REF_KEYS = frozenset({"units", "unit", "label", "source", "method"})
_POSTERIOR_SUMMARY_NOTE_KEYS = frozenset({"note", "notes"})
_BENIGN_HOLDOUT_PROSE_NOTE_RE = re.compile(
    r"^(?:[a-z0-9_]+_)?(?:note|notes|comment|comments|explanation|rationale|description)$"
)
_BENIGN_HOLDOUT_REF_RE = re.compile(
    r"^(?:posterior|frozen_posterior|posterior_draws_source|posterior_(?:source|digest|file|path|sha256|status|method|label))$"
)
_REFIT_STEM_RE = re.compile(
    r"(?:^|(?<=[^a-z0-9]))re[-_\s]?(?:fit(?:ted|ting|s)?|calibrat(?:ed|ing|ion|e|es)?|estimat(?:ed|ing|ion|e|es)?|tun(?:ed|ing|e|es)?|optimi[sz](?:ed|ing|ation|e|es)?)(?=$|[^a-z0-9])",
    re.I,
)
_REFIT_CLAUSE_SPLIT_RE = re.compile(
    r"[;,.(:]|\b(?:and|so|therefore|thus|hence|but|however|yet|though|although|then|later|after|before|until|when|once|because|since|subsequently|while|whereas)\b",
    re.I,
)
_REFIT_CLAUSE_NEG_RE = re.compile(r"\b(?:no|not|without|never|neither|nor|non|zero)\b", re.I)
_REFIT_SUFFIX_NEG_RE = re.compile(r"^(?:-free\b|\s*[:=]\s*(?:false|no|none|0)\b)", re.I)
_POSTERIOR_KV_DUMP_RE = re.compile(r"[\{\}\[\]]|[a-z_][a-z0-9_]*\s*[:=]\s*[-+]?(?:\d|\.\d)", re.I)
_PROSE_KV_ASSIGN_RE = re.compile(r"""["']?\b([a-z_][a-z0-9_]*)\b["']?\s*[:=]\s*(?:\[|[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)""", re.I)
_NUM_PAT = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
_PROSE_LONG_NUM_RUN_RE = re.compile(rf"(?<![a-z0-9_]){_NUM_PAT}(?:[\s,;]+{_NUM_PAT}){{6,}}(?![a-z0-9_])")
_PROSE_STAT_KV_ALLOW = frozenset({
    "p", "n", "df", "k", "r", "r2", "wape", "wis", "mae", "rmse", "mape", "crps",
    "ci", "pi", "hr", "rr", "ve", "or", "irr", "cfr", "ifr", "ess", "rhat", "z", "t",
    "lo", "hi", "low", "high", "min", "max", "mean", "median", "sd", "se", "year", "years",
    "observed", "modeled", "predicted", "coverage", "residual", "cases", "deaths", "tests",
    "positivity", "h1", "h2", "ensemble", "stacked",
})
_NUMERIC_TOKEN_RE = re.compile(r"(?<![a-z0-9_])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?![a-z0-9_])")


def _has_non_negated_refit_claim(val: str) -> bool:
    for m in _REFIT_STEM_RE.finditer(val):
        prefix = val[max(0, m.start() - 48): m.start()]
        # Split prefix at punctuation or coordination/contrast/temporal conjunctions so "no constraints and refitted" never inherits negation
        clause = _REFIT_CLAUSE_SPLIT_RE.split(prefix)[-1]
        suffix = val[m.end(): m.end() + 24]
        neg_ok = False
        if (nm := list(_REFIT_CLAUSE_NEG_RE.finditer(clause))):
            neg_ok = (len(clause) - nm[-1].start()) <= 42
        if not (neg_ok or _REFIT_SUFFIX_NEG_RE.match(suffix)):
            return True
    return False


def _is_benign_posterior_ref_string(val: Any) -> bool:
    if val is None:
        return True
    if not isinstance(val, str) or len(val) > 300:
        return False
    if _POSTERIOR_KV_DUMP_RE.search(val):
        return False
    if len(_NUMERIC_TOKEN_RE.findall(val)) > 4:
        return False
    return not _has_non_negated_refit_claim(val)


def _is_benign_prose_note_string(val: Any) -> bool:
    """Validate descriptive prose notes allowing short inline summaries while blocking refit claims, raw draw runs, and parameter KV dumps."""
    if val is None:
        return True
    if not isinstance(val, str) or len(val) > 1200:
        return False
    if "{" in val or "}" in val:
        return False
    if _PROSE_LONG_NUM_RUN_RE.search(val):
        return False
    if len(_NUMERIC_TOKEN_RE.findall(val)) > 24:
        return False
    non_stat_kv: list[str] = []
    for m in _PROSE_KV_ASSIGN_RE.finditer(val):
        k_low = m.group(1).lower()
        k_toks = set(re.findall(r"[a-z0-9]+", k_low))
        if k_low in _POSTERIOR_PARAM_STEM_BLOCK or bool(k_toks & _POSTERIOR_PARAM_STEM_BLOCK):
            return False
        if k_low not in _PROSE_STAT_KV_ALLOW:
            non_stat_kv.append(k_low)
    if len(non_stat_kv) >= 2:
        return False
    return not _has_non_negated_refit_claim(val)


def _is_benign_prose_note_value(val: Any) -> bool:
    """Allow None, a validated prose string, or a short list (<=8) of validated prose strings (total <=24 numbers)."""
    if val is None:
        return True
    if isinstance(val, str):
        return _is_benign_prose_note_string(val)
    if isinstance(val, list) and len(val) <= 8 and all(isinstance(x, str) and _is_benign_prose_note_string(x) for x in val):
        return sum(len(_NUMERIC_TOKEN_RE.findall(x)) for x in val) <= 24
    return False


def _is_finite_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    return isinstance(val, float) and val == val and abs(val) != float("inf")


def _is_ordered_ci_pair(val: Any) -> bool:
    if val is None:
        return True
    if not (isinstance(val, list) and len(val) == 2):
        return False
    lo, hi = val[0], val[1]
    if isinstance(lo, bool) or isinstance(hi, bool):
        return False
    if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
        return False
    flo, fhi = float(lo), float(hi)
    return flo == flo and fhi == fhi and abs(flo) != float("inf") and abs(fhi) != float("inf") and flo <= fhi


def _is_safe_posterior_summary_dict(val: Any) -> bool:
    """True only for compact scalar/ordered-2-CI posterior summary dicts (e.g. `{'median': 0.017, 'ci95': [0.013, 0.021]}`)."""
    if not isinstance(val, dict) or not (1 <= len(val) <= 8):
        return False
    for k, v in val.items():
        _, nk = _key_tokens(str(k))
        if nk in _POSTERIOR_SUMMARY_SCALAR_KEYS:
            if not _is_finite_scalar(v):
                return False
        elif nk in _POSTERIOR_SUMMARY_CI_KEYS:
            if not _is_ordered_ci_pair(v):
                return False
        elif nk in _POSTERIOR_SUMMARY_REF_KEYS:
            if not _is_benign_posterior_ref_string(v):
                return False
        elif nk in _POSTERIOR_SUMMARY_NOTE_KEYS:
            if not _is_benign_prose_note_value(v):
                return False
        else:
            return False
    return True
_BENIGN_HOLDOUT_FROZEN_TRUE_RE = re.compile(
    r"^(?:(?:stage2b_|holdout_|holdout_eval_|post_unlock_|after_unlock_|policy_|replay_)?"
    r"(?:no|zero|non)_?(?:post_unlock_|after_unlock_)?(?:refit|refitting|recalibration|reestimation)"
    r"(?:_after_unlock|_post_unlock|_on_holdout|_performed|_verified|_enforced|_confirmed|_guaranteed)?"
    r"|(?:stage2b_|holdout_|post_unlock_)?(?:refit_free|not_refitted|not_recalibrated)"
    r"|uses_frozen_posterior|frozen_parameters(?:_used|_verified)?|parameters_(?:frozen|unchanged)|parameter_freeze_verified"
    r"|fitted_model_unchanged|frozen_model_unchanged|model_frozen|calibration_frozen"
    r"|posterior_frozen|posterior_unchanged|frozen_posterior(?:_used|_unchanged|_verified)?)$"
)
_BENIGN_HOLDOUT_ZERO_REFIT_COUNT_RE = re.compile(
    r"^(?:(?:post_unlock_|after_unlock_|holdout_|stage2b_)?(?:(?:n|num)_?refits?|refits|refit_count))$"
)
_BENIGN_HOLDOUT_SEAL_META_RE = re.compile(
    r"^(?:holdout_looks|seal_status|single_look(?:_enforced|_verified|_holdout|_discipline)?)$"
)
_VALID_BENIGN_SEAL_STATUSES = frozenset({
    "sealed", "unlocked", "partially_sealed", "not_configured", "unsealed",
    "literature_only", "unverified", "unlocked_no_refit", "frozen", "post_unlock",
})
_NON_REFIT_NEG_TOKENS = frozenset({"no", "not", "non", "without", "never", "zero", "free", "skip", "skipped", "avoid", "avoided"})
_BENIGN_HOLDOUT_NON_REFIT_RE = re.compile(
    r"^(?:(?:was_|is_|parameters?_|posterior_|model_|post_unlock_|after_unlock_|holdout_|holdout_eval_|stage2b_|layer_off_|policy_|replay_)?(?:refit|refitted|refitting|recalibrated|recalibration|reestimated|reestimation|retuned)(?:_performed|_status|_after_unlock|_post_unlock|_on_holdout|_used)?)$"
)
_DIAGNOSTIC_ECHO_TOKENS = frozenset("rhat psrf ess pareto stacking".split())
_DIAGNOSTIC_ECHO_EXACT = frozenset({
    "effective_sample_size", "r_hat", "r_hat_max", "split_rhat", "gelman_rubin",
    "fork_invariance", "decision_flips", "decision_flip", "unanimous_fork_concordance",
    "stacking_weights", "stacking_weights_used",
})
_DIAGNOSTIC_ECHO_PHRASE_RE = re.compile(r"(?:^|_)(?:effective_sample_size|r_hat|split_rhat|gelman_rubin)(?:$|_)")
_MUTATION_PAYLOAD_TOKENS = frozenset(
    "fitted param params parameter parameters prior priors likelihood likelihoods loglik elpd waic loo "
    "trace traces chain chains theta smc mcmc amis mle coef coefs coefficient coefficients "
    "hyperparam hyperparams hyperparameter hyperparameters refit refitted recalibrated reestimated retuned "
    "rhat psrf ess pareto stacking".split()
)
_HARD_MUTATION_TOKENS = _MUTATION_PAYLOAD_TOKENS - _DIAGNOSTIC_ECHO_TOKENS
_MUTATION_PAYLOAD_EXACT = frozenset({
    "effective_sample_size", "r_hat", "r_hat_max", "split_rhat", "gelman_rubin",
    "fork_invariance", "decision_flips", "decision_flip", "unanimous_fork_concordance",
    "stacking_weights", "stacking_weights_used",
})
_HARD_MUTATION_PHRASE_RE = re.compile(
    r"(?:^|_)(?:log_lik|log_likelihood|loo_cv|psis_loo|train_fit|training_fit|train_wape|training_wape|in_sample_fit|in_sample_wape|rolling_origin|rolling_fit|posterior_draws|posterior_samples|mcmc_chains|fitted_params|fitted_parameters)(?:$|_)"
)
_MUTATION_PAYLOAD_PHRASE_RE = re.compile(
    r"(?:^|_)(?:log_lik|log_likelihood|loo_cv|psis_loo|train_fit|training_fit|train_wape|training_wape|in_sample_fit|in_sample_wape|rolling_origin|rolling_fit|posterior_draws|posterior_samples|mcmc_chains|fitted_params|fitted_parameters|effective_sample_size|r_hat)(?:$|_)"
)
_STATE_SKIP = frozenset("calibration.json calibration_fit.csv calibration_diagnostics_timeseries.csv stream_metadata.json observation_provenance.json holdout_seal_audit.json holdout_evaluations_log.json verifier_report.json policy_gate.json claim_review.json claim_provenance.json v3_handoff.json traceability.json contract_audit.json answer.json scenarios.csv scenarios.json sensitivity.json publication_brief.md governance_appendix.md".split())
_PRE_UNLOCK_PRED_NAMES = (
    "pre_unlock_holdout_predictions.csv",
    "pre_unlock_holdout_predictions.json",
    "frozen_holdout_predictions.csv",
    "frozen_holdout_predictions.json",
)
_HOLDOUT_REPLAY_PATH_TOKENS = frozenset("holdout heldout replay replays prospective rct unblinded".split())
_DOWNSTREAM_EXCL = frozenset("policy scenario scenarios cea holdout intervention interventions counterfactual counterfactuals strategy strategies psa sensitivity tornado econ economic economics budget frontier evpi replay replays prospective rct".split())


def _matches_data_path(rel: str, pattern: str) -> bool:
    pat = pattern.removeprefix("./")
    return fnmatch.fnmatch(rel, pat.removeprefix("data_collected/")) if pat.startswith("data_collected/") else (fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat))

_FREEZE_IGNORE_DIRS = frozenset({"__pycache__", "_cache", ".numba_cache", ".pytest_cache", ".mypy_cache"})
_FREEZE_IGNORE_SUFS = (".nbc", ".nbi", ".pyc", ".pyo")


def hash_tree_recursive(root: Path, *, ignore_pycache: bool = True, exclude_names: frozenset[str] = frozenset({"holdout_evaluations_log.json"})) -> dict[str, str]:
    """Return sorted relative-path -> SHA-256 map for regular files under `root`."""
    if not root.is_dir() or root.is_symlink():
        return {}
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or p.name in exclude_names:
            continue
        rel_parts = p.relative_to(root).parts
        if ignore_pycache:
            low_n = p.name.lower()
            if "__pycache__" in rel_parts[:-1] or low_n.endswith(_FREEZE_IGNORE_SUFS):
                continue
            # Never skip executable .py source files inside _cache / .numba_cache / etc. (prevents freeze & handoff bypass)
            if not low_n.endswith(".py") and any(part in _FREEZE_IGNORE_DIRS for part in rel_parts[:-1]):
                continue
        out[p.relative_to(root).as_posix()] = _sha256_file(p)
    return out

def _is_calibration_freeze_file(rel: str) -> bool:
    low = rel.replace("\\", "/").strip().lower()
    name = Path(low).name
    return not any(low.endswith(s) for s in _NON_CAL_SUFS) and not (
        low.endswith(".py") and (
            name in _NON_CAL_EXACT or bool(_NON_CAL_FIG_RE.match(name))
            or any(low.startswith(p) or name.startswith(p) for p in _NON_CAL_PREFIXES)
            or any(name.endswith(s) for s in _NON_CAL_PY_SUFS)
        )
    )

def _is_new_calibration_module(rel: str) -> bool:
    return _is_calibration_freeze_file(rel) and bool(_NEW_CAL_MOD_RE.search(Path(rel).stem))

def select_calibration_freeze_files(model_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Split `model/` into `(calibration_frozen_files, excluded_driver_files)` SHA-256 maps."""
    all_f = hash_tree_recursive(model_dir)
    cal_f = {k: v for k, v in all_f.items() if _is_calibration_freeze_file(k)}
    return (cal_f, {k: v for k, v in all_f.items() if k not in cal_f}) if cal_f else (all_f, {})

def _hash_path_map(path_map: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{r}:{path_map[r]}\n" for r in sorted(path_map)).encode("utf-8")).hexdigest()

def _key_tokens(key: str) -> tuple[set[str], str]:
    toks = re.findall(r"[a-z0-9]+", str(key).strip().lower())
    return set(toks), "_".join(toks)

def _is_core_cal_key(key: str) -> bool:
    toks, norm = _key_tokens(key)
    return bool(norm) and (norm.startswith("map_") or bool(toks & _CAL_CORE_TOKENS) or bool(_CAL_CORE_PHRASE_RE.search(norm)))

def _is_protected_param_key(key: str) -> bool:
    toks, norm = _key_tokens(key)
    if norm == "likelihood_benchmark" or norm.endswith("_benchmark"):
        return False
    return bool(norm) and (norm.startswith("map_") or bool(toks & _CAL_PROTECTED_TOKENS) or bool(_CAL_PROTECTED_PHRASE_RE.search(norm)))

def _is_valid_nonneg_count(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return val >= 0
    if isinstance(val, float):
        return val == val and abs(val) != float("inf") and val >= 0.0 and val.is_integer()
    if isinstance(val, dict) and 0 < len(val) <= 20:
        return all(
            isinstance(k, str) and not isinstance(v, bool)
            and (
                (isinstance(v, int) and v >= 0)
                or (isinstance(v, float) and v == v and abs(v) != float("inf") and v >= 0.0 and v.is_integer())
            )
            for k, v in val.items()
        )
    return False


def _is_strict_forecast_scalar_or_ci(val: Any) -> bool:
    """True only for `None`, a finite numeric scalar, or a 2-number credible interval `[lo, hi]`."""
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return val == val and abs(val) != float("inf")
    if isinstance(val, list) and len(val) == 2:
        return all(
            (isinstance(x, int) and not isinstance(x, bool))
            or (isinstance(x, float) and x == x and abs(x) != float("inf"))
            for x in val
        )
    return False


def _classify_ppc_summary(val: Any, *, _depth: int = 0, _budget: list[int] | None = None) -> str | None:
    """Classify a PPC summary value as benign (`None`), `'metadata_schema'`, or `'hard_mutation'`."""
    budget = _budget if _budget is not None else [48]
    if val is None or isinstance(val, (bool, int)):
        budget[0] -= 1
        return None if budget[0] >= 0 else "hard_mutation"
    if isinstance(val, float):
        budget[0] -= 1
        return None if (budget[0] >= 0 and val == val and abs(val) != float("inf")) else "hard_mutation"
    if isinstance(val, str):
        budget[0] -= 1
        return None if (budget[0] >= 0 and _is_benign_posterior_ref_string(val)) else "hard_mutation"
    if _depth >= 2:
        return "hard_mutation"
    if isinstance(val, list):
        # Allow only 2-element numeric/benign-string credible interval bounds [lo, hi], never raw draw arrays or matrices
        if len(val) > 2:
            return "hard_mutation"
        for x in val:
            budget[0] -= 1
            if budget[0] < 0 or isinstance(x, bool):
                return "hard_mutation"
            if isinstance(x, int):
                continue
            if isinstance(x, float) and x == x and abs(x) != float("inf"):
                continue
            if isinstance(x, str) and _is_benign_posterior_ref_string(x):
                continue
            return "hard_mutation"
        return None
    if isinstance(val, dict):
        if len(val) > 24:
            return "hard_mutation"
        saw_schema = False
        for k, v in val.items():
            cls = _classify_mutation_payload_key(str(k), v)
            if cls == "hard_mutation":
                return "hard_mutation"
            if cls == "metadata_schema":
                saw_schema = True
                continue
            sub = _classify_ppc_summary(v, _depth=_depth + 1, _budget=budget)
            if sub == "hard_mutation":
                return "hard_mutation"
            if sub == "metadata_schema":
                saw_schema = True
        return "metadata_schema" if saw_schema else None
    return "hard_mutation"


def _is_safe_ppc_summary(val: Any, *, _depth: int = 0) -> bool:
    return _classify_ppc_summary(val, _depth=_depth) is None


def _is_post_unlock_addon_key(key: str) -> bool:
    _, norm = _key_tokens(key)
    return bool(norm) and (norm in _POST_UNLOCK_ADDONS or bool(_POST_UNLOCK_ADDON_RE.match(norm)))


_COUNT_BLOCK_TOKENS = frozenset(
    "effective refit refitted recalibrated reestimated retuned mcmc smc amis "
    "rhat psrf ess pareto train training fitted rolling stacking".split()
)


def _is_safe_echo_value(val: Any, *, _depth: int = 0, _budget: list[int] | None = None) -> bool:
    """True if `val` is a compact read-only diagnostic summary (never a raw draw array or nested refit payload)."""
    budget = _budget if _budget is not None else [24]
    if val is None or isinstance(val, (bool, int)):
        budget[0] -= 1
        return budget[0] >= 0
    if isinstance(val, float):
        budget[0] -= 1
        return budget[0] >= 0 and val == val and abs(val) != float("inf")
    if isinstance(val, str):
        budget[0] -= 1
        return budget[0] >= 0 and _is_benign_posterior_ref_string(val)
    if _depth >= 2:
        return False
    if isinstance(val, list):
        if _depth >= 1 or len(val) > 12:
            return False
        for x in val:
            budget[0] -= 1
            if budget[0] < 0:
                return False
            if not (
                x is None
                or isinstance(x, (bool, int))
                or (isinstance(x, float) and x == x and abs(x) != float("inf"))
                or (isinstance(x, str) and _is_benign_posterior_ref_string(x))
            ):
                return False
        return True
    if isinstance(val, dict):
        if len(val) > 16:
            return False
        for k, v in val.items():
            if _classify_mutation_payload_key(str(k), v) == "hard_mutation":
                return False
            if not _is_safe_echo_value(v, _depth=_depth + 1, _budget=budget):
                return False
        return True
    return False


_DRAW_SAMPLE_TOKENS = frozenset({"draws", "draw", "samples", "sample"})


def _classify_mutation_payload_key(key: str, val: Any) -> str | None:
    """Classify a post-unlock replay key as benign (`None`), transient `'metadata_schema'`, or `'hard_mutation'`."""
    toks, norm = _key_tokens(key)
    if not norm:
        return None
    if _BENIGN_HOLDOUT_FROZEN_TRUE_RE.match(norm):
        if isinstance(val, bool):
            return None if val is True else "hard_mutation"
        if _BENIGN_HOLDOUT_REF_RE.match(norm):
            return None if _is_benign_posterior_ref_string(val) else "hard_mutation"
        return "hard_mutation"
    if _BENIGN_HOLDOUT_ZERO_REFIT_COUNT_RE.match(norm):
        if isinstance(val, bool):
            return "hard_mutation"
        if isinstance(val, int) and val == 0:
            return None
        if isinstance(val, float) and val == 0.0:
            return None
        return "hard_mutation"
    if _BENIGN_HOLDOUT_SEAL_META_RE.match(norm):
        if norm == "holdout_looks":
            if val is None or (isinstance(val, int) and not isinstance(val, bool) and val in (0, 1)):
                return None
            if isinstance(val, float) and val in (0.0, 1.0):
                return None
            return "hard_mutation"
        if norm == "seal_status":
            if val is None or (isinstance(val, str) and val.strip().lower() in _VALID_BENIGN_SEAL_STATUSES):
                return None
            return "hard_mutation"
        if isinstance(val, bool):
            return None if val is True else "hard_mutation"
        return "hard_mutation"
    if _BENIGN_HOLDOUT_NON_REFIT_RE.match(norm) and not (toks & _NON_REFIT_NEG_TOKENS):
        if val is False or (isinstance(val, str) and val.strip().lower() in ("none", "no", "false")):
            return None
        return "hard_mutation"
    if _BENIGN_HOLDOUT_REF_RE.match(norm):
        return None if _is_benign_posterior_ref_string(val) else "hard_mutation"
    if norm in _DIAGNOSTIC_ECHO_EXACT:
        return "metadata_schema" if _is_safe_echo_value(val) else "hard_mutation"
    if _BENIGN_HOLDOUT_COUNT_RE.match(norm):
        if toks & _COUNT_BLOCK_TOKENS:
            return "hard_mutation"
        return None if _is_valid_nonneg_count(val) else "hard_mutation"
    if norm.startswith("map_") or bool(toks & _HARD_MUTATION_TOKENS) or bool(_HARD_MUTATION_PHRASE_RE.search(norm)) or bool(_REFIT_STEM_RE.search(norm)):
        return "hard_mutation"
    norm_no_oos = re.sub(r"(?:^|_)out_of_sample(?:$|_)", "_", norm).strip("_")
    toks_no_oos = set(norm_no_oos.split("_")) if norm_no_oos else set()
    if toks_no_oos & _DRAW_SAMPLE_TOKENS:
        return "hard_mutation"
    if _BENIGN_HOLDOUT_PROSE_NOTE_RE.match(norm):
        return None if _is_benign_prose_note_value(val) else "hard_mutation"
    if bool(toks & _DIAGNOSTIC_ECHO_TOKENS) or bool(_DIAGNOSTIC_ECHO_PHRASE_RE.search(norm)):
        return "metadata_schema" if _is_safe_echo_value(val) else "hard_mutation"
    if _BENIGN_HOLDOUT_PPC_RE.match(norm):
        return _classify_ppc_summary(val)
    if bool(toks_no_oos & {"posterior", "posteriors"}):
        if toks_no_oos & _POSTERIOR_PARAM_STEM_BLOCK:
            return "hard_mutation"
        if _BENIGN_HOLDOUT_POSTERIOR_SUMMARY_RE.match(norm):
            if isinstance(val, dict):
                return None if _is_safe_posterior_summary_dict(val) else "hard_mutation"
            if isinstance(val, list):
                return None if _is_ordered_ci_pair(val) else "hard_mutation"
        if _BENIGN_HOLDOUT_FORECAST_SCALAR_RE.match(norm):
            return None if _is_finite_scalar(val) else "hard_mutation"
        if _BENIGN_HOLDOUT_FORECAST_CI_RE.match(norm):
            return None if _is_ordered_ci_pair(val) else "hard_mutation"
        return "hard_mutation"
    return None


def _is_mutation_payload_key(key: str, val: Any) -> bool:
    return _classify_mutation_payload_key(key, val) is not None


def _scan_post_unlock_payload(obj: Any, prefix: str = "") -> tuple[list[str], list[str]]:
    """Return `(hard_mutation_paths, metadata_schema_paths)` inside a post-unlock replay dict/list."""
    hard_hits: list[str] = []
    schema_hits: list[str] = []

    def _walk(cur: Any, path: str) -> None:
        if isinstance(cur, dict):
            for k, v in cur.items():
                ks = str(k)
                cp = f"{path}.{ks}" if path else ks
                cls = _classify_mutation_payload_key(ks, v)
                if cls == "hard_mutation":
                    hard_hits.append(cp)
                    continue
                if cls == "metadata_schema":
                    schema_hits.append(cp)
                    continue
                if isinstance(v, (dict, list)):
                    _walk(v, cp)
        elif isinstance(cur, list):
            for i, x in enumerate(cur):
                if isinstance(x, (dict, list)):
                    _walk(x, f"{path}[{i}]")

    _walk(obj, prefix)
    return hard_hits, schema_hits


def _contains_hard_mutation_payload(obj: Any) -> bool:
    hard_hits, _ = _scan_post_unlock_payload(obj)
    return bool(hard_hits)


def _contains_mutation_payload(obj: Any) -> bool:
    hard_hits, schema_hits = _scan_post_unlock_payload(obj)
    return bool(hard_hits or schema_hits)

def is_post_unlock_metadata_key(key: str, *, depth: int = 0, parent_key: str = "", in_protected_subtree: bool = False, in_cv_subtree: bool = False) -> bool:
    """True if a `calibration.json` key is legitimate host/Stage-2b metadata, holdout eval, or timing info."""
    kl = str(key).strip().lower()
    if not kl or in_protected_subtree:
        return False
    _, norm = _key_tokens(kl)
    if not in_cv_subtree and norm and (
        _BENIGN_HOLDOUT_FROZEN_TRUE_RE.match(norm)
        or _BENIGN_HOLDOUT_ZERO_REFIT_COUNT_RE.match(norm)
        or _BENIGN_HOLDOUT_SEAL_META_RE.match(norm)
    ):
        return True
    if _is_core_cal_key(kl):
        return False
    if (depth == 0 and (kl in _CAL_TOP_EPHEMERAL or kl in _CAL_TOP_META)) or kl in _CAL_EPHEMERAL_KEYS or kl in _CAL_POST_META_KEYS:
        return True
    pl = str(parent_key).strip().lower()
    if (pl and (pl == "stage2a_status" or pl.endswith(("_status", "_gate", "_audit"))) and kl in _STATUS_PARENT_META) or (pl.endswith("_benchmark") and kl in ("seconds", "omp_num_threads")) or kl.endswith(("_notes", "_reason", "_reasons")):
        return True
    if any(t in kl for t in _CAL_EPHEMERAL_SUBSTRS) or _CAL_EPHEMERAL_RE.search(norm):
        return True
    has_pre = bool(_CAL_PREHOLDOUT_RE.search(norm))
    if in_cv_subtree:
        return False
    rem = re.sub(r"_+", "_", re.sub(r"(?:^|_)(?:pre_?holdout|pre_?unlock)(?=$|_)", "_", norm)).strip("_")
    if rem and _CAL_HOLDOUT_RE.search(rem):
        return True
    return False if (has_pre or bool(_CAL_PREHOLDOUT_CV_RE.search(norm))) else bool(_CAL_POST_META_RE.search(norm))

def strip_post_unlock_metadata(
    obj: Any,
    *,
    _depth: int = 0,
    _parent_key: str = "",
    _in_protected: bool = False,
    _in_cv: bool = False,
    locked_top_keys: frozenset[str] | set[str] | None = None,
) -> Any:
    """Recursively strip post-unlock holdout/gate/timing metadata while preserving core calibration payloads."""
    if isinstance(obj, list):
        return [strip_post_unlock_metadata(x, _depth=_depth + 1, _parent_key=_parent_key, _in_protected=_in_protected, _in_cv=_in_cv) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[str, Any] = {}
    for k, v in obj.items():
        ks, kl = str(k), str(k).strip().lower()
        if _depth == 0 and locked_top_keys and ks in locked_top_keys:
            out[k] = v
            continue
        is_meta = is_post_unlock_metadata_key(ks, depth=_depth, parent_key=_parent_key, in_protected_subtree=_in_protected, in_cv_subtree=_in_cv)
        if is_meta:
            _, norm_k = _key_tokens(ks)
            key_cls = _classify_mutation_payload_key(ks, v)
            allow_echo_only = (_depth == 0 and norm_k in _REPLAY_ECHO_SUBTREES)
            container_bad = isinstance(v, (dict, list)) and (
                _contains_hard_mutation_payload(v) if allow_echo_only else _contains_mutation_payload(v)
            )
            if (
                key_cls == "hard_mutation"
                or (key_cls == "metadata_schema" and not allow_echo_only)
                or (kl == "status" and (not isinstance(v, str) or _CAL_FAILURE_STATUS_RE.search(v)))
                or ((kl in _CAL_TEXT_META or kl.endswith(("_notes", "_reason", "_reasons"))) and not (v is None or isinstance(v, str) or (isinstance(v, list) and all(isinstance(x, str) for x in v))))
                or container_bad
            ):
                # Preserve the offending metadata block verbatim so nested refit flags cannot be recursively stripped
                out[k] = v
                continue
        if not is_meta:
            cleaned = strip_post_unlock_metadata(v, _depth=_depth + 1, _parent_key=ks, _in_protected=_in_protected or _is_protected_param_key(ks), _in_cv=_in_cv or bool(_CAL_PREHOLDOUT_CV_RE.search(_key_tokens(ks)[1])))
            if not (isinstance(v, dict) and isinstance(cleaned, dict) and not cleaned):
                out[k] = cleaned
    return out

_strip_holdout_and_ephemeral = strip_post_unlock_metadata

def _list_existing_replay_files(app_dir: Path) -> list[str]:
    """Return any standalone replay JSON files already present in `output/` at unlock time so they stay SHA-256 frozen."""
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return []
    return [
        p.relative_to(out_dir).as_posix()
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and not p.is_symlink() and _STANDALONE_REPLAY_JSON_RE.match(p.name.lower())
    ]


def _list_locked_preunlock_meta_keys(app_dir: Path) -> list[str]:
    """Return top-level replay/metadata keys already present in `calibration.json` at unlock with non-benign payloads."""
    cal_p = app_dir / "output" / "calibration.json"
    try:
        if not (cal_p.is_file() and not cal_p.is_symlink()):
            return []
        doc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(doc, dict):
            return []
        locked: list[str] = []
        for k, v in doc.items():
            ks = str(k)
            if is_post_unlock_metadata_key(ks, depth=0) or _is_post_unlock_addon_key(ks):
                if _classify_mutation_payload_key(ks, v) is not None or (isinstance(v, (dict, list)) and _contains_mutation_payload(v)):
                    locked.append(ks)
        return sorted(locked)
    except Exception:
        return []


def _list_calibration_json_keys(app_dir: Path, *, locked_top_keys: frozenset[str] | set[str] | None = None) -> list[str]:
    cal_p = app_dir / "output" / "calibration.json"
    try:
        if cal_p.is_file() and not cal_p.is_symlink() and isinstance(doc := json.loads(cal_p.read_text(encoding="utf-8", errors="replace")), dict):
            return sorted(strip_post_unlock_metadata(doc, locked_top_keys=locked_top_keys).keys())
    except Exception:
        pass
    return []

def _canon_csv_num(val: Any) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    try:
        f = float(s)
        return s if (f != f or abs(f) == float("inf")) else f"{(0.0 if f == 0.0 else f):.6g}"
    except ValueError:
        return s.lower()

def _list_calibration_state_files(app_dir: Path) -> list[str]:
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return []
    rels: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        nl = p.name.lower()
        if not p.is_file() or p.is_symlink() or any(nl.endswith(s) for s in _STATE_IMG_DOC_SUFS):
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel.lower() in _STATE_SKIP:
            continue
        if _STANDALONE_REPLAY_JSON_RE.match(nl):
            try:
                rdoc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                rels.append(rel)
                continue
            if not isinstance(rdoc, dict) or _contains_hard_mutation_payload(rdoc):
                rels.append(rel)
            continue
        stem_t = {t for t in re.split(r"[^a-z0-9]+", p.stem.lower()) if t}
        path_t = {t for t in re.split(r"[^a-z0-9]+", rel.lower()) if t}
        is_bin = any(nl.endswith(s) for s in _STATE_BIN_SUFS)
        has_state_sub = any(s in nl for s in _STATE_SUBSTRS)
        if not (is_bin or bool(stem_t & _STATE_TOKENS) or has_state_sub or any(c in nl for c in _STATE_COMPOUND) or nl.startswith("map_")):
            continue
        if path_t & _DOWNSTREAM_EXCL:
            has_core = bool(stem_t & (_STATE_TOKENS - {"draws", "samples", "laplace"})) or any(s in nl for s in ("posterior", "mcmc", "chains", "trace", "stacking")) or any(c in nl for c in _STATE_COMPOUND) or nl.startswith("map_")
            is_holdout_replay_path = bool(path_t & _HOLDOUT_REPLAY_PATH_TOKENS)
            if not (
                ((is_bin or is_holdout_replay_path) and has_core)
                or bool(stem_t & {"refit", "theta", "smc", "mcmc", "amis", "mle", "frozen"})
                or any(s in nl for s in ("refit", "mcmc"))
                or any(c in nl for c in _STATE_COMPOUND)
            ):
                continue
        rels.append(rel)
    return rels


def calibration_state_digest(
    app_dir: Path,
    *,
    frozen_state_files: list[str] | None = None,
    frozen_cal_keys: list[str] | None = None,
    locked_cal_meta_keys: list[str] | None = None,
) -> str:
    """Hash frozen pre-holdout calibration state (`calibration.json` core payload, pre-holdout CSV rows, posterior files)."""
    out_dir, h = app_dir / "output", hashlib.sha256()
    if not out_dir.is_dir() or out_dir.is_symlink():
        return h.hexdigest()
    locked_meta = set(locked_cal_meta_keys or ())
    cal_p = out_dir / "calibration.json"
    if cal_p.is_file() and not cal_p.is_symlink():
        try:
            doc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(doc, dict):
                pre_doc = strip_post_unlock_metadata(doc, locked_top_keys=locked_meta)
                if frozen_cal_keys is not None:
                    uncond = _CAL_TOP_EPHEMERAL | _CAL_EPHEMERAL_KEYS | _CAL_POST_META_KEYS
                    valid_f = {k for k in frozen_cal_keys if k.strip().lower() not in uncond} | locked_meta
                    cur_k = set()
                    for k, v in pre_doc.items():
                        _, norm_k = _key_tokens(str(k))
                        if k not in valid_f and _is_post_unlock_addon_key(k):
                            if norm_k in _REPLAY_ECHO_SUBTREES:
                                if not _contains_hard_mutation_payload(v):
                                    continue
                            elif not _contains_mutation_payload(v):
                                continue
                        cur_k.add(k)
                    pre_doc = {k: pre_doc.get(k, "<MISSING>") for k in sorted(valid_f | cur_k)}
                h.update(("calibration.json:" + json.dumps(pre_doc, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
            else:
                h.update(f"calibration.json:{_sha256_file(cal_p)}\n".encode("utf-8"))
        except Exception:
            h.update(f"calibration.json:{_sha256_file(cal_p)}\n".encode("utf-8"))
    fit_p = out_dir / "calibration_fit.csv"
    if fit_p.is_file() and not fit_p.is_symlink():
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                kept = sorted(
                    json.dumps((
                        _fit_row_ci(r, _FIT_CSV_ALIASES["split"]), _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["period"])),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["stratum"]), _fit_row_ci(r, _FIT_CSV_ALIASES["metric"]),
                        _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["observed"])), _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["modeled"])),
                        _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["ci_low"])),
                        _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["ci_high"])),
                        _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["ci50_low"])),
                        _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["ci50_high"])),
                        _canon_csv_num(_fit_row_ci(r, _FIT_CSV_ALIASES["pit"])),
                        # Freeze ALL scoring-eligibility, grouping, forecast-identity, and calendar columns (#543-#546)
                        _fit_row_ci(r, _FIT_CSV_ALIASES["model"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["origin_period"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["horizon"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["date_start"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["date_end"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["cadence"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["units"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["unit_group"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["scoring_role"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["entered_objective"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["derived_from"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["is_missing"]),
                        _fit_row_ci(r, _FIT_CSV_ALIASES["obs_id"]),
                    ), ensure_ascii=True)
                    for r in csv.DictReader(fh)
                    if any(str(v or "").strip() for v in r.values()) and not _is_holdout_fit_split(_fit_row_ci(r, _FIT_CSV_ALIASES["split"]))
                )
            h.update(("calibration_fit_preholdout:" + "\n".join(kept) + "\n").encode("utf-8"))
        except Exception:
            h.update(f"calibration_fit.csv:{_sha256_file(fit_p)}\n".encode("utf-8"))
    diag_p = out_dir / "calibration_diagnostics_timeseries.csv"
    if diag_p.is_file() and not diag_p.is_symlink():
        try:
            with diag_p.open(encoding="utf-8", errors="replace") as fh:
                kept_d: list[str] = []
                for r in csv.DictReader(fh):
                    if not any(str(v or "").strip() for v in r.values()) or _is_holdout_fit_split(r.get("split") or ""):
                        continue
                    # Hash complete non-empty pre-holdout diagnostic row contract (allows appending holdout rows/empty cols)
                    canon_row: dict[str, str] = {}
                    for k, v in r.items():
                        if k is None:
                            continue
                        kl = str(k).strip().lower()
                        sv = str(v or "").strip()
                        if not kl or not sv:
                            continue
                        canon_row[kl] = _canon_csv_num(sv) if kl in (
                            "period", "observed", "modeled", "predicted", "ci_low", "ci_high",
                            "ci50_low", "ci50_high", "h1", "h2", "h3",
                            "h1_ci_low", "h1_ci_high", "h2_ci_low", "h2_ci_high", "h3_ci_low", "h3_ci_high",
                        ) else sv.lower()
                    if canon_row:
                        kept_d.append(json.dumps(canon_row, sort_keys=True, ensure_ascii=True))
                if kept_d:
                    kept_d.sort()
                    h.update(("calibration_diag_preholdout:" + "\n".join(kept_d) + "\n").encode("utf-8"))
        except Exception:
            h.update(f"calibration_diagnostics_timeseries.csv:{_sha256_file(diag_p)}\n".encode("utf-8"))
    smeta_p = out_dir / "stream_metadata.json"
    if smeta_p.is_file() and not smeta_p.is_symlink():
        h.update(f"stream_metadata.json:{_sha256_file(smeta_p)}\n".encode("utf-8"))
    for rel in sorted(set(_list_calibration_state_files(app_dir)) | set(frozen_state_files or ())):
        p = out_dir / rel
        h.update(f"state:{rel}:{_sha256_file(p) if (p.is_file() and not p.is_symlink()) else 'MISSING'}\n".encode("utf-8"))
    return h.hexdigest()


def _collect_post_unlock_schema_violations(
    app_dir: Path,
    *,
    frozen_state_files: list[str] | None = None,
    frozen_cal_keys: list[str] | None = None,
    locked_cal_meta_keys: list[str] | None = None,
    baseline_violations: list[str] | None = None,
) -> list[str]:
    """Find read-only diagnostic-echo keys in NEW post-unlock replay files or stripped replay blocks of calibration.json."""
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return []
    frozen_set = set(frozen_state_files or ())
    locked_meta = set(locked_cal_meta_keys or ())
    base_viols = set(baseline_violations or ())
    violations: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        nl = p.name.lower()
        if not _STANDALONE_REPLAY_JSON_RE.match(nl):
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel in frozen_set:
            continue
        try:
            rdoc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if isinstance(rdoc, dict):
            _, schema_h = _scan_post_unlock_payload(rdoc)
            for sp in schema_h:
                violations.append(f"output/{rel}:{sp}")

    cal_p = out_dir / "calibration.json"
    if cal_p.is_file() and not cal_p.is_symlink():
        try:
            doc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            doc = None
        if isinstance(doc, dict):
            uncond = _CAL_TOP_EPHEMERAL | _CAL_EPHEMERAL_KEYS | _CAL_POST_META_KEYS
            valid_f = ({k for k in frozen_cal_keys if k.strip().lower() not in uncond} | locked_meta) if frozen_cal_keys is not None else locked_meta
            for k, v in doc.items():
                ks = str(k)
                if ks in locked_meta or (frozen_cal_keys is not None and ks in valid_f):
                    continue
                _, norm_k = _key_tokens(ks)
                is_replay_top = norm_k in _REPLAY_ECHO_SUBTREES and (is_post_unlock_metadata_key(ks, depth=0) or _is_post_unlock_addon_key(ks))
                if not is_replay_top:
                    if is_post_unlock_metadata_key(ks, depth=0) and _classify_mutation_payload_key(ks, v) == "metadata_schema":
                        violations.append(f"output/calibration.json:{ks}")
                    continue
                if isinstance(v, (dict, list)) and not _contains_hard_mutation_payload(v):
                    _, schema_h = _scan_post_unlock_payload(v, ks)
                    for sp in schema_h:
                        violations.append(f"output/calibration.json:{sp}")
    return [v for v in dict.fromkeys(violations) if v not in base_viols]

def hash_selected_files(root: Path, rel_paths: list[str]) -> str:
    return hashlib.sha256("".join(f"{r}:{_sha256_file(root / r) if ((root / r).is_file() and not (root / r).is_symlink()) else 'MISSING'}\n" for r in sorted(rel_paths)).encode("utf-8")).hexdigest()

def tree_digest(root: Path) -> str:
    return _hash_path_map(hash_tree_recursive(root))

def _ignore_symlinks(directory: str, entries: list[str]) -> set[str]:
    base = Path(directory)
    return {name for name in entries if (base / name).is_symlink()}

def _atomic_swap_dir(src_dir: Path, target: Path) -> None:
    """OverlayFS- and symlink-safe directory swap staging beside `target`."""
    tp = Path(target); parent = tp.parent.resolve(); parent.mkdir(parents=True, exist_ok=True); dst = parent / tp.name
    stage = Path(tempfile.mkdtemp(prefix=f".{tp.name}_stage_", dir=str(parent)))
    payload, old_bak, retain = stage / "replacement", stage / "previous", False
    try:
        shutil.copytree(src_dir, payload, symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks)
        if dst.is_symlink() or dst.exists():
            try:
                dst.rename(old_bak); retain = True
            except OSError as exc:
                if exc.errno != errno.EXDEV or dst.is_symlink() or not dst.is_dir() or dst.is_mount():
                    raise
                shutil.copytree(dst, old_bak, symlinks=True); retain = True; shutil.rmtree(dst)
        payload.rename(dst)
    except Exception as exc:
        if retain and not dst.exists() and not dst.is_symlink():
            try: old_bak.rename(dst); retain = False
            except OSError: pass
        if retain and hasattr(exc, "add_note"): exc.add_note(f"Previous directory contents retained at {old_bak}")
        else: shutil.rmtree(stage, ignore_errors=True)
        raise
    else:
        shutil.rmtree(stage)

def _parse_date_strict(s: str) -> datetime.date | None:
    s = s.strip()
    try:
        if m := _YMD_RE.match(s): return datetime.date(int(m[1]), int(m[2]), int(m[3]))
        if m := _YM_RE.match(s): return datetime.date(int(m[1]), int(m[2]), 1)
        if m := _DMY_MDY_RE.match(s):
            a, b, yr = int(m[1]), int(m[2]), int(m[3])
            return datetime.date(yr, b, a) if (a > 12 and 1 <= b <= 12) else datetime.date(yr, a, b)
    except ValueError:
        return None
    return None

def _is_finite_float(val: Any) -> bool:
    return isinstance(val, float) and val == val and abs(val) != float("inf")


def _decimal_year_int(d: Any) -> int | None:
    if not isinstance(d, Decimal) or not d.is_finite():
        return None
    if Decimal(1900) <= d <= Decimal(2150) and d == d.to_integral_value():
        return int(d)
    return None


def _parse_comparable(val: Any) -> tuple[str, Any]:
    if val is None: return ("empty", "")
    if isinstance(val, bool): return ("bool", val)
    if isinstance(val, datetime.datetime): return ("date", val.date())
    if isinstance(val, datetime.date): return ("date", val)
    if isinstance(val, Decimal):
        return ("num", val) if val.is_finite() else ("nonfinite", str(val).strip())
    if isinstance(val, int): return ("num", Decimal(val))
    if isinstance(val, float):
        return ("num", Decimal(str(val))) if _is_finite_float(val) else ("nonfinite", str(val).strip())
    s = str(val).strip()
    if not s: return ("empty", "")
    if _YEAR_ONLY_RE.match(s): return ("num", Decimal(s))
    if (dt := _parse_date_strict(s)) is not None: return ("date", dt)
    if _LEADING_ZERO_INT_RE.match(s): return ("str", s)
    if _NONFINITE_STR_RE.match(s): return ("nonfinite", s)
    if not _STRICT_DECIMAL_RE.match(s): return ("str", s)
    try:
        dv = Decimal(s)
        return ("num", dv) if dv.is_finite() else ("nonfinite", s)
    except (InvalidOperation, ValueError):
        return ("str", s)

_SEAL_OP_ALIASES: dict[str, str] = {
    ">=": ">=", "ge": ">=", "gte": ">=",
    ">": ">", "gt": ">",
    "==": "==", "=": "==", "eq": "==",
    "!=": "!=", "<>": "!=", "ne": "!=", "neq": "!=",
    "<=": "<=", "le": "<=", "lte": "<=",
    "<": "<", "lt": "<",
    "in": "in",
    "not_in": "not_in", "not in": "not_in", "not-in": "not_in", "nin": "not_in",
}
_SUPPORTED_SEAL_OPS_DESC = "'>=', '>', '==', '!=', '<=', '<', 'in', 'not_in'"


def _normalize_seal_op(op: Any) -> str | None:
    """Normalize a `holdout_seal` rule operator (including aliases) or return `None` if unsupported."""
    if op is None or isinstance(op, (bool, list, dict, tuple, set)):
        return None
    norm = re.sub(r"\s+", " ", str(op).strip().lower())
    return _SEAL_OP_ALIASES.get(norm)


def _pairs_equal(c_pair: tuple[str, Any], t_pair: tuple[str, Any]) -> bool:
    """Exact typed equality shared by `==`, `!=`, `in`, and `not_in` (no float precision loss)."""
    ck, cv = c_pair
    tk, tv = t_pair
    if ck == "nonfinite" or tk == "nonfinite":
        return False
    if ck == tk:
        return bool(cv == tv)
    if ck == "bool" and tk == "str":
        sl = tv.lower()
        return sl in ("true", "false") and (cv == (sl == "true"))
    if tk == "bool" and ck == "str":
        sl = cv.lower()
        return sl in ("true", "false") and (tv == (sl == "true"))
    if ck == "date" and tk == "num" and (yr := _decimal_year_int(tv)) is not None:
        return cv.year == yr
    if ck == "num" and tk == "date" and (yr := _decimal_year_int(cv)) is not None:
        return datetime.date(yr, 1, 1) == tv
    return False


def _is_ambiguous_leading_zero_match(c_pair: tuple[str, Any], t_pair: tuple[str, Any]) -> bool:
    """True when a leading-zero string ID (`'01'`) numerically equals a numeric value (`1`), preventing silent fail-open."""
    ck, cv = c_pair
    tk, tv = t_pair
    if ck == "str" and tk == "num" and _LEADING_ZERO_INT_RE.match(cv):
        try:
            return Decimal(cv) == tv
        except (InvalidOperation, ValueError):
            return False
    if tk == "str" and ck == "num" and _LEADING_ZERO_INT_RE.match(tv):
        try:
            return Decimal(tv) == cv
        except (InvalidOperation, ValueError):
            return False
    return False


def _match_rule(cell_val: str, op: str, rule_val: Any) -> tuple[bool, bool]:
    """Return `(matched, parse_failed)` using chronological date and exact Decimal comparisons."""
    op_n = _normalize_seal_op(op)
    if op_n is None:
        raise ValueError(f"Unsupported holdout_seal operator: {op!r} (allowed: {_SUPPORTED_SEAL_OPS_DESC})")
    c_pair = _parse_comparable(cell_val)
    ck, cv = c_pair
    if op_n in ("in", "not_in"):
        targets = list(rule_val) if isinstance(rule_val, (list, tuple, set)) else ([] if rule_val is None else [rule_val])
        t_pairs = [_parse_comparable(t) for t in targets]
        if ck == "nonfinite" or any(tk == "nonfinite" for tk, _ in t_pairs):
            return (op_n == "not_in"), True
        in_hit = any(_pairs_equal(c_pair, tp) for tp in t_pairs)
        if op_n == "in":
            if in_hit:
                return True, False
            if any(_is_ambiguous_leading_zero_match(c_pair, tp) for tp in t_pairs):
                return False, True
            return False, False
        return (not in_hit), False
    r_pair = _parse_comparable(rule_val)
    rk, rv = r_pair
    if ck == "nonfinite" or rk == "nonfinite":
        return (op_n == "!="), True
    if op_n == "==":
        if _pairs_equal(c_pair, r_pair):
            return True, False
        if _is_ambiguous_leading_zero_match(c_pair, r_pair):
            return False, True
        return False, False
    if op_n == "!=":
        return (not _pairs_equal(c_pair, r_pair)), False
    if ck == "empty":
        return False, True
    if rk == "empty":
        return False, True
    if ck == "date" and rk == "num" and (yr := _decimal_year_int(rv)) is not None:
        rk, rv = ("date", datetime.date(yr, 1, 1) if op_n in (">=", "<") else datetime.date(yr, 12, 31))
    elif ck == "num" and rk == "date" and (yr := _decimal_year_int(cv)) is not None:
        ck, cv = ("date", datetime.date(yr, 1, 1))
    if ck != rk or ck == "bool":
        return False, True
    ops = {">=": cv >= rv, ">": cv > rv, "<=": cv <= rv, "<": cv < rv}
    return bool(ops[op_n]), False

def _update_manifest_hashes(data_dir: Path, raw_hashes: dict[str, str], quarantined: set[str]) -> dict[str, str]:
    man_p = data_dir / "manifest.json"
    try:
        if not man_p.is_file() or man_p.is_symlink(): return {}
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    derived: dict[str, str] = {}
    def _proc(item: dict[str, Any], hint: str | None = None) -> bool:
        raw_fn = item.get("filename") or item.get("path") or item.get("file") or hint
        if not raw_fn or (p_fn := Path(str(raw_fn).strip())).is_absolute() or ".." in p_fn.parts: return True
        rel = (Path(*p_fn.parts[1:]) if p_fn.parts and p_fn.parts[0] == "data_collected" else p_fn).as_posix()
        if rel in quarantined: return False
        if (fp := data_dir / rel).is_file() and not fp.is_symlink():
            derived[rel] = sha = _sha256_file(fp)
            if rel in raw_hashes and raw_hashes[rel] != sha:
                item.setdefault("raw_sha256", raw_hashes[rel]); item["preholdout_sealed"] = True
            item["sha256"] = sha
        return True
    if isinstance(man, list): man = [it for it in man if not isinstance(it, dict) or _proc(it)]
    elif isinstance(man, dict):
        for k in ("datasets", "files"):
            if isinstance(ents := man.get(k), list): man[k] = [it for it in ents if not isinstance(it, dict) or _proc(it)]
            elif isinstance(ents, dict): man[k] = {ek: ev for ek, ev in ents.items() if not isinstance(ev, dict) or _proc(ev, str(ek))}
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return derived

_NON_OBS_TEMPORAL_TOKENS = ("publication", "pub_", "publish", "birth", "cohort", "release", "updated", "fetched", "accessed", "citation")


def _is_temporal_leak_cell(
    raw_val: str,
    min_cut: datetime.date | None,
    excluded_years: set[int] | None = None,
    date_spans: list[tuple[datetime.date, datetime.date, set[datetime.date], set[int]]] | None = None,
) -> bool:
    ck, cv = _parse_comparable(raw_val)
    excl = excluded_years or set()
    if ck == "date":
        if (min_cut is not None and cv >= min_cut) or (cv.year in excl):
            return True
        for lo_d, hi_d, ok_dates, ok_full_yrs in (date_spans or ()):
            if lo_d <= cv <= hi_d and cv not in ok_dates and cv.year not in ok_full_yrs:
                return True
        return False
    yr: int | None = None
    if ck == "num":
        yr = _decimal_year_int(cv)
    elif ck == "str" and _LEADING_ZERO_INT_RE.match(cv):
        try:
            yr = _decimal_year_int(Decimal(cv))
        except (InvalidOperation, ValueError):
            yr = None
    if yr is not None:
        d_yr = datetime.date(yr, 1, 1)
        explicitly_allowed_jan1 = any(d_yr in ok_dates for _, _, ok_dates, _ in (date_spans or ()))
        if (min_cut is not None and yr >= min_cut.year and not (explicitly_allowed_jan1 and d_yr < min_cut)) or (yr in excl):
            return True
        for lo_d, hi_d, ok_dates, ok_full_yrs in (date_spans or ()):
            if lo_d <= d_yr <= hi_d and d_yr not in ok_dates and yr not in ok_full_yrs:
                return True
        return False
    return False

def _scan_residual_temporal_leaks(
    data_dir: Path,
    cutoffs: list[datetime.date],
    *,
    excluded_years: set[int] | None = None,
    date_spans: list[tuple[datetime.date, datetime.date, set[datetime.date], set[int]]] | None = None,
    exempt_rels: set[str] | None = None,
    leaked_rels: set[str] | None = None,
) -> list[str]:
    excl_yrs = set(excluded_years or ())
    spans = list(date_spans or ())
    if not cutoffs and not excl_yrs and not spans:
        return []
    min_cut = min(cutoffs) if cutoffs else None
    skip, leaks = exempt_rels or set(), []
    for p in sorted(data_dir.rglob("*")):
        if p.is_symlink() or not p.is_file() or p.suffix.lower() != ".csv":
            continue
        rel = p.relative_to(data_dir).as_posix()
        if rel in skip:
            continue
        try:
            raw_b = p.read_bytes()
            if b"\x00" in raw_b:
                leaks.append(f"{rel}: binary/NUL-byte CSV cannot be verified during residual leak scan")
                if leaked_rels is not None:
                    leaked_rels.add(rel)
                continue
            raw_t = raw_b.decode("utf-8-sig", errors="strict")
            reader = csv.reader(io.StringIO(raw_t, newline=""), strict=True)
            header = next(reader, None)
            if header is None:
                continue
            if not header or not any(str(h).strip() for h in header):
                leaks.append(f"{rel}: malformed CSV with blank header row during residual leak scan")
                if leaked_rels is not None:
                    leaked_rels.add(rel)
                continue
            yr_idxs = [
                i for i, c in enumerate(header)
                if c
                and not any(tok in c.strip().lower() for tok in _NON_OBS_TEMPORAL_TOKENS)
                and _TEMPORAL_COL_RE.search(c.strip())
            ]
            n_hit, wide_row = 0, False
            for row in reader:
                if not any(str(c).strip() for c in row):
                    continue
                if len(row) > len(header):
                    wide_row = True
                if yr_idxs and any(
                    idx < len(row) and _is_temporal_leak_cell(row[idx], min_cut, excl_yrs, spans)
                    for idx in yr_idxs
                ):
                    n_hit += 1
            if wide_row:
                leaks.append(f"{rel}: malformed CSV row exceeds header column count {len(header)} during residual leak scan")
                if leaked_rels is not None:
                    leaked_rels.add(rel)
            if n_hit:
                lbl = f">= {min_cut.isoformat()}" if min_cut is not None else "in excluded periods"
                leaks.append(f"{rel}: {n_hit} row(s) {lbl}")
                if leaked_rels is not None:
                    leaked_rels.add(rel)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            leaks.append(f"{rel}: unreadable/non-UTF-8 CSV during residual leak scan ({exc})")
            if leaked_rels is not None:
                leaked_rels.add(rel)
            continue
    return leaks


class HoldoutSealManager:
    """Host-owned, snapshot-safe lifecycle manager for pre-holdout data sealing and single-look freeze."""

    def __init__(self, app_dir: Path, state_dir: Path) -> None:
        self.app_dir, self.state_dir = app_dir.resolve(), state_dir.resolve()
        self.vault_dir = self.state_dir / "sealed_vault" / "data_collected"
        self.stripped_cache_dir = self.state_dir / "sealed_vault" / "data_preholdout_stripped"
        self.ledger_path = self.state_dir / "holdout_seal_ledger.json"

    def load_ledger(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            try:
                if isinstance(doc := json.loads(self.ledger_path.read_text(encoding="utf-8")), dict):
                    return doc
            except Exception:
                pass
        return {
            "schema_version": "4.5", "configured": False, "seal_status": "not_configured", "currently_sealed": False,
            "ever_unlocked": False, "pre_unlock_seal_status": None, "sealed_before_agent_access": False,
            "holdout_looks": 0, "post_unlock_driver_edits": 0, "seen_post_unlock_frozen_digests": [],
            "pre_holdout_freeze_digest": None, "pre_holdout_freeze_files": {}, "pre_unlock_predictions_sha256": {},
            "pre_access_seal_cfg": None, "pre_access_sealed_files": [], "post_stage1_sealed_files": [],
            "n_rows_stripped": 0, "n_cols_stripped": 0,
            "stripped_files": [], "quarantined_files": [], "exempt_files": [], "unsealed_files": [], "residual_leak_warnings": [], "events": [],
        }

    def _save_ledger(self, ledger: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".seal_ledger_", suffix=".tmp", dir=str(self.ledger_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(ledger, indent=2))
            os.replace(tmp, self.ledger_path)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    def export_audit_json(self, ledger: dict[str, Any] | None = None) -> Path:
        led = ledger if ledger is not None else self.load_ledger()
        out_p = self.app_dir / "output" / "holdout_seal_audit.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        integ = self.verify_frozen_integrity(led) if led.get("pre_holdout_freeze_digest") is not None else None
        payload = {
            "schema_version": led.get("schema_version", "4.5"), "configured": bool(led.get("configured")),
            "seal_status": led.get("seal_status"), "pre_unlock_seal_status": led.get("pre_unlock_seal_status"),
            "sealed_before_agent_access": bool(led.get("sealed_before_agent_access")), "currently_sealed": bool(led.get("currently_sealed")),
            "holdout_looks": int(led.get("holdout_looks", 0)), "post_unlock_driver_edits": int(led.get("post_unlock_driver_edits", 0)),
            "strict_single_look": bool(led.get("strict_single_look")),
            "pre_holdout_freeze_digest": led.get("pre_holdout_freeze_digest"), "pre_holdout_freeze_file_count": len(led.get("pre_holdout_freeze_files") or {}),
            "pre_holdout_freeze_files": sorted((led.get("pre_holdout_freeze_files") or {}).keys()),
            "frozen_integrity_ok": integ.get("ok") if isinstance(integ, dict) else None,
            "core_frozen_integrity_ok": integ.get("core_ok") if isinstance(integ, dict) else None,
            "changed_scope": integ.get("changed_scope") if isinstance(integ, dict) else None,
            "changed_details": list(integ.get("changed_details") or []) if isinstance(integ, dict) else [],
            "metadata_schema_violations": list(integ.get("metadata_schema_violations") or []) if isinstance(integ, dict) else [],
            "pre_unlock_predictions_sha256": dict(led.get("pre_unlock_predictions_sha256") or {}),
            "predictions_unchanged": integ.get("predictions_unchanged") if isinstance(integ, dict) else None,
            "frozen_prediction_path_verified": integ.get("frozen_prediction_path_verified") if isinstance(integ, dict) else None,
            "n_rows_stripped": int(led.get("n_rows_stripped", 0)), "n_cols_stripped": int(led.get("n_cols_stripped", 0)),
            **{k: list(led.get(k) or []) for k in ("pre_access_sealed_files", "post_stage1_sealed_files", "stripped_files", "quarantined_files", "exempt_files", "unsealed_files", "residual_leak_warnings", "events")},
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_p

    @staticmethod
    def validation_notice(ledger: dict[str, Any]) -> str:
        if not ledger.get("configured"):
            return ""
        if (ledger.get("pre_unlock_seal_status") or ledger.get("seal_status")) in ("unsealed", "partially_sealed"):
            return "## Holdout validation\n\nThe declared data split was incompletely sealed. Treat these validation results as exploratory.\n\n"
        if int(ledger.get("holdout_looks", 0)) > 1:
            return "## Holdout validation\n\nMultiple frozen model versions were evaluated after unlock. Treat these validation results as exploratory.\n\n"
        return ""

    def _filter_staged_csv(
        self, p: Path, rel: str, m_rules: list[tuple[int, dict[str, Any]]], drop_cols: list[Any],
        rule_hits: dict[int, int], unsealed: list[str], rule_errors: list[str],
        drop_hits: dict[int, int] | None = None,
    ) -> tuple[int, int, bool, bool]:
        try:
            raw_bytes = p.read_bytes()
            if b"\x00" in raw_bytes:
                unsealed.append(f"{rel} (binary/NUL-byte CSV cannot be safely rewritten)")
                p.unlink(missing_ok=True)
                return 0, 0, False, True
            raw_text = raw_bytes.decode("utf-8-sig")
            rows_all = list(csv.reader(io.StringIO(raw_text, newline=""), strict=True))
        except UnicodeDecodeError:
            unsealed.append(f"{rel} (non-UTF-8 CSV cannot be safely rewritten)")
            p.unlink(missing_ok=True)
            return 0, 0, False, True
        except csv.Error as exc:
            unsealed.append(f"{rel} (malformed CSV cannot be safely rewritten: {exc})")
            p.unlink(missing_ok=True)
            return 0, 0, False, True
        except OSError as exc:
            rule_errors.append(f"{rel}: read error {exc}")
            p.unlink(missing_ok=True)
            return 0, 0, False, True
        if not rows_all: return 0, 0, False, False
        header, body = rows_all[0], rows_all[1:]
        if not header or not any(str(h).strip() for h in header):
            unsealed.append(f"{rel} (malformed CSV with blank header row)")
            p.unlink(missing_ok=True)
            return 0, 0, False, True
        if any(any(str(c).strip() for c in row) and len(row) > len(header) for row in body):
            unsealed.append(f"{rel} (malformed CSV row exceeds header column count {len(header)})")
            p.unlink(missing_ok=True)
            return 0, 0, False, True
        drop_idxs: set[int] = set()
        if drop_cols:
            for hi, h in enumerate(header):
                hs = str(h)
                for pi, pat in enumerate(drop_cols):
                    if fnmatch.fnmatch(hs, str(pat)):
                        drop_idxs.add(hi)
                        if drop_hits is not None:
                            drop_hits[pi] = drop_hits.get(pi, 0) + 1
        resolved: list[tuple[list[int], dict[str, Any]]] = []
        missing_explicit_col = False
        for i, r in m_rules:
            col_n, glob_p = str(r.get("column") or ""), str(r.get("glob") or "*")
            if "op" not in r:
                rule_errors.append(f"{rel}: rule[{i}] missing required 'op' key")
                missing_explicit_col = True
                continue
            raw_op = r.get("op")
            norm_op = _normalize_seal_op(raw_op)
            if norm_op is None:
                rule_errors.append(
                    f"{rel}: rule[{i}] unsupported holdout_seal operator {raw_op!r} (allowed: {_SUPPORTED_SEAL_OPS_DESC})"
                )
                missing_explicit_col = True
                continue
            if not (c_idxs := [j for j, h in enumerate(header) if h == col_n]):
                if not any(ch in glob_p for ch in ("*", "?", "[")):
                    rule_errors.append(f"{rel}: rule column {col_n!r} not in header {header[:8]}")
                    missing_explicit_col = True
                continue
            if len(c_idxs) > 1:
                unsealed.append(f"{rel}: ambiguous duplicate seal column header {col_n!r}")
            rule_hits[i] += 1; resolved.append((c_idxs, {**r, "op": norm_op}))
        if missing_explicit_col:
            p.unlink(missing_ok=True)
            return 0, 0, False, True
        kept_body, f_drop, f_pfail, n_nonempty = [], 0, 0, 0
        for row in body:
            if not any(str(c).strip() for c in row):
                continue
            n_nonempty += 1
            excl = False
            for c_idxs, r in resolved:
                for ci in c_idxs:
                    cell_v = row[ci] if ci < len(row) else ""
                    matched, pf = _match_rule(cell_v, r["op"], r.get("value"))
                    f_pfail += int(pf)
                    if matched or pf: excl = True; break
                if excl: break
            if excl: f_drop += 1
            else: kept_body.append([v for i, v in enumerate(row) if i not in drop_idxs] if drop_idxs else row)
        if f_pfail: unsealed.append(f"{rel} ({f_pfail} unparseable cell(s) in seal column)")
        if not (f_drop or drop_idxs): return 0, 0, False, False
        if n_nonempty and not kept_body: p.unlink(); return f_drop, 0, True, True
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow([h for i, h in enumerate(header) if i not in drop_idxs]); w.writerows(kept_body)
        return f_drop, len(drop_idxs), True, False

    @staticmethod
    def _json_safe_cfg(obj: Any, *, _seen: set[int] | None = None) -> Any:
        if isinstance(obj, (datetime.datetime, datetime.date)):
            return obj.isoformat()
        if isinstance(obj, (dict, list, tuple)):
            seen = set() if _seen is None else _seen
            oid = id(obj)
            if oid in seen:
                raise ValueError("Cyclic YAML alias in holdout_seal config")
            seen.add(oid)
            try:
                if isinstance(obj, dict):
                    return {str(k): HoldoutSealManager._json_safe_cfg(v, _seen=seen) for k, v in obj.items()}
                return [HoldoutSealManager._json_safe_cfg(x, _seen=seen) for x in obj]
            finally:
                seen.discard(oid)
        if obj is None or isinstance(obj, (bool, str, int)):
            return obj
        if isinstance(obj, float):
            if _is_finite_float(obj):
                return obj
            raise ValueError(f"Non-finite float in holdout_seal config: {obj!r}")
        raise TypeError(f"Unsupported type in holdout_seal config: {type(obj).__name__}")

    @classmethod
    def _merge_seal_cfgs_checked(
        cls, base: dict[str, Any] | None, extra: dict[str, Any] | None
    ) -> tuple[dict[str, Any], list[str], bool]:
        """Validate both configs before merging so malformed non-list fields are never silently dropped."""
        errs: list[str] = []
        force_quarantine = False
        safe_base: dict[str, Any] | None = None
        safe_extra: dict[str, Any] | None = None
        for label, src in (("pre_access_seal_cfg", base), ("holdout_seal", extra)):
            if src is None:
                continue
            if not isinstance(src, dict):
                errs.append(f"{label} must be a mapping, got {type(src).__name__}")
                force_quarantine = True
                continue
            t_errs = _validate_seal_cfg_tree(src, _path=label)
            if t_errs:
                errs.extend(t_errs)
                force_quarantine = True
                continue
            if label == "pre_access_seal_cfg":
                safe_base = cls._json_safe_cfg(dict(src)) if src else None
            else:
                safe_extra = cls._json_safe_cfg(dict(src)) if src else None
        if not safe_base and not safe_extra:
            return {}, errs, force_quarantine
        if not safe_base:
            return dict(safe_extra or {}), errs, force_quarantine
        if not safe_extra:
            return dict(safe_base), errs, force_quarantine
        merged = dict(safe_base)
        base_mode = str(merged.get("mode") or "tabular_filter").strip().lower()
        extra_mode_raw = safe_extra.get("mode")
        if extra_mode_raw is not None and not isinstance(extra_mode_raw, str):
            errs.append(f"holdout_seal.mode must be a string, got {type(extra_mode_raw).__name__}")
            force_quarantine = True
        extra_mode = str(extra_mode_raw or "").strip().lower() if isinstance(extra_mode_raw, str) else ""
        # Never allow Stage-1 contract to downgrade an active host pre-access seal to literature_only
        if extra_mode and not (extra_mode == "literature_only" and base_mode != "literature_only"):
            merged["mode"] = extra_mode
        for key in ("rules", "drop_columns_matching", "withhold_files", "exempt_files"):
            b_has, e_has = key in merged, key in safe_extra
            b_raw, e_raw = merged.get(key), safe_extra.get(key)
            if b_has and not isinstance(b_raw, list):
                errs.append(f"pre_access_seal_cfg.{key} must be a list, got {type(b_raw).__name__}")
                force_quarantine = True
            if e_has and not isinstance(e_raw, list):
                errs.append(f"holdout_seal.{key} must be a list, got {type(e_raw).__name__}")
                force_quarantine = True
            b_list = list(b_raw) if isinstance(b_raw, list) else []
            e_list = list(e_raw) if isinstance(e_raw, list) else []
            combined: list[Any] = list(b_list)
            seen = {json.dumps(x, sort_keys=True, default=str) for x in combined}
            for item in e_list:
                sig = json.dumps(item, sort_keys=True, default=str)
                if sig not in seen:
                    combined.append(item)
                    seen.add(sig)
            if combined:
                merged[key] = combined
        return merged, errs, force_quarantine

    @staticmethod
    def _merge_seal_cfgs(base: dict[str, Any] | None, extra: dict[str, Any] | None) -> dict[str, Any]:
        merged, _, _ = HoldoutSealManager._merge_seal_cfgs_checked(base, extra)
        return merged

    @staticmethod
    def _norm_manifest_rel(item: Any, hint: str | None = None) -> str | None:
        raw_fn = (item.get("filename") or item.get("path") or item.get("file") or hint) if isinstance(item, dict) else hint
        if not raw_fn:
            return None
        p_fn = Path(str(raw_fn).strip())
        if p_fn.is_absolute() or ".." in p_fn.parts:
            return None
        return (Path(*p_fn.parts[1:]) if p_fn.parts and p_fn.parts[0] == "data_collected" else p_fn).as_posix()

    @classmethod
    def _merge_stage1_manifest_into_vault(cls, data_man_p: Path, vault_man_p: Path, protected_rels: set[str]) -> None:
        """Append ONLY newly acquired Stage-1 manifest entries into `vault_dir/manifest.json` without overwriting vaulted originals."""
        if not data_man_p.is_file() or data_man_p.is_symlink():
            return
        if not vault_man_p.is_file():
            shutil.copy2(data_man_p, vault_man_p)
            return
        try:
            d_man = json.loads(data_man_p.read_text(encoding="utf-8"))
            v_man = json.loads(vault_man_p.read_text(encoding="utf-8"))
        except Exception:
            return
        changed = False
        if isinstance(v_man, dict) and isinstance(d_man, dict):
            for k in ("datasets", "files"):
                d_ents = d_man.get(k)
                if d_ents is None:
                    continue
                v_ents = v_man.get(k)
                if isinstance(d_ents, list):
                    if not isinstance(v_ents, list):
                        v_ents = []
                        v_man[k] = v_ents
                    existing = {r for it in v_ents if (r := cls._norm_manifest_rel(it))}
                    for it in d_ents:
                        rel = cls._norm_manifest_rel(it)
                        if rel and rel not in existing and rel not in protected_rels:
                            v_ents.append(it)
                            existing.add(rel)
                            changed = True
                elif isinstance(d_ents, dict):
                    if not isinstance(v_ents, dict):
                        v_ents = {}
                        v_man[k] = v_ents
                    existing = {r for ek, ev in v_ents.items() if (r := cls._norm_manifest_rel(ev, str(ek)))}
                    for ek, ev in d_ents.items():
                        rel = cls._norm_manifest_rel(ev, str(ek))
                        if rel and rel not in existing and rel not in protected_rels:
                            v_ents[ek] = ev
                            existing.add(rel)
                            changed = True
        elif isinstance(v_man, list) and isinstance(d_man, list):
            existing = {r for it in v_man if (r := cls._norm_manifest_rel(it))}
            for it in d_man:
                rel = cls._norm_manifest_rel(it)
                if rel and rel not in existing and rel not in protected_rels:
                    v_man.append(it)
                    existing.add(rel)
                    changed = True
        if changed:
            vault_man_p.write_text(json.dumps(v_man, indent=2), encoding="utf-8")

    def _sync_new_stage1_files_into_vault(self, data_dir: Path, prior_stripped: set[str], prior_quarantined: set[str]) -> list[str]:
        """Copy newly fetched Stage-1 files from `data_collected/` into `vault_dir` without overwriting vaulted originals or raw manifest."""
        added: list[str] = []
        if not self.vault_dir.is_dir() or not data_dir.is_dir():
            return added
        protected = set(prior_stripped) | set(prior_quarantined)
        for p in sorted(data_dir.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(data_dir).as_posix()
            if rel in protected:
                continue
            dst = self.vault_dir / rel
            if rel == "manifest.json":
                self._merge_stage1_manifest_into_vault(p, dst, protected)
                continue
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_p = tempfile.mkstemp(prefix=".vault_sync_", suffix=".tmp", dir=str(dst.parent))
                try:
                    with p.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh)
                        dst_fh.flush()
                    os.replace(tmp_p, dst)
                except Exception:
                    Path(tmp_p).unlink(missing_ok=True)
                    raise
                added.append(rel)
        return added

    def _collect_pre_unlock_predictions(self) -> dict[str, str]:
        out_dir = self.app_dir / "output"
        if not out_dir.is_dir() or out_dir.is_symlink():
            return {}
        found: dict[str, str] = {}
        for name in _PRE_UNLOCK_PRED_NAMES:
            p = out_dir / name
            if p.is_file() and not p.is_symlink() and p.stat().st_size > 0:
                found[name] = _sha256_file(p)
        return found

    def seal_from_contract(self, *, before_agent_access: bool = False, seal_cfg_override: dict[str, Any] | None = None) -> dict[str, Any]:
        """Parse `decision_contract.yaml['holdout_seal']` (or `seal_cfg_override`) and atomically seal `data_collected/`."""
        led = self.load_ledger()
        if led.get("ever_unlocked") or led.get("seal_status") == "unlocked" or int(led.get("holdout_looks", 0)) > 0:
            return self.enforce_seal_state()
        dc_p, data_dir = self.app_dir / "decision_contract.yaml", self.app_dir / "data_collected"
        if before_agent_access and isinstance(seal_cfg_override, dict) and seal_cfg_override and not data_dir.exists() and not data_dir.is_symlink():
            data_dir.mkdir(parents=True, exist_ok=True)
        if data_dir.is_symlink():
            prior_pre_cfg_sym = led.get("pre_access_seal_cfg") if isinstance(led.get("pre_access_seal_cfg"), dict) else None
            has_cfg_sym = bool(prior_pre_cfg_sym) or (seal_cfg_override is not None and seal_cfg_override != {})
            if not has_cfg_sym and dc_p.is_file() and not dc_p.is_symlink():
                try:
                    dc_sym = yaml.safe_load(dc_p.read_text(encoding="utf-8"))
                    has_cfg_sym = isinstance(dc_sym, dict) and ("holdout_seal" in dc_sym)
                except Exception:
                    has_cfg_sym = True
            if has_cfg_sym:
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                led.update({
                    "configured": True, "seal_status": "unsealed",
                    "currently_sealed": False, "sealed_before_agent_access": False,
                    "unsealed_files": ["data_collected is a symlink which cannot be safely sealed"],
                })
                led["events"].append({"ts": ts, "action": "seal_rejected_symlink", "errors": led["unsealed_files"]})
                self._save_ledger(led)
            return led
        if not data_dir.is_dir():
            return led

        dc_seal_cfg: dict[str, Any] | None = None
        pre_errors: list[str] = []
        force_quarantine_all = False
        if dc_p.is_file() and not dc_p.is_symlink():
            raw_dc_txt = ""
            try:
                raw_dc_txt = dc_p.read_text(encoding="utf-8")
                dc = _load_yaml_strict_unique(raw_dc_txt)
                if dc is None:
                    dc = {}
                if not isinstance(dc, dict):
                    pre_errors.append(f"decision_contract.yaml must be a YAML mapping, got {type(dc).__name__}")
                    force_quarantine_all = True
                elif "holdout_seal" in dc:
                    raw_hs = dc["holdout_seal"]
                    if isinstance(raw_hs, dict):
                        if raw_hs:
                            dc_seal_cfg = raw_hs
                    else:
                        pre_errors.append(f"decision_contract.yaml holdout_seal must be a mapping, got {type(raw_hs).__name__}")
                        force_quarantine_all = True
            except ValueError as exc:
                # Only fail closed on duplicate-key errors when `holdout_seal` is actually present in the contract
                ignore_unrelated_dup = False
                if "Duplicate YAML mapping key" in str(exc):
                    try:
                        fb = yaml.safe_load(raw_dc_txt)
                        if isinstance(fb, dict) and "holdout_seal" not in fb:
                            ignore_unrelated_dup = True
                    except Exception:
                        pass
                if not ignore_unrelated_dup:
                    pre_errors.append(f"decision_contract.yaml parse error: {exc}")
                    force_quarantine_all = True
            except Exception as exc:
                pre_errors.append(f"decision_contract.yaml parse error: {exc}")
                force_quarantine_all = True

        prior_pre_cfg = led.get("pre_access_seal_cfg") if isinstance(led.get("pre_access_seal_cfg"), dict) else None
        has_pre_cfg = bool(prior_pre_cfg)
        prior_pre_ok = bool(led.get("pre_access_seal_ok")) or (bool(led.get("sealed_before_agent_access")) and bool(led.get("currently_sealed")))
        prior_pre_files = set(led.get("pre_access_sealed_files") or [])

        if seal_cfg_override is not None and seal_cfg_override != {}:
            seal_cfg, m_errs, m_quar = self._merge_seal_cfgs_checked(prior_pre_cfg, seal_cfg_override)
        elif has_pre_cfg:
            seal_cfg, m_errs, m_quar = self._merge_seal_cfgs_checked(prior_pre_cfg, dc_seal_cfg)
        elif dc_seal_cfg is not None:
            seal_cfg, m_errs, m_quar = self._merge_seal_cfgs_checked(None, dc_seal_cfg)
        else:
            seal_cfg, m_errs, m_quar = {}, [], False
        pre_errors.extend(m_errs)
        force_quarantine_all = force_quarantine_all or m_quar
        if (not isinstance(seal_cfg, dict) or not seal_cfg) and not pre_errors:
            return led

        raw_mode = seal_cfg.get("mode") if isinstance(seal_cfg, dict) else None
        if raw_mode is not None and not isinstance(raw_mode, str):
            pre_errors.append(f"holdout_seal.mode must be a string, got {type(raw_mode).__name__}")
            force_quarantine_all = True
        mode = str(raw_mode or "tabular_filter").strip().lower() if isinstance(raw_mode, str) else "tabular_filter"
        has_rules_key = isinstance(seal_cfg, dict) and "rules" in seal_cfg
        raw_rules_cfg = seal_cfg.get("rules") if has_rules_key else None
        rules = raw_rules_cfg if isinstance(raw_rules_cfg, list) else []
        has_drop_key = isinstance(seal_cfg, dict) and "drop_columns_matching" in seal_cfg
        raw_drop_cols = seal_cfg.get("drop_columns_matching") if has_drop_key else None
        drop_cols = raw_drop_cols if isinstance(raw_drop_cols, list) else []
        has_withhold_key = isinstance(seal_cfg, dict) and "withhold_files" in seal_cfg
        withhold_specs = seal_cfg.get("withhold_files") if has_withhold_key else []
        has_exempt_key = isinstance(seal_cfg, dict) and "exempt_files" in seal_cfg
        exempt_specs = seal_cfg.get("exempt_files") if has_exempt_key else []
        if mode == "literature_only":
            for k_chk, has_k, val_k in (
                ("rules", has_rules_key, raw_rules_cfg),
                ("withhold_files", has_withhold_key, withhold_specs),
                ("drop_columns_matching", has_drop_key, raw_drop_cols),
                ("exempt_files", has_exempt_key, exempt_specs),
            ):
                if has_k and (not isinstance(val_k, list) or len(val_k) > 0):
                    pre_errors.append(
                        f"holdout_seal.mode='literature_only' contradicts non-empty/invalid {k_chk!r}"
                    )
                    force_quarantine_all = True

        # Pure in-memory validation of seal rules and list fields BEFORE empty-data deferral or staging
        rule_errors: list[str] = list(pre_errors)
        broken_rule_globs: list[str] = []
        withhold_pats: dict[str, bool] = {}
        if has_withhold_key and not isinstance(withhold_specs, list):
            rule_errors.append("withhold_files must be a list of file patterns")
            force_quarantine_all = True
        else:
            for pat in (withhold_specs or []):
                if isinstance(pat, str) and pat.strip(): withhold_pats[pat] = False
                else:
                    rule_errors.append(f"invalid withhold_files pattern {pat!r}")
                    force_quarantine_all = True
        exempt_rels: set[str] = set()
        if has_exempt_key and not isinstance(exempt_specs, list):
            rule_errors.append("exempt_files must be a list of exact relative file paths")
        else:
            for raw_ex in (exempt_specs or []):
                ex_n = raw_ex.removeprefix("./").removeprefix("data_collected/") if (isinstance(raw_ex, str) and raw_ex.strip()) else ""
                if not ex_n or any(c in ex_n for c in ("*", "?", "[")) or Path(ex_n).is_absolute() or ".." in Path(ex_n).parts:
                    rule_errors.append(f"invalid or wildcard exempt_files entry: {raw_ex!r}")
                else: exempt_rels.add(ex_n)

        valid_drop_cols: list[str] = []
        if has_drop_key and not isinstance(raw_drop_cols, list):
            rule_errors.append("drop_columns_matching must be a list of column patterns")
            force_quarantine_all = True
        else:
            for pat in drop_cols:
                if isinstance(pat, str) and pat.strip():
                    valid_drop_cols.append(pat)
                else:
                    rule_errors.append(f"invalid drop_columns_matching pattern {pat!r}")
                    force_quarantine_all = True
        drop_cols = valid_drop_cols
        drop_hits: dict[int, int] = {i: 0 for i in range(len(drop_cols))}
        if has_rules_key and not isinstance(raw_rules_cfg, list):
            rule_errors.append("holdout_seal.rules must be a list of rule dicts")
            force_quarantine_all = True
        indexed_rules: list[tuple[int, dict[str, Any]]] = []

        def _mark_broken_rule(raw_g: Any) -> None:
            nonlocal force_quarantine_all
            if isinstance(raw_g, str) and raw_g.strip():
                broken_rule_globs.append(raw_g)
            else:
                force_quarantine_all = True

        for idx, r in enumerate(rules):
            if not isinstance(r, dict):
                rule_errors.append(f"rule[{idx}]: expected rule dict, got {type(r).__name__}")
                force_quarantine_all = True
                continue
            raw_glob = r.get("glob")
            has_explicit_glob = "glob" in r
            if has_explicit_glob and (not isinstance(raw_glob, str) or not raw_glob.strip()):
                rule_errors.append(f"rule[{idx}] (col={r.get('column')!r}): invalid or null glob pattern {raw_glob!r}")
                force_quarantine_all = True
                continue
            raw_col = r.get("column")
            if not isinstance(raw_col, str) or not raw_col.strip():
                rule_errors.append(f"rule[{idx}] (glob={raw_glob!r}): missing or invalid column name {raw_col!r}")
                _mark_broken_rule(raw_glob)
                continue
            if "op" not in r:
                if "operator" in r:
                    rule_errors.append(f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}): use 'op' instead of 'operator'")
                else:
                    rule_errors.append(f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}): missing required 'op' key")
                _mark_broken_rule(raw_glob)
                continue
            raw_op = r.get("op")
            norm_op = _normalize_seal_op(raw_op)
            if norm_op is None:
                rule_errors.append(
                    f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}): "
                    f"unsupported holdout_seal operator {raw_op!r} (allowed: {_SUPPORTED_SEAL_OPS_DESC})"
                )
                _mark_broken_rule(raw_glob)
                continue
            r_val = r.get("value")
            if (
                "value" not in r
                or r_val is None
                or isinstance(r_val, dict)
                or (isinstance(r_val, float) and not _is_finite_float(r_val))
                or (isinstance(r_val, str) and _parse_comparable(r_val)[0] == "nonfinite")
            ):
                rule_errors.append(
                    f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}, op={norm_op!r}): missing or invalid rule value"
                )
                _mark_broken_rule(raw_glob)
                continue
            if norm_op in ("in", "not_in"):
                if isinstance(r_val, (list, tuple, set)):
                    if len(r_val) == 0:
                        rule_errors.append(
                            f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}, op={norm_op!r}): empty target list"
                        )
                        _mark_broken_rule(raw_glob)
                        continue
                    if any(
                        x is None
                        or isinstance(x, (dict, list, tuple, set))
                        or (isinstance(x, float) and not _is_finite_float(x))
                        or (isinstance(x, str) and _parse_comparable(x)[0] == "nonfinite")
                        for x in r_val
                    ):
                        rule_errors.append(
                            f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}, op={norm_op!r}): invalid element in target list"
                        )
                        _mark_broken_rule(raw_glob)
                        continue
            elif isinstance(r_val, (list, tuple, set)):
                rule_errors.append(
                    f"rule[{idx}] (glob={raw_glob!r}, col={raw_col!r}, op={norm_op!r}): scalar operator cannot take a list value"
                )
                _mark_broken_rule(raw_glob)
                continue
            indexed_rules.append((idx, {**r, "op": norm_op}))

        self.state_dir.mkdir(parents=True, exist_ok=True)
        has_symlinks = any(p.is_symlink() for p in data_dir.rglob("*"))
        if has_symlinks:
            rule_errors.append("data_collected contains symlink(s) which cannot be safely sealed")
            force_quarantine_all = True
        has_non_manifest_data = any(
            (p.is_file() or p.is_symlink()) and p.relative_to(data_dir).as_posix() != "manifest.json"
            for p in data_dir.rglob("*")
        )
        if before_agent_access and isinstance(seal_cfg, dict) and seal_cfg and not m_errs:
            led["pre_access_seal_cfg"] = dict(seal_cfg)
        if has_symlinks:
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            led.update({
                "configured": True, "mode": mode, "seal_status": "unsealed",
                "currently_sealed": False, "sealed_before_agent_access": False,
                "unsealed_files": sorted(set(rule_errors)),
            })
            led["events"].append({"ts": ts, "action": "seal_rejected_symlink", "errors": rule_errors[:10]})
            self._save_ledger(led)
            return led
        if not self.vault_dir.is_dir():
            if before_agent_access and not has_non_manifest_data:
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                led.update({
                    "configured": True, "mode": mode, "seal_status": "unsealed",
                    "currently_sealed": False, "sealed_before_agent_access": False,
                    "unsealed_files": sorted(set(rule_errors)),
                })
                led["events"].append({"ts": ts, "action": "pre_access_deferred_empty_data", "errors": rule_errors[:10]})
                self._save_ledger(led)
                return led
            self.vault_dir.parent.mkdir(parents=True, exist_ok=True)
            _atomic_swap_dir(data_dir, self.vault_dir)
        elif not before_agent_access:
            self._sync_new_stage1_files_into_vault(
                data_dir,
                set(led.get("stripped_files") or []),
                set(led.get("quarantined_files") or []),
            )
        raw_hashes, ts = hash_tree_recursive(self.vault_dir), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        strict_sl = bool(
            led.get("strict_single_look")
            or (isinstance(seal_cfg, dict) and seal_cfg.get("strict_single_look") is True)
            or (isinstance(prior_pre_cfg, dict) and prior_pre_cfg.get("strict_single_look") is True)
        )
        led.update({"configured": True, "mode": mode, "strict_single_look": strict_sl})
        if mode == "literature_only" and not rule_errors:
            led.update({"seal_status": "literature_only", "currently_sealed": False})
            led["events"].append({"ts": ts, "action": "seal_literature_only", "description": str(seal_cfg.get("description") or "")})
            self._save_ledger(led)
            return led

        stage_root = Path(tempfile.mkdtemp(prefix="v3_strip_stage_", dir=str(self.state_dir)))
        try:
            stage_data = stage_root / "data_collected"
            shutil.copytree(self.vault_dir, stage_data, symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks)
            n_rows, n_cols, stripped, unsealed, quarantined = 0, 0, [], [], set()
            rule_hits, cutoffs, excluded_years, date_spans = {idx: 0 for idx, _ in indexed_rules}, [], set(), []
            for _, r in indexed_rules:
                op_r, col_r = r["op"], str(r.get("column") or "").strip().lower()
                if not any(t in col_r for t in ("year", "yr", "date", "period")):
                    continue
                if op_r in (">=", ">"):
                    rk, rv = _parse_comparable(r.get("value"))
                    if rk == "date":
                        cutoffs.append(rv + datetime.timedelta(days=1) if op_r == ">" else rv)
                    elif rk == "num" and (yr := _decimal_year_int(rv)) is not None:
                        cutoffs.append(datetime.date(yr + (1 if op_r == ">" else 0), 1, 1))
                elif op_r in ("not_in", "!="):
                    rv_raw = r.get("value")
                    t_list = list(rv_raw) if (op_r == "not_in" and isinstance(rv_raw, (list, tuple, set))) else [rv_raw]
                    end_dates: list[datetime.date] = []
                    allowed_yrs: set[int] = set()
                    full_allowed_yrs: set[int] = set()
                    allowed_dates: set[datetime.date] = set()
                    for tv in t_list:
                        tk, tval = _parse_comparable(tv)
                        if tk == "date":
                            end_dates.append(tval)
                            allowed_dates.add(tval)
                            allowed_yrs.add(tval.year)
                        elif tk == "num" and (yr := _decimal_year_int(tval)) is not None:
                            end_dates.append(datetime.date(yr, 12, 31))
                            allowed_yrs.add(yr)
                            full_allowed_yrs.add(yr)
                        elif tk == "str" and _LEADING_ZERO_INT_RE.match(tval):
                            try:
                                yr_z = _decimal_year_int(Decimal(tval))
                            except (InvalidOperation, ValueError):
                                yr_z = None
                            if yr_z is not None:
                                end_dates.append(datetime.date(yr_z, 12, 31))
                                allowed_yrs.add(yr_z)
                                full_allowed_yrs.add(yr_z)
                    if end_dates:
                        cutoffs.append(max(end_dates) + datetime.timedelta(days=1))
                        if len(allowed_yrs) >= 2:
                            excluded_years.update(
                                y for y in range(min(allowed_yrs) + 1, max(allowed_yrs)) if y not in allowed_yrs
                            )
                        if allowed_dates:
                            lo_span = min(
                                [min(allowed_dates)]
                                + ([datetime.date(min(full_allowed_yrs), 1, 1)] if full_allowed_yrs else [])
                            )
                            date_spans.append((lo_span, max(end_dates), allowed_dates, full_allowed_yrs))

            for p in sorted(stage_data.rglob("*")):
                if not p.is_file() or p.is_symlink() or (rel := p.relative_to(stage_data).as_posix()) == "manifest.json": continue
                if force_quarantine_all or any(_matches_data_path(rel, pat) for pat in broken_rule_globs):
                    p.unlink(); quarantined.add(rel); continue
                m_rules = [(i, r) for i, r in indexed_rules if _matches_data_path(rel, str(r.get("glob") or "*"))]
                if m_with := [pat for pat in withhold_pats if _matches_data_path(rel, pat)]:
                    for pat in m_with: withhold_pats[pat] = True
                    for i, r in m_rules:
                        if str(r.get("glob") or "*").strip().removeprefix("./") not in ("*", "*.csv", "**/*", "data_collected/*", "data_collected/*.csv"): rule_hits[i] += 1
                    p.unlink(); quarantined.add(rel); continue
                if p.suffix.lower() != ".csv":
                    if m_rules: unsealed.append(f"{rel} (non-CSV format cannot be row-filtered)")
                    continue
                if not m_rules and not drop_cols: continue
                dr, dc_n, was_stripped, was_quar = self._filter_staged_csv(
                    p, rel, m_rules, drop_cols, rule_hits, unsealed, rule_errors, drop_hits=drop_hits,
                )
                n_rows, n_cols = n_rows + dr, n_cols + dc_n
                if was_stripped: stripped.append(rel)
                if was_quar: quarantined.add(rel)

            rule_errors += [f"rule[{i}] (glob={r.get('glob')!r}, col={r.get('column')!r}): matched 0 CSV columns" for i, r in indexed_rules if rule_hits[i] == 0]
            rule_errors += [f"drop_columns_matching pattern {pat!r} matched 0 CSV columns" for i, pat in enumerate(drop_cols) if drop_hits.get(i, 0) == 0]
            rule_errors += [f"withhold_files pattern {pat!r} matched 0 files" for pat, hit in withhold_pats.items() if not hit]
            _update_manifest_hashes(stage_data, raw_hashes, quarantined)
            valid_exempts = set()
            for ex in sorted(exempt_rels):
                if ex in quarantined or ex in stripped or ex in prior_pre_files:
                    rule_errors.append(f"exempt_files entry {ex!r} overlaps a holdout rule or withhold_files target")
                elif not (stage_data / ex).is_file():
                    rule_errors.append(f"exempt_files entry {ex!r} matched 0 files")
                else:
                    valid_exempts.add(ex)
            leaked_aux: set[str] = set()
            leaks = _scan_residual_temporal_leaks(
                stage_data, cutoffs, excluded_years=excluded_years, date_spans=date_spans,
                exempt_rels=valid_exempts, leaked_rels=leaked_aux,
            )
            all_unsealed = sorted(set(unsealed + rule_errors))
            if n_rows == 0 and n_cols == 0 and not quarantined:
                led.update({"seal_status": "unsealed", "currently_sealed": False, "unsealed_files": all_unsealed, "residual_leak_warnings": leaks})
                led["events"].append({"ts": ts, "action": "seal_noop_unsealed", "rule_errors": rule_errors[:10]})
                self._save_ledger(led); return led
            if leaked_aux:
                stripped_set = set(stripped)
                for lrel in sorted(leaked_aux):
                    if lrel not in stripped_set:
                        (stage_data / lrel).unlink(missing_ok=True)
                        quarantined.add(lrel)
                _update_manifest_hashes(stage_data, raw_hashes, quarantined)
            _atomic_swap_dir(stage_data, self.stripped_cache_dir); _atomic_swap_dir(stage_data, data_dir)
            seal_st = "partially_sealed" if (all_unsealed or leaks) else "sealed"
            all_sealed_files = sorted(set(stripped) | set(quarantined))
            if before_agent_access:
                pre_access_files = all_sealed_files
                post_stage1_files: list[str] = []
                eff_before_access = seal_st == "sealed"
                led["pre_access_seal_ok"] = eff_before_access
                led["pre_access_n_rows_stripped"] = n_rows
                led["pre_access_n_cols_stripped"] = n_cols
            elif prior_pre_ok:
                pre_access_files = sorted(prior_pre_files & set(all_sealed_files))
                post_stage1_files = sorted(set(all_sealed_files) - prior_pre_files)
                pre_rows = int(led.get("pre_access_n_rows_stripped", n_rows))
                pre_cols = int(led.get("pre_access_n_cols_stripped", n_cols))
                eff_before_access = (seal_st == "sealed") and (len(post_stage1_files) == 0) and (n_rows <= pre_rows) and (n_cols <= pre_cols)
            else:
                pre_access_files = sorted(prior_pre_files & set(all_sealed_files)) if has_pre_cfg else []
                post_stage1_files = sorted(set(all_sealed_files) - set(pre_access_files))
                eff_before_access = False
            led.update({
                "seal_status": seal_st, "currently_sealed": True, "sealed_before_agent_access": eff_before_access,
                "pre_access_sealed_files": pre_access_files, "post_stage1_sealed_files": post_stage1_files,
                "n_rows_stripped": n_rows, "n_cols_stripped": n_cols, "stripped_files": sorted(stripped),
                "quarantined_files": sorted(quarantined), "exempt_files": sorted(valid_exempts),
                "unsealed_files": all_unsealed, "residual_leak_warnings": leaks,
            })
            led["events"].append({
                "ts": ts, "action": "sealed_pre_agent_access" if before_agent_access else "sealed_preholdout",
                "seal_status": seal_st, "sealed_before_agent_access": eff_before_access,
                "n_rows_stripped": n_rows, "n_cols_stripped": n_cols, "stripped_files": sorted(stripped),
                "quarantined_files": sorted(quarantined),
            })
            self._save_ledger(led); return led
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)

    def _compute_freeze_components(self, led: dict[str, Any]) -> tuple[str, str | None, str, str]:
        model_dir = self.app_dir / "model"
        pre_frozen = set(led.get("pre_holdout_freeze_files") or {})
        if led.get("pre_holdout_freeze_digest") is not None:
            all_f = hash_tree_recursive(model_dir)
            new_cal = {k for k in all_f if k not in pre_frozen and _is_new_calibration_module(k)}
            eff_keys = sorted(pre_frozen | new_cal)
            cur_drv = {k: v for k, v in all_f.items() if k not in pre_frozen and k not in new_cal}
        else:
            cur_cal, cur_drv = select_calibration_freeze_files(model_dir)
            eff_keys = sorted(pre_frozen | set(cur_cal))
        code_dig = hash_selected_files(model_dir, eff_keys) if (eff_keys or led.get("pre_holdout_freeze_digest") is not None) else tree_digest(model_dir)
        state_dig = calibration_state_digest(
            self.app_dir,
            frozen_state_files=led.get("pre_holdout_state_files"),
            frozen_cal_keys=led.get("pre_holdout_cal_json_keys"),
            locked_cal_meta_keys=led.get("pre_holdout_locked_meta_keys"),
        ) if led.get("pre_holdout_cal_state_digest") is not None else None
        base_preds = led.get("pre_unlock_predictions_sha256") if isinstance(led.get("pre_unlock_predictions_sha256"), dict) else {}
        pred_dig = _hash_path_map(self._collect_pre_unlock_predictions()) if (base_preds and led.get("freeze_digest_includes_preds")) else None
        if state_dig is not None and pred_dig is not None:
            frozen_dig = hashlib.sha256(f"code:{code_dig}\nstate:{state_dig}\npreds:{pred_dig}\n".encode("utf-8")).hexdigest()
        elif state_dig is not None:
            frozen_dig = hashlib.sha256(f"code:{code_dig}\nstate:{state_dig}\n".encode("utf-8")).hexdigest()
        else:
            frozen_dig = code_dig
        return code_dig, state_dig, frozen_dig, _hash_path_map(cur_drv)

    def _diagnose_core_changes(self, led: dict[str, Any], *, code_ok: bool, state_ok: bool, preds_ok: bool | None) -> list[str]:
        """Return concrete file/artifact hints explaining which frozen core components changed."""
        details: list[str] = []
        if not code_ok:
            model_dir = self.app_dir / "model"
            pre_map = dict(led.get("pre_holdout_freeze_files") or {})
            all_f = hash_tree_recursive(model_dir)
            for rel, sha in sorted(pre_map.items()):
                cur = all_f.get(rel)
                if cur is None:
                    details.append(f"model/{rel} (deleted)")
                elif cur != sha:
                    details.append(f"model/{rel} (modified)")
            for rel in sorted(all_f):
                if rel not in pre_map and _is_new_calibration_module(rel):
                    details.append(f"model/{rel} (new_calibration_module)")
        if preds_ok is False:
            base_preds = dict(led.get("pre_unlock_predictions_sha256") or {})
            cur_preds = self._collect_pre_unlock_predictions()
            for name, sha in sorted(base_preds.items()):
                if name not in cur_preds:
                    details.append(f"output/{name} (deleted)")
                elif cur_preds[name] != sha:
                    details.append(f"output/{name} (modified)")
            for name in sorted(cur_preds):
                if name not in base_preds:
                    details.append(f"output/{name} (added)")
        if not state_ok:
            pre_sf = set(led.get("pre_holdout_state_files") or ())
            cur_sf = set(_list_calibration_state_files(self.app_dir))
            for rel in sorted(cur_sf - pre_sf):
                offending = ""
                if _STANDALONE_REPLAY_JSON_RE.match(Path(rel).name.lower()):
                    try:
                        rdoc = json.loads((self.app_dir / "output" / rel).read_text(encoding="utf-8", errors="replace"))
                        if isinstance(rdoc, dict):
                            h_hits, _ = _scan_post_unlock_payload(rdoc)
                            if h_hits:
                                offending = f": {', '.join(h_hits[:4])}"
                        else:
                            offending = ": non_dict_json"
                    except Exception:
                        offending = ": unreadable_json"
                details.append(f"output/{rel} (new_state_or_refit_payload{offending})")
            for rel in sorted(pre_sf - cur_sf):
                if not (self.app_dir / "output" / rel).is_file():
                    details.append(f"output/{rel} (deleted)")
            if not any(d.startswith("output/") for d in details):
                details.append("output/calibration.json_or_preholdout_state (modified)")
        return details[:12]

    def verify_frozen_integrity(self, ledger: dict[str, Any] | None = None) -> dict[str, Any]:
        """Verify frozen calibration code + `calibration.json`/posterior state + optional pre-unlock predictions against unlock baseline."""
        led = ledger if ledger is not None else self.load_ledger()
        base = led.get("pre_holdout_freeze_digest")
        if base is None:
            return {
                "ok": True, "core_ok": True, "code_unchanged": True, "state_unchanged": True,
                "predictions_unchanged": None, "frozen_prediction_path_verified": None,
                "changed_scope": None, "changed_details": [], "metadata_schema_violations": [],
                "holdout_looks": int(led.get("holdout_looks", 0)), "baseline_digest": None, "current_digest": None,
            }
        code_dig, state_dig, cur_dig, _ = self._compute_freeze_components(led)
        c_ok = True if led.get("pre_holdout_code_digest") is None else (code_dig == led.get("pre_holdout_code_digest"))
        s_ok = True if led.get("pre_holdout_cal_state_digest") is None else (state_dig == led.get("pre_holdout_cal_state_digest"))
        base_preds = led.get("pre_unlock_predictions_sha256") if isinstance(led.get("pre_unlock_predictions_sha256"), dict) else {}
        preds_ok: bool | None = None
        if base_preds:
            cur_preds = self._collect_pre_unlock_predictions()
            preds_ok = (cur_preds == base_preds)
        core_ok = (cur_dig == base) and (preds_ok is not False)
        schema_viols = _collect_post_unlock_schema_violations(
            self.app_dir,
            frozen_state_files=led.get("pre_holdout_state_files"),
            frozen_cal_keys=led.get("pre_holdout_cal_json_keys"),
            locked_cal_meta_keys=led.get("pre_holdout_locked_meta_keys"),
            baseline_violations=led.get("pre_holdout_schema_violations"),
        )
        ok = core_ok and (not schema_viols)
        frozen_path_ok = (bool(core_ok) and bool(c_ok) and bool(s_ok) and bool(preds_ok)) if base_preds else None
        changed_details: list[str] = []
        if ok:
            scope = None
        elif not core_ok:
            changed_details = self._diagnose_core_changes(led, code_ok=c_ok, state_ok=s_ok, preds_ok=preds_ok)
            if preds_ok is False:
                scope = "pre_unlock_predictions"
            else:
                scope = "code_and_state" if (not c_ok and not s_ok) else ("code" if not c_ok else ("state" if not s_ok else "frozen_model"))
        else:
            scope = "metadata_schema"
            changed_details = list(schema_viols[:12])
        return {
            "ok": ok, "core_ok": core_ok, "code_unchanged": c_ok, "state_unchanged": s_ok,
            "predictions_unchanged": preds_ok, "frozen_prediction_path_verified": frozen_path_ok,
            "changed_scope": scope, "changed_details": changed_details,
            "metadata_schema_violations": schema_viols[:12],
            "holdout_looks": int(led.get("holdout_looks", 0)),
            "baseline_digest": base, "current_digest": cur_dig,
        }

    def freeze_pre_holdout_readonly(self, ledger: dict[str, Any] | None = None) -> int:
        """Clear write permission bits (`mode & ~0o222`) on frozen calibration modules, posterior state, and pre-unlock predictions."""
        led = ledger if ledger is not None else self.load_ledger()
        if led.get("currently_sealed") or led.get("seal_status") != "unlocked": return 0
        n_locked, app_root = 0, self.app_dir.resolve()
        pred_names = tuple((led.get("pre_unlock_predictions_sha256") or {}).keys())
        out_rels = list(dict.fromkeys(list(led.get("pre_holdout_state_files") or ()) + list(pred_names)))
        for base, rels, check_cal in (
            (self.app_dir / "model", (led.get("pre_holdout_freeze_files") or {}).keys(), True),
            (self.app_dir / "output", out_rels, False),
        ):
            for rel in rels:
                if (check_cal and not _is_calibration_freeze_file(str(rel))) or (not check_cal and any(str(rel).lower().endswith(s) for s in _STATE_IMG_DOC_SUFS)):
                    continue
                if (p := base / rel).is_file() and not p.is_symlink():
                    try:
                        rp = p.resolve()
                        if app_root in rp.parents: os.chmod(rp, rp.stat().st_mode & ~0o222); n_locked += 1
                    except OSError: pass
        return n_locked

    def unlock_for_holdout(self) -> dict[str, Any]:
        """Freeze Stage-2a calibration files + fitted state + optional pre-unlock predictions and atomically restore raw `sealed_vault/`."""
        led = self.load_ledger()
        was_sealed = bool(led.get("currently_sealed"))
        if led.get("pre_holdout_freeze_digest") is None:
            frozen_map, _ = select_calibration_freeze_files(self.app_dir / "model")
            state_files = sorted(set(_list_calibration_state_files(self.app_dir)) | set(_list_existing_replay_files(self.app_dir)))
            locked_meta_keys = _list_locked_preunlock_meta_keys(self.app_dir)
            cal_keys = _list_calibration_json_keys(self.app_dir, locked_top_keys=set(locked_meta_keys))
            pred_hashes = self._collect_pre_unlock_predictions()
            pre_schema_viols = _collect_post_unlock_schema_violations(
                self.app_dir,
                frozen_state_files=state_files,
                frozen_cal_keys=cal_keys,
                locked_cal_meta_keys=locked_meta_keys,
            )
            led.update({
                "pre_holdout_freeze_files": frozen_map, "pre_holdout_state_files": state_files,
                "pre_holdout_cal_json_keys": cal_keys,
                "pre_holdout_locked_meta_keys": locked_meta_keys,
                "pre_holdout_schema_violations": pre_schema_viols,
                "pre_holdout_cal_state_digest": calibration_state_digest(
                    self.app_dir,
                    frozen_state_files=state_files,
                    frozen_cal_keys=cal_keys,
                    locked_cal_meta_keys=locked_meta_keys,
                ),
                "pre_unlock_predictions_sha256": pred_hashes,
                "freeze_digest_includes_preds": True,
            })
            code_dig, _, f_dig, d_dig = self._compute_freeze_components(led)
            led.update({"pre_holdout_code_digest": code_dig, "pre_holdout_freeze_digest": f_dig, "last_post_unlock_driver_digest": d_dig, "post_unlock_driver_edits": 0})
        if self.vault_dir.is_dir(): _atomic_swap_dir(self.vault_dir, self.app_dir / "data_collected")
        led["currently_sealed"] = False
        if not led.get("ever_unlocked"): led["pre_unlock_seal_status"] = led.get("seal_status")
        led["ever_unlocked"] = True
        if led.get("seal_status") in ("sealed", "partially_sealed"): led["seal_status"] = "unlocked"
        if was_sealed:
            _, _, cur_dig, _ = self._compute_freeze_components(led)
            seen = list(led.get("seen_post_unlock_frozen_digests") or [])
            if cur_dig not in seen: seen.append(cur_dig); led["seen_post_unlock_frozen_digests"] = seen
            led["holdout_looks"] = max(int(led.get("holdout_looks", 0)), len(seen), 1)
            led["events"].append({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "action": "unlocked_holdout", "holdout_looks": led["holdout_looks"], "frozen_digest": cur_dig[:16]})
        self._save_ledger(led); self.freeze_pre_holdout_readonly(led); self.export_audit_json(led)
        return led

    def record_post_unlock_evaluation(self, *, label: str = "verify") -> dict[str, Any]:
        """Track post-unlock mutations to frozen calibration code/state & unconditionally re-export audit JSON."""
        led = self.load_ledger()
        if not led.get("configured") or led.get("currently_sealed"): return led
        if led.get("seal_status") == "unlocked":
            code_dig, state_dig, cur_dig, drv_dig = self._compute_freeze_components(led)
            dirty, seen = False, list(led.get("seen_post_unlock_frozen_digests") or [])
            if cur_dig not in seen:
                seen.append(cur_dig); led["seen_post_unlock_frozen_digests"] = seen
                led["holdout_looks"] = max(int(led.get("holdout_looks", 0)), len(seen))
                c_chg = led.get("pre_holdout_code_digest") is not None and code_dig != led.get("pre_holdout_code_digest")
                s_chg = led.get("pre_holdout_cal_state_digest") is not None and state_dig != led.get("pre_holdout_cal_state_digest")
                base_preds = led.get("pre_unlock_predictions_sha256") if isinstance(led.get("pre_unlock_predictions_sha256"), dict) else {}
                p_chg = bool(base_preds) and (self._collect_pre_unlock_predictions() != base_preds)
                scope = "pre_unlock_predictions" if p_chg else ("code_and_state" if (c_chg and s_chg) else ("code" if c_chg else ("state" if s_chg else "frozen_model")))
                details = self._diagnose_core_changes(led, code_ok=not c_chg, state_ok=not s_chg, preds_ok=(not p_chg if base_preds else None))
                led["events"].append({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "action": "post_unlock_eval_modified_frozen_model",
                    "label": label, "changed_scope": scope, "changed_details": details[:8],
                    "holdout_looks": led["holdout_looks"], "frozen_digest": cur_dig[:16],
                })
                dirty = True
            else:
                schema_viols = _collect_post_unlock_schema_violations(
                    self.app_dir,
                    frozen_state_files=led.get("pre_holdout_state_files"),
                    frozen_cal_keys=led.get("pre_holdout_cal_json_keys"),
                    locked_cal_meta_keys=led.get("pre_holdout_locked_meta_keys"),
                    baseline_violations=led.get("pre_holdout_schema_violations"),
                )
                if schema_viols:
                    sig = tuple(schema_viols[:8])
                    last_sig = tuple(led.get("last_metadata_schema_violations") or ())
                    if sig != last_sig:
                        led["last_metadata_schema_violations"] = list(sig)
                        led["events"].append({
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "action": "post_unlock_metadata_schema_violation",
                            "label": label, "changed_scope": "metadata_schema",
                            "violations": list(sig), "holdout_looks": led["holdout_looks"],
                        })
                        dirty = True
                elif led.get("last_metadata_schema_violations"):
                    led["last_metadata_schema_violations"] = []
                    dirty = True
            if drv_dig != str(led.get("last_post_unlock_driver_digest") or ""):
                led["last_post_unlock_driver_digest"] = drv_dig; led["post_unlock_driver_edits"] = int(led.get("post_unlock_driver_edits", 0)) + 1; dirty = True
            if dirty: self._save_ledger(led)
        self.export_audit_json(led)
        return led

    def enforce_seal_state(self) -> dict[str, Any]:
        """Re-apply authoritative sealed or unlocked `data_collected/` state after any snapshot restore."""
        led = self.load_ledger()
        if not led.get("configured"): return led
        src = self.stripped_cache_dir if led.get("currently_sealed") else self.vault_dir
        if src.is_dir(): _atomic_swap_dir(src, self.app_dir / "data_collected")
        if not led.get("currently_sealed") and led.get("seal_status") in ("unlocked", "unsealed", "partially_sealed", "literature_only"):
            if led.get("seal_status") == "unlocked": self.freeze_pre_holdout_readonly(led)
            self.export_audit_json(led)
        return led

    def dry_run_seal_check(self) -> dict[str, Any]:
        """Read-only, zero-side-effect dry run of `seal_from_contract()` before sealing locks Stage 1."""
        contract_p, data_dir = self.app_dir / "decision_contract.yaml", self.app_dir / "data_collected"
        live_led = self.load_ledger()
        prior_pre_cfg = live_led.get("pre_access_seal_cfg") if isinstance(live_led.get("pre_access_seal_cfg"), dict) else None
        if (not contract_p.is_file() or contract_p.is_symlink()) and not prior_pre_cfg:
            return {"configured": False, "predicted_seal_status": "not_configured", "ok": True}
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="v3_seal_dryrun_", dir=str(self.state_dir)) as td:
                tmp_app, tmp_state = Path(td) / "app", Path(td) / "state"; tmp_app.mkdir(parents=True, exist_ok=True)
                if contract_p.is_file() and not contract_p.is_symlink():
                    shutil.copy2(contract_p, tmp_app / "decision_contract.yaml")
                tmp_data = tmp_app / "data_collected"
                if self.vault_dir.is_dir():
                    shutil.copytree(self.vault_dir, tmp_data, symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks)
                    if data_dir.is_dir() and not data_dir.is_symlink():
                        protected = set(live_led.get("stripped_files") or []) | set(live_led.get("quarantined_files") or [])
                        for p in sorted(data_dir.rglob("*")):
                            if not p.is_file() or p.is_symlink():
                                continue
                            rel = p.relative_to(data_dir).as_posix()
                            if rel in protected:
                                continue
                            dst = tmp_data / rel
                            if rel == "manifest.json":
                                self._merge_stage1_manifest_into_vault(p, dst, protected)
                            elif not dst.exists():
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(p, dst)
                elif data_dir.is_dir() and not data_dir.is_symlink():
                    shutil.copytree(data_dir, tmp_data, symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks)
                else:
                    tmp_data.mkdir(parents=True, exist_ok=True)
                tmp_mgr = HoldoutSealManager(tmp_app, tmp_state)
                if prior_pre_cfg:
                    seed_led = tmp_mgr.load_ledger()
                    seed_led["pre_access_seal_cfg"] = prior_pre_cfg
                    seed_led["pre_access_sealed_files"] = list(live_led.get("pre_access_sealed_files") or [])
                    seed_led["pre_access_seal_ok"] = bool(live_led.get("pre_access_seal_ok")) or (
                        bool(live_led.get("sealed_before_agent_access")) and bool(live_led.get("currently_sealed"))
                    )
                    seed_led["strict_single_look"] = bool(live_led.get("strict_single_look"))
                    tmp_mgr._save_ledger(seed_led)
                live_root_symlink = data_dir.is_symlink()
                live_has_symlinks = live_root_symlink or (data_dir.is_dir() and any(p.is_symlink() for p in data_dir.rglob("*")))
                led = tmp_mgr.seal_from_contract()
                if live_has_symlinks and led.get("configured"):
                    msg = (
                        "data_collected is a symlink which cannot be safely sealed"
                        if live_root_symlink
                        else "data_collected contains symlink(s) which cannot be safely sealed"
                    )
                    un_list = sorted(set(list(led.get("unsealed_files") or []) + [msg]))
                    led.update({"seal_status": "unsealed", "currently_sealed": False, "unsealed_files": un_list})
        except (OSError, ValueError, TypeError, RecursionError, csv.Error) as exc:
            return {"configured": True, "predicted_seal_status": "dry_run_error", "unsealed_files": [f"dry-run seal error: {exc}"], "residual_leak_warnings": [], "ok": False}
        configured, status = bool(led.get("configured")), str(led.get("seal_status") or "not_configured")
        return {"configured": configured, "predicted_seal_status": status, "n_rows_stripped": int(led.get("n_rows_stripped", 0)), "n_cols_stripped": int(led.get("n_cols_stripped", 0)), **{k: list(led.get(k) or []) for k in ("stripped_files", "quarantined_files", "exempt_files", "unsealed_files", "residual_leak_warnings")}, "ok": (not configured) or status in ("sealed", "literature_only")}
