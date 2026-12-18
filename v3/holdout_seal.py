"""Transactional, host-managed pre-holdout data seal, single-look freeze, and exposure ledger."""
from __future__ import annotations

import csv, datetime, errno, fnmatch, hashlib, io, json, os, re, shutil, tempfile, time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import yaml

from v3._contract_utils import (
    is_holdout_fit_split as _is_holdout_fit_split,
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

_STAGE2A_FROZEN_CORE_FILES = (
    "calibration.json",
    "calibration_fit.csv",
    "calibration_diagnostics_timeseries.csv",
    "pivotal_target_checks.json",
    "stream_metadata.json",
    "posterior_diagnostics.json",
)
_STANDALONE_REPLAY_FILE_RE = re.compile(
    r"^(?:holdout_eval|holdout_fit|trial_replay|rct_replay|prospective_eval|unblinded_eval)[a-z0-9_-]*\.(?:json|csv)$"
)
_STATE_IMG_DOC_SUFS = (".png", ".pdf", ".svg", ".jpg", ".jpeg", ".md", ".txt", ".log", ".html", ".geojson", ".topojson", ".docx")
_STATE_BIN_SUFS = (".npz", ".npy", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".hdf5", ".nc", ".rds", ".rdata")
_STATE_TOKENS = frozenset("posterior posteriors param params parameter parameters draws trace traces samples fit_state frozen theta smc mcmc amis laplace mle chains loglik log_lik refit stacking".split())
_STATE_SUBSTRS = ("posterior", "mcmc", "draws", "chains", "trace", "stacking")
_STATE_COMPOUND = ("fit_state", "calibration_state", "cal_state", "model_state", "frozen_")
_STATE_SKIP = frozenset(
    "calibration.json calibration_fit.csv calibration_diagnostics_timeseries.csv pivotal_target_checks.json "
    "stream_metadata.json posterior_diagnostics.json holdout_eval.json holdout_fit.csv "
    "observation_provenance.json holdout_seal_audit.json holdout_evaluations_log.json verifier_report.json "
    "policy_gate.json claim_review.json claim_provenance.json v3_handoff.json traceability.json contract_audit.json "
    "answer.json scenarios.csv scenarios.json sensitivity.json publication_brief.md governance_appendix.md".split()
)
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

def _list_stage2a_core_output_files(app_dir: Path) -> list[str]:
    """Return sorted Stage-2a core output files under `output/` that are byte-frozen and read-only after unlock."""
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return []
    rels: list[str] = []
    for name in _STAGE2A_FROZEN_CORE_FILES:
        p = out_dir / name
        if p.is_file() and not p.is_symlink():
            rels.append(name)
    for extra in sorted(out_dir.glob("calibration_fit_*.csv")):
        if extra.is_file() and not extra.is_symlink():
            rel = extra.relative_to(out_dir).as_posix()
            if rel not in rels:
                rels.append(rel)
    return sorted(rels)


def _list_existing_replay_files(app_dir: Path) -> list[str]:
    """Return any standalone holdout/replay files already present in `output/` at unlock so they stay byte-frozen."""
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return []
    return [
        p.relative_to(out_dir).as_posix()
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and not p.is_symlink() and _STANDALONE_REPLAY_FILE_RE.match(p.name.lower())
    ]


def _list_calibration_state_files(app_dir: Path) -> list[str]:
    """Return posterior/sampler/stacking state files in `output/` (excludes Stage-2b holdout_eval/holdout_fit & downstream policy tables)."""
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
        if rel.startswith("calibration_fit_") and nl.endswith(".csv"):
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


def _hash_output_files(app_dir: Path, rels: list[str] | set[str]) -> dict[str, str]:
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {}
    out: dict[str, str] = {}
    for rel in sorted(rels):
        p = out_dir / rel
        if p.is_file() and not p.is_symlink():
            out[rel] = _sha256_file(p)
    return out


def calibration_state_digest(
    app_dir: Path,
    *,
    frozen_state_files: list[str] | None = None,
    frozen_core_files: list[str] | None = None,
) -> str:
    """Raw byte SHA-256 digest over frozen Stage-2a outputs (`calibration.json`, `calibration_fit.csv`, posterior files).

    Stage-2a artifacts are frozen read-only (`0444`) at unlock; Stage-2b writes post-unlock holdout scoring
    exclusively to separate `output/holdout_eval.json` and `output/holdout_fit.csv` files (zero key regexes).
    """
    out_dir, h = app_dir / "output", hashlib.sha256()
    if not out_dir.is_dir() or out_dir.is_symlink():
        return h.hexdigest()
    core_rels = sorted(set(frozen_core_files or ()) | set(_list_stage2a_core_output_files(app_dir)))
    for rel in core_rels:
        p = out_dir / rel
        h.update(f"core:{rel}:{_sha256_file(p) if (p.is_file() and not p.is_symlink()) else 'MISSING'}\n".encode("utf-8"))
    for rel in sorted(set(_list_calibration_state_files(app_dir)) | set(frozen_state_files or ())):
        p = out_dir / rel
        h.update(f"state:{rel}:{_sha256_file(p) if (p.is_file() and not p.is_symlink()) else 'MISSING'}\n".encode("utf-8"))
    return h.hexdigest()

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
            "vault_holdout_file_sha256": {},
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
            "pre_holdout_core_hashes": dict(led.get("pre_holdout_core_hashes") or {}),
            "pre_holdout_state_hashes": dict(led.get("pre_holdout_state_hashes") or {}),
            "frozen_integrity_ok": integ.get("ok") if isinstance(integ, dict) else None,
            "core_frozen_integrity_ok": integ.get("core_ok") if isinstance(integ, dict) else None,
            "changed_scope": integ.get("changed_scope") if isinstance(integ, dict) else None,
            "changed_details": list(integ.get("changed_details") or []) if isinstance(integ, dict) else [],
            "metadata_schema_violations": list(integ.get("metadata_schema_violations") or []) if isinstance(integ, dict) else [],
            "pre_unlock_predictions_sha256": dict(led.get("pre_unlock_predictions_sha256") or {}),
            "vault_holdout_file_sha256": dict(led.get("vault_holdout_file_sha256") or {}),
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
                "vault_holdout_file_sha256": {
                    rel: raw_hashes[rel]
                    for rel in sorted(set(stripped) | set(quarantined))
                    if rel in raw_hashes
                },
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
            frozen_core_files=led.get("pre_holdout_core_files"),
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
        """Return concrete file hints explaining which byte-frozen core components changed."""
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
            pre_core_hashes = dict(led.get("pre_holdout_core_hashes") or {})
            cur_core_files = set(_list_stage2a_core_output_files(self.app_dir))
            cur_core_hashes = _hash_output_files(self.app_dir, set(pre_core_hashes.keys()) | cur_core_files)
            for rel in sorted(cur_core_files - set(pre_core_hashes.keys())):
                details.append(f"output/{rel} (new_core_file)")
            for rel, sha in sorted(pre_core_hashes.items()):
                cur = cur_core_hashes.get(rel)
                if cur is None:
                    details.append(f"output/{rel} (deleted)")
                elif cur != sha:
                    details.append(f"output/{rel} (modified)")
            pre_sf = set(led.get("pre_holdout_state_files") or ())
            pre_state_hashes = dict(led.get("pre_holdout_state_hashes") or {})
            cur_sf = set(_list_calibration_state_files(self.app_dir))
            cur_state_hashes = _hash_output_files(self.app_dir, pre_sf | cur_sf)
            for rel in sorted(cur_sf - pre_sf):
                details.append(f"output/{rel} (new_state_file)")
            for rel in sorted(pre_sf):
                cur = cur_state_hashes.get(rel)
                if cur is None:
                    details.append(f"output/{rel} (deleted)")
                elif rel in pre_state_hashes and cur != pre_state_hashes[rel]:
                    details.append(f"output/{rel} (modified)")
            if not any(d.startswith("output/") for d in details):
                details.append("output/frozen_stage2a_state (modified)")
        return details[:12]

    def verify_frozen_integrity(self, ledger: dict[str, Any] | None = None) -> dict[str, Any]:
        """Verify byte-frozen Stage-2a code, outputs, posterior state, and optional pre-unlock predictions against unlock baseline."""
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
        ok = core_ok
        frozen_path_ok = (bool(core_ok) and bool(c_ok) and bool(s_ok) and bool(preds_ok)) if base_preds else None
        changed_details: list[str] = []
        if ok:
            scope = None
        else:
            changed_details = self._diagnose_core_changes(led, code_ok=c_ok, state_ok=s_ok, preds_ok=preds_ok)
            if preds_ok is False:
                scope = "pre_unlock_predictions"
            else:
                scope = "code_and_state" if (not c_ok and not s_ok) else ("code" if not c_ok else ("state" if not s_ok else "frozen_model"))
        return {
            "ok": ok, "core_ok": core_ok, "code_unchanged": c_ok, "state_unchanged": s_ok,
            "predictions_unchanged": preds_ok, "frozen_prediction_path_verified": frozen_path_ok,
            "changed_scope": scope, "changed_details": changed_details,
            "metadata_schema_violations": [],
            "holdout_looks": int(led.get("holdout_looks", 0)),
            "baseline_digest": base, "current_digest": cur_dig,
        }

    def freeze_pre_holdout_readonly(self, ledger: dict[str, Any] | None = None) -> int:
        """Clear write permission bits (`mode & ~0o222`) on frozen Stage-2a modules, core outputs, posterior state, and pre-unlock predictions."""
        led = ledger if ledger is not None else self.load_ledger()
        if led.get("currently_sealed") or led.get("seal_status") != "unlocked": return 0
        n_locked, app_root = 0, self.app_dir.resolve()
        pred_names = tuple((led.get("pre_unlock_predictions_sha256") or {}).keys())
        out_rels = list(dict.fromkeys(
            list(led.get("pre_holdout_core_files") or ())
            + list(led.get("pre_holdout_state_files") or ())
            + list(pred_names)
        ))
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
        """Byte-freeze Stage-2a calibration modules, core outputs, posterior state, and optional pre-unlock predictions, then restore raw `sealed_vault/`."""
        led = self.load_ledger()
        was_sealed = bool(led.get("currently_sealed"))
        if led.get("pre_holdout_freeze_digest") is None:
            frozen_map, _ = select_calibration_freeze_files(self.app_dir / "model")
            core_files = _list_stage2a_core_output_files(self.app_dir)
            state_files = sorted(set(_list_calibration_state_files(self.app_dir)) | set(_list_existing_replay_files(self.app_dir)))
            core_hashes = _hash_output_files(self.app_dir, core_files)
            state_hashes = _hash_output_files(self.app_dir, state_files)
            pred_hashes = self._collect_pre_unlock_predictions()
            led.update({
                "pre_holdout_freeze_files": frozen_map,
                "pre_holdout_core_files": core_files,
                "pre_holdout_core_hashes": core_hashes,
                "pre_holdout_state_files": state_files,
                "pre_holdout_state_hashes": state_hashes,
                "pre_holdout_cal_state_digest": calibration_state_digest(
                    self.app_dir,
                    frozen_state_files=state_files,
                    frozen_core_files=core_files,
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
        """Track post-unlock mutations to byte-frozen Stage-2a code/outputs & unconditionally re-export audit JSON."""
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
            if drv_dig != str(led.get("last_post_unlock_driver_digest") or ""):
                led["last_post_unlock_driver_digest"] = drv_dig; led["post_unlock_driver_edits"] = int(led.get("post_unlock_driver_edits", 0)) + 1; dirty = True
            if dirty: self._save_ledger(led)
        self.export_audit_json(led)
        return led

    def reconcile_rolled_back_metadata_attempt(self, pre_digests: list[str] | None) -> bool:
        """Revert phantom holdout_looks increments from a rolled-back repair that touched ONLY stream_metadata.json (#556 #2).

        Strictly preserves monotonic holdout_looks for any modification to model/, calibration.json,
        posterior_draws*, or pre_unlock_holdout_predictions.csv (zero peek-and-reset bypass).
        """
        if not pre_digests:
            return False
        led = self.load_ledger()
        if not led.get("configured") or led.get("currently_sealed") or led.get("seal_status") != "unlocked":
            return False
        seen = list(led.get("seen_post_unlock_frozen_digests") or [])
        added = [d for d in seen if d not in pre_digests]
        if not added:
            return False
        integ = self.verify_frozen_integrity(led)
        if not (
            integ.get("core_ok") is True
            and integ.get("code_unchanged") is True
            and integ.get("state_unchanged") is True
            and integ.get("predictions_unchanged") is not False
            and integ.get("current_digest") == led.get("pre_holdout_freeze_digest")
        ):
            return False
        events = list(led.get("events") or [])
        meta_only_prefixes = ("output/stream_metadata.json ",)
        for dig in added:
            short_d = str(dig)[:16]
            matching_evs = [
                ev for ev in events
                if isinstance(ev, dict)
                and ev.get("action") == "post_unlock_eval_modified_frozen_model"
                and str(ev.get("frozen_digest") or "") == short_d
            ]
            if not matching_evs:
                return False
            for ev in matching_evs:
                if ev.get("changed_scope") != "state":
                    return False
                dets = [str(x) for x in (ev.get("changed_details") or []) if x]
                if not dets or not all(d.startswith(meta_only_prefixes) for d in dets):
                    return False
        reverted_attempts = list(led.get("rolled_back_metadata_attempts") or [])
        reverted_attempts.append({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reverted_digests": [str(d)[:16] for d in added],
            "reason": "rolled_back_stage3_stream_metadata_only",
        })
        kept = [d for d in seen if d in pre_digests]
        led["seen_post_unlock_frozen_digests"] = kept
        led["holdout_looks"] = max(len(kept), 1)
        led["rolled_back_metadata_attempts"] = reverted_attempts
        led["events"].append({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "action": "reconciled_rolled_back_metadata_attempt",
            "reverted_digests": [str(d)[:16] for d in added],
            "holdout_looks": led["holdout_looks"],
        })
        self._save_ledger(led)
        self.export_audit_json(led)
        return True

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
