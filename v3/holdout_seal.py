"""Transactional, host-managed pre-holdout data seal and append-only exposure ledger.

Design invariants (hardened by v3.5.2 Goodhart + Pre-Merge Cross-Model PR Diff reviews):
  1. Raw Stage-1 `data_collected/` + raw `manifest.json` are archived once into
     `state_dir/sealed_vault/data_collected/` (never overwritten on resume!).
  2. Directory replacements stage beside the destination. If OverlayFS refuses a directory
     rename, the old tree is copied before removal. Symlinks are never followed during replacement.
  3. Tabular CSV holdout stripping uses index-based `csv.reader`/`csv.writer` (preserving duplicate
     headers/columns cleanly), real chronological `datetime.date` parsing (`YYYY-M-D`, `YYYY/M/D`,
     ISO timestamps — zero lexicographic string-date leaks!), quarantines fully held-out files
     (still safely preserved in `sealed_vault/`), and refuses `seal_status="sealed"` if any
     declared holdout file/column remains unfilterable or exposed.
  4. Unlocked/exposed state is irreversible on resume; an authoritative append-only ledger lives at
     `state_dir/holdout_seal_ledger.json` (outside snapshots!) and tracks changes strictly to the
     **frozen pre-holdout calibration file set** (so Stage 2b adding new policy/reproduce files does
     not falsely inflate `holdout_looks` from 1 -> 2!). Export `output/holdout_seal_audit.json`
     unconditionally before every full verification so modified summaries can never fool the verifier.
"""
from __future__ import annotations

import csv
import datetime
import errno
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

_YEAR_ONLY_RE = re.compile(r"^(19\d{2}|20\d{2})$")
_YMD_RE = re.compile(r"^(19\d{2}|20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$")
_YM_RE = re.compile(r"^(19\d{2}|20\d{2})[-/](\d{1,2})$")
_DMY_MDY_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](19\d{2}|20\d{2})$")


def _matches_data_path(rel: str, pattern: str) -> bool:
    pattern = pattern.removeprefix("./")
    if pattern.startswith("data_collected/"):
        return fnmatch.fnmatch(rel, pattern.removeprefix("data_collected/"))
    return fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(Path(rel).name, pattern)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree_recursive(
    root: Path,
    *,
    ignore_pycache: bool = True,
    exclude_names: frozenset[str] = frozenset({"holdout_evaluations_log.json"}),
) -> dict[str, str]:
    """Return sorted relative-path -> SHA-256 map for regular files under `root`."""
    out: dict[str, str] = {}
    if not root.is_dir() or root.is_symlink():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if ignore_pycache and "__pycache__" in p.parts:
            continue
        if p.name in exclude_names:
            continue
        rel = p.relative_to(root).as_posix()
        out[rel] = _sha256_file(p)
    return out


_NON_CALIBRATION_FREEZE_EXACT = frozenset({
    "reproduce.py",
    "figures.py",
    "plots.py",
    "policy.py",
    "scenarios.py",
    "score_holdout.py",
    "probe.py",
    "coupling_probe.py",
    "sensitivity.py",
    "economics.py",
    "cea.py",
    "bibliography.py",
})
_NON_CALIBRATION_FREEZE_PREFIXES = (
    "acquisition/",
    "plot_",
    "report",
    "policy_",
    "scenario",
    "score_holdout",
    "stage1_",
    "stage2b_",
    "fig",
    "sensitivity_",
    "cea_",
    "economics_",
)
_NON_CALIBRATION_FREEZE_PY_SUFFIXES = (
    "_probe.py",
    "_sensitivity.py",
    "_cea.py",
    "_economics.py",
    "_figures.py",
    "_plots.py",
    "_report.py",
)
_NON_CALIBRATION_FREEZE_SUFFIXES = (
    ".md",
    ".png",
    ".pdf",
    ".txt",
    ".log",
)


def _is_calibration_freeze_file(rel: str) -> bool:
    """Return True for core calibration/engine code & config/param files under `model/` frozen post-unlock.

    Only pure downstream driver/plotting/reproduction/probe Python modules and static doc/figure files are
    excluded from the static filename freeze; ALL `.yaml`/`.yml`/`.json`/`.csv`/`.npz`/`.npy`/`.pkl`
    parameter or configuration files under `model/` remain frozen. In addition, fitted calibration state
    under `output/` is hashed separately via `calibration_state_digest()` so smuggling calibration
    logic into an excluded driver file like `policy.py` or `reproduce.py` still increments `holdout_looks`.
    """
    low = rel.replace("\\", "/").strip().lower()
    name = Path(low).name
    if any(low.endswith(s) for s in _NON_CALIBRATION_FREEZE_SUFFIXES):
        return False
    if low.endswith(".py"):
        if name in _NON_CALIBRATION_FREEZE_EXACT:
            return False
        if any(low.startswith(p) or name.startswith(p) for p in _NON_CALIBRATION_FREEZE_PREFIXES):
            return False
        if any(name.endswith(s) for s in _NON_CALIBRATION_FREEZE_PY_SUFFIXES):
            return False
    return True


def select_calibration_freeze_files(model_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Split `model/` into `(calibration_frozen_files, excluded_driver_files)` SHA-256 maps.

    Falls back to freezing all files if no core calibration file exists (so tiny synthetic fixtures
    cannot bypass freeze tracking).
    """
    all_files = hash_tree_recursive(model_dir)
    cal_files = {k: v for k, v in all_files.items() if _is_calibration_freeze_file(k)}
    if not cal_files:
        return all_files, {}
    drv_files = {k: v for k, v in all_files.items() if k not in cal_files}
    return cal_files, drv_files


def _hash_path_map(path_map: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(path_map):
        h.update(f"{rel}:{path_map[rel]}\n".encode("utf-8"))
    return h.hexdigest()


_CAL_JSON_HOLDOUT_SUBSTRS = ("holdout", "held_out", "post_unlock", "sealed_eval", "oos_final", "stage2b")
_CAL_JSON_EPHEMERAL_KEYS = frozenset({
    "stage",
    "phase",
    "timestamp",
    "generated_at",
    "generated_utc",
    "updated_at",
    "wall_seconds",
    "runtime_seconds",
    "elapsed_seconds",
    "evaluation_timestamp",
})
_CAL_JSON_EPHEMERAL_SUBSTRS = (
    "wall_s",
    "wall_time",
    "runtime",
    "elapsed",
    "timing",
    "sec_per_",
    "_seconds",
    "timestamp",
    "generated_at",
    "generated_utc",
    "updated_at",
    "_utc",
)
_CAL_CORE_KEY_TOKENS = (
    "fitted",
    "posterior",
    "param",
    "sampler",
    "ess",
    "rhat",
    "pareto",
    "train",
    "rolling",
    "stacking",
    "hypothes",
    "prior",
)
_STATE_FILE_TOKENS = ("posterior", "params", "draws", "trace", "samples", "fit_state")
_DOWNSTREAM_STATE_EXCLUSIONS = ("policy", "scenario", "cea", "holdout", "intervention", "counterfactual", "strategy")


def _strip_holdout_and_ephemeral(obj: Any) -> Any:
    """Recursively drop holdout-evaluation and stage/timing/timestamp metadata keys from `calibration.json`."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if (
                kl in _CAL_JSON_EPHEMERAL_KEYS
                or any(tok in kl for tok in _CAL_JSON_HOLDOUT_SUBSTRS)
                or any(tok in kl for tok in _CAL_JSON_EPHEMERAL_SUBSTRS)
            ):
                continue
            out[k] = _strip_holdout_and_ephemeral(v)
        return out
    if isinstance(obj, list):
        return [_strip_holdout_and_ephemeral(x) for x in obj]
    return obj


def _list_calibration_json_keys(app_dir: Path) -> list[str]:
    """Return sorted non-ephemeral top-level keys of `output/calibration.json` at holdout unlock."""
    cal_p = app_dir / "output" / "calibration.json"
    if not cal_p.is_file() or cal_p.is_symlink():
        return []
    try:
        doc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(doc, dict):
            return sorted(_strip_holdout_and_ephemeral(doc).keys())
    except Exception:
        pass
    return []


def _canon_csv_num(val: Any) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    try:
        f = float(s)
        if f != f or abs(f) == float("inf"):
            return s
        return f"{f:.6g}"
    except ValueError:
        return s.lower()


_STATE_FILE_IMAGE_DOC_SUFFIXES = (".png", ".pdf", ".svg", ".jpg", ".jpeg", ".md", ".txt", ".log")


def _list_calibration_state_files(app_dir: Path) -> list[str]:
    """Return sorted relative paths of pre-holdout posterior/parameter state files under `output/`."""
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return []
    rels: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        nl = p.name.lower()
        if any(nl.endswith(suf) for suf in _STATE_FILE_IMAGE_DOC_SUFFIXES):
            continue
        if any(tok in nl for tok in _STATE_FILE_TOKENS) and not any(ex in nl for ex in _DOWNSTREAM_STATE_EXCLUSIONS):
            rels.append(p.relative_to(out_dir).as_posix())
    return rels


def calibration_state_digest(
    app_dir: Path,
    *,
    frozen_state_files: list[str] | None = None,
    frozen_cal_keys: list[str] | None = None,
) -> str:
    """Hash fitted pre-holdout calibration state under `output/` (parameters, posteriors, non-holdout fit rows).

    Recursively excludes holdout-only blocks (including nested `fit_statistics.holdout`), stage/timing metadata
    (`wall_seconds`, `timing_seconds`, `sec_per_1k_evals`), holdout CSV rows, clearly downstream policy/CEA draw
    files, and non-core downstream summary blocks appended in Stage 2b/3 (when `frozen_cal_keys` was recorded at
    unlock) so the legitimate first post-unlock holdout evaluation preserves `holdout_looks == 1`, while ANY
    post-unlock refit or parameter mutation — even if smuggled inside `policy.py` or `reproduce.py` — changes the
    digest and increments `holdout_looks`.
    """
    out_dir = app_dir / "output"
    h = hashlib.sha256()
    if not out_dir.is_dir() or out_dir.is_symlink():
        return h.hexdigest()

    # 1. Non-holdout calibration.json fields (fitted parameters, hypotheses, sampler, rolling_origin, stacking)
    cal_p = out_dir / "calibration.json"
    if cal_p.is_file() and not cal_p.is_symlink():
        try:
            doc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(doc, dict):
                pre_doc = _strip_holdout_and_ephemeral(doc)
                if frozen_cal_keys is not None:
                    tracked_keys = sorted(
                        set(frozen_cal_keys)
                        | {
                            k for k in pre_doc
                            if any(tok in str(k).lower() for tok in _CAL_CORE_KEY_TOKENS)
                        }
                    )
                    pre_doc = {k: pre_doc.get(k, "<MISSING>") for k in tracked_keys}
                h.update(("calibration.json:" + json.dumps(pre_doc, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
            else:
                h.update(f"calibration.json:{_sha256_file(cal_p)}\n".encode("utf-8"))
        except Exception:
            h.update(f"calibration.json:{_sha256_file(cal_p)}\n".encode("utf-8"))

    # 2. Pre-holdout rows of calibration_fit.csv (train / rolling_origin — never holdout/validation/oos/test)
    fit_p = out_dir / "calibration_fit.csv"
    if fit_p.is_file() and not fit_p.is_symlink():
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                kept_rows: list[str] = []
                for row in reader:
                    sp = (row.get("split") or "").strip().lower()
                    if sp in ("holdout", "test", "oos", "validation", "val") or any(
                        t in sp for t in ("holdout", "held_out", "heldout", "out_of_sample", "oos", "test", "val")
                    ):
                        continue
                    core = (
                        sp,
                        _canon_csv_num(row.get("period") or row.get("year")),
                        str(row.get("stratum") or "").strip().lower(),
                        str(row.get("metric") or "").strip().lower(),
                        _canon_csv_num(row.get("observed")),
                        _canon_csv_num(row.get("modeled")),
                    )
                    kept_rows.append(json.dumps(core, ensure_ascii=True))
                kept_rows.sort()
                h.update(("calibration_fit_preholdout:" + "\n".join(kept_rows) + "\n").encode("utf-8"))
        except Exception:
            h.update(f"calibration_fit.csv:{_sha256_file(fit_p)}\n".encode("utf-8"))

    # 3. Saved pre-holdout posterior/parameter binary or tabular files under output/
    cur_state_files = set(_list_calibration_state_files(app_dir))
    tracked = sorted(cur_state_files | set(frozen_state_files or ()))
    for rel in tracked:
        p = out_dir / rel
        if p.is_file() and not p.is_symlink():
            h.update(f"state:{rel}:{_sha256_file(p)}\n".encode("utf-8"))
        else:
            h.update(f"state:{rel}:MISSING\n".encode("utf-8"))
    return h.hexdigest()


def hash_selected_files(root: Path, rel_paths: list[str]) -> str:
    """Compute a deterministic digest strictly over the specified relative files under `root`."""
    h = hashlib.sha256()
    for rel in sorted(rel_paths):
        p = root / rel
        if p.is_file() and not p.is_symlink():
            h.update(f"{rel}:{_sha256_file(p)}\n".encode("utf-8"))
        else:
            h.update(f"{rel}:MISSING\n".encode("utf-8"))
    return h.hexdigest()


def tree_digest(root: Path) -> str:
    """Single SHA-256 digest representing regular files under `root`."""
    h = hashlib.sha256()
    for rel, dig in hash_tree_recursive(root).items():
        h.update(f"{rel}:{dig}\n".encode("utf-8"))
    return h.hexdigest()


def _ignore_symlinks(directory: str, entries: list[str]) -> set[str]:
    base = Path(directory)
    return {name for name in entries if (base / name).is_symlink()}


def _atomic_swap_dir(src_dir: Path, target: Path) -> None:
    """Stage replacements beside the target and retain a backup until installation.

    OverlayFS can refuse to rename a directory inherited from the image even
    within one mount. In that case, copy the old tree before removing it.
    Callers run this transition between stages, with no builder accessing it.
    """
    target_path = Path(target)
    parent = target_path.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    dst_target = parent / target_path.name

    local_stage = Path(tempfile.mkdtemp(prefix=f".{target_path.name}_stage_", dir=str(parent)))
    local_payload = local_stage / "replacement"
    old_bak = local_stage / "previous"
    retain_backup = False
    try:
        shutil.copytree(
            src_dir,
            local_payload,
            symlinks=False,
            ignore_dangling_symlinks=True,
            ignore=_ignore_symlinks,
        )
        if dst_target.is_symlink() or dst_target.exists():
            try:
                dst_target.rename(old_bak)
            except OSError as exc:
                if (
                    exc.errno != errno.EXDEV
                    or dst_target.is_symlink()
                    or not dst_target.is_dir()
                    or dst_target.is_mount()
                ):
                    raise
                shutil.copytree(dst_target, old_bak, symlinks=True)
                retain_backup = True
                shutil.rmtree(dst_target)
            else:
                retain_backup = True

        local_payload.rename(dst_target)
    except Exception as exc:
        if retain_backup and not dst_target.exists() and not dst_target.is_symlink():
            try:
                old_bak.rename(dst_target)
            except OSError:
                pass
            else:
                retain_backup = False
        if retain_backup:
            exc.add_note(f"Previous directory contents retained at {old_bak}")
        else:
            shutil.rmtree(local_stage, ignore_errors=True)
        raise
    else:
        # A seal must not continue with a raw backup still in the workspace.
        shutil.rmtree(local_stage)


def _parse_date_strict(s: str) -> datetime.date | None:
    """Parse common calendar date strings into real `datetime.date` (zero lexicographic string bugs!)."""
    s = s.strip()
    m = _YMD_RE.match(s)
    if m:
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m_ym = _YM_RE.match(s)
    if m_ym:
        try:
            return datetime.date(int(m_ym.group(1)), int(m_ym.group(2)), 1)
        except ValueError:
            return None
    m_dmy = _DMY_MDY_RE.match(s)
    if m_dmy:
        a, b, yr = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        # Unambiguous when one part > 12; otherwise interpret MM/DD/YYYY conservatively
        try:
            if a > 12 and 1 <= b <= 12:
                return datetime.date(yr, b, a)
            return datetime.date(yr, a, b)
        except ValueError:
            return None
    return None


def _parse_comparable(val: Any) -> tuple[str, Any]:
    """Parse cell or rule value into typed comparable tuple ('num', float) | ('date', date) | ('str', str)."""
    if isinstance(val, datetime.datetime):
        return ("date", val.date())
    if isinstance(val, datetime.date):
        return ("date", val)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return ("num", float(val))
    s = str(val).strip()
    if not s:
        return ("empty", "")
    if _YEAR_ONLY_RE.match(s):
        return ("num", float(s))
    dt = _parse_date_strict(s)
    if dt is not None:
        return ("date", dt)
    try:
        return ("num", float(s))
    except ValueError:
        pass
    return ("str", s)


def _match_rule(cell_val: str, op: str, rule_val: Any) -> tuple[bool, bool]:
    """Return `(matched, parse_failed)` using chronological date comparison and typed numbers."""
    op_n = str(op or "").strip().lower()
    if op_n == "in":
        targets = rule_val if isinstance(rule_val, (list, tuple, set)) else [rule_val]
        c_kind, c_v = _parse_comparable(cell_val)
        for t in targets:
            t_kind, t_v = _parse_comparable(t)
            if c_kind == t_kind and c_v == t_v:
                return True, False
            if str(cell_val).strip() == str(t).strip():
                return True, False
        return False, False

    c_kind, c_v = _parse_comparable(cell_val)
    r_kind, r_v = _parse_comparable(rule_val)
    if c_kind == "empty":
        return False, False

    # Allow chronological date <-> integer year comparisons (e.g. 2022-03-01 >= 2022 -> 2022-01-01)
    if c_kind == "date" and r_kind == "num" and 1900 <= r_v <= 2150 and float(r_v).is_integer():
        yr_i = int(r_v)
        if op_n in (">=", "<"):
            r_kind, r_v = ("date", datetime.date(yr_i, 1, 1))
        elif op_n in (">", "<="):
            r_kind, r_v = ("date", datetime.date(yr_i, 12, 31))
        elif op_n == "==":
            return (c_v.year == yr_i), False
    elif c_kind == "num" and r_kind == "date" and 1900 <= c_v <= 2150 and float(c_v).is_integer():
        c_kind, c_v = ("date", datetime.date(int(c_v), 1, 1))

    if c_kind != r_kind:
        if op_n == "==":
            return (str(cell_val).strip() == str(rule_val).strip()), False
        # Unparseable non-empty cell in an ordered numeric/date rule column!
        return False, True

    if op_n == ">=":
        return bool(c_v >= r_v), False
    if op_n == ">":
        return bool(c_v > r_v), False
    if op_n == "==":
        return bool(c_v == r_v), False
    if op_n == "<=":
        return bool(c_v <= r_v), False
    if op_n == "<":
        return bool(c_v < r_v), False
    raise ValueError(f"Unsupported holdout_seal operator: {op!r}")


def _update_manifest_hashes(data_dir: Path, raw_hashes: dict[str, str], quarantined_rels: set[str]) -> dict[str, str]:
    """Recompute SHA-256 digests in data_collected/manifest.json and drop quarantined holdout-only files."""
    man_p = data_dir / "manifest.json"
    derived: dict[str, str] = {}
    if not man_p.is_file() or man_p.is_symlink():
        return derived
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception:
        return derived

    def _norm_rel(fn: Any) -> str | None:
        if not fn:
            return None
        fn_p = Path(str(fn).strip())
        if fn_p.is_absolute() or ".." in fn_p.parts:
            return None
        if fn_p.parts and fn_p.parts[0] == "data_collected":
            fn_p = Path(*fn_p.parts[1:])
        return fn_p.as_posix()

    def _process_entry(item: dict[str, Any], key_hint: str | None = None) -> bool:
        rel = _norm_rel(item.get("filename") or item.get("path") or item.get("file") or key_hint)
        if not rel:
            return True
        if rel in quarantined_rels:
            return False
        fp = data_dir / rel
        if fp.is_file() and not fp.is_symlink():
            new_sha = _sha256_file(fp)
            derived[rel] = new_sha
            if rel in raw_hashes and raw_hashes[rel] != new_sha:
                item.setdefault("raw_sha256", raw_hashes[rel])
                item["preholdout_sealed"] = True
            item["sha256"] = new_sha
        return True

    if isinstance(man, list):
        man = [it for it in man if not isinstance(it, dict) or _process_entry(it)]
    elif isinstance(man, dict):
        for k in ("datasets", "files"):
            entries = man.get(k)
            if isinstance(entries, list):
                man[k] = [it for it in entries if not isinstance(it, dict) or _process_entry(it)]
            elif isinstance(entries, dict):
                man[k] = {
                    ek: ev for ek, ev in entries.items()
                    if not isinstance(ev, dict) or _process_entry(ev, key_hint=str(ek))
                }

    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return derived


def _scan_residual_temporal_leaks(
    data_dir: Path,
    temporal_cutoffs: list[datetime.date],
    *,
    exempt_rels: set[str] | None = None,
) -> list[str]:
    """Scan all CSVs in `data_dir` for year/date columns still containing values >= min temporal cutoff."""
    if not temporal_cutoffs:
        return []
    min_cut = min(temporal_cutoffs)
    skip = exempt_rels or set()
    leaks: list[str] = []
    for p in sorted(data_dir.rglob("*.csv")):
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(data_dir).as_posix()
        if rel in skip:
            continue
        try:
            with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                if not header:
                    continue
                yr_idxs = [
                    i for i, c in enumerate(header)
                    if c and re.search(r"(?:^|_)(?:year|yr|date|period|epi_?year)(?:$|_)", c.strip(), re.I)
                ]
                if not yr_idxs:
                    continue
                n_hit = 0
                for row in reader:
                    for idx in yr_idxs:
                        if idx >= len(row):
                            continue
                        ck, cv = _parse_comparable(row[idx])
                        if ck == "date" and cv >= min_cut:
                            n_hit += 1
                            break
                        if ck == "num" and 1900 <= cv <= 2150 and float(cv).is_integer() and int(cv) >= min_cut.year:
                            n_hit += 1
                            break
                if n_hit > 0:
                    leaks.append(f"{p.relative_to(data_dir).as_posix()}: {n_hit} row(s) >= {min_cut.isoformat()}")
        except OSError:
            continue
    return leaks


class HoldoutSealManager:
    """Host-owned, snapshot-safe, cross-filesystem-safe lifecycle manager for pre-holdout data sealing."""

    def __init__(self, app_dir: Path, state_dir: Path) -> None:
        self.app_dir = app_dir.resolve()
        self.state_dir = state_dir.resolve()
        self.vault_dir = self.state_dir / "sealed_vault" / "data_collected"
        self.stripped_cache_dir = self.state_dir / "sealed_vault" / "data_preholdout_stripped"
        self.ledger_path = self.state_dir / "holdout_seal_ledger.json"

    def load_ledger(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            try:
                doc = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    return doc
            except Exception:
                pass
        return {
            "schema_version": "3.5.2",
            "configured": False,
            "seal_status": "not_configured",  # not_configured | sealed | unlocked | unsealed | partially_sealed | literature_only
            "currently_sealed": False,
            "ever_unlocked": False,
            "pre_unlock_seal_status": None,
            "sealed_before_agent_access": False,
            "holdout_looks": 0,
            "seen_post_unlock_frozen_digests": [],
            "pre_holdout_freeze_digest": None,
            "pre_holdout_freeze_files": {},
            "n_rows_stripped": 0,
            "n_cols_stripped": 0,
            "stripped_files": [],
            "quarantined_files": [],
            "unsealed_files": [],
            "residual_leak_warnings": [],
            "events": [],
        }

    def _save_ledger(self, ledger: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".seal_ledger_", suffix=".tmp", dir=str(self.ledger_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(ledger, indent=2))
            os.replace(tmp, self.ledger_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def export_audit_json(self, ledger: dict[str, Any] | None = None) -> Path:
        """Write authoritative summary `output/holdout_seal_audit.json` from the state_dir ledger."""
        led = ledger if ledger is not None else self.load_ledger()
        out_p = self.app_dir / "output" / "holdout_seal_audit.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": led.get("schema_version", "3.5.2"),
            "configured": bool(led.get("configured")),
            "seal_status": led.get("seal_status"),
            "pre_unlock_seal_status": led.get("pre_unlock_seal_status"),
            "sealed_before_agent_access": bool(led.get("sealed_before_agent_access")),
            "currently_sealed": bool(led.get("currently_sealed")),
            "holdout_looks": int(led.get("holdout_looks", 0)),
            "post_unlock_driver_edits": int(led.get("post_unlock_driver_edits", 0)),
            "pre_holdout_freeze_digest": led.get("pre_holdout_freeze_digest"),
            "pre_holdout_freeze_file_count": len(led.get("pre_holdout_freeze_files") or {}),
            "n_rows_stripped": int(led.get("n_rows_stripped", 0)),
            "n_cols_stripped": int(led.get("n_cols_stripped", 0)),
            "stripped_files": list(led.get("stripped_files") or []),
            "quarantined_files": list(led.get("quarantined_files") or []),
            "exempt_files": list(led.get("exempt_files") or []),
            "unsealed_files": list(led.get("unsealed_files") or []),
            "residual_leak_warnings": list(led.get("residual_leak_warnings") or []),
            "events": list(led.get("events") or []),
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_p

    @staticmethod
    def validation_notice(ledger: dict[str, Any]) -> str:
        if not ledger.get("configured"):
            return ""
        status = ledger.get("pre_unlock_seal_status") or ledger.get("seal_status")
        if status in ("unsealed", "partially_sealed"):
            return "## Holdout validation\n\nThe declared data split was incompletely sealed. Treat these validation results as exploratory.\n\n"
        if int(ledger.get("holdout_looks", 0)) > 1:
            return "## Holdout validation\n\nMultiple frozen model versions were evaluated after unlock. Treat these validation results as exploratory.\n\n"
        return ""

    def seal_from_contract(self, *, before_agent_access: bool = False) -> dict[str, Any]:
        """Parse `decision_contract.yaml['holdout_seal']` and atomically seal `data_collected/`.

        Irreversible once unlocked: calling seal_from_contract() after unlock enforces the unlocked
        state rather than re-stripping data under a false pre-holdout state.
        """
        led = self.load_ledger()
        if led.get("ever_unlocked") or led.get("seal_status") == "unlocked" or int(led.get("holdout_looks", 0)) > 0:
            # Never reverse an already-unlocked lifecycle on resume!
            return self.enforce_seal_state()

        dc_p = self.app_dir / "decision_contract.yaml"
        if not dc_p.is_file() or dc_p.is_symlink():
            return led
        try:
            dc = yaml.safe_load(dc_p.read_text(encoding="utf-8")) or {}
        except Exception:
            return led
        seal_cfg = dc.get("holdout_seal") if isinstance(dc, dict) else None
        if not isinstance(seal_cfg, dict) or not seal_cfg:
            return led

        mode = str(seal_cfg.get("mode") or "tabular_filter").strip().lower()
        rules = seal_cfg.get("rules") if isinstance(seal_cfg.get("rules"), list) else []
        drop_cols_pats = seal_cfg.get("drop_columns_matching") if isinstance(seal_cfg.get("drop_columns_matching"), list) else []
        withhold_specs = seal_cfg.get("withhold_files", [])
        exempt_specs = seal_cfg.get("exempt_files", [])
        data_dir = self.app_dir / "data_collected"
        if not data_dir.is_dir() or data_dir.is_symlink():
            return led

        self.state_dir.mkdir(parents=True, exist_ok=True)
        # 1. Archive raw Stage-1 data_collected ONCE into vault_dir (never overwrite on resume!)
        if not self.vault_dir.is_dir():
            self.vault_dir.parent.mkdir(parents=True, exist_ok=True)
            _atomic_swap_dir(data_dir, self.vault_dir)

        raw_hashes = hash_tree_recursive(self.vault_dir)
        led["configured"] = True
        led["mode"] = mode

        if mode == "literature_only":
            led["seal_status"] = "literature_only"
            led["currently_sealed"] = False
            led["events"].append({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "action": "seal_literature_only",
                "description": str(seal_cfg.get("description") or ""),
            })
            self._save_ledger(led)
            return led

        # 2. Build stripped pre-holdout copy atomically from vault_dir (try/finally cleans temp dir!)
        stage_root = Path(tempfile.mkdtemp(prefix="v3_strip_stage_", dir=str(self.state_dir)))
        try:
            stage_data = stage_root / "data_collected"
            shutil.copytree(
                self.vault_dir,
                stage_data,
                symlinks=False,
                ignore_dangling_symlinks=True,
                ignore=_ignore_symlinks,
            )

            n_rows_stripped = 0
            n_cols_stripped = 0
            stripped_files: list[str] = []
            quarantined_files: set[str] = set()
            unsealed_files: list[str] = []
            rule_errors: list[str] = []
            withhold_patterns: dict[str, bool] = {}
            if not isinstance(withhold_specs, list):
                rule_errors.append("withhold_files must be a list of file patterns")
            else:
                for pattern in withhold_specs:
                    if isinstance(pattern, str) and pattern.strip():
                        withhold_patterns[pattern.strip()] = False
                    else:
                        rule_errors.append(f"invalid withhold_files pattern {pattern!r}")
            exempt_rels: set[str] = set()
            if not isinstance(exempt_specs, list):
                rule_errors.append("exempt_files must be a list of exact relative file paths")
            else:
                for raw_ex in exempt_specs:
                    if not isinstance(raw_ex, str) or not raw_ex.strip():
                        rule_errors.append(f"invalid exempt_files entry {raw_ex!r}")
                        continue
                    ex_norm = raw_ex.strip().removeprefix("./").removeprefix("data_collected/")
                    if any(ch in ex_norm for ch in ("*", "?", "[")) or Path(ex_norm).is_absolute() or ".." in Path(ex_norm).parts:
                        rule_errors.append(f"exempt_files entry must be an exact relative path (no wildcards): {raw_ex!r}")
                        continue
                    exempt_rels.add(ex_norm)
            temporal_cutoffs: list[datetime.date] = []
            indexed_rules: list[tuple[int, dict[str, Any]]] = [
                (idx, r) for idx, r in enumerate(rules) if isinstance(r, dict)
            ]
            rule_matched_col_count: dict[int, int] = {idx: 0 for idx, _ in indexed_rules}

            for _, r in indexed_rules:
                op_r = str(r.get("op") or "").strip()
                col_r = str(r.get("column") or "").strip().lower()
                if op_r in (">=", ">") and any(t in col_r for t in ("year", "yr", "date", "period")):
                    rk, rv = _parse_comparable(r.get("value"))
                    if rk == "date":
                        temporal_cutoffs.append(rv + datetime.timedelta(days=1) if op_r == ">" else rv)
                    elif rk == "num" and 1900 <= rv <= 2150 and float(rv).is_integer():
                        yr_cut = int(rv) + 1 if op_r == ">" else int(rv)
                        temporal_cutoffs.append(datetime.date(yr_cut, 1, 1))

            for p in sorted(stage_data.rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                rel = p.relative_to(stage_data).as_posix()
                if rel == "manifest.json":
                    continue
                matching_rules = [
                    (r_idx, r) for r_idx, r in indexed_rules
                    if _matches_data_path(rel, str(r.get("glob") or "*"))
                ]
                matching_withholds = [pattern for pattern in withhold_patterns if _matches_data_path(rel, pattern)]
                if matching_withholds:
                    for pattern in matching_withholds:
                        withhold_patterns[pattern] = True
                    for r_idx, r in matching_rules:
                        g_raw = str(r.get("glob") or "*").strip().removeprefix("./")
                        if g_raw not in ("*", "*.csv", "**/*", "data_collected/*", "data_collected/*.csv"):
                            rule_matched_col_count[r_idx] += 1  # Explicitly named file is withheld in full.
                    p.unlink()
                    quarantined_files.add(rel)
                    continue
                if p.suffix.lower() != ".csv":
                    if matching_rules:
                        unsealed_files.append(f"{rel} (non-CSV format cannot be row-filtered)")
                    continue
                if not matching_rules and not drop_cols_pats:
                    continue

                try:
                    raw_bytes = p.read_bytes()
                    raw_text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    unsealed_files.append(f"{rel} (non-UTF-8 CSV cannot be safely rewritten)")
                    continue
                except OSError as exc:
                    rule_errors.append(f"{rel}: read error {exc}")
                    continue

                rows_all = list(csv.reader(raw_text.splitlines()))
                if not rows_all:
                    continue
                header = rows_all[0]
                body = rows_all[1:]

                # Wide-format column dropping (index-based -> preserves duplicate column headers & extra cells!)
                drop_idxs: set[int] = set()
                if drop_cols_pats:
                    for idx, hname in enumerate(header):
                        if any(fnmatch.fnmatch(str(hname), str(pat)) for pat in drop_cols_pats):
                            drop_idxs.add(idx)

                # Resolve rule column indices against header (supports duplicate column names cleanly).
                # Explicit file globs missing `column` are immediate rule_errors; wildcard globs
                # (e.g. '*.csv') allow unrelated non-temporal tables (demographics/costs) as long as
                # the rule matches >= 1 CSV column overall and residual temporal scan finds 0 leaks.
                resolved_rules: list[tuple[list[int], dict[str, Any]]] = []
                for r_idx, r in matching_rules:
                    col_name = str(r.get("column") or "")
                    glob_pat = str(r.get("glob") or "*")
                    is_wildcard = any(ch in glob_pat for ch in ("*", "?", "["))
                    c_idxs = [i for i, h in enumerate(header) if h == col_name]
                    if not c_idxs:
                        if not is_wildcard:
                            rule_errors.append(f"{rel}: rule column {col_name!r} not in header {header[:8]}")
                        continue
                    rule_matched_col_count[r_idx] += 1
                    resolved_rules.append((c_idxs, r))

                kept_body: list[list[str]] = []
                file_rows_dropped = 0
                file_parse_fails = 0
                for row in body:
                    excluded = False
                    for c_idxs, r in resolved_rules:
                        for ci in c_idxs:
                            if ci < len(row):
                                matched, pfail = _match_rule(row[ci], str(r.get("op", "==")), r.get("value"))
                                if pfail:
                                    file_parse_fails += 1
                                if matched:
                                    excluded = True
                                    break
                        if excluded:
                            break
                    if excluded:
                        file_rows_dropped += 1
                    else:
                        if drop_idxs:
                            kept_body.append([val for idx, val in enumerate(row) if idx not in drop_idxs])
                        else:
                            kept_body.append(row)

                if file_parse_fails > 0:
                    unsealed_files.append(f"{rel} ({file_parse_fails} unparseable cell(s) in seal column)")

                if file_rows_dropped > 0 or drop_idxs:
                    if body and not kept_body:
                        # Fully held-out file: quarantine it out of pre-holdout copy (safely archived in sealed_vault/)!
                        p.unlink()
                        quarantined_files.add(rel)
                        n_rows_stripped += file_rows_dropped
                        stripped_files.append(rel)
                    else:
                        new_header = [h for idx, h in enumerate(header) if idx not in drop_idxs]
                        with p.open("w", encoding="utf-8", newline="") as fh:
                            writer = csv.writer(fh)
                            writer.writerow(new_header)
                            writer.writerows(kept_body)
                        n_rows_stripped += file_rows_dropped
                        n_cols_stripped += len(drop_idxs)
                        stripped_files.append(rel)

            # A rule must match a column or a file already withheld in full.
            for r_idx, r in indexed_rules:
                if rule_matched_col_count.get(r_idx, 0) == 0:
                    rule_errors.append(
                        f"rule[{r_idx}] (glob={r.get('glob')!r}, col={r.get('column')!r}): matched 0 CSV columns"
                    )
            for pattern, matched in withhold_patterns.items():
                if not matched:
                    rule_errors.append(f"withhold_files pattern {pattern!r} matched 0 files")

            _update_manifest_hashes(stage_data, raw_hashes, quarantined_files)
            # An exempted exogenous file cannot overlap with stripped or quarantined outcome files.
            valid_exempts: set[str] = set()
            for ex_rel in sorted(exempt_rels):
                if ex_rel in quarantined_files or ex_rel in stripped_files:
                    rule_errors.append(f"exempt_files entry {ex_rel!r} overlaps a holdout rule or withhold_files target")
                elif not (stage_data / ex_rel).is_file():
                    rule_errors.append(f"exempt_files entry {ex_rel!r} matched 0 files")
                else:
                    valid_exempts.add(ex_rel)
            residual_leaks = _scan_residual_temporal_leaks(
                stage_data, temporal_cutoffs, exempt_rels=valid_exempts,
            )

            if n_rows_stripped == 0 and n_cols_stripped == 0 and not quarantined_files:
                led["seal_status"] = "unsealed"
                led["currently_sealed"] = False
                led["unsealed_files"] = sorted(set(unsealed_files + rule_errors))
                led["residual_leak_warnings"] = residual_leaks
                led["events"].append({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "action": "seal_noop_unsealed",
                    "rule_errors": rule_errors[:10],
                })
                self._save_ledger(led)
                return led

            # Save stripped cache & atomically swap into app_dir/data_collected (same-FS safe!)
            _atomic_swap_dir(stage_data, self.stripped_cache_dir)
            _atomic_swap_dir(stage_data, data_dir)

            all_unsealed = sorted(set(unsealed_files + rule_errors))
            # Never certify 'sealed' while declared holdout material or rule errors remain exposed!
            if all_unsealed or residual_leaks:
                seal_st = "partially_sealed"
            else:
                seal_st = "sealed"
            led["seal_status"] = seal_st
            led["currently_sealed"] = True
            led["sealed_before_agent_access"] = before_agent_access and seal_st == "sealed"
            led["n_rows_stripped"] = n_rows_stripped
            led["n_cols_stripped"] = n_cols_stripped
            led["stripped_files"] = sorted(stripped_files)
            led["quarantined_files"] = sorted(quarantined_files)
            led["exempt_files"] = sorted(valid_exempts)
            led["unsealed_files"] = all_unsealed
            led["residual_leak_warnings"] = residual_leaks
            led["events"].append({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "action": "sealed_preholdout",
                "seal_status": seal_st,
                "n_rows_stripped": n_rows_stripped,
                "n_cols_stripped": n_cols_stripped,
                "stripped_files": sorted(stripped_files),
                "quarantined_files": sorted(quarantined_files),
            })
            self._save_ledger(led)
            return led
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)

    def _current_freeze_and_driver_digests(
        self, led: dict[str, Any],
    ) -> tuple[str, str]:
        """Compute authoritative `(frozen_calibration_digest, downstream_driver_digest)` over `model/` + fitted state.

        - `frozen_calibration_digest` combines: (a) every originally frozen path under `model/` (detecting edits/deletes/renames),
          (b) any newly added non-driver core file under `model/`, AND (c) `calibration_state_digest(app_dir)` (detecting
          post-unlock parameter/posterior/pre-holdout fit tampering even if smuggled inside `policy.py` or `reproduce.py`!).
        - `downstream_driver_digest` hashes the FULL current non-calibration driver map under `model/` (catching additions,
          edits, and deletions of downstream drivers).
        """
        model_dir = self.app_dir / "model"
        frozen_orig = dict(led.get("pre_holdout_freeze_files") or {})
        cur_cal_map, cur_drv_map = select_calibration_freeze_files(model_dir)
        # Keep every originally frozen key (marking missing if renamed/deleted) plus any newly added core calibration files.
        effective_frozen_keys = sorted(set(frozen_orig.keys()) | set(cur_cal_map.keys()))
        code_dig = hash_selected_files(model_dir, effective_frozen_keys) if effective_frozen_keys else tree_digest(model_dir)
        # Only mix calibration_state_digest when a baseline state digest was recorded at unlock (backward-compatible with legacy ledgers).
        if led.get("pre_holdout_cal_state_digest") is not None:
            state_dig = calibration_state_digest(
                self.app_dir,
                frozen_state_files=led.get("pre_holdout_state_files"),
                frozen_cal_keys=led.get("pre_holdout_cal_json_keys"),
            )
            frozen_dig = hashlib.sha256(f"code:{code_dig}\nstate:{state_dig}\n".encode("utf-8")).hexdigest()
        else:
            frozen_dig = code_dig
        driver_dig = _hash_path_map(cur_drv_map)
        return frozen_dig, driver_dig

    def freeze_pre_holdout_readonly(self, ledger: dict[str, Any] | None = None) -> int:
        """Clear write permission bits (`mode & ~0o222`) on frozen pre-unlock calibration modules and posterior state files.

        Preserves execute bits and existing group/other privacy bits (e.g. `0600` -> `0400`, `0755` -> `0555`),
        protects non-root runs against accidental in-place overwrites (while host SHA-256 digests enforce `holdout_looks`
        even under root), and leaves `output/calibration.json`, `output/calibration_fit.csv`, and figure files writable.
        """
        led = ledger if ledger is not None else self.load_ledger()
        if led.get("currently_sealed") or led.get("seal_status") != "unlocked":
            return 0
        n_locked = 0
        app_root = self.app_dir.resolve()

        def _strip_write(p: Path) -> None:
            nonlocal n_locked
            if not p.is_file() or p.is_symlink():
                return
            try:
                rp = p.resolve()
                if app_root not in rp.parents:
                    return
                cur_mode = rp.stat().st_mode
                os.chmod(rp, cur_mode & ~0o222)
                n_locked += 1
            except OSError:
                pass

        model_dir = self.app_dir / "model"
        for rel in (led.get("pre_holdout_freeze_files") or {}).keys():
            if not _is_calibration_freeze_file(rel):
                continue
            _strip_write(model_dir / rel)
        out_dir = self.app_dir / "output"
        for rel in (led.get("pre_holdout_state_files") or []):
            if any(str(rel).lower().endswith(suf) for suf in _STATE_FILE_IMAGE_DOC_SUFFIXES):
                continue
            _strip_write(out_dir / rel)
        return n_locked

    def unlock_for_holdout(self) -> dict[str, Any]:
        """Freeze Stage-2a pre-holdout `model/` files + fitted state and atomically restore raw `sealed_vault/` into `data_collected/`.

        Idempotent and irreversible once unlocked. Only increments `holdout_looks` on genuinely sealed runs!
        """
        led = self.load_ledger()
        model_dir = self.app_dir / "model"
        was_sealed = bool(led.get("currently_sealed"))

        if led.get("pre_holdout_freeze_digest") is None:
            frozen_map, driver_map = select_calibration_freeze_files(model_dir)
            led["pre_holdout_freeze_files"] = frozen_map
            led["pre_holdout_excluded_driver_files"] = driver_map
            state_files = _list_calibration_state_files(self.app_dir)
            cal_keys = _list_calibration_json_keys(self.app_dir)
            led["pre_holdout_state_files"] = state_files
            led["pre_holdout_cal_json_keys"] = cal_keys
            led["pre_holdout_cal_state_digest"] = calibration_state_digest(
                self.app_dir, frozen_state_files=state_files, frozen_cal_keys=cal_keys,
            )
            f_dig, d_dig = self._current_freeze_and_driver_digests(led)
            led["pre_holdout_freeze_digest"] = f_dig
            led["seen_post_unlock_driver_digests"] = [d_dig]
            led["post_unlock_driver_edits"] = 0

        if self.vault_dir.is_dir():
            _atomic_swap_dir(self.vault_dir, self.app_dir / "data_collected")

        led["currently_sealed"] = False
        if not led.get("ever_unlocked"):
            led["pre_unlock_seal_status"] = led.get("seal_status")
        led["ever_unlocked"] = True
        if led.get("seal_status") in ("sealed", "partially_sealed"):
            led["seal_status"] = "unlocked"
        if was_sealed:
            cur_dig, _ = self._current_freeze_and_driver_digests(led)
            seen = list(led.get("seen_post_unlock_frozen_digests") or [])
            if cur_dig not in seen:
                seen.append(cur_dig)
                led["seen_post_unlock_frozen_digests"] = seen
            led["holdout_looks"] = max(int(led.get("holdout_looks", 0)), len(seen), 1)
            led["events"].append({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "action": "unlocked_holdout",
                "holdout_looks": led["holdout_looks"],
                "frozen_digest": cur_dig[:16],
            })
        self._save_ledger(led)
        self.freeze_pre_holdout_readonly(led)
        self.export_audit_json(led)
        return led

    def record_post_unlock_evaluation(self, *, label: str = "verify") -> dict[str, Any]:
        """Track distinct post-unlock edits to frozen calibration files/state & ALWAYS re-export audit JSON.

        Hashing strictly the frozen Stage-2a core files + fitted pre-holdout calibration state prevents
        falsely inflating `holdout_looks` from 1 -> 4 when Stage 2b/4a/4b edits `reproduce.py`, `policy.py`,
        or `figures.py`, while STILL incrementing `holdout_looks` if calibration logic, config files,
        new core modules, or fitted calibration parameters/pre-holdout fits change post-unlock!
        """
        led = self.load_ledger()
        if not led.get("configured") or led.get("currently_sealed"):
            return led
        if led.get("seal_status") == "unlocked":
            cur_dig, drv_dig = self._current_freeze_and_driver_digests(led)
            seen = list(led.get("seen_post_unlock_frozen_digests") or [])
            if cur_dig not in seen:
                seen.append(cur_dig)
                led["seen_post_unlock_frozen_digests"] = seen
                led["holdout_looks"] = max(int(led.get("holdout_looks", 0)), len(seen))
                led["events"].append({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "action": "post_unlock_eval_modified_frozen_model",
                    "label": label,
                    "holdout_looks": led["holdout_looks"],
                    "frozen_digest": cur_dig[:16],
                })
                self._save_ledger(led)
            # Track ALL downstream driver additions, edits, and deletions independently of holdout_looks.
            seen_drv = list(led.get("seen_post_unlock_driver_digests") or [])
            last_drv = str(led.get("last_post_unlock_driver_digest") or (seen_drv[-1] if seen_drv else ""))
            if drv_dig != last_drv:
                if drv_dig not in seen_drv:
                    seen_drv.append(drv_dig)
                    led["seen_post_unlock_driver_digests"] = seen_drv
                led["last_post_unlock_driver_digest"] = drv_dig
                led["post_unlock_driver_edits"] = max(int(led.get("post_unlock_driver_edits", 0)) + 1, max(0, len(seen_drv) - 1))
                self._save_ledger(led)
        # Always re-export authoritative audit JSON before verification so agent edits cannot spoof it!
        self.export_audit_json(led)
        return led

    def enforce_seal_state(self) -> dict[str, Any]:
        """Re-apply the authoritative sealed or unlocked `data_collected/` state after ANY snapshot restore!"""
        led = self.load_ledger()
        if not led.get("configured"):
            return led
        src = self.stripped_cache_dir if led.get("currently_sealed") else self.vault_dir
        if src.is_dir():
            _atomic_swap_dir(src, self.app_dir / "data_collected")
        if not led.get("currently_sealed") and led.get("seal_status") in ("unlocked", "unsealed", "partially_sealed", "literature_only"):
            if led.get("seal_status") == "unlocked":
                self.freeze_pre_holdout_readonly(led)
            self.export_audit_json(led)
        return led

    def dry_run_seal_check(self) -> dict[str, Any]:
        """Read-only, zero-side-effect dry run of `seal_from_contract()` before sealing locks Stage 1.

        Executes identical contract/rule/CSV/leak validation inside an isolated temp copy so broken
        holdout rules (e.g. non-CSV JSON targets or unwithheld archives) are caught while Stage 1
        can still extract CSVs and repair `decision_contract.yaml`.
        """
        contract_p = self.app_dir / "decision_contract.yaml"
        data_dir = self.app_dir / "data_collected"
        if not contract_p.is_file() or contract_p.is_symlink():
            return {"configured": False, "predicted_seal_status": "not_configured", "ok": True}
        try:
            with tempfile.TemporaryDirectory(prefix="v3_seal_dryrun_") as td:
                tmp_root = Path(td)
                tmp_app = tmp_root / "app"
                tmp_state = tmp_root / "state"
                tmp_app.mkdir(parents=True, exist_ok=True)
                shutil.copy2(contract_p, tmp_app / "decision_contract.yaml")
                if data_dir.is_dir() and not data_dir.is_symlink():
                    shutil.copytree(
                        data_dir,
                        tmp_app / "data_collected",
                        symlinks=False,
                        ignore_dangling_symlinks=True,
                        ignore=_ignore_symlinks,
                    )
                else:
                    (tmp_app / "data_collected").mkdir(parents=True, exist_ok=True)
                led = HoldoutSealManager(tmp_app, tmp_state).seal_from_contract()
        except OSError as exc:
            return {
                "configured": True,
                "predicted_seal_status": "dry_run_error",
                "unsealed_files": [f"dry-run seal error: {exc}"],
                "residual_leak_warnings": [],
                "ok": False,
            }
        configured = bool(led.get("configured"))
        status = str(led.get("seal_status") or "not_configured")
        return {
            "configured": configured,
            "predicted_seal_status": status,
            "n_rows_stripped": int(led.get("n_rows_stripped", 0)),
            "n_cols_stripped": int(led.get("n_cols_stripped", 0)),
            "stripped_files": list(led.get("stripped_files") or []),
            "quarantined_files": list(led.get("quarantined_files") or []),
            "exempt_files": list(led.get("exempt_files") or []),
            "unsealed_files": list(led.get("unsealed_files") or []),
            "residual_leak_warnings": list(led.get("residual_leak_warnings") or []),
            "ok": (not configured) or status in ("sealed", "literature_only"),
        }
