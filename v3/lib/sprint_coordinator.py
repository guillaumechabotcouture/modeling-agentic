"""Layer-1 (Zone B) Deterministic Sprint Coordinator & Monotonic Ranking/Guard Helpers.

Owns all Stage-2a sprint mechanics deterministically (supporting K=1 and K>1 parallel branches):
  1. Crash-recoverable physical train-only exploration workspace (journals & stashes pre-holdout
     observation CSVs — both Stage-1 wide `period,<target>` and long `period,target,stratum,value`
     tables, including all-future files — outside `work_dir` during `EXPLORE` sprints, restoring
     them bit-for-bit once at final host rolling verification).
  2. Invocation-namespaced, strict-containment atomic monotonic best-so-far snapshot & rollback
     outside `work_dir` keyed on a simple proper-score gate (invariants -> convergence -> CRPS
     with undercoverage penalty), including manifest-referenced posterior artifacts.
  3. Cumulative wall-clock deadline, cross-sprint USD spend cap (preserving billed error costs),
     and fail-closed process quiescence verification.
  4. Bounded `PIVOT_FRESH` clean-slate recovery with append-only dead-end memory.
  5. Optional single-turn Fresh-Context Evaluator (`sprint_evaluator.py`) strictly subordinated to
     deterministic terminal fuses and `<ADVISORY_DIRECTIVES>` framing.

Also hosts pure Layer-1 workflow ranking & critic-repair anti-regression helpers shared with
Layer-5 `v3.v5_workflow`. Imports ONLY stdlib, pandas, Layer-0/1 modules. Zero domain literals.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import secrets
import shutil
import stat
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd
import yaml

from v3.host_data import parse_period_key
from v3.lib.sprint_evaluator import (
    EvaluatorDecision,
    build_evaluator_packet,
    evaluate_sprint_progress,
)
from v3.schema import SchemaError

__all__ = [
    "SprintConfig",
    "compute_v5_rank_key",
    "critic_repair_regressed",
    "progress_signature",
    "quarantine_rolling_data",
    "restore_quarantined_data",
    "sprint_proper_score",
    "tight_rhat_rank",
    "wrap_sprint_builder",
]

_SNAPSHOT_ROOTS: tuple[str, ...] = ("model", "output", "scripts", "calib", "analysis")
_EPHEMERAL_SCRATCH: tuple[str, ...] = ("sprint_eval_latest.json", "sprint_directives.md")
_QUARANTINE_JOURNAL = "quarantine_journal.json"


# ---------------------------------------------------------------------------
# Pure Layer-1 Ranking & Critic-Repair Anti-Regression Helpers (shared with V5Workflow)
# ---------------------------------------------------------------------------


def _gfield(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_wape_local(report: Any, *, conservative: bool = False) -> float | None:
    if not isinstance(report, Mapping):
        return None
    keys = ("equal_group_wape", "pooled_wape", "wape")
    vals = []
    for k in keys:
        v = report.get(k)
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        return None
    if conservative:
        return max(vals[:2]) if len(vals) >= 2 else vals[0]
    return vals[0]


def _extract_finite(report: Any, key: str) -> float | None:
    if not isinstance(report, Mapping):
        return None
    v = report.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def tight_rhat_rank(receipt: Any) -> int:
    """Return 0 if max_rhat <= 1.05, 1 if unknown/missing, 2 if > 1.05 or non-finite."""
    ps = _gfield(receipt, "posterior_summary")
    if not isinstance(ps, Mapping):
        return 1
    if ps.get("rhat_nonfinite"):
        return 2
    mr = ps.get("max_rhat")
    if mr is None:
        return 1
    if isinstance(mr, bool) or not isinstance(mr, (int, float)):
        return 2
    fv = float(mr)
    return 0 if (math.isfinite(fv) and fv <= 1.05) else 2


def compute_v5_rank_key(receipt: Any) -> tuple[int, int, int, int, int, float]:
    """Deterministic Stage-2a branch rank key used by V5Workflow."""
    dec = _gfield(receipt, "decision")
    unlock_rank = 0 if _gfield(dec, "stage2a_unlock_allowed", False) else 1
    n_blocking = len(_gfield(dec, "blocking_violations", ()) or ())
    n_restrict = len(_gfield(dec, "restricting_violations", ()) or ())
    rolling_rep = _gfield(receipt, "rolling_report")
    oos_rank = 0 if (isinstance(rolling_rep, Mapping) and rolling_rep.get("independent_out_of_sample") is True) else 1
    rhat_rank = tight_rhat_rank(receipt)
    wape = _extract_wape_local(rolling_rep, conservative=True)
    if wape is None:
        wape = _extract_wape_local(_gfield(receipt, "train_report"), conservative=True)
    return (unlock_rank, n_blocking, n_restrict, oos_rank, rhat_rank, wape if wape is not None else float("inf"))


def progress_signature(receipt: Any) -> tuple[Any, ...]:
    """Compact stall-detection signature over blocking/restricting violations and error."""
    dec = _gfield(receipt, "decision")
    b_viols = _gfield(dec, "blocking_violations", ()) or ()
    r_viols = _gfield(dec, "restricting_violations", ()) or ()
    block_sig = tuple(sorted((v.code.value, v.subject, v.state.value) for v in b_viols))
    rest_sig = tuple(sorted((v.code.value, v.subject, v.state.value) for v in r_viols))
    rank = compute_v5_rank_key(receipt)
    return (block_sig, rest_sig, rank[3], rank[4], round(rank[-1], 6) if math.isfinite(rank[-1]) else "inf")


def critic_repair_regressed(prev_receipt: Any, next_receipt: Any) -> str | None:
    """Return a non-empty regression reason if a critic repair materially degrades rolling OOS fit.

    Catches lost independent OOS status, dropped metrics, shrunk scoring populations, coverage
    collapse, and severe WAPE/CRPS degradation while tolerating minor interval-widening jitter on
    tiny rolling folds.
    """
    prev_r = _gfield(prev_receipt, "rolling_report")
    next_r = _gfield(next_receipt, "rolling_report")
    if isinstance(prev_r, Mapping) and prev_r and (not isinstance(next_r, Mapping) or not next_r):
        return "rolling_report_dropped"
    if not isinstance(prev_r, Mapping) or not isinstance(next_r, Mapping):
        return None
    if prev_r.get("independent_out_of_sample") is True and next_r.get("independent_out_of_sample") is not True:
        return "rolling_independence_lost"
    p_n = _extract_finite(prev_r, "n_rows")
    n_n = _extract_finite(next_r, "n_rows")
    if p_n is not None and (n_n is None or n_n < p_n):
        return f"rolling_n_rows_shrunk:{int(p_n)}->{int(n_n) if n_n is not None else 'none'}"

    p_wape, n_wape = _extract_wape_local(prev_r, conservative=True), _extract_wape_local(next_r, conservative=True)
    p_sc = _extract_finite(prev_r, "equal_group_scaled_crps")
    n_sc = _extract_finite(next_r, "equal_group_scaled_crps")
    if p_sc is not None and (n_sc is None or bool(next_r.get("scaled_crps_nonfinite"))):
        return "rolling_metric_dropped:scaled_crps"
    if p_sc is not None and n_sc is not None:
        p_crps, n_crps = p_sc, n_sc
    else:
        p_crps, n_crps = _extract_finite(prev_r, "mean_crps"), _extract_finite(next_r, "mean_crps")
    p_cov, n_cov = _extract_finite(prev_r, "coverage_95"), _extract_finite(next_r, "coverage_95")
    for name, pv, nv in (("wape", p_wape, n_wape), ("crps", p_crps, n_crps), ("cov95", p_cov, n_cov)):
        if pv is not None and nv is None:
            return f"rolling_metric_dropped:{name}"

    if p_cov is not None and n_cov is not None and p_cov >= 0.40 and n_cov < p_cov - 0.20:
        return f"rolling_coverage_collapse:{p_cov:.2f}->{n_cov:.2f}"
    if p_wape is not None and n_wape is not None and n_wape > max(1.25 * p_wape, p_wape + 0.05):
        return f"rolling_wape_regression:{p_wape:.3f}->{n_wape:.3f}"
    if p_crps is not None and n_crps is not None and p_crps > 0.0:
        ratio = n_crps / p_crps
        wape_up = (p_wape is not None and n_wape is not None and n_wape > p_wape + 0.03)
        cov_dn = (p_cov is not None and n_cov is not None and n_cov < p_cov - 0.10)
        if ratio > 1.50 or (ratio > 1.25 and (wape_up or cov_dn)):
            return f"rolling_crps_regression:{p_crps:.2f}->{n_crps:.2f}"
    return None


# ---------------------------------------------------------------------------
# Simple Non-Gameable Proper-Score Sprint Rank
# ---------------------------------------------------------------------------


def _min_group_cov(rep: Mapping[str, Any] | None) -> float | None:
    if not isinstance(rep, Mapping):
        return None
    covs: list[float] = []
    for key in ("per_target", "per_stratum"):
        sub = rep.get(key)
        if isinstance(sub, Mapping):
            for entry in sub.values():
                v = _extract_finite(entry, "coverage_95")
                if v is not None:
                    covs.append(v)
    return min(covs) if covs else None


def sprint_proper_score(receipt: Any, *, prefer_rolling: bool = False) -> tuple[int, int, int, float]:
    """Return lexicographic `(inv_fail, conv_fail, n_restrict, proper_score)` (lower is better)."""
    dec = _gfield(receipt, "decision")
    manifest_ok = bool(_gfield(receipt, "manifest_ok", False))
    n_blocking = len(_gfield(dec, "blocking_violations", ()) or ())
    n_restrict = len(_gfield(dec, "restricting_violations", ()) or ())
    inv_fail = 0 if (manifest_ok and n_blocking == 0) else 1
    conv_fail = 0 if tight_rhat_rank(receipt) == 0 else 1

    rl_rep = _gfield(receipt, "rolling_report") if prefer_rolling else None
    has_rl_score = isinstance(rl_rep, Mapping) and (
        _extract_finite(rl_rep, "equal_group_scaled_crps") is not None
        or _extract_finite(rl_rep, "mean_crps") is not None
        or _extract_wape_local(rl_rep) is not None
    )
    rep = rl_rep if has_rl_score else _gfield(receipt, "train_report")
    if not isinstance(rep, Mapping) or not rep:
        return (inv_fail, conv_fail, n_restrict, float("inf"))
    if bool(rep.get("scaled_crps_nonfinite")) or (
        "equal_group_scaled_crps" in rep
        and rep.get("equal_group_scaled_crps") is None
        and _extract_finite(rep, "mean_crps") is not None
    ):
        return (inv_fail, conv_fail, n_restrict, float("inf"))
    sc_crps = _extract_finite(rep, "equal_group_scaled_crps")
    crps = sc_crps if (sc_crps is not None and sc_crps >= 0.0) else _extract_finite(rep, "mean_crps")
    wape = _extract_wape_local(rep, conservative=True)
    base = crps if (crps is not None and crps >= 0.0) else (wape if wape is not None else float("inf"))
    if not math.isfinite(base):
        return (inv_fail, conv_fail, n_restrict, float("inf"))
    cov = _extract_finite(rep, "coverage_95")
    min_cov = _min_group_cov(rep)
    pen = 0.0
    if cov is not None and cov < 0.80:
        pen += 2.0 * (0.80 - cov)
    if min_cov is not None and min_cov < 0.65:
        pen += 1.0 * (0.65 - min_cov)
    score = base * (1.0 + pen) if base > 0.0 else pen
    return (inv_fail, conv_fail, n_restrict, round(score, 6))


# ---------------------------------------------------------------------------
# Strict Filesystem Containment Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_regular_inside(root: Path, path: Path) -> bool:
    """Verify `path` and every ancestor beneath `root` has no symlinks and ends in a regular file."""
    try:
        root_res = root.resolve()
        rel = Path(os.path.normpath(str(path))).relative_to(Path(os.path.normpath(str(root_res))))
    except ValueError:
        try:
            rel = path.relative_to(root)
        except ValueError:
            return False
    cur = root_res
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    try:
        st = os.lstat(cur)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and cur.resolve().is_relative_to(root_res)


def _is_safe_dir_inside(root: Path, path: Path) -> bool:
    root_res = root.resolve()
    try:
        rel = Path(os.path.normpath(str(path))).relative_to(Path(os.path.normpath(str(root_res))))
    except ValueError:
        try:
            rel = path.relative_to(root)
        except ValueError:
            return False
    cur = root_res
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    return cur.is_dir() and cur.resolve().is_relative_to(root_res)


def _atomic_copy_regular(src: Path, dst: Path) -> None:
    st = os.lstat(src)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise SchemaError(f"Refusing non-regular or symlink file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".v53tmp", dir=str(dst.parent))
    try:
        with src.open("rb") as rfh, os.fdopen(fd, "wb") as wfh:
            shutil.copyfileobj(rfh, wfh)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".v53tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as wfh:
            wfh.write(data)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _copy_tree_strict(src: Path, dst: Path, *, root_bound: Path) -> None:
    """Copy a directory tree strictly rejecting any symlinks, escapes, or non-regular files."""
    if not _is_safe_dir_inside(root_bound, src):
        raise SchemaError(f"Refusing unsafe/symlink source directory: {src}")
    root_res = root_bound.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    for cur_root, dirs, files in os.walk(src, followlinks=False):
        cur_p = Path(cur_root)
        rel_dir = cur_p.relative_to(src)
        for d in list(dirs):
            dp = cur_p / d
            if dp.is_symlink():
                raise SchemaError(f"Symlink directory forbidden inside snapshot/restore tree: {dp}")
            if not dp.resolve().is_relative_to(root_res):
                raise SchemaError(f"Directory escapes workspace root: {dp}")
            (dst / rel_dir / d).mkdir(parents=True, exist_ok=True)
        for fn in sorted(files):
            fp = cur_p / fn
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise SchemaError(f"Symlink or non-regular file forbidden in snapshot/restore tree: {fp}")
            if not fp.resolve().is_relative_to(root_res):
                raise SchemaError(f"File escapes workspace root: {fp}")
            _atomic_copy_regular(fp, dst / rel_dir / fn)


def _validate_tree_regular(root: Path) -> None:
    if not root.is_dir() or root.is_symlink():
        raise SchemaError(f"Invalid snapshot directory: {root}")
    root_res = root.resolve()
    for cur_root, dirs, files in os.walk(root, followlinks=False):
        cur_p = Path(cur_root)
        for d in dirs:
            if (cur_p / d).is_symlink():
                raise SchemaError(f"Symlink directory forbidden in snapshot: {cur_p / d}")
        for fn in files:
            fp = cur_p / fn
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or not fp.resolve().is_relative_to(root_res):
                raise SchemaError(f"Unsafe file in snapshot: {fp}")


# ---------------------------------------------------------------------------
# Crash-Recoverable Physical Train-Only Exploration Quarantine (Codex P1-1/P1-4)
# ---------------------------------------------------------------------------


def _is_driver_csv_rel(rel: Path) -> bool:
    return "drivers" in [p.lower() for p in rel.parts]


def _recover_stale_quarantine(work_dir: Path, stash_dir: Path) -> None:
    journal_p = Path(stash_dir).resolve() / _QUARANTINE_JOURNAL
    if not journal_p.is_file() or journal_p.is_symlink():
        return
    rec = json.loads(journal_p.read_text(encoding="utf-8"))
    restore_quarantined_data(work_dir, stash_dir, rec)


def quarantine_rolling_data(
    work_dir: Path,
    stash_dir: Path,
    *,
    train_origin: Any,
    obs_visible_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Physically hide post-origin `obs_rolling` rows in `work_dir/data_collected` during EXPLORE.

    Handles BOTH long (`period,target,stratum,value`) and Stage-1 wide (`period,cases,...`) tables
    plus all-future CSVs, fails closed on ambiguous period values, journals the stash BEFORE
    mutating any file, and recovers any interrupted prior quarantine first.
    """
    wd = Path(work_dir).resolve()
    st_dir = Path(stash_dir).resolve()
    st_dir.mkdir(parents=True, exist_ok=True)
    _recover_stale_quarantine(wd, st_dir)

    data_dir = wd / "data_collected"
    receipt: dict[str, Any] = {"quarantined": False, "train_origin": str(train_origin), "files": []}
    if train_origin is None or not data_dir.is_dir() or data_dir.is_symlink():
        return receipt
    origin_key = parse_period_key(train_origin)

    explicit_names = {Path(str(n)).name for n in obs_visible_names if str(n).strip()}
    plan: list[tuple[Path, Path, pd.DataFrame, list[bool]]] = []

    for cur_root, dirs, names in os.walk(data_dir, followlinks=False):
        cur_p = Path(cur_root)
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".") and not (cur_p / d).is_symlink()]
        for fn in sorted(names):
            if fn.startswith(".") or not fn.lower().endswith(".csv"):
                continue
            csv_p = cur_p / fn
            if not _is_regular_inside(data_dir, csv_p):
                continue
            rel = csv_p.relative_to(data_dir)
            is_explicit = csv_p.name in explicit_names
            if _is_driver_csv_rel(rel) and not is_explicit:
                continue
            try:
                df = pd.read_csv(csv_p, dtype={"stratum": str})
            except Exception as exc:
                if is_explicit:
                    raise SchemaError(f"Unreadable observation CSV {rel} during quarantine: {exc}") from exc
                continue
            if "period" not in df.columns or df.empty:
                continue
            keep_mask: list[bool] = []
            o_kind, o_val = origin_key
            o_cmp = o_val[1] if o_kind.startswith("iso:") else o_val
            for val in df["period"].tolist():
                try:
                    pk_kind, pk_val = parse_period_key(val)
                except Exception as exc:
                    raise SchemaError(f"Ambiguous period value {val!r} in {rel} during train-only quarantine") from exc
                cross_iso = o_kind.startswith("iso:") and pk_kind.startswith("iso:")
                if not cross_iso and pk_kind != o_kind:
                    raise SchemaError(
                        f"Incompatible period kind {pk_kind!r} vs origin {o_kind!r} in {rel} during quarantine"
                    )
                pk_cmp = pk_val[1] if pk_kind.startswith("iso:") else pk_val
                keep_mask.append(pk_cmp <= o_cmp)
            if all(keep_mask):
                continue
            # Includes both partial-rolling AND all-future (not any(keep_mask)) observation CSVs!
            plan.append((csv_p, rel, df, keep_mask))

    if not plan:
        return receipt

    stash_tok = secrets.token_hex(6)
    stash_sub = f"data_quarantine_{stash_tok}"
    stash_root = st_dir / stash_sub
    stash_root.mkdir(parents=True, exist_ok=True)
    receipt["stash_subdir"] = stash_sub

    # Phase 1: copy ALL originals to stash and persist journal BEFORE mutating any file in work_dir.
    for csv_p, rel, df, keep_mask in plan:
        dst = stash_root / rel
        _atomic_copy_regular(csv_p, dst)
        orig_sha = _sha256_file(dst)
        n_keep = sum(1 for k in keep_mask if k)
        receipt["files"].append({
            "rel": rel.as_posix(),
            "orig_rows": int(len(df)),
            "train_rows": int(n_keep),
            "hidden_rolling_rows": int(len(df) - n_keep),
            "orig_sha256": orig_sha,
        })
    receipt["quarantined"] = True
    journal_p = st_dir / _QUARANTINE_JOURNAL
    _atomic_write_bytes(journal_p, json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8"))

    # Phase 2: atomically replace each CSV in work_dir with strictly period <= origin rows.
    for csv_p, _rel, df, keep_mask in plan:
        trimmed = df.loc[keep_mask].copy()
        csv_bytes = trimmed.to_csv(index=False).encode("utf-8")
        _atomic_write_bytes(csv_p, csv_bytes)
    return receipt


def restore_quarantined_data(work_dir: Path, stash_dir: Path, receipt: Mapping[str, Any]) -> bool:
    """Two-phase validated bit-for-bit restoration of stashed observation CSVs."""
    files = receipt.get("files") if isinstance(receipt, Mapping) else None
    st_dir = Path(stash_dir).resolve()
    journal_p = st_dir / _QUARANTINE_JOURNAL
    if not files:
        if journal_p.is_file() and not journal_p.is_symlink():
            try:
                journal_p.unlink()
            except OSError:
                pass
        return True
    wd = Path(work_dir).resolve()
    data_dir = wd / "data_collected"
    stash_sub = str(receipt.get("stash_subdir") or "data_quarantine")
    stash_root = st_dir / stash_sub

    # Phase 1: validate EVERY stash entry and destination parent BEFORE touching any destination file.
    validated: list[tuple[Path, Path]] = []
    for entry in files:
        rel = Path(entry["rel"])
        if rel.is_absolute() or ".." in rel.parts:
            raise SchemaError(f"Invalid relative quarantine path: {rel}")
        src = stash_root / rel
        if not _is_regular_inside(stash_root, src):
            raise SchemaError(f"Missing or unsafe quarantined data stash file: {src}")
        if _sha256_file(src) != entry["orig_sha256"]:
            raise SchemaError(f"Quarantined data stash digest mismatch for {rel}")
        dst = data_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not _is_safe_dir_inside(data_dir, dst.parent):
            raise SchemaError(f"Refusing symlink/escape on quarantine restore dir: {dst.parent}")
        validated.append((src, dst))

    # Phase 2: atomic replace for every validated file, then clear journal.
    for src, dst in validated:
        if dst.is_symlink():
            dst.unlink()
        _atomic_copy_regular(src, dst)

    if journal_p.is_file() and not journal_p.is_symlink():
        try:
            journal_p.unlink()
        except OSError:
            pass
    if stash_root.is_dir() and not stash_root.is_symlink():
        shutil.rmtree(stash_root, ignore_errors=True)
    return True


# ---------------------------------------------------------------------------
# Atomic Monotonic Snapshot / Restore, Manifest Posteriors & Provenance Freeze
# ---------------------------------------------------------------------------


def _load_manifest_dict(work_dir: Path) -> Mapping[str, Any] | None:
    wd = Path(work_dir).resolve()
    for rel in ("output/manifest.yaml", "output/manifest.yml", "output/manifest.json"):
        mp = wd / rel
        if not _is_regular_inside(wd, mp):
            continue
        try:
            txt = mp.read_text(encoding="utf-8")
            obj = json.loads(txt) if rel.endswith(".json") else yaml.safe_load(txt)
            if isinstance(obj, Mapping):
                return obj
        except Exception:
            return None
    return None


def _manifest_extra_files(work_dir: Path) -> list[Path]:
    """Collect relative paths to manifest-referenced posterior files outside _SNAPSHOT_ROOTS."""
    wd = Path(work_dir).resolve()
    obj = _load_manifest_dict(wd)
    if obj is None:
        return []
    raw_paths: list[str] = []
    for k in ("posterior_path", "draws_path"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            raw_paths.append(v.strip())
    folds = obj.get("folds")
    if isinstance(folds, Mapping):
        for fval in folds.values():
            if isinstance(fval, Mapping) and isinstance(fval.get("posterior_path"), str):
                raw_paths.append(fval["posterior_path"].strip())
    for hkey in ("active_hypotheses", "hypotheses"):
        hyps = obj.get(hkey)
        if isinstance(hyps, list):
            for h in hyps:
                if not isinstance(h, Mapping):
                    continue
                if isinstance(h.get("posterior_path"), str) and h["posterior_path"].strip():
                    raw_paths.append(h["posterior_path"].strip())
                fp_map = h.get("fold_posteriors")
                if isinstance(fp_map, Mapping):
                    for fp_v in fp_map.values():
                        if isinstance(fp_v, str) and fp_v.strip():
                            raw_paths.append(fp_v.strip())
    extras: list[Path] = []
    seen: set[str] = set()
    for rp in raw_paths:
        p = Path(rp)
        if p.is_absolute() or ".." in p.parts:
            continue
        if p.parts and p.parts[0] in _SNAPSHOT_ROOTS:
            continue
        full = wd / p
        if _is_regular_inside(wd, full) and p.as_posix() not in seen:
            seen.add(p.as_posix())
            extras.append(p)
    return extras


def _snapshot_workspace(work_dir: Path, snap_dir: Path) -> None:
    """Atomically stage and promote a strict-containment workspace snapshot (never destroys old best early)."""
    wd = Path(work_dir).resolve()
    snap_parent = snap_dir.parent
    snap_parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(4)
    stage = snap_parent / f".{snap_dir.name}_stage_{tok}"
    old = snap_parent / f".{snap_dir.name}_old_{tok}"
    try:
        stage.mkdir(parents=True, exist_ok=True)
        for root_name in _SNAPSHOT_ROOTS:
            src = wd / root_name
            if src.exists() or src.is_symlink():
                _copy_tree_strict(src, stage / root_name, root_bound=wd)
        extras = _manifest_extra_files(wd)
        if extras:
            ext_root = stage / "__extra_manifest_files__"
            for rel in extras:
                _atomic_copy_regular(wd / rel, ext_root / rel)
        _validate_tree_regular(stage)
        if snap_dir.exists():
            snap_dir.rename(old)
        try:
            stage.rename(snap_dir)
        except Exception:
            if old.exists() and not snap_dir.exists():
                old.rename(snap_dir)
            raise
    finally:
        for tmp in (stage, old):
            if tmp.exists() and not tmp.is_symlink():
                shutil.rmtree(tmp, ignore_errors=True)


def _restore_workspace(work_dir: Path, snap_dir: Path) -> None:
    """Validate snapshot upfront, then atomically swap each directory root in `work_dir`."""
    wd = Path(work_dir).resolve()
    if not snap_dir.is_dir():
        return
    _validate_tree_regular(snap_dir)
    tok = secrets.token_hex(4)
    for root_name in _SNAPSHOT_ROOTS:
        dst = wd / root_name
        src = snap_dir / root_name
        if src.is_dir():
            stage = wd / f".v53_restore_{root_name}_{tok}"
            bak = wd / f".v53_bak_{root_name}_{tok}"
            try:
                _copy_tree_strict(src, stage, root_bound=snap_dir)
                if dst.is_symlink():
                    dst.unlink()
                elif dst.exists():
                    dst.rename(bak)
                try:
                    stage.rename(dst)
                except Exception:
                    if bak.exists() and not dst.exists():
                        bak.rename(dst)
                    raise
            finally:
                for tmp in (stage, bak):
                    if tmp.exists() and not tmp.is_symlink():
                        shutil.rmtree(tmp, ignore_errors=True)
        else:
            if dst.is_symlink():
                dst.unlink()
            elif dst.is_dir():
                shutil.rmtree(dst)
    ext_root = snap_dir / "__extra_manifest_files__"
    if ext_root.is_dir():
        for cur_root, _dirs, files in os.walk(ext_root, followlinks=False):
            for fn in files:
                sf = Path(cur_root) / fn
                rel = sf.relative_to(ext_root)
                df = wd / rel
                df.parent.mkdir(parents=True, exist_ok=True)
                if not _is_safe_dir_inside(wd, df.parent):
                    raise SchemaError(f"Unsafe manifest extra restore path: {df}")
                if df.is_symlink():
                    df.unlink()
                _atomic_copy_regular(sf, df)
    for ensure in ("model", "output"):
        (wd / ensure).mkdir(parents=True, exist_ok=True)


def _frozen_model_digests(work_dir: Path) -> dict[str, str]:
    """Capture SHA-256 digests of `model/` files before FINALIZE_ROLLING (locks model code, allows refitting main posterior)."""
    wd = Path(work_dir).resolve()
    digs: dict[str, str] = {}
    mod_dir = wd / "model"
    if _is_safe_dir_inside(wd, mod_dir):
        for cur_root, dirs, files in os.walk(mod_dir, followlinks=False):
            dirs[:] = [d for d in sorted(dirs) if d != "__pycache__" and not (Path(cur_root) / d).is_symlink()]
            for fn in sorted(files):
                if fn.endswith(".pyc"):
                    continue
                fp = Path(cur_root) / fn
                if _is_regular_inside(wd, fp):
                    digs[fp.relative_to(wd).as_posix()] = _sha256_file(fp)
    return digs


def _reset_workspace_for_pivot(work_dir: Path) -> None:
    """Clean model/output/code directories for PIVOT_FRESH while keeping data_collected & memory."""
    wd = Path(work_dir).resolve()
    for root_name in _SNAPSHOT_ROOTS:
        dst = wd / root_name
        if dst.is_symlink():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
    (wd / "model").mkdir(parents=True, exist_ok=True)
    (wd / "output").mkdir(parents=True, exist_ok=True)


def _write_sprint_memory(work_dir: Path, tombstones: Sequence[str], history: Sequence[Mapping[str, Any]]) -> None:
    from v3.lib.research_builder import _write_text_atomic_safe

    lines = ["# Sprint Memory (Host-Owned)", ""]
    if history:
        lines.append("## Prior Sprints")
        for h in history[-6:]:
            lines.append(
                f"- Sprint {h.get('sprint_id')}: inv_ok={h.get('invariants_ok')}, "
                f"rhat={h.get('max_rhat')}, train_wape={h.get('train_wape')}, "
                f"train_crps={h.get('train_crps')}, cov95={h.get('train_cov95')}, action={h.get('action')}"
            )
        lines.append("")
    if tombstones:
        lines.append("## Dead Ends (Do NOT Repeat)")
        for t in tombstones[-6:]:
            lines.append(f"- {t}")
        lines.append("")
    _write_text_atomic_safe(Path(work_dir).resolve(), "scratch/sprint_memory.md", "\n".join(lines), label="sprint_memory")


def _cleanup_ephemeral_scratch(work_dir: Path) -> None:
    from v3.lib.research_builder import _safe_inside_dir

    wd = Path(work_dir).resolve()
    for name in _EPHEMERAL_SCRATCH:
        try:
            p = _safe_inside_dir(wd, f"scratch/{name}", label="ephemeral_scratch")
        except ValueError:
            continue
        if p.is_file() and not p.is_symlink():
            try:
                p.unlink()
            except OSError:
                pass


def _extract_receipt_summary(sprint_id: int, receipt: Any, *, prefer_rolling: bool = False) -> dict[str, Any]:
    dec = _gfield(receipt, "decision")
    b_viols = _gfield(dec, "blocking_violations", ()) or ()
    r_viols = _gfield(dec, "restricting_violations", ()) or ()
    ps = _gfield(receipt, "posterior_summary") or {}
    tr = _gfield(receipt, "train_report") or {}
    rl = _gfield(receipt, "rolling_report") or {}
    rank = sprint_proper_score(receipt, prefer_rolling=prefer_rolling)
    return {
        "sprint_id": sprint_id,
        "manifest_ok": bool(_gfield(receipt, "manifest_ok", False)),
        "invariants_ok": bool(rank[0] == 0),
        "n_blocking": len(b_viols),
        "blocking_codes": sorted({v.code.value for v in b_viols})[:6],
        "n_restricting": len(r_viols),
        "max_rhat": ps.get("max_rhat") if isinstance(ps, Mapping) else None,
        "min_ess": ps.get("min_ess_bulk") or ps.get("min_ess") if isinstance(ps, Mapping) else None,
        "train_report": tr if isinstance(tr, Mapping) else {},
        "rolling_report": rl if isinstance(rl, Mapping) else {},
        "proper_score": rank[3] if math.isfinite(rank[3]) else None,
        "rank_tuple": rank,
        "digest": str(_gfield(receipt, "committed_digest", "")),
    }


def _extract_step_cost(res: Any) -> float:
    for k in ("cost_usd", "est_cost_usd"):
        v = res.get(k) if isinstance(res, Mapping) else getattr(res, k, None)
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0:
            return float(v)
    return 0.0


def _format_cap_str(cap_s: float) -> str:
    if cap_s >= 60.0:
        return f"{cap_s / 60.0:.1f} min ({int(round(cap_s))}s)"
    return f"{max(1, int(round(cap_s)))}s"


def _compute_sprint_cap(s_idx: int, max_sprints: int, rem_now: float | None, reserve_s: float) -> float | None:
    """Front-load Sprint 1 with ~50% of explore budget (capped at 40 min) so initial build finishes cleanly."""
    if rem_now is None:
        return None
    avail = max(0.05, rem_now - reserve_s)
    rem_sprints = max(1, max_sprints - s_idx + 1)
    even = avail / rem_sprints
    if s_idx == 1:
        alloc = max(even, 0.50 * avail) if rem_sprints > 1 else avail
        front = min(2400.0, alloc)
        return max(0.05, min(rem_now, min(avail, front)))
    return max(0.05, min(rem_now, even))


def _has_manifest_file(work_dir: Path) -> bool:
    wd = Path(work_dir).resolve()
    return any(_is_regular_inside(wd, wd / rel) for rel in ("output/manifest.yaml", "output/manifest.yml", "output/manifest.json"))


def _compose_sprint_addendum(
    sprint_id: int,
    *,
    phase: str,
    quickstart_rel: str,
    dossier_rel: str | None,
    directives: Sequence[str],
    pivoted: bool,
    lens: str = "",
    step_cap_s: float | None = None,
) -> str:
    cap_line = (
        f"- **HARD SPRINT TIME CAP: {_format_cap_str(step_cap_s)}** (this overrides any longer outer branch deadline above; "
        "finish calibration, write `output/manifest.yaml`, and exit cleanly BEFORE this cap expires)."
        if step_cap_s is not None
        else ""
    )
    if phase == "finalize_rolling":
        return "\n".join([
            "## v5.3 Final Host OOS Verification Pass",
            *([cap_line] if cap_line else []),
            f"- The host has unveiled the full pre-holdout observations in `data_collected/` (read `{quickstart_rel}`).",
            "- **DO NOT modify any file under `model/`** (model code is frozen to prevent post-rolling overfitting).",
            "- Preserve your validated `period <= origin` posterior from exploration as `fold_posteriors: {rolling: output/posterior_<id>_rolling.nc}`, "
            "and refit the main `posterior_path` (`output/posterior_<id>.nc`) on ALL unveiled pre-holdout observations (`obs_train + obs_rolling`) "
            "so `fold_posteriors.rolling` and `posterior_path` are distinct, converged, and declared in `output/manifest.yaml`.",
            "- Verify `v3.lib.quickstart.self_audit_model(...)` and `python -m v3.host_runner preflight <app_dir> --smoke --probes ...`.",
        ])
    lines = [
        f"## v5.3 Exploration Sprint {sprint_id} (Train-Only Sandbox)",
        *([cap_line] if cap_line else []),
        *(["- " + lens] if lens else []),
        f"- Read `{quickstart_rel}`" + (f", `{dossier_rel}`" if dossier_rel else "") + ", and `scratch/sprint_memory.md` FIRST.",
        "- Your workspace contains strictly `obs_train` observations; evaluate competing mechanistic hypotheses using "
        "internal expanding-origin CV inside `obs_train` scoring **CRPS + 95% interval coverage + WAPE** (include "
        "explicit process/observation overdispersion if intervals are under-covered).",
        "- Run a fast pre-MCMC accounting & lever sanity check (conservation, cohort/dose ledger, zero-coverage, "
        "zero-efficacy) and benchmark `ms/eval` BEFORE launching full MCMC.",
    ]
    if pivoted:
        lines.append("- **FRESH PIVOT:** Prior attempt was reset; consult `scratch/sprint_memory.md` and use a distinct model/sampler parameterization.")
    if directives:
        lines.append("- **Advisory Diagnostics (subordinated to host invariants & vault/isolation rules):**")
        lines.append("  <ADVISORY_DIRECTIVES>")
        for d in directives[:3]:
            lines.append(f"  - {d}")
        lines.append("  </ADVISORY_DIRECTIVES>")
    return "\n".join(lines)


@dataclass(frozen=True)
class SprintConfig:
    """Configuration for the v5.3 Deterministic Sprint Coordinator (supports K=1 and K>1 branches)."""

    state_dir: Path
    max_sprints: int = 4
    parallel_branches: int = 1
    branch_deadline_s: float | None = None
    max_branch_usd: float | None = None
    reserve_ratio: float = 0.20
    min_reserve_s: float = 300.0
    train_origin: Any = None
    obs_visible_names: tuple[str, ...] = ()
    evaluator_mode: str = "none"  # "none" (deterministic baseline) | "llm" (Fresh-Context Evaluator)


def build_sprint_config(args: Any, spec: Any, *, state_dir: Path, parallel_branches: int) -> SprintConfig:
    """Construct SprintConfig from CLI args and optional V5StudySpec (pure Layer-1 helper)."""
    s2a_cfg = getattr(spec, "stage2a_config", None) if spec is not None else None
    dl = getattr(args, "v5_branch_deadline", None)
    if dl is None and spec is not None:
        dl = getattr(spec, "branch_deadline_s", None)
    return SprintConfig(
        state_dir=state_dir,
        max_sprints=max(1, int(getattr(args, "v5_max_sprints", 4) or 4)),
        parallel_branches=max(1, int(parallel_branches)),
        branch_deadline_s=dl,
        max_branch_usd=getattr(args, "v5_sprint_budget_usd", None),
        train_origin=getattr(s2a_cfg, "origin", None) if s2a_cfg is not None else None,
        obs_visible_names=("observations.csv",),
        evaluator_mode=str(getattr(args, "v5_sprint_evaluator", "none") or "none").strip().lower(),
    )


def _apply_hard_fuses(
    dec: EvaluatorDecision,
    *,
    has_best_valid: bool,
    sprint_id: int,
    max_sprints: int,
    remaining_s: float | None,
    reserve_s: float,
    remaining_usd: float | None,
    stagnation_streak: int,
    pivots_used: int,
) -> EvaluatorDecision:
    """Deterministic hard fuses evaluated in strict terminal-first order (override LLM output)."""
    if sprint_id >= max_sprints:
        return EvaluatorDecision("STOP", f"fuse:max_sprints({max_sprints})", (), "fuse", dec.raw_valid, dec.cost_usd)
    if remaining_s is not None and remaining_s <= reserve_s:
        return EvaluatorDecision("STOP", f"fuse:deadline_reserve({remaining_s:.0f}s)", (), "fuse", dec.raw_valid, dec.cost_usd)
    if remaining_usd is not None and remaining_usd <= 0.0:
        return EvaluatorDecision("STOP", "fuse:budget_cap_reached", (), "fuse", dec.raw_valid, dec.cost_usd)
    if stagnation_streak >= 2:
        act = "STOP" if (has_best_valid or pivots_used >= 2) else "PIVOT_FRESH"
        dirs = ("Change model family or sampler.",) if act == "PIVOT_FRESH" else ()
        return EvaluatorDecision(act, "fuse:stagnation_limit", dirs, "fuse", dec.raw_valid, dec.cost_usd)
    if dec.action == "PIVOT_FRESH" and pivots_used >= 2:
        act = "STOP" if has_best_valid else "CONTINUE"
        return EvaluatorDecision(act, "fuse:max_pivots_reached", dec.directives if act == "CONTINUE" else (), "fuse", dec.raw_valid, dec.cost_usd)
    if dec.action == "STOP" and not has_best_valid and pivots_used == 0 and sprint_id < max_sprints:
        return EvaluatorDecision(
            "PIVOT_FRESH", "fuse:no_premature_stop_without_valid_candidate",
            ("Try an alternative parameterization before stopping without a valid model.",),
            "fuse", dec.raw_valid, dec.cost_usd,
        )
    return dec


def _fn_accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))
        for p in sig.parameters.values()
    )


def _call_builder_safe(
    base_fn: Callable[..., Mapping[str, Any]],
    prompt: str,
    work_dir: Path,
    tag: str,
    cancel_event: threading.Event | None,
    *,
    max_budget_usd: float | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if _fn_accepts_kwarg(base_fn, "cancel_event"):
        kw["cancel_event"] = cancel_event
    if max_budget_usd is not None and _fn_accepts_kwarg(base_fn, "max_budget_usd"):
        kw["max_budget_usd"] = max(0.01, float(max_budget_usd))
    if timeout_s is not None and _fn_accepts_kwarg(base_fn, "timeout_s"):
        kw["timeout_s"] = max(0.05, float(timeout_s))
    raw = base_fn(prompt, work_dir, tag, **kw)
    return dict(raw) if isinstance(raw, Mapping) else {"raw_result": raw}


def _call_builder_bounded(
    base_fn: Callable[..., Mapping[str, Any]],
    prompt: str,
    work_dir: Path,
    tag: str,
    cancel_event: threading.Event | None,
    step_timeout_s: float | None,
    *,
    max_budget_usd: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run one builder step under a linked per-sprint timeout event; returns `(res, step_timed_out)`."""
    if step_timeout_s is None:
        return _call_builder_safe(base_fn, prompt, work_dir, tag, cancel_event, max_budget_usd=max_budget_usd), False
    step_ev = threading.Event()
    timed_out_flag = [False]
    done_ev = threading.Event()

    def _on_tmo() -> None:
        if not done_ev.is_set():
            timed_out_flag[0] = True
            step_ev.set()

    def _watch_parent() -> None:
        while not done_ev.is_set():
            if cancel_event is not None and cancel_event.wait(timeout=0.05):
                step_ev.set()
                return

    timer = threading.Timer(max(0.05, float(step_timeout_s)), _on_tmo)
    timer.daemon = True
    timer.start()
    watcher = None
    if cancel_event is not None:
        if cancel_event.is_set():
            step_ev.set()
        else:
            watcher = threading.Thread(target=_watch_parent, daemon=True)
            watcher.start()
    try:
        res = _call_builder_safe(
            base_fn, prompt, work_dir, tag, step_ev, max_budget_usd=max_budget_usd, timeout_s=step_timeout_s
        )
    finally:
        done_ev.set()
        timer.cancel()
        if watcher is not None:
            watcher.join(timeout=0.3)
    return res, timed_out_flag[0]


def _check_finalize_acceptance(
    r_pre: Any,
    r_post: Any,
    pre_frozen: Mapping[str, str],
    post_frozen: Mapping[str, str],
) -> str | None:
    """Return rejection reason if FINALIZE_ROLLING regressed fit, broke provenance, or mutated frozen model."""
    post_r = _gfield(r_post, "rolling_report")
    if not isinstance(post_r, Mapping) or post_r.get("independent_out_of_sample") is not True:
        return "finalize_missing_independent_oos"
    if pre_frozen and post_frozen != pre_frozen:
        return "finalize_mutated_frozen_model"
    pre_roll_rank = sprint_proper_score(r_pre, prefer_rolling=True)
    post_roll_rank = sprint_proper_score(r_post, prefer_rolling=True)
    pre_blk = len(_gfield(_gfield(r_pre, "decision"), "blocking_violations", ()) or ())
    post_blk = len(_gfield(_gfield(r_post, "decision"), "blocking_violations", ()) or ())
    if post_roll_rank[0] > pre_roll_rank[0] or post_blk > pre_blk:
        return "finalize_broke_invariants"
    if pre_roll_rank[1] == 0 and post_roll_rank[1] > 0:
        return "finalize_broke_convergence"
    if post_roll_rank[2] > pre_roll_rank[2]:
        return "finalize_added_restricting_violations"
    pre_tr_rank = sprint_proper_score(r_pre, prefer_rolling=False)
    post_tr_rank = sprint_proper_score(r_post, prefer_rolling=False)
    if math.isfinite(pre_tr_rank[3]) and (
        not math.isfinite(post_tr_rank[3]) or post_tr_rank[3] > max(1.35 * pre_tr_rank[3], pre_tr_rank[3] + 1e-6)
    ):
        return f"finalize_train_score_regression:{pre_tr_rank[3]}->{post_tr_rank[3]}"
    pre_r = _gfield(r_pre, "rolling_report")
    if isinstance(pre_r, Mapping) and (
        _extract_finite(pre_r, "mean_crps") is not None or _extract_wape_local(pre_r) is not None
    ):
        reg = critic_repair_regressed(r_pre, r_post)
        if reg is not None:
            return f"finalize_{reg}"
        if math.isfinite(pre_roll_rank[3]) and (
            not math.isfinite(post_roll_rank[3]) or post_roll_rank[3] > max(1.15 * pre_roll_rank[3], pre_roll_rank[3] + 1e-6)
        ):
            return f"finalize_rolling_score_regression:{pre_roll_rank[3]}->{post_roll_rank[3]}"
    return None


def wrap_sprint_builder(
    base_builder_fn: Callable[..., Mapping[str, Any]],
    *,
    config: SprintConfig,
    train_eval_fn: Callable[[Path], Any] | None = None,
    rolling_eval_fn: Callable[[Path], Any] | None = None,
    evaluator_llm_fn: Callable[..., Mapping[str, Any]] | None = None,
) -> Callable[..., Mapping[str, Any]]:
    """Wrap `base_builder_fn` in the v5.3 Deterministic Sprint Coordinator."""
    from v3.lib.research_builder import (
        _is_repair_tag,
        _prepare_scratch_assets,
        branch_lens_guidance,
        build_harness_addendum,
        generate_data_dossier,
        safe_log_slug,
    )

    max_sprints = max(1, int(config.max_sprints))

    def sprint_builder(
        prompt: str,
        work_dir: Path,
        tag: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {"rc": 143, "timed_out": False, "cancelled": True, "reap_quiesced": True}

        wd = Path(work_dir).resolve()
        is_repair = _is_repair_tag(tag)
        lens_s = branch_lens_guidance(tag, max(1, int(config.parallel_branches))) if int(config.parallel_branches) > 1 else ""

        # Critic repair rounds run as a single direct pass (V5Workflow owns critic-repair transactions).
        if is_repair or train_eval_fn is None:
            qs_rel, dossier_rel = _prepare_scratch_assets(wd, "sprint", is_repair=is_repair)
            add = build_harness_addendum(
                "sprint",
                tag=tag,
                parallel_branches=max(1, int(config.parallel_branches)),
                dossier_rel=dossier_rel,
                quickstart_rel=qs_rel,
            )
            return _call_builder_safe(base_builder_fn, f"{prompt}\n\n{add}", wd, tag, cancel_event)

        slug = safe_log_slug(tag)
        sprint_state = Path(config.state_dir).resolve() / "sprints" / slug
        sprint_state.mkdir(parents=True, exist_ok=True)
        run_tok = secrets.token_hex(6)
        best_snap = sprint_state / f"best_snapshot_{run_tok}"
        t0 = time.monotonic()
        abs_dl = (t0 + float(config.branch_deadline_s)) if config.branch_deadline_s is not None else None
        reserve_s = (
            min(float(config.min_reserve_s), 0.35 * float(config.branch_deadline_s))
            if config.branch_deadline_s is not None
            else 0.0
        )
        if config.branch_deadline_s is not None:
            reserve_s = max(reserve_s, float(config.reserve_ratio) * float(config.branch_deadline_s))

        q_receipt: dict[str, Any] = {"quarantined": False, "files": []}
        qs_rel, dossier_rel = "scratch/v5_quickstart.md", None
        history: list[dict[str, Any]] = []
        tombstones: list[str] = []
        best_rank: tuple[int, int, int, float] | None = None
        best_sprint_id: int | None = None
        has_current_snap = False
        stagnation_streak = 0
        pivots_used = 0
        cum_cost = 0.0
        directives: tuple[str, ...] = ()
        pivoted_prev = False
        last_res: dict[str, Any] = {"rc": 1, "reap_quiesced": True}
        all_quiesced = True

        try:
            # Physically quarantine obs_rolling rows INSIDE try so dossier/crash always restores cleanly!
            q_receipt = quarantine_rolling_data(
                wd, sprint_state, train_origin=config.train_origin, obs_visible_names=config.obs_visible_names
            )
            qs_rel, dossier_rel = _prepare_scratch_assets(wd, "sprint", is_repair=False)

            for s_idx in range(1, max_sprints + 1):
                if cancel_event is not None and cancel_event.is_set():
                    last_res = {**last_res, "rc": 143, "cancelled": True, "reap_quiesced": all_quiesced}
                    break
                rem_usd_pre = (float(config.max_branch_usd) - cum_cost) if config.max_branch_usd is not None else None
                if rem_usd_pre is not None and rem_usd_pre <= 0.0:
                    break
                _write_sprint_memory(wd, tombstones, history)
                rem_now = (abs_dl - time.monotonic()) if abs_dl is not None else None
                step_cap = _compute_sprint_cap(s_idx, max_sprints, rem_now, reserve_s)
                add = _compose_sprint_addendum(
                    s_idx, phase="explore", quickstart_rel=qs_rel, dossier_rel=dossier_rel,
                    directives=directives, pivoted=pivoted_prev, lens=lens_s, step_cap_s=step_cap,
                )
                step_tag = f"{tag}__s{s_idx}"
                step_timed_out = False
                step_exc_err: str | None = None
                try:
                    step_res, step_timed_out = _call_builder_bounded(
                        base_builder_fn, f"{prompt}\n\n{add}", wd, step_tag, cancel_event, step_cap,
                        max_budget_usd=rem_usd_pre,
                    )
                except Exception as exc:
                    if getattr(exc, "read_only_mutation", False) or type(exc).__name__ == "ReadOnlyMutationError":
                        raise
                    if cancel_event is not None and cancel_event.is_set():
                        raise
                    step_exc_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                    # Fail-closed default: unknown exception quiescence MUST be False (Codex P1-3)
                    step_res = {
                        "rc": 1,
                        "error": step_exc_err,
                        "cost_usd": _extract_step_cost(exc),
                        "reap_quiesced": getattr(exc, "reap_quiesced", False) is True,
                    }
                cum_cost += _extract_step_cost(step_res)
                last_res = step_res
                step_q = step_res.get("reap_quiesced") is True
                all_quiesced = all_quiesced and step_q
                if cancel_event is not None and cancel_event.is_set():
                    last_res = {**step_res, "rc": 143, "cancelled": True, "reap_quiesced": all_quiesced}
                    break
                if not step_q:
                    last_res = {**step_res, "reap_quiesced": False, "sprint_halted_reason": "reap_unquiesced"}
                    break
                if bool(step_res.get("self_abstain", False)):
                    break
                if step_timed_out or step_exc_err:
                    reason_s = "sprint_step_timeout" if step_timed_out else f"builder_error:{step_exc_err}"
                    salvaged_ev: dict[str, Any] | None = None
                    if _has_manifest_file(wd):
                        try:
                            rcpt_tmo = train_eval_fn(wd)
                            cand_ev = _extract_receipt_summary(s_idx, rcpt_tmo, prefer_rolling=False)
                            if cand_ev["manifest_ok"]:
                                salvaged_ev = cand_ev
                        except Exception:
                            salvaged_ev = None
                    if salvaged_ev is not None:
                        ev = salvaged_ev
                        cur_rank = ev["rank_tuple"]
                        improved = best_rank is None or cur_rank < best_rank
                        if improved:
                            _snapshot_workspace(wd, best_snap)
                            best_rank = cur_rank
                            best_sprint_id = s_idx
                            has_current_snap = True
                            stagnation_streak = 0
                        else:
                            stagnation_streak += 1
                        rem_after = (abs_dl - time.monotonic()) if abs_dl is not None else None
                        rem_usd_a = (float(config.max_branch_usd) - cum_cost) if config.max_branch_usd is not None else None
                        budget_done = (
                            s_idx >= max_sprints
                            or (rem_after is not None and rem_after <= reserve_s)
                            or (rem_usd_a is not None and rem_usd_a <= 0.0)
                        )
                        act_s = "STOP" if budget_done else "CONTINUE"
                        history.append({
                            "sprint_id": s_idx,
                            "invariants_ok": ev["invariants_ok"],
                            "max_rhat": ev["max_rhat"],
                            "train_wape": (ev["train_report"] or {}).get("pooled_wape"),
                            "train_crps": (ev["train_report"] or {}).get("mean_crps"),
                            "train_scaled_crps": (ev["train_report"] or {}).get("equal_group_scaled_crps"),
                            "train_cov95": (ev["train_report"] or {}).get("coverage_95"),
                            "proper_score": ev["proper_score"],
                            "improved": improved,
                            "salvaged_on_timeout": True,
                            "action": act_s,
                            "raw_action": reason_s,
                            "eval_source": "fuse",
                            "rationale": f"{reason_s}_salvaged",
                        })
                        if budget_done:
                            break
                        if not improved and has_current_snap:
                            _restore_workspace(wd, best_snap)
                        pivoted_prev = False
                        directives = ("Previous sprint timed out after producing a scored manifest; refine from the saved best snapshot.",)
                        continue
                    stagnation_streak += 1
                    tombstones.append(f"Sprint {s_idx}: {reason_s}")
                    history.append({
                        "sprint_id": s_idx, "invariants_ok": False, "max_rhat": None,
                        "train_wape": None, "train_crps": None, "train_cov95": None,
                        "proper_score": None, "improved": False,
                        "action": "PIVOT_FRESH" if pivots_used < 2 else "STOP",
                        "raw_action": reason_s, "eval_source": "fuse", "rationale": reason_s,
                    })
                    rem_after = (abs_dl - time.monotonic()) if abs_dl is not None else None
                    rem_usd_a = (float(config.max_branch_usd) - cum_cost) if config.max_branch_usd is not None else None
                    if (
                        s_idx >= max_sprints
                        or (rem_after is not None and rem_after <= reserve_s)
                        or (rem_usd_a is not None and rem_usd_a <= 0.0)
                    ):
                        break
                    if pivots_used < 2:
                        pivots_used += 1
                        _reset_workspace_for_pivot(wd)
                        pivoted_prev = True
                        directives = ("Previous sprint timed out or errored; use a faster, simpler parameterization.",)
                    else:
                        break
                    continue

                rcpt = train_eval_fn(wd)
                ev = _extract_receipt_summary(s_idx, rcpt, prefer_rolling=False)
                cur_rank = ev["rank_tuple"]
                improved = best_rank is None or cur_rank < best_rank
                if improved:
                    _snapshot_workspace(wd, best_snap)
                    best_rank = cur_rank
                    best_sprint_id = s_idx
                    has_current_snap = True
                    stagnation_streak = 0
                else:
                    stagnation_streak += 1

                has_best_valid = (
                    best_rank is not None
                    and best_rank[0] == 0
                    and best_rank[1] == 0
                    and math.isfinite(best_rank[3])
                )
                rem_s = (abs_dl - time.monotonic()) if abs_dl is not None else None
                rem_usd = (float(config.max_branch_usd) - cum_cost) if config.max_branch_usd is not None else None
                notes_p = wd / "output" / "notes.md"
                notes_txt = (
                    notes_p.read_text(encoding="utf-8", errors="replace")[:240]
                    if _is_regular_inside(wd, notes_p)
                    else ""
                )
                pkt = build_evaluator_packet(
                    history,
                    budget={
                        "sprints_used": s_idx, "max_sprints": max_sprints,
                        "elapsed_s": time.monotonic() - t0, "remaining_s": rem_s,
                        "cost_usd": cum_cost, "remaining_usd": rem_usd,
                        "stagnation_streak": stagnation_streak, "pivots_used": pivots_used,
                    },
                    current_eval=ev,
                    best_sprint_id=best_sprint_id,
                    tried_and_failed=tombstones,
                    untrusted_notes=notes_txt,
                )
                # Enforce hard budget/sprint/deadline fuses BEFORE paying for an LLM evaluator call!
                pre_budget_out = (
                    s_idx >= max_sprints
                    or (rem_s is not None and rem_s <= reserve_s)
                    or (rem_usd is not None and rem_usd <= 0.0)
                )
                use_llm = evaluator_llm_fn if (config.evaluator_mode == "llm" and not pre_budget_out) else None
                eval_log = sprint_state / f"evaluator_s{s_idx}.jsonl"
                raw_dec = evaluate_sprint_progress(
                    pkt,
                    has_best_valid=has_best_valid,
                    llm_fn=use_llm,
                    log_path=eval_log,
                    cancel_event=cancel_event,
                    max_budget_usd=rem_usd,
                )
                cum_cost += raw_dec.cost_usd
                final_dec = _apply_hard_fuses(
                    raw_dec,
                    has_best_valid=has_best_valid,
                    sprint_id=s_idx,
                    max_sprints=max_sprints,
                    remaining_s=(abs_dl - time.monotonic()) if abs_dl is not None else None,
                    reserve_s=reserve_s,
                    remaining_usd=(float(config.max_branch_usd) - cum_cost) if config.max_branch_usd is not None else None,
                    stagnation_streak=stagnation_streak,
                    pivots_used=pivots_used,
                )
                history.append({
                    "sprint_id": s_idx,
                    "invariants_ok": ev["invariants_ok"],
                    "max_rhat": ev["max_rhat"],
                    "train_wape": (ev["train_report"] or {}).get("pooled_wape"),
                    "train_crps": (ev["train_report"] or {}).get("mean_crps"),
                    "train_cov95": (ev["train_report"] or {}).get("coverage_95"),
                    "proper_score": ev["proper_score"],
                    "improved": improved,
                    "action": final_dec.action,
                    "raw_action": raw_dec.action,
                    "eval_source": final_dec.source,
                    "rationale": final_dec.rationale,
                })

                if final_dec.action == "STOP":
                    break
                if final_dec.action == "PIVOT_FRESH":
                    pivots_used += 1
                    stagnation_streak = 0
                    tombstones.append(
                        f"Sprint {s_idx}: blocks={ev['blocking_codes']}, rhat={ev['max_rhat']}, "
                        f"reason={final_dec.rationale[:100]}"
                    )
                    _reset_workspace_for_pivot(wd)
                    pivoted_prev = True
                    directives = final_dec.directives
                else:
                    if not improved and has_current_snap:
                        _restore_workspace(wd, best_snap)
                    pivoted_prev = False
                    directives = final_dec.directives
        finally:
            # Always recover monotonic best snapshot on confirmed quiescence (even on cancel/error - Codex P2-1),
            # then always restore quarantined obs_rolling CSVs cleanly when quiescent (or via journal).
            if has_current_snap and all_quiesced:
                try:
                    _restore_workspace(wd, best_snap)
                except Exception:
                    pass
            if all_quiesced:
                restore_quarantined_data(wd, sprint_state, q_receipt)

        if all_quiesced and q_receipt.get("quarantined") and dossier_rel:
            try:
                generate_data_dossier(wd, out_path=dossier_rel)
            except Exception:
                pass

        # Single confirmatory FINALIZE_ROLLING check after obs_rolling is unveiled (Codex P1-6)
        rolling_summary: dict[str, Any] = {"ran": False}
        if (
            rolling_eval_fn is not None
            and all_quiesced
            and not (cancel_event is not None and cancel_event.is_set())
            and not bool(last_res.get("self_abstain", False))
            and has_current_snap
            and best_sprint_id is not None
        ):
            r_pre = rolling_eval_fn(wd)
            r_pre_rep = _gfield(r_pre, "rolling_report") or {}
            need_roll_fold = not (isinstance(r_pre_rep, Mapping) and r_pre_rep.get("independent_out_of_sample") is True)
            rem_s = (abs_dl - time.monotonic()) if abs_dl is not None else None
            rem_usd = (float(config.max_branch_usd) - cum_cost) if config.max_branch_usd is not None else None
            fin_margin_s = (
                min(120.0, 0.25 * float(config.branch_deadline_s))
                if config.branch_deadline_s is not None
                else 0.0
            )
            min_fin_run = 30.0 if (config.branch_deadline_s is None or float(config.branch_deadline_s) >= 180.0) else 0.5
            fin_cap = (rem_s - fin_margin_s) if rem_s is not None else None
            if need_roll_fold and (fin_cap is None or fin_cap >= min_fin_run) and (rem_usd is None or rem_usd > 0.0):
                pre_frozen = _frozen_model_digests(wd)
                add_fin = _compose_sprint_addendum(
                    len(history) + 1, phase="finalize_rolling", quickstart_rel=qs_rel,
                    dossier_rel=dossier_rel, directives=(), pivoted=False, step_cap_s=fin_cap,
                )
                fin_err: str | None = None
                fin_tmo = False
                try:
                    fin_res, fin_tmo = _call_builder_bounded(
                        base_builder_fn, f"{prompt}\n\n{add_fin}", wd, f"{tag}__finalize", cancel_event, fin_cap,
                        max_budget_usd=rem_usd,
                    )
                except Exception as exc:
                    if getattr(exc, "read_only_mutation", False) or type(exc).__name__ == "ReadOnlyMutationError":
                        raise
                    if cancel_event is not None and cancel_event.is_set():
                        raise
                    fin_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                    fin_res = {
                        "rc": 1,
                        "error": fin_err,
                        "cost_usd": _extract_step_cost(exc),
                        "reap_quiesced": getattr(exc, "reap_quiesced", False) is True,
                    }
                cum_cost += _extract_step_cost(fin_res)
                fin_q = fin_res.get("reap_quiesced") is True
                all_quiesced = all_quiesced and fin_q
                if fin_q and not fin_tmo and not fin_err and not (cancel_event is not None and cancel_event.is_set()):
                    r_post = rolling_eval_fn(wd)
                    rej = _check_finalize_acceptance(r_pre, r_post, pre_frozen, _frozen_model_digests(wd))
                    if rej is not None:
                        _restore_workspace(wd, best_snap)
                        rolling_summary = {"ran": True, "rolled_back": True, "reason": rej}
                    else:
                        post_rank = sprint_proper_score(r_post, prefer_rolling=True)
                        rolling_summary = {"ran": True, "rolled_back": False, "post_score": post_rank[3]}
                else:
                    if fin_q:
                        _restore_workspace(wd, best_snap)
                    rolling_summary = {
                        "ran": True,
                        "rolled_back": fin_q,
                        "reason": fin_err or ("finalize_timeout" if fin_tmo else "finalize_cancelled_or_unquiesced"),
                    }
            else:
                rolling_summary = {"ran": True, "rolled_back": False, "reused_existing_fold": not need_roll_fold}

        _cleanup_ephemeral_scratch(wd)
        summary = {
            "run_token": run_tok,
            "sprints_ran": len(history),
            "best_sprint_id": best_sprint_id,
            "pivots_used": pivots_used,
            "cumulative_cost_usd": round(cum_cost, 6),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "quarantine": q_receipt,
            "rolling_finalize": rolling_summary,
            "history": history,
        }
        _atomic_write_bytes(sprint_state / "sprint_summary.json", json.dumps(summary, indent=2, sort_keys=True).encode("utf-8"))
        out_res = dict(last_res)
        if (
            has_current_snap
            and best_sprint_id is not None
            and all_quiesced
            and not (cancel_event is not None and cancel_event.is_set())
            and not bool(out_res.get("self_abstain", False))
        ):
            out_res["rc"] = 0
            out_res.pop("error", None)
            out_res["timed_out"] = False
        return {
            **out_res,
            "cost_usd": round(cum_cost, 6),
            "reap_quiesced": all_quiesced,
            "sprint_summary": summary,
        }

    return sprint_builder
