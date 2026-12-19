"""Clean-room offline reproduction and host-run coupling probe verification."""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from v3.adapters._proc import _terminate_pg

from v3._contract_utils import is_holdout_fit_split as _is_holdout_fit_split
from v3._verifier.common import (
    _DET_SENS_TOKENS,
    _FORBIDDEN_CACHE_EXTS,
    _PROB_SENS_TOKENS,
    _SCEN_VALUE_COLS,
    _load_csv_rows,
    _load_manifest_entries,
    _normalize_rel_data_path,
    _safe_read_json,
    _safe_read_yaml,
    _sha256,
    _to_float,
)
from v3._verifier.contract import _extract_pivotal_rows


def _collect_prob_draw_counts(sens_doc: Any) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    def _walk(obj: Any, path: str = "", in_prob: bool = False) -> None:
        if not isinstance(obj, dict) or any(dt in str(obj.get("method") or obj.get("type") or "").lower() for dt in ("deterministic", "tornado", "grid", "analytic", "one_way")):
            return
        is_p = in_prob or any(pt in str(obj.get("method") or obj.get("type") or "").lower() for pt in _PROB_SENS_TOKENS)
        if is_p:
            if isinstance(dids := (obj.get("draw_ids") or obj.get("posterior_draw_ids")), list) and dids:
                uniq_dids = {json.dumps(x, sort_keys=True, default=str) if isinstance(x, (dict, list)) else x for x in dids}
                found.append((f"{path}.draw_ids(unique)", len(uniq_dids)))
            for dk in ("n_draws", "n_draws_per_hypothesis", "psa_draws", "psa_draws_per_hypothesis", "n_mc_draws"):
                if dk in obj and (fv := _to_float(obj.get(dk))) is not None and math.isfinite(fv) and fv > 0:
                    found.append((f"{path}.{dk}".lstrip("."), int(round(fv))))
        for k, v in obj.items():
            kl = str(k).lower()
            if any(dt in kl for dt in _DET_SENS_TOKENS) and not any(pt in kl for pt in _PROB_SENS_TOKENS):
                continue
            cp = is_p or any(pt in kl for pt in _PROB_SENS_TOKENS)
            if isinstance(v, dict):
                _walk(v, f"{path}.{k}".lstrip("."), cp)
            elif isinstance(v, list):
                for i, it in enumerate(v[:20]):
                    _walk(it, f"{path}.{k}[{i}]".lstrip("."), cp)
    _walk(sens_doc)
    return found


_FROZEN_MODEL_SIBLING_EXTS = frozenset({".json", ".yaml", ".yml"})
_MAX_FROZEN_SIBLING_BYTES = 4 * 1024 * 1024
_MAX_FROZEN_SIBLINGS_COUNT = 16
_MAX_FROZEN_SIBLINGS_TOTAL_BYTES = 10 * 1024 * 1024
_SIBLING_BLOCKED_STEMS = frozenset({
    "calibration", "calibration_fit", "scenarios", "sensitivity", "answer",
    "holdout_eval", "holdout_seal_audit", "posterior_diagnostics", "verifier_report",
    "v3_handoff", "claim_review", "claim_provenance", "policy_gate", "traceability",
    "credentials", "secrets", "secret", "env",
})
_SIBLING_BLOCKED_SUBSTRS = (
    "cache", "posterior_draw", "posterior_sample", "chain_draws", "mcmc_draws",
    "credential", "secret", "api_key", "apikey", "private_key", "token",
)
_SIBLING_BLOCKED_DIRS = frozenset({"cache", "_cache", "tmp", "output", "outputs", "results", "artifacts"})


def _has_symlink_between(path: Path, root: Path) -> bool:
    cur = path
    while cur != root and cur != cur.parent:
        if cur.is_symlink():
            return True
        cur = cur.parent
    return root.is_symlink()


def _safe_copy_no_follow(src_res: Path, dst_root: Path, rel_p: Path) -> bool:
    """Copy `src_res` into `dst_root / rel_p` rejecting any symlinked destination component or path escape."""
    if rel_p.is_absolute() or ".." in rel_p.parts:
        return False
    dst_root_res = dst_root.resolve()
    dst_f = dst_root / rel_p
    cur_d = dst_root
    for part in rel_p.parent.parts:
        cur_d = cur_d / part
        if cur_d.is_symlink():
            return False
        cur_d.mkdir(exist_ok=True)
    if dst_f.is_symlink() or dst_f.exists():
        return False
    if dst_root_res not in dst_f.parent.resolve().parents and dst_f.parent.resolve() != dst_root_res:
        return False
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(dst_f), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as out_fh, src_res.open("rb") as in_fh:
            shutil.copyfileobj(in_fh, out_fh)
    except Exception:
        try:
            dst_f.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True


def _copy_py_tree(src: Path, dst: Path) -> int:
    if not src.is_dir() or src.is_symlink() or dst.is_symlink():
        return 0
    src_res = src.resolve()
    copied = 0
    for pyf in sorted(src.rglob("*.py")):
        if "__pycache__" in pyf.parts or _has_symlink_between(pyf, src):
            continue
        try:
            py_res = pyf.resolve()
            if src_res not in py_res.parents:
                continue
        except OSError:
            continue
        rel_p = pyf.relative_to(src)
        if _safe_copy_no_follow(py_res, dst, rel_p):
            copied += 1
    return copied


def _is_safe_frozen_sibling_rel(rel_p: Path) -> bool:
    if rel_p.is_absolute() or ".." in rel_p.parts or "__pycache__" in rel_p.parts:
        return False
    if any(part.startswith(".") for part in rel_p.parts):
        return False
    if any(part.lower() in _SIBLING_BLOCKED_DIRS or "cache" in part.lower() for part in rel_p.parts[:-1]):
        return False
    stem_l = rel_p.stem.lower()
    rel_l = rel_p.as_posix().lower()
    if stem_l in _SIBLING_BLOCKED_STEMS:
        return False
    if any(sub in rel_l for sub in _SIBLING_BLOCKED_SUBSTRS):
        return False
    return True


def _copy_frozen_model_siblings(app_dir: Path, dst_model: Path) -> int:
    """Copy frozen non-.py sibling JSON/YAML configs (e.g. `model/central_theta_frozen.json`) into cleanroom/probe sandbox (#539)."""
    model_dir = app_dir / "model"
    if not model_dir.is_dir() or model_dir.is_symlink() or dst_model.is_symlink():
        return 0
    model_res = model_dir.resolve()
    from v3.holdout_seal import _is_calibration_freeze_file, hash_tree_recursive

    all_f = hash_tree_recursive(model_dir)
    cal_f = {k: v for k, v in all_f.items() if _is_calibration_freeze_file(k)}
    if not cal_f:
        return 0
    seal_aud = _safe_read_json(app_dir / "output" / "holdout_seal_audit.json")
    if isinstance(seal_aud, dict) and seal_aud.get("configured") is True:
        auth_seal = (
            isinstance(seal_aud.get("pre_holdout_freeze_digest"), str)
            and len(seal_aud["pre_holdout_freeze_digest"].strip()) >= 16
            and isinstance(seal_aud.get("pre_holdout_freeze_files"), list)
            and bool(seal_aud["pre_holdout_freeze_files"])
            and seal_aud.get("frozen_integrity_ok") is not False
        )
        if not auth_seal:
            # Fail closed on malformed/tampered freeze metadata instead of copying unverified model/ files
            return 0
        cand_rels = sorted({str(x) for x in seal_aud["pre_holdout_freeze_files"] if str(x) in cal_f})
    else:
        cand_rels = sorted(cal_f)

    copied = 0
    total_bytes = 0
    for rel in cand_rels:
        if copied >= _MAX_FROZEN_SIBLINGS_COUNT:
            break
        rel_p = Path(rel)
        suf = rel_p.suffix.lower()
        if suf == ".py" or suf in _FORBIDDEN_CACHE_EXTS or suf not in _FROZEN_MODEL_SIBLING_EXTS:
            continue
        if not _is_safe_frozen_sibling_rel(rel_p):
            continue
        src_f = model_dir / rel_p
        if not src_f.is_file() or _has_symlink_between(src_f, model_dir):
            continue
        try:
            src_res = src_f.resolve()
            fsize = src_res.stat().st_size
            if (
                model_res not in src_res.parents
                or fsize > _MAX_FROZEN_SIBLING_BYTES
                or (total_bytes + fsize) > _MAX_FROZEN_SIBLINGS_TOTAL_BYTES
            ):
                continue
        except OSError:
            continue
        if _safe_copy_no_follow(src_res, dst_model, rel_p):
            copied += 1
            total_bytes += fsize
    return copied


def _expr_guards_sched_getaffinity(expr: ast.AST) -> bool:
    """True if boolean test expression checks `hasattr(..., 'sched_getaffinity')` or `sys.platform`."""
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in ("hasattr", "getattr"):
            if len(sub.args) >= 2 and isinstance(sub.args[1], ast.Constant) and sub.args[1].value == "sched_getaffinity":
                return True
        if isinstance(sub, ast.Attribute) and sub.attr == "platform" and isinstance(sub.value, ast.Name) and sub.value.id == "sys":
            return True
    return False


def _try_catches_attr_error(node: ast.Try) -> bool:
    for h in node.handlers:
        if h.type is None:
            return True
        names: list[str] = []
        if isinstance(h.type, ast.Name):
            names.append(h.type.id)
        elif isinstance(h.type, ast.Tuple):
            names.extend(elt.id for elt in h.type.elts if isinstance(elt, ast.Name))
        if any(nm in ("AttributeError", "Exception", "BaseException", "OSError") for nm in names):
            return True
    return False


def _file_has_unguarded_sched_getaffinity(src: str) -> bool:
    """AST-based check: return True if ANY `sched_getaffinity` call/attribute access lacks a local guard (#540)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "sched_getaffinity" in src

    direct_imported = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            if any(al.name == "sched_getaffinity" for al in node.names):
                direct_imported = True

    unguarded = False

    def _walk(node: ast.AST, guarded: bool) -> None:
        nonlocal unguarded
        if unguarded:
            return
        if isinstance(node, ast.Attribute) and node.attr == "sched_getaffinity":
            if not guarded:
                unguarded = True
            return
        if direct_imported and isinstance(node, ast.Name) and node.id == "sched_getaffinity":
            if not guarded:
                unguarded = True
            return
        if isinstance(node, ast.Try):
            body_g = guarded or _try_catches_attr_error(node)
            for stmt in node.body:
                _walk(stmt, body_g)
            for h in node.handlers:
                _walk(h, guarded)
            for stmt in node.orelse:
                _walk(stmt, guarded)
            for stmt in node.finalbody:
                _walk(stmt, guarded)
            return
        if isinstance(node, ast.If):
            _walk(node.test, guarded)
            then_g = guarded or _expr_guards_sched_getaffinity(node.test)
            for stmt in node.body:
                _walk(stmt, then_g)
            for stmt in node.orelse:
                _walk(stmt, guarded)
            return
        if isinstance(node, ast.IfExp):
            _walk(node.test, guarded)
            _walk(node.body, guarded or _expr_guards_sched_getaffinity(node.test))
            _walk(node.orelse, guarded)
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            cur_g = guarded
            for val in node.values:
                _walk(val, cur_g)
                if _expr_guards_sched_getaffinity(val):
                    cur_g = True
            return
        for child in ast.iter_child_nodes(node):
            _walk(child, guarded)

    _walk(tree, False)
    return unguarded


def check_cross_os_portability(app_dir: Path, warn: list[str]) -> None:
    """Warn if `model/*.py` calls Linux-only `os.sched_getaffinity` without a local guard/fallback (#540)."""
    model_dir = app_dir / "model"
    if not model_dir.is_dir() or model_dir.is_symlink():
        return
    unguarded_aff: list[str] = []
    for pyf in sorted(model_dir.rglob("*.py")):
        if "__pycache__" in pyf.parts or _has_symlink_between(pyf, model_dir):
            continue
        try:
            src = pyf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "sched_getaffinity" in src and _file_has_unguarded_sched_getaffinity(src):
            unguarded_aff.append(str(pyf.relative_to(app_dir)))
    if unguarded_aff:
        msg = (
            f"cross-OS portability: {', '.join(unguarded_aff[:4])} calls Linux-only os.sched_getaffinity "
            "without hasattr()/getattr() fallback (use os.cpu_count() or 1)"
        )
        if msg not in warn:
            warn.append(msg)


def _run_cleanroom_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[int, str, str, bool, float]:
    """Run a clean-room / probe subprocess in its own session with tagged descendant cleanup on every exit path (#538)."""
    probe_tok = f"v3repro_{os.getpid()}_{time.time_ns()}_{secrets.token_hex(4)}"
    sub_env = dict(env)
    sub_env["_V3_STAGE_PROC_TOKEN"] = probe_tok
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    out_b, err_b = b"", b""
    try:
        out_b, err_b = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode if proc.returncode is not None else 1)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_pg(proc, grace_s=1.0, stage_token=probe_tok)
        try:
            out_b, err_b = proc.communicate(timeout=2.0)
        except Exception:
            out_b, err_b = b"", b""
        rc = -9
    finally:
        _terminate_pg(proc, grace_s=0.5, stage_token=probe_tok)
    elapsed = round(time.monotonic() - t0, 2)
    return (
        rc,
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
        timed_out,
        elapsed,
    )


_MAX_FROZEN_STAGE2A_BYTES = 64 * 1024 * 1024


def _resolve_authoritative_seal_audit(
    app_dir: Path,
    host_seal_audit: dict[str, Any] | None = None,
    locked_contract_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return authoritative holdout seal audit (host-supplied when available; contract-verified in standalone mode)."""
    if host_seal_audit is not None:
        return host_seal_audit if isinstance(host_seal_audit, dict) else None
    sa = _safe_read_json(app_dir / "output" / "holdout_seal_audit.json")
    if not isinstance(sa, dict):
        return None
    # Standalone verify_workspace() anti-forgery guard: only honor configured/unlocked audit if decision_contract.yaml
    # actually declares a holdout_seal block (prevents an agent in an unsealed run from forging holdout_seal_audit.json).
    if sa.get("configured") is True:
        dc_p = Path(locked_contract_path) if locked_contract_path is not None else (app_dir / "decision_contract.yaml")
        dc = _safe_read_yaml(dc_p) if dc_p.is_file() else None
        hs = dc.get("holdout_seal") if isinstance(dc, dict) else None
        if not isinstance(hs, dict) or hs.get("enabled") is False:
            return {"configured": False, "seal_status": "unconfigured_contract_mismatch"}
    return sa


def _stage_frozen_stage2a_outputs(
    app_dir: Path,
    tmp_root: Path,
    metrics: dict[str, Any],
    *,
    pre_unlock: bool = False,
    hard: list[str] | None = None,
    host_seal_audit: dict[str, Any] | None = None,
    locked_contract_path: str | Path | None = None,
) -> tuple[int, bool]:
    """Stage verified byte-frozen Stage-2a outputs read-only (`0444`) into `tmp_root / 'frozen_stage2a'`.

    Returns `(n_files_staged, integrity_verified_ok)`. Fails closed if ANY frozen Stage-2a file listed
    in the authoritative seal audit is missing, symlinked, tampered, or exceeds the size cap.
    """
    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return 0, False
    out_res = out_dir.resolve()
    dst_root = tmp_root / "frozen_stage2a"
    expected_hashes: dict[str, str] = {}
    if not pre_unlock:
        sa = _resolve_authoritative_seal_audit(app_dir, host_seal_audit, locked_contract_path)
        if not (
            isinstance(sa, dict)
            and sa.get("configured") is True
            and sa.get("seal_status") == "unlocked"
            and sa.get("frozen_integrity_ok") is True
        ):
            return 0, False
        core_map = sa.get("pre_holdout_core_hashes")
        if not isinstance(core_map, dict) or not core_map:
            return 0, False
        for hk in ("pre_holdout_core_hashes", "pre_holdout_state_hashes", "pre_unlock_predictions_sha256"):
            if isinstance(hmap := sa.get(hk), dict):
                for rel, sha in hmap.items():
                    if isinstance(rel, str) and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha.strip().lower()):
                        expected_hashes[rel] = sha.strip().lower()
    else:
        # Stage 2a pre-unlock probe: expose calibration.json + verified posterior draw files RO
        cal_p = out_dir / "calibration.json"
        if cal_p.is_file() and not cal_p.is_symlink():
            expected_hashes["calibration.json"] = ""
            cal_doc = _safe_read_json(cal_p)
            if isinstance(cal_doc, dict) and isinstance(cal_doc.get("posterior_draws_sha256"), dict):
                for rel, sha in cal_doc["posterior_draws_sha256"].items():
                    if isinstance(rel, str) and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha.strip().lower()):
                        expected_hashes[rel] = sha.strip().lower()
            else:
                for cand in sorted(out_dir.glob("posterior_draws*")):
                    if cand.is_file() and not cand.is_symlink():
                        expected_hashes[cand.relative_to(out_dir).as_posix()] = ""

    if not expected_hashes:
        return 0, False
    dst_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    total_bytes = 0
    mismatched: list[str] = []
    for rel, exp_sha in sorted(expected_hashes.items()):
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            if not pre_unlock:
                mismatched.append(f"{rel} (invalid_path)")
            continue
        src_f = out_dir / rel_p
        if not src_f.is_file() or _has_symlink_between(src_f, out_dir):
            if not pre_unlock:
                mismatched.append(f"output/{rel} (missing_or_symlink)")
            continue
        try:
            src_res = src_f.resolve()
            fsize = src_res.stat().st_size
            if out_res not in src_res.parents:
                if not pre_unlock:
                    mismatched.append(f"output/{rel} (escapes_output)")
                continue
            if (total_bytes + fsize) > _MAX_FROZEN_STAGE2A_BYTES:
                if not pre_unlock:
                    mismatched.append(f"output/{rel} (exceeds_64MiB_cap)")
                continue
            if exp_sha and _sha256(src_res) != exp_sha:
                if not pre_unlock:
                    mismatched.append(f"output/{rel} (sha256_mismatch)")
                continue
        except OSError:
            if not pre_unlock:
                mismatched.append(f"output/{rel} (unreadable)")
            continue
        if _safe_copy_no_follow(src_res, dst_root, rel_p):
            try:
                os.chmod(dst_root / rel_p, 0o444)
            except OSError:
                pass
            copied += 1
            total_bytes += fsize
        elif not pre_unlock:
            mismatched.append(f"output/{rel} (copy_failed)")

    if mismatched:
        for p in sorted(dst_root.rglob("*"), reverse=True):
            try:
                if p.is_file() or p.is_symlink():
                    os.chmod(p, 0o600)
                    p.unlink(missing_ok=True)
                elif p.is_dir():
                    p.rmdir()
            except OSError:
                pass
        try:
            dst_root.rmdir()
        except OSError:
            pass
        metrics["repro_frozen_stage2a_integrity_ok"] = False
        metrics["repro_frozen_stage2a_mismatches"] = mismatched[:8]
        if hard is not None:
            hard.append(
                f"HOLDOUT_LOOKS_MISMATCH: byte-frozen Stage-2a output(s) failed SHA-256 verification against "
                f"holdout_seal_audit.json: {', '.join(mismatched[:5])}"
            )
        return 0, False

    if copied:
        metrics["repro_frozen_stage2a_files"] = copied
        if not pre_unlock:
            metrics["repro_frozen_stage2a_integrity_ok"] = True
    return copied, bool(copied > 0 and not pre_unlock)


def _stage_cleanroom_workspace(
    app_dir: Path, tmp_root: Path, tmp_model: Path, tmp_data: Path, warn: list[str], metrics: dict[str, Any],
    *,
    hard: list[str] | None = None,
    host_seal_audit: dict[str, Any] | None = None,
    locked_contract_path: str | Path | None = None,
) -> None:
    metrics["repro_cleanroom_py_files"] = _copy_py_tree((app_dir / "model").resolve(), tmp_model)
    n_sib = _copy_frozen_model_siblings(app_dir, tmp_model)
    if n_sib:
        metrics["repro_cleanroom_frozen_siblings"] = n_sib

    src_data = (app_dir / "data_collected").resolve()
    man_src = src_data / "manifest.json"
    copied_data = 0
    sha_mismatch: list[str] = []
    if man_src.is_file() and not man_src.is_symlink():
        shutil.copy2(man_src, tmp_data / "manifest.json")
        entries, man_err = _load_manifest_entries(man_src)
        for item in (entries or []) if not man_err else []:
            if not isinstance(item, dict):
                continue
            norm = _normalize_rel_data_path(item.get("filename") or item.get("path") or item.get("file"))
            if not norm or Path(norm).suffix.lower() in _FORBIDDEN_CACHE_EXTS:
                continue
            src_f = src_data / norm
            if src_f.is_symlink() or not src_f.is_file():
                continue
            src_res = src_f.resolve()
            if src_res != src_data and src_data not in src_res.parents:
                continue
            exp_sha = str(item.get("sha256") or "").strip().lower()
            if re.fullmatch(r"[0-9a-f]{64}", exp_sha) and _sha256(src_res) != exp_sha:
                sha_mismatch.append(norm)
                continue
            dst_f = tmp_data / norm
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_res, dst_f)
            copied_data += 1
    metrics["repro_cleanroom_data_files"] = copied_data
    if sha_mismatch:
        metrics["repro_sha_mismatch_files"] = sha_mismatch
        warn.append(f"clean-room skipped {len(sha_mismatch)} manifest file(s) due to SHA-256 mismatch: {', '.join(sha_mismatch[:5])}")

    for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
        c_src = app_dir / c_name
        if c_src.is_file() and not c_src.is_symlink():
            shutil.copy2(c_src, tmp_root / c_name)
    for pkg in ("ma_lib", "v3"):
        pkg_src = app_dir / pkg
        if pkg_src.is_dir() and not pkg_src.is_symlink():
            _copy_py_tree(pkg_src, tmp_root / pkg)
    _stage_frozen_stage2a_outputs(
        app_dir, tmp_root, metrics, pre_unlock=False,
        hard=hard, host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
    )


def _build_cleanroom_env(
    app_dir: Path, tmp_root: Path, tmp_model: Path, tmp_data: Path, tmp_out: Path,
    *, extra_pythonpath: str | None = None, forbidden_roots: Sequence[str | Path] | None = None,
) -> dict[str, str]:
    forb_list = [os.path.realpath(str(app_dir.resolve()))]
    for fr in (forbidden_roots or ()):
        try:
            rp = os.path.realpath(str(Path(fr).resolve()))
            if rp and rp not in forb_list:
                forb_list.append(rp)
        except OSError:
            continue
    hook_dir = tmp_root / "_v3_cleanroom_hook"
    hook_dir.mkdir(parents=True, exist_ok=True)
    hook_code = (
        "import os, sys\n"
        f"_FORBIDDEN = {forb_list!r}\n"
        f"_TMP = os.path.realpath({str(tmp_root)!r})\n"
        "def _is_blocked(rp):\n"
        "    if rp == _TMP or rp.startswith(_TMP + os.sep):\n"
        "        return False\n"
        "    return any(rp == f or rp.startswith(f + os.sep) for f in _FORBIDDEN)\n"
        "def _v3_cleanroom_audit(ev, args):\n"
        "    if ev in ('socket.connect', 'socket.create_connection', 'urllib.Request'):\n"
        "        raise PermissionError(f'clean-room offline violation: {ev} blocked')\n"
        "    if ev in ('os.chdir', 'open') and args and isinstance(args[0], (str, bytes)):\n"
        "        ps = os.fsdecode(args[0])\n"
        "        if ps and _is_blocked(os.path.realpath(ps)):\n"
        "            kind = 'chdir' if ev == 'os.chdir' else 'workspace'\n"
        "            raise PermissionError(f'clean-room {kind} escape blocked: {ps}')\n"
        "if not getattr(sys, '_v3_cleanroom_audit_installed', False):\n"
        "    sys._v3_cleanroom_audit_installed = True\n"
        "    sys.addaudithook(_v3_cleanroom_audit)\n"
        "try:\n"
        "    import importlib.util as _iu\n"
        "    _py_roots = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix) if p}\n"
        "    for _sp in list(sys.path):\n"
        "        if not _sp:\n"
        "            continue\n"
        "        _cand = os.path.realpath(os.path.join(_sp, 'sitecustomize.py'))\n"
        "        if not os.path.isfile(_cand) or _cand == _TMP or _cand.startswith(_TMP + os.sep) or _is_blocked(_cand):\n"
        "            continue\n"
        "        if not any(_cand.startswith(r + os.sep) for r in _py_roots):\n"
        "            continue\n"
        "        _spec = _iu.spec_from_file_location('_v3_host_sitecustomize', _cand)\n"
        "        if _spec is not None and _spec.loader is not None:\n"
        "            _mod = _iu.module_from_spec(_spec)\n"
        "            _spec.loader.exec_module(_mod)\n"
        "        break\n"
        "except Exception:\n"
        "    pass\n"
    )
    (hook_dir / "sitecustomize.py").write_text(hook_code, encoding="utf-8")
    pp_parts = [str(hook_dir), str(tmp_root), str(tmp_model)] + ([extra_pythonpath] if extra_pythonpath else [])
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_root), "TMPDIR": str(tmp_root),
        "LANG": os.environ.get("LANG", "C.UTF-8"), "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        "MPLCONFIGDIR": str(tmp_root / ".mpl"),
        "V3_COMPUTE_MODE": "local", "MA_COMPUTE_BACKEND": "local",
        "V3_PARALLEL_START_METHOD": "spawn",
        "MA_ACQUIRE_CACHE": "off", "MA_ACQUIRE_CACHE_LOCKED": "1",
        "MA_ACQUIRE_CACHE_DIR": "", "MA_ACQUIRE_BLOB_ACCOUNT": "", "MA_ACQUIRE_BLOB_PREFIX": "",
        "DMB_DATA_DIR": str(tmp_data), "DMB_OUT_DIR": str(tmp_out),
        "DMB_FROZEN_STAGE2A_DIR": str(tmp_root / "frozen_stage2a"),
        "PYTHONPATH": os.pathsep.join(pp_parts),
        "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "", "PYTHONUNBUFFERED": "1",
    }


def _tree_has_symlink(root: Path) -> bool:
    """Return True if `root` itself or any descendant path is a symlink."""
    if root.is_symlink():
        return True
    if not root.is_dir():
        return False
    for p in root.rglob("*"):
        if p.is_symlink():
            return True
    return False


def _verify_cleanroom_outputs_parity(
    app_dir: Path, orig_scen: Path, tmp_out: Path, repro_scen: Path, elapsed: float,
    hard: list[str], warn: list[str], metrics: dict[str, Any],
    *,
    host_seal_audit: dict[str, Any] | None = None,
    locked_contract_path: str | Path | None = None,
) -> tuple[list[dict[str, str]], Path]:
    if _tree_has_symlink(tmp_out):
        hard.append("offline reproduce.py created symlink(s) inside DMB_OUT_DIR (clean-room outputs must be regular files)")
        return [], tmp_out / "calibration_fit.csv"
    sa_unlocked = _resolve_authoritative_seal_audit(app_dir, host_seal_audit, locked_contract_path)
    byte_frozen_unlocked = bool(
        isinstance(sa_unlocked, dict)
        and sa_unlocked.get("configured") is True
        and sa_unlocked.get("seal_status") == "unlocked"
        and sa_unlocked.get("frozen_integrity_ok") is True
        and metrics.get("repro_frozen_stage2a_integrity_ok") is True
    )
    req_regen_names = (
        ("sensitivity.json", "answer.json")
        if byte_frozen_unlocked
        else ("calibration.json", "calibration_fit.csv", "sensitivity.json", "answer.json", "pivotal_target_checks.json")
    )
    regen_missing = [
        nm for nm in req_regen_names
        if (app_dir / "output" / nm).is_file() and (app_dir / "output" / nm).stat().st_size > 0
        and (not (tmp_out / nm).is_file() or (tmp_out / nm).stat().st_size == 0)
    ]
    metrics["repro_missing_artifacts"] = regen_missing
    if regen_missing:
        hard.append(f"offline reproduce.py into an empty DMB_OUT_DIR failed to regenerate shipped artifact(s): {', '.join(regen_missing)}")

    shipped_piv, regen_piv = app_dir / "output" / "pivotal_target_checks.json", tmp_out / "pivotal_target_checks.json"
    if shipped_piv.is_file() and regen_piv.is_file():
        try:
            sp_rows = _extract_pivotal_rows(json.loads(shipped_piv.read_text(encoding="utf-8")))
            rp_rows = _extract_pivotal_rows(json.loads(regen_piv.read_text(encoding="utf-8")))
            mism: list[str] = []
            for tid, srow in sp_rows.items():
                rrow = rp_rows.get(tid)
                if rrow is None:
                    mism.append(tid)
                    continue
                for fld, keys in (("point", ("modeled_point", "modeled")), ("ci_low", ("ci_low", "modeled_low")), ("ci_high", ("ci_high", "modeled_high"))):
                    sv = next((_to_float(srow[k]) for k in keys if srow.get(k) is not None), None)
                    rv = next((_to_float(rrow[k]) for k in keys if rrow.get(k) is not None), None)
                    if sv is None or not math.isfinite(sv):
                        continue
                    if rv is None or not math.isfinite(rv) or abs(rv - sv) > max(1e-4, 0.02 * abs(sv)):
                        mism.append(f"{tid}.{fld}")
                        break
            if mism:
                hard.append(f"offline reproduce.py regenerated pivotal_target_checks.json values mismatching shipped file for: {mism[:5]}")
        except Exception as exc:
            hard.append(f"offline reproduce.py regenerated invalid pivotal_target_checks.json: {exc}")

    shipped_cal_csv, regen_cal_csv = app_dir / "output" / "calibration_fit.csv", tmp_out / "calibration_fit.csv"
    ship_cal_rows = _load_csv_rows(shipped_cal_csv) if shipped_cal_csv.is_file() and not shipped_cal_csv.is_symlink() else []
    regen_cal_rows = _load_csv_rows(regen_cal_csv) if regen_cal_csv.is_file() and not regen_cal_csv.is_symlink() else []

    def _fit_rows_map(
        rows: list[dict[str, str]], *, predicate: Any, default_split: str = "",
    ) -> dict[str, tuple[float, float | None, float | None]]:
        out_m: dict[str, tuple[float, float | None, float | None]] = {}
        for r in rows:
            sp = str(r.get("split") or default_split).strip().lower()
            if not predicate(sp):
                continue
            mv = _finite_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
            if mv is None:
                continue
            lo_v = hi_v = None
            for lc, hc in (("ci_low", "ci_high"), ("modeled_low", "modeled_high"), ("ci_lo", "ci_hi"), ("lower", "upper"), ("q025", "q975")):
                lv, hv = _finite_float(r.get(lc)), _finite_float(r.get(hc))
                if lv is not None and hv is not None:
                    lo_v, hi_v = lv, hv
                    break
            k = f"{r.get('metric', '')}|{r.get('stratum', '')}|{r.get('period', '')}"
            out_m[k] = (mv, lo_v, hi_v)
        return out_m

    def _compare_fit_maps(
        ship_m: dict[str, tuple[float, float | None, float | None]],
        regen_m: dict[str, tuple[float, float | None, float | None]],
        label: str,
    ) -> list[str]:
        mism_list: list[str] = []
        for ck, (smv, slo, shi) in ship_m.items():
            rrec = regen_m.get(ck)
            if rrec is None:
                mism_list.append(f"{ck}: missing in regenerated {label}")
                continue
            rmv, rlo, rhi = rrec
            if abs(rmv - smv) > max(1e-4, 0.05 * max(abs(smv), abs(rmv), 1.0)):
                mism_list.append(f"{ck}.modeled: shipped={smv:.4g} vs regen={rmv:.4g}")
            elif (slo is None) != (rlo is None) or (shi is None) != (rhi is None):
                mism_list.append(f"{ck}.ci: shipped/regen CI presence mismatch")
            elif slo is not None and rlo is not None and shi is not None and rhi is not None:
                if (
                    abs(rlo - slo) > max(1e-4, 0.05 * max(abs(slo), abs(rlo), abs(smv), 1.0))
                    or abs(rhi - shi) > max(1e-4, 0.05 * max(abs(shi), abs(rhi), abs(smv), 1.0))
                ):
                    mism_list.append(f"{ck}.ci: shipped=[{slo:.4g},{shi:.4g}] vs regen=[{rlo:.4g},{rhi:.4g}]")
        return mism_list

    if shipped_cal_csv.is_file() and regen_cal_csv.is_file():
        n_ship, n_regen = len(ship_cal_rows), len(regen_cal_rows)
        metrics["repro_cal_fit_rows"] = f"{n_regen}/{n_ship}"
        if n_ship >= 5 and n_regen < int(0.90 * n_ship):
            hard.append(f"offline reproduce.py regenerated only {n_regen}/{n_ship} rows of calibration_fit.csv in an empty DMB_OUT_DIR")

        # Verify clean-room regenerated train rows match shipped modeled values & CI bounds (prevents widening/rewriting in reproduce.py)
        _is_train_sp = lambda sp: sp in ("train", "fit", "calibration", "in_sample")
        ship_tr_map = _fit_rows_map(ship_cal_rows, predicate=_is_train_sp)
        regen_tr_map = _fit_rows_map(regen_cal_rows, predicate=_is_train_sp)
        cal_val_mism = _compare_fit_maps(ship_tr_map, regen_tr_map, "calibration_fit.csv")
        if cal_val_mism:
            hard.append(
                f"offline reproduce.py regenerated calibration_fit.csv train rows mismatching shipped values/intervals "
                f"({len(cal_val_mism)}/{len(ship_tr_map)}): {'; '.join(cal_val_mism[:3])}"
            )

    # Verify clean-room holdout fit parity (supports both separate output/holdout_fit.csv and combined calibration_fit.csv)
    shipped_ho_csv, regen_ho_csv = app_dir / "output" / "holdout_fit.csv", tmp_out / "holdout_fit.csv"
    ship_ho_file_rows = _load_csv_rows(shipped_ho_csv) if shipped_ho_csv.is_file() and not shipped_ho_csv.is_symlink() else []
    regen_ho_file_rows = _load_csv_rows(regen_ho_csv) if regen_ho_csv.is_file() and not regen_ho_csv.is_symlink() else []
    ship_ho_map = {
        **_fit_rows_map(ship_cal_rows, predicate=_is_holdout_fit_split),
        **_fit_rows_map(ship_ho_file_rows, predicate=_is_holdout_fit_split, default_split="holdout"),
    }
    if ship_ho_map:
        regen_ho_map = {
            **_fit_rows_map(regen_cal_rows, predicate=_is_holdout_fit_split),
            **_fit_rows_map(regen_ho_file_rows, predicate=_is_holdout_fit_split, default_split="holdout"),
        }
        metrics["repro_holdout_fit_rows"] = f"{len(regen_ho_map)}/{len(ship_ho_map)}"
        if len(ship_ho_map) >= 2 and len(regen_ho_map) < int(0.90 * len(ship_ho_map)):
            hard.append(
                f"offline reproduce.py regenerated only {len(regen_ho_map)}/{len(ship_ho_map)} holdout fit rows "
                "in an empty DMB_OUT_DIR (expected matching rows in holdout_fit.csv or calibration_fit.csv)"
            )
        else:
            ho_val_mism = _compare_fit_maps(ship_ho_map, regen_ho_map, "holdout_fit.csv")
            if ho_val_mism:
                hard.append(
                    f"offline reproduce.py regenerated holdout fit rows mismatching shipped values/intervals "
                    f"({len(ho_val_mism)}/{len(ship_ho_map)}): {'; '.join(ho_val_mism[:3])}"
                )

    orig_rows, repro_rows = _load_csv_rows(orig_scen), _load_csv_rows(repro_scen)
    if not orig_rows or not repro_rows:
        hard.append(f"scenarios.csv empty (orig={len(orig_rows)}, repro={len(repro_rows)})")
        return [], regen_cal_csv

    key_cols = [c for c in orig_rows[0].keys() if c and c.strip().lower() not in _SCEN_VALUE_COLS] or list(orig_rows[0].keys())[:3]

    def _row_key(r: dict[str, str]) -> tuple[str, ...]:
        return tuple(str(r.get(c, "")).strip() for c in key_cols)

    def _row_vals(r: dict[str, str]) -> tuple[float | None, float | None, float | None]:
        pt = next((_to_float(r[c]) for c in ("point", "value", "median", "mean") if c in r and _to_float(r[c]) is not None), None)
        lo = _to_float(r.get("ci_low") if "ci_low" in r else r.get("lower"))
        hi = _to_float(r.get("ci_high") if "ci_high" in r else r.get("upper"))
        return pt, lo, hi

    orig_map: dict[tuple[str, ...], tuple[float | None, float | None, float | None]] = {}
    dup_orig = 0
    for r in orig_rows:
        k = _row_key(r)
        dup_orig += int(k in orig_map)
        orig_map[k] = _row_vals(r)
    repro_map = {_row_key(r): _row_vals(r) for r in repro_rows}
    if dup_orig > 0:
        warn.append(f"scenarios.csv has {dup_orig} duplicate dimension key(s) across {key_cols}")

    matched = 0
    mismatches: list[str] = []
    prog_cost_mismatches: list[str] = []
    _prog_cost_re = re.compile(r"(?:intervention|program|programme|delivery|procurement|commodity|vaccine|screening|prophylaxis)_costs?", re.I)
    for k, (v0, lo0, hi0) in orig_map.items():
        if v0 is None:
            continue
        is_prog_cost = any(_prog_cost_re.search(str(part)) for part in k)
        if k not in repro_map or repro_map[k][0] is None:
            mismatches.append(f"missing key {k}")
            if is_prog_cost:
                prog_cost_mismatches.append(f"missing key {k}")
            continue
        v1, lo1, hi1 = repro_map[k]
        assert v1 is not None
        matched += 1
        if not (math.isfinite(v0) and math.isfinite(v1)):
            msg_nf = f"{k}(point): non-finite orig={v0!r} vs repro={v1!r}"
            mismatches.append(msg_nf)
            if is_prog_cost:
                prog_cost_mismatches.append(msg_nf)
            continue
        if abs(v0 - v1) > max(1e-6, 0.05 * max(abs(v0), abs(v1), 1e-9)):
            msg_pt = f"{k}(point): orig={v0:.6g} vs repro={v1:.6g}"
            mismatches.append(msg_pt)
            if is_prog_cost:
                prog_cost_mismatches.append(msg_pt)
            continue
        for lbl, b0, b1 in (("ci_low", lo0, lo1), ("ci_high", hi0, hi1)):
            if b0 is not None and b1 is not None:
                if not (math.isfinite(b0) and math.isfinite(b1)):
                    mismatches.append(f"{k}({lbl}): non-finite orig={b0!r} vs repro={b1!r}")
                    break
                if abs(b0 - b1) > max(1e-5, 0.08 * max(abs(b0), abs(b1), 1e-9)):
                    mismatches.append(f"{k}({lbl}): orig={b0:.6g} vs repro={b1:.6g}")
                    break
    extra_keys = [k for k in repro_map if k not in orig_map]
    if extra_keys:
        mismatches.append(f"{len(extra_keys)} unexpected extra key(s) in reproduced scenarios.csv")
    metrics["repro_matched_rows"] = matched
    metrics["repro_mismatches"] = len(mismatches)
    if matched == 0:
        hard.append("offline reproduce.py produced 0 matched numeric scenario rows")
    elif prog_cost_mismatches:
        hard.append(f"offline reproduce.py diverged on audited program-cost scenario row(s): {'; '.join(prog_cost_mismatches[:4])}")
    elif mismatches and (len(mismatches) / max(matched, 1)) > 0.02:
        hard.append(f"offline reproduce.py diverged on {len(mismatches)}/{matched} scenario rows: {'; '.join(mismatches[:4])}")
    elif elapsed > 180:
        warn.append(f"offline reproduce.py took {elapsed}s (>180s target budget); optimize for headroom")
    return repro_rows, regen_cal_csv


def _file_defines_coupling_probe(py_path: Path) -> bool:
    if not py_path.is_file() or py_path.is_symlink():
        return False
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"))
        return any(isinstance(n, ast.FunctionDef) and n.name == "v3_coupling_probe" for n in tree.body)
    except Exception:
        return False


def _resolve_frozen_and_unfrozen_py(app_dir: Path) -> tuple[list[str], list[str], bool]:
    """Resolve `(frozen_py, unfrozen_py, authoritative_seal)` relative to `app_dir/model`."""
    model_dir = app_dir / "model"
    if not model_dir.is_dir() or model_dir.is_symlink():
        return [], [], False
    from v3.holdout_seal import select_calibration_freeze_files

    cal_f, drv_f = select_calibration_freeze_files(model_dir)
    all_py = {
        p.relative_to(model_dir).as_posix()
        for p in sorted(model_dir.rglob("*.py"))
        if "__pycache__" not in p.parts and not p.is_symlink()
    }
    seal_aud = _safe_read_json(app_dir / "output" / "holdout_seal_audit.json")
    auth_seal = (
        isinstance(seal_aud, dict)
        and seal_aud.get("configured") is True
        and isinstance(seal_aud.get("pre_holdout_freeze_digest"), str)
        and len(seal_aud["pre_holdout_freeze_digest"].strip()) >= 16
        and isinstance(seal_aud.get("pre_holdout_freeze_files"), list)
        and bool(seal_aud["pre_holdout_freeze_files"])
    )
    if auth_seal:
        # Intersect with calibration-eligible filenames so spoofed driver entries cannot empty unfrozen_py
        frozen_set = {str(x) for x in seal_aud["pre_holdout_freeze_files"] if str(x) in all_py and str(x) in cal_f}
        frozen_py = sorted(k for k in frozen_set if k.endswith(".py") and Path(k).name != "__init__.py")
        unfrozen_py = sorted(
            k for k in all_py
            if k not in frozen_set and Path(k).name != "__init__.py"
            and not k.startswith("acquisition/") and not Path(k).name.startswith("stage1_")
        )
    else:
        frozen_py = sorted(k for k in cal_f if k.endswith(".py") and Path(k).name != "__init__.py")
        unfrozen_py = sorted(
            k for k in drv_f
            if k.endswith(".py") and Path(k).name != "__init__.py"
            and not k.startswith("acquisition/") and not Path(k).name.startswith("stage1_")
        )
    return frozen_py, unfrozen_py, auth_seal


def _discover_coupling_probe_file(
    app_dir: Path, tmp_model: Path, hard: list[str], *, warn: list[str] | None = None,
) -> Path | None:
    """Prefer frozen Stage-2a modules defining v3_coupling_probe(); reject unfrozen probe shadowing."""
    frozen_py, unfrozen_py, _ = _resolve_frozen_and_unfrozen_py(app_dir)
    frozen_set = set(frozen_py)

    frozen_probes: list[str] = []
    # Prefer engine.py first among frozen modules
    ordered_frozen = (["engine.py"] if "engine.py" in frozen_set else []) + [k for k in frozen_py if k != "engine.py"]
    for rel in ordered_frozen:
        if _file_defines_coupling_probe(tmp_model / rel):
            frozen_probes.append(rel)

    unfrozen_probes: list[str] = []
    for cand in ("engine_probe.py", "reproduce.py"):
        if cand in unfrozen_py and _file_defines_coupling_probe(tmp_model / cand):
            unfrozen_probes.append(cand)
    for rel in unfrozen_py:
        if rel not in unfrozen_probes and (rel.endswith("_probe.py") or rel in ("probe.py", "coupling_probe.py")) and _file_defines_coupling_probe(tmp_model / rel):
            unfrozen_probes.append(rel)

    if frozen_probes:
        chosen = frozen_probes[0]
        shadowers = [u for u in unfrozen_probes if u.endswith("_probe.py") or u in ("probe.py", "coupling_probe.py")]
        if shadowers:
            hard.append(
                f"POST_FREEZE_BOLTON: unfrozen probe driver(s) ({', '.join(shadowers[:3])}) shadow "
                f"frozen Stage-2a v3_coupling_probe() in '{chosen}'"
            )
        if warn is not None and "reproduce.py" in unfrozen_probes:
            warn.append(
                f"duplicate v3_coupling_probe() detected: frozen Stage-2a 'model/{chosen}' took precedence over "
                "unfrozen 'model/reproduce.py' (keep one canonical probe in the frozen engine and load frozen sibling JSON/YAML configs fail-closed)"
            )
        return tmp_model / chosen

    for cand_name in ("engine_probe.py", "engine.py", "policy.py", "reproduce.py"):
        cp = tmp_model / cand_name
        if _file_defines_coupling_probe(cp):
            return cp
    return None


def _audit_probe_lever_knobs(
    pobj: dict[str, Any],
    app_dir: Path,
    locked_contract_path: str | Path | None,
    hard: list[str],
    metrics: dict[str, Any],
    *,
    label: str = "host-run v3_coupling_probe()",
) -> None:
    from v3._verifier.policy import _norm_audit_lever_key, _parse_strict_bool_flag
    from v3.snapshots import extract_contract_policy_levers

    lkn = pobj.get("lever_knobs_in_frozen_engine")
    if lkn is None:
        return
    if not isinstance(lkn, dict):
        hard.append(f"POST_FREEZE_BOLTON: {label} returned malformed non-dict lever_knobs_in_frozen_engine ({type(lkn).__name__})")
        return
    parsed_knobs: dict[str, bool | None] = {}
    missing_or_false: list[str] = []
    for k, v in lkn.items():
        bval, bok = _parse_strict_bool_flag(v)
        parsed_knobs[str(k)] = bval if bok else None
        if not bok or bval is not True:
            missing_or_false.append(f"{k}={v!r}")
    metrics["host_coupling_lever_knobs"] = parsed_knobs
    if missing_or_false:
        hard.append(
            f"POST_FREEZE_BOLTON: {label} reports in_frozen_engine!=True for lever(s): {', '.join(missing_or_false[:6])}"
        )
    dc_p = Path(locked_contract_path) if locked_contract_path is not None else (app_dir / "decision_contract.yaml")
    contract_levers = extract_contract_policy_levers(app_dir, contract_path=dc_p)
    if contract_levers:
        knob_norms = {_norm_audit_lever_key(k) for k, v in parsed_knobs.items() if v is True}
        uncovered = [lv for lv in contract_levers if _norm_audit_lever_key(lv) not in knob_norms]
        if uncovered:
            hard.append(
                f"POST_FREEZE_BOLTON: {label} lever_knobs_in_frozen_engine omits/fails declared active contract lever(s): "
                f"{', '.join(uncovered[:6])}"
            )


def _finite_float(val: Any) -> float | None:
    fv = _to_float(val)
    return float(fv) if (fv is not None and math.isfinite(fv)) else None


def _validate_probe_common(
    pobj: Any,
    hard: list[str],
    *,
    label: str,
    metrics: dict[str, Any] | None = None,
    warn: list[str] | None = None,
) -> tuple[bool, bool]:
    """Shared strict schema & invariance validator for v3_coupling_probe() across Stage 2a and Stage 3."""
    if not isinstance(pobj, dict) or not pobj:
        hard.append(f"COUPLING_FAIL: {label} returned empty or non-dict output (expected JSON object)")
        return False, False
    sev = pobj.get("same_engine_verified")
    if sev is not None and not isinstance(sev, bool):
        hard.append(f"COUPLING_FAIL: {label} returned non-boolean same_engine_verified={sev!r}")
    elif sev is False:
        hard.append(f"COUPLING_FAIL: {label} reported same_engine_verified=False")
    zve_ok = pobj.get("zero_ve_invariance_ok")
    if zve_ok is not None and not isinstance(zve_ok, bool):
        hard.append(f"COUPLING_FAIL: {label} returned non-boolean zero_ve_invariance_ok={zve_ok!r}")
    elif zve_ok is False:
        hard.append(f"COUPLING_FAIL: {label} reported zero_ve_invariance_ok=False (zero-efficacy/coverage arm diverged from status quo)")
    for zv_k in ("zero_ve_max_rel_diff", "zero_intervention_max_rel_diff"):
        if pobj.get(zv_k) is not None:
            zv_f = _finite_float(pobj.get(zv_k))
            if zv_f is None:
                hard.append(f"COUPLING_FAIL: {label} reported invalid/non-finite {zv_k}={pobj.get(zv_k)!r} (must be finite >= 0)")
            elif zv_f < 0.0:
                hard.append(f"COUPLING_FAIL: {label} reported invalid/negative {zv_k}={pobj.get(zv_k)!r} (must be finite >= 0)")
            elif zv_f > 1e-4:
                hard.append(f"COUPLING_FAIL: {label} failed zero-efficacy invariance: {zv_k}={zv_f:.4g} (>1e-4)")
    if pobj.get("historical_intervention_present") is True and pobj.get("expected_effect_within_window", True) is not False:
        if pobj.get("counterfactual_direction_ok") is False:
            hard.append(f"COUPLING_FAIL: {label} failed counterfactual_direction_ok (check baseline anchoring)")
        if pobj.get("max_rel_diff_zero_vs_observed") is not None:
            zdiff = _finite_float(pobj.get("max_rel_diff_zero_vs_observed"))
            if zdiff is None or zdiff < 0.0:
                hard.append(f"COUPLING_FAIL: {label} reported non-finite/negative max_rel_diff_zero_vs_observed={pobj.get('max_rel_diff_zero_vs_observed')!r}")
            elif zdiff < 0.01 and warn is not None:
                warn.append(f"{label} reported small historical intervention contrast max_rel_diff_zero_vs_observed={zdiff:.4g} (<0.01; verify in Stage 4a math critic)")

    # Issue #526: Unbilled-stock "free-rider" protection invariance (top-level, per-lever, and host-executed zero-uptake check)
    usp_summary: dict[str, Any] = {}
    hzup = pobj.get("_host_zero_uptake_probe")
    if isinstance(hzup, dict):
        mrd = _finite_float(hzup.get("max_rel_diff"))
        usp_summary["host_zero_uptake_probe"] = hzup
        if mrd is None or mrd < 0.0:
            hard.append(f"TREATED_BILLED_MISMATCH: {label} host zero-uptake invariance probe returned non-finite diff={hzup.get('max_rel_diff')!r}")
        elif mrd > 1e-4:
            hard.append(
                f"TREATED_BILLED_MISMATCH: {label} failed host zero-uptake free-rider invariance "
                f"({hzup.get('eff_param')}=0.5 vs 0.0 at {hzup.get('uptake_param')}=0.0 gave max_rel_diff={mrd:.4g} > 1e-4; "
                f"pre-existing unbilled compartment stock received free protection)"
            )
    unbilled_aff = pobj.get("unbilled_stock_affected")
    if unbilled_aff is not None:
        usp_summary["unbilled_stock_affected"] = unbilled_aff
        if not isinstance(unbilled_aff, bool):
            hard.append(f"TREATED_BILLED_MISMATCH: {label} returned non-boolean unbilled_stock_affected={unbilled_aff!r}")
        elif unbilled_aff is True:
            hard.append(
                f"TREATED_BILLED_MISMATCH: {label} reported unbilled_stock_affected=True "
                "(intervention applies protective hazard modifier globally to pre-existing unbilled compartment stock instead of routing enrollees into a billed protected compartment)"
            )
    for zu_k in ("zero_uptake_max_rel_diff", "unbilled_stock_hazard_rel_diff", "preexisting_stock_hazard_rel_diff"):
        if pobj.get(zu_k) is not None:
            zu_f = _finite_float(pobj.get(zu_k))
            usp_summary[zu_k] = zu_f
            if zu_f is None or zu_f < 0.0:
                hard.append(f"TREATED_BILLED_MISMATCH: {label} reported invalid/non-finite {zu_k}={pobj.get(zu_k)!r} (must be finite >= 0)")
            elif zu_f > 1e-4:
                hard.append(
                    f"TREATED_BILLED_MISMATCH: {label} failed unbilled-stock free-rider invariance: "
                    f"{zu_k}={zu_f:.4g} (>1e-4; pre-existing unbilled stock affected)"
                )
    for map_k in ("unbilled_stock_probe", "stock_attribution_probe", "free_rider_probe"):
        raw_m = pobj.get(map_k)
        if raw_m is None:
            continue
        if not isinstance(raw_m, dict) or not raw_m:
            hard.append(f"TREATED_BILLED_MISMATCH: {label} '{map_k}' must be a non-empty dict mapping lever_id -> probe dict")
            continue
        per_lv_sum: dict[str, Any] = {}
        for lid, lrec in raw_m.items():
            if not isinstance(lrec, dict):
                hard.append(f"TREATED_BILLED_MISMATCH: {label} {map_k}[{lid!r}] must be a dict")
                continue
            l_usa = lrec.get("unbilled_stock_affected")
            if l_usa is not None:
                if not isinstance(l_usa, bool):
                    hard.append(f"TREATED_BILLED_MISMATCH: {label} {map_k}[{lid!r}] returned non-boolean unbilled_stock_affected={l_usa!r}")
                elif l_usa is True:
                    hard.append(
                        f"TREATED_BILLED_MISMATCH: {label} lever '{lid}' reported unbilled_stock_affected=True "
                        "(pre-existing unbilled stock received protection without billed compartment routing)"
                    )
            l_pcr = lrec.get("protected_compartment_routed")
            l_sm = lrec.get("stock_modifying")
            l_lt = str(lrec.get("lever_type") or lrec.get("mechanism") or "").strip().lower()
            is_stock_lv = (l_sm is True) or (l_lt in ("prophylactic", "prophylaxis", "vaccine", "vaccination", "stock_modifying", "immunization"))
            if l_pcr is not None:
                if not isinstance(l_pcr, bool):
                    hard.append(f"TREATED_BILLED_MISMATCH: {label} {map_k}[{lid!r}] returned non-boolean protected_compartment_routed={l_pcr!r}")
                elif l_pcr is False and is_stock_lv:
                    hard.append(
                        f"TREATED_BILLED_MISMATCH: {label} lever '{lid}' reported protected_compartment_routed=False "
                        "(stock-modifying lever multiplies pooled compartment directly instead of routing enrollees)"
                    )
            for zu_k in ("zero_uptake_max_rel_diff", "unbilled_stock_hazard_rel_diff", "preexisting_stock_hazard_rel_diff"):
                if lrec.get(zu_k) is not None:
                    zu_f = _finite_float(lrec.get(zu_k))
                    if zu_f is None or zu_f < 0.0:
                        hard.append(f"TREATED_BILLED_MISMATCH: {label} lever '{lid}' reported invalid {zu_k}={lrec.get(zu_k)!r}")
                    elif zu_f > 1e-4:
                        hard.append(
                            f"TREATED_BILLED_MISMATCH: {label} lever '{lid}' failed unbilled-stock invariance: "
                            f"{zu_k}={zu_f:.4g} (>1e-4; pre-existing unbilled stock affected)"
                        )
            per_lv_sum[str(lid)] = {
                k: lrec.get(k)
                for k in ("unbilled_stock_affected", "protected_compartment_routed", "zero_uptake_max_rel_diff", "unbilled_stock_hazard_rel_diff", "preexisting_stock_hazard_rel_diff")
                if k in lrec
            }
        usp_summary[map_k] = per_lv_sum
    if metrics is not None and usp_summary:
        metrics["host_unbilled_stock_probe"] = usp_summary

    # Issue #561 #2: Enforce numerical compartment positivity (`min_state >= -1e-9`) across policy-arm probes
    min_state_vals: list[tuple[str, float]] = []
    min_state_bad: list[str] = []
    for ms_k in ("min_state", "policy_min_state", "min_compartment_state", "min_state_by_scenario", "policy_min_state_by_arm"):
        if ms_k not in pobj or pobj.get(ms_k) is None:
            continue
        raw_ms = pobj.get(ms_k)
        if isinstance(raw_ms, dict):
            for sk, sv in raw_ms.items():
                inner = sv.get("min_state") if isinstance(sv, dict) and "min_state" in sv else sv
                fv = _finite_float(inner)
                if fv is None:
                    min_state_bad.append(f"{ms_k}[{sk}]={inner!r} (non-finite)")
                else:
                    min_state_vals.append((f"{ms_k}[{sk}]", fv))
                    if fv < -1e-9:
                        min_state_bad.append(f"{ms_k}[{sk}]={fv:.6g}")
        else:
            fv = _finite_float(raw_ms)
            if fv is None:
                min_state_bad.append(f"{ms_k}={raw_ms!r} (non-finite)")
            else:
                min_state_vals.append((ms_k, fv))
                if fv < -1e-9:
                    min_state_bad.append(f"{ms_k}={fv:.6g}")
    if min_state_vals:
        worst_ms = min(v for _, v in min_state_vals)
        if metrics is not None:
            prev_ms = _finite_float(metrics.get("host_coupling_min_state"))
            metrics["host_coupling_min_state"] = min(worst_ms, prev_ms) if prev_ms is not None else worst_ms
    if min_state_bad:
        hard.append(
            f"SOLVER_NON_CONSERVATION: {label} reported negative/non-finite compartment state (< -1e-9): "
            f"{'; '.join(min_state_bad[:4])}"
        )

    sq_train = pobj.get("status_quo_train_modeled")
    sq_scen = pobj.get("status_quo_scenarios")
    has_train = False
    has_scen = False
    if sq_train is not None:
        if not isinstance(sq_train, dict) or not sq_train:
            hard.append(f"COUPLING_FAIL: {label} 'status_quo_train_modeled' must be a non-empty dict mapping '<metric>|<stratum>|<period>' -> finite float (got {type(sq_train).__name__})")
        else:
            bad_vals = [str(k) for k, v in sq_train.items() if _finite_float(v) is None]
            if bad_vals:
                hard.append(f"COUPLING_FAIL: {label} 'status_quo_train_modeled' has non-finite/non-numeric value(s) at {', '.join(bad_vals[:4])}")
            else:
                has_train = True
    if sq_scen is not None:
        if not isinstance(sq_scen, dict) or not sq_scen:
            hard.append(f"COUPLING_FAIL: {label} 'status_quo_scenarios' must be a non-empty dict mapping '<scenario>|<metric>' -> finite float (got {type(sq_scen).__name__})")
        else:
            bad_svals = [str(k) for k, v in sq_scen.items() if _finite_float(v) is None]
            if bad_svals:
                hard.append(f"COUPLING_FAIL: {label} 'status_quo_scenarios' has non-finite/non-numeric value(s) at {', '.join(bad_svals[:4])}")
            else:
                has_scen = True
    if sev is True and not has_train and not has_scen:
        hard.append(
            f"COUPLING_FAIL: {label} returned same_engine_verified=True without verifiable "
            "status_quo_train_modeled or status_quo_scenarios finite numeric dict outputs (literal stub probe rejected)"
        )
    return has_train, has_scen


def _build_probe_runner_code(probe_file: Path, tmp_data: Path, mod_name: str) -> str:
    """Build clean-room subprocess script running v3_coupling_probe() plus safe automatic zero-uptake free-rider check."""
    return (
        "import importlib.util, inspect, json, math, random, signal\n"
        "import sitecustomize  # noqa: F401\n"
        f"spec = importlib.util.spec_from_file_location({mod_name!r}, {str(probe_file)!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        f"res = mod.v3_coupling_probe({str(tmp_data)!r})\n"
        "if isinstance(res, dict):\n"
        "    res = dict(res)\n"
        "    res.pop('_host_zero_uptake_probe', None)\n"
        "_SKIP_EXACT = {'params', 'parameters', 'config', 'inputs', 'meta', 'metadata', 'args', 'kwargs', 'settings', 'knobs', 'diagnostics', 'timing'}\n"
        "_SKIP_SUB = ('elapsed', 'runtime', 'timestamp', 'wall_s', 'duration', 'seconds', 'seed')\n"
        "def _flat_nums(obj, pfx='', depth=0, skip_keys=(), out=None):\n"
        "    if out is None: out = {}\n"
        "    if depth > 5 or len(out) >= 2000 or isinstance(obj, bool) or obj is None:\n"
        "        return out\n"
        "    if isinstance(obj, (int, float)):\n"
        "        fv = float(obj)\n"
        "        if math.isfinite(fv):\n"
        "            out[pfx or 'v'] = fv\n"
        "        return out\n"
        "    if hasattr(obj, 'tolist') and callable(obj.tolist):\n"
        "        try:\n"
        "            return _flat_nums(obj.tolist(), pfx, depth + 1, skip_keys, out)\n"
        "        except Exception:\n"
        "            return out\n"
        "    if isinstance(obj, dict):\n"
        "        for k, v in obj.items():\n"
        "            kl = str(k).strip().lower()\n"
        "            if kl in _SKIP_EXACT or kl in skip_keys or any(s in kl for s in _SKIP_SUB):\n"
        "                continue\n"
        "            _flat_nums(v, f'{pfx}.{k}' if pfx else str(k), depth + 1, skip_keys, out)\n"
        "            if len(out) >= 2000: break\n"
        "    elif isinstance(obj, (list, tuple)):\n"
        "        for i, v in enumerate(obj[:500]):\n"
        "            _flat_nums(v, f'{pfx}[{i}]', depth + 1, skip_keys, out)\n"
        "            if len(out) >= 2000: break\n"
        "    return out\n"
        "def _reseed():\n"
        "    random.seed(0)\n"
        "    try:\n"
        "        import numpy as _np\n"
        "        _np.random.seed(0)\n"
        "    except Exception:\n"
        "        pass\n"
        "if isinstance(res, dict) and callable(getattr(mod, 'simulate', None)):\n"
        "    _old_alrm = None\n"
        "    try:\n"
        "        sig = inspect.signature(mod.simulate)\n"
        "        pnames = list(sig.parameters.keys())\n"
        "        eff_k = next((k for k in pnames if k.lower() in ('ve', 'efficacy', 'prophylaxis_efficacy', 'vaccine_efficacy', 'lever_efficacy', 'prot_efficacy', 'eff')), None)\n"
        "        up_k = next((k for k in pnames if k.lower() in ('uptake', 'coverage', 'enrollment', 'enroll_rate', 'prophylaxis_uptake', 'lever_uptake', 'uptake_rate')), None)\n"
        "        seed_k = next((k for k in pnames if k.lower() in ('seed', 'random_state', 'rng_seed')), None)\n"
        "        other_cov_nz = any(\n"
        "            k not in (eff_k, up_k) and isinstance(p.default, (int, float)) and not isinstance(p.default, bool) and float(p.default) != 0.0\n"
        "            and any(t in k.lower() for t in ('coverage', 'uptake', 'enroll', 'vacc', 'proph', 'hist'))\n"
        "            for k, p in sig.parameters.items()\n"
        "        )\n"
        "        if eff_k and up_k and not other_cov_nz:\n"
        "            req_other = [k for k, p in sig.parameters.items() if k not in (eff_k, up_k) and p.default is inspect._empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]\n"
        "            base_kw = {}\n"
        "            if len(req_other) == 1 and req_other[0].lower() in ('data_dir', 'data_path'):\n"
        f"                base_kw[req_other[0]] = {str(tmp_data)!r}\n"
        "                req_other = []\n"
        "            if seed_k:\n"
        "                base_kw[seed_k] = 0\n"
        "            if not req_other:\n"
        "                def _alrm_h(_s, _f): raise TimeoutError('auto_probe_timeout')\n"
        "                if hasattr(signal, 'SIGALRM'):\n"
        "                    _old_alrm = signal.signal(signal.SIGALRM, _alrm_h)\n"
        "                    signal.alarm(15)\n"
        "                sk = (eff_k.lower(), up_k.lower())\n"
        "                kw0 = dict(base_kw); kw0[up_k] = 0.0; kw0[eff_k] = 0.0\n"
        "                kw1 = dict(base_kw); kw1[up_k] = 0.0; kw1[eff_k] = 0.5\n"
        "                _reseed(); o0a = _flat_nums(mod.simulate(**kw0), skip_keys=sk)\n"
        "                _reseed(); o0b = _flat_nums(mod.simulate(**kw0), skip_keys=sk)\n"
        "                common_aa = sorted(set(o0a) & set(o0b))\n"
        "                aa_diff = max((abs(o0b[k] - o0a[k]) / max(abs(o0a[k]), abs(o0b[k]), 1e-9) for k in common_aa), default=1.0)\n"
        "                if common_aa and aa_diff <= 1e-4:\n"
        "                    _reseed(); o1 = _flat_nums(mod.simulate(**kw1), skip_keys=sk)\n"
        "                    common_k = sorted(set(o0a) & set(o1))\n"
        "                    if common_k:\n"
        "                        mrd = max(abs(o1[k] - o0a[k]) / max(abs(o0a[k]), abs(o1[k]), 1e-9) for k in common_k)\n"
        "                        res['_host_zero_uptake_probe'] = {'max_rel_diff': float(mrd), 'eff_param': eff_k, 'uptake_param': up_k, 'n_compared': len(common_k)}\n"
        "    except Exception:\n"
        "        pass\n"
        "    finally:\n"
        "        if hasattr(signal, 'SIGALRM'):\n"
        "            signal.alarm(0)\n"
        "            if _old_alrm is not None: signal.signal(signal.SIGALRM, _old_alrm)\n"
        "print('__V3_PROBE_JSON__' + json.dumps(res, allow_nan=False))\n"
    )


def _run_cleanroom_coupling_probe(
    app_dir: Path, tmp_root: Path, tmp_model: Path, tmp_data: Path, env: dict[str, str],
    repro_rows: list[dict[str, str]], regen_cal_csv: Path, timeout_s: int,
    hard: list[str], warn: list[str], metrics: dict[str, Any],
    *,
    locked_contract_path: str | Path | None = None,
    probe_file: Path | None = None,
    precomputed_probe: tuple[int, str, str, bool] | None = None,
) -> tuple[int, str, str, bool] | None:
    if probe_file is None:
        probe_file = _discover_coupling_probe_file(app_dir, tmp_model, hard, warn=warn)
    if probe_file is None:
        return None
    metrics["host_coupling_probe_file"] = probe_file.relative_to(tmp_model).as_posix()

    probe_runner = _build_probe_runner_code(probe_file, tmp_data, "_v3_probe_mod")
    raw_probe: tuple[int, str, str, bool] | None = None
    try:
        if precomputed_probe is not None:
            p_rc, p_out, p_err, p_to = precomputed_probe
        else:
            p_rc, p_out, p_err, p_to, _ = _run_cleanroom_subprocess(
                [sys.executable, "-c", probe_runner],
                cwd=tmp_root,
                env=env,
                timeout_s=min(120, max(30, int(timeout_s // 2))),
            )
        raw_probe = (int(p_rc), str(p_out or ""), str(p_err or ""), bool(p_to))
        if p_to:
            hard.append("COUPLING_FAIL: host-run v3_coupling_probe() timed out")
            return raw_probe
        if p_rc != 0:
            hard.append(f"COUPLING_FAIL: host-run v3_coupling_probe() failed (rc={p_rc}): {(p_err or p_out or '')[-400:].strip()}")
            return raw_probe
        marker = "__V3_PROBE_JSON__"
        jline = next((ln.split(marker, 1)[1] for ln in (p_out or "").splitlines() if marker in ln), "")
        pobj = json.loads(jline) if jline else None
        probe_keys = (
            "same_engine_verified", "historical_intervention_present", "max_rel_diff_zero_vs_observed",
            "counterfactual_direction_ok", "zero_ve_invariance_ok", "zero_ve_max_rel_diff", "zero_intervention_max_rel_diff",
        )
        if isinstance(pobj, dict):
            metrics["host_coupling_probe"] = {k: pobj.get(k) for k in probe_keys if k in pobj}
        has_train, has_scen = _validate_probe_common(pobj, hard, label="host-run v3_coupling_probe()", metrics=metrics, warn=warn)
        if not isinstance(pobj, dict):
            return raw_probe
        sq_train, sq_scen, int_scen = pobj.get("status_quo_train_modeled"), pobj.get("status_quo_scenarios"), pobj.get("intervention_scenarios")

        tr_chk = 0
        cal_csv_for_probe = regen_cal_csv
        if not cal_csv_for_probe.is_file() and metrics.get("repro_frozen_stage2a_integrity_ok") is True:
            frozen_cal_csv = tmp_root / "frozen_stage2a" / "calibration_fit.csv"
            if frozen_cal_csv.is_file() and not frozen_cal_csv.is_symlink():
                cal_csv_for_probe = frozen_cal_csv
        if has_train and cal_csv_for_probe.is_file():
            regen_tr: dict[str, tuple[float, float | None, float | None, str, str]] = {}
            slice_max_abs: dict[tuple[str, str], float] = {}
            for r in _load_csv_rows(cal_csv_for_probe):
                if str(r.get("split") or "").strip().lower() not in ("train", "fit", "calibration", "in_sample"):
                    continue
                mv = _finite_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
                if mv is None:
                    continue
                lo = hi = None
                for lc, hc in (("ci_low", "ci_high"), ("modeled_low", "modeled_high"), ("ci_lo", "ci_hi"), ("lower", "upper"), ("q025", "q975")):
                    lv, hv = _finite_float(r.get(lc)), _finite_float(r.get(hc))
                    if lv is not None and hv is not None:
                        lo, hi = lv, hv
                        break
                m_lbl = str(r.get("metric") or "").strip() or "_default"
                s_lbl = str(r.get("stratum") or "").strip() or "_all"
                slice_max_abs[(m_lbl, s_lbl)] = max(slice_max_abs.get((m_lbl, s_lbl), 0.0), abs(mv))
                rec = (mv, lo, hi, m_lbl, s_lbl)
                regen_tr[f"{r.get('metric', '')}|{r.get('stratum', '')}|{r.get('period', '')}"] = rec
                if r.get("row_id"):
                    regen_tr[str(r["row_id"])] = rec
            tr_mism: list[str] = []
            tr_mild_out: list[str] = []
            tr_strict_ok = 0
            tr_pi_ok = 0
            all_have_valid_pi = True
            by_slice_vals: dict[tuple[str, str], tuple[list[float], list[float], int]] = {}
            for pk, pv in sq_train.items():
                pf = _finite_float(pv)
                rec = regen_tr.get(pk)
                if pf is None or rec is None:
                    continue
                rv, lo, hi, m_lbl, s_lbl = rec
                tr_chk += 1
                s_scale = slice_max_abs.get((m_lbl, s_lbl), abs(rv))
                pi_valid = (
                    lo is not None and hi is not None
                    and hi > lo
                    and lo <= rv <= hi
                    and (hi - lo) <= max(1e-4, 25.0 * max(abs(rv), 0.25 * s_scale))
                )
                if not pi_valid:
                    all_have_valid_pi = False
                p_list, r_list, s_pi_n = by_slice_vals.get((m_lbl, s_lbl), ([], [], 0))
                p_list.append(pf)
                r_list.append(rv)
                if abs(pf - rv) <= max(1e-4, 0.15 * max(abs(pf), abs(rv))):
                    tr_strict_ok += 1
                elif pi_valid and lo <= pf <= hi:
                    tr_pi_ok += 1
                    s_pi_n += 1
                elif pi_valid and abs(pf - rv) <= 2.0 * (hi - lo):
                    # Mild tail exceedance candidate (only excused on large >=20-row stochastic tables <=5% rate)
                    tr_mild_out.append(f"{pk}: probe={pf:.4g} vs cal_fit={rv:.4g} (ci=[{lo:.4g}, {hi:.4g}])")
                    s_pi_n += 1
                else:
                    ci_tag = f" (ci=[{lo:.4g}, {hi:.4g}])" if (lo is not None and hi is not None) else ""
                    tr_mism.append(f"{pk}: probe={pf:.4g} vs cal_fit={rv:.4g}{ci_tag}")
                by_slice_vals[(m_lbl, s_lbl)] = (p_list, r_list, s_pi_n)
            # Mild 95%-PI tail exceedances are only tolerated on large (>=20-row) fully stochastic tables at <=5% rate
            max_mild_ok = max(1, int(0.05 * tr_chk)) if (tr_chk >= 20 and all_have_valid_pi) else 0
            if len(tr_mild_out) > max_mild_ok:
                tr_mism.extend(tr_mild_out)
            elif tr_mild_out:
                tr_pi_ok += len(tr_mild_out)
            metrics["host_coupling_train_checked"] = tr_chk
            metrics["host_coupling_train_strict_matched"] = tr_strict_ok
            metrics["host_coupling_train_pi_matched"] = tr_pi_ok
            max_l1_rel = 0.0
            max_bias_rel = 0.0
            agg_mism: list[str] = []
            flat_mism: list[str] = []
            for (m_lbl, s_lbl), (p_list, r_list, s_pi_n) in by_slice_vals.items():
                if s_pi_n == 0:
                    continue
                sum_abs_r = sum(abs(x) for x in r_list)
                sum_abs_p = sum(abs(x) for x in p_list)
                l1_denom = max(sum_abs_r, 1e-9)
                if max(sum_abs_r, sum_abs_p) > 1e-4:
                    l1_rel = sum(abs(p - r) for p, r in zip(p_list, r_list)) / l1_denom
                    bias_rel = abs(sum(p_list) - sum(r_list)) / l1_denom
                    max_l1_rel = max(max_l1_rel, l1_rel)
                    max_bias_rel = max(max_bias_rel, bias_rel)
                    if l1_rel > 0.45 or bias_rel > 0.35:
                        agg_mism.append(
                            f"{m_lbl}|{s_lbl}: L1_rel={l1_rel:.1%}, bias_rel={bias_rel:.1%} (n={len(r_list)})"
                        )
                if len(r_list) >= 2:
                    r_span = max(r_list) - min(r_list)
                    r_scale = max(max(abs(x) for x in r_list), 1e-4)
                    if r_span > max(1e-4, 0.05 * r_scale) and (max(p_list) - min(p_list)) < 0.05 * r_span:
                        flat_mism.append(
                            f"{m_lbl}|{s_lbl}: near-constant probe span={max(p_list) - min(p_list):.4g} vs cal_fit span={r_span:.4g} across {len(p_list)} varying rows"
                        )
            if tr_pi_ok > 0:
                metrics["host_coupling_train_max_slice_l1_rel_diff"] = round(max_l1_rel, 4)
                metrics["host_coupling_train_max_slice_bias_rel_diff"] = round(max_bias_rel, 4)
                metrics["host_coupling_train_max_metric_agg_rel_diff"] = round(max_bias_rel, 4)
            if tr_chk == 0:
                warn.append("host-run v3_coupling_probe() returned status_quo_train_modeled keys matching 0 rows in calibration_fit.csv")
            elif tr_mism:
                warn.append(f"host-run v3_coupling_probe() train output differed from calibration_fit.csv ({len(tr_mism)}/{tr_chk}; verify in Stage 4a): {'; '.join(tr_mism[:3])}")
            elif agg_mism:
                warn.append(f"host-run v3_coupling_probe() train aggregate scale differed from calibration_fit.csv ({'; '.join(agg_mism[:3])})")
            elif flat_mism:
                warn.append(f"host-run v3_coupling_probe() returned near-constant train output across varying calibration_fit.csv rows ({'; '.join(flat_mism[:3])})")
            elif tr_pi_ok > 0:
                warn.append(
                    f"host-run v3_coupling_probe() train check used stochastic/ensemble PI-band parity on {tr_pi_ok}/{tr_chk} rows "
                    f"(max slice L1={max_l1_rel:.1%}, max slice bias={max_bias_rel:.1%})"
                )

        sc_sq_chk = 0
        sc_int_chk = 0
        policy_probe_p = tmp_model / "policy.py"
        has_companion_policy_probe = bool(
            policy_probe_p != probe_file and _file_defines_coupling_probe(policy_probe_p)
        )
        if has_scen or (isinstance(int_scen, dict) and bool(int_scen)) or has_companion_policy_probe:
            _SCEN_ID_COLS = ("scenario", "scenario_id", "strategy", "strategy_id", "arm", "arm_id")
            _METRIC_ID_COLS = ("metric", "metric_name", "outcome")
            _NON_ID_META_COLS = frozenset({"unit", "units", "note", "notes", "source", "description"})

            def _norm_tok(s: Any) -> str:
                return re.sub(r"[\s\-]+", "_", str(s or "").strip().lower()).strip("_")

            def _pick_header(fieldnames: list[str], aliases: tuple[str, ...]) -> str | None:
                low_map = {str(c).strip().lower(): str(c) for c in fieldnames if c}
                for a in aliases:
                    if a in low_map:
                        return low_map[a]
                return None

            def _row_col(row: dict[str, Any], aliases: tuple[str, ...], preferred: str | None = None) -> str:
                if preferred and preferred in row and str(row.get(preferred) or "").strip():
                    return str(row.get(preferred) or "").strip()
                for a in aliases:
                    if a in row and str(row.get(a) or "").strip():
                        return str(row.get(a) or "").strip()
                row_l = {str(k).strip().lower(): v for k, v in row.items() if k}
                for a in aliases:
                    if a in row_l and str(row_l.get(a) or "").strip():
                        return str(row_l.get(a) or "").strip()
                return ""

            headers = [str(c) for c in (repro_rows[0].keys() if repro_rows else []) if c]
            scen_col = _pick_header(headers, _SCEN_ID_COLS)
            metric_col = _pick_header(headers, _METRIC_ID_COLS)
            _skip_dim_cols = set(_SCEN_VALUE_COLS) | _NON_ID_META_COLS
            if scen_col:
                _skip_dim_cols.add(scen_col.strip().lower())
            if metric_col:
                _skip_dim_cols.add(metric_col.strip().lower())
            extra_dims = [c for c in headers if c.strip().lower() not in _skip_dim_cols]
            extra_dims_norm = [_norm_tok(c) for c in extra_dims]

            scen_multi: dict[str, list[float]] = {}
            scen_multi_norm: dict[str, list[float]] = {}
            scen_full: dict[str, list[float]] = {}
            scen_full_norm: dict[str, list[float]] = {}
            scen_rows_norm: dict[tuple[str, str], list[tuple[list[str], dict[str, str], float]]] = {}
            known_perspectives: set[str] = set()
            for r in repro_rows:
                sc_n = _row_col(r, _SCEN_ID_COLS, scen_col)
                mt_n = _row_col(r, _METRIC_ID_COLS, metric_col)
                pt_v = _to_float(_row_col(r, ("point", "value")))
                if sc_n and mt_n and pt_v is not None:
                    scen_multi.setdefault(f"{sc_n}|{mt_n}", []).append(pt_v)
                    nsc, nmt = _norm_tok(sc_n), _norm_tok(mt_n)
                    scen_multi_norm.setdefault(f"{nsc}|{nmt}", []).append(pt_v)
                    if extra_dims:
                        raw_dvals = [str(r.get(c, "")).strip() for c in extra_dims]
                        scen_full.setdefault(f"{sc_n}|{mt_n}|{'|'.join(raw_dvals)}", []).append(pt_v)
                        norm_dvals = [_norm_tok(v) for v in raw_dvals]
                        scen_full_norm.setdefault(f"{nsc}|{nmt}|{'|'.join(norm_dvals)}", []).append(pt_v)
                        dim_map = {cn: nv for cn, nv in zip(extra_dims_norm, norm_dvals) if nv}
                        if "perspective" in dim_map:
                            known_perspectives.add(dim_map["perspective"])
                        scen_rows_norm.setdefault((nsc, nmt), []).append((norm_dvals, dim_map, pt_v))

            def _distinct_col_match(tokens: list[str], dim_map: dict[str, str]) -> bool:
                used: set[str] = set()
                # Anchor known perspective tokens strictly to the 'perspective' column when present
                rem_toks: list[str] = []
                for t in tokens:
                    if known_perspectives and "perspective" in dim_map and t in known_perspectives:
                        if "perspective" in used or dim_map["perspective"] != t:
                            return False
                        used.add("perspective")
                    else:
                        rem_toks.append(t)
                def _assign(idx: int) -> bool:
                    if idx == len(rem_toks):
                        return True
                    t = rem_toks[idx]
                    for cn, cv in dim_map.items():
                        if cn not in used and cv == t:
                            used.add(cn)
                            if _assign(idx + 1):
                                return True
                            used.remove(cn)
                    return False
                return _assign(0)

            def _lookup_scen_vals(pk: str) -> list[float] | None:
                if pk in scen_full:
                    return scen_full[pk]
                if pk in scen_multi:
                    return scen_multi[pk]
                parts = [p.strip() for p in str(pk).split("|")]
                if len(parts) < 2:
                    return None
                nparts = [_norm_tok(p) for p in parts]
                if not nparts[0] or not nparts[1]:
                    return None
                nkey = "|".join(nparts)
                if nkey in scen_full_norm:
                    return scen_full_norm[nkey]
                if len(nparts) == 2:
                    return scen_multi_norm.get(nkey)
                extra_toks = nparts[2:]
                if any(not t for t in extra_toks) or len(set(extra_toks)) != len(extra_toks):
                    return None
                rows_for_pair = scen_rows_norm.get((nparts[0], nparts[1]), ())
                if not rows_for_pair:
                    return None
                # 1. Prefer exact ordered prefix match on extra_dims
                pref_vals = [pv for dvals, _, pv in rows_for_pair if len(dvals) >= len(extra_toks) and dvals[:len(extra_toks)] == extra_toks]
                if pref_vals:
                    return pref_vals
                # 2. Fallback: distinct-column match with perspective-column anchoring
                matched_vals = [pv for _, dmap, pv in rows_for_pair if _distinct_col_match(extra_toks, dmap)]
                return matched_vals if matched_vals else None

            def _verify_scen_map(pdict: dict[str, Any], key_name: str, metric_key: str) -> int:
                sc_mism: list[str] = []
                sc_chk = 0
                for pk, pv in pdict.items():
                    pf = _finite_float(pv)
                    if pf is None:
                        continue
                    raw_vals = _lookup_scen_vals(str(pk))
                    if raw_vals is None:
                        continue
                    sc_chk += 1
                    vals = [rv for rv in raw_vals if math.isfinite(rv)]
                    if not vals or not any(abs(pf - rv) <= max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)) for rv in vals):
                        sc_mism.append(f"{pk}: probe={pf:.4g} vs scenarios={vals[:3]}")
                metrics[metric_key] = sc_chk
                if sc_chk == 0:
                    warn.append(f"host-run v3_coupling_probe() returned {key_name} keys matching 0 rows in scenarios.csv")
                elif sc_mism:
                    hard.append(f"host-run v3_coupling_probe() {key_name} output diverged from scenarios.csv ({len(sc_mism)}/{sc_chk} mismatched — disconnected policy layer suspected): {'; '.join(sc_mism[:3])}")
                return sc_chk

            warn_idx_before_scen = len(warn)
            if has_scen:
                sc_sq_chk = _verify_scen_map(sq_scen, "status_quo_scenarios", "host_coupling_policy_checked")
            if isinstance(int_scen, dict) and int_scen:
                sq_arms = {_norm_tok(str(k).split("|", 1)[0]) for k in (sq_scen or {}) if str(k).strip()}
                int_arms = {_norm_tok(str(k).split("|", 1)[0]) for k in int_scen if str(k).strip()}
                if sq_arms and int_arms <= sq_arms:
                    hard.append("host-run v3_coupling_probe() 'intervention_scenarios' contains only status-quo arm(s); include an active non-baseline intervention scenario")
                sc_int_chk = _verify_scen_map(int_scen, "intervention_scenarios", "host_coupling_intervention_checked")
            elif (not has_companion_policy_probe) and len({_norm_tok(_row_col(r, _SCEN_ID_COLS, scen_col)) for r in repro_rows if _row_col(r, _SCEN_ID_COLS, scen_col)}) >= 2:
                warn.append("host-run v3_coupling_probe() omitted 'intervention_scenarios' active-arm parity map")

            # Issue #561 #3 + Codex P0 #2 / P1 #11: When frozen engine.py emitted no matching Stage-2b scenario keys,
            # also run model/policy.py:v3_coupling_probe() as a companion Stage-2b scenario-coupling & min_state probe
            # without ever letting unfrozen policy.py override frozen engine.py checks.
            if has_companion_policy_probe and sc_sq_chk == 0 and sc_int_chk == 0:
                pol_env = env if (isinstance(env, dict) and env.get("DMB_DATA_DIR")) else _build_cleanroom_env(
                    app_dir, tmp_root, tmp_model, tmp_data, tmp_root / "output",
                )
                pol_runner = _build_probe_runner_code(policy_probe_p, tmp_data, "_v3_policy_probe_mod")
                pp_rc, pp_out, pp_err, pp_to, _ = _run_cleanroom_subprocess(
                    [sys.executable, "-c", pol_runner],
                    cwd=tmp_root,
                    env=pol_env,
                    timeout_s=min(90, max(30, int(timeout_s // 2))),
                )
                metrics["host_coupling_policy_probe_file"] = "policy.py"
                if pp_to:
                    hard.append("COUPLING_FAIL: companion policy.py:v3_coupling_probe() timed out")
                elif pp_rc != 0:
                    hard.append(f"COUPLING_FAIL: companion policy.py:v3_coupling_probe() failed (rc={pp_rc}): {(pp_err or pp_out or '')[-300:].strip()}")
                else:
                    pol_jline = next((ln.split(marker, 1)[1] for ln in (pp_out or "").splitlines() if marker in ln), "")
                    pol_obj = json.loads(pol_jline) if pol_jline else None
                    _, pol_has_scen = _validate_probe_common(
                        pol_obj, hard, label="host-run policy.py:v3_coupling_probe()", metrics=metrics, warn=warn,
                    )
                    if isinstance(pol_obj, dict):
                        pol_sq = pol_obj.get("status_quo_scenarios")
                        pol_int = pol_obj.get("intervention_scenarios")
                        pol_sq_chk = 0
                        pol_int_chk = 0
                        if pol_has_scen and isinstance(pol_sq, dict):
                            pol_sq_chk = _verify_scen_map(pol_sq, "status_quo_scenarios", "host_coupling_policy_checked")
                        if isinstance(pol_int, dict) and pol_int:
                            p_sq_arms = {_norm_tok(str(k).split("|", 1)[0]) for k in (pol_sq or {}) if str(k).strip()}
                            p_int_arms = {_norm_tok(str(k).split("|", 1)[0]) for k in pol_int if str(k).strip()}
                            if p_sq_arms and p_int_arms <= p_sq_arms:
                                hard.append("host-run policy.py:v3_coupling_probe() 'intervention_scenarios' contains only status-quo arm(s); include an active non-baseline intervention scenario")
                            pol_int_chk = _verify_scen_map(pol_int, "intervention_scenarios", "host_coupling_intervention_checked")
                        elif len({_norm_tok(_row_col(r, _SCEN_ID_COLS, scen_col)) for r in repro_rows if _row_col(r, _SCEN_ID_COLS, scen_col)}) >= 2:
                            warn.append("host-run policy.py:v3_coupling_probe() omitted 'intervention_scenarios' active-arm parity map")
                        if pol_sq_chk > 0 or pol_int_chk > 0:
                            # Clear earlier 0-match pre-holdout scenario warnings from frozen engine.py when companion verified Stage-2b scenarios
                            warn[warn_idx_before_scen:] = [w for w in warn[warn_idx_before_scen:] if "matching 0 rows in scenarios.csv" not in w]
                            sc_sq_chk = max(sc_sq_chk, pol_sq_chk)
                            sc_int_chk = max(sc_int_chk, pol_int_chk)
                            has_scen = has_scen or pol_has_scen
                        if "lever_flow_audit" in pol_obj and pol_obj.get("lever_flow_audit") is not None:
                            metrics.setdefault("_repro_lever_flow_audits", []).append(
                                ("policy_v3_coupling_probe:lever_flow_audit", pol_obj.get("lever_flow_audit"))
                            )
        if pobj.get("same_engine_verified") is True and (has_train or has_scen) and (tr_chk + sc_sq_chk) == 0:
            hard.append("host-run v3_coupling_probe() matched 0 rows in calibration_fit.csv and scenarios.csv (unverifiable probe keys rejected)")
        if "lever_flow_audit" in pobj and pobj.get("lever_flow_audit") is not None:
            metrics.setdefault("_repro_lever_flow_audits", []).append(
                ("v3_coupling_probe:lever_flow_audit", pobj.get("lever_flow_audit"))
            )
        _audit_probe_lever_knobs(pobj, app_dir, locked_contract_path, hard, metrics)
        return raw_probe
    except Exception as exc:
        hard.append(f"COUPLING_FAIL: host-run v3_coupling_probe() error: {exc}")
        return raw_probe


def _check_cleanroom_sensitivity_parity(app_dir: Path, tmp_out: Path, hard: list[str], metrics: dict[str, Any]) -> None:
    s0, s1 = _safe_read_json(app_dir / "output" / "sensitivity.json"), _safe_read_json(tmp_out / "sensitivity.json")
    if s0 is not None and s1 is not None:
        d0, d1 = _collect_prob_draw_counts(s0), _collect_prob_draw_counts(s1)
        if d0 and d1:
            m0, m1 = min(v for _, v in d0), min(v for _, v in d1)
            if abs(m0 - m1) > max(10, int(0.25 * max(m0, m1))):
                hard.append(f"sensitivity.json draw-count mismatch between shipped ({m0}) and clean-room reproduced ({m1})")
    for fn in ("sensitivity.json", "answer.json"):
        doc = _safe_read_json(tmp_out / fn)
        if isinstance(doc, dict):
            for lfk in ("lever_flow_audit", "per_lever_flow_audit", "treated_vs_billed_audit"):
                if lfk in doc and doc[lfk] is not None:
                    metrics.setdefault("_repro_lever_flow_audits", []).append((f"cleanroom/{fn}:{lfk}", doc[lfk]))
    regen_cal = _safe_read_json(tmp_out / "calibration.json")
    if isinstance(regen_cal, dict):
        from v3._verifier.calibration import _audit_surrogate_entries
        _audit_surrogate_entries(regen_cal, hard, [], {}, label_prefix="cleanroom/calibration.json")
    if (tmp_out / "scenarios.csv").is_file():
        from v3._verifier.policy import _extract_scenario_program_costs
        repro_costs = _extract_scenario_program_costs(tmp_out.parent)
        if repro_costs:
            metrics["_repro_scenario_program_costs"] = repro_costs


def check_pre_unlock_frozen_probe(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, locked_contract_path: str | Path | None = None,
    locked_intervention_contract_path: str | Path | None = None,
    extra_pythonpath: str | None = None,
    forbidden_roots: Sequence[str | Path] | None = None,
) -> None:
    """Pre-unlock (Stage 2a) check of frozen-module v3_coupling_probe() so missing lever knobs fail BEFORE holdout unlock."""
    check_cross_os_portability(app_dir, warn)
    model_dir, data_dir = app_dir / "model", app_dir / "data_collected"
    if not model_dir.is_dir() or not data_dir.is_dir():
        return
    frozen_py, _, _ = _resolve_frozen_and_unfrozen_py(app_dir)
    ordered = (["engine.py"] if "engine.py" in frozen_py else []) + [k for k in frozen_py if k != "engine.py"]
    frozen_probe_rel = next((rel for rel in ordered if _file_defines_coupling_probe(model_dir / rel)), None)
    if frozen_probe_rel is None:
        from v3.snapshots import extract_contract_policy_levers
        dc_p = Path(locked_contract_path) if locked_contract_path is not None else (app_dir / "decision_contract.yaml")
        levers = extract_contract_policy_levers(app_dir, contract_path=dc_p)
        dc_doc = _safe_read_yaml(dc_p if dc_p.is_file() else (app_dir / "decision_contract.yaml"))
        has_explicit = isinstance(dc_doc, dict) and any(dc_doc.get(k) for k in ("policy_levers", "levers", "interventions"))
        if len(levers) >= 2 and has_explicit:
            warn.append(
                f"pre-unlock frozen engine defines no v3_coupling_probe() to verify {len(levers)} declared policy lever knobs before unlock"
            )
        return
    with tempfile.TemporaryDirectory(prefix="v3_cal_probe_") as td:
        tmp_root = Path(td).resolve()
        tmp_data, tmp_model, tmp_out = tmp_root / "data_collected", tmp_root / "model", tmp_root / "output"
        for d in (tmp_data, tmp_model, tmp_out):
            d.mkdir(parents=True, exist_ok=True)
        # Stage ONLY frozen calibration modules + frozen sibling JSON/YAML configs + data_collected
        for rel in frozen_py:
            src_f = model_dir / rel
            if src_f.is_file() and not src_f.is_symlink():
                dst_f = tmp_model / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
        _copy_frozen_model_siblings(app_dir, tmp_model)
        for init_f in sorted(model_dir.rglob("__init__.py")):
            if "__pycache__" not in init_f.parts and not init_f.is_symlink():
                dst_f = tmp_model / init_f.relative_to(model_dir)
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(init_f, dst_f)
        for df in sorted(data_dir.rglob("*")):
            if df.is_file() and not df.is_symlink():
                dst_f = tmp_data / df.relative_to(data_dir)
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(df, dst_f)
        for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
            c_src = app_dir / c_name
            if c_src.is_file() and not c_src.is_symlink():
                shutil.copy2(c_src, tmp_root / c_name)
        for pkg in ("ma_lib", "v3"):
            pkg_src = app_dir / pkg
            if pkg_src.is_dir() and not pkg_src.is_symlink():
                _copy_py_tree(pkg_src, tmp_root / pkg)
        _stage_frozen_stage2a_outputs(app_dir, tmp_root, metrics, pre_unlock=True)
        env = _build_cleanroom_env(app_dir, tmp_root, tmp_model, tmp_data, tmp_out, extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots)
        probe_file = tmp_model / frozen_probe_rel
        probe_runner = _build_probe_runner_code(probe_file, tmp_data, "_v3_cal_probe_mod")
        try:
            p_rc, p_out, p_err, p_to, _ = _run_cleanroom_subprocess(
                [sys.executable, "-c", probe_runner], cwd=tmp_root, env=env, timeout_s=90,
            )
            if p_to:
                hard.append(f"COUPLING_FAIL: pre-unlock frozen v3_coupling_probe() in {frozen_probe_rel} timed out after 90s")
                return
            if p_rc != 0:
                err_tail = (p_err or p_out or "")[-300:].strip()
                # Issue #558 #3: Recognize intentional fail-closed quarantine (`promoted: false`) instead of misleading COUPLING_FAIL
                quar_rel: str | None = None
                if "FileNotFoundError" in err_tail:
                    for base_q in (app_dir, app_dir / "output", app_dir / "model"):
                        if not base_q.is_dir() or base_q.is_symlink():
                            continue
                        for qdir in sorted(base_q.glob("quarantine_stage2a_*")):
                            qp = qdir / "QUARANTINE_STATUS.json"
                            if qp.is_file() and not qp.is_symlink():
                                qdoc = _safe_read_json(qp)
                                if isinstance(qdoc, dict) and qdoc.get("promoted") is False:
                                    quar_rel = qp.relative_to(app_dir).as_posix()
                                    break
                        if quar_rel is not None:
                            break
                if quar_rel is not None:
                    metrics["pre_unlock_probe_status"] = "QUARANTINED_UNPROMOTED"
                    metrics["quarantined_unpromoted_status_file"] = quar_rel
                    hard.append(
                        f"QUARANTINED_UNPROMOTED: Stage-2a replacement fits were intentionally quarantined ({quar_rel}, promoted=False); "
                        f"frozen pre-unlock artifact withheld for {frozen_probe_rel}"
                    )
                    return
                hard.append(f"COUPLING_FAIL: pre-unlock frozen v3_coupling_probe() in {frozen_probe_rel} failed (rc={p_rc}): {err_tail}")
                return
            marker = "__V3_PROBE_JSON__"
            jline = next((ln.split(marker, 1)[1] for ln in (p_out or "").splitlines() if marker in ln), "")
            pobj = json.loads(jline) if jline else None
            has_train, _ = _validate_probe_common(pobj, hard, label=f"pre-unlock frozen v3_coupling_probe({frozen_probe_rel})", metrics=metrics, warn=warn)
            if not isinstance(pobj, dict):
                return
            sq_train = pobj.get("status_quo_train_modeled")
            if has_train and isinstance(sq_train, dict) and (cal_csv := app_dir / "output" / "calibration_fit.csv").is_file():
                train_keys: set[str] = set()
                for r in _load_csv_rows(cal_csv):
                    if str(r.get("split") or "").strip().lower() not in ("train", "fit", "calibration", "in_sample"):
                        continue
                    if _finite_float(r.get("modeled") if "modeled" in r else r.get("predicted")) is None:
                        continue
                    train_keys.add(f"{r.get('metric', '')}|{r.get('stratum', '')}|{r.get('period', '')}")
                    if r.get("row_id"):
                        train_keys.add(str(r["row_id"]))
                if train_keys and not any(
                    str(pk) in train_keys and _finite_float(pv) is not None for pk, pv in sq_train.items()
                ):
                    hard.append(
                        f"COUPLING_FAIL: pre-unlock frozen v3_coupling_probe() in {frozen_probe_rel} returned 'status_quo_train_modeled' "
                        "keys matching 0 numeric split='train' rows in output/calibration_fit.csv "
                        "(use '<metric>|<stratum>|<period>' -> float keys matching calibration_fit.csv)"
                    )
            _audit_probe_lever_knobs(pobj, app_dir, locked_contract_path, hard, metrics, label=f"pre-unlock frozen v3_coupling_probe({frozen_probe_rel})")
            if "lever_flow_audit" in pobj and pobj.get("lever_flow_audit") is not None:
                from v3._verifier.policy import _load_intervention_contract_constraints, audit_lever_flow_map
                ppu_lim, uc_lim, sp_lim = _load_intervention_contract_constraints(app_dir, locked_intervention_contract_path)
                audit_lever_flow_map(
                    pobj.get("lever_flow_audit"), f"pre_unlock_probe:{frozen_probe_rel}", hard, warn, metrics,
                    contract_ppu_limits=ppu_lim or None,
                    contract_unit_costs=uc_lim or None,
                    contract_specificities=sp_lim or None,
                )
        except Exception as exc:
            hard.append(f"COUPLING_FAIL: pre-unlock frozen v3_coupling_probe() error: {exc}")


def _cleanroom_input_cache_key(
    staged_root: Path,
    *,
    app_dir: Path,
    extra_pythonpath: str | None = None,
    forbidden_roots: Sequence[str | Path] | None = None,
) -> str | None:
    """Compute exact SHA-256 over all staged clean-room inputs, seal audit, isolation policy, and extra_pythonpath."""
    h = hashlib.sha256()
    h.update(f"py:{sys.executable}\n".encode("utf-8"))
    norm_forb = sorted({str(Path(fr).resolve()) for fr in (forbidden_roots or ())})
    h.update(f"forb:{json.dumps(norm_forb)}\n".encode("utf-8"))
    if extra_pythonpath:
        h.update(f"extra_pp:{extra_pythonpath}\n".encode("utf-8"))
        n_ep_files = 0
        for raw_entry in str(extra_pythonpath).split(os.pathsep):
            entry = raw_entry.strip()
            if not entry:
                continue
            ep = Path(entry)
            if ep.is_file():
                h.update(f"epf:{ep.resolve()}:{_sha256(ep)}\n".encode("utf-8"))
                n_ep_files += 1
            elif ep.is_dir():
                for pyf in sorted(ep.rglob("*.py")):
                    if "__pycache__" in pyf.parts or ".venv" in pyf.parts or ".git" in pyf.parts or pyf.is_symlink():
                        continue
                    n_ep_files += 1
                    if n_ep_files > 2000:
                        return None
                    try:
                        h.update(f"ep:{ep.resolve()}:{pyf.relative_to(ep).as_posix()}:{_sha256(pyf)}\n".encode("utf-8"))
                    except OSError:
                        return None
            else:
                return None
    for p in sorted(staged_root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(staged_root).as_posix()
        if rel.startswith(("output/", "_v3_cleanroom_hook/")):
            continue
        h.update(f"f:{rel}:{_sha256(p)}\n".encode("utf-8"))
    seal_aud = app_dir / "output" / "holdout_seal_audit.json"
    if seal_aud.is_file() and not seal_aud.is_symlink():
        try:
            sa = json.loads(seal_aud.read_text(encoding="utf-8", errors="replace"))
            if isinstance(sa, dict):
                sa_sig = json.dumps(
                    {
                        "configured": sa.get("configured"),
                        "pre_holdout_freeze_digest": sa.get("pre_holdout_freeze_digest"),
                        "pre_holdout_freeze_files": sa.get("pre_holdout_freeze_files"),
                    },
                    sort_keys=True,
                )
                h.update(f"seal:{sa_sig}\n".encode("utf-8"))
        except Exception:
            pass
    return h.hexdigest()


def _load_cleanroom_cache_entry(
    cache_dir: Path, key: str,
) -> tuple[Path, float, tuple[int, str, str, bool] | None] | None:
    entry_dir = cache_dir / key
    meta_p = entry_dir / "cache_meta.json"
    out_dir = entry_dir / "output"
    if (
        entry_dir.is_symlink()
        or meta_p.is_symlink()
        or not meta_p.is_file()
        or not out_dir.is_dir()
        or _tree_has_symlink(out_dir)
        or not (out_dir / "scenarios.csv").is_file()
    ):
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("schema") != 1 or meta.get("key") != key:
            return None
        elapsed = float(meta.get("repro_seconds") or 0.0)
        probe_raw = meta.get("probe_raw")
        pre_probe: tuple[int, str, str, bool] | None = None
        if isinstance(probe_raw, list) and len(probe_raw) == 4:
            pre_probe = (int(probe_raw[0]), str(probe_raw[1]), str(probe_raw[2]), bool(probe_raw[3]))
        return out_dir, elapsed, pre_probe
    except Exception:
        return None


def _save_cleanroom_cache_entry(
    cache_dir: Path,
    key: str,
    tmp_out: Path,
    elapsed: float,
    probe_raw: tuple[int, str, str, bool] | None,
) -> None:
    if _tree_has_symlink(tmp_out):
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        entry_dir = cache_dir / key
        if entry_dir.exists():
            return
        stage_dir = Path(tempfile.mkdtemp(prefix=f".repro_cache_{key[:8]}_", dir=str(cache_dir)))
        try:
            shutil.copytree(tmp_out, stage_dir / "output", symlinks=True)
            if _tree_has_symlink(stage_dir / "output"):
                shutil.rmtree(stage_dir, ignore_errors=True)
                return
            meta = {
                "schema": 1,
                "key": key,
                "repro_seconds": round(float(elapsed), 2),
                "probe_raw": list(probe_raw) if probe_raw is not None else None,
            }
            (stage_dir / "cache_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            os.replace(str(stage_dir), str(entry_dir))
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
    except OSError:
        pass


def check_offline_reproduction(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    timeout_s: int = 300, extra_pythonpath: str | None = None, forbidden_roots: Sequence[str | Path] | None = None,
    locked_contract_path: str | Path | None = None,
    repro_cache_dir: str | Path | None = None,
    host_seal_audit: dict[str, Any] | None = None,
) -> None:
    """Clean-room offline reproduction: copies ONLY .py sources + verified data_collected/ with proxy/socket block.

    Runs `reproduce.py` and `v3_coupling_probe()` concurrently in two independent temp roots, and optionally
    memoizes clean-room subprocess outputs by exact SHA-256 of staged inputs (`repro_cache_dir`) while always
    re-running all live parity checks against current `app_dir/output/`.
    """
    repro, orig_scen = app_dir / "model" / "reproduce.py", app_dir / "output" / "scenarios.csv"
    if not repro.is_file() or not orig_scen.is_file():
        return
    check_cross_os_portability(app_dir, warn)
    cache_root = Path(repro_cache_dir).resolve() if repro_cache_dir is not None else None
    with tempfile.TemporaryDirectory(prefix="v3_repro_") as td:
        tmp_root = Path(td).resolve()
        tmp_data, tmp_model, tmp_out = tmp_root / "data_collected", tmp_root / "model", tmp_root / "output"
        for d in (tmp_data, tmp_model, tmp_out):
            d.mkdir(parents=True, exist_ok=True)
        _stage_cleanroom_workspace(
            app_dir, tmp_root, tmp_model, tmp_data, warn, metrics,
            hard=hard, host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
        )

        cache_key: str | None = None
        cached_entry: tuple[Path, float, tuple[int, str, str, bool] | None] | None = None
        if cache_root is not None:
            cache_key = _cleanroom_input_cache_key(
                tmp_root,
                app_dir=app_dir,
                extra_pythonpath=extra_pythonpath,
                forbidden_roots=forbidden_roots,
            )
            if cache_key is not None:
                cached_entry = _load_cleanroom_cache_entry(cache_root, cache_key)

        if cached_entry is not None:
            cached_out, cached_elapsed, cached_probe = cached_entry
            metrics["repro_cache_hit"] = True
            metrics["repro_seconds"] = 0.0
            metrics["repro_cached_seconds"] = cached_elapsed
            repro_scen = cached_out / "scenarios.csv"
            repro_rows, regen_cal_csv = _verify_cleanroom_outputs_parity(
                app_dir, orig_scen, cached_out, repro_scen, cached_elapsed, hard, warn, metrics,
                host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
            )
            probe_file = _discover_coupling_probe_file(app_dir, tmp_model, hard, warn=warn)
            if probe_file is not None:
                if cached_probe is not None:
                    cached_probe_env = _build_cleanroom_env(
                        app_dir, tmp_root, tmp_model, tmp_data, tmp_out,
                        extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots,
                    )
                    _run_cleanroom_coupling_probe(
                        app_dir, tmp_root, tmp_model, tmp_data, cached_probe_env, repro_rows, regen_cal_csv, timeout_s,
                        hard, warn, metrics, locked_contract_path=locked_contract_path,
                        probe_file=probe_file, precomputed_probe=cached_probe,
                    )
                else:
                    with tempfile.TemporaryDirectory(prefix="v3_probe_") as probe_td:
                        probe_root = Path(probe_td).resolve()
                        probe_data, probe_model, probe_out = probe_root / "data_collected", probe_root / "model", probe_root / "output"
                        for d in (probe_data, probe_model, probe_out):
                            d.mkdir(parents=True, exist_ok=True)
                        _stage_cleanroom_workspace(
                            app_dir, probe_root, probe_model, probe_data, [], {},
                            host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
                        )
                        probe_env = _build_cleanroom_env(
                            app_dir, probe_root, probe_model, probe_data, probe_out,
                            extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots,
                        )
                        _run_cleanroom_coupling_probe(
                            app_dir, probe_root, probe_model, probe_data, probe_env, repro_rows, regen_cal_csv,
                            timeout_s, hard, warn, metrics, locked_contract_path=locked_contract_path,
                        )
            _check_cleanroom_sensitivity_parity(app_dir, cached_out, hard, metrics)
            return

        metrics["repro_cache_hit"] = False
        env = _build_cleanroom_env(app_dir, tmp_root, tmp_model, tmp_data, tmp_out, extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots)
        launcher = (
            "import runpy, sys\nimport sitecustomize  # noqa: F401\n"
            f"sys.argv = [{str(tmp_model / 'reproduce.py')!r}]\n"
            f"runpy.run_path({str(tmp_model / 'reproduce.py')!r}, run_name='__main__')\n"
        )
        # Discover coupling probe up front and launch reproduce.py || v3_coupling_probe() concurrently in two isolated temp roots
        probe_hard_pre: list[str] = []
        probe_warn_pre: list[str] = []
        probe_file_main = _discover_coupling_probe_file(app_dir, tmp_model, probe_hard_pre, warn=probe_warn_pre)
        probe_rel_str = probe_file_main.relative_to(tmp_model).as_posix() if probe_file_main is not None else None

        with tempfile.TemporaryDirectory(prefix="v3_probe_") as probe_td:
            probe_root = Path(probe_td).resolve()
            probe_data, probe_model, probe_out = probe_root / "data_collected", probe_root / "model", probe_root / "output"
            probe_env: dict[str, str] = {}
            probe_file_iso: Path | None = None
            if probe_rel_str is not None:
                for d in (probe_data, probe_model, probe_out):
                    d.mkdir(parents=True, exist_ok=True)
                _stage_cleanroom_workspace(
                    app_dir, probe_root, probe_model, probe_data, [], {},
                    host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
                )
                probe_env = _build_cleanroom_env(
                    app_dir, probe_root, probe_model, probe_data, probe_out,
                    extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots,
                )
                probe_file_iso = probe_model / probe_rel_str

            def _exec_probe_bg() -> tuple[int, str, str, bool]:
                assert probe_file_iso is not None
                probe_runner = _build_probe_runner_code(probe_file_iso, probe_data, "_v3_probe_mod")
                p_rc, p_out, p_err, p_to, _ = _run_cleanroom_subprocess(
                    [sys.executable, "-c", probe_runner],
                    cwd=probe_root,
                    env=probe_env,
                    timeout_s=min(120, max(30, int(timeout_s // 2))),
                )
                return int(p_rc), str(p_out or ""), str(p_err or ""), bool(p_to)

            pre_probe_res: tuple[int, str, str, bool] | None = None
            if probe_file_iso is not None and probe_file_iso.is_file():
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    f_repro = ex.submit(
                        _run_cleanroom_subprocess,
                        [sys.executable, "-c", launcher],
                        cwd=tmp_root,
                        env=env,
                        timeout_s=timeout_s,
                    )
                    f_probe = ex.submit(_exec_probe_bg)
                    try:
                        rc, out_s, err_s, timed_out, elapsed = f_repro.result()
                    finally:
                        try:
                            pre_probe_res = f_probe.result()
                        except Exception:
                            pre_probe_res = None
            else:
                rc, out_s, err_s, timed_out, elapsed = _run_cleanroom_subprocess(
                    [sys.executable, "-c", launcher], cwd=tmp_root, env=env, timeout_s=timeout_s,
                )

            if timed_out:
                hard.append(f"offline reproduce.py timed out after {timeout_s}s (must run fast offline <= {timeout_s}s)")
                metrics["repro_seconds"] = timeout_s
                return
            metrics["repro_seconds"] = elapsed
            if rc != 0:
                hard.append(f"clean-room offline reproduce.py failed (rc={rc} in {elapsed}s): {(err_s or out_s or '')[-600:].strip()}")
                return
            repro_scen = tmp_out / "scenarios.csv"
            if not repro_scen.is_file():
                hard.append("offline reproduce.py did not write scenarios.csv into DMB_OUT_DIR")
                return
            repro_rows, regen_cal_csv = _verify_cleanroom_outputs_parity(
                app_dir, orig_scen, tmp_out, repro_scen, elapsed, hard, warn, metrics,
                host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
            )
            hard.extend(probe_hard_pre)
            warn.extend(probe_warn_pre)
            raw_probe_out: tuple[int, str, str, bool] | None = None
            if probe_file_iso is not None:
                raw_probe_out = _run_cleanroom_coupling_probe(
                    app_dir, probe_root, probe_model, probe_data, probe_env, repro_rows, regen_cal_csv, timeout_s,
                    hard, warn, metrics, locked_contract_path=locked_contract_path,
                    probe_file=probe_file_iso, precomputed_probe=pre_probe_res,
                )
            _check_cleanroom_sensitivity_parity(app_dir, tmp_out, hard, metrics)
            probe_ok_to_cache = (
                probe_file_iso is None
                or (raw_probe_out is not None and raw_probe_out[0] == 0 and not raw_probe_out[3])
            )
            if (
                cache_root is not None
                and cache_key is not None
                and probe_ok_to_cache
                and not _tree_has_symlink(tmp_out)
            ):
                _save_cleanroom_cache_entry(cache_root, cache_key, tmp_out, elapsed, raw_probe_out)


_BOLTON_FUNC_RE = re.compile(
    r"(?:^|_)(?:operator_?split|bolton|bolt_on|post_?freeze_?(?:step|ode|split|rhs)|rk4_?step|ode_?rhs|euler_?step)(?:$|_)",
    re.I,
)
_REPORTING_FUNC_PREFIXES = ("report_", "plot_", "fig_", "table_", "format_", "summarize_", "summary_", "print_", "log_", "render_")
_ENGINE_STEM_RE = re.compile(r"(?:engine|model|sim|ode|dynamics|mechanis|calibrat|transmission|compartment|epidemic)", re.I)
_ENGINE_PATCH_ATTRS = frozenset({
    "rhs", "deriv", "derivatives", "step", "ode", "ode_rhs", "transitions", "simulate",
    "rk4_step", "run_sim", "run_simulation", "compute_foi", "foi", "force_of_infection",
    "params", "parameters", "defaults", "config", "rates", "transition_matrix",
})
_ODE_SOLVER_UNCOND = frozenset({"solve_ivp", "odeint"})
_ODE_SOLVER_SCIPY = frozenset({"solve_ivp", "odeint", "ode", "RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"})


def _looks_like_engine_module(fp: Path) -> bool:
    """True when a frozen .py file defines non-trivial simulation/dynamics/calibration logic (excludes empty/data helpers)."""
    if not fp.is_file() or fp.is_symlink() or fp.name == "__init__.py":
        return False
    try:
        src = fp.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=fp.name)
    except (OSError, SyntaxError):
        return False
    has_def = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body)
    if not has_def:
        return False
    if _ENGINE_STEM_RE.search(fp.stem):
        return True
    src_l = src.lower()
    return any(tok in src_l for tok in ("solve_ivp", "odeint", "def simulate", "def rhs", "def step", "def deriv", "def log_likelihood", "def run_sim", "v3_coupling_probe"))


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _collect_target_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in node.elts:
            out |= _collect_target_names(elt)
        return out
    return set()


def _scope_has_rk4_pattern(stmts: list[ast.AST]) -> bool:
    """Detect genuine inline 4-stage RK4 (k1..k4 assigned in same scope AND combined arithmetically or inside a loop)."""
    assigned: set[str] = set()
    in_loop_assigned: set[str] = set()
    arith_refs: set[str] = set()

    def _visit(node: ast.AST, in_loop: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            in_loop = True
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                ns = _collect_target_names(t)
                assigned.update(ns)
                if in_loop:
                    in_loop_assigned.update(ns)
        elif isinstance(node, ast.AnnAssign):
            ns = _collect_target_names(node.target)
            assigned.update(ns)
            if in_loop:
                in_loop_assigned.update(ns)
        elif isinstance(node, ast.BinOp):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in ("k1", "k2", "k3", "k4"):
                    arith_refs.add(sub.id)
        for ch in ast.iter_child_nodes(node):
            _visit(ch, in_loop)

    for st in stmts:
        _visit(st, False)
    rk = {"k1", "k2", "k3", "k4"}
    return rk <= assigned and (len(arith_refs & rk) >= 3 or rk <= in_loop_assigned)


def check_post_freeze_boltons(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *,
    host_seal_audit: dict[str, Any] | None = None,
    locked_contract_path: str | Path | None = None,
) -> None:
    """Detect state-mutating ODE / operator-split bolt-ons, monkey-patches, or post-unlock refit samplers in unfrozen Stage-2b drivers."""
    model_dir = app_dir / "model"
    if not model_dir.is_dir() or model_dir.is_symlink():
        return

    frozen_py, unfrozen_py, _ = _resolve_frozen_and_unfrozen_py(app_dir)
    frozen_engine_py = [k for k in frozen_py if _looks_like_engine_module(model_dir / k)]
    # Only applies when a dedicated frozen Stage-2a engine module exists separately from Stage-2b drivers
    if not frozen_engine_py or not unfrozen_py:
        return

    frozen_stems = {Path(k).stem for k in frozen_engine_py}
    frozen_rel_mods = {k[:-3].replace("/", ".") for k in frozen_engine_py}
    sa_bolton = _resolve_authoritative_seal_audit(app_dir, host_seal_audit, locked_contract_path)
    unlocked_seal = bool(isinstance(sa_bolton, dict) and sa_bolton.get("configured") is True and sa_bolton.get("seal_status") == "unlocked")
    _REFIT_SAMPLER_MODS = frozenset({"v3.lib.calib_samplers", "emcee", "pymc", "pymc3", "numpyro", "stan", "cmdstanpy"})
    _REFIT_SAMPLER_SYMS = frozenset({
        "tempered_smc_amis", "waste_free_smc_mcmc", "surrogate_smc_calib",
        "de_mcmc_ensemble", "run_calibration_suite", "amis_imis", "adaptive_importance_sampling",
    })
    hits: list[str] = []
    warn_hits: list[str] = []

    for rel in unfrozen_py:
        fp = model_dir / rel
        if not fp.is_file() or fp.is_symlink():
            continue
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"), filename=rel)
        except SyntaxError:
            continue

        # Track local module aliases (including dotted chains like `model.engine`), imported frozen symbols, and ODE solver aliases
        file_findings: list[str] = []
        file_warns: list[str] = []
        frozen_mod_refs: set[str] = set()
        frozen_sym_refs: set[str] = set()
        ode_solver_aliases: set[str] = set(_ODE_SOLVER_UNCOND)
        local_func_names: set[str] = {
            n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    parts = al.name.split(".")
                    if unlocked_seal and (al.name in _REFIT_SAMPLER_MODS or parts[0] in _REFIT_SAMPLER_MODS):
                        file_findings.append(f"imports calibration sampler '{al.name}' in post-unlock driver")
                    if al.name == "scipy.integrate" or al.name.endswith(".integrate"):
                        ode_solver_aliases |= _ODE_SOLVER_SCIPY
                    if parts[-1] in frozen_stems or al.name in frozen_rel_mods or al.name.removeprefix("model.") in frozen_rel_mods:
                        frozen_mod_refs.add(al.asname or al.name)
                        if not al.asname:
                            frozen_mod_refs.add(parts[-1])
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").strip(".")
                mod_parts = mod.split(".") if mod else []
                if unlocked_seal and (
                    mod in _REFIT_SAMPLER_MODS
                    or (mod_parts and mod_parts[0] in _REFIT_SAMPLER_MODS)
                    or any(al.name in _REFIT_SAMPLER_SYMS for al in node.names)
                ):
                    file_findings.append(f"imports calibration sampler from '{mod}' in post-unlock driver")
                if mod == "scipy.integrate" or mod.endswith(".integrate"):
                    for al in node.names:
                        if al.name == "*":
                            ode_solver_aliases |= _ODE_SOLVER_SCIPY
                        elif al.name in _ODE_SOLVER_SCIPY:
                            ode_solver_aliases.add(al.asname or al.name)
                if mod_parts and (mod_parts[-1] in frozen_stems or mod in frozen_rel_mods or mod.removeprefix("model.") in frozen_rel_mods):
                    for al in node.names:
                        if al.name != "*":
                            alias = al.asname or al.name
                            frozen_sym_refs.add(alias)
                            if al.name in frozen_stems:
                                frozen_mod_refs.add(alias)
                else:
                    for al in node.names:
                        if al.name in frozen_stems:
                            frozen_mod_refs.add(al.asname or al.name)
            elif unlocked_seal and isinstance(node, ast.Attribute) and node.attr in _REFIT_SAMPLER_SYMS:
                file_findings.append(f"references calibration sampler '{node.attr}' in post-unlock driver")
            elif unlocked_seal and isinstance(node, ast.Call):
                cname = _dotted_name(node.func) or ""
                if cname in ("getattr", "builtins.getattr") and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) and node.args[1].value in _REFIT_SAMPLER_SYMS:
                    file_findings.append(f"dynamically accesses calibration sampler '{node.args[1].value}' in post-unlock driver")
                elif cname in ("importlib.import_module", "import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    mod_arg = node.args[0].value
                    if mod_arg in _REFIT_SAMPLER_MODS or mod_arg.split(".", 1)[0] in _REFIT_SAMPLER_MODS:
                        file_findings.append(f"dynamically imports calibration sampler '{mod_arg}' in post-unlock driver")

        # Single-hop local rebinding: `e = engine`, `e = model.engine`, `e = importlib.import_module("model.engine")`
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                dn = _dotted_name(node.value)
                if dn and dn in frozen_mod_refs:
                    frozen_mod_refs.add(node.targets[0].id)
                elif dn and dn in frozen_sym_refs:
                    frozen_sym_refs.add(node.targets[0].id)
                elif (
                    isinstance(node.value, ast.Call)
                    and (_dotted_name(node.value.func) or "").endswith("import_module")
                    and node.value.args
                    and isinstance(node.value.args[0], ast.Constant)
                    and isinstance(node.value.args[0].value, str)
                    and node.value.args[0].value.split(".")[-1] in frozen_stems
                ):
                    frozen_mod_refs.add(node.targets[0].id)

        all_frozen_targets = frozen_mod_refs | frozen_sym_refs

        def _is_frozen_ref_expr(expr: ast.AST) -> str | None:
            dn = _dotted_name(expr)
            if dn and dn in all_frozen_targets:
                return dn
            return None

        def _is_frozen_rhs_arg(arg: ast.AST) -> bool:
            dn = _dotted_name(arg)
            if not dn:
                return False
            if dn in frozen_sym_refs:
                return True
            if "." in dn:
                head = dn.rsplit(".", 1)[0]
                return head in frozen_mod_refs or head in frozen_sym_refs
            return False

        if _scope_has_rk4_pattern(list(tree.body)):
            file_findings.append("implements top-level inline RK4 integrator (k1..k4)")

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                cname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                # getattr(scipy.integrate, "solve_ivp")(...)
                if (
                    isinstance(fn, ast.Call)
                    and isinstance(fn.func, ast.Name) and fn.func.id == "getattr"
                    and len(fn.args) >= 2
                    and isinstance(fn.args[1], ast.Constant) and str(fn.args[1].value) in _ODE_SOLVER_SCIPY
                ):
                    cname = str(fn.args[1].value)
                    ode_solver_aliases.add(cname)
                if cname in ode_solver_aliases:
                    first_arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg in ("fun", "func")), None)
                    if first_arg is not None and _is_frozen_rhs_arg(first_arg):
                        file_warns.append(f"calls ODE solver {cname}() on frozen engine RHS (prefer exposing simulate() inside frozen engine)")
                    else:
                        file_findings.append(f"calls ODE solver {cname}() outside frozen Stage-2a engine")
                elif cname == "setattr" and len(node.args) >= 2:
                    if (ft := _is_frozen_ref_expr(node.args[0])) is not None:
                        file_findings.append(f"monkey-patches frozen target '{ft}' via setattr()")
                elif cname in ("exec", "eval"):
                    file_warns.append(f"uses dynamic {cname}() inside unfrozen driver (requires Stage-4a math critic review)")

            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                low_fn = node.name.lower()
                if not low_fn.startswith(_REPORTING_FUNC_PREFIXES) and _BOLTON_FUNC_RE.search(node.name):
                    file_findings.append(f"defines post-freeze operator split / integrator '{node.name}()'")
                if _scope_has_rk4_pattern(list(node.body)):
                    file_findings.append(f"implements inline RK4 integrator (k1..k4) inside '{node.name}()'")

            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                rhs_val = node.value
                rhs_is_callable = isinstance(rhs_val, ast.Lambda) or (isinstance(rhs_val, ast.Name) and rhs_val.id in local_func_names)
                for tgt in targets:
                    if isinstance(tgt, ast.Attribute):
                        if (ft := _is_frozen_ref_expr(tgt.value)) is not None:
                            if tgt.attr.lower() in _ENGINE_PATCH_ATTRS or rhs_is_callable or ft in frozen_mod_refs:
                                file_findings.append(f"monkey-patches frozen target attribute '{ft}.{tgt.attr}'")
                    elif isinstance(tgt, ast.Subscript):
                        # e.g., engine.__dict__["rhs"] = ... or engine.PARAMS["beta"] = ... or PARAMS["beta"] *= 0.5
                        if (ft := _is_frozen_ref_expr(tgt.value)) is not None:
                            file_findings.append(f"mutates frozen container '{ft}[...]'")
                        elif isinstance(tgt.value, ast.Attribute) and (ft := _is_frozen_ref_expr(tgt.value.value)) is not None:
                            file_findings.append(f"mutates frozen module attribute '{ft}.{tgt.value.attr}[...]'")

        if file_findings:
            dedup = list(dict.fromkeys(file_findings))
            hits.append(f"{rel}: {'; '.join(dedup[:3])}")
        if file_warns:
            dedup_w = list(dict.fromkeys(file_warns))
            warn_hits.append(f"{rel}: {'; '.join(dedup_w[:2])}")

    metrics["post_freeze_bolton_hits"] = hits
    if warn_hits:
        warn.append(f"unfrozen Stage-2b driver advisory (inspect in math critic): {' | '.join(warn_hits[:3])}")
    if hits:
        hard.append(
            f"POST_FREEZE_BOLTON: unfrozen Stage-2b driver(s) inject post-freeze epidemiological bolt-on "
            f"outside frozen Stage-2a engine ({', '.join(frozen_engine_py[:3])}): {' | '.join(hits[:3])}"
        )
