"""Clean-room offline reproduction and host-run coupling probe verification."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from v3._verifier.common import (
    _FORBIDDEN_CACHE_EXTS,
    _SCEN_VALUE_COLS,
    _collect_prob_draw_counts,
    _load_csv_rows,
    _load_manifest_entries,
    _sha256,
    _to_float,
)


def _stage_cleanroom_workspace(
    app_dir: Path,
    tmp_root: Path,
    tmp_model: Path,
    tmp_data: Path,
    warn: list[str],
    metrics: dict[str, Any],
) -> None:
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
        entries, man_err = _load_manifest_entries(man_src)
        if not man_err and entries:
            for item in entries:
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



def _build_cleanroom_env(
    app_dir: Path,
    tmp_root: Path,
    tmp_model: Path,
    tmp_data: Path,
    tmp_out: Path,
    *,
    extra_pythonpath: str | None = None,
    forbidden_roots: Sequence[str | Path] | None = None,
) -> dict[str, str]:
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
    return env


def _verify_cleanroom_outputs_parity(
    app_dir: Path,
    orig_scen: Path,
    tmp_out: Path,
    repro_scen: Path,
    elapsed: float,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> tuple[list[dict[str, str]], Path]:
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

    return repro_rows, regen_cal_csv


def _run_cleanroom_coupling_probe(
    tmp_root: Path,
    tmp_model: Path,
    tmp_data: Path,
    env: dict[str, str],
    repro_rows: list[dict[str, str]],
    regen_cal_csv: Path,
    timeout_s: int,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
) -> None:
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
                    for k in (
                        "same_engine_verified",
                        "historical_intervention_present",
                        "max_rel_diff_zero_vs_observed",
                        "counterfactual_direction_ok",
                        "zero_ve_invariance_ok",
                        "zero_ve_max_rel_diff",
                        "zero_intervention_max_rel_diff",
                    )
                    if k in pobj
                }
                if pobj.get("same_engine_verified") is False:
                    hard.append("host-run v3_coupling_probe() reported same_engine_verified=False")
                if pobj.get("zero_ve_invariance_ok") is False:
                    hard.append(
                        "host-run v3_coupling_probe() reported zero_ve_invariance_ok=False "
                        "(zero-efficacy/zero-coverage intervention arm diverged from status quo)"
                    )
                for zv_k in ("zero_ve_max_rel_diff", "zero_intervention_max_rel_diff"):
                    if zv_k in pobj and pobj.get(zv_k) is not None:
                        zv_f = _to_float(pobj.get(zv_k))
                        if zv_f is None or not math.isfinite(zv_f) or zv_f < 0.0:
                            hard.append(
                                f"host-run v3_coupling_probe() reported invalid/negative {zv_k}={pobj.get(zv_k)!r} (must be finite >= 0)"
                            )
                        elif zv_f > 1e-4:
                            hard.append(
                                f"host-run v3_coupling_probe() failed zero-efficacy invariance: {zv_k}={zv_f:.4g} (>1e-4) "
                                f"(intervention arm alters baseline dynamics when efficacy/coverage=0)"
                            )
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
                sq_train = pobj.get("status_quo_train_modeled")
                sq_scen = pobj.get("status_quo_scenarios")
                int_scen = pobj.get("intervention_scenarios")
                has_train_map = isinstance(sq_train, dict) and bool(sq_train)
                has_scen_map = isinstance(sq_scen, dict) and bool(sq_scen)
                if pobj.get("same_engine_verified") is True and not has_train_map and not has_scen_map:
                    hard.append(
                        "host-run v3_coupling_probe() returned same_engine_verified=True without verifiable "
                        "status_quo_train_modeled or status_quo_scenarios outputs (literal stub probe rejected)"
                    )
                # Cross-check probe train predictions against clean-room calibration_fit.csv
                tr_chk = 0
                if has_train_map and regen_cal_csv.is_file():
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
                # Cross-check probe status-quo AND active intervention-arm outputs against clean-room scenarios.csv
                # (Preserve all scenario dimensions so multi-horizon/perspective rows never clobber each other!)
                sc_sq_chk = 0
                if has_scen_map or (isinstance(int_scen, dict) and bool(int_scen)):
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

                    def _verify_probe_scen_dict(pdict: dict[str, Any], key_name: str, metric_key: str) -> int:
                        sc_mism: list[str] = []
                        sc_chk = 0
                        for pk, pv in pdict.items():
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
                                if not any(abs(pf - rv) <= max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)) for rv in vals):
                                    sc_mism.append(f"{pk}: probe={pf:.4g} vs scenarios={vals[:3]}")
                        metrics[metric_key] = sc_chk
                        if sc_chk == 0:
                            warn.append(
                                f"host-run v3_coupling_probe() returned {key_name} keys matching 0 rows in "
                                f"scenarios.csv (use 'scenario|metric' or 'scenario|metric|<dims>' keys)"
                            )
                        elif sc_mism:
                            hard.append(
                                f"host-run v3_coupling_probe() {key_name} output diverged from scenarios.csv "
                                f"({len(sc_mism)}/{sc_chk} mismatched — disconnected policy layer suspected): {'; '.join(sc_mism[:3])}"
                            )
                        return sc_chk

                    if has_scen_map:
                        sc_sq_chk = _verify_probe_scen_dict(sq_scen, "status_quo_scenarios", "host_coupling_policy_checked")
                    if isinstance(int_scen, dict) and int_scen:
                        sq_arm_names = {str(k).split("|", 1)[0].strip().lower() for k in (sq_scen or {})}
                        int_arm_names = {str(k).split("|", 1)[0].strip().lower() for k in int_scen}
                        if sq_arm_names and int_arm_names <= sq_arm_names:
                            hard.append(
                                "host-run v3_coupling_probe() 'intervention_scenarios' contains only status-quo arm(s); "
                                "include an active non-baseline intervention scenario"
                            )
                        _verify_probe_scen_dict(int_scen, "intervention_scenarios", "host_coupling_intervention_checked")
                    elif len({str(r.get("scenario") or r.get("strategy") or "").strip() for r in repro_rows}) >= 2:
                        warn.append(
                            "host-run v3_coupling_probe() omitted 'intervention_scenarios' active-arm parity map; "
                            "include at least one active intervention arm and 'zero_ve_max_rel_diff' for full coupling verification"
                        )
                if pobj.get("same_engine_verified") is True and (has_train_map or has_scen_map) and (tr_chk + sc_sq_chk) == 0:
                    hard.append(
                        "host-run v3_coupling_probe() matched 0 rows in calibration_fit.csv and scenarios.csv "
                        "(unverifiable probe keys rejected — use 'metric|stratum|period' and 'scenario|metric' keys)"
                    )
        except Exception as exc:
            hard.append(f"host-run v3_coupling_probe() error: {exc}")



def _check_cleanroom_sensitivity_parity(
    app_dir: Path,
    tmp_out: Path,
    hard: list[str],
) -> None:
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

        _stage_cleanroom_workspace(app_dir, tmp_root, tmp_model, tmp_data, warn, metrics)
        env = _build_cleanroom_env(
            app_dir, tmp_root, tmp_model, tmp_data, tmp_out,
            extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots,
        )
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

        repro_rows, regen_cal_csv = _verify_cleanroom_outputs_parity(
            app_dir, orig_scen, tmp_out, repro_scen, elapsed, hard, warn, metrics,
        )
        _run_cleanroom_coupling_probe(
            tmp_root, tmp_model, tmp_data, env, repro_rows, regen_cal_csv, timeout_s, hard, warn, metrics,
        )
        _check_cleanroom_sensitivity_parity(app_dir, tmp_out, hard)
