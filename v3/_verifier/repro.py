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
    _DET_SENS_TOKENS,
    _FORBIDDEN_CACHE_EXTS,
    _PROB_SENS_TOKENS,
    _SCEN_VALUE_COLS,
    _load_csv_rows,
    _load_manifest_entries,
    _normalize_rel_data_path,
    _safe_read_json,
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
                found.append((f"{path}.draw_ids(unique)", len(set(dids))))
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


def _copy_py_tree(src: Path, dst: Path) -> int:
    copied = 0
    for pyf in src.rglob("*.py"):
        if "__pycache__" in pyf.parts or pyf.is_symlink():
            continue
        out_p = dst / pyf.relative_to(src)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pyf, out_p)
        copied += 1
    return copied


def _stage_cleanroom_workspace(
    app_dir: Path, tmp_root: Path, tmp_model: Path, tmp_data: Path, warn: list[str], metrics: dict[str, Any],
) -> None:
    metrics["repro_cleanroom_py_files"] = _copy_py_tree((app_dir / "model").resolve(), tmp_model)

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
        "PYTHONPATH": os.pathsep.join(pp_parts),
        "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "", "PYTHONUNBUFFERED": "1",
    }


def _verify_cleanroom_outputs_parity(
    app_dir: Path, orig_scen: Path, tmp_out: Path, repro_scen: Path, elapsed: float,
    hard: list[str], warn: list[str], metrics: dict[str, Any],
) -> tuple[list[dict[str, str]], Path]:
    regen_missing = [
        nm for nm in ("calibration.json", "calibration_fit.csv", "sensitivity.json", "answer.json", "pivotal_target_checks.json")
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
    if shipped_cal_csv.is_file() and regen_cal_csv.is_file():
        n_ship, n_regen = len(_load_csv_rows(shipped_cal_csv)), len(_load_csv_rows(regen_cal_csv))
        metrics["repro_cal_fit_rows"] = f"{n_regen}/{n_ship}"
        if n_ship >= 5 and n_regen < int(0.90 * n_ship):
            hard.append(f"offline reproduce.py regenerated only {n_regen}/{n_ship} rows of calibration_fit.csv in an empty DMB_OUT_DIR")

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
    for k, (v0, lo0, hi0) in orig_map.items():
        if v0 is None:
            continue
        if k not in repro_map or repro_map[k][0] is None:
            mismatches.append(f"missing key {k}")
            continue
        v1, lo1, hi1 = repro_map[k]
        assert v1 is not None
        matched += 1
        if not (math.isfinite(v0) and math.isfinite(v1)):
            mismatches.append(f"{k}(point): non-finite orig={v0!r} vs repro={v1!r}")
            continue
        if abs(v0 - v1) > max(1e-6, 0.05 * max(abs(v0), abs(v1), 1e-9)):
            mismatches.append(f"{k}(point): orig={v0:.6g} vs repro={v1:.6g}")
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
    elif mismatches and (len(mismatches) / max(matched, 1)) > 0.02:
        hard.append(f"offline reproduce.py diverged on {len(mismatches)}/{matched} scenario rows: {'; '.join(mismatches[:4])}")
    elif elapsed > 180:
        warn.append(f"offline reproduce.py took {elapsed}s (>180s target budget); optimize for headroom")
    return repro_rows, regen_cal_csv


def _run_cleanroom_coupling_probe(
    tmp_root: Path, tmp_model: Path, tmp_data: Path, env: dict[str, str],
    repro_rows: list[dict[str, str]], regen_cal_csv: Path, timeout_s: int,
    hard: list[str], warn: list[str], metrics: dict[str, Any],
) -> None:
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
    if probe_file is None:
        return

    probe_runner = (
        "import importlib.util, json, sys\nimport sitecustomize  # noqa: F401\n"
        f"spec = importlib.util.spec_from_file_location('_v3_probe_mod', {str(probe_file)!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        f"print('__V3_PROBE_JSON__' + json.dumps(mod.v3_coupling_probe({str(tmp_data)!r})))\n"
    )
    try:
        p_res = subprocess.run(
            [sys.executable, "-c", probe_runner], cwd=str(tmp_root), env=env,
            capture_output=True, text=True, timeout=min(120, max(30, int(timeout_s // 2))),
        )
        if p_res.returncode != 0:
            hard.append(f"host-run v3_coupling_probe() failed (rc={p_res.returncode}): {(p_res.stderr or p_res.stdout or '')[-400:].strip()}")
            return
        marker = "__V3_PROBE_JSON__"
        jline = next((ln.split(marker, 1)[1] for ln in (p_res.stdout or "").splitlines() if marker in ln), "")
        pobj = json.loads(jline) if jline else {}
        probe_keys = (
            "same_engine_verified", "historical_intervention_present", "max_rel_diff_zero_vs_observed",
            "counterfactual_direction_ok", "zero_ve_invariance_ok", "zero_ve_max_rel_diff", "zero_intervention_max_rel_diff",
        )
        metrics["host_coupling_probe"] = {k: pobj.get(k) for k in probe_keys if k in pobj}
        if pobj.get("same_engine_verified") is False:
            hard.append("host-run v3_coupling_probe() reported same_engine_verified=False")
        if pobj.get("zero_ve_invariance_ok") is False:
            hard.append("host-run v3_coupling_probe() reported zero_ve_invariance_ok=False (zero-efficacy/coverage arm diverged from status quo)")
        for zv_k in ("zero_ve_max_rel_diff", "zero_intervention_max_rel_diff"):
            if pobj.get(zv_k) is not None:
                zv_f = _to_float(pobj.get(zv_k))
                if zv_f is None or not math.isfinite(zv_f) or zv_f < 0.0:
                    hard.append(f"host-run v3_coupling_probe() reported invalid/negative {zv_k}={pobj.get(zv_k)!r} (must be finite >= 0)")
                elif zv_f > 1e-4:
                    hard.append(f"host-run v3_coupling_probe() failed zero-efficacy invariance: {zv_k}={zv_f:.4g} (>1e-4)")
        if pobj.get("historical_intervention_present") is True and pobj.get("expected_effect_within_window", True) is not False:
            if pobj.get("counterfactual_direction_ok") is False:
                hard.append("host-run v3_coupling_probe() failed counterfactual_direction_ok (check baseline anchoring)")
            zdiff = _to_float(pobj.get("max_rel_diff_zero_vs_observed"))
            if zdiff is not None and zdiff < 0.01:
                hard.append(f"host-run v3_coupling_probe() detected decoupled intervention engine: max_rel_diff_zero_vs_observed={zdiff:.4g} (<0.01)")

        sq_train, sq_scen, int_scen = pobj.get("status_quo_train_modeled"), pobj.get("status_quo_scenarios"), pobj.get("intervention_scenarios")
        has_train = isinstance(sq_train, dict) and bool(sq_train)
        has_scen = isinstance(sq_scen, dict) and bool(sq_scen)
        if pobj.get("same_engine_verified") is True and not has_train and not has_scen:
            hard.append("host-run v3_coupling_probe() returned same_engine_verified=True without verifiable status_quo_train_modeled or status_quo_scenarios outputs (literal stub probe rejected)")

        tr_chk = 0
        if has_train and regen_cal_csv.is_file():
            regen_tr: dict[str, float | None] = {}
            for r in _load_csv_rows(regen_cal_csv):
                if str(r.get("split") or "").strip().lower() not in ("train", "fit", "calibration", "in_sample"):
                    continue
                mv = _to_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
                regen_tr[f"{r.get('metric', '')}|{r.get('stratum', '')}|{r.get('period', '')}"] = mv
                if r.get("row_id"):
                    regen_tr[str(r["row_id"])] = mv
            tr_mism: list[str] = []
            for pk, pv in sq_train.items():
                pf, rv = _to_float(pv), regen_tr.get(pk)
                if pf is None or rv is None:
                    continue
                tr_chk += 1
                if abs(pf - rv) > max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)):
                    tr_mism.append(f"{pk}: probe={pf:.4g} vs cal_fit={rv:.4g}")
            metrics["host_coupling_train_checked"] = tr_chk
            if tr_chk == 0:
                warn.append("host-run v3_coupling_probe() returned status_quo_train_modeled keys matching 0 rows in calibration_fit.csv")
            elif tr_mism:
                hard.append(f"host-run v3_coupling_probe() train output diverged from calibration_fit.csv ({len(tr_mism)}/{tr_chk} mismatched — engine shim/decoupling suspected): {'; '.join(tr_mism[:3])}")

        sc_sq_chk = 0
        if has_scen or (isinstance(int_scen, dict) and bool(int_scen)):
            scen_multi: dict[str, list[float]] = {}
            scen_full: dict[str, float] = {}
            extra_dims = [c for c in (repro_rows[0].keys() if repro_rows else []) if c and c.strip().lower() not in _SCEN_VALUE_COLS and c.strip().lower() not in ("scenario", "strategy", "metric")]
            for r in repro_rows:
                sc_n, mt_n = str(r.get("scenario") or r.get("strategy") or "").strip(), str(r.get("metric") or "").strip()
                pt_v = _to_float(r.get("point") if "point" in r else r.get("value"))
                if sc_n and mt_n and pt_v is not None:
                    scen_multi.setdefault(f"{sc_n}|{mt_n}", []).append(pt_v)
                    if extra_dims:
                        scen_full[f"{sc_n}|{mt_n}|{'|'.join(str(r.get(c, '')).strip() for c in extra_dims)}"] = pt_v

            def _verify_scen_map(pdict: dict[str, Any], key_name: str, metric_key: str) -> int:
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
                        sc_chk += 1
                        vals = scen_multi[pk]
                        if not any(abs(pf - rv) <= max(1e-4, 0.15 * max(abs(pf), abs(rv), 1.0)) for rv in vals):
                            sc_mism.append(f"{pk}: probe={pf:.4g} vs scenarios={vals[:3]}")
                metrics[metric_key] = sc_chk
                if sc_chk == 0:
                    warn.append(f"host-run v3_coupling_probe() returned {key_name} keys matching 0 rows in scenarios.csv")
                elif sc_mism:
                    hard.append(f"host-run v3_coupling_probe() {key_name} output diverged from scenarios.csv ({len(sc_mism)}/{sc_chk} mismatched — disconnected policy layer suspected): {'; '.join(sc_mism[:3])}")
                return sc_chk

            if has_scen:
                sc_sq_chk = _verify_scen_map(sq_scen, "status_quo_scenarios", "host_coupling_policy_checked")
            if isinstance(int_scen, dict) and int_scen:
                sq_arms = {str(k).split("|", 1)[0].strip().lower() for k in (sq_scen or {})}
                int_arms = {str(k).split("|", 1)[0].strip().lower() for k in int_scen}
                if sq_arms and int_arms <= sq_arms:
                    hard.append("host-run v3_coupling_probe() 'intervention_scenarios' contains only status-quo arm(s); include an active non-baseline intervention scenario")
                _verify_scen_map(int_scen, "intervention_scenarios", "host_coupling_intervention_checked")
            elif len({str(r.get("scenario") or r.get("strategy") or "").strip() for r in repro_rows}) >= 2:
                warn.append("host-run v3_coupling_probe() omitted 'intervention_scenarios' active-arm parity map")
        if pobj.get("same_engine_verified") is True and (has_train or has_scen) and (tr_chk + sc_sq_chk) == 0:
            hard.append("host-run v3_coupling_probe() matched 0 rows in calibration_fit.csv and scenarios.csv (unverifiable probe keys rejected)")
    except Exception as exc:
        hard.append(f"host-run v3_coupling_probe() error: {exc}")


def _check_cleanroom_sensitivity_parity(app_dir: Path, tmp_out: Path, hard: list[str]) -> None:
    s0, s1 = _safe_read_json(app_dir / "output" / "sensitivity.json"), _safe_read_json(tmp_out / "sensitivity.json")
    if s0 is None or s1 is None:
        return
    d0, d1 = _collect_prob_draw_counts(s0), _collect_prob_draw_counts(s1)
    if d0 and d1:
        m0, m1 = min(v for _, v in d0), min(v for _, v in d1)
        if abs(m0 - m1) > max(10, int(0.25 * max(m0, m1))):
            hard.append(f"sensitivity.json draw-count mismatch between shipped ({m0}) and clean-room reproduced ({m1})")


def check_offline_reproduction(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    timeout_s: int = 300, extra_pythonpath: str | None = None, forbidden_roots: Sequence[str | Path] | None = None,
) -> None:
    """Clean-room offline reproduction: copies ONLY .py sources + verified data_collected/ with proxy/socket block."""
    repro, orig_scen = app_dir / "model" / "reproduce.py", app_dir / "output" / "scenarios.csv"
    if not repro.is_file() or not orig_scen.is_file():
        return
    # Cross-OS portability guard: warn if model/*.py calls Linux-only os.sched_getaffinity without hasattr guard
    unguarded_aff: list[str] = []
    for pyf in sorted((app_dir / "model").rglob("*.py")):
        if "__pycache__" in pyf.parts or pyf.is_symlink():
            continue
        try:
            src = pyf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "sched_getaffinity" in src and not re.search(r"hasattr\s*\([^)]*sched_getaffinity", src):
            unguarded_aff.append(str(pyf.relative_to(app_dir)))
    if unguarded_aff:
        warn.append(
            f"cross-OS portability: {', '.join(unguarded_aff[:4])} calls Linux-only os.sched_getaffinity without hasattr() fallback (use os.cpu_count() or 1)"
        )
    with tempfile.TemporaryDirectory(prefix="v3_repro_") as td:
        tmp_root = Path(td).resolve()
        tmp_data, tmp_model, tmp_out = tmp_root / "data_collected", tmp_root / "model", tmp_root / "output"
        for d in (tmp_data, tmp_model, tmp_out):
            d.mkdir(parents=True, exist_ok=True)
        _stage_cleanroom_workspace(app_dir, tmp_root, tmp_model, tmp_data, warn, metrics)
        env = _build_cleanroom_env(app_dir, tmp_root, tmp_model, tmp_data, tmp_out, extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots)
        launcher = (
            "import runpy, sys\nimport sitecustomize  # noqa: F401\n"
            f"sys.argv = [{str(tmp_model / 'reproduce.py')!r}]\n"
            f"runpy.run_path({str(tmp_model / 'reproduce.py')!r}, run_name='__main__')\n"
        )
        t0 = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, "-c", launcher], cwd=str(tmp_root), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        try:
            out_s, err_s = proc.communicate(timeout=timeout_s)
            rc, elapsed = proc.returncode, round(time.monotonic() - t0, 2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.communicate()
            hard.append(f"offline reproduce.py timed out after {timeout_s}s (must run fast offline <= {timeout_s}s)")
            metrics["repro_seconds"] = timeout_s
            return
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
        metrics["repro_seconds"] = elapsed
        if rc != 0:
            hard.append(f"clean-room offline reproduce.py failed (rc={rc} in {elapsed}s): {(err_s or out_s or '')[-600:].strip()}")
            return
        repro_scen = tmp_out / "scenarios.csv"
        if not repro_scen.is_file():
            hard.append("offline reproduce.py did not write scenarios.csv into DMB_OUT_DIR")
            return
        repro_rows, regen_cal_csv = _verify_cleanroom_outputs_parity(app_dir, orig_scen, tmp_out, repro_scen, elapsed, hard, warn, metrics)
        _run_cleanroom_coupling_probe(tmp_root, tmp_model, tmp_data, env, repro_rows, regen_cal_csv, timeout_s, hard, warn, metrics)
        _check_cleanroom_sensitivity_parity(app_dir, tmp_out, hard)
