"""Physical pre-access holdout vault, SHA-256 freeze, one-shot scorer, and release boundary."""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import math
import operator
import os
import re
import shutil
import signal
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

OPS: dict[str, Any] = {
    ">=": operator.ge, "ge": operator.ge, ">": operator.gt, "gt": operator.gt,
    "<=": operator.le, "le": operator.le, "<": operator.lt, "lt": operator.lt,
    "==": operator.eq, "eq": operator.eq, "!=": operator.ne, "ne": operator.ne,
}
SAFE_DESCRIPTOR_COLS = frozenset({
    "year", "month", "week", "date", "period", "endpoint", "metric", "stratum",
    "region", "arm", "group", "age_group", "sex", "product", "item", "trial_id",
})
OUTCOME_COL_RE = re.compile(r"(cases|deaths|estimate|effect|rate|positivity|result|outcome|conclusion|value)", re.I)
NON_TARGET_NUM_COLS = frozenset({"year", "month", "week", "period", "ci_low", "ci_high", "p_value"})
WITHHELD_ALLOW_ANSWER_KEYS = frozenset({
    "decision", "policy_recommendation", "headline_icer", "holdout_looks", "withheld_reasons",
    "external_validation", "mismatch", "model_free_facts", "priority_data",
    "scope_declarations", "quarantined_figures_location", "summary", "next_steps",
})
WITHHELD_ALLOW_OUTPUT_FILES = frozenset({
    "holdout_seal_audit.json", "answer.json", "calibration.json", "calibration_fit.csv",
    "forecast.csv", "sensitivity.json", "report.md", "publication_brief.md",
    "critic_audit.json", "critic_rebuttals.json", "model_spec.yaml", "bibliography.json",
})
WITHHELD_FORBIDDEN_NESTED = frozenset({
    "recommended_strategy", "optimal_strategy", "headline_strategy",
    "headline_icer", "headline_cost_effectiveness", "adopt_strategy", "preferred_strategy",
})
FREEZE_REL_PATHS = ["model", "policy", "output/forecast.csv", "output/calibration_fit.csv"]
EMPTY_METRICS: dict[str, Any] = {"n_rows": 0, "wape": None, "naive_wape": None, "coverage_95": None, "wis": None, "per_series": {}}


class VaultError(RuntimeError):
    """Raised on any custody, seal, symlink, overlap, tamper, or duplicate-unlock breach."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _norm_row_key(val: Any) -> str:
    s = "" if val is None else str(val).strip()
    fv = _to_float(s)
    return str(int(fv)) if (fv is not None and fv.is_integer()) else s


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")


def load_json_dict(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file() or path.is_symlink():
        return None, f"missing or symlinked {path.name}"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except Exception as exc:
        return None, f"invalid {path.name}: {exc}"
    return (obj, None) if isinstance(obj, dict) else (None, f"{path.name} root must be a JSON object")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _reject_symlink(path: Path, root: Path | None = None) -> Path:
    if path.is_symlink():
        raise VaultError(f"Symlink refused in custody path: {path}")
    res = path.resolve()
    if root is not None and not res.is_relative_to(root.resolve()):
        raise VaultError(f"Path escapes custody root {root}: {path}")
    return res


def assert_disjoint_dirs(*dirs: Path) -> None:
    resolved = [d.resolve() for d in dirs]
    for i, a in enumerate(resolved):
        for b in resolved[i + 1 :]:
            if a == b or a in b.parents or b in a.parents:
                raise VaultError(f"Custody directories must not overlap: {a} vs {b}")


def offline_env(home_dir: Path, data_dir: Path, out_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"), "HOME": str(home_dir),
        "PYTHONUNBUFFERED": "1", "DMB_OFFLINE": "1", "DMB_DATA_DIR": str(data_dir), "DMB_OUT_DIR": str(out_dir),
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
        "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
    }
    if extra:
        env.update(extra)
    return env


def run_bounded_py(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> tuple[int, str, str, bool]:
    """Run a child Python command in its own process group with guaranteed PG kill and bounded output."""
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode or 0)
    except subprocess.TimeoutExpired:
        timed_out, rc = True, 124
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except OSError:
                pass
        out, err = proc.communicate()
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except OSError:
                pass
    return rc, (out or "")[-8000:], (err or "")[-8000:], timed_out


def copy_validated_tree(src: Path, dst: Path) -> None:
    """Copy a directory tree while refusing any symlinks or escaping paths."""
    src_root = _reject_symlink(src)
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_root.rglob("*")):
        if "__pycache__" in item.parts or item.suffix == ".pyc" or ".critic_tests" in item.parts:
            continue
        _reject_symlink(item, src_root)
        target = dst / item.relative_to(src_root)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        rdr = csv.DictReader(fh)
        return list(rdr.fieldnames or []), list(rdr)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _hash_tree(root: Path, rel_paths: list[str]) -> dict[str, str]:
    out, root_res = {}, root.resolve()
    for rel in rel_paths:
        target = root / rel
        if not target.exists() and not target.is_symlink():
            continue
        _reject_symlink(target, root_res)
        files = [target] if target.is_file() else [
            c for c in sorted(target.rglob("*")) if "__pycache__" not in c.parts and c.suffix != ".pyc"
        ]
        for f in files:
            _reject_symlink(f, root_res)
            if f.is_file():
                out[f.relative_to(root).as_posix()] = _sha256_file(f)
    return out


def _matches_rule(raw_val: str, op_name: str, target: Any) -> bool:
    op = str(op_name or "").strip().lower()
    if op in ("in", "not_in", "notin"):
        hit = str(raw_val).strip() in [str(x) for x in (target if isinstance(target, list) else [target])]
        return hit if op == "in" else not hit
    fn = OPS.get(op)
    if fn is None:
        raise VaultError(f"Unsupported seal operator: {op_name!r}")
    fv, tv = _to_float(raw_val), _to_float(target)
    if fv is not None and tv is not None:
        return bool(fn(fv, tv))
    if (fv is None) != (tv is None):
        raise VaultError(f"Mixed numeric/non-numeric seal comparison: {raw_val!r} {op_name} {target!r}")
    if op in (">=", "ge", ">", "gt", "<=", "le", "<", "lt") and ("/" in raw_val or "/" in str(target)):
        raise VaultError(f"Non-ISO slash date string in ordered seal rule: {raw_val!r} {op_name} {target!r}")
    return bool(fn(str(raw_val).strip(), str(target).strip()))


def _numeric_cols(fieldnames: list[str], rows: list[dict[str, str]], skip: set[str]) -> list[str]:
    return [
        c for c in fieldnames if c not in skip and c.lower() not in NON_TARGET_NUM_COLS
        and (vals := [_to_float(r.get(c)) for r in rows if str(r.get(c) or "").strip()])
        and all(v is not None for v in vals)
    ]


def _guard_fresh_vault(vault_dir: Path, app_dir: Path | None = None) -> None:
    if (vault_dir / ".unlocked").exists():
        raise VaultError(f"Vault already unlocked; re-initialization refused: {vault_dir}")
    if app_dir is not None and (app_dir / "output" / "holdout_seal_audit.json").exists():
        raise VaultError(f"Workspace already contains holdout_seal_audit.json: {app_dir}")


def _safe_index_cols(fnames: list[str], exclude: set[str]) -> list[str]:
    return [c for c in fnames if c not in exclude and c.lower() in SAFE_DESCRIPTOR_COLS and not OUTCOME_COL_RE.search(c)]


def apply_pre_access_seal(
    local_data_dir: Path, seal_yaml: Path, visible_dst: Path, vault_dir: Path, *, workspace_dir: Path | None = None,
) -> dict[str, Any]:
    """Physically partition local_data into visible_dst and private vault_dir; fail closed on any gap."""
    assert_disjoint_dirs(local_data_dir, visible_dst, vault_dir)
    if workspace_dir is not None:
        assert_disjoint_dirs(local_data_dir, workspace_dir, vault_dir)
    _guard_fresh_vault(vault_dir, workspace_dir)
    src_root = _reject_symlink(local_data_dir)
    if not src_root.is_dir():
        raise VaultError(f"local_data_dir missing: {local_data_dir}")
    cfg = yaml.safe_load(_reject_symlink(seal_yaml).read_text(encoding="utf-8")) or {}
    cfg = cfg.get("holdout_seal", cfg) if isinstance(cfg, dict) else None
    if not isinstance(cfg, dict):
        raise VaultError(f"Invalid seal YAML mapping: {seal_yaml}")
    rules = list(cfg.get("rules") or [])
    withhold = [str(x).strip() for x in (cfg.get("withhold_files") or []) if str(x).strip()]
    if not rules and not withhold:
        raise VaultError("Seal YAML must specify at least one rule or withhold_files entry")

    sealed_dir = vault_dir / "sealed_files"
    for d in (visible_dst, sealed_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(vault_dir, 0o700)

    entries = sorted(p for p in src_root.iterdir() if not p.name.startswith("."))
    for p in entries:
        _reject_symlink(p, src_root)
        if p.is_dir():
            raise VaultError(f"Unexpected subdirectory in sealed local_data_dir: {p.name}")
    rule_row_hits, wh_hits = [0] * len(rules), [0] * len(withhold)
    index_rows, targets, last_vis = [], {}, {}

    for fpath in (p for p in entries if p.is_file()):
        name = fpath.name
        matched_wh = [i for i, pat in enumerate(withhold) if fnmatch.fnmatch(name, pat)]
        matched_rules = [] if matched_wh else [
            (i, rl) for i, rl in enumerate(rules) if fnmatch.fnmatch(name, str(rl.get("glob") or "").strip())
        ]
        if not matched_wh and not matched_rules:
            shutil.copy2(fpath, visible_dst / name)
            continue
        fnames, all_rows = _read_csv(fpath)
        if "_orig_row" in fnames:
            raise VaultError(f"Reserved column _orig_row present in {name}")
        if matched_wh:
            for i in matched_wh:
                wh_hits[i] += 1
            cand_cols = ["estimate"] if "estimate" in fnames else _numeric_cols(fnames, all_rows, set())
            if not all_rows or not cand_cols:
                raise VaultError(f"Withheld file {name} has zero rows or numeric target columns")
            shutil.copy2(fpath, sealed_dir / name)
            has_ci = "ci_low" in fnames and "ci_high" in fnames
            ci_col = "estimate" if "estimate" in cand_cols else (cand_cols[0] if len(cand_cols) == 1 else None)
            safe_cols = _safe_index_cols(fnames, set(cand_cols) | {"ci_low", "ci_high", "p_value"})
            targets[name] = {
                "role": "trial", "rows": [str(i) for i in range(len(all_rows))], "columns": cand_cols,
                "obs_ci_target": ci_col if has_ci else None,
                "obs_lo_col": "ci_low" if has_ci else None, "obs_hi_col": "ci_high" if has_ci else None,
            }
            index_rows.extend({
                "file": name, "row": str(idx), "role": "trial",
                "key_summary": ";".join(f"{k}={r.get(k, '')}" for k in safe_cols), "columns": ",".join(cand_cols),
            } for idx, r in enumerate(all_rows))
            continue

        for _, rl in matched_rules:
            if str(rl.get("column") or "") not in fnames:
                raise VaultError(f"Seal rule column {rl.get('column')!r} missing in {name}")
        vis_rows, hid_rows = [], []
        for idx, row in enumerate(all_rows):
            matched_here = [
                i for i, rl in matched_rules
                if _matches_rule(str(row.get(str(rl["column"]), "")), str(rl["op"]), rl["value"])
            ]
            if matched_here:
                for i in matched_here:
                    rule_row_hits[i] += 1
                hid_rows.append((idx, row))
            else:
                vis_rows.append(row)
        if not vis_rows or not hid_rows:
            raise VaultError(f"Empty seal partition for {name}: visible={len(vis_rows)}, sealed={len(hid_rows)}")
        _write_csv(visible_dst / name, fnames, vis_rows)
        _write_csv(sealed_dir / name, ["_orig_row"] + fnames, [{"_orig_row": i, **r} for i, r in hid_rows])
        rule_cols = {str(rl["column"]) for _, rl in matched_rules}
        safe_cols = _safe_index_cols(fnames, set())
        stratum_cols = [c for c in safe_cols if c not in rule_cols]
        num_cols = _numeric_cols(fnames, vis_rows, set(safe_cols) | rule_cols)
        if not num_cols:
            raise VaultError(f"Sealed holdout file {name} has zero numeric target columns")
        lv_map: dict[str, dict[str, float | None]] = {}
        for r in vis_rows:
            b = lv_map.setdefault("|".join(str(r.get(c) or "").strip() for c in stratum_cols), {})
            b.update({c: v for c in num_cols if (v := _to_float(r.get(c))) is not None})
        last_vis[name] = lv_map
        targets[name] = {"role": "holdout", "rows": [str(i) for i, _ in hid_rows], "columns": num_cols, "stratum_cols": stratum_cols}
        index_rows.extend({
            "file": name, "row": str(idx), "role": "holdout",
            "key_summary": ";".join(f"{k}={r.get(k, '')}" for k in safe_cols), "columns": ",".join(num_cols),
        } for idx, r in hid_rows)

    if any(h == 0 for h in rule_row_hits) or any(h == 0 for h in wh_hits):
        bad_r = [rules[i] for i, h in enumerate(rule_row_hits) if h == 0]
        bad_w = [withhold[i] for i, h in enumerate(wh_hits) if h == 0]
        raise VaultError(f"Unmatched seal rule(s)/withhold_files: rules={bad_r}, withhold={bad_w}")
    _write_csv(visible_dst / "vault_index.csv", ["file", "row", "role", "key_summary", "columns"], index_rows)
    state = {"seal_mode": "pre_access", "seal_isolation": "same_uid_directory_separation",
             "sealed_at": _utc_now(), "targets": targets, "last_visible": last_vis}
    write_json(vault_dir / "vault_state.json", state)
    return state


def init_public_retrospective_vault(vault_dir: Path, workspace_dir: Path | None = None) -> dict[str, Any]:
    if workspace_dir is not None:
        assert_disjoint_dirs(workspace_dir, vault_dir)
    _guard_fresh_vault(vault_dir, workspace_dir)
    vault_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(vault_dir, 0o700)
    state = {"seal_mode": "public_retrospective", "seal_isolation": "none", "sealed_at": _utc_now(), "targets": {}}
    write_json(vault_dir / "vault_state.json", state)
    return state


def freeze_bundle(app_dir: Path, vault_dir: Path) -> dict[str, Any]:
    if (vault_dir / ".unlocked").exists():
        raise VaultError("Cannot re-freeze after holdout has been unlocked")
    hashes = _hash_tree(app_dir, FREEZE_REL_PATHS)
    if not any(k.startswith("model/") for k in hashes):
        raise VaultError(f"Cannot freeze empty model/ directory in {app_dir}")
    snap_dir = vault_dir / "frozen_snapshot"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    for rel in hashes:
        dst = snap_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(app_dir / rel, dst)
    receipt = {"frozen_at": _utc_now(), "hashes": hashes}
    write_json(vault_dir / "freeze_receipt.json", receipt)
    return receipt


def check_freeze_unchanged(app_dir: Path, vault_dir: Path) -> dict[str, str]:
    rec, err = load_json_dict(vault_dir / "freeze_receipt.json")
    if err or rec is None:
        raise VaultError("Missing freeze_receipt.json; freeze_bundle() must run before unlock")
    expected: dict[str, str] = rec.get("hashes") or {}
    actual = _hash_tree(app_dir, FREEZE_REL_PATHS)
    if actual != expected:
        changed = sorted((set(actual) ^ set(expected)) | {k for k in actual if actual.get(k) != expected.get(k)})
        raise VaultError(f"Frozen bundle tampered after freeze: {changed[:10]}")
    return expected


def _score_one_series(pairs: list[tuple[float, float, float | None, float | None, float | None]]) -> dict[str, Any]:
    od = sum(abs(o) for o, _, _, _, _ in pairs)
    wape = sum(abs(o - p) for o, p, _, _, _ in pairs) / (od if od > 1e-12 else len(pairs))
    paired = [(o, p, nv) for o, p, _, _, nv in pairs if nv is not None]
    nd = sum(abs(o) for o, _, _ in paired)
    naive_wape = (sum(abs(o - nv) for o, _, nv in paired) / (nd if nd > 1e-12 else len(paired))) if paired else None
    paired_wape = (sum(abs(o - p) for o, p, _ in paired) / (nd if nd > 1e-12 else len(paired))) if paired else wape
    ci = [(o, lo, hi) for o, _, lo, hi, _ in pairs if lo is not None and hi is not None and lo <= hi]
    cov95 = sum(1 for o, lo, hi in ci if lo <= o <= hi) / len(ci) if ci else None
    cd = sum(abs(o) for o, _, _ in ci)
    wsum = sum((hi - lo) + 40.0 * (max(lo - o, 0.0) + max(o - hi, 0.0)) for o, lo, hi in ci)
    wis = (wsum / (cd if cd > 1e-12 else len(ci))) if ci else None
    return {
        "n_rows": len(pairs), "wape": round(wape, 4), "paired_wape": round(paired_wape, 4),
        "naive_wape": round(naive_wape, 4) if naive_wape is not None else None,
        "coverage_95": round(cov95, 4) if cov95 is not None else None,
        "wis": round(wis, 4) if wis is not None else None,
    }


def _aggregate_series(series_map: dict[str, list[tuple[float, float, float | None, float | None, float | None]]]) -> dict[str, Any]:
    per_s = {k: _score_one_series(v) for k, v in sorted(series_map.items()) if v}
    if not per_s:
        return dict(EMPTY_METRICS)
    worst = max(per_s.values(), key=lambda m: float(m["wape"]))
    covs = [m["coverage_95"] for m in per_s.values() if m["coverage_95"] is not None]
    wiss = [m["wis"] for m in per_s.values() if m["wis"] is not None]
    return {
        "n_rows": sum(m["n_rows"] for m in per_s.values()), "wape": worst["wape"],
        "naive_wape": worst["naive_wape"],
        "coverage_95": round(sum(covs) / len(covs), 4) if covs else None,
        "wis": round(sum(wiss) / len(wiss), 4) if wiss else None, "per_series": per_s,
    }


def _score_public_calibration_fit(app_dir: Path) -> dict[str, Any]:
    cal_csv = app_dir / "output" / "calibration_fit.csv"
    if not cal_csv.is_file():
        return dict(EMPTY_METRICS)
    _, rows = _read_csv(cal_csv)
    rows.sort(key=lambda r: (str(r.get("stratum") or ""), str(r.get("metric") or ""), str(r.get("period") or "")))
    last_train: dict[tuple[str, str], float] = {}
    series_map: dict[str, list[tuple[float, float, float | None, float | None, float | None]]] = {}
    for r in rows:
        sp, key = str(r.get("split") or "").strip().lower(), (str(r.get("stratum") or ""), str(r.get("metric") or ""))
        obs, mod = _to_float(r.get("observed")), _to_float(r.get("modeled"))
        if obs is None:
            continue
        if sp in ("train", "training", "fit", "calibration", ""):
            last_train[key] = obs
        elif sp in ("val", "validation", "holdout", "test") and mod is not None:
            skey = f"{key[0]}:{key[1]}" if key[0] else (key[1] or "series")
            series_map.setdefault(skey, []).append((obs, mod, _to_float(r.get("ci_low")), _to_float(r.get("ci_high")), last_train.get(key)))
    return _aggregate_series(series_map)


def _validate_forecast_rows(fc_path: Path, targets_cfg: dict[str, Any]) -> list[dict[str, str]]:
    if not fc_path.is_file() or fc_path.is_symlink():
        raise VaultError("Missing required pre-unlock output/forecast.csv (refused before consuming look)")
    _, fc_rows = _read_csv(fc_path)
    seen: set[tuple[str, str, str]] = set()
    for fr in fc_rows:
        fn, rk, col = str(fr.get("file") or "").strip(), _norm_row_key(fr.get("row")), str(fr.get("column") or "").strip()
        spec = targets_cfg.get(fn)
        if spec is None or col not in (spec.get("columns") or []):
            continue
        if (k3 := (fn, rk, col)) in seen:
            raise VaultError(f"Duplicate forecast row for {k3} (refused before consuming look)")
        seen.add(k3)
    return fc_rows


def _unlock_pre_access(
    fc_rows: list[dict[str, str]], vault_dir: Path, state: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], int]:
    targets_cfg: dict[str, Any] = state.get("targets") or {}
    last_vis: dict[str, dict[str, dict[str, float | None]]] = state.get("last_visible") or {}
    tables = {
        p.name: {_norm_row_key(r.get("_orig_row", i)): r for i, r in enumerate(_read_csv(p)[1])}
        for p in sorted((vault_dir / "sealed_files").iterdir()) if p.is_file()
    }
    scored_triples: set[tuple[str, str, str]] = set()
    series_map: dict[str, list[tuple[float, float, float | None, float | None, float | None]]] = {}
    trial_results, invalid_intervals = [], 0

    for fr in fc_rows:
        fname, rkey, col = str(fr.get("file") or "").strip(), _norm_row_key(fr.get("row")), str(fr.get("column") or "").strip()
        spec = targets_cfg.get(fname)
        if spec is None or col not in (spec.get("columns") or []):
            continue
        pt, lo95, hi95 = _to_float(fr.get("point")), _to_float(fr.get("lo95")), _to_float(fr.get("hi95"))
        row_doc = (tables.get(fname) or {}).get(rkey)
        obs = _to_float(row_doc.get(col)) if row_doc is not None else None
        if pt is None or obs is None or row_doc is None:
            continue
        if (lo95 is None) != (hi95 is None) or (
            lo95 is not None and hi95 is not None and (lo95 > hi95 + 1e-9 or pt < lo95 - 1e-6 or pt > hi95 + 1e-6)
        ):
            invalid_intervals += 1
            continue
        scored_triples.add((fname, rkey, col))
        if spec["role"] == "trial":
            use_ci = spec.get("obs_ci_target") == col
            obs_lo = _to_float(row_doc.get(spec["obs_lo_col"])) if (use_ci and spec.get("obs_lo_col")) else None
            obs_hi = _to_float(row_doc.get(spec["obs_hi_col"])) if (use_ci and spec.get("obs_hi_col")) else None
            p_lo, p_hi = (lo95, hi95) if (lo95 is not None and hi95 is not None) else (pt, pt)
            o_lo, o_hi = (min(obs_lo, obs_hi), max(obs_lo, obs_hi)) if (obs_lo is not None and obs_hi is not None) else (obs, obs)
            obs_w = max(o_hi - o_lo, 0.1 * abs(obs), 0.1)
            uninf = (p_hi - p_lo) > 10.0 * obs_w
            trial_results.append({
                "target": fr.get("target") or f"{fname}:{rkey}:{col}", "file": fname, "row": rkey, "column": col,
                "predicted": {"point": pt, "lo95": lo95, "hi95": hi95},
                "observed": {"point": obs, "lo": obs_lo, "hi": obs_hi},
                "contradicted": bool(p_lo > o_hi or p_hi < o_lo), "uninformative": bool(uninf),
            })
        else:
            sk = "|".join(str(row_doc.get(c) or "").strip() for c in (spec.get("stratum_cols") or []))
            lv_file = last_vis.get(fname) or {}
            nv = (lv_file.get(sk) or lv_file.get("") or {}).get(col)
            series_map.setdefault(f"{fname}:{col}", []).append((obs, pt, lo95, hi95, nv))

    missing = sorted(
        f"{fn}:{rk}:{c}" for fn, sp in targets_cfg.items()
        for rk in (sp.get("rows") or []) for c in (sp.get("columns") or []) if (fn, rk, c) not in scored_triples
    )
    return _aggregate_series(series_map), trial_results, missing, invalid_intervals


def decide_release(
    metrics: dict[str, Any], trial_results: list[dict[str, Any]], *,
    scientist_abstained: bool = False, unscored_targets: list[str] | None = None,
    invalid_intervals: int = 0, require_holdout_rows: bool = False,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if unscored_targets:
        reasons.append(f"sealed_targets_unscored:{','.join(unscored_targets[:10])}")
    if invalid_intervals > 0:
        reasons.append(f"invalid_forecast_intervals:{invalid_intervals}")
    if require_holdout_rows and int(metrics.get("n_rows") or 0) == 0:
        reasons.append("holdout_unscored")
    per_s = metrics.get("per_series") if isinstance(metrics.get("per_series"), dict) and metrics.get("per_series") else {"all": metrics}
    for sname, m in sorted(per_s.items()):
        wape, pw, naive = m.get("wape"), m.get("paired_wape", m.get("wape")), m.get("naive_wape")
        if wape is not None and wape >= 0.50 and (naive is None or (pw is not None and pw >= 1.5 * naive)):
            reasons.append(f"holdout_catastrophic({sname}:wape={wape:.3f},naive={naive})")
            break
    if any(bool(t.get("contradicted")) for t in trial_results):
        reasons.append("trial_contradicted")
    if any(bool(t.get("uninformative")) for t in trial_results):
        reasons.append("trial_uninformative")
    if scientist_abstained:
        reasons.append("scientist_abstained")
    return ("WITHHELD" if reasons else "RELEASED"), reasons


def unlock_and_score(app_dir: Path, vault_dir: Path, *, scientist_abstained: bool = False) -> dict[str, Any]:
    state, err = load_json_dict(vault_dir / "vault_state.json")
    if err or state is None:
        raise VaultError(f"Missing or invalid vault_state.json in {vault_dir}")
    seal_mode = str(state.get("seal_mode") or "public_retrospective")
    fc_rows = _validate_forecast_rows(app_dir / "output" / "forecast.csv", state.get("targets") or {}) if seal_mode == "pre_access" else []
    frozen_hashes = check_freeze_unchanged(app_dir, vault_dir)
    try:
        with (vault_dir / ".unlocked").open("x", encoding="utf-8") as fh:
            fh.write(_utc_now() + "\n")
    except FileExistsError as exc:
        raise VaultError("Duplicate holdout unlock refused (.unlocked marker exists)") from exc

    unscored, inv_iv = [], 0
    if seal_mode == "pre_access":
        metrics, trial_results, unscored, inv_iv = _unlock_pre_access(fc_rows, vault_dir, state)
    else:
        metrics, trial_results = _score_public_calibration_fit(app_dir), []
    verdict, reasons = decide_release(
        metrics, trial_results, scientist_abstained=scientist_abstained,
        unscored_targets=unscored, invalid_intervals=inv_iv, require_holdout_rows=(seal_mode == "public_retrospective"),
    )
    audit = {
        "schema_version": 1, "seal_mode": seal_mode, "seal_isolation": state.get("seal_isolation", "none"),
        "seal_status": "unlocked_once" if seal_mode == "pre_access" else "public_retrospective",
        "holdout_looks": 1, "verdict": verdict, "reasons": reasons, "metrics": metrics,
        "trial_results": trial_results, "frozen_hashes": frozen_hashes, "unlocked_at": _utc_now(),
    }
    write_json(vault_dir / "host_audit.json", audit)
    write_json(app_dir / "output" / "holdout_seal_audit.json", audit)
    return audit


def apply_release_boundary(
    app_dir: Path, audit: dict[str, Any], *, vault_dir: Path | None = None, quarantine_pre_unlock_prose: bool = False,
) -> None:
    out_dir, pol_dir = app_dir / "output", app_dir / "policy"
    write_json(out_dir / "holdout_seal_audit.json", audit)
    if str(audit.get("verdict") or "WITHHELD").upper() == "RELEASED":
        snap = (vault_dir / "frozen_snapshot" / "policy" / "scenarios.csv") if vault_dir else None
        src = snap if (snap and snap.is_file()) else (pol_dir / "scenarios.csv")
        dst = out_dir / "scenarios.csv"
        if src.is_file() and not src.is_symlink():
            if dst.is_symlink():
                dst.unlink()
            shutil.copy2(src, dst)
        return
    expl = out_dir / "exploratory"
    expl.mkdir(parents=True, exist_ok=True)
    for src in (sorted(pol_dir.iterdir()) if pol_dir.is_dir() else []):
        if src.is_file() and not src.is_symlink():
            shutil.copy2(src, expl / src.name)
    for item in sorted(out_dir.iterdir()):
        if item.name == "exploratory":
            continue
        if item.is_file() and item.name not in WITHHELD_ALLOW_OUTPUT_FILES:
            shutil.move(str(item), str(expl / item.name))
        elif item.is_dir():
            shutil.move(str(item), str(expl / item.name))
    if quarantine_pre_unlock_prose:
        for nm in ("report.md", "publication_brief.md"):
            if (p := out_dir / nm).is_file() and not p.is_symlink():
                shutil.move(str(p), str(expl / f"pre_unlock_{nm}"))
    ans_p = out_dir / "answer.json"
    if ans_p.is_file() and not ans_p.is_symlink():
        shutil.copy2(ans_p, expl / "answer_pre_withhold.json")
    raw_ans, _ = load_json_dict(ans_p)
    clean_ans = {k: v for k, v in (raw_ans or {}).items() if k in WITHHELD_ALLOW_ANSWER_KEYS}
    clean_ans.update({
        "decision": "WITHHOLD_ADOPTION_RECOMMENDATION",
        "policy_recommendation": "WITHHELD — adoption recommendation withheld pending empirical resolution",
        "headline_icer": None, "holdout_looks": int(audit.get("holdout_looks") or 1),
        "withheld_reasons": list(audit.get("reasons") or []),
    })
    write_json(ans_p, clean_ans)
