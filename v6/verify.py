"""Exact 6-check structural deliverable verifier (zero prose regexes, zero v3 imports)."""
from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from v6.vault import (
    WITHHELD_ALLOW_ANSWER_KEYS, WITHHELD_ALLOW_OUTPUT_FILES, WITHHELD_FORBIDDEN_NESTED, VaultError,
    _reject_nonfinite, _sha256_file, _to_float, check_freeze_unchanged, copy_validated_tree,
    load_json_dict, offline_env, run_bounded_py,
)

SCENARIO_VALUE_COLS = frozenset({"point", "value", "median", "ci_low", "ci_high", "lo95", "hi95", "p05", "p95"})


def _resolve_audit(
    app_dir: Path, vault_dir: Path | None, expected_audit: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    if expected_audit is not None:
        return expected_audit, None, False
    if vault_dir is not None:
        return (*load_json_dict(vault_dir / "host_audit.json"), False)
    aud_p = app_dir / "output" / "holdout_seal_audit.json"
    return (None, None, True) if (not aud_p.is_file() and not aud_p.is_symlink()) else (*load_json_dict(aud_p), False)


def _flatten_nums(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten_nums(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_flatten_nums(v, f"{prefix}[{i}]"))
    elif (fv := _to_float(obj)) is not None:
        out[prefix] = fv
    return out


def _find_nested_forbidden(obj: Any) -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in WITHHELD_FORBIDDEN_NESTED and v not in (None, "", []):
                hits.append(str(k))
            hits.extend(_find_nested_forbidden(v))
    elif isinstance(obj, list):
        for item in obj:
            hits.extend(_find_nested_forbidden(item))
    return hits


def check_strict_json(app_dir: Path) -> dict[str, Any]:
    """Check 1: Every output/*.json parses strictly with zero NaN/Infinity constants."""
    out_dir, bad, checked = app_dir / "output", [], 0
    for jp in (sorted(out_dir.glob("*.json")) if out_dir.is_dir() else []):
        if jp.is_symlink():
            bad.append(f"{jp.name}: symlink refused")
        elif jp.is_file():
            checked += 1
            try:
                json.dumps(json.loads(jp.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite), allow_nan=False)
            except Exception as exc:
                bad.append(f"{jp.name}: {exc}")
    return {"passed": checked > 0 and not bad, "checked": checked, "errors": bad}


def _load_scenario_map(
    csv_path: Path, key_cols: list[str] | None = None,
) -> tuple[dict[tuple[tuple[str, str], ...], float], int, list[str]]:
    out, dups = {}, 0
    if not csv_path.is_file() or csv_path.is_symlink():
        return out, 0, []
    with csv_path.open(encoding="utf-8", errors="replace", newline="") as fh:
        rdr = csv.DictReader(fh)
        kcols = key_cols if key_cols is not None else [c.lower() for c in (rdr.fieldnames or []) if c.lower() not in SCENARIO_VALUE_COLS]
        for r in rdr:
            low = {str(k or "").lower(): v for k, v in r.items()}
            val = _to_float(low.get("point") if low.get("point") not in (None, "") else (low.get("value") or low.get("median")))
            if val is not None:
                k = tuple((c, str(low.get(c) or "").strip().lower()) for c in kcols)
                dups += int(k in out)
                out[k] = val
    return out, dups, kcols


def check_offline_replay(
    app_dir: Path, *, data_dir_rel: str | None = None, timeout_s: int = 120, rel_tol: float = 0.05,
) -> dict[str, Any]:
    """Check 2: Stage ONLY model/ + data_dir; run model/reproduce.py offline and verify value parity."""
    repro = app_dir / "model" / "reproduce.py"
    if not repro.is_file() or repro.is_symlink():
        return {"passed": False, "detail": "missing model/reproduce.py"}
    with tempfile.TemporaryDirectory(prefix="v6_repro_") as td:
        td_p, ws_copy, tmp_out = Path(td), Path(td) / "app", Path(td) / "repro_out"
        drel = data_dir_rel or ("data_collected" if (app_dir / "data_collected").is_dir() else "local_data")
        try:
            copy_validated_tree(app_dir / "model", ws_copy / "model")
            if (app_dir / drel).is_dir():
                copy_validated_tree(app_dir / drel, ws_copy / drel)
        except Exception as exc:
            return {"passed": False, "detail": f"replay staging failed: {exc}"}
        for d in (tmp_out, ws_copy / "output", ws_copy / "policy"):
            d.mkdir(parents=True, exist_ok=True)
        env = offline_env(td_p, ws_copy / drel, tmp_out, {"PYTHONPATH": str(ws_copy)})
        rc, out, err, timed_out = run_bounded_py(
            [sys.executable, "-s", str(ws_copy / "model" / "reproduce.py")], ws_copy, env, timeout_s,
        )
        if timed_out:
            return {"passed": False, "detail": f"reproduce.py timed out after {timeout_s}s"}
        if rc != 0:
            tail = (err + "\n" + out)[-350:].strip()
            return {"passed": False, "detail": f"reproduce.py rc={rc}: {tail}"}

        sub_scen = next((p for p in (app_dir / "output/scenarios.csv", app_dir / "policy/scenarios.csv",
                                     app_dir / "output/exploratory/scenarios.csv") if p.is_file() and not p.is_symlink()), None)
        if sub_scen is not None:
            rep_scen = next((p for p in (tmp_out / "scenarios.csv", ws_copy / "output/scenarios.csv",
                                         ws_copy / "policy/scenarios.csv") if p.is_file() and not p.is_symlink()), None)
            if rep_scen is None:
                return {"passed": False, "detail": "scenarios.csv submitted but reproduce.py did not regenerate it"}
            ma, da, sk = _load_scenario_map(sub_scen)
            mb, db, rk = _load_scenario_map(rep_scen)
            common = [c for c in sk if c in set(rk)]
            if not common:
                return {"passed": False, "detail": "submitted and reproduced scenarios.csv share no key columns"}
            if sk != rk:
                ma, da, _ = _load_scenario_map(sub_scen, common)
                mb, db, _ = _load_scenario_map(rep_scen, common)
            if not ma or da > 0 or db > 0:
                return {"passed": False, "detail": f"invalid scenarios.csv (rows={len(ma)}, dups={da}/{db})"}
            matched = sum(1 for k, va in ma.items() if k in mb and abs(va - mb[k]) <= max(rel_tol * abs(va), 1e-9))
            return {"passed": (matched / len(ma)) >= 0.90, "matched": matched, "total": len(ma),
                    "detail": f"reproduced {matched}/{len(ma)} scenario values within {rel_tol*100:.0f}%"}

        # No scenarios.csv submitted: require numeric value parity on at least one regenerated submitted JSON
        rep_by_name = {
            p.name: p for p in list((ws_copy / "output").glob("*.json")) + list(tmp_out.glob("*.json")) if p.is_file()
        }
        for sub_p in sorted((app_dir / "output").glob("*.json")):
            if sub_p.name in ("holdout_seal_audit.json", "critic_audit.json") or sub_p.name not in rep_by_name:
                continue
            sa, _ = load_json_dict(sub_p)
            sb, _ = load_json_dict(rep_by_name[sub_p.name])
            if not sa or not sb:
                continue
            na, nb = _flatten_nums(sa), _flatten_nums(sb)
            if na and sum(1 for k, v in na.items() if k in nb and abs(v - nb[k]) <= max(rel_tol * abs(v), 1e-9)) / len(na) >= 0.90:
                return {"passed": True, "detail": f"offline repro rc=0; numeric parity verified on {sub_p.name}"}
        return {"passed": False, "detail": "offline repro did not match numeric values of any submitted output JSON"}


def check_citation_linkage(app_dir: Path, *, require_bibliography: bool = False) -> dict[str, Any]:
    """Check 3: Bibliography IDs/DOIs/PMIDs actually referenced in report.md."""
    bib_p, rep_p = app_dir / "output" / "bibliography.json", app_dir / "output" / "report.md"
    if not bib_p.is_file():
        return {"passed": not require_bibliography, "skipped": not require_bibliography, "detail": "missing bibliography.json"}
    if not rep_p.is_file() or rep_p.is_symlink():
        return {"passed": False, "detail": "missing output/report.md"}
    bib, err = load_json_dict(bib_p)
    if err or bib is None:
        return {"passed": False, "detail": err or "invalid bibliography.json"}
    papers = [p for p in (bib.get("papers") or []) if isinstance(p, dict)]
    if not papers:
        return {"passed": False, "detail": "empty bibliography.json papers"}
    report_txt = rep_p.read_text(encoding="utf-8", errors="replace")
    report_low, known_ids, hits = report_txt.lower(), set(), 0
    for p in papers:
        pid = str(p.get("id") or p.get("key") or p.get("cite_key") or "").strip()
        if pid:
            known_ids.add(pid.lower())
        toks = [t.lower() for t in (pid, str(p.get("doi") or "").strip(), str(p.get("pmid") or "").strip()) if len(t) >= 3]
        if any(tok in report_low for tok in toks):
            hits += 1
    unresolved = [t for t in re.findall(r"\[@([A-Za-z0-9_.:-]+)\]", report_txt) if known_ids and t.lower() not in known_ids]
    needed = min(3, len(papers))
    return {
        "passed": hits >= needed and not unresolved, "hits": hits, "total_papers": len(papers),
        "unresolved_tokens": unresolved[:10],
        "detail": f"{hits}/{len(papers)} bibliography entries referenced (need>={needed}, unresolved={len(unresolved)})",
    }


def check_scalars_and_ci(app_dir: Path, *, expected_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check 4: Flat finite top-level scalars in answer.json (if RELEASED) and valid CI ordering."""
    audit, _, _ = _resolve_audit(app_dir, None, expected_audit)
    verdict = str((audit or {}).get("verdict") or "RELEASED").upper()
    errors: list[str] = []
    ans, ans_err = load_json_dict(app_dir / "output" / "answer.json")
    if ans_err or ans is None:
        errors.append(ans_err or "missing output/answer.json")
    elif verdict == "RELEASED":
        so = ans.get("scalar_outputs")
        if expected_audit is not None and (not isinstance(so, dict) or not [k for k, v in so.items() if _to_float(v) is not None]):
            errors.append("RELEASED answer.json requires non-empty flat finite numeric scalar_outputs")
        elif isinstance(so, dict) and so and not [k for k, v in so.items() if _to_float(v) is not None]:
            errors.append("answer.json scalar_outputs has 0 flat top-level numeric scalars")
    scen_p = next((p for p in (app_dir / "output/scenarios.csv", app_dir / "output/exploratory/scenarios.csv")
                   if p.is_file() and not p.is_symlink()), None)
    ci_bad = rows_checked = 0
    if scen_p is not None:
        with scen_p.open(encoding="utf-8", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                pt = _to_float(r.get("point") if r.get("point") not in (None, "") else r.get("value"))
                lo, hi = _to_float(r.get("ci_low")), _to_float(r.get("ci_high"))
                if pt is not None:
                    rows_checked += 1
                    if lo is not None and hi is not None and (lo > hi + 1e-9 or pt < lo - 1e-6 or pt > hi + 1e-6):
                        ci_bad += 1
        if ci_bad:
            errors.append(f"scenarios.csv has {ci_bad}/{rows_checked} CI ordering violations")
    return {"passed": not errors, "rows_checked": rows_checked, "errors": errors}


def check_freeze_integrity(
    app_dir: Path, *, vault_dir: Path | None = None, expected_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check 5: Verify whole frozen tree against host-private vault_dir and holdout_looks <= 1."""
    audit, err, skipped = _resolve_audit(app_dir, vault_dir, expected_audit)
    if skipped:
        return {"passed": True, "skipped": True, "detail": "no holdout_seal_audit.json"}
    if err or audit is None:
        return {"passed": False, "detail": err or "invalid audit"}
    looks = audit.get("holdout_looks")
    if not isinstance(looks, int) or isinstance(looks, bool) or looks not in (0, 1):
        return {"passed": False, "detail": f"invalid holdout_looks={looks!r}"}
    if vault_dir is not None:
        try:
            hashes = check_freeze_unchanged(app_dir, vault_dir)
        except VaultError as exc:
            return {"passed": False, "detail": str(exc)}
        if hashes != (audit.get("frozen_hashes") or {}):
            return {"passed": False, "detail": "freeze_receipt hashes disagree with audit frozen_hashes"}
        disk_aud, derr = load_json_dict(app_dir / "output" / "holdout_seal_audit.json")
        if derr or disk_aud != audit:
            return {"passed": False, "detail": derr or "output/holdout_seal_audit.json differs from host audit"}
        return {"passed": True, "holdout_looks": looks, "detail": f"verified {len(hashes)} frozen files against host vault"}
    frozen = audit.get("frozen_hashes") or audit.get("frozen_model_hashes") or {}
    bad = [rel for rel, h in frozen.items()
           if not (app_dir / rel).is_file() or (app_dir / rel).is_symlink() or _sha256_file(app_dir / rel) != h]
    return {"passed": not bad, "holdout_looks": looks, "mismatches": bad[:10]}


def check_release_separation(
    app_dir: Path, *, vault_dir: Path | None = None, expected_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check 6: File-location, subtree, and recursive allowlist separation matches verdict."""
    audit, err, skipped = _resolve_audit(app_dir, vault_dir, expected_audit)
    if skipped:
        return {"passed": True, "skipped": True, "detail": "no holdout_seal_audit.json"}
    if err or audit is None:
        return {"passed": False, "errors": [err or "invalid audit"]}
    verdict = str(audit.get("verdict") or "WITHHELD").upper()
    out_dir, out_scen, errors = app_dir / "output", app_dir / "output" / "scenarios.csv", []
    if verdict == "WITHHELD":
        for item in (sorted(out_dir.iterdir()) if out_dir.is_dir() else []):
            if item.is_file() and item.name not in WITHHELD_ALLOW_OUTPUT_FILES:
                errors.append(f"non-allowlisted file in output/ despite WITHHELD: {item.name}")
            elif item.is_dir() and item.name != "exploratory":
                errors.append(f"unexpected directory in output/ despite WITHHELD: {item.name}")
        ans, aerr = load_json_dict(out_dir / "answer.json")
        if aerr or ans is None:
            errors.append(aerr or "missing answer.json")
        else:
            if extra := sorted(set(ans) - WITHHELD_ALLOW_ANSWER_KEYS):
                errors.append(f"answer.json contains non-allowlisted withheld keys: {extra[:8]}")
            if ans.get("decision") != "WITHHOLD_ADOPTION_RECOMMENDATION":
                errors.append(f"answer.json decision={ans.get('decision')!r} != WITHHOLD_ADOPTION_RECOMMENDATION")
            if nested := _find_nested_forbidden(ans):
                errors.append(f"answer.json leaked nested withheld key(s): {sorted(set(nested))[:8]}")
    else:
        pol_scen = app_dir / "policy" / "scenarios.csv"
        if pol_scen.is_file() and (not out_scen.is_file() or _sha256_file(out_scen) != _sha256_file(pol_scen)):
            errors.append("RELEASED verdict missing or mismatched promoted output/scenarios.csv")
    if expected_audit is not None:
        rep_p = app_dir / "output" / "report.md"
        if not rep_p.is_file() or rep_p.is_symlink() or not rep_p.read_text(encoding="utf-8", errors="replace").strip():
            errors.append("missing or empty final output/report.md")
    return {"passed": not errors, "verdict": verdict, "errors": errors}


def verify_workspace(
    app_dir: Path, *, vault_dir: Path | None = None, expected_audit: dict[str, Any] | None = None,
    data_dir_rel: str | None = None, require_bibliography: bool = False, repro_timeout_s: int = 120,
) -> dict[str, Any]:
    checks = {
        "strict_json": check_strict_json(app_dir),
        "offline_replay": check_offline_replay(app_dir, data_dir_rel=data_dir_rel, timeout_s=repro_timeout_s),
        "citation_linkage": check_citation_linkage(app_dir, require_bibliography=require_bibliography),
        "scalars_and_ci": check_scalars_and_ci(app_dir, expected_audit=expected_audit),
        "freeze_integrity": check_freeze_integrity(app_dir, vault_dir=vault_dir, expected_audit=expected_audit),
        "release_separation": check_release_separation(app_dir, vault_dir=vault_dir, expected_audit=expected_audit),
    }
    failed = sorted(k for k, v in checks.items() if not v.get("passed"))
    return {"ok": not failed, "failed": failed, "checks": checks}
