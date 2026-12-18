"""Workspace snapshots, SHA-256 locks, study ledger, cost/progress scoring, and JSON critique helpers."""
from __future__ import annotations

import csv, json, math, os, re, shutil, statistics, sys, tempfile
from pathlib import Path
from typing import Any

from v3 import handoff, verifier
from v3._contract_utils import is_holdout_fit_split

_CRITICAL_TECHNICAL_HARD_CODES = frozenset({
    "CONV_RHAT", "CONV_ESS", "CONV_PARETO_K", "STALE_CALIBRATION_MISMATCH", "SURROGATE_FIDELITY", "NUM_STEP_HALVING", "BURNIN_NON_EQUILIBRIUM",
    "PHYSICAL_ORDERING_VIOLATION", "CONTRACTED_SWEEP_ZERO_VARIANCE",
    "COUPLING_FAIL", "REPRO_FAIL", "DELIVERABLE_MISSING", "HOLDOUT_LOOKS_MISMATCH",
    "POST_FREEZE_BOLTON", "TREATED_BILLED_MISMATCH",
    "CALIBRATION_STATUS_FAILED", "INVALID_STACKING_METADATA", "STACKING_COLLAPSE",
    "TAIL_EXPLOSION", "SOLVER_NON_CONSERVATION", "NEGATIVE_TRAIN_R2",
    "INTERVENTION_CONTRACT_INVALID",
})
_BASELINE_LEVER_RE = re.compile(
    r"^(?:s0|arm_?0|l0|status_?quo(?:_only)?|baseline|bau|business_?as_?usual|"
    r"no_?intervention|reference|comparator_?0|control|soc|standard_?of_?care|"
    r"do_?nothing|current_?practice)$",
    re.I,
)
_BASELINE_ROLES = frozenset({
    "baseline", "status_quo", "comparator_baseline", "reference", "control",
    "soc", "standard_of_care", "do_nothing", "current_practice",
})
_CONTRACT_META_KEYS = frozenset({
    "backbone", "clinical_backbone", "shared_backbone", "historical_intervention_status",
    "notes", "note", "description", "summary", "baseline", "status_quo", "reference",
    "control", "metadata", "horizon", "perspective", "discount_rate", "budget_cap",
})
_NESTED_LEVER_CONTAINER_KEYS = ("policy_levers", "levers", "interventions", "active_arms", "arms", "strategies", "options")
_SHORT_CODE_PREFIX_RE = re.compile(r"^[A-Za-z]{1,4}\d+[A-Za-z0-9_]*$")
_AUDIT_OK_STATUSES = frozenset({"audited_ok", "ok", "pass", "passed", "verified", "clean"})
_AUDIT_DEFECT_STATUSES = frozenset({"defect_found", "defect", "fail", "failed", "mismatch", "revise", "issue", "violation", "error", "bug"})
_AUDIT_BLOCKED_STATUSES = frozenset({"blocked", "withheld", "quarantined"})


def _norm_lever_key(raw: Any) -> str:
    return re.sub(r"[^\w]+", "_", str(raw or "").strip().lower()).strip("_")


def _clean_lever_id(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    m = re.split(r"[:\u2014\u2013]\s+", s, maxsplit=1)
    if len(m) == 2 and m[0].strip():
        cand = m[0].strip()
    else:
        m_dash = re.split(r"\s+-\s+", s, maxsplit=1)
        cand = m_dash[0].strip() if (len(m_dash) == 2 and _SHORT_CODE_PREFIX_RE.match(m_dash[0].strip())) else s
    return cand[:120]


def _is_baseline_lever_text(raw: Any) -> bool:
    s = str(raw or "").strip()
    if not s:
        return True
    full_norm = _norm_lever_key(s)
    if not full_norm or _BASELINE_LEVER_RE.match(full_norm):
        return True
    cand_norm = _norm_lever_key(_clean_lever_id(s))
    if not cand_norm or _BASELINE_LEVER_RE.match(cand_norm):
        return True
    # Check description tail after separator (e.g. "S1: Baseline / Status Quo"), without dropping "status_quo_plus"
    parts = re.split(r"[:\u2014\u2013]\s+", s, maxsplit=1)
    if len(parts) == 2:
        tail_segs = [_norm_lever_key(seg) for seg in re.split(r"[/,;()]+", parts[1]) if seg.strip()]
        if tail_segs and all(_BASELINE_LEVER_RE.match(seg) for seg in tail_segs):
            return True
    return False


def extract_contract_policy_levers(
    app_dir: Path,
    *,
    contract_path: Path | None = None,
    intervention_contract_path: Path | None = None,
) -> list[str]:
    """Extract non-baseline declared policy lever / comparator IDs from `intervention_contract.yaml` (if present) or `decision_contract.yaml`."""
    ic_p = (
        Path(intervention_contract_path)
        if intervention_contract_path is not None and Path(intervention_contract_path).is_file()
        else (app_dir / "intervention_contract.yaml")
    )
    ic_fallback_levers: list[str] = []
    if ic_p.is_file() and not ic_p.is_symlink():
        try:
            import yaml
            ic_doc = yaml.safe_load(ic_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(ic_doc, dict):
                if isinstance(ic_doc.get("study_active_levers"), list) and ic_doc["study_active_levers"]:
                    scoped = [str(x).strip() for x in ic_doc["study_active_levers"] if isinstance(x, str) and x.strip() and not _is_baseline_lever_text(x)]
                    if scoped:
                        return list(dict.fromkeys(scoped))
                raw_ints = ic_doc.get("interventions")
                if isinstance(raw_ints, list):
                    for it in raw_ints:
                        if isinstance(it, dict):
                            lid = it.get("lever_id") or it.get("id")
                            if isinstance(lid, str) and lid.strip() and not _is_baseline_lever_text(lid):
                                ic_fallback_levers.append(lid.strip())
                elif isinstance(raw_ints, dict):
                    for k_i in raw_ints.keys():
                        if isinstance(k_i, str) and k_i.strip() and not _is_baseline_lever_text(k_i):
                            ic_fallback_levers.append(k_i.strip())
        except Exception:
            pass
    dc_p = Path(contract_path) if contract_path is not None else (app_dir / "decision_contract.yaml")
    if not dc_p.is_file() or dc_p.is_symlink():
        dc_p = app_dir / "decision_contract.yaml"
    if not dc_p.is_file() or dc_p.is_symlink():
        return list(dict.fromkeys(ic_fallback_levers))
    try:
        import yaml
        doc = yaml.safe_load(dc_p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return list(dict.fromkeys(ic_fallback_levers))
    if not isinstance(doc, dict):
        return list(dict.fromkeys(ic_fallback_levers))
    seen: list[str] = []
    seen_l: set[str] = set()

    def _add(raw_id: Any, *, raw_desc: Any = None) -> None:
        if raw_id is None:
            return
        if _is_baseline_lever_text(raw_id):
            return
        if raw_desc is not None and _is_baseline_lever_text(f"{raw_id}: {raw_desc}"):
            return
        cand = _clean_lever_id(raw_id)
        low = _norm_lever_key(cand)
        if not low or low in seen_l:
            return
        seen_l.add(low)
        seen.append(cand)

    def _ingest_collection(val: Any) -> None:
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    role = _norm_lever_key(item.get("role") or item.get("type") or "")
                    if role in _BASELINE_ROLES:
                        continue
                    rid = (
                        item.get("lever_id") or item.get("id") or item.get("key") or item.get("arm_id")
                        or item.get("strategy_id") or item.get("scenario_id") or item.get("comparator_id")
                        or item.get("code") or item.get("name") or item.get("label")
                    )
                    rdesc = item.get("name") or item.get("label") or item.get("description")
                    _add(rid, raw_desc=rdesc if rdesc != rid else None)
                else:
                    _add(item)
        elif isinstance(val, dict):
            nested_found = False
            for nk in _NESTED_LEVER_CONTAINER_KEYS:
                if nk in val and isinstance(val[nk], (list, dict)):
                    _ingest_collection(val[nk])
                    nested_found = True
            if nested_found:
                return
            for k, v in val.items():
                kn = _norm_lever_key(k)
                if not kn or kn in _CONTRACT_META_KEYS or _BASELINE_LEVER_RE.match(kn):
                    continue
                if isinstance(v, dict):
                    role = _norm_lever_key(v.get("role") or v.get("type") or "")
                    if role in _BASELINE_ROLES:
                        continue
                    rid = (
                        v.get("lever_id") or v.get("id") or v.get("key") or v.get("arm_id")
                        or v.get("strategy_id") or v.get("scenario_id") or v.get("comparator_id") or k
                    )
                    _add(rid, raw_desc=v.get("name") or v.get("label"))
                else:
                    _add(k)

    # Prefer explicit structural lever declarations; fall back to comparator/strategy portfolios if absent.
    for group in (("policy_levers", "levers", "interventions"), ("comparators", "strategies", "scenarios", "arms")):
        for key in group:
            if key in doc:
                _ingest_collection(doc.get(key))
        if seen:
            break
    if not seen and ic_fallback_levers:
        return list(dict.fromkeys(ic_fallback_levers))
    return seen


def _canonical_audit_status(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unaudited"
    st = _norm_lever_key(raw)
    if st in _AUDIT_OK_STATUSES:
        return "audited_ok"
    if st in _AUDIT_DEFECT_STATUSES:
        return "defect_found"
    if st in _AUDIT_BLOCKED_STATUSES:
        return "blocked"
    return "unaudited"


def _issue_targets_lever(issue: dict[str, Any], lever_id: str, norm_lv: str) -> bool:
    for fk in ("lever_id", "lever"):
        fv = issue.get(fk)
        if isinstance(fv, str) and fv.strip() and _norm_lever_key(fv) == norm_lv:
            return True
        if isinstance(fv, list) and any(isinstance(x, str) and _norm_lever_key(x) == norm_lv for x in fv):
            return True
    if len(norm_lv) < 2:
        return False
    claim_txt = str(issue.get("claim") or "")
    if not claim_txt:
        return False
    raw_pat = re.escape(lever_id.strip())
    if raw_pat and re.search(rf"(?<![\w-]){raw_pat}(?![\w-])", claim_txt, re.I):
        return True
    flex_pat = re.sub(r"\\_", r"[\\s_-]+", re.escape(norm_lv))
    return bool(re.search(rf"(?<![\w-]){flex_pat}(?![\w-])", claim_txt, re.I))


_FILE_LINE_RECEIPT_RE = re.compile(
    r"([A-Za-z0-9_./-]+\.py)(?:\s*:\s*L?|\s*#L)(\d+)(?:\s*[-–]\s*L?(\d+))?",
    re.I,
)


def _validate_code_loc_receipt(raw: Any, app_dir: Path | None = None) -> tuple[str, bool, str]:
    """Validate a concrete Python `file.py:line` (or `file.py#Lline`) code receipt inside `model/`."""
    if not isinstance(raw, str) or not raw.strip():
        return "", False, "missing"
    txt = raw.strip()[:160]
    m = _FILE_LINE_RECEIPT_RE.search(txt)
    if not m:
        return txt, False, "invalid format (expected '<model_file.py>:<line>')"
    rel_str, l_start_s, l_end_s = m.group(1).strip(), m.group(2), m.group(3)
    if rel_str.startswith("/") or ".." in Path(rel_str).parts or "\\" in rel_str:
        return txt, False, "path escapes workspace"
    l_start = int(l_start_s)
    l_end = int(l_end_s) if l_end_s else l_start
    if l_start < 1 or l_end < l_start:
        return txt, False, "invalid line number"
    if app_dir is not None and (app_dir / "model").is_dir():
        model_r = (app_dir / "model").resolve()
        has_py = any(p.is_file() for p in (app_dir / "model").rglob("*.py"))
        if has_py:
            resolved: Path | None = None
            for cand in (app_dir / rel_str, app_dir / "model" / rel_str):
                if cand.is_file() and not cand.is_symlink():
                    try:
                        cr = cand.resolve()
                        if cr.is_relative_to(model_r):
                            resolved = cr
                            break
                    except OSError:
                        continue
            if resolved is None and "/" not in rel_str:
                matches = [
                    p.resolve() for p in (app_dir / "model").rglob(rel_str)
                    if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(model_r)
                ]
                if len(matches) == 1:
                    resolved = matches[0]
            if resolved is None:
                return txt, False, f"cited Python file '{rel_str}' not found under model/"
            try:
                with resolved.open(encoding="utf-8", errors="replace") as fh:
                    n_lines = sum(1 for _ in fh)
                if n_lines == 0:
                    return txt, False, f"cited file '{rel_str}' is empty"
                if l_start > n_lines or l_end > n_lines:
                    return txt, False, f"line range {l_start}-{l_end} exceeds {rel_str} length ({n_lines} lines)"
            except OSError:
                return txt, False, f"unreadable file '{rel_str}'"
    return txt, True, ""


def build_per_lever_audit_summary(
    policy_levers: list[str],
    math_obj: dict[str, Any],
    *,
    app_dir: Path | None = None,
    require_loc_receipts: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build fail-closed per-lever denominator/pool alignment status (with file:line receipts) from the math critic output."""
    raw_map = math_obj.get("lever_audit_status") if isinstance(math_obj.get("lever_audit_status"), dict) else {}
    norm_raw: dict[str, Any] = {}
    for k, v in raw_map.items():
        nk = _norm_lever_key(k)
        if nk:
            norm_raw[nk] = v
        ck = _norm_lever_key(_clean_lever_id(k))
        if ck and ck not in norm_raw:
            norm_raw[ck] = v
    high_issues = [
        it for it in (math_obj.get("critical_issues") or [])
        if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"
    ]
    out: dict[str, dict[str, Any]] = {}
    for lv in policy_levers:
        kl = _norm_lever_key(lv)
        rec = norm_raw.get(kl)
        note = ""
        ode_loc = ""
        cost_loc = ""
        ode_ok = False
        cost_ok = False
        ode_err = "missing"
        cost_err = "missing"
        if isinstance(rec, dict):
            st = _canonical_audit_status(rec.get("status"))
            note = str(rec.get("denominator_note") or rec.get("note") or "").strip()[:240]
            ode_loc, ode_ok, ode_err = _validate_code_loc_receipt(rec.get("ode_effect_loc"), app_dir=app_dir)
            cost_loc, cost_ok, cost_err = _validate_code_loc_receipt(rec.get("cost_billing_loc"), app_dir=app_dir)
            if st == "unaudited" and not note:
                note = f"missing or unrecognized lever_audit_status ({rec.get('status')!r})"
        elif isinstance(rec, str) and rec.strip():
            st = _canonical_audit_status(rec)
            if st == "unaudited":
                note = f"unrecognized lever_audit_status ({rec!r})"
        else:
            st = "unaudited"
            note = "not explicitly reported in math critic lever_audit_status"

        matched_issue = next((it for it in high_issues if _issue_targets_lever(it, lv, kl)), None)
        if matched_issue is not None and st != "blocked":
            st = "defect_found"
            if not note or note.startswith(("not explicitly", "missing or unrecognized")):
                note = str(matched_issue.get("claim") or "referenced in math critical_issues").strip()[:240]

        if st == "blocked" and len(note) < 10:
            st = "unaudited"
            note = "status='blocked' requires a concrete denominator_note/blocking justification (>=10 chars)"
        elif require_loc_receipts and st == "audited_ok" and not (ode_ok and cost_ok):
            missing_parts = []
            if not ode_ok:
                missing_parts.append(f"ode_effect_loc ({ode_err})")
            if not cost_ok:
                missing_parts.append(f"cost_billing_loc ({cost_err})")
            st = "unaudited"
            rcpt_msg = f"missing/invalid file:line receipt(s): {', '.join(missing_parts)}"
            note = f"{note}; {rcpt_msg}"[:240] if note else rcpt_msg

        out[lv] = {
            "status": st,
            "ode_effect_loc": ode_loc,
            "cost_billing_loc": cost_loc,
            "receipts_complete": bool(ode_ok and cost_ok),
            "denominator_note": note,
        }
    return out


def _is_verdict_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj)


def _copy_tree_safe(src: Path, dst: Path, *, dirs_exist_ok: bool = False) -> None:
    shutil.copytree(src, dst, symlinks=False, ignore_dangling_symlinks=True, ignore=_ignore_symlinks, dirs_exist_ok=dirs_exist_ok)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the best matching verdict JSON object from raw LLM text."""
    if not text:
        return None
    text = text.strip()
    fenced: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if _is_verdict_dict(obj):
                fenced.append(obj)
        except ValueError:
            pass
    if fenced:
        return fenced[-1]
    tail, dec, hits, pos = text[-16384:], json.JSONDecoder(), [], 0
    while (idx := tail.find("{", pos)) != -1:
        try:
            obj, end = dec.raw_decode(tail, idx)
            if _is_verdict_dict(obj):
                hits.append(obj)
            pos = max(idx + 1, end)
        except ValueError:
            pos = idx + 1
    if hits:
        return hits[-1]
    try:
        obj = json.loads(text)
        return obj if _is_verdict_dict(obj) else None
    except ValueError:
        return None


def _parse_critic_verdict(res: dict[str, Any], label: str) -> dict[str, Any]:
    """Fail-closed critic verdict parser: crashed, timed-out, or unparseable output returns ERROR."""
    if res.get("timed_out") or int(res.get("rc") or 0) != 0:
        return {"verdict": "ERROR", "summary": f"{label} critic failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})", "critical_issues": []}
    obj = extract_json_object(res.get("final_text") or "")
    if obj is None or str(obj.get("verdict") or "").upper() not in ("PASS", "REVISE"):
        return {"verdict": "ERROR", "summary": f"{label} critic returned non-JSON or missing PASS/REVISE verdict", "critical_issues": []}
    return obj


def _to_float_safe(x: Any) -> float | None:
    if isinstance(x, bool) or type(x).__name__ == "bool_":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _read_json_safe(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def write_study_ledger(app_dir: Path, out_path: Path) -> Path:
    """Deterministically compile a prose-free structured audit ledger for Stage 4a specialists."""
    out = app_dir / "output"
    ledger: dict[str, Any] = {
        "files_model": sorted(p.name for p in (app_dir / "model").glob("*.py")) if (app_dir / "model").is_dir() else [],
        "files_figures": sorted(p.name for p in out.glob("*.png")) if out.is_dir() else [],
    }
    dc = app_dir / "decision_contract.yaml"
    if dc.is_file() and not dc.is_symlink():
        ledger["decision_contract_yaml"] = dc.read_text(encoding="utf-8")[:6000]
    ic = app_dir / "intervention_contract.yaml"
    if ic.is_file() and not ic.is_symlink():
        ledger["intervention_contract_yaml"] = ic.read_text(encoding="utf-8")[:6000]
    for fn, key, cap in (("answer.json", "answer", 8000), ("calibration.json", "calibration", 10000), ("sensitivity.json", "sensitivity", 8000)):
        if (p := out / fn).is_file():
            raw = p.read_text(encoding="utf-8", errors="replace")
            try:
                obj = json.loads(raw)
                s = json.dumps(obj, indent=1)
                ledger[key] = obj if len(s) <= cap else s[:cap] + "... [truncated]"
                if isinstance(obj, dict):
                    for lfk in ("lever_flow_audit", "per_lever_flow_audit", "treated_vs_billed_audit"):
                        if obj.get(lfk):
                            ledger.setdefault("lever_flow_audit", {})[f"{fn}:{lfk}"] = obj[lfk]
            except Exception:
                ledger[key] = raw[:cap]

    fit_sources = [p for p in (out / "calibration_fit.csv", out / "holdout_fit.csv") if p.is_file() and not p.is_symlink()]
    if fit_sources:
        by_ss: dict[str, list[dict[str, Any]]] = {}
        for cfp in fit_sources:
            with cfp.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    default_sp = "holdout" if cfp.name == "holdout_fit.csv" else "unknown"
                    sp, mt, st = (row.get("split") or default_sp).strip().lower(), (row.get("metric") or "").strip(), (row.get("stratum") or "").strip()
                    if cfp.name == "holdout_fit.csv" and not is_holdout_fit_split(sp):
                        continue
                    k = f"{sp}:{mt}[{st}]" if st and st.lower() not in ("national", "all", "") else f"{sp}:{mt}"
                    by_ss.setdefault(k, []).append(row)
        cal_sum: dict[str, Any] = {}
        for k, rows in by_ss.items():
            obs = [_to_float_safe(r.get("observed")) for r in rows]
            mod = [_to_float_safe(r.get("modeled")) for r in rows]
            lo = [_to_float_safe(r.get("ci_low") or r.get("modeled_low")) for r in rows]
            hi = [_to_float_safe(r.get("ci_high") or r.get("modeled_high")) for r in rows]
            pairs = [(o, m) for o, m in zip(obs, mod) if o is not None and m is not None]
            if not pairs:
                continue
            ov, mv = [o for o, _ in pairs], [m for _, m in pairs]
            s_obs = sum(abs(o) for o in ov)
            rel = [(m - o) / abs(o) for o, m in pairs if abs(o) > 1e-12]
            ratios = [h / l for l, h in zip(lo, hi) if l is not None and h is not None and l > 0]
            ci_t = [(o, l, h) for o, l, h in zip(obs, lo, hi) if o is not None and l is not None and h is not None]
            entry: dict[str, Any] = {
                "n": len(pairs),
                "wape": round(sum(abs(m - o) for o, m in pairs) / s_obs, 4) if s_obs > 0 else None,
                "bias": round(sum(rel) / len(rel), 4) if rel else None,
                "ci_cov": f"{sum(1 for o, l, h in ci_t if l <= o <= h)}/{len(ci_t)}" if ci_t else None,
                "median_pi_ratio": round(statistics.median(ratios), 2) if ratios else None,
            }
            if len(pairs) >= 3:
                if statistics.mean(ov) > 0:
                    entry["obs_cv"] = round(statistics.stdev(ov) / statistics.mean(ov), 3)
                if statistics.mean(mv) > 0:
                    entry["mod_cv"] = round(statistics.stdev(mv) / statistics.mean(mv), 3)
                if max(ov) > 0:
                    entry["peak_ratio"] = round(max(mv) / max(ov), 3)
                if abs(ov[0]) > 1e-12 and abs(mv[0]) > 1e-12:
                    entry["obs_chg"] = round((ov[-1] - ov[0]) / abs(ov[0]), 3)
                    entry["mod_chg"] = round((mv[-1] - mv[0]) / abs(mv[0]), 3)
            cal_sum[k] = entry
        ledger["calibration_fit_summary"] = cal_sum
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return out_path


def merge_specialist_issues(
    spec_objs: dict[str, dict[str, Any]],
    *,
    caps_high: tuple[tuple[str, int], ...] = (("math", 2), ("visual_cal", 1), ("policy_prose", 2)),
    max_total_high: int = 4,
    max_total_med: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate and priority-cap 3-way specialist findings to <=4 HIGH + <=2 MEDIUM."""
    high_issues, med_issues, seen = [], [], set()
    for skey, cap_h in caps_high:
        added_h = 0
        for it in (spec_objs.get(skey, {}).get("critical_issues") or []):
            if not isinstance(it, dict):
                continue
            raw_claim = next((it.get(k) for k in ("claim", "issue", "description", "summary", "title") if it.get(k)), None) or json.dumps(it, sort_keys=True, ensure_ascii=False)
            lv_tag = _norm_lever_key(it.get("lever_id") or it.get("lever") or "")
            claim_norm = re.sub(r"\W+", " ", str(raw_claim).lower()).strip()
            sig = f"{lv_tag}|{claim_norm}" if lv_tag else claim_norm
            if not claim_norm or sig in seen:
                continue
            sev = str(it.get("severity") or "HIGH").upper()
            entry = {**it, "specialist": skey, "claim": it.get("claim") or str(raw_claim)[:240]}
            if sev == "HIGH" and added_h < cap_h and len(high_issues) < max_total_high:
                seen.add(sig)
                high_issues.append(entry)
                added_h += 1
            elif sev == "MEDIUM" and len(med_issues) < max_total_med:
                seen.add(sig)
                med_issues.append(entry)
    return high_issues, med_issues


def _infer_stage_role(stage: dict[str, Any]) -> str:
    st_name = str(stage.get("stage", ""))
    inferred = "critic" if (("critic" in st_name or "autopsy" in st_name) and "repair" not in st_name) else "builder"
    role = str(stage.get("role") or inferred)
    return role if role in ("builder", "critic") else "builder"


def compute_exact_total_cost(stages: list[dict[str, Any]], builder_provider: str) -> tuple[float, float, float]:
    """Non-double-counted, multi-session-aware cost accounting (legacy and session-tagged)."""
    if not any("session_id" in s or "role" in s for s in stages):
        b_costs = [float(s.get("cost_usd") or 0.0) for s in stages if _infer_stage_role(s) == "builder"]
        b_cost = max(b_costs, default=0.0) if builder_provider == "claude" else sum(b_costs)
        c_cost = sum(float(s.get("cost_usd") or 0.0) for s in stages if _infer_stage_role(s) == "critic")
        return round(b_cost, 4), round(c_cost, 4), round(b_cost + c_cost, 4)

    reported_max: dict[tuple[str, str], float] = {}
    est_tail: dict[tuple[str, str], float] = {}
    inc_sum = {"builder": 0.0, "critic": 0.0}
    for s in stages:
        role, cost = _infer_stage_role(s), float(s.get("cost_usd") or 0.0)
        eff_sid = s.get("claude_session_id") or s.get("session_id")
        if s.get("cumulative_session") and eff_sid:
            key = (role, str(eff_sid))
            if s.get("cost_estimated"):
                est_tail[key] = est_tail.get(key, 0.0) + cost
            else:
                reported_max[key], est_tail[key] = max(reported_max.get(key, 0.0), cost), 0.0
        else:
            inc_sum[role] += cost
    keys = set(reported_max) | set(est_tail)
    b_cost = inc_sum["builder"] + sum(reported_max.get(k, 0.0) + est_tail.get(k, 0.0) for k in keys if k[0] == "builder")
    c_cost = inc_sum["critic"] + sum(reported_max.get(k, 0.0) + est_tail.get(k, 0.0) for k in keys if k[0] == "critic")
    return round(b_cost, 4), round(c_cost, 4), round(b_cost + c_cost, 4)


def evaluate_repair_progress(
    prev_best: dict[str, Any],
    curr: dict[str, Any],
    *,
    rel_tol: float = 0.05,
    prev_hard_codes: list[str] | tuple[str, ...] | None = None,
    curr_hard_codes: list[str] | tuple[str, ...] | None = None,
    allow_structural_wape_tradeoff: bool = False,
) -> tuple[str, str]:
    """Progress-based stopping & diminishing-returns decision rule (`stop_done`, `continue_improved`, `rollback_stop`, `stop_diminishing`)."""
    if curr.get("ok") and int(curr.get("n_high") or 0) == 0:
        return "stop_done", "verified_ok"

    # Issue #558 #1: Lexicographic deliverable-completeness gate ahead of raw hard-failure counts
    # so creating missing core Stage-2a deliverables (`calibration.json`) is never rolled back as a regression.
    p_miss = prev_best.get("missing_core_deliverables")
    c_miss = curr.get("missing_core_deliverables")
    if p_miss is not None and c_miss is not None:
        p_mi, c_mi = int(p_miss), int(c_miss)
        if c_mi < p_mi:
            return "continue_improved", f"created_core_deliverables:{p_mi}->{c_mi}"
        if c_mi > p_mi:
            return "rollback_stop", f"lost_core_deliverables:{p_mi}->{c_mi}"

    p_hard, c_hard = int(prev_best.get("n_hard") or 0), int(curr.get("n_hard") or 0)
    p_w, c_w = _to_float_safe(prev_best.get("primary_wape")), _to_float_safe(curr.get("primary_wape"))
    if c_hard > p_hard:
        if (
            allow_structural_wape_tradeoff and c_hard == p_hard + 1
            and p_w is not None and c_w is not None and p_w > 1e-6 and ((p_w - c_w) / p_w) >= 0.30
            and prev_hard_codes is not None and curr_hard_codes is not None
        ):
            prev_set, curr_set = set(prev_hard_codes), set(curr_hard_codes)
            cleared_rolling = bool({"FIT_ROLLING_WAPE", "FIT_ROLLING_COLLAPSE"} & (prev_set - curr_set))
            if cleared_rolling and not ((curr_set - prev_set) & _CRITICAL_TECHNICAL_HARD_CODES):
                return "continue_improved", f"structural_wape_breakthrough:{(p_w - c_w) / p_w:.1%}"
        return "rollback_stop", f"regressed_hard_failures:{p_hard}->{c_hard}"
    if c_hard < p_hard:
        return "continue_improved", f"cleared_hard_failures:{p_hard}->{c_hard}"

    p_high, c_high = int(prev_best.get("n_high") or 0), int(curr.get("n_high") or 0)
    if c_high > p_high:
        return "rollback_stop", f"regressed_high_critiques:{p_high}->{c_high}"
    if c_high < p_high:
        return "continue_improved", f"resolved_high_critiques:{p_high}->{c_high}"

    p_b, c_b = _to_float_safe(prev_best.get("bench_pass_frac")), _to_float_safe(curr.get("bench_pass_frac"))
    if p_b is not None and c_b is not None:
        if c_b - p_b >= 0.05:
            return "continue_improved", f"benchmarks_improved:{p_b:.2f}->{c_b:.2f}"
        if p_b - c_b >= 0.05:
            return "rollback_stop", f"benchmarks_regressed:{p_b:.2f}->{c_b:.2f}"

    if p_w is not None and c_w is not None and p_w > 1e-6:
        rel_gain = (p_w - c_w) / p_w
        if rel_gain >= float(rel_tol):
            return "continue_improved", f"wape_improved:{rel_gain:.1%}"
        if rel_gain <= -float(rel_tol):
            return "rollback_stop", f"wape_regressed:{-rel_gain:.1%}"

    p_strat = str(prev_best.get("headline_strategy") or "").strip()
    c_strat = str(curr.get("headline_strategy") or "").strip()
    if p_strat and c_strat and p_strat != c_strat:
        return "continue_improved", "policy_ranking_changed"
    return "stop_diminishing", "marginal_gain_below_threshold"


def _ignore_symlinks(src: str, names: list[str]) -> list[str]:
    """shutil.copytree ignore filter skipping symlinks (including dangling ones)."""
    return [n for n in names if os.path.islink(os.path.join(src, n))]


def _rmtree_safe(path: Path) -> None:
    """Remove `path`, safely restoring owner write/exec bits on read-only non-symlink dirs/files (Py3.10-3.15)."""
    p_root = Path(path)
    if not p_root.exists() and not p_root.is_symlink():
        return
    if p_root.is_symlink() or p_root.is_file():
        try:
            if not p_root.is_symlink():
                os.chmod(p_root, 0o600)
            p_root.unlink()
        except OSError:
            pass
        return

    # Pre-pass: ensure owner rwx on all non-symlink directories (top-down so restricted dirs become traversable)
    # and owner rw on regular files without ever following symlinks.
    def _unlock_tree(cur_dir: str) -> None:
        if os.path.islink(cur_dir):
            return
        try:
            st = os.lstat(cur_dir)
            if (st.st_mode & 0o700) != 0o700:
                os.chmod(cur_dir, (st.st_mode & 0o7777) | 0o700)
        except OSError:
            return
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    ep = entry.path
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        _unlock_tree(ep)
                    else:
                        try:
                            fst = entry.stat(follow_symlinks=False)
                            if (fst.st_mode & 0o600) != 0o600:
                                os.chmod(ep, (fst.st_mode & 0o7777) | 0o600)
                        except OSError:
                            pass
        except OSError:
            pass

    _unlock_tree(str(p_root))

    def _on_err(func: Any, p: str, _exc: Any) -> None:
        try:
            par = os.path.dirname(p)
            if par and not os.path.islink(par):
                os.chmod(par, 0o700)
            if not os.path.islink(p):
                os.chmod(p, 0o700 if os.path.isdir(p) else 0o600)
            func(p)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(p_root, onexc=_on_err)
    else:
        shutil.rmtree(p_root, onerror=_on_err)


def score_workspace_state(app_dir: Path, vrep: dict[str, Any], *, n_high_critiques: int = 0) -> dict[str, Any]:
    """Compute deterministic lexicographic progress score for diminishing-returns stopping & rollback."""
    met = vrep.get("metrics") if isinstance(vrep.get("metrics"), dict) else {}
    primary_wape = next((v for k in ("rolling_origin_wape", "free_run_wape", "train_wape") if (v := _to_float_safe(met.get(k))) is not None), None)
    if primary_wape is None and (fit_p := app_dir / "output" / "calibration_fit.csv").is_file():
        pairs: list[tuple[float, float]] = []
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    sp = (r.get("split") or "").strip().lower()
                    if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                        continue
                    obs, mod = _to_float_safe(r.get("observed")), _to_float_safe(r.get("modeled") if "modeled" in r else r.get("predicted"))
                    if obs is not None and mod is not None:
                        pairs.append((obs, mod))
        except OSError:
            pass
        if pairs and (den := sum(abs(o) for o, _ in pairs)) > 1e-12:
            primary_wape = round(sum(abs(m - o) for o, m in pairs) / den, 4)

    cdoc = _read_json_safe(app_dir / "output" / "calibration.json")
    brep = cdoc.get("benchmark_replay") if isinstance(cdoc, dict) else None
    items = (
        [x for x in brep if isinstance(x, dict)] if isinstance(brep, list)
        else [x for v in brep.values() if isinstance(v, list) for x in v if isinstance(x, dict)] if isinstance(brep, dict)
        else []
    )
    bench_frac = round(sum(1 for x in items if x.get("passed") is True) / len(items), 4) if items else None

    headline_strategy = ""
    if isinstance(adoc := _read_json_safe(app_dir / "output" / "answer.json"), dict):
        dec = adoc.get("decisions") if isinstance(adoc.get("decisions"), dict) else {}
        headline_strategy = str(adoc.get("recommended_strategy") or dec.get("primary_recommendation") or adoc.get("optimal_strategy") or "").strip()[:120]

    # Issue #558 #1: Count missing/empty core deliverables so first-time creation ranks ahead of internal diagnostics
    core_reqs: list[str] = ["output/calibration.json", "output/calibration_fit.csv"]
    dc_p = app_dir / "decision_contract.yaml"
    if dc_p.is_file() and not dc_p.is_symlink():
        try:
            import yaml as _yaml
            dc_doc = _yaml.safe_load(dc_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(dc_doc, dict) and dc_doc.get("pivotal_targets"):
                core_reqs.append("output/pivotal_target_checks.json")
        except Exception:
            pass
    if str(vrep.get("stage") or "").strip().lower() == "full":
        core_reqs.extend(["model/reproduce.py", "output/scenarios.csv", "output/sensitivity.json", "output/answer.json", "output/report.md"])
    missing_core = sum(
        1 for rel in core_reqs
        if not ((p := app_dir / rel).is_file() and not p.is_symlink() and p.stat().st_size > 0)
    )

    return {
        "ok": bool(vrep.get("ok")), "n_hard": len(vrep.get("hard_failures") or []),
        "missing_core_deliverables": int(missing_core),
        "n_high": int(n_high_critiques), "bench_pass_frac": bench_frac,
        "primary_wape": primary_wape, "headline_strategy": headline_strategy,
    }


def save_workspace_snapshot(app_dir: Path, target_dir: Path, *, checkpoint: dict[str, Any] | None = None) -> None:
    """Atomically snapshot model/, output/, data_collected/, decision_contract.yaml, and intervention_contract.yaml (symlink-safe)."""
    dst_snap = target_dir.resolve()
    dst_snap.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="v3_snap_tmp_", dir=str(dst_snap.parent)))
    try:
        for sub in ("model", "output", "data_collected"):
            if (src := app_dir / sub).is_dir() and not src.is_symlink():
                _copy_tree_safe(src, staging / sub)
        for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
            if (cf := app_dir / c_name).is_file() and not cf.is_symlink():
                shutil.copy2(cf, staging / c_name)
        if checkpoint is not None:
            checkpoint["files"] = handoff.artifact_hashes(staging, include_brief=True)
            (staging / "checkpoint.json").write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
        old_snap = dst_snap.with_name(dst_snap.name + ".old")
        if old_snap.exists():
            _rmtree_safe(old_snap)
        if dst_snap.exists():
            dst_snap.rename(old_snap)
        staging.rename(dst_snap)
        if old_snap.exists():
            _rmtree_safe(old_snap)
    except Exception:
        _rmtree_safe(staging)
        raise


def restore_workspace_snapshot(app_dir: Path, source_dir: Path, *, exact: bool = False, seal_mgr: Any = None) -> bool:
    """Restore a workspace snapshot cleanly while preserving HoldoutSealManager invariants."""
    src_snap = source_dir.resolve()
    if not src_snap.is_dir():
        return False
    for sub in ("model", "output", "data_collected"):
        src, dst = src_snap / sub, app_dir / sub
        if src.is_dir() or exact:
            if dst.is_symlink():
                dst.unlink()
            elif dst.exists():
                _rmtree_safe(dst)
            if src.is_dir():
                _copy_tree_safe(src, dst, dirs_exist_ok=True)
            else:
                dst.mkdir(exist_ok=True)
    for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
        if (cf := src_snap / c_name).is_file() and not cf.is_symlink():
            dst_cf = app_dir / c_name
            if dst_cf.is_symlink():
                dst_cf.unlink()
            shutil.copy2(cf, dst_cf)
        elif exact:
            (app_dir / c_name).unlink(missing_ok=True)
    if seal_mgr is not None:
        seal_mgr.enforce_seal_state()
    return True
