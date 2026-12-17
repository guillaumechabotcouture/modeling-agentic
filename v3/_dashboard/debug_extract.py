"""Live debug forensics, verifier summaries, log activity parsing, and holdout-seal resolution."""
from __future__ import annotations

import json
import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

from v3._dashboard.common import (
    _HOLDOUT_DATA_FILE_RE,
    _HOLDOUT_KEY_RE,
    _as_list,
    _canon_hyp_key,
    _clean_metric_scalar,
    _confine_regular_file,
    _contains_holdout_disclosure,
    _first_not_none,
    _is_confined_dir,
    _is_holdout_fit_split,
    _is_holdout_hyp_key,
    _is_post_unlock_stage_name,
    _is_sealed_forbidden_key,
    _iter_stage_logs,
    _mask_secrets,
    _match_key_ci,
    _read_bounded_bytes,
    _read_json_status,
    _read_log_tail,
    _read_log_tail_info,
    _round_sig,
    _safe_json,
    _safe_json_any,
    _safe_yaml,
    _sanitize_json,
    _scrub_sealed_json_tree,
    _stage_name_from_log,
    _to_float,
)

def _summarize_verify_report(raw: dict[str, Any], *, allow_holdout: bool) -> dict[str, Any]:
    """Build a compact, holdout-seal-safe summary of a verifier report JSON."""
    if not raw:
        return {
            "present": False,
            "ok": None,
            "stage": "",
            "hard_codes": [],
            "hard_failures": [],
            "warnings": [],
            "n_hard_failures_total": 0,
            "n_warnings_total": 0,
            "withheld_while_sealed": 0,
            "key_metrics": {},
        }
    metrics_raw = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    safe_keys = (
        "train_wape",
        "rolling_origin_wape",
        "rolling_origin_host_persistence_wape",
        "posterior_ess",
        "posterior_pareto_k",
        "max_rolling_fold_rhat",
        "deep_ess_status",
        "solver_conservation_ok",
        "step_halving_recomputed_max_rel_diff",
        "dt_halving_max_rel_diff",
        "burnin_stationarity_max_rel_drift",
        "burnin_dt_matches_prod_dt",
        "physical_ordering_constraints_declared",
        "synthetic_recovery_min_ess",
        "train_max_abs_lag1_autocorr",
    )
    holdout_keys = (
        "holdout_wape",
        "holdout_ci_coverage",
        "holdout_r2",
        "holdout_host_persistence_wape",
        "holdout_program_conditioned_present",
    )
    key_metrics: dict[str, Any] = {}
    for k in safe_keys:
        if k in metrics_raw:
            v = metrics_raw.get(k)
            if isinstance(v, (bool, str, int, float)) or v is None:
                cv = _clean_metric_scalar(v)
                if not allow_holdout and isinstance(cv, str) and _contains_holdout_disclosure(cv):
                    continue
                key_metrics[k] = cv
    if allow_holdout:
        for k in holdout_keys:
            if k in metrics_raw:
                v = metrics_raw.get(k)
                if isinstance(v, (bool, str, int, float)) or v is None:
                    key_metrics[k] = _clean_metric_scalar(v)

    raw_hfs = [str(x) for x in _as_list(raw.get("hard_failures")) if x is not None]
    raw_warns = [str(x) for x in _as_list(raw.get("warnings")) if x is not None]
    raw_codes = [str(x) for x in _as_list(raw.get("hard_codes")) if x is not None]

    withheld = 0
    if allow_holdout:
        hfs = [_mask_secrets(x)[:400] for x in raw_hfs]
        warns = [_mask_secrets(x)[:360] for x in raw_warns]
        hcodes = raw_codes
    else:
        hfs = []
        for x in raw_hfs:
            if _contains_holdout_disclosure(x):
                withheld += 1
                hfs.append("[withheld while holdout seal active]")
            else:
                hfs.append(_mask_secrets(x)[:400])
        warns = []
        for x in raw_warns:
            if _contains_holdout_disclosure(x):
                withheld += 1
            else:
                warns.append(_mask_secrets(x)[:360])
        hcodes = [c for c in raw_codes if not _contains_holdout_disclosure(c)]

    return {
        "present": True,
        "ok": raw.get("ok") if isinstance(raw.get("ok"), bool) else None,
        "stage": str(raw.get("stage") or ""),
        "hard_codes": hcodes[:30],
        "hard_failures": hfs[:30],
        "warnings": warns[:30],
        "n_hard_failures_total": len(raw_hfs),
        "n_warnings_total": len(warns),
        "withheld_while_sealed": withheld,
        "key_metrics": key_metrics,
    }


def _parse_log_tail_activity(log_path: Path, *, max_events: int = 25, allow_holdout: bool = True) -> dict[str, Any]:
    """Extract latest heartbeat and last `max_events` non-heartbeat human-readable events from a stage log tail."""
    try:
        mt = log_path.stat().st_mtime
    except OSError:
        mt = 0.0
    now = time.time()
    log_age_s = round(max(0.0, now - mt), 1) if mt > 0 else None
    tail, cap_hit = _read_log_tail_info(log_path, max_bytes=131072)
    events: list[dict[str, str]] = []
    heartbeat: dict[str, Any] | None = None
    last_was_heartbeat = False

    def _push(kind: str, text: str) -> None:
        raw_one = " ".join(str(text or "").split())
        if not raw_one:
            return
        if not allow_holdout and _contains_holdout_disclosure(raw_one):
            return
        cleaned = _mask_secrets(raw_one)[:280]
        if cleaned:
            events.append({"kind": kind, "text": cleaned})

    for raw_ln in tail.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("{"):
            if not ln.endswith("}"):
                # Discard truncated/incomplete JSON lines so partial user/tool_result records never leak
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            ev_type = str(obj.get("type") or "")
            if ev_type == "tool_progress":
                el = _to_float(obj.get("elapsed_time_seconds"))
                heartbeat = {
                    "tool_name": str(obj.get("tool_name") or "tool"),
                    "elapsed_s": round(el, 1) if el is not None else None,
                    "age_s": log_age_s,
                    "stale": bool(log_age_s is not None and log_age_s > 180.0),
                }
                last_was_heartbeat = True
                continue
            last_was_heartbeat = False
            if ev_type == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                for blk in _as_list(msg.get("content")):
                    if not isinstance(blk, dict):
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "tool_use":
                        tname = str(blk.get("name") or "tool")
                        tinp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                        arg_preview = str(
                            tinp.get("command")
                            or tinp.get("file_path")
                            or tinp.get("path")
                            or tinp.get("pattern")
                            or tinp.get("description")
                            or ""
                        )
                        _push("TOOL", f"{tname}: {arg_preview}" if arg_preview else tname)
                    elif btype == "text":
                        txt = str(blk.get("text") or "").strip()
                        if txt:
                            _push("MSG", txt)
                continue
            if ev_type == "result":
                sub = str(obj.get("subtype") or "done")
                dur = _to_float(obj.get("duration_ms"))
                cost = _to_float(obj.get("total_cost_usd"))
                parts = [f"stage result: {sub}"]
                if obj.get("is_error"):
                    parts.append("ERROR")
                if dur is not None:
                    parts.append(f"{dur / 1000.0:.1f}s")
                if cost is not None:
                    parts.append(f"${cost:.2f}")
                _push("RESULT", " · ".join(parts))
                continue
            if ev_type in ("item.started", "item.completed"):
                item = obj.get("item") if isinstance(obj.get("item"), dict) else {}
                itype = str(item.get("type") or "")
                tag = "CMD" if ev_type == "item.started" else "DONE"
                if itype == "command_execution":
                    cmd_txt = str(item.get("command") or "")
                    ec = item.get("exit_code")
                    suffix = f" [rc={ec}]" if (ev_type == "item.completed" and ec is not None) else ""
                    masked_cmd = _mask_secrets(" ".join(cmd_txt.split()))
                    _push(tag, f"{masked_cmd[:240]}{suffix}")
                elif itype == "agent_message" and ev_type == "item.completed":
                    _push("MSG", str(item.get("text") or ""))
                elif itype == "file_change" and ev_type == "item.completed":
                    ch = [str(c.get("path") or "") for c in _as_list(item.get("changes")) if isinstance(c, dict)]
                    _push("EDIT", ", ".join(ch[:6]) or "file_change")
                continue
            if ev_type == "turn.completed":
                usg = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                _push("RESULT", f"turn completed (in={usg.get('input_tokens', 0)}, out={usg.get('output_tokens', 0)})")
                continue
            if ev_type == "system":
                sub = str(obj.get("subtype") or "")
                if sub:
                    _push("SYS", f"system:{sub}")
                continue
            continue
        last_was_heartbeat = False
        if "[calib:" in ln:
            _push("CALIB", ln)
        elif ln.startswith("[v3]") or "TIMEOUT" in ln or "ERROR" in ln or "Traceback" in ln:
            _push("WARN", ln)
        else:
            _push("LOG", ln)

    if heartbeat is not None:
        heartbeat["active"] = bool(last_was_heartbeat and not heartbeat.get("stale"))
    return {
        "active_log": log_path.name,
        "log_stage": _stage_name_from_log(log_path),
        "log_age_s": log_age_s,
        "heartbeat": heartbeat,
        "tail_truncated": bool(cap_hit),
        "recent_events": events[-max_events:],
    }


_PRE_POLICY_CRITIC_SOURCES = frozenset({
    "pre_policy_visual",
    "pre_policy_mechanistic",
    "pre_policy_mech",
    "calibration_verifier",
    "pivotal_target",
    "pivotal_targets",
    "stage2a5_finding_recheck",
    "stage2a5_pivotal_backtrack_recheck",
})


def _canonical_critic_source(src: str) -> str:
    low = str(src or "").strip().lower()
    if low in ("pre_policy_mech", "mech", "mechanistic"):
        return "pre_policy_mechanistic"
    if low in ("visual",):
        return "pre_policy_visual"
    return low or "critic"


def _is_pre_policy_finding_source(src: str) -> bool:
    low = _canonical_critic_source(src)
    if low in _PRE_POLICY_CRITIC_SOURCES:
        return True
    return low.startswith(("pre_policy_", "pivotal_target", "stage2a", "calibration_"))


def _extract_live_debug(
    app_dir: Path,
    log_dir: Path | None,
    *,
    allow_holdout: bool,
) -> dict[str, Any]:
    """Extract holdout-seal-safe live progress, verifier gates, pivotal checks, critic findings & decision trace."""
    out_ok = (app_dir / "output").is_dir() and not (app_dir / "output").is_symlink()
    log_ok = log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink()

    # 1. Policy gate artifact (pre-holdout decision)
    pg_raw = _safe_json(app_dir / "output" / "policy_gate.json") if out_ok else {}
    policy_gate: dict[str, Any]
    if pg_raw:
        pg_reason = _mask_secrets(str(pg_raw.get("policy_gate_reason") or ""))[:180]
        if not allow_holdout and _contains_holdout_disclosure(pg_reason):
            pg_reason = "[withheld while holdout seal active]"
        pg_codes = [str(c) for c in _as_list(pg_raw.get("hard_codes")) if c is not None and (allow_holdout or not _contains_holdout_disclosure(str(c)))][:20]
        pg_cavs = [_mask_secrets(str(c))[:180] for c in _as_list(pg_raw.get("soft_caveats")) if c is not None and (allow_holdout or not _contains_holdout_disclosure(str(c)))][:20]
        policy_gate = {
            "present": True,
            "policy_admitted": pg_raw.get("policy_admitted"),
            "ready_for_policy_runs": pg_raw.get("ready_for_policy_runs"),
            "policy_gate_reason": pg_reason,
            "study_admission": str(pg_raw.get("study_admission") or ""),
            "hard_codes": pg_codes,
            "soft_caveats": pg_cavs,
        }
    else:
        policy_gate = {"present": False}

    # 2. Verifier reports (cal is pre-holdout; full is post-holdout and redacted while sealed)
    vcal_raw = _safe_json(app_dir / "v3_verify_cal_report.json")
    if not vcal_raw and log_ok and log_dir is not None:
        vcal_raw = _safe_json(log_dir / "v3_verify_cal_report.json")
    verify_cal = _summarize_verify_report(vcal_raw, allow_holdout=allow_holdout)

    vfull_candidates = [app_dir / "v3_verify_report.json"]
    if out_ok:
        vfull_candidates.append(app_dir / "output" / "verifier_report.json")
    if log_ok and log_dir is not None:
        vfull_candidates.append(log_dir / "v3_verify_report.json")
    vfull_exists = any(p.is_file() and not p.is_symlink() and not p.parent.is_symlink() for p in vfull_candidates)
    if allow_holdout:
        vfull_raw: dict[str, Any] = {}
        for p in vfull_candidates:
            vfull_raw = _safe_json(p)
            if vfull_raw:
                break
        verify_full = _summarize_verify_report(vfull_raw, allow_holdout=True)
    else:
        verify_full = {
            "present": False,
            "redacted_while_sealed": bool(vfull_exists),
            "ok": None,
            "stage": "",
            "hard_codes": [],
            "hard_failures": [],
            "warnings": [],
            "n_hard_failures_total": 0,
            "n_warnings_total": 0,
            "withheld_while_sealed": 0,
            "key_metrics": {},
        }

    # 3. Pivotal target checks (authoritative verifier results FIRST, then agent-written checks fill missing detail)
    piv_by_id: dict[str, dict[str, Any]] = {}
    vcal_piv = ((vcal_raw.get("metrics") or {}).get("pivotal_target_results") if isinstance(vcal_raw.get("metrics"), dict) else None)
    vcal_piv_list: list[Any] = []
    if isinstance(vcal_piv, list):
        vcal_piv_list = vcal_piv
    elif isinstance(vcal_piv, dict):
        vcal_piv_list = [{"target_id": k, **v} for k, v in vcal_piv.items() if isinstance(v, dict)]

    piv_file = _safe_json_any(app_dir / "output" / "pivotal_target_checks.json") if out_ok else None
    piv_list: list[Any] = []
    if isinstance(piv_file, list):
        piv_list = piv_file
    elif isinstance(piv_file, dict):
        for k in ("targets", "checks", "results", "pivotal_targets"):
            if isinstance(piv_file.get(k), list):
                piv_list = piv_file[k]
                break
        else:
            piv_list = [{"target_id": k, **v} for k, v in piv_file.items() if isinstance(v, dict)]

    for is_authoritative, src_item in [(True, x) for x in vcal_piv_list] + [(False, x) for x in piv_list]:
        if not isinstance(src_item, dict):
            continue
        tid = str(src_item.get("target_id") or src_item.get("id") or src_item.get("name") or "").strip()
        if not tid:
            continue
        if not allow_holdout:
            fit_ref = str(src_item.get("fit_row_ref") or "")
            sp_tag = str(src_item.get("split") or "")
            if _HOLDOUT_KEY_RE.search(tid) or _contains_holdout_disclosure(tid) or _contains_holdout_disclosure(fit_ref) or (sp_tag and _is_holdout_fit_split(sp_tag)):
                continue
        cur = piv_by_id.setdefault(tid, {"target_id": tid})
        if cur.get("observed") is None:
            cur["observed"] = _to_float(_first_not_none(src_item.get("observed_anchor"), src_item.get("observed"), src_item.get("target_value")))
        if cur.get("modeled") is None:
            cur["modeled"] = _to_float(_first_not_none(src_item.get("modeled_point"), src_item.get("modeled"), src_item.get("modeled_value")))
        if cur.get("ci_low") is None:
            cur["ci_low"] = _to_float(src_item.get("ci_low"))
        if cur.get("ci_high") is None:
            cur["ci_high"] = _to_float(src_item.get("ci_high"))
        if cur.get("abs_error") is None:
            cur["abs_error"] = _to_float(src_item.get("abs_error"))
        if cur.get("max_abs_error") is None:
            cur["max_abs_error"] = _to_float(_first_not_none(src_item.get("max_abs_error"), src_item.get("tolerance"), src_item.get("tol")))
        p_val = _first_not_none(src_item.get("passed"), src_item.get("within_tolerance"), src_item.get("ok"))
        if isinstance(p_val, bool) and (is_authoritative or cur.get("passed") is None):
            cur["passed"] = p_val
        ci_cov = _first_not_none(src_item.get("ci_covers_anchor"), src_item.get("ci_covers"))
        if isinstance(ci_cov, bool) and (is_authoritative or cur.get("ci_covers_anchor") is None):
            cur["ci_covers_anchor"] = ci_cov
        if not cur.get("units") and src_item.get("units"):
            cur["units"] = _mask_secrets(str(src_item.get("units")))[:100]
        claims_raw = _as_list(src_item.get("affected_claims")) or _as_list(src_item.get("claims"))
        if claims_raw and not cur.get("claims"):
            cur["claims"] = [str(c) for c in claims_raw if c][:10]
    pivotal_targets: list[dict[str, Any]] = []
    for item in piv_by_id.values():
        if item.get("abs_error") is None and item.get("observed") is not None and item.get("modeled") is not None:
            item["abs_error"] = round(abs(item["modeled"] - item["observed"]), 4)
        if item.get("passed") is None and item.get("abs_error") is not None and item.get("max_abs_error") is not None:
            item["passed"] = bool(item["abs_error"] <= item["max_abs_error"] + 1e-12)
        item.setdefault("claims", [])
        item.setdefault("units", "")
        pivotal_targets.append(item)
    pivotal_targets.sort(key=lambda r: (0 if r.get("passed") is False else (1 if r.get("passed") is None else 2), r["target_id"]))

    # 4. Critic HIGH findings & claim review summary (strictly pre-policy only while sealed)
    critic_findings: list[dict[str, Any]] = []
    seen_crit_ids: set[tuple[str, str]] = set()
    seen_crit_text: set[tuple[str, str]] = set()

    def _add_critic_obj(source: str, obj: dict[str, Any]) -> None:
        if not isinstance(obj, dict):
            return
        canon_src = _canonical_critic_source(source)
        if not allow_holdout and not _is_pre_policy_finding_source(canon_src):
            return
        verdict = str(obj.get("verdict") or "")
        for iss in _as_list(obj.get("critical_issues")):
            if not isinstance(iss, dict):
                continue
            sev = str(iss.get("severity") or "HIGH").upper()
            if sev not in ("HIGH", "CRITICAL"):
                continue
            cid = str(iss.get("id") or iss.get("review_id") or "").strip()
            summary_txt = str(
                iss.get("claim")
                or iss.get("issue")
                or iss.get("description")
                or iss.get("summary")
                or iss.get("finding")
                or ""
            ).strip()
            if not summary_txt and isinstance(iss.get("claim_links"), dict):
                summary_txt = "; ".join(f"{k}: {v}" for k, v in list(iss["claim_links"].items())[:2])
            if not summary_txt:
                summary_txt = str(obj.get("summary") or "")
            if not allow_holdout and _contains_holdout_disclosure(summary_txt):
                continue
            norm_txt = " ".join(summary_txt.lower().split())[:100]
            id_sig = (canon_src, cid.lower()) if cid else None
            txt_sig = (canon_src, norm_txt) if norm_txt else None
            if (id_sig and id_sig in seen_crit_ids) or (txt_sig and txt_sig in seen_crit_text):
                continue
            if id_sig:
                seen_crit_ids.add(id_sig)
            if txt_sig:
                seen_crit_text.add(txt_sig)
            critic_findings.append({
                "source": canon_src,
                "verdict": verdict,
                "id": cid,
                "severity": sev,
                "axis": str(iss.get("axis") or ""),
                "decision_impact": str(iss.get("decision_impact") or ""),
                "root_cause": str(iss.get("root_cause") or ""),
                "affected_claims": [str(c) for c in _as_list(iss.get("affected_claims")) if c][:8],
                "summary": _mask_secrets(summary_txt)[:320],
            })

    pre_crit = _safe_json(app_dir / "cal_pre_policy_critique.json")
    if pre_crit:
        _add_critic_obj("pre_policy_visual", pre_crit.get("visual") or {})
        _add_critic_obj("pre_policy_mechanistic", pre_crit.get("mechanistic") or {})
        for mh in _as_list(pre_crit.get("merged_high")):
            if isinstance(mh, dict):
                gate_tag = _canonical_critic_source(str(mh.get("pre_policy_gate") or "merged"))
                if not gate_tag.startswith("pre_policy_"):
                    gate_tag = f"pre_policy_{gate_tag}"
                _add_critic_obj(gate_tag, {"verdict": "REVISE", "critical_issues": [mh]})
    if allow_holdout:
        cm_crit = _safe_json(app_dir / "cross_model_critique.json")
        if cm_crit:
            _add_critic_obj("cross_model", cm_crit)

    claim_rev: dict[str, Any] = {}
    if allow_holdout:
        claim_rev = _safe_json(app_dir / "output" / "claim_review.json") if out_ok else {}
        if not claim_rev and log_ok and log_dir is not None:
            claim_rev = _safe_json(log_dir / "claim_review.json") or _safe_json(log_dir / "pre_policy_claim_review.json")
    else:
        # While sealed, trust ONLY host-owned pre_policy_claim_review.json in log_dir (never agent-writable output/claim_review.json)
        if log_ok and log_dir is not None:
            claim_rev = _safe_json(log_dir / "pre_policy_claim_review.json")

    tier_counts: dict[str, int] = {}
    if isinstance(claim_rev.get("claims"), dict):
        for cinfo in claim_rev["claims"].values():
            if isinstance(cinfo, dict):
                t = str(cinfo.get("tier") or "unknown")
                tier_counts[t] = tier_counts.get(t, 0) + 1
    elif isinstance(pg_raw.get("claim_tiers"), dict):
        for t in pg_raw["claim_tiers"].values():
            ts = str(t or "unknown")
            tier_counts[ts] = tier_counts.get(ts, 0) + 1
    for cr_f in _as_list(claim_rev.get("findings")):
        if not isinstance(cr_f, dict):
            continue
        if str(cr_f.get("status") or "").lower() in ("resolved", "closed"):
            continue
        sev = str(cr_f.get("severity") or "HIGH").upper()
        if sev not in ("HIGH", "CRITICAL"):
            continue
        canon_src = _canonical_critic_source(str(cr_f.get("review_source") or "claim_review"))
        if not allow_holdout and not _is_pre_policy_finding_source(canon_src):
            continue
        claim_txt = str(cr_f.get("claim") or "")
        if not allow_holdout and _contains_holdout_disclosure(claim_txt):
            continue
        rid = str(cr_f.get("review_id") or "").strip()
        norm_txt = " ".join(claim_txt.lower().split())[:100]
        id_sig = (canon_src, rid.lower()) if rid else None
        txt_sig = (canon_src, norm_txt) if norm_txt else None
        if (id_sig and id_sig in seen_crit_ids) or (txt_sig and txt_sig in seen_crit_text):
            continue
        if id_sig:
            seen_crit_ids.add(id_sig)
        if txt_sig:
            seen_crit_text.add(txt_sig)
        critic_findings.append({
            "source": canon_src,
            "verdict": str(cr_f.get("status") or "open"),
            "id": rid,
            "severity": sev,
            "axis": str(cr_f.get("axis") or ""),
            "decision_impact": str(cr_f.get("decision_impact") or ""),
            "root_cause": str(cr_f.get("root_cause") or ""),
            "affected_claims": [str(c) for c in _as_list(cr_f.get("affected_claims")) if c][:8],
            "summary": _mask_secrets(claim_txt)[:320],
        })

    # 5. Orchestrator decision trace (decision_trace.jsonl OR decision_trace.jsonl.gz; newest valid wins)
    repair_decisions: list[dict[str, Any]] = []
    if log_ok and log_dir is not None:
        dt_cands: list[tuple[float, int, Path]] = []
        for pref_rank, name in ((1, "decision_trace.jsonl.gz"), (0, "decision_trace.jsonl")):
            cand = log_dir / name
            if cand.is_file() and not cand.is_symlink():
                try:
                    dt_cands.append((cand.stat().st_mtime, pref_rank, cand))
                except OSError:
                    continue
        if dt_cands:
            dt_cands.sort(reverse=True)
            dt_path = dt_cands[0][2]
            for ln in _read_log_tail(dt_path, max_bytes=131072).splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                gate = str(rec.get("gate") or "")
                reason_raw = str(rec.get("reason") or "")
                if not allow_holdout and (_is_post_unlock_stage_name(gate) or _contains_holdout_disclosure(gate) or _contains_holdout_disclosure(reason_raw)):
                    continue
                inp = rec.get("inputs") if isinstance(rec.get("inputs"), dict) else {}
                cand = rec.get("candidate") if isinstance(rec.get("candidate"), dict) else {}
                details: list[str] = []
                prev_sc = inp.get("prev_score") if isinstance(inp.get("prev_score"), dict) else (inp.get("prev_best") if isinstance(inp.get("prev_best"), dict) else None)
                curr_sc = cand.get("curr_score") if isinstance(cand.get("curr_score"), dict) else None
                if "prev_hards" in inp and "after_hards" in cand:
                    details.append(f"hards {inp.get('prev_hards')} -> {cand.get('after_hards')}")
                elif prev_sc is not None and curr_sc is not None:
                    details.append(f"hards {prev_sc.get('n_hard')} -> {curr_sc.get('n_hard')}")
                if isinstance(inp.get("before_open_pivotal"), list) and isinstance(cand.get("after_open_pivotal"), list):
                    details.append(f"open_pivotal {len(inp['before_open_pivotal'])} -> {len(cand['after_open_pivotal'])}")
                if cand.get("waves_executed") is not None:
                    details.append(f"waves={cand.get('waves_executed')}, probes={cand.get('n_probes_run')}")
                if isinstance(inp.get("hard_codes"), list) and inp["hard_codes"]:
                    safe_codes = [str(c) for c in inp["hard_codes"][:5] if allow_holdout or not _contains_holdout_disclosure(str(c))]
                    if safe_codes:
                        details.append("codes=" + ",".join(safe_codes))
                detail_str = _mask_secrets(" · ".join(details))[:240]
                if not allow_holdout and _contains_holdout_disclosure(detail_str):
                    detail_str = ""
                repair_decisions.append({
                    "ts": str(rec.get("ts") or ""),
                    "gate": gate,
                    "decision": str(rec.get("decision") or ""),
                    "reason": _mask_secrets(reason_raw)[:180],
                    "elapsed_s": _to_float(rec.get("elapsed_s")),
                    "total_cost_usd": _to_float(rec.get("total_cost_usd")),
                    "detail": detail_str,
                })
    repair_decisions = repair_decisions[-40:]

    # 6. Live activity tail from newest allowed stage log (excludes post-unlock logs while sealed)
    live_activity: dict[str, Any] = {
        "active_log": "",
        "log_stage": "",
        "log_age_s": None,
        "heartbeat": None,
        "tail_truncated": False,
        "recent_events": [],
    }
    if log_ok and log_dir is not None:
        logs = _iter_stage_logs(log_dir)
        if not allow_holdout:
            logs = [(mt, p) for mt, p in logs if not _is_post_unlock_stage_name(_stage_name_from_log(p))]
        if logs:
            live_activity = _parse_log_tail_activity(logs[-1][1], max_events=25, allow_holdout=allow_holdout)

    active_verify = verify_full if (allow_holdout and verify_full.get("present")) else verify_cal
    n_hard = int(active_verify.get("n_hard_failures_total") or len(active_verify.get("hard_failures") or []))
    n_warn = int(active_verify.get("n_warnings_total") or len(active_verify.get("warnings") or []))
    n_piv_pass = sum(1 for r in pivotal_targets if r.get("passed") is True)
    n_piv_miss = sum(1 for r in pivotal_targets if r.get("passed") is False)
    n_piv_unknown = sum(1 for r in pivotal_targets if r.get("passed") is None)
    n_rollbacks = sum(1 for d in repair_decisions if "rollback" in str(d.get("decision") or "").lower())

    return {
        "policy_gate": policy_gate,
        "verify_cal": verify_cal,
        "verify_full": verify_full,
        "pivotal_targets": pivotal_targets,
        "critic_findings": critic_findings[:30],
        "claim_tier_counts": tier_counts,
        "repair_decisions": repair_decisions,
        "live_activity": live_activity,
        "summary": {
            "verifier_ok": active_verify.get("ok"),
            "verifier_stage": active_verify.get("stage") or "",
            "n_hard_failures": n_hard,
            "n_warnings": n_warn,
            "n_pivotal_pass": n_piv_pass,
            "n_pivotal_miss": n_piv_miss,
            "n_pivotal_unknown": n_piv_unknown,
            "n_pivotal_total": len(pivotal_targets),
            "n_critic_high": len(critic_findings),
            "n_rollbacks": n_rollbacks,
        },
    }



def _resolve_holdout_seal(
    app_dir: Path,
    log_dir: Path | None,
    seal_ledger: dict[str, Any] | None,
) -> tuple[str, bool, int, bool]:
    """Fail-closed, conflict-safe holdout seal resolution.

    Returns `(seal_status, currently_sealed, holdout_looks, allow_holdout)`.
    - Trusts an explicitly passed in-memory `seal_ledger` from `V3Orchestrator`.
    - For disk-discovered workspaces, distinguishes missing vs invalid/truncated JSON, fails closed on
      any invalid or conflicting sealed signal, and never lets agent-writable `holdout_seal_audit.json`
      unlock a workspace when host `log_dir` exists.
    """
    unlock_statuses = ("unlocked", "not_configured", "literature_only")
    sealed_statuses = ("sealed", "partially_sealed", "unknown")

    if isinstance(seal_ledger, dict) and seal_ledger:
        st = str(seal_ledger.get("seal_status") or "").strip().lower() or "sealed"
        if "currently_sealed" in seal_ledger and seal_ledger.get("configured", True):
            cs = bool(seal_ledger["currently_sealed"])
        else:
            cs = st not in unlock_statuses
        if st in sealed_statuses:
            cs = True
        lf = _to_float(seal_ledger.get("holdout_looks"))
        looks = int(round(lf)) if lf is not None else 0
        return st, cs, looks, (not cs) and (st in unlock_statuses)

    out_dir = app_dir / "output"
    if app_dir.is_symlink() or out_dir.is_symlink():
        return "sealed", True, 0, False
    if log_dir is not None and log_dir.is_symlink():
        return "sealed", True, 0, False

    led_st, led_obj = _read_json_status(log_dir / "holdout_seal_ledger.json") if (log_dir is not None and log_dir.is_dir()) else ("missing", None)
    meta_st, meta_obj = _read_json_status(log_dir / "v3_run_meta.json") if (log_dir is not None and log_dir.is_dir()) else ("missing", None)
    aud_st, aud_obj = _read_json_status(out_dir / "holdout_seal_audit.json") if out_dir.is_dir() else ("missing", None)

    # Fail closed on ANY malformed/truncated/symlinked seal file
    if "invalid" in (led_st, meta_st, aud_st):
        return "sealed", True, 0, False

    led = led_obj if isinstance(led_obj, dict) else {}
    meta = meta_obj if isinstance(meta_obj, dict) else {}
    aud = aud_obj if isinstance(aud_obj, dict) else {}

    # Fail closed if ANY present source signals sealed / partially_sealed / unknown
    for src in (led, meta, aud):
        if not src:
            continue
        s_status = str(src.get("seal_status") or "").strip().lower()
        if s_status in sealed_statuses:
            lf = _to_float(_first_not_none(led.get("holdout_looks"), meta.get("holdout_looks"), aud.get("holdout_looks")))
            return s_status, True, (int(round(lf)) if lf is not None else 0), False
        if src.get("currently_sealed") is True and src.get("configured", True):
            lf = _to_float(_first_not_none(led.get("holdout_looks"), meta.get("holdout_looks"), aud.get("holdout_looks")))
            return (s_status or "sealed"), True, (int(round(lf)) if lf is not None else 0), False

    # Require positive authoritative unlock evidence:
    # - When log_dir exists, host-owned `led` or `meta` MUST explicitly confirm unlock (agent `aud` cannot unlock alone).
    # - When log_dir is omitted (standalone single-app inspection), require explicit unlocked `aud`.
    has_host_dir = log_dir is not None and log_dir.is_dir() and not log_dir.is_symlink()
    if has_host_dir:
        host_src = led if led.get("seal_status") or ("currently_sealed" in led) else meta
        h_status = str(host_src.get("seal_status") or "").strip().lower()
        h_sealed = bool(host_src.get("currently_sealed")) if ("currently_sealed" in host_src and host_src.get("configured", True)) else (h_status not in unlock_statuses)
        lf = _to_float(_first_not_none(led.get("holdout_looks"), meta.get("holdout_looks"), aud.get("holdout_looks")))
        looks = int(round(lf)) if lf is not None else 0
        if (not h_sealed) and (h_status in unlock_statuses):
            return h_status, False, looks, True
        return (h_status or "sealed"), True, looks, False

    a_status = str(aud.get("seal_status") or "").strip().lower()
    a_sealed = bool(aud.get("currently_sealed")) if "currently_sealed" in aud else (a_status not in unlock_statuses)
    lf = _to_float(aud.get("holdout_looks"))
    looks = int(round(lf)) if lf is not None else 0
    if (not a_sealed) and (a_status in unlock_statuses):
        return a_status, False, looks, True
    return (a_status or "sealed"), True, looks, False

