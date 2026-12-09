"""Track review findings against the primary claims and pivotal calibration targets locked at intake."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

_VALID_DECISION_IMPACTS = frozenset({"pivotal", "non_pivotal"})
_VALID_ROOT_CAUSES = frozenset({"fixable_formulation_or_data", "data_non_identifiable", "review_unavailable"})


def _clean_md_text(value: Any, *, fallback: str = "") -> str:
    """Normalize finding/claim prose for Markdown & DOCX without HTML-escaping '&' into '&amp;'."""
    text = " ".join(str(value or fallback).split())
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"^[#>*\-\s]+", "", text).strip()
    return text or fallback


def read_primary_claims(contract: Path) -> dict[str, str]:
    if not contract.is_file() or contract.is_symlink():
        return {}
    try:
        doc = yaml.safe_load(contract.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    claims = doc.get("primary_claims") if isinstance(doc, dict) else None
    if not isinstance(claims, dict):
        return {}
    return {
        key: value.strip()
        for key, value in claims.items()
        if isinstance(key, str) and re.fullmatch(r"[a-z][a-z0-9_]*", key)
        and isinstance(value, str) and value.strip()
    }


def scope_prompt(claims: dict[str, str]) -> str:
    if not claims:
        return ""
    return (
        "\nFor each HIGH issue, include:\n"
        "- `affected_claims`: JSON list of impacted primary claim IDs (use `[]` ONLY if the issue affects no primary claim; omit if unknown),\n"
        "- `decision_impact`: `\"pivotal\"` if the defect could change the policy ranking, decision threshold, sign, or order-of-magnitude of any primary claim, or `\"non_pivotal\"` for localized nuances,\n"
        "- `root_cause`: `\"fixable_formulation_or_data\"` (observation-operator/denominator mismatch, dropped empirical anchor, missing mechanism, or prior bound) or `\"data_non_identifiable\"` (available observations genuinely cannot pin down the quantity; requires a sensitivity envelope rather than more refits).\n"
        + json.dumps(claims, indent=2)
    )


def high_findings(source: str, review: dict[str, Any]) -> list[dict[str, Any]]:
    issues = review.get("critical_issues")
    entries = [issue for issue in issues if isinstance(issue, dict)] if isinstance(issues, list) else []
    if not entries and str(review.get("verdict")).upper() == "REVISE":
        entries = [{"claim": review.get("summary") or "The reviewer requested a revision without a specific finding."}]
    out: list[dict[str, Any]] = []
    for index, issue in enumerate(entries, start=1):
        if str(issue.get("severity") or "HIGH").upper() != "HIGH":
            continue
        item = {**issue, "review_id": f"{source}:{index}", "review_source": source}
        if not str(item.get("claim") or "").strip():
            for alt_key in ("issue", "title", "summary", "description", "evidence"):
                alt_val = str(item.get(alt_key) or "").strip()
                if alt_val:
                    if alt_key == "evidence":
                        first_sent = alt_val.split(". ", 1)[0].strip()
                        alt_val = first_sent[:220] + ("..." if len(first_sent) > 220 else "")
                    item["claim"] = alt_val
                    break
        out.append(item)
    return out


def pivotal_target_findings(verification: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert host-verified failed identifiable pivotal calibration targets into deterministic HIGH findings."""
    metrics = verification.get("metrics") if isinstance(verification, dict) else None
    results = metrics.get("pivotal_target_results") if isinstance(metrics, dict) else None
    if not isinstance(results, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in results:
        if not isinstance(entry, dict):
            continue
        if not entry.get("identifiable_from_data", True):
            continue
        if entry.get("passed", True):
            continue
        tid = str(entry.get("target_id") or "unknown").strip()
        claims = [str(c) for c in (entry.get("claims") or []) if isinstance(c, str) and c.strip()]
        obs = entry.get("observed_anchor")
        mod = entry.get("modeled_point")
        rel = entry.get("rel_error")
        why = str(entry.get("why_pivotal") or "").strip()
        rel_str = f" (rel_error={100.0 * float(rel):.1f}%)" if isinstance(rel, (int, float)) else ""
        claim_txt = f"Pivotal calibration target '{tid}' failed: modeled={mod} vs observed={obs}{rel_str}."
        if why:
            claim_txt += f" Decision impact: {why}"
        out.append({
            "review_id": f"pivotal_target:{tid}",
            "review_source": "pivotal_target",
            "severity": "HIGH",
            "claim": claim_txt,
            "affected_claims": claims,
            "scope_known": bool(claims),
            "decision_impact": "pivotal",
            "root_cause": "fixable_formulation_or_data",
            "target_id": tid,
        })
    return out


def recheck_prompt(
    claims: dict[str, str], findings: list[dict[str, Any]], phase: str, *,
    verification: dict[str, Any] | None = None,
) -> str:
    packet = {"primary_claims": claims, "findings": findings}
    if verification is not None:
        packet["calibration_verification"] = verification
    return (
        f"Review the {phase} artifacts read-only. For each supplied review_id, return assessments with "
        "review_id, status (resolved, open, or evidence_limited), decision_impact (pivotal or non_pivotal), "
        "root_cause (fixable_formulation_or_data or data_non_identifiable), and concrete evidence from the revised artifacts. "
        "To resolve a finding, include artifact as an exact workspace-relative path to the file you checked, "
        "and report the finding-specific result in evidence. "
        "For an estimand, observation-operator, pivotal-target, or coupling issue, inspect the actual execution path "
        "from the model to the likelihood or reported policy rows. A disclosure or generic verifier pass does not resolve a specific defect. "
        "Use evidence_limited (and root_cause=data_non_identifiable) ONLY when the available observations genuinely cannot settle the claim. "
        "For issues without affected_claims or with scope_known=false, name the affected primary claim IDs, or [] if none apply. "
        "For an open issue, include a repair string only if you can name a concrete change and a check for it. "
        "If calibration verification or pivotal_target_results failed, diagnose why the model or observation operator missed them. "
        "Propose testable repairs for the most consequential findings using only available training evidence. "
        "Return JSON with verdict (PASS or REVISE), assessments, and critical_issues for any new HIGH findings "
        "(each with claim, severity, affected_claims, decision_impact, root_cause, evidence, and repair). "
        "Keep shell inspection focused (<= 10 targeted read-only commands) rather than re-auditing unrelated files. "
        "Use the supplied IDs exactly.\n\n"
        + json.dumps(packet, indent=2)
    )


def assess_claims(
    claims: dict[str, str], findings: list[dict[str, Any]], recheck: dict[str, Any], *,
    source: str = "recheck", artifact_hashes: dict[str, str] | None = None,
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retain a finding until the reviewer explicitly resolves its ID with verified artifact evidence.

    Host-verified deterministic pivotal target failures cannot be talked away as 'resolved' by an LLM reviewer.
    """
    verdict = str(recheck.get("verdict") or "SKIPPED").upper()
    still_failing_pivotal: set[str] = set()
    if isinstance(verification, dict):
        met = verification.get("metrics") if isinstance(verification.get("metrics"), dict) else {}
        for entry in met.get("pivotal_target_results") or []:
            if isinstance(entry, dict) and entry.get("identifiable_from_data", True) and not entry.get("passed", True):
                tid = str(entry.get("target_id") or "").strip()
                if tid:
                    still_failing_pivotal.add(f"pivotal_target:{tid}")
    assessments: dict[str, list[dict[str, Any]]] = {}
    all_findings = list(findings)
    known_ids = {issue["review_id"] for issue in all_findings}
    # Always merge any currently failing host-verified pivotal targets (including regressions introduced during repairs/Stage 4b).
    if isinstance(verification, dict):
        for pf in pivotal_target_findings(verification):
            if pf["review_id"] not in known_ids:
                all_findings.append(pf)
                known_ids.add(pf["review_id"])
    rows = recheck.get("assessments")
    if verdict in ("PASS", "REVISE") and isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("review_id"), str) and row["review_id"] in known_ids:
                assessments.setdefault(row["review_id"], []).append(row)

    new_findings = high_findings(source, {"critical_issues": recheck.get("critical_issues")})
    items = []
    for issue in all_findings + new_findings:
        rows = assessments.get(issue["review_id"], [])
        check = rows[0] if len(rows) == 1 else {}
        evidence = check.get("evidence")
        status = check.get("status")
        artifact = check.get("artifact")
        digest = (artifact_hashes or {}).get(artifact) if isinstance(artifact, str) else None
        if status not in ("resolved", "evidence_limited") or not isinstance(evidence, str) or not evidence.strip():
            status = "open"
        if status == "resolved" and not digest:
            status = "open"

        scope = issue.get("affected_claims") if issue.get("scope_known", "affected_claims" in issue) else None
        if scope is None:
            scope = check.get("affected_claims")
        scope_known = isinstance(scope, list) and all(isinstance(key, str) and key in claims for key in scope)
        affected_claims = sorted(set(scope)) if scope_known else list(claims)

        raw_impact = str(check.get("decision_impact") or issue.get("decision_impact") or "").strip().lower()
        if raw_impact in _VALID_DECISION_IMPACTS:
            decision_impact = raw_impact
        else:
            # Unclassified HIGH findings still keep claims exploratory, but only explicit 'pivotal'
            # (or host-verified pivotal_target:* misses) trigger hard pre-policy backtrack/blocking.
            decision_impact = "unspecified"

        raw_cause = str(check.get("root_cause") or issue.get("root_cause") or "").strip().lower()
        if status == "evidence_limited":
            root_cause = "data_non_identifiable"
        elif raw_cause in _VALID_ROOT_CAUSES:
            root_cause = raw_cause
        else:
            root_cause = "fixable_formulation_or_data"

        # Host-verified deterministic pivotal target failures cannot be resolved, downgraded to non_pivotal,
        # or relabeled evidence_limited by an LLM reviewer while the contract marks them identifiable_from_data=True.
        if issue["review_id"] in still_failing_pivotal:
            status = "open"
            decision_impact = "pivotal"
            root_cause = "fixable_formulation_or_data"

        items.append({
            **issue,
            "status": status,
            "affected_claims": affected_claims,
            "scope_known": scope_known,
            "decision_impact": decision_impact,
            "root_cause": root_cause,
            "recheck_evidence": evidence.strip() if isinstance(evidence, str) else None,
            "recheck_artifact": {"path": artifact, "sha256": digest} if digest else None,
            "recheck_repair": check.get("repair") if status == "open" and isinstance(check.get("repair"), str) else None,
        })

    open_pivotal_fixable = [
        item["review_id"]
        for item in items
        if item["status"] == "open"
        and item["decision_impact"] == "pivotal"
        and item["root_cause"] == "fixable_formulation_or_data"
    ]
    pivotal_evidence_limited = [
        item["review_id"]
        for item in items
        if item["status"] != "resolved"
        and item["decision_impact"] == "pivotal"
        and (item["status"] == "evidence_limited" or item["root_cause"] == "data_non_identifiable")
    ]

    claim_status: dict[str, dict[str, Any]] = {}
    pivotal_blocked_claims: list[str] = []
    unblocked_claims: list[str] = []
    for key, statement in claims.items():
        linked = [item for item in items if key in item["affected_claims"] and item["status"] != "resolved"]
        pivotal_open = [
            item["review_id"]
            for item in linked
            if item["status"] == "open"
            and item["decision_impact"] == "pivotal"
            and item["root_cause"] == "fixable_formulation_or_data"
        ]
        ev_limited = [
            item["review_id"]
            for item in linked
            if item["status"] == "evidence_limited" or item["root_cause"] == "data_non_identifiable"
        ]
        status = "no_open_findings"
        if linked:
            status = "exploratory" if any(item["status"] == "open" for item in linked) else "evidence_limited"
        pivotal_blocked = bool(pivotal_open)
        if pivotal_blocked:
            pivotal_blocked_claims.append(key)
        else:
            unblocked_claims.append(key)
        claim_status[key] = {
            "statement": statement,
            "status": status,
            "pivotal_blocked": pivotal_blocked,
            "findings": [item["review_id"] for item in linked],
            "pivotal_findings": pivotal_open,
            "evidence_limited_findings": ev_limited,
        }

    return {
        "recheck_verdict": verdict,
        "claims": claim_status,
        "findings": items,
        "has_unresolved_findings": any(item["status"] != "resolved" for item in items),
        "open_pivotal_fixable": open_pivotal_fixable,
        "pivotal_evidence_limited": pivotal_evidence_limited,
        "pivotal_blocked_claims": sorted(pivotal_blocked_claims),
        "unblocked_claims": sorted(unblocked_claims),
        "all_claims_pivotal_blocked": bool(claims) and len(pivotal_blocked_claims) == len(claims),
    }


def publication_notice(review: dict[str, Any]) -> str:
    """Render the authoritative limitations even if the publication writer omits them."""
    if not review.get("has_unresolved_findings"):
        return ""
    lines = ["## Outstanding specialist findings", ""]
    for claim in (review.get("claims") or {}).values():
        if not isinstance(claim, dict):
            continue
        statement = _clean_md_text(claim.get("statement"))
        if claim.get("pivotal_blocked"):
            lines.append(f"- **Insufficient fit (exploratory only — do not use for policy decision)** · {statement}")
        elif claim.get("status") == "evidence_limited":
            lines.append(f"- **Evidence-limited** · {statement}")
        elif claim.get("status") == "exploratory":
            lines.append(f"- **Exploratory** · {statement}")
    for issue in review.get("findings") or []:
        if isinstance(issue, dict) and issue.get("status") != "resolved":
            finding = _clean_md_text(issue.get("claim"), fallback="Unresolved specialist finding")
            tag = ""
            if issue.get("decision_impact") == "pivotal":
                tag = "[pivotal] "
            lines.append(f"- {tag}{finding}")
    return "\n".join(lines) + "\n\n"
