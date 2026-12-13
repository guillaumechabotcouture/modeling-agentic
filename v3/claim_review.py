"""Track review findings against the primary claims and pivotal calibration targets locked at intake."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

VALID_CLAIM_TYPES = frozenset({
    "empirical_forensic",
    "calibration_fit",
    "directional_policy",
    "quantitative_policy",
})
_PIVOTAL_DECISION_IMPACTS = frozenset({"pivotal", "pivotal_direction", "pivotal_magnitude"})
_VALID_DECISION_IMPACTS = frozenset({"pivotal", "pivotal_direction", "pivotal_magnitude", "non_pivotal"})
_VALID_DEFECT_SCOPES = frozenset({"data_or_denominator", "model_or_policy"})
_VALID_ROOT_CAUSES = frozenset({"fixable_formulation_or_data", "data_non_identifiable", "review_unavailable"})


def is_pivotal_impact(impact: Any) -> bool:
    """True for any pivotal decision impact tier (legacy 'pivotal', 'pivotal_direction', or 'pivotal_magnitude')."""
    return str(impact or "").strip().lower() in _PIVOTAL_DECISION_IMPACTS


def _clean_md_text(value: Any, *, fallback: str = "") -> str:
    """Normalize finding/claim prose for Markdown & DOCX without HTML-escaping '&' into '&amp;'."""
    text = " ".join(str(value or fallback).split())
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"^[#>*\-\s]+", "", text).strip()
    return text or fallback


def _clean_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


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


def read_claim_metadata(contract: Path) -> dict[str, dict[str, Any]]:
    """Read claim_type and structured citable provenance refs per primary_claim from decision_contract.yaml."""
    if not contract.is_file() or contract.is_symlink():
        return {}
    try:
        doc = yaml.safe_load(contract.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    if not isinstance(doc, dict):
        return {}
    claims = doc.get("primary_claims")
    if not isinstance(claims, dict):
        return {}
    evidence = doc.get("claim_evidence") if isinstance(doc.get("claim_evidence"), dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for key, value in claims.items():
        if not (isinstance(key, str) and re.fullmatch(r"[a-z][a-z0-9_]*", key) and isinstance(value, str) and value.strip()):
            continue
        ev = evidence.get(key) if isinstance(evidence.get(key), dict) else {}
        raw_type = str(ev.get("claim_type") or "").strip().lower()
        claim_type = raw_type if raw_type in VALID_CLAIM_TYPES else ""
        data_files = _clean_str_list(ev.get("data_files"))
        bib_refs = _clean_str_list(ev.get("bib_refs"))
        assumptions = _clean_str_list(ev.get("assumptions"))
        out[key] = {
            "statement": value.strip(),
            "claim_type": claim_type,
            "data_files": data_files,
            "bib_refs": bib_refs,
            "assumptions": assumptions,
            "has_empirical_origin": bool(data_files or bib_refs),
        }
    return out


def _format_claims_packet(
    claims: dict[str, str], claim_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not claim_meta:
        return dict(claims)
    has_types = any((claim_meta.get(k) or {}).get("claim_type") for k in claims)
    if not has_types:
        return dict(claims)
    return {
        k: {
            "statement": v,
            "claim_type": (claim_meta.get(k) or {}).get("claim_type") or "unspecified",
        }
        for k, v in claims.items()
    }


def scope_prompt(
    claims: dict[str, str], *, claim_meta: dict[str, dict[str, Any]] | None = None,
) -> str:
    if not claims:
        return ""
    return (
        "\nFor each HIGH issue, include:\n"
        "- `affected_claims`: JSON list of ONLY the primary claim IDs whose specific mechanism or inputs are directly altered by this defect (avoid blanket-tagging unrelated claims; use `[]` ONLY if no primary claim is affected; omit if unknown),\n"
        "- `claim_links` (required when tagging >= 2 claims): JSON object mapping each tagged `claim_id` to a 1-phrase mechanism link explaining why this defect alters that specific claim,\n"
        "- `decision_impact`: `\"pivotal_direction\"` if the defect could flip policy ranking, decision threshold crossing, or effect sign; `\"pivotal_magnitude\"` if it shifts exact point estimate/ICER/CI width while sensitivity bounds show the directional sign holds; or `\"non_pivotal\"` for localized nuances,\n"
        "- `defect_scope`: `\"data_or_denominator\"` (raw primary-data, denominator, provenance, or forensic error) or `\"model_or_policy\"` (calibration dynamics, forecasting/waning model, intervention arm, or economic calculation — do NOT tag pure `empirical_forensic` raw-data claims for a `model_or_policy` bug),\n"
        "- `root_cause`: `\"fixable_formulation_or_data\"` (observation-operator/denominator mismatch, dropped empirical anchor, missing mechanism, or prior bound) or `\"data_non_identifiable\"` (available observations genuinely cannot pin down the quantity; requires a sensitivity envelope rather than more refits).\n"
        + json.dumps(_format_claims_packet(claims, claim_meta), indent=2)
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
    claim_meta: dict[str, dict[str, Any]] | None = None,
    post_repair_round: bool = False,
) -> str:
    packet: dict[str, Any] = {"primary_claims": _format_claims_packet(claims, claim_meta), "findings": findings}
    if verification is not None:
        packet["calibration_verification"] = verification
    post_repair_guidance = (
        "IMPORTANT (POST-REPAIR RECHECK): The builder just executed targeted structural/formulation repairs against "
        "these exact findings. Enforce a clean 3-state epistemic separation: mark a finding `resolved` if verified in "
        "the revised artifact; mark it `open` (`root_cause=fixable_formulation_or_data`) ONLY if you can name a "
        "concrete, untested code/formulation/data defect in `repair`; mark it `evidence_limited` "
        "(`root_cause=data_non_identifiable`) when empirical pre-holdout falsification attempts show available "
        "observations cannot pin down the quantity (promoting it to a mandatory Stage 2b sensitivity/threshold "
        "requirement rather than infinite calibration loops). "
        if post_repair_round
        else ""
    )
    return (
        f"Review the {phase} artifacts read-only. For each supplied review_id, return assessments with "
        "review_id, status (resolved, open, or evidence_limited), "
        "decision_impact (pivotal_direction, pivotal_magnitude, or non_pivotal), "
        "defect_scope (data_or_denominator or model_or_policy), "
        "root_cause (fixable_formulation_or_data or data_non_identifiable), and concrete evidence from the revised artifacts. "
        + post_repair_guidance
        + "To resolve a finding, include artifact as an exact workspace-relative path to the file you checked, "
        "and report the finding-specific result in evidence. "
        "For an estimand, observation-operator, pivotal-target, or coupling issue, inspect the actual execution path "
        "from the model to the likelihood or reported policy rows. A disclosure or generic verifier pass does not resolve a specific defect. "
        "Use decision_impact=pivotal_direction if the defect could flip policy ranking, threshold crossing, or sign; "
        "use pivotal_magnitude if it shifts exact point estimates/ICERs/CIs while sensitivity bounds keep the directional sign intact; "
        "use non_pivotal for localized nuances. "
        "Use defect_scope=data_or_denominator for raw primary-data, denominator, provenance, or forensic errors, and "
        "defect_scope=model_or_policy for calibration dynamics, forecasting/waning models, intervention arms, or economic calculations. "
        "Use evidence_limited (and root_cause=data_non_identifiable) when the available pre-holdout observations genuinely cannot settle the quantity "
        "(do NOT leave a non-identifiable data ceiling as open without naming a concrete, untested fix). "
        "For issues without affected_claims or with scope_known=false, name ONLY the directly impacted primary claim IDs "
        "(plus claim_links mapping each tagged claim_id to a 1-phrase mechanism link when tagging >= 2 claims), or [] if none apply. "
        "For an open issue, include a repair string only if you can name a concrete change and a check for it. "
        "If calibration verification or pivotal_target_results failed, diagnose why the model or observation operator missed them. "
        "Propose testable repairs for the most consequential findings using only available training evidence. "
        "Return JSON with verdict (PASS or REVISE), assessments, and critical_issues for any new HIGH findings "
        "(each with claim, severity, affected_claims, claim_links, decision_impact, defect_scope, root_cause, evidence, and repair). "
        "Keep shell inspection focused (<= 10 targeted read-only commands) rather than re-auditing unrelated files. "
        "Use the supplied IDs exactly.\n\n"
        + json.dumps(packet, indent=2)
    )


def assess_claims(
    claims: dict[str, str], findings: list[dict[str, Any]], recheck: dict[str, Any], *,
    source: str = "recheck", artifact_hashes: dict[str, str] | None = None,
    verification: dict[str, Any] | None = None,
    claim_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Retain a finding until the reviewer explicitly resolves its ID with verified artifact evidence.

    Host-verified deterministic pivotal target failures cannot be talked away as 'resolved' by an LLM reviewer.
    When intake-locked claim metadata declares `claim_type` and verified empirical origins:
      - `empirical_forensic` claims backed by verified primary data/bib refs are insulated from pure `model_or_policy`
        defects (unless explicitly targeted by a host-verified `pivotal_target:*` failure).
      - `directional_policy` claims hit ONLY by `pivotal_magnitude` defects stay actionable as `magnitude_caveated`
        rather than `pivotal_blocked`, while `pivotal_direction` / legacy `pivotal` still hard-block them.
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
        ev_clean = evidence.strip() if isinstance(evidence, str) else ""
        status = check.get("status")
        artifact = check.get("artifact")
        digest = (artifact_hashes or {}).get(artifact) if isinstance(artifact, str) else None
        raw_repair = check.get("repair")
        has_repair_proposal = isinstance(raw_repair, str) and bool(raw_repair.strip())
        if status not in ("resolved", "evidence_limited") or not ev_clean:
            status = "open"
        if status == "resolved" and not digest:
            status = "open"
        # Require explicit, substantive evidence_limited assessment without a contradictory concrete repair proposal
        # (and if an artifact path was cited alongside artifact_hashes, require it to exist on disk).
        if status == "evidence_limited":
            if len(ev_clean) < 12 or has_repair_proposal or (isinstance(artifact, str) and artifact.strip() and artifact_hashes and not digest):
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
            # Unclassified HIGH findings still keep claims exploratory, but only explicit pivotal tiers
            # (or host-verified pivotal_target:* misses) trigger hard pre-policy backtrack/blocking.
            decision_impact = "unspecified"

        raw_defect_scope = str(check.get("defect_scope") or issue.get("defect_scope") or "").strip().lower()
        defect_scope = raw_defect_scope if raw_defect_scope in _VALID_DEFECT_SCOPES else "unspecified"

        raw_links = check.get("claim_links") if isinstance(check.get("claim_links"), dict) else issue.get("claim_links")
        claim_links: dict[str, str] = {}
        if isinstance(raw_links, dict):
            for lk, lv in raw_links.items():
                if isinstance(lk, str) and lk in claims and isinstance(lv, str) and lv.strip():
                    claim_links[lk] = lv.strip()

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

        item_out: dict[str, Any] = {
            **issue,
            "status": status,
            "affected_claims": affected_claims,
            "scope_known": scope_known,
            "decision_impact": decision_impact,
            "defect_scope": defect_scope,
            "root_cause": root_cause,
            "recheck_evidence": evidence.strip() if isinstance(evidence, str) else None,
            "recheck_artifact": {"path": artifact, "sha256": digest} if digest else None,
            "recheck_repair": check.get("repair") if status == "open" and isinstance(check.get("repair"), str) else None,
        }
        if claim_links:
            item_out["claim_links"] = claim_links
        items.append(item_out)

    open_pivotal_fixable = [
        item["review_id"]
        for item in items
        if item["status"] == "open"
        and is_pivotal_impact(item["decision_impact"])
        and item["root_cause"] == "fixable_formulation_or_data"
    ]
    pivotal_evidence_limited = [
        item["review_id"]
        for item in items
        if item["status"] != "resolved"
        and is_pivotal_impact(item["decision_impact"])
        and (item["status"] == "evidence_limited" or item["root_cause"] == "data_non_identifiable")
    ]

    claim_status: dict[str, dict[str, Any]] = {}
    pivotal_blocked_claims: list[str] = []
    unblocked_claims: list[str] = []
    magnitude_caveated_claims: list[str] = []
    empirical_unblocked_claims: list[str] = []
    policy_or_model_claims: list[str] = []

    for key, statement in claims.items():
        meta = (claim_meta or {}).get(key) if isinstance(claim_meta, dict) else None
        meta = meta if isinstance(meta, dict) else {}
        ctype = str(meta.get("claim_type") or "").strip().lower()
        if ctype not in VALID_CLAIM_TYPES:
            ctype = ""
        has_emp_origin = bool(meta.get("has_empirical_origin"))
        if ctype != "empirical_forensic":
            policy_or_model_claims.append(key)

        raw_linked = [item for item in items if key in item["affected_claims"] and item["status"] != "resolved"]
        linked: list[dict[str, Any]] = []
        insulated_model: list[str] = []
        for item in raw_linked:
            if (
                ctype == "empirical_forensic"
                and has_emp_origin
                and item.get("defect_scope") == "model_or_policy"
                and item.get("review_source") != "pivotal_target"
            ):
                insulated_model.append(item["review_id"])
            else:
                linked.append(item)

        pivotal_open: list[str] = []
        mag_caveats: list[str] = []
        for item in linked:
            if (
                item["status"] == "open"
                and is_pivotal_impact(item["decision_impact"])
                and item["root_cause"] == "fixable_formulation_or_data"
            ):
                if item["decision_impact"] == "pivotal_magnitude" and ctype == "directional_policy":
                    mag_caveats.append(item["review_id"])
                else:
                    pivotal_open.append(item["review_id"])

        ev_limited = [
            item["review_id"]
            for item in linked
            if item["status"] == "evidence_limited" or item["root_cause"] == "data_non_identifiable"
        ]
        pivotal_blocked = bool(pivotal_open)
        magnitude_caveated = bool(mag_caveats and not pivotal_blocked)

        status = "no_open_findings"
        if linked:
            if magnitude_caveated:
                status = "magnitude_caveated"
            elif any(item["status"] == "open" for item in linked):
                status = "exploratory"
            else:
                status = "evidence_limited"

        if pivotal_blocked:
            pivotal_blocked_claims.append(key)
        else:
            unblocked_claims.append(key)
            if ctype == "empirical_forensic":
                empirical_unblocked_claims.append(key)
        if magnitude_caveated:
            magnitude_caveated_claims.append(key)

        entry_out: dict[str, Any] = {
            "statement": statement,
            "status": status,
            "pivotal_blocked": pivotal_blocked,
            "magnitude_caveated": magnitude_caveated,
            "findings": [item["review_id"] for item in linked],
            "pivotal_findings": pivotal_open,
            "magnitude_caveat_findings": mag_caveats,
            "evidence_limited_findings": ev_limited,
            "insulated_model_findings": insulated_model,
        }
        if ctype:
            entry_out["claim_type"] = ctype
        if meta:
            entry_out["evidence_origin"] = {
                "data_files": list(meta.get("data_files") or []),
                "bib_refs": list(meta.get("bib_refs") or []),
                "assumptions": list(meta.get("assumptions") or []),
            }
        claim_status[key] = entry_out

    all_claims_pivotal_blocked = bool(claims) and len(pivotal_blocked_claims) == len(claims)
    all_policy_claims_pivotal_blocked = bool(policy_or_model_claims) and all(
        claim_status[k]["pivotal_blocked"] for k in policy_or_model_claims
    )

    return {
        "recheck_verdict": verdict,
        "claims": claim_status,
        "findings": items,
        "has_unresolved_findings": any(item["status"] != "resolved" for item in items),
        "evidence_limited_ids": [item["review_id"] for item in items if item["status"] == "evidence_limited"],
        "open_pivotal_fixable": open_pivotal_fixable,
        "pivotal_evidence_limited": pivotal_evidence_limited,
        "pivotal_blocked_claims": sorted(pivotal_blocked_claims),
        "unblocked_claims": sorted(unblocked_claims),
        "magnitude_caveated_claims": sorted(magnitude_caveated_claims),
        "empirical_unblocked_claims": sorted(empirical_unblocked_claims),
        "all_claims_pivotal_blocked": all_claims_pivotal_blocked,
        "all_policy_claims_pivotal_blocked": all_policy_claims_pivotal_blocked,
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
        elif claim.get("status") == "magnitude_caveated" or claim.get("magnitude_caveated"):
            lines.append(
                f"- **Directional finding only (magnitude caveated — exact point estimate/ICER sensitive to open defect)** · {statement}"
            )
        elif claim.get("status") == "evidence_limited":
            lines.append(f"- **Evidence-limited** · {statement}")
        elif claim.get("status") == "exploratory":
            lines.append(f"- **Exploratory** · {statement}")
        ev_ids = [str(x) for x in (claim.get("evidence_limited_findings") or []) if x]
        if ev_ids and claim.get("status") != "evidence_limited":
            lines.append(f"  - Includes **Evidence-limited** finding(s): {', '.join(ev_ids)}")
    for issue in review.get("findings") or []:
        if isinstance(issue, dict) and issue.get("status") != "resolved":
            finding = _clean_md_text(issue.get("claim"), fallback="Unresolved specialist finding")
            imp = str(issue.get("decision_impact") or "").strip().lower()
            tags: list[str] = []
            if imp in _PIVOTAL_DECISION_IMPACTS:
                tags.append(imp)
            if issue.get("status") == "evidence_limited":
                tags.append(f"evidence_limited:{issue.get('review_id') or ''}")
            tag = f"[{' | '.join(tags)}] " if tags else ""
            lines.append(f"- {tag}{finding}")
    return "\n".join(lines) + "\n\n"
