"""Clean journal-style brief formatting, governance appendix routing, and executive linter."""
from __future__ import annotations

import json, math, re
from typing import Any, Mapping, Sequence

CONFIDENCE_TIERS: tuple[str, ...] = (
    "High Confidence", "Directional / Conditional", "Evidence-Limited", "Exploratory / Withheld",
)
INSIGHT_ORIGINS: tuple[str, ...] = (
    "Existing knowledge", "New primary-data finding", "Price / dose accounting", "Calibrated model inference",
)

# 1. Governance Preamble Separation
_GOV_HEADING_RE = re.compile(
    r"^#{2,6}[ \t]+.*\b(?:(?:outstanding|unresolved)[ \t]+(?:specialist|review|findings?)|"
    r"specialist[ \t]+(?:review|findings?|audit|critic|caveats?|gate)|holdout(?:[ \t]+(?:validation|seal|audit|check|notice))?|"
    r"audit[ \t]+(?:log|trail|notice|summary)|governance[ \t]+(?:notice|appendix|audit|preamble)|"
    r"(?:data[ \t]+)?quarantine[ \t]+(?:status|active|log|summary)|sandbox|holdout[_\s-]?seal|seal[_\s-]?status|"
    r"verification|calibration[_\s-]?gate|claim[ \t]+confidence[ \t]+summary|diagnostic[ \t]+(?:trace|log|audit))\b", re.I,
)
_GOV_CALLOUT_RE = re.compile(r"^>[ \t]*\[!(?:WARNING|CAUTION|IMPORTANT|NOTE|TIP)\]", re.I | re.M)
_GOV_TAG_RE = re.compile(
    r"\[(?:pivotal(?:_direction|_magnitude|_blocked)?|non_pivotal|evidence_limited(?::[^\]]*)?|"
    r"magnitude_caveated|specialist|calibration_gate|quarantine|audit|qa|seal|sandbox|warning|notice|blocked|verifier)(?:\s*\|[^\]]*)?\]", re.I,
)
_GOV_BANNER_RE = re.compile(
    r"^\s*(?:STATUS\s*:\s*(?:PASS|OK|WARN(?:ING)?|FAIL(?:ED)?|VERIFIED|COMPLETED)\b|"
    r"(?:WARNING|CAUTION|NOTICE|AUDIT|QA|SEAL|SANDBOX|QUARANTINE|SPECIALIST(?:\s+REVIEW)?|CALIBRATION_GATE|VERIFIER)\s*[:|\-])", re.M,
)
_GOV_TOKEN_RE = re.compile(
    r"\b(?:pivotal_direction|pivotal_magnitude|pivotal_blocked|non_pivotal|evidence_limited|magnitude_caveated|"
    r"holdout_looks|holdout_seal|pre_unlock|post_unlock|seal_status|unsealed|partially_sealed|incompletely\s+sealed|"
    r"after\s+unlock|holdout\s+validation|bubblewrap|bwrap|clone_newuser|seccomp|sandbox\s+unavailable|unsandboxed|"
    r"specialist\s+(?:review|findings?|audit|critic|caveats?|gate)|calibration_gate|data\s+quarantine|quarantine\s+active|"
    r"quarantined\s+(?:files?|claims?|data)|qa_gate|qa_notice|audit_log|audit_trail|verification_failed|hard_failures?|"
    r"pre_holdout_freeze|claim_provenance|residual_leak|insufficient\s+fit|exploratory\s+only)\b", re.I | re.M,
)
_BLOCKED_BANNER_RE = re.compile(r"BLOCKED\s*[—–-]\s*.*DO NOT USE FOR POLICY DECISION", re.I)
_TELEM_JSON_RE = re.compile(r'"(?:status|ok|hard_failures|warnings|holdout_looks|seal_status|ess|rhat|findings|verdict|policy_gate_reason)"\s*:', re.I)
_HR_RE, _H1_RE, _SUBH_RE = re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$"), re.compile(r"^#[ \t]+\S"), re.compile(r"^#{2,6}[ \t]+\S")


def _split_yaml_frontmatter(lines: list[str]) -> tuple[list[str], list[str]]:
    if not lines or lines[0].strip() != "---":
        return [], lines
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            inner = lines[1:i]
            ok = any(re.match(r"^[A-Za-z_][A-Za-z0-9_.-]*\s*:", x) for x in inner) and not any(
                _GOV_CALLOUT_RE.search(x) or _GOV_TAG_RE.search(x) or _H1_RE.match(x) or _SUBH_RE.match(x) for x in inner
            )
            return (lines[: i + 1], lines[i + 1 :]) if ok else ([], lines)
        if _H1_RE.match(lines[i]):
            return [], lines
    return [], lines


def _segment_preamble(lines: list[str]) -> list[tuple[str, str]]:
    blocks, i, n = [], 0, len(lines)
    while i < n:
        ln, s = lines[i], lines[i].lstrip()
        if not ln.strip():
            i += 1
        elif _HR_RE.match(ln):
            blocks.append(("hr", ln)); i += 1
        elif s.startswith(("```", "~~~")):
            mark, buf, i = s[:3], [ln], i + 1
            while i < n:
                buf.append(lines[i]); i += 1
                if buf[-1].lstrip().startswith(mark):
                    break
            blocks.append(("fence", "\n".join(buf)))
        elif s.startswith("{"):
            buf, depth, i = [ln], ln.count("{") - ln.count("}"), i + 1
            while i < n and depth > 0:
                buf.append(lines[i]); depth += lines[i].count("{") - lines[i].count("}"); i += 1
            blocks.append(("json", "\n".join(buf).rstrip()))
        elif _SUBH_RE.match(ln):
            buf, fence, i = [ln], "", i + 1
            while i < n:
                cur, cs = lines[i], lines[i].lstrip()
                fence = cs[:3] if (not fence and cs.startswith(("```", "~~~"))) else ("" if (fence and cs.startswith(fence)) else fence)
                if not fence and (_SUBH_RE.match(cur) or _HR_RE.match(cur)):
                    break
                buf.append(cur); i += 1
            blocks.append(("section", "\n".join(buf).rstrip()))
        elif s.startswith(">"):
            buf, i = [ln], i + 1
            while i < n and lines[i].lstrip().startswith(">"):
                buf.append(lines[i]); i += 1
            blocks.append(("quote", "\n".join(buf).rstrip()))
        else:
            buf, i = [ln], i + 1
            while i < n and lines[i].strip() and not _HR_RE.match(lines[i]) and not _SUBH_RE.match(lines[i]) and not lines[i].lstrip().startswith((">", "```", "~~~", "{")):
                buf.append(lines[i]); i += 1
            blocks.append(("para", "\n".join(buf).rstrip()))
    return blocks


def _is_gov_block(kind: str, text: str) -> bool:
    if kind == "hr":
        return False
    if kind == "json":
        try:
            return isinstance(json.loads(text), (dict, list))
        except json.JSONDecodeError:
            return bool(_TELEM_JSON_RE.search(text))
    if (kind == "fence" and _TELEM_JSON_RE.search(text)) or (kind == "section" and _GOV_HEADING_RE.match(text.splitlines()[0] if text else "")):
        return True
    if any(rx.search(text) for rx in (_GOV_CALLOUT_RE, _GOV_TAG_RE, _GOV_BANNER_RE, _GOV_TOKEN_RE)):
        return True
    return kind == "quote" and bool(re.search(r"\b(?:warning|caution|caveat|audit|blocked|exploratory|sandbox|holdout|specialist\s+(?:review|findings?|audit)|seal_status|quarantine\s+active)\b", text, re.I))


def separate_governance_preamble(md_text: str) -> tuple[str, str]:
    """Strip raw telemetry/audit/seal/sandbox preambles above the first H1 title (strictly idempotent)."""
    if not md_text or not md_text.strip():
        return md_text, ""
    trailing_nl = md_text.endswith("\n")
    lines = md_text.replace("\r\n", "\n").split("\n")
    lines = lines[:-1] if (trailing_nl and lines and lines[-1] == "") else lines
    fm_lines, rest = _split_yaml_frontmatter(lines)
    fence, h1_idx = "", None
    for idx, ln in enumerate(rest):
        st = ln.lstrip()
        fence = st[:3] if (not fence and st.startswith(("```", "~~~"))) else ("" if (fence and st.startswith(fence)) else fence)
        if not fence and _H1_RE.match(ln):
            h1_idx = idx; break
    if h1_idx is not None:
        blocks, body_lines = _segment_preamble(rest[:h1_idx]), rest[h1_idx:]
        stripped = [t for k, t in blocks if _is_gov_block(k, t)]
        if not stripped:
            return md_text, ""
        kept = [t for k, t in blocks if k != "hr" and not _is_gov_block(k, t)]
    else:
        blocks, stripped, idx_kept = _segment_preamble(rest), [], 0
        for idx_b, (k, t) in enumerate(blocks):
            if idx_b == 0 and _BLOCKED_BANNER_RE.search(t):
                break
            if _is_gov_block(k, t):
                stripped.append(t); idx_kept = idx_b + 1
            elif k == "hr" and stripped:
                idx_kept = idx_b + 1
            else:
                break
        if not stripped:
            return md_text, ""
        kept, body_lines = [], ("\n\n".join(t for _, t in blocks[idx_kept:]).split("\n") if idx_kept < len(blocks) else [])
    parts = (["\n".join(fm_lines)] if fm_lines else []) + kept + (["\n".join(body_lines)] if body_lines else [])
    return "\n\n".join(p for p in parts if p != "") + ("\n" if trailing_nl else ""), "\n\n".join(b.strip() for b in stripped if b.strip())


# 2. Confidence-Tiered Decision Summary, Evidence in Context & Blocked Brief
BLOCKED_CLAIM_PREFIX = "[NOT EVALUATED — CALIBRATION BLOCKED]"
WITHHELD_CLAIM_PREFIX = "[WITHHELD — EXPLORATORY ONLY]"
_CAL_BLOCKED_STATUSES = frozenset({"calibration_blocked", "blocked_calibration"})
_WITHHELD_CLAIM_STATUSES = frozenset({
    "pivotal_blocked", "blocked", "withheld", "unverified", "exploratory_withheld",
})
_BLOCKED_CLAIM_STATUSES = _CAL_BLOCKED_STATUSES | _WITHHELD_CLAIM_STATUSES


def _md_cell(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip()).replace("|", "\\|")


def _classify_claim_prefix(
    cv: Mapping[str, Any], *, study_calibration_blocked: bool = False,
) -> str | None:
    """Return BLOCKED_CLAIM_PREFIX, WITHHELD_CLAIM_PREFIX, or None for a single claim record."""
    if not isinstance(cv, Mapping):
        return BLOCKED_CLAIM_PREFIX if study_calibration_blocked else None
    claim_type = str(cv.get("claim_type") or "").strip().lower()
    is_piv_blocked = bool(cv.get("pivotal_blocked"))
    is_unblocked_empirical = claim_type == "empirical_forensic" and not is_piv_blocked

    reasons = {str(r).strip().lower() for r in (cv.get("tier_reasons") or ()) if isinstance(r, str)}
    explicit_cal_blocked = any(
        str(cv.get(k) or "").strip().lower() in _CAL_BLOCKED_STATUSES
        for k in ("status", "tier", "confidence_tier", "decision_readiness")
    )
    if (not is_unblocked_empirical) and (
        study_calibration_blocked
        or "deterministic_calibration_failed" in reasons
        or explicit_cal_blocked
    ):
        return BLOCKED_CLAIM_PREFIX

    if is_piv_blocked or cv.get("blocked") or cv.get("withheld"):
        return WITHHELD_CLAIM_PREFIX
    for key in ("status", "tier", "confidence_tier", "decision_readiness"):
        raw = str(cv.get(key) or "").strip().lower()
        if raw in _WITHHELD_CLAIM_STATUSES or any(
            tok in raw for tok in ("pivotal_blocked", "exploratory_withheld", "withheld", "unverified")
        ):
            return WITHHELD_CLAIM_PREFIX
    return None


def _prefix_claim_statement(statement: Any, prefix: str | None) -> str:
    txt = str(statement or "").strip()
    if not prefix:
        return txt
    if not txt:
        return prefix
    up = txt.upper()
    if (
        up.startswith(prefix.upper())
        or up.startswith(BLOCKED_CLAIM_PREFIX.upper())
        or up.startswith(WITHHELD_CLAIM_PREFIX.upper())
    ):
        return txt
    return f"{prefix} {txt}"


def _prefix_blocked_statement(statement: Any, *, force: bool = False) -> str:
    return _prefix_claim_statement(statement, BLOCKED_CLAIM_PREFIX if force else None)


def _normalize_confidence_tier(claim: Mapping[str, Any]) -> str:
    if _classify_claim_prefix(claim) is not None:
        return "Exploratory / Withheld"
    if claim.get("evidence_limited"):
        return "Evidence-Limited"
    if claim.get("magnitude_caveated"):
        return "Directional / Conditional"
    raw = str(claim.get("tier") or claim.get("confidence_tier") or claim.get("confidence") or claim.get("status") or claim.get("grade") or claim.get("level") or "").strip().lower()
    if any(t in raw for t in ("evidence_limited", "evidence-limited", "data_non_identifiable", "unidentifiable")):
        return "Evidence-Limited"
    if any(t in raw for t in ("exploratory", "withheld", "unverified", "block", "insufficient", "abstain")) or re.search(r"(?:^|[\s_-])low(?:$|[\s_-])", raw):
        return "Exploratory / Withheld"
    if any(t in raw for t in ("directional", "condition", "moderate", "medium", "caveat", "provisional", "qualified")):
        return "Directional / Conditional"
    if any(t in raw for t in ("high", "strong", "support", "confirm", "robust", "actionable", "no_open_findings", "clean")) or re.search(r"(?:^|[\s_-])(?:verif|pass(?:ed)?(?:$|[\s_-]))", raw):
        return "High Confidence"
    return "Directional / Conditional"


def format_confidence_box(
    claims: Sequence[Mapping[str, Any]], *, recommended_strategy: str | None = None, binding_conditions: str = "",
    evidence_in_context: Mapping[str, str] | str = "", context_summary: str = "", fig1_path: str = "",
    fig1_caption: str = "Figure 1. Model Structure & Policy Levers",
    all_policy_claims_withheld: bool | None = None,
) -> str:
    """Render Decision Summary by Confidence Tier + Evidence in Context box (+ optional Fig. 1 link)."""
    from v3.claim_review import normalize_verdict_polarity
    grouped: dict[str, list[tuple[str, str, str]]] = {t: [] for t in CONFIDENCE_TIERS}
    has_origin = False
    policy_tiers_seen: list[str] = []
    for idx, item in enumerate(claims or []):
        if isinstance(item, Mapping):
            stmt = item.get("statement") or item.get("claim") or item.get("proposition") or item.get("summary") or item.get("text") or item.get("title") or item.get("id") or f"Finding {idx + 1}"
            stmt = _prefix_claim_statement(stmt, _classify_claim_prefix(item))
            pol = normalize_verdict_polarity(item.get("verdict_polarity") or item.get("polarity"))
            tier_label = _normalize_confidence_tier(item)
            if pol == "refuted" and "[refuted" not in str(stmt).lower():
                stmt = f"[Refuted — {tier_label}] {stmt}"
            orig = item.get("origin") or item.get("knowledge_origin") or ""
            how = item.get("how_achieved") or item.get("derivation") or ""
            orig_txt = f"{str(orig).strip()} — {str(how).strip()}" if (str(orig).strip() and str(how).strip()) else (str(orig).strip() or str(how).strip())
            if orig_txt:
                has_origin = True
            basis = item.get("basis") or item.get("rationale") or item.get("condition") or item.get("qualifier") or item.get("caveat") or item.get("evidence") or "—"
            grouped[tier_label].append((_md_cell(stmt), _md_cell(orig_txt or "—"), _md_cell(basis)))
            if str(item.get("claim_type") or "").strip().lower() in ("directional_policy", "quantitative_policy"):
                policy_tiers_seen.append(tier_label)
    lines = ["### Decision Summary by Confidence Tier", "", "*" + " · ".join(f"{t}: {len(grouped[t])}" for t in CONFIDENCE_TIERS) + "*", ""]
    has_act = bool(grouped["High Confidence"] or grouped["Directional / Conditional"])
    inferred_policy_withheld = bool(policy_tiers_seen) and all(t == "Exploratory / Withheld" for t in policy_tiers_seen)
    policy_withheld = bool(all_policy_claims_withheld) if all_policy_claims_withheld is not None else inferred_policy_withheld
    all_wh = (bool(any(grouped.values())) and not has_act and not grouped["Evidence-Limited"]) or policy_withheld
    rec, cond = str(recommended_strategy or "").strip(), re.sub(r"\s+", " ", str(binding_conditions or "").strip())
    if rec and rec.lower() not in ("none", "null") and not all_wh:
        has_high_policy = ("High Confidence" in policy_tiers_seen) if policy_tiers_seen else bool(grouped["High Confidence"])
        has_dir_policy = ("Directional / Conditional" in policy_tiers_seen) if policy_tiers_seen else bool(grouped["Directional / Conditional"])
        qual = "" if (has_high_policy or not has_dir_policy) else " *(directional / conditional)*"
        lines.extend([f"**Recommended strategy:** {rec}{qual}{(' — ' + cond) if cond else ''}", ""])
    elif all_wh:
        lines.extend(["**Recommended strategy:** Withheld pending calibration / verification (all formal policy claims are exploratory only).", ""])
    rows = [(tier, st, og, bs) for tier in CONFIDENCE_TIERS for st, og, bs in grouped[tier]]
    if rows and has_origin:
        lines.extend(
            ["| Confidence Tier | Key Finding | Origin & How Achieved | Basis / Condition |", "| --- | --- | --- | --- |"]
            + [f"| **{t}** | {st} | {og} | {bs} |" for t, st, og, bs in rows]
        )
    elif rows:
        lines.extend(["| Confidence Tier | Key Finding | Basis / Condition |", "| --- | --- | --- |"] + [f"| **{t}** | {st} | {bs} |" for t, st, _, bs in rows])
    else:
        lines.append("*No graded decision claims provided.*")
    if isinstance(evidence_in_context, Mapping) and evidence_in_context:
        eic = ["> **Evidence in Context**"]
        for lbl, keys in (("What was already known", ("already_known", "what_was_already_known", "known")), ("What this study adds", ("study_adds", "what_this_study_adds", "adds")), ("Implications for policy and practice", ("implications", "implications_for_policy", "implications_for_policy_and_practice"))):
            if (val := next((evidence_in_context[k] for k in keys if evidence_in_context.get(k)), "")):
                clean_val = re.sub(r"\s+", " ", str(val).strip())
                eic.append(f"> - **{lbl}:** {clean_val}")
        if len(eic) > 1:
            lines.extend(["", *eic])
    elif (ctx := re.sub(r"\s+", " ", str(evidence_in_context or context_summary or "").strip())):
        lines.extend(["", f"> **Evidence in Context:** {ctx}"])
    if fig1_path and str(fig1_path).strip():
        lines.extend(["", f"![{_md_cell(fig1_caption)}]({str(fig1_path).strip()})"])
    return "\n".join(lines) + "\n"


def format_blocked_brief(
    title: str, *, gate_reason: str, seal_status: str = "sealed", holdout_looks: int = 0,
    verified_data_summary: Sequence[str] | str = "", next_steps: Sequence[str] = (), blocking_defects: Sequence[str] = (),
    claims: Sequence[Mapping[str, Any] | str] | Mapping[str, Any] | None = None,
) -> str:
    """Render a blocked-calibration abstention brief with verified data summary, prefixed withheld claims, and top 3 next steps."""
    data_lines = [verified_data_summary.strip() or "*See `data_collected/data_forensics.md`.*"] if isinstance(verified_data_summary, str) else ([f"- {str(x).strip()}" for x in verified_data_summary if str(x).strip()] or ["*See `data_collected/data_forensics.md`.*"])
    steps = [str(s).strip() for s in next_steps if str(s).strip()][:3]
    lines = ["# BLOCKED — DO NOT USE FOR POLICY DECISION", "", f"## {title.strip() or 'Calibration Gate Not Passed'}", "", f"> **Status:** `blocked_calibration` (`policy_gate_reason={gate_reason}`; `seal_status={seal_status}`, `holdout_looks={holdout_looks}`). Policy counterfactuals are withheld until calibration passes.", "", "### Verified Primary Data Summary", "", *data_lines]
    if blocking_defects:
        lines.extend(["", "### Blocking Calibration Defects", ""] + [f"- {str(d).strip()}" for d in blocking_defects if str(d).strip()])
    claim_lines: list[str] = []
    if isinstance(claims, Mapping):
        for cid, cv in sorted(claims.items()):
            if isinstance(cv, Mapping):
                raw_stmt = cv.get("statement") or cv.get("claim") or ""
                prefix = _classify_claim_prefix(cv, study_calibration_blocked=True)
            else:
                raw_stmt = str(cv or "")
                prefix = BLOCKED_CLAIM_PREFIX
            if str(raw_stmt).strip():
                claim_lines.append(f"- `{_md_cell(cid)}`: {_prefix_claim_statement(raw_stmt, prefix)}")
    elif isinstance(claims, Sequence) and not isinstance(claims, (str, bytes)):
        for item in claims:
            if isinstance(item, Mapping):
                raw_stmt = item.get("statement") or item.get("claim") or item.get("summary") or ""
                prefix = _classify_claim_prefix(item, study_calibration_blocked=True)
            else:
                raw_stmt = str(item or "")
                prefix = BLOCKED_CLAIM_PREFIX
            if str(raw_stmt).strip():
                claim_lines.append(f"- {_prefix_claim_statement(raw_stmt, prefix)}")
    if claim_lines:
        lines.extend(["", "### Withheld Claims", ""] + claim_lines)
    lines.extend(["", "### Top 3 Next Steps", ""] + ([f"{i}. {s}" for i, s in enumerate(steps, 1)] or ["1. Resolve blocking calibration defects before re-running policy analysis."]))
    return "\n".join(lines) + "\n"


# 3. Governance Appendix Builder
def _fmt_meta(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, (list, tuple)):
        return "None" if not v else (_md_cell(", ".join(map(str, v))) if len(v) <= 8 and all(isinstance(x, (str, int, float, bool)) for x in v) else _md_cell(json.dumps(v, ensure_ascii=False)))
    return _md_cell(json.dumps(dict(v), sort_keys=True, ensure_ascii=False)) if isinstance(v, Mapping) else _md_cell(v)


def _kv_table(meta: Mapping[str, Any] | None, preferred: Sequence[str], empty_msg: str) -> list[str]:
    if not isinstance(meta, Mapping) or not meta:
        return [empty_msg]
    keys = [k for k in preferred if k in meta] + [k for k in sorted(map(str, meta)) if k not in preferred]
    return ["| Field | Value |", "| --- | --- |"] + [f"| `{_md_cell(k)}` | {_fmt_meta(meta[k])} |" for k in keys]


def build_governance_appendix(
    extracted_preamble: str, *, holdout_meta: Mapping[str, Any] | None = None,
    specialist_summary: Mapping[str, Any] | None = None, repro_meta: Mapping[str, Any] | None = None,
    review_notice: str = "",
) -> str:
    """Build structured `governance_appendix.md` cleanly separated from the executive brief."""
    lines = ["# Governance, Audit & Reproducibility Appendix", "", "*Separated machine-generated audit, holdout-seal, specialist-review, and reproducibility records.*", "", "## 1. Holdout Seal & Validation Audit", "", *_kv_table(holdout_meta, ("seal_status", "pre_unlock_seal_status", "holdout_looks", "n_rows_stripped", "quarantined_files"), "*No holdout seal metadata recorded.*"), "", "## 2. Specialist Review & Claim Qualification Trace", ""]
    if isinstance(specialist_summary, Mapping) and specialist_summary:
        if (scalars := {k: v for k, v in specialist_summary.items() if k not in ("findings", "claims")}):
            lines.extend(_kv_table(scalars, ("status", "has_unresolved_findings", "n_claims", "n_open", "n_resolved"), "") + [""])
        if isinstance(specialist_summary.get("claims"), Mapping) and specialist_summary["claims"]:
            study_cal_blocked = (
                bool(specialist_summary.get("calibration_blocked"))
                or bool(specialist_summary.get("should_hard_block"))
                or str(
                    specialist_summary.get("study_admission")
                    or specialist_summary.get("decision_readiness")
                    or specialist_summary.get("status")
                    or ""
                ).strip().lower()
                in ("block", "blocked", "blocked_calibration", "calibration_blocked")
            )
            claim_rows: list[str] = []
            for cid, cv in sorted(specialist_summary["claims"].items()):
                if not isinstance(cv, Mapping):
                    continue
                prefix = _classify_claim_prefix(cv, study_calibration_blocked=study_cal_blocked)
                raw_st = str(cv.get("status") or "").strip()
                if prefix == BLOCKED_CLAIM_PREFIX:
                    disp_st = raw_st if raw_st.lower() in _CAL_BLOCKED_STATUSES else "calibration_blocked"
                elif prefix == WITHHELD_CLAIM_PREFIX:
                    if raw_st.lower() in _WITHHELD_CLAIM_STATUSES:
                        disp_st = raw_st
                    else:
                        disp_st = "pivotal_blocked" if cv.get("pivotal_blocked") else "withheld"
                else:
                    disp_st = raw_st or "reviewed"
                disp_stmt = _prefix_claim_statement(cv.get("statement") or cv.get("claim") or "", prefix)
                claim_rows.append(f"| `{_md_cell(cid)}` | {_md_cell(disp_st)} | {_md_cell(disp_stmt)} |")
            if claim_rows:
                lines.extend(["### Claims", "", "| Claim ID | Status | Statement |", "| --- | --- | --- |"] + claim_rows + [""])
        if isinstance(specialist_summary.get("findings"), Sequence) and not isinstance(specialist_summary.get("findings"), (str, bytes)) and specialist_summary["findings"]:
            lines.extend(["### Specialist Findings", "", "| Impact | Status | Finding |", "| --- | --- | --- |"] + [f"| `{_md_cell(f.get('decision_impact') or 'unspecified')}` | `{_md_cell(f.get('status') or 'open')}` | {_md_cell(f.get('claim') or f.get('summary') or '')} |" for f in specialist_summary["findings"] if isinstance(f, Mapping)] + [""])
    else:
        lines.append("*No specialist review summary recorded.*")
    raw, notice = (extracted_preamble or "").strip(), (review_notice or "").strip()
    if notice and notice not in raw:
        lines.extend(["", "### Authoritative Review & Holdout Notice", "", notice])
    fence = "````" if "```" in raw else "```"
    lines.extend(["", "## 3. Reproducibility & Execution Provenance", "", *_kv_table(repro_meta, ("ok", "status", "seed", "sandbox_mode", "runtime_s"), "*No reproducibility metadata recorded.*"), "", "## 4. Extracted Raw Governance & Telemetry Preamble", "", *([f"{fence}text", raw, fence] if raw else ["*No raw governance preamble was extracted from the executive brief.*"])])
    return "\n".join(lines).rstrip() + "\n"


# 4. Deterministic Executive-Craft Linter
_FENCE_RE = re.compile(r"(^|\n)[ \t]*(`{3,}|~{3,})[^\n]*\n.*?\n[ \t]*\2[ \t]*(?=\n|$)", re.S)
_IGNORE_RES = (
    _FENCE_RE, re.compile(r"`[^`\n]+`"), re.compile(r"\]\([^)\n]+\)"),
    re.compile(r"(?:https?|ftp)://[^\s)>\"']+|www\.[^\s)>\"']+", re.I), re.compile(r"\b10\.\d{4,9}/[^\s,;)>\"']+"),
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
    re.compile(r"\b(?:sha(?:256|1|512)?|md5|digest|hash|commit)\s*[:=#-]?\s*[0-9a-f]{8,}\b", re.I),
    re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{12,}\b", re.I),
    re.compile(r"\b(?:pmid|pmcid|pmc|nct|orcid|isbn|zenodo|accession|record|uid|id|ref)\s*[:=#./-]?\s*[A-Za-z0-9._/-]*\d{6,}[A-Za-z0-9._/-]*", re.I),
)
_RAW_INT_RE = re.compile(r"(?<![\d.,A-Za-z_/-])([-−]?\d{8,})(?![\dA-Za-z_])")
_FIG1_IMG_RE, _FIG1_TOK_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)", re.I), re.compile(r"\b(?:fig(?:ure)?\.?\s*1|fig[._ -]?1)\b", re.I)
_SCHEMATIC_RE = re.compile(r"\b(?:schematic|compartment(?:al)?|model[_\s-]+(?:structure|diagram|policy|architecture)|policy[_\s-]+(?:lever|schematic))\b", re.I)
_IMPL_RE = re.compile(r"(?:^|\n)[ \t]*(?:#{1,4}[ \t]+|\*\*)[^\n]{0,100}\b(?:implementation|operationali[sz]|roadmap|rollout|equity|monitoring)\b", re.I)
_NUM_RE = re.compile(r"(?:(?<![A-Za-z0-9)])(?P<neg>[-−]))?(?:US\$|\$|€|£)?(?P<neg2>[-−])?(?P<num>\d[\d,]*(?:\.\d+)?)(?:(?:\s*(?P<uword>trillions?|billions?|millions?|thousands?|tn|bn|mn|mm|%))|(?P<ushort>[kKmMbBtT]))?(?![A-Za-z0-9_])", re.I)
_UMULT = {"trillion": 1e12, "trillions": 1e12, "tn": 1e12, "t": 1e12, "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "millions": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6, "thousand": 1e3, "thousands": 1e3, "k": 1e3}


def _extract_prose_numbers(text: str) -> list[float]:
    cleaned = re.sub(r"\b10\.\d{4,9}/[^\s,;)>\"']+", " ", re.sub(r"(?:https?|ftp)://[^\s)>\"']+", " ", _FENCE_RE.sub("\n", text)))
    nums: list[float] = []

    def _consume(seg: str, cm: float = 1.0, cp: bool = False) -> None:
        for m in _NUM_RE.finditer(seg):
            base, neg = float(m.group("num").replace(",", "")), bool(m.group("neg") or m.group("neg2"))
            if neg and m.group("neg") and not m.group("neg2") and (prev := seg[: m.start()].rstrip()) and prev[-1] in "0123456789%":
                neg = False
            val, u = (-base if neg else base), (m.group("uword") or m.group("ushort") or "").strip().lower()
            eff = _UMULT.get(u, 1.0) if _UMULT.get(u, 1.0) != 1.0 else cm
            nums.extend([val * eff] + ([val] if eff != 1.0 else []) + ([val / 100.0] if (cp or u == "%") else []))

    lines, i = cleaned.splitlines(), 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i].strip()); i += 1
            col_meta = [(1e9, False) if re.search(r"\b(?:billions?|bn)\b|\(\s*(?:us)?\$?\s*b\s*\)", h, re.I) else ((1e6, False) if re.search(r"\b(?:millions?|mn)\b|\(\s*(?:us)?\$?\s*m\s*\)", h, re.I) else ((1e3, False) if re.search(r"\bthousands?\b|\(\s*(?:us)?\$?\s*k\s*\)", h, re.I) else (1.0, "%" in h or "percent" in h.lower()))) for h in (c.strip() for c in t_lines[0].strip("|").split("|"))]
            for row in t_lines[1:]:
                cells = [c.strip() for c in row.strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    for idx, cell in enumerate(cells):
                        _consume(cell, *(col_meta[idx] if idx < len(col_meta) else (1.0, False)))
        else:
            _consume(lines[i]); i += 1
    return nums


def lint_brief_and_report(brief_md: str, report_md: str = "", answer_json: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run deterministic executive-craft and numeric-consistency checks on brief/report/answer."""
    errors, warnings, brief, report = [], [], str(brief_md or ""), str(report_md or "")
    combined, is_blocked = (f"{brief}\n\n{report}" if report else brief), bool(_BLOCKED_BANNER_RE.search(brief[:400]))
    _, extracted_gov = separate_governance_preamble(brief)
    no_raw = not bool(extracted_gov.strip())
    if not no_raw:
        errors.append(f"no_raw_preamble_above_title: raw preamble above H1 ({extracted_gov.splitlines()[0][:100]!r})")
    scrub = combined
    for rx in _IGNORE_RES:
        scrub = rx.sub(" ", scrub)
    bad_ints = list(dict.fromkeys(m.group(1) for m in _RAW_INT_RE.finditer(scrub)))
    if bad_ints:
        errors.append(f"no_unformatted_large_integers: {len(bad_ints)} raw >=8-digit int(s): {', '.join(bad_ints[:5])}")
    fig1_ok = is_blocked or any(_FIG1_TOK_RE.search(f"{m.group(1)} {m.group(2)}") or _SCHEMATIC_RE.search(f"{m.group(1)} {m.group(2)}") for m in _FIG1_IMG_RE.finditer(combined)) or any(_FIG1_TOK_RE.search(p) and _SCHEMATIC_RE.search(p) for p in re.split(r"\n\s*\n", combined))
    if not fig1_ok:
        errors.append("fig1_schematic_present: Fig. 1 model/policy schematic reference missing")
    impl_ok = is_blocked or bool(_IMPL_RE.search(combined))
    if not impl_ok:
        warnings.append("implementation_roadmap_present: no implementation/equity/monitoring section detected")
    forced_none = bool(re.search(r"\*\*(?:High Confidence|Directional / Conditional)\*\*", brief)) and bool(re.search(r"recommended\s+strategy\s*[:*]*\s*none\b", brief, re.I))
    if forced_none:
        errors.append("no_forced_none_recommendation: 'Recommended strategy: none' emitted despite actionable confidence tier")
    checked = matched = 0; missing: list[str] = []
    if isinstance(answer_json, Mapping) and isinstance(answer_json.get("scalar_outputs"), Mapping):
        extracted = _extract_prose_numbers(combined)
        for k, v in answer_json["scalar_outputs"].items():
            v = next((v[pk] for pk in ("point", "median", "mean", "value") if pk in v), None) if isinstance(v, Mapping) else v
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                fv = float(v); checked += 1
                cands = [fv] + ([fv * 100.0] if 0 < abs(fv) <= 1.0 else []) + ([abs(fv)] if fv < 0 else [])
                if any(abs(rn - c) <= (1e-6 if c == 0 else max(0.025 * abs(c), 1e-3)) for c in cands for rn in extracted):
                    matched += 1
                else:
                    missing.append(f"{k}={fv:g}")
        if missing:
            errors.append(f"headline_consistency: {len(missing)}/{checked} scalar_outputs missing ({', '.join(missing[:6])})")
    checks = {"no_raw_preamble_above_title": no_raw, "no_unformatted_large_integers": not bad_ints, "fig1_schematic_present": fig1_ok, "implementation_roadmap_present": impl_ok, "no_forced_none_recommendation": not forced_none, "headline_consistency": not missing}
    return {"ok": not errors, "errors": errors, "warnings": warnings, "metrics": {**checks, "checks": checks, "unformatted_large_integers": bad_ints, "headline_scalars_checked": checked, "headline_scalars_matched": matched, "headline_scalars_missing": missing}}
