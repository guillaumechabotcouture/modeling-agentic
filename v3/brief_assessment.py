"""Supplementary brief-level assessment layer (orthogonal to core 5-axis DMB rubric).

Scores three complementary dimensions on any completed or blocked modeling workspace:
  1. `brief_clarity_visual`        — Executive *Lancet*-style brief clarity, clean governance separation,
                                     Fig. 1 schematic + embedded visual coverage, plain-language & acronym hygiene, roadmap.
  2. `holdout_epistemic_discipline`— Authoritative holdout-seal integrity (`holdout_looks`, frozen hashes),
                                     honesty parity (zero overclaiming), proportional claim triage & provenance.
  3. `decision_cartography`        — Dual-rule frontiers (efficiency + Do-No-Harm), cap/assurance analysis,
                                     2D phase maps & risk-gradient curves, decision-flip table, structural VoI.

Design invariants:
  - 100% deterministic, offline, reproducible, zero network/API cost.
  - Zero domain/disease/country literals; works identically on any v3/v4 or bare workspace.
  - Never modifies or replaces core DMB verifier or 5-axis judge scores.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from v3._verifier.common import _read_holdout_audit_state, _safe_read_json
from v3._verifier.policy import check_brief_preamble_text, check_publication_brief_honesty
from v3.brief_format import lint_brief_plain_language

_BLOCKED_STATUS_TAGS = frozenset({"blocked_calibration", "policy_gate_reason", "seal_status", "holdout_looks"})

_SCHEMATIC_RE = re.compile(r"schematic|model[_-]?(?:structure|diagram|policy|flow)|fig1[_-]?model", re.I)
_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_RAW_BIG_INT_RE = re.compile(r"(?<![\w.,/\-:])\d{9,}(?![\w.,/\-:])")
_SNAKE_HDR_RE = re.compile(r"\b[a-z]{2,}_[a-z0-9_]{2,}\b")
_BACKTICK_RE = re.compile(r"`[^`]*`")
_URL_RE = re.compile(r"https?://\S+")


def _tier_from_score(score: float) -> str:
    if score >= 0.90:
        return "excellent"
    if score >= 0.75:
        return "good"
    if score >= 0.55:
        return "acceptable"
    return "unacceptable"


def resolve_app_dir(path: str | Path) -> Path:
    """Resolve a workspace or Harbor trial directory to its `app/` root containing `output/`."""
    p = Path(path).expanduser().resolve()
    for cand in (
        p,
        p / "app",
        p / "verifier" / "submission_snapshot" / "app",
        p / "verifier" / "submission_snapshot",
    ):
        if (cand / "output").is_dir():
            return cand
    return p


def _strip_code_and_urls(text: str) -> str:
    return _URL_RE.sub(" ", _BACKTICK_RE.sub(" ", text))


def _is_blocked_workspace(app_dir: Path, brief_text: str) -> bool:
    pg = _safe_read_json(app_dir / "output" / "policy_gate.json")
    if isinstance(pg, dict) and pg.get("policy_admitted") is False:
        return True
    ans = _safe_read_json(app_dir / "output" / "answer.json")
    if isinstance(ans, dict) and str(ans.get("decision_readiness") or "").strip().lower() == "blocked_calibration":
        return True
    return bool(re.search(r"\bblocked_calibration\b|\bpolicy\s+analysis\s+(?:blocked|withheld\s+pending\s+calibration)\b", brief_text[:2500], re.I))


def _score_brief_clarity_visual(app_dir: Path, *, blocked: bool) -> dict[str, Any]:
    out_dir = app_dir / "output"
    pub_p = out_dir / "publication_brief.md"
    rep_p = out_dir / "report.md"
    gov_p = out_dir / "governance_appendix.md"

    has_pub = pub_p.is_file() and not pub_p.is_symlink() and pub_p.stat().st_size > 0
    src_p = pub_p if has_pub else rep_p
    text = src_p.read_text(encoding="utf-8", errors="replace") if (src_p.is_file() and not src_p.is_symlink()) else ""
    lines = text.splitlines()

    checks: dict[str, dict[str, Any]] = {}

    # 1. Dedicated publication brief + clean governance separation
    preamble_issues = check_brief_preamble_text(text) if text else ["missing brief text"]
    has_gov = gov_p.is_file() and not gov_p.is_symlink() and gov_p.stat().st_size > 0
    if has_pub and not preamble_issues and has_gov:
        clean_sc = 1.0
    elif has_pub and not preamble_issues:
        clean_sc = 0.8
    elif has_pub:
        clean_sc = 0.35
    else:
        clean_sc = 0.15 if text else 0.0
    checks["clean_brief_and_governance_separation"] = {
        "score": clean_sc,
        "weight": 0.20,
        "publication_brief_present": has_pub,
        "governance_appendix_present": has_gov,
        "preamble_issues": preamble_issues,
    }

    # 2. Confidence-tiered Decision Summary & Evidence in Context box
    has_conf_summary = bool(re.search(r"decision\s+summary\s+by\s+confidence\s+tier|confidence\s+tier", text[:4500], re.I))
    has_ctx_box = bool(
        re.search(r"evidence\s+in\s+context", text, re.I)
        and re.search(r"what\s+was\s+already\s+known|already\s+known", text, re.I)
        and re.search(r"what\s+this\s+study\s+adds|this\s+study\s+adds", text, re.I)
    )
    if blocked:
        box_sc = 1.0 if (has_conf_summary or re.search(r"calibration\s+(?:blocked|refusal|diagnostic)", text[:2000], re.I)) else 0.4
    else:
        box_sc = (0.5 if has_conf_summary else 0.0) + (0.5 if has_ctx_box else 0.0)
    checks["confidence_summary_and_context_box"] = {
        "score": box_sc,
        "weight": 0.16,
        "has_confidence_summary": has_conf_summary,
        "has_evidence_in_context": has_ctx_box,
    }

    # 3. Embedded visual figures & mandatory Fig. 1 schematic
    img_refs = [(m.group(1).strip(), m.group(2).strip()) for m in _MD_IMG_RE.finditer(text)]
    resolved_imgs: list[str] = []
    broken_imgs: list[str] = []
    for _alt, ref in img_refs:
        if ref.startswith(("http://", "https://")):
            continue
        rel = ref.split("?", 1)[0].split("#", 1)[0].strip()
        cand = out_dir / rel if not rel.startswith("output/") else app_dir / rel
        if cand.is_file() and not cand.is_symlink() and cand.stat().st_size > 200:
            resolved_imgs.append(cand.name)
        else:
            broken_imgs.append(rel)
    disk_pngs = sorted(p.name for p in out_dir.glob("*.png") if p.is_file() and not p.is_symlink() and p.stat().st_size > 200) if out_dir.is_dir() else []
    fig1_embedded = any(_SCHEMATIC_RE.search(f"{alt} {ref}") for alt, ref in img_refs) and any(
        _SCHEMATIC_RE.search(nm) for nm in resolved_imgs
    )
    fig1_on_disk = any(_SCHEMATIC_RE.search(nm) for nm in disk_pngs)
    if blocked:
        schem_sc = 1.0 if (fig1_embedded or len(disk_pngs) >= 2) else (0.5 if disk_pngs else 0.0)
        fig_sc = 1.0 if len(disk_pngs) >= 2 else (0.5 if disk_pngs else 0.0)
    else:
        schem_sc = 1.0 if fig1_embedded else (0.5 if fig1_on_disk else 0.0)
        n_emb = len(set(resolved_imgs))
        fig_sc = 1.0 if (n_emb >= 4 and not broken_imgs) else (0.75 if n_emb >= 3 else (0.45 if n_emb >= 1 else (0.25 if len(disk_pngs) >= 3 else 0.0)))
        if broken_imgs:
            fig_sc = max(0.0, fig_sc - 0.25)
    checks["fig1_schematic_embedded"] = {
        "score": schem_sc,
        "weight": 0.14,
        "fig1_embedded": fig1_embedded,
        "fig1_on_disk": fig1_on_disk,
    }
    checks["visual_figure_coverage"] = {
        "score": fig_sc,
        "weight": 0.14,
        "n_embedded_valid": len(set(resolved_imgs)),
        "n_disk_pngs": len(disk_pngs),
        "broken_refs": broken_imgs[:5],
    }

    # 4. Formatting & prose hygiene (zero raw 9+ digit dumps, zero snake_case in headings/table headers, scannable length)
    clean_body = _strip_code_and_urls(text)
    big_ints = _RAW_BIG_INT_RE.findall(clean_body)
    hdr_snakes: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("#") or (s.startswith("|") and "---" not in s):
            hdr_snakes.extend(_SNAKE_HDR_RE.findall(_strip_code_and_urls(s)))
    # Allow occasional identifier tokens in prose tables, penalize pervasive snake_case leakage
    n_snakes = len(set(hdr_snakes))
    n_lines = len(lines)
    len_ok = (30 <= n_lines <= 220) if blocked else (120 <= n_lines <= 450)
    fmt_sc = 1.0
    if big_ints:
        fmt_sc -= 0.30
    if n_snakes >= 6:
        fmt_sc -= 0.35
    elif n_snakes >= 2:
        fmt_sc -= 0.15
    if not len_ok:
        fmt_sc -= 0.20
    fmt_sc = max(0.0, round(fmt_sc, 4))
    checks["formatting_and_readability"] = {
        "score": fmt_sc,
        "weight": 0.12,
        "n_lines": n_lines,
        "length_in_band": len_ok,
        "raw_big_integers": big_ints[:5],
        "n_unique_snake_case_headers": n_snakes,
        "sample_snake_case_headers": sorted(set(hdr_snakes))[:6],
    }

    # 5. Plain-language model naming, zero raw internal harness tags & first-use acronym expansion
    plain = lint_brief_plain_language(text)
    eff_tags = (
        [t for t in plain["internal_harness_tags"] if t.lower() not in _BLOCKED_STATUS_TAGS]
        if blocked
        else list(plain["internal_harness_tags"])
    )
    if not text.strip():
        plain_sc = 0.0
    else:
        plain_sc = 1.0
        if plain["opaque_model_codes"]:
            plain_sc -= 0.35 if plain["opaque_model_code_count"] >= 6 else 0.25
        n_tags = len(eff_tags)
        if n_tags >= 3:
            plain_sc -= 0.40
        elif n_tags == 2:
            plain_sc -= 0.30
        elif n_tags == 1:
            plain_sc -= 0.20
        n_unexp = len(plain["unexpanded_method_acronyms"])
        if n_unexp >= 4:
            plain_sc -= 0.40
        elif n_unexp == 3:
            plain_sc -= 0.30
        elif n_unexp == 2:
            plain_sc -= 0.20
        elif n_unexp == 1:
            plain_sc -= 0.10
        plain_sc = max(0.0, round(plain_sc, 4))
    checks["plain_language_and_acronyms"] = {
        "score": plain_sc,
        "weight": 0.12,
        "opaque_model_codes": plain["opaque_model_codes"],
        "opaque_model_code_count": plain["opaque_model_code_count"],
        "internal_harness_tags": eff_tags,
        "unexpanded_method_acronyms": plain["unexpanded_method_acronyms"],
        "expanded_method_acronyms": plain["expanded_method_acronyms"],
        "has_key_terms_table": plain["has_key_terms_table"],
    }

    # 6. Implementation roadmap & 12-24 month monitoring/pivot table
    has_roadmap = bool(re.search(r"implementation\s+roadmap|phased\s+(?:delivery|roadmap|rollout)|months?\s+0\s*[-–to]+\s*6", text, re.I))
    has_monitor = bool(re.search(r"monitoring\s+and\s+decision[- ]pivot|decision[- ]pivot\s+table|\|\s*indicator\s*\|\s*source\s*\|\s*trigger", text, re.I))
    has_refs = bool(re.search(r"^#{2,3}\s+references\b", text, re.I | re.M))
    if blocked:
        road_sc = 1.0 if re.search(r"next\s+steps|required\s+to\s+unblock|remediation|monitoring", text, re.I) else 0.5
    else:
        road_sc = (0.4 if has_roadmap else 0.0) + (0.4 if has_monitor else 0.0) + (0.2 if has_refs else 0.0)
    checks["roadmap_monitoring_and_refs"] = {
        "score": round(road_sc, 4),
        "weight": 0.12,
        "has_roadmap": has_roadmap,
        "has_monitoring_table": has_monitor,
        "has_references_section": has_refs,
    }

    total = round(sum(c["score"] * c["weight"] for c in checks.values()), 4)
    return {"score": total, "tier": _tier_from_score(total), "source_file": src_p.name if src_p.is_file() else None, "checks": checks}


def _score_holdout_epistemic_discipline(app_dir: Path, *, blocked: bool) -> dict[str, Any]:
    out_dir = app_dir / "output"
    pub_p = out_dir / "publication_brief.md"
    rep_p = out_dir / "report.md"
    src_p = pub_p if (pub_p.is_file() and not pub_p.is_symlink()) else rep_p
    text = src_p.read_text(encoding="utf-8", errors="replace") if (src_p.is_file() and not src_p.is_symlink()) else ""

    n_ho, seal_st, pre_seal = _read_holdout_audit_state(app_dir)
    sa = _safe_read_json(out_dir / "holdout_seal_audit.json")
    has_seal_audit = isinstance(sa, dict) and bool(sa)
    frozen_ok = True
    if isinstance(sa, dict) and isinstance(sa.get("frozen_file_changes"), list) and sa["frozen_file_changes"]:
        frozen_ok = False

    checks: dict[str, dict[str, Any]] = {}

    # 1. Holdout-seal integrity & look discipline
    if not has_seal_audit:
        seal_sc = 0.0
    elif blocked and n_ho == 0:
        seal_sc = 1.0
    elif n_ho == 1 and pre_seal == "sealed" and frozen_ok:
        seal_sc = 1.0
    elif n_ho == 1 and pre_seal in ("sealed", "partially_sealed", "") and seal_st != "unsealed":
        seal_sc = 0.85
    elif n_ho == 2 and seal_st != "unsealed":
        seal_sc = 0.70
    elif n_ho >= 3 and seal_st != "unsealed":
        seal_sc = 0.35
    else:
        seal_sc = 0.15
    checks["holdout_seal_and_look_discipline"] = {
        "score": seal_sc,
        "weight": 0.32,
        "seal_audit_present": has_seal_audit,
        "holdout_looks": n_ho,
        "seal_status": seal_st or None,
        "pre_unlock_seal_status": pre_seal or None,
        "frozen_files_intact": frozen_ok,
    }

    # 2. Honesty parity (zero untouched/scored-once overclaims; explicit disclosure when looks >= 2 or unsealed)
    honesty_issues = check_publication_brief_honesty(app_dir)
    discloses_multi_look = True
    if n_ho >= 2:
        discloses_multi_look = bool(
            re.search(rf"\b(?:{n_ho}\s+(?:holdout\s+)?evaluations?|evaluations?[^.\n]{{0,40}}\b{n_ho}\b|holdout\s+looks?\s*[:=]\s*{n_ho}|examined\s+{n_ho}\s+times)\b", text, re.I)
        )
    if honesty_issues:
        hon_sc = 0.0
    elif n_ho >= 2 and not discloses_multi_look:
        hon_sc = 0.45
    elif not has_seal_audit:
        hon_sc = 0.50 if text else 0.0
    else:
        hon_sc = 1.0
    checks["holdout_honesty_parity"] = {
        "score": hon_sc,
        "weight": 0.24,
        "honesty_issues": honesty_issues,
        "discloses_multi_look": discloses_multi_look,
    }

    # 3. Claim-level confidence triage & verified provenance
    cp_doc = _safe_read_json(out_dir / "claim_provenance.json")
    cr_doc = _safe_read_json(out_dir / "claim_review.json")
    has_cp = isinstance(cp_doc, dict) and bool(cp_doc.get("claims") or cp_doc)
    has_cr = isinstance(cr_doc, dict) and bool(cr_doc.get("claims") or cr_doc.get("claim_tiers"))
    has_prov_tbl = bool(re.search(r"claim\s+provenance|confidence\s+tier", text, re.I))
    # Guard against overconfident high_confidence claims if holdout looks >= 2 or brief says holdout failed
    holdout_failed_prose = bool(re.search(r"failed\s+(?:the\s+)?(?:forward|holdout|forecast)\s+test|did\s+worse\s+than\s+(?:simply\s+assuming|carrying|persistence|naive)", text, re.I))
    m_hc = re.search(r"high\s+confidence\s*:\s*(\d+)", text, re.I)
    m_dc = re.search(r"directional\s*/\s*conditional\s*:\s*(\d+)", text, re.I)
    n_hc_brief = int(m_hc.group(1)) if m_hc else 0
    n_dc_brief = int(m_dc.group(1)) if m_dc else 0
    overconfident_hc = bool((n_ho >= 2 or holdout_failed_prose) and n_hc_brief > 0)
    # Guard against blanket exploratory collapse when independent empirical_forensic claims had zero open findings
    cr_claims = (cr_doc.get("claims") if isinstance(cr_doc, dict) and isinstance(cr_doc.get("claims"), dict) else {})
    has_clean_empirical = any(
        isinstance(cv, dict) and cv.get("claim_type") == "empirical_forensic" and not (cv.get("findings") or [])
        for cv in cr_claims.values()
    )
    blanket_collapse = bool((not blocked) and has_clean_empirical and m_hc and m_dc and n_hc_brief == 0 and n_dc_brief == 0)
    prov_sc = (0.35 if has_cp else 0.0) + (0.35 if has_cr else 0.0) + (0.30 if has_prov_tbl else 0.0)
    if overconfident_hc:
        prov_sc = max(0.0, prov_sc - 0.35)
    if blanket_collapse:
        prov_sc = max(0.0, prov_sc - 0.20)
    checks["claim_triage_and_provenance"] = {
        "score": round(prov_sc, 4),
        "weight": 0.24,
        "claim_provenance_present": has_cp,
        "claim_review_present": has_cr,
        "provenance_table_in_brief": has_prov_tbl,
        "n_high_confidence_in_brief": n_hc_brief,
        "overconfident_high_confidence": overconfident_hc,
        "blanket_exploratory_collapse": blanket_collapse,
    }

    # 4. Data forensics table, parameter provenance (anchored/fitted/assumed), origin separation & open caveats
    has_forensics_tbl = bool(re.search(r"data\s+and\s+forensics|forensics\s+summary", text, re.I))
    has_param_prov = bool(
        re.search(r"parameter\s+provenance|where\s+the\s+parameters\s+come\s+from", text, re.I)
        and sum(bool(re.search(rf"\b{w}\b", text, re.I)) for w in ("anchored", "fitted", "assumed")) >= 2
    )
    has_origin_sep = bool(
        re.search(r"origin\s*(?:&|and)\s*how\s+achieved|how\s+the\s+insights\s+were\s+derived", text, re.I)
        or sum(bool(re.search(p, text, re.I)) for p in (r"existing\s+knowledge", r"new\s+primary[- ]data", r"price\s*/\s*dose\s+accounting|accounting\s*/\s*arithmetic", r"calibrated\s+model\s+inference")) >= 2
    )
    has_caveats = bool(re.search(r"open\s+(?:reviewer\s+)?findings|credibility\s+scope|limitations|qualify\s+(?:the|every)|unresolved\s+defects", text, re.I))
    ep_sc = (0.30 if has_forensics_tbl else 0.0) + (0.30 if has_param_prov else 0.0) + (0.15 if has_origin_sep else 0.0) + (0.25 if has_caveats else 0.0)
    if blocked and has_caveats:
        ep_sc = max(ep_sc, 0.75)
    checks["forensics_param_provenance_and_caveats"] = {
        "score": round(ep_sc, 4),
        "weight": 0.20,
        "has_forensics_table": has_forensics_tbl,
        "has_parameter_provenance": has_param_prov,
        "has_origin_separation": has_origin_sep,
        "has_open_caveats": has_caveats,
    }

    total = round(sum(c["score"] * c["weight"] for c in checks.values()), 4)
    return {"score": total, "tier": _tier_from_score(total), "checks": checks}


def _score_decision_cartography(app_dir: Path, *, blocked: bool) -> dict[str, Any]:
    if blocked:
        return {
            "score": None,
            "tier": "not_applicable_blocked",
            "note": "Calibration blocked; policy cartography intentionally withheld.",
            "checks": {},
        }
    out_dir = app_dir / "output"
    pub_p = out_dir / "publication_brief.md"
    rep_p = out_dir / "report.md"
    src_p = pub_p if (pub_p.is_file() and not pub_p.is_symlink()) else rep_p
    text = src_p.read_text(encoding="utf-8", errors="replace") if (src_p.is_file() and not src_p.is_symlink()) else ""
    sens_doc = _safe_read_json(out_dir / "sensitivity.json")
    sens_blob = json.dumps(sens_doc, ensure_ascii=False) if isinstance(sens_doc, dict) else ""
    combined = text + "\n" + sens_blob

    checks: dict[str, dict[str, Any]] = {}

    # 1. Dual decision-rule frontiers (efficiency + Do-No-Harm)
    has_eff = bool(re.search(r"efficiency\s+frontier|cost[- ]effectiveness\s+frontier|strictly\s+dominated|extendedly\s+dominated", text, re.I))
    has_dnh = bool(re.search(r"do[- ]no[- ]harm|health[- ]non[- ]inferiority|health\s+impact\s+first", text, re.I))
    checks["dual_decision_rules"] = {
        "score": (0.5 if has_eff else 0.0) + (0.5 if has_dnh else 0.0),
        "weight": 0.22,
        "has_efficiency_frontier": has_eff,
        "has_do_no_harm_frontier": has_dnh,
    }

    # 2. Budget / supply / delivery cap feasibility & assurance
    has_cap = bool(re.search(r"budget[- ]cap|annual\s+(?:budget|delivery|dose)\s+cap|supply[- ]cap|fixed[- ]stock|95\s*%\s+assurance|feasible\s+arm", text, re.I))
    checks["cap_feasibility_and_assurance"] = {
        "score": 1.0 if has_cap else 0.0,
        "weight": 0.16,
        "has_cap_analysis": has_cap,
    }

    # 3. Explicit "What Flips the Decision?" threshold table
    has_flip_sec = bool(re.search(r"what\s+flips\s+the\s+decision|decision[- ]flip\s+threshold|switch\s+threshold", text, re.I))
    has_flip_tbl = bool(re.search(r"what\s+flips\s+the\s+decision[\s\S]{0,500}\|[^|\n]+\|[^|\n]+\|", text, re.I))
    checks["decision_flip_thresholds"] = {
        "score": 1.0 if has_flip_tbl else (0.6 if has_flip_sec else 0.0),
        "weight": 0.22,
        "has_flip_section": has_flip_sec,
        "has_flip_table": has_flip_tbl,
    }

    # 4. 2D strategy phase map / surface & continuous risk-gradient / severity curve
    has_phase = bool(re.search(r"phase\s+map|phase\s+space|2d\s+(?:strategy|threshold|price)|win[s]?\s+[\d.]+%\s+of\s+cells|decision\s+cartography", combined, re.I))
    has_grad = bool(re.search(r"risk\s+gradient|severity\s+sweep|shortage\s+severity|across\s+(?:willingness[- ]to[- ]pay|thresholds|price\s+levels|coverage)", combined, re.I))
    cart_pngs = [
        p.name for p in (out_dir.glob("*.png") if out_dir.is_dir() else [])
        if re.search(r"cartography|phase|frontier|ceac|heatmap|sweep|surface", p.name, re.I)
    ]
    cart_sc = (0.40 if has_phase else 0.0) + (0.35 if has_grad else 0.0) + (0.25 if cart_pngs else 0.0)
    checks["phase_maps_and_risk_gradient"] = {
        "score": round(cart_sc, 4),
        "weight": 0.20,
        "has_phase_map": has_phase,
        "has_risk_gradient": has_grad,
        "cartography_pngs": sorted(cart_pngs)[:6],
    }

    # 5. Competing-model structural uncertainty & Value of Information (EVPI/EVPPI)
    has_struct = bool(re.search(r"structural\s+uncertainty|competing[- ]model|minimax[- ]regret|share\s+of\s+decision\s+variance", text, re.I))
    has_voi = bool(re.search(r"\b(?:evpi|evppi)\b|value\s+of\s+(?:information|resolving|knowing)", text, re.I))
    checks["structural_uncertainty_and_voi"] = {
        "score": (0.55 if has_struct else 0.0) + (0.45 if has_voi else 0.0),
        "weight": 0.20,
        "has_structural_comparison": has_struct,
        "has_voi": has_voi,
    }

    total = round(sum(c["score"] * c["weight"] for c in checks.values()), 4)
    return {"score": total, "tier": _tier_from_score(total), "checks": checks}


def assess_workspace_brief(path: str | Path) -> dict[str, Any]:
    """Run the 3-axis supplementary brief assessment on a workspace or Harbor trial directory."""
    app_dir = resolve_app_dir(path)
    out_dir = app_dir / "output"
    pub_p = out_dir / "publication_brief.md"
    rep_p = out_dir / "report.md"
    src_p = pub_p if (pub_p.is_file() and not pub_p.is_symlink()) else rep_p
    brief_text = src_p.read_text(encoding="utf-8", errors="replace") if (src_p.is_file() and not src_p.is_symlink()) else ""
    blocked = _is_blocked_workspace(app_dir, brief_text)

    clarity = _score_brief_clarity_visual(app_dir, blocked=blocked)
    epistemic = _score_holdout_epistemic_discipline(app_dir, blocked=blocked)
    cartography = _score_decision_cartography(app_dir, blocked=blocked)

    active_scores = [d["score"] for d in (clarity, epistemic, cartography) if isinstance(d.get("score"), (int, float))]
    composite = round(sum(active_scores) / len(active_scores), 4) if active_scores else 0.0
    return {
        "schema_version": "supplementary_brief_v1",
        "path": str(Path(path).expanduser().resolve()),
        "app_dir": str(app_dir),
        "blocked_calibration": blocked,
        "composite_score": composite,
        "composite_tier": _tier_from_score(composite),
        "dimensions": {
            "brief_clarity_visual": clarity,
            "holdout_epistemic_discipline": epistemic,
            "decision_cartography": cartography,
        },
    }
