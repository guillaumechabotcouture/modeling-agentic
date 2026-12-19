"""Track review findings and 3-tier claim confidence against primary claims locked at intake."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

VALID_CLAIM_TYPES = frozenset({"empirical_forensic", "calibration_fit", "directional_policy", "quantitative_policy"})
POLICY_CLAIM_TYPES = frozenset({"directional_policy", "quantitative_policy"})
VALID_VERDICT_POLARITIES = frozenset({"supported", "refuted", "inconclusive", "not_evaluated"})
CLAIM_TIERS = ("high_confidence", "directional_conditional", "exploratory_withheld")
_PIVOTAL_DECISION_IMPACTS = frozenset({"pivotal", "pivotal_direction", "pivotal_magnitude"})
_VALID_DECISION_IMPACTS = frozenset({"pivotal", "pivotal_direction", "pivotal_magnitude", "non_pivotal"})
_VALID_DEFECT_SCOPES = frozenset({"data_or_denominator", "model_or_policy"})
_VALID_ROOT_CAUSES = frozenset({"fixable_formulation_or_data", "data_non_identifiable", "review_unavailable"})
_CLAIM_ID_RE = re.compile(r"[a-z][a-z0-9_]*")
_FORK_STUDY_KEYS = frozenset({"invariant", "direction_invariant", "sign_holds", "flipped", "decision_flipped", "magnitude_sensitive"})


def is_pivotal_impact(impact: Any) -> bool:
    return str(impact or "").strip().lower() in _PIVOTAL_DECISION_IMPACTS


def _clean_md_text(value: Any, *, fallback: str = "") -> str:
    return re.sub(r"^[#>*\-\s]+", "", " ".join(str(value or fallback).split()).replace("<", "&lt;").replace(">", "&gt;")).strip() or fallback

def _clean_str_list(raw: Any) -> list[str]:
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()] if isinstance(raw, list) else []

def _load_contract_doc(contract: Path) -> dict[str, Any]:
    if not contract.is_file() or contract.is_symlink():
        return {}
    try:
        doc = yaml.safe_load(contract.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}

def read_primary_claims(contract: Path) -> dict[str, str]:
    claims = _load_contract_doc(contract).get("primary_claims")
    return {k: v.strip() for k, v in claims.items() if isinstance(k, str) and _CLAIM_ID_RE.fullmatch(k) and isinstance(v, str) and v.strip()} if isinstance(claims, dict) else {}


def read_claim_metadata(contract: Path) -> dict[str, dict[str, Any]]:
    """Read claim_type and citable provenance refs per primary_claim from decision_contract.yaml."""
    doc = _load_contract_doc(contract)
    claims = doc.get("primary_claims")
    if not isinstance(claims, dict):
        return {}
    evidence = doc.get("claim_evidence") if isinstance(doc.get("claim_evidence"), dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for key, value in claims.items():
        if not (isinstance(key, str) and _CLAIM_ID_RE.fullmatch(key) and isinstance(value, str) and value.strip()):
            continue
        ev = evidence.get(key) if isinstance(evidence.get(key), dict) else {}
        raw_type = str(ev.get("claim_type") or "").strip().lower()
        dfs, bibs = _clean_str_list(ev.get("data_files")), _clean_str_list(ev.get("bib_refs"))
        out[key] = {
            "statement": value.strip(), "claim_type": raw_type if raw_type in VALID_CLAIM_TYPES else "",
            "data_files": dfs, "bib_refs": bibs, "assumptions": _clean_str_list(ev.get("assumptions")),
            "has_empirical_origin": bool(dfs or bibs),
        }
    return out


def validate_fork_invariance(raw: Any) -> dict[str, dict[str, Any]]:
    """Normalize per-claim or study-level hypothesis fork-invariance declarations."""
    if not isinstance(raw, dict):
        return {}

    def _norm(val: Any) -> dict[str, Any] | None:
        if isinstance(val, bool):
            return {"checked": True, "invariant": val, "direction_invariant": val, "flipped": not val, "magnitude_sensitive": False}
        if not isinstance(val, dict):
            return None
        inv = val["invariant"] if isinstance(val.get("invariant"), bool) else None
        dir_inv = val["direction_invariant"] if isinstance(val.get("direction_invariant"), bool) else (val["sign_holds"] if isinstance(val.get("sign_holds"), bool) else inv)
        flipped = bool(val.get("flipped") or val.get("decision_flipped") or dir_inv is False)
        mag_sens = bool(val.get("magnitude_sensitive") or (inv is False and dir_inv is True))
        return {"checked": True, "invariant": inv, "direction_invariant": dir_inv, "flipped": flipped, "magnitude_sensitive": mag_sens} if (inv is not None or dir_inv is not None or flipped or mag_sens) else None

    out: dict[str, dict[str, Any]] = {}
    if any(k in _FORK_STUDY_KEYS for k in raw) and (st := _norm(raw)):
        out["__study__"] = st
    for k, v in raw.items():
        if isinstance(k, str) and k not in _FORK_STUDY_KEYS and (ent := _norm(v)):
            out[k] = ent
    return out


_EMPTY_FORK: dict[str, Any] = {
    "checked": False, "invariant": None, "direction_invariant": None, "flipped": False, "magnitude_sensitive": False,
}


def _fork_for_claim(fork_map: dict[str, dict[str, Any]], cid: str, claim_type: str = "") -> tuple[dict[str, Any], bool]:
    if cid in fork_map:
        return fork_map[cid], True
    if claim_type in ("empirical_forensic", "calibration_fit"):
        return dict(_EMPTY_FORK), False
    if "__study__" in fork_map:
        return fork_map["__study__"], False
    return dict(_EMPTY_FORK), False

def _format_claims_packet(claims: dict[str, str], claim_meta: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    if not claim_meta or not any((claim_meta.get(k) or {}).get("claim_type") for k in claims):
        return dict(claims)
    return {k: {"statement": v, "claim_type": (claim_meta.get(k) or {}).get("claim_type") or "unspecified"} for k, v in claims.items()}


def scope_prompt(claims: dict[str, str], *, claim_meta: dict[str, dict[str, Any]] | None = None) -> str:
    if not claims:
        return ""
    return (
        "\nFor each HIGH issue, include:\n"
        "- `affected_claims`: JSON list of ONLY directly altered primary claim IDs (`[]` if none; omit if unknown),\n"
        "- `claim_links` (required when tagging >= 2 claims): JSON object mapping each tagged `claim_id` to a 1-phrase mechanism link,\n"
        "- `decision_impact`: `\"pivotal_direction\"` (flips policy ranking/threshold/sign), `\"pivotal_magnitude\"` (shifts point estimate/ICER/CI while direction holds), or `\"non_pivotal\"`,\n"
        "- `defect_scope`: `\"data_or_denominator\"` or `\"model_or_policy\"` (do NOT tag pure `empirical_forensic` claims for a `model_or_policy` bug),\n"
        "- `root_cause`: `\"fixable_formulation_or_data\"` or `\"data_non_identifiable\"`.\n"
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
        if not isinstance(entry, dict) or not entry.get("identifiable_from_data", True) or entry.get("passed", True):
            continue
        tid = str(entry.get("target_id") or "unknown").strip()
        claims = [str(c) for c in (entry.get("claims") or []) if isinstance(c, str) and c.strip()]
        rel = entry.get("rel_error")
        rel_str = f" (rel_error={100.0 * float(rel):.1f}%)" if isinstance(rel, (int, float)) else ""
        why = str(entry.get("why_pivotal") or "").strip()
        claim_txt = f"Pivotal calibration target '{tid}' failed: modeled={entry.get('modeled_point')} vs observed={entry.get('observed_anchor')}{rel_str}." + (f" Decision impact: {why}" if why else "")
        out.append({
            "review_id": f"pivotal_target:{tid}", "review_source": "pivotal_target", "severity": "HIGH",
            "claim": claim_txt, "affected_claims": claims, "scope_known": bool(claims),
            "decision_impact": "pivotal", "root_cause": "fixable_formulation_or_data", "target_id": tid,
        })
    return out


_IMPACT_RANK = {
    "non_pivotal": 0,
    "unspecified": 1,
    "pivotal_magnitude": 2,
    "pivotal": 3,
    "pivotal_direction": 4,
}
_DEDUP_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "not", "but", "into", "over", "only",
    "has", "have", "does", "did", "was", "were", "can", "may", "still", "model", "data", "claim",
    "claims", "stage", "check", "checks", "output", "report", "value", "values", "using", "used",
    "when", "where", "which", "while", "both", "each", "their", "its", "all", "any", "per", "than",
    "different", "uses", "also", "even", "without", "before", "after", "same", "other", "more",
    "less", "under", "between", "within", "across", "through",
})
_DEDUP_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_ARTIFACT_FILE_RE = re.compile(r"\b([a-z0-9_.\-]+\.(?:py|json|csv|yaml|yml|md|png|npz))\b", re.I)


def _finding_tf(issue: dict[str, Any]) -> dict[str, int]:
    """Build term-frequency map weighting crisp claim text 2x and evidence text 1x."""
    tf: dict[str, int] = {}
    for field, weight in (("claim", 2), ("evidence", 1)):
        txt = str(issue.get(field) or "").lower()
        for tok in _DEDUP_TOKEN_RE.findall(txt):
            if tok in _DEDUP_STOPWORDS or tok.isdigit():
                continue
            tf[tok] = tf.get(tok, 0) + weight
    return tf


def _finding_artifacts(issue: dict[str, Any]) -> set[str]:
    arts: set[str] = set()
    if isinstance(ra := issue.get("recheck_artifact"), dict) and isinstance(ra.get("path"), str) and ra["path"].strip():
        arts.add(Path(ra["path"].strip()).name.lower())
    if isinstance(art := issue.get("artifact"), str) and art.strip():
        arts.add(Path(art.strip()).name.lower())
    for field in ("claim", "evidence"):
        val = str(issue.get(field) or "")
        for m in _ARTIFACT_FILE_RE.findall(val):
            arts.add(m.lower())
    return arts


def _tfidf_cosine(v1: dict[str, int], n1: float, v2: dict[str, int], n2: float, idf: dict[str, float]) -> float:
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    dot = 0.0
    for t, c1 in v1.items():
        c2 = v2.get(t)
        if c2 is not None:
            w = idf.get(t, 1.0)
            dot += (1.0 + math.log(c1)) * (1.0 + math.log(c2)) * (w * w)
    return dot / (n1 * n2)


def _finding_entity_keys(issue: dict[str, Any]) -> dict[str, str]:
    """Extract explicit scoped entity identifiers (lever_id / target_id / scenario_id) that must never merge across conflicts."""
    out: dict[str, str] = {}
    for k in ("lever_id", "target_id", "scenario_id"):
        val = str(issue.get(k) or "").strip().lower()
        if val:
            out[k] = val
    return out


def _content_tokens(text: str) -> set[str]:
    """Extract normalized non-stopword content tokens (>=3 chars, excluding filenames) for defect distinctness checks."""
    cleaned = _ARTIFACT_FILE_RE.sub(" ", str(text or "").lower())
    return {
        tok for tok in _DEDUP_TOKEN_RE.findall(cleaned)
        if len(tok) >= 3 and tok not in _DEDUP_STOPWORDS and not tok.isdigit()
    }


def _coalesce_alias_assessments(
    rows: list[dict[str, Any]],
    canon_id: str,
    artifact_hashes: dict[str, str] | None,
    required_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Coalesce assessment rows mapped to one canonical cluster (canonical ID + merged_from_ids aliases).

    Fail-closed rules:
    - Duplicate assessments for the exact same raw `review_id` fail closed to `{}`.
    - When `required_ids` is supplied (merged cluster with materially distinct member defects),
      ALL required IDs must be explicitly assessed before the cluster can coalesce to a non-open status.
    - When distinct IDs in a merged cluster are each assessed (e.g. Stage 4b sign-off resolving both
      `math:1` and `policy_prose:1`), coalesce ONLY when every row independently validates to the
      same non-open status (`resolved` with verified artifact digest, or `evidence_limited`).
      Any `open`/invalid row or status conflict keeps the cluster unresolved (`{}`).
    """
    if not rows:
        return {}
    seen_raw: set[str] = set()
    for row in rows:
        raw_id = str(row.get("review_id") or "").strip()
        if raw_id in seen_raw:
            return {}
        seen_raw.add(raw_id)
    if required_ids and not (required_ids <= seen_raw):
        return {}
    if len(rows) == 1:
        return rows[0]

    def _effective_status(row: dict[str, Any]) -> str:
        ev = row.get("evidence")
        ev_clean = ev.strip() if isinstance(ev, str) else ""
        st = row.get("status")
        art = row.get("artifact")
        digest = (artifact_hashes or {}).get(art) if isinstance(art, str) else None
        has_rep = isinstance(row.get("repair"), str) and bool(row["repair"].strip())
        if st not in ("resolved", "evidence_limited") or not ev_clean or (st == "resolved" and not digest):
            return "open"
        if st == "evidence_limited" and (
            len(ev_clean) < 12 or has_rep or (isinstance(art, str) and art.strip() and artifact_hashes and not digest)
        ):
            return "open"
        return str(st)

    eff_statuses = [_effective_status(r) for r in rows]
    if any(s == "open" for s in eff_statuses) or len(set(eff_statuses)) != 1:
        return {}
    for row in rows:
        if str(row.get("review_id") or "").strip() == canon_id:
            return row
    return rows[0]


def deduplicate_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster duplicate HIGH findings across parallel/sequential critics into one canonical finding.

    Uses zero-dependency TF-IDF cosine similarity (claim weighted 2x, evidence 1x) combined with
    affected-claim / artifact overlap and greedy best-match clustering. Preserves every unique
    defect, never merges distinct `pivotal_target:*` or `review_unavailable` entries, never merges
    conflicting explicit `lever_id`/`target_id`/`scenario_id`, disjoint known claim scopes, or
    conflicting explicit `root_cause`, keeps distinct findings from the same critic separate unless
    near-identical (`cos >= 0.65`), preserves unknown scope conservatively, upgrades merged
    `decision_impact` to the stricter rank (never letting `unspecified` overwrite explicit pivotal
    impact), upgrades mixed `defect_scope` conservatively to `data_or_denominator`, unions scoped
    `affected_claims`, and records `merged_from_ids` so recheck assessments bind cleanly.
    """
    if len(findings) <= 1:
        return [dict(f) for f in findings if isinstance(f, dict)]

    # Deterministic priority: preserve pivotal_target / pre_policy / stricter-impact findings as cluster heads
    def _head_priority(item: dict[str, Any], idx: int) -> tuple[int, int, int]:
        rid = str(item.get("review_id") or "")
        src_rank = 0 if rid.startswith("pivotal_target:") else (1 if rid.startswith("pre_policy") else 2)
        imp = str(item.get("decision_impact") or "unspecified").strip().lower()
        return (src_rank, -_IMPACT_RANK.get(imp, 1), idx)

    indexed = sorted(
        [(idx, dict(f)) for idx, f in enumerate(findings) if isinstance(f, dict)],
        key=lambda pair: _head_priority(pair[1], pair[0]),
    )
    items = [pair[1] for pair in indexed]
    n_docs = len(items)
    tfs = [_finding_tf(it) for it in items]
    df: dict[str, int] = {}
    for tf in tfs:
        for t in tf:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}
    norms = [
        math.sqrt(sum(((1.0 + math.log(c)) * idf.get(t, 1.0)) ** 2 for t, c in tf.items()))
        for tf in tfs
    ]
    scope_known_list = [bool(it.get("scope_known", "affected_claims" in it)) for it in items]
    claims_list = [set(_clean_str_list(it.get("affected_claims"))) if scope_known_list[k] else set() for k, it in enumerate(items)]
    arts_list = [_finding_artifacts(it) for it in items]
    entities_list = [_finding_entity_keys(it) for it in items]
    rc_list = [
        str(it.get("root_cause") or "").strip().lower()
        if str(it.get("root_cause") or "").strip().lower() in _VALID_ROOT_CAUSES
        else ""
        for it in items
    ]

    def _is_non_mergeable(it: dict[str, Any]) -> bool:
        rid = str(it.get("review_id") or "").strip()
        src = str(it.get("review_source") or "").strip().lower()
        rc = str(it.get("root_cause") or "").strip().lower()
        return rid.startswith("pivotal_target:") or rc == "review_unavailable" or src.endswith(":error")

    non_mergeable = [_is_non_mergeable(it) for it in items]

    def _entities_conflict(e1: dict[str, str], e2: dict[str, str]) -> bool:
        return any(k in e2 and e1[k] != e2[k] for k in e1)

    # Build all eligible candidate cross-finding merge edges sorted by descending similarity
    edges: list[tuple[float, int, int]] = []
    for i in range(n_docs):
        if non_mergeable[i] or len(tfs[i]) < 3:
            continue
        src_i = str(items[i].get("review_source") or "").strip().lower()
        scp_i = str(items[i].get("defect_scope") or "unspecified").strip().lower()
        rc_i = rc_list[i]
        for j in range(i + 1, n_docs):
            if non_mergeable[j] or len(tfs[j]) < 3:
                continue
            if _entities_conflict(entities_list[i], entities_list[j]):
                continue
            rc_j = rc_list[j]
            if rc_i and rc_j and rc_i != rc_j:
                continue
            src_j = str(items[j].get("review_source") or "").strip().lower()
            same_src = bool(src_i and src_i == src_j)
            cos = _tfidf_cosine(tfs[i], norms[i], tfs[j], norms[j], idf)
            if same_src:
                if cos < 0.65:
                    continue
            else:
                if cos < 0.22:
                    continue
            # Claim / artifact compatibility check — NEVER merge disjoint non-empty known claim scopes
            ci, cj = claims_list[i], claims_list[j]
            arts_ov = bool(arts_list[i] & arts_list[j])
            if ci and cj:
                if not (ci & cj):
                    continue
                c_ov = len(ci & cj) / max(min(len(ci), len(cj)), 1)
                claims_ok = c_ov >= 0.5
            elif (scope_known_list[i] and ci) or (scope_known_list[j] and cj):
                # One scoped + one unscoped/empty: require artifact overlap or strong cosine
                claims_ok = arts_ov or cos >= 0.40
            else:
                claims_ok = arts_ov or (cos >= 0.30)
            if not claims_ok:
                continue
            # If defect_scope disagrees across critics, require strong lexical/claim overlap
            scp_j = str(items[j].get("defect_scope") or "unspecified").strip().lower()
            if scp_i != "unspecified" and scp_j != "unspecified" and scp_i != scp_j:
                if not (cos >= 0.25 and (arts_ov or (ci and cj and len(ci & cj) >= 1))):
                    continue
            edges.append((cos, i, j))

    edges.sort(key=lambda e: (-e[0], e[1], e[2]))

    # Greedy best-match clustering: keep higher-priority head (smaller index in `items`),
    # prevent merging two distinct items from the exact same critic unless cos >= 0.65,
    # and enforce transitive compatibility across explicit entities, known claim scopes, and root causes.
    parent = list(range(n_docs))
    cluster_sources: dict[int, set[str]] = {
        i: ({str(items[i].get("review_source") or "").strip().lower()} - {""}) for i in range(n_docs)
    }
    cluster_entities: dict[int, dict[str, str]] = {i: dict(entities_list[i]) for i in range(n_docs)}
    cluster_known_claims: dict[int, set[str]] = {i: set(claims_list[i]) for i in range(n_docs)}
    cluster_rcs: dict[int, set[str]] = {i: ({rc_list[i]} if rc_list[i] else set()) for i in range(n_docs)}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cos, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri == rj:
            continue
        if ri > rj:
            ri, rj = rj, ri
        if cos < 0.65 and (cluster_sources[ri] & cluster_sources[rj]):
            continue
        if _entities_conflict(cluster_entities[ri], cluster_entities[rj]):
            continue
        if cluster_rcs[ri] and cluster_rcs[rj] and cluster_rcs[ri] != cluster_rcs[rj]:
            continue
        if cluster_known_claims[ri] and cluster_known_claims[rj] and not (cluster_known_claims[ri] & cluster_known_claims[rj]):
            continue
        parent[rj] = ri
        cluster_sources[ri].update(cluster_sources[rj])
        cluster_entities[ri].update(cluster_entities[rj])
        cluster_known_claims[ri].update(cluster_known_claims[rj])
        cluster_rcs[ri].update(cluster_rcs[rj])

    groups: dict[int, list[int]] = {}
    for idx in range(n_docs):
        groups.setdefault(_find(idx), []).append(idx)

    out: list[dict[str, Any]] = []
    for root_idx in sorted(groups):
        members = groups[root_idx]
        head = items[root_idx]
        h_claims = set(claims_list[root_idx])
        h_scope_known = scope_known_list[root_idx]
        for m_idx in members[1:]:
            item = items[m_idx]
            rid = str(item.get("review_id") or "").strip()
            src = str(item.get("review_source") or "").strip()
            item_claims = claims_list[m_idx]
            item_scope_known = scope_known_list[m_idx]
            h_imp = str(head.get("decision_impact") or "unspecified").strip().lower()
            i_imp = str(item.get("decision_impact") or "unspecified").strip().lower()
            if _IMPACT_RANK.get(i_imp, 1) > _IMPACT_RANK.get(h_imp, 1):
                head["decision_impact"] = item.get("decision_impact")
            # Conservatively preserve data_or_denominator scope so empirical claims are never insulated by a model_or_policy head
            h_scp = str(head.get("defect_scope") or "unspecified").strip().lower()
            i_scp = str(item.get("defect_scope") or "unspecified").strip().lower()
            if i_scp == "data_or_denominator" or (h_scp == "unspecified" and i_scp in _VALID_DEFECT_SCOPES):
                head["defect_scope"] = item.get("defect_scope")
            # Conservatively preserve explicit root_cause if head lacked one
            if not rc_list[root_idx] and rc_list[m_idx]:
                head["root_cause"] = item.get("root_cause")
                rc_list[root_idx] = rc_list[m_idx]
            # Never narrow unknown scope: if any merged member has scope_known=False, keep cluster unscoped
            if not h_scope_known or not item_scope_known:
                h_scope_known = False
                head["scope_known"] = False
                head.pop("affected_claims", None)
            else:
                merged_c = sorted(h_claims | item_claims)
                if merged_c:
                    head["affected_claims"] = merged_c
                    h_claims.update(item_claims)
            if isinstance(il := item.get("claim_links"), dict):
                hl = dict(head.get("claim_links")) if isinstance(head.get("claim_links"), dict) else {}
                for lk, lv in il.items():
                    if lk not in hl and isinstance(lv, str) and lv.strip():
                        hl[lk] = lv.strip()
                if hl:
                    head["claim_links"] = hl
            m_ids = list(head.get("merged_from_ids") or [])
            for cand_id in [rid, *(item.get("merged_from_ids") or [])]:
                cs = str(cand_id or "").strip()
                if cs and cs != str(head.get("review_id") or "").strip() and cs not in m_ids:
                    m_ids.append(cs)
            if m_ids:
                head["merged_from_ids"] = m_ids
            m_srcs = list(head.get("merged_sources") or ([head.get("review_source")] if head.get("review_source") else []))
            for cand_src in [item.get("review_source"), *(item.get("merged_sources") or [])]:
                ss = str(cand_src or "").strip()
                if ss and ss not in m_srcs:
                    m_srcs.append(ss)
            if len(m_srcs) > 1:
                head["merged_sources"] = m_srcs
            # Preserve distinct non-canonical claims and fixes losslessly so repairs & sign-off never drop merged defects
            h_claim = str(head.get("claim") or "").strip()
            i_claim = str(item.get("claim") or "").strip()
            m_claims = list(head.get("merged_claims") or [])
            seen_mc = {h_claim.lower()} | {str(mc.get("claim") or "").strip().lower() for mc in m_claims if isinstance(mc, dict)}
            for cand_mc in (
                ([{"review_id": rid, "claim": i_claim}] if i_claim else [])
                + [mc for mc in (item.get("merged_claims") or []) if isinstance(mc, dict)]
            ):
                c_txt = str(cand_mc.get("claim") or "").strip()
                if c_txt and c_txt.lower() not in seen_mc:
                    seen_mc.add(c_txt.lower())
                    m_claims.append({"review_id": str(cand_mc.get("review_id") or rid).strip(), "claim": c_txt})
            if m_claims:
                head["merged_claims"] = m_claims

            h_fix = str(head.get("fix") or head.get("repair") or "").strip()
            i_fix = str(item.get("fix") or item.get("repair") or "").strip()
            m_fixes = list(head.get("merged_fixes") or [])
            seen_mf = ({h_fix.lower()} if h_fix else set()) | {str(mf).strip().lower() for mf in m_fixes if isinstance(mf, str)}
            for cand_mf in ([i_fix] if i_fix else []) + [mf for mf in (item.get("merged_fixes") or []) if isinstance(mf, str)]:
                f_txt = str(cand_mf or "").strip()
                if f_txt and f_txt.lower() not in seen_mf:
                    seen_mf.add(f_txt.lower())
                    m_fixes.append(f_txt)
            if m_fixes:
                head["merged_fixes"] = m_fixes

            # Flag clusters whose merged members describe materially distinct claims or fixes so canonical-only
            # sign-off cannot silently resolve an unverified member defect.
            pair_cos = _tfidf_cosine(tfs[root_idx], norms[root_idx], tfs[m_idx], norms[m_idx], idf)
            ct_h, ct_i = _content_tokens(h_claim), _content_tokens(i_claim)
            claim_ov = (len(ct_h & ct_i) / max(min(len(ct_h), len(ct_i)), 1)) if (ct_h and ct_i) else 1.0
            ft_h, ft_i = _content_tokens(h_fix), _content_tokens(i_fix)
            fix_distinct = bool(
                (i_fix and not h_fix)
                or (ft_h and ft_i and (len(ft_h & ft_i) / max(min(len(ft_h), len(ft_i)), 1)) < 0.60)
            )
            if item.get("has_distinct_merged_defects") or pair_cos < 0.35 or claim_ov < 0.60 or fix_distinct:
                head["has_distinct_merged_defects"] = True

            h_ev = str(head.get("evidence") or "").strip()
            i_ev = str(item.get("evidence") or "").strip()
            if i_ev and i_ev not in h_ev and len(h_ev) < 420:
                head["evidence"] = (f"{h_ev} | Also ({src or rid}): {i_ev}")[:600]
        out.append(head)
    return out


def recheck_prompt(
    claims: dict[str, str], findings: list[dict[str, Any]], phase: str, *,
    verification: dict[str, Any] | None = None, claim_meta: dict[str, dict[str, Any]] | None = None,
    post_repair_round: bool = False,
) -> str:
    packet: dict[str, Any] = {"primary_claims": _format_claims_packet(claims, claim_meta), "findings": findings}
    if verification is not None:
        packet["calibration_verification"] = verification
    post_repair = (
        "IMPORTANT (POST-REPAIR RECHECK): Enforce a strict 3-state separation: "
        "`resolved` if verified fixed in the revised artifact (including any carried-over `pre_policy:*` finding fixed in later stages); "
        "`open` (`root_cause=fixable_formulation_or_data`) ONLY for genuine, executable code/model/accounting bugs with a concrete, untested fix in `repair`; "
        "`evidence_limited` (`root_cause=data_non_identifiable`) for irreducible data-vintage, external-trial population mismatch, missing historical surveillance/covariate, or non-identifiable caveats that cannot be fixed by code edits (do NOT classify vintage/external-data limitations as open fixable bugs). "
        if post_repair_round else ""
    )
    return (
        f"Review the {phase} artifacts read-only. For EVERY supplied review_id (including any carried-over `pre_policy:*` IDs; assessing a canonical ID resolves its `merged_from_ids` EXCEPT when `has_distinct_merged_defects=true`, in which case assess EVERY ID in `merged_from_ids` as well as the canonical `review_id` individually), return assessments with "
        "review_id, status (resolved, open, or evidence_limited), decision_impact (pivotal_direction, pivotal_magnitude, or non_pivotal), "
        "defect_scope (data_or_denominator or model_or_policy), root_cause (fixable_formulation_or_data or data_non_identifiable), "
        "and concrete evidence from the revised artifacts. " + post_repair
        + "To resolve a finding, include artifact as an exact workspace-relative path and report the finding-specific result in evidence. "
        "Inspect the actual execution path from model to likelihood or policy rows; a disclosure or generic verifier pass does not resolve a code bug. "
        "Use pivotal_direction if ranking/threshold/sign could flip; pivotal_magnitude if only exact estimates/ICERs/CIs shift while direction holds; "
        "non_pivotal for localized nuances. Distinguish true code/model bugs (`open`, `fixable_formulation_or_data`) from irreducible data-vintage or external-anchor caveats (`evidence_limited`, `data_non_identifiable`). "
        "For issues without affected_claims or with scope_known=false, name ONLY directly impacted primary claim IDs (plus claim_links when tagging >= 2 claims), or []. "
        "For open issues, include repair only if concrete. Return JSON with verdict (PASS or REVISE), assessments, and critical_issues ONLY for genuinely new HIGH code/model/data bugs not already covered by supplied findings "
        "(each with claim, severity, affected_claims, claim_links, decision_impact, defect_scope, root_cause, evidence, and repair). "
        "Keep shell inspection focused (<= 10 targeted read-only commands). Use the supplied IDs exactly.\n\n"
        + json.dumps(packet, indent=2)
    )


def _assess_single_finding(
    issue: dict[str, Any], check: dict[str, Any], claims: dict[str, str],
    artifact_hashes: dict[str, str] | None, still_failing_pivotal: set[str], preserve_existing_statuses: bool,
) -> dict[str, Any]:
    reopened_ev_limited = False
    if preserve_existing_statuses and not check:
        prev_st = str(issue.get("status") or "open").strip().lower()
        status = prev_st if prev_st in ("resolved", "evidence_limited", "open") else "open"
        recheck_ev, recheck_art = issue.get("recheck_evidence"), issue.get("recheck_artifact")
        recheck_rep = issue.get("recheck_repair") if status == "open" else None
    else:
        evidence = check.get("evidence")
        ev_clean = evidence.strip() if isinstance(evidence, str) else ""
        raw_status, artifact = check.get("status"), check.get("artifact")
        status = raw_status
        digest = (artifact_hashes or {}).get(artifact) if isinstance(artifact, str) else None
        has_repair = isinstance(check.get("repair"), str) and bool(check["repair"].strip())
        if status not in ("resolved", "evidence_limited") or not ev_clean or (status == "resolved" and not digest):
            if raw_status == "evidence_limited":
                reopened_ev_limited = True
            status = "open"
        if status == "evidence_limited" and (
            len(ev_clean) < 12 or has_repair or (isinstance(artifact, str) and artifact.strip() and artifact_hashes and not digest)
        ):
            status = "open"
            reopened_ev_limited = True
        recheck_ev = ev_clean or None if isinstance(evidence, str) else None
        recheck_art = {"path": artifact, "sha256": digest} if digest else None
        recheck_rep = check.get("repair") if status == "open" and isinstance(check.get("repair"), str) else None

    scope = issue.get("affected_claims") if issue.get("scope_known", "affected_claims" in issue) else None
    scope = check.get("affected_claims") if scope is None else scope
    scope_known = isinstance(scope, list) and all(isinstance(k, str) and k in claims for k in scope)
    raw_imp = str(check.get("decision_impact") or issue.get("decision_impact") or "").strip().lower()
    raw_scp = str(check.get("defect_scope") or issue.get("defect_scope") or "").strip().lower()
    raw_rc = str(check.get("root_cause") or issue.get("root_cause") or "").strip().lower()
    decision_impact = raw_imp if raw_imp in _VALID_DECISION_IMPACTS else "unspecified"
    defect_scope = raw_scp if raw_scp in _VALID_DEFECT_SCOPES else "unspecified"
    if status == "evidence_limited":
        root_cause = "data_non_identifiable"
    elif reopened_ev_limited or (status == "open" and bool(check) and raw_rc == "data_non_identifiable"):
        root_cause = "fixable_formulation_or_data"
    else:
        root_cause = raw_rc if raw_rc in _VALID_ROOT_CAUSES else "fixable_formulation_or_data"
    if issue["review_id"] in still_failing_pivotal:
        status, decision_impact, root_cause = "open", "pivotal", "fixable_formulation_or_data"

    raw_links = check.get("claim_links") if isinstance(check.get("claim_links"), dict) else issue.get("claim_links")
    claim_links = {lk: lv.strip() for lk, lv in raw_links.items() if isinstance(lk, str) and lk in claims and isinstance(lv, str) and lv.strip()} if isinstance(raw_links, dict) else {}
    out: dict[str, Any] = {
        **issue, "status": status, "affected_claims": sorted(set(scope)) if scope_known else list(claims),
        "scope_known": scope_known, "decision_impact": decision_impact, "defect_scope": defect_scope,
        "root_cause": root_cause, "recheck_evidence": recheck_ev, "recheck_artifact": recheck_art, "recheck_repair": recheck_rep,
    }
    if claim_links:
        out["claim_links"] = claim_links
    return out


def assess_claims(
    claims: dict[str, str], findings: list[dict[str, Any]], recheck: dict[str, Any], *,
    source: str = "recheck", artifact_hashes: dict[str, str] | None = None,
    verification: dict[str, Any] | None = None, claim_meta: dict[str, dict[str, Any]] | None = None,
    fork_invariance: dict[str, Any] | None = None, deterministic_calibration_ok: bool | None = None,
    soft_caveats: list[str] | tuple[str, ...] | None = None, preserve_existing_statuses: bool = False,
    pre_verified_evidence_limited: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assess findings and assign 3-tier confidence (`high_confidence`, `directional_conditional`, `exploratory_withheld`)."""
    verdict = str(recheck.get("verdict") or "SKIPPED").upper()
    met = verification.get("metrics") if isinstance(verification, dict) and isinstance(verification.get("metrics"), dict) else {}
    still_failing_pivotal = {
        f"pivotal_target:{str(e.get('target_id') or '').strip()}"
        for e in (met.get("pivotal_target_results") or [])
        if isinstance(e, dict) and e.get("identifiable_from_data", True) and not e.get("passed", True) and str(e.get("target_id") or "").strip()
    }
    all_findings = list(findings)
    known_ids = {issue["review_id"] for issue in all_findings}
    alias_to_canon: dict[str, str] = {}
    for issue in all_findings:
        cid = str(issue.get("review_id") or "").strip()
        if cid:
            alias_to_canon[cid] = cid
            for aid in (issue.get("merged_from_ids") or []):
                astr = str(aid or "").strip()
                if astr and astr not in alias_to_canon:
                    alias_to_canon[astr] = cid
    for pf in (pivotal_target_findings(verification) if isinstance(verification, dict) else ()):
        if pf["review_id"] not in known_ids:
            all_findings.append(pf)
            known_ids.add(pf["review_id"])
            alias_to_canon[pf["review_id"]] = pf["review_id"]

    assessments: dict[str, list[dict[str, Any]]] = {}
    if verdict in ("PASS", "REVISE") and isinstance(recheck.get("assessments"), list):
        for row in recheck["assessments"]:
            if isinstance(row, dict) and isinstance(row.get("review_id"), str):
                canon_id = alias_to_canon.get(row["review_id"].strip())
                if canon_id is not None:
                    assessments.setdefault(canon_id, []).append(row)

    new_findings = high_findings(source, {"critical_issues": recheck.get("critical_issues")})
    items = [
        _assess_single_finding(
            issue,
            _coalesce_alias_assessments(
                assessments.get(issue["review_id"], []),
                issue["review_id"],
                artifact_hashes,
                required_ids=(
                    {str(issue["review_id"]).strip()}
                    | {str(aid).strip() for aid in (issue.get("merged_from_ids") or []) if str(aid or "").strip()}
                ) if (issue.get("has_distinct_merged_defects") and issue.get("merged_from_ids")) else None,
            ),
            claims, artifact_hashes, still_failing_pivotal, preserve_existing_statuses,
        )
        for issue in all_findings + new_findings
    ]
    # Re-attach already-verified pre-policy evidence_limited findings without re-queuing them as open_pivotal_fixable
    if pre_verified_evidence_limited:
        existing_ids = {str(it.get("review_id") or "") for it in items}
        for ev_item in pre_verified_evidence_limited:
            if not isinstance(ev_item, dict):
                continue
            eid = str(ev_item.get("review_id") or "").strip()
            if not eid or eid in existing_ids:
                continue
            if eid in still_failing_pivotal:
                items.append(_assess_single_finding(ev_item, {}, claims, artifact_hashes, still_failing_pivotal, False))
            else:
                items.append(_assess_single_finding(ev_item, {}, claims, artifact_hashes, still_failing_pivotal, True))
            existing_ids.add(eid)
    open_pivotal_fixable = [it["review_id"] for it in items if it["status"] == "open" and is_pivotal_impact(it["decision_impact"]) and it["root_cause"] == "fixable_formulation_or_data"]
    pivotal_evidence_limited = [
        it["review_id"] for it in items
        if it["status"] != "resolved" and is_pivotal_impact(it["decision_impact"]) and (it["status"] == "evidence_limited" or it["root_cause"] == "data_non_identifiable")
    ]
    val_fork = validate_fork_invariance({**(met.get("fork_invariance") if isinstance(met.get("fork_invariance"), dict) else {}), **(fork_invariance if isinstance(fork_invariance, dict) else {})})
    det_cal_ok = True if deterministic_calibration_ok is None else bool(deterministic_calibration_ok)
    caveat_tags = [str(c).strip() for c in (soft_caveats or ()) if str(c).strip()]
    if met.get("host_holdout_failed") is True and "holdout_underperforms_naive_baseline" not in caveat_tags:
        caveat_tags.append("holdout_underperforms_naive_baseline")

    claim_status: dict[str, dict[str, Any]] = {}
    pivotal_blocked_claims, unblocked_claims, magnitude_caveated_claims, empirical_unblocked_claims, policy_or_model_claims = [], [], [], [], []
    claim_tiers: dict[str, str] = {}
    tier_counts: dict[str, int] = {t: 0 for t in CLAIM_TIERS}
    policy_tier_counts: dict[str, int] = {t: 0 for t in CLAIM_TIERS}
    n_policy_claims = 0

    for key, statement in claims.items():
        meta = (claim_meta or {}).get(key) if isinstance(claim_meta, dict) and isinstance((claim_meta or {}).get(key), dict) else {}
        ctype = str(meta.get("claim_type") or "").strip().lower()
        ctype = ctype if ctype in VALID_CLAIM_TYPES else ""
        if ctype != "empirical_forensic":
            policy_or_model_claims.append(key)

        linked, insulated_model = [], []
        for it in items:
            if key not in it["affected_claims"] or it["status"] == "resolved":
                continue
            if ctype == "empirical_forensic" and meta.get("has_empirical_origin") and it.get("defect_scope") == "model_or_policy" and it.get("review_source") != "pivotal_target":
                insulated_model.append(it["review_id"])
            else:
                linked.append(it)

        fork, fork_is_claim_specific = _fork_for_claim(val_fork, key, ctype)
        # v4.8.0 (A2): ONLY a claim-specific verified fork entry may promote a claim over a pivotal finding;
        # a study-wide __study__ flag must NEVER lift unmapped policy claims over open pivotal_direction objections.
        fork_can_promote = bool(fork_is_claim_specific)
        # Only a claim-specific fork flip hard-blocks that claim; a study-wide flip flag (e.g. from a broad
        # sensitivity sweep) grades unmapped policy claims as directional_conditional (`study_fork_sensitive`).
        fork_blocks_claim = bool(fork["flipped"]) and fork_is_claim_specific
        study_fork_sensitive = bool(fork["flipped"]) and not fork_is_claim_specific and ctype not in ("empirical_forensic", "calibration_fit")
        claim_caveat_tags = [] if (ctype == "empirical_forensic" and meta.get("has_empirical_origin")) else caveat_tags

        pivotal_open, mag_caveats, fork_promoted = [], [], []
        for it in linked:
            if it["status"] == "open" and is_pivotal_impact(it["decision_impact"]) and it["root_cause"] == "fixable_formulation_or_data":
                is_host_piv = it.get("review_source") == "pivotal_target"
                if it["decision_impact"] == "pivotal_magnitude" and not is_host_piv and (ctype != "quantitative_policy" or (fork_can_promote and fork["invariant"] is True)):
                    mag_caveats.append(it["review_id"])
                elif not is_host_piv and fork_can_promote and not fork["flipped"] and (fork["direction_invariant"] is True or fork["invariant"] is True) and ctype != "quantitative_policy":
                    fork_promoted.append(it["review_id"])
                else:
                    pivotal_open.append(it["review_id"])

        ev_limited = [it["review_id"] for it in linked if it["status"] == "evidence_limited" or it["root_cause"] == "data_non_identifiable"]
        pivotal_blocked = bool((not det_cal_ok) or pivotal_open or fork_blocks_claim)
        magnitude_caveated = bool((mag_caveats or fork_promoted) and not pivotal_blocked)

        if not det_cal_ok:
            tier, tier_reasons = "exploratory_withheld", ["deterministic_calibration_failed"]
        elif pivotal_blocked:
            tier = "exploratory_withheld"
            tier_reasons = (["pivotal_blocker"] if pivotal_open else []) + (["fork_decision_flipped"] if fork_blocks_claim else [])
        elif magnitude_caveated or ev_limited or linked or fork["magnitude_sensitive"] or study_fork_sensitive or claim_caveat_tags:
            tier = "directional_conditional"
            tier_reasons = (
                (["magnitude_caveated"] if mag_caveats else []) + (["fork_direction_invariant"] if fork_promoted else [])
                + (["evidence_limited"] if ev_limited else []) + (["fork_magnitude_sensitive"] if fork["magnitude_sensitive"] else [])
                + (["study_fork_sensitive"] if study_fork_sensitive else [])
                + (["open_non_pivotal_finding"] if (linked and not (mag_caveats or fork_promoted or ev_limited)) else []) + claim_caveat_tags
            )
        else:
            tier, tier_reasons = "high_confidence", (["fork_invariant"] if (fork_can_promote and fork["invariant"] is True) else ["no_open_findings"])

        status = "no_open_findings" if not linked else ("magnitude_caveated" if magnitude_caveated else ("exploratory" if any(it["status"] == "open" for it in linked) else "evidence_limited"))
        tier_counts[tier] += 1
        if ctype in POLICY_CLAIM_TYPES:
            n_policy_claims += 1
            policy_tier_counts[tier] += 1
        claim_tiers[key] = tier
        (pivotal_blocked_claims if pivotal_blocked else unblocked_claims).append(key)
        if not pivotal_blocked and ctype == "empirical_forensic":
            empirical_unblocked_claims.append(key)
        if magnitude_caveated:
            magnitude_caveated_claims.append(key)

        entry_out: dict[str, Any] = {
            "statement": statement, "status": status, "tier": tier, "tier_reasons": tier_reasons,
            "pivotal_blocked": pivotal_blocked, "magnitude_caveated": magnitude_caveated,
            "findings": [it["review_id"] for it in linked], "pivotal_findings": pivotal_open,
            "magnitude_caveat_findings": mag_caveats + fork_promoted, "evidence_limited_findings": ev_limited,
            "insulated_model_findings": insulated_model,
        }
        if ctype:
            entry_out["claim_type"] = ctype
        if meta:
            entry_out["evidence_origin"] = {k: list(meta.get(k) or []) for k in ("data_files", "bib_refs", "assumptions")}
        claim_status[key] = entry_out

    has_unresolved = any(it["status"] != "resolved" for it in items)
    all_claims_pivotal_blocked = bool(claims) and len(pivotal_blocked_claims) == len(claims)
    all_policy_claims_pivotal_blocked = bool(policy_or_model_claims) and all(claim_status[k]["pivotal_blocked"] for k in policy_or_model_claims)
    should_hard_block = bool((not det_cal_ok) or all_claims_pivotal_blocked or all_policy_claims_pivotal_blocked)
    policy_tier_counts, n_policy_claims, all_policy_claims_withheld = _compute_policy_withholding(claim_status, study_blocked=should_hard_block)
    study_admission = "block" if should_hard_block else (
        "admit_scoped" if (tier_counts["directional_conditional"] > 0 or tier_counts["exploratory_withheld"] > 0 or has_unresolved or caveat_tags) else "admit"
    )
    return {
        "source": source,
        "recheck_verdict": verdict, "claims": claim_status, "findings": items,
        "has_unresolved_findings": has_unresolved,
        "evidence_limited_ids": [it["review_id"] for it in items if it["status"] == "evidence_limited"],
        "open_pivotal_fixable": open_pivotal_fixable, "pivotal_evidence_limited": pivotal_evidence_limited,
        "pivotal_blocked_claims": sorted(pivotal_blocked_claims), "unblocked_claims": sorted(unblocked_claims),
        "magnitude_caveated_claims": sorted(magnitude_caveated_claims), "empirical_unblocked_claims": sorted(empirical_unblocked_claims),
        "all_claims_pivotal_blocked": all_claims_pivotal_blocked, "all_policy_claims_pivotal_blocked": all_policy_claims_pivotal_blocked,
        "claim_tiers": claim_tiers, "tier_counts": tier_counts,
        "policy_tier_counts": policy_tier_counts, "n_policy_claims": n_policy_claims,
        "all_policy_claims_withheld": all_policy_claims_withheld,
        "study_admission": study_admission, "should_hard_block": should_hard_block, "fork_invariance": val_fork,
    }


def publication_notice(review: dict[str, Any]) -> str:
    """Render authoritative claim confidence tiers and unresolved findings for downstream briefs."""
    from v3.brief_format import _classify_claim_prefix, _prefix_claim_statement

    claims_map = review.get("claims") if isinstance(review.get("claims"), dict) else {}
    has_non_high = any(
        isinstance(c, dict)
        and (c.get("tier") in ("directional_conditional", "exploratory_withheld") or _classify_claim_prefix(c) is not None)
        for c in claims_map.values()
    )
    if not review.get("has_unresolved_findings") and not has_non_high:
        return ""
    study_cal_blocked = bool(
        review.get("calibration_blocked")
        or review.get("should_hard_block")
        or str(
            review.get("study_admission")
            or review.get("decision_readiness")
            or review.get("status")
            or ""
        ).strip().lower()
        in ("block", "blocked", "blocked_calibration", "calibration_blocked")
    )
    lines = ["## Outstanding specialist findings", ""]
    for claim in claims_map.values():
        if not isinstance(claim, dict):
            continue
        statement = _clean_md_text(claim.get("statement"))
        claim_pfx = _classify_claim_prefix(claim, study_calibration_blocked=study_cal_blocked)
        if claim.get("pivotal_blocked") or claim.get("tier") == "exploratory_withheld" or _classify_claim_prefix(claim) is not None:
            disp_stmt = _prefix_claim_statement(statement, claim_pfx)
            lines.append(f"- **Insufficient fit (exploratory only — do not use for policy decision)** · {disp_stmt}")
        elif claim.get("status") == "magnitude_caveated" or claim.get("magnitude_caveated"):
            lines.append(f"- **Directional finding only (magnitude caveated — exact point estimate/ICER sensitive to open defect)** · {statement}")
        elif claim.get("status") == "evidence_limited":
            lines.append(f"- **Evidence-limited** · {statement}")
        elif claim.get("tier") == "directional_conditional":
            reasons = _clean_md_text(", ".join(str(r) for r in (claim.get("tier_reasons") or [])[:2]))
            lines.append(f"- **Directional / Conditional** ({reasons or 'caveated'}) · {statement}")
        elif claim.get("status") == "exploratory":
            lines.append(f"- **Exploratory** · {statement}")
        ev_ids = [str(x) for x in (claim.get("evidence_limited_findings") or []) if x]
        if ev_ids and claim.get("status") != "evidence_limited":
            lines.append(f"  - Includes **Evidence-limited** finding(s): {', '.join(ev_ids)}")
    for issue in review.get("findings") or []:
        if isinstance(issue, dict) and issue.get("status") != "resolved":
            finding = _clean_md_text(issue.get("claim"), fallback="Unresolved specialist finding")
            imp = str(issue.get("decision_impact") or "").strip().lower()
            tags = ([imp] if imp in _PIVOTAL_DECISION_IMPACTS else []) + ([f"evidence_limited:{issue.get('review_id') or ''}"] if issue.get("status") == "evidence_limited" else [])
            lines.append(f"- [{' | '.join(tags)}] {finding}" if tags else f"- {finding}")
    return "\n".join(lines) + "\n\n"


def _compute_policy_withholding(claims_map: dict[str, Any], *, study_blocked: bool) -> tuple[dict[str, int], int, bool]:
    """Compute policy-tier counts and authoritative `all_policy_claims_withheld` flag from effective claim types."""
    pol_counts: dict[str, int] = {t: 0 for t in CLAIM_TIERS}
    n_policy = 0
    untyped_non_emp: list[str] = []
    for entry in claims_map.values():
        if not isinstance(entry, dict):
            continue
        ctype = str(entry.get("claim_type") or "").strip().lower()
        tier = str(entry.get("tier") or "").strip().lower()
        if ctype in POLICY_CLAIM_TYPES:
            n_policy += 1
            if tier in pol_counts:
                pol_counts[tier] += 1
        elif ctype not in ("empirical_forensic", "calibration_fit"):
            untyped_non_emp.append(tier)
    all_withheld = bool(
        study_blocked
        or (n_policy > 0 and pol_counts["high_confidence"] == 0 and pol_counts["directional_conditional"] == 0)
        or (n_policy == 0 and bool(untyped_non_emp) and all(t == "exploratory_withheld" for t in untyped_non_emp))
    )
    return pol_counts, n_policy, all_withheld


def normalize_verdict_polarity(raw: Any) -> str | None:
    """Normalize an explicitly declared claim verdict polarity (never regex-guessed from prose)."""
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in VALID_VERDICT_POLARITIES:
        return s
    if s in ("confirmed", "positive", "holds", "passes", "passed"):
        return "supported"
    if s in ("negative", "rejected", "falsified", "failed", "disconfirmed", "contradicted"):
        return "refuted"
    if s in ("uncertain", "ambiguous", "mixed", "withheld", "exploratory", "evidence_limited"):
        return "inconclusive"
    if s in ("blocked", "calibration_blocked", "untested", "skipped"):
        return "not_evaluated"
    return None


def enrich_claim_polarities(
    review: dict[str, Any],
    *,
    provenance_doc: dict[str, Any] | None = None,
    answer_doc: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Attach explicitly declared `verdict_polarity` and `all_policy_claims_withheld` onto `claim_review.json` in place."""
    claims_map = review.get("claims") if isinstance(review.get("claims"), dict) else {}
    prov_claims = (
        provenance_doc.get("claims")
        if isinstance(provenance_doc, dict) and isinstance(provenance_doc.get("claims"), dict)
        else (provenance_doc if isinstance(provenance_doc, dict) else {})
    )
    ans_verdicts = (
        answer_doc.get("claim_verdicts")
        if isinstance(answer_doc, dict) and isinstance(answer_doc.get("claim_verdicts"), dict)
        else {}
    )
    study_adm = str(review.get("study_admission") or "").strip().lower()
    study_blocked = bool(review.get("should_hard_block") or review.get("calibration_blocked") or study_adm in ("block", "blocked", "blocked_calibration"))
    polarities: dict[str, str] = {}

    for cid, entry in claims_map.items():
        if not isinstance(entry, dict):
            continue
        prov_e = prov_claims.get(cid) if isinstance(prov_claims.get(cid), dict) else {}
        ans_raw = ans_verdicts.get(cid)
        ans_e = ans_raw if isinstance(ans_raw, dict) else {}
        ans_str_pol = ans_raw if isinstance(ans_raw, str) else None
        ctype = str(entry.get("claim_type") or prov_e.get("claim_type") or "").strip().lower()
        if ctype in VALID_CLAIM_TYPES and not entry.get("claim_type"):
            entry["claim_type"] = ctype
        tier = str(entry.get("tier") or "").strip().lower()
        reasons = [str(r) for r in (entry.get("tier_reasons") or [])]

        explicit_pol = (
            normalize_verdict_polarity(entry.get("verdict_polarity"))
            or normalize_verdict_polarity(ans_e.get("verdict_polarity") or ans_e.get("polarity") or ans_str_pol)
            or normalize_verdict_polarity(prov_e.get("verdict_polarity") or prov_e.get("polarity"))
        )
        if study_blocked and ctype != "empirical_forensic":
            pol: str | None = "not_evaluated"
        elif "deterministic_calibration_failed" in reasons and ctype != "empirical_forensic":
            pol = "not_evaluated"
        elif tier == "exploratory_withheld" or bool(entry.get("pivotal_blocked")):
            pol = explicit_pol if explicit_pol in ("inconclusive", "not_evaluated") else ("inconclusive" if explicit_pol is not None else None)
        else:
            pol = explicit_pol
        if pol is not None:
            entry["verdict_polarity"] = pol
            polarities[cid] = pol

    pol_counts, n_policy, all_withheld = _compute_policy_withholding(claims_map, study_blocked=study_blocked)
    review["policy_tier_counts"] = pol_counts
    review["n_policy_claims"] = n_policy
    review["all_policy_claims_withheld"] = all_withheld
    return polarities
