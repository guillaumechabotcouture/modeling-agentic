"""Intake contract, manifest integrity, pivotal targets, and end-to-end claim provenance verification."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

from v3._verifier.common import (
    DOI_RE,
    PMID_RE,
    _CLAIM_EVIDENCE_FIELDS,
    _PMCID_RE,
    _VALID_CLAIM_TYPES,
    _collect_verified_manifest_files,
    _matches_seal_quarantine,
    _normalize_rel_data_path,
    _safe_read_json,
    _safe_read_yaml,
    _to_float,
    _validate_json_safe_tree,
    _verify_manifest_files,
)

_RAW_SEARCH_RE = re.compile(r"^(?:epmc|europepmc|pubmed|scholar|crossref|openalex|s2)_search.*\.(?:json|xml|csv|txt)$", re.I)
_FX_COL_RE = re.compile(r"(?:^|_)(?:fx|fcrf|ppp|exchange_?rate|conversion_?factor|price_?level)(?:$|_)", re.I)
_BIB_STOP = frozenset({"and", "et", "al", "the", "for", "from", "with", "study", "report", "table", "fig", "ref", "paper"})
_CUTOFF_INCL_RE = re.compile(
    r"(?:published|literature|papers?|studies|sources?|evidence|cutoff)[^.\n]{0,90}?"
    r"(?:on\s+or\s+before|<=|≤|cutoff(?:\s+date|\s+year)?\s*[:=]?)\s*\**\s*((?:19|20)\d{2})(?:-\d{2}-\d{2})?\b",
    re.I,
)
_CUTOFF_EXCL_RE = re.compile(
    r"(?:published|literature|papers?|studies|sources?|evidence)[^.\n]{0,60}?"
    r"(?:prior\s+to|strictly\s+before|(?<!or\s)before)\s*\**\s*((?:19|20)\d{2})\b"
    r"|do\s+not\s+(?:search\s+for,\s+fetch,\s+or\s+)?(?:cite|fetch|use|consult)[^.\n]{0,60}?\b((?:19|20)\d{2})\b",
    re.I,
)
_YEAR_4D_RE = re.compile(r"\b((?:19|20)\d{2})\b")


def _parse_year_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        iv = int(val)
        return iv if 1900 <= iv <= 2150 and float(val) == float(iv) else None
    m = _YEAR_4D_RE.search(str(val))
    return int(m.group(1)) if m else None


def extract_evidence_cutoff_year(
    instruction: str | None = None, *, contract_doc: dict[str, Any] | None = None,
) -> int | None:
    """Extract maximum allowed bibliography publication year from env, contract, or commission text."""
    for env_k in ("V3_EVIDENCE_CUTOFF_YEAR", "MA_MAX_PUB_YEAR"):
        if (yr := _parse_year_int(os.environ.get(env_k, "").strip())) is not None:
            return yr
    if isinstance(contract_doc, dict):
        for k in ("evidence_cutoff_year", "cutoff_year", "blinding_cutoff_year", "evidence_cutoff_date", "cutoff_date"):
            if (yr := _parse_year_int(contract_doc.get(k))) is not None:
                return yr
        if isinstance(bl := contract_doc.get("blinding"), dict):
            for k in ("evidence_cutoff_year", "cutoff_year", "cutoff_date", "evidence_cutoff_date"):
                if (yr := _parse_year_int(bl.get(k))) is not None:
                    return yr
    if not instruction:
        return None
    found: list[int] = []
    for m in _CUTOFF_INCL_RE.finditer(instruction):
        found.append(int(m.group(1)))
    for m in _CUTOFF_EXCL_RE.finditer(instruction):
        found.append(int(m.group(1) or m.group(2)) - 1)
    return min(found) if found else None


def check_bibliography_cutoff(
    app_dir: Path, hard: list[str], metrics: dict[str, Any], *, evidence_cutoff_year: int | None = None,
) -> None:
    """Flag bibliography.json 'papers' entries with publication year strictly greater than cutoff_year."""
    cutoff = evidence_cutoff_year
    if cutoff is None:
        cutoff = extract_evidence_cutoff_year(contract_doc=_safe_read_yaml(app_dir / "decision_contract.yaml"))
    if cutoff is None:
        return
    metrics["evidence_cutoff_year"] = int(cutoff)
    bib_doc = _safe_read_json(app_dir / "output" / "bibliography.json")
    papers = bib_doc.get("papers") if isinstance(bib_doc, dict) else None
    if not isinstance(papers, list):
        return
    violations: list[str] = []
    for idx, p in enumerate(papers):
        if not isinstance(p, dict):
            continue
        yr = next(
            (y for k in ("year", "pub_year", "publication_year", "date") if (y := _parse_year_int(p.get(k))) is not None),
            None,
        )
        if yr is not None and yr > int(cutoff):
            lbl = str(p.get("title") or p.get("id") or p.get("citation") or f"papers[{idx}]").strip()[:70]
            violations.append(f"{lbl!r} (year={yr} > {cutoff})")
    if violations:
        metrics["bibliography_post_cutoff_entries"] = violations[:10]
        hard.append(
            f"bibliography.json 'papers' contains {len(violations)} post-cutoff entry/entries (year > {cutoff}): "
            f"{'; '.join(violations[:3])}. Remove post-cutoff literature from 'papers' "
            f"(or move historical dataset release metadata to 'datasets' with actual data years <= {cutoff})."
        )


def _check_str_list(val: Any) -> list[str] | None:
    return [x.strip() for x in val] if (isinstance(val, list) and all(isinstance(x, str) and x.strip() for x in val)) else None


def _extract_pivotal_rows(raw_chk: Any) -> dict[str, dict[str, Any]]:
    src = raw_chk.get("targets", raw_chk) if isinstance(raw_chk, dict) else raw_chk
    if isinstance(src, dict):
        return {str(k): v for k, v in src.items() if isinstance(v, dict)}
    return {it["target_id"]: it for it in src if isinstance(it, dict) and isinstance(it.get("target_id"), str)} if isinstance(src, list) else {}


def _evidence_contract_issues(
    doc: dict[str, Any], *, verified_manifest_files: set[str] | None = None,
    manifest_url_files: set[str] | None = None, warn: list[str] | None = None, sealed_preholdout: bool = False,
) -> list[str]:
    if "claim_evidence" not in doc:
        return []
    evidence, claims = doc["claim_evidence"], doc.get("primary_claims")
    if not isinstance(claims, dict) or not claims or not isinstance(evidence, dict):
        return ["claim_evidence requires a mapping keyed by primary_claims IDs"]
    if set(evidence) != set(claims):
        return ["claim_evidence must cover exactly the primary_claims IDs"]
    issues: list[str] = []
    for claim, entry in evidence.items():
        if not isinstance(claim, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", claim):
            issues.append(f"invalid primary claim ID {claim!r}")
            continue
        missing = [f for f in _CLAIM_EVIDENCE_FIELDS if not isinstance(entry, dict) or not isinstance(entry.get(f), str) or not entry[f].strip()]
        if missing:
            issues.append(f"claim_evidence.{claim} missing non-empty text fields {missing}")
            continue
        if not any(k in entry for k in ("claim_type", "data_files", "bib_refs", "assumptions")):
            if warn is not None:
                warn.append(f"claim_evidence.{claim} omits structured provenance fields (claim_type, data_files, bib_refs)")
            continue
        ctype = ""
        if entry.get("claim_type") is not None:
            raw_ct = entry["claim_type"].strip().lower() if isinstance(entry["claim_type"], str) else ""
            if raw_ct not in _VALID_CLAIM_TYPES:
                issues.append(f"claim_evidence.{claim} has invalid claim_type {entry['claim_type']!r}")
            else:
                ctype = raw_ct
        valid_dfs, valid_bibs, valid_ass = [], [], []
        if entry.get("data_files") is not None:
            dfs = _check_str_list(entry["data_files"])
            if dfs is None:
                issues.append(f"claim_evidence.{claim}.data_files must be a list of non-empty relative filenames")
            else:
                for raw_f in dfs:
                    norm = _normalize_rel_data_path(raw_f)
                    if not norm:
                        issues.append(f"claim_evidence.{claim}.data_files contains invalid or escaping path {raw_f!r}")
                    elif verified_manifest_files is not None and norm not in verified_manifest_files:
                        if sealed_preholdout and _matches_seal_quarantine(norm, doc):
                            valid_dfs.append(norm)
                        else:
                            issues.append(f"claim_evidence.{claim} references data_file '{raw_f}' not found in data_collected/manifest.json")
                    else:
                        valid_dfs.append(norm)
                        if manifest_url_files is not None and norm not in manifest_url_files and warn is not None:
                            warn.append(f"claim_evidence.{claim} data_file '{norm}' has no http(s) source_url in manifest.json")
        for fld, dst in (("bib_refs", valid_bibs), ("assumptions", valid_ass)):
            if entry.get(fld) is not None:
                lst = _check_str_list(entry[fld])
                if lst is None:
                    issues.append(f"claim_evidence.{claim}.{fld} must be a list of non-empty strings")
                else:
                    dst.extend(lst)
        if not (valid_dfs or valid_bibs or valid_ass):
            issues.append(f"claim_evidence.{claim} declares no citable origin (provide data_files, bib_refs, or assumptions)")
        elif ctype == "empirical_forensic" and not (valid_dfs or valid_bibs):
            issues.append(f"claim_evidence.{claim} has claim_type='empirical_forensic' with no citable origin")
    return issues


def _pivotal_targets_contract_issues(doc: dict[str, Any]) -> list[str]:
    if "pivotal_targets" not in doc:
        return []
    targets = doc["pivotal_targets"]
    if not isinstance(targets, list) or not targets:
        return ["pivotal_targets must be a non-empty list of target mappings"]
    claims = doc.get("primary_claims") if isinstance(doc.get("primary_claims"), dict) else {}
    issues, seen = [], set()
    for idx, e in enumerate(targets):
        if not isinstance(e, dict):
            issues.append(f"pivotal_targets[{idx}] must be a mapping")
            continue
        tid = e.get("target_id")
        if not isinstance(tid, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", tid):
            issues.append(f"pivotal_targets[{idx}] missing valid snake_case target_id")
            continue
        if tid in seen:
            issues.append(f"duplicate pivotal_targets target_id {tid!r}")
        seen.add(tid)
        tc = _check_str_list(e.get("claims"))
        if not tc:
            issues.append(f"pivotal_targets.{tid} requires a non-empty claims list")
        elif claims and (unk := [c for c in tc if c not in claims]):
            issues.append(f"pivotal_targets.{tid} references unknown primary_claims {unk}")
        for fld in ("stream", "why_pivotal"):
            if not isinstance(e.get(fld), str) or not e[fld].strip():
                issues.append(f"pivotal_targets.{tid} missing non-empty {fld!r}")
        obs = _to_float(e.get("observed_anchor"))
        if obs is None or not math.isfinite(obs):
            issues.append(f"pivotal_targets.{tid} missing finite numeric observed_anchor")
        if not isinstance(e.get("identifiable_from_data"), bool):
            issues.append(f"pivotal_targets.{tid} requires boolean identifiable_from_data")
        mr, ma = _to_float(e.get("max_rel_error")), _to_float(e.get("max_abs_error"))
        if not ((mr is not None and math.isfinite(mr) and 0.0 < mr <= 5.0) or (ma is not None and math.isfinite(ma) and ma > 0.0) or e.get("ci_must_cover") is True):
            issues.append(f"pivotal_targets.{tid} requires quantitative criterion (max_rel_error, max_abs_error, or ci_must_cover)")
    return issues


def _normalize_pivotal_contract_spec(entries: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(entries, list):
        return {}
    return {
        e["target_id"]: {
            "claims": sorted(c for c in (e.get("claims") or []) if isinstance(c, str)),
            "observed_anchor": _to_float(e.get("observed_anchor")),
            "max_rel_error": _to_float(e.get("max_rel_error")),
            "max_abs_error": _to_float(e.get("max_abs_error")),
            "ci_must_cover": e.get("ci_must_cover") is True,
            "identifiable_from_data": bool(e.get("identifiable_from_data", True)),
        }
        for e in entries if isinstance(e, dict) and isinstance(e.get("target_id"), str)
    }


def _load_contract_with_lock(app_dir: Path, locked_path: str | Path | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    ws = _safe_read_yaml(app_dir / "decision_contract.yaml")
    lk = _safe_read_yaml(Path(locked_path)) if locked_path is not None else None
    return (ws if isinstance(ws, dict) else {}), (lk if isinstance(lk, dict) else None)


def check_pivotal_targets(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, stage: str = "full", locked_contract_path: str | Path | None = None,
) -> None:
    """Host-recomputed verification of decision-critical calibration targets."""
    ws_doc, locked_doc = _load_contract_with_lock(app_dir, locked_contract_path)
    doc = ws_doc
    if locked_doc and isinstance(locked_doc.get("pivotal_targets"), list) and locked_doc["pivotal_targets"]:
        doc = locked_doc
        if _normalize_pivotal_contract_spec(ws_doc.get("pivotal_targets")) != _normalize_pivotal_contract_spec(locked_doc["pivotal_targets"]):
            hard.append("decision_contract.yaml pivotal_targets altered or removed after Stage 1 intake lock")

    targets = doc.get("pivotal_targets") if isinstance(doc, dict) else None
    if not isinstance(targets, list) or not targets:
        return

    def _fail_all(reason: str) -> None:
        metrics["pivotal_target_results"] = [
            {"target_id": e["target_id"], "claims": [c for c in (e.get("claims") or []) if isinstance(c, str) and c.strip()],
             "identifiable_from_data": bool(e.get("identifiable_from_data", True)), "observed_anchor": _to_float(e.get("observed_anchor")),
             "modeled_point": None, "passed": False, "reasons": [reason], "why_pivotal": str(e.get("why_pivotal") or "").strip()}
            for e in targets if isinstance(e, dict) and isinstance(e.get("target_id"), str)
        ]

    checks_p = app_dir / "output" / "pivotal_target_checks.json"
    if not checks_p.is_file() or checks_p.is_symlink():
        _fail_all("missing output/pivotal_target_checks.json")
        hard.append("pivotal_targets declared in decision_contract.yaml but missing output/pivotal_target_checks.json")
        return
    try:
        by_id = _extract_pivotal_rows(json.loads(checks_p.read_text(encoding="utf-8")))
    except Exception as exc:
        _fail_all(f"invalid JSON: {exc}")
        hard.append(f"output/pivotal_target_checks.json invalid JSON: {exc}")
        return

    results, unident = [], []
    for e in targets:
        if not isinstance(e, dict) or not isinstance(e.get("target_id"), str):
            continue
        tid = e["target_id"]
        tc = [c for c in (e.get("claims") or []) if isinstance(c, str) and c.strip()]
        obs, ident, why = _to_float(e.get("observed_anchor")), bool(e.get("identifiable_from_data", True)), str(e.get("why_pivotal") or "").strip()
        if not ident:
            unident.append(tid)
        row = by_id.get(tid)
        if row is None:
            results.append({"target_id": tid, "claims": tc, "identifiable_from_data": ident, "observed_anchor": obs, "modeled_point": None, "passed": False, "why_pivotal": why})
            (hard if ident else warn).append(f"{'pivotal' if ident else 'unidentifiable pivotal'} target '{tid}' missing from output/pivotal_target_checks.json (claims={tc})")
            continue
        mod = _to_float(row.get("modeled_point") if row.get("modeled_point") is not None else row.get("modeled"))
        ci_lo, ci_hi = _to_float(row.get("ci_low")), _to_float(row.get("ci_high"))
        rep_obs = _to_float(row.get("observed_anchor") if row.get("observed_anchor") is not None else row.get("observed"))
        if obs is not None and rep_obs is not None and math.isfinite(obs) and math.isfinite(rep_obs) and abs(rep_obs - obs) > max(1e-6, 0.01 * abs(obs)):
            hard.append(f"pivotal target '{tid}' altered observed_anchor in pivotal_target_checks.json ({rep_obs} vs locked contract {obs})")
        if mod is None or not math.isfinite(mod) or obs is None or not math.isfinite(obs):
            results.append({"target_id": tid, "claims": tc, "identifiable_from_data": ident, "observed_anchor": obs, "modeled_point": mod, "passed": False, "why_pivotal": why})
            if ident:
                hard.append(f"pivotal target '{tid}' has missing or non-finite modeled_point ({mod!r}) in output/pivotal_target_checks.json")
            continue
        if ci_lo is not None and ci_hi is not None and (not math.isfinite(ci_lo) or not math.isfinite(ci_hi) or ci_lo > mod + 1e-9 or mod > ci_hi + 1e-9):
            hard.append(f"pivotal target '{tid}' has invalid CI ordering ({ci_lo} <= {mod} <= {ci_hi})")
        abs_err = abs(mod - obs)
        rel_err = abs_err / max(abs(obs), 1e-12) if abs(obs) > 1e-12 else (0.0 if abs_err <= 1e-12 else float("inf"))
        ci_cov = ci_lo is not None and ci_hi is not None and ci_lo <= obs <= ci_hi
        reasons = []
        mr, ma = _to_float(e.get("max_rel_error")), _to_float(e.get("max_abs_error"))
        if mr is not None and math.isfinite(mr) and mr > 0 and rel_err > mr:
            reasons.append(f"rel_error={100.0 * rel_err:.1f}% > {100.0 * mr:.1f}%")
        if ma is not None and math.isfinite(ma) and ma > 0 and abs_err > ma:
            reasons.append(f"abs_error={abs_err:.4g} > {ma:.4g}")
        if e.get("ci_must_cover") is True and not ci_cov:
            reasons.append(f"observed={obs} outside CI [{ci_lo}, {ci_hi}]")
        passed = not reasons
        results.append({
            "target_id": tid, "claims": tc, "identifiable_from_data": ident, "observed_anchor": obs, "modeled_point": mod,
            "ci_low": ci_lo, "ci_high": ci_hi, "abs_error": round(abs_err, 6) if math.isfinite(abs_err) else None,
            "rel_error": round(rel_err, 4) if math.isfinite(rel_err) else None, "ci_covers": ci_cov,
            "passed": passed, "reasons": reasons, "why_pivotal": why,
        })
        if ident and not passed:
            hard.append(f"pivotal target '{tid}' missed (claims={tc}): modeled={mod:.4g} vs observed={obs:.4g} ({'; '.join(reasons)})")
    metrics["pivotal_target_results"] = results
    if unident:
        metrics["pivotal_unidentifiable_targets"] = unident


def _build_bib_index(bib_p: Path, extra_urls: set[str] | None = None) -> dict[str, Any]:
    idx: dict[str, Any] = {"dois": set(), "pmids": set(), "pmcids": set(), "urls": set(extra_urls or set()), "ids": set(), "titles": [], "papers": []}
    doc = _safe_read_json(bib_p)
    papers = doc.get("papers") if isinstance(doc, dict) else None
    for p in (papers if isinstance(papers, list) else []):
        if not isinstance(p, dict):
            continue
        blob = json.dumps(p, ensure_ascii=False)
        idx["dois"].update(d.rstrip(".,);:]").lower() for d in DOI_RE.findall(blob))
        idx["pmids"].update(PMID_RE.findall(blob))
        if p.get("pmid") is not None and len(pm_s := re.sub(r"\D+", "", str(p["pmid"]))) >= 6:
            idx["pmids"].add(pm_s)
        idx["pmcids"].update(m.upper() for m in _PMCID_RE.findall(blob))
        for uk in ("url", "source_url", "doi_url", "link"):
            u = str(p.get(uk) or "").strip()
            if u.startswith(("http://", "https://")):
                idx["urls"].add(u.rstrip("/").lower())
        idx["ids"].update(str(p.get(ik) or "").strip().lower() for ik in ("id", "paper_id", "bib_id", "key", "citation_key") if str(p.get(ik) or "").strip())
        title = str(p.get("title") or "").strip().lower()
        if title:
            idx["titles"].append(title)
        ar = p.get("authors") or p.get("author") or ""
        auth = " ".join(str(a) for a in ar) if isinstance(ar, list) else str(ar)
        yr = str(p.get("year") or "").strip()
        if not re.fullmatch(r"(?:19|20)\d{2}", yr):
            ym = re.search(r"\b((?:19|20)\d{2})\b", blob)
            yr = ym.group(1) if ym else ""
        idx["papers"].append({"authors": f"{auth} {p.get('id') or ''} {p.get('citation') or ''}".lower(), "text": f"{auth} {title} {p.get('citation') or ''} {p.get('id') or ''}".lower(), "year": yr})
    return idx


def _bib_ref_resolves(ref: str, bib_index: dict[str, Any]) -> bool:
    s = str(ref or "").strip()
    if not s:
        return False
    if (dois := [d.rstrip(".,);:]").lower() for d in DOI_RE.findall(s)]):
        return any(d in bib_index["dois"] for d in dois)
    if (pmids := PMID_RE.findall(s)):
        return any(pm in bib_index["pmids"] for pm in pmids)
    if (pmcids := [m.upper() for m in _PMCID_RE.findall(s)]):
        return any(pmc in bib_index["pmcids"] for pmc in pmcids)
    low = s.lower()
    if low.startswith(("http://", "https://")):
        return low.rstrip("/") in bib_index["urls"]
    if low in bib_index["ids"] or (len(low) >= 12 and any(low in t or t in low for t in bib_index["titles"] if len(t) >= 12)):
        return True
    if (ym := re.search(r"\b((?:19|20)\d{2})\b", s)):
        yr, toks = ym.group(1), [t for t in re.findall(r"[a-zA-Z]{3,}", low) if t not in _BIB_STOP]
        if toks:
            for paper in bib_index["papers"]:
                if paper["year"] != yr:
                    continue
                if re.search(rf"\b{re.escape(toks[0])}\b", paper["authors"]) or (len(toks) >= 2 and sum(1 for t in toks if re.search(rf"\b{re.escape(t)}\b", paper["text"])) >= 2):
                    return True
    return False


def _extract_contract_claim_types(doc: dict[str, Any]) -> dict[str, str]:
    ev = doc.get("claim_evidence")
    return {
        cid: e["claim_type"].strip().lower()
        for cid, e in (ev.items() if isinstance(ev, dict) else [])
        if isinstance(cid, str) and isinstance(e, dict) and isinstance(e.get("claim_type"), str) and e["claim_type"].strip()
    }


def _check_output_ref(oref: str, app_root: Path, out_root: Path, cid: str, hard: list[str]) -> bool:
    if oref.lower().startswith(("http://", "https://")):
        hard.append(f"output/claim_provenance.json '{cid}' output_ref must be a local output/ path, not URL: {oref!r}")
        return False
    base = re.split(r"[:#]", oref, maxsplit=1)[0].strip()
    op = Path(base)
    if not base or op.is_absolute() or ".." in op.parts:
        hard.append(f"output/claim_provenance.json '{cid}' has invalid output_ref path {oref!r}")
        return False
    cand = app_root / op
    if not cand.exists() and not base.startswith("output/"):
        cand = app_root / "output" / op
    if cand.is_symlink():
        hard.append(f"output/claim_provenance.json '{cid}' output_ref must not be a symlink: {oref!r}")
        return False
    try:
        cand_res = cand.resolve()
    except OSError:
        hard.append(f"output/claim_provenance.json '{cid}' output_ref unresolvable: {oref!r}")
        return False
    if out_root not in cand_res.parents or not cand_res.is_file():
        hard.append(f"output/claim_provenance.json '{cid}' output_ref file missing under output/: {oref!r}")
        return False
    return True


def check_claim_provenance(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any], *, locked_contract_path: str | Path | None = None,
) -> None:
    """End-to-end deterministic verification of claim provenance against manifest, bibliography, and output/."""
    ws_doc, locked_doc = _load_contract_with_lock(app_dir, locked_contract_path)
    doc = ws_doc
    if locked_doc and isinstance(locked_doc.get("primary_claims"), dict):
        if _extract_contract_claim_types(ws_doc) != _extract_contract_claim_types(locked_doc):
            hard.append("decision_contract.yaml claim_type altered or removed after Stage 1 intake lock")
        doc = locked_doc
    claims = doc.get("primary_claims") if isinstance(doc, dict) else None
    if not isinstance(claims, dict) or not claims:
        return
    evidence = doc.get("claim_evidence") if isinstance(doc.get("claim_evidence"), dict) else {}
    has_struct = any(isinstance(e, dict) and any(k in e for k in ("claim_type", "data_files", "bib_refs", "assumptions")) for e in evidence.values())
    verified_files, _, verified_urls = _collect_verified_manifest_files(app_dir)
    bib_index = _build_bib_index(app_dir / "output" / "bibliography.json", extra_urls=verified_urls)

    for cid in claims:
        entry = evidence.get(cid)
        if isinstance(entry, dict) and isinstance(entry.get("bib_refs"), list):
            for ref in entry["bib_refs"]:
                if isinstance(ref, str) and ref.strip() and not _bib_ref_resolves(ref, bib_index):
                    hard.append(f"claim_evidence.{cid} has unresolved bib_ref {ref!r} not found in output/bibliography.json")

    prov_p = app_dir / "output" / "claim_provenance.json"
    if prov_p.is_symlink() or prov_p.parent.is_symlink():
        hard.append("output/claim_provenance.json must not be a symlink")
        return
    if not prov_p.is_file():
        (hard if has_struct else warn).append("decision_contract.yaml declares structured claim_evidence but missing output/claim_provenance.json" if has_struct else "missing output/claim_provenance.json")
        return
    try:
        prov_raw = json.loads(prov_p.read_text(encoding="utf-8"))
    except Exception as exc:
        hard.append(f"output/claim_provenance.json invalid JSON: {exc}")
        return
    if not isinstance(prov_raw, dict):
        hard.append("output/claim_provenance.json must be a JSON object")
        return
    prov_claims = prov_raw.get("claims") if isinstance(prov_raw.get("claims"), dict) else prov_raw
    if (missing_cids := [cid for cid in claims if cid not in prov_claims]):
        hard.append(f"output/claim_provenance.json missing primary_claims: {missing_cids}")

    app_root, out_root = app_dir.resolve(), (app_dir / "output").resolve()
    n_ok = total_d = total_b = 0
    for cid in claims:
        p_e = prov_claims.get(cid)
        if p_e is None:
            continue
        if not isinstance(p_e, dict):
            hard.append(f"output/claim_provenance.json entry for '{cid}' must be an object")
            continue
        before = len(hard)
        ev_e = evidence.get(cid) if isinstance(evidence.get(cid), dict) else {}
        locked_ct, got_ct = str(ev_e.get("claim_type") or "").strip().lower(), str(p_e.get("claim_type") or "").strip().lower()
        if locked_ct and got_ct != locked_ct:
            hard.append(f"output/claim_provenance.json claim_type altered for '{cid}' (got {got_ct!r}, locked {locked_ct!r})")
        elif got_ct and got_ct not in _VALID_CLAIM_TYPES:
            hard.append(f"output/claim_provenance.json has invalid claim_type {got_ct!r} for '{cid}'")
        eff_ct = locked_ct or got_ct

        valid_d, valid_b, valid_o = [], [], []
        raw_d = p_e.get("data_refs") if "data_refs" in p_e else p_e.get("data_files")
        if raw_d is not None:
            dlist = _check_str_list(raw_d)
            if dlist is None:
                hard.append(f"output/claim_provenance.json '{cid}'.data_refs must be a list of non-empty strings")
            else:
                for df in dlist:
                    norm = _normalize_rel_data_path(df)
                    if not norm or norm not in verified_files:
                        hard.append(f"output/claim_provenance.json '{cid}' references data_file '{df}' not found in data_collected/manifest.json")
                    else:
                        valid_d.append(norm)
        if p_e.get("bib_refs") is not None:
            blist = _check_str_list(p_e["bib_refs"])
            if blist is None:
                hard.append(f"output/claim_provenance.json '{cid}'.bib_refs must be a list of non-empty strings")
            else:
                for br in blist:
                    if not _bib_ref_resolves(br, bib_index):
                        hard.append(f"output/claim_provenance.json '{cid}' has unresolved bib_ref {br!r} not found in output/bibliography.json")
                    else:
                        valid_b.append(br)
        if p_e.get("output_refs") is not None:
            olist = _check_str_list(p_e["output_refs"])
            if olist is None:
                hard.append(f"output/claim_provenance.json '{cid}'.output_refs must be a list of non-empty strings")
            else:
                valid_o = [o for o in olist if _check_output_ref(o, app_root, out_root, cid, hard)]
        if not (valid_d or valid_b):
            hard.append(f"output/claim_provenance.json '{cid}' has no citable origin (must cite manifest-verified data_ref or bib_ref)")
        if eff_ct in ("calibration_fit", "directional_policy", "quantitative_policy") and not valid_o:
            warn.append(f"output/claim_provenance.json '{cid}' ({eff_ct}) omits output_refs linking to output/ artifacts")
        total_d += len(valid_d)
        total_b += len(valid_b)
        n_ok += int(len(hard) == before)

    metrics["claim_provenance_verified"] = f"{n_ok}/{len(claims)}"
    metrics["claim_provenance_data_refs"] = total_d
    metrics["claim_provenance_bib_refs"] = total_b


def check_data_and_contract(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any], *, sealed_preholdout: bool = False,
) -> None:
    contract_p = app_dir / "decision_contract.yaml"
    contract_doc: dict[str, Any] | None = None
    if contract_p.is_symlink():
        hard.append("decision_contract.yaml must not be a symlink")
    elif not contract_p.is_file():
        hard.append("missing decision_contract.yaml (concise Stage-1 signed scope contract)")
    else:
        try:
            doc = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                hard.append("decision_contract.yaml is not a YAML mapping")
            else:
                contract_doc = doc
                if (mk := [k for k in ("comparators", "train_holdout_split", "perspectives", "horizons") if not doc.get(k)]):
                    warn.append(f"decision_contract.yaml missing recommended keys: {mk}")
                metrics["contract_keys"] = sorted(doc.keys())
                hard.extend(_pivotal_targets_contract_issues(doc))
        except Exception as e:
            hard.append(f"decision_contract.yaml parse error: {e}")

    verified_files, url_files, _, man_err = _verify_manifest_files(app_dir, hard=hard)
    if man_err:
        if contract_doc is not None:
            hard.extend(_evidence_contract_issues(contract_doc, warn=warn))
        hard.append(man_err)
        return
    metrics["n_datasets_verified"], metrics["n_datasets_with_url"] = len(verified_files), len(url_files)
    if not verified_files:
        hard.append("0 primary datasets verified in data_collected/")
    elif not url_files:
        hard.append("manifest.json has 0 entries with a valid http(s) source_url/url")

    if contract_doc is not None:
        hard.extend(_evidence_contract_issues(contract_doc, verified_manifest_files=verified_files, manifest_url_files=url_files, warn=warn, sealed_preholdout=sealed_preholdout))
        if isinstance(ev_map := contract_doc.get("claim_evidence"), dict):
            metrics["claim_provenance_contract_typed"] = sum(1 for e in ev_map.values() if isinstance(e, dict) and str(e.get("claim_type") or "").strip().lower() in _VALID_CLAIM_TYPES)
            metrics["claim_provenance_contract_data_refs"] = sum(len(e.get("data_files") or []) for e in ev_map.values() if isinstance(e, dict) and isinstance(e.get("data_files"), list))

    data_root = (app_dir / "data_collected").resolve()
    raw_dumps = sorted(str(p.relative_to(data_root)) for p in data_root.rglob("*") if p.is_file() and not p.is_symlink() and _RAW_SEARCH_RE.match(p.name))
    if raw_dumps:
        metrics["raw_search_dumps"] = raw_dumps
        hard.append(f"raw literature search-result dump(s) found inside data_collected/: {', '.join(raw_dumps[:5])}")

    fx_outliers: list[str] = []
    for p in sorted(data_root.rglob("*.csv")):
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 20_000_000:
            continue
        try:
            with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                rdr = csv.DictReader(fh)
                cols = [c for c in (rdr.fieldnames or []) if c and _FX_COL_RE.search(c.strip())]
                if not cols:
                    continue
                vals: dict[str, list[float]] = {c: [] for c in cols}
                for row in rdr:
                    for c in cols:
                        if (fv := _to_float(row.get(c))) is not None and math.isfinite(fv) and fv > 0.0:
                            vals[c].append(fv)
                for c, vs in vals.items():
                    if len(vs) >= 4 and (med := statistics.median(vs)) > 1e-12 and (mx := max(vs)) / med > 100.0:
                        fx_outliers.append(f"{p.name}:{c} (max/med={mx / med:.1f}x)")
        except OSError:
            continue
    if fx_outliers:
        metrics["input_conversion_dispersion_flags"] = fx_outliers[:5]
        warn.append(f"extreme (>100x) conversion/FX factor dispersion in data_collected/: {', '.join(fx_outliers[:4])}")


_VALID_STUDY_PHASES = frozenset({"standard", "phase1_blinded_falsification", "phase2_unblinded_recalibration"})
_DC_COMP_KEYS = ("policy_levers", "levers", "interventions", "comparators", "strategies", "scenarios", "arms")
_DC_ID_FIELDS = ("id", "lever_id", "arm_id", "strategy_id", "scenario_id", "comparator_id", "code", "key", "name", "label", "title")
_DC_PROSE_FIELDS = frozenset({"description", "notes", "note", "rationale", "justification", "details", "summary", "comment", "comments"})


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys rather than silently overwriting them."""


def _construct_unique_mapping(loader: _UniqueKeySafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            dup = key in mapping
        except TypeError:
            raise ValueError(f"unhashable YAML mapping key {key!r}")
        if dup:
            raise ValueError(f"duplicate YAML key {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _load_yaml_strict_unique(text: str) -> Any:
    return yaml.load(text, Loader=_UniqueKeySafeLoader)


def _has_cycle(obj: Any, _seen: set[int] | None = None) -> bool:
    if not isinstance(obj, (dict, list, tuple)):
        return False
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return True
    seen.add(oid)
    try:
        if isinstance(obj, dict):
            return any(_has_cycle(k, seen) or _has_cycle(v, seen) for k, v in obj.items())
        return any(_has_cycle(v, seen) for v in obj)
    finally:
        seen.discard(oid)


def _strict_nonempty_str(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _strict_finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except (OverflowError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _normalize_lever_id(lid: str) -> str:
    return re.sub(r"[^\w]+", "_", lid.casefold()).strip("_")


def _canonical_typed_obj(obj: Any, _seen: set[int] | None = None) -> Any:
    """Encode Python values with explicit type tags so `True != 1` and `1 != 1.0` in lock comparisons."""
    if obj is None:
        return ["null", None]
    if isinstance(obj, bool):
        return ["bool", obj]
    if isinstance(obj, int):
        return ["int", str(obj)]
    if isinstance(obj, float):
        return ["float", repr(obj)]
    if isinstance(obj, str):
        return ["str", obj]
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        raise ValueError("cyclic structure in intervention_contract.yaml")
    seen.add(oid)
    try:
        if isinstance(obj, list):
            return ["list", [_canonical_typed_obj(v, seen) for v in obj]]
        if isinstance(obj, dict):
            items = [(_canonical_typed_obj(k, seen), _canonical_typed_obj(v, seen)) for k, v in obj.items()]
            items.sort(key=lambda kv: json.dumps(kv[0], sort_keys=True, ensure_ascii=False))
            return ["dict", items]
        return ["other", type(obj).__name__, str(obj)]
    finally:
        seen.discard(oid)


def _canonical_ic_digest(doc: Any) -> str:
    payload = json.dumps(_canonical_typed_obj(doc), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_dc_comparator_tokens(dc_doc: dict[str, Any]) -> list[str]:
    """Extract structured comparator/lever identifiers and labels from decision_contract.yaml (no wrapper keys or prose)."""
    out: list[str] = []
    seen: set[int] = set()

    def _walk(node: Any, *, depth: int = 0) -> None:
        if depth > 6 or node is None:
            return
        if isinstance(node, str):
            if node.strip():
                out.append(node.strip())
            return
        if not isinstance(node, (dict, list)):
            return
        oid = id(node)
        if oid in seen:
            return
        seen.add(oid)
        try:
            if isinstance(node, list):
                for item in node:
                    _walk(item, depth=depth + 1)
            else:
                has_id_field = False
                for fk in _DC_ID_FIELDS:
                    val = node.get(fk)
                    if isinstance(val, str) and val.strip():
                        out.append(val.strip())
                        has_id_field = True
                for k, v in node.items():
                    ks = k.strip() if isinstance(k, str) else ""
                    kl = ks.casefold()
                    if kl in _DC_PROSE_FIELDS:
                        continue
                    if isinstance(v, (dict, list)):
                        if ks and kl not in _DC_ID_FIELDS and kl not in _DC_COMP_KEYS:
                            out.append(ks)
                        _walk(v, depth=depth + 1)
                    elif not has_id_field and ks and kl not in _DC_ID_FIELDS:
                        out.append(ks)
        finally:
            seen.discard(oid)

    for top_k in _DC_COMP_KEYS:
        if top_k in dc_doc:
            _walk(dc_doc[top_k], depth=0)
    return out


def _lever_id_matches_candidates(lid: str, candidates: list[str]) -> bool:
    """Match a lever_id against structured comparator identifiers without matching L1 inside L10 or L1_variant."""
    parts = [p for p in re.split(r"[\s_\-]+", lid.casefold()) if p]
    if not parts:
        return False
    inner = r"[\s_\-]+".join(re.escape(p) for p in parts)
    pat = re.compile(r"(?<![\w\-])" + inner + r"(?![\w\-])")
    for cand in candidates:
        if pat.search(cand.casefold()):
            return True
    return False


def _normalize_ic_interventions(raw: Any) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Normalize `interventions` list or dict in `intervention_contract.yaml`."""
    errs: list[str] = []
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                errs.append(f"intervention_contract.yaml interventions[{idx}] must be a mapping")
                continue
            raw_id = item.get("lever_id") if "lever_id" in item else item.get("id")
            lid = _strict_nonempty_str(raw_id)
            if lid is None:
                errs.append(f"intervention_contract.yaml interventions[{idx}] missing non-empty string 'lever_id'")
                continue
            out.append((lid, item))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            lid = _strict_nonempty_str(k)
            if lid is None or not isinstance(v, dict):
                errs.append(f"intervention_contract.yaml interventions[{k!r}] must map string lever_id to a mapping")
                continue
            out.append((lid, v))
    else:
        errs.append("intervention_contract.yaml requires non-empty 'interventions' list or mapping")
    return out, errs


def validate_intervention_contract_doc(doc: Any) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate optional shared `intervention_contract.yaml` document. Returns `(hard_errors, warnings, summary)`."""
    hard: list[str] = []
    warn: list[str] = []
    summary: dict[str, Any] = {}
    if not isinstance(doc, dict) or not doc:
        return ["INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml must be a non-empty YAML mapping"], warn, summary
    if _has_cycle(doc):
        return ["INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml contains cyclic YAML aliases"], warn, summary
    try:
        j_errs = _validate_json_safe_tree(doc)
    except Exception as exc:
        return [f"INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml validation error: {exc}"], warn, summary
    if j_errs:
        hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml not JSON-serializable: {'; '.join(j_errs[:3])}")
    try:
        json.dumps(doc, allow_nan=False, ensure_ascii=False)
    except Exception as exc:
        hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml JSON encoding error: {exc}")

    raw_phase = doc.get("study_phase")
    if raw_phase is None:
        study_phase = "standard"
    else:
        sp = _strict_nonempty_str(raw_phase)
        study_phase = sp.lower() if sp is not None else ""
        if study_phase not in _VALID_STUDY_PHASES:
            hard.append(
                f"INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml study_phase={raw_phase!r} "
                f"must be one of {sorted(_VALID_STUDY_PHASES)}"
            )
    summary["study_phase"] = study_phase if study_phase in _VALID_STUDY_PHASES else "invalid"

    if "contract_id" in doc and doc["contract_id"] is not None:
        cid = _strict_nonempty_str(doc["contract_id"])
        if cid is None:
            hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml 'contract_id' must be a non-empty string")
        else:
            summary["contract_id"] = cid

    if "strict_contract_alignment" in doc and doc["strict_contract_alignment"] is not None:
        if not isinstance(doc["strict_contract_alignment"], bool):
            hard.append(
                f"INTERVENTION_CONTRACT_INVALID: strict_contract_alignment must be a boolean (got {doc['strict_contract_alignment']!r})"
            )
            summary["strict_contract_alignment"] = False
        else:
            summary["strict_contract_alignment"] = doc["strict_contract_alignment"]
    else:
        summary["strict_contract_alignment"] = False

    handoff_raw = doc.get("phase2_recalibration_handoff")
    if study_phase == "phase2_unblinded_recalibration":
        if not isinstance(handoff_raw, dict):
            hard.append(
                "INTERVENTION_CONTRACT_INVALID: study_phase='phase2_unblinded_recalibration' requires a "
                "'phase2_recalibration_handoff' mapping linking to the Phase-1 blinded falsification study"
            )
        else:
            parent_id = _strict_nonempty_str(handoff_raw.get("parent_phase1_study_id"))
            if parent_id is None:
                hard.append(
                    "INTERVENTION_CONTRACT_INVALID: phase2_recalibration_handoff requires non-empty string 'parent_phase1_study_id'"
                )
            if "falsification_summary" in handoff_raw and handoff_raw["falsification_summary"] is not None:
                if _strict_nonempty_str(handoff_raw["falsification_summary"]) is None:
                    hard.append(
                        "INTERVENTION_CONTRACT_INVALID: phase2_recalibration_handoff.falsification_summary must be a non-empty string"
                    )
            anchors = _check_str_list(handoff_raw.get("unblinded_anchors"))
            if not anchors:
                hard.append(
                    "INTERVENTION_CONTRACT_INVALID: phase2_recalibration_handoff requires non-empty string list 'unblinded_anchors'"
                )
            else:
                summary["unblinded_anchors"] = [str(a).strip() for a in handoff_raw["unblinded_anchors"]]
    elif handoff_raw is not None:
        hard.append(
            f"INTERVENTION_CONTRACT_INVALID: phase2_recalibration_handoff is only valid when "
            f"study_phase='phase2_unblinded_recalibration' (got study_phase={study_phase!r})"
        )

    econ = doc.get("economic_basis")
    if econ is not None:
        if not isinstance(econ, dict):
            hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml 'economic_basis' must be a mapping")
        else:
            if "horizon_years" in econ and econ["horizon_years"] is not None:
                hy = _strict_finite_num(econ["horizon_years"])
                if hy is None or hy <= 0.0:
                    hard.append(f"INTERVENTION_CONTRACT_INVALID: economic_basis.horizon_years must be a finite number > 0 (got {econ['horizon_years']!r})")
            if "discount_rates" in econ and econ["discount_rates"] is not None:
                drs = econ["discount_rates"]
                if not isinstance(drs, list) or not drs or any((fv := _strict_finite_num(x)) is None or not (0.0 <= fv <= 0.25) for x in drs):
                    hard.append("INTERVENTION_CONTRACT_INVALID: economic_basis.discount_rates must be a non-empty list of numbers in [0, 0.25]")
            if "perspectives" in econ and econ["perspectives"] is not None and not _check_str_list(econ["perspectives"]):
                hard.append("INTERVENTION_CONTRACT_INVALID: economic_basis.perspectives must be a non-empty list of strings")
            if "currency" in econ and econ["currency"] is not None and _strict_nonempty_str(econ["currency"]) is None:
                hard.append("INTERVENTION_CONTRACT_INVALID: economic_basis.currency must be a non-empty string")
            if "price_year" in econ and econ["price_year"] is not None:
                py_v = econ["price_year"]
                if isinstance(py_v, bool) or not isinstance(py_v, int) or not (1950 <= py_v <= 2100):
                    hard.append(f"INTERVENTION_CONTRACT_INVALID: economic_basis.price_year must be an integer in [1950, 2100] (got {py_v!r})")

    items, i_errs = _normalize_ic_interventions(doc.get("interventions"))
    for e in i_errs:
        hard.append(f"INTERVENTION_CONTRACT_INVALID: {e}")
    if not items and not i_errs:
        hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml 'interventions' must define at least 1 lever")

    seen_ids: dict[str, str] = {}
    lever_ids: list[str] = []
    for lid, entry in items:
        lk = _normalize_lever_id(lid)
        if not lk or not re.search(r"[^\W_]", lk):
            hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention lever_id {lid!r} must contain at least one alphanumeric character")
            continue
        if lk in seen_ids:
            hard.append(f"INTERVENTION_CONTRACT_INVALID: duplicate intervention lever_id {lid!r} in intervention_contract.yaml")
            continue
        seen_ids[lk] = lid
        lever_ids.append(lid)
        if _strict_nonempty_str(entry.get("target_eligibility_denominator")) is None:
            hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention '{lid}' missing non-empty string 'target_eligibility_denominator'")
        if _strict_nonempty_str(entry.get("unit_cost_basis")) is None:
            hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention '{lid}' missing non-empty string 'unit_cost_basis'")
        for num_k, allow_zero, max_v in (
            ("unit_cost", True, None),
            ("delivery_duration_years", False, None),
            ("persons_per_billed_unit", False, None),
            ("coverage_target", True, 1.0),
            ("specificity", True, 1.0),
            ("test_specificity", True, 1.0),
        ):
            if num_k in entry and entry[num_k] is not None:
                fv = _strict_finite_num(entry[num_k])
                bad = fv is None or (fv < 0.0 if allow_zero else fv <= 0.0) or (max_v is not None and fv > max_v)
                if bad:
                    hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention '{lid}' has invalid numeric {num_k}={entry[num_k]!r}")

    active_lever_ids = list(lever_ids)
    if "study_active_levers" in doc and doc["study_active_levers"] is not None:
        raw_act = doc["study_active_levers"]
        if not _check_str_list(raw_act):
            hard.append("INTERVENTION_CONTRACT_INVALID: 'study_active_levers' must be a non-empty list of lever_id strings")
        else:
            resolved_act: list[str] = []
            seen_act: set[str] = set()
            for a_raw in raw_act:
                a_s = str(a_raw).strip()
                ak = _normalize_lever_id(a_s)
                if ak not in seen_ids:
                    hard.append(f"INTERVENTION_CONTRACT_INVALID: study_active_levers entry {a_s!r} not declared in 'interventions'")
                elif ak not in seen_act:
                    seen_act.add(ak)
                    resolved_act.append(seen_ids[ak])
            if resolved_act:
                active_lever_ids = resolved_act

    summary["lever_ids"] = lever_ids
    summary["active_lever_ids"] = active_lever_ids
    summary["n_interventions"] = len(lever_ids)
    summary["n_active_interventions"] = len(active_lever_ids)
    if len(active_lever_ids) > 4:
        warn.append(
            f"intervention_contract.yaml declares {len(active_lever_ids)} active interventions (>4 recommended cap per coupled engine); "
            "consider splitting into modular <=3-4 lever studies sharing this contract (or declare study_active_levers)"
        )
    return hard, warn, summary


def check_intervention_contract(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    locked_intervention_contract_path: str | Path | None = None,
    locked_intervention_contract_absent: bool = False,
) -> None:
    """Validate optional `intervention_contract.yaml` when present and verify lock immutability & alignment."""
    ws_p = app_dir / "intervention_contract.yaml"
    locked_p = Path(locked_intervention_contract_path) if locked_intervention_contract_path is not None else None
    lock_expected = locked_p is not None
    if locked_intervention_contract_absent and not lock_expected:
        if ws_p.exists() or ws_p.is_symlink():
            hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml appeared after host intake lock when no contract was supplied")
        return
    if not ws_p.exists() and not ws_p.is_symlink() and not lock_expected:
        return

    if ws_p.is_symlink():
        hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml must not be a symlink")
        return
    if not ws_p.is_file():
        hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml was removed after host contract lock")
        return

    try:
        ws_doc = _load_yaml_strict_unique(ws_p.read_text(encoding="utf-8"))
    except Exception as exc:
        hard.append(f"INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml parse error: {exc}")
        return

    ic_hard, ic_warn, summary = validate_intervention_contract_doc(ws_doc)
    hard.extend(ic_hard)
    warn.extend(ic_warn)
    metrics["intervention_contract"] = summary

    auth_doc = ws_doc
    if lock_expected and locked_p is not None:
        if locked_p.is_symlink() or not locked_p.is_file():
            hard.append("INTERVENTION_CONTRACT_INVALID: host locked intervention contract is missing or symlinked")
        else:
            try:
                locked_doc = _load_yaml_strict_unique(locked_p.read_text(encoding="utf-8"))
                locked_hard, _, _ = validate_intervention_contract_doc(locked_doc)
                if locked_hard:
                    hard.append("INTERVENTION_CONTRACT_INVALID: host locked intervention contract failed schema validation")
                else:
                    auth_doc = locked_doc
                    if _canonical_ic_digest(ws_doc) != _canonical_ic_digest(locked_doc):
                        hard.append("INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml was altered after host intake lock")
            except Exception as exc:
                hard.append(f"INTERVENTION_CONTRACT_INVALID: host locked intervention contract unreadable or corrupt: {exc}")

    # Cross-check declared active lever_ids & phase alignment against decision_contract.yaml if present
    dc_doc = _safe_read_yaml(app_dir / "decision_contract.yaml")
    active_levers = summary.get("active_lever_ids") or summary.get("lever_ids") or []
    if isinstance(dc_doc, dict):
        if summary.get("study_phase") == "phase1_blinded_falsification" and not isinstance(dc_doc.get("holdout_seal"), dict):
            warn.append("intervention_contract.yaml declares study_phase='phase1_blinded_falsification' but decision_contract.yaml has no 'holdout_seal' block")
        if active_levers:
            dc_cands = _extract_dc_comparator_tokens(dc_doc)
            missing = [lid for lid in active_levers if not _lever_id_matches_candidates(lid, dc_cands)]
            if missing:
                msg = (
                    f"INTERVENTION_CONTRACT_INVALID: intervention_contract.yaml lever(s) not reflected in "
                    f"decision_contract.yaml comparators/levers: {', '.join(missing[:6])}"
                )
                if isinstance(auth_doc, dict) and auth_doc.get("strict_contract_alignment") is True:
                    hard.append(msg)
                else:
                    warn.append(msg.removeprefix("INTERVENTION_CONTRACT_INVALID: "))
