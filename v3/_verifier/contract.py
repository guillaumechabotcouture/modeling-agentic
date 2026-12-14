"""Intake contract, manifest integrity, pivotal targets, and end-to-end claim provenance verification."""
from __future__ import annotations

import csv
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
