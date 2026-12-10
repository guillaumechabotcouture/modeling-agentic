"""Intake contract, manifest integrity, pivotal targets, and end-to-end claim provenance verification."""
from __future__ import annotations

import csv
import json
import math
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
    _load_manifest_entries,
    _matches_seal_quarantine,
    _normalize_rel_data_path,
    _sha256,
    _to_float,
)

def _evidence_contract_issues(
    doc: dict[str, Any],
    *,
    verified_manifest_files: set[str] | None = None,
    manifest_url_files: set[str] | None = None,
    warn: list[str] | None = None,
    sealed_preholdout: bool = False,
) -> list[str]:
    """Check the source-to-claim contract and structured citable provenance while staying backwards-compatible."""
    if "claim_evidence" not in doc:
        return []
    evidence = doc["claim_evidence"]
    claims = doc.get("primary_claims")
    if not isinstance(claims, dict) or not claims or not isinstance(evidence, dict):
        return ["claim_evidence requires a mapping keyed by primary_claims IDs"]
    if set(evidence) != set(claims):
        return ["claim_evidence must cover exactly the primary_claims IDs"]
    issues: list[str] = []
    for claim, entry in evidence.items():
        if not isinstance(claim, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", claim):
            issues.append(f"invalid primary claim ID {claim!r}")
            continue
        missing = [field for field in _CLAIM_EVIDENCE_FIELDS if not isinstance(entry, dict)
                   or not isinstance(entry.get(field), str) or not entry[field].strip()]
        if missing:
            issues.append(f"claim_evidence.{claim} missing non-empty text fields {missing}")
            continue
        has_structured = any(k in entry for k in ("claim_type", "data_files", "bib_refs", "assumptions"))
        if not has_structured:
            if warn is not None:
                warn.append(
                    f"claim_evidence.{claim} omits structured provenance fields (claim_type, data_files, bib_refs)"
                )
            continue

        ctype = ""
        if "claim_type" in entry and entry["claim_type"] is not None:
            raw_ct = str(entry["claim_type"]).strip().lower() if isinstance(entry["claim_type"], str) else ""
            if raw_ct not in _VALID_CLAIM_TYPES:
                issues.append(
                    f"claim_evidence.{claim} has invalid claim_type {entry['claim_type']!r} "
                    f"(expected one of {sorted(_VALID_CLAIM_TYPES)})"
                )
            else:
                ctype = raw_ct

        valid_data_files: list[str] = []
        if "data_files" in entry and entry["data_files"] is not None:
            raw_dfs = entry["data_files"]
            if not isinstance(raw_dfs, list) or not all(isinstance(x, str) and x.strip() for x in raw_dfs):
                issues.append(f"claim_evidence.{claim}.data_files must be a list of non-empty relative filenames")
            else:
                for raw_f in raw_dfs:
                    norm = _normalize_rel_data_path(raw_f)
                    if not norm:
                        issues.append(
                            f"claim_evidence.{claim}.data_files contains invalid or escaping path {raw_f!r}"
                        )
                        continue
                    if verified_manifest_files is not None and norm not in verified_manifest_files:
                        if sealed_preholdout and _matches_seal_quarantine(norm, doc):
                            valid_data_files.append(norm)
                            continue
                        issues.append(
                            f"claim_evidence.{claim} references data_file '{raw_f}' not found in data_collected/manifest.json"
                        )
                        continue
                    valid_data_files.append(norm)
                    if manifest_url_files is not None and norm not in manifest_url_files and warn is not None:
                        warn.append(
                            f"claim_evidence.{claim} data_file '{norm}' has no http(s) source_url in data_collected/manifest.json"
                        )

        valid_bib_refs: list[str] = []
        if "bib_refs" in entry and entry["bib_refs"] is not None:
            raw_bibs = entry["bib_refs"]
            if not isinstance(raw_bibs, list) or not all(isinstance(x, str) and x.strip() for x in raw_bibs):
                issues.append(f"claim_evidence.{claim}.bib_refs must be a list of non-empty citation strings")
            else:
                valid_bib_refs = [x.strip() for x in raw_bibs]

        valid_assumptions: list[str] = []
        if "assumptions" in entry and entry["assumptions"] is not None:
            raw_ass = entry["assumptions"]
            if not isinstance(raw_ass, list) or not all(isinstance(x, str) and x.strip() for x in raw_ass):
                issues.append(f"claim_evidence.{claim}.assumptions must be a list of non-empty strings")
            else:
                valid_assumptions = [x.strip() for x in raw_ass]

        if not (valid_data_files or valid_bib_refs or valid_assumptions):
            issues.append(
                f"claim_evidence.{claim} declares no citable origin (provide data_files, bib_refs, or explicit assumptions)"
            )
        elif ctype == "empirical_forensic" and not (valid_data_files or valid_bib_refs):
            issues.append(
                f"claim_evidence.{claim} has claim_type='empirical_forensic' with no citable origin "
                f"(must cite at least one manifest-verified data_file or bib_ref)"
            )
    return issues


def _pivotal_targets_contract_issues(doc: dict[str, Any]) -> list[str]:
    """Validate optional decision_contract.yaml::pivotal_targets entries while staying backwards-compatible."""
    if "pivotal_targets" not in doc:
        return []
    targets = doc["pivotal_targets"]
    if not isinstance(targets, list) or not targets:
        return ["pivotal_targets must be a non-empty list of target mappings"]
    claims = doc.get("primary_claims") if isinstance(doc.get("primary_claims"), dict) else {}
    issues: list[str] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(targets):
        if not isinstance(entry, dict):
            issues.append(f"pivotal_targets[{idx}] must be a mapping")
            continue
        tid = entry.get("target_id")
        if not isinstance(tid, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", tid):
            issues.append(f"pivotal_targets[{idx}] missing valid snake_case target_id")
            continue
        if tid in seen_ids:
            issues.append(f"duplicate pivotal_targets target_id {tid!r}")
        seen_ids.add(tid)
        t_claims = entry.get("claims")
        if not isinstance(t_claims, list) or not t_claims or not all(isinstance(c, str) and c.strip() for c in t_claims):
            issues.append(f"pivotal_targets.{tid} requires a non-empty claims list")
        elif claims:
            unknown = [c for c in t_claims if c not in claims]
            if unknown:
                issues.append(f"pivotal_targets.{tid} references unknown primary_claims {unknown}")
        for field in ("stream", "why_pivotal"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                issues.append(f"pivotal_targets.{tid} missing non-empty {field!r}")
        obs = _to_float(entry.get("observed_anchor"))
        if obs is None or not math.isfinite(obs):
            issues.append(f"pivotal_targets.{tid} missing finite numeric observed_anchor")
        if not isinstance(entry.get("identifiable_from_data"), bool):
            issues.append(f"pivotal_targets.{tid} requires boolean identifiable_from_data")
        max_rel = _to_float(entry.get("max_rel_error"))
        max_abs = _to_float(entry.get("max_abs_error"))
        ci_req = entry.get("ci_must_cover") is True
        has_rel = max_rel is not None and math.isfinite(max_rel) and 0.0 < max_rel <= 5.0
        has_abs = max_abs is not None and math.isfinite(max_abs) and max_abs > 0.0
        if not (has_rel or has_abs or ci_req):
            issues.append(
                f"pivotal_targets.{tid} requires at least one quantitative criterion "
                f"(0 < max_rel_error <= 5.0, max_abs_error > 0, or ci_must_cover: true)"
            )
    return issues


def _normalize_pivotal_contract_spec(entries: Any) -> dict[str, dict[str, Any]]:
    """Extract canonical tamper-detection signature for declared pivotal_targets."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(entries, list):
        return out
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get("target_id"), str):
            continue
        out[e["target_id"]] = {
            "claims": sorted(str(c) for c in (e.get("claims") or []) if isinstance(c, str)),
            "observed_anchor": _to_float(e.get("observed_anchor")),
            "max_rel_error": _to_float(e.get("max_rel_error")),
            "max_abs_error": _to_float(e.get("max_abs_error")),
            "ci_must_cover": e.get("ci_must_cover") is True,
            "identifiable_from_data": bool(e.get("identifiable_from_data", True)),
        }
    return out


def check_pivotal_targets(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    stage: str = "full",
    locked_contract_path: str | Path | None = None,
) -> None:
    """Host-recomputed verification of decision-critical calibration targets declared in decision_contract.yaml."""
    contract_p = app_dir / "decision_contract.yaml"
    ws_doc: dict[str, Any] = {}
    if contract_p.is_file() and not contract_p.is_symlink():
        try:
            loaded = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ws_doc = loaded
        except Exception:
            ws_doc = {}

    doc = ws_doc
    if locked_contract_path is not None:
        lp = Path(locked_contract_path)
        if lp.is_file() and not lp.is_symlink():
            try:
                locked_doc = yaml.safe_load(lp.read_text(encoding="utf-8"))
                if isinstance(locked_doc, dict) and isinstance(locked_doc.get("pivotal_targets"), list) and locked_doc["pivotal_targets"]:
                    doc = locked_doc
                    locked_sig = _normalize_pivotal_contract_spec(locked_doc["pivotal_targets"])
                    ws_sig = _normalize_pivotal_contract_spec(ws_doc.get("pivotal_targets"))
                    if ws_sig != locked_sig:
                        hard.append(
                            "decision_contract.yaml pivotal_targets altered or removed after Stage 1 intake lock "
                            "(host verifies against locked intake targets; do not widen tolerances or delete targets)"
                        )
            except Exception:
                pass

    if not isinstance(doc, dict) or not isinstance(doc.get("pivotal_targets"), list) or not doc["pivotal_targets"]:
        return

    def _fail_all_declared(reason: str) -> None:
        fallback_results: list[dict[str, Any]] = []
        for entry in doc["pivotal_targets"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("target_id"), str):
                continue
            fallback_results.append({
                "target_id": entry["target_id"],
                "claims": [str(c) for c in (entry.get("claims") or []) if isinstance(c, str) and c.strip()],
                "identifiable_from_data": bool(entry.get("identifiable_from_data", True)),
                "observed_anchor": _to_float(entry.get("observed_anchor")),
                "modeled_point": None,
                "passed": False,
                "reasons": [reason],
                "why_pivotal": str(entry.get("why_pivotal") or "").strip(),
            })
        if fallback_results:
            metrics["pivotal_target_results"] = fallback_results

    checks_p = app_dir / "output" / "pivotal_target_checks.json"
    if not checks_p.is_file() or checks_p.is_symlink():
        _fail_all_declared("missing output/pivotal_target_checks.json")
        hard.append(
            "pivotal_targets declared in decision_contract.yaml but missing output/pivotal_target_checks.json "
            "(must be emitted directly by model calibration)"
        )
        return
    try:
        raw_chk = json.loads(checks_p.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail_all_declared(f"invalid JSON: {exc}")
        hard.append(f"output/pivotal_target_checks.json invalid JSON: {exc}")
        return

    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(raw_chk, dict):
        if isinstance(raw_chk.get("targets"), list):
            for item in raw_chk["targets"]:
                if isinstance(item, dict) and isinstance(item.get("target_id"), str):
                    by_id[item["target_id"]] = item
        elif isinstance(raw_chk.get("targets"), dict):
            for k, v in raw_chk["targets"].items():
                if isinstance(v, dict):
                    by_id[str(k)] = v
        else:
            for k, v in raw_chk.items():
                if isinstance(v, dict):
                    by_id[str(k)] = v
    elif isinstance(raw_chk, list):
        for item in raw_chk:
            if isinstance(item, dict) and isinstance(item.get("target_id"), str):
                by_id[item["target_id"]] = item

    results: list[dict[str, Any]] = []
    unidentifiable: list[str] = []
    for entry in doc["pivotal_targets"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("target_id"), str):
            continue
        tid = entry["target_id"]
        t_claims = [str(c) for c in (entry.get("claims") or []) if isinstance(c, str) and c.strip()]
        obs = _to_float(entry.get("observed_anchor"))
        ident = bool(entry.get("identifiable_from_data", True))
        why = str(entry.get("why_pivotal") or "").strip()
        if not ident:
            unidentifiable.append(tid)
        row = by_id.get(tid)
        if row is None:
            results.append({
                "target_id": tid, "claims": t_claims, "identifiable_from_data": ident,
                "observed_anchor": obs, "modeled_point": None, "passed": False, "why_pivotal": why,
            })
            if ident:
                hard.append(f"pivotal target '{tid}' missing from output/pivotal_target_checks.json (claims={t_claims})")
            else:
                warn.append(f"unidentifiable pivotal target '{tid}' not listed in output/pivotal_target_checks.json")
            continue

        mod = _to_float(row.get("modeled_point") if row.get("modeled_point") is not None else row.get("modeled"))
        ci_lo = _to_float(row.get("ci_low"))
        ci_hi = _to_float(row.get("ci_high"))
        rep_obs = _to_float(row.get("observed_anchor") if row.get("observed_anchor") is not None else row.get("observed"))
        if obs is not None and rep_obs is not None and math.isfinite(obs) and math.isfinite(rep_obs):
            if abs(rep_obs - obs) > max(1e-6, 0.01 * abs(obs)):
                hard.append(
                    f"pivotal target '{tid}' altered observed_anchor in pivotal_target_checks.json "
                    f"({rep_obs} vs locked contract {obs})"
                )
        if mod is None or not math.isfinite(mod) or obs is None or not math.isfinite(obs):
            results.append({
                "target_id": tid, "claims": t_claims, "identifiable_from_data": ident,
                "observed_anchor": obs, "modeled_point": mod, "passed": False, "why_pivotal": why,
            })
            if ident:
                hard.append(
                    f"pivotal target '{tid}' has missing or non-finite modeled_point ({mod!r}) in output/pivotal_target_checks.json"
                )
            continue
        if ci_lo is not None and ci_hi is not None and (not math.isfinite(ci_lo) or not math.isfinite(ci_hi) or ci_lo > mod + 1e-9 or mod > ci_hi + 1e-9):
            hard.append(f"pivotal target '{tid}' has invalid CI ordering ({ci_lo} <= {mod} <= {ci_hi})")

        abs_err = abs(mod - obs)
        rel_err = abs_err / max(abs(obs), 1e-12) if abs(obs) > 1e-12 else (0.0 if abs_err <= 1e-12 else float("inf"))
        ci_covers = (ci_lo is not None and ci_hi is not None and ci_lo <= obs <= ci_hi)

        checks_ok = True
        reasons: list[str] = []
        max_rel = _to_float(entry.get("max_rel_error"))
        max_abs = _to_float(entry.get("max_abs_error"))
        ci_req = entry.get("ci_must_cover") is True
        if max_rel is not None and math.isfinite(max_rel) and max_rel > 0:
            if rel_err > max_rel:
                checks_ok = False
                reasons.append(f"rel_error={100.0*rel_err:.1f}% > {100.0*max_rel:.1f}%")
        if max_abs is not None and math.isfinite(max_abs) and max_abs > 0:
            if abs_err > max_abs:
                checks_ok = False
                reasons.append(f"abs_error={abs_err:.4g} > {max_abs:.4g}")
        if ci_req and not ci_covers:
            checks_ok = False
            reasons.append(f"observed={obs} outside CI [{ci_lo}, {ci_hi}]")

        results.append({
            "target_id": tid,
            "claims": t_claims,
            "identifiable_from_data": ident,
            "observed_anchor": obs,
            "modeled_point": mod,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "abs_error": round(abs_err, 6) if math.isfinite(abs_err) else None,
            "rel_error": round(rel_err, 4) if math.isfinite(rel_err) else None,
            "ci_covers": ci_covers,
            "passed": checks_ok,
            "reasons": reasons,
            "why_pivotal": why,
        })
        if ident and not checks_ok:
            hard.append(
                f"pivotal target '{tid}' missed (claims={t_claims}): modeled={mod:.4g} vs observed={obs:.4g} "
                f"({'; '.join(reasons)})"
            )

    metrics["pivotal_target_results"] = results
    if unidentifiable:
        metrics["pivotal_unidentifiable_targets"] = unidentifiable
        if stage == "full":
            sens_txt = ""
            for sp in (app_dir / "output" / "sensitivity.json", app_dir / "output" / "scenarios.csv"):
                if sp.is_file() and not sp.is_symlink():
                    try:
                        sens_txt += "\n" + sp.read_text(encoding="utf-8", errors="replace").lower()
                    except OSError:
                        pass
            for tid in unidentifiable:
                tokens = [t for t in tid.lower().split("_") if len(t) >= 3]
                if not sens_txt or (tid.lower() not in sens_txt and not (tokens and all(tok in sens_txt for tok in tokens[:2]))):
                    warn.append(
                        f"unidentifiable pivotal target '{tid}' does not appear to be swept in sensitivity.json/scenarios.csv"
                    )


def _build_bib_index(bib_p: Path, extra_urls: set[str] | None = None) -> dict[str, Any]:
    """Build deterministic lookup index from output/bibliography.json (+ verified manifest URLs)."""
    idx: dict[str, Any] = {
        "dois": set(),
        "pmids": set(),
        "pmcids": set(),
        "urls": set(extra_urls or set()),
        "ids": set(),
        "titles": [],
        "papers": [],
    }
    if not bib_p.is_file() or bib_p.is_symlink():
        return idx
    try:
        bib_raw = bib_p.read_text(encoding="utf-8")
        bib_doc = json.loads(bib_raw)
    except Exception:
        return idx
    papers = bib_doc.get("papers") if isinstance(bib_doc, dict) else None
    if not isinstance(papers, list):
        return idx
    for p in papers:
        if not isinstance(p, dict):
            continue
        blob = json.dumps(p, ensure_ascii=False)
        for d in DOI_RE.findall(blob):
            idx["dois"].add(d.rstrip(".,);:]").lower())
        for pm in PMID_RE.findall(blob):
            idx["pmids"].add(pm)
        if p.get("pmid") is not None:
            pm_s = re.sub(r"\D+", "", str(p.get("pmid")))
            if len(pm_s) >= 6:
                idx["pmids"].add(pm_s)
        for pmc in _PMCID_RE.findall(blob):
            idx["pmcids"].add(pmc.upper())
        for uk in ("url", "source_url", "doi_url", "link"):
            u = str(p.get(uk) or "").strip()
            if u.startswith(("http://", "https://")):
                idx["urls"].add(u.rstrip("/").lower())
        for ik in ("id", "paper_id", "bib_id", "key", "citation_key"):
            iv = str(p.get(ik) or "").strip().lower()
            if iv:
                idx["ids"].add(iv)
        title = str(p.get("title") or "").strip().lower()
        if title:
            idx["titles"].append(title)
        authors_raw = p.get("authors") or p.get("author") or ""
        if isinstance(authors_raw, list):
            authors_txt = " ".join(str(a) for a in authors_raw)
        else:
            authors_txt = str(authors_raw)
        year_s = str(p.get("year") or "").strip()
        if not re.fullmatch(r"(?:19|20)\d{2}", year_s):
            ym = re.search(r"\b((?:19|20)\d{2})\b", blob)
            year_s = ym.group(1) if ym else ""
        idx["papers"].append({
            "authors": f"{authors_txt} {p.get('id') or ''} {p.get('citation') or ''}".lower(),
            "text": f"{authors_txt} {title} {p.get('citation') or ''} {p.get('id') or ''}".lower(),
            "year": year_s,
        })
    return idx


def _bib_ref_resolves(ref: str, bib_index: dict[str, Any]) -> bool:
    """True iff a citable literature reference resolves cleanly against bibliography.json / manifest URLs."""
    s = str(ref or "").strip()
    if not s:
        return False
    dois = [d.rstrip(".,);:]").lower() for d in DOI_RE.findall(s)]
    if dois:
        return any(d in bib_index["dois"] for d in dois)
    pmids = PMID_RE.findall(s)
    if pmids:
        return any(pm in bib_index["pmids"] for pm in pmids)
    pmcids = [m.upper() for m in _PMCID_RE.findall(s)]
    if pmcids:
        return any(pmc in bib_index["pmcids"] for pmc in pmcids)
    low = s.lower()
    if low.startswith(("http://", "https://")):
        return low.rstrip("/") in bib_index["urls"]
    if low in bib_index["ids"]:
        return True
    if len(low) >= 12 and any(low in t or t in low for t in bib_index["titles"] if len(t) >= 12):
        return True
    ym = re.search(r"\b((?:19|20)\d{2})\b", s)
    if ym:
        yr = ym.group(1)
        tokens = [
            tok for tok in re.findall(r"[a-zA-Z]{3,}", low)
            if tok not in {"and", "et", "al", "the", "for", "from", "with", "study", "report", "table", "fig", "ref", "paper"}
        ]
        if tokens:
            for paper in bib_index["papers"]:
                if paper["year"] != yr:
                    continue
                if re.search(rf"\b{re.escape(tokens[0])}\b", paper["authors"]):
                    return True
                if len(tokens) >= 2 and sum(
                    1 for tok in tokens if re.search(rf"\b{re.escape(tok)}\b", paper["text"])
                ) >= 2:
                    return True
    return False


def _extract_contract_claim_types(doc: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    ev = doc.get("claim_evidence")
    if not isinstance(ev, dict):
        return out
    for cid, entry in ev.items():
        if isinstance(cid, str) and isinstance(entry, dict) and isinstance(entry.get("claim_type"), str):
            ct = entry["claim_type"].strip().lower()
            if ct:
                out[cid] = ct
    return out


def check_claim_provenance(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    locked_contract_path: str | Path | None = None,
) -> None:
    """End-to-end deterministic verification of claim provenance against manifest.json, bibliography.json, and output/."""
    contract_p = app_dir / "decision_contract.yaml"
    ws_doc: dict[str, Any] = {}
    if contract_p.is_file() and not contract_p.is_symlink():
        try:
            loaded = yaml.safe_load(contract_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ws_doc = loaded
        except Exception:
            ws_doc = {}

    doc = ws_doc
    if locked_contract_path is not None:
        lp = Path(locked_contract_path)
        if lp.is_file() and not lp.is_symlink():
            try:
                locked_doc = yaml.safe_load(lp.read_text(encoding="utf-8"))
                if isinstance(locked_doc, dict) and isinstance(locked_doc.get("primary_claims"), dict):
                    locked_types = _extract_contract_claim_types(locked_doc)
                    ws_types = _extract_contract_claim_types(ws_doc)
                    if ws_types != locked_types:
                        hard.append(
                            "decision_contract.yaml claim_type altered or removed after Stage 1 intake lock "
                            "(host verifies claim types against locked intake contract)"
                        )
                    doc = locked_doc
            except Exception:
                pass

    claims = doc.get("primary_claims") if isinstance(doc, dict) else None
    if not isinstance(claims, dict) or not claims:
        return
    evidence = doc.get("claim_evidence") if isinstance(doc.get("claim_evidence"), dict) else {}
    has_structured_contract = any(
        isinstance(e, dict) and any(k in e for k in ("claim_type", "data_files", "bib_refs", "assumptions"))
        for e in evidence.values()
    )

    verified_manifest_files, _, verified_manifest_urls = _collect_verified_manifest_files(app_dir)
    bib_index = _build_bib_index(app_dir / "output" / "bibliography.json", extra_urls=verified_manifest_urls)

    # 1. Cross-check every contract claim_evidence.<id>.bib_refs against output/bibliography.json
    for cid in claims:
        entry = evidence.get(cid)
        if not isinstance(entry, dict):
            continue
        raw_bibs = entry.get("bib_refs")
        if isinstance(raw_bibs, list):
            for ref in raw_bibs:
                if isinstance(ref, str) and ref.strip() and not _bib_ref_resolves(ref, bib_index):
                    hard.append(
                        f"claim_evidence.{cid} has unresolved bib_ref {ref!r} not found in output/bibliography.json"
                    )

    # 2. Verify output/claim_provenance.json (required when contract uses structured provenance, advisory otherwise)
    prov_p = app_dir / "output" / "claim_provenance.json"
    if prov_p.is_symlink() or prov_p.parent.is_symlink():
        hard.append("output/claim_provenance.json must not be a symlink")
        return
    if not prov_p.is_file():
        if has_structured_contract:
            hard.append(
                "decision_contract.yaml declares structured claim_evidence but missing output/claim_provenance.json"
            )
        else:
            warn.append(
                "missing output/claim_provenance.json mapping primary_claims to citable data/literature/output origins"
            )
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

    app_root = app_dir.resolve()
    out_root = (app_dir / "output").resolve()
    n_verified_claims = 0
    total_data_refs = 0
    total_bib_refs = 0
    missing_cids = [cid for cid in claims if cid not in prov_claims]
    if missing_cids:
        hard.append(f"output/claim_provenance.json missing primary_claims: {missing_cids}")

    for cid in claims:
        p_entry = prov_claims.get(cid)
        if p_entry is None:
            continue
        if not isinstance(p_entry, dict):
            hard.append(f"output/claim_provenance.json entry for '{cid}' must be an object")
            continue
        c_issues_before = len(hard)
        ev_entry = evidence.get(cid) if isinstance(evidence.get(cid), dict) else {}
        locked_ct = str(ev_entry.get("claim_type") or "").strip().lower()
        got_ct = str(p_entry.get("claim_type") or "").strip().lower()
        if locked_ct and got_ct != locked_ct:
            hard.append(
                f"output/claim_provenance.json claim_type altered for '{cid}' (got {got_ct!r}, locked {locked_ct!r})"
            )
        elif got_ct and got_ct not in _VALID_CLAIM_TYPES:
            hard.append(f"output/claim_provenance.json has invalid claim_type {got_ct!r} for '{cid}'")
        eff_ct = locked_ct or got_ct

        raw_drefs = p_entry.get("data_refs") if "data_refs" in p_entry else p_entry.get("data_files")
        valid_drefs: list[str] = []
        if raw_drefs is not None:
            if not isinstance(raw_drefs, list) or not all(isinstance(x, str) and x.strip() for x in raw_drefs):
                hard.append(f"output/claim_provenance.json '{cid}'.data_refs must be a list of non-empty strings")
            else:
                for df in raw_drefs:
                    norm = _normalize_rel_data_path(df)
                    if not norm or norm not in verified_manifest_files:
                        hard.append(
                            f"output/claim_provenance.json '{cid}' references data_file '{df}' "
                            f"not found in data_collected/manifest.json"
                        )
                    else:
                        valid_drefs.append(norm)

        raw_brefs = p_entry.get("bib_refs")
        valid_brefs: list[str] = []
        if raw_brefs is not None:
            if not isinstance(raw_brefs, list) or not all(isinstance(x, str) and x.strip() for x in raw_brefs):
                hard.append(f"output/claim_provenance.json '{cid}'.bib_refs must be a list of non-empty strings")
            else:
                for br in raw_brefs:
                    if not _bib_ref_resolves(br, bib_index):
                        hard.append(
                            f"output/claim_provenance.json '{cid}' has unresolved bib_ref {br!r} "
                            f"not found in output/bibliography.json"
                        )
                    else:
                        valid_brefs.append(br.strip())

        raw_orefs = p_entry.get("output_refs")
        valid_orefs: list[str] = []
        if raw_orefs is not None:
            if not isinstance(raw_orefs, list) or not all(isinstance(x, str) and x.strip() for x in raw_orefs):
                hard.append(f"output/claim_provenance.json '{cid}'.output_refs must be a list of non-empty strings")
            else:
                for oref in raw_orefs:
                    s_oref = oref.strip()
                    if s_oref.lower().startswith(("http://", "https://")):
                        hard.append(
                            f"output/claim_provenance.json '{cid}' output_ref must be a local output/ path, not URL: {oref!r}"
                        )
                        continue
                    base_part = re.split(r"[:#]", s_oref, maxsplit=1)[0].strip()
                    op = Path(base_part)
                    if not base_part or op.is_absolute() or ".." in op.parts:
                        hard.append(
                            f"output/claim_provenance.json '{cid}' has invalid output_ref path {oref!r}"
                        )
                        continue
                    cand = app_root / op
                    if not cand.exists() and not base_part.startswith("output/"):
                        cand = app_root / "output" / op
                    if cand.is_symlink():
                        hard.append(f"output/claim_provenance.json '{cid}' output_ref must not be a symlink: {oref!r}")
                        continue
                    try:
                        cand_res = cand.resolve()
                    except OSError:
                        hard.append(f"output/claim_provenance.json '{cid}' output_ref unresolvable: {oref!r}")
                        continue
                    if out_root not in cand_res.parents or not cand_res.is_file():
                        hard.append(
                            f"output/claim_provenance.json '{cid}' output_ref file missing under output/: {oref!r}"
                        )
                    else:
                        valid_orefs.append(s_oref)

        if not (valid_drefs or valid_brefs):
            hard.append(
                f"output/claim_provenance.json '{cid}' has no citable origin "
                f"(must cite at least one manifest-verified data_ref or bibliography.json bib_ref)"
            )
        if eff_ct in ("calibration_fit", "directional_policy", "quantitative_policy") and not valid_orefs:
            warn.append(
                f"output/claim_provenance.json '{cid}' ({eff_ct}) omits output_refs linking to output/ artifacts"
            )
        total_data_refs += len(valid_drefs)
        total_bib_refs += len(valid_brefs)
        if len(hard) == c_issues_before:
            n_verified_claims += 1

    metrics["claim_provenance_verified"] = f"{n_verified_claims}/{len(claims)}"
    metrics["claim_provenance_data_refs"] = total_data_refs
    metrics["claim_provenance_bib_refs"] = total_bib_refs


def check_data_and_contract(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    sealed_preholdout: bool = False,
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
                missing_k = [k for k in ("comparators", "train_holdout_split", "perspectives", "horizons") if not doc.get(k)]
                if missing_k:
                    warn.append(f"decision_contract.yaml missing recommended keys: {missing_k}")
                metrics["contract_keys"] = sorted(doc.keys())
                hard.extend(_pivotal_targets_contract_issues(doc))
        except Exception as e:
            hard.append(f"decision_contract.yaml parse error: {e}")

    data_dir = app_dir / "data_collected"
    entries, man_err = _load_manifest_entries(data_dir / "manifest.json")
    if man_err or not entries:
        if contract_doc is not None:
            hard.extend(_evidence_contract_issues(contract_doc, warn=warn))
        hard.append(man_err or "data_collected/manifest.json lists 0 primary datasets")
        return
    data_root = data_dir.resolve()
    verified = 0
    with_url = 0
    verified_manifest_files: set[str] = set()
    manifest_url_files: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            continue
        fn = item.get("filename") or item.get("path") or item.get("file")
        if not fn:
            continue
        fn_str = str(fn).strip()
        fn_p = Path(fn_str)
        if fn_p.is_absolute() or ".." in fn_p.parts:
            hard.append(f"manifest dataset path must be relative to data_collected/ without '..': {fn_str}")
            continue
        # Normalize optional leading 'data_collected/' prefix
        if fn_p.parts and fn_p.parts[0] == "data_collected":
            fn_p = Path(*fn_p.parts[1:])
        fp = data_root / fn_p
        if fp.is_symlink():
            hard.append(f"manifest dataset must not be a symlink: {fn_str}")
            continue
        try:
            fp_res = fp.resolve()
        except OSError:
            hard.append(f"manifest dataset unresolvable: {fn_str}")
            continue
        if fp_res != data_root and data_root not in fp_res.parents:
            hard.append(f"manifest dataset escapes data_collected/: {fn_str}")
            continue
        if not fp_res.is_file():
            hard.append(f"manifest dataset missing on disk: {fn_str}")
            continue
        if fp_res.stat().st_size == 0:
            hard.append(f"manifest dataset is empty (0 bytes): {fn_str}")
            continue
        exp_sha = str(item.get("sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
            hard.append(f"manifest entry missing valid 64-hex sha256 for {fn_str}")
            continue
        got_sha = _sha256(fp_res)
        if got_sha != exp_sha:
            hard.append(f"SHA-256 mismatch for {fn_str} (manifest={exp_sha[:12]}, disk={got_sha[:12]})")
            continue
        rel_posix = fp_res.relative_to(data_root).as_posix()
        verified_manifest_files.add(rel_posix)
        if str(item.get("source_url") or item.get("url") or "").strip().startswith(("http://", "https://")):
            with_url += 1
            manifest_url_files.add(rel_posix)
        verified += 1
    metrics["n_datasets_verified"] = verified
    metrics["n_datasets_with_url"] = with_url
    if verified == 0:
        hard.append("0 primary datasets verified in data_collected/")
    elif with_url == 0:
        hard.append("manifest.json has 0 entries with a valid http(s) source_url/url")

    if contract_doc is not None:
        hard.extend(
            _evidence_contract_issues(
                contract_doc,
                verified_manifest_files=verified_manifest_files,
                manifest_url_files=manifest_url_files,
                warn=warn,
                sealed_preholdout=sealed_preholdout,
            )
        )
        ev_map = contract_doc.get("claim_evidence")
        if isinstance(ev_map, dict):
            metrics["claim_provenance_contract_typed"] = sum(
                1 for e in ev_map.values() if isinstance(e, dict) and str(e.get("claim_type") or "").strip().lower() in _VALID_CLAIM_TYPES
            )
            metrics["claim_provenance_contract_data_refs"] = sum(
                len(e.get("data_files") or []) for e in ev_map.values() if isinstance(e, dict) and isinstance(e.get("data_files"), list)
            )

    # v3.5.1 Fix: Reject raw literature search-result dumps saved inside data_collected/
    # (uninspected multi-hit search caches belong in /tmp, never inside data_collected/).
    _raw_search_re = re.compile(
        r"^(?:epmc|europepmc|pubmed|scholar|crossref|openalex|s2)_search.*\.(?:json|xml|csv|txt)$", re.I
    )
    raw_search_dumps = sorted(
        str(p.relative_to(data_root))
        for p in data_root.rglob("*")
        if p.is_file() and not p.is_symlink() and _raw_search_re.match(p.name)
    )
    if raw_search_dumps:
        metrics["raw_search_dumps"] = raw_search_dumps
        hard.append(
            f"raw literature search-result dump(s) found inside data_collected/: {', '.join(raw_search_dumps[:5])}; "
            "remove raw search caches from data_collected/ (and manifest.json) so uninspected search hits cannot contaminate the study"
        )

    # v3.5.2 Advisory Input Audit: Flag >100x extreme dispersion in FX/PPP/conversion columns (e.g. hyperinflation rebasing)
    fx_outliers: list[str] = []
    for p in sorted(data_root.rglob("*.csv")):
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 20_000_000:
            continue
        try:
            with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                rdr = csv.DictReader(fh)
                if not rdr.fieldnames:
                    continue
                conv_cols = [
                    c for c in rdr.fieldnames
                    if c and re.search(r"(?:^|_)(?:fx|fcrf|ppp|exchange_?rate|conversion_?factor|price_?level)(?:$|_)", c.strip(), re.I)
                ]
                if not conv_cols:
                    continue
                vals_by_c: dict[str, list[float]] = {c: [] for c in conv_cols}
                for row in rdr:
                    for c in conv_cols:
                        fv = _to_float(row.get(c))
                        if fv is not None and math.isfinite(fv) and fv > 0.0:
                            vals_by_c[c].append(fv)
                for c, vs in vals_by_c.items():
                    if len(vs) >= 4:
                        med = statistics.median(vs)
                        mx = max(vs)
                        if med > 1e-12 and (mx / med) > 100.0:
                            fx_outliers.append(f"{p.name}:{c} (max/med={mx/med:.1f}x)")
        except OSError:
            continue
    if fx_outliers:
        metrics["input_conversion_dispersion_flags"] = fx_outliers[:5]
        warn.append(
            f"extreme (>100x) conversion/FX factor dispersion in data_collected/: {', '.join(fx_outliers[:4])}; "
            "verify winsorization or rebase handling before computing PPP/currency totals"
        )

