"""Bidirectional observation <-> source provenance graph writer & holdout-safe loader (#544)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3._contract_utils import (
    HOLDOUT_PATH_RE as _HOLDOUT_PATH_RE,
    HOLDOUT_TEXT_RE as _HOLDOUT_TEXT_RE,
    SHA256_HEX_RE as _SHA256_HEX_RE,
    atomic_write_text as _atomic_write_text,
    confine_regular_file as _confine_file,
    is_allowed_preholdout_split as _is_allowed_preholdout_split,
    safe_http_url as _safe_http_url,
    sha256_file as _sha256_file,
    to_float_opt as _to_float_opt,
)

# ---------------------------------------------------------------------------
# Issue #544: Bidirectional observation <-> source provenance graph
# ---------------------------------------------------------------------------

def write_observation_provenance(
    out_path: str | Path,
    *,
    sources: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    observations: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> Path:
    """Atomically write `output/observation_provenance.json` carrying source/element/observation lineage."""
    src_map: dict[str, dict[str, Any]] = {}
    if isinstance(sources, Mapping):
        for k, v in sources.items():
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("source_id", str(k))
                src_map[str(k)] = rec
    else:
        for idx, v in enumerate(sources):
            if isinstance(v, Mapping):
                rec = dict(v)
                sid = str(rec.get("source_id") or f"src_{idx}")
                rec["source_id"] = sid
                src_map[sid] = rec

    obs_list: list[dict[str, Any]] = []
    if isinstance(observations, Mapping):
        for k, v in observations.items():
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("obs_id", str(k))
                obs_list.append(rec)
    else:
        for idx, v in enumerate(observations):
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("obs_id", f"obs_{idx}")
                obs_list.append(rec)

    payload = {"schema": 1, "sources": src_map, "observations": obs_list}
    write_fn = getattr(sys.modules.get("v3.lib.fit_contract"), "_atomic_write_text", _atomic_write_text)
    return write_fn(Path(out_path), json.dumps(payload, indent=2, allow_nan=False))


def _is_sealed_safe_source_file(filename: str, *, allow_holdout: bool) -> bool:
    if allow_holdout:
        return True
    fn = str(filename or "").strip().replace("\\", "/")
    if not fn:
        return True
    if _HOLDOUT_PATH_RE.search(fn):
        return False
    low = fn.lower()
    # Match calibration_dashboard._extract_data_inventory: while sealed, raw unsplit CSVs may contain holdout rows
    if low.endswith(".csv") and not low.endswith("_train.csv"):
        return False
    return True


def _redact_element_for_sealed(el: Mapping[str, Any], *, file_safe: bool, allow_holdout: bool) -> dict[str, Any] | None:
    if allow_holdout:
        return dict(el)
    sp = str(el.get("split") or "").strip()
    if sp and not _is_allowed_preholdout_split(sp):
        return None
    txt_check = " ".join(str(el.get(k) or "") for k in ("element_id", "label", "excerpt", "notes"))
    if _HOLDOUT_TEXT_RE.search(txt_check) or not file_safe:
        return None
    return dict(el)


def load_observation_provenance(
    app_dir: Path,
    *,
    allow_holdout: bool,
    fit_series: Mapping[str, Any] | None = None,
    diag_series: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load, digest-validate, and holdout-redact bidirectional observation<->source provenance (#544)."""
    out_dir = app_dir / "output"
    data_dir = app_dir / "data_collected"

    prov_p = _confine_file(out_dir, "observation_provenance.json")
    raw_doc: dict[str, Any] = {}
    present = False
    if prov_p is not None and prov_p.stat().st_size <= 16 * 1024 * 1024:
        try:
            loaded = json.loads(prov_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                raw_doc = loaded
                present = True
        except Exception:
            raw_doc = {}

    # Lazily hash ONLY confined files under data_collected/ actually referenced by provenance records
    _digest_cache: dict[str, str | None] = {}

    def _live_digest_for(rel_fn: str) -> str | None:
        if not rel_fn:
            return None
        if rel_fn in _digest_cache:
            return _digest_cache[rel_fn]
        fp = _confine_file(data_dir, rel_fn)
        if fp is None:
            _digest_cache[rel_fn] = None
            return None
        try:
            sha_fn = getattr(sys.modules.get("v3.lib.fit_contract"), "_sha256_file", _sha256_file)
            dg = sha_fn(fp)
        except OSError:
            dg = None
        _digest_cache[rel_fn] = dg
        return dg

    raw_sources = raw_doc.get("sources") if isinstance(raw_doc.get("sources"), (dict, list)) else {}
    src_iter: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_sources, dict):
        src_iter = [(str(k), v) for k, v in raw_sources.items() if isinstance(v, dict)]
    elif isinstance(raw_sources, list):
        src_iter = [(str(v.get("source_id") or f"src_{i}"), v) for i, v in enumerate(raw_sources) if isinstance(v, dict)]

    sources_by_id: dict[str, dict[str, Any]] = {}
    source_split_by_id: dict[str, str] = {}
    source_had_redacted_el: set[str] = set()
    redacted_source_ids: set[str] = set()
    redacted_element_keys: set[tuple[str, str]] = set()
    stale_source_ids: set[str] = set()
    redacted_sources = 0

    for sid, srec in src_iter:
        fn = str(srec.get("filename") or "").strip().replace("\\", "/")
        while fn.startswith("./"):
            fn = fn[2:]
        if fn.startswith("data_collected/"):
            fn = fn[len("data_collected/") :]
        role = str(srec.get("role") or "calibration").strip().lower()
        src_split = str(srec.get("split") or "").strip()
        src_txt = " ".join(str(srec.get(k) or "") for k in ("title", "label", "exclusion_reason", "notes"))
        file_safe = _is_sealed_safe_source_file(fn, allow_holdout=allow_holdout)
        if not allow_holdout and (
            _HOLDOUT_PATH_RE.search(sid)
            or _HOLDOUT_PATH_RE.search(fn)
            or _HOLDOUT_TEXT_RE.search(role)
            or _HOLDOUT_TEXT_RE.search(src_txt)
            or (src_split and not _is_allowed_preholdout_split(src_split))
            or not file_safe
        ):
            redacted_source_ids.add(sid)
            redacted_sources += 1
            continue

        decl_sha = str(srec.get("source_sha256") or srec.get("sha256") or "").strip().lower()
        actual_sha = _live_digest_for(fn) if fn else None
        if decl_sha and not _SHA256_HEX_RE.fullmatch(decl_sha):
            digest_status = "invalid_digest"
        elif fn and actual_sha is None:
            digest_status = "source_missing"
        elif decl_sha and actual_sha:
            digest_status = "valid" if actual_sha == decl_sha else "stale_digest"
        else:
            digest_status = "unverified_no_digest"
        if digest_status in ("stale_digest", "source_missing", "invalid_digest"):
            stale_source_ids.add(sid)

        media_type = str(srec.get("media_type") or srec.get("type") or "dataset").strip().lower()
        is_reconstructed = bool(
            srec.get("is_reconstructed")
            or media_type in ("histogram", "digitized_histogram", "digitized_figure")
            or "digitiz" in str(srec.get("extraction_method") or "").lower()
        )
        raw_els = srec.get("elements") if isinstance(srec.get("elements"), list) else []
        safe_els: list[dict[str, Any]] = []
        for el in raw_els:
            if not isinstance(el, dict):
                continue
            eid = str(el.get("element_id") or "").strip()
            cleaned_el = _redact_element_for_sealed(el, file_safe=file_safe, allow_holdout=allow_holdout)
            if cleaned_el is None:
                source_had_redacted_el.add(sid)
                if eid:
                    redacted_element_keys.add((sid, eid))
                continue
            # Always reset derived_observations so caller-supplied holdout links or null cannot leak/crash
            cleaned_el["derived_observations"] = []
            safe_els.append(cleaned_el)

        source_split_by_id[sid] = src_split
        sources_by_id[sid] = {
            "source_id": sid,
            "filename": fn,
            "title": str(srec.get("title") or srec.get("label") or fn or sid),
            "media_type": media_type,
            "source_url": _safe_http_url(srec.get("source_url") or srec.get("url"), max_len=500),
            "source_sha256": decl_sha,
            "actual_sha256": actual_sha,
            "source_version": str(srec.get("source_version") or ""),
            "digest_status": digest_status,
            "extraction_method": str(srec.get("extraction_method") or "unspecified"),
            "is_reconstructed": is_reconstructed,
            "reconstructed_label": (
                "Reconstructed from digitized source data (original chart not embedded)"
                if is_reconstructed
                else ""
            ),
            "units": str(srec.get("units") or ""),
            "denominator": str(srec.get("denominator") or ""),
            "role": role,
            "split": src_split,
            "exclusion_reason": str(srec.get("exclusion_reason") or ""),
            "locator": dict(srec["locator"]) if isinstance(srec.get("locator"), dict) else {},
            "histogram": dict(srec["histogram"]) if isinstance(srec.get("histogram"), dict) else None,
            "elements": safe_els,
            "derived_observations": [],
            "excluded_observations": [],
        }

    raw_obs = raw_doc.get("observations") if isinstance(raw_doc.get("observations"), (dict, list)) else []
    obs_iter: list[dict[str, Any]] = []
    if isinstance(raw_obs, dict):
        for k, v in raw_obs.items():
            if isinstance(v, dict):
                obs_iter.append({"obs_id": str(k), **v})
    elif isinstance(raw_obs, list):
        obs_iter = [v for v in raw_obs if isinstance(v, dict)]

    obs_by_id: dict[str, dict[str, Any]] = {}
    obs_by_fit_key: dict[str, dict[str, Any]] = {}
    redacted_obs = 0
    n_stale_obs = 0
    obs_redacted_el_keys: set[tuple[str, str]] = set()
    sources_with_redacted_obs: set[str] = set()

    for idx, orec in enumerate(obs_iter):
        oid = str(orec.get("obs_id") or f"obs_{idx}").strip()
        split = str(orec.get("split") or "").strip()
        metric = str(orec.get("metric") or "").strip()
        stratum = str(orec.get("stratum") or "all").strip()
        period = str(orec.get("period") or "").strip()
        role = str(orec.get("role") or "calibration").strip().lower()
        fit_key = str(orec.get("fit_key") or (f"{split}|{metric}|{stratum}|{period}" if metric and period else "")).strip()
        raw_refs = orec.get("source_refs") if isinstance(orec.get("source_refs"), list) else []

        def _mark_obs_redacted() -> None:
            nonlocal redacted_obs
            redacted_obs += 1
            for rr in raw_refs:
                if isinstance(rr, dict):
                    rs = str(rr.get("source_id") or "").strip()
                    re_id = str(rr.get("element_id") or "").strip()
                    if rs:
                        sources_with_redacted_obs.add(rs)
                    if rs and re_id:
                        obs_redacted_el_keys.add((rs, re_id))

        if not allow_holdout:
            eff_split = split or (fit_key.split("|", 1)[0].strip() if "|" in fit_key else "")
            if not _is_allowed_preholdout_split(eff_split):
                _mark_obs_redacted()
                continue
            if _HOLDOUT_PATH_RE.search(oid) or _HOLDOUT_PATH_RE.search(fit_key) or _HOLDOUT_TEXT_RE.search(role):
                _mark_obs_redacted()
                continue

        refs_out: list[dict[str, Any]] = []
        any_stale = False
        any_unverified = False
        any_reconstructed = bool(orec.get("is_reconstructed"))
        skip_obs_due_to_sealed_source = False

        for rref in raw_refs:
            if not isinstance(rref, dict):
                continue
            rsid = str(rref.get("source_id") or "").strip()
            rel_id = str(rref.get("element_id") or "").strip()
            rfn = str(rref.get("filename") or (sources_by_id.get(rsid, {}).get("filename") if rsid else "") or "").strip().replace("\\", "/")
            while rfn.startswith("./"):
                rfn = rfn[2:]
            if rfn.startswith("data_collected/"):
                rfn = rfn[len("data_collected/") :]
            ref_split = str(rref.get("split") or "").strip()
            ref_txt = " ".join(str(rref.get(k) or "") for k in ("excerpt", "notes")) + " " + json.dumps(rref.get("locator") or "", default=str)
            if not allow_holdout and (
                (rsid and rsid in redacted_source_ids)
                or (rsid and rel_id and (rsid, rel_id) in redacted_element_keys)
                or (ref_split and not _is_allowed_preholdout_split(ref_split))
                or _HOLDOUT_TEXT_RE.search(ref_txt)
                or not _is_sealed_safe_source_file(rfn, allow_holdout=False)
                or _HOLDOUT_PATH_RE.search(rfn)
            ):
                skip_obs_due_to_sealed_source = True
                break

            ref_decl_sha = str(rref.get("source_sha256") or rref.get("sha256") or sources_by_id.get(rsid, {}).get("source_sha256") or "").strip().lower()
            ref_actual_sha = _live_digest_for(rfn) if rfn else None
            if ref_decl_sha and not _SHA256_HEX_RE.fullmatch(ref_decl_sha):
                ref_status = "invalid_digest"
            elif rfn and ref_actual_sha is None:
                ref_status = "source_missing"
            elif ref_decl_sha and ref_actual_sha:
                ref_status = "valid" if ref_actual_sha == ref_decl_sha else "stale_digest"
            elif rsid in stale_source_ids:
                ref_status = "stale_digest"
            elif not ref_decl_sha:
                ref_status = "unverified_no_digest" if rref.get("locator") else "missing_locator"
            else:
                ref_status = "unverified_no_digest"

            if ref_status in ("stale_digest", "source_missing", "invalid_digest"):
                any_stale = True
            elif ref_status != "valid":
                any_unverified = True
            src_obj = sources_by_id.get(rsid)
            if src_obj and src_obj.get("is_reconstructed"):
                any_reconstructed = True

            loc = dict(rref["locator"]) if isinstance(rref.get("locator"), dict) else {}
            if not loc and src_obj and src_obj.get("locator"):
                loc = dict(src_obj["locator"])
            if loc.get("bin_edges") or rref.get("bin_edges"):
                any_reconstructed = True

            refs_out.append({
                "source_id": rsid,
                "element_id": rel_id,
                "filename": rfn,
                "source_sha256": ref_decl_sha,
                "source_url": _safe_http_url(rref.get("source_url") or (src_obj.get("source_url") if src_obj else ""), max_len=500),
                "locator": loc,
                "raw_value": rref.get("raw_value"),
                "excerpt": str(rref.get("excerpt") or "")[:240],
                "extraction_method": str(rref.get("extraction_method") or (src_obj.get("extraction_method") if src_obj else "unspecified")),
                "digest_status": ref_status,
                "is_reconstructed": any_reconstructed,
            })

        if skip_obs_due_to_sealed_source:
            _mark_obs_redacted()
            continue

        if any_stale:
            n_stale_obs += 1
        has_locator = any(bool(r.get("locator")) for r in refs_out)
        if any_stale:
            prov_status = "stale_digest"
        elif not refs_out or not has_locator:
            prov_status = "missing_locator"
        elif any_unverified:
            prov_status = "unverified_no_digest"
        else:
            prov_status = "verified"
        transf = orec.get("transformation")
        if isinstance(transf, str):
            transf_obj: dict[str, Any] = {"op": transf, "note": transf}
        elif isinstance(transf, dict):
            transf_obj = dict(transf)
        else:
            transf_obj = {"op": "direct", "note": ""}

        obs_entry = {
            "obs_id": oid,
            "fit_key": fit_key,
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "period": period,
            "value": _to_float_opt(orec.get("value")),
            "units": str(orec.get("units") or ""),
            "denominator": str(orec.get("denominator") or ""),
            "role": role,
            "transformation": transf_obj,
            "digitization_uncertainty": orec.get("digitization_uncertainty"),
            "is_reconstructed": any_reconstructed,
            "reconstructed_label": (
                "Reconstructed from digitized source (original plot not embedded)"
                if any_reconstructed
                else ""
            ),
            "provenance_status": prov_status,
            "stale": any_stale,
            "source_refs": refs_out,
        }
        obs_by_id[oid] = obs_entry
        if fit_key:
            obs_by_fit_key[fit_key] = obs_entry

        # Populate reverse links: source -> observations AND element -> observations
        rev_link = {
            "obs_id": oid,
            "fit_key": fit_key,
            "split": split,
            "metric": metric,
            "stratum": stratum,
            "period": period,
            "value": obs_entry["value"],
            "role": role,
            "op": str(transf_obj.get("op") or "direct"),
            "expression": str(transf_obj.get("expression") or transf_obj.get("note") or ""),
            "stale": any_stale,
        }
        for rref in refs_out:
            rsid = rref.get("source_id") or ""
            rel_id = rref.get("element_id") or ""
            if rsid in sources_by_id:
                tgt_list = "excluded_observations" if role == "excluded" else "derived_observations"
                if rev_link not in sources_by_id[rsid][tgt_list]:
                    sources_by_id[rsid][tgt_list].append(rev_link)
                if rel_id:
                    for el in sources_by_id[rsid]["elements"]:
                        if str(el.get("element_id") or "") == rel_id and rev_link not in el["derived_observations"]:
                            el["derived_observations"].append(rev_link)

    # Graph-level post-redaction while sealed:
    # 1. Require affirmative pre-holdout evidence for every exported source element: an explicitly allowed
    #    element split, a surviving permitted observation link, OR an explicitly allowed parent source split
    #    with zero redacted children (so unlabeled, unreferenced cells in mixed-period PDFs never leak).
    # 2. Strip histogram payloads unless the source is demonstrably pre-holdout-safe with zero redacted children.
    if not allow_holdout:
        for sid, sobj in sources_by_id.items():
            had_redacted = (sid in source_had_redacted_el) or (sid in sources_with_redacted_obs)
            src_sp = source_split_by_id.get(sid, "")
            src_split_safe = (not had_redacted) and _is_allowed_preholdout_split(src_sp)
            if sobj["elements"]:
                kept_els: list[dict[str, Any]] = []
                for el in sobj["elements"]:
                    eid = str(el.get("element_id") or "").strip()
                    has_perm_links = bool(el.get("derived_observations"))
                    if (sid, eid) in obs_redacted_el_keys and not has_perm_links:
                        continue
                    el_sp = str(el.get("split") or "").strip()
                    el_split_safe = _is_allowed_preholdout_split(el_sp)
                    if has_perm_links or el_split_safe or src_split_safe:
                        kept_els.append(el)
                sobj["elements"] = kept_els
            if sobj.get("histogram") is not None:
                preholdout_proven = (not had_redacted) and (
                    _is_allowed_preholdout_split(src_sp)
                    or bool(sobj.get("derived_observations"))
                )
                if not preholdout_proven:
                    sobj["histogram"] = None

    # Count legacy observations in fit_series/diag_series that have NO provenance locator
    n_fit_total = 0
    n_fit_linked = 0
    n_fit_gaps = 0
    for smap in (fit_series or {}, diag_series or {}):
        if not isinstance(smap, Mapping):
            continue
        for ser in smap.values():
            if not isinstance(ser, Mapping):
                continue
            sp = str(ser.get("split") or "")
            met = str(ser.get("metric") or "")
            strat = str(ser.get("stratum") or "")
            for pt in ser.get("points") or ():
                if not isinstance(pt, Mapping) or pt.get("obs") is None or pt.get("is_missing"):
                    continue
                n_fit_total += 1
                fk = f"{sp}|{met}|{strat}|{pt.get('period', '')}"
                oid = str(pt.get("obs_id") or "")
                hit = (obs_by_id.get(oid) if oid else None) or obs_by_fit_key.get(fk)
                if hit is not None and hit.get("provenance_status") == "verified":
                    n_fit_linked += 1
                else:
                    n_fit_gaps += 1

    return {
        "present": present,
        "allow_holdout": bool(allow_holdout),
        "sources": sources_by_id,
        "observations_by_id": obs_by_id,
        "observations_by_fit_key": obs_by_fit_key,
        "summary": {
            "n_sources": len(sources_by_id),
            "n_observations": len(obs_by_id),
            "n_stale_sources": len(stale_source_ids),
            "n_stale_observations": n_stale_obs,
            "n_fit_obs_total": n_fit_total,
            "n_fit_obs_verified": n_fit_linked,
            "n_fit_obs_provenance_gap": n_fit_gaps,
            "redacted_while_sealed": redacted_sources + redacted_obs,
            "has_legacy_provenance_gap": (not present) or (n_fit_gaps > 0),
        },
    }
