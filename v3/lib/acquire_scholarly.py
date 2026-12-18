"""Domain-agnostic scholarly search, JATS XML parsing/retrieval, OA PDF waterfall, bibliography writer, and cross-provider blinding."""
from __future__ import annotations

import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote


def _acq() -> Any:
    from v3.lib import acquire
    return acquire


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _child(el: ET.Element | None, tag: str) -> ET.Element | None:
    return next((c for c in el if _local(c.tag) == tag), None) if el is not None else None


def _children(el: ET.Element | None) -> list[ET.Element]:
    return list(el) if el is not None else []


def _parse_year_int(val: Any) -> int | None:
    m = re.search(r"(?:19|20)\d{2}", str(val or ""))
    return int(m.group(0)) if m else None


def _within_max_year(val: Any, max_year: int | None) -> bool:
    if max_year is None:
        return True
    yr = _parse_year_int(val)
    return yr is not None and yr <= int(max_year)


def _translate_epmc_query_to_pubmed(query: str) -> str:
    q = re.sub(r'\bDOI:\s*"([^"]+)"', r'"\1"[DOI]', str(query), flags=re.I)
    return re.sub(r"\bDOI:\s*([^\s()]+)", r'"\1"[DOI]', q, flags=re.I)


def parse_jats_tables(xml_text: str) -> list[dict[str, Any]]:
    """Extract all <table-wrap> tables (with colspan/rowspan) from a JATS/PMC fullTextXML document."""
    acq = _acq()
    tables: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return tables

    for tw in root.iter():
        if _local(tw.tag) != "table-wrap":
            continue
        tid = tw.attrib.get("id") or f"table_{len(tables) + 1}"
        label = next((acq._elem_text(ch) for ch in tw if _local(ch.tag) == "label"), "")
        caption = next((acq._elem_text(ch) for ch in tw if _local(ch.tag) == "caption"), "")
        table_el = next((sub for sub in tw.iter() if _local(sub.tag) == "table"), None)
        if table_el is None:
            continue

        grid_rows: list[list[str]] = []
        n_header_rows = 0
        pending_spans: dict[int, tuple[int, str]] = {}

        def _parse_tr(tr_el: ET.Element) -> list[str]:
            row: list[str] = []
            col = 0

            def _fill_pending() -> None:
                nonlocal col
                while col in pending_spans:
                    rem, val = pending_spans[col]
                    row.append(val)
                    if rem <= 1:
                        del pending_spans[col]
                    else:
                        pending_spans[col] = (rem - 1, val)
                    col += 1

            _fill_pending()
            for cell in tr_el:
                if _local(cell.tag) not in ("th", "td"):
                    continue
                _fill_pending()
                txt = acq._elem_text(cell)
                try:
                    cspan = max(1, int(cell.attrib.get("colspan", "1")))
                except ValueError:
                    cspan = 1
                try:
                    rspan = max(1, int(cell.attrib.get("rowspan", "1")))
                except ValueError:
                    rspan = 1
                for k in range(cspan):
                    row.append(txt)
                    if rspan > 1:
                        pending_spans[col + k] = (rspan - 1, txt)
                col += cspan
            _fill_pending()
            return row

        for sec in table_el:
            ls = _local(sec.tag)
            if ls == "thead":
                for tr in sec:
                    if _local(tr.tag) == "tr":
                        grid_rows.append(_parse_tr(tr))
                        n_header_rows += 1
            elif ls == "tbody":
                for tr in sec:
                    if _local(tr.tag) == "tr":
                        grid_rows.append(_parse_tr(tr))
            elif ls == "tr":
                grid_rows.append(_parse_tr(sec))

        if not grid_rows:
            continue
        max_cols = max(len(r) for r in grid_rows)
        grid_rows = [r + [""] * (max_cols - len(r)) for r in grid_rows]
        n_header_rows = max(1, n_header_rows)
        headers = (
            grid_rows[0] if n_header_rows == 1 else [
                " / ".join(dict.fromkeys(grid_rows[r][c] for r in range(n_header_rows) if grid_rows[r][c]))
                for c in range(max_cols)
            ]
        )
        body = grid_rows[n_header_rows:]
        md_lines = [
            f"### {label}: {caption}".strip(": "),
            "| " + " | ".join(h.replace("|", "/") for h in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in body),
        ]
        tables.append({
            "table_id": tid, "label": label, "caption": caption, "headers": headers,
            "rows": body, "n_rows": len(body), "n_cols": max_cols, "markdown": "\n".join(md_lines),
        })
    return tables


def table_cell_locator(
    table_rec: dict[str, Any],
    row_index: int,
    col: int | str,
) -> dict[str, Any]:
    """Build a stable cell-level provenance locator from an extracted JATS/HTML/PDF table record (#544)."""
    headers = list(table_rec.get("headers") or [])
    rows = list(table_rec.get("rows") or [])
    if isinstance(col, int):
        col_idx = col
        col_name = str(headers[col_idx]) if 0 <= col_idx < len(headers) else f"col_{col_idx}"
    else:
        col_name = str(col)
        col_idx = next((i for i, h in enumerate(headers) if str(h).strip().lower() == col_name.strip().lower()), -1)
    raw_val = None
    row_label = ""
    if 0 <= row_index < len(rows):
        row = rows[row_index]
        if row:
            row_label = str(row[0]).strip()
        if 0 <= col_idx < len(row):
            raw_val = row[col_idx]
    out: dict[str, Any] = {
        "locator_type": "table_cell",
        "table_id": str(table_rec.get("table_id") or ""),
        "table_label": str(table_rec.get("label") or ""),
        "caption": str(table_rec.get("caption") or "")[:200],
        "row_index": int(row_index),
        "row_label": row_label,
        "col_index": int(col_idx),
        "col_name": col_name,
        "raw_value": raw_val,
    }
    if table_rec.get("page") is not None:
        out["page"] = table_rec.get("page")
    if table_rec.get("source_file"):
        out["source_file"] = str(table_rec.get("source_file"))
    return out


def parse_jats_sections(xml_text: str, wanted: tuple[str, ...] = ("method", "result", "abstract")) -> dict[str, str]:
    """Extract clean text of key JATS sections (Methods, Results, Abstract) without '<' truncation."""
    acq = _acq()
    out: dict[str, list[str]] = {}
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return {}

    def _collect_paras(node: ET.Element) -> list[str]:
        out_p: list[str] = []
        for ch in node:
            ct = _local(ch.tag)
            if ct in ("table-wrap", "fig", "ref-list"):
                continue
            if ct == "p":
                if (t := acq._elem_text(ch)):
                    out_p.append(t)
            elif ct == "sec":
                if (st := acq._elem_text(next((c for c in ch if _local(c.tag) == "title"), None))):
                    out_p.append(f"[{st}]")
                out_p.extend(_collect_paras(ch))
        return out_p

    for el in root.iter():
        lt = _local(el.tag)
        if lt == "abstract":
            if (txt := acq._elem_text(el)):
                out.setdefault("abstract", []).append(txt)
        elif lt == "sec":
            title = acq._elem_text(next((c for c in el if _local(c.tag) == "title"), None))
            sec_type = str(el.attrib.get("sec-type") or "").lower()
            if any(w in f"{title.lower()} {sec_type}" for w in wanted):
                if (joined := "\n".join(p for p in _collect_paras(el) if p)):
                    out.setdefault(title or sec_type or "section", []).append(joined)
    return {k: "\n\n".join(v) for k, v in out.items()}


def write_bibliography(
    out_path: str | Path,
    *,
    papers: list[dict[str, Any]],
    parameters: list[dict[str, Any]],
    datasets: list[dict[str, Any]] | None = None,
    exclude_regex: str | None = None,
) -> Path:
    """Write schema-valid bibliography.json ('papers' + numeric 'parameters', filtering any excluded IDs)."""
    excl = re.compile(exclude_regex, re.I) if exclude_regex else None
    keep = lambda rec: isinstance(rec, dict) and (excl is None or not excl.search(json.dumps(rec, ensure_ascii=False)))
    clean_params = []
    for p in parameters:
        if not keep(p):
            continue
        rec = dict(p)
        if rec.get("value") is None:
            for alt in ("point", "median", "mean", "estimate"):
                if rec.get(alt) is not None:
                    rec["value"] = rec[alt]
                    break
        clean_params.append(rec)
    doc: dict[str, Any] = {"papers": [p for p in papers if keep(p)], "parameters": clean_params}
    if datasets is not None:
        doc["datasets"] = [d for d in datasets if keep(d)]
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return op


def _parse_pubmed_efetch_xml(xml_text: str, *, assumed_oa: bool = False) -> list[dict[str, Any]]:
    """Parse NCBI PubMed efetch XML into EPMC-compatible article metadata records."""
    acq = _acq()
    records: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return records

    for art in root.iter():
        if _local(art.tag) != "PubmedArticle":
            continue
        medline, pdata = _child(art, "MedlineCitation"), _child(art, "PubmedData")
        article = _child(medline, "Article")
        pmid, title = acq._elem_text(_child(medline, "PMID")), acq._elem_text(_child(article, "ArticleTitle"))
        journal_el = _child(article, "Journal")
        journal = acq._elem_text(_child(journal_el, "Title")) or acq._elem_text(_child(journal_el, "ISOAbbreviation"))

        pd_el = _child(_child(journal_el, "JournalIssue"), "PubDate")
        yr_txt = acq._elem_text(_child(pd_el, "Year"))
        if not yr_txt:
            m_yr = re.search(r"(19|20)\d{2}", acq._elem_text(_child(pd_el, "MedlineDate")))
            yr_txt = m_yr.group(0) if m_yr else acq._elem_text(_child(_child(article, "ArticleDate"), "Year"))

        authors: list[str] = []
        for au in _children(_child(article, "AuthorList")):
            if _local(au.tag) != "Author":
                continue
            coll = acq._elem_text(_child(au, "CollectiveName"))
            if coll:
                authors.append(coll)
            elif (ln := acq._elem_text(_child(au, "LastName"))):
                authors.append(f"{ln} {acq._elem_text(_child(au, 'Initials'))}".strip())

        abs_parts: list[str] = []
        for at in _children(_child(article, "Abstract")):
            if _local(at.tag) == "AbstractText" and (txt := acq._elem_text(at)):
                lbl = str(at.attrib.get("Label") or "").strip()
                abs_parts.append(f"{lbl}: {txt}" if lbl else txt)

        pmcid, doi = "", ""
        for aid in _children(_child(pdata, "ArticleIdList")):
            if _local(aid.tag) != "ArticleId":
                continue
            idt, val = str(aid.attrib.get("IdType") or "").lower(), acq._elem_text(aid)
            if idt == "pmc" and val:
                pmcid = val.upper() if val.upper().startswith("PMC") else f"PMC{val}"
            elif idt == "doi" and val:
                doi = acq._normalize_doi(val)
        if not doi and article is not None:
            for eloc in article:
                if _local(eloc.tag) == "ELocationID" and str(eloc.attrib.get("EIdType") or "").lower() == "doi":
                    if (doi := acq._normalize_doi(acq._elem_text(eloc))):
                        break

        records.append({
            "pmid": pmid, "pmcid": pmcid, "doi": doi, "title": title, "authors": ", ".join(authors),
            "year": yr_txt or None, "journal": journal, "is_open_access": bool(assumed_oa and pmcid),
            "has_fulltext": bool(pmcid), "abstract": " ".join(abs_parts),
        })
    return records


def _reconstruct_openalex_abstract(inv_idx: Any) -> str:
    acq = _acq()
    if not isinstance(inv_idx, Mapping) or not inv_idx:
        return ""
    pos_words = [(pos, str(w)) for w, idxs in inv_idx.items() if isinstance(idxs, list) for pos in idxs if isinstance(pos, int)]
    pos_words.sort(key=lambda pair: pair[0])
    return acq._clean_text(" ".join(w for _, w in pos_words))


def _extract_openalex_work(work: Mapping[str, Any]) -> dict[str, Any]:
    acq = _acq()
    title = acq._clean_text(work.get("display_name") or work.get("title"))
    authors = ", ".join(
        n for a in (work.get("authorships") or [])
        if isinstance(a, Mapping) and isinstance(a.get("author"), Mapping)
        and (n := acq._clean_text(a["author"].get("display_name")))
    )
    primary_loc = work.get("primary_location") if isinstance(work.get("primary_location"), Mapping) else {}
    primary_src = primary_loc.get("source") if isinstance(primary_loc.get("source"), Mapping) else {}
    oa = work.get("open_access") if isinstance(work.get("open_access"), Mapping) else {}
    best_oa = work.get("best_oa_location") if isinstance(work.get("best_oa_location"), Mapping) else {}
    pdf_url = str(best_oa.get("pdf_url") or primary_loc.get("pdf_url") or "").strip()
    if not pdf_url:
        pdf_url = next((str(loc["pdf_url"]).strip() for loc in (work.get("locations") or []) if isinstance(loc, Mapping) and loc.get("pdf_url")), "")
    oa_url = str(oa.get("oa_url") or pdf_url or best_oa.get("landing_page_url") or primary_loc.get("landing_page_url") or "").strip()
    ids = work.get("ids") if isinstance(work.get("ids"), Mapping) else {}
    doi = acq._normalize_doi(work.get("doi") or ids.get("doi"))
    pmid_m = re.search(r"(\d+)$", str(ids.get("pmid") or "").strip())
    pmcid_m = re.search(r"(PMC\d+)", str(ids.get("pmcid") or "").strip(), re.I)
    pmcid = pmcid_m.group(1).upper() if pmcid_m else ""
    try:
        cited_by = int(work.get("cited_by_count") or 0)
    except (TypeError, ValueError):
        cited_by = 0
    return {
        "openalex_id": str(work.get("id") or ""), "doi": doi, "pmid": pmid_m.group(1) if pmid_m else "",
        "pmcid": pmcid, "title": title, "authors": authors, "year": work.get("publication_year"),
        "journal": acq._clean_text(primary_src.get("display_name")), "cited_by_count": cited_by,
        "is_open_access": bool(oa.get("is_oa")), "has_fulltext": bool(pmcid or pdf_url),
        "oa_url": oa_url, "pdf_url": pdf_url, "abstract": _reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
    }


def _ncbi_pubmed_search(
    store: Any, query: str, *, page_size: int = 25, open_access_only: bool = False,
    max_year: int | None = None, _apply_blinding: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    term = _translate_epmc_query_to_pubmed(query)
    if max_year is not None:
        term = f"({term}) AND 1800:{int(max_year)}[dp]"
    if open_access_only:
        term = f"({term}) AND pubmed pmc open access[filter]"
    es_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    r_es = store.http_request("GET", es_url, params={"db": "pubmed", "term": term, "retmax": str(page_size), "retmode": "json"}, use_cache=False, _ignore_query_in_resp_url=True)
    es_doc = r_es.json()
    if not isinstance(es_doc, Mapping):
        raise RuntimeError("NCBI PubMed ESearch returned non-object JSON")
    if es_doc.get("error"):
        raise RuntimeError(f"NCBI PubMed ESearch error: {es_doc.get('error')}")
    es_res = es_doc.get("esearchresult")
    if not isinstance(es_res, Mapping):
        raise RuntimeError("NCBI PubMed ESearch response missing 'esearchresult'")
    if es_res.get("ERROR"):
        raise RuntimeError(f"NCBI PubMed ESearch error: {es_res.get('ERROR')}")
    err_list = es_res.get("errorlist")
    if isinstance(err_list, Mapping):
        bad_f = [str(x).strip() for x in (err_list.get("fieldsnotfound") or []) if str(x).strip()]
        bad_p = [str(x).strip() for x in (err_list.get("phrasesnotfound") or []) if str(x).strip()]
        if bad_f or bad_p:
            raise RuntimeError(f"NCBI PubMed ESearch query error (fieldsnotfound={bad_f}, phrasesnotfound={bad_p})")
    idlist = [str(x).strip() for x in (es_res.get("idlist") or []) if str(x).strip()]
    if not idlist:
        return [], str(getattr(r_es, "url", None) or es_url)
    ef_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    r_ef = store.http_request("GET", ef_url, params={"db": "pubmed", "id": ",".join(idlist), "retmode": "xml"}, use_cache=False, _ignore_query_in_resp_url=True)
    parsed = _parse_pubmed_efetch_xml(r_ef.text, assumed_oa=open_access_only)
    if _apply_blinding:
        parsed = [rec for rec in parsed if _within_max_year(rec.get("year"), max_year) and not store._is_record_blocked(rec)]
    return parsed, str(getattr(r_ef, "url", None) or ef_url)


def _fetch_epmc_raw(
    store: Any, query: str, *, page_size: int = 25, open_access_only: bool = False, max_year: int | None = None,
) -> tuple[list[dict[str, Any]], str, str, str]:
    acq = _acq()
    q = f"({query}) AND OPEN_ACCESS:y AND HAS_FT:y" if open_access_only else query
    if max_year is not None:
        q = f"({q}) AND PUB_YEAR:[* TO {int(max_year)}]"
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    try:
        r = store.http_request("GET", url, params={"query": q, "format": "json", "resultType": "core", "pageSize": str(page_size)}, use_cache=False, _ignore_query_in_resp_url=True)
        resp_url, doc = str(getattr(r, "url", None) or url), r.json()
        if not isinstance(doc, Mapping):
            raise RuntimeError("Unexpected EPMC search payload: expected JSON object")
        raw_items = ((doc.get("resultList") or {}).get("result") or []) if isinstance(doc.get("resultList"), Mapping) else []
        records: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            jinfo = item.get("journalInfo")
            jobj = jinfo.get("journal") if isinstance(jinfo, Mapping) else None
            jtitle = jobj.get("title") if isinstance(jobj, Mapping) else None
            records.append({
                "pmid": str(item.get("pmid") or ""), "pmcid": str(item.get("pmcid") or ""),
                "doi": acq._normalize_doi(item.get("doi")), "title": acq._clean_text(item.get("title")),
                "authors": acq._clean_text(item.get("authorString")), "year": item.get("pubYear"),
                "journal": acq._clean_text(jtitle or item.get("journalTitle")),
                "is_open_access": str(item.get("isOpenAccess") or "") == "Y",
                "has_fulltext": bool(item.get("pmcid")), "abstract": acq._clean_text(item.get("abstractText")),
            })
        return records, "EPMC REST API (filtered primary literature)", resp_url, q
    except acq.BlindingBlockedError:
        raise
    except Exception as epmc_err:
        try:
            recs, resp_url = _ncbi_pubmed_search(store, query, page_size=page_size, open_access_only=open_access_only, max_year=max_year, _apply_blinding=False)
            return recs, "NCBI PubMed E-utilities API (EPMC failover, filtered primary literature)", resp_url, q
        except acq.BlindingBlockedError:
            raise
        except Exception as ncbi_err:
            raise RuntimeError(f"EPMC search failed ({epmc_err}); NCBI failover failed ({ncbi_err})") from ncbi_err


def epmc_search(
    store: Any, query: str, *, page_size: int = 25, open_access_only: bool = False,
    max_year: int | None = None, save_filename: str | None = None, allow_data_dir_save: bool = False,
) -> list[dict[str, Any]]:
    """Query Europe PMC REST API with automatic NCBI PubMed E-utilities failover and in-memory blinding."""
    raw_records, source_label, resp_url, eff_q = _fetch_epmc_raw(store, query, page_size=page_size, open_access_only=open_access_only, max_year=max_year)
    cleaned = [rec for rec in raw_records if _within_max_year(rec.get("year"), max_year) and not store._is_record_blocked(rec)]
    if save_filename:
        if allow_data_dir_save:
            base_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            safe_q = "[redacted-query]" if store._is_blocked(eff_q) else eff_q
            safe_url = base_url if store._is_blocked(resp_url) else resp_url
            payload = json.dumps({"query": safe_q, "n_kept": len(cleaned), "results": cleaned}, indent=2).encode("utf-8")
            store.save_bytes(save_filename, payload, source=source_label, url=safe_url, description=f"EPMC primary search ({len(cleaned)} records)", raw_http=False)
        else:
            store._write_search_cache(save_filename, eff_q, cleaned)
    return cleaned


def _parse_and_validate_jats(
    xml_text: str, pmcid: str, *, expected_doi: str | None = None,
) -> tuple[str, list[str], list[str], list[str], list[dict[str, Any]], dict[str, str]]:
    acq = _acq()
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError as exc:
        raise RuntimeError(f"Invalid JATS XML for {pmcid}: {exc}") from exc

    has_article = has_error = False
    art_title = ""
    art_ids, doi_ids, surnames, abstracts = [], [], [], []
    for el in root.iter():
        lt = _local(el.tag)
        if lt == "article":
            has_article = True
        elif lt.upper() == "ERROR":
            has_error = True
        elif lt == "article-title" and not art_title:
            art_title = acq._elem_text(el)
        elif lt == "article-id" and (val := acq._elem_text(el)):
            art_ids.append(val)
            if str(el.attrib.get("pub-id-type") or "").strip().lower() == "doi":
                doi_ids.append(acq._normalize_doi(val).lower())
        elif lt == "surname" and (val := acq._elem_text(el)):
            surnames.append(val)
        elif lt == "abstract" and (val := acq._elem_text(el)):
            abstracts.append(val)

    if has_error or not has_article:
        raise RuntimeError(f"Invalid or error PMC JATS XML for {pmcid} (has_article={has_article}, has_error={has_error})")
    if expected_doi is not None:
        exp = acq._normalize_doi(expected_doi).lower()
        if exp and doi_ids and exp not in doi_ids:
            raise RuntimeError(f"PMC {pmcid} DOI mismatch: expected {exp!r}, got {doi_ids!r}")
    return art_title, art_ids, surnames, abstracts, parse_jats_tables(xml_text), parse_jats_sections(xml_text)


def epmc_fetch_fulltext_tables(
    store: Any, pmcid: str, *, prefix: str | None = None, save_tables_csv: bool = True, expected_doi: str | None = None,
) -> dict[str, Any]:
    """Download open-access PMC fullTextXML (EPMC -> NCBI failover) and extract ALL <table-wrap> tables, <fig> metadata, and Methods/Results text."""
    from v3.lib.acquire_figures import parse_jats_figures

    acq = _acq()
    pmcid = pmcid.strip().upper()
    if not pmcid.startswith("PMC"):
        pmcid = "PMC" + pmcid
    if store._is_blocked(pmcid, expected_doi):
        return {"pmcid": pmcid, "blocked": True, "n_tables": 0, "tables": [], "n_figures": 0, "figures": [], "sections": {}}

    def _figs_to_text(figs: list[dict[str, Any]]) -> str:
        return " ".join(f"{f.get('label', '')} {f.get('caption', '')} {f.get('alt_text', '')}" for f in figs)

    def _validate_jats_resp(resp: Any) -> bool:
        art_title, art_ids, surnames, abstracts, tables, sections = _parse_and_validate_jats(resp.text, pmcid)
        figures = parse_jats_figures(resp.text)
        sec_text = " ".join(f"{k} {v}" for k, v in sections.items())
        if store._is_blocked(art_title, pmcid, " ".join(art_ids), " ".join(surnames), " ".join(abstracts), sec_text, acq._tables_to_text(tables), _figs_to_text(figures)):
            raise acq.BlindingBlockedError(f"Refused blinded/excluded PMC fulltext XML: {pmcid!r}")
        return True

    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    try:
        r = store.http_request("GET", url, timeout=15, retries=1, validate_resp=_validate_jats_resp)
    except acq.BlindingBlockedError:
        return {"pmcid": pmcid, "blocked": True, "n_tables": 0, "tables": [], "n_figures": 0, "figures": [], "sections": {}}
    except Exception:
        try:
            r = store.http_request("GET", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params={"db": "pmc", "id": pmcid, "retmode": "xml"}, timeout=35, retries=2, validate_resp=_validate_jats_resp)
            url = str(getattr(r, "url", None) or url)
        except acq.BlindingBlockedError:
            return {"pmcid": pmcid, "blocked": True, "n_tables": 0, "tables": [], "n_figures": 0, "figures": [], "sections": {}}

    art_title, art_ids, surnames, abstracts, tables, sections = _parse_and_validate_jats(r.text, pmcid, expected_doi=expected_doi)
    figures = parse_jats_figures(r.text)
    sec_text = " ".join(f"{k} {v}" for k, v in sections.items())
    if store._is_blocked(art_title, pmcid, " ".join(art_ids), " ".join(surnames), " ".join(abstracts), sec_text, acq._tables_to_text(tables), _figs_to_text(figures)):
        return {"pmcid": pmcid, "blocked": True, "n_tables": 0, "tables": [], "n_figures": 0, "figures": [], "sections": {}}

    pfx = acq._safe_filename(prefix or f"epmc_ft_{pmcid}")
    xml_fn = f"{pfx}.xml"
    store.save_bytes(xml_fn, r.content, source="PMC Open-Access Full-Text JATS XML", url=url, description=f"Full-text JATS XML for {pmcid}: {art_title[:120]}", raw_http=True)
    csv_paths = (
        store._save_tables_csv(tables, pfx, "PMC Open-Access Full-Text Table Extraction", url, lambda tbl: f"{pmcid} {tbl['label']}: {tbl['caption'][:120]}", derived_from=xml_fn)
        if (save_tables_csv and tables) else []
    )
    return {
        "pmcid": pmcid, "title": art_title, "xml_file": xml_fn,
        "n_tables": len(tables), "tables": tables, "table_csvs": csv_paths,
        "n_figures": len(figures), "figures": figures, "sections": sections,
    }


def _fetch_openalex_raw(
    store: Any, query: str, *, max_year: int | None = None, per_page: int = 25, open_access_only: bool = False,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"search": query, "per-page": str(per_page)}
    filters = ([f"publication_year:<{int(max_year) + 1}"] if max_year is not None else []) + (["is_oa:true"] if open_access_only else [])
    if filters:
        params["filter"] = ",".join(filters)
    r = store.http_request("GET", "https://api.openalex.org/works", params=params, use_cache=False, _ignore_query_in_resp_url=True)
    doc = r.json()
    if not isinstance(doc, Mapping):
        raise RuntimeError("Unexpected OpenAlex search payload: expected JSON object")
    return [_extract_openalex_work(work) for work in (doc.get("results") or []) if isinstance(work, Mapping)]


def openalex_search(
    store: Any, query: str, *, max_year: int | None = None, per_page: int = 25,
    open_access_only: bool = False, save_filename: str | None = None,
) -> list[dict[str, Any]]:
    """Query OpenAlex Works API (keyless) with abstract reconstruction, year filter, and in-memory blinding."""
    raw = _fetch_openalex_raw(store, query, max_year=max_year, per_page=per_page, open_access_only=open_access_only)
    cleaned = [rec for rec in raw if _within_max_year(rec.get("year"), max_year) and not store._is_record_blocked(rec)]
    if save_filename:
        store._write_search_cache(save_filename, query, cleaned)
    return cleaned


def _extract_unpaywall_fields(j: Mapping[str, Any]) -> dict[str, Any]:
    acq = _acq()
    best = j.get("best_oa_location") if isinstance(j.get("best_oa_location"), Mapping) else {}
    pdf_url = str(best.get("url_for_pdf") or "").strip() or next(
        (str(loc["url_for_pdf"]).strip() for loc in (j.get("oa_locations") or []) if isinstance(loc, Mapping) and loc.get("url_for_pdf")), ""
    )
    return {
        "title": acq._clean_text(j.get("title")),
        "authors": " ".join(acq._clean_text(f"{a.get('given') or ''} {a.get('family') or ''}") for a in (j.get("z_authors") or []) if isinstance(a, Mapping)),
        "pdf_url": pdf_url, "landing_url": str(best.get("url_for_landing_page") or best.get("url") or "").strip(),
        "journal_name": j.get("journal_name"), "year": j.get("year"), "publisher": j.get("publisher"),
        "is_oa": bool(j.get("is_oa")), "oa_status": str(j.get("oa_status") or "").strip(),
    }


def unpaywall_lookup(store: Any, doi: str, *, email: str | None = None) -> dict[str, Any]:
    """Resolve an open-access PDF/landing URL for a DOI via Unpaywall v2 API with strict pre-cache blinding."""
    acq = _acq()
    clean_doi = acq._normalize_doi(doi)
    blocked_rec = {"doi": clean_doi, "is_oa": False, "oa_status": "", "pdf_url": "", "landing_url": "", "title": "", "year": None, "blocked": True}
    if not clean_doi or store._is_blocked(doi, clean_doi):
        return blocked_rec
    eff_email = (email or os.environ.get("MA_UNPAYWALL_EMAIL") or "research@modeling-agentic.org").strip()

    def _is_info_blocked(info: Mapping[str, Any]) -> bool:
        return store._is_blocked(clean_doi, info["title"], info["authors"], info["pdf_url"], info["landing_url"], info["journal_name"], info["year"], info["publisher"])

    def _validate_unpaywall(resp: Any) -> bool:
        try:
            doc = resp.json()
        except Exception:
            return True
        return True if not isinstance(doc, Mapping) else not _is_info_blocked(_extract_unpaywall_fields(doc))

    try:
        r = store.http_request("GET", f"https://api.unpaywall.org/v2/{quote(clean_doi, safe='/')}", params={"email": eff_email}, validate_resp=_validate_unpaywall)
    except acq.BlindingBlockedError:
        return blocked_rec
    j = r.json()
    if not isinstance(j, Mapping):
        raise RuntimeError(f"Unexpected Unpaywall payload for {clean_doi}: expected JSON object")
    info = _extract_unpaywall_fields(j)
    if _is_info_blocked(info):
        return blocked_rec
    return {"doi": clean_doi, "is_oa": info["is_oa"], "oa_status": info["oa_status"], "pdf_url": info["pdf_url"], "landing_url": info["landing_url"], "title": info["title"], "year": info["year"], "blocked": False}


def _fetch_preprint_raw(
    store: Any, query: str, *, servers: tuple[str, ...] = ("medrxiv", "biorxiv"), max_year: int | None = None, per_page: int = 20,
) -> list[dict[str, Any]]:
    filters = ["type:preprint"] + ([f"publication_year:<{int(max_year) + 1}"] if max_year is not None else [])
    r = store.http_request("GET", "https://api.openalex.org/works", params={"search": query, "per-page": str(min(200, max(int(per_page) * 2, int(per_page)))), "filter": ",".join(filters)}, use_cache=False, _ignore_query_in_resp_url=True)
    doc = r.json()
    if not isinstance(doc, Mapping):
        raise RuntimeError("Unexpected OpenAlex preprint payload: expected JSON object")
    servers_low = tuple(str(s).strip().lower() for s in servers if str(s).strip())
    raw: list[dict[str, Any]] = []
    for work in (doc.get("results") or []):
        if not isinstance(work, Mapping):
            continue
        rec = _extract_openalex_work(work)
        loc_bits = [rec["journal"], rec["oa_url"], rec["pdf_url"]]
        for loc in (work.get("locations") or []):
            if isinstance(loc, Mapping):
                src = loc.get("source") if isinstance(loc.get("source"), Mapping) else {}
                loc_bits.extend([str(src.get("display_name") or ""), str(loc.get("landing_page_url") or ""), str(loc.get("pdf_url") or "")])
        matched = next((srv for srv in servers_low if srv in " ".join(s.lower() for s in loc_bits if s)), "")
        rec.update({"server": matched or rec["journal"].lower(), "is_preprint": True, "_server_ok": bool(not servers_low or matched)})
        raw.append(rec)
    return raw


def preprint_search(
    store: Any, query: str, *, servers: tuple[str, ...] = ("medrxiv", "biorxiv"),
    max_year: int | None = None, per_page: int = 20, save_filename: str | None = None,
) -> list[dict[str, Any]]:
    """Query OpenAlex for preprints on selected servers with strict publication_year <= max_year and blinding."""
    cleaned: list[dict[str, Any]] = []
    for rec in _fetch_preprint_raw(store, query, servers=servers, max_year=max_year, per_page=per_page):
        server_ok = bool(rec.pop("_server_ok", True))
        if not server_ok or not _within_max_year(rec.get("year"), max_year) or store._is_record_blocked(rec, rec.get("server")):
            continue
        cleaned.append(rec)
        if len(cleaned) >= int(per_page):
            break
    if save_filename:
        store._write_search_cache(save_filename, query, cleaned)
    return cleaned


def scholarly_search(
    store: Any, query: str, *, max_year: int | None = None, page_size: int = 25,
    open_access_only: bool = False, include_preprints: bool = False, save_filename: str | None = None,
) -> list[dict[str, Any]]:
    """Federated scholarly search (EPMC/NCBI + OpenAlex + optional preprints) with cross-provider blocked-ID propagation."""
    acq = _acq()

    def _call_epmc() -> list[dict[str, Any]]:
        if "epmc_search" in getattr(store, "__dict__", {}):
            try:
                return store.epmc_search(query, page_size=page_size, open_access_only=open_access_only, max_year=max_year)
            except TypeError:
                return store.epmc_search(query, page_size=page_size, open_access_only=open_access_only)
        return _fetch_epmc_raw(store, query, page_size=page_size, open_access_only=open_access_only, max_year=max_year)[0]

    def _call_openalex() -> list[dict[str, Any]]:
        if "openalex_search" in getattr(store, "__dict__", {}):
            return store.openalex_search(query, max_year=max_year, per_page=page_size, open_access_only=open_access_only)
        return _fetch_openalex_raw(store, query, max_year=max_year, per_page=page_size, open_access_only=open_access_only)

    def _call_preprint() -> list[dict[str, Any]]:
        if "preprint_search" in getattr(store, "__dict__", {}):
            return store.preprint_search(query, max_year=max_year, per_page=page_size)
        return _fetch_preprint_raw(store, query, max_year=max_year, per_page=page_size)

    providers: list[tuple[str, Any]] = [("epmc", _call_epmc), ("openalex", _call_openalex)] + ([("preprint", _call_preprint)] if include_preprints else [])
    raw_batches: list[tuple[str, list[dict[str, Any]]]] = []
    errors: list[str] = []
    for name, fn in providers:
        try:
            raw_batches.append((name, list(fn())))
        except acq.BlindingBlockedError:
            raise
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    if not raw_batches:
        raise RuntimeError(f"All scholarly search providers failed: {'; '.join(errors)}")

    def _keys(rec: Mapping[str, Any]) -> tuple[str, str, str, str]:
        return (
            acq._normalize_doi(rec.get("doi")).lower(), str(rec.get("pmid") or "").strip(),
            str(rec.get("pmcid") or "").strip().upper(), re.sub(r"[^a-z0-9]+", "", str(rec.get("title") or "").lower()),
        )

    blocked_dois, blocked_pmids, blocked_pmcids, blocked_titles = set(), set(), set(), set()
    clean_batches: list[tuple[str, list[dict[str, Any]]]] = []
    for src_name, items in raw_batches:
        kept_items: list[dict[str, Any]] = []
        for item in items:
            rec = dict(item)
            server_ok = bool(rec.pop("_server_ok", True))
            rec["doi"] = acq._normalize_doi(rec.get("doi"))
            dk, pk, pck, tk = _keys(rec)
            extra = (rec.get("server"),) if rec.get("server") else ()
            if store._is_record_blocked(rec, *extra):
                if dk:
                    blocked_dois.add(dk)
                if pk:
                    blocked_pmids.add(pk)
                if pck:
                    blocked_pmcids.add(pck)
                if len(tk) >= 12:
                    blocked_titles.add(tk)
                continue
            if src_name == "preprint" and not server_ok:
                continue
            kept_items.append(rec)
        clean_batches.append((src_name, kept_items))

    merged: list[dict[str, Any]] = []
    by_doi: dict[str, int] = {}
    by_pmid: dict[str, int] = {}
    by_pmcid: dict[str, int] = {}
    by_title: dict[str, int] = {}

    def _index(idx: int, rec: Mapping[str, Any]) -> None:
        dk, pk, pck, tk = _keys(rec)
        if dk:
            by_doi[dk] = idx
        if pk:
            by_pmid[pk] = idx
        if pck:
            by_pmcid[pck] = idx
        if len(tk) >= 12:
            by_title[tk] = idx

    for src_name, items in clean_batches:
        for rec in items:
            dk, pk, pck, tk = _keys(rec)
            match_idx = by_doi.get(dk) if dk in by_doi else (by_pmid.get(pk) if pk in by_pmid else (by_pmcid.get(pck) if pck in by_pmcid else (by_title.get(tk) if (len(tk) >= 12 and tk in by_title) else None)))
            if match_idx is None:
                entry: dict[str, Any] = {
                    "pmid": pk, "pmcid": pck, "doi": rec["doi"], "title": str(rec.get("title") or ""),
                    "authors": str(rec.get("authors") or ""), "year": rec.get("year"), "journal": str(rec.get("journal") or ""),
                    "cited_by_count": int(rec.get("cited_by_count") or 0), "is_open_access": bool(rec.get("is_open_access")),
                    "has_fulltext": bool(rec.get("has_fulltext") or pck or rec.get("pdf_url")),
                    "oa_url": str(rec.get("oa_url") or ""), "pdf_url": str(rec.get("pdf_url") or ""),
                    "abstract": str(rec.get("abstract") or ""), "openalex_id": str(rec.get("openalex_id") or ""),
                    "sources": [src_name],
                }
                if rec.get("is_preprint"):
                    entry["is_preprint"], entry["server"] = True, str(rec.get("server") or "")
                merged.append(entry)
                _index(len(merged) - 1, entry)
            else:
                ex = merged[match_idx]
                for fld in ("pmid", "pmcid", "doi", "title", "authors", "journal", "oa_url", "pdf_url", "openalex_id"):
                    if not ex.get(fld) and rec.get(fld):
                        ex[fld] = rec[fld]
                if ex.get("year") is None and rec.get("year") is not None:
                    ex["year"] = rec["year"]
                if len(str(rec.get("abstract") or "")) > len(str(ex.get("abstract") or "")):
                    ex["abstract"] = str(rec.get("abstract") or "")
                ex["is_open_access"] = bool(ex.get("is_open_access") or rec.get("is_open_access"))
                ex["has_fulltext"] = bool(ex.get("has_fulltext") or rec.get("has_fulltext") or ex.get("pmcid") or ex.get("pdf_url"))
                if rec.get("is_preprint"):
                    ex["is_preprint"] = True
                    if rec.get("server") and not ex.get("server"):
                        ex["server"] = str(rec.get("server") or "")
                try:
                    ex["cited_by_count"] = max(int(ex.get("cited_by_count") or 0), int(rec.get("cited_by_count") or 0))
                except (TypeError, ValueError):
                    pass
                if src_name not in ex["sources"]:
                    ex["sources"].append(src_name)
                _index(match_idx, ex)

    final_records: list[dict[str, Any]] = []
    for rec in merged:
        dk, pk, pck, tk = _keys(rec)
        if (dk and dk in blocked_dois) or (pk and pk in blocked_pmids) or (pck and pck in blocked_pmcids) or (len(tk) >= 12 and tk in blocked_titles):
            continue
        if not _within_max_year(rec.get("year"), max_year) or store._is_record_blocked(rec, rec.get("server")):
            continue
        final_records.append(rec)
    if save_filename:
        store._write_search_cache(save_filename, query, final_records)
    return final_records


def fetch_oa_fulltext(
    store: Any, identifier: str, *, prefix: str | None = None, save_tables_csv: bool = True,
    max_pdf_pages: int = 50, enable_ocr: bool = True,
) -> dict[str, Any]:
    """Waterfall OA full-text retrieval: PMCID JATS XML -> Unpaywall PDF -> OpenAlex PDF with quarantine blinding."""
    acq = _acq()
    ident = str(identifier or "").strip()

    def _blocked(doi_val: str = "") -> dict[str, Any]:
        d: dict[str, Any] = {"identifier": ident, "blocked": True, "source_method": "blocked", "n_tables": 0, "tables": [], "table_csvs": [], "n_figures": 0, "figures": [], "sections": {}}
        if doi_val:
            d["doi"] = doi_val
        return d

    if not ident or store._is_blocked(ident):
        return _blocked()
    if re.fullmatch(r"PMC\d+", ident, re.I):
        res = epmc_fetch_fulltext_tables(store, ident, prefix=prefix, save_tables_csv=save_tables_csv)
        if res.get("blocked"):
            return _blocked()
        res.update({"identifier": ident, "blocked": False, "source_method": "pmc_jats"})
        return res

    doi = acq._normalize_doi(ident)
    if not doi or store._is_blocked(doi):
        return _blocked(doi)

    resolved_pmcid = oa_pdf_url = oa_landing_url = oa_title = oa_authors = ""
    try:
        for hit in _fetch_epmc_raw(store, f'DOI:"{doi}"', page_size=5)[0]:
            if acq._normalize_doi(hit.get("doi")).lower() != doi.lower():
                continue
            if store._is_record_blocked(hit):
                return _blocked(doi)
            if hit.get("pmcid") and not resolved_pmcid:
                resolved_pmcid, oa_title, oa_authors = str(hit["pmcid"]).strip().upper(), str(hit.get("title") or ""), str(hit.get("authors") or "")
    except acq.BlindingBlockedError:
        return _blocked(doi)
    except Exception:
        pass

    def _validate_oa_work(resp: Any) -> bool:
        try:
            doc = resp.json()
        except Exception:
            return True
        return True if (not isinstance(doc, Mapping) or not doc) else not store._is_record_blocked(_extract_openalex_work(doc))

    try:
        oa_work = store.http_request("GET", f"https://api.openalex.org/works/https://doi.org/{quote(doi, safe='/')}", validate_resp=_validate_oa_work).json()
        if isinstance(oa_work, Mapping) and oa_work:
            rec = _extract_openalex_work(oa_work)
            if store._is_record_blocked(rec):
                return _blocked(doi)
            resolved_pmcid, oa_pdf_url, oa_landing_url = resolved_pmcid or rec["pmcid"], rec["pdf_url"], rec["oa_url"]
            oa_title, oa_authors = oa_title or rec["title"], oa_authors or rec["authors"]
    except acq.BlindingBlockedError:
        return _blocked(doi)
    except Exception:
        pass

    upw: dict[str, Any] = {}
    try:
        upw = unpaywall_lookup(store, doi)
        if upw.get("blocked"):
            return _blocked(doi)
    except acq.BlindingBlockedError:
        return _blocked(doi)
    except Exception:
        pass

    title = str(upw.get("title") or oa_title or "").strip()
    landing_url = str(upw.get("landing_url") or oa_landing_url or "").strip()
    upw_pdf_url = str(upw.get("pdf_url") or "").strip()
    if store._is_blocked(ident, doi, title, oa_authors, landing_url, upw_pdf_url, oa_pdf_url):
        return _blocked(doi)

    if resolved_pmcid:
        try:
            res = epmc_fetch_fulltext_tables(store, resolved_pmcid, prefix=prefix, save_tables_csv=save_tables_csv, expected_doi=doi)
            if res.get("blocked"):
                return _blocked(doi)
            res.update({"identifier": ident, "doi": doi, "blocked": False, "source_method": "pmc_jats"})
            return res
        except acq.BlindingBlockedError:
            return _blocked(doi)
        except Exception:
            pass

    candidates: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for src_m, curl in (("unpaywall_pdf", upw_pdf_url), ("openalex_pdf", oa_pdf_url)):
        if curl and curl not in seen_urls:
            seen_urls.add(curl)
            candidates.append((src_m, curl))
    if not candidates:
        return {"identifier": ident, "doi": doi, "title": title, "landing_url": landing_url, "blocked": False, "source_method": "unavailable", "n_tables": 0, "tables": [], "table_csvs": [], "n_figures": 0, "figures": [], "sections": {}}

    pfx = acq._safe_filename(prefix or f"oa_{doi}")
    pdf_fn, last_err = f"{pfx}.pdf", None
    for cand_method, cand_url in candidates:
        if store._is_blocked(cand_url):
            return _blocked(doi)
        try:
            resp = store.http_request("GET", cand_url, use_cache=False)
        except acq.BlindingBlockedError:
            return _blocked(doi)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            continue
        if resp.content.lstrip()[:5] != b"%PDF-":
            last_err = f"Non-PDF payload from {cand_url}"
            continue

        tmp_pdf: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                tf.write(resp.content)
                tmp_pdf = tf.name
            pdf_res = acq.extract_pdf_text_and_tables(tmp_pdf, max_pages=max_pdf_pages, enable_ocr=enable_ocr)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            continue
        finally:
            if tmp_pdf:
                try:
                    os.unlink(tmp_pdf)
                except OSError:
                    pass

        full_text = "\n\n".join(f"--- Page {p['page']} ---\n{p.get('text') or ''}" for p in (pdf_res.get("pages") or []))
        ext_tables = list(pdf_res.get("extracted_tables") or [])
        final_pdf_url = str(getattr(resp, "url", None) or cand_url)
        if store._is_blocked(ident, doi, title, oa_authors, cand_url, final_pdf_url, full_text, acq._tables_to_text(ext_tables)):
            return _blocked(doi)

        if store.cache is not None and not acq._is_credentialed_request(cand_url, None, None):
            wb_scope = "wayback:latest" if getattr(resp, "from_wayback", False) else ""
            acq._cache_put_ok(store.cache, acq._make_cache_key("GET", cand_url, cache_scope=wb_scope), cand_url, resp)

        store.save_bytes(pdf_fn, resp.content, source="Open-Access Full-Text PDF", url=final_pdf_url, description=f"Open-access PDF for {doi}: {title[:120]}", raw_http=True)
        text_fn: str | None = None
        if full_text.strip():
            text_fn = f"{pfx}_text.txt"
            store.save_bytes(text_fn, full_text.encode("utf-8"), source="Open-Access Full-Text PDF Extraction", url=final_pdf_url, description=f"Extracted PDF text for {doi}: {title[:120]}", raw_http=False, derived_from=pdf_fn)
        csv_paths = (
            store._save_tables_csv(ext_tables, pfx, "Open-Access Full-Text PDF Table Extraction", final_pdf_url, lambda tbl: f"{doi} {tbl['label']}", derived_from=pdf_fn)
            if (save_tables_csv and ext_tables) else []
        )
        return {
            "identifier": ident, "doi": doi, "title": title, "blocked": False, "source_method": cand_method,
            "pdf_url": final_pdf_url, "pdf_file": pdf_fn, "text_file": text_fn, "n_pages": pdf_res["n_pages"],
            "scanned_pages": pdf_res["scanned_pages"], "ocr_used": pdf_res["ocr_used"], "ocr_pages": pdf_res["ocr_pages"],
            "ocr_errors": pdf_res.get("ocr_errors", []), "n_tables": len(ext_tables), "tables": ext_tables,
            "table_csvs": csv_paths, "table_candidate_rows": pdf_res["table_candidate_rows"], "n_figures": 0, "figures": [], "sections": {},
        }

    out_fail: dict[str, Any] = {"identifier": ident, "doi": doi, "title": title, "landing_url": landing_url, "blocked": False, "source_method": "unavailable", "n_tables": 0, "tables": [], "table_csvs": [], "n_figures": 0, "figures": [], "sections": {}}
    if last_err:
        out_fail["pdf_extract_error"] = last_err
    return out_fail


def crossref_verify_doi(store: Any, doi: str) -> dict[str, Any]:
    acq = _acq()
    raw_doi, clean_doi = doi.strip(), acq._normalize_doi(doi)
    if not clean_doi or store._is_blocked(raw_doi, clean_doi):
        return {"doi": raw_doi, "blocked": True}

    def _validate_cr(resp: Any) -> bool:
        try:
            doc = resp.json()
        except Exception:
            return True
        msg = doc.get("message") if isinstance(doc, Mapping) and isinstance(doc.get("message"), Mapping) else {}
        title = acq._clean_text(msg["title"][0]) if isinstance(msg.get("title"), list) and msg["title"] else ""
        authors = " ".join(str(a.get("family") or "") for a in (msg.get("author") or []) if isinstance(a, Mapping))
        return not store._is_blocked(raw_doi, clean_doi, title, authors)

    try:
        r = store.http_request("GET", f"https://api.crossref.org/works/{quote(clean_doi, safe='/')}", validate_resp=_validate_cr)
    except acq.BlindingBlockedError:
        return {"doi": raw_doi, "blocked": True}
    doc = r.json()
    msg = doc.get("message") if isinstance(doc, Mapping) and isinstance(doc.get("message"), Mapping) else {}
    title = acq._clean_text(msg["title"][0]) if isinstance(msg.get("title"), list) and msg["title"] else ""
    authors = " ".join(str(a.get("family") or "") for a in (msg.get("author") or []) if isinstance(a, Mapping))
    if store._is_blocked(raw_doi, clean_doi, title, authors):
        return {"doi": raw_doi, "blocked": True}
    year = next((parts[0] for k in ("published-print", "published-online", "issued") if isinstance(msg.get(k), Mapping) and (dp := msg[k].get("date-parts")) and isinstance(dp, list) and dp and isinstance(dp[0], list) and (parts := dp[0])), None)
    container = msg.get("container-title")
    journal = acq._clean_text(container[0]) if isinstance(container, list) and container else ""
    return {"doi": raw_doi, "title": title, "year": year, "journal": journal, "url": f"https://doi.org/{clean_doi}"}


__all__ = [
    "parse_jats_tables", "parse_jats_sections", "write_bibliography",
    "_parse_pubmed_efetch_xml", "_reconstruct_openalex_abstract", "_extract_openalex_work",
    "_ncbi_pubmed_search", "epmc_search", "epmc_fetch_fulltext_tables", "openalex_search",
    "unpaywall_lookup", "preprint_search", "scholarly_search", "fetch_oa_fulltext", "crossref_verify_doi",
]
