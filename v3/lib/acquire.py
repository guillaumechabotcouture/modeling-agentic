"""Disease-agnostic primary evidence acquisition, full-text table extraction, and manifest management.

Clean Python helpers for Stage 1 (ACQUIRE + EDA) with zero domain literals:
  - WHO Global Health Observatory (GHO) OData discovery & fetch
  - DHS Program REST API discovery & subnational/age/sex survey extraction
  - World Bank WDI indicator fetch
  - Europe PMC core search (XML-entity safe, zero '<' abstract truncation) + open-access fullTextXML
    <table-wrap> parser (with official NCBI PMC mirror fallback)
  - Layout-preserving PDF text & table extractor (via optional pypdf)
  - In-memory zero-mention blinding filter + SHA-256 manifest.json (both source_url & url)
  - Schema-valid bibliography.json writer ('papers' + numeric 'parameters')
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import re
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Sequence

import requests

USER_AGENT = "modeling-agentic-v3/3.0 (scientific-evidence-acquisition)"
DEFAULT_TIMEOUT = 30


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = html.unescape(str(s))
    s = re.sub(r"</?[A-Za-z][A-Za-z0-9:_-]*(?:\s+[^<>]*)?>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _http_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = 3,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_err}")


def parse_jats_tables(xml_text: str) -> list[dict[str, Any]]:
    """Extract all <table-wrap> tables from a JATS/PMC fullTextXML document.

    Handles colspan/rowspan cleanly and returns dicts with:
      table_id, label, caption, headers, rows, n_rows, n_cols, markdown
    """
    tables: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return tables

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def _elem_text(el: ET.Element | None) -> str:
        if el is None:
            return ""
        return _clean_text("".join(el.itertext()))

    for tw in root.iter():
        if _local(tw.tag) != "table-wrap":
            continue
        tid = tw.attrib.get("id") or f"table_{len(tables) + 1}"
        label = ""
        caption = ""
        for ch in tw:
            lt = _local(ch.tag)
            if lt == "label":
                label = _elem_text(ch)
            elif lt == "caption":
                caption = _elem_text(ch)

        table_el = None
        for sub in tw.iter():
            if _local(sub.tag) == "table":
                table_el = sub
                break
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
                txt = _elem_text(cell)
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
        if n_header_rows == 0:
            n_header_rows = 1
        if n_header_rows == 1:
            headers = grid_rows[0]
        else:
            headers = [
                " / ".join(dict.fromkeys(grid_rows[r][c] for r in range(n_header_rows) if grid_rows[r][c]))
                for c in range(max_cols)
            ]
        body = grid_rows[n_header_rows:]

        md_lines = [
            f"### {label}: {caption}".strip(": "),
            "| " + " | ".join(h.replace("|", "/") for h in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for r in body:
            md_lines.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |")

        tables.append({
            "table_id": tid,
            "label": label,
            "caption": caption,
            "headers": headers,
            "rows": body,
            "n_rows": len(body),
            "n_cols": max_cols,
            "markdown": "\n".join(md_lines),
        })
    return tables


def parse_jats_sections(xml_text: str, wanted: tuple[str, ...] = ("method", "result", "abstract")) -> dict[str, str]:
    """Extract clean text of key JATS sections (Methods, Results, Abstract) without '<' truncation."""
    out: dict[str, list[str]] = {}
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return {}

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def _collect_paras(node: ET.Element) -> list[str]:
        out_p: list[str] = []
        for ch in node:
            ct = _local(ch.tag)
            if ct in ("table-wrap", "fig", "ref-list"):
                continue
            if ct == "p":
                t = _clean_text("".join(ch.itertext()))
                if t:
                    out_p.append(t)
            elif ct == "sec":
                sub_t = next((c for c in ch if _local(c.tag) == "title"), None)
                if sub_t is not None:
                    st = _clean_text("".join(sub_t.itertext()))
                    if st:
                        out_p.append(f"[{st}]")
                out_p.extend(_collect_paras(ch))
        return out_p

    for el in root.iter():
        lt = _local(el.tag)
        if lt == "abstract":
            txt = _clean_text("".join(el.itertext()))
            if txt:
                out.setdefault("abstract", []).append(txt)
        elif lt == "sec":
            title_el = next((c for c in el if _local(c.tag) == "title"), None)
            title = _clean_text("".join(title_el.itertext())) if title_el is not None else ""
            sec_type = str(el.attrib.get("sec-type") or "").lower()
            tl = f"{title.lower()} {sec_type}"
            if any(w in tl for w in wanted):
                paras = _collect_paras(el)
                joined = "\n".join(p for p in paras if p)
                if joined:
                    out.setdefault(title or sec_type or "section", []).append(joined)
    return {k: "\n\n".join(v) for k, v in out.items()}


def extract_pdf_text_and_tables(pdf_path: str | Path, max_pages: int = 50) -> dict[str, Any]:
    """Extract layout-preserved text and numeric table lines from a local PDF via optional pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("pypdf is required for PDF extraction (pip install pypdf)") from exc

    reader = PdfReader(str(pdf_path))
    pages: list[dict[str, Any]] = []
    numeric_lines: list[dict[str, Any]] = []
    for i, page in enumerate(reader.pages[:max_pages], 1):
        try:
            txt = page.extract_text(extraction_mode="layout") or ""
        except TypeError:
            txt = page.extract_text() or ""
        pages.append({"page": i, "text": txt})
        for ln in txt.splitlines():
            s = ln.strip()
            if len(re.findall(r"\d+(?:\.\d+)?%?", s)) >= 2 and re.search(r"\s{2,}", s):
                cols = [c.strip() for c in re.split(r"\s{2,}", s) if c.strip()]
                if len(cols) >= 2:
                    numeric_lines.append({"page": i, "cols": cols})
    return {
        "path": str(pdf_path),
        "n_pages": len(reader.pages),
        "pages": pages,
        "table_candidate_rows": numeric_lines,
    }


_TEMPORAL_COL_RE = re.compile(r"(?:^|_)(?:year|yr|date|period|epi_?year)(?:$|_)", re.I)


_NON_OBSERVATION_TEMPORAL_TOKENS = (
    "birth",
    "dob",
    "publication",
    "published",
    "pub_year",
    "report_year",
    "access",
    "fetched",
    "updated",
    "created",
    "retrieved",
    "download",
    "modified",
)
_QUARTER_OR_YM_RE = re.compile(r"^\s*((?:19|20)\d{2})(?:[-/_\s]?[Qq]([1-4])|[-/](0?[1-9]|1[0-2]))\s*$")


def _match_temporal_cutoff(cell: Any, op: str, cutoff_year: int) -> tuple[bool, bool]:
    """Return `(matched_holdout, parsed_ok)` for a temporal observation cell against `op cutoff_year`."""
    from v3.holdout_seal import _match_rule  # lazy import to keep v3.lib standalone

    s = str(cell or "").strip()
    if not s:
        return False, True
    matched, parse_failed = _match_rule(s, op, int(cutoff_year))
    if not parse_failed:
        return matched, True
    mq = _QUARTER_OR_YM_RE.match(s)
    if mq:
        yr = int(mq.group(1))
        matched_q, _ = _match_rule(str(yr), op, int(cutoff_year))
        return matched_q, True
    return False, False


def strip_holdout_csv_text(
    raw_text: str,
    cutoff_year: int,
    *,
    op: str = ">=",
) -> tuple[str, int, list[str]]:
    """Strip rows whose temporal observation column matches `op cutoff_year` before previewing CSVs in Stage 1.

    Excludes non-observation metadata columns (e.g., `year_of_birth`, `publication_year`, `updated_date`)
    so valid training rows are never dropped, supports quarter/year-month labels (`2022-Q1`, `2022-03`),
    and fails closed by omitting any row whose observation temporal cell is non-empty yet unparseable.
    Returns `(filtered_csv_text, n_rows_stripped, matched_temporal_columns)`.
    """
    rows_all = list(csv.reader(raw_text.splitlines()))
    if not rows_all:
        return raw_text, 0, []
    header = rows_all[0]
    body = rows_all[1:]
    yr_idxs = [
        i for i, c in enumerate(header)
        if c
        and not any(tok in c.lower() for tok in _NON_OBSERVATION_TEMPORAL_TOKENS)
        and _TEMPORAL_COL_RE.search(c.strip())
    ]
    if not yr_idxs:
        return raw_text, 0, []
    kept: list[list[str]] = []
    n_stripped = 0
    for row in body:
        excluded = False
        for idx in yr_idxs:
            if idx < len(row):
                matched, parsed_ok = _match_temporal_cutoff(row[idx], op, int(cutoff_year))
                if matched or not parsed_ok:
                    excluded = True
                    break
        if excluded:
            n_stripped += 1
        else:
            kept.append(row)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(kept)
    return buf.getvalue(), n_stripped, [header[i] for i in yr_idxs]


class EvidenceStore:
    """Manages primary dataset downloads, in-memory blinding filters, and SHA-256 manifest.json."""

    def __init__(
        self,
        data_dir: str | Path = "/app/data_collected",
        *,
        exclude_title_regex: str | None = None,
        exclude_ids: Sequence[str] | None = None,
        blinding_note: str = "Excluded published modeling/cost-effectiveness studies per commission blinding rules.",
        search_cache_dir: str | Path | None = None,
        holdout_cutoff_year: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ws_tag = hashlib.sha256(str(self.data_dir.resolve()).encode("utf-8")).hexdigest()[:12]
        self.search_cache_dir = (
            Path(search_cache_dir)
            if search_cache_dir is not None
            else (Path(tempfile.gettempdir()) / f"v3_search_cache_{ws_tag}")
        )
        self.manifest_path = self.data_dir / "manifest.json"
        self.blinding_note = blinding_note
        if holdout_cutoff_year is None:
            env_co = os.environ.get("V3_HOLDOUT_CUTOFF_YEAR", "").strip()
            if env_co.isdigit():
                holdout_cutoff_year = int(env_co)
        self.holdout_cutoff_year = int(holdout_cutoff_year) if holdout_cutoff_year is not None else None
        self._exclude_re = re.compile(exclude_title_regex, re.I) if exclude_title_regex else None
        self._exclude_ids = tuple(str(x).strip().lower() for x in (exclude_ids or []) if str(x or "").strip())
        self._lock = threading.Lock()
        self._files: dict[str, dict[str, Any]] = {}
        if self.manifest_path.is_file():
            try:
                old = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                for item in (old.get("files") or old.get("datasets") or []):
                    if isinstance(item, dict) and item.get("filename"):
                        self._files[str(item["filename"])] = item
            except ValueError:
                pass

    def _is_blocked(self, *parts: Any) -> bool:
        if self._exclude_re is None and not self._exclude_ids:
            return False
        joined = " ".join(str(p or "") for p in parts if p)
        if not joined:
            return False
        if self._exclude_re is not None and self._exclude_re.search(joined):
            return True
        if self._exclude_ids:
            low = joined.lower()
            if any(eid in low for eid in self._exclude_ids):
                return True
        return False

    def _confine_path(self, filename: str) -> Path:
        if not filename or filename.strip() != filename:
            raise ValueError(f"Invalid filename: {filename!r}")
        p = Path(filename)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Filename must be relative to data_dir without '..': {filename!r}")
        root = self.data_dir.resolve()
        target = (root / p)
        # Refuse symlinks along any existing prefix or final path
        cur = root
        for part in p.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink inside data_dir: {cur}")
        resolved = target.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Path escapes data_dir: {filename!r}")
        return resolved

    def save_bytes(
        self,
        filename: str,
        content: bytes,
        *,
        source: str,
        url: str,
        description: str,
    ) -> Path:
        if self._is_blocked(filename, url, description):
            raise ValueError(f"Refused saving blinded/excluded source: {filename!r}")
        fp = self._confine_path(filename)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(content)
        rel_name = str(fp.relative_to(self.data_dir.resolve())).replace("\\", "/")
        rec = {
            "filename": rel_name,
            "source": source,
            "source_url": url,
            "url": url,
            "sha256": _sha256_bytes(content),
            "bytes": len(content),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "description": description,
        }
        with self._lock:
            self._files[rel_name] = rec
            self._flush_manifest()
        return fp

    def _flush_manifest(self) -> None:
        files = [self._files[k] for k in sorted(self._files)]
        doc = {
            "blinding": self.blinding_note,
            "n_files": len(files),
            "files": files,
            "datasets": files,
        }
        payload = json.dumps(doc, indent=2)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest_", suffix=".tmp", dir=str(self.manifest_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, self.manifest_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def preview_csv(
        self,
        filename: str,
        *,
        max_rows: int = 10,
        holdout_cutoff_year: int | None = None,
        op: str = ">=",
    ) -> dict[str, Any]:
        """Inspect schema and leading pre-holdout rows of a saved CSV without exposing post-cutoff holdout rows."""
        fp = self._confine_path(filename)
        raw_text = fp.read_text(encoding="utf-8", errors="replace")
        raw_rows = list(csv.reader(raw_text.splitlines()))
        total_body_rows = max(0, len(raw_rows) - 1)
        eff_cutoff = holdout_cutoff_year if holdout_cutoff_year is not None else self.holdout_cutoff_year
        n_withheld = 0
        temporal_cols: list[str] = []
        if eff_cutoff is not None:
            filtered_text, n_withheld, temporal_cols = strip_holdout_csv_text(raw_text, int(eff_cutoff), op=op)
            vis_rows = list(csv.reader(filtered_text.splitlines()))
        else:
            vis_rows = raw_rows
        header = vis_rows[0] if vis_rows else []
        body = vis_rows[1:] if len(vis_rows) > 1 else []
        sample = [dict(zip(header, row)) for row in body[: max(0, int(max_rows))]]
        return {
            "filename": str(fp.relative_to(self.data_dir.resolve())).replace("\\", "/"),
            "columns": header,
            "n_rows_total": total_body_rows,
            "n_rows_visible": len(body),
            "n_rows_withheld_post_cutoff": n_withheld,
            "holdout_cutoff_year": int(eff_cutoff) if eff_cutoff is not None else None,
            "temporal_columns_filtered": temporal_cols,
            "sample_rows": sample,
        }

    def fetch_url(
        self,
        url: str,
        filename: str,
        *,
        source: str,
        description: str,
        params: dict[str, Any] | None = None,
    ) -> Path:
        if self._is_blocked(url, description, filename):
            raise ValueError(f"Refused fetching blinded/excluded URL: {filename!r}")
        r = _http_get(url, params=params)
        if self._is_blocked(r.url):
            raise ValueError(f"Refused redirected blinded/excluded URL: {filename!r}")
        return self.save_bytes(filename, r.content, source=source, url=r.url, description=description)

    def who_gho_search(self, keyword: str, top: int = 25) -> list[dict[str, str]]:
        kw = keyword.replace("'", "''")
        url = "https://ghoapi.azureedge.net/api/Indicator"
        r = _http_get(url, params={"$filter": f"contains(IndicatorName,'{kw}')", "$top": str(top)})
        vals = (r.json() or {}).get("value") or []
        return [{"code": v.get("IndicatorCode", ""), "name": v.get("IndicatorName", "")} for v in vals]

    def who_gho_fetch(
        self,
        indicator_code: str,
        *,
        country_iso3: str | None = None,
        filename: str | None = None,
        description: str = "",
    ) -> list[dict[str, Any]]:
        url = f"https://ghoapi.azureedge.net/api/{indicator_code}"
        params = {"$filter": f"SpatialDim eq '{country_iso3}'"} if country_iso3 else None
        r = _http_get(url, params=params)
        fn = filename or _safe_filename(f"who_gho_{indicator_code}_{country_iso3 or 'ALL'}.json")
        self.save_bytes(
            fn,
            r.content,
            source="WHO Global Health Observatory OData API",
            url=r.url,
            description=description or f"WHO GHO indicator {indicator_code} ({country_iso3 or 'ALL'})",
        )
        return (r.json() or {}).get("value") or []

    def world_bank_fetch(
        self,
        iso3: str,
        indicator_code: str,
        *,
        filename: str | None = None,
        description: str = "",
    ) -> dict[int, float]:
        url = f"https://api.worldbank.org/v2/country/{iso3}/indicator/{indicator_code}"
        r = _http_get(url, params={"format": "json", "per_page": "1000"})
        fn = filename or _safe_filename(f"wb_{indicator_code}_{iso3}.json")
        self.save_bytes(
            fn,
            r.content,
            source="World Bank WDI API",
            url=r.url,
            description=description or f"World Bank {indicator_code} for {iso3}",
        )
        j = r.json()
        rows = j[1] if isinstance(j, list) and len(j) > 1 and isinstance(j[1], list) else []
        out: dict[int, float] = {}
        for row in rows:
            if row.get("value") is not None and row.get("date"):
                try:
                    out[int(row["date"])] = float(row["value"])
                except ValueError:
                    pass
        return out

    def dhs_search_indicators(self, keyword: str, max_results: int = 30) -> list[dict[str, str]]:
        r = _http_get(
            "https://api.dhsprogram.com/rest/dhs/indicators",
            params={"returnFields": "IndicatorId,Label,Definition", "perpage": "2000"},
        )
        kw = keyword.lower()
        hits = []
        for row in (r.json() or {}).get("Data") or []:
            lbl = str(row.get("Label") or "")
            defn = str(row.get("Definition") or "")
            if kw in lbl.lower() or kw in defn.lower():
                hits.append({"id": str(row.get("IndicatorId") or ""), "label": lbl})
                if len(hits) >= max_results:
                    break
        return hits

    def dhs_fetch(
        self,
        country_ids: str,
        indicator_ids: str,
        *,
        breakdown: str = "all",
        filename: str | None = None,
        description: str = "",
    ) -> list[dict[str, Any]]:
        url = "https://api.dhsprogram.com/rest/dhs/data"
        eff_breakdown = breakdown
        params = {
            "countryIds": country_ids,
            "indicatorIds": indicator_ids,
            "breakdown": eff_breakdown,
            "perPage": "1000",
        }
        r = _http_get(url, params=params)
        rows = (r.json() or {}).get("Data") or []
        if not rows and eff_breakdown == "subnational":
            eff_breakdown = "all"
            params["breakdown"] = eff_breakdown
            r = _http_get(url, params=params)
            rows = (r.json() or {}).get("Data") or []
        fn = filename or _safe_filename(f"dhs_{country_ids}_{indicator_ids}_{eff_breakdown}.json")
        self.save_bytes(
            fn,
            r.content,
            source="DHS Program Indicator API",
            url=r.url,
            description=description or f"DHS {indicator_ids} for {country_ids} ({eff_breakdown})",
        )
        return rows

    def hdx_search(
        self,
        query: str,
        *,
        rows: int = 15,
        save_filename: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query the Humanitarian Data Exchange (HDX) CKAN API for open tabular surveillance/operational datasets.

        Results are filtered in memory through blinding rules; optional `save_filename` is written strictly
        inside `search_cache_dir` (never inside `data_collected/`).
        """
        url = "https://data.humdata.org/api/3/action/package_search"
        r = _http_get(url, params={"q": query, "rows": str(rows)})
        raw_pkgs = ((r.json() or {}).get("result") or {}).get("results") or []
        cleaned: list[dict[str, Any]] = []
        for pkg in raw_pkgs:
            if not isinstance(pkg, dict):
                continue
            title = _clean_text(pkg.get("title"))
            notes_full = _clean_text(pkg.get("notes"))
            org = _clean_text((pkg.get("organization") or {}).get("title"))
            pkg_name = str(pkg.get("name") or "")
            if self._is_blocked(title, notes_full, org, pkg_name, pkg.get("id")):
                continue
            notes = notes_full[:600]
            resources: list[dict[str, Any]] = []
            for res in (pkg.get("resources") or []):
                if not isinstance(res, dict):
                    continue
                rurl = str(res.get("url") or res.get("download_url") or "").strip()
                rname = _clean_text(res.get("name"))
                if not rurl or self._is_blocked(rname, rurl, res.get("description")):
                    continue
                resources.append({
                    "name": rname,
                    "format": str(res.get("format") or "").upper(),
                    "url": rurl,
                    "last_modified": res.get("last_modified"),
                    "size": res.get("size"),
                })
            cleaned.append({
                "id": str(pkg.get("id") or ""),
                "name": pkg_name,
                "title": title,
                "organization": org,
                "dataset_date": str(pkg.get("dataset_date") or ""),
                "last_modified": pkg.get("metadata_modified"),
                "notes": notes,
                "resources": resources,
            })
        if save_filename:
            safe_q = "[redacted-query]" if self._is_blocked(query) else query
            payload = json.dumps({"query": safe_q, "n_kept": len(cleaned), "results": cleaned}, indent=2).encode("utf-8")
            self.search_cache_dir.mkdir(parents=True, exist_ok=True)
            (self.search_cache_dir / _safe_filename(Path(save_filename).name)).write_bytes(payload)
        return cleaned

    def zenodo_search(
        self,
        query: str,
        *,
        size: int = 15,
        record_type: str | None = "dataset",
        save_filename: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query the Zenodo REST API for open peer-reviewed datasets and supplementary archives.

        Results are filtered in memory through blinding rules; optional `save_filename` is written strictly
        inside `search_cache_dir` (never inside `data_collected/`).
        """
        url = "https://zenodo.org/api/records"
        params: dict[str, str] = {"q": query, "size": str(size)}
        if record_type:
            params["type"] = str(record_type)
        r = _http_get(url, params=params)
        raw_hits = ((r.json() or {}).get("hits") or {}).get("hits") or []
        cleaned: list[dict[str, Any]] = []
        for hit in raw_hits:
            if not isinstance(hit, dict):
                continue
            meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
            title = _clean_text(meta.get("title"))
            desc_full = _clean_text(meta.get("description"))
            doi = str(hit.get("doi") or meta.get("doi") or "")
            creators = "; ".join(
                _clean_text(c.get("name")) for c in (meta.get("creators") or []) if isinstance(c, dict)
            )
            if self._is_blocked(title, desc_full, creators, doi, hit.get("id")):
                continue
            desc = desc_full[:600]
            files: list[dict[str, Any]] = []
            for fobj in (hit.get("files") or []):
                if not isinstance(fobj, dict):
                    continue
                fkey = str(fobj.get("key") or "").strip()
                dl_url = str(((fobj.get("links") or {}).get("self")) or "").strip()
                if not dl_url or self._is_blocked(fkey, dl_url):
                    continue
                files.append({
                    "filename": fkey,
                    "size": fobj.get("size"),
                    "checksum": fobj.get("checksum"),
                    "url": dl_url,
                })
            cleaned.append({
                "id": str(hit.get("id") or ""),
                "doi": doi,
                "title": title,
                "creators": creators,
                "publication_date": str(meta.get("publication_date") or ""),
                "license": str(((meta.get("license") or {}).get("id")) or ""),
                "html_url": str(((hit.get("links") or {}).get("self_html")) or ((hit.get("links") or {}).get("html")) or ""),
                "description": desc,
                "files": files,
            })
        if save_filename:
            safe_q = "[redacted-query]" if self._is_blocked(query) else query
            payload = json.dumps({"query": safe_q, "n_kept": len(cleaned), "results": cleaned}, indent=2).encode("utf-8")
            self.search_cache_dir.mkdir(parents=True, exist_ok=True)
            (self.search_cache_dir / _safe_filename(Path(save_filename).name)).write_bytes(payload)
        return cleaned

    def epmc_search(
        self,
        query: str,
        *,
        page_size: int = 25,
        open_access_only: bool = False,
        save_filename: str | None = None,
        allow_data_dir_save: bool = False,
    ) -> list[dict[str, Any]]:
        q = f"({query}) AND OPEN_ACCESS:y AND HAS_FT:y" if open_access_only else query
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        r = _http_get(url, params={"query": q, "format": "json", "resultType": "core", "pageSize": str(page_size)})
        raw_results = ((r.json() or {}).get("resultList") or {}).get("result") or []

        cleaned: list[dict[str, Any]] = []
        for item in raw_results:
            title = _clean_text(item.get("title"))
            authors = _clean_text(item.get("authorString"))
            abstract = _clean_text(item.get("abstractText"))
            journal = _clean_text(
                (item.get("journalInfo") or {}).get("journal", {}).get("title") or item.get("journalTitle")
            )
            if self._is_blocked(
                title, authors, journal, abstract, item.get("pubYear"),
                item.get("pmid"), item.get("pmcid"), item.get("doi"),
            ):
                continue
            cleaned.append({
                "pmid": str(item.get("pmid") or ""),
                "pmcid": str(item.get("pmcid") or ""),
                "doi": str(item.get("doi") or ""),
                "title": title,
                "authors": authors,
                "year": item.get("pubYear"),
                "journal": journal,
                "is_open_access": str(item.get("isOpenAccess") or "") == "Y",
                "has_fulltext": bool(item.get("pmcid")),
                "abstract": abstract,
            })

        if save_filename:
            # Scrub query/URL provenance before saving if exclusion regex matches
            safe_q = "[redacted-query]" if self._is_blocked(q) else q
            safe_url = url if self._is_blocked(r.url) else r.url
            payload = json.dumps({"query": safe_q, "n_kept": len(cleaned), "results": cleaned}, indent=2).encode("utf-8")
            if allow_data_dir_save:
                self.save_bytes(
                    save_filename,
                    payload,
                    source="Europe PMC REST API (filtered primary literature)",
                    url=safe_url,
                    description=f"Europe PMC primary search ({len(cleaned)} records)",
                )
            else:
                # v3.5.1 Fix: Keep raw multi-hit search listings OUTSIDE data_collected/ (in search_cache_dir)
                # so uninspected search hits cannot pollute data_collected/ or trip blinding audits.
                self.search_cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = self.search_cache_dir / _safe_filename(Path(save_filename).name)
                cache_path.write_bytes(payload)
        return cleaned

    def epmc_fetch_fulltext_tables(
        self,
        pmcid: str,
        *,
        prefix: str | None = None,
        save_tables_csv: bool = True,
    ) -> dict[str, Any]:
        """Download open-access PMC fullTextXML and extract ALL <table-wrap> tables + Methods/Results text."""
        pmcid = pmcid.strip().upper()
        if not pmcid.startswith("PMC"):
            pmcid = "PMC" + pmcid
        if self._is_blocked(pmcid):
            return {"pmcid": pmcid, "blocked": True, "tables": [], "sections": {}}
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
        try:
            r = _http_get(url, timeout=15, retries=1)
        except Exception:
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            r = _http_get(url, params={"db": "pmc", "id": pmcid, "retmode": "xml"}, timeout=35, retries=2)
            url = r.url
        xml_text = r.text
        m_title = re.search(r"<article-title[^>]*>(.*?)</article-title>", xml_text, re.S | re.I)
        art_title = _clean_text(m_title.group(1)) if m_title else ""
        art_ids = [_clean_text(m) for m in re.findall(r"<article-id[^>]*>(.*?)</article-id>", xml_text, re.S | re.I)]
        surnames = [_clean_text(m) for m in re.findall(r"<surname[^>]*>(.*?)</surname>", xml_text[:25000], re.S | re.I)]
        if self._is_blocked(art_title, pmcid, " ".join(art_ids), " ".join(surnames)):
            return {"pmcid": pmcid, "blocked": True, "tables": [], "sections": {}}

        pfx = _safe_filename(prefix or f"epmc_ft_{pmcid}")
        self.save_bytes(
            f"{pfx}.xml",
            r.content,
            source="Europe PMC Open-Access Full-Text JATS XML",
            url=url,
            description=f"Full-text JATS XML for {pmcid}: {art_title[:120]}",
        )
        tables = parse_jats_tables(xml_text)
        sections = parse_jats_sections(xml_text)

        csv_paths: list[str] = []
        if save_tables_csv and tables:
            for i, tbl in enumerate(tables, 1):
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(tbl["headers"])
                w.writerows(tbl["rows"])
                tfn = f"{pfx}_table{i}.csv"
                self.save_bytes(
                    tfn,
                    buf.getvalue().encode("utf-8"),
                    source="Europe PMC Open-Access Full-Text Table Extraction",
                    url=url,
                    description=f"{pmcid} {tbl['label']}: {tbl['caption'][:120]}",
                )
                csv_paths.append(tfn)

        return {
            "pmcid": pmcid,
            "title": art_title,
            "n_tables": len(tables),
            "tables": tables,
            "table_csvs": csv_paths,
            "sections": sections,
        }

    def fetch_html_tables(
        self,
        url: str,
        *,
        prefix: str,
        source: str = "Open Public-Health HTML Report",
        save_tables_csv: bool = True,
        save_text: bool = True,
        max_text_chars: int = 80000,
    ) -> dict[str, Any]:
        """Fetch an open HTML report/bulletin (e.g., recent-year surveillance pages not yet indexed on PMC),
        apply in-memory blinding filters, and extract all structured HTML <table> elements into CSVs.
        """
        url = str(url).strip()
        if self._is_blocked(url):
            return {"url": url, "blocked": True, "n_tables": 0, "tables": [], "table_csvs": []}
        r = _http_get(url)
        html_text = r.text
        title, tables, body_text = parse_html_tables(html_text)
        if self._is_blocked(url, title):
            return {"url": url, "title": title, "blocked": True, "n_tables": 0, "tables": [], "table_csvs": []}

        pfx = _safe_filename(prefix)
        csv_paths: list[str] = []
        if save_tables_csv and tables:
            for i, tbl in enumerate(tables, 1):
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(tbl["headers"])
                w.writerows(tbl["rows"])
                tfn = f"{pfx}_table{i}.csv"
                self.save_bytes(
                    tfn,
                    buf.getvalue().encode("utf-8"),
                    source=f"{source} (HTML Table Extraction)",
                    url=url,
                    description=f"{title[:80]} — {tbl['label']}: {tbl['caption'][:100]}",
                )
                csv_paths.append(tfn)

        text_path: str | None = None
        if save_text and body_text:
            tfn = f"{pfx}_text.txt"
            self.save_bytes(
                tfn,
                body_text[:max_text_chars].encode("utf-8"),
                source=source,
                url=url,
                description=f"Extracted text for {title[:120]}",
            )
            text_path = tfn

        return {
            "url": url,
            "title": title,
            "n_tables": len(tables),
            "tables": tables,
            "table_csvs": csv_paths,
            "text_file": text_path,
        }

    def crossref_verify_doi(self, doi: str) -> dict[str, Any]:
        doi = doi.strip()
        if self._is_blocked(doi):
            return {"doi": doi, "blocked": True}
        url = f"https://api.crossref.org/works/{doi}"
        r = _http_get(url)
        msg = (r.json() or {}).get("message") or {}
        title = _clean_text((msg.get("title") or [""])[0])
        authors = " ".join(str(a.get("family") or "") for a in (msg.get("author") or []) if isinstance(a, dict))
        if self._is_blocked(doi, title, authors):
            return {"doi": doi, "blocked": True}
        year = None
        for k in ("published-print", "published-online", "issued"):
            parts = ((msg.get(k) or {}).get("date-parts") or [[]])[0]
            if parts:
                year = parts[0]
                break
        return {
            "doi": doi,
            "title": title,
            "year": year,
            "journal": _clean_text((msg.get("container-title") or [""])[0]),
            "url": f"https://doi.org/{doi}",
        }


class _HTMLTableAndTextParser(HTMLParser):
    """Stdlib HTML parser extracting structured <table> grids (with colspan) and clean article text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self._in_table = 0
        self._in_caption = False
        self._in_thead = False
        self._in_cell = False
        self._cell_is_th = False
        self._cell_colspan = 1
        self._cell_buf: list[str] = []
        self._caption_buf: list[str] = []
        self._cur_rows: list[tuple[bool, list[str]]] = []
        self._cur_row: list[str] = []
        self._cur_row_all_th = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = True
        elif t == "table":
            self._in_table += 1
            if self._in_table == 1:
                self._caption_buf = []
                self._cur_rows = []
        elif self._in_table == 1:
            if t == "caption":
                self._in_caption = True
            elif t == "thead":
                self._in_thead = True
            elif t == "tr":
                self._cur_row = []
                self._cur_row_all_th = True
            elif t in ("th", "td"):
                self._in_cell = True
                self._cell_is_th = (t == "th")
                if t == "td":
                    self._cur_row_all_th = False
                self._cell_buf = []
                ad = dict(attrs)
                try:
                    self._cell_colspan = max(1, min(int(ad.get("colspan") or 1), 20))
                except ValueError:
                    self._cell_colspan = 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = False
        elif t == "table" and self._in_table > 0:
            if self._in_table == 1 and self._cur_rows:
                cap = re.sub(r"\s+", " ", " ".join(self._caption_buf)).strip()
                hdr_rows = [r for is_h, r in self._cur_rows if is_h]
                body_rows = [r for is_h, r in self._cur_rows if not is_h]
                if not hdr_rows and body_rows:
                    hdr_rows, body_rows = [body_rows[0]], body_rows[1:]
                if hdr_rows and body_rows:
                    ncols = max(len(r) for r in hdr_rows + body_rows)
                    if ncols >= 2:
                        headers = [
                            " / ".join(
                                dict.fromkeys(
                                    r[c] for r in hdr_rows if c < len(r) and r[c]
                                )
                            ) or f"col_{c + 1}"
                            for c in range(ncols)
                        ]
                        norm_body = [r + [""] * (ncols - len(r)) for r in body_rows if any(x for x in r)]
                        if norm_body:
                            idx = len(self.tables) + 1
                            self.tables.append({
                                "label": f"Table {idx}",
                                "caption": cap,
                                "headers": headers,
                                "rows": norm_body,
                            })
            self._in_table -= 1
            self._in_thead = False
            self._in_caption = False
        elif self._in_table == 1:
            if t == "caption":
                self._in_caption = False
            elif t == "thead":
                self._in_thead = False
            elif t in ("th", "td") and self._in_cell:
                cell_txt = re.sub(r"\s+", " ", "".join(self._cell_buf)).strip()
                self._cur_row.extend([cell_txt] * self._cell_colspan)
                self._in_cell = False
            elif t == "tr" and self._cur_row:
                is_hdr = self._in_thead or self._cur_row_all_th
                self._cur_rows.append((is_hdr, self._cur_row))
                self._cur_row = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._in_table == 1 and self._in_caption:
            self._caption_buf.append(data)
        elif self._in_table == 1 and self._in_cell:
            self._cell_buf.append(data)
        elif self._in_table == 0:
            s = data.strip()
            if s:
                self.text_parts.append(s)


def parse_html_tables(html_text: str) -> tuple[str, list[dict[str, Any]], str]:
    """Parse an open HTML report into `(title, tables, clean_text)` using stdlib HTMLParser."""
    p = _HTMLTableAndTextParser()
    p.feed(html_text)
    p.close()
    title = re.sub(r"\s+", " ", "".join(p.title_parts)).strip()
    body = re.sub(r"\s+", " ", " ".join(p.text_parts)).strip()
    return title, p.tables, body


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

    def _keep(rec: dict[str, Any]) -> bool:
        if excl is None:
            return True
        return not bool(excl.search(json.dumps(rec, ensure_ascii=False)))

    clean_papers = [p for p in papers if isinstance(p, dict) and _keep(p)]
    clean_params = []
    for p in parameters:
        if not isinstance(p, dict) or not _keep(p):
            continue
        rec = dict(p)
        if rec.get("value") is None:
            for alt in ("point", "median", "mean", "estimate"):
                if rec.get(alt) is not None:
                    rec["value"] = rec[alt]
                    break
        clean_params.append(rec)
    doc: dict[str, Any] = {
        "papers": clean_papers,
        "parameters": clean_params,
    }
    if datasets is not None:
        doc["datasets"] = [d for d in datasets if isinstance(d, dict) and _keep(d)]
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return op
