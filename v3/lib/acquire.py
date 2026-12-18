"""Domain-agnostic primary evidence acquisition, resilient caching/failover, table extraction, blinding filter, and manifest management."""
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
from collections.abc import Mapping
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import requests

from v3.lib import acquire_cache
from v3.lib.acquire_cache import SSRFBlockedError, _assert_safe_fetch_url, _request_with_safe_redirects

USER_AGENT = "modeling-agentic-v3/3.0 (scientific-evidence-acquisition)"
DEFAULT_TIMEOUT = 30
WAYBACK_CDX_URL = "https://web.archive.org/cdx/search/cdx"
_TRANSIENT_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})
_WAYBACK_TRIGGER_STATUS = frozenset({403, 404, 429, 500, 502, 503, 504})
_WAYBACK_TS_RE = re.compile(r"/web/(\d{4,14})(?:[a-z_]*)/", re.I)

_CREDENTIAL_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization", "x-api-key", "x-auth-token"})
_CREDENTIAL_QUERY_KEYS = frozenset({"token", "api_key", "apikey", "key", "access_token", "sig", "signature", "auth", "password", "secret"})

_TEMPORAL_COL_RE = re.compile(r"(?:^|_)(?:year|yr|date|period|epi_?year)(?:$|_)", re.I)
_NON_OBSERVATION_TEMPORAL_TOKENS = (
    "birth", "dob", "publication", "published", "pub_year", "report_year",
    "access", "fetched", "updated", "created", "retrieved", "download", "modified",
)
_QUARTER_OR_YM_RE = re.compile(r"^\s*((?:19|20)\d{2})(?:[-/_\s]?[Qq]([1-4])|[-/](0?[1-9]|1[0-2]))\s*$")
_PDFIUM_LOCK = threading.Lock()


class BlindingBlockedError(ValueError):
    """Raised when a request, response, or save violates active commission blinding/exclusion rules."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = html.unescape(str(s))
    s = re.sub(r"</?[A-Za-z][A-Za-z0-9:_-]*(?:\s+[^<>]*)?>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _elem_text(el: ET.Element | None) -> str:
    return _clean_text("".join(el.itertext())) if el is not None else ""


def _normalize_doi(doi: str | None) -> str:
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(doi or "").strip(), flags=re.I)
    return re.sub(r"^doi:\s*", "", s, flags=re.I).strip()


def _normalize_before_date(before_date: str | None) -> str | None:
    if before_date is None:
        return None
    raw = str(before_date).strip()
    if not raw:
        return None
    digits = re.sub(r"\D+", "", raw)
    if len(digits) < 4:
        raise ValueError(f"Invalid before_date: {before_date!r}")
    return digits[:14]


def _wayback_url_ok_for_before_date(replay_url: str, before_date: str | None) -> bool:
    norm_before = _normalize_before_date(before_date)
    if not norm_before:
        return True
    m = _WAYBACK_TS_RE.search(str(replay_url or ""))
    if not m:
        return False
    ts = m.group(1)
    return len(ts) >= len(norm_before) and ts[: len(norm_before)] <= norm_before


def _append_query_params(url: str, params: Mapping[str, Any] | None) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    q_items = list(parse_qsl(parts.query, keep_blank_values=True))
    for k, v in params.items():
        if v is None:
            continue
        vals = v if isinstance(v, (list, tuple)) else (v,)
        q_items.extend((str(k), str(sub)) for sub in vals if sub is not None)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q_items), parts.fragment))


def _header_value(headers: Mapping[str, str] | None, name: str) -> str:
    target = name.lower()
    for k, v in (headers or {}).items():
        if str(k).lower() == target:
            return str(v)
    return ""


def _is_credentialed_request(
    url: str, params: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None,
) -> bool:
    """Return True if headers, URL userinfo, or query parameters carry credentials or private tokens."""
    if any(str(k).strip().lower() in _CREDENTIAL_HEADERS for k in (headers or {})):
        return True
    parts = urlsplit(str(url or "").strip())
    if "@" in parts.netloc:
        return True
    if any(str(k).strip().lower() in _CREDENTIAL_QUERY_KEYS for k, _ in parse_qsl(parts.query, keep_blank_values=True)):
        return True
    return any(str(k).strip().lower() in _CREDENTIAL_QUERY_KEYS for k in (params or {}))


def _wayback_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    out = {"User-Agent": USER_AGENT}
    if (acc := _header_value(headers, "accept").strip()):
        out["Accept"] = acc
    return out


def _serialize_for_blinding(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return bytes(obj).decode("utf-8", errors="ignore")
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:
        return str(obj)


def _tables_to_text(tables: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for tbl in tables:
        for fld in ("label", "caption"):
            if (val := str(tbl.get(fld) or "").strip()):
                parts.append(val)
        parts.extend(str(h) for h in (tbl.get("headers") or []) if h)
        for row in (tbl.get("rows") or []):
            parts.extend(str(c) for c in (row or []) if c)
    return " ".join(parts)


def _make_cache_key(
    method: str, url: str, params: Mapping[str, Any] | None = None, body: Any | None = None,
    *, body_kind: str = "", accept: str = "", cache_scope: str = "",
) -> str:
    return str(acquire_cache.make_cache_key(method, url, params=params, body=body, body_kind=body_kind, accept=accept, cache_scope=cache_scope))


def _resolve_cache(cache: Any | None) -> Any | None:
    return cache if cache is not None else acquire_cache.get_default_cache()


class _CachedResponse:
    """Lightweight requests-compatible response carrying cache and Wayback provenance flags."""

    def __init__(
        self, content: bytes, *, url: str, status_code: int = 200, headers: Mapping[str, str] | None = None,
        from_cache: bool = False, from_wayback: bool = False, cache_tier: str | None = None, encoding: str | None = None,
    ) -> None:
        self.content, self.url, self.status_code = bytes(content), str(url), int(status_code)
        self.headers: dict[str, str] = {str(k): str(v) for k, v in (headers or {}).items()}
        self.from_cache, self.from_wayback = bool(from_cache), bool(from_wayback)
        self.cache_tier = str(cache_tier or ("l1" if self.from_cache else "live"))
        self.encoding = encoding or "utf-8"

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    @property
    def text(self) -> str:
        try:
            return self.content.decode(self.encoding or "utf-8", errors="replace")
        except LookupError:
            return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error for url: {self.url}", response=self)  # type: ignore[arg-type]


def wayback_lookup(url: str, *, before_date: str | None = None, timeout: int = DEFAULT_TIMEOUT) -> str | None:
    """Query Internet Archive CDX API for the latest 200-OK snapshot URL (optionally <= before_date)."""
    norm_before = _normalize_before_date(before_date)
    cdx_params: dict[str, str] = {"url": str(url).strip(), "output": "json", "filter": "statuscode:200", "limit": "-1"}
    if norm_before:
        cdx_params["to"] = norm_before
    try:
        r = requests.request("GET", WAYBACK_CDX_URL, params=cdx_params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if int(r.status_code) != 200:
            return None
        rows = r.json()
    except Exception:
        return None
    if not isinstance(rows, list) or len(rows) < 2 or not isinstance(rows[-1], list):
        return None
    header = [str(c).strip().lower() for c in rows[0]] if isinstance(rows[0], list) else []
    snap = rows[-1]
    ts_idx = header.index("timestamp") if "timestamp" in header else (1 if len(snap) > 1 else 0)
    orig_idx = header.index("original") if "original" in header else (2 if len(snap) > 2 else -1)
    if ts_idx >= len(snap):
        return None
    ts = re.sub(r"\D+", "", str(snap[ts_idx] or ""))
    if len(ts) < 4 or (norm_before and (len(ts) < len(norm_before) or ts[: len(norm_before)] > norm_before)):
        return None
    orig = str(snap[orig_idx]).strip() if (0 <= orig_idx < len(snap) and snap[orig_idx]) else str(url).strip()
    return f"https://web.archive.org/web/{ts}id_/{orig}"


def _cache_put_ok(eff_cache: Any | None, cache_key: str | None, orig_url: str, resp: _CachedResponse) -> None:
    if eff_cache is None or cache_key is None or resp.status_code != 200 or not resp.content:
        return
    eff_cache.put(cache_key, resp.content, meta={
        "url": orig_url, "final_url": resp.url, "status_code": 200,
        "content_type": _header_value(resp.headers, "content-type"),
        "headers": resp.headers, "from_wayback": resp.from_wayback,
    })


def _http_request(
    method: str, url: str, *, params: dict[str, Any] | None = None, json_body: Any | None = None,
    data: Any | None = None, timeout: int = DEFAULT_TIMEOUT, retries: int = 3, headers: dict[str, str] | None = None,
    wayback_fallback: bool = False, before_date: str | None = None, use_cache: bool = True,
    force_refresh: bool = False, cache_ttl_s: int | None = None, cache: Any | None = None,
    validate_resp: Callable[[_CachedResponse], bool] | None = None,
) -> _CachedResponse:
    """Execute an HTTP request with L1/L2 caching, credential isolation, retry backoff, and optional Wayback failover."""
    _assert_safe_fetch_url(url)
    method_u, retries_n = str(method or "GET").strip().upper(), max(1, int(retries))
    norm_before = _normalize_before_date(before_date)
    if _is_credentialed_request(url, params, headers):
        use_cache, wayback_fallback = False, False

    body_for_key = json_body if json_body is not None else data
    body_kind = "json" if json_body is not None else ("form" if data is not None else "")
    accept = _header_value(headers, "accept")
    eff_cache = _resolve_cache(cache) if use_cache else None
    live_key = _make_cache_key(method_u, url, params=params, body=body_for_key, body_kind=body_kind, accept=accept, cache_scope="") if eff_cache is not None else None

    def _enforce_validate(resp: _CachedResponse) -> None:
        if validate_resp is not None and not validate_resp(resp):
            raise BlindingBlockedError(f"Response rejected by validator for url: {resp.url!r}")

    if use_cache and not force_refresh and eff_cache is not None and live_key is not None:
        hit = eff_cache.get(live_key, ttl_s=cache_ttl_s)
        if hit is not None:
            raw_bytes, meta = hit
            if raw_bytes and isinstance(meta, Mapping) and not bool(meta.get("from_wayback", False)):
                resp = _CachedResponse(
                    raw_bytes, url=str(meta.get("final_url") or meta.get("url") or url),
                    status_code=int(meta.get("status_code") or 200),
                    headers=meta.get("headers") if isinstance(meta.get("headers"), Mapping) else {},
                    from_cache=True, from_wayback=False, cache_tier=str(meta.get("_cache_tier") or "l1"),
                )
                _enforce_validate(resp)
                return resp

    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    last_err: Exception | None = None
    last_status: int | None = None

    for attempt in range(retries_n):
        try:
            r = _request_with_safe_redirects(requests.request, method_u, url, params=params, json_body=json_body, data=data, headers=hdrs, timeout=timeout)
            status = int(r.status_code)
            last_status = status
            if status in _TRANSIENT_HTTP_STATUS and attempt + 1 < retries_n:
                time.sleep(1.5 * (attempt + 1))
                continue
            if status >= 400:
                last_err = requests.HTTPError(f"{status} Error for url: {getattr(r, 'url', url)}", response=r)
                break
            resp = _CachedResponse(
                r.content, url=str(getattr(r, "url", None) or url), status_code=status,
                headers=dict(getattr(r, "headers", None) or {}), from_cache=False, from_wayback=False,
                encoding=getattr(r, "encoding", None),
            )
            _enforce_validate(resp)
            _cache_put_ok(eff_cache, live_key, url, resp)
            return resp
        except (BlindingBlockedError, SSRFBlockedError):
            raise
        except Exception as exc:
            last_err, last_status = exc, None
            if attempt + 1 < retries_n:
                time.sleep(1.5 * (attempt + 1))

    wb_eligible = (
        wayback_fallback and method_u == "GET"
        and (urlsplit(url).hostname or "").lower() != "web.archive.org"
        and (last_status is None or last_status in _WAYBACK_TRIGGER_STATUS or last_status >= 500)
    )
    if wb_eligible:
        wb_scope = f"wayback:{norm_before or 'latest'}"
        wb_key = _make_cache_key(method_u, url, params=params, body=body_for_key, body_kind=body_kind, accept=accept, cache_scope=wb_scope) if eff_cache is not None else None
        if use_cache and not force_refresh and eff_cache is not None and wb_key is not None:
            wb_hit = eff_cache.get(wb_key, ttl_s=cache_ttl_s)
            if wb_hit is not None:
                raw_bytes, meta = wb_hit
                if raw_bytes and isinstance(meta, Mapping) and bool(meta.get("from_wayback", False)):
                    wb_final = str(meta.get("final_url") or meta.get("url") or url)
                    if _wayback_url_ok_for_before_date(wb_final, norm_before):
                        resp = _CachedResponse(
                            raw_bytes, url=wb_final, status_code=int(meta.get("status_code") or 200),
                            headers=meta.get("headers") if isinstance(meta.get("headers"), Mapping) else {},
                            from_cache=True, from_wayback=True, cache_tier=str(meta.get("_cache_tier") or "l1"),
                        )
                        _enforce_validate(resp)
                        return resp
        wb_url = wayback_lookup(_append_query_params(url, params), before_date=norm_before, timeout=timeout)
        if wb_url:
            try:
                wb_r = _request_with_safe_redirects(requests.request, "GET", wb_url, headers=_wayback_headers(headers), timeout=timeout)
                wb_final = str(getattr(wb_r, "url", None) or wb_url)
                if int(wb_r.status_code) == 200 and wb_r.content and _wayback_url_ok_for_before_date(wb_final, norm_before):
                    resp = _CachedResponse(
                        wb_r.content, url=wb_final, status_code=200,
                        headers=dict(getattr(wb_r, "headers", None) or {}),
                        from_cache=False, from_wayback=True, encoding=getattr(wb_r, "encoding", None),
                    )
                    _enforce_validate(resp)
                    _cache_put_ok(eff_cache, wb_key, url, resp)
                    return resp
            except (BlindingBlockedError, SSRFBlockedError):
                raise
            except Exception:
                pass

    raise RuntimeError(f"{method_u} {url} failed after {retries_n} attempts: {last_err}")


def _http_get(url: str, **kwargs: Any) -> _CachedResponse:
    return _http_request("GET", url, **kwargs)


def _http_post(url: str, **kwargs: Any) -> _CachedResponse:
    kwargs.pop("wayback_fallback", None)
    return _http_request("POST", url, wayback_fallback=False, **kwargs)


_ORIG_HTTP_GET = _http_get
_ORIG_HTTP_POST = _http_post


def _safe_close(obj: Any) -> None:
    if obj is not None and hasattr(obj, "close"):
        try:
            obj.close()
        except Exception:
            pass


def _ocr_pdf_pages(
    pdf_path: str | Path, page_numbers: Sequence[int], *, errors: list[str] | None = None,
) -> dict[int, str]:
    """Run thread-safe optional OCR on scanned PDF pages via pytesseract + (pypdfium2 -> pdf2image fallback)."""
    pending = list(dict.fromkeys(int(p) for p in page_numbers if int(p) >= 1))
    if not pending:
        return {}
    try:
        import pytesseract  # type: ignore[import-not-found]
    except ImportError:
        return {}

    tess_nf = getattr(pytesseract, "TesseractNotFoundError", None)
    is_tess_missing = lambda exc: bool(tess_nf is not None and isinstance(exc, tess_nf))
    rec_err = lambda msg: errors.append(msg) if errors is not None else None
    results: dict[int, str] = {}
    tess_missing = False

    try:
        import pypdfium2  # type: ignore[import-not-found]
    except ImportError:
        pypdfium2 = None

    if pypdfium2 is not None:
        rendered: list[tuple[int, Any]] = []
        with _PDFIUM_LOCK:
            doc = None
            try:
                doc = pypdfium2.PdfDocument(str(pdf_path))
                n_doc = len(doc)
                for pno in pending:
                    if not (1 <= pno <= n_doc):
                        continue
                    page = bitmap = None
                    try:
                        page = doc[pno - 1]
                        bitmap = page.render(scale=2.0)
                        pil_img = bitmap.to_pil()
                        rendered.append((pno, pil_img.copy() if hasattr(pil_img, "copy") else pil_img))
                    except Exception as exc:
                        rec_err(f"pypdfium2 render page {pno}: {type(exc).__name__}: {exc}")
                    finally:
                        _safe_close(bitmap)
                        _safe_close(page)
            except Exception as exc:
                rec_err(f"pypdfium2 open: {type(exc).__name__}: {exc}")
            finally:
                _safe_close(doc)

        for pno, pil_img in rendered:
            try:
                if (txt := str(pytesseract.image_to_string(pil_img) or "")).strip():
                    results[pno] = txt
            except Exception as exc:
                rec_err(f"pytesseract page {pno}: {type(exc).__name__}: {exc}")
                if is_tess_missing(exc):
                    tess_missing = True
                    break

    remaining = [pno for pno in pending if pno not in results]
    if remaining and not tess_missing:
        try:
            import pdf2image  # type: ignore[import-not-found]
        except ImportError:
            pdf2image = None
        if pdf2image is not None:
            for pno in remaining:
                try:
                    imgs = pdf2image.convert_from_path(str(pdf_path), first_page=pno, last_page=pno)
                    if imgs and (txt := str(pytesseract.image_to_string(imgs[0]) or "")).strip():
                        results[pno] = txt
                except Exception as exc:
                    rec_err(f"pdf2image page {pno}: {type(exc).__name__}: {exc}")
                    if is_tess_missing(exc):
                        break
    return results


def extract_pdf_text_and_tables(
    pdf_path: str | Path, max_pages: int = 50, *, enable_ocr: bool = True,
    scanned_char_threshold: int = 40, max_ocr_pages: int = 20,
) -> dict[str, Any]:
    """Extract layout text, bounding-box tables (pdfplumber -> pypdf), and thread-safe scanned-page OCR."""
    if int(max_pages) < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages!r}")
    if int(max_ocr_pages) < 0:
        raise ValueError(f"max_ocr_pages must be >= 0, got {max_ocr_pages!r}")

    pages: list[dict[str, Any]] = []
    extracted_tables: list[dict[str, Any]] = []
    n_pages, used_pdfplumber = 0, False
    try:
        import pdfplumber  # type: ignore[import-not-found]
    except ImportError:
        pdfplumber = None

    if pdfplumber is not None:
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                n_pages = len(pdf.pages)
                for i, page in enumerate(pdf.pages[: int(max_pages)], 1):
                    try:
                        txt = page.extract_text(layout=True) or ""
                    except TypeError:
                        txt = page.extract_text() or ""
                    pages.append({"page": i, "text": txt})
                    for raw_tbl in (page.extract_tables() or []):
                        cleaned = [[_clean_text(c) for c in row] for row in (raw_tbl or []) if row and any(c is not None and str(c).strip() for c in row)]
                        if len(cleaned) >= 2 and (ncols := max(len(r) for r in cleaned)) >= 2:
                            extracted_tables.append({
                                "page": i, "label": f"PDF Page {i} Table {len(extracted_tables) + 1}",
                                "caption": f"Page {i} extracted table", "headers": cleaned[0] + [""] * (ncols - len(cleaned[0])),
                                "rows": [r + [""] * (ncols - len(r)) for r in cleaned[1:]], "n_rows": len(cleaned) - 1, "n_cols": ncols,
                            })
            used_pdfplumber = True
        except Exception:
            pages, extracted_tables, n_pages, used_pdfplumber = [], [], 0, False

    if not used_pdfplumber:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("pdfplumber or pypdf is required for PDF extraction (pip install pdfplumber pypdf)") from exc
        reader = PdfReader(str(pdf_path))
        n_pages = len(reader.pages)
        for i, page in enumerate(reader.pages[: int(max_pages)], 1):
            try:
                txt = page.extract_text(extraction_mode="layout") or ""
            except TypeError:
                txt = page.extract_text() or ""
            pages.append({"page": i, "text": txt})

    scanned_pages = [p["page"] for p in pages if len(str(p.get("text") or "").strip()) < int(scanned_char_threshold)]
    ocr_pages, ocr_errors = [], []
    ocr_targets = scanned_pages[: int(max_ocr_pages)]
    if ocr_targets and enable_ocr:
        try:
            ocr_map = _ocr_pdf_pages(pdf_path, ocr_targets, errors=ocr_errors)
        except TypeError:
            ocr_map = _ocr_pdf_pages(pdf_path, ocr_targets)
        if ocr_map:
            by_num = {p["page"]: p for p in pages}
            for pno in ocr_targets:
                if pno in ocr_map and ocr_map[pno].strip():
                    by_num[pno]["text"], by_num[pno]["ocr"] = ocr_map[pno], True
                    ocr_pages.append(pno)

    numeric_lines = [
        {"page": p["page"], "cols": cols}
        for p in pages for ln in str(p.get("text") or "").splitlines()
        if (s := ln.strip()) and len(re.findall(r"\d+(?:\.\d+)?%?", s)) >= 2 and re.search(r"\s{2,}", s)
        and len(cols := [c.strip() for c in re.split(r"\s{2,}", s) if c.strip()]) >= 2
    ]
    return {
        "path": str(pdf_path), "n_pages": n_pages, "pages": pages, "table_candidate_rows": numeric_lines,
        "extracted_tables": extracted_tables, "scanned_pages": scanned_pages,
        "ocr_used": bool(ocr_pages), "ocr_pages": ocr_pages, "ocr_errors": ocr_errors,
    }


def _match_temporal_cutoff(cell: Any, op: str, cutoff_year: int) -> tuple[bool, bool]:
    """Return `(matched_holdout, parsed_ok)` for a temporal observation cell against `op cutoff_year`."""
    from v3.holdout_seal import _match_rule

    s = str(cell or "").strip()
    if not s:
        return False, True
    matched, parse_failed = _match_rule(s, op, int(cutoff_year))
    if not parse_failed:
        return matched, True
    if (mq := _QUARTER_OR_YM_RE.match(s)):
        return _match_rule(str(int(mq.group(1))), op, int(cutoff_year))[0], True
    return False, False


def strip_holdout_csv_text(raw_text: str, cutoff_year: int, *, op: str = ">=") -> tuple[str, int, list[str]]:
    """Strip rows matching `op cutoff_year` on temporal observation columns (fail-closed on unparseable cells)."""
    rows_all = list(csv.reader(raw_text.splitlines()))
    if not rows_all:
        return raw_text, 0, []
    header, body = rows_all[0], rows_all[1:]
    yr_idxs = [i for i, c in enumerate(header) if c and not any(tok in c.lower() for tok in _NON_OBSERVATION_TEMPORAL_TOKENS) and _TEMPORAL_COL_RE.search(c.strip())]
    if not yr_idxs:
        return raw_text, 0, []
    kept, n_stripped = [], 0
    for row in body:
        if any((m or not ok) for idx in yr_idxs if idx < len(row) for m, ok in (_match_temporal_cutoff(row[idx], op, int(cutoff_year)),)):
            n_stripped += 1
        else:
            kept.append(row)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(kept)
    return buf.getvalue(), n_stripped, [header[i] for i in yr_idxs]


class EvidenceStore:
    """Manages primary dataset downloads, HTTP caching/failover, in-memory blinding filters, and atomic SHA-256 manifest.json."""

    def __init__(
        self, data_dir: str | Path = "/app/data_collected", *, exclude_title_regex: str | None = None,
        exclude_ids: Sequence[str] | None = None,
        blinding_note: str = "Excluded published modeling/cost-effectiveness studies per commission blinding rules.",
        search_cache_dir: str | Path | None = None, holdout_cutoff_year: int | None = None,
        cache: Any | None = None, cache_mode: str | None = None, cache_dir: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ws_tag = hashlib.sha256(str(self.data_dir.resolve()).encode("utf-8")).hexdigest()[:12]
        self.search_cache_dir = Path(search_cache_dir) if search_cache_dir is not None else (Path(tempfile.gettempdir()) / f"v3_search_cache_{ws_tag}")
        self.manifest_path = self.data_dir / "manifest.json"
        self.blinding_note = blinding_note
        if holdout_cutoff_year is None and (env_co := os.environ.get("V3_HOLDOUT_CUTOFF_YEAR", "").strip()).isdigit():
            holdout_cutoff_year = int(env_co)
        self.holdout_cutoff_year = int(holdout_cutoff_year) if holdout_cutoff_year is not None else None
        self._exclude_re = re.compile(exclude_title_regex, re.I) if exclude_title_regex else None
        self._exclude_ids = tuple(str(x).strip().lower() for x in (exclude_ids or []) if str(x or "").strip())
        self._lock = threading.Lock()
        self._files: dict[str, dict[str, Any]] = {}
        self.cache = (
            cache if cache is not None else (
                acquire_cache.AcquireCache(cache_dir=cache_dir, mode=cache_mode)
                if (cache_mode is not None or cache_dir is not None) else acquire_cache.get_default_cache()
            )
        )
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
        low = joined.lower()
        return bool(self._exclude_ids and any(eid in low for eid in self._exclude_ids))

    def _is_record_blocked(self, rec: Mapping[str, Any], *extra: Any) -> bool:
        return self._is_blocked(
            rec.get("title"), rec.get("authors"), rec.get("journal"), rec.get("abstract"),
            rec.get("year"), rec.get("pmid"), rec.get("pmcid"), rec.get("doi"),
            rec.get("oa_url"), rec.get("pdf_url"), rec.get("openalex_id"), *extra,
        )

    def _confine_path(self, filename: str) -> Path:
        if not filename or filename.strip() != filename:
            raise ValueError(f"Invalid filename: {filename!r}")
        p = Path(filename)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Filename must be relative to data_dir without '..': {filename!r}")
        root = self.data_dir.resolve()
        cur = root
        for part in p.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink inside data_dir: {cur}")
        resolved = (root / p).resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Path escapes data_dir: {filename!r}")
        return resolved

    def save_bytes(
        self, filename: str, content: bytes, *, source: str, url: str, description: str,
        raw_http: bool = True, http_method: str = "GET", derived_from: str | None = None,
        from_cache: bool | None = None, cache_tier: str | None = None, from_wayback: bool | None = None,
    ) -> Path:
        if self._is_blocked(filename, url, description):
            raise BlindingBlockedError(f"Refused saving blinded/excluded source: {filename!r}")
        fp = self._confine_path(filename)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(content)
        rel_name = str(fp.relative_to(self.data_dir.resolve())).replace("\\", "/")
        rec: dict[str, Any] = {
            "filename": rel_name, "source": source, "source_url": url, "url": url,
            "sha256": _sha256_bytes(content), "bytes": len(content),
            "retrieved_at": datetime.now(timezone.utc).isoformat(), "description": description,
            "raw_http": bool(raw_http), "http_method": str(http_method or "GET").upper(),
        }
        rec.update({k: v for k, v in (("derived_from", None if derived_from is None else str(derived_from)), ("from_cache", None if from_cache is None else bool(from_cache)), ("cache_tier", str(cache_tier) if cache_tier else None), ("from_wayback", None if from_wayback is None else bool(from_wayback))) if v is not None})
        with self._lock:
            self._files[rel_name] = rec
            self._flush_manifest()
        return fp

    def _remove_saved_file(self, fp: Path) -> None:
        try:
            fp.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            rel_name = str(fp.resolve().relative_to(self.data_dir.resolve())).replace("\\", "/")
        except ValueError:
            rel_name = fp.name
        with self._lock:
            if rel_name in self._files:
                del self._files[rel_name]
                self._flush_manifest()

    def _flush_manifest(self) -> None:
        files = [self._files[k] for k in sorted(self._files)]
        payload = json.dumps({"blinding": self.blinding_note, "n_files": len(files), "files": files, "datasets": files}, indent=2)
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

    def _write_search_cache(self, save_filename: str, query: str, cleaned: list[dict[str, Any]]) -> bytes:
        safe_q = "[redacted-query]" if self._is_blocked(query) else query
        payload = json.dumps({"query": safe_q, "n_kept": len(cleaned), "results": cleaned}, indent=2).encode("utf-8")
        self.search_cache_dir.mkdir(parents=True, exist_ok=True)
        (self.search_cache_dir / _safe_filename(Path(save_filename).name)).write_bytes(payload)
        return payload

    def _save_tables_csv(
        self, tables: list[dict[str, Any]], pfx: str, source: str, url: str,
        desc_fn: Callable[[dict[str, Any]], str], *, derived_from: str | None = None,
    ) -> list[str]:
        csv_paths: list[str] = []
        for i, tbl in enumerate(tables, 1):
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(tbl["headers"])
            w.writerows(tbl["rows"])
            tfn = f"{pfx}_table{i}.csv"
            self.save_bytes(tfn, buf.getvalue().encode("utf-8"), source=source, url=url, description=desc_fn(tbl), raw_http=False, derived_from=derived_from)
            csv_paths.append(tfn)
        return csv_paths

    def http_request(
        self, method: str, url: str, *, params: dict[str, Any] | None = None, json_body: Any | None = None,
        data: Any | None = None, timeout: int = DEFAULT_TIMEOUT, retries: int = 3, headers: dict[str, str] | None = None,
        wayback_fallback: bool = False, before_date: str | None = None, use_cache: bool = True,
        force_refresh: bool = False, cache_ttl_s: int | None = None, cache: Any | None = None,
        validate_resp: Callable[[_CachedResponse], bool] | None = None, _ignore_query_in_resp_url: bool = False,
    ) -> Any:
        """Blinding-checked HTTP request backed by self.cache, retry backoff, and optional Wayback failover."""
        pre_parts: list[Any] = [url, unquote(str(url)), _serialize_for_blinding(json_body), _serialize_for_blinding(data)]
        if not _ignore_query_in_resp_url:
            full_req = _append_query_params(url, params)
            pre_parts.extend([full_req, unquote(full_req), _serialize_for_blinding(params)])
        if self._is_blocked(*pre_parts):
            raise BlindingBlockedError(f"Refused fetching blinded/excluded URL: {url!r}")

        def _validate(resp: _CachedResponse) -> bool:
            resp_url = getattr(resp, "url", None)
            if resp_url:
                check_url = str(resp_url).split("?", 1)[0] if _ignore_query_in_resp_url else str(resp_url)
                if self._is_blocked(check_url, unquote(check_url)):
                    raise BlindingBlockedError(f"Refused redirected/cached blinded/excluded URL: {resp_url!r}")
            return True if validate_resp is None else bool(validate_resp(resp))

        method_u = str(method or "GET").strip().upper()
        eff_cache = cache if cache is not None else self.cache
        req_kw: dict[str, Any] = dict(
            params=params, json_body=json_body, data=data, timeout=timeout, retries=retries, headers=headers,
            wayback_fallback=wayback_fallback, before_date=before_date, use_cache=use_cache, force_refresh=force_refresh,
            cache_ttl_s=cache_ttl_s, cache=eff_cache, validate_resp=_validate,
        )
        if method_u == "GET" and _http_get is not _ORIG_HTTP_GET:
            r = _http_get(url, **req_kw); _validate(r)
        elif method_u == "POST" and _http_post is not _ORIG_HTTP_POST:
            r = _http_post(url, **req_kw); _validate(r)
        else:
            r = _http_request(method_u, url, **req_kw)
        acquire_cache.record_http_cache_event(self.search_cache_dir, r, eff_cache=eff_cache)
        return r

    def preview_csv(
        self, filename: str, *, max_rows: int = 10, holdout_cutoff_year: int | None = None, cutoff_year: int | None = None, op: str = ">=",
    ) -> dict[str, Any]:
        """Inspect schema and leading pre-holdout rows of a saved CSV without exposing post-cutoff holdout rows."""
        if holdout_cutoff_year is not None and cutoff_year is not None and int(holdout_cutoff_year) != int(cutoff_year):
            raise ValueError(f"Conflicting holdout_cutoff_year={holdout_cutoff_year} and cutoff_year={cutoff_year}")
        fp = self._confine_path(filename)
        raw_text = fp.read_text(encoding="utf-8", errors="replace")
        raw_rows = list(csv.reader(raw_text.splitlines()))
        eff_cutoff = holdout_cutoff_year if holdout_cutoff_year is not None else (cutoff_year if cutoff_year is not None else self.holdout_cutoff_year)
        n_withheld, temporal_cols = 0, []
        if eff_cutoff is not None:
            filtered_text, n_withheld, temporal_cols = strip_holdout_csv_text(raw_text, int(eff_cutoff), op=op)
            vis_rows = list(csv.reader(filtered_text.splitlines()))
        else:
            vis_rows = raw_rows
        header, body = (vis_rows[0] if vis_rows else []), (vis_rows[1:] if len(vis_rows) > 1 else [])
        return {
            "filename": str(fp.relative_to(self.data_dir.resolve())).replace("\\", "/"),
            "columns": header, "n_rows_total": max(0, len(raw_rows) - 1), "n_rows_visible": len(body),
            "n_rows_withheld_post_cutoff": n_withheld,
            "holdout_cutoff_year": int(eff_cutoff) if eff_cutoff is not None else None,
            "temporal_columns_filtered": temporal_cols,
            "sample_rows": [dict(zip(header, row)) for row in body[: max(0, int(max_rows))]],
        }

    def fetch_url(
        self, url: str, filename: str, *, source: str, description: str, params: dict[str, Any] | None = None,
        wayback_fallback: bool = True, before_date: str | None = None, use_cache: bool = True,
        force_refresh: bool = False, headers: dict[str, str] | None = None,
    ) -> Path:
        if self._is_blocked(url, description, filename):
            raise BlindingBlockedError(f"Refused fetching blinded/excluded URL: {filename!r}")
        r = self.http_request(
            "GET", url, params=params, headers=headers, wayback_fallback=wayback_fallback,
            before_date=before_date, use_cache=use_cache, force_refresh=force_refresh,
        )
        resp_url = str(getattr(r, "url", None) or url)
        if self._is_blocked(resp_url, unquote(resp_url)):
            raise BlindingBlockedError(f"Refused redirected blinded/excluded URL: {filename!r}")
        fc = bool(getattr(r, "from_cache", False))
        return self.save_bytes(filename, r.content, source=source, url=resp_url, description=description, raw_http=True, from_cache=fc, cache_tier=str(getattr(r, "cache_tier", "") or ("l1" if fc else "live")), from_wayback=bool(getattr(r, "from_wayback", False)))

    def _process_html_document(
        self, html_text: str, *, url: str, final_url: str, prefix: str, source: str, table_source: str,
        text_desc_prefix: str, save_tables_csv: bool, save_text: bool, max_text_chars: int, extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        title, tables, body_text = parse_html_tables(html_text)
        if self._is_blocked(url, final_url, title, body_text, _tables_to_text(tables), prefix):
            raise BlindingBlockedError(f"Refused blinded/excluded HTML document: {url!r}")
        pfx = _safe_filename(prefix)
        csv_paths = self._save_tables_csv(tables, pfx, table_source, final_url, lambda tbl: f"{title[:80]} — {tbl['label']}: {tbl['caption'][:100]}") if (save_tables_csv and tables) else []
        text_path: str | None = None
        if save_text and body_text:
            text_path, ex = f"{pfx}_text.txt", (extra or {})
            self.save_bytes(text_path, body_text[:max_text_chars].encode("utf-8"), source=source, url=final_url, description=f"{text_desc_prefix} {title[:120]}".strip(), raw_http=False, from_cache=(bool(ex["from_cache"]) if "from_cache" in ex else None), cache_tier=(str(ex.get("cache_tier") or "") or None), from_wayback=(bool(ex["from_wayback"]) if "from_wayback" in ex else None))
        return {"url": url, "final_url": final_url, "title": title, "n_tables": len(tables), "tables": tables, "table_csvs": csv_paths, "text_file": text_path, **(extra or {})}

    def fetch_html_tables(
        self, url: str, *, prefix: str, source: str = "Open Public-Health HTML Report",
        save_tables_csv: bool = True, save_text: bool = True, max_text_chars: int = 80000,
        wayback_fallback: bool = True, before_date: str | None = None, use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch an open HTML report (with caching + Wayback failover), apply blinding filters, and extract HTML <table> grids."""
        url = str(url).strip()
        if self._is_blocked(url, prefix):
            return {"url": url, "blocked": True, "n_tables": 0, "tables": [], "table_csvs": []}

        def _validate_html(resp: _CachedResponse) -> bool:
            f_url = str(getattr(resp, "url", None) or url)
            title, tables, body_text = parse_html_tables(resp.text)
            return not self._is_blocked(url, f_url, title, body_text, _tables_to_text(tables), prefix)

        try:
            r = self.http_request("GET", url, wayback_fallback=wayback_fallback, before_date=before_date, use_cache=use_cache, validate_resp=_validate_html)
            return self._process_html_document(
                r.text, url=url, final_url=str(getattr(r, "url", None) or url), prefix=prefix, source=source,
                table_source=f"{source} (HTML Table Extraction)", text_desc_prefix="Extracted text for",
                save_tables_csv=save_tables_csv, save_text=save_text, max_text_chars=max_text_chars,
                extra={"from_cache": bool(getattr(r, "from_cache", False)), "cache_tier": str(getattr(r, "cache_tier", "") or ("l1" if getattr(r, "from_cache", False) else "live")), "from_wayback": bool(getattr(r, "from_wayback", False))},
            )
        except BlindingBlockedError:
            return {"url": url, "blocked": True, "n_tables": 0, "tables": [], "table_csvs": []}

    def fetch_js_rendered(
        self, url: str, *, prefix: str, source: str = "JS-Rendered Public-Health Portal",
        wait_ms: int = 2500, save_tables_csv: bool = True, save_text: bool = True,
        max_text_chars: int = 80000, wayback_fallback: bool = True, before_date: str | None = None,
    ) -> dict[str, Any]:
        """Render a JS-driven page via optional Playwright Chromium, falling back gracefully to fetch_html_tables."""
        url = str(url).strip()
        if self._is_blocked(url, prefix):
            return {"url": url, "blocked": True, "js_rendered": False, "n_tables": 0, "tables": [], "table_csvs": []}

        fallback_reason: str | None = None
        try:
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        except ImportError:
            fallback_reason, sync_playwright = "playwright_not_installed", None

        html_text, final_url = None, url
        if sync_playwright is not None:
            try:
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True)
                    try:
                        page = browser.new_page(user_agent=USER_AGENT)
                        page.goto(url, wait_until="domcontentloaded", timeout=DEFAULT_TIMEOUT * 1000)
                        if wait_ms > 0:
                            page.wait_for_timeout(int(wait_ms))
                        final_url, html_text = str(page.url or url), page.content()
                    finally:
                        browser.close()
            except BlindingBlockedError:
                raise
            except Exception as exc:
                fallback_reason = f"playwright_error: {type(exc).__name__}: {exc}"

        if html_text is not None:
            try:
                return self._process_html_document(
                    html_text, url=url, final_url=final_url, prefix=prefix, source=source,
                    table_source=f"{source} (JS HTML Table Extraction)", text_desc_prefix="JS-rendered text for",
                    save_tables_csv=save_tables_csv, save_text=save_text, max_text_chars=max_text_chars,
                    extra={"js_rendered": True, "fallback_reason": None},
                )
            except BlindingBlockedError:
                return {"url": url, "blocked": True, "js_rendered": True, "n_tables": 0, "tables": [], "table_csvs": []}

        res = self.fetch_html_tables(
            url, prefix=prefix, source=source, save_tables_csv=save_tables_csv, save_text=save_text,
            max_text_chars=max_text_chars, wayback_fallback=wayback_fallback, before_date=before_date,
        )
        res["js_rendered"], res["fallback_reason"] = False, fallback_reason
        return res

    def ingest_local_data(
        self, src_dir: str | Path, *, subdir: str = "local_inputs",
        source_label: str = "Local Institutional Dataset", glob: str = "**/*",
    ) -> list[dict[str, Any]]:
        """Securely ingest approved local files into data_dir/<subdir>/ with symlink/dotfile/blinding guards and SHA-256 manifest."""
        src_root = Path(src_dir)
        if src_root.is_symlink() or not src_root.exists() or not src_root.is_dir():
            raise ValueError(f"Invalid or symlink local source directory: {src_dir!r}")
        resolved_root = src_root.resolve()
        clean_sub = str(subdir or "").strip().strip("/")
        if clean_sub and (".." in Path(clean_sub).parts or Path(clean_sub).is_absolute()):
            raise ValueError(f"Invalid subdir: {subdir!r}")

        ingested: list[dict[str, Any]] = []
        for entry in sorted(src_root.glob(glob)):
            try:
                rel = entry.relative_to(src_root)
            except ValueError:
                continue
            if not rel.parts or any(part.startswith(".") for part in rel.parts) or rel.as_posix() in ("holdout_seal.yaml", "intervention_contract.yaml"):
                continue
            cur = src_root
            if any((cur := cur / part).is_symlink() for part in rel.parts) or not entry.is_file() or resolved_root not in entry.resolve().parents:
                continue
            rel_posix = rel.as_posix()
            if self._is_blocked(rel_posix, entry.name):
                continue
            raw = entry.read_bytes()
            if self._is_blocked(raw[:1_048_576].decode("utf-8", errors="ignore")):
                continue
            dst_rel, source_url = (f"{clean_sub}/{rel_posix}" if clean_sub else rel_posix), f"local://{rel_posix}"
            fp = self.save_bytes(dst_rel, raw, source=source_label, url=source_url, description=f"{source_label}: {rel_posix}", raw_http=False, http_method="LOCAL")
            saved_rel = str(fp.relative_to(self.data_dir.resolve())).replace("\\", "/")
            ingested.append({"filename": saved_rel, "source": source_label, "source_url": source_url, "sha256": _sha256_bytes(raw), "bytes": len(raw)})
        return ingested

    def acquire_batch(self, tasks: Sequence[Mapping[str, Any]], *, max_workers: int = 8) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.acquire_batch(self, tasks, max_workers=max_workers)

    # --- Thin delegators to v3.lib.acquire_scholarly, acquire_figures, and acquire_sources ---
    def _ncbi_pubmed_search(self, *args: Any, **kwargs: Any) -> tuple[list[dict[str, Any]], str]: from v3.lib import acquire_scholarly; return acquire_scholarly._ncbi_pubmed_search(self, *args, **kwargs)
    def epmc_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]: from v3.lib import acquire_scholarly; return acquire_scholarly.epmc_search(self, *args, **kwargs)
    def epmc_fetch_fulltext_tables(self, *args: Any, **kwargs: Any) -> dict[str, Any]: from v3.lib import acquire_scholarly; return acquire_scholarly.epmc_fetch_fulltext_tables(self, *args, **kwargs)
    def fetch_jats_figure_image(self, *args: Any, **kwargs: Any) -> dict[str, Any]: from v3.lib import acquire_figures; return acquire_figures.fetch_jats_figure_image(self, *args, **kwargs)
    def openalex_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_scholarly; return acquire_scholarly.openalex_search(self, *args, **kwargs)
    def unpaywall_lookup(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from v3.lib import acquire_scholarly; return acquire_scholarly.unpaywall_lookup(self, *args, **kwargs)
    def preprint_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_scholarly; return acquire_scholarly.preprint_search(self, *args, **kwargs)
    def scholarly_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_scholarly; return acquire_scholarly.scholarly_search(self, *args, **kwargs)
    def fetch_oa_fulltext(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from v3.lib import acquire_scholarly; return acquire_scholarly.fetch_oa_fulltext(self, *args, **kwargs)
    def crossref_verify_doi(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from v3.lib import acquire_scholarly; return acquire_scholarly.crossref_verify_doi(self, *args, **kwargs)
    def eurostat_fetch(self, *args: Any, **kwargs: Any) -> Path:
        from v3.lib import acquire_sources; return acquire_sources.eurostat_fetch(self, *args, **kwargs)
    def who_gho_search(self, *args: Any, **kwargs: Any) -> list[dict[str, str]]:
        from v3.lib import acquire_sources; return acquire_sources.who_gho_search(self, *args, **kwargs)
    def who_gho_fetch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.who_gho_fetch(self, *args, **kwargs)
    def world_bank_fetch(self, *args: Any, **kwargs: Any) -> dict[int, float]:
        from v3.lib import acquire_sources; return acquire_sources.world_bank_fetch(self, *args, **kwargs)
    def dhs_search_indicators(self, *args: Any, **kwargs: Any) -> list[dict[str, str]]:
        from v3.lib import acquire_sources; return acquire_sources.dhs_search_indicators(self, *args, **kwargs)
    def dhs_fetch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.dhs_fetch(self, *args, **kwargs)
    def hdx_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.hdx_search(self, *args, **kwargs)
    def zenodo_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.zenodo_search(self, *args, **kwargs)
    def ecdc_atlas_fetch(self, *args: Any, **kwargs: Any) -> Path:
        from v3.lib import acquire_sources; return acquire_sources.ecdc_atlas_fetch(self, *args, **kwargs)
    def cdc_atlasplus_fetch(self, *args: Any, **kwargs: Any) -> Path:
        from v3.lib import acquire_sources; return acquire_sources.cdc_atlasplus_fetch(self, *args, **kwargs)
    def un_wpp_fetch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.un_wpp_fetch(self, *args, **kwargs)
    def who_wuenic_fetch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.who_wuenic_fetch(self, *args, **kwargs)
    def iarc_globocan_fetch(self, *args: Any, **kwargs: Any) -> Path:
        from v3.lib import acquire_sources; return acquire_sources.iarc_globocan_fetch(self, *args, **kwargs)
    def who_iris_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        from v3.lib import acquire_sources; return acquire_sources.who_iris_search(self, *args, **kwargs)
    def discover_document_links(self, *args: Any, **kwargs: Any) -> list[dict[str, str]]:
        from v3.lib import acquire_sources; return acquire_sources.discover_document_links(self, *args, **kwargs)
    @staticmethod
    def list_vetted_sources() -> dict[str, dict[str, str]]:
        from v3.lib import acquire_sources; return acquire_sources.list_vetted_sources()


class _HTMLTableAndTextParser(HTMLParser):
    """Stdlib HTML parser extracting structured <table> grids (with colspan) and clean article text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._skip_depth = self._in_table = 0
        self._in_title = self._in_caption = self._in_thead = self._in_cell = self._cell_is_th = False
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
                self._caption_buf, self._cur_rows = [], []
        elif self._in_table == 1:
            if t == "caption":
                self._in_caption = True
            elif t == "thead":
                self._in_thead = True
            elif t == "tr":
                self._cur_row, self._cur_row_all_th = [], True
            elif t in ("th", "td"):
                self._in_cell, self._cell_is_th, self._cell_buf = True, (t == "th"), []
                if t == "td":
                    self._cur_row_all_th = False
                try:
                    self._cell_colspan = max(1, min(int(dict(attrs).get("colspan") or 1), 20))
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
                if hdr_rows and body_rows and (ncols := max(len(r) for r in hdr_rows + body_rows)) >= 2:
                    headers = [" / ".join(dict.fromkeys(r[c] for r in hdr_rows if c < len(r) and r[c])) or f"col_{c + 1}" for c in range(ncols)]
                    norm_body = [r + [""] * (ncols - len(r)) for r in body_rows if any(r)]
                    if norm_body:
                        self.tables.append({"label": f"Table {len(self.tables) + 1}", "caption": cap, "headers": headers, "rows": norm_body})
            self._in_table -= 1
            self._in_thead = self._in_caption = False
        elif self._in_table == 1:
            if t == "caption":
                self._in_caption = False
            elif t == "thead":
                self._in_thead = False
            elif t in ("th", "td") and self._in_cell:
                self._cur_row.extend([re.sub(r"\s+", " ", "".join(self._cell_buf)).strip()] * self._cell_colspan)
                self._in_cell = False
            elif t == "tr" and self._cur_row:
                self._cur_rows.append((self._in_thead or self._cur_row_all_th, self._cur_row))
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
        elif self._in_table == 0 and (s := data.strip()):
            self.text_parts.append(s)


def parse_html_tables(html_text: str) -> tuple[str, list[dict[str, Any]], str]:
    """Parse an open HTML report into `(title, tables, clean_text)` using stdlib HTMLParser."""
    p = _HTMLTableAndTextParser()
    p.feed(html_text)
    p.close()
    return re.sub(r"\s+", " ", "".join(p.title_parts)).strip(), p.tables, re.sub(r"\s+", " ", " ".join(p.text_parts)).strip()


from v3.lib.acquire_figures import parse_jats_figures  # noqa: E402, F401
from v3.lib.acquire_scholarly import _extract_openalex_work, _parse_pubmed_efetch_xml, _reconstruct_openalex_abstract, parse_jats_sections, parse_jats_tables, write_bibliography  # noqa: E402, F401
