#!/usr/bin/env python3
"""Comprehensive mocked unit tests for v4 acquire resilience, caching, security isolation, failover, OA waterfall, OCR, JS fallback, and local intake."""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import re
import sys
import threading
import types
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.lib import acquire, acquire_cache, acquire_scholarly


class _MockHTTPResp:
    """Minimal requests.Response-like test double."""

    def __init__(
        self,
        body: bytes | str | dict[str, Any] | list[Any],
        *,
        status_code: int = 200,
        url: str = "https://example.org/resource",
        headers: dict[str, str] | None = None,
    ) -> None:
        if isinstance(body, (dict, list)):
            raw = json.dumps(body).encode("utf-8")
            default_ct = "application/json"
        elif isinstance(body, str):
            raw = body.encode("utf-8")
            default_ct = "text/plain; charset=utf-8"
        else:
            raw = bytes(body)
            default_ct = "application/octet-stream"
        self.content = raw
        self.status_code = int(status_code)
        self.url = url
        self.headers = {"Content-Type": default_ct, **(headers or {})}
        self.encoding = "utf-8"

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)  # type: ignore[arg-type]


def _make_two_page_pdf(
    path: Path, page1_text: str, table_rows: list[list[str]] | None = None, page2_text: str = "",
) -> Path:
    """Create a valid 2-page PDF: page 1 has text + optional bordered table grid; page 2 is blank (or custom text)."""
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def _text_ops(text: str) -> list[str]:
        ops_local: list[str] = []
        y = 750
        for ln in text.splitlines():
            ops_local.append(f"BT /F1 11 Tf 50 {y} Td ({_esc(ln)}) Tj ET")
            y -= 18
        return ops_local

    ops = _text_ops(page1_text)
    y = 750 - 18 * len(page1_text.splitlines())

    if table_rows:
        x_cols = [50, 200, 320, 440]
        top_y = y - 10
        row_h = 22
        bot_y = top_y - row_h * len(table_rows)
        ops.append("0.5 w")
        for r_idx in range(len(table_rows) + 1):
            ry = top_y - r_idx * row_h
            ops.append(f"{x_cols[0]} {ry} m {x_cols[-1]} {ry} l S")
        for xc in x_cols:
            ops.append(f"{xc} {top_y} m {xc} {bot_y} l S")
        for r_idx, row in enumerate(table_rows):
            ty = top_y - r_idx * row_h - 15
            for c_idx, cell in enumerate(row[: len(x_cols) - 1]):
                ops.append(f"BT /F1 10 Tf {x_cols[c_idx] + 6} {ty} Td ({_esc(cell)}) Tj ET")

    s1 = "\n".join(ops).encode("latin-1")
    s2 = "\n".join(_text_ops(page2_text)).encode("latin-1") if page2_text else b""

    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"6 0 obj\n<< /Length {len(s1)} >>\nstream\n".encode("latin-1") + s1 + b"\nendstream\nendobj\n",
        f"7 0 obj\n<< /Length {len(s2)} >>\nstream\n".encode("latin-1") + s2 + b"\nendstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    path.write_bytes(bytes(buf))
    return path


def test_http_cache_retry_post_and_no_error_caching(tmp_path: Path) -> None:
    """Verify _CachedResponse, transient 503 retry, AcquireCache hit/refresh, POST body_kind/Accept keying, and non-caching of errors/empty."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(tmp_path / "data", cache=cache)

    calls: list[tuple[str, str, Any, str]] = []

    def _fake_request(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        acc = str((kw.get("headers") or {}).get("Accept", ""))
        calls.append((method, url, kw.get("json") or kw.get("data"), acc))
        if url.endswith("/flaky"):
            if len(calls) == 1:
                return _MockHTTPResp("busy", status_code=503, url=url)
            return _MockHTTPResp({"ok": True, "n": len(calls)}, status_code=200, url=url)
        if url.endswith("/empty"):
            return _MockHTTPResp(b"", status_code=200, url=url)
        if url.endswith("/err500"):
            return _MockHTTPResp("fail", status_code=500, url=url)
        if url.endswith("/negotiated"):
            return _MockHTTPResp({"accept": acc, "n": len(calls)}, status_code=200, url=url)
        if method == "POST":
            kind = "json" if kw.get("json") is not None else "form"
            return _MockHTTPResp({"kind": kind, "echo": kw.get("json") or kw.get("data")}, status_code=200, url=url)
        return _MockHTTPResp("unknown", status_code=404, url=url)

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_request), mock.patch("v3.lib.acquire.time.sleep"):
        # 1. Transient 503 retries and caches 200 OK
        r1 = store.http_request("GET", "https://api.example.org/flaky", retries=3)
        assert r1.status_code == 200 and r1.ok is True
        assert r1.from_cache is False and r1.from_wayback is False
        assert r1.json() == {"ok": True, "n": 2}
        r1.raise_for_status()
        assert len(calls) == 2

        # 2. Second GET hits cache without touching network
        r2 = store.http_request("GET", "https://api.example.org/flaky")
        assert r2.from_cache is True and r2.from_wayback is False
        assert r2.json() == {"ok": True, "n": 2}
        assert len(calls) == 2

        # 3. force_refresh bypasses cache and updates entry
        r3 = store.http_request("GET", "https://api.example.org/flaky", force_refresh=True)
        assert r3.from_cache is False and r3.json()["n"] == 3
        assert len(calls) == 3

        # 4. Empty 200 OK payload is NEVER cached
        re1 = store.http_request("GET", "https://api.example.org/empty")
        assert re1.content == b"" and re1.from_cache is False
        re2 = store.http_request("GET", "https://api.example.org/empty")
        assert re2.from_cache is False
        assert len(calls) == 5

        # 5. Errors are NEVER cached
        with pytest.raises(RuntimeError):
            store.http_request("GET", "https://api.example.org/err500", retries=1)
        assert cache.get(acquire_cache.make_cache_key("GET", "https://api.example.org/err500")) is None

        # 6. POST requests cache separately by JSON body AND body_kind (json vs form)
        p1 = store.http_request("POST", "https://api.example.org/query", json_body={"a": 1})
        p2 = store.http_request("POST", "https://api.example.org/query", json_body={"a": 1})
        p3 = store.http_request("POST", "https://api.example.org/query", json_body={"a": 2})
        p_form = store.http_request("POST", "https://api.example.org/query", data={"a": 1})
        assert p1.from_cache is False and p2.from_cache is True and p3.from_cache is False and p_form.from_cache is False
        assert p2.json() == {"kind": "json", "echo": {"a": 1}}
        assert p_form.json() == {"kind": "form", "echo": {"a": 1}}

        # 7. Accept header separates cached representations
        a1 = store.http_request("GET", "https://api.example.org/negotiated", headers={"Accept": "application/json"})
        a2 = store.http_request("GET", "https://api.example.org/negotiated", headers={"Accept": "text/csv"})
        a3 = store.http_request("GET", "https://api.example.org/negotiated", headers={"Accept": "application/json"})
        assert a1.from_cache is False and a2.from_cache is False and a3.from_cache is True
        assert a1.json()["accept"] == "application/json" and a2.json()["accept"] == "text/csv"

    # Explicit manifest provenance fields in save_bytes
    store.save_bytes("raw.csv", b"a,b\n1,2\n", source="Test", url="https://example.org/raw.csv", description="raw")
    store.save_bytes("derived.csv", b"a,b\n1,2\n", source="Test", url="https://example.org/raw.csv", description="d", raw_http=False, http_method="POST", derived_from="raw.csv")
    man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    by_fn = {f["filename"]: f for f in man["files"]}
    assert by_fn["raw.csv"]["raw_http"] is True and by_fn["raw.csv"]["http_method"] == "GET"
    assert by_fn["derived.csv"]["raw_http"] is False and by_fn["derived.csv"]["http_method"] == "POST"
    assert by_fn["derived.csv"]["derived_from"] == "raw.csv"

    err_resp = acquire._CachedResponse(b"nope", url="https://example.org/x", status_code=403)
    assert err_resp.ok is False
    with pytest.raises(requests.HTTPError):
        err_resp.raise_for_status()


def test_credentialed_request_isolation_and_wayback_header_stripping(tmp_path: Path) -> None:
    """Verify P0-4: credentialed requests bypass cache & Wayback, and Wayback receives ONLY whitelisted headers."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(tmp_path / "data", cache=cache)

    assert acquire._is_credentialed_request("https://example.org/d", None, {"Authorization": "Bearer tok"}) is True
    assert acquire._is_credentialed_request("https://example.org/d", None, {"cookie": "sid=1"}) is True
    assert acquire._is_credentialed_request("https://example.org/d", None, {"X-API-Key": "k"}) is True
    assert acquire._is_credentialed_request("https://example.org/d", None, {"X-Auth-Token": "t"}) is True
    assert acquire._is_credentialed_request("https://example.org/d", None, {"Proxy-Authorization": "Basic x"}) is True
    assert acquire._is_credentialed_request("https://user:pass@example.org/d", None, None) is True
    assert acquire._is_credentialed_request("https://example.org/d?api_key=secret", None, None) is True
    assert acquire._is_credentialed_request("https://example.org/d", {"token": "abc"}, None) is True
    assert acquire._is_credentialed_request("https://example.org/d", {"format": "json"}, {"Accept": "application/json"}) is False

    seen: list[tuple[str, dict[str, str]]] = []
    wb_url = "https://web.archive.org/web/20230501000000id_/https://public.example.org/doc"

    def _fake_request(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        seen.append((url, dict(kw.get("headers") or {})))
        if url == acquire.WAYBACK_CDX_URL:
            return _MockHTTPResp([["timestamp", "original"], ["20230501000000", "https://public.example.org/doc"]], url=url)
        if url == wb_url:
            return _MockHTTPResp("archived ok", status_code=200, url=wb_url)
        if "private-403" in url:
            return _MockHTTPResp("Forbidden", status_code=403, url=url)
        if "public.example.org/doc" in url:
            return _MockHTTPResp("Forbidden", status_code=403, url=url)
        return _MockHTTPResp({"secret_call": len(seen)}, status_code=200, url=url)

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_request):
        # 1. Credentialed GET (Authorization, URL userinfo, query token) is NEVER cached
        r1 = store.http_request("GET", "https://api.example.org/priv", headers={"Authorization": "Bearer topsecret"})
        r2 = store.http_request("GET", "https://api.example.org/priv", headers={"Authorization": "Bearer topsecret"})
        assert r1.from_cache is False and r2.from_cache is False
        assert r1.json()["secret_call"] != r2.json()["secret_call"]
        assert cache.stats()["writes"] == 0

        r3 = store.http_request("GET", "https://alice:pw@api.example.org/priv2")
        r4 = store.http_request("GET", "https://api.example.org/priv3", params={"access_token": "xyz"})
        assert r3.from_cache is False and r4.from_cache is False
        assert cache.stats()["writes"] == 0

        # 2. Credentialed 403 NEVER falls back to Wayback (no leak of private URL or token to IA!)
        with pytest.raises(RuntimeError):
            store.http_request("GET", "https://api.example.org/private-403", headers={"Cookie": "session=abc"}, wayback_fallback=True, retries=1)
        with pytest.raises(RuntimeError):
            store.http_request("GET", "https://api.example.org/private-403?sig=deadbeef", wayback_fallback=True, retries=1)
        assert not any("web.archive.org" in u for u, _ in seen)

        # 3. Uncredentialed 403 -> Wayback strips custom headers, sending ONLY User-Agent (+ Accept on replay)
        wb_res = store.http_request(
            "GET",
            "https://public.example.org/doc",
            headers={"Accept": "text/html", "X-Internal-Header": "must-not-leak"},
            wayback_fallback=True,
            retries=1,
        )
        assert wb_res.from_wayback is True and wb_res.text == "archived ok"
        cdx_hdrs = next(h for u, h in seen if u == acquire.WAYBACK_CDX_URL)
        replay_hdrs = next(h for u, h in seen if u == wb_url)
        assert set(cdx_hdrs.keys()) == {"User-Agent"}
        assert set(replay_hdrs.keys()) == {"User-Agent", "Accept"}
        assert replay_hdrs["Accept"] == "text/html"
        assert "X-Internal-Header" not in replay_hdrs


def test_wayback_403_failover_before_date_and_strict_blinding(tmp_path: Path) -> None:
    """Verify P1-1 & P0-3: Wayback fail-closed before_date, 302 redirect rejection, separate archive cache key, and pre-cache blinding."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(
        tmp_path / "data",
        exclude_title_regex=r"secret_blinded_study",
        exclude_ids=["10.9999/secret"],
        cache=cache,
    )
    seen_cdx_params: list[dict[str, Any]] = []
    network_calls: list[str] = []

    target_url = "https://agency.example.org/reports/annual.html"
    wb_snapshot_url = f"https://web.archive.org/web/20231015083000id_/{target_url}"
    wb_302_url = "https://web.archive.org/web/20231001000000id_/https://agency.example.org/redirect_future.html"
    wb_302_final = "https://web.archive.org/web/20250601000000id_/https://agency.example.org/redirect_future.html"
    html_body = (
        "<html><head><title>Annual Surveillance Table</title></head><body>"
        "<table><thead><tr><th>Region</th><th>Count</th></tr></thead>"
        "<tbody><tr><td>North</td><td>42</td></tr></tbody></table></body></html>"
    )

    def _fake_request(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        network_calls.append(url)
        if url == acquire.WAYBACK_CDX_URL:
            params = dict(kw.get("params") or {})
            seen_cdx_params.append(params)
            if "post_cutoff" in params.get("url", ""):
                return _MockHTTPResp([["timestamp", "original"], ["20240601000000", params["url"]]], url=url)
            if "redirect_future" in params.get("url", ""):
                return _MockHTTPResp([["timestamp", "original"], ["20231001000000", params["url"]]], url=url)
            if "redirect_blind" in params.get("url", ""):
                return _MockHTTPResp(
                    [["timestamp", "original"], ["20230901000000", "https://agency.example.org/secret_blinded_study.html"]],
                    url=url,
                )
            if params.get("to") == "20220101":
                return _MockHTTPResp([["timestamp", "original"]], url=url)
            return _MockHTTPResp(
                [
                    ["urlkey", "timestamp", "original", "mimetype", "statuscode", "digest", "length"],
                    ["org,example,agency)/reports/annual.html", "20231015083000", target_url, "text/html", "200", "abc", "123"],
                ],
                url=url,
            )
        if url == wb_snapshot_url:
            return _MockHTTPResp(html_body, status_code=200, url=wb_snapshot_url)
        if url == wb_302_url:
            # Simulate Wayback 302 redirecting to a post-cutoff snapshot!
            return _MockHTTPResp("future leaked data", status_code=200, url=wb_302_final)
        if "live_redirect_blind" in url:
            return _MockHTTPResp("secret live redirect", status_code=200, url="https://agency.example.org/secret_blinded_study/final.csv")
        if "secret_blinded_study" in url:
            return _MockHTTPResp("secret payload", status_code=200, url=url)
        return _MockHTTPResp("Forbidden", status_code=403, url=url)

    # Unit checks on fail-closed before_date & timestamp length
    with pytest.raises(ValueError, match="Invalid before_date"):
        acquire._normalize_before_date("abc")
    with pytest.raises(ValueError, match="Invalid before_date"):
        acquire._normalize_before_date("20")
    assert acquire._wayback_url_ok_for_before_date("https://web.archive.org/web/2024id_/https://x", "2024-01-01") is False
    assert acquire._wayback_url_ok_for_before_date("https://example.org/no-wayback-ts", "2024-01-01") is False
    assert acquire._wayback_url_ok_for_before_date("https://web.archive.org/web/20231231235959id_/https://x", "2023-12-31") is True

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_request):
        # Invalid before_date raises ValueError (NOT silently ignored or treated as blocked!)
        with pytest.raises(ValueError, match="Invalid before_date"):
            store.http_request("GET", target_url, wayback_fallback=True, before_date="not-a-date")
        with pytest.raises(ValueError, match="Invalid before_date"):
            store.fetch_html_tables(target_url, prefix="bad_bd", before_date="99")

        # 1. 403 -> automatic Wayback recovery via fetch_html_tables respecting before_date
        res = store.fetch_html_tables(target_url, prefix="wb_rep", wayback_fallback=True, before_date="2023-12-31")
        assert res["n_tables"] == 1 and res["from_wayback"] is True and res["from_cache"] is False
        assert res["final_url"] == wb_snapshot_url
        assert seen_cdx_params[-1]["filter"] == "statuscode:200"
        assert seen_cdx_params[-1]["output"] == "json"
        assert seen_cdx_params[-1]["limit"] == "-1"
        assert seen_cdx_params[-1]["to"] == "20231231"
        assert (tmp_path / "data" / "wb_rep_table1.csv").is_file()

        # 2. Repeated fetch_url tries live (403) and hits ARCHIVE CACHE with ZERO Wayback CDX/replay calls!
        n_wb_before = sum(1 for u in network_calls if "web.archive.org" in u)
        fp = store.fetch_url(target_url, "wb_raw.html", source="Agency", description="Archived bulletin", before_date="2023-12-31")
        assert fp.is_file()
        assert sum(1 for u in network_calls if "web.archive.org" in u) == n_wb_before
        man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
        wb_rec = next(f for f in man["files"] if f["filename"] == "wb_raw.html")
        assert wb_rec["source_url"] == wb_snapshot_url and wb_rec["raw_http"] is True

        # 3. Separate archive cache key: wayback_fallback=False NEVER returns archived entry!
        with pytest.raises(RuntimeError):
            store.http_request("GET", target_url, wayback_fallback=False, retries=1)

        # 4. Stricter before_date NEVER reuses a looser before_date archive cache entry!
        with pytest.raises(RuntimeError):
            store.http_request("GET", target_url, wayback_fallback=True, before_date="2022-01-01", retries=1)

        # 5. Post-before_date Wayback snapshot (CDX OR 302 replay redirect) is rejected & NOT cached!
        with pytest.raises(RuntimeError):
            store.http_request("GET", "https://agency.example.org/post_cutoff.html", wayback_fallback=True, before_date="2023-12-31", retries=1)
        with pytest.raises(RuntimeError):
            store.http_request("GET", "https://agency.example.org/redirect_future.html", wayback_fallback=True, before_date="2023-12-31", retries=1)
        assert cache.get(acquire._make_cache_key("GET", "https://agency.example.org/redirect_future.html", cache_scope="wayback:20231231")) is None

        # 6. Direct web.archive.org 403 does NOT recurse into Wayback CDX
        cdx_n = len(seen_cdx_params)
        with pytest.raises(RuntimeError):
            store.http_request("GET", "https://web.archive.org/web/20230101id_/https://x.example.org", wayback_fallback=True, retries=1)
        assert len(seen_cdx_params) == cdx_n

        # 7. Blinded URL, params, and POST payload blocked BEFORE cache or network!
        blinded_url = "https://agency.example.org/secret_blinded_study/data.csv"
        cache.seed_entry(blinded_url, b"should_never_read")
        n_before = len(network_calls)
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.http_request("GET", blinded_url, wayback_fallback=True)
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.http_request("GET", "https://agency.example.org/item", params={"doi": "10.9999/secret"})
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.http_request("POST", "https://agency.example.org/query", json_body={"ref": "secret_blinded_study"})
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.fetch_url(blinded_url, "out.csv", source="Agency", description="d")
        assert len(network_calls) == n_before

        # 8. Redirected blinded URL (live AND Wayback) raises BlindingBlockedError BEFORE cache write (ZERO cache entries!)
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.http_request("GET", "https://agency.example.org/live_redirect_blind", wayback_fallback=True)
        assert cache.get(acquire._make_cache_key("GET", "https://agency.example.org/live_redirect_blind")) is None

        clean_alias = "https://agency.example.org/redirect_blind"
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.http_request("GET", clean_alias, wayback_fallback=True)
        assert cache.get(acquire._make_cache_key("GET", clean_alias, cache_scope="wayback:latest")) is None
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.fetch_url(clean_alias, "alias.html", source="Agency", description="d")
        assert not (tmp_path / "data" / "alias.html").exists()

        # 9. Pre-cached entry whose final_url is blinded is ALSO blocked AFTER cache hit!
        clean_cached = "https://agency.example.org/clean_shortlink"
        cache.put(
            acquire_cache.make_cache_key("GET", clean_cached),
            b"cached secret bytes",
            meta={"url": clean_cached, "final_url": "https://agency.example.org/10.9999/secret/paper.pdf", "status_code": 200},
        )
        n_before = len(network_calls)
        with pytest.raises(acquire.BlindingBlockedError, match="blinded"):
            store.http_request("GET", clean_cached)
        assert len(network_calls) == n_before


def test_dhs_fetch_multipage_pagination_and_subnational_fallback(tmp_path: Path) -> None:
    """Verify dhs_fetch pagination, Truncated/RecordCount/raw_http=False, omitted TotalPages probing, and dhs_search_indicators pagination."""
    store = acquire.EvidenceStore(tmp_path / "data", exclude_title_regex=r"blocked_ind", cache_mode="off")
    pages_requested: list[tuple[str, str]] = []

    def _fake_dhs(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        params = kw.get("params") or {}
        if url.endswith("/indicators"):
            pg = int(params.get("page", "1"))
            if pg == 1:
                return _MockHTTPResp({"TotalPages": 2, "Data": [{"IndicatorId": "A1", "Label": "Unrelated", "Definition": "x"}]}, url=url)
            return _MockHTTPResp({"TotalPages": 2, "Data": [{"IndicatorId": "B2", "Label": "Childhood coverage", "Definition": "y"}]}, url=url)
        bd = str(params.get("breakdown"))
        pg = int(params.get("page", "1"))
        pages_requested.append((bd, str(pg)))
        assert params.get("perPage") == "1000"
        if params.get("indicatorIds") == "OMIT_TP":
            if pg == 1:
                return _MockHTTPResp({"Data": [{"RowId": i} for i in range(1000)]}, url=url)
            if pg == 2:
                return _MockHTTPResp({"Data": [{"RowId": 1000 + i} for i in range(25)]}, url=url)
            return _MockHTTPResp({"Data": []}, url=url)
        if bd == "subnational":
            return _MockHTTPResp({"TotalPages": 1, "Page": 1, "Data": []}, url=f"{url}?breakdown=subnational&page=1")
        counts = {1: 1000, 2: 1000, 3: 500}
        offset = (pg - 1) * 1000
        rows = [{"SurveyYear": 2020, "RowId": offset + i, "Value": float(i % 100)} for i in range(counts.get(pg, 0))]
        return _MockHTTPResp({"RecordCount": 2500, "TotalPages": "3.0", "Page": pg, "Data": rows}, url=f"{url}?breakdown={bd}&page={pg}")

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_dhs):
        # 1. dhs_search_indicators paginates all TotalPages
        ind_hits = store.dhs_search_indicators("coverage")
        assert ind_hits == [{"id": "B2", "label": "Childhood coverage"}]

        # 2. Pre-fetch blinding on dhs_fetch
        with pytest.raises(acquire.BlindingBlockedError):
            store.dhs_fetch("XX", "blocked_ind")

        # 3. Full pagination + case-insensitive SubNational -> all fallback + float TotalPages
        rows = store.dhs_fetch("XX", "IND_01", breakdown="SubNational", filename="dhs_merged.json")

        # 4. max_pages cap sets Truncated=True
        capped = store.dhs_fetch("XX", "IND_01", breakdown="all", filename="dhs_cap.json", max_pages=2)

        # 5. Omitted TotalPages with 1000-row page probes page 2
        probed = store.dhs_fetch("XX", "OMIT_TP", filename="dhs_probe.json")

    assert len(rows) == 2500 and rows[0]["RowId"] == 0 and rows[-1]["RowId"] == 2499
    assert pages_requested[:4] == [("subnational", "1"), ("all", "1"), ("all", "2"), ("all", "3")]
    saved = json.loads((tmp_path / "data" / "dhs_merged.json").read_text(encoding="utf-8"))
    assert saved["RecordCount"] == 2500 and saved["TotalPages"] == 3 and saved["PagesFetched"] == 3
    assert saved["TotalRecords"] == 2500 and saved["Truncated"] is False

    man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    rec = next(f for f in man["files"] if f["filename"] == "dhs_merged.json")
    assert rec["raw_http"] is False
    assert rec["sha256"] == hashlib.sha256((tmp_path / "data" / "dhs_merged.json").read_bytes()).hexdigest()

    assert len(capped) == 2000
    saved_cap = json.loads((tmp_path / "data" / "dhs_cap.json").read_text(encoding="utf-8"))
    assert saved_cap["PagesFetched"] == 2 and saved_cap["TotalPages"] == 3 and saved_cap["Truncated"] is True
    assert len(probed) == 1025


def test_who_gho_pagination_parse_before_save_and_world_bank_validation(tmp_path: Path) -> None:
    """Verify P2-1: WHO GHO @odata.nextLink pagination, origin SSRF guard, quote escaping, and parse-before-save."""
    store = acquire.EvidenceStore(tmp_path / "data", exclude_title_regex=r"blocked_gho", cache_mode="off")
    seen_params: list[Any] = []

    def _fake_api(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        seen_params.append((url, kw.get("params")))
        if "IND_MULTI" in url and "skiptoken=p2" not in url:
            return _MockHTTPResp({
                "value": [{"TimeDim": 2020, "NumericValue": 10.0}],
                "@odata.nextLink": "https://ghoapi.azureedge.net/api/IND_MULTI?$skiptoken=p2",
            }, url=url)
        if "skiptoken=p2" in url:
            return _MockHTTPResp({"value": [{"TimeDim": 2021, "NumericValue": 12.0}]}, url=url)
        if "IND_EVIL" in url:
            return _MockHTTPResp({"value": [{"v": 1}], "@odata.nextLink": "https://evil.example.org/steal"}, url=url)
        if "IND_BAD" in url:
            return _MockHTTPResp("<html>not json</html>", url=url)
        if "api.worldbank.org" in url and "BAD_WB" in url:
            return _MockHTTPResp([{"message": [{"id": "120", "value": "Invalid"}]}], url=url)
        return _MockHTTPResp({"value": [{"TimeDim": 2022, "NumericValue": 99.0}]}, url=url)

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_api):
        with pytest.raises(acquire.BlindingBlockedError):
            store.who_gho_fetch("blocked_gho")

        # Multi-page pagination saves merged JSON with raw_http=False
        rows = store.who_gho_fetch("IND_MULTI", country_iso3="X'X", filename="who_multi.json")
        assert len(rows) == 2
        assert seen_params[0][1] == {"$filter": "SpatialDim eq 'X''X'"}
        saved = json.loads((tmp_path / "data" / "who_multi.json").read_text(encoding="utf-8"))
        assert saved["pages_fetched"] == 2 and saved["truncated"] is False and len(saved["value"]) == 2

        # Untrusted @odata.nextLink origin raises ValueError and writes NO file
        with pytest.raises(ValueError, match="untrusted"):
            store.who_gho_fetch("IND_EVIL", filename="who_evil.json")
        assert not (tmp_path / "data" / "who_evil.json").exists()

        # Parse-before-save rejects invalid JSON without writing file
        with pytest.raises(Exception):
            store.who_gho_fetch("IND_BAD", filename="who_bad.json")
        assert not (tmp_path / "data" / "who_bad.json").exists()

        # World Bank error payload rejected BEFORE save_bytes
        with pytest.raises(RuntimeError, match="World Bank"):
            store.world_bank_fetch("XXX", "BAD_WB", filename="wb_bad.json")
        assert not (tmp_path / "data" / "wb_bad.json").exists()

    man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    rec = next(f for f in man["files"] if f["filename"] == "who_multi.json")
    assert rec["raw_http"] is False


def test_epmc_search_ncbi_failover_and_fulltext_cache(tmp_path: Path) -> None:
    """Verify EPMC null-journal/max_year/uncached search, NCBI OA filter & ESearch errors, and namespaced/error JATS XML guards."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(
        tmp_path / "data",
        exclude_title_regex=r"excluded_model_study|secret_jats_phrase",
        exclude_ids=["88888888"],
        search_cache_dir=tmp_path / "search_cache",
        cache=cache,
    )

    pubmed_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345678</PMID>
          <Article>
            <Journal><Title>Primary Epidemiology Journal</Title><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Cohort surveillance outcomes across districts</ArticleTitle>
            <Abstract><AbstractText Label="METHODS">Prospective cohort.</AbstractText><AbstractText Label="RESULTS">Rate was 12.4 per 1000.</AbstractText></Abstract>
            <AuthorList>
              <Author><LastName>Garcia</LastName><Initials>M</Initials></Author>
              <Author><LastName>Okafor</LastName><Initials>C</Initials></Author>
            </AuthorList>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="pmc">PMC9876543</ArticleId>
            <ArticleId IdType="doi">10.1000/cohort.2022</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
      <PubmedArticle>
        <MedlineCitation><PMID>88888888</PMID><Article><Journal><Title>J B</Title><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
        <ArticleTitle>Clean title blocked PMID</ArticleTitle></Article></MedlineCitation>
      </PubmedArticle>
      <PubmedArticle>
        <MedlineCitation><PMID>77777777</PMID><Article><Journal><Title>J C</Title><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue></Journal>
        <ArticleTitle>An Excluded_Model_Study analysis</ArticleTitle></Article></MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    jats_xml = """<article><front><article-meta><article-id pub-id-type="pmc">PMC9876543</article-id>
    <article-id pub-id-type="doi">10.1000/cohort.2022</article-id>
    <title-group><article-title>Cohort surveillance outcomes</article-title></title-group></article-meta></front>
    <body><sec sec-type="results"><title>Results</title><p>Observed incidence declined.</p>
    <table-wrap id="t1"><label>Table 1</label><caption><p>Counts</p></caption>
    <table><thead><tr><th>Year</th><th>Cases</th></tr></thead><tbody><tr><td>2021</td><td>120</td></tr></tbody></table>
    </table-wrap></sec></body></article>"""

    ns_blinded_jats = """<jats:article xmlns:jats="http://jats.nlm.nih.gov">
    <jats:front><jats:article-meta><jats:title-group><jats:article-title>A secret_jats_phrase paper</jats:article-title></jats:title-group></jats:article-meta></jats:front>
    <jats:body><jats:sec><jats:title>Results</jats:title><jats:p>Clean text.</jats:p></jats:sec></jats:body></jats:article>"""

    error_xml = "<pmc-articleset><ERROR>This article is not available for open-access XML download.</ERROR></pmc-articleset>"

    seen_urls: list[str] = []
    seen_esearch_terms: list[str] = []
    mode = {"epmc": "503", "esearch_err": False}

    def _fake_request(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        seen_urls.append(url)
        params = kw.get("params") or {}
        if "europepmc/webservices/rest/search" in url:
            if mode["epmc"] == "null_journal":
                assert "PUB_YEAR:[* TO 2022]" in params.get("query", "")
                return _MockHTTPResp({
                    "resultList": {"result": [{
                        "pmid": "555", "pmcid": "", "doi": "10.1/nj", "title": "Null journal record",
                        "authorString": "A B", "journalInfo": {"journal": None}, "journalTitle": "Fallback J",
                        "pubYear": "2022", "isOpenAccess": "N", "abstractText": "ok",
                    }]}
                }, url=url)
            return _MockHTTPResp("Service Unavailable", status_code=503, url=url)
        if "esearch.fcgi" in url:
            seen_esearch_terms.append(str(params.get("term") or ""))
            if mode["esearch_err"]:
                return _MockHTTPResp({"esearchresult": {"ERROR": "Invalid field", "idlist": []}}, url=url)
            return _MockHTTPResp({"esearchresult": {"idlist": ["12345678", "88888888", "77777777"]}}, url=url)
        if "efetch.fcgi" in url and params.get("db") == "pubmed":
            return _MockHTTPResp(pubmed_xml, url=url)
        if "PMC4444444/fullTextXML" in url:
            return _MockHTTPResp(ns_blinded_jats, url=url)
        if "PMC3333333/fullTextXML" in url or (params.get("db") == "pmc" and params.get("id") == "PMC3333333"):
            return _MockHTTPResp(error_xml, status_code=200, url=url)
        if "PMC9876543/fullTextXML" in url:
            return _MockHTTPResp(error_xml, status_code=200, url=url)
        if "efetch.fcgi" in url and params.get("db") == "pmc":
            return _MockHTTPResp(jats_xml, url=url)
        raise AssertionError(f"Unexpected URL: {url}")

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_request), mock.patch("v3.lib.acquire.time.sleep"):
        # 1. EPMC null journalInfo.journal does not crash + max_year pushed + search NOT cached + allow_data_dir_save raw_http=False
        mode["epmc"] = "null_journal"
        nj = store.epmc_search("cohort", max_year=2022, save_filename="epmc_dir.json", allow_data_dir_save=True)
        assert len(nj) == 1 and nj[0]["journal"] == "Fallback J"
        assert cache.stats()["writes"] == 0
        man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
        assert next(f for f in man["files"] if f["filename"] == "epmc_dir.json")["raw_http"] is False

        # 2. EPMC 503 -> NCBI failover: open_access_only=False does NOT assume is_open_access=True
        mode["epmc"] = "503"
        hits = store.epmc_search("surveillance cohort", save_filename="failover.json")
        assert len(hits) == 1
        rec = hits[0]
        assert rec["pmid"] == "12345678" and rec["pmcid"] == "PMC9876543" and rec["doi"] == "10.1000/cohort.2022"
        assert rec["is_open_access"] is False and rec["has_fulltext"] is True
        assert cache.stats()["writes"] == 0  # Multi-hit search NEVER cached!

        # 3. open_access_only=True uses `pubmed pmc open access[filter]` and DOI:"..." translates to "..."[DOI]
        hits_oa = store.epmc_search('DOI:"10.1000/cohort.2022"', open_access_only=True)
        assert len(hits_oa) == 1 and hits_oa[0]["is_open_access"] is True
        assert "pubmed pmc open access[filter]" in seen_esearch_terms[-1]
        assert '"10.1000/cohort.2022"[DOI]' in seen_esearch_terms[-1]
        assert "pmc[sb]" not in seen_esearch_terms[-1]

        # 4. ESearch ERROR raises RuntimeError instead of returning []
        mode["esearch_err"] = True
        with pytest.raises(RuntimeError, match="NCBI failover failed"):
            store.epmc_search("bad field query")
        mode["esearch_err"] = False

        # 5. Namespaced <jats:article-title> blinding blocks BEFORE cache write and WITHOUT NCBI failover
        n_before = len(seen_urls)
        blk = store.epmc_fetch_fulltext_tables("PMC4444444", prefix="ns_blk")
        assert blk["blocked"] is True
        assert not (tmp_path / "data" / "ns_blk.xml").exists()
        assert not any("eutils.ncbi" in u for u in seen_urls[n_before:])
        assert cache.get(acquire._make_cache_key("GET", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4444444/fullTextXML")) is None

        # 6. HTTP-200 <ERROR> XML on both EPMC and NCBI raises RuntimeError & is NOT cached
        with pytest.raises(RuntimeError):
            store.epmc_fetch_fulltext_tables("PMC3333333", prefix="err_xml")
        assert not (tmp_path / "data" / "err_xml.xml").exists()

        # 7. HTTP-200 <ERROR> XML from EPMC fails over cleanly to valid NCBI PMC JATS + caches on 2nd call!
        ft1 = store.epmc_fetch_fulltext_tables("PMC9876543", prefix="ft_test", expected_doi="10.1000/cohort.2022")
        assert ft1["n_tables"] == 1 and ft1["table_csvs"] == ["ft_test_table1.csv"]
        n_after_first = len(seen_urls)
        ft2 = store.epmc_fetch_fulltext_tables("PMC9876543", prefix="ft_test2", expected_doi="10.1000/cohort.2022")
        assert ft2["n_tables"] == 1
        assert [u for u in seen_urls[n_after_first:] if "eutils.ncbi" in u] == []

        # 8. expected_doi mismatch raises RuntimeError and saves NO files
        with pytest.raises(RuntimeError, match="DOI mismatch"):
            store.epmc_fetch_fulltext_tables("PMC9876543", prefix="wrong_doi", expected_doi="10.1000/different")
        assert not (tmp_path / "data" / "wrong_doi.xml").exists()


def test_openalex_unpaywall_preprints_and_scholarly_dedup_blinding(tmp_path: Path) -> None:
    """Verify OpenAlex <max_year+1, cross-provider blocked-ID propagation, preprint metadata check, Unpaywall pre-cache blinding, and all-provider failure."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(
        tmp_path / "data",
        exclude_title_regex=r"secret_forecast_model|blocked_pub_house",
        exclude_ids=["10.5555/blinded.merge"],
        search_cache_dir=tmp_path / "search_cache",
        cache=cache,
    )

    openalex_results = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.1000/shared.paper",
                "display_name": "Longitudinal Serology Cohort Study",
                "publication_year": 2022,
                "cited_by_count": 37,
                "authorships": [{"author": {"display_name": "A. Chen"}}, {"author": {"display_name": "B. Silva"}}],
                "primary_location": {"source": {"display_name": "Epidemiology Quarterly"}, "pdf_url": "https://oa.example.org/shared.pdf"},
                "open_access": {"is_oa": True, "oa_url": "https://oa.example.org/shared.pdf"},
                "best_oa_location": {"pdf_url": "https://oa.example.org/shared.pdf"},
                "ids": {"doi": "https://doi.org/10.1000/shared.paper", "pmid": "https://pubmed.ncbi.nlm.nih.gov/11111111", "pmcid": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11111"},
                "abstract_inverted_index": {"Seroprevalence": [0], "rose": [1], "to": [2], "45%": [3], "by": [4], "2022.": [5]},
            },
            {
                "id": "https://openalex.org/W2",
                "doi": "https://doi.org/10.1000/post.cutoff",
                "display_name": "Future Year Study Above Cutoff",
                "publication_year": 2025,
                "open_access": {"is_oa": True},
                "ids": {},
            },
            {
                "id": "https://openalex.org/W3",
                "doi": "https://doi.org/10.1000/blocked.abs",
                "display_name": "Innocent Looking Title",
                "publication_year": 2021,
                "open_access": {"is_oa": True},
                "ids": {},
                "abstract_inverted_index": {"Evaluates": [0], "secret_forecast_model": [1], "outputs.": [2]},
            },
            {
                "id": "https://openalex.org/W4",
                "doi": "https://doi.org/10.5555/blinded.merge",
                "display_name": "Neutral Overlapping Title Without DOI In EPMC",
                "publication_year": 2021,
                "open_access": {"is_oa": True},
                "ids": {},
            },
            {
                "id": "https://openalex.org/WP1",
                "doi": "https://doi.org/10.1101/2022.05.01.0001",
                "display_name": "Household Contact Survey Preprint",
                "publication_year": 2022,
                "open_access": {"is_oa": True},
                "ids": {"doi": "https://doi.org/10.1101/2022.05.01.0001"},
            },
        ]
    }

    preprint_results = {
        "results": [
            {
                "id": "https://openalex.org/WP1",
                "doi": "https://doi.org/10.1101/2022.05.01.0001",
                "display_name": "Household Contact Survey Preprint",
                "publication_year": 2022,
                "primary_location": {"source": {"display_name": "medRxiv"}},
                "open_access": {"is_oa": True, "oa_url": "https://www.medrxiv.org/content/10.1101/2022.05.01.0001"},
                "ids": {"doi": "https://doi.org/10.1101/2022.05.01.0001"},
            },
            {
                "id": "https://openalex.org/WP_GENERIC",
                "doi": "https://doi.org/10.1101/2022.01.01.unknown",
                "display_name": "Generic CSHL Monograph Without Server Metadata",
                "publication_year": 2022,
                "primary_location": {"source": {"display_name": "CSHL Press"}},
                "open_access": {"is_oa": True, "oa_url": "https://cshlpress.example.org/book"},
                "ids": {"doi": "https://doi.org/10.1101/2022.01.01.unknown"},
            },
        ]
    }

    epmc_results = {
        "resultList": {
            "result": [
                {
                    "pmid": "11111111", "pmcid": "PMC11111", "doi": "10.1000/shared.paper",
                    "title": "Longitudinal Serology Cohort Study", "authorString": "Chen A, Silva B",
                    "journalTitle": "Epidemiology Quarterly", "pubYear": "2022",
                    "isOpenAccess": "Y", "abstractText": "Short.",
                },
                {
                    "pmid": "22222222", "pmcid": "", "doi": "",
                    "title": "Neutral Overlapping Title Without DOI In EPMC", "authorString": "Doe J",
                    "journalTitle": "Field Journal", "pubYear": "2021",
                    "isOpenAccess": "N", "abstractText": "Clean abstract only.",
                },
            ]
        }
    }

    unpaywall_ok = {
        "doi": "10.1000/open.pdf", "is_oa": True, "oa_status": "green", "title": "Open Repository Field Trial",
        "year": 2022, "publisher": "Open Press", "z_authors": [{"given": "Ada", "family": "Lovelace"}],
        "best_oa_location": {"url_for_pdf": "https://repo.example.org/trial.pdf", "url_for_landing_page": "https://repo.example.org/trial"},
    }
    unpaywall_blinded_pub = {
        "doi": "10.1000/sneaky", "is_oa": True, "oa_status": "gold", "title": "Clean Title",
        "year": 2022, "publisher": "Blocked_Pub_House",
        "best_oa_location": {"url_for_pdf": "https://repo.example.org/sneaky.pdf"},
    }

    seen_oa_filters: list[str] = []

    def _fake_request(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        params = kw.get("params") or {}
        if "api.openalex.org/works" in url:
            flt = str(params.get("filter") or "")
            seen_oa_filters.append(flt)
            if "type:preprint" in flt:
                return _MockHTTPResp(preprint_results, url=url)
            return _MockHTTPResp(openalex_results, url=url)
        if "europepmc" in url:
            return _MockHTTPResp(epmc_results, url=url)
        if "api.unpaywall.org/v2/10.1000/open.pdf" in url:
            assert params.get("email") == "custom@example.org"
            return _MockHTTPResp(unpaywall_ok, url=url)
        if "api.unpaywall.org/v2/10.1000/sneaky" in url:
            return _MockHTTPResp(unpaywall_blinded_pub, url=url)
        if "api.unpaywall.org/v2/10.1000/nondict" in url:
            return _MockHTTPResp([1, 2, 3], url=url)
        raise AssertionError(f"Unexpected URL: {url}")

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_request):
        # 1. OpenAlex uses `publication_year:<2024` (NOT <=2023) & search is NOT cached
        oa = store.openalex_search("serology", max_year=2023, open_access_only=True, save_filename="oa.json")
        assert "publication_year:<2024" in seen_oa_filters[-1] and "<=" not in seen_oa_filters[-1]
        assert len(oa) == 2
        assert oa[0]["abstract"] == "Seroprevalence rose to 45% by 2022."
        assert cache.stats()["writes"] == 0

        # 2. Preprint search uses `publication_year:<2024` and rejects generic 10.1101/ without server metadata
        pp = store.preprint_search("contact survey", max_year=2023)
        assert "publication_year:<2024" in seen_oa_filters[-1]
        assert len(pp) == 1 and pp[0]["server"] == "medrxiv" and pp[0]["is_preprint"] is True
        assert cache.stats()["writes"] == 0

        # 3. Scholarly search: cross-provider blocked-ID propagation DROPS EPMC PMID 22222222 (title match to blocked OpenAlex W4)
        #    AND preserves is_preprint/server when merging preprint WP1 onto OpenAlex WP1!
        sch = store.scholarly_search("serology", max_year=2023, include_preprints=True, save_filename="sch.json")
        assert all(r["pmid"] != "22222222" for r in sch), "Cross-provider blocked title propagation failed!"
        shared = next(r for r in sch if r["doi"] == "10.1000/shared.paper")
        assert set(shared["sources"]) == {"epmc", "openalex"}
        merged_pp = next(r for r in sch if r["doi"] == "10.1101/2022.05.01.0001")
        assert merged_pp.get("is_preprint") is True and merged_pp.get("server") == "medrxiv"
        assert set(merged_pp["sources"]) == {"openalex", "preprint"}

        # 4. Unpaywall: blinds on publisher, NEVER caches blinded Unpaywall JSON, rejects non-dict JSON
        with mock.patch.dict(os.environ, {"MA_UNPAYWALL_EMAIL": "custom@example.org"}):
            u_ok = store.unpaywall_lookup("https://doi.org/10.1000/open.pdf")
            assert u_ok["blocked"] is False and u_ok["pdf_url"] == "https://repo.example.org/trial.pdf"
            u_b2 = store.unpaywall_lookup("10.1000/sneaky")
            assert u_b2["blocked"] is True and u_b2["pdf_url"] == ""
            assert cache.get(acquire._make_cache_key("GET", "https://api.unpaywall.org/v2/10.1000/sneaky", params={"email": "custom@example.org"})) is None
            with pytest.raises(RuntimeError, match="Unpaywall"):
                store.unpaywall_lookup("10.1000/nondict")

    # 5. All-provider failure in scholarly_search raises RuntimeError instead of returning []
    with mock.patch("v3.lib.acquire.requests.request", side_effect=requests.ConnectionError("offline")), mock.patch("v3.lib.acquire.time.sleep"):
        with pytest.raises(RuntimeError, match="All scholarly search providers failed"):
            store.scholarly_search("offline test")


def test_fetch_oa_fulltext_waterfall_jats_pdf_and_blinding(tmp_path: Path) -> None:
    """Verify true waterfall (JATS fail -> Unpaywall HTML-as-PDF rejected -> OpenAlex PDF), quarantine blinding past 25KB, and zero title leak."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(
        tmp_path / "data",
        exclude_title_regex=r"forbidden_inner_phrase|blocked_oa_meta",
        exclude_ids=["PMC9999999", "10.9999/blocked"],
        cache=cache,
    )

    clean_pdf_path = _make_two_page_pdf(
        tmp_path / "clean_src.pdf",
        "Primary Surveillance Report 2022 with complete district counts",
        table_rows=[["Region", "Cases", "Rate"], ["North", "100", "25.5%"], ["South", "200", "41.0%"]],
    )
    # Blinded phrase appears ONLY past char 26,000 on page 2!
    long_filler = "\n".join(["Routine primary surveillance observation line number " + str(i) for i in range(460)])
    assert len(long_filler) > 25500
    deep_blinded_pdf_path = _make_two_page_pdf(
        tmp_path / "deep_blinded.pdf",
        long_filler,
        page2_text="Page two appendix contains forbidden_inner_phrase well past 25KB.",
    )

    jats_xml = """<article><front><article-meta><title-group><article-title>Open Trial</article-title></title-group></article-meta></front>
    <body><sec sec-type="results"><title>Results</title><p>Efficacy was 72%.</p>
    <table-wrap id="t1"><label>Table 1</label><caption><p>Arms</p></caption>
    <table><thead><tr><th>Arm</th><th>N</th></tr></thead><tbody><tr><td>Active</td><td>500</td></tr></tbody></table>
    </table-wrap></sec></body></article>"""

    def _fake_request(method: str, url: str, **kw: Any) -> _MockHTTPResp:
        if "PMC5555555/fullTextXML" in url:
            return _MockHTTPResp(jats_xml, url=url)
        if "europepmc/webservices/rest/search" in url:
            q = str((kw.get("params") or {}).get("query") or "")
            if "10.1000/waterfall.paper" in q:
                return _MockHTTPResp({"resultList": {"result": [
                    {"doi": "10.1000/wrong.doi", "pmcid": "PMC0000001", "title": "Wrong hit"},
                    {"doi": "10.1000/waterfall.paper", "pmcid": "PMC7777000", "title": "Waterfall Study"},
                ]}}, url=url)
            return _MockHTTPResp({"resultList": {"result": []}}, url=url)
        if "PMC7777000" in url or (kw.get("params") or {}).get("id") == "PMC7777000":
            return _MockHTTPResp("<pmc-articleset><ERROR>not OA</ERROR></pmc-articleset>", status_code=200, url=url)
        if "api.openalex.org/works/https://doi.org/10.1000/waterfall.paper" in url:
            return _MockHTTPResp({"id": "W9", "doi": "https://doi.org/10.1000/waterfall.paper", "display_name": "Waterfall Study", "ids": {}, "best_oa_location": {"pdf_url": "https://oa.example.org/clean.pdf"}}, url=url)
        if "api.unpaywall.org/v2/10.1000/waterfall.paper" in url:
            return _MockHTTPResp({"doi": "10.1000/waterfall.paper", "is_oa": True, "oa_status": "bronze", "title": "Waterfall Study", "year": 2022, "best_oa_location": {"url_for_pdf": "https://upw.example.org/cloudflare.pdf"}}, url=url)
        if url == "https://upw.example.org/cloudflare.pdf":
            return _MockHTTPResp("<html><body>Checking browser...</body></html>", status_code=200, url=url)
        if url == "https://oa.example.org/clean.pdf":
            return _MockHTTPResp(clean_pdf_path.read_bytes(), url=url)
        if "api.openalex.org/works/https://doi.org/10.1000/deep.blind" in url:
            return _MockHTTPResp({"id": "W10", "doi": "https://doi.org/10.1000/deep.blind", "display_name": "Neutral Title", "ids": {}}, url=url)
        if "api.unpaywall.org/v2/10.1000/deep.blind" in url:
            return _MockHTTPResp({"doi": "10.1000/deep.blind", "is_oa": True, "oa_status": "green", "title": "Neutral Title", "year": 2022, "best_oa_location": {"url_for_pdf": "https://pdf.example.org/deep.pdf"}}, url=url)
        if url == "https://pdf.example.org/deep.pdf":
            return _MockHTTPResp(deep_blinded_pdf_path.read_bytes(), url=url)
        if "api.openalex.org/works/https://doi.org/10.1000/meta.blind" in url:
            return _MockHTTPResp({"id": "W11", "doi": "https://doi.org/10.1000/meta.blind", "display_name": "A blocked_oa_meta paper", "ids": {}}, url=url)
        return _MockHTTPResp("not found", status_code=404, url=url)

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_request), mock.patch("v3.lib.acquire.time.sleep"):
        # 1. Direct blocked ID + OpenAlex metadata blinding NEVER echoes title and NEVER caches blocked metadata
        assert store.fetch_oa_fulltext("PMC9999999")["blocked"] is True
        b_meta = store.fetch_oa_fulltext("10.1000/meta.blind")
        assert b_meta["blocked"] is True and "title" not in b_meta
        assert cache.get(acquire._make_cache_key("GET", "https://api.openalex.org/works/https://doi.org/10.1000/meta.blind")) is None

        # 2. Direct PMCID -> JATS XML
        r_pmc = store.fetch_oa_fulltext("PMC5555555", prefix="trial_pmc")
        assert r_pmc["blocked"] is False and r_pmc["source_method"] == "pmc_jats" and r_pmc["n_tables"] == 1

        # 3. True waterfall: JATS error XML -> Unpaywall HTML-as-PDF rejected -> OpenAlex PDF succeeds!
        r_pdf = store.fetch_oa_fulltext("10.1000/waterfall.paper", prefix="trial_pdf", enable_ocr=False)
        assert r_pdf["blocked"] is False and r_pdf["source_method"] == "openalex_pdf"
        assert r_pdf["n_tables"] == 1 and r_pdf["table_csvs"] == ["trial_pdf_table1.csv"]
        assert (tmp_path / "data" / "trial_pdf.pdf").is_file()
        man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
        by_fn = {f["filename"]: f for f in man["files"]}
        assert by_fn["trial_pdf.pdf"]["raw_http"] is True
        assert by_fn["trial_pdf_text.txt"]["raw_http"] is False and by_fn["trial_pdf_text.txt"]["derived_from"] == "trial_pdf.pdf"
        assert by_fn["trial_pdf_table1.csv"]["raw_http"] is False and by_fn["trial_pdf_table1.csv"]["derived_from"] == "trial_pdf.pdf"

        # 4. Full-text blinding PAST 25KB inside quarantine leaves ZERO files, ZERO manifest entries, ZERO cache entries, ZERO title echo!
        r_hid = store.fetch_oa_fulltext("10.1000/deep.blind", prefix="deep_sneaky", enable_ocr=False)
        assert r_hid["blocked"] is True and r_hid["source_method"] == "blocked" and "title" not in r_hid
        assert not (tmp_path / "data" / "deep_sneaky.pdf").exists()
        assert not (tmp_path / "data" / "deep_sneaky_text.txt").exists()
        assert cache.get(acquire._make_cache_key("GET", "https://pdf.example.org/deep.pdf")) is None
        man2 = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
        assert all("deep_sneaky" not in f["filename"] for f in man2["files"])


def test_extract_pdf_scanned_detection_ocr_resilience_and_pypdf_fallback(tmp_path: Path) -> None:
    """Verify P2-2: max_pages validation, pdfplumber exception -> pypdf fallback, _PDFIUM_LOCK + handle close, pdf2image retry, and ocr_errors."""
    pdf_path = _make_two_page_pdf(
        tmp_path / "report.pdf",
        "Annual Regional Bulletin with sufficient text length exceeding forty chars",
        table_rows=[["Region", "Cases", "Rate"], ["North", "120", "15.2%"], ["South", "240", "30.4%"]],
    )

    with pytest.raises(ValueError, match="max_pages"):
        acquire.extract_pdf_text_and_tables(pdf_path, max_pages=0)

    # 1. Default extraction with enable_ocr=False
    res_no_ocr = acquire.extract_pdf_text_and_tables(pdf_path, enable_ocr=False)
    assert res_no_ocr["n_pages"] == 2 and res_no_ocr["scanned_pages"] == [2]
    assert res_no_ocr["ocr_errors"] == [] and len(res_no_ocr["extracted_tables"]) == 1

    # 2. pdfplumber open failure falls back cleanly to pypdf
    fake_bad_plumber = types.ModuleType("pdfplumber")
    fake_bad_plumber.open = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("corrupt xref"))  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"pdfplumber": fake_bad_plumber}):
        res_fb = acquire.extract_pdf_text_and_tables(pdf_path, enable_ocr=False)
    assert res_fb["n_pages"] == 2 and res_fb["scanned_pages"] == [2] and res_fb["extracted_tables"] == []

    # 3. _ocr_pdf_pages: pypdfium2 closes handles & per-page failure retries via pdf2image, recording ocr_errors
    closed: list[str] = []

    class _FakeBitmap:
        def to_pil(self) -> str:
            return "img_p1"
        def close(self) -> None:
            closed.append("bitmap")

    class _FakePdfPage:
        def __init__(self, idx: int) -> None:
            self.idx = idx
        def render(self, **kw: Any) -> _FakeBitmap:
            if self.idx == 1:
                raise RuntimeError("page 2 render boom")
            return _FakeBitmap()
        def close(self) -> None:
            closed.append(f"page{self.idx}")

    class _FakePdfDoc:
        def __init__(self, path: str) -> None:
            assert acquire._PDFIUM_LOCK.locked(), "_PDFIUM_LOCK must be held during pypdfium2 calls"
        def __len__(self) -> int:
            return 2
        def __getitem__(self, idx: int) -> _FakePdfPage:
            return _FakePdfPage(idx)
        def close(self) -> None:
            closed.append("doc")

    fake_tess = types.ModuleType("pytesseract")
    class _FakeTessNotFound(Exception):
        pass
    fake_tess.TesseractNotFoundError = _FakeTessNotFound  # type: ignore[attr-defined]
    fake_tess.image_to_string = lambda img: f"OCR({img})"  # type: ignore[attr-defined]

    fake_pdfium = types.ModuleType("pypdfium2")
    fake_pdfium.PdfDocument = _FakePdfDoc  # type: ignore[attr-defined]

    fake_p2i = types.ModuleType("pdf2image")
    fake_p2i.convert_from_path = lambda p, first_page, last_page: [f"p2i_{first_page}"]  # type: ignore[attr-defined]

    with mock.patch.dict(sys.modules, {"pytesseract": fake_tess, "pypdfium2": fake_pdfium, "pdf2image": fake_p2i}):
        errs: list[str] = []
        out = acquire._ocr_pdf_pages(pdf_path, [1, 2], errors=errs)
    assert out == {1: "OCR(img_p1)", 2: "OCR(p2i_2)"}
    assert any("pypdfium2 render page 2" in e for e in errs)
    assert "bitmap" in closed and "page0" in closed and "page1" in closed and "doc" in closed

    # 4. TesseractNotFoundError short-circuits immediately without calling pdf2image
    p2i_calls = []
    fake_tess.image_to_string = lambda img: (_ for _ in ()).throw(_FakeTessNotFound("missing binary"))  # type: ignore[attr-defined]
    fake_p2i.convert_from_path = lambda *a, **kw: p2i_calls.append(a) or []  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"pytesseract": fake_tess, "pypdfium2": fake_pdfium, "pdf2image": fake_p2i}):
        errs2: list[str] = []
        assert acquire._ocr_pdf_pages(pdf_path, [1, 2], errors=errs2) == {}
    assert p2i_calls == [] and any("missing binary" in e for e in errs2)


def test_fetch_js_rendered_fallback_and_body_blinding(tmp_path: Path) -> None:
    """Verify unified HTML/JS processing: body & table blinding, zero Playwright->HTTP fallback on blinding, raw_http=False."""
    cache = acquire_cache.AcquireCache(cache_dir=tmp_path / "cache", mode="readwrite")
    store = acquire.EvidenceStore(tmp_path / "data", exclude_title_regex=r"blocked_portal|secret_body_token", cache=cache)
    sample_html = (
        "<html><head><title>Interactive Dashboard Snapshot</title></head><body>"
        "<p>Quarterly indicator summary.</p>"
        "<table><thead><tr><th>District</th><th>Rate</th></tr></thead>"
        "<tbody><tr><td>Alpha</td><td>14.2</td></tr></tbody></table></body></html>"
    )
    blinded_body_html = (
        "<html><head><title>Clean Looking Portal</title></head><body>"
        "<p>Hidden secret_body_token inside paragraph.</p>"
        "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table></body></html>"
    )

    # 1. Blocked URL rejected before Playwright or HTTP
    b = store.fetch_js_rendered("https://portal.example.org/blocked_portal", prefix="blk")
    assert b["blocked"] is True and b["js_rendered"] is False

    # 2. Body blinding in fetch_html_tables blocks BEFORE caching and BEFORE saving!
    with mock.patch("v3.lib.acquire.requests.request", return_value=_MockHTTPResp(blinded_body_html, url="https://portal.example.org/sneaky")):
        bh = store.fetch_html_tables("https://portal.example.org/sneaky", prefix="sneaky_html")
    assert bh["blocked"] is True
    assert not (tmp_path / "data" / "sneaky_html_table1.csv").exists()
    assert not (tmp_path / "data" / "sneaky_html_text.txt").exists()
    assert cache.get(acquire._make_cache_key("GET", "https://portal.example.org/sneaky")) is None

    # 3. Missing Playwright -> graceful fallback to fetch_html_tables with raw_http=False
    real_import = builtins.__import__
    def _no_playwright(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("playwright"):
            raise ImportError("No module named 'playwright'")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_no_playwright), mock.patch(
        "v3.lib.acquire.requests.request", return_value=_MockHTTPResp(sample_html, url="https://portal.example.org/dash")
    ):
        fb = store.fetch_js_rendered("https://portal.example.org/dash", prefix="fb_dash")
    assert fb["js_rendered"] is False and fb["fallback_reason"] == "playwright_not_installed" and fb["n_tables"] == 1
    man = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    by_fn = {f["filename"]: f for f in man["files"]}
    assert by_fn["fb_dash_table1.csv"]["raw_http"] is False and by_fn["fb_dash_text.txt"]["raw_http"] is False

    # 4. Playwright returning blinded body NEVER falls back to fetch_html_tables (0 HTTP calls!)
    html_box = {"html": blinded_body_html}
    class _FakePage:
        url = "https://portal.example.org/rendered"
        def goto(self, url: str, **kw: Any) -> None: pass
        def wait_for_timeout(self, ms: int) -> None: pass
        def content(self) -> str: return html_box["html"]
    class _FakeBrowser:
        def new_page(self, **kw: Any) -> _FakePage: return _FakePage()
        def close(self) -> None: pass
    class _FakePW:
        def __enter__(self) -> Any: return types.SimpleNamespace(chromium=types.SimpleNamespace(launch=lambda **kw: _FakeBrowser()))
        def __exit__(self, *args: Any) -> None: pass

    fake_sync_api = types.ModuleType("playwright.sync_api")
    fake_sync_api.sync_playwright = lambda: _FakePW()  # type: ignore[attr-defined]
    fake_pw_pkg = types.ModuleType("playwright")
    fake_pw_pkg.sync_api = fake_sync_api  # type: ignore[attr-defined]

    with mock.patch.dict(sys.modules, {"playwright": fake_pw_pkg, "playwright.sync_api": fake_sync_api}), mock.patch(
        "v3.lib.acquire.requests.request", side_effect=AssertionError("Must not fall back to HTTP on blinding!")
    ):
        blk_js = store.fetch_js_rendered("https://portal.example.org/dash", prefix="js_blk", wait_ms=0)
        assert blk_js["blocked"] is True and blk_js["js_rendered"] is True
        assert not (tmp_path / "data" / "js_blk_table1.csv").exists()

        html_box["html"] = sample_html
        ok = store.fetch_js_rendered("https://portal.example.org/dash", prefix="js_dash", wait_ms=10)
        assert ok["js_rendered"] is True and ok["fallback_reason"] is None and ok["n_tables"] == 1


def test_ingest_local_data_symlink_dotfile_blinding_and_manifest(tmp_path: Path) -> None:
    """Verify ingest_local_data refuses symlinks & dotfiles, enforces blinding, and marks raw_http=False/LOCAL."""
    src_dir = tmp_path / "approved_local"
    src_dir.mkdir()
    outside = tmp_path / "outside_secret.csv"
    outside.write_text("col\n999\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "leak.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    (src_dir / "district_counts.csv").write_text("year,count\n2021,15\n2022,20\n", encoding="utf-8")
    (src_dir / "sub").mkdir()
    (src_dir / "sub" / "demographics.json").write_text('{"pop": 50000}', encoding="utf-8")
    (src_dir / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (src_dir / ".hidden").mkdir()
    (src_dir / ".hidden" / "notes.csv").write_text("x\n1\n", encoding="utf-8")
    (src_dir / "symlink_file.csv").symlink_to(outside)
    (src_dir / "symlink_sub").symlink_to(outside_dir)
    (src_dir / "excluded_study_table.csv").write_text("year,val\n2020,1\n", encoding="utf-8")
    (src_dir / "neutral_name.csv").write_text("source,val\n10.8888/blinded-local,42\n", encoding="utf-8")

    store = acquire.EvidenceStore(
        tmp_path / "data_collected",
        exclude_title_regex=r"excluded_study",
        exclude_ids=["10.8888/blinded-local"],
        cache_mode="off",
    )

    ingested = store.ingest_local_data(src_dir)
    names = sorted(item["filename"] for item in ingested)
    assert names == ["local_inputs/district_counts.csv", "local_inputs/sub/demographics.json"]

    man = json.loads((tmp_path / "data_collected" / "manifest.json").read_text(encoding="utf-8"))
    by_fn = {f["filename"]: f for f in man["files"]}
    assert by_fn["local_inputs/district_counts.csv"]["raw_http"] is False
    assert by_fn["local_inputs/district_counts.csv"]["http_method"] == "LOCAL"
    assert by_fn["local_inputs/district_counts.csv"]["sha256"] == hashlib.sha256((src_dir / "district_counts.csv").read_bytes()).hexdigest()

    sym_root = tmp_path / "sym_root"
    sym_root.symlink_to(src_dir)
    with pytest.raises(ValueError, match="symlink"):
        store.ingest_local_data(sym_root)


def test_acquire_sources_delegation_loc_ast310_and_zero_domain_literals(tmp_path: Path) -> None:
    """Verify EvidenceStore delegation, acquire.py LOC reduction (<1100), AST 3.10 compat, and zero domain literals."""
    store = acquire.EvidenceStore(tmp_path / "data", cache_mode="off")
    sources = store.list_vetted_sources()
    for expected in ("eurostat_fetch", "ecdc_atlas_fetch", "cdc_atlasplus_fetch", "un_wpp_fetch", "who_wuenic_fetch", "iarc_globocan_fetch"):
        assert expected in sources and hasattr(store, expected)
    assert acquire.parse_jats_tables is acquire_scholarly.parse_jats_tables
    assert acquire.write_bibliography is acquire_scholarly.write_bibliography

    with mock.patch("v3.lib.acquire.requests.request", return_value=_MockHTTPResp("TIME_PERIOD,OBS_VALUE\n2022,10\n", url="https://ec.europa.eu/eurostat/test")):
        out_p = store.eurostat_fetch("demo_r_d2jan", start_period=2020, end_period=2022)
    assert out_p.is_file()

    acquire_lines = (REPO_ROOT / "v3" / "lib" / "acquire.py").read_text(encoding="utf-8").splitlines()
    assert len(acquire_lines) <= 1100, f"acquire.py exceeded 1100 LOC: {len(acquire_lines)}"

    for rel in ("v3/lib/acquire.py", "v3/lib/acquire_scholarly.py", "v3/lib/acquire_sources.py", "tests/test_v4_acquire_resilience.py"):
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel, feature_version=(3, 10))

    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|polio|rabies|hpv|covid|"
        r"amoxicillin|itn|lenacapavir|nirsevimab|palivizumab|rsvpref|tak-?003|m72|"
        r"nigeria|ethiopia|pakistan|afghanistan|brazil|colombia|usa|united states)\b",
        re.I,
    )
    for rel in ("v3/lib/acquire.py", "v3/lib/acquire_scholarly.py", "v3/lib/acquire_sources.py"):
        m = forbidden.search((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"


def test_who_iris_search_and_discover_document_links_blinding_and_filters(tmp_path: Path) -> None:
    """Verify who_iris_search (DSpace 7 metadata + PDF bitstreams + year/blinding/origin guards) and discover_document_links."""
    from v3.lib.acquire import BlindingBlockedError, EvidenceStore
    from v3.lib.acquire_sources import list_vetted_sources

    cat = list_vetted_sources()
    assert "who_iris_search" in cat and "discover_document_links" in cat

    store = EvidenceStore(tmp_path / "data", cache_mode="off", exclude_title_regex=r"SecretModel2025")
    assert hasattr(store, "who_iris_search") and hasattr(store, "discover_document_links")

    # Excluded query string must be blocked BEFORE hitting WHO IRIS API
    with pytest.raises(BlindingBlockedError):
        store.who_iris_search("SecretModel2025 surveillance")

    iris_search_payload = {
        "_embedded": {
            "searchResult": {
                "_embedded": {
                    "objects": [
                        {
                            "_embedded": {
                                "indexableObject": {
                                    "uuid": "uuid-good-2021",
                                    "metadata": {
                                        "dc.title": [{"value": "Regional Technical Advisory Group Surveillance Report 2021"}],
                                        "dc.date.issued": [{"value": "2021-06-15"}],
                                        "dc.identifier.uri": [{"value": "https://iris.who.int/handle/10665/111111"}],
                                        "dc.description.abstract": [{"value": "Monthly subnational surveillance and serosurvey review."}],
                                    },
                                }
                            }
                        },
                        {
                            "_embedded": {
                                "indexableObject": {
                                    "uuid": "uuid-range-2021-2025",
                                    "metadata": {
                                        "dc.title": [{"value": "Multi-year Report 2021-2025"}],
                                        "dc.date.issued": [{"value": "2021-2025"}],
                                    },
                                }
                            }
                        },
                        {
                            "_embedded": {
                                "indexableObject": {
                                    "uuid": "uuid-undated",
                                    "metadata": {
                                        "dc.title": [{"value": "Undated Technical Brief"}],
                                    },
                                }
                            }
                        },
                        {
                            "_embedded": {
                                "indexableObject": {
                                    "uuid": "uuid-blinded-author",
                                    "metadata": {
                                        "dc.title": [{"value": "Generic Regional Report 2021"}],
                                        "dc.contributor.author": [{"value": "SecretModel2025 Consortium"}],
                                        "dc.date.issued": [{"value": "2021-03-01"}],
                                    },
                                }
                            }
                        },
                        {
                            "_embedded": {
                                "indexableObject": {
                                    "uuid": "../escape",
                                    "metadata": {
                                        "dc.title": [{"value": "Bad UUID Item 2021"}],
                                        "dc.date.issued": [{"value": "2021-03-01"}],
                                    },
                                }
                            }
                        },
                    ]
                }
            }
        }
    }
    bundles_payload = {
        "_embedded": {
            "bundles": [
                {"name": "THUMBNAIL", "_links": {"bitstreams": {"href": "https://iris.who.int/server/api/core/bundles/b0/bitstreams"}}},
                {"name": "ORIGINAL", "_links": {"bitstreams": {"href": "https://iris.who.int/server/api/core/bundles/b1/bitstreams"}}},
            ]
        }
    }
    bitstreams_payload = {
        "_embedded": {
            "bitstreams": [
                {"name": "tag_report_2021.pdf", "sizeBytes": 123456, "_links": {"content": {"href": "https://iris.who.int/server/api/core/bitstreams/bs1/content"}}},
                {"name": "SecretModel2025_annex.pdf", "sizeBytes": 999, "_links": {"content": {"href": "https://iris.who.int/server/api/core/bitstreams/bs2/content"}}},
                {"name": "offhost.pdf", "sizeBytes": 100, "_links": {"content": {"href": "https://evil.example.org/bs3/content"}}},
                {"name": "thumb.jpg", "sizeBytes": 50, "_links": {"content": {"href": "https://iris.who.int/server/api/core/bitstreams/bs4/content"}}},
            ]
        }
    }

    def _fake_iris(method, url, **kwargs):
        if "discover/search/objects" in url:
            return _MockHTTPResp(json.dumps(iris_search_payload), url=url)
        if "/items/uuid-good-2021/bundles" in url:
            return _MockHTTPResp(json.dumps(bundles_payload), url=url)
        if "/bundles/b1/bitstreams" in url:
            return _MockHTTPResp(json.dumps(bitstreams_payload), url=url)
        raise AssertionError(f"Unexpected URL: {url}")

    with mock.patch("v3.lib.acquire.requests.request", side_effect=_fake_iris):
        hits = store.who_iris_search("Technical Advisory Group", before_year=2022)
    # Multi-year 2021-2025, undated, and blinded-author items are excluded; bad uuid does not trigger bundles fetch
    good_hits = [h for h in hits if h["uuid"] == "uuid-good-2021"]
    assert len(good_hits) == 1 and good_hits[0]["year"] == 2021
    assert len(good_hits[0]["files"]) == 1 and good_hits[0]["files"][0]["filename"] == "tag_report_2021.pdf"
    assert not any(h["uuid"] in ("uuid-range-2021-2025", "uuid-undated", "uuid-blinded-author") for h in hits)

    # discover_document_links harvests PDFs/CSVs/images, enforces scheme+SSRF+blinding (including percent-encoded), and unwraps Wayback base
    page_html = """
    <html><head><title>Regional Surveillance Bulletins</title></head><body>
      <a href="/reports/advisory_2021.pdf">Advisory Report 2021</a>
      <a href="/reports/advisory_2021.pdf">Duplicate Link</a>
      <a href="https://example.org/data/monthly.csv">Monthly Cases CSV</a>
      <a href="/reports/Secret%4dod%65l2025.pdf">Percent-Encoded Excluded Model</a>
      <a href="JavaScript:alert(1).pdf">Mixed-Case JS</a>
      <a href="file:///etc/passwd.csv">Local File Scheme</a>
      <a href="http://169.254.169.254/latest/meta.csv">IMDS SSRF</a>
      <a href="/about.html">About Page</a>
      <img src="/figures/epi_curve_monthly.png" alt="Monthly Epi Curve" />
    </body></html>
    """
    wb_resp = _MockHTTPResp(page_html, url="https://web.archive.org/web/20220501id_/https://agency.example.org/bulletins/index.html")
    with mock.patch("v3.lib.acquire.requests.request", return_value=wb_resp):
        docs = store.discover_document_links("https://agency.example.org/bulletins/index.html", include_images=True)
    urls = [d["url"] for d in docs]
    assert "https://agency.example.org/reports/advisory_2021.pdf" in urls
    assert "https://example.org/data/monthly.csv" in urls
    assert "https://agency.example.org/figures/epi_curve_monthly.png" in urls
    assert len(urls) == 3

    # Blinded landing page title must block harvesting of all links on that page
    blinded_page = "<html><head><title>SecretModel2025 Supplementary Material</title></head><body><a href='/supp.pdf'>Supp</a></body></html>"
    with mock.patch("v3.lib.acquire.requests.request", return_value=_MockHTTPResp(blinded_page, url="https://journal.example.org/art/1")):
        with pytest.raises(BlindingBlockedError):
            store.discover_document_links("https://journal.example.org/art/1")



if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
